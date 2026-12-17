"""BBH runner for the CT-KV accuracy study (Llama 3 8B Instruct): many single trajectories in one process.

Reuses the BBH kit (prompt encoding, scoring, Prefix/_cache/_loss/_targets, decode). Each job is one task,
an explicit ordered list of demonstrations (texts may be rewritten, e.g. permuted Date options), one loss and a
16-step cosine schedule; test / dev metrics are taken at checkpoints of the same trajectory. Training follows
bbh_eval.ctkv.fit exactly (Adam lr 1e-3 foreach=False, CosineAnnealingLR(T_max=steps), CPU generator seeded
with optimizer_seed for both the demo order and the 10% token dropout, microbatch 2, loss / labels_per_step,
clip 1.0). Evaluating a checkpoint never touches that generator.

Job fields (JSONL):
  id, out (JSON path), task, demos: [{"id", "input", "target"}], eval_ids (test row ids; [] for none),
  loss: raw | balanced, steps (T_max, default 16), checkpoints, stop_at (default steps),
  dev: [{"id", "input", "target"}], dev_checkpoints, optimizer_seed (0), microbatch (2), meta.

Usage (from experiments/):
  /path/to/venv/python -m ctkv_study.runner JOBS.jsonl [--only PREFIX]
"""
import argparse
import gc
import hashlib
import json
import math
import os
import platform
import sys
import time

from ctkv_study.common import imported_paths, load_manifest, load_rows

LOSS_TOKENS = {"boolean_expressions": ("True", "False"), "web_of_lies": ("Yes", "No")}


def first_token(tok, answer):
    return tok.encode(f" {answer}", add_special_tokens=False)[0]


def run_job(job, model, tok, cfg_cache):
    import torch
    from torch.nn import functional as F
    from bbh_eval import ctkv as K
    from bbh_eval.run_llama_icl import encode_example, encode_instruction, score

    task = job["task"]
    manifest, rows = cfg_cache["manifest"], cfg_cache.setdefault(task, load_rows(task))
    cfg = manifest["tasks"][task]
    spec = (cfg["task_prompt"], cfg["answer_format"], cfg["generation_length"])
    device = next(model.parameters()).device
    steps = job.get("steps", 16)
    stop_at = job.get("stop_at", steps)
    checkpoints = sorted(set(job.get("checkpoints", [0, steps])))
    dev_cps = sorted(set(job.get("dev_checkpoints", [])))
    microbatch = job.get("microbatch", 2)
    seed = job.get("optimizer_seed", 0)

    inst = encode_instruction(tok, task, spec)
    demos = [encode_example(tok, d["input"], d["target"]) for d in job["demos"]]
    eos = model.generation_config.eos_token_id
    eos_ids = [] if eos is None else eos if isinstance(eos, list) else [eos]
    nl = tok.encode("\n", add_special_tokens=False) + tok.encode("\n\n", add_special_tokens=False)
    terminators = set(eos_ids) | set(nl)
    parts = [K._targets(d, terminators) for d in demos]
    ids = list(inst)
    owner = [-1] * len(ids)
    for i, (t, _, _) in enumerate(parts):
        ids.extend(t)
        owner.extend([i] * len(t))
    prefix_text = f"{spec[0]} {spec[1]}\n\n" + "".join(f"Q: {d['input']}\nA: {d['target']}\n\n" for d in job["demos"])
    questions = []
    for i in job.get("eval_ids", []):
        q = rows[i]["input"]
        qids = encode_example(tok, q)[0]
        combined = [tok.bos_token_id] + tok.encode(prefix_text + f"Q: {q}\nA:", add_special_tokens=False)
        if combined != ids + qids:
            raise ValueError(f"Row {i}: tokenizer changed IDs across the prompt boundary.")
        questions.append((i, q, qids, rows[i]["target"]))
    cand = LOSS_TOKENS.get(task)
    cand_ids = [first_token(tok, c) for c in cand] if cand else None

    res = dict(id=job["id"], task=task, loss=job["loss"], steps=steps, stop_at=stop_at, meta=job.get("meta", {}),
               demo_ids=[d["id"] for d in job["demos"]], demo_targets=[d["target"] for d in job["demos"]],
               n_demo_tokens=len(ids) - len(inst), n_instruction_tokens=len(inst),
               prompt_prefix_sha256=hashlib.sha256(prefix_text.encode()).hexdigest(),
               checkpoints={}, dev={}, timing={}, candidate_tokens=cand, candidate_token_ids=cand_ids)

    from ctkv_perf import PhaseProfiler, tensor_bytes
    prof = PhaseProfiler()
    prof.note(model_weights=tensor_bytes(list(model.parameters()) + list(model.buffers())),
              resident_before_job=torch.cuda.memory_allocated(), prefix_tokens=len(ids),
              train_examples=len(demos), train_tokens=sum(e - 1 for _, _, e in parts),
              train_target_tokens=sum(e - q for _, q, e in parts))
    owner_t = K._tensor(owner, device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    with prof("prefill"):
        with torch.no_grad():
            out = model.model(input_ids=K._tensor(ids, device)[None, :], use_cache=True)
            layers = tuple((k.detach(), v.detach()) for k, v in out.past_key_values)
            del out
    prefix = K.Prefix(layers, len(ids))
    params = [x for layer in layers for x in layer]
    res["cache_bytes"] = sum(p.numel() * p.element_size() for p in params)
    prof.note(kv_cache=res["cache_bytes"])
    eval_s = 0.0

    @torch.inference_mode()
    def answer(qids, cap):
        """Greedy decode as bbh_eval.ctkv.decode, also returning the first-step logits of the candidates."""
        cache = K._cache(prefix.layers, 1)
        x = K._tensor(qids, device)[None, :]
        absolute = prefix.original_length
        stop = set(eos_ids) | {tok.eos_token_id}
        new, first = [], None
        for _ in range(cap):
            o = model.model(input_ids=x, past_key_values=cache, use_cache=True,
                            position_ids=K._positions(1, x.shape[1], absolute, device))
            cache = o.past_key_values
            logits = model.lm_head(o.last_hidden_state[:, -1, :])[0].float()
            if first is None and cand_ids:
                first = [logits[c].item() for c in cand_ids]
            t = logits.argmax(-1).item()
            new.append(t)
            text = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if t in stop or "\n" in text:
                break
            absolute += x.shape[1]
            x = K._tensor([[t]], device)
        return text, new, first

    @torch.inference_mode()
    def nll(d):
        full, q, e = encode_example(tok, d["input"], d["target"])
        x = K._tensor(full[:e], device)[None, :]
        o = model.model(input_ids=x, past_key_values=K._cache(prefix.layers, 1), use_cache=True,
                        position_ids=K._positions(1, x.shape[1], prefix.original_length, device))
        logits = model.lm_head(o.last_hidden_state[0, q - 1:e - 1]).float()
        return F.cross_entropy(logits, K._tensor(full[q:e], device)).item()

    def checkpoint(step):
        nonlocal eval_s
        torch.cuda.synchronize()
        s = time.perf_counter()
        with prof("eval"):
            _checkpoint_body(step)
        torch.cuda.synchronize()
        eval_s += time.perf_counter() - s

    def _checkpoint_body(step):
        if step in checkpoints and questions:
            preds, correct, invalid = [], 0, 0
            for i, q, qids, gold in questions:
                raw, new, first = answer(qids, spec[2])
                pred, valid, right = score(task, q, raw, gold)
                correct += int(right)
                invalid += int(valid is False)
                row = dict(row_id=i, gold=gold, prediction=pred, raw=raw, exact_match=right, valid_format=valid)
                if first is not None:
                    row["cand_logits"] = first
                preds.append(row)
            res["checkpoints"][str(step)] = dict(n_correct=correct, n=len(questions), n_invalid=invalid,
                                                 accuracy=correct / len(questions), predictions=preds)
        if step in dev_cps:
            vals = [nll(d) for d in job["dev"]]
            res["dev"][str(step)] = dict(nll=sum(vals) / len(vals), per_item=vals)

    checkpoint(0)
    losses = []
    if stop_at > 0:
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=0.001, foreach=False)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        rng = torch.Generator().manual_seed(seed)
        labels_per_step = sum(e - q for _, q, e in parts)
        weights = None
        if job["loss"] == "balanced":
            labels = [d["target"] for d in job["demos"]]
            classes = sorted(set(labels))
            if len(classes) < 2:
                res["balanced_fallback_to_raw"] = True
            else:
                count = {c: labels.count(c) for c in classes}
                # per-token weight: class weight 1/C spread over the class's examples, then over each example's tokens
                weights = [1.0 / (len(classes) * count[labels[i]] * (e - q)) for i, (_, q, e) in enumerate(parts)]
                res["class_counts"] = count
        for step in range(1, stop_at + 1):
            t_step = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            order = torch.randperm(len(demos), generator=rng).tolist()
            total = torch.zeros((), dtype=torch.float32, device=device)
            for b in range(0, len(demos), microbatch):
                group = order[b:b + microbatch]
                with prof("forward"):
                    if weights is None:
                        loss = K._loss(model, prefix, owner_t, group, demos, terminators, rng) / labels_per_step
                    else:
                        loss = weighted_loss(model, prefix, owner_t, group, demos, terminators, rng, weights, K, F)
                with prof("backward"):
                    loss.backward()
                total += loss.detach()
            with prof("clip"):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
            if step == 1:
                prof.note(grads=tensor_bytes([p.grad for p in params]))
            with prof("optimizer"):
                opt.step()
                sched.step()
            if step == 1:
                prof.note(optimizer_state=tensor_bytes([v for st in opt.state.values() for v in st.values()
                                                        if torch.is_tensor(v) and v.is_cuda]))
            losses.append(total.item())
            prof.step_s.append(time.perf_counter() - t_step)
            if step in checkpoints or step in dev_cps:
                checkpoint(step)
        opt.zero_grad(set_to_none=True)
        for p in params:
            p.requires_grad_(False)
        del opt, sched
    torch.cuda.synchronize()
    res["timing"] = dict(adaptation_s=time.perf_counter() - t_start - eval_s, checkpoint_eval_s=eval_s,
                         peak_allocated_bytes=max(prof.overall_peak, torch.cuda.max_memory_allocated()))
    res["perf"] = prof.summary(res["timing"]["adaptation_s"])
    res["loss_per_step"] = losses
    del layers, prefix, params
    gc.collect()
    torch.cuda.empty_cache()
    return res


def weighted_loss(model, prefix, owner, group, demos, terminators, rng, weights, K, F):
    """bbh_eval.ctkv._loss with a per-example weight on each target token; consumes rng identically."""
    import torch
    device = owner.device
    parts = [K._targets(demos[i], terminators) for i in group]
    longest = max(e - 1 for _, _, e in parts)
    inputs = torch.zeros(len(group), longest, dtype=torch.long, device=device)
    query_mask = torch.zeros_like(inputs, dtype=torch.bool)
    select = torch.zeros_like(query_mask)
    target, w = [], []
    for b, (tokens, q, e) in enumerate(parts):
        inputs[b, :e - 1] = K._tensor(tokens[:e - 1], device)
        query_mask[b, :e - 1] = True
        select[b, q - 1:e - 1] = True
        target.extend(tokens[q:e])
        w.extend([weights[group[b]]] * (e - q))
    visible = owner.unsqueeze(0) != K._tensor(group, device).unsqueeze(1)
    visible &= torch.rand(visible.shape, generator=rng).to(device) >= 0.10
    mask = torch.cat([visible, query_mask], dim=1)
    hidden = K._forward(model, prefix.layers, prefix.original_length, inputs, mask).last_hidden_state
    logits = model.lm_head(hidden[select])
    ce = F.cross_entropy(logits.float(), K._tensor(target, device), reduction="none")
    return (ce * torch.tensor(w, device=device, dtype=ce.dtype)).sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs")
    ap.add_argument("--only")
    ap.add_argument("--tasks", help="comma-separated BBH task names to run")
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    if a.only:
        jobs = [j for j in jobs if j["id"].startswith(a.only)]
    if a.tasks:
        jobs = [j for j in jobs if j["task"] in a.tasks.split(",")]
    todo = [j for j in jobs if not os.path.exists(j["out"])]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    if not todo:
        return
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from bbh_eval.run_llama_icl import MODEL, MODEL_REV
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", low_cpu_mem_usage=True).to("cuda").eval()
    model.requires_grad_(False)
    env = dict(model=MODEL, revision=MODEL_REV, torch=torch.__version__, cuda=torch.version.cuda,
               transformers=transformers.__version__, python=platform.python_version(),
               gpu=torch.cuda.get_device_name(), attention_backend="sdpa", imported=imported_paths())
    cache = {"manifest": load_manifest()}
    for n, job in enumerate(todo):
        if os.path.exists(job["out"]):
            continue
        t = time.time()
        res = run_job(job, model, tok, cache)
        res["wall_s"] = time.time() - t
        res["env"] = env
        os.makedirs(os.path.dirname(job["out"]) or ".", exist_ok=True)
        tmp = job["out"] + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, job["out"])
        acc = {k: f"{v['n_correct']}/{v['n']}" for k, v in res["checkpoints"].items()}
        dev = {k: round(v["nll"], 4) for k, v in res["dev"].items()}
        print(f"[{n + 1}/{len(todo)}] {job['id']} acc={acc} dev={dev} adapt={res['timing']['adaptation_s']:.1f}s "
              f"wall={res['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
