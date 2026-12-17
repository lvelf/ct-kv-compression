"""Stage 2 (sparse demonstration-KV reading) runner for BBH (Llama 3 8B Instruct).

Same trajectory as ctkv_study.runner (bbh_eval.ctkv: Adam 1e-3 foreach=False, CosineAnnealingLR(T_max=16), CPU
generator seeded with optimizer_seed for demo order and 10% token dropout, microbatch 2, loss / labels_per_step,
clip 1.0, greedy decode of at most generation_length tokens, strict scorer), plus:
  adapt  {"mode": prod|dense|topk|fixed|random|prune, "r"}   how the KV prefix is read in every training forward
         prod = production SDPA (Stage 1 path); dense = diagnostic path r = 1 (ctkv_study/sparse.py);
         prune = Ryan's physical pruning (bbh_eval.ctkv._select answer_attention, budget r of demo tokens), then
         production dense attention on the pruned cache (storage-cost check)
  reads  [{"name", "mode", "r"}]   each checkpoint is scored once per read
  mask_seed  random rule: training reseeds to mask_seed, each evaluation read to mask_seed + 1
fixed = answer_attention ranking (bbh_eval.ctkv._attention_scores) of the initial dense prefix, used per row on the
same legal set and k as dynamic top-k. For sparse reads, per question the kept / legal position counts of every
demonstration (summed over layers, heads and query tokens of the decode) are stored for the label-share diagnostics.

Usage (from experiments/): /path/to/venv/python -m ctkv_study.stage2 JOBS.jsonl [--only PREFIX]
"""
import argparse
import gc
import json
import os
import platform
import time

from ctkv_study.common import imported_paths, load_manifest, load_rows

LOSS_TOKENS = {"boolean_expressions": ("True", "False")}


def first_token(tok, answer):
    return tok.encode(f" {answer}", add_special_tokens=False)[0]


def prepare(job, model, tok, cfg_cache):
    from bbh_eval import ctkv as K
    from bbh_eval.run_llama_icl import encode_example, encode_instruction
    task = job["task"]
    manifest, rows = cfg_cache["manifest"], cfg_cache.setdefault(task, load_rows(task))
    cfg = manifest["tasks"][task]
    spec = (cfg["task_prompt"], cfg["answer_format"], cfg["generation_length"])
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
    return dict(task=task, spec=spec, inst=inst, demos=demos, eos_ids=eos_ids, terminators=terminators, parts=parts,
                ids=ids, owner=owner, questions=questions)


def run_job(job, model, tok, cfg_cache):
    import torch
    from bbh_eval import ctkv as K
    from bbh_eval.run_llama_icl import score
    import ctkv_sparse as SP
    from ctkv_perf import PhaseProfiler, tensor_bytes

    x = prepare(job, model, tok, cfg_cache)
    task, spec, demos, parts, ids, questions = x["task"], x["spec"], x["demos"], x["parts"], x["ids"], x["questions"]
    terminators, eos_ids = x["terminators"], x["eos_ids"]
    device = next(model.parameters()).device
    steps = job.get("steps", 16)
    checkpoints = sorted(set(job.get("checkpoints", [0, steps])))
    microbatch = job.get("microbatch", 2)
    seed = job.get("optimizer_seed", 0)
    adapt = job.get("adapt", {"mode": "prod", "r": 1.0})
    reads = job.get("reads", [{"name": "prod", "mode": "prod", "r": 1.0}])
    mask_seed = job.get("mask_seed", 0)
    if job.get("loss", "raw") != "raw":
        raise ValueError("Stage 2 uses the raw loss only")
    cand = LOSS_TOKENS.get(task)
    cand_ids = [first_token(tok, c) for c in cand] if cand else None
    res = dict(id=job["id"], task=task, loss="raw", steps=steps, meta=job.get("meta", {}), adapt=adapt, reads=reads,
               mask_seed=mask_seed, demo_ids=[d["id"] for d in job["demos"]],
               demo_targets=[d["target"] for d in job["demos"]], n_demo_tokens=len(ids) - len(x["inst"]),
               n_instruction_tokens=len(x["inst"]), checkpoints={}, timing={}, sparse_stats={},
               candidate_tokens=cand)

    prof = PhaseProfiler()
    prof.note(model_weights=tensor_bytes(list(model.parameters()) + list(model.buffers())),
              resident_before_job=torch.cuda.memory_allocated(), prefix_tokens=len(ids))
    owner_t = K._tensor(x["owner"], device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    with prof("prefill"):
        with torch.no_grad():
            out = model.model(input_ids=K._tensor(ids, device)[None, :], use_cache=True)
            layers = tuple((k.detach(), v.detach()) for k, v in out.past_key_values)
            del out
    res["full_cache_bytes"] = sum(t.numel() * t.element_size() for l in layers for t in l)
    fixed = None
    if adapt["mode"] == "prune":
        with prof("select_init"):
            with torch.no_grad():
                idx = K._select(model, layers, owner_t, "answer_attention", adapt["r"], mask_seed, demos, terminators)
                layers = tuple((k.index_select(2, idx), v.index_select(2, idx)) for k, v in layers)
                owner_t = owner_t[idx]
        res["retained_positions"] = idx.tolist()
    elif adapt["mode"] == "fixed" or any(r["mode"] == "fixed" for r in reads):
        with prof("select_init"):
            fixed = K._attention_scores(model, layers, owner_t, demos, terminators)
    prefix = K.Prefix(layers, len(ids))
    params = [p for layer in layers for p in layer]
    res["cache_bytes"] = sum(p.numel() * p.element_size() for p in params)
    prof.note(kv_cache=res["cache_bytes"])
    P = layers[0][0].shape[2]
    SP.configure(P, owner_t >= 0, owner=owner_t, n_demos=len(demos), fixed_score=fixed, mask_seed=mask_seed)
    eval_s = 0.0

    @torch.inference_mode()
    def answer(qids, cap):
        cache = K._cache(prefix.layers, 1)
        xq = K._tensor(qids, device)[None, :]
        absolute = prefix.original_length
        stop = set(eos_ids) | {tok.eos_token_id}
        new, first = [], None
        for _ in range(cap):
            o = model.model(input_ids=xq, past_key_values=cache, use_cache=True,
                            position_ids=K._positions(1, xq.shape[1], absolute, device))
            cache = o.past_key_values
            logits = model.lm_head(o.last_hidden_state[:, -1, :])[0].float()
            if first is None and cand_ids:
                first = [logits[c].item() for c in cand_ids]
            t = logits.argmax(-1).item()
            new.append(t)
            text = tok.decode(new, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if t in stop or "\n" in text:
                break
            absolute += xq.shape[1]
            xq = K._tensor([[t]], device)
        return text, new, first

    def checkpoint(step):
        nonlocal eval_s
        torch.cuda.synchronize()
        s0 = time.perf_counter()
        with prof("eval"):
            for rd in reads:
                SP.reseed(mask_seed + 1)
                SP.STATE.reset_stats()
                sparse_read = rd["mode"] not in ("prod", "off")
                preds, correct, invalid = [], 0, 0
                torch.cuda.synchronize()
                t = time.perf_counter()
                with SP.sparse(rd["mode"], rd["r"], track=sparse_read):
                    for i, q, qids, gold in questions:
                        SP.STATE.kept_by_demo = SP.STATE.legal_by_demo = None
                        raw, new, first = answer(qids, spec[2])
                        pred, valid, right = score(task, q, raw, gold)
                        correct += int(right)
                        invalid += int(valid is False)
                        row = dict(row_id=i, gold=gold, prediction=pred, raw=raw, exact_match=right,
                                   valid_format=valid)
                        if first is not None:
                            row["cand_logits"] = first
                        if sparse_read and SP.STATE.kept_by_demo is not None:
                            row["kept_by_demo"] = [int(v) for v in SP.STATE.kept_by_demo.tolist()]
                            row["legal_by_demo"] = [int(v) for v in SP.STATE.legal_by_demo.tolist()]
                        preds.append(row)
                torch.cuda.synchronize()
                res["checkpoints"][f"{step}|{rd['name']}"] = dict(
                    step=step, read=rd["name"], n_correct=correct, n=len(questions), n_invalid=invalid,
                    accuracy=correct / max(len(questions), 1), predictions=preds, eval_s=time.perf_counter() - t,
                    sparse=SP.STATE.stats() if sparse_read else None)
        torch.cuda.synchronize()
        eval_s += time.perf_counter() - s0

    if 0 in checkpoints:
        checkpoint(0)
    losses = []
    amode = "prod" if adapt["mode"] == "prune" else adapt["mode"]
    if steps > 0:
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=0.001, foreach=False)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
        rng = torch.Generator().manual_seed(seed)
        labels_per_step = sum(e - q for _, q, e in parts)
        SP.reseed(mask_seed)
        SP.STATE.reset_stats()
        for step in range(1, steps + 1):
            t_step = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            order = torch.randperm(len(demos), generator=rng).tolist()
            total = torch.zeros((), dtype=torch.float32, device=device)
            for b in range(0, len(demos), microbatch):
                group = order[b:b + microbatch]
                with prof("forward"):
                    with SP.sparse(amode, adapt["r"]):
                        loss = K._loss(model, prefix, owner_t, group, demos, terminators, rng) / labels_per_step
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
            if step in checkpoints:
                if amode not in ("prod", "off"):
                    res["sparse_stats"]["train"] = SP.STATE.stats()
                for p in params:
                    p.requires_grad_(False)
                checkpoint(step)
                for p in params:
                    p.requires_grad_(True)
        opt.zero_grad(set_to_none=True)
        for p in params:
            p.requires_grad_(False)
        del opt, sched
        res["optimizer_steps"] = len(losses)
    torch.cuda.synchronize()
    res["timing"] = dict(adaptation_s=time.perf_counter() - t_start - eval_s, checkpoint_eval_s=eval_s,
                         peak_allocated_bytes=max(prof.overall_peak, torch.cuda.max_memory_allocated()))
    res["perf"] = prof.summary(res["timing"]["adaptation_s"])
    res["loss_per_step"] = losses
    del layers, prefix, params
    gc.collect()
    torch.cuda.empty_cache()
    return res


def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from bbh_eval.run_llama_icl import MODEL, MODEL_REV
    import ctkv_sparse as SP
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", low_cpu_mem_usage=True).to("cuda").eval()
    model.requires_grad_(False)
    SP.install()
    return model, tok



def run_job_retry_oom(job, *args, tries=30, wait=60):
    """The two Stage 2 queues share one GPU; on CUDA OOM free memory, wait and rerun the job from scratch
    (run_job reseeds everything at its start, so a rerun gives the same result)."""
    import torch
    for t in range(tries):
        try:
            return run_job(job, *args)
        except torch.OutOfMemoryError:
            if t == tries - 1:
                raise
            gc.collect()
            torch.cuda.empty_cache()
            print(f"OOM in {job['id']} (try {t + 1}); waiting {wait}s and rerunning", flush=True)
            time.sleep(wait)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs")
    ap.add_argument("--only")
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    if a.only:
        jobs = [j for j in jobs if j["id"].startswith(a.only)]
    todo = [j for j in jobs if not os.path.exists(j["out"])]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    if not todo:
        return
    import torch
    import transformers
    from bbh_eval.run_llama_icl import MODEL, MODEL_REV
    model, tok = load_model()
    env = dict(model=MODEL, revision=MODEL_REV, torch=torch.__version__, cuda=torch.version.cuda,
               transformers=transformers.__version__, python=platform.python_version(),
               gpu=torch.cuda.get_device_name(), attention_backend="sdpa+ctkv_study.sparse", imported=imported_paths())
    cache = {"manifest": load_manifest()}
    for n, job in enumerate(todo):
        if os.path.exists(job["out"]):
            continue
        t = time.time()
        res = run_job_retry_oom(job, model, tok, cache)
        res["wall_s"] = time.time() - t
        res["env"] = env
        os.makedirs(os.path.dirname(job["out"]) or ".", exist_ok=True)
        tmp = job["out"] + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, job["out"])
        acc = {k: f"{v['n_correct']}/{v['n']}" for k, v in res["checkpoints"].items()}
        print(f"[{n + 1}/{len(todo)}] {job['id']} {acc} adapt={res['timing']['adaptation_s']:.1f}s "
              f"wall={res['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
