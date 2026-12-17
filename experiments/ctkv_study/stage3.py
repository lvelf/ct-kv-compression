"""Stage 3 round 1 runner for BBH (Llama 3 8B Instruct): half-delta KV update and same-trajectory early stopping.

Guideline: docs/experiment-guideline/CTKV_Stage3_Round1_Guideline.md (main repo). One production-dense trajectory per
demonstration seed, exactly ctkv_study.runner.run_job with the raw loss (bbh_eval.ctkv.fit: Adam lr 1e-3
foreach=False, CosineAnnealingLR(T_max=16), CPU generator seeded with optimizer_seed for demo order and 10% token
dropout, microbatch 2, loss / labels_per_step, clip 1.0, SDPA), scored under five conditions:
  icl C_0 (step 0) | early_quarter C_4 | early_half C_8 | full C_16 | half_delta lerp(C_0, C_16, 0.5) per layer K, V
C_0 is a detached clone taken right after prefill. Mid-trajectory evaluations run in inference mode on an expanded
copy of the cache (K._cache) and never touch the training generator; the python / numpy / torch CPU / CUDA RNG states
are saved and restored around them anyway. Displacement geometry (norm ratio, cosine; K and V separately) is
recorded for every job; smoke jobs also check the interpolation path at weight 0 / 1, cache immutability and ID
alignment.

Usage (from experiments/): /path/to/venv/python -m ctkv_study.stage3 JOBS.jsonl [--only PREFIX]
"""
import argparse
import gc
import hashlib
import json
import os
import platform
import random
import time

from ctkv_study.common import imported_paths, load_manifest, load_rows
from ctkv_study.runner import LOSS_TOKENS, first_token

CONDITIONS = ("icl", "early_quarter", "early_half", "full", "half_delta")


def run_job(job, model, tok, cfg_cache):
    import numpy as np
    import torch
    from bbh_eval import ctkv as K
    from bbh_eval.run_llama_icl import encode_example, encode_instruction, score

    def rng_state():
        return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())

    def set_rng_state(s):
        random.setstate(s[0]); np.random.set_state(s[1]); torch.set_rng_state(s[2]); torch.cuda.set_rng_state_all(s[3])

    def clone_cache(layers):
        return tuple((k.detach().clone(), v.detach().clone()) for k, v in layers)

    def interp(c0, ct, w):
        with torch.no_grad():
            return tuple((torch.lerp(k0.float(), k1.float(), w).to(k1.dtype),
                          torch.lerp(v0.float(), v1.float(), w).to(v1.dtype)) for (k0, v0), (k1, v1) in zip(c0, ct))

    def checksum(layers):
        out = []
        with torch.no_grad():
            for layer in layers:
                for x in layer:
                    b = x.contiguous().view(torch.int16).flatten().long()
                    w = torch.arange(1, b.numel() + 1, device=b.device) % 65521
                    out += [int(b.sum()), int((b * w).sum())]
        return out

    def bitwise_equal(a, b):
        return all(torch.equal(x, y) for la, lb in zip(a, b) for x, y in zip(la, lb))

    def geometry(c0, ct, cT):
        out = {}
        with torch.no_grad():
            for j, name in ((0, "K"), (1, "V")):
                dt = torch.cat([(l1[j].float() - l0[j].float()).flatten() for l0, l1 in zip(c0, ct)])
                dT = torch.cat([(l1[j].float() - l0[j].float()).flatten() for l0, l1 in zip(c0, cT)])
                out[name] = dict(norm_t=float(dt.norm()), norm_T=float(dT.norm()),
                                 norm_ratio=float(dt.norm() / dT.norm()) if dT.norm() > 0 else float("nan"),
                                 cosine=float(torch.nn.functional.cosine_similarity(dt, dT, dim=0)),
                                 rel_to_C0=float(dT.norm() / torch.cat([l0[j].float().flatten() for l0 in c0]).norm()))
        return out

    task = job["task"]
    if job.get("loss", "raw") != "raw":
        raise ValueError("Stage 3 round 1 uses the raw loss only")
    manifest, rows = cfg_cache["manifest"], cfg_cache.setdefault(task, load_rows(task))
    cfg = manifest["tasks"][task]
    spec = (cfg["task_prompt"], cfg["answer_format"], cfg["generation_length"])
    device = next(model.parameters()).device
    T = job.get("steps", 16)
    steps = {"icl": 0, "early_quarter": T // 4, "early_half": T // 2, "full": T}
    microbatch = job.get("microbatch", 2)
    seed = job.get("optimizer_seed", 0)
    smoke = bool(job.get("smoke"))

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

    res = dict(id=job["id"], task=task, loss="raw", steps=T, condition_steps=steps, meta=job.get("meta", {}),
               stage1_id=job.get("stage1_id"), demo_ids=[d["id"] for d in job["demos"]],
               demo_targets=[d["target"] for d in job["demos"]], eval_ids=list(job.get("eval_ids", [])),
               n_demo_tokens=len(ids) - len(inst), n_instruction_tokens=len(inst),
               prompt_prefix_sha256=hashlib.sha256(prefix_text.encode()).hexdigest(), conditions={}, timing={},
               checks={}, candidate_tokens=cand, candidate_token_ids=cand_ids,
               scheduler=dict(type="CosineAnnealingLR", T_max=T, lr=1e-3, optimizer="Adam(foreach=False)", clip=1.0,
                              token_dropout=0.10, microbatch=microbatch, optimizer_seed=seed))

    from ctkv_perf import PhaseProfiler, tensor_bytes
    prof = PhaseProfiler()
    prof.note(model_weights=tensor_bytes(list(model.parameters()) + list(model.buffers())),
              resident_before_job=torch.cuda.memory_allocated(), prefix_tokens=len(ids), train_examples=len(demos))
    owner_t = K._tensor(owner, device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    with prof("prefill"):
        with torch.no_grad():
            out = model.model(input_ids=K._tensor(ids, device)[None, :], use_cache=True)
            layers = tuple((k.detach(), v.detach()) for k, v in out.past_key_values)
            del out
    torch.cuda.synchronize()
    res["timing"]["prefill_s"] = time.perf_counter() - t_start
    c0 = clone_cache(layers)
    c0_sum = checksum(c0)
    prefix = K.Prefix(layers, len(ids))
    params = [x for layer in layers for x in layer]
    res["cache_bytes"] = sum(p.numel() * p.element_size() for p in params)
    prof.note(kv_cache=res["cache_bytes"])
    eval_s = 0.0
    snaps = {}

    @torch.inference_mode()
    def answer(cache_layers, qids, cap):
        """Greedy decode as bbh_eval.ctkv.decode, also returning the first-step logits of the candidates."""
        cache = K._cache(cache_layers, 1)
        x = K._tensor(qids, device)[None, :]
        absolute = len(ids)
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

    def evaluate(cache_layers):
        preds, correct, invalid = [], 0, 0
        for i, q, qids, gold in questions:
            raw, new, first = answer(cache_layers, qids, spec[2])
            pred, valid, right = score(task, q, raw, gold)
            correct += int(right)
            invalid += int(valid is False)
            row = dict(row_id=i, gold=gold, prediction=pred, raw=raw, exact_match=right, valid_format=valid)
            if first is not None:
                row["cand_logits"] = first
            preds.append(row)
        return preds, correct, invalid

    def score_cond(cond, cache_layers, step):
        nonlocal eval_s
        torch.cuda.synchronize()
        s = time.perf_counter()
        with prof("eval"):
            preds, correct, invalid = evaluate(cache_layers)
        torch.cuda.synchronize()
        dt = time.perf_counter() - s
        eval_s += dt
        res["conditions"][cond] = dict(condition=cond, step=step, n_correct=correct, n=len(questions),
                                       n_invalid=invalid, accuracy=correct / len(questions), predictions=preds,
                                       eval_s=dt)

    def adapt_so_far():
        torch.cuda.synchronize()
        return time.perf_counter() - t_start - eval_s

    res["timing"]["cumulative_adapt_s"] = {"icl": adapt_so_far()}
    score_cond("icl", prefix.layers, 0)
    losses = []
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.Adam(params, lr=0.001, foreach=False)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=T)
    rng = torch.Generator().manual_seed(seed)
    labels_per_step = sum(e - q for _, q, e in parts)
    n_updates = 0
    for step in range(1, T + 1):
        t_step = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        order = torch.randperm(len(demos), generator=rng).tolist()
        total = torch.zeros((), dtype=torch.float32, device=device)
        for b in range(0, len(demos), microbatch):
            group = order[b:b + microbatch]
            with prof("forward"):
                loss = K._loss(model, prefix, owner_t, group, demos, terminators, rng) / labels_per_step
            with prof("backward"):
                loss.backward()
            total += loss.detach()
        with prof("clip"):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        with prof("optimizer"):
            opt.step()
            sched.step()
        n_updates += 1
        losses.append(total.item())
        prof.step_s.append(time.perf_counter() - t_step)
        for cond in ("early_quarter", "early_half", "full"):
            if step == steps[cond]:
                res["timing"]["cumulative_adapt_s"][cond] = adapt_so_far()
                res.setdefault("optimizer_updates_at", {})[cond] = n_updates
                st, gstate = rng_state(), rng.get_state()
                if cond != "full":
                    snaps[cond] = clone_cache(prefix.layers)
                before = checksum(prefix.layers) if smoke else None
                score_cond(cond, prefix.layers, step)
                if smoke:
                    res["checks"][f"train_cache_unchanged_by_eval@{cond}"] = checksum(prefix.layers) == before
                    res["checks"][f"train_generator_untouched_by_eval@{cond}"] = torch.equal(rng.get_state(), gstate)
                set_rng_state(st)
    opt.zero_grad(set_to_none=True)
    for p in params:
        p.requires_grad_(False)
    res["optimizer_steps"] = n_updates
    res["scheduler"]["last_lr"] = sched.get_last_lr()[0]
    res["scheduler"]["scheduler_steps"] = sched.last_epoch
    del opt, sched
    final = prefix.layers
    torch.cuda.synchronize()
    s = time.perf_counter()
    with prof("interp"):
        half = interp(c0, final, 0.5)
    torch.cuda.synchronize()
    res["timing"]["interp_s"] = time.perf_counter() - s
    score_cond("half_delta", half, T)
    res["timing"]["cumulative_adapt_s"]["half_delta"] = res["timing"]["cumulative_adapt_s"]["full"] + \
        res["timing"]["interp_s"]
    res["geometry"] = {c: geometry(c0, snaps[c], final) for c in ("early_quarter", "early_half")}
    res["geometry"]["half_delta"] = geometry(c0, half, final)
    if smoke:
        w0, w1 = interp(c0, final, 0.0), interp(c0, final, 1.0)
        res["checks"]["interp_w0_bitwise_C0"] = bitwise_equal(w0, c0)
        res["checks"]["interp_w1_bitwise_CT"] = bitwise_equal(w1, final)
        for name, cache, ref in (("w0", w0, "icl"), ("w1", w1, "full")):
            preds, _, _ = evaluate(cache)
            refp = res["conditions"][ref]["predictions"]
            res["checks"][f"interp_{name}_same_predictions_as_{ref}"] = \
                [(p["row_id"], p["raw"]) for p in preds] == [(p["row_id"], p["raw"]) for p in refp]
            res["checks"][f"interp_{name}_max_abs_cand_logit_diff_vs_{ref}"] = max(
                abs(a - b) for p, q in zip(preds, refp) for a, b in zip(p["cand_logits"], q["cand_logits"]))
        del w0, w1
    res["checks"]["C0_unchanged"] = checksum(c0) == c0_sum
    ids_by = {c: [p["row_id"] for p in v["predictions"]] for c, v in res["conditions"].items()}
    res["checks"]["question_ids_aligned"] = all(v == list(job.get("eval_ids", [])) for v in ids_by.values())
    res["checks"]["conditions_present"] = sorted(res["conditions"]) == sorted(CONDITIONS)
    torch.cuda.synchronize()
    res["timing"]["adaptation_s"] = res["timing"]["cumulative_adapt_s"]["full"]
    res["timing"]["eval_s_total"] = eval_s
    res["timing"]["peak_allocated_bytes"] = max(prof.overall_peak, torch.cuda.max_memory_allocated())
    res["perf"] = prof.summary(res["timing"]["adaptation_s"])
    res["loss_per_step"] = losses
    del layers, prefix, params, c0, half, snaps, final
    gc.collect()
    torch.cuda.empty_cache()
    return res


def validate(res, job):
    assert sorted(res["conditions"]) == sorted(CONDITIONS), res["conditions"].keys()
    n = {c: v["n"] for c, v in res["conditions"].items()}
    assert set(n.values()) == {len(job["eval_ids"])}, n
    assert res["optimizer_steps"] == job.get("steps", 16)
    assert res["checks"]["question_ids_aligned"] and res["checks"]["C0_unchanged"]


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
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from bbh_eval.run_llama_icl import MODEL, MODEL_REV
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REV, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", low_cpu_mem_usage=True).to("cuda").eval()
    model.requires_grad_(False)
    env = dict(model=MODEL, revision=MODEL_REV, torch=torch.__version__, cuda=torch.version.cuda,
               transformers=transformers.__version__, python=platform.python_version(),
               gpu=torch.cuda.get_device_name(), attention_backend="sdpa (production)", imported=imported_paths())
    cache = {"manifest": load_manifest()}
    for n, job in enumerate(todo):
        if os.path.exists(job["out"]):
            continue
        t = time.time()
        res = run_job(job, model, tok, cache)
        res["wall_s"] = time.time() - t
        res["env"] = env
        validate(res, job)
        os.makedirs(os.path.dirname(job["out"]) or ".", exist_ok=True)
        tmp = job["out"] + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, job["out"])
        acc = {c: f"{v['n_correct']}/{v['n']}" for c, v in res["conditions"].items()}
        print(f"[{n + 1}/{len(todo)}] {job['id']} acc={acc} adapt={res['timing']['adaptation_s']:.1f}s "
              f"wall={res['wall_s']:.0f}s" + (f" checks={res['checks']}" if job.get("smoke") else ""), flush=True)


if __name__ == "__main__":
    main()
