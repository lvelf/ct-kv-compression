"""Stage 1 conditional swaps, NLP-LR runner (GPT-2 Large): one original CT-KV trajectory per demonstration group.

Guideline: docs/experiment_guideline/CTKV_Stage1_Conditional_Demonstration_Refinement.md. The training is
study_nlplr.run_job's production path unchanged (prefill, leave-one-out + 5% KV token dropout, full-batch AdamW 1e-3,
cosine schedule over `epochs` = 200, grad clip 1.0, original loss). At every checkpoint the cache scores

  dev   job["dev"]: labelled development questions (role Q or V, from the non-test pool), or
  T     the task's test file (job["eval_test"]), in the original evaluator's order,

with the original evaluator (study_nlplr.option_losses: fp16 logits, mean answer-token loss per option). A job has dev
questions or the test file, never both: a dev job does not open the test file. Scoring restores the training RNG, so
the trajectory does not depend on which checkpoints are scored. Gold labels are copied to the output for the offline
selection (dev) or statistics (T); they never enter scoring or training.

Output: questions [{qid, role, gold, options}], dropped (questions that do not fit behind the prefix),
checkpoints[step] {loss [[per option]], cumulative_adapt_s, eval_s {role: s}}, timing, train_losses.
Usage (from context-tuning/): .venv/bin/python ../experiments/ctkv_stage1_conditional_swaps/swap_nlplr.py JOBS.jsonl [--only PREFIX]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import use  # noqa: E402

use("ctkv_accuracy_study", "ctkv_stage3_round1")

import argparse
import gc
import json
import os
import time
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from data_utils import GSDataset, collate_fn_gs
from stage3_nlplr import load_model, rng_state, set_rng_state
from study_nlplr import LR, TOKEN_DROPOUT, build_eval, load_tests, option_losses, set_all_seeds


def run_job(job, model, tokenizer):
    set_all_seeds(job.get("seed", 0))
    task, demos = job["task"], job["demos"]
    pad_id = tokenizer.pad_token_id
    device = next(model.parameters()).device
    T = job.get("epochs", 200)
    cps = sorted(set(job["checkpoints"]))
    stop_at = job.get("stop_at") or max(cps)
    assert job.get("loss", "raw") == "raw" and max(cps) <= stop_at <= T
    assert not (job.get("dev") and job.get("eval_test")), "a job scores dev questions or the test file, not both"
    res = dict(id=job["id"], task=task, epochs=T, stop_at=stop_at, checkpoint_steps=cps, meta=job.get("meta", {}),
               cache_key=job.get("cache_key"), demo_pool_ids=[d.get("pool_id") for d in demos],
               demo_labels=[d["output"] for d in demos], checkpoints={}, timing={})

    t0 = time.perf_counter()
    if job.get("eval_test"):
        tests = load_tests(task)
        role = {i: "T" for i, _ in tests}
    else:
        tests = [(d["qid"], {k: d[k] for k in ("input", "output", "options")}) for d in job.get("dev", [])]
        role = {d["qid"]: d["role"] for d in job.get("dev", [])}
    prefix_ids, starts, items = build_eval(tokenizer, demos, tests)
    P = int(prefix_ids.shape[0])
    questions, slices = [], []
    for n, it in enumerate(items):
        if not questions or questions[-1]["qid"] != it["test_id"]:
            questions.append(dict(qid=it["test_id"], role=role[it["test_id"]], gold=it["correct"], options=[]))
            slices.append([n, n])
        questions[-1]["options"].append(it["option"])
        slices[-1][1] = n + 1
    assert len({q["qid"] for q in questions}) == len(questions)
    kept = {q["qid"] for q in questions}
    res["questions"] = questions
    res["dropped"] = [i for i, _ in tests if i not in kept]
    res["n_questions"], res["prefix_len"] = len(questions), P
    roles = sorted({q["role"] for q in questions})
    by_role = {r: [n for n, q in enumerate(questions) if q["role"] == r] for r in roles}
    res["timing"]["build_s"] = time.perf_counter() - t0

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t_adapt = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        kv = model(input_ids=prefix_ids.unsqueeze(0).to(device)).past_key_values
    kv = tuple((k.detach().to(torch.bfloat16).clone(), v.detach().to(torch.bfloat16).clone()) for k, v in kv)
    torch.cuda.synchronize()
    res["timing"]["prefill_s"] = time.perf_counter() - t_adapt
    eval_time = 0.0
    kv_len = kv[0][0].shape[2]

    def checkpoint(step):
        nonlocal eval_time
        torch.cuda.synchronize()
        cum = time.perf_counter() - t_adapt - eval_time
        s = time.perf_counter()
        loss, secs = [None] * len(questions), {}
        for r in roles:                      # each role is scored on its own, so its time is its own
            a = time.perf_counter()
            sub = [x for n in by_role[r] for x in items[slices[n][0]:slices[n][1]]]
            ls = option_losses(model, kv, P, sub, pad_id)
            torch.cuda.synchronize()
            secs[r] = time.perf_counter() - a
            k = 0
            for n in by_role[r]:
                m = slices[n][1] - slices[n][0]
                loss[n] = ls[k:k + m]
                k += m
        pred = [q["options"][int(np.argmin(l))] for q, l in zip(questions, loss)]
        acc = {r: float(np.mean([pred[n] == questions[n]["gold"] for n in by_role[r]])) for r in roles}
        res["checkpoints"][str(step)] = dict(step=step, cumulative_adapt_s=cum, eval_s=secs, loss=loss, accuracy=acc)
        torch.cuda.synchronize()
        eval_time += time.perf_counter() - s

    if 0 in cps:
        checkpoint(0)
    losses, step_s = [], []
    if stop_at > 0:
        params = [x for layer in kv for x in layer]
        for p in params:
            p.requires_grad_(True)
        gs = GSDataset(demonstration_pairs={i: p for i, p in enumerate(demos)}, tokenizer=tokenizer, pad_side="right",
                       past_kv_len=P)
        batch_size = len(gs)
        res["train_examples"] = batch_size
        loader = DataLoader(gs, batch_size=batch_size, shuffle=True, collate_fn=partial(collate_fn_gs, dataset=gs),
                            drop_last=False, num_workers=0)
        optim = torch.optim.AdamW([{"params": params, "lr": LR}], weight_decay=0.0)
        sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=0, num_training_steps=T)
        model.train()
        for step in range(1, stop_at + 1):
            torch.cuda.synchronize()
            t_step = time.perf_counter()
            step_loss = 0.0
            for batch in loader:
                ids = batch["input_ids"].to(device)
                amask = batch["attention_mask"].to(device)
                labels = batch["label_ids"].to(device)
                ex_idx = batch["example_idx"]
                bs = ids.shape[0]
                kv_mask = torch.ones((bs, kv_len), device=device, dtype=torch.int64)
                bkv = tuple((k.expand(bs, -1, -1, -1), v.expand(bs, -1, -1, -1)) for k, v in kv)
                for b, idx in enumerate(ex_idx):
                    kv_mask[b, starts[idx]:(starts[idx + 1] if idx < len(starts) - 1 else kv_len)] = 0
                if TOKEN_DROPOUT:
                    drop = (torch.rand_like(kv_mask, dtype=torch.float) > TOKEN_DROPOUT).float()
                    kv_mask = (kv_mask * drop).long()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pos = torch.zeros((bs, ids.shape[1]), device=device, dtype=torch.int64)
                    for row, n in zip(pos, amask.sum(1)):
                        row[:n] = torch.arange(P, P + n, device=device)
                    embeds = model.transformer.wte(ids)
                    out = model(inputs_embeds=embeds, attention_mask=torch.cat([kv_mask, amask], dim=1), labels=labels,
                                use_cache=True, past_key_values=bkv, position_ids=pos)
                    loss = out.loss * bs / batch_size
                loss.backward()
                step_loss += loss.item()
            losses.append(step_loss)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            sched.step()
            optim.zero_grad()
            torch.cuda.synchronize()
            step_s.append(time.perf_counter() - t_step)
            if step in cps:
                st = rng_state()
                model.eval()
                for p in params:
                    p.requires_grad_(False)
                checkpoint(step)
                for p in params:
                    p.requires_grad_(True)
                model.train()
                set_rng_state(st)
        model.eval()
        for p in params:
            p.requires_grad_(False)
        res["optimizer_steps"], res["scheduler_steps"] = len(step_s), sched.last_epoch
        del optim, sched
    torch.cuda.synchronize()
    res["timing"]["adapt_s"] = time.perf_counter() - t_adapt - eval_time
    res["timing"]["eval_s_total"] = eval_time
    res["timing"]["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2**20
    res["timing"]["step_s_median"] = float(np.median(step_s)) if step_s else None
    res["train_losses"] = losses
    del kv
    gc.collect()
    torch.cuda.empty_cache()
    return res


def validate(res, job):
    assert sorted(int(k) for k in res["checkpoints"]) == res["checkpoint_steps"]
    assert res.get("optimizer_steps", 0) == res["stop_at"]
    for k, cp in res["checkpoints"].items():
        assert len(cp["loss"]) == res["n_questions"], k
        assert all(len(a) == len(q["options"]) and np.isfinite(a).all() for a, q in zip(cp["loss"], res["questions"])), k
    if not job.get("eval_test"):
        assert all(q["role"] in ("Q", "V") for q in res["questions"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]
    if a.only:
        jobs = [j for j in jobs if j["id"].startswith(a.only)]
    todo = [j for j in jobs if not os.path.exists(j["out"])]
    print(f"{len(jobs)} jobs, {len(todo)} to run", flush=True)
    if not todo:
        return
    model, tokenizer = load_model()
    for n, job in enumerate(todo):
        if os.path.exists(job["out"]):
            continue
        t = time.time()
        for attempt in range(3):
            try:
                res = run_job(job, model, tokenizer)
                break
            except torch.cuda.OutOfMemoryError:
                if attempt == 2:
                    raise
                print(f"OOM on {job['id']}, retry {attempt + 1} after 60 s", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                time.sleep(60)
        res["wall_s"] = time.time() - t
        res["env"] = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), python=sys.version.split()[0])
        validate(res, job)
        os.makedirs(os.path.dirname(job["out"]) or ".", exist_ok=True)
        tmp = job["out"] + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, job["out"])
        acc = {k: {r: round(v * 100, 1) for r, v in cp["accuracy"].items()} for k, cp in res["checkpoints"].items()}
        print(f"[{n + 1}/{len(todo)}] {job['id']} nq={res['n_questions']} dropped={len(res['dropped'])} acc={acc} "
              f"adapt={res['timing']['adapt_s']:.1f}s wall={res['wall_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
