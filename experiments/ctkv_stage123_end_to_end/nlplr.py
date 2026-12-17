"""NLP-LR side of the Stage 1 + 2 + 3 end-to-end run: GPT-2 Large, 21 tasks, 16-shot, seeds 1000-1009.

The training loop is stage3_nlplr.run_job (prefill, leave-one-out + 5% token dropout, full-batch AdamW 1e-3, weight decay 0,
clip 1, cosine schedule over 200 steps, optimizer seed 0, production SDPA) with an independent copy of the cache taken
after optimizer step 50. D_prune removes half of the prefix positions once, after prefill and before the first update,
by stage2_nlplr.answer_attention; K and V of every layer are index_selected with the same indices, leave-one-out masks
the kept positions of the predicted demonstration, and new tokens keep the position offset of the full prefix.
Valid training demonstrations and test questions are determined with the full prefix length; every endpoint is scored on
the frozen common test IDs by the lowest mean token NLL over the options.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import use  # noqa: E402

use("ctkv_accuracy_study", "ctkv_refinement", "ctkv_stage2", "ctkv_stage3_round1")

import json
import os
import time
import traceback
from collections import Counter, defaultdict
from functools import partial

from common import (BUDGET, CT, NLPLR_SEEDS, REPO, SHOTS, SMOKE, SMOKE_SEED, STEPS, gpu_others, log_failure, raw_path,
                    traj_order, write_json)

T_FULL, T_MID = STEPS["nlplr"]
K_SHOTS = SHOTS["nlplr"]
JOBS = REPO / "results/ctkv_refinement/nlplr_jobs.jsonl"
COMMON = REPO / "results/ctkv_refinement/common_test_ids.json"
POOLS = REPO / "results/ctkv_accuracy_study/nlp_lr/e0/jobs_e0.jsonl"


def imports(gpu=True):
    global torch, np, DataLoader, get_cosine_schedule_with_warmup, GSDataset, collate_fn_gs, parse_pairs, tokenize
    global LR, TOKEN_DROPOUT, build_eval, evaluate, load_tests, set_all_seeds, answer_attention, load_model, Selector
    os.chdir(CT)                                   # the NLP-LR code reads ./metaicl-data, ./config and ./.cache
    from refine import Selector
    if not gpu:
        return
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from transformers import get_cosine_schedule_with_warmup
    from data_utils import GSDataset, collate_fn_gs, parse_pairs, tokenize
    from study_nlplr import LR, TOKEN_DROPOUT, build_eval, evaluate, load_tests, set_all_seeds
    from stage2_nlplr import answer_attention
    from stage3_nlplr import load_model


def frozen_jobs():
    jobs = {}
    for line in open(JOBS):
        j = json.loads(line)
        if j["meta"]["arm"] in "AD":
            assert j["loss"] == "raw" and j["epochs"] == T_FULL and j["seed"] == 0
            jobs[(j["task"], j["meta"]["seed"], j["meta"]["arm"])] = j
    return jobs


def task_list(jobs):
    return sorted({k[0] for k in jobs})


def units(wave, jobs):
    tasks = task_list(jobs)
    if wave == "smoke":
        return [(t, SMOKE_SEED) for t in SMOKE["nlplr"]]
    if wave == "first":
        return [(t, NLPLR_SEEDS[0]) for t in tasks]
    return [(t, s) for s in NLPLR_SEEDS[1:] for t in tasks]


def all_units(jobs):
    return units("first", jobs) + units("rest", jobs)


def pools():
    """Support pool of every task, as benchmark_plan.py assembled it for the frozen selection."""
    out = defaultdict(dict)
    for line in open(POOLS):
        job = json.loads(line)
        for r in job["demos"]:
            if r["pool_id"] is not None:
                out[job["task"]].setdefault(r["pool_id"], r)
    return out


def selection(task, pool, seed):
    """Re-run the Stage 1 selector on the task's pool to time it; the IDs must equal the frozen jobs'."""
    import hashlib
    cfg = json.load(open(CT / "config/tasks" / f"{task}.json"))
    kind = {"classification": "classification", "multi-choice": "local_choice"}[cfg["task_type"]]
    rows = [dict(r, id=str(i)) for i, r in pool.items()]
    t = time.perf_counter()
    sel = Selector(rows, kind)
    res = sel.select(K_SHOTS, seed)
    d_s = time.perf_counter() - t
    t = time.perf_counter()
    ids = sorted(r["id"] for r in rows)
    rank = lambda stream: sorted(ids, key=lambda i: hashlib.sha256(json.dumps([seed, stream, i], ensure_ascii=False).encode()).digest())
    kept = set(rank("draw")[:K_SHOTS])
    a = [i for i in rank("display") if i in kept]
    a_s = time.perf_counter() - t
    assert a == res["arms"]["A"]["ids"]
    return dict(kind=sel.kind, A=dict(ids=[int(i) for i in a], select_s=a_s),
                D=dict(ids=[int(i) for i in res["arms"]["D"]["ids"]], select_s=d_s))


def trajectory(model, tokenizer, job, traj, select_s, common, T=T_FULL, mid=T_MID, limit=None):
    arm, prune = traj.split("_")[0], traj.endswith("prune")
    assert job["meta"]["arm"] == arm
    set_all_seeds(job["seed"])
    task, demos = job["task"], job["demos"]
    pad_id, device = tokenizer.pad_token_id, next(model.parameters()).device
    tests = load_tests(task)
    prefix_ids, starts, items = build_eval(tokenizer, demos, tests)
    P = int(prefix_ids.shape[0])
    if common is not None:
        items = [x for x in items if x["test_id"] in common]
        assert {x["test_id"] for x in items} == common, (task, len(common))
    if limit:
        items = items[:limit]
    owner = torch.full((P,), -1, dtype=torch.long)
    for i, s in enumerate(starts):
        owner[s:starts[i + 1] if i < len(starts) - 1 else P] = i
    owner = owner.to(device)
    # demonstration encoding: the prompt prefix and the training examples (valid examples are decided with the full P)
    torch.cuda.synchronize()
    t = time.perf_counter()
    tiny = {"input": "a", "output": "b", "options": ["b"], "task": demos[0].get("task")}
    probe = parse_pairs(pairs=demos + [tiny], tokenizer=tokenizer, delimiter_token_id=tokenize(" ", tokenizer), is_train=False)
    gs = GSDataset(demonstration_pairs={i: p for i, p in enumerate(demos)}, tokenizer=tokenizer, pad_side="right", past_kv_len=P)
    encode_s = time.perf_counter() - t
    assert probe is not None and torch.equal(probe[6], prefix_ids)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_adapt = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        kv = model(input_ids=prefix_ids.unsqueeze(0).to(device)).past_key_values
    kv = tuple((k.detach().to(torch.bfloat16).clone(), v.detach().to(torch.bfloat16).clone()) for k, v in kv)
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_adapt
    full_bytes = sum(x.numel() * x.element_size() for layer in kv for x in layer)
    n_demo = int((owner >= 0).sum())
    retained = None
    if prune:
        score = answer_attention(model, kv, P, gs, starts, device)
        demo_pos = (owner >= 0).nonzero().flatten()
        keep = max(1, int(BUDGET * n_demo))
        top = torch.argsort(score[demo_pos], descending=True, stable=True)[:keep]
        idx = torch.cat([(owner < 0).nonzero().flatten(), demo_pos[top]]).sort().values
        kv = tuple((k.index_select(2, idx).contiguous(), v.index_select(2, idx).contiguous()) for k, v in kv)
        owner = owner[idx]
        retained = idx.tolist()
        assert kv[0][0].shape[2] == P - n_demo + keep > 0
        del score
    torch.cuda.synchronize()
    prune_s = time.perf_counter() - t_adapt - prefill_s
    kv_len = kv[0][0].shape[2]

    set_all_seeds(job["seed"])                      # the same training stream whether or not the cache was pruned
    params = [x for layer in kv for x in layer]
    for p in params:
        p.requires_grad_(True)
    batch_size = len(gs)
    loader = DataLoader(gs, batch_size=batch_size, shuffle=True, collate_fn=partial(collate_fn_gs, dataset=gs),
                        drop_last=False, num_workers=0)
    optim = torch.optim.AdamW([{"params": params, "lr": LR}], weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(optim, num_warmup_steps=0, num_training_steps=T)
    model.train()
    losses, snap, excluded = [], {}, 0.0
    for step in range(1, T + 1):
        step_loss = 0.0
        for batch in loader:
            ids = batch["input_ids"].to(device)
            amask = batch["attention_mask"].to(device)
            labels = batch["label_ids"].to(device)
            bs = ids.shape[0]
            kv_mask = torch.ones((bs, kv_len), device=device, dtype=torch.int64)
            for b, i in enumerate(batch["example_idx"]):
                kv_mask[b, owner == int(i)] = 0
            if TOKEN_DROPOUT:
                drop = (torch.rand_like(kv_mask, dtype=torch.float) > TOKEN_DROPOUT).float()
                kv_mask = (kv_mask * drop).long()
            bkv = tuple((k.expand(bs, -1, -1, -1), v.expand(bs, -1, -1, -1)) for k, v in kv)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pos = torch.zeros((bs, ids.shape[1]), device=device, dtype=torch.int64)
                for row, n in zip(pos, amask.sum(1)):
                    row[:n] = torch.arange(P, P + n, device=device)
                out = model(inputs_embeds=model.transformer.wte(ids), attention_mask=torch.cat([kv_mask, amask], dim=1),
                            labels=labels, use_cache=True, past_key_values=bkv, position_ids=pos)
                loss = out.loss * bs / batch_size
            loss.backward()
            step_loss += loss.item()
            del out
        losses.append(step_loss)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optim.step()
        sched.step()
        optim.zero_grad()
        if step == mid and arm == "D":
            torch.cuda.synchronize()
            snap["adapt_s"] = time.perf_counter() - t_adapt
            snap["kv"] = tuple((k.detach().clone(), v.detach().clone()) for k, v in kv)
            torch.cuda.synchronize()
            excluded += time.perf_counter() - t_adapt - snap["adapt_s"]
    torch.cuda.synchronize()
    adapt_s = time.perf_counter() - t_adapt - excluded
    peak = torch.cuda.max_memory_allocated()
    model.eval()
    for p in params:
        p.requires_grad_(False)
    assert all(np.isfinite(losses)) and sched.last_epoch == T
    del optim, sched

    def endpoint(name, cache, steps, a_s):
        size = sum(x.numel() * x.element_size() for layer in cache for x in layer)
        torch.cuda.synchronize()
        t = time.perf_counter()
        score, rows = evaluate(model, cache, P, items, pad_id, task)
        torch.cuda.synchronize()
        eval_s = time.perf_counter() - t
        return dict(endpoint=name, steps=steps, cache_positions=cache[0][0].shape[2], cache_bytes=size, cache_mib=size / 2 ** 20,
                    select_s=select_s, encode_s=encode_s, prefill_s=prefill_s, prune_s=prune_s, update_s=a_s - prefill_s - prune_s,
                    adapt_s=a_s, ready_s=select_s + encode_s + a_s, eval_s=eval_s, total_s=select_s + encode_s + a_s + eval_s,
                    n_questions=len(rows), n_items=len(items), runner_score=score,
                    accuracy=float(np.mean([r[1] == r[2] for r in rows])), rows=rows)

    ends, moved = {}, None
    if arm == "D":
        moved = sum(int((a != b).sum()) for la, lb in zip(snap["kv"], kv) for a, b in zip(la, lb)) / sum(x.numel() for layer in kv for x in layer)
        ends["mid"] = endpoint("mid", snap["kv"], mid, snap["adapt_s"])
    ends["end"] = endpoint("end", kv, T, adapt_s)
    result = dict(bench="nlplr", task=task, seed=job["meta"]["seed"], trajectory=traj, demo_arm=arm, pruned=prune,
                  stage1_job=job["id"], demo_pool_ids=[d.get("pool_id") for d in demos], demo_labels=[d["output"] for d in demos],
                  effective_shots=len(gs), prefix_tokens=P, n_demo_tokens=n_demo, n_retained_positions=kv_len,
                  retained_positions=retained, full_cache_mib=full_bytes / 2 ** 20, schedule_steps=T,
                  snapshot_step=mid if arm == "D" else None, entries_changed_after_snapshot=moved, loss_per_step=losses, peak_train_mib=peak / 2 ** 20, endpoints=ends)
    del kv, snap, params
    torch.cuda.empty_cache()
    return result


def plan():
    imports(gpu=False)
    jobs = frozen_jobs()
    common = json.load(open(COMMON))
    tasks = task_list(jobs)
    assert len(tasks) == 21 == len(common) and all((t, s, a) in jobs for t in tasks for s in NLPLR_SEEDS for a in "AD")
    pool, same, out = pools(), 0, {}
    for t in tasks:
        fam = Counter()
        for s in NLPLR_SEEDS:
            sel = selection(t, pool[t], s)
            for a in "AD":
                assert sel[a]["ids"] == [d["pool_id"] for d in jobs[(t, s, a)]["demos"]], (t, s, a)
                same += 1
            fam[sel["kind"]] += 1
        out[t] = dict(family=common[t]["family"], n_common=len(common[t]["common_ids"]), pool=len(pool[t]), selector_kind=list(fam))
    n_q = sum(v["n_common"] for v in out.values())
    n_units = len(tasks) * len(NLPLR_SEEDS)
    return dict(tasks=out, selections_equal_to_frozen=same, units=n_units, trajectories=3 * n_units, endpoints=5 * n_units,
                predictions=5 * n_q * len(NLPLR_SEEDS), common_questions=n_q,
                classification=sum(v["family"] == "clf" for v in out.values()), multiple_choice=sum(v["family"] == "mc" for v in out.values()))


def run(wave, tasks=None):
    imports()
    others = gpu_others()
    assert not others, f"the GPU is shared with {others}; timing needs it alone"
    jobs = frozen_jobs()
    common = {t: set(v["common_ids"]) for t, v in json.load(open(COMMON)).items()}
    pool = pools()
    todo = [(t, s) for t, s in units(wave, jobs) if tasks is None or t in tasks]
    todo = [(t, s) for t, s in todo if not all(raw_path("nlplr", t, s, x).exists() for x in traj_order(s))]
    print(f"nlplr {wave}: {len(todo)} task x seed units to run", flush=True)
    if not todo:
        return
    model, tokenizer = load_model()
    env = dict(torch=torch.__version__, gpu=torch.cuda.get_device_name(), python=sys.version.split()[0],
               model="openai-community/gpt2-large", dtype="bfloat16", attention="sdpa (production)")
    first = jobs[(todo[0][0], todo[0][1], "D")]     # warm-up, not recorded: a short run of both cache variants
    for traj in ("D_full", "D_prune"):
        trajectory(model, tokenizer, first, traj, 0.0, None, T=8, mid=4, limit=64)
    for attempt in (1, 2):
        failed = []
        for n, (task, seed) in enumerate(todo):
            sel = selection(task, pool[task], seed)
            for order, traj in enumerate(traj_order(seed)):
                path = raw_path("nlplr", task, seed, traj)
                if path.exists():
                    continue
                arm = traj.split("_")[0]
                job = jobs[(task, seed, arm)]
                assert sel[arm]["ids"] == [d["pool_id"] for d in job["demos"]], (task, seed, arm)
                try:
                    t = time.perf_counter()
                    res = trajectory(model, tokenizer, job, traj, sel[arm]["select_s"], common[task])
                    res.update(order_in_unit=order, wall_s=time.perf_counter() - t, env=env, gpu_alone=not gpu_others(),
                               selector_kind=sel["kind"])
                    write_json(path, res)
                    acc = {k: round(100 * v["accuracy"], 1) for k, v in res["endpoints"].items()}
                    e = res["endpoints"]["end"]
                    print(f"[{n + 1}/{len(todo)}] nlplr {task} s{seed} {traj}: {acc} cache {e['cache_mib']:.1f} MiB "
                          f"ready {e['ready_s']:.1f}s eval {e['eval_s']:.1f}s peak {res['peak_train_mib']:.0f} MiB", flush=True)
                except Exception:
                    err = traceback.format_exc()
                    print(f"FAILED nlplr {task} s{seed} {traj} (attempt {attempt})\n{err}", flush=True)
                    log_failure("nlplr", task, seed, traj, err)
                    failed.append((task, seed))
                    torch.cuda.empty_cache()
        todo = sorted(set(failed))
        if not todo:
            break
    print(f"nlplr {wave} done; still failing: {todo}", flush=True)
