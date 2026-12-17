"""BBH side of the Stage 1 + 2 + 3 end-to-end run: Llama-3-8B-Instruct, 27 configurations, 10-shot.

Per task x seed, three trajectories with the kit's fit (Adam 1e-3, cosine over 16 steps, 10% token dropout, leave-one-out,
microbatch 2, K and V, optimizer seed 0) and decode:
  A_full   random demonstrations (the Selector's seeded draw), full cache                         -> baseline (step 16)
  D_full   Selector arm D, full cache                                                             -> s1 (16), s13 (8)
  D_prune  Selector arm D, answer_attention physical pruning to 50% of the demonstration positions -> s12 (16), s123 (8)
The step-8 endpoint is an independent copy of the cache taken inside the 16-step run (the schedule is not shortened).
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import use  # noqa: E402

use("bbh_kit", "ctkv_bbh27_head_selection", "ctkv_p2d_pilot", "ctkv_refinement")

import hashlib
import json
import time
import traceback
from collections import Counter

from common import (BBH_BOOLEAN_SEEDS, BBH_SEEDS, BUDGET, CT, FIXED_LABEL_FORMATS, REPO, SHOTS, SMOKE, SMOKE_SEED, STEPS,
                    gpu_others, log_failure, raw_path, traj_order, write_json)

T, MID = STEPS["bbh"]
K_SHOTS = SHOTS["bbh"]


def imports(gpu=True):
    global torch, B, K, p2d_run, worker, encode_example, encode_instruction, env_meta, load_model, model_fingerprint, Selector
    import torch
    import bbh27_run as B
    import p2d_run
    from p2d_lib import encode_example, encode_instruction, env_meta, load_model, model_fingerprint, worker
    from bbh_eval import ctkv as K
    from refine import Selector


def units(wave):
    tasks = list(B.TASKS)
    if wave == "smoke":
        return [(t, SMOKE_SEED) for t in SMOKE["bbh"]]
    if wave == "first":
        return [(t, BBH_SEEDS[0]) for t in tasks]
    rest = [(t, s) for s in BBH_SEEDS[1:] for t in tasks]
    return rest + [("boolean_expressions", s) for s in BBH_BOOLEAN_SEEDS if s not in BBH_SEEDS]


def all_units():
    return units("first") + units("rest")


def random_draw(ids, k, seed):
    """Arm A exactly as refine.Selector builds it (seeded draw, seeded display order), without features or candidates."""
    ids = sorted(ids)
    rank = lambda stream: sorted(ids, key=lambda i: hashlib.sha256(json.dumps([seed, stream, i], ensure_ascii=False).encode()).digest())
    kept = set(rank("draw")[:k])
    return [i for i in rank("display") if i in kept]


def selection(task, data, seed):
    """Stage 1: arms A and D from the 50-example support pool, with the wall time of each choice."""
    rows = data["rows"]
    kind = "classification" if data["spec"][1] in FIXED_LABEL_FORMATS else "open"
    pool = [dict(id=str(i), input=rows[i]["input"], output=rows[i]["target"]) for i in data["pool"]]
    t = time.perf_counter()
    sel = Selector(pool, kind)
    res = sel.select(K_SHOTS, seed)
    d_s = time.perf_counter() - t
    t = time.perf_counter()
    a = random_draw([r["id"] for r in pool], K_SHOTS, seed)
    a_s = time.perf_counter() - t
    assert a == res["arms"]["A"]["ids"], (task, seed)
    out = dict(kind=sel.kind, pool_counts=res["pool_counts"], quota=res["quota"])
    for arm, secs in (("A", a_s), ("D", d_s)):
        ids = [int(i) for i in res["arms"][arm]["ids"]]
        assert len(ids) == K_SHOTS == len(set(ids)) and set(ids) <= set(data["pool"]) and not set(ids) & set(data["test"])
        out[arm] = dict(ids=ids, select_s=secs, labels=dict(sorted(Counter(rows[i]["target"] for i in ids).items())),
                        feature_distance=res["arms"][arm]["feature_distance"], label_tv=res["arms"][arm]["label_tv"])
    return out


def checksum(prefix):
    h = hashlib.sha256()
    for k, v in prefix.layers:
        h.update(k.contiguous().view(torch.int16).cpu().numpy().tobytes())
        h.update(v.contiguous().view(torch.int16).cpu().numpy().tobytes())
    return h.hexdigest()


def trajectory(model, tok, task, data, seed, traj, sel, check=False, limit=None):
    arm, prune = traj.split("_")[0], traj.endswith("prune")
    ids, select_s = sel[arm]["ids"], sel[arm]["select_s"]
    rows, spec = data["rows"], data["spec"]
    torch.cuda.synchronize()
    t = time.perf_counter()
    inst = encode_instruction(tok, task, spec)
    demos = [encode_example(tok, rows[i]["input"], rows[i]["target"]) for i in ids]
    encode_s = time.perf_counter() - t
    test, prefix_sha = p2d_run.test_questions(tok, data, inst, demos, ids, model.config.max_position_embeddings)
    test = test[:limit]
    eos, newline = p2d_run.stop_ids(model, tok)
    n_inst, n_demo = len(inst), sum(len(d[0]) for d in demos)
    snap = {}

    def on_checkpoint(step, prefix):
        torch.cuda.synchronize()
        snap["elapsed"] = time.perf_counter() - snap["t0"]            # prefill + pruning + MID updates, before the copy
        snap["prefix"] = K.Prefix(tuple((k.clone(), v.clone()) for k, v in prefix.layers), prefix.original_length)
        snap["step"] = step

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    snap["t0"] = time.perf_counter()
    prefix, meta = K.fit(model, inst, demos, "answer_attention" if prune else "full", BUDGET if prune else 1.0,
                         optimizer_seed=0, selection_seed=0, steps=T, microbatch=2, eos_ids=eos, newline_ids=newline,
                         train_scope="kv", checkpoint_steps=(MID,) if arm == "D" else (),
                         on_checkpoint=on_checkpoint if arm == "D" else None)
    assert len(meta["loss_per_step"]) == T and prefix.original_length == n_inst + n_demo
    kept = max(1, int(BUDGET * n_demo)) if prune else n_demo
    assert meta["n_retained_demo_tokens"] == kept and prefix.layers[0][0].shape[2] == n_inst + kept > n_inst
    prefill_s, prune_s = meta["prefix_init_seconds"], meta["selection_seconds"]

    def endpoint(name, cache, steps, adapt_s):
        n_pos = cache.layers[0][0].shape[2]
        assert all(k.shape[2] == n_pos == v.shape[2] for k, v in cache.layers) and cache.original_length == n_inst + n_demo
        size = sum(x.numel() * x.element_size() for layer in cache.layers for x in layer)
        before = checksum(cache) if check else None
        torch.cuda.synchronize()
        t = time.perf_counter()
        records = worker.evaluate(task, spec[1], test, lambda q: K.decode(model, tok, cache, q, spec[2]))
        torch.cuda.synchronize()
        eval_s = time.perf_counter() - t
        out = dict(endpoint=name, steps=steps, cache_positions=n_pos, cache_bytes=size, cache_mib=size / 2 ** 20,
                   select_s=select_s, encode_s=encode_s, prefill_s=prefill_s, prune_s=prune_s,
                   update_s=adapt_s - prefill_s - prune_s, adapt_s=adapt_s, ready_s=select_s + encode_s + adapt_s,
                   eval_s=eval_s, total_s=select_s + encode_s + adapt_s + eval_s, n_questions=len(records),
                   scores=worker.scores(task, records), rows=records)
        if check:
            out["cache_unchanged_by_eval"] = checksum(cache) == before
        return out

    ends, moved = {}, None
    if arm == "D":
        assert snap["step"] == MID
        # share of cache entries that still change between the snapshot and the end of the schedule
        moved = sum(int((a != b).sum()) for la, lb in zip(snap["prefix"].layers, prefix.layers) for a, b in zip(la, lb)) / \
            sum(x.numel() for layer in prefix.layers for x in layer)
        ends["mid"] = endpoint("mid", snap["prefix"], MID, snap["elapsed"])
    ends["end"] = endpoint("end", prefix, T, meta["adaptation_seconds"])
    result = dict(bench="bbh", task=task, seed=seed, trajectory=traj, demo_arm=arm, pruned=prune, demo_ids=ids,
                  demo_labels=[rows[i]["target"] for i in ids], selector=dict(kind=sel["kind"], **{k: v for k, v in sel[arm].items() if k != "ids"}),
                  test_ids=[q[0] for q in test], prompt_prefix_sha256=prefix_sha, n_instruction_tokens=n_inst,
                  n_demo_tokens=n_demo, n_retained_demo_tokens=kept, retained_demo_positions=meta["retained_demo_indices"] if prune else None,
                  schedule_steps=T, snapshot_step=MID if arm == "D" else None, entries_changed_after_snapshot=moved, loss_per_step=meta["loss_per_step"],
                  peak_train_mib=meta["adaptation_peak_allocated_bytes"] / 2 ** 20, fit=meta, endpoints=ends)
    del prefix, snap
    return result


def plan():
    """Selections for every task x seed (CPU only), checked against the frozen Boolean selection."""
    imports(gpu=False)
    man = B.manifest()
    frozen = {(r["seed"], r["arm"]): r["ids"] for r in map(json.loads, open(REPO / "results/ctkv_refinement/selection.jsonl"))
              if r["family"] == "bbh"}
    out, checked = {}, 0
    for task in B.TASKS:
        data = B.task_data(task, man)
        seeds = BBH_BOOLEAN_SEEDS if task == "boolean_expressions" else BBH_SEEDS
        out[task] = dict(n_test=len(data["test"]), answer_format=data["spec"][1], generation_length=data["spec"][2], seeds={})
        for seed in seeds:
            s = selection(task, data, seed)
            out[task]["kind"] = s["kind"]
            out[task]["seeds"][str(seed)] = {a: dict(ids=s[a]["ids"], labels=s[a]["labels"], feature_distance=s[a]["feature_distance"]) for a in "AD"}
            if task == "boolean_expressions":
                assert s["A"]["ids"] == frozen[(seed, "A")] and s["D"]["ids"] == frozen[(seed, "D")], seed
                checked += 1
    n_units = sum(len(v["seeds"]) for v in out.values())
    n_pred = sum(v["n_test"] * len(v["seeds"]) for v in out.values()) * 5
    return dict(tasks=out, boolean_selections_equal_to_frozen=checked, units=n_units, trajectories=3 * n_units,
                endpoints=5 * n_units, predictions=n_pred, test_items_per_round=sum(v["n_test"] for v in out.values()),
                manifest_sha256=hashlib.sha256(worker.MANIFEST.read_bytes()).hexdigest())


def run(wave, tasks=None):
    imports()
    others = gpu_others()
    assert not others, f"the GPU is shared with {others}; timing needs it alone"
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    man = B.manifest()
    plan_sel = json.loads((REPO / "results/ctkv_stage123_end_to_end/plan.json").read_text())["bbh"]["tasks"]
    todo = [(t, s) for t, s in units(wave) if tasks is None or t in tasks]
    todo = [(t, s) for t, s in todo if not all(raw_path("bbh", t, s, x).exists() for x in traj_order(s))]
    print(f"bbh {wave}: {len(todo)} task x seed units to run", flush=True)
    if not todo:
        return
    # warm-up, not recorded: both cache variants and the decode path
    data = B.task_data("boolean_expressions", man)
    warm = selection("boolean_expressions", data, 999)
    for traj in ("A_full", "D_prune"):
        trajectory(model, tok, "boolean_expressions", data, 999, traj, warm, limit=20)
    cache = {}
    for attempt in (1, 2):
        failed = []
        for n, (task, seed) in enumerate(todo):
            data = cache.setdefault(task, B.task_data(task, man))
            sel = selection(task, data, seed)
            assert {a: sel[a]["ids"] for a in "AD"} == {a: plan_sel[task]["seeds"][str(seed)][a]["ids"] for a in "AD"}, (task, seed)
            for order, traj in enumerate(traj_order(seed)):
                path = raw_path("bbh", task, seed, traj)
                if path.exists():
                    continue
                try:
                    t = time.perf_counter()
                    res = trajectory(model, tok, task, data, seed, traj, sel, check=wave == "smoke")
                    res.update(order_in_unit=order, wall_s=time.perf_counter() - t, env=env_meta(model),
                               base_fingerprint=fingerprint, gpu_alone=not gpu_others())
                    write_json(path, res)
                    acc = {k: round(100 * v["scores"]["accuracy"], 1) for k, v in res["endpoints"].items()}
                    e = res["endpoints"]["end"]
                    print(f"[{n + 1}/{len(todo)}] bbh {task} s{seed} {traj}: {acc} cache {e['cache_mib']:.1f} MiB "
                          f"ready {e['ready_s']:.1f}s eval {e['eval_s']:.1f}s peak {res['peak_train_mib']:.0f} MiB", flush=True)
                except Exception:
                    err = traceback.format_exc()
                    print(f"FAILED bbh {task} s{seed} {traj} (attempt {attempt})\n{err}", flush=True)
                    log_failure("bbh", task, seed, traj, err)
                    failed.append((task, seed))
                    torch.cuda.empty_cache()
        todo = sorted(set(failed))
        if not todo:
            break
    assert model_fingerprint(model) == fingerprint, "base model weights changed"
    print(f"bbh {wave} done; still failing: {todo}", flush=True)
