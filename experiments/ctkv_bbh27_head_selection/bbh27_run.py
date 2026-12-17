"""Head selection for demonstration refinement across the 27 BBH configurations.

Guideline: docs/experiment_guideline/ctkv_bbh27_head_selection.md, configuration: the JSON of the same name. This is the
completed pilot runner (experiments/ctkv_head_drift_demo_refinement/drift_run.py) with three adaptations: all 27 pinned task
files (data/bbh, verified against the manifest), arm W (26 scoring heads drawn uniformly from all 256), and a two-pass
queue (A/U/G/H first, then R/W). Folds, discovery, probing, display order and the dense fit are the pilot's functions.

  python experiments/ctkv_bbh27_head_selection/bbh27_run.py plan                 # hashes, partitions, prefix lengths; no GPU
  python experiments/ctkv_bbh27_head_selection/bbh27_run.py smoke                # Boolean seed 0 (fresh, compared with the pilot) + Penguins seed 0
  python experiments/ctkv_bbh27_head_selection/bbh27_run.py run [--tasks ...] [--seeds 0 1 2] [--passes 1 2]     # resumable

Run from the repo root with HF_HUB_OFFLINE=1.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import REPO, RESULTS, use  # noqa: E402

use("bbh_kit", "ctkv_head_drift_demo_refinement", "ctkv_p2d_pilot")

import argparse
import hashlib
import json
import random
import shutil
import time
import traceback
from collections import Counter

import numpy as np

HERE = RESULTS / "ctkv_bbh27_head_selection"   # outputs of this experiment
CFG_PATH = REPO / "docs" / "experiment_guideline" / "ctkv_bbh27_head_selection.json"
CFG = json.loads(CFG_PATH.read_text())
PILOT = RESULTS / "ctkv_head_drift_demo_refinement"
import drift_run as D  # noqa: E402  (also puts the P2D kit on sys.path and sets the step-0/16 checkpoints)
import p2d_run  # noqa: E402
from p2d_lib import (N_KV_HEADS, N_LAYERS, display_order, encode_example, encode_instruction, env_meta, load_model,  # noqa: E402
                     model_fingerprint, sha, worker, write_json)
from bbh_eval.prepare_benchmark_splits import benchmark_rows  # noqa: E402
from bbh_eval.run_llama_icl import MODEL, MODEL_REV  # noqa: E402

TASKS = CFG["data"]["task_ids"]
PILOT_TASKS = CFG["data"]["pilot_task_ids"]
SEEDS = CFG["data"]["selector_seeds"]
MASK_SEEDS = CFG["random_masks"]["seeds"]
N_SELECT = CFG["discovery"]["selected_native_heads"]
PASS = {1: CFG["queue"]["first_pass"], 2: CFG["queue"]["second_pass"]}
SLOTS = {"A": ["A"], "U": ["U"], "G": ["G"], "H": ["H"], "R": [f"R_m{m}" for m in MASK_SEEDS], "W": [f"W_m{m}" for m in MASK_SEEDS]}
DATA = HERE / "data" / "bbh"

assert (MODEL, MODEL_REV) == (CFG["model"]["id"], CFG["model"]["revision"])
assert (N_LAYERS, N_KV_HEADS, D.N_SELECT, list(D.MASK_SEEDS)) == (32, 8, N_SELECT, MASK_SEEDS)
assert (D.N_PERM, D.BLOCK, D.N_QUERY, D.PER_FOLD, D.STEPS) == (10, 5, 3, 5, CFG["adaptation"]["steps"])


def manifest():
    raw = worker.MANIFEST.read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    assert blob == CFG["data"]["manifest_git_blob"], blob
    man = json.loads(raw)
    assert sorted(man["tasks"]) == sorted(TASKS)
    assert sum(len(man["tasks"][t]["test_ids"]) for t in TASKS) == CFG["data"]["expected_total_test_items_per_seed"]
    return man


def task_data(task, man=None):
    """The pilot loader (p2d_lib.task_data) reading every pinned task file; the file bytes are verified against the
    manifest hash and the test length against the manifest entry."""
    cfg = (man or manifest())["tasks"][task]
    assert hashlib.sha256((DATA / f"{task}.json").read_bytes()).hexdigest() == cfg["sha256"], task
    rows = benchmark_rows(task, DATA)
    assert len(rows) == cfg["n_rows"]
    spec = (cfg["task_prompt"], cfg["answer_format"], cfg["generation_length"])
    pool, test = cfg["support_pool_ids"], cfg["test_ids"]
    expected = {"causal_judgement": 135, "penguins_in_a_table": 96, "snarks": 128, "sports_understanding": 198}.get(task, 200)
    assert len(test) == expected and len(pool) == CFG["data"]["support_items_per_task"], (task, len(test))
    historical = {s: cfg["seeds"][str(s)]["demo_ids"][:10] for s in SEEDS}
    used = set().union(*map(set, historical.values()))
    remainder = sorted(set(pool) - used)
    queries = sorted(random.Random(CFG["data"]["probe_split_seed"]).sample(remainder, CFG["data"]["probe_items_per_task"]))
    candidates = sorted(set(pool) - set(queries))
    assert len(candidates) == CFG["data"]["candidates_per_task"] and used <= set(candidates)
    data = dict(rows=rows, spec=spec, test=test, pool=pool, historical=historical, candidates=candidates, queries=queries)
    D.check_split(data)
    return data


def w_mask(task, fold, mask_seed):
    idx = random.Random(f"bbh27-global/{task}/{fold}/{mask_seed}").sample(range(N_LAYERS * N_KV_HEADS), N_SELECT)
    out = np.zeros((N_LAYERS, N_KV_HEADS), dtype=bool)
    out.flat[idx] = True                     # native index = layer * 8 + head
    return out


def select(root, task, seed, data, folds, disc, pr):
    """The pilot's selection (H, R, G, U, A) plus W. Written once per task/seed, before any test question is read."""
    path = root / "selections" / task / f"s{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows = data["rows"]
    h = D.scoring_masks(disc)
    masks = {"H": h}
    for m in MASK_SEEDS:
        masks[f"R_m{m}"] = [D.random_mask(h[f], task, f, m) for f in (0, 1)]
    for m in MASK_SEEDS:
        masks[f"W_m{m}"] = [w_mask(task, f, m) for f in (0, 1)]
    for name, ms in masks.items():
        assert all(int(ms[f].sum()) == N_SELECT for f in (0, 1)), name
        if name[0] in "HR":
            assert all((ms[f].sum(1) == h[f].sum(1)).all() for f in (0, 1)), name
    table, picks, flat = {}, {a: [] for a in list(masks) + ["G", "U"]}, {}
    for fold, group in enumerate(folds):
        acc = {i: [] for i in group}
        prod = {a: {i: [] for i in group} for a in masks}
        for rd in pr["rounds"]:
            if rd["fold"] != fold:
                continue
            w = np.array(rd["head_weights"])
            for d, i in enumerate(rd["demo_ids"]):
                acc[i].append(rd["accuracy"])
                for a, ms in masks.items():
                    prod[a][i].append(rd["accuracy"] * float(w[d][ms[fold]].sum()))
        assert all(len(v) == D.N_PERM for v in acc.values())
        scores = {a: {i: float(np.mean(v)) for i, v in prod[a].items()} for a in masks}
        scores["G"] = {i: float(np.mean(v)) for i, v in acc.items()}
        for a, sc in scores.items():
            ranked = sorted(group, key=lambda i: (-sc[i], i))        # ascending dataset ID on ties, also when all zero
            picks[a] += ranked[:D.PER_FOLD]
            flat.setdefault(a, []).append(dict(fold=fold, all_equal=len(set(sc.values())) == 1,
                                               tie_at_cut=sc[ranked[D.PER_FOLD - 1]] == sc[ranked[D.PER_FOLD]],
                                               distinct_scores=len(set(sc.values()))))
        picks["U"] += random.Random(f"drift-random-demos/{task}/{fold}/{seed}").sample(group, D.PER_FOLD)
        for i in group:
            table[i] = dict(id=i, fold=fold, label=rows[i]["target"], accuracy_only=scores["G"][i],
                            **{f"score_{a}": scores[a][i] for a in masks})
    arms = {a: display_order(ids, seed) for a, ids in picks.items()}
    arms["A"] = list(data["historical"][seed])
    result = dict(task=task, seed=seed, arms=arms,
                  labels={a: dict(sorted(Counter(rows[i]["target"] for i in ids).items())) for a, ids in arms.items()},
                  distinct_ordered_prompts=len({tuple(v) for v in arms.values()}), flat_scores=flat,
                  mask_overlap_with_H={a: [int((ms[f] & h[f]).sum()) for f in (0, 1)] for a, ms in masks.items() if a != "H"},
                  layers_where_R_can_differ=[int(sum(1 for l in range(N_LAYERS) if 0 < h[f][l].sum() < N_KV_HEADS)) for f in (0, 1)],
                  masks={a: [ms[f].astype(int).tolist() for f in (0, 1)] for a, ms in masks.items()},
                  candidates=[table[i] for i in sorted(table)], mean_round_accuracy=pr["mean_round_accuracy"],
                  labels_used="selectors: 40 candidates + 10 probe questions; A: 10 demonstrations")
    result["locked_sha256"] = sha(result["arms"])
    write_json(path, result)
    return result


def final(root, model, tok, task, seed, data, sel, arms, fingerprint):
    import torch
    out_dir = root / "runs" / task / f"s{seed}"
    done = {}
    for p in sorted(out_dir.glob("*.json")):
        r = json.loads(p.read_text())
        done.setdefault(tuple(r["demo_ids"]), r)
    for arm in arms:
        for slot in SLOTS[arm]:
            path, ids = out_dir / f"{slot}.json", sel["arms"][slot]
            if path.exists():
                assert json.loads(path.read_text())["demo_ids"] == ids, path
                continue
            if tuple(ids) in done:                       # identical ordered prompt: reuse the fit and its predictions
                src = done[tuple(ids)]
                result = dict(src, arm=slot, reused_from=src.get("reused_from") or src["arm"])
            else:
                torch.cuda.reset_peak_memory_stats()
                t = time.perf_counter()
                result = p2d_run.run_fit(model, tok, task, data, ids, None)
                result.update(arm=slot, seed=seed, env=env_meta(model), base_qkv_fingerprint=fingerprint, reused_from=None,
                              wall_seconds=time.perf_counter() - t)
                done[tuple(ids)] = result
            write_json(path, result)
            acc = {s: round(100 * c["scores"]["accuracy"], 1) for s, c in result["checkpoints"].items()}
            print(f"final {task} s{seed} {slot}: {acc}" + (f"  (reused {result['reused_from']})" if result["reused_from"] else ""), flush=True)


def reuse_pilot(root):
    """Boolean and Date: copy the completed pilot's discovery, probes and fits (same manifest, folds, model revision,
    ordered prompts, test IDs and settings; verified by the selection comparison in unit())."""
    copied = []
    for task in PILOT_TASKS:
        for rel in [Path("discovery") / f"{task}.json"] + [Path("probe") / task / f"s{s}.json" for s in SEEDS] + \
                   [Path("runs") / task / f"s{s}" / f"{a}.json" for s in SEEDS for a in ["H", "G", "U", "A"] + SLOTS["R"]]:
            dst = root / rel
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(PILOT / rel, dst)
                copied.append(str(rel))
    if copied:
        write_json(root / "pilot_reuse.json", dict(source="results/ctkv_head_drift_demo_refinement", files=copied))


def compare_with_pilot(task, seed, sel, tol=0.0):
    """Selections and score tables against the completed pilot (arms H, R, G, U, A)."""
    old = json.loads((PILOT / "selections" / task / f"s{seed}.json").read_text())
    same_arms = {a: sel["arms"][a] == ids for a, ids in old["arms"].items()}
    new_t, old_t = {c["id"]: c for c in sel["candidates"]}, {c["id"]: c for c in old["candidates"]}
    gap = max(abs(new_t[i][k] - old_t[i][k]) / max(abs(old_t[i][k]), 1e-12) for i in old_t for k in old_t[i]
              if k.startswith("score_") or k == "accuracy_only")
    masks_equal = all(sel["masks"][a] == m for a, m in old["masks"].items())
    return dict(task=task, seed=seed, arms_equal=same_arms, masks_equal=masks_equal, max_relative_score_gap=gap)


def unit(root, model, tok, task, seeds, passes, fingerprint, man, check_pilot=False):
    data = task_data(task, man)
    folds = D.folds_for(task, data)
    write_json(root / "manifest" / f"{task}.json", dict(
        task=task, folds=folds, candidates=data["candidates"], probe_ids=data["queries"], test_ids=data["test"],
        historical={str(s): data["historical"][s] for s in SEEDS}, n_test=len(data["test"]),
        fold_labels=[dict(sorted(Counter(data["rows"][i]["target"] for i in f).items())) for f in folds]))
    D.HERE = root                                   # the pilot functions write under the configured output root
    disc = D.discover(model, tok, task, data, folds)
    assert disc["folds"] == folds
    for seed in seeds:
        pr = D.probe(model, tok, task, seed, data, folds, check_mask=D.scoring_masks(disc))
        assert pr["reference_relative_gap"] is None or pr["reference_relative_gap"] < 1e-9
        sel = select(root, task, seed, data, folds, disc, pr)                 # every arm and mask locked here
        if check_pilot and task in PILOT_TASKS:
            cmp = compare_with_pilot(task, seed, sel)
            write_json(root / "checks" / f"pilot_{task}_s{seed}.json", cmp)
            print(f"pilot comparison {task} s{seed}: {json.dumps(cmp)}", flush=True)
            if root == HERE:                        # reused artifacts must reproduce the pilot's selections exactly
                assert all(cmp["arms_equal"].values()) and cmp["masks_equal"] and cmp["max_relative_score_gap"] < 1e-12, cmp
        for p in passes:
            final(root, model, tok, task, seed, data, sel, PASS[p], fingerprint)


def plan():
    man = manifest()
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    tok = AutoTokenizer.from_pretrained(snapshot_download(repo_id=MODEL, revision=MODEL_REV, local_files_only=True), use_fast=True)
    rows = []
    for task in TASKS:
        data = task_data(task, man)
        inst = encode_instruction(tok, task, data["spec"])
        lens = {i: len(encode_example(tok, data["rows"][i]["input"], data["rows"][i]["target"])[0]) for i in data["candidates"]}
        a = [len(inst) + sum(lens[i] for i in data["historical"][s]) for s in SEEDS]
        worst = len(inst) + sum(sorted(lens.values())[-10:])
        rows.append(dict(task=task, n_test=len(data["test"]), generation_length=data["spec"][2], instruction_tokens=len(inst),
                         prefix_tokens_A=a, prefix_tokens_worst_case=worst,
                         labels=dict(sorted(Counter(data["rows"][i]["target"] for i in data["candidates"]).items())) if len({data["rows"][i]["target"] for i in data["candidates"]}) <= 8 else "free-form"))
        print(f"{task:42s} test {len(data['test']):3d}  gen {data['spec'][2]:2d}  prefix A {a}  worst {worst}", flush=True)
    write_json(HERE / "plan.json", dict(config_sha256=hashlib.sha256(CFG_PATH.read_bytes()).hexdigest(),
               manifest_git_blob=CFG["data"]["manifest_git_blob"], total_test=sum(r["n_test"] for r in rows), tasks=rows))
    print(f"27 task files verified; {sum(r['n_test'] for r in rows)} test items per seed", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["plan", "smoke", "run"])
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--passes", type=int, nargs="+", default=[1, 2])
    args = ap.parse_args()
    if args.phase == "plan":
        return plan()
    man = manifest()
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    if args.phase == "smoke":
        # Boolean seed 0 recomputed from scratch under smoke/ and compared with the pilot; Penguins seed 0 end to end
        unit(HERE / "smoke", model, tok, "boolean_expressions", [0], [1, 2], fingerprint, man, check_pilot=True)
        cmp = json.loads((HERE / "smoke" / "checks" / "pilot_boolean_expressions_s0.json").read_text())
        old = {a: json.loads((PILOT / "runs" / "boolean_expressions" / "s0" / f"{a}.json").read_text()) for a in ("A", "U", "G", "H")}
        new = {a: json.loads((HERE / "smoke" / "runs" / "boolean_expressions" / "s0" / f"{a}.json").read_text()) for a in old}
        diff = {a: {s: sum(x["raw_generated_text"] != y["raw_generated_text"] for x, y in
                           zip(new[a]["checkpoints"][s]["rows"], old[a]["checkpoints"][s]["rows"])) for s in ("0", "16")}
                for a in old if new[a]["demo_ids"] == old[a]["demo_ids"]}
        print(f"smoke Boolean s0 vs pilot: predictions differing {json.dumps(diff)}", flush=True)
        write_json(HERE / "checks" / "smoke_boolean_s0.json", dict(selection=cmp, predictions_differing=diff))
        assert all(v["0"] == 0 for v in diff.values()), "step-0 predictions changed: prompt or split differs"
        unit(HERE, model, tok, "penguins_in_a_table", [0], [1, 2], fingerprint, man)
        print("SMOKE DONE", flush=True)
        return
    reuse_pilot(HERE)
    failures = []
    for p in args.passes:
        for task in args.tasks:
            t = time.perf_counter()
            try:
                unit(HERE, model, tok, task, args.seeds, [p], fingerprint, man, check_pilot=True)
                print(f"TASK DONE pass {p} {task} {time.perf_counter() - t:.0f}s", flush=True)
            except Exception as e:                       # keep the failure, continue with the queue
                import torch
                failures.append(dict(task=task, pass_=p, error=repr(e)[:500]))
                write_json(HERE / "failures" / f"{task}_pass{p}.json", dict(task=task, pass_=p, error=repr(e), traceback=traceback.format_exc()))
                print(f"TASK FAILED pass {p} {task}: {repr(e)[:300]}", flush=True)
                torch.cuda.empty_cache()
    assert model_fingerprint(model) == fingerprint
    print(f"ALL DONE failures={len(failures)}", flush=True)


if __name__ == "__main__":
    main()
