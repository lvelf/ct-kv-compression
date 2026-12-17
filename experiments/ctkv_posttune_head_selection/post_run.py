"""Demonstration selection with the most-changed heads, scored on the UPDATED cache, with a train-or-not decision.

  1. heads     per task and fold: the 64 native KV heads (25% of 256) whose keys/values change most during dense CT-KV,
               from the stored discovery fits (results/ctkv_bbh27_head_selection/discovery). A fold's candidates are
               scored with the heads found on the other fold.
  2. probing   the pilot's schedule (80 rounds of 5 demonstrations x 3 probe questions per task/seed). Each round is
               measured twice: on the untuned cache, and after 16 steps of the reference CT-KV on those 5 demonstrations.
               Recorded both times: probe correctness and per-native-head attention from probe inputs to each demo.
  3. scores    H_post = mean(tuned round accuracy x tuned attention over the 64 heads)       <- the method
               R_post = same with 64 random heads (same per-layer counts)                    <- head-identity control
               G_post = mean tuned round accuracy                                            <- no-attention control
               H_pre  = untuned accuracy x untuned attention over the same 64 heads          <- "updated cache" control
               Five per fold, pilot display order.
  4. switch    train the final prefix iff mean tuned round accuracy >= mean untuned round accuracy over the 80 rounds.
  5. final     reference dense CT-KV on each selected prompt; test at steps 0 and 16.

  python experiments/ctkv_posttune_head_selection/post_run.py run [--seeds 0] [--tasks ...] [--all]

Run from the repository root with HF_HUB_OFFLINE=1.
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import RESULTS, use  # noqa: E402

use("ctkv_bbh27_head_selection", "ctkv_head_drift_demo_refinement", "ctkv_p2d_pilot", "bbh_kit")

HERE = RESULTS / "ctkv_posttune_head_selection"   # outputs of this experiment
BBH27 = RESULTS / "ctkv_bbh27_head_selection"
import bbh27_run as B  # noqa: E402
import drift_run as D  # noqa: E402
import p2d_run  # noqa: E402
from p2d_lib import (N_KV_HEADS, N_LAYERS, N_Q_HEADS, STEPS, display_order, encode_example, encode_instruction, env_meta,  # noqa: E402
                     load_model, model_fingerprint, score, sha, write_json)
from bbh_eval import ctkv as K  # noqa: E402

N_HEADS = 64                      # 25% of the 256 native KV heads
REP = N_Q_HEADS // N_KV_HEADS
MASK_SEED = 11
ARMS = ["H_post", "R_post", "G_post", "H_pre"]


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def head_masks(task):
    """Scoring mask per fold: top-64 change scores discovered on the OTHER fold (ties: ascending layer, head)."""
    disc = json.loads((BBH27 / "discovery" / f"{task}.json").read_text())
    found = []
    for f in disc["discovery"]:
        s = np.array(f["score"])
        order = sorted(range(s.size), key=lambda i: (-s.flat[i], i))[:N_HEADS]
        m = np.zeros(s.shape, dtype=bool)
        m.flat[order] = True
        found.append(m)
    h = [found[1], found[0]]
    r = []
    for fold in (0, 1):
        rng = random.Random(f"post-random-heads/{task}/{fold}/{MASK_SEED}")
        m = np.zeros_like(h[fold])
        for layer in range(N_LAYERS):
            for g in rng.sample(range(N_KV_HEADS), int(h[fold][layer].sum())):
                m[layer, g] = True
        r.append(m)
    return disc["folds"], h, r


def measure(model, tok, task, rows, spec, layers, n_ids, spans, q_ids, qenc):
    """Probe correctness and per-native-head attention to each demonstration, for one cache."""
    prefix = K.Prefix(layers, n_ids)
    head = torch.zeros(len(spans), N_LAYERS, N_KV_HEADS, dtype=torch.float64, device=model.device)
    correct = []
    with torch.inference_mode():
        for q in q_ids:
            text, _ = K.decode(model, tok, prefix, qenc[q], spec[2])
            correct.append(bool(score(task, rows[q]["input"], text, rows[q]["target"])[2]))
            x = K._tensor(qenc[q], model.device)[None, :]
            visible = torch.ones((1, n_ids + x.shape[1]), dtype=torch.bool, device=model.device)
            out = K._forward(model, layers, n_ids, x, visible, attentions=True)
            for l in range(N_LAYERS):
                mass = out.attentions[l][0, :, :, :n_ids].double().sum(dim=1).view(N_KV_HEADS, REP, -1).sum(1)
                for d, (s, e) in enumerate(spans):
                    head[d, l] += mass[:, s:e].sum(dim=1)
            del out
        lengths = torch.tensor([e - s for s, e in spans], dtype=torch.float64, device=model.device)
        head = head / len(q_ids) / lengths.view(-1, 1, 1)
    return correct, head.cpu().tolist()


def probe(model, tok, task, seed, data, folds):
    path = HERE / "probe" / task / f"s{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows, spec, queries = data["rows"], data["spec"], data["queries"]
    inst = encode_instruction(tok, task, spec)
    qenc = {i: encode_example(tok, rows[i]["input"])[0] for i in queries}
    eos, newline = p2d_run.stop_ids(model, tok)
    old = json.loads((BBH27 / "probe" / task / f"s{seed}.json").read_text())["rounds"]
    torch.cuda.reset_peak_memory_stats()
    t0, rounds, fit_s = clock(), [], 0.0
    for fold, group in enumerate(folds):
        enc = {i: encode_example(tok, rows[i]["input"], rows[i]["target"]) for i in group}
        rng = random.Random(f"drift-probe/{task}/{fold}/{seed}")          # the pilot's schedule, unchanged
        perms = [rng.sample(group, len(group)) for _ in range(D.N_PERM)]
        qorder = rng.sample(queries, len(queries))
        r = 0
        for p, perm in enumerate(perms):
            for b in range(0, len(perm), D.BLOCK):
                demo_ids = perm[b:b + D.BLOCK]
                q_ids = [qorder[(D.N_QUERY * r + j) % len(qorder)] for j in range(D.N_QUERY)]
                ids, spans = list(inst), []
                for i in demo_ids:
                    spans.append((len(ids), len(ids) + len(enc[i][0])))
                    ids.extend(enc[i][0])
                pre_correct, pre_w = measure(model, tok, task, rows, spec, p2d_run.prefill(model, ids), len(ids), spans, q_ids, qenc)
                ref = old[len(rounds)]
                assert ref["demo_ids"] == demo_ids and ref["query_ids"] == q_ids and ref["query_correct"] == pre_correct, "schedule or step-0 answers changed"
                t = clock()
                tuned, meta = p2d_run.fit_masked(model, inst, [enc[i] for i in demo_ids], None, steps=STEPS, optimizer_seed=0,
                                                 eos_ids=eos, newline_ids=newline)
                fit_s += clock() - t
                assert tuned.original_length == len(ids)
                post_correct, post_w = measure(model, tok, task, rows, spec, tuned.layers, len(ids), spans, q_ids, qenc)
                rounds.append(dict(fold=fold, round=r, permutation=p, demo_ids=demo_ids, spans=spans, query_ids=q_ids,
                                   pre_correct=pre_correct, post_correct=post_correct,
                                   pre_accuracy=sum(pre_correct) / len(q_ids), post_accuracy=sum(post_correct) / len(q_ids),
                                   pre_head_weights=pre_w, post_head_weights=post_w,
                                   train_loss=[meta["loss_per_step"][0], meta["loss_per_step"][-1]]))
                del tuned
                r += 1
    pre, post = np.mean([x["pre_accuracy"] for x in rounds]), np.mean([x["post_accuracy"] for x in rounds])
    result = dict(task=task, seed=seed, n_rounds=len(rounds), seconds=clock() - t0, fit_seconds=fit_s,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(), mean_pre_accuracy=float(pre), mean_post_accuracy=float(post),
                  rounds=rounds)
    write_json(path, result)
    print(f"probe {task} s{seed}: {result['seconds']:.0f}s (fits {fit_s:.0f}s)  round accuracy untuned {pre:.3f} -> tuned {post:.3f}", flush=True)
    return result


def select(task, seed, data, folds, h, r, pr):
    path = HERE / "selections" / task / f"s{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows = data["rows"]
    picks, table = {a: [] for a in ARMS}, {}
    for fold, group in enumerate(folds):
        vals = {a: {i: [] for i in group} for a in ARMS}
        for rd in pr["rounds"]:
            if rd["fold"] != fold:
                continue
            wpre, wpost = np.array(rd["pre_head_weights"]), np.array(rd["post_head_weights"])
            for d, i in enumerate(rd["demo_ids"]):
                vals["H_post"][i].append(rd["post_accuracy"] * float(wpost[d][h[fold]].sum()))
                vals["R_post"][i].append(rd["post_accuracy"] * float(wpost[d][r[fold]].sum()))
                vals["G_post"][i].append(rd["post_accuracy"])
                vals["H_pre"][i].append(rd["pre_accuracy"] * float(wpre[d][h[fold]].sum()))
        assert all(len(v) == D.N_PERM for v in vals["H_post"].values())
        sc = {a: {i: float(np.mean(v)) for i, v in vals[a].items()} for a in ARMS}
        for a in ARMS:
            picks[a] += sorted(group, key=lambda i: (-sc[a][i], i))[:D.PER_FOLD]
        for i in group:
            table[i] = dict(id=i, fold=fold, label=rows[i]["target"], **{f"score_{a}": sc[a][i] for a in ARMS})
    arms = {a: display_order(ids, seed) for a, ids in picks.items()}
    old = json.loads((BBH27 / "selections" / task / f"s{seed}.json").read_text())["arms"]
    train = pr["mean_post_accuracy"] >= pr["mean_pre_accuracy"]
    result = dict(task=task, seed=seed, n_heads=N_HEADS, arms=arms, train=bool(train),
                  switch=dict(rule="train iff mean tuned round accuracy >= mean untuned round accuracy (80 rounds)",
                              untuned=pr["mean_pre_accuracy"], tuned=pr["mean_post_accuracy"]),
                  labels={a: dict(sorted(Counter(rows[i]["target"] for i in ids).items())) for a, ids in arms.items()},
                  overlap={f"{a}&{b}": len(set(arms[a]) & set(x)) for a in ARMS for b, x in list(arms.items()) + [("old_" + k, v) for k, v in old.items() if k in ("A", "U", "G", "H")] if a != b},
                  layer_counts=[h[f].sum(1).tolist() for f in (0, 1)], random_mask_overlap=[int((h[f] & r[f]).sum()) for f in (0, 1)],
                  candidates=[table[i] for i in sorted(table)])
    result["locked_sha256"] = sha(dict(arms=arms, train=bool(train)))
    write_json(path, result)
    return result


def final(model, tok, task, seed, data, sel, fingerprint):
    out_dir = HERE / "runs" / task / f"s{seed}"
    done = {}
    for name, ids in sel["arms"].items():
        path = out_dir / f"{name}.json"
        if path.exists():
            done[tuple(ids)] = json.loads(path.read_text())
            continue
        if tuple(ids) in done:
            result = dict(done[tuple(ids)], arm=name, reused_from=done[tuple(ids)]["arm"])
        else:
            result = p2d_run.run_fit(model, tok, task, data, ids, None)
            result.update(arm=name, seed=seed, env=env_meta(model), base_qkv_fingerprint=fingerprint, reused_from=None)
            done[tuple(ids)] = result
        write_json(path, result)
        acc = {s: round(100 * c["scores"]["accuracy"], 1) for s, c in result["checkpoints"].items()}
        print(f"final {task} s{seed} {name}: {acc}" + (f"  (reused {result['reused_from']})" if result["reused_from"] else "")
              + (f"  switch: {'train' if sel['train'] else 'do not train'}" if name == "H_post" else ""), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["run"])
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    panel = json.loads((HERE.parent / "ctkv_memorization_objective" / "tasks.json").read_text())
    tasks = args.tasks or (list(B.TASKS) if args.all else [r["task"] for r in panel["hurt"] + panel["helped"]])
    man = B.manifest()
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    for seed in args.seeds:
        for task in tasks:
            try:
                data = B.task_data(task, man)
                folds, h, r = head_masks(task)
                assert folds == D.folds_for(task, data)
                pr = probe(model, tok, task, seed, data, folds)
                sel = select(task, seed, data, folds, h, r, pr)          # locked before any test question is read
                final(model, tok, task, seed, data, sel, fingerprint)
            except torch.cuda.OutOfMemoryError as e:
                print(f"FAILED {task} s{seed}: {repr(e)[:200]}", flush=True)
                torch.cuda.empty_cache()
        print(f"SEED DONE {seed}", flush=True)
    assert model_fingerprint(model) == fingerprint
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
