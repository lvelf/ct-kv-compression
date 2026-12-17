"""Demonstration selection with the KV heads that move most during CT-KV
(docs/experiment_guideline/ctkv_head_drift_demo_refinement.md).

  1. discovery  per task, two folds of 20 candidates; four dense 16-step fits per fold; relative K/V change per native
                head on demonstration positions; top 26 heads by mean percentile rank.
  2. probing    per task/fold/seed, 40 rounds of 5 demos x 3 probe questions on the frozen model; per-native-head
                attention from probe-input tokens to each demo is cached, so every scoring mask reuses the forwards.
                A fold's candidates are scored with the heads discovered on the OTHER fold.
  3. selection  arms H (high-change heads), R (random scoring heads, mask seeds 11/23/47), G (accuracy only),
                U (random demos), A (historical prompt). Five per fold, display_order once. Locked before test.
  4. final      dense joint K+V fit of every distinct ordered prompt (reference run_fit), test at steps 0 and 16.

  python experiments/ctkv_head_drift_demo_refinement/drift_run.py smoke                      # Boolean seed 0 end to end + checks (outputs are reused)
  python experiments/ctkv_head_drift_demo_refinement/drift_run.py run [--tasks ...] [--seeds 0 1 2]

Run from the repo root with HF_HUB_OFFLINE=1.
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import RESULTS, use  # noqa: E402

use("bbh_kit", "ctkv_p2d_pilot")

import argparse
import json
import random
import time
from collections import Counter

import numpy as np
import torch

HERE = RESULTS / "ctkv_head_drift_demo_refinement"   # outputs of this experiment
P2D = RESULTS / "ctkv_p2d_pilot"
import p2d_run  # noqa: E402
from p2d_lib import (N_KV_HEADS, N_LAYERS, N_Q_HEADS, STEPS, display_order, encode_example, encode_instruction,  # noqa: E402
                     env_meta, load_model, model_fingerprint, score, sha, task_data, write_json)
from bbh_eval import ctkv as K  # noqa: E402

p2d_run.CHECKPOINTS = (0, STEPS)            # final fits are scored at step 0 (ICL) and step 16 only
TASKS = ("boolean_expressions", "date_understanding")
N_SELECT, MASK_SEEDS, REP = 26, (11, 23, 47), N_Q_HEADS // N_KV_HEADS
N_PERM, BLOCK, N_QUERY, PER_FOLD = 10, 5, 3, 5


def clock():
    torch.cuda.synchronize()
    return time.perf_counter()


def norm_text(s):
    return " ".join(s.lower().split())


def folds_for(task, data):
    ids = sorted(data["candidates"])
    random.Random(f"drift-fold/{task}/4705").shuffle(ids)
    return [ids[:20], ids[20:]]


def check_split(data):
    rows = data["rows"]
    sets = dict(candidates=data["candidates"], probe=data["queries"], test=data["test"])
    for a in sets:
        for b in sets:
            if a < b:
                assert not set(sets[a]) & set(sets[b]), (a, b)
                assert not {norm_text(rows[i]["input"]) for i in sets[a]} & {norm_text(rows[i]["input"]) for i in sets[b]}, (a, b)
    assert all(set(h) <= set(data["candidates"]) for h in data["historical"].values())


# ---------------------------------------------------------------------------------------------------------------
# 1. discovery
# ---------------------------------------------------------------------------------------------------------------
def percentile(x):
    """Average-rank percentile in (0, 1]; ties share a rank; larger change -> higher percentile."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="stable")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks / len(x)


def change(start, end, first):
    """Per native head, on demonstration positions: RMS of the change, RMS of the start, and their ratio. FP32."""
    out = {}
    for name, idx in (("K", 0), ("V", 1)):
        raw, base = [], []
        for a, b in zip(start, end):
            x0, x1 = a[idx][0, :, first:].float(), b[idx][0, :, first:].float()
            raw.append((x1 - x0).pow(2).mean(dim=(1, 2)).sqrt())
            base.append(x0.pow(2).mean(dim=(1, 2)).sqrt())
        raw, base = torch.stack(raw).double().cpu().numpy(), torch.stack(base).double().cpu().numpy()
        out[name] = dict(raw=raw, start=base, relative=raw / np.maximum(base, 1e-8))
    return out


def top_heads(score):
    order = sorted(range(score.size), key=lambda i: (-score.flat[i], i))[:N_SELECT]   # ties: ascending layer, head
    mask = np.zeros(score.shape, dtype=bool)
    mask.flat[order] = True
    return mask


def discover(model, tok, task, data, folds):
    path = HERE / "discovery" / f"{task}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows, spec = data["rows"], data["spec"]
    inst = encode_instruction(tok, task, spec)
    eos, newline = p2d_run.stop_ids(model, tok)
    torch.cuda.reset_peak_memory_stats()
    t0, out, zero_check = clock(), [], None
    for fold, group in enumerate(folds):
        fits = []
        for repeat in (0, 1):
            perm = random.Random(f"drift-fit/{task}/{fold}/{repeat}").sample(group, len(group))
            for half in (0, 1):
                ids = perm[10 * half:10 * half + 10]
                demos = [encode_example(tok, rows[i]["input"], rows[i]["target"]) for i in ids]
                snaps = {}

                def snapshot(step, cache):
                    snaps[step] = [(k.detach().clone(), v.detach().clone()) for k, v in cache.layers]

                _, meta = p2d_run.fit_masked(model, inst, demos, None, steps=STEPS, optimizer_seed=0, eos_ids=eos,
                                             newline_ids=newline, checkpoint_steps=(0, STEPS), on_checkpoint=snapshot)
                ch = change(snaps[0], snaps[STEPS], len(inst))
                if zero_check is None:           # two copies of the initial cache must give exactly zero change
                    z = change(snaps[0], [(k.clone(), v.clone()) for k, v in snaps[0]], len(inst))
                    zero_check = bool((z["K"]["raw"] == 0).all() and (z["V"]["raw"] == 0).all())
                    assert zero_check
                pk, pv = percentile(ch["K"]["relative"].ravel()), percentile(ch["V"]["relative"].ravel())
                fits.append(dict(repeat=repeat, half=half, demo_ids=ids, n_prefix_tokens=meta["n_prefix_tokens"],
                                 n_instruction_tokens=len(inst), adaptation_seconds=meta["seconds"]["adaptation"],
                                 K={k: v.tolist() for k, v in ch["K"].items()}, V={k: v.tolist() for k, v in ch["V"].items()},
                                 percentile_K=pk.reshape(N_LAYERS, N_KV_HEADS).tolist(),
                                 percentile_V=pv.reshape(N_LAYERS, N_KV_HEADS).tolist(),
                                 zero_change_heads=dict(K=int((ch["K"]["raw"] == 0).sum()), V=int((ch["V"]["raw"] == 0).sum())),
                                 tied_heads=dict(K=int(256 - len(set(ch["K"]["relative"].ravel().tolist()))),
                                                 V=int(256 - len(set(ch["V"]["relative"].ravel().tolist()))))))
                del snaps
        comb = lambda fs: np.mean([(np.array(f["percentile_K"]) + np.array(f["percentile_V"])) / 2 for f in fs], axis=0)
        score = comb(fits)
        mask = top_heads(score)
        by_repeat = [top_heads(comb([f for f in fits if f["repeat"] == r])) for r in (0, 1)]
        by_type = dict(K_only=top_heads(np.mean([np.array(f["percentile_K"]) for f in fits], axis=0)),
                       V_only=top_heads(np.mean([np.array(f["percentile_V"]) for f in fits], axis=0)))
        out.append(dict(fold=fold, discovery_ids=group, fits=fits, score=score.tolist(), mask=mask.astype(int).tolist(),
                        layer_counts=mask.sum(1).tolist(), overlap_between_repeats=int((by_repeat[0] & by_repeat[1]).sum()),
                        overlap_with_K_only_top26=int((mask & by_type["K_only"]).sum()),
                        overlap_with_V_only_top26=int((mask & by_type["V_only"]).sum()),
                        mean_relative_change=dict(
                            K_selected=float(np.mean([np.array(f["K"]["relative"])[mask].mean() for f in fits])),
                            K_all=float(np.mean([np.array(f["K"]["relative"]).mean() for f in fits])),
                            V_selected=float(np.mean([np.array(f["V"]["relative"])[mask].mean() for f in fits])),
                            V_all=float(np.mean([np.array(f["V"]["relative"]).mean() for f in fits])),
                            K_start_rms_selected=float(np.mean([np.array(f["K"]["start"])[mask].mean() for f in fits])),
                            K_start_rms_all=float(np.mean([np.array(f["K"]["start"]).mean() for f in fits])),
                            V_start_rms_selected=float(np.mean([np.array(f["V"]["start"])[mask].mean() for f in fits])),
                            V_start_rms_all=float(np.mean([np.array(f["V"]["start"]).mean() for f in fits])))))
    m0, m1 = np.array(out[0]["mask"], bool), np.array(out[1]["mask"], bool)
    result = dict(task=task, folds=folds, discovery=out, overlap_between_folds=int((m0 & m1).sum()),
                  zero_change_check_passed=zero_check, seconds=clock() - t0,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                  note="fold f's candidates are scored with the mask discovered on fold 1-f")
    write_json(path, result)
    print(f"discovery {task}: {result['seconds']:.1f}s  layer counts fold0 {out[0]['layer_counts']}  fold1 {out[1]['layer_counts']}  "
          f"overlap folds {result['overlap_between_folds']}/26  repeats {[o['overlap_between_repeats'] for o in out]}", flush=True)
    return result


def scoring_masks(disc):
    """mask used to SCORE fold f = heads discovered on the opposite fold."""
    return [np.array(disc["discovery"][1 - f]["mask"], bool) for f in (0, 1)]


def random_mask(mask, task, fold, mask_seed):
    rng = random.Random(f"drift-random-heads/{task}/{fold}/{mask_seed}")
    out = np.zeros_like(mask)
    for layer in range(N_LAYERS):
        for g in rng.sample(range(N_KV_HEADS), int(mask[layer].sum())):
            out[layer, g] = True
    return out


# ---------------------------------------------------------------------------------------------------------------
# 2. probing
# ---------------------------------------------------------------------------------------------------------------
@torch.inference_mode()
def probe(model, tok, task, seed, data, folds, check_mask=None):
    path = HERE / "probe" / task / f"s{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows, spec, queries = data["rows"], data["spec"], data["queries"]
    inst = encode_instruction(tok, task, spec)
    qenc = {i: encode_example(tok, rows[i]["input"])[0] for i in queries}
    torch.cuda.reset_peak_memory_stats()
    t0, rounds, reference_gap = clock(), [], 0.0
    for fold, group in enumerate(folds):
        enc = {i: encode_example(tok, rows[i]["input"], rows[i]["target"])[0] for i in group}
        rng = random.Random(f"drift-probe/{task}/{fold}/{seed}")
        perms = [rng.sample(group, len(group)) for _ in range(N_PERM)]
        qorder = rng.sample(queries, len(queries))
        r = 0
        for p, perm in enumerate(perms):
            for b in range(0, len(perm), BLOCK):
                demo_ids = perm[b:b + BLOCK]
                q_ids = [qorder[(N_QUERY * r + j) % len(qorder)] for j in range(N_QUERY)]
                ids, spans = list(inst), []
                for i in demo_ids:
                    spans.append((len(ids), len(ids) + len(enc[i])))
                    ids.extend(enc[i])
                layers = p2d_run.prefill(model, ids)
                prefix = K.Prefix(layers, len(ids))
                head = torch.zeros(len(demo_ids), N_LAYERS, N_KV_HEADS, dtype=torch.float64, device=model.device)
                ref = torch.zeros(len(demo_ids), dtype=torch.float64)
                correct = []
                for q in q_ids:
                    text, _ = K.decode(model, tok, prefix, qenc[q], spec[2])
                    correct.append(bool(score(task, rows[q]["input"], text, rows[q]["target"])[2]))
                    x = K._tensor(qenc[q], model.device)[None, :]
                    visible = torch.ones((1, len(ids) + x.shape[1]), dtype=torch.bool, device=model.device)
                    out = K._forward(model, layers, len(ids), x, visible, attentions=True)
                    assert out.attentions[0].shape[1:] == (N_Q_HEADS, x.shape[1], len(ids) + x.shape[1])
                    for l in range(N_LAYERS):       # all probe-input rows, prefix columns, 4 query heads -> 1 native head
                        mass = out.attentions[l][0, :, :, :len(ids)].double().sum(dim=1).view(N_KV_HEADS, REP, -1).sum(1)
                        for d, (s, e) in enumerate(spans):
                            head[d, l] += mass[:, s:e].sum(dim=1)
                    if check_mask is not None and r == 0:      # the reference calculation for one fixed mask
                        qh = [[REP * g + k for g in range(N_KV_HEADS) if check_mask[fold][l, g] for k in range(REP)]
                              for l in range(N_LAYERS)]
                        m = torch.zeros(len(ids), dtype=torch.float64, device=model.device)
                        for l, hs in enumerate(qh):
                            if hs:
                                m += out.attentions[l][0, hs, :, :len(ids)].double().sum(dim=(0, 1))
                        for d, (s, e) in enumerate(spans):
                            ref[d] += m[s:e].sum().item()
                    del out
                lengths = torch.tensor([e - s for s, e in spans], dtype=torch.float64, device=model.device)
                head = head / len(q_ids) / lengths.view(-1, 1, 1)
                if check_mask is not None and r == 0:
                    mine = (head * torch.tensor(check_mask[fold], device=model.device)).sum(dim=(1, 2)).cpu()
                    ref = ref / len(q_ids) / lengths.cpu()
                    reference_gap = max(reference_gap, float(((mine - ref).abs() / ref.abs()).max()))
                rounds.append(dict(fold=fold, round=r, permutation=p, demo_ids=demo_ids, spans=spans, query_ids=q_ids,
                                   query_correct=correct, accuracy=sum(correct) / len(correct),
                                   head_weights=head.cpu().tolist()))
                r += 1
    usage = Counter((rd["fold"], q) for rd in rounds for q in rd["query_ids"])
    seen = Counter(i for rd in rounds for i in rd["demo_ids"])
    assert set(usage.values()) == {12} and set(seen.values()) == {N_PERM} and len(rounds) == 80
    result = dict(task=task, seed=seed, n_rounds=len(rounds), seconds=clock() - t0,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated(),
                  mean_round_accuracy=float(np.mean([rd["accuracy"] for rd in rounds])),
                  reference_relative_gap=reference_gap if check_mask is not None else None, rounds=rounds,
                  policy="per fold: 10 seeded permutations x 4 rounds of 5; 3 rotating probe questions per round; "
                         "head weight = attention summed over probe-input rows and the demo's columns, per native KV "
                         "head (its 4 query heads), mean over questions, / demo token length")
    write_json(path, result)
    print(f"probe {task} s{seed}: {result['seconds']:.1f}s  mean round accuracy {result['mean_round_accuracy']:.3f}"
          + (f"  reference gap {reference_gap:.2e}" if check_mask is not None else ""), flush=True)
    return result


# ---------------------------------------------------------------------------------------------------------------
# 3. selection
# ---------------------------------------------------------------------------------------------------------------
def select(task, seed, data, folds, disc, pr):
    path = HERE / "selections" / task / f"s{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    rows = data["rows"]
    h_masks = scoring_masks(disc)
    masks = {"H": h_masks}
    for m in MASK_SEEDS:
        masks[f"R_m{m}"] = [random_mask(h_masks[f], task, f, m) for f in (0, 1)]
    for name, ms in masks.items():
        assert all((ms[f].sum(1) == h_masks[f].sum(1)).all() for f in (0, 1)), name
    table, picks = {}, {a: [] for a in list(masks) + ["G", "U"]}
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
        assert all(len(v) == N_PERM for v in acc.values())
        scores = {a: {i: float(np.mean(v)) for i, v in prod[a].items()} for a in masks}
        scores["G"] = {i: float(np.mean(v)) for i, v in acc.items()}
        for a, sc in scores.items():
            picks[a] += sorted(group, key=lambda i: (-sc[i], i))[:PER_FOLD]
        picks["U"] += random.Random(f"drift-random-demos/{task}/{fold}/{seed}").sample(group, PER_FOLD)
        for i in group:
            table[i] = dict(id=i, fold=fold, label=rows[i]["target"], accuracy_only=scores["G"][i],
                            **{f"score_{a}": scores[a][i] for a in masks})
    arms = {a: display_order(ids, seed) for a, ids in picks.items()}
    arms["A"] = list(data["historical"][seed])
    free = [int(sum(1 for l in range(N_LAYERS) if 0 < h_masks[f][l].sum() < N_KV_HEADS)) for f in (0, 1)]
    result = dict(task=task, seed=seed, arms=arms,
                  labels={a: dict(sorted(Counter(rows[i]["target"] for i in ids).items())) for a, ids in arms.items()},
                  set_overlap={f"{a}&{b}": len(set(arms[a]) & set(arms[b])) for a in arms for b in arms if a < b},
                  random_mask_overlap_with_H={f"R_m{m}": [int((masks[f'R_m{m}'][f] & h_masks[f]).sum()) for f in (0, 1)] for m in MASK_SEEDS},
                  layers_where_random_heads_can_differ=free,
                  masks={a: [ms[f].astype(int).tolist() for f in (0, 1)] for a, ms in masks.items()},
                  candidates=[table[i] for i in sorted(table)],
                  labels_used="selector: 40 candidates + 10 probe questions (50 labelled support items); A: 10 demonstrations")
    result["locked_sha256"] = sha(result["arms"])
    write_json(path, result)
    return result


# ---------------------------------------------------------------------------------------------------------------
# 4. final dense fits
# ---------------------------------------------------------------------------------------------------------------
def final(model, tok, task, seed, data, sel, fingerprint):
    out_dir = HERE / "runs" / task / f"s{seed}"
    done = {}
    for arm, ids in sel["arms"].items():
        path = out_dir / f"{arm}.json"
        if path.exists():
            done[tuple(ids)] = json.loads(path.read_text())
            continue
        if tuple(ids) in done:                       # identical ordered prompt: reuse the fit
            result = dict(done[tuple(ids)], arm=arm, reused_from=done[tuple(ids)]["arm"])
        else:
            torch.cuda.reset_peak_memory_stats()
            result = p2d_run.run_fit(model, tok, task, data, ids, None)
            result.update(arm=arm, seed=seed, env=env_meta(model), base_qkv_fingerprint=fingerprint, reused_from=None)
            done[tuple(ids)] = result
        write_json(path, result)
        acc = {s: round(100 * c["scores"]["accuracy"], 1) for s, c in result["checkpoints"].items()}
        print(f"final {task} s{seed} {arm}: {acc}  ids {ids}" + (f"  (reused {result['reused_from']})" if result["reused_from"] else ""),
              flush=True)


def historical_check(task, seed):
    """Arm A against the archived P2D-pilot arm A on the same ordered prompt."""
    new = json.loads((HERE / "runs" / task / f"s{seed}" / "A.json").read_text())
    old = json.loads((P2D / "runs" / "orig" / task / f"s{seed}" / "A.json").read_text())
    assert new["demo_ids"] == old["demo_ids"] and new["prompt_prefix_sha256"] == old["prompt_prefix_sha256"]
    out = dict(same_ordered_prompt=True)
    for step in ("0", str(STEPS)):
        a, b = new["checkpoints"][step]["rows"], old["checkpoints"][step]["rows"]
        out[f"step{step}"] = dict(new_accuracy=new["checkpoints"][step]["scores"]["accuracy"],
                                  archived_accuracy=old["checkpoints"][step]["scores"]["accuracy"],
                                  predictions_differing=sum(x["raw_generated_text"] != y["raw_generated_text"] for x, y in zip(a, b)))
    if "0" in old["checkpoints"] and "cache_sha256" in old["checkpoints"]["0"]:
        out["step0_cache_sha_equal"] = new["checkpoints"]["0"]["cache_sha256"] == old["checkpoints"]["0"]["cache_sha256"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["smoke", "run"])
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    tasks, seeds = (["boolean_expressions"], [0]) if args.phase == "smoke" else (args.tasks, args.seeds)
    tok, model = load_model()
    fingerprint = model_fingerprint(model)
    for task in tasks:
        data = task_data(task)
        check_split(data)
        folds = folds_for(task, data)
        write_json(HERE / "manifest" / f"{task}.json", dict(task=task, folds=folds, probe_ids=data["queries"],
                   test_ids=data["test"], historical={str(s): data["historical"][s] for s in data["historical"]},
                   fold_labels=[dict(sorted(Counter(data["rows"][i]["target"] for i in f).items())) for f in folds]))
        disc = discover(model, tok, task, data, folds)
        assert disc["folds"] == folds
        for seed in seeds:
            pr = probe(model, tok, task, seed, data, folds, check_mask=scoring_masks(disc))
            assert pr["reference_relative_gap"] < 1e-9, pr["reference_relative_gap"]
            sel = select(task, seed, data, folds, disc, pr)          # locked before any test question is read
            final(model, tok, task, seed, data, sel, fingerprint)
            hist = historical_check(task, seed)
            write_json(HERE / "checks" / f"historical_{task}_s{seed}.json", hist)
            print(f"historical check {task} s{seed}: {json.dumps(hist)}", flush=True)
    assert model_fingerprint(model) == fingerprint
    print("SMOKE PASSED" if args.phase == "smoke" else "ALL DONE", flush=True)


if __name__ == "__main__":
    main()
