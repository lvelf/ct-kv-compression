"""Analysis of the NLP-LR transfer (CPU). Writes REPORT_results.md, per_task.csv, contrasts.csv, predictions.jsonl.gz."""
import csv
import gzip
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "ctkv_p2d_pilot" / "transfer"
SEEDS = (1000, 1001, 1002)
ARMS = ("A", "B", "C", "D", "E", "G")
LABEL = dict(A="A: random demos, all heads (standard CT-KV)", B="B: P2D demos, all heads", C="C: random demos, H",
             D="D: P2D demos, H", E="E: P2D demos, random heads (mean of 2 masks)", G="G: accuracy-only demos, all heads",
             R="R: archived refined demos, ranking loss, 50 steps, calibrated (round 2)",
             X="archived standard CT-KV (round 2, A orig, step 200)")
CONTRASTS = [("D", "A", "combined method"), ("B", "A", "demonstration selection"),
             ("C", "A", "selective updating, original demos"), ("D", "E", "identity of update heads"),
             ("D", "B", "selective updating, selected demos"), ("B", "G", "head-weighted vs accuracy-only scoring"),
             ("G", "A", "accuracy-only selection"), ("R", "A", "archived refined ranking-loss method vs A"),
             ("D", "R", "combined method vs archived refined method")]
DRAWS = 5000


def family(task):
    kind = json.load(open(REPO / "context-tuning" / "config" / "tasks" / f"{task}.json"))["task_type"]
    return "clf" if kind == "classification" else "mc"


def load():
    runs = defaultdict(dict)
    for path in sorted((OUT / "runs").glob("*/s*/*.json")):
        r = json.loads(path.read_text())
        runs[r["task"]].setdefault((r["arm"], r["seed"]), []).append(r)
    complete = {}
    for task, d in runs.items():
        if all((a, s) in d for a in ARMS for s in SEEDS) and all(len(d["E", s]) == 2 for s in SEEDS):
            complete[task] = d
    return complete


def archived():
    """Round-2 per-question records for the comparator R and the archived standard run X."""
    out = defaultdict(dict)
    path = REPO / "results" / "ctkv_accuracy_round2" / "predictions.jsonl.gz"
    if not path.exists():
        return out
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["seed"] not in SEEDS:
                continue
            st = r["steps"]
            if r["arm"] == "D" and r["loss"] == "rank" and "50" in st and "s" in st["50"]:
                s = np.array(st["50"]["s"]) - 0.5 * (np.array(st["50"]["s_null_na"]) - np.array(st["0"]["s_null_na"]))
                out["R", r["task"], r["seed"]][r["qid"]] = float(r["options"][int(np.argmax(s))] == r["gold"])
            elif r["arm"] == "A" and r["loss"] == "orig":
                out["X", r["task"], r["seed"]][r["qid"]] = float(r["options"][int(np.argmax(st["200"]["s"]))] == r["gold"])
    return out


def correct(run, step):
    return {row[0]: float(row[1] == row[2]) for row in run["checkpoints"][str(step)]["rows"]}


def main():
    runs = load()
    arch = archived()
    tasks = sorted(runs)
    fam = {t: family(t) for t in tasks}
    # mats[task][arm, step] = [seeds, questions] on the task's common question IDs
    mats, common, has_r = {}, {}, {}
    for t in tasks:
        ids = None
        for rs in runs[t].values():
            for r in rs:
                for step in (0, 200):
                    q = set(correct(r, step))
                    ids = q if ids is None else ids & q
        has_r[t] = all(k in arch for k in ((x, t, s) for x in "RX" for s in SEEDS))
        if has_r[t]:
            for x in "RX":
                for s in SEEDS:
                    ids &= set(arch[x, t, s])
        ids = sorted(ids)
        common[t] = ids
        m = {}
        for a in ARMS:
            for step in (0, 100, 200):
                m[a, step] = np.array([np.mean([[correct(r, step)[q] for q in ids] for r in runs[t][a, s]], axis=0)
                                       for s in SEEDS])
        if has_r[t]:
            for x in "RX":
                m[x, 200] = np.array([[arch[x, t, s][q] for q in ids] for s in SEEDS])
        mats[t] = m
    groups = [("NLP-LR classification", [t for t in tasks if fam[t] == "clf"]),
              ("NLP-LR multiple choice", [t for t in tasks if fam[t] == "mc"]), ("all tasks, equal weight", tasks)]
    rng = np.random.default_rng(4705)

    def point(ts, key):
        return 100 * np.mean([mats[t][key].mean() for t in ts])

    def contrast(ts, a, b, sa=200, sb=200):
        ts = [t for t in ts if (a, sa) in mats[t] and (b, sb) in mats[t]]
        if not ts:
            return None
        diffs = [mats[t][a, sa] - mats[t][b, sb] for t in ts]
        est = 100 * np.mean([d.mean() for d in diffs])
        boot = np.zeros(DRAWS)
        seeds = rng.integers(0, len(SEEDS), size=(DRAWS, len(SEEDS)))
        for d in diffs:
            q = rng.integers(0, d.shape[1], size=(DRAWS, d.shape[1]))
            per_seed = np.stack([np.take_along_axis(np.broadcast_to(d[s], (DRAWS, d.shape[1])), q, axis=1).mean(1)
                                 for s in range(len(SEEDS))], axis=1)          # [draws, seeds]
            boot += np.take_along_axis(per_seed, seeds, axis=1).mean(1)
        boot = 100 * boot / len(diffs)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        per_seed = [100 * np.mean([d[s].mean() for d in diffs]) for s in range(len(SEEDS))]
        return est, lo, hi, per_seed, len(ts)

    L = ["# P2D → CT-KV transfer to NLP-LR (GPT-2 Large): generated results\n",
         "Generated by `p2d_nlplr_analyze.py`. Interpretation is in `../REPORT.md`.\n",
         f"Tasks complete: {len(tasks)} ({sum(f == 'clf' for f in fam.values())} classification, "
         f"{sum(f == 'mc' for f in fam.values())} multiple choice); demo seeds {list(SEEDS)}; 16 shots; "
         f"{sum(len(v) for v in common.values()):,} common test questions; step 200 is the endpoint.\n"]
    rows_c = []
    for name, ts in groups:
        if not ts:
            continue
        L += [f"\n## {name} ({len(ts)} tasks)\n", "| arm | ICL (step 0) | step 100 | step 200 | change from own ICL |", "|---|---|---|---|---|"]
        for a in ARMS:
            L.append(f"| {LABEL[a]} | {point(ts, (a, 0)):.2f} | {point(ts, (a, 100)):.2f} | **{point(ts, (a, 200)):.2f}** | "
                     f"{point(ts, (a, 200)) - point(ts, (a, 0)):+.2f} |")
        tr = [t for t in ts if has_r[t]]
        if tr:
            for x in "XR":
                L.append(f"| {LABEL[x]} ({len(tr)} tasks) | | | **{point(tr, (x, 200)):.2f}** | |")
        L += ["\nPaired contrasts at the endpoint (points; tasks equal weight; 95% paired bootstrap over seeds × questions, "
              f"{DRAWS} draws):\n", "| contrast | what it measures | Δ | 95% CI | per seed |", "|---|---|---|---|---|"]
        cs = [(f"{a} − {b}", w, contrast(ts, a, b)) for a, b, w in CONTRASTS]
        inter = None
        if ts:
            dd = {t: (mats[t]["D", 200] - mats[t]["B", 200]) - (mats[t]["C", 200] - mats[t]["A", 200]) for t in ts}
            for t in ts:
                mats[t]["I", 200], mats[t]["Z", 200] = dd[t], np.zeros_like(dd[t])
            inter = contrast(ts, "I", "Z")
        cs.append(("(D − B) − (C − A)", "interaction of selection and selective updating", inter))
        cs += [(f"{a}₂₀₀ − {a}₀", "change from own ICL", contrast(ts, a, a, 200, 0)) for a in ARMS]
        for label, what, c in cs:
            if c is None:
                continue
            est, lo, hi, ps, n = c
            extra = "" if n == len(ts) else f" ({n} tasks)"
            L.append(f"| {label} | {what}{extra} | **{est:+.2f}** | [{lo:+.2f}, {hi:+.2f}] | {', '.join(f'{x:+.2f}' for x in ps)} |")
            rows_c.append(dict(group=name, contrast=label, measures=what, delta=round(est, 3), ci_lo=round(lo, 3),
                               ci_hi=round(hi, 3), per_seed=" ".join(f"{x:+.2f}" for x in ps), n_tasks=n))

    # per task
    L += ["\n## Per task (step 200, mean of 3 seeds)\n",
          "| task | family | questions | A ICL | A | B | C | D | E | G | D − A | B − A | C − A | D − E | B demo labels (distinct, A vs B) | shots A/B |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows_t = []
    for t in tasks:
        m = mats[t]
        v = {a: 100 * m[a, 200].mean() for a in ARMS}
        la = np.mean([len(set(runs[t]["A", s][0]["demo_labels"])) for s in SEEDS])
        lb = np.mean([len(set(runs[t]["B", s][0]["demo_labels"])) for s in SEEDS])
        sa = min(runs[t]["A", s][0]["n_shots"] for s in SEEDS)
        sb = min(runs[t]["B", s][0]["n_shots"] for s in SEEDS)
        lab = f"{la:.1f} vs {lb:.1f}" if fam[t] == "clf" else "n/a"
        L.append(f"| {t} | {fam[t]} | {len(common[t])} | {100 * m['A', 0].mean():.1f} | " + " | ".join(f"{v[a]:.1f}" for a in ARMS)
                 + f" | {v['D'] - v['A']:+.1f} | {v['B'] - v['A']:+.1f} | {v['C'] - v['A']:+.1f} | {v['D'] - v['E']:+.1f} | {lab} | {sa}/{sb} |")
        rows_t.append(dict(task=t, family=fam[t], n_questions=len(common[t]), A_icl=round(100 * m["A", 0].mean(), 3),
                           B_icl=round(100 * m["B", 0].mean(), 3), **{a: round(v[a], 3) for a in ARMS}))
    wins = {k: sum(1 for r in rows_t if r[a] > r[b]) for k, (a, b) in dict(DA="DA", BA="BA", CA="CA", DE="DE").items()}
    L.append(f"\nTasks where the first arm is higher: D > A {wins['DA']}/{len(tasks)}, B > A {wins['BA']}/{len(tasks)}, "
             f"C > A {wins['CA']}/{len(tasks)}, D > E {wins['DE']}/{len(tasks)}.\n")

    # stages 1 and 2
    proxies = {t: json.loads((OUT / "proxy" / f"{t}.json").read_text()) for t in tasks}
    masks = {t: np.array(p["mask"], bool) for t, p in proxies.items()}
    pair = [int((masks[a] & masks[b]).sum()) for a, b in itertools.combinations(tasks, 2)]
    per_layer = np.mean([m.sum(1) for m in masks.values()], axis=0)
    L += ["\n## Stage 1: proxies and selected heads (72 of 720)\n",
          f"Proxy loss, median over tasks: {np.median([p['loss_per_step'][0] for p in proxies.values()]):.3f} before training → "
          f"{np.median([p['final_loss'] for p in proxies.values()]):.3f} after 20 steps "
          f"(max final {max(p['final_loss'] for p in proxies.values()):.3f}); "
          f"loss rose above its starting value at some step in {sum(max(p['loss_per_step']) > p['loss_per_step'][0] * 1.001 for p in proxies.values())} tasks.\n",
          f"Mean selected heads per layer (0–35): {', '.join(f'{x:.1f}' for x in per_layer)}. "
          f"Layers 0–2 hold {100 * per_layer[:3].sum() / 72:.0f}% of the selected heads (8% of all heads).\n",
          f"Overlap of two tasks' masks: mean {np.mean(pair):.1f} of 72 (range {min(pair)}–{max(pair)}; chance 7.2).\n" if pair else ""]
    ov_e = [r["overlap_with_H"] for t in tasks for s in SEEDS for r in runs[t]["E", s]]
    L.append(f"Random masks (E) overlap H in {np.mean(ov_e):.1f} of 72 heads on average (range {min(ov_e)}–{max(ov_e)}).\n")
    probes = {(t, s): json.loads((OUT / "probe" / f"{t}_s{s}.json").read_text()) for t in tasks for s in SEEDS}
    ov, ova, skipped = [], [], 0
    for (t, s), p in probes.items():
        rank = lambda key: {c["id"] for c in sorted(p["candidates"], key=lambda c: (-c[key], c["id"]))[:16]}
        ov.append(len(rank("p2d_score") & rank("accuracy_only")))
        ova.append(len(rank("p2d_score") & set(runs[t]["A", s][0]["demo_ids"])))
        skipped += p["skipped_queries"]
    L += ["\n## Stage 2: probing\n",
          f"Mean round accuracy {np.mean([p['mean_round_accuracy'] for p in probes.values()]):.3f}; "
          f"rounds per seed {np.mean([p['n_rounds'] for p in probes.values()]):.0f}; queries skipped for length {skipped}. "
          f"P2D top-16 shares {np.mean(ov):.1f} of 16 demonstrations with the accuracy-only top-16 and {np.mean(ova):.1f} with the random prefix A.\n"]
    upd = lambda a: np.mean([r["fit"]["update_l2"]["value"] for t in tasks for s in SEEDS for r in runs[t][a, s]])
    lossl = lambda a: np.mean([r["fit"]["loss_last"] for t in tasks for s in SEEDS for r in runs[t][a, s]])
    L.append(f"\nCache update size (V, L2) and final training loss, mean over fits: A {upd('A'):.1f} / {lossl('A'):.3f}; "
             f"B {upd('B'):.1f} / {lossl('B'):.3f}; C {upd('C'):.1f} / {lossl('C'):.3f}; D {upd('D'):.1f} / {lossl('D'):.3f}; "
             f"E {upd('E'):.1f} / {lossl('E'):.3f}.\n")
    ok = all(r["fit"]["frozen_bitwise_equal"] for t in tasks for rs in runs[t].values() for r in rs)
    L.append(f"Frozen heads bitwise equal to initialization in every masked fit: **{ok}**.\n")
    xs = [t for t in tasks if has_r[t]]
    if xs:
        d = [100 * (mats[t]["A", 200].mean() - mats[t]["X", 200].mean()) for t in xs]
        L.append(f"Arm A against the archived round-2 standard run on the same demonstrations and questions ({len(xs)} tasks): "
                 f"mean difference {np.mean(d):+.2f} points, largest per-task |difference| {max(map(abs, d)):.2f}.\n")

    sec = lambda a, k: np.median([r["fit"]["seconds"][k] for t in tasks for s in SEEDS for r in runs[t][a, s]])
    L += ["\n## Cost (medians, RTX 5090)\n", "| component | seconds |", "|---|---|",
          f"| proxy training, 20 full-batch steps, 774 M parameters (once per task) | {np.median([p['seconds']['proxy_training'] for p in proxies.values()]):.1f} |",
          f"| head scoring, 720 heads (once per task) | {np.median([p['seconds']['head_scoring'] for p in proxies.values()]):.2f} |",
          f"| demonstration probing (once per seed) | {np.median([p['seconds'] for p in probes.values()]):.1f} |",
          f"| CT-KV adaptation, 200 steps: A / D | {sec('A', 'adaptation'):.2f} / {sec('D', 'adaptation'):.2f} |",
          f"| peak GPU memory, proxy / CT-KV fit | {max(p['peak_gpu_bytes'] for p in proxies.values()) / 2**30:.1f} / "
          f"{max(r['fit']['peak_gpu_bytes'] for t in tasks for rs in runs[t].values() for r in rs) / 2**30:.1f} GiB |"]

    (OUT / "REPORT_results.md").write_text("\n".join(L) + "\n")
    for name, rows in (("contrasts.csv", rows_c), ("per_task.csv", rows_t)):
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    with gzip.open(OUT / "predictions.jsonl.gz", "wt") as f:
        for t in tasks:
            for (a, s), rs in sorted(runs[t].items()):
                for r in rs:
                    for step, c in r["checkpoints"].items():
                        for row in c["rows"]:
                            f.write(json.dumps(dict(task=t, name=r["name"], seed=s, step=int(step), qid=row[0],
                                                    pred=row[1], gold=row[2])) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
