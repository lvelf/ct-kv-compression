"""Paired analysis of the P2D -> CT-KV pilot. CPU only. Writes REPORT_results.md and CSVs."""
import csv
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results" / "ctkv_p2d_pilot"
TASKS = ("boolean_expressions", "date_understanding")
STEPS = ("0", "4", "8", "16")
ARMS = {"A": "random demos, all heads (standard CT-KV)", "B": "P2D demos, all heads",
        "C": "random demos, H", "D": "P2D demos, H", "E": "P2D demos, random heads (mean of 3 masks)",
        "F": "dataset-aware refinement, all heads", "G": "accuracy-only ranking, all heads"}
CONTRASTS = [("D", "A", "combined method"), ("B", "A", "demonstration selection"),
             ("C", "A", "selective updating, original demos"), ("D", "E", "identity of update heads"),
             ("D", "B", "selective updating, selected demos"), ("B", "F", "P2D vs dataset-aware refinement"),
             ("B", "G", "head-weighted vs accuracy-only scoring"), ("G", "A", "accuracy-only selection")]
N_BOOT = 5000


def load(variant, task):
    """runs[arm][seed] = list of result dicts (one per mask for E)."""
    runs = {}
    base = ROOT / "runs" / variant / task
    for path in sorted(base.glob("s*/*.json")):
        if path.name == "prefixes.json":
            continue
        r = json.loads(path.read_text())
        runs.setdefault(r["arm"], {}).setdefault(r["seed"], []).append(r)
    return runs


def correct(results, step):
    return np.mean([[int(x["exact_match"]) for x in r["checkpoints"][step]["rows"]] for r in results], axis=0)


def stat(results, step, key):
    return float(np.mean([r["checkpoints"][step]["scores"][key] for r in results]))


def boot(d, rng):
    """d: [seeds, questions] paired differences. Resample seeds and questions jointly."""
    ns, nq = d.shape
    ws = rng.multinomial(ns, np.ones(ns) / ns, size=N_BOOT)
    wq = rng.multinomial(nq, np.ones(nq) / nq, size=N_BOOT)
    draws = np.einsum("bi,ij,bj->b", ws, d, wq, optimize=True) * 100 / (ns * nq)
    return np.quantile(draws, [.025, .975])


def fmt(x, signed=False):
    return f"{x:+.2f}" if signed else f"{x:.2f}"


def section(variant, task, out, csv_rows, seed_rows):
    runs = load(variant, task)
    if not runs:
        return
    arms = [a for a in ARMS if a in runs]
    seeds = sorted(set.intersection(*(set(runs[a]) for a in arms)))
    rng = np.random.default_rng(4705)
    acc = {(a, s, st): 100 * correct(runs[a][s], st).mean() for a in arms for s in seeds for st in STEPS}
    title = f"{task} — {'original prompts' if variant == 'orig' else '2 True / 8 False stress test'}"
    out.append(f"\n## {title}\n")
    out.append(f"Seeds {seeds}; 200 fixed test questions; step 16 is the primary endpoint; step 0 is each prefix's own ICL.\n")
    out.append("| arm | " + " | ".join(f"s{s} ICL→16" for s in seeds) + " | mean ICL | mean step 16 | change from own ICL |")
    out.append("|---|" + "---|" * (len(seeds) + 3))
    for a in arms:
        icl = np.mean([acc[a, s, "0"] for s in seeds]); fin = np.mean([acc[a, s, "16"] for s in seeds])
        cells = " | ".join(f"{acc[a, s, '0']:.1f}→{acc[a, s, '16']:.1f}" for s in seeds)
        out.append(f"| {a}: {ARMS[a]} | {cells} | {fmt(icl)} | **{fmt(fin)}** | {fmt(fin - icl, True)} |")
        for s in seeds:
            for st in STEPS:
                seed_rows.append(dict(variant=variant, task=task, arm=a, seed=s, step=st, accuracy=round(acc[a, s, st], 3),
                                      n_fits=len(runs[a][s])))
    out.append("\nAccuracy by step (mean over seeds):\n")
    out.append("| arm | " + " | ".join(f"step {st}" for st in STEPS) + " |")
    out.append("|---|" + "---|" * len(STEPS))
    for a in arms:
        out.append(f"| {a} | " + " | ".join(fmt(np.mean([acc[a, s, st] for s in seeds])) for st in STEPS) + " |")

    def diff(left, right, step="16"):
        return np.stack([correct(runs[left][s], step) - correct(runs[right][s], step) for s in seeds])

    out.append("\nPaired contrasts at step 16 (percentage points; 95% paired bootstrap over seeds × questions, "
               f"{N_BOOT} draws; with {len(seeds)} seeds read the interval as descriptive):\n")
    out.append("| contrast | what it measures | Δ pp | 95% CI | per seed | questions fixed / broken |")
    out.append("|---|---|---|---|---|---|")

    def row(name, what, d):
        lo, hi = boot(d, rng)
        per = ", ".join(fmt(100 * x, True) for x in d.mean(1))
        out.append(f"| {name} | {what} | **{fmt(100 * d.mean(), True)}** | [{fmt(lo, True)}, {fmt(hi, True)}] | {per} | "
                   f"{(d > 0).sum()} / {(d < 0).sum()} |")
        csv_rows.append(dict(variant=variant, task=task, contrast=name, delta_pp=round(100 * d.mean(), 3),
                             ci_low=round(lo, 3), ci_high=round(hi, 3),
                             per_seed=" ".join(fmt(100 * x, True) for x in d.mean(1))))

    for left, right, what in CONTRASTS:
        if left in runs and right in runs:
            row(f"{left} − {right}", what, diff(left, right))
    if all(a in runs for a in "ABCD"):
        row("(D − B) − (C − A)", "interaction of selection and selective updating", diff("D", "B") - diff("C", "A"))
    for a in arms:
        d = np.stack([correct(runs[a][s], "16") - correct(runs[a][s], "0") for s in seeds])
        row(f"{a}₁₆ − {a}₀", "change from own ICL", d)

    if task == "boolean_expressions":
        out.append("\nPrediction direction (mean over seeds; the test set has 106 True and 94 False answers, 53% True):\n")
        out.append("| arm | demo labels T:F per seed | True-prediction rate ICL→16 | accuracy on gold True ICL→16 | accuracy on gold False ICL→16 |")
        out.append("|---|---|---|---|---|")
        for a in arms:
            labels = ", ".join(f"{runs[a][s][0]['demo_label_counts'].get('True', 0)}:{runs[a][s][0]['demo_label_counts'].get('False', 0)}" for s in seeds)
            cells = []
            for key, scale in (("n_pred_true", 0.5), ("accuracy_true", 100), ("accuracy_false", 100)):
                v0 = np.mean([stat(runs[a][s], "0", key) for s in seeds]) * scale
                v1 = np.mean([stat(runs[a][s], "16", key) for s in seeds]) * scale
                cells.append(f"{v0:.1f}%→{v1:.1f}% ({v1 - v0:+.1f})")
            out.append(f"| {a} | {labels} | " + " | ".join(cells) + " |")
    else:
        out.append("\nDoes D retain the full-update gain over ICL? Gain from own ICL at step 16: "
                   + "; ".join(f"{a} {np.mean([acc[a, s, '16'] - acc[a, s, '0'] for s in seeds]):+.2f}" for a in arms) + " pp.\n")

    if "E" in runs:
        ov = [r["overlap_with_H"] for s in seeds for r in runs["E"][s]]
        out.append(f"\nRandom-head masks (E): 26 heads with H's per-layer counts; overlap with H per mask "
                   f"{ov[:len(runs['E'][seeds[0]])]} of 26 (same three masks for every seed).\n")
    ok = all(r["fit"]["frozen_bitwise_equal"] for a in arms for s in seeds for r in runs[a][s])
    shared = []
    for s in seeds:
        for group in (("A", "C"), ("B", "D", "E")):
            keys = {(r["checkpoints"]["0"]["cache_sha256"], r["checkpoints"]["0"]["first_query_logits_sha256"],
                     tuple(x["prediction"] for x in r["checkpoints"]["0"]["rows"]))
                    for a in group if a in runs for r in runs[a][s]}
            shared.append(len(keys) == 1)
    out.append(f"Checks: frozen heads bitwise equal to initialization in every fit: **{ok}**; arms sharing a prefix have "
               f"identical step-0 cache, first-query logits and predictions: **{all(shared)}**.\n")

    t = lambda a, key: np.mean([r["fit"]["seconds"][key] for s in seeds for r in runs[a][s]])
    ev = np.mean([r["checkpoints"]["16"]["seconds"] for a in arms for s in seeds for r in runs[a][s]])
    peak = max(r["fit"]["peak_gpu_bytes"] for a in arms for s in seeds for r in runs[a][s]) / 2 ** 30
    heads_path = ROOT / "proxy" / task / "heads.json"
    if heads_path.exists():
        h = json.loads(heads_path.read_text())
        probe_s = np.mean([json.loads(p.read_text())["seconds"] for p in (ROOT / "probe" / task).glob("s*.json")])
        one_off_full = h["seconds"]["proxy_training"] + h["seconds"]["head_scoring"] + probe_s + t("D", "adaptation") if "D" in runs else float("nan")
        one_off_std = t("A", "adaptation")
        per_q = ev / 200
        out.append("Cost (seconds, RTX 5090):\n")
        out.append("| component | seconds |")
        out.append("|---|---|")
        out.append(f"| proxy training, 20 full-batch steps over 8.03 B parameters (once per task) | {h['seconds']['proxy_training']:.0f} |")
        out.append(f"| head scoring, 1,024 query heads (once per task) | {h['seconds']['head_scoring']:.1f} |")
        out.append(f"| demonstration probing, 80 rounds (once per seed) | {probe_s:.1f} |")
        out.append(f"| CT-KV adaptation, 16 steps: A / D | {one_off_std:.2f} / {t('D', 'adaptation') if 'D' in runs else float('nan'):.2f} |")
        out.append(f"| evaluation of 200 questions with a tuned cache | {ev:.1f} |")
        out.append(f"| one-off end-to-end: standard CT-KV (A) / full P2D pipeline (D) | {one_off_std:.1f} / {one_off_full:.0f} |")
        out.append(f"| amortized per query at 200 prefix reuses: A / D | {one_off_std / 200 + per_q:.3f} / {one_off_full / 200 + per_q:.2f} |")
        out.append(f"\nPeak GPU memory: proxy training {h['peak_gpu_bytes']['proxy_training'] / 2 ** 30:.1f} GiB; "
                   f"CT-KV fits and evaluation {peak:.1f} GiB.\n")


def heads_section(out):
    out.append("\n## Stage 1: proxy and selected heads\n")
    for task in TASKS:
        path = ROOT / "proxy" / task / "heads.json"
        if not path.exists():
            continue
        h = json.loads(path.read_text())
        kv = np.array(h["kv_head_scores"]); mask = np.array(h["mask"])
        loss = h["loss_per_step"]
        out.append(f"**{task}.** Proxy loss before each update: " + ", ".join(f"{x:.3f}" for x in loss)
                   + f"; after the last update {h['final_loss']:.3f}. KV-group W1 score: min {kv.min():.3g}, "
                   f"median {np.median(kv):.3g}, max {kv.max():.3g}; selection threshold {kv[mask == 1].min():.3g}. "
                   f"Selected heads per layer (0–31): {h['selected_per_layer']}.\n")
    hs = [json.loads((ROOT / "proxy" / t / "heads.json").read_text()) for t in TASKS if (ROOT / "proxy" / t / "heads.json").exists()]
    if len(hs) == 2:
        a, b = (np.array(h["mask"]) for h in hs)
        ra, rb = (np.array(h["kv_head_scores"]).ravel() for h in hs)
        rank = lambda x: np.argsort(np.argsort(x))
        out.append(f"Overlap of the two tasks' masks: {int((a & b).sum())} of 26 heads; Spearman correlation of the 256 "
                   f"KV-head scores {np.corrcoef(rank(ra), rank(rb))[0, 1]:.3f}.\n")


def probe_section(out):
    out.append("\n## Stage 2: demonstration probing\n")
    out.append("| task | seed | mean round accuracy | score range (min / median / max) ×1e3 | selected labels | "
               "overlap P2D top-10 with accuracy-only top-10 | Spearman(P2D score, accuracy-only) | overlap with random prefix A |")
    out.append("|---|---|---|---|---|---|---|---|")
    for task in TASKS:
        for path in sorted((ROOT / "probe" / task).glob("s*.json")):
            p = json.loads(path.read_text())
            pre_path = ROOT / "runs" / "orig" / task / path.name.replace(".json", "") / "prefixes.json"
            if not pre_path.exists():
                continue
            pre = json.loads(pre_path.read_text())
            sc = np.array([c["p2d_score"] for c in p["candidates"]]); ac = np.array([c["accuracy_only"] for c in p["candidates"]])
            rank = lambda x: np.argsort(np.argsort(x))
            labels = {}
            for lab in pre["labels"]["B"]:
                labels[lab] = labels.get(lab, 0) + 1
            out.append(f"| {task} | {p['seed']} | {p['mean_round_accuracy']:.3f} | {1e3 * sc.min():.2f} / {1e3 * np.median(sc):.2f} / {1e3 * sc.max():.2f} | "
                       f"{dict(sorted(labels.items()))} | {len(set(pre['arms']['B']) & set(pre['arms']['G']))}/10 | "
                       f"{np.corrcoef(rank(sc), rank(ac))[0, 1]:.2f} | {len(set(pre['arms']['B']) & set(pre['arms']['A']))}/10 |")


def main():
    out = ["# P2D → CT-KV pilot: generated results", "",
           "Generated by `p2d_analyze.py` from `runs/`, `probe/` and `proxy/`. Interpretation is in `REPORT.md`."]
    csv_rows, seed_rows = [], []
    heads_section(out)
    probe_section(out)
    for variant, task in (("orig", TASKS[0]), ("orig", TASKS[1]), ("stress", TASKS[0])):
        section(variant, task, out, csv_rows, seed_rows)
    (ROOT / "REPORT_results.md").write_text("\n".join(out) + "\n")
    for name, rows in (("contrasts.csv", csv_rows), ("per_seed.csv", seed_rows)):
        if rows:
            with (ROOT / name).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
    with gzip.open(ROOT / "predictions.jsonl.gz", "wt") as f:
        for path in sorted((ROOT / "runs").glob("*/*/s*/*.json")):
            if path.name == "prefixes.json":
                continue
            r = json.loads(path.read_text())
            for step, c in r["checkpoints"].items():
                for x in c["rows"]:
                    f.write(json.dumps(dict(variant=r["variant"], task=r["task"], seed=r["seed"], run=r["name"], step=int(step),
                                            row_id=x["row_id"], gold=x["gold"], prediction=x["prediction"],
                                            exact_match=x["exact_match"])) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
