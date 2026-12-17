"""Tables for the Stage 1 + 2 + 3 end-to-end run. Writes CSVs and REPORT_results.md under results/ctkv_stage123_end_to_end/.

Accuracy: mean over seeds per task, then tasks equal weight. Paired differences: 5,000 bootstrap draws that resample
seeds and common question IDs inside every task, with the same indices for every arm. Time and size: median over seeds
per task; paired saving = 1 - new/old and paired speed-up = old/new per task x seed, median over seeds, then over tasks;
their intervals resample seeds inside every task.
"""
import csv
import json
from collections import defaultdict

import numpy as np

from common import (ARMS, BBH_BOOLEAN_SEEDS, BBH_SEEDS, CONTRASTS, EXPECTED, NLPLR_SEEDS, OUT, REPO, STEPS, TRAJECTORIES, raw_path)
import checks

DRAWS = 5000
SYS = ("cache_mib", "ready_s", "adapt_s", "eval_s", "total_s", "select_s", "encode_s", "prefill_s", "prune_s", "update_s")
ARM_DESC = {"baseline": ("A random", "100%"), "s1": ("D", "100%"), "s12": ("D", "50%"), "s13": ("D", "100%"), "s123": ("D", "50%")}


def macro_f1(pred, gold):
    """train.compute_macrof1_or_accuracy for classification (MetaICL): F1 per gold label, unweighted mean."""
    rec, prec = defaultdict(list), defaultdict(list)
    for p, g in zip(pred, gold):
        p, g = p.strip(), g.strip()
        rec[g].append(p == g)
        prec[p].append(p == g)
    f1 = []
    for k in rec:
        pr, rc = (np.mean(prec[k]) if k in prec else 1.0), np.mean(rec[k])
        f1.append(0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    return float(np.mean(f1))


def load():
    """data[bench][task][seed][arm] = dict(q, correct, pred, gold, metrics...) for complete task x seed units."""
    plan = json.loads((OUT / "plan.json").read_text())
    units = dict(bbh=[(t, int(s)) for t, v in plan["bbh"]["tasks"].items() for s in v["seeds"]],
                 nlplr=[(t, s) for t in plan["nlplr"]["tasks"] for s in NLPLR_SEEDS])
    data, missing = {"bbh": defaultdict(dict), "nlplr": defaultdict(dict)}, []
    for bench, us in units.items():
        for task, seed in us:
            paths = {t: raw_path(bench, task, seed, t) for t in TRAJECTORIES}
            if not all(p.exists() for p in paths.values()):
                missing.append((bench, task, seed, [t for t, p in paths.items() if not p.exists()]))
                continue
            raw = {t: json.loads(p.read_text()) for t, p in paths.items()}
            arms = {}
            for arm, (t, e) in ARMS.items():
                end = raw[t]["endpoints"][e]
                rows = checks.rows_of(bench, end)
                arms[arm] = dict(q=[r[0] for r in rows], gold=[r[1] for r in rows], pred=[r[2] for r in rows],
                                 correct=np.array([r[3] for r in rows], dtype=np.float64), peak_train_mib=raw[t]["peak_train_mib"],
                                 **{k: end[k] for k in SYS})
            ref = arms["baseline"]
            assert all(a["q"] == ref["q"] and a["gold"] == ref["gold"] for a in arms.values()), (bench, task, seed)
            data[bench][task][seed] = arms
    return plan, units, data, missing


def families(plan):
    nl = plan["nlplr"]["tasks"]
    return {
        "BBH (27 configurations, seeds 1000-1002)": ("bbh", sorted(plan["bbh"]["tasks"]), BBH_SEEDS),
        "BBH Boolean only (20 seeds)": ("bbh", ["boolean_expressions"], BBH_BOOLEAN_SEEDS),
        "NLP-LR (21 tasks, seeds 1000-1009)": ("nlplr", sorted(nl), NLPLR_SEEDS),
        "NLP-LR classification (12 tasks)": ("nlplr", sorted(t for t in nl if nl[t]["family"] == "clf"), NLPLR_SEEDS),
        "NLP-LR multiple choice (9 tasks)": ("nlplr", sorted(t for t in nl if nl[t]["family"] == "mc"), NLPLR_SEEDS),
    }


class Boot:
    """Per-task bootstrap means of every arm with shared seed and question indices."""

    def __init__(self, data, rng):
        self.data, self.rng, self.cache = data, rng, {}

    def task(self, bench, task, seeds):
        key = (bench, task, tuple(seeds))
        if key not in self.cache:
            d = self.data[bench][task]
            n = len(d[seeds[0]]["baseline"]["correct"])
            w = self.rng.multinomial(n, np.full(n, 1 / n), size=DRAWS) / n          # [draw, question]
            si = self.rng.integers(0, len(seeds), (DRAWS, len(seeds)))
            out = {}
            for arm in ARMS:
                c = np.stack([d[s][arm]["correct"] for s in seeds], 1)               # [question, seed]
                out[arm] = (np.take_along_axis(w @ c, si, 1).mean(1) * 100, c.mean() * 100)
            self.cache[key] = (out, si)
        return self.cache[key]

    def family(self, bench, tasks, seeds):
        boots = {a: np.zeros(DRAWS) for a in ARMS}
        point = {a: 0.0 for a in ARMS}
        for t in tasks:
            out, _ = self.task(bench, t, seeds)
            for a in ARMS:
                boots[a] += out[a][0] / len(tasks)
                point[a] += out[a][1] / len(tasks)
        return point, boots

    def system(self, bench, tasks, seeds, metric, new, old, kind):
        """Median over tasks of the per-task median of the paired ratio; interval over seeds inside each task."""
        f = (lambda n, o: 1 - n / o) if kind == "saving" else (lambda n, o: o / n)
        per_task, boot = [], np.zeros((DRAWS, len(tasks)))
        for j, t in enumerate(tasks):
            _, si = self.task(bench, t, seeds)
            d = self.data[bench][t]
            r = np.array([f(d[s][new][metric], d[s][old][metric]) for s in seeds])
            per_task.append(float(np.median(r)))
            boot[:, j] = np.median(r[si], 1)
        b = np.median(boot, 1)
        return float(np.median(per_task)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), per_task


def ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def f1_boot(data, task, seeds, rng):
    """Macro-F1 of one NLP-LR classification task per arm: (bootstrap draws, point), shared question and seed indices."""
    d = data["nlplr"][task]
    gold = np.array([g.strip() for g in d[seeds[0]]["baseline"]["gold"]])
    n = len(gold)
    w = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS) / n
    si = rng.integers(0, len(seeds), (DRAWS, len(seeds)))
    out = {}
    for arm in ARMS:
        per_seed = np.zeros((DRAWS, len(seeds)))
        for j, s in enumerate(seeds):
            pred = np.array([p.strip() for p in d[s][arm]["pred"]])
            total, count = np.zeros(DRAWS), np.zeros(DRAWS)
            for k in np.unique(gold):
                G, P = (gold == k).astype(np.float64), (pred == k).astype(np.float64)
                g, p_, tp = w @ G, w @ P, w @ (G * P)
                rec = np.divide(tp, g, out=np.zeros(DRAWS), where=g > 0)
                prec = np.divide(tp, p_, out=np.ones(DRAWS), where=p_ > 0)
                f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(DRAWS), where=prec + rec > 0)
                total += np.where(g > 0, f1, 0)
                count += g > 0
            per_seed[:, j] = total / count
        point = np.mean([macro_f1(d[s][arm]["pred"], d[s][arm]["gold"]) for s in seeds]) * 100
        out[arm] = (np.take_along_axis(per_seed, si, 1).mean(1) * 100, point)
    return out


def fmt_ci(p, lo, hi, d=2):
    return f"{p:+.{d}f} [{lo:+.{d}f}, {hi:+.{d}f}]"


def main():
    plan, units, data, missing = load()
    rng = np.random.default_rng(4705)
    boot = Boot(data, rng)
    fams = families(plan)
    L = []

    # ---- coverage
    cov = checks.coverage(units["bbh"], units["nlplr"])
    done = {b: sum(c["complete"] for c in cov if c["bench"] == b) for b in ("bbh", "nlplr")}
    preds = {b: 5 * sum(c["n_questions"] for c in cov if c["bench"] == b and c["complete"]) for b in ("bbh", "nlplr")}
    bad = [c for c in cov if c["complete"] and not c["checks_pass"]]
    with open(OUT / "coverage.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cov[0]))
        w.writeheader()
        w.writerows(cov)
    complete = not missing and not bad
    L += ["## Coverage", "", "| benchmark | task x seed units | trajectories | endpoints | predictions | expected predictions |", "|---|---|---|---|---|---|"]
    for b in ("bbh", "nlplr"):
        L.append(f"| {b} | {done[b]} / {len(units[b])} | {3 * done[b]} / {EXPECTED[b]['trajectories']} | {5 * done[b]} / {EXPECTED[b]['endpoints']} "
                 f"| {preds[b]:,} | {EXPECTED[b]['predictions']:,} |")
    L += ["", f"- Units missing a trajectory: {len(missing)}. Units failing an alignment or cache check: {len(bad)}."
          + ("" if complete else " **The run is not complete; the tables below cover the finished units only.**"),
          "- Units where arm D is identical to the random draw A (A is the first of D's 32 candidates): "
          + ", ".join(f"{b} {sum(1 for c in cov if c['bench'] == b and c['D_is_the_random_draw'])} of {done[b]}" for b in ("bbh", "nlplr")) + ".", ""]

    # ---- per seed / per task CSVs
    seed_rows, task_rows = [], []
    for bench in ("bbh", "nlplr"):
        for task in sorted(data[bench]):
            is_clf = bench == "nlplr" and plan["nlplr"]["tasks"][task]["family"] == "clf"
            for seed in sorted(data[bench][task]):
                for arm, a in data[bench][task][seed].items():
                    seed_rows.append(dict(bench=bench, task=task, seed=seed, arm=arm, n_questions=len(a["q"]),
                                          accuracy=100 * a["correct"].mean(),
                                          macro_f1=100 * macro_f1(a["pred"], a["gold"]) if is_clf else "",
                                          peak_train_mib=a["peak_train_mib"], **{k: a[k] for k in SYS}))
    with open(OUT / "per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(seed_rows[0]))
        w.writeheader()
        w.writerows(seed_rows)
    by = defaultdict(list)
    for r in seed_rows:
        by[(r["bench"], r["task"], r["arm"])].append(r)
    for (bench, task, arm), rs in sorted(by.items()):
        main_seeds = BBH_SEEDS if bench == "bbh" else NLPLR_SEEDS
        sel = [r for r in rs if r["seed"] in main_seeds]
        task_rows.append(dict(bench=bench, task=task, arm=arm, seeds=len(sel), accuracy=np.mean([r["accuracy"] for r in sel]),
                              macro_f1=np.mean([r["macro_f1"] for r in sel]) if sel and sel[0]["macro_f1"] != "" else "",
                              **{k: float(np.median([r[k] for r in sel])) for k in SYS + ("peak_train_mib",)}))
    with open(OUT / "per_task.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(task_rows[0]))
        w.writeheader()
        w.writerows(task_rows)
    T = {(r["bench"], r["task"], r["arm"]): r for r in task_rows}

    def usable(bench, tasks, seeds):
        return [t for t in tasks if all(s in data[bench].get(t, {}) for s in seeds)]

    def seeds_done(bench, tasks, seeds):
        """Seeds finished for every task of the family (the whole list once the run is complete)."""
        return tuple(s for s in seeds if all(s in data[bench].get(t, {}) for t in tasks))

    # ---- five-row tables, contrasts, system metrics
    bench_rows, contrast_rows, sys_rows = [], [], []
    for name, (bench, tasks, all_seeds) in fams.items():
        seeds = seeds_done(bench, tasks, all_seeds)
        if not seeds:
            continue
        ts = usable(bench, tasks, seeds)
        if len(seeds) < len(all_seeds):
            name += f" — PARTIAL: seeds {list(seeds)} only"
        point, boots = boot.family(bench, ts, seeds)
        clf = [t for t in ts if bench == "nlplr" and plan["nlplr"]["tasks"][t]["family"] == "clf"]
        T_end, T_mid = STEPS[bench]
        L += [f"## {name}" + ("" if len(ts) == len(tasks) else f" — {len(ts)} of {len(tasks)} tasks complete"), "",
              "| arm | demonstrations | demo KV kept | update steps | accuracy | − baseline [95% CI] |"
              + (" macro-F1 (classification) |" if clf else "") + " cache MiB | ready s | adapt s | eval s | ready + eval s | peak train MiB |",
              "|---|---|---|---|---|---|" + ("---|" if clf else "") + "---|---|---|---|---|---|"]
        for arm in ARMS:
            med = lambda k: float(np.median([np.median([data[bench][t][s][arm][k] for s in seeds]) for t in ts]))
            d = boots[arm] - boots["baseline"]
            f1 = np.mean([np.mean([macro_f1(data[bench][t][s][arm]["pred"], data[bench][t][s][arm]["gold"]) for s in seeds]) for t in clf]) * 100 if clf else None
            row = dict(family=name, arm=arm, tasks=len(ts), seeds=len(seeds), accuracy=point[arm], diff_vs_baseline=point[arm] - point["baseline"],
                       ci_low=ci(d)[0], ci_high=ci(d)[1], macro_f1_classification=f1 if clf else "",
                       **{k: med(k) for k in SYS + ("peak_train_mib",)})
            bench_rows.append(row)
            L.append(f"| **{arm}** | {ARM_DESC[arm][0]} | {ARM_DESC[arm][1]} | {T_mid if ARMS[arm][1] == 'mid' else T_end} | {point[arm]:.2f} | "
                     + ("—" if arm == "baseline" else fmt_ci(point[arm] - point["baseline"], *ci(d)))
                     + (f" | {f1:.2f}" if clf else "") + f" | {row['cache_mib']:.1f} | {row['ready_s']:.2f} | {row['adapt_s']:.2f} | {row['eval_s']:.2f} "
                     f"| {row['total_s']:.2f} | {row['peak_train_mib']:.0f} |")
        L += ["", "| contrast | accuracy difference [95% CI] | tasks up / down / equal | fixed / broken (seed x question) |", "|---|---|---|---|"]
        for x, y in CONTRASTS:
            d = boots[x] - boots[y]
            per = [np.mean([data[bench][t][s][x]["correct"].mean() - data[bench][t][s][y]["correct"].mean() for s in seeds]) for t in ts]
            fixed = sum(int(((data[bench][t][s][x]["correct"] == 1) & (data[bench][t][s][y]["correct"] == 0)).sum()) for t in ts for s in seeds)
            broken = sum(int(((data[bench][t][s][x]["correct"] == 0) & (data[bench][t][s][y]["correct"] == 1)).sum()) for t in ts for s in seeds)
            up, down = sum(v > 1e-12 for v in per), sum(v < -1e-12 for v in per)
            contrast_rows.append(dict(family=name, contrast=f"{x} - {y}", diff=point[x] - point[y], ci_low=ci(d)[0], ci_high=ci(d)[1],
                                      tasks_up=up, tasks_down=down, tasks_equal=len(ts) - up - down, fixed=fixed, broken=broken,
                                      excludes_zero=bool(ci(d)[0] > 0 or ci(d)[1] < 0)))
            L.append(f"| {'**' if (x, y) == CONTRASTS[0] else ''}{x} − {y}{'**' if (x, y) == CONTRASTS[0] else ''} | {fmt_ci(point[x] - point[y], *ci(d))} "
                     f"| {up} / {down} / {len(ts) - up - down} | {fixed:,} / {broken:,} |")
        L += ["", "| paired system contrast (median over tasks) [95% CI over seeds] | cache saving | adaptation speed-up | ready speed-up | eval speed-up | ready + eval speed-up |",
              "|---|---|---|---|---|---|"]
        for x, y in (("s123", "baseline"), ("s12", "s1"), ("s13", "s1"), ("s123", "s12"), ("s123", "s13"), ("s1", "baseline")):
            cells = []
            for metric, kind in (("cache_mib", "saving"), ("adapt_s", "speedup"), ("ready_s", "speedup"), ("eval_s", "speedup"), ("total_s", "speedup")):
                p, lo, hi, _ = boot.system(bench, ts, seeds, metric, x, y, kind)
                sys_rows.append(dict(family=name, contrast=f"{x} vs {y}", metric=metric, kind=kind, value=p, ci_low=lo, ci_high=hi))
                cells.append(f"{100 * p:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]" if kind == "saving" else f"{p:.2f}× [{lo:.2f}, {hi:.2f}]")
            L.append(f"| {x} vs {y} | " + " | ".join(cells) + " |")
        L.append("")

    # ---- NLP-LR in the MetaICL metric: macro-F1 for classification, accuracy for multiple choice
    f1_rows = []
    _, nl_tasks, nl_seeds = fams["NLP-LR (21 tasks, seeds 1000-1009)"]
    if all(s in data["nlplr"].get(t, {}) for t in nl_tasks for s in nl_seeds):
        clf = [t for t in nl_tasks if plan["nlplr"]["tasks"][t]["family"] == "clf"]
        per = {t: (f1_boot(data, t, nl_seeds, rng) if t in clf else boot.task("nlplr", t, nl_seeds)[0]) for t in nl_tasks}
        groups = {"macro-F1, 12 classification tasks": clf, "MetaICL score, 21 tasks (macro-F1 for classification, accuracy for multiple choice)": nl_tasks}
        agg = {g: {a: (sum(per[t][a][0] for t in ts) / len(ts), sum(per[t][a][1] for t in ts) / len(ts)) for a in ARMS} for g, ts in groups.items()}
        L += ["## NLP-LR in the MetaICL metric (macro-F1 for classification, accuracy for multiple choice)", "",
              "| arm | " + " | ".join(f"{g} | − baseline [95% CI]" for g in groups) + " |", "|---|---|---|---|---|"]
        for a in ARMS:
            L.append(f"| **{a}** | " + " | ".join(f"{agg[g][a][1]:.2f} | " + ("—" if a == "baseline" else fmt_ci(agg[g][a][1] - agg[g]["baseline"][1], *ci(agg[g][a][0] - agg[g]["baseline"][0]))) for g in groups) + " |")
        L += ["", "| contrast | " + " | ".join(f"{g} [95% CI] | tasks up / down" for g in groups) + " |", "|---|---|---|---|---|"]
        for x, y in CONTRASTS:
            cells = []
            for g, ts in groups.items():
                d = agg[g][x][0] - agg[g][y][0]
                up, down = sum(per[t][x][1] - per[t][y][1] > 1e-9 for t in ts), sum(per[t][x][1] - per[t][y][1] < -1e-9 for t in ts)
                f1_rows.append(dict(metric=g, contrast=f"{x} - {y}", diff=agg[g][x][1] - agg[g][y][1], ci_low=ci(d)[0], ci_high=ci(d)[1], tasks_up=up, tasks_down=down))
                cells.append(f"{fmt_ci(agg[g][x][1] - agg[g][y][1], *ci(d))} | {up} / {down}")
            L.append(f"| {x} − {y} | " + " | ".join(cells) + " |")
        L += ["", "| classification task | " + " | ".join(f"{a} F1" for a in ARMS) + " | s123 − baseline F1 [95% CI] |", "|---|---|---|---|---|---|---|"]
        for t in clf:
            L.append(f"| {t} | " + " | ".join(f"{per[t][a][1]:.1f}" for a in ARMS) + f" | {fmt_ci(per[t]['s123'][1] - per[t]['baseline'][1], *ci(per[t]['s123'][0] - per[t]['baseline'][0]), d=1)} |")
        L.append("")

    # ---- per task: baseline vs s123
    for name in ("BBH (27 configurations, seeds 1000-1002)", "NLP-LR (21 tasks, seeds 1000-1009)"):
        bench, tasks, all_seeds = fams[name]
        seeds = seeds_done(bench, tasks, all_seeds)
        if not seeds:
            continue
        ts = usable(bench, tasks, seeds)
        L += [f"## Per task, baseline vs s123 — {name}" + ("" if len(seeds) == len(all_seeds) else f" — PARTIAL: seeds {list(seeds)} only"), "",
              "| task | baseline | s1 | s12 | s13 | s123 | s123 − baseline [95% CI] | fixed / broken | cache MiB baseline → s123 (saving) | adaptation speed-up | ready speed-up |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
        for t in ts:
            out, _ = boot.task(bench, t, seeds)
            d = out["s123"][0] - out["baseline"][0]
            x, y = [data[bench][t][s]["s123"] for s in seeds], [data[bench][t][s]["baseline"] for s in seeds]
            fixed = sum(int(((a["correct"] == 1) & (b["correct"] == 0)).sum()) for a, b in zip(x, y))
            broken = sum(int(((a["correct"] == 0) & (b["correct"] == 1)).sum()) for a, b in zip(x, y))
            med = lambda f: float(np.median([f(a, b) for a, b in zip(x, y)]))
            L.append(f"| {t} | " + " | ".join(f"{out[a][1]:.1f}" for a in ARMS) + f" | {fmt_ci(out['s123'][1] - out['baseline'][1], *ci(d), d=1)} | {fixed} / {broken} "
                     f"| {np.median([b['cache_mib'] for b in y]):.1f} → {np.median([a['cache_mib'] for a in x]):.1f} ({100 * med(lambda a, b: 1 - a['cache_mib'] / b['cache_mib']):.0f}%) "
                     f"| {med(lambda a, b: b['adapt_s'] / a['adapt_s']):.2f}× | {med(lambda a, b: b['ready_s'] / a['ready_s']):.2f}× |")
        L.append("")

    # ---- cost breakdown
    L += ["## Where the preparation time goes (median over tasks of the per-task median, seconds)", "",
          "| benchmark | arm | select | encode | prefill | prune (score + move) | update | adapt | ready |", "|---|---|---|---|---|---|---|---|---|"]
    for name in ("BBH (27 configurations, seeds 1000-1002)", "NLP-LR (21 tasks, seeds 1000-1009)"):
        for r in bench_rows:
            if r["family"].startswith(name):
                L.append(f"| {name.split(' (')[0]} | {r['arm']} | {r['select_s']:.4f} | {r['encode_s']:.4f} | {r['prefill_s']:.3f} | {r['prune_s']:.3f} "
                         f"| {r['update_s']:.2f} | {r['adapt_s']:.2f} | {r['ready_s']:.2f} |")
    L.append("")

    for name, rows in (("per_benchmark.csv", bench_rows), ("contrasts.csv", contrast_rows), ("system_contrasts.csv", sys_rows), ("metaicl_metric_contrasts.csv", f1_rows)):
        if rows:
            with open(OUT / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    fails = [json.loads(l) for l in open(OUT / "failures.jsonl")] if (OUT / "failures.jsonl").exists() else []
    L += ["## Failures", "", f"- Logged trajectory failures (including ones that succeeded on retry): {len(fails)}."]
    for f_ in fails[:20]:
        L.append(f"  - {f_['time']} {f_['bench']} {f_['task']} s{f_['seed']} {f_['trajectory']}: {f_['error'].strip().splitlines()[-1][:200]}")
    L += [f"- Units still incomplete: {len(missing)}." + ("" if not missing else " " + "; ".join(f"{b} {t} s{s} ({', '.join(m)})" for b, t, s, m in missing[:30])), ""]
    (OUT / "REPORT_results.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
