"""Stage 1 conditional swaps: final analysis on the test file (NLP-LR).

Reads OUT/locked_selections.jsonl (one locked group per task x seed x arm), OUT/test_ids.json (questions that fit behind
every locked group), OUT/raw_test (one trajectory per distinct group) and OUT/raw_dev (selection cost only).

Conditions: A0 / A50 / A200, D0 / D50, and for every search arm X in R, M, G (and Req if present) X0 / X50: the locked
group read at step 0 and after 50 steps of the original CT-KV. Statistics as in PLAN.md: seed mean per task, tasks equal
weight, 5,000 paired bootstrap draws (seeds and question IDs within task, the same question draw for every seed and
arm, RNG seed 0).

Writes OUT/{coverage.csv, conditions.csv, contrasts.csv, per_task.csv, stability.csv, timing.csv, selection_summary.csv,
predictions_test.jsonl.gz, REPORT_results.md}.
Usage (from context-tuning/): python ../experiments/ctkv_stage1_conditional_swaps/swap_analyze.py --out ../results/ctkv_stage1_conditional_swaps
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import use  # noqa: E402

use("ctkv_accuracy_round2")

import argparse
import gzip
import json
import math
import os
from collections import defaultdict

import numpy as np

import round2_analyze as A
import swap_plan as S
import swap_select as X

SEARCH = ["R", "M", "G", "Req"]
CONTRASTS = [("G50", "R50", "MAIN: G − R (same candidates, same endpoint evaluations)"),
             ("G50", "D50", "MAIN: G − D50"), ("G50", "A200", "MAIN: G − A200 (target +7)"),
             ("M50", "R50", "M − R"), ("G50", "M50", "G − M"), ("R50", "D50", "R − D50"), ("M50", "D50", "M − D50"),
             ("R50", "A200", "R − A200"), ("M50", "A200", "M − A200"), ("D50", "A200", "D50 − A200"),
             ("D50", "A50", "selection: D50 − A50"), ("A50", "A200", "A50 − A200"), ("D0", "A0", "D0 − A0"),
             ("G0", "D0", "ICL start: G0 − D0"), ("M0", "D0", "ICL start: M0 − D0"), ("R0", "D0", "ICL start: R0 − D0"),
             ("G50", "G0", "update gain of G's group"), ("D50", "D0", "update gain of D"), ("A200", "A0", "A200 − A0")]
INTER = [("G", "(G50 − D50) − (G0 − D0)"), ("M", "(M50 − D50) − (M0 − D0)"), ("R", "(R50 − D50) − (R0 − D0)")]


def main(out):
    locked = [json.loads(l) for l in open(out / "locked_selections.jsonl")]
    tids = json.load(open(out / "test_ids.json"))
    arms = [a for a in ["A", "D"] + SEARCH if any(r["arm"] == a for r in locked)]
    conds = ["A0", "A50", "A200", "D0", "D50"] + [f"{a}{s}" for a in arms[2:] for s in (0, 50)]
    k = {c: i for i, c in enumerate(conds)}
    contrasts = [c for c in CONTRASTS if c[0] in k and c[1] in k]
    tasks = sorted(tids)
    seeds = sorted({r["seed"] for r in locked})
    fam = {t: tids[t]["family"] for t in tasks}
    by = {(r["task"], r["seed"], r["arm"]): r for r in locked}
    cache, data, cov, pending = {}, {}, [], 0
    gz = gzip.open(out / "predictions_test.jsonl.gz", "wt")
    written = set()
    for t in tasks:
        ids = tids[t]["ids"]
        good = [s for s in seeds if all(os.path.exists(by[(t, s, a)]["out"]) for a in arms)]
        pending += len(seeds) - len(good)
        cov.append(dict(task=t, family=fam[t], seeds_expected=len(seeds), seeds_complete=len(good), questions_in_file=tids[t]["n_test"],
                        questions_evaluated=len(ids), coverage=len(ids) / tids[t]["n_test"]))
        if not good:
            continue
        M = np.zeros((len(conds), len(good), len(ids)))
        for si, s in enumerate(good):
            for a in arms:
                r = by[(t, s, a)]
                if r["out"] not in cache:
                    cache[r["out"]] = json.load(open(r["out"]))
                res = cache[r["out"]]
                pos = {q["qid"]: n for n, q in enumerate(res["questions"])}
                assert set(ids) <= set(pos), (t, s, a, "locked test IDs missing from the runner output")
                for step in ((0, 50, 200) if a == "A" else (0, 50)):
                    loss = res["checkpoints"][str(step)]["loss"]
                    M[k[f"{a}{step}"], si] = [res["questions"][pos[i]]["options"][int(np.argmin(loss[pos[i]]))] ==
                                              res["questions"][pos[i]]["gold"] for i in ids]
                if r["out"] not in written:
                    written.add(r["out"])
                    for i in ids:
                        q = res["questions"][pos[i]]
                        gz.write(json.dumps(dict(task=t, seed=s, job=res["id"], demo_ids=res["demo_pool_ids"], qid=i, gold=q["gold"],
                                                 options=q["options"],
                                                 s={st: [round(-x, 5) for x in cp["loss"][pos[i]]]
                                                    for st, cp in res["checkpoints"].items()})) + "\n")
        data[t] = dict(M=M, seeds=good)
        cache.clear()
    gz.close()

    rng = np.random.default_rng(0)
    for t, d in data.items():
        _, Sn, Q = d["M"].shape
        ws, wq = A.boot_weights(Sn, rng), A.boot_weights(Q, rng)
        d["draws"] = (np.einsum("csq,bq->cbs", d["M"], wq) / Q * 100 * ws[None]).sum(-1) / Sn
        d["seed_acc"] = d["M"].mean(2) * 100            # [cond][seed]
        d["point"] = d["seed_acc"].mean(1)
    scopes = {"all": list(data), "clf": [t for t in data if fam[t] == "clf"], "mc": [t for t in data if fam[t] == "mc"],
              "no_pilot": [t for t in data if t not in S.PILOT_TASKS]}
    cond_rows, con_rows, stab_rows, task_rows = [], [], [], []
    for scope, ts in scopes.items():
        if not ts:
            continue
        point = np.mean([data[t]["point"] for t in ts], 0)
        draws = np.mean([data[t]["draws"] for t in ts], 0)
        n_seed = min(len(data[t]["seeds"]) for t in ts)
        per_seed = np.mean([data[t]["seed_acc"][:, :n_seed] for t in ts], 0)      # [cond][seed]: task-mean accuracy of each seed
        worst_n = math.ceil(n_seed / 4)
        for c in conds:
            lo, hi = A.ci(draws[k[c]])
            cond_rows.append(dict(scope=scope, condition=c, tasks=len(ts), accuracy=point[k[c]], ci_lo=lo, ci_hi=hi))
            stab_rows.append(dict(scope=scope, condition=c, seed_sd_of_task_mean=float(np.std(per_seed[k[c]], ddof=1)),
                                  mean_within_task_seed_sd=float(np.mean([np.std(data[t]["seed_acc"][k[c]], ddof=1) for t in ts])),
                                  worst_quarter_seeds_of_task_mean=float(np.sort(per_seed[k[c]])[:worst_n].mean()),
                                  mean_within_task_worst_quarter=float(np.mean([np.sort(data[t]["seed_acc"][k[c]])[:worst_n].mean() for t in ts])),
                                  min_seed_of_task_mean=float(per_seed[k[c]].min())))
        for a, b, name in contrasts:
            d = draws[k[a]] - draws[k[b]]
            pt = [data[t]["point"][k[a]] - data[t]["point"][k[b]] for t in ts]
            loo = [float(np.mean(pt[:i] + pt[i + 1:])) for i in range(len(pt))] if len(pt) > 1 else [float("nan")]
            con_rows.append(dict(scope=scope, contrast=name, a=a, b=b, acc_a=point[k[a]], acc_b=point[k[b]], diff=point[k[a]] - point[k[b]],
                                 ci_lo=A.ci(d)[0], ci_hi=A.ci(d)[1],
                                 fixed=sum(int(((data[t]["M"][k[a]] == 1) & (data[t]["M"][k[b]] == 0)).sum()) for t in ts),
                                 broken=sum(int(((data[t]["M"][k[a]] == 0) & (data[t]["M"][k[b]] == 1)).sum()) for t in ts),
                                 tasks_better=sum(x > 1e-9 for x in pt), tasks_worse=sum(x < -1e-9 for x in pt),
                                 leave_one_task_out_min=min(loo), leave_one_task_out_max=max(loo),
                                 seeds_better=int(sum(per_seed[k[a]] > per_seed[k[b]] + 1e-9)),
                                 seeds_worse=int(sum(per_seed[k[a]] < per_seed[k[b]] - 1e-9))))
        for arm, name in INTER:
            if f"{arm}50" in k:
                d = (draws[k[f"{arm}50"]] - draws[k["D50"]]) - (draws[k[f"{arm}0"]] - draws[k["D0"]])
                p = (point[k[f"{arm}50"]] - point[k["D50"]]) - (point[k[f"{arm}0"]] - point[k["D0"]])
                con_rows.append(dict(scope=scope, contrast=name, a="", b="", diff=p, ci_lo=A.ci(d)[0], ci_hi=A.ci(d)[1]))
    for t, d in data.items():
        row = dict(task=t, family=fam[t], **{c: d["point"][k[c]] for c in conds})
        for a, b, name in contrasts[:7]:
            dd = d["draws"][k[a]] - d["draws"][k[b]]
            row[f"{a}-{b}"], row[f"{a}-{b}_lo"], row[f"{a}-{b}_hi"] = d["point"][k[a]] - d["point"][k[b]], *A.ci(dd)
        task_rows.append(row)

    # selection summary and cost (development outputs; seconds are GPU time of the trajectories each arm needs)
    dec = json.load(open(out / "pilot_decision.json"))
    step = dec["screen_step"]
    units, done = X.load_units(out, False)
    sel_rows, time_rows = [], []
    for (t, s), res in done.items():
        names = sorted(n for n in res if n != "D")
        screen = sum(X.seconds(res[n], step, "Q") for n in ["D"] + names)
        for a in arms[2:]:
            r = by[(t, s, a)]
            short = r["shortlist"]
            endpoint = sum(X.seconds(res[n], S.T_STAR, "V") for n in ["D"] + short)
            dep = json.load(open(r["out"])) if os.path.exists(r["out"]) else None
            time_rows.append(dict(task=t, family=fam[t], seed=s, arm=a, legal_plans=len(names), shortlisted=len(short),
                                  screening_s=screen if a in ("M", "G") else 0.0, endpoint_s=endpoint,
                                  selection_total_s=endpoint + (screen if a in ("M", "G") else 0.0),
                                  trajectories_to_50=len(short) + 1, prefills_for_screening=len(names) + 1 if a in ("M", "G") else 0,
                                  labels_demonstrations=S.SHOTS, labels_Q=r["labels_used"]["Q"], labels_V=r["labels_used"]["V"],
                                  deploy_prefill_s=dep["timing"]["prefill_s"] if dep else None,
                                  deploy_adapt_to_50_s=dep["checkpoints"]["50"]["cumulative_adapt_s"] if dep else None,
                                  deploy_peak_mem_mb=dep["timing"]["peak_mem_mb"] if dep else None,
                                  peak_mem_mb_selection=max(res[n]["timing"]["peak_mem_mb"] for n in ["D"] + short)))
            sel_rows.append(dict(task=t, family=fam[t], seed=s, arm=a, pick=r["pick"], picked_D=r["picked_D"],
                                 V_acc50_pick=r["V_acc50_pick"], V_acc50_D=r["V_acc50_D"]))
        for a in ("A", "D"):
            r = by[(t, s, a)]
            dep = json.load(open(r["out"])) if os.path.exists(r["out"]) else None
            time_rows.append(dict(task=t, family=fam[t], seed=s, arm=a, legal_plans=len(names), shortlisted=0, screening_s=0.0,
                                  endpoint_s=0.0, selection_total_s=0.0, trajectories_to_50=0, prefills_for_screening=0,
                                  labels_demonstrations=S.SHOTS, labels_Q=0, labels_V=0,
                                  deploy_prefill_s=dep["timing"]["prefill_s"] if dep else None,
                                  deploy_adapt_to_50_s=dep["checkpoints"]["50"]["cumulative_adapt_s"] if dep else None,
                                  deploy_adapt_to_200_s=dep["checkpoints"]["200"]["cumulative_adapt_s"] if dep and a == "A" else None,
                                  deploy_peak_mem_mb=dep["timing"]["peak_mem_mb"] if dep else None))
    A.wcsv(out / "coverage.csv", cov)
    A.wcsv(out / "conditions.csv", cond_rows)
    A.wcsv(out / "contrasts.csv", con_rows)
    A.wcsv(out / "per_task.csv", task_rows)
    A.wcsv(out / "stability.csv", stab_rows)
    A.wcsv(out / "timing.csv", time_rows)
    A.wcsv(out / "selection_summary.csv", sel_rows)

    # swapped-only subsets: units where the arm's pick is not D
    sub = {}
    for a in arms[2:]:
        num, den, n = 0.0, 0.0, 0
        per_task = []
        for t, d in data.items():
            idx = [i for i, s in enumerate(d["seeds"]) if not by[(t, s, a)]["picked_D"]]
            if idx:
                per_task.append(float((d["seed_acc"][k[f"{a}50"], idx] - d["seed_acc"][k["D50"], idx]).mean()))
                n += len(idx)
        sub[a] = (n, float(np.mean(per_task)) if per_task else float("nan"), len(per_task))

    f = lambda r: f"{r['diff']:+.2f} [{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}]"
    get = lambda rows, **kw: next((r for r in rows if all(r[a] == b for a, b in kw.items())), None)
    L = ["# Stage 1 conditional swaps — result tables (generated by swap_analyze.py)", "",
         f"Task × seed units complete in every arm: {sum(c['seeds_complete'] for c in cov)} / {sum(c['seeds_expected'] for c in cov)}. "
         f"Test questions evaluated: {sum(c['questions_evaluated'] for c in cov)} of {sum(c['questions_in_file'] for c in cov)} in the files "
         f"(the rest do not fit behind at least one locked group). Screening step: {step}.", "",
         "## Accuracy (points; 21 tasks equal weight; 95% paired bootstrap)", "",
         "| condition | total | classification (12) | multiple choice (9) | without the 4 pilot tasks |", "|---|---|---|---|---|"]
    for c in conds:
        r = {s: get(cond_rows, scope=s, condition=c) for s in scopes}
        L.append(f"| {c} | {r['all']['accuracy']:.2f} [{r['all']['ci_lo']:.2f}, {r['all']['ci_hi']:.2f}] | {r['clf']['accuracy']:.2f} | "
                 f"{r['mc']['accuracy']:.2f} | {r['no_pilot']['accuracy']:.2f} |")
    L += ["", "## Contrasts (points [95% CI])", "",
          "| contrast | total | classification | multiple choice | without pilot tasks | fixed / broken | tasks + / − | seeds + / − | leave-one-task-out |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name in [c[2] for c in contrasts] + [n for a, n in INTER if f"{a}50" in k]:
        r = {s: get(con_rows, scope=s, contrast=name) for s in scopes}
        a = r["all"]
        L.append(f"| {name} | {f(a)} | {f(r['clf'])} | {f(r['mc'])} | {f(r['no_pilot'])} | {a.get('fixed', '')} / {a.get('broken', '')} | "
                 f"{a.get('tasks_better', '')} / {a.get('tasks_worse', '')} | {a.get('seeds_better', '')} / {a.get('seeds_worse', '')} | "
                 + (f"{a['leave_one_task_out_min']:+.2f} to {a['leave_one_task_out_max']:+.2f} |" if "leave_one_task_out_min" in a else " |"))
    L += ["", "## Stability across demonstration seeds (all 21 tasks)", "",
          "| condition | SD over seeds of the 21-task mean | mean within-task seed SD | worst quarter of seeds (21-task mean) | mean within-task worst quarter | worst seed |",
          "|---|---|---|---|---|---|"]
    for r in stab_rows:
        if r["scope"] == "all":
            L.append(f"| {r['condition']} | {r['seed_sd_of_task_mean']:.2f} | {r['mean_within_task_seed_sd']:.2f} | "
                     f"{r['worst_quarter_seeds_of_task_mean']:.2f} | {r['mean_within_task_worst_quarter']:.2f} | {r['min_seed_of_task_mean']:.2f} |")
    L += ["", "## Selection", "",
          "| arm | units where the pick is D (fallback to the original group) | V accuracy of the pick − D (optimistic) | units with a swap | test: pick − D50 on those units (task mean) |",
          "|---|---|---|---|---|"]
    for a in arms[2:]:
        rs = [r for r in sel_rows if r["arm"] == a]
        L.append(f"| {a} | {100 * np.mean([r['picked_D'] for r in rs]):.1f}% | {100 * np.mean([r['V_acc50_pick'] - r['V_acc50_D'] for r in rs]):+.2f} | "
                 f"{sub[a][0]} | {sub[a][1]:+.2f} ({sub[a][2]} tasks) |")
    L += ["", "## Cost per task × seed (medians; seconds of GPU time)", "",
          "| arm | labels: demonstrations + Q + V | screening (all plans + D, Q scored) | endpoint (shortlist + D to step 50, V scored) | selection total | deployed cache: prefill + adaptation to 50 | peak MiB |",
          "|---|---|---|---|---|---|---|"]
    for a in arms:
        rs = [r for r in time_rows if r["arm"] == a]
        med = lambda key: np.median([r[key] for r in rs if r.get(key) is not None]) if any(r.get(key) is not None for r in rs) else float("nan")
        dep = f"{med('deploy_adapt_to_50_s'):.2f}" + (f" (to 200: {med('deploy_adapt_to_200_s'):.2f})" if a == "A" else "")
        L.append(f"| {a} | {S.SHOTS} + {int(med('labels_Q'))} + {int(med('labels_V'))} | {med('screening_s'):.2f} | {med('endpoint_s'):.2f} | "
                 f"{med('selection_total_s'):.2f} | {dep} | {med('deploy_peak_mem_mb'):.0f} |")
    L += ["", "## Per task (seed mean accuracy; main contrasts with 95% CI)", "",
          "| task | A200 | D50 | R50 | M50 | G50 | G − R | G − D50 | G − A200 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in task_rows:
        g = lambda a, b: f"{r[f'{a}-{b}']:+.2f} [{r[f'{a}-{b}_lo']:+.2f}, {r[f'{a}-{b}_hi']:+.2f}]"
        L.append(f"| {r['task']} | {r['A200']:.2f} | {r['D50']:.2f} | {r['R50']:.2f} | {r['M50']:.2f} | {r['G50']:.2f} | "
                 f"{g('G50', 'R50')} | {g('G50', 'D50')} | {g('G50', 'A200')} |")
    L += ["", "## Coverage", "", "| task | questions in file | evaluated | coverage |", "|---|---|---|---|"]
    L += [f"| {c['task']} | {c['questions_in_file']} | {c['questions_evaluated']} | {100 * c['coverage']:.1f}% |" for c in cov]
    open(out / "REPORT_results.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    main(ap.parse_args().out.resolve())
