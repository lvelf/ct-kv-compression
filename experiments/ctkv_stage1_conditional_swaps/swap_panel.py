"""Stage 1 conditional swaps: development-only diagnostics on the whole panel (210 units, every legal plan at 0/10/50).

The same quantities as the pilot gate, on all 21 tasks: does a Q ranking at step 0 or 10 pick plans whose V accuracy at
step 50 is above the unit's average plan? Uses Q and V only; never opens a test output.
Usage (from context-tuning/): .venv/bin/python ../experiments/ctkv_stage1_conditional_swaps/swap_panel.py --out ../results/ctkv_stage1_conditional_swaps
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import swap_plan as S
import swap_select as X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    units, done = X.load_units(out, False)
    assert len(done) == len(units) == 210, (len(done), len(units))
    per = defaultdict(lambda: defaultdict(list))
    for (task, seed), res in done.items():
        u = X.analyse_unit(task, seed, res)
        names = u["names"]
        accV, accD = u["accV"], u["accV"]["D"]
        allm = float(np.mean([accV[n] for n in names]))
        p = per[task]
        p["D"].append(accD); p["all"].append(allm); p["best"].append(max(accV[n] for n in names))
        p["all_minus_D"].append(allm - accD)
        p["share_better"].append(np.mean([accV[n] > accD for n in names]))
        p["share_worse"].append(np.mean([accV[n] < accD for n in names]))
        dV = [accV[n] - accD for n in names]
        for t in (0, S.EARLY):
            sc = [float(u["v"][t][n].mean()) for n in names]
            r = X.rho(sc, dV)
            if r is not None:
                p[f"rho{t}"].append(r)
            r = X.rho(sc, [float(u["v"][S.T_STAR][n].mean()) for n in names])
            if r is not None:
                p[f"rhoQ{t}"].append(r)
            for arm in ("G", "M"):
                short = u["shortlist"][f"{arm}{t}"]
                p[f"{arm}{t}"].append(0.0 if len(names) <= X.N_SHORT else float(np.mean([accV[n] for n in short])) - allm)
                p[f"{arm}{t}_final"].append(accV[u["final"][f"{arm}{t}"]] - accD)
        p["R"].append(0.0 if len(names) <= X.N_SHORT else float(np.mean([accV[n] for n in u["shortlist"]["R"]])) - allm)
        p["R_final"].append(accV[u["final"]["R"]] - accD)
    tasks = sorted(per)
    rng = np.random.default_rng(0)

    def stat(k, ts):
        vals = {t: np.asarray(per[t][k], float) for t in ts if len(per[t][k])}
        m = float(np.mean([v.mean() for v in vals.values()]))
        d = [np.mean([rng.choice(v, len(v)).mean() for v in vals.values()]) for _ in range(5000)]
        return m, float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

    scopes = {"all 21": tasks, "without the 4 pilot tasks": [t for t in tasks if t not in S.PILOT_TASKS]}
    keys = ["R", "M0", "G0", f"M{S.EARLY}", f"G{S.EARLY}"]
    L = ["# Whole-panel development diagnostics (Q and V only; no test data)", "",
         "210 units, every legal plan adapted to step 50. V has 12 questions (one question = 8.3 points). "
         "Intervals: 5,000 bootstrap draws over seeds within task.", ""]
    summary = {}
    for name, ts in scopes.items():
        L += [f"## {name}", "",
              "| quantity (points unless noted) | value [95% CI] |", "|---|---|"]
        rows = [("V accuracy of D at step 50", "D", 100), ("mean V accuracy of all legal plans − D", "all_minus_D", 100),
                ("share of plans with V accuracy above D (%)", "share_better", 100),
                ("share of plans with V accuracy below D (%)", "share_worse", 100)]
        rows += [(f"shortlist of {k} − all plans (V, step 50)", k, 100) for k in keys]
        rows += [(f"final pick of {k} − D (V, optimistic: V chose it)", f"{k}_final", 100) for k in keys]
        rows += [("Spearman, Q ranking at step 0 vs V change at 50", "rho0", 1),
                 (f"Spearman, Q ranking at step {S.EARLY} vs V change at 50", f"rho{S.EARLY}", 1),
                 ("Spearman, Q ranking at step 0 vs Q ranking at 50", "rhoQ0", 1),
                 (f"Spearman, Q ranking at step {S.EARLY} vs Q ranking at 50", f"rhoQ{S.EARLY}", 1)]
        for label, k, f in rows:
            m, lo, hi = stat(k, ts)
            summary[f"{name}/{k}"] = [m * f, lo * f, hi * f]
            L.append(f"| {label} | {m * f:+.2f} [{lo * f:+.2f}, {hi * f:+.2f}] |" if f == 100 else f"| {label} | {m:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        L.append("")
    L += ["## Per task (seed mean)", "",
          f"| task | D V acc | all plans − D | R top-4 − all | G0 top-4 − all | G{S.EARLY} top-4 − all | ρ(Q0, V50) | ρ(Q{S.EARLY}, V50) |",
          "|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        m = lambda k: float(np.mean(per[t][k])) if len(per[t][k]) else float("nan")
        L.append(f"| {t} | {100 * m('D'):.1f} | {100 * m('all_minus_D'):+.2f} | {100 * m('R'):+.2f} | {100 * m('G0'):+.2f} | "
                 f"{100 * m(f'G{S.EARLY}'):+.2f} | {m('rho0'):+.2f} | {m(f'rho{S.EARLY}'):+.2f} |")
    (out / "PANEL_dev_results.md").write_text("\n".join(L) + "\n")
    json.dump(summary, open(out / "panel_dev.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
