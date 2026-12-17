"""Offline evaluation of validate-after-tuning selection (VAL_PLAN.md). Usage: python experiments/ctkv_memorization_objective/val_analyze.py [--seeds 0 1 2]"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = REPO / "results" / "ctkv_memorization_objective"   # outputs of this experiment
CFG = json.loads((REPO / "docs" / "experiment_guideline" / "ctkv_bbh27_head_selection.json").read_text())
TASKS, PILOT2 = CFG["data"]["task_ids"], CFG["data"]["pilot_task_ids"]
PANEL = [r["task"] for k in ("hurt", "helped") for r in json.loads((HERE / "tasks.json").read_text())[k]]
N = ["A", "U", "G", "H", "X0", "X1"]
STEPS = ("0", "16")
N_BOOT = 10000


def load(t, s):
    d = {}
    for n in N:
        p = HERE / "runs_val" / t / f"s{s}" / f"{n}.json"
        if not p.exists():
            return None
        c = json.loads(p.read_text())["checkpoints"]
        d[n] = {st: dict(val=c[st]["val"]["scores"]["accuracy"], nll=float(np.mean(c[st]["val_nll"])),
                         test=np.array([float(r["exact_match"]) for r in c[st]["test"]["rows"]])) for st in STEPS}
    return d


def best(d, names, steps, key):
    c = [(n, st) for n in names for st in steps]
    if key == "acc":
        return max(c, key=lambda x: (d[x[0]][x[1]]["val"], -d[x[0]][x[1]]["nll"]))
    return min(c, key=lambda x: d[x[0]][x[1]]["nll"])


RULES = {
    "ICL (A, step 0)": lambda d: d["A"]["0"]["test"],
    "original CT-KV (A, step 16)": lambda d: d["A"]["16"]["test"],
    "head-selected prompt (H, step 16)": lambda d: d["H"]["16"]["test"],
    "random set (mean of 6, step 16)": lambda d: np.mean([d[n]["16"]["test"] for n in N], axis=0),
    "VALIDATE: best of 6 sets x {0,16} by validation accuracy (primary)": lambda d: (lambda b: d[b[0]][b[1]]["test"])(best(d, N, STEPS, "acc")),
    "secondary: lowest validation NLL": lambda d: (lambda b: d[b[0]][b[1]]["test"])(best(d, N, STEPS, "nll")),
    "secondary: best set at step 16 only": lambda d: (lambda b: d[b[0]][b[1]]["test"])(best(d, N, ("16",), "acc")),
    "secondary: A with train-or-not switch": lambda d: (lambda b: d[b[0]][b[1]]["test"])(best(d, ["A"], STEPS, "acc")),
    "secondary: H with train-or-not switch": lambda d: (lambda b: d[b[0]][b[1]]["test"])(best(d, ["H"], STEPS, "acc")),
    "secondary: best of A, U, G, H x {0,16}": lambda d: (lambda b: d[b[0]][b[1]]["test"])(best(d, ["A", "U", "G", "H"], STEPS, "acc")),
    "test oracle (upper bound)": lambda d: max((d[n][st]["test"] for n in N for st in STEPS), key=lambda v: v.mean()),
}
PRIMARY = "VALIDATE: best of 6 sets x {0,16} by validation accuracy (primary)"
BASES = ["original CT-KV (A, step 16)", "head-selected prompt (H, step 16)", "random set (mean of 6, step 16)", "ICL (A, step 0)"]


def draws(d, t_index):
    rng = np.random.default_rng([4705, t_index])
    ns, nq = d.shape
    ws = rng.multinomial(ns, np.ones(ns) / ns, size=N_BOOT)
    wq = rng.multinomial(nq, np.ones(nq) / nq, size=N_BOOT)
    return np.einsum("bi,ij,bj->b", ws, d, wq, optimize=True) * 100 / (ns * nq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    seeds = ap.parse_args().seeds
    D = {t: {s: load(t, s) for s in seeds} for t in TASKS}
    ok = [t for t in TASKS if all(D[t][s] for s in seeds)]
    M = {r: {t: np.stack([f(D[t][s]) for s in seeds]) for t in ok} for r, f in RULES.items()}
    sets = {"all 27": TASKS, "17 not in the pilot panel": [t for t in TASKS if t not in PANEL],
            "25 excluding Boolean and Date": [t for t in TASKS if t not in PILOT2]}
    L = [f"# Validate-after-tuning selection: generated results (seeds {seeds})", "",
         f"Configurations complete for these seeds: {len(ok)} / 27. Test accuracy in %, differences in points; seeds averaged within "
         f"task, tasks weighted equally; intervals from {N_BOOT:,} paired bootstrap draws over seeds and question IDs within task "
         "(with one seed, over question IDs only).", ""]
    for name, tasks in sets.items():
        ts = [t for t in tasks if t in ok]
        if not ts:
            continue
        L += [f"## {name} ({len(ts)} of {len(tasks)} configurations)", "", "| policy | test accuracy |", "|---|---|"]
        for r in RULES:
            L.append(f"| {r} | {np.mean([100 * M[r][t].mean() for t in ts]):.2f} |")
        L += ["", "| contrast | difference [95% CI] | tasks won / tied / lost |", "|---|---|---|"]
        for a, bs in [(PRIMARY, BASES), ("head-selected prompt (H, step 16)", BASES[:1]), ("secondary: lowest validation NLL", BASES[:2]),
                      ("secondary: best set at step 16 only", BASES[:2]), ("secondary: A with train-or-not switch", BASES[:1])]:
            for b in bs:
                per = [100 * (M[a][t] - M[b][t]).mean() for t in ts]
                dr = np.mean([draws(M[a][t] - M[b][t], TASKS.index(t)) for t in ts], axis=0)
                lo, hi = np.quantile(dr, [.025, .975])
                L.append(f"| {a.split(':')[0]} − {b.split(' (')[0]} | {np.mean(per):+.2f} [{lo:+.2f}, {hi:+.2f}] | "
                         f"{sum(p > 1e-9 for p in per)} / {sum(abs(p) <= 1e-9 for p in per)} / {sum(p < -1e-9 for p in per)} |")
        L.append("")
    picks = Counter(f"{b[0]} at step {b[1]}" for t in ok for s in seeds for b in [best(D[t][s], N, STEPS, "acc")])
    n_units = len(ok) * len(seeds)
    untuned = sum(v for k, v in picks.items() if k.endswith("step 0"))
    agree, rho = [], []
    for t in ok:
        for s in seeds:
            d = D[t][s]
            for n in N:
                dv, dt = d[n]["16"]["val"] - d[n]["0"]["val"], d[n]["16"]["test"].mean() - d[n]["0"]["test"].mean()
                if dt != 0:
                    agree.append(np.sign(dv) == np.sign(dt))
            v, te = [d[n]["16"]["val"] for n in N], [d[n]["16"]["test"].mean() for n in N]
            if len(set(v)) > 1 and len(set(te)) > 1:
                rv, rt = np.argsort(np.argsort(v)), np.argsort(np.argsort(te))
                rho.append(np.corrcoef(rv, rt)[0, 1])
    L += ["## Selection behaviour", "", f"Picks over {n_units} task/seed units: " + ", ".join(f"{k} {v}" for k, v in picks.most_common()) +
          f". Untuned cache chosen in {untuned} units ({100 * untuned / n_units:.0f}%).",
          f"Validation and test agree on the direction of the tuning effect in {100 * np.mean(agree):.0f}% of {len(agree)} prompts. "
          f"Rank correlation between validation and test accuracy across the 6 tuned sets of a unit: mean {np.mean(rho):.2f}.", "",
          "## Per configuration (seed mean, test accuracy)", "",
          "| configuration | ICL | original CT-KV | H | random set | VALIDATE | oracle | VALIDATE − original |", "|---|---|---|---|---|---|---|---|"]
    cols = ["ICL (A, step 0)", "original CT-KV (A, step 16)", "head-selected prompt (H, step 16)", "random set (mean of 6, step 16)", PRIMARY, "test oracle (upper bound)"]
    for t in ok:
        v = [100 * M[c][t].mean() for c in cols]
        L.append(f"| {t}{' †' if t in PANEL else ''} | " + " | ".join(f"{x:.1f}" for x in v) + f" | {v[4] - v[1]:+.1f} |")
    L += ["", "† in the 10-configuration pilot panel."]
    out = HERE / f"VAL_results_seeds{''.join(map(str, seeds))}.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
