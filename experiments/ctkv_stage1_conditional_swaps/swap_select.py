"""Stage 1 conditional swaps: pilot gate, shortlist rules R / M / G, final group selection and lock (NLP-LR).

Reads only development outputs (OUT/raw_dev: roles Q and V). Never opens a test output.

  --pilot   pilot units (swap_plan.PILOT_TASKS x PILOT_SEEDS): gate values for screening steps 0 and 10, rank
            correlations, endpoint noise from repeated adaptations, cross-background diagnostic, equal-GPU-time budget.
            Writes OUT/pilot.json, OUT/PILOT_results.md, OUT/pilot_decision.json.
  --lock    all units with complete development outputs: writes OUT/scores_dev.jsonl (one row per unit x plan),
            OUT/locked_selections.jsonl (one row per unit x arm), OUT/test_ids.json (per task: questions that fit behind
            every locked group, from token lengths only) and OUT/jobs_test.jsonl. Refuses to overwrite a different lock.

Definitions (PLAN.md): s = -loss of the original evaluator; margin m = s(gold) - max other; v = clip(m_plan - m_D, -1, 1)
on Q at the screening step. R: first 4 plans by sha256("R/..."). M: top 4 by mean v. G: greedy with complementarity.
Final: shortlist + D at step 50, highest V accuracy, ties to D, then sha256("tie/...").
Usage (from context-tuning/): python ../experiments/ctkv_stage1_conditional_swaps/swap_select.py --out ../results/ctkv_stage1_conditional_swaps --pilot|--lock
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import use  # noqa: E402

use("ctkv_accuracy_study")

import argparse
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

import study_nlplr_jobs as J
import swap_plan as S
from study_nlplr import load_tests

N_SHORT = 4
STEPS = (0, S.EARLY, S.T_STAR)


def table(res):
    """{step: {qid: (margin, correct)}} and {qid: role}; questions with a single option carry no margin."""
    out, role = {}, {q["qid"]: q["role"] for q in res["questions"]}
    for step, cp in res["checkpoints"].items():
        d = {}
        given = cp.get("correct")           # BBH: correctness from the original decoded answer, not from the proxy
        for n, (q, loss) in enumerate(zip(res["questions"], cp["loss"])):
            g = q["options"].index(q["gold"])
            s = -np.asarray(loss)
            other = np.delete(s, g)
            d[q["qid"]] = (float(s[g] - other.max()) if len(other) else float("nan"),
                           int(given[n]) if given is not None else int(int(np.argmin(loss)) == g))
        out[int(step)] = d
    return out, role


def tie(task, seed, name):
    return S.h("tie", task, seed, name)


def shortlist_M(names, v, key):
    return sorted(names, key=lambda c: (-v[c].mean(), key(c)))[:N_SHORT]


def shortlist_G(names, v, key):
    chosen = [min(names, key=lambda c: (-v[c].mean(), key(c)))] if names else []
    while len(chosen) < min(N_SHORT, len(names)):
        b = np.max([np.maximum(0, v[c]) for c in chosen], axis=0)
        rest = [c for c in names if c not in chosen]
        chosen.append(min(rest, key=lambda c: (-(np.maximum(0, v[c] - b) + np.minimum(0, v[c])).mean(), key(c))))
    return chosen


def load_units(out, only_pilot):
    jobs = [json.loads(l) for l in open(out / "jobs_screen.jsonl")]
    units = defaultdict(dict)
    for j in jobs:
        m = j["meta"]
        if only_pilot and not (m["task"] in S.PILOT_TASKS and m["seed"] in S.PILOT_SEEDS):
            continue
        units[(m["task"], m["seed"])][m["name"]] = j
    done = {}
    for key, u in sorted(units.items()):
        if all(os.path.exists(j["out"]) for j in u.values()):
            done[key] = {n: json.load(open(j["out"])) for n, j in u.items()}
    return units, done


def analyse_unit(task, seed, res, early=S.EARLY, tstar=S.T_STAR):
    """Per-unit scores: v on Q per step, V accuracy at 50, shortlists and final picks for every screening step."""
    steps = (0, early, tstar)
    D, role = table(res["D"])
    qs = sorted(q for q, r in role.items() if r == "Q" and not np.isnan(D[0][q][0]))
    vs = sorted(q for q, r in role.items() if r == "V")
    names = sorted(n for n in res if n != "D")
    T = {n: table(res[n])[0] for n in names}
    for n in names:
        assert set(qs) | set(vs) <= set(T[n][0]), (task, seed, n, "development question missing behind the swapped group")
    v = {t: {n: np.clip(np.array([T[n][t][q][0] - D[t][q][0] for q in qs]), -1, 1) for n in names} for t in steps}
    accV = {n: float(np.mean([T[n][tstar][q][1] for q in vs])) for n in names}
    accV["D"] = float(np.mean([D[tstar][q][1] for q in vs]))
    accQ = {n: float(np.mean([T[n][tstar][q][1] for q in qs])) for n in names}
    accQ["D"] = float(np.mean([D[tstar][q][1] for q in qs]))
    key = lambda c: tie(task, seed, c)
    r_order = sorted(names, key=lambda c: S.h("R", task, seed, c))

    def final(short):
        return min(["D"] + list(short), key=lambda c: (-accV[c], c != "D", key(c)))

    arms = {"R": r_order[:N_SHORT]}
    for t in (0, early):
        arms[f"M{t}"] = shortlist_M(names, v[t], key)
        arms[f"G{t}"] = shortlist_G(names, v[t], key)
    return dict(task=task, seed=seed, names=names, n_Q=len(qs), n_V=len(vs), v=v, accV=accV, accQ=accQ, r_order=r_order,
                shortlist=arms, final={a: final(s) for a, s in arms.items()}, final_fn=final,
                fixed_broken={n: (sum(T[n][tstar][q][1] > D[tstar][q][1] for q in qs + vs),
                                  sum(T[n][tstar][q][1] < D[tstar][q][1] for q in qs + vs)) for n in names},
                mean_v_all={n: float(np.mean(np.clip([T[n][tstar][q][0] - D[tstar][q][0] for q in qs + vs
                                                      if not np.isnan(D[0][q][0])], -1, 1))) for n in names})


def seconds(res, step, role):
    cp = res["checkpoints"][str(step)]
    return cp["cumulative_adapt_s"] + cp["eval_s"].get(role, 0.0)


def rho(a, b):
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def pilot(out):
    units, done = load_units(out, True)
    assert len(done) == len(units) == len(S.PILOT_TASKS) * len(S.PILOT_SEEDS), (len(done), len(units))
    rows, per_task = [], defaultdict(lambda: defaultdict(list))
    for (task, seed), res in done.items():
        u = analyse_unit(task, seed, res)
        names = u["names"]
        all_mean = float(np.mean([u["accV"][n] for n in names]))
        row = dict(task=task, seed=seed, n_plans=len(names), V_acc50_D=u["accV"]["D"], V_acc50_all_plans_mean=all_mean,
                   V_acc50_best_plan=max(u["accV"][n] for n in names), final=u["final"])
        dV = [u["accV"][n] - u["accV"]["D"] for n in names]
        for t in (0, S.EARLY):
            sc = [float(u["v"][t][n].mean()) for n in names]
            for arm in ("G", "M"):
                short = u["shortlist"][f"{arm}{t}"]
                gain = 0.0 if len(names) <= N_SHORT else float(np.mean([u["accV"][n] for n in short])) - all_mean
                row[f"{arm}{t}_top4_minus_all"] = gain
                per_task[task][f"{arm}{t}"].append(gain)
                row[f"{arm}{t}_final_minus_D"] = u["accV"][u["final"][f"{arm}{t}"]] - u["accV"]["D"]
                per_task[task][f"{arm}{t}_final"].append(row[f"{arm}{t}_final_minus_D"])
            row[f"spearman_Q{t}_vs_V50"] = rho(sc, dV)
            row[f"spearman_Q{t}_vs_Q50"] = rho(sc, [float(u["v"][S.T_STAR][n].mean()) for n in names])
        row["R_final_minus_D"] = u["accV"][u["final"]["R"]] - u["accV"]["D"]
        per_task[task]["R_final"].append(row["R_final_minus_D"])
        # time (seconds): G = all plans + D to the screening step with Q, then 4 + D to 50 with V; R = 4 + D to 50 with V
        per_plan = float(np.median([seconds(res[n], S.T_STAR, "V") for n in names]))
        r_s = sum(seconds(res[n], S.T_STAR, "V") for n in ["D"] + u["shortlist"]["R"])
        for t in (0, S.EARLY):
            g_s = sum(seconds(res[n], t, "Q") for n in ["D"] + names) + \
                sum(seconds(res[n], S.T_STAR, "V") for n in ["D"] + u["shortlist"][f"G{t}"])
            row[f"G{t}_seconds"], row[f"extra_random_plans@{t}"] = g_s, (g_s - r_s) / per_plan
        row["R_seconds"], row["seconds_per_plan"] = r_s, per_plan
        rows.append(row)
    gate = {k: float(np.mean([np.mean(per_task[t][k]) for t in S.PILOT_TASKS]))
            for k in ("G0", f"G{S.EARLY}", "M0", f"M{S.EARLY}", "G0_final", f"G{S.EARLY}_final", "M0_final",
                      f"M{S.EARLY}_final", "R_final")}
    step = 0 if gate["G0"] > 0 else S.EARLY if gate[f"G{S.EARLY}"] > 0 else None
    # bootstrap interval of the gate values over seeds within task (descriptive)
    rng = np.random.default_rng(0)
    ci = {}
    for k in ("G0", f"G{S.EARLY}"):
        draws = [np.mean([np.mean(rng.choice(per_task[t][k], len(per_task[t][k]))) for t in S.PILOT_TASKS]) for _ in range(5000)]
        ci[k] = [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]
    # endpoint noise: D and its two repeats
    noise = []
    for j in map(json.loads, open(out / "jobs_pilot_extra.jsonl")):
        if j["meta"].get("repeat") and os.path.exists(j["out"]):
            r, d = json.load(open(j["out"])), done[(j["meta"]["task"], j["meta"]["seed"])]["D"]
            a, b = table(r)[0][S.T_STAR], table(d)[0][S.T_STAR]
            noise.append(dict(task=j["meta"]["task"], seed=j["meta"]["seed"], repeat=j["meta"]["repeat"],
                              flips=sum(a[q][1] != b[q][1] for q in a), n=len(a),
                              mean_abs_margin_diff=float(np.nanmean([abs(a[q][0] - b[q][0]) for q in a])),
                              V_acc_diff=float(np.mean([a[q][1] - b[q][1] for q in a if q.startswith("V")]))))
    # cross-background: the same incoming example in two D groups
    cross = defaultdict(dict)
    for c in map(json.loads, open(out / "cross_background.jsonl")):
        if not os.path.exists(c["out"]):
            continue
        r, d = table(json.load(open(c["out"])))[0][S.T_STAR], table(json.load(open(c["D_job"])))[0][S.T_STAR]
        net = sum(r[q][1] - d[q][1] for q in d)
        dm = float(np.nanmean(np.clip([r[q][0] - d[q][0] for q in d], -1, 1)))
        cross[(c["task"], tuple(c["pair"]), c["new_id"])][c["seed"]] = (net, dm, c["same_position"])
    pairs = [(k, list(v.values())) for k, v in cross.items() if len(v) == 2]
    x_net, y_net = [p[1][0][0] for p in pairs], [p[1][1][0] for p in pairs]
    x_m, y_m = [p[1][0][1] for p in pairs], [p[1][1][1] for p in pairs]
    same = lambda x, y: float(np.mean([np.sign(a) == np.sign(b) for a, b in zip(x, y)])) if x else None
    groups = defaultdict(list)
    for n, (k, _) in enumerate(pairs):
        groups[k[:2]].append(n)
    perm_net, perm_m = [], []
    for _ in range(2000):
        idx = np.arange(len(pairs))
        for g in groups.values():
            idx[g] = rng.permutation(g)
        perm_net.append(same(x_net, [y_net[i] for i in idx]))
        perm_m.append(same(x_m, [y_m[i] for i in idx]))
    cross_out = dict(pairs=len(pairs), same_position=int(sum(p[1][0][2] for p in pairs)),
                     net_fix_same_sign=same(x_net, y_net), net_fix_same_sign_permuted=float(np.mean(perm_net)) if pairs else None,
                     net_fix_spearman=rho(x_net, y_net), margin_same_sign=same(x_m, y_m),
                     margin_same_sign_permuted=float(np.mean(perm_m)) if pairs else None, margin_spearman=rho(x_m, y_m),
                     both_net_zero=int(sum(a == 0 and b == 0 for a, b in zip(x_net, y_net))))
    extra = {t: float(np.median([r[f"extra_random_plans@{t}"] for r in rows])) for t in (0, S.EARLY)}
    decision = dict(screen_step=step, gate=gate, gate_ci=ci, proceed=step is not None,
                    extra_random_plans=None if step is None else int(np.floor(extra[step])), extra_random_plans_raw=extra,
                    rule="step 0 if its gate value > 0, else step 10 if its gate value > 0, else stop")
    json.dump(dict(units=rows, gate=gate, gate_ci=ci, noise=noise, cross_background=cross_out, decision=decision),
              open(out / "pilot.json", "w"), indent=1)
    json.dump(decision, open(out / "pilot_decision.json", "w"), indent=1)
    mean = lambda k: np.mean([r[k] for r in rows if r[k] is not None]) if any(r[k] is not None for r in rows) else float("nan")
    L = ["# Pilot — generated tables (development questions only; no test data)", "",
         f"Units: {len(rows)} (tasks {', '.join(S.PILOT_TASKS)}; seeds {S.PILOT_SEEDS}). V has 12 questions, so one question is 8.3 points.", "",
         "## Gate: mean V accuracy at step 50 of the 4 shortlisted plans minus the mean over all legal plans (points)", "",
         "| rule | screening step 0 | screening step 10 |", "|---|---|---|",
         f"| G (gate) | {100 * gate['G0']:+.2f} [{100 * ci['G0'][0]:+.2f}, {100 * ci['G0'][1]:+.2f}] | {100 * gate[f'G{S.EARLY}']:+.2f} [{100 * ci[f'G{S.EARLY}'][0]:+.2f}, {100 * ci[f'G{S.EARLY}'][1]:+.2f}] |",
         f"| M | {100 * gate['M0']:+.2f} | {100 * gate[f'M{S.EARLY}']:+.2f} |", "",
         f"Decision: screening step = {step}; proceed = {step is not None}.", "",
         "## Final pick on V (selected group minus D, V accuracy at step 50; optimistic, because V chose it)", "",
         "| R | M0 | G0 | M10 | G10 |", "|---|---|---|---|---|",
         "| " + " | ".join(f"{100 * gate[k]:+.2f}" for k in ("R_final", "M0_final", "G0_final", f"M{S.EARLY}_final", f"G{S.EARLY}_final")) + " |", "",
         "## Per task (seed mean, points)", "",
         "| task | D V acc | all plans mean | best plan | G0 top-4 − all | G10 top-4 − all | ρ(Q0, V50) | ρ(Q10, V50) | ρ(Q0, Q50) | ρ(Q10, Q50) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for t in S.PILOT_TASKS:
        rs = [r for r in rows if r["task"] == t]
        m = lambda k: np.mean([r[k] for r in rs if r[k] is not None]) if any(r[k] is not None for r in rs) else float("nan")
        L.append(f"| {t} | {100 * m('V_acc50_D'):.1f} | {100 * m('V_acc50_all_plans_mean'):.1f} | {100 * m('V_acc50_best_plan'):.1f} | "
                 f"{100 * m('G0_top4_minus_all'):+.2f} | {100 * m(f'G{S.EARLY}_top4_minus_all'):+.2f} | {m('spearman_Q0_vs_V50'):+.2f} | "
                 f"{m(f'spearman_Q{S.EARLY}_vs_V50'):+.2f} | {m('spearman_Q0_vs_Q50'):+.2f} | {m(f'spearman_Q{S.EARLY}_vs_Q50'):+.2f} |")
    und = {k: sum(r[k] is None for r in rows) for k in ("spearman_Q0_vs_V50", f"spearman_Q{S.EARLY}_vs_V50")}
    picks = {a: float(np.mean([r["final"][a] == "D" for r in rows])) for a in rows[0]["final"]}
    L += ["", f"Mean Spearman over units: Q0 vs V50 {mean('spearman_Q0_vs_V50'):+.3f}, Q10 vs V50 {mean(f'spearman_Q{S.EARLY}_vs_V50'):+.3f}; "
              f"undefined (constant column) in {und['spearman_Q0_vs_V50']} and {und[f'spearman_Q{S.EARLY}_vs_V50']} of {len(rows)} units.",
          "Share of units where the final pick is D: " + ", ".join(f"{a} {100 * p:.0f}%" for a, p in picks.items()) + ".", "",
          "## Endpoint noise (same group adapted again; 24 development questions)", ""]
    if noise:
        L.append(f"{len(noise)} repeats: prediction flips mean {np.mean([n['flips'] for n in noise]):.2f} of 24 "
                 f"(max {max(n['flips'] for n in noise)}); mean |margin difference| {np.mean([n['mean_abs_margin_diff'] for n in noise]):.3f}; "
                 f"V accuracy difference SD {100 * np.std([n['V_acc_diff'] for n in noise]):.2f} points.")
    c = cross_out
    L += ["", "## Cross-background (same incoming example in the D groups of two seeds; step 50, Q ∪ V)", "",
          f"{c['pairs']} pairs ({c['same_position']} at the same position). Net fixes: same sign {c['net_fix_same_sign']}, "
          f"permuted identity {c['net_fix_same_sign_permuted']}, Spearman {c['net_fix_spearman']}; both zero in {c['both_net_zero']} pairs. "
          f"Mean clipped margin change: same sign {c['margin_same_sign']}, permuted {c['margin_same_sign_permuted']}, Spearman {c['margin_spearman']}.", "",
          "## Time (seconds per unit, medians)", "",
          f"R (4 plans + D to step 50, V scored): {np.median([r['R_seconds'] for r in rows]):.1f}; "
          f"G screening at step 0: {np.median([r['G0_seconds'] for r in rows]):.1f}; at step 10: {np.median([r[f'G{S.EARLY}_seconds'] for r in rows]):.1f}; "
          f"per plan: {np.median([r['seconds_per_plan'] for r in rows]):.2f}. "
          f"Extra random plans at equal time: step 0 {extra[0]:.2f}, step 10 {extra[S.EARLY]:.2f} (floored)."]
    open(out / "PILOT_results.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def test_ids(task, groups, by_id):
    """Questions that fit behind every group (token lengths only; the original length filter and patience rule)."""
    tests = load_tests(task)
    qlen = {i: max(2 + min(J.tok_len(t["input"]), 256 - J.tok_len(o)) + J.tok_len(o) for o in t["options"]) for i, t in tests}
    keep = None
    for ids in groups:
        p = S.prefix_len([by_id[i] for i in ids])
        fit, patience = set(), 0
        for i, _ in tests:
            if p + qlen[i] > 1024:
                patience += 1
                if patience == 100:
                    break
                continue
            patience = 0
            fit.add(i)
        keep = fit if keep is None else keep & fit
    return sorted(keep), len(tests)


def lock(out):
    dec = json.load(open(out / "pilot_decision.json"))
    assert dec["proceed"], "the pilot gate did not pass"
    t, extra = dec["screen_step"], dec["extra_random_plans"]
    splits, groups, cands, ctx = S.plan(out)
    cand_ids = {(c["task"], c["seed"], c["cand"]): c["ids"] for c in cands}
    grp = {(g["task"], g["seed"], g["arm"]): g["ids"] for g in groups}
    units, done = load_units(out, False)
    assert len(done) == len(units) == 210, (len(done), len(units))
    score_rows, locked, jobs, by_task = [], [], {}, defaultdict(list)
    for (task, seed), res in done.items():
        u = analyse_unit(task, seed, res)
        arms = dict(R=u["shortlist"]["R"], M=u["shortlist"][f"M{t}"], G=u["shortlist"][f"G{t}"])
        if extra:
            arms["Req"] = u["r_order"][:N_SHORT + extra]
        for n in u["names"]:
            score_rows.append(dict(task=task, seed=seed, plan=n, ids=cand_ids[(task, seed, n)], n_Q=u["n_Q"], n_V=u["n_V"],
                                   **{f"mean_clipped_v_Q@{s}": float(u["v"][s][n].mean()) for s in STEPS},
                                   **{f"v_Q@{s}": [round(float(x), 5) for x in u["v"][s][n]] for s in (t,)},
                                   V_acc50=u["accV"][n], Q_acc50=u["accQ"][n], V_acc50_D=u["accV"]["D"], Q_acc50_D=u["accQ"]["D"],
                                   fixed_dev50=u["fixed_broken"][n][0], broken_dev50=u["fixed_broken"][n][1],
                                   shortlisted_by=[a for a, s in arms.items() if n in s]))
        c = ctx[task]
        rows = [("A", "A", grp[(task, seed, "A")], None), ("D", "D", grp[(task, seed, "D")], None)]
        for arm, short in arms.items():
            pick = u["final_fn"](short)
            rows.append((arm, pick, grp[(task, seed, "D")] if pick == "D" else cand_ids[(task, seed, pick)], short))
        for arm, pick, ids, short in rows:
            cps, stop = ([0, S.T_STAR, S.EPOCHS], S.EPOCHS) if arm == "A" else ([0, S.T_STAR], S.T_STAR)
            j = S.job(out, "raw_test", task, seed, "g", ids, c["by_id"], cps, stop, test=True)
            j["meta"] = dict(task=task, seed=seed, ids=ids)
            jobs.setdefault(j["id"], j)
            by_task[task].append(ids)
            locked.append(dict(task=task, family=c["info"]["family"], seed=seed, arm=arm, pick=pick, ids=ids, shortlist=short,
                               picked_D=pick == "D", V_acc50_pick=None if arm == "A" else u["accV"][pick], V_acc50_D=u["accV"]["D"],
                               n_legal_plans=len(u["names"]), screen_step=t, job=j["id"], out=j["out"],
                               labels_used=dict(demonstrations=S.SHOTS, Q=0 if arm in ("A", "D") else u["n_Q"] if arm in ("M", "G") else 0,
                                                V=0 if arm in ("A", "D") else u["n_V"])))
    tids = {}
    for task in J.TASKS:
        keep, n = test_ids(task, by_task[task], ctx[task]["by_id"])
        tids[task] = dict(family=splits[task]["family"], n_test=n, ids=keep)
    S.dump(out / "scores_dev.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in score_rows))
    S.dump(out / "locked_selections.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in locked))
    S.dump(out / "test_ids.json", json.dumps(tids, sort_keys=True))
    order = sorted(jobs.values(), key=lambda j: (j["task"], j["meta"]["seed"], j["id"]))
    S.dump(out / "jobs_test.jsonl", "".join(json.dumps(j, sort_keys=True) + "\n" for j in order))
    share = {a: float(np.mean([r["picked_D"] for r in locked if r["arm"] == a])) for a in ("R", "M", "G", "Req") if any(r["arm"] == a for r in locked)}
    same = float(np.mean([a["ids"] == b["ids"] for a in locked if a["arm"] == "G" for b in locked
                          if b["arm"] == "M" and (b["task"], b["seed"]) == (a["task"], a["seed"])]))
    print(f"locked {len(locked)} unit x arm rows, {len(order)} distinct test trajectories; picked D: {share}; G == M group: {same:.2f}; "
          f"test questions kept: {sum(len(v['ids']) for v in tids.values())} / {sum(v['n_test'] for v in tids.values())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--lock", action="store_true")
    a = ap.parse_args()
    (pilot if a.pilot else lock)(a.out.resolve())
