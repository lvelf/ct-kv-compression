"""Stage 1 conditional swaps, BBH Boolean cross-model pilot (Llama-3-8B-Instruct, 10-shot, 16 steps).

Uses the existing BBH runner unchanged (ctkv-accuracy/ctkv_study/runner.py): `eval_ids` are the development rows, so
no test row is scored. Same rules as NLP-LR (swap_plan / swap_select), with the BBH protocol's numbers:
  pool   the manifest's 50 support rows; Q = V = min(12, floor(0.2 * 50)) = 10, stratified by True/False; P = 30.
  A, D   refinement Selector on P, select(10, seed), seeds 1000-1002.
  swaps  4 positions x up to 4 same-label candidates from P, length bucket = quartile of the whitespace token count.
  steps  screening 0 or 4, endpoint 16. Candidate ranking uses the first-token True/False logit margin
         (cand_logits); correctness is the runner's decoded exact match.

  --plan    OUT/bbh/{splits.json, groups.jsonl, candidates.jsonl, jobs_bbh_pilot.jsonl}
  --pilot   OUT/bbh/pilot.json and OUT/bbh/PILOT_results.md (gate, correlations, noise, proxy agreement, label shift)
Usage (from context-tuning/): python ../experiments/ctkv_stage1_conditional_swaps/swap_bbh.py --kit ~/projects/ctkv-accuracy/results/bbh_llama3_8b/shot_count_followup_2026-11-24/source --out ../results/ctkv_stage1_conditional_swaps --plan|--pilot
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import use  # noqa: E402

use("ctkv_accuracy_round2")

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

import swap_plan as S
import swap_select as X
from swap_plan import Selector, h

TASK, SHOTS, EARLY, TSTAR, SEEDS = "boolean_expressions", 10, 4, 16, [1000, 1001, 1002]


def load(kit):
    cfg = json.loads((kit / "data/manifest.json").read_text())["tasks"][TASK]
    ex = json.loads((kit / f"data/bbh/{TASK}.json").read_text())["examples"]
    return cfg, ex


def plan(kit, out, full=False):
    seeds, sfx = (list(range(1000, 1020)), "_full") if full else (SEEDS, "")
    cfg, ex = load(kit)
    test_norm = {S.norm(ex[i]["input"]) for i in cfg["test_ids"]}
    pool = [dict(pool_id=i, input=ex[i]["input"], output=ex[i]["target"]) for i in cfg["support_pool_ids"]
            if S.norm(ex[i]["input"]) not in test_norm]
    assert len({S.norm(d["input"]) for d in pool}) == len(pool) == 50
    n = min(12, int(0.20 * len(pool)))
    order = sorted(pool, key=lambda d: h("split", S.SPLIT_SEED, TASK, d["pool_id"]))
    counts = Counter(d["output"] for d in pool)
    qq = S.quotas(counts, n, {y: c - 1 for y, c in counts.items()})
    qv = S.quotas(counts, n, {y: counts[y] - 1 - qq[y] for y in counts})
    Q, V = [], []
    for y in sorted(counts):
        rows = [d for d in order if d["output"] == y]
        Q += rows[:qq[y]]
        V += rows[qq[y]:qq[y] + qv[y]]
    dev = {d["pool_id"] for d in Q + V}
    P = [d for d in pool if d["pool_id"] not in dev]
    by_id = {d["pool_id"]: d for d in pool}
    lab = lambda rows: dict(sorted(Counter(d["output"] for d in rows).items()))
    splits = dict(task=TASK, P=[d["pool_id"] for d in P], Q=sorted(d["pool_id"] for d in Q), V=sorted(d["pool_id"] for d in V),
                  labels_pool=lab(pool), labels_P=lab(P), labels_Q=lab(Q), labels_V=lab(V))
    sel = Selector([dict(id=str(d["pool_id"]), input=d["input"], output=d["output"]) for d in P], "classification")
    lens = {d["pool_id"]: len(d["input"].split()) for d in P}
    edges = np.unique(np.quantile(list(lens.values()), [.25, .5, .75]))
    bucket = {i: int(np.searchsorted(edges, l, side="left")) for i, l in lens.items()}
    eval_ids = splits["Q"] + splits["V"]
    b = out / "bbh"
    groups, cands, jobs = [], [], []

    def job(seed, name, ids, tag="", **meta):
        jid = f"swbbh_s{seed}_{name}{tag}_{h(json.dumps(ids), EARLY, TSTAR)[:10]}"
        return dict(id=jid, out=str(b / "raw_dev" / (jid + ".json")), task=TASK,
                    demos=[dict(id=i, input=by_id[i]["input"], target=by_id[i]["output"]) for i in ids], loss="raw", steps=TSTAR,
                    checkpoints=[0, EARLY, TSTAR], eval_ids=eval_ids, optimizer_seed=0, microbatch=2,
                    meta=dict(seed=seed, name=name, ids=ids, **meta))

    for seed in seeds:
        r = sel.select(SHOTS, seed)
        for arm in ("A", "D"):
            groups.append(dict(task=TASK, seed=seed, arm=arm, ids=[int(i) for i in r["arms"][arm]["ids"]],
                               label_counts=r["arms"][arm]["label_counts"]))
        ids = [int(i) for i in r["arms"]["D"]["ids"]]
        jobs.append(job(seed, "D", ids, arm="D"))
        for rep in (() if full else (1, 2)):
            jobs.append(job(seed, "D", ids, tag=f"_rep{rep}", arm="D", repeat=rep))
        for pos in sorted(range(SHOTS), key=lambda p: h("swap-pos", TASK, seed, p))[:S.N_POS]:
            old = by_id[ids[pos]]
            elig = [d for d in P if d["pool_id"] not in ids and d["output"] == old["output"]]
            elig.sort(key=lambda d: (abs(bucket[d["pool_id"]] - bucket[old["pool_id"]]), h("swap-cand", TASK, seed, pos, d["pool_id"])))
            for d in elig[:S.N_PER_POS]:
                new_ids = ids[:pos] + [d["pool_id"]] + ids[pos + 1:]
                name = f"p{pos}_n{d['pool_id']}"
                cands.append(dict(task=TASK, seed=seed, position=pos, old_id=old["pool_id"], new_id=d["pool_id"], cand=name,
                                  ids=new_ids, stratum=old["output"], bucket_relaxed=bucket[d["pool_id"]] != bucket[old["pool_id"]]))
                jobs.append(job(seed, name, new_ids, arm="cand", position=pos, old_id=old["pool_id"], new_id=d["pool_id"]))
    b.mkdir(parents=True, exist_ok=True)
    S.dump(b / "splits.json", json.dumps(splits, indent=1, sort_keys=True))
    S.dump(b / f"groups{sfx}.jsonl", "".join(json.dumps(g, sort_keys=True) + "\n" for g in groups))
    S.dump(b / f"candidates{sfx}.jsonl", "".join(json.dumps(c, sort_keys=True) + "\n" for c in cands))
    S.dump(b / ("jobs_bbh_screen.jsonl" if full else "jobs_bbh_pilot.jsonl"), "".join(json.dumps(j, sort_keys=True) + "\n" for j in jobs))
    print(splits["labels_P"], splits["labels_Q"], splits["labels_V"], len(cands), "plans", len(jobs), "jobs")
    return cfg, by_id, groups, cands


def lock(kit, out):
    """Formal BBH: shortlists from Q at the pilot's screening step, final group on V at step 16, then test jobs."""
    b = out / "bbh"
    step = json.load(open(b / "pilot.json"))["decision"]["screen_step"]
    assert step is not None
    cfg, by_id, groups, cands = plan(kit, out, full=True)
    sp = json.load(open(b / "splits.json"))
    roles = {**{i: "Q" for i in sp["Q"]}, **{i: "V" for i in sp["V"]}}
    units = defaultdict(dict)
    for j in map(json.loads, open(b / "jobs_bbh_screen.jsonl")):
        units[j["meta"]["seed"]][j["meta"]["name"]] = convert(json.load(open(j["out"])), roles)
    grp = {(g["seed"], g["arm"]): g["ids"] for g in groups}
    cid = {(c["seed"], c["cand"]): c["ids"] for c in cands}
    locked, jobs = [], {}
    for seed, res in sorted(units.items()):
        u = X.analyse_unit(TASK, seed, res, EARLY, TSTAR)
        rows = [("A", "A", grp[(seed, "A")], None), ("D", "D", grp[(seed, "D")], None)]
        for arm, short in (("R", u["shortlist"]["R"]), ("M", u["shortlist"][f"M{step}"]), ("G", u["shortlist"][f"G{step}"])):
            pick = u["final_fn"](short)
            rows.append((arm, pick, grp[(seed, "D")] if pick == "D" else cid[(seed, pick)], short))
        for arm, pick, ids, short in rows:
            jid = f"swbbhT_s{seed}_{h(json.dumps(ids), TSTAR)[:10]}"
            jobs.setdefault(jid, dict(id=jid, out=str(b / "raw_test" / (jid + ".json")), task=TASK,
                                      demos=[dict(id=i, input=by_id[i]["input"], target=by_id[i]["output"]) for i in ids],
                                      loss="raw", steps=TSTAR, checkpoints=[0, TSTAR], eval_ids=list(cfg["test_ids"]),
                                      optimizer_seed=0, microbatch=2, meta=dict(seed=seed, ids=ids)))
            locked.append(dict(task=TASK, seed=seed, arm=arm, pick=pick, ids=ids, shortlist=short, picked_D=pick == "D",
                               V_acc_pick=None if arm == "A" else u["accV"][pick], V_acc_D=u["accV"]["D"], screen_step=step,
                               out=jobs[jid]["out"]))
    S.dump(b / "locked_selections.jsonl", "".join(json.dumps(r, sort_keys=True) + "\n" for r in locked))
    S.dump(b / "jobs_bbh_test.jsonl", "".join(json.dumps(j, sort_keys=True) + "\n" for j in jobs.values()))
    print(len(locked), "locked rows,", len(jobs), "test trajectories; picked D:",
          {a: float(np.mean([r["picked_D"] for r in locked if r["arm"] == a])) for a in ("R", "M", "G")})


def analyze(out):
    import round2_analyze as A
    b = out / "bbh"
    locked = [json.loads(l) for l in open(b / "locked_selections.jsonl")]
    seeds = sorted({r["seed"] for r in locked})
    arms = ["A", "D", "R", "M", "G"]
    conds = [f"{a}{s}" for a in arms for s in (0, TSTAR)]
    k = {c: i for i, c in enumerate(conds)}
    by = {(r["seed"], r["arm"]): r for r in locked}
    M, stat = None, defaultdict(list)
    for si, seed in enumerate(seeds):
        for a in arms:
            res = json.load(open(by[(seed, a)]["out"]))
            for s in (0, TSTAR):
                rows = res["checkpoints"][str(s)]["predictions"]
                if M is None:
                    M, qid = np.zeros((len(conds), len(seeds), len(rows))), [x["row_id"] for x in rows]
                assert [x["row_id"] for x in rows] == qid
                M[k[f"{a}{s}"], si] = [bool(x["exact_match"]) for x in rows]
                gold = [str(x["gold"]) == "True" for x in rows]
                pred = [str(x["prediction"]) == "True" for x in rows]
                ok = [bool(x["exact_match"]) for x in rows]
                stat[f"{a}{s}"].append((np.mean(pred), np.mean([o for o, g in zip(ok, gold) if g]),
                                        np.mean([o for o, g in zip(ok, gold) if not g]), np.mean(gold),
                                        res["checkpoints"][str(s)]["n_invalid"]))
    rng = np.random.default_rng(0)
    _, Sn, Q = M.shape
    ws, wq = A.boot_weights(Sn, rng), A.boot_weights(Q, rng)
    draws = (np.einsum("csq,bq->cbs", M, wq) / Q * 100 * ws[None]).sum(-1) / Sn
    seed_acc = M.mean(2) * 100
    point = seed_acc.mean(1)
    worst = int(np.ceil(Sn / 4))
    L = ["# BBH Boolean, formal run — generated (Llama-3-8B-Instruct, 10-shot, 16 steps; 200 test rows; exploratory panel)", "",
         f"Seeds: {Sn}. Screening step {locked[0]['screen_step']}. Picked D: " +
         ", ".join(f"{a} {100 * np.mean([by[(s, a)]['picked_D'] for s in seeds]):.0f}%" for a in ("R", "M", "G")) + ".", "",
         "| condition | accuracy [95% CI] | seed SD | worst quarter of seeds | predicted True | True recall | False recall | invalid |", "|---|---|---|---|---|---|---|---|"]
    rows = []
    for c in conds:
        lo, hi = A.ci(draws[k[c]])
        st = np.mean(stat[c], 0)
        rows.append(dict(condition=c, accuracy=point[k[c]], ci_lo=lo, ci_hi=hi, seed_sd=float(np.std(seed_acc[k[c]], ddof=1)),
                         worst_quarter=float(np.sort(seed_acc[k[c]])[:worst].mean()), pred_true=st[0], recall_true=st[1], recall_false=st[2]))
        L.append(f"| {c} | {point[k[c]]:.2f} [{lo:.2f}, {hi:.2f}] | {rows[-1]['seed_sd']:.2f} | {rows[-1]['worst_quarter']:.2f} | "
                 f"{st[0]:.3f} | {st[1]:.3f} | {st[2]:.3f} | {st[4]:.1f} |")
    L += ["", f"Gold True share {np.mean(stat[conds[0]], 0)[3]:.3f}.", "",
          "| contrast | diff [95% CI] | fixed / broken | seeds + / − |", "|---|---|---|---|"]
    con = []
    e = TSTAR
    for a_, b_ in ((f"G{e}", f"R{e}"), (f"G{e}", f"D{e}"), (f"G{e}", f"A{e}"), (f"M{e}", f"R{e}"), (f"G{e}", f"M{e}"), (f"R{e}", f"D{e}"),
                   (f"M{e}", f"D{e}"), (f"D{e}", f"A{e}"), (f"D{e}", "D0"), (f"A{e}", "A0"), (f"G{e}", "G0"), ("G0", "D0"), ("R0", "D0"), ("M0", "D0")):
        d = draws[k[a_]] - draws[k[b_]]
        con.append(dict(a=a_, b=b_, diff=point[k[a_]] - point[k[b_]], ci_lo=A.ci(d)[0], ci_hi=A.ci(d)[1],
                        fixed=int(((M[k[a_]] == 1) & (M[k[b_]] == 0)).sum()), broken=int(((M[k[a_]] == 0) & (M[k[b_]] == 1)).sum()),
                        seeds_better=int((seed_acc[k[a_]] > seed_acc[k[b_]]).sum()), seeds_worse=int((seed_acc[k[a_]] < seed_acc[k[b_]]).sum())))
        c = con[-1]
        L.append(f"| {a_} − {b_} | {c['diff']:+.2f} [{c['ci_lo']:+.2f}, {c['ci_hi']:+.2f}] | {c['fixed']} / {c['broken']} | {c['seeds_better']} / {c['seeds_worse']} |")
    for a_ in ("G", "M", "R"):
        d = (draws[k[f"{a_}{e}"]] - draws[k[f"D{e}"]]) - (draws[k[f"{a_}0"]] - draws[k["D0"]])
        p_ = (point[k[f"{a_}{e}"]] - point[k[f"D{e}"]]) - (point[k[f"{a_}0"]] - point[k["D0"]])
        L.append(f"| ({a_}{e} − D{e}) − ({a_}0 − D0) | {p_:+.2f} [{A.ci(d)[0]:+.2f}, {A.ci(d)[1]:+.2f}] | | |")
    A.wcsv(b / "conditions.csv", rows)
    A.wcsv(b / "contrasts.csv", con)
    open(b / "REPORT_results.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def convert(r, roles):
    """Runner output -> swap_select's table format (scores = first-token logits, correctness = decoded exact match)."""
    qs, cps = None, {}
    for step, cp in r["checkpoints"].items():
        rows = cp["predictions"]
        qs = [dict(qid=f"{roles[x['row_id']]}{x['row_id']}", role=roles[x["row_id"]], gold=str(x["gold"]), options=["True", "False"])
              for x in rows]
        cps[step] = dict(loss=[[-a for a in x["cand_logits"]] for x in rows], correct=[bool(x["exact_match"]) for x in rows],
                         pred=[x["prediction"] for x in rows], proxy=[["True", "False"][int(np.argmax(x["cand_logits"]))] for x in rows])
    return dict(questions=qs, checkpoints=cps)


def pilot(out):
    b = out / "bbh"
    sp = json.load(open(b / "splits.json"))
    roles = {**{i: "Q" for i in sp["Q"]}, **{i: "V" for i in sp["V"]}}
    units, reps = defaultdict(dict), defaultdict(list)
    for j in map(json.loads, open(b / "jobs_bbh_pilot.jsonl")):
        r = convert(json.load(open(j["out"])), roles)
        (reps[j["meta"]["seed"]].append(r) if j["meta"].get("repeat") else units[j["meta"]["seed"]].__setitem__(j["meta"]["name"], r))
    rows, gate, agree, shift = [], defaultdict(list), [], []
    for seed, res in sorted(units.items()):
        u = X.analyse_unit(TASK, seed, res, EARLY, TSTAR)
        names = u["names"]
        all_mean = float(np.mean([u["accV"][n] for n in names]))
        row = dict(seed=seed, n_plans=len(names), V_acc_D=u["accV"]["D"], V_acc_all_plans=all_mean,
                   V_acc_best=max(u["accV"][n] for n in names), final=u["final"])
        dV = [u["accV"][n] - u["accV"]["D"] for n in names]
        for t in (0, EARLY):
            sc = [float(u["v"][t][n].mean()) for n in names]
            for arm in ("G", "M"):
                g = float(np.mean([u["accV"][n] for n in u["shortlist"][f"{arm}{t}"]])) - all_mean
                row[f"{arm}{t}_top4_minus_all"] = g
                gate[f"{arm}{t}"].append(g)
                gate[f"{arm}{t}_final"].append(u["accV"][u["final"][f"{arm}{t}"]] - u["accV"]["D"])
            row[f"spearman_Q{t}_vs_V{TSTAR}"] = X.rho(sc, dV)
        gate["R_final"].append(u["accV"][u["final"]["R"]] - u["accV"]["D"])
        for name, r in res.items():
            for step, cp in r["checkpoints"].items():
                agree += [p == q for p, q in zip(cp["pred"], cp["proxy"])]
        for name in ("D", u["final"][f"G{EARLY}"], u["final"]["G0"], u["final"]["R"]):
            for step in ("0", str(TSTAR)):
                cp, qs = res[name]["checkpoints"][step], res[name]["questions"]
                gold = [q["gold"] for q in qs]
                shift.append(dict(seed=seed, group=name, step=int(step), pred_true=float(np.mean([str(p) == "True" for p in cp["pred"]])),
                                  gold_true=float(np.mean([g == "True" for g in gold])),
                                  recall_true=float(np.mean([c for c, g in zip(cp["correct"], gold) if g == "True"])),
                                  recall_false=float(np.mean([c for c, g in zip(cp["correct"], gold) if g == "False"]))))
        rows.append(row)
    noise = []
    for seed, rs in reps.items():
        d = X.table(units[seed]["D"])[0][TSTAR]
        for r in rs:
            a = X.table(r)[0][TSTAR]
            noise.append(sum(a[q][1] != d[q][1] for q in a))
    g = {k: float(np.mean(v)) for k, v in gate.items()}
    step = 0 if g["G0"] > 0 else EARLY if g[f"G{EARLY}"] > 0 else None
    res = dict(units=rows, gate=g, decision=dict(screen_step=step, proceed=step is not None), noise_flips=noise,
               proxy_agreement=float(np.mean(agree)), label_shift=shift)
    json.dump(res, open(b / "pilot.json", "w"), indent=1)
    L = ["# BBH Boolean pilot — generated (development rows only)", "",
         f"Units: {len(rows)} seeds. V has {len(sp['V'])} rows, so one row is {100 / len(sp['V']):.0f} points. "
         f"Labels P {sp['labels_P']}, Q {sp['labels_Q']}, V {sp['labels_V']}.", "",
         "| rule | screening step 0 | screening step 4 |", "|---|---|---|",
         f"| G top-4 − all plans (gate), V accuracy at step 16 | {100 * g['G0']:+.2f} | {100 * g[f'G{EARLY}']:+.2f} |",
         f"| M top-4 − all plans | {100 * g['M0']:+.2f} | {100 * g[f'M{EARLY}']:+.2f} |",
         f"| final pick − D on V (optimistic) | G {100 * g['G0_final']:+.2f}, M {100 * g['M0_final']:+.2f} | G {100 * g[f'G{EARLY}_final']:+.2f}, M {100 * g[f'M{EARLY}_final']:+.2f} |",
         "", f"R final pick − D on V: {100 * g['R_final']:+.2f}. Decision: screening step = {step}; proceed = {step is not None}.", "",
         "| seed | plans | D V acc | all plans | best plan | ρ(Q0, V16) | ρ(Q4, V16) |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        f = lambda x: "undefined" if x is None else f"{x:+.2f}"
        L.append(f"| {r['seed']} | {r['n_plans']} | {100 * r['V_acc_D']:.0f} | {100 * r['V_acc_all_plans']:.1f} | {100 * r['V_acc_best']:.0f} | "
                 f"{f(r['spearman_Q0_vs_V16'])} | {f(r['spearman_Q4_vs_V16'])} |")
    L += ["", f"Endpoint noise: repeated adaptation of D flips {noise} of 20 development answers (one entry per repeat).",
          f"Proxy agreement: the first-token True/False argmax equals the decoded answer on {100 * res['proxy_agreement']:.1f}% of scored rows.", "",
          "| seed | group | step | predicted True | gold True | True recall | False recall |", "|---|---|---|---|---|---|---|"]
    for s in shift:
        L.append(f"| {s['seed']} | {s['group']} | {s['step']} | {s['pred_true']:.2f} | {s['gold_true']:.2f} | {s['recall_true']:.2f} | {s['recall_false']:.2f} |")
    open(b / "PILOT_results.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--plan-full", action="store_true")
    g.add_argument("--lock", action="store_true")
    g.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    o = a.out.resolve()
    if a.plan or a.plan_full:
        plan(a.kit.expanduser(), o, full=a.plan_full)
    elif a.lock:
        lock(a.kit.expanduser(), o)
    elif a.analyze:
        analyze(o)
    else:
        pilot(o)
