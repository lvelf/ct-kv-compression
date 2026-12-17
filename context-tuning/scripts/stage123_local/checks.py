"""Correctness checks on finished trajectories. History is compared for debugging only; it never gates on accuracy."""
import json
import math

from common import ARMS, BUDGET, OUT, REPO, SMOKE, SMOKE_SEED, STEPS, TRAJECTORIES, raw_path


def rows_of(bench, end):
    """[(question id, gold, prediction, correct)] in stored order."""
    if bench == "bbh":
        return [(r["row_id"], r["gold"], r["prediction"], bool(r["exact_match"])) for r in end["rows"]]
    return [(r[0], r[2], r[1], r[1] == r[2]) for r in end["rows"]]


def load_unit(bench, task, seed):
    out = {}
    for t in TRAJECTORIES:
        p = raw_path(bench, task, seed, t)
        if p.exists():
            out[t] = json.loads(p.read_text())
    return out


def unit_checks(bench, task, seed, unit=None):
    """Alignment and cache checks of one task x seed (guideline section 4.3)."""
    u = unit or load_unit(bench, task, seed)
    c = dict(bench=bench, task=task, seed=seed, trajectories_present=sorted(u) == sorted(TRAJECTORIES))
    if not c["trajectories_present"]:
        c["pass"] = False
        return c
    T, mid = STEPS[bench]
    arms = {a: rows_of(bench, u[t]["endpoints"][e]) for a, (t, e) in ARMS.items()}
    ref = [(q, g) for q, g, _, _ in arms["baseline"]]
    c["five_arms_same_questions_and_gold"] = all([(q, g) for q, g, _, _ in v] == ref for v in arms.values())
    c["n_questions"] = len(ref)
    key = "demo_ids" if bench == "bbh" else "demo_pool_ids"
    c["D_demo_order_identical"] = u["D_full"][key] == u["D_prune"][key]
    # informational, not a failure: the random draw is the first of D's 32 candidates and is sometimes the closest one
    c["n_demos_shared_by_A_and_D"] = len(set(u["A_full"][key]) & set(u["D_full"][key]))
    c["D_is_the_random_draw"] = int(u["A_full"][key] == u["D_full"][key])
    c["losses_finite"] = all(math.isfinite(x) for t in u.values() for x in t["loss_per_step"])
    c["steps"] = all(len(t["loss_per_step"]) == T for t in u.values()) and \
        all(u[t]["endpoints"]["mid"]["steps"] == mid and u[t]["endpoints"]["end"]["steps"] == T for t in ("D_full", "D_prune"))
    full, pr = u["D_full"]["endpoints"]["end"], u["D_prune"]["endpoints"]["end"]
    n_demo = u["D_prune"]["n_demo_tokens"]
    other = full["cache_positions"] - n_demo
    c["pruned_length_correct"] = pr["cache_positions"] == other + max(1, int(BUDGET * n_demo)) > 0
    c["pruned_positions_sorted_unique"] = (lambda x: x == sorted(set(x)))(
        u["D_prune"]["retained_demo_positions" if bench == "bbh" else "retained_positions"])
    c["mid_and_end_same_cache_size"] = all(u[t]["endpoints"]["mid"]["cache_bytes"] == u[t]["endpoints"]["end"]["cache_bytes"] for t in ("D_full", "D_prune"))
    c["cache_mib"] = dict(full=full["cache_mib"], pruned=pr["cache_mib"], saving=1 - pr["cache_mib"] / full["cache_mib"])
    c["timing_sane"] = all(0 < e["adapt_s"] <= e["ready_s"] and e["eval_s"] > 0 for t in u.values() for e in t["endpoints"].values()) and \
        all(u[t]["endpoints"]["mid"]["adapt_s"] < u[t]["endpoints"]["end"]["adapt_s"] for t in ("D_full", "D_prune"))
    c["gpu_alone"] = all(t["gpu_alone"] for t in u.values())
    c["entries_changed_after_snapshot"] = {t: u[t].get("entries_changed_after_snapshot") for t in ("D_full", "D_prune")}
    c["snapshot_is_a_distinct_cache"] = all(v is not None and v > 0 for v in c["entries_changed_after_snapshot"].values())
    if bench == "bbh":
        c["cache_unchanged_by_eval"] = all(e.get("cache_unchanged_by_eval", True) for t in u.values() for e in t["endpoints"].values())
        c["same_base_fingerprint"] = len({json.dumps(t["base_fingerprint"], sort_keys=True) for t in u.values()}) == 1
    c["accuracy"] = {a: round(100 * sum(x[3] for x in v) / len(v), 2) for a, v in arms.items()}
    c["peak_train_mib"] = {t: round(u[t]["peak_train_mib"]) for t in u}
    c["ready_s"] = {a: round(u[t]["endpoints"][e]["ready_s"], 2) for a, (t, e) in ARMS.items()}
    c["eval_s"] = {a: round(u[t]["endpoints"][e]["eval_s"], 2) for a, (t, e) in ARMS.items()}
    c["pass"] = all(v for k, v in c.items() if isinstance(v, bool))
    return c


def flips(new, old):
    old = dict(old)
    shared = [q for q, _ in new if q in old]
    return dict(shared=len(shared), differ=sum(dict(new)[q] != old[q] for q in shared))


def history(bench, task, seed, u):
    """Prediction flips against the archived Stage 1 / Stage 3 runs of the same prompts (debugging aid only)."""
    out = {}
    pred = lambda t, e: [(q, p) for q, _, p, _ in rows_of(bench, u[t]["endpoints"][e])]
    if bench == "bbh" and task == "boolean_expressions":
        for arm, traj in (("A", "A_full"), ("D", "D_full")):
            p = REPO / f"results/ctkv_refinement/raw_bbh/generic_bbh_{arm}_s{seed}.json"
            if p.exists():
                old = json.loads(p.read_text())
                out[f"{traj}_end_vs_stage1_step16"] = dict(same_demos=old["demo_ids"] == u[traj]["demo_ids"], **flips(
                    pred(traj, "end"), [(r["row_id"], r["prediction"]) for r in old["checkpoints"]["16"]["predictions"]]))
    if bench == "nlplr":
        p = REPO / f"results/ctkv_stage3_round1/raw_nlplr/s3r1_{task}_D_s{seed}.json"
        if p.exists():
            old = json.loads(p.read_text())["conditions"]
            for e, cond in (("mid", "early_quarter"), ("end", "full")):
                out[f"D_full_{e}_vs_stage3_{cond}"] = flips(pred("D_full", e), [(r[0], r[1]) for r in old[cond]["predictions"]])
        p = REPO / f"results/ctkv_refinement/raw_nlplr/generic_{task}_A_s{seed}.json"
        if p.exists():
            old = json.loads(p.read_text())
            ck = old.get("checkpoints", {}).get("200")
            if ck and "predictions" in ck:
                out["A_full_end_vs_stage1_step200"] = flips(pred("A_full", "end"), [(r[0], r[1]) for r in ck["predictions"]])
    return out


def smoke():
    units, ok = [], True
    for bench, tasks in SMOKE.items():
        for task in tasks:
            u = load_unit(bench, task, SMOKE_SEED)
            c = unit_checks(bench, task, SMOKE_SEED, u)
            if c["trajectories_present"]:
                c["history_debug_only"] = history(bench, task, SMOKE_SEED, u)
            ok &= c["pass"]
            units.append(c)
    return {"pass": bool(ok), "units": units, "summary": [
        dict(task=c["task"], ok=c["pass"], acc=c.get("accuracy"), cache=c.get("cache_mib"), ready_s=c.get("ready_s"),
             eval_s=c.get("eval_s"), peak=c.get("peak_train_mib"), history=c.get("history_debug_only"),
             failed=[k for k, v in c.items() if v is False]) for c in units]}


def coverage(bbh_units, nlplr_units):
    rows = []
    for bench, us in (("bbh", bbh_units), ("nlplr", nlplr_units)):
        for task, seed in us:
            c = unit_checks(bench, task, seed)
            rows.append(dict(bench=bench, task=task, seed=seed, complete=c["trajectories_present"], checks_pass=c["pass"],
                             D_is_the_random_draw=c.get("D_is_the_random_draw"),
                             n_questions=c.get("n_questions"), failed_checks=[k for k, v in c.items() if v is False]))
    return rows
