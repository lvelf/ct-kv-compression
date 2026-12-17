"""Stage 1 conditional swaps (NLP-LR): frozen data splits, arms A / D, paired single-swap candidates and job lists.

Guideline: docs/experiment_guideline/CTKV_Stage1_Conditional_Demonstration_Refinement.md. CPU only; no model scores.

Per task (all demonstration seeds share the split):
  pool   study_nlplr_jobs.pool(task) (union of the five MetaICL 16-shot train files minus exact test overlaps), then
         de-duplicated by normalised input (lower case, collapsed whitespace) and minus normalised test overlaps.
  Q, V   n = min(12, floor(0.20 * N)) each, split seed 20261128. Order = sha256("split/20261128/<task>/<pool_id>").
         Fixed-label tasks: per-class quotas proportional to the pool (largest remainder; each class keeps at least one
         example in P), the first quota items of each class in hash order go to Q, the next to V. Multiple choice: the
         first n in hash order go to Q, the next n to V.
  P      the rest: demonstrations and the selector's feature statistics.
  A, D   refinement.refine.Selector fitted on P only, select(16, seed): arm A (random) and arm D (of 32 quota-matched
         candidates the one whose feature mean is closest to P), seeds 1000-1009, display order as returned.

Single swaps, from D of every task x seed:
  positions   4 of the 16, the first 4 in the order sha256("swap-pos/<task>/<seed>/<position>").
  candidates  per position up to 4 examples of P that are not in D, with the same label (fixed-label tasks) or the same
              number of options (multiple choice). Preference: same input-token-length quartile bucket (quartiles over
              P), then buckets by distance; inside a distance, order sha256("swap-cand/<task>/<seed>/<pos>/<pool_id>").
  legality    the incoming example is not truncated by the 256-token pair limit, and the swapped group's prefix is at
              most max(prefix(D), 1024 - 258) tokens. With this, every question that fits behind D also fits behind the
              swapped group (a question adds at most 258 tokens), so no swap can shrink the evaluable question set.
  Each plan replaces exactly one position; the other 15 IDs and the order are unchanged.

Outputs in OUT: splits.json, groups.jsonl (A and D), candidates.jsonl, plan_checks.json, and with --jobs the lists
jobs_smoke.jsonl, jobs_pilot.jsonl, jobs_pilot_extra.jsonl (repeats and cross-background swaps), jobs_screen.jsonl.
Usage (from context-tuning/): python ../experiments/ctkv_stage1_conditional_swaps/swap_plan.py --out ../results/ctkv_stage1_conditional_swaps [--jobs]
"""

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from _paths import use  # noqa: E402

use("ctkv_accuracy_study", "ctkv_refinement")

import argparse
import hashlib
import json
from collections import Counter

import numpy as np

import study_nlplr_jobs as J

from refine import Selector  # noqa: E402

SPLIT_SEED = 20261128
SEEDS = list(range(1000, 1010))
SHOTS = 16
N_POS, N_PER_POS = 4, 4
SAFE_PREFIX = 1024 - 258
PILOT_TASKS = ["financial_phrasebank", "sick", "qasc", "openbookqa"]
PILOT_SEEDS = [1000, 1001, 1002]
SMOKE_TASKS = ["financial_phrasebank", "openbookqa"]
MODEL = "openai-community/gpt2-large"
EPOCHS, T_STAR, EARLY = 200, 50, 10
N_CROSS = 8


def h(*parts):
    return hashlib.sha256("/".join(str(p) for p in parts).encode()).hexdigest()


def norm(text):
    return " ".join(text.lower().split())


def pair_len(d):
    """Tokens a demonstration contributes after the 256-token pair rule (without delimiters), and whether truncated."""
    li, lo = J.tok_len(d["input"]), J.tok_len(d["output"])
    return min(li, 256 - lo) + lo, li > 256 - lo


def prefix_len(demos):
    """Prefix tokens of a demonstration list exactly as data_utils.parse_pairs builds it."""
    return sum(pair_len(d)[0] + 1 + (1 if i else 0) for i, d in enumerate(demos))


def quotas(counts, n, cap):
    """Largest-remainder quotas proportional to counts, at most cap[y] per class."""
    total = sum(counts.values())
    q = {y: min(cap[y], int(n * c / total)) for y, c in counts.items()}
    while sum(q.values()) < n:
        free = [y for y in counts if q[y] < cap[y]]
        if not free:
            break
        y = max(free, key=lambda y: (n * counts[y] / total - q[y], counts[y], y))
        q[y] += 1
    return q


def split_task(task):
    raw = J.pool(task)
    tests = J.read(f"{J.DATA}/{task}/{task}_16_87_test.jsonl")
    test_norm = {norm(d["input"]) for d in tests}
    seen, pool, dropped = set(), [], []
    for d in raw:
        k = norm(d["input"])
        if k in seen or k in test_norm:
            dropped.append(d["pool_id"])
            continue
        seen.add(k)
        pool.append(d)
    N = len(pool)
    n = min(12, int(0.20 * N))
    order = sorted(pool, key=lambda d: h("split", SPLIT_SEED, task, d["pool_id"]))
    clf = J.is_clf(task)
    if clf:
        counts = Counter(d["output"] for d in pool)
        qq = quotas(counts, n, {y: c - 1 for y, c in counts.items()})
        qv = quotas(counts, n, {y: counts[y] - 1 - qq[y] for y in counts})
        Q, V = [], []
        for y in sorted(counts):
            rows = [d for d in order if d["output"] == y]
            Q += rows[:qq[y]]
            V += rows[qq[y]:qq[y] + qv[y]]
    else:
        Q, V = order[:n], order[n:2 * n]
    dev = {d["pool_id"] for d in Q + V}
    P = [d for d in pool if d["pool_id"] not in dev]
    lab = (lambda rows: dict(sorted(Counter(d["output"] for d in rows).items()))) if clf else (lambda rows: None)
    info = dict(task=task, family="clf" if clf else "mc", pool_raw=len(raw), pool_dedup=N, dropped_pool_ids=dropped,
                n_dev_rule=n, P=[d["pool_id"] for d in P], Q=sorted(d["pool_id"] for d in Q),
                V=sorted(d["pool_id"] for d in V), labels_pool=lab(pool), labels_P=lab(P), labels_Q=lab(Q), labels_V=lab(V),
                n_test=len(tests), fallback=None)
    if len(Q) < 4 or len(V) < 4 or len(P) < SHOTS + 1:
        info["fallback"] = "Q or V below 4, or P cannot hold k + 1 examples"
    return info, {d["pool_id"]: d for d in pool}


def group_distance(sel, ids):
    """Selector.select's feature distance for a set of pool ids (strings)."""
    pos = {i: n for n, i in enumerate(sel.ids)}
    groups = {}
    for i in ids:
        groups.setdefault(sel.labels[pos[i]], []).append(pos[i])
    value = 0.0
    for y, ix in groups.items():
        diff = np.asarray(sel.matrix[ix].mean(axis=0)).ravel() - sel.centers[y]
        value += sel.counts[y] / len(sel.ids) * float(diff @ diff)
    return value


def strip(d):
    return {k: d[k] for k in ("input", "output", "options", "pool_id")}


def plan(out):
    splits, groups, cands, checks = {}, [], [], dict(units=0, candidates=0, per_unit=Counter(), relaxed=0)
    ctx = {}
    for task in J.TASKS:
        info, by_id = split_task(task)
        splits[task] = info
        clf = info["family"] == "clf"
        P = [by_id[i] for i in info["P"]]
        sel = Selector([dict(d, id=str(d["pool_id"])) for d in P], "classification" if clf else "local_choice")
        lens = {d["pool_id"]: J.tok_len(d["input"]) for d in P}
        edges = np.unique(np.quantile(list(lens.values()), [.25, .5, .75]))
        bucket = {i: int(np.searchsorted(edges, l, side="left")) for i, l in lens.items()}
        stratum = (lambda d: d["output"]) if clf else (lambda d: len(d["options"]))
        ctx[task] = dict(by_id=by_id, info=info, stratum=stratum, bucket=bucket)
        for seed in SEEDS:
            r = sel.select(SHOTS, seed)
            for arm in ("A", "D"):
                ids = [int(i) for i in r["arms"][arm]["ids"]]
                demos = [by_id[i] for i in ids]
                groups.append(dict(task=task, family=info["family"], seed=seed, arm=arm, ids=ids,
                                   label_counts=r["arms"][arm]["label_counts"], feature_distance=r["arms"][arm]["feature_distance"],
                                   prefix_len=prefix_len(demos), truncated=[i for i in ids if pair_len(by_id[i])[1]]))
            ids = [int(i) for i in r["arms"]["D"]["ids"]]
            demos = [by_id[i] for i in ids]
            p_d, d_d = prefix_len(demos), group_distance(sel, [str(i) for i in ids])
            limit = max(p_d, SAFE_PREFIX)
            positions = sorted(range(SHOTS), key=lambda p: h("swap-pos", task, seed, p))[:N_POS]
            n_unit = 0
            for pos in positions:
                old = by_id[ids[pos]]
                elig = [d for d in P if d["pool_id"] not in ids and stratum(d) == stratum(old)]
                elig.sort(key=lambda d: (abs(bucket[d["pool_id"]] - bucket[old["pool_id"]]),
                                         h("swap-cand", task, seed, pos, d["pool_id"])))
                taken, rejected = 0, 0
                for d in elig:
                    if taken == N_PER_POS:
                        break
                    new_demos = demos[:pos] + [d] + demos[pos + 1:]
                    p_new = prefix_len(new_demos)
                    if pair_len(d)[1] or p_new > limit:
                        rejected += 1
                        continue
                    new_ids = ids[:pos] + [d["pool_id"]] + ids[pos + 1:]
                    assert sum(a != b for a, b in zip(ids, new_ids)) == 1 and len(set(new_ids)) == SHOTS
                    relaxed = bucket[d["pool_id"]] != bucket[old["pool_id"]]
                    cands.append(dict(task=task, family=info["family"], seed=seed, position=pos, old_id=old["pool_id"],
                                      new_id=d["pool_id"], cand=f"p{pos}_n{d['pool_id']}", ids=new_ids,
                                      stratum=stratum(old), old_tokens=lens[old["pool_id"]], new_tokens=lens[d["pool_id"]],
                                      old_bucket=bucket[old["pool_id"]], new_bucket=bucket[d["pool_id"]], bucket_relaxed=relaxed,
                                      prefix_len=p_new, prefix_len_D=p_d,
                                      feature_distance_change=group_distance(sel, [str(i) for i in new_ids]) - d_d,
                                      eligible_in_stratum=len(elig), rejected_before=rejected))
                    taken += 1
                    n_unit += 1
                    checks["relaxed"] += relaxed
            checks["units"] += 1
            checks["candidates"] += n_unit
            checks["per_unit"][n_unit] += 1
    checks["per_unit"] = dict(sorted(checks["per_unit"].items()))
    checks["fallback_tasks"] = [t for t, s in splits.items() if s["fallback"]]
    # leakage checks: P, Q, V disjoint; no normalised input shared with the test file; A/D inside P
    for t, s in splits.items():
        P, Q, V = set(s["P"]), set(s["Q"]), set(s["V"])
        assert not (P & Q or P & V or Q & V) and len(P | Q | V) == s["pool_dedup"]
    for g in groups:
        assert set(g["ids"]) <= set(splits[g["task"]]["P"]) and len(set(g["ids"])) == SHOTS
    checks["A_D_inside_P"] = True
    checks["groups_with_truncated_demo"] = sum(bool(g["truncated"]) for g in groups)
    out.mkdir(parents=True, exist_ok=True)
    dump(out / "splits.json", json.dumps(splits, indent=1, sort_keys=True))
    dump(out / "groups.jsonl", "".join(json.dumps(g, sort_keys=True) + "\n" for g in groups))
    dump(out / "candidates.jsonl", "".join(json.dumps(c, sort_keys=True) + "\n" for c in cands))
    json.dump(checks, open(out / "plan_checks.json", "w"), indent=1)
    print(json.dumps(checks))
    return splits, groups, cands, ctx


def dump(path, content):
    if path.exists() and path.read_text() != content:
        raise ValueError(f"Existing plan differs: {path}. Choose a new result directory.")
    path.write_text(content)
    print(path.name, hashlib.sha256(content.encode()).hexdigest())


def job(out, sub, task, seed, name, ids, by_id, cps, stop_at, dev=None, test=False, tag="", **meta):
    cfg = dict(model=MODEL, epochs=EPOCHS, stop_at=stop_at, checkpoints=cps, seed=0, loss="raw",
               sets=sorted((["Q", "V"] if dev else []) + (["T"] if test else [])), tag=tag)
    key = h(task, json.dumps(ids), json.dumps(cfg, sort_keys=True))[:12]
    j = dict(id=f"sw_{task}_s{seed}_{name}{tag}_{key}", task=task, demos=[strip(by_id[i]) for i in ids], seed=0, loss="raw",
             epochs=EPOCHS, checkpoints=cps, stop_at=stop_at, eval_test=test, cache_key=key,
             meta=dict(task=task, seed=seed, name=name, ids=ids, **meta))
    if dev:
        j["dev"] = dev
    j["out"] = str(out / sub / (j["id"] + ".json"))
    return j


def dev_rows(info, by_id):
    return [dict(strip(by_id[i]), role=r, qid=f"{r}{i}") for r in ("Q", "V") for i in info[r]]


def build_jobs(out, groups, cands, ctx):
    D = {(g["task"], g["seed"]): g for g in groups if g["arm"] == "D"}
    screen, pilot, extra, smoke, cross = [], [], [], [], []
    for (task, seed), g in sorted(D.items()):
        c = ctx[task]
        dev = dev_rows(c["info"], c["by_id"])
        unit = [job(out, "raw_dev", task, seed, "D", g["ids"], c["by_id"], [0, EARLY, T_STAR], T_STAR, dev=dev, arm="D")]
        for x in cands:
            if (x["task"], x["seed"]) == (task, seed):
                unit.append(job(out, "raw_dev", task, seed, x["cand"], x["ids"], c["by_id"], [0, EARLY, T_STAR], T_STAR,
                                dev=dev, arm="cand", position=x["position"], old_id=x["old_id"], new_id=x["new_id"]))
        screen += unit
        if task in PILOT_TASKS and seed in PILOT_SEEDS:
            pilot += unit
            for rep in (1, 2):   # repeated adaptation of the same group: endpoint noise
                extra.append(job(out, "raw_dev", task, seed, "D", g["ids"], c["by_id"], [0, EARLY, T_STAR], T_STAR, dev=dev,
                                 tag=f"_rep{rep}", arm="D", repeat=rep))
        if task in SMOKE_TASKS and seed == 1000:
            smoke += unit[:3]
            smoke.append(job(out, "raw_dev", task, seed, "D", g["ids"], c["by_id"], [0, EARLY, T_STAR], T_STAR, dev=dev,
                             tag="_rep1", arm="D", repeat=1))
    # cross-background diagnostic (pilot tasks): the same incoming example in two different D groups
    for task in PILOT_TASKS:
        c = ctx[task]
        dev = dev_rows(c["info"], c["by_id"])
        P = [c["by_id"][i] for i in c["info"]["P"]]
        for a, b in ((1000, 1001), (1001, 1002), (1000, 1002)):
            ga, gb = D[(task, a)], D[(task, b)]
            inc = [d for d in P if d["pool_id"] not in ga["ids"] and d["pool_id"] not in gb["ids"]]
            inc.sort(key=lambda d: h("cross", task, a, b, d["pool_id"]))
            done = 0
            for d in inc:
                if done == N_CROSS:
                    break
                plan = {}
                for s, g in ((a, ga), (b, gb)):
                    demos = [c["by_id"][i] for i in g["ids"]]
                    ok = [p for p in range(SHOTS) if c["stratum"](demos[p]) == c["stratum"](d)]
                    plan[s] = (g, demos, ok)
                both = sorted(set(plan[a][2]) & set(plan[b][2]), key=lambda p: h("cross-pos", task, a, b, d["pool_id"], p))
                if not plan[a][2] or not plan[b][2]:
                    continue
                pa = both[0] if both else sorted(plan[a][2], key=lambda p: h("cross-pos", task, a, b, d["pool_id"], p))[0]
                pb = both[0] if both else min(plan[b][2], key=lambda p: (abs(p - pa), p))
                legal = True
                for s, p in ((a, pa), (b, pb)):
                    g, demos, _ = plan[s]
                    nd = demos[:p] + [d] + demos[p + 1:]
                    legal &= not pair_len(d)[1] and prefix_len(nd) <= max(g["prefix_len"], SAFE_PREFIX)
                if not legal:
                    continue
                for s, p in ((a, pa), (b, pb)):
                    g = plan[s][0]
                    ids = g["ids"][:p] + [d["pool_id"]] + g["ids"][p + 1:]
                    jb = job(out, "raw_dev", task, s, f"p{p}_n{d['pool_id']}", ids, c["by_id"], [0, EARLY, T_STAR], T_STAR,
                             dev=dev, arm="cand", position=p, old_id=g["ids"][p], new_id=d["pool_id"])
                    extra.append(jb)
                    cross.append(dict(task=task, pair=[a, b], seed=s, new_id=d["pool_id"], position=p, old_id=g["ids"][p],
                                      same_position=bool(both), job=jb["id"], out=jb["out"],
                                      D_job=[j for j in screen if j["meta"]["task"] == task and j["meta"]["seed"] == s
                                             and j["meta"]["name"] == "D"][0]["out"]))
                done += 1
    seen = set()
    extra = [j for j in extra if not (j["id"] in seen or seen.add(j["id"]))]
    for name, rows in (("smoke", smoke), ("pilot", pilot), ("pilot_extra", extra), ("screen", screen)):
        assert len({j["id"] for j in rows}) == len(rows), name
        with open(out / f"jobs_{name}.jsonl", "w") as f:
            for j in rows:
                f.write(json.dumps(j, sort_keys=True) + "\n")
        print(name, len(rows))
    with open(out / "cross_background.jsonl", "w") as f:
        for r in cross:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", action="store_true")
    a = ap.parse_args()
    out = a.out.resolve()
    splits, groups, cands, ctx = plan(out)
    if a.jobs:
        build_jobs(out, groups, cands, ctx)


if __name__ == "__main__":
    main()
