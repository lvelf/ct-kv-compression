"""Frozen BBH follow-up design. The data files and split manifest are bundled offline."""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"
MANIFEST_SHA256 = "431c8b6e8a96061b9337ac5ed5f585c4df50a74bb398b48096522136deeaa19e"
DEVELOPMENT_TASKS = ("boolean_expressions", "date_understanding")
TRANSFER_TASKS = ("hyperbaton", "navigate", "object_counting")
SEEDS = (0, 1, 2)
STAGE_COUNTS = {"early": 18, "value": 36, "ttt": 180}
TTT_CT_BUDGETS = ((0, 0), (0, 4), (0, 8), (0, 16),
                  (4, 0), (4, 8), (8, 0), (8, 8), (16, 0), (16, 8))


def load_sources():
    payload = (DATA / "manifest.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != MANIFEST_SHA256:
        raise ValueError("The pinned November 24 split manifest was modified.")
    tasks = json.loads(payload)["tasks"]
    rows = {}
    for task in DEVELOPMENT_TASKS + TRANSFER_TASKS:
        spec = tasks[task]
        raw = (DATA / "bbh" / f"{task}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
            raise ValueError(f"{task}: data checksum differs from the pinned split manifest.")
        examples = json.loads(raw)["examples"]
        pool, test = spec["support_pool_ids"], spec["test_ids"]
        if (len(pool) != 50 or len(test) != 200 or len(examples) != 250
                or sorted(pool + test) != list(range(250))
                or len({r["input"].strip() for r in examples}) != 250):
            raise ValueError(f"{task}: a split ID or question text is missing or repeated.")
        rows[task] = examples
    return tasks, rows


def _sample(task, rows, available, seed, role):
    # 'historical' reproduces the original November 28 validation order byte for byte.
    prefix = (f"bbh-mechanisms-v1/{seed}/validation/historical/{task}" if role == "stop"
              else f"bbh-feedback-v1/{seed}/audit/{task}")
    rng = random.Random(int.from_bytes(hashlib.sha256(prefix.encode()).digest()[:8], "big"))
    candidates = sorted(available)
    if task == "boolean_expressions" and role == "stop":
        ids = []
        for label in ("True", "False"):
            ids.extend(rng.sample([i for i in candidates if rows[i]["target"] == label], 5))
        rng.shuffle(ids)
        return ids
    return rng.sample(candidates, 10)


def make_split(tasks, rows, task, seed):
    """Shared ordered demos, unused support for stopping and independent diagnostics, fixed test."""
    meta = tasks[task]
    demos = meta["seeds"][str(seed)]["demo_ids"][:20]
    pool = set(meta["support_pool_ids"])
    if len(set(demos)) != 20 or not set(demos) <= pool:
        raise ValueError(f"{task} seed {seed}: invalid original demonstration IDs.")
    available = pool.difference(demos)
    val = _sample(task, rows[task], available, seed, "stop")
    audit = _sample(task, rows[task], available.difference(val), seed, "audit")
    ids = demos + val + audit + meta["test_ids"]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{task} seed {seed}: overlapping data roles.")
    return demos, val, audit, meta["test_ids"]


def build_jobs(stage="all"):
    """Return independently runnable stage plans. 'updates' denotes CT-KV steps only."""
    if stage != "all" and stage not in STAGE_COUNTS:
        raise ValueError(f"Choose all or one of {', '.join(STAGE_COUNTS)}.")
    tasks, rows = load_sources()
    splits = {(t, s): make_split(tasks, rows, t, s)
              for t in DEVELOPMENT_TASKS + TRANSFER_TASKS for s in SEEDS}
    jobs = []

    def add(group, task, seed, shots, arm, updates, *, scope="kv", policy="fixed",
            method="full", budget=1.0, ttt_steps=0):
        if stage not in ("all", group):
            return
        demos, val, audit, test = splits[task, seed]
        name = f"{group}-{task}-s{seed}-k{shots}-{arm}-b{round(100*budget)}"
        jobs.append(dict(
            id=name, stage=group, task=task, demo_seed=seed, shots=shots, arm=arm,
            updates=updates, ttt_steps=ttt_steps, scope=scope, policy=policy,
            method=method, budget=budget, optimizer_seed=0, selection_seed=seed,
            demo_ids=demos[:shots], val_ids=list(val[:1] if group == "early" else val), audit_ids=list(audit),
            test_ids=list(test),
        ))

    for task in DEVELOPMENT_TASKS:
        for seed in SEEDS:
            add("early", task, seed, 10, "icl", 0, policy="none", method="icl")
            add("early", task, seed, 10, "fixed16", 16)
            add("early", task, seed, 10, "online", 16, policy="online")
    for task in TRANSFER_TASKS:
        for seed in SEEDS:
            add("value", task, seed, 10, "icl", 0, policy="none", method="icl")
            for scope in ("k", "v", "kv"):
                add("value", task, seed, 10, scope, 16, scope=scope)
    for task in DEVELOPMENT_TASKS:
        for seed in SEEDS:
            for shots in (5, 10, 20):
                for ttt, ct in TTT_CT_BUDGETS:
                    add("ttt", task, seed, shots, f"ttt{ttt}_ct{ct}", ct,
                        ttt_steps=ttt, method="full" if ct else "icl",
                        policy="fixed" if ct else "none")
    expected = STAGE_COUNTS if stage == "all" else {stage: STAGE_COUNTS[stage]}
    if Counter(j["stage"] for j in jobs) != expected or len({j["id"] for j in jobs}) != len(jobs):
        raise ValueError("The pre-specified counts or identifiers do not match.")
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", *STAGE_COUNTS), default="all")
    parser.add_argument("--dump", action="store_true", help="Print the complete ordered JSON plan.")
    args = parser.parse_args()
    plan = build_jobs(args.stage)
    print(json.dumps(plan if args.dump else dict(Counter(j["stage"] for j in plan)), indent=2))
