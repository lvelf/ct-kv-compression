"""Stage 1 conditional swaps: smoke gate.

  --make   writes OUT/jobs_smoke_hist.jsonl: the historical arm-D groups of the two smoke tasks (seed 1000, from
           results/ctkv_refinement/nlplr_jobs.jsonl) scored on the test file at steps 0 and 50 with the new runner. These
           reproduce numbers that already exist (round 2 D original trajectories); no new group touches T here.
  (check)  reads OUT/raw_dev and OUT/raw_hist and writes OUT/checks/smoke_check.json:
           - identical input, zero difference: a group and its repeat have identical step-0 losses;
           - endpoint noise of a repeated adaptation (step 10 / 50 prediction flips and max loss difference);
           - every swap job differs from D in exactly one position and keeps the order of the other 15;
           - no dev output contains a test record (roles are Q / V only, qids are pool IDs);
           - the historical groups reproduce round 2: step 0 identical, step 50 within BF16 nondeterminism.
Usage (from context-tuning/): python ../experiments/ctkv_stage1_conditional_swaps/swap_check.py OUT [--make] [--round2 ../results/ctkv_accuracy_round2]
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("out", type=Path)
ap.add_argument("--make", action="store_true")
ap.add_argument("--round2", type=Path, default=Path("../results/ctkv_accuracy_round2"))
ap.add_argument("--stage1", type=Path, default=Path("../results/ctkv_refinement"))
a = ap.parse_args()
out = a.out.resolve()
TASKS = ["financial_phrasebank", "openbookqa"]

if a.make:
    with open(out / "jobs_smoke_hist.jsonl", "w") as f:
        for l in open(a.stage1 / "nlplr_jobs.jsonl"):
            j = json.loads(l)
            if j["meta"]["arm"] == "D" and j["meta"]["seed"] == 1000 and j["task"] in TASKS:
                jid = f"swhist_{j['task']}_D_s1000"
                f.write(json.dumps(dict(id=jid, task=j["task"], demos=j["demos"], seed=0, loss="raw", epochs=200,
                                        checkpoints=[0, 50], stop_at=50, eval_test=True, meta=dict(historical=j["id"]),
                                        out=str(out / "raw_hist" / (jid + ".json")))) + "\n")
    raise SystemExit

chk, ok = {}, True
jobs = {j["id"]: j for j in map(json.loads, open(out / "jobs_smoke.jsonl"))}
res = {i: json.load(open(j["out"])) for i, j in jobs.items()}
pred = lambda r, s: [q["options"][int(np.argmin(l))] for q, l in zip(r["questions"], r["checkpoints"][str(s)]["loss"])]
for t in TASKS:
    d = [r for r in res.values() if r["task"] == t and r["meta"]["name"] == "D" and "repeat" not in r["meta"]][0]
    rep = [r for r in res.values() if r["task"] == t and r["meta"].get("repeat")][0]
    c = {}
    for s in (0, 10, 50):
        diff = max(abs(x - y) for a_, b_ in zip(d["checkpoints"][str(s)]["loss"], rep["checkpoints"][str(s)]["loss"])
                   for x, y in zip(a_, b_))
        c[f"repeat_max_abs_loss_diff@{s}"] = diff
        c[f"repeat_prediction_flips@{s}"] = sum(x != y for x, y in zip(pred(d, s), pred(rep, s)))
    c["identical_input_zero_difference@0"] = c["repeat_max_abs_loss_diff@0"] == 0.0
    ok &= c["identical_input_zero_difference@0"]
    swaps = [r for r in res.values() if r["task"] == t and r["meta"]["arm"] == "cand"]
    c["swaps_change_one_position"] = all(
        sum(x != y for x, y in zip(r["demo_pool_ids"], d["demo_pool_ids"])) == 1
        and r["demo_pool_ids"][r["meta"]["position"]] == r["meta"]["new_id"] for r in swaps)
    c["swap_changes_step0_scores"] = all(r["checkpoints"]["0"]["loss"] != d["checkpoints"]["0"]["loss"] for r in swaps)
    c["n_questions"], c["dropped"] = d["n_questions"], d["dropped"]
    ok &= c["swaps_change_one_position"] and c["swap_changes_step0_scores"]
    h = json.load(open(out / "raw_hist" / f"swhist_{t}_D_s1000.json"))
    r2 = json.load(open(a.round2 / "raw" / f"r2_{t}_D_s1000_orig.json"))
    assert [q["qid"] for q in h["questions"]] == [q["test_id"] for q in r2["questions"]]
    for s in (0, 50):
        x, y = h["checkpoints"][str(s)]["loss"], r2["checkpoints"][str(s)]["legacy_loss"]
        c[f"history_max_abs_loss_diff@{s}"] = max(abs(p - q) for u, v in zip(x, y) for p, q in zip(u, v))
        c[f"history_prediction_flips@{s}"] = [sum(int(np.argmin(u)) != int(np.argmin(v)) for u, v in zip(x, y)), len(x)]
        c[f"history_accuracy@{s}"] = [h["checkpoints"][str(s)]["accuracy"]["T"], r2["checkpoints"][str(s)]["accuracy"]]
    c["history_step0_identical"] = c["history_max_abs_loss_diff@0"] == 0.0
    ok &= c["history_step0_identical"] and c["history_prediction_flips@50"][0] <= 0.05 * c["history_prediction_flips@50"][1]
    chk[t] = c
roles = set()
for p in glob.glob(str(out / "raw_dev" / "*.json")):
    r = json.load(open(p))
    roles |= {q["role"] for q in r["questions"]}
    assert all(isinstance(q["qid"], str) and q["qid"][0] in "QV" for q in r["questions"]), p
chk["dev_outputs_roles"] = sorted(roles)
chk["no_test_record_in_dev_outputs"] = roles <= {"Q", "V"}
ok &= chk["no_test_record_in_dev_outputs"]
chk["pass"] = bool(ok)
os.makedirs(out / "checks", exist_ok=True)
json.dump(chk, open(out / "checks" / "smoke_check.json", "w"), indent=1)
print(json.dumps(chk, indent=1))
raise SystemExit(0 if ok else 1)
