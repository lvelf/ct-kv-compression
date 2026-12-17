"""BBH thin entry for the generic demonstration-refinement guideline (CTKV_Demonstration_Refinement_Guideline §3).

Reads the frozen selection.jsonl (family=bbh rows), validates them against the archived manifest and source data,
and writes runner jobs. Each job is one CT-KV trajectory evaluated at step 0 (= ICL with the untouched cache) and
step 16 (Full CT-KV, budget 1.0) on the same 200 test IDs. The old rerun_worker stays untouched.

Also writes the smoke job: historical seed 0, original order, first 10 manifest demos (history: ICL 173, Full 163).
Usage (from experiments/): python -m ctkv_study.refine_jobs SELECTION.jsonl OUT_DIR
"""
import hashlib, json, os, sys

from ctkv_study.common import KIT_SOURCE, load_manifest, load_rows

TASK = "boolean_expressions"


def main(selection, out_dir):
    m = load_manifest()
    cfg = m["tasks"][TASK]
    src = os.path.join(KIT_SOURCE, "data", "bbh", f"{TASK}.json")
    sha = hashlib.sha256(open(src, "rb").read()).hexdigest()
    assert sha == cfg["sha256"], ("source data hash mismatch", sha)
    rows = load_rows(TASK)
    support, test = cfg["support_pool_ids"], list(cfg["test_ids"])
    assert len(set(support)) == 50 and len(set(test)) == 200 and not set(support) & set(test)
    test_texts = {rows[i]["input"] for i in test}

    plans = [json.loads(l) for l in open(selection)]
    plans = [p for p in plans if p["family"] == "bbh"]
    assert len(plans) == 80, len(plans)
    jobs = []

    def job(jid, ids, meta):
        assert len(ids) == 10 == len(set(ids)) and set(ids) <= set(support), (jid, ids)
        assert not {rows[i]["input"] for i in ids} & test_texts, jid
        return dict(id=jid, out=os.path.join(out_dir, f"{jid}.json"), task=TASK,
                    demos=[dict(id=i, input=rows[i]["input"], target=rows[i]["target"]) for i in ids],
                    loss="raw", steps=16, checkpoints=[0, 16], eval_ids=test, optimizer_seed=0, microbatch=2,
                    meta=meta)

    hist = list(cfg["seeds"]["0"]["demo_ids"][:10])
    jobs.append(job("smoke_hist_s0", hist, dict(arm="history", seed=0, note="history ICL 173/200, Full 163/200")))
    for p in sorted(plans, key=lambda p: (p["seed"], p["arm"])):
        jobs.append(job(f"generic_bbh_{p['arm']}_s{p['seed']}", p["ids"],
                        dict(arm=p["arm"], seed=p["seed"], label_counts=p["label_counts"], label_tv=p["label_tv"],
                             feature_distance=p["feature_distance"])))
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "jobs_bbh.jsonl")
    content = "".join(json.dumps(j, sort_keys=True) + "\n" for j in jobs)
    open(path, "w").write(content)
    print(len(jobs), "jobs ->", path, hashlib.sha256(content.encode()).hexdigest())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
