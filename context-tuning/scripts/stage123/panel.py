"""Rebuild fixed BBH and NLP-LR support pools and check the original job manifests."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CT = HERE.parents[1]
ROOT = CT.parent
RESULTS = ROOT / "results"
KIT = RESULTS / "ctkv_bbh_k_only_half_delta_quick/kit"
BBH_DATA = RESULTS / "ctkv_bbh27_head_selection/data/bbh"
sys.path[:0] = [str(KIT), str(CT / "refinement"), str(CT)]
from bbh_eval.prepare_benchmark_splits import benchmark_rows
from bbh_eval.run_llama_icl import MODEL, MODEL_REV
from refine import Selector

BOOL = "boolean_expressions"
SUITES = ("bbh", "nlplr")
# Every task has five cells but requires only three trajectories per seed.
ARMS = {"AF": ("A", 1.0), "DF": ("D", 1.0), "DP": ("D", 0.5)}
CELLS = ("baseline", "s1", "s12", "s13", "s123")
STEPS = {"bbh": (8, 16), "nlplr": (50, 200)}
READS = {"AF": ("baseline",), "DF": ("s13", "s1"), "DP": ("s123", "s12")}
SMOKE = {"bbh": [BOOL, "penguins_in_a_table"], "nlplr": ["financial_phrasebank", "ai2_arc"]}
MODELS = {"bbh": MODEL, "nlplr": "openai-community/gpt2-large"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def lines(name):
    return [json.loads(s) for s in (RESULTS / name).read_text().splitlines() if s.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(data, arm, seed):
    pool = data["pool"]
    if arm == "D":
        ids = Selector(pool, data["kind"]).select(data["shots"], seed, candidates=32)["arms"]["D"]["ids"]
    else:
        # Reproduce arm A's draw and display orders without charging it for D's feature extraction.
        def order(stream):
            return lambda i: hashlib.sha256(json.dumps([seed, stream, i]).encode()).digest()
        draw = sorted([r["id"] for r in pool], key=order("draw"))[:data["shots"]]
        ids = sorted(draw, key=order("display"))
    return list(map(int, ids))


def bbh_tasks():
    manifest = json.loads((KIT / "data/manifest.json").read_text())["tasks"]
    out = {}
    for task, cfg in manifest.items():
        rows = benchmark_rows(task, BBH_DATA)
        support, test = cfg["support_pool_ids"], cfg["test_ids"]
        require(len(set(support)) == 50 and not set(test) & set(support)
                and len(set(test)) == len(test), task)
        require(not {rows[i]["input"] for i in support} & {rows[i]["input"] for i in test},
                "Overlapping question text: " + task)
        spec = (cfg["task_prompt"], cfg["answer_format"], cfg["generation_length"])
        pool = [dict(id=str(i), input=rows[i]["input"], output=rows[i]["target"]) for i in support]
        # Never stratify local answer letters, numeric strings or generated sequences.
        kind = "classification" if task in {BOOL, "causal_judgement", "formal_fallacies",
                                            "navigate", "sports_understanding", "web_of_lies"} else "open"
        out[task] = dict(kind=kind, shots=10, pool=pool, rows=rows, test=test, spec=spec,
                         seeds=list(range(1000, 1020 if task == BOOL else 1003)), family="bbh")
    require(len(out) == 27 and sum(len(d["test"]) for d in out.values()) == 5157, "BBH coverage")
    return out


def nlp_tasks():
    common = json.loads((RESULTS / "ctkv_refinement/common_test_ids.json").read_text())
    pools = {task: {} for task in common}
    for job in lines("ctkv_accuracy_study/nlp_lr/e0/jobs_e0.jsonl"):
        for row in job["demos"]:
            i = row["pool_id"]
            if i is not None and job["task"] in common:
                prev = pools[job["task"]].setdefault(i, row)
                require(all(prev[k] == row[k] for k in ("input","options","output")), "Pool ID drift")
    out = {}
    for task, cfg in common.items():
        kind = {"clf": "classification", "mc": "local_choice"}[cfg["family"]]
        items = pools[task]
        test = cfg["common_ids"]
        require(len(test) == len(set(test)) == cfg["n_common"] and min(test) >= 0
                and max(test) < cfg["n_test_file"], task)
        out[task] = dict(kind=kind, shots=16, pool=[dict(r, id=str(i)) for i,r in items.items()],
                         rows=items, test=test, seeds=list(range(1000,1010)), family=cfg["family"],
                         test_count=cfg["n_test_file"])
    require(len(out) == 21 and sum(len(d["test"]) for d in out.values()) == 10096, "NLP-LR coverage")
    return out


def plan(suite):
    tasks = bbh_tasks() if suite == "bbh" else nlp_tasks()
    frozen = {(r["task"], r["arm"], r["seed"]): r["ids"] for r in lines("ctkv_refinement/selection.jsonl")}
    if suite == "bbh":
        original = {r["id"]: r for r in lines("ctkv_refinement/raw_bbh/jobs_bbh.jsonl")}
        pruned = {j["meta"]["seed"]: j for file in ("jobs_bbh_dev", "jobs_bbh")
                  for j in lines("ctkv_stage2/" + file + ".jsonl") if j["meta"]["variant"] == "prune50"}
        dense = {j["meta"]["seed"]: j for j in lines("ctkv_stage3_round1/jobs_bbh.jsonl")}
    else:
        original = {r["id"]: r for r in lines("ctkv_refinement/nlplr_jobs.jsonl")}
    jobs = []
    for task, d in tasks.items():
        for seed in d["seeds"]:
            chosen = {arm: select(d, arm, seed) for arm in ("A", "D")}
            for arm, ids in chosen.items():
                require(len(ids) == len(set(ids)) == d["shots"], f"{task} {seed} {arm}")
                if suite == "bbh":
                    if task != BOOL:
                        continue
                    j = original[f"generic_bbh_{arm}_s{seed}"]
                    require(j["eval_ids"] == d["test"] and ids == [x["id"] for x in j["demos"]], j["id"])
                    if arm == "D":
                        for ref in (pruned[seed], dense[seed]):
                            require(ref["demos"] == j["demos"] and ref["eval_ids"] == d["test"], "Input drift")
                        require(pruned[seed]["adapt"] == {"mode":"prune", "r":0.5}, "Budget drift")
                else:
                    j = original[f"generic_{task}_{arm}_s{seed}"]
                    require(ids == [x["pool_id"] for x in j["demos"]], j["id"])
                    require(all(x[k] == d["rows"][i][k] for i,x in zip(ids,j["demos"])
                                for k in ("input","output","options")), "NLP-LR text drift")
                require(frozen[task, arm, seed] == ids, "Selection drift: " + task)
            order = list(ARMS)
            i = (seed - 1000) % 3
            for tag in order[i:] + order[:i]:
                arm, budget = ARMS[tag]
                jobs.append(dict(suite=suite, task=task, tag=tag, seed=seed, arm=arm, budget=budget,
                                 ids=chosen[arm], id=f"{task}_{seed}_{tag}"))
    # Smoke first, then a complete single-seed panel, then additional paired replications.
    jobs.sort(key=lambda j: (j["seed"], j["task"] not in SMOKE[suite], j["task"]))
    require(len(jobs) == len({j["id"] for j in jobs}) == (294 if suite=="bbh" else 630), "Job count drift")
    return tasks, jobs
