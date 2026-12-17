"""Run the frozen five-condition panel from the repo root. See CTKV_Stage123_End_to_End.md."""
import argparse
from contextlib import ExitStack
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import subprocess
import traceback

from panel import CT, HERE, KIT, ROOT, RESULTS, MODELS, READS, SMOKE, STEPS, SUITES, plan, require, sha
from bbh_eval.prepare_splits import write_atomically
import worker

TIMINGS = ("select_s", "encode_s", "adapt_s", "ready_s", "eval_s")
EXPECTED = {"bbh": (294, 490, 94355), "nlplr": (630, 1050, 504800)}


def dump(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False) + "\n").encode()


def freeze(path, obj):
    raw = dump(obj)
    if path.exists():
        require(path.read_bytes() == raw, f"{path} changed. Keep the original run and choose another --out.")
    else:
        write_atomically(path, raw)
    return hashlib.sha256(raw).hexdigest()


def prepare(suite, folder):
    tasks, jobs = plan(suite)
    sources = [HERE / f for f in ("panel.py", "run.py", "backends.py")] + [CT / "refinement/refine.py"]
    if suite == "bbh":
        sources += [KIT / "worker.py", KIT / "data/manifest.json", *(KIT / "bbh_eval").glob("*.py")]
    else:
        sources += [CT / f for f in ("stage2_nlplr.py", "study_nlplr.py", "data_utils.py", "train.py")]
    counts = (len(jobs), sum(len(READS[j["tag"]]) for j in jobs),
              sum(len(READS[j["tag"]])*len(tasks[j["task"]]["test"]) for j in jobs))
    require(counts == EXPECTED[suite], "Unexpected counts")
    print(f"{suite}: {len(tasks)} tasks, {counts[0]} fits, {counts[1]} endpoints, {counts[2]} predictions",
          flush=True)
    manifest = dict(model=MODELS[suite], steps=STEPS[suite], reads=READS, jobs=jobs, counts=counts,
                    sources={str(p.relative_to(ROOT)): sha(p) for p in sources},
                    tests={t: d["test"] for t,d in tasks.items()},
                    pools={t: hashlib.sha256(dump(d["pool"])).hexdigest() for t,d in tasks.items()})
    key = freeze(folder / "plan.json", manifest)
    revision = folder / "git_revision.txt"
    if not revision.exists():
        git = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True)
        if git.returncode == 0:
            write_atomically(revision, git.stdout)
    return tasks, jobs, key


def validate(record, job, key, env, task):
    require(record["job"] == job and record["protocol"] == key and record["environment"] == env,
            "Record does not match plan or environment")
    fit = record["fit"]
    cells = record["cells"]
    names = READS[job["tag"]]
    early, total = STEPS[job["suite"]]
    require(set(cells) == set(names), "Missing checkpoint")
    require(len(fit["loss_per_step"]) == total and all(map(math.isfinite, fit["loss_per_step"])), "Bad loss")
    n, keep = fit["n_demo_tokens"], fit["retained_demo_indices"]
    require(len(keep) == max(1, int(n*job["budget"])) and keep == sorted(set(keep))
            and min(keep) >= 0 and max(keep) < n, "Bad retained indices")
    for name, cell in cells.items():
        require(cell["step"] == (early if name in ("s13","s123") else total), "Wrong step")
        require(cell["cache_mib"]*2**20 == fit["retained_cache_bytes"] > 0, "Cache byte mismatch")
        require(all(0 < cell[k] < math.inf for k in TIMINGS) and
                math.isclose(cell["ready_s"], sum(cell[k] for k in TIMINGS[:3])), "Bad timing")
        rows = cell["rows"]
        require([r["row_id"] for r in rows] == task["test"], "Wrong test set or order")
        for r in rows:
            if job["suite"] == "bbh":
                ex = task["rows"][r["row_id"]]
                score = worker.score(job["task"], ex["input"], r["raw_generated_text"], ex["target"])
                require(r["gold"] == ex["target"] and
                        score == (r["prediction"], r["valid_format"], r["exact_match"]), "Scoring drift")
            else:
                require(r["exact_match"] == (r["gold"] == r["prediction"])
                        and r["option_losses"] and all(map(math.isfinite,r["option_losses"])), "Bad option score")
    if len(names) == 2:
        require(cells[names[0]]["adapt_s"] < cells[names[1]]["adapt_s"], "Invalid checkpoint time")


def phase(j):
    if j["seed"] != 1000:
        return 2
    return 0 if j["task"] in SMOKE[j["suite"]] else 1


def run_phase(folder, suite, bundle, stage):
    tasks, jobs, key = bundle
    def paths(job):
        return folder / "raw" / (job["id"] + ".json")

    pending = []
    for j in jobs:
        if phase(j) != stage:
            continue
        path = paths(j)
        if path.exists():
            try:
                validate(json.loads(path.read_bytes()), j, key, sha(folder / "environment.json"), tasks[j["task"]])
                continue
            except (KeyError, ValueError, TypeError, IndexError) as error:
                print(f"Recomputing invalid {path.name}: {error}", flush=True)
                backup = folder / "invalid" / (j["id"] + "-" + sha(path)[:12] + ".json")
                backup.parent.mkdir(parents=True, exist_ok=True)
                path.replace(backup)
        pending.append(j)
    if not pending:
        return
    import backends
    inputs = {}
    if suite == "nlplr":
        for t in tasks:
            p = CT / f"metaicl-data/data/{t}/{t}_16_87_test.jsonl"
            require(p.is_file(), f"Missing {p}. Prepare MetaICL test data before launching NLP-LR.")
            inputs[t] = sha(p)
    model, tok, info = backends.load(suite)
    env = freeze(folder / "environment.json", dict(info, test_sha256=inputs))
    run = getattr(backends, suite)
    warm = next(j for j in jobs if phase(j) == 0 and j["tag"] == "DP")
    run(warm, tasks[warm["task"]], model, tok, warmup=True)
    for i, j in enumerate(pending, 1):
        print(f"[{suite} phase {stage} {i}/{len(pending)}] {j['id']}", flush=True)
        path = paths(j)
        log = folder / "errors" / (j["id"] + ".txt")
        try:
            task = tasks[j["task"]]
            result = run(j, task, model, tok)
            result.update(job=j, protocol=key, environment=env)
            validate(result, j, key, env, task)
            write_atomically(path, dump(result))
            log.unlink(missing_ok=True)
        except Exception:
            write_atomically(log, traceback.format_exc().encode())
            traceback.print_exc()
            model.eval()
        if not path.exists():
            gc.collect()
            sys.modules["torch"].cuda.empty_cache()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["plan", "smoke", "first", "all", "report"])
    p.add_argument("--suite", choices=[*SUITES, "both"], default="both")
    p.add_argument("--out", type=Path, default=RESULTS / "ctkv_stage123")
    args = p.parse_args()
    out = args.out.resolve()
    os.chdir(CT)
    suites = SUITES if args.suite == "both" else [args.suite]
    with ExitStack() as locks:
        bundles = {}
        for s in suites:
            folder = out / s
            folder.mkdir(parents=True, exist_ok=True)
            lock = locks.enter_context((folder / ".lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            bundles[s] = prepare(s, folder)
        if args.mode == "plan":
            return 0
        from analyze import report
        limit = {"smoke": 0, "first": 1, "all": 2, "report": 2}[args.mode]
        blocked = set()
        for stage in range(limit+1 if args.mode != "report" else 0):
            for s in suites:
                if s in blocked:
                    continue
                log = out / s / "setup_error.txt"
                try:
                    run_phase(out / s, s, bundles[s], stage)
                    log.unlink(missing_ok=True)
                    if stage == 0:
                        _, jobs, _ = bundles[s]
                        if not any(all((out / s / "raw" / (j["id"]+".json")).exists()
                                       for j in jobs if phase(j) == 0 and j["task"] == t)
                                   for t in SMOKE[s]):
                            raise RuntimeError("No complete smoke task. See errors/ before scaling up.")
                except Exception:
                    write_atomically(log, traceback.format_exc().encode())
                    traceback.print_exc()
                    blocked.add(s)
                gc.collect()
                if "torch" in sys.modules:
                    sys.modules["torch"].cuda.empty_cache()
        headers, details = [], []
        ok = not blocked
        for s in suites:
            header, detail, done = report(out / s, s, bundles[s], validate)
            headers.append(header)
            details.append(detail)
            ok &= all(j["id"] in done for j in bundles[s][1] if phase(j) <= limit)
        title = "REPORT.md" if args.suite == "both" else f"REPORT_{args.suite}.md"
        write_atomically(out / title, ("# CT-KV Stage 1 + 2 + 3\n\n" + "\n\n".join(headers+details)+"\n").encode())
        print(out / title)
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
