"""Aggregate a complete three-baseline MMLU reproduction run."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from mmlu_data import digest
from mmlu_parity import winner
from run_mmlu import write_json
from run_mmlu_reproduction import BASELINES, MODE


def aggregate(output):
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    if run.get("mode") != MODE:
        raise ValueError("Expected a Table 1-style MMLU reproduction run")
    tasks, seeds = run["settings"]["tasks"], run["settings"]["seeds"]
    scope = {(job["task"], job["seed"]): job["manifest_sha256"] for job in run.get("job_scope", run.get("validation_scope", []))}
    if set(scope) != {(task, seed) for task in tasks for seed in seeds}:
        raise ValueError("Run scope does not cover the configured tasks and seeds")
    by_task = {name: {} for name in BASELINES}
    cost_fields = ("kv_construction_seconds", "optimization_seconds", "adaptation_seconds",
                   "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes",
                   "adaptation_peak_gpu_allocated_bytes", "adaptation_peak_gpu_reserved_bytes")
    costs = []
    run_sha = digest(run)
    for task in tasks:
        evaluation = json.loads((output / task / "evaluation.json").read_text(encoding="utf-8"))
        for seed in seeds:
            folder = output / task / str(seed)
            manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
            if (result["run_sha256"] != run_sha or result["manifest_sha256"] != scope[task, seed]
                    or digest(manifest) != scope[task, seed]
                    or manifest["eval_ids"] != evaluation["eval_ids"]
                    or manifest["eval_sha256"] != evaluation["eval_sha256"]
                    or set(result["baselines"]) != set(BASELINES)):
                raise ValueError(f"Mismatched result or manifest: {folder}")
            costs.append({field: result[field] for field in cost_fields})
            gold = [r["answer"] for r in result["baselines"]["zero_shot"]["predictions"]]
            for name in BASELINES:
                baseline = result["baselines"][name]
                rows = baseline["predictions"]
                if ([r["id"] for r in rows] != evaluation["eval_ids"] or not rows
                        or [r["answer"] for r in rows] != gold
                        or any(len(r["candidate_nll"]) != 4 or not all(map(math.isfinite, r["candidate_nll"]))
                               or r["prediction"] != winner(r["candidate_nll"])
                               for r in rows)):
                    raise ValueError(f"Invalid predictions: {folder}, {name}")
                accuracy = mean(r["prediction"] == r["answer"] for r in rows)
                if not math.isclose(accuracy, baseline["accuracy"], rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f"Accuracy differs from predictions: {folder}, {name}")
                by_task[name].setdefault(task, {})[str(seed)] = 100 * accuracy

    def spread(values):
        return stdev(values) if len(values) > 1 else None

    baselines = {}
    for name, table in by_task.items():
        values_by_seed = {str(seed): mean(table[task][str(seed)] for task in tasks) for seed in seeds}
        values = list(values_by_seed.values())
        baselines[name] = dict(mean_accuracy_percent=mean(values), sample_sd_percentage_points=spread(values),
                               seed_accuracy_percent=values_by_seed,
                               tasks={task: dict(seed_accuracy_percent=cell,
                                                 mean_accuracy_percent=mean(cell.values()),
                                                 sample_sd_percentage_points=spread(list(cell.values())))
                                      for task, cell in table.items()})
    return dict(run_sha256=run_sha, task_count=len(tasks), seed_count=len(seeds), jobs=len(costs),
                aggregation="equal task weight per seed, then equal seed weight and sample SD (ddof=1)",
                fp32_validation=run.get("fp32_validation", {"status": "passed"}), baselines=baselines,
                cost={field: dict(mean=mean(row[field] for row in costs),
                                  maximum=max(row[field] for row in costs)) for field in cost_fields})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    path = args.output_dir / "summary.json"
    write_json(path, aggregate(args.output_dir))
    print(path)
