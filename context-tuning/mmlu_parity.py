"""Shared correctness and numerical parity reporting for MMLU."""
import math


def winner(losses):
    return min(range(len(losses)), key=losses.__getitem__)


def summarize(test, candidates, direct, cached, settings):
    if not test or len({len(test), len(candidates), len(direct), len(cached)}) != 1:
        raise ValueError("Expected paired scores and candidates for every question")
    atol, rtol = settings["parity_atol"], settings["parity_rtol"]
    rows = []
    for question, parts, d, c in zip(test, candidates, direct, cached):
        if len(d) != 4 or len(c) != 4 or len(parts) != 4 or not all(map(math.isfinite, d + c)):
            raise ValueError(f"Expected four finite scores for {question['id']}")
        errors = [abs(a - b) for a, b in zip(d, c)]
        limits = [atol + rtol * abs(value) for value in d]
        direct_pred, cached_pred = winner(d), winner(c)
        ordered = sorted(d)
        rows.append(dict(
            id=question["id"], gold=question["answer"], direct_nll=d, cached_nll=c,
            absolute_nll_difference=errors, tolerance=limits,
            outside_tolerance=[i for i, (error, limit) in enumerate(zip(errors, limits)) if error > limit],
            answer_token_counts=[end - start for _, start, end in parts],
            direct_prediction=direct_pred, cached_prediction=cached_pred,
            direct_margin=ordered[1] - ordered[0],
            disagreement_exceeds_tie_tolerance=(
                direct_pred != cached_pred
                and d[cached_pred] - d[direct_pred] > limits[direct_pred] + limits[cached_pred]
            ),
        ))
    errors = sorted(error for row in rows for error in row["absolute_nll_difference"])

    def percentile(q):
        index = q * (len(errors) - 1)
        lower = math.floor(index)
        return errors[lower] + (index - lower) * (errors[math.ceil(index)] - errors[lower])

    mismatches = [r["id"] for r in rows if r["direct_prediction"] != r["cached_prediction"]]
    stats = dict(
        questions=len(rows), candidates=len(errors), atol=atol, rtol=rtol,
        absolute_nll_difference=dict(mean=math.fsum(errors) / len(errors),
                                     median=percentile(0.5), p90=percentile(0.90),
                                     p95=percentile(0.95), p99=percentile(0.99), maximum=errors[-1]),
        candidates_outside_tolerance=sum(len(row["outside_tolerance"]) for row in rows),
        prediction_agreement=1 - len(mismatches) / len(rows),
        prediction_mismatch_question_ids=mismatches,
        direct_accuracy=sum(r["direct_prediction"] == r["gold"] for r in rows) / len(rows),
        cached_accuracy=sum(r["cached_prediction"] == r["gold"] for r in rows) / len(rows),
    )
    return stats, rows


def validate_policy(policy):
    for key in ("atol", "rtol"):
        value = policy.get(key)
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 0):
            raise ValueError(f"FP32 {key} must be finite and nonnegative")
    if not isinstance(policy.get("basis"), str) or not policy["basis"].strip():
        raise ValueError("Record independent justification for the FP32 thresholds")
    if not policy["atol"] and not policy["rtol"]:
        raise ValueError("FP32 parity policy must allow nonzero roundoff")
    return {key: policy[key] for key in ("atol", "rtol", "basis")}


def correctness_plan(jobs, batch_size):
    """One job: all questions. Larger scopes: prefix strata per seed and original batch strata."""
    by_seed = {}
    for job in jobs:
        by_seed.setdefault(job["seed"], []).append(job)
    selected = {}
    for group in by_seed.values():
        ordered = sorted(group, key=lambda item: (item["prefix_tokens"], item["task"]))
        for job in (ordered[0], ordered[len(ordered) // 2], ordered[-1]):
            batches = job["batches"]
            if len(jobs) == 1:
                chosen = batches
            else:
                chosen = [
                    min(batches, key=lambda b: (b["max_query_tokens"], b["begin"])),
                    max(batches, key=lambda b: (b["max_query_tokens"], -b["begin"])),
                    max(batches, key=lambda b: (b["padded_tokens"], -b["begin"])),
                ]
            for batch in chosen:
                selected[job["task"], job["seed"], batch["begin"]] = dict(
                    batch, task=job["task"], seed=job["seed"], prefix_tokens=job["prefix_tokens"])
    return {"design": "prefix-min-median-max-per-seed__short-long-max-padding-v1",
            "question_batch_size": batch_size, "cases": list(selected.values())}


def require_calibration(artifact, contract):
    observed = artifact.get("contract", {})
    if artifact.get("status") != "calibration":
        raise ValueError("FP32 calibration artifact did not complete")
    if observed.get("validation_plan", {}).get("question_batch_size") != contract["validation_plan"]["question_batch_size"]:
        raise ValueError("FP32 batch size differs from calibration")
    keys = ("version", "model", "model_revision", "dataset", "dataset_revision",
            "implementation_sha256", "environment", "precision", "backend", "tf32_matmul", "tf32_cudnn")
    if any(key not in observed or observed[key] != contract[key] for key in keys):
        raise ValueError("FP32 calibration provenance differs from the requested validation")
    cases = observed["validation_plan"].get("cases", [])
    records = artifact.get("results", [])
    if not cases or cases != [record.get("case") for record in records]:
        raise ValueError("FP32 calibration artifact is incomplete")


def require_correctness(artifact, contract):
    if artifact.get("contract") != contract:
        raise ValueError("FP32 correctness artifact scope, inputs, implementation, environment or policy differs")
    cases = contract["validation_plan"]["cases"]
    records = artifact.get("results", [])
    if artifact.get("status") != "passed" or not cases or len(records) != len(cases):
        raise ValueError("FP32 correctness gate did not pass or report is incomplete")
    policy = contract["policy"]
    for case, record in zip(cases, records):
        rows = record.get("rows", [])
        if record.get("case") != case or [row["id"] for row in rows] != case["question_ids"]:
            raise ValueError("FP32 correctness report has mismatched validation cases")
        if ([row["gold"] for row in rows] != case["gold"]
                or [row["answer_token_counts"] for row in rows] != case["answer_token_counts"]):
            raise ValueError("FP32 correctness report has mismatched scoring inputs")
        stats, checked = summarize(
            [{"id": row["id"], "answer": row["gold"]} for row in rows],
            [[([], 0, count) for count in row["answer_token_counts"]] for row in rows],
            [row["direct_nll"] for row in rows], [row["cached_nll"] for row in rows],
            {"parity_atol": policy["atol"], "parity_rtol": policy["rtol"]},
        )
        if (stats != record.get("summary") or stats["candidates_outside_tolerance"]
                or any(row["disagreement_exceeds_tie_tolerance"] for row in checked)):
            raise ValueError("FP32 correctness gate has candidate or prediction failures")


def paired_changes(reference, tuned):
    counts = dict(improved=0, regressed=0, changed_both_wrong=0, unchanged=0)
    changes = []
    if len(reference["predictions"]) != len(tuned["predictions"]):
        raise ValueError("Paired baseline counts differ")
    for a, b in zip(reference["predictions"], tuned["predictions"]):
        if (a["id"], a["answer"]) != (b["id"], b["answer"]):
            raise ValueError("Paired baseline inputs differ")
        if a["prediction"] == b["prediction"]:
            counts["unchanged"] += 1
        else:
            direction = ("improved" if b["prediction"] == b["answer"] else
                         "regressed" if a["prediction"] == a["answer"] else "changed_both_wrong")
            counts[direction] += 1
            changes.append(dict(id=a["id"], gold=a["answer"], before=a["prediction"],
                                after=b["prediction"], direction=direction))
    return dict(accuracy_improvement_percentage_points=100 * (tuned["accuracy"] - reference["accuracy"]),
                counts=counts, changes=changes)
