"""Audit the 11/30 paired TTT repair without a GPU or changes to the original runs."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path


ORIGINAL_SOURCE = "d2588ec27367f08e5049d1c934a5b469c5f714c0794399e453f2bf984af2643a"
PROTOCOL = (
    "model_id", "revision", "dataset_revision", "dataset_sha256", "task_spec_sha256",
    "prompt_source", "prompt_protocol", "prompt_prefix_sha256", "n_instruction_tokens",
    "n_demo_tokens", "max_new_tokens", "max_positions", "ttt_optimizer_seed", "ttt_rank",
    "ttt_alpha", "ttt_lr", "ttt_effective_batch", "ttt_microbatch", "ttt_targets",
    "ttt_trainable_numel", "dtype",
)


def require(ok, error):
    if not ok:
        raise ValueError(error)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def load(path):
    return json.loads(path.read_bytes())


def audit_endpoint(directory, job, fingerprint, verify_predictions):
    path = directory / "metrics.json"
    m = load(path)
    require(m["status"] == "complete" and m["source_sha256"] == ORIGINAL_SOURCE
            and m["job_sha256"] == fingerprint(job) and all(m.get(k) == v for k, v in job.items()),
            f"Job, code, split or completion mismatch: {path}")
    require(m["steps_run"] == m["selected_step"] == job["updates"],
            f"Wrong CT step count: {path}")
    require(sha256(m["ttt_fingerprint"]) and len(m["ttt_losses"]) == job["ttt_steps"]
            and all(math.isfinite(x) for x in m["ttt_losses"]), f"Invalid TTT trace: {path}")
    for key in ("ttt_seconds", "ct_seconds", "adaptation_seconds"):
        require(math.isfinite(m[key]) and m[key] >= 0, f"Invalid {key}: {path}")
    require(math.isclose(m["adaptation_seconds"], m["ttt_seconds"] + m["ct_seconds"]),
            f"Adaptation time accounting differs: {path}")
    predictions = verify_predictions(directory / "predictions.jsonl", m["predictions_sha256"],
                                     job, set(job["test_ids"]))
    require(list(predictions) == job["test_ids"] and m["n_scored"] == len(predictions) == 200,
            f"Wrong test IDs, order or number of predictions: {path}")
    n_correct = sum(correct for _, correct in predictions.values())
    require(n_correct == m["n_correct"] and math.isclose(m["accuracy"], n_correct / 200, abs_tol=1e-8),
            f"Recorded accuracy differs from strict rescoring: {path}")
    return m, predictions


def pair_name(key):
    task, seed, shots, steps = key
    return f"{task}-s{seed}-k{shots}-ttt{steps}"


def validate_repair(directory, key, jobs, original_arms, repair_hash, read_endpoint):
    name = pair_name(key)
    meta = load(directory / "pair.json")
    require(meta["pair_id"] == name and meta["job_ids"] == [jobs[u]["id"] for u in (0, 8)]
            and meta["ttt_fit_count"] == 1 and meta["smoke"] is False
            and meta["ttt_steps"] == key[3] and meta["ct_steps"] == [0, 8]
            and meta["original_sampled_fingerprints"] == [original_arms[u][0]["ttt_fingerprint"] for u in (0, 8)]
            and meta["original_source_sha256"] == ORIGINAL_SOURCE
            and meta["repair_source_sha256"] == repair_hash, f"Invalid pair provenance: {name}")
    adapter_digest = meta["adapter_sha256"]
    require(sha256(adapter_digest) and meta["adapter_checkpoints"] == {
        which: adapter_digest for which in ("before_ct0", "after_ct0", "after_ct8")
    }, f"Shared full adapter digest differs before or after CT: {name}")
    arms = {}
    for u in (0, 8):
        arms[u] = read_endpoint(directory / jobs[u]["id"], jobs[u])
        m = arms[u][0]
        old = original_arms[u][0]
        require(all(m[field] == old[field] for field in PROTOCOL),
                f"Repaired arm changed protocol in {jobs[u]['id']}")
        require(m["pair_id"] == name and m["paired_adapter_sha256"] == adapter_digest
                and m["repair_source_sha256"] == repair_hash, f"Shared adapter provenance mismatch: {name}")
    m0, m8 = arms[0][0], arms[8][0]
    require(all(m0[field] == m8[field] for field in ("ttt_fingerprint", "ttt_losses", "ttt_seconds")),
            f"TTT fit evidence changed between branches: {name}")
    require(meta["sampled_adapter_fingerprint"] == m0["ttt_fingerprint"]
            and meta["ttt_seconds_shared"] == m0["ttt_seconds"], f"Pair and arm TTT traces differ: {name}")
    return arms, adapter_digest


def pair_row(key, arms, original_arms, adapter_digest):
    m0, p0 = arms[0]
    m8, p8 = arms[8]
    fixed = sum(p8[i][1] and not p0[i][1] for i in p0)
    broken = sum(p0[i][1] and not p8[i][1] for i in p0)
    task, seed, shots, steps = key
    return dict(task=task, shots=shots, ttt_steps=steps, demo_seed=seed,
                evidence="repair_shared_full_adapter" if adapter_digest else "original_matching_sampled_fingerprints",
                ct0_job=m0["id"], ct8_job=m8["id"], n_test=len(p0), n_correct_ct0=m0["n_correct"],
                n_correct_ct8=m8["n_correct"], accuracy_ct0_pct=100*m0["accuracy"],
                accuracy_ct8_pct=100*m8["accuracy"], accuracy_delta_pp=100*(fixed-broken)/len(p0),
                corrected=fixed, newly_wrong=broken, adaptation_ct0_s=m0["adaptation_seconds"],
                adaptation_ct8_s=m8["adaptation_seconds"],
                extra_adaptation_s=m8["adaptation_seconds"]-m0["adaptation_seconds"],
                gpu_ct0=m0["gpu"], gpu_ct8=m8["gpu"], prompt_prefix_sha256=m0["prompt_prefix_sha256"],
                sampled_adapter_sha256=m0["ttt_fingerprint"], full_adapter_sha256=adapter_digest,
                original_ct0_sampled_adapter_sha256=original_arms[0][0]["ttt_fingerprint"],
                original_ct8_sampled_adapter_sha256=original_arms[8][0]["ttt_fingerprint"],
                ct0_predictions_sha256=m0["predictions_sha256"], ct8_predictions_sha256=m8["predictions_sha256"])


def as_csv(rows):
    out = io.StringIO(newline="")
    w = csv.DictWriter(out, fieldnames=list(rows[0]))
    w.writeheader()
    for row in rows:
        w.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()})
    return out.getvalue().encode()


def publish(directory, name, raw):
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as handle:
        temp = Path(handle.name)
        try:
            handle.write(raw)
            handle.flush()
            os.replace(temp, directory / name)
        finally:
            temp.unlink(missing_ok=True)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["task"], row["shots"], row["ttt_steps"]].append(row)
    require(len(groups) == 18, "Missing task, shot count or TTT budget.")
    summary = []
    for (task, shots, steps), seeds in sorted(groups.items()):
        require(sorted(r["demo_seed"] for r in seeds) == [0, 1, 2]
                and len({r["evidence"] for r in seeds}) == 1, f"Missing seed or mixed provenance for {task}")
        fields = ("accuracy_ct0_pct", "accuracy_ct8_pct", "accuracy_delta_pp",
                  "adaptation_ct0_s", "adaptation_ct8_s", "extra_adaptation_s")
        summary.append(dict(task=task, shots=shots, ttt_steps=steps, ct_steps_added=8, n_paired_seeds=3,
                            evidence=seeds[0]["evidence"], **{f: statistics.mean(r[f] for r in seeds) for f in fields},
                            seed_sd_delta_pp=statistics.stdev(r["accuracy_delta_pp"] for r in seeds),
                            corrected_across_seeds=sum(r["corrected"] for r in seeds),
                            newly_wrong_across_seeds=sum(r["newly_wrong"] for r in seeds)))
    return summary


def audit(args):
    source, output = args.source.resolve(), args.output.resolve()
    original_results = (args.original_results or source / "results").resolve()
    require(output != original_results and original_results not in output.parents and output != source,
            "Use a separate output directory for the repair.")
    sys.path.insert(0, str(source))
    from design import build_jobs
    from report import verified_predictions
    from run import fingerprint, source_signature
    require(source_signature() == ORIGINAL_SOURCE, "The original 11/30 code or split manifest differs.")
    jobs = defaultdict(dict)
    for job in build_jobs("ttt"):
        if job["ttt_steps"] > 0:
            key = tuple(job[f] for f in ("task", "demo_seed", "shots", "ttt_steps"))
            jobs[key][job["updates"]] = job
    require(len(jobs) == 54 and all(set(arms) == {0, 8} for arms in jobs.values()), "Unexpected paired design.")
    def read_endpoint(path, job):
        return audit_endpoint(path, job, fingerprint, verified_predictions)
    repair_hash = "" if args.action == "plan" else digest(Path(__file__).with_name("paired_run.py").read_bytes())
    original_ok, pending, repaired, rows = 0, [], [], []
    for key, pair_jobs in sorted(jobs.items()):
        old = {u: read_endpoint(original_results / "runs" / pair_jobs[u]["id"], pair_jobs[u]) for u in (0, 8)}
        m0, m8 = old[0][0], old[8][0]
        name = pair_name(key)
        require(all(m0[f] == m8[f] for f in PROTOCOL), f"Original pair protocol differs: {name}")
        match = m0["ttt_fingerprint"] == m8["ttt_fingerprint"]
        expected_match = key[0] == "boolean_expressions" and key[2] in (5, 10)
        require(match == expected_match, f"Original archive differs from the audited 11/30 pairing: {name}")
        directory = output / "pairs" / name
        if match:
            require(not directory.exists(), f"Unexpected replacement of an original passing pair: {name}")
            original_ok += 1
            rows.append(pair_row(key, old, old, ""))
        elif args.action == "plan" or not directory.exists():
            pending.append(name)
        else:
            arms, adapter_digest = validate_repair(directory, key, pair_jobs, old, repair_hash, read_endpoint)
            repaired.append(name)
            rows.append(pair_row(key, arms, old, adapter_digest))
    require(original_ok == 18 and len(pending) + len(repaired) == 36, "Original coverage disagrees with plan.")
    if args.action == "plan":
        print("Validated 108 original endpoints (21,600 predictions): 18 passing pairs retained, 36 pairs to repair.")
        return
    print(f"Validated original pairs: 18/18; shared-adapter repair: {len(repaired)}/36; pending: {len(pending)}")
    if args.action == "status":
        return
    require(not pending, f"Verification incomplete. Missing {len(pending)} repair pairs. First: {pending[:3]}")
    summary = summarize(rows)
    outputs = {"ttt_paired_by_seed.csv": as_csv(rows), "ttt_stacked_gain.csv": as_csv(summary)}
    provenance = {
        "original_source_sha256": ORIGINAL_SOURCE, "paired_runner_sha256": repair_hash,
        "audit_sha256": digest(Path(__file__).read_bytes()), "original_pairs": original_ok,
        "repaired_pairs": repaired, "original_prediction_rows_checked": 21600, "repair_prediction_rows_checked": 14400,
        "digest_checks": "Original pairs match sampled LoRA entries. Repairs share one TTT fit; all LoRA parameters are hashed before CT0, after CT0, and after CT8.",
        "interpretation": "Each of the 54 pairs scores the same 200 questions per task. The reported mean weights the three demonstration seeds equally. Questions repeat across seeds and conditions.",
        "timing": "Each arm's standalone total includes TTT plus its own CT/cache work. The common TTT fit was paid once in the repair; summing arm totals double-counts it. Extra seconds subtract the arm totals.",
        "files": {name: digest(raw) for name, raw in outputs.items()},
    }
    directory = output / "analysis"
    directory.mkdir(parents=True, exist_ok=True)
    outputs["provenance.json"] = (json.dumps(provenance, indent=2) + "\n").encode()
    for name, raw in outputs.items():
        publish(directory, name, raw)
    print(f"Verified all 54 pairs; 18 three-seed comparisons. CSV reports and provenance: {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["plan", "status", "verify"])
    parser.add_argument("--source", "--original", type=Path, required=True, help="Unpacked original 11/30 experiment.")
    parser.add_argument("--output", "--out", type=Path, required=True, help="Separate paired-run output directory.")
    parser.add_argument("--original-results", type=Path, help="Defaults to SOURCE/results.")
    try:
        audit(parser.parse_args())
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Audit failed: {error}\n")


if __name__ == "__main__":
    main()
