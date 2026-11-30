"""Run paired MMLU baselines on a single GPU, or prepare manifests on CPU."""
import argparse
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from mmlu_data import digest, encode_candidates, encode_demos, make_manifest
from mmlu_parity import correctness_plan, paired_changes, require_calibration, require_correctness, summarize, validate_policy, winner


DEFAULT_CONFIG = Path(__file__).with_name("config") / "mmlu_reproduction.json"
REVISION = re.compile(r"[0-9a-f]{40}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    subjects = parser.add_mutually_exclusive_group()
    subjects.add_argument("--task", action="append", help="Repeat to select multiple tasks")
    subjects.add_argument("--all-tasks", action="store_true")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, action="append", help="Repeat to select multiple seeds")
    seeds.add_argument("--all-seeds", action="store_true")
    parser.add_argument("--dataset-revision", help="Dataset SHA; must match the config pin if one is set")
    parser.add_argument("--model-revision", help="40-character Hub SHA; defaults to resolving main once")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Repeat adaptation with per-phase CUDA synchronization")
    parser.add_argument("--validate-fp32", action="store_true",
                        help="Generate an FP32 Math correctness artifact and exit")
    parser.add_argument("--calibration-only", action="store_true",
                        help="Collect raw FP32 differences without issuing a usable gate artifact")
    parser.add_argument("--correctness-artifact", type=Path, help="FP32 report to write or require")
    parser.add_argument("--fp32-batch-size", type=int,
                        help="Questions per FP32 batch; default: configured evaluation batch size")
    parser.add_argument("--fp32-calibration-artifact", type=Path,
                        help="Completed calibration report used for FP32 policy and batch provenance")
    parser.add_argument("--fp32-policy", type=Path, help="Predeclared JSON with atol, rtol and basis")
    args = parser.parse_args()
    if args.fp32_batch_size is not None and args.fp32_batch_size < 1:
        parser.error("--fp32-batch-size must be positive")
    if args.manifest_only and args.validate_fp32:
        parser.error("--manifest-only and --validate-fp32 are mutually exclusive")
    if args.calibration_only and (not args.validate_fp32 or (args.fp32_policy is not None or args.fp32_calibration_artifact is not None)):
        parser.error("--calibration-only requires --validate-fp32 without policy or calibration inputs")
    if not args.manifest_only and (args.correctness_artifact is None
                                  or not args.calibration_only and
                                  (args.fp32_policy is None or args.fp32_calibration_artifact is None)):
        parser.error("Supply --correctness-artifact and, except in calibration, "
                     "--fp32-policy and --fp32-calibration-artifact")
    return args


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(obj, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def revision(repo_id, requested, repo_type):
    if requested is None:
        from huggingface_hub import HfApi
        requested = HfApi().repo_info(repo_id, repo_type=repo_type, revision="main").sha
    if not requested or not REVISION.fullmatch(requested):
        raise ValueError(f"Expected a full Hub commit SHA for {repo_id}")
    return requested


def lock_output(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"{path} belongs to a different run configuration")
    else:
        write_json(path, value)


def score(model, prefix, candidates, settings, leading_tokens=()):
    import torch
    from llama_ctkv import answer_losses, measure

    device = next(model.parameters()).device
    metrics, all_scores = {}, []
    offset = len(leading_tokens)
    batch_size = settings["eval_question_batch_size"]
    with torch.no_grad(), measure(device, metrics):
        for begin in range(0, len(candidates), batch_size):
            group = candidates[begin:begin + batch_size]
            parts = [(list(leading_tokens) + tokens, start + offset, end + offset)
                     for row in group for tokens, start, end in row]
            losses = torch.stack([item.mean() for item in answer_losses(model, prefix, parts)])
            all_scores.extend(losses.reshape(-1, 4).cpu().tolist())
    if not all(math.isfinite(x) for row in all_scores for x in row):
        raise ValueError("Non-finite candidate NLL")
    return all_scores, metrics


def verify_parity(cached, direct, settings):
    if not cached or len(cached) != len(direct):
        raise ValueError("Parity audit requires paired candidate scores")
    atol, rtol = settings["parity_atol"], settings["parity_rtol"]
    max_delta, near_ties = 0.0, []
    for index, (actual, expected) in enumerate(zip(cached, direct)):
        limits = [atol + rtol * abs(value) for value in expected]
        deltas = [abs(a - b) for a, b in zip(actual, expected)]
        max_delta = max(max_delta, *deltas)
        if any(delta > limit for delta, limit in zip(deltas, limits)):
            raise ValueError(f"Direct/cached NLL outside tolerance at audit row {index}: {deltas}")
        best, other = winner(expected), winner(actual)
        if best != other:
            if expected[other] - expected[best] > limits[best] + limits[other]:
                raise ValueError(f"Direct/cached ICL disagree beyond tie tolerance at row {index}")
            near_ties.append(index)
    return {"questions": len(cached), "max_abs_nll_difference": max_delta,
            "near_tie_prediction_disagreements": near_ties, "atol": atol, "rtol": rtol}


def baseline(scores, test, measurement):
    if len(test) != len(scores) or not test:
        raise ValueError("Every test row must have exactly one set of scores")
    predictions = []
    for row, losses in zip(test, scores):
        predictions.append({"id": row["id"], "answer": row["answer"],
                            "prediction": winner(losses), "candidate_nll": losses})
    return {"accuracy": sum(row["prediction"] == row["answer"] for row in predictions) / len(test),
            "evaluation": measurement, "predictions": predictions}


def encode_job(tokenizer, demos, test):
    bos, encoded = encode_demos(tokenizer, demos)
    prefix_tokens, owner = bos.copy(), [-1] * len(bos)
    for index, (tokens, _, _) in enumerate(encoded):
        prefix_tokens.extend(tokens)
        owner.extend([index] * len(tokens))
    candidates = [encode_candidates(tokenizer, row) for row in test]
    return bos, encoded, prefix_tokens, owner, candidates


def shape_profile(job, tokenizer, batch_size):
    _, _, prefix, _, candidates = encode_job(tokenizer, job["demos"], job["test"])
    batches = []
    for begin in range(0, len(candidates), batch_size):
        group = candidates[begin:begin + batch_size]
        rows = job["test"][begin:begin + batch_size]
        lengths = [end - 1 for options in group for _, _, end in options]
        batches.append(dict(begin=begin, question_ids=[row["id"] for row in rows],
                            gold=[row["answer"] for row in rows],
                            answer_token_counts=[[end - start for _, start, end in options] for options in group],
                            max_query_tokens=max(lengths),
                            padded_tokens=max(lengths) * len(lengths) - sum(lengths),
                            tokens_sha256=digest([prefix, group])))
    return dict(task=job["task"], seed=job["seed"], prefix_tokens=len(prefix), batches=batches)


def checked_prefix(model, tokens):
    from llama_ctkv import _cache, construct_prefix

    prefix = construct_prefix(model, tokens)
    length = len(tokens)
    if (prefix.original_length != length or _cache(prefix.layers, 1).get_seq_length() != length
            or any(k.shape[2] != length or v.shape[2] != length for k, v in prefix.layers)):
        raise ValueError("Prefill and DynamicCache lengths differ")
    return prefix


def run_job(model, tokenizer, demos, test, settings, seed, profile, parity_path):
    import torch
    from llama_ctkv import adapt, measure

    device = next(model.parameters()).device
    bos, encoded, prefix_tokens, owner, candidates = encode_job(tokenizer, demos, test)
    zero, zero_stats = score(model, None, candidates, settings, bos)

    torch.cuda.empty_cache()
    construction = {}
    with measure(device, construction):
        prefix = checked_prefix(model, prefix_tokens)
    cached, cached_stats = score(model, prefix, candidates, settings)
    direct, direct_stats = score(model, None, candidates, settings, prefix_tokens)
    parity_summary, parity_rows = summarize(test, candidates, direct, cached, settings)
    parity = {"summary": parity_summary, "rows": parity_rows}
    write_json(parity_path, parity)

    torch.cuda.empty_cache()
    tuned, adaptation = adapt(model, prefix, encoded, owner, settings, seed)
    tuned_scores, tuned_stats = score(model, tuned, candidates, settings)
    del tuned, prefix
    result = {
        "baselines": {
            "zero_shot": baseline(zero, test, zero_stats),
            "direct_icl": baseline(direct, test, direct_stats),
            "cached_icl": baseline(cached, test, cached_stats),
            "full_ctkv": baseline(tuned_scores, test, tuned_stats),
        },
        "prefix_tokens": len(prefix_tokens), "kv_construction": construction,
        "adaptation": adaptation, "bf16_parity": parity,
        "prefill_plus_adaptation_seconds": construction["wall_seconds"] + adaptation["wall_seconds"],
        "peak_gpu_allocated_bytes": max(construction["peak_allocated_bytes"],
                                        adaptation["peak_allocated_bytes"]),
        "peak_gpu_reserved_bytes": max(construction["peak_reserved_bytes"],
                                       adaptation["peak_reserved_bytes"]),
    }
    baselines = result["baselines"]
    result["paired_comparisons"] = {
        name: paired_changes(baselines[name], baselines["full_ctkv"])
        for name in ("direct_icl", "cached_icl")
    }
    if profile:
        # A fresh prefill and identical RNG seed keep synchronized profiling off the primary path.
        profiled_prefix = checked_prefix(model, prefix_tokens)
        torch.cuda.empty_cache()
        _, detail = adapt(model, profiled_prefix, encoded, owner, settings, seed, profile=True)
        detail["wall_delta_vs_primary_seconds"] = detail["wall_seconds"] - adaptation["wall_seconds"]
        result["synchronized_profile"] = detail
    return result


def validate_settings(settings):
    if (settings["optimizer"], settings["scheduler"], settings["warmup_steps"],
        settings["precision"], settings["gradient_checkpointing"]) != ("adam", "cosine", 0, "bf16", False):
        raise ValueError("Supported protocol requires Adam, cosine, zero warm-up, BF16, and no checkpointing")
    if (settings["demonstrations"] != settings["microbatch_size"] * settings["gradient_accumulation"]
            or min(settings[key] for key in ("microbatch_size", "gradient_accumulation",
                                             "optimization_steps", "eval_question_batch_size")) <= 0
            or settings["learning_rate"] <= 0 or not 0 <= settings["token_dropout"] < 1
            or min(settings["parity_atol"], settings["parity_rtol"]) < 0
            or (settings["gradient_clip_norm"] is not None and settings["gradient_clip_norm"] <= 0)):
        raise ValueError("Invalid batch, optimizer, or parity settings")


def collect_jobs(args, settings, tasks, seeds, data_sha):
    from datasets import load_dataset

    jobs = []
    lock_output(args.output_dir / "dataset.json", {"dataset": settings["dataset"], "revision": data_sha})
    for task in tasks:
        splits = load_dataset(settings["dataset"], task, revision=data_sha)
        for seed in seeds:
            manifest, demos, test = make_manifest(task, seed, data_sha, splits, settings["demonstrations"])
            folder = args.output_dir / task / str(seed)
            lock_output(folder / "manifest.json", manifest)
            lock_output(folder.parent / "evaluation.json",
                        {"eval_ids": manifest["eval_ids"], "eval_sha256": manifest["eval_sha256"]})
            jobs.append(dict(task=task, seed=seed, folder=folder, manifest_sha256=digest(manifest),
                             demos=demos, test=test))
    return jobs


def implementation_hash():
    return digest({name: Path(__file__).with_name(name).read_text(encoding="utf-8")
                   for name in ("run_mmlu.py", "mmlu_data.py", "llama_ctkv.py", "mmlu_parity.py")})


def load_model(settings, model_sha, dtype):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        settings["model"], revision=model_sha, torch_dtype=dtype, attn_implementation="sdpa",
    ).to("cuda").eval().requires_grad_(False)
    model.gradient_checkpointing_disable()
    return model


def validate_fp32(path, contract, jobs, settings, tokenizer, *, calibration_only):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if path.exists():
        raise FileExistsError(f"Choose a new FP32 artifact path: {path}")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = {"contract": contract, "status": "failed", "results": []}
    scoring_settings = dict(settings, eval_question_batch_size=contract["validation_plan"]["question_batch_size"])
    progress = {"stage": "model_load"}
    policy = contract["policy"] or {"atol": 0, "rtol": 0}
    thresholds = {"parity_atol": policy["atol"], "parity_rtol": policy["rtol"]}
    try:
        model = load_model(settings, contract["model_revision"], torch.float32)
        by_key = {(j["task"], j["seed"]): j for j in jobs}
        current = None
        with sdpa_kernel(SDPBackend.MATH):
            for case in contract["validation_plan"]["cases"]:
                key = case["task"], case["seed"]
                progress = {"stage": "prefix_prefill" if key != current else "prepare_batch", "case": case}
                if key != current:
                    job = by_key[key]
                    _, _, tokens, _, candidates = encode_job(tokenizer, job["demos"], job["test"])
                    prefix = checked_prefix(model, tokens)
                    current = key
                begin = case["begin"]
                end = begin + len(case["question_ids"])
                group, rows = candidates[begin:end], job["test"][begin:end]
                if digest([tokens, group]) != case["tokens_sha256"]:
                    raise ValueError("FP32 validation token inputs changed after planning")
                progress["stage"] = "cached_icl"
                cached, _ = score(model, prefix, group, scoring_settings)
                progress["stage"] = "direct_icl"
                direct, _ = score(model, None, group, scoring_settings, tokens)
                summary, details = summarize(rows, group, direct, cached, thresholds)
                report["results"].append(dict(case=case, summary=summary, rows=details))
        report["status"] = "calibration" if calibration_only else "passed"
        if not calibration_only:
            require_correctness(report, contract)
    except Exception as error:
        report.update(status="failed", error=str(error),
                      failure=dict(progress, type=type(error).__name__,
                                   completed_batches=len(report["results"])))
        write_json(path, report)
        raise
    write_json(path, report)


def main():
    args = parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    validate_settings(settings)
    tasks = settings["tasks"] if args.all_tasks else args.task or [settings.get("pilot_task", "abstract_algebra")]
    seeds = settings["seeds"] if args.all_seeds else args.seed or [0]
    if (len(set(tasks)) != len(tasks) or not set(tasks) <= set(settings["tasks"])
            or len(set(seeds)) != len(seeds) or not set(seeds) <= set(settings["seeds"])):
        raise ValueError("Select distinct configured tasks and seeds")
    pinned_revision = settings.get("dataset_revision")
    if pinned_revision and args.dataset_revision not in (None, pinned_revision):
        raise ValueError("--dataset-revision conflicts with the configured dataset revision")
    data_sha = revision(settings["dataset"], pinned_revision or args.dataset_revision, "dataset")
    jobs = collect_jobs(args, settings, sorted(tasks), sorted(seeds), data_sha)
    if args.manifest_only:
        return

    import torch
    import transformers
    from transformers import AutoTokenizer

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a BF16-capable CUDA GPU for the MMLU pipeline")
    if transformers.__version__ != "4.47.1":
        raise RuntimeError("This Llama cache path is supported with Transformers 4.47.1")
    policy = None if args.calibration_only else validate_policy(
        json.loads(args.fp32_policy.read_text(encoding="utf-8")))
    if policy is not None and (policy["atol"] >= settings["parity_atol"]
                               or policy["rtol"] >= settings["parity_rtol"]):
        raise ValueError("FP32 tolerances must be stricter than the BF16 reporting thresholds")
    model_sha = revision(settings["model"], args.model_revision, "model")
    tokenizer = AutoTokenizer.from_pretrained(settings["model"], revision=model_sha)
    batch_size = args.fp32_batch_size or settings["eval_question_batch_size"]
    plan = correctness_plan([shape_profile(job, tokenizer, batch_size) for job in jobs], batch_size)
    environment = dict(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(), gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
    contract = dict(version=2, model=settings["model"], model_revision=model_sha,
                    dataset=settings["dataset"], dataset_revision=data_sha,
                    scope=[{k: j[k] for k in ("task", "seed", "manifest_sha256")} for j in jobs],
                    environment=environment, implementation_sha256=implementation_hash(),
                    validation_plan=plan, policy=policy, precision="fp32", backend="sdpa_math",
                    tf32_matmul=False, tf32_cudnn=False)
    if not args.calibration_only:
        calibration = json.loads(args.fp32_calibration_artifact.read_text(encoding="utf-8"))
        require_calibration(calibration, contract)
        contract["calibration_artifact_sha256"] = digest(calibration)
    if args.validate_fp32:
        validate_fp32(args.correctness_artifact, contract, jobs, settings, tokenizer,
                      calibration_only=args.calibration_only)
        return

    artifact = json.loads(args.correctness_artifact.read_text(encoding="utf-8"))
    require_correctness(artifact, contract)
    run_config = dict(settings=settings, model_revision=model_sha, dataset_revision=data_sha,
                      profile=args.profile, parity_questions=None, schema_version=2,
                      implementation_sha256=contract["implementation_sha256"],
                      correctness_artifact_sha256=digest(artifact),
                      attention="sdpa_auto", **environment)
    lock_output(args.output_dir / "run.json", run_config)
    model = None
    for job in jobs:
        output = job["folder"] / "result.json"
        parity_path = job["folder"] / "bf16_parity.json"
        provenance = dict(manifest_sha256=job["manifest_sha256"], run_sha256=digest(run_config))
        if output.exists():
            result = json.loads(output.read_text(encoding="utf-8"))
            if any(result.get(k) != v for k, v in provenance.items()):
                raise ValueError(f"{output} belongs to a different job")
            if (set(result.get("baselines", {})) != {"zero_shot", "direct_icl", "cached_icl", "full_ctkv"}
                    or not parity_path.is_file()
                    or json.loads(parity_path.read_text(encoding="utf-8")) != result.get("bf16_parity")):
                raise ValueError(f"{output} is missing complete baseline or BF16 parity results")
        else:
            if model is None:
                model = load_model(settings, model_sha, torch.bfloat16)
            result = run_job(model, tokenizer, job["demos"], job["test"], settings, job["seed"],
                             args.profile, parity_path)
            result.update(provenance)
            write_json(output, result)
        print(f"{job['task']} seed {job['seed']}: {output}", flush=True)


if __name__ == "__main__":
    main()
