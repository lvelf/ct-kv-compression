"""Run paired MMLU baselines on a single GPU, or prepare manifests on CPU."""
import argparse
import json
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from mmlu_data import digest, encode_candidates, encode_demos, make_manifest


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
    parser.add_argument("--parity-questions", type=int, default=None,
                        help="Direct-vs-cached ICL audit size per task (default: entire test split)")
    args = parser.parse_args()
    if args.parity_questions is not None and args.parity_questions < 1:
        parser.error("--parity-questions must be positive")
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


def winner(losses):
    return min(range(len(losses)), key=losses.__getitem__)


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


def run_job(model, tokenizer, demos, test, settings, seed, profile, parity_questions):
    import torch
    from llama_ctkv import adapt, construct_prefix, measure

    device = next(model.parameters()).device
    bos, encoded = encode_demos(tokenizer, demos)
    prefix_tokens, owner = bos.copy(), [-1] * len(bos)
    for index, (tokens, _, _) in enumerate(encoded):
        prefix_tokens.extend(tokens)
        owner.extend([index] * len(tokens))
    candidates = [encode_candidates(tokenizer, row) for row in test]
    zero, zero_stats = score(model, None, candidates, settings, bos)

    torch.cuda.empty_cache()
    construction = {}
    with measure(device, construction):
        prefix = construct_prefix(model, prefix_tokens)
    icl, icl_stats = score(model, prefix, candidates, settings)
    # Compare the same batch shapes, including the final batch of a partial audit.
    audit = candidates[:parity_questions]
    cached = icl if len(audit) == len(candidates) else score(model, prefix, audit, settings)[0]
    direct, _ = score(model, None, audit, settings, prefix_tokens)
    parity = verify_parity(cached, direct, settings)
    parity["near_tie_prediction_disagreements"] = [
        test[index]["id"] for index in parity["near_tie_prediction_disagreements"]
    ]

    torch.cuda.empty_cache()
    tuned, adaptation = adapt(model, prefix, encoded, owner, settings, seed)
    tuned_scores, tuned_stats = score(model, tuned, candidates, settings)
    del tuned, prefix
    result = {
        "baselines": {
            "zero_shot": baseline(zero, test, zero_stats),
            "icl": baseline(icl, test, icl_stats),
            "full_ctkv": baseline(tuned_scores, test, tuned_stats),
        },
        "prefix_tokens": len(prefix_tokens), "kv_construction": construction,
        "adaptation": adaptation, "icl_parity": parity,
        "prefill_plus_adaptation_seconds": construction["wall_seconds"] + adaptation["wall_seconds"],
        "peak_gpu_allocated_bytes": max(construction["peak_allocated_bytes"],
                                        adaptation["peak_allocated_bytes"]),
        "peak_gpu_reserved_bytes": max(construction["peak_reserved_bytes"],
                                       adaptation["peak_reserved_bytes"]),
    }
    if profile:
        # A fresh prefill and identical RNG seed keep synchronized profiling off the primary path.
        profiled_prefix = construct_prefix(model, prefix_tokens)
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


def main():
    args = parse_args()
    settings = json.loads(args.config.read_text(encoding="utf-8"))
    validate_settings(settings)
    tasks = settings["tasks"] if args.all_tasks else args.task or [settings.get("pilot_task", "abstract_algebra")]
    seeds = settings["seeds"] if args.all_seeds else args.seed or [0]
    if (len(set(tasks)) != len(tasks) or not set(tasks) <= set(settings["tasks"])
            or len(set(seeds)) != len(seeds) or not set(seeds) <= set(settings["seeds"])):
        raise ValueError("Select distinct configured tasks and seeds")

    from datasets import load_dataset

    pinned_revision = settings.get("dataset_revision")
    if pinned_revision and args.dataset_revision not in (None, pinned_revision):
        raise ValueError("--dataset-revision conflicts with the configured dataset revision")
    data_sha = revision(settings["dataset"], pinned_revision or args.dataset_revision, "dataset")
    lock_output(args.output_dir / "dataset.json", {"dataset": settings["dataset"], "revision": data_sha})
    if not args.manifest_only:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Run the baselines on a BF16-capable CUDA GPU")
        if transformers.__version__ != "4.47.1":
            raise RuntimeError("This Llama cache path is supported with Transformers 4.47.1")
        model_sha = revision(settings["model"], args.model_revision, "model")
        run_config = {"settings": settings, "model_revision": model_sha, "dataset_revision": data_sha,
                      "profile": args.profile, "parity_questions": args.parity_questions,
                      "implementation_sha256": digest([
                          Path(__file__).with_name(name).read_text(encoding="utf-8")
                          for name in ("run_mmlu.py", "mmlu_data.py", "llama_ctkv.py")
                      ]),
                      "torch": torch.__version__, "transformers": transformers.__version__,
                      "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                      "gpu_total_bytes": torch.cuda.get_device_properties(0).total_memory,
                      "attention": "sdpa"}
        lock_output(args.output_dir / "run.json", run_config)
        tokenizer = AutoTokenizer.from_pretrained(settings["model"], revision=model_sha)
        model = AutoModelForCausalLM.from_pretrained(
            settings["model"], revision=model_sha, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda").eval().requires_grad_(False)
        model.gradient_checkpointing_disable()

    for task in tasks:
        splits = load_dataset(settings["dataset"], task, revision=data_sha)
        for seed in seeds:
            manifest, demos, test = make_manifest(task, seed, data_sha, splits, settings["demonstrations"])
            job_dir = args.output_dir / task / str(seed)
            lock_output(job_dir / "manifest.json", manifest)
            # This artifact has no seed component and is shared by all three baselines.
            lock_output(job_dir.parent / "evaluation.json",
                        {"eval_ids": manifest["eval_ids"], "eval_sha256": manifest["eval_sha256"]})
            if args.manifest_only:
                continue
            output = job_dir / "result.json"
            if not output.exists():
                result = run_job(model, tokenizer, demos, test, settings, seed,
                                 args.profile, args.parity_questions)
                result.update(manifest_sha256=digest(manifest), run_sha256=digest(run_config))
                write_json(output, result)
            else:
                result = json.loads(output.read_text(encoding="utf-8"))
                if (result.get("manifest_sha256") != digest(manifest)
                        or result.get("run_sha256") != digest(run_config)):
                    raise ValueError(f"{output} belongs to a different job")
            print(f"{task} seed {seed}: {output}", flush=True)


if __name__ == "__main__":
    main()
