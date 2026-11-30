"""Compare direct and cached ICL for a recorded MMLU pilot, one CUDA condition per process."""
import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path
import time

from mmlu_data import digest, encode_candidates, encode_demos, make_manifest
from run_mmlu import REVISION, score, winner, write_json


CONDITIONS = ("bf16-auto", "bf16-math", "fp32-math")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True,
                        help="Directory with the pilot run.json and task/seed manifest.json")
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task", default="electrical_engineering")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, help="Question batch size; defaults to pilot size")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    return args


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


def score_batches(model, prefix, candidates, test, settings, leading_tokens, progress, peaks):
    """Keep the production batches intact and record exactly which batch fails."""
    size = settings["eval_question_batch_size"]
    scores = []
    for begin in range(0, len(candidates), size):
        batch = candidates[begin:begin + size]
        progress["question_ids"] = [row["id"] for row in test[begin:begin + size]]
        progress["max_input_tokens"] = len(leading_tokens) + max(
            end - 1 for parts in batch for _, _, end in parts
        )
        progress["max_key_tokens"] = progress["max_input_tokens"] + (
            prefix.original_length if prefix is not None else 0
        )
        progress["query_batch_candidates"] = sum(map(len, batch))
        values, metrics = score(model, prefix, batch, settings, leading_tokens)
        scores.extend(values)
        for key in peaks:
            peaks[key] = max(peaks[key], metrics[key])
    return scores


def main():
    started = time.perf_counter()
    args = parse_args()
    pilot = json.loads((args.pilot_dir / "run.json").read_text(encoding="utf-8"))
    manifest_path = args.pilot_dir / args.task / str(args.seed) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    settings = dict(pilot["settings"])
    dataset_sha, model_sha = pilot["dataset_revision"], pilot["model_revision"]
    if not all(REVISION.fullmatch(sha) for sha in (dataset_sha, model_sha)):
        raise ValueError("Pilot must record full model and dataset commit SHAs")
    if manifest["task"] != args.task or manifest["seed"] != args.seed or manifest["dataset_revision"] != dataset_sha:
        raise ValueError("Pilot manifest task, seed or revision does not match")
    if settings.get("dataset_revision", dataset_sha) != dataset_sha:
        raise ValueError("Pilot dataset revision conflicts with its settings")
    pilot_batch_size = settings["eval_question_batch_size"]
    settings["eval_question_batch_size"] = args.batch_size or pilot_batch_size
    batch_size = settings["eval_question_batch_size"]
    output = args.output_dir / f"{args.task}-seed{args.seed}-{args.condition}-batch{batch_size}.json"
    if output.exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")

    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from datasets import load_dataset
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from llama_ctkv import _cache, construct_prefix

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for the parity diagnostic")
    if transformers.__version__ != "4.47.1":
        raise RuntimeError("Use Transformers 4.47.1 for the pilot cache implementation")
    dtype = torch.float32 if args.condition == "fp32-math" else torch.bfloat16
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("This CUDA device does not support BF16")
    if dtype == torch.float32:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    result = dict(condition=args.condition, dtype=str(dtype), task=args.task, seed=args.seed,
                  dataset=settings["dataset"], dataset_revision=dataset_sha,
                  model=settings["model"], model_revision=model_sha, manifest_sha256=digest(manifest),
                  question_batch_size=batch_size, pilot_question_batch_size=pilot_batch_size,
                  torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                  gpu=props.name, gpu_total_bytes=props.total_memory,
                  tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                  tf32_cudnn=torch.backends.cudnn.allow_tf32,
                  parity_questions=pilot.get("parity_questions"))
    progress = {"stage": "dataset_and_manifest"}
    peaks = dict(peak_allocated_bytes=0, peak_reserved_bytes=0)

    def sample_peaks():
        peaks["peak_allocated_bytes"] = max(peaks["peak_allocated_bytes"], torch.cuda.max_memory_allocated(device))
        peaks["peak_reserved_bytes"] = max(peaks["peak_reserved_bytes"], torch.cuda.max_memory_reserved(device))

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    try:
        splits = load_dataset(settings["dataset"], args.task, revision=dataset_sha)
        rebuilt, demos, test = make_manifest(args.task, args.seed, dataset_sha, splits, settings["demonstrations"])
        if rebuilt != manifest:
            raise ValueError("Rebuilt manifest differs from the recorded pilot")
        test = test[:pilot.get("parity_questions")]
        progress["stage"] = "tokenizer_and_encoding"
        tokenizer = AutoTokenizer.from_pretrained(settings["model"], revision=model_sha, local_files_only=True)
        bos, encoded = encode_demos(tokenizer, demos)
        tokens = bos + [token for row, _, _ in encoded for token in row]
        candidates = [encode_candidates(tokenizer, row) for row in test]
        result["prefix_tokens"] = len(tokens)

        progress["stage"] = "model_load_or_cuda_transfer"
        model = AutoModelForCausalLM.from_pretrained(
            settings["model"], revision=model_sha, torch_dtype=dtype,
            attn_implementation="sdpa", local_files_only=True,
        ).to(device).eval().requires_grad_(False)
        model.gradient_checkpointing_disable()
        backend = nullcontext() if args.condition == "bf16-auto" else sdpa_kernel(SDPBackend.MATH)
        with backend:
            progress["stage"] = "prefix_prefill"
            prefix = construct_prefix(model, tokens)
            if (prefix.original_length != len(tokens) or _cache(prefix.layers, 1).get_seq_length() != len(tokens)
                    or any(k.shape[2] != len(tokens) or v.shape[2] != len(tokens) for k, v in prefix.layers)):
                raise ValueError("Prefill and DynamicCache lengths differ")
            sample_peaks()
            progress["stage"] = "cached_icl"
            cached = score_batches(model, prefix, candidates, test, settings, (), progress, peaks)
            progress["stage"] = "direct_icl"
            direct = score_batches(model, None, candidates, test, settings, tokens, progress, peaks)
        torch.cuda.synchronize(device)
        stats, rows = summarize(test, candidates, direct, cached, settings)
        result.update(status="ok", summary=stats, rows=rows)
    except torch.cuda.OutOfMemoryError as exc:
        free, total = torch.cuda.mem_get_info(device)
        result.update(status="oom", failure=dict(
            **progress, message=str(exc), gpu_free_bytes=free, gpu_total_bytes=total,
            allocated_bytes=torch.cuda.memory_allocated(device),
            reserved_bytes=torch.cuda.memory_reserved(device),
        ))
    sample_peaks()
    result.update(peaks, total_execution_seconds=time.perf_counter() - started)
    write_json(output, result)
    print(f"{result['status']}: {output}", flush=True)
    if result["status"] == "oom":
        print(f"{progress['stage']}: {result['failure']['message']}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
