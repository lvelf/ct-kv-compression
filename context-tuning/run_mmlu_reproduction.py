"""Run the Table 1-style three-baseline MMLU experiment on the fixed 90 jobs."""
import argparse
import json
from pathlib import Path

from mmlu_data import digest
from mmlu_parity import correctness_plan, require_calibration, require_correctness, validate_policy
from run_mmlu import (DEFAULT_CONFIG, baseline, checked_prefix, collect_jobs, encode_job,
                      implementation_hash, load_model, lock_output, revision, score,
                      shape_profile, validate_settings, write_json)

BASELINES = ("zero_shot", "direct_icl", "full_ctkv")
MODE = "mmlu_table1_reproduction_v1"


def run_reproduction_job(model, tokenizer, job, settings):
    import torch
    from llama_ctkv import adapt, measure

    device = next(model.parameters()).device
    test = job["test"]
    bos, demos, tokens, owner, candidates = encode_job(tokenizer, job["demos"], test)
    zero, zero_eval = score(model, None, candidates, settings, bos)
    direct, direct_eval = score(model, None, candidates, settings, tokens)
    torch.cuda.empty_cache()
    construction = {}
    with measure(device, construction):
        prefix = checked_prefix(model, tokens)
    torch.cuda.empty_cache()
    tuned, optimization = adapt(model, prefix, demos, owner, settings, job["seed"])
    ctkv, ctkv_eval = score(model, tuned, candidates, settings)
    phases = (zero_eval, direct_eval, construction, optimization, ctkv_eval)
    return {
        "baselines": {
            name: baseline(values, test, metrics)
            for name, values, metrics in zip(BASELINES, (zero, direct, ctkv), (zero_eval, direct_eval, ctkv_eval))
        },
        "prefix_tokens": len(tokens),
        "kv_construction": construction,
        "adaptation": optimization,
        "kv_construction_seconds": construction["wall_seconds"],
        "optimization_seconds": optimization["wall_seconds"],
        "adaptation_seconds": construction["wall_seconds"] + optimization["wall_seconds"],
        "peak_gpu_allocated_bytes": max(p["peak_allocated_bytes"] for p in phases),
        "peak_gpu_reserved_bytes": max(p["peak_reserved_bytes"] for p in phases),
        "adaptation_peak_gpu_allocated_bytes": max(construction["peak_allocated_bytes"],
                                                  optimization["peak_allocated_bytes"]),
        "adaptation_peak_gpu_reserved_bytes": max(construction["peak_reserved_bytes"],
                                                 optimization["peak_reserved_bytes"]),
    }


def validation_contract(settings, model_sha, data_sha, jobs, plan, environment, policy, calibration):
    # This is the v2 artifact created by run_mmlu.py --validate-fp32.
    contract = dict(version=2, model=settings["model"], model_revision=model_sha,
                    dataset=settings["dataset"], dataset_revision=data_sha,
                    scope=[{k: j[k] for k in ("task", "seed", "manifest_sha256")} for j in jobs],
                    environment=environment, implementation_sha256=implementation_hash(),
                    validation_plan=plan, policy=policy, precision="fp32", backend="sdpa_math",
                    tf32_matmul=False, tf32_cudnn=False)
    require_calibration(calibration, contract)
    contract["calibration_artifact_sha256"] = digest(calibration)
    return contract


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--fp32-batch-size", type=int, default=1)
    parser.add_argument("--fp32-calibration-artifact", type=Path)
    parser.add_argument("--fp32-policy", type=Path)
    parser.add_argument("--correctness-artifact", type=Path)
    parser.add_argument("--skip-fp32-validation", action="store_true",
                        help="Explicitly skip the extra FP32 gate and record the omission")
    args = parser.parse_args(argv)
    if args.fp32_batch_size < 1:
        parser.error("--fp32-batch-size must be positive")
    artifacts = (args.fp32_calibration_artifact, args.fp32_policy, args.correctness_artifact)
    if args.skip_fp32_validation:
        if any(artifacts):
            parser.error("--skip-fp32-validation cannot be combined with FP32 artifact or policy options")
    elif not all(artifacts):
        parser.error("FP32 validation requires --fp32-calibration-artifact, --fp32-policy and --correctness-artifact")
    return args


def fp32_metadata(args, settings, model_sha, data_sha, jobs, tokenizer, environment):
    if args.skip_fp32_validation:
        return dict(status="skipped", batches=0, correctness_artifact_sha256=None)
    policy = validate_policy(json.loads(args.fp32_policy.read_text(encoding="utf-8")))
    if policy["atol"] >= settings["parity_atol"] or policy["rtol"] >= settings["parity_rtol"]:
        raise ValueError("FP32 thresholds must be stricter than the BF16 reporting thresholds")
    calibration = json.loads(args.fp32_calibration_artifact.read_text(encoding="utf-8"))
    artifact = json.loads(args.correctness_artifact.read_text(encoding="utf-8"))
    size = args.fp32_batch_size
    plan = correctness_plan([shape_profile(job, tokenizer, size) for job in jobs], size)
    contract = validation_contract(settings, model_sha, data_sha, jobs, plan, environment, policy, calibration)
    require_correctness(artifact, contract)
    return dict(status="passed", batches=len(plan["cases"]), correctness_artifact_sha256=digest(artifact))


def main():
    args = parse_args()
    import torch
    import transformers
    from transformers import AutoTokenizer

    settings = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    validate_settings(settings)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a BF16-capable CUDA GPU")
    if transformers.__version__ != "4.47.1":
        raise RuntimeError("This cache implementation requires Transformers 4.47.1")
    model_sha = revision(settings["model"], args.model_revision, "model")
    data_sha = revision(settings["dataset"], settings["dataset_revision"], "dataset")
    jobs = collect_jobs(args, settings, sorted(settings["tasks"]), sorted(settings["seeds"]), data_sha)
    locked = DEFAULT_CONFIG.parents[2] / "results/mmlu_reproduction/manifests"
    for job in jobs:
        path = locked / job["task"] / str(job["seed"]) / "manifest.json"
        if digest(json.loads(path.read_text(encoding="utf-8"))) != job["manifest_sha256"]:
            raise ValueError(f"Dataset inputs differ from the checked-in manifest: {path}")
    tokenizer = AutoTokenizer.from_pretrained(settings["model"], revision=model_sha)
    environment = dict(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name(), gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
    validation = fp32_metadata(args, settings, model_sha, data_sha, jobs, tokenizer, environment)
    run = dict(mode=MODE, settings=settings, model_revision=model_sha, dataset_revision=data_sha,
               job_scope=[{k: job[k] for k in ("task", "seed", "manifest_sha256")} for job in jobs],
               fp32_validation=validation, implementation_sha256=implementation_hash(),
               reproduction_sha256=digest(Path(__file__).read_text(encoding="utf-8")),
               attention="sdpa_auto", **environment)
    lock_output(args.output_dir / "run.json", run)

    model = None
    for job in jobs:
        path = job["folder"] / "result.json"
        provenance = dict(manifest_sha256=job["manifest_sha256"], run_sha256=digest(run))
        if path.exists():
            previous = json.loads(path.read_text(encoding="utf-8"))
            if (any(previous.get(k) != v for k, v in provenance.items())
                    or set(previous.get("baselines", {})) != set(BASELINES)):
                raise ValueError(f"{path} is incompatible with this reproduction run")
            print(f"reused {path}", flush=True)
            continue
        if model is None:
            model = load_model(settings, model_sha, torch.bfloat16)
        result = run_reproduction_job(model, tokenizer, job, settings)
        write_json(path, dict(result, **provenance))
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
