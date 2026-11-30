import importlib.util
import json
from contextlib import contextmanager, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from aggregate_mmlu_reproduction import aggregate
from mmlu_data import digest
from run_mmlu import baseline
from run_mmlu_reproduction import BASELINES, MODE, fp32_metadata, parse_args, run_reproduction_job


class ReproductionTests(TestCase):
    def test_fp32_skip_is_explicit_and_does_not_call_gate(self):
        common = ["--output-dir", "out", "--model-revision", "a" * 40]
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(common)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(common + ["--skip-fp32-validation", "--fp32-policy", "policy.json"])
        options = parse_args(common + ["--skip-fp32-validation"])
        with patch("run_mmlu_reproduction.require_correctness") as gate:
            metadata = fp32_metadata(options, None, None, None, None, None, None)
        gate.assert_not_called()
        self.assertEqual(dict(status="skipped", batches=0, correctness_artifact_sha256=None), metadata)


    @skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                "requires local torch and transformers")
    def test_scores_only_three_baselines_and_passes_initial_cache_to_adam(self):
        import torch

        measured = dict(wall_seconds=2.0, peak_allocated_bytes=100, peak_reserved_bytes=200)
        initial, tuned = object(), object()
        model = SimpleNamespace(parameters=lambda: iter([torch.zeros(1)]))
        test = [dict(id="q", answer=0)]
        job = dict(test=test, demos=[], seed=2)

        @contextmanager
        def measure(device, fields):
            yield
            fields.update(measured)

        with patch("run_mmlu_reproduction.encode_job", return_value=([1], [], [1, 2], [-1, 0], [])), \
                patch("run_mmlu_reproduction.checked_prefix", return_value=initial), \
                patch("run_mmlu_reproduction.score", return_value=([[0, 1, 2, 3]], measured)) as score, \
                patch("llama_ctkv.adapt", return_value=(tuned, measured)) as adapt, \
                patch("llama_ctkv.measure", measure), patch("torch.cuda.empty_cache"):
            result = run_reproduction_job(model, None, job, {})
        self.assertEqual([None, None, tuned], [call.args[1] for call in score.call_args_list])
        self.assertIs(initial, adapt.call_args.args[1])
        self.assertEqual(set(BASELINES), set(result["baselines"]))
        self.assertEqual(4, result["adaptation_seconds"])

    def test_summary_uses_equal_task_weights_and_rejects_partial_runs(self):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            tasks, seeds = ["short", "long"], [0, 1]
            run = dict(mode=MODE, settings=dict(tasks=tasks, seeds=seeds), job_scope=[],
                       fp32_validation={"status": "skipped", "batches": 0, "correctness_artifact_sha256": None})
            results = {}
            for task, count in zip(tasks, (1, 3)):
                ids = [f"{task}/{i}" for i in range(count)]
                rows = [dict(id=item, answer=0) for item in ids]
                for seed in seeds:
                    manifest = dict(task=task, seed=seed, eval_ids=ids, eval_sha256=digest(rows))
                    run["job_scope"].append(dict(task=task, seed=seed, manifest_sha256=digest(manifest)))
                    job = folder / task / str(seed)
                    job.mkdir(parents=True)
                    (job / "manifest.json").write_text(json.dumps(manifest))
                    (job.parent / "evaluation.json").write_text(json.dumps(
                        {key: manifest[key] for key in ("eval_ids", "eval_sha256")}))
                    scores = [[0, 1, 2, 3] if task == "short" or seed else [1, 0, 2, 3]] * count
                    results[job] = dict(manifest_sha256=digest(manifest),
                                        baselines={name: baseline(scores, rows, {}) for name in BASELINES})
            (folder / "run.json").write_text(json.dumps(run))
            with self.assertRaises(FileNotFoundError):
                aggregate(folder)
            for job, result in results.items():
                for field in ("kv_construction_seconds", "optimization_seconds", "adaptation_seconds",
                              "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes",
                              "adaptation_peak_gpu_allocated_bytes", "adaptation_peak_gpu_reserved_bytes"):
                    result[field] = 1
                (job / "result.json").write_text(json.dumps(dict(result, run_sha256=digest(run))))
            report = aggregate(folder)
            self.assertEqual(run["fp32_validation"], report["fp32_validation"])
            summary = report["baselines"]["direct_icl"]
            self.assertEqual({"0": 50, "1": 100}, summary["seed_accuracy_percent"])
            self.assertEqual(75, summary["mean_accuracy_percent"])
            self.assertAlmostEqual(35.3553390593, summary["sample_sd_percentage_points"])
