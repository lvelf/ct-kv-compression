"""CPU checks for parity report metrics and diagnostic batch tracking."""
from types import SimpleNamespace
import unittest
import importlib.util
from unittest.mock import patch

from diagnose_mmlu_parity import score_batches, summarize


class ParityDiagnosticTests(unittest.TestCase):
    def test_summary_includes_errors_and_prediction_flips(self):
        test = [{"id": "task/test/0", "answer": 0}, {"id": "task/test/1", "answer": 1}]
        candidates = [[([0, 1], 1, 2)] * 4 for _ in test]
        direct = [[0.0, 0.01, 2.0, 3.0], [2.0, 1.0, 3.0, 4.0]]
        cached = [[0.02, 0.01, 2.125, 3.0], [2.0, 1.0, 3.0, 4.0]]
        stats, rows = summarize(test, candidates, direct, cached, dict(parity_atol=0.05, parity_rtol=0.01))
        self.assertEqual(8, stats["candidates"])
        self.assertEqual(1, stats["candidates_outside_tolerance"])
        self.assertEqual(0.5, stats["prediction_agreement"])
        self.assertEqual(1.0, stats["direct_accuracy"])
        self.assertEqual(0.5, stats["cached_accuracy"])
        self.assertEqual(["task/test/0"], stats["prediction_mismatch_question_ids"])
        self.assertEqual([2], rows[0]["outside_tolerance"])
        self.assertFalse(rows[0]["disagreement_exceeds_tie_tolerance"])
        self.assertAlmostEqual((0.02 + 0.125) / 8, stats["absolute_nll_difference"]["mean"])
        self.assertEqual(0.0, stats["absolute_nll_difference"]["median"])
        self.assertEqual(0.125, stats["absolute_nll_difference"]["maximum"])

    def test_batches_preserve_order_and_record_failed_batch(self):
        candidates = [[([0, 1], 1, 2)] * 4 for _ in range(3)]
        test = [{"id": f"task/test/{i}"} for i in range(3)]
        settings = {"eval_question_batch_size": 2}
        progress, peaks = {}, {"peak_allocated_bytes": 0}
        prefix = SimpleNamespace(original_length=16)
        with patch("diagnose_mmlu_parity.score", side_effect=[
            ([[0.0] * 4] * 2, {"peak_allocated_bytes": 20}), RuntimeError("allocation failed"),
        ]) as score:
            with self.assertRaisesRegex(RuntimeError, "allocation failed"):
                score_batches(None, prefix, candidates, test, settings, (), progress, peaks)
        self.assertEqual([2, 1], [len(call.args[2]) for call in score.call_args_list])
        self.assertEqual(["task/test/2"], progress["question_ids"])
        self.assertEqual(17, progress["max_key_tokens"])
        self.assertEqual(20, peaks["peak_allocated_bytes"])


class CorrectnessGateTests(unittest.TestCase):
    def test_plan_covers_prefix_and_batch_strata_for_each_seed(self):
        from mmlu_parity import correctness_plan

        jobs = [dict(task=f"t{i}", seed=seed, prefix_tokens=100 + i, batches=[
            dict(begin=0, max_query_tokens=5, padded_tokens=0),
            dict(begin=4, max_query_tokens=10, padded_tokens=2),
            dict(begin=8, max_query_tokens=8, padded_tokens=6),
        ]) for seed in range(3) for i in range(4)]
        cases = correctness_plan(jobs, 4)["cases"]
        self.assertEqual(27, len(cases))
        self.assertEqual({0, 1, 2}, {case["seed"] for case in cases})
        self.assertEqual({100, 102, 103}, {case["prefix_tokens"] for case in cases})
        self.assertEqual({0, 4, 8}, {case["begin"] for case in cases})

    def test_gate_recomputes_decision_and_rejects_wrong_scope(self):
        from mmlu_parity import require_correctness, validate_policy

        case = dict(question_ids=["q"], gold=[0], answer_token_counts=[[1] * 4])
        policy = validate_policy(dict(atol=0.001, rtol=0, basis="synthetic test fixture"))
        contract = dict(scope=["task/0"], validation_plan={"cases": [case]}, policy=policy)
        args = ([{"id": "q", "answer": 0}], [[([], 0, 1)] * 4], [[0.1, 0.2, 0.3, 0.4]])
        thresholds = dict(parity_atol=policy["atol"], parity_rtol=policy["rtol"])
        stats, rows = summarize(*args, [[0.10001, 0.2, 0.3, 0.4]], thresholds)
        artifact = dict(status="passed", contract=contract,
                        results=[dict(case=case, summary=stats, rows=rows)])
        require_correctness(artifact, contract)
        with self.assertRaisesRegex(ValueError, "scope"):
            require_correctness(artifact, dict(contract, scope=["task/1"]))
        with self.assertRaisesRegex(ValueError, "did not pass"):
            require_correctness(dict(artifact, status="failed"), contract)
        with self.assertRaisesRegex(ValueError, "scoring inputs"):
            require_correctness(dict(artifact, results=[
                dict(case=case, summary=stats, rows=[dict(rows[0], gold=1)])
            ]), contract)
        stats, rows = summarize(*args, [[0.3, 0.2, 0.3, 0.4]], thresholds)
        artifact["results"] = [dict(case=case, summary=stats, rows=rows)]
        with self.assertRaisesRegex(ValueError, "candidate or prediction"):
            require_correctness(artifact, contract)
        rows[0]["cached_nll"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            require_correctness(artifact, contract)

    def test_paired_changes_report_direction(self):
        from mmlu_parity import paired_changes
        from run_mmlu import baseline

        test = [{"id": "q", "answer": 1}]
        reference = baseline([[0, 1, 2, 3]], test, {})
        tuned = baseline([[1, 0, 2, 3]], test, {})
        paired = paired_changes(reference, tuned)
        self.assertEqual(100, paired["accuracy_improvement_percentage_points"])
        self.assertEqual(1, paired["counts"]["improved"])
        with self.assertRaisesRegex(ValueError, "inputs differ"):
            paired_changes(reference, baseline([[1, 0, 2, 3]], [{"id": "other", "answer": 1}], {}))

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "requires local torch and transformers")
    def test_bf16_report_precedes_adaptation_and_keeps_four_baselines(self):
        import json
        from contextlib import contextmanager
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import torch
        from run_mmlu import run_job

        test = [{"id": "q", "answer": 0}]
        candidates = [[([1, 2], 1, 2)] * 4]
        model = SimpleNamespace(parameters=lambda: iter([torch.zeros(1)]))
        prefix = SimpleNamespace(original_length=1)
        metrics = dict(wall_seconds=1, peak_allocated_bytes=2, peak_reserved_bytes=3)
        scores = [([[0, 1, 2, 3]], {}), ([[1, 0, 2, 3]], {}),
                  ([[0, 1, 2, 3]], {}), ([[0, 1, 2, 3]], {})]

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bf16_parity.json"

            def adapt_after_report(*args):
                report = json.loads(path.read_text())
                self.assertEqual(["q"], report["summary"]["prediction_mismatch_question_ids"])
                self.assertEqual(2, report["summary"]["candidates_outside_tolerance"])
                return prefix, metrics

            @contextmanager
            def measure_fixture(device, fields):
                yield
                fields.update(metrics)

            with patch("llama_ctkv.measure", measure_fixture), \
                    patch("run_mmlu.encode_job", return_value=([1], [], [1], [-1], candidates)), \
                    patch("run_mmlu.checked_prefix", return_value=prefix), \
                    patch("torch.cuda.empty_cache"), patch("run_mmlu.score", side_effect=scores), \
                    patch("llama_ctkv.adapt", side_effect=adapt_after_report):
                result = run_job(model, None, [], test, dict(parity_atol=0.05, parity_rtol=0.01),
                                 0, False, path)
            self.assertEqual({"zero_shot", "direct_icl", "cached_icl", "full_ctkv"}, set(result["baselines"]))
            self.assertEqual(100, result["paired_comparisons"]["cached_icl"]["accuracy_improvement_percentage_points"])

    def test_calibration_and_correctness_must_use_same_batch(self):
        from mmlu_parity import require_calibration

        contract = dict(version=2, model="m", model_revision="m-sha", dataset="d",
                        dataset_revision="d-sha", implementation_sha256="code",
                        environment={}, precision="fp32", backend="sdpa_math",
                        tf32_matmul=False, tf32_cudnn=False,
                        validation_plan={"question_batch_size": 1, "cases": [{"id": "calibration"}]})
        artifact = dict(contract=contract, status="calibration", results=[{"case": {"id": "calibration"}}])
        require_calibration(artifact, contract)
        with self.assertRaisesRegex(ValueError, "differs from calibration"):
            require_calibration(artifact, dict(contract, validation_plan={"question_batch_size": 4}))
        with self.assertRaisesRegex(ValueError, "did not complete"):
            require_calibration(dict(artifact, status="failed"), contract)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires local torch")
    def test_fp32_scores_at_override_and_oom_artifact_is_rejected(self):
        from contextlib import nullcontext
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import torch
        from mmlu_data import digest
        from mmlu_parity import require_correctness
        from run_mmlu import validate_fp32

        test = [{"id": "q", "answer": 0}]
        candidates = [[([1, 2], 1, 2)] * 4]
        case = dict(task="t", seed=0, begin=0, question_ids=["q"],
                    tokens_sha256=digest([[1], candidates]))
        contract = dict(model_revision="m-sha", validation_plan={"question_batch_size": 1, "cases": [case]},
                        policy={"atol": 0.001, "rtol": 0})
        job = dict(task="t", seed=0, demos=[], test=test)
        production = {"eval_question_batch_size": 4, "microbatch_size": 8}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "failed.json"
            with patch("run_mmlu.load_model"), patch("run_mmlu.checked_prefix"), \
                    patch("run_mmlu.encode_job", return_value=([1], [], [1], [-1], candidates)), \
                    patch("torch.nn.attention.sdpa_kernel", return_value=nullcontext()), \
                    patch("run_mmlu.score", side_effect=[
                        ([[0, 1, 2, 3]], {}), torch.cuda.OutOfMemoryError("test OOM"),
                    ]) as score:
                with self.assertRaisesRegex(torch.cuda.OutOfMemoryError, "test OOM"):
                    validate_fp32(path, contract, [job], production, None, calibration_only=False)
            self.assertEqual([1, 1], [call.args[3]["eval_question_batch_size"] for call in score.call_args_list])
            self.assertEqual(4, production["eval_question_batch_size"])
            self.assertEqual(8, production["microbatch_size"])
            report = json.loads(path.read_text())
            self.assertEqual("failed", report["status"])
            self.assertEqual("direct_icl", report["failure"]["stage"])
            self.assertEqual(case, report["failure"]["case"])
            with self.assertRaisesRegex(ValueError, "did not pass"):
                require_correctness(report, contract)
