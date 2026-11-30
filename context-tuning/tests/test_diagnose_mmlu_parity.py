"""CPU checks for parity report metrics and diagnostic batch tracking."""
from types import SimpleNamespace
import unittest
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
