"""Offline protocol tests and optional tiny Llama CPU checks."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mmlu_data import encode_candidates, encode_demos, make_manifest
from run_mmlu import DEFAULT_CONFIG, baseline, lock_output, validate_settings, verify_parity


class ToyTokenizer:
    bos_token_id = 1

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return [ord(char) for char in text]


def example(question):
    return {"question": question, "subject": "abstract_algebra", "choices": ["1", "2", "3", "4"], "answer": 1}


class ProtocolTests(unittest.TestCase):
    def test_manifest_orders_and_leakage(self):
        test = example("Test  question")
        overlap = dict(example(" Ｔｅｓｔ question "), choices=["4", "3", "2", "1"])
        splits = {"dev": [example("Dev"), overlap],
                  "validation": [example("DEV")] + [example(f"Pool {n}") for n in range(25)],
                  "test": [test]}
        run = lambda seed: make_manifest("abstract_algebra", seed, "revision", splits)
        first, demos, _ = run(0)
        self.assertEqual(first, run(0)[0])
        self.assertEqual(16, len(set(first["demo_ids"])))
        self.assertEqual(16, len(demos))
        self.assertEqual(2, len(first["excluded_demo_rows"]))
        for seed in (1, 2):
            manifest = run(seed)[0]
            self.assertNotEqual(first["demo_ids"], manifest["demo_ids"])
            self.assertEqual(first["eval_sha256"], manifest["eval_sha256"])
        with self.assertRaisesRegex(ValueError, "only 26 eligible"):
            make_manifest("abstract_algebra", 0, "revision", splits, shots=27)

    def test_token_spans(self):
        row = dict(example("Sample"), id="demo")
        tokenizer = ToyTokenizer()
        candidates = encode_candidates(tokenizer, row)
        self.assertEqual(4, len(candidates))
        for choice, (tokens, start, end) in zip(row["choices"], candidates):
            self.assertEqual([ord(" "), ord(choice)], tokens[start:end])
        bos, [demo] = encode_demos(tokenizer, [row])
        self.assertEqual([1], bos)
        tokens, start, end = demo
        self.assertEqual(candidates[1], (tokens[:end], start, end))
        self.assertEqual([10, 10], tokens[end:])

    def test_parity_and_accuracy(self):
        settings = {"parity_atol": 0.05, "parity_rtol": 0.01}
        direct = [[1.0, 1.02, 2.0, 3.0]]
        cached = [[1.01, 1.0, 2.0, 3.0]]
        self.assertEqual([0], verify_parity(cached, direct, settings)["near_tie_prediction_disagreements"])
        self.assertEqual(1, baseline(cached, [dict(example("Sample"), id="q")], {})["accuracy"])
        with self.assertRaisesRegex(ValueError, "outside tolerance"):
            verify_parity([[1.0, 2.0, 2.0, 3.0]], direct, settings)

    def test_config_and_output_lock(self):
        settings = json.loads(DEFAULT_CONFIG.read_text())
        validate_settings(settings)
        self.assertEqual(30, len(set(settings["tasks"])))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "manifest.json"
            lock_output(path, {"ids": [1, 2]})
            lock_output(path, {"ids": [1, 2]})
            with self.assertRaisesRegex(ValueError, "different run"):
                lock_output(path, {"ids": [2, 1]})


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                     "requires local torch and transformers")
class TinyLlamaTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(0)
        config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=24,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
        config._attn_implementation = "sdpa"
        self.model = LlamaForCausalLM(config).eval().requires_grad_(False)
        self.prefix_tokens = [1, 3, 4, 5, 6, 7, 8]
        self.demos = [([3, 4, 5], 1, 2), ([6, 7, 8], 1, 2)]
        self.owner = [-1, 0, 0, 0, 1, 1, 1]
        self.settings = dict(microbatch_size=1, gradient_accumulation=2, learning_rate=0.003,
                             optimization_steps=2, token_dropout=0.1, gradient_clip_norm=1.0)

    def test_cache_parity_loo_and_adaptation(self):
        import torch
        from llama_ctkv import adapt, answer_losses, construct_prefix, training_mask

        prefix = construct_prefix(self.model, self.prefix_tokens)
        cached = answer_losses(self.model, prefix, [([9, 10, 11], 1, 3)])
        direct = answer_losses(self.model, None, [(self.prefix_tokens + [9, 10, 11], 8, 10)])
        torch.testing.assert_close(cached, direct, atol=1e-6, rtol=1e-5)

        for pair in prefix.layers:
            for tensor in pair:
                tensor.requires_grad_(True)
        visible = training_mask(torch.tensor(self.owner), [0], torch.Generator().manual_seed(0), 0.0)
        answer_losses(self.model, prefix, self.demos[:1], visible)[0].sum().backward()
        for pair in prefix.layers:
            for tensor in pair:
                self.assertEqual(0, tensor.grad[:, :, 1:4].count_nonzero().item())
                self.assertGreater(tensor.grad[:, :, 4:].count_nonzero().item(), 0)

        before = [[tensor.detach().clone() for tensor in pair] for pair in prefix.layers]
        calls = []
        original_backward = torch.Tensor.backward

        class CountingAdam(torch.optim.Adam):
            def step(self, *args, **kwargs):
                calls.append("step")
                return super().step(*args, **kwargs)

            def zero_grad(self, *args, **kwargs):
                calls.append("zero_grad")
                return super().zero_grad(*args, **kwargs)

        def counted_backward(tensor, *args, **kwargs):
            calls.append("backward")
            return original_backward(tensor, *args, **kwargs)

        with patch.object(torch.optim, "Adam", CountingAdam), patch.object(torch.Tensor, "backward", counted_backward):
            tuned, stats = adapt(self.model, prefix, self.demos, self.owner, self.settings, 0, profile=True)
        self.assertEqual(["backward", "backward", "step", "zero_grad"] * 2, calls)
        self.assertEqual(2, stats["optimizer_steps"])
        self.assertEqual(4, stats["backward_calls"])
        for old, new in zip(before[0], tuned.layers[0]):
            self.assertFalse(torch.equal(old, new))

    def test_base_weights_exactly_unchanged_after_adaptation(self):
        import torch
        from llama_ctkv import adapt, construct_prefix

        before = {name: param.detach().clone() for name, param in self.model.named_parameters()}
        prefix = construct_prefix(self.model, self.prefix_tokens)
        adapt(self.model, prefix, self.demos, self.owner, self.settings, 0)
        for name, param in self.model.named_parameters():
            with self.subTest(parameter=name):
                self.assertFalse(param.requires_grad)
                self.assertIsNone(param.grad)
                self.assertTrue(torch.equal(before[name], param))
