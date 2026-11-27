"""CPU compatibility and CLI device validation for single-question inference."""
import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import eval_llm
from minidllm.model import MiniDLLM


class Tokenizer:
    eos_token_id = 2

    def apply_chat_template(self, *args, **kwargs):
        return [3, 4, 5]

    def decode(self, ids, **kwargs):
        return repr(ids)


class TestEvalLLM(unittest.TestCase):
    def test_cpu_matches_previous_decode(self):
        torch.manual_seed(42)
        cfg = SimpleNamespace(vocab_size=32, mask_token_id=31, d_model=32,
                              n_layers=1, n_heads=4, head_dim=8, max_seq_len=32,
                              dropout=0.0, norm_eps=1e-6, rope_theta=10000.0,
                              mask_schedule="linear")
        model = MiniDLLM(cfg).float().eval()
        tokenizer = Tokenizer()
        with torch.inference_mode():
            old = model.generate_blockwise(
                torch.tensor([3, 4, 5], dtype=torch.long),
                **dict(eval_llm.DECODE, gen_len=4, eos_token_id=2))
        ids = old[3:].tolist()
        if ids and ids[-1] == 2:
            ids.pop()
        self.assertEqual(eval_llm.answer_question(model, tokenizer, "hello", 4), repr(ids))
        self.assertEqual(next(model.parameters()).device.type, "cpu")
        self.assertEqual(next(model.parameters()).dtype, torch.float32)

    def check_cli_error(self, options, expected):
        stderr = io.StringIO()
        with patch.object(sys, "argv", ["eval_llm.py", "--weight", "missing.pt", *options]), \
                patch.object(eval_llm.torch, "load") as load, \
                contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as exc:
            eval_llm.main()
        self.assertEqual(exc.exception.code, 2)
        self.assertIn(expected, stderr.getvalue())
        load.assert_not_called()

    def test_cuda_unavailable_is_clear(self):
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.check_cli_error(["--device", "cuda"], "CUDA is unavailable")

    def test_invalid_device(self):
        self.check_cli_error(["--device", "mps"], "invalid choice")

    def test_existing_parameter_validation(self):
        for options, expected in [(["--max-new-tokens", "0"], "--max-new-tokens"),
                                  (["--threads", "0"], "--threads"),
                                  (["--editing-threshold", "nan"], "--editing-threshold"),
                                  (["--repetition-penalty", "0.5"], "--repetition-penalty")]:
            with self.subTest(options=options):
                self.check_cli_error(options, expected)

    def test_cpu_remains_default(self):
        class StopBeforeCheckpoint(Exception):
            pass

        with patch.object(sys, "argv", ["eval_llm.py", "--weight", "missing.pt"]), \
                patch.object(torch.cuda, "is_available", side_effect=AssertionError("unexpected CUDA probe")), \
                patch.object(torch, "load", side_effect=StopBeforeCheckpoint), \
                self.assertRaises(StopBeforeCheckpoint):
            eval_llm.main()


if __name__ == "__main__":
    unittest.main()
