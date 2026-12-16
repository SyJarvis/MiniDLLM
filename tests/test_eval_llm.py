"""CPU compatibility and CLI device validation for single-question inference."""
import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import eval_llm
from evaluation import eval_sft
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
        with patch.object(model, "forward", wraps=model.forward) as forward:
            eval_llm.answer_question(model, tokenizer, "hello", 4, confidence_threshold=0.0)
        forward.assert_called_once()

        def eos_logits(tokens, t, **kwargs):
            scores = torch.zeros(*tokens.shape, cfg.vocab_size)
            scores[:, 3, tokenizer.eos_token_id] = 20
            return scores

        for options, calls in [({}, 1), ({"early_eos": False}, 4)]:
            with patch.object(model, "forward", side_effect=eos_logits) as forward:
                answer = eval_llm.answer_question(model, tokenizer, "hello", 4, confidence_threshold=0.9, **options)
            self.assertEqual(answer, "[]")
            self.assertEqual(forward.call_count, calls)

    def test_batch_sft_reports_and_forwards_early_eos(self):
        for early in (True, False):
            model = SimpleNamespace(config=SimpleNamespace(max_seq_len=32),
                                    parameters=lambda: iter([torch.empty(0)]),
                                    generate_blockwise=Mock(return_value=torch.tensor([3, 4, 5, 6, 2])))
            args = ["--weight", "mock.pt", "--tokenizer", "tok", "--question", "A", "--question", "B"]
            with patch.object(eval_sft, "load_sft_model", return_value=(model, Tokenizer())), \
                    patch.object(torch, "set_num_threads"), contextlib.redirect_stdout(io.StringIO()):
                report = eval_sft.main(args if early else args + ["--no-early-eos"])
            self.assertIs(report["summary"]["early_eos"], early)
            self.assertEqual([row["answer"] for row in report["results"]], ["[6]", "[6]"])
            for call in model.generate_blockwise.call_args_list:
                self.assertIs(call.kwargs.get("early_eos", True), early)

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

    def test_confidence_validation_precedes_loading_and_tokenization(self):
        for value in ("nan", "inf", "-inf", "-0.01", "1.01"):
            with self.subTest(value=value):
                self.check_cli_error([f"--confidence-threshold={value}"], "--confidence-threshold")
                with self.assertRaisesRegex(ValueError, "--confidence-threshold"):
                    eval_llm.answer_question(None, None, "hello", 4, confidence_threshold=float(value))
        self.check_cli_error(["--confidence-threshold", "0", "--editing-threshold", "0.1"],
                             "--editing-threshold")
        with self.assertRaisesRegex(ValueError, "--editing-threshold"):
            eval_llm.answer_question(None, None, "hello", 4, confidence_threshold=0, editing_threshold=0.1)

    def test_confidence_cli_forwarding_and_default_compatibility(self):
        baseline = dict(eval_llm.DECODE)
        for interactive, threshold, early in [(False, None, True), (False, 0.0, True), (True, 0.9, True),
                                              (True, 1.0, True), (False, None, False), (True, 0.9, False)]:
            with self.subTest(interactive=interactive, threshold=threshold, early=early):
                model = SimpleNamespace(config=SimpleNamespace(max_seq_len=32),
                                        parameters=lambda: iter([torch.empty(0)]),
                                        generate_blockwise=Mock(return_value=torch.tensor([3, 4, 5, 6, 2])))
                argv = ["eval_llm.py", "--weight", "mock.pt", "--max-new-tokens", "4"]
                expected = dict(baseline, gen_len=4, eos_token_id=2)
                if not interactive:
                    argv += ["--prompt", "hello"]
                if not early:
                    argv += ["--no-early-eos"]
                    expected["early_eos"] = False
                if threshold is not None:
                    argv += ["--confidence-threshold", str(threshold),
                             "--editing-threshold", "0", "--repetition-penalty", "1.1"]
                    expected.update(confidence_threshold=threshold, editing_threshold=0.0, repetition_penalty=1.1)
                output = io.StringIO()
                with patch.object(sys, "argv", argv), patch.object(torch, "set_num_threads"), \
                        patch.object(eval_llm, "load_sft_model", return_value=(model, Tokenizer())), \
                        patch("builtins.input", side_effect=["hello", "/exit"]) as read, \
                        contextlib.redirect_stdout(output):
                    eval_llm.main()
                self.assertEqual(read.call_count, 2 if interactive else 0)
                model.generate_blockwise.assert_called_once()
                self.assertEqual(model.generate_blockwise.call_args.kwargs, expected)
                self.assertIn("[6]", output.getvalue())
                self.assertEqual(eval_llm.DECODE, baseline)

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
