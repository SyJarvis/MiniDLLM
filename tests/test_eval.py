import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import torch

import eval as evaluator
from config import MiniDLLMConfig
from data import MiniDLLMData
from model import MiniDLLM


def small_config(**kwargs):
    kwargs.setdefault("device", "cpu")
    return MiniDLLMConfig(vocab_size=4, mask_token_id=3, d_model=8,
                          n_layers=1, n_heads=2, head_dim=4,
                          max_seq_len=8, **kwargs)


class FixedLogits(torch.nn.Module):
    mask_sequence = MiniDLLM.mask_sequence

    def __init__(self):
        super().__init__()
        self.config = small_config()
        self.masks = []

    def mask_sequence(self, ids, t, valid_mask):
        masked, prediction_mask = MiniDLLM.mask_sequence(self, ids, t, valid_mask)
        self.masks.append((prediction_mask.clone(), valid_mask.clone()))
        return masked, prediction_mask

    def forward(self, ids, t):
        logits = torch.zeros((*ids.shape, 4), device=ids.device)
        logits[:, :, 1] = 2.0
        return logits


class EvalTests(unittest.TestCase):
    def test_raw_row_offset_excludes_training_and_scans_invalid_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "corpus.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for i in range(500000):
                    f.write(json.dumps({"text": f"train-{i}"}) + "\n")
                f.write("\n")                           # raw row 500000
                f.write("bad json\n")                     # raw row 500001
                f.write('{"text": "short"}\n')           # raw row 500002
                f.write('{"text": "eval-a"}\n')          # raw row 500003
                f.write('{"text": "eval-b"}\n')          # raw row 500004
                f.write('{"text": "outside"}\n')         # raw row 500005

            data = MiniDLLMData.__new__(MiniDLLMData)
            data.config = small_config()
            data.encode = lambda text, max_len=None: ([1] * 3 if text == "short"
                                                       else [2] * 4 if text == "eval-a"
                                                       else [1] * 4)
            eval_rows = data.pretrain_sequences(path, max_rows=5, start_row=500000)
            train_rows = data.pretrain_sequences(path, max_rows=3)
            self.assertEqual([seq.tolist() for seq in eval_rows], [[2] * 4, [1] * 4])
            self.assertEqual([seq.tolist() for seq in train_rows], [[1] * 4] * 3)
            self.assertEqual(data.pretrain_sequences(path, max_rows=2,
                                                     start_row=500000), [])
            self.assertEqual(data.pretrain_sequences(path, max_rows=20,
                                                     start_row=500006), [])

    def test_deterministic_token_weighted_metrics_exclude_padding(self):
        sequences = [torch.tensor([1, 2, 1, 2]),
                     torch.tensor([2, 1, 2, 1, 2, 1, 2])]
        model = FixedLogits()
        first = evaluator.evaluate(model, sequences, model.config, batch_size=2,
                                   seed=11)
        first_masks = [mask.clone() for mask, _ in model.masks]
        model.masks.clear()
        second = evaluator.evaluate(model, sequences, model.config, batch_size=2,
                                    seed=11)
        self.assertEqual(first, second)
        self.assertTrue(all(torch.equal(a, b[0]) for a, b in
                            zip(first_masks, model.masks)))
        for mask, valid in model.masks:
            self.assertFalse((mask & ~valid).any().item())
        for fraction, count in [(0.3, 3), (0.5, 6), (0.7, 8)]:
            metrics = first[fraction]
            self.assertEqual(metrics["tokens"], count)
            self.assertTrue(math.isfinite(metrics["loss"]))
            self.assertGreaterEqual(metrics["top1"], 0)
            self.assertLessEqual(metrics["top1"], 1)
            targets = torch.stack([torch.nn.functional.pad(seq, (0, 8 - len(seq)),
                                                           value=3) for seq in sequences])
            index = evaluator.MASK_FRACTIONS.index(fraction)
            n_correct = (targets[first_masks[index]] == 1).sum().item()
            self.assertAlmostEqual(metrics["top1"], n_correct / count)
            self.assertAlmostEqual(metrics["loss"],
                                   math.log(math.exp(2) + 3) - 2 * n_correct / count,
                                   places=6)
        self.assertFalse(model.training)

    def test_cli_empty_data_and_incompatible_checkpoint(self):
        class StubData:
            def __init__(self, cfg):
                pass

            def pretrain_sequences(self, **kwargs):
                return []

        with mock.patch.object(evaluator, "MiniDLLMData", StubData), \
             mock.patch.object(sys, "argv", ["eval.py", "--ckpt", "missing.pt"]), \
             redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                evaluator.main()
        self.assertIn("no evaluation sequences found", err.getvalue())

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "wrong.pt")
            torch.save({"unexpected": torch.ones(1)}, path)

            calls = []

            class OneSequence(StubData):
                def pretrain_sequences(self, **kwargs):
                    calls.append(kwargs)
                    return [torch.tensor([1, 1, 2, 2])]

            with mock.patch.object(evaluator, "MiniDLLMData", OneSequence), \
                 mock.patch.object(evaluator, "MiniDLLMConfig", small_config), \
                 mock.patch.object(sys, "argv", ["eval.py", "--ckpt", path]), \
                 redirect_stderr(io.StringIO()) as err:
                with self.assertRaises(SystemExit):
                    evaluator.main()
            self.assertIn("cannot load checkpoint", err.getvalue())
            self.assertEqual(calls[0]["start_row"], 500000)
            self.assertEqual(calls[0]["max_rows"], 200)

            good_path = os.path.join(tmp, "quick.pt")
            torch.save(MiniDLLM(small_config()).state_dict(), good_path)
            with mock.patch.object(evaluator, "MiniDLLMData", OneSequence), \
                 mock.patch.object(evaluator, "MiniDLLMConfig", small_config), \
                 mock.patch.object(sys, "argv", ["eval.py", "--ckpt", good_path]), \
                 redirect_stdout(io.StringIO()) as output:
                evaluator.main()
            self.assertEqual(output.getvalue().count("mask="), 3)
            self.assertIn("500000, 500200", output.getvalue())

    def test_cli_rejects_training_overlap(self):
        with mock.patch.object(sys, "argv", ["eval.py", "--ckpt", "x.pt",
                                            "--start_row", "199"]), \
             redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                evaluator.main()
        self.assertIn("must be >= 500000", err.getvalue())


if __name__ == "__main__":
    unittest.main()
