import collections
import io
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import torch

import pretrain
from config import MiniDLLMConfig


class FakeData:
    def __init__(self, cfg):
        self.rows = [torch.tensor([i, i, i, i]) for i in range(1, 66)]
        self.max_rows = None

    def pretrain_sequences(self, data_path, max_rows):
        self.max_rows = max_rows
        return self.rows[:max_rows]

    def encode(self, text, max_len):
        return [1, 2, 3, 4]

    def decode(self, ids):
        return "demo"


class FakeModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.batches = []
        self.t_sizes = []

    def sample_t(self, batch_size, device):
        self.t_sizes.append(batch_size)
        return torch.ones(batch_size)

    def mask_sequence(self, ids, t, valid_mask):
        return ids, valid_mask

    def forward_loss(self, masked_ids, prediction_mask, ids, t):
        self.batches.append(ids[:, 0].tolist())
        return self.weight.square()

    def generate(self, prompt, **kwargs):
        return prompt


class PretrainEpochTests(unittest.TestCase):
    def run_training(self, extra_args=(), rows=65, output=None):
        data_instances = []
        model_instances = []
        config_instances = []
        lrs = []

        def config_factory(**kwargs):
            cfg = MiniDLLMConfig(**kwargs)
            cfg.out_dir = self.tmp.name
            cfg.warmup_steps = 2
            cfg.log_every = 1
            config_instances.append(cfg)
            return cfg

        def data_factory(cfg):
            data = FakeData(cfg)
            data.rows = data.rows[:rows]
            data_instances.append(data)
            return data

        def model_factory(cfg):
            model = FakeModel(cfg)
            model_instances.append(model)
            return model

        original_optimizer = pretrain.build_optimizer

        def optimizer_factory(model, cfg):
            opt = original_optimizer(model, cfg)
            original_step = opt.step

            def step():
                lrs.append(opt.param_groups[0]["lr"])
                return original_step()

            opt.step = step
            return opt

        args = ["pretrain.py", "--device", "cpu", *extra_args]
        if output is not None:
            args.extend(["--out", output])
        with mock.patch.object(sys, "argv", args), \
             mock.patch.object(pretrain, "MiniDLLMConfig", side_effect=config_factory), \
             mock.patch.object(pretrain, "MiniDLLMData", side_effect=data_factory), \
             mock.patch.object(pretrain, "MiniDLLM", side_effect=model_factory), \
             mock.patch.object(pretrain, "build_optimizer", side_effect=optimizer_factory), \
             redirect_stdout(io.StringIO()) as output_log:
            pretrain.main()
        return (config_instances[0], data_instances[0], model_instances[0],
                lrs, output_log.getvalue())

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_defaults_cover_every_row_in_two_epochs_with_tail_batch(self):
        cfg, data, model, lrs, log = self.run_training()
        self.assertEqual(data.max_rows, 500000)
        self.assertEqual(cfg.batch_size, 32)
        self.assertEqual(cfg.lr, 3e-4)
        self.assertEqual(cfg.max_steps, None)
        self.assertEqual(model.t_sizes, [32, 32, 1] * 2)
        for epoch in (model.batches[:3], model.batches[3:]):
            self.assertEqual(collections.Counter(i for batch in epoch for i in batch),
                             collections.Counter(range(1, 66)))
        self.assertEqual(len(lrs), 6)
        self.assertAlmostEqual(lrs[0], cfg.lr / 2)
        self.assertAlmostEqual(lrs[1], cfg.lr)
        self.assertAlmostEqual(lrs[-1], cfg.lr * 0.5 * (1 + math.cos(math.pi * 3 / 4)))
        self.assertIn("step 6/6", log)
        self.assertTrue(os.path.isfile(cfg.pretrain_ckpt))
        self.assertTrue(cfg.pretrain_ckpt.startswith(self.tmp.name))

    def test_max_steps_caps_global_steps_without_entering_next_epoch(self):
        cfg, _, model, lrs, log = self.run_training(
            ["--batch_size", "2", "--epochs", "3", "--max_steps", "3"], rows=5,
            output=os.path.join(self.tmp.name, "capped.pt"))
        self.assertEqual(model.t_sizes, [2, 2, 1])
        self.assertEqual(collections.Counter(i for batch in model.batches for i in batch),
                         collections.Counter(range(1, 6)))
        self.assertEqual(len(lrs), 3)
        self.assertAlmostEqual(lrs[-1], cfg.lr)
        self.assertIn("step 3/3", log)

    def test_max_steps_can_stop_mid_epoch(self):
        _, _, model, lrs, log = self.run_training(
            ["--batch_size", "2", "--max_steps", "2"], rows=5)
        self.assertEqual(model.t_sizes, [2, 2])
        self.assertEqual(len(set(i for batch in model.batches for i in batch)), 4)
        self.assertEqual(len(lrs), 2)
        self.assertIn("step 2/2", log)

    def test_existing_checkpoint_is_not_overwritten(self):
        target = os.path.join(self.tmp.name, "existing.pt")
        with open(target, "wb") as f:
            f.write(b"existing weights")
        with redirect_stderr(io.StringIO()) as errors:
            with self.assertRaisesRegex(SystemExit, "2"):
                self.run_training(output=target)
        self.assertIn("checkpoint already exists", errors.getvalue())
        with open(target, "rb") as f:
            self.assertEqual(f.read(), b"existing weights")

    def test_empty_dataset_is_rejected(self):
        with redirect_stderr(io.StringIO()) as errors:
            with self.assertRaisesRegex(SystemExit, "2"):
                self.run_training(rows=0)
        self.assertIn("no training sequences found", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
