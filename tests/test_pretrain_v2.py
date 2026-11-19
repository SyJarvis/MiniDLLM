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

import pretrain_v2
from config import MiniDLLMConfig


class FakeData:
    def __init__(self, cfg):
        # 4 tokens per row: length >= 2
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
        self.cfg = cfg
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.batches = []
        self.t_sizes = []
        self.generate_kwargs = {}

    def sample_t(self, batch_size, device):
        self.t_sizes.append(batch_size)
        return torch.ones(batch_size, device=device)

    def mask_sequence(self, ids, t, valid_mask):
        return ids, valid_mask

    def forward_loss(self, masked_ids, prediction_mask, ids, t):
        self.batches.append(ids[:, 0].tolist())
        return self.weight.square()

    def generate(self, prompt, **kwargs):
        self.generate_kwargs = kwargs
        return prompt


class TestPretrainV2(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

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

        original_optimizer = pretrain_v2.build_optimizer

        def optimizer_factory(model, cfg):
            opt = original_optimizer(model, cfg)
            original_step = opt.step

            def step():
                lrs.append(opt.param_groups[0]["lr"])
                return original_step()

            opt.step = step
            return opt

        args = ["pretrain_v2.py", "--device", "cpu", *extra_args]
        if output is not None:
            args.extend(["--out", output])
        with mock.patch.object(sys, "argv", args), \
             mock.patch.object(pretrain_v2, "MiniDLLMConfig", side_effect=config_factory), \
             mock.patch.object(pretrain_v2, "MiniDLLMData", side_effect=data_factory), \
             mock.patch.object(pretrain_v2, "MiniDLLM", side_effect=model_factory), \
             mock.patch.object(pretrain_v2, "build_optimizer", side_effect=optimizer_factory), \
             redirect_stdout(io.StringIO()) as output_log:
            pretrain_v2.main()
        return (config_instances[0], data_instances[0], model_instances[0],
                lrs, output_log.getvalue())

    # 1. CLI Argument Parsing
    def test_cli_argument_parsing(self):
        out_ckpt = os.path.join(self.tmp.name, "custom_v2.pt")
        cfg, data, model, lrs, log = self.run_training(
            [
                "--max_rows", "20",
                "--max_steps", "2",
                "--batch_size", "4",
                "--epochs", "1",
                "--lr", "1e-4",
                "--model_version", "v2-custom",
                "--rope_theta", "50000.0",
            ],
            rows=20,
            output=out_ckpt,
        )
        self.assertEqual(data.max_rows, 20)
        self.assertEqual(cfg.batch_size, 4)
        self.assertEqual(cfg.lr, 1e-4)
        self.assertEqual(cfg.max_steps, 2)
        self.assertEqual(cfg.model_version, "v2-custom")
        self.assertEqual(cfg.rope_theta, 50000.0)
        self.assertEqual(cfg.pretrain_ckpt, out_ckpt)
        self.assertEqual(model.generate_kwargs.get("gen_len"), 32)
        self.assertEqual(model.generate_kwargs.get("steps"), 32)
        self.assertEqual(model.generate_kwargs.get("temperature"), 0.9)
        self.assertEqual(model.generate_kwargs.get("editing_threshold"), 0.3)

    # 2. Pretraining loop for 2 steps on dummy dataset
    def test_pretraining_loop_2_steps(self):
        out_ckpt = os.path.join(self.tmp.name, "loop_2steps.pt")
        cfg, data, model, lrs, log = self.run_training(
            ["--batch_size", "2", "--max_steps", "2"],
            rows=5,
            output=out_ckpt,
        )
        self.assertEqual(len(model.t_sizes), 2)
        self.assertEqual(model.t_sizes, [2, 2])
        self.assertEqual(len(lrs), 2)
        self.assertIn("step 2/2", log)
        self.assertTrue(os.path.isfile(out_ckpt))

    # 3. Checkpoint creation and loading with actual MiniDLLM v2 model
    def test_checkpoint_creation_and_loading_real_v2_model(self):
        tmp_dir = self.tmp.name
        out_ckpt = os.path.join(tmp_dir, "real_model_ckpt.pt")

        class SmallV2Config:
            def __init__(self):
                self.vocab_size = 32
                self.mask_token_id = 31
                self.d_model = 16
                self.n_layers = 1
                self.n_heads = 2
                self.head_dim = 8
                self.max_seq_len = 16
                self.batch_size = 2
                self.max_steps = 2
                self.dropout = 0.0
                self.norm_eps = 1e-6
                self.rope_theta = 10000.0
                self.mask_schedule = "linear"
                self.weight_decay = 0.01
                self.lr = 1e-3
                self.warmup_steps = 1
                self.grad_clip = 1.0
                self.log_every = 1
                self.seed = 42
                self.device = "cpu"
                self.out_dir = tmp_dir
                self.pretrain_ckpt = out_ckpt
                self.data_path = "dummy"

        small_cfg = SmallV2Config()

        class SmallData:
            def __init__(self, cfg):
                self.cfg = cfg
            def pretrain_sequences(self, data_path, max_rows):
                return [torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]) for _ in range(4)]
            def encode(self, text, max_len):
                return [1, 2]
            def decode(self, ids):
                return "test"

        with mock.patch.object(sys, "argv", ["pretrain_v2.py", "--max_steps", "2", "--batch_size", "2", "--out", out_ckpt]), \
             mock.patch.object(pretrain_v2, "MiniDLLMConfig", return_value=small_cfg), \
             mock.patch.object(pretrain_v2, "MiniDLLMData", return_value=SmallData(small_cfg)), \
             redirect_stdout(io.StringIO()):
            pretrain_v2.main()

        self.assertTrue(os.path.isfile(out_ckpt))

        # Test loading the checkpoint into a new instance of real MiniDLLM v2
        real_model_v2_cls = pretrain_v2.load_minidllm_v2()
        loaded_model = real_model_v2_cls(small_cfg)
        state_dict = torch.load(out_ckpt, map_location="cpu", weights_only=True)
        loaded_model.load_state_dict(state_dict)

        # Verify that loaded model can perform generation
        prompt = torch.tensor([1, 2], dtype=torch.long)
        out = loaded_model.generate(prompt, gen_len=4, steps=4, temperature=0.9, editing_threshold=0.3)
        self.assertEqual(len(out), 6)


if __name__ == "__main__":
    unittest.main()
