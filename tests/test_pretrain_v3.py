import contextlib
import hashlib
import io
import itertools
import json
import math
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import pretrain_v3
from config import MiniDLLMConfig


class TinyData:
    def __init__(self, cfg):
        self.config = cfg

    def encode(self, text, max_len):
        return [ord(char) % 20 + 1 for char in text][:max_len]


def tiny_config(**kwargs):
    cfg = MiniDLLMConfig(**kwargs)
    cfg.vocab_size = 32
    cfg.mask_token_id = 31
    cfg.d_model = 16
    cfg.n_layers = 1
    cfg.n_heads = 2
    cfg.head_dim = 8
    cfg.max_seq_len = 32
    cfg.warmup_steps = 1
    cfg.log_every = 1
    return cfg


class TestPretrainV3(unittest.TestCase):
    def test_windows_and_mask_schedule(self):
        dataset = pretrain_v3.BlockDataset([[1, 2, 3, 4, 5, 6]], 3, 31)
        with mock.patch.object(pretrain_v3.random, "randint", return_value=2):
            for epoch in (0, 1):
                dataset.epoch = epoch
                for index in (0, 1):
                    window = dataset[index]
                    full = epoch % 2 == index % 2
                    self.assertEqual(window[2].sum().item(), 3 if full else 2)
                    self.assertAlmostEqual(window[3].item(), 1 if full else 2 / 3)
                    self.assertFalse(window[2][0, :2].any())
                    self.assertEqual(window[4], 5)

        dataset = pretrain_v3.BlockDataset([[1, 2, 3, 4]], 3, 31)
        with mock.patch.object(pretrain_v3.random, "randint", side_effect=lambda low, high: high):
            for epoch, index in ((0, 1), (1, 0)):
                dataset.epoch = epoch
                partial = dataset[index]
                self.assertEqual(partial[4], 4)
                self.assertEqual(partial[2].sum().item(), 1)
                self.assertEqual(partial[3].item(), 0.5)

        dataset = pretrain_v3.BlockDataset([[1, 2, 3, 4]], 1, 31)
        with mock.patch.object(pretrain_v3.random, "randint", return_value=3):
            for epoch in (0, 1):
                dataset.epoch = epoch
                for index in (0, 1):
                    one = dataset[index]
                    self.assertEqual(one[2].sum().item(), 1)
                    self.assertEqual(one[3].item(), 1.0)

    def test_collate_valid_is_length_not_mask_id_and_row_loss(self):
        first = pretrain_v3.build_block_sample(torch.tensor([1, 31, 3, 4, 5]), 2, 2, [0], 31)
        second = pretrain_v3.build_block_sample(torch.tensor([1, 2, 3, 4, 5, 6]), 3, 3, [0, 1, 2], 31)
        batch = pretrain_v3.collate_blocks([first, second], 31)
        self.assertTrue(batch[4][0, 1])
        self.assertFalse(batch[4][0, 4])

        class Fixed(torch.nn.Module):
            def forward(self, inputs, times, key_valid):
                self.valid = key_valid
                logits = torch.zeros(*inputs.shape, 32)
                logits[0, 2, 3] = 8
                return logits

        model = Fixed()
        loss = pretrain_v3.block_loss(model, batch, "cpu")
        per = torch.nn.functional.cross_entropy(model(batch[0], batch[3], batch[4])[batch[2]],
                                                batch[1][batch[2]], reduction="none")
        self.assertAlmostEqual(loss.item(), ((per[0]) + per[1:].mean()).item() / 2, places=5)

    def test_split_disjoint_even_with_duplicate_after_boundary(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "rows.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"text": "train word"}) + "\n")
                f.write((json.dumps({"text": "skip word"}) + "\n") * 499999)
                f.write(json.dumps({"text": "train word"}) + "\n")
                f.write(json.dumps({"text": "skip word"}) + "\n")
                f.write(json.dumps({"text": "held word"}) + "\n")
            train, heldout, digest, stats = pretrain_v3.load_split(path, TinyData(tiny_config()), 500000, 2)
            self.assertEqual(len(train), 2)
            self.assertEqual(len(heldout), 1)
            self.assertTrue(all(row != heldout[0] for row in train))
            self.assertEqual(stats["duplicates"], 500000)
            self.assertEqual(stats["raw_rows"], 500003)
            self.assertEqual(len(digest), 64)

    def test_split_uses_raw_boundary_even_with_invalid_and_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "rows.jsonl")
            rows = [b'{"text":"abcd"}\n', b'{}\n', b'{"text":"bcde"}\n',
                    b'{"text":"bcde"}\n', b'{"text":"cdef"}\n', b'{"text":"defg"}\n']
            with open(path, "wb") as f:
                f.writelines(rows)
            for boundary, expected_train, expected_heldout in (
                (2, ["abcd"], ["bcde", "cdef"]),
                (3, ["abcd", "bcde"], ["cdef", "defg"]),
                (4, ["abcd", "bcde"], ["cdef", "defg"]),
            ):
                with self.subTest(max_rows=boundary):
                    train, heldout, digest, stats = pretrain_v3.load_split(
                        path, TinyData(tiny_config()), boundary, 2)
                    encode = lambda texts: [[ord(char) % 20 + 1 for char in text] for text in texts]
                    self.assertEqual([list(row) for row in train], encode(expected_train))
                    self.assertEqual([list(row) for row in heldout], encode(expected_heldout))
                    self.assertEqual(stats["raw_rows"], len(rows))
                    self.assertEqual(digest, hashlib.sha256(b"".join(rows)).hexdigest())
            train, heldout, _, stats = pretrain_v3.load_split(path, TinyData(tiny_config()), 10, 2)
            self.assertEqual(stats["raw_rows"], len(rows))
            self.assertEqual(len(train), 4)
            self.assertEqual(heldout, [])

    def test_two_million_raw_row_boundary_in_single_stream(self):
        first = b'{"text":"abcd"}\n'
        last = b'{"text":"bcde"}\n'
        duplicate = b'{"text":"abcd"}\n'
        held = b'{"text":"cdef"}\n'
        tail = b'not json\n'
        rows = itertools.chain(itertools.repeat(first, 1999999), (last, duplicate, held, tail))

        class Stream:
            def __enter__(self):
                return rows

            def __exit__(self, *args):
                pass

        with mock.patch.object(pretrain_v3, "open", return_value=Stream(), create=True) as opened:
            train, heldout, digest, stats = pretrain_v3.load_split(
                "simulated.jsonl", TinyData(tiny_config()), 2000000, 1)
        opened.assert_called_once_with("simulated.jsonl", "rb")
        self.assertEqual([list(row) for row in train], [[ord(c) % 20 + 1 for c in text]
                                                        for text in ("abcd", "bcde")])
        self.assertEqual([list(row) for row in heldout],
                         [[ord(c) % 20 + 1 for c in "cdef"]])
        self.assertEqual(stats["raw_rows"], 2000003)
        expected_hash = hashlib.sha256()
        for _ in range(199):
            expected_hash.update(first * 10000)
        expected_hash.update(first * 9999 + last + duplicate + held + tail)
        self.assertEqual(digest, expected_hash.hexdigest())

        with tempfile.TemporaryDirectory() as folder, \
             mock.patch.object(pretrain_v3, "MiniDLLMData", TinyData), \
             mock.patch.object(pretrain_v3, "load_split", side_effect=RuntimeError("split reached")) as split:
            with self.assertRaisesRegex(RuntimeError, "split reached"):
                pretrain_v3.main(["--max_rows", "2000000", "--device", "cpu",
                                  "--out", os.path.join(folder, "v3.pt")])
            self.assertEqual(split.call_args.args[2:], (2000000, 256))

    def test_cpu_step_checkpoint_and_last_uneven_accumulation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "rows.jsonl")
            out = os.path.join(folder, "v3.pt")
            with open(path, "w", encoding="utf-8") as f:
                for text in ("abcd", "bcde", "cdef"):
                    f.write(json.dumps({"text": text}) + "\n")
            with mock.patch.object(pretrain_v3, "MiniDLLMConfig", side_effect=tiny_config), \
                 mock.patch.object(pretrain_v3, "MiniDLLMData", TinyData), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                pretrain_v3.main(["--data_path", path, "--max_rows", "3", "--holdout_rows", "0",
                                  "--batch_size", "2", "--global_batch_size", "4",
                                  "--epochs", "1", "--device", "cpu", "--out", out])
            self.assertIn("[train] lr=1.00e-04 warmup_steps=200 grad_clip=1.0 batch_size=2 global_batch_size=4", output.getvalue())
            logs = [line for line in output.getvalue().splitlines() if line.startswith("step ")]
            self.assertEqual(len(logs), 2)
            self.assertTrue(all(math.isfinite(float(line.split("grad_norm ")[1].split()[0])) for line in logs))
            ckpt = torch.load(out, map_location="cpu", weights_only=True)
            self.assertEqual(torch.load(out + ".epoch1", weights_only=True)["step"], 2)
            self.assertEqual(ckpt["step"], 2)  # 6 windows: 4 + last 2
            self.assertEqual(ckpt["model_version"], "v3-blockwise")
            self.assertEqual(ckpt["format_version"], 1)
            self.assertEqual(ckpt["max_rows"], 3)
            self.assertEqual(ckpt["config"]["rope_theta"], 10000.0)
            self.assertEqual(ckpt["config"]["ffn_hidden_dim"], 64)
            loaded = pretrain_v3.load_minidllm_v2()(SimpleNamespace(**ckpt["config"]))
            loaded.load_state_dict(ckpt["model_state_dict"], strict=True)
            logits = loaded(torch.tensor([[1, 2, 31]]), torch.tensor([1.0]),
                            key_valid=torch.tensor([[True, True, True]]))
            self.assertEqual(logits.shape, (1, 3, 32))
            with self.assertRaises(SystemExit):
                pretrain_v3.main(["--out", out])
            with mock.patch.object(pretrain_v3, "MiniDLLMConfig", side_effect=tiny_config), \
                 mock.patch.object(pretrain_v3, "MiniDLLMData", TinyData):
                pretrain_v3.main(["--data_path", path, "--max_rows", "3", "--holdout_rows", "0",
                                  "--batch_size", "2", "--global_batch_size", "4",
                                  "--max_steps", "1", "--epochs", "3", "--device", "cpu",
                                  "--out", os.path.join(folder, "limited.pt")])
            limited = torch.load(os.path.join(folder, "limited.pt"), weights_only=True)
            self.assertEqual(limited["step"], 1)
            self.assertFalse(os.path.exists(os.path.join(folder, "limited.pt.epoch1")))

    def test_lr_override_and_existing_epoch_checkpoint_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "rows.jsonl")
            out = os.path.join(folder, "v3.pt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"text": "abcd"}) + "\n")
            with mock.patch.object(pretrain_v3, "MiniDLLMConfig", side_effect=tiny_config), \
                 mock.patch.object(pretrain_v3, "MiniDLLMData", TinyData), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                pretrain_v3.main(["--data_path", path, "--max_rows", "1", "--holdout_rows", "0",
                                  "--lr", "0.0002", "--max_steps", "1", "--epochs", "1",
                                  "--device", "cpu", "--out", out])
            self.assertIn("[train] lr=2.00e-04 warmup_steps=200", output.getvalue())
            self.assertIn("step 1/1", output.getvalue())
            self.assertIn("lr 2.00e-04", output.getvalue())
            epoch_path = os.path.join(folder, "protected.pt.epoch1")
            with open(epoch_path, "wb") as f:
                f.write(b"original")
            with self.assertRaises(SystemExit):
                pretrain_v3.main(["--out", os.path.join(folder, "protected.pt")])
            with open(epoch_path, "rb") as f:
                self.assertEqual(f.read(), b"original")

    def test_finite_large_gradient_is_clipped_and_logged_before_clip(self):
        class ScalarModel(torch.nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))

        grads = []

        def optimizer_factory(model, cfg):
            opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
            original_step = opt.step

            def record_step():
                grads.append(model.weight.grad.item())
                original_step()

            opt.step = record_step
            return opt

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "rows.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"text": "abcd"}) + "\n")
            with mock.patch.object(pretrain_v3, "MiniDLLMConfig", side_effect=tiny_config), \
                 mock.patch.object(pretrain_v3, "MiniDLLMData", TinyData), \
                 mock.patch.object(pretrain_v3, "load_minidllm_v2", return_value=ScalarModel), \
                 mock.patch.object(pretrain_v3, "build_optimizer", side_effect=optimizer_factory), \
                 mock.patch.object(pretrain_v3, "block_loss", side_effect=lambda model, batch, device: model.weight * 100), \
                 contextlib.redirect_stdout(io.StringIO()) as output:
                pretrain_v3.main(["--data_path", path, "--max_rows", "1", "--holdout_rows", "0",
                                  "--batch_size", "1", "--max_steps", "1", "--device", "cpu",
                                  "--out", os.path.join(folder, "v3.pt")])
            self.assertEqual(len(grads), 1)
            self.assertAlmostEqual(grads[0], 1.0, places=5)
            self.assertIn("grad_norm 100.0000", output.getvalue())

    def test_nonfinite_eval_loss_does_not_save_final_checkpoint(self):
        class ScalarModel(torch.nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))

        with tempfile.TemporaryDirectory() as folder:
            out = os.path.join(folder, "v3.pt")

            def injected_loss(model, batch, device):
                return model.weight * 0 + (float("nan") if not model.training else 1.0)

            with mock.patch.object(pretrain_v3, "MiniDLLMConfig", side_effect=tiny_config), \
                 mock.patch.object(pretrain_v3, "MiniDLLMData", TinyData), \
                 mock.patch.object(pretrain_v3, "load_split", return_value=([[1, 2, 3, 4]], [[1, 2, 3, 4]], "hash", {})), \
                 mock.patch.object(pretrain_v3, "load_minidllm_v2", return_value=ScalarModel), \
                 mock.patch.object(pretrain_v3, "block_loss", side_effect=injected_loss):
                with self.assertRaisesRegex(RuntimeError, r"non-finite eval loss at epoch=0 loss=nan"):
                    pretrain_v3.main(["--max_steps", "1", "--epochs", "1", "--batch_size", "1",
                                      "--device", "cpu", "--out", out])
            self.assertFalse(os.path.exists(out))

    def test_nonfinite_loss_or_gradient_does_not_save(self):
        class ScalarModel(torch.nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "rows.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"text": "abcd"}) + "\n")
            for failure in ("loss", "gradient"):
                with self.subTest(failure=failure):
                    out = os.path.join(folder, f"{failure}.pt")
                    steps = []

                    def optimizer_factory(model, cfg):
                        if failure == "gradient":
                            model.weight.register_hook(lambda grad: torch.full_like(grad, float("nan")))
                        opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
                        original_step = opt.step

                        def record_step():
                            steps.append(True)
                            original_step()

                        opt.step = record_step
                        return opt

                    def injected_loss(model, batch, device):
                        return model.weight * 0 + (float("nan") if failure == "loss" else 1.0)

                    with mock.patch.object(pretrain_v3, "MiniDLLMConfig", side_effect=tiny_config), \
                         mock.patch.object(pretrain_v3, "MiniDLLMData", TinyData), \
                         mock.patch.object(pretrain_v3, "load_minidllm_v2", return_value=ScalarModel), \
                         mock.patch.object(pretrain_v3, "build_optimizer", side_effect=optimizer_factory), \
                         mock.patch.object(pretrain_v3, "block_loss", side_effect=injected_loss):
                        with self.assertRaisesRegex(RuntimeError,
                                                    rf"epoch=0 step=0 microbatch=0 loss=.*"
                                                    if failure == "loss" else
                                                    r"epoch=0 step=0 microbatch=0 loss=1.0 grad_norm=nan"):
                            pretrain_v3.main(["--data_path", path, "--max_rows", "1",
                                              "--holdout_rows", "0", "--batch_size", "1",
                                              "--epochs", "1", "--device", "cpu", "--out", out])
                    self.assertFalse(steps)
                    self.assertFalse(os.path.exists(out))

    def test_nonfinite_parameter_after_optimizer_step_does_not_save(self):
        class ScalarModel(torch.nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def optimizer_factory(model, cfg):
            opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)

            def corrupt_step():
                with torch.no_grad():
                    model.weight.fill_(float("nan"))

            opt.step = corrupt_step
            return opt

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "rows.jsonl")
            out = os.path.join(folder, "corrupt.pt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({"text": "abcd"}) + "\n")
            with mock.patch.object(pretrain_v3, "MiniDLLMConfig", side_effect=tiny_config), \
                 mock.patch.object(pretrain_v3, "MiniDLLMData", TinyData), \
                 mock.patch.object(pretrain_v3, "load_minidllm_v2", return_value=ScalarModel), \
                 mock.patch.object(pretrain_v3, "build_optimizer", side_effect=optimizer_factory), \
                 mock.patch.object(pretrain_v3, "block_loss", side_effect=lambda model, batch, device: model.weight):
                with self.assertRaisesRegex(RuntimeError,
                                            r"epoch=0 step=1 microbatch=0 parameter=weight"):
                    pretrain_v3.main(["--data_path", path, "--max_rows", "1",
                                      "--holdout_rows", "0", "--batch_size", "1",
                                      "--max_steps", "1", "--epochs", "1", "--device", "cpu", "--out", out])
            self.assertFalse(os.path.exists(out))

    def test_uneven_accumulation_normalizes_last_update(self):
        class ScalarModel(torch.nn.Module):
            def __init__(self, cfg):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.0))

        grads = []

        def optimizer_factory(model, cfg):
            opt = torch.optim.SGD(model.parameters(), lr=cfg.lr)
            step = opt.step

            def record_step():
                grads.append(model.weight.grad.item())
                step()

            opt.step = record_step
            return opt

        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "rows.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for text in ("abcd", "bcde", "cdef"):
                    f.write(json.dumps({"text": text}) + "\n")
            with mock.patch.object(pretrain_v3, "MiniDLLMConfig", side_effect=tiny_config), \
                 mock.patch.object(pretrain_v3, "MiniDLLMData", TinyData), \
                 mock.patch.object(pretrain_v3, "load_minidllm_v2", return_value=ScalarModel), \
                 mock.patch.object(pretrain_v3, "build_optimizer", side_effect=optimizer_factory), \
                 mock.patch.object(pretrain_v3, "block_loss", side_effect=lambda model, batch, device: model.weight):
                pretrain_v3.main(["--data_path", path, "--max_rows", "3", "--holdout_rows", "0",
                                  "--batch_size", "2", "--global_batch_size", "4",
                                  "--epochs", "1", "--device", "cpu",
                                  "--out", os.path.join(folder, "scalar.pt")])
        self.assertEqual(len(grads), 2)
        for grad in grads:
            self.assertAlmostEqual(grad, 1.0, delta=1e-5)


if __name__ == "__main__":
    unittest.main()
