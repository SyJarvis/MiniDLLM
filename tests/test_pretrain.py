import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from minidllm.pretrain_data import BLOCK_CAUSAL_RECIPE, CachedBlocks, epoch_indices, prepare
from minidllm import pretrain as trainer


class TinyData:
    def __init__(self, path):
        self.config = SimpleNamespace(max_seq_len=16, vocab_size=32, tokenizer_path=path)

    def encode(self, text, max_len):
        return list(range(min(len(text), max_len)))


class TinyModel(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs, times, key_valid=None):
        return self.weight * inputs[:, 0].float()


def worker():
    cfg = trainer.config_800m()
    cfg.vocab_size, cfg.mask_token_id = 32, 31
    cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.head_dim, cfg.ffn_hidden_dim = 16, 1, 2, 8, 64
    cfg.max_seq_len, cfg.grad_clip = 16, 1000.0
    with mock.patch.object(trainer, "config_800m", return_value=cfg), \
         mock.patch.object(trainer, "MiniDLLM", new=TinyModel), \
         mock.patch.object(trainer, "block_loss", side_effect=lambda model, batch, device:
                           model(batch[0], batch[3], key_valid=batch[4]).mean()), \
         mock.patch.object(trainer, "build_optimizer", side_effect=lambda model, cfg:
                           torch.optim.SGD(model.parameters(), lr=cfg.lr)):
        trainer.main(["--mode", "train", "--cache", os.environ["CACHE"], "--out", os.environ["OUT"],
                      "--epoch", os.environ["EPOCH"], "--backend", "gloo", "--eval_rows", "256",
                      "--batch_size", os.environ.get("TEST_BATCH_SIZE", "2"),
                      "--global_batch_size", "8", "--warmup_steps", "0",
                      "--lr", "0.01", "--log_every", "1", "--save_every", "1", "--keep_last", "2",
                      "--expected_data_sha256", "test", "--expected_tokenizer_sha256", "test-tokenizer"] +
                     (["--resume", os.environ["RESUME"]] if os.environ.get("RESUME") else []))


def make_controlled_cache(folder):
    """A valid cache fixture with repeated token content, not a corpus-diversity test."""
    cache = os.path.join(folder, "cache")
    os.mkdir(cache)
    for name in ("train", "holdout"):
        count = 5 if name == "train" else 256
        with open(os.path.join(cache, name + ".tokens"), "wb") as file:
            file.write(bytes([1, 0, 2, 0, 3, 0, 4, 0]) * count)
        with open(os.path.join(cache, name + ".index"), "wb") as file:
            file.write(bytes([0] * 8 + [4, 0, 0, 0]) * count)
    sha = {}
    for name in ("train.tokens", "train.index", "holdout.tokens", "holdout.index"):
        with open(os.path.join(cache, name), "rb") as file:
            sha[name] = hashlib.sha256(file.read()).hexdigest()
    manifest = {"version": 1, "total_rows": 8468827, "train_rows": 7621944,
                "eval_rows": 256, "file_sha256": sha, "stats": {"train": 5},
                "vocab_size": 32, "max_seq_len": 16,
                "raw_sha256": "test", "tokenizer_sha256": "test-tokenizer", "text_sha256": {}}
    with open(os.path.join(cache, "manifest.json"), "w") as file:
        json.dump(manifest, file)
    return cache


class TestPretrain(unittest.TestCase):
    def test_block_causal_cache_and_document_aligned_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = TinyData(folder)
            data.config.max_seq_len, data.config.mask_token_id = 1024, 31
            data.config.tokenizer_path = root / "tokenizer"
            data.config.tokenizer_path.mkdir()
            data.tokenizer = SimpleNamespace(eos_token_id=2)
            data.encode = lambda text, max_len: [2 if c == "!" else 5 for c in text[:max_len]]
            rows = ["a" * 18, "b" * 1024, "c" * 1025, "dddd!", "ee!eee", "fffff"]
            raw, cache = root / "raw.jsonl", root / "cache"
            raw.write_text("".join(json.dumps({"text": text}) + "\n" for text in rows))
            manifest = prepare(raw, cache, data, 6, 5, 1, recipe=BLOCK_CAUSAL_RECIPE)
            self.assertEqual((manifest["version"], manifest["eos_id"]), (2, 2))
            self.assertEqual(manifest["stats"]["embedded_special"], 1)
            self.assertEqual(manifest["stats"]["documents_without_eos_at_cap"], 2)
            with self.assertRaises(FileExistsError):
                prepare(raw, cache, data, 6, 5, 1)
            blocks = CachedBlocks(cache, "train", 16, 31, recipe=BLOCK_CAUSAL_RECIPE)
            self.assertEqual(blocks.index["length"].tolist(), [19, 1024, 1024, 5])
            self.assertEqual(int((blocks.tokens == 2).sum()), 2)
            seen = set()
            for epoch in range(16):
                blocks.epoch = epoch
                for index in (0, 1):
                    inputs, targets, pred, time, length, ids = blocks[index]
                    self.assertIn(length, (16, 32))
                    torch.testing.assert_close(ids, torch.arange(length) // 16)
                    start, size = length - 16, min(16, 19 - (length - 16))
                    self.assertFalse(pred[0, :start].any())
                    self.assertTrue(pred.any())
                    self.assertTrue((inputs[pred] == 31).all())
                    self.assertTrue((targets[pred] != 31).all())
                    self.assertAlmostEqual(time.item(), pred.sum().item() / size, places=6)
                    seen.add((start, pred.sum().item() == size))
                    if start:
                        self.assertEqual(targets[0, 18].item(), 2)
                        self.assertTrue((inputs[0, 19:] == 31).all())
                        self.assertFalse(pred[0, 19:].any())
            self.assertEqual(seen, {(0, True), (0, False), (16, True), (16, False)})
            plan = trainer.schedule_for_rows(100, 1, 1, 4, 2, single_epoch=True)
            self.assertEqual(plan["decay_steps"], 50)
            self.assertEqual(trainer.lr_at(49, 1e-4, 2, 50), 0.0)

    def test_prepare_explicit_paths_and_sha(self):
        with tempfile.TemporaryDirectory() as folder:
            raw = os.path.join(folder, "data.jsonl")
            tokenizer = os.path.join(folder, "tokenizer")
            cache = os.path.join(folder, "cache")
            os.mkdir(tokenizer)
            with open(raw, "w", encoding="utf-8") as file:
                file.write('{"text":"test"}\n')
            with open(raw, "rb") as file:
                expected_sha = hashlib.sha256(file.read()).hexdigest()
            with mock.patch.object(trainer, "MiniDLLMData") as data_type, \
                 mock.patch.object(trainer, "prepare", return_value={"raw_sha256": expected_sha}) as prepare_cache:
                with self.assertRaises(SystemExit) as missing:
                    trainer.main(["--mode", "prepare", "--cache", cache, "--data_path", raw])
                self.assertEqual(missing.exception.code, 2)
                data_type.assert_not_called()
                trainer.main(["--mode", "prepare", "--cache", cache, "--data_path", raw,
                              "--tokenizer_path", tokenizer, "--expected_data_sha256", expected_sha])
                self.assertEqual(data_type.call_args.args[0].tokenizer_path, tokenizer)
                self.assertEqual(prepare_cache.call_args.args[:2], (raw, cache))
                self.assertIs(prepare_cache.call_args.args[2], data_type.return_value)
                with self.assertRaises(SystemExit):
                    trainer.main(["--mode", "prepare", "--cache", cache, "--data_path", raw,
                                  "--tokenizer_path", tokenizer, "--expected_data_sha256", "wrong"])

    def test_train_probe_reject_sha_without_tokenizer_or_ddp(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = make_controlled_cache(folder)
            args = ["--cache", cache, "--expected_data_sha256", "test",
                    "--expected_tokenizer_sha256", "test-tokenizer"]
            with mock.patch.object(trainer, "MiniDLLMData") as data_type, \
                 mock.patch.object(trainer.dist, "init_process_group") as init_group, \
                 mock.patch.dict(os.environ, {"WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0"}):
                for mode in ("probe", "train"):
                    base = ["--mode", mode, "--backend", "gloo", *args]
                    if mode == "train":
                        base.extend(["--out", os.path.join(folder, "model.pt")])
                    with self.assertRaises(SystemExit):
                        trainer.main(["--mode", mode, "--backend", "gloo", "--cache", cache] +
                                     (["--out", os.path.join(folder, "model.pt")] if mode == "train" else []))
                    for override in (["--expected_data_sha256", "wrong"],
                                     ["--expected_tokenizer_sha256", "wrong"]):
                        with self.assertRaises(SystemExit):
                            trainer.main(base + override)
                    init_group.side_effect = RuntimeError("preflight passed; no DDP started")
                    with self.assertRaisesRegex(RuntimeError, "preflight passed"):
                        trainer.main(base)
                    init_group.side_effect = None
                data_type.assert_not_called()
                self.assertEqual(init_group.call_count, 2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for SDPA backward regression")
    def test_masked_sdpa_low_lse_backward_is_finite(self):
        previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        previous_cudnn = torch.backends.cuda.cudnn_sdp_enabled()
        try:
            trainer.configure_cuda_backends()
            generator = torch.Generator(device="cuda").manual_seed(0)
            for length in (64, 192, 320):
                with self.subTest(length=length):
                    shape = (1, 1, length, 128)
                    q = torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                                    generator=generator) * 0.1
                    k = torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                                    generator=generator) * 0.1
                    v = torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                                    generator=generator)
                    q[..., 0] = 1.0
                    k[..., 0] = -120 * math.sqrt(128)
                    q.requires_grad_()
                    k.requires_grad_()
                    v.requires_grad_()
                    mask = torch.ones((1, 1, 1, length), device="cuda", dtype=torch.bool)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = torch.nn.functional.scaled_dot_product_attention(
                            q, k, v, attn_mask=mask, dropout_p=0.0, is_causal=False)
                    self.assertTrue(torch.isfinite(out).all().item())
                    dout = torch.randn(shape, device="cuda", dtype=torch.bfloat16,
                                       generator=generator)
                    out.backward(dout)
                    for name, tensor in (("q", q), ("k", k), ("v", v)):
                        self.assertTrue(torch.isfinite(tensor.grad).all().item(), name)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous_tf32
            torch.backends.cuda.enable_cudnn_sdp(previous_cudnn)

    def test_config_parameter_count_meta(self):
        with torch.device("meta"):
            model = trainer.MiniDLLM(trainer.config_800m())
        self.assertEqual(sum(p.numel() for p in model.parameters()), 804652544)
        self.assertIsNot(model.token_emb.weight, model.lm_head.weight)

    def test_split_exact_dedup_fixed_holdout_and_cache_collision(self):
        with tempfile.TemporaryDirectory() as folder:
            path, cache = os.path.join(folder, "raw.jsonl"), os.path.join(folder, "cache")
            rows = ["hello", "hello", "xy", "world", None, "train"]
            rows += ["hello", "hold", "hold", "fine"]
            with open(path, "w") as file:
                for text in rows:
                    file.write(json.dumps({"text": text}) + "\n")
            tokenizer = os.path.join(folder, "tokenizer")
            os.mkdir(tokenizer)
            info = prepare(path, cache, TinyData(tokenizer), total_rows=10, train_rows=6, eval_rows=2)
            self.assertEqual(info["stats"], dict(raw_rows=10, train=3, holdout=2, invalid=1,
                          short=1, train_duplicates=1, holdout_train_duplicates=1,
                          holdout_duplicates=1))
            self.assertEqual(len(CachedBlocks(cache, "train", 2, 31)), 6)
            self.assertEqual(len(CachedBlocks(cache, "holdout", 2, 31)), 4)
            self.assertEqual(prepare(path, cache, TinyData(tokenizer), total_rows=10,
                                     train_rows=6, eval_rows=2), info)
            with open(path, "a") as file:
                file.write(json.dumps({"text": "extra"}) + "\n")
            with self.assertRaises(FileExistsError):
                prepare(path, cache, TinyData(tokenizer), total_rows=10, train_rows=6, eval_rows=2)
            with self.assertRaises(ValueError):
                prepare(path, os.path.join(folder, "bad"), TinyData(tokenizer), total_rows=10, train_rows=6, eval_rows=2)

    def test_no_padding_partition_and_scaled_gradient(self):
        for world in (1, 2, 4, 8):
            for n in (max(2, world), 64, 65, 66, 67, 68, 70, 71, 72, 73,
                      127, 128, 129, 130):
                if n < world:
                    continue
                for epoch in (0, 1):
                    per_rank = [list(trainer.batches(range(n), 3, epoch, rank, world, 64, 2))
                                for rank in range(world)]
                    self.assertTrue(all(len(x) == len(per_rank[0]) for x in per_rank))
                    used = [i for rank in per_rank for _, _, batch in rank for i in batch]
                    self.assertEqual(sorted(used), list(range(n)))
                    for batches in per_rank:
                        self.assertTrue(all(0 < len(batch) <= 2 for _, _, batch in batches))
                    self.assertEqual(sum(last for _, last, _ in per_rank[0]),
                                      sum(last for _, last, _ in per_rank[-1]))
        sparse = [list(trainer.batches(range(73), 3, 0, rank, 8, 64, 1)) for rank in range(8)]
        self.assertTrue(any(not indices for batches in sparse for _, _, indices in batches))
        self.assertEqual(sorted(index for batches in sparse for _, _, indices in batches
                                for index in indices), list(range(73)))
        self.assertTrue(all(len(batches) == len(sparse[0]) for batches in sparse))
        self.assertTrue(all(len(indices) <= 1 for batches in sparse for _, _, indices in batches))
        n = 65
        a, b = epoch_indices(n, 3, 0)
        self.assertEqual(len({(a * i + b) % n for i in range(n)}), n)
        # Simulate DDP's rank-average on scalar per-sample gradient i.
        for world in (1, 2, 4, 8):
            for n in (65, 66, 71, 73, 129):
                ranks = [list(trainer.batches(range(n), 3, 0, r, world, 64, 2)) for r in range(world)]
                for update in range(sum(last for _, last, _ in ranks[0])):
                    all_indices, scaled_sum = [], 0.0
                    for rank_batches in ranks:
                        current = 0
                        for group, final, indices in rank_batches:
                            if current == update:
                                all_indices.extend(indices)
                                scaled_sum += sum(indices) / group
                            if final:
                                current += 1
                    self.assertAlmostEqual(scaled_sum, sum(all_indices) / len(all_indices))

    def test_checkpoint_atomic_no_replace(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "checkpoint.pt")
            trainer.atomic_new_save({"step": 1}, path)
            with self.assertRaises(FileExistsError):
                trainer.atomic_new_save({"step": 2}, path)
            self.assertEqual(torch.load(path, weights_only=True)["step"], 1)
            self.assertEqual(os.listdir(folder), ["checkpoint.pt"])

    def test_resume_replays_no_indices_and_lr_continues(self):
        for world in (1, 2, 4, 8):
            rank_sequences = []
            for epoch in (0, 1):
                sequence = [index for rank in range(world)
                            for _, _, indices in trainer.batches(range(65), 13, epoch, rank, world, 64, 2)
                            for index in indices]
                self.assertEqual(sorted(sequence), list(range(65)))
                rank_sequences.append(sequence)
            self.assertNotEqual(rank_sequences[0], rank_sequences[1])
        self.assertNotEqual(trainer.lr_at(0, 1e-4, 2, 8), trainer.lr_at(2, 1e-4, 2, 8))
        self.assertEqual(trainer.lr_at(1, 1e-4, 2, 8), 1e-4)

    def test_two_epoch_horizon_and_tail(self):
        for world in (1, 2, 4, 8):
            for rows in (world, 31, 32, 33, 34, 65, 127, 3800000):
                plan = trainer.schedule_for_rows(rows, world, 1, 64, 0)
                if rows < 1000:
                    observed = sum(final for _, final, _ in trainer.batches(
                        range(rows * 2), 0, 0, 0, world, 64, 1))
                    self.assertEqual(plan["updates_per_epoch"], observed)
                self.assertEqual(plan["two_epoch_updates"], plan["updates_per_epoch"] * 2)
                self.assertEqual(plan["decay_steps"], plan["two_epoch_updates"])
                self.assertGreater(trainer.lr_at(plan["updates_per_epoch"] - 1, 1e-4, 0,
                                                 plan["decay_steps"]), 0)
                self.assertEqual(trainer.lr_at(plan["decay_steps"] - 1, 1e-4, 0,
                                               plan["decay_steps"]), 0)
        override = trainer.schedule_for_rows(100, 8, 1, 64, 5, 20, "comparison budget")
        self.assertEqual(override["decay_source"], "explicit_override")
        self.assertEqual(override["decay_reason"], "comparison budget")
        self.assertEqual(override, trainer.schedule_for_rows(100, 8, 1, 64, 5,
                                                            20, "comparison budget"))
        self.assertNotEqual(override, trainer.schedule_for_rows(100, 8, 1, 64, 5))
        self.assertGreater(trainer.lr_at(override["updates_per_epoch"], 1e-4, 5,
                                          override["decay_steps"]), 0)
        with self.assertRaises(ValueError):
            trainer.schedule_for_rows(100, 8, 1, 64, 5, 20)
        with self.assertRaises(ValueError):
            trainer.schedule_for_rows(100, 8, 1, 64, 5, 3, "too short")
        with self.assertRaises(ValueError):
            trainer.schedule_for_rows(100, 8, 1, 64, 5, 20, " ")

    def test_probe_cpu_data_gate(self):
        trainer.check_data_fraction(0.30, 0.30)
        with self.assertRaisesRegex(ValueError, "CPU batch construction share.*profile before training approval"):
            trainer.check_data_fraction(0.31, 0.30)

    def test_probe_does_not_synchronize_each_microbatch(self):
        source = inspect.getsource(trainer.main)
        self.assertEqual(source.count("torch.cuda.synchronize(device)"), 2)
        self.assertIn("if args.mode == \"probe\" and updates == warmup:", source)
        self.assertIn("if args.mode == \"probe\" and updates == warmup + measured:", source)

    def test_seeded_initialization_and_rank_rng(self):
        initialized = []
        after = []
        for rank in (0, 1):
            initialized.append(trainer.seed_model_then_rank(
                42, rank, lambda: torch.nn.Linear(3, 3)).weight.detach().clone())
            after.append(torch.rand(3))
        self.assertTrue(torch.equal(*initialized))
        self.assertFalse(torch.equal(*after))

    def test_controlled_cache_fixture_and_update_count(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = make_controlled_cache(folder)
            train = CachedBlocks(cache, "train", 16, 31)
            heldout = CachedBlocks(cache, "holdout", 16, 31)
            self.assertEqual((len(train), len(heldout)), (10, 512))
            # Each index points to the same valid four-token prefix; intentionally
            # tests the DDP/checkpoint path, not distinct training examples.
            self.assertTrue(all(int(record["offset"]) == 0 and int(record["length"]) == 4
                                for record in train.index))
            self.assertEqual(train[0][1][0].tolist(), [1, 2, 3, 4])
            self.assertEqual(heldout[-1][1][0].tolist(), [1, 2, 3, 4])
            updates = [sum(final for _, final, _ in trainer.batches(train, 0, 0, rank, 2, 8, 2))
                       for rank in (0, 1)]
            self.assertEqual(updates, [2, 2])  # eight windows + two-window tail
            plan = trainer.schedule_for_rows(5, 2, 2, 8, 0)
            self.assertEqual((plan["updates_per_epoch"], plan["two_epoch_updates"]), (2, 4))
            eight = [list(trainer.batches(train, 0, 0, rank, 8, 8, 1)) for rank in range(8)]
            self.assertEqual(sorted(i for rank in eight for _, _, indices in rank for i in indices),
                             list(range(10)))
            self.assertTrue(any(not indices for rank in eight for _, _, indices in rank))
            self.assertTrue(all(sum(final for _, final, _ in rank) == 1 for rank in eight))
            self.assertEqual(trainer.schedule_for_rows(5, 8, 1, 8, 0)["updates_per_epoch"], 1)

    @unittest.skipIf(sys.platform == "darwin", "macOS torchrun TCPStore rendezvous unavailable here; run on Linux")
    def test_gloo_resume_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = make_controlled_cache(folder)
            out = os.path.join(folder, "model.pt")
            root = os.path.dirname(os.path.dirname(__file__))
            env = dict(os.environ, CACHE=cache, OUT=out, OMP_NUM_THREADS="1",
                       PYTHONPATH=os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH")))))
            def run(epoch, resume=None):
                return subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                                       "--nproc_per_node=2", __file__, "--worker"],
                                      env=dict(env, EPOCH=str(epoch), **({"RESUME": resume} if resume else {})),
                                      text=True, capture_output=True, timeout=120)
            first = run(1)
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertIn("[eval] epoch=1", first.stdout)
            self.assertFalse(os.path.exists(out))
            first_checkpoint = torch.load(out + ".epoch1", map_location="cpu", weights_only=False)
            self.assertEqual(first_checkpoint["step"], 2)
            self.assertEqual(first_checkpoint["schedule"]["updates_per_epoch"], 2)
            self.assertTrue(os.path.isfile(out + ".step2"))
            second = run(2, out + ".epoch1")
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            ckpt = torch.load(out, map_location="cpu", weights_only=False)
            self.assertEqual((ckpt["epoch"], ckpt["sampler_epoch"], ckpt["step"]), (2, 2, 4))
            self.assertEqual(ckpt["schedule"], first_checkpoint["schedule"])
            self.assertEqual(len(ckpt["rng_states"]), 2)
            self.assertIn("optimizer_state_dict", ckpt)
            self.assertTrue(os.path.isfile(out + ".epoch1"))
            self.assertEqual({p.name for p in Path(folder).glob("model.pt.step*")},
                             {"model.pt.step3", "model.pt.step4"})
            again = run(2, out + ".epoch1")
            self.assertNotEqual(again.returncode, 0)
            self.assertIn("checkpoint already exists", again.stderr)

    @unittest.skipIf(sys.platform == "darwin", "macOS torchrun TCPStore rendezvous unavailable here; run on Linux")
    def test_gloo_eight_rank_merged_tail_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            cache = make_controlled_cache(folder)  # five rows -> ten windows, one merged update
            out = os.path.join(folder, "eight-rank.pt")  # independent of the two-rank test
            root = os.path.dirname(os.path.dirname(__file__))
            env = dict(os.environ, CACHE=cache, OUT=out, EPOCH="1", TEST_BATCH_SIZE="1",
                       OMP_NUM_THREADS="1",
                       PYTHONPATH=os.pathsep.join(filter(None, (root, os.environ.get("PYTHONPATH")))))

            def run():
                return subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                                       "--nproc_per_node=8", __file__, "--worker"],
                                      env=env, text=True, capture_output=True, timeout=240)

            first = run()
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertIn("[eval] epoch=1", first.stdout)
            self.assertFalse(os.path.exists(out))
            checkpoint = torch.load(out + ".epoch1", map_location="cpu", weights_only=False)
            self.assertEqual((checkpoint["epoch"], checkpoint["step"]), (1, 1))
            self.assertEqual(checkpoint["schedule"]["world_size"], 8)
            self.assertEqual(checkpoint["schedule"]["updates_per_epoch"], 1)
            self.assertEqual(len(checkpoint["rng_states"]), 8)
            self.assertTrue(math.isfinite(checkpoint["eval_loss"]))
            again = run()
            self.assertNotEqual(again.returncode, 0)
            self.assertIn("checkpoint already exists", again.stderr)
            self.assertEqual(torch.load(out + ".epoch1", map_location="cpu", weights_only=False)["step"], 1)


if __name__ == "__main__" and "--worker" in sys.argv:
    worker()
