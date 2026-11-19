import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

import probe_v3_800m as probe
from config import MiniDLLMConfig
from pretrain_v2 import load_minidllm_v2
from pretrain_v3_800m_data import file_sha, tokenizer_sha
from pretrain_v3_800m_ddp import schedule_for_rows


class TinyData:
    def __init__(self, config):
        self.config = config

    def encode(self, text):
        return [1, 2, 3]

    def decode(self, ids):
        return "H2O" if 4 in ids else "continuation"


class TinyModel(torch.nn.Module):
    generate_blockwise = load_minidllm_v2().generate_blockwise

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.logits = torch.nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, ids, t, block_ids=None):
        return self.logits.expand(ids.shape[0], ids.shape[1], -1)


def tiny_config(device="cpu"):
    cfg = MiniDLLMConfig(device=device)
    cfg.vocab_size, cfg.mask_token_id, cfg.max_seq_len = 16, 15, 64
    cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.head_dim, cfg.ffn_hidden_dim = 8, 1, 1, 8, 32
    return cfg


class TestFixedProbe(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.tokenizer = self.root / "tokenizer"
        self.tokenizer.mkdir()
        (self.tokenizer / "vocab.json").write_text("{}")
        self.manifest = {"version": 1, "total_rows": 8468827, "train_rows": 7621944,
                         "eval_rows": 256, "raw_sha256": "raw", "vocab_size": 16,
                         "max_seq_len": 64, "tokenizer_sha256": tokenizer_sha(self.tokenizer),
                         "stats": {"train": 5}, "file_sha256": {}}
        for name in sorted(probe.CACHE_FILES):
            (self.cache / name).write_bytes(name.encode())
            self.manifest["file_sha256"][name] = file_sha(self.cache / name)
        self.write_manifest()
        cfg = tiny_config()
        self.config = {key: getattr(cfg, key) for key in probe.CONFIG_KEYS if key != "rope_theta"}
        self.config["rope_theta"] = 10000.0
        planned = schedule_for_rows(5, 1, 1, 8, 0)
        self.schedule = dict(planned, lr=0.01, warmup_steps=0, batch_size=1,
                             global_batch_size=8, block_size=16, world_size=1, seed=0)
        self.checkpoint = {"model_version": "v3-blockwise-800m", "format_version": 1,
                           "model_state_dict": TinyModel(cfg).state_dict(),
                           "optimizer_state_dict": {}, "rng_states": [{}],
                           "config": self.config, "schedule": self.schedule,
                           "manifest": self.manifest, "epoch": 1, "sampler_epoch": 1,
                           "step": 2, "eval_loss": 1.5}
        self.ckpt_path = self.root / "epoch1.pt"
        self.out = self.root / "probe.json"
        self.save()
        self.patches = [mock.patch.object(probe, "config_800m", side_effect=tiny_config),
                        mock.patch.object(probe, "MiniDLLMData", TinyData),
                        mock.patch.object(probe, "load_minidllm_v2", return_value=TinyModel)]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)

    def save(self):
        torch.save(self.checkpoint, self.ckpt_path)

    def write_manifest(self):
        (self.cache / "manifest.json").write_text(json.dumps(self.manifest))

    def run_probe(self):
        return probe.probe(self.ckpt_path, self.cache, self.tokenizer, str(self.out),
                           expected_raw_sha="raw")

    def test_cpu_end_to_end_repeatable_and_atomic_no_overwrite(self):
        result = self.run_probe()
        on_disk = json.loads(self.out.read_text())
        self.assertEqual(result, on_disk)
        self.assertEqual(len(result["records"]), 24)
        self.assertEqual(result["metadata"]["stats"]["records"], 24)
        self.assertEqual(result["metadata"]["stats"]["keyword_literal_total"], 15)
        self.assertEqual(result["metadata"]["checkpoint_sha256"], file_sha(self.ckpt_path))
        self.assertEqual(result["metadata"]["manifest_sha256"], file_sha(self.cache / "manifest.json"))
        self.assertEqual(result["metadata"]["tokenizer_sha256"], tokenizer_sha(self.tokenizer))
        self.assertEqual(result["metadata"]["generation"], probe.GENERATE)
        self.assertEqual([(r["prompt"], r["seed"]) for r in result["records"]],
                         [(p, s) for p in probe.PROMPTS for s in probe.SEEDS])
        for record in result["records"]:
            self.assertEqual(len(record["generated_token_ids"]), 32)
            self.assertEqual(record["prompt_token_ids"], [1, 2, 3])
            self.assertIn(record["decoded_continuation"], ("H2O", "continuation"))
            self.assertTrue(0 <= record["rep3"] <= 1)
        prior = self.out.read_bytes()
        with self.assertRaises(FileExistsError):
            self.run_probe()
        self.assertEqual(self.out.read_bytes(), prior)
        self.out.unlink()
        self.assertEqual(self.run_probe()["records"], result["records"])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()),
                         ["cache", "epoch1.pt", "probe.json", "tokenizer"])

    def test_epoch2_step_and_checkpoint_protocol_rejections(self):
        self.checkpoint.update(epoch=2, sampler_epoch=2, step=4)
        self.save()
        self.assertEqual(self.run_probe()["metadata"]["epoch"], 2)
        self.out.unlink()
        for key, value in (("step", 3), ("sampler_epoch", 1), ("model_version", "v3-blockwise"),
                           ("format_version", 2), ("model_state_dict", {}),
                           ("rng_states", []), ("eval_loss", float("nan"))):
            with self.subTest(key=key):
                original = self.checkpoint[key]
                self.checkpoint[key] = value
                self.save()
                with self.assertRaises((ValueError, RuntimeError)):
                    self.run_probe()
                self.assertFalse(self.out.exists())
                self.checkpoint[key] = original
        self.checkpoint["schedule"]["updates_per_epoch"] = 3
        self.save()
        with self.assertRaisesRegex(ValueError, "schedule"):
            self.run_probe()

    def test_reject_config_manifest_raw_tokenizer_and_cache_mismatch(self):
        self.checkpoint["config"]["d_model"] = 9
        self.save()
        with self.assertRaisesRegex(ValueError, "configuration"):
            self.run_probe()
        self.checkpoint["config"] = self.config.copy()
        self.checkpoint["manifest"] = dict(self.manifest, raw_sha256="other")
        self.save()
        with self.assertRaisesRegex(ValueError, "manifest mismatch"):
            self.run_probe()
        self.checkpoint["manifest"] = self.manifest
        self.save()
        with self.assertRaisesRegex(ValueError, "raw SHA"):
            probe.probe(self.ckpt_path, self.cache, self.tokenizer, str(self.out), "wrong")
        (self.tokenizer / "vocab.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "tokenizer SHA"):
            self.run_probe()
        (self.tokenizer / "vocab.json").write_text("{}")
        (self.cache / "train.tokens").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "cache file SHA"):
            self.run_probe()
        self.assertFalse(self.out.exists())

    def test_reject_bad_schedule_and_missing_tokenizer(self):
        for field, value in (("world_size", 3), ("block_size", 0), ("lr", float("nan")),
                             ("decay_source", "unexpected"), ("decay_reason", "override")):
            with self.subTest(field=field):
                original = self.checkpoint["schedule"][field]
                self.checkpoint["schedule"][field] = value
                self.save()
                with self.assertRaisesRegex(ValueError, "schedule"):
                    self.run_probe()
                self.assertFalse(self.out.exists())
                self.checkpoint["schedule"][field] = original
        self.save()
        with self.assertRaisesRegex(ValueError, "tokenizer directory"):
            probe.probe(self.ckpt_path, self.cache, self.root / "missing", str(self.out), "raw")

    def test_prompt_and_output_error_paths(self):
        with mock.patch.object(TinyData, "encode", return_value=[15]):
            with self.assertRaisesRegex(ValueError, "invalid tokenizer"):
                self.run_probe()
        self.assertFalse(self.out.exists())
        with mock.patch.object(TinyModel, "generate_blockwise", return_value=torch.tensor([4])):
            with self.assertRaisesRegex(ValueError, "wrong token count"):
                self.run_probe()
        self.assertFalse(self.out.exists())
        self.out.symlink_to(self.ckpt_path)
        with self.assertRaises(FileExistsError):
            self.run_probe()
        self.assertTrue(self.out.is_symlink())


if __name__ == "__main__":
    unittest.main()
