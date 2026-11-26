import pytest
import torch

from minidllm import sft as trainer
from sft_resume_worker import assert_same
from test_sft_data import dialogue, make_cache
from test_sft_trainer import initial_checkpoint, tiny_cfg


def block_epoch1(manifest):
    cfg = tiny_cfg()
    cfg.max_seq_len = 1024
    saved = initial_checkpoint(cfg, manifest)
    saved["manifest"].update(version=2, pretrain_recipe="block_causal_1024",
                             eos_id=manifest["settings"]["eos_id"])
    saved["schedule"] = dict(pretrain_recipe="block_causal_1024", block_size=16)
    saved["model_state_dict"] = trainer.MiniDLLM(cfg).state_dict()
    return cfg, saved


def test_first_sft_from_block_pretrain_is_bounded_and_resumable(tmp_path, monkeypatch):
    rows = [dialogue("sample" + str(i), str(i)) for i in range(24)]
    cache, manifest, *_ = make_cache(tmp_path, rows, max_seq_len=1024, block_size=16)
    cfg, saved = block_epoch1(manifest)
    initial = tmp_path / "pretrain.epoch1"
    torch.save(saved, initial)  # includes intentionally unusable pretraining optimizer
    monkeypatch.setattr(trainer, "config_800m", tiny_cfg)
    common = ["--mode", "train", "--init", str(initial), "--cache", str(cache), "--max_seq_len", "1024",
              "--attention_mode", "block_causal", "--tail_mode", "fixed_visible", "--sft_steps", "3",
              "--epochs", "1", "--batch_size", "2", "--global_batch_size", "2", "--lr", ".01",
              "--warmup_steps", "1", "--weight_decay", "0", "--grad_clip", "1", "--seed", "17",
              "--precision", "fp32", "--device", "cpu", "--save_every", "1"]
    out = tmp_path / "sft.pt"
    trainer.main(common + ["--out", str(out)])
    assert not out.exists() and not (tmp_path / "sft.pt.epoch1").exists()
    assert {p.name for p in tmp_path.glob("sft.pt.step*")} == {"sft.pt.step1", "sft.pt.step2", "sft.pt.step3"}
    end = torch.load(tmp_path / "sft.pt.step3", weights_only=True)
    assert end["format_version"] == 2 and end["step"] == 3 and end["sample_cursor"] == 6
    assert end["initialization"] == "epoch1_weights_only_fresh_optimizer"
    assert end["pretrain_recipe"] == "block_causal_1024" and "parent_step" not in end
    assert end["config"]["max_seq_len"] == 1024 and end["init_sha256"] == trainer.file_sha(initial)
    assert end["config"]["use_qk_norm"] is True
    assert end["config"]["partial_rotary_factor"] == 0.5
    assert end["config"]["tie_word_embeddings"] is False
    assert end["resume_contract"]["total_steps"] == end["resume_contract"]["sft_steps"] == 3
    assert end["optimizer_state_dict"]["param_groups"][0]["lr"] == trainer.lr_at(2, .01, 1, 3, min_lr_ratio=0.1)
    assert end["eval_loss"] > 0
    trainer.MiniDLLM(cfg).load_state_dict(end["model_state_dict"], strict=True)
    trainer.main(common + ["--out", str(tmp_path / "resumed"), "--resume", str(tmp_path / "sft.pt.step1")])
    restored = torch.load(tmp_path / "resumed.step3", weights_only=True)
    for key in ("model_state_dict", "optimizer_state_dict", "rng_states", "sample_cursor", "eval_loss"):
        assert_same(end[key], restored[key])


@pytest.mark.parametrize(("group", "field", "value"), [
    ("manifest", "version", 1), ("manifest", "pretrain_recipe", None),
    ("manifest", "eos_id", 3), ("schedule", "pretrain_recipe", "legacy"),
    ("schedule", "block_size", 8),
])
def test_first_sft_rejects_incompatible_pretraining(tmp_path, group, field, value):
    _, manifest, *_ = make_cache(tmp_path, max_seq_len=1024, block_size=16)
    cfg, saved = block_epoch1(manifest)
    saved[group][field] = value
    with pytest.raises(ValueError, match="block pretraining recipe"):
        trainer.validate_initialization(saved, cfg, manifest, pretrain_recipe="block_causal_1024")
