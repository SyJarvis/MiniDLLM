"""Read-only, fixed 24-sample generation probe for v3 800M epoch checkpoints."""

import argparse
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import uuid

import torch

from data import MiniDLLMData
from pretrain_v2 import load_minidllm_v2
from pretrain_v3_800m_data import TRAIN_ROWS, TOTAL_ROWS, VERSION, file_sha, tokenizer_sha
from pretrain_v3_800m_ddp import EXPECTED_RAW_SHA256, config_800m, schedule_for_rows


PROMPTS = ("人工智能", "量子计算是", "中国的首都是", "春天的景色",
           "法国的首都是", "日本的首都是", "水的化学式是", "地球的天然卫星是")
SEEDS = (20261112, 20261113, 20261114)
KEYWORDS = {"中国的首都是": "北京", "法国的首都是": "巴黎", "日本的首都是": "东京",
            "水的化学式是": "H2O", "地球的天然卫星是": "月球"}
GENERATE = dict(gen_len=32, block_size=16, steps_per_block=16, temperature=1.0,
                sample=True, repetition_penalty=1.0, editing_threshold=None)
CONFIG_KEYS = ("vocab_size", "mask_token_id", "d_model", "n_layers", "n_heads", "head_dim",
               "ffn_hidden_dim", "max_seq_len", "dropout", "norm_eps", "rope_theta")
CACHE_FILES = {"train.tokens", "train.index", "holdout.tokens", "holdout.index"}


def load_checked(checkpoint_path, cache, tokenizer_path, expected_raw_sha, device):
    with open(Path(cache) / "manifest.json", encoding="utf-8") as file:
        manifest = json.load(file)
    manifest_path = Path(cache) / "manifest.json"
    tokenizer_dir = Path(tokenizer_path)
    if not tokenizer_dir.is_dir() or not any(p.is_file() for p in tokenizer_dir.rglob("*")):
        raise ValueError("explicit tokenizer directory missing or empty")
    if (manifest.get("version") != VERSION or manifest.get("total_rows") != TOTAL_ROWS or
            manifest.get("train_rows") != TRAIN_ROWS or manifest.get("eval_rows") not in (256, 512) or
            manifest.get("raw_sha256") != expected_raw_sha or
            manifest.get("tokenizer_sha256") != tokenizer_sha(tokenizer_dir) or
            set(manifest.get("file_sha256", {})) != CACHE_FILES):
        raise ValueError("cache protocol, split, raw SHA or tokenizer SHA mismatch")
    for name, sha in manifest["file_sha256"].items():
        if file_sha(Path(cache) / name) != sha:
            raise ValueError(f"cache file SHA mismatch: {name}")
    # weights_only avoids loading arbitrary pickle objects; optimizer state is never applied.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (checkpoint.get("model_version") != "v3-blockwise-800m" or
            checkpoint.get("format_version") != 1 or checkpoint.get("manifest") != manifest or
            not isinstance(checkpoint.get("model_state_dict"), dict) or
            not isinstance(checkpoint.get("optimizer_state_dict"), dict) or
            not isinstance(checkpoint.get("rng_states"), list)):
        raise ValueError("unsupported or incomplete training checkpoint / manifest mismatch")
    cfg = config_800m("cpu")
    expected_config = {key: getattr(cfg, key) for key in CONFIG_KEYS if key != "rope_theta"}
    expected_config["rope_theta"] = 10000.0
    if (checkpoint.get("config") != expected_config or
            manifest.get("vocab_size") != cfg.vocab_size or
            manifest.get("max_seq_len") != cfg.max_seq_len or
            not 0 <= cfg.mask_token_id < cfg.vocab_size):
        raise ValueError("checkpoint model configuration differs from v3 800M / cache")
    schedule = checkpoint.get("schedule")
    if not isinstance(schedule, dict):
        raise ValueError("missing training schedule")
    try:
        if (schedule["world_size"] not in (1, 2, 4, 8) or
                type(schedule["batch_size"]) is not int or schedule["batch_size"] < 1 or
                type(schedule["global_batch_size"]) is not int or
                type(schedule["block_size"]) is not int or schedule["block_size"] < 1 or
                type(schedule["warmup_steps"]) is not int or schedule["warmup_steps"] < 0 or
                type(schedule["seed"]) is not int or
                not isinstance(schedule["lr"], (int, float)) or
                not math.isfinite(schedule["lr"]) or schedule["lr"] <= 0 or
                schedule["decay_source"] not in ("two_epoch_default", "explicit_override") or
                (schedule["decay_source"] == "two_epoch_default" and schedule["decay_reason"] is not None)):
            raise ValueError("invalid training schedule")
        planned = schedule_for_rows(manifest["stats"]["train"], schedule["world_size"],
                                    schedule["batch_size"], schedule["global_batch_size"],
                                    schedule["warmup_steps"],
                                    schedule["decay_steps"] if schedule["decay_source"] == "explicit_override" else None,
                                    schedule["decay_reason"])
        epoch = checkpoint["epoch"]
        valid = (type(epoch) is int and epoch in (1, 2) and
                 type(checkpoint["step"]) is int and
                 checkpoint["step"] == epoch * planned["updates_per_epoch"] and
                 checkpoint["sampler_epoch"] == epoch and
                 len(checkpoint["rng_states"]) == schedule["world_size"] and
                 all(schedule[key] == value for key, value in planned.items()) and
                 math.isfinite(checkpoint["eval_loss"]))
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid training schedule / epoch / step") from exc
    if not valid:
        raise ValueError("invalid training schedule / epoch / step")
    model = load_minidllm_v2()(SimpleNamespace(**expected_config))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device).eval()
    cfg.tokenizer_path = str(tokenizer_dir)
    data = MiniDLLMData(cfg)
    metadata = {"checkpoint_path": str(checkpoint_path), "checkpoint_sha256": file_sha(checkpoint_path),
                "epoch": epoch, "step": checkpoint["step"], "fixed_holdout_loss": checkpoint["eval_loss"],
                "config": expected_config, "schedule": schedule, "raw_sha256": expected_raw_sha,
                "manifest_sha256": file_sha(manifest_path), "cache_file_sha256": manifest["file_sha256"],
                "tokenizer_sha256": manifest["tokenizer_sha256"], "tokenizer_path": str(tokenizer_dir),
                "generation": GENERATE, "prompts": list(PROMPTS), "seeds": list(SEEDS),
                "rep3_definition": "generated token 3-grams: round((30 - distinct_3grams)/30, 4) per record; mean across 24",
                "keyword_definition": "literal substring in decoded continuation only; not factual correctness"}
    return model, data, metadata


def probe(checkpoint_path, cache, tokenizer_path, output, expected_raw_sha=EXPECTED_RAW_SHA256,
          device="cpu"):
    if os.path.lexists(output):
        raise FileExistsError(output)
    model, data, metadata = load_checked(checkpoint_path, cache, tokenizer_path,
                                         expected_raw_sha, device)
    records = []
    with torch.inference_mode():
        for prompt in PROMPTS:
            ids = data.encode(prompt)  # never truncate the prompt silently
            if (not ids or len(ids) + GENERATE["gen_len"] > metadata["config"]["max_seq_len"] or
                    any(type(token) is not int or token < 0 or token >= metadata["config"]["vocab_size"] or
                        token == metadata["config"]["mask_token_id"] for token in ids)):
                raise ValueError(f"invalid tokenizer output / context length for prompt: {prompt}")
            for seed in SEEDS:
                torch.manual_seed(seed)
                sequence = model.generate_blockwise(torch.tensor(ids, dtype=torch.long, device=device),
                                                     device=torch.device(device), **GENERATE)
                if sequence.ndim != 1 or len(sequence) != len(ids) + 32 or sequence[:len(ids)].tolist() != ids:
                    raise ValueError("generation changed prompt or produced wrong token count")
                generated = sequence[len(ids):].tolist()
                if any(token < 0 or token >= metadata["config"]["vocab_size"] for token in generated):
                    raise ValueError("generated token outside vocabulary")
                continuation = data.decode(generated)
                grams = [tuple(generated[i:i + 3]) for i in range(30)]
                keyword = KEYWORDS.get(prompt)
                records.append({"prompt": prompt, "seed": seed, "prompt_token_ids": ids,
                                "generated_token_ids": generated, "decoded_continuation": continuation,
                                "rep3": round((30 - len(set(grams))) / 30, 4),
                                "keyword": keyword, "keyword_literal_hit": keyword in continuation if keyword else None})
    metadata["stats"] = {"records": len(records),
                         "rep3_mean": sum(item["rep3"] for item in records) / len(records),
                         "rep3_nonzero": sum(item["rep3"] > 0 for item in records),
                         "keyword_literal_hits": sum(item["keyword_literal_hit"] is True for item in records),
                         "keyword_literal_total": sum(item["keyword"] is not None for item in records)}
    result = {"metadata": metadata, "records": records}
    directory = os.path.dirname(os.path.abspath(output))
    os.makedirs(directory, exist_ok=True)
    temporary = output + ".partial." + uuid.uuid4().hex
    try:
        with open(temporary, "x", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary, output)  # atomic publish; never overwrite
        fd = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="epoch1 or epoch2 training checkpoint")
    parser.add_argument("--cache", required=True, help="completed prepare cache directory")
    parser.add_argument("--tokenizer_path", required=True, help="explicit tokenizer directory; never use config.py default")
    parser.add_argument("--expected_data_sha256", default=EXPECTED_RAW_SHA256)
    parser.add_argument("--out", required=True, help="new JSON path; never replaced")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args(argv)
    probe(args.checkpoint, args.cache, args.tokenizer_path, args.out,
          args.expected_data_sha256, args.device)


if __name__ == "__main__":
    main()
