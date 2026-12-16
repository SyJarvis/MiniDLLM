"""Streaming, immutable dialogue cache for assistant-only blockwise SFT."""

from bisect import bisect_left
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import struct

import numpy as np
import torch
from torch.utils.data import Dataset

from .blocks import build_block_sample
from .pretrain_data import epoch_indices, file_sha, tokenizer_sha

VERSION = "sft-dialogue-blocks-v2"
SAMPLING = "all_answer_blocks;full_partial_50pct;sample_mean"
TAIL_MODES = ("native", "cropped_matched", "fixed_visible")
MASK_SAMPLING_MODES = ("full_partial_50pct", "uniform_count")
# Reject common role delimiters even when a tokenizer does not register them.
DELIMITER = re.compile(r"<\|[^\r\n]*?\|>|\[/?INST\]|<<\s*/?SYS\s*>>|</?s>", re.IGNORECASE)
INLINE_THINK = re.compile(r"<\s*/?\s*think\b", re.IGNORECASE)


def validate_settings(settings):
    """Reject semantically invalid settings even when a manifest is rehashed."""
    integers = ("max_seq_len", "block_size", "vocab_size", "mask_id", "eos_id", "seed")
    if not isinstance(settings, dict) or any(type(settings.get(k)) is not int for k in integers):
        raise ValueError("invalid cache settings")
    fraction = settings.get("eval_fraction")
    if (settings["max_seq_len"] < 4 or settings["block_size"] < 1
            or not 1 < settings["vocab_size"] <= 2**32
            or not 0 <= settings["mask_id"] < settings["vocab_size"]
            or not 0 <= settings["eos_id"] < settings["vocab_size"]
            or settings["eos_id"] == settings["mask_id"]
            or type(fraction) not in (int, float) or not math.isfinite(fraction)
            or not 0 < fraction < 1
            or settings.get("reasoning_policy") not in ("drop", "exclude")
            or settings.get("tool_policy") != "exclude"
            or settings.get("long_context_policy") != "skip_turn"
            or settings.get("sampling") != SAMPLING):
        raise ValueError("invalid cache settings or policy")


INDEX = struct.Struct("<QIII32s")
DTYPE = np.dtype([("offset", "<u8"), ("length", "<u4"),
                  ("prefix", "<u4"), ("block", "<u4"), ("dialogue", "S32")])
FILES = {f"{split}.{suffix}" for split in ("train", "eval") for suffix in ("tokens", "index")}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                     separators=(",", ":")).encode()).hexdigest()


def check_cache(cache):
    """Validate manifest identity, exact file set, byte hashes and index bounds."""
    cache = Path(cache)
    with (cache / "manifest.json").open() as source:
        manifest = json.load(source)
    body = {k: v for k, v in manifest.items() if k != "fingerprint"}
    if (manifest.get("version") != VERSION or manifest.get("fingerprint") != fingerprint(body)
            or set(manifest.get("file_sha256", {})) != FILES):
        raise ValueError("invalid cache manifest/fingerprint")
    validate_settings(manifest.get("settings"))
    settings = manifest["settings"]
    for name, sha in manifest["file_sha256"].items():
        if file_sha(cache / name) != sha:
            raise ValueError(f"cache corruption: {name}")
    for split in ("train", "eval"):
        index_path, tokens = cache / f"{split}.index", cache / f"{split}.tokens"
        if index_path.stat().st_size % INDEX.size or tokens.stat().st_size % 4:
            raise ValueError("invalid cache file size")
        count = index_path.stat().st_size // INDEX.size
        if count != manifest["stats"][f"{split}_blocks"]:
            raise ValueError("index count mismatch")
        token_count = tokens.stat().st_size // 4
        if token_count:
            token_ids = np.memmap(tokens, dtype="<u4", mode="r")
            for start in range(0, token_count, 65536):
                chunk = token_ids[start:start + 65536]
                if np.any(chunk >= settings["vocab_size"]) or np.any(chunk == settings["mask_id"]):
                    raise ValueError("cache token out of vocabulary or mask token")
        if count:
            index = np.memmap(index_path, dtype=DTYPE, mode="r")
            # Chunk validation avoids making a corpus-sized temporary array.
            for start in range(0, count, 65536):
                part = index[start:start + 65536]
                if (np.any(part["offset"] > token_count)
                        or np.any(part["offset"] + part["length"] > token_count)
                        or np.any(part["prefix"] < 1) or np.any(part["length"] < 4)
                        or np.any(part["block"] < 1)
                        or np.any(part["block"] > settings["block_size"])
                        or np.any(part["prefix"].astype(np.uint64) + part["block"] > part["length"])
                        or np.any(part["length"] > manifest["settings"]["max_seq_len"])):
                    raise ValueError("cache index out of bounds")
    return manifest


def normalize_dialogue(obj, reasoning_policy, tool_policy, special_tokens=()):
    """Return messages or a counted rejection reason; never serialize tools as text."""
    messages = obj.get("conversations") if isinstance(obj, dict) else None
    if not isinstance(messages, list) or not messages:
        return None, "invalid"
    if reasoning_policy not in ("drop", "exclude"):
        raise ValueError("invalid reasoning policy")
    if tool_policy != "exclude":
        raise ValueError("only explicit tool_policy=exclude is supported")
    if any(isinstance(m, dict) and (m.get("role") in ("tool", "function") or
           any(m.get(k) for k in ("tools", "tool_calls", "function_call", "tool_call_id"))) for m in messages):
        return None, "tool_excluded"
    if obj.get("tools"):
        return None, "tool_excluded"
    normalized = []
    for i, message in enumerate(messages):
        if not isinstance(message, dict):
            return None, "invalid"
        role, text = message.get("role"), message.get("content")
        reasoning = message.get("reasoning_content")
        if (reasoning is not None and not isinstance(reasoning, str)):
            return None, "invalid"
        if reasoning and reasoning_policy == "exclude":
            return None, "reasoning_excluded"
        if (role not in ("system", "user", "assistant") or
                not isinstance(text, str) or not text.strip() or
                role == "system" and i != 0 or
                role == "assistant" and (not normalized or normalized[-1]["role"] != "user")):
            return None, "invalid"
        if INLINE_THINK.search(text):
            return None, "inline_reasoning_excluded"
        if DELIMITER.search(text) or any(token and token in text for token in special_tokens):
            return None, "delimiter_excluded"
        normalized.append({"role": role, "content": text})
    if not any(m["role"] == "assistant" for m in normalized):
        return None, "invalid"
    return normalized, None


def prepare(raw_path, cache, tokenizer, tokenizer_path, *, max_seq_len, block_size,
            vocab_size, mask_id, eval_fraction, seed, reasoning_policy, tool_policy,
            long_context_policy):
    """Deduplicate normalized training messages, then split before target expansion.

    One epoch visits every eligible answer block once. Overbudget turns are skipped
    whole, never truncated. Reasoning is explicitly dropped or excludes the dialogue.
    """
    if (max_seq_len < 4 or block_size < 1 or not 0 < eval_fraction < 1 or
            not 0 <= mask_id < vocab_size or reasoning_policy not in ("drop", "exclude") or
            tool_policy != "exclude" or long_context_policy != "skip_turn"):
        raise ValueError("invalid cache settings or missing explicit policy")
    template = tokenizer.get_chat_template()
    special_tokens = tuple(getattr(tokenizer, "all_special_tokens", ()))
    eos = tokenizer.eos_token_id
    if not isinstance(template, str) or not template or not isinstance(eos, int) or eos == mask_id:
        raise ValueError("explicit chat template and non-mask EOS required")
    settings = dict(max_seq_len=max_seq_len, block_size=block_size, vocab_size=vocab_size,
                    mask_id=mask_id, eos_id=eos, eval_fraction=eval_fraction, seed=seed,
                    reasoning_policy=reasoning_policy, tool_policy=tool_policy,
                    long_context_policy=long_context_policy,
                    sampling=SAMPLING)
    validate_settings(settings)
    identity = dict(version=VERSION, raw_sha256=file_sha(raw_path),
                    tokenizer_sha256=tokenizer_sha(Path(tokenizer_path)),
                    template_sha256=hashlib.sha256(template.encode()).hexdigest(), settings=settings)
    cache = Path(cache)
    if cache.exists():
        existing = check_cache(cache)
        if any(existing.get(k) != v for k, v in identity.items()):
            raise FileExistsError("cache collision: raw/tokenizer/template/settings differ")
        return existing
    cache.mkdir(parents=True, exist_ok=False)
    db_path = cache / "seen.sqlite3"
    db = sqlite3.connect(db_path)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY, original BLOB NOT NULL)")
    stats = dict(raw_rows=0, duplicates=0, invalid=0, tool_excluded=0, reasoning_excluded=0,
                 inline_reasoning_excluded=0, delimiter_excluded=0,
                 template_boundary=0, overlong_turns=0, short_turns=0,
                 train_dialogues=0, eval_dialogues=0, train_turns=0, eval_turns=0,
                 train_blocks=0, eval_blocks=0)
    handles = {name: (cache / name).open("xb") for name in FILES}
    raw_digest = hashlib.sha256()
    try:
        with open(raw_path, "rb") as source:
            for raw in source:
                raw_digest.update(raw)
                stats["raw_rows"] += 1
                try:
                    obj = json.loads(raw)
                except (ValueError, TypeError, KeyError, UnicodeError):
                    stats["invalid"] += 1
                    continue
                messages, reason = normalize_dialogue(obj, reasoning_policy, tool_policy, special_tokens)
                if reason:
                    stats[reason] += 1
                    continue
                original = json.dumps(messages, sort_keys=True, ensure_ascii=True,
                                      separators=(",", ":")).encode()
                digest = hashlib.sha256(original).digest()
                previous = db.execute("SELECT original FROM seen WHERE digest=?", (digest,)).fetchone()
                if previous:
                    if previous[0] != original:
                        raise ValueError("dialogue SHA-256 collision")
                    stats["duplicates"] += 1
                    continue
                db.execute("INSERT INTO seen VALUES (?, ?)", (digest, original))
                if stats["raw_rows"] % 10000 == 0:
                    db.commit()
                split_hash = hashlib.sha256(str(seed).encode() + b":" + digest).digest()
                split = "eval" if int.from_bytes(split_hash, "big") < int(eval_fraction * 2**256) else "train"
                accepted = False
                for turn, message in enumerate(messages):
                    if message["role"] != "assistant":
                        continue
                    prefix = tokenizer.apply_chat_template(messages[:turn], tokenize=True,
                                                           add_generation_prompt=True, return_dict=False)
                    ids = tokenizer.apply_chat_template(messages[:turn + 1], tokenize=True,
                                                        add_generation_prompt=False, return_dict=False)
                    if (not prefix or len(ids) <= len(prefix) or ids[:len(prefix)] != prefix):
                        stats["template_boundary"] += 1
                        continue
                    # ChatML often emits a newline after EOS. Keep EOS as a target,
                    # but strip only a verified whitespace-only template suffix.
                    endings = [i for i in range(len(prefix), len(ids)) if ids[i] == eos]
                    if not endings or tokenizer.decode(ids[endings[-1] + 1:], skip_special_tokens=False).strip():
                        stats["template_boundary"] += 1
                        continue
                    ids = ids[:endings[-1] + 1]
                    if any(type(t) is not int or not 0 <= t < vocab_size or t == mask_id for t in ids):
                        raise ValueError("tokenizer produced invalid/out-of-vocabulary/mask token")
                    if len(ids) > max_seq_len:
                        stats["overlong_turns"] += 1
                        continue
                    if len(ids) < 4 or len(prefix) + min(block_size, len(ids) - len(prefix)) < 4:
                        stats["short_turns"] += 1
                        continue
                    token_file, index_file = handles[f"{split}.tokens"], handles[f"{split}.index"]
                    offset = token_file.tell() // 4
                    token_file.write(np.asarray(ids, dtype="<u4").tobytes())
                    for left in range(len(prefix), len(ids), block_size):
                        size = min(block_size, len(ids) - left)
                        index_file.write(INDEX.pack(offset, len(ids), left, size, digest))
                        stats[f"{split}_blocks"] += 1
                    stats[f"{split}_turns"] += 1
                    accepted = True
                stats[f"{split}_dialogues"] += int(accepted)
        if raw_digest.hexdigest() != identity["raw_sha256"] or tokenizer_sha(Path(tokenizer_path)) != identity["tokenizer_sha256"]:
            raise ValueError("source changed during preparation")
    finally:
        for handle in handles.values():
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
        db.close()
    db_path.unlink()
    manifest = dict(**identity, stats=stats,
                    file_sha256={name: file_sha(cache / name) for name in sorted(FILES)})
    manifest["fingerprint"] = fingerprint(manifest)
    with (cache / "manifest.json").open("x") as destination:
        json.dump(manifest, destination, sort_keys=True, indent=2)
        destination.flush()
        os.fsync(destination.fileno())
    return check_cache(cache)


class SFTBlocks(Dataset):
    """Disk-backed all-block index; local seeded masks, eval always epoch zero."""
    def __init__(self, cache, split, manifest=None, *, block_causal=False, tail_mode="native",
                 mask_sampling="full_partial_50pct"):
        if split not in ("train", "eval"):
            raise ValueError("unknown split")
        if tail_mode not in TAIL_MODES:
            raise ValueError("unknown tail mode")
        if mask_sampling not in MASK_SAMPLING_MODES:
            raise ValueError("unknown mask sampling")
        self.manifest = manifest if manifest is not None else check_cache(cache)
        self.settings = self.manifest["settings"]
        self.split, self.epoch = split, 0
        self.block_causal = block_causal
        self.tail_mode = tail_mode
        # Keep validation masks identical across training sampling experiments.
        self.mask_sampling = mask_sampling if split == "train" else "full_partial_50pct"
        self.count = self.manifest["stats"][f"{split}_blocks"]
        self.index = np.memmap(Path(cache) / f"{split}.index", dtype=DTYPE, mode="r") if self.count else []
        self._skip_at = None
        if tail_mode != "native" and self.count:
            max_prefix = self.settings["max_seq_len"] - self.settings["block_size"]
            excluded = np.flatnonzero(self.index["prefix"] > max_prefix)
            # Each boundary is the number of retained rows before an excluded row.
            self._skip_at = excluded - np.arange(len(excluded))
            self.count -= len(excluded)
        path = Path(cache) / f"{split}.tokens"
        self.tokens = np.memmap(path, dtype="<u4", mode="r") if path.stat().st_size else []

    def __len__(self):
        return self.count

    def cache_index(self, index):
        """Map a dataset position to the original cache row used for noise seeding."""
        if not 0 <= index < self.count:
            raise IndexError(index)
        if self._skip_at is not None:
            index += int(self._skip_at.searchsorted(index, side="right"))
        return index

    def __getitem__(self, index):
        index = self.cache_index(index)
        record = self.index[index]
        offset, prefix, size = (int(record[k]) for k in ("offset", "prefix", "block"))
        # Read only the completed prefix and this block, never later answer blocks.
        ids = torch.tensor(np.array(self.tokens[offset:offset + prefix + size], dtype=np.int64))
        epoch = 0 if self.split == "eval" else self.epoch
        rng = random.Random(f"{self.settings['seed']}:{epoch}:{index}")
        if self.mask_sampling == "uniform_count":
            positions = rng.sample(range(size), rng.randint(1, size))
        else:
            full = rng.random() < 0.5 or size == 1
            positions = range(size) if full else rng.sample(range(size), rng.randint(1, size - 1))
        # Generic helper requires four tokens, even if the first short block is earlier.
        if len(ids) < 4:
            raise ValueError("template prefix too short for block helper")
        block_size = self.settings["block_size"]
        mask_id = self.settings["mask_id"]
        if self.tail_mode == "fixed_visible" and size < block_size:
            # Extend the active block with unknown keys; only real tokens are supervised.
            suffix = block_size - size
            ids = torch.cat((ids, ids.new_full((suffix,), mask_id)))
            masked, targets, pred, time, n = build_block_sample(ids, prefix, block_size, positions, mask_id)
            # Keep the noise condition identical to the paired cropped sample.
            time.fill_(len(positions) / size)
            sample = masked, targets, pred, time, n
        else:
            sample = build_block_sample(ids, prefix, size, positions, mask_id)
        if not self.block_causal:
            return sample

        # prepare() writes each turn's blocks consecutively at one token offset.
        # Its first block starts at the original generation prompt boundary.
        earliest = max(0, index - prefix // block_size)
        first = bisect_left(self.index["offset"], offset, earliest, index + 1)
        prompt_length = int(self.index[first]["prefix"])
        block_ids = torch.zeros(len(ids), dtype=torch.long)
        block_ids[prompt_length:] = 1 + torch.arange(len(ids) - prompt_length) // block_size
        return (*sample, block_ids)


class ShortAnswerSampler:
    """Replace one rotating slot per window with a complete 1–8 token answer plus EOS."""
    def __init__(self, dataset, every, seed):
        if dataset.split != "train" or dataset.tail_mode != "fixed_visible":
            raise ValueError("short answer sampling requires the fixed_visible train view")
        if type(every) is not int or every < 1:
            raise ValueError("short answer sampling interval must be a positive integer")
        self.every = every
        self.seed = seed
        index = dataset.index
        max_prefix = dataset.settings["max_seq_len"] - dataset.settings["block_size"]
        pool = []
        skipped = 0
        for start in range(0, len(index), 65536):
            rows = index[start:start + 65536]
            fits = rows["prefix"] <= max_prefix
            excluded = np.flatnonzero(~fits)
            # A short final block also occurs on long turns. Require the same row
            # to begin the answer, identified by its first occurrence at this offset.
            local = np.flatnonzero(fits & (rows["block"] >= 2) & (rows["block"] <= 9)
                                   & (rows["length"] - rows["prefix"] == rows["block"]))
            raw = start + local
            first = (raw == 0) | (index["offset"][raw] != index["offset"][raw - 1])
            local = local[first]
            pool.append(start + local - skipped - excluded.searchsorted(local))
            skipped += len(excluded)
        if not pool or not any(len(part) for part in pool):
            raise ValueError("no eligible short answers in the fixed_visible train view")
        self.pool = np.concatenate(pool)

    def index_for(self, position, base_index, epoch):
        """Map a global within-epoch position to a logical dataset index, including on resume."""
        window, offset = divmod(position, self.every)
        if offset != window % self.every:
            return base_index
        size = len(self.pool)
        cycle, ordinal = divmod(window, size)
        key = f"short-answer:{self.seed}:{epoch}:{cycle}".encode("ascii")
        seed = int.from_bytes(hashlib.sha256(key).digest(), "big")
        a, b = epoch_indices(size, seed, 0) if size > 1 else (1, 0)
        return int(self.pool[(a * ordinal + b) % size])
