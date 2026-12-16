"""Read MindLM's FineWeb-Edu 100BT rank streams directly, without writing a cache."""

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch
from torch.utils.data import Dataset

from . import config
from .pretrain_data import INDEX_DTYPE, file_sha, tokenizer_sha
from .packed_data import (BLOCK_SIZE, EVAL_SEQ_LEN, MINDLM_INDEXED_FORMAT, SEQ_LEN, _PROTOCOL,
                          _mask_row, _seed, _sha256, validate_protocol)


_HEADER = struct.Struct("<9sQBQQ")
_PREFIX = "fineweb100bt_"


def _indexed_tokenizer_sha(path):
    # MindLM hashes the canonical file inventory. MiniDLLM hashes paths and bytes.
    files = {item.relative_to(path).as_posix(): dict(size_bytes=item.stat().st_size, sha256=file_sha(item))
             for item in path.rglob("*") if item.is_file()}
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _read_index(folder, split, spec):
    idx = folder / f"{_PREFIX}{split}.idx"
    binary = idx.with_suffix(".bin")
    if (not isinstance(spec, dict) or not _sha256(spec.get("bin_sha256"))
            or any(type(spec.get(k)) is not int or spec[k] <= 0 for k in ("documents", "tokens", "bin_bytes"))
            or spec["bin_bytes"] != spec["tokens"] * 4 or binary.stat().st_size != spec["bin_bytes"]):
        raise ValueError(f"invalid {split} token count, bin size or digest")
    n = spec["documents"]
    with idx.open("rb") as f:
        if (f.read(_HEADER.size) != _HEADER.pack(b"MMIDIDX\x00\x00", 1, 4, n, n + 1)
                or idx.stat().st_size != _HEADER.size + 20 * n + 8):
            raise ValueError(f"invalid {split} MMIDIDX v1 header or file size")
    sizes = np.memmap(idx, "<i4", "r", offset=_HEADER.size, shape=n)
    offsets = np.memmap(idx, "<i8", "r", offset=_HEADER.size + n * 4, shape=n)
    docs = np.memmap(idx, "<i8", "r", offset=_HEADER.size + n * 12, shape=n + 1)
    cursor = 0
    for start in range(0, n, 1_000_000):
        stop = min(n, start + 1_000_000)
        lengths = sizes[start:stop]
        ends = cursor + lengths.cumsum(dtype=np.int64)
        if (lengths.min() < (5 if split == "heldout" else 2) or not np.array_equal(offsets[start:stop], (ends - lengths) * 4)
                or not np.array_equal(docs[start:stop + 1], np.arange(start, stop + 1))):
            raise ValueError(f"invalid {split} MMIDIDX lengths, byte offsets or document indices")
        cursor = int(ends[-1])
    if cursor != spec["tokens"]:
        raise ValueError(f"{split} MMIDIDX does not cover binary")
    return sizes, offsets, np.memmap(binary, "<i4", "r")


def _metadata(folder):
    path = folder / f"{_PREFIX}meta.json"
    raw = path.read_bytes()
    meta = json.loads(raw)
    expected = dict(format=MINDLM_INDEXED_FORMAT, dtype="int32", sequence_length=4096, tokens_per_sequence=4097,
                    tokenizer_vocab_size=config.QWEN3_VOCAB_SIZE, boundary_token="<|endoftext|>",
                    boundary_token_id=config.QWEN3_EOT_ID, tokenizer_sha256=config.QWEN3_INDEXED_SHA256,
                    seed=1337, heldout_ppm=5000, prefix_chars=30, empty_text_rows=0)
    if (not isinstance(meta, dict) or any(meta.get(k) != v for k, v in expected.items())
            or not _sha256(meta.get("source_sha256")) or not isinstance(meta.get("splits"), dict)
            or set(meta["splits"]) != {"train", "heldout"}):
        raise ValueError("invalid FineWeb format, tokenizer, split or source digest")
    return meta, hashlib.sha256(raw).hexdigest()


def _check_terminal(tokens, end):
    # MindLM removes one EOT, then appends it only if the remaining text does not end in EOT.
    if tokens[end - 1] != config.QWEN3_EOT_ID or tokens[end - 2] == config.QWEN3_EOT_ID:
        raise ValueError("expected a single terminal EOT in indexed document")


def _holdout(folder, spec, rows):
    sizes, offsets, tokens = _read_index(folder, "heldout", spec)
    if type(rows) is not int or not 0 < rows <= len(sizes):
        raise ValueError("invalid evaluation row count")
    index = np.empty(rows, dtype=INDEX_DTYPE)
    lengths = np.minimum(sizes[:rows], EVAL_SEQ_LEN)
    index["length"] = lengths
    index["offset"] = lengths.cumsum(dtype=np.int64) - lengths
    flat = np.empty(int(lengths.sum()), dtype="<i4")
    for i, (offset, length) in enumerate(index):
        begin = int(offsets[i]) // 4
        _check_terminal(tokens, begin + int(sizes[i]))
        flat[int(offset):int(offset) + int(length)] = tokens[begin:begin + int(length)]
    if flat.min() < 0 or flat.max() >= config.QWEN3_VOCAB_SIZE:
        raise ValueError("heldout token outside Qwen3 vocabulary")
    return index, flat


def read_holdout(index_dir, manifest):
    """Verify and read only the fixed 1024-token validation prefixes."""
    validate_protocol(manifest)
    if manifest.get("source_format") != MINDLM_INDEXED_FORMAT:
        raise ValueError("expected an indexed FineWeb manifest")
    folder = Path(index_dir)
    meta, digest = _metadata(folder)
    hashes = manifest["source_file_sha256"]
    if (digest != manifest["source_meta_sha256"] or meta["source_sha256"] != manifest["raw_sha256"]
            or meta["rows_read"] != manifest["total_rows"]
            or meta["splits"]["train"]["documents"] != manifest["train_rows"]
            or any(meta["splits"][k]["bin_sha256"] != hashes[k + ".bin"] for k in ("train", "heldout"))
            or file_sha(folder / f"{_PREFIX}heldout.idx") != hashes["heldout.idx"]):
        raise ValueError("indexed source metadata or heldout index changed")
    index, flat = _holdout(folder, meta["splits"]["heldout"], manifest["eval_rows"])
    if hashlib.sha256(flat).hexdigest() != manifest["holdout_sha256"]:
        raise ValueError("heldout token SHA-256 mismatch")
    return index, flat


def _global_permutation(n, seed):
    """Match MindLM's natural epoch 0 without a second full-corpus array."""
    order = np.arange(n, dtype="<u8")
    base_hash = hashlib.sha256(order).hexdigest()
    key = _seed("numpy-pcg64-sha256-seed-v1", "global", seed, 0, n, base_hash)
    np.random.Generator(np.random.PCG64(key)).shuffle(order)
    return order


def _rank_stream(ids, sizes, offsets, needed):
    """Keep offsets and cumulative ends through the last record's one-token lookahead."""
    ends = []
    total = 0
    for start in range(0, len(ids), 1_000_000):
        part = sizes[ids[start:start + 1_000_000]].cumsum(dtype=np.int64) + total
        if part[-1] > needed:
            count = int(part.searchsorted(needed, side="right")) + 1
            ends.append(part[:count])
            return offsets[ids[:start + count]] // 4, np.concatenate(ends)
        ends.append(part)
        total = int(part[-1])
    raise ValueError("rank stream too short for max_updates and one-token lookahead")


class IndexedDataset(Dataset):
    """Map a global row to the corresponding MindLM rank-local 2048-token input."""

    def __init__(self, index_dir, tokenizer_path, *, seed, world_size, global_batch_size, max_updates,
                 eval_rows=1024):
        if (type(seed) is not int or any(type(x) is not int or x <= 0
                                         for x in (world_size, global_batch_size, max_updates))
                or global_batch_size % world_size):
            raise ValueError("invalid seed, world_size, global_batch_size or max_updates")
        folder, tokenizer = Path(index_dir), Path(tokenizer_path)
        meta, digest = _metadata(folder)
        if (not tokenizer.is_dir() or tokenizer_sha(tokenizer) != config.QWEN3_TOKENIZER_SHA256
                or _indexed_tokenizer_sha(tokenizer) != meta["tokenizer_sha256"]):
            raise ValueError("Qwen3 tokenizer fingerprint mismatch")
        splits = meta["splits"]
        sizes, offsets, self.tokens = _read_index(folder, "train", splits["train"])
        _, heldout = _holdout(folder, splits["heldout"], eval_rows)
        n, h = len(sizes), splits["heldout"]["documents"]
        if meta.get("rows_read") != n + h or world_size > n:
            raise ValueError("invalid FineWeb document counts or world_size")
        self.seed, self.world_size = seed, world_size
        self.rows = global_batch_size * max_updates
        self.mask_id = config.QWEN3_VOCAB_SIZE
        self.seq_len, self.blocks_per_row = SEQ_LEN, SEQ_LEN // BLOCK_SIZE
        order = _global_permutation(n, seed)
        self.permutation_sha256 = hashlib.sha256(order).hexdigest()
        usable = n - n % world_size
        needed = self.rows // world_size * SEQ_LEN
        self.streams = [_rank_stream(order[r:usable:world_size], sizes, offsets, needed) for r in range(world_size)]
        completed = sum(len(ends) - 1 for _, ends in self.streams)
        touched = completed + sum(len(ends) == 1 or int(ends[-2]) < needed for _, ends in self.streams)
        stats = dict(raw_rows=n + h, train=completed, touched=touched, holdout=h, holdout_tokens=len(heldout),
                     train_tokens=self.rows * SEQ_LEN, train_blocks=self.rows * self.blocks_per_row,
                     packed_rows=self.rows, dropped_tail=n - usable)
        selection = dict(seed=seed, epoch=0, world_size=world_size, global_batch_size=global_batch_size,
                         max_updates=max_updates, permutation_sha256=self.permutation_sha256)
        # Binary digests are declared by the source. Read and hash the indexes and heldout input here.
        hashes = {k + ".bin": spec["bin_sha256"] for k, spec in splits.items()}
        hashes.update({k + ".idx": file_sha(folder / f"{_PREFIX}{k}.idx") for k in splits})
        self.manifest = dict(_PROTOCOL, token_dtype="<i4", source_format=MINDLM_INDEXED_FORMAT,
                             total_rows=n + h, train_rows=n, eval_rows=eval_rows, vocab_size=self.mask_id + 1,
                             mask_id=self.mask_id, eos_id=config.QWEN3_EOT_ID, raw_sha256=meta["source_sha256"],
                             tokenizer_sha256=config.QWEN3_TOKENIZER_SHA256,
                             indexed_tokenizer_sha256=meta["tokenizer_sha256"], source_meta_sha256=digest,
                             source_file_sha256=hashes, source_bins_verified=False,
                             holdout_sha256=hashlib.sha256(heldout).hexdigest(), selection=selection, stats=stats)
        validate_protocol(self.manifest)

    def __len__(self):
        return self.rows

    def _row(self, row):
        if not 0 <= row < self.rows:
            raise IndexError(row)
        offsets, ends = self.streams[row % self.world_size]
        start = row // self.world_size * SEQ_LEN
        return offsets, ends, start, int(ends.searchsorted(start, side="right"))

    def completed_documents(self, row):
        _, ends, start, first = self._row(row)
        return int(ends.searchsorted(start + SEQ_LEN, side="right")) - first

    def __getitem__(self, row):
        offsets, ends, start, pos = self._row(row)
        values = np.empty(SEQ_LEN + 1, dtype=np.int64)
        cursor = 0
        while cursor < len(values):
            previous = int(ends[pos - 1]) if pos else 0
            size = min(int(ends[pos]) - start, len(values) - cursor)
            begin = int(offsets[pos]) + start - previous
            values[cursor:cursor + size] = self.tokens[begin:begin + size]
            start += size
            if start == ends[pos]:
                _check_terminal(self.tokens, begin + size)
            cursor += size
            pos += 1
        if values.min() < 0 or values.max() >= self.mask_id:
            raise ValueError("training token outside Qwen3 vocabulary")
        clean = values[:-1]
        pred = _mask_row(clean, self.mask_id, self.seed, 0, row)
        return torch.from_numpy(clean), torch.zeros(self.blocks_per_row, dtype=torch.long, device="cpu"), pred


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index_dir", type=Path, required=True)
    parser.add_argument("--tokenizer_path", type=Path, required=True)
    parser.add_argument("--max_updates", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--world_size", type=int, default=8)
    parser.add_argument("--global_batch_size", type=int, default=1024)
    parser.add_argument("--eval_rows", type=int, default=1024)
    dataset = IndexedDataset(**vars(parser.parse_args(argv)))
    print(json.dumps(dataset.manifest, sort_keys=True))


if __name__ == "__main__":
    main()
