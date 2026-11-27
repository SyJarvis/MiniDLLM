"""Materialize full-document Parquet tokens into the block-causal mmap cache."""

from contextlib import ExitStack
import errno
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .pretrain_data import (BLOCK_CAUSAL_CONTEXT, BLOCK_CAUSAL_RECIPE, CACHE_FILES, INDEX_DTYPE,
                            PARQUET_CACHE_VERSION, TOTAL_ROWS, TRAIN_ROWS, file_sha, stream_sha)
from .pretrain_parquet import FORMAT


def _write_rows(tokens, index, ids, lengths, eos):
    """Insert one EOS only for complete documents whose body fits below the cap."""
    append_eos = lengths < BLOCK_CAUSAL_CONTEXT
    stored_lengths = np.minimum(lengths, BLOCK_CAUSAL_CONTEXT) + append_eos
    ends = np.cumsum(stored_lengths, dtype=np.int64)
    body = ids.flatten().to_numpy()
    if append_eos.any():
        output = np.full(ends[-1], eos, dtype="<u4")
        is_body = np.ones(len(output), dtype=bool)
        is_body[ends[append_eos] - 1] = False
        output[is_body] = body
    else:
        output = body.astype("<u4", copy=False)
    entries = np.empty(len(lengths), dtype=INDEX_DTYPE)
    entries["offset"] = tokens.tell() // 4 + ends - stored_lengths
    entries["length"] = stored_lengths
    index.write(entries.tobytes())
    tokens.write(output.tobytes())


def _materialize(source, folder, meta, eval_rows):
    observed = {split: dict(documents=0, tokens=0, over_1024=0) for split in ("train", "holdout")}
    last_row = -1
    with ExitStack() as stack:
        files = {split: tuple(stack.enter_context((folder / (split + suffix)).open("xb"))
                              for suffix in (".tokens", ".index")) for split in observed}
        for batch in source.iter_batches(batch_size=2048):
            row_ids, splits, docs = batch.columns
            if any(column.null_count for column in batch.columns) or docs.values.null_count:
                raise ValueError("null Parquet documents, tokens or provenance")
            rows = row_ids.to_numpy()
            if rows[0] <= last_row or rows[-1] >= meta["total_rows"] or np.any(rows[1:] <= rows[:-1]):
                raise ValueError("Parquet source rows must be unique, ordered and within the raw corpus")
            last_row = rows[-1]
            pivot = int(np.searchsorted(rows, meta["train_rows"]))
            lengths = pc.list_value_length(docs).to_numpy()
            if np.any(lengths < 4) or pc.max(docs.flatten()).as_py() >= meta["vocab_size"]:
                raise ValueError("invalid Parquet document length or token ID")
            clipped = pc.list_slice(docs, start=0, stop=BLOCK_CAUSAL_CONTEXT)
            prefix = clipped.flatten().to_numpy()
            if np.any(prefix == meta["eos_id"]) or np.any(prefix == meta["mask_id"]):
                raise ValueError("Parquet training prefix contains an embedded EOS or mask")
            for split, start, stop in (("train", 0, pivot), ("holdout", pivot, len(rows))):
                if start == stop:
                    continue
                n = stop - start
                if not pc.all(pc.equal(splits.slice(start, n), split)).as_py():
                    raise ValueError("Parquet split disagrees with raw source row")
                counts = observed[split]
                keep = n if split == "train" else min(n, max(0, eval_rows - counts["documents"]))
                if keep:
                    _write_rows(*files[split], clipped.slice(start, keep), lengths[start:start + keep], meta["eos_id"])
                counts["documents"] += n
                counts["tokens"] += int(lengths[start:stop].sum())
                counts["over_1024"] += int((lengths[start:stop] > BLOCK_CAUSAL_CONTEXT).sum())
    observed["total"] = {key: observed["train"][key] + observed["holdout"][key] for key in observed["train"]}
    for split, counts in observed.items():
        if any(meta["stats"][split].get(key) != value for key, value in counts.items()):
            raise ValueError(f"Parquet document statistics disagree with footer for {split}")
    if not observed["train"]["documents"] or observed["holdout"]["documents"] < eval_rows:
        raise ValueError("not enough Parquet training or evaluation documents")
    return observed


def _reuse(cache, provenance):
    path = cache / "manifest.json"
    if path.is_file():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        hashes = manifest.get("file_sha256", {})
        if (all(manifest.get(key) == value for key, value in provenance.items())
                and set(hashes) == set(CACHE_FILES)
                and all(file_sha(cache / name) == hashes[name] for name in CACHE_FILES)):
            return manifest
    raise FileExistsError(f"cache collision or corruption: {cache}")


def prepare_parquet(path, cache, *, total_rows=TOTAL_ROWS, train_rows=TRAIN_ROWS, eval_rows=256,
                    expected_data_sha256=None, expected_tokenizer_sha256=None):
    if not 0 < train_rows < total_rows or eval_rows < 1:
        raise ValueError("invalid split or evaluation size")
    path, cache = Path(path), Path(cache)
    with path.open("rb") as handle, pq.ParquetFile(handle) as source:
        schema = source.schema_arrow
        expected_types = [pa.int64(), pa.string(), pa.list_(pa.uint32())]
        if schema.names != ["source_row", "split", "input_ids"] or schema.types != expected_types:
            raise ValueError("unexpected tokenized Parquet schema")
        footer = source.metadata.metadata or {}
        meta = json.loads(footer.get(b"minidllm", b"{}"))
        if (meta.get("format") != FORMAT or meta.get("train_rows") != train_rows
                or meta.get("total_rows") != total_rows):
            raise ValueError("unexpected tokenized Parquet format or raw split")
        for key in ("vocab_size", "mask_id", "eos_id"):
            if type(meta.get(key)) is not int:
                raise ValueError(f"missing or invalid tokenizer field {key}")
        if (not 0 <= meta["mask_id"] < meta["vocab_size"] <= 2**32
                or not 0 <= meta["eos_id"] < meta["vocab_size"] or meta["eos_id"] == meta["mask_id"]):
            raise ValueError("invalid tokenizer vocabulary or special IDs")
        for key, expected in (("raw_sha256", expected_data_sha256), ("tokenizer_sha256", expected_tokenizer_sha256)):
            if expected is not None and meta.get(key) != expected:
                raise ValueError(f"Parquet {key} differs from expected SHA-256")
        handle.seek(0)
        corpus_stats = {split: {key: meta["stats"][split][key] for key in ("documents", "tokens", "over_1024")}
                        for split in ("train", "holdout", "total")}
        provenance = dict(version=PARQUET_CACHE_VERSION, pretrain_recipe=BLOCK_CAUSAL_RECIPE, token_dtype="<u4",
                          parquet_sha256=stream_sha(handle), max_seq_len=BLOCK_CAUSAL_CONTEXT, eval_rows=eval_rows,
                          corpus_stats=corpus_stats, stats={s: corpus_stats[s]["documents"] for s in ("train", "holdout")},
                          **{key: meta[key] for key in ("raw_sha256", "text_sha256", "tokenizer_sha256",
                                                       "vocab_size", "mask_id", "eos_id", "total_rows", "train_rows")})
        if cache.exists():
            return _reuse(cache, provenance)
        with TemporaryDirectory(dir=cache.parent, prefix=f".{cache.name}.") as temp:
            stage = Path(temp) / "cache"
            stage.mkdir()
            _materialize(source, stage, meta, eval_rows)
            manifest = dict(**provenance,
                            file_sha256={name: file_sha(stage / name) for name in CACHE_FILES})
            (stage / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
            try:
                stage.rename(cache)
            except OSError as exc:
                if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise
                return _reuse(cache, provenance)
        return manifest
