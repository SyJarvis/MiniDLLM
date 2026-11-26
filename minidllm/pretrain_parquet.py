"""Export complete tokenized documents for block-causal pretraining."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import time

from .pretrain_data import BLOCK_CAUSAL_CONTEXT, INDEX, TOTAL_ROWS, TRAIN_ROWS, tokenizer_sha


FORMAT = "minidllm.pretrain.full_tokens.v1"


def _batches(source, digest, batch_size):
    batch = []
    offset = 0
    size = 0
    for row, raw in enumerate(source):
        digest.update(raw)
        batch.append((row, offset, raw))
        offset += len(raw)
        size += len(raw)
        if len(batch) >= batch_size or size >= 8 * 1024 * 1024:
            yield batch
            batch = []
            size = 0
    if batch:
        yield batch


def _write(source_path, temporary, tokenizer_path, train_rows, total_rows, batch_size, expected_sha):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    fingerprint = tokenizer_sha(tokenizer_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, trust_remote_code=True)
    vocab_size = len(tokenizer)
    eos, mask = tokenizer.eos_token_id, tokenizer.mask_token_id
    if (not tokenizer.is_fast or type(eos) is not int or type(mask) is not int or eos == mask
            or not 0 <= min(eos, mask) <= max(eos, mask) < vocab_size <= 2**32):
        raise ValueError("a local fast tokenizer with distinct valid EOS and MASK IDs is required")
    if any(not 0 <= token < vocab_size for token in tokenizer.get_vocab().values()):
        raise ValueError("tokenizer ID outside its declared vocabulary")
    schema = pa.schema([("source_row", pa.int64()), ("split", pa.string()),
                        ("input_ids", pa.list_(pa.uint32()))])
    raw_sha = hashlib.sha256()
    text_sha = {split: hashlib.sha256() for split in ("train", "holdout")}
    stats = {split: dict(documents=0, tokens=0, over_1024=0) for split in text_sha}
    rejected = dict(invalid=0, short=0, embedded_special=0, train_duplicates=0,
                    holdout_train_duplicates=0, holdout_duplicates=0)
    raw_rows = 0
    last_log = time.monotonic()
    db = sqlite3.connect(temporary / "seen.sqlite3")
    try:
        # This index is disposable. Keep offsets to permit exact duplicate verification.
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("PRAGMA cache_size=-262144")
        db.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY, raw_offset INTEGER, "
                   "holdout INTEGER) WITHOUT ROWID")
        with (source_path.open("rb") as source, source_path.open("rb") as previous_source,
              pq.ParquetWriter(temporary / "data.parquet", schema, compression="zstd",
                               use_dictionary=["split"], write_statistics=["source_row", "split"]) as writer):
            for batch in _batches(source, raw_sha, batch_size):
                raw_rows += len(batch)
                if raw_rows > total_rows:
                    raise ValueError(f"source has more than {total_rows} raw rows")
                records, texts = [], []
                for row, offset, raw in batch:
                    try:
                        text = json.loads(raw)["text"]
                        if not isinstance(text, str) or not text:
                            raise ValueError("empty or missing text")
                        utf8 = text.encode("utf-8")
                    except (ValueError, KeyError, TypeError, UnicodeError):
                        rejected["invalid"] += 1
                        continue
                    records.append((row, offset, utf8))
                    texts.append(text)
                out_rows, out_splits, out_ids = [], [], []
                if texts:
                    token_rows = tokenizer(texts, add_special_tokens=False, truncation=False, padding=False,
                                           return_attention_mask=False, return_token_type_ids=False,
                                           verbose=False)["input_ids"]
                    for (row, offset, utf8), ids in zip(records, token_rows, strict=True):
                        # Keep the complete body. Only the first training window determines eligibility.
                        if ids and ids[-1] == eos:
                            ids.pop()
                        prefix = ids[:BLOCK_CAUSAL_CONTEXT]
                        if eos in prefix or mask in prefix:
                            rejected["embedded_special"] += 1
                            continue
                        if len(prefix) < 4:
                            rejected["short"] += 1
                            continue
                        holdout = row >= train_rows
                        split = "holdout" if holdout else "train"
                        digest = hashlib.sha256(utf8).digest()
                        inserted = db.execute("INSERT OR IGNORE INTO seen VALUES (?, ?, ?)",
                                              (digest, offset, holdout)).rowcount
                        if not inserted:
                            other_offset, other_holdout = db.execute(
                                "SELECT raw_offset, holdout FROM seen WHERE digest=?", (digest,)).fetchone()
                            previous_source.seek(other_offset)
                            if json.loads(previous_source.readline())["text"].encode("utf-8") != utf8:
                                raise ValueError("SHA-256 collision between distinct original texts")
                            key = ("train_duplicates" if not holdout else
                                   "holdout_duplicates" if other_holdout else "holdout_train_duplicates")
                            rejected[key] += 1
                            continue
                        text_sha[split].update(INDEX.pack(row, len(utf8)))
                        text_sha[split].update(utf8)
                        stats[split]["documents"] += 1
                        stats[split]["tokens"] += len(ids)
                        stats[split]["over_1024"] += len(ids) > BLOCK_CAUSAL_CONTEXT
                        out_rows.append(row)
                        out_splits.append(split)
                        out_ids.append(ids)
                if out_rows:
                    writer.write_table(pa.Table.from_arrays([out_rows, out_splits, out_ids], schema=schema))
                if time.monotonic() - last_log >= 30:
                    print(json.dumps(dict(raw_rows=raw_rows, expected_rows=total_rows, stats=stats)), flush=True)
                    last_log = time.monotonic()
            if raw_rows != total_rows:
                raise ValueError(f"expected {total_rows} raw rows, found {raw_rows}")
            if expected_sha is not None and raw_sha.hexdigest() != expected_sha:
                raise ValueError(f"raw SHA-256 mismatch: {raw_sha.hexdigest()}")
            stats["total"] = {key: stats["train"][key] + stats["holdout"][key] for key in stats["train"]}
            if raw_rows != stats["total"]["documents"] + sum(rejected.values()):
                raise RuntimeError("source row counts do not reconcile")
            if fingerprint != tokenizer_sha(tokenizer_path):
                raise RuntimeError("tokenizer changed during export")
            meta = dict(format=FORMAT, raw_sha256=raw_sha.hexdigest(), tokenizer_sha256=fingerprint,
                        vocab_size=vocab_size, eos_id=eos, mask_id=mask, train_rows=train_rows,
                        total_rows=total_rows, stats=stats, rejected=rejected,
                        text_sha256={key: value.hexdigest() for key, value in text_sha.items()})
            writer.add_key_value_metadata({"minidllm": json.dumps(meta, sort_keys=True)})
    finally:
        db.close()
    return meta


def convert(data_path, output, tokenizer_path, *, train_rows=TRAIN_ROWS, total_rows=TOTAL_ROWS,
            batch_size=512, expected_data_sha256=None):
    import pyarrow.parquet as pq

    if not 0 < train_rows < total_rows or batch_size < 1:
        raise ValueError("expected 0 < train_rows < total_rows and positive batch_size")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    lock_path = output.with_name("." + output.name + ".lock")
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(output)
        with TemporaryDirectory(prefix="." + output.name + ".", dir=output.parent) as scratch:
            temporary = Path(scratch)
            meta = _write(Path(data_path), temporary, Path(tokenizer_path), train_rows, total_rows,
                          batch_size, expected_data_sha256)
            finished = temporary / "data.parquet"
            footer = pq.read_metadata(finished)
            if (footer.num_rows != meta["stats"]["total"]["documents"] or
                    json.loads(footer.metadata[b"minidllm"]) != meta):
                raise RuntimeError("published metadata does not match exported documents")
            with finished.open("rb") as stream:
                os.fsync(stream.fileno())
            os.link(finished, output)  # same filesystem, atomically refuses to overwrite existing data
            directory = os.open(output.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer_path", required=True)
    parser.add_argument("--train_rows", type=int, default=TRAIN_ROWS)
    parser.add_argument("--total_rows", type=int, default=TOTAL_ROWS)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--expected_data_sha256")
    result = convert(**vars(parser.parse_args()))
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
