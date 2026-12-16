"""Evaluate fixed masked windows and raw-text continuation of a PT checkpoint.

exp_mask_loss is an exponentiated, window-averaged masked reconstruction loss,
not autoregressive perplexity. Continuation metrics measure repetition and
stopping, not semantic correctness.
"""
import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from minidllm import blocks, config, model as model_module, pretrain_data
from minidllm.blocks import block_reconstruction, collate_blocks
from minidllm.config import config_800m
from minidllm.model import MiniDLLM
from minidllm.pretrain_data import (BLOCK_CAUSAL_RECIPE, CACHE_FILES, CachedBlocks,
                                   file_sha, tokenizer_sha)


BLOCK_SIZE = 16
CORE_CONFIG = ("vocab_size", "mask_token_id", "d_model", "n_layers", "n_heads", "head_dim",
               "ffn_hidden_dim", "max_seq_len", "dropout", "norm_eps", "rope_theta")
LEGACY_CONFIG = dict(use_qk_norm=False, partial_rotary_factor=1.0, tie_word_embeddings=True)


def require(value, message):
    if not value:
        raise ValueError(message)


def encode_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def indexed_holdout(index_dir, manifest, seed):
    """Reuse the fixed V3 mask draws on the verified FineWeb evaluation rows."""
    from minidllm.fineweb import read_holdout

    holdout = read_holdout(index_dir, manifest)
    return CachedBlocks(None, "holdout", BLOCK_SIZE, manifest["mask_id"], seed, BLOCK_CAUSAL_RECIPE,
                        holdout=holdout)


def load_inputs(checkpoint, cache, tokenizer_path, seed, *, index_dir=None):
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    qwen3 = saved.get("model_version") == config.QWEN3_MODEL_VERSION
    packed = qwen3 or saved.get("model_version") == "v4-packed-800m"
    require((packed and saved.get("format_version") == 2
             and saved.get("checkpoint_kind") in ("pretrain_step", "pretrain_epoch"))
            or (saved.get("model_version") == "v3-blockwise-800m" and saved.get("format_version") in (1, 2)),
            "expected a pretraining checkpoint, not an SFT checkpoint")
    if qwen3:
        require(index_dir is not None and cache is None, "Qwen3 checkpoints require --index_dir")
        manifest = saved.get("manifest")
        require(isinstance(manifest, dict), "missing indexed data manifest")
    else:
        require(cache is not None and index_dir is None, "legacy checkpoints require --cache")
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        require(saved.get("manifest") == manifest, "checkpoint and cache manifest differ")
    schedule = saved["schedule"]
    values = saved["config"]
    if packed:
        from minidllm import packed_data
        packed_data.validate_protocol(manifest)
        require(qwen3 == (manifest.get("source_format") == packed_data.MINDLM_INDEXED_FORMAT),
                "V4 model version and source format differ")
        if qwen3:
            selection = manifest["selection"]
            require(schedule.get("source_format") == manifest["source_format"]
                    and all(schedule.get(k) == selection[k] for k in
                            ("seed", "world_size", "global_batch_size", "max_updates"))
                    and saved.get("sampler_epoch") == selection["epoch"]
                    and saved.get("permutation_sha256") == selection["permutation_sha256"],
                    "Qwen3 checkpoint and indexed training schedule differ")
        else:
            require(set(manifest.get("file_sha256", {})) == set(CACHE_FILES), "invalid V4 cache files")
        require(schedule.get("pretrain_recipe") == packed_data.RECIPE and schedule.get("objective") == "mask_only"
                and schedule.get("block_size") == BLOCK_SIZE
                and schedule.get("block_time_mode") == values.get("block_time_mode") == "clean_history"
                and manifest["mask_id"] == values.get("mask_token_id") and all(k in values for k in LEGACY_CONFIG),
                "invalid V4 checkpoint architecture, MASK or training schedule")
    else:
        require(schedule.get("pretrain_recipe") == BLOCK_CAUSAL_RECIPE
                and schedule.get("block_size") == BLOCK_SIZE, "expected block-causal pretraining with block size 16")
        require(manifest.get("version") in (2, 3) and manifest.get("pretrain_recipe") == BLOCK_CAUSAL_RECIPE
                and set(manifest.get("file_sha256", {})) == set(CACHE_FILES), "invalid block-causal cache manifest")
    require(tokenizer_sha(tokenizer_path) == manifest["tokenizer_sha256"], "tokenizer identity differs")
    if not qwen3:
        for name in ("holdout.index", "holdout.tokens"):
            require(file_sha(cache / name) == manifest["file_sha256"][name], f"cache corruption: {name}")
    require(all(key in values for key in CORE_CONFIG), "checkpoint is missing architecture fields")
    if qwen3:
        cfg = config.config_0_3b_qwentk("cpu")
        require(values == config.qwentk_model_config(cfg), "Qwen3 checkpoint architecture differs from configuration")
    else:
        cfg = config_800m("cpu")
        for key, value in (LEGACY_CONFIG | values).items():
            setattr(cfg, key, value)
    require("block_time_mode" not in values or "block_time_mode" not in schedule
            or values["block_time_mode"] == schedule["block_time_mode"], "checkpoint block time mode differs between config and schedule")
    cfg.block_time_mode = schedule.get("block_time_mode", values.get("block_time_mode", "global"))
    require(cfg.block_time_mode in ("global", "clean_history"), "unsupported block time mode")
    eos = manifest.get("eos_id")
    require((cfg.vocab_size, cfg.max_seq_len) == (manifest["vocab_size"], manifest["max_seq_len"])
            and type(eos) is int and 0 <= eos < cfg.vocab_size
            and 0 <= cfg.mask_token_id < cfg.vocab_size and eos != cfg.mask_token_id,
            "cache and model tokenization or context differ")
    if qwen3:
        return saved, cfg, manifest, indexed_holdout(index_dir, manifest, seed)
    # V4 changes the training layout only. Keep the historical holdout and RNG trajectory.
    eval_limit = manifest["eval_max_seq_len"] if packed else cfg.max_seq_len
    heldout = CachedBlocks(cache, "holdout", BLOCK_SIZE, cfg.mask_token_id, seed, BLOCK_CAUSAL_RECIPE,
                           block_sampling="random_two")
    require(len(heldout.index) == manifest["eval_rows"] and len(heldout) > 0,
            "heldout document count differs from manifest")
    cursor = 0
    for offset, size in heldout.index:
        offset, size = int(offset), int(size)
        require(offset == cursor and 4 <= size <= eval_limit, "invalid heldout index")
        ids = heldout.tokens[offset:offset + size]
        require(len(ids) == size and bool(np.all(ids < cfg.vocab_size))
                and not bool(np.any(ids == cfg.mask_token_id)) and not bool(np.any(ids[:-1] == eos)),
                "invalid heldout token IDs")
        if packed:
            require(size >= 5 and (size == eval_limit or ids[-1] == eos), "invalid V4 holdout length or EOS")
        cursor += size
    require(cursor == len(heldout.tokens), "heldout index does not cover token file")
    return saved, cfg, manifest, heldout


def _window_metrics(model, batch, device, eos_id, calibrate):
    losses, logits, targets, pred = block_reconstruction(model, batch, device)
    # Only score supervised sites. A short tail also has visible MASK padding.
    masked_logits = logits[pred]
    del logits
    guesses = torch.zeros_like(targets)
    guesses[pred] = masked_logits.argmax(-1)
    sites = [pred, pred & guesses.eq(targets), pred & guesses.eq(model.config.mask_token_id)]
    if eos_id is not None:
        expected = pred & targets.eq(eos_id)
        predicted = pred & guesses.eq(eos_id)
        sites.extend((expected, predicted & expected, predicted & ~expected))
    counts = torch.stack([mask.sum(1) for mask in sites], dim=1).tolist()
    pairs = None
    if calibrate:
        # Match greedy decoding without changing raw scores. Retain two scalars per target on CPU.
        confidence, token = model._generation_probs(masked_logits, 1.0).max(-1)
        values = torch.stack((confidence, token.eq(targets[pred]).float()), dim=1).cpu()
        pairs = values.split([row[0] for row in counts])
    return losses.tolist(), counts, pairs


def _calibration_group(chunks, threshold):
    def stats(values):
        confidence, accuracy = values.double().mean(0).tolist() if len(values) else (None, None)
        return dict(count=len(values), mean_confidence=confidence, accuracy=accuracy)

    values = torch.cat(chunks) if chunks else torch.empty(0, 2)
    n = len(values)
    indices = torch.bucketize(values[:, 0].contiguous(), torch.arange(1, 10) / 10, right=True)
    bins = [dict(lower=i / 10, upper=(i + 1) / 10, **stats(values[indices == i])) for i in range(10)]
    error = sum(b["count"] * abs(b["accuracy"] - b["mean_confidence"]) for b in bins if b["count"])
    above = None
    if threshold is not None:
        selected = stats(values[values[:, 0] >= threshold])
        above = dict(count=selected["count"], coverage=selected["count"] / n if n else None,
                     accuracy=selected["accuracy"])
    return dict(**stats(values), bins=bins, ece=error / n if n else None, at_threshold=above)


@torch.inference_mode()
def evaluate_mask_loss(model, heldout, batch_size, device, precision="fp32", *, eos_id=None,
                       calibration=False, confidence_threshold=None):
    """Average CE over windows and raw prediction counts over supervised tokens."""
    heldout.epoch = 0
    groups = ("all", "full", "partial")
    partial = ("partial_0_25", "partial_25_50", "partial_50_75", "partial_75_100")
    breakdown = (*partial, "full_without_history", "full_with_history")
    fields = ("masked_tokens", "top1_correct", "raw_mask_predictions")
    if eos_id is not None:
        fields += ("eos_targets", "eos_hits", "eos_false_positives")
    totals = {name: dict(windows=0, loss_sum=0.0, **dict.fromkeys(fields, 0)) for name in (*groups, *breakdown)}
    calibrate = calibration or confidence_threshold is not None
    if calibrate:
        samples_by_group = {name: [] for name in ("all", "full_with_history", "full_without_history", "partial")}
    digest = hashlib.sha256()
    for start in range(0, len(heldout), batch_size):
        samples = []
        for index in range(start, min(start + batch_size, len(heldout))):
            sample = heldout[index]
            digest.update(encode_json([item.tolist() if isinstance(item, torch.Tensor) else item for item in sample]))
            digest.update(b"\n")
            samples.append(sample)
        batch = collate_blocks(samples, model.config.mask_token_id)
        with torch.autocast(device_type=torch.device(device).type, dtype=torch.bfloat16,
                            enabled=precision == "bf16"):
            losses, counts, pairs = _window_metrics(model, batch, device, eos_id, calibrate)
        for i, (sample, loss, values) in enumerate(zip(samples, losses, counts)):
            require(math.isfinite(loss), "non-finite mask loss")
            fraction = sample[3].item()
            if fraction == 1.0:
                group = "full"
                bucket = "full_with_history" if sample[4] > BLOCK_SIZE else "full_without_history"
            else:
                group = "partial"
                bucket = partial[math.ceil(4 * fraction) - 1]
            if calibrate:
                samples_by_group["all"].append(pairs[i])
                samples_by_group[bucket if group == "full" else group].append(pairs[i])
            for name in ("all", group, bucket):
                row = totals[name]
                row["windows"] += 1
                row["loss_sum"] += loss
                for field, value in zip(fields, values):
                    row[field] += value
    for row in totals.values():
        loss_sum, tokens = row.pop("loss_sum"), row["masked_tokens"]
        loss = loss_sum / row["windows"] if row["windows"] else None
        row.update(mask_loss=loss, exp_mask_loss=math.exp(loss) if loss is not None else None,
                   top1_accuracy=row["top1_correct"] / tokens if tokens else None,
                   raw_mask_rate=row["raw_mask_predictions"] / tokens if tokens else None)
        if eos_id is not None:
            positives = row["eos_targets"]
            negatives = tokens - positives
            row["eos_recall"] = row["eos_hits"] / positives if positives else None
            row["eos_false_positive_rate"] = row["eos_false_positives"] / negatives if negatives else None
    result = dict(scores={name: totals[name] for name in groups},
                breakdown={name: totals[name] for name in breakdown},
                windows_sha256=digest.hexdigest(), seed=heldout.seed, epoch=0,
                block_sampling="random_two",
                reduction="mean masked-token CE per window, then mean over windows",
                prediction_reduction="Raw argmax before decode filtering, micro-averaged over supervised tokens. "
                                     "EOS recall uses EOS targets and false positive rate uses non-EOS targets. "
                                     "Empty denominators give null.",
                exp_mask_loss_meaning="exp(mask_loss); masked reconstruction diagnostic, not autoregressive perplexity",
                grouping="full iff actual masked fraction is 1, including singleton tails. "
                         "Partial percent ranges exclude the lower bound and include the upper bound below 100%.")
    if calibrate:
        result["calibration"] = dict(
            mask_precision=precision, softmax_precision="fp32", temperature=1.0, confidence_threshold=confidence_threshold,
            method="Teacher-forced masked targets only. Greedy maximum after excluding MASK, with EOS allowed. "
                   "Bins include the lower bound and exclude the upper bound except 1. ECE is token-weighted. "
                   "Threshold selection includes equality.",
            groups={name: _calibration_group(parts, confidence_threshold) for name, parts in samples_by_group.items()})
    return result


def _context_batch(heldout, eos, mask_id):
    """Pair each second body block with its real prefix and a distinct donor prefix."""
    width = BLOCK_SIZE
    docs = {}
    for doc, (offset, size) in enumerate(heldout.index):
        if int(size) >= 2 * width:
            ids = heldout.tokens[int(offset):int(offset) + 2 * width].tolist()
            if eos not in ids:
                docs[doc] = ids
    require(len(docs) >= 2, "context probe needs two documents with at least 32 body tokens")
    # Prefer the first valid rotation in cache order. Group duplicate prefixes if needed.
    for order in (list(docs), sorted(docs, key=lambda d: docs[d][:width])):
        for shift in range(1, len(order)):
            donor = dict(zip(order, order[shift:] + order[:shift]))
            if all(docs[d][:width] != docs[donor[d]][:width] for d in docs):
                break
        else:
            continue
        break
    else:
        raise ValueError("cannot pair every document with a distinct prefix")

    block_ids = torch.arange(2 * width) // width
    rows, samples = [], []
    for doc, ids in docs.items():
        truth = torch.tensor(ids)
        other = torch.tensor(docs[donor[doc]][:width])
        order = torch.randperm(width, generator=torch.Generator().manual_seed(heldout.seed + doc)).tolist()
        rows.append(dict(doc=doc, donor=donor[doc], mask_order=order))
        for k in range(1, width + 1):
            normal = blocks.build_block_sample(truth, width, width, order[:k], mask_id)
            wrong = normal[0].clone()
            wrong[0, :width] = other
            samples.extend([(*normal, block_ids), (wrong, *normal[1:], block_ids)])
    batch = collate_blocks(samples, mask_id)
    digest = hashlib.sha256(encode_json(rows))
    for tensor in batch:
        digest.update(tensor.numpy().tobytes())
    return batch, digest.hexdigest()


@torch.inference_mode()
def evaluate_context_probe(model, heldout, eos, batch_size, device):
    batch, digest = _context_batch(heldout, eos, model.config.mask_token_id)
    results = []
    for start in range(0, len(batch[0]), batch_size):
        x, y, pred, t, valid, block_ids = (a[start:start + batch_size].to(device) for a in batch)
        logits = model(x, t, key_valid=valid, block_ids=block_ids)[pred]
        guesses, labels = logits.argmax(-1), y[pred]
        scores = (torch.nn.functional.cross_entropy(logits, labels, reduction="none"),
                  guesses == labels, guesses == model.config.mask_token_id)
        sums = torch.zeros((*x.shape, 3), device=device)
        sums[pred] = torch.stack(scores, dim=1)
        results.append(sums.sum(dim=1))
    # Preserve equal weight per document and per k, including the one-token windows.
    metrics = torch.cat(results).double().cpu().reshape(-1, BLOCK_SIZE, 2, 3)
    metrics /= torch.arange(1, BLOCK_SIZE + 1)[None, :, None, None]
    require(torch.isfinite(metrics).all(), "non-finite masked recovery metrics")

    def stats(pair):
        (ce, top1, raw), (other_ce, other_top1, other_raw) = pair.tolist()
        return dict(ce=ce, mismatch_ce=other_ce, ce_gain=other_ce - ce,
                    top1=top1, mismatch_top1=other_top1, top1_gain=top1 - other_top1,
                    raw_mask_rate=raw, mismatch_raw_mask_rate=other_raw, raw_mask_reduction=other_raw - raw)

    by_k = metrics.mean(0)
    windows = len(metrics) * BLOCK_SIZE
    return dict(documents=len(metrics), seed=heldout.seed, precision="fp32", inputs_sha256=digest,
                windows_per_condition=windows, masked_tokens_per_condition=windows * (BLOCK_SIZE + 1) // 2,
                method="First two body blocks, one nested mask order per document. "
                       "Equal weight over documents and k. Positive gains favor the real prefix.",
                mean=stats(by_k.mean(0)), by_k=[dict(k=k, **stats(pair)) for k, pair in enumerate(by_k, 1)])


def visible(ids, eos):
    return ids[:ids.index(eos)] if eos in ids else ids


def validate_tokenizer(tokenizer, cfg, eos, *, qwen3=False):
    size = len(tokenizer)
    synthetic_mask = cfg.vocab_size == size + 1 and cfg.mask_token_id == size
    vocab = tokenizer.get_vocab()
    if qwen3:
        # FineWeb ends a document with EOT. The tokenizer's EOS ends a chat turn.
        require(size == config.QWEN3_VOCAB_SIZE and synthetic_mask and tokenizer.mask_token_id is None
                and eos == config.QWEN3_EOT_ID and tokenizer.eos_token_id == config.QWEN3_CHAT_EOS_ID
                and vocab.get("<|endoftext|>") == eos and vocab.get("<|im_end|>") == tokenizer.eos_token_id
                and tokenizer.encode("<|endoftext|>", add_special_tokens=False) == [eos]
                and tokenizer.encode("<|im_end|>", add_special_tokens=False) == [tokenizer.eos_token_id],
                "Qwen3 tokenizer vocabulary, EOT, chat EOS or MASK differs")
    else:
        require(tokenizer.eos_token_id == eos, "loaded tokenizer vocabulary, EOS or MASK differs")
    require((cfg.vocab_size == size or synthetic_mask)
            and (tokenizer.mask_token_id is None or tokenizer.mask_token_id == cfg.mask_token_id)
            and all(0 <= token < size for token in vocab.values()),
            "loaded tokenizer vocabulary, EOS or MASK differs")
    return synthetic_mask


def render_tokens(tokenizer, ids, mask_id):
    if mask_id < len(tokenizer) or mask_id not in ids:
        return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    # Historical MindLM models append a MASK ID outside the tokenizer vocabulary.
    # Decode known spans separately so that this invalid output cannot disappear.
    parts, start = [], 0
    for i, token in enumerate(ids):
        if token == mask_id:
            parts.append(tokenizer.decode(ids[start:i], skip_special_tokens=False,
                                          clean_up_tokenization_spaces=False))
            parts.append(f"[MASK:{mask_id}]")
            start = i + 1
    parts.append(tokenizer.decode(ids[start:], skip_special_tokens=False, clean_up_tokenization_spaces=False))
    return "".join(parts)


def repetition_counts(ids, block_size=BLOCK_SIZE):
    """Only count trigrams wholly inside a generated block; exclude the prompt."""
    rows = []
    for start in range(0, len(ids), block_size):
        end = min(start + block_size, len(ids))
        candidates = repeats = cross_block = 0
        for i in range(start, end - 2):
            candidates += 1
            previous = [j for j in range(i) if ids[j:j + 3] == ids[i:i + 3]]
            repeats += bool(previous)
            cross_block += any(j + 3 <= start for j in previous)
        rows.append(dict(candidates=candidates, repeats=repeats, cross_block_repeats=cross_block))
    return rows


def summarize_continuations(rows, eos, gen_len, mask_token_id=None):
    def summarize(sequences):
        counts = {f"block_{i + 1}": dict(candidates=0, repeats=0, cross_block_repeats=0)
                  for i in range(math.ceil(gen_len / BLOCK_SIZE))}
        for seq in sequences:
            for i, row in enumerate(repetition_counts(seq)):
                for key, value in row.items():
                    counts[f"block_{i + 1}"][key] += value
        counts["all"] = {key: sum(row[key] for row in counts.values())
                         for key in ("candidates", "repeats", "cross_block_repeats")}
        for row in counts.values():
            row["repeat_rate"] = row["repeats"] / row["candidates"] if row["candidates"] else None
            row["cross_block_repeat_rate"] = row["cross_block_repeats"] / row["candidates"] if row["candidates"] else None
        lengths = [len(seq) for seq in sequences]
        return dict(documents=len(sequences), mean_tokens=sum(lengths) / len(lengths) if lengths else None,
                    min_tokens=min(lengths) if lengths else None, max_tokens=max(lengths) if lengths else None,
                    repetition=counts)
    generated = [visible(row["generated_ids"], eos) for row in rows]
    reference = [visible(row["reference_ids"], eos) for row in rows]
    result = summarize(generated)
    result.update(eos_documents=sum(eos in row["generated_ids"] for row in rows),
                  budget_exhausted_documents=sum(eos not in row["generated_ids"] and len(row["generated_ids"]) == gen_len
                                                 for row in rows),
                  generated_mask_tokens=sum(seq.count(mask_token_id) for seq in generated) if mask_token_id is not None else None,
                  reference=summarize(reference),
                  method="micro-average over complete within-block trigrams before first EOS; prompt excluded; "
                         "repeat matches any earlier generated start; cross-block match must end before current block; "
                         "reference uses its own EOS/length and is descriptive, not a paired quality score")
    return result


def summarize_denoising(records):
    def histogram(values):
        return dict(Counter(str(value) for value in values))

    rounds, first, last = [], [], []
    skipped = 0
    for row in records:
        block = turn = pending = 0
        committed = removed = prefix = 0
        for step in row["trace"]:
            before, count = step["remaining"], step["committed"]
            cut = step.get("skipped_after_eos", 0)
            if not pending:
                require(not removed, "denoising continued after EOS")
                first.append(step)
                prefix, pending = committed, before
            turn += 1
            require((step["block"], step["step"]) == (block, turn)
                    and all(type(n) is int for n in (before, count, cut)) and before == pending
                    and 0 < before <= BLOCK_SIZE and 0 <= count <= before and 0 <= cut <= before - count
                    and (not cut or count > 0), "invalid denoising block progress")
            rounds.append(step)
            committed += count
            removed += cut
            pending -= count + cut
            if not pending:
                last.append(step)
                block, turn = block + 1, 0
        require(block and not pending, "denoising trace has incomplete blocks")
        visible = row["visible_tokens"]
        require((prefix <= visible < committed) if row["eos"] else (visible == committed and not removed),
                "denoising trace disagrees with visible tokens or EOS")
        skipped += removed
    require(first, "denoising trace has no blocks")
    internal = sum(step["committed"] for step in rounds)
    displayed = sum(row["visible_tokens"] for row in records)
    eos = sum(row["eos"] for row in records)
    return dict(documents=len(records), blocks=len(first), rounds=len(rounds),
                mean_rounds_per_block=len(rounds) / len(first),
                rounds_per_block=histogram(step["step"] for step in last),
                committed_per_round=histogram(step["committed"] for step in rounds),
                first_round_committed=histogram(step["committed"] for step in first),
                mean_first_round_committed=sum(step["committed"] for step in first) / len(first),
                fallback_rounds=sum(step["fallback"] for step in rounds),
                forced_tokens=sum(step["forced"] for step in rounds),
                internal_tokens=internal, visible_tokens=displayed, eos_tokens=eos,
                discarded_after_eos=internal - displayed - eos, skipped_after_eos=skipped)


@torch.inference_mode()
def generate_continuations(model, heldout, tokenizer, device, gen_len, steps_per_block, limit=None, *,
                           confidence_threshold=None, denoising=None, eos_id=None, early_eos=True):
    rows, eligible = [], 0
    eos = tokenizer.eos_token_id if eos_id is None else eos_id
    options = {} if early_eos else {"early_eos": False}
    render = lambda ids: render_tokens(tokenizer, ids, model.config.mask_token_id)
    for doc, (offset, size) in enumerate(heldout.index):
        ids = heldout.tokens[int(offset):int(offset) + int(size)].tolist()
        if len(visible(ids, eos)) <= BLOCK_SIZE:
            continue
        eligible += 1
        if limit is not None and len(rows) >= limit:
            continue
        prompt, reference = ids[:BLOCK_SIZE], ids[BLOCK_SIZE:BLOCK_SIZE + gen_len]
        trace = [] if denoising is not None else None
        output = model.generate_blockwise(torch.tensor(prompt, dtype=torch.long, device=device), gen_len=gen_len,
            block_size=BLOCK_SIZE, steps_per_block=steps_per_block, temperature=1.0, sample=False,
            editing_threshold=None, repetition_penalty=1.0, eos_token_id=eos,
            confidence_threshold=confidence_threshold, denoise_trace=trace, **options).tolist()
        require(output[:BLOCK_SIZE] == prompt and 0 < len(output) - BLOCK_SIZE <= gen_len,
                "decoder changed prompt or returned invalid length")
        generated = output[BLOCK_SIZE:]
        require(all(0 <= token < model.config.vocab_size for token in generated), "decoder returned invalid token ID")
        if denoising is not None:
            denoising.append(dict(doc=doc, trace=trace, visible_tokens=len(visible(generated, eos)), eos=eos in generated))
        rows.append(dict(doc=doc, prompt_ids=prompt, reference_ids=reference, generated_ids=generated,
                         prompt=render(prompt), reference=render(visible(reference, eos)),
                         continuation=render(visible(generated, eos))))
        if len(rows) % 32 == 0:
            print(f"[continuation] documents={len(rows)}", flush=True)
    require(rows, "no heldout documents have more than 16 body tokens for continuation")
    corpus = [[row["doc"], row["prompt_ids"], row["reference_ids"]] for row in rows]
    return rows, dict(heldout_documents=len(heldout.index), eligible_documents=eligible,
                      evaluated_documents=len(rows), corpus_sha256=hashlib.sha256(encode_json(corpus)).hexdigest(),
                      selection="first eligible heldout documents in cache order; body length > 16")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", type=Path, help="V3 or 800M V4 pretraining cache")
    source.add_argument("--index_dir", type=Path, help="FineWeb MMIDIDX directory for Qwen3 checkpoints")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32", help="mask loss only; generation stays FP32")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=713, help="fixed masked-window seed (training seed + 713 reproduces its windows)")
    parser.add_argument("--generation-docs", type=int, help="first N eligible heldout documents; default: all")
    parser.add_argument("--context-probe", action="store_true",
                        help="compare true and mismatched prefixes at all 16 mask counts on eligible documents in FP32")
    parser.add_argument("--gen-len", type=int, default=48)
    parser.add_argument("--steps-per-block", type=int, default=16)
    parser.add_argument("--no-early-eos", dest="early_eos", action="store_false",
                        help="finish the entire block before truncating at EOS (legacy decoding)")
    parser.add_argument("--confidence-threshold", type=float,
                        help="commit all candidates at or above this confidence, enabling both diagnostics")
    parser.add_argument("--denoise-stats", action="store_true", help="record every denoising round and block totals")
    parser.add_argument("--calibration", action="store_true", help="measure confidence on fixed heldout masked targets")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trust-tokenizer-code", action="store_true",
                        help="allow verified local tokenizer Python code; files remain local-only")
    args = parser.parse_args(argv)
    dynamic = args.confidence_threshold is not None
    if dynamic and not 0 <= args.confidence_threshold <= 1:
        parser.error("--confidence-threshold must be finite and in [0, 1]")
    if min(args.batch_size, args.gen_len, args.steps_per_block, args.threads) < 1 or (
            args.generation_docs is not None and args.generation_docs < 1):
        parser.error("batch size, generation limits, steps and threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    stage = args.output.with_name(args.output.name + ".partial")
    if os.path.lexists(args.output) or os.path.lexists(stage):
        raise FileExistsError("output or partial output already exists")
    saved, cfg, manifest, heldout = load_inputs(args.checkpoint, args.cache, args.tokenizer, args.seed,
                                               index_dir=args.index_dir)
    require(BLOCK_SIZE + args.gen_len <= cfg.max_seq_len, "prompt plus generation exceeds checkpoint context")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True,
                                              trust_remote_code=args.trust_tokenizer_code)
    eos = manifest["eos_id"]
    qwen3 = saved["model_version"] == config.QWEN3_MODEL_VERSION
    synthetic_mask = validate_tokenizer(tokenizer, cfg, eos, qwen3=qwen3)
    torch.set_num_threads(args.threads)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    with torch.random.fork_rng(devices=[]):
        model = MiniDLLM(cfg)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.float().to(args.device).eval()
    metadata = dict(checkpoint_sha256=file_sha(args.checkpoint),
                    tokenizer_sha256=manifest["tokenizer_sha256"], config=saved["config"], schedule=saved["schedule"],
                    checkpoint_step=saved.get("step"), checkpoint_epoch=saved.get("epoch"),
                    source_sha256={Path(module.__file__).name: file_sha(module.__file__)
                                   for module in (model_module, blocks, config, pretrain_data)},
                    evaluator_sha256=file_sha(__file__), torch_version=str(torch.__version__),
                    device=args.device, batch_size=args.batch_size, threads=args.threads,
                    trust_tokenizer_code=args.trust_tokenizer_code, synthetic_mask_token=synthetic_mask,
                    mask_precision=args.precision, generation_precision="fp32")
    if manifest["version"] == 4:
        metadata.update(model_version=saved["model_version"], checkpoint_kind=saved["checkpoint_kind"],
                        eval_max_seq_len=manifest["eval_max_seq_len"])
    if qwen3:
        from minidllm import fineweb, packed_data

        metadata.update(source_format=manifest["source_format"], token_dtype=manifest["token_dtype"],
                        pretrain_eos_id=eos, tokenizer_eos_id=tokenizer.eos_token_id,
                        indexed_tokenizer_sha256=manifest["indexed_tokenizer_sha256"],
                        training_selection=manifest["selection"], source_meta_sha256=manifest["source_meta_sha256"],
                        source_file_sha256=manifest["source_file_sha256"], holdout_sha256=manifest["holdout_sha256"],
                        source_bins_verified=False)
        metadata["source_sha256"].update({Path(m.__file__).name: file_sha(m.__file__) for m in (packed_data, fineweb)})
    else:
        metadata.update(cache_manifest_sha256=file_sha(args.cache / "manifest.json"),
                        verified_cache_files=["holdout.index", "holdout.tokens"])
    del saved
    if args.context_probe:
        print("[context] comparing real and mismatched prefixes", flush=True)
        probe = evaluate_context_probe(model, heldout, eos, args.batch_size, args.device)
    stage.mkdir(parents=True)
    print("[mask] evaluating fixed epoch-0 heldout windows", flush=True)
    losses = evaluate_mask_loss(model, heldout, args.batch_size, args.device, args.precision,
                                eos_id=eos, calibration=args.calibration,
                                confidence_threshold=args.confidence_threshold)
    calibration = losses.pop("calibration", None)
    traces = [] if dynamic or args.denoise_stats else None
    rows, selection = generate_continuations(model, heldout, tokenizer, args.device,
                                             args.gen_len, args.steps_per_block, args.generation_docs,
                                             confidence_threshold=args.confidence_threshold, denoising=traces,
                                             eos_id=eos, early_eos=args.early_eos)
    if qwen3:
        selection["selection"] = "first eligible heldout documents in index order; body length > 16"
    for name, records in (("continuations", rows), ("denoising", traces)):
        if records is not None:
            with (stage / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
                for row in records:
                    stream.write(encode_json(row).decode("utf-8") + "\n")
    summary = dict(status="complete", metadata=metadata, mask=losses, selection=selection,
                   decode=dict(prompt_tokens=BLOCK_SIZE, block_size=BLOCK_SIZE, gen_len=args.gen_len,
                               steps_per_block=args.steps_per_block, sample=False, temperature=1.0,
                               repetition_penalty=1.0, editing_threshold=None, suppress_mask_token=True,
                               eos_token_id=eos, early_eos=args.early_eos),
                   continuation=summarize_continuations(rows, eos, args.gen_len, cfg.mask_token_id),
                   continuations_sha256=file_sha(stage / "continuations.jsonl"))
    if args.context_probe:
        summary["context_probe"] = probe
    if traces is not None or calibration is not None:
        summary["decode"].update(mode="confidence_threshold" if dynamic else "fixed",
                                 confidence_threshold=args.confidence_threshold)
    if traces is not None:
        summary["denoising"] = summarize_denoising(traces)
        summary["denoising_sha256"] = file_sha(stage / "denoising.jsonl")
    if calibration is not None:
        summary["calibration"] = calibration
    (stage / "summary.json").write_bytes(encode_json(summary) + b"\n")
    stage.rename(args.output)
    print(f"Published {args.output / 'summary.json'}", flush=True)
    return summary


if __name__ == "__main__":
    main()
