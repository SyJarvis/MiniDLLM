"""Evaluate masked-token reconstruction on held-out raw JSONL rows.

Usage: python eval.py --ckpt out/pretrain_500000rows_2ep.pt
"""
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import MiniDLLMConfig
from data import MiniDLLMData, collate_pretrain
from model import MiniDLLM


MASK_FRACTIONS = (0.3, 0.5, 0.7)


def evaluate(model, sequences, cfg, batch_size=16, seed=0, device="cpu"):
    """Return token-weighted masked loss and top-1 accuracy at fixed fractions."""
    if not sequences:
        raise ValueError("no evaluation sequences found")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    loader = DataLoader(sequences, batch_size=batch_size, shuffle=False,
                        collate_fn=lambda batch: collate_pretrain(
                            batch, cfg.mask_token_id, cfg.max_seq_len))
    torch.manual_seed(seed)
    model.eval()
    results = {}
    with torch.no_grad():
        for fraction in MASK_FRACTIONS:
            loss_sum = 0.0
            correct = 0
            count = 0
            for ids, valid_mask in loader:
                ids, valid_mask = ids.to(device), valid_mask.to(device)
                t = torch.full((len(ids),), fraction, device=device)
                masked_ids, prediction_mask = model.mask_sequence(ids, t, valid_mask)
                logits = model(masked_ids, t)
                targets = ids[prediction_mask]
                predictions = logits[prediction_mask]
                loss_sum += F.cross_entropy(predictions, targets,
                                            reduction="sum").item()
                correct += (predictions.argmax(dim=-1) == targets).sum().item()
                count += targets.numel()
            results[fraction] = {"loss": loss_sum / count,
                                 "top1": correct / count, "tokens": count}
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_path", default=None)
    ap.add_argument("--start_row", type=int, default=500000)
    ap.add_argument("--max_rows", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    if args.start_row < 500000:
        ap.error("--start_row must be >= 500000 to avoid training rows")
    if args.max_rows <= 0 or args.batch_size <= 0:
        ap.error("--max_rows and --batch_size must be positive")

    cfg = MiniDLLMConfig(device=args.device)
    path = args.data_path or cfg.data_path
    try:
        sequences = MiniDLLMData(cfg).pretrain_sequences(
            data_path=path, start_row=args.start_row, max_rows=args.max_rows)
    except (OSError, ValueError) as exc:
        ap.error(f"cannot load evaluation data: {exc}")
    if not sequences:
        ap.error(f"no evaluation sequences found in raw rows "
                 f"[{args.start_row}, {args.start_row + args.max_rows}) of {path}")

    model = MiniDLLM(cfg)
    try:
        weights = torch.load(args.ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(weights, strict=True)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        ap.error(f"cannot load checkpoint {args.ckpt} with current "
                 f"MiniDLLMConfig (legacy pretrain_v2.pt is incompatible): {exc}")
    model.to(cfg.device)
    results = evaluate(model, sequences, cfg, args.batch_size, args.seed, cfg.device)
    print(f"[eval] raw rows [{args.start_row}, {args.start_row + args.max_rows}) "
          f"from {path}: {len(sequences)} sequences")
    for fraction, metrics in results.items():
        print(f"mask={fraction:.1f} loss={metrics['loss']:.6f} "
              f"top1={metrics['top1']:.6f} tokens={metrics['tokens']}")


if __name__ == "__main__":
    main()
