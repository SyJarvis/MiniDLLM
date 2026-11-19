"""Data loading for MiniDLLM. Reuses the MindLM BPE tokenizer.

Pretrain corpus: jsonl lines of {"text": "..."} (e.g. pretrain_t2t.jsonl).
"""
import json

import torch
from transformers import AutoTokenizer


class MiniDLLMData:
    def __init__(self, config):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.tokenizer_path, trust_remote_code=True)
        self.mask_id = config.mask_token_id

    def encode(self, text, max_len=None):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if max_len is not None:
            ids = ids[:max_len]
        return ids

    def pretrain_sequences(self, data_path=None, max_rows=None, max_len=None,
                           start_row=0):
        """Load sequences from raw JSONL rows [start_row, start_row + max_rows)."""
        data_path = data_path or self.config.data_path
        max_len = max_len or self.config.max_seq_len
        seqs = []
        with open(data_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if max_rows is not None and i >= start_row + max_rows:
                    break
                if i < start_row:
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                text = obj.get("text", "")
                if not text:
                    continue
                ids = self.encode(text, max_len=max_len)
                if len(ids) >= 4:
                    seqs.append(torch.tensor(ids, dtype=torch.long))
        return seqs

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)


def collate_pretrain(batch, mask_id, max_len):
    """batch: list of 1D token tensors -> (padded_ids, mask)."""
    B = len(batch)
    L = max_len
    ids = torch.full((B, L), mask_id, dtype=torch.long)
    mask = torch.zeros((B, L), dtype=torch.bool)
    for b, seq in enumerate(batch):
        n = min(len(seq), L)
        ids[b, :n] = seq[:n]
        mask[b, :n] = True
    return ids, mask
