"""Diagnostic: does the model reconstruct masked tokens? (run in container)"""
import torch

from config import MiniDLLMConfig
from data import MiniDLLMData
from model import MiniDLLM

cfg = MiniDLLMConfig(device="cuda")
data = MiniDLLMData(cfg)
model = MiniDLLM(cfg).to(cfg.device)
ckpt = "/mnt/data2/reexen_datasets/llm_training/MindDiffLLM/out/pretrain_v2.pt"
model.load_state_dict(torch.load(ckpt, map_location="cuda"))
model.eval()

seqs = data.pretrain_sequences(data_path=cfg.data_path, max_rows=200, max_len=64)
print(f"loaded {len(seqs)} sequences")

with torch.no_grad():
    for frac in (0.3, 0.5, 0.7):
        correct = total = 0
        for s in seqs[:100]:
            s = s.to(cfg.device)
            L = len(s)
            n_mask = int(frac * L)
            idx = torch.randperm(L, device=cfg.device)[:n_mask]
            masked = s.clone()
            masked[idx] = cfg.mask_token_id
            t = torch.tensor([frac], device=cfg.device)
            logits = model(masked.unsqueeze(0), t)[0]  # (L,V)
            pred = logits[idx].argmax(-1)
            correct += (pred == s[idx]).sum().item()
            total += n_mask
        print(f"mask frac {frac}: top1 acc = {correct/total:.4f} ({correct}/{total})")
