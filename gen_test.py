"""Quick generation test for MiniDLLM (run in container)."""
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

prompts = ["人工智能", "请写一首关于秋天的诗", "什么是机器学习", "中国的首都是哪里", "今天天气怎么样"]
with torch.no_grad():
    for p in prompts:
        pid = data.encode(p, max_len=16)
        pid = torch.tensor(pid, dtype=torch.long, device=cfg.device)
        print(f"\n=== prompt: {p} ===")
        for steps in (8, 32, 64):
            out = model.generate(pid, gen_len=48, steps=steps,
                                 temperature=0.9, sample=False)
            print(f"  [steps={steps} argmax] {data.decode(out.tolist())}")
        out = model.generate(pid, gen_len=48, steps=32,
                             temperature=1.0, sample=True)
        print(f"  [steps=32 sample ] {data.decode(out.tolist())}")
