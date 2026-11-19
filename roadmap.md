# MiniDLLM v3 800M 路线图

截至 2026-11-19。项目总体方向为 Pretrain → SFT → LoRA → RL；以下仅记录 v3 800M 的当前进展与下一步，不把后续阶段视为已批准的训练任务。

## 已完成

- 预训练 epoch1 完成，共 119,093 步；checkpoint：`h100-04:/home/runke/minidllm-v3-800m-20261117/out/v3_800m.pt.epoch1`。
- 固定留出 masked-row loss 为 **4.56053**；只评测新末尾留出候选的首 256 条有效原文，**并非全量留出**。
- checkpoint 核验与固定 24 条续写已完成。用户初步认可生成效果，但事实问答有明显错误；严格人工判读的事实题整体正确数为 **0/15**。详见 [epoch1 生成与核验记录](docs/experiments/v3-800m-epoch1-generation-20261118.md)。
- SFT 原始数据 `gongjy/minimind_dataset/sft_t2t.jsonl` 已下载并完成结构扫描；内容质量仍待评估，见 [SFT 方案与数据现状](sft.md)。
- SFT epoch1 已完成：`h100-04:/home/runke/minidllm-sft-v3-800m-bf16-gb128-ckpt-wandb-20261118/logs/train.exit=0`，2026-11-18 21:50:32（+08:00）结束，step **112,948**；固定 SFT cache 的 **148,357 个 eval blocks** 上 loss **3.492984**。checkpoint：`h100-04:/home/runke/minidllm-sft-v3-800m-bf16-gb128-ckpt-wandb-20261118/out/sft_v3_800m.pt.epoch1`。
- [SFT epoch1 固定六题 CPU 推理对照](docs/experiments/v3-800m-sft-epoch1-block-attention-20261119.md)已完成：严格块因果推理与训练全双向注意力不一致；新掩码下首都题答错，生成质量未达标。六题不足以推断总体准确率。

## 下一步（待评估）

1. 评估 SFT 生成质量，分析训练/推理注意力差异与数据过滤问题，再决定是否需要后续工作；不预设新的训练授权或排期。
2. **预训练 epoch2 尚未启动且未获用户明确授权**；如考虑续训，需另行评估并取得授权。

参考：[v3 800M 预训练方案与评测口径](docs/experiments/v3-800m-plan-20261117.md)。
