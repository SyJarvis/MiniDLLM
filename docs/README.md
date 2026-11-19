# MiniDLLM 文档索引

## 当前主线

- [1024 上下文训练指南](guides/training.md) · 从随机初始化预训练到 10,000 步 SFT，再到固定题集验收。
- [800M 路线图](roadmap.md) · 已有结果、选择块注意力与末块补齐的依据，以及从头预训练的配置。

## 实验记录

| 阶段 | 报告与记录 |
| --- | --- |
| v3 800M 预训练 | [预训练方案与评测口径](experiments/v3-800m/v3-800m-plan-20261117.md) · [首轮权重的固定生成与人工判读](experiments/v3-800m/v3-800m-epoch1-generation-20261118.md) |
| v3 800M 早期 SFT | [首版 SFT 方案与数据](experiments/v3-800m/sft.md) · [全双向与块因果推理的六题对照](experiments/v3-800m/v3-800m-sft-epoch1-block-attention-20261119.md) |
| v3 规模实验 | [四组结果汇总](experiments/scaling/v3-scale-comparison-report-20261117.md) · [仅扩数据](experiments/scaling/scale-data-only-20261113.md) · [仅扩模型](experiments/scaling/scale-model-only-20261113.md) · [同时扩数据与模型](experiments/scaling/scale-data-model-20261113.md) · [早期预训练复盘](experiments/scaling/v3-pretrain-postmortem.md) |
| v1 与 v2 | [早期训练日志](experiments/v1-v2/TRAINING_LOG.md) · [填充位问题记录](experiments/v1-v2/PRETRAIN_PADDING_ISSUE.md) · [v1/v2 对比报告](experiments/v1-v2/v1_v2_comparison_report.md) · [报告 PDF](experiments/v1-v2/MiniDLLM_v1_v2_对比实验报告.pdf) |

## 参考资料

- [LLaDA2.1、Mercury-3 与早期 MiniDLLM 的架构对比](references/MODEL_COMPARISON.md)
- `private/` 存放私有研究笔记。
