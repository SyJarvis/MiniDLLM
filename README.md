# MiniDLLM

MiniDLLM 是一个 796,453,120 参数的离散掩码扩散语言模型。当前主线从随机权重预训练一轮，再做 10,000 步 SFT。两阶段均使用 1024-token 上下文和 16-token 块。方法选择与对照结果见[路线图](docs/roadmap.md)，各阶段的报告见[文档索引](docs/README.md)。

## 训练方法

预训练从文首按 16 个 token 划块，块内双向，每块可见本块和之前的块。每篇原文最多保留开头 1024 个 token，每轮抽取两个目标块。SFT 将每个合格 assistant 回合作为监督来源，已知对话前缀内双向可见，回答从首 token 重新划块。末块补齐到 16 槽，只在遮盖的真实回答 token 或 EOS 的原位置计算损失。

| 位置 | 用途 |
| --- | --- |
| `minidllm/model.py` | 模型、块注意力和迭代生成 |
| `minidllm/pretrain.py`、`minidllm/sft.py` | 两阶段的缓存准备与训练入口 |
| `minidllm/blocks.py` | 组装样本、批处理和去噪损失 |
| `evaluation/` | 固定题、块解码、评分和留出损失 |
| `tests/` | 数据边界、注意力、训练、权重交接和验收回归 |

## 复现 800M 训练

单机八卡预训练、SFT 和单卡验收的完整命令见[训练指南](docs/guides/training.md)。
