# MiniDLLM 文档索引

## 当前主线

- [新架构 LR 5e-4 预训练](experiments/records/pretrain-lr5e-4-20261125.md) · 2026-11-25 11:19:02 已启动；11:26:45 快照为 step 1120 / 119,093，首个完整断点核验通过，终点 LR 5e-5，不自动接 SFT。

- [正式训练总表](experiments/training-runs.md) · 保留前三轮实际结果，记录第 4 轮运行；分别列出 PT、SFT 状态及不同验证口径。

- [新架构底座接 10,000 步 SFT](experiments/records/architecture-sft-20261125.md) · 2026-11-25 已完成，1,244,012 块全量验证 loss 3.69481，CPU 已完成 100 道生成题与 4,096 块验证，详情见运行记录。
- [新架构预训练与 256 篇续写评测](experiments/records/architecture-pretrain-20261124.md) · 一轮预训练已完成；mask 验证损失下降，重复率改善尚未得到明确支持。
- [1024 上下文训练指南](guides/training.md) · 从随机初始化预训练到 10,000 步 SFT，再到固定题集验收。
- [800M 路线图](roadmap.md) · 已有结果、选择块注意力与末块补齐的依据，以及从头预训练的配置。

## 实验记录

[800M 实验报告与逐例结果](experiments/records/README.md) 收录 SFT 方法对照、完整预训练及 SFT 验收、256 篇重复率评测，以及替换前一块后的逐篇续写。

早期 v1/v2、v3 规模实验、早期 SFT 与短程方法诊断统一从[历史实验入口](experiments/archive.md)查阅；原路径与证据保持不变。

## 参考资料

- [LLaDA2.1、Mercury-3 与早期 MiniDLLM 的架构对比](references/MODEL_COMPARISON.md)
- `private/` 存放私有研究笔记。
