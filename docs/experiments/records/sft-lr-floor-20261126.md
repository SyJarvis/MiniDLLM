# 10% floor SFT 完成记录（2026-11-26）

**固定历史状态：2026-11-26 14:34:02（UTC+8）完成 10,000 步和末尾全量留出验证，两个实际退出码均为 0。** 正式启动于同日 13:00:58；13:02 时的运行中快照已是历史，不作为现在状态。该阶段仅执行 SFT 和训练器既有终点验证，不另启生成评测或 W&B 上传。

## 父子来源与结果

- 从[本轮 LR 5e-4 PT epoch1](pretrain-lr5e-4-20261125.md) **仅加载模型权重**，新建 AdamW 和完整 SFT 日程，不继承 PT 优化器。
- PT 父权重 SHA-256：`f7358dcab37485ab599efd78857126a53c72d11f5e8783ee7dce77822d649b27`。
- SFT step10000 权重 SHA-256：`26c870d10a45d6254fadc7bdf00af046481672efa8c435cf4c758f4de29e8739`，9,656,222,411 字节。
- 全量固定 **1,244,012 个 eligible 留出块**验证 loss：**3.907358292467114**。不是4096块子集、即时训练 loss 或生成质量指标。
- 完整状态为 step10,000 / 内部 epoch0 / sample cursor1,280,000，8-rank RNG、225份 Adam 参数状态。

[源 step10000 核心核验快照](reports/sft-full-epoch-20261126/remote-v2/verification-v2/source-step10000.json)记录精确 loss、父子 SHA、模型 / Adam 检查、原始恢复合同与派生的完整 epoch 延伸合同。

## 配方与日程

| 项目 | 本阶段配置 |
| --- | --- |
| 模型 | 804,652,544 参数；24层、d1280、10头、FFN5120；Q/K Norm、Partial RoPE0.5、独立 embedding/head |
| tokenizer | MindLM vocab6401 / MASK6400 / EOS2；SHA `cda80fb36e7229f6896a9bf74c1208d43771fec0d2a0b70ab73967e3f64b3532` |
| 数据与目标 | 1024/16、`block_causal` / `fixed_visible`，自然采样；仅被遮盖的真实回答 / EOS 损失，补位不计损失 |
| 缓存 fingerprint | `09fc6b5139855242b6a77c20ac5e20945ac215f8822f3fbf2ffaf1439142a3fd` |
| 并行与优化 | 8卡 BF16、每卡batch8/global128；AdamW、weight decay0.01、grad clip1、seed42 |
| 日程 | warmup200；第200步峰值`1e-5`，随后余弦到第10,000步`1e-6`；内置floor0.1，无额外floor CLI |
| 保存 | 每1000步完整断点，保留最新2份；终点 `.step10000` |

该阶段共访问 **1,280,000 个回答块**，不是遍历全部123,306,213个 eligible 训练块。恢复合同记录日程和floor，拒绝旧缺失或不匹配的合同；不能误用旧零floor冻结代码。

## 后续与证据边界

随后获授权从本阶段完整状态[继续完成训练视图一轮](sft-full-epoch-20261126.md)，保留模型、AdamW、RNG、cursor，以固定`1e-6`接续；这与首次 SFT 的“只加载 PT 模型”不同。

本页仅交付主线摘要及核心核验 JSON；不附完整训练 / 工程日志、冻结环境、权重或数据缓存，不承诺仅靠仓库精确复现历史运行。JSON 内路径标识历史资产，不是应递归纳入的依赖。可迁移命令与严格恢复约束见[训练指南](../../guides/training.md)。未开展本轮独立生成评测，不能据验证 loss 判断问答或重复率改善。

返回[文档索引](../../README.md)。
