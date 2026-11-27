# SFT 从 10,000 步继续完成一轮（2026-11-26）

**固定历史状态：截至 2026-11-26 16:57:14（UTC+8），正式续训运行中，累计 step10,369 / 963,330，较源阶段新增369次更新。** 同日16:53:15派发、16:53:16容器driver启动。本记录不是实时监控，不据此判断采集时点之后的状态，也不宣称已完成整轮。

## 来源与训练量

源阶段已于 **2026-11-26 14:34:02（UTC+8）** 完成10,000步及1,244,012个eligible留出块验证，精确loss **3.907358292467114**，见[SFT完成记录](sft-lr-floor-20261126.md)。

| 项目 | 本次续训合同 |
| --- | --- |
| SFT源 SHA-256 | `26c870d10a45d6254fadc7bdf00af046481672efa8c435cf4c758f4de29e8739` |
| 原PT父 SHA-256 | `f7358dcab37485ab599efd78857126a53c72d11f5e8783ee7dce77822d649b27` |
| 模型 | 804,652,544参数；24层、d1280、10头、FFN5120；Q/K Norm、Partial RoPE0.5、独立embedding/head |
| tokenizer与数据 | MindLM vocab6401 / MASK6400 / EOS2；1024上下文、16-token块；相同SFT缓存 |
| 缓存fingerprint | `09fc6b5139855242b6a77c20ac5e20945ac215f8822f3fbf2ffaf1439142a3fd` |
| 源状态 | global step10,000、内部epoch0、sample cursor1,280,000 |
| 总目标 | 遍历123,306,213个eligible训练回答块；`ceil(123306213 / 128) = 963330`次累计更新 |
| 源状态之后剩余 | 122,026,213块、953,330次更新；最后global batch为101，不丢弃 |
| 数据顺序 | 继续epoch0的seed42排列及mask，保留cursor，不重放前128万块 |
| 完整交接 | 保留模型、AdamW和所有rank RNG；全参数微调，不新建优化器 |
| 学习率 | 恒定`1e-6`（源峰值×floor）；不重新warmup，不拉伸历史余弦曲线 |
| 其余配方 | 8卡BF16、每卡batch8/global128、weight decay0.01、grad clip1；block_causal/fixed_visible、自然采样、仅mask回答/EOS损失、W&B disabled |

一轮包括前阶段已访问的1,280,000块；独立留出集不参与训练，原始过滤与划分不变，不表示原始JSONL每一行均被训练。核心身份与合同见[源完整状态核验JSON](reports/sft-full-epoch-20261126/remote-v2/verification-v2/source-step10000.json)。

## 保存、验证与恢复

- 按累计step每 **5000**步保存完整恢复断点，首次新保存为step15,000；保留本运行最近 **3**份常规断点。完成epoch另保存完整`out/sft.pt.epoch1`和`out/sft.pt`；滚动保留不删除旧run权重。
- 按累计step每 **50,000**步全量固定验证1,244,012个eligible留出块，不停训、不重置cursor，保存/恢复训练RNG；最后step963,330再全量验证。验证点的常规权重仍遵守滚动保留。
- 首次延伸使用`--extend_to_epoch SOURCE_SFT`，保留原PT `--init`验证来源，不传`--resume`。它与`--sft_steps`、`--stage_steps`互斥。
- 中途恢复保留同一`--extend_to_epoch`来源，再加`--resume 本阶段完整断点`并指定新输出前缀。CLI中的`--lr 1e-5 --warmup_steps 200`用于原合同校验，实际LR由源合同派生，不开启新warmup。
- 来源SHA、原合同、source step/epoch/cursor、固定LR、eligible块数、目标步数及验证间隔均入合同；不能通过普通`--resume`静默改变历史日程。`max_steps`、`pilot_steps`和`epochs!=1`不可截短或扩大本轮。

可迁移命令见[训练指南](../../guides/training.md)。

## 工程验收边界与启动快照

历史验收记录为本地176项测试通过，远端49项相关复测通过（不是远端重跑全部176项），其余CPU证据按冻结身份核验复用；v4 tiny八卡及真实804.65M `10000 → 10002 → 10004`保存恢复检查通过。原始命令配置错误、严格moments比较失败和目录准备失败均保留在未维护历史资产中，不改写为首次全部成功。上述测试是历史记录，**本次文档整理未重跑测试、训练或GPU验收**。

多rank NCCL验收仅对FP32 Adam moments使用既有`world_size × FP32 epsilon × tensor_max_abs`界限，无额外绝对容差下限；模型、RNG和其他状态仍严格比较。不能宣称所有优化器状态逐位一致，真实模型短程工程检查也不证明800M整轮轨迹一致或生成效果。

[正式启动核验JSON](reports/sft-full-epoch-20261126/formal-launch-verification.json)记录两个有效快照：16:55:45 step10,170 → **16:57:14 step10,369**；8个rank、实际LR `1e-6`，当时无错误和退出文件，来源SHA及完整目标相符。首次新保存尚未到达，**该快照尚无本阶段新全量验证结果**。此前5–6天估算只是启动期ETA，不是目前剩余时间或完成承诺。

## 交付范围

本页保留主线合同和两份小JSON；完整工程轨迹、原始失败日志、冻结源码、完整训练日志、权重及缓存不随主线交付。JSON中的历史路径和清单不要求递归纳入全部资产，不能据此声称外部clone即可精确复现历史环境。其他资料原地保留为未维护历史归档，不纳入当前导航。

返回[文档索引](../../README.md)。
