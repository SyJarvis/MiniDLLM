# 新架构 LR 5e-4 预训练（2026-11-25 启动）

**状态：正式预训练已启动。** 前序 [10,000 步 SFT](architecture-sft-20261125.md)完成全量验证并正常退出，CPU 准备检查、代码冻结与 GPU 工程检查通过后，于 **2026-11-25 11:19:02（UTC+8）** 从随机权重启动本轮 **119,093 步**预训练。**11:26:45** 固定快照已到 **step 1120 / 119,093**，无错误或退出标记；首个 **step 1000 完整断点核验通过**。这是采集时点，不是实时步数；当前没有终点验证或生成评测结果。完成预训练后**不自动接 SFT**。[实际启动时间](reports/architecture-pretrain-20261125/logs/train.started)

## 正式配方

| 项目 | 本轮配置 |
| --- | --- |
| 容器运行目录 | `h100-04:minidllm-train:/workspace/runs/architecture-pretrain-20261125-78be10c6` |
| 宿主运行目录 | `/home/runke/minidllm-training/runs/architecture-pretrain-20261125-78be10c6` |
| 模型 | 804,652,544 参数；24 层、隐藏维度 1280、10 个 128 维头；Q/K Norm、50% Partial RoPE、独立 Embedding / LM Head |
| 初始化 | 从随机权重开始，无父 checkpoint；不接已有预训练或当前 SFT 权重 |
| 训练目标 | `mask_only`，仅当前块被遮盖的真实 token 原位置还原损失，无辅助损失 |
| 分词器 | MindLM，词表 6,401，MASK 6,400，EOS 2 |
| 预训练缓存 | `/workspace/runs/scratch-block1024-daL4pzG8/cache`；沿用原数据身份 |
| 上下文与注意力 | 1024 token、16-token 块，块内双向、块间单向；`block_causal`、`fixed_visible`；全局时间条件 |
| 训练量 | 7,621,911 篇有效训练文档，每篇抽两个目标块，共 15,243,822 窗口；1 epoch，119,093 步 |
| 并行 | h100-04，8×H100、BF16，每卡 microbatch 4，global batch 128 |
| 学习率 | 峰值 **`5e-4`**，warmup **200** 步，余弦衰减；最低比例 **0.1**，即终点 **`5e-5`** |
| 优化器与更新 | AdamW，weight decay 0.01；设置当前步 LR → 梯度裁剪（`grad_clip=1`）→ optimizer step → zero grad |
| 随机种子 | 0 |
| 保存 | 每 1,000 步保存完整状态，保留最新两个周期断点；完成一轮后保存 epoch1 权重 |
| 后续阶段 | 本次仅授权这轮预训练；结束后不自动启动 SFT |

与第 3 轮已完成预训练相比，本轮改为上述峰值学习率与非零终点；设置 LR → clip → step → zero grad 的更新顺序沿用既有实现。前三轮实际配方和指标保留原记录，不按新代码默认值回填。短程工程检查不代表整轮数值稳定性，也不预先承诺 loss 或生成质量收益。

## 数据身份与验收记录

MindLM tokenizer SHA-256 为 `cda80fb36e7229f6896a9bf74c1208d43771fec0d2a0b70ab73967e3f64b3532`，原始 JSONL SHA-256 为 `31efc9a6fa7430769c0e78cde1c8ec0273ac7bbad20614c0ee58bccef327cc9d`，缓存 manifest SHA-256 为 `44cdd269dc5f8f8f3d78c334edb3242709427beab7b1550749e5fd49b6a3d785`。运行前仍须核对所用文件与这些身份一致。[既有数据与验证口径](../training-runs.md#共同配方与数据身份)

终点验证沿用固定 256 篇留出、512 个 clean mask 窗口的终点验证。CPU 检查与冻结证据见下节；最终 epoch1 权重 SHA 与 mask loss 待产生后据实登记，当前没有终点权重或评测结果。

2026-11-25 **10:31:25（UTC+8）** 的前序 SFT 快照为 **step 7305 / 10,000**，八卡仍忙，无错误或退出标记。这是当时等待 GPU 释放的历史快照。当时登记的工程检查为八卡小模型恢复，以及真实 800M 按完整新日程训练至 step 220、保存并恢复至 step 240，覆盖 200 步 warmup 之后的更新；后续实际通过结果见下节。[前序 SFT 状态](reports/architecture-pretrain-20261125/inventory/sft-status-20261125T023125Z.json)

## 已完成的 CPU 准备检查与冻结

| 检查 | 已核实结果 |
| --- | --- |
| 本地相关测试 | 76 passed、2 deselected、0 skipped，exit 0；未选中的两个用例属于辅助损失，本轮为 mask-only |
| 远端同选集 | 76 passed、2 deselected、0 skipped，exit 0；隐藏 CUDA 设备，仅执行 CPU 检查 |
| 完整 119,093 步日程 | 按一次 optimizer update 计步：step 1 为 `2.5e-6`，step 200 为 `5e-4`，最后一步为 `5e-5`；warmup 递增，随后余弦非增且遵守 0.1 终点比例 |
| 保存恢复与兼容性 | 新非零 floor 纳入保存恢复契约，缺失契约字段或 floor 不匹配会拒绝恢复；CPU 模型 / Adam / RNG / 采样 / LR 对照通过，SFT 旧四参学习率公式保持一致 |
| 冻结身份 | 49 个文件校验通过；清单 SHA-256 `05cc94795509e5d1c11b6c6e1589eee8989ecc9f343efb40dc084af78ce39577` |

最低比例 0.1 约束余弦衰减段，warmup 开头低于 `5e-5` 是预期行为。以上是 CPU 证据，不代替新日程的 GPU 保存恢复或真实 800M 工程检查。[本地 readiness](reports/architecture-pretrain-20261125/local-readiness/readiness.json) · [完整日程数值](reports/architecture-pretrain-20261125/local-readiness/actual-horizon-check.json) · [远端测试日志](reports/architecture-pretrain-20261125/logs/targeted-tests.log) · [CPU 退出码](reports/architecture-pretrain-20261125/logs/cpu.exit)

独立运行使用本轮冻结的 `code/`。前序 SFT 已于 11:07:22（UTC+8）完成全量验证且两项 exit 均为 0，终点元数据和权重身份已核实，GPU 释放门控通过；GPU 工程通过审核后，正式命令已于 11:19:02（UTC+8）执行。[前序 SFT 完成门控](reports/architecture-pretrain-20261125/verification/sft-complete.json)[冻结清单](reports/architecture-pretrain-20261125/source-manifest.json) · [冻结核对](reports/architecture-pretrain-20261125/logs/cpu-snapshot.log) · [实际正式命令](reports/architecture-pretrain-20261125/logs/train-process.command.json)

## GPU 工程检查已通过

八卡 NCCL 小模型按本轮非零终点日程完成保存恢复对照，模型、各 rank RNG、采样与学习率严格一致；Adam 一、二阶矩通过既有 FP32 数值界 `world_size × float32 epsilon × tensor_max_abs`，不增加绝对误差下限。因此不将其描述为所有优化器状态逐位相同。[八卡恢复结果](reports/architecture-pretrain-20261125/verification/resume-8gpu/result.json)

真实 **804,652,544 参数**模型使用正式数据与完整 **119,093 步日程**，从随机初始化训练至 **step 220**，保存后恢复至 **step 240**。step 200 实测 LR 为 **`5e-4`**，已覆盖 warmup 后的峰值区间；两段记录的 loss、裁剪前梯度范数均有限。日志 loss 是 rank 0 最后一个 microbatch 的值，不能当作全局平均或验证损失。[峰值与日志检查](reports/architecture-pretrain-20261125/verification/peak-log-check.json)

两份真实断点均通过 CPU 检查：样本游标 **28,160 → 30,720**，8 份 rank RNG、225 份 Adam 参数状态（450 个矩张量）、模型与 moment 的形状 / 类型 / 有限值 / step 正确；数据摘要、架构、`min_lr_ratio=0.1` 和完整日程一致。这证明实际模型可更新、保存并恢复，**没有将 800M 恢复轨迹与不间断训练作逐位对照**。正式运行重新随机初始化，不加载工程权重。[step 220 核验](reports/architecture-pretrain-20261125/verification/checkpoint-step220.json) · [step 240 核验](reports/architecture-pretrain-20261125/verification/checkpoint-step240.json)

## 正式启动

启动前重新确认八卡显存和利用率均为 0、无计算进程，磁盘可用 **136.08 GiB**，高于要求的 80 GiB；49 个冻结文件再次核对通过、清单摘要不变。实际命令没有 `--resume`、初始化 checkpoint 或 `--stop_after_steps`，输出到本轮 `out/pretrain.pt`，从随机初始化按完整日程开始。[启动门控](reports/architecture-pretrain-20261125/logs/train-preflight.json) · [启动前冻结核对](reports/architecture-pretrain-20261125/logs/train-snapshot.log) · [实际命令](reports/architecture-pretrain-20261125/logs/train-process.command.json)

## 首个正式断点与运行快照

`out/pretrain.pt.step1000` 为 **9,656,190,411 字节**，样本游标 **128,000**，CPU 核验 exit 0。确认 **804,652,544 参数、8 份 rank RNG、225 份 Adam 参数状态（450 个一、二阶矩张量）**的形状、类型、有限值与 step 正确，实际保存 LR 为 **`0.0004999497306235468`**，完整日程为 119,093 步，终点 **`5e-5`**；缓存、分词器和新架构身份一致。[断点核验](reports/architecture-pretrain-20261125/verification/checkpoint-step1000.json) · [核验退出码](reports/architecture-pretrain-20261125/logs/checkpoint-1000.exit)

**2026-11-25 11:26:45（UTC+8）** 的固定快照中，最后一条日志为 **step 1120**，八卡活跃，磁盘可用 **127.08 GiB**，没有错误或退出标记，训练继续。`log_every=20`，快照原有 `step_count=56` 是打印的 `[step]` 行数，不是优化器更新次数；此处按日志中的 optimizer step 记录。[首断点后的状态快照](reports/architecture-pretrain-20261125/logs/status-first-checkpoint.json)

已准备 [step 1000 恢复命令示例](reports/architecture-pretrain-20261125/recovery-command-step1000.json)，**仅保存、未执行**。恢复须使用仍保留的断点、同一冻结代码 / 数据 / 完整日程及新的输出前缀；旧日程或缺失新契约字段的权重会被拒绝。step 1000 随保留最新两个周期断点的策略轮换。工程 step 220 / 240 权重和证据仍保留，本次未清理，也未将它们用于正式初始化。

返回[正式训练总表](../training-runs.md)。
