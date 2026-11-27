# SFT 从 10,000 步继续完成一轮（2026-11-26）

**状态：正式续训运行中。2026-11-26 16:53:15（UTC+8）派发、16:53:16 容器内 driver 启动；16:57:14 快照已到累计 step10369，实际新增 369 次更新。** 本地 176 项测试、远端 CPU 检查及 v4 八卡工程验收已通过。首次 tiny 八卡 moments 严格比较失败及后续执行目录准备失败均已保留；生产训练代码未因此改动。用户授权从最新 SFT 10,000 步完整断点继续，完成当前训练视图的一轮。这里的一轮是遍历 **123,306,213 个 eligible 训练回答块**，包括前阶段已经访问的 1,280,000 块；独立留出集不参与训练，原始数据的过滤与划分保持不变，不表示原始 JSONL 每一行都被训练。

## 来源与训练量

前阶段已于 **2026-11-26 14:34:02（UTC+8）** 完成 10,000 步及 1,244,012 个固定留出块验证，两个实际退出码均为 0，全量验证 loss **3.907358**。此前记录中的 13:02 启动状态是历史快照。[前阶段记录](sft-lr-floor-20261126.md)

| 项目 | 本次续训 |
| --- | --- |
| 独立运行目录 | `h100-04:minidllm-train:/workspace/runs/architecture-sft-20261126-171fae48`；正式输出 `out/sft.pt` |
| SFT 源断点 | `/workspace/runs/architecture-sft-lr-floor-20261126-25354965/out/sft.pt.step10000` |
| SFT 源 SHA-256 | `26c870d10a45d6254fadc7bdf00af046481672efa8c435cf4c758f4de29e8739` |
| 原 PT 父权重 | `/workspace/runs/architecture-pretrain-20261125-78be10c6/recovery-20261126-093323-step95000/out/pretrain.pt.epoch1` |
| 原 PT SHA-256 | `f7358dcab37485ab599efd78857126a53c72d11f5e8783ee7dce77822d649b27` |
| 模型与数据 | 804,652,544 参数；MindLM vocab6401；1024 上下文、16-token 块；相同 SFT cache1024 |
| 缓存 fingerprint | `09fc6b5139855242b6a77c20ac5e20945ac215f8822f3fbf2ffaf1439142a3fd` |
| 已完成状态 | global step 10,000、内部 epoch 0、sample cursor 1,280,000 |
| 总目标 | `ceil(123306213 / 128) = 963330` 个 optimizer updates |
| 剩余训练 | 122,026,213 个块、953,330 次更新；最后一次 global batch 为 **101**，不丢弃 |
| 数据顺序 | 继续原 epoch 0 的 seed42 排列和 mask，不重置游标，不从前 128 万块重来 |
| 优化器与随机性 | 保留源断点 AdamW、所有 rank RNG、模型和数据游标；全参数微调 |
| 学习率 | 延伸阶段恒定 **`1e-6`**，继承源阶段末尾 floor；不重新 warmup，不拉伸历史余弦曲线 |
| 其余配方 | 8 卡、BF16、每卡 batch8/global128、weight decay0.01、grad clip1；block_causal/fixed_visible，自然采样、仅 mask 回答/EOS 损失，W&B disabled |

## 保存、验证与恢复

按累计 global step **每 5,000 步保存一次完整恢复断点**，首次新保存为 step **15,000**，随后 20,000、25,000……；保留本次运行最近 **3 份**常规断点。最终完成一轮后另保存完整 `out/sft.pt.epoch1` 和 `out/sft.pt`。不永久保留每 50,000 步权重，不删除旧 run 的任何权重；滚动清理仅处理本次执行确实成功创建的常规断点。

按累计 global step **每 50,000 步执行一次全量固定留出验证**，评估 1,244,012 个 eligible 留出块；它不会提前停止训练，不重置数据游标，并保存/恢复训练 RNG。最后 step 963,330 再进行全量验证。保存和验证是两个独立频率，验证时点的常规 checkpoint 仍遵守滚动保留规则。

新增显式入口 `--extend_to_epoch SOURCE_SFT`，与 `--sft_steps`、`--stage_steps` 互斥；仍提供原 PT `--init` 以验证父来源。首次续训不传 `--resume`；本阶段中途恢复时，保留同一 `--extend_to_epoch` 来源，再传 `--resume 本阶段完整断点`，使用新的输出前缀。

CLI 中 `--lr 1e-5 --warmup_steps 200` 仍用于严格比对原阶段合同，**实际延伸 LR 从源合同的峰值×floor 派生为 1e-6**，并与源 Adam 的实际 LR 核对。新合同另外记录来源 SHA、原合同、源 step/epoch/cursor、恒定 LR、eligible 总块数、目标步数及验证间隔。普通 `--resume` 不放宽旧合同，不允许直接改变旧的总步数、学习率日程或来源；`max_steps`、`pilot_steps` 和 `epochs!=1` 不能截短或扩大本次一轮目标。

## 实现验证与启动边界

本地初始选集 **165 passed，0 skipped**，包含 38 项新增延伸测试；v3 在此基础上加入既有 moments 比较器的 11 项正反例测试，实际复跑结果为 **176 passed，0 skipped**。真实 tiny MiniDLLM 的 CPU 测试执行原阶段训练、完整状态交接、续训、保存后注入中断、再恢复：模型、Adam、RNG 和后续样本序列严格一致；覆盖非整 batch、每步固定 LR、每块仅访问一次、周期验证不停训及最新三份常规权重保留。测试让验证函数额外消耗 Python/NumPy/Torch RNG，确认训练随机流被还原。普通恢复合同、来源不匹配、验证间隔变更和非法截短参数的拒绝路径亦通过。

当前 v3 CPU 证据：[实际命令](reports/sft-full-epoch-20261126/local-verification/targeted-v3-command.json) · [176 项测试日志](reports/sft-full-epoch-20261126/local-verification/targeted-v3.log) · [退出码](reports/sft-full-epoch-20261126/local-verification/targeted-v3-status.json) · [版本与验收边界](reports/sft-full-epoch-20261126/local-verification/tests-delivery-v3.json)。

实际证据：[测试命令](reports/sft-full-epoch-20261126/local-verification/targeted-command.json) · [测试日志](reports/sft-full-epoch-20261126/local-verification/targeted.log) · [退出码](reports/sft-full-epoch-20261126/local-verification/targeted-status.json) · [测试覆盖与边界](reports/sft-full-epoch-20261126/local-verification/tests-delivery.json) · [本任务实现差异](reports/sft-full-epoch-20261126/local-implementation/implementation.diff) · [CLI 检查](reports/sft-full-epoch-20261126/local-implementation/cli-help.status.json)。生产 `sft.py` 冻结摘要为 `63f3126c014573205450945f8187862c1a63cfa1c7f3a5259d75d41b1d1c6851`；此处只确认本地 CPU 验收，不能替代后续 CUDA/BF16、多卡及真实 804.65M 工程检查。

GPU 工程验收和正式运行仍须在独立冻结目录进行；必须确认八卡空闲、磁盘可容纳常规断点、最终两份权重及原子发布临时文件。工程探针如需清理，仅限本次新建且已经核验的探针权重。正式续训从上述原始 step10000 接续，不使用工程探针状态。

## 远端 CPU 检查与执行配置修订

远端同选集 **164 passed、1 skipped**，退出码 0；唯一跳过项是容器内不存在的可选 MiniMind tokenizer，不是本次使用的 MindLM。首次 CPU 执行随后因 ops 命令误写 `--mode check_cache` 被 argparse 拒绝，缓存检查及整体 CPU 阶段退出码 2；模型训练没有启动。这是执行命令配置错误，不是模型实现或测试失败。[原始测试日志](reports/sft-full-epoch-20261126/remote-v1/logs/targeted-tests.log) · [错误命令](reports/sft-full-epoch-20261126/remote-v1/logs/cache-check.command.json) · [原始失败日志](reports/sft-full-epoch-20261126/remote-v1/logs/cache-check.log)

v2 将缓存命令改为已有的 `--mode check`，并加强来源状态核验；生产代码与测试字节保持不变，先核对冻结身份再复用上述通过的测试证据，没有将复用描述为再次运行。完整缓存哈希、源 step10000 的模型/Adam 全部形状、dtype、有限值、225 份 Adam 步数、8-rank RNG、源 SHA 与延伸合同均通过；CPU driver 和 host wrapper 两个退出码均为 0。源元数据中的精确全量 SFT loss 为 **3.907358292467114**。[v2 缓存命令](reports/sft-full-epoch-20261126/remote-v2/logs-v2/cache-check.command.json) · [缓存结果](reports/sft-full-epoch-20261126/remote-v2/logs-v2/cache-check.log) · [测试复用核验](reports/sft-full-epoch-20261126/remote-v2/logs-v2/prior-targeted-tests.log) · [源完整状态核验](reports/sft-full-epoch-20261126/remote-v2/verification-v2/source-step10000.json) · [CPU 阶段退出码](reports/sft-full-epoch-20261126/remote-v2/logs-v2/cpu.exit) · [host 退出码](reports/sft-full-epoch-20261126/remote-v2/logs-v2/host-cpu.exit)

该次 v2 执行清单包含 54 个冻结文件，SHA-256 **`1eabaddc7063ec1a453745af105eb664b47c7d19b5f24adc49ef0dc5b6e2face`**；生产 `sft.py` 仍是上文的 `63f3126c…6851`。本地归档逐文件核对摘要，保存实际 argv、日志、退出码、旧失败及对应源码，不复制权重或运行缓存。[v2 冻结清单](reports/sft-full-epoch-20261126/frozen/source-manifest-v2.json) · [准备阶段核验摘要](reports/sft-full-epoch-20261126/remote-cpu-verification.json)

## 首次 GPU 验收失败与 v3 测试比较器

v2 的 tiny 8 卡 CUDA/BF16 恢复探针在比较未中断与恢复后完整状态时，因 Adam moments 不满足逐位相等退出。worker、工程 driver 和 host wrapper 的实际退出码均为 **1**，工程流程随即停止，真实 **804.65M** 模型探针尚未执行，正式训练没有启动。[实际 argv](reports/sft-full-epoch-20261126/remote-v2/logs-v2/extend-8gpu.command.json) · [失败日志](reports/sft-full-epoch-20261126/remote-v2/logs-v2/extend-8gpu.log) · [工程退出码](reports/sft-full-epoch-20261126/remote-v2/logs-v2/engineering.exit) · [host 退出码](reports/sft-full-epoch-20261126/remote-v2/logs-v2/host-engineering.exit) · [失败后资源回读](reports/sft-full-epoch-20261126/remote-v2/failure-readback.json)

随后在 CPU 对已生成的 step5、step6、step7 和最终 checkpoint 逐 tensor 诊断：四组比较的模型、RNG、Adam steps/groups 及其他训练状态均严格一致；每组 **36 个 moments tensor 中 9 个**有微小差异，全部低于仓库既有多 rank NCCL 界限 `world_size × FP32 epsilon × tensor_max_abs`，四组最大的“实际差值 / 既有界限”为 **0.1119936327**。仅允许预期不同的 `out`/`resume` 调用路径。诊断未记录归约前梯度或 bucket 顺序，因此这些结果只说明差异落在既有数值容差内，**没有独立证明具体数值原因**；也没有重新推理或训练来生成诊断结果。[诊断命令](reports/sft-full-epoch-20261126/local-verification/moment-diagnosis/command.json) · [诊断脚本](reports/sft-full-epoch-20261126/local-verification/moment-diagnosis/diagnose.py) · [逐 tensor 结果](reports/sft-full-epoch-20261126/local-verification/moment-diagnosis/per-tensor.json) · [日志](reports/sft-full-epoch-20261126/local-verification/moment-diagnosis/run.log) · [退出码](reports/sft-full-epoch-20261126/local-verification/moment-diagnosis/status.json)

经审核，v3 仅将测试 worker 切换为复用未修改的 `pretrain_resume_worker.compare_optimizer_state`：只对多 rank NCCL 的 FP32 `exp_avg`/`exp_avg_sq` 使用上述无绝对下限的界限，CPU、单 rank、模型、RNG、Adam steps/groups 和来源交接仍要求严格一致；同时保存采样轨迹，并比较恢复后的第一个非零 LR 更新 step5、最终更新 step7 和最终 checkpoint。生产 `sft.py` 始终保持 `63f3126c…6851`，测试 worker 的新 SHA-256 为 **`5bc3e9429a174736f06bc8e1a5411a8ec076181e9b7619e7dfaff3188d2122d2`**。这次验收判据修订与 v2 原失败均保留，随后使用相同 `code-v3` 在 v4 执行 GPU 重测。[worker 差异](reports/sft-full-epoch-20261126/local-verification/worker-v3.diff) · [v3 worker 源码](reports/sft-full-epoch-20261126/local-implementation/source-used-v3/tests/sft_extend_worker.py) · [复用的比较器](reports/sft-full-epoch-20261126/local-implementation/source-used-v3/tests/pretrain_resume_worker.py)

## v3 执行目录修复与 v4 工程验收

v3 远端 CPU 选集因 pytest `--basetemp` 的父目录尚未创建，出现 **12 passed、37 setup errors**，CPU/host 均退出 1，GPU 阶段没有开始。v4 仅预建 `verification-v4`、`engineering-v4` 等执行目录并使用独立输出路径，算法和 `code-v3` 测试 worker 完全不变；相同 **49 项**相关 CPU 测试实际复跑为 **49 passed、0 skipped**，CPU/host 均退出 0。这 49 项是新增延伸及既有 moments 比较器的远端复测，不冒充本地全部 176 项；早先通过的其余 CPU 证据按冻结身份核验复用。[v3 原始失败](reports/sft-full-epoch-20261126/remote-v3/logs-v3/extension-tests-v3.log) · [v3 退出码](reports/sft-full-epoch-20261126/remote-v3/logs-v3/cpu.exit) · [v4 实际命令](reports/sft-full-epoch-20261126/remote-v4/logs-v4/extension-tests-v3.command.json) · [v4 CPU 日志](reports/sft-full-epoch-20261126/remote-v4/logs-v4/extension-tests-v3.log)

v4 tiny 八卡 CUDA/BF16 探针的 **8 个 rank 均通过**：来源模型/Adam/RNG 交接严格一致，未中断与恢复后模型/RNG 严格一致，Adam moments 在上文既有 NCCL 界限内；它们仍有逐位差异，不记作 moments 完全相等。保存了每个 rank 的采样轨迹及 step5/step7/final 逐 moment 比较结果；末尾单样本、空 rank、恒定 LR、周期验证及滚动保存均通过。[八卡日志](reports/sft-full-epoch-20261126/remote-v4/logs-v4/extend-8gpu.log) · [rank0 结果](reports/sft-full-epoch-20261126/remote-v4/engineering-v4/tiny-8gpu/result.rank0.json) · [rank0 采样轨迹](reports/sft-full-epoch-20261126/remote-v4/engineering-v4/tiny-8gpu/trajectory.rank0.json) · [恢复首步 moments](reports/sft-full-epoch-20261126/remote-v4/engineering-v4/tiny-8gpu/optimizer-step5.rank0.json)

真实 **804,652,544 参数**模型随后在原数据上分两段执行 `10000 → 10002 → 10004`，每段 **8 个 rank 均 PASS**，来源交接保留 Adam 和 RNG，实际 LR 恒定 `1e-6`。两个完整恢复文件均通过 CPU 全 tensor 形状、dtype、有限值、225 份 Adam 状态与步数、8-rank RNG、来源 SHA、游标和延伸合同检查；工程 driver 与 host wrapper 两个实际退出码均为 **0**。这些是可恢复性工程检查，没有在这四步重做全量验证，也不据此判断模型效果。正式续训仍从原 step10000 开始，不使用工程探针权重。[第一段日志](reports/sft-full-epoch-20261126/remote-v4/logs-v4/real-save10002.log) · [第二段日志](reports/sft-full-epoch-20261126/remote-v4/logs-v4/real-resume10004.log) · [恢复交接 rank0](reports/sft-full-epoch-20261126/remote-v4/verification-v4/probe-resumed.rank0.json) · [工程退出码](reports/sft-full-epoch-20261126/remote-v4/logs-v4/engineering.exit) · [host 退出码](reports/sft-full-epoch-20261126/remote-v4/logs-v4/host-engineering.exit)

| 工程保存 | sample cursor | checkpoint SHA-256 | 完整状态核验 |
| --- | ---: | --- | --- |
| step10002 | 1,280,256 | `dc4e1521d35781642b91b7766b9f0261f3522878b1b76ab3fdea139f99414b63` | [通过](reports/sft-full-epoch-20261126/remote-v4/verification-v4/checkpoint-step10002.json) |
| step10004 | 1,280,512 | `d8fd7361d6a5c97640a7182d616290f53ebf209b422e05815407b6dae3d496fa` | [通过](reports/sft-full-epoch-20261126/remote-v4/verification-v4/checkpoint-step10004.json) |

v4 清单冻结 **109 个文件**，SHA-256 **`c6d1f07ce3fa00da48d79ec790a1b00c3f372abbd2b3815429fd5e35d0006bd2`**；生产和 v3 worker 摘要保持不变。归档包含实际 argv、全阶段退出码、原始失败、来源检查、各 rank 轨迹及比较结果；没有复制 tiny 或真实模型权重。[v4 冻结清单](reports/sft-full-epoch-20261126/frozen/source-manifest-v4.json) · [工程证据核对摘要](reports/sft-full-epoch-20261126/remote-v4-engineering-verification.json)

## 正式派发与运行检查

审核通过后，于 **2026-11-26 16:53:15.571（UTC+8）** 单次 `nohup + setsid` 派发，容器 driver 于 **16:53:16.124** 启动；没有自动重试。正式 cwd 为冻结 `code-v3`，从受保护的原 step10000 经 `--extend_to_epoch` 接续，实际参数为保存 5000/保留 3/验证 50000，目标 963330，未采用工程探针状态。[派发记录](reports/sft-full-epoch-20261126/remote-v4/logs-v4/formal-dispatch.json) · [容器启动](reports/sft-full-epoch-20261126/remote-v4/logs-v4/train.started.json) · [实际训练 argv](reports/sft-full-epoch-20261126/remote-v4/logs-v4/train-process.command.json)

启动前只清理本次生成且 SHA 已核验的两个真实模型工程文件，合计 **19,312,446,614 bytes**，原 SFT 源权重保留。随后即时确认八卡空闲、没有排队 launcher、正式输出目录为空、**109 个冻结文件摘要全部吻合**；磁盘空闲 **68,815,634,432 bytes**，高于包含保留断点、最终权重、临时写入及余量的门槛 **66,527,269,058 bytes**。[工程文件清理](reports/sft-full-epoch-20261126/remote-v4/verification-v4/probe-cleanup.json) · [启动前资源门禁](reports/sft-full-epoch-20261126/remote-v4/logs-v4/host-train-preflight.json) · [启动前源码核验](reports/sft-full-epoch-20261126/remote-v4/logs-v4/train-snapshot-before.json)

剩余 953,330 次更新暂按 **约 5–6 天**估计，须以正式运行稳定吞吐和周期全量验证耗时校正；两次有效正式快照显示 **16:55:45 step10170 → 16:57:14 step10369**，期间实际增加 199 次更新；最后快照较原阶段新增 369 次。两次均确认 8 个 rank 齐全、实际 LR `1e-6`、无错误和退出文件；日志确认从原 step10000/cursor1280000 接续、总目标 963330、`sft_steps=None`，未截短到工程步数。首次新断点尚未到达，仍将在累计 step15000 保存；尚无本阶段新全量验证结果，不将单步 loss 当作效果结论。[首个有效正式快照](reports/sft-full-epoch-20261126/remote-v4/verification-v4/status-20261126T085545Z.json) · [最终记录快照](reports/sft-full-epoch-20261126/remote-v4/verification-v4/status-20261126T085714Z.json) · [正式日志快照](reports/sft-full-epoch-20261126/remote-v4/logs-v4/train-process.log) · [启动核验摘要](reports/sft-full-epoch-20261126/formal-launch-verification.json)。本次尚不能据训练量增加承诺复读或验证损失改善。

返回[正式训练总表](../training-runs.md)。
