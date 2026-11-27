# 新学习率预训练底座后续 SFT（2026-11-26）

## 授权与范围

用户于本次明确授权“增加当前新 LR 预训练后续 SFT 训练计划，然后开始执行”，替代此前本轮 PT 完成后不自动接 SFT 的边界。仅执行这一轮 SFT；不启动独立评测、生成、其他训练或 W&B 上传。SFT 训练器既有终点留出验证保留。旧运行事实、冻结代码与历史权重不修改。

## 父子来源

- 节点 / 容器：`h100-04:minidllm-train`。
- 独立子 run：`/workspace/runs/architecture-sft-lr-floor-20261126-25354965`；宿主根 `/home/runke/minidllm-training/runs/` 下同名。
- 父权重：`/workspace/runs/architecture-pretrain-20261125-78be10c6/recovery-20261126-093323-step95000/out/pretrain.pt.epoch1`。
- 父 SHA-256：`f7358dcab37485ab599efd78857126a53c72d11f5e8783ee7dce77822d649b27`；9,656,192,779 字节。
- PT step 119,093、epoch1、format1，两个真实退出码均为 0；固定 256 篇 / 512 mask 窗口 loss `3.883435431867838`。该指标不是 SFT 验证损失。
- 804,652,544 参数，MindLM vocab6401 / MASK6400 / EOS2，24 层、d1280、Q/K Norm、Partial RoPE 0.5、独立 embedding/head。
- tokenizer SHA：`cda80fb36e7229f6896a9bf74c1208d43771fec0d2a0b70ab73967e3f64b3532`；cache fingerprint：`09fc6b5139855242b6a77c20ac5e20945ac215f8822f3fbf2ffaf1439142a3fd`。

父权重已完整 CPU mmap 校验全部模型与 Adam moment 的形状、FP32 dtype、finite、step 和 8-rank RNG；正式 SFT **仅加载模型**，重建优化器，不使用工程探针权重。

## 完整配方与日程

缓存 `/workspace/runs/sft-ctx1024-7k-dUTs7a91/cache1024`；max_seq_len1024、block16、sft_steps10000、epochs1、block_causal、fixed_visible、short_answer_every0、8卡 batch8/global128、lr1e-5、warmup200、weight_decay0.01、grad_clip1、seed42、BF16/CUDA、save1000/keep2、W&B disabled。训练自然采样 1,280,000 个回答块，不是遍历全部 123,306,213 个候选块；仅监督被遮盖的真实回答 / EOS。

使用当前本地新 `minidllm/sft.py` 冻结快照，`lr_at(step, ..., total_steps, min_lr_ratio=0.1)`：第 200 步峰值 `1e-5`、第 10,000 步 `1e-6`。无新增 floor CLI。新 `resume_contract` 包含 `lr_schedule` / `min_lr_ratio`，拒绝旧缺失或不兼容日程断点。不可误用上一轮零 floor 冻结代码。

## 门禁与执行位置

当前状态：**已于 2026-11-26 13:00:58（UTC+8）单次启动，训练中，尚未完成**。

1. 独立 `code/`、`ops/`、`run-plan.json`、`source-manifest.json` 冻结当前源码；每条执行命令、退出码、日志与完整环境分别写入 `logs/`。
2. CPU 相关测试和完整 cache 核验，八卡小模型随机性恢复门禁，真实 804.65M 按完整 10,000 步日程保存 step2、恢复至 step4，独立核验模型/optimizer/严格契约。
3. fresh 资源放行要求八卡均 <1GiB 且 util≤5%、宿主无 compute/并行训练或 pending launcher、可用盘≥50GiB、正式 out 不存在、CUDA 可用；torchrun standalone 使用 localhost:0 安全端口。
4. 独立 session + nohup 的单次 host driver，只启动正式 SFT，不短停、不自动重试。仅实际退出写 exit。启动后至少两条递增真实更新、LR 正确、8-rank/GPU 与无 NaN/OOM 核验。

首次只读资源快照：八卡均 0MiB/0%、无计算 PID / 训练 launcher；磁盘 97,811,226,624B。该快照不代替最终 fresh 放行。两个工程权重约 18GiB，加正式两保留及临时发布峰值约 27GiB，在当前容量内；不删除历史资产。工程完成如需释放，仅可精确删除本次自己创建且完成证据核验的两份探针权重。

实际路径：`logs/train-process.log`、`logs/train-process.command.json`、`logs/train.environment.json`、`logs/train.started`；正式输出前缀 `out/sft.pt`，预期终点 `out/sft.pt.step10000`。`logs/train.exit` / `train-process.exit` 只在退出时存在。未设置额外 heartbeat，由主助手接管监控。

本地交付证据将放在 `reports/sft-lr-floor-20261126/`，包括完整验证命令/日志、父权重 SHA、门禁、执行快照和任务 diff。独立文档同步到本 run `docs-current/`，不覆盖旧 run 的冻结执行文件。

## 实际验收与交接快照

- CPU 相关测试：**127 passed、1 skipped**（可选本地 MiniMind tokenizer 不在容器中；真实 MindLM tokenizer 摘要已另行核验）。完整 SFT cache 文件哈希、index bounds、词表范围检查 exit0。
- 八卡小模型：stochastic exact model/Adam/LR/per-rank RNG、mid-epoch / pre-eval / post-eval 边界、retention 与 IO error broadcast 门禁 exit0。
- 真实 804.65M：完整日程下保存 step2、恢复到 step4；cursor 分别 256/512、8-rank RNG、225 份 Adam 状态与全部模型/moment shape/dtype/finite 检查通过；step4 LR `2e-7`，契约明确 total_steps10000 / floor0.1 / 新 PT SHA。探针计划性保存后中断属于成功门禁，不是正式训练短停。
- 两份本轮探针先计算 SHA 并保存核验证据，再精确 unlink，共释放 **19,312,445,014 B**；历史资产未动。见 `verification/probe-disposable-identity.json` / `probe-cleanup.json`。
- fresh 双门禁：八卡全 0MiB/0%、宿主无 compute / 冲突 launcher、正式 out 不存在、空余 **97,806,430,208 B（约 91.09 GiB）**、8CUDA 真张量通过，standalone localhost:0 端口测试通过。
- host driver PID **41942**，SID/PGID 均 **41942**；单次 nohup+setsid 运行。原启动 SSH 已主动关闭（SSH 客户端退出255，不是训练退出码），关闭后再次只读核验更新继续，未重启训练。
- **13:02:10 → 13:02:49（UTC+8）**：真实 step **37 → 125**；最新 loss **4.358773**、LR **6.25e-6**，首步 LR `5e-8`、第二步 `1e-7`。启动验收器逐条核对已打印 LR，两个快照均 PASS / exit0。
- 八个 host worker PID **42171–42178** 对应 rank/local_rank0–7、world8，与八个 GPU compute PID 完全一致；最新显存 **48,075–59,543 MiB**、util **96–100%**。日志无 NaN / OOM / Traceback / CUDA/NCCL error；正式 `train.exit` 与 `train-process.exit` 均未出现。
- 两快照短窗速度约 **2.25 updates/s**，剩余更新约 **73 分钟**，不含保存与全量末尾验证；整项保守按 **1.5–2 小时**并由监控校正。早期 ETA 不是完成承诺；SFT 验证 loss 和最终权重尚未产生。

证据以本地 [交付目录](reports/sft-lr-floor-20261126/) 中 `delivery-manifest.json`、`logs/*.command.json` / `*.log` / `*.exit`、完整环境、`verification/parent.json` / `checkpoint-step{2,4}.json` / `startup-*.json` 和 `task.diff` 为准。未设置 heartbeat；后续由主助手接管只读监控。
