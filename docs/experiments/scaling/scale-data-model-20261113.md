# v3-stable 同时扩数据与模型组任务单（2026-11-13）

**状态：双扩组训练已完成（2026-11-16 17:36:43 +08:00，exit 0），四组共享留出与固定生成评测已完成（离线 exit 0）。** 在前 2,000,000 原始行上从头训练 2 epoch，采用与模型组相同的结构及记录参数量 194,326,272；不继承任何 checkpoint。相对旧 500k/约100M 基线是双因素变化，不得称为单变量；相对数据组隔离模型因素，相对模型组隔离数据因素（以完全一致的条件为前提）。结果及限制见文末；原启动门槛与上午观察为历史时间截面，不代表当前状态。

## 边界与隔离

- 共同参考：`/home/runke/minidllm-v3-stable-20261113-500k/out/pretrain_v3_stable_500k_2ep.pt`（前 500k/2ep）；原始日志及 `v3_block_decode_grid_20261113.json` 先记录真实位置、版本、哈希，不覆盖。参考旧留出从第 500,001 原始行起，**落在本组训练范围**，旧 heldout loss 不能与本组对比。
- 数据源 `/home/runke/MiniDLLM/data/pretrain_t2t.jsonl`：8,468,827 原始行，预期 SHA-256 `31efc9a6fa7430769c0e78cde1c8ec0273ac7bbad20614c0ee58bccef327cc9d`。与数据组使用**相同原始前 2m 行、相同原文去重及短样本过滤、相同 tokenizer** `/home/runke/MiniDLLM/mindlm_tokenizer`；先只读复算数据/ tokenizer 文件哈希、行数、`split_stats`，不一致不训练。`config.py` 默认 `/mnt/data2/...` 路径不是本实验的 tokenizer 路径。
- 独占 **GPU3、GPU4 两卡**，不占 GPU0–2，不碰其它组进程、文件或显存。先协调确认两卡归本组且可用；有占用则等待，不 kill。独立目录建议 `/home/runke/minidllm-scale-data-model-20261113/`：`code/` 独立固定代码快照，`out/pretrain_v3_scale_data_model_2m_2ep.pt`（含 `.epoch1/.epoch2`）、`logs/`、`eval/`；先确认全部目标不存在，绝不覆盖旧 checkpoint 或其它组目录。

## 执行门槛

1. 从确认的 `pretrain_v3.py`（已支持动态 `--max_rows` 与非有限 fail-fast）、`block_sample_v3.py`、`data.py`、`config.py`、`pretrain_v2.py`、`model/minidllm_v2.py` 与依赖构建隔离快照；记录各文件 SHA-256、环境、seed、启动命令及修改差异，不从可被并发覆盖的工作树运行。只在隔离快照里设定 tokenizer 路径；旧 checkpoint 仅用于只读参考，不加载初始化。本组与模型组**在模型结构/权重绑定、词表/掩码 ID、维度、层数、头数、head_dim、FFN 宽度、RoPE、序列长度、dropout、norm eps 完全一致**，取其已冻结 config/模型代码哈希并复算 `sum(p.numel() for p in model.parameters())`；未冻结则不得启动。
2. 原 `pretrain_v3.py` **仅单进程/单 GPU**；独立快照的 DDP 脚本仍须核验真实数据并行（训练行分片、不重采、梯度同步、rank0 独占保存），不能把分配两张 Docker GPU 当 DDP。全局 optimizer batch=64，2 epoch 的每组更新数按各自有效原文 N × 每 epoch 两窗口计算；本组与数据组使用相同 2m 训练行、相同采样与 batch=64 时应对齐更新数与数据选择口径，否则不能归因为只增模型。模型组数据仅 500k，**不要求**与本组相同总更新数；两组要对齐每 epoch 两窗口/样本、batch 定义和学习率调度规则。多卡末批、sampler 的 pad/丢弃、梯度归一化、每 epoch 样本覆盖与随机性须以正式训练日志/产物核实；单机双卡显存/速度可行性待正式训练观测，未通过则停而不是换用未经授权的 GPU。
3. 保持目标块16、短（前缀≤16）/长窗口、全掩/部分掩轮换、每卡 micro16（若不适用先报告偏差并协调）、全局 batch64、lr1e-4、warmup200 更新、clip1.0、原 AdamW 分组和 2 epoch；不设 `--max_steps`。不做独立 GPU 小样本容量/finite 预检；以正式训练首步 finite loss/grad_norm 和运行中显存、吞吐日志核验，不修改优化参数。需更改则同步给模型组并明确列为新实验，绝不私改仍宣称单变量。正式训练参数为 `--max_rows 2000000 --holdout_rows 256 --block_size 16 --epochs 2 --lr 1e-4 --rope_theta 10000`；内置留出从原始第 2,000,001 行起，仅作本组 finite eval；实际启动见下方记录，退出码待核验。

## 同口径评测、交付

采用与 [数据组任务单](scale-data-only-20261113.md)、[模型组任务单](scale-model-only-20261113.md) 相同、**训练启动后生成、现已存在但非预注册**的留出 256 原文：`/home/runke/minidllm-scale-data-20261113/eval/shared_holdout_post2m_256_20261116.jsonl`，SHA-256 `da8c60e544ba6cf43c3be5830a9d7be820d5355ea8aa784c93371f3ef65cdceb`。从原始第 2,000,001 行开始取有效 `text`，按原文 UTF-8 SHA-256 去重，并排除前 2m 训练候选中的同原文，跳过无效/空及 tokenizer 后 <4 token；保存原始行号、可复原原文、hash、筛选代码哈希、数据/tokenizer 哈希与可重放筛选步骤；评测前核验清单版本/哈希并审计 256 条互异、与所有三组训练原文不重合。旧基线也需在这一共同清单上重新评测，不能用旧基线内置 holdout loss 或本组内置 `load_split` holdout 冒充共同留出；内置 eval 仅检验本组训练后 loss finite。统一离线评测的 `BlockDataset`/`collate_blocks`/`block_loss` 版本与抽样 seed/样本清单，分别记录短/长窗口、全/部分掩、epoch parity 0/1 的样本数与 loss、总体混合 loss 及有限性。

生成对照锁定旧四 prompt `人工智能`、`量子计算是`、`中国的首都是`、`春天的景色` 加事实 prompt `水的化学式是`；与 `v3_block_decode_grid_20261113.json` 的旧口径逐项核实，出入先记载并冻结一致 prompt。使用相同 tokenizer、`generate_blockwise(gen_len=32, block_size=16, steps_per_block=16, temperature=1.0, sample=True, editing_threshold=None, repetition_penalty=1.0)`，seed 20261112、20261113、20261114、每 seed×prompt 重置 RNG，存原始 token 和文本、指标定义/重复比/keyword 代理指标及人工事实与复读判断；keyword 不是正确率，AR tokenizer 不同不得称严格同模型对照。固定评测脚本、版本、seed、清单及结果路径。

完成仅在训练 exit 0、epoch1/epoch2/最终 checkpoint 均存在且用其 config 重建后 `load_state_dict(..., strict=True)` 成功、`max_rows=2000000`/`data_sha256`/`split_stats`/step 与实际日志一致、loss/grad_norm/全部参数 finite、共享 eval finite、相同 prompt 逐 seed 生成及长短/全部分指标和人工判断均齐全时成立。交付日志、目录、代码/config/tokenizer 哈希、模型组同结构与参数量比对证据、实际 GPU/并行及资源记录与任何失败状态；缺项标为未验收。

## 启动记录（2026-11-16 上午历史时间截面；后续结果见文末）

- 约 09:23 在 `h100-04` 建立隔离目录 `/home/runke/minidllm-scale-data-model-20261113`；仅 `code/` 文件复制自数据组稳定版快照，数据与 tokenizer 在 Docker 容器内只读挂载 `/home/runke/MiniDLLM`，并未复制。训练前数据、文本和 4 个 tokenizer 文件哈希均已只读复算确认；数据 SHA-256 `31efc9a6fa7430769c0e78cde1c8ec0273ac7bbad20614c0ee58bccef327cc9d`，原始 8,468,827 行。独立训练脚本 `code/pretrain_v3_scale_ddp.py` SHA-256 `5f5f75e4e4dd690b33b65a9e04d5b3df2d8b0226ea86a3d1b28de0bb01cbd14a`；共享代码各文件及 tokenizer 的逐项哈希清单仍须归档，本记录不将启动前 GPU/容量/finite 小预检记为已通过。
- 从零初始化的共同模型配置：`cfg.n_layers=16`、`d_model=768`、`n_heads=8`、`head_dim=96`、FFN 3072，记录参数量 194,326,272。每 GPU microbatch 16、累积 2、两卡全局 batch 64，lr `1e-4`、warmup 200、clip 1、2 epoch、前 2,000,000 原始行、内置 holdout 256；实际有效训练行数和更新数须以日志/checkpoint 为准。若有效训练行恰好 2,000,000 且每行每 epoch 两窗口，预期 125,000 次 optimizer 更新，不是已观测步数。checkpoint 元数据预期包括 `max_rows`、`ddp_world_size`、`seed`、global batch，待产物核验。
- Docker 使用 `--gpus '"device=3,4"' --network none --shm-size 1g --entrypoint torchrun`，入口参数 `--nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29622`；目标 `out/pretrain_v3_scale_data_model_2m_2ep.pt`，记录位置 `logs/train.log`、`logs/train.exit`、`logs/run.sh`、`logs/launch.txt`。约 09:23:24 启动 launcher PID 1565435；检查最终退出状态须关联该 PID、启动时间及对应日志，不能仅凭可能残留的 `train.exit`。
- 约 09:23:40 两个 worker 存活、正在 CPU 读取/tokenize；截至 09:27:11 CST 仍在 CPU 读取，彼时日志未出现 `[data]` 或 optimizer 更新；彼时 GPU3、GPU4 各约 527 MiB。此为历史启动观察，非当前状态；此轮 launcher PID 1565435（约 09:23:24 启动）。
- 主代理只读验证（2026-11-16 09:31:40 CST）：本组正式训练日志已记录 optimizer 更新 `step 130/125000`，`loss 29.7697`、`lr 6.50e-05`、`grad_norm 48.2437`，该步数值 finite；GPU3 为 19825 MiB/95%，GPU4 为 20147 MiB/95%。训练仍在进行，checkpoint、最终退出状态及 exit 0 均未确认。
- 共同离线评测已有评测工具 SHA-256 `2c983dfd186c31dfe97ab9eb9a2fb6a3688847d4cdaab8d82ac064fc0ce87888` 和基线 8-prompt grid probe；这些既不代表本组评测完成，也不能把训练后冻结的共享留出称作预注册。

## 训练与四组共享评测结果（2026-11-16—17）

- `h100-04` 双扩组 GPU3–4 训练于 2026-11-16 17:36:43 +08:00 以 exit 0 结束，达到 125000/125000 optimizer step；epoch1、epoch2、final checkpoint 均已保存。scratch 16 层、194,326,272 参数，121 个张量 finite 且 strict load 成功；`max_rows=2000000`、DDP 2 卡、global batch 64。final SHA-256 `35b22e0e181b3ac53775a0c4715bcd17ceea65ead4548da595070f61845318b8`。内置留出 5.1229/5.0155 仅为本组 finite 诊断，不用于四组横向比较。
- 共同清单为原始第 2,000,001 行之后的 256 条，SHA-256 `da8c60e544ba6cf43c3be5830a9d7be820d5355ea8aa784c93371f3ef65cdceb`；训练后构建，**非预注册**。每组按 2 epoch parity × 2 masked window 共 1024 个 loss 样本（seed 20261116），四组离线评测均 exit 0、finite count 均为 1024。结果 `/home/runke/minidllm-scale-data-model-20261113/eval/scale_combined_shared_holdout_20261117.json`，SHA-256 `647d9cb18e36277973d28cc695af3e3473a6a738b216e4ad0f79dcb638ef8fe8`：

  | 组别 | 训练原始行 / 约参数量 | 共同 loss | 固定生成主档 rep3 均值 | 主档非零重复 | 事实 keyword 代理 |
  | --- | --- | ---: | ---: | ---: | ---: |
  | 基线 | 500k / 100M | 5.893743991851807 | 0.16805 | 19/24 | 1/15 |
  | 数据组 | 2m / 100M | 5.1056874841451645 | 0.2055625 | 21/24 | 3/15 |
  | 模型组 | 500k / 194M | 5.791177846491337 | 0.0833333 | 19/24 | 3/15 |
  | 双扩组 | 2m / 194M | 4.999119399115443 | 0.1638875 | 20/24 | 2/15 |

- 旧三组在共同清单重评相较旧版，各组最大数值误差 <3e-8，metadata、哈希和计数一致；不要求逐位相同。双扩组共同 loss 比数据组低约 0.106568、比基线低约 0.894625；两因素 loss 交互约 -0.004，仅为观察值，不作统计显著性判断。
- 固定生成每组 8 prompts × 3 seeds × 8 decoding 档，共 192 条 JSON 记录；表中主档为 `b16_s16`（`gen_len=32`、`temperature=1`、`sample=True`、无 editing、无 repetition penalty）。双扩组结果 `/home/runke/minidllm-scale-data-model-20261113/logs/scale_combined_decode_grid_20261117.json`，SHA-256 `818d83c78591357dae5a0c7b73a6fa7c83a9800b81bcb2c89acd522a8b226077`，exit 0。keyword 是字面代理指标，**不是事实正确率**。
- 双扩组逐条人工检查：`中国的首都是` 3/3 错提华盛顿特区，`法国的首都是` 3/3 错提华盛顿；东京题 0/3 且答非所问，月球题 0/3（称火星或行星），水的化学式题 0/3（两条虽含 `H2O` 字串却输出 `H2O2O` 等错误，另一条答“21世纪”）。泛题人工智能基本切题但句式重复；量子计算提量子比特但仍重复、有错字。旧三组事实输出也有错误和答非所问，不能声称双扩组接近 MiniMind AR；AR 未按同口径评测，不能给出数值对照。
- **限制**：500k 组每 2 epoch 共 31250 次更新，2m 组共 125000 次；epoch 数相同但训练算力与更新预算不同，不能把所有差异单独归因于模型或数据规模。训练后构建的共同留出及少量固定生成不足以推断全面品质；本段未补证原任务单要求的逐项代码/config/tokenizer 哈希归档、完整冻结与资源证据，不能将这些未列证项视为已核验。
