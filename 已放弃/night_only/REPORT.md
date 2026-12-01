# 历史结果归档

2026-12-01 精简：保留结果和必要身份；旧逐步日志、预测和运行记录已删除。原文中的路径仅作历史来源。

## results/svox_night_checkpoint_history.md

# SVOX 真实夜间开发集历史成绩

协议：641 夜间查询，22,232 图库，25 m 正样本；剔除距 val/test 图像 50 m 内查询。所有 Recall 单位为 %。

## 历史 SALAD weather_round_v1

来源：/home/admin123/github/WORKSPACE/outputs/qwen_curriculum/state/finetuning/weather_round_v1/report.json

报告状态为 partial；下列仅列已有评测，不推断缺失实验。原实验声明以最终轮配对比较，不自动选择最高分。

| 方法 | Seed | Epoch | R@1 | R@5 | R@10 |
|---|---:|---:|---:|---:|---:|
| initial | — | 0 | 88.2995 | 95.1638 | 96.0998 |
| A | 43 | 1 | 87.8315 | 94.2278 | 95.9438 |
| A | 43 | 2 | 89.7036 | 94.8518 | 96.0998 |
| A | 43 | 3 | 89.5476 | 94.6958 | 95.7878 |
| A_retention | 43 | 1 | 87.9875 | 95.0078 | 96.4119 |
| A_retention | 43 | 2 | 88.6115 | 95.3198 | 96.4119 |
| A_retention | 43 | 3 | 88.6115 | 95.6318 | 96.2559 |
| B0 | 43 | 1 | 78.9392 | 89.5476 | 93.1357 |
| B0 | 43 | 2 | 79.4072 | 88.6115 | 91.8877 |
| B0 | 43 | 3 | 79.4072 | 89.0796 | 92.5117 |
| M | 43 | 1 | 88.9236 | 95.0078 | 95.7878 |
| M | 43 | 2 | 89.2356 | 95.6318 | 96.0998 |
| M | 43 | 3 | 88.6115 | 95.3198 | 95.9438 |
| A | 44 | 1 | 88.6115 | 94.8518 | 96.4119 |
| A | 44 | 2 | 88.6115 | 94.8518 | 96.2559 |
| A | 44 | 3 | 88.2995 | 95.0078 | 95.9438 |
| A_retention | 44 | 1 | 88.2995 | 95.0078 | 96.2559 |
| A_retention | 44 | 2 | 88.6115 | 95.4758 | 96.4119 |
| A_retention | 44 | 3 | 88.9236 | 95.4758 | 96.2559 |
| B0 | 44 | 1 | 79.2512 | 89.7036 | 92.8237 |
| B0 | 44 | 2 | 79.8752 | 89.8596 | 93.2917 |
| B0 | 44 | 3 | 79.0952 | 89.5476 | 93.4477 |
| M | 44 | 1 | 89.0796 | 95.1638 | 96.2559 |
| M | 44 | 2 | 88.2995 | 94.6958 | 95.9438 |
| M | 44 | 3 | 87.9875 | 94.8518 | 95.6318 |
| A | 45 | 1 | 88.9236 | 95.3198 | 96.0998 |
| A | 45 | 2 | 87.8315 | 95.0078 | 96.0998 |
| A | 45 | 3 | 87.8315 | 95.1638 | 96.2559 |

## 当前 AsymVPR

图库固定为 DINOv2-B + BoQ 教师特征；学生仅编码查询。与上述 SALAD 编码设置不同。

| 模型/轮次 | R@1 | R@5 | R@10 |
|---|---:|---:|---:|
| epoch_00 | 80.4992 | 89.7036 | 92.1997 |
| epoch_01 | 87.8315 | 94.3838 | 95.3198 |
| epoch_02 | 88.4555 | 94.3838 | 95.1638 |
| epoch_03 | 88.7676 | 94.3838 | 95.4758 |
| epoch_04 | 88.7676 | 94.2278 | 95.6318 |
| epoch_05 | 89.2356 | 94.5398 | 95.6318 |
| epoch_06 | 89.0796 | 94.2278 | 95.4758 |
| epoch_07 | 89.5476 | 94.6958 | 95.6318 |
| epoch_08 | 88.7676 | 94.5398 | 95.4758 |
| epoch_09 | 89.0796 | 94.8518 | 95.7878 |
| epoch_10 | 89.0796 | 94.5398 | 95.4758 |
| DINOv2-B + BoQ teacher | 96.0998 | 98.1279 | 98.4399 |

来源目录：/home/admin123/github/AsymVPR/runs/boq_b2_night_v1/train/evaluation/svox_night_dev

历史 checkpoint 命名：runs/{seed}/{method}/checkpoint_epoch_{epoch:03d}.pt（相对于 weather_round_v1）。表内评测记录的存在不保证 checkpoint 文件目前仍保留。



## results/NIGHT_BASELINE_COMPARISON.md

# 仅 GSV-Cities 训练模型的夜间基线对照

已核对原始 checkpoint 的实际 SHA256 与既有评测、两次微调的初始化 lineage 一致。下表复用已完成并封存的真实评测，没有重复启动训练或 GPU 推理。

原始权重：`/home/admin123/github/AsymVPR/checkpoints/boq_b2_best.pt`（原始 epoch 9）。SHA256：`d051f6cec174614a7fed1391624420308f31cac6aa59782530f582a01eacb54a`。

混合微调选中 epoch 7；night-only 选中 epoch 6。night-only 已完成 10 epochs / 9,080 steps，Trainroom 任务 `eca6f5624673` 正常退出（exit code 0），最终评测封印已核对。

| 夜间评测，R@1 (%) | 仅 GSV-Cities | 混合微调 | 提升 (pp) | night-only | 提升 (pp) |
|---|---:|---:|---:|---:|---:|
| SVOX night dev（641 queries） | 80.4992 | 89.5476 | +9.0484 | 89.5476 | +9.0484 |
| Tokyo24/7 night（105 queries） | 83.8095 | 87.6190 | +3.8095 | 86.6667 | +2.8571 |

| 评测 | 模型 | R@1 (%) | R@5 (%) | R@10 (%) |
|---|---|---:|---:|---:|
| SVOX night dev（641 queries） | 仅 GSV-Cities | 80.4992 | 89.7036 | 92.1997 |
| SVOX night dev（641 queries） | 混合微调 | 89.5476 | 94.6958 | 95.6318 |
| SVOX night dev（641 queries） | night-only | 89.5476 | 94.2278 | 95.6318 |
| Tokyo24/7 night（105 queries） | 仅 GSV-Cities | 83.8095 | 92.3810 | 93.3333 |
| Tokyo24/7 night（105 queries） | 混合微调 | 87.6190 | 94.2857 | 94.2857 |
| Tokyo24/7 night（105 queries） | night-only | 86.6667 | 93.3333 | 94.2857 |

SVOX night R@1 正确检索数：原始 516/641，混合 574/641，night-only 574/641。Tokyo night R@1：原始 88/105，混合 92/105，night-only 91/105。

两种适配都高于仅白天训练的基线；night-only 未超过混合微调：SVOX R@1 持平，Tokyo 夜间少命中 1 张（−0.9524 pp）。这是单次种子结果，不据此声称统计显著性。

SVOX night 是同城、同相机的开发集，参与选择最佳 epoch；Tokyo105 是固定夜间最终诊断，未参与选模。完整 Tokyo315 含不同时段，不作为纯夜间成绩。所有对比保持同一冻结教师图库、查询及真值协议，FP32、关闭 TF32、精确检索。

来源：

- 原始五集评测：[summary.json](/home/admin123/github/AsymVPR/results/evaluation/summary.json)。
- 混合微调：[NIGHT_REPORT.md](/home/admin123/github/AsymVPR/runs/boq_b2_night_v1/NIGHT_REPORT.md)。
- night-only：[NIGHT_REPORT.md](/home/admin123/github/AsymVPR/runs/boq_b2_night_only_v1/NIGHT_REPORT.md)。
- 两次最终比较的封印、实际 best checkpoint SHA、原始初始化 SHA 与 Trainroom 完成状态均已核对。



## docs/NIGHT_CAMERA_EXPERIMENT.md

# 夜间相机退化训练实验

实验 `boq_b2_night_camera_v1` 在 night-only 训练基础上加入 WORKSPACE 的七类相机退化。
配置：[boq_b2_night_camera_v1.json](/home/admin123/github/AsymVPR/configs/boq_b2_night_camera_v1.json)。

处理顺序严格为：**原尺寸 RGB 夜图 → 相机退化 → ToTensor → Resize（322×322，bicubic，antialias）→ ImageNet Normalize**。
没有在退化前偷偷缩小图像。模糊长度、泛光半径等参数以原图像素为单位。

实现及参数逐字复制自 WORKSPACE，分别保存到本项目的 `reproduction/camera_augmentation.py`
和 `configs/night_camera_exploratory_v1.json`，避免外部项目后续修改影响本次实验。
实现 SHA256：`59f8360ebe21e3c6831424e8b858b893095b6557e3439281478156a41d0e05d6`；
profile SHA256：`4e9c9b098d46fedd488d17dc9d6ce8e047dfc1504d79318c72c03d41c023f0d5`。

每张图每个 epoch 以 80% 概率进入退化流程，其余保留原图；进入流程后各操作独立抽样：

| 操作 | 流程内概率 | 参数范围 |
|---|---:|---|
| 增益 / Gamma | 100% | gain 1.0–1.4，gamma 0.8–1.0 |
| 高光泛光 Bloom | 50% | threshold 0.8–0.95，strength 0–0.2，radius 1–3 px |
| 运动模糊 | 50% | length 1–5 px，angle −30°–30° |
| 散粒噪声 + 读出噪声 | 80% | shot_peak 200–1000，read_std 0–0.006 |
| JPEG 压缩 | 50% | quality 75–100 |
| 降饱和度 | 100% | factor 0.6–1.0 |
| 暗角 | 50% | strength 0–0.2 |

实际操作顺序沿用 WORKSPACE：gain/gamma → saturation → bloom → motion_blur → vignette → noise → JPEG。
这些参数是 exploratory 模拟，未通过真实相机标定，也未用测试图拟合。亮度增益不能恢复已经截黑的结构。

学生只接收训练夜图；教师目标仍是对应未额外退化夜图的冻结 `T(night)` 特征。
这是让学生在扰动下保持地点描述的训练。教师缓存、图库和真实验证/最终测试查询均不附加这些人工退化。
验证和测试仍保留各自原始图像中的天然噪声、照明和模糊。

与无退化 night-only 对照保持同一原始 epoch 9 初始化、冻结 30,579 张图和地点划分
（29,050 train / 1,529 synthetic holdout）、seed=2026、night batch=32、10 epochs / 9,080 updates、
290,500 次夜图暴露、FP32、学习率和调度、Eq.8 全局银行及纯夜间教师目标。
无白天回放，无 MSLS 选模门槛，最大 SVOX night dev R@1 选择最佳 epoch。
生成图原始 `pending_verification` 状态继续保留。

数据顺序和每张图的退化分开抽样：退化只使用由训练 seed、epoch、不可变夜图 SHA 和源图索引
派生的局部 NumPy 随机数，不消耗模型 Dropout、Python 或 NumPy 全局 RNG。
不同 worker 数与中断后续训保持同一图片的退化结果。

256 张图的 CPU 加载实测（含 worker 启动、原图退化、预处理、IPC 和校验）为：
4 workers 58.22 images/s；8 workers 79.78 images/s。两者张量 SHA 完全一致，均有 205/256 张进入退化。
采用训练 worker=8、prefetch=1；原始验证保持 worker=4。
数据加载速度不等同于完整训练速度；实际训练吞吐和退化比例由 Trainroom 实测。

执行入口：

```bash
python3 /home/admin123/.codex/skills/local-training-terminal/scripts/trainroom.py launch \
  --cwd /home/admin123/github/AsymVPR --name 'AsymVPR night-camera v1' --total-steps 9080 \
  -- /bin/bash reproduction/night_camera_launch.sh \
  --config configs/boq_b2_night_camera_v1.json --stage train
```

已有同一输出的任务时应查看该任务；同目录由文件锁和配置/来源哈希保护。
完整恢复保存模型、优化器、调度器、步数和 RNG。运行代码和 profile 也复制进独立 `source_snapshot`。
systemd scope 设 MemoryHigh=8 GiB、MemoryMax=10 GiB、MemorySwapMax=0。

关键曲线包括 night loss、SVOX night dev R@1/5/10、合成 holdout Recall、MSLS 诊断、两组学习率、
梯度范数、实际 images/s、显存，以及每个记录窗口真实的 `train/camera_applied_fraction`。
验证指标按实际 optimizer step 写入，不把初始化指标重复当作当前值。

完整训练后自动执行同协议五集和固定 Tokyo105 夜间最终诊断：

- `runs/boq_b2_night_camera_v1/NIGHT_REPORT.md`：原始模型和 mixed best 对照。
- `runs/boq_b2_night_camera_v1/CAMERA_REPORT.md`：无退化 night-only best 与本次最佳权重的直接对照。
- `final_evaluation/camera_comparison.json` 与 `camera_finalization.json`：含参考权重、协议、预测和结果哈希的封存记录。

无退化 night-only 的完整对照选中 epoch 6，SVOX night dev R@1=89.5476%，Tokyo105 R@1=86.6667%。
该参考的实际 best、完成标记、已封存结果及预测都经过检查，并由本次配置中的 SHA 固定。
SVOX 属于选模开发集；Tokyo105 是重复使用的固定最终诊断。新实验的收益以完整测试为准，不预先宣称改善。



## docs/NIGHT_ONLY_EXPERIMENT.md

# BoQ → EfficientViT-B2 night-only 对照实验

本文记录新实验 `boq_b2_night_only_v1` 的协议和执行入口。新实验的训练结果与实际运行状态以 Trainroom 及其输出文件为准；本文不预先填写新成绩。入口为 `python -m reproduction.night_only_train`，配置为 `configs/boq_b2_night_only_v1.json`，输出根目录为 `runs/boq_b2_night_only_v1/`。

初始化继续使用原始白天复现的 `checkpoints/boq_b2_best.pt`，即 epoch 9、step 74,466，与此前混合训练的初始化一致。原始文件 SHA256 为 `d051f6cec174614a7fed1391624420308f31cac6aa59782530f582a01eacb54a`。此前混合实验选出的 epoch 7 权重用于结果对照，不作为本轮初始化。

本轮复用已经封存的 30,579 张生成夜图、精确 GSV 源图映射、标签和 95%/5% 地点划分：29,050 张训练夜图、1,529 张合成开发夜图。原快照位于 `runs/boq_b2_night_v1/inputs/`，`records.jsonl` SHA256 为 `5bad1c9e167aba58c0ab177f494902785cb30f1a999c13743e327cfcf63f31cb`。来自 `night_place_fast_v1` 与 `night_cluster_v1` 的后续新增图片不自动加入本轮。需要扩大数据时另建实验配置和输入/输出目录。

每个地点和源图只属于本轮的一个划分。初始化模型已训练过相应 GSV 白天地点，因此合成开发集是新增夜间外观的留出集。生成图的来源 SHA256、完整解码、尺寸、精确配对和标签已在快照阶段核对；原始 `pending_verification`、`passed=false`、`eligible_for_training=false` 等状态继续保留。用户授权本轮使用这些图，不会把上游状态改写成语义审核通过。

与此前混合训练的具体差异为：

| 项目 | 已完成的 mixed v1 | 新 night-only v1 |
| --- | --- | --- |
| 每个正常学生 batch | 32 night + 32 global day replay | 32 night |
| 学生训练前向与 BatchNorm 统计 | 夜图与白天回放共同参与 | 只包含训练夜图 |
| 夜图正目标 | 按 day/night 教师一致性融合，源白天系数至少 0.5 | 纯冻结 `T_night` 描述子 |
| 白天回放损失 | 与夜图损失等权平均 | 无白天回放分支 |
| 源白天教师特征 | 参与夜图目标与诊断 | 仅用于诊断，不进入正目标或损失 |
| 全局负地点中心 / 对角协方差 | 原冻结白天银行 | 继续保留原冻结白天银行 |
| 最佳 checkpoint 选择 | 最大 SVOX night dev R@1，且 MSLS 相对初始下降 ≤1 pp | 最大 SVOX night dev R@1；MSLS 只监控 |

固定教师始终处于推理模式。白天图库、源白天教师诊断和开发评测不会向学生训练前向加入白天图片，也不会通过这些诊断更新参数。保留原始白天地点银行，使本轮描述子继续与已有 BoQ 图库空间兼容；“night-only”指学生优化所见的图片和夜图正目标。

夜图查询 `q_night` 的正目标直接使用归一化冻结教师夜图描述子 `T_night`。训练损失继续采用 Eq. (8)，地点 ID 来自精确源图的原全局标签；使用除自身地点外的全部负地点中心、固定对角协方差、`tau=0.05`、`gamma=15`、4,096 地点分块。没有 teacher-consistency gate、强制 source-day 混合或额外 replay loss。

| 预算 | mixed v1 | night-only v1 |
| --- | ---: | ---: |
| epochs | 10 | 10 |
| 每 epoch 夜图 | 29,050 | 29,050 |
| 每 epoch optimizer updates | 908 | 908 |
| optimizer updates 总数 | 9,080 | 9,080 |
| 夜图暴露总数 | 290,500 | 290,500 |
| 学生训练图像视图总数 | 581,000 | 290,500 |

两实验每个 epoch 都完整遍历训练夜图一次，正常 night batch 为 32，尾 batch 为 26。对照匹配夜图数量和更新次数；学生处理的总图片数及 BatchNorm 输入分布随移除回放而改变。原混合实验还使用不同目标和选模门槛，因此最终差异不能单独归因于其中某一个因素。

开发评测继续采用同一冻结教师图库、FP32、关闭 TF32 和精确检索，记录以下 Recall@1/5/10，单位为百分数：

- 合成开发：1,529 张夜图查询，30,579 个冻结来源的白天教师描述子作为图库；同地点为正例。它用于诊断新增外观适配。
- MSLS val：740 queries / 18,871 references，官方 25 m positives。它展示白天检索能力变化，本轮不以其跌幅排除 checkpoint。
- SVOX night dev：641 个真实夜间查询 / 22,232 张完整 train gallery，25 m UTM 正例。开发查询已排除距离任何 SVOX val/test 图库或查询图小于 50 m 的位置；范围是 Oxford 同城、同相机目标域开发数据。

本轮按 SVOX night dev R@1 选择最佳权重，初始化基线也保留作比较。Tokyo24/7 的固定 105 张夜间查询用于最终测试，不参与 epoch 选择、学习率调整或提前停止。完整 Tokyo315 和其他固定测试也在选模完成后报告。SVOX 开发成绩包含选模作用，不能当作未见域测试成绩。

此前 mixed v1 已完成 10 epochs / 9,080 updates，选中 **epoch 7 / step 6,356**。其 best SHA256 为 `c47c3ee95f6f6a92a6823cd4c98e2de2e1d8e4191e11ec735c12dbe9278459d2`，来源为 `runs/boq_b2_night_v1/train/best.pt`。新实验应与这个选中权重比较。旧实验的最后一轮 SVOX R@1 为 89.0796%，低于其选中轮次。

| R@1，% | 原始初始化 | mixed v1 best | mixed 相对初始化 Δ pp | night-only v1 |
| --- | ---: | ---: | ---: | --- |
| SVOX night dev | 80.4992 | 89.5476 | +9.0484 | 待评测 |
| MSLS val | 92.1622 | 91.7568 | −0.4054 | 待评测 |
| Tokyo night，105 queries | 83.8095 | 87.6190 | +3.8095 | 待最终评测 |
| Tokyo 全部 315 queries | 91.7460 | 93.3333 | +1.5873 | 待最终评测 |
| Pitts250k test | 94.7947 | 94.8309 | +0.0362 | 待最终评测 |
| Nordland，±3 帧 | 78.5145 | 79.5290 | +1.0145 | 待最终评测 |
| AmsterTime | 47.6036 | 49.3095 | +1.7059 | 待最终评测 |

mixed 最佳权重的 SVOX R@5/R@10 为 **94.6958 / 95.6318**；Tokyo night 为 **94.2857 / 94.2857**。Tokyo night 的 R@1 从 88/105 变为 92/105，包含修好 5、改坏 1；该诊断没有参与旧实验选模。完整旧结果和协议见 [`runs/boq_b2_night_v1/NIGHT_REPORT.md`](../runs/boq_b2_night_v1/NIGHT_REPORT.md) 与 [`final_evaluation/comparison.json`](../runs/boq_b2_night_v1/final_evaluation/comparison.json)。

本机训练通过 Trainroom 接入真实日志。已有对应任务时优先查看或恢复该任务；启动新进程前确认同一输出目录的旧进程已经退出。计划执行入口为：

```bash
cd /home/admin123/github/AsymVPR
python3 /home/admin123/.codex/skills/local-training-terminal/scripts/trainroom.py ensure
python3 /home/admin123/.codex/skills/local-training-terminal/scripts/trainroom.py launch \
  --cwd /home/admin123/github/AsymVPR \
  --name 'AsymVPR BoQ-B2 night-only v1' --total-steps 9080 \
  -- /bin/bash reproduction/night_only_launch.sh \
  --config configs/boq_b2_night_only_v1.json --stage all
```

恢复时使用同一配置和输出目录，将入口阶段设为 `--stage train`，从本轮 `train/last.pt` 继续。准备阶段验证并复用固定快照、夜图教师缓存和评测缓存；这些准备计数不代表 optimizer updates。训练日志记录真实 global step、night loss、教师/学生余弦诊断、梯度范数、分组学习率、吞吐和显存；开发指标分别区分 synthetic、MSLS 和 SVOX night。完整状态、epoch 权重、最佳权重及完成标记保存在新实验目录，原 mixed v1 的训练状态与报告保留。

`night_only_launch.sh` 使用已有 `boq` Python 环境，systemd scope 设置 MemoryHigh=8 GiB、MemoryMax=10 GiB、MemorySwapMax=0；磁盘 mmap 复用大特征数组。GPU 分配预算按启动时的实际空闲显存设置并保留余量。Trainroom 可查看日志与关键指标，语义审核尚未完成的生成图、同域开发集选择和单次种子实验范围会随最终结果一并说明。

本次已通过全部 130 项 CPU 测试，以及 Trainroom 前 40 个真实更新的有限损失、梯度和完整状态检查。
正式任务 `eca6f5624673` 从 step 40 恢复，日志为 `runs/boq_b2_night_only_v1/train/logs/metrics.jsonl`。
截至本次记录，首轮 908 次更新完成并已进入第 2 轮，SVOX night dev R@1 为 **88.7676%**，
MSLS 诊断 R@1 为 **91.4865%**。同一轮的旧 mixed R@1 为 87.8315%，相差 +0.9360 pp；
完整旧 mixed 的最佳开发成绩为 89.5476%，当前新实验尚未超过该完整训练结果。
这些是中途开发指标，最终表格仍待完整训练和固定评测完成。实际进度以 Trainroom 和
[`night_only_v1.json`](../results/night_only_v1.json) 中注明时点的记录为准。

