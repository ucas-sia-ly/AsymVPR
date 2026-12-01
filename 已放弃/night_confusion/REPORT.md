# 历史结果归档

2026-12-01 精简：保留结果和必要身份；旧逐步日志、预测和运行记录已删除。原文中的路径仅作历史来源。

## docs/NIGHT_CONFUSION.md

# 日夜差分引导的图库混淆校正

> 状态：**已放弃**。用户明确决定停止推进；训练及扩展评测已完成，未获得稳定收益。不继续调参，保留实验材料。见[最终结论与结果](NIGHT_CONFUSION_ABANDONED.md)。以下启动说明及进度为历史记录。

2026-11-07 更新：旧主任务因主机内存压力中断，已按48GB显存/32GB内存配置重启。
当前主任务 `7ba287f3bb8b`、串行对照 `b7fe921160fe`；新输出独立保存，旧结果保留。
资源修复与当前入口见 [NIGHT_CONFUSION_RESOURCES.md](NIGHT_CONFUSION_RESOURCES.md)。

本实验在既有 mixed night/day 训练上增加仅作用于夜间查询的排序监督。
Student、冻结 Teacher、白天图库、输入预处理和原 AsymVPR 损失保持原样；
部署不引入新网络、候选检索或重排序。

2026-11-07 已获授权并启动真实训练/测试流程：主任务 `bc4322402e09`，
普通难负样本对照 `3438ffd18cc6` 串行等待主任务训练与最终测试成功后接续。
主任务首次核实处于离线候选准备阶段，尚无新 Recall 成绩。
启动时快照、日志路径和任务 ID 见 [night_confusion_launch_v1.json](../results/night_confusion_launch_v1.json)。

实现阶段的验证记录见 [night_confusion_implementation_v1.json](../results/night_confusion_implementation_v1.json)：
完整测试集 169 项通过；真实数据只读核对覆盖 30,579 组配对、529,506 张图库图的坐标、教师身份与参考哈希。
实现验收时尚未创建真实候选缓存、未测量 GPU 吞吐或显存；合成标量仅写入测试临时目录。
后续真实启动状态单独保存在上述 launch 记录中，不把合成测试当作训练结果。

## 对照与边界

- 主配置：[boq_b2_night_confusion_v1.json](../configs/boq_b2_night_confusion_v1.json)。
- 普通难负样本对照：[boq_b2_night_confusion_hard_v1.json](../configs/boq_b2_night_confusion_hard_v1.json)。
- 两配置只改变 mining 模式及实验/输出路径，其他预算、阈值、正样本与损失一致。
- 原 mixed 配置不含 `gallery_confusion`，保持原目标；`weight=0` 同样不读候选缓存、不计算新损失。
- 两个新配置都从原 `checkpoints/boq_b2_best.pt` 出发，不从某次夜间 best 二次微调，便于与原 mixed 结果比较。
- V1 使用无额外相机退化的 mixed 训练：32 night + 32 day、10 epochs / 9,080 updates、FP32、原学习率与选模。
  暂不支持 camera/night-only 配置，以免同时改变多项因素；启用时会明确报错。
- 原源图日夜融合锚点仍保留。新增排序项的正例必须是同一全局地点 ID 的其他白天图，不能退回源图自匹配。

## 离线候选

入口为 `reproduction/night_confusion.py::prepare_confusion`，正常训练 prepare 阶段自动调用。
只读取已完成的 Teacher 特征，不执行 Teacher/Student 前向，也不修改原图库缓存。

1. 只遍历 frozen snapshot 的 `train` 行；所有 `val` 行保持 -1 哨兵。按全局地点 ID 排除所有留出地点的负例。
2. 用干净白天 `t_d`、干净生成夜图 `t_n` 分别查询全局地点中心，各取最多 32 个其他地点，合并去重。
   点积使用原算术中心，不重新归一化。采用分块 FP32 精确计算；这是粗候选搜索，不声称得到全图库图像级精确 kNN。
3. 展开候选地点的全部真实白天视图。解析每张 GSV 文件名的经纬度，排除距源图不足 100 m 的负例。
   距离在单位球坐标上用等价弦长比较，不将相邻地点 ID 自动视为可靠负例。
4. 在源图自己的地点内，选取与 `t_d` 最相似的另一张白天图作为正例 `p`，要求余弦至少 0.3。
   无合格跨图正例时，该查询不计算新增损失，原 AsymVPR 夜间监督照常保留。
5. 对每个候选负图 `n_j`，计算：

   ```text
   a_j = t_d · n_j
   b_j = t_n · n_j
   delta_j = b_j - a_j
   teacher_margin_j = t_d · p - a_j
   ```

   两种模式均要求 `teacher_margin_j >= 0.02`。
   `daynight_delta` 额外要求 `delta_j > 0`，按 `b_j + delta_scale * delta_j` 排序，默认 delta_scale=1。
   `night_similarity` 按 `b_j` 排序，不要求日夜增量为正。
   每个查询最多保留 32 张负图的全局图片索引，不存第二份高维 Teacher 特征。

这样选出的增量只表示配对 Teacher 的相似度变化，不能解读为生成图质量审核或严格的因果证明。
普通对照使用相同候选上限，但两模式实际可用样本数可能不同，必须同时报告 active_fraction 和候选数。

## 训练时的排序项

每个 night batch 从只读 mmap 按索引取对应白天图片的原 Teacher 特征。
对于每个候选：

```text
m_j = min(teacher_margin_j, 0.2)
s_j = q_night · p - q_night · n_j
w_j = clip(teacher_margin_j / 0.1, 0, 1)
```

用 detached 的 `m_j - s_j` 从候选中选择至多 4 个当前最难满足目标间隔的负例。
对每个查询计算有效选中项的均值；无有效项时为可微的零，再对整个 night batch 平均：

```text
L_correction = mean_query mean_selected[w_j * softplus((m_j - s_j) / 0.05)]
L_total = 0.5 * (L_asym_night + L_asym_day_replay) + 0.2 * L_correction
```

所有 Teacher/图库特征、目标间隔、置信权重和选择过程都不接收梯度。
只有 Student 的 night 描述子直接接收新排序项梯度；原 day-replay 损失不变。
混合 batch 的共享参数与 BatchNorm 仍然耦合，因此不声称白天表现一定不变。
这个损失是检索间隔的可微替代目标，不等价于直接优化离散 Recall，也不保证提升。

## 缓存、资源与恢复

`confusion_cache/` 保存 `positive_indices.npy`、`negative_indices.npy`、identity、progress 与 complete 收据。
30,579 行、每行 32 个负图时，两个 int64 索引文件合计约 7.7 MiB。
32 张夜图的正负候选 FP32 特征约 49.5 MiB，主机复制、GPU 分配与 autograd 另有临时开销；这是估算，尚未实测。
所有图片特征继续 mmap 读取，GPU 不常驻第二份 53 万张图片的图库。
离线准备仅常驻约 3 GiB 地点中心，其他候选特征按查询读取。

缓存绑定 Teacher、图片顺序、配对与划分、配置、输入文件 stat、代码 SHA 和已有完成收据。
夜间特征按已有完整 SHA 核对；继承的白天大特征库没有完整 SHA，沿用原项目 stat/元数据检查并在收据写明限制。
候选索引另有完整 SHA。配置、输入或实现变化均拒绝复用，需使用新的缓存/输出目录。
每个准备 batch 刷盘后才提交进度；中断后重做未提交行。目录锁拒绝并行准备同一缓存。
训练完整状态与新增缓存收据一起进入 immutable lineage，沿用原 optimizer、scheduler、RNG 恢复。

## Trainroom 指标

沿用现有 TrainingLogger 与真实 optimizer step；不新增记录器，不增加验证频率。
准备阶段只在 step 0 记录 `prepare/confusion_train_pairs` 和总数，不伪装成训练更新。

| 日志键（train/ 前缀） | 含义 | 单位 |
| --- | --- | --- |
| confusion_raw / confusion_weighted | 新项原始损失 / 实际加入总损失的加权值 | 标量 |
| confusion_active_fraction | 至少有一个选中有效候选的夜图比例 | 0–1 |
| confusion_candidates / confusion_selected | 每张夜图的可用候选数 / 选中数 | 张 |
| confusion_day_margin / confusion_student_margin | 选中对的白天 Teacher 间隔 / Student 间隔 | 余弦差 |
| confusion_night_increase | 选中负图的干净 Teacher 日夜相似度增量 | 余弦差 |
| confusion_violation_fraction | Student 未达到目标间隔的选中对比例，不等于检索错误率 | 0–1 |

这些值按原 log_every=20 对窗口内 batch 统计取平均。R@1/5/10 仍按原协议分别记录，不能用排序损失下降代替 Recall 提升。
主任务的准备进度已通过现有 TrainingLogger 真实接入 Trainroom。
优化、校正损失和验证曲线会在相应阶段产生；排队对照等待时只有队列输出，不伪造训练标量。

## 启动与恢复入口

`--stage all` 自动完成审计、复用 Teacher 缓存、准备候选、训练与固定最终评测。
以下主任务已启动，不要重复执行；需要恢复时先核对原 Trainroom 状态和输出锁。

```bash
cd /home/admin123/github/AsymVPR
python3 /home/admin123/.codex/skills/local-training-terminal/scripts/trainroom.py ensure
python3 /home/admin123/.codex/skills/local-training-terminal/scripts/trainroom.py launch \
  --cwd /home/admin123/github/AsymVPR \
  --name 'AsymVPR day-night confusion v1' --total-steps 9080 \
  -- /usr/bin/env TRAIN_TERMINAL_RUN_DIR=/home/admin123/github/AsymVPR/runs/boq_b2_night_confusion_v1/train/logs \
  /bin/bash reproduction/night_launch.sh \
  --config configs/boq_b2_night_confusion_v1.json --stage all
```

普通难负样本对照使用另一配置及相应独立日志目录；不要并发争用设备或复用主实验输出。
本次对照通过 `reproduction/confusion_control_launch.py --after-id bc4322402e09` 托管排队；
等待时不导入 PyTorch、不占用 GPU。它核实主任务退出码、训练完成和最终测试收据后才执行对照，
失败或停止的主任务不会触发对照。对照沿用 Trainroom 自动分配的独立日志目录。
保持 SVOX night dev R@1 + 原 MSLS 1pp guard 选模，Tokyo 等固定最终诊断不进入挖掘或选模。
原 mixed、普通难负样本、日夜差分三组应使用同一起点和更新预算分别报告。
本实现没有使用这次分析过的 Tokyo 错误图去生成负样本，也没有引入测试图库。

单元验证：

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  /home/admin123/miniconda3/envs/boq/bin/python -m pytest -q tests/test_night_confusion.py
```



## docs/NIGHT_CONFUSION_RESOURCES.md

# 48GB 显存 / 32GB 内存重启

2026-11-07，按用户要求从原始权重重新开始主实验。
主配置为 [boq_b2_night_confusion_r2.json](../configs/boq_b2_night_confusion_r2.json)，
输出 `runs/boq_b2_night_confusion_r2/`；旧日志、checkpoint、候选缓存全部保留。
主 Trainroom ID：`7ba287f3bb8b`。普通难负样本对照 ID：`b7fe921160fe`，串行等待主任务训练和固定最终测试成功。

## 上次中断的证据

旧主任务 `bc4322402e09` 在 step 80 后退出 -9。
旧 scope `asym-night-4162387.scope` 的 `Result=oom-kill`，journal 明确记录 systemd-oomd 杀死该组进程。
当时 scope 峰值约 8 GiB，MemoryHigh=8 GiB、MemoryMax=10 GiB；显存 allocated 峰值约25.24 GiB。
这次属于主机内存回收压力，并非 CUDA 显存不足或已经触及10 GiB硬上限。
主机32GB RAM并非独占；重启审计时系统可用约15 GiB，既有swap几乎全满。
不能把48GB显存当成系统内存预算，也不能把swap当成可用RAM。

## 本次修复

- 训练所需白天与夜间教师描述子通过 `BoundedFeatureRows` 按行读取，输出独立数组，不映射24.24 GiB大特征文件。
  连续行合并读，临时读取块上限8 MiB；返回的batch数组还会占用其实际大小，并非整个流程只占8 MiB。
- 使用文件范围内的 `POSIX_FADV_RANDOM` / `DONTNEED` 减少预读与随机文件页驻留。
  不使用全局 `drop_caches`，不清空其他程序缓存，不调整全局oomd或关闭swap。
- 地点中心与方差分块复制到GPU，不先把两个约2.95 GiB的数组驻留CPU。
- 新对照的离线挖掘采用相同有界读取路径，仍调用原候选算法；主实验直接复用已完成候选索引。
  原 `night_confusion.py` 没有修改，旧缓存的代码身份、索引和SHA保持有效。
- 训练/验证加载进程均为2，prefetch=1。保持32 night +32 day、FP32、322分辨率、学习率、损失、10轮及9,080更新。
- 每50步保存完整状态。新实验从原 `checkpoints/boq_b2_best.pt` 开始，不从旧任务step80或某个夜间best继续。

CPU测试覆盖有界读取与原文件逐字节一致、两种挖掘的候选及SHA一致、部分准备恢复、混合训练更新/恢复等；完整测试集210项通过。
更改加载方式不构成对GPU训练逐位复现的承诺，实际Recall仍需完成本轮训练和固定测试。

## 资源保护

[night_confusion_resource_launch.sh](../reproduction/night_confusion_resource_launch.sh) 给本轮实验创建独立systemd scope：

| 资源 | 配置 |
| --- | --- |
| 主机RAM软限制 / 硬限制 | 10 GiB / 12 GiB，包含worker与最终评估子进程 |
| 本任务swap | 0 |
| CUDA allocator | 保留4 GiB桌面/临时余量，按实际空闲显存计算；首次约42.1 GiB |
| 训练并发 | 主实验与对照串行 |

这些是保护上限，不是实际常驻占用，也不是把物理32GB全部分配给训练。
systemd-oomd与内核OOM保护继续生效；同时观察整机MemAvailable和scope的anon/file/pressure，不能只看Python RSS。

真实启动与初期监测记录写入 `results/night_confusion_restart_r2.json`，
逐次采样为 `runs/boq_b2_night_confusion_r2/resource_watch.jsonl`。
监测数值是记录时刻的快照，不能作为整轮训练峰值或最终成绩。

## 当前任务与恢复

查看 [Trainroom](http://127.0.0.1:8765)。主任务日志位于
`runs/boq_b2_night_confusion_r2/train/logs/metrics.jsonl`。
训练完成后自动选定best并运行五个基准及Tokyo105 night固定诊断。
排队对照使用独立配置 [boq_b2_night_confusion_hard_r2.json](../configs/boq_b2_night_confusion_hard_r2.json)，
同样的资源launcher与有界读路径，不同时占用GPU。

当前任务已启动，不要重复执行启动命令。若需恢复，先确认旧进程已经退出，再通过Trainroom用相同配置和资源脚本启动。



## docs/NIGHT_CONFUSION_ABANDONED.md

# 日夜差分图库混淆校正：已放弃

按用户明确决定停止此方向，不继续调参或启动相关训练。代码、配置、权重和原始评测记录保留，供复查和对照；不作为默认方法。

扩展评测已全部完成。下表为 Recall@1（%）：

| 协议 | 原混合 | 日夜差分 | 普通难负样本 | 差分相对混合（百分点） |
| --- | ---: | ---: | ---: | ---: |
| msls_val_night_day | 89.0909 | 89.0909 | 89.0909 | +0.0000 |
| msls_test_night_day | 39.1586 | 38.8350 | 38.8350 | -0.3236 |
| svox_test_night | 93.6817 | 93.5601 | 94.1677 | -0.1215 |
| darkdriving_paired_diagnostic | 11.4166 | 11.2592 | 11.3116 | -0.1574 |
| robotcar_gps_night_diagnostic | 93.0607 | 93.2163 | 93.3808 | +0.1556 |

结论：日夜差分校正未获得稳定收益，停止推进。不据此宣称所有协议都下降，也不宣称普通难负样本已获得稳定提升。

MSLS 是夜间标签/白天图库自定义子集；DarkDriving 为同名图片严格配对诊断；RobotCar 为本地 GPS 25m 检索诊断。不同协议不合并排名。

结果：[完整汇总](../results/extended_night_v1/summary.json)、[完成收据](../results/extended_night_v1/complete.json)。



## runs/boq_b2_night_confusion_hard_r2/NIGHT_REPORT.md

# AsymVPR 夜间继续训练报告

选中 epoch 5；adapted=True。选模依据为 SVOX 真实夜间开发集 R@1，MSLS R@1 相对初始下降不超过 1 个百分点。

SVOX 开发集 R@1：80.499% → 89.392%（+8.892 pp）。它是同城、同相机的目标域开发集，不是未见域测试。

| 固定数据集 | 初始 R@1 (%) | 最终 R@1 (%) | Δ (pp) | 初始 R@5 (%) | 最终 R@5 (%) |
|---|---:|---:|---:|---:|---:|
| msls | 92.162 | 92.027 | -0.135 | 96.216 | 96.081 |
| pitts250k | 94.795 | 94.855 | +0.060 | 98.297 | 98.273 |
| tokyo247 | 91.746 | 93.016 | +1.270 | 96.190 | 96.825 |
| nordland | 78.514 | 79.275 | +0.761 | 88.913 | 89.420 |
| amstertime | 47.604 | 49.878 | +2.275 | 69.293 | 71.487 |

Tokyo24/7 主表为完整 315 张混合时段查询。
可靠 CSV 时间标签识别出 105 张夜间查询。复用完整图库与既有 top-10，按官方 MAT 坐标派生的夜间 R@1：83.810% → 86.667%（+2.857 pp）；修好 5，改坏 2。这项固定最终诊断没有参与选模。

相对 mixed best：SVOX 夜间开发集 R@1 89.548% → 89.392%（-0.156 pp）。

| 相对 mixed best | mixed R@1 (%) | 本实验 R@1 (%) | Δ (pp) |
|---|---:|---:|---:|
| msls | 91.757 | 92.027 | +0.270 |
| pitts250k | 94.831 | 94.855 | +0.024 |
| tokyo247 | 93.333 | 93.016 | -0.317 |
| nordland | 79.529 | 79.275 | -0.254 |
| amstertime | 49.310 | 49.878 | +0.569 |

相对 mixed best 的 Tokyo105 夜间 R@1：87.619% → 86.667%（-0.952 pp）。

原始模型、mixed 和本实验使用同一教师空间、输入列表及真值。SVOX 开发集已被多个实验用于选模；Tokyo 夜间结果是重复使用的固定最终诊断，不作为全新独立测试声称。

生成图保留原始 pending_verification 状态。来源 SHA、完整解码、配对和去重检查不构成生成内容的语义审核；冻结教师日夜一致性权重也不是质量通过证明。合成验证只留出了新增夜间增强，初始模型已见过其白天地点。

所有固定测试使用同一 BoQ 教师图库；只重新提取选中学生的查询。评测为 FP32、禁用 TF32、精确内积检索；Nordland、Tokyo 等协议与初始评测保持一致。

Best SHA256：`f2e3d2cb4e95d09f7fe2e84998406addebb2fe18672ebc5feeb72be1cdd99fad`。冻结夜图清单 SHA256：`5bad1c9e167aba58c0ab177f494902785cb30f1a999c13743e327cfcf63f31cb`。

训练配置：

```json
{
  "gsv_root": "/home/admin123/github/WORKSPACE/dataset/gsv-cities",
  "msls_root": "/home/admin123/github/datasets/msls_val",
  "cache_dir": "runs/boq_b2/cache",
  "output_dir": "runs/boq_b2_night_confusion_hard_r2/train",
  "teacher_weights": "/home/admin123/.cache/torch/hub/checkpoints/dinov2_12288.pth",
  "dino_source": "/home/admin123/.cache/torch/hub/facebookresearch_dinov2_main",
  "student_name": "efficientvit_b2.r224_in1k",
  "image_size": 322,
  "descriptor_dim": 12288,
  "proj_channels": 384,
  "num_queries": 64,
  "num_layers": 2,
  "batch_size": 64,
  "extract_batch_size": 128,
  "epochs": 10,
  "lr": 0.0005,
  "min_lr": 0.0001,
  "weight_decay": 0.01,
  "temperature": 0.05,
  "gamma": 15.0,
  "num_workers": 2,
  "seed": 2026,
  "log_every": 20,
  "save_every": 50,
  "bank_chunk_size": 4096,
  "precision": "float32",
  "experiment": "boq_b2_night_confusion_hard_r2",
  "init_checkpoint": "checkpoints/boq_b2_best.pt",
  "base_cache": "artifacts/gallery_cache",
  "night_roots": [
    "/home/admin123/github/WORKSPACE/outputs/night_place_fast_v1",
    "/home/admin123/github/WORKSPACE/outputs/night_cluster_v1"
  ],
  "input_dir": "runs/boq_b2_night_v1/inputs",
  "night_teacher_cache": "runs/boq_b2_night_v1/cache/night_teacher.npy",
  "eval_cache_dir": "runs/boq_b2_night_v1/cache/eval",
  "msls_gallery_cache": "results/evaluation_cache/msls/gallery.npy",
  "svox_dev_manifest": "/home/admin123/github/WORKSPACE/outputs/qwen_curriculum/state/weather_validation/svox_train_weather.json",
  "svox_root": "/home/admin123/github/datasets/svox",
  "val_fraction": 0.05,
  "snapshot_workers": 4,
  "night_batch_size": 32,
  "replay_batch_size": 32,
  "prefetch_factor": 1,
  "cpu_threads": 6,
  "lr_backbone": 1e-05,
  "lr_aggregator": 5e-05,
  "min_lr_ratio": 0.2,
  "gate_cos_min": 0.2,
  "gate_cos_span": 0.5,
  "max_night_weight": 0.5,
  "max_msls_drop_pp": 1.0,
  "query_domain": "mixed",
  "selection_policy": "svox_night_r1_with_msls_guard",
  "night_target": "teacher_daynight_mix",
  "mixed_reference_summary": "runs/boq_b2_night_v1/final_evaluation/summary.json",
  "mixed_reference_summary_sha256": "a02e43d3f0c5b44aa235f7299145d850f2100d759e773d7ccd9337dbe79b243c",
  "mixed_reference_comparison": "runs/boq_b2_night_v1/final_evaluation/comparison.json",
  "mixed_reference_comparison_sha256": "6237ac58ee3a1843b23e79a73c6bf8e05e809a78145da6a96483df193528a568",
  "gallery_confusion": {
    "cache_dir": "runs/boq_b2_night_confusion_hard_r2/confusion_cache",
    "weight": 0.2,
    "mining": "night_similarity",
    "coarse_places": 32,
    "candidate_count": 32,
    "hard_negatives": 4,
    "delta_scale": 1.0,
    "min_negative_distance_m": 100.0,
    "positive_min_cos": 0.3,
    "min_teacher_margin": 0.02,
    "confidence_span": 0.1,
    "max_target_margin": 0.2,
    "loss_temperature": 0.05,
    "prepare_batch_size": 8,
    "centroid_chunk_size": 4096
  },
  "host_feature_reader": "bounded_pread",
  "train_num_workers": 2
}
```



## runs/boq_b2_night_confusion_r2/NIGHT_REPORT.md

# AsymVPR 夜间继续训练报告

选中 epoch 6；adapted=True。选模依据为 SVOX 真实夜间开发集 R@1，MSLS R@1 相对初始下降不超过 1 个百分点。

SVOX 开发集 R@1：80.499% → 89.704%（+9.204 pp）。它是同城、同相机的目标域开发集，不是未见域测试。

| 固定数据集 | 初始 R@1 (%) | 最终 R@1 (%) | Δ (pp) | 初始 R@5 (%) | 最终 R@5 (%) |
|---|---:|---:|---:|---:|---:|
| msls | 92.162 | 91.757 | -0.405 | 96.216 | 96.081 |
| pitts250k | 94.795 | 94.746 | -0.048 | 98.297 | 98.237 |
| tokyo247 | 91.746 | 93.333 | +1.587 | 96.190 | 96.825 |
| nordland | 78.514 | 79.167 | +0.652 | 88.913 | 89.420 |
| amstertime | 47.604 | 49.310 | +1.706 | 69.293 | 71.405 |

Tokyo24/7 主表为完整 315 张混合时段查询。
可靠 CSV 时间标签识别出 105 张夜间查询。复用完整图库与既有 top-10，按官方 MAT 坐标派生的夜间 R@1：83.810% → 87.619%（+3.810 pp）；修好 6，改坏 2。这项固定最终诊断没有参与选模。

相对 mixed best：SVOX 夜间开发集 R@1 89.548% → 89.704%（+0.156 pp）。

| 相对 mixed best | mixed R@1 (%) | 本实验 R@1 (%) | Δ (pp) |
|---|---:|---:|---:|
| msls | 91.757 | 91.757 | +0.000 |
| pitts250k | 94.831 | 94.746 | -0.085 |
| tokyo247 | 93.333 | 93.333 | +0.000 |
| nordland | 79.529 | 79.167 | -0.362 |
| amstertime | 49.310 | 49.310 | +0.000 |

相对 mixed best 的 Tokyo105 夜间 R@1：87.619% → 87.619%（+0.000 pp）。

原始模型、mixed 和本实验使用同一教师空间、输入列表及真值。SVOX 开发集已被多个实验用于选模；Tokyo 夜间结果是重复使用的固定最终诊断，不作为全新独立测试声称。

生成图保留原始 pending_verification 状态。来源 SHA、完整解码、配对和去重检查不构成生成内容的语义审核；冻结教师日夜一致性权重也不是质量通过证明。合成验证只留出了新增夜间增强，初始模型已见过其白天地点。

所有固定测试使用同一 BoQ 教师图库；只重新提取选中学生的查询。评测为 FP32、禁用 TF32、精确内积检索；Nordland、Tokyo 等协议与初始评测保持一致。

Best SHA256：`1a701f928da4922644420e3659bf7bdaf60f96b2b2843a4b7fdd6249c12174ba`。冻结夜图清单 SHA256：`5bad1c9e167aba58c0ab177f494902785cb30f1a999c13743e327cfcf63f31cb`。

训练配置：

```json
{
  "gsv_root": "/home/admin123/github/WORKSPACE/dataset/gsv-cities",
  "msls_root": "/home/admin123/github/datasets/msls_val",
  "cache_dir": "runs/boq_b2/cache",
  "output_dir": "runs/boq_b2_night_confusion_r2/train",
  "teacher_weights": "/home/admin123/.cache/torch/hub/checkpoints/dinov2_12288.pth",
  "dino_source": "/home/admin123/.cache/torch/hub/facebookresearch_dinov2_main",
  "student_name": "efficientvit_b2.r224_in1k",
  "image_size": 322,
  "descriptor_dim": 12288,
  "proj_channels": 384,
  "num_queries": 64,
  "num_layers": 2,
  "batch_size": 64,
  "extract_batch_size": 128,
  "epochs": 10,
  "lr": 0.0005,
  "min_lr": 0.0001,
  "weight_decay": 0.01,
  "temperature": 0.05,
  "gamma": 15.0,
  "num_workers": 2,
  "seed": 2026,
  "log_every": 20,
  "save_every": 50,
  "bank_chunk_size": 4096,
  "precision": "float32",
  "experiment": "boq_b2_night_confusion_r2",
  "init_checkpoint": "checkpoints/boq_b2_best.pt",
  "base_cache": "artifacts/gallery_cache",
  "night_roots": [
    "/home/admin123/github/WORKSPACE/outputs/night_place_fast_v1",
    "/home/admin123/github/WORKSPACE/outputs/night_cluster_v1"
  ],
  "input_dir": "runs/boq_b2_night_v1/inputs",
  "night_teacher_cache": "runs/boq_b2_night_v1/cache/night_teacher.npy",
  "eval_cache_dir": "runs/boq_b2_night_v1/cache/eval",
  "msls_gallery_cache": "results/evaluation_cache/msls/gallery.npy",
  "svox_dev_manifest": "/home/admin123/github/WORKSPACE/outputs/qwen_curriculum/state/weather_validation/svox_train_weather.json",
  "svox_root": "/home/admin123/github/datasets/svox",
  "val_fraction": 0.05,
  "snapshot_workers": 4,
  "night_batch_size": 32,
  "replay_batch_size": 32,
  "prefetch_factor": 1,
  "cpu_threads": 6,
  "lr_backbone": 1e-05,
  "lr_aggregator": 5e-05,
  "min_lr_ratio": 0.2,
  "gate_cos_min": 0.2,
  "gate_cos_span": 0.5,
  "max_night_weight": 0.5,
  "max_msls_drop_pp": 1.0,
  "query_domain": "mixed",
  "selection_policy": "svox_night_r1_with_msls_guard",
  "night_target": "teacher_daynight_mix",
  "mixed_reference_summary": "runs/boq_b2_night_v1/final_evaluation/summary.json",
  "mixed_reference_summary_sha256": "a02e43d3f0c5b44aa235f7299145d850f2100d759e773d7ccd9337dbe79b243c",
  "mixed_reference_comparison": "runs/boq_b2_night_v1/final_evaluation/comparison.json",
  "mixed_reference_comparison_sha256": "6237ac58ee3a1843b23e79a73c6bf8e05e809a78145da6a96483df193528a568",
  "gallery_confusion": {
    "cache_dir": "runs/boq_b2_night_confusion_v1/confusion_cache",
    "weight": 0.2,
    "mining": "daynight_delta",
    "coarse_places": 32,
    "candidate_count": 32,
    "hard_negatives": 4,
    "delta_scale": 1.0,
    "min_negative_distance_m": 100.0,
    "positive_min_cos": 0.3,
    "min_teacher_margin": 0.02,
    "confidence_span": 0.1,
    "max_target_margin": 0.2,
    "loss_temperature": 0.05,
    "prepare_batch_size": 8,
    "centroid_chunk_size": 4096
  },
  "host_feature_reader": "bounded_pread",
  "train_num_workers": 2
}
```

