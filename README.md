# AsymVPR 夜间视觉位置检索

当前主线用纯白天训练的 DINOv2-B + BoQ 作为固定图库教师，输出 12,288 维描述子。MobileViTv2-1.0 + BoQ 先在白天图上蒸馏，再用生成夜图与真实白天回放联合蒸馏。完整数据与过滤数据两组使用同一白天学生初始化。EfficientViT-B2 的实验保留作对照。

## 代码结构

| 目录 | 内容 |
| --- | --- |
| `generation/` | 场景证据、29 类照明风格、逐图 Prompt 规划、61,984 条冻结配方和 Qwen 后端适配 |
| `audit/` | 完整逐对审核、内容阈值标定与训练名单重建 |
| `reproduction/` | 教师训练、白天学生蒸馏、夜间适配、缓存与评测 |
| `src/` | BoQ 与 DINOv2 骨干，保留上游许可 |
| `configs/` | 主流程配置与保留的历史学生配置 |
| `results/` | 已有评测及[实验索引](results/EXPERIMENTS.md) |
| `paper/` | [中文论文草稿](paper/中文论文草稿.md)，待补结果保持空缺 |
| `已放弃/` | 已停止方向的结果、配置身份、归档源码与清理记录 |

图片和模型权重保存在本机外部目录；`runs/` 保存需要继续使用的模型、缓存与冻结数据划分，不随代码发布。
WORKSPACE、GSVNight 原目录没有改动。提取来源见 [generation/PROVENANCE.json](generation/PROVENANCE.json)。

## 环境与入口

已有训练环境为 `/home/admin123/miniconda3/envs/boq/bin/python`，Python 3.12 / PyTorch 2.5.1+cu124。
新环境安装 `requirements-training.txt`；生成客户端依赖另见 `generation/requirements.txt`。

```bash
export ASYMVPR_PYTHON=/home/admin123/miniconda3/envs/boq/bin/python
python -m reproduction
python -m reproduction inspect
python -m generation inspect --limit 1
```

统一入口默认显示命令计划；增加 `--execute` 才通过 Trainroom 提交。
`inspect` 和帮助只读 JSON、不加载模型。训练使用独立输出目录；明确接续同一新实验时加 `--resume`，底层继续校验配置和状态。
下层模块可直接使用，其 `--help` 给出完整参数。配置中的本机路径需按实际机器调整。

## 1. 夜景数据与生成

当前发布数据位于 `/home/admin123/github/datasets/GSV_cities_night`，共 23 城市、61,984 个地点，每地点一对精确源白天图与生成夜图，包含最后 162 对替换。
原图位于 `../WORKSPACE/dataset/gsv-cities`；WORKSPACE 旧文档中的 `outputs/night_dataset_final` 已不是有效入口。

```bash
# 构造场景分析请求，再消费保存的 VLM 回答；不调用模型
python -m generation plan analyze /路径/源图.jpg > analysis_request.json
python -m generation plan compose analysis_request.json evidence.json > compose_request.json
python -m generation plan render compose_request.json composition.json > prompt.json

# 查看最终数据实际采用的配方；generate 默认只显示计划
python -m generation inspect --city Chicago --place-id 5496
python -m generation generate --city Chicago --place-id 5496
```

完整步骤、后端配置和生成执行方式见 [生成说明](generation/README.md)。场景规划提取自 WORKSPACE 后期规则；历史图片以逐图冻结记录为准，不声称全部使用了后期策略。

训练使用已有冻结划分：58,885 对训练、3,099 对合成外观验证。留出的生成外观未参与本轮适配，但历史初始化已见过对应白天地点；这不是未见地点评测。历史质量字段原样保留，生成图不因完成文件校验而被统一认定为高质量。

自 2026-12-03 起，夜间学生蒸馏与退化消融统一使用上述 61,984 对完整发布数据。旧 30,579 对及其 29,560 对可用子集实验已弃用，其训练权重、缓存和测试分数仅作历史存档。完整数据的无退化 A 和旧七项 B 可继续作为对照，新七项使用[完整组配置](configs/camera_seven_full_release/full.json)及同目录的七个逐项移除配置，从白天学生初始化。

## 2. 复现 MobileViTv2 学生

使用仓库中的[白天配置](configs/mobilevitv2/day.json)和[夜间配置](configs/mobilevitv2/night.json)。默认输出统一位于 `runs/reproduce_mobilevitv2/`，可从空目录开始。仓库随附完整审核、选模用 SVOX 开发集清单、夜间评测协议与[未过滤基线的历史 Recall](results/mobilevitv2_unfiltered_night.json)。

准备 GSV-Cities 原图和 Dataframes、GSV_cities_night 完整发布目录、基准图片与各自检索元数据。两份配置中的数据根目录、DINO 源码与教师权重路径按机器填写。审核说明里的源码包也可解出训练所需的 DINOv2，两个配置的 `dino_source` 均指向解出的 `dinov2/`。教师文件 SHA256 为 `d72ee0ce899e2790be6cf6d1d57f75dfad0c76475bd2198e6dc0c3f0221b3583`。学生骨干使用 timm 的 `mobilevitv2_100.cvnets_in1k`，本机初始权重修订为 `8d5eb1ea9e84a61f28fce38ea79043e7d9a75a9c`。[BoQ 权重来源](THIRD_PARTY_NOTICES.md)

训练快照会核对发布包 `pairs/<city>/<place>/source.jpg` 的链接目标与原清单，并在 GSV 白天图库中核对源图身份。迁移发布包要保留符号链接，原始 GSV 绝对路径也须能解析到相同文件（可使用挂载或目录链接）。白天评测用 MSLS-val、Pitts250k、Tokyo247、Nordland、AmsterTime。按本机布局部署相应的 SALAD .npy 清单，Nordland 使用论文评测协议。

从项目根目录运行以下阶段，每条训练或评测命令完成后再执行下一条。本机用 `--execute` 提交 Trainroom；省略时只打印计划。没有本地 Trainroom 的机器可用训练环境直接运行等价模块 `reproduction.run`、`reproduction.evaluate`、`reproduction.night_train`，传相同的阶段参数和配置。

```bash
DAY=configs/mobilevitv2/day.json
NIGHT=configs/mobilevitv2/night.json
RUN=runs/reproduce_mobilevitv2

python -m reproduction baseline --config "$DAY" --stage prepare --execute
python -m reproduction baseline --config "$DAY" --stage train --resume --execute
python -m reproduction evaluate --config "$NIGHT" --execute -- \
  --checkpoint "$RUN/day/train/best.pt" --dataset all --cache-dir "$RUN/initial_cache" \
  --output-dir "$RUN/initial_evaluation" --batch-size 32 --workers 1 \
  --reference-chunk 1024 --bounded-host-search
python -m reproduction student --config "$NIGHT" --stage snapshot --execute
python -m audit select --config "$NIGHT" --output-dir "$RUN/drop_reject"
```

以下两组可独立执行。每批 32 张夜图、32 张白天图，夜/昼损失各占 0.5，夜间训练 10 轮。按每轮遍历训练集的历史预算，未过滤组 18,410 步，过滤组 16,790 步。后者排除几何、天气或内容 reject，保留通过基础审核的 unknown。[审核规则、原图重评及阈值复算](audit/README.md)

```bash
python -m reproduction student --config "$NIGHT" --stage train --resume --execute -- --skip-final-evaluation
python -m reproduction student --config "$RUN/drop_reject/night.json" --stage train --execute -- --skip-final-evaluation
```

## 3. 评测最优与末轮

训练用 SVOX train-night 的 641 张开发查询按 R@1 选最优；八个夜间测试协议均使用冻结教师图库。用下列命令分别评测最佳和末轮学生，输出位于各自的 `student_transfer/summary.json`，包含 R@1、R@5、R@10、模型哈希与协议身份。

```bash
"$ASYMVPR_PYTHON" -m reproduction.conditional_chain_eval student --standalone \
  --config "$NIGHT" --root "$RUN"
"$ASYMVPR_PYTHON" -m reproduction.conditional_chain_eval student --standalone \
  --config "$RUN/drop_reject/night.json" --root "$RUN/drop_reject"
```

八个协议为 Tokyo105、SVOX test-night、RobotCar Seasons 夜晚/雨夜、Gardens Point 夜到右侧/左侧白天、MSLS test/val 夜到白天。独立入口直接从数据与协议建图库。跨机器时，可在夜间配置设置 `evaluation_dataset_root`、`evaluation_metadata_root`、`robotcar_root`；初始五集评测的对应命令行参数为 `--dataset-root`、`--metadata-root`、`--roots-json`。RobotCar 需发布的 COLMAP 位姿及清单；Gardens Point 原 ZIP 置于 `artifacts/benchmark_sources/GardensPointWalking.zip`，三个原始序列按 `gardens_original/{night_right,day_left,day_right}/Image000.jpg` 的布局解压在同一父目录下。[夜间协议来源](configs/evaluation_sources)

## 结果与验证

原论文独立复现的 12,288 维学生 MSLS-val R@1 为 **92.1622%**；旧版 30,579 对夜图的日夜混合与相机退化结果见[保留结果](results/RETAINED_RESULTS.md)。这些历史结果不填入新版 61,984 对论文主表。

旧教师比例探索已归档，1∶9 记录至 4,890 步，第十轮评测未完成。旧子集退化实验与独立教师学生队列的记录见[已放弃索引](已放弃/README.md)。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 \
  $ASYMVPR_PYTHON -B -m pytest -q tests
```

清理范围、保留内容和旧实验恢复边界见[维护说明](docs/PROJECT_MAINTENANCE.md)。BoQ 代码归属见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
