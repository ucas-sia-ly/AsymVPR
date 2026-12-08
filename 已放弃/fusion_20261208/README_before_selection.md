# AsymVPR 夜间视觉位置检索

当前主线用纯白天训练的 DINOv2-B + BoQ 作为固定图库教师，输出 12,288 维描述子。MobileViTv2-1.0 + BoQ 先在白天图上蒸馏，再用生成夜图与真实白天回放联合蒸馏。

后续生成夜图训练统一使用筛选名单，保留通过几何、天气审核的内容 pass 与 unknown。当前审核只用 DINO 局部距离，固定覆盖率 0.8、Pass ≤0.64、Reject >0.80。

已有过滤实验和正在运行的融合消融使用同一份 53,702 对历史名单，其中 36,399 对 pass、17,303 对 unknown。该名单来自旧联合审核，结果身份记录于[旧审核归档](已放弃/obsolete_audit_20261207/REPORT.md)。当前规则的完整发布集评分表尚待生成，后续新实验按新表生成筛选名单。

## 代码结构

| 目录 | 内容 |
| --- | --- |
| `generation/` | 场景证据、29 类照明风格、逐图 Prompt 规划、61,984 条冻结配方和 Qwen 后端适配 |
| `audit/` | DINO-only 固定规则审核、控制验证与训练名单构建 |
| `reproduction/` | 冻结教师特征、白天学生蒸馏、夜间适配、缓存与评测 |
| `src/` | BoQ 与 DINOv2 骨干，保留上游许可 |
| `configs/` | MobileViTv2 配置、条件退化参数和评测协议 |
| `results/` | 已有评测及[实验索引](results/EXPERIMENTS.md) |
| `paper/` | [中文论文草稿](paper/中文论文草稿.md)，待补结果保持空缺 |
| `已放弃/` | 已停止方向的结果、配置身份与清理记录 |

图片和模型权重保存在本机外部目录；`runs/` 保存需要继续使用的模型、缓存与冻结数据划分，不随代码发布。
WORKSPACE、GSVNight 原目录没有改动。提取来源见 [generation/PROVENANCE.json](generation/PROVENANCE.json)。

## 环境与入口

已有训练环境为 `/home/admin123/miniconda3/envs/boq/bin/python`，Python 3.12 / PyTorch 2.5.1+cu124。
新环境安装 `requirements.txt`；生成客户端依赖另见 `generation/requirements.txt`。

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

当前条件退化只作用于学生的夜图。每张图随机进入五条分支之一：原图 20%、七项相机退化 40%、偏亮暖色 20%、暗部 10%、低色彩 10%。[分支实现](reproduction/conditional_camera.py)

## 2. 复现 MobileViTv2 学生

使用仓库中的[白天配置](configs/mobilevitv2/day.json)和[夜间配置](configs/mobilevitv2/night.json)。默认输出统一位于 `runs/reproduce_mobilevitv2/`，可从空目录开始。仓库随附当前审核实现、选模用 SVOX 开发集清单、夜间评测协议与[未过滤基线的历史 Recall](results/mobilevitv2_unfiltered_night.json)。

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
python -m audit select --config "$NIGHT" --scores runs/audit_dino_v2/scores.jsonl --output-dir "$RUN/drop_reject"
```

筛选前按[审核步骤](audit/README.md)生成新版完整评分表。生成配置每批 32 张夜图、32 张白天图，两项损失各占 0.5，训练 10 轮，步数根据实际名单长度计算。已有 53,702 对实验的预算为 16,790 步。

```bash
python -m reproduction student --config "$RUN/drop_reject/night.json" --stage train --execute -- --skip-final-evaluation
```

## 3. 评测最优与末轮

训练用 SVOX train-night 的 641 张开发查询按 R@1 选最优；八个夜间测试协议均使用冻结教师图库。下面的命令一次评测最优与末轮两个 checkpoint，结果写入 `$RUN/drop_reject/student_transfer/summary.json`，包含 R@1、R@5、R@10、模型哈希与协议身份。

```bash
"$ASYMVPR_PYTHON" -m reproduction.conditional_chain_eval --root "$RUN/drop_reject"
```

八个协议为 Tokyo105、SVOX test-night、RobotCar Seasons 夜晚/雨夜、Gardens Point 夜到右侧/左侧白天、MSLS test/val 夜到白天。独立入口直接从数据与协议建图库。跨机器时，可在夜间配置设置 `evaluation_dataset_root`、`evaluation_metadata_root`、`robotcar_root`；初始五集评测的对应命令行参数为 `--dataset-root`、`--metadata-root`、`--roots-json`。RobotCar 需发布的 COLMAP 位姿及清单；Gardens Point 原 ZIP 置于 `artifacts/benchmark_sources/GardensPointWalking.zip`，三个原始序列按 `gardens_original/{night_right,day_left,day_right}/Image000.jpg` 的布局解压在同一父目录下。[夜间协议来源](configs/evaluation_sources)

## 结果与验证

当前过滤实验已完成 10 轮。八个夜间协议等权平均 R@1 为 **82.75%**（开发集选出的第 4 轮）和 **83.15%**（第 10 轮）。未过滤对照的两者均为 **82.72%**。[过滤实验逐集结果](results/mobilevitv2_drop_reject_night.json) · [未过滤对照](results/mobilevitv2_unfiltered_night.json)

原论文独立复现的 12,288 维学生 MSLS-val R@1 为 **92.1622%**；旧版 30,579 对夜图的日夜混合与相机退化结果见[历史结果](已放弃/cleanup_20261207/results/RETAINED_RESULTS.md)。这些历史结果不填入新版 61,984 对论文主表。

旧教师比例探索已归档，1∶9 记录至 4,890 步，第十轮评测未完成。旧子集退化实验与独立教师学生队列的记录见[已放弃索引](已放弃/README.md)。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 \
  $ASYMVPR_PYTHON -B -m pytest -q tests
```

清理范围、保留内容和旧实验恢复边界见[维护说明](docs/PROJECT_MAINTENANCE.md)。BoQ 代码归属见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

### MobileViTv2 教师目标消融

用已完成的自适应融合实验 D 作为对照，从同一份历史冻结训练名单和教师特征构建 A（只用源白天教师）、B（只用夜间教师）、C（夜间教师权重固定为训练集均值）。三组只替换学生夜图的监督目标。白天回放和昼夜两项损失的等权设置沿用 D。

```bash
ROOT=runs/mobilevitv2_target_ablation
python -m reproduction.prepare_target_ablation --baseline runs/mobilevitv2_drop_reject/night.json --output "$ROOT"
for arm in C_mean A_day B_night; do
  python -m reproduction.night_train --config "$ROOT/$arm/night.json" --stage train || break
done
```

每组按 SVOX 夜间开发集 R@1 选最优，并评测最优和第 10 轮。八项夜间协议分别报告 R@1、R@5、R@10，跨协议平均等权计算。

### 选用的 1∶8 条件退化教师对照

教师对照的配置为 [teacher_1to8.json](configs/teacher_1to8.json)。由同一纯白天完整 DINOv2-BoQ 权重初始化，保留全部 62,514 个白天地点，只替换夜图候选池。每轮 27,784 张次生成夜图、222,272 张次白天图，训练 10 轮共 4,890 步，SVOX 夜间开发集选最优，导出最优与末轮权重。

安装 requirements-training.txt。使用新版审核生成的筛选配置做 CPU 预检后，经 Trainroom 提交同一命令去掉 --preflight 即可训练。

    python -m reproduction.teacher_train --selection-config runs/reproduce_mobilevitv2/drop_reject/night.json --preflight

两个学生的图库教师继续使用纯白天 DINOv2-BoQ。此对照训练出的教师单独记录结果。

### 固定夜间教师权重 0.2 / 0.4 / 0.6 / 0.8

四组使用当前 DINO-only v2 全量评分生成同一份筛选名单。两项损失各占0.5，每批32夜+32昼，使用相同初始化、seed和条件退化，训练10轮。最优按SVOX开发集R@1选择，各组另测末轮。

可以复用精确图像哈希对应的几何和天气证据，重新计算当前内容分数。该入口支持断点与完整覆盖验证，完整结束才发布最终评分表。

    python -m audit.review_cached_pairs --help

完整评分发布后准备四组配置并汇总结果。

    python -m reproduction.prepare_weight_ablation prepare --config runs/mobilevitv2_drop_reject/night.json --scores runs/audit_dino_v2/scores.jsonl --output runs/mobilevitv2_fixed_weight_dino_v2
    python -m reproduction.prepare_weight_ablation report --output runs/mobilevitv2_fixed_weight_dino_v2

本机统一队列为 runs/mobilevitv2_fixed_weight_dino_v2/pipeline.py，依次执行当前审核、恢复已暂停的旧名单B组、四组新名单训练与最优/末轮评测。pipeline_state.json 记录各阶段对应的Trainroom任务。comparison.md 为四组结果表，旧名单结果单独保留。

端点对照可在已有四组计划上追加，复用同一份冻结筛选名单。

    python -m reproduction.prepare_weight_ablation add-endpoints --output runs/mobilevitv2_fixed_weight_dino_v2

该操作生成 weight_000 和 weight_100 配置，并将最优/末轮结果加入同一张六组表。已有四组配置与成绩继续按原身份读取。

追加其他固定权重时，用同一份筛选计划生成配置，例如补做 0.5 与 0.7。

    python -m reproduction.prepare_weight_ablation add-weights --weights 0.5 0.7 --output runs/mobilevitv2_fixed_weight_dino_v2

追加操作保存原计划身份，各组的最优与末轮成绩合入同一对比表。
