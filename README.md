# AsymVPR 夜间视觉位置检索

当前主线用纯白天训练的 DINOv2-B + BoQ 作为冻结图库教师，输出 12,288 维描述子。EfficientViT-B2 + BoQ 和 MobileViTv2-1.0 + BoQ 先做白天蒸馏，再进行夜间适配。

夜图的教师目标固定为归一化后的 0.3 倍源白天教师特征与 0.7 倍夜间教师特征之和。两侧教师特征先分别归一化。夜图蒸馏损失与白天回放损失各占0.5，每批32夜图+32白天图。条件退化作用于学生夜图，教师使用原配对图像。

当前 DINO-only 审核名单包含54,632对训练图，47,643对为pass、6,989对为unknown；3,099对合成留出保持冻结。完整评分表位于 [audit/scores.jsonl.gz](audit/scores.jsonl.gz)。自适应融合和其他权重的运行结果见[已放弃](已放弃/fusion_20261208/REPORT.md)。

## 代码结构

| 目录 | 内容 |
| --- | --- |
| `generation/` | 场景证据、29 类照明风格、逐图 Prompt 规划、61,984 条冻结配方和 Qwen 后端适配 |
| `audit/` | DINO-only 固定规则审核、控制验证与训练名单构建 |
| `reproduction/` | 冻结教师特征、白天学生蒸馏、夜间适配、缓存与评测 |
| `src/` | BoQ 与 DINOv2 骨干，保留上游许可 |
| `configs/` | 两个学生的配置、1∶8教师配置、条件退化参数和评测协议 |
| `results/` | 已有评测及[实验索引](results/EXPERIMENTS.md) |
| `paper/` | [中文论文草稿](paper/中文论文草稿.md)，待补结果保持空缺 |
| `已放弃/` | 已停止方向的结果、配置身份与清理记录 |

图片和模型权重保存在本机外部目录；`runs/` 保存需要继续使用的模型、缓存与冻结数据划分，不随代码发布。
WORKSPACE、GSVNight 原目录没有改动。提取来源见 [generation/PROVENANCE.json](generation/PROVENANCE.json)。

## SALAD 同条件实验

[配置](configs/salad_matched.json) 为当前 BoQ 方案的 SALAD 对照。纯白天教师直接使用官方 `dino_salad.ckpt`（8448 维），不重新训练。1∶8 对照从该权重初始化，使用相同筛后名单、真实地点池和条件退化训练 10 轮；生成∶真实为 1∶8，每轮 27,784 张生成图、222,272 张真实图，DINOv2 最后两层和聚合器可训练。

两个学生分别采用 EfficientViT-B2、MobileViTv2-1.0，并接 SALAD 聚合器。CNN 特征图的平均池化提供全局 token；输出保持 64×128+256=8448 维。学生先做 15 轮白天蒸馏初始化，再做 10 轮固定 0.7 夜间蒸馏，夜间和白天回放损失各占 0.5。学生的教师始终为原始纯白天 SALAD，1∶8 新教师只作独立对照。本次不做权重搜索、退化开关和回放消融。

SALAD 聚合器调用 [官方实现](https://github.com/serizba/salad)，本机依赖目录为 `third_party/comparison/SALAD`，源码遵循其 GPL-3.0 许可。SALAD 与 BoQ 的描述符、质心和方差使用独立缓存；只复用冻结图像索引和当前 54,632 对训练名单，保留其中的 unknown。训练及评测均显式记录聚合器身份，拒绝跨空间混用。

```bash
python -m reproduction.salad_experiment prepare --config configs/salad_matched.json
python -m reproduction.salad_checks --root runs/salad_matched_20261209
python -m reproduction.salad_experiment queue --root runs/salad_matched_20261209
```

实际 GPU 检查与正式队列通过 Trainroom 托管。检查使用隔离权重、真实图像与完整形状的内存测试数据，不产生正式 Recall；全部通过后才允许启动队列。最优和末轮均测当前八项夜间协议，汇总写入 `runs/salad_matched_20261209/comparison.json`。预训练、未适应的模型只评测一个固定 checkpoint。SALAD 训练/蒸馏评测沿用 BoQ 的 Tensor bicubic 预处理，不能与外部 SALAD 对比行的 PIL bilinear 结果混为同一记录。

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

## 2. 复现固定0.7学生

使用 [白天配置](configs/mobilevitv2/day.json) 和 [夜间配置](configs/mobilevitv2/night.json)，按本机布局调整数据、权重与DINO源码路径。默认输出位于 runs/reproduce_mobilevitv2/。

EfficientViT-B2使用同一套训练代码，对应[白天配置](configs/efficientvit_b2/day.json)和[夜间配置](configs/efficientvit_b2/night.json)，默认输出位于runs/reproduce_efficientvit_b2/。两个模型的骨干名称和特征层分别由`student_name`与`student_feature_index`指定，不能互换初始权重。

教师文件SHA256为 d72ee0ce899e2790be6cf6d1d57f75dfad0c76475bd2198e6dc0c3f0221b3583。学生骨干为 timm 的 mobilevitv2_100.cvnets_in1k，学生BoQ配置输出12,288维。[权重来源](THIRD_PARTY_NOTICES.md)

训练快照核对源图、发布夜图与GSV地点身份。发布包迁移时应保留source.jpg链接的有效指向。白天阶段的评测需要MSLS-val、Pitts250k、Tokyo247、Nordland、AmsterTime对应图像和元数据。

从项目根目录逐阶段运行，前一阶段完成后执行下一条。训练和评测通过Trainroom提交。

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
    python -m audit select --config "$NIGHT" --scores audit/scores.jsonl.gz --output-dir "$RUN/drop_reject"
    python -m reproduction student --config "$RUN/drop_reject/night.json" --stage train --execute -- --skip-final-evaluation

筛选入口生成固定夜间教师权重0.7的配置，10轮共17,080步。训练入口核对固定权重与当前参数。新实验使用新的输出目录。[审核及评分重建](audit/README.md)

## 3. 评测最优与末轮

SVOX train-night的641张开发查询按R@1选择最优。八项夜间协议使用冻结白天教师编码图库、学生编码查询，报告R@1/5/10、模型哈希和协议身份。

    "$ASYMVPR_PYTHON" -m reproduction.conditional_chain_eval --root "$RUN/drop_reject"

八项协议为Tokyo105、SVOX test-night、RobotCar Seasons夜晚/雨夜、Gardens Point夜到右侧/左侧白天、MSLS test/val夜到白天。协议来源见 [configs/evaluation_sources](configs/evaluation_sources)。跨机器布局可通过配置设置evaluation_dataset_root、evaluation_metadata_root、robotcar_root。

本机选中的现成模型位于 runs/mobilevitv2_fixed_weight_dino_v2/weight_070/，保留第8轮最优、第10轮末轮及原始训练收据。重新读取其评测缓存时运行：

    "$ASYMVPR_PYTHON" -m reproduction.conditional_chain_eval --root runs/mobilevitv2_fixed_weight_dino_v2/weight_070

其八集等权平均R@1为83.01%（开发集最优）与83.01%（末轮）。逐集结果及模型身份见 [选用模型记录](results/mobilevitv2_fixed_070_night.json)。完整权重消融结果已存入[结果归档](已放弃/fusion_20261208/weight_comparison.md)。

## 4. 1∶8条件退化教师对照

[teacher_1to8.json](configs/teacher_1to8.json) 保留选用的教师对照配方。每轮27,784张次夜图、222,272张次白天图，10轮共4,890步，按SVOX夜间开发集选模。两个学生的图库教师继续采用纯白天DINOv2-BoQ。

    python -m reproduction.teacher_train --selection-config runs/reproduce_mobilevitv2/drop_reject/night.json --preflight

训练依赖见 requirements-training.txt。该对照以模型自身编码查询和图库，结果单独记录。

## 5. 当前三模型重训

2026-12-08提交的独立重训位于`runs/retrain_filtered_fixed070_20261208/`。同一份DINO-only筛选名单包含54,632对训练图，保留unknown、排除reject；两位学生从各自白天蒸馏权重开始夜间训练，教师1∶8对照从历史白天DINOv2-BoQ初始化，均使用条件退化。

学生继续使用纯白天教师，完整方案的两个损失各0.5。`request.json`保存本次设置，`pipeline_state.json`记录实际任务ID和阶段；进行中的实验不提供最终分数。

本次扩展为统一16阶段队列：两个学生的白天初始夜间基线、1∶8教师训练与评测、两个学生各三组训练与评测。每个学生的三组为完整方案、`gsv_camera="none"`关闭额外退化、`replay_loss_enabled=false`关闭白天回放损失，均固定夜间教师目标权重0.7、相同筛选成员与17,080步预算。无回放损失组仍保留32夜+32昼的前向与BatchNorm输入，夜间项系数仍为0.5，其结果不代表完全没有白天输入。

白天初始模型只做评测，不重新训练：

    "$ASYMVPR_PYTHON" -m reproduction.conditional_chain_eval baseline --root "$RUN/drop_reject"

该命令直接读取`init_checkpoint`，结果写入`baseline_transfer/summary.json`。统一队列在`checks/`中的CPU测试、真实首批/尾批与断点检查、评测检查均通过后才能启动。`comparison.md`和`comparison.json`自动汇总基线、完整方案与两组消融的逐集和八协议平均R@1/5/10，教师自身图库结果单独报告。

### BoQ 教师共享退化与关闭回放损失

联合组从各自筛选后的 `night.json` 派生配置，为每位学生指定独立的 `output_dir`，设置 `shared_night_input=true` 和 `replay_loss_enabled=false`。沿用条件退化、固定夜间教师权重 0.7 和 10 轮训练预算。主线配置默认关闭输入共享。

冻结教师在线编码学生收到的同一批退化夜图。源白天特征和图库仍来自干净图。每批保留 32 张夜图和 32 张白天回放图，白天图参与学生前向和 BatchNorm 统计。总损失为夜图损失的 0.5 倍，日志中的 `replay_asym` 仅为诊断值，`replay_contribution` 为 0。

本机结果见 `runs/boq_shared_no_replay_20261213/comparison.md`。两个学生均按 SVOX 开发集选轮，分别测试入选轮和第 10 轮。对照包括完整方案、仅共享退化、仅关闭回放损失。

### MobileViTv2-BoQ 输入、退化与教师目标消融

六组都从同一白天学生出发，在筛后 54,632 对样本上再训练 10 轮。每批主分支和白天回放各 32 张，损失各占 0.5。A、B 使用配对记录中对应的白天源图，B 的条件退化沿用同一配对的随机种子。回放图和教师输入始终干净。A 也有 17,080 步更新，白天初始模型的零步基线单独报告。

从筛选后的 `night.json` 派生各组配置，分别保存为 `<组目录>/night.json`，将 `output_dir` 设为独立的 `<组目录>/night/train`。其他训练参数、名单与初始化不变。

| 组别 | `source_target_input` | `gsv_camera` | `fixed_night_teacher_weight` |
| --- | --- | --- | ---: |
| A | `source_day` | `none` | 0 |
| B | `source_day` | `conditional` | 0 |
| C | `synthetic_night` | `none` | 0 |
| D | `synthetic_night` | `conditional` | 0 |
| E | 省略该字段 | `none` | 0.7 |
| F | 省略该字段 | `conditional` | 0.7 |

A–D 只用源白天教师特征监督主分支。E、F 输入合成夜图，使用固定融合目标。训练日志沿用 `night_asym` 表示主分支损失，A、B 的该项来自白天源图。每组按第 2 节的训练命令和第 3 节的评测命令执行，将配置与评测根目录换为对应组的路径。本机汇总位于 `runs/mobilevitv2_input_ablation_20261212/comparison.md`，其中 D 复用固定权重 0 的历史结果，E、F 复用筛选后重训结果。

## 验证与历史结果

    OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 "$ASYMVPR_PYTHON" -m pytest -q tests

实验索引见 [results/EXPERIMENTS.md](results/EXPERIMENTS.md)，清理约定见 [维护说明](docs/PROJECT_MAINTENANCE.md)。原论文白天轻量学生结果见 [基线报告](results/REPORT.md)。历史自适应、固定权重扫描及旧名单模型的结果见 [已放弃](已放弃/README.md)。
