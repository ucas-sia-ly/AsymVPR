# AsymVPR：夜景生成、教师训练与轻量学生蒸馏

本项目汇总 WORKSPACE 的夜景数据构建方法、GSVNight 的最终配方复现，以及 AsymVPR 的训练与检索评测。
研究链条是：**真实街景 → 场景条件夜景生成 → BoQ 教师训练 → EfficientViT-B2-BoQ 学生蒸馏**。
生成数据对教师和学生的作用分别验证，不预设生成教师一定更好。

## 代码结构

| 目录 | 内容 |
| --- | --- |
| `generation/` | 场景证据、29 类照明风格、逐图 Prompt 规划、61,984 条冻结配方和 Qwen 后端适配 |
| `reproduction/` | 教师训练、白天学生蒸馏、夜间适配、缓存与评测 |
| `src/` | BoQ 与 DINOv2 骨干，保留上游许可 |
| `configs/` | 主流程配置与保留的历史学生配置 |
| `results/` | 已有评测及[实验索引](results/EXPERIMENTS.md) |
| `paper/` | [中文论文草稿](paper/中文论文草稿.md)，待补结果保持空缺 |
| `已放弃/` | 已停止方向的结果、配置身份与清理记录，无旧源码副本 |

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

## 2. 教师训练

[teacher.json](configs/teacher.json) 沿用 BoQ 官方源码默认配方：DINOv2-B、512 投影通道、8,192 维描述子，128 地点×4 张不同视图，Multi-Similarity loss/miner、40 epochs、16-mixed。
从同一 DINO 预训练和随机 BoQ 头分别训练纯真实、真实:生成=8:1、4:1；按 MSLS-val R@1 选模。

```bash
python -m reproduction teacher --config configs/teacher.json --ratio real
# 单独检查实际采样预算；CPU 元数据操作，不启动训练
$ASYMVPR_PYTHON -m reproduction.train_dino_gsv_mixed --config configs/teacher.json --ratio 8:1 --preflight
```

训练时使用统一入口并加 `--execute`，三组逐次独立执行。输出位于 `runs/teacher_v1/{real,8to1,4to1}`。
这里对齐的是官方源码配方；已发布 12,288 维权重与它的架构、训练尺寸不同，不能混称相同协议。
如比较同一个完整教师继续训练的纯真实/混合两组，可在各自新配置中设置相同的 `init_checkpoint`；严格加载同架构权重，并将其哈希绑定到实验。初始化权重与恢复完整优化器状态是不同操作。

## 3. 教师蒸馏学生

新教师可直接接入 [student_day_8192.json](configs/student_day_8192.json) 和 [student_night_8192.json](configs/student_night_8192.json)。默认示例选择纯真实教师；比较另一教师时，为两份学生配置同时修改教师路径、输出和缓存路径。

1. 教师训练完成，得到 `runs/teacher_v1/real/best.pt`。
2. 白天蒸馏先建立该教师的 GSV 描述子、地点均值与方差，再训练兼容学生。
3. 对白天学生完成固定五集评测，生成该教师空间的图库和初始结果。
4. 使用精确源图配对进行夜间适配，保留真实白天回放；完成后与同一白天学生比较。

以下均只展示计划，正式执行各阶段时加 `--execute`：

```bash
python -m reproduction baseline --config configs/student_day_8192.json --stage all
python -m reproduction evaluate --config configs/student_day_8192.json \
  --checkpoint runs/student_day_8192_v1/train/best.pt --dataset all \
  --cache-dir runs/student_day_8192_v1/evaluation_cache \
  --output-dir runs/student_day_8192_v1/evaluation
python -m reproduction student --config configs/student_night_8192.json --stage all
```

8,192 维链路已完成代码和 CPU 回归验证，尚未执行这套新学生训练。切换教师须重建学生初始化、教师特征、地点统计和图库，不能复用另一教师的缓存。
历史 12,288 维白天学生配置为 [boq_b2.json](configs/boq_b2.json)，新版数据夜间适配为 [boq_b2_gsv_night_final.json](configs/boq_b2_gsv_night_final.json)。历史配置保留身份，不用于覆盖旧运行。

## 结果与验证

原论文独立复现的 12,288 维学生 MSLS-val R@1 为 **92.1622%**；旧版 30,579 对夜图的日夜混合与相机退化结果见[保留结果](results/RETAINED_RESULTS.md)。这些历史结果不填入新版 61,984 对论文主表。

当前比例探索已按要求停止：1:9 记录至 4,890 步，但第十轮评测未完成；1:10 未启动。结果与模型继续保留，旧一次性调度/恢复脚本已删除，不能按旧命令恢复。详见[实验索引](results/EXPERIMENTS.md)。

```bash
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 \
  $ASYMVPR_PYTHON -B -m pytest -q tests
```

清理范围、保留内容和旧实验恢复边界见[维护说明](docs/PROJECT_MAINTENANCE.md)。BoQ 代码归属见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
