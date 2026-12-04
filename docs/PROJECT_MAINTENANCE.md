# 项目整理记录

2026-12-01，按用户要求，以 AsymVPR 汇总夜景生成、教师训练和轻量学生蒸馏，并精简已放弃方向。

## 主流程

- `generation/planning.py`：从 WORKSPACE 提取的后期场景证据、风格选择和 Prompt 规则；消费已保存的 VLM JSON，不加载模型。
- `generation/night.py`：从 GSVNight 提取的冻结配方重放、校验和导出。
- `reproduction/train_dino_gsv_mixed.py`：官方 BoQ 教师训练；配置 `configs/teacher.json`。
- `reproduction/run.py`：冻结教师的白天学生蒸馏及特征/地理统计准备。
- `reproduction/night_train.py`：生成夜图与真实回放，源白天/夜间教师融合目标。
- `reproduction/evaluate.py`：同一教师图库与学生查询的固定评测。
- `python -m reproduction`：统一查看、计划和 Trainroom 提交；默认不启动任务。

保留旧混合相机和 GSV 相机策略以读取、评测已有学生模型；删除增强概率搜索、逐项去除和同容量 C 蒸馏专用入口。

## 教师与学生空间

`GalleryBoQ` 按配置构建 BoQ，支持官方发布的原始 state_dict 和本项目教师训练导出的 `best.pt`。
8,192 维 / 512 通道和 12,288 维 / 384 通道分别校验，严格加载权重。完整教师被冻结。

新链路模板为 `teacher.json` → `student_day_8192.json` → 白天学生五集评测 → `student_night_8192.json`。
夜间最终评测通过 `initial_evaluation_summary` / `initial_evaluation_cache` 指定同一白天学生的结果和图库，不再强制使用历史 12,288 维结果。
学生提取沿用 AsymVPR 的 float tensor resize 预处理；教师自身官方训练验证使用 uint8 resize。两阶段成绩不能不加区分地混用，学生的教师图库均重新提取。

本次没有重新训练、提取特征或执行真实数据集推理。新链路仅通过 CPU 回归，不能据此声称取得新的 Recall 或训练提速。

## 删除与保留

删除 58 个实验专用 Python 模块、13 个对应测试、旧筛选/退化配置和启动说明；没有保存旧源码压缩包。
旧结果在 `已放弃/` 中按方向保留一份报告、最终指标、配置/身份，清除旧权重、优化器、特征缓存、重复日志和中间预测。
代码文件删除前的 SHA256 与大小见 [source_cleanup_20261201.json](source_cleanup_20261201.json)。

本机运行产物实际释放约 185.33 GiB；明细在 `已放弃/cleanup_20261201/summary.json`。
原始图片、冻结训练/验证清单、主学生三模型、新版 A/B/C、纯真实、不筛选、全生成和比例模型保留。
WORKSPACE 与 GSVNight 原目录未变。
看板中通过配置/输出路径精确关联到已删除探索目录的 48 条记录已移入回收站，未永久删除；比例与保留基线的记录仍在。操作证据在 `已放弃/cleanup_20261201/trainroom_cleanup.json`。

训练父任务 `5a4bad9aeeec` 与比例 1:9 子任务 `549f2be0f6fb` 已通过 Trainroom 停止。
比例 1:9 虽记录至 4,890 步，但最后验证未完；1:10 尚未启动。停止收据在 `runs/boq_checkpoint_ratios_v1/STOPPED_FOR_REFACTOR.json`。
代码整理改变了源文件身份；保留模型供推理与结果核查，不承诺原实验的原位续训。新实验使用新的输出与缓存，主入口的 `--resume` 仅用于本版代码下、配置及来源一致的运行。

## 历史依赖

`artifacts/gallery_cache` 仍链接至 `../Bag-of-Queries/logs/asym_boq_b2/cache`，历史 12,288 维学生依赖它。移动原目录前必须迁移真实文件。
`runs/shared/` 保留全量未筛选成员表和 SF-XL 协议，已脱离旧筛选归档的兼容软链接。
历史文档中的旧路径和 SHA 属于当时版本；当前入口以 README 为准。

## 验证

217 项 CPU 回归全部通过；另对完整本机元数据检查 8:1 配额：62,514 地点、489 steps/epoch、40 轮共 19,560 步，每轮 27,784 个生成视图。没有加载 GPU 模型或启动训练。静态导入、主要文档链接及 `git diff --check` 通过，记录见 [verification_20261201.json](verification_20261201.json)。

## 2026-12-05 更新

当前 MobileViTv2 复现步骤、完整审核和独立夜间评测见[项目首页](../README.md)。上文 2026-12-01 的路径记录使用当时布局。旧教师比例搜索、两个旧学生队列和 29,560 对相机实验已迁入[已放弃](../已放弃/README.md)，各归档报告列出对应的本机目录。
