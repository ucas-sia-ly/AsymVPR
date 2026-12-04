# 实验与论文证据索引

2026-12-01 整理。下表对应已有本机产物，不表示本次重新训练或评测。

| 内容 | 数据/协议 | 结果位置与状态 |
| --- | --- | --- |
| 原始轻量 AsymVPR 复现 | 12,288 维；529,506 张 GSV 白天图 | [REPORT.md](REPORT.md)、[evaluation/summary.json](evaluation/summary.json)；已完成 |
| 历史夜间学生及相机对照 | 30,579 对；29,050 train / 1,529 holdout | [RETAINED_RESULTS.md](RETAINED_RESULTS.md)、[夜间补测](night_backfill_v2/REPORT.md)；已弃用，仅供历史追溯 |
| 旧可用子集高光保护与新七项 | 29,560 对；28,091 train / 1,469 holdout | 已停止并弃用，见 `runs/camera_guard_pair/`、`runs/camera_seven/` |
| 61,984 对输入快照 | 58,885 train / 3,099 holdout | `runs/boq_b2_gsv_night_final/inputs/summary.json`；已冻结，不按历史审核分数筛选 |
| 新版轻量学生 A/B/C | 新版数据；无退化/原退化/调整退化 | `runs/gsv_night_comparison/`、`runs/gsv_night_transfer/`；保留模型及已有结果 |
| 本地官方源码 BoQ 教师 | 8,192 维、224 训练、322 验证 | `runs/boq_dinob_official_real_memory_v2/real/`；已完成，历史差异见 [BoQ 审计](../docs/BOQ_RESULT_AUDIT.md) |
| checkpoint 比例探索 | 生成:真实=1:1…1:10；夜间均值选模 | `runs/boq_checkpoint_ratios_v1/REPORT.md`；已停止，部分评测不完整；1:8复用不筛选组 |
| 不筛选与全生成基线 | 官方 checkpoint 继续训练 | `runs/boq_checkpoint_quality_unfiltered_v1/`、`runs/boq_checkpoint_night_only_v1/`；模型和结果保留 |
| 旧 P64 比例对照 | 旧独立协议 | `runs/boq_ratio_ablation_v1/`；保留，不与P128直接混表 |
| 新教师→8,192维轻量学生 | 本次整理的完整代码链路 | `configs/student_day_8192.json`、`configs/student_night_8192.json`；未训练，无新分数 |
| 已停止探索 | 筛选、增强搜索、同容量 C、排名约束等 | [已放弃索引](../已放弃/README.md)；只保留结果与必要身份 |

新版论文主表应分别绑定教师、学生、数据版本、初始化、预算和选模协议。
历史夜间数据与新版数据、8,192 与 12,288 维、同容量蒸馏与轻量学生蒸馏分别报告。
比例探索已经用部分夜间集合选模，这些集合不能再作为该探索的独立盲测。
