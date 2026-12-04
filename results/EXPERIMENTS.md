# 实验与论文证据索引

2026-12-05 更新。下表对应已有本机产物，不表示本次重新训练或评测。

| 内容 | 数据/协议 | 结果位置与状态 |
| --- | --- | --- |
| MobileViTv2-1.0 全量夜间蒸馏 | 58,885 对训练，昼/夜权重各 0.5 | [八项夜间测试的最优与末轮结果](mobilevitv2_unfiltered_night.json) |
| MobileViTv2-1.0 去 reject | 53,702 对训练，保留 unknown，16,790 步 | [训练配置生成方法及审核证据](../audit/README.md) |
| 原始轻量 AsymVPR 复现 | 12,288 维；529,506 张 GSV 白天图 | [REPORT.md](REPORT.md)、[evaluation/summary.json](evaluation/summary.json)；已完成 |
| 历史夜间学生及相机对照 | 30,579 对；29,050 train / 1,529 holdout | [RETAINED_RESULTS.md](RETAINED_RESULTS.md)、[夜间补测](night_backfill_v2/REPORT.md)；已弃用，仅供历史追溯 |
| 旧可用子集高光保护与新七项 | 29,560 对；28,091 train / 1,469 holdout | 已停止并弃用，见[旧子集归档](../已放弃/camera_subset_29560/REPORT.md) |
| 61,984 对输入快照 | 58,885 train / 3,099 holdout | `runs/boq_b2_gsv_night_final/inputs/summary.json`；已冻结，不按历史审核分数筛选 |
| 新版轻量学生 A/B/C | 新版数据；无退化/原退化/调整退化 | `runs/gsv_night_comparison/`、`runs/gsv_night_transfer/`；保留模型及已有结果 |
| 本地官方源码 BoQ 教师 | 8,192 维、224 训练、322 验证 | `runs/boq_dinob_official_real_memory_v2/real/`；已完成，历史差异见 [BoQ 审计](../docs/BOQ_RESULT_AUDIT.md) |
| checkpoint 比例探索 | 生成:真实=1:1…1:10；夜间均值选模 | [旧比例探索归档](../已放弃/teacher_selection/REPORT.md)，1∶8 复用不筛选组，其他比例部分评测未完成 |
| 不筛选与全生成基线 | 官方 checkpoint 继续训练 | 1∶8 在 `runs/boq_checkpoint_quality_unfiltered_v1/`；全生成实验见[归档](../已放弃/teacher_selection/REPORT.md) |
| 旧 P64 比例对照 | 旧独立协议 | [旧 P64 归档](../已放弃/teacher_selection/REPORT.md) |
| 新教师→8,192维轻量学生 | 本次整理的完整代码链路 | `configs/student_day_8192.json`、`configs/student_night_8192.json`；未训练，无新分数 |
| 已停止探索 | 筛选、增强搜索、同容量 C、排名约束等 | [已放弃索引](../已放弃/README.md)；只保留结果与必要身份 |

新版论文主表应分别绑定教师、学生、数据版本、初始化、预算和选模协议。
历史夜间数据与新版数据、8,192 与 12,288 维、同容量蒸馏与轻量学生蒸馏分别报告。
比例探索已经用部分夜间集合选模，这些集合不能再作为该探索的独立盲测。
