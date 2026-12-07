# 当前实验结果索引

2026-12-07 更新。

| 内容 | 数据身份与结果 |
| --- | --- |
| MobileViTv2 去 reject 学生 | 53,702 对历史筛选名单；[八项夜间结果](mobilevitv2_drop_reject_night.json) |
| MobileViTv2 未筛选学生对照 | 58,885 对；[八项夜间结果](mobilevitv2_unfiltered_night.json) |
| EfficientViT-B2 去 reject 学生 | runs/efficientvit_b2_drop_reject/student_transfer/summary.json |
| 自适应目标融合消融 | 同一历史筛选名单；runs/mobilevitv2_target_ablation/comparison.md |
| 1∶8 未筛选条件退化教师 | runs/conditional_teacher_1to8/teacher_transfer/summary.json；末轮为 teacher_last_night/summary.json |
| 1∶8 筛选条件退化教师 | runs/conditional_teacher_1to8_drop_reject/teacher_transfer/summary.json |
| 纯白天轻量基线 | [REPORT.md](REPORT.md)、[评测结果](evaluation/summary.json) |
| 已放弃实验 | [结果归档](../已放弃/cleanup_20261207/REPORT.md)、[旧审核结果](../已放弃/obsolete_audit_20261207/REPORT.md) |

当前审核代码已经采用 DINO-only v2。以上 53,702 对名单来源于旧联合审核，二者的版本和结果身份见 [审核说明](../audit/README.md)。当前规则的全量筛选数尚待评分完成后确定。
