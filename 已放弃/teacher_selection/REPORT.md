# DINOv2-BoQ 教师实验结果快照

归档覆盖历史比例、质量筛选、对照与相关蒸馏实验，包括用于比较的保留模型结果。记录保留原始路径和 JSON 内容。

| 原实验目录 | JSON 记录数 |
|---|---:|
| boq_checkpoint_night_only_v1 | 81 |
| boq_checkpoint_quality_unfiltered_v1 | 59 |
| boq_checkpoint_ratios_v1 | 264 |
| boq_dinob_gsv_night_clean | 9 |
| boq_dinob_gsv_night_degraded | 9 |
| boq_dinob_gsv_ratio_full10 | 24 |
| boq_dinob_official_ratios_v1 | 2 |
| boq_dinob_official_real_memory_v2 | 43 |
| boq_generated_only_v1 | 8 |
| boq_no_degradation_control_v1 | 20 |
| boq_official_checkpoint_quality_plan_v3 | 4 |
| boq_official_quality_ablation_v1 | 57 |
| boq_official_quality_nightmean_v2 | 101 |
| boq_ratio_ablation_v1 | 130 |
| boq_real_vs_generated_day_v1 | 83 |
| conditional_teacher_1to4 | 3 |
| conditional_teacher_1to8 | 116 |
| ratio_1to8_epoch04_night_backfill_v1 | 13 |
| student_ratio_teachers_nightselect_v2 | 21 |
| student_ratio_teachers_v1 | 53 |

2026-12-05 将以下已退役运行的本机文件迁入本目录的 `runs/`，与上表中的 JSON 快照对应。两组比例搜索的 1∶8 均复用其他运行保存的模型。

- `boq_checkpoint_ratios_v1`
- `boq_ratio_ablation_v1`
- `boq_dinob_gsv_ratio_full10`
- `boq_checkpoint_night_only_v1`
- `boq_generated_only_v1`
