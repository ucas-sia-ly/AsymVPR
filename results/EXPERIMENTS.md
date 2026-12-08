# 当前实验结果索引

2026-12-08 更新。

| 内容 | 数据身份与结果 |
| --- | --- |
| 选用的MobileViTv2固定0.7学生 | 54,632对当前DINO-only名单；[八项夜间结果与模型身份](mobilevitv2_fixed_070_night.json) |
| 纯白天轻量基线 | [REPORT.md](REPORT.md)、[评测结果](evaluation/summary.json) |
| 1∶8条件退化教师对照 | runs/conditional_teacher_1to8/ 和 runs/conditional_teacher_1to8_drop_reject/ 中保留模型与各自评测记录 |
| 当前筛选名单的重训与消融 | runs/retrain_filtered_fixed070_20261208/；1∶8教师、两个学生各完整/无退化/无回放损失三组，各10轮；另评测两个白天初始夜间基线。统一16阶段队列，comparison.md/json汇总结果，最优与末轮均测八项夜间协议 |
| 固定权重与自适应融合历史实验 | [融合方案归档](../已放弃/fusion_20261208/REPORT.md) |
| 旧审核方向及其他已放弃实验 | [已放弃索引](../已放弃/README.md) |

选用学生以纯白天DINOv2-BoQ编码图库、MobileViTv2编码查询。1∶8教师对照以该教师自身编码图库和查询，分别报告。当前审核规则见 [审核说明](../audit/README.md)。
