# 2026-12-08 教师目标方案选择

当前主线选择固定融合，夜间教师占0.7，源白天教师占0.3，融合后归一化。夜图蒸馏与白天回放两项损失各占0.5。

本目录仅保存自适应目标融合、固定权重消融及相关旧学生实验的运行结果与来源身份。原执行配置、选模过程、各轮指标汇总于 historical_results.jsonl.gz，每行记录 original_path 与 result。查询级命中与排名结果位于 query_results/。清理路径清单见 [results.json](results.json)。

八个固定权重在同一54,632对DINO-only v2名单上完成。完整对比为 [weight_comparison.md](weight_comparison.md)，包含最优和末轮的八项夜间 R@1/5/10。旧53,702对名单上的A/B/C/D结果为 [adaptive_comparison.md](adaptive_comparison.md)，两批名单分别记录。

旧自适应门控、相关参数、消融生成与汇总入口、运行脚本及源码副本已从主线删除。已放弃模型与优化器、特征缓存已清理。选中的0.7最优与末轮模型继续保存在项目runs中。

当前模型结果见 [选用模型记录](../../results/mobilevitv2_fixed_070_night.json)。
