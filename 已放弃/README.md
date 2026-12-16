# 已放弃实验结果

2026-12-12 更新。这里保留历史结果和核验所需信息。单独保留的模型权重见对应报告。

| 方向 | 保留内容 |
| --- | --- |
| [DINO-Mix 与 EfficientViT-B2-Mix](mix_matched_20261212/REPORT.md) | 白天教师、80 轮监督对照、白天蒸馏的逐轮验证及已有测试。仅教师和监督对照保留权重 |
| [教师与学生共享退化夜图](teacher_input_20261210/REPORT.md) | MobileViTv2、EfficientViT-B2 最优/末轮的八项 Recall、干净教师对照、协议及模型身份；本机保留逐查询命中与Top-10排名，专用代码和运行产物已删除 |
| [相机退化与增强筛选](camera_augmentation/REPORT.md) | 汇总原报告、319 条结果与必要配置/身份；不属于当前轻量学生主实验 |
| [生成图质量筛选](quality_filtering/README.md) | 三组历史报告、最终指标、配对检验；没有一致且明显的筛选增量 |
| [跨真实观测排名](cross_observation_margin/REPORT.md) | 最终结果、统计和来源身份 |
| [配对偏移](paired_shift/REPORT.md) | 最终结果和来源身份 |
| [昼夜混淆与硬负样本](night_confusion/REPORT.md) | 历史对照与补评测结果 |
| [早期非官方教师配方](legacy_teacher_recipe/REPORT.md) | 90图批次、3轮短程比例探索；保留开发集结果与配置身份 |
| [旧夜间专用方向](night_only/REPORT.md) | 历史结果；与保留的全生成教师基线不同 |

每个目录的 `results.json` 保存已有指标，`evidence.json` 保存配置与身份。历史配置中的旧路径和哈希用于解释结果，不提供重跑承诺；不保留旧源码副本。
Git 仅收录这些紧凑结果及必要报告，本机的详细维护清单仍在 `cleanup_20261201/`；本次运行产物实际释放约 185.33 GiB，见 [清理汇总](cleanup_20261201/summary.json)。

纯真实、不筛选、全生成与比例模型继续留在主项目 `runs/`。已停止的比例队列结果没有被归为已放弃，也没有冒充完成。旧 P64 对照推理权重继续保存在 `checkpoints/p64_reference_controls/`。
全量未筛选成员表与 SF-XL 协议已独立保存至 `runs/shared/`，原三个兼容软链接已移除。

## 2026-12-05 归档

- [旧 1∶1、1∶8 教师独立学生](retired_student_teachers/REPORT.md)
- [29,560 对子集退化实验](camera_subset_29560/REPORT.md)
- [旧教师比例搜索、4∶1 训练与纯生成夜图实验](teacher_selection/REPORT.md)

最新清理见 [2026-12-07 结果归档](cleanup_20261207/REPORT.md)。旧联合审核结果及名单身份见 [旧审核归档](obsolete_audit_20261207/REPORT.md)。归档里的旧权重、优化器、特征缓存和源码副本已清除。

2026-12-08 选定固定夜间教师权重0.7。自适应融合及其余权重的结果见 [融合方案归档](fusion_20261208/REPORT.md)，相应代码、运行文件和废弃模型已清理。

旧B/C逐项去除与外层夜间损失β比例消融的清理见 [算子与损失权重归档](ablation_20261208/REPORT.md)。只保留历史指标及身份，旧入口和运行产物已清除；当前两支损失固定各0.5。
