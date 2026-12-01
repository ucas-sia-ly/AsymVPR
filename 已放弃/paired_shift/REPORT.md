# 历史结果归档

2026-12-01 精简：保留结果和必要身份；旧逐步日志、预测和运行记录已删除。原文中的路径仅作历史来源。

## runs/paired/NIGHT_REPORT.md

# AsymVPR 夜间继续训练报告

选中 epoch 7；adapted=True。选模依据为 SVOX 真实夜间开发集 R@1，MSLS R@1 相对初始下降不超过 1 个百分点。

SVOX 开发集 R@1：80.499% → 89.392%（+8.892 pp）。它是同城、同相机的目标域开发集，不是未见域测试。

| 固定数据集 | 初始 R@1 (%) | 最终 R@1 (%) | Δ (pp) | 初始 R@5 (%) | 最终 R@5 (%) |
|---|---:|---:|---:|---:|---:|
| msls | 92.162 | 91.757 | -0.405 | 96.216 | 96.081 |
| pitts250k | 94.795 | 94.795 | +0.000 | 98.297 | 98.285 |
| tokyo247 | 91.746 | 93.651 | +1.905 | 96.190 | 96.825 |
| nordland | 78.514 | 79.746 | +1.232 | 88.913 | 89.928 |
| amstertime | 47.604 | 49.228 | +1.625 | 69.293 | 71.162 |

Tokyo24/7 主表为完整 315 张混合时段查询。
可靠 CSV 时间标签识别出 105 张夜间查询。复用完整图库与既有 top-10，按官方 MAT 坐标派生的夜间 R@1：83.810% → 88.571%（+4.762 pp）；修好 6，改坏 1。这项固定最终诊断没有参与选模。

生成图保留原始 pending_verification 状态。来源 SHA、完整解码、配对和去重检查不构成生成内容的语义审核；冻结教师日夜一致性权重也不是质量通过证明。合成验证只留出了新增夜间增强，初始模型已见过其白天地点。

所有固定测试使用同一 BoQ 教师图库；只重新提取选中学生的查询。评测为 FP32、禁用 TF32、精确内积检索；Nordland、Tokyo 等协议与初始评测保持一致。

Best SHA256：`d0c42d145accc8548b51855e0552e318f56acd280e8440cb94478b89577b3704`。冻结夜图清单 SHA256：`5bad1c9e167aba58c0ab177f494902785cb30f1a999c13743e327cfcf63f31cb`。

训练配置：

```json
{
  "gsv_root": "/home/admin123/github/WORKSPACE/dataset/gsv-cities",
  "msls_root": "/home/admin123/github/datasets/msls_val",
  "cache_dir": "/home/admin123/github/AsymVPR/runs/boq_b2/cache",
  "output_dir": "/home/admin123/github/AsymVPR/runs/boq_b2_paired_shift_v1/paired/train",
  "teacher_weights": "/home/admin123/.cache/torch/hub/checkpoints/dinov2_12288.pth",
  "dino_source": "/home/admin123/.cache/torch/hub/facebookresearch_dinov2_main",
  "student_name": "efficientvit_b2.r224_in1k",
  "image_size": 322,
  "descriptor_dim": 12288,
  "proj_channels": 384,
  "num_queries": 64,
  "num_layers": 2,
  "batch_size": 64,
  "extract_batch_size": 128,
  "epochs": 10,
  "lr": 0.0005,
  "min_lr": 0.0001,
  "weight_decay": 0.01,
  "temperature": 0.05,
  "gamma": 15.0,
  "num_workers": 4,
  "seed": 2026,
  "log_every": 20,
  "save_every": 200,
  "bank_chunk_size": 4096,
  "precision": "float32",
  "experiment": "boq_b2_paired_shift_v1_paired",
  "init_checkpoint": "/home/admin123/github/AsymVPR/checkpoints/boq_b2_best.pt",
  "base_cache": "/home/admin123/github/AsymVPR/artifacts/gallery_cache",
  "night_roots": [
    "/home/admin123/github/WORKSPACE/outputs/night_place_fast_v1",
    "/home/admin123/github/WORKSPACE/outputs/night_cluster_v1"
  ],
  "input_dir": "/home/admin123/github/AsymVPR/runs/boq_b2_night_v1/inputs",
  "night_teacher_cache": "/home/admin123/github/AsymVPR/runs/boq_b2_night_v1/cache/night_teacher.npy",
  "eval_cache_dir": "/home/admin123/github/AsymVPR/runs/boq_b2_night_v1/cache/eval",
  "msls_gallery_cache": "/home/admin123/github/AsymVPR/results/evaluation_cache/msls/gallery.npy",
  "svox_dev_manifest": "/home/admin123/github/WORKSPACE/outputs/qwen_curriculum/state/weather_validation/svox_train_weather.json",
  "svox_root": "/home/admin123/github/datasets/svox",
  "val_fraction": 0.05,
  "snapshot_workers": 4,
  "night_batch_size": 32,
  "replay_batch_size": 32,
  "prefetch_factor": 1,
  "cpu_threads": 6,
  "lr_backbone": 1e-05,
  "lr_aggregator": 5e-05,
  "min_lr_ratio": 0.2,
  "gate_cos_min": 0.2,
  "gate_cos_span": 0.5,
  "max_night_weight": 0.5,
  "max_msls_drop_pp": 1.0,
  "paired_shift_bank_dir": "/home/admin123/github/AsymVPR/runs/boq_b2_paired_shift_v1/cache/paired_shift",
  "query_domain": "mixed",
  "selection_policy": "svox_night_r1_with_msls_guard",
  "night_target": "teacher_daynight_mix",
  "total_optimizer_steps": 9080,
  "train_num_workers": 4,
  "paired_shift": {
    "mode": "paired_low_rank",
    "lambda": 0.001,
    "scale": 1.0,
    "random_seed": 90210
  },
  "paired_shift_calibration": {
    "path": "/home/admin123/github/AsymVPR/runs/boq_b2_paired_shift_v1/calibration/train_probe.json",
    "sha256": "b1192ecafa89fbe3c70673a203c65ab91d79d24a6fea56b41a90ecda5a40526f"
  }
}
```



## runs/comparison/SUITE_REPORT.md

# Paired-shift first-round comparison

Recall@1 (%); parentheses show difference from lambda=0 in percentage points.

| Arm | Epoch | SVOX night dev | msls | pitts250k | tokyo247 | nordland | amstertime | Tokyo105 night |
|---|---|---|---|---|---|---|---|---|
| baseline | 7 | 89.548 (+0.000) | 91.757 (+0.000) | 94.819 (+0.000) | 93.333 (+0.000) | 79.638 (+0.000) | 49.310 (+0.000) | 87.619 (+0.000) |
| paired | 7 | 89.392 (-0.156) | 91.757 (+0.000) | 94.795 (-0.024) | 93.651 (+0.317) | 79.746 (+0.109) | 49.228 (-0.081) | 88.571 (+0.952) |

Single training seed; diagonal/random controls are not part of this first round
SVOX night dev selected checkpoints and is not a final-test estimate
Fixed five benchmarks and Tokyo105 have been used in previous experiments



## runs/baseline/NIGHT_REPORT.md

# AsymVPR 夜间继续训练报告

选中 epoch 7；adapted=True。选模依据为 SVOX 真实夜间开发集 R@1，MSLS R@1 相对初始下降不超过 1 个百分点。

SVOX 开发集 R@1：80.499% → 89.548%（+9.048 pp）。它是同城、同相机的目标域开发集，不是未见域测试。

| 固定数据集 | 初始 R@1 (%) | 最终 R@1 (%) | Δ (pp) | 初始 R@5 (%) | 最终 R@5 (%) |
|---|---:|---:|---:|---:|---:|
| msls | 92.162 | 91.757 | -0.405 | 96.216 | 96.081 |
| pitts250k | 94.795 | 94.819 | +0.024 | 98.297 | 98.261 |
| tokyo247 | 91.746 | 93.333 | +1.587 | 96.190 | 96.825 |
| nordland | 78.514 | 79.638 | +1.123 | 88.913 | 89.819 |
| amstertime | 47.604 | 49.310 | +1.706 | 69.293 | 70.999 |

Tokyo24/7 主表为完整 315 张混合时段查询。
可靠 CSV 时间标签识别出 105 张夜间查询。复用完整图库与既有 top-10，按官方 MAT 坐标派生的夜间 R@1：83.810% → 87.619%（+3.810 pp）；修好 5，改坏 1。这项固定最终诊断没有参与选模。

生成图保留原始 pending_verification 状态。来源 SHA、完整解码、配对和去重检查不构成生成内容的语义审核；冻结教师日夜一致性权重也不是质量通过证明。合成验证只留出了新增夜间增强，初始模型已见过其白天地点。

所有固定测试使用同一 BoQ 教师图库；只重新提取选中学生的查询。评测为 FP32、禁用 TF32、精确内积检索；Nordland、Tokyo 等协议与初始评测保持一致。

Best SHA256：`6f73845ca5d87b44c622a40b6838f8a907eb1b9f3fdf4b044718f799c4f7aec4`。冻结夜图清单 SHA256：`5bad1c9e167aba58c0ab177f494902785cb30f1a999c13743e327cfcf63f31cb`。

训练配置：

```json
{
  "gsv_root": "/home/admin123/github/WORKSPACE/dataset/gsv-cities",
  "msls_root": "/home/admin123/github/datasets/msls_val",
  "cache_dir": "/home/admin123/github/AsymVPR/runs/boq_b2/cache",
  "output_dir": "/home/admin123/github/AsymVPR/runs/boq_b2_paired_shift_v1/baseline/train",
  "teacher_weights": "/home/admin123/.cache/torch/hub/checkpoints/dinov2_12288.pth",
  "dino_source": "/home/admin123/.cache/torch/hub/facebookresearch_dinov2_main",
  "student_name": "efficientvit_b2.r224_in1k",
  "image_size": 322,
  "descriptor_dim": 12288,
  "proj_channels": 384,
  "num_queries": 64,
  "num_layers": 2,
  "batch_size": 64,
  "extract_batch_size": 128,
  "epochs": 10,
  "lr": 0.0005,
  "min_lr": 0.0001,
  "weight_decay": 0.01,
  "temperature": 0.05,
  "gamma": 15.0,
  "num_workers": 4,
  "seed": 2026,
  "log_every": 20,
  "save_every": 200,
  "bank_chunk_size": 4096,
  "precision": "float32",
  "experiment": "boq_b2_paired_shift_v1_baseline",
  "init_checkpoint": "/home/admin123/github/AsymVPR/checkpoints/boq_b2_best.pt",
  "base_cache": "/home/admin123/github/AsymVPR/artifacts/gallery_cache",
  "night_roots": [
    "/home/admin123/github/WORKSPACE/outputs/night_place_fast_v1",
    "/home/admin123/github/WORKSPACE/outputs/night_cluster_v1"
  ],
  "input_dir": "/home/admin123/github/AsymVPR/runs/boq_b2_night_v1/inputs",
  "night_teacher_cache": "/home/admin123/github/AsymVPR/runs/boq_b2_night_v1/cache/night_teacher.npy",
  "eval_cache_dir": "/home/admin123/github/AsymVPR/runs/boq_b2_night_v1/cache/eval",
  "msls_gallery_cache": "/home/admin123/github/AsymVPR/results/evaluation_cache/msls/gallery.npy",
  "svox_dev_manifest": "/home/admin123/github/WORKSPACE/outputs/qwen_curriculum/state/weather_validation/svox_train_weather.json",
  "svox_root": "/home/admin123/github/datasets/svox",
  "val_fraction": 0.05,
  "snapshot_workers": 4,
  "night_batch_size": 32,
  "replay_batch_size": 32,
  "prefetch_factor": 1,
  "cpu_threads": 6,
  "lr_backbone": 1e-05,
  "lr_aggregator": 5e-05,
  "min_lr_ratio": 0.2,
  "gate_cos_min": 0.2,
  "gate_cos_span": 0.5,
  "max_night_weight": 0.5,
  "max_msls_drop_pp": 1.0,
  "paired_shift_bank_dir": "/home/admin123/github/AsymVPR/runs/boq_b2_paired_shift_v1/cache/paired_shift",
  "query_domain": "mixed",
  "selection_policy": "svox_night_r1_with_msls_guard",
  "night_target": "teacher_daynight_mix",
  "total_optimizer_steps": 9080,
  "train_num_workers": 4,
  "paired_shift": {
    "mode": "paired_low_rank",
    "lambda": 0.0,
    "scale": 1.0,
    "random_seed": 90210
  },
  "paired_shift_calibration": {
    "path": "/home/admin123/github/AsymVPR/runs/boq_b2_paired_shift_v1/calibration/train_probe.json",
    "sha256": "b1192ecafa89fbe3c70673a203c65ab91d79d24a6fea56b41a90ecda5a40526f"
  }
}
```

