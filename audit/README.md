# 生成夜图审核

当前内容审核为 content_safety_dino_v2。对齐后只使用局部 DINOv2 距离，以多尺度窗口最大均值作为分数。当前实现位于 [features.py](features.py) 和 [policy.py](policy.py)。

| 条件 | 内容决定 |
| --- | --- |
| 有效 DINO 块覆盖率 < 0.8 | unknown |
| 覆盖率 ≥ 0.8 且分数 ≤ 0.64 | pass |
| 覆盖率 ≥ 0.8 且分数 > 0.80 | reject |
| 覆盖率 ≥ 0.8 且 0.64 < 分数 ≤ 0.80 | unknown |

这些边界为用户固定设置。训练来源的控制样本用于确定窗口尺寸和验证规则，验证收据为 [calibration.json](calibration.json)。calibrate 命令重验固定规则，阈值来源记录为 user_fixed。

几何审核在 512 像素匹配尺度使用 SuperPoint/LightGlue，要求匹配数 ≥16、内点率 ≥0.70、单应矩阵网格位移中位数 ≤32 像素，并检查原始画幅与矩阵有效性。CLIP 夜间外观分数及相对源图增量均须大于零。训练准入要求几何、天气均通过，内容为 pass 或 unknown。

## 评分和筛选

评分逐对绑定源图、夜图哈希、当前方法版本和验证收据哈希。筛选要求显式传入新版完整评分表，并核对冻结训练/验证划分。仅训练部分进行筛选，验证集保持原成员。

    export AUDIT_PYTHON=/home/admin123/miniconda3/envs/AdaptVPR/bin/python
    mkdir -p runs/audit_runtime
    tar -xzf audit/runtime_sources.tar.gz -C runs/audit_runtime
    export PYTHONPATH="$PWD/runs/audit_runtime/matcher${PYTHONPATH:+:$PYTHONPATH}"
    export HF_HUB_OFFLINE=1
    "$AUDIT_PYTHON" -m audit score \
      --release-root /home/admin123/github/datasets/GSV_cities_night \
      --gsv-root /home/admin123/github/WORKSPACE/dataset/gsv-cities \
      --dino-repo runs/audit_runtime/dinov2 \
      --dino-checkpoint /home/admin123/github/checkpoints/torch-hub/dinov2_vitb14_pretrain.pth \
      --device cuda --output runs/audit_dino_v2/scores.jsonl

    python -m audit select --config configs/mobilevitv2/night.json \
      --scores runs/audit_dino_v2/scores.jsonl \
      --output-dir runs/reproduce_mobilevitv2/drop_reject

使用已有快照时可将评分的数据源参数替换为 --records 快照目录/records.jsonl。可加 --sample-id 单独验证一个图像对。环境依赖见 [requirements.txt](requirements.txt)，模型及运行源码身份见 [receipt.json](receipt.json)。审核环境与训练环境分别安装。

## 验证固定规则

    python -m audit calibrate

命令对封存的 DINO-only 控制信号验证规则，并逐字节校验当前收据。它使用 CPU。

## 当前发布集与训练名单

完整 61,984 对发布集已按当前 DINO-only v2 重审。评分表为 [scores.jsonl.gz](scores.jsonl.gz)，每行绑定图像哈希和当前内容规则身份。

当前训练名单含 54,632 对，其中 47,643 对为 pass、6,989 对为 unknown；合成留出集为 3,099 对。重建选用的固定 0.7 训练配置可使用冻结评分表。

    python -m audit select --config configs/mobilevitv2/night.json --scores audit/scores.jsonl.gz --output-dir runs/reproduce_mobilevitv2/drop_reject

旧联合审核的 53,702 对名单和对应实验结果见 [旧审核归档](../已放弃/obsolete_audit_20261207/REPORT.md)。旧自适应目标和固定权重消融结果见 [融合归档](../已放弃/fusion_20261208/REPORT.md)。
