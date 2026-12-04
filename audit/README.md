# 生成夜图的完整审核

`scores.jsonl.gz` 保存 61,984 对精确源图和发布夜图的逐对决定、两张图的 SHA256、证据来源与原因。发布时按两张图的哈希复用了 61,499 对审核证据，对其余 485 对补审。发布清单中的旧状态字段仍保留在数据里。复现 `drop_reject` 以本目录的完整审核为准。[审核数据身份](receipt.json)

## 复现原训练名单

从项目根目录执行。生成训练快照的命令见[主流程](../README.md)。这一步只使用 Python 标准库。

```bash
python -m audit select --config configs/mobilevitv2/night.json \
  --output-dir runs/reproduce_mobilevitv2/drop_reject
```

程序按样本 ID、源图和夜图哈希逐对连接，核对快照收据和全量覆盖，只对训练集筛选。几何与天气均通过时，保留内容判断为 `pass` 或 `unknown` 的样本。输出的 `night.json` 引用带哈希的 `train_selection.json`。重复执行会校验已有文件。默认审核表还会检查全量训练/验证划分和排序后成员 ID 的 SHA256，允许新机器上的快照路径和文件时间不同。

| 冻结划分 | 对数 |
| --- | ---: |
| 原训练集 | 58,885 |
| 几何或天气未通过 | 4,158 |
| 几何与天气通过、内容为 reject | 1,025 |
| 保留的内容 pass / unknown | 36,399 / 17,303 |
| 筛后训练集 | 53,702 |
| 合成留出集 | 3,099 |

## 从图片重新审核

几何检查用 SuperPoint 与 LightGlue，在 512 像素匹配尺度上要求至少 16 个匹配、内点率 ≥ 0.70、单应矩阵网格位移中位数 ≤ 32 像素，并检查画幅与单应矩阵有效性。天气检查要求生成图的 CLIP 夜景相对白天对比值大于零，且相对源图有所增加。两项均通过后，v4.2 检查对齐后的局部 DINOv2 特征与灰度结构。局部异常超过阈值为 `reject`，有效覆盖不足或分数处于模糊区间为 `unknown`。审核使用发布的去类别封禁规则，内容分数表示偏离训练对照的程度。

独立审核环境使用 Python 3.10 和 PyTorch 2.8.0+cu128。仓库随附标定时的 DINOv2 源码、VisMatch 的 SuperPoint/LightGlue 运行源码及上游许可。训练环境与审核环境分别安装依赖。[审核依赖](requirements.txt) · [源码包与权重 SHA256](receipt.json)

首次在新审核环境安装 `python -m pip install -r audit/requirements.txt`。准备三组权重：

- 将 LightGlue v0.1_arxiv 发布的 `superpoint_v1.pth` 与 `superpoint_lightglue_v0-1_arxiv.pth` 放入 PyTorch Hub 的 `checkpoints/`，加载时核对文件哈希。[LightGlue 发布页](https://github.com/cvg/LightGlue/releases/tag/v0.1_arxiv)
- 在 Hugging Face 缓存准备 `openai/clip-vit-base-patch32` 的 `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` 修订，包含 PyTorch 权重、处理器、配置与分词器。[CLIP 模型](https://huggingface.co/openai/clip-vit-base-patch32/tree/3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268)
- 准备独立的 `dinov2_vitb14_pretrain.pth`。DINO 的模型、源码与 PyTorch 身份由标定文件绑定。[DINOv2 权重](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth) · [标定身份](calibration.json)

```bash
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
  --device cpu --sample-id qnightrepair_1b5c2928fbb9b8b59a070e0e \
  --output runs/audit_check/pair.jsonl
```

这个样本的历史结果是几何、天气、内容三项均为 `pass`。删除 `--sample-id`、指定新的输出路径即可重评整批，`--device cuda` 可使用 GPU。也可用 `--records 快照目录/records.jsonl` 替换两个数据根目录参数。重新评分会记录新的证据来源，模型运行环境也可能影响边界样本；复现历史成员使用默认冻结表。对完整的新评分做消融时，使用 `audit select --scores 新评分.jsonl --output-dir 新实验目录`。

## 复算内容阈值

`controls.jsonl.gz` 收录 GSV 训练地点的成对程序化对照、变换配方、DINO 与灰度信号。下列命令在 CPU 上重新划分拟合与留出地点、拟合阈值并检查留出对照，最后逐字节校验历史标定文件。这里评估的是程序化插入与良性变化的区分能力。

```bash
"$AUDIT_PYTHON" -m audit calibrate
```

`frozen/` 中两份分类源码保留校准时的原始字节，因为旧标定将决策源码 SHA256 写入了身份。几何、CLIP 与内容审核来自本机 WORKSPACE 的 AdaptVPR 审核实现。原始候选生成和修复队列的运行历史不参与上述三个入口。
