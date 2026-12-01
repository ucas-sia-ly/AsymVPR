# 夜景生成

这里汇总两个层次：`planning.py` 提供从 WORKSPACE 提取的场景证据、照明风格分配和逐图 Prompt 规划；`night.py` 保留从 GSVNight 提取的最终配方重放。两个入口都默认只做 CPU 操作。

## 场景与 Prompt 规划

```bash
# 生成源图分析请求；标准输出中包含源图路径、SHA256 和 VLM 请求
python -m generation plan analyze /路径/源图.jpg > analysis_request.json

# 将图片和分析请求交给已有 VLM，保存其 JSON 回答为 evidence.json。
# 按明确可见的场景证据选择兼容风格，优先覆盖较少的风格。
python -m generation plan compose analysis_request.json evidence.json > compose_request.json
# 可用 --style 指定兼容风格，或 --coverage 读取 saved/mismatch/pending 计数。

# 将同一源图和 compose_request 的 system/request 交给 VLM，保存回答。
python -m generation plan render compose_request.json composition.json > prompt.json
```

这些命令构造请求、读取已保存的 VLM 回答，不会加载或调用模型。分析要求所有特征都有 present/absent/uncertain 与可见证据；风格的每组前提必须有明确支持。源图路径和 SHA256 贯穿三个阶段，源图改变时拒绝继续。输出 Prompt 保留 VLM 逐图文字，并添加光源、地点结构和地面干湿约束。`styles.json` 是 29 类照明机制及其前提，不是固定 Prompt 模板。

可通过 Python 直接使用 `analysis_request`、`select_style`、`compose_request` 和 `render_prompt`。批量调用时，由调用方在每次选择后增加所选风格的 pending 计数。规划器检查字段和光源权限，不判定模型是否正确理解图片，也不执行生成质量审核。

该精简版采用 WORKSPACE 后期的 typed-evidence 规则。它没有恢复历史选源、双机调度、自动重试、审核或修复队列，也不表示全部历史图片都曾应用这套后期规则。当前最终图库每张图实际采用的源图、Prompt、seed 以冻结配方为准。规划得到的新 Prompt 不会覆盖配方，也不会自动准入训练。

## 最终配方重放

```bash
python -m generation inspect --city Chicago --place-id 5496
python -m generation verify-sources --limit 10
python -m generation generate --city Chicago --place-id 5496
# 上一条只显示计划；明确执行时增加 --execute，后端须已配置并启动。
```

`recipes/jobs.jsonl.gz` 封存 23 城市、61,984 对图像的实际生成配方，包括最后 162 对替换。源图 SHA256、后端模型/LoRA/LightX2V 版本及画幅必须匹配。`--source-root` 可设置真实数据根目录，`--dataset` 可设置已发布图库；默认分别指向 WORKSPACE 的 GSV-Cities 原图和 `../datasets/GSV_cities_night`。

`python -m generation.backend` 显示后端计划，增加 `--execute` 才加载模型。外部依赖路径见 `backend/env.example`。后端依赖安装、启动以及全量重生成均为单独操作；本次整理没有执行它们。POST 结果未知时停止，已保存响应和完整样本在恢复时复用。

`python -m generation export-existing --limit 1` 可查看既有数据导出计划；执行需 `--execute`，复制前校验图片字节。导出不修改发布图库。`python -m generation.freeze --help` 用于从新的发布图库封存新配方。

来源和哈希见 [PROVENANCE.json](PROVENANCE.json)。工作区原目录保持原样；第三方代码、权重和图片未复制入此包。
