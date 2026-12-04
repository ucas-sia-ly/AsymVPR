"""Read project receipts without importing ML libraries or changing any files."""
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    """Missing files remain missing; malformed receipts are reported as errors."""
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


def path_status(path):
    path = Path(path).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return {"path": str(path), "exists": path.exists()}


def inspect(config_path=None):
    configs = ([Path(config_path)] if config_path else [
        ROOT / "configs/mobilevitv2/day.json",
        ROOT / "configs/mobilevitv2/night.json",
        ROOT / "configs/teacher.json",
        ROOT / "configs/student_day_8192.json",
        ROOT / "configs/student_night_8192.json",
        ROOT / "configs/boq_b2_gsv_night_final.json",
    ])
    entries = []
    for path in configs:
        if not path.is_absolute():
            path = ROOT / path
        config = read_json(path)
        entry = {"config": path_status(path)}
        if config is not None:
            if "base_config" in config:
                base = Path(config["base_config"])
                inherited = read_json(base if base.is_absolute() else ROOT / base)
                keys = ('gsv_root', 'msls_root', 'base_cache', 'input_dir',
                        'night_release_root', 'dino_source')
                config = {**{key: value for key, value in (inherited or {}).items()
                             if key in keys}, **config}
            entry["descriptor_dim"] = config.get("descriptor_dim")
            entry["proj_channels"] = config.get("proj_channels")
            entry["paths"] = {key: path_status(value) for key, value in config.items()
                              if key in {"gsv_root", "night_release_root", "base_cache",
                                         "cache_dir", "input_dir", "teacher_weights",
                                         "init_checkpoint", "output_dir", "root", "base_config",
                                         "backbone_weights", "pitts30k_root"}}
        entries.append(entry)

    receipt = read_json(ROOT / "generation/recipes/receipt.json")
    snapshot = read_json(ROOT / "runs/boq_b2_gsv_night_final/inputs/summary.json")
    results = []
    for path in sorted((ROOT / "results").glob("*/summary.json")):
        value = read_json(path)
        if not isinstance(value, dict):
            continue
        results.append({"path": str(path.relative_to(ROOT)), "status": value.get("status"),
                        "protocols": list(value.get("protocols", value.get("datasets", {}))),
                        "models": list(value.get("models", {}))})
    return {
        "project": str(ROOT),
        "protocols": {
            "teacher_official": {"descriptor_dim": 8192, "proj_channels": 512},
            "student_historical": {"descriptor_dim": 12288, "proj_channels": 384},
            "compatibility": "教师与学生可按配置使用8192或12288维；维度、投影通道、教师权重、"
                             "初始化学生、特征缓存与地点统计必须来自同一协议，不能交叉复用。",
        },
        "configs": entries,
        "frozen_generation": ({key: receipt.get(key) for key in
                               ("count", "jobs_sha256", "original_manifest_sha256")}
                              if receipt else None),
        "student_snapshot": ({key: snapshot.get(key) for key in
                              ("total", "train", "val", "manifest_sha256")}
                             if snapshot else None),
        "results": results,
        "scope": "仅读取配置与已有JSON收据；不校验图片或权重哈希，不检查GPU，不判断任务进程状态。",
    }
