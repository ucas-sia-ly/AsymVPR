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
        ROOT / "configs/efficientvit_b2/day.json",
        ROOT / "configs/efficientvit_b2/night.json",
    ])
    entries = []
    for path in configs:
        if not path.is_absolute():
            path = ROOT / path
        config = read_json(path)
        entry = {"config": path_status(path)}
        if config is not None:
            entry["descriptor_dim"] = config.get("descriptor_dim")
            entry["proj_channels"] = config.get("proj_channels")
            entry["paths"] = {key: path_status(value) for key, value in config.items()
                              if key in {"gsv_root", "night_release_root", "base_cache",
                                         "cache_dir", "input_dir", "teacher_weights",
                                         "init_checkpoint", "output_dir", "root", "base_config",
                                         "backbone_weights", "pitts30k_root"}}
        entries.append(entry)

    receipt = read_json(ROOT / "generation/recipes/receipt.json")
    snapshot = read_json(ROOT / "runs/reproduce_mobilevitv2/inputs/summary.json")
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
        "protocols": {"teacher": "DINOv2-B + BoQ", "student": "EfficientViT-B2 / MobileViTv2-1.0 + BoQ",
                      "descriptor_dim": 12288, "selection": "drop_reject",
                      "night_teacher_weight": 0.7, "night_loss_weight": 0.5},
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
