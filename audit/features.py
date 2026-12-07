"""Frozen DINO features, geometric alignment and audit input integrity.

The local safety score uses DINO only. Only the current DINO-only signals are generated and read.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

VERSION = "content_safety_dino_v1"
DENIED_DATASETS = {"svox", "robotcar", "robotcar-seasons", "tokyo", "tokyo247",
                   "tokyo24/7", "sf-xl", "sfxl", "nordland", "aachen"}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                    separators=(",", ":")).encode()).hexdigest()


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def require_training_calibration(row):
    """Defense in depth; dataset/split declarations are mandatory, never inferred."""
    if row.get("split") != "calibration" or row.get("origin_split") != "train":
        raise ValueError("Content calibration requires split=calibration, origin_split=train")
    dataset = str(row.get("dataset", "")).strip().lower()
    if not dataset or dataset in DENIED_DATASETS:
        raise ValueError("Known evaluation corpora cannot calibrate this detector")
    for field in ("source_path", "output_path"):
        parts = {part.lower() for part in Path(str(row.get(field, ""))).parts}
        if parts & (DENIED_DATASETS | {"test", "val", "validation", "evaluation"}):
            raise ValueError("Evaluation/test paths cannot calibrate content decisions")
    if row.get("control") not in {"benign", "controlled_negative"}:
        raise ValueError("Calibration labels must come from programmatic controls")
    if not row.get("control_recipe") or not row.get("place_key"):
        raise ValueError("Control recipe and training place provenance required")


def pipeline_definition(provider, side, radius):
    if side <= 0 or radius < 0 or int(radius) != radius:
        raise ValueError("Positive input side and non-negative integer radius required")
    return {"version": VERSION, "provider": provider, "side": int(side),
            "search_radius": int(radius), "mapping": "inverse_full_patch_footprint",
            "ocr": "unmatched_boxes_diagnostic_only_v1"}


class FrozenDINOProvider:
    """Explicit local model loading only; no torch hub network or downloads.

    Native DINO state dictionaries and full SALAD states containing the
    backbone.model.* prefix are supported. Returned maps have shape H,W,D.
    """
    def __init__(self, repository, checkpoint, architecture="dinov2_vitb14", device="cpu"):
        import torch
        repository, checkpoint = Path(repository).resolve(), Path(checkpoint).resolve()
        if not repository.is_dir() or not checkpoint.is_file():
            raise ValueError("A local DINO repository and existing weights are required")
        self.torch, self.device = torch, device
        self.model = torch.hub.load(str(repository), architecture, source="local", pretrained=False)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state.get("model", state))
        prefixed = {key[len("backbone.model."):]: value for key, value in state.items()
                    if key.startswith("backbone.model.")}
        self.model.load_state_dict(prefixed or state, strict=True)
        self.model.eval().requires_grad_(False).to(device)
        implementation = [repository / "hubconf.py"] + sorted((repository / "dinov2").rglob("*.py"))
        code = {str(path.relative_to(repository)): sha256(path) for path in implementation if path.is_file()}
        if not code:
            raise ValueError("Cannot fingerprint the local DINO implementation")
        self.definition = {"architecture": architecture, "checkpoint_sha256": sha256(checkpoint),
                           "normalization": "ImageNet", "repository": str(repository),
                           "repository_python_sha256": digest(code), "torch_version": str(torch.__version__)}

    def __call__(self, image, side):
        torch = self.torch
        patch = self.model.patch_size
        patch = patch[0] if isinstance(patch, (tuple, list)) else patch
        if side % patch:
            raise ValueError("DINO input side must be divisible by patch size")
        array = np.array(image.convert("RGB").resize((side, side), Image.Resampling.BICUBIC), copy=True)
        tensor = torch.from_numpy(array).permute(2, 0, 1).float().div_(255)
        mean = tensor.new_tensor([0.485, 0.456, 0.406])[:, None, None]
        std = tensor.new_tensor([0.229, 0.224, 0.225])[:, None, None]
        self.model.eval()
        with torch.no_grad():
            tokens = self.model.forward_features(((tensor - mean) / std)[None].to(self.device))
            tokens = tokens["x_norm_patchtokens"].float().cpu().numpy()[0]
        return tokens.reshape(side // patch, side // patch, -1)


def _project(points, matrix):
    values = np.concatenate((points, np.ones((*points.shape[:-1], 1))), axis=-1) @ matrix.T
    denominator = values[..., 2:]
    return np.divide(values[..., :2], denominator, out=np.full_like(values[..., :2], np.nan),
                     where=np.abs(denominator) > 1e-12)


def validate_homography(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("Finite non-singular 3x3 source-to-generated homography required")
    matrix = matrix / np.linalg.norm(matrix)
    corners = np.array([[0., 0., 1.], [1., 0., 1.], [0., 1., 1.], [1., 1., 1.]])
    values = (corners @ matrix.T)[:, 2]
    if not (np.all(values > 1e-12) or np.all(values < -1e-12)):
        raise ValueError("Homography horizon crosses the normalized frame")
    return matrix


def normalized_homography(row):
    """Historical quality geometry resizes BOTH images to a square matcher side."""
    side = row.get("matcher_image_size")
    if not isinstance(side, (int, float)) or side <= 0:
        raise ValueError("Matcher coordinate size is required; original dimensions cannot substitute")
    matrix = np.asarray(row.get("estimated_H"), dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("Cached source-to-generated homography missing")
    to_normal = np.diag([1. / side, 1. / side, 1.])
    return validate_homography(to_normal @ matrix @ np.linalg.inv(to_normal))


def patch_distances(source, generated, matrix, radius=1):
    """Local DINO search, excluding patches whose warped footprint leaves source.

    A source feature may be selected by multiple generated patches: this is a
    safety signal, deliberately not ground-truth correspondence supervision.
    """
    source, generated = np.asarray(source, np.float32), np.asarray(generated, np.float32)
    if source.ndim != 3 or generated.ndim != 3 or source.shape[2] != generated.shape[2]:
        raise ValueError("Feature maps must have shape H,W,D and matching feature dimensions")
    if radius < 0 or int(radius) != radius:
        raise ValueError("Search radius must be a nonnegative integer")
    matrix = validate_homography(matrix)
    if not np.isfinite(source).all() or not np.isfinite(generated).all():
        raise ValueError("Non-finite DINO features")
    sh, sw, _ = source.shape
    gh, gw, _ = generated.shape
    yy, xx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    centers = np.stack(((xx + .5) / gw, (yy + .5) / gh), -1)
    mapped = _project(centers, np.linalg.inv(matrix))
    valid = np.ones((gh, gw), dtype=bool)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        corner = _project(np.stack(((xx + dx) / gw, (yy + dy) / gh), -1), np.linalg.inv(matrix))
        valid &= np.isfinite(corner).all(-1) & (corner >= -1e-9).all(-1) & (corner <= 1 + 1e-9).all(-1)
    norms0, norms1 = np.linalg.norm(source, axis=-1), np.linalg.norm(generated, axis=-1)
    norm0 = source / np.maximum(norms0[..., None], 1e-12)
    norm1 = generated / np.maximum(norms1[..., None], 1e-12)
    ix = np.floor(np.nan_to_num(mapped[..., 0], nan=-1) * sw).astype(int)
    iy = np.floor(np.nan_to_num(mapped[..., 1], nan=-1) * sh).astype(int)
    best, found = np.full((gh, gw), -1., np.float32), np.zeros((gh, gw), bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            cx, cy = ix + dx, iy + dy
            in_bounds = (cx >= 0) & (cx < sw) & (cy >= 0) & (cy < sh)
            cx, cy = np.clip(cx, 0, sw - 1), np.clip(cy, 0, sh - 1)
            good = in_bounds & (norms0[cy, cx] > 1e-12) & (norms1 > 1e-12)
            score = (norm0[cy, cx] * norm1).sum(-1)
            best = np.where(good, np.maximum(best, score), best)
            found |= good
    valid &= found
    return np.clip(1 - best, 0, 2), valid


def ocr_diagnostics(cache, matrix):
    """OCR boxes use normalized xyxy coordinates in each ORIGINAL image.

    Newly detected text may have existed but become visible after relighting.
    Text differences and unmatched boxes therefore never constitute rejection.
    """
    if cache is None:
        return {"available": False, "newly_detected": None, "rejection_evidence": False}
    matrix = validate_homography(matrix)
    projected = []
    for entry in cache.get("source", []):
        x0, y0, x1, y1 = _ocr_box(entry)
        corners = _project(np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]]), matrix)
        projected.append([*corners.min(0), *corners.max(0)])
    unmatched = 0
    for entry in cache.get("generated", []):
        x0, y0, x1, y1 = _ocr_box(entry)
        # Any geometric overlap is descriptive support, not OCR text correctness.
        overlaps = [max(0, min(x1, b[2]) - max(x0, b[0])) *
                    max(0, min(y1, b[3]) - max(y0, b[1])) > 0 for b in projected]
        unmatched += not any(overlaps)
    return {"available": True, "source_count": len(projected),
            "generated_count": len(cache.get("generated", [])), "newly_detected": int(unmatched),
            "rejection_evidence": False, "interpretation": "newly_visible_is_not_newly_created"}


def _ocr_box(entry):
    box = np.asarray(entry["box_xyxy_normalized"], dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all() or (box < 0).any() or (box > 1).any():
        raise ValueError("OCR boxes require finite normalized xyxy coordinates")
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("OCR box must have positive area")
    return box


def pair_signals(row, provider, side=448, radius=1, ocr_cache=None):
    source, generated = Path(row["source_path"]), Path(row["output_path"])
    hashes = {"source_sha256": sha256(source), "output_sha256": sha256(generated)}
    for key, value in hashes.items():
        if row.get(key) and row[key] != value:
            raise ValueError(f"Image changed relative to generation ledger: {key}")
    if ocr_cache is not None and any(ocr_cache.get(key) != value for key, value in hashes.items()):
        raise ValueError("OCR evidence is not bound to these exact image bytes")
    matrix = normalized_homography(row)
    with Image.open(source) as a, Image.open(generated) as b:
        f0, f1 = provider(a, side), provider(b, side)
        distance, valid = patch_distances(f0, f1, matrix, radius)
    pipeline = pipeline_definition(provider.definition, side, radius)
    return {"sample_id": row.get("sample_id"), **hashes, "pipeline": pipeline,
            "pipeline_sha256": digest(pipeline), "grid_shape": list(distance.shape),
            "dino_distance": distance.tolist(), "valid": valid.tolist(),
            "valid_fraction": float(valid.mean()), "ocr": ocr_diagnostics(ocr_cache, matrix),
            "geometry_sha256": digest({"estimated_H": row.get("estimated_H"),
                                        "matcher_image_size": row.get("matcher_image_size")})}


def _arrays(signals):
    distance = np.asarray(signals["dino_distance"], np.float32)
    valid = np.asarray(signals["valid"], bool)
    if (distance.ndim != 2 or not distance.size or valid.shape != distance.shape
            or not np.isfinite(distance).all()):
        raise ValueError("Invalid/nonfinite DINO patch signal arrays")
    if ((distance < 0) | (distance > 2)).any():
        raise ValueError("Cosine distance outside mathematical range")
    return distance, valid


