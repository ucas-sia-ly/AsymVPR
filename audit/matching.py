"""Geometry and CLIP evaluator methods from the historical AdaptVPR verifier."""
from __future__ import annotations
import hashlib
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class CapturingMatcher:
    """Delegate all matching and image loading, retaining the last raw result."""

    def __init__(self, matcher):
        self.matcher = matcher
        self.last_result = None

    def __getattr__(self, name):
        return getattr(self.matcher, name)

    def __call__(self, image0, image1):
        self.last_result = self.matcher(image0, image1)
        return self.last_result


def matcher_diagnostics(result: dict, side: int) -> dict:
    matched0 = np.asarray(result.get("matched_kpts0", []), dtype=np.float64).reshape(-1, 2)
    inlier0 = np.asarray(result.get("inlier_kpts0", []), dtype=np.float64).reshape(-1, 2)
    inlier1 = np.asarray(result.get("inlier_kpts1", []), dtype=np.float64).reshape(-1, 2)
    n_matched = len(matched0)
    n_inliers = int(result.get("num_inliers", 0))
    n_detected0 = len(result.get("all_kpts0", []))
    n_detected1 = len(result.get("all_kpts1", []))
    output = {
        "num_matched": n_matched,
        "num_inliers": n_inliers,
        "num_detected_source": n_detected0,
        "num_detected_control": n_detected1,
        "source_matched_fraction": n_matched / n_detected0 if n_detected0 else 0.0,
        "source_inlier_fraction": n_inliers / n_detected0 if n_detected0 else 0.0,
        "inlier_identity_displacement_median_px": None,
        "estimated_H": None,
        "estimated_H_grid_displacement_median_px": None,
        "estimated_H_grid_displacement_max_px": None,
    }
    if len(inlier0) and len(inlier0) == len(inlier1):
        displacement = np.linalg.norm(inlier1 - inlier0, axis=1)
        output["inlier_identity_displacement_median_px"] = float(np.median(displacement))
    homography = result.get("H")
    if homography is not None:
        homography = np.asarray(homography, dtype=np.float64)
        output["estimated_H"] = homography.tolist()
        axis = np.linspace(0, side - 1, 5)
        grid = np.array([(x, y) for y in axis for x in axis], dtype=np.float64)
        mapped_h = np.c_[grid, np.ones(len(grid))] @ homography.T
        valid = np.abs(mapped_h[:, 2]) > 1e-8
        if valid.any():
            mapped = mapped_h[valid, :2] / mapped_h[valid, 2:]
            displacement = np.linalg.norm(mapped - grid[valid], axis=1)
            output["estimated_H_grid_displacement_median_px"] = float(np.median(displacement))
            output["estimated_H_grid_displacement_max_px"] = float(np.max(displacement))
    return output


class DualTraitEvaluator:
    def _save_temp_image(self, image: Image.Image, path: Path) -> None:
        image.convert("RGB").save(path, format="JPEG", quality=95)

    @staticmethod
    def _clip_cache_key(image: Image.Image) -> bytes:
        """Return a stable key for the decoded RGB reference image."""

        rgb = image.convert("RGB")
        digest = hashlib.sha256()
        digest.update(f"{rgb.width}x{rgb.height}|RGB|".encode("ascii"))
        digest.update(rgb.tobytes())
        return digest.digest()

    def clear_clip_cache(self) -> None:
        """Release the single-reference CLIP cache."""

        self._clip_reference_key = None
        self._clip_reference_feature = None

    def _compute_s_geo(self, ref_image: Image.Image, gen_image: Image.Image) -> float:
        matcher = self.matcher
        with tempfile.TemporaryDirectory(prefix="adaptvpr_eval_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            ref_path = tmp_path / "ref.jpg"
            gen_path = tmp_path / "gen.jpg"
            self._save_temp_image(ref_image, ref_path)
            self._save_temp_image(gen_image, gen_path)

            image0 = matcher.load_image(ref_path, resize=self.img_size)
            image1 = matcher.load_image(gen_path, resize=self.img_size)
            result = matcher(image0, image1)

        matched_kpts = result.get("matched_kpts0", [])
        num_matched = len(matched_kpts)
        num_inliers = int(result.get("num_inliers", 0))
        if num_matched <= 0:
            return 0.0
        return max(0.0, min(1.0, num_inliers / num_matched))

    def _extract_clip_feature(self, image: Image.Image) -> Any:
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            feat = self.model.get_image_features(**inputs)
        if not self.torch.is_tensor(feat):
            image_embeds = getattr(feat, "image_embeds", None)
            pooler_output = getattr(feat, "pooler_output", None)
            if self.torch.is_tensor(image_embeds):
                feat = image_embeds
            elif self.torch.is_tensor(pooler_output):
                # transformers>=5 returns the projected image embedding here.
                feat = pooler_output
            else:
                raise TypeError(
                    "CLIPModel.get_image_features() returned an unsupported value: "
                    f"{type(feat).__name__}"
                )
        if feat.ndim != 2 or feat.shape[0] != 1:
            raise ValueError(f"Expected one 2D CLIP image embedding, got shape={tuple(feat.shape)}")
        projection_dim = getattr(getattr(self.model, "config", None), "projection_dim", None)
        if projection_dim is not None and feat.shape[-1] != int(projection_dim):
            raise ValueError(
                "CLIP image embedding dimension does not match model projection_dim: "
                f"{feat.shape[-1]} != {projection_dim}"
            )
        return self.functional.normalize(feat.float(), dim=-1)

    def _compute_s_div(self, ref_image: Image.Image, gen_image: Image.Image) -> float:
        reference_key = self._clip_cache_key(ref_image)
        if reference_key != self._clip_reference_key or self._clip_reference_feature is None:
            feat_ref = self._extract_clip_feature(ref_image)
            self._clip_reference_key = reference_key
            self._clip_reference_feature = feat_ref
        else:
            feat_ref = self._clip_reference_feature
        feat_gen = self._extract_clip_feature(gen_image)
        cosine_sim = self.functional.cosine_similarity(feat_ref, feat_gen).item()
        return max(0.0, min(1.0, 1.0 - cosine_sim))
