"""Geometry and CLIP checks for the released night-image audit."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

from audit.selection import RECEIPT, file_sha
from audit.matching import CapturingMatcher, matcher_diagnostics
from audit.weather_signal import WEATHER_TEXT, WeatherSignal, WeatherSignalEvaluator


class NightQualityVerifier:
    """The release gate uses one SuperPoint/LightGlue matcher and one CPU CLIP."""
    matcher_name = 'superpoint-lightglue'
    img_size = 512
    clip_device = 'cpu'

    def __init__(self, device):
        import torch
        from torch.nn import functional
        from transformers import CLIPModel, CLIPProcessor
        from vismatch.im_models.lightglue import SuperpointLightGlue

        self.device = device
        weights = Path(torch.hub.get_dir()) / 'checkpoints'
        for name, digest in RECEIPT['matcher_weights'].items():
            if file_sha(weights / name) != digest:
                raise ValueError(f'Unexpected matcher weights: {name}')
        self.capture = CapturingMatcher(SuperpointLightGlue(device=device, max_num_keypoints=2048))
        evaluator = WeatherSignalEvaluator()
        evaluator.device, evaluator.matcher, evaluator.img_size = self.clip_device, self.capture, self.img_size
        evaluator.torch, evaluator.functional = torch, functional
        model_name = 'openai/clip-vit-base-patch32'
        options = dict(local_files_only=True, revision=RECEIPT['clip_revision'])
        evaluator.model = CLIPModel.from_pretrained(model_name, **options).to(self.clip_device).eval()
        evaluator.processor = CLIPProcessor.from_pretrained(model_name, **options)
        evaluator.clear_clip_cache()
        self.evaluator = evaluator
        self.weather = WeatherSignal(evaluator)

    @staticmethod
    def _valid_homography(result: dict, side: int) -> bool:
        try:
            homography = np.asarray(result.get("H"), dtype=np.float64)
            if homography.shape != (3, 3) or not np.isfinite(homography).all() or np.linalg.matrix_rank(homography) < 3:
                return False
            norm = np.linalg.norm(homography)
            if not math.isfinite(float(norm)) or norm == 0:
                return False
            homography = homography / norm
            axis = np.linspace(0, side - 1, 5)
            grid = np.array([(x, y, 1) for y in axis for x in axis])
            denominators = (grid @ homography.T)[:, 2]
            # Reject a horizon crossing the frame; the diagnostic helper would
            # otherwise report a median from only a subset of valid grid points.
            return bool(np.all(denominators > 1e-8) or np.all(denominators < -1e-8))
        except (ValueError, TypeError, np.linalg.LinAlgError):
            return False

    def evaluate(self, source: Image.Image, generated: Image.Image, condition: str) -> dict:
        if condition != 'night':
            raise ValueError(f"Unsupported weather condition: {condition!r}")
        self.capture.last_result = None
        s_geo = float(self.evaluator._compute_s_geo(source, generated))
        result = self.capture.last_result
        if not isinstance(result, dict):
            raise RuntimeError("Geometry matcher did not expose its result")
        valid_h = self._valid_homography(result, self.img_size)
        try:
            matched0 = np.asarray(result.get("matched_kpts0", []), dtype=np.float64).reshape(-1, 2)
            matched1 = np.asarray(result.get("matched_kpts1", []), dtype=np.float64).reshape(-1, 2)
            inlier0 = np.asarray(result.get("inlier_kpts0", []), dtype=np.float64).reshape(-1, 2)
            inlier1 = np.asarray(result.get("inlier_kpts1", []), dtype=np.float64).reshape(-1, 2)
            raw_inliers = result.get("num_inliers", 0)
            valid_counts = (isinstance(raw_inliers, (int, np.integer)) and not isinstance(raw_inliers, (bool, np.bool_))
                            and 0 <= raw_inliers <= len(matched0)
                            and len(matched0) == len(matched1)
                            and len(inlier0) == raw_inliers == len(inlier1)
                            and all(np.isfinite(points).all() for points in (matched0, matched1, inlier0, inlier1)))
        except (ValueError, TypeError):
            valid_counts = False
            matched0 = np.empty((0, 2))
        # The existing diagnostic expects a proper matrix. Missing/invalid H is
        # retained as an explicit rejection rather than triggering matrix math.
        diagnostic_result = result.copy()
        diagnostic_result["H"] = (np.asarray(result["H"], dtype=np.float64) / np.linalg.norm(result["H"])) if valid_h else None
        if not valid_counts:
            # Preserve usable match count while excluding malformed inliers
            # from displacement math, which otherwise can emit NaN JSON values.
            diagnostic_result.update(matched_kpts0=matched0 if np.isfinite(matched0).all() else [],
                                     inlier_kpts0=[], inlier_kpts1=[], num_inliers=0,
                                     all_kpts0=[], all_kpts1=[])
        diagnostics = matcher_diagnostics(diagnostic_result, self.img_size)
        reasons = []
        if source.size != generated.size:
            reasons.append("geometry_canvas_dimensions_differ")
        matches, inliers = diagnostics["num_matched"], diagnostics["num_inliers"]
        if not valid_counts:
            reasons.append("geometry_invalid_match_evidence")
        if not math.isfinite(s_geo) or not 0.70 <= s_geo <= 1:
            reasons.append("geometry_inlier_ratio_below_minimum_or_invalid")
        if matches < 16:
            reasons.append("geometry_too_few_matches")
        displacement = diagnostics["estimated_H_grid_displacement_median_px"]
        max_displacement = 32.0 * self.img_size / 512
        if not valid_h or displacement is None or not math.isfinite(displacement):
            reasons.append("geometry_homography_missing_or_invalid")
        elif displacement > max_displacement:
            reasons.append("geometry_homography_displacement_above_maximum")
        geometry_reasons = reasons.copy()

        # Capturing evaluator shares both normalized embeddings with WeatherSignal.
        s_div = float(self.evaluator._compute_s_div(source, generated))
        measurements = {weather: self.weather.measure(source, generated, weather) for weather in WEATHER_TEXT}
        weather = measurements[condition]
        shift, generated_logit = weather["weather_shift"], weather["weather_generated_logit"]
        if not math.isfinite(shift) or not shift > 0:
            reasons.append("weather_shift_not_above_minimum")
        if not math.isfinite(generated_logit) or not generated_logit > 0:
            reasons.append("weather_generated_contrast_not_above_minimum")
        generated_logits = {key: value["weather_generated_logit"] for key, value in measurements.items()}
        if any(not math.isfinite(value) for value in generated_logits.values()):
            raise ValueError("Non-finite competing weather contrast")
        strongest_competitor = max((key for key in WEATHER_TEXT if key != condition), key=generated_logits.get)
        geometry_ok = not geometry_reasons
        weather_ok = len(reasons) == len(geometry_reasons)
        passed = geometry_ok and weather_ok
        return {
            "s_geo": s_geo, "s_div": s_div, **weather, **diagnostics,
            "condition": condition, "matcher_name": self.matcher_name, "matcher_device": self.device,
            "matcher_image_size": self.img_size, "clip_device": self.clip_device,
            "weather_generated_condition_logits": generated_logits,
            "weather_strongest_competitor": strongest_competitor,
            "weather_target_vs_competing_margin": generated_logit - generated_logits[strongest_competitor],
            "weather_dominant_condition": max(generated_logits, key=generated_logits.get),
            "geometry_ok": geometry_ok, "weather_ok": weather_ok,
            "passed": passed, "eligible_for_training": passed,
            "status": "passed" if passed else "rejected", "rejection_reasons": reasons,
        }
