"""DINO-only local content screening with explicit operating thresholds.

Training FIT controls set the scan windows; thresholds are fixed by the user.
Held-out controls validate the frozen rule. Scores are anomaly evidence, not
semantic truth. Missing evidence and incompatible historical artifacts abstain.
The operating boundaries are fixed; controls validate them and set window sizes.
"""
from __future__ import annotations

import math

import numpy as np

from . import features

VERSION = "content_safety_dino_v2"
FEATURE_VERSION = features.VERSION
FIXED_THRESHOLDS = {"pass_at_most": 0.64, "reject_above": 0.80,
                    "min_valid_fraction": 0.8}


def compatible_feature_pipeline(pipeline):
    """Reject historical joint-feature caches unless explicitly converted."""
    expected = {"version": FEATURE_VERSION, "mapping": "inverse_full_patch_footprint",
                "ocr": "unmatched_boxes_diagnostic_only_v1"}
    if (any(pipeline.get(key) != value for key, value in expected.items())
            or "structure" in pipeline):
        raise ValueError("DINO-only feature cache required; explicitly convert historical caches and recalibrate")
    provider = pipeline.get("provider", {})
    for key in ("checkpoint_sha256", "repository_python_sha256"):
        value = provider.get(key, "")
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Cached DINO model/code SHA256 is required")
    if (provider.get("normalization") != "ImageNet" or not provider.get("architecture") or
            not provider.get("torch_version") or not isinstance(pipeline.get("side"), int) or
            pipeline["side"] <= 0 or pipeline["side"] % 14 or
            not isinstance(pipeline.get("search_radius"), int) or pipeline["search_radius"] < 0):
        raise ValueError("Frozen DINO preprocessing/provider metadata is incomplete")


def _validated_signal(signals):
    if not isinstance(signals, dict) or signals.get("error"):
        raise ValueError("Required frozen-model signals missing/failed")
    compatible_feature_pipeline(signals.get("pipeline", {}))
    if signals.get("pipeline_sha256") != features.digest(signals["pipeline"]):
        raise ValueError("Feature pipeline fingerprint mismatch")
    arrays = features._arrays(signals)
    expected = signals["pipeline"]["side"] // 14
    if arrays[0].shape != (expected, expected) or signals.get("grid_shape") != [expected, expected]:
        raise ValueError("Patch grid differs from frozen DINO resize/patch size")
    return arrays


def _signal_matches_row(row, signals):
    _validated_signal(signals)
    for key in ("source_sha256", "output_sha256"):
        if not row.get(key) or signals.get(key) != row[key]:
            raise ValueError("Cached signal image hashes differ from the exact pair")
    geometry = {"estimated_H": row.get("estimated_H"), "matcher_image_size": row.get("matcher_image_size")}
    if signals.get("geometry_sha256") != features.digest(geometry):
        raise ValueError("Cached signal geometry differs from the pair")


def _window_mean(array, window):
    summed = np.pad(array, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return (summed[window:, window:] - summed[:-window, window:] -
            summed[window:, :-window] + summed[:-window, :-window]) / (window * window)


def local_dino_summary(signals, window_fractions):
    """Maximum local mean DINO distance on valid geometric overlap.

    Invalid areas contribute zero; insufficient overlap yields UNKNOWN through
    the fixed coverage floor. OCR never changes the score.
    """
    dino, valid = _validated_signal(signals)
    if not window_fractions or any(not 0 < fraction <= 1 for fraction in window_fractions):
        raise ValueError("Scan window geometry must come from FIT-control insertion sizes")
    distance = np.where(valid, dino, 0.).astype(np.float64)
    side = min(distance.shape)
    windows = sorted({max(1, min(side, int(round(side * fraction)))) for fraction in window_fractions})
    scores = [float(_window_mean(distance, size).max()) for size in windows]
    return {"score": max(scores), "window_sizes": windows, "scores_by_window": scores,
            "valid_fraction": float(valid.mean()), "valid_patches": int(valid.sum()),
            "dino_mean": float(dino[valid].mean()) if valid.any() else None,
            "ocr": signals.get("ocr", {"available": False}),
            "score_interpretation": "dino_local_safety_outlier_not_hallucination_truth"}


def _partition(key):
    return "heldout" if int(features.digest(key)[:8], 16) % 4 == 0 else "fit"


def _pair_controls(rows_and_signals):
    places, pipeline_ids, pipeline = {}, set(), None
    for row, signals in rows_and_signals:
        features.require_training_calibration(row)
        _signal_matches_row(row, signals)
        pipeline_ids.add(signals["pipeline_sha256"])
        pipeline = signals["pipeline"]
        group = places.setdefault(row["place_key"], {})
        if row["control"] in group:
            raise ValueError("One benign and one controlled_negative control per training place required")
        group[row["control"]] = (row, signals)
    if len(pipeline_ids) != 1:
        raise ValueError("Exactly one frozen feature pipeline is required")
    for group in places.values():
        if set(group) != {"benign", "controlled_negative"}:
            raise ValueError("Complete paired machine controls required for every training place")
        b, n = group["benign"][0], group["controlled_negative"][0]
        if any(b.get(key) != n.get(key) for key in
               ("source_path", "source_sha256", "estimated_H", "matcher_image_size")):
            raise ValueError("Paired controls require identical source and geometry")
        if any(n["control_recipe"].get(key) != value for key, value in b["control_recipe"].items()):
            raise ValueError("Insertion control must retain the same benign-transform recipe")
    return places, pipeline, next(iter(pipeline_ids))


def _fit_window_geometry(fit_groups):
    widths = []
    for group in fit_groups:
        row, _ = group["controlled_negative"]
        box = np.asarray(row["control_recipe"].get("insertion_xyxy"), dtype=float)
        side = row.get("matcher_image_size")
        if (box.shape != (4,) or not np.isfinite(box).all() or not side or
                box[2] <= box[0] or box[3] <= box[1] or (box < 0).any() or (box > side).any()):
            raise ValueError("FIT controls require the programmatically known insertion geometry")
        # An interior half-width avoids boundary interpolation. Quantiles cover
        # FIT insertion scales; neither Qwen pairs nor heldout masks tune scans.
        widths.append(min(box[2] - box[0], box[3] - box[1]) / side / 2)
    return sorted(set(float(value) for value in np.quantile(widths, [0, .25, .5, .75, 1])))


def _decision(summary, thresholds):
    if (not summary["valid_patches"] or
            summary["valid_fraction"] < thresholds["min_valid_fraction"]):
        return "unknown"
    if summary["score"] > thresholds["reject_above"]:
        return "reject"
    if summary["score"] <= thresholds["pass_at_most"]:
        return "pass"
    return "unknown"


def _paired_test(decisions, target):
    """Exact single-sided binomial discordance test at place level."""
    desired_only = opposite_only = both = neither = 0
    for pair in decisions:
        b = pair["benign"] == target
        n = pair["controlled_negative"] == target
        desired, opposite = (n, b) if target == "reject" else (b, n)
        if desired and opposite:
            both += 1
        elif desired:
            desired_only += 1
        elif opposite:
            opposite_only += 1
        else:
            neither += 1
    discordant = desired_only + opposite_only
    p = (sum(math.comb(discordant, k) for k in range(desired_only, discordant + 1)) /
         2 ** discordant) if discordant else 1.
    return {"name": "exact_paired_discordance_one_sided", "target": target,
            "desired_only": desired_only, "opposite_only": opposite_only,
            "both": both, "neither": neither, "p": p}


def validate_controls(rows_and_signals, false_alarm_rate, *, min_pairs=20):
    if not 0 < false_alarm_rate < 1 or min_pairs < 2:
        raise ValueError("Explicit operating alpha in (0,1) and min_pairs>=2 required")
    places, pipeline, pipeline_id = _pair_controls(list(rows_and_signals))
    split = {name: [group for key, group in places.items() if _partition(key) == name]
             for name in ("fit", "heldout")}
    if any(len(groups) < min_pairs for groups in split.values()):
        raise ValueError("Insufficient complete training-place pairs in FIT/heldout partitions")
    windows = _fit_window_geometry(split["fit"])
    fit = [{label: local_dino_summary(signals, windows) for label, (_, signals) in group.items()}
           for group in split["fit"]]
    benign = [pair["benign"] for pair in fit]
    if any(not summary["valid_patches"] for summary in benign):
        raise ValueError("Every FIT benign control requires valid local evidence")
    benign_scores = np.array([pair["benign"]["score"] for pair in fit])
    negative_scores = np.array([pair["controlled_negative"]["score"] for pair in fit])
    # Operating thresholds are declared before validation, never fitted or
    # relaxed using these controls. Alpha below only validates the detector.
    thresholds = dict(FIXED_THRESHOLDS)
    rules = {"version": VERSION, "window_fractions": windows, "thresholds": thresholds,
             "threshold_source": "user_fixed",
             "score": "max_local_mean_dino_distance", "fit_places": len(fit)}
    # Nothing below this point is allowed to modify the frozen rule.
    frozen_rules_sha = features.digest(rules)
    heldout_summaries = [{label: local_dino_summary(signals, windows) for label, (_, signals) in group.items()}
                        for group in split["heldout"]]
    decisions = [{label: _decision(summary, thresholds) for label, summary in pair.items()}
                 for pair in heldout_summaries]
    counts = {label: {"n": len(decisions), **{name: sum(pair[label] == name for pair in decisions)
              for name in ("pass", "reject", "unknown")}} for label in ("benign", "controlled_negative")}
    reject_test, pass_test = _paired_test(decisions, "reject"), _paired_test(decisions, "pass")
    b, n = counts["benign"], counts["controlled_negative"]
    usable = (reject_test["p"] <= false_alarm_rate and pass_test["p"] <= false_alarm_rate and
              b["reject"] / b["n"] <= false_alarm_rate and n["pass"] / n["n"] <= false_alarm_rate)
    artifact = {"version": VERSION, "feature_pipeline": pipeline, "feature_pipeline_sha256": pipeline_id,
                "feature_cache_compatibility": "dino_only_pipeline",
                "decision_implementation_sha256": features.sha256(__file__), "rules": rules,
                "frozen_fit_rules_sha256": frozen_rules_sha, "alpha": false_alarm_rate,
                "fit_summary": {"benign_score_quantiles": np.quantile(benign_scores, [0, .5, .9, .95, 1]).tolist(),
                                "negative_score_quantiles": np.quantile(negative_scores, [0, .5, .9, .95, 1]).tolist(),
                                "negative_above_benign_max": int((negative_scores > benign_scores.max()).sum())},
                "heldout_controls": counts, "heldout_reject_separation_test": reject_test,
                "heldout_pass_separation_test": pass_test, "usable": bool(usable),
                "scope": "programmatic_training_controls_only_not_hallucination_truth",
                "holdout_limit": "reused controls are exploratory, not fresh external validation",
                "control_provenance": [{"place_key": key, "partition": _partition(key),
                    **{label: {"sample_id": row["sample_id"], "source_sha256": row["source_sha256"],
                        "output_sha256": row["output_sha256"], "signal_sha256": features.digest(signals),
                        "recipe_sha256": features.digest(row["control_recipe"])}
                        for label, (row, signals) in group.items()}} for key, group in sorted(places.items())]}
    artifact["artifact_sha256"] = features.digest(artifact)
    return artifact


def audit_pair(row, signals, calibration):
    result = {"version": VERSION, "decision": "unknown", "eligible_for_training": False,
              "reasons": [], "signals_are_semantic_truth": False}
    base = row.get("base_quality_passed", row.get("passed") is True and
                   row.get("geometry_ok") is True and row.get("weather_ok") is True)
    if base is not True:
        result["reasons"] = ["base_geometry_weather_not_verified"]
        return result
    try:
        if not calibration or not signals:
            raise ValueError("Required calibration/signals missing")
        if calibration.get("version") != VERSION or calibration.get("artifact_sha256") != features.digest(
                {key: value for key, value in calibration.items() if key != "artifact_sha256"}):
            raise ValueError("DINO-only calibration required; historical joint calibration cannot be reused")
        if calibration.get("decision_implementation_sha256") != features.sha256(__file__):
            raise ValueError("Decision implementation changed after calibration")
        if calibration.get("usable") is not True:
            raise ValueError("Control detector failed heldout automatic validation")
        _signal_matches_row(row, signals)
        if (signals["pipeline_sha256"] != calibration.get("feature_pipeline_sha256") or
                signals["pipeline"] != calibration.get("feature_pipeline")):
            raise ValueError("Exact frozen feature cache pipeline differs from calibration")
        rules = calibration["rules"]
        if features.digest(rules) != calibration.get("frozen_fit_rules_sha256"):
            raise ValueError("Frozen FIT decision rules changed")
        if (rules.get("version") != VERSION or rules.get("score") != "max_local_mean_dino_distance"
                or rules.get("threshold_source") != "user_fixed"
                or rules["thresholds"] != FIXED_THRESHOLDS):
            raise ValueError("DINO-only fixed operating thresholds required")
        summary = local_dino_summary(signals, rules["window_fractions"])
        decision = _decision(summary, rules["thresholds"])
        result.update(decision=decision, eligible_for_training=decision == "pass", diagnostics=summary,
                      calibration_sha256=calibration["artifact_sha256"])
        result["reasons"] = [{"pass": "inside_fixed_dino_pass_limit",
                              "reject": "local_dino_content_safety_outlier_not_hallucination_proof",
                              "unknown": "ambiguous_band_or_insufficient_valid_overlap"}[decision]]
    except (TypeError, ValueError, KeyError, IndexError) as error:
        result["reasons"] = ["invalid_required_evidence: " + str(error)]
    return result
