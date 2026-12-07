import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from reproduction.night_data import (NightDataIntegrityError,
                                      build_snapshot, load_records)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj))


def image(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 12), color).save(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp_path, count=20):
    gsv, cache, night = tmp_path / "gsv", tmp_path / "cache", tmp_path / "night"
    cache.mkdir(); night.mkdir()
    paths, rows = [], []
    for index in range(count):
        rel = f"Images/City/exact_float_name_{index}.jpg"
        source = gsv / rel
        source_sha = image(source, (index, 40, 60))
        pair = night / 'pairs' / 'City' / str(index)
        pair.mkdir(parents=True)
        (pair / 'source.jpg').symlink_to(source)
        output = pair / 'night.png'
        output_sha = image(output, (index, 3, 9))
        row = dict(sample_id=f"sample{index}", city="City", place_id=index,
                   source_path=str(source), source_sha256=source_sha,
                   source_dimensions=[16, 12], output_path=str(output),
                   output_sha256=output_sha, status="pending_verification", passed=False,
                   eligible_for_training=False, verification_pending=True)
        row.update(dataset_version="night_dataset_final", condition="night", eligible_for_training=True,
                   included_under_user_policy=True, raw_quality_verdict="not_audited")
        rows.append(row); paths.append(rel.encode())
    write_json(cache / "manifest.json", {"root": str(gsv), "signature": "base"})
    write_json(cache / "place_keys.json", [["City", i] for i in range(count)])
    write_json(cache / "provenance.json", {"teacher": "fixed"})
    np.save(cache / "paths.npy", np.array(paths))
    np.save(cache / "labels.npy", np.arange(count, dtype="int32"))
    np.save(cache / "train_features.npy", np.zeros((count, 4), dtype="float32"))
    manifest = night / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(night / "complete.json", dict(version="night_dataset_final", count=count, expected=count,
               manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()))
    config = {"night_release_root": str(night), "base_cache": str(cache), "input_dir": str(tmp_path / "inputs")}
    return config, rows, manifest


def test_frozen_image_mutation_is_detected(tmp_path):
    config, rows, _ = fixture(tmp_path, count=2)
    build_snapshot(config)
    Path(rows[0]["output_path"]).write_bytes(b"changed")
    with pytest.raises(NightDataIntegrityError, match="changed since"):
        load_records(config, "all")


def test_published_release_uses_local_pairs_and_preserves_quality_status(tmp_path):
    config, rows, manifest = fixture(tmp_path, count=3)
    release = Path(config["night_release_root"])
    summary = build_snapshot(config)
    assert (summary["total"], summary["train"], summary["val"]) == (3, 2, 1)
    for row in load_records(config, "all"):
        assert Path(row["night_path"]) == release / "pairs" / "City" / str(row["place_id"]) / "night.png"
        assert row["source_index"] == row["label"] == row["place_id"]
        assert row["raw_quality_verdict"] == "not_audited" and row["passed"] is False
    assert build_snapshot(config) == summary

    manifest.write_text(manifest.read_text() + "\n")
    with pytest.raises(NightDataIntegrityError, match="Frozen generation input identity differs"):
        load_records(config, "all")
    with pytest.raises(NightDataIntegrityError, match="Invalid night release completion receipt"):
        build_snapshot({**config, "input_dir": str(tmp_path / "second_snapshot")})


def test_train_membership_preserves_gallery_order_and_holdout(tmp_path):
    config, _, _ = fixture(tmp_path)
    snapshot = build_snapshot(config)
    original = load_records(config, "all")
    valid = load_records(config, "val")
    train = load_records(config, "train")
    selected = train[::2]
    path = tmp_path / "selection.json"
    selection = dict(source_snapshot_sha256=snapshot["manifest_sha256"],
                     allowed_sample_ids=[r["sample_id"] for r in reversed(selected)])
    write_json(path, selection)
    config.update(train_selection=str(path), train_selection_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert load_records(config, "train") == selected
    assert load_records(config, "all") == original
    assert load_records(config, "val") == valid
    selection["allowed_sample_ids"].append(valid[0]["sample_id"])
    write_json(path, selection)
    with pytest.raises(NightDataIntegrityError, match="checksum"):
        load_records(config, "train")
    config["train_selection_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(NightDataIntegrityError, match="outside the train split"):
        load_records(config, "train")


def test_published_pair_checks_image_hash_and_cache_label(tmp_path):
    config, rows, _ = fixture(tmp_path, count=3)
    output = Path(rows[0]['output_path'])
    original = output.read_bytes()
    image(output, (100, 25, 30))
    with pytest.raises(NightDataIntegrityError, match='SHA256 differs'):
        build_snapshot(config)
    output.write_bytes(original)
    np.save(Path(config['base_cache']) / 'labels.npy', np.array([1, 1, 2], dtype='int32'))
    with pytest.raises(NightDataIntegrityError, match='label conflicts'):
        build_snapshot(config)
