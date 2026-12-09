"""Comparison-specific protocol guards, native-size batching and VLAD correctness."""
import json

import numpy as np
from PIL import Image
import pytest
import torch

from reproduction.comparison_models import METHODS, hard_vlad, preprocess
from reproduction.comparison_eval import (groups, checked_output, refresh_report,
                                         PixelBatches, feature_path, identity)
from reproduction import evaluate
from reproduction.benchmarks import json_sha256, sha256


def test_hard_vlad_matches_independent_numpy_reference_with_empty_cluster():
    values = torch.tensor([[[1., 0., 0.], [.8, .2, 0.], [0., 1., 0.]]])
    centers = torch.tensor([[.9, .1, 0.], [.1, .9, 0.], [0., 0., 1.]])
    q = values.numpy()[0]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    c = centers.numpy()
    ids = (q @ (c / np.linalg.norm(c, axis=1, keepdims=True)).T).argmax(1)
    expected = []
    for k in range(len(c)):
        r = np.sum(q[ids == k] - c[k], axis=0)
        expected.extend(r / max(float(np.linalg.norm(r)), 1e-12))
    expected = np.asarray(expected)
    expected /= np.linalg.norm(expected)
    actual = hard_vlad(values, centers).numpy()[0]
    np.testing.assert_allclose(actual, expected, atol=2e-7)
    np.testing.assert_array_equal(actual[-3:], [0, 0, 0])


def test_vocabulary_is_not_normalized_or_refitted_in_place():
    centers = torch.randn(4, 5)
    before = centers.clone()
    output = hard_vlad(torch.randn(2, 13, 5), centers)
    torch.testing.assert_close(centers, before, atol=0, rtol=0)
    torch.testing.assert_close(output.norm(dim=1), torch.ones(2))


def test_native_images_preserve_shape_and_raw_netvlad_range():
    image = Image.fromarray(np.full((83, 127, 3), 128, np.uint8))
    values = preprocess(image, {'mode': 'native', 'normalize': False})
    assert values.shape == (3, 83, 127)
    torch.testing.assert_close(values, torch.full_like(values, 128 / 255))


def test_anyloc_caps_long_edge_then_crops_to_patch_grid():
    image = Image.new('RGB', (1600, 800))
    values = preprocess(image, {'mode': 'anyloc'})
    assert values.shape == (3, 504, 1022)


def test_shape_groups_do_not_pad_drop_or_change_manifest_indexes():
    items = [(torch.full((3, 12, 18), float(i)), i) for i in range(4)]
    items.insert(1, (torch.full((3, 10, 10), 7.), 7))
    seen = {}
    for batch, ids in groups(items, max_batch=3, pixel_budget=440):
        assert len(batch) <= 3
        assert len(batch) * batch.shape[-1] * batch.shape[-2] <= 440
        for values, i in zip(batch, ids):
            assert torch.all(values == i)
            seen[i] = values.shape
    assert set(seen) == {0, 1, 2, 3, 7}
    assert seen[7] == (3, 10, 10)


def test_loader_bounds_native_pixels_before_worker_prefetch_and_preserves_tail(tmp_path):
    shapes = [(600, 500), (600, 500), (300, 200), (1400, 1000), (300, 200)]
    paths = []
    for i, shape in enumerate(shapes):
        path = tmp_path/f'{i}.png'
        Image.new('RGB', shape).save(path)
        paths.append(path)
    batches = list(PixelBatches(paths, {'mode': 'native'}, 32, 600_000))
    assert batches == [[0, 1], [2], [3], [4]]
    assert [i for batch in batches for i in batch] == list(range(5))
    # A single image larger than the budget is retained, never resized/dropped.
    assert batches[2] == [3]


def test_square_loader_budget_uses_transformed_size_not_large_source(tmp_path):
    paths = []
    for i in range(5):
        path = tmp_path/f'{i}.png'
        Image.new('RGB', (1400, 1000)).save(path)
        paths.append(path)
    assert list(PixelBatches(paths, {'mode': 'square', 'size': 320}, 32, 210_000)) == [[0,1],[2,3],[4]]


def test_completed_cache_reuse_is_read_only_and_requires_unchanged_model(tmp_path):
    paths = [tmp_path/'image.png']
    Image.new('RGB', (20, 20)).save(paths[0])
    old = dict(run_root=str(tmp_path/'old'), methods={'cosplace': dict(
        weights_sha256='same', dim=2, recipe={'mode':'native'})}, sources={'public':'same'},
        implementation={'reproduction/comparison_eval.py':'old-loader', 'models.py':'same'},
        benchmark_config={}, expected_protocols={})
    old_config = tmp_path/'old.json'
    old_config.write_text(json.dumps(old))
    ident = identity(paths, old, 'cosplace', 'gallery')
    target = tmp_path/'old/cache/cosplace'/json_sha256(ident)/'features.npy'
    array, _ = evaluate.open_feature_cache(target, ident)
    array[:] = [[1., 0.]]
    array.flush()
    del array
    evaluate.atomic_json(target.with_suffix('.progress.json'), dict(rows=1, total=1,
        identity_sha256=json_sha256(ident), feature_sha256=sha256(target)))
    before = {p.name:p.read_bytes() for p in target.parent.iterdir()}
    new = dict(old, run_root=str(tmp_path/'new'), compatible_cache_configs=[str(old_config)],
               implementation={'reproduction/comparison_eval.py':'bounded-loader','models.py':'same'})
    assert feature_path(paths, new, 'cosplace', 'gallery') == (target, ident)
    assert before == {p.name:p.read_bytes() for p in target.parent.iterdir()}
    new['implementation']['models.py'] = 'changed-model'
    with pytest.raises(ValueError, match='only the loader'):
        feature_path(paths, new, 'cosplace', 'gallery')


@pytest.mark.parametrize('values', [torch.full((2, 4), float('nan')),
                                  torch.zeros(2, 4), torch.ones(2, 3)])
def test_invalid_descriptors_are_rejected(values):
    with pytest.raises(ValueError):
        checked_output(values, 2, 4)


def test_excluded_methods_cannot_be_selected():
    assert 'npr' not in METHODS and 'adaptvpr' not in METHODS
    assert len(METHODS) == 7


def test_partial_result_has_no_average_and_literature_html_is_preserved(tmp_path):
    report = tmp_path / 'report'
    report.mkdir()
    (report / '对比结果.json').write_text(json.dumps({'rows': []}))
    (report / '对比表.html').write_text('literature-stays<script>const report={};const fmt=x=>x;</script>')
    target = tmp_path / 'run' / 'cosplace'
    target.mkdir(parents=True)
    (target / 'summary.json').write_text(json.dumps({'status': 'running',
        'results': {'one_protocol': {'R@1': 12.}}, 'macro_average': None}))
    config = {'report_dir': str(report), 'run_root': str(tmp_path/'run'), 'methods': {
        'cosplace': {'label': 'CosPlace', 'dim': 2048, 'note': 'frozen'}}}
    refresh_report(config)
    row = json.loads((report/'对比结果.json').read_text())['rows'][0]
    assert row['best'] is None and row['last'] is None
    assert row['measured_protocols']['one_protocol']['R@1'] == 12.
    assert (report/'对比表.html').read_text().startswith('literature-stays')
