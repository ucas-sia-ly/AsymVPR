"""CPU checks for protocol integrity, safe result reuse and evaluation-only mode."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pytest

from reproduction.benchmarks import Benchmark, json_sha256, sha256
from reproduction.night_benchmarks import load_protocol, tokyo_night_layout
from reproduction.conditional_chain_eval import checked_metrics


def seal(path, body):
    path.write_text(json.dumps(dict(body, record_sha256=json_sha256(body))))


def test_protocol_checks_receipt_sources_and_original_image_bytes(tmp_path):
    source = tmp_path / 'poses.txt'; source.write_text('verified source')
    refs = [tmp_path / 'ref.jpg']; query = tmp_path / 'night.jpg'
    for p in refs + [query]:
        p.write_bytes(b'original pixels')
    record = dict(name='night', root=str(tmp_path), references=list(map(str, refs)),
        queries=[str(query)], positives=[[0]], protocol={'condition': 'night'},
        source_files={str(source): sha256(source)}, image_sha256={str(query): sha256(query)})
    path = tmp_path / 'protocol.json'; seal(path, record)
    got = load_protocol(path)
    assert got.name == 'night' and got.positives[0].tolist() == [0]
    query.write_bytes(b'changed image')
    with pytest.raises(ValueError, match='image mapping bytes changed'):
        load_protocol(path)
    query.write_bytes(b'original pixels'); source.write_text('changed source')
    with pytest.raises(ValueError, match='source changed'):
        load_protocol(path)
    source.write_text('verified source')
    changed = dict(record, positives=[[1]]); seal(path, changed)
    with pytest.raises(ValueError, match='Invalid or empty ground truth'):
        load_protocol(path)
    path.write_text(path.read_text().replace('"night"', '"day"'))
    with pytest.raises(ValueError, match='receipt checksum'):
        load_protocol(path)


def tiny_benchmark(root):
    refs = [root / f'r{i}.jpg' for i in range(10)]
    qs = [root / 'q.jpg']
    for p in refs + qs:
        p.write_bytes(b'fixture image')
    return Benchmark('tiny_night', root, refs, qs, [np.array([0])], {'condition': 'night'}, {})


def test_actual_predictions_define_recall_and_invalid_indices_are_rejected(tmp_path):
    b = tiny_benchmark(tmp_path)
    pred = np.array([[9, 0, 1, 2, 3, 4, 5, 6, 7, 8]])
    metrics, hits = checked_metrics(pred, b)
    assert metrics == {'R@1': 0., 'R@5': 100., 'R@10': 100.}
    assert hits.tolist() == [[False, True, True]]
    pred[0, 0] = 10
    with pytest.raises(ValueError, match='Top-10'):
        checked_metrics(pred, b)


class TokyoNightTests(unittest.TestCase):
    def test_csv_labels_and_official_mat_ids_map_reordered_prediction_rows(self):
        from scipy.io import savemat
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            official_refs = []
            for i in range(10):
                path = root / f'database_gsv_vga/g{i}.png'
                path.parent.mkdir(exist_ok=True); path.write_bytes(b'fixture')
                official_refs.append(path.resolve())
            queries = []
            for name, label in [('day.jpg', 'D'), ('night.jpg', 'N')]:
                path = root / 'queries' / name
                path.parent.mkdir(exist_ok=True); path.write_bytes(b'fixture'); queries.append(path.resolve())
                path.with_suffix('.csv').write_text(f'{name},0,0,x,x,{label},x,0,0\n')
            mat = root / 'official.mat'
            savemat(mat, dict(dbStruct=dict(whichSet='test', posDistThr=25., posDistSqThr=625.,
                dbImageFns=np.asarray([f'g{i}.jpg' for i in range(10)], dtype=object),
                qImageFns=np.asarray(['night.jpg', 'day.jpg'], dtype=object),
                utmDb=np.asarray([np.arange(10) * 100., np.zeros(10)]),
                utmQ=np.asarray([[0., 100.], [0., 0.]]))))
            source = root / 'source.json'
            source.write_text(json.dumps(dict(dataset='Tokyo247', split='test', mat_sha256=sha256(mat),
                night_label_rule='queries/<qImageFn stem>.csv, column 6 (zero-based index 5) == N',
                gallery_count=10, official_full_query_count=2, night_query_count=1, night_ids=['night.jpg'])))
            bench = Benchmark('tokyo247', root, official_refs[::-1], queries,
                              [np.asarray([8]), np.asarray([9])], {}, {})
            result = tokyo_night_layout(bench, source, mat)
            self.assertEqual(result['indices'], [1])
            self.assertEqual(result['ids'], ['night.jpg'])
            self.assertEqual(result['positives'][0].tolist(), [9])
