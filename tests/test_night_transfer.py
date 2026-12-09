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


def test_published_gallery_baseline_needs_no_training_receipt(tmp_path,monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from reproduction import conditional_chain_eval as chain
    checkpoint=tmp_path/'published.pt';checkpoint.write_bytes(b'published day model')
    benchmark=tiny_benchmark(tmp_path)
    class Model:
        def __init__(self,c):assert c['teacher_weights']==str(checkpoint)
        def cuda(self):return self
        def eval(self):return self
    def features(_root,paths,_config,_sha,role,*_args):
        target=tmp_path/(role+'.npy')
        np.save(target,np.eye(10,dtype=np.float32) if role=='gallery_teacher' else np.eye(10,dtype=np.float32)[:1])
        return target
    monkeypatch.setattr(chain,'night_protocols',lambda _:[benchmark])
    monkeypatch.setattr(chain,'models_for',lambda _:(Model,Model,Model))
    monkeypatch.setattr(chain,'configure_cuda',lambda:None)
    monkeypatch.setattr(chain,'features',features)
    monkeypatch.setattr(chain,'TrainingLogger',lambda **_:nullcontext(SimpleNamespace(log=lambda *_a,**_k:None)))
    monkeypatch.setattr(chain.evaluate,'exact_topk',lambda ref,q,*_a,**_k:(np.argsort(-(q[:]@ref[:].T),axis=1),None))
    chain.evaluate_gallery(dict(teacher_weights=str(checkpoint),image_size=322,descriptor_dim=10),tmp_path)
    result=json.loads((tmp_path/'gallery_transfer/summary.json').read_text())
    assert result['status']=='complete'
    assert result['results']['tiny_night']['day_teacher']['metrics_percent']['R@1']==100.
    assert not (tmp_path/'train/completed.json').exists()


def test_actual_predictions_define_recall_and_invalid_indices_are_rejected(tmp_path):
    b = tiny_benchmark(tmp_path)
    pred = np.array([[9, 0, 1, 2, 3, 4, 5, 6, 7, 8]])
    metrics, hits = checked_metrics(pred, b)
    assert metrics == {'R@1': 0., 'R@5': 100., 'R@10': 100.}
    assert hits.tolist() == [[False, True, True]]
    pred[0, 0] = 10
    with pytest.raises(ValueError, match='Top-10'):
        checked_metrics(pred, b)


def test_teacher_evaluation_pairs_each_checkpoint_with_its_own_gallery(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    from reproduction import conditional_chain_eval as chain

    directory = tmp_path/'train'
    directory.mkdir()
    config = dict(output_dir=str(directory), precision='16-mixed', image_size=322,
                  descriptor_dim=10, transfer_cache_dir=str(tmp_path/'shared_cache'))
    identity = dict(config=config)
    (directory/'completed.json').write_text(json.dumps(dict(steps=20, identity=identity)))
    for label, step in [('best', 10), ('last', 20)]:
        torch.save(dict(model={'fixture': torch.tensor(step)}, identity=identity, step=step),
                   directory/(label+'.pt'))
    benchmark = tiny_benchmark(tmp_path)
    calls = []

    class FixtureTeacher:
        def __init__(self, evaluation_config):
            self.path = Path(evaluation_config['teacher_weights'])

        def cuda(self):
            return self

        def eval(self):
            return self

    def fixture_features(root, paths, cfg, digest, role, model, logger, index):
        assert sha256(model.path) == digest
        assert cfg['teacher_weights'] == str(model.path) and cfg['precision'] == 'float32'
        calls.append((model.path.stem, role))
        if role == 'gallery_teacher':
            values = np.eye(10, dtype=np.float32)
        else:
            values = np.eye(10, dtype=np.float32)[[0 if model.path.stem == 'best' else 1]]
        target = tmp_path/(model.path.stem+'_'+role+'.npy')
        np.save(target, values)
        return target

    def cpu_topk(reference, query, k, *_args, **_kwargs):
        scores = query[:] @ reference[:].T
        return np.argsort(-scores, axis=1, kind='stable')[:, :k], None

    monkeypatch.setattr(chain, 'night_protocols', lambda _: [benchmark])
    monkeypatch.setattr(chain, 'configure_cuda', lambda: None)
    monkeypatch.setattr(chain, 'RetrievalTeacher', FixtureTeacher)
    monkeypatch.setattr(chain, 'TrainingLogger',
                        lambda **_: nullcontext(SimpleNamespace(log=lambda *_a, **_k: None)))
    monkeypatch.setattr(chain, 'features', fixture_features)
    monkeypatch.setattr(chain.evaluate, 'exact_topk', cpu_topk)
    chain.evaluate_teacher(dict(config, selection_config='selection/night.json'), tmp_path)
    summary = json.loads((tmp_path/'teacher_transfer/summary.json').read_text())
    assert summary['status'] == 'complete'
    assert summary['results']['tiny_night']['new_best']['metrics_percent']['R@1'] == 100.
    assert summary['results']['tiny_night']['new_last']['metrics_percent']['R@1'] == 0.
    assert calls == [('best', 'gallery_teacher'), ('best', 'teacher_query'),
                     ('last', 'gallery_teacher'), ('last', 'teacher_query')]


@pytest.mark.parametrize('student,index', [('efficientvit_b2.r224_in1k', 3),
                                         ('mobilevitv2_100.cvnets_in1k', 4)])
def test_daytime_baseline_uses_initial_student_and_frozen_teacher_without_training(
        tmp_path, monkeypatch, student, index):
    from contextlib import nullcontext
    from types import SimpleNamespace
    import torch
    from reproduction import conditional_chain_eval as chain

    teacher = tmp_path/'day_teacher.pt'
    teacher.write_bytes(b'frozen daytime gallery checkpoint')
    initial = tmp_path/'day_initial.pt'
    config = dict(output_dir=str(tmp_path/'unstarted_night/train'), init_checkpoint=str(initial),
                  teacher_weights=str(teacher), precision='float32', image_size=8,
                  descriptor_dim=10, proj_channels=5, num_queries=2, num_layers=1,
                  student_name=student, student_feature_index=index)
    provenance = dict(teacher_sha256=sha256(teacher), image_size=8, descriptor_dim=10,
                      transform=chain.evaluate.TRANSFORM, precision='float32')
    torch.save(dict(model={'initial_only': torch.tensor(123)}, config=config,
                    provenance=provenance), initial)
    benchmark = tiny_benchmark(tmp_path)
    calls = []

    class FixtureGallery:
        def __init__(self, cfg):
            assert cfg['teacher_weights'] == str(teacher)

        def cuda(self):
            return self

        def eval(self):
            return self

    class FixtureStudent(FixtureGallery):
        def __init__(self, cfg, pretrained):
            assert not pretrained and cfg['student_name'] == student

        def load_state_dict(self, state, strict):
            assert strict and list(state) == ['initial_only']
            assert state['initial_only'].item() == 123

    def fixture_features(root, paths, cfg, digest, role, model, logger, step):
        if role == 'gallery_teacher':
            assert type(model) is FixtureGallery and digest == sha256(teacher)
            values = np.eye(10, dtype=np.float32)
        else:
            assert role == 'student_query' and type(model) is FixtureStudent
            assert digest == sha256(initial)
            values = np.eye(10, dtype=np.float32)[[0]]
        calls.append(role)
        target = tmp_path/(role+'.npy')
        np.save(target, values)
        return target

    def cpu_topk(reference, query, k, *_args, **_kwargs):
        return np.argsort(-(query[:] @ reference[:].T), axis=1, kind='stable')[:, :k], None

    monkeypatch.setattr(chain, 'night_protocols', lambda _: [benchmark])
    monkeypatch.setattr(chain, 'configure_cuda', lambda: None)
    monkeypatch.setattr(chain, 'GalleryBoQ', FixtureGallery)
    monkeypatch.setattr(chain, 'RetrievalStudent', FixtureStudent)
    monkeypatch.setattr(chain, 'TrainingLogger',
                        lambda **_: nullcontext(SimpleNamespace(log=lambda *_a, **_k: None)))
    monkeypatch.setattr(chain, 'features', fixture_features)
    monkeypatch.setattr(chain.evaluate, 'exact_topk', cpu_topk)
    chain.evaluate_baseline(config, tmp_path)
    summary = json.loads((tmp_path/'baseline_transfer/summary.json').read_text())
    assert summary['status'] == 'complete' and summary['stage'] == 'baseline'
    assert summary['models'] == {'day_initial': sha256(initial)}
    assert summary['checkpoint_paths'] == {'day_initial': str(initial)}
    assert summary['teacher_sha256'] == sha256(teacher)
    assert summary['results']['tiny_night']['day_initial']['metrics_percent']['R@1'] == 100.
    assert calls == ['gallery_teacher', 'student_query']
    assert not Path(config['output_dir']).exists() and not (tmp_path/'student_transfer').exists()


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
