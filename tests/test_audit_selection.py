import gzip
import json
from pathlib import Path

import pytest

from audit.selection import RECEIPT, file_sha, select


def dataset(tmp_path):
    records, scores = [], []
    for sid, split, geom, weather, content in (
        ('a', 'train', 'pass', 'pass', 'unknown'), ('b', 'train', 'pass', 'pass', 'pass'),
        ('c', 'val', 'pass', 'pass', 'pass'), ('d', 'train', 'reject', 'pass', 'unknown'),
        ('e', 'train', 'pass', 'reject', 'pass'), ('f', 'train', 'pass', 'pass', 'reject'),
    ):
        records.append(dict(sample_id=sid, split=split, source_sha256=sid*64, night_sha256='0'*64))
        scores.append(dict(sample_id=sid, geometry=geom, weather=weather, content=content,
                           content_version='content_safety_dino_v2',
                           content_calibration_sha256=RECEIPT['calibration_sha256'],
                           source_sha256=sid*64, output_sha256='0'*64))
    snapshot = tmp_path / 'records.jsonl'
    snapshot.write_text(''.join(json.dumps(r)+'\n' for r in records))
    (tmp_path/'summary.json').write_text(json.dumps(dict(manifest_sha256=file_sha(snapshot), train=5, val=1)))
    config = tmp_path/'base.json'
    config.write_text(json.dumps(dict(input_dir=str(tmp_path), night_batch_size=2, epochs=3,
                                     gate_cos_min=.2, gate_cos_span=.5, max_night_weight=.5)))
    return config, scores


def score_file(path, scores):
    with gzip.open(path, 'wt') as stream:
        for row in scores:
            stream.write(json.dumps(row)+'\n')
    return path


def test_replay_preserves_unknown_and_validation(tmp_path):
    cfg, scores = dataset(tmp_path)
    output = tmp_path/'study'
    path = score_file(tmp_path/'scores.gz', reversed(scores))
    result = select(cfg, path, output)
    assert select(cfg, path, output) == result
    assert result['train'] == 2 and result['val'] == 1 and result['steps'] == 3
    config = json.loads((output/'night.json').read_text())
    selection = Path(config['train_selection'])
    assert file_sha(selection) == config['train_selection_sha256']
    assert json.loads(selection.read_text())['allowed_sample_ids'] == ['a', 'b']
    assert config['night_loss_weight'] == .5
    assert config['fixed_night_teacher_weight'] == .7
    assert not {'gate_cos_min', 'gate_cos_span', 'max_night_weight'} & config.keys()


@pytest.mark.parametrize('defect', ['duplicate', 'missing_val', 'different_pair', 'extra', 'invalid', 'snapshot'])
def test_bad_evidence_never_publishes_selection(tmp_path, defect):
    cfg, scores = dataset(tmp_path)
    if defect == 'duplicate':
        scores.append(scores[0])
    elif defect == 'missing_val':
        del scores[2]
    elif defect == 'different_pair':
        scores[0]['output_sha256'] = 'f'*64
    elif defect == 'extra':
        scores.append(dict(scores[0], sample_id='extra'))
    elif defect == 'invalid':
        scores[0]['content'] = 'pending'
    else:
        with (tmp_path/'records.jsonl').open('a') as stream:
            stream.write(' ')
    with pytest.raises(ValueError):
        select(cfg, score_file(tmp_path/'scores.gz', scores), tmp_path/'study')
    assert not (tmp_path/'study/night.json').exists()


@pytest.mark.parametrize('field,value', [('content_version', 'content_safety_v4.2'),
                                         ('content_calibration_sha256', '0'*64)])
def test_historical_scores_are_rejected(tmp_path, field, value):
    cfg, scores = dataset(tmp_path)
    scores[0][field] = value
    with pytest.raises(ValueError, match='DINO-only v2'):
        select(cfg, score_file(tmp_path/'scores.gz', scores), tmp_path/'study')
    assert not (tmp_path/'study/night.json').exists()
