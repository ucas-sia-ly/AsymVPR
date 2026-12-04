"""Bind full quality decisions to the exact paired images and training split."""
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
SCORES = HERE / 'scores.jsonl.gz'
RECEIPT = json.loads((HERE / 'receipt.json').read_text())


def file_sha(path):
    with Path(path).open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
        return digest.hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2) + '\n').encode()


def publish(path, data):
    """Atomically publish or reuse an identical immutable file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(data)
            tmp.flush()
            try:
                os.link(tmp.name, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise ValueError(f'Existing artifact differs: {path}')
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def select(config, scores, output_dir):
    cfg = json.loads(config.read_text())
    snapshot = Path(cfg['input_dir']) / 'records.jsonl'
    summary = json.loads(snapshot.with_name('summary.json').read_text())
    decisions = {}
    score_hash = hashlib.sha256()
    opener = gzip.open if scores.suffix == '.gz' else open
    with opener(scores, 'rb') as stream:
        for line in stream:
            score_hash.update(line)
            row = json.loads(line)
            key = row['sample_id']
            if key in decisions or not key:
                raise ValueError(f'Duplicate or empty audit ID: {key}')
            if (row['geometry'] not in ('pass', 'reject') or row['weather'] not in ('pass', 'reject')
                    or row['content'] not in ('pass', 'unknown', 'reject')):
                raise ValueError(f'Invalid audit decision: {key}')
            decisions[key] = row
    scores_sha = score_hash.hexdigest()
    if scores.resolve() == SCORES and scores_sha != RECEIPT['scores_sha256']:
        raise ValueError('Frozen audit checksum mismatch')
    snapshot_hash = hashlib.sha256()
    splits, content = Counter(), Counter()
    membership = []
    allowed = []
    with snapshot.open('rb') as stream:
        for line in stream:
            snapshot_hash.update(line)
            row = json.loads(line)
            key = row['sample_id']
            audit = decisions.pop(key, None)
            if (audit is None or audit['source_sha256'] != row['source_sha256']
                    or audit['output_sha256'] != row['night_sha256']):
                raise ValueError(f'Missing, duplicate or mismatched pair: {key}')
            split = row['split']
            if split not in ('train', 'val'):
                raise ValueError(f'Invalid split for {key}: {split}')
            membership.append((key, split))
            splits[split] += 1
            if (split == 'train' and audit['geometry'] == audit['weather'] == 'pass'
                    and audit['content'] != 'reject'):
                allowed.append(key)
                content[audit['content']] += 1
    if decisions or not allowed or any(splits[k] != summary[k] for k in ('train', 'val')):
        raise ValueError('Audit coverage or snapshot split counts differ')
    if snapshot_hash.hexdigest() != summary['manifest_sha256']:
        raise ValueError('Snapshot does not match its receipt')
    allowed.sort()
    result = dict(allowed_sample_ids=allowed, content_status=content,
                  source_snapshot_sha256=snapshot_hash.hexdigest(), scores_sha256=scores_sha)
    if scores_sha == RECEIPT['scores_sha256']:
        split_bytes = json.dumps(sorted(membership), separators=(',', ':')).encode()
        if hashlib.sha256(split_bytes).hexdigest() != RECEIPT['split_sha256']:
            raise ValueError('Snapshot split differs from the original release split')
        if hashlib.sha256('\n'.join(allowed).encode()).hexdigest() != RECEIPT['membership_sha256']:
            raise ValueError('Training membership differs from historical drop_reject')
        result['historical_selection_sha256'] = RECEIPT['historical_selection_sha256']
    data = json_bytes(result)
    selection = output_dir / 'train_selection.json'
    steps = math.ceil(len(allowed) / cfg['night_batch_size']) * cfg['epochs']
    cfg.update(experiment='mobilevitv2_drop_reject', output_dir=str(output_dir / 'night/train'),
               train_selection=str(selection), train_selection_sha256=hashlib.sha256(data).hexdigest(),
               total_optimizer_steps=steps, night_loss_weight=0.5)
    publish(selection, data)
    publish(output_dir / 'night.json', json_bytes(cfg))
    return dict(train=len(allowed), content=content, val=splits['val'], steps=steps,
                train_selection_sha256=cfg['train_selection_sha256'])
