"""Fixed-checkpoint comparison on the SF-XL night466 gallery and Night2Day pairs."""
import json
from pathlib import Path

import numpy as np
import torch

from reproduction.asym_model import EfficientViTBoQ, GalleryBoQ
from reproduction.benchmarks import Benchmark, checked_positives, sha256
from reproduction.evaluate import (atomic_json, cache_complete, exact_topk, extract_features,
    feature_identity, load_inference_checkpoint, validate_inference_checkpoint)
from reproduction.feature_io import BoundedFeatureRows
from reproduction.monitoring import TrainingLogger
from reproduction.night_backfill import checked_metrics

PAIR = Path('runs/camera_guard_pair')
OUT = PAIR / 'extra_night_evaluation'


def sfxl():
    directory = Path('runs/shared/sfxl_night466')
    manifest = directory / 'manifest.json'
    protocol = json.loads((directory / 'protocol.json').read_text())
    assert sha256(manifest) == protocol['manifest_sha256']
    rows = json.loads(manifest.read_text())
    root = Path(protocol['root'])
    index = {row['id']: i for i, row in enumerate(rows['references'])}
    refs = [root / row['path'] for row in rows['references']]
    queries = [root / row['path'] for row in rows['queries']]
    gt = [np.array([index[p] for p in row['positives']]) for row in rows['queries']]
    assert len(refs) == len(index) == 62830 and len(queries) == 466
    return Benchmark('sfxl_night466', root, refs, queries,
        checked_positives(gt, len(refs), len(queries)), protocol, {str(manifest): sha256(manifest)})


def night2day():
    root = Path('/home/admin123/github/datasets/night2day')
    dirs = root / 'exported_images'
    refs = sorted((dirs / 'day').glob('*.png'))
    queries = sorted((dirs / 'night').glob('*.png'))
    names = [f'{i:05d}.png' for i in range(20120)]
    assert [p.name for p in refs] == [p.name for p in queries] == names
    # A gallery may contain the very same exported white-light frame repeatedly.
    # Count any byte-identical copy of the paired frame as correct.
    hashes = [sha256(p) for p in refs]
    groups = {}
    for i, h in enumerate(hashes):
        groups.setdefault(h, []).append(i)
    return Benchmark('night2day_paired', root, refs, queries,
        [np.array(groups[h]) for h in hashes], dict(positive='paired export row or byte-identical day PNG',
        unique_day_frames=len(groups), scope='paired image diagnostic; camera IDs unavailable'),
        {'dataset_infos.json': sha256(root / 'dataset_infos.json')})


def features(paths, target, config, digest, checkpoint, logger):
    role = 'gallery_teacher' if checkpoint is None else 'query_student'
    ident = feature_identity(paths, config, digest, role)
    if cache_complete(target, ident):
        return
    if checkpoint is None:
        model = GalleryBoQ(config)
    else:
        state = load_inference_checkpoint(checkpoint)
        validate_inference_checkpoint(state, config, sha256(config['teacher_weights']))
        model = EfficientViTBoQ(config, pretrained=False)
        model.load_state_dict(state['model'], strict=True)
    extract_features(model.float().cuda().eval(), paths, target, ident, config, 'cuda',
        64, 6, logger, target.parent.name + '/' + target.stem)


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    registry = json.loads((PAIR / 'registry.json').read_text())
    cfg = json.loads((PAIR / 'guard.json').read_text())
    teacher = sha256(cfg['teacher_weights'])
    assert teacher == registry['teacher_sha256']
    with TrainingLogger(config={'task': 'camera pair extra night evaluation'}) as logger:
        for bench in (sfxl(), night2day()):
            dest = OUT / bench.name
            dest.mkdir(exist_ok=True, parents=True)
            atomic_json(dest / 'manifest.json', bench.describe())
            gallery = dest / 'gallery.npy'
            features(bench.references, gallery, cfg, teacher, None, logger)
            hits = {}
            result = {}
            for arm, spec in registry['models'].items():
                ck = Path(spec['checkpoint'])
                digest = sha256(ck)
                assert digest == spec['checkpoint_sha256']
                query = dest / (arm + '.npy')
                features(bench.queries, query, cfg, digest, ck, logger)
                with BoundedFeatureRows(gallery) as refs, BoundedFeatureRows(query) as queries:
                    pred, _ = exact_topk(refs, queries, 10, 64, 4096, 'cuda', reference_bank='auto')
                metrics, hits[arm] = checked_metrics(pred, bench)
                result[arm] = dict(metrics_percent=metrics, checkpoint_sha256=digest)
                np.save(dest / (arm + '_top10.npy'), pred)
                np.save(dest / (arm + '_hits.npy'), hits[arm])
            a, b = hits['v1'][:, 0], hits['guard'][:, 0]
            result.update(improved=int((b & ~a).sum()), regressed=int((a & ~b).sum()),
                          query_count=len(a), gallery_count=len(bench.references))
            atomic_json(dest / 'comparison.json', result)
            print(bench.name, result, flush=True)


if __name__ == '__main__':
    main()
