"""Re-score the canonical night image and its exact daytime source."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image
import torch

from . import features, policy
from .quality import NightQualityVerifier
from .selection import HERE, RECEIPT, file_sha


def load_detector(args):
    calibration = HERE / 'calibration.json'
    if file_sha(calibration) != RECEIPT['calibration_sha256']:
        raise ValueError('Frozen calibration checksum mismatch')
    cal = json.loads(calibration.read_text())
    if not cal['usable'] or file_sha(policy.__file__) != cal['decision_implementation_sha256']:
        raise ValueError('Content classifier differs from the validated calibration')
    pipeline = cal['feature_pipeline']
    if file_sha(features.__file__) != RECEIPT['feature_implementation_sha256']:
        raise ValueError('Frozen DINO signal implementation differs')
    policy.compatible_feature_pipeline(pipeline)
    expected = pipeline['provider']
    provider = features.FrozenDINOProvider(args.dino_repo, args.dino_checkpoint,
                                           expected['architecture'], args.device)
    if {**provider.definition, 'repository': expected['repository']} != expected:
        raise ValueError('DINO code, checkpoint or PyTorch version differs from calibration')
    provider.definition = dict(expected)
    return cal, provider


def score_pair(row, verifier, cal, provider):
    sid = row['sample_id']
    if file_sha(row['source_path']) != row['source_sha256'] or file_sha(row['night_path']) != row['night_sha256']:
        raise ValueError(f'Image hashes differ from snapshot: {sid}')
    seed = int(features.digest(sid)[:8], 16) % 2147483647
    torch.manual_seed(seed)
    np.random.seed(seed)
    cv2.setRNGSeed(seed)
    with Image.open(row['source_path']) as source, Image.open(row['night_path']) as night:
        base = verifier.evaluate(source.convert('RGB'), night.convert('RGB'), 'night')
    bound = dict(row, output_path=row['night_path'], output_sha256=row['night_sha256'],
                 base_quality_passed=base['passed'], estimated_H=base['estimated_H'],
                 matcher_image_size=base['matcher_image_size'])
    signals = None
    if base['passed']:
        pipeline = cal['feature_pipeline']
        signals = features.pair_signals(bound, provider, pipeline['side'], pipeline['search_radius'])
    decision = policy.audit_pair(bound, signals, cal)
    if any(reason.startswith('invalid_required_evidence') for reason in decision['reasons']):
        raise ValueError(f'Malformed detector evidence for {sid}: {decision["reasons"]}')
    return dict(sample_id=sid, city=row['city'], place_id=row['place_id'], style_id=row['style_id'],
                source_sha256=row['source_sha256'], output_sha256=row['night_sha256'],
                geometry='pass' if base['geometry_ok'] else 'reject',
                weather='pass' if base['weather_ok'] else 'reject', content=decision['decision'],
                content_version=policy.VERSION, content_calibration_sha256=file_sha(HERE/'calibration.json'),
                evidence_origin='rescored', base_reasons=base['rejection_reasons'],
                content_reasons=decision['reasons'])


def input_records(args):
    if args.records:
        if args.gsv_root:
            raise ValueError('--gsv-root applies to --release-root')
        with args.records.open() as stream:
            yield from map(json.loads, stream)
        return
    root = args.release_root
    manifest = root / 'manifest.jsonl'
    receipt = json.loads((root / 'complete.json').read_text())
    if receipt['manifest_sha256'] != file_sha(manifest) or receipt['count'] != receipt['expected']:
        raise ValueError('Night release differs from its completion receipt')
    count = 0
    with manifest.open() as stream:
        for row in map(json.loads, stream):
            count += 1
            city, place = row['city'], row['place_id']
            if Path(city).name != city or city in ('', '.', '..') or type(place) is not int or place < 0:
                raise ValueError('Invalid city or place in release')
            pair = root / 'pairs' / city / str(place)
            source = (args.gsv_root / 'Images' / city / Path(row['source_path']).name
                      if args.gsv_root else pair / 'source.jpg')
            yield dict(row, source_path=source, night_path=pair / 'night.png', night_sha256=row['output_sha256'])
    if count != receipt['count']:
        raise ValueError('Night release count differs from receipt')


def score_records(args):
    if args.output.suffix != '.jsonl' or args.output.exists():
        raise ValueError('Choose a new .jsonl output')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(2)
    cal, provider = load_detector(args)
    verifier = NightQualityVerifier(args.device)
    seen = set()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', dir=args.output.parent, delete=False) as tmp:
        try:
            with torch.inference_mode():
                for row in input_records(args):
                    sid = row['sample_id']
                    if args.sample_id and sid != args.sample_id:
                        continue
                    if sid in seen:
                        raise ValueError(f'Duplicate sample in snapshot: {sid}')
                    seen.add(sid)
                    result = score_pair(row, verifier, cal, provider)
                    tmp.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
                    if len(seen) % 100 == 0:
                        print(f'Scored {len(seen)} pairs', flush=True)
            if not seen:
                raise ValueError('No matching records')
            tmp.flush()
            os.link(tmp.name, args.output)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    print(f'Scored {len(seen)} pairs: {args.output}')
