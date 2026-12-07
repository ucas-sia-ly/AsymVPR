"""Score current DINO-only content with hash-bound cached geometry and weather."""
import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import sqlite3
import time

import numpy as np
import torch

from audit import features, policy
from audit.scoring import load_detector
from audit.selection import HERE, RECEIPT, file_sha, json_bytes, publish
from reproduction.data import atomic_json
from reproduction.monitoring import TrainingLogger
from reproduction.night_data import load_records


STOP = False


def request_stop(*_):
    global STOP
    STOP = True


def cached_base(connection, row):
    pair = (row['source_sha256'], row['night_sha256'])
    result = connection.execute('SELECT payload FROM evidence WHERE src=? AND out=?', pair).fetchone()
    if result is None:
        raise ValueError(f'Missing exact-pair base evidence: {row["sample_id"]}')
    evidence = json.loads(result[0])
    if (evidence.get('source_sha256'), evidence.get('output_sha256')) != pair:
        raise ValueError(f'Cached payload hashes disagree: {row["sample_id"]}')
    base = dict(evidence['base'])
    if any(type(base.get(key)) is not bool for key in ('geometry_ok', 'weather_ok')):
        raise ValueError('Cached base decisions must be booleans')
    base['passed'] = base['geometry_ok'] and base['weather_ok']
    if base.get('matcher_image_size') != 512 or base.get('matcher_name') != 'superpoint-lightglue':
        raise ValueError('Unexpected cached geometry pipeline')
    if base['geometry_ok']:
        matches, inliers = base['num_matched'], base['num_inliers']
        displacement = base['estimated_H_grid_displacement_median_px']
        if (type(matches) is not int or type(inliers) is not int or matches < 16
                or not 0 <= inliers <= matches or inliers / matches < .70
                or not math.isfinite(displacement) or not 0 <= displacement <= 32):
            raise ValueError('Cached geometry pass lacks valid match evidence')
        features.normalized_homography(base)
    if base['weather_ok']:
        values = [base['weather_generated_logit'], base['weather_shift']]
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError('Cached weather pass lacks positive night contrast and shift')
    return base, evidence.get('origin', 'cached_base')


def score(row, base, origin, calibration, provider):
    sid = row['sample_id']
    for path, expected in ((row['source_path'], row['source_sha256']),
                           (row['night_path'], row['night_sha256'])):
        if file_sha(path) != expected:
            raise ValueError(f'Image bytes differ from snapshot: {sid}')
    seed = int(features.digest(sid)[:8], 16) % 2147483647
    torch.manual_seed(seed)
    np.random.seed(seed)
    bound = dict(row, output_path=row['night_path'], output_sha256=row['night_sha256'],
                 base_quality_passed=base['passed'], estimated_H=base.get('estimated_H'),
                 matcher_image_size=base['matcher_image_size'])
    signals = None
    if base['passed']:
        pipeline = calibration['feature_pipeline']
        signals = features.pair_signals(bound, provider, pipeline['side'], pipeline['search_radius'])
    decision = policy.audit_pair(bound, signals, calibration)
    if any(reason.startswith('invalid_required_evidence') for reason in decision['reasons']):
        raise ValueError(f'Malformed content evidence: {sid}: {decision["reasons"]}')
    return dict(sample_id=sid, city=row['city'], place_id=row['place_id'], style_id=row['style_id'],
                source_sha256=row['source_sha256'], output_sha256=row['night_sha256'],
                geometry='pass' if base['geometry_ok'] else 'reject',
                weather='pass' if base['weather_ok'] else 'reject', content=decision['decision'],
                content_version=policy.VERSION, content_calibration_sha256=RECEIPT['calibration_sha256'],
                evidence_origin='cached_base_current_dino', base_evidence_origin=origin,
                base_reasons=base['rejection_reasons'], content_reasons=decision['reasons'],
                content_diagnostics=decision.get('diagnostics'))


def partial_records(path, rows):
    """A crash can leave only the final append incomplete; earlier bytes stay intact."""
    result = []
    if not path.exists():
        return result
    with path.open('rb+') as stream:
        offset = 0
        for line in stream:
            if not line.endswith(b'\n'):
                stream.truncate(offset)
                break
            record = json.loads(line)
            index = len(result)
            if index >= len(rows):
                raise ValueError('Partial score file has extra records')
            row = rows[index]
            if (record.get('sample_id') != row['sample_id']
                    or record.get('source_sha256') != row['source_sha256']
                    or record.get('output_sha256') != row['night_sha256']
                    or record.get('content_version') != policy.VERSION
                    or record.get('content_calibration_sha256') != RECEIPT['calibration_sha256']):
                raise ValueError('Partial score identity differs from current pair or detector')
            result.append(record)
            offset += len(line)
    return result


def review(args):
    if args.output.suffix != '.jsonl':
        raise ValueError('Output must be a .jsonl file')
    config = json.loads(args.config.read_text())
    rows = load_records(config, 'all')
    if not rows or len({r['sample_id'] for r in rows}) != len(rows):
        raise ValueError('Expected a complete snapshot with unique sample IDs')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    prefix = args.output.with_suffix('')
    partial = Path(str(prefix)+'.partial.jsonl')
    manifest = Path(str(prefix)+'.identity.json')
    progress = Path(str(prefix)+'.progress.json')
    identity = dict(stage='audit_dino_only', count=len(rows), method=policy.VERSION,
                    config_sha256=file_sha(args.config),
                    snapshot_sha256=file_sha(Path(config['input_dir'])/'records.jsonl'),
                    evidence_sha256=file_sha(args.evidence), calibration_sha256=RECEIPT['calibration_sha256'],
                    feature_sha256=file_sha(features.__file__), policy_sha256=file_sha(policy.__file__),
                    runner_sha256=file_sha(__file__), dino_checkpoint_sha256=file_sha(args.dino_checkpoint),
                    device=args.device)
    with Path(str(prefix)+'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(manifest, json_bytes(identity))
        if args.output.exists():
            done = json.loads(progress.read_text())
            if (done['status'] not in ('ready', 'complete') or done['total_pairs'] != len(rows)
                    or done['scored_pairs'] != len(rows) or done['scores_sha256'] != file_sha(args.output)):
                raise ValueError('Completed output identity differs')
            done['status'] = 'complete'
            atomic_json(progress, done)
            partial.unlink(missing_ok=True)
            print(f'Already complete: {args.output}', flush=True)
            return
        connection = sqlite3.connect(args.evidence.resolve().as_uri()+'?mode=ro', uri=True)
        connection.execute('BEGIN')
        try:
            bases = [cached_base(connection, row) for row in rows]
        finally:
            connection.close()
        calibration, provider = load_detector(args)
        previous = partial_records(partial, rows)
        counts = Counter(r['content'] for r in previous)
        initial, started = len(previous), time.monotonic()
        metadata = dict(identity, progress_unit='audited image pairs; no optimizer updates')
        with TrainingLogger(config=metadata, total_steps=len(rows)) as logger, partial.open('a') as stream:
            with torch.inference_mode():
                for row, (base, origin) in zip(rows[initial:], bases[initial:]):
                    if STOP or (args.max_pairs is not None and len(previous) >= args.max_pairs):
                        break
                    record = score(row, base, origin, calibration, provider)
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False)+'\n')
                    stream.flush()
                    previous.append(record)
                    counts[record['content']] += 1
                    count = len(previous)
                    if count % 100 == 0 or count == len(rows):
                        os.fsync(stream.fileno())
                        rate = (count-initial)/max(time.monotonic()-started, 1e-6)
                        logger.log(count, **{'audit/scored_pairs': count, 'audit/pairs_per_second': rate,
                            **{f'audit/content_{key}': counts[key] for key in ('pass', 'reject', 'unknown')}})
                        atomic_json(progress, dict(status='running', scored_pairs=count,
                            total_pairs=len(rows), content=dict(counts), pairs_per_second=rate))
                        print(f'Audited {count}/{len(rows)} pairs, {rate:.2f} pairs/s, {dict(counts)}', flush=True)
            stream.flush()
            os.fsync(stream.fileno())
        if len(previous) != len(rows):
            atomic_json(progress, dict(status='paused', scored_pairs=len(previous),
                                      total_pairs=len(rows), content=dict(counts)))
            print(f'Partial audit saved: {len(previous)}/{len(rows)}', flush=True)
            return
        digest = file_sha(partial)
        atomic_json(progress, dict(status='ready', scored_pairs=len(rows), total_pairs=len(rows),
                                  content=dict(counts), scores_sha256=digest))
        os.link(partial, args.output)
        partial.unlink()
        atomic_json(progress, dict(status='complete', scored_pairs=len(rows), total_pairs=len(rows),
                                  content=dict(counts), scores_sha256=digest))
        print(f'Complete audit published: {args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dino-repo', type=Path, required=True)
    parser.add_argument('--dino-checkpoint', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--max-pairs', type=int, help='pause after this many total audited pairs')
    args = parser.parse_args()
    if args.max_pairs is not None and args.max_pairs <= 0:
        parser.error('--max-pairs must be positive')
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    torch.set_num_threads(4)
    review(args)


if __name__ == '__main__':
    main()
