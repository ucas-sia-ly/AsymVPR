"""Score exact image pairs and validate the current DINO-only fixed decision rules."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from .selection import HERE, RECEIPT, publish, select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    replay = commands.add_parser('select', help='build the filtered training manifest and configuration')
    replay.add_argument('--config', type=Path, default=Path('configs/mobilevitv2/night.json'))
    replay.add_argument('--scores', type=Path, required=True, help='complete DINO-only v2 score file')
    replay.add_argument('--output-dir', type=Path, default=Path('runs/reproduce_mobilevitv2/drop_reject'))
    calibration = commands.add_parser('calibrate', help='validate fixed DINO-only operating rules on training controls')
    calibration.add_argument('--output', type=Path, help='optional verified calibration JSON')
    score = commands.add_parser('score', help='run geometry, weather and content checks on images')
    inputs = score.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--records', type=Path, help='records.jsonl from a training snapshot')
    inputs.add_argument('--release-root', type=Path, help='published release with manifest.jsonl and pairs/')
    score.add_argument('--gsv-root', type=Path, help='resolve relocated release sources under Images/CITY')
    score.add_argument('--dino-repo', type=Path, required=True)
    score.add_argument('--dino-checkpoint', type=Path, required=True)
    score.add_argument('--output', type=Path, required=True, help='new uncompressed .jsonl file')
    score.add_argument('--sample-id', help='score one pair for an installation check')
    score.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    args = parser.parse_args()
    if args.command == 'select':
        print(json.dumps(select(args.config, args.scores, args.output_dir), indent=2))
    elif args.command == 'calibrate':
        from . import policy
        with gzip.open(HERE/'controls.jsonl.gz', 'rt') as stream:
            fitted = policy.validate_controls(map(json.loads, stream), 0.05, min_pairs=20)
        data = (json.dumps(fitted, indent=2, allow_nan=False) + '\n').encode()
        digest = hashlib.sha256(data).hexdigest()
        if digest != RECEIPT['calibration_sha256']:
            raise ValueError(f'Calibration differs from frozen detector: {digest}')
        if args.output:
            publish(args.output, data)
        print(f'Verified calibration: {digest}')
    else:
        from .scoring import score_records
        score_records(args)


if __name__ == '__main__':
    main()
