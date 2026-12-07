"""Generate fixed-target controls from the completed adaptive student's training pairs."""
import argparse
import json
from pathlib import Path

import torch

from reproduction.benchmarks import sha256
from reproduction.data import atomic_json
from reproduction.feature_io import BoundedFeatureRows
from reproduction.night_data import load_records
from reproduction.night_objective import mix_night_target


def prepare(baseline, output):
    config = json.loads(baseline.read_text())
    completed = json.loads((Path(config['output_dir'])/'completed.json').read_text())
    if completed['config'] != config or completed['status'] != 'completed' or config.get('fixed_night_teacher_weight') is not None:
        raise ValueError('Expected the completed adaptive control')
    rows = load_records(config, 'train')
    all_rows = load_records(config, 'all')
    lookup = {r['night_path']: i for i, r in enumerate(all_rows)}
    total = 0.
    with BoundedFeatureRows(Path(config['base_cache'])/'train_features.npy') as day, BoundedFeatureRows(config['night_teacher_cache']) as night:
        for start in range(0, len(rows), 128):
            group = rows[start:start+128]
            teacher_night = torch.from_numpy(night[[lookup[r['night_path']] for r in group]])
            teacher_day = torch.from_numpy(day[[r['source_index'] for r in group]])
            _, weights, _ = mix_night_target(teacher_night, teacher_day, gate_cos_min=config['gate_cos_min'],
                gate_cos_span=config['gate_cos_span'], max_night_weight=config['max_night_weight'])
            total += weights.double().sum().item()
    mean = total/len(rows)
    if not 0 < mean < config['max_night_weight']:
        raise ValueError('Unexpected training-set gate mean')
    output.mkdir(parents=True, exist_ok=True)
    receipt = dict(pairs=len(rows), fixed_mean=mean, selection_sha256=config['train_selection_sha256'],
                   adaptive_config_sha256=sha256(baseline), adaptive_run=str(baseline.parent))
    atomic_json(output/'mean.json', receipt)
    for name, weight in [('A_day', 0.), ('B_night', 1.), ('C_mean', mean)]:
        root = output/name
        root.mkdir(exist_ok=True)
        arm = dict(config, experiment='mobilevitv2_target_'+name, output_dir=str(root/'night/train'),
                   fixed_night_teacher_weight=weight)
        atomic_json(root/'night.json', arm)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    prepare(args.baseline, args.output)
