"""Prepare and report fixed teacher-target weights on one DINO-only split."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from audit.selection import file_sha, json_bytes, publish, select


ARMS = {'weight_020': .2, 'weight_040': .4, 'weight_060': .6, 'weight_080': .8}
METRICS = ('R@1', 'R@5', 'R@10')


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_report(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(value)
    temporary.replace(path)


def reuse_gallery(source, destination, config):
    """Link only completed fixed-teacher galleries with matching model and transform."""
    if not source.is_dir():
        return
    teacher_sha = file_sha(config['teacher_weights'])
    for folder in sorted(source.iterdir()):
        receipt = folder/'features.provenance.json'
        progress = folder/'features.progress.json'
        if not receipt.is_file() or not progress.is_file() or not (folder/'features.npy').is_file():
            continue
        identity, state = read_json(receipt), read_json(progress)
        identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(',', ':'),
                                                   ensure_ascii=False).encode()).hexdigest()
        if (identity.get('role') != 'gallery_teacher'
                or identity.get('model_sha256') != teacher_sha
                or identity.get('image_size') != config['image_size']
                or identity.get('descriptor_dim') != config['descriptor_dim']
                or identity.get('transform') != 'ToTensor/Resize-bicubic-antialias/ImageNet-normalize'
                or identity.get('precision') != 'float32' or identity.get('tf32') is not False
                or folder.name != identity_hash
                or state.get('identity_sha256') != identity_hash
                or state.get('rows') != state.get('total')
                or not state.get('feature_sha256')):
            continue
        destination.mkdir(parents=True, exist_ok=True)
        target = destination/folder.name
        if target.is_symlink():
            if target.resolve() != folder.resolve():
                raise ValueError(f'Gallery link belongs to another cache: {target}')
        elif not target.exists():
            target.symlink_to(folder.resolve(), target_is_directory=True)


def prepare(config_path, scores, output, gallery_source=None):
    config = read_json(config_path)
    if (config['night_loss_weight'] != .5 or config['night_batch_size'] != 32
            or config['replay_batch_size'] != 32 or config['epochs'] != 10
            or config['gsv_camera'] != 'conditional'):
        raise ValueError('Expected ten-epoch conditional training with equal 32+32 loss branches')
    selection = select(config_path, scores, output/'selection')
    selected = read_json(output/'selection/night.json')
    expected_steps = math.ceil(selection['train']/32)*10
    if expected_steps != selected['total_optimizer_steps']:
        raise ValueError('Training budget differs from the common selection')
    source = gallery_source or config_path.parent/'transfer_cache'
    arms = {}
    for name, weight in ARMS.items():
        root = output/name
        arm = dict(selected, experiment='mobilevitv2_fixed_'+name,
                   output_dir=str(root/'night/train'), fixed_night_teacher_weight=weight)
        path = root/'night.json'
        publish(path, json_bytes(arm))
        reuse_gallery(source, root/'transfer_cache', arm)
        arms[name] = dict(weight=weight, config=str(path), config_sha256=file_sha(path))
    existing_plan = output/'plan.json'
    if existing_plan.exists():
        for name, entry in read_json(existing_plan)['arms'].items():
            if name not in ARMS:
                weight = entry['weight']
                expected = dict(selected, experiment='mobilevitv2_fixed_'+name,
                                output_dir=str(output/name/'night/train'), fixed_night_teacher_weight=weight)
                if (read_json(output/name/'night.json') != expected
                        or file_sha(output/name/'night.json') != entry['config_sha256']):
                    raise ValueError(f'Added configuration differs from the common recipe: {name}')
                arms[name] = entry
        arms = dict(sorted(arms.items()))
    plan = dict(source_config=str(config_path), source_config_sha256=file_sha(config_path),
                scores=str(scores), scores_file_sha256=file_sha(scores), selection=selection,
                selection_sha256=selected['train_selection_sha256'], arms=arms,
                teacher_sha256=file_sha(config['teacher_weights']),
                initialization_sha256=file_sha(config['init_checkpoint']),
                selection_protocol='SVOX train-night dev R@1', final_protocol_count=8)
    publish(output/'plan.json', json_bytes(plan))
    report(output)
    return plan


def report(output):
    plan = read_json(output/'plan.json')
    rows, details = [], []
    common_protocols = None
    for name, arm in plan['arms'].items():
        root = output/name
        cfg_path = root/'night.json'
        if file_sha(cfg_path) != arm['config_sha256']:
            raise ValueError(f'Configuration changed after preparation: {cfg_path}')
        config = read_json(cfg_path)
        directory = Path(config['output_dir'])
        done_path, summary_path = directory/'completed.json', root/'student_transfer/summary.json'
        done = read_json(done_path) if done_path.is_file() else None
        if done and (done.get('config') != config or done.get('steps') != config['total_optimizer_steps']):
            raise ValueError(f'Training completion differs from the prepared recipe: {name}')
        summary = read_json(summary_path) if summary_path.is_file() else None
        row = dict(arm=name, weight=arm['weight'], config_sha256=arm['config_sha256'],
                   status='pending', metrics={})
        if done:
            row.update(status='awaiting_evaluation', best_epoch=done['best']['epoch'],
                       best_dev_R1=done['best']['score'])
        elif (directory/'last.pt').exists():
            row['status'] = 'training'
        if summary and summary.get('status') == 'complete':
            if not done or done['status'] != 'completed':
                raise ValueError(f'Evaluation has no completed training: {name}')
            if (len(summary['results']) != plan['final_protocol_count']
                    or set(summary['protocols']) != set(summary['results'])):
                raise ValueError(f'Expected all eight night protocols: {name}')
            if common_protocols is None:
                common_protocols = summary['protocols']
            elif common_protocols != summary['protocols']:
                raise ValueError('Evaluation protocols differ between weights')
            for label in ('new_best', 'new_last'):
                values = []
                for benchmark, record in summary['results'].items():
                    value = record[label]
                    if (value['checkpoint_sha256'] != summary['models'][label]
                            or value['teacher_sha256'] != plan['teacher_sha256']):
                        raise ValueError(f'Evaluation model identity differs: {name}/{label}')
                    metrics = value['metrics_percent']
                    if any(not math.isfinite(metrics[key]) or not 0 <= metrics[key] <= 100 for key in METRICS):
                        raise ValueError('Recall must be a finite percentage')
                    values.append(metrics)
                    details.append(dict(weight=arm['weight'], checkpoint=label,
                                        protocol=benchmark, metrics=metrics))
                row['metrics'][label] = {key: mean(value[key] for value in values) for key in METRICS}
            last_metrics = read_json(directory/f"epoch_{done['epochs']:02d}_metrics.json")
            row.update(status='complete', last_dev_R1=last_metrics['score'],
                       model_sha256=summary['models'])
        elif summary:
            row['status'] = 'evaluating'
        rows.append(row)
    result = dict(rows=rows, protocols=common_protocols, details=details,
                  plan_sha256=file_sha(output/'plan.json'))
    atomic_report(output/'comparison.json', json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    lines = ['# 固定夜间教师权重消融', '',
             '| 夜间教师权重 | 状态 | 最优轮次 | 开发集最优 R@1 | 最优平均 R@1 | 末轮平均 R@1 |',
             '|---:|---|---:|---:|---:|---:|']
    for row in rows:
        best = row['metrics'].get('new_best', {}).get('R@1')
        last = row['metrics'].get('new_last', {}).get('R@1')
        dev = row.get('best_dev_R1')
        values = [f'{v:.2f}' if v is not None else '—' for v in (dev, best, last)]
        lines.append(f"| {row['weight']:.1f} | {row['status']} | {row.get('best_epoch', '—')} | " + ' | '.join(values) + ' |')
    lines += ['', 'Recall 均为百分数；跨协议平均按八项等权计算。', '',
              '| 权重 | Checkpoint | 夜间协议 | R@1 | R@5 | R@10 |', '|---:|---|---|---:|---:|---:|']
    for row in details:
        values = ' | '.join(f"{row['metrics'][key]:.2f}" for key in METRICS)
        lines.append(f"| {row['weight']:.1f} | {row['checkpoint']} | {row['protocol']} | {values} |")
    atomic_report(output/'comparison.md', '\n'.join(lines)+'\n')
    return result


def add_weights(output, weights):
    """Extend a completed sweep using its original frozen inputs and budget."""
    if not weights or any(not math.isfinite(w) or not 0 <= w <= 1
                          or abs(w*100-round(w*100)) > 1e-8 for w in weights):
        raise ValueError('Specify teacher weights in [0, 1] with at most two decimal places')
    with (output/'preparation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        plan = read_json(output/'plan.json')
        selected = read_json(output/'selection/night.json')
        selection = Path(selected['train_selection'])
        if (file_sha(selection) != plan['selection_sha256']
                or selected['train_selection_sha256'] != plan['selection_sha256']
                or file_sha(selected['init_checkpoint']) != plan['initialization_sha256']
                or file_sha(selected['teacher_weights']) != plan['teacher_sha256']):
            raise ValueError('Frozen sweep inputs changed')
        for name, arm in plan['arms'].items():
            if file_sha(output/name/'night.json') != arm['config_sha256']:
                raise ValueError(f'Existing arm configuration changed: {name}')
        original = json_bytes(plan)
        for weight in weights:
            name = f'weight_{round(weight*100):03d}'
            root = output/name
            config = dict(selected, experiment='mobilevitv2_fixed_'+name,
                          output_dir=str(root/'night/train'), fixed_night_teacher_weight=weight)
            path = root/'night.json'
            publish(path, json_bytes(config))
            reuse_gallery(output/'weight_040/transfer_cache', root/'transfer_cache', config)
            entry = dict(weight=weight, config=str(path), config_sha256=file_sha(path))
            if name in plan['arms'] and plan['arms'][name] != entry:
                raise ValueError(f'Weight belongs to another configuration: {name}')
            plan['arms'][name] = entry
        plan['arms'] = dict(sorted(plan['arms'].items()))
        if json_bytes(plan) != original:
            publish(output/'plan_history'/(hashlib.sha256(original).hexdigest()+'.json'), original)
            atomic_report(output/'plan.json', json_bytes(plan).decode())
        report(output)
        return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--config', type=Path, required=True)
    prep.add_argument('--scores', type=Path, required=True)
    prep.add_argument('--output', type=Path, default=Path('runs/mobilevitv2_fixed_weight_dino_v2'))
    prep.add_argument('--gallery-source', type=Path)
    review = commands.add_parser('report')
    review.add_argument('--output', type=Path, default=Path('runs/mobilevitv2_fixed_weight_dino_v2'))
    endpoints = commands.add_parser('add-endpoints')
    endpoints.add_argument('--output', type=Path, default=Path('runs/mobilevitv2_fixed_weight_dino_v2'))
    extra = commands.add_parser('add-weights')
    extra.add_argument('--weights', type=float, nargs='+', required=True)
    extra.add_argument('--output', type=Path, default=Path('runs/mobilevitv2_fixed_weight_dino_v2'))
    args = parser.parse_args()
    if args.command == 'prepare':
        print(json.dumps(prepare(args.config, args.scores, args.output, args.gallery_source), indent=2))
    elif args.command == 'add-endpoints':
        print(json.dumps(add_weights(args.output, [0., 1.]), indent=2))
    elif args.command == 'add-weights':
        print(json.dumps(add_weights(args.output, args.weights), indent=2))
    else:
        print(json.dumps(report(args.output), indent=2))


if __name__ == '__main__':
    main()
