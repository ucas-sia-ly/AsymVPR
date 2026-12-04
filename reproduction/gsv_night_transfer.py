"""Evaluate fixed GSV-release checkpoints on the local night protocols."""
import argparse
import fcntl
import json
from pathlib import Path
import signal

import numpy as np
import torch

from reproduction import evaluate
from reproduction.asym_model import EfficientViTBoQ
from reproduction.benchmarks import Benchmark, build_benchmark, json_sha256, sha256
from reproduction.extra_night_benchmarks import EXTRA_BUILDERS
from reproduction.feature_io import BoundedFeatureRows
from reproduction.monitoring import TrainingLogger
from reproduction.night_backfill import ExtractionLogger, checked_metrics, snapshot_identity
from reproduction.night_benchmarks import BUILDERS
from reproduction.night_finalize import tokyo_night_layout
from reproduction.night_suite import verify_cache
from reproduction.run import configure_cuda

OUT = Path('runs/gsv_night_transfer')
BASE = Path('runs/gsv_night_comparison')
RUNS = {
    'A': BASE/'A/train',
    'B': BASE/'B/train',
    'C': BASE/'C/train',
    'C_minus_detail': Path('runs/gsv_night_ablation/confirm/C_minus_detail/train'),
}


class HistoricalStudent(EfficientViTBoQ):
    """Use the same attention computation as the four original evaluations."""
    def forward(self, images):
        return self.aggregator(self.backbone(images)[-1], return_attention=True)[0]


def tokyo105(tokyo, layout):
    if not layout['available'] or len(layout['indices']) != 105:
        raise ValueError('Verified Tokyo105 labels are required')
    return Benchmark('tokyo105_night', tokyo.root, tokyo.references,
        [tokyo.queries[i] for i in layout['indices']], layout['positives'],
        layout['definition'], tokyo.source_files)


def standalone_night_protocols(config):
    from reproduction.benchmarks import DEFAULT_DATA, SALAD_METADATA
    from reproduction.extra_night_benchmarks import load_protocol
    from reproduction.night_benchmarks import msls, svox
    data = Path(config.get('evaluation_dataset_root', DEFAULT_DATA))
    metadata = Path(config.get('evaluation_metadata_root', SALAD_METADATA))
    sources = Path('configs/evaluation_sources')
    tokyo = build_benchmark('tokyo247', data, metadata)
    layout = tokyo_night_layout(tokyo, sources/'tokyo247/tokyo247_netvlad_v100.source.json',
                                sources/'tokyo247/tokyo247_netvlad_v100.mat')
    locations = {
        '/home/admin123/github/WeatherVPR/src/weather_vpr/inference/robotcar.py':
            sources / 'robotcar_public/parser.py.txt',
        '/home/admin123/github/AsymVPR': Path.cwd(),
        '/home/admin123/github/WORKSPACE/dataset/RobotCar-Seasons':
            config.get('robotcar_root', '/home/admin123/github/WORKSPACE/dataset/RobotCar-Seasons'),
    }
    receipts = ['robotcar_public/night.json', 'robotcar_public/night-rain.json',
                'gardenspoint/night_day_right.json', 'gardenspoint/night_day_left.json']
    return [tokyo105(tokyo, layout), svox(data),
            *(load_protocol(sources / name, locations) for name in receipts),
            msls('test', data), msls('val', data)]


def protocols():
    tokyo = build_benchmark('tokyo247')
    night = tokyo105(tokyo, tokyo_night_layout(tokyo))
    old = json.loads(Path('results/night_backfill_v2/summary.json').read_text())
    original = json.loads(Path('results/evaluation/summary.json').read_text())
    sources = {name: next(iter(rows.values()))['gallery_cache']
               for name, rows in old['results'].items() if name != 'tokyo105_night'}
    sources[night.name] = original['datasets']['tokyo247']['gallery_cache']
    builders = {**BUILDERS, **EXTRA_BUILDERS}
    benches = [night]
    unavailable = {}
    for key, builder in builders.items():
        try:
            benches.append(builder())
        except FileNotFoundError as exc:
            if key != 'robotcar':
                raise
            unavailable['robotcar_gps_night_diagnostic'] = str(exc.filename)
    ordered = ('tokyo105_night', 'svox_test_night', 'robotcar_seasons_public_night',
               'robotcar_seasons_public_night_rain', 'gardenspoint_night_day_right',
               'gardenspoint_night_day_left', 'msls_test_night_day', 'msls_val_night_day',
               'sped_mixed_illumination_diagnostic', 'darkdriving_paired_diagnostic',
               'robotcar_gps_night_diagnostic')
    by_name = {b.name: b for b in benches}
    return [(by_name[name], sources[name]) for name in ordered if name not in unavailable], unavailable


def report(summary, out, labels):
    evaluate.atomic_json(out/'summary.json', summary)
    lines = ['# GSV 最终版夜间跨域评测', '',
        '冻结评测权重，每格为 R@1 / R@5 / R@10（%）。',
        'Gardens Point 两行共享查询。SPED 是混合光照诊断。', '',
        '| 协议 | 查询数 | ' + ' | '.join(labels.values()) + ' |',
        '| --- | ---: | ' + ' | '.join('---:' for _ in labels) + ' |']
    for name, definition in summary['protocols'].items():
        scores = [summary['results'].get(name, {}).get(label, {}).get('metrics_percent') for label in labels]
        values = [' / '.join(f'{m[f"R@{k}"]:.2f}' for k in (1,5,10)) if m else '待完成' for m in scores]
        lines.append(f'| {name} | {definition["queries"]["count"]} | ' + ' | '.join(values) + ' |')
    lines += ['', f"状态：{summary['status']}。"]
    for name, missing in summary['unavailable'].items():
        lines.append(f'- {name} 缺少本地源文件 `{missing}`。')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def checkpoint_for_evaluation(directory, done, final_epoch):
    if done['status'] != 'completed':
        raise ValueError(f'Training is incomplete: {directory}')
    if final_epoch:
        epoch, step = done['epochs'], done['steps']
        metrics = json.loads((directory/f'epoch_{epoch:02d}_metrics.json').read_text())
        if metrics['epoch'] != epoch or metrics['step'] != step:
            raise ValueError('Final epoch metrics disagree with training completion')
        # The inference export contains the same model weights as the completed last.pt.
        return directory/f'epoch_{epoch:02d}.pt', epoch, step, metrics['score']
    best = done['best']
    return directory/'best.pt', best['epoch'], best['step'], best['score']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--conditional', action='store_true', help='Compare the conditional student to full-release v1')
    args = parser.parse_args()
    out, runs = OUT, RUNS
    labels = dict(A='A 无退化', B='B 旧七项', C='C 新版', C_minus_detail='C 去掉细节族')
    if args.conditional:
        root = Path('runs/gsv_conditional_night_v1')
        out = root/'night_transfer'
        runs = {'B': RUNS['B'], 'conditional': root/'train', 'conditional_last': root/'train'}
        labels = dict(B='旧 v1 最优', conditional='条件退化 最优', conditional_last='条件退化 最终轮')
    out.mkdir(parents=True, exist_ok=True)
    lock = (out/'.evaluation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = json.loads(Path('configs/boq_b2.json').read_text())
    teacher = sha256(config['teacher_weights'])
    specs = {}
    states = {}
    for label, directory in runs.items():
        done_path = directory/'completed.json'
        done = json.loads(done_path.read_text())
        path, epoch, step, score = checkpoint_for_evaluation(directory, done, label == 'conditional_last')
        state = evaluate.load_inference_checkpoint(path)
        evaluate.validate_inference_checkpoint(state, config, teacher)
        if (state['epoch'] != epoch or state['step'] != step
                or state['metrics']['svox_dev']['metrics_percent']['R@1'] != score
                or state['config'] != done['config'] or state['adaptation_lineage'] != done['lineage']):
            raise ValueError(f'Checkpoint differs from recorded selection: {label}')
        specs[label] = dict(path=str(path), sha256=sha256(path), completion_sha256=sha256(done_path),
                            epoch=epoch, step=step)
        states[label] = state
    benches, unavailable = protocols()
    descriptions = {b.name: b.describe() for b, _ in benches}
    registry = dict(models=specs, teacher_sha256=teacher, config_sha256=sha256('configs/boq_b2.json'),
                    gallery_sources={b.name: s for b,s in benches}, unavailable=unavailable)
    identity = snapshot_identity(registry, descriptions)
    identity['implementation_sha256'][__file__] = sha256(__file__)
    identity_path = out/'identity.json'
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError('Evaluation identity changed')
    evaluate.atomic_json(identity_path, identity)
    if (out/'complete.json').is_file():
        receipt = json.loads((out/'complete.json').read_text())
        if receipt['summary_sha256'] != sha256(out/'summary.json'):
            raise ValueError('Completed summary changed')
        return
    signal.signal(signal.SIGINT, evaluate.request_stop)
    signal.signal(signal.SIGTERM, evaluate.request_stop)
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    configure_cuda()
    models = {}
    for label, state in states.items():
        student = HistoricalStudent(config, pretrained=False).eval()
        student.load_state_dict(state['model'], strict=True)
        models[label] = student.cuda()
    del state, states
    summary = dict(status='running', models=specs, teacher_sha256=teacher,
                   precision='float32', tf32=False, protocols=descriptions, unavailable=unavailable, results={})
    report(summary, out, labels)
    verified = {}
    pairs, total = 0, len(benches)*len(models)
    with TrainingLogger(config=registry, total_steps=total) as logger:
        for b, source in benches:
            gallery = Path(source['path'])
            gi = evaluate.feature_identity(b.references, config, teacher, 'gallery_teacher')
            key = (gallery, json_sha256(gi))
            if key not in verified:
                verified[key] = verify_cache(gallery, gi)
            if verified[key] != source['feature_sha256']:
                raise ValueError(f'Gallery bytes differ from historical receipt: {b.name}')
            dest = out/b.name
            dest.mkdir(exist_ok=True)
            hits_by_label = {}
            for label, model in models.items():
                if evaluate.STOP:
                    raise SystemExit(130)
                qi = evaluate.feature_identity(b.queries, config, specs[label]['sha256'], 'query_student')
                query = out/'cache'/json_sha256(qi)/'features.npy'
                if not evaluate.cache_complete(query, qi):
                    evaluate.extract_features(model, b.queries, query, qi, config, 'cuda',
                        args.batch_size,args.workers,ExtractionLogger(logger,pairs),f'{b.name}/{label}')
                query_sha = verify_cache(query, qi)
                with BoundedFeatureRows(gallery) as refs, BoundedFeatureRows(query) as queries:
                    pred, _ = evaluate.exact_topk(refs,queries,10,64,4096,'cuda',
                        reference_bank='auto', cuda_reserve_gib=4.)
                metrics, hits = checked_metrics(pred,b)
                hits_by_label[label] = hits
                predpath, hitpath = dest/f'{label}_top10.npy', dest/f'{label}_hits.npy'
                np.save(predpath,pred)
                np.save(hitpath,hits)
                paired = {}
                for ref, ref_hits in hits_by_label.items():
                    if ref != label:
                        paired[ref] = {f'R@{k}': dict(gained=int(np.sum(hits[:,i] & ~ref_hits[:,i])),
                            lost=int(np.sum(~hits[:,i] & ref_hits[:,i]))) for i,k in enumerate((1,5,10))}
                row = dict(metrics_percent=metrics, paired_hits=paired, checkpoint_sha256=specs[label]['sha256'],
                    gallery_sha256=verified[key], query_features_sha256=query_sha, predictions_sha256=sha256(predpath),
                    hits_sha256=sha256(hitpath))
                evaluate.atomic_json(dest/f'{label}.json',row)
                summary['results'].setdefault(b.name,{})[label] = row
                pairs += 1
                logger.log(pairs, **{f'eval/{b.name}/{label}/{k}':v for k,v in metrics.items()},
                           **{'eval/completed_pairs':pairs})
                report(summary, out, labels)
                print(f'{pairs}/{total} {b.name} {label}: {metrics}',flush=True)
                torch.cuda.empty_cache()
    summary['status'] = 'complete'
    report(summary, out, labels)
    evaluate.atomic_json(out/'complete.json',dict(pairs=pairs,summary_sha256=sha256(out/'summary.json'),
                         report_sha256=sha256(out/'REPORT.md'),identity_sha256=json_sha256(identity)))


if __name__ == '__main__':
    main()
