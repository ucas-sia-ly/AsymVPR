"""Serial, resumable evaluation of frozen comparison models on eight night protocols."""
import argparse
import gc
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from reproduction import evaluate
from reproduction.benchmarks import json_sha256, ordered_path_identity, sha256
from reproduction.comparison_models import METHODS, build_model, preprocess
from reproduction.conditional_chain_eval import checked_metrics
from reproduction.feature_io import BoundedFeatureRows, release_feature_pages
from reproduction.monitoring import TrainingLogger
from reproduction.night_benchmarks import night_protocols

ROOT = Path(__file__).resolve().parents[1]


class Images(Dataset):
    def __init__(self, paths, recipe, start=0):
        self.paths, self.recipe, self.start = paths, recipe, start

    def __len__(self):
        return len(self.paths) - self.start

    def __getitem__(self, i):
        i += self.start
        with Image.open(self.paths[i]) as image:
            values = preprocess(image.convert('RGB'), self.recipe)
        return values, i


def collate(items):
    # No padding or resizing of heterogeneous native-size images.
    return items


class PixelBatches:
    """Bound CPU decoding/prefetch before tensors enter worker shared memory."""
    def __init__(self, paths, recipe, max_batch, pixel_budget):
        self.paths, self.recipe = paths, recipe
        self.max_batch, self.pixel_budget = max_batch, pixel_budget

    def __iter__(self):
        batch, pixels = [], 0
        for i, path in enumerate(self.paths):
            if self.recipe['mode'] == 'square':
                area = self.recipe['size'] ** 2
            else:
                with Image.open(path) as image:
                    width, height = image.size
                if self.recipe['mode'] == 'anyloc':
                    ratio = min(1., 1024 / max(width, height))
                    width, height = int(width * ratio), int(height * ratio)
                    width, height = (width // 14) * 14, (height // 14) * 14
                area = width * height
            if batch and (len(batch) >= self.max_batch or pixels + area > self.pixel_budget):
                yield batch
                batch, pixels = [], 0
            batch.append(i)
            pixels += area
        if batch:
            yield batch


def groups(items, max_batch, pixel_budget):
    buckets = {}
    for tensor, index in items:
        buckets.setdefault(tuple(tensor.shape), []).append((tensor, index))
    for shape, rows in buckets.items():
        cap = min(max_batch, max(1, pixel_budget // (shape[-2] * shape[-1])))
        for i in range(0, len(rows), cap):
            part = rows[i:i + cap]
            yield torch.stack([v for v, _ in part]), [index for _, index in part]


def checked_output(output, n, dim):
    values = output.detach().float().cpu().numpy()
    if values.shape != (n, dim) or not np.isfinite(values).all():
        raise ValueError(f'Bad descriptor shape/values: {values.shape}; expected {(n, dim)}')
    if not np.allclose(np.linalg.norm(values, axis=1), 1., atol=5e-4, rtol=5e-4):
        raise ValueError('Comparison descriptors must be unit normalized')
    return values


def identity(paths, config, method, role):
    spec = config['methods'][method]
    return dict(schema=2, role=role, model_sha256=spec['weights_sha256'],
                vocabulary_sha256=spec.get('vocabulary_sha256'),
                descriptor_dim=spec['dim'], recipe=spec['recipe'],
                implementation=config['implementation'], sources=config['sources'],
                precision='float32', tf32=False, paths=ordered_path_identity(paths))


def extract(model, paths, target, ident, spec, logger, step):
    array, initial = evaluate.open_feature_cache(target, ident)
    if initial == len(paths):
        del array
        return
    batches = PixelBatches(paths[initial:], spec['recipe'], spec['max_batch'], spec['pixel_budget'])
    loader = DataLoader(Images(paths, spec['recipe'], initial), batch_sampler=batches,
                        num_workers=2, prefetch_factor=1,
                        collate_fn=collate, pin_memory=False)
    begin, start = time.monotonic(), initial
    for items in loader:
        indexes = sorted(index for _, index in items)
        if indexes != list(range(initial, initial + len(items))):
            raise ValueError('Noncontiguous image manifest batch')
        for images, indices in groups(items, spec['max_batch'], spec['pixel_budget']):
            with torch.inference_mode():
                output = model(images.cuda(non_blocking=False))
            array[indices] = checked_output(output, len(indices), spec['dim'])
            del output, images
        # Commit only after ALL shape groups in the original batch are durable.
        initial += len(items)
        array.flush()
        release_feature_pages(array, {'bounded_training_features': True})
        progress = dict(rows=initial, total=len(paths), identity_sha256=json_sha256(ident))
        if initial == len(paths):
            progress['feature_sha256'] = sha256(target)
        evaluate.atomic_json(Path(target).with_suffix('.progress.json'), progress)
        elapsed = time.monotonic() - begin
        logger.log(step, **{'extract/committed_images': initial,
                           'extract/total_images': len(paths),
                           'extract/images_per_second': (initial - start) / max(elapsed, 1e-6),
                           'extract/peak_vram_gib': torch.cuda.max_memory_allocated() / 1024**3})
        print(f'{ident["role"]}: {initial}/{len(paths)}; {(initial-start)/max(elapsed,1e-6):.1f} images/s', flush=True)
        if evaluate.STOP:
            raise SystemExit(130)
    del array


def feature_path(paths, config, method, role):
    for original_config in config.get('compatible_cache_configs', []):
        old = json.loads(Path(original_config).read_text())
        # Only the reader/queue module changed: model, transform, data and all
        # public-source identities must be identical. Old evidence is read-only.
        key = 'reproduction/comparison_eval.py'
        if (old['methods'] != config['methods'] or old['sources'] != config['sources']
                or old['benchmark_config'] != config['benchmark_config']
                or old['expected_protocols'] != config['expected_protocols']
                or {k:v for k,v in old['implementation'].items() if k != key}
                   != {k:v for k,v in config['implementation'].items() if k != key}):
            raise ValueError('Incompatible old feature cache: only the loader may change')
        ident = identity(paths, old, method, role)
        target = Path(old['run_root'])/'cache'/method/json_sha256(ident)/'features.npy'
        if evaluate.cache_complete(target, ident):
            print(f'Reusing verified completed {method}/{role}: {target}', flush=True)
            return target, ident
    ident = identity(paths, config, method, role)
    path = Path(config['run_root']) / 'cache' / method / json_sha256(ident) / 'features.npy'
    return path, ident


def validate_frozen(config):
    for path, digest in config['implementation'].items():
        if sha256(ROOT / path) != digest:
            raise ValueError(f'Evaluation implementation changed: {path}')
    for path, digest in config['sources'].items():
        if sha256(ROOT / path) != digest:
            raise ValueError(f'Public model source changed: {path}')
    for name, spec in config['methods'].items():
        if sha256(spec['weights']) != spec['weights_sha256']:
            raise ValueError(f'Checkpoint changed: {name}')
        if 'vocabulary' in spec and sha256(spec['vocabulary']) != spec['vocabulary_sha256']:
            raise ValueError('AnyLoc vocabulary changed')


def configure():
    torch.set_num_threads(4)
    torch.manual_seed(2026)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    signal.signal(signal.SIGINT, evaluate.request_stop)
    signal.signal(signal.SIGTERM, evaluate.request_stop)


def benchmarks(config):
    benches = night_protocols(config['benchmark_config'])
    actual = {bench.name: bench.describe() for bench in benches}
    expected = config['expected_protocols']
    if set(actual) != set(expected):
        raise ValueError('Night comparison protocol set changed')
    for name, description in actual.items():
        for key in ('references', 'queries', 'ground_truth_sha256'):
            if description[key] != expected[name][key]:
                raise ValueError(f'Comparison protocol differs from retained student results: {name}/{key}')
    return benches, actual


def smoke(config, method):
    validate_frozen(config)
    configure()
    benches, _ = benchmarks(config)
    paths = [b.references[0] for b in benches] + [b.queries[0] for b in benches]
    paths = list(dict.fromkeys(paths))
    spec = config['methods'][method]
    model = build_model(method, config).cuda().eval()
    items = [Images(paths, spec['recipe'])[i] for i in range(len(paths))]
    shapes, outputs = [], {}
    with TrainingLogger(config={'stage': 'comparison_preflight', 'method': method}, total_steps=1) as logger:
        for images, indexes in groups(items, spec['max_batch'], spec['pixel_budget']):
            shapes.append(list(images.shape))
            with torch.inference_mode():
                values = checked_output(model(images.cuda()), len(indexes), spec['dim'])
            for i, v in zip(indexes, values):
                outputs[i] = v
        # Check the real-image extraction, disk-cache format and exact search
        # together, using an isolated fixture; no miniature Recall is reported.
        out = Path(config['run_root']) / 'checks' / method
        out.mkdir(parents=True, exist_ok=True)
        ident = identity(paths, config, method, 'isolated_preflight')
        target = out / 'features.npy'
        extract(model, paths, target, ident, spec, logger, 0)
        with BoundedFeatureRows(target) as reference:
            query = np.stack([outputs[i] for i in range(4)]).astype(np.float32)
            pred, _ = evaluate.exact_topk(reference, query, 4, 4, 2, 'cuda', reference_bank='auto')
            if not np.array_equal(pred[:, 0], np.arange(4)):
                raise ValueError('Descriptor self-search failed')
        result = dict(status='passed', method=method, config_sha256=json_sha256(config),
                      real_images=len(paths), input_batches=shapes,
                      descriptor_dim=spec['dim'],
                      max_vram_gib=torch.cuda.max_memory_allocated()/1024**3,
                      extraction_and_exact_self_search='passed', recall_reported=False)
        evaluate.atomic_json(out / 'preflight.json', result)
        logger.log(1, **{'preflight/real_images': len(paths),
                        'preflight/peak_vram_gib': result['max_vram_gib']})
        print(json.dumps(result, ensure_ascii=False), flush=True)


def refresh_report(config):
    """Update measured rows only; preserve the user's separate literature section."""
    report_path = Path(config['report_dir']) / '对比结果.json'
    report = json.loads(report_path.read_text())
    for method, spec in config['methods'].items():
        summary_path = Path(config['run_root']) / method / 'summary.json'
        row = next((r for r in report['rows'] if r['method'] == spec['label']), None)
        if row is None:
            row = dict(method=spec['label'], descriptor_dim=spec['dim'],
                       note=spec['note'], best=None, last=None, status='pending_evaluation')
            report['rows'].append(row)
        if not summary_path.exists():
            continue
        summary = json.loads(summary_path.read_text())
        row['status'] = summary['status']
        row['measured_protocols'] = summary['results']
        if summary['status'] != 'complete':
            continue
        measured = dict(metrics_percent=summary['results'], macro_average=summary['macro_average'],
                        checkpoint_sha256=spec['weights_sha256'], checkpoint_path=spec['weights'])
        row.update(best=measured, last=measured, selection='single_frozen_public_checkpoint',
                   note=spec['note'], source_summary=str(summary_path.relative_to(ROOT)),
                   source_sha256=sha256(summary_path), descriptor_dim=spec['dim'])
    report['operation'] = 'unified night comparison; existing full models reused; frozen public models measured locally'
    report['excluded_methods'] = ['NPR', 'AdaptVPR']
    evaluate.atomic_json(report_path, report)
    page_path = Path(config['report_dir']) / '对比表.html'
    page = page_path.read_text()
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False).replace('</', '<\\/')
    page, count = re.subn(r'const report\s*=\s*.*?;const fmt=',
                         lambda _: 'const report=' + payload + ';const fmt=', page, count=1, flags=re.S)
    if count != 1:
        raise ValueError('Unrecognized table data block; JSON report saved, HTML left unchanged')
    temporary = page_path.with_suffix('.html.tmp')
    temporary.write_text(page)
    temporary.replace(page_path)


def run_method(config, method):
    validate_frozen(config)
    ready = json.loads((Path(config['run_root']) / 'checks' / method / 'preflight.json').read_text())
    if ready['status'] != 'passed' or ready['config_sha256'] != json_sha256(config):
        raise ValueError('A matching successful real-data preflight is required')
    configure()
    benches, descriptions = benchmarks(config)
    spec = config['methods'][method]
    out = Path(config['run_root']) / method
    out.mkdir(parents=True, exist_ok=True)
    summary_path = out / 'summary.json'
    saved = json.loads(summary_path.read_text()) if summary_path.exists() else None
    if saved and (saved['config_sha256'] != json_sha256(config) or saved['protocols'] != descriptions):
        raise ValueError('Prior comparison result has a different model/protocol/config')
    result = saved or dict(status='running', method=method, config_sha256=json_sha256(config),
                           checkpoint_sha256=spec['weights_sha256'], protocols=descriptions,
                           recipe=spec['recipe'], results={})
    if result['status'] == 'complete':
        refresh_report(config)
        return
    model = build_model(method, config).cuda().eval()
    with TrainingLogger(config={'stage': 'comparison_evaluation', 'method': method,
                                 'checkpoint_sha256': spec['weights_sha256']}, total_steps=8) as logger:
        for step, bench in enumerate(benches):
            if bench.name in result['results']:
                continue
            feature_files = []
            for role, paths in [('gallery', bench.references), ('query', bench.queries)]:
                target, ident = feature_path(paths, config, method, role)
                extract(model, paths, target, ident, spec, logger, step)
                feature_files.append(target)
                result.setdefault('feature_caches', {}).setdefault(bench.name, {})[role] = dict(
                    path=str(target), identity_sha256=json_sha256(ident))
            torch.cuda.empty_cache()
            with BoundedFeatureRows(feature_files[0]) as ref, BoundedFeatureRows(feature_files[1]) as qry:
                pred, _ = evaluate.exact_topk(ref, qry, 10, 32, 1024, 'cuda', reference_bank='auto')
            metrics, hits = checked_metrics(pred, bench)
            destination = out / bench.name
            destination.mkdir(exist_ok=True)
            np.save(destination/'top10.npy', pred)
            np.save(destination/'hits.npy', hits)
            result['results'][bench.name] = metrics
            logger.log(step + 1, **{f'{bench.name}/{k}': v for k, v in metrics.items()})
            if step == 7:
                result['status'] = 'complete'
                result['macro_average'] = {k: sum(v[k] for v in result['results'].values())/8
                                           for k in ('R@1', 'R@5', 'R@10')}
            evaluate.atomic_json(summary_path, result)
            refresh_report(config)
            print(json.dumps({'dataset': bench.name, **metrics}), flush=True)
            if evaluate.STOP:
                raise SystemExit(130)


def suite(config, config_path):
    """Separate managed child runs, one GPU process at a time; all checks precede tests."""
    validate_frozen(config)
    helper = Path.home()/'.codex/skills/local-training-terminal/scripts/trainroom.py'
    state_path = Path(config['run_root'])/'queue.json'
    state = json.loads(state_path.read_text()) if state_path.exists() else dict(
        status='running', config_sha256=json_sha256(config), stages={})
    if state['config_sha256'] != json_sha256(config):
        raise ValueError('Queue configuration changed')
    configure()
    with TrainingLogger(config={'stage': 'comparison_suite', 'methods': list(config['methods'])},
                        total_steps=63) as logger:
        completed = 0
        for stage in ('smoke', 'evaluate'):
            for method in config['methods']:
                key = stage + '/' + method
                entry = state['stages'].setdefault(key, {})
                state.update(status='running', current_stage=key)
                evaluate.atomic_json(state_path, state)
                if not entry.get('run_id'):
                    name = config['methods'][method]['name']
                    argv = [sys.executable, str(helper), 'launch', '--cwd', str(ROOT),
                            '--name', f'AsymVPR · {name} · '+('真实图预检' if stage=='smoke' else '八项夜间对比测试'),
                            '--total-steps', '1' if stage=='smoke' else '8', '--',
                            '/usr/bin/env', 'OMP_NUM_THREADS=4', 'OPENBLAS_NUM_THREADS=1',
                            'MKL_NUM_THREADS=4', 'HF_HUB_OFFLINE=1', 'TRANSFORMERS_OFFLINE=1',
                            'PYTHONDONTWRITEBYTECODE=1', '/usr/bin/systemd-run', '--user', '--scope',
                            '--quiet', '-p', 'MemoryHigh=9G', '-p', 'MemoryMax=12G', '-p', 'MemorySwapMax=0',
                            str(Path(sys.executable)), '-B', '-u', '-m', 'reproduction.comparison_eval',
                            stage, '--config', str(config_path), '--method', method]
                    launch = subprocess.run(argv, check=True, capture_output=True, text=True)
                    receipt = json.loads(launch.stdout)
                    entry.update(run_id=receipt['run']['id'], status='running')
                    evaluate.atomic_json(state_path, state)
                    subprocess.run([sys.executable, str(helper), 'annotate', '--id', entry['run_id'],
                                    '--project', 'AsymVPR', '--tags', 'night-comparison-20261209'],
                                   capture_output=True, check=True)
                    print(f'{key}: {entry["run_id"]}', flush=True)
                last_child_metrics = None
                while True:
                    if evaluate.STOP:
                        subprocess.run([sys.executable, str(helper), 'stop', '--id', entry['run_id']],
                                       check=True, capture_output=True)
                        state['status'] = 'stopped'
                        evaluate.atomic_json(state_path, state)
                        raise SystemExit(130)
                    with urllib.request.urlopen('http://127.0.0.1:8765/api/run?id='+entry['run_id'], timeout=20) as response:
                        child = json.load(response)
                    latest = child.get('latest', {})
                    if latest and latest != last_child_metrics:
                        logger.log(completed, **{'queue/active_child_step': child.get('step', 0),
                            **{'queue/active_'+k.replace('/', '_'):v for k,v in latest.items()
                               if isinstance(v, (int, float))}})
                        last_child_metrics = latest
                    if child['status'] == 'completed':
                        entry['status'] = 'complete'
                        break
                    if child['status'] in ('failed', 'stopped'):
                        entry['status'] = state['status'] = child['status']
                        evaluate.atomic_json(state_path, state)
                        raise RuntimeError(f'{key} {child["status"]}; inspect {entry["run_id"]}')
                    time.sleep(10)
                completed += 1 if stage == 'smoke' else 8
                state.update(current_stage=key)
                evaluate.atomic_json(state_path, state)
                logger.log(completed, **{'queue/completed_units': completed})
        state.update(status='completed', current_stage=None)
        evaluate.atomic_json(state_path, state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['smoke', 'evaluate', 'suite', 'report'])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--method', choices=METHODS)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if set(config['methods']) != set(METHODS):
        raise ValueError('Comparison scope must contain the seven approved models, excluding NPR/AdaptVPR')
    if args.stage in ('smoke', 'evaluate') and not args.method:
        parser.error('--method is required for a single model')
    if args.stage == 'suite':
        suite(config, args.config.resolve())
    elif args.stage == 'report':
        refresh_report(config)
    elif args.stage == 'smoke':
        smoke(config, args.method)
    else:
        run_method(config, args.method)


if __name__ == '__main__':
    main()
