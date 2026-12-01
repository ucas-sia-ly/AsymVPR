"""Replay frozen night recipes through the project's external Qwen service."""
import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import os
from urllib.parse import urlsplit

from .freeze import sha256

ROOT = Path(__file__).resolve().parent
FILES = {'night.png': 'output_sha256', 'night_full.png': 'raw_output_sha256',
         'generation.json': 'metadata_sha256'}


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read_jobs(args):
    receipt = json.loads((args.recipes / 'receipt.json').read_text())
    path = args.recipes / 'jobs.jsonl.gz'
    if sha256(path) != receipt['jobs_sha256']:
        raise ValueError('Recipe checksum mismatch')
    jobs = []
    seen, ids = set(), set()
    cities = Counter()
    with gzip.open(path, 'rt') as f:
        for line in f:
            j = json.loads(line)
            key = j['city'], j['place_id']
            if (not re.fullmatch(r'[A-Za-z0-9_-]+', j['city']) or
                    type(j['place_id']) is not int or j['place_id'] < 0 or
                    not re.fullmatch(r'[A-Za-z0-9_-]+', j['sample_id'])):
                raise ValueError('Invalid sample identity')
            relative = Path(j['source_relpath'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('Invalid relative source path')
            if key in seen or j['sample_id'] in ids:
                raise ValueError('Duplicate sample/place')
            seen.add(key)
            ids.add(j['sample_id'])
            cities[j['city']] += 1
            if args.city and j['city'] != args.city:
                continue
            if args.place_id is not None and j['place_id'] != args.place_id:
                continue
            if args.limit is None or len(jobs) < args.limit:
                jobs.append(j)
    if len(seen) != receipt['count'] or dict(cities) != receipt['by_city']:
        raise ValueError('Recipe coverage mismatch')
    if not jobs:
        raise ValueError('No matching samples')
    return jobs


def source_path(args, job):
    path = args.source_root / job['source_relpath']
    if sha256(path) != job['source_sha256']:
        raise ValueError(f'Source checksum mismatch: {path}')
    return path


def pair_path(root, job):
    return root / 'pairs' / job['city'] / str(job['place_id'])


def check_files(directory, record):
    for name, field in FILES.items():
        if sha256(directory / name) != record[field]:
            raise ValueError(f'Output checksum mismatch: {directory / name}')


@contextmanager
def output_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def check_service(session, url):
    origin = urlsplit(url)
    response = session.get(f'{origin.scheme}://{origin.netloc}/health', timeout=15)
    response.raise_for_status()
    health = response.json()
    expected = json.loads((ROOT / 'backend_identity.json').read_text())
    for key, value in expected.items():
        if health.get(key) != value:
            raise ValueError(f'Generator identity mismatch: {key}')
    if health.get('model_loaded') is not True or health.get('generator_ready') is not True:
        raise ValueError('Generator is not ready')
    return health


def generate(args, jobs):
    import requests
    from PIL import Image
    with output_lock(args.output):
        session = requests.Session()
        session.trust_env = False
        health = check_service(session, args.url)
        run = dict(jobs_sha256=sha256(args.recipes / 'jobs.jsonl.gz'), service=health,
                   selection_sha256=fingerprint([j['sample_id'] for j in jobs]))
        identity_path = args.output / 'run.json'
        if identity_path.exists() and json.loads(identity_path.read_text()) != run:
            raise ValueError('Output directory belongs to different recipes or generator; use a new output')
        atomic_json(identity_path, run)
        for index, job in enumerate(jobs, 1):
            directory = pair_path(args.output, job)
            job_hash = fingerprint(job)
            if (directory / 'record.json').is_file():
                record = json.loads((directory / 'record.json').read_text())
                if record['recipe_sha256'] != job_hash:
                    raise ValueError('Completed sample belongs to another recipe')
                check_files(directory, record)
                print(f'{index}/{len(jobs)} reused {job["sample_id"]}', flush=True)
                continue
            source = source_path(args, job)
            directory.mkdir(parents=True, exist_ok=True)
            pending = directory / 'request.json'
            response_path = directory / 'response.json'
            if pending.exists() and json.loads(pending.read_text())['recipe_sha256'] != job_hash:
                raise ValueError('Pending request belongs to another recipe')
            # A timed-out POST may still be running. Only explicit retry allows a new POST.
            if pending.exists() and not response_path.exists() and not args.retry_uncertain:
                raise ValueError(f'Uncertain prior request: {directory}; inspect the backend before --retry-uncertain')
            input_path = directory / 'input.png'
            with Image.open(source) as image:
                if list(image.size) != job['source_dimensions']:
                    raise ValueError('Source dimensions changed')
                image.convert('RGB').save(input_path)
            payload = dict(image_path=str(input_path.resolve()), prompt=job['prompt'],
                           negative_prompt=job['negative_prompt'], seed=job['seed'],
                           infer_steps=4, guidance_scale=1.0)
            if response_path.exists():
                saved = json.loads(response_path.read_text())
                if saved['recipe_sha256'] != job_hash:
                    raise ValueError('Saved response belongs to another recipe')
                response = saved['response']
            else:
                atomic_json(pending, dict(recipe_sha256=job_hash, payload=payload))
                result = session.post(args.url, json=payload, timeout=args.timeout)
                result.raise_for_status()
                response = result.json()
                atomic_json(response_path, dict(recipe_sha256=job_hash, response=response))
            if (response['source_dimensions'] != job['source_dimensions'] or
                    response['target_shape'] != job['sampling']['target_shape'] or
                    response['canvas_policy'] != 'source_aspect_v1'):
                raise ValueError('Generated canvas differs from frozen recipe')
            raw = Path(response['result_path'])
            with Image.open(raw) as image:
                if list(image.size) != response['target_shape'][::-1]:
                    raise ValueError('Raw image has wrong dimensions')
                small = image.convert('RGB').resize(tuple(job['source_dimensions']), Image.Resampling.LANCZOS)
                small.save(directory / 'night.png')
            shutil.copyfile(raw, directory / 'night_full.png')
            atomic_json(directory / 'generation.json', dict(response=response, recipe_sha256=job_hash,
                        prompt=job['prompt'], negative_prompt=job['negative_prompt'], seed=job['seed'],
                        source_sha256=job['source_sha256']))
            record = dict(job, recipe_sha256=job_hash, historical_quality=job['historical_quality'],
                          quality_audit_status='not_run_for_reproduction', eligible_for_training=False,
                          source_path=str(source.resolve()))
            record.update({field: sha256(directory / name) for name, field in FILES.items()})
            record['matches_historical_png'] = record['output_sha256'] == job['output_sha256']
            record['matches_historical_raw_png'] = record['raw_output_sha256'] == job['raw_output_sha256']
            atomic_json(directory / 'record.json', record)
            input_path.unlink()
            print(f'{index}/{len(jobs)} generated {job["sample_id"]}', flush=True)
        collect(args.output, jobs)


def collect(root, jobs):
    manifest = root / '.manifest.jsonl.tmp'
    table = root / '.pairs.tsv.tmp'
    columns = ('sample_id', 'city', 'place_id', 'style_id', 'source_path', 'output_path', 'raw_output_path')
    with manifest.open('w') as f, table.open('w', newline='') as t:
        writer = csv.DictWriter(t, fieldnames=columns, delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        for job in jobs:
            directory = pair_path(root, job)
            row = json.loads((directory / 'record.json').read_text())
            check_files(directory, row)
            row.update(output_path=str((directory / 'night.png').resolve()),
                       raw_output_path=str((directory / 'night_full.png').resolve()),
                       metadata_path=str((directory / 'generation.json').resolve()))
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
            writer.writerow(row)
    manifest.replace(root / 'manifest.jsonl')
    table.replace(root / 'pairs.tsv')
    atomic_json(root / 'complete.json', dict(count=len(jobs),
                manifest_sha256=sha256(root / 'manifest.jsonl'),
                pairs_tsv_sha256=sha256(root / 'pairs.tsv')))


def export_existing(args, jobs):
    # This path preserves existing bytes; GPU generation is never needed for relocation.
    with output_lock(args.output):
        for job in jobs:
            src = pair_path(args.dataset, job)
            check_files(src, job)
            source = source_path(args, job)
            directory = pair_path(args.output, job)
            if directory.exists():
                raise ValueError(f'Destination exists; refusing to overwrite: {directory}')
            directory.mkdir(parents=True)
            for name in FILES:
                shutil.copyfile(src / name, directory / name)
            (directory / 'source.jpg').symlink_to(source.resolve())
            atomic_json(directory / 'record.json', dict(job, recipe_sha256=fingerprint(job),
                        source_path=str(source.resolve()), export_mode='byte_exact_copy'))
        collect(args.output, jobs)


def status(root, jobs):
    """Inspect receipts without loading models, contacting HTTP, or hashing PNGs."""
    counts = Counter()
    for job in jobs:
        directory = pair_path(root, job)
        record = directory / 'record.json'
        if record.exists():
            value = json.loads(record.read_text())
            key = 'completed_receipts' if value.get('recipe_sha256') == fingerprint(job) else 'conflicting_receipts'
        elif (directory / 'response.json').exists():
            key = 'saved_responses'
        elif (directory / 'request.json').exists():
            key = 'uncertain_requests'
        else:
            key = 'not_started'
        counts[key] += 1
    return dict(selected=len(jobs), output=str(root), receipt_only=True,
                image_hashes_checked=False, counts=dict(counts))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=('inspect', 'status', 'verify-sources', 'generate', 'verify-results', 'export-existing'), nargs='?', default='inspect')
    p.add_argument('--recipes', type=Path, default=ROOT / 'recipes')
    p.add_argument('--source-root', type=Path, default=Path(os.environ.get('GSVNIGHT_SOURCE_ROOT', '/home/admin123/github/WORKSPACE/dataset/gsv-cities')))
    p.add_argument('--dataset', type=Path, default=Path(os.environ.get('GSVNIGHT_DATASET', '/home/admin123/github/datasets/GSV_cities_night')))
    p.add_argument('--output', type=Path, default=ROOT.parent / 'output' / 'night_replay')
    p.add_argument('--city')
    p.add_argument('--place-id', type=int)
    p.add_argument('--limit', type=int)
    p.add_argument('--url', default='http://127.0.0.1:8001/generate')
    p.add_argument('--timeout', type=float, default=900)
    p.add_argument('--retry-uncertain', action='store_true')
    p.add_argument('--execute', action='store_true', help='Required for generation and copying existing images')
    args = p.parse_args()
    if args.limit is not None and args.limit < 1:
        p.error('--limit must be positive')
    args.output = args.output.resolve()
    if args.output == args.dataset.resolve() or args.output.is_relative_to(args.dataset.resolve()):
        p.error('Output must be separate from the published dataset')
    jobs = read_jobs(args)
    if args.command == 'inspect':
        first = {k: v for k, v in jobs[0].items() if k not in ('prompt', 'historical_quality')}
        print(json.dumps(dict(count=len(jobs), by_city=dict(Counter(j['city'] for j in jobs)), example=first), ensure_ascii=False, indent=2))
    elif args.command == 'status':
        print(json.dumps(status(args.output, jobs), ensure_ascii=False, indent=2))
    elif args.command == 'verify-sources':
        for job in jobs:
            source_path(args, job)
        print(f'Verified {len(jobs)} exact sources')
    elif args.command == 'verify-results':
        for job in jobs:
            directory = pair_path(args.output, job)
            record = json.loads((directory / 'record.json').read_text())
            if record['recipe_sha256'] != fingerprint(job):
                raise ValueError('Recipe changed')
            check_files(directory, record)
        print(f'Verified {len(jobs)} result pairs')
    elif not args.execute:
        print(f'Plan: {args.command}, {len(jobs)} pairs -> {args.output}; add --execute to run')
    elif args.command == 'generate':
        generate(args, jobs)
    else:
        export_existing(args, jobs)


if __name__ == '__main__':
    main()
