"""Extract final per-image recipes; never select sources or rewrite prompts."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def freeze(dataset, output):
    receipt = json.loads((dataset / 'complete.json').read_text())
    manifest = dataset / 'manifest.jsonl'
    if sha256(manifest) != receipt['manifest_sha256']:
        raise ValueError('Published manifest differs from complete.json')
    output.mkdir(parents=True, exist_ok=False)
    cities, styles, stages = Counter(), Counter(), Counter()
    seen, ids = set(), set()
    recovered = []
    quality_keys = ('raw_quality_verdict', 'quality_audit_status', 'passed',
                    'eligible_for_training', 'eligibility_basis', 'status',
                    'base_quality_passed', 'content_status', 'verification_pending',
                    'included_under_user_policy', 'place_split_eligibility')
    with manifest.open() as src, gzip.GzipFile(str(output / 'jobs.jsonl.gz'), 'wb', mtime=0) as dst:
        for line in src:
            row = json.loads(line)
            key = (row['city'], row['place_id'])
            if key in seen or row['sample_id'] in ids or row['condition'] != 'night':
                raise ValueError(f'Duplicate identity or wrong condition: {key}')
            seen.add(key)
            ids.add(row['sample_id'])
            job = {k: row[k] for k in ('sample_id', 'city', 'place_id', 'style_id',
                   'prompt', 'seed', 'source_sha256', 'source_dimensions',
                   'output_sha256', 'raw_output_sha256', 'metadata_sha256', 'sampling',
                   'dataset_stage', 'generation_campaign', 'dataset_identity')}
            job.update(source_relpath=f"Images/{row['city']}/{Path(row['source_path']).name}",
                       negative_prompt=row.get('negative_prompt', ''),
                       historical_quality={k: row[k] for k in quality_keys if k in row},
                       historical_result_sha256=row['result_sha256'])
            if not job['sampling']:
                pair = dataset / 'pairs' / row['city'] / str(row['place_id'])
                metadata = pair / 'generation.json'
                if sha256(metadata) != row['metadata_sha256']:
                    raise ValueError('Missing sampling: original sidecar checksum mismatch')
                sidecar = json.loads(metadata.read_text())
                if sidecar['seed'] != row['seed'] or sidecar['source_dimensions'] != row['source_dimensions']:
                    raise ValueError('Sidecar source/seed mismatch')
                job['sampling'] = {k: sidecar[k] for k in
                                   ('canvas_policy', 'source_dimensions', 'target_shape', 'raw_dimensions')}
                job['sampling_recovered_from'] = 'sha256_verified_generation_sidecar'
                recovered.append(row['sample_id'])
            sampling = job['sampling']
            if (sampling['canvas_policy'] != 'source_aspect_v1' or
                    sampling['source_dimensions'] != job['source_dimensions'] or
                    sampling['raw_dimensions'] != sampling['target_shape'][::-1]):
                raise ValueError('Inconsistent sampling dimensions')
            dst.write((json.dumps(job, ensure_ascii=False) + '\n').encode())
            cities[row['city']] += 1
            styles[row['style_id']] += 1
            stages[row['dataset_stage']] += 1
    if len(seen) != receipt['count'] or dict(cities) != receipt['by_city']:
        raise ValueError('Published coverage does not match receipt')
    summary = dict(count=len(seen), by_city=dict(cities), by_style=dict(styles),
                   by_stage=dict(stages), jobs_sha256=sha256(output / 'jobs.jsonl.gz'),
                   original_manifest_sha256=receipt['manifest_sha256'],
                   sampling_recovered_from_sidecar=recovered,
                   published_receipt=receipt)
    (output / 'receipt.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'published_receipt'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True, help='Must be a new directory')
    args = p.parse_args()
    freeze(args.dataset, args.output)
