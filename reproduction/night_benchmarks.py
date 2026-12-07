"""The eight night-query protocols used to evaluate best and last checkpoints."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from reproduction.benchmarks import Benchmark, build_benchmark, checked_positives, json_sha256, sha256

ROOT = Path('/home/admin123/github/datasets')


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def flag(value):
    if str(value).lower() not in ('true', 'false'):
        raise ValueError(f'Invalid boolean: {value}')
    return str(value).lower() == 'true'


def positives(refcoords, qcoords):
    r, q = np.asarray(refcoords, float), np.asarray(qcoords, float)
    if not np.isfinite(r).all() or not np.isfinite(q).all():
        raise ValueError('Nonfinite coordinates')
    return [np.asarray(sorted(x), np.int64) for x in cKDTree(r).query_ball_point(q, 25.)]


def msls(split, dataset_root=None):
    root = Path(dataset_root or ROOT) / f'msls_{split}'
    cities = ['cph', 'sf'] if split == 'val' else ['miami', 'athens', 'buenosaires', 'stockholm', 'bengaluru', 'kampala']
    refs, queries, gt, sources = [], [], [], {}
    excluded = 0
    for city in cities:
        selected = {}
        for role in ('database', 'query'):
            base = root / city / role
            post, raw = rows(base / 'postprocessed.csv'), rows(base / 'raw.csv')
            for fn in ('postprocessed.csv', 'raw.csv'):
                sources[str(base / fn)] = sha256(base / fn)
            if len(post) != len(raw) or any(a['key'] != b['key'] for a,b in zip(post,raw)):
                raise ValueError(f'MSLS metadata order mismatch {base}')
            selected[role] = [a for a,b in zip(post,raw) if not flag(b['pano']) and
                              (flag(a['night']) if role == 'query' else not flag(a['night']))]
        db, qs = selected['database'], selected['query']
        offset = len(refs)
        refs.extend(root / city / 'database/images' / (x['key'] + '.jpg') for x in db)
        if not qs:
            continue
        ps = positives([[x['easting'], x['northing']] for x in db],
                       [[x['easting'], x['northing']] for x in qs])
        for q,p in zip(qs,ps):
            if not len(p):
                excluded += 1
                continue
            queries.append(root / city / 'query/images' / (q['key'] + '.jpg'))
            gt.append(p + offset)
    return Benchmark(f'msls_{split}_night_day',root,refs,queries,checked_positives(gt,len(refs),len(queries)),
        dict(type='custom night-label subset; not official all/subtask benchmark',
             query='all postprocessed night=True, raw pano=False',gallery='all night=False, pano=False',
             positive='same-city UTM Euclidean <=25m',excluded_no_positive=excluded),sources)


def svox(dataset_root=None):
    root = Path(dataset_root or ROOT) / 'svox/images/test'
    refs, queries = sorted((root/'gallery').glob('*.jpg')), sorted((root/'queries_night').glob('*.jpg'))
    def xy(p):
        fields = p.name.split('@')
        return [float(fields[1]),float(fields[2])]
    gt = positives([xy(p) for p in refs],[xy(p) for p in queries])
    keep = [i for i,p in enumerate(gt) if len(p)]
    return Benchmark('svox_test_night',root,refs,[queries[i] for i in keep],[gt[i] for i in keep],
        dict(type='test night queries',positive='UTM Euclidean <=25m',
             queries_before_gt_filter=len(queries),excluded_no_positive=len(queries)-len(keep)),{})


def tokyo_night_layout(benchmark, source_path, mat_path):
    """Return the N-labeled query indices and official 25 m ground truth.

    The trusted local source binds the official NetVLAD MAT SHA. CSV field 6
    supplies D/S/N labels, while official MAT coordinates define 25 m positives.
    """
    from scipy.io import loadmat
    from scipy.spatial import cKDTree
    source_path, mat_path = Path(source_path), Path(mat_path)
    if not source_path.is_file() or not mat_path.is_file():
        return dict(available=False, reason='Trusted Tokyo time-of-day source/MAT not present; full 315 is mixed D/S/N')
    source = json.loads(source_path.read_text())
    if (source.get('dataset') != 'Tokyo247' or source.get('split') != 'test'
            or sha256(mat_path) != source.get('mat_sha256')
            or source.get('night_label_rule') != 'queries/<qImageFn stem>.csv, column 6 (zero-based index 5) == N'):
        raise ValueError('Trusted Tokyo night source/MAT provenance mismatch')
    data = loadmat(mat_path, squeeze_me=True, struct_as_record=False)['dbStruct']
    if data.whichSet != 'test' or float(data.posDistThr) != 25. or float(data.posDistSqThr) != 625.:
        raise ValueError('Tokyo night diagnostic requires official test MAT and 25 m positives')
    root = benchmark.root
    official_refs = [(root / 'database_gsv_vga' / Path(str(n)).with_suffix('.png')).resolve()
                     for n in np.atleast_1d(data.dbImageFns)]
    official_queries = [str(n) for n in np.atleast_1d(data.qImageFns)]
    if (len(set(official_refs)) != len(official_refs) or len(set(official_queries)) != len(official_queries)
            or len(official_refs) != source['gallery_count'] or len(official_queries) != source['official_full_query_count']
            or set(official_refs) != set(benchmark.references)
            or {p.name for p in benchmark.queries} != set(official_queries)):
        raise ValueError('Tokyo complete query/gallery identities differ from bound official MAT')
    current_ref_index = {path: i for i, path in enumerate(benchmark.references)}
    official_to_current = np.asarray([current_ref_index[path] for path in official_refs], np.int64)
    query_index = {name: i for i, name in enumerate(official_queries)}
    selected, night_ids, csv_hashes = [], [], []
    for index, query in enumerate(benchmark.queries):
        metadata = query.with_suffix('.csv')
        with metadata.open(newline='') as stream:
            rows = list(csv.reader(stream))
        if (len(rows) != 1 or len(rows[0]) < 9 or rows[0][0] != query.name
                or rows[0][5] not in ('D', 'S', 'N')):
            raise ValueError(f'Invalid Tokyo time-of-day metadata: {metadata}')
        csv_hashes.append([query.name, sha256(metadata)])
        if rows[0][5] == 'N':
            selected.append(index); night_ids.append(query.name)
    if len(selected) != source['night_query_count'] or set(night_ids) != set(source['night_ids']):
        raise ValueError('Tokyo night IDs do not match the independently bound N-label metadata')
    ref_xy, query_xy = np.asarray(data.utmDb, np.float64).T, np.asarray(data.utmQ, np.float64).T
    if (ref_xy.shape != (len(official_refs), 2) or query_xy.shape != (len(official_queries), 2)
            or not np.isfinite(ref_xy).all() or not np.isfinite(query_xy).all()):
        raise ValueError('Invalid official Tokyo UTM coordinates')
    gt = cKDTree(ref_xy).query_ball_point(query_xy[[query_index[n] for n in night_ids]], 25.)
    positives = [np.sort(official_to_current[row]) for row in gt]
    if any(not len(row) for row in positives):
        raise ValueError('Tokyo night query has no official positive; refusing silent exclusion')
    definition = dict(selection='CSV field 6 == N; verified against bound official 105-query ID set',
        ground_truth='official MAT UTM <=25 m; current full-gallery indices mapped by exact image path',
        selection_role='fixed final diagnostic, never checkpoint selection',
        source_sha256=sha256(source_path), mat_sha256=sha256(mat_path),
        csv_labels_sha256=json_sha256(csv_hashes),
        ground_truth_sha256=json_sha256([p.tolist() for p in positives]),
        differing_gt_rows_from_main_protocol=sum(not np.array_equal(p, benchmark.positives[i])
                                                for p, i in zip(positives, selected)),
        limitation=source.get('local_query_release_note', ''))
    return dict(available=True, indices=selected, ids=night_ids, positives=positives,
                definition=definition)


def tokyo105(tokyo, layout):
    if not layout['available'] or len(layout['indices']) != 105:
        raise ValueError('Verified Tokyo105 labels are required')
    return Benchmark('tokyo105_night', tokyo.root, tokyo.references,
        [tokyo.queries[i] for i in layout['indices']], layout['positives'],
        layout['definition'], tokyo.source_files)


def load_protocol(path, locations=None):
    path = Path(path)
    record = json.loads(path.read_text())
    body = {k: v for k, v in record.items() if k != 'record_sha256'}
    if record.get('record_sha256') != json_sha256(body):
        raise ValueError(f'Protocol receipt checksum mismatch: {path}')
    def local(value):
        target = Path(value)
        for old_root, new_root in (locations or {}).items():
            if target.is_relative_to(old_root):
                return Path(new_root) / target.relative_to(old_root)
        return target

    sources = {str(local(source)): checksum for source, checksum in body['source_files'].items()}
    for source, checksum in sources.items():
        if sha256(source) != checksum:
            raise ValueError(f'Night ground-truth source changed: {source}')
    for image, checksum in body.get('image_sha256', {}).items():
        if sha256(local(image)) != checksum:
            raise ValueError(f'Gardens original-image mapping bytes changed: {image}')
    refs = [local(p).resolve(strict=True) for p in body['references']]
    queries = [local(p).resolve(strict=True) for p in body['queries']]
    if set(refs) & set(queries):
        raise ValueError('Additional night protocol has overlapping query/gallery files')
    gt = checked_positives([np.asarray(row) for row in body['positives']], len(refs), len(queries))
    return Benchmark(body['name'], local(body['root']), refs, queries, gt, body['protocol'],
                     {str(path.resolve()): sha256(path), **sources})


def night_protocols(config):
    from reproduction.benchmarks import DEFAULT_DATA, SALAD_METADATA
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
