"""Teacher-specific galleries and matched query hits for conditional teacher experiments."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from reproduction import evaluate
from reproduction.asym_model import GalleryBoQ
from reproduction.benchmarks import json_sha256, sha256
from reproduction.feature_io import BoundedFeatureRows
from reproduction.gsv_night_transfer import HistoricalStudent, checkpoint_for_evaluation, protocols, standalone_night_protocols
from reproduction.monitoring import TrainingLogger
from reproduction.night_backfill import checked_metrics, ExtractionLogger
from reproduction.run import configure_cuda

ROOT = Path('runs/conditional_teacher_1to8')
PREVIOUS = Path('runs/gsv_conditional_night_v1/night_transfer')
OLD = Path('runs/boq_checkpoint_quality_unfiltered_v1/trials/all')


def features(root, paths, config, weight_hash, role, model, logger, index):
    identity = evaluate.feature_identity(paths, config, weight_hash, role)
    target = root/'transfer_cache'/json_sha256(identity)/'features.npy'
    if not evaluate.cache_complete(target, identity):
        evaluate.extract_features(model, paths, target, identity, config, 'cuda', 32, 1,
                                  ExtractionLogger(logger,index), role)
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['teacher','student'])
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--config', type=Path, help='defaults to ROOT/night.json')
    parser.add_argument('--standalone', action='store_true', help='student best and last on eight night protocols')
    parser.add_argument('--previous-teacher', type=Path, default=OLD)
    parser.add_argument('--night-only', action='store_true', help='Evaluate the night-query protocols, excluding diagnostics')
    args = parser.parse_args()
    stage = args.stage
    if args.standalone and stage != 'student':
        parser.error('--standalone requires the student stage')
    config = json.loads((args.config or args.root/'night.json').read_text())
    teacher = Path(config['teacher_weights'])
    models = {'previous_final': args.previous_teacher/'final.pt',
              'previous_best': args.previous_teacher/'best_night_mean.pt', 'new_best': teacher}
    if stage == 'student':
        directory = Path(config['output_dir'])
        done = json.loads((directory/'completed.json').read_text())
        models = {name: checkpoint_for_evaluation(directory,done,last)[0]
                  for name,last in [('new_best',False),('new_last',True)]}
    if args.standalone:
        previous = None
        benches = [(bench, None) for bench in standalone_night_protocols(config)]
        unavailable = {}
    else:
        previous = json.loads((PREVIOUS/'summary.json').read_text())
        benches, unavailable = protocols()
    if args.night_only:
        benches = [(b, source) for b, source in benches if not b.name.endswith('_diagnostic')]
    out = args.root/(stage+'_transfer')
    existing = out/'summary.json'
    if existing.exists():
        saved = json.loads(existing.read_text())
        if saved.get('standalone', False) != args.standalone:
            raise ValueError(f'Output already contains a different evaluation mode: {out}')
    out.mkdir(parents=True,exist_ok=True)
    configure_cuda()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    descriptions = {bench.name: bench.describe() for bench, _ in benches}
    rows = {}
    hashes = {name:sha256(path) for name,path in models.items()}
    with TrainingLogger(config=dict(stage=stage,models=hashes), total_steps=len(benches)*len(models)) as logger:
        step = 0
        for label, path in models.items():
            gallery_cfg = dict(config,teacher_weights=str(path if stage=='teacher' else teacher))
            gallery_sha = sha256(gallery_cfg['teacher_weights'])
            gallery_model = GalleryBoQ(gallery_cfg).cuda().eval()
            query_model = gallery_model
            if stage == 'student':
                state = evaluate.load_inference_checkpoint(path)
                evaluate.validate_inference_checkpoint(state,config,gallery_sha)
                query_model = HistoricalStudent(config,pretrained=False).cuda().eval()
                query_model.load_state_dict(state['model'],strict=True)
                del state
            for bench,_ in benches:
                name = bench.name
                ref = features(args.root,bench.references,config,gallery_sha,'gallery_teacher',gallery_model,logger,step)
                query = features(args.root,bench.queries,config,hashes[label],stage+'_query',query_model,logger,step)
                with BoundedFeatureRows(ref) as r, BoundedFeatureRows(query) as q:
                    pred, _ = evaluate.exact_topk(r,q,10,64,1024,'cuda',reference_bank='auto')
                metric,hits = checked_metrics(pred,bench)
                dest = out/name
                dest.mkdir(exist_ok=True)
                np.save(dest/(label+'_hits.npy'),hits)
                np.save(dest/(label+'_top10.npy'),pred)
                row = dict(metrics_percent=metric, checkpoint_sha256=hashes[label],teacher_sha256=gallery_sha)
                if args.standalone:
                    controls = {}
                elif stage == 'student':
                    if previous['protocols'][name] != descriptions[name]:
                        raise ValueError('Historical evaluation protocol changed: '+name)
                    controls = {'current_student':PREVIOUS/name/'conditional_hits.npy'}
                    if sha256(controls['current_student']) != previous['results'][name]['conditional']['hits_sha256']:
                        raise ValueError('Current student hit file changed')
                    rows.setdefault(name,{})['current_student'] = previous['results'][name]['conditional']
                else:
                    controls = {k:dest/(k+'_hits.npy') for k in ('previous_final','previous_best') if label=='new_best'}
                for key,hitpath in controls.items():
                    old=np.load(hitpath)
                    row.setdefault('paired',{})[key]=dict(gained=int((hits[:,0]&~old[:,0]).sum()),
                        lost=int((~hits[:,0]&old[:,0]).sum()),delta_pp=100*float(hits[:,0].mean()-old[:,0].mean()))
                rows.setdefault(name,{})[label] = row
                step+=1
                logger.log(step,**{f'{name}/{label}/{k}':v for k,v in metric.items()})
                evaluate.atomic_json(out/'summary.json',dict(results=rows,unavailable=unavailable,protocols=descriptions,standalone=args.standalone,
                    models=hashes,status='complete' if step==len(benches)*len(models) else 'running'))
            del gallery_model,query_model
            torch.cuda.empty_cache()

if __name__=='__main__':
    main()
