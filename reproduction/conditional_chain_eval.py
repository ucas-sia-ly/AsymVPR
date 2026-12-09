"""Evaluate initial/best/final students or the 1:8 teacher on fixed night protocols."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from reproduction import evaluate
from reproduction.asym_model import GalleryBoQ, StudentBoQ, model_kind
from reproduction.benchmarks import json_sha256, sha256
from reproduction.feature_io import BoundedFeatureRows
from reproduction.night_benchmarks import night_protocols
from reproduction.monitoring import TrainingLogger
from reproduction.run import configure_cuda

class RetrievalStudent(StudentBoQ):
    """Match the attention computation used for the night-query benchmarks."""
    def forward(self, images):
        return self.aggregator(self.backbone(images)[-1], return_attention=True)[0]


class RetrievalTeacher(GalleryBoQ):
    """Preserve the attention path used to train and validate the 1:8 teacher."""
    def forward(self, images):
        return self.aggregator(self.backbone(images), return_attention=True)[0]


def models_for(config):
    if model_kind(config) == 'salad':
        from reproduction.salad_model import GallerySALAD, StudentSALAD
        return GallerySALAD, StudentSALAD, GallerySALAD
    return GalleryBoQ, RetrievalStudent, RetrievalTeacher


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


class ExtractionLogger:
    def __init__(self, logger, pair_step):
        self.logger, self.step = logger, pair_step

    def log(self, _images, **metrics):
        elapsed = next((v for k, v in metrics.items() if k.endswith('/elapsed_seconds')), None)
        images = next((v for k, v in metrics.items() if k.endswith('/images')), None)
        if elapsed and images is not None:
            metrics['eval/current_extraction_images_per_second'] = images / elapsed
        self.logger.log(self.step, **metrics)


def checked_metrics(pred, benchmark):
    pred = np.asarray(pred)
    if (pred.shape != (len(benchmark.queries), 10) or pred.dtype.kind not in 'iu'
            or pred.min() < 0 or pred.max() >= len(benchmark.references)):
        raise ValueError('Top-10 rows/indices do not match this night protocol')
    hits = np.asarray([[bool(np.isin(row[:k], pos).any()) for k in (1, 5, 10)]
                       for row, pos in zip(pred, benchmark.positives)])
    return evaluate.recall_at_k(pred, benchmark.positives, (1, 5, 10)), hits


def features(root, paths, config, weight_hash, role, model, logger, index):
    identity = evaluate.feature_identity(paths, config, weight_hash, role)
    cache = Path(config.get('transfer_cache_dir', root/'transfer_cache'))
    target = cache/json_sha256(identity)/'features.npy'
    if not evaluate.cache_complete(target, identity):
        evaluate.extract_features(model, paths, target, identity, config, 'cuda', 32, 1,
                                  ExtractionLogger(logger,index), role)
    return target


def evaluate_student(config, root, *, after_training=False, baseline=False):
    if baseline and after_training:
        raise ValueError('The initial daytime baseline is an evaluation-only task')
    teacher = Path(config['teacher_weights'])
    if baseline:
        models = {'day_initial': Path(config['init_checkpoint'])}
    else:
        directory = Path(config['output_dir'])
        done = json.loads((directory/'completed.json').read_text())
        models = {name: checkpoint_for_evaluation(directory, done, last)[0]
                  for name, last in [('new_best', False), ('new_last', True)]}
    benches = night_protocols(config)
    stage = 'baseline' if baseline else 'student'
    out = root/('baseline_transfer' if baseline else 'student_transfer')
    existing = out/'summary.json'
    if existing.exists():
        saved = json.loads(existing.read_text())
        if not saved.get('standalone', False) or saved.get('stage', stage) != stage:
            raise ValueError(f'Output already contains a different evaluation mode: {out}')
    out.mkdir(parents=True,exist_ok=True)
    configure_cuda()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    descriptions = {bench.name: bench.describe() for bench in benches}
    rows = {}
    gallery_sha = sha256(teacher)
    hashes = {name:sha256(path) for name,path in models.items()}
    total = done['steps'] if after_training else len(benches) * len(models)
    metadata = config if after_training else dict(stage=stage, models=hashes)
    with TrainingLogger(config=metadata, total_steps=total) as logger:
        step = 0
        for label, path in models.items():
            gallery_class, query_class, _ = models_for(config)
            gallery_model = gallery_class(config).cuda().eval()
            state = evaluate.load_inference_checkpoint(path)
            evaluate.validate_inference_checkpoint(state, config, gallery_sha)
            query_model = query_class(config, pretrained=False).cuda().eval()
            query_model.load_state_dict(state['model'], strict=True)
            del state
            for bench in benches:
                log_step = total if after_training else step
                name = bench.name
                ref = features(root,bench.references,config,gallery_sha,'gallery_teacher',gallery_model,logger,log_step)
                query = features(root,bench.queries,config,hashes[label],'student_query',query_model,logger,log_step)
                with BoundedFeatureRows(ref) as r, BoundedFeatureRows(query) as q:
                    pred, _ = evaluate.exact_topk(r,q,10,64,1024,'cuda',reference_bank='auto')
                metric,hits = checked_metrics(pred,bench)
                dest = out/name
                dest.mkdir(exist_ok=True)
                np.save(dest/(label+'_hits.npy'),hits)
                np.save(dest/(label+'_top10.npy'),pred)
                row = dict(metrics_percent=metric, checkpoint_sha256=hashes[label],teacher_sha256=gallery_sha)
                rows.setdefault(name,{})[label] = row
                step+=1
                logger.log(total if after_training else step,**{f'{name}/{label}/{k}':v for k,v in metric.items()})
                evaluate.atomic_json(out/'summary.json',dict(results=rows,unavailable={},protocols=descriptions,standalone=True,
                    stage=stage, models=hashes, checkpoint_paths={name: str(path) for name, path in models.items()},
                    teacher_sha256=gallery_sha,
                    status='complete' if step==len(benches)*len(models) else 'running'))
            del gallery_model,query_model
            torch.cuda.empty_cache()


def evaluate_baseline(config, root):
    """Evaluate the initial daytime student without requiring night training outputs."""
    return evaluate_student(config, root, baseline=True)


def evaluate_teacher(config, root):
    """Use each exported teacher checkpoint for both gallery and query images."""
    config = dict(config)
    config.pop('selection_config', None)
    directory = Path(config['output_dir'])
    done = json.loads((directory/'completed.json').read_text())
    if done['identity']['config'] != config:
        raise ValueError('Teacher evaluation config differs from the completed training')
    models = {name: directory/(label+'.pt')
              for name, label in [('new_best', 'best'), ('new_last', 'last')]}
    states = {name: evaluate.load_inference_checkpoint(path) for name, path in models.items()}
    for state in states.values():
        if state.get('identity') != done['identity']:
            raise ValueError('Teacher export does not match the training identity')
    if states['new_last']['step'] != done['steps']:
        raise ValueError('Final teacher export does not match completed training steps')
    del states
    return evaluate_encoders(config, root, models, 'teacher_transfer')


def evaluate_gallery(config, root):
    """A frozen published daytime model needs no fabricated training receipt."""
    return evaluate_encoders(config, root, {'day_teacher': Path(config['teacher_weights'])},
                             'gallery_transfer', frozen_day=True)


def evaluate_encoders(config, root, models, output_name, frozen_day=False):
    benches = night_protocols(config)
    out = root/output_name
    out.mkdir(parents=True, exist_ok=True)
    configure_cuda()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    descriptions = {bench.name: bench.describe() for bench in benches}
    hashes = {name: sha256(path) for name, path in models.items()}
    rows, step = {}, 0
    with TrainingLogger(config=dict(stage='teacher', models=hashes),
                        total_steps=len(benches)*len(models)) as logger:
        for label, path in models.items():
            eval_config = dict(config, teacher_weights=str(path), precision='float32')
            gallery_class, _, teacher_class = models_for(eval_config)
            model = (gallery_class if frozen_day else teacher_class)(eval_config).cuda().eval()
            for bench in benches:
                reference = features(root, bench.references, eval_config, hashes[label],
                                     'gallery_teacher', model, logger, step)
                query = features(root, bench.queries, eval_config, hashes[label],
                                 'teacher_query', model, logger, step)
                with BoundedFeatureRows(reference) as r, BoundedFeatureRows(query) as q:
                    predictions, _ = evaluate.exact_topk(r, q, 10, 64, 1024, 'cuda', reference_bank='auto')
                metrics, hits = checked_metrics(predictions, bench)
                dest = out/bench.name
                dest.mkdir(exist_ok=True)
                np.save(dest/(label+'_hits.npy'), hits)
                np.save(dest/(label+'_top10.npy'), predictions)
                rows.setdefault(bench.name, {})[label] = dict(
                    metrics_percent=metrics, checkpoint_sha256=hashes[label],
                    encoder_protocol='same checkpoint for query and gallery')
                step += 1
                logger.log(step, **{f'{bench.name}/{label}/{key}': value for key, value in metrics.items()})
                evaluate.atomic_json(out/'summary.json', dict(
                    results=rows, protocols=descriptions, models=hashes,
                    status='complete' if step == len(benches)*len(models) else 'running'))
            del model
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', nargs='?', choices=['student', 'teacher', 'baseline', 'gallery'], default='student')
    parser.add_argument('--root', type=Path, default=Path('runs/reproduce_mobilevitv2/drop_reject'))
    parser.add_argument('--config', type=Path, help='defaults to ROOT/night.json')
    # Existing evaluation queues may still pass these equivalent flags.
    parser.add_argument('--night-only', '--standalone', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = json.loads((args.config or args.root/('teacher.json' if args.stage == 'teacher' else 'night.json')).read_text())
    if args.stage == 'teacher':
        evaluate_teacher(config, args.root)
    elif args.stage == 'gallery':
        evaluate_gallery(config, args.root)
    elif args.stage == 'baseline':
        evaluate_baseline(config, args.root)
    else:
        evaluate_student(config, args.root)


if __name__ == '__main__':
    main()
