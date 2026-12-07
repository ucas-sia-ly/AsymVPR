"""Evaluate the best and final MobileViTv2 students with the fixed daytime gallery."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from reproduction import evaluate
from reproduction.asym_model import GalleryBoQ, StudentBoQ
from reproduction.benchmarks import json_sha256, sha256
from reproduction.feature_io import BoundedFeatureRows
from reproduction.night_benchmarks import night_protocols
from reproduction.monitoring import TrainingLogger
from reproduction.run import configure_cuda

class RetrievalStudent(StudentBoQ):
    """Match the attention computation used for the night-query benchmarks."""
    def forward(self, images):
        return self.aggregator(self.backbone(images)[-1], return_attention=True)[0]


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
    target = root/'transfer_cache'/json_sha256(identity)/'features.npy'
    if not evaluate.cache_complete(target, identity):
        evaluate.extract_features(model, paths, target, identity, config, 'cuda', 32, 1,
                                  ExtractionLogger(logger,index), role)
    return target


def evaluate_student(config, root, *, after_training=False):
    teacher = Path(config['teacher_weights'])
    directory = Path(config['output_dir'])
    done = json.loads((directory/'completed.json').read_text())
    models = {name: checkpoint_for_evaluation(directory, done, last)[0]
              for name, last in [('new_best', False), ('new_last', True)]}
    benches = night_protocols(config)
    out = root/'student_transfer'
    existing = out/'summary.json'
    if existing.exists():
        saved = json.loads(existing.read_text())
        if not saved.get('standalone', False):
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
    metadata = config if after_training else dict(stage="student", models=hashes)
    with TrainingLogger(config=metadata, total_steps=total) as logger:
        step = 0
        for label, path in models.items():
            gallery_model = GalleryBoQ(config).cuda().eval()
            state = evaluate.load_inference_checkpoint(path)
            evaluate.validate_inference_checkpoint(state, config, gallery_sha)
            query_model = RetrievalStudent(config, pretrained=False).cuda().eval()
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
                    models=hashes,status='complete' if step==len(benches)*len(models) else 'running'))
            del gallery_model,query_model
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', nargs='?', choices=['student'])
    parser.add_argument('--root', type=Path, default=Path('runs/reproduce_mobilevitv2/drop_reject'))
    parser.add_argument('--config', type=Path, help='defaults to ROOT/night.json')
    # Existing evaluation queues may still pass these equivalent flags.
    parser.add_argument('--night-only', '--standalone', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = json.loads((args.config or args.root/'night.json').read_text())
    evaluate_student(config, args.root)


if __name__ == '__main__':
    main()
