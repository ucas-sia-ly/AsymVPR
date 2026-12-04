"""Fine-tune the published BoQ at generated:real=1:8 with conditional night views."""
import fcntl
import json
import os
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms as T

from reproduction.benchmarks import Benchmark
from reproduction.conditional_camera import ConditionalCamera
from reproduction.data import transform
from reproduction.train_dino_gsv_mixed import (
    MixedViews, TrainingLogger, atomic_json, configure_cuda, load_records, run, sha256, trial_summary,
)
from reproduction.night_eval import load_svox_dev

ROOT = Path('runs/conditional_teacher_1to8')
CFG = Path('configs/conditional_teacher_1to8.json')


class ConditionalViews(MixedViews):
    def __init__(self, config, rows):
        super().__init__(config, rows)
        self.keys = [(r['night_sha256'], r['source_index']) for r in rows]
        resize = transform(config['train_image_size']).transforms[:-1]
        self.camera = ConditionalCamera(config, 0, T.Compose([*resize, torch.nn.Identity()]))
        self.post = T.Compose(self.transform.transforms[1:])

    def batches(self, seed, epoch, ratio, skip=0):
        for batch in super().batches(seed, epoch, ratio, skip):
            yield [(i, epoch) if i < 0 else i for i in batch]

    def __getitem__(self, index):
        if not isinstance(index, tuple):
            return super().__getitem__(index)
        i, self.camera.epoch = index
        offset = -1-i
        digest, source = self.keys[offset]
        with Image.open(self.night_paths[offset]) as img:
            view, _ = self.camera.apply(img.convert('RGB'), dict(night_sha256=digest, source_index=source))
        # Preserve the teacher's RandAugment -> float -> normalization after camera perturbation.
        return self.post(view.mul(255).round().clamp_(0,255).byte()), self.generated_labels[offset], True


def main():
    cfg = json.loads(CFG.read_text())
    out = ROOT/'teacher'
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        rows = load_records(cfg, 'train')
        assert len(rows) == 58885
        data = ConditionalViews(cfg, rows)
        del rows
        plan = trial_summary(data, cfg, '8:1')
        assert plan['total_steps'] == 4890
        dev = load_svox_dev(cfg)
        benchmark = Benchmark('svox-night-dev', Path(cfg['svox_root']), dev['references'],dev['queries'],
                              dev['positives'],dev['definition'],{})
        identity = dict(config=cfg, batch_plan=plan, selection='svox-night-dev/R@1',
                        init_sha256=sha256(cfg['init_checkpoint']), dev=dev['definition'],
                        manifest_sha256=sha256(Path(cfg['input_dir'])/'records.jsonl'),
                        source_sha256={p:sha256(p) for p in [__file__, 'reproduction/conditional_camera.py',
                            'reproduction/camera_augmentation.py','reproduction/train_dino_gsv_mixed.py',
                            'reproduction/gsv_night_camera.py','reproduction/boq_protocol.py','configs/night_camera_exploratory_v1.json']})
        receipt = out/'experiment.json'
        if receipt.exists() and json.loads(receipt.read_text()) != identity:
            raise RuntimeError('Teacher lineage differs from existing experiment')
        atomic_json(receipt,identity)
        if (out/'completed.json').exists() and (out/'best.pt').is_file():
            return
        configure_cuda()
        torch.set_num_threads(cfg['cpu_threads'])
        with TrainingLogger(run_dir=os.environ.get('TRAIN_TERMINAL_RUN_DIR',str(out)),config=cfg,
                            total_steps=plan['total_steps']) as logger:
            run(cfg,data,identity,out,logger,benchmarks=[benchmark],monitor='svox-night-dev/R@1')


if __name__ == '__main__':
    main()
