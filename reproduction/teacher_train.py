"""Train the selected 1:8 conditional teacher with an explicit filtered night list."""
import argparse
from functools import partial
import fcntl
import json
import math
import os
from pathlib import Path

import lightning as L
import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision import transforms as T
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, Dataset
from torch.utils.data._utils.collate import default_collate

from reproduction.asym_model import load_teacher_weights
from reproduction.benchmarks import Benchmark, sha256
from reproduction.conditional_camera import ConditionalCamera, PROFILE
from reproduction.data import transform
from reproduction.evaluate import atomic_json
from reproduction.monitoring import TrainingLogger
from reproduction.night_data import load_records
from reproduction.night_eval import load_svox_dev
from reproduction.run import atomic_torch_save, configure_cuda
from reproduction.teacher_model import (UPSTREAM_COMMIT, TeacherTrainingModule,
    build_teacher, ValidationImages, input_transform)


def generated_count(images, image_offset=0):
    """Cumulative integer quota for generated:real=1:8."""
    return (image_offset+images)//9-image_offset//9


class TeacherViews(Dataset):
    def __init__(self, config, records=None):
        cache = Path(config['base_cache'])
        self.real_paths = np.load(cache/'paths.npy', mmap_mode='r', allow_pickle=False)
        self.offsets = np.load(cache/'offsets.npy', mmap_mode='r', allow_pickle=False)
        self.labels = np.load(cache/'labels.npy', mmap_mode='r', allow_pickle=False)
        self.place_keys = json.loads((cache/'place_keys.json').read_text())
        self.root = Path(config['gsv_root']).resolve()
        if Path(json.loads((cache/'manifest.json').read_text())['root']).resolve() != self.root:
            raise ValueError('GSV image root does not match the indexed real views')
        if (self.offsets.ndim != 1 or self.offsets[0] != 0 or self.offsets[-1] != len(self.real_paths)
                or len(self.labels) != len(self.real_paths)
                or len(self.place_keys) != len(self.offsets)-1
                or np.any(np.diff(self.offsets) <= 0)
                or not np.array_equal(np.repeat(np.arange(len(self.offsets)-1), np.diff(self.offsets)), self.labels)):
            raise ValueError('GSV real views and place labels are inconsistent')
        self.k, self.places_per_batch = config['img_per_place'], config['batch_size']
        # Preserve the full daytime place pool; filtering only changes which
        # places can contribute a generated night image.
        self.places = np.flatnonzero(np.diff(self.offsets) >= self.k)
        self.city_places = {}
        for label in self.places:
            self.city_places.setdefault(self.place_keys[label][0], []).append(label)
        rows = load_records(config, 'train') if records is None else records
        self.night, self.night_paths = {}, []
        seen = set()
        for row in rows:
            label = row['label']
            if (not 0 <= label < len(self.place_keys)
                    or self.place_keys[label] != [row['city'], row['place_id']]):
                raise ValueError('Generated view has a conflicting city/place label')
            path = str(Path(row['night_path']).resolve())
            if path in seen:
                raise ValueError('Generated image paths must be unique')
            seen.add(path)
            index = len(self.night_paths)
            self.night_paths.append(path)
            self.night.setdefault(label, []).append(-1-index)
        self.steps = math.ceil(len(self.places)/self.places_per_batch)
        if not self.steps:
            raise ValueError('No GSV place has four real views')
        self.transform = input_transform(config['train_image_size'], train=True)
        self.night_keys = [(r['night_sha256'], r['source_index']) for r in rows]
        resize = transform(config['train_image_size']).transforms[:-1]
        self.camera = ConditionalCamera(config, 0, T.Compose([*resize, torch.nn.Identity()]))
        self.post = T.Compose(self.transform.transforms[1:])

    def batch_layout(self, seed, epoch):
        # Upstream reshuffles within cities, uses each place once, and keeps the tail.
        rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
        ordered = []
        for labels in self.city_places.values():
            # Upstream shuffles city dataframe ROWS, then takes place IDs in
            # first-occurrence order; uniform shuffling of place IDs differs
            # when places have unequal numbers of real views.
            rows = np.repeat(labels, np.diff(self.offsets)[labels])
            rows = rng.permutation(rows)
            _, first = np.unique(rows, return_index=True)
            ordered.append(rows[np.sort(first)])
        places = np.concatenate(ordered)
        groups = [places[i:i+self.places_per_batch]
                  for i in range(0, len(places), self.places_per_batch)]
        capacities = [sum(label in self.night for label in labels) for labels in groups]
        counts, offset = [], 0
        for labels, capacity in zip(groups, capacities):
            images = len(labels)*self.k
            counts.append(min(capacity, generated_count(images, offset)))
            offset += images
        deficit = generated_count(offset) - sum(counts)
        # A tail or city with fewer generated views must not narrow the place pool.
        # Redistribute its small quota deficit over other batches, never duplicate.
        while deficit:
            available = [i for i, (n, capacity) in enumerate(zip(counts, capacities)) if n < capacity]
            if not available:
                raise ValueError('Insufficient eligible night views for the 1:8 quota')
            for i in rng.permutation(available)[:deficit]:
                counts[i] += 1
                deficit -= 1
        return list(zip(groups, counts))

    def batches(self, seed, epoch, skip=0):
        for batch, (labels, count) in enumerate(self.batch_layout(seed, epoch)):
            if batch < skip:
                continue
            rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, batch, 1]))
            views = np.stack([rng.choice(np.arange(self.offsets[label], self.offsets[label+1]),
                                        self.k, replace=False) for label in labels])
            candidates = [i for i in rng.permutation(len(labels)) if labels[i] in self.night]
            for i in candidates[:count]:
                views[i, -1] = rng.choice(self.night[labels[i]])
            yield [(i, epoch) if i < 0 else i for i in views.ravel().tolist()]

    def __len__(self):
        return len(self.real_paths) + len(self.night_paths)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            i, self.camera.epoch = index
            offset = -1-i
            digest, source_index = self.night_keys[offset]
            with Image.open(self.night_paths[offset]) as image:
                view, _ = self.camera.apply(image.convert('RGB'),
                    dict(night_sha256=digest, source_index=source_index))
            # Match the retained experiment's camera -> uint8 -> RandAugment order.
            view = self.post(view.mul(255).round().clamp_(0, 255).byte())
            return view, self.generated_labels[offset], True
        path = self.root/self.real_paths[index].decode()
        image = torchvision.io.decode_image(str(path), mode='RGB')
        return self.transform(image), int(self.labels[index]), False

    @property
    def generated_labels(self):
        if not hasattr(self, '_generated_labels'):
            self._generated_labels = np.empty(len(self.night_paths), dtype=np.int64)
            for label, indexes in self.night.items():
                for index in indexes:
                    self._generated_labels[-1-index] = label
        return self._generated_labels


class EpochBatches:
    def __init__(self, data, seed):
        self.data, self.seed, self.epoch = data, seed, 0

    def __iter__(self):
        return self.data.batches(self.seed, self.epoch)

    def __len__(self):
        return self.data.steps


def collate_places(batch, k):
    images, labels, flags = default_collate(batch)
    return images.reshape(-1, k, *images.shape[1:]), labels.reshape(-1, k), int(flags.sum())


def trial_summary(data, config):
    # Metadata only: check every epoch including capacity and the final tail.
    totals = []
    for epoch in range(config['epochs']):
        layout = data.batch_layout(config['seed'], epoch)
        images = sum(len(labels)*data.k for labels, _ in layout)
        generated = sum(count for _, count in layout)
        full_counts = [count for labels, count in layout if len(labels) == data.places_per_batch]
        totals.append(dict(images=images, real=images-generated, generated=generated,
                           generated_per_full_batch_min=min(full_counts, default=generated),
                           generated_per_full_batch_max=max(full_counts, default=generated)))
    return dict(ratio='8:1', places=len(data.places), places_per_batch=data.places_per_batch,
                images_per_full_batch=data.places_per_batch*data.k, img_per_place=data.k,
                steps_per_epoch=data.steps, total_steps=data.steps*config['epochs'],
                epoch_counts=totals)


def resume_epoch(path, identity, steps_per_epoch):
    if not Path(path).is_file():
        return 0
    state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    if state.get('identity') != identity:
        raise RuntimeError('Resume experiment identity changed')
    step = state['global_step']
    if (type(step) is not int or step % steps_per_epoch
            or step//steps_per_epoch != state['epoch']+1):
        raise RuntimeError('Resume requires a completed epoch checkpoint')
    return step//steps_per_epoch


def run(config, data, identity, out, logger, benchmark):
    monitor = "svox-night-dev/R@1"
    # Same seeding, 16-mixed Lightning trainer, optimizer and checkpoint criterion as upstream.
    L.seed_everything(config['seed'], workers=True)
    model = build_teacher(config)
    model.load_state_dict(load_teacher_weights(config['init_checkpoint']), strict=True)
    module = TeacherTrainingModule(model, config, identity, [benchmark], logger)
    checkpointing = ModelCheckpoint(dirpath=out/'checkpoints', monitor=monitor,
        filename='epoch[{epoch:02d}]',
        auto_insert_metric_name=False, save_weights_only=False, save_top_k=3,
        mode='max', save_last=True)
    trainer = Trainer(accelerator='gpu', devices=[0], precision=config['precision'],
        logger=TensorBoardLogger(save_dir=str(out), name='tensorboard', default_hp_metric=False),
        callbacks=[checkpointing], max_epochs=config['epochs'], check_val_every_n_epoch=1,
        num_sanity_val_steps=0, log_every_n_steps=config['log_every'],
        enable_model_summary=False, enable_progress_bar=False)
    options = dict(num_workers=config['num_workers'], pin_memory=False)
    # A bounded prefetch queue changes host memory use, not the P*K metric-learning batch.
    if config['num_workers']:
        options['prefetch_factor'] = 1
    last = out/'checkpoints/last.ckpt'
    sampler = EpochBatches(data, config['seed'])
    sampler.epoch = resume_epoch(last, identity, data.steps)
    train_loader = DataLoader(data, batch_sampler=sampler,
                              collate_fn=partial(collate_places, k=data.k), **options)
    val_loaders = [DataLoader(ValidationImages(b, config['image_size']),
                             batch_size=config['batch_size'], num_workers=0, pin_memory=False)
                   for b in [benchmark]]
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loaders,
                ckpt_path=str(last) if last.is_file() else None)
    for label, path in [('best', checkpointing.best_model_path), ('last', str(last))]:
        state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
        weights = {key.removeprefix('model.'): value for key, value in state['state_dict'].items()}
        atomic_torch_save(out/(label+'.pt'), dict(model=weights, identity=identity,
            epoch=state['epoch']+1, step=state['global_step'], selection=monitor))
        del weights, state
    atomic_json(out/'completed.json', dict(steps=int(trainer.global_step), identity=identity,
                best_checkpoint=checkpointing.best_model_path, selection=monitor))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/teacher_1to8.json'))
    parser.add_argument('--selection-config', type=Path, help='night.json produced by audit select')
    parser.add_argument('--preflight', action='store_true', help='validate membership and sampling without using CUDA')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    default_selection = Path(config.pop('selection_config'))
    selection_path = args.selection_config or default_selection
    selected = json.loads(selection_path.read_text())
    for field in ('input_dir', 'base_cache', 'night_release_root', 'gsv_root',
                  'train_selection', 'train_selection_sha256'):
        config[field] = selected[field]
    if not config['train_selection_sha256'] or sha256(config['train_selection']) != config['train_selection_sha256']:
        raise ValueError('An explicit, intact filtered training list is required')
    torch.set_num_threads(config['cpu_threads'])
    data = TeacherViews(config)
    summary = trial_summary(data, config)
    if (summary['places'] != 62514 or summary['total_steps'] != 4890
            or any(r['generated'] != 27784 or r['real'] != 222272 for r in summary['epoch_counts'])):
        raise ValueError('Training exposure differs from the retained 1:8 recipe')
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.preflight:
        return
    dev = load_svox_dev(config)
    benchmark = Benchmark('svox-night-dev', Path(config['svox_root']), dev['references'], dev['queries'],
                          dev['positives'], dev['definition'], {})
    out = Path(config['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.train.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cache = Path(config['base_cache'])
        identity = dict(config=config, batch_plan=summary, selection='svox-night-dev/R@1',
            upstream_commit=UPSTREAM_COMMIT, init_sha256=sha256(config['init_checkpoint']),
            backbone_sha256=sha256(config['backbone_weights']), dev=dev['definition'],
            manifest_sha256=sha256(Path(config['input_dir'])/'records.jsonl'),
            real_manifest_sha256={name: sha256(cache/name) for name in
                ('manifest.json', 'paths.npy', 'labels.npy', 'offsets.npy', 'place_keys.json')},
            source_sha256={name: sha256(name) for name in ('reproduction/teacher_train.py',
                'reproduction/teacher_model.py', 'reproduction/conditional_camera.py',
                'reproduction/camera_augmentation.py', 'reproduction/asym_model.py',
                'src/backbones.py', 'src/boq.py', str(PROFILE))})
        if config.get('aggregation') == 'salad':
            from reproduction.salad_model import salad_source
            identity['source_sha256'].update({name: sha256(name) for name in
                ('reproduction/salad_model.py', str(salad_source(config)))})
            identity['aggregation'] = 'salad'
        receipt = out/'experiment.json'
        if receipt.exists() and json.loads(receipt.read_text()) != identity:
            raise RuntimeError('Training lineage changed; use a new output directory')
        if (out/'completed.json').is_file():
            return
        atomic_json(receipt, identity)
        configure_cuda()
        with TrainingLogger(run_dir=os.environ.get('TRAIN_TERMINAL_RUN_DIR', str(out/'logs')),
                            config=config, total_steps=summary['total_steps']) as logger:
            run(config, data, identity, out, logger, benchmark)


if __name__ == '__main__':
    main()
