"""Epoch-wise random rewiring of the conditional camera's sampled operations."""
from collections import Counter
from pathlib import Path
import json
import os
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch

from reproduction.benchmarks import json_sha256, sha256
from reproduction.camera_augmentation import camera_seed, _directional_blur, _linear_to_srgb, _pil, _srgb_to_linear
from reproduction.conditional_camera import BRANCHES, PROBABILITIES, METRICS, ConditionalCamera, identity

# Preserve each operator's position relative to resize and its branch's order.
LEGACY = ('gain_gamma', 'saturation', 'bloom', 'motion_blur', 'vignette', 'noise', 'jpeg')


def sample(camera, row):
    key = camera_seed(camera.seed, camera.epoch, row['night_sha256'], row['source_index'])
    def rng(tag):
        return np.random.default_rng(camera_seed(key, tag))
    branch = str(rng('branch').choice(BRANCHES, p=PROBABILITIES))
    ops = {}
    if branch == 'legacy':
        with Image.open(row['night_path']) as im:
            camera.camera_operations.apply(im, seed=key, condition='night', record=ops)
    elif branch == 'bright_warm':
        ops['exposure'] = rng('bright_ev').uniform(.3, .8)
        ops['warm'] = rng('warm').uniform(1.03, 1.12)
        if rng('motion_gate').random() < .5:
            ops['motion'] = [int(rng('motion_length').choice([3,5])), rng('motion_angle').uniform(-90,90)]
    elif branch == 'dark_shadows':
        with Image.open(row['night_path']) as im:
            im = im.convert('RGB')
        rgb = np.asarray(im, dtype=np.float32) / 255
        y = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
        if (y < .05).mean() <= .40:
            ops['shadow'] = rng('dark_ev').uniform(.3,.7)
            w = np.clip((.75-y)/.50, 0., 1.)
            im = _pil(_linear_to_srgb(_srgb_to_linear(rgb) * np.exp2(-ops['shadow']*(w*w*(3.-2.*w))[...,None])))
        if rng('noise_gate').random() < .5:
            camera.noise.apply(im, seed=camera_seed(key,'noise'), condition='night', record=ops)
    elif branch == 'low_color':
        if rng('gray_gate').random() < .5:
            ops['gray'] = True
        else:
            ops['color'] = rng('color').uniform(0.,.25)
        if rng('defocus_gate').random() < .5:
            ops['defocus'] = rng('defocus').uniform(.4,.8)
    return branch, ops


def rewire(plans, seed):
    """Random degree-preserving edge swaps. Never duplicate an operation in a row."""
    rng = random.Random(seed)
    slots = [(i, op, value) for i, (_, ops) in enumerate(plans) for op, value in ops.items()]
    members = [set(ops) for _, ops in plans]
    original = [m.copy() for m in members]
    for _ in range(8 * len(slots)):
        a, b = rng.randrange(len(slots)), rng.randrange(len(slots))
        i, x, p = slots[a]
        j, y, q = slots[b]
        if i == j or (x != y and (x in members[j] or y in members[i])):
            continue
        members[i].remove(x)
        members[i].add(y)
        members[j].remove(y)
        members[j].add(x)
        slots[a], slots[b] = (i, y, q), (j, x, p)
    out = [{} for _ in plans]
    for i, op, value in slots:
        out[i][op] = value
    if any(len(ops) != len(m) for ops, m in zip(out, original)):
        raise RuntimeError('Per-image camera budget changed')
    def inventory(rows):
        return Counter((k,json.dumps(v,sort_keys=True)) for ops in rows for k,v in ops.items())
    if inventory(out) != inventory(ops for _,ops in plans):
        raise RuntimeError('Camera parameter multiset changed')
    return out, dict(branches=dict(Counter(branch for branch,_ in plans)),
        frequencies=dict(Counter(op for ops in out for op in ops)),
        images=len(out), changed=sum(a!=b for a,b in zip(original,members)),
        operations=len(slots), zero_operations=members.count(set()))


class _Draws:
    def __init__(self, camera, records):
        self.camera, self.records = camera, records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        return sample(self.camera, self.records[i])


def _as_list(batch):
    return batch


class ShuffledCamera(ConditionalCamera):
    def __init__(self, config, epoch, transform, records):
        super().__init__(config, epoch, transform)
        folder = Path(config['camera_plan_dir'])
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'epoch_{epoch+1:02d}.json'
        sig = json_sha256([identity(), sha256(__file__), sha256(Path(__file__).with_name('camera_augmentation.py')),
                           self.seed, epoch, [(r['source_index'], r['night_sha256']) for r in records]])
        if not path.exists():
            batches = torch.utils.data.DataLoader(_Draws(self, records), batch_size=64,
                num_workers=config.get('plan_workers', 4), collate_fn=_as_list,
                generator=torch.Generator().manual_seed(self.seed+epoch))
            plans = [p for batch in batches for p in batch]
            shuffled, stats = rewire(plans, camera_seed(self.seed, epoch, 'rewire'))
            rows = [[r['source_index'], branch, ops] for r,(branch,_),ops in zip(records,plans,shuffled,strict=True)]
            doc = dict(identity=sig, stats=stats, rows=rows, sha256=json_sha256(rows))
            tmp = path.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(doc, separators=(',',':')))
            tmp.replace(path)
            print('Shuffled camera', epoch+1, stats, flush=True)
        else:
            doc = json.loads(path.read_text())
        if doc['identity'] != sig or doc['sha256'] != json_sha256(doc['rows']):
            raise RuntimeError('Incompatible camera plan')
        self.plan = {i:(branch,ops) for i,branch,ops in doc['rows']}
        if len(self.plan) != len(records):
            raise ValueError('Expected one camera plan per source')

    def apply(self, image, row):
        branch, ops = self.plan[row['source_index']]
        flags = np.zeros(2+len(METRICS), dtype=np.uint8)
        flags[0] = bool(ops)
        flags[2+METRICS.index(branch)] = 1  # original assignment, before the shuffle
        for name in ('motion','noise','gray','defocus'):
            flags[2+METRICS.index(name)] = name in ops
        if 'exposure' in ops or 'warm' in ops:
            linear = _srgb_to_linear(np.asarray(image, dtype=np.float32)/255)
            red = ops.get('warm',1.)
            linear *= np.float32(2**ops.get('exposure',0.))
            linear *= np.array([red,1.,1./red],dtype=np.float32)
            image = _pil(_linear_to_srgb(linear))
        if 'shadow' in ops:
            rgb = np.asarray(image,dtype=np.float32)/255
            y = rgb @ np.array([.2126,.7152,.0722],dtype=np.float32)
            w = np.clip((.75-y)/.50,0.,1.)
            image = _pil(_linear_to_srgb(_srgb_to_linear(rgb) * np.exp2(-ops['shadow']*(w*w*(3.-2.*w))[...,None])))
        if 'color' in ops:
            image = ImageEnhance.Color(image).enhance(ops['color'])
        if 'gray' in ops:
            image = image.convert('L').convert('RGB')
        if any(k in ops for k in LEGACY):
            image = self.camera_operations.apply(image, seed=0, condition='night', replay=ops)
        tensor = image
        for fn in self.transform.transforms[:-1]:
            tensor = fn(tensor)
        if 'motion' in ops:
            blur = _directional_blur(tensor.permute(1,2,0).numpy(), *ops['motion'])
            tensor = torch.from_numpy(blur).permute(2,0,1)
        if 'defocus' in ops:
            image = _pil(tensor.permute(1,2,0).numpy()).filter(ImageFilter.GaussianBlur(ops['defocus']))
            tensor = torch.from_numpy(np.asarray(image,dtype=np.float32)/255).permute(2,0,1)
        return self.transform.transforms[-1](tensor), flags
