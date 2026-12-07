"""Five mutually exclusive camera conditions for generated GSV night queries."""

from pathlib import Path

import numpy as np
from PIL import ImageFilter, ImageEnhance
import torch

from reproduction.camera_augmentation import (
    CameraAugmentation, camera_seed, _directional_blur, _linear_to_srgb, _pil, _srgb_to_linear,
)
from reproduction.benchmarks import sha256

PROFILE = Path('configs/mobilevitv2/camera_operations.json')

BRANCHES = ('clean', 'legacy', 'bright_warm', 'dark_shadows', 'low_color')
PROBABILITIES = (.20, .40, .20, .10, .10)
METRICS = (*BRANCHES, 'motion', 'shadow_protected', 'noise', 'gray', 'defocus')


def identity():
    return dict(mode='conditional', probabilities=dict(zip(BRANCHES, PROBABILITIES)),
                implementation_sha256=sha256(__file__), legacy_profile_sha256=sha256(PROFILE),
                student_branch='night_only', teacher_target='clean day/night fusion')


class ConditionalCamera:
    def __init__(self, config, epoch, transform):
        self.seed, self.epoch = config['seed'], epoch
        self.transform = transform
        self.camera_operations = CameraAugmentation.from_json(PROFILE)
        self.noise = CameraAugmentation(dict(version=1, status='exploratory',
            conditions=['night'], operations={'noise': {'shot_peak': [1500, 4000], 'read_std': [0., .002]}}))

    def apply(self, image, row):
        key = camera_seed(self.seed, self.epoch, row['night_sha256'], row['source_index'])
        def rng(name):
            return np.random.default_rng(camera_seed(key, name))

        branch = rng('branch').choice(BRANCHES, p=PROBABILITIES)
        flags = np.zeros(2 + len(METRICS), dtype=np.uint8)
        def mark(name):
            flags[2 + METRICS.index(name)] = 1

        mark(branch)
        if branch == 'clean':
            return self.transform(image), flags
        flags[0] = 1
        if branch == 'legacy':
            result = self.camera_operations.apply(image, seed=key, condition='night')
            return self.transform(result), flags

        if branch == 'bright_warm':
            linear = _srgb_to_linear(np.asarray(image, dtype=np.float32) / 255)
            red = rng('warm').uniform(1.03, 1.12)
            linear *= np.float32(2 ** rng('bright_ev').uniform(.3, .8))
            linear *= np.array([red, 1., 1./red], dtype=np.float32)
            image = _pil(_linear_to_srgb(linear))
        elif branch == 'dark_shadows':
            rgb = np.asarray(image, dtype=np.float32) / 255
            y = rgb @ np.array([.2126, .7152, .0722], dtype=np.float32)
            protected = (y < .05).mean() > .40
            if protected:
                mark('shadow_protected')
            else:
                w = np.clip((.75-y)/.50, 0., 1.)
                w = w*w*(3.-2.*w)
                linear = _srgb_to_linear(rgb) * np.exp2(-rng('dark_ev').uniform(.3,.7)*w[...,None])
                image = _pil(_linear_to_srgb(linear))
            if rng('noise_gate').random() < .5:
                image = self.noise.apply(image, seed=camera_seed(key,'noise'), condition='night')
                mark('noise')
            elif protected:
                flags[0] = 0
        else:
            if rng('gray_gate').random() < .5:
                image = image.convert('L').convert('RGB')
                mark('gray')
            else:
                image = ImageEnhance.Color(image).enhance(rng('color').uniform(0.,.25))

        tensor = image
        for step in self.transform.transforms[:-1]:
            tensor = step(tensor)
        if branch == 'bright_warm' and rng('motion_gate').random() < .5:
            pixels = tensor.permute(1,2,0).numpy()
            blur = _directional_blur(pixels, int(rng('motion_length').choice([3,5])),
                                     rng('motion_angle').uniform(-90,90))
            tensor = torch.from_numpy(blur).permute(2,0,1)
            mark('motion')
        elif branch == 'low_color' and rng('defocus_gate').random() < .5:
            resized = _pil(tensor.permute(1,2,0).numpy())
            softened = resized.filter(ImageFilter.GaussianBlur(rng('defocus').uniform(.4,.8)))
            tensor = torch.from_numpy(np.asarray(softened,dtype=np.float32)/255).permute(2,0,1)
            mark('defocus')
        return self.transform.transforms[-1](tensor), flags
