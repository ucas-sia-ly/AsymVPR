"""Seeded WORKSPACE camera perturbations, applied to original night pixels."""
from pathlib import Path

import numpy as np

from reproduction.camera_augmentation import (CameraAugmentation, camera_seed,
    _linear_to_srgb, _srgb_to_linear, _pil)
from reproduction.evaluate import sha256

ORDER = 'before_to_tensor_resize_normalize'


def camera_identity(config):
    if not config.get('camera_profile'):
        return None
    if config.get('camera_order') != ORDER or config.get('camera_teacher_target') != 'clean_night':
        raise ValueError('Camera experiment requires pre-Tensor/Resize/Normalize order and clean-night teacher targets')
    profile = Path(config['camera_profile'])
    implementation = Path(__file__).with_name('camera_augmentation.py')
    if sha256(profile) != config.get('camera_profile_sha256'):
        raise ValueError('Camera profile SHA256 mismatch')
    if sha256(implementation) != config.get('camera_implementation_sha256'):
        raise ValueError('Camera implementation SHA256 mismatch')
    aug = CameraAugmentation.from_json(profile)
    mixture = config.get('camera_mixture')
    if mixture is not None and mixture not in ('clean20_v1_65_under15', 'highlight_guard15'):
        raise ValueError(f'Unknown camera mixture: {mixture}')
    identity = dict(profile=str(profile), profile_sha256=aug.sha256, profile_content=aug.profile,
        implementation_sha256=sha256(implementation),
        source='/home/admin123/github/WORKSPACE/salad/workflow/camera_augmentation.py',
        order=['original_size_RGB', 'camera_degradation', 'ToTensor', 'Resize_bicubic_antialias', 'ImageNet_Normalize'],
        parameter_pixel_units='original image pixels, before resizing',
        teacher_target='frozen clean generated-night features; never degraded',
        evaluation='clean original queries and fixed teacher galleries; never degraded',
        rng='local NumPy generator keyed by training seed, epoch and immutable night SHA/source index')
    if mixture == "highlight_guard15":
        identity.update(mixture=mixture, max_new_clipping_fraction=0.01)
    elif mixture:
        identity.update(mixture=mixture, underexposure_ev=[-0.8, -0.3])
    return identity


class NightCamera:
    def __init__(self, config, epoch):
        self.identity = camera_identity(config)
        self.augmentation = CameraAugmentation(self.identity['profile_content'])
        self.mixture = config.get('camera_mixture')
        if self.mixture == 'clean20_v1_65_under15':
            self.augmentation.profile['probability'] = 1.0
        self.seed, self.epoch = config['seed'], epoch

    def apply(self, image, row):
        seed = camera_seed(self.seed, self.epoch, row.get('night_sha256', row['night_path']), row['source_index'])
        if self.mixture == 'highlight_guard15':
            # Keep the v1 skip decision and all other operator draws paired.
            if np.random.default_rng(camera_seed('highlight', seed)).random() < 0.15 / 0.8:
                augmentation = guarded_camera(self.augmentation, image, seed)
                result = augmentation.apply(image, seed=seed, condition='night')
                return result, result is not image
        elif self.mixture:
            rng = np.random.default_rng(camera_seed('branch', seed))
            branch = rng.random()
            if branch < 0.20:
                return image, False
            if branch >= 0.85:
                return underexpose(image, rng.uniform(-0.8, -0.3)), True
        result = self.augmentation.apply(image, seed=seed, condition='night')
        # Upstream returns the input object exactly when the profile is skipped.
        return result, result is not image


def underexpose(image, ev):
    pixels = np.asarray(image.convert('RGB'), dtype=np.float32) / 255.
    return _pil(_linear_to_srgb(_srgb_to_linear(pixels) * 2 ** ev))

def guarded_camera(augmentation, image, seed):
    profile = augmentation.profile
    rng = np.random.default_rng(seed)
    if rng.random() >= profile['probability']:
        return augmentation
    op = profile['operations']['gain_gamma']
    if rng.random() >= op['probability']:
        return augmentation
    gain = rng.uniform(*op['gain'])
    maxima = np.asarray(image).max(axis=2)
    histogram = np.bincount(maxima.ravel(), minlength=256)
    cumulative = histogram[254::-1].cumsum()
    over = np.flatnonzero(cumulative > maxima.size // 100)
    if not len(over):
        return augmentation
    level = 254 - int(over[0])
    if level == 0:
        return augmentation
    # One float32 ULP below the threshold prevents ties from clipping.
    cap = float(np.nextafter(np.float32(1) / (np.float32(level) / 255.0).astype(np.float32),
                             np.float32(0), dtype=np.float32))
    if gain <= cap:
        return augmentation
    adjusted = CameraAugmentation(profile)
    adjusted.profile['operations']['gain_gamma']['gain'] = [cap, cap]
    return adjusted
