"""SALAD teacher/student adapters using the upstream, unmodified aggregator.

SALAD source: https://github.com/serizba/salad (GPL-3.0).
The official source is an explicit local dependency, not copied into this repo.
"""
import importlib.util
from pathlib import Path

import torch
from torch import nn


def salad_options(config, channels):
    options = dict(num_channels=channels, num_clusters=config['salad_num_clusters'],
                   cluster_dim=config['salad_cluster_dim'], token_dim=config['salad_token_dim'])
    if options['num_clusters'] * options['cluster_dim'] + options['token_dim'] != config['descriptor_dim']:
        raise ValueError('SALAD descriptor_dim must equal clusters*cluster_dim + token_dim')
    if any(type(x) is not int or x <= 0 for x in options.values()):
        raise ValueError('SALAD dimensions must be positive integers')
    return options


def salad_source(config):
    path = Path(config['salad_source'])/'models/aggregators/salad.py'
    if not path.is_file():
        raise FileNotFoundError(f'Clone the official SALAD source first: {path}')
    return path


def aggregation(config, channels):
    path = salad_source(config)
    spec = importlib.util.spec_from_file_location('_asym_salad_aggregator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SALAD(**salad_options(config, channels))


class DinoSALAD(nn.Module):
    """Official normalized CLS/patch features, with an explicit trainable tail."""
    def __init__(self, config, unfreeze_n_blocks=0):
        super().__init__()
        self.model = torch.hub.load(config['dino_source'], 'dinov2_vitb14',
                                    source='local', pretrained=False)
        self.unfreeze_n_blocks = unfreeze_n_blocks
        if type(unfreeze_n_blocks) is not int or not 0 <= unfreeze_n_blocks <= len(self.model.blocks):
            raise ValueError('Invalid number of trainable SALAD DINOv2 blocks')
        self.model.requires_grad_(False)
        if unfreeze_n_blocks:
            for block in self.model.blocks[-unfreeze_n_blocks:]:
                block.requires_grad_(True)

    def forward(self, images):
        b, _, h, w = images.shape
        frozen = len(self.model.blocks) - self.unfreeze_n_blocks
        with torch.no_grad():
            tokens = self.model.prepare_tokens_with_masks(images)
            for block in self.model.blocks[:frozen]:
                tokens = block(tokens)
        for block in self.model.blocks[frozen:]:
            tokens = block(tokens)
        tokens = self.model.norm(tokens)
        patch = self.model.patch_embed.patch_size[0]
        features = tokens[:, 1:].reshape(b, h//patch, w//patch, -1).permute(0, 3, 1, 2)
        return features, tokens[:, 0]


class TeacherSALAD(nn.Module):
    def __init__(self, config, unfreeze_n_blocks=None):
        super().__init__()
        tail = config.get('unfreeze_n_blocks', 0) if unfreeze_n_blocks is None else unfreeze_n_blocks
        self.backbone = DinoSALAD(config, tail)
        self.aggregator = aggregation(config, self.backbone.model.embed_dim)

    def forward(self, images):
        return self.aggregator(self.backbone(images))


class GallerySALAD(TeacherSALAD):
    def __init__(self, config):
        super().__init__(config, unfreeze_n_blocks=0)
        from reproduction.asym_model import load_teacher_weights
        self.load_state_dict(load_teacher_weights(config['teacher_weights']), strict=True)
        self.requires_grad_(False)
        self.eval()


class StudentSALAD(nn.Module):
    def __init__(self, config, pretrained=True):
        super().__init__()
        import timm
        self.backbone = timm.create_model(config['student_name'], pretrained=pretrained,
            features_only=True, out_indices=(config['student_feature_index'],))
        self.aggregator = aggregation(config, self.backbone.feature_info.channels()[-1])

    def forward(self, images):
        features = self.backbone(images)[-1]
        # CNNs have no CLS token: a parameter-free global average provides it.
        return self.aggregator((features, features.mean(dim=(-2, -1))))
