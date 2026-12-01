"""CPU checks for teacher checkpoint formats and descriptor-space isolation."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from reproduction.asym_model import GalleryBoQ, aggregation_config
from src.backbones import DinoV2
from src.boq import BoQ


class TinyDino(nn.Module):
    embed_dim = 3

    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(3, 3)])
        self.patch_embed = SimpleNamespace(patch_size=(1, 1))

    def prepare_tokens_with_masks(self, images):
        patches = images.flatten(2).transpose(1, 2)
        return torch.cat((patches[:, :1], patches), dim=1)


@pytest.mark.parametrize('dimension,channels,wrapped', [(8192, 512, True), (12288, 384, False)])
def test_teacher_loads_export_and_published_weights_in_configured_space(
        tmp_path, monkeypatch, dimension, channels, wrapped):
    config = dict(descriptor_dim=dimension, proj_channels=channels,
                  num_queries=4, num_layers=1, dino_source='local-fixture',
                  teacher_weights=str(tmp_path / 'teacher.pt'))
    reference = nn.Module()
    reference.backbone = DinoV2(dino=TinyDino(), unfreeze_n_blocks=1)
    reference.aggregator = BoQ(in_channels=3, **aggregation_config(config))
    weights = reference.state_dict()
    torch.save(dict(model=weights, identity={'fixture': True}) if wrapped else weights,
               config['teacher_weights'])
    monkeypatch.setattr(torch.hub, 'load', lambda *args, **kwargs: TinyDino())
    teacher = GalleryBoQ(config)
    assert not teacher.training
    assert not any(p.requires_grad for p in teacher.parameters())
    images = torch.randn(2, 3, 2, 2)
    with torch.inference_mode():
        actual = teacher(images)
        reference.eval()
        expected = reference.aggregator(reference.backbone(images), return_attention=False)[0]
    assert actual.shape == (2, dimension)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.norm(dim=1), torch.ones(2))
    incompatible = dict(config, descriptor_dim=4096, proj_channels=512)
    with pytest.raises(RuntimeError, match='size mismatch'):
        GalleryBoQ(incompatible)


@pytest.mark.parametrize('dimension,channels', [(8193, 512), (0, 384), (12288, 0)])
def test_invalid_space_fails_instead_of_truncating_output(dimension, channels):
    with pytest.raises(ValueError, match='positive multiple'):
        aggregation_config(dict(descriptor_dim=dimension, proj_channels=channels,
                                num_queries=64, num_layers=2))
