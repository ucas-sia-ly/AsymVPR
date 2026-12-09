"""Frozen public VPR models; no training or test-set model selection."""
import importlib.util
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models as tv_models
from torchvision import transforms as T
from torchvision.transforms import functional as TF


METHODS = ('netvlad', 'cosplace', 'mixvpr', 'eigenplaces', 'salad', 'boq_day', 'anyloc')


def module_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class PairModel(nn.Module):
    def __init__(self, backbone, aggregator):
        super().__init__()
        self.backbone, self.aggregator = backbone, aggregator

    def forward(self, images):
        return self.aggregator(self.backbone(images))


class HlocOutput(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model({'image': images})['global_descriptor']


def hard_vlad(descriptors, centers):
    """AnyLoc cosine assignment, per-cluster residual sums and L2 normalization.

    The descriptor/cluster residual tensor is never materialized in full.
    Empty clusters stay zero; the published fixed vocabulary is never refitted.
    """
    descriptors = F.normalize(descriptors, dim=-1)
    labels = (descriptors @ F.normalize(centers, dim=-1).T).argmax(-1)
    outputs = []
    for row, ids in zip(descriptors, labels):
        clusters = []
        for k, center in enumerate(centers):
            residual = (row[ids == k] - center).sum(dim=0)
            clusters.append(F.normalize(residual, dim=0))
        outputs.append(F.normalize(torch.stack(clusters).flatten(), dim=0))
    return torch.stack(outputs)


class AnyLoc(nn.Module):
    def __init__(self, dino, centers):
        super().__init__()
        self.dino = dino
        self.register_buffer('centers', centers)
        self.values = None
        self.hook = dino.blocks[31].attn.qkv.register_forward_hook(self.capture)

    def capture(self, _module, _inputs, output):
        self.values = output

    def forward(self, images):
        self.dino(images)
        values, self.values = self.values, None
        # DINOv2-G, layer 31, value facet, omit CLS; exactly the official demo.
        values = values[:, 1:, 2 * (values.shape[-1] // 3):]
        return hard_vlad(F.normalize(values, dim=-1), self.centers)


def build_model(method, config):
    if method not in METHODS:
        raise ValueError(f'Unsupported comparison method: {method}')
    root, spec = Path(config['source_root']), config['methods'][method]
    weights = Path(spec['weights'])
    if method in ('cosplace', 'eigenplaces'):
        name = 'CosPlace' if method == 'cosplace' else 'EigenPlaces'
        sys.path.insert(0, str(root / name))
        if method == 'cosplace':
            from cosplace_model import cosplace_network as network
            # The final public state supplies every backbone parameter.
            with patch.object(network, 'get_pretrained_torchvision_model',
                              lambda _: tv_models.resnet50(weights=None)):
                model = network.GeoLocalizationNet('ResNet50', 2048)
        else:
            from eigenplaces_model import eigenplaces_network as network
            def backbone(_):
                return nn.Sequential(*list(tv_models.resnet50(weights=None).children())[:-2]), 2048
            with patch.object(network, '_get_backbone', backbone):
                model = network.GeoLocalizationNet_('ResNet50', 2048)
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    elif method == 'mixvpr':
        backbone = module_file('_comparison_mix_backbone', root / 'MixVPR/models/backbones/resnet.py')
        aggregator = module_file('_comparison_mix_pool', root / 'MixVPR/models/aggregators/mixvpr.py')
        model = PairModel(backbone.ResNet('resnet50', pretrained=False, layers_to_crop=[4]),
                          aggregator.MixVPR(in_channels=1024, in_h=20, in_w=20,
                              out_channels=1024, mix_depth=4, mlp_ratio=1, out_rows=4))
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    elif method == 'salad':
        backbone = module_file('_comparison_salad_backbone', root / 'SALAD/models/backbones/dinov2.py')
        aggregator = module_file('_comparison_salad_pool', root / 'SALAD/models/aggregators/salad.py')
        dino = torch.hub.load(config['dino_source'], 'dinov2_vitb14', source='local', pretrained=False)
        with patch.object(torch.hub, 'load', return_value=dino):
            encoder = backbone.DINOv2('dinov2_vitb14', num_trainable_blocks=4,
                                      norm_layer=True, return_token=True)
        model = PairModel(encoder, aggregator.SALAD(num_channels=768, num_clusters=64,
                                                   cluster_dim=128, token_dim=256))
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    elif method == 'netvlad':
        sys.path.insert(0, str(root / 'hloc'))
        from hloc.extractors.netvlad import NetVLAD
        expected = Path(torch.hub.get_dir()) / 'netvlad/VGG16-NetVLAD-Pitts30K.mat'
        if not weights.is_file() or weights.resolve() != expected.resolve():
            raise ValueError('HLOC must use the preverified local Pitts30K struct checkpoint')
        model = HlocOutput(NetVLAD({'model_name': 'VGG16-NetVLAD-Pitts30K', 'whiten': True}))
    elif method == 'boq_day':
        from reproduction.asym_model import GalleryBoQ
        model = GalleryBoQ(dict(config['benchmark_config'], teacher_weights=str(weights)))
    else:
        # Meta initialization + a read-only mapped checkpoint avoids two 4.3GB
        # host copies of DINOv2-G. Loading is still strict, FP32, and complete.
        with torch.device('meta'):
            dino = torch.hub.load(config['dino_source'], 'dinov2_vitg14', source='local', pretrained=False)
        state = torch.load(weights, map_location='cpu', weights_only=True, mmap=True)
        dino.load_state_dict(state, strict=True, assign=True)
        del state
        centers = torch.load(spec['vocabulary'], map_location='cpu', weights_only=True)
        if centers.shape != (32, 1536) or not torch.isfinite(centers).all():
            raise ValueError('Wrong AnyLoc urban vocabulary')
        model = AnyLoc(dino, centers)
    return model.requires_grad_(False).float().eval()


def preprocess(image, recipe):
    """Preserve native aspect ratios except the explicit MixVPR/SALAD/BoQ recipes."""
    if recipe['mode'] == 'square':
        size = recipe['size']
        if recipe['tensor_first']:
            image = TF.to_tensor(image)
            image = TF.resize(image, [size, size], interpolation=T.InterpolationMode.BICUBIC,
                              antialias=True)
        else:
            image = TF.to_tensor(TF.resize(image, [size, size],
                interpolation=T.InterpolationMode.BILINEAR, antialias=True))
    else:
        image = TF.to_tensor(image)
        if recipe['mode'] == 'anyloc':
            h, w = image.shape[-2:]
            if max(h, w) > 1024:
                ratio = 1024 / max(h, w)
                image = TF.resize(image, [int(h * ratio), int(w * ratio)],
                                  interpolation=T.InterpolationMode.BICUBIC, antialias=True)
            h, w = image.shape[-2:]
            image = TF.center_crop(image, [(h // 14) * 14, (w // 14) * 14])
    if recipe.get('normalize', True):
        image = TF.normalize(image, [.485, .456, .406], [.229, .224, .225])
    return image
