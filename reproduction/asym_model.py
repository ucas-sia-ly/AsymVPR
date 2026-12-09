"""BoQ/SALAD query models, descriptor-space identities and Eq. (8)."""
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

from src.boq import BoQ


def model_kind(config):
    kind = config.get('aggregation', 'boq')
    if kind not in ('boq', 'salad'):
        raise ValueError(f'Unsupported aggregation: {kind}')
    return kind


def build_student(config, pretrained=True):
    if model_kind(config) == 'salad':
        from reproduction.salad_model import StudentSALAD
        return StudentSALAD(config, pretrained)
    return StudentBoQ(config, pretrained)


def build_gallery(config):
    if model_kind(config) == 'salad':
        from reproduction.salad_model import GallerySALAD
        return GallerySALAD(config)
    return GalleryBoQ(config)


def space_identity(config):
    """Extra SALAD identity; legacy BoQ receipts remain byte-for-byte compatible."""
    if model_kind(config) == 'boq':
        return {}
    from reproduction.benchmarks import sha256
    from reproduction.salad_model import salad_source, salad_options
    salad_options(config, 768)
    return dict(model_space='salad', salad_num_clusters=config['salad_num_clusters'],
                salad_cluster_dim=config['salad_cluster_dim'], salad_token_dim=config['salad_token_dim'],
                salad_source_sha256=sha256(salad_source(config)),
                salad_adapter_sha256=sha256(Path(__file__).with_name('salad_model.py')))


def load_teacher_weights(path):
    """Read a frozen gallery state dictionary."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    return state.get('model', state)


def aggregation_config(config):
    """Use one descriptor space for the teacher, student and cached statistics."""
    channels, dimension = config['proj_channels'], config['descriptor_dim']
    if (type(channels) is not int or type(dimension) is not int
            or channels <= 0 or dimension <= 0 or dimension % channels):
        raise ValueError('descriptor_dim must be a positive multiple of proj_channels')
    return dict(proj_channels=channels, num_queries=config['num_queries'],
                num_layers=config['num_layers'], row_dim=dimension // channels)


class StudentBoQ(nn.Module):
    def __init__(self, config, pretrained=True):
        super().__init__()
        import timm
        self.backbone = timm.create_model(
            config['student_name'], pretrained=pretrained,
            features_only=True, out_indices=(config.get('student_feature_index', 3),),
        )
        self.aggregator = BoQ(in_channels=self.backbone.feature_info.channels()[-1],
                              **aggregation_config(config))

    def forward(self, images):
        return self.aggregator(self.backbone(images)[-1], return_attention=self.training)[0]


class GalleryBoQ(nn.Module):
    def __init__(self, config):
        super().__init__()
        from src.backbones import DinoV2
        # Construct without a second network download; load the complete VPR state below.
        dino = torch.hub.load(config['dino_source'], 'dinov2_vitb14',
                              source='local', pretrained=False)
        self.backbone = DinoV2(dino=dino, unfreeze_n_blocks=0)
        self.aggregator = BoQ(in_channels=dino.embed_dim, **aggregation_config(config))
        self.load_state_dict(load_teacher_weights(config['teacher_weights']), strict=True)
        self.requires_grad_(False)
        self.eval()

    def forward(self, images):
        return self.aggregator(self.backbone(images), return_attention=self.training)[0]


def asym_loss(q, g, place_ids, centroids, variances, temperature=0.05,
              gamma=15., chunk_size=4096, reduction='mean'):
    """Eq. (8), all other places as negatives, unnormalised arithmetic centroids.

    Chunk the fixed bank to bound temporary logits. Autograd saves the chunks
    and computes the exact logsumexp over the complete geographical bank.
    reduction='none' returns each query's loss for separately weighted groups.
    """
    if reduction not in ('mean', 'none'):
        raise ValueError('Asymmetric loss reduction must be mean or none')
    positive = (q * g).sum(-1) / temperature
    regularizer = gamma / (2 * temperature ** 2) * (q.square() * variances[place_ids]).sum(-1)
    negative_lse = torch.full_like(positive, -torch.inf)
    for start in range(0, len(centroids), chunk_size):
        stop = min(start + chunk_size, len(centroids))
        logits = q @ centroids[start:stop].T / temperature
        own = (place_ids >= start) & (place_ids < stop)
        rows = own.nonzero(as_tuple=True)[0]
        logits[rows, place_ids[rows] - start] = -torch.inf
        negative_lse = torch.logaddexp(negative_lse, torch.logsumexp(logits, dim=-1))
    losses = F.softplus(negative_lse + regularizer - positive)
    return losses.mean() if reduction == 'mean' else losses
