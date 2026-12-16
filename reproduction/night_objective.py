"""Fixed teacher targets for night adaptation in the daytime gallery space."""
import math

import torch
from torch.nn import functional as F

from reproduction.asym_model import asym_loss


NIGHT_TEACHER_WEIGHT = .7


def mix_night_target(teacher_night, teacher_source_day, *, night_weight=NIGHT_TEACHER_WEIGHT):
    """Mix normalized teacher features at a fixed ratio (default 0.7/0.3).

    Targets and cosine diagnostics are detached from both frozen teachers.
    The cosine is recorded for monitoring the training pairs.
    """
    if type(night_weight) not in (float, int) or not 0 <= night_weight <= 1:
        raise ValueError('Night teacher weight must be in [0, 1]')
    if (teacher_night.ndim != 2 or teacher_night.shape != teacher_source_day.shape
            or not teacher_night.shape[0]):
        raise ValueError('Night and source-day teachers must have matching nonempty B x D shapes')
    with torch.no_grad():
        day = F.normalize(teacher_source_day.detach(), dim=-1)
        night = F.normalize(teacher_night.detach(), dim=-1)
        agreement = (day * night).sum(-1).clamp(-1., 1.)
        weight = torch.full_like(agreement, night_weight)
        target = F.normalize((1. - weight[:, None]) * day + weight[:, None] * night, dim=-1)
    return target, weight, agreement


def night_objective(q_night, q_replay, *, teacher_night, teacher_source_day,
                    teacher_replay_day, night_place_ids, replay_place_ids,
                    centroids, variances, temperature=.05, gamma=15.,
                    chunk_size=4096, replay_loss_enabled=True, source_only=False,
                    night_weight=NIGHT_TEACHER_WEIGHT):
    """Average night and day-replay Eq. (8) losses with detached diagnostics.

    Both ID vectors index the original global GSV bank. The night ID is the
    exact source day's place ID; it is never renumbered within a night subset.
    The original daytime covariance remains fixed on both branches.
    Students are unit descriptors from StudentBoQ. Teachers and bank
    arrays are precomputed/frozen. A caller can make one student forward over
    a concatenated night/day batch, then split its output for this objective.
    The replay ablation keeps the same forward batch and night coefficient;
    replay_asym remains a raw diagnostic while replay_contribution becomes zero.
    """
    # The source-only ablation never reads a generated-night descriptor for training.
    if type(source_only) is not bool or source_only != (teacher_night is None):
        raise ValueError('Only the source-only target must omit teacher_night')
    if (q_night.ndim != 2 or q_replay.ndim != 2 or not len(q_night) or not len(q_replay)
            or q_night.shape[1] != q_replay.shape[1]
            or (not source_only and q_night.shape != teacher_night.shape)
            or q_night.shape != teacher_source_day.shape
            or q_replay.shape != teacher_replay_day.shape
            or night_place_ids.shape != (len(q_night),)
            or replay_place_ids.shape != (len(q_replay),)):
        raise ValueError('Invalid student/teacher/label shapes for night and replay branches')
    if not math.isfinite(temperature) or temperature <= 0 or not math.isfinite(gamma) or gamma < 0:
        raise ValueError('Temperature must be positive and gamma nonnegative')
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError('Bank chunk size must be a positive integer')
    if type(replay_loss_enabled) is not bool:
        raise ValueError('Replay loss switch must be a boolean')
    if source_only:
        target = F.normalize(teacher_source_day.detach(), dim=-1)
    else:
        target, weight, agreement = mix_night_target(
            teacher_night, teacher_source_day, night_weight=night_weight)
    # One global-bank pass; each branch contributes half even for unequal lengths.
    losses = asym_loss(torch.cat((q_night, q_replay)),
        torch.cat((target, teacher_replay_day.detach())),
        torch.cat((night_place_ids, replay_place_ids)), centroids, variances,
        temperature, gamma, chunk_size, reduction='none')
    night_loss = losses[:len(q_night)].mean()
    replay_loss = losses[len(q_night):].mean()
    # Disabling replay removes its supervision without doubling night gradients.
    # The caller still forwards the same mixed batch, preserving BatchNorm inputs.
    replay_contribution = .5 * replay_loss if replay_loss_enabled else replay_loss.detach().new_zeros(())
    loss = .5 * night_loss + replay_contribution
    with torch.no_grad():
        metrics = dict(
            night_asym=night_loss.detach(), replay_asym=replay_loss.detach(),
            replay_contribution=replay_contribution.detach(),
            night_teacher_weight=target.new_zeros(()) if source_only else weight.mean(),
            qnight_teacherday_cos=F.cosine_similarity(q_night.detach(), teacher_source_day.detach()).mean(),
        )
        if not source_only:
            metrics.update(teacher_daynight_cos=agreement.mean(),
                qnight_teachernight_cos=F.cosine_similarity(q_night.detach(), teacher_night.detach()).mean())
    return loss, metrics
