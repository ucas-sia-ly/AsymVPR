import numpy as np
import pytest

from audit import features, policy


def signal(distance, valid=1024):
    provider = dict(architecture='dinov2_vitb14', normalization='ImageNet',
                    checkpoint_sha256='a'*64, repository_python_sha256='b'*64,
                    torch_version='2.8.0+cu128')
    pipeline = features.pipeline_definition(provider, 448, 1)
    mask = np.arange(1024).reshape(32, 32) < valid
    return dict(pipeline=pipeline, pipeline_sha256=features.digest(pipeline),
                grid_shape=[32, 32], dino_distance=np.full((32, 32), distance), valid=mask)


@pytest.mark.parametrize('score,valid,expected', [(.64, 820, 'pass'), (.8, 820, 'unknown'),
                                                 (.800001, 820, 'reject'), (.9, 819, 'unknown'),
                                                 (.1, 819, 'unknown')])
def test_fixed_rule_boundaries_and_coverage_priority(score, valid, expected):
    summary = dict(score=score, valid_patches=valid, valid_fraction=valid/1024)
    assert policy._decision(summary, policy.FIXED_THRESHOLDS) == expected


def test_score_uses_only_dino_distance_and_valid_mask():
    example = signal(.9)
    result = policy.local_dino_summary(example, [.125, .25])
    assert result['score'] == pytest.approx(.9)
    example['structure_distance'] = np.zeros((32, 32))
    example['structure_valid'] = np.zeros((32, 32))
    assert policy.local_dino_summary(example, [.125, .25]) == result


def test_joint_pipeline_cannot_be_used_as_current_evidence():
    example = signal(.3)
    example['pipeline']['structure'] = 'aligned_local_standardized_gray_cosine_v1'
    example['pipeline_sha256'] = features.digest(example['pipeline'])
    with pytest.raises(ValueError, match='DINO-only'):
        policy.local_dino_summary(example, [.125])
