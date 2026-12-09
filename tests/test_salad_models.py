from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from reproduction.asym_model import build_gallery, build_student, space_identity
from reproduction.salad_model import TeacherSALAD, salad_options
from reproduction.evaluate import TRANSFORM, validate_inference_checkpoint


SOURCE = Path(__file__).resolve().parents[1]/'third_party/comparison/SALAD'
pytestmark = pytest.mark.skipif(not (SOURCE/'models/aggregators/salad.py').is_file(),
                                reason='Official SALAD inference dependency not installed')


def config(tmp_path):
    return dict(aggregation='salad', salad_source=str(SOURCE),
        salad_num_clusters=2, salad_cluster_dim=3, salad_token_dim=4,
        descriptor_dim=10, dino_source='isolated-fixture', teacher_weights=str(tmp_path/'teacher.pt'),
        student_name='fixture_cnn', student_feature_index=0, image_size=4, precision='float32')


class TinyDino(nn.Module):
    embed_dim=3
    def __init__(self):
        super().__init__()
        self.blocks=nn.ModuleList([nn.Linear(3,3),nn.Linear(3,3)])
        self.norm=nn.LayerNorm(3)
        self.patch_embed=SimpleNamespace(patch_size=(1,1))

    def prepare_tokens_with_masks(self,x):
        x=x.flatten(2).transpose(1,2)
        return torch.cat((x.mean(1,keepdim=True),x),1)


def test_salad_teacher_strict_load_and_normalized_cls_patch_path(tmp_path,monkeypatch):
    c=config(tmp_path)
    monkeypatch.setattr(torch.hub,'load',lambda *a,**k:TinyDino())
    original=TeacherSALAD(c,unfreeze_n_blocks=1).eval()
    torch.save(original.state_dict(),c['teacher_weights'])
    gallery=build_gallery(c)
    image=torch.randn(2,3,4,4)
    with torch.inference_mode():
        expected=original(image);actual=gallery(image)
    torch.testing.assert_close(expected,actual,atol=0,rtol=0)
    torch.testing.assert_close(actual.norm(dim=1),torch.ones(2))
    assert not any(p.requires_grad for p in gallery.parameters())
    assert all(p.requires_grad for p in original.backbone.model.blocks[-1].parameters())
    assert not any(p.requires_grad for p in original.backbone.model.blocks[0].parameters())


def test_salad_cnn_uses_global_average_token_and_backpropagates(tmp_path,monkeypatch):
    import timm
    class CNN(nn.Module):
        def __init__(self):
            super().__init__();self.conv=nn.Conv2d(3,5,1)
            self.feature_info=SimpleNamespace(channels=lambda:[5])
        def forward(self,x):return [self.conv(x)]
    monkeypatch.setattr(timm,'create_model',lambda *a,**k:CNN())
    model=build_student(config(tmp_path),pretrained=False).eval()
    seen=[]
    model.aggregator.register_forward_pre_hook(lambda _m,args:seen.append(args[0]))
    result=model(torch.randn(2,3,4,4))
    local,token=seen[0]
    torch.testing.assert_close(token,local.mean((-2,-1)))
    result.square().mul(torch.arange(10)).sum().backward()
    assert model.backbone.conv.weight.grad is not None
    assert torch.isfinite(model.backbone.conv.weight.grad).all()


def test_salad_and_boq_spaces_and_head_shapes_cannot_be_mixed(tmp_path):
    c=config(tmp_path)
    provenance=dict(teacher_sha256='salad-day',image_size=4,descriptor_dim=10,
                    transform=TRANSFORM,precision='float32',**space_identity(c))
    state=dict(config=dict(c),model={},provenance=provenance)
    validate_inference_checkpoint(state,c,'salad-day')
    wrong=dict(c,aggregation='boq',proj_channels=5,num_queries=2,num_layers=1)
    with pytest.raises(ValueError,match='aggregation'):
        validate_inference_checkpoint(state,wrong,'salad-day')
    for key in ('salad_num_clusters','salad_cluster_dim','salad_token_dim'):
        changed=dict(c);changed[key]+=1
        with pytest.raises(ValueError,match=key):validate_inference_checkpoint(state,changed,'salad-day')
    with pytest.raises(ValueError,match='descriptor_dim'):
        salad_options(dict(c,descriptor_dim=12288),768)


def test_snapshot_can_reuse_membership_index_without_reusing_teacher_features(tmp_path):
    from test_night_data import fixture
    from reproduction.night_data import build_snapshot,load_records
    original,_,_=fixture(tmp_path)
    expected=build_snapshot(original)
    other=dict(original,base_cache=str(tmp_path/'unbuilt_salad_feature_bank'),
               snapshot_base_cache=original['base_cache'])
    assert build_snapshot(other)==expected
    assert load_records(other,'all')==load_records(original,'all')
