"""Two students may share teacher descriptors but must extract their own queries."""
import json
import sys
from types import SimpleNamespace

import torch
from PIL import Image

from reproduction import evaluate as evaluation
from reproduction import asym_model


def test_two_student_evaluations_share_gallery_without_query_collision(tmp_path, monkeypatch):
    class Encoder(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(float(value)))

        def forward(self, images):
            features = images.mean((2, 3))[:, :2].clone()
            features[:, 0] *= self.scale
            return torch.nn.functional.normalize(features, dim=1)

    images = []
    for i in range(12):
        path = tmp_path / f'{i}.png'
        Image.new('RGB', (8, 8), (30 + i * 10, 90, 160)).save(path)
        images.append(str(path))
    bench = SimpleNamespace(name='msls', references=images[:10], queries=images[10:],
        positives=[[0], [1]], protocol={}, describe=lambda: {})
    monkeypatch.setattr(evaluation, 'build_benchmark', lambda *a, **kw: bench)
    monkeypatch.setattr(evaluation, 'validate_inference_checkpoint', lambda *a: None)
    teacher = tmp_path / 'teacher.pt'
    teacher.write_bytes(b'fixed teacher')
    config = tmp_path / 'config.json'
    config.write_text(json.dumps(dict(teacher_weights=str(teacher), image_size=8, descriptor_dim=2)))
    gallery_calls = []
    def gallery(_config):
        gallery_calls.append(1)
        return Encoder(1)
    monkeypatch.setattr(asym_model, 'build_gallery', gallery)
    monkeypatch.setattr(asym_model, 'build_student', lambda *a, **kw: Encoder(1))
    shared = tmp_path / 'shared'
    for student, value in [('b2', 1), ('mobile', 2)]:
        checkpoint = tmp_path / f'{student}.pt'
        torch.save({'model': Encoder(value).state_dict()}, checkpoint)
        monkeypatch.setattr(sys, 'argv', ['evaluate', '--config', str(config),
            '--checkpoint', str(checkpoint), '--dataset', 'msls', '--cache-dir', str(shared),
            '--query-cache-dir', str(tmp_path / student / 'query'),
            '--output-dir', str(tmp_path / student / 'result'), '--device', 'cpu',
            '--workers', '0', '--cpu-threads', '2', '--reference-bank', 'off'])
        evaluation.main()
    rows = [json.loads((tmp_path / s / 'result/summary.json').read_text()) for s in ('b2', 'mobile')]
    results = [row['datasets']['msls'] for row in rows]
    assert len(gallery_calls) == 1
    assert results[0]['gallery_cache'] == results[1]['gallery_cache']
    assert results[0]['query_cache']['path'] != results[1]['query_cache']['path']
    for row, result in zip(rows, results):
        assert result['query_cache']['provenance']['model_sha256'] == row['checkpoint_sha256']
