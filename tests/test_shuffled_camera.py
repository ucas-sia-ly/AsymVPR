from collections import Counter
import numpy as np
from PIL import Image
import torch

from reproduction.conditional_camera import ConditionalCamera, BRANCHES
from reproduction.shuffled_camera import ShuffledCamera, sample, rewire
from reproduction.data import transform


def test_equal_frequency_camera_round_trip(tmp_path):
    cfg = dict(seed=2026, camera_plan_dir=str(tmp_path), plan_workers=0)
    bright = tmp_path/'bright.png'
    dark = tmp_path/'dark.png'
    Image.fromarray(np.random.default_rng(15).integers(0, 255, (32, 37, 3), dtype=np.uint8)).save(bright)
    Image.new('RGB', (32, 37)).save(dark)
    records = [dict(night_sha256=str(i), source_index=i, night_path=bright if i%2 else dark)
               for i in range(256)]
    original = ConditionalCamera(cfg, 1, transform(32))
    shuffled = ShuffledCamera(cfg, 1, transform(32), records)
    assert shuffled.plan == ShuffledCamera(cfg, 1, transform(32), records).plan
    draws = [sample(original, r) for r in records]
    assert set(b for b,_ in draws) == set(BRANCHES)
    before = Counter()
    after = Counter()
    changed = 0
    for i, (row, (branch, ops)) in enumerate(zip(records, draws)):
        with Image.open(row['night_path']) as image:
            x, _ = original.apply(image, row)
            y, _ = shuffled.apply(image, row)
            assert torch.isfinite(y).all()
            moved = shuffled.plan[i][1]
            assert len(moved) == len(ops)
            before.update(ops.keys())
            after.update(moved.keys())
            changed += set(moved) != set(ops)
            if not ops:
                assert torch.equal(x,y)
            shuffled.plan[i] = (branch,ops)
            assert torch.equal(x,shuffled.apply(image,row)[0]), (i,branch,ops)
    assert before == after and changed > 50
    assert rewire(draws, 3) == rewire(draws, 3)
