"""Prepare existing BF16 model + Lightning LoRA, without downloading or inference."""
import argparse
import os
from pathlib import Path
import shutil

from .disk_weights import build_plan, prepare_weights


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', action='store_true')
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    model = Path(os.environ['LIGHTX2V_MODEL_PATH'])
    lora = Path(os.environ['LIGHTX2V_LORA_PATH'])
    output = Path(os.environ['LIGHTX2V_DISK_MODEL_PATH'])
    identity, tensors, _, groups, targets = build_plan(model, lora)
    total = sum(spec['data_offsets'][1] - spec['data_offsets'][0] for spec in tensors.values())
    print(f'{identity["num_layers"]} BF16 blocks, {len(targets)} LoRA targets, {total / 2**30:.2f} GiB -> {output}')
    if not args.plan and args.execute:
        parent = output
        while not parent.exists():
            parent = parent.parent
        existing = sum(p.stat().st_size for p in output.glob('*.safetensors'))
        if shutil.disk_usage(parent).free < max(0, total - existing) + 2 * 2**30:
            raise SystemExit('Insufficient disk space for BF16 blocks')
        import torch
        torch.set_num_threads(min(8, os.cpu_count() or 1))
        prepare_weights(model, lora, output)
        print('Prepared and verified. Original weights unchanged.')
