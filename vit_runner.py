#!/usr/bin/env python3
"""GPU-required entrypoint for pure-ViT / ConvViT across four size budgets.

The main training/evaluation pipeline comes from the existing training_common.py
so CNN and ViT experiments use identical optimizer, scheduler, augmentation,
500 full epochs, checkpointing, class metrics and timing conventions.

This entrypoint intentionally FAILS if it cannot initialize CUDA, avoiding
silent CPU training and misleading GPU latency comparisons.
"""
from __future__ import annotations
import argparse
import os
import sys

import torch

import training_common as tc
from vit_models import BUDGETS, make_model, parameter_count


def require_gpu() -> None:
    """Check CUDA in the actual SLURM srun task, before loading large CSVs."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA is unavailable; refusing CPU fallback. Check SLURM GPU '
            'allocation, CUDA_VISIBLE_DEVICES, NVIDIA driver, and PyTorch CUDA build.'
        )
    try:
        with torch.cuda.device(0):
            a = torch.ones(2, 2, device='cuda:0')
            torch.mm(a, a)
            torch.cuda.synchronize()
    except Exception as exc:
        raise RuntimeError('GPU was visible but could not execute CUDA operations') from exc
    print(f'REQUIRE_CUDA=1 | GPU: {torch.cuda.get_device_name(0)} | '
          f'CUDA build: {torch.version.cuda} | visible GPUs: {torch.cuda.device_count()}',
          flush=True)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--family', choices=['purevit', 'convvit'], required=True)
    parser.add_argument('--size', choices=['10k', '100k', '1m', '10m'], required=True)
    args, remainder = parser.parse_known_args()

    # Only --family and --size are specific to this entrypoint. All other CLI
    # arguments are forwarded unmodified to the common CNN training pipeline.
    # Using a dedicated slug prevents accidental overwriting of CNN checkpoints.
    require_gpu()
    slug = f'{args.family}_{args.size}'
    label = f'{args.family.upper()} ({args.size} parameter tier)'

    def model_ctor(n_times: int):
        model = make_model(args.family, args.size, n_times)
        n = parameter_count(model)
        target = BUDGETS[args.size]
        print(f'{slug}: {n:,} params | target ~{target:,} '
              f'({100*n/target:.1f}% of target)', flush=True)
        if not (0.75 * target <= n <= 1.25 * target):
            raise RuntimeError(
                f'Unexpected {slug} parameter count {n:,}; expected within 25% '
                f'of {target:,}. Review vit_models.py.'
            )
        return model

    # THOP's operator hooks count Linear / Conv2d, but not the two matrix
    # multiplications inside scaled_dot_product_attention. Add their exact
    # theoretical MACs (QK^T, attention*V) so reported MACs are less biased.
    # Softmax, layer normalization, activations, and memory traffic excluded.
    old_counter = tc.count_macs

    def vit_count_macs(model, n_channels, n_times):
        base, estimator = old_counter(model, n_channels, n_times)
        extra = model.attention_macs()
        return int(base + extra), f'{estimator} + 2*N^2*D per attention layer'

    tc.count_macs = vit_count_macs
    # Existing common trainer parses remaining flags (e.g., --epochs=500).
    sys.argv = [sys.argv[0], *remainder]
    tc.main(
        model_ctor, slug, label,
        f'Raw EEG 22xT; {args.family} tokenization; attention+MLP ViT encoder; '
        f'~{args.size} parameter budget; CUDA required; same CNN training protocol.'
    )


if __name__ == '__main__':
    main()
