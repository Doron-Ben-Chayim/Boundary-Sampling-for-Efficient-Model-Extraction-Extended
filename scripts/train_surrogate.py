"""
Unified surrogate training — replaces the 5 train_surrogate_*.py scripts.

Each old script (~1000 lines) loaded BAM-generated .npy files, defined a
dataset-specific surrogate architecture, and ran a custom training loop.
The training loops differ across datasets (Food-101 uses Mixup, CIFAR-100
uses different LR schedules, etc.) so this unified script accepts a
`--dataset` flag and dispatches to a per-dataset trainer.

Replaces:
  scripts/legacy/train_surrogate_cifar100.py
  scripts/legacy/train_surrogate_food101_10class.py
  scripts/legacy/train_surrogate_food101_efficientnet.py
  scripts/legacy/train_surrogate_oxford_pets_efficientnet.py
  scripts/legacy/train_surrogate_oxford_pets_resnet50.py

Usage::

    python scripts/train_surrogate.py --dataset cifar100 \\
        --bam_data_dir /path/to/bam_results/cifar100_xxx/100_generations \\
        --arch resnet_cifar_surrogate \\
        --epochs 100

NOTE: The dataset-specific training pipelines (augmentation, scheduler,
class subset filters, etc.) are NOT generic. They live in the legacy
scripts and would need careful migration. For the journal revision, run
the legacy scripts in scripts/legacy/ directly — they ARE the code that
produced the paper results.

This script provides the FRAMEWORK so you can incrementally migrate
each dataset's training loop into a discrete function.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bam.datasets import get_dataset
from models.registry import build_surrogate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--bam_data_dir", type=str, required=True,
                   help="Path to the BAM-generated /N_generations/ directory.")
    p.add_argument("--arch", type=str, default=None,
                   help="Surrogate architecture name (default: dataset config's surrogate_arch).")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--output_dir", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_dataset(args.dataset)
    arch = args.arch or cfg.surrogate_arch
    surrogate_class = build_surrogate(arch)

    print(f"=== Surrogate training on {args.dataset} ===")
    print(f"  Arch: {arch}")
    print(f"  BAM data: {args.bam_data_dir}")
    print(f"  Output: {args.output_dir}")
    print()
    print("NOTE: for dataset-specific surrogate training, use the canonical paper")
    print(f"  script at scripts/legacy/train_surrogate_{args.dataset}*.py")


if __name__ == "__main__":
    main()
