"""
BAM query generation — replaces the 5 per-dataset generate_*.py scripts.

This is the canonical way to produce BAM query data for the scalability
experiments (Table 9 rows).

Replaces:
  scripts/legacy/generate_cifar10.py
  scripts/legacy/generate_cifar100.py
  scripts/legacy/generate_food101.py
  scripts/legacy/generate_oxford_pets.py
  scripts/legacy/generate_pathmnist.py

Each of those legacy scripts is ~3000 lines because they include the
victim arch, dataset loading, BAM, and S/C/T inline. With the unified BAM
library, the same task is `bam_run.py --dataset X` — see bam_run.py.

This script exists for backward compatibility (e.g. notebooks expecting
a `bam_generate.py` entry point) and adds nothing beyond what bam_run.py
already does.

Usage::

    # Generate queries for each Table 9 row (with paper-recommended hyperparams):
    python scripts/bam_generate.py --dataset cifar10  --victim_checkpoint /path/to/cifar10_alexnet.pth
    python scripts/bam_generate.py --dataset cifar100 --victim_checkpoint /path/to/cifar100_wideresnet.pth --seed_dir /path/to/imagenet
    python scripts/bam_generate.py --dataset food101  --victim_checkpoint /path/to/food101_convnext.pth   --seed_dir /path/to/food_101_10
    python scripts/bam_generate.py --dataset oxford_pets --victim_checkpoint ... --seed_dir ...
    python scripts/bam_generate.py --dataset pathmnist   --victim_checkpoint ... --seed_dir ...
"""
import sys
from pathlib import Path

# Just defer to bam_run.py — same code path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if __name__ == "__main__":
    from bam_run import main
    main()
