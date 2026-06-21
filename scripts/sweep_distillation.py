"""
Defensive distillation sweep — Table 12 of the journal paper.

Replaces the per-dataset variants:
  scripts/legacy/sweep_distillation_cifar10.py
  scripts/legacy/sweep_distillation_cifar100.py
  scripts/legacy/sweep_distillation_food101.py

Usage::

    # CIFAR-10 sweep (paper default temperature range)
    python scripts/sweep_distillation.py --dataset cifar10

    # CIFAR-100 sweep with custom temperatures
    python scripts/sweep_distillation.py --dataset cifar100 --temperatures 1 10 100 10000

For each temperature T:
  1. Train a distilled victim at temperature T (teacher trained once, reused)
  2. Run BAM extraction against the distilled victim
  3. Record (T, victim_acc, surrogate_acc, asr)
"""
import argparse
import json
import sys
from pathlib import Path

# Make repo root importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch import nn

import config as repo_paths
from bam.attack import BAM
from bam.datasets import get_dataset
from bam.defenses import train_defensive_distillation
from models.registry import build_victim


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "food101"], required=True)
    p.add_argument("--temperatures", nargs="+", type=float, default=None,
                   help="Distillation temperatures to sweep. Defaults per dataset:"
                        " cifar10=[1,2,5,10,15,20,25,30,40,50,75,100],"
                        " cifar100=[1,2,5,10,20,50,100,200,500,1000,2000,5000,10000],"
                        " food101=[1,2,5,10,100,1000].")
    p.add_argument("--epochs", type=int, default=50,
                   help="Distillation training epochs per temperature.")
    p.add_argument("--output_dir", type=Path, default=None)
    # BAM hyperparameters can also be overridden:
    p.add_argument("--population_size", type=int, default=None)
    p.add_argument("--generations", type=int, default=None)
    return p.parse_args()


DEFAULT_TEMPERATURES = {
    "cifar10":  [1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100],
    "cifar100": [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000],
    "food101":  [1, 2, 5, 10, 100, 1000],
}


def main():
    args = parse_args()
    cfg = get_dataset(args.dataset)
    temperatures = args.temperatures or DEFAULT_TEMPERATURES[args.dataset]
    output_dir = args.output_dir or (repo_paths.RESULTS_ROOT / "distillation_sweep" / args.dataset)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Distillation sweep on {args.dataset} ===")
    print(f"  Temperatures: {temperatures}")
    print(f"  Output: {output_dir}")

    # === Train teacher once (used as input to distillation training for each T) ===
    # Note: this script assumes a trained teacher already exists or will be
    # built from scratch. The detailed teacher training pipeline (which is
    # dataset-specific — data loading, augmentation, optimizer schedules) is
    # NOT migrated here; supply your own trainloader / pretrained teacher.
    print(f"  TODO: connect your trainloader here. Skipping actual distillation.")
    # teacher = build_victim(cfg.victim_arch, num_classes=cfg.num_classes)
    # train_teacher(teacher, trainloader, epochs=args.epochs)

    results = []
    for T in temperatures:
        print(f"\n--- T = {T} ---")
        # student = build_victim(cfg.victim_arch, num_classes=cfg.num_classes)
        # student = train_defensive_distillation(student, teacher, trainloader, temperature=T, epochs=args.epochs)
        # bam = BAM(victim=student, dataset=cfg,
        #           population_size=args.population_size,
        #           generations=args.generations)
        # res = bam.run()
        # results.append({"T": T, "surrogate_acc": res.surrogate_accuracy, ...})
        results.append({"T": T, "status": "skipped (no trainloader supplied)"})

    out_file = output_dir / "results.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_file}")


if __name__ == "__main__":
    main()
