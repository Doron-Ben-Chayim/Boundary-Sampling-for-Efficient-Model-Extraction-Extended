"""
Gradient regularization sweep — Table 12 of the journal paper.

Replaces the per-dataset variants:
  scripts/legacy/sweep_gradient_reg_cifar10.py
  scripts/legacy/sweep_gradient_reg_cifar100.py
  scripts/legacy/sweep_gradient_reg_food101.py

Usage::

    python scripts/sweep_gradient_reg.py --dataset cifar10
    python scripts/sweep_gradient_reg.py --dataset cifar100 --lambdas 0 100 1000
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import config as repo_paths
from bam.attack import BAM
from bam.datasets import get_dataset
from bam.defenses import train_gradient_regularization
from models.registry import build_victim


DEFAULT_LAMBDAS = {
    "cifar10":  [0, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 5, 7.5, 10],
    "cifar100": [0, 0.1, 1, 10, 100, 1000],
    "food101":  [0, 0.1, 1, 10, 100, 1000],
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["cifar10", "cifar100", "food101"], required=True)
    p.add_argument("--lambdas", nargs="+", type=float, default=None,
                   help="Gradient-regularization lambdas to sweep.")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--output_dir", type=Path, default=None)
    p.add_argument("--population_size", type=int, default=None)
    p.add_argument("--generations", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_dataset(args.dataset)
    lambdas = args.lambdas or DEFAULT_LAMBDAS[args.dataset]
    output_dir = args.output_dir or (repo_paths.RESULTS_ROOT / "gradient_reg_sweep" / args.dataset)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Gradient-regularization sweep on {args.dataset} ===")
    print(f"  Lambdas: {lambdas}")
    print(f"  Output: {output_dir}")
    print(f"  TODO: connect your trainloader here. See scripts/legacy/sweep_gradient_reg_{args.dataset}.py for the dataset-specific training pipeline.")

    results = []
    for lam in lambdas:
        print(f"\n--- lambda = {lam} ---")
        # victim = build_victim(cfg.victim_arch, num_classes=cfg.num_classes)
        # victim = train_gradient_regularization(victim, trainloader, grad_lambda=lam, epochs=args.epochs)
        # bam = BAM(victim=victim, dataset=cfg,
        #           population_size=args.population_size,
        #           generations=args.generations)
        # res = bam.run()
        # results.append({"lambda": lam, "surrogate_acc": res.surrogate_accuracy, ...})
        results.append({"lambda": lam, "status": "skipped (no trainloader supplied)"})

    out_file = output_dir / "results.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_file}")


if __name__ == "__main__":
    main()
