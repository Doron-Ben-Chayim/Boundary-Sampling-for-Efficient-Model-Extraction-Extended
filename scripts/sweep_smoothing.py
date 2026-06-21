"""
Confidence-masking (post-hoc smoothing) sweep — Table 13 of the journal paper.

Replaces scripts/legacy/sweep_smoothing_posthoc.py.

This defense is cheap to run: it doesn't re-train the victim, just wraps it
with `ConfidenceMaskedVictim(victim, alpha)` so the API returns smoothed
softmax. For each alpha, runs BAM extraction and records the result.

Usage::

    python scripts/sweep_smoothing.py --dataset cifar10
    python scripts/sweep_smoothing.py --dataset cifar100 --alphas 0 0.5 0.9 0.99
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
from bam.defenses import ConfidenceMaskedVictim
from models.registry import build_victim


DEFAULT_ALPHAS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    p.add_argument("--alphas", nargs="+", type=float, default=None,
                   help="Smoothing alphas to sweep (0 = no smoothing, 1 = uniform).")
    p.add_argument("--victim_checkpoint", type=str, required=True,
                   help="Path to pretrained victim weights.")
    p.add_argument("--output_dir", type=Path, default=None)
    p.add_argument("--population_size", type=int, default=None)
    p.add_argument("--generations", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_dataset(args.dataset)
    alphas = args.alphas or DEFAULT_ALPHAS
    output_dir = args.output_dir or (repo_paths.RESULTS_ROOT / "smoothing_sweep" / args.dataset)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Smoothing sweep on {args.dataset} ===")
    print(f"  Alphas: {alphas}")
    print(f"  Victim: {args.victim_checkpoint}")
    print(f"  Output: {output_dir}")

    # Build the victim ONCE — confidence masking is a wrapper, not re-training.
    base_victim = build_victim(cfg.victim_arch, checkpoint_path=args.victim_checkpoint,
                                num_classes=cfg.num_classes)

    results = []
    for alpha in alphas:
        print(f"\n--- alpha = {alpha} ---")
        wrapped = ConfidenceMaskedVictim(base_victim, alpha=alpha, num_classes=cfg.num_classes)
        bam = BAM(
            victim=wrapped, dataset=cfg,
            population_size=args.population_size,
            generations=args.generations,
            output_dir=output_dir / f"alpha_{alpha}",
        )
        res = bam.run(train_surrogate=True)
        results.append({
            "alpha": alpha,
            "surrogate_acc": res.surrogate_accuracy,
            "total_queries": res.total_queries,
            "output": str(res.output_dir),
        })
        print(f"  Surrogate accuracy: {res.surrogate_accuracy}")

    out_file = output_dir / "results.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_file}")


if __name__ == "__main__":
    main()
