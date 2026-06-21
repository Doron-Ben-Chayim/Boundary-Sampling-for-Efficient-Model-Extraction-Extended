"""
Output noise-injection sweep — Figure 9 of the journal paper.

Replaces scripts/legacy/run_noise_evaluation.py (+ noise_defense_integration.py).

The defense wraps a trained victim with `NoisyVictimWrapper(victim, sigma)`
so it injects Gaussian noise into logits before softmax. For each sigma,
runs BAM extraction and records the result.

Usage::

    python scripts/sweep_noise.py --dataset cifar10 --victim_checkpoint /path/to/victim.pth
    python scripts/sweep_noise.py --dataset cifar10 --sigmas 0 1 5 10 20 50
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
from bam.defenses import NoisyVictimWrapper
from models.registry import build_victim


DEFAULT_SIGMAS = [0, 1, 2, 5, 7, 10, 15, 20, 35, 50]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10")
    p.add_argument("--sigmas", nargs="+", type=float, default=None)
    p.add_argument("--victim_checkpoint", type=str, required=True)
    p.add_argument("--apply_to_logits", action="store_true", default=True,
                   help="Apply noise to logits (before softmax). Otherwise to probabilities.")
    p.add_argument("--output_dir", type=Path, default=None)
    p.add_argument("--population_size", type=int, default=None)
    p.add_argument("--generations", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_dataset(args.dataset)
    sigmas = args.sigmas or DEFAULT_SIGMAS
    output_dir = args.output_dir or (repo_paths.RESULTS_ROOT / "noise_sweep" / args.dataset)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Noise-injection sweep on {args.dataset} ===")
    print(f"  Sigmas: {sigmas}")
    print(f"  Victim: {args.victim_checkpoint}")
    print(f"  Apply to: {'logits' if args.apply_to_logits else 'probabilities'}")
    print(f"  Output: {output_dir}")

    base_victim = build_victim(cfg.victim_arch, checkpoint_path=args.victim_checkpoint,
                                num_classes=cfg.num_classes)

    # Build wrapper ONCE; just set_noise() per iteration.
    wrapped = NoisyVictimWrapper(base_victim, noise_std=0.0,
                                  apply_to_logits=args.apply_to_logits)

    results = []
    for sigma in sigmas:
        wrapped.set_noise(sigma)
        print(f"\n--- sigma = {sigma} ---")
        bam = BAM(
            victim=wrapped, dataset=cfg,
            population_size=args.population_size,
            generations=args.generations,
            output_dir=output_dir / f"sigma_{sigma}",
        )
        res = bam.run(train_surrogate=True)
        results.append({
            "sigma": sigma,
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
