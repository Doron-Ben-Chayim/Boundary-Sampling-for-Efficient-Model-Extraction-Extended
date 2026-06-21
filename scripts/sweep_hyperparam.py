"""
Hyperparameter sweeps — Figures 3 (population size) and 4 (mutation scale).

Replaces:
  scripts/legacy/sweep_population_size_cifar10.py
  scripts/legacy/sweep_population_size_cifar100.py
  scripts/legacy/sweep_mutation_scale_cifar10.py
  scripts/legacy/sweep_mutation_scale_cifar100.py
  scripts/legacy/plot_sweeps.py

Usage::

    # Population size sweep on CIFAR-10 (Figure 3)
    python scripts/sweep_hyperparam.py --dataset cifar10 --sweep population --values 2000 5000 10000 15000 20000

    # Mutation scale sweep on CIFAR-100 (Figure 4)
    python scripts/sweep_hyperparam.py --dataset cifar100 --sweep mutation_scale --values 3 5 10 15 20 30
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config as repo_paths
from bam.attack import BAM
from bam.datasets import get_dataset
from models.registry import build_victim


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    p.add_argument("--sweep", choices=["population", "mutation_scale"], required=True)
    p.add_argument("--values", nargs="+", type=float, required=True,
                   help="Values to sweep through.")
    p.add_argument("--victim_checkpoint", type=str, required=True)
    p.add_argument("--output_dir", type=Path, default=None)
    p.add_argument("--generations", type=int, default=None,
                   help="Fix the generations count when sweeping population_size.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_dataset(args.dataset)
    output_dir = args.output_dir or (
        repo_paths.RESULTS_ROOT / "hyperparam_sweep" / args.sweep / args.dataset
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== {args.sweep} sweep on {args.dataset} ===")
    print(f"  Values: {args.values}")
    print(f"  Output: {output_dir}")

    victim = build_victim(cfg.victim_arch, checkpoint_path=args.victim_checkpoint,
                          num_classes=cfg.num_classes)

    results = []
    for value in args.values:
        print(f"\n--- {args.sweep} = {value} ---")
        # Build BAM with the sweep variable overridden
        kwargs = {}
        if args.sweep == "population":
            kwargs["population_size"] = int(value)
            # k scales with population — paper uses k = 0.3 * N
            kwargs["k"] = int(0.3 * value)
        else:  # mutation_scale
            kwargs["search_spread"] = value
        if args.generations:
            kwargs["generations"] = args.generations

        bam = BAM(
            victim=victim, dataset=cfg,
            output_dir=output_dir / f"{args.sweep}_{value}",
            **kwargs,
        )
        res = bam.run(train_surrogate=True)
        results.append({
            "value": value,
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
