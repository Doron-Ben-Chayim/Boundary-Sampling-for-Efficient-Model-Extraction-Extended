"""
BAM — unified command-line entry point.

Replaces all the per-dataset `generate_*.py` and `sweep_*_DATASET.py` scripts.
The same dataset / hyperparameter / defense knobs that USED to require
separate scripts are now flags on this one script.

Examples
--------

# Workshop baseline (CIFAR-10, no enhancements):
    python bam_run.py --dataset cifar10

# Scalability run (CIFAR-100, paper-recommended S+C+T enhancements on by default):
    python bam_run.py --dataset cifar100

# Override hyperparameters:
    python bam_run.py --dataset cifar100 --generations 50 --population_size 20000

# Toggle individual enhancements (S/C/T ablation, Table 11):
    python bam_run.py --dataset food101 --no-class-balance --no-psychedelic

# Defense sweeps (Tables 12, 13, Fig 9):
    python bam_run.py --dataset cifar10 --defense distillation --defense-param 100
    python bam_run.py --dataset cifar10 --defense gradient_reg --defense-param 1.0
    python bam_run.py --dataset cifar10 --defense smoothing --defense-param 0.5
    python bam_run.py --dataset cifar10 --defense noise --defense-param 10
"""
import argparse
import sys
from pathlib import Path

import torch

import config as repo_paths  # noqa: E402  — must come before bam imports

from bam.attack import BAM  # noqa: E402
from bam.datasets import get_dataset, list_datasets  # noqa: E402
from bam.defenses import (  # noqa: E402
    ConfidenceMaskedVictim,
    NoisyVictimWrapper,
)
from models.registry import build_victim  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(
        description="BAM unified runner — see README for paper-to-flag mapping.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- Dataset selection ---
    p.add_argument("--dataset", required=True,
                   choices=[name for name, _ in list_datasets()],
                   help="Which dataset config to use (picks recommended hyperparameters + S/C/T defaults).")

    # --- Hyperparameter overrides (default: from dataset config) ---
    p.add_argument("--population_size", type=int, default=None,
                   help="Population size N (paper default per dataset).")
    p.add_argument("--generations", type=int, default=None,
                   help="Number of evolutionary generations.")
    p.add_argument("--k", type=int, default=None,
                   help="Top-k selection size per generation.")
    p.add_argument("--epsilon", type=float, default=None)
    p.add_argument("--search_spread", type=float, default=None,
                   help="Mutation scale (gamma in the paper).")

    # --- Enhancement flags (default: per-dataset recommendation) ---
    # Each enhancement gets both --enable-X and --no-X flags so the user can
    # override the dataset default in either direction.
    for flag, dest in [("seeding", "use_seeding"),
                       ("class-balance", "use_class_balance"),
                       ("psychedelic", "use_psychedelic")]:
        g = p.add_mutually_exclusive_group()
        g.add_argument(f"--enable-{flag}", dest=dest, action="store_true", default=None)
        g.add_argument(f"--no-{flag}", dest=dest, action="store_false", default=None)

    p.add_argument("--class_balance_weight", type=float, default=None,
                   help="Class-balance penalty weight (paper default 15.0 except PathMNIST=5.0).")
    p.add_argument("--bandit_strategy", choices=["ucb", "thompson", "epsilon_greedy"],
                   default="ucb",
                   help="Mutation-strategy bandit algorithm (only used with --enable-psychedelic).")
    p.add_argument("--seed_dir", type=str, default=None,
                   help="Directory of seed images (required with --enable-seeding).")

    # --- Defense (optional) ---
    p.add_argument("--defense", choices=["none", "distillation", "gradient_reg",
                                          "smoothing", "noise"],
                   default="none",
                   help="Apply a defense to the victim before BAM extraction.")
    p.add_argument("--defense-param", dest="defense_param", type=float, default=None,
                   help="The defense's single tunable parameter: T (distillation), "
                        "lambda (gradient_reg), alpha (smoothing), sigma (noise).")

    # --- I/O ---
    p.add_argument("--output_dir", type=Path, default=None,
                   help=f"Where to save generated queries + surrogate. "
                        f"Default: config.RESULTS_ROOT = {repo_paths.RESULTS_ROOT}")
    p.add_argument("--victim_checkpoint", type=str, default=None,
                   help="Path to a pretrained victim. If None, the victim is "
                        "constructed with random weights (DOESN'T produce paper results).")
    p.add_argument("--no_train_surrogate", action="store_true",
                   help="Only generate queries; skip surrogate training.")
    p.add_argument("--device", choices=["cuda", "cpu"], default=None)

    return p.parse_args()


def apply_defense(victim, defense_name, param, num_classes):
    """Wrap or fine-tune the victim with a defense. Returns the new victim."""
    if defense_name == "none" or defense_name is None:
        return victim
    if defense_name == "smoothing":
        alpha = param if param is not None else 0.5
        print(f"Applying CONFIDENCE-MASKING defense with alpha={alpha}")
        return ConfidenceMaskedVictim(victim, alpha=alpha, num_classes=num_classes)
    if defense_name == "noise":
        sigma = param if param is not None else 5.0
        print(f"Applying NOISE-INJECTION defense with sigma={sigma}")
        return NoisyVictimWrapper(victim, noise_std=sigma, apply_to_logits=True)
    if defense_name == "distillation":
        raise NotImplementedError(
            "Distillation defense requires re-training the victim with a teacher. "
            "For the paper's distillation sweep (Table 12), use scripts/sweep_distillation.py."
        )
    if defense_name == "gradient_reg":
        raise NotImplementedError(
            "Gradient regularization requires re-training the victim. "
            "For the paper's gradient-reg sweep (Table 12), use scripts/sweep_gradient_reg.py."
        )
    raise ValueError(f"Unknown defense: {defense_name!r}")


def main():
    args = parse_args()
    cfg = get_dataset(args.dataset)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    print(f"=== BAM unified runner ===")
    print(f"  Dataset: {cfg.name}  ({cfg.num_classes} classes, {cfg.image_size}x{cfg.image_size})")
    print(f"  Victim arch: {cfg.victim_arch}")
    print(f"  Surrogate arch: {cfg.surrogate_arch}")
    print(f"  Defaults: S={cfg.use_seeding} C={cfg.use_class_balance} T={cfg.use_psychedelic_mutation}")

    # --- Build victim ---
    print(f"\n[1/3] Building victim...")
    # If the user didn't pass --victim_checkpoint, fall back to the victim bundled
    # with the repo for this dataset (CIFAR-10 / CIFAR-100 ship in assets/).
    victim_checkpoint = args.victim_checkpoint
    if victim_checkpoint is None:
        bundled = repo_paths.default_victim_checkpoint(args.dataset)
        if bundled is not None:
            victim_checkpoint = str(bundled)
            print(f"  Using bundled victim: {bundled.relative_to(repo_paths.REPO_ROOT)}")
    victim = build_victim(
        cfg.victim_arch,
        checkpoint_path=victim_checkpoint,
        num_classes=cfg.num_classes,
        device=device,
    )
    if victim_checkpoint is None:
        print(f"  WARNING: no victim checkpoint for '{args.dataset}'; victim has RANDOM "
              f"weights (won't reproduce paper results). Provide --victim_checkpoint, or "
              f"fetch it via scripts/download_artifacts.py (see ARTIFACTS.md).")

    # --- Apply defense (if any) ---
    if args.defense != "none":
        victim = apply_defense(victim, args.defense, args.defense_param, cfg.num_classes)

    # --- Construct unified BAM ---
    print(f"\n[2/3] Constructing BAM...")
    bam = BAM(
        victim=victim,
        dataset=cfg,
        population_size=args.population_size,
        generations=args.generations,
        k=args.k,
        epsilon=args.epsilon,
        search_spread=args.search_spread,
        use_seeding=args.use_seeding,
        use_class_balance=args.use_class_balance,
        use_psychedelic=args.use_psychedelic,
        class_balance_weight=args.class_balance_weight,
        bandit_strategy=args.bandit_strategy,
        seed_dir=args.seed_dir,
        output_dir=args.output_dir,
        device=str(device),
    )
    print(f"  Final flags: S={bam.use_seeding} C={bam.use_class_balance} T={bam.use_psychedelic}")
    print(f"  Hyperparameters: pop={bam.population_size}, gens={bam.generations}, "
          f"k={bam.k}, search_spread={bam.search_spread}")

    # --- Run ---
    print(f"\n[3/3] Running BAM attack...")
    result = bam.run(train_surrogate=not args.no_train_surrogate)
    print(f"\n=== Done ===")
    print(f"  Total queries: {result.total_queries}")
    print(f"  Output: {result.output_dir}")
    if result.surrogate_accuracy is not None:
        print(f"  Surrogate accuracy: {result.surrogate_accuracy:.4f}")
        if cfg.paper_surrogate_acc:
            print(f"  Paper reports: {cfg.paper_surrogate_acc:.4f}")


if __name__ == "__main__":
    main()
