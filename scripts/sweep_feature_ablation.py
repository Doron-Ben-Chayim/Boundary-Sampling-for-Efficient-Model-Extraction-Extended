"""
Feature ablation (S x C x T factorial) — Table 11 of the journal paper.

Replaces scripts/legacy/feature_ablation_food101.py.

Runs all 8 combinations of the S/C/T enhancements on/off, measuring
surrogate accuracy for each. Shows that S (image seeding) is the dominant
contributor.

Usage::

    python scripts/sweep_feature_ablation.py --dataset food101 --victim_checkpoint /path/to/convnext.pth
"""
import argparse
import itertools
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
    p.add_argument("--dataset", default="food101")
    p.add_argument("--victim_checkpoint", type=str, required=True)
    p.add_argument("--seed_dir", type=str, default=None,
                   help="Required when S enhancement is on.")
    p.add_argument("--output_dir", type=Path, default=None)
    p.add_argument("--population_size", type=int, default=None)
    p.add_argument("--generations", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = get_dataset(args.dataset)
    output_dir = args.output_dir or (repo_paths.RESULTS_ROOT / "feature_ablation" / args.dataset)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Feature ablation (S x C x T factorial) on {args.dataset} ===")
    print(f"  Output: {output_dir}")

    victim = build_victim(cfg.victim_arch, checkpoint_path=args.victim_checkpoint,
                          num_classes=cfg.num_classes)

    # 8 combinations of (S, C, T)
    combos = list(itertools.product([False, True], repeat=3))

    results = []
    for s, c, t in combos:
        label = f"S={int(s)}_C={int(c)}_T={int(t)}"
        print(f"\n--- {label} ---")
        try:
            bam = BAM(
                victim=victim, dataset=cfg,
                use_seeding=s,
                use_class_balance=c,
                use_psychedelic=t,
                seed_dir=args.seed_dir if s else None,
                population_size=args.population_size,
                generations=args.generations,
                output_dir=output_dir / label,
            )
            res = bam.run(train_surrogate=True)
            results.append({
                "S": s, "C": c, "T": t,
                "surrogate_acc": res.surrogate_accuracy,
                "total_queries": res.total_queries,
            })
            print(f"  Surrogate accuracy: {res.surrogate_accuracy}")
        except Exception as e:
            print(f"  FAILED: {e}")
            results.append({
                "S": s, "C": c, "T": t,
                "error": str(e),
            })

    out_file = output_dir / "results.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out_file}")
    print("\nExpected from Table 11 (Food-101 10-class):")
    print("  S=0 C=0 T=0:  9.92% (baseline, fails)")
    print("  S=1 C=0 T=0: 59.96% (seeding alone — dominant factor)")
    print("  S=1 C=0 T=1: 67.21%")
    print("  S=1 C=1 T=1: 87.00% (full BAM++)")


if __name__ == "__main__":
    main()
