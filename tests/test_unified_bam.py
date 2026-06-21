"""
Tier 2: every BAM enhancement combination actually runs.

Needs PyTorch + ability to construct a random-weight CIFAR-10 victim.
Will trigger a CIFAR-10 download to ./data/ (~170 MB, one-time).
Each combo runs 1 generation with population_size=20 — total ~30 seconds.

Combos tested:
  workshop (S=F C=F T=F)
  C only
  T only
  C + T

S (seeding) is not tested here because it requires a real-image directory.
That test would need a tiny pre-staged image folder, which we set up
separately in test_seeding.py.
"""
import shutil
import sys
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    import torch
    from bam.attack import BAM
    from bam.datasets import get_dataset
    from models.alexnet import Alexnet

    cfg = get_dataset("cifar10")
    print(f"  Using dataset config: {cfg.name} ({cfg.num_classes} classes, {cfg.image_size}x{cfg.image_size})")

    # Build a deterministic victim
    torch.manual_seed(42)
    victim = Alexnet("test_victim", cfg.num_classes)

    failures = []
    for label, kwargs in [
        ("workshop (no enhancements)", {}),
        ("class_balance (C)",          {"use_class_balance": True}),
        ("psychedelic (T)",            {"use_psychedelic": True}),
        ("both C+T",                   {"use_class_balance": True, "use_psychedelic": True}),
    ]:
        try:
            torch.manual_seed(42)
            bam = BAM(
                victim=victim, dataset=cfg,
                population_size=20, generations=1, k=5,
                output_dir=Path("./tests_tmp_output") / label.split()[0],
                **kwargs,
            )
            result = bam.run(train_surrogate=False)
            if result.total_queries < 1:
                failures.append(f"{label}: 0 queries")
                continue
            print(f"  OK   {label}: {result.total_queries} queries, output {result.output_dir}")
        except Exception as e:
            failures.append(f"{label}: {type(e).__name__}: {e}")
            traceback.print_exc()

    # Cleanup
    shutil.rmtree("./tests_tmp_output", ignore_errors=True)
    shutil.rmtree("./data", ignore_errors=True)
    shutil.rmtree("./bam_results", ignore_errors=True)

    print()
    if failures:
        for f in failures:
            print(f"  FAIL: {f}")
        print(f"\nFAIL: {len(failures)}/4 enhancement combos failed")
        return 1
    print(f"PASS: all 4 enhancement combos run end-to-end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
