"""
Tier 1: every module in the unified library imports cleanly.

Fast (~1 second). No GPU, no data. If this fails, the repo is broken at
the import-graph level — fix before trying anything else.
"""
import importlib
import sys
import traceback
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


# All public modules in the unified library. If any of these can't be
# imported, the repo isn't usable.
MODULES = [
    # Top-level config
    "config",
    # Core library
    "bam.algorithm",
    "bam.algorithm_tabular",
    "bam.attack",
    "bam.config",
    "bam.datasets",
    "bam.dataset_loader",
    "bam.defenses",
    "bam.loaders",
    "bam.small_datasets_loader",
    "bam.storage",
    "bam.utility",
    "bam.utility_noise",
    # Enhancements
    "bam.enhancements",
    "bam.enhancements.class_balance",
    "bam.enhancements.psychedelic",
    "bam.enhancements.seeding",
    "bam.enhancements._image_ops",
    # Model registry
    "models.registry",
    "models.alexnet",
    "models.alexnet_surrogate",
    "models.alexnet_surrogate_scalable",
    "models.alexnet_surrogate_food101",
    "models.mnist_classifier",
    "models.resnet_cifar",
    "models.tabular_models",
]


def main() -> int:
    failures = 0
    for name in MODULES:
        try:
            importlib.import_module(name)
            print(f"  OK   {name}")
        except Exception as e:
            failures += 1
            print(f"  FAIL {name}: {type(e).__name__}: {e}")
    print()
    if failures:
        print(f"FAIL: {failures}/{len(MODULES)} modules failed to import")
        return 1
    print(f"PASS: all {len(MODULES)} modules import cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
