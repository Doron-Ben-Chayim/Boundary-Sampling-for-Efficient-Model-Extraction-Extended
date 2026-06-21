"""
Tier 1: config + dataset-registry consistency.

Fast (~1 second). No GPU. Checks:
  - top-level config.py has all the variables the library expects
  - bam.datasets.DATASETS has every dataset the README claims
  - each DatasetConfig has sensible values
  - the registry's get_dataset()/list_datasets() helpers work
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    failures = []

    # === Top-level config.py ===
    import config

    expected_attrs = [
        "DATA_ROOT",
        "CIFAR10_DIR", "CIFAR100_DIR", "FOOD101_DIR", "FOOD101_10_DIR",
        "OXFORD_PETS_DIR", "PCAM_DIR", "ORGAN_DIR", "IMAGENET_DIR",
        "GENERATIONS_ROOT", "CHECKPOINTS_ROOT", "RESULTS_ROOT",
    ]
    for attr in expected_attrs:
        if not hasattr(config, attr):
            failures.append(f"config.{attr} is missing")
        else:
            print(f"  OK   config.{attr} = {getattr(config, attr)}")

    # === Dataset registry ===
    from bam.datasets import DATASETS, get_dataset, list_datasets

    expected_datasets = [
        "cifar10", "cifar100", "food101", "oxford_pets", "pathmnist",
        "tabular_adult", "tabular_rt_iot", "tabular_cov_type", "tabular_nsl_kdd",
    ]
    for name in expected_datasets:
        try:
            cfg = get_dataset(name)
            # Sanity checks on the config
            if cfg.num_classes < 2:
                failures.append(f"{name}: num_classes={cfg.num_classes} (too small)")
            if cfg.modality == "image":
                if cfg.image_size < 8:
                    failures.append(f"{name}: image_size={cfg.image_size} (too small)")
                if len(cfg.normalize_mean) != 3 or len(cfg.normalize_std) != 3:
                    failures.append(f"{name}: bad normalization shape")
            if cfg.population_size < 100:
                failures.append(f"{name}: population_size={cfg.population_size} (too small)")
            if cfg.generations < 1:
                failures.append(f"{name}: generations={cfg.generations}")
            if cfg.k > cfg.population_size:
                failures.append(f"{name}: k={cfg.k} > population_size={cfg.population_size}")
            print(f"  OK   dataset[{name}]: {cfg.num_classes} cls, modality={cfg.modality}, "
                  f"pop={cfg.population_size}, gens={cfg.generations}")
        except Exception as e:
            failures.append(f"get_dataset({name!r}) failed: {e}")

    # list_datasets()
    listed = dict(list_datasets())
    for name in expected_datasets:
        if name not in listed:
            failures.append(f"list_datasets() missing {name!r}")

    # get_dataset on unknown name should raise
    try:
        get_dataset("does_not_exist")
        failures.append("get_dataset('does_not_exist') should have raised ValueError")
    except ValueError:
        print(f"  OK   get_dataset() raises on unknown name")
    except Exception as e:
        failures.append(f"get_dataset() raised wrong exception type: {type(e).__name__}")

    print()
    if failures:
        for f in failures:
            print(f"  FAIL: {f}")
        print(f"\nFAIL: {len(failures)} config/registry issues")
        return 1
    print(f"PASS: config + dataset registry are consistent")
    return 0


if __name__ == "__main__":
    sys.exit(main())
