"""
Configuration — edit DATA_ROOT to point at where your data lives.
Everything else is derived from it.

Layout assumption (relative to DATA_ROOT):
    DATA_ROOT/
    ├── cifar-10-batches-py/
    ├── cifar100/
    ├── food-101/                # standard Food-101
    ├── food_101_10/             # custom 10-class subset
    ├── oxford-iiit-pet/
    ├── PCam/                    # PathMNIST seed images
    ├── organ_data/              # OrganMNIST
    ├── imagenet_sampled/        # ImageNet seed pool
    ├── generations/             # where BAM saves generated query data
    └── checkpoints/             # trained surrogate / victim weights

If your layout is different, override any of the *_DIR variables individually.
"""
import os
from pathlib import Path

# === EDIT THIS (or set the BAM_DATA_ROOT environment variable) ===
# Where the public datasets live. A fresh clone has no data, so point this at
# wherever you downloaded them (see ARTIFACTS.md for the expected layout).
DATA_ROOT = Path(os.environ.get("BAM_DATA_ROOT", "/home/benchayi/shared_drive"))

# Public datasets
CIFAR10_DIR     = DATA_ROOT / "cifar-10-batches-py"
CIFAR100_DIR    = DATA_ROOT / "cifar100"
FOOD101_DIR     = DATA_ROOT / "food-101"
FOOD101_10_DIR  = DATA_ROOT / "food_101_10"
OXFORD_PETS_DIR = DATA_ROOT / "oxford-iiit-pet"
PCAM_DIR        = DATA_ROOT / "PCam"
ORGAN_DIR       = DATA_ROOT / "organ_data"
IMAGENET_DIR    = DATA_ROOT / "imagenet_sampled"

# Where BAM saves generated query data and trained model weights.
# These default to a sibling folder so the repo stays small.
RESULTS_ROOT     = Path(os.environ.get("BAM_RESULTS_ROOT", "/home/benchayi/bam_results"))
GENERATIONS_ROOT = RESULTS_ROOT / "generations"
CHECKPOINTS_ROOT = RESULTS_ROOT / "checkpoints"

for p in (GENERATIONS_ROOT, CHECKPOINTS_ROOT, RESULTS_ROOT):
    p.mkdir(parents=True, exist_ok=True)

# === Bundled victim checkpoints (shipped with the repo for plug-and-play) ===
# Small victims (<100 MB) live in the repo so a fresh clone can run an attack
# with no downloads. Larger victims (Food-101, Oxford Pets, PathMNIST) are too
# big for git — fetch them with scripts/download_artifacts.py (see ARTIFACTS.md).
REPO_ROOT = Path(__file__).resolve().parent
BUNDLED_VICTIMS = {
    "cifar10":  REPO_ROOT / "assets" / "checkpoints" / "cifar10" / "teacher_alexnet_for_cifar10_state_dict",
    "cifar100": REPO_ROOT / "assets" / "checkpoints" / "cifar100" / "wideresnet_cifar100.pth",
}
# Defended CIFAR-10 victims for the Table 12 defense reproduction.
BUNDLED_DEFENSE_VICTIMS = REPO_ROOT / "assets" / "checkpoints" / "cifar10_defenses"


def default_victim_checkpoint(dataset: str):
    """Return the bundled victim path for a dataset if one ships with the repo, else None."""
    p = BUNDLED_VICTIMS.get(dataset)
    return p if (p is not None and p.exists()) else None
