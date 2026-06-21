"""
Dataset registry — single source of truth for per-dataset BAM configuration.

For each dataset the paper attacks, this captures:
  - Image properties (resolution, num_classes, normalization)
  - Victim and surrogate architecture names
  - Recommended BAM hyperparameters (population_size, generations, k, search_spread)
  - Recommended S/C/T flag defaults

The CLI defaults come from here. Pass --dataset NAME on the command line to
pick a config; per-flag overrides take precedence.

Hyperparameter values are exactly those reported in the paper:
  Table 3: cifar10 (workshop baseline)
  Table 9: cifar100, food101, oxford_pets, pathmnist  (scalability w/ S+C+T)
  Table 5: tabular_adult / rt_iot / cov_type / nsl_kdd (tabular)
"""
from dataclasses import dataclass, field
from typing import Optional, Tuple


# ImageNet normalization (used by most TIMM models)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# CIFAR-10 normalization
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

# CIFAR-100 normalization
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


@dataclass(frozen=True)
class DatasetConfig:
    # === identity ===
    name: str
    num_classes: int
    modality: str  # "image" or "tabular"

    # === image-modality fields (ignored for tabular) ===
    image_size: int = 0
    num_channels: int = 3
    normalize_mean: Tuple[float, ...] = IMAGENET_MEAN
    normalize_std: Tuple[float, ...] = IMAGENET_STD

    # === architectures (names; resolved by models/__init__.py registry) ===
    victim_arch: str = ""
    surrogate_arch: str = ""

    # === seeding source ===
    seed_dataset: str = "noise"  # "noise" | "imagenet" | "food101_10" | "pcam" | ...

    # === BAM core hyperparameters (paper-reported values) ===
    population_size: int = 20_000
    generations: int = 40
    k: int = 6_000
    epsilon: float = 0.0005
    search_spread: float = 10.0
    epochs: int = 100
    optimizer_name: str = "AdamW"

    # === S/C/T flag defaults ===
    use_seeding: bool = False
    use_class_balance: bool = False
    use_psychedelic_mutation: bool = False

    # === C parameters (only used if use_class_balance) ===
    class_balance_weight: float = 15.0
    diversity_weight: float = 0.5
    novelty_weight: float = 0.5

    # === paper-result reference (for sanity-check output) ===
    paper_victim_acc: float = 0.0
    paper_surrogate_acc: float = 0.0


DATASETS = {
    # =========================================================================
    # Image — workshop paper (Table 3)
    # =========================================================================
    "cifar10": DatasetConfig(
        name="cifar10",
        num_classes=10,
        modality="image",
        image_size=32,
        normalize_mean=CIFAR10_MEAN,
        normalize_std=CIFAR10_STD,
        victim_arch="alexnet",
        surrogate_arch="alexnet_surrogate",
        seed_dataset="noise",
        population_size=20_000,
        generations=40,
        k=6_000,
        epsilon=0.0005,
        search_spread=10.0,
        # workshop baseline = no enhancements
        use_seeding=False,
        use_class_balance=False,
        use_psychedelic_mutation=False,
        paper_victim_acc=0.825,
        paper_surrogate_acc=0.7464,
    ),

    # =========================================================================
    # Image — journal scalability (Table 9)
    # =========================================================================
    "cifar100": DatasetConfig(
        name="cifar100",
        num_classes=100,
        modality="image",
        image_size=32,
        normalize_mean=CIFAR100_MEAN,
        normalize_std=CIFAR100_STD,
        victim_arch="wideresnet_cifar100",
        surrogate_arch="resnet_cifar_surrogate",
        seed_dataset="imagenet",
        population_size=40_000,
        generations=100,
        k=10_000,
        epsilon=0.0005,
        search_spread=20.0,
        use_seeding=True,
        use_class_balance=True,
        use_psychedelic_mutation=True,
        class_balance_weight=15.0,
        paper_victim_acc=0.7582,
        paper_surrogate_acc=0.7050,
    ),
    "food101": DatasetConfig(
        name="food101",
        num_classes=10,  # 10-class subset used in journal paper
        modality="image",
        image_size=512,
        normalize_mean=IMAGENET_MEAN,
        normalize_std=IMAGENET_STD,
        victim_arch="convnext_base_food101",
        surrogate_arch="resnet50_surrogate",
        seed_dataset="food101_10",
        population_size=20_000,
        generations=100,
        k=8_000,
        epsilon=0.0005,
        search_spread=20.0,
        use_seeding=True,
        use_class_balance=True,
        use_psychedelic_mutation=True,
        class_balance_weight=15.0,
        paper_victim_acc=0.9592,
        paper_surrogate_acc=0.8700,
    ),
    "oxford_pets": DatasetConfig(
        name="oxford_pets",
        num_classes=37,
        modality="image",
        image_size=224,
        normalize_mean=IMAGENET_MEAN,
        normalize_std=IMAGENET_STD,
        victim_arch="resnet50_oxford_pets",
        surrogate_arch="resnet50_surrogate",
        seed_dataset="imagenet",
        population_size=40_000,
        generations=100,
        k=6_000,
        epsilon=0.0005,
        search_spread=20.0,
        use_seeding=True,
        use_class_balance=True,
        use_psychedelic_mutation=True,
        class_balance_weight=15.0,
        paper_victim_acc=0.9022,
        paper_surrogate_acc=0.8846,
    ),
    "pathmnist": DatasetConfig(
        name="pathmnist",
        num_classes=9,
        modality="image",
        image_size=128,
        normalize_mean=IMAGENET_MEAN,
        normalize_std=IMAGENET_STD,
        victim_arch="resnet18_pathmnist",
        surrogate_arch="resnet18_surrogate",
        seed_dataset="pcam",
        population_size=40_000,
        generations=40,  # paper says 40 for PathMNIST (other datasets use 100)
        k=10_000,
        epsilon=0.0005,
        search_spread=10.0,
        use_seeding=True,
        use_class_balance=True,
        use_psychedelic_mutation=True,
        class_balance_weight=5.0,  # paper uses bal5.0 here, not 15
        paper_victim_acc=0.9833,
        paper_surrogate_acc=0.8764,
    ),

    # =========================================================================
    # Tabular — workshop paper extended (Table 5)
    # =========================================================================
    "tabular_adult": DatasetConfig(
        name="tabular_adult",
        num_classes=2,
        modality="tabular",
        victim_arch="xgboost",
        surrogate_arch="xgboost_surrogate",
        seed_dataset="noise",
        population_size=11_000,
        generations=10,
        k=3_300,
        paper_victim_acc=0.873,
        paper_surrogate_acc=0.831,
    ),
    "tabular_rt_iot": DatasetConfig(
        name="tabular_rt_iot",
        num_classes=12,
        modality="tabular",
        victim_arch="xgboost",
        surrogate_arch="xgboost_surrogate",
        seed_dataset="noise",
        population_size=32_000,
        generations=10,
        k=10_000,
        paper_victim_acc=0.990,
        paper_surrogate_acc=0.910,
    ),
    "tabular_cov_type": DatasetConfig(
        name="tabular_cov_type",
        num_classes=7,
        modality="tabular",
        victim_arch="xgboost",
        surrogate_arch="xgboost_surrogate",
        seed_dataset="noise",
        population_size=62_000,
        generations=10,
        k=20_000,
        paper_victim_acc=0.904,
        paper_surrogate_acc=0.673,
    ),
    "tabular_nsl_kdd": DatasetConfig(
        name="tabular_nsl_kdd",
        num_classes=23,
        modality="tabular",
        victim_arch="xgboost",
        surrogate_arch="xgboost_surrogate",
        seed_dataset="noise",
        population_size=31_000,
        generations=10,
        k=10_000,
        paper_victim_acc=0.781,
        paper_surrogate_acc=0.614,
    ),
}


def get_dataset(name: str) -> DatasetConfig:
    """Lookup a dataset config by name, with a helpful error if unknown."""
    if name not in DATASETS:
        available = ", ".join(sorted(DATASETS.keys()))
        raise ValueError(f"Unknown dataset {name!r}. Available: {available}")
    return DATASETS[name]


def list_datasets():
    """Iterate over (name, config) pairs."""
    return DATASETS.items()
