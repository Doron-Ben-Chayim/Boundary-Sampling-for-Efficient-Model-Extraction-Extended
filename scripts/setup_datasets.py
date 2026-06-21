"""
Auto-download the public datasets BAM uses, into the paths config.py
expects.

Some datasets (CIFAR-10, CIFAR-100, Fashion-MNIST, Oxford Pets) come from
torchvision and download automatically the first time a script needs them.
Others (Food-101, PathMNIST, PCam, Monkey species, ImageNet) need manual
intervention — this script prints the right instructions for each.

Usage::

    python scripts/setup_datasets.py --dataset cifar10   # auto-download
    python scripts/setup_datasets.py --dataset all       # print plan for everything
    python scripts/setup_datasets.py --check             # verify what's already present
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


# What we need + how to get it
DATASETS = {
    "cifar10": {
        "size_gb": 0.17,
        "path": config.CIFAR10_DIR,
        "auto": "torchvision",
        "instructions": "Auto-downloaded by torchvision.datasets.CIFAR10(download=True). "
                        "Or grab manually from https://www.cs.toronto.edu/~kriz/cifar.html",
    },
    "cifar100": {
        "size_gb": 0.17,
        "path": config.CIFAR100_DIR,
        "auto": "torchvision",
        "instructions": "Auto-downloaded by torchvision.datasets.CIFAR100(download=True). "
                        "Or grab manually from https://www.cs.toronto.edu/~kriz/cifar.html",
    },
    "fashion_mnist": {
        "size_gb": 0.03,
        "path": Path(str(config.DATA_ROOT)) / "FashionMNIST",
        "auto": "torchvision",
        "instructions": "Auto-downloaded by torchvision.datasets.FashionMNIST(download=True).",
    },
    "oxford_pets": {
        "size_gb": 0.8,
        "path": config.OXFORD_PETS_DIR,
        "auto": "torchvision",
        "instructions": "Auto-downloaded by torchvision.datasets.OxfordIIITPet(download=True). "
                        "Or grab manually from https://www.robots.ox.ac.uk/~vgg/data/pets/",
    },
    "food101": {
        "size_gb": 6.4,
        "path": config.FOOD101_DIR,
        "auto": None,
        "instructions": "Download from https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/\n"
                        "        Expected layout: <path>/images/<class>/<file>.jpg\n"
                        "                         <path>/meta/{train.txt,test.txt}",
    },
    "food101_10": {
        "size_gb": 4.8,
        "path": config.FOOD101_10_DIR,
        "auto": None,
        "instructions": "Custom 10-class subset of Food-101 used in Table 9 row 2.\n"
                        "        Build it by copying these 10 classes from the full Food-101:\n"
                        "          doughnut, french_fries, hamburger, hot_dog, ice_cream,\n"
                        "          pancake, pizza, sushi, taco, waffle.\n"
                        "        Expected layout: <path>/<class>/<file>.jpg",
    },
    "pathmnist": {
        "size_gb": 2.0,
        "path": Path(str(config.DATA_ROOT)) / "pathmnist",
        "auto": None,
        "instructions": "Download from https://medmnist.com/ (PathMNIST, 128x128 size).\n"
                        "        Or pip install medmnist and call PathMNIST(download=True).",
    },
    "organmnist": {
        "size_gb": 0.7,
        "path": config.ORGAN_DIR,
        "auto": None,
        "instructions": "Download from https://medmnist.com/ (OrganAMNIST, 128x128 size).",
    },
    "pcam": {
        "size_gb": 1.6,
        "path": config.PCAM_DIR,
        "auto": None,
        "instructions": "Download from https://github.com/basveeling/pcam\n"
                        "        (HDF5 files: camelyonpatch_level_2_split_train/valid/test_x.h5)",
    },
    "monkey_species": {
        "size_gb": 2.0,
        "path": Path(str(config.DATA_ROOT)) / "monkey_10",
        "auto": None,
        "instructions": "Download from https://www.kaggle.com/slothkong/10-monkey-species\n"
                        "        Needs a Kaggle account + API key.",
    },
    "imagenet": {
        "size_gb": 5.0,
        "path": config.IMAGENET_DIR,
        "auto": None,
        "instructions": "A SUBSET of ImageNet used as the seeding source for Table 9.\n"
                        "        The exact subset isn't critical — anywhere from 50K-500K\n"
                        "        natural-image files will work. Download a subset from\n"
                        "        https://www.image-net.org/ or use any ImageNet mirror.",
    },
    "tabular": {
        "size_gb": 0.001,
        "path": None,
        "auto": "ucimlrepo",
        "instructions": "Auto-downloaded by ucimlrepo.fetch_ucirepo() for Adult, CovType,\n"
                        "        RT-IoT, NSL-KDD. No manual download needed.",
    },
}


def check_existing():
    """Print what's already present + what's missing."""
    print(f"=== Dataset status (config.DATA_ROOT = {config.DATA_ROOT}) ===\n")
    present_total = 0.0
    missing_total = 0.0
    for name, info in DATASETS.items():
        path = info["path"]
        if path is None:
            print(f"  [auto]    {name:18s} (no fixed path)")
            continue
        if path.exists():
            print(f"  [PRESENT] {name:18s} {info['size_gb']:>5.1f} GB at {path}")
            present_total += info["size_gb"]
        else:
            print(f"  [MISSING] {name:18s} {info['size_gb']:>5.1f} GB at {path}")
            missing_total += info["size_gb"]
    print()
    print(f"  Present: {present_total:.1f} GB. Missing: {missing_total:.1f} GB.")


def show_instructions(name):
    """Print download instructions for a single dataset."""
    if name not in DATASETS:
        print(f"Unknown dataset: {name!r}. Choices: {list(DATASETS.keys())}")
        return
    info = DATASETS[name]
    print(f"\n=== {name} ({info['size_gb']} GB) ===")
    print(f"  Expected path: {info['path']}")
    print(f"  Auto-download: {info['auto'] or 'NO — manual required'}")
    print(f"  Instructions:")
    print(f"        {info['instructions']}")


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dataset", choices=list(DATASETS.keys()) + ["all"], default=None)
    p.add_argument("--check", action="store_true", help="Report what's present vs missing")
    args = p.parse_args()

    if args.check or (args.dataset is None and not args.check):
        check_existing()
        if args.dataset is None:
            return 0

    if args.dataset == "all":
        for name in DATASETS:
            show_instructions(name)
    elif args.dataset:
        show_instructions(args.dataset)

    return 0


if __name__ == "__main__":
    sys.exit(main())
