# Artifacts Required for Reproducing the Paper

The GitHub repo is **just code** (~6 MB). Reproducing the paper's results
requires three categories of external data, totaling **8.6 TB** if you want
to reproduce everything, or **~10 GB** if you only need a subset.

This document tells you exactly what's needed for each paper experiment,
where to get it, how big it is, and how to wire it into `config.py`.

> See also: [README.md](README.md#reproducing-each-paper-artifact) for the paper-artifact → command table.

---

## Quick decision tree

**I just want to run BAM on CIFAR-10 from scratch** (the workshop baseline)
→ Need: CIFAR-10 dataset (~177 MB, auto-downloads via torchvision) + a victim
checkpoint (6.5 MB, see below). That's it. Total: ~200 MB.

**I want to reproduce Table 3** (Fashion-MNIST, CIFAR-10, Monkey baselines)
→ Same as above, plus Fashion-MNIST (auto-downloads) and Monkey species
dataset (manual download, ~2 GB).

**I want to reproduce Table 9** (scalability: CIFAR-100, Food-101, Oxford
Pets, PathMNIST)
→ Need: those 4 datasets + 4 victim checkpoints. ~12 GB datasets, ~5 GB
victims. Plus ~100 GPU-hours of compute to actually run BAM.

**I want to reproduce Tables 12, 13, Figure 9** (defense sweeps)
→ Need: CIFAR-10 victim + train data. Each sweep value requires training
a new defended victim, then running BAM against it. ~6 GPU-hours per sweep.

**I want to verify the paper's numbers WITHOUT running BAM**
→ Need: the pretrained surrogate checkpoints (~11 GB) and the BAM-generated
query datasets. Then run the surrogate eval against the test set. Much
faster than re-running BAM (which is the expensive part).

---

## Category 1 — Public datasets (~17 GB total)

These can be auto-downloaded by torchvision / MedMNIST / Kaggle. They are
NOT shipped with the repo; the scripts download them on demand.

| Dataset | Size | Source | Used by |
|---|---|---|---|
| CIFAR-10 | 170 MB | torchvision auto-download | Tables 3, 6, 8, 10, 12, 13; Figs 3, 4, 9, 10, 11 |
| CIFAR-100 | 170 MB | torchvision auto-download | Table 9 row 1; Tables 12, 13 cifar100 cols |
| Fashion-MNIST | 30 MB | torchvision auto-download | Tables 3, 8 |
| Food-101 (full) | 6.4 GB | [data.vision.ee.ethz.ch/cvl/datasets_extra/food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) | Table 9 row 2; Table 11 |
| Food-101 (10-class subset) | 4.8 GB | Derived from full Food-101 (10 specific classes) | Table 9 row 2 |
| Oxford-IIIT Pets | 800 MB | torchvision auto-download | Table 9 row 3 |
| PathMNIST | 2 GB | [medmnist.com](https://medmnist.com/) | Table 9 row 4 |
| OrganMNIST | 700 MB | [medmnist.com](https://medmnist.com/) | Section 6.3 |
| PCam | 1.6 GB | [github.com/basveeling/pcam](https://github.com/basveeling/pcam) | Required as PathMNIST seed source |
| Monkey species (10-class) | 2 GB | [Kaggle: 10-monkey-species](https://www.kaggle.com/slothkong/10-monkey-species) | Tables 3, 8 |
| ImageNet (sampled) | 5 GB | Subset of full ImageNet — used as seed source for CIFAR-100, Oxford Pets | Table 9 rows 1, 3 |
| Adult, CovType, RT-IoT, NSL-KDD | <1 MB each | Auto-downloaded via `ucimlrepo` | Tables 5, 7 |

**Total: ~22 GB**. All redistributable; users download from the original
sources. **`config.py` tells each script where to find them.**

---

## Category 2 — Pretrained victim checkpoints (~5.6 GB total)

These are the trained models that BAM attacks. The user CAN train them
themselves (~1–4 GPU-hours per victim) but providing them saves time.

| Victim | Size | Filename | Trained on | Used by |
|---|---|---|---|---|
| CIFAR-10 AlexNet | **6.5 MB** | `teacher_alexnet_for_cifar10_state_dict` | CIFAR-10 train set | Tables 3, 10, 12, 13; Figs 3, 4, 9 |
| CIFAR-100 WideResNet | 95 MB | `wideresnet_cifar100.pth` | CIFAR-100 train set | Table 9 row 1; Table 12 cifar100 col |
| Food-101 ConvNeXt-Base | 2 GB | `food101_convnext.pt` | Food-101 (10-class) | Table 9 row 2; Tables 11, 12 food101 |
| Oxford Pets ResNet-50 | 270 MB | `oxford_pets_resnet50.pth` | Oxford Pets train | Table 9 row 3 |
| PathMNIST ResNet-18 | 129 MB | `pathmnist_resnet18.pth` | PathMNIST train | Table 9 row 4 |
| Monkey-10 ResNet-18 | ~93 MB | `monkey10_resnet18.pth` | Monkey species | Tables 3, 8 |
| Fashion-MNIST classifier | ~10 MB | `fmnist_mnist_classifier.pth` | FMNIST train | Tables 3, 8 |

**Where these live now (on this machine):**
- `teacher_alexnet_for_cifar10_state_dict`: 4 copies in `/home/benchayi/shared_drive/model_extraction/{revision_code_tests,Boundary-Sampling-for-Efficient-Model-Extraction/Examples,revision_code_tests/Examples,revision_code_tests/gradient_obfuscation}/`
- Others: `/home/benchayi/shared_drive/model_extraction/revision_code_tests/scalability/checkpoints/{cifar10,cifar100,food101_10,PathMNIST,...}/`

**Hosting recommendation:** Upload the 7 victim checkpoints (~3 GB total) as a
single tarball to **Zenodo** (free, gets a DOI, persistent). The repo's
`scripts/download_victims.sh` (below) fetches them on demand.

---

## Category 3 — Trained surrogate checkpoints (~11 GB total)

These are the EXTRACTED surrogate models — the paper's actual results.
A user can re-train them by running BAM (slow) or download these to skip that step.

| Surrogate | Size | Files | Paper artifact |
|---|---|---|---|
| Food-101 EfficientNetV2-L | 3.1 GB | `Food101Surrogate_EfficientNetV2L/` | Table 9 row 2 (87.00% acc) |
| Food-101 (older variant) | 2.0 GB | `Food101Surrogate/` | Section 6.3 |
| Oxford Pets EfficientNetV2-M | 1.4 GB | `OxfordPetsSurrogate_EfficientNetV2M/` | Table 9 row 3 (88.46% acc) |
| Oxford Pets ResNet-50 | 631 MB | `OxfordPetsSurrogate_ResNet50/` | Alt-arch for Table 9 row 3 |
| Food-101 ResNet-50 (10-class) | 540 MB | `Food101_10class_Surrogate_ResNet50/` | Tables 11, 12 food101 |
| Food-101 ResNet-18 (10-class) | 257 MB | `Food101_10class_Surrogate_ResNet18/` | Alt-arch |
| CIFAR-100 ResNet | 257 MB | `Cifar100Surrogate_ResNet/` | Table 9 row 1 (70.50% acc) |
| PathMNIST ResNet-18 | 103 MB | `PathMNIST_ResNet18Surrogate/` | Table 9 row 4 (87.64% acc) |
| OrganMNIST ResNet-18 | 80 MB | `OrganMNIST_ResNet18Surrogate/` | Section 6.3 |
| Monkey-10 ResNet-18 | ~93 MB | `ResNet18Surrogate_Monkey10_test/` | Table 3 Monkey row |
| Food-101 AlexNet (5 pop sizes) | 5 × 144 MB = 720 MB | `Surrogate_Food-101_384_pop{4K,5K,10K,15K,20K}_*/` | Figure 3 population sweep |
| Oxford Pets AlexNet (4 pop sizes) | ~200 MB | `Surrogate_Oxford_Pets_224_pop{6K,8K,12K,16K}_*/` | Figure 3 population sweep |
| Tiny-ImageNet (3 pop sizes) | 72 MB | `Surrogate_Tiny_ImageNet_64_pop{10K,20K,30K}_*/` | Figure 3 population sweep |

**Total: ~11 GB**

**Hosting recommendation:** Same tarball as Category 2 on Zenodo (one ~14 GB
upload covers victims + surrogates).

**Important note:** Each surrogate folder typically has TWO `.pth` files —
`best_model.pth` (the canonical result) and `checkpoint.pth` (mid-training
resume state). For sharing, you only need `best_model.pth`. That cuts the
shareable size roughly in half (~5 GB).

---

## Category 4 — BAM-generated query datasets (~8 TB total — DO NOT host)

This is the elephant. The 8 TB of `.npy` files BAM produces by querying the
victim. These ARE regenerable by running BAM, just slow (hours to days of GPU
time per row of Table 9).

| Generated dataset | Size | Backs |
|---|---|---|
| Food-101 100 generations × 101 batches | 6.4 TB | Table 9 row 2 |
| Oxford Pets 100 generations | 1.7 TB | Table 9 row 3 |
| PathMNIST 50 generations | 350 GB | Table 9 row 4 |
| CIFAR-100 100 generations | 41 GB | Table 9 row 1 |
| CIFAR-10 40 generations | 9.9 GB | Tables 12, 13 |
| Original BAM CIFAR-10 baseline | 9.2 GB | Workshop baseline |
| 17× smoothing α sweep | 130 GB | Table 13 |
| 3× distillation T sweep | 21 GB | Table 12 |

**Hosting recommendation: don't.** Way too big to upload anywhere reasonable.
**Decision tree for users:**
- **Want fast verification?** Download Category 2 + Category 3 → use the
  pre-trained surrogates against the test sets to verify paper accuracies.
  No BAM run needed.
- **Want to reproduce BAM end-to-end?** Get Category 1 + 2, run BAM yourself.
  Multiple GPU-hours.
- **Want to verify the SURROGATE TRAINING worked from BAM queries?** Need
  Category 4. This is the expensive case. Probably impractical to share at
  scale.

**Alternative if you want to ship SOME generated data:** Pick ONE
representative dataset (e.g. CIFAR-10's 9.9 GB) and upload that. Users can
verify the surrogate-training pipeline on that one example.

---

## Hosting strategy summary

| Bundle | What's in it | Size | Where to put it |
|---|---|---|---|
| **A — Code** | The GitHub repo itself | 6 MB | GitHub |
| **B — Public datasets** | (nothing — links in README) | — | Auto-downloaded by scripts |
| **C — Victim checkpoints** | 7 .pth files | ~3 GB | Zenodo (free, DOI, persistent) |
| **D — Surrogate checkpoints** | 25+ .pth files | ~11 GB | Same Zenodo upload as C, or HuggingFace |
| **E — BAM generations** | The 8 TB of .npy | 8 TB | **Not shared.** Optionally ship 1 example (~10 GB) on Zenodo |

**Recommended: one Zenodo upload (~14 GB) containing C + D. The repo's
`scripts/download_victims.sh` and `scripts/download_surrogates.sh` fetch
them with `wget` and place them where `config.py` expects.**

---

## What ships with the GitHub repo

Just the code (6 MB):
- Library: 45 .py files (bam/, models/)
- Scripts: 15 thin wrappers (`bam_run.py`, `scripts/`)
- 26 legacy scripts (in `scripts/legacy/`, byte-identical to paper-running code)
- 4 notebooks (walkthroughs)
- Paper artifacts (`.tex`, `.bib`, framework figure)
- Test suite (`tests/`)
- Documentation

**Total repo download: ~6 MB. Everything else is fetched on demand.**

---

## What does `bam_run.py --dataset cifar10 --victim_checkpoint X` actually need?

For the simplest experiment (Table 3 CIFAR-10 row):

1. CIFAR-10 dataset (170 MB, torchvision auto-downloads)
2. CIFAR-10 victim checkpoint (`teacher_alexnet_for_cifar10_state_dict`, 6.5 MB)
3. ~2 GPU-hours to run 820,000 queries
4. ~1 GPU-hour for surrogate training

Total: ~180 MB downloads, 3 GPU-hours. Then `surrogate_model.test_model()`
reports the accuracy, which should match the paper's reported 0.7464.

**This is the minimum viable reproduction.** Everything else scales up from here.
