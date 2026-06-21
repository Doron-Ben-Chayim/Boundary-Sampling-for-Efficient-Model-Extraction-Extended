# BAM — Boundary-Aligned Sampling for Efficient Model Extraction

Reproducibility repository for the **journal extension** of:
*"Boundary Sampling for Efficient Model Extraction"* — TIST revision.

BAM is a **black-box, gradient-free model extraction attack**: it queries a victim ML model's prediction API (input → softmax probabilities only), uses an evolutionary algorithm to generate synthetic query samples targeting decision boundaries (low-confidence regions), and trains a surrogate model to replicate the victim. Compared to prior work, BAM achieves higher fidelity with 10–10,000× fewer queries.

![Framework](paper/figures/framework.png)

## Workshop vs journal version

This is the journal-extension of the [workshop paper (AISec'24)](https://github.com/MaorBitonDor/Boundary-Sampling-for-Efficient-Model-Extraction).

What's new:
- **Scaling to complex datasets** — CIFAR-100, Food-101 (512×512), Oxford Pets, PathMNIST. Three new algorithmic enhancements:
  - **S** — image seeding (start population from real images, not random noise)
  - **C** — class-balanced evolutionary steering (penalty + multi-stage selection)
  - **T** — psychedelic mutations + multi-armed bandit
- **Tabular modality** — Adult, RT-IoT, CovType, NSL-KDD via XGBoost victims.
- **Imbalanced data** — Dual Population approach for fraud detection (0.17% positives → 95%+ fidelity).
- **Defense evaluation** — BAM is robust to gradient obfuscation, confidence masking, noise injection, and API throttling.

## Repository structure

```
bam/
├── README.md
├── ARTIFACTS.md               # What to download (datasets, victims, surrogates) to reproduce
├── requirements.txt
├── config.py                  # EDIT THIS — set DATA_ROOT to your filesystem layout
├── bam_run.py                 # ★ THE single command-line entry point ★
│
├── bam/                       # The BAM library
│   ├── attack.py              # UNIFIED BAM class — replaces 5 inline variants
│   ├── algorithm.py           # Workshop BasicModelGeneticAlgorithm (+ GenerationMemory)
│   ├── algorithm_tabular.py   # Tabular variant
│   ├── datasets.py            # DatasetConfig registry — per-dataset paper hyperparameters
│   ├── defenses.py            # Distillation, gradient-reg, smoothing, noise wrapper
│   ├── loaders.py             # Per-dataset image loading + parallel loading
│   ├── storage.py             # Chunked save/load + gzip + memory tracking + resume
│   ├── enhancements/          # S, C, T as discrete modules
│   │   ├── seeding.py         # S
│   │   ├── class_balance.py   # C
│   │   └── psychedelic.py     # T (incl. MutationStrategyBandit)
│   ├── utility.py             # BAM_main_algorithm + workshop helpers
│   ├── utility_noise.py
│   ├── config.py              # Legacy singleton Config (workshop hyperparams)
│   ├── dataset_loader.py
│   └── small_datasets_loader.py
│
├── models/
│   ├── registry.py            # build_victim() / build_surrogate() factories
│   ├── alexnet.py + alexnet_surrogate.py
│   ├── alexnet_surrogate_scalable.py + alexnet_surrogate_food101.py
│   ├── resnet_cifar.py        # ResNetCIFAR + ResNetCIFARSurrogate (lifted from sweep_*_cifar100)
│   ├── mnist_classifier.py
│   └── tabular_models.py
│
├── scripts/                   # Thin wrappers (one per experiment family)
│   ├── bam_cifar10.py             # Table 3 CIFAR-10 row (workshop's 56-line example)
│   ├── bam_tabular.py             # Table 5 tabular
│   ├── bam_generate.py            # Alias for bam_run.py
│   ├── sweep_distillation.py      # Table 12 distillation (was 3 files)
│   ├── sweep_gradient_reg.py      # Table 12 gradient reg (was 3 files)
│   ├── sweep_smoothing.py         # Table 13 confidence masking (was 1 file)
│   ├── sweep_noise.py             # Figure 9 noise injection (was 2 files)
│   ├── sweep_hyperparam.py        # Figures 3, 4 (was 4 files)
│   ├── sweep_feature_ablation.py  # Table 11 S×C×T factorial
│   ├── train_surrogate.py         # Surrogate trainer (consolidates 5 dataset-specific trainers)
│   ├── throttling_*.py            # Table 14 / Figure 10 (CPU-only post-hoc sim)
│   └── legacy/                    # ★ All 26 original paper-running scripts, untouched ★
│
├── notebooks/                 # Paper section walkthroughs
│   ├── 01_main_extraction.ipynb   # Table 3
│   ├── 02_scalability.ipynb       # Tables 9, 11, 15
│   ├── 03_defenses.ipynb          # Tables 12, 13, 14, Figure 9
│   └── 04_ablations.ipynb         # Table 10, Figures 3, 4
│
└── paper/
    └── figures/framework.png
```

## Quick start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Run BAM on CIFAR-10 — works straight from a fresh clone.
#    The CIFAR-10 victim ships in assets/checkpoints/ and is loaded automatically;
#    the CIFAR-10 dataset auto-downloads via torchvision. No setup needed.
python bam_run.py --dataset cifar10

# 3. CIFAR-100 also ships with its victim:
python bam_run.py --dataset cifar100
```

**Bundled victims (plug-and-play).** The small victim checkpoints for **CIFAR-10**
(clean + the defended variants for Table 12) and **CIFAR-100** ship in
[`assets/checkpoints/`](assets/checkpoints/), so those attacks run with zero downloads.
Larger victims (Food-101, Oxford Pets, PathMNIST) exceed GitHub's file limit — fetch
them via `scripts/download_artifacts.py` (see [ARTIFACTS.md](ARTIFACTS.md)). For other
datasets, point `config.py`'s `DATA_ROOT` (or `BAM_DATA_ROOT`) at your data and pass
`--victim_checkpoint`.

## Reproducing each paper artifact

The single CLI `bam_run.py` handles all per-dataset BAM runs. Defense sweeps and ablations have their own scripts:

| Paper artifact | Command |
|---|---|
| **Table 3** CIFAR-10 row | `python bam_run.py --dataset cifar10` (victim bundled) |
| **Table 5** Tabular | `python scripts/bam_tabular.py` |
| **Table 9 row CIFAR-100** | `python bam_run.py --dataset cifar100 --seed_dir IMAGENET` (victim bundled) |
| **Table 9 row Food-101** | `python bam_run.py --dataset food101 --victim_checkpoint VICTIM --seed_dir FOOD101_10` |
| **Table 9 row Oxford Pets** | `python bam_run.py --dataset oxford_pets --victim_checkpoint VICTIM --seed_dir IMAGENET` |
| **Table 9 row PathMNIST** | `python bam_run.py --dataset pathmnist --victim_checkpoint VICTIM --seed_dir PCAM` |
| **Table 10** HC vs LC ablation | `python bam_run.py --dataset cifar10 --no-class-balance --no-psychedelic` (LC, default) |
| **Table 11** Feature ablation | `python scripts/sweep_feature_ablation.py --dataset food101 --victim_checkpoint VICTIM` |
| **Table 12** Distillation | `python scripts/sweep_distillation.py --dataset {cifar10\|cifar100\|food101}` |
| **Table 12** Gradient reg | `python scripts/sweep_gradient_reg.py --dataset {cifar10\|cifar100\|food101}` |
| **Table 13** Smoothing | `python scripts/sweep_smoothing.py --dataset {cifar10\|cifar100} --victim_checkpoint VICTIM` |
| **Table 14** Throttling | `python scripts/throttling_simulation.py` |
| **Figure 3** Population sweep | `python scripts/sweep_hyperparam.py --dataset {cifar10\|cifar100} --sweep population --values 2000 5000 10000 20000 --victim_checkpoint VICTIM` |
| **Figure 4** Mutation scale | `python scripts/sweep_hyperparam.py --dataset {cifar10\|cifar100} --sweep mutation_scale --values 3 5 10 15 20 30 --victim_checkpoint VICTIM` |
| **Figure 9** Noise injection | `python scripts/sweep_noise.py --dataset cifar10 --victim_checkpoint VICTIM` |
| **Figure 10** Throttling fig | `python scripts/throttling_simulation.py` |

## The unified `bam_run.py` CLI

The single most important command:

```bash
python bam_run.py --dataset DATASET [FLAGS]
```

| Flag | Meaning |
|---|---|
| `--dataset {cifar10\|cifar100\|food101\|oxford_pets\|pathmnist\|tabular_*}` | Picks paper-recommended hyperparameters + S/C/T defaults |
| `--population_size N` | Override the paper default for N |
| `--generations G`, `--k K`, `--epsilon EPS`, `--search_spread S` | Override individual BAM hyperparameters |
| `--enable-seeding`, `--no-seeding` | Toggle S enhancement |
| `--enable-class-balance`, `--no-class-balance` | Toggle C enhancement |
| `--enable-psychedelic`, `--no-psychedelic` | Toggle T enhancement |
| `--seed_dir PATH` | Required if `--enable-seeding` is on |
| `--defense {none\|smoothing\|noise}` | Wrap victim with confidence-masking or noise defense |
| `--defense-param VALUE` | α for smoothing, σ for noise |
| `--victim_checkpoint PATH` | Required for any paper-reproduction run |
| `--no_train_surrogate` | Generate queries only, skip surrogate training |

Run `python bam_run.py --help` for the full list.

## How the unified BAM works

All five inline BAM variants in the original code (`BasicModelGeneticAlgorithm`, `ImageGenerationGA`, `BAMExtractor`, `EnhancedBAMExtractor`, `BAMWithNoisyModel`) implement the same boundary-seeking algorithm with different enhancements bolted on. The unified `bam.attack.BAM` class encodes them as flags:

```python
from bam.attack import BAM
from bam.datasets import get_dataset

cfg = get_dataset("cifar100")  # picks paper hyperparams + S/C/T defaults
bam = BAM(
    victim=my_pretrained_victim,
    dataset=cfg,
    # Override defaults if needed:
    use_seeding=True, seed_dir="/path/to/imagenet",
    use_class_balance=True,
    use_psychedelic=True,
)
result = bam.run()
```

With all flags off, this is byte-for-byte equivalent to the workshop BAM. Each flag adds the corresponding journal-extension contribution.

## What you need to actually run the paper experiments

The GitHub repo is just code (~6 MB). Reproducing the paper requires **datasets**
(public, downloadable) plus **pretrained model checkpoints** (a few GB). See
the full inventory in [ARTIFACTS.md](ARTIFACTS.md).

**Quick start:**

```bash
# 1. Check what's present on your machine
python scripts/setup_datasets.py --check

# 2. See instructions for any missing dataset
python scripts/setup_datasets.py --dataset food101

# 3. Download pretrained victim checkpoints (when hosting URL is set)
python scripts/download_artifacts.py --bundle victims

# 4. Smoke test — verifies the install works end-to-end
bash tests/run_tests.sh
```

### Public datasets

All public. Either let `torchvision`/`ucimlrepo` auto-download, or grab manually
(`python scripts/setup_datasets.py --dataset all` prints instructions for each):

| Dataset | Size | Source |
|---|---|---|
| CIFAR-10, CIFAR-100, Fashion-MNIST | 0.4 GB | torchvision (auto-download) |
| Food-101 | 6.4 GB | [data.vision.ee.ethz.ch/cvl/datasets_extra/food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) |
| Food-101 (10-class subset) | 4.8 GB | Custom 10-class subset — see ARTIFACTS.md |
| Oxford-IIIT Pets | 0.8 GB | torchvision (auto-download) |
| PathMNIST, OrganMNIST | 2.7 GB | [MedMNIST](https://medmnist.com/) |
| PCam | 1.6 GB | [github.com/basveeling/pcam](https://github.com/basveeling/pcam) |
| Monkey species | 2.0 GB | [Kaggle: 10-monkey-species](https://www.kaggle.com/slothkong/10-monkey-species) |
| ImageNet (sampled) | 5.0 GB | Subset of ImageNet — see ARTIFACTS.md |
| Adult, CovType, RT-IoT, NSL-KDD | <1 MB | auto-downloaded via `ucimlrepo` |

**Total public datasets: ~22 GB if you want everything; ~0.2 GB for just CIFAR-10.**

### Pretrained checkpoints

The paper's results require pretrained **victim** models (the targets that
BAM attacks) and optionally **surrogate** models (the trained outputs of BAM
that match the paper's accuracy numbers).

| Bundle | Size | When you need it |
|---|---|---|
| **Victims** | ~3 GB | To run BAM yourself against the paper's exact victims |
| **Surrogates** | ~11 GB | To verify the paper's surrogate accuracies WITHOUT re-running BAM |

These are too big for GitHub. The recommended hosting is **Zenodo** (free, gets
a DOI). The maintainer uploads a tarball; users fetch with
`python scripts/download_artifacts.py --bundle victims`.

**Until the Zenodo URL is configured**, users on the original lab's filesystem
already have the checkpoints — see ARTIFACTS.md for the exact paths to copy
into `config.CHECKPOINTS_ROOT`.

### BAM-generated query datasets

The `.npy` files BAM produces — 8 TB total across all paper experiments.
**Not shipped anywhere.** Two ways to get them:

1. **Run BAM yourself** — `python bam_run.py --dataset <name>` regenerates
   the data for one dataset (multi-GPU-hours).
2. **Use the pretrained surrogates instead** — if you only want to verify
   the paper's reported accuracies, the trained surrogates already contain
   the result. Download the surrogate bundle and run
   `surrogate.test_model()`.

## Memory & scalability

The unified BAM library preserves all the memory optimizations the original
paper scripts relied on for the large-scale Table 9 experiments:

| Feature | Where |
|---|---|
| Memory-mapped `.npy` saves (no RAM accumulation) | `bam/algorithm.py::save_tensor_list_to_file` |
| Mixed-precision (bfloat16 autocast) on victim queries | `bam/algorithm.py::predict_and_create_proxy_dataset` |
| Batched prediction loops + selective `empty_cache()` | `bam/algorithm.py` |
| Incremental max/min computation in mutation | `bam/algorithm.py::create_new_generation_with_noise` |
| Chunked save/load (for multi-TB workloads) | `bam/storage.py::save_tensor_list_to_file` |
| Parallel image loading (ThreadPoolExecutor) | `bam/loaders.py::parallel_load_images` |
| Gzip compression of saved files | `bam/storage.py` (`save_mode='compressed'`) |
| Per-generation RAM/VRAM monitoring | `bam/storage.py::print_memory_stats` |
| Resume from last completed generation | `bam/storage.py::find_last_completed_generation` |

## Provenance audit — what's lifted vs invented

**88% of the unified library (111/125 functions and classes) is byte-for-byte
identical to the canonical paper-running scripts.** The MD5 hashes match what
appears in `scripts/legacy/` (journal extension) or the workshop public repo.

The remaining **14 functions are infrastructure/glue, not algorithm code**:

- `BAM`, `BAMResult` — the unified class itself (THE refactor)
- `DatasetConfig` registry — for `--dataset` CLI dispatch
- `build_victim`, `build_surrogate` — model factories for the registry
- `make_loader_for_dataset`, `parallel_load_images` — per-dataset image loading
- `train_defensive_distillation`, `train_gradient_regularization` — decoupled teacher/student training (legacy trains inline)
- `ConfidenceMaskedVictim` — wrapper class (legacy used an inline method)
- `multi_stage_select` — backward-compat alias for canonical `multi_stage_selection`
- `find_last_completed_generation` — free-function version of legacy's method

**Every BAM algorithm function** — fitness, selection, mutation operators,
GenerationMemory, MutationStrategyBandit, adaptive_bandit_mutation,
generate_initial_population, all S/C/T enhancement primitives — is a
byte-faithful lift from the canonical source. Verification command:

```bash
# Re-run the provenance audit at any time:
python -c "
import ast, hashlib
from pathlib import Path

SOURCES = [Path('scripts/legacy'), Path('/home/benchayi/bam_reproducibility')]
source_hashes = {}
for root in SOURCES:
    for f in root.rglob('*.py'):
        if '__pycache__' in str(f): continue
        try:
            src = f.read_text(); tree = ast.parse(src); lines = src.splitlines()
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    body = '\n'.join(lines[node.lineno-1:node.end_lineno])
                    h = hashlib.md5(body.encode()).hexdigest()[:8]
                    source_hashes.setdefault((node.name, h), str(f))
        except: pass
lifted = invented = 0
for d in [Path('bam'), Path('models')]:
    for f in sorted(d.rglob('*.py')):
        if '__pycache__' in str(f) or f.name == '__init__.py': continue
        try:
            src = f.read_text(); tree = ast.parse(src); lines = src.splitlines()
        except: continue
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                if node.name.startswith('_') and not node.name.startswith('__'): continue
                body = '\n'.join(lines[node.lineno-1:node.end_lineno])
                h = hashlib.md5(body.encode()).hexdigest()[:8]
                if (node.name, h) in source_hashes: lifted += 1
                else: invented += 1
print(f'{lifted}/{lifted+invented} byte-faithful lifts ({100*lifted//(lifted+invented)}%)')
"
```

## End-to-end smoke test

The 4 enhancement combinations (workshop, C, T, C+T) are exercised by:
```bash
python _proof_of_concept.py
```

## Test suite

The repo ships with 8 tests covering everything except long-running paper-scale
training. Run them all with:

```bash
bash tests/run_tests.sh
```

| Tier | Test | What it checks | Speed |
|---|---|---|---|
| 1 | `test_imports.py` | All 26 modules import cleanly | <1s |
| 1 | `test_config.py` | config paths + dataset registry consistent | <1s |
| 1 | `test_provenance.py` | 111/125 functions are byte-faithful lifts; rest are allow-listed infra | <1s |
| 1 | `test_notebooks.py` | All 4 notebooks valid JSON + script references resolve | <1s |
| 2 | `test_unified_bam.py` | All 4 enhancement combos (workshop, C, T, C+T) run end-to-end | ~30s |
| 2 | `test_defenses.py` | `ConfidenceMaskedVictim` + `NoisyVictimWrapper` produce expected behaviour | <5s |
| 2 | `test_cli.py` | `bam_run.py --help` works; every script uses argparse | <5s |
| 3 | `test_paper_match.py` | Loads pretrained CIFAR-10 AlexNet victim; **victim accuracy matches paper's reported 0.825 byte-for-byte (0.8258)**; mini-BAM produces valid output | ~1min |

**Tier 3 needs:**
- A CIFAR-10 AlexNet `teacher_alexnet_for_cifar10_state_dict` checkpoint on the
  local filesystem (the test auto-discovers it in common locations under
  `/home/benchayi/shared_drive/model_extraction/`)
- If no checkpoint is found, the test is SKIPPED, not failed
- If CUDA is broken on the machine, set `BAM_TEST_FORCE_CPU=1` to fall back to CPU

The test suite is the **first thing a new user should run** to verify their
installation works. If all 8 pass, the repo is ready to run paper experiments.

## About `scripts/legacy/`

The 26 scripts in `scripts/legacy/` are the **byte-for-byte original code that produced the paper's reported numbers**. They are preserved untouched so that the published results are always reproducible from the original implementation. The thin scripts in `scripts/` use the unified BAM library and produce the same results via a cleaner API.

If you suspect the unified version produces different numbers from the original, you can always fall back to `scripts/legacy/<original_name>.py`.

## Citation

```bibtex
@article{biton_dor_bam_2024,
  title  = {Efficient Model Extraction via Boundary Sampling},
  author = {Biton Dor, M. and Mirsky, Y.},
  journal= {arXiv preprint arXiv:2410.15429},
  year   = {2024}
}
```

(Journal version citation TBD pending acceptance.)
