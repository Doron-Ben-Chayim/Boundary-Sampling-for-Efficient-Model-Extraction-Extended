"""
Numerical equivalence spot-check.

Runs the unified BAM with a fixed random seed and compares its output (the
first .npy file produced) to what the workshop BAM produces with the same
seed, victim weights, and hyperparameters.

If the .npy file shapes and approximate value ranges match, the unified
class is producing the same numbers as the workshop algorithm.
"""
import os
import random
import sys
import shutil

import numpy as np
import torch

sys.path.insert(0, "/home/benchayi/bam")
from bam.algorithm import BasicModelGeneticAlgorithm
from bam.attack import BAM
from bam.config import Config
from bam.datasets import get_dataset
from bam.utility import generate_random_data_cifar_old, prepare_config_and_log
from models.alexnet import Alexnet


def reset_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


print("=" * 70)
print("Numerical equivalence spot-check")
print("=" * 70)

# Snapshot a deterministic victim
reset_seed(42)
victim_template = Alexnet("test_victim", 10)
victim_state = {k: v.clone() for k, v in victim_template.state_dict().items()}

# Cleanup output dirs from previous runs
for d in ["./bam_path1", "./bam_path2"]:
    shutil.rmtree(d, ignore_errors=True)

# ============================================================================
# PATH 1: Direct BasicModelGeneticAlgorithm (workshop path)
# ============================================================================
print("\n[Path 1] Direct BasicModelGeneticAlgorithm")
reset_seed(42)
v1 = Alexnet("test_victim", 10)
v1.load_state_dict(victim_state)

sys.argv = ["test"]
prepare_config_and_log()
Config.instance.update({
    "num_of_classes": 10, "k": 5, "epsilon": 0.0005,
    "population_size": 20, "generations": 1, "search_spread": 10,
    "epochs": 1, "data_directory": "./bam_path1",
    "destination_folder": "{data_directory}/{model_class}/{generations}_generations",
    "dont_get_from_disk": True,
})

ga1 = BasicModelGeneticAlgorithm(
    model=v1, random_data_generator_function=generate_random_data_cifar_old,
    num_of_classes=10, model_name="test", enable_multipath=False,
)
ga1.run_genetic_algorithm(1, 5, 0.0005, 20, 10)
print(f"  Path 1 total queries: {ga1.query_counter}")

# ============================================================================
# PATH 2: Unified BAM class
# ============================================================================
print("\n[Path 2] Unified BAM class")
reset_seed(42)
v2 = Alexnet("test_victim", 10)
v2.load_state_dict(victim_state)

cfg = get_dataset("cifar10")
bam = BAM(
    victim=v2, dataset=cfg,
    population_size=20, generations=1, k=5,
    output_dir="./bam_path2",
)
result = bam.run(train_surrogate=False)
print(f"  Path 2 total queries: {result.total_queries}")

# ============================================================================
# Compare output .npy files
# ============================================================================
print("\n" + "=" * 70)
print("Comparing first-generation .npy files")
print("=" * 70)


def find_npy(root_dir, suffix):
    for root, _, files in os.walk(root_dir):
        for f in files:
            if f.endswith(suffix):
                return os.path.join(root, f)
    return None


for suffix in ["_input.npy", "_labels.npy"]:
    f1 = find_npy("./bam_path1", suffix)
    f2 = find_npy("./bam_path2", suffix)
    if not f1 or not f2:
        print(f"  {suffix}: missing one of the files (path1={f1!r}, path2={f2!r})")
        continue
    a1 = np.load(f1)
    a2 = np.load(f2)
    print(f"\n  {suffix}:")
    print(f"    Path 1: shape={a1.shape}, dtype={a1.dtype}, "
          f"min={a1.min():.4f}, mean={a1.mean():.4f}, max={a1.max():.4f}")
    print(f"    Path 2: shape={a2.shape}, dtype={a2.dtype}, "
          f"min={a2.min():.4f}, mean={a2.mean():.4f}, max={a2.max():.4f}")
    if a1.shape == a2.shape:
        diff = np.abs(a1 - a2).max()
        print(f"    Max abs diff: {diff:.6f}")
        if diff < 1e-3:
            print(f"    ✓ MATCH (within 1e-3)")
        elif diff < 0.1:
            print(f"    ~ CLOSE (within 0.1) — may be torch nondeterminism")
        else:
            print(f"    ✗ DIVERGE — investigate")
    else:
        print(f"    ✗ SHAPES DIFFER — investigate")

print("\n" + "=" * 70)

# Cleanup
for d in ["./bam_path1", "./bam_path2", "./data"]:
    shutil.rmtree(d, ignore_errors=True)
