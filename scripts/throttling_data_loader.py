#!/usr/bin/env python3
"""
Data Loader for Throttling Defense Simulation

Loads saved BAM generation data (.npy label files) and extracts per-query
max-confidence values. Also parses log files for real per-generation timestamps.

Supports two data formats:
  - Single-file: Toward_proxy_dataset_confidence_{G}_batch_{i}_labels.npy
  - Chunked:     Toward_proxy_dataset_confidence_{G}_batch_{i}_chunk{c}_labels.npy
"""

import glob
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.special import softmax as scipy_softmax
import config


# ── Known BAM run data paths ─────────────────────────────────────────────────
LARGE_DATA = str(config.DATA_ROOT)
LOG_DIR = str(config.RESULTS_ROOT / 'scalability_logs')

DATASET_CONFIGS = {
    "cifar10_original": {
        "data_dir": os.path.join(LARGE_DATA, "original_bam_cifar10_40gen_20000img"),
        "log_file": os.path.join(LOG_DIR, "cifar10_generation_psychadelic_debug.log"),
        "num_generations": 40,
        "population_size": 20000,
        "num_classes": 10,
        "format": "single",  # single-file per generation
        "label": "CIFAR-10 (AlexNet, Original BAM)",
    },
    "cifar10_enhanced": {
        "data_dir": os.path.join(
            LARGE_DATA,
            "CIFAR10_AlexNet_ImageNet_20000_k6000_spread20_div0.5_nov0.5_bal15.0_psychedelic_bandit",
            "40_generations",
        ),
        "log_file": os.path.join(LOG_DIR, "cifar10_generation_psychadelic_debug.log"),
        "num_generations": 40,
        "population_size": 20000,
        "num_classes": 10,
        "format": "chunked",
        "label": "CIFAR-10 (AlexNet, Enhanced BAM)",
    },
    "food101_10class": {
        "data_dir": os.path.join(
            LARGE_DATA,
            "Food101_10class_ConvNeXtSurrogate_Food101_10_20000_k8000_spread20_div0.5_nov0.5_bal15.0_psychedelic_bandit",
            "100_generations",
        ),
        "log_file": os.path.join(LOG_DIR, "food101_10_generation_psychadelic_debug.log"),
        "num_generations": 100,
        "population_size": 20000,
        "num_classes": 10,
        "format": "chunked",
        "label": "Food-101 10-class (ConvNeXt)",
    },
    "cifar100": {
        "data_dir": os.path.join(
            LARGE_DATA,
            "CIFAR100_ViT_ImageNet_40000_k10000_spread20_div0.5_nov0.5_bal15.0_psychedelic_bandit",
            "100_generations",
        ),
        "log_file": os.path.join(LOG_DIR, "cifar100_generation_psychadelic_debug.log"),
        "num_generations": 100,
        "population_size": 40000,
        "num_classes": 100,
        "format": "chunked",
        "label": "CIFAR-100 (ViT)",
    },
}


def logits_to_max_confidence(logits: np.ndarray) -> np.ndarray:
    """Convert raw logits to max softmax confidence per sample.

    Args:
        logits: Array of shape (N, [1,] C) containing raw model logits.

    Returns:
        Array of shape (N,) with max softmax probability per sample.
    """
    # Handle the (N, 1, C) shape from BAM saves
    if logits.ndim == 3 and logits.shape[1] == 1:
        logits = logits[:, 0, :]

    # Numerically stable softmax
    probs = scipy_softmax(logits, axis=1)
    return np.max(probs, axis=1)


def load_generation_labels_single(data_dir: str, total_generations: int,
                                  generation: int) -> np.ndarray:
    """Load labels for a single generation in single-file format."""
    filename = f"Toward_proxy_dataset_confidence_{total_generations}_batch_{generation}_labels.npy"
    path = os.path.join(data_dir, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Label file not found: {path}")
    return np.load(path)


def load_generation_labels_chunked(data_dir: str, total_generations: int,
                                   generation: int) -> np.ndarray:
    """Load and concatenate chunked labels for a single generation."""
    pattern = os.path.join(
        data_dir,
        f"Toward_proxy_dataset_confidence_{total_generations}_batch_{generation}_chunk*_labels.npy",
    )
    chunk_files = sorted(glob.glob(pattern))
    if not chunk_files:
        raise FileNotFoundError(
            f"No chunk files found for generation {generation}: {pattern}"
        )

    chunks = []
    for f in chunk_files:
        arr = np.load(f)
        # Reshape from (N, 1, C) to (N, C) if needed
        if arr.ndim == 3 and arr.shape[1] == 1:
            arr = arr[:, 0, :]
        chunks.append(arr)

    return np.concatenate(chunks, axis=0)


def load_all_confidences(dataset_key: str,
                         max_generations: Optional[int] = None
                         ) -> Tuple[np.ndarray, List[int]]:
    """Load max-confidence values for all queries across all generations.

    Args:
        dataset_key: Key into DATASET_CONFIGS.
        max_generations: If set, only load the first N generations.

    Returns:
        confidences: 1-D array of max-confidence values, one per query.
        generation_ids: List of generation index per query (same length).
    """
    config = DATASET_CONFIGS[dataset_key]
    num_gen = max_generations or config["num_generations"]
    data_dir = config["data_dir"]
    total_gen = config["num_generations"]
    fmt = config["format"]

    all_confidences = []
    all_gen_ids = []

    for gen in range(num_gen + 1):  # generation 0 is the initial population
        try:
            if fmt == "single":
                logits = load_generation_labels_single(data_dir, total_gen, gen)
            else:
                logits = load_generation_labels_chunked(data_dir, total_gen, gen)
        except FileNotFoundError:
            print(f"  Warning: skipping generation {gen} (file not found)")
            continue

        conf = logits_to_max_confidence(logits)
        all_confidences.append(conf)
        all_gen_ids.extend([gen] * len(conf))

    confidences = np.concatenate(all_confidences)
    return confidences, all_gen_ids


def parse_log_timestamps(log_file: str) -> List[float]:
    """Parse generation save timestamps from a BAM log file.

    Looks for lines matching 'Saving NNNNN samples in chunks of' and
    extracts the datetime. Returns timestamps as seconds from start.

    Args:
        log_file: Path to the BAM debug log file.

    Returns:
        List of timestamps (seconds from start), one per generation.
    """
    if not os.path.exists(log_file):
        return []

    pattern = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}).*Saving \d+ samples")
    timestamps = []

    with open(log_file, "r") as f:
        for line in f:
            m = pattern.match(line)
            if m:
                dt = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S,%f")
                timestamps.append(dt.timestamp())

    if not timestamps:
        return []

    t0 = timestamps[0]
    return [t - t0 for t in timestamps]


def reconstruct_timestamps(num_generations: int, population_size: int,
                           total_time_seconds: float) -> np.ndarray:
    """Reconstruct per-query timestamps assuming uniform generation spacing.

    All queries within a generation are assigned the same timestamp (they are
    batched). Generations are spaced uniformly over total_time_seconds.

    Args:
        num_generations: Number of generations (excluding gen 0).
        population_size: Number of queries per generation.
        total_time_seconds: Total wall-clock time for the run.

    Returns:
        1-D array of timestamps (seconds), one per query.
    """
    n_gens = num_generations + 1  # include gen 0
    gen_times = np.linspace(0, total_time_seconds, n_gens)
    timestamps = np.repeat(gen_times, population_size)
    return timestamps


def build_query_timeline(dataset_key: str,
                         max_generations: Optional[int] = None
                         ) -> Dict[str, np.ndarray]:
    """Build a complete query timeline: timestamps + confidences for each query.

    Uses real timestamps from log files when available, otherwise reconstructs
    them from total runtime.

    Args:
        dataset_key: Key into DATASET_CONFIGS.
        max_generations: If set, only load the first N generations.

    Returns:
        Dict with keys:
            'timestamps': 1-D float array, seconds from start per query
            'confidences': 1-D float array, max softmax confidence per query
            'generation_ids': 1-D int array, generation index per query
            'dataset_label': Human-readable dataset name
            'num_classes': Number of output classes
            'population_size': Queries per generation
    """
    config = DATASET_CONFIGS[dataset_key]
    num_gen = max_generations or config["num_generations"]

    print(f"Loading {config['label']}...")
    confidences, gen_ids = load_all_confidences(dataset_key, max_generations)
    gen_ids = np.array(gen_ids)
    print(f"  Loaded {len(confidences):,} queries across {gen_ids.max() + 1} generations")
    print(f"  Confidence stats: mean={confidences.mean():.4f}, "
          f"std={confidences.std():.4f}, min={confidences.min():.4f}, "
          f"max={confidences.max():.4f}")

    # Try to get real timestamps from log
    log_timestamps = parse_log_timestamps(config["log_file"])

    if log_timestamps and len(log_timestamps) >= num_gen + 1:
        print(f"  Using real timestamps from log ({len(log_timestamps)} entries)")
        gen_timestamps = log_timestamps[: num_gen + 1]
    else:
        # Fallback: reconstruct from heuristic
        total_time = (num_gen + 1) * 23.0  # ~23s per generation for CIFAR-10
        print(f"  Reconstructing timestamps (estimated {total_time:.0f}s total)")
        gen_timestamps = np.linspace(0, total_time, num_gen + 1).tolist()

    # Expand generation-level timestamps to per-query timestamps
    timestamps = np.empty(len(confidences), dtype=np.float64)
    for gen in range(num_gen + 1):
        mask = gen_ids == gen
        if mask.any() and gen < len(gen_timestamps):
            timestamps[mask] = gen_timestamps[gen]

    return {
        "timestamps": timestamps,
        "confidences": confidences,
        "generation_ids": gen_ids,
        "dataset_label": config["label"],
        "num_classes": config["num_classes"],
        "population_size": config["population_size"],
    }


if __name__ == "__main__":
    # Quick self-test: load CIFAR-10 original and print stats
    for key in DATASET_CONFIGS:
        cfg = DATASET_CONFIGS[key]
        if not os.path.isdir(cfg["data_dir"]):
            print(f"[SKIP] {key}: data dir not found ({cfg['data_dir']})")
            continue
        try:
            timeline = build_query_timeline(key, max_generations=2)
            print(f"  OK: {len(timeline['timestamps'])} queries, "
                  f"time range [0, {timeline['timestamps'].max():.1f}]s\n")
        except Exception as e:
            print(f"  ERROR: {e}\n")
