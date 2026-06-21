#!/usr/bin/env python3
"""
BAM Throttling Defense Experiment — Main Runner

Post-hoc analytical simulation of LC-aware API throttling as a defense against
BAM model extraction. Loads saved generation data from completed BAM runs,
reconstructs query timelines, and simulates throttling policies to measure
their impact on attack duration.

This is NOT a GPU experiment — it runs entirely on CPU using existing .npy data.

Usage:
    # Run on CIFAR-10 (default)
    python run_experiment.py

    # Run on all available datasets
    python run_experiment.py --datasets cifar10_original cifar10_enhanced food101_10class

    # Custom parameters
    python run_experiment.py --lc-threshold 0.5 --pause-duration 60 --window-size 60

    # Limit generations (for faster testing)
    python run_experiment.py --max-generations 10
"""

import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime

import numpy as np

from data_loader import DATASET_CONFIGS, build_query_timeline
from simulation import DEFAULT_T_VALUES, run_sweep
from analysis import compute_summary_stats, generate_latex_table, print_summary, save_results
from plotting import (
    plot_confidence_distribution,
    plot_general_rate_limit,
    plot_main_figure,
    plot_multi_dataset_comparison,
    plot_pause_count,
    plot_slowdown_factor,
)

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(
        description="BAM Throttling Defense Simulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_experiment.py
  python run_experiment.py --datasets cifar10_original food101_10class
  python run_experiment.py --lc-threshold 0.3 --pause-duration 120
  python run_experiment.py --max-generations 10  # quick test
        """,
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cifar10_original"],
        choices=list(DATASET_CONFIGS.keys()),
        help="Which datasets to run on (default: cifar10_original)",
    )
    parser.add_argument(
        "--lc-threshold",
        type=float,
        default=0.5,
        help="Low-confidence threshold (default: 0.5)",
    )
    parser.add_argument(
        "--pause-duration",
        type=float,
        default=60.0,
        help="Pause duration in seconds when throttle triggers (default: 60)",
    )
    parser.add_argument(
        "--window-size",
        type=float,
        default=60.0,
        help="Sliding window size in seconds for Policy 1 (default: 60)",
    )
    parser.add_argument(
        "--T-values",
        nargs="+",
        type=int,
        default=None,
        help=f"Throttle threshold values to sweep (default: {DEFAULT_T_VALUES})",
    )
    parser.add_argument(
        "--M-values",
        nargs="+",
        type=int,
        default=[2, 5, 10],
        help="Number of accounts for multi-account evasion (default: 2 5 10)",
    )
    parser.add_argument(
        "--max-generations",
        type=int,
        default=None,
        help="Limit number of generations to load (for testing)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: results/throttling_YYYYMMDD_HHMMSS)",
    )
    parser.add_argument(
        "--no-evasion",
        action="store_true",
        help="Skip evasion simulations (faster)",
    )
    parser.add_argument(
        "--lc-thresholds-sweep",
        nargs="+",
        type=float,
        default=None,
        help="Run with multiple LC thresholds (e.g., 0.3 0.5 0.7)",
    )
    return parser.parse_args()


def run_single_dataset(
    dataset_key: str,
    args: argparse.Namespace,
    output_dir: str,
    figures_dir: str,
) -> dict:
    """Run the full throttling simulation for a single dataset."""
    print(f"\n{'='*70}")
    print(f"  DATASET: {dataset_key}")
    print(f"{'='*70}\n")

    # Load data
    timeline = build_query_timeline(dataset_key, args.max_generations)
    timestamps = timeline["timestamps"]
    confidences = timeline["confidences"]
    generation_ids = timeline["generation_ids"]
    dataset_label = timeline["dataset_label"]
    num_classes = timeline["num_classes"]

    # Plot confidence distribution
    print("\nPlotting confidence distribution...")
    plot_confidence_distribution(
        confidences, generation_ids, dataset_label,
        os.path.join(figures_dir, f"confidence_distribution_{dataset_key}.pdf"),
        lc_threshold=args.lc_threshold,
        num_classes=num_classes,
    )

    # Run simulation sweep
    print(f"\nRunning throttling simulation...")
    print(f"  LC threshold: {args.lc_threshold}")
    print(f"  Pause duration: {args.pause_duration}s")
    print(f"  Window size: {args.window_size}s")
    print()

    T_values = args.T_values or DEFAULT_T_VALUES
    results = run_sweep(
        timestamps, confidences,
        T_values=T_values,
        lc_threshold=args.lc_threshold,
        pause_duration=args.pause_duration,
        window_size=args.window_size,
        M_values=args.M_values,
    )

    # Compute stats
    stats = compute_summary_stats(results, dataset_label)
    print_summary(stats)

    # Save results
    save_results(results, stats, output_dir, dataset_key)

    # Generate figures
    print("\nGenerating figures...")
    plot_main_figure(
        results, dataset_label,
        os.path.join(figures_dir, f"throttling_defense_{dataset_key}.pdf"),
        show_evasion=not args.no_evasion,
    )
    plot_slowdown_factor(
        results, dataset_label,
        os.path.join(figures_dir, f"throttling_slowdown_{dataset_key}.pdf"),
    )
    plot_pause_count(
        results, dataset_label,
        os.path.join(figures_dir, f"throttling_pauses_{dataset_key}.pdf"),
    )
    plot_general_rate_limit(
        results, dataset_label,
        os.path.join(figures_dir, f"general_rate_limit_{dataset_key}.pdf"),
    )

    return {"results": results, "stats": stats, "label": dataset_label}


def run_lc_threshold_sensitivity(
    dataset_key: str,
    lc_thresholds: list,
    args: argparse.Namespace,
    figures_dir: str,
) -> None:
    """Run simulation across multiple LC thresholds for sensitivity analysis."""
    print(f"\n{'='*70}")
    print(f"  LC THRESHOLD SENSITIVITY: {dataset_key}")
    print(f"{'='*70}\n")

    timeline = build_query_timeline(dataset_key, args.max_generations)
    timestamps = timeline["timestamps"]
    confidences = timeline["confidences"]
    dataset_label = timeline["dataset_label"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    T_values = args.T_values or DEFAULT_T_VALUES

    for lc_thresh in lc_thresholds:
        results = run_sweep(
            timestamps, confidences,
            T_values=T_values,
            lc_threshold=lc_thresh,
            pause_duration=args.pause_duration,
            window_size=args.window_size,
            M_values=[],
        )
        baseline = results["policy1_window"][0]["baseline_duration"]
        lc_frac = results["lc_fraction"]
        label_suffix = f"$\\tau$={lc_thresh} ({lc_frac:.0%} LC)"

        slowdown_p1 = [r["total_duration"] / baseline for r in results["policy1_window"]]
        slowdown_p2 = [r["total_duration"] / baseline for r in results["policy2_consecutive"]]

        axes[0].plot(T_values, slowdown_p1, "o-", markersize=4, label=label_suffix)
        axes[1].plot(T_values, slowdown_p2, "s-", markersize=4, label=label_suffix)

    for ax, title in zip(axes, ["Policy 1 (window-based)", "Policy 2 (consecutive)"]):
        ax.axhline(y=1.0, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("Threshold $T$")
        ax.set_ylabel("Slowdown factor (×)")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_title(title)
        ax.legend(fontsize=8)

    fig.suptitle(f"LC Threshold Sensitivity — {dataset_label}", fontsize=13, y=1.02)
    plt.tight_layout()
    path = os.path.join(figures_dir, f"lc_threshold_sensitivity_{dataset_key}.pdf")
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.savefig(path.replace(".pdf", ".png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def main():
    args = parse_args()
    start_time = time.time()

    # Output directories
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = os.path.join(
            os.path.dirname(__file__), "results", f"throttling_{timestamp}"
        )
    figures_dir = os.path.join(output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    print("=" * 70)
    print("  BAM THROTTLING DEFENSE SIMULATION")
    print("=" * 70)
    print(f"  Datasets:       {args.datasets}")
    print(f"  LC threshold:   {args.lc_threshold}")
    print(f"  Pause duration: {args.pause_duration}s")
    print(f"  Window size:    {args.window_size}s")
    print(f"  T values:       {args.T_values or DEFAULT_T_VALUES}")
    print(f"  M values:       {args.M_values}")
    print(f"  Output dir:     {output_dir}")
    print(f"  Max generations: {args.max_generations or 'all'}")
    print("=" * 70)

    # Save experiment config
    config = vars(args).copy()
    config["timestamp"] = timestamp
    config["T_values_used"] = args.T_values or DEFAULT_T_VALUES
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Run each dataset
    all_results = {}
    all_stats = {}

    for dataset_key in args.datasets:
        cfg = DATASET_CONFIGS[dataset_key]
        if not os.path.isdir(cfg["data_dir"]):
            print(f"\n[SKIP] {dataset_key}: data directory not found ({cfg['data_dir']})")
            continue

        data = run_single_dataset(dataset_key, args, output_dir, figures_dir)
        all_results[dataset_key] = data
        all_stats[dataset_key] = data["stats"]

    # Multi-dataset comparison (if >1 dataset)
    if len(all_results) > 1:
        print("\nGenerating multi-dataset comparison...")
        plot_multi_dataset_comparison(
            all_results,
            os.path.join(figures_dir, "throttling_comparison.pdf"),
        )

    # LaTeX table
    if all_stats:
        table = generate_latex_table(all_stats)
        table_path = os.path.join(output_dir, "throttling_table.tex")
        with open(table_path, "w") as f:
            f.write(table)
        print(f"\nSaved LaTeX table: {table_path}")

    # LC threshold sensitivity (if requested)
    if args.lc_thresholds_sweep:
        for dataset_key in args.datasets:
            cfg = DATASET_CONFIGS[dataset_key]
            if os.path.isdir(cfg["data_dir"]):
                run_lc_threshold_sensitivity(
                    dataset_key, args.lc_thresholds_sweep, args, figures_dir
                )

    elapsed = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"  DONE in {elapsed:.1f}s")
    print(f"  Output: {output_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
