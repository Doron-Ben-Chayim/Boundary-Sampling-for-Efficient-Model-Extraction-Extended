#!/usr/bin/env python3
"""
Publication-Quality Plotting for Throttling Defense Experiment

Generates figures for the BAM paper revision showing the effect of LC-aware
throttling on attack duration, including evasion strategy comparisons.
"""

import os
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


# ── Plot style consistent with BAM paper ─────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
})

# Color scheme
COLORS = {
    "policy1": "#2196F3",       # blue
    "policy2": "#F44336",       # red
    "policy1_evasion": "#4CAF50",  # green
    "policy2_M2": "#FF9800",    # orange
    "policy2_M5": "#9C27B0",    # purple
    "policy2_M10": "#00BCD4",   # cyan
    "baseline": "#757575",      # gray
}

MARKERS = {
    "policy1": "o",
    "policy2": "s",
    "policy1_evasion": "^",
    "policy2_M2": "D",
    "policy2_M5": "v",
    "policy2_M10": "p",
}


def format_duration(seconds: float) -> str:
    """Format seconds as human-readable duration."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{seconds / 60:.1f}min"
    else:
        return f"{seconds / 3600:.1f}h"


def plot_main_figure(
    results: Dict[str, Any],
    dataset_label: str,
    output_path: str,
    show_evasion: bool = True,
) -> None:
    """Generate the main throttling defense figure (Figure for the paper).

    Shows attack duration vs. throttling threshold T, with curves for:
      - Policy 1 (window-based)
      - Policy 2 (consecutive)
      - Baseline (no throttling, horizontal line)
      - Optionally: evasion variants

    Args:
        results: Output from simulation.run_sweep().
        dataset_label: Human-readable dataset name for the title.
        output_path: Where to save the figure.
        show_evasion: Whether to include evasion curves.
    """
    T_values = results["T_values"]
    baseline = results["policy1_window"][0]["baseline_duration"]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Baseline
    ax.axhline(
        y=baseline, color=COLORS["baseline"], linestyle="--", linewidth=1.5,
        label=f"No throttling ({format_duration(baseline)})", zorder=1,
    )

    # Policy 1: Window-based
    durations_p1 = [r["total_duration"] for r in results["policy1_window"]]
    ax.plot(
        T_values, durations_p1, marker=MARKERS["policy1"], color=COLORS["policy1"],
        linewidth=2, markersize=5, label="Policy 1 (window-based)", zorder=3,
    )

    # Policy 2: Consecutive
    durations_p2 = [r["total_duration"] for r in results["policy2_consecutive"]]
    ax.plot(
        T_values, durations_p2, marker=MARKERS["policy2"], color=COLORS["policy2"],
        linewidth=2, markersize=5, label="Policy 2 (consecutive)", zorder=3,
    )

    if show_evasion:
        # Policy 1 + Evasion
        durations_p1e = [r["total_duration"] for r in results["policy1_evasion"]]
        ax.plot(
            T_values, durations_p1e, marker=MARKERS["policy1_evasion"],
            color=COLORS["policy1_evasion"], linewidth=2, markersize=5,
            linestyle="--", label="Policy 1 + evasion (interleaving)", zorder=3,
        )

        # Policy 2 + Multi-Account (M=5 as representative)
        for M_key in sorted(results["policy2_multi_account"].keys()):
            M_results = results["policy2_multi_account"][M_key]
            M_val = int(M_key.replace("policy2_M", ""))
            durations_ma = [r["total_duration"] for r in M_results]
            color_key = f"policy2_M{M_val}" if f"policy2_M{M_val}" in COLORS else "policy2_M2"
            marker_key = f"policy2_M{M_val}" if f"policy2_M{M_val}" in MARKERS else "policy2_M2"
            ax.plot(
                T_values, durations_ma,
                marker=MARKERS.get(marker_key, "x"),
                color=COLORS.get(color_key, "#888888"),
                linewidth=1.5, markersize=4, linestyle=":",
                label=f"Policy 2 + {M_val} accounts", zorder=2,
            )

    ax.set_xlabel("Throttling threshold $T$ (lower = stricter)")
    ax.set_ylabel("Total attack duration (seconds)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()

    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_title(f"LC-Aware Throttling Defense — {dataset_label}")

    # Format y-axis with human-readable durations
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, p: format_duration(x)
    ))

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path)
    plt.savefig(output_path.replace(".pdf", ".png"))
    plt.close()
    print(f"  Saved figure: {output_path}")


def plot_slowdown_factor(
    results: Dict[str, Any],
    dataset_label: str,
    output_path: str,
) -> None:
    """Plot the slowdown factor (throttled_time / baseline_time) vs T.

    This clearly shows the multiplicative overhead of throttling.
    """
    T_values = results["T_values"]
    baseline = results["policy1_window"][0]["baseline_duration"]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    # Baseline
    ax.axhline(y=1.0, color=COLORS["baseline"], linestyle="--", linewidth=1.5,
               label="No throttling (1×)", zorder=1)

    # Policy 1
    slowdown_p1 = [r["total_duration"] / baseline for r in results["policy1_window"]]
    ax.plot(T_values, slowdown_p1, marker=MARKERS["policy1"], color=COLORS["policy1"],
            linewidth=2, markersize=5, label="Policy 1 (window-based)", zorder=3)

    # Policy 2
    slowdown_p2 = [r["total_duration"] / baseline for r in results["policy2_consecutive"]]
    ax.plot(T_values, slowdown_p2, marker=MARKERS["policy2"], color=COLORS["policy2"],
            linewidth=2, markersize=5, label="Policy 2 (consecutive)", zorder=3)

    # Evasion variants
    slowdown_p1e = [r["total_duration"] / baseline for r in results["policy1_evasion"]]
    ax.plot(T_values, slowdown_p1e, marker=MARKERS["policy1_evasion"],
            color=COLORS["policy1_evasion"], linewidth=2, markersize=5,
            linestyle="--", label="Policy 1 + evasion", zorder=3)

    for M_key in sorted(results["policy2_multi_account"].keys()):
        M_results = results["policy2_multi_account"][M_key]
        M_val = int(M_key.replace("policy2_M", ""))
        slowdown_ma = [r["total_duration"] / baseline for r in M_results]
        color_key = f"policy2_M{M_val}" if f"policy2_M{M_val}" in COLORS else "policy2_M2"
        marker_key = f"policy2_M{M_val}" if f"policy2_M{M_val}" in MARKERS else "policy2_M2"
        ax.plot(T_values, slowdown_ma,
                marker=MARKERS.get(marker_key, "x"),
                color=COLORS.get(color_key, "#888888"),
                linewidth=1.5, markersize=4, linestyle=":",
                label=f"Policy 2 + {M_val} accounts", zorder=2)

    ax.set_xlabel("Throttling threshold $T$ (lower = stricter)")
    ax.set_ylabel("Slowdown factor (×)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()

    ax.legend(loc="upper right", framealpha=0.9)
    ax.set_title(f"Throttling Slowdown Factor — {dataset_label}")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path)
    plt.savefig(output_path.replace(".pdf", ".png"))
    plt.close()
    print(f"  Saved figure: {output_path}")


def plot_confidence_distribution(
    confidences: np.ndarray,
    generation_ids: np.ndarray,
    dataset_label: str,
    output_path: str,
    lc_threshold: float = 0.5,
    num_classes: int = 10,
) -> None:
    """Plot the distribution of max confidence values across generations.

    Shows why LC-aware throttling is imperfect: BAM naturally produces a mix
    of confidence levels, and the LC fraction changes over generations.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # (a) Overall histogram
    ax = axes[0]
    ax.hist(confidences, bins=100, color="#2196F3", alpha=0.7, edgecolor="white",
            linewidth=0.3)
    ax.axvline(x=lc_threshold, color="red", linestyle="--", linewidth=1.5,
               label=f"LC threshold = {lc_threshold}")
    random_baseline = 1.0 / num_classes
    ax.axvline(x=random_baseline, color="orange", linestyle=":", linewidth=1.5,
               label=f"Random = 1/{num_classes} = {random_baseline:.2f}")
    lc_frac = np.mean(confidences < lc_threshold)
    ax.set_xlabel("Max softmax confidence")
    ax.set_ylabel("Count")
    ax.set_title(f"Overall Distribution\n(LC fraction: {lc_frac:.1%})")
    ax.legend(fontsize=8)

    # (b) LC fraction per generation
    ax = axes[1]
    unique_gens = np.unique(generation_ids)
    lc_per_gen = []
    for g in unique_gens:
        mask = generation_ids == g
        lc_per_gen.append(np.mean(confidences[mask] < lc_threshold))
    ax.plot(unique_gens, lc_per_gen, "o-", color="#F44336", markersize=3, linewidth=1)
    ax.axhline(y=np.mean(lc_per_gen), color="gray", linestyle="--", linewidth=1,
               label=f"Mean: {np.mean(lc_per_gen):.1%}")
    ax.set_xlabel("Generation")
    ax.set_ylabel("LC fraction (conf < {:.1f})".format(lc_threshold))
    ax.set_title("LC Fraction per Generation")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)

    # (c) Mean confidence per generation
    ax = axes[2]
    mean_per_gen = []
    for g in unique_gens:
        mask = generation_ids == g
        mean_per_gen.append(np.mean(confidences[mask]))
    ax.plot(unique_gens, mean_per_gen, "s-", color="#4CAF50", markersize=3, linewidth=1)
    ax.axhline(y=lc_threshold, color="red", linestyle="--", linewidth=1,
               label=f"LC threshold = {lc_threshold}")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Mean max confidence")
    ax.set_title("Mean Confidence per Generation")
    ax.legend(fontsize=8)

    fig.suptitle(f"Query Confidence Analysis — {dataset_label}", fontsize=13, y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path)
    plt.savefig(output_path.replace(".pdf", ".png"))
    plt.close()
    print(f"  Saved figure: {output_path}")


def plot_multi_dataset_comparison(
    all_results: Dict[str, Dict[str, Any]],
    output_path: str,
) -> None:
    """Plot a comparison of throttling effects across multiple datasets.

    One subplot per dataset, showing Policy 1 and Policy 2 slowdown factors.
    """
    n_datasets = len(all_results)
    fig, axes = plt.subplots(1, n_datasets, figsize=(5 * n_datasets, 4.5), sharey=True)
    if n_datasets == 1:
        axes = [axes]

    for ax, (dataset_key, data) in zip(axes, all_results.items()):
        results = data["results"]
        label = data["label"]
        T_values = results["T_values"]
        baseline = results["policy1_window"][0]["baseline_duration"]

        ax.axhline(y=1.0, color=COLORS["baseline"], linestyle="--",
                   linewidth=1.5, label="No throttling")

        slowdown_p1 = [r["total_duration"] / baseline for r in results["policy1_window"]]
        ax.plot(T_values, slowdown_p1, marker="o", color=COLORS["policy1"],
                linewidth=2, markersize=5, label="Policy 1")

        slowdown_p2 = [r["total_duration"] / baseline for r in results["policy2_consecutive"]]
        ax.plot(T_values, slowdown_p2, marker="s", color=COLORS["policy2"],
                linewidth=2, markersize=5, label="Policy 2")

        ax.set_xlabel("Threshold $T$")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_xaxis()
        ax.set_title(label)
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Slowdown factor (×)")
    fig.suptitle("LC-Aware Throttling Across Datasets", fontsize=13, y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path)
    plt.savefig(output_path.replace(".pdf", ".png"))
    plt.close()
    print(f"  Saved figure: {output_path}")


def plot_pause_count(
    results: Dict[str, Any],
    dataset_label: str,
    output_path: str,
) -> None:
    """Plot the number of throttle pauses triggered vs T."""
    T_values = results["T_values"]

    fig, ax = plt.subplots(figsize=(7, 4.5))

    pauses_p1 = [r["num_pauses"] for r in results["policy1_window"]]
    ax.plot(T_values, pauses_p1, marker="o", color=COLORS["policy1"],
            linewidth=2, markersize=5, label="Policy 1 (window-based)")

    pauses_p2 = [r["num_pauses"] for r in results["policy2_consecutive"]]
    ax.plot(T_values, pauses_p2, marker="s", color=COLORS["policy2"],
            linewidth=2, markersize=5, label="Policy 2 (consecutive)")

    ax.set_xlabel("Throttling threshold $T$ (lower = stricter)")
    ax.set_ylabel("Number of pauses triggered")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.invert_xaxis()
    ax.legend()
    ax.set_title(f"Throttle Pauses Triggered — {dataset_label}")

    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path)
    plt.savefig(output_path.replace(".pdf", ".png"))
    plt.close()
    print(f"  Saved figure: {output_path}")


def plot_general_rate_limit(
    results: Dict[str, Any],
    dataset_label: str,
    output_path: str,
) -> None:
    """Plot attack duration under general (volume-based) API rate limits.

    Shows how long the attack takes when the API enforces a maximum
    transactions-per-second (TPS) cap, regardless of query content.
    Marks real-world MLaaS rate limits (Amazon, Google, Azure) on the plot.
    """
    if "general_rate_limit" not in results or not results["general_rate_limit"]:
        return

    rl_results = results["general_rate_limit"]
    tps_values = [r["max_tps"] for r in rl_results]
    durations = [r["total_duration"] for r in rl_results]
    baseline = rl_results[0]["baseline_duration"]
    total_queries = rl_results[0]["total_queries"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # ── Panel (a): Absolute duration ──
    ax = ax1
    ax.axhline(y=baseline, color=COLORS["baseline"], linestyle="--", linewidth=1.5,
               label="No rate limit ({})".format(format_duration(baseline)))
    ax.plot(tps_values, durations, "o-", color="#E91E63", linewidth=2.5,
            markersize=6, label="1 account", zorder=3)

    # Multi-account curves
    ma_colors = {2: "#FF9800", 5: "#9C27B0", 10: "#00BCD4"}
    ma_markers = {2: "D", 5: "v", 10: "p"}
    if "general_rate_limit_multi_account" in results:
        for M_key in sorted(results["general_rate_limit_multi_account"].keys()):
            M_results = results["general_rate_limit_multi_account"][M_key]
            M_val = int(M_key.replace("general_rl_M", ""))
            ma_durations = [r["total_duration"] for r in M_results]
            ax.plot(tps_values, ma_durations,
                    marker=ma_markers.get(M_val, "x"),
                    color=ma_colors.get(M_val, "#888888"),
                    linewidth=1.5, markersize=4, linestyle="--",
                    label="{} accounts".format(M_val), zorder=3)

    # Mark real MLaaS services
    mlaas_markers = [
        (5, "Rekognition\n(5 TPS)", "#888888"),
        (30, "Cloud Vision\n(30 TPS)", "#888888"),
        (50, "Rekognition max\n(50 TPS)", "#888888"),
    ]
    for tps, name, color in mlaas_markers:
        ax.axvline(x=tps, color=color, linestyle=":", linewidth=1, alpha=0.5)

    ax.set_xlabel("API rate limit per account (queries per second)")
    ax.set_ylabel("Total attack duration")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(
        lambda x, p: format_duration(x)))
    ax.set_title("(a) Attack duration vs rate limit")
    ax.legend(loc="upper right", fontsize=8)

    # ── Panel (b): Slowdown factor ──
    ax = ax2
    slowdowns = [d / baseline for d in durations]
    ax.axhline(y=1.0, color=COLORS["baseline"], linestyle="--", linewidth=1.5,
               label="No rate limit (1×)")
    ax.plot(tps_values, slowdowns, "s-", color="#E91E63", linewidth=2.5,
            markersize=6, label="1 account", zorder=3)

    # Multi-account slowdowns
    if "general_rate_limit_multi_account" in results:
        for M_key in sorted(results["general_rate_limit_multi_account"].keys()):
            M_results = results["general_rate_limit_multi_account"][M_key]
            M_val = int(M_key.replace("general_rl_M", ""))
            ma_slowdowns = [r["total_duration"] / baseline for r in M_results]
            ax.plot(tps_values, ma_slowdowns,
                    marker=ma_markers.get(M_val, "x"),
                    color=ma_colors.get(M_val, "#888888"),
                    linewidth=1.5, markersize=4, linestyle="--",
                    label="{} accounts".format(M_val), zorder=3)

    for tps, name, color in mlaas_markers:
        ax.axvline(x=tps, color=color, linestyle=":", linewidth=1, alpha=0.5)

    ax.set_xlabel("API rate limit per account (queries per second)")
    ax.set_ylabel("Slowdown factor (×)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("(b) Slowdown factor vs rate limit")
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("General Rate Limiting (Volume-Based) — {} ({:,} queries)".format(
        dataset_label, total_queries), fontsize=12, y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    plt.savefig(output_path)
    plt.savefig(output_path.replace(".pdf", ".png"))
    plt.close()
    print(f"  Saved figure: {output_path}")
