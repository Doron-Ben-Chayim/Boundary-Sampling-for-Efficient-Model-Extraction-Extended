#!/usr/bin/env python3
"""
Analysis Module for Throttling Defense Experiment

Extracts paper-ready statistics, generates LaTeX-ready text snippets,
and produces summary tables from simulation results.
"""

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np


def compute_summary_stats(
    results: Dict[str, Any],
    dataset_label: str,
) -> Dict[str, Any]:
    """Compute paper-ready summary statistics from simulation results.

    Args:
        results: Output from simulation.run_sweep().
        dataset_label: Human-readable dataset name.

    Returns:
        Dict with all computed statistics.
    """
    baseline = results["policy1_window"][0]["baseline_duration"]
    T_values = results["T_values"]
    lc_fraction = results["lc_fraction"]

    stats = {
        "dataset": dataset_label,
        "total_queries": results["total_queries"],
        "lc_fraction": lc_fraction,
        "lc_threshold": results["lc_threshold"],
        "baseline_duration_seconds": baseline,
        "baseline_duration_minutes": baseline / 60.0,
    }

    # Policy 1 stats
    p1 = results["policy1_window"]
    stats["policy1"] = {}
    for r in p1:
        T = r["T"]
        slowdown = r["total_duration"] / baseline
        stats["policy1"][T] = {
            "duration_seconds": r["total_duration"],
            "duration_minutes": r["total_duration"] / 60.0,
            "delay_seconds": r["total_delay"],
            "num_pauses": r["num_pauses"],
            "slowdown_factor": slowdown,
        }

    # Policy 2 stats
    p2 = results["policy2_consecutive"]
    stats["policy2"] = {}
    for r in p2:
        T = r["T"]
        slowdown = r["total_duration"] / baseline
        stats["policy2"][T] = {
            "duration_seconds": r["total_duration"],
            "duration_minutes": r["total_duration"] / 60.0,
            "delay_seconds": r["total_delay"],
            "num_pauses": r["num_pauses"],
            "slowdown_factor": slowdown,
        }

    # Evasion stats
    p1e = results["policy1_evasion"]
    stats["policy1_evasion"] = {}
    for r in p1e:
        T = r["T"]
        stats["policy1_evasion"][T] = {
            "duration_seconds": r["total_duration"],
            "dummy_queries": r["dummy_queries_injected"],
            "slowdown_factor": r["total_duration"] / baseline,
        }

    # Multi-account stats
    stats["policy2_multi_account"] = {}
    for M_key, ma_results in results["policy2_multi_account"].items():
        M_val = int(M_key.replace("policy2_M", ""))
        stats["policy2_multi_account"][M_val] = {}
        for r in ma_results:
            T = r["T"]
            stats["policy2_multi_account"][M_val][T] = {
                "duration_seconds": r["total_duration"],
                "slowdown_factor": r["total_duration"] / baseline,
                "num_pauses": r["num_pauses"],
            }

    # Key narrative stats (for paper text)
    # Find the strictest T that's reasonable (T=5 as per plan)
    narrative_T_values = [T for T in [5, 10, 50] if T in stats["policy1"]]
    stats["narrative"] = {}
    for T in narrative_T_values:
        p1_data = stats["policy1"][T]
        p2_data = stats["policy2"][T]
        stats["narrative"][T] = {
            "policy1_slowdown": p1_data["slowdown_factor"],
            "policy1_duration_min": p1_data["duration_minutes"],
            "policy2_slowdown": p2_data["slowdown_factor"],
            "policy2_duration_min": p2_data["duration_minutes"],
        }
        # Add evasion comparison
        if T in stats["policy1_evasion"]:
            stats["narrative"][T]["policy1_evasion_slowdown"] = (
                stats["policy1_evasion"][T]["slowdown_factor"]
            )
        for M in stats["policy2_multi_account"]:
            if T in stats["policy2_multi_account"][M]:
                stats["narrative"][T][f"policy2_M{M}_slowdown"] = (
                    stats["policy2_multi_account"][M][T]["slowdown_factor"]
                )

    # Max slowdown across all T values
    max_p1_slowdown = max(s["slowdown_factor"] for s in stats["policy1"].values())
    max_p2_slowdown = max(s["slowdown_factor"] for s in stats["policy2"].values())
    max_p1_T = max(stats["policy1"].items(), key=lambda x: x[1]["slowdown_factor"])[0]
    max_p2_T = max(stats["policy2"].items(), key=lambda x: x[1]["slowdown_factor"])[0]

    stats["max_slowdown"] = {
        "policy1": {"factor": max_p1_slowdown, "T": max_p1_T},
        "policy2": {"factor": max_p2_slowdown, "T": max_p2_T},
    }

    # General rate limiting stats
    if "general_rate_limit" in results and results["general_rate_limit"]:
        stats["general_rate_limit"] = {}
        for r in results["general_rate_limit"]:
            tps = r["max_tps"]
            stats["general_rate_limit"][tps] = {
                "duration_seconds": r["total_duration"],
                "duration_minutes": r["total_duration"] / 60.0,
                "duration_hours": r["total_duration"] / 3600.0,
                "slowdown_factor": r["total_duration"] / baseline,
            }

    return stats


def generate_paper_text(stats: Dict[str, Any]) -> str:
    """Generate a draft paragraph for the paper based on stats.

    Returns a filled-in version of the LaTeX template from the plan.
    """
    baseline_min = stats["baseline_duration_minutes"]
    dataset = stats["dataset"]
    lc_frac = stats["lc_fraction"]

    lines = []
    lines.append(f"% === Auto-generated statistics for {dataset} ===")
    lines.append(f"% Baseline attack duration: {baseline_min:.1f} minutes")
    lines.append(f"% LC fraction (conf < {stats['lc_threshold']}): {lc_frac:.1%}")
    lines.append(f"% Total queries: {stats['total_queries']:,}")
    lines.append("")

    # Key stats for different T values
    for T in sorted(stats["narrative"].keys()):
        n = stats["narrative"][T]
        lines.append(f"% T={T}:")
        lines.append(f"%   Policy 1 slowdown: {n['policy1_slowdown']:.1f}x "
                      f"({n['policy1_duration_min']:.1f} min)")
        lines.append(f"%   Policy 2 slowdown: {n['policy2_slowdown']:.1f}x "
                      f"({n['policy2_duration_min']:.1f} min)")
        if "policy1_evasion_slowdown" in n:
            lines.append(f"%   Policy 1 + evasion: {n['policy1_evasion_slowdown']:.1f}x")
        for key, val in n.items():
            if key.startswith("policy2_M"):
                M = key.replace("policy2_", "").replace("_slowdown", "")
                lines.append(f"%   Policy 2 + {M} accounts: {val:.1f}x")
        lines.append("")

    # Max slowdowns
    ms = stats["max_slowdown"]
    lines.append(f"% Maximum slowdown:")
    lines.append(f"%   Policy 1: {ms['policy1']['factor']:.1f}x at T={ms['policy1']['T']}")
    lines.append(f"%   Policy 2: {ms['policy2']['factor']:.1f}x at T={ms['policy2']['T']}")

    return "\n".join(lines)


def generate_latex_table(
    all_stats: Dict[str, Dict[str, Any]],
    T_values_to_show: Optional[List[int]] = None,
) -> str:
    """Generate a LaTeX table summarizing throttling results across datasets.

    Args:
        all_stats: Dict mapping dataset_key → stats dict.
        T_values_to_show: Which T values to include in the table.

    Returns:
        LaTeX table string.
    """
    if T_values_to_show is None:
        T_values_to_show = [5, 10, 50, 100, 500, 1000, 5000]

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Effect of LC-aware throttling on BAM attack duration. "
                 r"Slowdown factor shown as $\times$ baseline.}")
    lines.append(r"\label{tab:throttling}")

    # Columns: T | P1 slowdown | P2 slowdown | P1+evasion | P2+5accts
    n_cols = 5
    lines.append(r"\begin{tabular}{r" + "c" * (n_cols - 1) + "}")
    lines.append(r"\toprule")
    lines.append(r"$T$ & Policy 1 & Policy 2 & P1+Evasion & P2+5 Accts \\")
    lines.append(r"\midrule")

    for ds_key, stats in all_stats.items():
        lines.append(r"\multicolumn{" + str(n_cols) + r"}{l}{\textbf{" + stats["dataset"] + r"}} \\")
        for T in T_values_to_show:
            p1 = stats["policy1"].get(T, {}).get("slowdown_factor", None)
            p2 = stats["policy2"].get(T, {}).get("slowdown_factor", None)
            p1e = stats["policy1_evasion"].get(T, {}).get("slowdown_factor", None)
            p2m5 = stats.get("policy2_multi_account", {}).get(5, {}).get(T, {}).get("slowdown_factor", None)

            def fmt(x):
                if x is None:
                    return "---"
                if x < 1.05:
                    return r"$1.0\times$"
                return f"${x:.1f}\\times$"

            lines.append(f"  {T} & {fmt(p1)} & {fmt(p2)} & {fmt(p1e)} & {fmt(p2m5)} \\\\")
        lines.append(r"\midrule")

    # Remove last \midrule, replace with \bottomrule
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def print_summary(stats: Dict[str, Any]) -> None:
    """Print a human-readable summary to stdout."""
    print(f"\n{'='*70}")
    print(f"  THROTTLING DEFENSE SUMMARY: {stats['dataset']}")
    print(f"{'='*70}")
    print(f"  Baseline duration:  {stats['baseline_duration_minutes']:.2f} min "
          f"({stats['baseline_duration_seconds']:.1f}s)")
    print(f"  Total queries:      {stats['total_queries']:,}")
    print(f"  LC fraction:        {stats['lc_fraction']:.1%} "
          f"(threshold = {stats['lc_threshold']})")
    print()

    print("  Policy 1 (window-based):")
    print(f"  {'T':>6} | {'Duration':>12} | {'Delay':>10} | {'Pauses':>8} | {'Slowdown':>10}")
    print(f"  {'-'*6}-+-{'-'*12}-+-{'-'*10}-+-{'-'*8}-+-{'-'*10}")
    for T in sorted(stats["policy1"].keys()):
        d = stats["policy1"][T]
        print(f"  {T:>6} | {d['duration_minutes']:>10.1f}m | {d['delay_seconds']:>8.0f}s | "
              f"{d['num_pauses']:>8} | {d['slowdown_factor']:>9.1f}x")

    print()
    print("  Policy 2 (consecutive):")
    print(f"  {'T':>6} | {'Duration':>12} | {'Delay':>10} | {'Pauses':>8} | {'Slowdown':>10}")
    print(f"  {'-'*6}-+-{'-'*12}-+-{'-'*10}-+-{'-'*8}-+-{'-'*10}")
    for T in sorted(stats["policy2"].keys()):
        d = stats["policy2"][T]
        print(f"  {T:>6} | {d['duration_minutes']:>10.1f}m | {d['delay_seconds']:>8.0f}s | "
              f"{d['num_pauses']:>8} | {d['slowdown_factor']:>9.1f}x")

    print()
    print("  Evasion effectiveness:")
    print(f"  {'T':>6} | {'P1+Evasion':>12} | {'P2+2accts':>12} | {'P2+5accts':>12} | {'P2+10accts':>12}")
    print(f"  {'-'*6}-+-{'-'*12}-+-{'-'*12}-+-{'-'*12}-+-{'-'*12}")
    for T in sorted(stats["policy1_evasion"].keys()):
        p1e = stats["policy1_evasion"][T]["slowdown_factor"]
        p2m2 = stats["policy2_multi_account"].get(2, {}).get(T, {}).get("slowdown_factor", None)
        p2m5 = stats["policy2_multi_account"].get(5, {}).get(T, {}).get("slowdown_factor", None)
        p2m10 = stats["policy2_multi_account"].get(10, {}).get(T, {}).get("slowdown_factor", None)
        def fmt(x):
            return f"{x:.1f}x" if x is not None else "---"
        print(f"  {T:>6} | {fmt(p1e):>12} | {fmt(p2m2):>12} | {fmt(p2m5):>12} | {fmt(p2m10):>12}")

    ms = stats["max_slowdown"]
    print()
    print(f"  Maximum slowdown:")
    print(f"    Policy 1: {ms['policy1']['factor']:.1f}x at T={ms['policy1']['T']}")
    print(f"    Policy 2: {ms['policy2']['factor']:.1f}x at T={ms['policy2']['T']}")

    if "general_rate_limit" in stats:
        print()
        print("  General rate limiting (volume-based, all queries):")
        print(f"  {'TPS':>8} | {'Duration':>12} | {'Slowdown':>10}")
        print(f"  {'-'*8}-+-{'-'*12}-+-{'-'*10}")
        for tps in sorted(stats["general_rate_limit"].keys()):
            d = stats["general_rate_limit"][tps]
            if d["duration_hours"] >= 1:
                dur_str = f"{d['duration_hours']:.1f}h"
            else:
                dur_str = f"{d['duration_minutes']:.1f}m"
            print(f"  {tps:>8} | {dur_str:>12} | {d['slowdown_factor']:>9.1f}x")
        # Highlight real-world services with multi-account
        print()
        print("  Real-world MLaaS equivalents (1 / 5 / 10 accounts):")
        total_q = stats["total_queries"]
        baseline_s = stats["baseline_duration_seconds"]
        for name, tps in [("Amazon Rekognition (default)", 5),
                          ("Google Cloud Vision", 30),
                          ("Amazon Rekognition (max)", 50)]:
            parts = []
            for M in [1, 5, 10]:
                dur_h = (total_q / (tps * M)) / 3600
                slowdown = (total_q / (tps * M)) / baseline_s
                if dur_h >= 1:
                    parts.append("{:.1f}h ({:.0f}×)".format(dur_h, slowdown))
                else:
                    parts.append("{:.0f}m ({:.1f}×)".format(dur_h * 60, slowdown))
            print("    {} ({} TPS): {}".format(name, tps, " / ".join(parts)))

    print(f"{'='*70}\n")


def save_results(
    results: Dict[str, Any],
    stats: Dict[str, Any],
    output_dir: str,
    dataset_key: str,
) -> None:
    """Save results and stats as JSON."""
    os.makedirs(output_dir, exist_ok=True)

    # Save raw results (convert numpy types for JSON serialization)
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    results_path = os.path.join(output_dir, f"results_{dataset_key}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=convert)
    print(f"  Saved results: {results_path}")

    stats_path = os.path.join(output_dir, f"stats_{dataset_key}.json")
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2, default=convert)
    print(f"  Saved stats: {stats_path}")

    # Save paper text
    paper_text = generate_paper_text(stats)
    text_path = os.path.join(output_dir, f"paper_stats_{dataset_key}.tex")
    with open(text_path, "w") as f:
        f.write(paper_text)
    print(f"  Saved paper stats: {text_path}")
