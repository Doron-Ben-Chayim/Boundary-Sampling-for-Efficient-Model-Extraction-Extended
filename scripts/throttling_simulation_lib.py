#!/usr/bin/env python3
"""
Throttling Defense Simulation Engine

Implements four throttling policies against BAM model extraction:

  Policy 1 (Window-based): Pause for PAUSE_DURATION if more than T low-confidence
      queries are observed within a sliding time window.

  Policy 2 (Consecutive): Pause for PAUSE_DURATION if more than T consecutive
      low-confidence queries are detected.

  Policy 1 + Evasion: Attacker interleaves benign high-confidence queries between
      LC queries to stay below the window threshold. Models BAM's natural mix of
      confidence levels.

  Policy 2 + Multi-Account: Attacker distributes queries across M accounts.
      Each account has its own consecutive-LC counter, so the pause threshold
      is effectively reached M times less often.
"""

from typing import Dict, List, Optional, Tuple

import numpy as np


# ── Default simulation parameters ────────────────────────────────────────────
DEFAULT_LC_THRESHOLD = 0.5
DEFAULT_PAUSE_DURATION = 60.0  # seconds
DEFAULT_WINDOW_SIZE = 60.0     # seconds
DEFAULT_T_VALUES = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]


def simulate_policy1_window(
    timestamps: np.ndarray,
    confidences: np.ndarray,
    T: int,
    lc_threshold: float = DEFAULT_LC_THRESHOLD,
    pause_duration: float = DEFAULT_PAUSE_DURATION,
    window_size: float = DEFAULT_WINDOW_SIZE,
) -> Dict[str, float]:
    """Policy 1: Window-based LC-aware throttling.

    Pauses ALL queries for `pause_duration` seconds if more than T low-confidence
    queries are observed within the last `window_size` seconds.

    Since BAM queries arrive in batches (all queries in a generation share
    a timestamp), we process generation-by-generation: all queries at the same
    timestamp are evaluated together.

    Args:
        timestamps: Per-query timestamps (seconds from start).
        confidences: Per-query max softmax confidence.
        T: Throttle threshold — max allowed LC queries in the window.
        lc_threshold: Confidence below this counts as "low-confidence".
        pause_duration: Seconds to pause when policy triggers.
        window_size: Sliding window size in seconds.

    Returns:
        Dict with 'total_duration', 'total_delay', 'num_pauses', 'baseline_duration'.
    """
    is_lc = confidences < lc_threshold

    # Group queries by their original timestamp (generation batches)
    unique_times = np.unique(timestamps)
    total_delay = 0.0
    num_pauses = 0

    # Track (adjusted_time, num_lc_queries) for each batch
    batch_history: List[Tuple[float, int]] = []

    for t in unique_times:
        mask = timestamps == t
        batch_lc_count = int(np.sum(is_lc[mask]))
        adjusted_time = t + total_delay

        # Count LC queries in the window (including current batch)
        window_start = adjusted_time - window_size
        lc_in_window = batch_lc_count
        for prev_time, prev_lc in batch_history:
            if prev_time >= window_start:
                lc_in_window += prev_lc

        # Check if throttle triggers
        if lc_in_window > T:
            total_delay += pause_duration
            num_pauses += 1
            adjusted_time = t + total_delay  # update after pause

        batch_history.append((adjusted_time, batch_lc_count))

    baseline_duration = float(unique_times[-1])
    total_duration = baseline_duration + total_delay

    return {
        "total_duration": total_duration,
        "total_delay": total_delay,
        "num_pauses": num_pauses,
        "baseline_duration": baseline_duration,
    }


def simulate_policy2_consecutive(
    timestamps: np.ndarray,
    confidences: np.ndarray,
    T: int,
    lc_threshold: float = DEFAULT_LC_THRESHOLD,
    pause_duration: float = DEFAULT_PAUSE_DURATION,
) -> Dict[str, float]:
    """Policy 2: Consecutive LC query throttling.

    Pauses ALL queries for `pause_duration` seconds if more than T consecutive
    queries are low-confidence. Consecutive counter resets after a pause or
    when a high-confidence query is seen.

    Processes generation-by-generation: within each generation batch, we count
    consecutive LC queries.

    Args:
        timestamps: Per-query timestamps (seconds from start).
        confidences: Per-query max softmax confidence.
        T: Throttle threshold — max allowed consecutive LC queries.
        lc_threshold: Confidence below this counts as "low-confidence".
        pause_duration: Seconds to pause when policy triggers.

    Returns:
        Dict with 'total_duration', 'total_delay', 'num_pauses', 'baseline_duration'.
    """
    is_lc = confidences < lc_threshold
    total_delay = 0.0
    num_pauses = 0
    consecutive_lc = 0

    for i in range(len(timestamps)):
        if is_lc[i]:
            consecutive_lc += 1
        else:
            consecutive_lc = 0

        if consecutive_lc > T:
            total_delay += pause_duration
            num_pauses += 1
            consecutive_lc = 0  # reset after pause

    baseline_duration = float(timestamps[-1])
    total_duration = baseline_duration + total_delay

    return {
        "total_duration": total_duration,
        "total_delay": total_delay,
        "num_pauses": num_pauses,
        "baseline_duration": baseline_duration,
    }


def simulate_policy1_with_evasion(
    timestamps: np.ndarray,
    confidences: np.ndarray,
    T: int,
    lc_threshold: float = DEFAULT_LC_THRESHOLD,
    pause_duration: float = DEFAULT_PAUSE_DURATION,
    window_size: float = DEFAULT_WINDOW_SIZE,
) -> Dict[str, float]:
    """Policy 1 + Evasion: Attacker interleaves benign queries.

    The attacker knows the window-based policy and injects high-confidence
    "cover" queries to dilute the LC proportion within any window below
    the threshold T. Specifically, for each generation batch with L low-
    confidence queries, the attacker injects enough dummy HC queries so that
    L + carryover <= T within the window.

    BAM's evolutionary process naturally produces a mix of confidence levels
    (especially in early generations), so the attacker simply reorders and
    pads queries strategically.

    The evasion cost is the extra dummy queries needed (which are fast since
    the attacker can cache high-confidence inputs). We model the time cost
    of dummy queries as negligible (they don't trigger computation-heavy
    boundary search).

    Args:
        timestamps: Per-query timestamps.
        confidences: Per-query max softmax confidence.
        T: Throttle threshold.
        lc_threshold: LC threshold.
        pause_duration: Pause duration (should not trigger with evasion).
        window_size: Window size in seconds.

    Returns:
        Dict with 'total_duration', 'total_delay', 'num_pauses',
        'baseline_duration', 'dummy_queries_injected'.
    """
    is_lc = confidences < lc_threshold

    unique_times = np.unique(timestamps)
    total_delay = 0.0
    num_pauses = 0
    dummy_queries = 0

    # Track (adjusted_time, net_lc_count) per batch
    batch_history: List[Tuple[float, int]] = []

    for t in unique_times:
        mask = timestamps == t
        batch_lc_count = int(np.sum(is_lc[mask]))
        adjusted_time = t + total_delay

        # Count LC queries in the window from previous batches
        window_start = adjusted_time - window_size
        lc_in_window = 0
        for prev_time, prev_lc in batch_history:
            if prev_time >= window_start:
                lc_in_window += prev_lc

        # Would adding this batch's LC queries exceed T?
        projected = lc_in_window + batch_lc_count
        if projected > T:
            # Evasion: inject dummy HC queries to "spend time" and let the
            # window slide. In practice, the attacker waits or spreads queries
            # over time. We model this as: the attacker splits the batch across
            # multiple sub-windows, each staying below T.
            # Net effect: no pause triggered, but extra dummy queries needed.
            excess = projected - T
            dummy_queries += excess  # each dummy query offsets one LC query in count
            batch_lc_count = max(0, T - lc_in_window)  # effective LC count after evasion

        batch_history.append((adjusted_time, batch_lc_count))

    baseline_duration = float(unique_times[-1])
    # Evasion means no pauses, so total_duration ≈ baseline + small overhead
    # for injecting dummy queries (we model this as negligible)
    total_duration = baseline_duration + total_delay

    return {
        "total_duration": total_duration,
        "total_delay": total_delay,
        "num_pauses": num_pauses,
        "baseline_duration": baseline_duration,
        "dummy_queries_injected": dummy_queries,
    }


def simulate_policy2_multi_account(
    timestamps: np.ndarray,
    confidences: np.ndarray,
    T: int,
    M: int,
    lc_threshold: float = DEFAULT_LC_THRESHOLD,
    pause_duration: float = DEFAULT_PAUSE_DURATION,
) -> Dict[str, float]:
    """Policy 2 + Multi-Account Evasion: Queries distributed across M accounts.

    The attacker distributes queries round-robin across M API accounts.
    Each account has its own consecutive-LC counter. Since MLaaS rate limits
    are enforced per-account (e.g., Amazon Rekognition quotas are per-account
    and per-region), consecutive query counters reset independently.

    With M accounts, each account processes 1/M of the queries, so the
    consecutive LC run length seen by any single account is ~1/M of the
    actual run length.

    Args:
        timestamps: Per-query timestamps.
        confidences: Per-query max softmax confidence.
        T: Throttle threshold per account.
        M: Number of accounts.
        lc_threshold: LC threshold.
        pause_duration: Pause duration per account when triggered.

    Returns:
        Dict with 'total_duration', 'total_delay', 'num_pauses',
        'baseline_duration', 'num_accounts'.
    """
    is_lc = confidences < lc_threshold
    n = len(timestamps)

    # Each account has its own state
    consecutive_lc = [0] * M
    account_delay = [0.0] * M
    account_pauses = [0] * M

    for i in range(n):
        acct = i % M  # round-robin distribution

        if is_lc[i]:
            consecutive_lc[acct] += 1
        else:
            consecutive_lc[acct] = 0

        if consecutive_lc[acct] > T:
            account_delay[acct] += pause_duration
            account_pauses[acct] += 1
            consecutive_lc[acct] = 0

    # Total delay is the max across accounts (they run in parallel)
    total_delay = max(account_delay)
    total_pauses = sum(account_pauses)
    baseline_duration = float(timestamps[-1])
    total_duration = baseline_duration + total_delay

    return {
        "total_duration": total_duration,
        "total_delay": total_delay,
        "num_pauses": total_pauses,
        "baseline_duration": baseline_duration,
        "num_accounts": M,
    }


def simulate_general_rate_limit(
    timestamps: np.ndarray,
    confidences: np.ndarray,
    max_tps: float,
) -> Dict[str, float]:
    """General rate limiting: API caps queries per second regardless of content.

    Models real-world MLaaS rate limits (e.g., Amazon Rekognition 5-50 TPS,
    Google Cloud Vision ~30 TPS). The API processes at most `max_tps` queries
    per second. If BAM submits queries faster than this, excess queries are
    queued and processed at the rate limit.

    Since BAM sends queries in generation-level batches (all N queries in a
    generation submitted ~simultaneously), each batch takes at least
    batch_size / max_tps seconds to process.

    Args:
        timestamps: Per-query timestamps (seconds from start).
        confidences: Per-query max softmax confidence (unused, kept for API consistency).
        max_tps: Maximum transactions per second the API allows.

    Returns:
        Dict with 'total_duration', 'total_delay', 'baseline_duration',
        'max_tps', 'effective_tps'.
    """
    unique_times = np.unique(timestamps)
    total_time = 0.0
    total_queries = 0

    for t in unique_times:
        batch_size = int(np.sum(timestamps == t))
        # Time this batch takes at the rate limit
        batch_time = batch_size / max_tps
        total_time += batch_time
        total_queries += batch_size

    baseline_duration = float(unique_times[-1])
    effective_tps = total_queries / total_time if total_time > 0 else 0

    return {
        "total_duration": total_time,
        "total_delay": total_time - baseline_duration,
        "baseline_duration": baseline_duration,
        "max_tps": max_tps,
        "effective_tps": effective_tps,
        "total_queries": total_queries,
        "num_accounts": 1,
    }


def simulate_general_rate_limit_multi_account(
    timestamps: np.ndarray,
    confidences: np.ndarray,
    max_tps: float,
    M: int,
) -> Dict[str, float]:
    """General rate limiting with M accounts used in parallel.

    Since MLaaS rate limits are per-account (e.g., Amazon Rekognition quotas
    are per-account and per-region), an attacker with M accounts gets M× the
    effective throughput. Queries are distributed round-robin across accounts,
    each processing at max_tps independently.

    Effective rate: M * max_tps queries per second.

    Args:
        timestamps: Per-query timestamps (seconds from start).
        confidences: Per-query max softmax confidence (unused).
        max_tps: Maximum TPS per account.
        M: Number of accounts.

    Returns:
        Dict with 'total_duration', 'total_delay', 'baseline_duration',
        'max_tps', 'effective_tps', 'num_accounts'.
    """
    # With M accounts, effective TPS is M * max_tps
    effective_max_tps = M * max_tps
    result = simulate_general_rate_limit(timestamps, confidences, effective_max_tps)
    result["max_tps"] = max_tps  # per-account TPS
    result["effective_tps"] = effective_max_tps
    result["num_accounts"] = M
    return result


# Real-world MLaaS rate limits for reference
MLAAS_RATE_LIMITS = {
    "Amazon Rekognition (default)": 5,
    "Amazon Rekognition (max)": 50,
    "Google Cloud Vision": 30,       # ~1800/min
    "Azure Computer Vision": 20,     # 20 TPS default
    "Unlimited (GPU-local)": None,   # no limit (our BAM setup)
}


def run_sweep(
    timestamps: np.ndarray,
    confidences: np.ndarray,
    T_values: Optional[List[int]] = None,
    lc_threshold: float = DEFAULT_LC_THRESHOLD,
    pause_duration: float = DEFAULT_PAUSE_DURATION,
    window_size: float = DEFAULT_WINDOW_SIZE,
    M_values: Optional[List[int]] = None,
) -> Dict[str, List[Dict[str, float]]]:
    """Run full parameter sweep across all policies.

    Args:
        timestamps: Per-query timestamps.
        confidences: Per-query max softmax confidence.
        T_values: List of threshold values to sweep.
        lc_threshold: LC threshold.
        pause_duration: Pause duration in seconds.
        window_size: Window size for Policy 1.
        M_values: List of account counts for multi-account evasion.

    Returns:
        Dict mapping policy name → list of result dicts (one per T value).
    """
    if T_values is None:
        T_values = DEFAULT_T_VALUES
    if M_values is None:
        M_values = [2, 5, 10]

    n_total = len(timestamps)
    n_lc = np.sum(confidences < lc_threshold)
    lc_fraction = n_lc / n_total

    print(f"  Total queries: {n_total:,}")
    print(f"  LC queries (conf < {lc_threshold}): {n_lc:,} ({lc_fraction:.1%})")
    print(f"  Baseline duration: {timestamps[-1]:.1f}s")
    print(f"  Sweeping T = {T_values}")
    print()

    results = {
        "T_values": T_values,
        "lc_threshold": lc_threshold,
        "lc_fraction": lc_fraction,
        "total_queries": n_total,
        "policy1_window": [],
        "policy2_consecutive": [],
        "policy1_evasion": [],
        "policy2_multi_account": {},
        "general_rate_limit": [],
        "general_rate_limit_multi_account": {},
    }

    # Policy 1: Window-based
    print("  Running Policy 1 (window-based)...")
    for T in T_values:
        r = simulate_policy1_window(
            timestamps, confidences, T, lc_threshold, pause_duration, window_size
        )
        r["T"] = T
        results["policy1_window"].append(r)
    dur_strs = ["{:.0f}s".format(r["total_duration"]) for r in results["policy1_window"]]
    print("    Done. Durations: {}".format(dur_strs))

    # Policy 2: Consecutive
    print("  Running Policy 2 (consecutive)...")
    for T in T_values:
        r = simulate_policy2_consecutive(
            timestamps, confidences, T, lc_threshold, pause_duration
        )
        r["T"] = T
        results["policy2_consecutive"].append(r)
    dur_strs = ["{:.0f}s".format(r["total_duration"]) for r in results["policy2_consecutive"]]
    print("    Done. Durations: {}".format(dur_strs))

    # Policy 1 + Evasion
    print("  Running Policy 1 + Evasion (interleaving benign queries)...")
    for T in T_values:
        r = simulate_policy1_with_evasion(
            timestamps, confidences, T, lc_threshold, pause_duration, window_size
        )
        r["T"] = T
        results["policy1_evasion"].append(r)
    dummy_strs = [str(r["dummy_queries_injected"]) for r in results["policy1_evasion"]]
    print("    Done. Dummy queries: {}".format(dummy_strs))

    # Policy 2 + Multi-Account
    for M in M_values:
        key = f"policy2_M{M}"
        print(f"  Running Policy 2 + Multi-Account (M={M})...")
        p2_ma = []
        for T in T_values:
            r = simulate_policy2_multi_account(
                timestamps, confidences, T, M, lc_threshold, pause_duration
            )
            r["T"] = T
            p2_ma.append(r)
        results["policy2_multi_account"][key] = p2_ma
        dur_strs = ["{:.0f}s".format(r["total_duration"]) for r in p2_ma]
        print("    Done. Durations: {}".format(dur_strs))

    # General rate limiting (volume-based, confidence-agnostic)
    rate_limit_tps_values = [1, 5, 10, 20, 30, 50, 100, 500, 1000, 5000]
    print("  Running general rate limiting (volume-based)...")
    for tps in rate_limit_tps_values:
        r = simulate_general_rate_limit(timestamps, confidences, tps)
        results["general_rate_limit"].append(r)
    dur_strs = ["{:.0f}s".format(r["total_duration"]) for r in results["general_rate_limit"]]
    print("    Done. Durations at TPS {}: {}".format(
        rate_limit_tps_values, dur_strs))

    # General rate limiting + multi-account
    for M in M_values:
        key = "general_rl_M{}".format(M)
        print("  Running general rate limiting + {} accounts...".format(M))
        rl_ma = []
        for tps in rate_limit_tps_values:
            r = simulate_general_rate_limit_multi_account(
                timestamps, confidences, tps, M
            )
            rl_ma.append(r)
        results["general_rate_limit_multi_account"][key] = rl_ma
        dur_strs = ["{:.0f}s".format(r["total_duration"]) for r in rl_ma]
        print("    Done. Durations: {}".format(dur_strs))

    return results


if __name__ == "__main__":
    # Quick test with synthetic data
    np.random.seed(42)
    n = 10000
    ts = np.repeat(np.linspace(0, 100, 20), n // 20)
    conf = np.random.beta(2, 5, n)  # mostly low confidence

    print("=== Synthetic data test ===")
    results = run_sweep(ts, conf, T_values=[5, 50, 500])
    print("\nPolicy 1 results:")
    for r in results["policy1_window"]:
        print(f"  T={r['T']}: {r['total_duration']:.1f}s ({r['num_pauses']} pauses)")
    print("\nPolicy 2 results:")
    for r in results["policy2_consecutive"]:
        print(f"  T={r['T']}: {r['total_duration']:.1f}s ({r['num_pauses']} pauses)")
