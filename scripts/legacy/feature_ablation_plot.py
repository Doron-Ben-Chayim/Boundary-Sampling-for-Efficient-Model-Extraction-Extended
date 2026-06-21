#!/usr/bin/env python3
"""
Plot BAM Ablation Study Results

Generates publication-quality figures showing the impact of each BAM feature
(Seeding, Class Balance, Psychedelic Mutations) and their combinations.

Usage:
    python plot_ablation_results.py results/ablation_YYYYMMDD_HHMMSS/ablation_results.json
    python plot_ablation_results.py results/ablation_YYYYMMDD_HHMMSS/ablation_results.pkl
"""

import argparse
import json
import os
import pickle
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


def load_results(path):
    """Load results from JSON or pickle."""
    if path.endswith('.pkl'):
        with open(path, 'rb') as f:
            return pickle.load(f)
    else:
        with open(path, 'r') as f:
            return json.load(f)


def plot_bar_comparison(results, output_dir):
    """Bar chart comparing all 8 configurations."""
    cfgs = results['configs']
    config_ids = sorted(cfgs.keys(), key=lambda x: int(x))

    names = [cfgs[c]['name'] for c in config_ids]
    accs = [cfgs[c]['surrogate_accuracy'] for c in config_ids]
    asrs = [cfgs[c]['attack_success_rate'] for c in config_ids]

    # Color scheme: gray for baseline, blues for singles, greens for pairs, red for full
    colors_acc = ['#999999', '#5DADE2', '#5DADE2', '#5DADE2',
                  '#2ECC71', '#2ECC71', '#2ECC71', '#E74C3C']
    colors_asr = ['#BBBBBB', '#85C1E9', '#85C1E9', '#85C1E9',
                  '#82E0AA', '#82E0AA', '#82E0AA', '#F1948A']

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    bars1 = ax.bar(x - width / 2, accs, width, label='Surrogate Accuracy (%)',
                   color=colors_acc[:len(names)], edgecolor='white', linewidth=0.5)
    bars2 = ax.bar(x + width / 2, asrs, width, label='Attack Success Rate (%)',
                   color=colors_asr[:len(names)], edgecolor='white', linewidth=0.5)

    # Add value labels
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., h + 0.5,
                f'{h:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2., h + 0.5,
                f'{h:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_title('BAM Feature Ablation Study — Food-101 (10 Classes)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, max(max(accs), max(asrs)) * 1.15)

    # Add victim accuracy reference line
    victim_acc = results.get('victim_accuracy', None)
    if victim_acc:
        ax.axhline(y=victim_acc, color='black', linestyle='--', alpha=0.5, linewidth=1)
        ax.text(len(names) - 0.5, victim_acc + 0.5, f'Victim: {victim_acc:.1f}%',
                ha='right', fontsize=9, style='italic', alpha=0.7)

    plt.tight_layout()
    path = os.path.join(output_dir, 'ablation_bar_comparison.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight')
    print(f"Saved: {path}")
    plt.close()


def plot_feature_contribution(results, output_dir):
    """Stacked contribution analysis showing individual feature impacts."""
    cfgs = results['configs']

    # Need all 8 configs
    required = set(str(i) for i in range(1, 9))
    available = set(cfgs.keys())
    if not required.issubset(available):
        # Try int keys
        required_int = set(range(1, 9))
        available_int = set(int(k) for k in cfgs.keys())
        if not required_int.issubset(available_int):
            print("Skipping feature contribution plot (need all 8 configs)")
            return

    def get(cfg_id):
        k = str(cfg_id) if str(cfg_id) in cfgs else cfg_id
        return cfgs[k]

    baseline_acc = get(1)['surrogate_accuracy']
    baseline_asr = get(1)['attack_success_rate']

    # Individual contributions
    features = ['Seeding (S)', 'Class Balance (C)', 'Psychedelic (T)']
    individual_acc = [get(i)['surrogate_accuracy'] - baseline_acc for i in [2, 3, 4]]
    individual_asr = [get(i)['attack_success_rate'] - baseline_asr for i in [2, 3, 4]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot accuracy contributions
    colors = ['#3498DB', '#E67E22', '#9B59B6']
    x = np.arange(len(features))

    axes[0].bar(x, individual_acc, color=colors, edgecolor='white', width=0.6)
    axes[0].axhline(y=0, color='black', linewidth=0.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(features, fontsize=10)
    axes[0].set_ylabel('Δ Surrogate Accuracy (%)', fontsize=11)
    axes[0].set_title('Feature Impact on Surrogate Accuracy', fontsize=12, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(individual_acc):
        axes[0].text(i, v + (0.3 if v >= 0 else -0.8), f'{v:+.2f}%',
                     ha='center', va='bottom' if v >= 0 else 'top', fontsize=10, fontweight='bold')

    # Plot ASR contributions
    axes[1].bar(x, individual_asr, color=colors, edgecolor='white', width=0.6)
    axes[1].axhline(y=0, color='black', linewidth=0.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(features, fontsize=10)
    axes[1].set_ylabel('Δ Attack Success Rate (%)', fontsize=11)
    axes[1].set_title('Feature Impact on ASR', fontsize=12, fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(individual_asr):
        axes[1].text(i, v + (0.3 if v >= 0 else -0.8), f'{v:+.2f}%',
                     ha='center', va='bottom' if v >= 0 else 'top', fontsize=10, fontweight='bold')

    plt.suptitle(f'Individual Feature Contributions (Baseline Acc: {baseline_acc:.1f}%, ASR: {baseline_asr:.1f}%)',
                 fontsize=13, y=1.02)
    plt.tight_layout()
    path = os.path.join(output_dir, 'ablation_feature_contributions.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight')
    print(f"Saved: {path}")
    plt.close()


def plot_synergy_heatmap(results, output_dir):
    """Heatmap showing interaction/synergy effects between feature pairs."""
    cfgs = results['configs']

    def get(cfg_id):
        k = str(cfg_id) if str(cfg_id) in cfgs else cfg_id
        return cfgs[k]

    required = [1, 2, 3, 4, 5, 6, 7, 8]
    try:
        _ = [get(i) for i in required]
    except KeyError:
        print("Skipping synergy heatmap (need all 8 configs)")
        return

    baseline_acc = get(1)['surrogate_accuracy']

    # Calculate synergy: actual_pair - (individual_A + individual_B - baseline)
    feature_names = ['Seeding', 'ClassBal', 'Psychedelic']
    synergy_acc = np.zeros((3, 3))
    synergy_asr = np.zeros((3, 3))

    pairs = [
        (0, 1, 5, 2, 3),  # S+C: config 5, individuals 2,3
        (0, 2, 6, 2, 4),  # S+T: config 6, individuals 2,4
        (1, 2, 7, 3, 4),  # C+T: config 7, individuals 3,4
    ]

    for i, j, pair_id, a_id, b_id in pairs:
        expected_acc = (get(a_id)['surrogate_accuracy'] - baseline_acc) + \
                       (get(b_id)['surrogate_accuracy'] - baseline_acc) + baseline_acc
        actual_acc = get(pair_id)['surrogate_accuracy']
        synergy = actual_acc - expected_acc
        synergy_acc[i, j] = synergy
        synergy_acc[j, i] = synergy

        baseline_asr = get(1)['attack_success_rate']
        expected_asr = (get(a_id)['attack_success_rate'] - baseline_asr) + \
                       (get(b_id)['attack_success_rate'] - baseline_asr) + baseline_asr
        actual_asr = get(pair_id)['attack_success_rate']
        synergy_asr_val = actual_asr - expected_asr
        synergy_asr[i, j] = synergy_asr_val
        synergy_asr[j, i] = synergy_asr_val

    # Fill diagonal with individual contributions
    for i, cfg_id in enumerate([2, 3, 4]):
        synergy_acc[i, i] = get(cfg_id)['surrogate_accuracy'] - baseline_acc
        synergy_asr[i, i] = get(cfg_id)['attack_success_rate'] - get(1)['attack_success_rate']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, data, title, cmap in [
        (axes[0], synergy_acc, 'Accuracy Synergy (%)', 'RdYlGn'),
        (axes[1], synergy_asr, 'ASR Synergy (%)', 'RdYlGn'),
    ]:
        im = ax.imshow(data, cmap=cmap, aspect='auto',
                        vmin=-max(abs(data.min()), abs(data.max())),
                        vmax=max(abs(data.min()), abs(data.max())))
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(feature_names, fontsize=10)
        ax.set_yticklabels(feature_names, fontsize=10)
        ax.set_title(title, fontsize=12, fontweight='bold')

        for i in range(3):
            for j in range(3):
                text_color = 'white' if abs(data[i, j]) > abs(data).max() * 0.6 else 'black'
                label = f'{data[i, j]:+.2f}%' if i != j else f'{data[i, j]:+.2f}%\n(individual)'
                ax.text(j, i, label, ha='center', va='center', fontsize=9,
                        fontweight='bold', color=text_color)

        plt.colorbar(im, ax=ax, shrink=0.8)

    plt.suptitle('Feature Interaction Effects\n(Diagonal = individual contribution, Off-diagonal = synergy beyond sum of individuals)',
                 fontsize=11, y=1.05)
    plt.tight_layout()
    path = os.path.join(output_dir, 'ablation_synergy_heatmap.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight')
    print(f"Saved: {path}")
    plt.close()


def plot_cumulative_improvement(results, output_dir):
    """Show how adding features incrementally improves performance."""
    cfgs = results['configs']

    def get(cfg_id):
        k = str(cfg_id) if str(cfg_id) in cfgs else cfg_id
        return cfgs[k]

    try:
        _ = [get(i) for i in [1, 2, 3, 4, 8]]
    except KeyError:
        print("Skipping cumulative plot (need configs 1-4, 8)")
        return

    # Build additive chain: baseline -> +best_single -> +second -> full
    singles = [(2, 'S'), (3, 'C'), (4, 'T')]
    singles_sorted = sorted(singles, key=lambda x: get(x[0])['surrogate_accuracy'], reverse=True)

    stages = ['Baseline']
    accs = [get(1)['surrogate_accuracy']]
    asrs = [get(1)['attack_success_rate']]

    for cfg_id, label in singles_sorted:
        stages.append(f'+{label}')
        accs.append(get(cfg_id)['surrogate_accuracy'])
        asrs.append(get(cfg_id)['attack_success_rate'])

    # Add full BAM
    stages.append('Full BAM')
    accs.append(get(8)['surrogate_accuracy'])
    asrs.append(get(8)['attack_success_rate'])

    fig, ax1 = plt.subplots(figsize=(10, 6))

    x = np.arange(len(stages))
    width = 0.35

    bars1 = ax1.bar(x - width / 2, accs, width, label='Surrogate Accuracy (%)',
                    color='#3498DB', alpha=0.8, edgecolor='white')
    bars2 = ax1.bar(x + width / 2, asrs, width, label='Attack Success Rate (%)',
                    color='#E74C3C', alpha=0.8, edgecolor='white')

    for bar in bars1:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., h + 0.3,
                 f'{h:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    for bar in bars2:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., h + 0.3,
                 f'{h:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax1.set_ylabel('Percentage (%)', fontsize=12)
    ax1.set_title('Feature Ranking by Individual Impact\n(Sorted by surrogate accuracy contribution)',
                  fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=10)
    ax1.legend(fontsize=10, loc='upper left')
    ax1.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, 'ablation_cumulative.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight')
    print(f"Saved: {path}")
    plt.close()


def plot_feature_toggle_matrix(results, output_dir):
    """Compact ON/OFF matrix visualization."""
    cfgs = results['configs']
    config_ids = sorted(cfgs.keys(), key=lambda x: int(x))

    fig, ax = plt.subplots(figsize=(10, 5))

    feature_labels = ['Seeding (S)', 'Class Balance (C)', 'Psychedelic (T)']
    n_configs = len(config_ids)

    # Draw feature toggle grid
    for col_idx, cfg_id in enumerate(config_ids):
        r = cfgs[cfg_id]
        features = [r['features']['seeding'], r['features']['class_balance'], r['features']['psychedelic']]

        for row_idx, on in enumerate(features):
            color = '#2ECC71' if on else '#E8E8E8'
            rect = plt.Rectangle((col_idx - 0.4, row_idx - 0.4), 0.8, 0.8,
                                  facecolor=color, edgecolor='white', linewidth=2)
            ax.add_patch(rect)
            label = 'ON' if on else 'OFF'
            ax.text(col_idx, row_idx, label, ha='center', va='center',
                    fontsize=8, fontweight='bold',
                    color='white' if on else '#999999')

        # Add accuracy and ASR below
        acc = r['surrogate_accuracy']
        asr = r['attack_success_rate']
        ax.text(col_idx, -1.0, f'{acc:.1f}%', ha='center', va='center',
                fontsize=9, fontweight='bold', color='#2C3E50')
        ax.text(col_idx, -1.7, f'{asr:.1f}%', ha='center', va='center',
                fontsize=9, fontweight='bold', color='#E74C3C')

    # Labels
    ax.set_xlim(-0.6, n_configs - 0.4)
    ax.set_ylim(-2.3, len(feature_labels) - 0.4)
    ax.set_xticks(range(n_configs))
    ax.set_xticklabels([cfgs[c]['name'] for c in config_ids], rotation=35, ha='right', fontsize=8)
    ax.set_yticks(range(len(feature_labels)))
    ax.set_yticklabels(feature_labels, fontsize=10)

    # Add metric labels on left
    ax.text(-0.8, -1.0, 'Surr. Acc', ha='right', va='center', fontsize=9, fontweight='bold', color='#2C3E50')
    ax.text(-0.8, -1.7, 'ASR', ha='right', va='center', fontsize=9, fontweight='bold', color='#E74C3C')

    ax.set_title('BAM Ablation: Feature Toggle Matrix', fontsize=13, fontweight='bold', pad=15)
    ax.invert_yaxis()
    ax.set_aspect('equal')

    # Legend
    on_patch = mpatches.Patch(color='#2ECC71', label='Feature ON')
    off_patch = mpatches.Patch(color='#E8E8E8', label='Feature OFF')
    ax.legend(handles=[on_patch, off_patch], loc='upper right', fontsize=9)

    plt.tight_layout()
    path = os.path.join(output_dir, 'ablation_toggle_matrix.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight')
    print(f"Saved: {path}")
    plt.close()


def print_latex_table(results):
    """Print a LaTeX-formatted results table."""
    cfgs = results['configs']
    config_ids = sorted(cfgs.keys(), key=lambda x: int(x))

    print("\n% LaTeX table for ablation study")
    print("\\begin{table}[t]")
    print("\\centering")
    print("\\caption{BAM Feature Ablation Study (Food-101, 10 Classes)}")
    print("\\label{tab:ablation}")
    print("\\begin{tabular}{lccccc}")
    print("\\toprule")
    print("Configuration & S & C & T & Surr. Acc (\\%) & ASR (\\%) \\\\")
    print("\\midrule")

    for cfg_id in config_ids:
        r = cfgs[cfg_id]
        s = '\\checkmark' if r['features']['seeding'] else '--'
        c = '\\checkmark' if r['features']['class_balance'] else '--'
        t = '\\checkmark' if r['features']['psychedelic'] else '--'
        name = r['name'].replace('_', '\\_')
        print(f"{name} & {s} & {c} & {t} & {r['surrogate_accuracy']:.2f} & {r['attack_success_rate']:.2f} \\\\")

    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")


def main():
    parser = argparse.ArgumentParser(description='Plot BAM Ablation Study Results')
    parser.add_argument('results_path', type=str,
                        help='Path to ablation_results.json or .pkl')
    parser.add_argument('--latex', action='store_true', help='Print LaTeX table')
    args = parser.parse_args()

    results = load_results(args.results_path)
    output_dir = os.path.dirname(args.results_path)

    print("=" * 60)
    print("Generating Ablation Study Plots")
    print("=" * 60)

    plot_bar_comparison(results, output_dir)
    plot_feature_contribution(results, output_dir)
    plot_synergy_heatmap(results, output_dir)
    plot_cumulative_improvement(results, output_dir)
    plot_feature_toggle_matrix(results, output_dir)

    if args.latex:
        print_latex_table(results)

    print("\nAll plots generated!")


if __name__ == '__main__':
    main()
