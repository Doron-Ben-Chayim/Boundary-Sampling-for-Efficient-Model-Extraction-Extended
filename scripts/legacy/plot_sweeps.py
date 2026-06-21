#!/usr/bin/env python3
"""
Generate hyperparameter sensitivity plots for the paper.
Produces two figures matching the noise_defense.png style (grey background, dark gridlines).
Each figure has a single plot with two lines: CIFAR-10 and CIFAR-100.
"""

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import config

matplotlib.rcParams['font.size'] = 14

# ── Data ──

# Population size sweep
pop_N = [2000, 5000, 10000, 15000, 20000]
pop_surr_c10  = [23.97, 33.96, 65.13, 69.87, 70.77]
pop_surr_c100 = [20.68, 35.46, 50.00, 57.10, 59.43]

# Search spread (gamma) sweep
gamma_vals     = [3, 5, 10, 15, 20, 30]
gamma_surr_c10  = [21.48, 53.65, 72.60, 63.40, 38.99, 25.48]
gamma_surr_c100 = [59.39, 56.87, 60.03, 60.19, 59.73, 60.77]

# Convert to fractions
pop_surr_c10_f  = [v / 100 for v in pop_surr_c10]
pop_surr_c100_f = [v / 100 for v in pop_surr_c100]
gamma_surr_c10_f  = [v / 100 for v in gamma_surr_c10]
gamma_surr_c100_f = [v / 100 for v in gamma_surr_c100]

# ── Style ──
C10_COLOR  = '#2980b9'   # blue
C100_COLOR = '#e74c3c'   # red
C10_MARKER  = 'o'
C100_MARKER = 's'
LINEWIDTH = 2.5
MARKERSIZE = 9

def setup_ax(ax):
    ax.set_facecolor('#e6e6e6')
    ax.grid(True, color='#999999', linewidth=0.8)
    ax.set_ylabel('Surrogate Accuracy', fontsize=14)


# ── Figure 1: Population Size Sweep ──

fig, ax = plt.subplots(1, 1, figsize=(8, 5.5))
setup_ax(ax)

ax.plot(pop_N, pop_surr_c10_f, color=C10_COLOR, marker=C10_MARKER,
        linewidth=LINEWIDTH, markersize=MARKERSIZE, label='CIFAR-10')
ax.plot(pop_N, pop_surr_c100_f, color=C100_COLOR, marker=C100_MARKER,
        linewidth=LINEWIDTH, markersize=MARKERSIZE, label='CIFAR-100')

ax.set_xlabel('Population Size (N)', fontsize=14)
ax.set_title('Effect of Population Size on Model Extraction', fontsize=16, fontweight='bold')
ax.set_xticks(pop_N)
ax.set_xticklabels(['2K', '5K', '10K', '15K', '20K'])
ax.set_ylim(0.1, 0.85)
ax.legend(fontsize=13, loc='lower right')

plt.tight_layout()
plt.savefig(str(config.RESULTS_ROOT / 'population_size_sweep.png'),
            dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: population_size_sweep.png")


# ── Figure 2: Search Spread (Gamma) Sweep ──

fig, ax = plt.subplots(1, 1, figsize=(8, 5.5))
setup_ax(ax)

ax.plot(gamma_vals, gamma_surr_c10_f, color=C10_COLOR, marker=C10_MARKER,
        linewidth=LINEWIDTH, markersize=MARKERSIZE, label='CIFAR-10')
ax.plot(gamma_vals, gamma_surr_c100_f, color=C100_COLOR, marker=C100_MARKER,
        linewidth=LINEWIDTH, markersize=MARKERSIZE, label='CIFAR-100')

ax.set_xlabel('Mutation Scale (γ)', fontsize=14)
ax.set_title('Effect of Mutation Scale on Model Extraction', fontsize=16, fontweight='bold')
ax.set_xticks(gamma_vals)
ax.set_ylim(0.1, 0.85)
ax.legend(fontsize=13, loc='lower right')

plt.tight_layout()
plt.savefig(str(config.RESULTS_ROOT / 'search_spread_sweep.png'),
            dpi=200, bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: search_spread_sweep.png")
