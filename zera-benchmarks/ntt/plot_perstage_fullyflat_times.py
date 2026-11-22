#!/usr/bin/env python3
"""Plot Per-stage vs Fully-flat times with batch_size=1"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 12,
    'font.family': 'sans-serif',
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.spines.top': False,
    'axes.spines.right': False,
})

df = pd.read_csv('nested_strategy_results.csv')

# Filter for batch_size=1
df_batch1 = df[df['batch_size'] == 1]

# Get data for each strategy
perstage = df_batch1[df_batch1['mode'] == 'Per-stage'].sort_values('log_n')
fullyflat = df_batch1[df_batch1['mode'] == 'Fully-flat'].sort_values('log_n')

# Use all data points now that N=2^18 is corrected
perstage_clean = perstage
fullyflat_clean = fullyflat

fig, ax = plt.subplots(figsize=(10, 7))

# Plot lines
ax.plot(perstage_clean['log_n'], perstage_clean['time_ms'], 
        'o-', color='#3498db', linewidth=2.5, markersize=10,
        label='Per-stage', markeredgecolor='white', markeredgewidth=1.5)

ax.plot(fullyflat_clean['log_n'], fullyflat_clean['time_ms'],
        's-', color='#2ecc71', linewidth=2.5, markersize=10,
        label='Fully-flat', markeredgecolor='white', markeredgewidth=1.5)

# Labels and title
ax.set_xlabel('log₂(N)', fontweight='bold')
ax.set_ylabel('Time (ms)', fontweight='bold')
ax.set_title('NTT Loop Strategy: Per-stage vs Fully-flat (batch=1)', fontweight='bold')

ax.set_yscale('log')
ax.set_xticks([10, 12, 14, 16, 18])

ax.legend(loc='upper left')

# Set y-axis limits
ax.set_ylim(5, 10000)

plt.tight_layout()
plt.savefig('ntt_perstage_fullyflat_times.png', bbox_inches='tight', facecolor='white')
plt.savefig('ntt_perstage_fullyflat_times.pdf', bbox_inches='tight', facecolor='white')
print("Saved: ntt_perstage_fullyflat_times.png/pdf")

# Print data table
print("\n=== Data Table ===")
print(f"{'N':<12} {'Per-stage (ms)':<18} {'Fully-flat (ms)':<18} {'Ratio':<10}")
print("-" * 58)
for log_n in sorted(perstage_clean['log_n'].unique()):
    ps = perstage_clean[perstage_clean['log_n'] == log_n]['time_ms'].values[0]
    ff_row = fullyflat_clean[fullyflat_clean['log_n'] == log_n]
    if len(ff_row) > 0:
        ff = ff_row['time_ms'].values[0]
        ratio = ff / ps
        winner = "Per-stage" if ratio > 1 else "Fully-flat"
        print(f"2^{log_n:<9} {ps:<18.1f} {ff:<18.1f} {ratio:.1f}x ({winner})")
