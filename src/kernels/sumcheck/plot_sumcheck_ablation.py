#!/usr/bin/env python3
"""Plot sumcheck ablation: Hierarchical vs Naive Atomics vs No Fusion"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 14,
    'axes.titlesize': 15,
    'legend.fontsize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

df = pd.read_csv('sumcheck_ablation_results.csv')

colors = {
    'Zera (hierarchical + fused)': '#2ecc71',  # Green
    'No Reducer Fusion': '#3498db',             # Blue
    'Naive Atomics': '#e74c3c'                  # Red
}

labels = {
    'Zera (hierarchical + fused)': 'Zera (hierarchical)',
    'No Reducer Fusion': 'No Fusion',
    'Naive Atomics': 'Naive Atomics'
}

markers = {
    'Zera (hierarchical + fused)': 'o',
    'No Reducer Fusion': 's',
    'Naive Atomics': '^'
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Left plot: All methods (log scale to show naive atomics)
for mode in colors.keys():
    data = df[df['mode'] == mode].sort_values('log_size')
    if len(data) > 0:
        ax1.plot(data['log_size'], data['time_ms'],
                marker=markers[mode], label=labels[mode],
                color=colors[mode], linewidth=2.5, markersize=8,
                markeredgecolor='white', markeredgewidth=0.5)

ax1.set_xlabel('log₂(Sumcheck Size)')
ax1.set_ylabel('Time (ms)')
ax1.set_title('(a) All Methods')
ax1.set_yscale('log')
ax1.legend(loc='upper left')
ax1.set_xticks([16, 18, 20])

# Right plot: Zera vs No Fusion only (linear scale for detail)
for mode in ['Zera (hierarchical + fused)', 'No Reducer Fusion']:
    data = df[df['mode'] == mode].sort_values('log_size')
    if len(data) > 0:
        ax2.plot(data['log_size'], data['time_ms'],
                marker=markers[mode], label=labels[mode],
                color=colors[mode], linewidth=2.5, markersize=8,
                markeredgecolor='white', markeredgewidth=0.5)

ax2.set_xlabel('log₂(Sumcheck Size)')
ax2.set_ylabel('Time (ms)')
ax2.set_title('(b) Fusion Comparison')
ax2.legend(loc='upper left')
ax2.set_xticks([16, 18, 20])

plt.tight_layout()
plt.savefig('sumcheck_ablation.png', bbox_inches='tight')
plt.savefig('sumcheck_ablation.pdf', bbox_inches='tight')
print("Saved: sumcheck_ablation.png, sumcheck_ablation.pdf")

# Print summary
print("\n=== Sumcheck Ablation Summary ===")
print(f"{'Size':<10} {'Zera (ms)':<15} {'Naive Atomics (ms)':<20} {'No Fusion (ms)':<15} {'Speedup vs Naive':<20}")
print("-" * 80)

for log_size in sorted(df['log_size'].unique()):
    sub = df[df['log_size'] == log_size]
    zera = sub[sub['mode'] == 'Zera (hierarchical + fused)']['time_ms'].values
    naive = sub[sub['mode'] == 'Naive Atomics']['time_ms'].values
    nofusion = sub[sub['mode'] == 'No Reducer Fusion']['time_ms'].values
    
    zera_val = zera[0] if len(zera) > 0 else float('nan')
    naive_val = naive[0] if len(naive) > 0 else float('nan')
    nofusion_val = nofusion[0] if len(nofusion) > 0 else float('nan')
    speedup = naive_val / zera_val if not (np.isnan(naive_val) or np.isnan(zera_val)) else float('nan')
    
    print(f"2^{log_size:<7} {zera_val:<15.2f} {naive_val:<20.2f} {nofusion_val:<15.2f} {speedup:<20.0f}x")
