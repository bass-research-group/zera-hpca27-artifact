#!/usr/bin/env python3
"""Plot NTT nested loop strategy comparison: Multi-stream vs Per-stage vs Fully-flat"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 9,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

df = pd.read_csv('nested_strategy_results.csv')

colors = {
    'Multi-stream': '#e74c3c',   # Red - Zera's multi-stream collaborative
    'Per-stage': '#3498db',      # Blue - Flattened per stage (log_n kernels)
    'Fully-flat': '#2ecc71'      # Green - Fully flattened (1 kernel)
}

markers = {'Multi-stream': 'o', 'Per-stage': 's', 'Fully-flat': '^'}

# Create figure with multiple panels
log_ns = sorted(df['log_n'].unique())
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()

for idx, log_n in enumerate(log_ns[:6]):
    ax = axes[idx]
    subset = df[df['log_n'] == log_n]
    
    for mode in colors.keys():
        data = subset[subset['mode'] == mode].sort_values('batch_size')
        if len(data) > 0:
            ax.plot(data['batch_size'], data['time_ms'],
                   marker=markers[mode], label=mode,
                   color=colors[mode], linewidth=2, markersize=7,
                   markeredgecolor='white', markeredgewidth=0.5)
    
    ax.set_xlabel('Batch Size')
    ax.set_ylabel('Time (ms)')
    ax.set_title(f'N = 2^{log_n}')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    if idx == 0:
        ax.legend(loc='upper left')

plt.suptitle('NTT Loop Strategy Comparison: Kernel Launch Overhead vs Parallelism', 
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('ntt_strategy_comparison.png', bbox_inches='tight')
plt.savefig('ntt_strategy_comparison.pdf', bbox_inches='tight')
print("Saved: ntt_strategy_comparison.png/pdf")

# Create speedup heatmap
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Pivot data for heatmap
for mode_compare, ax, title in [
    ('Fully-flat', ax1, 'Multi-stream / Fully-flat\n(>1 means Multi-stream slower)'),
    ('Per-stage', ax2, 'Multi-stream / Per-stage\n(>1 means Multi-stream slower)')
]:
    pivot_multi = df[df['mode'] == 'Multi-stream'].pivot(index='log_n', columns='batch_size', values='time_ms')
    pivot_compare = df[df['mode'] == mode_compare].pivot(index='log_n', columns='batch_size', values='time_ms')
    
    common_idx = pivot_multi.index.intersection(pivot_compare.index)
    common_cols = pivot_multi.columns.intersection(pivot_compare.columns)
    
    ratio = pivot_multi.loc[common_idx, common_cols] / pivot_compare.loc[common_idx, common_cols]
    
    im = ax.imshow(ratio.values, cmap='RdYlGn_r', aspect='auto', 
                   norm=plt.matplotlib.colors.LogNorm(vmin=0.1, vmax=100))
    
    ax.set_xticks(range(len(common_cols)))
    ax.set_xticklabels(common_cols)
    ax.set_yticks(range(len(common_idx)))
    ax.set_yticklabels([f'2^{n}' for n in common_idx])
    ax.set_xlabel('Batch Size')
    ax.set_ylabel('N (NTT size)')
    ax.set_title(title)
    
    # Add value annotations
    for i in range(len(common_idx)):
        for j in range(len(common_cols)):
            val = ratio.iloc[i, j]
            if not np.isnan(val):
                text = f'{val:.1f}x' if val < 10 else f'{val:.0f}x'
                color = 'white' if val > 3 or val < 0.3 else 'black'
                ax.text(j, i, text, ha='center', va='center', fontsize=8, color=color)
    
    plt.colorbar(im, ax=ax, label='Ratio')

plt.suptitle('Loop Strategy Trade-offs: When Does Each Approach Win?', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('ntt_strategy_heatmap.png', bbox_inches='tight')
plt.savefig('ntt_strategy_heatmap.pdf', bbox_inches='tight')
print("Saved: ntt_strategy_heatmap.png/pdf")

# Print summary table
print("\n=== Strategy Comparison Summary ===")
print(f"{'N':<8} {'Batch':<8} {'Multi-stream':<15} {'Per-stage':<15} {'Fully-flat':<15} {'Winner':<12}")
print("-" * 75)

for log_n in sorted(df['log_n'].unique()):
    for batch in sorted(df['batch_size'].unique()):
        row_data = {}
        for mode in ['Multi-stream', 'Per-stage', 'Fully-flat']:
            val = df[(df['log_n'] == log_n) & (df['batch_size'] == batch) & (df['mode'] == mode)]['time_ms'].values
            row_data[mode] = val[0] if len(val) > 0 else float('inf')
        
        if all(v != float('inf') for v in row_data.values()):
            winner = min(row_data, key=row_data.get)
            print(f"2^{log_n:<5} {batch:<8} {row_data['Multi-stream']:<15.1f} {row_data['Per-stage']:<15.1f} {row_data['Fully-flat']:<15.1f} {winner}")
