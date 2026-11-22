#!/usr/bin/env python3
"""Plot NTT nested loop strategy ablation"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

df = pd.read_csv('nested_ablation_results.csv')

colors = {
    'Zera (nested)': '#2ecc71',   # Green - CPU batch + GPU butterflies
    'Flattened': '#3498db'        # Blue - All GPU (both levels merged)
}

markers = {'Zera (nested)': 'o', 'Flattened': 's'}

# Create plot with subplots for each N size
log_ns = sorted(df['log_n'].unique())
fig, axes = plt.subplots(1, len(log_ns), figsize=(4*len(log_ns), 4), sharey=False)

for ax, log_n in zip(axes, log_ns):
    subset = df[df['log_n'] == log_n]
    
    for mode in colors.keys():
        data = subset[subset['mode'] == mode].sort_values('batch_size')
        if len(data) > 0:
            ax.plot(data['batch_size'], data['time_ms'],
                   marker=markers[mode], label=mode,
                   color=colors[mode], linewidth=2, markersize=7,
                   markeredgecolor='white', markeredgewidth=0.5)
    
    ax.set_xlabel('Batch Size')
    ax.set_ylabel('Time (ms)' if ax == axes[0] else '')
    ax.set_title(f'N = 2^{log_n}')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.legend(loc='upper left', fontsize=9)

plt.suptitle('NTT: Loop Strategy Comparison', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('ntt_nested_ablation.png', bbox_inches='tight')
plt.savefig('ntt_nested_ablation.pdf', bbox_inches='tight')
print("Saved: ntt_nested_ablation.png, ntt_nested_ablation.pdf")

# Also create a speedup plot (Flattened vs Nested)
fig2, ax2 = plt.subplots(figsize=(8, 5))

for log_n in log_ns:
    subset = df[df['log_n'] == log_n]
    nested = subset[subset['mode'] == 'Zera (nested)'].set_index('batch_size')['time_ms']
    flat = subset[subset['mode'] == 'Flattened'].set_index('batch_size')['time_ms']
    
    common = nested.index.intersection(flat.index)
    speedup = nested[common] / flat[common]  # >1 means flattened is faster
    
    ax2.plot(speedup.index, speedup.values, 'o-', 
            label=f'N = 2^{log_n}', linewidth=2, markersize=7)

ax2.axhline(y=1, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
ax2.set_xlabel('Batch Size')
ax2.set_ylabel('Nested Time / Flattened Time')
ax2.set_title('GPU-Only (Flattened) Speedup over CPU+GPU (Nested)\n(>1 means GPU-only wins)', fontweight='bold')
ax2.legend(loc='upper left')
ax2.set_xscale('log', base=2)
ax2.fill_between([0.5, 300], [1, 1], [25, 25], alpha=0.1, color='blue')
ax2.fill_between([0.5, 300], [0, 0], [1, 1], alpha=0.1, color='green')
ax2.set_ylim(0.5, 25)
ax2.text(100, 15, 'GPU-only wins', fontsize=10, color='darkblue', ha='center')
ax2.text(100, 0.8, 'Hybrid wins', fontsize=10, color='darkgreen', ha='center')

plt.tight_layout()
plt.savefig('ntt_nested_speedup.png', bbox_inches='tight')
plt.savefig('ntt_nested_speedup.pdf', bbox_inches='tight')
print("Saved: ntt_nested_speedup.png, ntt_nested_speedup.pdf")

# Print summary
print("\n=== Loop Strategy Comparison: Nested (CPU+GPU) vs Flattened (GPU-only) ===")
print(f"{'N':<10} {'Batch':<10} {'Nested (ms)':<15} {'Flat (ms)':<15} {'Speedup':<10}")
print("-" * 60)

for log_n in log_ns:
    for batch_size in sorted(df['batch_size'].unique()):
        nested = df[(df['log_n'] == log_n) & (df['batch_size'] == batch_size) & (df['mode'] == 'Zera (nested)')]['time_ms'].values
        flat = df[(df['log_n'] == log_n) & (df['batch_size'] == batch_size) & (df['mode'] == 'Flattened')]['time_ms'].values
        if len(nested) > 0 and len(flat) > 0:
            speedup = nested[0] / flat[0]
            print(f"2^{log_n:<7} {batch_size:<10} {nested[0]:<15.1f} {flat[0]:<15.1f} {speedup:<10.1f}x")
