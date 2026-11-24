#!/usr/bin/env python3
"""Plot fusion ablation: Fused vs No Fusion vs Naive Atomics"""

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

df = pd.read_csv('fusion_ablation_results.csv')

colors = {
    'Fused': '#2ecc71',       # Green
    'No Fusion': '#3498db',   # Blue
    'Naive Atomics': '#e74c3c' # Red
}

markers = {
    'Fused': 'o',
    'No Fusion': 's',
    'Naive Atomics': '^'
}

fig, ax = plt.subplots(figsize=(9, 6))

for mode in ['Fused', 'No Fusion', 'Naive Atomics']:
    data = df[df['mode'] == mode].sort_values('log_size')
    if len(data) > 0:
        ax.plot(data['log_size'], data['time_ms'],
               marker=markers[mode], label=mode,
               color=colors[mode], linewidth=2.5, markersize=9,
               markeredgecolor='white', markeredgewidth=0.5)

ax.set_xlabel('log₂(Array Size)')
ax.set_ylabel('Time (ms)')
ax.set_title('Reduction Ablation: 16 Reducers\nFused vs No Fusion vs Naive Atomics')
ax.set_yscale('log')
ax.legend(loc='upper left')
ax.set_xticks([12, 14, 16, 18, 20])

plt.tight_layout()
plt.savefig('fusion_ablation.png', bbox_inches='tight')
plt.savefig('fusion_ablation.pdf', bbox_inches='tight')
print("Saved: fusion_ablation.png, fusion_ablation.pdf")

# Also create a zoomed version showing just Fused vs No Fusion
fig2, ax2 = plt.subplots(figsize=(8, 5))

for mode in ['Fused', 'No Fusion']:
    data = df[df['mode'] == mode].sort_values('log_size')
    if len(data) > 0:
        ax2.plot(data['log_size'], data['time_ms'],
               marker=markers[mode], label=mode,
               color=colors[mode], linewidth=2.5, markersize=9,
               markeredgecolor='white', markeredgewidth=0.5)

ax2.set_xlabel('log₂(Array Size)')
ax2.set_ylabel('Time (ms)')
ax2.set_title('Reducer Fusion: 16 Reducers\n(Hierarchical Reduction)')
ax2.legend(loc='upper left')
ax2.set_xticks([12, 14, 16, 18, 20])

plt.tight_layout()
plt.savefig('fusion_comparison.png', bbox_inches='tight')
plt.savefig('fusion_comparison.pdf', bbox_inches='tight')
print("Saved: fusion_comparison.png, fusion_comparison.pdf")

# Print summary
print("\n=== Fusion Ablation Summary (16 reducers) ===")
print(f"{'Size':<10} {'Fused (ms)':<15} {'No Fusion (ms)':<18} {'Naive Atomics (ms)':<20} {'Fusion Speedup':<15} {'Hier. Speedup':<15}")
print("-" * 100)

for log_size in sorted(df['log_size'].unique()):
    sub = df[df['log_size'] == log_size]
    fused = sub[sub['mode'] == 'Fused']['time_ms'].values
    nofusion = sub[sub['mode'] == 'No Fusion']['time_ms'].values
    naive = sub[sub['mode'] == 'Naive Atomics']['time_ms'].values
    
    fused_val = fused[0] if len(fused) > 0 else float('nan')
    nofusion_val = nofusion[0] if len(nofusion) > 0 else float('nan')
    naive_val = naive[0] if len(naive) > 0 else float('nan')
    
    fusion_speedup = nofusion_val / fused_val if not (np.isnan(nofusion_val) or np.isnan(fused_val)) else float('nan')
    hier_speedup = naive_val / fused_val if not (np.isnan(naive_val) or np.isnan(fused_val)) else float('nan')
    
    fusion_str = f"{fusion_speedup:.2f}x" if not np.isnan(fusion_speedup) else "-"
    hier_str = f"{hier_speedup:.0f}x" if not np.isnan(hier_speedup) else "-"
    naive_str = f"{naive_val:.1f}" if not np.isnan(naive_val) else "-"
    
    print(f"2^{log_size:<7} {fused_val:<15.2f} {nofusion_val:<18.2f} {naive_str:<20} {fusion_str:<15} {hier_str:<15}")
