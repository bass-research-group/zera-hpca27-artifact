#!/usr/bin/env python3
"""Plot Per-stage vs Fully-flat with batch_size=1 across N sizes"""

import pandas as pd
import matplotlib.pyplot as plt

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

df = pd.read_csv('nested_strategy_results.csv')

# Filter for batch_size=1 and only Per-stage and Fully-flat
df_batch1 = df[(df['batch_size'] == 1) & (df['mode'].isin(['Per-stage', 'Fully-flat']))]

colors = {
    'Per-stage': '#3498db',      # Blue
    'Fully-flat': '#2ecc71'      # Green
}

markers = {'Per-stage': 's', 'Fully-flat': '^'}

fig, ax = plt.subplots(figsize=(10, 6))

for mode in ['Per-stage', 'Fully-flat']:
    data = df_batch1[df_batch1['mode'] == mode].sort_values('log_n')
    ax.plot(data['log_n'], data['time_ms'],
           marker=markers[mode], label=mode,
           color=colors[mode], linewidth=2.5, markersize=10,
           markeredgecolor='white', markeredgewidth=1)

ax.set_xlabel('log₂(N)')
ax.set_ylabel('Time (ms)')
ax.set_title('NTT Loop Strategy: Per-stage vs Fully-flat (batch=1)', fontweight='bold')
ax.legend(loc='upper left')
ax.set_yscale('log')

# Add annotations for key points
for mode in ['Per-stage', 'Fully-flat']:
    data = df_batch1[df_batch1['mode'] == mode].sort_values('log_n')
    for _, row in data.iterrows():
        if row['log_n'] in [10, 14, 18]:
            offset = (0, 10) if mode == 'Per-stage' else (0, -15)
            ax.annotate(f"{row['time_ms']:.1f}ms", 
                       (row['log_n'], row['time_ms']),
                       textcoords='offset points', xytext=offset,
                       fontsize=9, ha='center')

plt.tight_layout()
plt.savefig('ntt_perstage_vs_fullyflat.png', bbox_inches='tight')
plt.savefig('ntt_perstage_vs_fullyflat.pdf', bbox_inches='tight')
print("Saved: ntt_perstage_vs_fullyflat.png/pdf")

# Print the data
print("\n=== Per-stage vs Fully-flat (batch=1) ===")
print(f"{'N':<10} {'Per-stage (ms)':<18} {'Fully-flat (ms)':<18} {'Ratio (FF/PS)':<15}")
print("-" * 60)
for log_n in sorted(df_batch1['log_n'].unique()):
    ps = df_batch1[(df_batch1['log_n'] == log_n) & (df_batch1['mode'] == 'Per-stage')]['time_ms'].values
    ff = df_batch1[(df_batch1['log_n'] == log_n) & (df_batch1['mode'] == 'Fully-flat')]['time_ms'].values
    if len(ps) > 0 and len(ff) > 0:
        ratio = ff[0] / ps[0]
        print(f"2^{log_n:<7} {ps[0]:<18.2f} {ff[0]:<18.2f} {ratio:<15.1f}x")
