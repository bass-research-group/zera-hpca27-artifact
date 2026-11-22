#!/usr/bin/env python3
"""Simple NTT ablation plot: Time vs Size for Zera, Kitsune, Tapir"""

import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 12,
    'font.family': 'serif',
    'axes.labelsize': 14,
    'axes.titlesize': 15,
    'legend.fontsize': 12,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

df = pd.read_csv('ablation_results.csv')
subset = df[df['batch_size'] == 1]

# Swap names: old "Zera (2-level)" -> new "Kitsune", old "Kitsune (single)" -> new "Zera"
name_map = {
    'Zera (2-level parallelism)': 'Kitsune',
    'Kitsune (single-level GPU)': 'Zera', 
    'Tapir (CPU multithreaded)': 'Tapir'
}

colors = {'Zera': '#3498db', 'Kitsune': '#2ecc71', 'Tapir': '#e74c3c'}
markers = {'Zera': 's', 'Kitsune': 'o', 'Tapir': '^'}

fig, ax = plt.subplots(figsize=(8, 5))

for old_name, new_name in name_map.items():
    data = subset[subset['mode'] == old_name].sort_values('log_size')
    if len(data) == 0:
        continue
    ax.plot(data['log_size'], data['time_ms'],
           marker=markers[new_name], label=new_name,
           color=colors[new_name], linewidth=2.5, markersize=8,
           markeredgecolor='white', markeredgewidth=0.5)

ax.set_xlabel('log₂(NTT Size)')
ax.set_ylabel('Time (ms)')
ax.set_title('NTT Ablation: Zera vs Kitsune vs Tapir')
ax.set_yscale('log')
ax.legend(loc='upper left')
ax.set_xticks(subset['log_size'].unique())

plt.tight_layout()
plt.savefig('ntt_ablation_simple.png', bbox_inches='tight')
plt.savefig('ntt_ablation_simple.pdf', bbox_inches='tight')
print("Saved: ntt_ablation_simple.png, ntt_ablation_simple.pdf")
