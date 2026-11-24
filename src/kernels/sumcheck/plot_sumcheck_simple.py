#!/usr/bin/env python3
"""Simple sumcheck ablation plot"""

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

df = pd.read_csv('sumcheck_ablation_results.csv')

colors = {
    'Zera (hierarchical + fused)': '#2ecc71',
    'No Reducer Fusion': '#3498db',
    'Naive Atomics': '#e74c3c'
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

fig, ax = plt.subplots(figsize=(8, 5))

for mode in colors.keys():
    data = df[df['mode'] == mode].sort_values('log_size')
    if len(data) > 0:
        ax.plot(data['log_size'], data['time_ms'],
               marker=markers[mode], label=labels[mode],
               color=colors[mode], linewidth=2.5, markersize=8,
               markeredgecolor='white', markeredgewidth=0.5)

ax.set_xlabel('log₂(Sumcheck Size)')
ax.set_ylabel('Time (ms)')
ax.set_title('Sumcheck Ablation: Hierarchical vs Naive Atomics')
ax.set_yscale('log')
ax.legend(loc='upper left')
ax.set_xticks([12, 14, 16, 18])

plt.tight_layout()
plt.savefig('sumcheck_ablation_simple.png', bbox_inches='tight')
plt.savefig('sumcheck_ablation_simple.pdf', bbox_inches='tight')
print("Saved: sumcheck_ablation_simple.png, sumcheck_ablation_simple.pdf")
