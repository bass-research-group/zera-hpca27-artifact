#!/usr/bin/env python3
"""Plot for vs cilk_for with batch=1 varying N"""

import pandas as pd
import matplotlib.pyplot as plt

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

df = pd.read_csv('outer_batch_size1.csv')

for_data = df[df['mode'] == 'for'].sort_values('log_n')
cilk_data = df[df['mode'] == 'cilk_for'].sort_values('log_n')

fig, ax = plt.subplots(figsize=(10, 7))

ax.plot(for_data['log_n'], for_data['time_ms'], 
        'o-', color='#e74c3c', linewidth=2.5, markersize=10,
        label='for (sequential)', markeredgecolor='white', markeredgewidth=1.5)

ax.plot(cilk_data['log_n'], cilk_data['time_ms'],
        's-', color='#3498db', linewidth=2.5, markersize=10,
        label='cilk_for (parallel)', markeredgecolor='white', markeredgewidth=1.5)

ax.set_xlabel('log₂(N)', fontweight='bold')
ax.set_ylabel('Time (ms)', fontweight='bold')
ax.set_title('NTT Outer Batch Loop: for vs cilk_for (batch=1)', fontweight='bold')
ax.set_xticks(for_data['log_n'].values)
ax.legend(loc='upper left')

plt.tight_layout()
plt.savefig('ntt_outer_batch_size1.png', bbox_inches='tight', facecolor='white')
plt.savefig('ntt_outer_batch_size1.pdf', bbox_inches='tight', facecolor='white')
print("Saved: ntt_outer_batch_size1.png/pdf")

# Print data table
print("\n=== for vs cilk_for (batch=1) ===")
print(f"{'N':<12} {'for (ms)':<15} {'cilk_for (ms)':<15} {'Ratio':<10}")
print("-" * 52)
for log_n in sorted(for_data['log_n'].unique()):
    f = for_data[for_data['log_n'] == log_n]['time_ms'].values[0]
    c = cilk_data[cilk_data['log_n'] == log_n]['time_ms'].values[0]
    ratio = c / f
    print(f"2^{log_n:<9} {f:<15.2f} {c:<15.2f} {ratio:.2f}x")
