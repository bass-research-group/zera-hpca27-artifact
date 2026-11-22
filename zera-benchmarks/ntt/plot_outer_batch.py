#!/usr/bin/env python3
"""Plot for vs cilk_for outer batch loop comparison"""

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

df = pd.read_csv('outer_batch_compare.csv')

for_data = df[df['mode'] == 'for'].sort_values('batch_size')
cilk_data = df[df['mode'] == 'cilk_for'].sort_values('batch_size')

fig, ax = plt.subplots(figsize=(10, 7))

ax.plot(for_data['batch_size'], for_data['time_ms'], 
        'o-', color='#e74c3c', linewidth=2.5, markersize=10,
        label='for (sequential)', markeredgecolor='white', markeredgewidth=1.5)

ax.plot(cilk_data['batch_size'], cilk_data['time_ms'],
        's-', color='#3498db', linewidth=2.5, markersize=10,
        label='cilk_for (parallel)', markeredgecolor='white', markeredgewidth=1.5)

ax.set_xlabel('Batch Size', fontweight='bold')
ax.set_ylabel('Time (ms)', fontweight='bold')
ax.set_title('NTT Outer Batch Loop: for vs cilk_for (N=2^16)', fontweight='bold')
ax.set_xscale('log', base=2)
ax.set_yscale('log')
ax.legend(loc='upper left')

plt.tight_layout()
plt.savefig('ntt_outer_batch_compare.png', bbox_inches='tight', facecolor='white')
plt.savefig('ntt_outer_batch_compare.pdf', bbox_inches='tight', facecolor='white')
print("Saved: ntt_outer_batch_compare.png/pdf")

# Print data table
print("\n=== for vs cilk_for (N=2^16) ===")
print(f"{'Batch':<10} {'for (ms)':<15} {'cilk_for (ms)':<15} {'Speedup':<10}")
print("-" * 50)
for batch in sorted(for_data['batch_size'].unique()):
    f = for_data[for_data['batch_size'] == batch]['time_ms'].values[0]
    c = cilk_data[cilk_data['batch_size'] == batch]['time_ms'].values[0]
    speedup = f / c
    winner = "cilk_for" if speedup > 1 else "for"
    print(f"{batch:<10} {f:<15.2f} {c:<15.2f} {speedup:.1f}x ({winner})")
