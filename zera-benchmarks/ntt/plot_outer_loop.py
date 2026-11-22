#!/usr/bin/env python3
"""Plot Sequential vs Parallel outer loop times"""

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

df = pd.read_csv('outer_compare_results.csv')

# Filter for batch_size=1
df_batch1 = df[df['batch_size'] == 1]

seq = df_batch1[df_batch1['mode'] == 'Sequential'].sort_values('log_n')
par = df_batch1[df_batch1['mode'] == 'Parallel'].sort_values('log_n')

fig, ax = plt.subplots(figsize=(10, 7))

ax.plot(seq['log_n'], seq['time_ms'], 
        'o-', color='#e74c3c', linewidth=2.5, markersize=10,
        label='Sequential (for)', markeredgecolor='white', markeredgewidth=1.5)

ax.plot(par['log_n'], par['time_ms'],
        's-', color='#3498db', linewidth=2.5, markersize=10,
        label='Parallel (cilk_for)', markeredgecolor='white', markeredgewidth=1.5)

ax.set_xlabel('log₂(N)', fontweight='bold')
ax.set_ylabel('Time (ms)', fontweight='bold')
ax.set_title('NTT Outer Loop: Sequential vs Parallel (batch=1)', fontweight='bold')

ax.set_xticks([10, 12, 14, 16, 18])
ax.legend(loc='upper left')

plt.tight_layout()
plt.savefig('ntt_outer_loop_batch1.png', bbox_inches='tight', facecolor='white')
plt.savefig('ntt_outer_loop_batch1.pdf', bbox_inches='tight', facecolor='white')
print("Saved: ntt_outer_loop_batch1.png/pdf")

# Also create plot for batch=64 where difference is more visible
df_batch64 = df[df['batch_size'] == 64]
seq64 = df_batch64[df_batch64['mode'] == 'Sequential'].sort_values('log_n')
par64 = df_batch64[df_batch64['mode'] == 'Parallel'].sort_values('log_n')

fig2, ax2 = plt.subplots(figsize=(10, 7))

ax2.plot(seq64['log_n'], seq64['time_ms'], 
        'o-', color='#e74c3c', linewidth=2.5, markersize=10,
        label='Sequential (for)', markeredgecolor='white', markeredgewidth=1.5)

ax2.plot(par64['log_n'], par64['time_ms'],
        's-', color='#3498db', linewidth=2.5, markersize=10,
        label='Parallel (cilk_for)', markeredgecolor='white', markeredgewidth=1.5)

ax2.set_xlabel('log₂(N)', fontweight='bold')
ax2.set_ylabel('Time (ms)', fontweight='bold')
ax2.set_title('NTT Outer Loop: Sequential vs Parallel (batch=64)', fontweight='bold')

ax2.set_xticks([10, 12, 14, 16])
ax2.legend(loc='upper left')

plt.tight_layout()
plt.savefig('ntt_outer_loop_batch64.png', bbox_inches='tight', facecolor='white')
plt.savefig('ntt_outer_loop_batch64.pdf', bbox_inches='tight', facecolor='white')
print("Saved: ntt_outer_loop_batch64.png/pdf")

# Print data table
print("\n=== Batch=1 Data ===")
print(f"{'N':<12} {'Sequential (ms)':<18} {'Parallel (ms)':<18} {'Speedup':<10}")
print("-" * 58)
for log_n in sorted(seq['log_n'].unique()):
    s = seq[seq['log_n'] == log_n]['time_ms'].values[0]
    p = par[par['log_n'] == log_n]['time_ms'].values[0]
    speedup = s / p
    print(f"2^{log_n:<9} {s:<18.3f} {p:<18.3f} {speedup:.2f}x")

print("\n=== Batch=64 Data ===")
print(f"{'N':<12} {'Sequential (ms)':<18} {'Parallel (ms)':<18} {'Speedup':<10}")
print("-" * 58)
for log_n in sorted(seq64['log_n'].unique()):
    s = seq64[seq64['log_n'] == log_n]['time_ms'].values[0]
    p = par64[par64['log_n'] == log_n]['time_ms'].values[0]
    speedup = s / p
    print(f"2^{log_n:<9} {s:<18.1f} {p:<18.1f} {speedup:.1f}x")
