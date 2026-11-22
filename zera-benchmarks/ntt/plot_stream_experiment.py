#!/usr/bin/env python3
"""Plot stream multiplexing experiment results"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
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

# Read data, skipping header lines
df = pd.read_csv('stream_experiment_results.csv', 
                 names=['max_connections', 'mode', 'log_n', 'batch_size', 'time_ms'],
                 skiprows=1)

# Filter out any non-numeric rows
df = df[pd.to_numeric(df['max_connections'], errors='coerce').notna()]
df['max_connections'] = df['max_connections'].astype(int)
df['batch_size'] = df['batch_size'].astype(int)
df['time_ms'] = df['time_ms'].astype(float)

# Separate for and cilk_for
df_for = df[df['mode'] == 'for']
df_cilk = df[df['mode'] == 'cilk_for']

# Create figure with subplots for each batch size
batch_sizes = sorted(df['batch_size'].unique())
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

colors = {'for': '#e74c3c', 'cilk_for': '#3498db'}

for idx, batch in enumerate(batch_sizes):
    ax = axes[idx]
    
    for_data = df_for[df_for['batch_size'] == batch].sort_values('max_connections')
    cilk_data = df_cilk[df_cilk['batch_size'] == batch].sort_values('max_connections')
    
    ax.plot(for_data['max_connections'], for_data['time_ms'],
            'o-', color=colors['for'], linewidth=2, markersize=8,
            label='for (sequential)', markeredgecolor='white')
    ax.plot(cilk_data['max_connections'], cilk_data['time_ms'],
            's-', color=colors['cilk_for'], linewidth=2, markersize=8,
            label='cilk_for (multi-stream)', markeredgecolor='white')
    
    ax.set_xlabel('CUDA_DEVICE_MAX_CONNECTIONS')
    ax.set_ylabel('Time (ms)')
    ax.set_title(f'Batch Size = {batch}')
    ax.set_xscale('log', base=2)
    ax.legend(loc='best')

plt.suptitle('Stream Multiplexing Overhead: Impact of Stream Pool Size (N=2^16)', 
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('stream_experiment.png', bbox_inches='tight', facecolor='white')
plt.savefig('stream_experiment.pdf', bbox_inches='tight', facecolor='white')
print("Saved: stream_experiment.png/pdf")

# Create speedup plot (for / cilk_for)
fig2, ax2 = plt.subplots(figsize=(10, 6))

for batch in batch_sizes:
    for_data = df_for[df_for['batch_size'] == batch].set_index('max_connections')['time_ms']
    cilk_data = df_cilk[df_cilk['batch_size'] == batch].set_index('max_connections')['time_ms']
    
    common = for_data.index.intersection(cilk_data.index)
    speedup = for_data[common] / cilk_data[common]
    
    ax2.plot(speedup.index, speedup.values, 'o-', linewidth=2, markersize=8,
            label=f'batch={batch}')

ax2.axhline(y=1, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
ax2.set_xlabel('CUDA_DEVICE_MAX_CONNECTIONS')
ax2.set_ylabel('Speedup (for / cilk_for)')
ax2.set_title('Multi-stream Speedup vs Stream Pool Size\n(>1 means cilk_for wins)', fontweight='bold')
ax2.set_xscale('log', base=2)
ax2.legend(loc='best')
ax2.fill_between([0.8, 40], [1, 1], [10, 10], alpha=0.1, color='blue')
ax2.fill_between([0.8, 40], [0, 0], [1, 1], alpha=0.1, color='red')

plt.tight_layout()
plt.savefig('stream_speedup.png', bbox_inches='tight', facecolor='white')
plt.savefig('stream_speedup.pdf', bbox_inches='tight', facecolor='white')
print("Saved: stream_speedup.png/pdf")

# Print summary table
print("\n=== Stream Multiplexing Summary ===")
print(f"{'MAX_CONN':<10} {'Batch':<8} {'for (ms)':<12} {'cilk_for (ms)':<15} {'Speedup':<10}")
print("-" * 55)

for conn in sorted(df['max_connections'].unique()):
    for batch in batch_sizes:
        f = df_for[(df_for['max_connections'] == conn) & (df_for['batch_size'] == batch)]['time_ms'].values
        c = df_cilk[(df_cilk['max_connections'] == conn) & (df_cilk['batch_size'] == batch)]['time_ms'].values
        if len(f) > 0 and len(c) > 0:
            speedup = f[0] / c[0]
            print(f"{conn:<10} {batch:<8} {f[0]:<12.2f} {c[0]:<15.2f} {speedup:.2f}x")
    print()
