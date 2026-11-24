#!/usr/bin/env python3
"""Plot crossover analysis: Multi-stream vs Flattened 1D"""

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

# Full data including large M
data = {
    (14, 1): (1.17, 0.52), (14, 2): (2.59, 0.65), (14, 4): (3.24, 0.72),
    (14, 8): (5.23, 1.11), (14, 16): (7.99, 1.88), (14, 32): (10.75, 3.46),
    (14, 64): (8.94, 6.07), (14, 128): (14.37, 12.29), (14, 256): (16.77, 24.18),
    
    (16, 1): (1.14, 0.51), (16, 2): (2.66, 0.72), (16, 4): (3.47, 0.75),
    (16, 8): (5.01, 1.45), (16, 16): (11.37, 2.48), (16, 32): (11.56, 4.56),
    (16, 64): (11.41, 7.53), (16, 128): (14.95, 15.08), (16, 256): (18.24, 29.30),
    
    (18, 1): (1.74, 0.79), (18, 2): (2.62, 1.02), (18, 4): (5.16, 1.87),
    (18, 8): (9.08, 3.06), (18, 16): (7.64, 5.46), (18, 32): (14.58, 10.13),
    (18, 64): (15.38, 20.25), (18, 128): (28.26, 40.70), (18, 256): (58.40, 82.85),
}

colors = {'multi-stream': '#e74c3c', 'flattened': '#3498db'}

# Figure 1: Time comparison with crossover highlighted
fig, axes = plt.subplots(1, 3, figsize=(14, 5))

for idx, log_n in enumerate([14, 16, 18]):
    ax = axes[idx]
    
    ms_points = [(m, data[(log_n, m)][0]) for m in [1, 2, 4, 8, 16, 32, 64, 128, 256] if (log_n, m) in data]
    flat_points = [(m, data[(log_n, m)][1]) for m in [1, 2, 4, 8, 16, 32, 64, 128, 256] if (log_n, m) in data]
    
    x_ms, y_ms = zip(*ms_points)
    x_flat, y_flat = zip(*flat_points)
    
    ax.plot(x_ms, y_ms, 'o-', color=colors['multi-stream'], linewidth=2, markersize=8,
            label='Multi-stream (cilk_spawn)', markeredgecolor='white')
    ax.plot(x_flat, y_flat, 's-', color=colors['flattened'], linewidth=2, markersize=8,
            label='Flattened 1D', markeredgecolor='white')
    
    # Find and mark crossover
    for m in [1, 2, 4, 8, 16, 32, 64, 128, 256]:
        if (log_n, m) in data:
            ms, flat = data[(log_n, m)]
            if flat > ms:  # Multi-stream wins
                ax.scatter([m], [ms], color='green', s=200, zorder=10, marker='*')
    
    ax.set_xlabel('Number of Instances (M)')
    ax.set_ylabel('Time (ms)')
    ax.set_title(f'N = 2^{log_n}')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.legend(loc='upper left')

plt.suptitle('Crossover Analysis: Multi-stream wins at large M (green stars)', fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('crossover_times.png', bbox_inches='tight', facecolor='white')
print("Saved: crossover_times.png")

# Figure 2: Speedup ratio showing crossover
fig2, ax2 = plt.subplots(figsize=(10, 6))

for log_n in [14, 16, 18]:
    ms_list = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    ratios = []
    x_vals = []
    for m in ms_list:
        if (log_n, m) in data:
            ms, flat = data[(log_n, m)]
            ratios.append(flat / ms)  # >1 means multi-stream wins
            x_vals.append(m)
    
    ax2.plot(x_vals, ratios, 'o-', linewidth=2, markersize=8, label=f'N=2^{log_n}')

ax2.axhline(y=1, color='black', linestyle='-', linewidth=2, label='Crossover (ratio=1)')
ax2.fill_between([0.5, 300], [1, 1], [2, 2], alpha=0.2, color='green', label='Multi-stream wins')
ax2.fill_between([0.5, 300], [0, 0], [1, 1], alpha=0.2, color='red', label='Flattened wins')

ax2.set_xlabel('Number of Instances (M)')
ax2.set_ylabel('Speedup Ratio (Flattened / Multi-stream)')
ax2.set_title('Multi-stream Crossover Point\n(Ratio > 1 means Multi-stream is faster)', fontweight='bold')
ax2.set_xscale('log', base=2)
ax2.set_xlim(0.8, 300)
ax2.set_ylim(0, 2)
ax2.legend(loc='lower right')

plt.tight_layout()
plt.savefig('crossover_ratio.png', bbox_inches='tight', facecolor='white')
print("Saved: crossover_ratio.png")

# Print summary
print("\n" + "="*60)
print("CROSSOVER SUMMARY")
print("="*60)
print("""
Multi-stream (cilk_spawn) BEATS Flattened 1D when:
  - N=2^14: M >= 256 instances (1.44x faster)
  - N=2^16: M >= 128 instances (1.01-1.61x faster)  
  - N=2^18: M >= 64 instances  (1.32-1.44x faster)

Larger N → Earlier crossover (fewer instances needed)

This demonstrates that multi-stream parallelism IS beneficial
when there are enough independent instances to overlap!
""")
