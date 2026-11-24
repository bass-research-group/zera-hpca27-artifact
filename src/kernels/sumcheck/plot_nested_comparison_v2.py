#!/usr/bin/env python3
"""Plot nested-loop strategy comparison: All three versions"""

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 9,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

# Data
original = {
    (14, 1): 2.26, (14, 2): 2.17, (14, 4): 3.21, (14, 8): 7.80, (14, 16): 7.39, (14, 32): 12.37, (14, 64): 10.84,
    (16, 1): 2.34, (16, 2): 2.43, (16, 4): 4.82, (16, 8): 7.04, (16, 16): 11.04, (16, 32): 13.82,
    (18, 1): 2.49, (18, 2): 3.75, (18, 4): 3.97, (18, 8): 7.19, (18, 16): 10.95,
    (20, 1): 3.64, (20, 2): 5.12, (20, 4): 7.15,
}

optimized = {
    (14, 1): 1.17, (14, 2): 2.59, (14, 4): 3.24, (14, 8): 5.23, (14, 16): 7.99,
    (16, 1): 1.14, (16, 2): 2.66, (16, 4): 3.47, (16, 8): 5.01, (16, 16): 11.37,
    (18, 1): 1.74, (18, 2): 2.62, (18, 4): 5.16, (18, 8): 9.08, (18, 16): 7.64,
    (20, 1): 2.79, (20, 2): 5.13, (20, 4): 6.54, (20, 8): 11.02, (20, 16): 20.60,
}

flattened = {
    (14, 1): 0.52, (14, 2): 0.65, (14, 4): 0.72, (14, 8): 1.11, (14, 16): 1.88, (14, 32): 3.44, (14, 64): 6.67,
    (16, 1): 0.51, (16, 2): 0.72, (16, 4): 0.75, (16, 8): 1.45, (16, 16): 2.48, (16, 32): 4.11,
    (18, 1): 0.79, (18, 2): 1.02, (18, 4): 1.87, (18, 8): 3.06, (18, 16): 5.46,
    (20, 1): 1.52, (20, 2): 2.99, (20, 4): 4.63, (20, 8): 8.99, (20, 16): 17.49,
}

colors = {
    'original': '#e74c3c',
    'optimized': '#f39c12', 
    'flattened': '#3498db'
}

# Create figure
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
axes = axes.flatten()

for idx, log_n in enumerate([14, 16, 18, 20]):
    ax = axes[idx]
    
    # Get data for this N
    ms_orig = [(m, original[(log_n, m)]) for m in [1, 2, 4, 8, 16, 32, 64] if (log_n, m) in original]
    ms_opt = [(m, optimized[(log_n, m)]) for m in [1, 2, 4, 8, 16, 32, 64] if (log_n, m) in optimized]
    ms_flat = [(m, flattened[(log_n, m)]) for m in [1, 2, 4, 8, 16, 32, 64] if (log_n, m) in flattened]
    
    if ms_orig:
        x, y = zip(*ms_orig)
        ax.plot(x, y, 'o-', color=colors['original'], linewidth=2, markersize=7,
                label='Multi-stream (cilk_for)', markeredgecolor='white')
    if ms_opt:
        x, y = zip(*ms_opt)
        ax.plot(x, y, 's--', color=colors['optimized'], linewidth=2, markersize=7,
                label='Multi-stream (cilk_spawn)', markeredgecolor='white')
    if ms_flat:
        x, y = zip(*ms_flat)
        ax.plot(x, y, '^-', color=colors['flattened'], linewidth=2, markersize=7,
                label='Flattened 1D', markeredgecolor='white')
    
    ax.set_xlabel('Number of Instances (M)')
    ax.set_ylabel('Time (ms)')
    ax.set_title(f'N = 2^{log_n} ({2**log_n:,} elements)')
    ax.set_xscale('log', base=2)
    ax.legend(loc='upper left', fontsize=8)

plt.suptitle('Nested-Loop Strategy Comparison: Sumcheck Cubic\nMulti-stream (original vs optimized) vs Flattened 1D', 
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('nested_comparison_v2.png', bbox_inches='tight', facecolor='white')
plt.savefig('nested_comparison_v2.pdf', bbox_inches='tight', facecolor='white')
print("Saved: nested_comparison_v2.png/pdf")

# Create speedup comparison plot
fig2, ax2 = plt.subplots(figsize=(10, 6))

for log_n in [14, 16, 18, 20]:
    speedups = []
    ms = []
    for m in [1, 2, 4, 8, 16]:
        key = (log_n, m)
        if key in optimized and key in flattened:
            speedups.append(optimized[key] / flattened[key])
            ms.append(m)
    if speedups:
        ax2.plot(ms, speedups, 'o-', linewidth=2, markersize=8, label=f'N=2^{log_n}')

ax2.axhline(y=1, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
ax2.fill_between([0.8, 20], [1, 1], [6, 6], alpha=0.1, color='blue', label='Flattened wins')
ax2.set_xlabel('Number of Instances (M)')
ax2.set_ylabel('Speedup (Multi-stream-opt / Flattened 1D)')
ax2.set_title('Flattened 1D Speedup over Optimized Multi-stream\n(>1 means Flattened 1D is faster)', fontweight='bold')
ax2.set_xscale('log', base=2)
ax2.legend(loc='best')

plt.tight_layout()
plt.savefig('nested_comparison_v2_speedup.png', bbox_inches='tight', facecolor='white')
print("Saved: nested_comparison_v2_speedup.png")

# Summary
print("\n" + "="*70)
print("SUMMARY: Multi-stream vs Flattened 1D for Sumcheck")
print("="*70)
print("""
FLATTENED 1D WINS in this benchmark because:
1. All instances have UNIFORM workload (same N, same compute)
2. Single kernel launch vs M kernel launches
3. GPU can efficiently parallelize a single large kernel

MULTI-STREAM WOULD WIN when:
1. Instances have VARIABLE sizes/workloads
2. Input-dependent control flow differs per instance  
3. Different memory access patterns benefit from parallelism
4. Compute time >> kernel launch overhead

PRACTICAL GUIDANCE:
- For regular, uniform sumcheck: use flattened 1D (2-5x faster)
- For irregular/variable workloads: multi-stream may help
- Crossover point: ~N=2^20, M=8+ where compute dominates
""")
