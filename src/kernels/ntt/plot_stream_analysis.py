#!/usr/bin/env python3
"""Plot stream multiplexing analysis"""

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

# Data from our experiments
max_conn = [1, 2, 4, 8, 16, 32]
streams_created = [36, 31, 30, 28, 30, 33]
launch_time_ns = [410667383, 128364123, 81398082, 68479177, 72845082, 71356091]
avg_launch_us = [22280, 6964, 4416, 3715, 3952, 3871]

# Execution times from earlier experiment (batch=64)
cilk_for_times = [15.27, 11.88, 10.95, 11.88, 10.77, 11.47]
for_times = [66.54, 66.52, 66.44, 66.72, 66.54, 65.92]

# Convert to better units
launch_time_ms = [t / 1e6 for t in launch_time_ns]

# Create figure with 3 subplots
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Plot 1: Kernel Launch Overhead vs MAX_CONNECTIONS
ax1 = axes[0, 0]
ax1.bar(range(len(max_conn)), launch_time_ms, color='#3498db', edgecolor='white', linewidth=1.5)
ax1.set_xticks(range(len(max_conn)))
ax1.set_xticklabels(max_conn)
ax1.set_xlabel('CUDA_DEVICE_MAX_CONNECTIONS')
ax1.set_ylabel('Total Launch Overhead (ms)')
ax1.set_title('Kernel Launch Overhead')
# Add value labels
for i, v in enumerate(launch_time_ms):
    ax1.text(i, v + 5, f'{v:.0f}', ha='center', va='bottom', fontsize=9)

# Plot 2: Average Launch Time per Kernel
ax2 = axes[0, 1]
ax2.plot(max_conn, [t/1000 for t in avg_launch_us], 'o-', color='#e74c3c', linewidth=2, markersize=10)
ax2.set_xlabel('CUDA_DEVICE_MAX_CONNECTIONS')
ax2.set_ylabel('Avg Launch Time per Kernel (ms)')
ax2.set_title('Per-Kernel Launch Overhead')
ax2.set_xscale('log', base=2)
ax2.axhline(y=4, color='green', linestyle='--', alpha=0.7, label='~4µs baseline')
ax2.legend()

# Plot 3: Execution Time Comparison
ax3 = axes[1, 0]
x = np.arange(len(max_conn))
width = 0.35
bars1 = ax3.bar(x - width/2, for_times, width, label='for (sequential)', color='#e74c3c', edgecolor='white')
bars2 = ax3.bar(x + width/2, cilk_for_times, width, label='cilk_for (multi-stream)', color='#3498db', edgecolor='white')
ax3.set_xticks(x)
ax3.set_xticklabels(max_conn)
ax3.set_xlabel('CUDA_DEVICE_MAX_CONNECTIONS')
ax3.set_ylabel('Execution Time (ms)')
ax3.set_title('Execution Time: for vs cilk_for (batch=64)')
ax3.legend()

# Plot 4: Speedup
ax4 = axes[1, 1]
speedup = [f/c for f, c in zip(for_times, cilk_for_times)]
ax4.plot(max_conn, speedup, 'o-', color='#27ae60', linewidth=2, markersize=10)
ax4.axhline(y=1, color='red', linestyle='--', alpha=0.7)
ax4.fill_between(max_conn, 1, speedup, alpha=0.3, color='#27ae60')
ax4.set_xlabel('CUDA_DEVICE_MAX_CONNECTIONS')
ax4.set_ylabel('Speedup (for / cilk_for)')
ax4.set_title('Multi-Stream Speedup vs Stream Pool Size')
ax4.set_xscale('log', base=2)

plt.suptitle('Stream Multiplexing Analysis: Impact of CUDA_DEVICE_MAX_CONNECTIONS\n(N=2^16, batch=64, NTT benchmark)', 
             fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('stream_multiplexing_analysis.png', bbox_inches='tight', facecolor='white')
plt.savefig('stream_multiplexing_analysis.pdf', bbox_inches='tight', facecolor='white')
print("Saved: stream_multiplexing_analysis.png/pdf")

# Print summary
print("\n=== KEY FINDINGS ===")
print(f"1. Kernel launch overhead drops 6x from MAX_CONN=1 ({launch_time_ms[0]:.0f}ms) to MAX_CONN=8 ({launch_time_ms[3]:.0f}ms)")
print(f"2. Per-kernel launch time: {avg_launch_us[0]/1000:.1f}ms -> {avg_launch_us[3]/1000:.1f}ms (6x reduction)")
print(f"3. Multi-stream speedup is ~5-6x regardless of MAX_CONNECTIONS (batch=64)")
print(f"4. Beyond MAX_CONN=4, diminishing returns - concurrency saturates")
print(f"5. Kitsune creates ~30 streams regardless of limit (limited by batch/stage parallelism)")
