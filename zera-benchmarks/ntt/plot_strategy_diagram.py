#!/usr/bin/env python3
"""Create a diagram illustrating the three NTT loop strategies"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams.update({
    'font.size': 10,
    'font.family': 'sans-serif',
    'figure.dpi': 150,
    'savefig.dpi': 300,
})

fig, axes = plt.subplots(1, 3, figsize=(15, 6))

colors = {
    'gpu_kernel': '#e74c3c',
    'cpu_loop': '#3498db', 
    'sync': '#f39c12',
    'sequential': '#95a5a6',
    'parallel_work': '#2ecc71'
}

def draw_kernel_box(ax, x, y, w, h, color, label='', fontsize=7):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                          facecolor=color, edgecolor='white', linewidth=1.5, alpha=0.8)
    ax.add_patch(rect)
    if label:
        ax.text(x + w/2, y + h/2, label, ha='center', va='center', 
                fontsize=fontsize, color='white', fontweight='bold')

def draw_sync_line(ax, y, x_start, x_end):
    ax.plot([x_start, x_end], [y, y], color=colors['sync'], linewidth=2, linestyle='--')
    ax.text(x_end + 0.05, y, 'sync', fontsize=6, color=colors['sync'], va='center')

# ============ Strategy 1: Multi-stream ============
ax = axes[0]
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect('equal')
ax.axis('off')
ax.set_title('Multi-stream\n(cilk_for batch + cilk_gpu_for)', fontsize=11, fontweight='bold', color=colors['gpu_kernel'])

# Draw batches with separate kernels for each stage
batch_labels = ['Batch 0', 'Batch 1', 'Batch 2']
stage_labels = ['S0', 'S1', 'S2']
y_positions = [0.7, 0.45, 0.2]

for i, (batch_label, y) in enumerate(zip(batch_labels, y_positions)):
    ax.text(0.05, y + 0.05, batch_label, fontsize=8, va='center')
    for j, stage in enumerate(stage_labels):
        draw_kernel_box(ax, 0.2 + j*0.22, y - 0.03, 0.18, 0.12, colors['gpu_kernel'], stage)

# Arrow showing time
ax.annotate('', xy=(0.95, 0.05), xytext=(0.2, 0.05),
            arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))
ax.text(0.55, 0.01, 'Time →', fontsize=8, ha='center', color='gray')

# Kernel count
ax.text(0.5, 0.92, 'Kernel launches: batch × log(N) = 9', fontsize=8, ha='center', 
        style='italic', color='#666')

# Pros/Cons
ax.text(0.05, -0.05, '✓ Handles irregular work\n✗ Many kernel launches', 
        fontsize=7, va='top', color='#444')

# ============ Strategy 2: Per-stage (Flattened) ============
ax = axes[1]
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect('equal')
ax.axis('off')
ax.set_title('Per-stage (Flattened)\n(for stage + cilk_gpu_for all)', fontsize=11, fontweight='bold', color=colors['cpu_loop'])

# Draw stages with all batches merged
stage_y = [0.7, 0.45, 0.2]
for i, y in enumerate(stage_y):
    ax.text(0.05, y + 0.05, f'Stage {i}', fontsize=8, va='center')
    draw_kernel_box(ax, 0.2, y - 0.03, 0.55, 0.12, colors['cpu_loop'], 
                   f'All batches × butterflies', fontsize=7)
    if i < 2:
        draw_sync_line(ax, y - 0.1, 0.2, 0.75)

# Arrow showing time
ax.annotate('', xy=(0.95, 0.05), xytext=(0.2, 0.05),
            arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))
ax.text(0.55, 0.01, 'Time →', fontsize=8, ha='center', color='gray')

# Kernel count
ax.text(0.5, 0.92, 'Kernel launches: log(N) = 3', fontsize=8, ha='center',
        style='italic', color='#666')

# Winner badge
bbox = dict(boxstyle='round,pad=0.3', facecolor='#27ae60', edgecolor='none', alpha=0.9)
ax.text(0.5, -0.05, '🏆 Best for N ≥ 2^12', fontsize=8, ha='center', va='top',
        bbox=bbox, color='white', fontweight='bold')

# ============ Strategy 3: Fully-flat ============
ax = axes[2]
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect('equal')
ax.axis('off')
ax.set_title('Fully-flat\n(cilk_gpu_for batch, sequential stages)', fontsize=11, fontweight='bold', color=colors['parallel_work'])

# Single large kernel
draw_kernel_box(ax, 0.15, 0.25, 0.7, 0.5, colors['parallel_work'], '', fontsize=8)

# Show threads inside
thread_y = [0.6, 0.45, 0.3]
for i, y in enumerate(thread_y):
    ax.text(0.2, y + 0.02, f'Thread {i}:', fontsize=7, va='center', color='white')
    # Sequential stages within each thread
    for j in range(3):
        rect = FancyBboxPatch((0.38 + j*0.13, y - 0.03), 0.1, 0.08, 
                              boxstyle="round,pad=0.01",
                              facecolor='white', edgecolor='white', alpha=0.3)
        ax.add_patch(rect)
        ax.text(0.43 + j*0.13, y + 0.01, f'S{j}', fontsize=6, ha='center', va='center', color='white')
    # Arrows between stages
    for j in range(2):
        ax.annotate('', xy=(0.5 + j*0.13, y), xytext=(0.47 + j*0.13, y),
                   arrowprops=dict(arrowstyle='->', color='white', lw=0.5))

ax.text(0.5, 0.18, 'Each thread: complete NTT sequentially', fontsize=7, 
        ha='center', color='#666', style='italic')

# Arrow showing time
ax.annotate('', xy=(0.95, 0.05), xytext=(0.15, 0.05),
            arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))
ax.text(0.55, 0.01, 'Time →', fontsize=8, ha='center', color='gray')

# Kernel count  
ax.text(0.5, 0.92, 'Kernel launches: 1', fontsize=8, ha='center',
        style='italic', color='#666')

# Winner badge
bbox = dict(boxstyle='round,pad=0.3', facecolor='#27ae60', edgecolor='none', alpha=0.9)
ax.text(0.5, -0.05, '🏆 Best for N ≤ 2^10', fontsize=8, ha='center', va='top',
        bbox=bbox, color='white', fontweight='bold')

# Add legend at bottom
legend_elements = [
    mpatches.Patch(facecolor=colors['gpu_kernel'], label='GPU Kernel (separate)'),
    mpatches.Patch(facecolor=colors['cpu_loop'], label='GPU Kernel (merged batches)'),
    mpatches.Patch(facecolor=colors['parallel_work'], label='GPU Kernel (1 total)'),
    mpatches.Patch(facecolor=colors['sync'], label='Sync point'),
]

fig.legend(handles=legend_elements, loc='lower center', ncol=4, fontsize=8,
           frameon=False, bbox_to_anchor=(0.5, -0.02))

plt.suptitle('NTT Loop Strategy Comparison: Kernel Launch Patterns', 
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('ntt_strategy_diagram.png', bbox_inches='tight', facecolor='white')
plt.savefig('ntt_strategy_diagram.pdf', bbox_inches='tight', facecolor='white')
print("Saved: ntt_strategy_diagram.png/pdf")
