#!/usr/bin/env python3
"""
Plot NTT ablation experiment results: Zera vs Kitsune vs Tapir
"""

import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Paper-quality plot settings
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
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

def plot_scaling_curve(csv_file: str, output_prefix: str = 'ntt_ablation'):
    """Plot NTT performance scaling across sizes."""
    df = pd.read_csv(csv_file)
    
    # Color scheme
    colors = {
        'Zera (2-level parallelism)': '#2ecc71',  # Green
        'Kitsune (single-level GPU)': '#3498db',   # Blue
        'Tapir (CPU multithreaded)': '#e74c3c'     # Red
    }
    
    markers = {
        'Zera (2-level parallelism)': 'o',
        'Kitsune (single-level GPU)': 's',
        'Tapir (CPU multithreaded)': '^'
    }
    
    labels = {
        'Zera (2-level parallelism)': 'Zera (2-level GPU)',
        'Kitsune (single-level GPU)': 'Kitsune (1-level GPU)',
        'Tapir (CPU multithreaded)': 'Tapir (CPU parallel)'
    }
    
    # Get batch sizes
    batch_sizes = sorted(df['batch_size'].unique())
    
    # Create figure with subplots for each batch size
    n_plots = len(batch_sizes)
    fig, axes = plt.subplots(1, n_plots, figsize=(5*n_plots, 4), squeeze=False)
    axes = axes[0]
    
    for ax, batch_size in zip(axes, batch_sizes):
        subset = df[df['batch_size'] == batch_size]
        
        for mode in colors.keys():
            mode_data = subset[subset['mode'] == mode].sort_values('log_size')
            if len(mode_data) == 0:
                continue
            
            # Convert time to throughput (elements/ms)
            ntt_sizes = 2 ** mode_data['log_size'].values
            times_ms = mode_data['time_ms'].values
            
            ax.plot(mode_data['log_size'], times_ms,
                   marker=markers[mode], label=labels[mode], 
                   color=colors[mode], linewidth=2, markersize=7,
                   markeredgecolor='white', markeredgewidth=0.5)
        
        ax.set_xlabel('log₂(NTT Size)')
        ax.set_ylabel('Time (ms)' if ax == axes[0] else '')
        ax.set_title(f'Batch Size = {batch_size}')
        ax.set_yscale('log')
        ax.legend(loc='upper left', framealpha=0.9)
        ax.set_xticks(subset['log_size'].unique())
    
    plt.suptitle('NTT Ablation: Zera vs Kitsune vs Tapir', fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'{output_prefix}.png', bbox_inches='tight')
    plt.savefig(f'{output_prefix}.pdf', bbox_inches='tight')
    print(f"Saved: {output_prefix}.png, {output_prefix}.pdf")
    plt.close()


def plot_speedup(csv_file: str, output_prefix: str = 'ntt_ablation_speedup'):
    """Plot speedup of GPU implementations over CPU baseline."""
    df = pd.read_csv(csv_file)
    
    colors = {
        'Zera (2-level parallelism)': '#2ecc71',
        'Kitsune (single-level GPU)': '#3498db',
    }
    
    labels = {
        'Zera (2-level parallelism)': 'Zera (2-level GPU)',
        'Kitsune (single-level GPU)': 'Kitsune (1-level GPU)',
    }
    
    markers = {'Zera (2-level parallelism)': 'o', 'Kitsune (single-level GPU)': 's'}
    
    # Focus on batch_size=1 for clean comparison
    subset = df[df['batch_size'] == 1]
    
    # Get Tapir as baseline
    tapir_data = subset[subset['mode'] == 'Tapir (CPU multithreaded)'].set_index('log_size')['time_ms']
    
    fig, ax = plt.subplots(figsize=(7, 4.5))
    
    for mode in colors.keys():
        mode_data = subset[subset['mode'] == mode].set_index('log_size')['time_ms']
        # Only compute speedup where we have both values
        common_idx = mode_data.index.intersection(tapir_data.index)
        speedup = tapir_data[common_idx] / mode_data[common_idx]
        
        ax.plot(speedup.index, speedup.values,
               marker=markers[mode], label=labels[mode],
               color=colors[mode], linewidth=2.5, markersize=8,
               markeredgecolor='white', markeredgewidth=0.5)
    
    ax.set_xlabel('log₂(NTT Size)')
    ax.set_ylabel('Speedup over Tapir (CPU)')
    ax.set_title('GPU Speedup vs CPU Baseline', fontweight='bold')
    ax.legend(loc='best', framealpha=0.9)
    ax.set_xticks(subset['log_size'].unique())
    ax.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(f'{output_prefix}.png', bbox_inches='tight')
    plt.savefig(f'{output_prefix}.pdf', bbox_inches='tight')
    print(f"Saved: {output_prefix}.png, {output_prefix}.pdf")
    plt.close()


def plot_combined(csv_file: str, output_prefix: str = 'ntt_ablation_combined'):
    """Create a combined figure showing both time and speedup."""
    df = pd.read_csv(csv_file)
    
    colors = {
        'Zera (2-level parallelism)': '#2ecc71',
        'Kitsune (single-level GPU)': '#3498db',
        'Tapir (CPU multithreaded)': '#e74c3c'
    }
    
    labels = {
        'Zera (2-level parallelism)': 'Zera (2-level GPU)',
        'Kitsune (single-level GPU)': 'Kitsune (1-level GPU)',
        'Tapir (CPU multithreaded)': 'Tapir (CPU parallel)'
    }
    
    markers = {
        'Zera (2-level parallelism)': 'o',
        'Kitsune (single-level GPU)': 's',
        'Tapir (CPU multithreaded)': '^'
    }
    
    # Focus on batch_size=1
    subset = df[df['batch_size'] == 1]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    
    # Left plot: Execution time
    for mode in colors.keys():
        mode_data = subset[subset['mode'] == mode].sort_values('log_size')
        if len(mode_data) == 0:
            continue
        ax1.plot(mode_data['log_size'], mode_data['time_ms'],
                marker=markers[mode], label=labels[mode],
                color=colors[mode], linewidth=2.5, markersize=8,
                markeredgecolor='white', markeredgewidth=0.5)
    
    ax1.set_xlabel('log₂(NTT Size)')
    ax1.set_ylabel('Time (ms)')
    ax1.set_title('(a) Execution Time', fontweight='bold')
    ax1.set_yscale('log')
    ax1.legend(loc='upper left', framealpha=0.9)
    ax1.set_xticks(subset['log_size'].unique())
    
    # Right plot: Speedup over Tapir
    tapir_data = subset[subset['mode'] == 'Tapir (CPU multithreaded)'].set_index('log_size')['time_ms']
    
    for mode in ['Zera (2-level parallelism)', 'Kitsune (single-level GPU)']:
        mode_data = subset[subset['mode'] == mode].set_index('log_size')['time_ms']
        common_idx = mode_data.index.intersection(tapir_data.index)
        speedup = tapir_data[common_idx] / mode_data[common_idx]
        
        ax2.plot(speedup.index, speedup.values,
                marker=markers[mode], label=labels[mode],
                color=colors[mode], linewidth=2.5, markersize=8,
                markeredgecolor='white', markeredgewidth=0.5)
    
    ax2.set_xlabel('log₂(NTT Size)')
    ax2.set_ylabel('Speedup over Tapir (CPU)')
    ax2.set_title('(b) GPU Speedup vs CPU', fontweight='bold')
    ax2.legend(loc='best', framealpha=0.9)
    ax2.set_xticks(subset['log_size'].unique())
    ax2.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(f'{output_prefix}.png', bbox_inches='tight')
    plt.savefig(f'{output_prefix}.pdf', bbox_inches='tight')
    print(f"Saved: {output_prefix}.png, {output_prefix}.pdf")
    plt.close()


if __name__ == '__main__':
    if len(sys.argv) < 2:
        # Default to ablation_results.csv
        csv_file = 'ablation_results.csv'
    else:
        csv_file = sys.argv[1]
    
    plot_scaling_curve(csv_file)
    plot_speedup(csv_file)
    plot_combined(csv_file)
