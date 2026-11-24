#!/usr/bin/env python3
"""
Plot NTT ablation with batch size variations.
Shows when Zera's 2-level parallelism outperforms Kitsune.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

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

def plot_batch_analysis(csv_file: str):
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
    
    log_sizes = sorted(df['log_size'].unique())
    
    # Create subplots for each log_size
    fig, axes = plt.subplots(1, len(log_sizes), figsize=(5*len(log_sizes), 4.5), sharey=False)
    
    for ax, log_size in zip(axes, log_sizes):
        subset = df[df['log_size'] == log_size]
        
        for mode in colors.keys():
            mode_data = subset[subset['mode'] == mode].sort_values('batch_size')
            if len(mode_data) == 0:
                continue
            
            ax.plot(mode_data['batch_size'], mode_data['time_ms'],
                   marker=markers[mode], label=labels[mode],
                   color=colors[mode], linewidth=2, markersize=7,
                   markeredgecolor='white', markeredgewidth=0.5)
        
        ax.set_xlabel('Batch Size')
        ax.set_ylabel('Time (ms)' if ax == axes[0] else '')
        ax.set_title(f'NTT Size = 2^{log_size}')
        ax.set_yscale('log')
        ax.legend(loc='upper left', framealpha=0.9, fontsize=9)
        ax.set_xticks(subset['batch_size'].unique())
    
    plt.suptitle('NTT Ablation: Effect of Batch Size', fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('ntt_ablation_batch.png', bbox_inches='tight')
    plt.savefig('ntt_ablation_batch.pdf', bbox_inches='tight')
    print("Saved: ntt_ablation_batch.png, ntt_ablation_batch.pdf")
    plt.close()
    
    # Plot Zera vs Kitsune ratio to show crossover
    fig, ax = plt.subplots(figsize=(8, 5))
    
    for log_size in log_sizes:
        subset = df[df['log_size'] == log_size]
        zera = subset[subset['mode'] == 'Zera (2-level parallelism)'].set_index('batch_size')['time_ms']
        kitsune = subset[subset['mode'] == 'Kitsune (single-level GPU)'].set_index('batch_size')['time_ms']
        
        common = zera.index.intersection(kitsune.index)
        ratio = kitsune[common] / zera[common]  # >1 means Zera is faster
        
        ax.plot(ratio.index, ratio.values, 'o-', 
               label=f'NTT size = 2^{log_size}', linewidth=2, markersize=7)
    
    ax.axhline(y=1, color='red', linestyle='--', alpha=0.7, linewidth=1.5,
              label='Break-even (ratio=1)')
    ax.set_xlabel('Batch Size')
    ax.set_ylabel('Kitsune Time / Zera Time')
    ax.set_title('Speedup of Zera over Kitsune\n(>1 means Zera is faster)', fontweight='bold')
    ax.legend(loc='best', framealpha=0.9)
    ax.set_xticks([1, 4, 8, 16])
    ax.set_ylim(0, 2)
    
    # Add annotation for crossover region
    ax.fill_between([1, 16], [1, 1], [2, 2], alpha=0.1, color='green', 
                    label='Zera wins')
    ax.fill_between([1, 16], [0, 0], [1, 1], alpha=0.1, color='blue')
    
    plt.tight_layout()
    plt.savefig('ntt_ablation_crossover.png', bbox_inches='tight')
    plt.savefig('ntt_ablation_crossover.pdf', bbox_inches='tight')
    print("Saved: ntt_ablation_crossover.png, ntt_ablation_crossover.pdf")
    plt.close()


if __name__ == '__main__':
    plot_batch_analysis('ablation_batch_results.csv')
