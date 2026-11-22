#!/usr/bin/env python3
"""
Publication-quality NTT ablation figure for paper.
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    'font.size': 10,
    'font.family': 'serif',
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'legend.fontsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'axes.linewidth': 0.8,
})

def create_paper_figure():
    # Load both datasets
    df_scaling = pd.read_csv('ablation_results.csv')
    df_batch = pd.read_csv('ablation_batch_results.csv')
    
    colors = {
        'Zera': '#3498db',     # Blue
        'Kitsune': '#2ecc71',  # Green  
        'Tapir': '#e74c3c'     # Red
    }
    
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    
    # === Panel A: Scaling curve (batch=1) ===
    ax = axes[0]
    subset = df_scaling[df_scaling['batch_size'] == 1]
    
    for mode_full, mode_short in [
        ('Zera (single-level GPU)', 'Zera'),
        ('Kitsune (2-level parallelism)', 'Kitsune'),
        ('Tapir (CPU multithreaded)', 'Tapir')
    ]:
        mode_data = subset[subset['mode'] == mode_full].sort_values('log_size')
        marker = 'o' if 'Zera' in mode_full else ('s' if 'Kitsune' in mode_full else '^')
        ax.plot(mode_data['log_size'], mode_data['time_ms'],
               marker=marker, label=mode_short,
               color=colors[mode_short], linewidth=2, markersize=6,
               markeredgecolor='white', markeredgewidth=0.5)
    
    ax.set_xlabel('log₂(NTT Size)')
    ax.set_ylabel('Time (ms)')
    ax.set_title('(a) Scaling (batch=1)', fontweight='bold')
    ax.set_yscale('log')
    ax.legend(loc='upper left', framealpha=0.95)
    ax.set_xticks([12, 14, 16, 18, 20, 22])
    
    # === Panel B: GPU vs CPU speedup ===
    ax = axes[1]
    tapir = subset[subset['mode'] == 'Tapir (CPU multithreaded)'].set_index('log_size')['time_ms']
    
    for mode_full, mode_short in [
        ('Zera (single-level GPU)', 'Zera'),
        ('Kitsune (2-level parallelism)', 'Kitsune'),
    ]:
        mode_data = subset[subset['mode'] == mode_full].set_index('log_size')['time_ms']
        common = mode_data.index.intersection(tapir.index)
        speedup = tapir[common] / mode_data[common]
        marker = 'o' if 'Zera' in mode_full else 's'
        ax.plot(speedup.index, speedup.values,
               marker=marker, label=mode_short,
               color=colors[mode_short], linewidth=2, markersize=6,
               markeredgecolor='white', markeredgewidth=0.5)
    
    ax.set_xlabel('log₂(NTT Size)')
    ax.set_ylabel('Speedup over CPU')
    ax.set_title('(b) GPU Speedup', fontweight='bold')
    ax.legend(loc='best', framealpha=0.95)
    ax.set_xticks([12, 14, 16, 18, 20, 22])
    ax.axhline(y=1, color='gray', linestyle='--', alpha=0.5)
    
    # === Panel C: Zera vs Kitsune with varying batch ===
    ax = axes[2]
    
    for log_size in [16, 18, 20]:
        subset_b = df_batch[df_batch['log_size'] == log_size]
        zera = subset_b[subset_b['mode'] == 'Zera (single-level GPU)'].set_index('batch_size')['time_ms']
        kitsune = subset_b[subset_b['mode'] == 'Kitsune (2-level parallelism)'].set_index('batch_size')['time_ms']
        
        common = zera.index.intersection(kitsune.index)
        ratio = zera[common] / kitsune[common]  # >1 means Kitsune faster
        
        ax.plot(ratio.index, ratio.values, 'o-', 
               label=f'2^{log_size}', linewidth=1.5, markersize=5)
    
    ax.axhline(y=1, color='red', linestyle='--', alpha=0.7, linewidth=1.5)
    ax.set_xlabel('Batch Size')
    ax.set_ylabel('Zera / Kitsune Time')
    ax.set_title('(c) 2-Level vs 1-Level', fontweight='bold')
    ax.legend(title='NTT size', loc='lower right', framealpha=0.95)
    ax.set_xticks([1, 4, 8, 16])
    ax.set_ylim(0.3, 1.6)
    
    # Add shaded regions
    ax.fill_between([0.5, 17], [1, 1], [1.6, 1.6], alpha=0.08, color='green')
    ax.fill_between([0.5, 17], [0.3, 0.3], [1, 1], alpha=0.08, color='blue')
    ax.text(12, 1.45, 'Kitsune wins', fontsize=8, color='darkgreen', ha='center')
    ax.text(12, 0.4, 'Zera wins', fontsize=8, color='darkblue', ha='center')
    
    plt.tight_layout()
    plt.savefig('ntt_ablation_paper.png', bbox_inches='tight')
    plt.savefig('ntt_ablation_paper.pdf', bbox_inches='tight')
    print("Saved: ntt_ablation_paper.png, ntt_ablation_paper.pdf")
    plt.close()
    
    # Print summary table
    print("\n=== Summary Table (batch=1) ===")
    print(f"{'NTT Size':<12} {'Zera (ms)':<12} {'Kitsune (ms)':<14} {'Tapir (ms)':<12} {'GPU Speedup':<12}")
    print("-" * 62)
    
    for log_size in sorted(df_scaling['log_size'].unique()):
        sub = df_scaling[(df_scaling['batch_size'] == 1) & (df_scaling['log_size'] == log_size)]
        zera = sub[sub['mode'] == 'Zera (single-level GPU)']['time_ms'].values
        kitsune = sub[sub['mode'] == 'Kitsune (2-level parallelism)']['time_ms'].values
        tapir = sub[sub['mode'] == 'Tapir (CPU multithreaded)']['time_ms'].values
        
        zera_val = zera[0] if len(zera) > 0 else float('nan')
        kitsune_val = kitsune[0] if len(kitsune) > 0 else float('nan')
        tapir_val = tapir[0] if len(tapir) > 0 else float('nan')
        speedup = tapir_val / min(zera_val, kitsune_val) if not np.isnan(tapir_val) else float('nan')
        
        print(f"2^{log_size:<9} {zera_val:<12.2f} {kitsune_val:<14.2f} {tapir_val:<12.2f} {speedup:<12.1f}x")


if __name__ == '__main__':
    create_paper_figure()
