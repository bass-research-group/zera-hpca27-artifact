#!/usr/bin/env python3
"""
NTT Ablation: Kitsune vs Zera (without Tapir)
Scaling curve from 2^12 to 2^22, batch=1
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
    'axes.linewidth': 0.8,
})

def create_figure():
    df = pd.read_csv('ablation_results.csv')
    
    # Filter out Tapir
    df = df[~df['mode'].str.contains('Tapir')]
    
    # Rename for cleaner labels
    df['mode'] = df['mode'].replace({
        'Zera (2-level parallelism)': 'Zera',
        'Kitsune (single-level GPU)': 'Kitsune',
    })
    
    colors = {
        'Kitsune': '#e74c3c',      # Red
        'Zera': '#3498db',          # Blue
    }
    
    markers = {
        'Kitsune': '^',
        'Zera': 's',
    }
    
    fig, ax = plt.subplots(1, 1, figsize=(7, 5))
    
    # Filter for batch_size=1
    subset = df[df['batch_size'] == 1]
    
    for mode in ['Kitsune', 'Zera']:
        mode_data = subset[subset['mode'] == mode].sort_values('log_size')
        if len(mode_data) == 0:
            continue
        ax.plot(mode_data['log_size'], mode_data['time_ms'],
               marker=markers.get(mode, 'o'), 
               label=mode,
               color=colors.get(mode, 'gray'), 
               linewidth=2.5, 
               markersize=8,
               markeredgecolor='white', 
               markeredgewidth=0.8)
    
    ax.set_xlabel('log₂(NTT Size)')
    ax.set_ylabel('Time (ms)')
    ax.set_title('NTT Scaling (batch=1)', fontweight='bold')
    ax.set_yscale('log')
    ax.legend(loc='upper left', framealpha=0.95)
    ax.set_xticks([12, 14, 16, 18, 20, 22])
    
    plt.tight_layout()
    plt.savefig('ntt_ablation_notapir.png', bbox_inches='tight')
    plt.savefig('ntt_ablation_notapir.pdf', bbox_inches='tight')
    print("Saved: ntt_ablation_notapir.png, ntt_ablation_notapir.pdf")
    plt.close()
    
    # Print summary table
    print("\n=== Summary Table (batch=1) ===")
    print(f"{'NTT Size':<12} {'Kitsune (ms)':<14} {'Zera (ms)':<12} {'Speedup':<10}")
    print("-" * 48)
    
    for log_size in sorted(df['log_size'].unique()):
        sub = df[(df['batch_size'] == 1) & (df['log_size'] == log_size)]
        kitsune = sub[sub['mode'] == 'Kitsune']['time_ms'].values
        zera = sub[sub['mode'] == 'Zera']['time_ms'].values
        
        kitsune_val = kitsune[0] if len(kitsune) > 0 else float('nan')
        zera_val = zera[0] if len(zera) > 0 else float('nan')
        
        speedup = zera_val / kitsune_val if not np.isnan(kitsune_val) else float('nan')
        
        print(f"2^{log_size:<9} {kitsune_val:<14.3f} {zera_val:<12.3f} {speedup:<10.2f}x")


if __name__ == '__main__':
    create_figure()
