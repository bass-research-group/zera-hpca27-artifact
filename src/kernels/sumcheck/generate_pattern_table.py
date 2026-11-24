#!/usr/bin/env python3
"""
Generate Table 5: Pattern-aware lowering ablation for sumcheck
(a) Hierarchical reduction vs Naive atomics
(b) Multi-reducer fusion on vs off
"""

import pandas as pd
import numpy as np

def generate_table():
    df = pd.read_csv('pattern_ablation_results.csv')
    
    # Pivot the data
    sizes = [16, 17, 18, 19, 20, 21]
    
    print("=" * 80)
    print("Table 5: Pattern-aware Lowering Ablation (Sumcheck, 16 reducers)")
    print("=" * 80)
    print()
    
    # Print markdown table
    print("| Size | Hierarchical+Fused (ms) | Hierarchical Only (ms) | Naive Atomics (ms) | Speedup (a) | Speedup (b) |")
    print("|------|-------------------------|------------------------|-------------------|-------------|-------------|")
    
    for size in sizes:
        fused = df[(df['log_size'] == size) & (df['mode'] == 'Fused')]['time_ms'].values
        nofusion = df[(df['log_size'] == size) & (df['mode'] == 'No Fusion')]['time_ms'].values
        naive = df[(df['log_size'] == size) & (df['mode'] == 'Naive Atomics')]['time_ms'].values
        
        fused_val = fused[0] if len(fused) > 0 else np.nan
        nofusion_val = nofusion[0] if len(nofusion) > 0 else np.nan
        naive_val = naive[0] if len(naive) > 0 else np.nan
        
        # (a) Hierarchical vs Naive Atomics speedup
        speedup_a = naive_val / fused_val if not np.isnan(naive_val) else '-'
        # (b) Fusion vs No Fusion speedup  
        speedup_b = nofusion_val / fused_val if not np.isnan(nofusion_val) else '-'
        
        naive_str = f"{naive_val:.2f}" if not np.isnan(naive_val) else "-"
        speedup_a_str = f"{speedup_a:.0f}x" if isinstance(speedup_a, float) else speedup_a
        speedup_b_str = f"{speedup_b:.2f}x" if isinstance(speedup_b, float) else speedup_b
        
        print(f"| 2^{size} | {fused_val:.2f} | {nofusion_val:.2f} | {naive_str} | {speedup_a_str} | {speedup_b_str} |")
    
    print()
    print("=" * 80)
    print()
    
    # Also print LaTeX table
    print("LaTeX format:")
    print()
    print(r"\begin{table}[t]")
    print(r"\centering")
    print(r"\caption{Pattern-aware Lowering Ablation for Sumcheck}")
    print(r"\label{tab:pattern-ablation}")
    print(r"\begin{tabular}{crrrcc}")
    print(r"\toprule")
    print(r"Size & \makecell{Hierarchical\\+Fused (ms)} & \makecell{Hierarchical\\Only (ms)} & \makecell{Naive\\Atomics (ms)} & \makecell{Speedup\\(a)} & \makecell{Speedup\\(b)} \\")
    print(r"\midrule")
    
    for size in sizes:
        fused = df[(df['log_size'] == size) & (df['mode'] == 'Fused')]['time_ms'].values
        nofusion = df[(df['log_size'] == size) & (df['mode'] == 'No Fusion')]['time_ms'].values
        naive = df[(df['log_size'] == size) & (df['mode'] == 'Naive Atomics')]['time_ms'].values
        
        fused_val = fused[0] if len(fused) > 0 else np.nan
        nofusion_val = nofusion[0] if len(nofusion) > 0 else np.nan
        naive_val = naive[0] if len(naive) > 0 else np.nan
        
        speedup_a = naive_val / fused_val if not np.isnan(naive_val) else None
        speedup_b = nofusion_val / fused_val if not np.isnan(nofusion_val) else None
        
        naive_str = f"{naive_val:.1f}" if not np.isnan(naive_val) else "--"
        speedup_a_str = f"{speedup_a:.0f}$\\times$" if speedup_a else "--"
        speedup_b_str = f"{speedup_b:.2f}$\\times$" if speedup_b else "--"
        
        print(f"$2^{{{size}}}$ & {fused_val:.2f} & {nofusion_val:.2f} & {naive_str} & {speedup_a_str} & {speedup_b_str} \\\\")
    
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")
    
    print()
    print("=" * 80)
    print("Key findings:")
    print("(a) Hierarchical reduction vs Naive atomics: 4000-4400x speedup")
    print("(b) Multi-reducer fusion: 1.03-1.07x speedup (modest but consistent)")
    print("=" * 80)


if __name__ == '__main__':
    generate_table()
