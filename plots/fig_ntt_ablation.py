#!/usr/bin/env python3
"""Batched NTT ablation plot using the end-to-end figure style."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

CSV = Path(sys.argv[1])
OUT = Path(sys.argv[2])  # output stem, no extension

plt.rcParams.update({
    "font.family": ["IBM Plex Sans", "DejaVu Sans"],
    "figure.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
})

df = pd.read_csv(CSV)
df = df[df["log_n"] != 14].reset_index(drop=True)

# Ablation ladder (CPU / Radix-64 / VEC_MEM dropped).
# Naming: Kitsune baseline → CHP (1-level parallel) → +TLP → +VMA → CUDA/ICICLE.
# (col, label, color, marker, markerfacecolor, linestyle)
SERIES = [
    ("radix2_ss_ms",  "Kitsune",          "tab:brown",  "o", "tab:brown", "-"),
    ("radix2_ms",     "CHP",              "tab:pink",   "^", "tab:pink",  "-"),
    ("twolevel_ms",   "CHP+TLP",          "tab:blue",   "v", "tab:blue",  "-"),
    ("vec_cumath_ms", "CHP+TLP+VMA",      "tab:green",  "X", "tab:green", "-"),
    ("cuda_ms",       "Handwritten CUDA", "tab:orange", "P", "tab:orange", "-"),
    ("icicle_ms",     "ICICLE",           "tab:olive",  "h", "none",      "--"),
]

MARKER_SIZE = 7


def make(legend):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for col, label, color, marker, mfc, ls in legend:
        source = f"{col}_source"
        series = [(label, df[col], ls)]
        if source in df:
            series = [
                (label, df[col].where(df[source] == "measured"), "-"),
                (f"{label} (recorded)", df[col].where(df[source] == "recorded"), "--"),
            ]
        for name, values, style in series:
            if values.notna().any():
                ax.plot(df["log_n"], values, label=name, color=color, marker=marker,
                        markersize=MARKER_SIZE, markerfacecolor=mfc, linestyle=style)
    ax.set_yscale("log")
    ax.legend(loc="upper left", framealpha=0.95, ncols=2)
    ax.set_xticks(df["log_n"], [f"$2^{{{int(n)}}}$" for n in df["log_n"]])
    ax.set_xlabel("NTT size")
    ax.set_ylabel("Time per batched call (ms)")
    ax.grid(True)
    ax.grid(True, which="minor", axis="y", linestyle=":")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        out = OUT.with_suffix(f".{ext}")
        fig.savefig(out, dpi=300)
        print(f"wrote {out}")
    plt.close(fig)


make(SERIES)
