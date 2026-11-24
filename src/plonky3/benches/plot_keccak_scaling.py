#!/usr/bin/env python3
"""Keccak trace+prove scaling plot in zera-icicle-benchmarks chengyuan style."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV = HERE / "keccak_trace_prove_2026-07-30.csv"

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8,
})

# Match chengyuan_bench/plot.ipynb proof-generation legend (colors/markers).
# CSV implementation -> (label, color, marker, markerfacecolor)
SERIES = [
    ("rust_serial",   "Rust (single-threaded)", "tab:brown",  "o", "tab:brown"),
    ("cpp_serial",    "C++ (single-threaded)",  "tab:red",    "s", "tab:red"),
    ("rust_parallel", "Rust (multi-threaded)",  "tab:purple", "^", "tab:purple"),
    ("cpp_parallel",  "Zera CPU (ours)",        "tab:blue",   "D", "tab:blue"),
    ("cpp_gpu",       "Zera GPU (ours)",        "tab:green",  "v", "tab:green"),
]

MARKER_SIZE = 7

df = pd.read_csv(CSV)
wide = (
    df.pivot_table(
        index="log_num_hashes",
        columns="implementation",
        values="median_seconds",
        aggfunc="min",
    )
    .sort_index()
    .reset_index()
)

fig, ax = plt.subplots(figsize=(6, 3))
for impl, label, color, marker, mfc in SERIES:
    ax.plot(
        wide["log_num_hashes"],
        wide[impl],
        label=label,
        color=color,
        marker=marker,
        markersize=MARKER_SIZE,
        markerfacecolor=mfc,
    )

ax.set_yscale("log")
ax.legend()
ax.set_xticks(
    wide["log_num_hashes"],
    [f"$2^{{{int(n)}}}$" for n in wide["log_num_hashes"]],
)
ax.set_xlabel("Number of hashes")
ax.set_ylabel("Trace + prove time (s)")
ax.grid(True)
ax.grid(True, which="minor", axis="y", linestyle=":")
fig.tight_layout()

for ext in ("pdf", "png"):
    out = HERE / f"keccak_trace_prove_scaling.{ext}"
    fig.savefig(out, dpi=300)
    print(f"wrote {out}")
