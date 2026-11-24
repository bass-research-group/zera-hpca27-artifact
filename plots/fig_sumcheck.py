#!/usr/bin/env python3
"""Fig. hyrax-perf: sumcheck prover time. Port of chengyuan_bench/plot.ipynb cell 6.
Usage: fig_sumcheck.py <in.csv> <out-stem>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sc = pd.read_csv(sys.argv[1]).apply(pd.to_numeric, errors="coerce")
OUT = Path(sys.argv[2])

plt.rcParams.update({"font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 10})
legend = [
    ("spartan-zera-serial", "Zera serial",      "tab:red",    "s", "none"),
    ("spartan-icicle-cpu",  "ICICLE CPU",       "tab:brown",  "o", "tab:brown"),
    ("spartan-zera-cpu",    "Zera CPU (ours)",  "tab:blue",   "D", "tab:blue"),
    ("spartan-icicle-gpu",  "ICICLE GPU",       "tab:purple", "^", "tab:purple"),
    ("spartan-zera-gpu",    "Zera GPU (ours)",  "tab:green",  "v", "tab:green"),
    ("spartan-cuda-gpu",    "Handwritten CUDA", "tab:orange", "P", "tab:orange"),
]
fig, ax = plt.subplots(figsize=(6, 3))
for col, label, color, marker, mfc in legend:
    if col in sc.columns and sc[col].notna().any():
        ax.plot(sc["n"], sc[col], label=label, color=color, marker=marker, markersize=7, markerfacecolor=mfc)
ax.set_yscale("log")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, borderaxespad=0)
ax.set_xticks(sc["n"], [f"$2^{{{int(n)}}}$" for n in sc["n"]])
ax.set_xlabel("Number of input constraints")
ax.set_ylabel("Proof generation time (s)")
ax.grid(True); ax.grid(True, which="minor", axis="y", linestyle=":")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300)
print(f"wrote {OUT}.pdf")
