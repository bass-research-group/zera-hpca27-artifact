#!/usr/bin/env python3
"""Fig. memory-opt: slowdown without Zera GPU memory optimizations (Shockwave).
Port of chengyuan_bench/memory.ipynb cell 1, styled as figures/ablation-memory.pdf.
Usage: fig_memory.py <in.csv> <out-stem>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1]).groupby("n").mean().reset_index()
OUT = Path(sys.argv[2])
plt.rcParams.update({"figure.dpi": 300, "axes.labelsize": 8, "axes.titlesize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6,
                     "hatch.linewidth": 0.6})
legend = [   # labels / colours / hatches as in the paper
    ("time-kitsune",   "Zera-GPU (ours)",               "tab:orange", "//"),
    ("time-no-malloc", "w/o small allocation pooling",  "tab:red",    "\\\\"),
    ("time-no-memops", "w/o memory ops specialization", "tab:purple", "--"),
    ("time-neither",   "w/o either",                    "tab:green",  ".."),
]
fig, ax = plt.subplots(figsize=(3.5, 2))
x = np.asarray(df["n"])
width = 0.8 / len(legend)
for i, (col, label, color, hatch) in enumerate(legend):
    ax.bar(x + (i - (len(legend) - 1) / 2) * width, df[col] / df["time-kitsune"], width,
           label=label, color=color, hatch=hatch, edgecolor="black", linewidth=0.3)
ax.legend(loc="upper left")
ax.set_xticks(df["n"], [f"$2^{{{int(n)}}}$" for n in df["n"]])
ax.set_xlabel("Number of input constraints")
ax.set_ylabel("Slowdown")
ax.set_yticks(np.arange(0.8, 2.01, 0.2))
ax.set_ylim(0.8, 2)
ax.grid(True, which="major", axis="y")
ax.set_axisbelow(True)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}.{ext}", dpi=300)
print(f"wrote {OUT}.pdf")
