#!/usr/bin/env python3
"""Fig. hyrax-perf: batched cubic SumCheck time in the Hyrax phase.
Usage: fig_sumcheck.py <in.csv> <out-stem>"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

data = pd.read_csv(sys.argv[1])
sc = data.apply(pd.to_numeric, errors="coerce")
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
    if col not in sc:
        continue
    source = f"{col}_source"
    series = [(label, sc[col], "-")]
    if source in data:
        series = [
            (label, sc[col].where(data[source] == "measured"), "-"),
            (f"{label} (recorded)", sc[col].where(data[source] == "recorded"), "--"),
        ]
    for name, values, style in series:
        if values.notna().any():
            ax.plot(sc["n"], values, label=name, color=color, marker=marker,
                    markersize=7, markerfacecolor=mfc, linestyle=style)
ax.set_yscale("log")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, borderaxespad=0)
ax.set_xticks(sc["n"], [f"$2^{{{int(n)}}}$" for n in sc["n"]])
ax.set_xlabel("Number of input constraints")
ax.set_ylabel("Hyrax SumCheck time (s)")
ax.grid(True); ax.grid(True, which="minor", axis="y", linestyle=":")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300)
print(f"wrote {OUT}.pdf")
