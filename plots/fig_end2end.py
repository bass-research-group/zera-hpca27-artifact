#!/usr/bin/env python3
"""Fig. perf-end2end: Shockwave / Orion / Plonky3, styled after the published
figures/perf-end2end-three-panel.pdf (the original plotting script was not
found; this re-implementation matches its series, markers, legend and axes).

Usage: fig_end2end.py <shockwave.csv> <orion.csv> <plonky3.csv> <out-stem>

Inputs are the CSVs written by experiments/fig_end2end_*.sh (seconds), or the
published data in results/expected/.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sw_path, orion_path, p3_path, out = sys.argv[1:5]
OUT = Path(out)

# label -> (color, marker, facecolor, linestyle), in published legend order
STYLE = {
    "Rust (serial)":            ("tab:brown",  "o", "tab:brown",  "-"),
    "C++ Port (serial)":        ("tab:red",    "s", "none",       "--"),
    "C++ vanilla (serial)":     ("tab:red",    "s", "none",       "-"),
    "C++ vanilla (parallel)":   ("tab:purple", "*", "tab:purple", "--"),
    "Rust (parallel)":          ("tab:purple", "^", "tab:purple", "-"),
    "Zera CPU":                 ("tab:blue",   "D", "tab:blue",   "-"),
    "Zera GPU":                 ("tab:green",  "v", "tab:green",  "-"),
    "Handwritten CUDA":         ("tab:orange", "P", "tab:orange", "-"),
}


def load(p):
    try:
        return pd.read_csv(p)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None


def plot(ax, x, y, label):
    y = pd.to_numeric(y, errors="coerce") * 1000.0  # s -> ms
    if y.notna().any():
        c, m, f, ls = STYLE[label]
        ax.plot(x, y, label=label, color=c, marker=m, markerfacecolor=f, markersize=6, linestyle=ls)


def first(d, *cols):
    for c in cols:
        if c in d.columns and pd.to_numeric(d[c], errors="coerce").notna().any():
            return d[c]
    return None


plt.rcParams.update({"font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11,
                     "ytick.labelsize": 11, "legend.fontsize": 11})
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))

# (a) Shockwave: columns time-<impl>; published file uses opencilk/kitsune names
ax = axes[0]; d = load(sw_path)
if d is not None:
    n = d["n"]
    gpu = first(d, "time-zera_gpu")
    for label, col in [("Rust (serial)", first(d, "time-rust-serial")),
                       ("C++ Port (serial)", first(d, "time-serial")),
                       ("Rust (parallel)", first(d, "time-rust")),
                       ("Zera CPU", first(d, "time-zera_cpu", "time-opencilk")),
                       ("Zera GPU", gpu),
                       ("Handwritten CUDA", first(d, "time-cuda"))]:
        if col is not None:
            plot(ax, n, col, label)
    ax.set_xticks(n, [f"$2^{{{int(v)}}}$" for v in n])
ax.set_xlabel("(a) Shockwave", fontsize=14, labelpad=8)

# (b) Orion: logn, orion_1t, orion_20t, zera_cpu_20t, zera_gpu
ax = axes[1]; d = load(orion_path)
if d is not None:
    n = d["logn"]
    for label, col in [("C++ vanilla (serial)", "orion_1t"), ("C++ vanilla (parallel)", "orion_20t"),
                       ("Zera CPU", "zera_cpu_20t"), ("Zera GPU", "zera_gpu")]:
        if col in d:
            plot(ax, n, d[col], label)
    ax.set_xticks(n, [f"$2^{{{int(v)}}}$" for v in n])
ax.set_xlabel("(b) Orion", fontsize=14, labelpad=8)

# (c) Plonky3: long format; x = log2(trace rows) = log2(num_hashes) + 5
ax = axes[2]; d = load(p3_path)
if d is not None:
    if "log_trace_rows" not in d:
        d["log_trace_rows"] = d["log_num_hashes"] + 5
    w = d.pivot_table(index="log_trace_rows", columns="implementation", values="median_seconds")
    for label, col in [("Rust (serial)", "rust_serial"), ("C++ Port (serial)", "cpp_serial"),
                       ("Zera CPU", "cpp_parallel"), ("Rust (parallel)", "rust_parallel"),
                       ("Zera GPU", "cpp_gpu")]:
        if col in w:
            plot(ax, w.index, w[col], label)
    ax.set_xticks(w.index, [f"$2^{{{int(v)}}}$" for v in w.index])
ax.set_xlabel("(c) Plonky3", fontsize=14, labelpad=8)

for ax in axes:
    ax.set_yscale("log")
    ax.grid(True, which="major"); ax.grid(True, which="minor", axis="y", linestyle=":")
axes[0].set_ylabel("Proof generation time (ms)")

# one shared legend across the top, in the published order
handles = {}
for ax in axes:
    for h, l in zip(*ax.get_legend_handles_labels()):
        handles.setdefault(l, h)
order = [l for l in STYLE if l in handles]
fig.legend([handles[l] for l in order], order, loc="upper center", ncol=len(order),
           frameon=True, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.9))
for ext in ("pdf", "png"):
    fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
print(f"wrote {OUT}.pdf")
