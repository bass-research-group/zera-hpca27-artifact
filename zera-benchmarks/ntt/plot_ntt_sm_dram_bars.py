#!/usr/bin/env python3
"""Two-panel bar chart: SM busy (%) and DRAM bandwidth (GB/s)."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV = HERE / "ablation_smutil_membw_2p16_b20.csv"

# Values are SM throughput (sm__throughput); labeled "SM busy" in the figure.
NAME = {
    "Radix-2 single stream": "Kitsune",
    "1LP Radix-2": "CHP",
    "2LP": "CHP+TLP",
    "VEC_MEM-CUMATH": "CHP+TLP+VMA",
}
ORDER = ["Kitsune", "CHP", "CHP+TLP", "CHP+TLP+VMA"]

df = pd.read_csv(CSV)
df = df[df["variant"].isin(NAME)].copy()
df["label"] = df["variant"].map(NAME)
df = df.set_index("label").loc[ORDER]

variants = ORDER
sm_busy = df["sm_tput_pct"].tolist()  # labeled SM busy
dram = df["dram_gbps"].tolist()

plt.rcParams.update({
    "font.size": 14,
    "axes.labelsize": 14,
    "axes.titlesize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "figure.dpi": 300,
})

x = np.arange(len(variants))
n = len(variants)
# Distinct shades within blue / orange families (light → dark across variants)
blues = plt.cm.Blues(np.linspace(0.40, 0.85, n))
oranges = plt.cm.Oranges(np.linspace(0.40, 0.85, n))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.6))

ax1.bar(x, sm_busy, color=blues, edgecolor="white", linewidth=0.4, width=0.65)
ax1.set_ylabel("SM busy (%)")
ax1.set_xticks(x, variants, rotation=15, ha="right")
ax1.set_ylim(0, 100)
ax1.grid(True, axis="y", linestyle=":", alpha=0.7)
ax1.set_axisbelow(True)
ax1.set_title("(a) SM busy %", fontsize=15)

ax2.bar(x, dram, color=oranges, edgecolor="white", linewidth=0.4, width=0.65)
ax2.set_ylabel("DRAM bandwidth (GB/s)")
ax2.set_xticks(x, variants, rotation=15, ha="right")
ax2.set_ylim(0, 1000)
ax2.grid(True, axis="y", linestyle=":", alpha=0.7)
ax2.set_axisbelow(True)
ax2.set_title("(b) DRAM bandwidth", fontsize=15)

fig.tight_layout()
for stem in ("ntt_sm_tput_dram_bars", "ntt_sm_tput_dram_bars_2p16"):
    for ext in ("pdf", "png"):
        out = HERE / f"{stem}.{ext}"
        fig.savefig(out, dpi=300)
        print(f"wrote {out}")

print("\nData (2^16, batch=20):")
for v, s, d in zip(variants, sm_busy, dram):
    print(f"  {v:14s}  SM busy={s:5.1f}%  DRAM={d:6.1f} GB/s")
