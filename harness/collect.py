#!/usr/bin/env python3
"""Print measured results next to the paper's values.

  harness/collect.py results/RUN_ID            # every table in a run
  harness/collect.py results/RUN_ID --csv out.csv

For each table column and size: the paper's value, the measured value and
their ratio (measured / paper), or the reason a column has no measurement.
"""
import argparse, csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
TITLES = {"table7": "Table VII: NTT GPU time (ms)",
          "table8": "Table VIII: Merkle tree construction (ms), BN254",
          "table9": "Table IX: MSM time (ms)"}

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--csv")
a = ap.parse_args()

paper = {}
order = defaultdict(list)
for r in csv.DictReader(open(HERE / "paper_values.csv")):
    paper[r["table"], r["column"], int(r["log_n"])] = r["ms"]
    if r["column"] not in order[r["table"]]:
        order[r["table"]].append(r["column"])

measured, status = {}, {}
for f in sorted(Path(a.run).glob("*/rows.csv")):
    for r in csv.DictReader(open(f)):
        key = r["table"], r["column"]
        if r["status"] == "ok":
            measured[key + (int(r["log_n"]),)] = float(r["ms"])
            status[key] = ("ok", r["source"])
        else:
            status.setdefault(key, (r["status"], r["source"]))

out = []
for table, cols in order.items():
    sizes = sorted({k for (t, _, k) in paper if t == table})
    print(f"\n{TITLES[table]}")
    print(f"  {'column':28s}" + "".join(f"{'2^%d' % k:>22s}" for k in sizes))
    for c in cols:
        st, why = status.get((table, c), ("not run", ""))
        cells = []
        for k in sizes:
            p = paper.get((table, c, k), "")
            m = measured.get((table, c, k))
            ratio = f"{m / float(p):.2f}x" if m is not None and p else ""
            mtxt = f"{m:.2f}" if m is not None else "-"
            cells.append(f"{p or 'x':>7s} {mtxt:>7s} {ratio:>6s}")
            out.append([table, c, k, p, "" if m is None else f"{m:.4f}", ratio.rstrip("x"), st, why])
        note = "" if st == "ok" else f"  [{st}: {why}]"
        print(f"  {c:28s}" + "".join(f"{x:>22s}" for x in cells) + note)
print("\nEach cell: paper  measured  measured/paper.")

if a.csv:
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["table", "column", "log_n", "paper_ms", "measured_ms", "ratio", "status", "source"])
        w.writerows(out)
