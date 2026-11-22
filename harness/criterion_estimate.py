#!/usr/bin/env python3
"""Print "log_n ms lower upper" for Criterion results.

  criterion_estimate.py CRITERION_DIR 'NTT/kernel_2__{k}'

The paper's sppark numbers match Criterion's headline estimate (the slope for
iterated benchmarks, else the mean), so that is the value reported; the
confidence interval is printed alongside.
"""
import json, re, sys
from pathlib import Path

root, pattern = Path(sys.argv[1]), sys.argv[2]
regex = re.compile("^" + re.escape(pattern).replace(r"\{k\}", r"(\d+)") + "$")
found = []
for est in root.glob("**/new/estimates.json"):
    bench = est.parent.parent.relative_to(root).as_posix()
    m = regex.match(bench)
    if not m:
        continue
    e = json.loads(est.read_text())
    pick = e.get("slope") or e["mean"]
    to_ms = 1e-6  # Criterion stores nanoseconds
    ci = pick["confidence_interval"]
    found.append((int(m.group(1)), pick["point_estimate"] * to_ms,
                  ci["lower_bound"] * to_ms, ci["upper_bound"] * to_ms))
for k, v, lo, hi in sorted(found):
    print(f"{k} {v:.4f} {lo:.4f} {hi:.4f}")
if not found:
    sys.exit(f"no criterion results matching {pattern} under {root}")
