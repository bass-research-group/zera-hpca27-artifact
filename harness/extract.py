#!/usr/bin/env python3
"""Turn a benchmark's raw output into "log_n ms" lines.

  extract.py csv FILE LOG_COL MS_COL [COL=VALUE ...]
      CSV with a header row; keep rows matching every COL=VALUE filter.
  extract.py ws FILE LOG_COL MS_COL [COL=VALUE ...]
      Whitespace-separated table whose header row contains LOG_COL.
  extract.py samples FILE
      Lines "sample,LOG_N,I,MS" (cuZK's harness): median per LOG_N.
  extract.py regex FILE REGEX
      Named groups k (log_n) or n (size, a power of two) and ms; mean per
      size when a size repeats.
"""
import csv, re, statistics, sys
from collections import defaultdict


def filters(args):
    return [a.split("=", 1) for a in args]


def emit(vals):
    if not vals:
        sys.exit("no matching results")
    for k in sorted(vals):
        print(f"{k} {vals[k]:.4f}")


mode, path = sys.argv[1], sys.argv[2]
text = open(path, errors="replace").read()
vals = {}
if mode in ("csv", "ws"):
    log_col, ms_col, flt = sys.argv[3], sys.argv[4], filters(sys.argv[5:])
    if mode == "csv":
        lines = [l for l in text.splitlines() if l.count(",") >= 2]
        rows = list(csv.DictReader(lines))
    else:
        lines = text.splitlines()
        start = next(i for i, l in enumerate(lines) if log_col in l.split())
        head = lines[start].split()
        rows = [dict(zip(head, l.split())) for l in lines[start + 1:]
                if len(l.split()) == len(head) and l.split()[0].isdigit()]
    for r in rows:
        if all(r.get(c) == v for c, v in flt) and r.get(log_col, "").isdigit():
            vals[int(r[log_col])] = float(r[ms_col])
elif mode == "samples":
    per = defaultdict(list)
    for m in re.finditer(r"^sample,(\d+),\d+,([\d.]+)$", text, re.M):
        per[int(m.group(1))].append(float(m.group(2)))
    vals = {k: statistics.median(v) for k, v in per.items()}
elif mode == "regex":
    per = defaultdict(list)
    for m in re.finditer(sys.argv[3], text, re.M):
        g = m.groupdict()
        k = int(g["k"]) if g.get("k") else int(g["n"]).bit_length() - 1
        per[k].append(float(g["ms"]))
    vals = {k: statistics.mean(v) for k, v in per.items()}
else:
    sys.exit(__doc__)
emit(vals)
