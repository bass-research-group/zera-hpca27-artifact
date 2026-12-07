#!/usr/bin/env python3
"""Run the Shockwave prover (`cu-zksnark test "Spartan proof"`) and collect the
`spartan_prove` timer, mirroring src/shockwave/benchmarks/utils.py.

Usage: run_shockwave.py --out OUT.csv --ns 16 17 ... --runs 10
                        --variant name:/path/to/cu-zksnark[:ENV=V[,ENV=V]] ...
Writes one row per (variant, n, run) to OUT_raw.csv, minima to OUT.csv and means to OUT_mean.csv.
A variant with RUST=1 in its env is the Rust reference (baselines/shockwave-rs,
profiler binary `snark`, timer `SNARK::prove`), as
src/shockwave/benchmarks/utils.py:run_benchmark_rust_once.
--merge keeps the columns/rows of other variants already in the output files.
"""
import argparse, csv, os, re, statistics, subprocess, sys
from pathlib import Path
from table_xi import PASSED

TIMER = re.compile(r"spartan_prove \((?P<t>\d+\.\d+)s,")
VERIFY_TIMER = re.compile(r"\bspartan_verify \(\d+\.\d+s[,)]")
# Rust Spartan: "* SNARK::prove 1.234567s" (Rust Duration Debug: s / ms / µs / ns)
RUST_DURATION = r"\s*(?P<t>\d+(?:\.\d+)?)(?P<u>s|ms|µs|us|ns)\b"
RUST_TIMER = re.compile(r"SNARK::prove" + RUST_DURATION)
RUST_VERIFY_TIMER = re.compile(r"SNARK::verify" + RUST_DURATION)
UNIT = {"s": 1.0, "ms": 1e-3, "µs": 1e-6, "us": 1e-6, "ns": 1e-9}
# spark_hyrax = the batched cubic sumcheck in SPARK's Hyrax step; the published
# sumcheck figure (hyrax-perf) plots this phase timer.
HYRAX = re.compile(r"spark_hyrax \((?P<t>\d+\.\d+)s,")
LAST_HYRAX = [float("nan")]
ANSI = re.compile(r"\x1b\[[0-9;]*[mK]")


def run_once(binary, env, n):
    env = dict(env)
    pin = env.pop("TASKSET", None)
    rust = env.pop("RUST", None) == "1"
    e = os.environ | env | {"SPARTAN_N": str(n)}
    cmd = (["taskset", "-c", pin] if pin else []) + ([binary] if rust else [binary, "test", "Spartan proof"])
    for attempt in range(2):  # the original harness retries a failed run once
        p = subprocess.run(cmd, env=e, text=True,
                           capture_output=True, cwd=Path(binary).parent)
        clean = ANSI.sub("", p.stdout + p.stderr)
        if rust:
            times = [float(m["t"]) * UNIT[m["u"]] for m in RUST_TIMER.finditer(clean)]
            verified = len(RUST_VERIFY_TIMER.findall(clean)) == 1
        else:
            times = [float(m["t"]) for m in TIMER.finditer(clean)]
            verified = len(VERIFY_TIMER.findall(clean)) == 1 and PASSED.search(clean) is not None
        hy = [float(m["t"]) for m in HYRAX.finditer(clean)]
        LAST_HYRAX[0] = hy[0] if hy else float("nan")
        if p.returncode == 0 and len(times) == 1 and verified:
            return times[0]
        print(f"  {binary} n={n}: rc={p.returncode}, timers={len(times)}, verified={verified} "
              f"(attempt {attempt + 1})", file=sys.stderr)
    print(clean[-4000:], file=sys.stderr)
    sys.exit(f"failed to measure {binary}, n={n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ns", type=int, nargs="+", required=True)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--warmup-n", type=int, default=20)
    ap.add_argument("--variant", action="append", required=True)
    ap.add_argument("--merge", action="store_true", help="keep other variants already in the output files")
    a = ap.parse_args()

    variants = []
    for v in a.variant:
        name, binary, *rest = v.split(":", 2)
        binary = str(Path(binary).resolve())   # run_once changes into its directory
        env = dict(kv.split("=", 1) for kv in re.split(r",(?=[A-Za-z_]\w*=)", rest[0])) if rest and rest[0] else {}
        if not Path(binary).is_file():
            sys.exit(f"requested variant {name}: {binary} not built")
        variants.append((name, binary, env))

    out = Path(a.out)
    raw = out.with_name(out.stem + "_raw.csv")
    rows = []
    hyrax_rows = []
    for name, binary, env in variants:
        print(f"[{name}] warm-up x3 at n={a.warmup_n}", file=sys.stderr)
        for _ in range(3):
            run_once(binary, env, a.warmup_n)
        for n in a.ns:
            for r in range(a.runs):
                t = run_once(binary, env, n)
                rows.append((name, n, r, t))
                hyrax_rows.append((name, n, r, LAST_HYRAX[0]))
                print(f"[{name}] n={n} run={r} {t:.6f}s", file=sys.stderr)
    names = [v[0] for v in variants]
    if a.merge and raw.exists():
        with raw.open() as f:
            keep = [r for r in csv.reader(f)][1:]
        rows = [tuple(r) for r in keep if r and r[0] not in names] + rows
    with raw.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["variant", "n", "run", "seconds"]); w.writerows(rows)

    def table(path, cols):  # cols: {"time-<variant>": {n: value}}; merges with an existing file
        if a.merge and path.exists():
            new = set(cols)
            with path.open() as f:
                for r in csv.DictReader(f):
                    for c, v in r.items():
                        if c != "n" and c not in new:
                            cols.setdefault(c, {})[int(r["n"])] = v
        ns = sorted({int(n) for c in cols.values() for n in c} | set(a.ns))
        with path.open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["n"] + list(cols))
            for n in ns:
                w.writerow([n] + [cols[c].get(n, "NA") for c in cols])

    def agg_cols(src, agg):
        cols = {}
        for v in names:
            cols[f"time-{v}"] = {}
            for n in a.ns:
                xs = [float(t) for (vn, nn, _, t) in src if vn == v and int(nn) == n and float(t) == float(t)]
                cols[f"time-{v}"][n] = f"{agg(xs):.6f}" if xs else "NA"
        return cols

    table(out.with_name(out.stem + "_spark_hyrax.csv"), agg_cols(hyrax_rows, min))
    # OUT.csv holds the minimum for the end-to-end figure. OUT_mean.csv
    # holds the mean for the memory ablation.
    for path, agg in ((out, min), (out.with_name(out.stem + "_mean.csv"), statistics.mean)):
        table(path, agg_cols(rows, agg))


if __name__ == "__main__":
    main()
