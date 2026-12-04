#!/usr/bin/env python3
"""Turn raw experiment output into the paper's table layout, and compare runs
with the published values.

  make_tables.py ntt      <raw.csv>  <out.csv>
  make_tables.py merkle   <raw.csv>  <out.csv>
  make_tables.py msm      <raw.csv>  <out.csv>
  make_tables.py sumcheck <parts_dir> <out.csv>
  make_tables.py compare  [results_dir]      # prints run-vs-expected ratios
  make_tables.py latex    [results_dir] [out_dir]   # paper-layout .tex tables

Recorded baseline values are labeled per cell and starred in comparisons.
"""
import csv, math, sys
from pathlib import Path
from statistics import geometric_mean

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results" / "expected"
ICICLE_COLUMNS = {"bn254_b1_icicle", "bn254_b16_icicle", "blake3_gpu_icicle",
                  "spartan-icicle-cpu", "spartan-icicle-gpu"}
SHOCKWAVE_GPUS = [
    ("RTX 3080 (Mobile)", "rtx3080_mobile_s"),
    ("A2000 Ada", "a2000_ada_s"),
    ("A4000 Ada", "a4000_ada_s"),
    ("RTX 5080", "rtx5080_s"),
]
SHOCKWAVE_GPU_COLUMNS = {
    "rtx 3080 (mobile)": "rtx3080_mobile_s",
    "rtx 3080 laptop gpu": "rtx3080_mobile_s",
    "a2000 ada": "a2000_ada_s",
    "rtx 2000 ada generation": "a2000_ada_s",
    "a4000 ada": "a4000_ada_s",
    "rtx 4000 ada generation": "a4000_ada_s",
    "rtx 5080": "rtx5080_s",
}


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    print(f"wrote {path}")


def pivot(raw, expected_name, key_fn, out):
    """key_fn(row) -> (log_n, column) ; value from row['ms'|'ms_per_call']."""
    exp = read(EXP / expected_name)
    header = list(exp[0].keys())
    table = {r[header[0]]: dict(r) for r in exp}
    filled = {k: {c: "NA" for c in header[1:]} for k in table}
    sources = [f"{c}_source" for c in header[1:] if c in ICICLE_COLUMNS]
    for r in read(raw):
        lg, col = key_fn(r)
        val = r.get("ms") or r.get("ms_per_call") or "NA"
        if lg in filled and col in filled[lg]:
            if col in ICICLE_COLUMNS:
                if val == "LICENSE":
                    filled[lg][col] = table[lg][col]
                    filled[lg][f"{col}_source"] = "recorded"
                    continue
                filled[lg][f"{col}_source"] = "measured"
            filled[lg][col] = _fmt(val)
    write(out, header + sources, [
        [k] + [filled[k].get(c, "") for c in header[1:] + sources]
        for k in sorted(filled, key=int)
    ])


def _fmt(v):
    try:
        return f"{float(v):.4g}"
    except ValueError:
        return v


def ntt(raw, out):
    pivot(raw, "tab_ntt.csv",
          lambda r: (r["log_n"], f"{r['field']}_b{r['batch']}_{r['impl']}"), out)


def merkle(raw, out):
    import math as _m
    pivot(raw, "tab_merkle.csv",
          lambda r: (str(int(_m.log2(int(r["leaves"])))), f"{r['hash']}_{r['device']}_{r['impl']}"), out)


def msm(raw, out):
    pivot(raw, "tab_msm.csv",
          lambda r: (r["log_n"], f"{r['curve']}_{r['device']}_{r['impl']}"), out)


def sumcheck(parts, out):
    exp = read(EXP / "fig_sumcheck.csv")
    header = list(exp[0].keys())
    sources = [f"{c}_source" for c in header[1:] if c in ICICLE_COLUMNS]
    vals = {r["n"]: {
        **{c: (r[c] if c in ICICLE_COLUMNS else "NA") for c in header[1:]},
        **{source: "recorded" for source in sources},
    } for r in exp}
    for p in Path(parts).glob("*.csv"):
        for r in read(p):
            for c, v in r.items():
                if c != "n" and r["n"] in vals and c in vals[r["n"]]:
                    vals[r["n"]][c] = v
                    if c in ICICLE_COLUMNS:
                        vals[r["n"]][f"{c}_source"] = "measured"
    write(out, header + sources, [
        [n] + [vals[n][c] for c in header[1:] + sources] for n in sorted(vals, key=int)
    ])


def _long_to_wide(rows):
    """Plonky3 report: one row per (size, implementation) -> one row per size."""
    wide = {}
    for r in rows:
        wide.setdefault(r["log_num_hashes"], {"log_num_hashes": r["log_num_hashes"]})[r["implementation"]] = r["median_seconds"]
    return list(wide.values())


def _shockwave_gpu_column(gpu):
    model = gpu.casefold().removeprefix("nvidia ").removeprefix("geforce ")
    return SHOCKWAVE_GPU_COLUMNS.get(model)


def compare_shockwave(expected, measured):
    paper = {r["log2_constraints"]: r for r in expected}
    profiles = {}
    for r in measured:
        profiles.setdefault((r["gpu"], r["mode"]), []).append(r)
    print("\n## tab_shockwave_gpus  (mean proof time in seconds)")
    if not profiles:
        print("  no completed measurements")
    for (gpu, mode), rows in profiles.items():
        column = _shockwave_gpu_column(gpu)
        description = "quick smoke test" if mode == "quick" else mode
        print(f"  {gpu} [{description}]")
        print("    Constraints     Proofs     Run (s)   Paper (s)   Run / paper")
        for r in sorted(rows, key=lambda r: int(r["log2_constraints"])):
            size = r["log2_constraints"]
            run = float(r["mean_s"])
            expected_s = paper.get(size, {}).get(column)
            paper_cell = expected_s or "—"
            ratio = f"{run / float(expected_s):.2f}x" if expected_s and mode == "full" else "—"
            print(f"    {'2^' + size:<11} {r['runs']:>10} {run:>11.6f} {paper_cell:>11} {ratio:>13}")


def shockwave_wide(measured):
    mode = "quick" if measured and all(r["mode"] == "quick" for r in measured) else "full"
    timings = {
        (r["log2_constraints"], _shockwave_gpu_column(r["gpu"])): r["mean_s"]
        for r in measured if r["mode"] == mode
    }
    cols = [col for _, col in SHOCKWAVE_GPUS]
    sizes = [
        r["log2_constraints"] for r in read(EXP / "tab_shockwave_gpus.csv")
        if r["log2_constraints"] != "speedup"
    ]
    rows = [
        {"log2_constraints": size, **{col: timings.get((size, col)) for col in cols}}
        for size in sizes
    ]
    baseline = cols[0]
    speedup = {"log2_constraints": "speedup"}
    for col in cols:
        if mode == "full" and all(r[col] and r[baseline] for r in rows):
            speedup[col] = geometric_mean(float(r[baseline]) / float(r[col]) for r in rows)
    return rows + [speedup], mode


def compare(results_dir):
    results_dir = Path(results_dir)
    for e in sorted(EXP.glob("*.csv")):
        r = results_dir / e.name
        if not r.exists():
            print(f"\n## {e.stem}: not run"); continue
        er, rr = read(e), read(r)
        if e.stem == "tab_shockwave_gpus" and (not rr or "gpu" in rr[0]):
            compare_shockwave(er, rr)
            continue
        if "implementation" in er[0]:
            er, rr = _long_to_wide(er), _long_to_wide(rr)
        key = list(er[0].keys())[0]
        rmap = {x[key]: x for x in rr}
        print(f"\n## {e.stem}  (run / paper, * = recorded value)")
        cols = list(dict.fromkeys(c for x in er for c in x if c != key))  # first-seen order
        print("  " + key.ljust(8) + "".join(c[:18].rjust(20) for c in cols))
        for x in er:
            y = rmap.get(x[key], {})
            cells = []
            for c in cols:
                try:
                    ratio = float(y.get(c, "nan")) / float(x.get(c, "nan"))
                    cell = "—" if math.isnan(ratio) else f"{ratio:.2f}x"
                except (ValueError, ZeroDivisionError):
                    cell = y.get(c, "—")
                recorded = y.get(f"{c}_source") == "recorded"
                cells.append((cell + ("*" if recorded else "")).rjust(20))
            print("  " + x[key].ljust(8) + "".join(cells))


# --------------------------------------------------------------------------
# LaTeX tables in the paper's layout, filled from a results directory.
# Recorded baseline values carry an asterisk.
TABLES = {
    "tab_ntt": ("NTT GPU time (ms).", [
        ("BN254 (batch 1)", [("sppark", "bn254_b1_sppark"), ("ICICLE", "bn254_b1_icicle"), ("Zera", "bn254_b1_zera")]),
        ("BN254 (batch 16)", [("sppark", "bn254_b16_sppark"), ("ICICLE", "bn254_b16_icicle"), ("Zera", "bn254_b16_zera")]),
        ("BLS12-381 (batch 16)", [("sppark", "bls381_b16_sppark"), ("cuZK", "bls381_b16_cuzk"),
                                  ("bellperson", "bls381_b16_bellperson"), ("Zera", "bls381_b16_zera")]),
        ("Goldilocks (batch 16)", [("sppark", "gl_b16_sppark"), ("Zeknox", "gl_b16_zeknox"), ("Zera", "gl_b16_zera")]),
    ]),
    "tab_merkle": ("Merkle tree construction time (ms) over BN254.", [
        ("BLAKE3 (GPU)", [("ICICLE", "blake3_gpu_icicle"), ("Zera", "blake3_gpu_zera")]),
        ("Poseidon (GPU)", [("Zeknox", "poseidon_gpu_zeknox"), ("Zera", "poseidon_gpu_zera")]),
        ("Poseidon (CPU)", [("Zeknox", "poseidon_cpu_zeknox"), ("Zera", "poseidon_cpu_zera")]),
    ]),
    "tab_msm": ("MSM performance (ms).", [
        ("BLS12-377 (WS) GPU", [("Yrrid", "bls377_gpu_yrrid"), ("cuZK", "bls377_gpu_cuzk"),
                                ("sppark", "bls377_gpu_sppark"), ("Zera", "bls377_gpu_zera")]),
        ("BLS12-381 (WS) GPU", [("cuZK", "bls381_gpu_cuzk"), ("bellperson", "bls381_gpu_bellperson"),
                                ("sppark", "bls381_gpu_sppark"), ("Zera", "bls381_gpu_zera")]),
        ("BLS12-377 (WS) CPU", [("sppark", "bls377_cpu_sppark"), ("Zera", "bls377_cpu_zera")]),
        ("BLS12-377 (TE) CPU", [("Yrrid", "bls377te_cpu_yrrid"), ("Zera", "bls377te_cpu_zera")]),
    ]),
    "tab_sumcheck_lowering": ("Ablation for pattern-aware lowering on SumCheck (ms).", [
        ("", [("Naive atomics", "naive_atomics_ms"), ("Hierarchical reducer", "hierarchical_ms"),
              ("Hierarchical reducer + Fusion", "hierarchical_fused_ms")]),
    ]),
    "tab_shockwave_gpus": ("Zera-GPU Shockwave proof time (s) across GPUs.", [
        ("", SHOCKWAVE_GPUS),
    ]),
}


def _cell(v, starred):
    if v in (None, "", "NA"):
        return "--"
    if v.upper() in ("TIMEOUT", "TIME-OUT"):
        return "Time-out"
    if v.upper() in ("WRONG", "FAIL"):
        return "$\\times$"
    try:
        x = float(v)
        t = f"{x:,.1f}" if x >= 100 else f"{x:.2f}"
    except ValueError:
        t = v
    return t + ("$^*$" if starred else "")


def _shockwave_cell(value, speedup):
    if value is None:
        return "--"
    if speedup:
        return f"{float(value):.2f}$\\times$"
    return f"{float(value):.3f}"


def latex(results_dir, out_dir):
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (caption, groups) in TABLES.items():
        src = results_dir / f"{name}.csv"
        if not src.exists():
            print(f"skip {name}: {src} not found"); continue
        rows = read(src)
        shockwave = name == "tab_shockwave_gpus"
        if shockwave and (not rows or "gpu" in rows[0]):
            rows, mode = shockwave_wide(rows)
            if mode == "quick":
                caption += " Quick-run timings."
        key = list(rows[0].keys())[0]
        ncol = sum(len(g[1]) for g in groups)
        lines = ["% generated by scripts/make_tables.py latex -- do not edit",
                 "\\begin{table}[t]", "\\centering", "\\footnotesize",
                 f"\\caption{{\\small {caption}}}", f"\\label{{tab:artifact-{name}}}",
                 "\\begin{tabular}{@{}c" + "r" * ncol + "@{}}", "\\toprule"]
        if any(g[0] for g in groups):
            hdr, rules, c = [""], [], 2
            for title, cols in groups:
                hdr.append(f"\\multicolumn{{{len(cols)}}}{{c}}{{{title}}}")
                rules.append(f"\\cmidrule(lr){{{c}-{c + len(cols) - 1}}}"); c += len(cols)
            lines += [" & ".join(hdr) + " \\\\", " ".join(rules)]
        size_label = "Input size" if shockwave else "Size"
        lines.append(" & ".join([size_label] + [lab for _, cols in groups for lab, _ in cols]) + " \\\\")
        lines.append("\\midrule")
        has_recorded = False
        for r in rows:
            speedup = shockwave and r[key] == "speedup"
            if speedup:
                lines.append("\\midrule")
            cells = ["\\textbf{Speedup}" if speedup else f"$2^{{{r[key]}}}$"]
            for _, cols in groups:
                for _, col in cols:
                    if shockwave:
                        cells.append(_shockwave_cell(r.get(col), speedup))
                    else:
                        recorded = r.get(f"{col}_source") == "recorded"
                        has_recorded |= recorded
                        cells.append(_cell(r.get(col), recorded))
            lines.append(" & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        if has_recorded:
            lines.append("\\\\[2pt]{\\scriptsize $^*$ recorded paper value (see REPRODUCE-ALL.md)}")
        lines.append("\\end{table}")
        (out_dir / f"{name}.tex").write_text("\n".join(lines) + "\n")
        print(f"wrote {out_dir / (name + '.tex')}")


if __name__ == "__main__":
    cmd, *args = sys.argv[1:]
    if cmd == "compare":
        compare(args[0] if args else ROOT / "results" / "run")
    elif cmd == "latex":
        latex(args[0] if args else ROOT / "results" / "run", args[1] if len(args) > 1 else ROOT / "tables")
    else:
        {"ntt": ntt, "merkle": merkle, "msm": msm, "sumcheck": sumcheck}[cmd](*args)
