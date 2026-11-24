#!/usr/bin/env python3
"""Turn raw experiment output into the paper's table layout, and compare runs
with the published values.

  make_tables.py ntt      <raw.csv>  <out.csv>
  make_tables.py merkle   <raw.csv>  <out.csv>
  make_tables.py msm      <raw.csv>  <out.csv>
  make_tables.py sumcheck <parts_dir> <out.csv>
  make_tables.py compare  [results_dir]      # prints run-vs-expected ratios
  make_tables.py latex    [results_dir] [out_dir]   # paper-layout .tex tables

Columns that cannot be re-run (ICICLE, bellperson, ...) are copied from
results/expected/ and suffixed with "*" in the comparison report.
"""
import csv, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "results" / "expected"
RECORDED_ONLY = {"bn254_b1_icicle", "bn254_b16_icicle", 
                 "blake3_gpu_icicle",
                 "spartan-icicle-cpu", "spartan-icicle-gpu"}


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
    for k in table:
        for c in header[1:]:
            if c in RECORDED_ONLY:
                filled[k][c] = table[k][c]
    for r in read(raw):
        lg, col = key_fn(r)
        val = r.get("ms") or r.get("ms_per_call") or "NA"
        if lg in filled and col in filled[lg]:
            try:
                float(val)
            except ValueError:
                if col in RECORDED_ONLY:   # e.g. ICICLE licence failure: keep recorded value
                    continue
            filled[lg][col] = _fmt(val)
    write(out, header, [[k] + [filled[k][c] for c in header[1:]] for k in sorted(filled, key=int)])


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
    vals = {r["n"]: {c: (r[c] if c in RECORDED_ONLY else "NA") for c in header[1:]} for r in exp}
    for p in Path(parts).glob("*.csv"):
        for r in read(p):
            for c, v in r.items():
                if c != "n" and r["n"] in vals and c in vals[r["n"]]:
                    vals[r["n"]][c] = v
    write(out, header, [[n] + [vals[n][c] for c in header[1:]] for n in sorted(vals, key=int)])


# paper column -> column name produced by the experiment script
ALIASES = {
}


def _long_to_wide(rows):
    """Plonky3 report: one row per (size, implementation) -> one row per size."""
    wide = {}
    for r in rows:
        wide.setdefault(r["log_num_hashes"], {"log_num_hashes": r["log_num_hashes"]})[r["implementation"]] = r["median_seconds"]
    return list(wide.values())


def compare(results_dir):
    results_dir = Path(results_dir)
    for e in sorted(EXP.glob("*.csv")):
        r = results_dir / e.name
        if not r.exists():
            print(f"\n## {e.stem}: not run"); continue
        er, rr = read(e), read(r)
        if "implementation" in er[0]:
            er, rr = _long_to_wide(er), _long_to_wide(rr)
        alias = ALIASES.get(e.stem, {})
        key = list(er[0].keys())[0]
        rmap = {x[key]: x for x in rr}
        print(f"\n## {e.stem}  (run / paper; * = recorded value, not re-run)")
        cols = list(dict.fromkeys(c for x in er for c in x if c != key))  # first-seen order
        print("  " + key.ljust(8) + "".join(c[:18].rjust(20) for c in cols))
        for x in er:
            y = rmap.get(x[key], {})
            cells = []
            for c in cols:
                try:
                    ratio = float(y.get(alias.get(c, c), "nan")) / float(x.get(c, "nan"))
                    cell = "—" if math.isnan(ratio) else f"{ratio:.2f}x"
                except (ValueError, ZeroDivisionError):
                    cell = y.get(c, "—")
                cells.append((cell + ("*" if c in RECORDED_ONLY else "")).rjust(20))
            print("  " + x[key].ljust(8) + "".join(cells))


# --------------------------------------------------------------------------
# LaTeX tables in the paper's layout, filled from a results directory.
# Values not re-run (RECORDED_ONLY) are taken from results/expected and starred.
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
        ("BLS12-377 (TE) GPU", [("Zera", "bls377te_gpu_zera")]),
    ]),
    "tab_sumcheck_lowering": ("Ablation for pattern-aware lowering on SumCheck (ms).", [
        ("", [("Naive atomics", "naive_atomics_ms"), ("Hierarchical reducer", "hierarchical_ms"),
              ("Hierarchical reducer + Fusion", "hierarchical_fused_ms")]),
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


def latex(results_dir, out_dir):
    results_dir, out_dir = Path(results_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, (caption, groups) in TABLES.items():
        src = results_dir / f"{name}.csv"
        if not src.exists():
            print(f"skip {name}: {src} not found"); continue
        rows = read(src)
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
        lines.append(" & ".join(["Size"] + [lab for _, cols in groups for lab, _ in cols]) + " \\\\")
        lines.append("\\midrule")
        for r in rows:
            cells = [f"$2^{{{r[key]}}}$"]
            for _, cols in groups:
                for _, col in cols:
                    cells.append(_cell(r.get(col), col in RECORDED_ONLY))
            lines.append(" & ".join(cells) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}",
                  "\\\\[2pt]{\\scriptsize $^*$ recorded value, not re-run (see REPRODUCE-ALL.md)}",
                  "\\end{table}"]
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
