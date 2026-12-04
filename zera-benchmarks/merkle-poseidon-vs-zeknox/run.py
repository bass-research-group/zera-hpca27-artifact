#!/usr/bin/env python3
"""Validate, then collect serial, alternating GPU runs; keep all raw samples."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CUDA_HOME = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda-12.9"))
ZERA_PREFIX = Path(os.environ.get("ZERA_PREFIX", Path(os.environ.get("ZERA_DEPS", ROOT / "deps")) / "zera"))
ZEKNOX_ROOT = Path(os.environ.get("ZEKNOX_ROOT", ROOT / "baselines" / "zeknox"))
ZERA_BENCHMARKS = Path(os.environ.get("ZERA_BENCHMARKS", ROOT / "zera-benchmarks"))
BUILD = Path(os.environ.get("POSEIDON_BUILD_DIR", HERE / "build")).resolve()
OUT = Path(os.environ.get("POSEIDON_RESULTS", HERE / "results"))
OUT.mkdir(parents=True, exist_ok=True)
ENV = os.environ.copy()
ENV.setdefault("CUDA_VISIBLE_DEVICES", "0")
QUICK = os.environ.get("ZERA_QUICK") == "1"
SIZES = [18] if QUICK else list(range(18, 22))
SESSIONS, TRIALS, WARMUPS = (1, 2, 1) if QUICK else (3, 20, 5)

def command(args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()

def run(impl, logn, trials=1, warmups=1, words=8, dump=None, tag="validation"):
    args = [str(BUILD / impl), str(logn), str(trials), str(warmups), str(words)]
    if dump is not None:
        args.append(str(dump))
    result = subprocess.run(args, capture_output=True, text=True, env=ENV, check=True)
    (OUT / f"{tag}_{impl}_{logn}_{words}.stdout").write_text(result.stdout)
    (OUT / f"{tag}_{impl}_{logn}_{words}.stderr").write_text(result.stderr)
    lines = result.stdout.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("implementation,"))
    rows = list(csv.DictReader(io.StringIO("\n".join(lines[start:]))))
    if len(rows) != trials or any(float(r["wall_ms"]) <= 0 for r in rows if impl != "cpu_reference"):
        raise RuntimeError(f"Invalid samples: {args}")
    return rows

def git_state(path):
    head = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"],
                          text=True, capture_output=True)
    if head.returncode:
        return {"commit": None, "status": None}
    return {"commit": head.stdout.strip(),
            "status": command(["git", "-C", str(path), "status", "--short"])}

metadata = {
    "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "platform": platform.platform(),
    "cpu": command(["lscpu"]),
    "gpu": command(["nvidia-smi", "-q"]),
    "nvcc": command([str(CUDA_HOME / "bin" / "nvcc"), "--version"]),
    "g++": command(["g++", "--version"]),
    "zera_version": command([str(ZERA_PREFIX / "bin" / "clang++"), "--version"]),
    "zeknox": git_state(ZEKNOX_ROOT),
    "zera": git_state(ZERA_BENCHMARKS),
    "runtime_environment": {k: v for k, v in ENV.items() if k.startswith(("KITCUDA", "KITRT", "CILK", "CUDA"))},
    "method": {"leaf_words": 8, "warmups_per_process": WARMUPS, "trials_per_process": TRIALS,
               "processes_per_size_per_implementation": SESSIONS, "timer": "synchronized steady_clock wall time",
               "allocation_and_input_transfer_included": False, "leaf_hashing_included": True},
}
(OUT / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
validation = []
roots = {}
with tempfile.TemporaryDirectory(prefix="poseidon1_validation_") as tmp:
    tmp = Path(tmp)
    cases = [(k, w) for k in (1, 2, 3, 8) for w in (5, 8, 12, 16)] + [(3, 512)]
    for logn, words in cases + [(k, 8) for k in SIZES]:
        impls = ["zeknox_poseidon1", "zera_poseidon1"]
        if logn <= 8:
            impls.insert(0, "cpu_reference")
        hashes = []
        case_roots = []
        for impl in impls:
            dump = tmp / f"{impl}.bin"
            rows = run(impl, logn, words=words, dump=dump)
            hashes.append(hashlib.sha256(dump.read_bytes()).hexdigest())
            case_roots.append(rows[0]["root"])
            dump.unlink()
        if len(set(hashes)) != 1 or len(set(case_roots)) != 1:
            raise RuntimeError(f"Tree mismatch: logn={logn}, words={words}: {hashes}")
        validation.append({"log2_leaves": logn, "leaf_words": words, "implementations": impls,
                           "tree_sha256": hashes[0], "root": case_roots[0]})
        if words == 8:
            roots[logn] = case_roots[0]
        print(f"PASS every node: 2^{logn} leaves, {words} words/leaf", flush=True)
(OUT / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")

samples = []
telemetry_file = (OUT / "gpu_telemetry.csv").open("w")
telemetry = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,temperature.gpu,utilization.gpu,clocks.sm,clocks.mem,power.draw,memory.used", "--format=csv", "-lms", "500"], stdout=telemetry_file)
try:
    # Rotate size order and alternate implementation order between processes.
    for session in range(SESSIONS):
        sizes = SIZES[session:] + SIZES[:session]
        for pos, logn in enumerate(sizes):
            impls = ["zeknox_poseidon1", "zera_poseidon1"]
            if (session + pos) % 2:
                impls.reverse()
            for impl in impls:
                rows = run(impl, logn, trials=TRIALS, warmups=WARMUPS, tag=f"session{session}")
                if any(r["root"] != roots[logn] for r in rows):
                    raise RuntimeError(f"Measured run root mismatch: {impl}, {logn}")
                for row in rows:
                    row["session"] = session
                    samples.append(row)
                med = statistics.median(float(r["wall_ms"]) for r in rows)
                print(f"session {session}, 2^{logn}, {impl}: median {med:.3f} ms", flush=True)
finally:
    telemetry.terminate()
    telemetry.wait()
    telemetry_file.close()

with (OUT / "samples.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(samples[0]))
    writer.writeheader()
    writer.writerows(samples)
summary = []
for logn in SIZES:
    row = {"log2_leaves": logn, "leaves": 1 << logn, "leaf_words": 8}
    for impl in ("zera", "zeknox"):
        values = [float(r["wall_ms"]) for r in samples if int(r["log2_leaves"]) == logn and r["implementation"] == impl]
        for label, value in [("n", len(values)), ("median_ms", statistics.median(values)),
                             ("mean_ms", statistics.mean(values)), ("stdev_ms", statistics.stdev(values)),
                             ("min_ms", min(values)), ("max_ms", max(values))]:
            row[f"{impl}_{label}"] = value
    row["speedup_zeknox_over_zera"] = row["zeknox_median_ms"] / row["zera_median_ms"]
    summary.append(row)
with (OUT / "summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
tex = ["% Median synchronized construction latency; 64-byte leaves.",
       r"\begin{tabular}{rrrr}", r"\hline",
       r"Leaves & Zera (ms) & Zeknox (ms) & Speedup \\", r"\hline"]
for row in summary:
    tex.append(f"$2^{{{row['log2_leaves']}}}$ & {row['zera_median_ms']:.2f} & "
               f"{row['zeknox_median_ms']:.2f} & {row['speedup_zeknox_over_zera']:.2f}"
               + r"$\times$ \\")
tex.extend([r"\hline", r"\end{tabular}"])
(OUT / "table.tex").write_text("\n".join(tex) + "\n")
print(json.dumps(summary, indent=2), flush=True)
