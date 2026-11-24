#!/usr/bin/env python3
"""Build and run matched Rust/C++ microbenchmarks, then enforce the slowdown gate."""
from __future__ import annotations
import csv
import io
import os
import pathlib
import subprocess
import sys

CPP = pathlib.Path(__file__).resolve().parents[1]
RUST = CPP.parent / "Plonky3-profile"
LIMIT = float(os.environ.get("P3_BENCH_MAX_SLOWDOWN", "10"))

def run(command: list[str], cwd: pathlib.Path, env: dict[str, str] | None = None) -> str:
    print("+", " ".join(command), file=sys.stderr)
    result = subprocess.run(command, cwd=cwd, env=env, text=True, check=True,
                            stdout=subprocess.PIPE)
    return result.stdout

def parse(output: str) -> dict[str, float]:
    start = output.find("benchmark,ns_per_logical_op,checksum")
    if start < 0:
        raise RuntimeError("benchmark CSV header was not found")
    rows = csv.DictReader(io.StringIO(output[start:]))
    return {row["benchmark"]: float(row["ns_per_logical_op"]) for row in rows}

env = os.environ.copy()
env["RUSTFLAGS"] = "-C target-cpu=native"
rust = parse(run(["cargo", "+1.95", "bench", "-p", "p3-matrix", "--bench",
                  "translation_compare"], RUST, env))
run(["make", "BUILD=release", "CXXFLAGS_release=-O3 -DNDEBUG -march=native",
     "build/release/translation_compare"], CPP)
cpp = parse(run(["./build/release/translation_compare"], CPP))
if rust.keys() != cpp.keys():
    raise RuntimeError(f"case mismatch: Rust-only={rust.keys() - cpp.keys()}, C++-only={cpp.keys() - rust.keys()}")
print("| benchmark | Rust ns/op | C++ ns/op | C++ / Rust |")
print("|---|---:|---:|---:|")
failed = []
for name in rust:
    ratio = cpp[name] / rust[name]
    print(f"| {name} | {rust[name]:.3f} | {cpp[name]:.3f} | {ratio:.2f}x |")
    if ratio > LIMIT:
        failed.append((name, ratio))
if failed:
    print(f"slowdown limit is {LIMIT:g}x; failures: {failed}", file=sys.stderr)
    raise SystemExit(1)
print(f"\nAll matched cases are within the {LIMIT:g}x slowdown limit.")
