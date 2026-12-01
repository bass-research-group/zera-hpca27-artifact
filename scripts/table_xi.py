#!/usr/bin/env python3
"""Measure verified Shockwave proof time with the Table XI protocol."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time


WARMUP_SIZE = 20
ANSI_COLOR = re.compile(r"\x1b\[[0-9;]*m")
CUDA_LAUNCH = re.compile(
    r"^kitcuda: (?:nested )?kernel '_cuabi_kern_[^']+' launch parameters:$",
    re.MULTILINE,
)
PASSED = re.compile(r"^test cases: *1 *\| *1 passed *$", re.MULTILINE)
CONTROL_TIMERS = {
    "cpu": "prove_sumcheck_phase_one",
    "cuda": "prove_sumcheck_phase_one_cuda",
}
TABLE_COLUMNS = ["gpu", "log2_constraints", "constraints", "runs", "mean_s", "mode"]


def observe(command, env, log, size, timeout, *, control=None, check_dispatch=False):
    run_env = env | {
        "SPARTAN_N": str(size),
        "KITRT_VERBOSE": "1" if check_dispatch else "0",
    }
    start = time.monotonic()
    with log.open("x") as stream:
        try:
            result = subprocess.run(
                command, env=run_env, stdout=stream, stderr=subprocess.STDOUT,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Proof timed out after {timeout} s in {log}") from exc
    wall_s = time.monotonic() - start
    if result.returncode:
        raise RuntimeError(f"Proof exited with status {result.returncode} in {log}")

    output = ANSI_COLOR.sub("", log.read_text(encoding="utf-8", errors="replace"))
    proof = re.findall(r"\bspartan_prove \((\d+\.\d+)s[,)]", output)
    verify = re.findall(r"\bspartan_verify \((\d+\.\d+)s[,)]", output)
    hyrax = re.search(r"\bspark_hyrax \((\d+\.\d+)s[,)]", output)
    if len(proof) != 1 or len(verify) != 1 or not hyrax or not PASSED.search(output):
        raise RuntimeError(f"Expected one verified Spartan proof with timings in {log}")
    if check_dispatch and not CUDA_LAUNCH.search(output):
        raise RuntimeError(f"No CUDA kernel launch observed in {log}")
    # The handwritten build can link cudart statically, so check the executed branch.
    if control and f"{CONTROL_TIMERS[control]} (" not in output:
        raise RuntimeError(f"No {control} control sumcheck timing in {log}")
    return float(proof[0]), float(verify[0]), float(hyrax[1]), wall_s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, help="built cu-zksnark executable")
    parser.add_argument("output", type=Path, help="new output directory for logs and timings")
    parser.add_argument("--control", choices=CONTROL_TIMERS,
                        help="use the parallel CPU or handwritten CUDA control build")
    parser.add_argument("--sizes", type=int, nargs="+", choices=range(16, 22),
                        default=[18, 19, 20, 21], help="log2 constraints (default 18–21)")
    parser.add_argument("--runs", type=int, default=10, help="measured runs per size (default 10)")
    parser.add_argument("--warmups", type=int, default=3, help="warmups at 2^20 (default 3)")
    parser.add_argument("--workers", type=int, help="Cilk workers (default 8, or 20 for controls)")
    parser.add_argument("--cpu-affinity", help="taskset CPU list (default 0-7, or 0-19 for controls)")
    parser.add_argument("--gpu", default="0", help="nvidia-smi GPU index or UUID (default 0)")
    parser.add_argument("--library-path", help="override the prover's LD_LIBRARY_PATH")
    parser.add_argument("--zera-prefix", type=Path, help="require Zera runtimes from this compiler install")
    parser.add_argument("--timeout", type=int, default=300, help="seconds per proof (default 300)")
    parser.add_argument("--table-csv", type=Path, help="update the table with this GPU's measurements")
    parser.add_argument("--mode", choices=("full", "quick"), default="full",
                        help="profile label for the table CSV and metadata (default full)")
    args = parser.parse_args()
    if args.workers is None:
        args.workers = 20 if args.control else 8
    if args.cpu_affinity is None:
        args.cpu_affinity = "0-19" if args.control else "0-7"
    if len(args.sizes) != len(set(args.sizes)):
        parser.error("each size may appear only once")
    if min(args.runs, args.workers, args.timeout) < 1 or args.warmups < 0:
        parser.error("runs, workers and timeout must be positive, and warmups nonnegative")
    if args.table_csv and args.control:
        parser.error("--table-csv requires the Zera GPU build")

    try:
        run(args)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


def gpu_metadata(gpu_id):
    gpu_info = subprocess.check_output([
        "nvidia-smi", f"--id={gpu_id}", "--query-gpu=uuid,name,driver_version",
        "--format=csv,noheader",
    ], text=True)
    gpu_rows = list(csv.reader(gpu_info.splitlines(), skipinitialspace=True))
    if len(gpu_rows) != 1 or len(gpu_rows[0]) != 3:
        raise RuntimeError(f"Expected metadata for one GPU from nvidia-smi: {gpu_info.strip()}")
    gpu_uuid, gpu_name, driver_version = gpu_rows[0]
    return {"id": gpu_id, "uuid": gpu_uuid, "name": gpu_name, "driver": driver_version}


def update_table(path, gpu, mode, summary):
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(f".{path.name}.lock")
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        if path.exists():
            with path.open(newline="") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames != TABLE_COLUMNS:
                    raise RuntimeError(f"Unexpected CSV columns in {path}")
                rows.extend(row for row in reader if (row["gpu"], row["mode"]) != (gpu, mode))
        rows.extend({"gpu": gpu, "mode": mode, **row} for row in summary)
        rows.sort(key=lambda row: (row["gpu"], row["mode"], int(row["log2_constraints"])))

        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            with temporary.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=TABLE_COLUMNS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(path)


def run(args):
    binary = args.binary.resolve(strict=True)
    if not (binary.is_file() and os.access(binary, os.X_OK)):
        raise RuntimeError(f"Prover is not an executable file: {binary}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    gpu = None if args.control == "cpu" else gpu_metadata(args.gpu)
    env = os.environ | {
        "CILK_NWORKERS": str(args.workers),
        "CUDA_VISIBLE_DEVICES": gpu["uuid"] if gpu else "",
        "KITRT_VERBOSE": "0",
    }
    if args.control:
        env["SPARTAN_CUDA"] = "1" if args.control == "cuda" else "0"
    if args.library_path is not None:
        env["LD_LIBRARY_PATH"] = args.library_path
    command = ["taskset", "-c", args.cpu_affinity, str(binary), "test", "Spartan proof"]
    libraries = subprocess.check_output(["ldd", str(binary)], env=env, text=True)
    runtimes = dict(re.findall(
        r"^\s*(libkitrt|libopencilk)\.so\S* => (.+) \(0x[0-9a-f]+\)$", libraries, re.MULTILINE,
    ))
    if args.control and "libkitrt" in runtimes:
        raise RuntimeError(f"Control runs require a build without libkitrt: {binary}")
    runtime_name = "libopencilk" if args.control else "libkitrt"
    zera_prefix = args.zera_prefix.resolve(strict=True) if args.zera_prefix else None
    required_runtimes = [runtime_name]
    if zera_prefix and not args.control:
        required_runtimes.append("libopencilk")
    for name in required_runtimes:
        if name not in runtimes:
            raise RuntimeError(f"No resolved {name} library for {binary}\n{libraries}")
        if zera_prefix and not Path(runtimes[name]).resolve().is_relative_to(zera_prefix):
            raise RuntimeError(f"{name} resolves to {runtimes[name]}, outside {zera_prefix}")
    runtime_path = Path(runtimes[runtime_name])
    # Record unset thresholds alongside explicit Figure 8 overrides.
    settings = {
        name: env.get(name) for name in (
            "CILK_NWORKERS", "CUDA_VISIBLE_DEVICES", "KITRT_VERBOSE", "LD_LIBRARY_PATH",
            "KITCUDA_BIG_BLOCK_THRESHOLD", "KITCUDA_MEMOPS_THRESHOLD", "SHOCKWAVE_PROFILE",
            "SPARTAN_CUDA",
        )
    }
    settings.update((name, value) for name, value in env.items() if name.startswith("KITCUDA_"))
    dispatch_size = None if args.control else min(args.sizes)
    metadata = {
        "command": command,
        "working_directory": str(Path.cwd()),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "runtime_path": str(runtime_path),
        "runtime_sha256": hashlib.sha256(runtime_path.read_bytes()).hexdigest(),
        "zera_prefix": str(zera_prefix) if zera_prefix else None,
        "ldd": libraries,
        "gpu": gpu,
        "control": args.control,
        "mode": args.mode,
        "environment": settings,
        "sizes": args.sizes,
        "runs_per_size": args.runs,
        "warmups": args.warmups,
        "warmup_log2_constraints": WARMUP_SIZE,
        "dispatch_log2_constraints": dispatch_size,
        "timeout_s": args.timeout,
        "timer": "spartan_prove",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    if dispatch_size is not None:
        observe(command, env, output / "dispatch.log", dispatch_size, args.timeout,
                check_dispatch=True)
    for rep in range(1, args.warmups + 1):
        log = output / f"warmup-n{WARMUP_SIZE}-{rep:02}.log"
        observe(command, env, log, WARMUP_SIZE, args.timeout, control=args.control)

    summary = []
    with (output / "samples.csv").open("x", newline="", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(["log2_constraints", "constraints", "run", "proof_s", "verify_s",
                         "spark_hyrax_s", "wall_s", "log"])
        for size in args.sizes:
            proofs = []
            hyrax_times = []
            for rep in range(1, args.runs + 1):
                log = output / f"run-n{size}-{rep:02}.log"
                proof, verify, hyrax, wall = observe(
                    command, env, log, size, args.timeout, control=args.control,
                )
                writer.writerow([size, 2**size, rep, proof, verify, hyrax, wall, log.name])
                proofs.append(proof)
                hyrax_times.append(hyrax)
            mean_s = statistics.mean(proofs)
            summary.append({
                "log2_constraints": size,
                "constraints": 2**size,
                "runs": len(proofs),
                "mean_s": mean_s,
                "median_s": statistics.median(proofs),
                "stdev_s": statistics.stdev(proofs) if len(proofs) > 1 else None,
                "min_s": min(proofs),
                "max_s": max(proofs),
                "min_spark_hyrax_s": min(hyrax_times),
            })
            print(f"2^{size}: {mean_s:.6f} s mean ({len(proofs)} verified proofs)", flush=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.table_csv:
        update_table(args.table_csv, gpu["name"], args.mode, summary)


if __name__ == "__main__":
    main()
