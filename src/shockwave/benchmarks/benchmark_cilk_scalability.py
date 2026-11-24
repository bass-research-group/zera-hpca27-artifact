#!/usr/bin/env python3

import argparse
import csv
import os
import pathlib
import re
import subprocess
from typing import Tuple


def run_benchmark(n_workers: int, spark_n: int) -> float:
    """Run a single benchmark with specified parameters and return execution time."""
    env = os.environ.copy()
    env["CILK_NWORKERS"] = str(n_workers)
    env["SPARK_N"] = str(spark_n)

    try:
        result = subprocess.run(
            ["build/cu-zksnark", "test", "Spark eval proof"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )

        # Extract time from the output using regex
        match = re.search(r"spark_eval_prove \((\d+\.\d+)s", result.stdout)
        if match:
            return float(match.group(1))
        else:
            raise ValueError("Could not find timing information in output")

    except subprocess.CalledProcessError as e:
        print(f"Error running benchmark: {e}")
        print(f"stdout: {e.stdout}")
        print(f"stderr: {e.stderr}")
        raise


def run_sweep(
    spark_n: int, output_file: str, num_runs: int, n_workers_list: list[int]
) -> list[Tuple[int, float]]:
    """Run benchmarks for all worker counts and save results to CSV."""
    results = []

    print(f"Running sweep with SPARK_N={spark_n}")
    print(f"Testing with {n_workers_list} workers, {num_runs} runs each")

    for n_workers in n_workers_list:
        print(f"Testing with {n_workers} workers...")
        times = []
        for run in range(num_runs):
            print(f"  Run {run + 1}/{num_runs}... ", end="", flush=True)
            time = run_benchmark(n_workers, spark_n)
            times.append(time)
            print(f"took {time:.3f}s")

        min_time = min(times)
        results.append((n_workers, min_time))
        print(f"  Best time: {min_time:.3f}s")

    # Save results to CSV
    with open(output_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n_workers", "time_seconds"])
        writer.writerows(results)

    print(f"Results saved to {output_file}")
    return results


def main():
    os.chdir(pathlib.Path(__file__).parent.parent)

    parser = argparse.ArgumentParser(
        description="Run cu-zksnark benchmarks with varying worker counts"
    )
    parser.add_argument(
        "--spark-n", type=int, default=20, help="Value for SPARK_N (default: 20)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="benchmark_results.csv",
        help="Output CSV file (default: benchmark_results.csv)",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Number of runs per worker count (default: 3)",
    )
    parser.add_argument(
        "--n-workers-list",
        type=str,
        default="1,2,4,8,16,32,64",
        help="List of worker counts to test (default: 1,2,4,8,16,32,64)",
    )

    args = parser.parse_args()

    try:
        n_workers_list = [int(n) for n in args.n_workers_list.split(",")]
        results = run_sweep(args.spark_n, args.output, args.runs, n_workers_list)

        # Print summary
        print("\nSummary:")
        for workers, time in results:
            print(f"{workers} workers: {time:.3f}s")

    except Exception as e:
        print(f"Error during benchmark: {e}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
