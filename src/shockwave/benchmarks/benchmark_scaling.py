#! /usr/bin/env python3

import argparse

import pandas as pd
from intspan import intspan
from utils import *


def main():
    parser = argparse.ArgumentParser(description="Run different types of benchmarks")
    parser.add_argument(
        "--type",
        choices=["kitsune", "opencilk", "rust"],
        required=True,
        help="Type of benchmark to run",
    )
    parser.add_argument(
        "--min-n",
        type=int,
        default=16,
        help="Minimum value of N to run",
    )
    parser.add_argument(
        "--max-n",
        type=int,
        default=21,
        help="Maximum value of N to run",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=10,
        help="Number of runs to perform for each N",
    )
    parser.add_argument(
        "--n-workers",
        type=intspan,
        default=[2**i for i in range(10) if 2**i <= 16],
        help="Number of workers to run with",
    )
    args = parser.parse_args()
    build_name = {
        "kitsune": "build_kitsune",
        "opencilk": "build",
        "rust": None,
    }[args.type]

    if build_name is not None:
        build(build_name)
    df = pd.DataFrame(columns=["n", "n-workers", "time"])
    file_suffix = {
        "kitsune": "",
        "opencilk": "-opencilk",
        "rust": "-rust",
    }[args.type]
    file_name = get_filename(f"scaling{file_suffix}")
    print(f"Saving to {file_name}")

    def run_with_n(n: int, n_workers: int):
        pre_args = ["taskset", "-c", f"0-{n_workers - 1}"]
        if args.type == "rust":
            time_rust = run_benchmark_rust_once(
                str(
                    Path(__file__).parent.parent.parent
                    / "shockwave/target/release/snark"
                ),
                "SNARK::prove",
                {"SPARTAN_N": str(n)},
                pre_args=pre_args,
            )
            return time_rust
        time_kitsune = run_benchmark_once(
            build_name,
            "Spartan proof",
            "spartan_prove",
            {"SPARTAN_N": str(n)},
            pre_args=pre_args,
        )
        return time_kitsune

    # Warm up
    for _ in range(3):
        run_with_n(20, 8)

    num_runs = args.n_runs

    ns = range(args.min_n, args.max_n + 1)
    print(f"Running with {args.n_workers} workers")

    for n in ns:
        print(f"Running N = {n}")
        for n_workers in args.n_workers:
            for _ in range(num_runs):
                time = run_with_n(n, n_workers)
                df.loc[len(df)] = [n, n_workers, time]
        df.to_csv(Path("benchmarks/data", file_name + ".csv"), index=False)


if __name__ == "__main__":
    main()
