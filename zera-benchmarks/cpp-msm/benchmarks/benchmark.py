#! /usr/bin/env python3

import argparse

import pandas as pd
from utils import *


def main():
    parser = argparse.ArgumentParser(description="Run different types of benchmarks")
    parser.add_argument(
        "--type",
        choices=["yrrid", "kitsune", "opencilk", "serial"],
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
        default=20,
        help="Maximum value of N to run",
    )
    parser.add_argument(
        "--n-runs",
        type=int,
        default=10,
        help="Number of runs to perform for each N",
    )
    args = parser.parse_args()

    build_dir = {
        "yrrid": "build_omp",
        "kitsune": "build_kitsune",
        "opencilk": "build",
        "serial": "build",
    }[args.type]
    if build_dir != "build":
        build(build_dir)

    # Create DataFrame with appropriate column
    df = pd.DataFrame(columns=["n", f"time-{args.type}"])

    # Get filename
    file_name = get_filename(args.type)
    print(f"Saving to {file_name}")

    impl_name = {
        "yrrid": "yrrid",
        "kitsune": "zera",
        "opencilk": "zera",
        "serial": "cpu-base",
    }[args.type]

    def run_with_n(n: int) -> float:
        return run_benchmark_once(
            build_dir,
            [
                "--test-dir",
                "inputs/test-data",
                "--power-of-two",
                str(n),
                "--impl",
                impl_name,
            ],
        )

    # Warm up
    for _ in range(3):
        run_with_n(20)

    ns = list(range(args.min_n, args.max_n + 1))
    for n in ns:
        print(f"Running N = {n}")
        for _ in range(args.n_runs):
            time = run_with_n(n)
            df.loc[len(df)] = [n, time]
            df.to_csv(Path("benchmarks/data", file_name + ".csv"), index=False)


if __name__ == "__main__":
    main()
