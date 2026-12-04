#! /usr/bin/env python3

import argparse
import os

import pandas as pd
from utils import *


def main():
    parser = argparse.ArgumentParser(description="Run different types of benchmarks")
    parser.add_argument(
        "--type",
        choices=["serial", "rust", "rust-serial", "opencilk", "kitsune", "cuda"],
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
    args = parser.parse_args()

    # Setup based on benchmark type
    if args.type in ["serial", "opencilk", "cuda"]:
        build_dir = "build"
    elif args.type == "kitsune":
        build_dir = "build_kitsune"
    else:
        build_dir = None  # Rust benchmarks don't need build

    if build_dir is not None:
        build(build_dir)

    # Create DataFrame with appropriate column
    df = pd.DataFrame(columns=["n", f"time-{args.type}", f"output-{args.type}"])

    # Get filename
    if args.type in ["rust", "rust-serial"]:
        machine_name = os.environ.get("ZERA_BENCHMARK_LABEL", "local")
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        file_name = f"{timestamp}-{args.type}-{machine_name}"
    else:
        file_name = get_filename(args.type)
    print(f"Saving to {file_name}")

    def run_with_n(n: int) -> tuple[float, list[str]]:
        env_vars = {"SPARTAN_N": str(n)}

        # Add type-specific environment variables
        if args.type == "serial":
            env_vars["CILK_NWORKERS"] = "1"
        elif args.type == "rust-serial":
            env_vars["RAYON_NUM_THREADS"] = "1"
        elif args.type == "cuda":
            env_vars["SPARTAN_CUDA"] = "1"

        lines = []
        if args.type in ["rust", "rust-serial"]:
            time = run_benchmark_rust_once(
                str(
                    Path(__file__).parent.parent.parent
                    / "shockwave/target/release/snark"
                ),
                "SNARK::prove",
                env_vars,
            )
        else:
            time = run_benchmark_once(
                build_dir,
                "Spartan proof",
                "spartan_prove",
                env_vars,
                lines=lines,
            )
        return time, lines

    # Warm up
    for _ in range(3):
        run_with_n(20)

    ns = list(range(args.min_n, args.max_n + 1))
    for n in ns:
        print(f"Running N = {n}")
        for _ in range(args.n_runs):
            time, lines = run_with_n(n)
            df.loc[len(df)] = [n, time, "\n".join(lines)]
            df.to_csv(Path("benchmarks/data", file_name + ".csv"), index=False)


if __name__ == "__main__":
    main()
