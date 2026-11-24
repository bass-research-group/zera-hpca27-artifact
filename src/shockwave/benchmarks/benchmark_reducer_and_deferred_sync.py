#! /usr/bin/env python3

import argparse

import pandas as pd
from utils import *


def main():
    parser = argparse.ArgumentParser(description="Run different types of benchmarks")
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
        default=30,
        help="Number of runs to perform for each N",
    )
    args = parser.parse_args()

    build("build_kitsune_defer_fused")
    build("build_kitsune_unfused")
    build("build_kitsune_nodefer")

    # Create DataFrame with appropriate column
    df = pd.DataFrame(columns=["n", f"time-kitsune", f"output-kitsune"])
    df_unfused = pd.DataFrame(columns=["n", f"time-unfused", f"output-unfused"])
    df_nodefer = pd.DataFrame(columns=["n", f"time-nodefer", f"output-nodefer"])

    file_name = get_filename("kitsune-defer-fused")
    file_name_unfused = get_filename("kitsune-unfused")
    file_name_nodefer = get_filename("kitsune-nodefer")
    print(f"Saving to {file_name}, {file_name_unfused}, {file_name_nodefer}")

    path = Path("benchmarks/data", file_name + ".csv")
    path_unfused = Path("benchmarks/data", file_name_unfused + ".csv")
    path_nodefer = Path("benchmarks/data", file_name_nodefer + ".csv")

    def run_with_n(build_dir: str, n: int) -> tuple[float, list[str]]:
        env_vars = {"SPARTAN_N": str(n)}
        lines = []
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
        run_with_n("build_kitsune", 20)
        run_with_n("build_kitsune_unfused", 20)
        run_with_n("build_kitsune_nodefer", 20)

    ns = list(range(args.min_n, args.max_n + 1))
    for n in ns:
        print(f"Running N = {n}")
        for _ in range(args.n_runs):
            time, lines = run_with_n("build_kitsune", n)
            df.loc[len(df)] = [n, time, "\n".join(lines)]
            df.to_csv(path, index=False)

            time, lines = run_with_n("build_kitsune_unfused", n)
            df_unfused.loc[len(df_unfused)] = [n, time, "\n".join(lines)]
            df_unfused.to_csv(path_unfused, index=False)

            time, lines = run_with_n("build_kitsune_nodefer", n)
            df_nodefer.loc[len(df_nodefer)] = [n, time, "\n".join(lines)]
            df_nodefer.to_csv(path_nodefer, index=False)


if __name__ == "__main__":
    main()
