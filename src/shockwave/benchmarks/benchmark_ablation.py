#! /usr/bin/env python3

import pandas as pd
from utils import *


def main():
    build("build_kitsune")
    df = pd.DataFrame(
        columns=[
            "n",
            "time-kitsune",
            "time-no-malloc",
            "time-no-memops",
            "time-neither",
        ]
    )
    file_name = get_filename("ablation")
    print(f"Saving to {file_name}")

    def run_with_n(n: int, env: dict[str, str] = {}):
        time_kitsune = run_benchmark_once(
            "build_kitsune",
            "Spartan proof",
            "spartan_prove",
            {"SPARTAN_N": str(n), **env},
        )
        return time_kitsune

    # Warm up
    for _ in range(3):
        run_with_n(20)

    num_runs = 10

    ns = [16, 17, 18, 19, 20, 21]
    for n in ns:
        print(f"Running N = {n}")
        env_no_malloc = {"KITCUDA_BIG_BLOCK_THRESHOLD": "0"}
        env_no_memops = {"KITCUDA_MEMOPS_THRESHOLD": str(1 << 40)}

        for _ in range(num_runs):
            df.loc[len(df)] = [
                n,
                run_with_n(n),
                run_with_n(n, env_no_malloc),
                run_with_n(n, env_no_memops),
                run_with_n(n, env_no_malloc | env_no_memops),
            ]
        df.to_csv(Path("benchmarks/data", file_name + ".csv"), index=False)


if __name__ == "__main__":
    main()
