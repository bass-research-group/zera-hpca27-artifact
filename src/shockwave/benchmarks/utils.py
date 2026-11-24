import os
import re
import selectors
import socket
import subprocess
import sys
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Callable, TextIO

import pygit2


def build(build: str):
    """Build the project using CMake."""
    print(f"Building in directory: {build}")
    subprocess.run(
        ["cmake", "--build", build],
        check=True,
        text=True,
        stdout=sys.stdout,
        stderr=sys.stderr,
    )


@lru_cache(maxsize=None)
def is_on_cluster() -> bool:
    """Check if the machine is on the cluster."""
    hostname = socket.gethostname()
    return hostname not in ["chengyuan-arch", "ubuntu-act1250"]


def get_filename(benchmark_name: str) -> str:
    """Get a unique filename for the benchmark result with necessary metadata for reproducibility."""
    machine_name = socket.gethostname()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    head_commits = [
        get_opencilk_commit_hash(),
        get_kitsune_commit_hash(),
        get_test_bench_commit_hash(),
    ]
    return f"{timestamp}-{benchmark_name}-{machine_name}-{'-'.join(head_commits)}"


def run_benchmark_once(
    build: str,  # The build directory
    test_name: str,  # The name of the test to run
    timer_name: str,  # The name of the timer to use
    env: dict[str, str],  # The environment variables to use
    agg_fn: Callable[[list[float]], float] = lambda x: sum(x) / len(x),
    lines: list[str] | None = None,
    pre_args: list[str] = [],
) -> float:
    """Run a benchmark using the given environment variables."""
    args = pre_args + [f"{build}/cu-zksnark", "test", test_name]

    # # Are we running on NCSA Delta?
    # on_delta = re.match(r"gpu[ab]\d+", socket.gethostname()) is not None
    # if "kitsune" in build and on_delta:
    #     # Appoint GPU 3 to this process.
    #     env = env | {"CUDA_VISIBLE_DEVICES": "3"}
    #     # Delta's GPUs have different affinities to CPU cores. In particular,
    #     # GPU 3 is affined to cores 0-15. Force the process to run on those cores.
    #     # Otherwise we get significant noise in the measurements.
    #     args = ["taskset", "-c", "0-15"] + args

    print(f"Running benchmark: {test_name}: {' '.join(args)}, {env}")

    process = subprocess.Popen(
        args,
        text=True,
        env=os.environ | env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1,  # Line buffered
    )

    sel = selectors.DefaultSelector()
    sel.register(process.stdout, selectors.EVENT_READ, "stdout")
    sel.register(process.stderr, selectors.EVENT_READ, "stderr")

    timer_regex = re.compile(timer_name + r" \((?P<time>\d+\.\d+)s,")
    times = []

    def handle_output(line: str, file: TextIO):
        if lines is not None:
            cleaned_line = re.sub(r"\x1b\[[0-9;]*[mK]", "", line.rstrip())
            lines.append(cleaned_line)
        if match := timer_regex.search(line):
            times.append(float(match.group("time")))

    while process.poll() is None:
        for key, _ in sel.select():
            line = key.fileobj.readline()
            if line:
                file = sys.stdout if key.data == "stdout" else sys.stderr
                handle_output(line, file)

    for line in process.stdout:
        handle_output(line, sys.stdout)
    for line in process.stderr:
        handle_output(line, sys.stderr)

    if process.returncode != 0:
        # If the benchmark failed, retry it once --- not sure why it would fail,
        # just in case.
        print(
            f"{build} {test_name} {timer_name}: "
            f"exit code {process.returncode}, retrying in 1s"
        )
        time.sleep(1)
        return run_benchmark_once(build, test_name, timer_name, env, agg_fn)

    result = agg_fn(times)
    print(f"{build} {test_name} {timer_name}: {result}")
    return result


def run_benchmark_rust_once(
    binary: str,  # The Rust binary to run
    timer_name: str,  # The name of the timer to use
    env: dict[str, str],  # The environment variables to use
    agg_fn: Callable[[list[float]], float] = lambda x: sum(x) / len(x),
    pre_args: list[str] = [],
) -> float:
    """Run a benchmark using the given environment variables."""
    args = pre_args + [binary]

    print(f"Running benchmark: {' '.join(args)}")

    process = subprocess.Popen(
        args,
        text=True,
        env=os.environ | env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=1,  # Line buffered
    )

    sel = selectors.DefaultSelector()
    sel.register(process.stdout, selectors.EVENT_READ, "stdout")
    sel.register(process.stderr, selectors.EVENT_READ, "stderr")

    timer_regex = re.compile(timer_name + r"\s*(?P<time>\d+\.\d+)(?P<unit>s|ms|us|ns)")
    times = []

    def handle_output(line: str, file: TextIO):
        if match := timer_regex.search(line):
            raw_time = float(match.group("time"))
            unit_map = {"s": 1, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}
            times.append(raw_time * unit_map[match.group("unit")])

    while process.poll() is None:
        for key, _ in sel.select():
            line = key.fileobj.readline()
            if line:
                file = sys.stdout if key.data == "stdout" else sys.stderr
                handle_output(line, file)

    for line in process.stdout:
        handle_output(line, sys.stdout)
    for line in process.stderr:
        handle_output(line, sys.stderr)

    if process.returncode != 0:
        # If the benchmark failed, retry it once --- not sure why it would fail,
        # just in case.
        print(
            f"{binary} {timer_name}: " f"exit code {process.returncode}, retrying in 1s"
        )
        time.sleep(1)
        return run_benchmark_rust_once(binary, timer_name, env, agg_fn)

    result = agg_fn(times)
    print(f"{binary} {timer_name}: {result}")
    return result


def run_benchmark(
    build: str,  # The build directory
    test_name: str,  # The name of the test to run
    timer_name: str,  # The name of the timer to use
    env: dict[str, str],  # The environment variables to use
    agg_fn: Callable[
        [list[float]], float
    ] = min,  # The function to aggregate the results
    num_runs: int = 5,  # The number of times to run the benchmark
) -> float:
    """Run a benchmark multiple times and aggregate the results."""
    times = []
    for _ in range(num_runs):
        times.append(run_benchmark_once(build, test_name, timer_name, env, agg_fn))
    return agg_fn(times)


def check_and_get_commit_hash(repo_path: Path, watch_prefixes: set[str]) -> str:
    """Check if the repo is clean for all paths in watch_prefixes, and return
    the commit hash."""
    repo = pygit2.Repository(str(repo_path))
    status = repo.status()
    changed_files = [
        (file, status)
        for file, status in status.items()
        if any(file.startswith(prefix) for prefix in watch_prefixes)
    ]
    if changed_files:
        print(f"Changed files in {repo_path} that has not been committed:")
        from pygit2.enums import FileStatus

        status_str = {
            FileStatus.WT_NEW: "NEW",
            FileStatus.WT_MODIFIED: "MODIFIED",
            FileStatus.WT_DELETED: "DELETED",
            FileStatus.WT_RENAMED: "RENAMED",
            FileStatus.WT_TYPECHANGE: "TYPECHANGE",
        }
        for file, status in changed_files:
            print(f"  {file} is {status_str[status]}")

        print("Press ENTER to confirm")
        input()
    head_commit = str(repo.head.target)[:8]
    return head_commit


LLVM_WATCH_PREFIX = {"llvm/lib/", "llvm/include/"}


def get_opencilk_commit_hash() -> str:
    """Get the commit hash of the OpenCilk repo."""

    pattern = re.compile(
        r'"CMAKE_CXX_COMPILER":\s+"(?P<path>.*opencilk.*)/bin/clang\+\+"'
    )
    base_path = None
    with open("CMakeUserPresets.json", "r") as f:
        for line in f:
            if match := pattern.search(line):
                base_path = Path(match.group("path"))
    if base_path is None:
        raise RuntimeError("Could not find OpenCilk repo path")
    if is_on_cluster():
        with open(base_path / "commit", "r") as f:
            return f.read().strip()[:8]
    try:
        return check_and_get_commit_hash(
            base_path / "../opencilk-project",
            LLVM_WATCH_PREFIX,
        )
    except:
        return check_and_get_commit_hash(
            base_path.parent,
            LLVM_WATCH_PREFIX,
        )


def get_kitsune_commit_hash() -> str:
    """Get the commit hash of the Kitsune repo."""

    pattern = re.compile(
        r'"CMAKE_CXX_COMPILER_LAUNCHER":\s+"(?P<path>.*)/cilk-kitsune/ock\+\+\.py"'
    )
    base_path = None
    with open("CMakeUserPresets.json", "r") as f:
        for line in f:
            if match := pattern.search(line):
                base_path = Path(match.group("path"))
    if base_path is None:
        raise RuntimeError("Could not find Kitsune repo path")
    if is_on_cluster():
        with open(base_path / "commit", "r") as f:
            return f.read().strip()[:8]
    return check_and_get_commit_hash(
        base_path / "../kitsune",
        LLVM_WATCH_PREFIX,
    )


def get_test_bench_commit_hash() -> str:
    """Get the commit hash of the test bench."""
    return check_and_get_commit_hash(
        Path(__file__).parent.parent,
        {"CMakeLists.txt", "include/", "src/"},
    )
