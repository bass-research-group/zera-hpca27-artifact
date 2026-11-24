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
    return f"{timestamp}-{benchmark_name}-{machine_name}"


def run_benchmark_once(
    build: str,  # The build directory
    args: list[str],
    env: dict[str, str] = {},  # The environment variables to use
    pre_args: list[str] = [],
) -> float:
    """Run a benchmark using the given environment variables."""
    args = pre_args + [f"{build}/cpp-msm"] + args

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

    timer_regex = re.compile(r"Total time is (?P<time>\d+) ms")
    times = []

    def handle_output(line: str, file: TextIO):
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
        raise RuntimeError(f"Benchmark failed with exit code {process.returncode}")
    return times[0]
