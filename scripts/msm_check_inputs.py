#!/usr/bin/env python3
"""Prepare a small twisted-Edwards MSM from the vendored Yrrid vectors."""

import json
import sys
from pathlib import Path


MODULUS = 8444461749428370424248824938781546531375899335154063827935233455917409239041
D = 3021
IDENTITY = (0, 1, 0, 1)
LOG_N = 6
YRRID = Path(__file__).resolve().parents[1] / "src" / "cpp-msm" / "yrrid"


def add(left, right):
    x1, y1, t1, z1 = left
    x2, y2, t2, z2 = right
    a, b, c, d = x1 * x2, y1 * y2, D * t1 * t2, z1 * z2
    e = (x1 + y1) * (x2 + y2) - a - b
    f, g, h = d - c, d + c, a + b
    return (e * f % MODULUS, g * h % MODULUS, e * h % MODULUS, f * g % MODULUS)


def multiply(point, scalar):
    result = IDENTITY
    while scalar:
        if scalar & 1:
            result = add(result, point)
        point = add(point, point)
        scalar >>= 1
    return result


def write_fixture(root):
    size = 1 << LOG_N
    coordinates = [int(value, 16) for value in (YRRID / "points.hex").read_text().split()]
    scalar_pool = [int(value, 16) for value in (YRRID / "scalars.hex").read_text().split()[:8]]
    points = [(x, y, x * y % MODULUS, 1) for x, y in zip(coordinates[:2 * size:2], coordinates[1:2 * size:2])]
    # Repeated scalar values also exercise concurrent increments to the same buckets.
    scalars = scalar_pool * (size // len(scalar_pool))
    total = IDENTITY
    for point, scalar in zip(points, scalars):
        total = add(total, multiply(point, scalar))
    x, y, _, z = total
    inv_z = pow(z, -1, MODULUS)

    prefix = f"{LOG_N}-power"
    for subdir in ("points", "scalars", "outputs"):
        (root / subdir).mkdir(parents=True, exist_ok=True)
    (root / "points" / f"{prefix}-points.txt").write_text("".join(
        json.dumps(dict(zip("xytz", map(str, p)))) + "\n" for p in points
    ))
    (root / "scalars" / f"{prefix}-scalars.txt").write_text("".join(f"{s}\n" for s in scalars))
    (root / "outputs" / f"{prefix}-output.txt").write_text(
        f"({x * inv_z % MODULUS}, {y * inv_z % MODULUS})\n"
    )


if __name__ == "__main__":
    write_fixture(Path(sys.argv[1]))
    print(LOG_N)
