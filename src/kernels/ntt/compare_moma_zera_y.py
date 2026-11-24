#!/usr/bin/env python3
"""Compare MoMA GPU packed outputs to Zera.

Generated MoMA kernels launch grid.x=2 but later stages often ignore
blockIdx and share P1/P2, so only the first transform is meaningful.
"""
import sys

P = 7027743565212848765676440327064703729222336898800080028220957462729896510181
INR = 4

def load(path):
    data = open(path, "rb").read()
    words = [int.from_bytes(data[i : i + 8], "little") for i in range(0, len(data), 8)]
    out = []
    for i in range(0, len(words), INR):
        v = 0
        for w in words[i : i + INR]:
            v = (v << 64) + w
        out.append(v % P)
    return out

def main():
    za, mb = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else None
    a, b = load(za), load(mb)
    if n is None:
        n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if len(a) != len(b):
        print(f"COMPARE_FAIL len {len(a)} vs {len(b)}")
        return 1
    bad = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if bad:
        print(f"COMPARE_FAIL {len(bad)}/{len(a)}  first_idx={bad[0]}")
        return 1
    print(f"COMPARE_OK {len(a)} field elements (first NTT, equal mod p)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
