import hashlib
import json

LEN = 1024 // 8
INPUT = b"""
SHA-2 is a set of cryptographic hash functions designed by the United States National Security Agency (NSA) first published in 2001.
""".strip()
INPUT = INPUT[:LEN]
INPUT = INPUT + b"\x00" * (LEN - len(INPUT))

INPUT_BITS = [0 for _ in range(len(INPUT) * 8)]
for i, ch in enumerate(INPUT):
    for j in range(8):
        INPUT_BITS[i * 8 + 7 - j] = (ch >> j) & 1

REF_OUTPUT = hashlib.sha256(INPUT, usedforsecurity=False).hexdigest()
print(REF_OUTPUT)

with open("input.json", "w") as f:
    json.dump({"in": [str(b) for b in INPUT_BITS]}, f)
