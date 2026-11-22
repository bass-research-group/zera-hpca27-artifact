# BLS12-381 G1 MSM Benchmark

RTX 5080, CUDA 12.9, Rust 1.93.1; 5 warmups and 50 samples.

| Size | GPU-only median | 5% CPU + GPU median |
| ---: | ---: | ---: |
| `2^18` | 23.145 ms | 22.906 ms |
| `2^19` | 37.681 ms | 36.631 ms |
| `2^20` | 64.070 ms | 61.590 ms |
| `2^21` | 115.521 ms | 112.335 ms |
