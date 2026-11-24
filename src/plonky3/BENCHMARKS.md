# Rust/C++ performance comparison

`benchmarks/translation_compare.cpp` and the matching Rust benchmark at
`../Plonky3-profile/matrix/benches/translation_compare.rs` exercise the
proof-reachable portions of `p3_field`, `p3_monty_31`/`p3_baby_bear`,
`p3_matrix`, and `p3_util`. Both harnesses use the same deterministic inputs,
problem sizes, adaptive 100 ms samples, seven-sample medians, and logical
operation counts.

Run the complete comparison from this directory:

```sh
./benchmarks/compare.py
```

The runner builds both implementations with `-O3`/release settings and native
CPU instructions, prints a Markdown ratio table, and exits unsuccessfully when
any C++ case is more than 10x slower than Rust. Override the guardrail with
`P3_BENCH_MAX_SLOWDOWN` when investigating a different threshold.

## Verified baseline

Measured on 2026-07-23 in the shared x86-64 workspace after the cache-aware
bit-reversal optimization:

| benchmark | Rust ns/op | C++ ns/op | C++ / Rust |
|---|---:|---:|---:|
| p3_baby_bear/add | 0.083 | 0.352 | 4.23x |
| p3_monty_31/mul | 0.186 | 0.640 | 3.45x |
| p3_monty_31/inverse | 152.875 | 84.282 | 0.55x |
| p3_field/extension_mul | 3.957 | 15.318 | 3.87x |
| p3_field/batch_inverse | 2.819 | 5.408 | 1.92x |
| p3_matrix/scale | 0.131 | 0.144 | 1.10x |
| p3_matrix/reverse_rows | 0.164 | 0.115 | 0.70x |
| p3_matrix/columnwise_dot_product | 0.481 | 2.997 | 6.23x |
| p3_util/reverse_bits_len | 0.329 | 0.048 | 0.14x |
| p3_util/reverse_slice_index_bits | 0.558 | 0.537 | 0.96x |

The initial C++ large-slice bit reversal took 4.39 ns/element (7.87x Rust).
Porting Rust's chunk-swap and cache-oblivious in-place transpose structure
reduced it to 0.54 ns/element. A large odd-log-size regression test covers the
new path.

The largest remaining difference is the columnwise dot product. Rust uses its
architecture-specific packed BabyBear type to update several columns per SIMD
instruction. The current C++ field layer exposes scalar `NoPacking`, so its
quartic extension kernel remains scalar. It is below the 10x regression gate,
but adding a native packed BabyBear implementation is the clearest future route
to narrowing this residual gap.

Absolute timings vary with CPU frequency and machine load; the ratios from a
single serial invocation are the intended signal.
