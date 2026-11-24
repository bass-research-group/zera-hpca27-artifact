#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#include <ctimer.h>

typedef unsigned __int128 u128;

struct F256 { uint64_t d[4]; };

static __host__ __device__ F256 modulus_p() {
  return F256{{110284433727701733ull, 11699887188515191472ull,
               17437661732209204557ull, 1119584142725373099ull}};
}
static __host__ __device__ F256 barrett_mu() {
  return F256{{15397401887660510208ull, 4314885762678104894ull,
               2990247830844199288ull, 9498012306956848941ull}};
}

static void ck(cudaError_t e, const char *w) {
  if (e != cudaSuccess) {
    fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
    std::exit(1);
  }
}

static __host__ __device__ F256 from_be(const uint64_t be[4]) {
  return F256{{be[3], be[2], be[1], be[0]}};
}
static __host__ __device__ void to_be(const F256 &x, uint64_t be[4]) {
  be[0] = x.d[3]; be[1] = x.d[2]; be[2] = x.d[1]; be[3] = x.d[0];
}

static __host__ __device__ int cmp(const F256 &a, const F256 &b) {
  for (int i = 3; i >= 0; i--) {
    if (a.d[i] < b.d[i]) return -1;
    if (a.d[i] > b.d[i]) return 1;
  }
  return 0;
}
static __host__ __device__ F256 add_raw(const F256 &a, const F256 &b) {
  F256 r{};
  u128 c = 0;
  for (int i = 0; i < 4; i++) {
    c += (u128)a.d[i] + b.d[i];
    r.d[i] = (uint64_t)c;
    c >>= 64;
  }
  return r;
}
static __host__ __device__ F256 sub_raw(const F256 &a, const F256 &b) {
  F256 r{};
  uint64_t br = 0;
  for (int i = 0; i < 4; i++) {
    u128 t = (u128)a.d[i] - b.d[i] - br;
    r.d[i] = (uint64_t)t;
    br = (t >> 127) & 1;
  }
  return r;
}
static __host__ __device__ F256 addm(const F256 &a, const F256 &b) {
  const F256 p = modulus_p();
  F256 t = add_raw(a, b);
  return cmp(t, p) >= 0 ? sub_raw(t, p) : t;
}
static __host__ __device__ F256 subm(const F256 &a, const F256 &b) {
  const F256 p = modulus_p();
  return cmp(a, b) >= 0 ? sub_raw(a, b) : sub_raw(add_raw(a, p), b);
}

static __host__ __device__ void mul4(uint64_t r[8], const uint64_t a[4], const uint64_t b[4]) {
  for (int i = 0; i < 8; i++) r[i] = 0;
  for (int i = 0; i < 4; i++) {
    u128 carry = 0;
    for (int j = 0; j < 4; j++) {
      carry += (u128)r[i + j] + (u128)a[i] * b[j];
      r[i + j] = (uint64_t)carry;
      carry >>= 64;
    }
    r[i + 4] += (uint64_t)carry;
  }
}

// LE right shift of n limbs
static __host__ __device__ void shr_le(uint64_t *o, const uint64_t *a, int n, int bits) {
  const int w = bits / 64, b = bits % 64;
  for (int i = 0; i < n; i++) {
    const int s = i + w;
    uint64_t v = 0;
    if (s < n) v = a[s] >> b;
    if (b && s + 1 < n) v |= a[s + 1] << (64 - b);
    o[i] = v;
  }
}

static __host__ __device__ void mul_nx4(uint64_t *r, int nr, const uint64_t *a, int na, const uint64_t b[4]) {
  for (int i = 0; i < nr; i++) r[i] = 0;
  for (int i = 0; i < na; i++) {
    u128 carry = 0;
    for (int j = 0; j < 4; j++) {
      if (i + j >= nr) break;
      carry += (u128)r[i + j] + (u128)a[i] * b[j];
      r[i + j] = (uint64_t)carry;
      carry >>= 64;
    }
    if (i + 4 < nr) r[i + 4] += (uint64_t)carry;
  }
}

static __host__ __device__ F256 mulm(const F256 &a, const F256 &b) {
  uint64_t prod[8];
  mul4(prod, a.d, b.d);
  constexpr int MBITS = 252;
  uint64_t shifted[8];
  shr_le(shifted, prod, 8, MBITS - 2); // >> 250
  const F256 mu = barrett_mu();
  const F256 p = modulus_p();
  uint64_t amu[12];
  mul_nx4(amu, 12, shifted, 8, mu.d);
  uint64_t qwide[12];
  shr_le(qwide, amu, 12, MBITS + 5);
  uint64_t qp[8];
  mul4(qp, qwide, p.d);
  // t = prod - qp (512-bit)
  uint64_t t[8], br = 0;
  for (int i = 0; i < 8; i++) {
    u128 x = (u128)prod[i] - qp[i] - br;
    t[i] = (uint64_t)x;
    br = (x >> 127) & 1;
  }
  F256 r{{t[0], t[1], t[2], t[3]}};
  if (cmp(r, p) > 0)
    r = sub_raw(r, p);
  return r;
}

static __host__ void ntt_ct_cpu(F256 *a, const F256 *tw, int n) {
  const int log_n = 31 - __builtin_clz(n);
  for (int s = 0; s < log_n; s++) {
    const int dist = n >> (s + 1);
    const int ngrp = 1 << s;
    for (int g = 0; g < ngrp; g++) {
      const int widx = ngrp + g;
      const int base = g * (2 * dist);
      for (int i = 0; i < dist; i++) {
        const F256 t = mulm(tw[widx], a[base + i + dist]);
        const F256 u = a[base + i];
        a[base + i] = addm(u, t);
        a[base + i + dist] = subm(u, t);
      }
    }
  }
}

__global__ void ntt_ct_stage(F256 *x, const F256 *tw, int n, int dist, int ngrp, int batch) {
  const int n2 = n / 2;
  const int ij = blockIdx.x * blockDim.x + threadIdx.x;
  if (ij >= batch * n2) return;
  const int b = ij / n2;
  const int k = ij - b * n2;
  const int g = k / dist;
  const int i = k - g * dist;
  const int widx = ngrp + g;
  const int base = b * n + g * (2 * dist);
  const F256 t = mulm(tw[widx], x[base + i + dist]);
  const F256 u = x[base + i];
  x[base + i] = addm(u, t);
  x[base + i + dist] = subm(u, t);
}

static void ntt_ct_gpu(F256 *dx, const F256 *dtw, int n, int batch) {
  const int log_n = 31 - __builtin_clz(n);
  const int n2 = n / 2;
  for (int s = 0; s < log_n; s++) {
    const int dist = n >> (s + 1);
    const int ngrp = 1 << s;
    const int threads = 256;
    const int blocks = (batch * n2 + threads - 1) / threads;
    ntt_ct_stage<<<blocks, threads>>>(dx, dtw, n, dist, ngrp, batch);
    ck(cudaGetLastError(), "stage");
    ck(cudaDeviceSynchronize(), "stage sync");
  }
}

static uint64_t splitmix(uint64_t &s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

static bool write_u64(const char *path, const uint64_t *d, size_t n) {
  FILE *f = fopen(path, "wb");
  if (!f) return false;
  bool ok = fwrite(d, 8, n, f) == n;
  fclose(f);
  return ok;
}

int main(int argc, char **argv) {
  cudaDeviceProp prop{};
  ck(cudaGetDeviceProperties(&prop, 0), "props");
  printf("gpu,%s\n", prop.name);

  const int log_n = argc > 1 ? atoi(argv[1]) : 3;
  const int batch = argc > 2 ? atoi(argv[2]) : 2;
  const int trials = argc > 3 ? atoi(argv[3]) : 20;
  const char *dir = argc > 4 ? argv[4] : "ntt/moma_work";
  const int n = 1 << log_n;
  const int INR = 4;
  const size_t ne = (size_t)n * INR * batch;

  std::vector<uint64_t> hx(ne), ht(ne), hy(ne);
  uint64_t seed = 0xC0FFEEULL + (uint64_t)log_n * 1009 + (uint64_t)batch;
  for (size_t i = 0; i < (size_t)n * INR; i++) ht[i] = splitmix(seed);
  for (int e = 0; e < n; e++) ht[e * INR] &= 0x0fffffffffffffffull;
  for (int b = 1; b < batch; b++)
    memcpy(&ht[(size_t)b * n * INR], ht.data(), (size_t)n * INR * 8);
  for (size_t i = 0; i < ne; i++) hx[i] = splitmix(seed);
  for (size_t e = 0; e < (size_t)n * batch; e++) hx[e * INR] &= 0x0fffffffffffffffull;

  std::vector<F256> xh((size_t)n * batch), twh(n), ref((size_t)n * batch);
  for (int i = 0; i < n; i++) twh[i] = from_be(&ht[i * INR]);
  for (int b = 0; b < batch; b++)
    for (int i = 0; i < n; i++)
      xh[(size_t)b * n + i] = from_be(&hx[(size_t)b * n * INR + i * INR]);
  ref = xh;
  for (int b = 0; b < batch; b++)
    ntt_ct_cpu(ref.data() + b * n, twh.data(), n);

  F256 *dx, *dtw;
  ck(cudaMalloc(&dx, (size_t)n * batch * sizeof(F256)), "dx");
  ck(cudaMalloc(&dtw, (size_t)n * sizeof(F256)), "dtw");
  ck(cudaMemcpy(dtw, twh.data(), (size_t)n * sizeof(F256), cudaMemcpyHostToDevice), "tw");
  ck(cudaMemcpy(dx, xh.data(), (size_t)n * batch * sizeof(F256), cudaMemcpyHostToDevice), "x");
  ntt_ct_gpu(dx, dtw, n, batch);
  std::vector<F256> got((size_t)n * batch);
  ck(cudaMemcpy(got.data(), dx, (size_t)n * batch * sizeof(F256), cudaMemcpyDeviceToHost), "got");
  size_t bad = 0;
  for (size_t i = 0; i < (size_t)n * batch; i++)
    if (memcmp(&got[i], &ref[i], sizeof(F256))) bad++;
  printf("zera_gpu_vs_cpu,%d,%d,%s,%zu\n", log_n, batch, bad ? "FAIL" : "OK", bad);

  ck(cudaMemcpy(dx, xh.data(), (size_t)n * batch * sizeof(F256), cudaMemcpyHostToDevice), "w");
  for (int i = 0; i < 5; i++)
    ntt_ct_gpu(dx, dtw, n, batch);
  ck(cudaDeviceSynchronize(), "warmup");

  cudaEvent_t ev0, ev1;
  ck(cudaEventCreate(&ev0), "ev0");
  ck(cudaEventCreate(&ev1), "ev1");
  ck(cudaEventRecord(ev0), "rec0");
  for (int i = 0; i < trials; i++)
    ntt_ct_gpu(dx, dtw, n, batch);
  ck(cudaEventRecord(ev1), "rec1");
  ck(cudaEventSynchronize(ev1), "timed");
  float gpu_ms = 0;
  ck(cudaEventElapsedTime(&gpu_ms, ev0, ev1), "elapsed");
  const double ms = (double)gpu_ms / trials;
  printf("zera,%d,%d,%.6f,%.6f\n", log_n, batch, ms, ms / batch);
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);

  for (int b = 0; b < batch; b++)
    for (int i = 0; i < n; i++)
      to_be(ref[(size_t)b * n + i], &hy[(size_t)b * n * INR + i * INR]);

  char px[512], pt[512], py[512];
  snprintf(px, sizeof px, "%s/x_n%d_b%d.bin", dir, n, batch);
  snprintf(pt, sizeof pt, "%s/tw_n%d_b%d.bin", dir, n, batch);
  snprintf(py, sizeof py, "%s/y_zera_n%d_b%d.bin", dir, n, batch);
  if (!write_u64(px, hx.data(), ne) || !write_u64(pt, ht.data(), ne) || !write_u64(py, hy.data(), ne))
    return 1;
  printf("wrote %s %s %s\n", px, pt, py);
  return bad ? 1 : 0;
}
