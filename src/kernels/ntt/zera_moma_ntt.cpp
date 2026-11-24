// GPU NTT matching MoMA's SPIRAL n=8 definition (ntt.py Cooley–Tukey) on the
// default 256-bit-limb / 252-bit Barrett modulus.
#include "moma252_field.h"
using namespace moma252;
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <bit>
#include <ctimer.h>
#include <kitsune.h>

extern "C" void __kitcuda_sync_current_stream();

static int clog2_i(size_t x) { return x <= 1 ? 0 : (int)std::bit_width(x - 1); }

static uint64_t splitmix(uint64_t &s) {
  uint64_t z = (s += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

static void words_to_scalar(const uint64_t w[4], scalar_t &out) {
  storage<8> st{};
  st.limbs[0] = (uint32_t)w[3];
  st.limbs[1] = (uint32_t)(w[3] >> 32);
  st.limbs[2] = (uint32_t)w[2];
  st.limbs[3] = (uint32_t)(w[2] >> 32);
  st.limbs[4] = (uint32_t)w[1];
  st.limbs[5] = (uint32_t)(w[1] >> 32);
  st.limbs[6] = (uint32_t)w[0];
  st.limbs[7] = (uint32_t)(w[0] >> 32);
  out.limbs_storage = st;
  out = out.to_montgomery();
}

static void scalar_to_words(const scalar_t &in, uint64_t w[4]) {
  const scalar_t v = in.from_montgomery();
  const uint32_t *l = v.limbs_storage.limbs;
  w[3] = (uint64_t)l[0] | ((uint64_t)l[1] << 32);
  w[2] = (uint64_t)l[2] | ((uint64_t)l[3] << 32);
  w[1] = (uint64_t)l[4] | ((uint64_t)l[5] << 32);
  w[0] = (uint64_t)l[6] | ((uint64_t)l[7] << 32);
}

static void ntt_ct_cpu(scalar_t *a, const scalar_t *tw, size_t n) {
  const int log_n = clog2_i(n);
  for (int s = 0; s < log_n; s++) {
    const size_t dist = n >> (s + 1);
    const size_t ngrp = (size_t)1 << s;
    for (size_t g = 0; g < ngrp; g++) {
      const size_t widx = ngrp + g;
      const size_t base = g * (2 * dist);
      for (size_t i = 0; i < dist; i++) {
        const scalar_t t = a[base + i + dist] * tw[widx];
        const scalar_t u = a[base + i];
        a[base + i] = u + t;
        a[base + i + dist] = u - t;
      }
    }
  }
}

__attribute__((noinline))
static void ntt_ct_stage(scalar_t *x, const scalar_t *tw, size_t n, size_t dist, size_t ngrp, int batch) {
  const size_t n2 = n / 2;
  forall (size_t ij = 0; ij < (size_t)batch * n2; ij++) {
    const size_t b = ij / n2;
    const size_t k = ij - b * n2;
    const size_t g = k / dist;
    const size_t i = k - g * dist;
    const size_t widx = ngrp + g;
    const size_t base = b * n + g * (2 * dist);
    const scalar_t t = x[base + i + dist] * tw[widx];
    const scalar_t u = x[base + i];
    x[base + i] = u + t;
    x[base + i + dist] = u - t;
  }
}

static void ntt_ct_gpu(scalar_t *x, const scalar_t *tw, size_t n, int batch) {
  const int log_n = clog2_i(n);
  for (int s = 0; s < log_n; s++) {
    ntt_ct_stage(x, tw, n, n >> (s + 1), (size_t)1 << s, batch);
    __kitcuda_sync_current_stream();
  }
}

static bool write_u64(const char *path, const uint64_t *d, size_t nwords) {
  FILE *f = fopen(path, "wb");
  if (!f) return false;
  const bool ok = fwrite(d, 8, nwords, f) == nwords;
  fclose(f);
  return ok;
}

int main(int argc, char **argv) {
  const int log_n = argc > 1 ? atoi(argv[1]) : 3;
  const int batch = argc > 2 ? atoi(argv[2]) : 2;
  const int trials = argc > 3 ? atoi(argv[3]) : 20;
  const char *dir = argc > 4 ? argv[4] : "ntt/moma_work";
  const size_t n = (size_t)1 << log_n;
  const int INR = 4;
  const size_t ne = n * (size_t)INR * (size_t)batch;

  std::vector<uint64_t> hx(ne), ht(ne), hy(ne);
  uint64_t seed = 0xC0FFEEULL + (uint64_t)log_n * 1009 + (uint64_t)batch;
  for (size_t i = 0; i < n * INR; i++)
    ht[i] = splitmix(seed);
  for (size_t e = 0; e < n; e++)
    ht[e * INR + 0] &= 0x0fffffffffffffffull;
  for (int b = 1; b < batch; b++)
    memcpy(&ht[(size_t)b * n * INR], ht.data(), n * INR * 8);
  for (size_t i = 0; i < ne; i++)
    hx[i] = splitmix(seed);
  for (size_t e = 0; e < n * (size_t)batch; e++)
    hx[e * INR + 0] &= 0x0fffffffffffffffull;

  std::vector<scalar_t> xh(n * (size_t)batch), twh(n);
  for (size_t i = 0; i < n; i++)
    words_to_scalar(&ht[i * INR], twh[i]);
  for (int b = 0; b < batch; b++) {
    for (size_t i = 0; i < n; i++)
      words_to_scalar(&hx[(size_t)b * n * INR + i * INR], xh[(size_t)b * n + i]);
  }

  scalar_t *x = (scalar_t *)malloc(n * (size_t)batch * sizeof(scalar_t));
  scalar_t *tw = (scalar_t *)malloc(n * sizeof(scalar_t));
  memcpy(tw, twh.data(), n * sizeof(scalar_t));

  std::vector<scalar_t> ref = xh;
  for (int b = 0; b < batch; b++)
    ntt_ct_cpu(ref.data() + (size_t)b * n, tw, n);

  memcpy(x, xh.data(), n * (size_t)batch * sizeof(scalar_t));
  ntt_ct_gpu(x, tw, n, batch);
  __kitcuda_sync_current_stream();

  size_t mismatches = 0;
  for (size_t i = 0; i < n * (size_t)batch; i++) {
    if (x[i] != ref[i])
      mismatches++;
  }
  printf("zera_gpu_vs_cpu,%d,%d,%s,%zu\n", log_n, batch, mismatches ? "FAIL" : "OK", mismatches);

  memcpy(x, xh.data(), n * (size_t)batch * sizeof(scalar_t));
  for (int i = 0; i < 5; i++) {
    ntt_ct_gpu(x, tw, n, batch);
    memcpy(x, xh.data(), n * (size_t)batch * sizeof(scalar_t));
  }
  __kitcuda_sync_current_stream();
  ctimer_t t;
  ctimer_start(&t);
  for (int i = 0; i < trials; i++) {
    memcpy(x, xh.data(), n * (size_t)batch * sizeof(scalar_t));
    ntt_ct_gpu(x, tw, n, batch);
  }
  __kitcuda_sync_current_stream();
  ctimer_stop(&t);
  ctimer_measure(&t);
  const double ms = (timespec_nsec(t.elapsed) / 1e6) / trials;
  printf("zera,%d,%d,%.6f,%.6f\n", log_n, batch, ms, ms / batch);

  for (int b = 0; b < batch; b++)
    for (size_t i = 0; i < n; i++)
      scalar_to_words(ref[(size_t)b * n + i], &hy[(size_t)b * n * INR + i * INR]);

  char px[512], pt[512], py[512];
  snprintf(px, sizeof px, "%s/x_n%d_b%d.bin", dir, (int)n, batch);
  snprintf(pt, sizeof pt, "%s/tw_n%d_b%d.bin", dir, (int)n, batch);
  snprintf(py, sizeof py, "%s/y_zera_n%d_b%d.bin", dir, (int)n, batch);
  if (!write_u64(px, hx.data(), ne) || !write_u64(pt, ht.data(), ne) || !write_u64(py, hy.data(), ne)) {
    fprintf(stderr, "failed to write bin dumps\n");
    return 1;
  }
  printf("wrote %s %s %s\n", px, pt, py);
  free(x);
  free(tw);
  return mismatches ? 1 : 0;
}
