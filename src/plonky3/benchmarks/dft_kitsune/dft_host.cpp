// Host harness for Kitsune BabyBear DFT (CPU forall / GPU forall).

#include "babybear_field.h"

#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <kitsune.h>
// kitsune.h defines sync/spawn macros that collide with libstdc++.
#undef sync
#undef spawn

extern "C" void __kitcuda_sync_current_stream();

void run_dft_device(uint32_t *x, const uint32_t *omega_br, size_t n,
                    size_t width, int batch);

static size_t bitrev(size_t x, int bits) {
  size_t r = 0;
  for (int i = 0; i < bits; ++i) {
    r = (r << 1) | (x & 1);
    x >>= 1;
  }
  return r;
}

static void fill_twiddles(uint32_t *omega_br, size_t n) {
  const int log_n = int(std::bit_width(n - 1));
  const uint32_t root = bb::to_monty(bb::TWO_ADIC_GEN[log_n]);
  for (size_t i = 0; i < n / 2; ++i)
    omega_br[i] = bb::fpow(root, uint64_t(bitrev(i, log_n - 1)));
}

static void dft_ref(uint32_t *x, const uint32_t *omega_br, size_t n,
                    size_t width) {
  const int log_n = int(std::bit_width(n - 1));
  for (int log_m = 0, log_t = log_n - 1; log_m < log_n; ++log_m, --log_t) {
    const size_t t = size_t{1} << log_t;
    for (size_t ij = 0; ij < n / 2; ++ij) {
      const size_t i = ij >> log_t;
      const size_t j = (i << (log_t + 1)) + (ij & (t - 1));
      for (size_t col = 0; col < width; ++col) {
        const size_t lo = j * width + col;
        const size_t hi = (j + t) * width + col;
        const uint32_t twiddled =
            (i == 0) ? x[hi] : bb::fmul(x[hi], omega_br[i]);
        x[hi] = bb::fsub(x[lo], twiddled);
        x[lo] = bb::fadd(x[lo], twiddled);
      }
    }
  }
}

static void maybe_sync() {
#if defined(_tapir_cuda_target)
  __kitcuda_sync_current_stream();
#endif
}

static const char *backend_name() {
#if defined(P3_BENCH_MODE)
  return P3_BENCH_MODE;
#elif defined(_tapir_cuda_target)
  return "kitsune_cuda";
#else
  return "kitsune_opencilk";
#endif
}

template <class F> static double timed(F &&f, int warmup, int trials) {
  for (int i = 0; i < warmup; ++i)
    f();
  maybe_sync();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < trials; ++i)
    f();
  maybe_sync();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() /
         double(trials);
}

static int run(int log_n, int width, int batch, int trials, bool check) {
  const size_t n = size_t{1} << log_n;
  const size_t elems = n * size_t(width) * size_t(batch);
  uint32_t *x = alloc<uint32_t>(elems);
  uint32_t *omega = alloc<uint32_t>(n / 2);
  fill_twiddles(omega, n);

  std::vector<uint32_t> input(elems);
  for (size_t i = 0; i < elems; ++i)
    input[i] = bb::to_monty(uint32_t(i * 17u + 3u));

  if (check) {
    std::vector<uint32_t> ref(n * size_t(width));
    std::memcpy(ref.data(), input.data(), ref.size() * sizeof(uint32_t));
    dft_ref(ref.data(), omega, n, size_t(width));
    std::memcpy(x, input.data(), elems * sizeof(uint32_t));
    run_dft_device(x, omega, n, size_t(width), batch);
    maybe_sync();
    size_t mism = 0;
    for (size_t i = 0; i < ref.size(); ++i)
      if (x[i] != ref[i])
        ++mism;
    fprintf(stderr, "  [%s] verify_mismatches=%zu (log_n=%d width=%d batch=%d)\n",
            backend_name(), mism, log_n, width, batch);
    if (mism != 0) {
      dealloc(x);
      dealloc(omega);
      return 1;
    }
  }

  std::memcpy(x, input.data(), elems * sizeof(uint32_t));
  const double ms = timed(
      [&] { run_dft_device(x, omega, n, size_t(width), batch); }, 5, trials);
  // One "transform" = one height-n DFT across `width` columns.
  const double transforms = double(batch);
  printf("%s,%d,%d,%d,%.6f,%.6f\n", backend_name(), log_n, width, batch, ms,
         ms / transforms);
  fflush(stdout);
  dealloc(x);
  dealloc(omega);
  return 0;
}

int main(int argc, char **argv) {
  // CLI: ./bin log_n [width=1] [batch=1] [trials=20]
  if (argc >= 2) {
    const int log_n = atoi(argv[1]);
    const int width = argc >= 3 ? atoi(argv[2]) : 1;
    const int batch = argc >= 4 ? atoi(argv[3]) : 1;
    const int trials = argc >= 5 ? atoi(argv[4]) : 20;
    printf("mode,log_n,width,batch,ms_per_call,ms_per_batch_item\n");
    return run(log_n, width, batch, trials,
               /*check=*/(log_n <= 16 && width * batch <= 64));
  }

  printf("mode,log_n,width,batch,ms_per_call,ms_per_batch_item\n");
  const int logs[] = {14, 15, 16, 17, 18, 19, 20, 21};
  const int widths[] = {1, 16, 64};
  int rc = 0;
  for (int lg : logs) {
    for (int w : widths) {
      if ((size_t{1} << lg) * size_t(w) > (size_t{1} << 26))
        continue;
      rc |= run(lg, w, 1, 20, /*check=*/(lg <= 16 && w <= 16));
    }
  }
  return rc;
}
