// OpenCilk CPU baseline using the in-tree Radix2Bowers DFT (cilk_for).

#include "p3_baby_bear.hpp"
#include "p3_dft.hpp"
#include "p3_matrix.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using BabyBear = p3_baby_bear::BabyBear;

template <class F> static double timed(F &&f, int warmup, int trials) {
  for (int i = 0; i < warmup; ++i)
    f();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < trials; ++i)
    f();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() /
         double(trials);
}

static int run(int log_n, int width, int trials) {
  const std::size_t n = std::size_t{1} << log_n;
  const std::size_t elems = n * std::size_t(width);
  std::vector<BabyBear> input(elems);
  std::vector<BabyBear> work(elems);
  for (std::size_t i = 0; i < elems; ++i)
    input[i] = BabyBear::from_u32(static_cast<std::uint32_t>(i * 17u + 3u));

  p3_dft::Radix2Bowers dft;
  auto once = [&] {
    std::memcpy(work.data(), input.data(), elems * sizeof(BabyBear));
    p3_matrix::RowMajorMatrix<BabyBear> matrix(
        p3_matrix::MatrixVector<BabyBear>(work.begin(), work.end()),
        static_cast<std::size_t>(width));
    matrix = dft.dft_batch(std::move(matrix));
    volatile auto sink = matrix.at(0, 0).monty_value();
    (void)sink;
  };

  const double ms = timed(once, 3, trials);
  printf("opencilk_bowers,%d,%d,1,%.6f,%.6f\n", log_n, width, ms, ms);
  fflush(stdout);
  return 0;
}

int main(int argc, char **argv) {
  const int log_n = argc >= 2 ? std::atoi(argv[1]) : 16;
  const int width = argc >= 3 ? std::atoi(argv[2]) : 1;
  const int trials = argc >= 4 ? std::atoi(argv[3]) : 20;
  printf("mode,log_n,width,batch,ms_per_call,ms_per_batch_item\n");
  return run(log_n, width, trials);
}
