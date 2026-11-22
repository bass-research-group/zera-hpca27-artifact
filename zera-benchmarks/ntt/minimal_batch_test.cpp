// Minimal test: verify cilk_for vs for overhead
#include "icicle/curves/params/bn254.h"
#include <iostream>
#include <memory>
#include <vector>
#include <ctimer.h>
#include "cilk.h"

using namespace bn254;

#define cilk_gpu_for [[tapir::target("cuda"), tapir::grain_size(1)]] cilk_for

// Simple GPU reduction - same for both
void gpu_work(scalar_t *data, size_t n) {
    cilk_gpu_for (size_t i = 0; i < n; i++) {
        data[i] = data[i] * data[i];
    }
}

int main(int argc, char *argv[]) {
    size_t n = 1 << 16;
    int batch_size = argc >= 2 ? std::atoi(argv[1]) : 1;
    int trials = 100;
    
    auto data = std::make_unique<scalar_t[]>(n * batch_size);
    scalar_t::rand_host_many(data.get(), n * batch_size);
    
    // Warmup
    for (int i = 0; i < 5; i++) {
#ifdef USE_CILK_FOR
        cilk_for (int b = 0; b < batch_size; b++) {
            gpu_work(data.get() + b * n, n);
        }
#else
        for (int b = 0; b < batch_size; b++) {
            gpu_work(data.get() + b * n, n);
        }
#endif
    }
    
    ctimer_t t;
    ctimer_start(&t);
    for (int i = 0; i < trials; i++) {
#ifdef USE_CILK_FOR
        cilk_for (int b = 0; b < batch_size; b++) {
            gpu_work(data.get() + b * n, n);
        }
#else
        for (int b = 0; b < batch_size; b++) {
            gpu_work(data.get() + b * n, n);
        }
#endif
    }
    ctimer_stop(&t);
    ctimer_measure(&t);
    
    double avg_ms = (timespec_nsec(t.elapsed) / 1000000.0) / trials;
    
#ifdef USE_CILK_FOR
    std::cout << "cilk_for," << batch_size << "," << avg_ms << std::endl;
#else
    std::cout << "for," << batch_size << "," << avg_ms << std::endl;
#endif
    
    return 0;
}
