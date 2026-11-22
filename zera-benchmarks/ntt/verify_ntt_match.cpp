// Verify ICICLE and manual NTT produce same results
#include "icicle/curves/params/bn254.h"
#include "icicle/backend/ntt_config.h"
#include "icicle/ntt.h"
#include <iostream>
#include <memory>
#include <bit>
#include <cmath>

using namespace bn254;

template <std::unsigned_integral T> constexpr auto clog2(T x) -> T {
    return x == 0 ? 0 : std::bit_width(x - 1);
}

inline static auto bit_reverse(size_t x, size_t log_n) -> size_t {
    size_t res = 0;
    for (size_t i = 0; i < log_n; i++) {
        res = (res << 1) | (x & 1);
        x >>= 1;
    }
    return res;
}

// Simple reference NTT (Cooley-Tukey, same as Zera uses)
void reference_ntt(const scalar_t* input, scalar_t* output, size_t n) {
    size_t log_n = clog2(n);
    scalar_t omega = scalar_t::omega(log_n);
    
    // Copy input to output
    for (size_t i = 0; i < n; i++) {
        output[i] = input[i];
    }
    
    // Cooley-Tukey NTT
    for (size_t log_m = 0; log_m < log_n; log_m++) {
        size_t m = 1ULL << log_m;
        size_t t = n >> (log_m + 1);
        
        for (size_t i = 0; i < m; i++) {
            // Compute twiddle: omega^(bit_reverse(i, log_m) * (n / (2*m)))
            size_t exp = bit_reverse(i, log_m) * t;
            scalar_t w = omega.pow(exp);
            
            for (size_t j = 0; j < t; j++) {
                size_t idx0 = i * 2 * t + j;
                size_t idx1 = idx0 + t;
                
                scalar_t tmp = output[idx1] * w;
                output[idx1] = output[idx0] - tmp;
                output[idx0] = output[idx0] + tmp;
            }
        }
    }
}

int main() {
    icicle_load_backend_from_env_or_default();
    icicle_set_device({"CUDA", 0});
    
    int log_n = 10;  // Small size for verification
    size_t n = 1ULL << log_n;
    
    std::cout << "Verifying NTT correctness for n = " << n << std::endl;
    
    // Allocate
    auto input = std::make_unique<scalar_t[]>(n);
    auto output_icicle = std::make_unique<scalar_t[]>(n);
    auto output_ref = std::make_unique<scalar_t[]>(n);
    
    // Initialize with same random values
    scalar_t::rand_host_many(input.get(), n);
    
    // Reference NTT
    reference_ntt(input.get(), output_ref.get(), n);
    
    // ICICLE NTT
    scalar_t basic_root = scalar_t::omega(log_n);
    auto ntt_init_domain_cfg = default_ntt_init_domain_config();
    ConfigExtension backend_cfg_ext;
    backend_cfg_ext.set(CudaBackendConfig::CUDA_NTT_FAST_TWIDDLES_MODE, true);
    ntt_init_domain_cfg.ext = &backend_cfg_ext;
    ntt_init_domain(basic_root, ntt_init_domain_cfg);
    
    NTTConfig<scalar_t> config = default_ntt_config<scalar_t>();
    config.ordering = Ordering::kNN;  // Try natural-to-natural
    config.are_inputs_on_device = true;
    config.are_outputs_on_device = true;
    config.batch_size = 1;
    
    scalar_t* input_d;
    scalar_t* output_d;
    icicle_malloc((void**)&input_d, sizeof(scalar_t) * n);
    icicle_malloc((void**)&output_d, sizeof(scalar_t) * n);
    icicle_copy(input_d, input.get(), sizeof(scalar_t) * n);
    
    ntt(input_d, n, NTTDir::kForward, config, output_d);
    
    icicle_copy(output_icicle.get(), output_d, sizeof(scalar_t) * n);
    
    // Compare outputs
    int mismatches = 0;
    for (size_t i = 0; i < n && mismatches < 5; i++) {
        if (output_icicle[i] != output_ref[i]) {
            std::cout << "Mismatch at index " << i << std::endl;
            mismatches++;
        }
    }
    
    if (mismatches == 0) {
        std::cout << "SUCCESS: All outputs match!" << std::endl;
    } else {
        std::cout << "FAILED: " << mismatches << " mismatches found" << std::endl;
        
        // Try different orderings
        std::cout << "\nTrying different ICICLE orderings..." << std::endl;
        
        Ordering orderings[] = {Ordering::kNN, Ordering::kNR, Ordering::kRN, Ordering::kRR};
        const char* ordering_names[] = {"NN", "NR", "RN", "RR"};
        
        for (int o = 0; o < 4; o++) {
            config.ordering = orderings[o];
            icicle_copy(input_d, input.get(), sizeof(scalar_t) * n);
            ntt(input_d, n, NTTDir::kForward, config, output_d);
            icicle_copy(output_icicle.get(), output_d, sizeof(scalar_t) * n);
            
            int matches = 0;
            for (size_t i = 0; i < n; i++) {
                if (output_icicle[i] == output_ref[i]) matches++;
            }
            std::cout << "Ordering " << ordering_names[o] << ": " << matches << "/" << n << " matches" << std::endl;
        }
    }
    
    icicle_free(input_d);
    icicle_free(output_d);
    ntt_release_domain<scalar_t>();
    
    return 0;
}
