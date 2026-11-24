#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include "linear_gkr/verifier.h"
#include "linear_gkr/prover.h"
#include "infrastructure/RS_polynomial.h"
#include "infrastructure/constants.h"
#include "VPD/fri.h"
#include "poly_commitment/poly_commit.h"
#include "icicle/runtime.h"
#include "zera_cilk.h"

void generate_circuit_files(int logn, const char* circuit_path, const char* meta_path) {
    int n = 1 << logn;

    FILE* cf = fopen(circuit_path, "w");
    fprintf(cf, "3\n");

    fprintf(cf, "%d\n", n);
    for (int i = 0; i < n; i++)
        fprintf(cf, "3 %d %d 0\n", i, i);

    fprintf(cf, "%d\n", n);
    for (int i = 0; i < n; i++) {
        int ty = i & 1;
        int u = i;
        int v = (i + n / 2) % n;
        fprintf(cf, "%d %d %d %d\n", ty, i, u, v);
    }

    fprintf(cf, "%d\n", n);
    for (int i = 0; i < n; i++) {
        int ty = i & 1;
        int u = i;
        int v = (i + n / 2) % n;
        fprintf(cf, "%d %d %d %d\n", ty, i, u, v);
    }
    fclose(cf);

    FILE* mf = fopen(meta_path, "w");
    for (int i = 0; i < 3; i++)
        fprintf(mf, "0\n%d 1 %d 0\n", n, logn);
    fclose(mf);
}

void run_bench(int logn) {
    char circuit_path[256], meta_path[256], output_path[256];
    snprintf(circuit_path, sizeof(circuit_path), "/tmp/orion_bench_%d.circuit", logn);
    snprintf(meta_path, sizeof(meta_path), "/tmp/orion_bench_%d.meta", logn);
    snprintf(output_path, sizeof(output_path), "/tmp/orion_bench_%d.out", logn);

    generate_circuit_files(logn, circuit_path, meta_path);

    zk_prover prover;
    zk_verifier verifier;
    verifier.get_prover(&prover);
    verifier.read_circuit(circuit_path, meta_path);
    prover.get_circuit(verifier.C);

    int n = 1 << verifier.C.circuit[0].bit_length;
    prime_field::field_element *inputs = new prime_field::field_element[n];
    for (int i = 0; i < n; i++)
        inputs[i] = prime_field::field_element(i);
    prover.get_witness(inputs, n);
    delete[] inputs;

    cat_reset();

    auto t0 = std::chrono::high_resolution_clock::now();
    bool ok = verifier.verify(output_path);
    auto t1 = std::chrono::high_resolution_clock::now();
    double total_s = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0).count();

    printf("\n=== Orion repo, logn=%d ===\n", logn);
    printf("  Verified: %s\n", ok ? "PASS" : "FAIL");
    printf("  Total wall time: %.2f ms\n", total_s * 1000.0);
    printf("  Prover time (self-reported): %.2f ms\n", prover.total_time * 1000.0);

    FILE* result = fopen(output_path, "r");
    if (result) {
        float p_time, v_time, pred_time, rdl_time;
        int proof_sz;
        if (fscanf(result, "%f %f %f %f %d", &p_time, &v_time, &pred_time, &rdl_time, &proof_sz) == 5) {
            printf("  Prover:   %.2f ms\n", p_time * 1000.0);
            printf("  Verifier: %.2f ms\n", v_time * 1000.0);
            printf("  Proof size: %d bytes\n", proof_sz);
        }
        fclose(result);
    }

    double cat_total = 0;
    for (int c = 0; c < TC_COUNT; c++)
        cat_total += g_cat_ms[c];
    if (cat_total > 0) {
        printf("\n  --- Category Breakdown (Table 2) ---\n");
        const char *names[] = {"map/zip-reduce", "map/zip (no reduce)", "Merkle tree", "NTT", "Other"};
        for (int c = 0; c < TC_COUNT; c++)
            printf("  %-22s %8.2f ms  (%5.1f%%)\n", names[c], g_cat_ms[c], 100.0 * g_cat_ms[c] / cat_total);
        printf("  %-22s %8.2f ms\n", "Instrumented total", cat_total);
    }

    fflush(stdout);

    verifier.delete_self();
    prover.delete_self();
    fri::delete_self();
}

int main(int argc, char** argv) {
    icicle_load_backend_from_env_or_default();
    icicle::Device dev{"CUDA", 0};
    icicle_set_device(dev);

    prime_field::init();

    if (argc > 1) {
        int logn = atoi(argv[1]);
        run_bench(logn);
    } else {
        int sizes[] = {12, 14, 16, 18, 20, 22};
        for (int logn : sizes) {
            run_bench(logn);
        }
    }
    return 0;
}
