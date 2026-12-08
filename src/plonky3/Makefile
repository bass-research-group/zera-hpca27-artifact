CXX := $(if $(ZERA_PREFIX),$(ZERA_PREFIX)/bin/clang++,$(or $(OPENCILK_CXX),clang++))
BUILD ?= debug
CPPFLAGS := -Iinclude -Ithird_party/catch2 -MMD -MP
CXXFLAGS_COMMON := -std=c++23 -Wall -Wextra -Wpedantic -Wconversion -Wshadow -fopencilk
CXXFLAGS_debug := -O0 -g3
CXXFLAGS_release := -O3 -DNDEBUG -march=native
CXXFLAGS := $(CXXFLAGS_COMMON) $(CXXFLAGS_$(BUILD))
BUILD_DIR := build/$(BUILD)
TEST_BIN := $(BUILD_DIR)/p3_field_tests
EXAMPLE_BIN := $(BUILD_DIR)/prove_baby_bear_sha256
EXAMPLE_OBJECT := $(BUILD_DIR)/examples/prove_baby_bear_sha256.o
ZK_EXAMPLE_BIN := $(BUILD_DIR)/prove_poseidon2_baby_bear_keccak_zk
ZK_EXAMPLE_OBJECT := $(BUILD_DIR)/examples/prove_poseidon2_baby_bear_keccak_zk.o
BENCH_BIN := $(BUILD_DIR)/translation_compare
TEST_SOURCES := tests/test_fields.cpp tests/test_extension_golden.cpp tests/test_matrix.cpp tests/test_symmetric.cpp tests/test_util.cpp tests/test_dft.cpp tests/test_air.cpp tests/test_commit.cpp tests/test_sha256.cpp tests/test_keccak.cpp tests/test_keccak_golden.cpp tests/test_poseidon2_air.cpp tests/test_poseidon2_golden.cpp tests/test_serializing_u64.cpp tests/test_challenger.cpp tests/test_merkle_tree.cpp tests/test_hiding_mmcs.cpp tests/test_keccak_air.cpp tests/test_fri.cpp tests/test_hiding_pcs.cpp tests/test_uni_stark.cpp tests/test_zk_uni_stark.cpp third_party/catch2/catch_amalgamated.cpp
TEST_OBJECTS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(TEST_SOURCES))
BENCH_OBJECTS := $(BUILD_DIR)/benchmarks/translation_compare.o
DEPS := $(TEST_OBJECTS:.o=.d) $(EXAMPLE_OBJECT:.o=.d) $(ZK_EXAMPLE_OBJECT:.o=.d) $(BENCH_OBJECTS:.o=.d)

.PHONY: all example poseidon2-zk-example run-example-small run-example-benchmark run-poseidon2-zk-small run-poseidon2-zk-benchmark test bench bench-dft-kitsune example-gpu test-gpu-lde bench-prove-gpu test-sanitize test-cilksan analyze-cilkscale clean
all: $(TEST_BIN)

# Kitsune forall CPU vs CUDA GPU BabyBear DFT (see benchmarks/dft_kitsune).
bench-dft-kitsune:
	bash benchmarks/dft_kitsune/run_bench.sh

# OpenCilk host code and Zera CUDA kernels use the same compiler install.
CUDA_HOME ?= /usr/local/cuda-12.9
CUDAABI_TARGET ?= sm_80
GPU_BUILD_DIR := build/gpu
GPU_EXAMPLE_BIN := $(GPU_BUILD_DIR)/prove_baby_bear_sha256
GPU_LDE_OBJ := $(GPU_BUILD_DIR)/lde_kernels.o
GPU_EXAMPLE_OBJ := $(GPU_BUILD_DIR)/prove_baby_bear_sha256.o
GPU_TEST_BIN := $(GPU_BUILD_DIR)/test_gpu_lde
GPU_TEST_OBJ := $(GPU_BUILD_DIR)/test_gpu_lde.o
GPU_FLAGS := -fzera --cuda-path="$(CUDA_HOME)" --cuabi-arch="$(CUDAABI_TARGET)"
# This workload allocates its device buffers explicitly. Link its host code
# with the standard C++ allocator and load KitRT and CUDA directly.
GPU_RUNTIME_DIR = $(shell $(CXX) -print-resource-dir)/lib
GPU_LINK = "$(GPU_RUNTIME_DIR)/libkitrt.so" \
	-Wl,--push-state,--no-as-needed "$(CUDA_HOME)/lib64/libcudart.so" -Wl,--pop-state \
	-Wl,-rpath,"$(GPU_RUNTIME_DIR)" -Wl,-rpath,"$(CUDA_HOME)/lib64"
GPU_RUN_ENV = LD_LIBRARY_PATH="$(CUDA_HOME)/lib64"
DEPS += $(GPU_LDE_OBJ:.o=.d) $(GPU_EXAMPLE_OBJ:.o=.d) $(GPU_TEST_OBJ:.o=.d)

$(GPU_LDE_OBJ): src/dft_gpu/lde_kernels.cpp
	@mkdir -p $(dir $@)
	$(CXX) -std=c++20 -O3 -DNDEBUG $(GPU_FLAGS) -Isrc/dft_gpu \
		-I"$(CUDA_HOME)/include" -MMD -MP -c $< -o $@

$(GPU_EXAMPLE_OBJ): examples/prove_baby_bear_sha256.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS_COMMON) -O3 -DNDEBUG -march=native -DP3_DFT_GPU -c $< -o $@

$(GPU_TEST_OBJ): tests/test_gpu_lde.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS_COMMON) -O3 -DNDEBUG -march=native -DP3_DFT_GPU -c $< -o $@

$(GPU_EXAMPLE_BIN): $(GPU_EXAMPLE_OBJ)
$(GPU_TEST_BIN): $(GPU_TEST_OBJ)

$(GPU_EXAMPLE_BIN) $(GPU_TEST_BIN): $(GPU_LDE_OBJ) Makefile
	$(CXX) -fopencilk $(LDFLAGS) $(filter %.o,$^) $(GPU_LINK) $(LDLIBS) -o $@

example-gpu: $(GPU_EXAMPLE_BIN)

test-gpu-lde: $(GPU_TEST_BIN)
	$(GPU_RUN_ENV) $(GPU_TEST_BIN)

bench-prove-gpu: example $(GPU_EXAMPLE_BIN)
	@echo "=== CPU OpenCilk DFT (20 workers) ==="
	CILK_NWORKERS=20 /usr/bin/time -f 'wall=%e rss=%MKB' $(EXAMPLE_BIN)
	@echo "=== Zera GPU LDE + OpenCilk rest (20 workers) ==="
	$(GPU_RUN_ENV) CILK_NWORKERS=20 P3_PROFILE=1 \
		/usr/bin/time -f 'wall=%e rss=%MKB' $(GPU_EXAMPLE_BIN)

example: $(EXAMPLE_BIN)

poseidon2-zk-example: $(ZK_EXAMPLE_BIN)

$(EXAMPLE_BIN): $(EXAMPLE_OBJECT)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(ZK_EXAMPLE_BIN): $(ZK_EXAMPLE_OBJECT)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) $(LDLIBS) -o $@

run-example-small: $(EXAMPLE_BIN)
	$(EXAMPLE_BIN) --num-hashes 1 --testing

run-example-benchmark: $(EXAMPLE_BIN)
	$(EXAMPLE_BIN)

run-poseidon2-zk-small: $(ZK_EXAMPLE_BIN)
	$(ZK_EXAMPLE_BIN) --rows 2 --testing --seed 1

run-poseidon2-zk-benchmark:
	$(MAKE) BUILD=release poseidon2-zk-example
	build/release/prove_poseidon2_baby_bear_keccak_zk --rows 65536 --seed 1

$(TEST_BIN): $(TEST_OBJECTS)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BENCH_BIN): $(BENCH_OBJECTS)
	$(CXX) $(CXXFLAGS) $^ $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/%.o: %.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

test: $(TEST_BIN)
	$(TEST_BIN)

bench:
	$(MAKE) BUILD=release CXXFLAGS_release='-O3 -DNDEBUG -march=native' build/release/translation_compare
	build/release/translation_compare

test-sanitize:
	$(MAKE) BUILD=sanitize CXXFLAGS_sanitize="-O1 -g3 -fno-omit-frame-pointer -fsanitize=address,undefined" LDFLAGS="-fsanitize=address,undefined" test

test-cilksan:
	$(MAKE) BUILD=cilksan CXXFLAGS_cilksan="-O1 -g3 -fsanitize=cilk" LDFLAGS="-fsanitize=cilk" example
	CILK_NWORKERS=4 build/cilksan/prove_baby_bear_sha256 --num-hashes 1 --testing

analyze-cilkscale:
	$(MAKE) -B BUILD=cilkscale CXXFLAGS_cilkscale="-O3 -g -DNDEBUG -march=native -fcilktool=cilkscale -DP3_CILKSCALE" LDFLAGS="-fcilktool=cilkscale" example
	CILK_NWORKERS=1 build/cilkscale/prove_baby_bear_sha256 --num-hashes 64 --testing

clean:
	rm -rf build

-include $(DEPS)
