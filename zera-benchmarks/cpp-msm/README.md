# C++ Skeleton for MSM

## Building

### Minimum compiler versions

The minimum compiler version verified to work with this codebase is:

* GCC 11 (although 12 is recommended)
* Clang 14
* MSVC 19.30 (VS2022)

Earlier versions of these compilers may work, but are not guaranteed to do so.

For future note: The minimum CUDA toolkit version that supports C++ 20 is CUDA 12.

To build with `cmake`, run at the root of the project:

```bash
cmake -B cmake-build-release -DCMAKE_BUILD_TYPE=Release
cmake --build cmake-build-release
```

### Obtaining the test data

Run `git lfs pull` to download the test data. You must have `git-lfs` installed to do this.

## Running

```bash
./cmake-build-release/cpp_msm -d ./inputs/test-data -p 20 # 20 for 2^20 points
```
Optionally, specify an implementation to use:
```bash
./cmake-build-release/cpp_msm -d ./inputs/test-data -p 20 --impl cpu-base
```
Currently available implementations are:
* `cpu-base`: The baseline CPU implementation, not optimized.
* `yrrid`: Yrrid software's implementation.
