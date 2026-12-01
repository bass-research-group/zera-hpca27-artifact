# Chengyuan's MEng project

For the HPCA artifact, use the pinned native Zera compiler and the repository-level experiment scripts. They build this prover and collect the verified proof timings for Table XI. [Artifact instructions](../../REPRODUCE-ALL.md#native-compiler-and-shockwave-table-xi)

## Building

### Compiler compatibility

A recent compiler that supports C++20 is required.
*GCC 13 and Clang 18 works. Other compilers have not been tested yet. 

* **Building with CUDA:** CUDA 12+ is required (to support C++20 in CUDA code).
* **Building with OpenCilk:** Please build the OpenCilk compiler from latest source following the [official instructions](https://www.opencilk.org/doc/users-guide/build-opencilk-from-source/):

    ```bash
    # Suppose you start at /home/chengyuan/Projects
    mkdir opencilk && cd opencilk
    git clone https://github.com/OpenCilk/infrastructure
    git clone https://github.com/OpenCilk/opencilk-project
    git clone https://github.com/OpenCilk/cheetah opencilk-project/cheetah
    git clone https://github.com/OpenCilk/productivity-tools opencilk-project/cilktools
    infrastructure/tools/build $(pwd)/opencilk-project $(pwd)/build
    # The built compiler will be at /home/chengyuan/Projects/opencilk/build/bin/clang++
    ```
* **Building with OpenCilk + Kitsune:** TODO

### Dependencies

A reasonably modern version if CMake is required. Other than that, the CMake build script downloads dependencies by itself and no other dependency is needed. An optional dependency is libbacktrace which enables the program to print more readable backtrace when it crashes. But libbacktrace is not always available (e.g., on some clusters), in which case you should set `BUILD_WITH_BACKTRACE` option to `OFF`.

### Build flags

The following self-explanatory build flags are defined:
```cmake
option(BUILD_WITH_CILK "Build with Cilk" ON)
option(BUILD_WITH_CILKSAN "Build with Cilk sanitizer" OFF)
option(BUILD_WITH_CILKSCALE "Build with Cilk scale" OFF)
option(BUILD_WITH_CUDA "Build with CUDA" ON)
option(BUILD_WITH_BACKTRACE "Build with backtrace" ON)
```

### Build presets

We recommend managing machine-specific config with [CMake User Presets](https://cmake.org/cmake/help/latest/manual/cmake-presets.7.html). Start by creating `CMakeUserPresets.json` at the root directory. For example, below are two CMake presets.
* The one I use on my laptop:
    ```json
    {
      "version": 2,
      "configurePresets": [
        {
          "name": "user-release",
          "inherits": "release",
          "hidden": false,
          "cacheVariables": {
            "CMAKE_CXX_COMPILER": "/home/chengyuan/Projects/opencilk/build/bin/clang++",
            "CMAKE_CUDA_HOST_COMPILER": "/usr/bin/g++-13"
          }
        },
        {
          "name": "user-nocilk",
          "inherits": "release",
          "hidden": false,
          "binaryDir": "${sourceDir}/build_nocilk",
          "cacheVariables": {
            "BUILD_WITH_CILK": "OFF",
            "CMAKE_CXX_COMPILER": "/home/chengyuan/Projects/opencilk/build/bin/clang++",
            "CMAKE_CUDA_HOST_COMPILER": "/usr/bin/g++-13"
          }
        },
        {
          "name": "user-cilkscale",
          "inherits": "cilkscale",
          "hidden": false,
          "cacheVariables": {
            "CMAKE_CXX_COMPILER": "/home/chengyuan/Projects/opencilk/build/bin/clang++",
            "CMAKE_CUDA_HOST_COMPILER": "/usr/bin/g++-13"
          }
        }
      ]
    }
    ```
* The one I use on Stampede
    ```json
    {
      "version": 2,
      "configurePresets": [
        {
          "name": "user-release",
          "inherits": "release",
          "cacheVariables": {
	    "BUILD_WITH_CUDA": "OFF",
	    "BUILD_WITH_BACKTRACE": "OFF",
            "CMAKE_CXX_COMPILER": "/home1/10274/cma4/.local/opencilk/bin/clang++"
          }
        },
        {
          "name": "user-cilkscale",
          "inherits": "cilkscale",
          "cacheVariables": {
	    "BUILD_WITH_CUDA": "OFF",
	    "BUILD_WITH_BACKTRACE": "OFF",
            "CMAKE_CXX_COMPILER": "/home1/10274/cma4/.local/opencilk/bin/clang++"
          }
        }
      ]
    }
    ```
Then, to build, run at the root directory:
```bash
cmake --preset user-release
cmake --build build
# Or, for cilksan/cilkscale
cmake --preset user-cilkscale
cmake --preset build_cilkscale
```

## Benchmarking

The main testing command so far has been
```bash
SNARK_K=23 build/cu-zksnark test "Spartan proof"
# Or if you have built with CUDA and are on a CUDA machine
SNARK_K=23 build/cu-zksnark test --cuda "Spartan proof"
```
which implements Section 7 of the [Spartan paper](https://eprint.iacr.org/2019/550.pdf), the SPARK proof protocol, which is the most important and core algorithm they proposed. 

The `SNARK_K` environment variable sets the size of the R1CS sparse polynomial to be run on. `SPARK_K=20` (default) specifies a $2^{20}\times 2^{21}$ sparse matrix polynomial. `SPARK_K=23` specifies a $2^{23}\times 2^{24}$ sparse matrix polynomial. Values of 20 is the maximum used by the Rust baseline; 23 to 24 is suitable for scalability testing.

If running Stampede, you are advised to do the testing on a Sapphire Rapids node. You can grab 120 minutes of interactive use on one such node by typing
```
idev -m 120 -p spr
```
from the login node.
