# Guidelines for using OpenCilk

This document provides guidelines for using OpenCilk to write, test, and analyze task-parallel code.

You can find a build of OpenCilk on this system at `$HOME/opencilk/build`.

## Building Cilk code

The OpenCilk compiler and toolchain are based on Clang and LLVM.

- You must compile and link the program with OpenCilk's `clang` or `clang++` binary.
- You must pass the `-fopencilk` flag to `clang` or `clang++` at compile and link time to enable Cilk.


## Running a Cilk program

- After building a Cilk program, running that Cilk program is done the same way as running an ordinary C/C++ program.
- By default, a Cilk program will detect the number of available CPU hardware threads on the system and run with that number of Cilk workers.
- To manually set the number of Cilk workers to use, set the `CILK_NWORKERS` to that number.


## Programming with Cilk

OpenCilk provides the Cilk language extension to C and C++.  Cilk adds a few keywords to C and C++ to expose logical parallelism.  These keywords create parallel subcomputations, or ***tasks***, that are allowed to run simultaneously, though they are not required to do so.  OpenCilk's runtime system automatically schedules and load-balances parallel tasks onto parallel CPU processor cores in a shared-memory multicore mahcine using randomized work stealing.


### Cilk keywords

Cilk provides the following three keywords to spawn and synchronize tasks.

`cilk_spawn`
- Use this keyword to ***spawn*** a function call, which allows that call to execute in parallel with its continuation.
- Can immediately precede a function call.
- Can also appear before a function call on the right-hand side of an assignment.

`cilk_scope`
- Use this keyword to ***synchronize*** spawned tasks.
- Defines a lexical scope in which all spawned tasks must complete before control exits the lexical scope.

`cilk_for`
- Use in place of the C/C++ `for` keyword to allow all iterations of the loop to execute in parallel with each other.
- Once the `cilk_for` loop completes, all its iterations are guaranteed to be synchronized.
- Supports the syntax of ordinary C/C++ `for` loops.
- Supports the syntax of C++ range-based `for` loops where the range expression supports random access.
- Compile the Cilk program with optimization level `-O1` or higher to enable efficient execution of `cilk_for` loops.


### Parallel reductions with Cilk reducers

Cilk ***reducers*** provide a flexible and efficient parallel reduction mechanism.  OpenCilk provides the `cilk_reducer` keyword for defining a reducer type.
- Define a new reducer type by appending `cilk_reducer(I,R)` after the type, where `I` specifies a function of type `void (void*)` to set the identity value, and `R` specifies a function of type `void (void *, void *)` to perform a binary reduction.
- Variables with reducer type need to be initialized the same way as their serial equivalent, i.e., how the variable without `cilk_reducer(I,R)` in its type would be initialized.
- Here is a simple example showing how to define a plus-0 reducer:
    ```cpp
    template <typename T> static void zero(void *v) {
        *static_cast<T *>(v) = static_cast<T>(0);
    }

    template <typename T> static void plus(void *l, void *r) {
        *static_cast<T *>(l) += *static_cast<T *>(r);
    }

    int sum_array(int *array, size_t n) {
        int cilk_reducer(zero<int>, plus<int>) sum = 0;
        cilk_for (size_t i = 0; i < n; ++i)
            sum += array[i];
        return sum;
    }
    ```

### Best practices
- Use Cilk keywords to expose as much parallelism in the program as possible.
- All Cilk keywords are safe and efficient to use in a nested fashion.
- It is more efficient to use Cilk keywords at higher levels of the call stack than at lower levels.  For example, it is more efficient to parallelize outer loops than inner loops.


## OpenCilk tools

OpenCilk integrates standard tools packaged with LLVM for analyzing C/C++ programs, including Google's Sanitizers.  For example, you can check your Cilk program for memory errors using AddressSanitizer by compiling and linking the Cilk program with the additional flag `-fsantize=address`.

OpenCilk provides two Cilk-specific tools to check and analyze Cilk programs.
- The ***Cilksan*** race detector checks Cilk programs dynamically for determinacy races.
- The ***Cilkscale*** scalability analyzer measures a Cilk program's parallel scalability.

### Cilksan

Cilksan is guaranteed to either detect a determinacy race, if one exists, or certify that the program is determinacy-race free.  Use Cilksan to debug and regression-test Cilk programs for race bugs.

- To use Cilksan, compile and link the Cilk program with the additional flag `-fsanitize=cilk`.
- Compile the cilk program with debug symbols to improve the readability of race reports.


### Cilkscale

Cilkscale measures the parallel scalability of a Cilk program.  Cilkscale measures parallel performance in terms of ***work*** --- total computation --- and ***span*** --- length of a longest path of dependencies.  Cilkscale uses these measures to evaluate ***parallelism***, which bounds the maximum possible parallel speedup the program can achieve on any number of parallel processors.  Cilkscale also measures burdened span and burdened parallelism, which estimate the performance impact of scheduling overhead.

- To use Cilkscale, compile and link the Cilk program with the additional flag `-fcilktool=cilkscale`.
- Cilkscale reports its measurements in CSV format.  For example:
    ```
    tag,work (seconds),span (seconds),parallelism,burdened_span (seconds),burdened_parallelism
    ,2.07768,0.195024,10.6535,0.195386,10.6337
    ```
- Cilkscale defaults to reporting its measurements to the terminal.  You can redirect Cilkscale's output to a file by setting the `CILKSCALE_OUT` environment variable to that filename.


#### Cilkscale's library API

Cilkscale measures the whole program execution.  Cilkscale also provides a library API, similar to `clock_gettime()`, to measure specific regions of the program.  To measure a particular region in a Cilk program:
1. Include Cilkscale's header file, `cilk/cilkscale.h`, in the program's source.
2. Insert calls to the `wsp_getworkspan()` probe function around the region of interest.  For example:
   ```cpp
   wsp_t start = wsp_getworkspan();
   // Region to measure
   wsp_t end = wsp_getworkspan();
   ```
3. Compute the difference between these probes and output the result, using the `wsp_sub()` method (or using the `-` operator on the `wsp_t` type in C++) and the `wsp_dump()` method.  For example:
   ```cpp
   wsp_t elapsed = end - start;
   wsp_dump(elapsed, "my region tag");
   ```

The `wsp_dump()` function will add a line to the CSV output for the measured region, tagged with the tag string passed to `wsp_dump()`.  For example:
```
tag,work (seconds),span (seconds),parallelism,burdened_span (seconds),burdened_parallelism
my region tag,1.94387,0.0868964,22.37,0.0871339,22.309
,2.05014,0.19316,10.6137,0.193398,10.6006
```


## Agent instructions

To parallelize a C/C++ program using OpenCilk:
- Add Cilk keywords to C/C++ code.
- Pass the additional `-fopencilk` flag to compile and link the program using OpenCilk's `clang` or `clang++` binary.
- **Required:** Use AddressSanitizer to check the program for memory errors.
- **Required:** Use Cilksan to check the the program for race bugs.
- If possible, resolve races using reducers.
- Use Cilkscale to analyze the parallel scalability of the program.
- Use Cilkscale's library API to analyze the parallel scalability of regions of interest in the program.
