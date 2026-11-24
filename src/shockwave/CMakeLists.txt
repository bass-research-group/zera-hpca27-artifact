cmake_minimum_required(VERSION 3.20.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_C_STANDARD 11)

option(BUILD_WITH_CILK "Build with Cilk" ON)
option(BUILD_WITH_CILKSAN "Build with Cilk sanitizer" OFF)
option(BUILD_WITH_CILKSCALE "Build with Cilk scale" OFF)
option(BUILD_WITH_CUDA "Build with CUDA" ON)
option(BUILD_WITH_KITSUNE "Build with Kitsune" OFF)
option(BUILD_WITH_BACKTRACE "Build with backtrace" ON)
option(BUILD_WITH_DEFERRED_SYNC "Build with deferred sync" ON)
option(BUILD_WITH_FUSED_REDUCERS "Build with fused reducers" ON)
# Deferred sync for NTT slow things down, so we only use it for testing.
option(BUILD_WITH_NTT_DEFERRED_SYNC "Build with NTT deferred sync" OFF)

if(BUILD_WITH_CUDA)
    project(cu-zksnark LANGUAGES CXX CUDA C)
else()
    project(cu-zksnark LANGUAGES CXX C)
endif()
include(cmake/CPM.cmake)
include(FetchContent)

CPMAddPackage("gh:fmtlib/fmt#11.0.2")
# CPMAddPackage("gh:gabime/spdlog@1.15.0")
CPMAddPackage("gh:catchorg/Catch2@3.7.1")
CPMAddPackage("gh:nlohmann/json@3.11.3")
CPMAddPackage("gh:Taywee/args#6.4.6")
if(BUILD_WITH_KITSUNE)
    set(SPDLOG_EXCEPTION_OPTIONS "SPDLOG_NO_EXCEPTIONS ON")
else()
    set(SPDLOG_EXCEPTION_OPTIONS "")
endif()
CPMAddPackage(NAME spdlog
    GITHUB_REPOSITORY gabime/spdlog
    VERSION 1.15.0
    OPTIONS "SPDLOG_FMT_EXTERNAL ON" ${SPDLOG_EXCEPTION_OPTIONS})
CPMAddPackage(NAME xxHash
    GITHUB_REPOSITORY Cyan4973/xxHash
    VERSION 0.8.3
    SOURCE_SUBDIR cmake_unofficial)
CPMAddPackage(NAME BLAKE3
    GITHUB_REPOSITORY BLAKE3-team/BLAKE3
    GIT_TAG 1.5.5
    SOURCE_SUBDIR c)
if(BUILD_WITH_BACKTRACE)
    find_package(Backtrace REQUIRED)
    set(BOOST_STACKTRACE_USE_BACKTRACE ON)
else()
    set(BOOST_STACKTRACE_USE_BACKTRACE OFF)
endif()
CPMAddPackage(
    NAME Boost
    VERSION 1.87.0 # Versions less than 1.85.0 may need patches for installation targets.
    URL https://github.com/boostorg/boost/releases/download/boost-1.87.0/boost-1.87.0-cmake.tar.xz
    URL_HASH SHA256=7da75f171837577a52bbf217e17f8ea576c7c246e4594d617bfde7fafd408be5
    OPTIONS "BOOST_ENABLE_CMAKE ON" "BOOST_SKIP_INSTALL_RULES ON" # Set `OFF` for installation
            "BUILD_SHARED_LIBS OFF" "BOOST_INCLUDE_LIBRARIES stacktrace" # Note the escapes!
            "BOOST_STACKTRACE_ENABLE_BACKTRACE ${BOOST_STACKTRACE_USE_BACKTRACE}"
            "BOOST_STACKTRACE_ENABLE_FROM_EXCEPTION ${BOOST_STACKTRACE_USE_BACKTRACE}")
if(BUILD_WITH_CUDA)
    CPMAddPackage(
        NAME CCCL
        GITHUB_REPOSITORY NVIDIA/cccl
        VERSION 2.7.0
    )
endif()
# if(BUILD_WITH_KITSUNE)
    CPMAddPackage(
        NAME NVTX
        GITHUB_REPOSITORY NVIDIA/NVTX
        GIT_TAG v3.1.1-c-cpp
        GIT_SHALLOW TRUE)
# endif()

add_executable(cu-zksnark 
    src/main.cpp 
    src/r1cs.cpp 
    src/field.cpp
    src/poly.cpp
    src/transcript.cpp
    src/spark.cpp
    src/fixed_vec.cpp
    src/ntt.cpp
    src/ligero.cpp
    src/topdown.cpp
    src/timer.cpp
    src/spartan.cpp
    src/compression.cpp
    libmerlin/merlin.c)

if(BUILD_WITH_CUDA)
    set_property(TARGET cu-zksnark PROPERTY CUDA_STANDARD 20)
    target_sources(cu-zksnark PRIVATE
        src/cuda/field_cuda.cu
        src/cuda/spark_cuda.cu
        src/cuda/ligero_cuda.cu
        src/cuda/blake3_cuda.cu
        src/cuda/r1cs_cuda.cu
        src/cuda/spartan_cuda.cu
        src/cuda/poly_cuda.cu)

    target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-DCUDA_ENABLED>)
    target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-DCUDA_ENABLED>)
    target_include_directories(cu-zksnark PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()

if(BUILD_WITH_KITSUNE)
    if(BUILD_WITH_CUDA)
        message(FATAL_ERROR "Kitsune is not supported with CUDA")
    endif()
    if(BUILD_WITH_DEFERRED_SYNC)
        target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-DDEFERRED_SYNC_ENABLED>)
    endif()
    if(BUILD_WITH_NTT_DEFERRED_SYNC)
        target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-DNTT_DEFERRED_SYNC_ENABLED>)
    endif()
    if(NOT BUILD_WITH_FUSED_REDUCERS)
        target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CXX>:--cuabi-dont-fuse-reducers>)
    endif()
    target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-DKITSUNE_ENABLED>)
endif()

target_link_libraries(cu-zksnark nvtx3-cpp)
target_include_directories(cu-zksnark PUBLIC include)
target_include_directories(cu-zksnark PRIVATE libmerlin)

target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
if(CMAKE_VERSION VERSION_LESS 3.25.2)
    # See https://stackoverflow.com/questions/75010206/cuda-12-c20-support-with-cmake-not-working
    target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-std=c++20>)
endif()
target_compile_definitions(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CXX>:BOOST_STACKTRACE_USE_BACKTRACE>)

# Install zlib-ng --- unfortunately its CMakeLists.txt was badly written so it
# can only be imported via ExternalProject (instead of CPMAddPackage)
include(ExternalProject)
include(GNUInstallDirs)

ExternalProject_Add(zlib-ng-external
    GIT_REPOSITORY https://github.com/zlib-ng/zlib-ng.git
    GIT_TAG 2.2.4
    CMAKE_ARGS
        -DZLIB_ENABLE_TESTS=OFF
        -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    BUILD_BYPRODUCTS
        <INSTALL_DIR>/${CMAKE_INSTALL_LIBDIR}/${CMAKE_STATIC_LIBRARY_PREFIX}z-ng${CMAKE_STATIC_LIBRARY_SUFFIX}
)

ExternalProject_Get_Property(zlib-ng-external INSTALL_DIR)
set(ZLIB_NG_INCLUDE_DIR "${INSTALL_DIR}/${CMAKE_INSTALL_INCLUDEDIR}")
set(ZLIB_NG_LIBRARY_DIR "${INSTALL_DIR}/${CMAKE_INSTALL_LIBDIR}")

# Create an imported target for zlib-ng
add_library(zlib-ng::zlib STATIC IMPORTED)
file(MAKE_DIRECTORY ${ZLIB_NG_INCLUDE_DIR})
set_target_properties(zlib-ng::zlib PROPERTIES
    IMPORTED_LOCATION "${ZLIB_NG_LIBRARY_DIR}/${CMAKE_STATIC_LIBRARY_PREFIX}z-ng${CMAKE_STATIC_LIBRARY_SUFFIX}"
    INTERFACE_INCLUDE_DIRECTORIES "${ZLIB_NG_INCLUDE_DIR}"
)
add_dependencies(zlib-ng::zlib zlib-ng-external)
add_dependencies(cu-zksnark zlib-ng-external)

target_link_libraries(cu-zksnark
    fmt::fmt 
    spdlog::spdlog 
    Catch2::Catch2 
    nlohmann_json::nlohmann_json 
    args 
    xxHash::xxhash 
    BLAKE3::blake3
    zlib-ng::zlib)

if(BUILD_WITH_BACKTRACE)
    target_link_libraries(cu-zksnark Backtrace::Backtrace Boost::stacktrace_backtrace Boost::stacktrace_from_exception)
else()
    target_link_libraries(cu-zksnark Boost::stacktrace)
endif()

if(BUILD_WITH_CUDA)
    target_link_libraries(cu-zksnark CCCL::CUB)
    # Add --expt-relaxed-constexp
    target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-expt-relaxed-constexpr>)
endif()

if(BUILD_WITH_CILK)
    message(STATUS "Building with Cilk")

    if(BUILD_WITH_CUDA)
        # Not really sure that this will work. Probably won't pass cudafe++
        # properly.
        # target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopencilk -DCILK_ENABLED>)
    endif()

    if(NOT BUILD_WITH_KITSUNE)
        # When building with Kitsune, the compiler pipeline takes care of
        # everything and this flag only adds trouble.
        target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fopencilk>)
        target_link_options(cu-zksnark PRIVATE -fopencilk)
    endif()

    target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-DCILK_ENABLED -Rpass-analysis=loop-spawning-ti -Rpass-analysis=loop-spawning>)

    if(BUILD_WITH_CILKSAN)
        message(STATUS "Building with Cilk sanitizer")
        target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=cilk>)
        target_link_options(cu-zksnark PRIVATE -fsanitize=cilk)
    endif()
    if(BUILD_WITH_CILKSCALE)
        message(STATUS "Building with Cilk scale")
        target_compile_options(cu-zksnark PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fcilktool=cilkscale>)
        target_link_options(cu-zksnark PRIVATE -fcilktool=cilkscale)
    endif()
endif()
