cmake_minimum_required(VERSION 3.20)
project(cpp-msm)
include(CheckCXXCompilerFlag)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_C_STANDARD 11)


option(BUILD_WITH_CILK "Build with Cilk" ON)
option(BUILD_WITH_CILKSAN "Build with Cilk sanitizer" OFF)
option(BUILD_WITH_CILKSCALE "Build with Cilk scale" OFF)
option(BUILD_WITH_CUDA "Build with CUDA" OFF)
option(BUILD_WITH_KITSUNE "Build with Kitsune" ON)

include(cmake/CPM.cmake)

CPMAddPackage("gh:fmtlib/fmt#11.0.2")
CPMAddPackage("gh:nlohmann/json@3.11.3")
CPMAddPackage("gh:p-ranav/argparse@3.0")

add_executable(cpp-msm src/main.cpp
        src/impl_cpu_base.cpp
        src/impl_yrrid.cpp
        src/impl_zera.cpp
        src/impl_convert.cpp
        src/impl_common.cpp)
target_include_directories(cpp-msm PRIVATE include)
target_link_libraries(cpp-msm PRIVATE fmt::fmt)
target_link_libraries(cpp-msm PRIVATE nlohmann_json::nlohmann_json)
target_link_libraries(cpp-msm PRIVATE argparse::argparse)
find_package(OpenMP)
if (OpenMP_CXX_FOUND)
    target_link_libraries(cpp-msm PRIVATE OpenMP::OpenMP_CXX)
else ()
    message(WARNING "OpenMP not found")
endif ()

# Yrrid's binary, to be used from the cpp-msm project
add_library(yrrid_msm_lib yrrid/MSM.c)
target_include_directories(yrrid_msm_lib PRIVATE yrrid)
target_compile_definitions(yrrid_msm_lib PRIVATE -DX86)
target_compile_definitions(yrrid_msm_lib PRIVATE -DNO_MAIN)
target_link_libraries(cpp-msm PRIVATE yrrid_msm_lib)

# Yrrid's binary, built standalone
add_executable(yrrid_msm yrrid/MSM.c)
target_include_directories(yrrid_msm PRIVATE yrrid)
target_compile_definitions(yrrid_msm PRIVATE -DX86)
add_dependencies(cpp-msm yrrid_msm)
set(YRRID_COPY_PATH "${CMAKE_CURRENT_SOURCE_DIR}/yrrid")
add_custom_command(TARGET yrrid_msm POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:yrrid_msm> ${YRRID_COPY_PATH})
if (CMAKE_C_COMPILER_ID STREQUAL "GNU" OR CMAKE_C_COMPILER_ID STREQUAL "Clang")
    target_compile_options(yrrid_msm PRIVATE -march=native -mfma)
    target_compile_options(yrrid_msm_lib PRIVATE -march=native -mfma)
endif ()
if (OpenMP_C_FOUND)
    target_link_libraries(yrrid_msm PRIVATE OpenMP::OpenMP_C)
    target_link_libraries(yrrid_msm_lib PRIVATE OpenMP::OpenMP_C)
else ()
    message(WARNING "OpenMP not found. Yrrid MSM may not work properly.")
endif ()

if(BUILD_WITH_KITSUNE)
    if(BUILD_WITH_CUDA)
        message(FATAL_ERROR "Kitsune is not supported with CUDA")
    endif()
    target_compile_options(cpp-msm PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-DKITSUNE_ENABLED>)
endif()

if(BUILD_WITH_CILK)
    message(STATUS "Building with Cilk")
    set(HAS_OPENCILK FALSE)

    if(NOT BUILD_WITH_KITSUNE)
        # When building with Kitsune, the compiler pipeline takes care of
        # everything and this flag only adds trouble.
        check_cxx_compiler_flag("-fopencilk" COMPILER_SUPPORTS_FOPENCILK)
        if(COMPILER_SUPPORTS_FOPENCILK)
            target_compile_options(cpp-msm PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fopencilk>)
            target_link_options(cpp-msm PRIVATE -fopencilk)
            set(HAS_OPENCILK TRUE)
        else()
            message(WARNING "Compiler does not support -fopencilk; building without OpenCilk flags")
        endif()
    else()
        set(HAS_OPENCILK TRUE)
    endif()

    if(HAS_OPENCILK)
        target_compile_options(cpp-msm PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-DCILK_ENABLED>)
        check_cxx_compiler_flag("-Rpass-analysis=loop-spawning-ti" COMPILER_SUPPORTS_RPASS_LOOP_SPAWNING_TI)
        if(COMPILER_SUPPORTS_RPASS_LOOP_SPAWNING_TI)
            target_compile_options(cpp-msm PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Rpass-analysis=loop-spawning-ti -Rpass-analysis=loop-spawning>)
        endif()
    endif()

    if(BUILD_WITH_CILKSAN)
        message(STATUS "Building with Cilk sanitizer")
        target_compile_options(cpp-msm PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fsanitize=cilk>)
        target_link_options(cpp-msm PRIVATE -fsanitize=cilk)
    endif()
    if(BUILD_WITH_CILKSCALE)
        message(STATUS "Building with Cilk scale")
        target_compile_options(cpp-msm PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fcilktool=cilkscale>)
        target_link_options(cpp-msm PRIVATE -fcilktool=cilkscale)
    endif()
endif()