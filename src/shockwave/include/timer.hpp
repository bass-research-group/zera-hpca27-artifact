#pragma once

#include <chrono>
#include <mutex>
#include <optional>
#include <string>

#include <fmt/format.h>
#include <nvtx3/nvtx3.hpp>
#include <spdlog/spdlog.h>

#include "cilk.hpp"
#include "topdown.hpp"

struct NamedRegionTimer {
    std::string name;
    std::chrono::high_resolution_clock::time_point start;
    std::optional<TopDownMetrics> start_metrics;
    wsp_t start_wsp;
    nvtxRangeId_t range;

    NamedRegionTimer(const char *name);
    NamedRegionTimer(const NamedRegionTimer &) = delete;
    NamedRegionTimer(NamedRegionTimer &&) = delete;
    auto operator=(const NamedRegionTimer &) -> NamedRegionTimer & = delete;
    auto operator=(NamedRegionTimer &&) -> NamedRegionTimer & = delete;
    ~NamedRegionTimer();

    auto elapsed() -> std::chrono::duration<double> {
        return std::chrono::high_resolution_clock::now() - start;
    }

  private:
    static std::vector<double> times_accounted_for;
    static std::mutex mutex;

    static std::unique_ptr<TopDownProfiler> topdown_profiler;
    static bool topdown_profiler_initialized;
    static std::mutex topdown_profiler_mutex;

    static void initialize_topdown_profiler();
};