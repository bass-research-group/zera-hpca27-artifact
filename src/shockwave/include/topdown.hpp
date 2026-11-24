#pragma once

#include <cstdint>
#include <memory>

struct TopDownMetrics {
    uint64_t retiring;
    uint64_t bad_spec;
    uint64_t fe_bound;
    uint64_t be_bound;
    uint64_t heavy_ops;
    uint64_t br_mispredict;
    uint64_t fetch_lat;
    uint64_t mem_bound;
};

struct TopDownProfilerImpl;

struct TopDownProfiler {
    static auto is_supported() -> bool;

    TopDownProfiler();
    ~TopDownProfiler();
    // Uncopyable
    TopDownProfiler(const TopDownProfiler &) = delete;
    TopDownProfiler(TopDownProfiler &&) = delete;
    auto operator=(const TopDownProfiler &) -> TopDownProfiler & = delete;
    auto operator=(TopDownProfiler &&) -> TopDownProfiler & = delete;

    auto read_metrics() -> TopDownMetrics;

  private:
    std::unique_ptr<TopDownProfilerImpl> impl;
};
