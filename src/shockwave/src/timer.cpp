#include "timer.hpp"

#include "topdown.hpp"

std::vector<double> NamedRegionTimer::times_accounted_for;
std::mutex NamedRegionTimer::mutex;

std::unique_ptr<TopDownProfiler> NamedRegionTimer::topdown_profiler;
bool NamedRegionTimer::topdown_profiler_initialized = false;
std::mutex NamedRegionTimer::topdown_profiler_mutex;

void NamedRegionTimer::initialize_topdown_profiler() {
    if (topdown_profiler_initialized) {
        return;
    }
    std::lock_guard lock{topdown_profiler_mutex};
    if (topdown_profiler_initialized) {
        return;
    }
    if (TopDownProfiler::is_supported()) {
        topdown_profiler = std::make_unique<TopDownProfiler>();
    }
    topdown_profiler_initialized = true;
}

NamedRegionTimer::NamedRegionTimer(const char *name)
    : name{name}, start{std::chrono::high_resolution_clock::now()}, start_wsp{},
      start_metrics{}, range{nvtxRangeStartA(name)} {
    {
        std::lock_guard lock{mutex};
        times_accounted_for.push_back(0);
    }
    start_wsp = wsp_getworkspan(); // NOLINT
    initialize_topdown_profiler();
    if (topdown_profiler) {
        start_metrics = topdown_profiler->read_metrics(); // NOLINT
    }
}

NamedRegionTimer::~NamedRegionTimer() {
    std::optional<TopDownMetrics> end_metrics;
    {
        std::lock_guard lock{topdown_profiler_mutex};
        if (topdown_profiler) {
            end_metrics = topdown_profiler->read_metrics(); // NOLINT
        }
    }
    nvtxRangeEnd(range);
    const wsp_t end_wsp = wsp_getworkspan();        // NOLINT
    const wsp_t diff = wsp_sub(end_wsp, start_wsp); // NOLINT
    const double parallelism =
        static_cast<double>(diff.work) / static_cast<double>(diff.span);

    const auto elapsed = this->elapsed().count();
    std::lock_guard lock{mutex};
    const auto times_accounted_for_within = times_accounted_for.back();
    times_accounted_for.pop_back();
    const auto indent = times_accounted_for.size();
    std::string indent_str = "\033[31m";
    for (size_t i = 0; i < indent; ++i) {
        const bool first_in_this_level = times_accounted_for[i] == 0;
        indent_str += first_in_this_level ? (i + 1 < indent ? "  " : "┌─")
                                          : (i + 1 < indent ? "│ " : "├─");
    }

    if (start_metrics && end_metrics) {
        const auto checked_diff = [](uint64_t a, uint64_t b) -> uint64_t {
            return a >= b ? a - b : 1;
        };
        const uint64_t diff_retiring =
            checked_diff(end_metrics->retiring, start_metrics->retiring);
        const uint64_t diff_bad_spec =
            checked_diff(end_metrics->bad_spec, start_metrics->bad_spec);
        const uint64_t diff_fe_bound =
            checked_diff(end_metrics->fe_bound, start_metrics->fe_bound);
        const uint64_t diff_be_bound =
            checked_diff(end_metrics->be_bound, start_metrics->be_bound);
        const uint64_t diff_heavy_ops =
            checked_diff(end_metrics->heavy_ops, start_metrics->heavy_ops);
        const uint64_t diff_br_mispredict = checked_diff(
            end_metrics->br_mispredict, start_metrics->br_mispredict);
        const uint64_t diff_fetch_lat =
            checked_diff(end_metrics->fetch_lat, start_metrics->fetch_lat);
        const uint64_t diff_mem_bound =
            checked_diff(end_metrics->mem_bound, start_metrics->mem_bound);
        const uint64_t sum =
            diff_retiring + diff_bad_spec + diff_fe_bound + diff_be_bound;
        const double pct_retiring =
            static_cast<double>(diff_retiring) / static_cast<double>(sum) * 100;
        const double pct_bad_spec =
            static_cast<double>(diff_bad_spec) / static_cast<double>(sum) * 100;
        const double pct_fe_bound =
            static_cast<double>(diff_fe_bound) / static_cast<double>(sum) * 100;
        const double pct_be_bound =
            static_cast<double>(diff_be_bound) / static_cast<double>(sum) * 100;
        const double pct_heavy_ops = static_cast<double>(diff_heavy_ops) /
                                     static_cast<double>(sum) * 100;
        const double pct_br_mispred = static_cast<double>(diff_br_mispredict) /
                                      static_cast<double>(sum) * 100;
        const double pct_fetch_lat = static_cast<double>(diff_fetch_lat) /
                                     static_cast<double>(sum) * 100;
        const double pct_mem_bound = static_cast<double>(diff_mem_bound) /
                                     static_cast<double>(sum) * 100;
        const auto s_retiring =
            fmt::format("{: >4.1f}%RT={: >4.1f}%H+{: >4.1f}%L", pct_retiring,
                        pct_heavy_ops, pct_retiring - pct_heavy_ops);
        const auto s_mispred =
            fmt::format("{: >4.1f}%BS={: >4.1f}%B+{: >4.1f}%M", pct_bad_spec,
                        pct_br_mispred, pct_bad_spec - pct_br_mispred);
        const auto s_fe_bound =
            fmt::format("{: >4.1f}%FE={: >4.1f}%L+{: >4.1f}%B", pct_fe_bound,
                        pct_fetch_lat, pct_fe_bound - pct_fetch_lat);
        const auto s_be_bound =
            fmt::format("{: >4.1f}%BE={: >4.1f}%M+{: >4.1f}%C", pct_be_bound,
                        pct_mem_bound, pct_be_bound - pct_mem_bound);
        indent_str = fmt::format("[\033[33m{}│{}│{}│{}\033[0m] {}", s_retiring,
                                 s_mispred, s_fe_bound, s_be_bound, indent_str);
    }

    if (times_accounted_for.size()) {
        times_accounted_for.back() += elapsed;
    }
    std::string extra_info = "";
    if (times_accounted_for_within > 0) {
        extra_info =
            fmt::format(", {:.6f}({:.2f}%) unaccounted for",
                        elapsed - times_accounted_for_within,
                        (elapsed - times_accounted_for_within) / elapsed * 100);
    }
    if (!std::isnan(parallelism)) {
        extra_info += fmt::format(", {:.2f}x", parallelism);
    }
    spdlog::info("{}{} ({:.6f}s{})\033[0m", indent_str, name, elapsed,
                 extra_info);
}