#include "topdown.hpp"

#include <linux/perf_event.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <x86intrin.h>

#include <cstring>
#include <semaphore>
#include <stdexcept>
#include <thread>

#include <spdlog/spdlog.h>

/* Provide own perf_event_open stub because glibc doesn't */
__attribute__((weak)) auto perf_event_open(struct perf_event_attr *attr,
                                           pid_t pid, int cpu, int group_fd,
                                           unsigned long flags) -> int {
    // NOLINTNEXTLINE
    return syscall(__NR_perf_event_open, attr, pid, cpu, group_fd, flags);
}

namespace {
// The code below is largely adapted from
// https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/topdown.txt

static constexpr uint32_t RDPMC_FIXED = (1 << 30);  /* return fixed counters */
static constexpr uint32_t RDPMC_METRIC = (1 << 29); /* return metric counters */

static constexpr uint32_t FIXED_COUNTER_SLOTS = 3;
static constexpr uint32_t METRIC_COUNTER_TOPDOWN_L1_L2 = 0;

static inline auto read_slots() -> uint64_t {
    return _rdpmc(RDPMC_FIXED | FIXED_COUNTER_SLOTS);
}

static inline auto read_metrics() -> uint64_t {
    return _rdpmc(RDPMC_METRIC | METRIC_COUNTER_TOPDOWN_L1_L2);
}

// NOLINTBEGIN(*-magic-numbers)
constexpr auto get_metric(uint64_t m, int i) -> uint64_t {
    return ((m) >> (i * 8)) & 0xff;
}

/* L1 Topdown metric events */
constexpr auto topdown_retiring(uint64_t val) -> float {
    return static_cast<float>(get_metric(val, 0)) / 0xff;
}
constexpr auto topdown_bad_spec(uint64_t val) -> float {
    return static_cast<float>(get_metric(val, 1)) / 0xff;
}
constexpr auto topdown_fe_bound(uint64_t val) -> float {
    return static_cast<float>(get_metric(val, 2)) / 0xff;
}
constexpr auto topdown_be_bound(uint64_t val) -> float {
    return static_cast<float>(get_metric(val, 3)) / 0xff;
}

/*
 * L2 Topdown metric events.
 * Available on Sapphire Rapids and later platforms.
 */
constexpr auto topdown_heavy_ops(uint64_t val) -> float {
    return static_cast<float>(get_metric(val, 4)) / 0xff;
}
constexpr auto topdown_br_mispredict(uint64_t val) -> float {
    return static_cast<float>(get_metric(val, 5)) / 0xff;
}
constexpr auto topdown_fetch_lat(uint64_t val) -> float {
    return static_cast<float>(get_metric(val, 6)) / 0xff;
}
constexpr auto topdown_mem_bound(uint64_t val) -> float {
    return static_cast<float>(get_metric(val, 7)) / 0xff;
}
// NOLINTEND(*-magic-numbers)

static auto get_num_cores() -> int {
    return static_cast<int>(std::thread::hardware_concurrency());
}

static auto pin_to_core(int core_id) -> bool {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(core_id, &cpuset);

    return pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) ==
           0;
}

} // namespace

struct TopDownProfilerThread {
    int core_id = 0;
    std::binary_semaphore sem_act{0};
    std::binary_semaphore sem_done{0};
    uint64_t slots = 0;
    uint64_t metrics = 0;
    bool should_stop = false;
    std::thread thread;
};

struct TopDownProfilerImpl {
    // Can't use a vector because TopDownProfilerThread is non-copyable
    std::unique_ptr<TopDownProfilerThread[]> threads; // NOLINT
    size_t n_threads = 0;
    // Can only read metrics one at a time
    std::mutex mutex;
};

auto TopDownProfiler::is_supported() -> bool {
    // The current topdown profiler is still too janky to be useful.
    // Should use perf stat externally and read the output for now.
    // TODO: Fix this.
    return false;

    // NOLINTBEGIN
    // Check if CPU is Intel
    char vendor[13]{0};
    uint32_t eax, ebx, ecx, edx;

    __asm__ __volatile__("cpuid"
                         : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                         : "0"(0));
    // Get vendor string (ebx,edx,ecx contain vendor ID)
    *reinterpret_cast<uint32_t *>(&vendor[0]) = ebx;
    *reinterpret_cast<uint32_t *>(&vendor[4]) = edx;
    *reinterpret_cast<uint32_t *>(&vendor[8]) = ecx;
    // Check if not Intel
    if (strcmp(vendor, "GenuineIntel") != 0) {
        return false;
    }

    // Get CPU family and model
    __asm__ __volatile__("cpuid"
                         : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                         : "0"(1));
    unsigned int family = ((eax >> 8) & 0xf) + ((eax >> 20) & 0xff);
    unsigned int model = ((eax >> 4) & 0xf) + ((eax >> 12) & 0xf0);
    // Family 6, Model >= 0x7E (Ice Lake and newer)
    return family == 6 && model >= 0x7E;
    // NOLINTEND
}

namespace {
void collector_thread(TopDownProfilerThread *thread);
}

TopDownProfiler::TopDownProfiler()
    : impl{std::make_unique<TopDownProfilerImpl>()} {

    int n_cores = get_num_cores();
    impl->threads =
        std::make_unique<TopDownProfilerThread[]>(n_cores); // NOLINT
    impl->n_threads = n_cores;

    const auto collector_thread_wrapper = [](TopDownProfilerThread *thread) {
        try {
            collector_thread(thread);
        } catch (const std::exception &e) {
            spdlog::error("failed to read metrics: {}", e.what());
        }
    };
    for (int i = 0; i < n_cores; i++) {
        TopDownProfilerThread *thread = &impl->threads[i];
        thread->core_id = i;
        thread->thread =
            std::move(std::thread(collector_thread_wrapper, thread));
    }
    spdlog::info("TopDownProfiler initialized with {} threads", n_cores);
}

TopDownProfiler::~TopDownProfiler() {
    for (int i = 0; i < impl->n_threads; i++) {
        impl->threads[i].should_stop = true;
        impl->threads[i].sem_act.release();
    }
    for (int i = 0; i < impl->n_threads; i++) {
        impl->threads[i].thread.join();
    }
}

auto TopDownProfiler::read_metrics() -> TopDownMetrics {
    TopDownMetrics ret{};
    std::lock_guard<std::mutex> lock(impl->mutex);
    for (int i = 0; i < impl->n_threads; i++) {
        impl->threads[i].sem_act.release();
    }
    for (int i = 0; i < impl->n_threads; i++) {
        impl->threads[i].sem_done.acquire();
        const auto slots = static_cast<float>(impl->threads[i].slots);
        const auto m = impl->threads[i].metrics;
        ret.retiring += static_cast<uint64_t>(slots * topdown_retiring(m));
        ret.bad_spec += static_cast<uint64_t>(slots * topdown_bad_spec(m));
        ret.fe_bound += static_cast<uint64_t>(slots * topdown_fe_bound(m));
        ret.be_bound += static_cast<uint64_t>(slots * topdown_be_bound(m));
        ret.heavy_ops += static_cast<uint64_t>(slots * topdown_heavy_ops(m));
        ret.br_mispredict +=
            static_cast<uint64_t>(slots * topdown_br_mispredict(m));
        ret.fetch_lat += static_cast<uint64_t>(slots * topdown_fetch_lat(m));
        ret.mem_bound += static_cast<uint64_t>(slots * topdown_mem_bound(m));
    }
    return ret;
}

namespace {
void collector_thread(TopDownProfilerThread *thread) {
    if (!pin_to_core(thread->core_id)) {
        throw std::runtime_error{"failed to pin thread to core " +
                                 std::to_string(thread->core_id)};
    }

    /* Open slots counter file descriptor for current task. */
    struct perf_event_attr slots = {
        .type = PERF_TYPE_RAW,
        .size = sizeof(struct perf_event_attr),
        .config = 0x0400, // NOLINT
        .exclude_kernel = 1,
    };

    const int pid = getpid();

    const int slots_fd = perf_event_open(&slots, pid, 0, -1, 0);
    if (slots_fd < 0) {
        throw std::runtime_error{
            "failed to open slots counter file descriptor"};
    }

    /* Memory mapping the fd permits _rdpmc calls from userspace */
    void *slots_p = mmap(0, getpagesize(), PROT_READ, MAP_SHARED, slots_fd, 0);
    if (!slots_p) {
        close(slots_fd);
        throw std::runtime_error{
            "failed to memory map slots counter file descriptor"};
    }

    /*
     * Open metrics event file descriptor for current task.
     * Set slots event as the leader of the group.
     */
    struct perf_event_attr metrics = {
        .type = PERF_TYPE_RAW,
        .size = sizeof(struct perf_event_attr),
        .config = 0x8000, // NOLINT
        .exclude_kernel = 1,
    };

    const int metrics_fd = perf_event_open(&metrics, pid, 0, slots_fd, 0);
    if (metrics_fd < 0) {
        close(slots_fd);
        munmap(slots_p, getpagesize());
        throw std::runtime_error{
            "failed to open metrics event file descriptor"};
    }

    /* Memory mapping the fd permits _rdpmc calls from userspace */
    void *metrics_p =
        mmap(0, getpagesize(), PROT_READ, MAP_SHARED, metrics_fd, 0);
    if (!metrics_p) {
        close(metrics_fd);
        close(slots_fd);
        munmap(slots_p, getpagesize());
        throw std::runtime_error{
            "failed to memory map metrics event file descriptor"};
    }

    while (true) {
        thread->sem_act.acquire();
        if (thread->should_stop) {
            break;
        }
        thread->slots = read_slots();
        thread->metrics = read_metrics();
        thread->sem_done.release();
    }

    close(slots_fd);
    munmap(slots_p, getpagesize());
    close(metrics_fd);
    munmap(metrics_p, getpagesize());
}
} // namespace