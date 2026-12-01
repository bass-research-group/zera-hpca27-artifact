#pragma once

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/resource.h>
#include <nvtx3/nvToolsExt.h>

// Opt-in host instrumentation. No synchronization or GPU behavior is changed.
inline bool proof_profile_enabled() noexcept {
    static const bool enabled = [] {
        const char *value = std::getenv("SHOCKWAVE_PROFILE");
        return value && value[0] == '1';
    }();
    return enabled;
}

class ProofProfileRegion {
    nvtxRangeId_t range_{};
    bool enabled_ = proof_profile_enabled();
  public:
    explicit ProofProfileRegion(const char *name) noexcept {
        if (enabled_) range_ = nvtxRangeStartA(name);
    }
    ~ProofProfileRegion() { if (enabled_) nvtxRangeEnd(range_); }
    ProofProfileRegion(const ProofProfileRegion &) = delete;
    ProofProfileRegion &operator=(const ProofProfileRegion &) = delete;
};

// Flat phases partition the proof wall time. CPU time is process-wide summed
// user/system time, which can overlap GPU execution and exceed wall time.
class ProofProfile {
    using Clock = std::chrono::steady_clock;
    struct Phase { const char *name; double seconds; };
    bool enabled_ = proof_profile_enabled();
    nvtxRangeId_t proof_range_{}, phase_range_{};
    Clock::time_point start_{}, phase_start_{};
    const char *phase_name_ = nullptr;
    std::array<Phase, 32> phases_{};
    size_t count_ = 0;
    rusage usage_{};
    static double seconds(timeval value) noexcept {
        return value.tv_sec + value.tv_usec * 1e-6;
    }
    void finish_phase(Clock::time_point now) noexcept {
        if (!phase_name_) return;
        nvtxRangeEnd(phase_range_);
        if (count_ < phases_.size())
            phases_[count_++] = {phase_name_, std::chrono::duration<double>(now - phase_start_).count()};
    }
  public:
    ProofProfile() noexcept {
        if (!enabled_) return;
        proof_range_ = nvtxRangeStartA("profile:proof");
        getrusage(RUSAGE_SELF, &usage_);
        start_ = Clock::now();
    }
    void phase(const char *name) noexcept {
        if (!enabled_) return;
        auto now = Clock::now();
        finish_phase(now);
        phase_name_ = name;
        phase_start_ = now;
        phase_range_ = nvtxRangeStartA(name);
    }
    ~ProofProfile() {
        if (!enabled_) return;
        auto end = Clock::now();
        rusage usage{};
        getrusage(RUSAGE_SELF, &usage);
        finish_phase(end);
        nvtxRangeEnd(proof_range_);
        std::fprintf(stderr, "PROFILE_PROOF wall_s=%.9f cpu_user_s=%.9f cpu_system_s=%.9f voluntary_switches=%ld involuntary_switches=%ld\n",
                     std::chrono::duration<double>(end - start_).count(),
                     seconds(usage.ru_utime) - seconds(usage_.ru_utime),
                     seconds(usage.ru_stime) - seconds(usage_.ru_stime),
                     usage.ru_nvcsw - usage_.ru_nvcsw, usage.ru_nivcsw - usage_.ru_nivcsw);
        for (size_t i = 0; i < count_; ++i)
            std::fprintf(stderr, "PROFILE_PHASE %s wall_s=%.9f\n", phases_[i].name, phases_[i].seconds);
    }
    ProofProfile(const ProofProfile &) = delete;
    ProofProfile &operator=(const ProofProfile &) = delete;
};
