// Model-agnostic Layer-2 runtime slow-path degradation alert evaluator (STL-only).
// Detects silent regressions where a serving instance stays HTTP-200 healthy while falling off
// critical fast paths (host-table mmap residency, guided fast-accept, shared-page indexer batching,
// SCAL code_pool headroom, or RoCE fabric integrity).
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace g2m {

enum class SlowPathAlertKind : uint8_t {
    HostTableMlockPreadFallback = 0,
    GuidedZeroFastAccept = 1,
    SharedIdxInactive = 2,
    CodePoolPressure = 3,
    RoceDegraded = 4,
    CommSlowPathFallback = 5,
    kCount = 6,
};

struct SlowPathHealthInputs {
    // 1. Auxiliary host lookup table residency vs pread fallback
    bool host_table_present = false;
    bool host_table_locked_residency = false;  // mlock / mlock-strict / keeper ready
    double host_table_resident_ratio = 0.0;
    bool host_table_using_pread = false;
    bool host_table_all_shards_resident = false;
    uint64_t host_table_io_reads = 0;

    // 2. Guided decoding fast-accept regression
    bool guided_enabled = false;
    uint64_t guided_steps_total = 0;
    uint64_t guided_fast_accepts_total = 0;

    // 3. Shared-page Indexer batching inactive despite active multi-slot COW page shares
    uint64_t kv_pool_cow_shares = 0;
    uint64_t shared_idx_batched_pages = 0;
    uint64_t shared_idx_single_pages = 0;

    // 4. SCAL code_pool pressure (>= 90% cap OR evictions > 0 OR FB128 degraded)
    uint64_t code_pool_used_bytes = 0;
    uint64_t code_pool_cap_bytes = 0;
    uint64_t code_pool_evictions = 0;
    bool code_pool_fb128_degraded_f2 = false;

    // 5. RoCE hardware degradation
    bool roce_degraded = false;
    uint64_t roce_uncorrectable_delta = 0;
    uint64_t roce_link_toggles_delta = 0;

    // 6. Native collective slow-path fallback (OOB VA misses or host credit stalls)
    bool comm_native_active = false;
    uint64_t comm_fast_calls = 0;
    uint64_t comm_va_oob_fallback_calls = 0;
    uint64_t comm_host_credit_stalls = 0;
};

struct SlowPathAlertThresholds {
    double host_table_min_resident_ratio = 0.99;
    uint64_t guided_min_steps = 32;
    double guided_min_fast_accept_rate = 0.50;
    uint64_t shared_idx_min_cow_shares = 8;
    uint64_t shared_idx_min_single_pages = 1024;
    double code_pool_warn_ratio = 0.90;
    uint64_t comm_max_va_oob_fallbacks = 16;
};

struct SlowPathAlertLabels {
    const char* host_table_mlock_pread_fallback = "host_table_mlock_pread_fallback";
    const char* guided_zero_fast_accept = "guided_zero_fast_accept";
    const char* shared_idx_inactive = "shared_idx_inactive";
    const char* code_pool_pressure = "code_pool_pressure";
    const char* roce_degraded = "roce_degraded";
    const char* comm_slowpath_fallback = "comm_slowpath_fallback";
};

inline constexpr size_t kSlowPathAlertCount = static_cast<size_t>(SlowPathAlertKind::kCount);
static_assert(kSlowPathAlertCount == 6u, "SlowPathAlertKind::kCount must match flags[6] and alert names");

inline constexpr std::array<const char*, kSlowPathAlertCount> slowpath_alert_names(
    const SlowPathAlertLabels& labels = SlowPathAlertLabels{}) noexcept {
    return {
        labels.host_table_mlock_pread_fallback,
        labels.guided_zero_fast_accept,
        labels.shared_idx_inactive,
        labels.code_pool_pressure,
        labels.roce_degraded,
        labels.comm_slowpath_fallback,
    };
}

struct SlowPathAlertEval {
    bool degraded = false;
    bool flags[kSlowPathAlertCount] = {false, false, false, false, false, false};
    std::vector<std::string> alerts;

    bool has(SlowPathAlertKind k) const noexcept {
        const size_t idx = static_cast<size_t>(k);
        return (idx < kSlowPathAlertCount) ? flags[idx] : false;
    }
};

inline SlowPathAlertEval evaluate_slowpath_alerts(
    const SlowPathHealthInputs& in,
    const SlowPathAlertLabels& labels = SlowPathAlertLabels{},
    const SlowPathAlertThresholds& thr = SlowPathAlertThresholds{}) {
    SlowPathAlertEval out;

    // 1. Host lookup table locked-resident yet still falling back to pread / non-resident shards
    if (in.host_table_present && in.host_table_locked_residency &&
        in.host_table_resident_ratio >= thr.host_table_min_resident_ratio) {
        if (in.host_table_using_pread || !in.host_table_all_shards_resident || in.host_table_io_reads > 0) {
            out.flags[static_cast<size_t>(SlowPathAlertKind::HostTableMlockPreadFallback)] = true;
            out.alerts.emplace_back(labels.host_table_mlock_pread_fallback);
        }
    }

    // 2. Guided decoding active over meaningful step volume with zero or severely degraded fast-accepts
    if (in.guided_enabled && in.guided_steps_total >= thr.guided_min_steps) {
        const double rate = double(in.guided_fast_accepts_total) / double(in.guided_steps_total);
        if (in.guided_fast_accepts_total == 0 || rate < thr.guided_min_fast_accept_rate) {
            out.flags[static_cast<size_t>(SlowPathAlertKind::GuidedZeroFastAccept)] = true;
            out.alerts.emplace_back(labels.guided_zero_fast_accept);
        }
    }

    // 3. Shared-page Indexer batching inactive despite active COW shares AND multi-slot batch decode
    if (in.kv_pool_cow_shares >= thr.shared_idx_min_cow_shares &&
        in.shared_idx_single_pages >= thr.shared_idx_min_single_pages &&
        in.shared_idx_batched_pages == 0) {
        out.flags[static_cast<size_t>(SlowPathAlertKind::SharedIdxInactive)] = true;
        out.alerts.emplace_back(labels.shared_idx_inactive);
    }

    // 4. SCAL code_pool pressure (>= 90% cap OR any eviction OR FB128->F2 degradation)
    const bool cp_ratio_high = (in.code_pool_cap_bytes > 0) &&
                               (double(in.code_pool_used_bytes) >= thr.code_pool_warn_ratio * double(in.code_pool_cap_bytes));
    if (cp_ratio_high || in.code_pool_evictions > 0 || in.code_pool_fb128_degraded_f2) {
        out.flags[static_cast<size_t>(SlowPathAlertKind::CodePoolPressure)] = true;
        out.alerts.emplace_back(labels.code_pool_pressure);
    }

    // 5. RoCE hardware degradation (uncorrectable errors or link toggles)
    if (in.roce_degraded || in.roce_uncorrectable_delta > 0 || in.roce_link_toggles_delta > 0) {
        out.flags[static_cast<size_t>(SlowPathAlertKind::RoceDegraded)] = true;
        out.alerts.emplace_back(labels.roce_degraded);
    }

    // 6. Native collective slow-path fallback (excessive OOB VA misses or host credit stalls)
    if (in.comm_native_active &&
        (in.comm_host_credit_stalls > 0 ||
         in.comm_va_oob_fallback_calls > thr.comm_max_va_oob_fallbacks)) {
        out.flags[static_cast<size_t>(SlowPathAlertKind::CommSlowPathFallback)] = true;
        out.alerts.emplace_back(labels.comm_slowpath_fallback);
    }

    out.degraded = !out.alerts.empty();
    return out;
}

}  // namespace g2m
