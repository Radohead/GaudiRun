// L0 Pure-CPU Unit Tests for Layer-2 Slow-Path Degradation Alerts (serving_slowpath_alerts.hpp).
#include "g2m/serving_slowpath_alerts.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace g2m;

namespace {

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
        std::fflush(stderr); \
        std::exit(1); \
    } \
} while (0)

SlowPathHealthInputs make_healthy_baseline() {
    SlowPathHealthInputs in;
    in.host_table_present = true;
    in.host_table_locked_residency = true;
    in.host_table_resident_ratio = 1.0;
    in.host_table_using_pread = false;
    in.host_table_all_shards_resident = true;
    in.host_table_io_reads = 0;

    in.guided_enabled = true;
    in.guided_steps_total = 1000;
    in.guided_fast_accepts_total = 980;

    in.kv_pool_cow_shares = 144;
    in.shared_idx_batched_pages = 2412;
    in.shared_idx_single_pages = 944;

    in.code_pool_used_bytes = 64ull << 20;
    in.code_pool_cap_bytes = 85ull << 20;
    in.code_pool_evictions = 0;
    in.code_pool_fb128_degraded_f2 = false;

    in.roce_degraded = false;
    in.roce_uncorrectable_delta = 0;
    in.roce_link_toggles_delta = 0;
    return in;
}

void test_startup_idle_and_healthy_no_false_positives() {
    // 1. Freshly started idle server (0 requests, 0 guided steps, 0 COW shares)
    SlowPathHealthInputs idle;
    idle.host_table_present = true;
    idle.host_table_locked_residency = true;
    idle.host_table_resident_ratio = 1.0;
    idle.host_table_all_shards_resident = true;
    idle.guided_enabled = true;
    idle.code_pool_used_bytes = 40ull << 20;
    idle.code_pool_cap_bytes = 85ull << 20;
    const auto ev_idle = evaluate_slowpath_alerts(idle);
    REQUIRE(!ev_idle.degraded);
    REQUIRE(ev_idle.alerts.empty());

    // 2. Healthy active workload
    const auto ev_ok = evaluate_slowpath_alerts(make_healthy_baseline());
    REQUIRE(!ev_ok.degraded);
    REQUIRE(ev_ok.alerts.empty());

    // 3. Small-RAM host (residency_mode=off/prewarm, not locked): pread is expected, NOT a regression!
    SlowPathHealthInputs unlocked = make_healthy_baseline();
    unlocked.host_table_locked_residency = false;
    unlocked.host_table_using_pread = true;
    unlocked.host_table_all_shards_resident = false;
    unlocked.host_table_io_reads = 50000;
    REQUIRE(!evaluate_slowpath_alerts(unlocked).degraded);

    // 4. Sequential single-stream COW shares (cow_shares > 0, single_pages < 1024): NOT a shared_idx bug!
    SlowPathHealthInputs seq_c1 = make_healthy_baseline();
    seq_c1.kv_pool_cow_shares = 214;
    seq_c1.shared_idx_batched_pages = 0;
    seq_c1.shared_idx_single_pages = 500;
    REQUIRE(!evaluate_slowpath_alerts(seq_c1).degraded);

    std::printf("[PASS] test_startup_idle_and_healthy_no_false_positives\n");
}

void test_each_detector_trigger_and_boundary() {
    SlowPathAlertLabels labels;
    labels.host_table_mlock_pread_fallback = "engram_mlock_pread_fallback";

    // 1. host_table_mlock_pread_fallback (3 trigger pathways: pread, non-resident shard, io_reads > 0)
    {
        auto in = make_healthy_baseline();
        in.host_table_using_pread = true;
        auto ev = evaluate_slowpath_alerts(in, labels);
        REQUIRE(ev.degraded);
        REQUIRE(ev.has(SlowPathAlertKind::HostTableMlockPreadFallback));
        REQUIRE(ev.alerts.size() == 1 && ev.alerts[0] == "engram_mlock_pread_fallback");

        auto in2 = make_healthy_baseline();
        in2.host_table_all_shards_resident = false;
        REQUIRE(evaluate_slowpath_alerts(in2, labels).has(SlowPathAlertKind::HostTableMlockPreadFallback));

        auto in3 = make_healthy_baseline();
        in3.host_table_io_reads = 1;
        REQUIRE(evaluate_slowpath_alerts(in3, labels).has(SlowPathAlertKind::HostTableMlockPreadFallback));

        // Boundary: resident_ratio = 0.989 (< 0.99) does NOT trigger mlock fallback
        auto in4 = make_healthy_baseline();
        in4.host_table_resident_ratio = 0.989;
        in4.host_table_using_pread = true;
        REQUIRE(!evaluate_slowpath_alerts(in4, labels).has(SlowPathAlertKind::HostTableMlockPreadFallback));
    }

    // 2. guided_zero_fast_accept
    {
        // Below min_steps (31) -> no false alarm
        auto in_few = make_healthy_baseline();
        in_few.guided_steps_total = 31;
        in_few.guided_fast_accepts_total = 0;
        REQUIRE(!evaluate_slowpath_alerts(in_few, labels).has(SlowPathAlertKind::GuidedZeroFastAccept));

        // At 32 steps with 0 fast accepts -> FIRES!
        auto in_zero = make_healthy_baseline();
        in_zero.guided_steps_total = 32;
        in_zero.guided_fast_accepts_total = 0;
        auto ev = evaluate_slowpath_alerts(in_zero, labels);
        REQUIRE(ev.degraded);
        REQUIRE(ev.has(SlowPathAlertKind::GuidedZeroFastAccept));
        REQUIRE(ev.alerts.size() == 1 && ev.alerts[0] == "guided_zero_fast_accept");

        // Severe drop (49% < 50%) -> FIRES; 50% -> does not fire
        auto in_low = make_healthy_baseline();
        in_low.guided_steps_total = 100;
        in_low.guided_fast_accepts_total = 49;
        REQUIRE(evaluate_slowpath_alerts(in_low, labels).has(SlowPathAlertKind::GuidedZeroFastAccept));
        in_low.guided_fast_accepts_total = 50;
        REQUIRE(!evaluate_slowpath_alerts(in_low, labels).has(SlowPathAlertKind::GuidedZeroFastAccept));
    }

    // 3. shared_idx_inactive
    {
        auto in = make_healthy_baseline();
        in.kv_pool_cow_shares = 8;
        in.shared_idx_single_pages = 1024;
        in.shared_idx_batched_pages = 0;
        auto ev = evaluate_slowpath_alerts(in, labels);
        REQUIRE(ev.degraded);
        REQUIRE(ev.has(SlowPathAlertKind::SharedIdxInactive));
        REQUIRE(ev.alerts.size() == 1 && ev.alerts[0] == "shared_idx_inactive");

        // Boundary: 1 batched page clears alert
        in.shared_idx_batched_pages = 1;
        REQUIRE(!evaluate_slowpath_alerts(in, labels).has(SlowPathAlertKind::SharedIdxInactive));
    }

    // 4. code_pool_pressure (>= 90% cap, evictions > 0, or fb128 degraded)
    {
        auto in = make_healthy_baseline();
        in.code_pool_cap_bytes = 85ull << 20;
        in.code_pool_used_bytes = uint64_t(double(85ull << 20) * 0.899);
        REQUIRE(!evaluate_slowpath_alerts(in, labels).has(SlowPathAlertKind::CodePoolPressure));

        in.code_pool_used_bytes = uint64_t(double(85ull << 20) * 0.901);
        auto ev = evaluate_slowpath_alerts(in, labels);
        REQUIRE(ev.degraded);
        REQUIRE(ev.has(SlowPathAlertKind::CodePoolPressure));
        REQUIRE(ev.alerts.size() == 1 && ev.alerts[0] == "code_pool_pressure");

        auto in_ev = make_healthy_baseline();
        in_ev.code_pool_evictions = 1;
        REQUIRE(evaluate_slowpath_alerts(in_ev, labels).has(SlowPathAlertKind::CodePoolPressure));

        auto in_f2 = make_healthy_baseline();
        in_f2.code_pool_fb128_degraded_f2 = true;
        REQUIRE(evaluate_slowpath_alerts(in_f2, labels).has(SlowPathAlertKind::CodePoolPressure));
    }

    // 5. roce_degraded
    {
        auto in = make_healthy_baseline();
        in.roce_uncorrectable_delta = 1;
        auto ev = evaluate_slowpath_alerts(in, labels);
        REQUIRE(ev.degraded);
        REQUIRE(ev.has(SlowPathAlertKind::RoceDegraded));
        REQUIRE(ev.alerts.size() == 1 && ev.alerts[0] == "roce_degraded");

        auto in2 = make_healthy_baseline();
        in2.roce_link_toggles_delta = 1;
        REQUIRE(evaluate_slowpath_alerts(in2, labels).has(SlowPathAlertKind::RoceDegraded));

        auto in3 = make_healthy_baseline();
        in3.roce_degraded = true;
        REQUIRE(evaluate_slowpath_alerts(in3, labels).has(SlowPathAlertKind::RoceDegraded));
    }

    // 6. comm_slowpath_fallback (native active + host_credit_stalls or excessive VA OOB misses)
    {
        auto in = make_healthy_baseline();
        in.comm_native_active = true;
        in.comm_va_oob_fallback_calls = 16;
        in.comm_host_credit_stalls = 0;
        REQUIRE(!evaluate_slowpath_alerts(in, labels).has(SlowPathAlertKind::CommSlowPathFallback));

        in.comm_va_oob_fallback_calls = 17;
        auto ev = evaluate_slowpath_alerts(in, labels);
        REQUIRE(ev.degraded);
        REQUIRE(ev.has(SlowPathAlertKind::CommSlowPathFallback));
        REQUIRE(ev.alerts.size() == 1 && ev.alerts[0] == "comm_slowpath_fallback");

        auto in_stall = make_healthy_baseline();
        in_stall.comm_native_active = true;
        in_stall.comm_host_credit_stalls = 1;
        REQUIRE(evaluate_slowpath_alerts(in_stall, labels).has(SlowPathAlertKind::CommSlowPathFallback));

        // When native is inactive (HCL mode), comm_slowpath_fallback does not fire.
        in_stall.comm_native_active = false;
        REQUIRE(!evaluate_slowpath_alerts(in_stall, labels).has(SlowPathAlertKind::CommSlowPathFallback));
    }

    // 7. All 6 simultaneously firing -> exact deterministic ordering
    {
        auto all_bad = make_healthy_baseline();
        all_bad.host_table_using_pread = true;
        all_bad.guided_fast_accepts_total = 0;
        all_bad.shared_idx_batched_pages = 0;
        all_bad.shared_idx_single_pages = 2000;
        all_bad.code_pool_evictions = 2;
        all_bad.roce_degraded = true;
        all_bad.comm_native_active = true;
        all_bad.comm_host_credit_stalls = 1;
        auto ev = evaluate_slowpath_alerts(all_bad, labels);
        REQUIRE(ev.degraded);
        REQUIRE(ev.alerts.size() == 6);
        REQUIRE(ev.alerts[0] == "engram_mlock_pread_fallback");
        REQUIRE(ev.alerts[1] == "guided_zero_fast_accept");
        REQUIRE(ev.alerts[2] == "shared_idx_inactive");
        REQUIRE(ev.alerts[3] == "code_pool_pressure");
        REQUIRE(ev.alerts[4] == "roce_degraded");
        REQUIRE(ev.alerts[5] == "comm_slowpath_fallback");

        // 8. SSOT slowpath_alert_names() matches all 6 enum indices (guards against 5-element Prometheus truncation)
        const auto names = slowpath_alert_names(labels);
        REQUIRE(names.size() == kSlowPathAlertCount);
        REQUIRE(kSlowPathAlertCount == 6u);
        for (size_t k = 0; k < kSlowPathAlertCount; ++k) {
            REQUIRE(ev.flags[k]);
            REQUIRE(ev.alerts[k] == names[k]);
        }
        REQUIRE(std::string(slowpath_alert_names()[5]) == "comm_slowpath_fallback");
    }

    std::printf("[PASS] test_each_detector_trigger_and_boundary\n");
}

}  // namespace

int main() {
    test_startup_idle_and_healthy_no_false_positives();
    test_each_detector_trigger_and_boundary();
    std::printf("ALL SLOW-PATH DEGRADATION ALERT L0 UNIT TESTS PASSED!\n");
    return 0;
}
