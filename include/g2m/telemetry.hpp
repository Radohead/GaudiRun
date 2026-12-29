#pragma once

// Model-agnostic 7x24 production telemetry primitives for g2m_runtime:
//   - RollingItlTracker: O(1) fixed-ring inter-token latency (ITL) tracker with exact P50/P95/P99/max quantiles.
//   - RoceHealthMonitor: non-blocking TTL/background sysfs scanner for Intel Gaudi2 hbl_* RoCE NIC hw_counters
//     (cw_uncorrect_accum, cw_corrected_accum, pcs_link_toggles) with 0 us inference hot-path overhead.
//   - Prometheus exposition formatting helpers (zero external dependencies).

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace g2m {

struct ItlQuantilesSnapshot {
    double itl_p50_ms = 0.0;
    double itl_p95_ms = 0.0;
    double itl_p99_ms = 0.0;
    double itl_max_ms = 0.0;
    uint64_t sample_count = 0;   // samples currently inside the rolling window
    uint64_t total_samples = 0;  // total samples observed since server start
};

class RollingItlTracker {
public:
    explicit RollingItlTracker(size_t window_capacity = 4096);

    void record(double itl_ms) noexcept;
    void reset() noexcept;
    ItlQuantilesSnapshot snapshot() const;
    size_t capacity() const noexcept { return ring_.size(); }

private:
    mutable std::mutex mu_;
    std::vector<double> ring_;
    size_t head_ = 0;
    size_t count_ = 0;
    uint64_t total_ = 0;
};

struct RoceDeviceInfo {
    std::string name;
    std::string bdf;
    int module_id = -1;
    uint32_t ports_scanned = 0;
};

struct RocePortDelta {
    std::string id;                    // e.g. "hbl_3:p20"
    std::string device;                // e.g. "hbl_3"
    int module_id = -1;
    std::string port;                  // e.g. "20"
    uint64_t uncorrectable_delta = 0;
    uint64_t corrected_delta = 0;
    uint64_t link_toggles_delta = 0;
};

struct RoceHealthSnapshot {
    bool available = false;
    bool degraded = false;
    uint32_t devices_scanned = 0;
    uint32_t ports_scanned = 0;
    uint32_t unmapped_devices_skipped = 0;
    std::vector<int> scoped_modules;          // sorted unique; empty = all hbl_* devices
    std::vector<RoceDeviceInfo> devices;      // exact physical devices included in scan
    std::vector<RocePortDelta> port_deltas;   // non-zero hard-fault deltas (unc/toggle), sorted desc
    uint64_t baseline_uncorrectable = 0;
    uint64_t current_uncorrectable = 0;
    uint64_t uncorrectable_delta = 0;
    uint64_t baseline_corrected = 0;
    uint64_t current_corrected = 0;
    uint64_t corrected_delta = 0;
    uint64_t baseline_link_toggles = 0;
    uint64_t current_link_toggles = 0;
    uint64_t link_toggles_delta = 0;
    uint64_t last_refresh_unix_ms = 0;
};

class RoceHealthMonitor {
public:
    static constexpr int64_t kDefaultRefreshIntervalMs = 2500;
    static constexpr int64_t kMinRefreshIntervalMs = 2000;

    explicit RoceHealthMonitor(std::string sysfs_root = "/sys/class/infiniband",
                               int64_t min_refresh_ms = kDefaultRefreshIntervalMs,
                               std::vector<int> scoped_modules = {});
    ~RoceHealthMonitor();

    RoceHealthMonitor(const RoceHealthMonitor&) = delete;
    RoceHealthMonitor& operator=(const RoceHealthMonitor&) = delete;

    // Starts a low-priority background refresher (interval >= 2000 ms) so readers never block on sysfs I/O.
    void start_background();
    void stop_background();

    // Non-blocking read of cached telemetry. If background thread is not active and TTL expired, refreshes lazily.
    RoceHealthSnapshot snapshot() const;

    // Immediate synchronous scan (primarily for startup baseline capture and deterministic unit tests).
    RoceHealthSnapshot refresh_now();

    const std::string& sysfs_root() const noexcept { return sysfs_root_; }
    const std::vector<int>& scoped_modules() const noexcept { return scoped_modules_; }

private:
    struct PortCounters {
        std::string id;
        std::string device;
        int module_id = -1;
        std::string port;
        uint64_t uncorrectable = 0;
        uint64_t corrected = 0;
        uint64_t link_toggles = 0;
    };

    struct RawCounters {
        bool available = false;
        uint32_t devices = 0;
        uint32_t ports = 0;
        uint32_t unmapped_skipped = 0;
        std::vector<RoceDeviceInfo> device_list;
        std::vector<PortCounters> port_list;
        uint64_t uncorrectable = 0;
        uint64_t corrected = 0;
        uint64_t link_toggles = 0;
    };

    static RawCounters scan_sysfs(const std::string& root_path,
                                  const std::vector<int>& scoped_modules) noexcept;
    void apply_scan_locked(const RawCounters& raw, uint64_t now_unix_ms) const noexcept;

    std::string sysfs_root_;
    int64_t min_refresh_ms_ = kDefaultRefreshIntervalMs;
    std::vector<int> scoped_modules_;

    mutable std::mutex state_mu_;
    mutable std::mutex scan_mu_;
    mutable bool baseline_captured_ = false;
    mutable std::vector<PortCounters> baseline_ports_;
    mutable RoceHealthSnapshot cached_{};
    mutable std::chrono::steady_clock::time_point last_scan_tp_{};

    std::mutex bg_mu_;
    std::condition_variable bg_cv_;
    bool bg_stop_ = false;
    std::atomic<bool> bg_running_{false};
    std::thread bg_thread_;
};

struct PerRankHbmTelemetry {
    int rank = 0;
    bool valid = false;
    uint64_t synapse_total_bytes = 0;
    uint64_t synapse_free_bytes = 0;
    uint64_t code_pool_used_bytes = 0;
    uint64_t code_pool_cap_bytes = 0;
    uint64_t code_pool_evictions = 0;
    uint64_t kv_pool_used_frames = 0;
    uint64_t kv_pool_total_frames = 0;

    double kv_pool_utilization() const noexcept {
        return (kv_pool_total_frames > 0)
                   ? (double(kv_pool_used_frames) / double(kv_pool_total_frames))
                   : 0.0;
    }
};

// Appends L6 Prometheus exposition metrics (per-rank HBM/code_pool/KV utilization, ITL quantiles, RoCE NIC health)
// to `out` in standard Prometheus text format (version 0.0.4).
void append_l6_prometheus_telemetry(std::string& out,
                                    const std::vector<PerRankHbmTelemetry>& ranks,
                                    const ItlQuantilesSnapshot& itl,
                                    const RoceHealthSnapshot& roce);

}  // namespace g2m
