#include "g2m/telemetry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <unistd.h>

namespace g2m {

namespace {

uint64_t now_unix_ms() noexcept {
    using namespace std::chrono;
    return uint64_t(duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count());
}

bool read_sysfs_u64(const std::string& path, uint64_t& out) noexcept {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    char buf[64];
    const ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return false;
    buf[n] = '\0';
    char* end = nullptr;
    const unsigned long long val = std::strtoull(buf, &end, 10);
    if (end == buf) return false;
    out = uint64_t(val);
    return true;
}

bool read_sysfs_i32(const std::string& path, int& out) noexcept {
    uint64_t v = 0;
    if (!read_sysfs_u64(path, v) || v > 1024ull) return false;
    out = int(v);
    return true;
}

std::string resolve_device_bdf(const std::string& dev_link_path) noexcept {
    char buf[512];
    const ssize_t n = ::readlink(dev_link_path.c_str(), buf, sizeof(buf) - 1);
    if (n <= 0) return {};
    buf[n] = '\0';
    const char* slash = std::strrchr(buf, '/');
    const char* base = slash ? (slash + 1) : buf;
    return base[0] ? std::string(base) : std::string{};
}

// Resolves a Gaudi2 hbl_* InfiniBand device's physical module_id from sysfs.
// Checks `<dev>/device/module_id` first, then falls back to `<dev>/device/accel/accel*/device/module_id`.
bool read_hbl_module_id(const std::string& dev_dir, int& out_mod) noexcept {
    if (read_sysfs_i32(dev_dir + "/device/module_id", out_mod)) return true;
    const std::string accel_root = dev_dir + "/device/accel";
    DIR* ad = ::opendir(accel_root.c_str());
    if (!ad) return false;
    bool found = false;
    while (const dirent* ent = ::readdir(ad)) {
        if (std::strncmp(ent->d_name, "accel", 5) != 0) continue;
        if (read_sysfs_i32(accel_root + "/" + ent->d_name + "/device/module_id", out_mod)) {
            found = true;
            break;
        }
    }
    ::closedir(ad);
    return found;
}

double percentile_sorted(const std::vector<double>& sorted, double p) noexcept {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    const double idx = p * double(sorted.size() - 1);
    const size_t lo = size_t(std::floor(idx));
    const size_t hi = std::min(sorted.size() - 1, size_t(std::ceil(idx)));
    const double frac = idx - double(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

uint64_t monotonic_delta(uint64_t cur, uint64_t base) noexcept {
    return (cur >= base) ? (cur - base) : cur;
}

void append_f64_metric(std::string& out, const char* line_prefix, double val) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", std::isfinite(val) ? val : 0.0);
    out += line_prefix;
    out += buf;
    out += '\n';
}

}  // namespace

// ---- RollingItlTracker ----

RollingItlTracker::RollingItlTracker(size_t window_capacity)
    : ring_(std::max<size_t>(1, window_capacity), 0.0) {}

void RollingItlTracker::record(double itl_ms) noexcept {
    if (!std::isfinite(itl_ms) || itl_ms < 0.0) return;
    std::lock_guard<std::mutex> lk(mu_);
    ring_[head_] = itl_ms;
    head_ = (head_ + 1) % ring_.size();
    if (count_ < ring_.size()) ++count_;
    ++total_;
}

void RollingItlTracker::reset() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    head_ = 0;
    count_ = 0;
    total_ = 0;
}

ItlQuantilesSnapshot RollingItlTracker::snapshot() const {
    std::vector<double> copy;
    uint64_t tot = 0;
    {
        std::lock_guard<std::mutex> lk(mu_);
        tot = total_;
        if (count_ == 0) return ItlQuantilesSnapshot{};
        copy.reserve(count_);
        if (count_ < ring_.size()) {
            copy.insert(copy.end(), ring_.begin(), ring_.begin() + ptrdiff_t(count_));
        } else {
            copy.insert(copy.end(), ring_.begin(), ring_.end());
        }
    }
    std::sort(copy.begin(), copy.end());
    ItlQuantilesSnapshot out;
    out.sample_count = uint64_t(copy.size());
    out.total_samples = tot;
    out.itl_p50_ms = percentile_sorted(copy, 0.50);
    out.itl_p95_ms = percentile_sorted(copy, 0.95);
    out.itl_p99_ms = percentile_sorted(copy, 0.99);
    out.itl_max_ms = copy.back();
    return out;
}

// ---- RoceHealthMonitor ----

RoceHealthMonitor::RoceHealthMonitor(std::string sysfs_root, int64_t min_refresh_ms,
                                     std::vector<int> scoped_modules)
    : sysfs_root_(std::move(sysfs_root)),
      min_refresh_ms_(std::max<int64_t>(kMinRefreshIntervalMs, min_refresh_ms)),
      scoped_modules_(std::move(scoped_modules)) {
    std::sort(scoped_modules_.begin(), scoped_modules_.end());
    scoped_modules_.erase(std::unique(scoped_modules_.begin(), scoped_modules_.end()),
                          scoped_modules_.end());
    cached_.scoped_modules = scoped_modules_;
    refresh_now();
}

RoceHealthMonitor::~RoceHealthMonitor() {
    stop_background();
}

RoceHealthMonitor::RawCounters RoceHealthMonitor::scan_sysfs(
    const std::string& root_path, const std::vector<int>& scoped_modules) noexcept {
    RawCounters out;
    if (root_path.empty()) return out;
    DIR* root_dir = ::opendir(root_path.c_str());
    if (!root_dir) return out;

    while (const dirent* dev_ent = ::readdir(root_dir)) {
        if (std::strncmp(dev_ent->d_name, "hbl_", 4) != 0) continue;
        const std::string dev_dir = root_path + "/" + dev_ent->d_name;
        int mod_id = -1;
        const bool has_mod = read_hbl_module_id(dev_dir, mod_id);
        if (!scoped_modules.empty()) {
            // Fail-closed on unmapped devices when partition scoping is requested so a
            // healthy partition never silently inherits another partition's bad port.
            if (!has_mod) {
                ++out.unmapped_skipped;
                continue;
            }
            if (!std::binary_search(scoped_modules.begin(), scoped_modules.end(), mod_id)) {
                continue;
            }
        }
        const std::string ports_dir_path = dev_dir + "/ports";
        DIR* ports_dir = ::opendir(ports_dir_path.c_str());
        if (!ports_dir) continue;

        uint32_t dev_ports = 0;
        while (const dirent* port_ent = ::readdir(ports_dir)) {
            if (port_ent->d_name[0] == '.') continue;
            const std::string hc_dir = ports_dir_path + "/" + port_ent->d_name + "/hw_counters";
            uint64_t unc = 0, cor = 0, tog = 0;
            const bool has_unc = read_sysfs_u64(hc_dir + "/cw_uncorrect_accum", unc);
            const bool has_cor = read_sysfs_u64(hc_dir + "/cw_corrected_accum", cor);
            const bool has_tog = read_sysfs_u64(hc_dir + "/pcs_link_toggles", tog);
            if (!has_unc && !has_cor && !has_tog) continue;

            ++dev_ports;
            ++out.ports;
            if (has_unc) out.uncorrectable += unc;
            if (has_cor) out.corrected += cor;
            if (has_tog) out.link_toggles += tog;
            try {
                PortCounters pc;
                pc.device = dev_ent->d_name;
                pc.port = port_ent->d_name;
                pc.id = pc.device + ":p" + pc.port;
                pc.module_id = has_mod ? mod_id : -1;
                pc.uncorrectable = has_unc ? unc : 0;
                pc.corrected = has_cor ? cor : 0;
                pc.link_toggles = has_tog ? tog : 0;
                out.port_list.push_back(std::move(pc));
            } catch (...) {
            }
        }
        ::closedir(ports_dir);
        if (dev_ports > 0u) {
            ++out.devices;
            try {
                RoceDeviceInfo info;
                info.name = dev_ent->d_name;
                info.bdf = resolve_device_bdf(dev_dir + "/device");
                info.module_id = has_mod ? mod_id : -1;
                info.ports_scanned = dev_ports;
                out.device_list.push_back(std::move(info));
            } catch (...) {
            }
        }
    }
    ::closedir(root_dir);
    std::sort(out.device_list.begin(), out.device_list.end(),
              [](const RoceDeviceInfo& a, const RoceDeviceInfo& b) { return a.name < b.name; });
    std::sort(out.port_list.begin(), out.port_list.end(),
              [](const PortCounters& a, const PortCounters& b) { return a.id < b.id; });
    out.available = (out.ports > 0);
    return out;
}

void RoceHealthMonitor::apply_scan_locked(const RawCounters& raw, uint64_t unix_ms) const noexcept {
    cached_.available = raw.available;
    cached_.devices_scanned = raw.devices;
    cached_.ports_scanned = raw.ports;
    cached_.unmapped_devices_skipped = raw.unmapped_skipped;
    try {
        cached_.scoped_modules = scoped_modules_;
        cached_.devices = raw.device_list;
    } catch (...) {
    }
    cached_.last_refresh_unix_ms = unix_ms;
    if (!raw.available) {
        cached_.degraded = false;
        try { cached_.port_deltas.clear(); } catch (...) {}
        cached_.current_uncorrectable = 0;
        cached_.uncorrectable_delta = 0;
        cached_.current_corrected = 0;
        cached_.corrected_delta = 0;
        cached_.current_link_toggles = 0;
        cached_.link_toggles_delta = 0;
        return;
    }
    if (!baseline_captured_) {
        baseline_captured_ = true;
        cached_.baseline_uncorrectable = raw.uncorrectable;
        cached_.baseline_corrected = raw.corrected;
        cached_.baseline_link_toggles = raw.link_toggles;
        try { baseline_ports_ = raw.port_list; } catch (...) {}
    }
    try {
        constexpr size_t kMaxPortDeltas = 32u;
        std::vector<RocePortDelta> deltas;
        for (const auto& cur : raw.port_list) {
            const auto it = std::lower_bound(
                baseline_ports_.begin(), baseline_ports_.end(), cur.id,
                [](const PortCounters& bp, const std::string& id) { return bp.id < id; });
            const bool found = (it != baseline_ports_.end() && it->id == cur.id);
            const uint64_t unc_d = found ? monotonic_delta(cur.uncorrectable, it->uncorrectable) : cur.uncorrectable;
            const uint64_t cor_d = found ? monotonic_delta(cur.corrected, it->corrected) : cur.corrected;
            const uint64_t tog_d = found ? monotonic_delta(cur.link_toggles, it->link_toggles) : cur.link_toggles;
            if (unc_d > 0 || tog_d > 0) {
                RocePortDelta pd;
                pd.id = cur.id;
                pd.device = cur.device;
                pd.module_id = cur.module_id;
                pd.port = cur.port;
                pd.uncorrectable_delta = unc_d;
                pd.corrected_delta = cor_d;
                pd.link_toggles_delta = tog_d;
                deltas.push_back(std::move(pd));
            }
        }
        std::sort(deltas.begin(), deltas.end(), [](const RocePortDelta& a, const RocePortDelta& b) {
            if (a.uncorrectable_delta != b.uncorrectable_delta) return a.uncorrectable_delta > b.uncorrectable_delta;
            if (a.link_toggles_delta != b.link_toggles_delta) return a.link_toggles_delta > b.link_toggles_delta;
            return a.id < b.id;
        });
        if (deltas.size() > kMaxPortDeltas) deltas.resize(kMaxPortDeltas);
        cached_.port_deltas = std::move(deltas);
    } catch (...) {
    }
    cached_.current_uncorrectable = raw.uncorrectable;
    cached_.current_corrected = raw.corrected;
    cached_.current_link_toggles = raw.link_toggles;
    cached_.uncorrectable_delta = monotonic_delta(raw.uncorrectable, cached_.baseline_uncorrectable);
    cached_.corrected_delta = monotonic_delta(raw.corrected, cached_.baseline_corrected);
    cached_.link_toggles_delta = monotonic_delta(raw.link_toggles, cached_.baseline_link_toggles);
    cached_.degraded = (cached_.uncorrectable_delta > 0) || (cached_.link_toggles_delta > 0);
}

RoceHealthSnapshot RoceHealthMonitor::refresh_now() {
    std::lock_guard<std::mutex> scan_lk(scan_mu_);
    const RawCounters raw = scan_sysfs(sysfs_root_, scoped_modules_);
    const uint64_t ts = now_unix_ms();
    const auto now_tp = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> st_lk(state_mu_);
    apply_scan_locked(raw, ts);
    last_scan_tp_ = now_tp;
    return cached_;
}

RoceHealthSnapshot RoceHealthMonitor::snapshot() const {
    if (bg_running_.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> st_lk(state_mu_);
        return cached_;
    }
    const auto now_tp = std::chrono::steady_clock::now();
    bool need_refresh = false;
    RoceHealthSnapshot snap;
    {
        std::lock_guard<std::mutex> st_lk(state_mu_);
        snap = cached_;
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now_tp - last_scan_tp_).count();
        need_refresh = (elapsed_ms >= min_refresh_ms_);
    }
    if (!need_refresh) return snap;

    std::unique_lock<std::mutex> scan_lk(scan_mu_, std::try_to_lock);
    if (!scan_lk.owns_lock()) return snap;  // non-blocking when another caller is already scanning
    const RawCounters raw = scan_sysfs(sysfs_root_, scoped_modules_);
    const uint64_t ts = now_unix_ms();
    std::lock_guard<std::mutex> st_lk(state_mu_);
    apply_scan_locked(raw, ts);
    last_scan_tp_ = std::chrono::steady_clock::now();
    return cached_;
}

void RoceHealthMonitor::start_background() {
    std::lock_guard<std::mutex> lk(bg_mu_);
    if (bg_thread_.joinable()) return;
    bg_stop_ = false;
    bg_running_.store(true, std::memory_order_release);
    bg_thread_ = std::thread([this]() {
        while (true) {
            std::unique_lock<std::mutex> wlk(bg_mu_);
            bg_cv_.wait_for(wlk, std::chrono::milliseconds(min_refresh_ms_), [this]() { return bg_stop_; });
            if (bg_stop_) break;
            wlk.unlock();
            refresh_now();
        }
        bg_running_.store(false, std::memory_order_release);
    });
}

void RoceHealthMonitor::stop_background() {
    {
        std::lock_guard<std::mutex> lk(bg_mu_);
        if (!bg_thread_.joinable()) return;
        bg_stop_ = true;
    }
    bg_cv_.notify_all();
    bg_thread_.join();
    bg_running_.store(false, std::memory_order_release);
}

// ---- Prometheus Exposition Helper ----

void append_l6_prometheus_telemetry(std::string& out,
                                    const std::vector<PerRankHbmTelemetry>& ranks,
                                    const ItlQuantilesSnapshot& itl,
                                    const RoceHealthSnapshot& roce) {
    bool any_valid_rank = false;
    for (const auto& r : ranks) {
        if (r.valid) { any_valid_rank = true; break; }
    }
    if (any_valid_rank) {
        out += "# TYPE g2m_hbm_synapse_free_bytes gauge\n";
        for (const auto& r : ranks) {
            if (!r.valid) continue;
            out += "g2m_hbm_synapse_free_bytes{rank=\"" + std::to_string(r.rank) + "\"} " +
                   std::to_string(r.synapse_free_bytes) + "\n";
        }
        out += "# TYPE g2m_hbm_synapse_total_bytes gauge\n";
        for (const auto& r : ranks) {
            if (!r.valid) continue;
            out += "g2m_hbm_synapse_total_bytes{rank=\"" + std::to_string(r.rank) + "\"} " +
                   std::to_string(r.synapse_total_bytes) + "\n";
        }
        out += "# TYPE g2m_code_pool_used_bytes gauge\n";
        for (const auto& r : ranks) {
            if (!r.valid) continue;
            out += "g2m_code_pool_used_bytes{rank=\"" + std::to_string(r.rank) + "\"} " +
                   std::to_string(r.code_pool_used_bytes) + "\n";
        }
        out += "# TYPE g2m_code_pool_cap_bytes gauge\n";
        for (const auto& r : ranks) {
            if (!r.valid) continue;
            out += "g2m_code_pool_cap_bytes{rank=\"" + std::to_string(r.rank) + "\"} " +
                   std::to_string(r.code_pool_cap_bytes) + "\n";
        }
        out += "# TYPE g2m_code_pool_rank_evictions_total counter\n";
        for (const auto& r : ranks) {
            if (!r.valid) continue;
            out += "g2m_code_pool_rank_evictions_total{rank=\"" + std::to_string(r.rank) + "\"} " +
                   std::to_string(r.code_pool_evictions) + "\n";
        }
        out += "# TYPE g2m_kv_pool_rank_utilization gauge\n";
        for (const auto& r : ranks) {
            if (!r.valid) continue;
            const std::string kv_pref = "g2m_kv_pool_rank_utilization{rank=\"" + std::to_string(r.rank) + "\"} ";
            append_f64_metric(out, kv_pref.c_str(), r.kv_pool_utilization());
        }
    }

    out += "# TYPE g2m_itl_ms gauge\n";
    append_f64_metric(out, "g2m_itl_ms{quantile=\"0.5\"} ", itl.itl_p50_ms);
    append_f64_metric(out, "g2m_itl_ms{quantile=\"0.95\"} ", itl.itl_p95_ms);
    append_f64_metric(out, "g2m_itl_ms{quantile=\"0.99\"} ", itl.itl_p99_ms);
    append_f64_metric(out, "g2m_itl_ms{quantile=\"max\"} ", itl.itl_max_ms);
    out += "# TYPE g2m_itl_samples gauge\n";
    out += "g2m_itl_samples " + std::to_string(itl.sample_count) + "\n";
    out += "# TYPE g2m_itl_samples_total counter\n";
    out += "g2m_itl_samples_total " + std::to_string(itl.total_samples) + "\n";

    out += "# TYPE g2m_roce_available gauge\n";
    out += "g2m_roce_available " + std::string(roce.available ? "1" : "0") + "\n";
    out += "# TYPE g2m_roce_degraded gauge\n";
    out += "g2m_roce_degraded " + std::string(roce.degraded ? "1" : "0") + "\n";
    out += "# TYPE g2m_roce_devices_scanned gauge\n";
    out += "g2m_roce_devices_scanned " + std::to_string(roce.devices_scanned) + "\n";
    out += "# TYPE g2m_roce_ports_scanned gauge\n";
    out += "g2m_roce_ports_scanned " + std::to_string(roce.ports_scanned) + "\n";
    out += "# TYPE g2m_roce_uncorrectable_total counter\n";
    out += "g2m_roce_uncorrectable_total " + std::to_string(roce.current_uncorrectable) + "\n";
    out += "# TYPE g2m_roce_uncorrectable_delta gauge\n";
    out += "g2m_roce_uncorrectable_delta " + std::to_string(roce.uncorrectable_delta) + "\n";
    out += "# TYPE g2m_roce_corrected_total counter\n";
    out += "g2m_roce_corrected_total " + std::to_string(roce.current_corrected) + "\n";
    out += "# TYPE g2m_roce_corrected_delta gauge\n";
    out += "g2m_roce_corrected_delta " + std::to_string(roce.corrected_delta) + "\n";
    out += "# TYPE g2m_roce_link_toggles_total counter\n";
    out += "g2m_roce_link_toggles_total " + std::to_string(roce.current_link_toggles) + "\n";
    out += "# TYPE g2m_roce_link_toggles_delta gauge\n";
    out += "g2m_roce_link_toggles_delta " + std::to_string(roce.link_toggles_delta) + "\n";
}

}  // namespace g2m
