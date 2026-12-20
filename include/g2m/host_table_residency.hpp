// Layer 2 model-agnostic host table residency manager.
//
// Keeps a set of read-only, file-backed host tables (mmap PROT_READ | MAP_SHARED) resident in RAM
// for the lifetime of a serving process, with zero model-specific knowledge:
//   - kPrewarm     : non-redundant sequential buffered pread() warm-up + watchdog monitoring
//   - kMlock       : prewarm + coarse-grained mlock() (best effort, never fails start())
//   - kMlockStrict : prewarm + mlock() + mincore()==1.0 verification (fail closed)
//   - kAuto        : picks kMlock when RAM headroom allows, else kPrewarm
//   - kOff         : disabled
//
// Design notes:
//   - Page size is always taken from ::sysconf(_SC_PAGESIZE); nothing assumes 4 KiB.
//   - No MADV_HUGEPAGE, no environment variables, no model names anywhere in this translation unit.
//   - A pre-existing "keeper" process that already mlocked the same file extents is detected via a
//     /proc/<pid>/maps + smaps audit (perms "r--s", VmFlags token "lo", Rss == Size) so a second
//     process does not duplicate the lock or re-read the whole table.
#pragma once

#include <sys/types.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace g2m {

// One contiguous, page-aligned slice of a read-only host table file.
struct HostTableExtent {
    std::string path;
    uint64_t offset = 0;
    uint64_t length = 0;
    std::string label;
};

enum class ResidencyMode : uint8_t {
    kOff = 0,
    kPrewarm = 1,
    kMlock = 2,
    kMlockStrict = 3,
    kAuto = 4,
};

const char* residency_mode_name(ResidencyMode m) noexcept;
bool parse_residency_mode(const std::string& s, ResidencyMode& out) noexcept;

struct HostTableResidencyConfig {
    ResidencyMode mode = ResidencyMode::kAuto;
    uint64_t reserve_bytes = 32ull << 30;
    double min_residency = 0.95;
    double check_interval_sec = 60.0;
    double rewarm_cooldown_sec = 600.0;
    size_t lock_region_bytes = 2ull << 20;
    int prewarm_threads = 4;
    bool allow_smaps_reuse = true;
    uint64_t override_available_bytes = 0;  // 0 = read /proc/meminfo & cgroup v2 (used by unit tests)
};

struct HostTableResidencyStats {
    uint64_t total_bytes = 0;
    uint64_t locked_bytes = 0;
    uint64_t reused_locked_bytes = 0;
    uint64_t prewarmed_bytes = 0;
    uint64_t rewarm_count = 0;
    uint64_t mlock_failures = 0;
    double resident_ratio = 0.0;
    double extent_ratio[2] = {0.0, 0.0};
    double prewarm_seconds = 0.0;
    bool keeper_detected = false;
    ResidencyMode active_mode = ResidencyMode::kOff;
};

class HostTableResidency {
   public:
    HostTableResidency() = default;
    ~HostTableResidency() noexcept;
    HostTableResidency(const HostTableResidency&) = delete;
    HostTableResidency& operator=(const HostTableResidency&) = delete;
    HostTableResidency(HostTableResidency&&) = delete;
    HostTableResidency& operator=(HostTableResidency&&) = delete;

    // Maps every extent, optionally reuses an existing keeper's lock, prewarms, mlocks and starts
    // the watchdog thread. Returns false (and fills *err_out when non-null) on failure; kMlockStrict
    // fails closed on bad file / insufficient RAM / RLIMIT_MEMLOCK hard limit / mlock failure /
    // mincore < 1.0.
    bool start(const std::vector<HostTableExtent>& extents,
               const HostTableResidencyConfig& cfg,
               std::string* err_out = nullptr);

    // Idempotent. Sets stop_, notifies the CV, joins the watchdog FIRST, then munlock/munmap/close.
    void stop() noexcept;

    HostTableResidencyStats stats() const noexcept;

    // Chunked mincore() scan (1 MiB byte vector => 4 GiB per call on 4 KiB pages).
    double refresh_residency() const;

    // min(/proc/meminfo MemAvailable, cgroup v2 memory.max - memory.current) in bytes.
    static uint64_t query_available_ram_bytes() noexcept;

    // Sum of the union of already-locked ("r--s" + VmFlags "lo" + Rss == Size) intervals found in
    // other processes' /proc/<pid>/maps + smaps, clipped to the requested extents.
    static uint64_t audit_reused_locked_bytes(const std::vector<HostTableExtent>& extents) noexcept;

    static std::string read_boot_id();
    static std::string read_process_starttime(pid_t pid);

   private:
    struct MappedExtent {
        int fd = -1;
        void* addr = nullptr;
        uint64_t map_len = 0;
        uint64_t file_offset = 0;
        uint64_t locked_prefix = 0;
        std::string path;
        std::string label;
    };

    void watchdog_loop();
    void watchdog_tick();
    bool run_prewarm(std::string* err);
    bool apply_mlock(bool strict, std::string* err);
    void release_mappings() noexcept;

    std::vector<MappedExtent> extents_;
    HostTableResidencyConfig cfg_{};
    ResidencyMode active_mode_ = ResidencyMode::kOff;

    mutable std::mutex stats_mu_;
    mutable HostTableResidencyStats stats_{};

    std::mutex cv_mu_;
    std::condition_variable cv_;
    std::atomic<bool> stop_{false};
    std::thread watchdog_;
    std::optional<std::chrono::steady_clock::time_point> last_rewarm_;
};

}  // namespace g2m
