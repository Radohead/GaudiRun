// Layer 2 model-agnostic host table residency manager implementation.
// See include/g2m/host_table_residency.hpp for the contract.
#include "g2m/host_table_residency.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string_view>
#include <utility>

namespace g2m {
namespace {

constexpr uint64_t kPrewarmBlockBytes = 4ull << 20;
// 1 MiB of mincore() vector bytes => 1 MiB * page_size bytes scanned per syscall
// (4 GiB per call on 4 KiB pages).
constexpr uint64_t kMincoreChunkPages = 1ull << 20;

size_t page_size() noexcept {
    const long ps = ::sysconf(_SC_PAGESIZE);
    return (ps > 0) ? static_cast<size_t>(ps) : size_t(4096);
}

uint64_t align_down(uint64_t v, uint64_t a) noexcept { return v - (v % a); }

// Largest page * 2^k that is <= v (never returns 0; falls back to one page).
uint64_t round_down_pow2_multiple(uint64_t v, uint64_t page) noexcept {
    if (v <= page) return page;
    uint64_t p = page;
    while (p <= v / 2) p <<= 1;
    return p;
}

bool block_fully_resident(const void* addr, uint64_t len) {
    const size_t ps = page_size();
    const uint64_t pages = len / ps;
    if (pages == 0) return true;
    std::vector<unsigned char> vec(static_cast<size_t>(pages), 0);
    if (::mincore(const_cast<void*>(addr), static_cast<size_t>(len), vec.data()) != 0) return false;
    for (uint64_t i = 0; i < pages; ++i) {
        if ((vec[static_cast<size_t>(i)] & 1u) == 0) return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// /proc maps + smaps audit helpers
// ---------------------------------------------------------------------------

struct FileKey {
    unsigned int maj = 0;
    unsigned int min = 0;
    unsigned long long ino = 0;
    bool operator<(const FileKey& o) const noexcept {
        if (maj != o.maj) return maj < o.maj;
        if (min != o.min) return min < o.min;
        return ino < o.ino;
    }
};

using Interval = std::pair<uint64_t, uint64_t>;  // [begin, end)

std::vector<Interval> merge_intervals(std::vector<Interval> v) {
    if (v.empty()) return v;
    std::sort(v.begin(), v.end());
    std::vector<Interval> out;
    out.reserve(v.size());
    out.push_back(v[0]);
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i].first <= out.back().second) {
            out.back().second = std::max(out.back().second, v[i].second);
        } else {
            out.push_back(v[i]);
        }
    }
    return out;
}

uint64_t intersect_sum(const std::vector<Interval>& a, const std::vector<Interval>& b) {
    uint64_t total = 0;
    size_t i = 0;
    size_t j = 0;
    while (i < a.size() && j < b.size()) {
        const uint64_t lo = std::max(a[i].first, b[j].first);
        const uint64_t hi = std::min(a[i].second, b[j].second);
        if (hi > lo) total += (hi - lo);
        if (a[i].second < b[j].second) {
            ++i;
        } else {
            ++j;
        }
    }
    return total;
}

inline void skip_ascii_ws(std::string_view& sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
}

inline bool parse_u64(std::string_view& sv, uint64_t& out, int base = 10) noexcept {
    skip_ascii_ws(sv);
    if (sv.empty()) return false;
    uint64_t v = 0;
    const auto [ptr, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v, base);
    if (ec != std::errc{} || ptr == sv.data()) return false;
    sv.remove_prefix(static_cast<size_t>(ptr - sv.data()));
    out = v;
    return true;
}

inline bool parse_u64_prefix(const char* s, uint64_t& out, int base = 10) noexcept {
    if (s == nullptr) return false;
    std::string_view sv(s);
    uint64_t v = 0;
    if (!parse_u64(sv, v, base)) return false;
    if (!sv.empty() && sv.front() != ' ' && sv.front() != '\t' &&
        sv.front() != '\r' && sv.front() != '\n') {
        return false;
    }
    out = v;
    return true;
}

inline bool parse_u64_exact(const char* s, uint64_t& out, int base = 10) noexcept {
    if (s == nullptr) return false;
    std::string_view sv(s);
    uint64_t v = 0;
    if (!parse_u64(sv, v, base)) return false;
    skip_ascii_ws(sv);
    if (!sv.empty()) return false;
    out = v;
    return true;
}

// Parses "<start>-<end> <perms> <offset> <maj>:<min> <inode> [pathname]".
// `start`/`end` are virtual addresses; `file_off` is the file offset of `start`.
bool parse_map_line(const char* line, uint64_t& start, uint64_t& end, char* perms, size_t perms_sz,
                    uint64_t& file_off, unsigned int& maj, unsigned int& min,
                    unsigned long long& ino) {
    if (line == nullptr || perms == nullptr || perms_sz < 5u) return false;
    std::string_view sv(line);
    uint64_t s = 0, e = 0, off = 0, mj = 0, mn = 0, in = 0;
    if (!parse_u64(sv, s, 16)) return false;
    if (sv.empty() || sv.front() != '-') return false;
    sv.remove_prefix(1);
    if (sv.empty() || sv.front() == ' ' || sv.front() == '\t') return false;
    if (!parse_u64(sv, e, 16)) return false;
    if (sv.empty() || (sv.front() != ' ' && sv.front() != '\t')) return false;
    skip_ascii_ws(sv);
    if (sv.size() < 5u) return false;
    for (size_t i = 0; i < 4u; ++i) {
        const char c = sv[i];
        if (c != 'r' && c != 'w' && c != 'x' && c != 's' && c != 'p' && c != '-') return false;
    }
    if (sv[4u] != ' ' && sv[4u] != '\t') return false;
    const std::string_view p = sv.substr(0u, 4u);
    sv.remove_prefix(4u);
    if (!parse_u64(sv, off, 16)) return false;
    if (sv.empty() || (sv.front() != ' ' && sv.front() != '\t')) return false;
    if (!parse_u64(sv, mj, 16)) return false;
    if (sv.empty() || sv.front() != ':') return false;
    sv.remove_prefix(1);
    if (sv.empty() || sv.front() == ' ' || sv.front() == '\t') return false;
    if (!parse_u64(sv, mn, 16)) return false;
    if (sv.empty() || (sv.front() != ' ' && sv.front() != '\t')) return false;
    if (!parse_u64(sv, in, 10)) return false;
    if (!sv.empty() && sv.front() != ' ' && sv.front() != '\t' &&
        sv.front() != '\r' && sv.front() != '\n') {
        return false;
    }
    if (mj > std::numeric_limits<unsigned int>::max() ||
        mn > std::numeric_limits<unsigned int>::max()) {
        return false;
    }
    start = s;
    end = e;
    file_off = off;
    std::memcpy(perms, p.data(), 4u);
    perms[4u] = '\0';
    maj = static_cast<unsigned int>(mj);
    min = static_cast<unsigned int>(mn);
    ino = static_cast<unsigned long long>(in);
    return true;
}

bool is_hex_lead(char c) noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
}

void scan_pid_smaps(long pid, const std::map<FileKey, std::vector<Interval>>& wanted,
                    std::map<FileKey, std::vector<Interval>>& locked) {
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/%ld/maps", pid);
    FILE* f = std::fopen(path, "r");
    if (f == nullptr) return;

    bool any_candidate = false;
    char line[4096];
    while (std::fgets(line, sizeof(line), f) != nullptr) {
        if (!is_hex_lead(line[0])) continue;
        uint64_t s = 0;
        uint64_t e = 0;
        uint64_t foff = 0;
        char perms[16] = {0};
        unsigned int mj = 0;
        unsigned int mn = 0;
        unsigned long long ino = 0;
        if (!parse_map_line(line, s, e, perms, sizeof(perms), foff, mj, mn, ino)) continue;
        if (std::strcmp(perms, "r--s") != 0) continue;
        const FileKey k{mj, mn, ino};
        if (wanted.find(k) == wanted.end()) continue;
        any_candidate = true;
        break;
    }
    std::fclose(f);
    if (!any_candidate) return;

    std::snprintf(path, sizeof(path), "/proc/%ld/smaps", pid);
    FILE* g = std::fopen(path, "r");
    if (g == nullptr) return;

    bool in_block = false;
    bool block_match = false;
    FileKey block_key{};
    uint64_t block_start = 0;  // file offset of the mapping start
    uint64_t block_end = 0;    // file offset one past the mapping end
    unsigned long long size_kb = 0;
    unsigned long long rss_kb = 0;
    bool has_lo = false;
    bool have_size = false;
    bool have_rss = false;

    auto flush = [&]() {
        if (in_block && block_match && has_lo && have_size && have_rss && size_kb > 0 &&
            size_kb == rss_kb) {
            locked[block_key].push_back(Interval{block_start, block_end});
        }
    };

    while (std::fgets(line, sizeof(line), g) != nullptr) {
        if (is_hex_lead(line[0])) {
            uint64_t s = 0;
            uint64_t e = 0;
            uint64_t foff = 0;
            char perms[16] = {0};
            unsigned int mj = 0;
            unsigned int mn = 0;
            unsigned long long ino = 0;
            if (parse_map_line(line, s, e, perms, sizeof(perms), foff, mj, mn, ino)) {
                flush();
                if (e < s || (e - s) > UINT64_MAX - foff) {
                    in_block = false;
                    block_match = false;
                    continue;
                }
                in_block = true;
                // Convert the virtual address range into a file offset range.
                block_start = foff;
                block_end = foff + (e - s);
                block_key = FileKey{mj, mn, ino};
                block_match = (std::strcmp(perms, "r--s") == 0) &&
                              (wanted.find(block_key) != wanted.end());
                size_kb = 0;
                rss_kb = 0;
                has_lo = false;
                have_size = false;
                have_rss = false;
                continue;
            }
        }
        if (!in_block || !block_match) continue;
        if (std::strncmp(line, "Size:", 5) == 0) {
            uint64_t v = 0;
            if (parse_u64_prefix(line + 5, v, 10)) {
                size_kb = static_cast<unsigned long long>(v);
                have_size = true;
            }
        } else if (std::strncmp(line, "Rss:", 4) == 0) {
            uint64_t v = 0;
            if (parse_u64_prefix(line + 4, v, 10)) {
                rss_kb = static_cast<unsigned long long>(v);
                have_rss = true;
            }
        } else if (std::strncmp(line, "VmFlags:", 8) == 0) {
            const char* p = line + 8;
            while (*p != '\0') {
                while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
                const char* q = p;
                while (*q != '\0' && *q != ' ' && *q != '\t' && *q != '\n' && *q != '\r') ++q;
                if ((q - p) == 2 && p[0] == 'l' && p[1] == 'o') {
                    has_lo = true;
                    break;
                }
                p = q;
            }
        }
    }
    flush();
    std::fclose(g);
}

}  // namespace

// ---------------------------------------------------------------------------
// Mode name helpers
// ---------------------------------------------------------------------------

const char* residency_mode_name(ResidencyMode m) noexcept {
    switch (m) {
        case ResidencyMode::kOff:
            return "off";
        case ResidencyMode::kPrewarm:
            return "prewarm";
        case ResidencyMode::kMlock:
            return "mlock";
        case ResidencyMode::kMlockStrict:
            return "mlock_strict";
        case ResidencyMode::kAuto:
            return "auto";
    }
    return "unknown";
}

bool parse_residency_mode(const std::string& s, ResidencyMode& out) noexcept {
    std::string v;
    v.reserve(s.size());
    for (const char c : s) {
        v.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c);
    }
    if (v == "off" || v == "none" || v == "disabled" || v == "0") {
        out = ResidencyMode::kOff;
        return true;
    }
    if (v == "prewarm" || v == "warm" || v == "1") {
        out = ResidencyMode::kPrewarm;
        return true;
    }
    if (v == "mlock" || v == "2") {
        out = ResidencyMode::kMlock;
        return true;
    }
    if (v == "mlock_strict" || v == "mlock-strict" || v == "strict" || v == "3") {
        out = ResidencyMode::kMlockStrict;
        return true;
    }
    if (v == "auto" || v == "4") {
        out = ResidencyMode::kAuto;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Static probes
// ---------------------------------------------------------------------------

uint64_t HostTableResidency::query_available_ram_bytes() noexcept {
    return query_available_ram_bytes_from_paths(
        "/proc/meminfo", "/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current");
}

uint64_t HostTableResidency::query_available_ram_bytes_from_paths(
    const char* meminfo_path, const char* cg_max_path, const char* cg_cur_path) noexcept {
    uint64_t mem_avail = 0;
    if (meminfo_path != nullptr) {
        FILE* f = std::fopen(meminfo_path, "r");
        if (f != nullptr) {
            char line[256];
            while (std::fgets(line, sizeof(line), f) != nullptr) {
                if (std::strncmp(line, "MemAvailable:", 13) == 0) {
                    uint64_t kb = 0;
                    if (parse_u64_prefix(line + 13, kb, 10)) {
                        mem_avail = (kb > UINT64_MAX / 1024ull) ? UINT64_MAX : (kb * 1024ull);
                    }
                    break;
                }
            }
            std::fclose(f);
        }
    }

    bool has_cg_limit = false;
    uint64_t cg_avail = 0;
    if (cg_max_path != nullptr) {
        FILE* f = std::fopen(cg_max_path, "r");
        if (f != nullptr) {
            char buf[64] = {0};
            if (std::fgets(buf, sizeof(buf), f) != nullptr && std::strncmp(buf, "max", 3) != 0) {
                uint64_t lim = 0;
                if (parse_u64_exact(buf, lim, 10) && lim > 0) {
                    has_cg_limit = true;
                    uint64_t cur = 0;
                    bool cur_ok = (cg_cur_path == nullptr);
                    if (cg_cur_path != nullptr) {
                        FILE* g = std::fopen(cg_cur_path, "r");
                        if (g != nullptr) {
                            char b2[64] = {0};
                            if (std::fgets(b2, sizeof(b2), g) != nullptr) {
                                cur_ok = parse_u64_exact(b2, cur, 10);
                            }
                            std::fclose(g);
                        }
                    }
                    cg_avail = cur_ok ? ((lim > cur) ? (lim - cur) : 0ull) : 0ull;
                }
            }
            std::fclose(f);
        }
    }

    if (has_cg_limit) {
        return (mem_avail == 0) ? cg_avail : std::min(mem_avail, cg_avail);
    }
    return mem_avail;
}

uint64_t HostTableResidency::audit_reused_locked_bytes(
    const std::vector<HostTableExtent>& extents) noexcept {
    try {
        std::map<FileKey, std::vector<Interval>> wanted;
        for (const auto& e : extents) {
            if (e.length == 0) continue;
            struct stat st {};
            if (::stat(e.path.c_str(), &st) != 0) continue;
            FileKey k;
            k.maj = static_cast<unsigned int>(major(st.st_dev));
            k.min = static_cast<unsigned int>(minor(st.st_dev));
            k.ino = static_cast<unsigned long long>(st.st_ino);
            wanted[k].push_back(Interval{e.offset, e.offset + e.length});
        }
        if (wanted.empty()) return 0;

        std::map<FileKey, std::vector<Interval>> locked;

        DIR* d = ::opendir("/proc");
        if (d == nullptr) return 0;
        const long self = static_cast<long>(::getpid());
        struct dirent* de = nullptr;
        while ((de = ::readdir(d)) != nullptr) {
            const char* nm = de->d_name;
            if (nm[0] < '0' || nm[0] > '9') continue;
            char* endp = nullptr;
            const long pid = std::strtol(nm, &endp, 10);
            if (endp == nullptr || *endp != '\0' || pid <= 0) continue;
            if (pid == self) continue;  // never count our own mappings
            scan_pid_smaps(pid, wanted, locked);
        }
        ::closedir(d);

        uint64_t total = 0;
        for (const auto& kv : wanted) {
            const auto it = locked.find(kv.first);
            if (it == locked.end()) continue;
            total += intersect_sum(merge_intervals(it->second), merge_intervals(kv.second));
        }
        return total;
    } catch (...) {
        return 0;
    }
}

std::string HostTableResidency::read_boot_id() {
    FILE* f = std::fopen("/proc/sys/kernel/random/boot_id", "r");
    if (f == nullptr) return {};
    char buf[128] = {0};
    std::string out;
    if (std::fgets(buf, sizeof(buf), f) != nullptr) out = buf;
    std::fclose(f);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ' ||
                            out.back() == '\t')) {
        out.pop_back();
    }
    return out;
}

std::string HostTableResidency::parse_proc_stat_starttime(const std::string& stat_line) {
    const size_t rp = stat_line.rfind(')');
    if (rp == std::string::npos) return {};
    const char* p = stat_line.c_str() + rp + 1;
    int idx = 0;  // idx 0 == field 3 (state); field 22 (starttime) == idx 19
    while (*p != '\0') {
        while (*p == ' ') ++p;
        if (*p == '\0') break;
        const char* q = p;
        while (*q != '\0' && *q != ' ') ++q;
        if (idx == 0) {
            const char state = *p;
            if (state == 'Z' || state == 'X' || state == 'x') return {};
        }
        if (idx == 19) return std::string(p, static_cast<size_t>(q - p));
        ++idx;
        p = q;
    }
    return {};
}

std::string HostTableResidency::read_process_starttime(pid_t pid) {
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/%ld/stat", static_cast<long>(pid));
    FILE* f = std::fopen(path, "r");
    if (f == nullptr) return {};
    char buf[4096] = {0};
    const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
    std::fclose(f);
    if (n == 0) return {};
    return parse_proc_stat_starttime(std::string(buf, n));
}

// ---------------------------------------------------------------------------
// HostTableResidency
// ---------------------------------------------------------------------------

HostTableResidency::~HostTableResidency() noexcept { stop(); }

void HostTableResidency::release_mappings() noexcept {
    for (auto& m : extents_) {
        if (m.addr != nullptr) {
            // Linux munmap() atomically drops any VM_LOCKED VMA in one kernel pass, so an explicit
            // munlock() beforehand would only double the PTE walk on teardown.
            (void)::munmap(m.addr, static_cast<size_t>(m.map_len));
            m.addr = nullptr;
            m.locked_prefix = 0;
        }
        if (m.fd >= 0) {
            (void)::close(m.fd);
            m.fd = -1;
        }
    }
    extents_.clear();
}

void HostTableResidency::stop() noexcept {
    {
        std::lock_guard<std::mutex> lk(cv_mu_);
        stop_.store(true);
    }
    cv_.notify_all();
    // Join the watchdog FIRST so no thread can touch the mappings while we tear them down.
    if (watchdog_.joinable()) watchdog_.join();
    release_mappings();
    active_mode_ = ResidencyMode::kOff;
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_.active_mode = ResidencyMode::kOff;
}

void HostTableResidency::start_watchdog() {
    // cv_mu_ is held only while checking state and spawning the thread, never while joining it.
    // stop() takes cv_mu_ to publish stop_ = true, releases it, and only then joins, so the two
    // cannot deadlock: either start_watchdog() wins the lock (stop() then joins the freshly
    // spawned watchdog, which exits immediately) or stop() wins it (stop_ is already true here
    // and no thread is spawned).
    std::lock_guard<std::mutex> lk(cv_mu_);
    if (stop_.load() || active_mode_ == ResidencyMode::kOff || watchdog_.joinable()) return;
    last_rewarm_.reset();
    watchdog_ = std::thread(&HostTableResidency::watchdog_loop, this);
}

HostTableResidencyStats HostTableResidency::stats() const noexcept {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return stats_;
}

double HostTableResidency::refresh_residency() const {
    const size_t ps = page_size();
    std::vector<unsigned char> vec(static_cast<size_t>(kMincoreChunkPages), 0);
    uint64_t total_pages = 0;
    uint64_t resident_pages = 0;
    double ext_ratio[2] = {0.0, 0.0};

    for (size_t i = 0; i < extents_.size(); ++i) {
        const MappedExtent& m = extents_[i];
        if (m.addr == nullptr || m.map_len == 0) continue;
        const uint64_t pages = m.map_len / ps;
        uint64_t e_total = 0;
        uint64_t e_res = 0;
        uint64_t off = 0;
        while (off < pages) {
            // Let stop() join the watchdog within a few ms even mid-scan of a multi-GiB table.
            if (stop_.load(std::memory_order_relaxed)) return 0.0;
            const uint64_t n = std::min<uint64_t>(kMincoreChunkPages, pages - off);
            const char* base = static_cast<const char*>(m.addr) + off * ps;
            if (::mincore(const_cast<char*>(base), static_cast<size_t>(n * ps), vec.data()) == 0) {
                for (uint64_t k = 0; k < n; ++k) {
                    if ((vec[static_cast<size_t>(k)] & 1u) != 0) ++e_res;
                }
            }
            e_total += n;
            off += n;
        }
        total_pages += e_total;
        resident_pages += e_res;
        if (i < 2) ext_ratio[i] = (e_total > 0) ? (double(e_res) / double(e_total)) : 0.0;
    }

    const double ratio = (total_pages > 0) ? (double(resident_pages) / double(total_pages)) : 0.0;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.resident_ratio = ratio;
        stats_.extent_ratio[0] = ext_ratio[0];
        stats_.extent_ratio[1] = ext_ratio[1];
    }
    return ratio;
}

bool HostTableResidency::run_prewarm(std::string* err) {
    struct Block {
        size_t ext;
        uint64_t off;
        uint64_t len;
    };

    std::vector<Block> blocks;
    for (size_t i = 0; i < extents_.size(); ++i) {
        const MappedExtent& m = extents_[i];
        for (uint64_t off = 0; off < m.map_len; off += kPrewarmBlockBytes) {
            const uint64_t len = std::min<uint64_t>(kPrewarmBlockBytes, m.map_len - off);
            blocks.push_back(Block{i, off, len});
        }
    }
    if (blocks.empty()) return true;

    size_t nthreads = static_cast<size_t>(cfg_.prewarm_threads);
    if (nthreads > blocks.size()) nthreads = blocks.size();
    if (nthreads < 1) nthreads = 1;

    std::atomic<uint64_t> prewarmed{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;

    auto worker = [&](size_t tid) {
        std::vector<char> buf(static_cast<size_t>(kPrewarmBlockBytes));
        for (size_t bi = tid; bi < blocks.size(); bi += nthreads) {
            if (stop_.load()) return;
            const Block& b = blocks[bi];
            const MappedExtent& m = extents_[b.ext];
            const char* base = static_cast<const char*>(m.addr) + b.off;
            if (block_fully_resident(base, b.len)) continue;  // non-redundant: skip hot blocks
            uint64_t done = 0;
            while (done < b.len) {
                if (stop_.load()) return;
                const ssize_t n = ::pread(m.fd, buf.data(), static_cast<size_t>(b.len - done),
                                          static_cast<off_t>(m.file_offset + b.off + done));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    const int e = errno;
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!failed.load()) {
                        failed.store(true);
                        if (err != nullptr) {
                            *err = "pread failed for " + m.path + ": " + std::strerror(e);
                        }
                    }
                    return;
                }
                if (n == 0) {
                    std::lock_guard<std::mutex> lk(err_mu);
                    if (!failed.load()) {
                        failed.store(true);
                        if (err != nullptr) *err = "pread hit unexpected EOF for " + m.path;
                    }
                    return;
                }
                done += static_cast<uint64_t>(n);
            }
            prewarmed.fetch_add(done);
        }
    };

    if (nthreads == 1) {
        worker(0);
    } else {
        std::vector<std::thread> ts;
        ts.reserve(nthreads);
        for (size_t t = 0; t < nthreads; ++t) ts.emplace_back(worker, t);
        for (auto& t : ts) t.join();
    }

    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.prewarmed_bytes += prewarmed.load();
    }
    return !failed.load();
}

bool HostTableResidency::apply_mlock(bool strict, std::string* err) {
    const uint64_t region = cfg_.lock_region_bytes;
    bool warned = false;
    for (auto& m : extents_) {
        while (m.locked_prefix < m.map_len) {
            if (stop_.load()) return true;
            const uint64_t off = m.locked_prefix;
            const uint64_t len = std::min<uint64_t>(region, m.map_len - off);
            if (::mlock(static_cast<char*>(m.addr) + off, static_cast<size_t>(len)) == 0) {
                m.locked_prefix += len;
                std::lock_guard<std::mutex> lk(stats_mu_);
                stats_.locked_bytes += len;
            } else {
                const int e = errno;
                {
                    std::lock_guard<std::mutex> lk(stats_mu_);
                    stats_.mlock_failures += 1;
                }
                if (!warned) {
                    warned = true;
                    std::fprintf(stderr,
                                 "[host_table_residency] mlock failed at %s+%llu (%llu bytes): %s\n",
                                 m.path.c_str(), static_cast<unsigned long long>(off),
                                 static_cast<unsigned long long>(len), std::strerror(e));
                }
                if (strict) {
                    if (err != nullptr) {
                        *err = "mlock failed for " + m.path + ": " + std::strerror(e);
                    }
                    return false;
                }
                return true;  // non-strict: stop locking cleanly on first failure, no spinning
            }
        }
    }
    return true;
}

void HostTableResidency::watchdog_tick() {
    if (stop_.load()) return;
    const double ratio = refresh_residency();
    if (ratio >= cfg_.min_residency) return;

    const auto now = std::chrono::steady_clock::now();
    if (last_rewarm_.has_value()) {
        const double elapsed = std::chrono::duration<double>(now - *last_rewarm_).count();
        if (elapsed < cfg_.rewarm_cooldown_sec) return;
    }

    std::string perr;
    (void)run_prewarm(&perr);
    if (stop_.load()) return;
    if (active_mode_ == ResidencyMode::kMlock || active_mode_ == ResidencyMode::kMlockStrict) {
        std::string merr;
        (void)apply_mlock(active_mode_ == ResidencyMode::kMlockStrict, &merr);
    }
    (void)refresh_residency();
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.rewarm_count += 1;
    }
    last_rewarm_ = now;
}

void HostTableResidency::watchdog_loop() {
    const auto interval = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(cfg_.check_interval_sec));
    std::unique_lock<std::mutex> lk(cv_mu_);
    while (!stop_.load()) {
        if (cv_.wait_for(lk, interval, [this] { return stop_.load(); })) break;
        lk.unlock();
        watchdog_tick();
        lk.lock();
    }
}

bool HostTableResidency::start(const std::vector<HostTableExtent>& extents,
                               const HostTableResidencyConfig& cfg, std::string* err_out) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out != nullptr) {
            *err_out = msg;
        } else {
            std::fprintf(stderr, "[host_table_residency] %s\n", msg.c_str());
        }
        stop();
        return false;
    };

    stop();  // idempotent re-start
    {
        std::lock_guard<std::mutex> lk(cv_mu_);
        stop_.store(false);
    }

    const size_t ps = page_size();
    cfg_ = cfg;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.other_claim_bytes = cfg_.other_claim_bytes;
    }

    // --- config normalization -------------------------------------------------
    cfg_.lock_region_bytes = static_cast<size_t>(round_down_pow2_multiple(cfg_.lock_region_bytes, ps));
    if (cfg_.prewarm_threads < 1) cfg_.prewarm_threads = 1;
    if (cfg_.prewarm_threads > 64) cfg_.prewarm_threads = 64;
    if (!(cfg_.check_interval_sec > 0.0)) cfg_.check_interval_sec = 0.05;
    if (!(cfg_.min_residency >= 0.0)) cfg_.min_residency = 0.0;
    if (cfg_.min_residency > 1.0) cfg_.min_residency = 1.0;
    if (!(cfg_.rewarm_cooldown_sec >= 0.0)) cfg_.rewarm_cooldown_sec = 0.0;

    ResidencyMode mode = cfg_.mode;
    if (mode == ResidencyMode::kOff) {
        active_mode_ = ResidencyMode::kOff;
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_ = HostTableResidencyStats{};
            stats_.other_claim_bytes = cfg_.other_claim_bytes;
            stats_.active_mode = ResidencyMode::kOff;
        }
        return true;
    }

    // --- map every extent -----------------------------------------------------
    uint64_t total_bytes = 0;
    for (const auto& e : extents) {
        if (e.length == 0) continue;
        const int fd = ::open(e.path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            return fail("open failed for " + e.path + ": " + std::strerror(errno));
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0) {
            const int err = errno;
            (void)::close(fd);
            return fail("fstat failed for " + e.path + ": " + std::strerror(err));
        }
        if (!S_ISREG(st.st_mode)) {
            (void)::close(fd);
            return fail("not a regular file: " + e.path);
        }
        const uint64_t fsize = static_cast<uint64_t>(st.st_size);
        if (e.offset >= fsize) {
            (void)::close(fd);
            return fail("extent offset beyond EOF: " + e.path);
        }
        // Align outward to page boundaries so callers passing raw tensor offsets (e.g. safetensors) work seamlessly.
        const uint64_t aligned_off = align_down(e.offset, ps);
        const uint64_t delta = e.offset - aligned_off;
        uint64_t raw_span = e.length + delta;
        if (raw_span > fsize - aligned_off) raw_span = fsize - aligned_off;
        uint64_t len = (raw_span + ps - 1ull) & ~(uint64_t(ps) - 1ull);
        if (len > fsize - aligned_off) len = align_down(fsize - aligned_off, ps);
        if (len == 0) {
            (void)::close(fd);
            return fail("extent length rounds down to zero: " + e.path);
        }
        void* addr = ::mmap(nullptr, static_cast<size_t>(len), PROT_READ, MAP_SHARED, fd,
                            static_cast<off_t>(aligned_off));
        if (addr == MAP_FAILED) {
            const int err = errno;
            (void)::close(fd);
            return fail("mmap failed for " + e.path + ": " + std::strerror(err));
        }
        // Never let forked workers inherit these PTEs: the table is owned by the parent process
        // only, so a fork must neither duplicate the page tables nor charge them to the children.
#ifdef MADV_DONTFORK
        (void)::madvise(addr, static_cast<size_t>(len), MADV_DONTFORK);
#endif
        MappedExtent& m = extents_.emplace_back();
        m.fd = fd;
        m.addr = addr;
        m.map_len = len;
        m.file_offset = aligned_off;
        m.path = e.path;
        m.label = e.label;
        total_bytes += len;
    }

    if (extents_.empty()) {
        active_mode_ = ResidencyMode::kOff;
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_ = HostTableResidencyStats{};
            stats_.other_claim_bytes = cfg_.other_claim_bytes;
            stats_.active_mode = ResidencyMode::kOff;
        }
        return true;
    }

    // --- keeper reuse audit (run BEFORE headroom / RLIMIT gates!) ------------
    uint64_t reused = 0;
    if (cfg_.allow_smaps_reuse) {
        std::vector<HostTableExtent> aligned_exts;
        aligned_exts.reserve(extents_.size());
        for (const auto& m : extents_) {
            aligned_exts.push_back(HostTableExtent{m.path, m.file_offset, m.map_len, m.label});
        }
        reused = audit_reused_locked_bytes(aligned_exts);
    }
    const uint64_t need_new = (total_bytes > reused) ? (total_bytes - reused) : 0ull;

    // --- mode resolution ------------------------------------------------------
    const uint64_t avail = (cfg_.override_available_bytes > 0) ? cfg_.override_available_bytes
                                                               : query_available_ram_bytes();
    // Sibling subsystems (e.g., prefix cache, host KV) claim RAM that must stay untouched, so the
    // mlock headroom budget is need_new + reserve_bytes + other_claim_bytes (saturating, no wrap).
    const uint64_t reserved_total =
        (cfg_.reserve_bytes > UINT64_MAX - cfg_.other_claim_bytes)
            ? UINT64_MAX
            : (cfg_.reserve_bytes + cfg_.other_claim_bytes);
    const uint64_t need_plus_reserved =
        (need_new > UINT64_MAX - reserved_total) ? UINT64_MAX : (need_new + reserved_total);
    const auto bytes_to_gib = [](uint64_t bytes) noexcept {
        return double(bytes) / double(1ull << 30);
    };
    bool headroom_insufficient = false;
    const auto flag_headroom_insufficient = [&](const char* detail) {
        headroom_insufficient = true;
        {
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.headroom_insufficient = true;
        }
        std::fprintf(stderr,
                     "[host_table_residency] WARNING: insufficient RAM headroom (%s): "
                     "need_new_gib=%.2f other_claim_gib=%.2f reserve_gib=%.2f avail_gib=%.2f\n",
                     detail, bytes_to_gib(need_new), bytes_to_gib(cfg_.other_claim_bytes),
                     bytes_to_gib(cfg_.reserve_bytes), bytes_to_gib(avail));
        std::fflush(stderr);
    };
    if (mode == ResidencyMode::kAuto) {
        if (need_new == 0 || (avail > 0 && avail >= need_plus_reserved)) {
            mode = ResidencyMode::kMlock;
        } else {
            flag_headroom_insufficient("auto fallback to prewarm");
            mode = ResidencyMode::kPrewarm;
        }
    }
    const bool wants_mlock = (mode == ResidencyMode::kMlock || mode == ResidencyMode::kMlockStrict);
    const bool strict = (mode == ResidencyMode::kMlockStrict);

    active_mode_ = mode;
    {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_ = HostTableResidencyStats{};
        stats_.total_bytes = total_bytes;
        stats_.reused_locked_bytes = reused;
        stats_.other_claim_bytes = cfg_.other_claim_bytes;
        stats_.headroom_insufficient = headroom_insufficient;
        stats_.active_mode = mode;
    }

    const double ratio0 = refresh_residency();
    const bool keeper = (reused >= total_bytes && ratio0 >= 0.9999);
    if (keeper) {
        std::lock_guard<std::mutex> lk(stats_mu_);
        stats_.keeper_detected = true;
        stats_.locked_bytes = std::min<uint64_t>(reused, total_bytes);
    }

    if (!keeper) {
        // --- RAM headroom diagnostics ----------------------------------------
        // Non-strict kMlock: a shortfall against reserve + sibling claim is non-fatal (warn only).
        if (mode == ResidencyMode::kMlock && need_new > 0 && avail > 0 && avail < need_plus_reserved) {
            flag_headroom_insufficient("mlock proceeding best-effort");
        }

        // --- strict RAM headroom gate ----------------------------------------
        if (strict && avail > 0 && avail < need_new) {
            return fail("insufficient available RAM for strict residency: need " +
                        std::to_string(need_new) + " new bytes, available " + std::to_string(avail));
        }
        // The strict gate fails closed only on need_new; a reserve + sibling-claim shortfall warns.
        if (strict && avail > 0 && avail >= need_new && avail < need_plus_reserved) {
            flag_headroom_insufficient("mlock_strict continuing with reserve shortfall");
        }

        // --- RLIMIT_MEMLOCK ---------------------------------------------------
        if (wants_mlock) {
            struct rlimit rl {};
            if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0) {
                if (rl.rlim_cur != RLIM_INFINITY && total_bytes > static_cast<uint64_t>(rl.rlim_cur)) {
                    const uint64_t hard =
                        (rl.rlim_max == RLIM_INFINITY) ? UINT64_MAX : static_cast<uint64_t>(rl.rlim_max);
                    if (total_bytes <= hard) {
                        struct rlimit nr = rl;
                        nr.rlim_cur = static_cast<rlim_t>(total_bytes);
                        if (::setrlimit(RLIMIT_MEMLOCK, &nr) != 0 && strict) {
                            return fail("setrlimit(RLIMIT_MEMLOCK) failed: " +
                                        std::string(std::strerror(errno)));
                        }
                    } else if (strict) {
                        return fail("RLIMIT_MEMLOCK hard limit too low for " +
                                    std::to_string(total_bytes) + " bytes");
                    }
                }
            }
        }
        // --- non-redundant sequential buffered pread() prewarm ----------------
        if (mode == ResidencyMode::kPrewarm || wants_mlock) {
            std::string perr;
            const auto t0 = std::chrono::steady_clock::now();
            const bool ok = run_prewarm(&perr);
            const auto t1 = std::chrono::steady_clock::now();
            {
                std::lock_guard<std::mutex> lk(stats_mu_);
                stats_.prewarm_seconds = std::chrono::duration<double>(t1 - t0).count();
            }
            if (!ok && strict) return fail("prewarm failed: " + perr);
        }

        // --- coarse-grained mlock() -------------------------------------------
        if (wants_mlock) {
            std::string merr;
            if (!apply_mlock(strict, &merr)) return fail(merr);
        }

        // --- strict verification ----------------------------------------------
        if (strict) {
            const double r = refresh_residency();
            if (r < 0.999999) {
                return fail("strict residency verification failed: mincore ratio " +
                            std::to_string(r));
            }
        }
    }

    // --- watchdog -------------------------------------------------------------
    last_rewarm_.reset();
    if (cfg_.start_watchdog_on_start) {
        watchdog_ = std::thread(&HostTableResidency::watchdog_loop, this);
    }
    return true;
}

}  // namespace g2m
