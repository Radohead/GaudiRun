// L0 CPU-only unit tests for the Layer 2 model-agnostic host table residency manager.
//
// Covers:
//   1. kMlock / kMlockStrict residency: resident_ratio >= 0.9999 and locked_bytes == 16 MiB
//      (when RLIMIT_MEMLOCK allows; degrades gracefully otherwise).
//   2. Keeper detection: a forked child mmaps PROT_READ|MAP_SHARED and mlocks the same file;
//      audit_reused_locked_bytes() must report >= 16 MiB and start() must set keeper_detected.
//   3. kPrewarm watchdog auto-rewarm: posix_fadvise(DONTNEED) evicts the page cache, the watchdog
//      must detect the residency drop and re-warm (rewarm_count >= 1, resident_ratio >= 0.99).
//   4. kMlockStrict fails closed when available RAM is insufficient (override_available_bytes).
//   5. Rapid start()/stop() teardown with no hang, no race, and idempotent stop().
//   6. Headroom accounting for reserve_bytes + other_claim_bytes: kAuto picks kMlock only when
//      avail >= need_new + reserve + other_claim, otherwise it falls back to kPrewarm with
//      headroom_insufficient; saturating math must stay overflow-safe for huge claims.
#include "g2m/host_table_residency.hpp"

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace g2m;

namespace {

constexpr uint64_t kFileBytes = 16ull << 20;

int g_failures = 0;
std::string g_tmp_path;
std::vector<HostTableExtent> g_extents;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s)\n", __FILE__, __LINE__, \
                         #cond);                                                 \
            std::fflush(stderr);                                                 \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

void report(const char* name, int before) {
    if (g_failures == before) {
        std::printf("[PASS] %s\n", name);
    } else {
        std::printf("[FAIL] %s (%d check(s) failed)\n", name, g_failures - before);
    }
    std::fflush(stdout);
}

void cleanup_temp_file() {
    if (!g_tmp_path.empty()) {
        (void)::unlink(g_tmp_path.c_str());
        g_tmp_path.clear();
    }
}

void make_temp_file() {
    char tmpl[256];
    std::snprintf(tmpl, sizeof(tmpl), "/tmp/g2m_host_table_residency_%ld.bin",
                  static_cast<long>(::getpid()));
    g_tmp_path = tmpl;

    const int fd = ::open(g_tmp_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) {
        std::perror("[FAIL] open temp file");
        std::exit(1);
    }
    std::vector<char> buf(1u << 20);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<char>((i * 31u + 7u) & 0xffu);
    }
    uint64_t written = 0;
    while (written < kFileBytes) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), kFileBytes - written));
        const ssize_t w = ::write(fd, buf.data(), n);
        if (w <= 0) {
            std::perror("[FAIL] write temp file");
            (void)::close(fd);
            std::exit(1);
        }
        written += static_cast<uint64_t>(w);
    }
    if (::fsync(fd) != 0) {
        std::perror("[FAIL] fsync temp file");
        (void)::close(fd);
        std::exit(1);
    }
    (void)::close(fd);

    g_extents.clear();
    g_extents.push_back(HostTableExtent{g_tmp_path, 0, kFileBytes, "unit_test_table"});
}

// Best-effort raise of RLIMIT_MEMLOCK so mlock-based tests can run unprivileged.
bool try_raise_memlock_limit(uint64_t want) {
    struct rlimit rl {};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return false;
    if (rl.rlim_cur == RLIM_INFINITY) return true;
    if (static_cast<uint64_t>(rl.rlim_cur) >= want) return true;
    const uint64_t hard =
        (rl.rlim_max == RLIM_INFINITY) ? UINT64_MAX : static_cast<uint64_t>(rl.rlim_max);
    if (hard < want) return false;
    struct rlimit nr = rl;
    nr.rlim_cur = static_cast<rlim_t>(want);
    return ::setrlimit(RLIMIT_MEMLOCK, &nr) == 0;
}

// ---------------------------------------------------------------------------
// Test 0: mode name / parse round-trip
// ---------------------------------------------------------------------------
void test0_mode_names() {
    const int before = g_failures;
    std::printf("--- Test 0: residency mode name/parse ---\n");

    const ResidencyMode all[] = {ResidencyMode::kOff, ResidencyMode::kPrewarm,
                                 ResidencyMode::kMlock, ResidencyMode::kMlockStrict,
                                 ResidencyMode::kAuto};
    for (const ResidencyMode m : all) {
        const char* nm = residency_mode_name(m);
        CHECK(nm != nullptr);
        ResidencyMode parsed = ResidencyMode::kOff;
        CHECK(parse_residency_mode(nm, parsed));
        CHECK(parsed == m);
    }
    ResidencyMode out = ResidencyMode::kAuto;
    CHECK(!parse_residency_mode("definitely_not_a_mode", out));
    CHECK(parse_residency_mode("MLOCK_STRICT", out));
    CHECK(out == ResidencyMode::kMlockStrict);

    report("test0_mode_names", before);
}

// ---------------------------------------------------------------------------
// Test 1: mlock residency
// ---------------------------------------------------------------------------
void test1_mlock() {
    const int before = g_failures;
    std::printf("--- Test 1: mlock residency (16 MiB) ---\n");

    const bool can_lock = try_raise_memlock_limit(kFileBytes);
    const uint64_t avail = HostTableResidency::query_available_ram_bytes();
    const bool strict_ok = can_lock && avail >= (64ull << 20);

    HostTableResidencyConfig cfg;
    cfg.mode = strict_ok ? ResidencyMode::kMlockStrict : ResidencyMode::kMlock;
    cfg.allow_smaps_reuse = false;
    cfg.check_interval_sec = 30.0;
    cfg.prewarm_threads = 4;

    HostTableResidency mgr;
    std::string err;
    const bool ok = mgr.start(g_extents, cfg, &err);
    CHECK(ok);
    if (!ok) {
        std::fprintf(stderr, "  start() failed: %s\n", err.c_str());
        report("test1_mlock", before);
        return;
    }

    const double ratio = mgr.refresh_residency();
    const HostTableResidencyStats st = mgr.stats();
    std::printf("  mode=%s can_lock=%d ratio=%.6f locked=%llu prewarmed=%llu prewarm_s=%.4f\n",
                residency_mode_name(st.active_mode), int(can_lock), ratio,
                static_cast<unsigned long long>(st.locked_bytes),
                static_cast<unsigned long long>(st.prewarmed_bytes), st.prewarm_seconds);

    CHECK(st.total_bytes == kFileBytes);
    CHECK(ratio >= 0.9999);
    CHECK(st.resident_ratio >= 0.9999);
    CHECK(st.extent_ratio[0] >= 0.9999);
    if (can_lock) {
        CHECK(st.locked_bytes == kFileBytes);
        CHECK(st.mlock_failures == 0);
    } else {
        std::printf("  [WARN] RLIMIT_MEMLOCK too low to lock 16 MiB; skipping locked_bytes check\n");
    }
    mgr.stop();
    report("test1_mlock", before);
}

// ---------------------------------------------------------------------------
// Test 2: keeper detection via /proc maps + smaps audit
// ---------------------------------------------------------------------------
void test2_keeper() {
    const int before = g_failures;
    std::printf("--- Test 2: keeper detection (smaps audit) ---\n");

    int pipefd[2];
    if (::pipe(pipefd) != 0) {
        std::perror("[FAIL] pipe");
        ++g_failures;
        report("test2_keeper", before);
        return;
    }

    const pid_t pid = ::fork();
    if (pid < 0) {
        std::perror("[FAIL] fork");
        (void)::close(pipefd[0]);
        (void)::close(pipefd[1]);
        ++g_failures;
        report("test2_keeper", before);
        return;
    }

    if (pid == 0) {
        // Child: map the table read-only shared and mlock it, then park forever.
        (void)::close(pipefd[0]);
        const int fd = ::open(g_tmp_path.c_str(), O_RDONLY);
        if (fd < 0) ::_exit(2);
        void* addr = ::mmap(nullptr, static_cast<size_t>(kFileBytes), PROT_READ, MAP_SHARED, fd, 0);
        if (addr == MAP_FAILED) ::_exit(3);
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
        // GCC/LLVM sanitizer_common's weak mlock() interceptor returns 0 without locking pages;
        // issue the syscall directly so kernel VmFlags:lo and smaps auditing stay genuinely verified.
        if (::syscall(SYS_mlock, addr, static_cast<size_t>(kFileBytes)) != 0) ::_exit(4);
#else
        if (::mlock(addr, static_cast<size_t>(kFileBytes)) != 0) ::_exit(4);
#endif
        volatile char touch = static_cast<const char*>(addr)[0];
        (void)touch;
        const char sig = 'K';
        if (::write(pipefd[1], &sig, 1) != 1) ::_exit(5);
        (void)::close(pipefd[1]);
        for (;;) ::pause();
    }

    (void)::close(pipefd[1]);
    char sig = 0;
    const ssize_t n = ::read(pipefd[0], &sig, 1);
    (void)::close(pipefd[0]);

    if (n != 1 || sig != 'K') {
        int status = 0;
        (void)::waitpid(pid, &status, 0);
        if (WIFEXITED(status) && WEXITSTATUS(status) == 4) {
            std::printf(
                "  [WARN] keeper child could not mlock 16 MiB (RLIMIT_MEMLOCK too low); "
                "skipping keeper audit assertions\n");
            report("test2_keeper", before);
            return;
        }
        std::fprintf(stderr, "[FAIL] keeper child did not signal (n=%zd status=%d)\n", n, status);
        ++g_failures;
        report("test2_keeper", before);
        return;
    }

    const uint64_t reused = HostTableResidency::audit_reused_locked_bytes(g_extents);
    std::printf("  audit_reused_locked_bytes = %llu (expected >= %llu)\n",
                static_cast<unsigned long long>(reused),
                static_cast<unsigned long long>(kFileBytes));
    CHECK(reused >= kFileBytes);

    HostTableResidencyConfig cfg;
    cfg.mode = ResidencyMode::kPrewarm;
    cfg.allow_smaps_reuse = true;
    cfg.check_interval_sec = 30.0;
    cfg.prewarm_threads = 4;

    HostTableResidency mgr;
    std::string err;
    const bool ok = mgr.start(g_extents, cfg, &err);
    CHECK(ok);
    if (ok) {
        const HostTableResidencyStats st = mgr.stats();
        std::printf("  keeper_detected=%d reused=%llu locked=%llu prewarmed=%llu\n",
                    int(st.keeper_detected),
                    static_cast<unsigned long long>(st.reused_locked_bytes),
                    static_cast<unsigned long long>(st.locked_bytes),
                    static_cast<unsigned long long>(st.prewarmed_bytes));
        CHECK(st.keeper_detected);
        CHECK(st.reused_locked_bytes >= kFileBytes);
        CHECK(st.locked_bytes >= kFileBytes);
        CHECK(st.prewarmed_bytes == 0);  // keeper reuse must skip the duplicate prewarm
        mgr.stop();
    } else {
        std::fprintf(stderr, "  start() failed: %s\n", err.c_str());
    }

    (void)::kill(pid, SIGKILL);
    (void)::waitpid(pid, nullptr, 0);

    report("test2_keeper", before);
}

// ---------------------------------------------------------------------------
// Test 3: kPrewarm watchdog auto-rewarm after page-cache eviction
// ---------------------------------------------------------------------------
void test3_prewarm_rewarm() {
    const int before = g_failures;
    std::printf("--- Test 3: kPrewarm watchdog auto-rewarm ---\n");

    HostTableResidencyConfig cfg;
    cfg.mode = ResidencyMode::kPrewarm;
    cfg.allow_smaps_reuse = false;
    cfg.check_interval_sec = 0.2;
    cfg.rewarm_cooldown_sec = 0.5;
    cfg.min_residency = 0.95;
    cfg.prewarm_threads = 4;

    HostTableResidency mgr;
    std::string err;
    const bool ok = mgr.start(g_extents, cfg, &err);
    CHECK(ok);
    if (!ok) {
        std::fprintf(stderr, "  start() failed: %s\n", err.c_str());
        report("test3_prewarm_rewarm", before);
        return;
    }

    const double r0 = mgr.refresh_residency();
    std::printf("  initial ratio=%.6f\n", r0);
    CHECK(r0 >= 0.99);

    // Evict the page cache for the table file.
    double r1 = r0;
    for (int attempt = 0; attempt < 5; ++attempt) {
        const int fd = ::open(g_tmp_path.c_str(), O_RDONLY);
        if (fd >= 0) {
            (void)::posix_fadvise(fd, 0, static_cast<off_t>(kFileBytes), POSIX_FADV_DONTNEED);
            (void)::close(fd);
        }
        r1 = mgr.refresh_residency();
        if (r1 < 0.95) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::printf("  after evict ratio=%.6f\n", r1);

    if (r1 >= 0.95) {
        std::printf(
            "  [WARN] page-cache eviction ineffective on this kernel; skipping rewarm assertions\n");
        mgr.stop();
        report("test3_prewarm_rewarm", before);
        return;
    }

    bool rewarmed = false;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (std::chrono::steady_clock::now() < deadline) {
        const HostTableResidencyStats st = mgr.stats();
        if (st.rewarm_count >= 1 && st.resident_ratio >= 0.99) {
            rewarmed = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    const HostTableResidencyStats st = mgr.stats();
    std::printf("  rewarm_count=%llu resident_ratio=%.6f prewarmed=%llu\n",
                static_cast<unsigned long long>(st.rewarm_count), st.resident_ratio,
                static_cast<unsigned long long>(st.prewarmed_bytes));
    CHECK(rewarmed);
    CHECK(st.rewarm_count >= 1);
    CHECK(st.resident_ratio >= 0.99);
    CHECK(st.prewarmed_bytes >= kFileBytes);

    mgr.stop();
    report("test3_prewarm_rewarm", before);
}

// ---------------------------------------------------------------------------
// Test 4: kMlockStrict fails closed on insufficient RAM
// ---------------------------------------------------------------------------
void test4_strict_insufficient_ram() {
    const int before = g_failures;
    std::printf("--- Test 4: kMlockStrict fails closed on insufficient RAM ---\n");

    HostTableResidencyConfig cfg;
    cfg.mode = ResidencyMode::kMlockStrict;
    cfg.override_available_bytes = 1024;  // absurdly tiny
    cfg.allow_smaps_reuse = false;
    cfg.check_interval_sec = 30.0;

    HostTableResidency mgr;
    std::string err;
    const bool ok = mgr.start(g_extents, cfg, &err);
    std::printf("  start() -> %s, err='%s'\n", ok ? "true" : "false", err.c_str());
    CHECK(!ok);
    CHECK(!err.empty());
    CHECK(mgr.stats().active_mode == ResidencyMode::kOff);

    report("test4_strict_insufficient_ram", before);
}

// ---------------------------------------------------------------------------
// Test 5: rapid start()/stop() teardown
// ---------------------------------------------------------------------------
void test5_rapid_start_stop() {
    const int before = g_failures;
    std::printf("--- Test 5: rapid start/stop teardown ---\n");

    HostTableResidencyConfig cfg;
    cfg.mode = ResidencyMode::kPrewarm;
    cfg.allow_smaps_reuse = false;
    cfg.check_interval_sec = 0.05;
    cfg.rewarm_cooldown_sec = 0.0;
    cfg.prewarm_threads = 2;

    HostTableResidency mgr;
    for (int i = 0; i < 10; ++i) {
        std::string err;
        const bool ok = mgr.start(g_extents, cfg, &err);
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "  iteration %d start() failed: %s\n", i, err.c_str());
        mgr.stop();
        mgr.stop();  // idempotent
    }

    // Destructor-only teardown (no explicit stop()).
    {
        HostTableResidency m2;
        std::string err;
        CHECK(m2.start(g_extents, cfg, &err));
    }

    // kOff must be a no-op that still succeeds.
    {
        HostTableResidencyConfig off_cfg;
        off_cfg.mode = ResidencyMode::kOff;
        HostTableResidency m3;
        std::string err;
        CHECK(m3.start(g_extents, off_cfg, &err));
        CHECK(m3.stats().active_mode == ResidencyMode::kOff);
        m3.stop();
    }

    report("test5_rapid_start_stop", before);
}

// ---------------------------------------------------------------------------
// Test 6: headroom accounting for reserve_bytes + other_claim_bytes (P1-5)
// ---------------------------------------------------------------------------
void test6_headroom_other_claim() {
    const int before = g_failures;
    std::printf("--- Test 6: headroom accounting (reserve_bytes + other_claim_bytes) ---\n");

    const uint64_t kGiB = 1ull << 30;
    const uint64_t need_new = kFileBytes;  // 16 MiB page-aligned table, smaps reuse disabled
    const bool can_lock = try_raise_memlock_limit(kFileBytes);

    // 6a. avail == need_new + reserve + other_claim (exact boundary) => kAuto resolves to kMlock
    //     and leaves headroom_insufficient clear.
    {
        HostTableResidencyConfig cfg;
        cfg.mode = ResidencyMode::kAuto;
        cfg.allow_smaps_reuse = false;
        cfg.reserve_bytes = 32 * kGiB;
        cfg.other_claim_bytes = 32 * kGiB;
        cfg.override_available_bytes = need_new + cfg.reserve_bytes + cfg.other_claim_bytes;
        cfg.check_interval_sec = 30.0;
        cfg.prewarm_threads = 2;

        HostTableResidency mgr;
        std::string err;
        const bool ok = mgr.start(g_extents, cfg, &err);
        const HostTableResidencyStats st = mgr.stats();
        std::printf(
            "  6a avail=need_new+reserve+other_claim -> ok=%d mode=%s headroom_insufficient=%d "
            "other_claim=%llu\n",
            int(ok), residency_mode_name(st.active_mode), int(st.headroom_insufficient),
            static_cast<unsigned long long>(st.other_claim_bytes));
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "  6a start() failed: %s\n", err.c_str());
        CHECK(st.active_mode == ResidencyMode::kMlock);
        CHECK(!st.headroom_insufficient);
        CHECK(st.other_claim_bytes == cfg.other_claim_bytes);
        mgr.stop();
    }

    // 6b. avail covers need_new + reserve but NOT need_new + reserve + other_claim: models a
    //     203 GiB table + 32 GiB sibling claim + 32 GiB reserve on a 256 GiB host (scaled down to
    //     the 16 MiB test table). kAuto must fall back to kPrewarm and flag headroom_insufficient.
    {
        HostTableResidencyConfig cfg;
        cfg.mode = ResidencyMode::kAuto;
        cfg.allow_smaps_reuse = false;
        cfg.reserve_bytes = 32 * kGiB;
        cfg.other_claim_bytes = 32 * kGiB;
        cfg.override_available_bytes = need_new + cfg.reserve_bytes;  // 32 GiB short of the budget
        cfg.check_interval_sec = 30.0;
        cfg.prewarm_threads = 2;

        HostTableResidency mgr;
        std::string err;
        const bool ok = mgr.start(g_extents, cfg, &err);
        const HostTableResidencyStats st = mgr.stats();
        std::printf(
            "  6b avail=need_new+reserve -> ok=%d mode=%s headroom_insufficient=%d other_claim=%llu\n",
            int(ok), residency_mode_name(st.active_mode), int(st.headroom_insufficient),
            static_cast<unsigned long long>(st.other_claim_bytes));
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "  6b start() failed: %s\n", err.c_str());
        CHECK(st.active_mode == ResidencyMode::kPrewarm);
        CHECK(st.headroom_insufficient);
        CHECK(st.other_claim_bytes == cfg.other_claim_bytes);
        CHECK(st.total_bytes == kFileBytes);
        CHECK(st.mlock_failures == 0);
        mgr.stop();
    }

    // 6c. Overflow safety: other_claim_bytes == UINT64_MAX - 1024 saturates reserved_total to
    //     UINT64_MAX (must not wrap to a small value that would fake sufficient headroom).
    {
        HostTableResidencyConfig cfg;
        cfg.mode = ResidencyMode::kAuto;
        cfg.allow_smaps_reuse = false;
        cfg.reserve_bytes = 32 * kGiB;
        cfg.other_claim_bytes = UINT64_MAX - 1024;
        cfg.override_available_bytes = 256 * kGiB;
        cfg.check_interval_sec = 30.0;
        cfg.prewarm_threads = 2;

        HostTableResidency mgr;
        std::string err;
        const bool ok = mgr.start(g_extents, cfg, &err);
        const HostTableResidencyStats st = mgr.stats();
        std::printf(
            "  6c other_claim=UINT64_MAX-1024 -> ok=%d mode=%s headroom_insufficient=%d "
            "other_claim=%llu\n",
            int(ok), residency_mode_name(st.active_mode), int(st.headroom_insufficient),
            static_cast<unsigned long long>(st.other_claim_bytes));
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "  6c start() failed: %s\n", err.c_str());
        CHECK(st.active_mode == ResidencyMode::kPrewarm);
        CHECK(st.headroom_insufficient);
        CHECK(st.other_claim_bytes == cfg.other_claim_bytes);
        mgr.stop();
    }

    // 6c'. Overflow safety on the second add: reserve_bytes near UINT64_MAX saturates
    //      need_new + reserved_total without wrapping.
    {
        HostTableResidencyConfig cfg;
        cfg.mode = ResidencyMode::kAuto;
        cfg.allow_smaps_reuse = false;
        cfg.reserve_bytes = UINT64_MAX - 64;
        cfg.other_claim_bytes = 0;
        cfg.override_available_bytes = 256 * kGiB;
        cfg.check_interval_sec = 30.0;
        cfg.prewarm_threads = 2;

        HostTableResidency mgr;
        std::string err;
        const bool ok = mgr.start(g_extents, cfg, &err);
        const HostTableResidencyStats st = mgr.stats();
        std::printf(
            "  6c' reserve=UINT64_MAX-64 -> ok=%d mode=%s headroom_insufficient=%d other_claim=%llu\n",
            int(ok), residency_mode_name(st.active_mode), int(st.headroom_insufficient),
            static_cast<unsigned long long>(st.other_claim_bytes));
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "  6c' start() failed: %s\n", err.c_str());
        CHECK(st.active_mode == ResidencyMode::kPrewarm);
        CHECK(st.headroom_insufficient);
        CHECK(st.other_claim_bytes == 0);
        mgr.stop();
    }

    // 6d. Explicit kMlock with a reserve/other-claim shortfall: non-fatal warning only, the
    //     request still starts in kMlock and flags headroom_insufficient.
    {
        HostTableResidencyConfig cfg;
        cfg.mode = ResidencyMode::kMlock;
        cfg.allow_smaps_reuse = false;
        cfg.reserve_bytes = 32 * kGiB;
        cfg.other_claim_bytes = 32 * kGiB;
        cfg.override_available_bytes = need_new + cfg.reserve_bytes;
        cfg.check_interval_sec = 30.0;
        cfg.prewarm_threads = 2;

        HostTableResidency mgr;
        std::string err;
        const bool ok = mgr.start(g_extents, cfg, &err);
        const HostTableResidencyStats st = mgr.stats();
        std::printf(
            "  6d explicit kMlock shortfall -> ok=%d mode=%s headroom_insufficient=%d other_claim=%llu\n",
            int(ok), residency_mode_name(st.active_mode), int(st.headroom_insufficient),
            static_cast<unsigned long long>(st.other_claim_bytes));
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "  6d start() failed: %s\n", err.c_str());
        CHECK(st.active_mode == ResidencyMode::kMlock);
        CHECK(st.headroom_insufficient);
        CHECK(st.other_claim_bytes == cfg.other_claim_bytes);
        mgr.stop();
    }

    // 6e. Explicit kMlockStrict with avail >= need_new but < need_new + reserve + other_claim:
    //     warns, flags headroom_insufficient, and proceeds when mlock() is permitted.
    if (can_lock) {
        HostTableResidencyConfig cfg;
        cfg.mode = ResidencyMode::kMlockStrict;
        cfg.allow_smaps_reuse = false;
        cfg.reserve_bytes = 32 * kGiB;
        cfg.other_claim_bytes = 32 * kGiB;
        cfg.override_available_bytes = need_new + cfg.reserve_bytes;
        cfg.check_interval_sec = 30.0;
        cfg.prewarm_threads = 2;

        HostTableResidency mgr;
        std::string err;
        const bool ok = mgr.start(g_extents, cfg, &err);
        const HostTableResidencyStats st = mgr.stats();
        std::printf(
            "  6e strict reserve shortfall -> ok=%d mode=%s headroom_insufficient=%d other_claim=%llu\n",
            int(ok), residency_mode_name(st.active_mode), int(st.headroom_insufficient),
            static_cast<unsigned long long>(st.other_claim_bytes));
        CHECK(ok);
        if (!ok) std::fprintf(stderr, "  6e start() failed: %s\n", err.c_str());
        CHECK(st.active_mode == ResidencyMode::kMlockStrict);
        CHECK(st.headroom_insufficient);
        CHECK(st.other_claim_bytes == cfg.other_claim_bytes);
        mgr.stop();
    } else {
        std::printf(
            "  [WARN] RLIMIT_MEMLOCK too low for a strict 16 MiB lock; skipping 6e strict assertions\n");
    }

    // 6f. kMlockStrict still fails closed when avail < need_new, even with other_claim_bytes set.
    {
        HostTableResidencyConfig cfg;
        cfg.mode = ResidencyMode::kMlockStrict;
        cfg.allow_smaps_reuse = false;
        cfg.reserve_bytes = 32 * kGiB;
        cfg.other_claim_bytes = 32 * kGiB;
        cfg.override_available_bytes = 1024;  // absurdly tiny
        cfg.check_interval_sec = 30.0;

        HostTableResidency mgr;
        std::string err;
        const bool ok = mgr.start(g_extents, cfg, &err);
        std::printf("  6f strict avail<need_new -> ok=%d err='%s'\n", int(ok), err.c_str());
        CHECK(!ok);
        CHECK(!err.empty());
        CHECK(mgr.stats().active_mode == ResidencyMode::kOff);
    }

    // 6g. Regression guard: with other_claim_bytes == 0 the PR3 threshold is unchanged --
    //     avail == need_new + reserve_bytes still resolves to kMlock with no warning.
    {
        HostTableResidencyConfig cfg;
        cfg.mode = ResidencyMode::kAuto;
        cfg.allow_smaps_reuse = false;
        cfg.reserve_bytes = 32 * kGiB;
        cfg.other_claim_bytes = 0;
        cfg.override_available_bytes = need_new + cfg.reserve_bytes;
        cfg.check_interval_sec = 30.0;

        HostTableResidency mgr;
        std::string err;
        const bool ok = mgr.start(g_extents, cfg, &err);
        const auto st = mgr.stats();
        std::printf("  6g auto other_claim=0 exact -> ok=%d mode=%s insufficient=%d\n",
                    int(ok), residency_mode_name(st.active_mode), int(st.headroom_insufficient));
        CHECK(ok);
        CHECK(st.active_mode == ResidencyMode::kMlock);
        CHECK(st.other_claim_bytes == 0);
        CHECK(!st.headroom_insufficient);
        mgr.stop();
    }

    report("test6_headroom_other_claim", before);
}

// ---------------------------------------------------------------------------
// Test 7: MADV_DONTFORK excludes forked workers & deferred start_watchdog()
// ---------------------------------------------------------------------------
void test7_dontfork_and_deferred_watchdog() {
    const int before = g_failures;
    std::printf("--- Test 7: MADV_DONTFORK and deferred start_watchdog() ---\n");

    HostTableResidencyConfig cfg;
    cfg.mode = ResidencyMode::kPrewarm;
    cfg.start_watchdog_on_start = false;
    cfg.allow_smaps_reuse = false;
    cfg.check_interval_sec = 0.2;
    cfg.rewarm_cooldown_sec = 0.5;
    cfg.min_residency = 0.95;
    cfg.prewarm_threads = 4;

    HostTableResidency mgr;
    std::string err;
    const bool ok = mgr.start(g_extents, cfg, &err);
    CHECK(ok);
    if (!ok) {
        std::fprintf(stderr, "  start() failed: %s\n", err.c_str());
        report("test7_dontfork_and_deferred_watchdog", before);
        return;
    }

    const double r0 = mgr.refresh_residency();
    std::printf("  initial ratio=%.6f\n", r0);
    CHECK(r0 >= 0.99);

#ifdef MADV_DONTFORK
    const pid_t pid = ::fork();
    CHECK(pid >= 0);
    if (pid == 0) {
        FILE* f = std::fopen("/proc/self/maps", "r");
        if (f == nullptr) ::_exit(2);
        bool found = false;
        char line[1024];
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            if (std::strstr(line, g_tmp_path.c_str()) != nullptr) {
                found = true;
                break;
            }
        }
        std::fclose(f);
        ::_exit(found ? 3 : 0);
    }
    if (pid > 0) {
        int st = 0;
        while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
        std::printf("  child /proc/self/maps check rc=%d (0=not inherited)\n", rc);
        CHECK(rc == 0);
    }
#else
    std::printf("  [WARN] MADV_DONTFORK unavailable; skipping fork-inheritance check\n");
#endif

    // Verify start_watchdog() is idempotent and arms the watchdog cleanly after fork.
    mgr.start_watchdog();
    mgr.start_watchdog();

    double r1 = r0;
    for (int attempt = 0; attempt < 5; ++attempt) {
        const int fd = ::open(g_tmp_path.c_str(), O_RDONLY);
        if (fd >= 0) {
            (void)::posix_fadvise(fd, 0, static_cast<off_t>(kFileBytes), POSIX_FADV_DONTNEED);
            (void)::close(fd);
        }
        r1 = mgr.refresh_residency();
        if (r1 < 0.95) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    std::printf("  after evict ratio=%.6f\n", r1);
    if (r1 < 0.95) {
        bool rewarmed = false;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (std::chrono::steady_clock::now() < deadline) {
            const HostTableResidencyStats st = mgr.stats();
            if (st.rewarm_count >= 1 && st.resident_ratio >= 0.99) {
                rewarmed = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        const HostTableResidencyStats st = mgr.stats();
        std::printf("  deferred watchdog rewarm_count=%llu resident_ratio=%.6f\n",
                    static_cast<unsigned long long>(st.rewarm_count), st.resident_ratio);
        CHECK(rewarmed);
        CHECK(st.rewarm_count >= 1);
        CHECK(st.resident_ratio >= 0.99);
    } else {
        std::printf(
            "  [WARN] page-cache eviction ineffective on this kernel; skipping deferred rewarm assertions\n");
    }

    mgr.stop();
    mgr.stop();
    report("test7_dontfork_and_deferred_watchdog", before);
}

}  // namespace

int main() {
    std::printf("=== L0 host_table_residency unit tests ===\n");
    std::printf("page_size=%ld available_ram=%llu\n", ::sysconf(_SC_PAGESIZE),
                static_cast<unsigned long long>(HostTableResidency::query_available_ram_bytes()));

    make_temp_file();
    std::atexit(cleanup_temp_file);

    test0_mode_names();
    test1_mlock();
    test2_keeper();
    test3_prewarm_rewarm();
    test4_strict_insufficient_ram();
    test5_rapid_start_stop();
    test6_headroom_other_claim();
    test7_dontfork_and_deferred_watchdog();

    cleanup_temp_file();

    if (g_failures == 0) {
        std::printf("\n[PASS] all host_table_residency L0 tests passed\n");
        return 0;
    }
    std::printf("\n[FAIL] %d check(s) failed\n", g_failures);
    return 1;
}
