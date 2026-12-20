// L0 CPU unit tests for Layer 2 TinyLfuRowCache (anti-scan, Witness, strict '>', fork MAP_SHARED).
#include "g2m/tinylfu_row_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #expr); std::abort(); } } while (0)

namespace {

constexpr uint32_t kRowBytes = 264;

void fill_row(uint8_t* dst, uint32_t rid) {
    std::memset(dst, 0, kRowBytes);
    for (uint32_t i = 0; i < kRowBytes; i += 4) {
        const uint32_t v = rid ^ (i * 2654435761u);
        std::memcpy(dst + i, &v, 4);
    }
}

void verify_row(const uint8_t* src, uint32_t rid, const char* ctx) {
    uint8_t exp[kRowBytes];
    fill_row(exp, rid);
    if (std::memcmp(src, exp, kRowBytes) != 0) {
        std::fprintf(stderr, "[FAIL] %s: row %u payload mismatch!\n", ctx, rid);
        std::abort();
    }
}

void test_witness_blocks_saturated_sketch() {
    g2m::TinyLfuRowCache cache;
    CHECK(cache.init(8ull << 20, kRowBytes, false, /*fill_empty_slots=*/false));
    cache.debug_saturate_sketch();

    std::vector<uint8_t> hits(kRowBytes), fetched(kRowBytes);
    std::vector<g2m::TinyLfuMiss> misses;
    g2m::TinyLfuReq req{73u, 0u, 1u};

    // 1st sight: sketch saturated at 15, but Witness returns repeats=1 < 2 -> MUST cold_skip!
    cache.lookup_batch(&req, 1, hits.data(), misses);
    CHECK(misses.size() == 1);
    CHECK(misses[0].repeats == 1);
    fill_row(fetched.data(), 73u);
    cache.admit_batch(misses.data(), misses.size(), fetched.data(), true);
    CHECK(cache.stats().cold_skips == 1);
    CHECK(cache.stats().admissions == 0);

    // 2nd sight: Witness returns repeats=2 >= 2 -> MUST admit!
    cache.lookup_batch(&req, 1, hits.data(), misses);
    CHECK(misses.size() == 1);
    CHECK(misses[0].repeats == 2);
    cache.admit_batch(misses.data(), misses.size(), fetched.data(), true);
    CHECK(cache.stats().admissions == 1);

    // 3rd sight: MUST hit with exact bytes!
    cache.lookup_batch(&req, 1, hits.data(), misses);
    CHECK(misses.empty());
    verify_row(hits.data(), 73u, "witness_blocks_saturated_sketch");
    std::printf("[PASS] test_witness_blocks_saturated_sketch\n");
}

void test_multiplicity_dedup_admits_hot_skips_cold() {
    g2m::TinyLfuRowCache cache;
    CHECK(cache.init(8ull << 20, kRowBytes, false, /*fill_empty_slots=*/false));
    std::vector<uint8_t> hits(2 * kRowBytes), fetched(2 * kRowBytes);
    std::vector<g2m::TinyLfuMiss> misses;
    g2m::TinyLfuReq reqs[2] = {{1001u, 0u, 1u}, {1002u, 1u, 2u}};
    cache.lookup_batch(reqs, 2, hits.data(), misses);
    CHECK(misses.size() == 2);
    for (size_t i = 0; i < misses.size(); ++i) fill_row(fetched.data() + i * kRowBytes, misses[i].rid);
    cache.admit_batch(misses.data(), misses.size(), fetched.data(), true);

    // 1001 (count=1) skipped; 1002 (count=2) admitted!
    CHECK(cache.stats().cold_skips == 1);
    CHECK(cache.stats().admissions == 1);
    cache.lookup_batch(reqs, 2, hits.data(), misses);
    CHECK(misses.size() == 1 && misses[0].rid == 1001u);
    verify_row(hits.data() + kRowBytes, 1002u, "multiplicity_hot_hit");
    std::printf("[PASS] test_multiplicity_dedup_admits_hot_skips_cold\n");
}

void test_scan_resistance_1m_cold() {
    // 4 MiB cache (~14K rows). Warm 1024 hot rows, then scan 256K unique 1-shot cold rows.
    // Note: use 256K cold rows (>= 20x cache) so test runs fast while verifying >=99% hot survival!
    g2m::TinyLfuRowCache cache;
    CHECK(cache.init(4ull << 20, kRowBytes, false));

    const uint32_t n_hot = 1024;
    std::vector<g2m::TinyLfuReq> hreqs(n_hot);
    std::vector<uint8_t> hbuf(size_t(n_hot) * kRowBytes);
    std::vector<uint8_t> fbuf(size_t(n_hot) * kRowBytes);
    std::vector<g2m::TinyLfuMiss> misses;
    for (uint32_t i = 0; i < n_hot; ++i) hreqs[i] = {i + 1u, i, 3u};
    // Admit hot set (count=3 -> repeats=3, freq=3)
    cache.lookup_batch(hreqs.data(), n_hot, hbuf.data(), misses);
    for (size_t i = 0; i < misses.size(); ++i) fill_row(fbuf.data() + i * kRowBytes, misses[i].rid);
    cache.admit_batch(misses.data(), misses.size(), fbuf.data(), true);
    // Touch hot set 3 more times so freq rises well above 2
    for (int t = 0; t < 3; ++t) cache.lookup_batch(hreqs.data(), n_hot, hbuf.data(), misses);
    CHECK(misses.empty());

    // Now flood with 1,000,000 unique cold 1-shot rows!
    constexpr uint32_t kColdTotal = 1000000;
    constexpr uint32_t kBatch = 4096;
    std::vector<g2m::TinyLfuReq> creqs(kBatch);
    std::vector<uint8_t> cbuf(size_t(kBatch) * kRowBytes);
    std::vector<uint8_t> cfbuf(size_t(kBatch) * kRowBytes);
    for (uint32_t base = 0; base < kColdTotal; base += kBatch) {
        const uint32_t cnt = std::min<uint32_t>(kBatch, kColdTotal - base);
        for (uint32_t i = 0; i < cnt; ++i) creqs[i] = {1000000u + base + i, i, 1u};
        cache.lookup_batch(creqs.data(), cnt, cbuf.data(), misses);
        // No need to fill payload for rejected cold skips, pass cfbuf safely
        cache.admit_batch(misses.data(), misses.size(), cfbuf.data(), true);
    }

    // Check hot set survival!
    cache.lookup_batch(hreqs.data(), n_hot, hbuf.data(), misses);
    const uint32_t survived = n_hot - uint32_t(misses.size());
    const double pct = 100.0 * double(survived) / double(n_hot);
    std::printf("[INFO] 1M cold scan: hot survived %u/%u (%.2f%%), cold_skips=%llu, evictions=%llu\n",
                survived, n_hot, pct,
                static_cast<unsigned long long>(cache.stats().cold_skips),
                static_cast<unsigned long long>(cache.stats().evictions));
    CHECK(survived * 100 >= n_hot * 99);
    for (uint32_t i = 0; i < n_hot; ++i) {
        bool is_miss = false;
        for (const auto& m : misses) if (m.rid == i + 1u) { is_miss = true; break; }
        if (!is_miss) verify_row(hbuf.data() + size_t(i) * kRowBytes, i + 1u, "scan_hot_survival");
    }
    std::printf("[PASS] test_scan_resistance_1m_cold\n");
}

void test_fork_process_shared() {
    g2m::TinyLfuRowCache cache;
    CHECK(cache.init(8ull << 20, kRowBytes, true));

    constexpr int n_procs = 4;
    std::vector<pid_t> pids;
    for (int p = 0; p < n_procs; ++p) {
        const pid_t pid = ::fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            std::vector<std::thread> thrs;
            for (int t = 0; t < 4; ++t) {
                thrs.emplace_back([&, p, t]() {
                    std::vector<g2m::TinyLfuReq> reqs(64);
                    std::vector<uint8_t> hits(64 * kRowBytes);
                    std::vector<uint8_t> fetched(64 * kRowBytes);
                    std::vector<g2m::TinyLfuMiss> misses;
                    for (int round = 0; round < 50; ++round) {
                        for (int i = 0; i < 64; ++i) {
                            const uint32_t rid = uint32_t((round * 7 + p * 3 + t * 5 + i) % 512) + 10u;
                            reqs[size_t(i)] = {rid, uint32_t(i), 2u};
                        }
                        cache.lookup_batch(reqs.data(), 64, hits.data(), misses);
                        for (size_t i = 0; i < 64; ++i) {
                            bool m = false;
                            for (const auto& ms : misses) if (ms.out_idx == i) { m = true; break; }
                            if (!m) verify_row(hits.data() + i * kRowBytes, reqs[i].rid, "fork_shared_hit");
                        }
                        for (size_t i = 0; i < misses.size(); ++i) {
                            fill_row(fetched.data() + i * kRowBytes, misses[i].rid);
                        }
                        cache.admit_batch(misses.data(), misses.size(), fetched.data(), true);
                    }
                });
            }
            for (auto& th : thrs) th.join();
            ::_exit(0);
        }
        pids.push_back(pid);
    }
    for (pid_t pid : pids) {
        int st = 0;
        CHECK(::waitpid(pid, &st, 0) == pid);
        CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    }
    const auto st = cache.stats();
    std::printf("[INFO] fork MAP_SHARED: hits=%llu misses=%llu admits=%llu\n",
                static_cast<unsigned long long>(st.hits),
                static_cast<unsigned long long>(st.misses),
                static_cast<unsigned long long>(st.admissions));
    CHECK(st.hits > 0 && st.admissions > 0);
    std::printf("[PASS] test_fork_process_shared\n");
}

}  // namespace

void test_fill_empty_slots_and_scan_resistance() {
    // 4 MiB cache (~14K rows) with fill_empty_slots=true (default).
    g2m::TinyLfuRowCache cache;
    CHECK(cache.init(4ull << 20, kRowBytes, false, /*fill_empty_slots=*/true));
    CHECK(cache.fill_empty_slots());

    // 1. Seed 512 hot rows (count=3 -> meta=kRefBit, freq>=3).
    const uint32_t n_hot = 512;
    std::vector<g2m::TinyLfuReq> hreqs(n_hot);
    std::vector<uint8_t> hbuf(size_t(n_hot) * kRowBytes);
    std::vector<uint8_t> fbuf(size_t(n_hot) * kRowBytes);
    std::vector<g2m::TinyLfuMiss> misses;
    for (uint32_t i = 0; i < n_hot; ++i) hreqs[i] = {i + 1u, i, 3u};
    cache.lookup_batch(hreqs.data(), n_hot, hbuf.data(), misses);
    for (size_t i = 0; i < misses.size(); ++i) fill_row(fbuf.data() + i * kRowBytes, misses[i].rid);
    cache.admit_batch(misses.data(), misses.size(), fbuf.data(), true);
    for (int t = 0; t < 2; ++t) cache.lookup_batch(hreqs.data(), n_hot, hbuf.data(), misses);
    CHECK(misses.empty());

    // 2. First-sight cold rows fill ALL remaining empty slots immediately (zero cold_skips until full!).
    const uint64_t total_slots = cache.total_slots();
    CHECK(total_slots > n_hot + 1000);
    std::vector<g2m::TinyLfuReq> creqs(1);
    std::vector<uint8_t> cbuf(kRowBytes), cfbuf(kRowBytes);
    creqs[0] = {500001u, 0u, 1u};
    cache.lookup_batch(creqs.data(), 1, cbuf.data(), misses);
    CHECK(misses.size() == 1 && misses[0].repeats == 1);
    fill_row(cfbuf.data(), 500001u);
    cache.admit_batch(misses.data(), 1, cfbuf.data(), true);
    CHECK(cache.stats().cold_skips == 0);
    // Re-lookup MUST hit immediately on 2nd sight!
    cache.lookup_batch(creqs.data(), 1, cbuf.data(), misses);
    CHECK(misses.empty());
    verify_row(cbuf.data(), 500001u, "fill_empty_first_sight_hit");

    // 3. Flood 1,000,000 unique 1-shot cold rows to fill cache and test post-full scan resistance.
    constexpr uint32_t kColdTotal = 1000000;
    constexpr uint32_t kBatch = 4096;
    std::vector<g2m::TinyLfuReq> breqs(kBatch);
    std::vector<uint8_t> bbuf(size_t(kBatch) * kRowBytes);
    std::vector<uint8_t> bfbuf(size_t(kBatch) * kRowBytes);
    for (uint32_t base = 0; base < kColdTotal; base += kBatch) {
        const uint32_t cnt = std::min<uint32_t>(kBatch, kColdTotal - base);
        for (uint32_t i = 0; i < cnt; ++i) breqs[i] = {2000000u + base + i, i, 1u};
        cache.lookup_batch(breqs.data(), cnt, bbuf.data(), misses);
        cache.admit_batch(misses.data(), misses.size(), bfbuf.data(), true);
    }
    const auto st_after_flood = cache.stats();
    CHECK(st_after_flood.used_slots == total_slots);
    CHECK(st_after_flood.cold_skips > kColdTotal - total_slots - 1024);

    // Hot set MUST survive 100%!
    cache.lookup_batch(hreqs.data(), n_hot, hbuf.data(), misses);
    CHECK(misses.empty());
    for (uint32_t i = 0; i < n_hot; ++i) verify_row(hbuf.data() + size_t(i) * kRowBytes, i + 1u, "fill_empty_hot_survival");

    // 4. Warm rows (count=2 -> repeats=2, freq=2) MUST evict freq=1, meta=0 filler slots cleanly!
    const uint64_t ev_before = cache.stats().evictions;
    constexpr uint32_t kWarmNew = 2048;
    std::vector<g2m::TinyLfuReq> wreqs(kWarmNew);
    std::vector<uint8_t> wbuf(size_t(kWarmNew) * kRowBytes);
    std::vector<uint8_t> wfbuf(size_t(kWarmNew) * kRowBytes);
    for (uint32_t i = 0; i < kWarmNew; ++i) wreqs[i] = {9000000u + i, i, 2u};
    cache.lookup_batch(wreqs.data(), kWarmNew, wbuf.data(), misses);
    for (size_t i = 0; i < misses.size(); ++i) fill_row(wfbuf.data() + i * kRowBytes, misses[i].rid);
    cache.admit_batch(misses.data(), misses.size(), wfbuf.data(), true);
    const uint64_t ev_delta = cache.stats().evictions - ev_before;
    std::printf("[INFO] fill_empty_slots: used=%llu/%llu skips=%llu warm_evicted_fillers=%llu/%u\n",
                static_cast<unsigned long long>(st_after_flood.used_slots),
                static_cast<unsigned long long>(total_slots),
                static_cast<unsigned long long>(st_after_flood.cold_skips),
                static_cast<unsigned long long>(ev_delta), kWarmNew);
    CHECK(ev_delta > kWarmNew / 2);
    std::printf("[PASS] test_fill_empty_slots_and_scan_resistance\n");
}

void test_singleflight_4proc_dedup() {
    g2m::TinyLfuRowCache cache;
    CHECK(cache.init(8ull << 20, kRowBytes, /*process_shared=*/true));

    struct Barrier {
        std::atomic<int> arrived{0};
        std::atomic<uint64_t> epoch{0};
        std::atomic<uint64_t> total_claims{0};
        std::atomic<uint64_t> total_waits{0};
        void wait(int n) {
            const uint64_t ep = epoch.load(std::memory_order_acquire);
            if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == n) {
                arrived.store(0, std::memory_order_relaxed);
                epoch.fetch_add(1, std::memory_order_release);
            } else {
                while (epoch.load(std::memory_order_acquire) == ep) {
#if defined(__x86_64__)
                    __asm__ __volatile__("pause" ::: "memory");
#endif
                }
            }
        }
    };
    void* sm = ::mmap(nullptr, sizeof(Barrier), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    CHECK(sm != MAP_FAILED);
    auto* bar = new (sm) Barrier{};

    constexpr int kProcs = 4;
    constexpr uint32_t kRows = 2048;
    std::vector<pid_t> pids;
    for (int p = 0; p < kProcs; ++p) {
        const pid_t pid = ::fork();
        CHECK(pid >= 0);
        if (pid == 0) {
            std::vector<g2m::TinyLfuReq> reqs(kRows);
            for (uint32_t i = 0; i < kRows; ++i) reqs[i] = {100000u + i, i, 1u};
            std::vector<uint8_t> buf(size_t(kRows) * kRowBytes, 0);
            std::vector<g2m::TinyLfuMiss> claims, fallbacks;
            std::vector<g2m::TinyLfuWait> waits;

            bar->wait(kProcs);
            cache.lookup_and_claim_batch(reqs.data(), kRows, buf.data(), claims, waits);
            bar->total_claims.fetch_add(claims.size(), std::memory_order_relaxed);
            bar->total_waits.fetch_add(waits.size(), std::memory_order_relaxed);
            bar->wait(kProcs);

            // Simulate I/O only on claimed rows.
            for (const auto& c : claims) fill_row(buf.data() + size_t(c.out_idx) * kRowBytes, c.rid);
            cache.publish_singleflight_batch(claims.data(), claims.size(), buf.data(), /*packed_fetched=*/false);
            if (!waits.empty()) {
                cache.wait_singleflight_batch(waits.data(), waits.size(), buf.data(), fallbacks, 500);
                if (!fallbacks.empty()) ::_exit(11);
            }
            for (uint32_t i = 0; i < kRows; ++i) verify_row(buf.data() + size_t(i) * kRowBytes, 100000u + i, "sf_4proc");
            cache.admit_batch(claims.data(), claims.size(), buf.data(), /*packed_fetched=*/false);
            ::_exit(0);
        }
        pids.push_back(pid);
    }
    for (pid_t pid : pids) {
        int st = 0;
        CHECK(::waitpid(pid, &st, 0) == pid);
        CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    }
    const auto st = cache.stats();
    const uint64_t tot_claims = bar->total_claims.load();
    const uint64_t tot_waits = bar->total_waits.load();
    ::munmap(sm, sizeof(Barrier));
    std::printf("[INFO] singleflight 4-proc: claims=%llu waits=%llu sf_coalesced=%llu sf_timeouts=%llu\n",
                static_cast<unsigned long long>(tot_claims),
                static_cast<unsigned long long>(tot_waits),
                static_cast<unsigned long long>(st.sf_coalesced),
                static_cast<unsigned long long>(st.sf_timeouts));
    CHECK(tot_claims == kRows);
    CHECK(st.sf_coalesced == uint64_t(kProcs - 1) * kRows);
    CHECK(st.sf_timeouts == 0);
    std::printf("[PASS] test_singleflight_4proc_dedup\n");
}

void test_singleflight_owner_crash_recovery() {
    g2m::TinyLfuRowCache cache;
    CHECK(cache.init(8ull << 20, kRowBytes, /*process_shared=*/true));

    void* sm = ::mmap(nullptr, sizeof(std::atomic<int>), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    CHECK(sm != MAP_FAILED);
    auto* ready = new (sm) std::atomic<int>(0);

    constexpr uint32_t kRows = 64;
    const pid_t child = ::fork();
    CHECK(child >= 0);
    if (child == 0) {
        std::vector<g2m::TinyLfuReq> reqs(kRows);
        for (uint32_t i = 0; i < kRows; ++i) reqs[i] = {777000u + i, i, 1u};
        std::vector<uint8_t> buf(size_t(kRows) * kRowBytes, 0);
        std::vector<g2m::TinyLfuMiss> claims;
        std::vector<g2m::TinyLfuWait> waits;
        cache.lookup_and_claim_batch(reqs.data(), kRows, buf.data(), claims, waits);
        if (claims.size() != kRows) ::_exit(2);
        ready->store(1, std::memory_order_release);
        ::kill(::getpid(), SIGKILL);
        ::_exit(3);
    }
    while (ready->load(std::memory_order_acquire) == 0) ::usleep(1000);
    int cst = 0;
    CHECK(::waitpid(child, &cst, 0) == child);
    CHECK(WIFSIGNALED(cst) && WTERMSIG(cst) == SIGKILL);

    std::vector<g2m::TinyLfuReq> reqs(kRows);
    for (uint32_t i = 0; i < kRows; ++i) reqs[i] = {777000u + i, i, 1u};
    std::vector<uint8_t> buf(size_t(kRows) * kRowBytes, 0);
    std::vector<g2m::TinyLfuMiss> claims, fallbacks;
    std::vector<g2m::TinyLfuWait> waits;
    const auto t0 = std::chrono::steady_clock::now();
    cache.lookup_and_claim_batch(reqs.data(), kRows, buf.data(), claims, waits);
    // Child died >50ms ago -> may be reclaimed immediately as claims, OR waited & timed out cleanly.
    if (!waits.empty()) {
        cache.wait_singleflight_batch(waits.data(), waits.size(), buf.data(), fallbacks, 300);
    }
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[INFO] singleflight crash recovery: claims=%zu waits=%zu fallbacks=%zu timeouts=%llu elapsed=%lldms\n",
                claims.size(), waits.size(), fallbacks.size(),
                static_cast<unsigned long long>(cache.stats().sf_timeouts),
                static_cast<long long>(ms));
    CHECK(ms < 500);
    CHECK(claims.size() + fallbacks.size() == kRows);
    if (!waits.empty()) CHECK(cache.stats().sf_timeouts == waits.size());
    // Release any parent claims and verify a fresh claim works cleanly with zero hang.
    if (!claims.empty()) {
        cache.publish_singleflight_batch(claims.data(), claims.size(), buf.data(), false);
    }
    cache.lookup_and_claim_batch(reqs.data(), kRows, buf.data(), claims, waits);
    CHECK(claims.size() == kRows && waits.empty());
    cache.publish_singleflight_batch(claims.data(), claims.size(), buf.data(), false);
    ::munmap(sm, sizeof(std::atomic<int>));
    std::printf("[PASS] test_singleflight_owner_crash_recovery\n");
}

int main() {
    test_witness_blocks_saturated_sketch();
    test_multiplicity_dedup_admits_hot_skips_cold();
    test_scan_resistance_1m_cold();
    test_fill_empty_slots_and_scan_resistance();
    test_fork_process_shared();
    test_singleflight_4proc_dedup();
    test_singleflight_owner_crash_recovery();
    std::printf("[ALL PASS] test_tinylfu_row_cache\n");
    return 0;
}
