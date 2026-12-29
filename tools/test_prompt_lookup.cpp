// L0 CPU unit test for W4.8 E6a-1 Pure Host RAM Super-PromptLookup:
//   - Static Host RAM geometry (36.024 MiB exact, +0 B HBM, +0 B code_pool)
//   - Exact multi-tenant isolation matrix (anon default bucket, Authorization, X-G2M-Tenant, body["user"],
//     Fail-Closed tenant_key==0, anon<->auth zero cross-talk, segment boundary non-bleeding)
//   - 1800s TTL expiry & background zero-erasure
//   - Bounded SPSC drop-on-full non-blocking queue (cap=64)
//   - Multi-threaded SPSC writer + concurrent lock-free readers stress & latency sanity
#include "g2m/prompt_lookup.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
        std::printf("[PASS] %s\n", msg);
    } else {
        ++g_fail;
        std::printf("[FAIL] %s\n", msg);
    }
}

std::vector<int32_t> make_seq(int32_t base, size_t n) {
    std::vector<int32_t> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = base + int32_t(i);
    return out;
}

void test_geometry_and_tenant_keys() {
    using Pool = g2m::SuperPromptLookupPool;
    check(Pool::kCorpusCap == 4u * 1024u * 1024u, "geometry: kCorpusCap == 4M tokens");
    check(Pool::kHeadSize == 1u * 1024u * 1024u, "geometry: kHeadSize == 1M buckets");
    check(Pool::kNumSegs == 1024u, "geometry: kNumSegs == 1024 segments (4096 tok/seg)");
    check(sizeof(Pool::SegMeta) == 24u, "geometry: sizeof(SegMeta) == 24 B");
    check(Pool::static_memory_bytes() == 37773312u, "geometry: static Host RAM == 37,773,312 B (36.024 MiB)");
    check(Pool::kQueueCap == 64u, "geometry: bounded SPSC queue cap == 64");
    check(Pool::kDefaultTtlNs == 1800ULL * 1000000000ULL, "geometry: default TTL == 1800s (30 min)");

    const uint64_t k_anon = g2m::compute_super_lookup_tenant_key("", "", "");
    check(k_anon == g2m::kDefaultLocalTenantKey && k_anon != 0ULL,
          "tenant_key: all-empty -> kDefaultLocalTenantKey (non-zero)");

    const uint64_t k_auth_a = g2m::compute_super_lookup_tenant_key("Bearer sk-alpha", "", "");
    const uint64_t k_auth_b = g2m::compute_super_lookup_tenant_key("Bearer sk-beta", "", "");
    const uint64_t k_ten_a = g2m::compute_super_lookup_tenant_key("", "team-a", "");
    const uint64_t k_ten_b = g2m::compute_super_lookup_tenant_key("", "team-b", "");
    const uint64_t k_usr_a = g2m::compute_super_lookup_tenant_key("", "", "alice");
    const uint64_t k_usr_b = g2m::compute_super_lookup_tenant_key("", "", "bob");
    const uint64_t k_combo = g2m::compute_super_lookup_tenant_key("Bearer sk-alpha", "team-a", "alice");

    check(k_auth_a != 0ULL && k_auth_a != k_anon, "tenant_key: Authorization isolated from default bucket");
    check(k_ten_a != 0ULL && k_ten_a != k_anon, "tenant_key: X-G2M-Tenant isolated from default bucket");
    check(k_usr_a != 0ULL && k_usr_a != k_anon, "tenant_key: body.user isolated from default bucket");
    check(k_auth_a != k_auth_b, "tenant_key: distinct Authorization headers differ");
    check(k_ten_a != k_ten_b, "tenant_key: distinct X-G2M-Tenant headers differ");
    check(k_usr_a != k_usr_b, "tenant_key: distinct body.user values differ");
    check(k_combo != k_auth_a && k_combo != k_ten_a && k_combo != k_usr_a && k_combo != k_anon,
          "tenant_key: combined (auth, tenant, user) distinct from subsets & anon");

    // Delimiter & field-position collision checks
    const uint64_t d1 = g2m::compute_super_lookup_tenant_key("ab", "c", "");
    const uint64_t d2 = g2m::compute_super_lookup_tenant_key("a", "bc", "");
    const uint64_t d3 = g2m::compute_super_lookup_tenant_key("abc", "", "");
    const uint64_t d4 = g2m::compute_super_lookup_tenant_key("", "abc", "");
    const uint64_t d5 = g2m::compute_super_lookup_tenant_key("", "", "abc");
    check(d1 != d2 && d1 != d3 && d2 != d3 && d3 != d4 && d4 != d5 && d3 != d5,
          "tenant_key: zero delimiter/field-position collision");
    check(g2m::compute_super_lookup_tenant_key("Bearer sk-alpha", "team-a", "alice") == k_combo,
          "tenant_key: deterministic across repeated calls");
}

void test_isolation_matrix_and_boundaries() {
    g2m::SuperPromptLookupPool pool;
    pool.init_sync_for_test();

    const uint64_t t0 = 1000000000000ULL;
    const uint64_t k_anon = g2m::compute_super_lookup_tenant_key("", "", "");
    const uint64_t k_auth_a = g2m::compute_super_lookup_tenant_key("Bearer sk-alpha", "", "");
    const uint64_t k_auth_b = g2m::compute_super_lookup_tenant_key("Bearer sk-beta", "", "");
    const uint64_t k_ten_1 = g2m::compute_super_lookup_tenant_key("", "tenant-1", "");
    const uint64_t k_ten_2 = g2m::compute_super_lookup_tenant_key("", "tenant-2", "");
    const uint64_t k_usr_1 = g2m::compute_super_lookup_tenant_key("", "", "alice");
    const uint64_t k_usr_2 = g2m::compute_super_lookup_tenant_key("", "", "bob");

    const auto seq_anon = make_seq(1000, 64);
    const auto seq_auth_a = make_seq(2000, 64);
    const auto seq_ten_1 = make_seq(3000, 64);
    const auto seq_usr_1 = make_seq(4000, 64);

    // Fail-closed: tenant_key == 0 must be rejected
    check(!pool.enqueue_async(0ULL, 1ULL, seq_anon.data(), seq_anon.size(),
                              g2m::SuperPromptLookupPool::kDefaultTtlNs, t0),
          "fail-closed: enqueue with tenant_key==0 rejected");

    check(pool.enqueue_async(k_anon, 101ULL, seq_anon.data(), seq_anon.size(),
                             g2m::SuperPromptLookupPool::kDefaultTtlNs, t0),
          "enqueue anon session 101");
    check(pool.enqueue_async(k_auth_a, 201ULL, seq_auth_a.data(), seq_auth_a.size(),
                             g2m::SuperPromptLookupPool::kDefaultTtlNs, t0),
          "enqueue auth_a session 201");
    check(pool.enqueue_async(k_ten_1, 301ULL, seq_ten_1.data(), seq_ten_1.size(),
                             g2m::SuperPromptLookupPool::kDefaultTtlNs, t0),
          "enqueue tenant_1 session 301");
    check(pool.enqueue_async(k_usr_1, 401ULL, seq_usr_1.data(), seq_usr_1.size(),
                             g2m::SuperPromptLookupPool::kDefaultTtlNs, t0),
          "enqueue user_alice session 401");
    check(pool.drain_sync_for_test(t0) == 4u, "drain_sync_for_test processed 4 jobs");

    g2m::PromptLookupCandidate cands[4]{};

    // 1. Anon cross-session hit (session 102 reads session 101)
    const int n_anon = pool.try_match_candidates(
        seq_anon.data() + 10, 12, k_anon, 6, 5, cands, 4, /*exclude_session=*/102ULL, t0 + 1000ULL);
    check(n_anon == 1 && cands[0].match_len == 12 && cands[0].draft_len == 5 &&
              cands[0].draft[0] == seq_anon[22] && cands[0].draft[4] == seq_anon[26],
          "anon default bucket shares across sessions with exact 12-gram match & 5-tok continuation");

    // 2. Self-exclusion via session_uid
    const int n_self = pool.try_match_candidates(
        seq_anon.data() + 10, 12, k_anon, 6, 5, cands, 4, /*exclude_session=*/101ULL, t0 + 1000ULL);
    check(n_self == 0, "exclude_session_uid suppresses self-echo");

    // 3. min_match >= 6 enforcement (5-gram must NOT hit even when caller asks min_match=3)
    const int n_5g = pool.try_match_candidates(
        seq_anon.data() + 10, 5, k_anon, 3, 5, cands, 4, 102ULL, t0 + 1000ULL);
    check(n_5g == 0, "min_match>=6 enforced (5-gram returns 0)");

    // 4. Strict Fail-Closed cross-tenant isolation matrix
    check(pool.try_match_candidates(seq_auth_a.data() + 10, 10, k_auth_a, 6, 5, cands, 4, 202ULL, t0 + 1000ULL) == 1,
          "isolation: auth_a hits own tenant");
    check(pool.try_match_candidates(seq_auth_a.data() + 10, 10, k_auth_b, 6, 5, cands, 4, 203ULL, t0 + 1000ULL) == 0,
          "isolation: auth_b cannot read auth_a");
    check(pool.try_match_candidates(seq_auth_a.data() + 10, 10, k_anon, 6, 5, cands, 4, 102ULL, t0 + 1000ULL) == 0,
          "isolation: anon cannot read auth_a");
    check(pool.try_match_candidates(seq_anon.data() + 10, 10, k_auth_a, 6, 5, cands, 4, 202ULL, t0 + 1000ULL) == 0,
          "isolation: auth_a cannot read anon");

    check(pool.try_match_candidates(seq_ten_1.data() + 10, 10, k_ten_1, 6, 5, cands, 4, 302ULL, t0 + 1000ULL) == 1,
          "isolation: X-G2M-Tenant team-1 hits own tenant");
    check(pool.try_match_candidates(seq_ten_1.data() + 10, 10, k_ten_2, 6, 5, cands, 4, 303ULL, t0 + 1000ULL) == 0,
          "isolation: X-G2M-Tenant team-2 cannot read team-1");
    check(pool.try_match_candidates(seq_ten_1.data() + 10, 10, k_anon, 6, 5, cands, 4, 102ULL, t0 + 1000ULL) == 0,
          "isolation: anon cannot read X-G2M-Tenant team-1");
    check(pool.try_match_candidates(seq_anon.data() + 10, 10, k_ten_1, 6, 5, cands, 4, 302ULL, t0 + 1000ULL) == 0,
          "isolation: X-G2M-Tenant team-1 cannot read anon");

    check(pool.try_match_candidates(seq_usr_1.data() + 10, 10, k_usr_1, 6, 5, cands, 4, 402ULL, t0 + 1000ULL) == 1,
          "isolation: body.user alice hits own bucket");
    check(pool.try_match_candidates(seq_usr_1.data() + 10, 10, k_usr_2, 6, 5, cands, 4, 403ULL, t0 + 1000ULL) == 0,
          "isolation: body.user bob cannot read alice");
    check(pool.try_match_candidates(seq_usr_1.data() + 10, 10, k_anon, 6, 5, cands, 4, 102ULL, t0 + 1000ULL) == 0,
          "isolation: anon cannot read body.user alice");
    check(pool.try_match_candidates(seq_anon.data() + 10, 10, k_usr_1, 6, 5, cands, 4, 402ULL, t0 + 1000ULL) == 0,
          "isolation: body.user alice cannot read anon");
    check(pool.try_match_candidates(seq_anon.data() + 10, 10, 0ULL, 6, 5, cands, 4, 0ULL, t0 + 1000ULL) == 0,
          "fail-closed: query with tenant_key==0 returns 0");

    // 5. Segment boundary non-bleeding: query near tail of seq_anon (2 tokens before end)
    //    must clamp continuation strictly to 2 tokens and NEVER read seq_auth_a!
    const int n_tail = pool.try_match_candidates(
        seq_anon.data() + 56, 6, k_anon, 6, 5, cands, 4, 102ULL, t0 + 1000ULL);
    check(n_tail == 1 && cands[0].draft_len == 2 &&
              cands[0].draft[0] == seq_anon[62] && cands[0].draft[1] == seq_anon[63],
          "boundary: continuation clamps at segment tail with zero cross-tenant bleed");
}

void test_ttl_expiry_and_zero_erasure() {
    g2m::SuperPromptLookupPool pool;
    pool.init_sync_for_test();

    const uint64_t t0 = 5000000000000ULL;
    const uint64_t ttl = g2m::SuperPromptLookupPool::kDefaultTtlNs;  // 1800s
    const uint64_t k_usr = g2m::compute_super_lookup_tenant_key("", "", "ttl-user");
    const auto seq = make_seq(9000, 32);

    check(pool.enqueue_async(k_usr, 1ULL, seq.data(), seq.size(), ttl, t0), "ttl: enqueue job");
    check(pool.drain_sync_for_test(t0) == 1u, "ttl: drained 1 job");

    g2m::PromptLookupCandidate cands[2]{};
    // At t0 + 1799s: still valid -> HIT
    const uint64_t t_before = t0 + 1799ULL * 1000000000ULL;
    check(pool.try_match_candidates(seq.data() + 4, 8, k_usr, 6, 5, cands, 2, 2ULL, t_before) == 1,
          "ttl: hits at t0 + 1799s (< 1800s)");

    // At t0 + 1800s: expired -> immediate reader ignore even before sweep!
    const uint64_t t_exp = t0 + 1800ULL * 1000000000ULL;
    check(pool.try_match_candidates(seq.data() + 4, 8, k_usr, 6, 5, cands, 2, 2ULL, t_exp) == 0,
          "ttl: reader ignores expired segment at t0 + 1800s");

    // Background sweep zero-erases expired segment & metadata
    const size_t erased = pool.sweep_expired_for_test(t_exp);
    check(erased == 1u && pool.expired_erased_segs() == 1u, "ttl: background sweep erased 1 expired segment");
    check(pool.debug_seg_tenant(0) == 0ULL, "ttl: expired segment tenant_key cleared to 0");
    bool all_erased = true;
    for (size_t i = 0; i < g2m::SuperPromptLookupPool::kSegTokens; ++i) {
        if (pool.debug_corpus_at(i) != g2m::SuperPromptLookupPool::kEmptyTok) {
            all_erased = false;
            break;
        }
    }
    check(all_erased, "ttl: expired segment corpus_ring zero-erased to kEmptyTok (-1)");
}

void test_bounded_spsc_drop_on_full() {
    g2m::SuperPromptLookupPool pool;
    pool.init_sync_for_test();

    const uint64_t k_anon = g2m::kDefaultLocalTenantKey;
    const auto seq = make_seq(50000, 24);
    int accepted = 0;
    int rejected = 0;
    for (int i = 0; i < 100; ++i) {
        if (pool.enqueue_async(k_anon, uint64_t(i + 1), seq.data(), seq.size())) {
            ++accepted;
        } else {
            ++rejected;
        }
    }
    check(accepted == 64 && rejected == 36, "spsc: cap=64 accepts 64 & drops 36 immediately without blocking");
    check(pool.enqueued_total() == 64u && pool.dropped_enqueues() == 36u,
          "spsc: counters match (enqueued=64, dropped=36)");
    check(pool.drain_sync_for_test() == 64u, "spsc: drained all 64 queued jobs");
    check(pool.enqueue_async(k_anon, 999ULL, seq.data(), seq.size()),
          "spsc: accepts new job cleanly after drain");
}

void test_concurrent_spsc_write_lockfree_read_stress() {
    g2m::SuperPromptLookupPool pool;
    pool.start();

    const uint64_t tenants[4] = {
        g2m::compute_super_lookup_tenant_key("", "", ""),
        g2m::compute_super_lookup_tenant_key("Bearer sk-t1", "", ""),
        g2m::compute_super_lookup_tenant_key("", "x-tenant-2", ""),
        g2m::compute_super_lookup_tenant_key("", "", "user-3"),
    };
    // Disjoint token namespaces per tenant: tenant i exclusively owns [100000*(i+1) .. 100000*(i+1)+99999]
    const int32_t bases[4] = {100000, 200000, 300000, 400000};

    std::atomic<bool> stop_readers{false};
    std::atomic<uint64_t> total_queries{0};
    std::atomic<uint64_t> total_hits{0};
    std::atomic<uint64_t> cross_tenant_leaks{0};
    std::atomic<uint64_t> invalid_tokens{0};
    std::atomic<uint64_t> total_probe_ns{0};

    std::vector<std::thread> readers;
    for (int ti = 0; ti < 4; ++ti) {
        readers.emplace_back([&, ti]() {
            const uint64_t tk = tenants[ti];
            const int32_t lo = bases[ti];
            const int32_t hi = bases[ti] + 99999;
            std::vector<int32_t> q(16);
            g2m::PromptLookupCandidate cands[4]{};
            uint64_t iter = 0;
            while (!stop_readers.load(std::memory_order_relaxed)) {
                const int32_t off = int32_t((iter * 13u) % 5000u);
                for (int k = 0; k < 16; ++k) q[size_t(k)] = lo + off + k;
                const auto t_a = std::chrono::steady_clock::now();
                const int n = pool.try_match_candidates(q.data(), q.size(), tk, 6, 5, cands, 4, /*exclude=*/999999ULL);
                const auto t_b = std::chrono::steady_clock::now();
                total_probe_ns.fetch_add(
                    uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t_b - t_a).count()),
                    std::memory_order_relaxed);
                total_queries.fetch_add(1, std::memory_order_relaxed);
                if (n > 0) {
                    total_hits.fetch_add(1, std::memory_order_relaxed);
                    for (int ci = 0; ci < n; ++ci) {
                        for (int k = 0; k < cands[ci].draft_len; ++k) {
                            const int32_t tok = cands[ci].draft[size_t(k)];
                            if (tok < 0) {
                                invalid_tokens.fetch_add(1, std::memory_order_relaxed);
                            } else if (tok < lo || tok > hi) {
                                cross_tenant_leaks.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                }
                ++iter;
            }
        });
    }

    // Producer enqueues 240 chunks across all 4 tenants including multi-segment 6000-token chunks
    for (int round = 0; round < 60; ++round) {
        for (int ti = 0; ti < 4; ++ti) {
            const size_t len = (round % 10 == 0) ? 6000u : 512u;
            const auto seq = make_seq(bases[ti], len);
            (void)pool.enqueue_async(tenants[ti], uint64_t(round * 10 + ti + 1), seq.data(), seq.size());
        }
        if ((round % 8) == 7) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
    // Let worker finish & readers accumulate verified hits
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    stop_readers.store(true, std::memory_order_relaxed);
    for (auto& th : readers) th.join();
    pool.stop();

    const uint64_t qn = total_queries.load();
    const uint64_t hn = total_hits.load();
    const double avg_us = (qn > 0) ? (double(total_probe_ns.load()) / (1000.0 * double(qn))) : 0.0;
    std::printf("[INFO] stress: queries=%llu hits=%llu avg_probe=%.2f us leaks=%llu invalid=%llu\n",
                (unsigned long long)qn, (unsigned long long)hn, avg_us,
                (unsigned long long)cross_tenant_leaks.load(),
                (unsigned long long)invalid_tokens.load());
    check(cross_tenant_leaks.load() == 0ULL, "stress: 0 cross-tenant leaks across 4 concurrent reader threads");
    check(invalid_tokens.load() == 0ULL, "stress: 0 invalid/negative token reads during concurrent writes");
    check(hn > 0ULL, "stress: lock-free readers observed live cross-session hits");
    check(avg_us < 100.0, "stress: lock-free try_match_candidates latency well within bound");
}

}  // namespace

int main() {
    test_geometry_and_tenant_keys();
    test_isolation_matrix_and_boundaries();
    test_ttl_expiry_and_zero_erasure();
    test_bounded_spsc_drop_on_full();
    test_concurrent_spsc_write_lockfree_read_stress();
    std::printf("test_prompt_lookup summary: pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
