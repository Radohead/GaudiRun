// SPDX-License-Identifier: Apache-2.0
// L0 pure-CPU unit test for Layer-2 VisionMetaCache & Issue #9 on-demand materialization planner.
// Follows prove-red-then-green across epoch isolation, replay_min_pos, eviction race, singleflight & 128 MiB cap.
#include "g2m/vision_meta_cache.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace g2m;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_fail;
    }
}

std::array<uint8_t, 32> make_sha(uint8_t seed) {
    std::array<uint8_t, 32> s{};
    for (size_t i = 0; i < 32u; ++i) s[i] = uint8_t(seed ^ uint8_t(i * 13u + 7u));
    return s;
}

std::array<uint8_t, 16> make_prefix(uint8_t seed) {
    std::array<uint8_t, 16> p{};
    for (size_t i = 0; i < 16u; ++i) p[i] = uint8_t(seed + i);
    return p;
}

void test_10_turn_16_images_zero_history_encode() {
    VisionMetaCache cache(16ull << 20);
    cache.set_epoch("hpu", make_prefix(1), "bf16");

    std::vector<VisionSpanRange> spans;
    int32_t cursor = 128;
    for (int i = 0; i < 16; ++i) {
        auto sha = make_sha(uint8_t(i + 1));
        auto k = cache.make_key(sha.data(), 1024, 0);
        VisionMetaEntry ent;
        ent.n_tokens = 256;
        ent.n_llm_h = 16;
        ent.n_llm_w = 15;
        ent.span_sha256 = make_sha(uint8_t(i + 101));
        cache.insert(k, ent);
        check(estimate_vision_meta_entry_bytes(ent) == 128u, "image meta entry footprint == 128 B");

        VisionSpanRange sr;
        sr.start_pos = cursor;
        sr.n_tokens = 256;
        sr.materialized = false;  // history images NOT materialized yet
        sr.raw_available = true;
        sr.raw_bytes = 2ull << 20;
        sr.span_sha256 = ent.span_sha256;
        spans.push_back(sr);
        cursor += 320;  // interleaved text tokens
    }

    // Turn 10: history 15 images fully covered by prefix cache (eff_hit_pos == replay_min_pos == spans[15].start_pos).
    const int32_t hit = spans[15].start_pos;
    auto p1 = plan_vision_materialization(spans, hit, hit, 0u, 2ull << 20, 0, false);
    check(p1.action == VisionMaterializeAction::MaterializeTail, "Turn 10 triggers MaterializeTail");
    check(p1.materialize_indices.size() == 1u && p1.materialize_indices[0] == 15u,
          "Turn 10 encodes ONLY image 15 (0 history re-encodes)");
    check(p1.rpc_span_indices.size() == 1u && p1.rpc_span_indices[0] == 15u,
          "Turn 10 sends ONLY image 15 in worker RPC");

    // Once image 15 is already materialized / prefix hit past all images: 0 encodes!
    auto p0 = plan_vision_materialization(spans, cursor, cursor, 0u, 0u, 0, false);
    check(p0.action == VisionMaterializeAction::SkipAllCached && p0.materialize_indices.empty() &&
              p0.rpc_span_indices.empty() && p0.release_deferred_raw,
          "Full prefix hit skips all encoding and releases deferred raw bytes");
}

void test_70_history_images_bypass_64_limit() {
    std::vector<VisionSpanRange> spans;
    int32_t cur = 64;
    for (int i = 0; i < 72; ++i) {
        VisionSpanRange sr;
        sr.start_pos = cur;
        sr.n_tokens = 128;
        sr.materialized = false;
        sr.raw_available = true;
        sr.raw_bytes = 512ull << 10;
        spans.push_back(sr);
        cur += 160;
    }
    const int32_t hit = spans[70].start_pos;
    auto p = plan_vision_materialization(spans, hit, hit, 0u, 1ull << 20, 0, false);
    check(p.action == VisionMaterializeAction::MaterializeTail, "70 history + 2 new allowed");
    check(p.materialize_indices.size() == 2u && p.materialize_indices[0] == 70u && p.materialize_indices[1] == 71u,
          "70 history images require only tail 2 encodes");
    check(p.rpc_span_indices.size() == 2u && p.rpc_span_indices.size() <= 64u,
          "70 history images produce only 2 worker RPC spans (bypasses old 64 cap)");
}

void test_replay_min_pos_and_eviction_retry() {
    std::vector<VisionSpanRange> spans(3);
    spans[0] = {100, 100, false, true, 1024, {}};
    spans[1] = {300, 100, false, true, 1024, {}};
    spans[2] = {500, 100, false, true, 1024, {}};

    // RED-CHECK: eff_hit_pos=450 alone would skip span 1, but interior checkpoint replay_min_pos=320 MUST include span 1!
    auto p_rep = plan_vision_materialization(spans, /*eff_hit_pos=*/450, /*replay_min_pos=*/320, 0u, 2048u, 0, false);
    check(p_rep.need_lo == 320, "RED-CHECK: need_lo = min(eff_hit_pos=450, replay_min_pos=320) == 320");
    check(p_rep.materialize_indices.size() == 2u && p_rep.materialize_indices[0] == 1u && p_rep.materialize_indices[1] == 2u,
          "RED-CHECK: interior replay forces materialization of span 1 and span 2");

    // Eviction race: span 1 evicted and raw_bytes already dropped -> RebuildFullSaltMismatch up to max_retries=2.
    spans[1].raw_available = false;
    auto p_ev0 = plan_vision_materialization(spans, 450, 320, 0u, 0u, 0, false);
    check(p_ev0.need_eviction_rematerialize && p_ev0.action == VisionMaterializeAction::RebuildFullSaltMismatch,
          "eviction race retry 0 triggers rematerialize");
    auto p_ev2 = plan_vision_materialization(spans, 450, 320, 0u, 0u, 2, false);
    check(p_ev2.need_eviction_rematerialize && p_ev2.action == VisionMaterializeAction::FailClosedRetryExhausted,
          "RED-CHECK: eviction race retry==max_retries(2) fails closed");

    // Salt mismatch fail-closed
    auto p_sm0 = plan_vision_materialization(spans, 600, 600, 0u, 0u, 0, true);
    check(p_sm0.action == VisionMaterializeAction::RebuildFullSaltMismatch && p_sm0.materialize_indices.size() == 3u,
          "salt mismatch retry 0 rebuilds all spans");
    auto p_sm2 = plan_vision_materialization(spans, 600, 600, 0u, 0u, 2, true);
    check(p_sm2.action == VisionMaterializeAction::FailClosedRetryExhausted,
          "RED-CHECK: salt mismatch retry==2 fails closed");
}

void test_epoch_collision_and_salt_invalidation() {
    VisionMetaCache cache(16ull << 20);
    check(cache.set_epoch("hpu", make_prefix(1), "bf16"), "initial epoch rotates to 1");
    check(!cache.set_epoch("hpu", make_prefix(1), "bf16"), "same epoch does not rotate");

    auto s1 = make_sha(10);
    auto s2 = make_sha(20);  // different image, could be same pixel dimensions
    auto k1_1024 = cache.make_key(s1.data(), 1024, 0);
    auto k1_512 = cache.make_key(s1.data(), 512, 0);
    auto k2_1024 = cache.make_key(s2.data(), 1024, 0);

    VisionMetaEntry e1{100, 10, 9, make_sha(50), 0, {}};
    VisionMetaEntry e2{200, 14, 13, make_sha(60), 0, {}};
    cache.insert(k1_1024, e1);
    cache.insert(k2_1024, e2);

    VisionMetaEntry out;
    check(cache.lookup(k1_1024, out) && out.span_sha256 == e1.span_sha256, "lookup img1@1024 hit");
    check(cache.lookup(k2_1024, out) && out.span_sha256 == e2.span_sha256, "same-size diff-image 0 collision");
    check(!cache.lookup(k1_512, out), "RED-CHECK: different max_n_token misses");

    // Salt mismatch invalidates poisoned entry
    check(!cache.verify_or_invalidate_salt(k1_1024, make_sha(99)), "RED-CHECK: salt mismatch rejected");
    check(cache.salt_mismatches() == 1u && !cache.lookup(k1_1024, out), "salt mismatch evicted entry");

    // Epoch rotation invalidates all prior entries (backend switch / bundle change / dtype change)
    check(cache.set_epoch("sidecar", make_prefix(1), "fp32"), "backend+dtype switch rotates epoch");
    check(cache.entry_count() == 0u && !cache.lookup(k2_1024, out), "RED-CHECK: stale epoch key rejected");

    // Video multi-frame metadata alignment
    auto vsha = make_sha(77);
    auto vk = cache.make_key(vsha.data(), make_video_meta_bucket(10, 4096), 1);
    VisionMetaEntry ve;
    ve.n_tokens = 500;
    ve.frames.push_back({1, 0.0, "[Frame 01 | t=00:00.0]", false, 250, make_sha(78)});
    ve.frames.push_back({2, 5.0, "[Frame 02 | t=00:05.0]", true, 250, make_sha(79)});
    cache.insert(vk, ve);
    check(cache.lookup(vk, out) && out.frames.size() == 2u && out.frames[1].is_scene_cut &&
              out.frames[1].label == "[Frame 02 | t=00:05.0]",
          "video multi-frame metadata round-trip");
}

void test_singleflight_and_deferred_cap_and_disable() {
    VisionMetaCache cache(16ull << 20);
    cache.set_epoch("hpu", make_prefix(3), "bf16");
    auto sha = make_sha(42);
    auto key = cache.make_key(sha.data(), 1024, 0);

    std::atomic<int> encode_runs{0};
    std::atomic<int> ready{0};
    std::vector<std::thread> threads;
    std::vector<VisionMetaEncodeResult> results(8);

    for (int t = 0; t < 8; ++t) {
        threads.emplace_back([&, t]() {
            ready.fetch_add(1);
            while (ready.load() < 8) std::this_thread::yield();
            results[size_t(t)] = cache.get_or_encode(key, [&](VisionMetaEntry& e, std::string&, int&) {
                encode_runs.fetch_add(1);
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
                e.n_tokens = 171;
                e.n_llm_h = 12;
                e.n_llm_w = 13;
                e.span_sha256 = make_sha(99);
                return true;
            });
        });
    }
    for (auto& th : threads) th.join();

    check(encode_runs.load() == 1 && cache.encode_calls() == 1u, "Singleflight encoded exactly 1 time across 8 threads");
    check(cache.singleflight_joins() == 7u, "Singleflight joined 7 waiters");
    bool all_ok = true;
    for (const auto& r : results) {
        if (!r.ok || r.entry.n_tokens != 171 || r.entry.span_sha256 != make_sha(99)) all_ok = false;
    }
    check(all_ok, "All 8 singleflight callers received identical metadata");

    // 128 MiB deferred raw byte cap
    VisionDeferredRawBudget budget;
    check(budget.try_acquire(100ull << 20), "budget acquire 100 MiB");
    check(!budget.try_acquire(30ull << 20), "RED-CHECK: budget rejects 100+30 > 128 MiB");
    check(budget.try_acquire(28ull << 20), "budget acquire exact remaining 28 MiB");
    check(!budget.try_acquire(1u), "RED-CHECK: budget rejects 128 MiB + 1 B");
    budget.release(128ull << 20);
    check(budget.used_bytes() == 0u, "budget released cleanly to 0 B");

    std::vector<VisionSpanRange> sp = {{0, 128, false, true, 16ull << 20, {}}};
    auto pcap = plan_vision_materialization(sp, 0, 0, 120ull << 20, 16ull << 20, 0, false);
    check(pcap.action == VisionMaterializeAction::SyncEagerDeferredCapExceeded,
          "RED-CHECK: 120+16 > 128 MiB falls back to SyncEagerDeferredCapExceeded");

    // Rollback disable (max_bytes = 0)
    cache.set_max_bytes(0u);
    VisionMetaEntry tmp;
    check(cache.entry_count() == 0u && !cache.lookup(key, tmp), "max_bytes=0 disables cache cleanly");
}

}  // namespace

int main() {
    test_10_turn_16_images_zero_history_encode();
    test_70_history_images_bypass_64_limit();
    test_replay_min_pos_and_eviction_retry();
    test_epoch_collision_and_salt_invalidation();
    test_singleflight_and_deferred_cap_and_disable();

    if (g_fail) {
        std::fprintf(stderr, "[test_vision_meta_cache] %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("[PASS] test_vision_meta_cache: all Issue #9 checks passed.\n");
    return 0;
}
