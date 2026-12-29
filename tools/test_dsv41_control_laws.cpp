// SPDX-License-Identifier: Apache-2.0
// Lane B8 pure-CPU L0 & Prove-RED unit tests:
//   1) Phase 3.5 GO select_verify_plan_batch truth table ({20, 24, 48} x {1,2,3,4,6}) + (64,1)/(24,4) blocked
//   2) W7.5 Route 1C HBM symmetric 1:1 paged pool budget math
//   3) W5.5 Pillar 1/2 policy helpers (ep8_dyn_replicas_target 8->6->4, hcmix T<=96, allow_big_slots)
//   4) E7a Length-Aware DP rank selector (legacy parity, short/long isolation, imbalance cap, 15s anti-starvation)
//   5) E7b double-buffered EPLB (48+A+S disjointness, 60 KiB LUT, Mode S1 1..2 L/step trickle, <10 us rollback)
//   6) IdxPageAllocator::frame_gen monotonic bump on init / reset / release_slot

#include "comm/scaleup_arc_protocol.hpp"
#include "g2m/dp_length_aware.hpp"
#include "g2m/dsv41_control_laws.hpp"
#include "g2m/eplb_double_buffer.hpp"
#include "g2m/kv_pages.hpp"
#include "g2m/mme_selector_guards.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::atomic<int> g_checks{0};

void expect_true(bool cond, const char* msg) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void expect_throws(int b, int k, const char* msg) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    bool threw = false;
    try {
        (void)g2m::select_verify_plan_batch(b, k);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) {
        std::fprintf(stderr, "FAIL (expected throw): %s (B=%d, K=%d)\n", msg, b, k);
        std::exit(1);
    }
}

void test_phase35_verify_plan_truth_table() {
    // Supported Phase 3.5 GO cases: {20, 24, 48} x {1, 2, 3, 4, 6}
    struct Case {
        int b, k, expect_plan;  // -1 => must throw
    };
    const Case kTable[] = {
        {20, 1, 4},  {20, 2, 8},  {20, 3, 16}, {20, 4, 16}, {20, 6, -1},
        {24, 1, 4},  {24, 2, 8},  {24, 3, 16}, {24, 4, -1}, {24, 6, -1},
        {48, 1, 8},  {48, 2, 16}, {48, 3, -1}, {48, 4, -1}, {48, 6, -1},
        // Existing baselines & hard bans (Prove-RED)
        {64, 1, -1}, {64, 2, 64}, {64, 3, -1}, {64, 4, -1}, {64, 6, -1},
        {1, 6, 1},   {1, 2, -1},  {16, 6, 16}, {32, 3, 16}, {32, 4, -1},
    };
    for (const auto& c : kTable) {
        if (c.expect_plan < 0) {
            expect_throws(c.b, c.k, "blocked verify bucket must throw");
        } else {
            const int got = g2m::select_verify_plan_batch(c.b, c.k);
            expect_true(got == c.expect_plan, "verify plan bucket mismatch");
        }
    }
    expect_throws(0, 2, "B=0 must throw");
    expect_throws(20, 5, "K=5 must throw");
    expect_throws(20, 0, "K=0 must throw");
    // Prove-RED: confirm explicitly forbidden combos remain blocked
    expect_throws(64, 1, "B=64 K=1 OOB rollback must remain blocked");
    expect_throws(24, 4, "B=24 K=4 NO-GO regression must remain blocked");
}

void test_route1c_pool_budget() {
    constexpr uint64_t GiB = 1ull << 30;
    constexpr uint64_t MiB = 1ull << 20;
    const uint64_t free_4c = 5233ull * MiB;  // ~5.11 GiB free pre-pool on 4c 1M
    const uint64_t pt_4c = 4ull * 17ull * 129ull * 4ull;
    const int f_off = g2m::calc_r1c_paged_pool_frames(free_4c, pt_4c, /*use_route1c=*/false, true);
    const int f_on  = g2m::calc_r1c_paged_pool_frames(free_4c, pt_4c, /*use_route1c=*/true, true);
    expect_true(f_off == 3854, "route1c=0 must preserve single-bank 3855-1 cap");
    expect_true(f_on >= 2000 && f_on <= 2400, "route1c=1 4c 1M must yield ~2260 frames");
    const uint64_t used_on = uint64_t(f_on + 1) * (g2m::KvGeometry::kFrameB + g2m::kR1cFrameB) +
                             g2m::kR1cFrameB + pt_4c;
    expect_true(free_4c - used_on >= 1696ull * MiB, "route1c=1 must preserve >= 1.65 GiB pre-plan floor");
    // Low-HBM Fail-Closed
    expect_true(g2m::calc_r1c_paged_pool_frames(1500ull * MiB, pt_4c, true, true) == 0,
                "route1c=1 low HBM must return 0 frames");
    // Uncapped large free HBM still respects single-bank 3855 cap
    expect_true(g2m::calc_r1c_paged_pool_frames(20ull * GiB, pt_4c, true, false) == 3855,
                "route1c=1 must respect single-bank 3855 ceiling");
    // Constant sanity: 132 B/row = 128 B FP8 + 4 B F32
    expect_true(g2m::kR1cDataB == 1048576ull && g2m::kR1cScaleB == 32768ull &&
                    g2m::kR1cFrameB == 8192ull * 132ull,
                "route1c frame byte constants must match 132 B/row");
}

void test_w55_control_laws() {
    constexpr uint64_t MiB = 1ull << 20;
    const uint64_t one_rep = g2m::ep8_dyn_rep_bytes_per_slot_40l(6144ull, 1536ull, /*use_moe_fp8_143=*/false);
    const uint64_t res = 1932735283ull;  // 1.80 GiB
    expect_true(g2m::ep8_dyn_replicas_target(8ull * one_rep + res, one_rep, -1) == 8, "auto ladder R=8");
    expect_true(g2m::ep8_dyn_replicas_target(7ull * one_rep + res, one_rep, -1) == 6, "auto ladder R=6");
    expect_true(g2m::ep8_dyn_replicas_target(5ull * one_rep + res, one_rep, -1) == 4, "auto ladder R=4");
    expect_true(g2m::ep8_dyn_replicas_target(3ull * one_rep + res, one_rep, -1) == 0, "auto ladder R=0 below 4");
    expect_true(g2m::ep8_dyn_replicas_target(8ull * one_rep + res - MiB, one_rep, -1) == 6,
                "auto ladder drops 8->6 below 1.80 GiB reserve");
    expect_true(g2m::ep8_dyn_replicas_target(12ull * one_rep + res, one_rep, 0) == 0, "explicit 0 disables");
    expect_true(g2m::ep8_dyn_replicas_target(7ull * one_rep + res, one_rep, 6) == 6, "explicit 6 honored");
    expect_true(g2m::ep8_dyn_replicas_target(5ull * one_rep + res, one_rep, 8) == 5, "explicit 8 clamps to free");

    // Pillar 1: !use_tp4_dense && T <= 96 (4c TP4 unchanged!)
    expect_true(g2m::w55_ep8_hcmix_t_allowed(false, 48), "EP8 T=48 allowed");
    expect_true(g2m::w55_ep8_hcmix_t_allowed(false, 96), "EP8 T=96 allowed");
    expect_true(!g2m::w55_ep8_hcmix_t_allowed(false, 128), "EP8 T=128 rejected");
    expect_true(!g2m::w55_ep8_hcmix_t_allowed(true, 48), "TP4-dense unchanged/rejected");
    expect_true(g2m::w55_mme_hcmix_sh13_t_allowed(24) && g2m::w55_mme_hcmix_sh13_t_allowed(48) &&
                    g2m::w55_mme_hcmix_sh13_t_allowed(96) && !g2m::w55_mme_hcmix_sh13_t_allowed(128) &&
                    !g2m::w55_mme_hcmix_sh13_t_allowed(12) && !g2m::w55_mme_hcmix_sh13_t_allowed(6),
                "sh13 T_loc allowed set must be {24, 48, 96}");

    // Pillar 2 / P0-7 / Wave 3A SSOT: allow_big_slots_for_server aligns 100% with worker/engine:
    //   - TP4-Dense DSpark allows <=64 (FB96/FB128)
    //   - Non-TP4-Dense DSpark (DP4/DP8) allows <=32 via 2x16 chunked draft (true C128/C256!) and blocks >32!
    expect_true(g2m::allow_big_slots_for_server(4, "throughput", 64), "4c auto TP4 allows big slots <=64");
    expect_true(g2m::allow_big_slots_for_server(8, "interactive", 64), "8c interactive DP2xTP4 allows big slots <=64");
    expect_true(g2m::allow_big_slots_for_server(8, "throughput", 16), "8c throughput <=16 allowed");
    expect_true(g2m::allow_big_slots_for_server(8, "throughput", 32), "Wave 3A P0-7: 8c throughput DP8 <=32 allowed (true C256)");
    expect_true(g2m::allow_big_slots_for_server(4, "throughput", 32, /*requested_tp_size=*/1),
                "Wave 3A P0-7: 4c DP4xEP4 (--tp-size 1) <=32 allowed (true C128)");
    expect_true(!g2m::allow_big_slots_for_server(8, "throughput", 33), "Wave 3A P0-7: 8c throughput >32 blocked");
    expect_true(!g2m::allow_big_slots_for_server(8, "throughput", 64), "Wave 3A P0-7: 8c throughput 64 blocked");
}

void test_p0_7_big_slots_ssot_truth_table() {
    const int worlds[] = {1, 4, 8};
    const char* profiles[] = {"interactive", "throughput"};
    const int tps[] = {0, 1, 4};
    const int slots_list[] = {1, 16, 17, 32, 33, 64, 65};
    for (int w : worlds) {
        for (const char* prof : profiles) {
            for (int tp : tps) {
                for (int dspark = 0; dspark <= 1; ++dspark) {
                    for (int dfly2 = 0; dfly2 <= 1; ++dfly2) {
                        const bool tp4_dense = g2m::resolve_server_use_tp4_dense(w, prof, tp, dfly2 != 0);
                        for (int sl : slots_list) {
                            const bool fe = g2m::allow_big_slots_for_server(w, prof, sl, tp, dspark != 0, dfly2 != 0);
                            const bool wk = g2m::allow_big_slots_for_engine(dspark != 0, tp4_dense, dfly2 != 0, sl);
                            expect_true(fe == wk, "P0-7 SSOT: frontend and worker big-slots gate must agree 100%");
                            if (sl <= 16) {
                                expect_true(fe, "P0-7 SSOT: max_slots <= 16 always allowed");
                            } else if (dspark == 0 || dfly2 != 0) {
                                expect_true(!fe, "P0-7 SSOT: non-dspark or dfly2 must reject max_slots > 16");
                            } else if (!tp4_dense) {
                                expect_true(fe == (sl <= 32), "Wave 3A P0-7 SSOT: !use_tp4_dense_ allows <=32 and rejects >32");
                            } else {
                                expect_true(fe == (sl <= 64), "Wave 3A P0-7 SSOT: use_tp4_dense_ allows <=64 and rejects >64");
                            }
                        }
                    }
                }
            }
        }
    }
}

void test_wave3a_comm_rs_fp32_ssot() {
    // Exhaustive truth table for orthogonal --comm-rs-fp32 0|1 SSOT (G2-BUG-57 decoupling):
    //   - Invalid requested_comm_rs_fp32 (outside {-1, 0, 1}) fails closed
    //   - Conflicting explicit --comm-rs-fp32 0 with legacy --hcl-fp32 fails closed
    //   - keep_pf_1cat_moe is 100% orthogonal to comm_rs_fp32 (NEVER disabled by FP32 RS!)
    const int reqs[] = {-2, -1, 0, 1, 2};
    const int worlds[] = {1, 4, 8};
    for (int req : reqs) {
        for (int leg = 0; leg <= 1; ++leg) {
            for (int tp4 = 0; tp4 <= 1; ++tp4) {
                for (int w : worlds) {
                    for (int onecat = 0; onecat <= 1; ++onecat) {
                        g2m::CommRsFp32Input in{};
                        in.requested_comm_rs_fp32 = req;
                        in.legacy_hcl_fp32 = (leg != 0);
                        in.use_tp4_dense = (tp4 != 0);
                        in.world_size = w;
                        in.use_pf_1cat_moe = (onecat != 0);
                        const auto d = g2m::resolve_comm_rs_fp32_policy(in);
                        if (req < -1 || req > 1) {
                            expect_true(!d.valid && !d.comm_rs_fp32 && !d.conflict,
                                        "Wave 3A Prove-RED: invalid --comm-rs-fp32 value must fail closed");
                        } else if (req == 0 && leg != 0) {
                            expect_true(!d.valid && d.conflict && !d.comm_rs_fp32,
                                        "Wave 3A Prove-RED: conflicting --comm-rs-fp32 0 + --hcl-fp32 must fail closed");
                        } else {
                            expect_true(d.valid && !d.conflict, "Wave 3A valid --comm-rs-fp32 input accepted");
                            const bool want_on = (req >= 0) ? (req != 0) : (leg != 0);
                            const bool expect_f32 = want_on && (tp4 == 0) && (w > 1);
                            const bool expect_1cat = (tp4 == 0) && (onecat != 0);
                            expect_true(d.comm_rs_fp32 == expect_f32, "Wave 3A comm_rs_fp32 effective truth table mismatch");
                            expect_true(d.keep_pf_1cat_moe == expect_1cat,
                                        "Wave 3A G2-BUG-57: pf_1cat_moe MUST remain 100% orthogonal to comm_rs_fp32");
                        }
                    }
                }
            }
        }
    }
    // Single pure SSOT for C1 Zero-Bounce native FP32 MoE collectives (DP4xEP4 / DP8xEP8 only).
    expect_true(g2m::resolve_c1_zb_supports_f32_collectives(/*use_tp4_dense=*/false, /*use_tp4_moe=*/false),
                "Wave 3A C1 ZB supports FP32 collectives on DP4xEP4 / DP8xEP8");
    expect_true(!g2m::resolve_c1_zb_supports_f32_collectives(/*use_tp4_dense=*/true, /*use_tp4_moe=*/false),
                "Wave 3A C1 ZB TP4-dense unchanged");
    expect_true(!g2m::resolve_c1_zb_supports_f32_collectives(/*use_tp4_dense=*/false, /*use_tp4_moe=*/true),
                "Wave 3A C1 ZB TP4-MoE fail-closed");
    expect_true(!g2m::resolve_c1_zb_supports_f32_collectives(/*use_tp4_dense=*/true, /*use_tp4_moe=*/true),
                "Wave 3A C1 ZB TP4-dense + TP4-MoE fail-closed");
}

void test_p0_5_profile_tick_pos_validation() {
    auto expect_pos_throws = [](const char* mode, int pos, int max_seq, const char* msg) {
        bool threw = false;
        try {
            g2m::validate_profile_tick_pos(mode, pos, max_seq);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect_true(threw, msg);
    };
    // Prove-RED: Win2B 120k:120000 and other unaligned/OOB values must fail fast!
    expect_pos_throws("c1", 120000, 1048576, "P0-5 Prove-RED: c1 120000 % 256 != 0 must throw");
    expect_pos_throws("c2", 120000, 1048576, "P0-5 Prove-RED: c2 120000 % 256 != 0 must throw");
    expect_pos_throws("b16", 4000, 32768, "P0-5 Prove-RED: b16 4000 % 256 != 0 must throw");
    expect_pos_throws("c1", 256, 32768, "P0-5 Prove-RED: c1 256 (<= prefix_len) must throw");
    expect_pos_throws("c1", 1048576, 1048576, "P0-5 Prove-RED: pos+64 > max_seq_len must throw");
    expect_pos_throws("b4_real", 0, 1048576, "P0-5 Prove-RED: pos <= 0 must throw");
    // Prove-GREEN: valid aligned positions and b4_real within max_seq_len pass.
    g2m::validate_profile_tick_pos("c1", 4096, 1048576);
    g2m::validate_profile_tick_pos("c1", 122880, 1048576);
    g2m::validate_profile_tick_pos("b16", 256, 32768);
    g2m::validate_profile_tick_pos("b16", 4096, 32768);
    g2m::validate_profile_tick_pos("b4_real", 999936, 1048576);
    g2m::validate_profile_tick_pos("b4_real", 1000000, 1048576);
    expect_true(true, "P0-5 valid profile_tick_pos accepted");
}

void test_lock1_hbm_layout_invariants() {
    auto align_up_256 = [](uint64_t n) { return (n + 255ull) & ~255ull; };
    auto make_layout = [&](uint32_t alloc_eloc, uint32_t check_eloc, int hbm_l) {
        constexpr uint64_t kDim = 5120ull, kF = 2304ull;
        const uint64_t e40 = 40ull * alloc_eloc;
        const uint64_t b13c = (2ull * kF) * e40, b13s = b13c * 2ull;
        const uint64_t b2c = kDim * e40, b2s = b2c * 2ull;
        const uint64_t arena_sz = align_up_256(b13c) + align_up_256(b13s) + align_up_256(b2c) + align_up_256(b2s);
        const uint64_t base = 0x100000000ull;
        static uint64_t a13c[40], a13s[40], a2c[40], a2s[40], fw13[40], fw2[40];
        const uint64_t b0 = base;
        const uint64_t b1 = b0 + align_up_256(b13c);
        const uint64_t b2 = b1 + align_up_256(b13s);
        const uint64_t b3 = b2 + align_up_256(b2c);
        for (int l = 0; l < 40; ++l) {
            const uint64_t rel = uint64_t(l) * alloc_eloc;
            a13c[l] = b0 + rel * (2ull * kF);
            a13s[l] = b1 + rel * (2ull * kF) * 2ull;
            a2c[l]  = b2 + rel * kDim;
            a2s[l]  = b3 + rel * kDim * 2ull;
        }
        const uint64_t w13_b = uint64_t(check_eloc) * (2ull * kF) * kDim;
        const uint64_t w2_b  = uint64_t(check_eloc) * kDim * kF;
        const uint64_t fl_b  = align_up_256(w13_b) + align_up_256(w2_b);
        const uint64_t fbase = 0x200000000ull;
        for (int l = 0; l < hbm_l; ++l) {
            fw13[l] = fbase + uint64_t(l) * fl_b;
            fw2[l]  = fw13[l] + align_up_256(w13_b);
        }
        g2m::HbmMoeLayoutCheckInput in{};
        in.num_layers = 40;
        in.e_loc = check_eloc;
        in.f_loc = kF;
        in.k_dim = kDim;
        in.check_scale_arena = true;
        in.scale_arena_base = base;
        in.scale_arena_size = arena_sz;
        in.w13_c_code_base = b0;
        in.w13_c_scale_base = b1;
        in.w2_c_code_base = b2;
        in.w2_c_scale_base = b3;
        in.w13_c_code_addr = a13c;
        in.w13_c_scale_addr = a13s;
        in.w2_c_code_addr = a2c;
        in.w2_c_scale_addr = a2s;
        in.hbm_fp8_layers = hbm_l;
        in.fp8_arena_base = fbase;
        in.fp8_arena_size = fl_b * uint64_t(hbm_l);
        in.fp8_w13_addr = fw13;
        in.fp8_w2_addr = fw2;
        return in;
    };
    // Prove-RED: exact P0-4 bug (stride=48 allocated early vs final e_loc=56) MUST throw!
    bool threw_p04 = false;
    try {
        g2m::verify_hbm_moe_layout_invariants(make_layout(48u, 56u, 40));
    } catch (const std::runtime_error&) {
        threw_p04 = true;
    }
    expect_true(threw_p04, "Lock #1 Prove-RED: stride=48 vs e_loc=56 MUST throw");
    // Prove-RED: truncated scale arena tail overflow MUST throw!
    bool threw_tail = false;
    try {
        auto bad = make_layout(56u, 56u, 40);
        bad.scale_arena_size -= 4096ull;
        g2m::verify_hbm_moe_layout_invariants(bad);
    } catch (const std::runtime_error&) {
        threw_tail = true;
    }
    expect_true(threw_tail, "Lock #1 Prove-RED: truncated scale arena tail MUST throw");
    // Prove-GREEN: matching e_loc=48, 54, 56 layouts pass cleanly.
    g2m::verify_hbm_moe_layout_invariants(make_layout(48u, 48u, 40));
    g2m::verify_hbm_moe_layout_invariants(make_layout(54u, 54u, 40));
    g2m::verify_hbm_moe_layout_invariants(make_layout(56u, 56u, 40));
    expect_true(true, "Lock #1 Prove-GREEN: valid 48/54/56 layouts accepted");
}

void test_p0_8_r1c_lazypark_reuse_invalidation() {
    g2m::IdxPageAllocator alloc;
    alloc.init(/*n_phys_slots=*/4, /*num_frames=*/16);
    g2m::R1cPageCacheTracker r1c;
    r1c.init(16);
    std::vector<int> nf;
    std::vector<std::pair<int, int>> dirty;
    // Request A fills slot 0 to 10,000 tokens (ratio=1 -> 2 pages: pg0=[0..8191], pg1=[8192..9999];
    // ratio=2 -> 1 page: pg0=[0..4999]).
    expect_true(alloc.ensure_mapped_for_tokens(0, 10000, &nf, &dirty), "P0-8 map 10000 tokens");
    const int p_r1_0 = alloc.page_of(3, 0, 0);
    const int p_r1_1 = alloc.page_of(3, 0, 1);
    const int p_r2_0 = alloc.page_of(0, 0, 0);
    expect_true(p_r1_0 >= 0 && p_r1_1 >= 0 && p_r2_0 >= 0, "P0-8 mapped frames valid");
    r1c.mark_full_valid(alloc, p_r1_0);
    r1c.mark_full_valid(alloc, p_r1_1);
    r1c.mark_full_valid(alloc, p_r2_0);
    expect_true(r1c.is_full_hit(alloc, p_r1_0) && r1c.is_full_hit(alloc, p_r1_1) &&
                    r1c.is_full_hit(alloc, p_r2_0),
                "P0-8 initial full hits before LazyPark truncate");
    // LazyPark partial-prefix reuse at start_off=1000 (frame_gen unchanged!): MUST invalidate pg0 & pg1!
    const uint32_t gen_before = alloc.frame_gen(p_r1_0);
    r1c.invalidate_from_token_truncate(alloc, 0, /*start_off_tok=*/1000, /*old_len_tok=*/10000);
    expect_true(alloc.frame_gen(p_r1_0) == gen_before, "P0-8 LazyPark truncate keeps frame_gen unchanged");
    expect_true(!r1c.is_full_hit(alloc, p_r1_0) && !r1c.is_full_hit(alloc, p_r1_1) &&
                    !r1c.is_full_hit(alloc, p_r2_0),
                "P0-8 truncate(1000) MUST invalidate overlapping pg0 & pg1 despite unchanged frame_gen");
    // Exact page-boundary truncate at 8192 preserves r1 pg0 [0..8191], invalidates r1 pg1 [8192..] & r2 pg0 [4096..].
    r1c.mark_full_valid(alloc, p_r1_0);
    r1c.mark_full_valid(alloc, p_r1_1);
    r1c.mark_full_valid(alloc, p_r2_0);
    r1c.invalidate_from_token_truncate(alloc, 0, /*start_off_tok=*/8192, /*old_len_tok=*/10000);
    expect_true(r1c.is_full_hit(alloc, p_r1_0), "P0-8 truncate(8192) preserves untouched r1 pg0 [0..8191]");
    expect_true(!r1c.is_full_hit(alloc, p_r1_1), "P0-8 truncate(8192) invalidates r1 pg1");
    expect_true(!r1c.is_full_hit(alloc, p_r2_0), "P0-8 truncate(8192) invalidates r2 pg0 (row 4096 inside pg0)");
    // Non-SP4 / SP4 same-page overwrite range invalidation
    r1c.mark_full_valid(alloc, p_r1_0);
    r1c.invalidate_range(alloc, 3, 0, 512, 768);
    expect_true(!r1c.is_full_hit(alloc, p_r1_0), "P0-8 invalidate_range invalidates overwritten page");

    // Single write-barrier (IdxPageAllocator::bump_frame_gen_for_tokens): covers ALL write paths
    // (run_forward_dynamic, decode_step, decode_batch, dspark_verify_*, prefill, copy_slot_pages)
    // automatically via frame_gen without dropping append-only Route 1C cache hits on earlier pages!
    expect_true(alloc.ensure_mapped_for_tokens(0, 20000, &nf, &dirty), "P0-8 map 20000 tokens");
    const int p_r1_2 = alloc.page_of(3, 0, 2);
    const int p_r2_1 = alloc.page_of(0, 0, 1);
    expect_true(p_r1_2 >= 0 && p_r2_1 >= 0, "P0-8 mapped frames for 20000 tokens valid");
    auto mark_all_five = [&]() {
        r1c.mark_full_valid(alloc, p_r1_0);
        r1c.mark_full_valid(alloc, p_r1_1);
        r1c.mark_full_valid(alloc, p_r1_2);
        r1c.mark_full_valid(alloc, p_r2_0);
        r1c.mark_full_valid(alloc, p_r2_1);
    };
    // (a) Overwrite inside page 0 (e.g. run_forward_dynamic / decode_step at pos=1000): invalidates pg0 only!
    mark_all_five();
    alloc.bump_frame_gen_for_tokens(0, 1000, 1001);
    expect_true(!r1c.is_full_hit(alloc, p_r1_0) && !r1c.is_full_hit(alloc, p_r2_0),
                "P0-8 write-barrier overwrite@1000 MUST invalidate r1 pg0 and r2 pg0");
    expect_true(r1c.is_full_hit(alloc, p_r1_1) && r1c.is_full_hit(alloc, p_r1_2) &&
                    r1c.is_full_hit(alloc, p_r2_1),
                "P0-8 write-barrier overwrite@1000 MUST preserve untouched pages");
    // (b) Append-only decode at pos=16500..16506: preserves 100% cache hit on earlier immutable full pages!
    mark_all_five();
    alloc.bump_frame_gen_for_tokens(0, 16500, 16506);
    expect_true(r1c.is_full_hit(alloc, p_r1_0) && r1c.is_full_hit(alloc, p_r1_1) &&
                    r1c.is_full_hit(alloc, p_r2_0),
                "P0-8 write-barrier append@16500 preserves 100% hit on earlier immutable full pages");
    expect_true(!r1c.is_full_hit(alloc, p_r1_2) && !r1c.is_full_hit(alloc, p_r2_1),
                "P0-8 write-barrier append@16500 invalidates only active tail pages");
    // (c) Exact r1 boundary pos=8192..8193: preserves r1 pg0, invalidates r1 pg1 & r2 pg0 (row 4096)
    mark_all_five();
    alloc.bump_frame_gen_for_tokens(0, 8192, 8193);
    expect_true(r1c.is_full_hit(alloc, p_r1_0) && !r1c.is_full_hit(alloc, p_r1_1) &&
                    !r1c.is_full_hit(alloc, p_r2_0),
                "P0-8 write-barrier boundary@8192 exact");
    // (d) Exact r2 boundary pos=16384..16385: preserves r1 pg0/pg1 AND r2 pg0, invalidates tail pages only
    mark_all_five();
    alloc.bump_frame_gen_for_tokens(0, 16384, 16385);
    expect_true(r1c.is_full_hit(alloc, p_r1_0) && r1c.is_full_hit(alloc, p_r1_1) &&
                    r1c.is_full_hit(alloc, p_r2_0) &&
                    !r1c.is_full_hit(alloc, p_r1_2) && !r1c.is_full_hit(alloc, p_r2_1),
                "P0-8 write-barrier boundary@16384 exact");
    // (e) Shared read-only CoW page (refcnt > 1) MUST NOT be bumped (only exclusive refcnt <= 1 frames)
    expect_true(alloc.share_page_from(3, 0, 1, 0, &dirty), "P0-8 share r1 pg0 to slot 1");
    expect_true(alloc.refcnt_of(p_r1_0) == 2u, "P0-8 shared refcnt==2");
    r1c.mark_full_valid(alloc, p_r1_0);
    alloc.bump_frame_gen_for_tokens(0, 0, 100);
    expect_true(r1c.is_full_hit(alloc, p_r1_0),
                "P0-8 write-barrier MUST NOT bump shared refcnt>1 frame");
}

void test_e7a_length_aware_dp() {
    g2m::DpPickStats st{};
    g2m::DpPickConfig cfg{};
    cfg.enabled = false;

    // 4 ranks: r0 has 1 long (64K), r1 has 2 short (2K), r2 has 1 short (2K), r3 has 1 long (64K)
    g2m::DpRankLoadSnapshot ranks[4]{};
    for (int i = 0; i < 4; ++i) ranks[i].slots_per_rank = 8;
    ranks[0] = {1, 8, 65536, 500000, 1000, 0, 0, 0, 65536};
    ranks[1] = {2, 8, 4096,  500000, 1000, 0, 0, 0, 2048};
    ranks[2] = {1, 8, 2048,  500000, 1000, 0, 0, 0, 2048};
    ranks[3] = {1, 8, 65536, 500000, 1000, 0, 0, 0, 65536};

    // Legacy parity (enabled=false): least active_slots (1) then least kv_tokens (r2: 2048)
    auto r_leg = g2m::pick_length_aware_dp_rank(ranks, 4, 65536, 10, 0, cfg, 0, 0, &st);
    expect_true(r_leg.rank == 2 && r_leg.reason == g2m::DpPickReason::Legacy, "legacy picks r2");

    // Enabled=true: incoming 64K long prompt isolates onto r0/r3 (existing long), NOT r2 (short)!
    cfg.enabled = true;
    auto r_long = g2m::pick_length_aware_dp_rank(ranks, 4, 65536, 10, 0, cfg, 0, 0, &st);
    expect_true((r_long.rank == 0 || r_long.rank == 3) &&
                    r_long.reason == g2m::DpPickReason::LengthLongIsolated,
                "E7a isolates 64K onto long rank");

    // Short prompt (2K) groups onto short rank r2 (and avoids r0/r3 long!)
    auto r_short = g2m::pick_length_aware_dp_rank(ranks, 4, 2048, 1, 0, cfg, 0, 0, &st);
    expect_true(r_short.rank == 2 && r_short.reason == g2m::DpPickReason::LengthShortGrouped,
                "E7a groups 2K onto short rank");

    // Anti-imbalance cap: even if r0 is the only long rank, if r0 has min+3 slots (> max_slot_imbalance=2),
    // short-idle r2 wins instead of starving behind r0!
    g2m::DpRankLoadSnapshot skew[2]{};
    skew[0] = {4, 8, 131072, 500000, 1000, 0, 0, 0, 65536};
    skew[1] = {1, 8, 2048,   500000, 1000, 0, 0, 0, 2048};
    auto r_cap = g2m::pick_length_aware_dp_rank(skew, 2, 65536, 10, 0, cfg, 0, 0, &st);
    expect_true(r_cap.rank == 1, "E7a max_slot_imbalance=2 blocks overloading r0");

    // 15s starvation override: bypasses bucket affinity directly to least-loaded feasible rank.
    auto r_starve = g2m::pick_length_aware_dp_rank(ranks, 4, 65536, 10, 0, cfg, 0, 15000, &st);
    expect_true(r_starve.rank == 2 && r_starve.reason == g2m::DpPickReason::AntiStarvationOverride,
                "E7a >=15s starvation overrides affinity");

    // Fit & watermark strictly dominate affinity.
    g2m::DpRankLoadSnapshot fit_ranks[2]{};
    fit_ranks[0] = {1, 8, 65536, 500000, 2, 0, 0, 0, 65536};   // cannot fit 10 pages
    fit_ranks[1] = {2, 8, 2048,  500000, 100, 0, 0, 0, 2048};  // can fit
    auto r_fit = g2m::pick_length_aware_dp_rank(fit_ranks, 2, 65536, 10, 0, cfg, 0, 0, &st);
    expect_true(r_fit.rank == 1 && r_fit.fit == 1, "E7a fit dominates affinity");
    expect_true(st.legacy_calls == 1 && st.la_long_isolated == 1 && st.la_short_grouped == 1 &&
                    st.la_balance_override >= 1,
                "E7a telemetry counters accurate");
}

void test_e7b_double_buffered_eplb() {
    // 48+A+S disjointness
    const int kReps[] = {8, 6, 4, 2, 1, 0};
    for (int r : kReps) {
        const auto p = g2m::make_eplb_as_partition(r);
        expect_true(p.primary_experts == 48 && p.total_replicas() == r &&
                        p.e_loc() == 48 + r && p.active_replicas >= 0 && p.staging_replicas >= 0,
                    "E7b 48+A+S partition invariant");
        if (r >= 2) expect_true(p.staging_replicas >= 1 && p.active_replicas >= 1, "E7b A/S both >=1");
    }
    expect_true(g2m::compute_eplb_lut_bytes(40, 384) == 61440ull, "E7b LUT buffer == 60 KiB");

    g2m::EplbDoubleBufferController ctrl;
    g2m::EplbConfig cfg{};
    cfg.max_layers_per_step = 2;
    ctrl.init(8, cfg);
    expect_true(ctrl.active_buf() == 0 && ctrl.staging_buf() == 1, "E7b initial buffers");

    // Mode S1 trickle (5 dirty layers -> 3 slices: 2, 2, 1)
    std::vector<int> dirty = {0, 3, 7, 15, 29};
    const uint64_t t0 = 1000000000ull;
    expect_true(ctrl.begin_rebalance(dirty, t0, /*baseline_skew=*/1.20, /*baseline_step_ms=*/20.0),
                "E7b begin rebalance");
    g2m::EplbTrickleSlice sl{};
    std::vector<int> batch;
    int slices = 0;
    while (ctrl.next_trickle_slice(sl, batch)) {
        expect_true(sl.layer_count >= 1 && sl.layer_count <= 2 && sl.staging_buf == 1,
                    "E7b trickle slice bounds");
        ctrl.finish_trickle_slice(sl.layer_count, true, t0 + uint64_t(slices) * 1000000ull);
        ++slices;
    }
    expect_true(slices == 3 && ctrl.state() == g2m::EplbBufState::ReadyToFlip, "E7b 5 layers == 3 slices");
    expect_true(ctrl.flip_if_ready(t0 + 5000000ull) && ctrl.active_buf() == 1 && ctrl.prev_buf() == 0,
                "E7b atomic flip 0->1");

    // Prove-RED: SkewRegression > 1.05x triggers <10 us auto-rollback!
    const auto rb0 = std::chrono::steady_clock::now();
    const bool rolled_sk = ctrl.observe_post_flip(t0 + 1000000000ull, /*measured_skew=*/1.30, 20.0, false);
    const auto rb_us = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - rb0).count();
    expect_true(rolled_sk && ctrl.active_buf() == 0 &&
                    ctrl.last_rollback_reason() == g2m::EplbRollbackReason::SkewRegression && rb_us < 10,
                "E7b skew regression rollback <10 us");
    // Cooldown gating prevents immediate re-trigger before 15s
    expect_true(!ctrl.can_begin_rebalance(t0 + 2000000000ull), "E7b cooldown active");
    expect_true(ctrl.can_begin_rebalance(t0 + 17000000000ull), "E7b cooldown expires after 15s");

    // Prove-RED: P2pError mid-trickle aborts cleanly leaving active_buf untouched
    expect_true(ctrl.begin_rebalance({1, 2, 3}, t0 + 17000000000ull, 1.15, 20.0), "E7b second begin");
    expect_true(ctrl.next_trickle_slice(sl, batch), "E7b slice before P2P fail");
    ctrl.finish_trickle_slice(sl.layer_count, /*p2p_ok=*/false, t0 + 17000000000ull);
    expect_true(ctrl.active_buf() == 0 && ctrl.last_rollback_reason() == g2m::EplbRollbackReason::P2pError &&
                    ctrl.state() == g2m::EplbBufState::Cooldown,
                "E7b P2pError leaves active_buf untouched");

    // Prove-RED: StepStall > 1.15x triggers rollback after flip
    const uint64_t t2 = t0 + 40000000000ull;
    expect_true(ctrl.begin_rebalance({4}, t2, 1.20, 20.0), "E7b third begin");
    expect_true(ctrl.next_trickle_slice(sl, batch), "E7b third slice");
    ctrl.finish_trickle_slice(sl.layer_count, true, t2);
    expect_true(ctrl.flip_if_ready(t2) && ctrl.active_buf() == 1, "E7b flip before stall");
    expect_true(ctrl.observe_post_flip(t2 + 1000000ull, 1.18, /*measured_step_ms=*/24.0, false) &&
                    ctrl.active_buf() == 0 &&
                    ctrl.last_rollback_reason() == g2m::EplbRollbackReason::StepStall,
                "E7b step stall triggers rollback");
}

struct SimpleBarrier {
    explicit SimpleBarrier(int n) : total_(n), remaining_(n) {}
    void arrive_and_wait() {
        std::unique_lock<std::mutex> lk(mu_);
        const int gen = gen_;
        if (--remaining_ == 0) {
            remaining_ = total_;
            ++gen_;
            cv_.notify_all();
        } else {
            cv_.wait(lk, [&] { return gen_ != gen; });
        }
    }
private:
    std::mutex mu_;
    std::condition_variable cv_;
    int total_;
    int remaining_;
    int gen_ = 0;
};

void test_g2_bug_62_hotfix_laws() {
    // 1) Default eplb_trickle MUST be false (Window 1 STW path) and Fail-Closed when S==0.
    expect_true(!g2m::kDefaultEplbTrickle, "G2-BUG-62: default eplb_trickle must be false");
    expect_true(g2m::kEplbMaxP2pRecvs == 32u, "G2-BUG-62: kEplbMaxP2pRecvs must equal 32");
    const auto p8 = g2m::make_eplb_as_partition(8);
    const auto p1 = g2m::make_eplb_as_partition(1);
    expect_true(p8.active_replicas == 6 && p8.staging_replicas == 2, "G2-BUG-62: R=8 -> A=6, S=2");
    expect_true(!g2m::eplb_trickle_effective(true, false, p8), "trickle off by default");
    expect_true(!g2m::eplb_trickle_effective(false, true, p8), "trickle off when ep8_dyn_rep inactive");
    expect_true(!g2m::eplb_trickle_effective(true, true, p1), "trickle Fail-Closed when S==0 (R=1)");
    expect_true(g2m::eplb_trickle_effective(true, true, p8), "trickle on only when active && opt-in && S>0");

    // 2) Prove-RED chunker checks: invalid ops_per_copy / self-copy must throw.
    bool bad_threw = false;
    try {
        (void)g2m::plan_eplb_p2p_chunks({{0, 1, 0, 1, 48}}, 2u, 32u);
    } catch (const std::invalid_argument&) {
        bad_threw = true;
    }
    expect_true(bad_threw, "Prove-RED: self-copy must throw");
    bad_threw = false;
    try {
        (void)g2m::plan_eplb_p2p_chunks({{0, 0, 0, 1, 48}}, 40u, 32u);
    } catch (const std::invalid_argument&) {
        bad_threw = true;
    }
    expect_true(bad_threw, "Prove-RED: ops_per_copy > max_recvs must throw");

    // 3) recv > 32 automatic chunking (FP8_143: 6 ops/copy, 7 copies -> 42 recvs -> 2 chunks of 30+12).
    std::vector<g2m::EplbCopyOp> copies42;
    for (int i = 0; i < 7; ++i) copies42.push_back({0, i, 0, 7, 48 + i});
    const auto chunks6 = g2m::plan_eplb_p2p_chunks(copies42, 6u, 32u);
    expect_true(chunks6.size() == 2u, "7 copies * 6 ops = 42 recvs must split into 2 chunks");
    size_t total_c = 0u;
    for (const auto& ch : chunks6) {
        std::array<uint32_t, 8> rc{};
        for (const auto& c : ch) rc[size_t(c.dst_r)] += 6u;
        for (uint32_t cnt : rc) expect_true(cnt <= 32u, "per-rank recv ops must stay <= 32");
        total_c += ch.size();
    }
    expect_true(total_c == copies42.size(), "chunking preserves all copies");

    // FP8_152: 2 ops/copy, 20 copies -> 40 recvs -> 2 chunks of 32+8.
    std::vector<g2m::EplbCopyOp> copies40;
    for (int i = 0; i < 20; ++i) copies40.push_back({i % 40, i % 7, 0, 7, 48 + (i % 8)});
    const auto chunks2 = g2m::plan_eplb_p2p_chunks(copies40, 2u, 32u);
    expect_true(chunks2.size() == 2u && chunks2[0].size() == 16u && chunks2[1].size() == 4u,
                "20 copies * 2 ops = 40 recvs must split 16 + 4");

    // 4) 8-rank threaded barrier symmetry:
    //    (a) 1-pair partial slice (6/8 ranks have ops.empty()!)
    //    (b) all 8/8 ranks have ops.empty()
    //    (c) >32 recv chunked slice (7 copies * 6 ops = 42 recvs to rank 7!)
    auto run_8rank_scenario = [&](const std::vector<g2m::EplbCopyOp>& sc, uint32_t opc,
                                  int expect_barriers, int expect_sendrecv_calls) {
        SimpleBarrier bar(8);
        SimpleBarrier ag_bar(8);
        std::array<int, 8> bar_hits{};
        std::array<int, 8> sr_hits{};
        std::array<int, 8> ag_vals{};
        std::array<bool, 8> ret_ok{};
        std::vector<std::thread> ths;
        ths.reserve(8);
        for (int r = 0; r < 8; ++r) {
            ths.emplace_back([&, r]() {
                ret_ok[size_t(r)] = g2m::execute_eplb_trickle_chunks(
                    sc, opc, 32u,
                    [&]() {},
                    [&](const std::vector<g2m::EplbCopyOp>& ch) {
                        uint32_t my_recvs = 0u;
                        for (const auto& c : ch) {
                            if (c.dst_r == r) my_recvs += opc;
                        }
                        if (my_recvs > 32u) throw std::runtime_error("recv > 32");
                        ++sr_hits[size_t(r)];
                    },
                    [&]() {
                        ++bar_hits[size_t(r)];
                        bar.arrive_and_wait();
                    },
                    [&](bool ok) {
                        ag_vals[size_t(r)] = ok ? 1 : 0;
                        ag_bar.arrive_and_wait();
                        bool all = true;
                        for (int v : ag_vals) {
                            if (v == 0) all = false;
                        }
                        ag_bar.arrive_and_wait();
                        return all;
                    });
            });
        }
        for (auto& th : ths) th.join();
        for (int r = 0; r < 8; ++r) {
            expect_true(ret_ok[size_t(r)], "8-rank scenario must return true");
            expect_true(bar_hits[size_t(r)] == expect_barriers, "8-rank barrier count must match symmetrically");
            expect_true(sr_hits[size_t(r)] == expect_sendrecv_calls, "8-rank send_recv call count must match");
        }
    };
    run_8rank_scenario({{0, 0, 0, 1, 54}}, 6u, 1, 1);   // 6/8 ranks ops.empty()!
    run_8rank_scenario({}, 6u, 1, 0);                    // 8/8 ranks ops.empty()!
    run_8rank_scenario(copies42, 6u, 2, 2);              // recv=42 split into 2 symmetric chunks!

    // 5) A+S disjointness & Fail-Closed guards (R=8 -> A=6 active, S=2 staging).
    std::array<int8_t, 384> act_owner{};
    std::array<int8_t, 384> act_peer{};
    std::array<std::array<int16_t, 64>, 8> slot_ge{};
    for (int ge = 0; ge < 384; ++ge) {
        act_owner[size_t(ge)] = int8_t(ge / 48);
        act_peer[size_t(ge)] = -1;
    }
    for (int r = 0; r < 8; ++r) {
        slot_ge[size_t(r)].fill(-1);
        for (int le = 0; le < 48; ++le) slot_ge[size_t(r)][size_t(le)] = int16_t(r * 48 + le);
    }

    // Epoch 1: 6 cold experts routed to rank 0 -> fill [48..53], leaving [54..55] free (S=2).
    auto next_owner = act_owner;
    auto next_peer = act_peer;
    for (int i = 0; i < 6; ++i) next_owner[size_t(48 + i)] = 0;
    const auto ep1 = g2m::plan_eplb_layer_copies(0, 8, p8, true, act_owner, act_peer, next_owner, next_peer, slot_ge);
    expect_true(ep1.ok && ep1.copies.size() == 6u, "epoch 1 populates 6 slots on empty staging");

    // Epoch 2: keep 4 active ([48..51]), evict 2 ([52..53]), add 2 new -> MUST land ONLY in {54, 55}!
    auto ep2_owner = next_owner;
    ep2_owner[52] = 1;  // evict experts 52 & 53 back home
    ep2_owner[53] = 1;
    ep2_owner[96] = 0;  // add 2 new foreign experts from rank 2
    ep2_owner[97] = 0;
    const auto ep2 = g2m::plan_eplb_layer_copies(0, 8, p8, true, next_owner, next_peer, ep2_owner, next_peer, ep1.next_slot_ge);
    expect_true(ep2.ok && ep2.copies.size() == 2u, "epoch 2 replaces 2 experts within S=2");
    for (const auto& c : ep2.copies) {
        expect_true(c.dst_r == 0 && (c.dst_le == 54 || c.dst_le == 55),
                    "epoch 2 copies MUST be strictly disjoint from active slots [48..53]");
    }

    // Epoch 3 (after flip): [52, 53] are now free staging; replacing 2 experts reuses {52, 53}, NEVER [48..51, 54..55]!
    auto ep3_owner = ep2_owner;
    ep3_owner[48] = 1;
    ep3_owner[49] = 1;
    ep3_owner[144] = 0;
    ep3_owner[145] = 0;
    const auto ep3 = g2m::plan_eplb_layer_copies(0, 8, p8, true, ep2_owner, next_peer, ep3_owner, next_peer, ep2.next_slot_ge);
    expect_true(ep3.ok && ep3.copies.size() == 2u, "epoch 3 succeeds reusing freed staging");
    for (const auto& c : ep3.copies) {
        expect_true(c.dst_r == 0 && (c.dst_le == 52 || c.dst_le == 53),
                    "epoch 3 copies MUST avoid active slots [48..51, 54..55]");
    }

    // Prove-RED: replacing 3 experts when only S=2 staging slots are free MUST fail closed (no live overwrite)!
    auto bad3_owner = next_owner;
    bad3_owner[51] = 1;
    bad3_owner[52] = 1;
    bad3_owner[53] = 1;
    bad3_owner[96] = 0;
    bad3_owner[97] = 0;
    bad3_owner[98] = 0;
    const auto ep_bad3 = g2m::plan_eplb_layer_copies(0, 8, p8, true, next_owner, next_peer, bad3_owner, next_peer, ep1.next_slot_ge);
    expect_true(!ep_bad3.ok, "Prove-RED: 3 new copies > S=2 free staging must fail closed");

    // Prove-RED: requesting 7 active foreign experts (> A=6) in trickle mode MUST fail closed!
    auto bad7_owner = next_owner;
    bad7_owner[96] = 0;
    const auto ep_bad7 = g2m::plan_eplb_layer_copies(0, 8, p8, true, next_owner, next_peer, bad7_owner, next_peer, ep1.next_slot_ge);
    expect_true(!ep_bad7.ok, "Prove-RED: 7 foreign experts > A=6 active limit must fail closed");

    // Prove-RED: R=1 (S=0) in trickle mode MUST fail closed!
    const auto ep_r1 = g2m::plan_eplb_layer_copies(0, 1, p1, true, act_owner, act_peer, act_owner, act_peer, slot_ge);
    expect_true(!ep_r1.ok, "Prove-RED: R=1 (S=0) with enforce_as_staging must fail closed");
}

// Structural Lock #2 (<= 150 lines): 8-Rank EPLB Chaos Simulation covering P0-1, P0-2, P0-3.
void test_lock2_eplb_8rank_chaos_sim() {
    // (1) P0-1: 8 threads with +/-50ms clock skew across 15s GuardingFlip & Cooldown edges.
    {
        // Prove-RED: unsynced +/-50ms local clocks split state at exact 15s boundary!
        g2m::EplbDoubleBufferController c_fast, c_slow;
        c_fast.init(8);
        c_slow.init(8);
        const uint64_t t0 = 100000000000ull;
        for (auto* c : {&c_fast, &c_slow}) {
            expect_true(c->begin_rebalance({0}, t0, 1.20), "red setup begin");
            c->finish_trickle_slice(1, true, t0);
            expect_true(c->flip_if_ready(t0), "red setup flip");
        }
        (void)c_fast.observe_post_flip(t0 + 15000000000ull + 50000000ull, 1.15);
        (void)c_slow.observe_post_flip(t0 + 15000000000ull - 50000000ull, 1.15);
        expect_true(c_fast.state() != c_slow.state(), "Lock #2 Prove-RED: unsynced +/-50ms clocks split states");

        // Prove-GREEN: 8 threads using sync_eplb_clock_ns + consensus gate have 0 split, 0 deadlock.
        SimpleBarrier bar_clk(8), bar_ag(8);
        std::array<uint64_t, 8> shm_ns{};
        std::array<int, 8> ag_v{};
        std::array<g2m::EplbBufState, 8> fin_st{};
        std::array<int, 8> fin_buf{};
        std::array<uint64_t, 8> fin_ep{};
        const int64_t skew_ns[8] = {-50000000, -30000000, -10000000, 0, 10000000, 25000000, 40000000, 50000000};
        std::vector<std::thread> ths;
        for (int r = 0; r < 8; ++r) {
            ths.emplace_back([&, r]() {
                g2m::EplbDoubleBufferController ctrl;
                ctrl.init(8);
                uint64_t last_ns = 0;
                uint64_t base_ns = 100000000000ull;
                for (int step = 0; step < 12; ++step) {
                    base_ns += (step % 3 == 0) ? 15000000000ull : 5000000000ull;
                    const uint64_t loc_ns = uint64_t(int64_t(base_ns) + skew_ns[r]);
                    const uint64_t s_ns = g2m::sync_eplb_clock_ns(loc_ns, last_ns, [&](uint64_t v, std::array<uint64_t, 8>& out) {
                        shm_ns[size_t(r)] = v;
                        bar_clk.arrive_and_wait();
                        out = shm_ns;
                        bar_clk.arrive_and_wait();
                    });
                    const double meas_sk = (step == 4) ? 1.40 : 1.15;  // force SkewRegression rollback on step 4
                    (void)ctrl.observe_post_flip(s_ns, meas_sk);
                    const bool can = ctrl.can_begin_rebalance(s_ns);
                    ag_v[size_t(r)] = can ? 1 : 0;
                    bar_ag.arrive_and_wait();
                    bool all = true;
                    for (int v : ag_v) all = all && (v != 0);
                    bar_ag.arrive_and_wait();
                    if (all) {
                        expect_true(ctrl.begin_rebalance({0, 1}, s_ns, 1.20), "8-thread begin");
                        ctrl.finish_trickle_slice(2, true, s_ns);
                        expect_true(ctrl.flip_if_ready(s_ns), "8-thread flip");
                    }
                }
                fin_st[size_t(r)] = ctrl.state();
                fin_buf[size_t(r)] = ctrl.active_buf();
                fin_ep[size_t(r)] = ctrl.epoch();
            });
        }
        for (auto& th : ths) th.join();
        for (int r = 1; r < 8; ++r) {
            expect_true(fin_st[size_t(r)] == fin_st[0] && fin_buf[size_t(r)] == fin_buf[0] &&
                            fin_ep[size_t(r)] == fin_ep[0],
                        "Lock #2 P0-1: all 8 ranks must end in identical state/buf/epoch");
        }
    }

    // (2) P0-2: Multi-Epoch + SkewRegression rollback + virtual physical HBM expert-ID truth table!
    {
        const auto p8 = g2m::make_eplb_as_partition(8);
        expect_true(g2m::eplb_can_enforce_as_staging(p8), "R=8 enforces A+S staging for STW & Trickle");
        std::array<std::array<std::array<int16_t, 64>, 40>, 8> phys_hbm{}, slot_ge{};
        std::array<std::array<int8_t, 384>, 40> owner{}, peer{}, owner_prev{}, peer_prev{};
        for (int r = 0; r < 8; ++r)
            for (int l = 0; l < 40; ++l) {
                phys_hbm[size_t(r)][size_t(l)].fill(-1);
                for (int le = 0; le < 48; ++le) phys_hbm[size_t(r)][size_t(l)][size_t(le)] = int16_t(r * 48 + le);
            }
        slot_ge = phys_hbm;
        for (int l = 0; l < 40; ++l)
            for (int ge = 0; ge < 384; ++ge) { owner[size_t(l)][size_t(ge)] = int8_t(ge / 48); peer[size_t(l)][size_t(ge)] = -1; }
        auto verify_phys_truth = [&](const char* stage) {
            for (int r = 0; r < 8; ++r)
                for (int le = 0; le < 56; ++le)
                    expect_true(slot_ge[size_t(r)][0][size_t(le)] == phys_hbm[size_t(r)][0][size_t(le)], stage);
            for (int ge = 0; ge < 384; ++ge) {
                const int o = int(owner[0][size_t(ge)]);
                bool found = (ge / 48 == o);
                for (int s = 0; s < 8 && !found; ++s) found = (phys_hbm[size_t(o)][0][size_t(48 + s)] == ge);
                expect_true(found, stage);
            }
        };
        auto exec_p2p = [&](const std::vector<g2m::EplbCopyOp>& ops) {
            for (const auto& c : ops) phys_hbm[size_t(c.dst_r)][size_t(c.l)][size_t(c.dst_le)] = int16_t(c.src_r * 48 + c.src_le);
            g2m::apply_eplb_chunk_slot_ge_update(slot_ge, ops, true);
        };
        // Epoch 1: 6 foreign experts on rank 0 -> slots [48..53]
        auto o1 = owner[0];
        for (int i = 0; i < 6; ++i) o1[size_t(48 + i)] = 0;
        std::array<std::array<int16_t, 64>, 8> lcur{};
        for (int r = 0; r < 8; ++r) lcur[size_t(r)] = slot_ge[size_t(r)][0];
        const auto pl1 = g2m::plan_eplb_layer_copies(0, 8, p8, true, owner[0], peer[0], o1, peer[0], lcur);
        expect_true(pl1.ok, "Lock #2 Ep1 plan");
        exec_p2p(pl1.copies);
        owner_prev = owner; peer_prev = peer; owner[0] = o1;
        verify_phys_truth("Lock #2 Ep1 active matches physical HBM");
        // Epoch 2: replace 2 experts (lands in staging [54,55], active [48..53] untouched!), then SkewRegression rollback!
        auto o2 = o1; o2[52] = 1; o2[53] = 1; o2[96] = 0; o2[97] = 0;
        for (int r = 0; r < 8; ++r) lcur[size_t(r)] = slot_ge[size_t(r)][0];
        const auto pl2 = g2m::plan_eplb_layer_copies(0, 8, p8, true, owner[0], peer[0], o2, peer[0], lcur);
        expect_true(pl2.ok && pl2.copies.size() == 2u, "Lock #2 Ep2 plan");
        exec_p2p(pl2.copies);
        owner_prev = owner; peer_prev = peer; owner[0] = o2;
        verify_phys_truth("Lock #2 Ep2 active matches physical HBM");
        // Rollback: restore ONLY owner/peer, NEVER rewind slot_ge (slots 54,55 physically hold 96,97!).
        owner = owner_prev; peer = peer_prev;
        verify_phys_truth("Lock #2 post-rollback active & slot_ge match physical HBM");
        expect_true(slot_ge[0][0][54] == 96 && slot_ge[0][0][55] == 97, "Lock #2 rollback preserved physical staging slot_ge");
        // Epoch 3 after rollback: replacing 2 experts MUST NOT overwrite live active [48..53]!
        auto o3 = owner[0]; o3[48] = 1; o3[49] = 1; o3[144] = 0; o3[145] = 0;
        for (int r = 0; r < 8; ++r) lcur[size_t(r)] = slot_ge[size_t(r)][0];
        const auto pl3 = g2m::plan_eplb_layer_copies(0, 8, p8, true, owner[0], peer[0], o3, peer[0], lcur);
        expect_true(pl3.ok && pl3.copies.size() == 2u, "Lock #2 Ep3 post-rollback plan");
        for (const auto& c : pl3.copies) expect_true(c.dst_le == 54 || c.dst_le == 55, "Lock #2 Ep3 avoids live active [48..53]");
        exec_p2p(pl3.copies);
        owner[0] = o3;
        verify_phys_truth("Lock #2 Ep3 active matches physical HBM");
        // R=1 (S=0): flip_if_ready MUST skip GuardingFlip -> Idle, and reset_eplb_to_identity_routing works!
        g2m::EplbDoubleBufferController c_r1;
        c_r1.init(1);
        expect_true(!c_r1.can_guard_rollback(), "R=1 disables GuardingFlip");
        expect_true(c_r1.begin_rebalance({0}, 1000ull, 1.2) && (c_r1.finish_trickle_slice(1, true, 1000ull), c_r1.flip_if_ready(1000ull)) &&
                        c_r1.state() == g2m::EplbBufState::Idle,
                    "R=1 transitions directly to Idle (no rollback-capable GuardingFlip)");
        std::vector<int32_t> lut_id;
        g2m::reset_eplb_to_identity_routing(0, 1, lut_id, owner, peer, slot_ge);
        expect_true(lut_id[0] == 0 && lut_id[48] == -1 && slot_ge[0][0][48] == -1, "R=1 identity fallback clean");
    }

    // (3) P0-3: 1->7 fanout (210+ ops from rank 0) bilateral send<=32 && recv<=32 + ScaleUpArc >64 SOB rounds!
    {
        std::vector<g2m::EplbCopyOp> fanout_f143, fanout_f152;
        for (int dst = 1; dst < 8; ++dst) {
            for (int k = 0; k < 5; ++k) fanout_f143.push_back({k, 0, k, dst, 48 + k});    // 35 * 6 = 210 send ops on r0
            for (int k = 0; k < 16; ++k) fanout_f152.push_back({k, 0, k, dst, 48 + (k % 8)}); // 112 * 2 = 224 send ops on r0
        }
        auto check_bilateral = [&](const std::vector<g2m::EplbCopyOp>& ops, uint32_t opc) {
            const auto chs = g2m::plan_eplb_p2p_chunks(ops, opc, 32u);
            expect_true(chs.size() >= 7u, "Lock #2 P0-3: 210+ send ops must split into >=7 chunks");
            size_t tot = 0u;
            for (const auto& ch : chs) {
                std::array<uint32_t, 8> sc{}, rc{};
                for (const auto& c : ch) { sc[size_t(c.src_r)] += opc; rc[size_t(c.dst_r)] += opc; }
                for (int r = 0; r < 8; ++r) {
                    expect_true(sc[size_t(r)] <= 32u && rc[size_t(r)] <= 32u, "Lock #2 P0-3: send<=32 && recv<=32");
                }
                tot += ch.size();
            }
            expect_true(tot == ops.size(), "Lock #2 P0-3: all fanout ops preserved");
        };
        check_bilateral(fanout_f143, 6u);
        check_bilateral(fanout_f152, 2u);
        // ScaleUpArc defense-in-depth >64 SOB round planner on 210 sends from rank 0 to ranks 1..7 (30 recvs each)
        uint32_t rcnt[8] = {0, 30, 30, 30, 30, 30, 30, 30};
        uint32_t rfrom[8][g2m::comm_detail::kMaxP2pRecvs]{};
        uint32_t rounds[8][g2m::comm_detail::kMaxP2pRecvs]{};
        for (int dst = 1; dst < 8; ++dst)
            for (uint32_t i = 0; i < 30u; ++i) rfrom[dst][i] = 0u;
        const uint32_t nr = g2m::comm_detail::plan_scaleup_p2p_sob_rounds(8u, rcnt, rfrom, rounds, 64u);
        expect_true(nr == 4u, "ScaleUpArc P0-3: 210 sends from r0 splits into 4 rounds of <=64");
        for (uint32_t rnd = 0; rnd < nr; ++rnd) {
            uint32_t sc[8]{}, rc[8]{};
            for (int dst = 0; dst < 8; ++dst)
                for (uint32_t i = 0; i < rcnt[dst]; ++i)
                    if (rounds[dst][i] == rnd) { ++sc[rfrom[dst][i]]; ++rc[dst]; }
            for (int r = 0; r < 8; ++r)
                expect_true(sc[r] <= 64u && rc[r] <= 64u, "ScaleUpArc P0-3: every SOB round <= 64 per rank");
        }
    }
}

void test_idx_page_frame_gen() {
    g2m::IdxPageAllocator alloc;
    alloc.init(/*n_phys_slots=*/4, /*num_frames=*/8);
    expect_true(alloc.frame_gen(0) == 1u, "frame_gen starts at 1 after init");
    std::vector<int> new_f, freed_f;
    std::vector<std::pair<int, int>> dirty;
    expect_true(alloc.ensure_mapped_for_tokens(0, 8192, &new_f, &dirty), "map slot 0");
    expect_true(!new_f.empty(), "allocated at least one frame");
    const int p0 = new_f[0];
    const uint32_t g0 = alloc.frame_gen(p0);
    alloc.release_slot(0, &freed_f, &dirty);
    expect_true(alloc.frame_gen(p0) > g0, "frame_gen bumps on release_slot");
    const uint32_t g1 = alloc.frame_gen(p0);
    alloc.reset();
    expect_true(alloc.frame_gen(p0) > g1, "frame_gen bumps on reset");
}

}  // namespace

void test_scaleup_arc_p1_5_and_p2_4() {
    using namespace g2m::comm_detail;

    // 1. P1-5 #1: SuArcCcb 512 KiB ring host-side completed_pi backpressure guard
    {
        constexpr uint32_t kRingBytes = 512u * 1024u;
        // Prove-RED: naive circular writer without completed_pi guard overwrites unconsumed byte 0!
        uint32_t naive_pi = 0u;
        uint32_t naive_ci = 0u;
        bool naive_overwrote = false;
        for (int batch = 0; batch < 100; ++batch) {
            naive_pi += 8192u;
            if (static_cast<uint32_t>(naive_pi - naive_ci) >= kRingBytes) {
                naive_overwrote = true;
                break;
            }
        }
        expect_true(naive_overwrote, "P1-5 #1 RED: naive CCB writer overwrites unconsumed 512 KiB ring");

        // Prove-GREEN: CcbBackpressureRing reclaims before overwrite across 10 MiB burst & 32-bit pi wrap
        CcbBackpressureRing bp;
        const uint32_t init_pi = 0xFFFFF800u;  // forces 32-bit wraparound mid-test!
        bp.reset(kRingBytes, 256u, 256u, init_pi);
        uint32_t pi = init_pi;
        uint64_t lso = 0u;
        uint64_t hw_done_lso = 0u;
        uint32_t reclaims = 0u;
        for (int batch = 0; batch < 2560; ++batch) {  // 2560 * 4 KiB = 10 MiB > 20x ring size
            for (int c = 0; c < 16; ++c) {
                const uint32_t cmd_b = 256u;
                if (bp.needs_reclaim(pi, cmd_b)) {
                    const uint64_t need_lso = bp.target_lso_to_free(pi, cmd_b);
                    expect_true(need_lso > hw_done_lso && need_lso <= lso,
                                "P1-5 #1: reclaim target must be already-submitted LSO");
                    hw_done_lso = need_lso;
                    bp.retire_up_to(hw_done_lso);
                    ++reclaims;
                    expect_true(!bp.needs_reclaim(pi, cmd_b),
                                "P1-5 #1: ring must have room immediately after retiring target LSO");
                }
                expect_true(bp.unretired_bytes(pi) + cmd_b < kRingBytes,
                            "P1-5 #1: host never overwrites unconsumed CCB bytes");
                pi += cmd_b;
            }
            ++lso;
            bp.record_submit(lso, pi);
        }
        expect_true(reclaims >= 19u, "P1-5 #1: 10 MiB burst triggered >=19 backpressure reclaims");
        expect_true(pi < init_pi, "P1-5 #1: 32-bit pi wraparound exercised cleanly");

        // Single oversized unsubmitted batch (> 512 KiB without submit) fails closed (target_lso == 0)
        CcbBackpressureRing bp_ovf;
        bp_ovf.reset(kRingBytes, 256u, 256u, 0u);
        const uint32_t almost_full = kRingBytes - 512u;
        expect_true(bp_ovf.needs_reclaim(almost_full, 256u),
                    "P1-5 #1: single oversized unsubmitted batch triggers backpressure");
        expect_true(bp_ovf.target_lso_to_free(almost_full, 256u) == 0u,
                    "P1-5 #1: zero submitted checkpoints -> target_lso=0 triggers fail-closed throw");
    }

    // 2. P1-5 #2: Bidirectional strict per-(src, dst) FIFO validation + zero-tolerance orphan recv
    {
        uint32_t rcnt[8]{};
        uint32_t rfrom[8][kMaxP2pRecvs]{};
        uint64_t rbytes[8][kMaxP2pRecvs]{};
        std::vector<uint32_t> match_idx;
        std::string err;

        // Case A: Out-of-order swap on (0 -> 1): rank 0 sends [4096, 8192], rank 1 recvs [8192, 4096]
        rcnt[1] = 2u;
        rfrom[1][0] = 0u; rbytes[1][0] = 8192u;
        rfrom[1][1] = 0u; rbytes[1][1] = 4096u;
        std::vector<P2pSendDesc> sends_swap = {{1u, 4096u}, {1u, 8192u}};
        expect_true(!validate_scaleup_p2p_fifo(0u, 4u, sends_swap, rcnt, rfrom, rbytes, match_idx, err),
                    "P1-5 #2: out-of-order [4096,8192] vs [8192,4096] MUST fail FIFO validation");
        expect_true(err.find("FIFO byte mismatch") != std::string::npos,
                    "P1-5 #2: error message identifies FIFO byte mismatch");

        // Case B: Orphan recv on rank 1 expecting rank 0, while rank 0 has 0 sends!
        rcnt[1] = 1u;
        rfrom[1][0] = 0u; rbytes[1][0] = 4096u;
        std::vector<P2pSendDesc> sends_empty;
        expect_true(!validate_scaleup_p2p_fifo(0u, 4u, sends_empty, rcnt, rfrom, rbytes, match_idx, err),
                    "P1-5 #2: orphan recv on peer 1 with 0 sends on rank 0 MUST fail");
        expect_true(err.find("orphan recv") != std::string::npos,
                    "P1-5 #2: error message identifies orphan recv");

        // Case C: Missing recv on rank 1 (rank 0 sends 2, rank 1 recvs 1)
        std::vector<P2pSendDesc> sends_extra = {{1u, 4096u}, {1u, 4096u}};
        expect_true(!validate_scaleup_p2p_fifo(0u, 4u, sends_extra, rcnt, rfrom, rbytes, match_idx, err),
                    "P1-5 #2: unmatched extra send MUST fail");
        expect_true(err.find("unmatched send") != std::string::npos,
                    "P1-5 #2: error message identifies unmatched send");

        // Case D: Valid multi-peer interleaved FIFO batch
        rcnt[1] = 3u;
        rfrom[1][0] = 2u; rbytes[1][0] = 1024u;
        rfrom[1][1] = 0u; rbytes[1][1] = 4096u;
        rfrom[1][2] = 0u; rbytes[1][2] = 8192u;
        rcnt[2] = 1u;
        rfrom[2][0] = 0u; rbytes[2][0] = 16384u;
        std::vector<P2pSendDesc> sends_ok = {{1u, 4096u}, {2u, 16384u}, {1u, 8192u}};
        expect_true(validate_scaleup_p2p_fifo(0u, 4u, sends_ok, rcnt, rfrom, rbytes, match_idx, err),
                    "P1-5 #2: exact FIFO multi-peer batch MUST pass");
        expect_true(match_idx.size() == 3u && match_idx[0] == 1u && match_idx[1] == 0u && match_idx[2] == 2u,
                    "P1-5 #2: exact FIFO recv indices mapped 1-to-1");
    }

    // 3. P1-5 #3: 1->6 fanout of 12 FP8 experts (72 sends, ops_per_copy=6) symmetric <= 32 on BOTH planners
    {
        std::vector<g2m::EplbCopyOp> copies_12fp8;
        for (int i = 0; i < 12; ++i) {
            const int dst = 1 + (i % 6);  // 2 experts = 12 recvs per dst, 72 sends on src rank 0
            copies_12fp8.push_back({i, 0, i, dst, 48 + (i / 6)});
        }
        const auto chunks = g2m::plan_eplb_p2p_chunks(copies_12fp8, 6u, 32u);
        expect_true(chunks.size() == 3u, "P1-5 #3: 12 FP8 experts (72 sends) split into 3 chunks (30+30+12)");
        size_t total_c = 0u;
        for (const auto& ch : chunks) {
            uint32_t sc[8]{}, rc[8]{};
            for (const auto& c : ch) { sc[c.src_r] += 6u; rc[c.dst_r] += 6u; }
            for (int r = 0; r < 8; ++r) {
                expect_true(sc[r] <= 32u && rc[r] <= 32u, "P1-5 #3: plan_eplb_p2p_chunks send<=32 && recv<=32");
            }
            total_c += ch.size();
        }
        expect_true(total_c == 12u, "P1-5 #3: all 12 copies preserved");

        // Same 72-send fanout passed directly into ScaleUpArc plan_scaleup_p2p_sob_rounds(..., 32u)
        uint32_t rcnt[8] = {0u, 12u, 12u, 12u, 12u, 12u, 12u, 0u};
        uint32_t rfrom[8][kMaxP2pRecvs]{};
        uint32_t rounds[8][kMaxP2pRecvs]{};
        for (int dst = 1; dst <= 6; ++dst) {
            for (uint32_t i = 0u; i < 12u; ++i) rfrom[dst][i] = 0u;
        }
        const uint32_t nr = plan_scaleup_p2p_sob_rounds(8u, rcnt, rfrom, rounds, kMaxP2pRecvs);
        expect_true(nr == 3u, "P1-5 #3: ScaleUpArc 72 sends splits into 3 rounds of <= 32 SOBs");
        for (uint32_t rnd = 0u; rnd < nr; ++rnd) {
            uint32_t sc[8]{}, rc[8]{};
            for (int dst = 0; dst < 8; ++dst) {
                for (uint32_t i = 0u; i < rcnt[dst]; ++i) {
                    if (rounds[dst][i] == rnd) { ++sc[rfrom[dst][i]]; ++rc[dst]; }
                }
            }
            for (int r = 0; r < 8; ++r) {
                expect_true(sc[r] <= 32u && rc[r] <= 32u,
                            "P1-5 #3: ScaleUpArc send_recv_batch round send<=32 && recv<=32");
            }
        }
        // Verify FIFO monotonicity per (src, dst) across rounds
        for (int dst = 1; dst <= 6; ++dst) {
            for (uint32_t i = 1u; i < rcnt[dst]; ++i) {
                expect_true(rounds[dst][i] >= rounds[dst][i - 1u],
                            "P1-5 #3: SOB round assignment preserves FIFO order");
            }
        }
    }

    // 4. P1-5 #4: RegisteredBufferTable::check_local_bounds (moe_f8_scale_arena_ containment & OOB catch)
    {
        RegisteredBufferTable tbl;
        const uint64_t scale_base = 0x20000000ull;
        const size_t scale_sz = 4ull * 1024ull * 1024ull;
        tbl.register_entry(scale_base, scale_sz, {scale_base, scale_base + 0x10000000ull});
        expect_true(tbl.check_local_bounds(scale_base + 4096u, 8192u) ==
                        RegisteredBufferTable::LookupStatus::Hit,
                    "P1-5 #4: sub-slice inside moe_f8_scale_arena_ returns Hit");
        expect_true(tbl.check_local_bounds(scale_base + scale_sz - 4096u, 8192u) ==
                        RegisteredBufferTable::LookupStatus::OutOfBoundsOverflow,
                    "P1-5 #4: sub-slice overrunning moe_f8_scale_arena_ returns OutOfBoundsOverflow");
        expect_true(tbl.check_local_bounds(0x50000000ull, 4096u) ==
                        RegisteredBufferTable::LookupStatus::NotRegistered,
                    "P1-5 #4: disjoint unregistered buffer returns NotRegistered");
    }

    // 5. P2-4: RAII open() rollback invariant (zero host CCB leak on any failure point)
    {
        int allocs = 0, frees = 0;
        struct SimCcb {
            void* buf = nullptr;
            void* host = nullptr;
            void* stream = nullptr;
            int* frees_ptr = nullptr;
            void close() noexcept {
                if (buf) { ++(*frees_ptr); buf = nullptr; }
                host = nullptr;
                stream = nullptr;
            }
            void open(int fail_stage, int& alloc_cnt) {
                struct Guard {
                    SimCcb* s; bool ok = false;
                    ~Guard() { if (!ok) s->close(); }
                } g{this, false};
                close();
                stream = reinterpret_cast<void*>(0x1);
                if (fail_stage == 0) throw std::runtime_error("stream_fail");
                ++alloc_cnt;
                buf = reinterpret_cast<void*>(0x2);
                if (fail_stage == 1) throw std::runtime_error("buf_info_fail");
                host = reinterpret_cast<void*>(0x3);
                if (fail_stage == 2) throw std::runtime_error("set_cmd_buf_fail");
                if (fail_stage == 3) throw std::runtime_error("stream_get_info_fail");
                g.ok = true;
            }
        };
        for (int stage = 0; stage <= 3; ++stage) {
            SimCcb ccb{};
            ccb.frees_ptr = &frees;
            bool threw = false;
            try { ccb.open(stage, allocs); } catch (const std::runtime_error&) { threw = true; }
            expect_true(threw && ccb.buf == nullptr && ccb.host == nullptr && ccb.stream == nullptr,
                        "P2-4: failed open() clears buf/host/stream cleanly");
        }
        expect_true(allocs == 3 && frees == 3, "P2-4: all 3 allocated CCB buffers freed on error exits");
    }

    // 6. P1-5 collective lockstep abort (8-thread barrier test):
    //    Single-rank asymmetric OutOfBoundsOverflow or orphan recv MUST participate in BOTH
    //    oob_allgather rounds in lockstep across all 8 ranks before throwing, so the caller's
    //    subsequent ShmCoord barrier NEVER desynchronizes or hangs.
    {
        struct FakeOp {
            bool is_send = false;
            int peer = 0;
            uint64_t addr = 0u;
            size_t bytes = 0u;
        };
        struct LockstepOob {
            enum : uint32_t { kW = 8u };
            std::mutex mu;
            std::condition_variable cv;
            uint32_t arrived = 0u;
            uint32_t gen = 0u;
            std::array<std::vector<uint8_t>, kW> slots{};
            std::array<uint32_t, kW> calls{};

            void barrier() {
                std::unique_lock<std::mutex> lk(mu);
                const uint32_t g = gen;
                if (++arrived == kW) {
                    arrived = 0u;
                    ++gen;
                    cv.notify_all();
                } else {
                    cv.wait(lk, [&]() { return gen != g; });
                }
            }

            void allgather(uint32_t r, const void* send_buf, void* recv_buf, size_t bytes) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    slots[r].assign(static_cast<const uint8_t*>(send_buf),
                                    static_cast<const uint8_t*>(send_buf) + bytes);
                    ++calls[r];
                }
                barrier();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    auto* dst = static_cast<uint8_t*>(recv_buf);
                    for (uint32_t p = 0u; p < kW; ++p) {
                        std::memcpy(dst + size_t(p) * bytes, slots[p].data(), bytes);
                    }
                }
                barrier();
            }
        };

        RegisteredBufferTable tbl;
        const uint64_t scale_base = 0x30000000ull;
        const size_t scale_sz = 1ull * 1024ull * 1024ull;
        tbl.register_entry(scale_base, scale_sz, {scale_base});

        // 6a. Asymmetric single-rank OOB on rank 1 -> all 8 ranks abort synchronously after 2 OOB rounds!
        {
            LockstepOob oob;
            std::array<int, 8> exc_kind{};  // 1 = out_of_range, 2 = invalid_argument
            std::array<uint64_t, 8> hits{};
            std::vector<std::thread> ths;
            for (uint32_t r = 0u; r < 8u; ++r) {
                ths.emplace_back([&, r]() {
                    std::vector<FakeOp> ops;
                    if (r == 0u) {
                        ops = {FakeOp{true, 1, scale_base + 4096u, 8192u}};
                    } else if (r == 1u) {
                        ops = {FakeOp{false, 0, scale_base + scale_sz - 4096u, 8192u}};  // OOB!
                    }
                    std::vector<FakeOp> sends, recvs;
                    uint32_t rcnt[8]{};
                    uint32_t rfrom[8][kMaxP2pRecvs]{};
                    std::vector<uint32_t> midx;
                    try {
                        prepare_and_validate_scaleup_p2p_collective(
                            r, 8u, ops, tbl, hits[r],
                            [&](const void* s, void* d, size_t b) { oob.allgather(r, s, d, b); },
                            sends, recvs, rcnt, rfrom, midx);
                    } catch (const std::out_of_range&) {
                        exc_kind[r] = 1;
                    } catch (const std::invalid_argument&) {
                        exc_kind[r] = 2;
                    }
                    // Post-catch collective barrier (as in execute_eplb_trickle_chunks_tracked)
                    oob.barrier();
                });
            }
            for (auto& t : ths) t.join();
            expect_true(exc_kind[1] == 1, "P1-5 lockstep: OOB rank throws std::out_of_range");
            for (uint32_t r = 0u; r < 8u; ++r) {
                expect_true(oob.calls[r] == 2u, "P1-5 lockstep: every rank ran both oob_allgather rounds");
                expect_true(hits[r] == 0u, "P1-5 lockstep: rejected batch does not inflate va_reg_cache_hits");
                if (r != 1u) {
                    expect_true(exc_kind[r] == 2, "P1-5 lockstep: peer ranks abort synchronously");
                }
            }
        }

        // 6b. Valid 8-rank transfer increments va_reg_cache_hits truthfully ONLY for registered buffers.
        {
            LockstepOob oob;
            std::array<uint64_t, 8> hits{};
            std::vector<std::thread> ths;
            for (uint32_t r = 0u; r < 8u; ++r) {
                ths.emplace_back([&, r]() {
                    std::vector<FakeOp> ops;
                    if (r == 0u) {
                        ops = {
                            FakeOp{true, 1, scale_base + 4096u, 8192u},  // registered -> Hit
                            FakeOp{true, 1, 0x90000000ull, 4096u},       // unregistered -> NotReg
                        };
                    } else if (r == 1u) {
                        ops = {
                            FakeOp{false, 0, scale_base + 16384u, 8192u},  // registered -> Hit
                            FakeOp{false, 0, 0x90001000ull, 4096u},        // unregistered -> NotReg
                        };
                    }
                    std::vector<FakeOp> sends, recvs;
                    uint32_t rcnt[8]{};
                    uint32_t rfrom[8][kMaxP2pRecvs]{};
                    std::vector<uint32_t> midx;
                    prepare_and_validate_scaleup_p2p_collective(
                        r, 8u, ops, tbl, hits[r],
                        [&](const void* s, void* d, size_t b) { oob.allgather(r, s, d, b); },
                        sends, recvs, rcnt, rfrom, midx);
                    oob.barrier();
                });
            }
            for (auto& t : ths) t.join();
            expect_true(hits[0] == 1u && hits[1] == 1u,
                        "P1-5 lockstep: va_reg_cache_hits counts only registered buffers on valid batch");
            for (uint32_t r = 2u; r < 8u; ++r) {
                expect_true(hits[r] == 0u, "P1-5 lockstep: idle ranks record 0 va_reg_cache_hits");
            }
        }
    }
}

void test_wave3a_b32_slot_frame_floor() {
    // Reproduces exact 4c DP4xEP4 max_slots=33, max_seq=8192 silicon starvation where hbmL=4 left 116 frames < 4*33=132!
    g2m::AdaptiveHbmBudgetInput in{};
    in.total_bytes = 95ull << 30;
    in.allocated_fixed_bytes = 20ull << 30;
    in.future_fixed_bytes = 3ull << 30;
    in.mxfp4_layer_bytes = 1400ull << 20;
    in.fp8_layer_bytes = 2982ull << 20;  // delta_1l = 1582 MiB (matches real 4c EP4 EPLB+4)
    in.scratch_bytes_paged = 1416ull << 20;
    in.scratch_bytes_unpaged = 1416ull << 20;
    in.world_size = 4;
    in.max_seq_len = 8192;
    in.max_slots = 33;
    in.use_sram_fp8_moe = true;
    in.use_hbm_fp8_moe = false;
    in.compact_cmp = true;
    in.compact_idx = true;
    in.index_mirror = true;
    in.compact_win = false;
    in.pf_stream_idx = true;
    in.explicit_host_offload = 1;
    in.explicit_kv_paged = 1;
    // Choose free_bytes_pre_kv so hbmL=4 estimates 159 paged frames (real 4c silicon observed est=159 -> actual=116 < 132!)
    const uint64_t kv_fix_est = g2m::compact_kv::estimate_kv_arena_bytes_v2(
        in.max_seq_len, in.max_slots, true, 4096, true, true, false, false, true, 0);
    const uint64_t ep_h4 = 40ull * in.mxfp4_layer_bytes + 4ull * (in.fp8_layer_bytes - in.mxfp4_layer_bytes) + in.future_fixed_bytes;
    const uint64_t pt_b = 4ull * ((uint64_t(in.max_slots) * uint64_t(g2m::KvGeometry::kMaxPages) * 4ull + 255ull) & ~255ull);
    in.free_bytes_pre_kv = in.scratch_bytes_paged + kv_fix_est + ep_h4 + in.pool_free_floor + pt_b +
                           159ull * uint64_t(g2m::KvGeometry::kFrameB);

    const auto dec = g2m::solve_adaptive_hbm_budget(in);
    expect_true(dec.kv_paged, "Wave3A B32 frame floor: stays paged");
    expect_true(dec.est_pool_frames >= 4 * in.max_slots + 64,
                "Wave3A B32 frame floor: >= 4*S+64 frames (covers 43-frame post-solver drift) so all 33 slots fit");
    expect_true(dec.hbm_fp8_layers == 3,
                "Wave3A B32 frame floor: steps down hbmL 4->3 instead of starving 33-slot paged_idx_pool");
}

void test_wave3a_review_hardening_guards() {
    // 1) Strict --comm-rs-fp32 CLI parser (Prove-RED: rejects non-0/1 garbage, null, empty; Prove-GREEN: 0 and 1).
    expect_true(g2m::parse_comm_rs_fp32_cli("0") == 0, "parse_comm_rs_fp32_cli accepts '0'");
    expect_true(g2m::parse_comm_rs_fp32_cli("1") == 1, "parse_comm_rs_fp32_cli accepts '1'");
    const char* bad_cli[] = {nullptr, "", "foo", "01", "1abc", "-1", "2", " 1", "1 ", "true"};
    for (const char* s : bad_cli) {
        bool threw = false;
        try {
            (void)g2m::parse_comm_rs_fp32_cli(s);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect_true(threw, "Wave3A Prove-RED: parse_comm_rs_fp32_cli must reject non-0/1 input");
    }

    // 2) Fail-closed dspark_draft_batch bounds validator (Prove-RED: prevents silent zero-fill when B=32 on max_slots=16!).
    const int bs[] = {-1, 0, 1, 2, 16, 17, 24, 32, 33, 64, 65};
    const int sbs[] = {-1, 0, 16, 32};
    const int mslots[] = {0, 1, 16, 17, 25, 32, 33, 49, 64, 65};
    for (int b : bs) {
        for (int sb : sbs) {
            for (int ms : mslots) {
                for (int tp4 = 0; tp4 <= 1; ++tp4) {
                    const bool expect_ok = (b >= 1 && b <= 64) && (ms >= 1) &&
                                           (sb >= 0 && sb < ms) && (sb == 0 || b == 32) &&
                                           (b <= 32 || tp4 != 0) &&
                                           (b <= 16 || ms > 16) &&
                                           (b <= 32 || ms > 32);
                    bool threw = false;
                    try {
                        g2m::validate_dspark_draft_batch_bounds(b, sb, ms, tp4 != 0);
                    } catch (const std::exception&) {
                        threw = true;
                    }
                    expect_true(threw == !expect_ok,
                                "Wave3A validate_dspark_draft_batch_bounds exhaustive truth table mismatch");
                }
            }
        }
    }

    // 3) Explicit Prove-RED regressions for exact bugs caught in review:
    {
        bool threw = false;
        try { g2m::validate_dspark_draft_batch_bounds(32, 0, 16, false); } catch (const std::invalid_argument&) { threw = true; }
        expect_true(threw, "Wave3A Prove-RED: B=32 on max_slots=16 DP must throw (no silent zero-fill)");
    }
    {
        // Intermediate --max-slots 24 (cfg.max_slots=25) server bucket rounding to B=32 must be allowed!
        g2m::validate_dspark_draft_batch_bounds(32, 0, 25, false);
        expect_true(true, "Wave3A Prove-GREEN: B=32 on max_slots=25 DP (--max-slots 24) allowed");
    }
}

void test_wave3a_wht32_control_laws() {
    // 1) Exhaustive CLI mutual-exclusion + par_shift/ksplits encoding contract
    expect_true(g2m::resolve_moe_w2_wht_cli(false, false).valid &&
                    g2m::resolve_moe_w2_wht_cli(false, false).rot == g2m::WhtRotBlockSize::None,
                "WHT CLI (0,0) -> None");
    expect_true(g2m::resolve_moe_w2_wht_cli(true, false).valid &&
                    g2m::resolve_moe_w2_wht_cli(true, false).rot == g2m::WhtRotBlockSize::Wht64,
                "WHT CLI (1,0) -> Wht64");
    expect_true(g2m::resolve_moe_w2_wht_cli(false, true).valid &&
                    g2m::resolve_moe_w2_wht_cli(false, true).rot == g2m::WhtRotBlockSize::Wht32,
                "WHT CLI (0,1) -> Wht32");
    expect_true(!g2m::resolve_moe_w2_wht_cli(true, true).valid,
                "WHT CLI Prove-RED: (1,1) simultaneous WHT-64 + WHT-32 must fail closed");

    expect_true(g2m::dsv41_swiglu_wht_par_shift_bits(g2m::WhtRotBlockSize::None) == 0x0000u, "par_shift None=0x0");
    expect_true(g2m::dsv41_swiglu_wht_par_shift_bits(g2m::WhtRotBlockSize::Wht64) == 0x2000u, "par_shift Wht64=0x2000");
    expect_true(g2m::dsv41_swiglu_wht_par_shift_bits(g2m::WhtRotBlockSize::Wht32) == 0x4000u, "par_shift Wht32=0x4000");
    expect_true(g2m::dsv41_mxfp4_deq_wht_ksplits(1u, g2m::WhtRotBlockSize::Wht32, true, -1) == 0x60001u,
                "ksplits WHT-32 startup=0x60001");
    expect_true(g2m::dsv41_mxfp4_deq_wht_ksplits(3u, g2m::WhtRotBlockSize::Wht32, false, 0) == 0x40003u,
                "ksplits WHT-32 runtime=0x40003");
    bool bad_rot_threw = false;
    try {
        (void)g2m::dsv41_swiglu_wht_par_shift_bits(static_cast<g2m::WhtRotBlockSize>(3u));
    } catch (const std::invalid_argument&) {
        bad_rot_threw = true;
    }
    expect_true(bad_rot_threw, "WHT par_shift Prove-RED: rot=3 must throw");

    // 2) Topology fail-closed laws: WHT-32 allowed ONLY on TP8 trans_b HBM FP8 paged MoE (F_loc=288).
    expect_true(g2m::validate_wht_flat_prefill_support(g2m::WhtRotBlockSize::Wht32, true, true, true, false,
                                                       false, true, true, 384).valid,
                "WHT-32 allowed on 8c DP2xTP4 (TP8 trans_b HBM FP8)");
    expect_true(!g2m::validate_wht_flat_prefill_support(g2m::WhtRotBlockSize::Wht32, true, true, false, true,
                                                        true, false, false, 384).valid,
                "WHT-32 Prove-RED: rejected on 4c TP4-MoE (non-_tp SwiGLU ignores bit 14)");
    expect_true(!g2m::validate_wht_flat_prefill_support(g2m::WhtRotBlockSize::Wht32, true, true, true, false,
                                                        false, false, false, 48).valid,
                "WHT-32 Prove-RED: rejected on 8c EP8 (non-_tp SwiGLU ignores bit 14)");
    expect_true(g2m::validate_wht_flat_prefill_support(g2m::WhtRotBlockSize::Wht64, true, true, true, false,
                                                       false, false, false, 48).valid,
                "WHT-64 still allowed on 8c EP8");
    expect_true(g2m::validate_wht_flat_prefill_support(g2m::WhtRotBlockSize::Wht64, true, true, false, true,
                                                       true, false, false, 384).valid,
                "WHT-64 still allowed on 4c TP4-MoE");

    // 3) G2-BUG-38 PF/Dec symmetry guard catches both rot mismatch and mask mismatch
    bool sym_threw = false;
    try {
        g2m::validate_wht_pf_dec_symmetry(g2m::WhtRotBlockSize::Wht32, g2m::kDsv41LayerMaskAll40,
                                          g2m::WhtRotBlockSize::Wht64, g2m::kDsv41LayerMaskAll40);
    } catch (const std::logic_error&) {
        sym_threw = true;
    }
    expect_true(sym_threw, "WHT G2-BUG-38 Prove-RED: PF=WHT32 vs Dec=WHT64 must throw");
}

void test_wave3b_p2_pf_tbo_ssot_and_21l_trajectory() {
    // 1) Exhaustive truth table for resolve_pf_tbo_policy()
    const int reqs[] = {-2, -1, 0, 1, 2};
    const int worlds[] = {1, 2, 4, 8};
    const uint32_t lanes[] = {0u, 1u, 2u};
    for (int req : reqs) {
        for (int w : worlds) {
            for (bool tp4 : {false, true}) {
                for (uint32_t cl : lanes) {
                    for (uint32_t bl : lanes) {
                        const auto d = g2m::resolve_pf_tbo_policy({w, tp4, req, cl, bl});
                        if (req != 0 && req != 1) {
                            expect_true(!d.valid && !d.enabled, "pf_tbo invalid requested value must fail closed");
                        } else if (req == 0) {
                            expect_true(d.valid && !d.enabled, "pf_tbo=0 must always succeed disabled");
                        } else {
                            const bool exp_ok = (!tp4 && w == 8 && cl >= 2u && bl >= 2u);
                            expect_true(d.valid == exp_ok && d.enabled == exp_ok,
                                        "pf_tbo=1 must enable ONLY on 8c non-TP4 with comm>=2 and bridge>=2");
                        }
                    }
                }
            }
        }
    }

    // 2) Strict CLI parser Prove-RED & Prove-GREEN
    expect_true(g2m::parse_pf_tbo_cli("0") == 0, "parse_pf_tbo_cli(\"0\") == 0");
    expect_true(g2m::parse_pf_tbo_cli("1") == 1, "parse_pf_tbo_cli(\"1\") == 1");
    const char* bad_cli[] = {nullptr, "", "foo", "01", "1abc", "-1", "2", " 1", "1 ", "true"};
    for (const char* raw : bad_cli) {
        bool threw = false;
        try {
            (void)g2m::parse_pf_tbo_cli(raw);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect_true(threw, "parse_pf_tbo_cli must fail closed on invalid input");
    }

    // 3) 2x1024 dispatch vs <16K tail fallback SSOT
    expect_true(g2m::should_dispatch_pf_tbo_pair({true, true, false, 0, 32768, 32768, 8192, 256, true, false}),
                "TBO dispatch enabled at 32K");
    expect_true(g2m::should_dispatch_pf_tbo_pair({true, true, false, 0, 16384, 16384, 8192, 256, true, false}),
                "TBO dispatch enabled at exact 16K");
    expect_true(!g2m::should_dispatch_pf_tbo_pair({true, true, false, 16384, 24576, 24576, 8192, 256, true, false}),
                "TBO dispatch must fall back to 1x1024 on 8K (<16K) tail");
    expect_true(!g2m::should_dispatch_pf_tbo_pair({true, true, false, 0, 12288, 12288, 8192, 256, true, false}),
                "TBO dispatch must fall back on 12K (<16K)");
    expect_true(!g2m::should_dispatch_pf_tbo_pair({false, true, false, 0, 32768, 32768, 8192, 256, true, false}),
                "TBO disabled -> no dispatch");
    expect_true(!g2m::should_dispatch_pf_tbo_pair({true, true, true, 0, 32768, 32768, 8192, 256, true, false}),
                "force_dyn_no_stage -> no dispatch");
    expect_true(!g2m::should_dispatch_pf_tbo_pair({true, true, false, 128, 32768, 32768, 8192, 256, true, false}),
                "unaligned off -> no dispatch");
    expect_true(!g2m::should_dispatch_pf_tbo_pair({true, true, false, 0, 32768, 32768, 8192, 256, false, false}),
                "hk_no_wrap_pair=false -> no dispatch");

    // 4) Union-external boundary buffer layout audit (Prove-GREEN + Prove-RED mutations)
    auto make_valid_layout = [](bool fp32_rs) {
        g2m::TboBoundaryLayout l{};
        constexpr uint64_t MiB = 1024ull * 1024ull;
        uint64_t cur = 0x100000000ull;
        auto mk = [&](const char* name, uint64_t bytes) -> g2m::TboBufSpan {
            uint64_t a = cur;
            cur += bytes;
            return {name, a, bytes};
        };
        const uint64_t rs_elem = fp32_rs ? 4ull : 2ull;
        l.mb0_h            = mk("mb0_h", 40 * MiB);
        l.mb0_pre_mix_a    = mk("mb0_pma", 16 * 1024);
        l.mb0_x_norm       = mk("mb0_xn", 10 * MiB);
        l.mb0_hc_post      = mk("mb0_hcp", 16 * 1024);
        l.mb0_hc_comb      = mk("mb0_hcc", 64 * 1024);
        l.mb0_x_ffn_f8     = mk("mb0_xf8", 10 * MiB);
        l.mb0_sh_x_scale   = mk("mb0_shxs", 256 * 1024);
        l.mb0_x_glob       = mk("mb0_xg", 42 * MiB);
        l.mb0_y_moe_glob   = mk("mb0_ymg", 40 * rs_elem * MiB);
        l.mb0_y_moe_sum    = mk("mb0_yms", 5 * rs_elem * MiB);
        l.mb0_sh_act       = mk("mb0_sha", 4608 * 1024);
        l.mb0_sh_act_f8    = mk("mb0_saf8", 4608 * 1024);
        l.mb0_sh_act_scale = mk("mb0_shas", 256 * 1024);
        l.mb0_c_idxs       = mk("mb0_cidxs", 2 * MiB);
        // Ephemeral union (contains mb0_s_out, mb0_sh_y, u_a2 sc_.act_f8, u_b)
        l.union_base = cur;
        l.mb0_s_out = mk("mb0_so", 10 * MiB);
        l.mb0_sh_y  = mk("mb0_shy", 18 * MiB);
        cur += 700 * MiB;
        l.union_len = cur - l.union_base;
        // Post-union TBO region (strictly outside union!)
        l.ag_send_f8[0]    = mk("ag_send_f8[0]", 1024ull * 5376ull);
        l.ag_send_f8[1]    = mk("ag_send_f8[1]", 1024ull * 5376ull);
        l.mb1_h            = mk("mb1_h", 40 * MiB);
        l.mb1_pre_mix_a    = mk("mb1_pma", 16 * 1024);
        l.mb1_x_norm       = mk("mb1_xn", 10 * MiB);
        l.mb1_hc_post      = mk("mb1_hcp", 16 * 1024);
        l.mb1_hc_comb      = mk("mb1_hcc", 64 * 1024);
        l.mb1_x_ffn_f8     = mk("mb1_xf8", 10 * MiB);
        l.mb1_sh_x_scale   = mk("mb1_shxs", 256 * 1024);
        l.mb1_x_glob       = mk("mb1_xg", 42 * MiB);
        l.mb1_y_moe_glob   = mk("mb1_ymg", 40 * rs_elem * MiB);
        l.mb1_y_moe_sum    = mk("mb1_yms", 5 * rs_elem * MiB);
        l.mb1_sh_y         = mk("mb1_shy", 18 * MiB);
        l.mb1_sh_act       = mk("mb1_sha", 4608 * 1024);
        l.mb1_sh_act_f8    = mk("mb1_saf8", 4608 * 1024);
        l.mb1_sh_act_scale = mk("mb1_shas", 256 * 1024);
        l.mb1_s_out        = mk("mb1_so", 10 * MiB);
        l.mb1_c_idxs       = mk("mb1_cidxs", 2 * MiB);
        return l;
    };
    expect_true(g2m::validate_tbo_boundary_layout(make_valid_layout(false)).ok, "TBO BF16 layout valid");
    expect_true(g2m::validate_tbo_boundary_layout(make_valid_layout(true)).ok, "TBO FP32 layout valid");
    {
        auto bad = make_valid_layout(false);
        bad.ag_send_f8[0].addr = bad.union_base + 1024ull * 1024ull;  // inside u_a2!
        expect_true(!g2m::validate_tbo_boundary_layout(bad).ok, "Prove-RED: ag_send_f8 inside union must fail");
    }
    {
        auto bad = make_valid_layout(false);
        bad.mb1_sh_y.addr = bad.union_base + 4096ull;  // inside u_base!
        expect_true(!g2m::validate_tbo_boundary_layout(bad).ok, "Prove-RED: mb1_sh_y inside u_base must fail");
    }
    {
        auto bad = make_valid_layout(false);
        bad.mb1_s_out.addr = bad.union_base;  // inside u_base!
        expect_true(!g2m::validate_tbo_boundary_layout(bad).ok, "Prove-RED: mb1_s_out inside u_base must fail");
    }
    {
        auto bad = make_valid_layout(false);
        bad.ag_send_f8[1].addr = bad.ag_send_f8[0].addr;
        expect_true(!g2m::validate_tbo_boundary_layout(bad).ok, "Prove-RED: ag_send_f8[0]==ag_send_f8[1] must fail");
    }
    {
        auto bad = make_valid_layout(false);
        bad.mb1_x_glob.addr = bad.mb0_x_glob.addr;
        expect_true(!g2m::validate_tbo_boundary_layout(bad).ok, "Prove-RED: mb0/mb1 x_glob alias must fail");
    }
    {
        auto bad = make_valid_layout(false);
        bad.mb0_x_glob.addr = bad.union_base + 8192ull;  // cross-phase persistent mb0 inside u_base!
        expect_true(!g2m::validate_tbo_boundary_layout(bad).ok,
                    "Prove-RED: mb0 cross-phase persistent buffer inside union must fail");
    }
    {
        auto bad = make_valid_layout(false);
        bad.mb0_h.addr = bad.union_base + 4096ull;
        expect_true(!g2m::validate_tbo_boundary_layout(bad).ok,
                    "Prove-RED: mb0_h inside union must fail");
    }
    {
        auto bad = make_valid_layout(false);
        bad.mb1_c_idxs.addr = bad.mb0_c_idxs.addr;
        expect_true(!g2m::validate_tbo_boundary_layout(bad).ok,
                    "Prove-RED (G2-BUG-79): mb0_c_idxs/mb1_c_idxs alias must fail");
    }
    {
        auto bad = make_valid_layout(false);
        bad.mb0_c_idxs.addr = bad.union_base + 4096ull;
        expect_true(!g2m::validate_tbo_boundary_layout(bad).ok,
                    "Prove-RED (G2-BUG-79): mb0_c_idxs inside union must fail");
    }
    {
        auto bad = make_valid_layout(false);
        bad.mb1_c_idxs.addr = bad.union_base + 4096ull;
        expect_true(!g2m::validate_tbo_boundary_layout(bad).ok,
                    "Prove-RED (G2-BUG-79): mb1_c_idxs inside union must fail");
    }

    // 5) B14 pack_kv causal prefix hit/miss rule
    expect_true(!g2m::pf_tbo_pack_kv_cache_hit(true, -1, 0, 0, 0, 1u, 1u, 0, 0, 0, 4096), "L2 MB0 miss");
    expect_true(!g2m::pf_tbo_pack_kv_cache_hit(true, 0, 0, 0, 0, 1u, 1u, 0, 0, 4096, 8192), "L2 MB1 miss (clen grows)");
    expect_true(g2m::pf_tbo_pack_kv_cache_hit(true, 0, 0, 0, 0, 1u, 1u, 0, 0, 8192, 4096), "L3..7 MB0 prefix hit");
    expect_true(g2m::pf_tbo_pack_kv_cache_hit(true, 0, 0, 0, 0, 1u, 1u, 0, 0, 8192, 8192), "L3..7 MB1 full hit");
    expect_true(!g2m::pf_tbo_pack_kv_cache_hit(true, 0, 1, 0, 0, 1u, 1u, 0, 0, 8192, 4096), "L8 new owner miss");

    // 6) Deterministic 21-layer L0..L20 MB0/MB1 TBO trajectory audit driving audit_dual_lane_bridge_trace()
    // 24K input -> 1 TBO pair (16K) + 1 single-lane 1x1024 tail fallback (8K)
    const auto sim = g2m::simulate_dsv41_tbo_21l_schedule(0, 24576, 24576, 21, true);
    expect_true(sim.summary.causal_ok, "21L TBO trajectory causal invariants ok");
    expect_true(sim.summary.tbo_pairs_dispatched == 1, "24K -> 1 TBO pair");
    expect_true(sim.summary.tail_1x1024_fallbacks == 1, "24K -> 1 single-lane 1x1024 tail fallback");
    // Per layer L0..L19: 3 waits per lane (KV_AG, MoE_AG, RS_prev except L0) + L20: RS_19 + KV_AG = 61 waits/lane
    expect_true(sim.summary.fence62_waits == 61u, "21L Lane 0 Fence 62 waits == 61");
    expect_true(sim.summary.fence59_waits == 61u, "21L Lane 1 Fence 59 waits == 61");
    expect_true(sim.summary.mb0_kv_before_mb1_attn_edges == 21u, "21L MB0 KV_commit -> MB1 Attn edges == 21");
    // L2/L8/L14: 2 misses each (MB0 + MB1) = 6 misses; remaining 15 layers (5 per group x 3 groups) x 2 MBs = 30 hits!
    expect_true(sim.summary.pack_kv_misses == 6u, "21L pack_kv misses == 6 (3 kv_src x 2 MBs)");
    expect_true(sim.summary.pack_kv_hits == 30u, "21L pack_kv hits == 30 (15 non-src layers x 2 MBs)");
    expect_true(sim.summary.ag_send_disjoint_checks == 40u, "20 full layers x 2 MBs ag_send_f8 disjoint checks == 40");
    expect_true(sim.summary.c_idxs_reuse_isolated_checks == 30u,
                "15 reuse layers x 2 MBs c_idxs ownership isolation checks == 30 (G2-BUG-79)");

    const auto trace_audit = g2m::audit_dual_lane_bridge_trace(sim.bridge_ops, 2u);
    expect_true(trace_audit.ok, "21L TBO trajectory MUST pass g2m::audit_dual_lane_bridge_trace(ops, 2)");

    // Prove-RED mutations on the 21L trajectory
    {
        auto bad_ops = sim.bridge_ops;
        // Corrupt a Lane 1 ArmWaitHcl to illegally use Lane 0 Fence 62!
        bool mutated = false;
        for (auto& op : bad_ops) {
            if (op.kind == g2m::DualLaneBridgeOpKind::ArmWaitHcl && op.lane == 1u) {
                op.fence_id = g2m::kHclWaitFenceId;  // wrong fence 62 on lane 1!
                mutated = true;
                break;
            }
        }
        expect_true(mutated, "Prove-RED mutation applied (lane 1 -> fence 62)");
        expect_true(!g2m::audit_dual_lane_bridge_trace(bad_ops, 2u).ok,
                    "Prove-RED: cross-lane Fence 62 on Lane 1 MUST fail audit_dual_lane_bridge_trace");
    }
    {
        auto bad_ops = sim.bridge_ops;
        // Drop the final FenceWaitHcl leaving a dangling credit on Lane 1!
        bad_ops.pop_back();
        expect_true(!g2m::audit_dual_lane_bridge_trace(bad_ops, 2u).ok,
                    "Prove-RED: dangling unconsumed Fence 59 credit MUST fail audit_dual_lane_bridge_trace");
    }
    {
        const auto bad_kv = g2m::simulate_dsv41_tbo_21l_schedule(0, 16384, 16384, 21, true, /*inject_causal_bug=*/1);
        expect_true(!bad_kv.summary.causal_ok,
                    "Prove-RED: MB1 starting before MB0 KV commit wait MUST fail causal audit");
        const auto bad_f63 = g2m::simulate_dsv41_tbo_21l_schedule(0, 16384, 16384, 21, true, /*inject_causal_bug=*/2);
        expect_true(!bad_f63.summary.causal_ok,
                    "Prove-RED: MB1 Indexer/Attn starting without MB0 pack_kv Fence 63 witness MUST fail causal audit");
        const auto bad_cidxs = g2m::simulate_dsv41_tbo_21l_schedule(0, 16384, 16384, 21, true, /*inject_causal_bug=*/3);
        expect_true(!bad_cidxs.summary.causal_ok,
                    "Prove-RED (G2-BUG-79): single-buffered c_idxs clobber across L2/8/14 -> reuse layers MUST fail");
    }
}

void test_wave4a_c1_120k_and_ssot_guards() {
    // 1) Wave 4A 120K Long-Context Cure: kRDecLadder[7] + 3.0 GiB surplus floor + stream_mir unbinding
    //    while preserving host_offload=1, kv_paged=1 (Route 1C active!) AND 0 OOM on tight-HBM 4c 1M!
    static_assert(sizeof(g2m::kRDecLadder) / sizeof(g2m::kRDecLadder[0]) == 7,
                  "kRDecLadder must span 4K..512K (7 steps)");
    static_assert(g2m::kRDecLadder[0] == 4096 && g2m::kRDecLadder[1] == 16384 &&
                  g2m::kRDecLadder[2] == 32768 && g2m::kRDecLadder[3] == 65536 &&
                  g2m::kRDecLadder[4] == 131072 && g2m::kRDecLadder[5] == 262144 &&
                  g2m::kRDecLadder[6] == 524288,
                  "kRDecLadder must span 4K..512K exactly");
    {
        const g2m::AdaptiveHbmBudgetInput def_in{};
        expect_true(def_in.enable_rdec_surplus, "default enable_rdec_surplus must be true");
        expect_true(def_in.rdec_surplus_floor_gib == 3.0, "default rdec_surplus_floor_gib must be 3.0 GiB");
        expect_true(def_in.r_dec_surplus_cap == 524288, "default r_dec_surplus_cap must be 524288");
    }

    constexpr uint64_t kGiB = 1ull << 30;
    auto make_in = [&](double free_pre_kv_gib, int max_seq, int slots, int w, bool use_hbm_all40,
                       int h_pin, bool enable_surplus) {
        g2m::AdaptiveHbmBudgetInput in{};
        in.total_bytes = 94ull * kGiB;
        in.free_bytes_pre_kv = static_cast<uint64_t>(free_pre_kv_gib * double(kGiB));
        in.allocated_fixed_bytes = in.total_bytes - in.free_bytes_pre_kv;
        in.future_fixed_bytes = 512ull << 20;
        in.scratch_bytes_unpaged = 1536ull << 20;
        in.scratch_bytes_paged = 1536ull << 20;
        in.mxfp4_layer_bytes = (w == 8) ? (576ull << 20) : (1152ull << 20);
        in.fp8_layer_bytes = (w == 8) ? (1024ull << 20) : (2048ull << 20);
        in.world_size = w;
        in.max_seq_len = max_seq;
        in.max_slots = slots;
        in.use_hbm_fp8_moe = use_hbm_all40;
        in.use_sram_fp8_moe = !use_hbm_all40;
        in.compact_cmp = true;
        in.compact_idx = true;
        in.index_mirror = true;
        in.compact_win = false;
        in.pf_stream_idx = true;
        in.dfly2_enabled = false;
        in.explicit_host_offload = 1;
        in.explicit_kv_paged = 1;
        in.explicit_host_kv_hbm_rows = 0;  // auto
        in.explicit_hbm_fp8_layers = h_pin;
        in.enable_rdec_surplus = enable_surplus;
        return in;
    };

    // Case A: 8c DP2xTP4 with ~17.8 GiB free HBM after 40/40 HBM FP8 layers (max_seq=524288, slots=1):
    //   Must keep offload=1, paged=1 (Route 1C active!), promote R_dec to 262K..524K, unbind stream_mir,
    //   and keep est_free_bytes >= 3.0 GiB!
    {
        // Legacy disabled (--rdec-surplus 0): caps R_dec at 65536 and leaves huge idle HBM!
        const auto d_off = g2m::solve_adaptive_hbm_budget(make_in(62.0, 524288, 1, 8, true, -1, false));
        expect_true(d_off.hbm_fp8_layers == 40, "8c surplus-off keeps 40/40 HBM FP8");
        expect_true(d_off.host_offload && d_off.kv_paged, "8c surplus-off keeps offload=1 paged=1 (Route 1C)");
        expect_true(d_off.host_kv_hbm_rows == 65536, "Prove-RED baseline: surplus-off caps R_dec at 65536");
        expect_true(!d_off.rdec_surplus_applied, "surplus-off sets rdec_surplus_applied=false");

        // Wave 4A enabled (--rdec-surplus 1): promotes R_dec to 524288, unbinds stream_mir, keeps offload=1 paged=1!
        const auto d_on = g2m::solve_adaptive_hbm_budget(make_in(62.0, 524288, 1, 8, true, -1, true));
        expect_true(d_on.hbm_fp8_layers == 40, "8c surplus-on keeps 40/40 HBM FP8");
        expect_true(d_on.host_offload && d_on.kv_paged, "8c surplus-on preserves offload=1 paged=1 (Route 1C active!)");
        expect_true(d_on.host_kv_hbm_rows >= 262144, "8c 17.8+ GiB free promotes R_dec to 262K..524K");
        expect_true(!d_on.stream_idx_mirror, "8c surplus-on unbinds stream_mir when free_post >= 3.0 GiB");
        expect_true(d_on.rdec_surplus_applied, "8c surplus-on marks rdec_surplus_applied=true");
        expect_true(d_on.est_free_bytes >= 3ull * kGiB, "8c surplus-on strictly obeys 3.0 GiB HBM floor");
    }

    // Case B: 4c TP4-MoE at 120K-128K with ample surplus (pinned h=12, free ~10 GiB -> promotes R_dec to 131072, unbinds stream_mir)
    {
        const auto d4_128k = g2m::solve_adaptive_hbm_budget(make_in(70.0, 131072, 1, 4, false, 12, true));
        expect_true(d4_128k.host_offload && d4_128k.kv_paged, "4c 128K preserves offload=1 paged=1 (Route 1C)");
        expect_true(d4_128k.host_kv_hbm_rows == 131072, "4c 128K surplus promotes R_dec to 131072 (0 120K thrash)");
        expect_true(!d4_128k.stream_idx_mirror, "4c 128K surplus unbinds stream_mir");
        expect_true(d4_128k.est_free_bytes >= 3ull * kGiB, "4c 128K surplus respects 3.0 GiB safety floor");
    }

    // Case B2: 4c 128K C1 with AUTO hbmL (h_pinned=-1, h_cur < 40, stranded post-Step-2b surplus >= 3.0 GiB):
    //   delta_1l = 2250 MiB (~2.20 GiB) so Step 2b stops at h=6 leaving ~3.15 GiB stranded (< next layer + healthy pool).
    //   Step 2c MUST unlock R_dec=131072 + unbind stream_mir for S<=2 without dropping hbmL or pool frames!
    {
        auto in4_auto = make_in(67.35, 131072, 1, 4, false, -1, true);
        in4_auto.mxfp4_layer_bytes = 1200ull << 20;
        in4_auto.fp8_layer_bytes = 3450ull << 20;
        const auto d4_off = g2m::solve_adaptive_hbm_budget([&]() { auto x = in4_auto; x.enable_rdec_surplus = false; return x; }());
        const auto d4_on = g2m::solve_adaptive_hbm_budget(in4_auto);
        expect_true(d4_on.hbm_fp8_layers < 40 && d4_on.hbm_fp8_layers == d4_off.hbm_fp8_layers,
                    "4c 128K auto-hbmL surplus keeps identical hbmL (<40)");
        expect_true(d4_off.est_free_bytes >= 3ull * kGiB, "Case B2 setup must have >= 3.0 GiB stranded surplus");
        expect_true(d4_off.host_kv_hbm_rows == 65536, "Prove-RED Case B2: surplus-off caps 4c auto 128K at 65536");
        expect_true(d4_on.host_kv_hbm_rows == 131072 && d4_on.rdec_surplus_applied && !d4_on.stream_idx_mirror,
                    "4c 128K auto-hbmL C1 promotes R_dec -> 131072 & unbinds stream_mir when surplus >= 3.0 GiB");
        expect_true(d4_on.est_free_bytes >= 3ull * kGiB && d4_on.host_offload && d4_on.kv_paged,
                    "4c 128K auto-hbmL surplus preserves >= 3.0 GiB floor + Route 1C");
    }

    // Case C: 4c 1M tight HBM (auto h_cur < 40, max_seq=1048576, slots=1):
    //   MUST NOT OOM, MUST NOT sacrifice HBM FP8 layers, MUST match legacy R_dec when h_cur < 40 & auto!
    {
        const auto d4_tight = g2m::solve_adaptive_hbm_budget(make_in(56.0, 1048576, 1, 4, false, -1, true));
        const auto d4_tight_off = g2m::solve_adaptive_hbm_budget(make_in(56.0, 1048576, 1, 4, false, -1, false));
        expect_true(d4_tight.hbm_fp8_layers == d4_tight_off.hbm_fp8_layers,
                    "4c 1M tight HBM never sacrifices HBM FP8 layers");
        expect_true(d4_tight.host_kv_hbm_rows == d4_tight_off.host_kv_hbm_rows,
                    "4c 1M tight HBM never inflates R_dec when h_cur < 40 & auto");
        expect_true(d4_tight.est_free_bytes >= g2m::AdaptiveHbmBudgetInput::kDefaultHbmFreeFloor,
                    "4c 1M tight HBM never OOMs");
        expect_true(d4_tight.host_offload && d4_tight.kv_paged, "4c 1M tight HBM keeps offload=1 paged=1");
    }

    // Case D: Prove-RED floor enforcement — with < 3.0 GiB free post-pool, surplus cure MUST NOT unbind stream_mir or inflate R_dec!
    {
        // use_hbm_all40=true pins hbmL=40 (40 GiB) + ~3 GiB fixed/scratch -> free_pre_kv=46.5 GiB leaves ~2.0 GiB post-pool (< 3.0 GiB floor!)
        const auto d_low = g2m::solve_adaptive_hbm_budget(make_in(46.5, 262144, 1, 8, true, -1, true));
        expect_true(d_low.est_free_bytes < 3ull * kGiB, "Case D tight budget setup must have free_post < 3.0 GiB");
        expect_true(!d_low.rdec_surplus_applied,
                    "Prove-RED: rdec_surplus_applied MUST be false when free_post < 3.0 GiB");
        expect_true(!d_low.stream_mir_unbound,
                    "Prove-RED: stream_mir_unbound MUST be false when free_post < 3.0 GiB");
    }

    // 2) Exhaustive truth tables for Wave 4A SSOT guards in mme_selector_guards.hpp
    // 2a) C1 Route 3B, 64K ring fail-closed, streaming reduce flags, & 1-pass 128K segment cap
    expect_true(g2m::dsv41_c1_idx_scores_stride(true, 131072u, 139328u) == 139328u, "C1 r3b uses dp stride (+8256)");
    expect_true(g2m::dsv41_c1_idx_scores_stride(false, 131072u, 139328u) == 131072u, "C1 !r3b uses base stride");
    expect_true(g2m::dsv41_c1_idx_scores_stride(true, 131072u, 0u) == 131072u, "C1 r3b fail-safe when dp stride 0");
    expect_true(!g2m::dsv41_c1_has_r3b_tail(true, 65536u), "Prove-RED: 65536 ring stride has NO +8256 tail");
    expect_true(!g2m::dsv41_c1_r3b_pair128(true, false, 65536u), "Prove-RED: 65536 ring stride MUST NOT enable pair128 (G2-BUG-58)");
    expect_true(g2m::dsv41_c1_r3b_pair128(true, false, 139328u), "139328 + !r1c enables pair128");
    expect_true(!g2m::dsv41_c1_r3b_pair128(true, true, 139328u), "Route 1C always pairs natively (pair128=false)");

    for (int r3b = 0; r3b <= 1; ++r3b) {
        for (int l20o = 0; l20o <= 1; ++l20o) {
            for (int l : {2, 8, 14, 20, 24}) {
                for (uint32_t cm : {0u, 1u, 2u}) {
                    for (uint32_t st : {0u, 8256u, 65536u, 139328u}) {
                        for (int has_f = 0; has_f <= 1; ++has_f) {
                            const bool got = g2m::dsv41_c1_route3b_active(r3b != 0, l20o != 0, l, cm, st, has_f != 0);
                            const bool layer_ok = l20o ? (l == 20) : (l == 2 || l == 8 || l == 14 || l == 20);
                            const bool exp = (r3b != 0) && layer_ok && (cm <= 1u) && (has_f != 0) && (st > 8256u) && (st != 65536u);
                            expect_true(got == exp, "dsv41_c1_route3b_active exhaustive truth table");
                        }
                    }
                }
            }
        }
    }
    expect_true(g2m::dsv41_c1_idx_reduce_flags(true, true, true, 139328u, 20, false) == 0x200u,
                "R1C non-stream L20 emits bmax128 (0x200)");
    expect_true(g2m::dsv41_c1_idx_reduce_flags(true, true, true, 139328u, 2, false) == 0u,
                "R1C non-stream L2 omits bmax128 (0)");
    expect_true(g2m::dsv41_c1_idx_reduce_flags(true, true, true, 139328u, 20, true) == 0x100u,
                "R1C stream MUST set 0x100 stream_seg (64K wrap + suppress bmax128)");
    expect_true(g2m::dsv41_c1_idx_reduce_flags(true, false, true, 139328u, 20, true) == (0x400u | 0x800u),
                "BF16/F32 stream + r3b MUST set 0x400|0x800 (pair128 locked + 64K wrap)");
    expect_true(g2m::dsv41_c1_idx_reduce_flags(false, false, true, 139328u, 20, true) == 0x800u,
                "BF16/F32 stream + !r3b sets 0x800 (64K wrap, no pair128)");
    expect_true(g2m::dsv41_c1_idx_reduce_flags(true, false, true, 65536u, 20, false) == 0u,
                "Prove-RED: 65536 ring stride non-stream NEVER emits 0x200/0x400");
    expect_true(g2m::dsv41_c1_idx_reduce_flags(true, false, true, 65536u, 20, true) == 0x800u,
                "Prove-RED: 65536 ring stride stream sets 0x800 without 0x400");
    expect_true(g2m::dsv41_c1_stream_idx_seg_cap(true, 139328u, true) == 65536u, "stream_mir forces 64K seg cap");
    expect_true(g2m::dsv41_c1_stream_idx_seg_cap(false, 139328u, true) == 131072u, "!stream_mir + r3b + 139328 -> 1-pass 128K");
    expect_true(g2m::dsv41_c1_stream_idx_seg_cap(false, 131072u, true) == 65536u, "Prove-RED: r3b without +8256 falls back to 64K");
    expect_true(g2m::dsv41_c1_stream_idx_seg_cap(false, 131072u, false) == 131072u, "!stream_mir + !r3b + 131072 -> 1-pass 128K");

    // 2a-ii) C1 Fence-63 indexer patch eligibility SSOT (Route 1C MUST drain_ring, NEVER fast-patch!)
    for (int ch = 0; ch <= 1; ++ch) {
        for (int sm = 0; sm <= 1; ++sm) {
            for (int r1c = 0; r1c <= 1; ++r1c) {
                for (int cl : {4096, 65536, 120064, 131072, 131073, 262144}) {
                    const bool got = g2m::dsv41_c1_f63_idx_patch_eligible(ch != 0, sm != 0, r1c != 0, cl);
                    const bool exp = (ch != 0) && (sm == 0) && (r1c == 0) && (cl <= 131072);
                    expect_true(got == exp, "dsv41_c1_f63_idx_patch_eligible exhaustive truth table");
                }
            }
        }
    }
    expect_true(!g2m::dsv41_c1_f63_idx_patch_eligible(true, false, true, 120064),
                "Prove-RED: Route 1C with unbound !stream_idx_mirror at 120K MUST NOT bypass drain_ring()");
    expect_true(g2m::dsv41_c1_f63_idx_patch_eligible(true, false, false, 120064),
                "Non-Route1C with !stream_idx_mirror at 120K retains Fence-63 fast-patch");

    // 2b) Blade 1B Sinkhorn split eligibility (G2-BUG-07 partition safety!)
    expect_true(g2m::dsv41_sinkhorn_split_eligible(6u, 12u), "UT=6 with 12 free TPCs -> split=1 (12<=12)");
    expect_true(!g2m::dsv41_sinkhorn_split_eligible(8u, 8u), "Prove-RED: UT=8 with 8 free TPCs -> split=0 (no G2-BUG-07 overflow)");
    expect_true(g2m::dsv41_sinkhorn_split_eligible(12u, 24u), "UT=12 with 24 TPCs -> split=1 (24<=24)");
    expect_true(!g2m::dsv41_sinkhorn_split_eligible(13u, 24u), "UT=13 -> split=0");
    expect_true(!g2m::dsv41_sinkhorn_split_eligible(0u, 24u), "UT=0 -> split=0");
    expect_true(g2m::dsv41_sinkhorn_iters_arg(20u, true) == (20u | 0x10000u), "split=1 sets bit 16");
    expect_true(g2m::dsv41_sinkhorn_iters_arg(20u, false) == 20u, "split=0 leaves bit 16 clear");

    // 2c) Blade 2A-4K short-ctx fused Attn eligibility
    expect_true(g2m::dsv41_c1_attn_short_4k_eligible(true, true, 0u, 256u, 1u, 6u, 16u, false, false),
                "4c linear C1 L0/L1 N_kv=256 eligible");
    expect_true(g2m::dsv41_c1_attn_short_4k_eligible(true, true, 0u, 192u, 1u, 6u, 8u, false, false),
                "H=8 N_kv=192 eligible");
    expect_true(!g2m::dsv41_c1_attn_short_4k_eligible(true, true, 0u, 64u, 1u, 6u, 16u, false, false),
                "Prove-RED: N_kv=64 MUST disable c1_attn_short_4k (Stage 1 writes 256 BF16)");
    expect_true(!g2m::dsv41_c1_attn_short_4k_eligible(true, true, 0u, 128u, 1u, 6u, 16u, false, false),
                "Prove-RED: N_kv=128 MUST disable c1_attn_short_4k (Stage 1 writes 256 BF16)");
    expect_true(!g2m::dsv41_c1_attn_short_4k_eligible(true, true, 0u, 256u, 1u, 6u, 16u, false, true),
                "Prove-RED: tree-capable C1 MUST disable c1_attn_short_4k");
    expect_true(!g2m::dsv41_c1_attn_short_4k_eligible(true, true, 2u, 256u, 1u, 6u, 16u, false, false),
                "Prove-RED: att_mode==2 MUST disable c1_attn_short_4k");
    expect_true(!g2m::dsv41_c1_attn_short_4k_eligible(true, true, 0u, 640u, 1u, 6u, 16u, false, false),
                "Prove-RED: N_kv=640 MUST disable c1_attn_short_4k");
    expect_true(!g2m::dsv41_c1_attn_short_4k_eligible(true, true, 0u, 256u, 1u, 8u, 16u, false, false),
                "Prove-RED: UT=8 (>6) MUST disable c1_attn_short_4k");
    expect_true(!g2m::dsv41_c1_attn_short_4k_eligible(false, true, 0u, 256u, 1u, 6u, 16u, false, false),
                "A/B switch --c1-attn-short-4k 0 cleanly disables");
    expect_true(g2m::dsv41_c1_linear_l01_short4k_eligible(true, true, false, false, false, 1u, 6u, 6u, false, 16u),
                "linear C1 L0/L1 (!has_cmp) eligible for att_mode=0 override");
    expect_true(!g2m::dsv41_c1_linear_l01_short4k_eligible(true, true, false, false, false, 1u, 6u, 6u, true, 16u),
                "Prove-RED: has_cmp=true (L2+) MUST NOT override att_mode=2");
    expect_true(!g2m::dsv41_c1_linear_l01_short4k_eligible(true, true, true, false, false, 1u, 6u, 6u, false, 16u),
                "Prove-RED: tree-capable C1 MUST NOT override att_mode=2");
    expect_true(g2m::dsv41_c1_attn_short_4k_manifest_active(true, true, false, true, true, 48ull << 20, 16u),
                "4c TP4 linear DSpark MME-attn SRAM=48MiB reports c1_attn_short_4k_active=true");
    expect_true(!g2m::dsv41_c1_attn_short_4k_manifest_active(true, true, false, true, true, 48ull << 20, 64u),
                "Prove-RED: 8c DP8xEP8 (H_loc=64) MUST report c1_attn_short_4k_active=false");
    expect_true(!g2m::dsv41_c1_attn_short_4k_manifest_active(true, true, false, false, true, 48ull << 20, 16u),
                "Prove-RED: !dspark_enabled MUST report c1_attn_short_4k_active=false");
    expect_true(!g2m::dsv41_c1_attn_short_4k_manifest_active(true, true, false, true, false, 48ull << 20, 16u),
                "Prove-RED: !use_hbm_bf16_dense MUST report c1_attn_short_4k_active=false");
    expect_true(!g2m::dsv41_c1_attn_short_4k_manifest_active(true, true, false, true, true, 44ull << 20, 16u),
                "Prove-RED: SRAM < 45 MiB MUST report c1_attn_short_4k_active=false");
    expect_true(!g2m::dsv41_c1_attn_short_4k_manifest_active(true, true, true, true, true, 48ull << 20, 16u),
                "Prove-RED: tree-capable C1 MUST report c1_attn_short_4k_active=false");

    // 2d) Blade 3d 3L Draft TP-MME policy & 0 B extra HBM invariant
    {
        g2m::DraftTpMoePolicyInput in4{};
        in4.requested = true; in4.dspark_enabled = true; in4.dfly2_enabled = false;
        in4.has_mtp_moe_weights = true; in4.use_moe_fp8_143 = true; in4.use_hbm_bf16_dense = true;
        in4.has_ep8_shards = true; in4.world_size = 4; in4.is_dp2_tp4 = false; in4.tp_size = 4;
        const auto l4 = g2m::resolve_draft_tp_moe_policy(in4);
        expect_true(l4.active && l4.tp_world == 4 && l4.f_loc == 576 && !l4.use_w13_tb && !l4.pad_w13_256,
                    "4c Draft TP4-MME: F_loc=576, use_w13_tb=0, pad=0");
        expect_true(l4.extra_hbm_bytes_3l == 0, "4c Draft TP4-MME MUST use 0 B extra weight HBM");
        expect_true(l4.zb_eloc == 16u && l4.e_half == 8u, "4c Draft TP4-MME QMAN slots = 16 (>= 5*3=15)");

        auto in8 = in4;
        in8.world_size = 8; in8.is_dp2_tp4 = true; in8.tp_size = 4;
        const auto l8 = g2m::resolve_draft_tp_moe_policy(in8);
        expect_true(l8.active && l8.tp_world == 8 && l8.f_loc == 288 && l8.use_w13_tb && l8.pad_w13_256,
                    "8c DP2xTP4 Draft TP8-MME: F_loc=288, use_w13_tb=1, pad=1");
        expect_true(l8.extra_hbm_bytes_3l == 0, "8c Draft TP8-MME MUST use 0 B extra weight HBM");

        // Prove-RED negative checks
        auto bad = in4; bad.requested = false;
        expect_true(!g2m::resolve_draft_tp_moe_policy(bad).active, "A/B --draft-tp-moe 0 disables cleanly");
        bad = in4; bad.dfly2_enabled = true;
        expect_true(!g2m::resolve_draft_tp_moe_policy(bad).active, "Prove-RED: DFly2 disables Draft TP-MME");
        bad = in4; bad.world_size = 2;
        expect_true(!g2m::resolve_draft_tp_moe_policy(bad).active, "Prove-RED: world_size=2 rejected");
        bad = in4; bad.has_ep8_shards = false;
        expect_true(!g2m::resolve_draft_tp_moe_policy(bad).active, "Prove-RED: missing EP8 shards rejected");
        bad = in4; bad.use_moe_fp8_143 = false;
        expect_true(!g2m::resolve_draft_tp_moe_policy(bad).active, "Prove-RED: !use_moe_fp8_143 rejected");
        bad = in4; bad.max_slots = 2;
        expect_true(!g2m::resolve_draft_tp_moe_policy(bad).active, "Prove-RED: raw max_slots=2 (e.g. unadjusted dummy_slot) rejected fail-closed");
        bad = in4; bad.max_slots = 16;
        expect_true(!g2m::resolve_draft_tp_moe_policy(bad).active, "Prove-RED: multi-slot max_slots=16 rejected fail-closed");
    }
}

int main() {
    test_phase35_verify_plan_truth_table();
    test_route1c_pool_budget();
    test_w55_control_laws();
    test_p0_7_big_slots_ssot_truth_table();
    test_wave3a_comm_rs_fp32_ssot();
    test_wave3a_b32_slot_frame_floor();
    test_wave3a_review_hardening_guards();
    test_wave3a_wht32_control_laws();
    test_p0_5_profile_tick_pos_validation();
    test_lock1_hbm_layout_invariants();
    test_p0_8_r1c_lazypark_reuse_invalidation();
    test_e7a_length_aware_dp();
    test_e7b_double_buffered_eplb();
    test_g2_bug_62_hotfix_laws();
    test_lock2_eplb_8rank_chaos_sim();
    test_idx_page_frame_gen();
    test_scaleup_arc_p1_5_and_p2_4();
    test_wave3b_p2_pf_tbo_ssot_and_21l_trajectory();
    test_wave4a_c1_120k_and_ssot_guards();
    std::printf("[PASS] test_dsv41_control_laws: %d checks passed (0 failed)\n", g_checks.load(std::memory_order_relaxed));
    return 0;
}
