// Wave 1.5 Pure-CPU L0 Unit Tests (zero SynapseAI/HPU dependency, runs under ASan/UBSan + TSan + Release).
// Exhaustively verifies:
//   1. Three-segment G_2w2h geometry selector (narrow N in (256,512], wide odd-4w1h-tile N=4608/1536/1152,
//      Prove-RED guard at 96 < M <= 128 -> G_4w1h, even-tile N=5120 -> G_4w1h).
//   2. Deterministic 2-slot FP32 SRAM Split-K2 descriptor synthesis (offsets, 128B alignment, 0 RMW,
//      Prove-RED fail-closed checks on accumulate=true / misaligned K / M>128 / bad c_slot_rows).
//   3. R1-1 pf_att_sp_dedup SSOT (UH=512 iff W=32 + dedup + mon>=1264, Prove-RED rollback).
//   4. R1-2 Route 3B L20-only SSOT + G2-BUG-58 grid-invariant 0x400u pairing flag.
//   5. R1-3 W2HiLo dyn_m_cap=256 SSOT + LPT A/B half balance (Prove-RED fixed skew vs LPT balance).
//
// SPDX-License-Identifier: Apache-2.0
#include "g2m/direct_mme.hpp"
#include "g2m/mme_selector_guards.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using g2m::DType;
using g2m::GemmParams;
using g2m::MmeGeometry;
using g2m::MmeTemplate;

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
    }
}

template <typename Fn>
void check_throws(Fn&& fn, const std::string& msg) {
    ++g_checks;
    try {
        fn();
        ++g_fails;
        std::fprintf(stderr, "[FAIL] expected throw: %s\n", msg.c_str());
    } catch (const std::exception&) {
        // expected
    }
}

GemmParams make_gemm(uint32_t M, uint32_t K, uint32_t N, DType in, DType out, bool trans_b = false) {
    GemmParams p;
    p.M = M;
    p.K = K;
    p.N = N;
    p.dtype_in = in;
    p.dtype_out = out;
    p.trans_b = trans_b;
    p.name = "w15_m" + std::to_string(M) + "_k" + std::to_string(K) + "_n" + std::to_string(N);
    return p;
}

void test_three_segment_2w2h() {
    // 1. Narrow matrices: 256 < N <= 512, M <= 128 -> ALL G_2w2h (gate N=384, wkv/comp N=512)
    const uint32_t narrow_ns[] = {384u, 512u};
    const uint32_t narrow_ms[] = {6u, 8u, 12u, 16u, 24u, 32u, 48u, 64u, 96u, 97u, 128u};
    for (uint32_t N : narrow_ns) {
        for (uint32_t M : narrow_ms) {
            auto g = MmeTemplate::select_geometry(make_gemm(M, 5120u, N, DType::BF16, DType::F32));
            check(g == MmeGeometry::G_2w2h,
                  "narrow N=" + std::to_string(N) + " M=" + std::to_string(M) + " must select G_2w2h");
        }
    }

    // 2. Wide matrices (N=4608 MoE W13 EP8 / sh.w13, N=1536, N=1152):
    //    Silicon-proven on Gaudi2 HL-225 m0:
    //      - M <= 128 -> G_4w1h (G_2w2h leaves Slave EU idle for ALL M<=128 and halves B-SB ports/core -> -10% on N=4608!)
    //      - 129 <= M <= 256 -> G_2w2h (+36% on N=4608 M=256 by activating Slave EU & halving B rereads!)
    const uint32_t wide_ns[] = {1152u, 1536u, 4608u};
    const uint32_t seg_small_ms[] = {8u, 16u, 32u, 48u, 64u, 96u, 97u, 112u, 128u};
    const uint32_t seg_tall_ms[] = {129u, 192u, 256u};
    for (uint32_t N : wide_ns) {
        for (DType dt : {DType::F8, DType::BF16}) {
            for (uint32_t M : seg_small_ms) {
                auto p = make_gemm(M, 5120u, N, dt, DType::BF16);
                check(MmeTemplate::select_geometry(p) == MmeGeometry::G_4w1h,
                      "wide M<=128 N=" + std::to_string(N) + " M=" + std::to_string(M) + " MUST stay G_4w1h");
                auto tmpl = MmeTemplate::synthesize(p);
                check(tmpl.signal_count > 0 && tmpl.engine_mask == 3u,
                      "wide M<=128 synth valid N=" + std::to_string(N) + " M=" + std::to_string(M));
            }
            for (uint32_t M : seg_tall_ms) {
                auto p = make_gemm(M, 5120u, N, dt, DType::BF16);
                check(MmeTemplate::select_geometry(p) == MmeGeometry::G_2w2h,
                      "wide 129<=M<=256 N=" + std::to_string(N) + " M=" + std::to_string(M) + " -> G_2w2h");
                auto tmpl = MmeTemplate::synthesize(p);
                check(tmpl.signal_count > 0 && tmpl.engine_mask == 3u,
                      "wide 129<=M<=256 synth valid N=" + std::to_string(N) + " M=" + std::to_string(M));
            }
        }
    }

    // 3. Even-4w1h-tile matrices (N=1024, 2048, 5120): stay G_4w1h for M<=128, G_2w2h at M=256 (square 256x256 tile!)
    for (uint32_t N : {1024u, 2048u, 5120u}) {
        for (uint32_t M : {8u, 32u, 64u, 96u, 128u}) {
            auto g = MmeTemplate::select_geometry(make_gemm(M, 5120u, N, DType::F8, DType::BF16));
            check(g == MmeGeometry::G_4w1h,
                  "even-tile N=" + std::to_string(N) + " M=" + std::to_string(M) + " -> G_4w1h");
        }
        auto g256 = MmeTemplate::select_geometry(make_gemm(256u, 5120u, N, DType::F8, DType::BF16));
        check(g256 == MmeGeometry::G_2w2h,
              "even-tile N=" + std::to_string(N) + " M=256 -> G_2w2h");
    }

    // 4. Explicit M=512 W2HiLo template synthesis succeeds cleanly
    {
        auto p512 = make_gemm(512u, 2304u, 5120u, DType::F8, DType::BF16);
        p512.fp8_bias_a = 7u;
        p512.fp8_bias_b = 7u;
        auto t512 = MmeTemplate::synthesize(p512);
        check(t512.signal_count > 0 && t512.engine_mask == 3u && !t512.descs.empty(),
              "mme_moe2_f8_t512 synthesis valid");
    }
}

void test_split_k2_synth() {
    // 1. hcmix: [M, 20480] x [20480, 24] (both trans_b=false and production trans_b=true!) BF16 -> F32
    for (bool tb : {false, true}) {
        for (uint32_t M : {6u, 8u, 12u, 24u, 48u, 96u, 128u}) {
            const uint32_t slot_rows = g2m::dsv41_split_k2_row_stride(M, 24u);
            check(slot_rows >= M && ((uint64_t(slot_rows) * 24ull * 4ull) & 127ull) == 0ull,
                  "hcmix slot_rows 128B aligned M=" + std::to_string(M));
            auto p = make_gemm(M, 20480u, 24u, DType::BF16, DType::F32, tb);
            auto sk = MmeTemplate::synthesize_split_k2(p, slot_rows);
            check(sk.engine_mask == 3u && sk.signal_count == 2u && sk.descs.size() == 2u,
                  "hcmix Split-K2 dual-engine 2-desc M=" + std::to_string(M));
            check(sk.descs[0].engine == 0u && sk.descs[1].engine == 1u, "hcmix engines 0 and 1");
            check(sk.descs[0].off_a == 0ull && sk.descs[1].off_a == 10240ull * 2ull, "hcmix off_a half-K");
            const uint64_t exp_b1 = tb ? (10240ull * 2ull) : (10240ull * 24ull * 2ull);
            check(sk.descs[0].off_b == 0ull && sk.descs[1].off_b == exp_b1, "hcmix off_b half-K");
            check(sk.descs[0].off_c0 == 0ull && sk.descs[1].off_c0 == uint64_t(slot_rows) * 24ull * 4ull,
                  "hcmix off_c0 disjoint 128B slot");
            check((sk.descs[1].off_a & 127ull) == 0ull && (sk.descs[1].off_b & 127ull) == 0ull &&
                  (sk.descs[1].off_c0 & 127ull) == 0ull, "hcmix all base offsets 128B aligned");
        }
    }

    // 2. gate: [M, 5120] x [5120, 384] (both trans_b=false and production trans_b=true!) BF16 -> F32
    for (bool tb : {false, true}) {
        for (uint32_t M : {6u, 8u, 12u, 24u, 48u, 96u, 128u}) {
            const uint32_t slot_rows = g2m::dsv41_split_k2_row_stride(M, 384u);
            check(slot_rows == M && ((uint64_t(slot_rows) * 384ull * 4ull) & 127ull) == 0ull,
                  "gate slot_rows exact & 128B aligned M=" + std::to_string(M));
            auto p = make_gemm(M, 5120u, 384u, DType::BF16, DType::F32, tb);
            auto sk = MmeTemplate::synthesize_split_k2(p, slot_rows);
            check(sk.engine_mask == 3u && sk.signal_count == 2u && sk.descs.size() == 2u,
                  "gate Split-K2 dual-engine 2-desc M=" + std::to_string(M));
            check(sk.descs[1].off_a == 2560ull * 2ull, "gate off_a half-K");
            const uint64_t exp_b1 = tb ? (2560ull * 2ull) : (2560ull * 384ull * 2ull);
            check(sk.descs[1].off_b == exp_b1, "gate off_b half-K");
            check(sk.descs[1].off_c0 == uint64_t(slot_rows) * 384ull * 4ull, "gate off_c0 disjoint slot");
        }
    }

    // 3. Prove-RED fail-closed invariants
    {
        auto p_acc = make_gemm(24u, 5120u, 384u, DType::BF16, DType::F32);
        p_acc.accumulate = true;
        check_throws([&]() { (void)MmeTemplate::synthesize_split_k2(p_acc, 24u); },
                     "Split-K2 rejects accumulate=true (no AXI RMW!)");

        auto p_bf16 = make_gemm(24u, 5120u, 384u, DType::BF16, DType::BF16);
        check_throws([&]() { (void)MmeTemplate::synthesize_split_k2(p_bf16, 24u); },
                     "Split-K2 rejects non-F32 output");

        auto p_bigm = make_gemm(192u, 5120u, 384u, DType::BF16, DType::F32);
        check_throws([&]() { (void)MmeTemplate::synthesize_split_k2(p_bigm, 192u); },
                     "Split-K2 rejects M > 128");

        auto p_badk = make_gemm(24u, 192u, 384u, DType::BF16, DType::F32);
        check_throws([&]() { (void)MmeTemplate::synthesize_split_k2(p_badk, 24u); },
                     "Split-K2 rejects K whose half_k*in_bytes is not 128B aligned (K=192 -> half=96*2=192B)");

        auto p_badc = make_gemm(6u, 20480u, 24u, DType::BF16, DType::F32);
        check_throws([&]() { (void)MmeTemplate::synthesize_split_k2(p_badc, 6u); },
                     "Split-K2 rejects unaligned c_slot_rows (6*24*4=576 not 128B aligned)");
    }
}

void test_r1_1_pf_att_sp_ssot() {
    // 4c T=2048 with W=32 + dedup -> UH=512 (4 subplans, all dedicated, 0 host drains)
    check(g2m::dsv41_pf_att_sp_base_uh(true, true, 1264u, 2048u) == 512u, "R1-1 UH=512 on W=32 + dedup");
    check(g2m::dsv41_pf_att_sp_dedup_enabled(true, 4, 4) == true, "R1-1 4c dedup 4 subplans enabled");
    // Prove-RED rollbacks & safety guards
    check(g2m::dsv41_pf_att_sp_base_uh(false, true, 1264u, 2048u) == 256u, "R1-1 rollback dedup=0 -> UH=256");
    check(g2m::dsv41_pf_att_sp_base_uh(true, false, 1264u, 2048u) == 256u, "R1-1 W=16 MUST stay UH=256 (monitor safety)");
    check(g2m::dsv41_pf_att_sp_base_uh(true, true, 1024u, 2048u) == 128u, "R1-1 low monitor count -> UH=128");
    check(g2m::dsv41_pf_att_sp_dedup_enabled(false, 4, 4) == false, "R1-1 4c rollback dedup=0 disables 4-plan dedup");
    check(g2m::dsv41_pf_att_sp_dedup_enabled(true, 4, 8) == false, "R1-1 never dedup 8 subplans (code_pool guard)");
    check(g2m::dsv41_pf_att_sp_dedup_enabled(false, 8, 4) == true, "8c 4-plan dedup preserved");
}

void test_r1_2_route3b_ssot() {
    // L20 active in both modes
    check(g2m::dsv41_route3b_layer_active(true, 20) == true, "L20 active when l20_only=1");
    check(g2m::dsv41_route3b_reduce_flags(true, false, true, 16384u, 20) == 0x200u, "L20 full bmax128 emit");
    // L2/8/14 inactive when l20_only=1 -> G2-BUG-58 MUST pass 0x400u (pair without tail write!) on reduce_paged
    for (int l : {2, 8, 14}) {
        check(g2m::dsv41_route3b_layer_active(true, l) == false, "L" + std::to_string(l) + " inactive when l20_only=1");
        check(g2m::dsv41_route3b_reduce_flags(true, false, true, 16384u, l) == 0x400u,
              "G2-BUG-58 L" + std::to_string(l) + " reduce_paged keeps 128-key pairing (0x400u) without tail write");
        check(g2m::dsv41_route3b_reduce_flags(true, true, true, 16384u, l) == 0u,
              "L" + std::to_string(l) + " reduce_f8_r1c passes 0u cleanly");
        check(g2m::dsv41_route3b_reduce_flags(true, false, false, 16384u, l) == 0x200u,
              "Rollback l20_only=0 restores 0x200u on L" + std::to_string(l));
    }
    check(g2m::dsv41_route3b_reduce_flags(false, false, true, 16384u, 20) == 0u, "route3b=0 -> 0u");
}

void test_r1_3_w2hilo_and_lpt() {
    // W2HiLo dyn_m_cap SSOT
    check(g2m::dsv41_w2_hilo_dyn_m_cap(false, 384, true, true, true) == 256u, "W2HiLo unlocked to 256 when t512+scratch fit");
    check(g2m::dsv41_w2_hilo_dyn_m_cap(false, 384, true, false, true) == 128u, "Rollback dyn_ovf_batch=0 clamps to 128");
    check(g2m::dsv41_w2_hilo_dyn_m_cap(false, 384, true, true, false) == 128u, "Fail-closed can_w2_hilo_256=0 clamps to 128");
    check(g2m::dsv41_w2_hilo_dyn_m_cap(true, 384, true, true, true) == 128u, "DP2xTP4 keeps 128 cap");
    check(g2m::dsv41_w2_hilo_dyn_m_cap(false, 96, true, true, true) == 64u, "Small TG_ver keeps 64");

    // LPT A/B balance: Prove-RED fixed skew (8 hot experts in [0..7], 0 in [24..47]) vs LPT perfect balance
    {
        int cnts[48] = {};
        for (int e = 0; e < 8; ++e) cnts[e] = 100;
        int fixed_a = 0, fixed_b = 0;
        for (int e = 0; e < 48; ++e) {
            if (e < 24) fixed_a += cnts[e]; else fixed_b += cnts[e];
        }
        check(fixed_a == 800 && fixed_b == 0, "Prove-RED fixed split has 800 vs 0 total skew");

        std::vector<int> a, b;
        g2m::dsv41_lpt_assign_halves(cnts, 48, 24, a, b);
        int la = 0, lb = 0;
        std::set<int> seen;
        for (int e : a) { la += cnts[e]; seen.insert(e); }
        for (int e : b) { lb += cnts[e]; seen.insert(e); }
        check(la == 400 && lb == 400, "LPT balances skewed hotspot 800 vs 0 -> 400 vs 400");
        check(a.size() == 4u && b.size() == 4u && seen.size() == 8u, "LPT disjoint & complete");
    }

    // LPT capacity bound under all 48 experts active (heavy Zipf tail)
    {
        int cnts[48] = {};
        for (int e = 0; e < 48; ++e) cnts[e] = (e < 4) ? (200 - e * 20) : (1 + (e % 7));
        std::vector<int> a, b;
        g2m::dsv41_lpt_assign_halves(cnts, 48, 24, a, b);
        check(a.size() == 24u && b.size() == 24u, "LPT respects |A|<=24 and |B|<=24 when all 48 active");
        int la = 0, lb = 0;
        std::set<int> seen;
        for (int e : a) { la += cnts[e]; seen.insert(e); }
        for (int e : b) { lb += cnts[e]; seen.insert(e); }
        check(seen.size() == 48u, "LPT covers all 48 active experts with zero duplicates");
        check(std::abs(la - lb) <= 20, "LPT heavy-tail imbalance <= 20 tokens");
    }

    // LPT single-active expert edge case
    {
        int cnts[48] = {};
        cnts[37] = 15;
        std::vector<int> a, b;
        g2m::dsv41_lpt_assign_halves(cnts, 48, 24, a, b);
        check(a.size() == 1u && a[0] == 37 && b.empty(), "LPT single-active expert assigns cleanly");
    }

    // Exhaustive truth table for TP8 W13 fixed_m_plane (0x1000u) SSOT guard:
    // fixed-size hbm_ovf_exp needs 0x1000u; tiered dyn_moe_ovf_exec MUST NOT set 0x1000u!
    check(g2m::dsv41_tp_w13_fixed_m_plane_flag(false, false) == 0u, "EP8 tiered -> 0u");
    check(g2m::dsv41_tp_w13_fixed_m_plane_flag(false, true)  == 0u, "EP8 fixed -> 0u");
    check(g2m::dsv41_tp_w13_fixed_m_plane_flag(true,  false) == 0u, "TP8 tiered dyn_moe_ovf_exec MUST leave bit-12 clear (0u)");
    check(g2m::dsv41_tp_w13_fixed_m_plane_flag(true,  true)  == 0x1000u, "TP8 fixed hbm_ovf_exp MUST set 0x1000u");
}

}  // namespace

int main() {
    test_three_segment_2w2h();
    test_split_k2_synth();
    test_r1_1_pf_att_sp_ssot();
    test_r1_2_route3b_ssot();
    test_r1_3_w2hilo_and_lpt();
    std::printf("[%s] test_prefill_fastpaths: %d/%d checks passed\n",
                (g_fails == 0) ? "PASS" : "FAIL", g_checks - g_fails, g_checks);
    return (g_fails == 0) ? 0 : 1;
}
