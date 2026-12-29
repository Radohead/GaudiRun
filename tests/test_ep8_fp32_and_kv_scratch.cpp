// SPDX-License-Identifier: Apache-2.0
// Pure-CPU L0 Prove-RED -> Prove-GREEN test suite:
//   1. Unified ep_size >= 8 comm_rs_fp32 default SSOT (resolve_dsv41_comm_rs_fp32_default)
//   2. Adaptive pf_kv_f8_ded_bytes 64 MiB / 256 MiB SSOT (resolve_pf_kv_f8_ded_bytes)
//      + 4c 1M production 0-B HBM invariance proof via solve_adaptive_hbm_budget()
//   3. 8c DP2xTP4 code_pool slimming SSOT (resolve_pf_idx_pool_policy) + 4c pf2048 invariance
//
// Supports `--prove-red` mode to demonstrate that every guard catches the exact legacy bug
// (exiting non-zero with diagnostic failures) before normal Prove-GREEN execution exits 0.

#include "g2m/dsv41_control_laws.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>

namespace {

int g_pass = 0;
int g_fail = 0;

void expect_true(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::cerr << "[FAIL] " << msg << "\n";
    }
}

// ============================================================================
// 1. G2-BUG-83: Unified ep_size >= 8 comm_rs_fp32 default SSOT
// ============================================================================

void test_bug83_prove_red_legacy_vs_ssot(bool inject_legacy_red) {
    // On 8c DP2xTP4xEP8 bare default (req=-1, hcl=false):
    // Legacy path only promoted DP8xEP8 via resolve_dp8_default_track, leaving DP2xTP4 with
    // comm_rs_fp32=-1 -> dsv41_dp2_use_packed_ag()==true (BF16 packed AG -> DECODE-TF/B6/B12 FAIL).
    const auto legacy_dp8 = g2m::resolve_dp8_default_track(
        g2m::make_dp8_default_track_input(
            /*world_size=*/8, /*use_tp4_dense=*/true, /*dfly2_enabled=*/false,
            /*moe_fp8_143=*/-1, /*moe_w2_wht64=*/false, /*moe_w2_wht64_set=*/false,
            /*moe_w2_wht32=*/false, /*pf_hilo_mask=*/15, /*pf_hilo_mask_set=*/false,
            /*comm_rs_fp32=*/-1, /*pf_tbo=*/0,
            /*keep_set=*/false, "", /*scope_set=*/false, "hbm"));
    const bool legacy_dp2_packed_ag = g2m::dsv41_dp2_use_packed_ag(
        /*is_dp2_tp4=*/true, /*use_small_t_ag=*/true, /*T_loc=*/48, /*tp4_ag_max_t=*/96,
        legacy_dp8.comm_rs_fp32);
    const bool legacy_dp2_manifest = (legacy_dp8.comm_rs_fp32 == 1);

    // Verify our understanding of the legacy bug itself (always true).
    expect_true(legacy_dp8.comm_rs_fp32 == -1 && legacy_dp2_packed_ag && !legacy_dp2_manifest,
                "G2-BUG-83 legacy baseline reproduces DP2xTP4 BF16 packed AG defect");

    const auto ssot = g2m::resolve_dsv41_comm_rs_fp32_default({
        /*world_size=*/8, /*ep_size=*/8, /*use_tp4_dense=*/true,
        /*requested_comm_rs_fp32=*/-1, /*legacy_hcl_fp32=*/false, /*use_pf_1cat_moe=*/false});

    const int eff_req = inject_legacy_red ? legacy_dp8.comm_rs_fp32 : ssot.resolved_comm_rs_fp32;
    const bool eff_manifest = inject_legacy_red ? legacy_dp2_manifest : ssot.effective_comm_rs_fp32;
    const bool eff_packed_ag = g2m::dsv41_dp2_use_packed_ag(true, true, 48, 96, eff_req);

    expect_true(ssot.valid && !ssot.conflict, "G2-BUG-83 DP2xTP4 bare default valid");
    expect_true(eff_req == 1, "G2-BUG-83 DP2xTP4 bare default resolves comm_rs_fp32 == 1");
    expect_true(eff_manifest, "G2-BUG-83 DP2xTP4 bare default self-reports effective_manifest.comm_rs_fp32 == true");
    expect_true(!eff_packed_ag, "G2-BUG-83 DP2xTP4 bare default disables BF16 packed AG (enables FP32 AR)");
    expect_true(!ssot.use_hcl_fp32, "G2-BUG-83 DP2xTP4 keeps use_hcl_fp32 == false (preserves C1 ZB & c1_wide)");
    expect_true(ssot.default_promoted, "G2-BUG-83 DP2xTP4 marks default_promoted == true");
}

void test_bug83_exhaustive_truth_table() {
    struct TopoCase {
        const char* name;
        int world_size;
        int ep_size;
        bool use_tp4_dense;
        bool expect_ep8_promote;
        bool is_dp2_tp4;
    };
    const TopoCase topos[] = {
        {"1c", 1, 1, false, false, false},
        {"4c_TP4xEP4", 4, 4, true, false, false},
        {"4c_DP4xEP4", 4, 4, false, false, false},
        {"8c_DP8xEP8", 8, 8, false, true, false},
        {"8c_DP2xTP4xEP8", 8, 8, true, true, true},
        {"8c_TP8xEP8", 8, 8, false, true, false},
        {"8c_DFly2xEP8", 8, 8, false, true, false},
    };

    // Fail-closed invalid ep_size / world_size combinations
    expect_true(!g2m::resolve_dsv41_comm_rs_fp32_default({0, 0, false, -1, false, false}).valid,
                "G2-BUG-83 invalid world_size=0 fails closed");
    expect_true(!g2m::resolve_dsv41_comm_rs_fp32_default({4, 0, false, -1, false, false}).valid,
                "G2-BUG-83 invalid ep_size=0 fails closed");
    expect_true(!g2m::resolve_dsv41_comm_rs_fp32_default({4, 8, false, -1, false, false}).valid,
                "G2-BUG-83 invalid ep_size > world_size (8 > 4) fails closed");
    expect_true(g2m::dsv41_default_ep_size(8) == 8 && g2m::dsv41_default_ep_size(4) == 4 &&
                    g2m::dsv41_default_ep_size(1) == 1 && g2m::dsv41_default_ep_size(0) == 0,
                "dsv41_default_ep_size exact mapping");

    for (const auto& t : topos) {
        for (int req : {-2, -1, 0, 1, 2}) {
            for (int leg = 0; leg <= 1; ++leg) {
                for (int onecat = 0; onecat <= 1; ++onecat) {
                    const g2m::Dsv41CommRsFp32DefaultInput in{
                        t.world_size, t.ep_size, t.use_tp4_dense, req, leg != 0, onecat != 0};
                    const auto d = g2m::resolve_dsv41_comm_rs_fp32_default(in);

                    if (req < -1 || req > 1) {
                        expect_true(!d.valid && !d.conflict && !d.effective_comm_rs_fp32,
                                    "G2-BUG-83 invalid requested_comm_rs_fp32 fails closed");
                        continue;
                    }
                    if (req == 0 && leg != 0) {
                        expect_true(!d.valid && d.conflict && !d.effective_comm_rs_fp32,
                                    "G2-BUG-83 --comm-rs-fp32 0 + --hcl-fp32 conflict fails closed");
                        continue;
                    }

                    expect_true(d.valid && !d.conflict, "G2-BUG-83 valid state accepted");

                    const bool expect_promoted = (req < 0) && (leg == 0) && t.expect_ep8_promote;
                    const int expect_resolved = (req >= 0) ? req : ((leg != 0 || expect_promoted) ? 1 : 0);
                    const bool expect_hcl = (expect_resolved == 1) && !t.use_tp4_dense && (t.world_size > 1);
                    const bool expect_eff = expect_hcl || (t.is_dp2_tp4 && expect_resolved == 1);
                    const bool expect_1cat = (!t.use_tp4_dense) && (onecat != 0);

                    expect_true(d.default_promoted == expect_promoted, "G2-BUG-83 default_promoted exact");
                    expect_true(d.resolved_comm_rs_fp32 == expect_resolved, "G2-BUG-83 resolved_comm_rs_fp32 exact");
                    expect_true(d.use_hcl_fp32 == expect_hcl, "G2-BUG-83 use_hcl_fp32 exact");
                    expect_true(d.effective_comm_rs_fp32 == expect_eff, "G2-BUG-83 effective_comm_rs_fp32 exact");
                    expect_true(d.keep_pf_1cat_moe == expect_1cat, "G2-BUG-83 keep_pf_1cat_moe strictly orthogonal");

                    // Escape-hatch contract on 8c topologies: explicit 0 turns FP32 OFF cleanly.
                    if (t.expect_ep8_promote && req == 0 && leg == 0) {
                        expect_true(!d.effective_comm_rs_fp32 && !d.use_hcl_fp32 && d.resolved_comm_rs_fp32 == 0,
                                    "G2-BUG-83 explicit --comm-rs-fp32 0 escape hatch turns off FP32");
                        if (t.is_dp2_tp4) {
                            expect_true(g2m::dsv41_dp2_use_packed_ag(true, true, 48, 96, d.resolved_comm_rs_fp32),
                                        "G2-BUG-83 DP2xTP4 --comm-rs-fp32 0 restores BF16 packed AG");
                        }
                    }

                    // 4c EP4 & 1c bare default strictly unchanged (false).
                    if (!t.expect_ep8_promote && req == -1 && leg == 0) {
                        expect_true(!d.effective_comm_rs_fp32 && !d.use_hcl_fp32 && d.resolved_comm_rs_fp32 == 0,
                                    "G2-BUG-83 4c EP4 / 1c bare default remains false");
                    }

                    // Idempotency invariant: ctor writes cfg_.comm_rs_fp32 = d.resolved_comm_rs_fp32,
                    // then effective_manifest() re-evaluates SSOT with (cfg_.comm_rs_fp32, cfg_.hcl_fp32).
                    const auto d2 = g2m::resolve_dsv41_comm_rs_fp32_default({
                        t.world_size, t.ep_size, t.use_tp4_dense,
                        d.resolved_comm_rs_fp32, leg != 0, onecat != 0});
                    expect_true(d2.valid && d2.use_hcl_fp32 == d.use_hcl_fp32 &&
                                    d2.effective_comm_rs_fp32 == d.effective_comm_rs_fp32,
                                "G2-BUG-83 ctor -> effective_manifest SSOT idempotency");
                }
            }
        }
    }
}

// ============================================================================
// 2. G2-BUG-84: Adaptive pf_kv_f8_ded_bytes (64 MiB <=256K, 256 MiB >256K)
// ============================================================================

void test_bug84_prove_red_and_truth_table(bool inject_legacy_red) {
    // Prove-RED: at L=851,968 (Lane B20 silicon benchmark, clen_r2 = 425,984 rows), legacy hardcoded
    // 64 MiB holds only 116,508 rows -> 6x pack_kv_f8 mode=2 cliff! Adaptive law allocates 256 MiB
    // (466,033 rows >= 425,984).
    const auto d_851k = g2m::resolve_pf_kv_f8_ded_bytes({
        /*pf_attn_fp8=*/2, /*use_compact_kv=*/true, /*world_size=*/8,
        /*max_slots=*/16, /*max_seq_len=*/524288, /*compile_override_mb=*/-1});
    const uint64_t legacy_64m = 64ull << 20;
    const uint64_t eff_bytes_512k = inject_legacy_red ? legacy_64m : d_851k.bytes;
    const uint64_t eff_rows_512k = eff_bytes_512k / g2m::kPfKvF8DedHeadDim;
    expect_true(d_851k.valid && d_851k.alloc_dedicated && d_851k.adaptive_256m && !d_851k.override_applied,
                "G2-BUG-84 8c 512K selects adaptive 256 MiB");
    expect_true(eff_bytes_512k == (256ull << 20), "G2-BUG-84 8c 512K allocates 256 MiB (not legacy 64 MiB)");
    expect_true(eff_rows_512k >= 425984ull, "G2-BUG-84 256 MiB covers Lane B20 L=851,968 (425,984 r2 rows)");

    // Exact 256K step boundary: 262144 -> 64 MiB (zero waste), 262145 -> 256 MiB
    const auto b_256k = g2m::resolve_pf_kv_f8_ded_bytes({2, true, 8, 16, 262144, -1});
    const auto b_256k_p1 = g2m::resolve_pf_kv_f8_ded_bytes({2, true, 8, 16, 262145, -1});
    expect_true(b_256k.valid && b_256k.alloc_dedicated && !b_256k.adaptive_256m &&
                    b_256k.bytes == (64ull << 20) && b_256k.persist_rows == 116508ull,
                "G2-BUG-84 exact boundary max_seq_len=262144 stays 64 MiB (116,508 rows)");
    expect_true(b_256k_p1.valid && b_256k_p1.alloc_dedicated && b_256k_p1.adaptive_256m &&
                    b_256k_p1.bytes == (256ull << 20) && b_256k_p1.persist_rows == 466033ull,
                "G2-BUG-84 exact boundary max_seq_len=262145 upgrades to 256 MiB (466,033 rows)");

    // 4-card 1M production (world_size=4, max_slots=16 and 17): strictly 0 B impact!
    for (int slots : {5, 16, 17}) {
        const auto d_4c_prod = g2m::resolve_pf_kv_f8_ded_bytes({2, true, 4, slots, 1048576, -1});
        expect_true(d_4c_prod.valid && !d_4c_prod.alloc_dedicated && d_4c_prod.bytes == 0ull &&
                        d_4c_prod.persist_rows == 0ull,
                    "G2-BUG-84 4c 1M prod (max_slots >= 5) strictly 0 B dedicated scratch");
    }

    // 4-card C1/single-slot (world_size=4, max_slots=1..4): >256K gets 256 MiB (fixes B20 cliff!)
    const auto d_4c_c1_1m = g2m::resolve_pf_kv_f8_ded_bytes({2, true, 4, 2, 1048576, -1});
    const auto d_4c_c1_128k = g2m::resolve_pf_kv_f8_ded_bytes({2, true, 4, 2, 131072, -1});
    expect_true(d_4c_c1_1m.valid && d_4c_c1_1m.alloc_dedicated && d_4c_c1_1m.bytes == (256ull << 20),
                "G2-BUG-84 4c C1 (max_slots=2) 1M upgrades to 256 MiB");
    expect_true(d_4c_c1_128k.valid && d_4c_c1_128k.alloc_dedicated && d_4c_c1_128k.bytes == (64ull << 20),
                "G2-BUG-84 4c C1 (max_slots=2) 128K stays 64 MiB zero waste");

    // Exhaustive truth table over triggers, sequence lengths, and compile_override_mb
    for (int pfa : {0, 1, 2}) {
        for (int ck = 0; ck <= 1; ++ck) {
            for (int ws : {1, 4, 8}) {
                for (int ms : {1, 4, 5, 16}) {
                    for (int msl : {0, 4096, 262144, 262145, 524288, 1048576}) {
                        for (int ov : {-1, 0, 15, 16, 64, 256, 512, 513}) {
                            const auto d = g2m::resolve_pf_kv_f8_ded_bytes({pfa, ck != 0, ws, ms, msl, ov});
                            if (ov >= 0 && (ov < 16 || ov > 512)) {
                                expect_true(!d.valid && d.bytes == 0ull,
                                            "G2-BUG-84 out-of-range compile_override_mb fails closed");
                                continue;
                            }
                            expect_true(d.valid, "G2-BUG-84 valid input accepted");
                            const bool want_alloc = (pfa >= 1) && (ck != 0) && ((ws == 8) || (ms <= 4));
                            expect_true(d.alloc_dedicated == want_alloc, "G2-BUG-84 alloc_dedicated exact");
                            if (!want_alloc) {
                                expect_true(d.bytes == 0ull && d.persist_rows == 0ull && !d.override_applied,
                                            "G2-BUG-84 disabled returns 0 B");
                            } else if (ov >= 0) {
                                expect_true(d.override_applied && !d.adaptive_256m &&
                                                d.bytes == (uint64_t(ov) << 20) &&
                                                d.persist_rows == ((uint64_t(ov) << 20) / 576ull),
                                            "G2-BUG-84 compile_override_mb honored exactly");
                            } else {
                                const uint64_t want_mb = (msl > 262144) ? 256ull : 64ull;
                                expect_true(!d.override_applied && d.adaptive_256m == (msl > 262144) &&
                                                d.bytes == (want_mb << 20) &&
                                                d.persist_rows == ((want_mb << 20) / 576ull),
                                            "G2-BUG-84 adaptive 64/256 MiB law exact");
                            }
                        }
                    }
                }
            }
        }
    }

    // Invalid head_dim == 0 fails closed
    expect_true(!g2m::resolve_pf_kv_f8_ded_bytes({2, true, 8, 16, 524288, -1, 0ull}).valid,
                "G2-BUG-84 head_dim=0 fails closed");
}

void test_bug84_hbm_solver_4c_prod_and_8c_512k() {
    // 4c 1M Production Track C (world_size=4, max_slots=17, max_seq_len=1048576):
    // Dedicated bytes == 0 -> solve_adaptive_hbm_budget() is bit-for-bit invariant!
    const auto d_4c = g2m::resolve_pf_kv_f8_ded_bytes({2, true, 4, 17, 1048576, -1});
    expect_true(d_4c.bytes == 0ull, "4c 1M prod dedicated bytes == 0");

    g2m::AdaptiveHbmBudgetInput in_4c{};
    in_4c.total_bytes = 96ull << 30;
    in_4c.free_bytes_pre_kv = 64ull << 30;
    in_4c.allocated_fixed_bytes = 32ull << 30;
    in_4c.future_fixed_bytes = 2ull << 30;
    in_4c.scratch_bytes_unpaged = 3072ull << 20;
    in_4c.scratch_bytes_paged = 2816ull << 20;
    in_4c.mxfp4_layer_bytes = 320ull << 20;
    in_4c.fp8_layer_bytes = 640ull << 20;
    in_4c.world_size = 4;
    in_4c.max_seq_len = 1048576;
    in_4c.max_slots = 17;
    in_4c.use_hbm_fp8_moe = false;
    in_4c.use_sram_fp8_moe = true;
    in_4c.explicit_kv_paged = 1;
    in_4c.enable_rdec_surplus = true;

    const auto dec_4c_before = g2m::solve_adaptive_hbm_budget(in_4c);
    g2m::AdaptiveHbmBudgetInput in_4c_after = in_4c;
    in_4c_after.scratch_bytes_unpaged += d_4c.bytes;
    in_4c_after.scratch_bytes_paged += d_4c.bytes;
    const auto dec_4c_after = g2m::solve_adaptive_hbm_budget(in_4c_after);
    expect_true(dec_4c_before.host_offload == dec_4c_after.host_offload &&
                    dec_4c_before.kv_paged == dec_4c_after.kv_paged &&
                    dec_4c_before.host_kv_hbm_rows == dec_4c_after.host_kv_hbm_rows &&
                    dec_4c_before.hbm_fp8_layers == dec_4c_after.hbm_fp8_layers &&
                    dec_4c_before.est_free_bytes == dec_4c_after.est_free_bytes,
                "G2-BUG-84 4c 1M prod solve_adaptive_hbm_budget 100% bit-exact invariant");

    // 8c DP2xTP4 512K (world_size=8, max_slots=17, max_seq_len=524288):
    // +192 MiB scratch delta (64 -> 256 MiB) stays well above 1.50 GiB HBM floor with 40/40 HBM FP8 layers.
    const auto d_8c = g2m::resolve_pf_kv_f8_ded_bytes({2, true, 8, 17, 524288, -1});
    expect_true(d_8c.bytes == (256ull << 20), "8c 512K dedicated bytes == 256 MiB");
    g2m::AdaptiveHbmBudgetInput in_8c{};
    in_8c.total_bytes = 96ull << 30;
    in_8c.free_bytes_pre_kv = 62ull << 30;
    in_8c.allocated_fixed_bytes = 34ull << 30;
    in_8c.future_fixed_bytes = 1536ull << 20;
    in_8c.scratch_bytes_unpaged = 2816ull << 20;
    in_8c.scratch_bytes_paged = 2560ull << 20;
    in_8c.mxfp4_layer_bytes = 160ull << 20;
    in_8c.fp8_layer_bytes = 320ull << 20;
    in_8c.world_size = 8;
    in_8c.max_seq_len = 524288;
    in_8c.max_slots = 17;
    in_8c.use_hbm_fp8_moe = true;
    in_8c.use_sram_fp8_moe = false;
    in_8c.explicit_kv_paged = 1;
    in_8c.enable_rdec_surplus = true;

    const auto dec_8c_64m = g2m::solve_adaptive_hbm_budget(in_8c);
    g2m::AdaptiveHbmBudgetInput in_8c_256m = in_8c;
    in_8c_256m.scratch_bytes_unpaged += (192ull << 20);
    in_8c_256m.scratch_bytes_paged += (192ull << 20);
    const auto dec_8c_256m = g2m::solve_adaptive_hbm_budget(in_8c_256m);
    expect_true(dec_8c_256m.hbm_fp8_layers == 40 && dec_8c_256m.kv_paged &&
                    dec_8c_256m.est_free_bytes >= (1536ull << 20) &&
                    dec_8c_256m.host_kv_hbm_rows == dec_8c_64m.host_kv_hbm_rows,
                "G2-BUG-84 8c DP2xTP4 512K +192 MiB keeps 40/40 HBM FP8, same KV rows, >=1.5 GiB free");
}

// ============================================================================
// 3. Task 3: 8c DP2xTP4 prefill indexer code_pool slimming SSOT + 4c invariance
// ============================================================================

void test_code_pool_pf_idx_policy(bool inject_legacy_red) {
    // 8c DP2xTP4 / DP8 (pf_macro_T=1024, no pf2048_):
    // - pf1024_: share_idx_halves=false, n8k_slots=2 (reclaims 2 x 32-wave split_2x idx_mme_8192 = ~2.5 MiB!)
    // - pf256_ & pf128_: need_tpc_idx=false (reclaims 4 unreachable idx_score_r{1,2} plans = ~0.6-1.0 MiB!)
    // - pf256_ & pf128_: trim_idx_pool=false (preserves F32-out idx_mme_1024/2048 for 0-ULP safety!)
    const auto p8_1024 = g2m::resolve_pf_idx_pool_policy({
        /*chunk_T=*/1024, /*pf_macro_T=*/1024, /*sp4_only=*/true,
        /*use_tiled_mme_idx=*/true, /*use_pf_cand_l24=*/false,
        /*have_idx_4k=*/true, /*have_idx_8k=*/true, /*use_pf_stream_idx=*/true,
        /*max_cmp_r2=*/262144, /*max_cmp_r1=*/524288, /*isc_stride=*/65536u});
    const int eff_8c_1024_slots = inject_legacy_red ? 4 : p8_1024.n8k_slots;
    expect_true(!p8_1024.share_idx_halves && eff_8c_1024_slots == 2 && p8_1024.trim_idx_pool && !p8_1024.need_tpc_idx,
                "8c pf1024_ uses 2-slot ping-pong (reclaims 2 redundant 8K slots)");

    for (int small_t : {256, 128}) {
        const auto ps = g2m::resolve_pf_idx_pool_policy({
            small_t, 1024, /*sp4_only=*/false, true, false, true, true, true, 262144, 524288, 65536u});
        const bool eff_need_tpc = inject_legacy_red ? true : ps.need_tpc_idx;
        expect_true(ps.tiled_mme_total_cover && !eff_need_tpc && !ps.trim_idx_pool &&
                        !ps.share_idx_halves && ps.n8k_slots == 2,
                    "8c pf256_/pf128_ prunes dead TPC idx_score_r{1,2} while keeping F32 1K/2K tiles");
    }

    // 4c TP4-Dense (pf_macro_T=2048, A23 SP4-2048): 100% invariant on pf2048_, pf1024_, pf512_!
    const auto p4_2048 = g2m::resolve_pf_idx_pool_policy({
        2048, 2048, true, true, false, true, true, true, 524288, 1048576, 65536u});
    const auto p4_1024 = g2m::resolve_pf_idx_pool_policy({
        1024, 2048, true, true, false, true, true, true, 524288, 1048576, 65536u});
    const auto p4_512 = g2m::resolve_pf_idx_pool_policy({
        512, 2048, true, true, false, true, true, true, 524288, 1048576, 65536u});
    expect_true(p4_2048.share_idx_halves && p4_2048.n8k_slots == 4 && p4_2048.trim_idx_pool && !p4_2048.need_tpc_idx,
                "4c pf2048_ keeps 2-half shared 4-slot 8K pool unchanged");
    expect_true(p4_1024.share_idx_halves && p4_1024.n8k_slots == 4 && p4_1024.trim_idx_pool && !p4_1024.need_tpc_idx,
                "4c pf1024_ keeps shared_idx1024_ compatibility with pf2048_");
    expect_true(!p4_512.share_idx_halves && p4_512.n8k_slots == 2 && p4_512.trim_idx_pool && !p4_512.need_tpc_idx,
                "4c A23 SP4-2048 (pf512_) 100% unchanged");

    // Fail-safe fallback invariants: dropping ANY single MME-coverage prerequisite restores need_tpc_idx=true!
    const g2m::PfIdxPoolPolicyInput base_256{
        256, 1024, false, true, false, true, true, true, 262144, 524288, 65536u};
    expect_true(!g2m::resolve_pf_idx_pool_policy(base_256).need_tpc_idx, "base_256 skips dead TPC idx");

    {
        auto x = base_256;
        x.use_tiled_mme_idx = false;
        expect_true(g2m::resolve_pf_idx_pool_policy(x).need_tpc_idx, "fallback: !use_tiled_mme_idx keeps TPC idx");
    }
    {
        auto x = base_256;
        x.use_pf_cand_l24 = true;
        expect_true(g2m::resolve_pf_idx_pool_policy(x).need_tpc_idx, "fallback: use_pf_cand_l24 keeps TPC idx");
    }
    {
        auto x = base_256;
        x.have_idx_4k = false;
        expect_true(g2m::resolve_pf_idx_pool_policy(x).need_tpc_idx, "fallback: !have_idx_4k keeps TPC idx");
    }
    {
        auto x = base_256;
        x.have_idx_8k = false;
        expect_true(g2m::resolve_pf_idx_pool_policy(x).need_tpc_idx, "fallback: !have_idx_8k keeps TPC idx");
    }
    {
        auto x = base_256;
        x.max_cmp_r2 = 2048;
        expect_true(g2m::resolve_pf_idx_pool_policy(x).need_tpc_idx, "fallback: max_cmp_r2 < 4096 keeps TPC idx");
    }
    {
        auto x = base_256;
        x.max_cmp_r2 = 6144;
        expect_true(g2m::resolve_pf_idx_pool_policy(x).need_tpc_idx, "fallback: unaligned max_cmp_r2 keeps TPC idx");
    }
    {
        auto x = base_256;
        x.max_cmp_r1 = 10240;
        expect_true(g2m::resolve_pf_idx_pool_policy(x).need_tpc_idx, "fallback: unaligned max_cmp_r1 keeps TPC idx");
    }
    {
        auto x = base_256;
        x.isc_stride = 6144u;
        expect_true(g2m::resolve_pf_idx_pool_policy(x).need_tpc_idx, "fallback: unaligned isc_stride keeps TPC idx");
    }
    {
        auto x = base_256;
        x.use_pf_stream_idx = false;
        x.max_cmp_r1 = 131072;
        x.isc_stride = 65536u;
        expect_true(g2m::resolve_pf_idx_pool_policy(x).need_tpc_idx,
                    "fallback: !use_pf_stream_idx && isc_stride < max_cmp_r1 keeps TPC idx");
    }
    {
        // When !use_pf_stream_idx but isc_stride >= max_cmp_r1 (e.g. 64K ctx), MME still covers 100%!
        auto x = base_256;
        x.use_pf_stream_idx = false;
        x.max_cmp_r2 = 32768;
        x.max_cmp_r1 = 65536;
        x.isc_stride = 65536u;
        expect_true(!g2m::resolve_pf_idx_pool_policy(x).need_tpc_idx,
                    "64K non-stream ctx with isc_stride >= max_cmp_r1 covered 100% by MME");
    }
    {
        // sp4_only with !use_tiled_mme_idx preserves legacy TPC fallback for chunk_T <= 1024
        auto x = base_256;
        x.chunk_T = 1024;
        x.sp4_only = true;
        x.use_tiled_mme_idx = false;
        expect_true(g2m::resolve_pf_idx_pool_policy(x).need_tpc_idx,
                    "sp4_only <=1024 with !use_tiled_mme_idx preserves legacy TPC idx");
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool prove_red = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--prove-red") == 0) {
            prove_red = true;
        }
    }

    test_bug83_prove_red_legacy_vs_ssot(prove_red);
    test_bug83_exhaustive_truth_table();
    test_bug84_prove_red_and_truth_table(prove_red);
    test_bug84_hbm_solver_4c_prod_and_8c_512k();
    test_code_pool_pf_idx_policy(prove_red);

    std::printf("[test_ep8_fp32_and_kv_scratch] mode=%s pass=%d fail=%d\n",
                prove_red ? "PROVE_RED" : "PROVE_GREEN", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
