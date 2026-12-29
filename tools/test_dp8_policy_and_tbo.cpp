// SPDX-License-Identifier: Apache-2.0
// Lane B18: Pure-CPU L0 Prove-RED / Prove-GREEN unit tests for:
//   - #1A 8c DP8xEP8 Option A (k=14, WHT-64 26/40L + pf_hilo_mask=63 + comm_rs_fp32=1 + pf_tbo=0) SSOT
//   - G2-BUG-79 TBO double-buffered sc_.c_idxs (TboPatchTag::kCIdxs + 128K multi-pair causal audit)
//   - G2-BUG-80 Route 1C iq_to_f8 [256, 16] pair-head output shape contract
//   - Route 1C @ clen <= 4096 N=4096 fast-path & <= 8192 single-page Fence-63 chaining SSOT
//   - Task 3 DP2xTP4 explicit --comm-rs-fp32 1 packed-AG opt-out SSOT
//   - Blade 6-B Group-1 Engram WKV FP8/BF16/MXFP8 dispatch SSOT
#include "g2m/dsv41_control_laws.hpp"
#include "g2m/mme_selector_guards.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {

int g_checks = 0;
int g_failures = 0;

void expect_true(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

template <typename Ex, typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
    ++g_checks;
    try {
        fn();
        ++g_failures;
        std::fprintf(stderr, "[FAIL] expected exception: %s\n", msg);
    } catch (const Ex&) {
    } catch (...) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] unexpected exception type: %s\n", msg);
    }
}

void test_dp8_option_a_default_track_ssot() {
    // 1) Bare 8c DP8xEP8 defaults MUST promote to Option A (k=14, 26/40L WHT-64, mask=63, rs_fp32=1, pf_tbo=0).
    {
        g2m::Dp8DefaultTrackInput in{};
        in.world_size = 8;
        in.use_tp4_dense = false;
        in.dfly2_enabled = false;
        const auto r = g2m::resolve_dp8_default_track(in);
        expect_true(r.is_dp8_ep8, "8c DP8 detected");
        expect_true(r.option_a_default_applied, "8c DP8 bare defaults apply Option A");
        expect_true(r.option_a_defaults_untouched, "8c DP8 bare defaults mark option_a_defaults_untouched=true");
        expect_true(r.moe_fp8_143 == 1, "8c DP8 default moe_fp8_143 == 1");
        expect_true(r.moe_w2_wht64, "8c DP8 default moe_w2_wht64 == true");
        expect_true(r.pf_hilo_mask == 63, "8c DP8 default pf_hilo_mask == 63");
        expect_true(r.comm_rs_fp32 == 1, "8c DP8 default comm_rs_fp32 == 1");
        expect_true(r.pf_tbo == 0, "8c DP8 default pf_tbo MUST stay 0");
        expect_true(r.moe_w2_wht64_scope == "hbm", "8c DP8 default WHT scope == hbm");
        expect_true(r.moe_w2_wht64_hilo_keep == g2m::kDp8OptionAWht64HiloKeep,
                    "8c DP8 default k=14 keep list matches exact Option A spec");

        // Pipe through all downstream Fail-Closed guards to verify full end-to-end consistency.
        const auto rs = g2m::resolve_comm_rs_fp32_policy({r.comm_rs_fp32, false, false, 8, true});
        expect_true(rs.valid && rs.comm_rs_fp32, "8c DP8 Option A comm_rs_fp32 policy valid & active");
        const auto tbo = g2m::resolve_pf_tbo_policy({8, false, r.pf_tbo, 2u, 2u});
        expect_true(tbo.valid && !tbo.enabled, "8c DP8 Option A pf_tbo policy valid & OFF by default");
        const auto wht_cli = g2m::resolve_moe_w2_wht_cli(r.moe_w2_wht64, false);
        expect_true(wht_cli.valid && wht_cli.rot == g2m::WhtRotBlockSize::Wht64, "Option A WHT-64 CLI valid");
        const auto compat = g2m::validate_wht_cli_fp8_143_compat(wht_cli.rot, r.moe_fp8_143);
        expect_true(compat.valid, "Option A WHT-64 + FP8_143 compat valid");
        const uint64_t keep_mask = g2m::parse_layer_mask40(r.moe_w2_wht64_hilo_keep);
        const auto wr = g2m::resolve_moe_w2_wht_mask(
            wht_cli.rot, g2m::parse_wht64_scope(r.moe_w2_wht64_scope),
            /*hbm_fp8_layers=*/40, /*use_moe_fp8_143=*/true, /*f_loc=*/2304, keep_mask);
        expect_true(wr.layer_count == 26, "Option A k=14 keep produces exactly 26/40L WHT-64");
        expect_true((wr.mask & keep_mask) == 0ull, "Option A keep layers strictly excluded from WHT-64");
    }

    // 2) Explicit escape hatches on 8c DP8 MUST work cleanly (and invalid combos MUST fail closed).
    {
        g2m::Dp8DefaultTrackInput in{};
        in.world_size = 8;
        in.requested_moe_fp8_143 = 0;  // explicit FP8_152 escape hatch
        const auto r = g2m::resolve_dp8_default_track(in);
        expect_true(r.moe_fp8_143 == 0 && !r.moe_w2_wht64 && r.moe_w2_wht64_hilo_keep.empty(),
                    "--moe-fp8-143 0 cleanly disables default WHT-64");
        expect_true(!r.option_a_default_applied, "FP8_152 override clears option_a_default_applied");
        const auto wht_cli = g2m::resolve_moe_w2_wht_cli(r.moe_w2_wht64, false);
        expect_true(g2m::validate_wht_cli_fp8_143_compat(wht_cli.rot, r.moe_fp8_143).valid,
                    "--moe-fp8-143 0 alone passes WHT compat check");
    }
    {
        // Prove-RED: explicit --moe-fp8-143 0 + --moe-w2-wht64 1 MUST fail closed!
        g2m::Dp8DefaultTrackInput in{};
        in.world_size = 8;
        in.requested_moe_fp8_143 = 0;
        in.requested_moe_w2_wht64 = 1;
        const auto r = g2m::resolve_dp8_default_track(in);
        const auto wht_cli = g2m::resolve_moe_w2_wht_cli(r.moe_w2_wht64, false);
        expect_true(!g2m::validate_wht_cli_fp8_143_compat(wht_cli.rot, r.moe_fp8_143).valid,
                    "Prove-RED: --moe-fp8-143 0 + --moe-w2-wht64 1 MUST fail closed");
    }
    {
        g2m::Dp8DefaultTrackInput in{};
        in.world_size = 8;
        in.requested_moe_w2_wht64 = 0;  // explicit W2-HiLo escape hatch
        const auto r = g2m::resolve_dp8_default_track(in);
        expect_true(r.moe_fp8_143 == 1 && !r.moe_w2_wht64 && r.pf_hilo_mask == 63 && r.comm_rs_fp32 == 1,
                    "--moe-w2-wht64 0 keeps FP8_143 + mask=63 + rs_fp32=1 while disabling WHT-64");
    }
    {
        g2m::Dp8DefaultTrackInput in{};
        in.world_size = 8;
        in.requested_comm_rs_fp32 = 0;  // explicit BF16 RS escape hatch
        const auto r = g2m::resolve_dp8_default_track(in);
        expect_true(r.comm_rs_fp32 == 0, "--comm-rs-fp32 0 escape hatch honored");
        // Prove-RED: --comm-rs-fp32 0 + legacy --hcl-fp32 MUST fail closed!
        expect_true(!g2m::resolve_comm_rs_fp32_policy({r.comm_rs_fp32, true, false, 8, true}).valid,
                    "Prove-RED: --comm-rs-fp32 0 + --hcl-fp32 MUST fail closed");
    }
    {
        g2m::Dp8DefaultTrackInput in{};
        in.world_size = 8;
        in.requested_pf_hilo_mask = 15;
        const auto r = g2m::resolve_dp8_default_track(in);
        expect_true(r.pf_hilo_mask == 15 && !r.option_a_default_applied,
                    "--pf-hilo-mask 15 escape hatch honored");
    }
    {
        g2m::Dp8DefaultTrackInput in{};
        in.world_size = 8;
        in.moe_w2_wht64_hilo_keep_set = true;
        in.requested_hilo_keep = "";  // explicit empty -> 40/40L WHT-64
        const auto r = g2m::resolve_dp8_default_track(in);
        expect_true(r.moe_w2_wht64 && r.moe_w2_wht64_hilo_keep.empty(),
                    "explicit empty --moe-w2-wht64-hilo-keep overrides k=14 to 40/40L");
        const auto wr = g2m::resolve_moe_w2_wht_mask(
            g2m::WhtRotBlockSize::Wht64, g2m::Wht64Scope::Hbm, 40, true, 2304,
            g2m::parse_layer_mask40(r.moe_w2_wht64_hilo_keep));
        expect_true(wr.layer_count == 40, "explicit empty keep yields 40/40L WHT-64");
    }
    {
        g2m::Dp8DefaultTrackInput in{};
        in.world_size = 8;
        in.requested_moe_w2_wht32 = true;  // WHT-32 alone MUST suppress auto WHT-64
        const auto r = g2m::resolve_dp8_default_track(in);
        expect_true(!r.moe_w2_wht64, "--moe-w2-wht32 1 suppresses auto WHT-64");
        expect_true(g2m::resolve_moe_w2_wht_cli(r.moe_w2_wht64, true).valid,
                    "--moe-w2-wht32 1 passes CLI conflict check");
        // Prove-RED: explicit --moe-w2-wht64 1 + --moe-w2-wht32 1 MUST still fail closed!
        in.requested_moe_w2_wht64 = 1;
        const auto r_bad = g2m::resolve_dp8_default_track(in);
        expect_true(!g2m::resolve_moe_w2_wht_cli(r_bad.moe_w2_wht64, true).valid,
                    "Prove-RED: explicit WHT-64 + WHT-32 MUST fail closed");
    }
    {
        g2m::Dp8DefaultTrackInput in{};
        in.world_size = 8;
        in.requested_pf_tbo = 1;
        const auto r = g2m::resolve_dp8_default_track(in);
        expect_true(r.pf_tbo == 1 && !r.option_a_default_applied,
                    "explicit --pf-tbo 1 preserved without altering default=0");
    }

    // 3) Non-DP8 topologies (1c, 4c TP4, 4c DP4, 8c DP2xTP4, 8c dfly2) MUST stay 100% untouched!
    struct NonDp8Case {
        int w;
        bool tp4;
        bool dfly2;
        const char* name;
    };
    const NonDp8Case cases[] = {
        {1, false, false, "1c"},
        {4, true, false, "4c TP4xEP4"},
        {4, false, false, "4c DP4xEP4"},
        {8, true, false, "8c DP2xTP4xEP8"},
        {8, false, true, "8c dfly2"},
    };
    for (const auto& c : cases) {
        g2m::Dp8DefaultTrackInput in{};
        in.world_size = c.w;
        in.use_tp4_dense = c.tp4;
        in.dfly2_enabled = c.dfly2;
        const auto r = g2m::resolve_dp8_default_track(in);
        expect_true(!r.is_dp8_ep8 && !r.option_a_default_applied, c.name);
        expect_true(r.moe_fp8_143 == -1 && !r.moe_w2_wht64 && r.pf_hilo_mask == 15 &&
                        r.comm_rs_fp32 == -1 && r.pf_tbo == 0 && r.moe_w2_wht64_hilo_keep.empty(),
                    "non-DP8 topology defaults 100% unchanged");
    }

    // 4) Single SSOT builder make_dp8_default_track_input consistency & untouched-vs-explicit provenance.
    {
        const auto in_bare = g2m::make_dp8_default_track_input(
            8, false, false, -1, false, false, false, 15, false, -1, 0, false, "", false, "hbm");
        const auto r_bare = g2m::resolve_dp8_default_track(in_bare);
        expect_true(r_bare.option_a_default_applied && r_bare.option_a_defaults_untouched,
                    "make_dp8_default_track_input bare 8c DP8 sets untouched=true");

        const auto in_manual = g2m::make_dp8_default_track_input(
            8, false, false, 1, true, true, false, 63, true, 1, 0,
            true, g2m::kDp8OptionAWht64HiloKeep, true, "hbm");
        const auto r_manual = g2m::resolve_dp8_default_track(in_manual);
        expect_true(r_manual.option_a_default_applied && !r_manual.option_a_defaults_untouched,
                    "explicit Option A flags set option_a_default_applied=true but untouched=false");

        const auto in_prog_mask = g2m::make_dp8_default_track_input(
            8, false, false, -1, false, false, false, 7, /*pf_hilo_mask_set=*/false, -1, 0, false, "", false, "hbm");
        const auto r_prog = g2m::resolve_dp8_default_track(in_prog_mask);
        expect_true(r_prog.pf_hilo_mask == 7 && !r_prog.option_a_default_applied,
                    "programmatic non-default pf_hilo_mask=7 preserved identically across engine/server/test");
    }
}

void test_g2_bug_80_iq_to_f8_shape_contract() {
    const auto d = g2m::dsv41_iq_to_f8_out_dims(128u, 32u);
    expect_true(d.dim0 == 256u && d.dim1 == 16u, "iq_to_f8 dims for (128,32) == [256, 16]");
    g2m::validate_iq_to_f8_out_shape(256u, 16u, 128u, 32u);

    // Prove-RED: legacy bugged [128, 32] shape MUST throw std::logic_error!
    expect_throws<std::logic_error>(
        [] { g2m::validate_iq_to_f8_out_shape(128u, 32u, 128u, 32u); },
        "Prove-RED (G2-BUG-80): [128, 32] odd-head clipping shape MUST fail closed");
    expect_throws<std::logic_error>(
        [] { g2m::validate_iq_to_f8_out_shape(256u, 32u, 128u, 32u); },
        "Prove-RED (G2-BUG-80): wrong dim1=32 MUST fail closed");
    expect_throws<std::invalid_argument>(
        [] { (void)g2m::dsv41_iq_to_f8_out_dims(64u, 32u); },
        "Prove-RED: unsupported k_idx_dim=64 MUST fail closed");
    expect_throws<std::invalid_argument>(
        [] { (void)g2m::dsv41_iq_to_f8_out_dims(128u, 31u); },
        "Prove-RED: odd head count MUST fail closed");
    expect_throws<std::invalid_argument>(
        [] { (void)g2m::dsv41_iq_to_f8_out_dims(128u, 16u); },
        "Prove-RED: non-32 head count (hp<16 kernel) MUST fail closed");
}

void test_route1c_4k_short_circuit_and_single_page_chain() {
    const int clens[] = {0, 128, 512, 513, 2051, 4096, 4097, 8192, 8193, 16384, 64000, 131072};
    for (int clen : clens) {
        for (int r1c = 0; r1c <= 1; ++r1c) {
            for (int chain = 0; chain <= 1; ++chain) {
                for (int has4k = 0; has4k <= 1; ++has4k) {
                    const bool fast4k = g2m::dsv41_c1_route1c_use_4k_fast_path(r1c != 0, clen, has4k != 0);
                    const bool want4k = (r1c != 0) && (has4k != 0) && (clen > 512) && (clen <= 4096);
                    expect_true(fast4k == want4k, "route1c 4k fast-path boundary exact");

                    const bool sp_chain =
                        g2m::dsv41_c1_route1c_single_page_chain_eligible(r1c != 0, chain != 0, clen);
                    const bool want_sp = (r1c != 0) && (chain != 0) && (clen > 512) && (clen <= 8192);
                    expect_true(sp_chain == want_sp, "route1c single-page chain boundary exact");

                    // Legacy multi-page Fence-63 predicate stays false whenever route1c=1 (zero test weakening!).
                    const bool legacy_f63 =
                        g2m::dsv41_c1_f63_idx_patch_eligible(chain != 0, /*stream_idx_mirror=*/false, r1c != 0, clen);
                    expect_true(!(sp_chain && legacy_f63),
                                "single-page route1c chain and non-route1c f63 predicate strictly disjoint");
                }
            }
        }
    }
    // Concrete 4K decode points: L2/L8/L14 clen=2051 -> 4K fast path + single-page chain;
    // L20..L36 clen=4102 -> N=8192 + single-page chain (still 0 host drain_ring!).
    expect_true(g2m::dsv41_c1_route1c_use_4k_fast_path(true, 2051, true), "pos=4K L2/8/14 (clen=2051) uses N=4096");
    expect_true(!g2m::dsv41_c1_route1c_use_4k_fast_path(true, 4102, true), "pos=4K L20..36 (clen=4102) uses N=8192");
    expect_true(g2m::dsv41_c1_route1c_single_page_chain_eligible(true, true, 4102),
                "pos=4K L20..36 (clen=4102) stays single-page Fence-63 chained");
    expect_true(!g2m::dsv41_c1_route1c_single_page_chain_eligible(true, true, 8193),
                "clen=8193 (>1 page) exits single-page chain to multi-page path");
}

void test_dp2_packed_ag_and_blade6b_engram_wkv_ssot() {
    // Task 3: DP2xTP4 packed AG opt-out ONLY on explicit --comm-rs-fp32 1
    const int tlocs[] = {6, 36, 96, 97, 128};
    const int reqs[] = {-1, 0, 1};
    for (int dp2 = 0; dp2 <= 1; ++dp2) {
        for (int sag = 0; sag <= 1; ++sag) {
            for (int t : tlocs) {
                for (int req : reqs) {
                    const bool got = g2m::dsv41_dp2_use_packed_ag(dp2 != 0, sag != 0, t, 96, req);
                    const bool want = (dp2 != 0) && (sag != 0) && (t <= 96) && (req != 1);
                    expect_true(got == want, "dsv41_dp2_use_packed_ag truth table exact");
                }
            }
        }
    }

    // Blade 6-B: Group-1 Engram WKV 16-state truth table matching Group 0 precedence.
    for (int fp8 = 0; fp8 <= 1; ++fp8) {
        for (int hilo = 0; hilo <= 1; ++hilo) {
            for (int bf16 = 0; bf16 <= 1; ++bf16) {
                for (int mxfp8 = 0; mxfp8 <= 1; ++mxfp8) {
                    const auto m = g2m::dsv41_resolve_engram_wkv_mode(
                        fp8 != 0, hilo != 0, bf16 != 0, mxfp8 != 0);
                    g2m::EngramWkvMode want = g2m::EngramWkvMode::Mxfp8_Tpc;
                    if (fp8 != 0) {
                        want = (hilo != 0) ? g2m::EngramWkvMode::Fp8_HiLo : g2m::EngramWkvMode::Fp8_1Pass;
                    } else if (bf16 != 0 && mxfp8 == 0) {
                        want = g2m::EngramWkvMode::Bf16_Mme;
                    }
                    expect_true(m == want, "Blade 6-B EngramWkvMode 16-state truth table exact");
                }
            }
        }
    }
}

void test_g2_bug_79_tbo_128k_c_idxs_isolation() {
    expect_true(static_cast<int>(g2m::TboPatchTag::kCIdxs) == 37, "TboPatchTag::kCIdxs == 37");
    expect_true(static_cast<int>(g2m::TboPatchTag::kCIdxs) != 11 &&
                    static_cast<int>(g2m::TboPatchTag::kCIdxs) != 16,
                "TboPatchTag::kCIdxs disjoint from multi_p c_idxs tags 11/16");

    // 128K full prefill = 8 TBO pairs x 15 reuse layers x 2 MBs = 240 isolated c_idxs reads.
    const auto ok128k = g2m::simulate_dsv41_tbo_21l_schedule(0, 131072, 131072, 21, true, /*inject_causal_bug=*/0);
    expect_true(ok128k.summary.causal_ok, "128K TBO schedule causal_ok");
    expect_true(ok128k.summary.tbo_pairs_dispatched == 8, "128K dispatches 8 TBO pairs");
    expect_true(ok128k.summary.c_idxs_reuse_isolated_checks == 240u,
                "128K checks all 240 (8 pairs x 15 reuse layers x 2 MBs) isolated c_idxs reads");

    // Prove-RED: legacy single-buffered sc_.c_idxs bug MUST fail immediately at L3 MB0!
    const auto red128k = g2m::simulate_dsv41_tbo_21l_schedule(0, 131072, 131072, 21, true, /*inject_causal_bug=*/3);
    expect_true(!red128k.summary.causal_ok,
                "Prove-RED (G2-BUG-79): single-buffered c_idxs clobber at 128K MUST fail");

    // --tbo-debug-stop-layer fail-closed range validation (-1 = off, 0..19 = symmetric L0..L19 PostMoE tap).
    expect_true(g2m::dsv41_tbo_debug_stop_layer_valid(-1), "tbo_debug_stop_layer=-1 valid");
    expect_true(g2m::dsv41_tbo_debug_stop_layer_valid(0), "tbo_debug_stop_layer=0 valid");
    expect_true(g2m::dsv41_tbo_debug_stop_layer_valid(19), "tbo_debug_stop_layer=19 valid");
    expect_true(!g2m::dsv41_tbo_debug_stop_layer_valid(-2), "Prove-RED: tbo_debug_stop_layer=-2 rejected");
    expect_true(!g2m::dsv41_tbo_debug_stop_layer_valid(20), "Prove-RED: tbo_debug_stop_layer=20 rejected");
    expect_true(!g2m::dsv41_tbo_debug_stop_layer_valid(40), "Prove-RED: tbo_debug_stop_layer=40 rejected");
}

void test_batch_b1_route1c_stream_and_route3b_flags() {
    constexpr uint32_t kDpStrideR3b = 131072u + 8256u;
    // Route 1C + Route 3B streaming (do_stream=true) MUST set 0x100u (stream_seg) for 64K ring wrap!
    expect_true(g2m::dsv41_c1_idx_reduce_flags(true, true, true, kDpStrideR3b, 20, /*do_stream=*/true) == 0x100u,
                "Route 1C streaming L20 sets 0x100u stream_seg");
    expect_true(g2m::dsv41_c1_idx_reduce_flags(true, true, true, kDpStrideR3b, 2, /*do_stream=*/true) == 0x100u,
                "Route 1C streaming L2 sets 0x100u stream_seg");
    // Non-streaming L20 with route3b_l20_only=true MUST set 0x200u (emit_bmax128); L2/L24 MUST clear it!
    expect_true(g2m::dsv41_c1_idx_reduce_flags(true, true, true, kDpStrideR3b, 20, /*do_stream=*/false) == 0x200u,
                "Route 1C non-streaming L20 sets 0x200u emit_bmax128");
    expect_true(g2m::dsv41_c1_idx_reduce_flags(true, true, true, kDpStrideR3b, 2, /*do_stream=*/false) == 0u,
                "Route 1C non-streaming L2 omits bmax128 under route3b_l20_only");
    expect_true(g2m::dsv41_c1_idx_reduce_flags(true, true, true, kDpStrideR3b, -1, /*do_stream=*/false) == 0u,
                "Prove-RED: passing layer_l=-1 drops L20 0x200u emit_bmax128");
    // Non-Route-1C Route 3B streaming preserves G2-BUG-58 0x400u pair128 | 0x800u stream wrap.
    expect_true(g2m::dsv41_c1_idx_reduce_flags(true, false, true, kDpStrideR3b, 20, /*do_stream=*/true) == (0x400u | 0x800u),
                "Non-Route-1C streaming preserves pair128 (0x400u) | stream wrap (0x800u)");
}

}  // namespace

int main() {
    test_dp8_option_a_default_track_ssot();
    test_g2_bug_80_iq_to_f8_shape_contract();
    test_route1c_4k_short_circuit_and_single_page_chain();
    test_dp2_packed_ag_and_blade6b_engram_wkv_ssot();
    test_g2_bug_79_tbo_128k_c_idxs_isolation();
    test_batch_b1_route1c_stream_and_route3b_flags();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_dp8_policy_and_tbo: FAILED (%d/%d checks failed)\n", g_failures, g_checks);
        return 1;
    }
    std::printf("test_dp8_policy_and_tbo: PASS (%d checks)\n", g_checks);
    return 0;
}
