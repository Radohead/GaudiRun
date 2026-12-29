// SPDX-License-Identifier: Apache-2.0
// Pure-CPU L0 unit tests for Wave 2A (R1-4 WHT-64 1-Pass W2 + R1-5 Dense 40L Symmetric HiLo SSOT).
// Covers Prove-RED fault injections (G2-BUG-38 PF/Dec asymmetry, mxfp4_deq bit-17 slot_idx>=0,
// TP8 F_loc=288 odd KB fail-closed, invalid masks/ops) and Prove-GREEN exhaustive truth tables.
#include "g2m/mme_selector_guards.hpp"

#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

using namespace g2m;

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CHECK_THROWS(expr, ExcType)                                                              \
    do {                                                                                         \
        bool caught_ = false;                                                                    \
        try {                                                                                    \
            (void)(expr);                                                                        \
        } catch (const ExcType&) {                                                               \
            caught_ = true;                                                                      \
        }                                                                                        \
        if (!caught_) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: expected %s for: %s\n", __FILE__, __LINE__,        \
                         #ExcType, #expr);                                                       \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

static void test_wht64_scope_and_mask_parser() {
    CHECK(parse_wht64_scope("hbm") == Wht64Scope::Hbm);
    CHECK(parse_wht64_scope("all40") == Wht64Scope::All40);
    CHECK(std::string(wht64_scope_name(Wht64Scope::Hbm)) == "hbm");
    CHECK(std::string(wht64_scope_name(Wht64Scope::All40)) == "all40");
    // Prove-RED: unknown / uppercase / empty scope fails closed.
    CHECK_THROWS(parse_wht64_scope(""), std::invalid_argument);
    CHECK_THROWS(parse_wht64_scope("HBM"), std::invalid_argument);
    CHECK_THROWS(parse_wht64_scope("sram"), std::invalid_argument);

    CHECK(parse_layer_mask40("") == 0ull);
    CHECK(parse_layer_mask40("none") == 0ull);
    CHECK(parse_layer_mask40("all") == kDsv41LayerMaskAll40);
    CHECK(parse_layer_mask40("0x000000001f") == 0x1full);
    CHECK(parse_layer_mask40("0xffffffffff") == kDsv41LayerMaskAll40);
    CHECK(parse_layer_mask40("L03,L01,13,37-39") ==
          ((1ull << 3) | (1ull << 1) | (1ull << 13) | (1ull << 37) | (1ull << 38) | (1ull << 39)));
    CHECK(popcount_mask40(parse_layer_mask40("0-39")) == 40);
    CHECK(format_layer_mask40_hex(0x1full) == "0x000000001f");
    CHECK(format_layer_mask40_hex(kDsv41LayerMaskAll40) == "0xffffffffff");

    // Prove-RED: out-of-range layers, >40-bit hex, reversed ranges, garbage tokens.
    CHECK_THROWS(parse_layer_mask40("40"), std::invalid_argument);
    CHECK_THROWS(parse_layer_mask40("L40"), std::invalid_argument);
    CHECK_THROWS(parse_layer_mask40("0x10000000000"), std::invalid_argument);
    CHECK_THROWS(parse_layer_mask40("10-5"), std::invalid_argument);
    CHECK_THROWS(parse_layer_mask40("1,,2"), std::invalid_argument);
    CHECK_THROWS(parse_layer_mask40("abc"), std::invalid_argument);
}

static void test_wht64_mask_resolution_and_fail_closed() {
    // Disabled -> empty valid mask regardless of topology.
    {
        const auto r = resolve_moe_w2_wht64_mask(false, Wht64Scope::All40, 5, false, 288, 0ull);
        CHECK(r.valid && r.mask == 0ull && r.layer_count == 0);
    }
    // Prove-RED: FP8_152 (!use_moe_fp8_143) fails closed.
    {
        const auto r = resolve_moe_w2_wht64_mask(true, Wht64Scope::Hbm, 40, false, 2304, 0ull);
        CHECK(!r.valid && r.mask == 0ull);
    }
    // Prove-RED: TP8-MoE (F_loc=288, 288 % 64 != 0, odd KB=9) fails closed!
    {
        const auto r = resolve_moe_w2_wht64_mask(true, Wht64Scope::Hbm, 40, true, 288, 0ull);
        CHECK(!r.valid && r.mask == 0ull);
    }
    // 4c HBM scope (hbmL=5, F_loc=2304, keep=0) -> layers 0..4 only (never SRAM rolling layers!).
    {
        const auto r = resolve_moe_w2_wht64_mask(true, Wht64Scope::Hbm, 5, true, 2304, 0ull);
        CHECK(r.valid && r.mask == 0x1full && r.layer_count == 5);
        for (int l = 0; l < 40; ++l) {
            CHECK(dsv41_layer_uses_wht64(r.mask, l) == (l < 5));
            // On WHT-64 layers, W2HiLo MUST be false for both PF and Dec; on non-WHT-64 layers, preserve W2HiLo.
            CHECK(dsv41_layer_uses_w2_hilo(true, false, r.mask, l, true) == (l >= 5));
            CHECK(dsv41_layer_uses_w2_hilo(true, false, r.mask, l, false) == (l >= 5));
        }
    }
    // 4c HBM scope with hilo_keep={L01,L03} -> L00,L02,L04 WHT-64, L01,L03 + L05..L39 W2HiLo.
    {
        const uint64_t keep = parse_layer_mask40("L01,L03");
        const auto r = resolve_moe_w2_wht64_mask(true, Wht64Scope::Hbm, 5, true, 2304, keep);
        CHECK(r.valid && r.mask == ((1ull << 0) | (1ull << 2) | (1ull << 4)) && r.layer_count == 3);
    }
    // 4c TP4-MoE (F_loc=576 = 9*64) & 8c EP8 (hbmL=40, F_loc=2304) all40 with k=4 keep.
    {
        const uint64_t keep = parse_layer_mask40("L03,L01,L13,L11");
        const auto r4 = resolve_moe_w2_wht64_mask(true, Wht64Scope::All40, 8, true, 576, keep);
        CHECK(r4.valid && r4.layer_count == 36);
        CHECK(!dsv41_layer_uses_wht64(r4.mask, 3));
        CHECK(!dsv41_layer_uses_wht64(r4.mask, 1));
        CHECK(!dsv41_layer_uses_wht64(r4.mask, 13));
        CHECK(!dsv41_layer_uses_wht64(r4.mask, 11));
        CHECK(dsv41_layer_uses_wht64(r4.mask, 0));
        CHECK(dsv41_layer_uses_wht64(r4.mask, 39));

        const auto r8 = resolve_moe_w2_wht64_mask(true, Wht64Scope::Hbm, 40, true, 2304, 0ull);
        CHECK(r8.valid && r8.mask == kDsv41LayerMaskAll40 && r8.layer_count == 40);
    }
}

static void test_wht64_pf_dec_symmetry_prove_red() {
    // Prove-GREEN: identical PF & Dec masks pass.
    validate_wht64_pf_dec_symmetry(0x1full, 0x1full);
    validate_wht64_pf_dec_symmetry(kDsv41LayerMaskAll40, kDsv41LayerMaskAll40);
    validate_wht64_pf_dec_symmetry(0ull, 0ull);

    // Prove-RED (G2-BUG-38): breaking PF/Dec symmetry on ANY single layer MUST throw!
    for (int l = 0; l < 40; ++l) {
        const uint64_t bit = uint64_t(1) << l;
        CHECK_THROWS(validate_wht64_pf_dec_symmetry(kDsv41LayerMaskAll40, kDsv41LayerMaskAll40 ^ bit),
                     std::logic_error);
        CHECK_THROWS(validate_wht64_pf_dec_symmetry(bit, 0ull), std::logic_error);
    }
}

static void test_mxfp4_deq_bit17_safety_guard() {
    // Prove-GREEN: startup pre-dequant (slot_idx < 0, ks == 1, rot == true, write_cscale == true).
    const uint32_t startup_ks = dsv41_mxfp4_deq_wht64_ksplits(1u, true, true, -1);
    CHECK(startup_ks == (1u | (1u << 16) | (1u << 17)));
    // Prove-GREEN: runtime SRAM all40 (slot_idx >= 0, ks == 3, rot == true, write_cscale == false).
    const uint32_t rt_ks = dsv41_mxfp4_deq_wht64_ksplits(3u, true, false, 0);
    CHECK(rt_ks == (3u | (1u << 16)));
    // Prove-GREEN: non-rotated standard deq.
    CHECK(dsv41_mxfp4_deq_wht64_ksplits(4u, false, false, 7) == 4u);

    // Prove-RED: bit 17 (write_cscale) with slot_idx >= 0 MUST throw (would overwrite i32 exp_list!).
    CHECK_THROWS(dsv41_mxfp4_deq_wht64_ksplits(1u, true, true, 0), std::logic_error);
    CHECK_THROWS(dsv41_mxfp4_deq_wht64_ksplits(1u, true, true, 12), std::logic_error);
    // Prove-RED: bit 17 with ks != 1 or rot == false MUST throw.
    CHECK_THROWS(dsv41_mxfp4_deq_wht64_ksplits(3u, true, true, -1), std::logic_error);
    CHECK_THROWS(dsv41_mxfp4_deq_wht64_ksplits(1u, false, true, -1), std::logic_error);
    // Prove-RED: invalid ks == 0 or > 0xffff MUST throw.
    CHECK_THROWS(dsv41_mxfp4_deq_wht64_ksplits(0u, true, false, -1), std::invalid_argument);
    CHECK_THROWS(dsv41_mxfp4_deq_wht64_ksplits(0x10000u, false, false, -1), std::invalid_argument);
}

static void test_dense_layer_hilo_ssot_and_symmetry() {
    // Baseline mask=15 -> eng/wqkv/wqb/woa HiLo on all 40L, wob/sh13 1-pass on all 40L.
    {
        const auto m = resolve_dense_layer_hilo_masks(15, "");
        for (int l = 0; l < 40; ++l) CHECK(m[size_t(l)] == 15u);
        validate_dense_pf_dec_symmetry(m, m);
        CHECK(summarize_dense_layer_hilo_masks(m) == "eng=40/40,wqkv=40/40,wqb=40/40,woa=40/40,wob=0/40,sh13=0/40");
    }
    // Wave 2A selective Dense 1-Pass: wqb=none, wob=none, wqkv=2,8,14, woa=39, sh13=36,37.
    {
        const auto m = resolve_dense_layer_hilo_masks(
            15, "wqb=none;wob=none;wqkv=L02,L08,L14;woa=L39;sh13=L36,L37");
        CHECK(summarize_dense_layer_hilo_masks(m) == "eng=40/40,wqkv=3/40,wqb=0/40,woa=1/40,wob=0/40,sh13=2/40");
        for (int l = 0; l < 40; ++l) {
            CHECK((m[size_t(l)] & kDenseHiloBitWqb) == 0u);
            CHECK((m[size_t(l)] & kDenseHiloBitWob) == 0u);
            CHECK(((m[size_t(l)] & kDenseHiloBitWqkv) != 0u) == (l == 2 || l == 8 || l == 14));
            CHECK(((m[size_t(l)] & kDenseHiloBitWoa) != 0u) == (l == 39));
            CHECK(((m[size_t(l)] & kDenseHiloBitSh13) != 0u) == (l == 36 || l == 37));
        }
        // Prove-RED (G2-BUG-38): breaking symmetry at a single layer MUST throw with real hex formatting!
        auto bad = m;
        bad[14] ^= kDenseHiloBitWqkv;
        bool hex_ok = false;
        try {
            validate_dense_pf_dec_symmetry(m, bad);
        } catch (const std::logic_error& e) {
            const std::string msg(e.what());
            // m[14] = eng(1) | wqkv(2) = 0x03; bad[14] = eng(1) = 0x01.
            hex_ok = (msg.find("pf=0x03") != std::string::npos) &&
                     (msg.find("dec=0x01") != std::string::npos);
        }
        CHECK(hex_ok);
        // Also verify masks >= 10 format in true hex (0x0f / 0x3f), not decimal ("0x15" / "0x63").
        auto hi_a = resolve_dense_layer_hilo_masks(15, "");
        auto hi_b = resolve_dense_layer_hilo_masks(63, "");
        bool hex_gt9_ok = false;
        try {
            validate_dense_pf_dec_symmetry(hi_a, hi_b);
        } catch (const std::logic_error& e) {
            const std::string msg(e.what());
            hex_gt9_ok = (msg.find("pf=0x0f") != std::string::npos) &&
                         (msg.find("dec=0x3f") != std::string::npos);
        }
        CHECK(hex_gt9_ok);
    }
    // Prove-RED: invalid base mask, unknown op, malformed clause.
    CHECK_THROWS(resolve_dense_layer_hilo_masks(-1, ""), std::invalid_argument);
    CHECK_THROWS(resolve_dense_layer_hilo_masks(64, ""), std::invalid_argument);
    CHECK_THROWS(resolve_dense_layer_hilo_masks(15, "shared_w2=0"), std::invalid_argument);
    CHECK_THROWS(resolve_dense_layer_hilo_masks(15, "wqkv"), std::invalid_argument);
}

static void test_review_control_plane_ssot_guards() {
    // 1. validate_wht64_flat_prefill_support: fail-closed whenever non-flat prefill MoE would run.
    // Disabled -> always valid.
    CHECK(validate_wht64_flat_prefill_support(false, false, false, false, false, false, 384).valid);
    // 4c EP4 (e_loc=96), 4c EP4+EPLB4 (e_loc=100), 4c TP4-MoE (e_loc=384, use_tp4_moe=true), 8c EP8 (e_loc=48/52).
    CHECK(validate_wht64_flat_prefill_support(true, true, false, true, false, false, 96).valid);
    CHECK(validate_wht64_flat_prefill_support(true, true, false, true, false, false, 100).valid);
    CHECK(validate_wht64_flat_prefill_support(true, true, false, true, true, false, 384).valid);
    CHECK(validate_wht64_flat_prefill_support(true, true, true, false, false, false, 48).valid);
    CHECK(validate_wht64_flat_prefill_support(true, true, true, false, false, false, 52).valid);
    // Prove-RED: G2M_PF_PAGED_MOE=0, 1c/2c (e_loc=384/192 without tp4_moe), 8c TP8-MoE, non-SRAM/HBM fail closed!
    CHECK(!validate_wht64_flat_prefill_support(true, false, false, true, false, false, 100).valid);
    CHECK(!validate_wht64_flat_prefill_support(true, false, true, false, false, false, 48).valid);
    CHECK(!validate_wht64_flat_prefill_support(true, true, false, true, false, false, 192).valid);
    CHECK(!validate_wht64_flat_prefill_support(true, true, false, true, false, false, 384).valid);
    CHECK(!validate_wht64_flat_prefill_support(true, true, true, false, false, true, 48).valid);
    CHECK(!validate_wht64_flat_prefill_support(true, true, false, false, false, false, 100).valid);

    // 2. dsv41_engram_pf_hilo_variant_needed: MUST inspect L1 & L14 (NOT L0!).
    {
        // Case A: eng=1,14 (L0=0, L1=1, L14=1) -> HiLo variant needed; L0=0 MUST NOT disable HiLo!
        const auto m = resolve_dense_layer_hilo_masks(0, "eng=1,14");
        CHECK((m[0] & kDenseHiloBitEng) == 0u);
        CHECK(!dsv41_engram_pf_hilo_variant_needed(m, false, false));
        CHECK(dsv41_engram_pf_hilo_variant_needed(m, false, true));
    }
    {
        // Case B: eng=1 (L0=0, L1=1, L14=0) -> pf_eng_hilo_l0=false covers L14; HiLo variant needed for L1!
        const auto m = resolve_dense_layer_hilo_masks(0, "eng=1");
        CHECK(!dsv41_engram_pf_hilo_variant_needed(m, false, false));
        CHECK(dsv41_engram_pf_hilo_variant_needed(m, false, true));
        // If pf_eng_hilo_l0=true, 1-pass variant is needed for L14!
        CHECK(dsv41_engram_pf_hilo_variant_needed(m, true, false));
        CHECK(!dsv41_engram_pf_hilo_variant_needed(m, true, true));
    }
    {
        // Case C: eng=none (L0=0, L1=0, L14=0) with pf_eng_hilo_l0=true -> 1-pass variant needed.
        const auto m = resolve_dense_layer_hilo_masks(15, "eng=none");
        CHECK(dsv41_engram_pf_hilo_variant_needed(m, true, false));
        CHECK(!dsv41_engram_pf_hilo_variant_needed(m, true, true));
        // With pf_eng_hilo_l0=false -> neither extra variant needed.
        CHECK(!dsv41_engram_pf_hilo_variant_needed(m, false, false));
        CHECK(!dsv41_engram_pf_hilo_variant_needed(m, false, true));
    }

    // 3. 8c DP8xEP8 DB-folding SSOT guards (exhaustive over all 64 var_bits combinations!).
    for (uint32_t vb = 0u; vb < 64u; ++vb) {
        // Legacy mode (!use_sym_dense_hilo): always allowed regardless of vb.
        CHECK(dsv41_dp_ep8_shared_db_allowed(false, static_cast<uint8_t>(vb)));
        CHECK(dsv41_dp_ep8_hc_sh13_db_allowed(false, static_cast<uint8_t>(vb)));
        // Sym mode: shared_up_g_db/shared_dn_db allowed iff sh13 does NOT vary across layers.
        CHECK(dsv41_dp_ep8_shared_db_allowed(true, static_cast<uint8_t>(vb)) == ((vb & kDenseHiloBitSh13) == 0u));
        // Sym mode: verify_hc_ffn_db + dp_ep8_p9c_opt allowed iff NO dense op varies across layers.
        CHECK(dsv41_dp_ep8_hc_sh13_db_allowed(true, static_cast<uint8_t>(vb)) == (vb == 0u));
        // Invariant: hc_sh13_db_allowed implies shared_db_allowed.
        if (dsv41_dp_ep8_hc_sh13_db_allowed(true, static_cast<uint8_t>(vb))) {
            CHECK(dsv41_dp_ep8_shared_db_allowed(true, static_cast<uint8_t>(vb)));
        }
    }
}

static void test_wht32_ssot_reservation() {
    // Prove-RED: WHT-64 MUST keep rejecting TP8 F_loc=288 (288 % 64 != 0).
    {
        const auto r64 = resolve_moe_w2_wht_mask(WhtRotBlockSize::Wht64, Wht64Scope::Hbm, 40, true, 288, 0ull);
        CHECK(!r64.valid && r64.mask == 0ull && r64.rot == WhtRotBlockSize::Wht64);
    }
    // Prove-GREEN: Reserved WHT-32 (rot=2) accepts TP8 F_loc=288 (9*32), TP4 F_loc=576 (18*32), EP F_loc=2304 (72*32).
    for (int f_loc : {288, 576, 2304}) {
        const auto r32 = resolve_moe_w2_wht_mask(WhtRotBlockSize::Wht32, Wht64Scope::Hbm, 40, true, f_loc, 0ull);
        CHECK(r32.valid && r32.mask == kDsv41LayerMaskAll40 && r32.layer_count == 40 && r32.rot == WhtRotBlockSize::Wht32);
    }
    // Prove-RED: WHT-32 rejects non-32-aligned F_loc (0, 300) and !use_moe_fp8_143.
    CHECK(!resolve_moe_w2_wht_mask(WhtRotBlockSize::Wht32, Wht64Scope::Hbm, 40, true, 0, 0ull).valid);
    CHECK(!resolve_moe_w2_wht_mask(WhtRotBlockSize::Wht32, Wht64Scope::Hbm, 40, true, 300, 0ull).valid);
    CHECK(!resolve_moe_w2_wht_mask(WhtRotBlockSize::Wht32, Wht64Scope::Hbm, 40, false, 288, 0ull).valid);
    // Prove-GREEN & Prove-RED on ksplits ABI packing for WHT-32 (bit 18 reserved, bit 17 guard preserved).
    CHECK(dsv41_mxfp4_deq_wht_ksplits(1u, WhtRotBlockSize::Wht32, true, -1) ==
          (1u | (1u << kDsv41DeqWht32RotBit) | (1u << kDsv41DeqWht64CsBit)));
    CHECK(dsv41_mxfp4_deq_wht_ksplits(1u, WhtRotBlockSize::Wht32, true, -1) == 0x60001u);
    CHECK(dsv41_mxfp4_deq_wht_ksplits(3u, WhtRotBlockSize::Wht32, false, 0) ==
          (3u | (1u << kDsv41DeqWht32RotBit)));
    CHECK(dsv41_mxfp4_deq_wht_ksplits(3u, WhtRotBlockSize::Wht32, false, 0) == 0x40003u);
    CHECK(dsv41_mxfp4_deq_wht_ksplits(4u, WhtRotBlockSize::None, false, 0) == 4u);
    CHECK_THROWS(dsv41_mxfp4_deq_wht_ksplits(1u, WhtRotBlockSize::Wht32, true, 0), std::logic_error);
    CHECK_THROWS(dsv41_mxfp4_deq_wht_ksplits(3u, WhtRotBlockSize::Wht32, true, -1), std::logic_error);
}

static void test_wht32_host_wiring_ssot_truth_tables() {
    // 1. Activation par_shift SSOT encoder: rot=0->0x0, rot=1->0x2000, rot=2->0x4000, invalid fail-closed.
    CHECK(dsv41_swiglu_wht_par_shift_bits(WhtRotBlockSize::None) == 0x0000u);
    CHECK(dsv41_swiglu_wht_par_shift_bits(WhtRotBlockSize::Wht64) == 0x2000u);
    CHECK(dsv41_swiglu_wht_par_shift_bits(WhtRotBlockSize::Wht32) == 0x4000u);
    CHECK(dsv41_swiglu_wht_par_shift_bits(WhtRotBlockSize::Wht32) == (1u << kDsv41SwigluWht32Bit));
    CHECK(wht_rot_block_size_int(WhtRotBlockSize::None) == 0);
    CHECK(wht_rot_block_size_int(WhtRotBlockSize::Wht64) == 64);
    CHECK(wht_rot_block_size_int(WhtRotBlockSize::Wht32) == 32);
    CHECK_THROWS(dsv41_swiglu_wht_par_shift_bits(static_cast<WhtRotBlockSize>(3u)), std::invalid_argument);
    CHECK_THROWS(dsv41_swiglu_wht_par_shift_bits(static_cast<WhtRotBlockSize>(99u)), std::invalid_argument);

    // 2. Mutual-exclusion CLI selector SSOT (exhaustive over all 4 boolean combos).
    {
        const auto c00 = resolve_moe_w2_wht_cli(false, false);
        CHECK(c00.valid && c00.rot == WhtRotBlockSize::None);
        const auto c10 = resolve_moe_w2_wht_cli(true, false);
        CHECK(c10.valid && c10.rot == WhtRotBlockSize::Wht64);
        const auto c01 = resolve_moe_w2_wht_cli(false, true);
        CHECK(c01.valid && c01.rot == WhtRotBlockSize::Wht32);
        // Prove-RED: simultaneous --moe-w2-wht64 1 --moe-w2-wht32 1 MUST fail closed!
        const auto c11 = resolve_moe_w2_wht_cli(true, true);
        CHECK(!c11.valid && c11.rot == WhtRotBlockSize::None);
    }

    // 3. Exhaustive runtime topology support truth table for None / Wht64 / Wht32.
    for (int rot_i = 0; rot_i <= 2; ++rot_i) {
        const auto rot = static_cast<WhtRotBlockSize>(rot_i);
        for (int active = 0; active <= 1; ++active) {
            for (int paged = 0; paged <= 1; ++paged) {
                for (int hbm = 0; hbm <= 1; ++hbm) {
                    for (int sram = 0; sram <= 1; ++sram) {
                        for (int topo = 0; topo < 4; ++topo) {
                            // topo: 0=EP8(e_loc=48), 1=EP4(e_loc=96), 2=TP4-MoE(e_loc=384, tb=0), 3=TP8-MoE(e_loc=384, tb=1)
                            const bool tp4 = (topo == 2);
                            const bool tp8 = (topo == 3);
                            const bool tb  = (topo == 3);
                            const int e_loc = (topo == 0) ? 48 : ((topo == 1) ? 96 : 384);
                            const auto res = validate_wht_flat_prefill_support(
                                rot, active != 0, paged != 0, hbm != 0, sram != 0, tp4, tp8, tb, e_loc);
                            bool expect = true;
                            if (active != 0 && rot != WhtRotBlockSize::None) {
                                if (paged == 0) {
                                    expect = false;
                                } else if (rot == WhtRotBlockSize::Wht32) {
                                    expect = (tb && hbm != 0 && tp8);
                                } else {
                                    const bool sram_ok = (hbm == 0) && (sram != 0) && (tp4 || (e_loc >= 96 && e_loc <= 128));
                                    const bool hbm_ok  = (hbm != 0) && (!tp8) && (e_loc >= 48 && e_loc <= 64);
                                    expect = (sram_ok || hbm_ok);
                                }
                            }
                            CHECK(res.valid == expect);
                        }
                    }
                }
            }
        }
    }
    // Explicit named Prove-RED / Prove-GREEN assertions:
    // - 8c DP2xTP4 (TP8-MoE, F_loc=288, use_tp_w13_tb=true, HBM FP8, paged): WHT-32 GREEN, WHT-64 RED
    CHECK(validate_wht_flat_prefill_support(WhtRotBlockSize::Wht32, true, true, true, false, false, true, true, 384).valid);
    CHECK(!validate_wht_flat_prefill_support(WhtRotBlockSize::Wht64, true, true, true, false, false, true, true, 384).valid);
    // - 4c TP4-MoE (F_loc=576, use_tp_w13_tb=false, SRAM FP8, paged): WHT-32 RED (non-_tp kernels ignore bit 14!), WHT-64 GREEN
    CHECK(!validate_wht_flat_prefill_support(WhtRotBlockSize::Wht32, true, true, false, true, true, false, false, 384).valid);
    CHECK(validate_wht_flat_prefill_support(WhtRotBlockSize::Wht64, true, true, false, true, true, false, false, 384).valid);
    // - 8c DP8xEP8 (F_loc=2304, e_loc=48, HBM FP8, paged): WHT-32 RED, WHT-64 GREEN
    CHECK(!validate_wht_flat_prefill_support(WhtRotBlockSize::Wht32, true, true, true, false, false, false, false, 48).valid);
    CHECK(validate_wht_flat_prefill_support(WhtRotBlockSize::Wht64, true, true, true, false, false, false, false, 48).valid);
    // - 4c EP4 (F_loc=2304, e_loc=96, SRAM FP8, paged): WHT-32 RED, WHT-64 GREEN
    CHECK(!validate_wht_flat_prefill_support(WhtRotBlockSize::Wht32, true, true, false, true, false, false, false, 96).valid);
    CHECK(validate_wht_flat_prefill_support(WhtRotBlockSize::Wht64, true, true, false, true, false, false, false, 96).valid);
    // - TP8-MoE without paged MoE: WHT-32 RED
    CHECK(!validate_wht_flat_prefill_support(WhtRotBlockSize::Wht32, true, false, true, false, false, true, true, 384).valid);

    // 4. Generalized G2-BUG-38 PF/Dec symmetry guard (both rot block size AND 40-layer mask!).
    validate_wht_pf_dec_symmetry(WhtRotBlockSize::Wht32, kDsv41LayerMaskAll40, WhtRotBlockSize::Wht32, kDsv41LayerMaskAll40);
    validate_wht_pf_dec_symmetry(WhtRotBlockSize::Wht64, 0x00000000ffull, WhtRotBlockSize::Wht64, 0x00000000ffull);
    validate_wht_pf_dec_symmetry(WhtRotBlockSize::None, 0ull, WhtRotBlockSize::None, 0ull);
    // Prove-RED: PF=WHT-32 vs Dec=WHT-64 with identical mask MUST throw!
    CHECK_THROWS(validate_wht_pf_dec_symmetry(WhtRotBlockSize::Wht32, kDsv41LayerMaskAll40,
                                              WhtRotBlockSize::Wht64, kDsv41LayerMaskAll40), std::logic_error);
    CHECK_THROWS(validate_wht_pf_dec_symmetry(WhtRotBlockSize::Wht32, kDsv41LayerMaskAll40,
                                              WhtRotBlockSize::None, 0ull), std::logic_error);
    for (int l = 0; l < 40; ++l) {
        CHECK_THROWS(validate_wht_pf_dec_symmetry(WhtRotBlockSize::Wht32, kDsv41LayerMaskAll40,
                                                  WhtRotBlockSize::Wht32, kDsv41LayerMaskAll40 ^ (1ull << l)),
                     std::logic_error);
    }

    // 5. HBM WHT plan-variant split SSOT: mixed_hbm_wht MUST hold even when use_moe_w2_hilo=false!
    {
        const uint64_t keep8 = parse_layer_mask40("3,1,13,9,11,14,10,17");
        const uint64_t mask32 = kDsv41LayerMaskAll40 & ~keep8;
        // All 40 HBM layers rotated -> primary carries WHT, no separate WHT plan needed.
        const auto s_all = resolve_hbm_wht_plan_split(40, kDsv41LayerMaskAll40);
        CHECK(s_all.any_hbm_wht && s_all.all_hbm_wht && !s_all.mixed_hbm_wht);
        // 0 HBM layers rotated -> neither any nor mixed.
        const auto s_none = resolve_hbm_wht_plan_split(40, 0ull);
        CHECK(!s_none.any_hbm_wht && !s_none.all_hbm_wht && !s_none.mixed_hbm_wht);
        // Partial HBM layers rotated (32/40): mixed_hbm_wht MUST be true regardless of --moe-w2-hilo 0|1!
        const auto s_mix = resolve_hbm_wht_plan_split(40, mask32);
        CHECK(s_mix.any_hbm_wht && !s_mix.all_hbm_wht && s_mix.mixed_hbm_wht);
        // Prove-RED: old buggy expression `any_wht64_hbm && any_w2_hilo_hbm(false)` evaluated to FALSE when w2_hilo=0!
        bool old_buggy_any_w2_hilo_hbm = false;
        for (int l = 0; l < 40; ++l) {
            if (dsv41_layer_uses_w2_hilo(/*use_moe_w2_hilo=*/false, /*pf_w2_1pass=*/false, mask32, l, false)) {
                old_buggy_any_w2_hilo_hbm = true;
            }
        }
        CHECK(!old_buggy_any_w2_hilo_hbm);            // Proves old expression missed w2_hilo=0 mixed layers!
        CHECK(s_mix.mixed_hbm_wht == true);           // Proves new SSOT builds BOTH variants!
        // Boundary hbm_fp8_layers: 0, 4 (all 4 rotated vs 3/4 rotated), 20.
        CHECK(!resolve_hbm_wht_plan_split(0, kDsv41LayerMaskAll40).any_hbm_wht);
        const auto s_h4_all = resolve_hbm_wht_plan_split(4, 0xfull);
        CHECK(s_h4_all.any_hbm_wht && s_h4_all.all_hbm_wht && !s_h4_all.mixed_hbm_wht);
        const auto s_h4_mix = resolve_hbm_wht_plan_split(4, 0x7ull);
        CHECK(s_h4_mix.any_hbm_wht && !s_h4_mix.all_hbm_wht && s_h4_mix.mixed_hbm_wht);
    }

    // 6. Unpromoted SRAM WHT-layer fail-closed guard (scope=all40 when hbmL < 40 & use_sram_fp8_moe=0 or WHT-32).
    {
        CHECK(!dsv41_any_wht_sram_layers(40, kDsv41LayerMaskAll40));
        CHECK(dsv41_any_wht_sram_layers(20, kDsv41LayerMaskAll40));
        CHECK(!dsv41_any_wht_sram_layers(20, (1ull << 20) - 1ull));
        CHECK(dsv41_any_wht_sram_layers(0, 1ull));
        // Prove-RED: 8c DP2xTP4 WHT-32 with unpromoted layers [20..39] in mask MUST fail closed!
        CHECK(!validate_wht_flat_prefill_support(
            WhtRotBlockSize::Wht32, true, true, true, false, false, true, true, 384, /*any_wht_sram=*/true).valid);
        // Prove-RED: 8c DP8xEP8 WHT-64 with use_sram_fp8_moe=0 and unpromoted layers [20..39] MUST fail closed!
        CHECK(!validate_wht_flat_prefill_support(
            WhtRotBlockSize::Wht64, true, true, true, false, false, false, false, 48, /*any_wht_sram=*/true).valid);
        // Prove-GREEN: 4c SRAM TP4-MoE WHT-64 with use_sram_fp8_moe=1 and any_wht_sram=true MUST pass!
        CHECK(validate_wht_flat_prefill_support(
            WhtRotBlockSize::Wht64, true, true, false, true, true, false, false, 384, /*any_wht_sram=*/true).valid);
    }

    // 7. Pre-fork CLI compatibility guard: explicit --moe-fp8-143 0 rejects WHT-64 & WHT-32, allows rot=None.
    {
        CHECK(validate_wht_cli_fp8_143_compat(WhtRotBlockSize::None, 0).valid);
        CHECK(validate_wht_cli_fp8_143_compat(WhtRotBlockSize::Wht64, -1).valid);
        CHECK(validate_wht_cli_fp8_143_compat(WhtRotBlockSize::Wht64, 1).valid);
        CHECK(validate_wht_cli_fp8_143_compat(WhtRotBlockSize::Wht32, -1).valid);
        CHECK(validate_wht_cli_fp8_143_compat(WhtRotBlockSize::Wht32, 1).valid);
        CHECK(!validate_wht_cli_fp8_143_compat(WhtRotBlockSize::Wht64, 0).valid);
        CHECK(!validate_wht_cli_fp8_143_compat(WhtRotBlockSize::Wht32, 0).valid);
    }
}

int main() {
    test_wht64_scope_and_mask_parser();
    test_wht64_mask_resolution_and_fail_closed();
    test_wht64_pf_dec_symmetry_prove_red();
    test_mxfp4_deq_bit17_safety_guard();
    test_dense_layer_hilo_ssot_and_symmetry();
    test_review_control_plane_ssot_guards();
    test_wht32_ssot_reservation();
    test_wht32_host_wiring_ssot_truth_tables();
    std::printf("[PASS] test_fp8_wht_quant (WHT-64/WHT-32 SSOT/host-wiring/TP8-fail-closed/bit17-guard/G2-BUG-38 + Dense 40L SSOT + Review SSOT)\n");
    return 0;
}
