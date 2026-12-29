// SPDX-License-Identifier: Apache-2.0
// Wave 4B Pure-Header Control Laws, Sync/HBM Ledgers & Fail-Closed Precision Guards (Preview SSOT).
// Covers:
//   - Blade 7: dsv41_mega_mhc_s24 vectorized dispatch & Stage 0+1 VLM fusion crossover (G2-BUG-29/49/73)
//   - Blade 5: 40L TP8 MoE + AG sync/monitor ledger (<=254 SOB, <=1409 Mon, kReservedChainMons=15, no F60/61),
//              launch fusion guards, and FP8 packed MoE+Shared AG precision/cancellation simulator (G2-BUG-09/16/72)
//   - Blade 6: 4K Indexer pure-4K routing (strictly orthogonal to 120K cure; blocks Route 1C 4K N=8192 bypass),
//              use_fp8_engwkv_ C1 Group-1 wiring guard, and G2-BUG-68 safe-matrix wq_a/wkv FP8 + Lane A14 docking.
#pragma once

#include "g2m/mme_selector_guards.hpp"
#include "g2m/sync_audit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>

namespace g2m::wave4b {

// ============================================================================
// Common Architecture Constants (DSV4.1-Flash, Gaudi2 HL-225)
// ============================================================================
inline constexpr uint32_t kDsv41Layers            = 40u;
inline constexpr uint32_t kDsv41Dim               = 5120u;
inline constexpr uint32_t kDsv41VerifyK           = 6u;
inline constexpr uint32_t kDsv41TpcCount          = 24u;
inline constexpr uint32_t kDsv41IdxHeads          = 32u;
inline constexpr uint32_t kDsv41IdxDim            = 128u;
inline constexpr uint32_t kDsv41IdxTopK           = 512u;
inline constexpr uint32_t kDsv41MmeMinMGran       = 128u;  // Gaudi2 MME single-step M floor
inline constexpr uint32_t kDsv41Align256          = 256u;
inline constexpr uint32_t kDsv41SramHotReserveMin = 2048u; // G2-BUG-49 tpc_barrier_in_sram hard reserve

inline constexpr uint64_t align_up_256(uint64_t bytes) noexcept {
    return (bytes + 255ull) & ~255ull;
}

// ============================================================================
// Blade 7: dsv41_mega_mhc_s24 Vectorization & Stage 0+1 VLM Fusion Policy
// ============================================================================
inline constexpr uint32_t kMegaMhcS24BaseAlignedBytes   = 21504u; // readelf -S .text=21440 B -> 256B aligned
inline constexpr uint32_t kMegaMhcS24VecAlignedBytes    = 23552u; // readelf -S .text=23520 B -> 256B aligned
inline constexpr uint32_t kMegaMhcFusedProtoAlignedBytes = 20736u; // proto_mega_mhc_s24_fused .text=20736 B
inline constexpr uint32_t kMegaMhcHotBaselineHeadroom   = 37120u; // kHot[90] baseline headroom before Blade 7

// Exact flag bit contract of dsv41_mega_mhc_s24_gaudi2.c (note: bit 10 is MM_AUX_AG, NOT MM_COMB_TR!)
inline constexpr uint32_t kMegaMhcS24FlagAux      = 1u << 0;
inline constexpr uint32_t kMegaMhcS24FlagAgReduce = 1u << 4;
inline constexpr uint32_t kMegaMhcS24FlagOutF8    = 1u << 7;
inline constexpr uint32_t kMegaMhcS24FlagOutHilo  = 1u << 8;
inline constexpr uint32_t kMegaMhcS24FlagAuxAg    = 1u << 10;
inline constexpr uint32_t kMegaMhcS24StageShift   = 12u;
inline constexpr uint32_t kMegaMhcS24FlagFuseS2   = 1u << 14; // prototype-only fused 0+1+2 flag

enum class MegaMhcDispatchMode : uint8_t {
    Rejected = 0,
    Split24Tpc = 1,       // Production dsv41_mega_mhc_s24 (grid=4*UT, 24 TPCs active at UT>=6)
    FusedVlmStage01 = 2,  // Wave 4B prototype (grid=UT, 10 KiB VLM x_vlm[40], Stage 2 stays parallel)
    FusedVlmStage012 = 3, // Wave 4B prototype (grid=UT, fuses Stage 0+1+2 when Stage 2 cannot overlap MME)
};

struct MegaMhcDispatchInput {
    uint32_t ut = kDsv41VerifyK;
    uint32_t dim = kDsv41Dim;
    bool is_seam_b = true;            // true: post_moe+attn_norm; false: post_attn+ffn_norm
    bool out_f8 = false;
    bool out_hilo = false;
    bool stage2_overlaps_mme = true;  // true on C1 post_attn (ts_sw..23 overlaps d_gate+route_gate)
    bool comb_transposed = false;     // MUST be false for s24 (bit 10 conflict with mega_mhc_f8 MM_COMB_TR!)
    bool allow_fused_vlm_proto = false;
    uint32_t hot_pool_headroom_bytes = kMegaMhcHotBaselineHeadroom;
    uint32_t kernel_delta_bytes = kMegaMhcS24VecAlignedBytes - kMegaMhcS24BaseAlignedBytes;
    uint32_t inner_loop_ldg_count = 0u; // G2-BUG-29/73: MUST be 0
    uint32_t compiler_vlm_spill_st = 0u;
    uint32_t compiler_vlm_spill_ld = 0u;
};

struct MegaMhcDispatchDecision {
    bool valid = false;
    MegaMhcDispatchMode mode = MegaMhcDispatchMode::Rejected;
    uint32_t active_tpcs = 0u;
    uint32_t hbm_rw_saved_bytes = 0u;
    uint32_t sob_launches_saved = 0u;
    uint32_t remaining_hot_headroom_bytes = 0u;
    const char* reason = "uninitialized";
};

inline constexpr MegaMhcDispatchDecision resolve_mega_mhc_dispatch_policy(MegaMhcDispatchInput in) noexcept {
    if (in.ut == 0u || in.ut > 4096u || in.dim == 0u || in.dim > 65536u || (in.dim % 512u) != 0u) {
        return {false, MegaMhcDispatchMode::Rejected, 0u, 0u, 0u, 0u,
                "invalid_geometry_ut_or_dim_out_of_range_or_not_multiple_of_512"};
    }
    if (in.comb_transposed) {
        return {false, MegaMhcDispatchMode::Rejected, 0u, 0u, 0u, 0u,
                "fail_closed_comb_transposed_unsupported_in_s24_bit10_is_MM_AUX_AG"};
    }
    if (in.inner_loop_ldg_count > 0u) {
        return {false, MegaMhcDispatchMode::Rejected, 0u, 0u, 0u, 0u,
                "fail_closed_g2_bug_29_73_inner_loop_ldg_forbidden"};
    }
    if (in.compiler_vlm_spill_st > 0u || in.compiler_vlm_spill_ld > 0u) {
        return {false, MegaMhcDispatchMode::Rejected, 0u, 0u, 0u, 0u,
                "fail_closed_vlm_spill_regression"};
    }
    // Widen to uint64_t to prevent uint32_t wrap-around bypass on kernel_delta_bytes + reserve:
    if (uint64_t(in.hot_pool_headroom_bytes) <
        uint64_t(in.kernel_delta_bytes) + uint64_t(kDsv41SramHotReserveMin)) {
        return {false, MegaMhcDispatchMode::Rejected, 0u, 0u, 0u, 0u,
                "fail_closed_g2_bug_49_sram_code_pool_reserve_below_2048B"};
    }
    const uint32_t rem_headroom = in.hot_pool_headroom_bytes - in.kernel_delta_bytes;

    // Gen4-verified crossover:
    //   - UT <= 12 (C1 verify / wide K=8,12): 24-TPC s24 dominates fused (6-12 TPCs under-utilize 24 TPCs by 2x-4x).
    //   - UT >= 16 (B4..B16 decode): 1-TPC/token VLM-resident fusion engages >=16/24 TPCs (24/24 at UT>=24),
    //     cuts flat-mem cycles by 2%-5% at UT=24, saves 540,672-835,584 B (528-816 KiB) HBM RW,
    //     and removes 1-2 SOB launches per call.
    if (in.allow_fused_vlm_proto && in.ut >= 16u && in.dim <= kDsv41Dim) {
        const uint32_t active = (in.ut < kDsv41TpcCount) ? in.ut : kDsv41TpcCount;
        // Stage 0+1 fusion eliminates x_norm HBM write/read + partial_buf HBM ss write/read:
        const uint64_t xnorm_bytes = uint64_t(in.dim) * uint64_t(in.ut) * 2ull;
        const uint64_t pbuf_ss_bytes = 64ull * 4ull * uint64_t(in.ut) * 4ull; // 4 chunks * 64 f32 * UT in HBM
        const uint32_t s01_rw_saved = static_cast<uint32_t>(2ull * xnorm_bytes + 2ull * pbuf_ss_bytes);
        if (in.out_f8 && !in.stage2_overlaps_mme) {
            const uint32_t s2_rw_saved = static_cast<uint32_t>(xnorm_bytes + 2ull * pbuf_ss_bytes);
            return {true, MegaMhcDispatchMode::FusedVlmStage012, active,
                    s01_rw_saved + s2_rw_saved, 2u, rem_headroom,
                    "ok_fused_vlm_stage012_high_ut"};
        }
        return {true, MegaMhcDispatchMode::FusedVlmStage01, active,
                s01_rw_saved, 1u, rem_headroom,
                "ok_fused_vlm_stage01_high_ut"};
    }

    const uint64_t grid = 4ull * uint64_t(in.ut);
    const uint32_t active = (grid < uint64_t(kDsv41TpcCount)) ? static_cast<uint32_t>(grid) : kDsv41TpcCount;
    return {true, MegaMhcDispatchMode::Split24Tpc, active, 0u, 0u, rem_headroom,
            "ok_split24_tpc_vectorized"};
}

// ============================================================================
// Blade 5: 40L TP8 MoE + AG (4.277 ms) — Sync/Monitor Budget & FP8 AG Laws
// ============================================================================
inline constexpr uint32_t kBlade5MaxSobPerPlan     = 254u;
inline constexpr uint32_t kBlade5MmeMonF2Base      = 96u;
inline constexpr uint32_t kBlade5MmeMonEnd         = kMmeMonLimitDefault;   // 112
inline constexpr uint32_t kBlade5TpcMonBegin       = kMmeMonLimitDefault;   // 112
inline constexpr uint32_t kBlade5TpcMonF2Base      = kTpcMonF2BaseDefault;  // 1200
inline constexpr uint32_t kBlade5UsableMons        = kUsableChainMons;      // 1409
inline constexpr uint32_t kBlade5ZbElocC1          = 48u;
inline constexpr uint32_t kBlade5QmanCodeBytesCap  = 32768u;                // kC1ZbQmanBytes when zb_eloc <= 64
inline constexpr uint32_t kBlade5MaxF2TpcStages    = (kBlade5UsableMons - kBlade5TpcMonF2Base) / kDsv41TpcCount; // 8

// Packed TP8 MoE + Shared Expert AG wire sizes (2 * K * 5120 elements/rank, K=6 -> 12 rows/rank)
inline constexpr uint32_t kBlade5PackedAgRows      = 2u * kDsv41VerifyK; // 12 rows (6 MoE + 6 Shared)
inline constexpr uint32_t kBlade5PackedAgBf16Bytes = kBlade5PackedAgRows * kDsv41Dim * 2u; // 122,880 B (120 KiB)
inline constexpr uint32_t kBlade5PackedAgFp8DataB  = kBlade5PackedAgRows * kDsv41Dim * 1u; //  61,440 B ( 60 KiB)
inline constexpr uint32_t kBlade5PackedAgFp8TokScB = kBlade5PackedAgRows * 4u;             //      48 B
inline constexpr uint32_t kBlade5PackedAgFp8Grp128ScB = kBlade5PackedAgRows * (kDsv41Dim / 128u) * 4u; // 1,920 B

struct Blade5MoeSyncBudgetInput {
    uint32_t zb_eloc = kBlade5ZbElocC1;          // 48 experts active slot budget in C1 TP8
    uint32_t wave_count = 2u;                    // 2 (24+24), 3 (16+16+16), or 4 (12+12+12+12)
    bool fuse_post_attn_and_zb_mme = false;      // merges Plan A (post_attn) + Plan B (c1_zb_mme_exec)
    bool overlap_split_reduce = false;           // splits reduce into per-wave partial reduces overlapping w2
    bool keep_fence63_static_qman = false;       // eliminates per-layer flush_patches_fence63 via static ring
    uint32_t reserved_chain_mons = kReservedChainMons; // MUST stay 15 (G2-BUG-72)
    bool touches_fence_60_or_61 = false;         // MUST stay false (G2-BUG-72 mme_attention1 exclusive)
    // Current post_attn baseline counts (measured from src/dsv41_dspark_emit.cpp:462-702):
    uint32_t post_attn_sobs = 8u;
    uint32_t post_attn_mme_f3_stages = 1u;       // d_gate (2 mons)
    uint32_t post_attn_mme_f2_stages = 2u;       // sh13 + sh2 (4 mons)
    uint32_t post_attn_tpc_f3_stages = 5u;       // s24(0,1,2) + route_gate + c1_zb_gather_qman (120 mons)
    uint32_t post_attn_tpc_f2_stages = 1u;       // bf16_swiglu (24 mons)
    uint32_t qman_bytes_per_expert_pair = 640u;  // conservative ECB bytes per expert across w13+w2
};

struct Blade5MoeSyncBudgetReport {
    bool valid = false;
    uint32_t total_sobs = 0u;
    uint32_t sob_headroom = 0u;
    uint32_t mme_f3_mons_used = 0u;
    uint32_t mme_f2_mons_used = 0u;
    uint32_t tpc_f3_mons_used = 0u;
    uint32_t tpc_f2_mons_used = 0u;
    uint32_t tpc_f2_mon_end = kBlade5TpcMonF2Base;
    uint32_t qman_code_bytes_est = 0u;
    uint32_t dyn_mme_stages = 0u;
    const char* reason = "ok";
};

inline constexpr Blade5MoeSyncBudgetReport validate_blade5_moe_sync_budget(Blade5MoeSyncBudgetInput in) noexcept {
    Blade5MoeSyncBudgetReport r{};
    if (in.reserved_chain_mons != kReservedChainMons) {
        r.reason = "fail_closed_g2_bug_72_reserved_chain_mons_must_equal_15";
        return r;
    }
    if (in.touches_fence_60_or_61) {
        r.reason = "fail_closed_g2_bug_72_fence_60_61_exclusive_to_mme_attention1";
        return r;
    }
    if (in.wave_count < 2u || in.wave_count > 4u) {
        r.reason = "fail_closed_wave_count_must_be_in_2_to_4";
        return r;
    }
    if (in.zb_eloc == 0u || in.zb_eloc > 512u || (in.zb_eloc % in.wave_count) != 0u) {
        r.reason = "fail_closed_zb_eloc_out_of_range_or_not_divisible_by_wave_count";
        return r;
    }
    const uint32_t per_wave = in.zb_eloc / in.wave_count;
    if ((per_wave & 3u) != 0u) {
        r.reason = "fail_closed_experts_per_wave_must_be_multiple_of_4";
        return r;
    }

    // Dynamic MoE stages: wave_count w13 + wave_count w2 (alternating fence 3 / fence 2)
    const uint32_t dyn_mme_f3 = (in.wave_count + 1u) / 2u * 2u; // w13 + w2 on even waves -> fence 3
    const uint32_t dyn_mme_f2 = (in.wave_count / 2u) * 2u;      // w13 + w2 on odd waves  -> fence 2
    r.dyn_mme_stages = dyn_mme_f3 + dyn_mme_f2;

    // TPC stages inside zb_mme:
    //   - wave_count swiglu stages (alternating fence 3 / fence 2)
    //   - reduce: 1 stage (fence 3) if standard; if overlap_split_reduce:
    //       wave_count partial reduces (alternating F3/F2, overlapping next wave w2) + 1 final sum (F3)
    const uint32_t moe_tpc_f3_sw = (in.wave_count + 1u) / 2u;
    const uint32_t moe_tpc_f2_sw = in.wave_count / 2u;
    const uint32_t moe_tpc_f3_rd = in.overlap_split_reduce ? (((in.wave_count + 1u) / 2u) + 1u) : 1u;
    const uint32_t moe_tpc_f2_rd = in.overlap_split_reduce ? (in.wave_count / 2u) : 0u;

    // SOBs inside zb_mme:
    //   - wave_count SOBs for w13 -> swiglu
    //   - wave_count SOBs for swiglu -> w2
    //   - if overlap_split_reduce: wave_count SOBs for w2 -> split_reduce + 1 SOB for final merge
    //     else: 1 shared SOB (all w2 waves signal +2 credits -> reduce waits cred = 2*wave_count)
    const uint32_t moe_sobs = 2u * in.wave_count + (in.overlap_split_reduce ? (in.wave_count + 1u) : 1u);

    const uint32_t base_sobs = in.fuse_post_attn_and_zb_mme ? (in.post_attn_sobs + 1u) : 0u;
    const uint32_t base_mme_f3 = in.fuse_post_attn_and_zb_mme ? in.post_attn_mme_f3_stages : 0u;
    const uint32_t base_mme_f2 = in.fuse_post_attn_and_zb_mme ? in.post_attn_mme_f2_stages : 0u;
    const uint32_t base_tpc_f3 = in.fuse_post_attn_and_zb_mme ? in.post_attn_tpc_f3_stages : 0u;
    const uint32_t base_tpc_f2 = in.fuse_post_attn_and_zb_mme ? in.post_attn_tpc_f2_stages : 0u;

    const uint64_t total_f2_tpc_stages = uint64_t(base_tpc_f2) + uint64_t(moe_tpc_f2_sw) + uint64_t(moe_tpc_f2_rd);
    const uint64_t total_f3_tpc_stages = uint64_t(base_tpc_f3) + uint64_t(moe_tpc_f3_sw) + uint64_t(moe_tpc_f3_rd);
    const uint64_t total_mme_f3_mons = (uint64_t(base_mme_f3) + uint64_t(dyn_mme_f3)) * 2ull;
    const uint64_t total_mme_f2_mons = (uint64_t(base_mme_f2) + uint64_t(dyn_mme_f2)) * 2ull;
    const uint64_t total_sobs_u64 = uint64_t(base_sobs) + uint64_t(moe_sobs);
    // Widen to uint64_t so large inputs cannot wrap uint32_t QMAN ECB estimate:
    const uint64_t qman_bytes_u64 =
        uint64_t(in.zb_eloc) * uint64_t(in.qman_bytes_per_expert_pair) + uint64_t(r.dyn_mme_stages) * 256ull;

    r.total_sobs = (total_sobs_u64 > 0xffffffffull) ? 0xffffffffu : static_cast<uint32_t>(total_sobs_u64);
    r.mme_f3_mons_used = (total_mme_f3_mons > 0xffffffffull) ? 0xffffffffu : static_cast<uint32_t>(total_mme_f3_mons);
    r.mme_f2_mons_used = (total_mme_f2_mons > 0xffffffffull) ? 0xffffffffu : static_cast<uint32_t>(total_mme_f2_mons);
    r.tpc_f3_mons_used = static_cast<uint32_t>(std::min<uint64_t>(total_f3_tpc_stages * uint64_t(kDsv41TpcCount), 0xffffffffull));
    r.tpc_f2_mons_used = static_cast<uint32_t>(std::min<uint64_t>(total_f2_tpc_stages * uint64_t(kDsv41TpcCount), 0xffffffffull));
    r.tpc_f2_mon_end = static_cast<uint32_t>(std::min<uint64_t>(uint64_t(kBlade5TpcMonF2Base) + uint64_t(r.tpc_f2_mons_used), 0xffffffffull));
    r.qman_code_bytes_est = (qman_bytes_u64 > 0xffffffffull) ? 0xffffffffu : static_cast<uint32_t>(qman_bytes_u64);

    if (total_sobs_u64 > uint64_t(kBlade5MaxSobPerPlan)) {
        r.reason = "fail_closed_sob_budget_exceeds_254";
        return r;
    }
    if (total_mme_f3_mons > uint64_t(kBlade5MmeMonF2Base)) {
        r.reason = "fail_closed_mme_f3_monitors_exceed_96";
        return r;
    }
    if (uint64_t(kBlade5MmeMonF2Base) + total_mme_f2_mons > uint64_t(kBlade5MmeMonEnd)) {
        r.reason = "fail_closed_mme_f2_monitors_exceed_112";
        return r;
    }
    if (uint64_t(kBlade5TpcMonBegin) + total_f3_tpc_stages * uint64_t(kDsv41TpcCount) > uint64_t(kBlade5TpcMonF2Base)) {
        r.reason = "fail_closed_tpc_f3_monitors_collide_with_f2_base_1200";
        return r;
    }
    if (total_f2_tpc_stages > uint64_t(kBlade5MaxF2TpcStages) ||
        uint64_t(kBlade5TpcMonF2Base) + total_f2_tpc_stages * uint64_t(kDsv41TpcCount) > uint64_t(kBlade5UsableMons)) {
        r.reason = "fail_closed_g2_bug_72_tpc_f2_monitors_exceed_1409_usable_cap";
        return r;
    }
    if (qman_bytes_u64 > uint64_t(kBlade5QmanCodeBytesCap)) {
        r.reason = "fail_closed_qman_ecb_code_buffer_exceeds_32768B";
        return r;
    }

    r.sob_headroom = kBlade5MaxSobPerPlan - r.total_sobs;
    r.valid = true;
    r.reason = "ok";
    return r;
}

enum class Fp8MoeAgQuantMode : uint8_t {
    DisabledBf16 = 0,
    PerTokenFp8_143 = 1,
    Group128Fp8_143 = 2,
    FallbackFp32 = 3,
};

struct Fp8MoeAgPolicyInput {
    uint32_t world_size = 8u;
    bool is_dp2_tp4 = true;
    bool use_tp8_moe = true;
    bool use_hcl_fp32 = false;          // G2-BUG-16: --hcl-fp32 MUST NEVER silently degrade to FP8 AG!
    bool comm_rs_fp32 = false;          // Orthogonal FP32 collective flag
    bool strict_pin_fp8_ag = false;     // true => fail-closed error on conflict instead of auto-fallback
    Fp8MoeAgQuantMode requested_mode = Fp8MoeAgQuantMode::Group128Fp8_143;
    uint32_t k_ver = kDsv41VerifyK;
    bool consumer_accum_fp32 = true;    // mega_mhc_s24 MUST sum 8 rank partials in FP32 before BF16 round
    uint32_t e15_poison_count = 0u;     // G2-BUG-09/10: zero tolerance for FP8 E=15 (0x78..0x7F/0xF8..0xFF)
    float observed_max_cancellation = 1.5f;  // max_c (sum_r |x_r| / |sum_r x_r|) across active tokens
    float cancellation_limit = 8.0f;         // above 8x cancellation, 3-bit FP8 mantissa noise amplifies > 3%
    float observed_argmax_off_pct = 0.0f;
    float argmax_off_limit_pct = 0.5f;
    float observed_mean_abs_dlp = 0.0f;
    float mean_abs_dlp_limit = 0.025f;
};

struct Fp8MoeAgPolicyDecision {
    bool valid = false;
    bool fp8_ag_active = false;
    bool fell_back_safe = false;
    Fp8MoeAgQuantMode effective_mode = Fp8MoeAgQuantMode::DisabledBf16;
    uint64_t bf16_wire_bytes_per_rank = 0u;
    uint64_t effective_wire_bytes_per_rank = 0u;
    float wire_reduction_pct = 0.0f;
    const char* reason = "uninitialized";
};

inline constexpr Fp8MoeAgPolicyDecision resolve_fp8_moe_ag_policy(Fp8MoeAgPolicyInput in) noexcept {
    Fp8MoeAgPolicyDecision d{};
    const uint64_t rows = 2ull * uint64_t(in.k_ver); // packed MoE + Shared expert rows
    d.bf16_wire_bytes_per_rank = rows * uint64_t(kDsv41Dim) * 2ull;

    if (in.k_ver == 0u || in.k_ver > 12u) {
        d.reason = "fail_closed_invalid_k_ver_for_c1_packed_ag";
        return d;
    }

    // G2-BUG-16: Never silently degrade explicit FP32 collectives into FP8!
    if (in.use_hcl_fp32 || in.comm_rs_fp32) {
        if (in.strict_pin_fp8_ag &&
            (in.requested_mode == Fp8MoeAgQuantMode::PerTokenFp8_143 ||
             in.requested_mode == Fp8MoeAgQuantMode::Group128Fp8_143)) {
            d.reason = "fail_closed_g2_bug_16_fp8_moe_ag_conflicts_with_fp32_collectives";
            return d;
        }
        d.valid = true;
        d.fp8_ag_active = false;
        d.fell_back_safe = true;
        d.effective_mode = Fp8MoeAgQuantMode::FallbackFp32;
        d.effective_wire_bytes_per_rank = rows * uint64_t(kDsv41Dim) * 4ull;
        d.wire_reduction_pct = 0.0f;
        d.reason = "fp32_collectives_preempted_fp8_ag";
        return d;
    }

    if (in.requested_mode == Fp8MoeAgQuantMode::DisabledBf16) {
        d.valid = true;
        d.effective_mode = Fp8MoeAgQuantMode::DisabledBf16;
        d.effective_wire_bytes_per_rank = d.bf16_wire_bytes_per_rank;
        d.reason = "disabled_bf16_baseline";
        return d;
    }
    if (in.requested_mode == Fp8MoeAgQuantMode::FallbackFp32) {
        d.valid = true;
        d.fp8_ag_active = false;
        d.effective_mode = Fp8MoeAgQuantMode::FallbackFp32;
        d.effective_wire_bytes_per_rank = rows * uint64_t(kDsv41Dim) * 4ull;
        d.wire_reduction_pct = -100.0f; // 2x BF16 wire bytes
        d.reason = "explicit_fp32_collectives";
        return d;
    }
    if (in.requested_mode != Fp8MoeAgQuantMode::PerTokenFp8_143 &&
        in.requested_mode != Fp8MoeAgQuantMode::Group128Fp8_143) {
        d.reason = "fail_closed_unknown_fp8_moe_ag_mode";
        return d;
    }

    if (!in.is_dp2_tp4 || !in.use_tp8_moe || in.world_size != 8u) {
        d.reason = "fail_closed_fp8_moe_ag_requires_8c_dp2_tp4_tp8_moe";
        return d;
    }
    if (!in.consumer_accum_fp32) {
        d.reason = "fail_closed_fp8_moe_ag_requires_fp32_consumer_accumulation";
        return d;
    }

    // Precision & poison fail-closed gates (NaN-safe via negated range checks per G2-BUG-63):
    const char* gate_fail = nullptr;
    if (in.e15_poison_count > 0u) {
        gate_fail = "fail_closed_g2_bug_09_10_e15_poison_detected_in_fp8_moe_ag";
    } else if (!(in.cancellation_limit >= 1.0f && in.observed_max_cancellation >= 0.0f &&
                 in.observed_max_cancellation <= in.cancellation_limit)) {
        gate_fail = "fail_closed_tp8_cancellation_exceeds_fp8_mantissa_bound";
    } else if (!(in.argmax_off_limit_pct >= 0.0f && in.observed_argmax_off_pct >= 0.0f &&
                 in.observed_argmax_off_pct <= in.argmax_off_limit_pct)) {
        gate_fail = "fail_closed_argmax_off_exceeds_precision_gate";
    } else if (!(in.mean_abs_dlp_limit >= 0.0f && in.observed_mean_abs_dlp >= 0.0f &&
                 in.observed_mean_abs_dlp <= in.mean_abs_dlp_limit)) {
        gate_fail = "fail_closed_mean_abs_dlp_exceeds_precision_gate";
    }

    if (gate_fail != nullptr) {
        if (in.strict_pin_fp8_ag) {
            d.valid = false;
            d.reason = gate_fail;
            return d;
        }
        d.valid = true;
        d.fp8_ag_active = false;
        d.fell_back_safe = true;
        d.effective_mode = Fp8MoeAgQuantMode::DisabledBf16;
        d.effective_wire_bytes_per_rank = d.bf16_wire_bytes_per_rank;
        d.wire_reduction_pct = 0.0f;
        d.reason = gate_fail;
        return d;
    }

    const uint64_t fp8_data_b = (in.k_ver == kDsv41VerifyK) ? uint64_t(kBlade5PackedAgFp8DataB)
                                                            : (rows * uint64_t(kDsv41Dim));
    const uint64_t scale_b =
        (in.requested_mode == Fp8MoeAgQuantMode::Group128Fp8_143)
            ? ((in.k_ver == kDsv41VerifyK) ? uint64_t(kBlade5PackedAgFp8Grp128ScB)
                                           : (rows * uint64_t(kDsv41Dim / 128u) * 4ull))
            : ((in.k_ver == kDsv41VerifyK) ? uint64_t(kBlade5PackedAgFp8TokScB)
                                           : (rows * 4ull));
    const uint64_t aligned_b = align_up_256(fp8_data_b) + align_up_256(scale_b);
    d.valid = true;
    d.fp8_ag_active = true;
    d.effective_mode = in.requested_mode;
    d.effective_wire_bytes_per_rank = aligned_b;
    d.wire_reduction_pct =
        100.0f * (1.0f - static_cast<float>(aligned_b) / static_cast<float>(d.bf16_wire_bytes_per_rank));
    d.reason = (in.requested_mode == Fp8MoeAgQuantMode::Group128Fp8_143)
                   ? "ok_fp8_moe_ag_group128"
                   : "ok_fp8_moe_ag_per_token";
    return d;
}

// Pure-host deterministic FP8_143 (bias=7, max=240.0, E=15 poison-free) encoder/decoder for Blade 5 cancellation tests.
inline uint8_t encode_fp8_143_safe(float x) noexcept {
    if (!std::isfinite(x) || x == 0.0f) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax > 240.0f) ax = 240.0f; // Clamp strictly below E=15 (256..448 forbidden by G2-BUG-09/10)
    int best_code = 0;
    float best_err = ax;
    for (int e = 0; e <= 14; ++e) {
        for (int m = 0; m < 8; ++m) {
            float val = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                                 : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
            float err = std::fabs(ax - val);
            if (err < best_err) {
                best_err = err;
                best_code = (e << 3) | m;
            }
        }
    }
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(best_code));
}

inline float decode_fp8_143_safe(uint8_t code) noexcept {
    const int e = (code >> 3) & 0x0f;
    const int m = code & 0x07;
    if (e == 15) return 0.0f; // Poison code (should never be emitted by encode_fp8_143_safe)
    const float mag = (e == 0) ? std::ldexp(static_cast<float>(m), -9)
                               : std::ldexp(1.0f + static_cast<float>(m) / 8.0f, e - 7);
    return (code & 0x80u) ? -mag : mag;
}

inline float round_bf16_rne(float x) noexcept {
    if (!std::isfinite(x)) return x;
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    u &= 0xffff0000u;
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

struct Fp8MoeAgCancelSimResult {
    float exact_sum = 0.0f;
    float bf16_ag_sum = 0.0f;
    float fp8_ag_sum = 0.0f;
    float cancellation_ratio = 1.0f;
    float bf16_abs_err = 0.0f;
    float fp8_abs_err = 0.0f;
    float fp8_rel_err = 0.0f;
    uint32_t e15_poison_count = 0u;
};

// Simulates one channel across 8 TP8 ranks with each rank's group/token amax scale.
inline Fp8MoeAgCancelSimResult simulate_fp8_moe_ag_cancellation(const std::array<float, 8>& rank_partials,
                                                                const std::array<float, 8>& rank_amax) noexcept {
    Fp8MoeAgCancelSimResult out{};
    float sum_abs = 0.0f;
    for (size_t r = 0; r < 8u; ++r) {
        const float v = rank_partials[r];
        out.exact_sum += v;
        sum_abs += std::fabs(v);
        out.bf16_ag_sum += round_bf16_rne(v);

        const float am = std::max(std::fabs(rank_amax[r]), std::fabs(v));
        const float sc = (am > 1.0e-30f) ? (am / 240.0f) : 1.0f;
        const float q_in = (am > 1.0e-30f) ? (v / sc) : 0.0f;
        const uint8_t code = encode_fp8_143_safe(q_in);
        if (((code >> 3) & 0x0f) == 15) ++out.e15_poison_count;
        out.fp8_ag_sum += decode_fp8_143_safe(code) * sc;
    }
    const float denom = std::max(std::fabs(out.exact_sum), 1.0e-6f);
    out.cancellation_ratio = sum_abs / denom;
    out.bf16_abs_err = std::fabs(out.bf16_ag_sum - out.exact_sum);
    out.fp8_abs_err = std::fabs(out.fp8_ag_sum - out.exact_sum);
    out.fp8_rel_err = out.fp8_abs_err / denom;
    return out;
}

// ============================================================================
// Blade 6 Part A: 4K Indexer Pure-4K Routing (Strict Anti-Double-Count vs 120K)
// ============================================================================
enum class Blade6Idx4kStrategy : uint8_t {
    Rejected = 0,
    Dense4096Baseline = 1,
    Ratio2HalfWidth2048 = 2,
    Route1c4kFixedWidth = 3,
    KvShardSplit = 4,
    HeadSplitCapped = 5,
};

struct Blade6Idx4kPolicyInput {
    uint32_t layer = 2u;          // Indexer source layer in {2,8,14,20,24,28,32,36}
    uint32_t ratio = 2u;          // 2 for L2/8/14, 1 for L20/24/28/32/36
    uint32_t seq_len = 4096u;     // start_pos + K
    uint32_t b_local = 1u;        // 1 for C1
    uint32_t world_size = 8u;
    uint32_t tp_size = 4u;
    uint32_t dp_groups = 2u;
    bool c1_single_request_8c_mirror = true; // true when all 8 ranks mirror same C1 request
    bool route1c_enabled = false;
    bool route1c_routes_4k_to_64k_plan = false; // current bug in dsv41_dspark_c1.cpp:2641!
    bool route3b_enabled = false;
    bool enable_ratio2_2048_mme = false;
    bool enable_kv_shard_split = false;
    bool enable_head_split = false;
    uint32_t requested_shard_ranks = 0u; // 0 = auto (tp_size if independent DP, else world_size)
};

struct Blade6Idx4kPolicyDecision {
    bool valid = false;
    Blade6Idx4kStrategy strategy = Blade6Idx4kStrategy::Rejected;
    uint32_t clen = 0u;
    uint32_t mme_m = 0u;
    uint32_t mme_n = 0u;
    uint32_t comm_bytes_per_layer = 0u;
    bool pruned_plan_active = false;       // MUST be false at 4K (anti-double-count proof)
    bool route3b_active = false;           // MUST be false at C1 b_local=1 (anti-double-count proof)
    bool orthogonal_to_120k_cure = false;  // true iff win applies strictly at 4K without counting 120K growth
    const char* reason = "uninitialized";
};

inline constexpr bool is_dsv41_indexer_src_layer(uint32_t layer) noexcept {
    return layer == 2u || layer == 8u || layer == 14u || layer == 20u ||
           layer == 24u || layer == 28u || layer == 32u || layer == 36u;
}

inline constexpr Blade6Idx4kPolicyDecision resolve_blade6_4k_indexer_policy(Blade6Idx4kPolicyInput in) noexcept {
    Blade6Idx4kPolicyDecision d{};
    if (in.seq_len == 0u) {
        d.reason = "fail_closed_invalid_zero_seq_len";
        return d;
    }
    if (!is_dsv41_indexer_src_layer(in.layer)) {
        d.reason = "fail_closed_not_an_indexer_source_layer";
        return d;
    }
    if (in.ratio != 1u && in.ratio != 2u) {
        d.reason = "fail_closed_invalid_indexer_ratio";
        return d;
    }
    const bool expected_r2 = (in.layer == 2u || in.layer == 8u || in.layer == 14u);
    if ((in.ratio == 2u) != expected_r2) {
        d.reason = "fail_closed_layer_ratio_mismatch";
        return d;
    }
    if (in.enable_kv_shard_split && in.enable_head_split) {
        d.reason = "fail_closed_conflicting_kv_shard_and_head_split";
        return d;
    }

    d.clen = (in.ratio == 2u) ? (in.seq_len >> 1) : in.seq_len;
    d.pruned_plan_active = (in.layer > 20u) && (d.clen > 16384u);
    d.route3b_active = in.route3b_enabled && (in.b_local >= 2u);

    // Fail-closed guard against the exact 4K Route 1C regression trap (src/dsv41_dspark_c1.cpp:2641):
    // routing clen <= 4096 through idx_mme_t6_64k[0] runs N=8192 MME + 2 extra TPC launches!
    if (d.clen <= 4096u && in.route1c_enabled && in.route1c_routes_4k_to_64k_plan) {
        d.reason = "fail_closed_route1c_4k_regression_bypasses_fast_4k_to_8192_mme";
        return d;
    }

    const uint32_t full_m = kDsv41VerifyK * kDsv41IdxHeads; // 192
    const uint32_t auto_w = (in.dp_groups > 1u && !in.c1_single_request_8c_mirror) ? in.tp_size : in.world_size;
    const uint32_t split_w = (in.requested_shard_ranks > 0u) ? in.requested_shard_ranks : auto_w;

    if (in.enable_kv_shard_split) {
        if (in.dp_groups > 1u && !in.c1_single_request_8c_mirror && split_w > in.tp_size) {
            d.reason = "fail_closed_cross_dp_shard_forbidden_for_independent_dp_requests";
            return d;
        }
        if (split_w < 2u || split_w > in.world_size || (d.clen % split_w) != 0u) {
            d.reason = "fail_closed_kv_shard_split_indivisible_clen";
            return d;
        }
        d.valid = true;
        d.strategy = Blade6Idx4kStrategy::KvShardSplit;
        d.mme_m = full_m;
        d.mme_n = d.clen / split_w; // 4096/4=1024 or 4096/8=512 (linear N & HBM cut!)
        // Local Top-512 -> AllGather (bf16/f16 score + u16/i16 idx = 4B/entry, or 8B f32+i32):
        // Conservative 4B packed (f16/bf16 score + u16 local_pos) => 6 * 512 * 4 = 12,288 B/rank!
        d.comm_bytes_per_layer = kDsv41VerifyK * kDsv41IdxTopK * 4u;
        d.orthogonal_to_120k_cure = (d.clen <= 4096u);
        d.reason = "ok_kv_shard_split_linear_mme_and_12KiB_topk_ag";
        return d;
    }

    if (in.enable_head_split) {
        if (in.dp_groups > 1u && !in.c1_single_request_8c_mirror && split_w > in.tp_size) {
            d.reason = "fail_closed_cross_dp_head_split_forbidden_for_independent_dp_requests";
            return d;
        }
        if (split_w < 2u || split_w > in.world_size || (kDsv41IdxHeads % split_w) != 0u ||
            ((kDsv41IdxHeads / split_w) & 1u) != 0u) {
            d.reason = "fail_closed_head_split_requires_even_heads_per_rank";
            return d;
        }
        const uint32_t local_m = kDsv41VerifyK * (kDsv41IdxHeads / split_w); // 48 @ TP4, 24 @ TP8
        // Note: Gaudi2 MME M=128 floor means M=48/24 still pays 1 full M-step (max 2x vs M=192's 2 steps),
        // reads 100% of idx_k on every rank, AND pays full F32 score AllReduce (6 * clen * 4 B = 96 KiB @ 4K)!
        d.valid = true;
        d.strategy = Blade6Idx4kStrategy::HeadSplitCapped;
        d.mme_m = (local_m < kDsv41MmeMinMGran) ? kDsv41MmeMinMGran : local_m;
        d.mme_n = (in.enable_ratio2_2048_mme && in.ratio == 2u && d.clen <= 2048u) ? 2048u : 4096u;
        d.comm_bytes_per_layer = kDsv41VerifyK * d.clen * 4u; // per-rank F32 score AR = 96 KiB @ clen=4096
        d.orthogonal_to_120k_cure = (in.seq_len <= 4096u) && (d.clen <= 4096u) && !d.pruned_plan_active;
        d.reason = "ok_head_split_warning_m128_floor_and_96KiB_score_ar";
        return d;
    }

    if (in.enable_ratio2_2048_mme && in.ratio == 2u && d.clen <= 2048u) {
        d.valid = true;
        d.strategy = Blade6Idx4kStrategy::Ratio2HalfWidth2048;
        d.mme_m = full_m;
        d.mme_n = 2048u; // Cuts 2x wasted MME columns on L2/L8/L14 at 4K with 0 extra comm!
        d.comm_bytes_per_layer = 0u;
        d.orthogonal_to_120k_cure = (in.seq_len <= 4096u);
        d.reason = "ok_ratio2_half_width_2048_mme_zero_comm";
        return d;
    }

    if (in.route1c_enabled && d.clen <= 4096u) {
        d.valid = true;
        d.strategy = Blade6Idx4kStrategy::Route1c4kFixedWidth;
        d.mme_m = full_m;
        d.mme_n = 4096u;
        d.comm_bytes_per_layer = 0u;
        d.orthogonal_to_120k_cure = false; // Route 1C belongs to 120K cure; never double-count at 4K!
        d.reason = "ok_route1c_fixed_to_4096_mme_not_counted_as_4k_win";
        return d;
    }

    d.valid = true;
    d.strategy = Blade6Idx4kStrategy::Dense4096Baseline;
    d.mme_m = full_m;
    d.mme_n = 4096u;
    d.comm_bytes_per_layer = 0u;
    d.orthogonal_to_120k_cure = (in.seq_len <= 4096u) && (d.clen <= 4096u) && !d.pruned_plan_active;
    d.reason = "ok_dense_4096_baseline";
    return d;
}

// ============================================================================
// Blade 6 Part B: use_fp8_engwkv_ C1 Wiring & Fail-Closed Corruption Guard
// ============================================================================
inline constexpr uint64_t kEngwkvK               = 6144ull;
inline constexpr uint64_t kEngwkvN               = 25600ull;
inline constexpr uint64_t kEngwkvBf16BytesPerL   = kEngwkvK * kEngwkvN * 2ull; // 314,572,800 B (300 MiB)
inline constexpr uint64_t kEngwkvFp8BytesPerL    = kEngwkvK * kEngwkvN * 1ull; // 157,286,400 B (150 MiB)
inline constexpr uint64_t kEngwkvScaleBytesPerL  = kEngwkvN * 4ull;            //     102,400 B
inline constexpr uint32_t kEngwkvActiveLayerCnt  = 2u;                         // L1 and L14 only

struct Fp8EngwkvC1PolicyInput {
    bool request_fp8_engwkv = false;
    bool g2w_has_mxfp8_engwkv = true;
    bool pre_g1_fp8_wired = false;           // CRITICAL: emit_verify_layer_pre_g1 currently hardcodes BF16!
    bool c1_uses_db_pre_plan = false;
    bool db_engram_patch_tags_wired = false; // patch_c1_pre_common currently has 0 engram patch tags!
    bool request_1pass_engram_emb = false;
    bool engram_emb_outlier_audited = false; // unnormalized lookup emb needs audit before 1-pass
    bool pf_eng_hilo = true;                 // G2-BUG-38 symmetry with prefill
    bool dec_eng_hilo = true;
};

struct Fp8EngwkvC1PolicyDecision {
    bool valid = false;
    bool enabled = false;
    bool use_hilo_emb = true;
    uint64_t hbm_weight_bytes_saved_total = 0ull;
    const char* reason = "uninitialized";
};

inline constexpr Fp8EngwkvC1PolicyDecision resolve_fp8_engwkv_c1_policy(Fp8EngwkvC1PolicyInput in) noexcept {
    if (!in.request_fp8_engwkv) {
        return {true, false, true, 0ull, "disabled_bf16_engram_wkv"};
    }
    if (!in.g2w_has_mxfp8_engwkv) {
        return {false, false, true, 0ull, "fail_closed_g2w_missing_mxfp8_engram_wkv"};
    }
    if (!in.pre_g1_fp8_wired) {
        return {false, false, true, 0ull,
                "fail_closed_emit_verify_layer_pre_g1_missing_fp8_engwkv_branch_would_corrupt_bf16_read"};
    }
    if (in.c1_uses_db_pre_plan && !in.db_engram_patch_tags_wired) {
        return {false, false, true, 0ull,
                "fail_closed_patch_c1_pre_common_missing_engram_weight_scale_tags"};
    }
    if (in.pf_eng_hilo != in.dec_eng_hilo) {
        return {false, false, true, 0ull,
                "fail_closed_g2_bug_38_engram_pf_dec_hilo_asymmetry"};
    }
    const bool want_1pass = in.request_1pass_engram_emb || !in.dec_eng_hilo;
    if (want_1pass && !in.engram_emb_outlier_audited) {
        return {false, false, true, 0ull,
                "fail_closed_1pass_engram_emb_requires_outlier_audit"};
    }
    const bool hilo_eff = !want_1pass;
    const uint64_t saved =
        uint64_t(kEngwkvActiveLayerCnt) * (kEngwkvBf16BytesPerL - kEngwkvFp8BytesPerL - kEngwkvScaleBytesPerL);
    return {true, true, hilo_eff, saved,
            hilo_eff ? "ok_fp8_engwkv_hilo_c1" : "ok_fp8_engwkv_1pass_audited_c1"};
}

// ============================================================================
// Blade 6 Part C: Safe-Matrix wq_a/wkv FP8, G2-BUG-68 Hard Ban & Lane A14 Dock
// ============================================================================
// G2-BUG-68: wq_b, wo_a, wo_b are silicon-proven Hi+Lo-required (1-pass FP8 causes severe degradation).
inline constexpr uint8_t kG2Bug68Banned1PassMask =
    kDenseHiloBitWqb | kDenseHiloBitWoa | kDenseHiloBitWob; // 0x1Cu

// G2-BUG-67/68: Known outlier layers on wqkv that require Hi+Lo unless certified by Lane A14 offline sim.
inline constexpr uint64_t kWqkvOutlierLayerMask = (1ull << 2) | (1ull << 8) | (1ull << 14);

inline constexpr uint64_t kWqaBf16BytesPerL = 1280ull * 5120ull * 2ull; // 13,107,200 B (12.5 MiB)
inline constexpr uint64_t kWkvBf16BytesPerL =  512ull * 5120ull * 2ull; //  5,242,880 B ( 5.0 MiB)
inline constexpr uint64_t kWqaFp8BytesPerL  = 1280ull * 5120ull * 1ull; //  6,553,600 B ( 6.25 MiB)
inline constexpr uint64_t kWkvFp8BytesPerL  =  512ull * 5120ull * 1ull; //  2,621,440 B ( 2.5 MiB)
inline constexpr uint64_t kWqkvScaleBytesPerL = (1280ull + 512ull) * 4ull; // 7,168 B

// Seamless docking receipt produced by Lane A14 offline precision simulator (4-tuple fingerprint + gates).
struct LaneA14OfflineSimReceipt {
    bool present = false;
    bool certifies_wqkv_1pass_non_outlier = false;
    bool certifies_wqkv_1pass_outliers = false;
    std::string_view git_commit{};
    std::string_view weight_fingerprint{};
    std::string_view oracle_id{};
    std::string_view manifest_digest{};
    uint32_t e15_poison_count = 0u;
    double fast_path_coverage_pct = 0.0;
    double mean_abs_dlp = 1.0;
    double argmax_off_pct = 100.0;
    double sp_tf_flip_pct = 100.0;
    double max_logit_gap = 100.0;
};

struct LaneA14AcceptanceLimits {
    double min_fast_path_coverage_pct = 99.9;
    double max_mean_abs_dlp = 0.020;
    double max_argmax_off_pct = 0.50;
    double max_sp_tf_flip_pct = 0.50;
    double max_logit_gap = 0.150;
};

struct LaneA14ReceiptAudit {
    bool valid = false;
    const char* reason = "uninitialized";
};

inline constexpr LaneA14ReceiptAudit validate_lane_a14_receipt(
    const LaneA14OfflineSimReceipt& rec,
    LaneA14AcceptanceLimits lim = {}) noexcept {
    if (!rec.present) {
        return {false, "missing_lane_a14_receipt"};
    }
    if (rec.git_commit.empty() || rec.weight_fingerprint.empty() ||
        rec.oracle_id.empty() || rec.manifest_digest.empty()) {
        return {false, "fail_closed_incomplete_4tuple_fingerprint"};
    }
    if (rec.e15_poison_count > 0u) {
        return {false, "fail_closed_g2_bug_09_10_e15_poison_in_lane_a14_sim"};
    }
    // NaN/Inf/negative-safe range checks (G2-BUG-63): negated `>= && <=` catches NaN cleanly in constexpr.
    if (!(rec.fast_path_coverage_pct >= lim.min_fast_path_coverage_pct && rec.fast_path_coverage_pct <= 100.0)) {
        return {false, "fail_closed_fast_path_coverage_below_threshold"};
    }
    if (!(rec.mean_abs_dlp >= 0.0 && rec.mean_abs_dlp <= lim.max_mean_abs_dlp)) {
        return {false, "fail_closed_mean_abs_dlp_exceeds_limit"};
    }
    if (!(rec.argmax_off_pct >= 0.0 && rec.argmax_off_pct <= lim.max_argmax_off_pct)) {
        return {false, "fail_closed_argmax_off_pct_exceeds_limit"};
    }
    if (!(rec.sp_tf_flip_pct >= 0.0 && rec.sp_tf_flip_pct <= lim.max_sp_tf_flip_pct)) {
        return {false, "fail_closed_sp_tf_flip_pct_exceeds_limit"};
    }
    if (!(rec.max_logit_gap >= 0.0 && rec.max_logit_gap <= lim.max_logit_gap)) {
        return {false, "fail_closed_max_logit_gap_exceeds_limit"};
    }
    return {true, "ok_lane_a14_receipt_verified"};
}

struct G2Bug68GuardResult {
    bool valid = false;
    int first_bad_layer = -1;
    uint8_t offending_bits = 0u;
    const char* reason = "ok";
};

// Hard Fail-Closed G2-BUG-68 guard: forbids 1-pass FP8 on wq_b / wo_a / wo_b across all 40 layers
// and forbids c1_dense_1pass >= 2 (which sets c1_1p_all = true in src/dsv41_dspark.cpp:353).
inline constexpr G2Bug68GuardResult validate_g2_bug_68_dense_1pass_guard(
    int c1_dense_1pass,
    bool use_fp8_wqb,
    bool use_fp8_woa,
    bool use_fp8_wob,
    const std::array<uint8_t, 40>& pf_hilo_masks,
    const std::array<uint8_t, 40>& dec_hilo_masks) noexcept {
    if (c1_dense_1pass < 0 || c1_dense_1pass > 2) {
        return {false, -1, 0u, "fail_closed_invalid_c1_dense_1pass_range"};
    }
    if (c1_dense_1pass >= 2) {
        return {false, -1, kG2Bug68Banned1PassMask,
                "fail_closed_g2_bug_68_c1_dense_1pass_ge_2_enables_1pass_on_banned_wqb_woa_wob"};
    }
    const uint8_t active_banned =
        (use_fp8_wqb ? kDenseHiloBitWqb : uint8_t(0u)) |
        (use_fp8_woa ? kDenseHiloBitWoa : uint8_t(0u)) |
        (use_fp8_wob ? kDenseHiloBitWob : uint8_t(0u));

    for (int l = 0; l < 40; ++l) {
        const uint8_t pf = static_cast<uint8_t>(pf_hilo_masks[size_t(l)] & 63u);
        const uint8_t dec = static_cast<uint8_t>(dec_hilo_masks[size_t(l)] & 63u);
        if (pf != dec) {
            return {false, l, static_cast<uint8_t>(pf ^ dec),
                    "fail_closed_g2_bug_38_pf_dec_dense_hilo_asymmetry"};
        }
        const uint8_t missing_hilo = static_cast<uint8_t>(active_banned & static_cast<uint8_t>(~dec));
        if (missing_hilo != 0u) {
            return {false, l, missing_hilo,
                    "fail_closed_g2_bug_68_banned_1pass_fp8_on_wqb_woa_or_wob"};
        }
    }
    return {true, -1, 0u, "ok_g2_bug_68_and_38_clean"};
}

struct Blade6SafeDenseFp8Input {
    int c1_dense_1pass = 1; // 0 = HiLo everywhere, 1 = safe-matrix 1-pass (wqkv), >=2 FORBIDDEN
    bool use_fp8_wqa = false;
    bool use_fp8_wkv = false;
    bool use_fp8_wqb = false;
    bool use_fp8_woa = false;
    bool use_fp8_wob = false;
    bool c1_fuse_pm_pre = true;
    bool c1_fuse_pm_pre_fp8_unlocked = false;   // src/dsv41_dspark_plans_c1.cpp:249 gate removed
    bool mega_mhc_s24_stage2_f8_wired = false;  // src/dsv41_dspark.cpp:502 ORs MM_OUT_F8 (+ MM_OUT_HILO)
    std::array<uint8_t, 40> pf_hilo_masks{};
    std::array<uint8_t, 40> dec_hilo_masks{};
    LaneA14OfflineSimReceipt a14_receipt{};
    LaneA14AcceptanceLimits a14_limits{};
};

struct Blade6SafeDenseFp8Decision {
    bool valid = false;
    bool merged_f8_wqkv_active = false;
    bool any_wqkv_1pass = false;
    uint32_t wqkv_hilo_layer_count = 0u;
    uint64_t hbm_weight_bytes_saved_40l = 0ull;
    int first_bad_layer = -1;
    const char* reason = "uninitialized";
};

inline constexpr Blade6SafeDenseFp8Decision resolve_blade6_safe_dense_fp8_policy(
    const Blade6SafeDenseFp8Input& in) noexcept {
    Blade6SafeDenseFp8Decision d{};

    // 1. Enforce G2-BUG-68 & G2-BUG-38 unconditionally first!
    const G2Bug68GuardResult g68 = validate_g2_bug_68_dense_1pass_guard(
        in.c1_dense_1pass, in.use_fp8_wqb, in.use_fp8_woa, in.use_fp8_wob,
        in.pf_hilo_masks, in.dec_hilo_masks);
    if (!g68.valid) {
        d.first_bad_layer = g68.first_bad_layer;
        d.reason = g68.reason;
        return d;
    }

    const bool any_wqkv_fp8 = in.use_fp8_wqa || in.use_fp8_wkv;
    if (!any_wqkv_fp8) {
        d.valid = true;
        d.reason = "ok_bf16_wqkv_baseline";
        return d;
    }

    // 2. Seam-B C1 fused post_moe+pre wiring check (dsv41_dspark_plans_c1.cpp:249 + dsv41_dspark.cpp:502)
    if (in.c1_fuse_pm_pre) {
        if (!in.c1_fuse_pm_pre_fp8_unlocked) {
            d.reason = "fail_closed_c1_fuse_pm_pre_still_blocks_fp8_wqa_wkv";
            return d;
        }
        if (!in.mega_mhc_s24_stage2_f8_wired) {
            d.reason = "fail_closed_mega_mhc_s24_seam_b_missing_MM_OUT_F8_stage2_wiring";
            return d;
        }
    }

    // 3. Audit per-layer wqkv 1-pass vs Hi+Lo against outlier mask {L02,L08,L14} & Lane A14 receipt!
    bool outlier_uses_1pass = false;
    bool non_outlier_uses_1pass = false;
    uint32_t hilo_cnt = 0u;
    for (int l = 0; l < 40; ++l) {
        const bool is_hilo = ((in.dec_hilo_masks[size_t(l)] & kDenseHiloBitWqkv) != 0u);
        if (is_hilo) {
            ++hilo_cnt;
        } else {
            const bool is_outlier = (((kWqkvOutlierLayerMask >> l) & 1ull) != 0ull);
            if (is_outlier) outlier_uses_1pass = true;
            else non_outlier_uses_1pass = true;
        }
    }

    d.wqkv_hilo_layer_count = hilo_cnt;
    d.any_wqkv_1pass = outlier_uses_1pass || non_outlier_uses_1pass;

    if (in.c1_dense_1pass == 0 && d.any_wqkv_1pass) {
        d.reason = "fail_closed_c1_dense_1pass_0_conflicts_with_1pass_wqkv_mask";
        return d;
    }

    if (d.any_wqkv_1pass) {
        const LaneA14ReceiptAudit rec_ok = validate_lane_a14_receipt(in.a14_receipt, in.a14_limits);
        if (!rec_ok.valid) {
            d.reason = rec_ok.reason;
            return d;
        }
        if (non_outlier_uses_1pass && !in.a14_receipt.certifies_wqkv_1pass_non_outlier) {
            d.reason = "fail_closed_lane_a14_receipt_did_not_certify_wqkv_1pass_non_outlier";
            return d;
        }
        if (outlier_uses_1pass && !in.a14_receipt.certifies_wqkv_1pass_outliers) {
            d.reason = "fail_closed_g2_bug_67_68_wqkv_outlier_layers_L2_L8_L14_require_hilo_or_a14_cert";
            return d;
        }
    }

    d.merged_f8_wqkv_active = in.use_fp8_wqa && in.use_fp8_wkv;
    uint64_t saved_per_l = 0ull;
    if (d.merged_f8_wqkv_active) {
        saved_per_l = (kWqaBf16BytesPerL + kWkvBf16BytesPerL) -
                      (kWqaFp8BytesPerL + kWkvFp8BytesPerL) - kWqkvScaleBytesPerL;
    } else {
        if (in.use_fp8_wqa) saved_per_l += (kWqaBf16BytesPerL - kWqaFp8BytesPerL - 1280ull * 4ull);
        if (in.use_fp8_wkv) saved_per_l += (kWkvBf16BytesPerL - kWkvFp8BytesPerL - 512ull * 4ull);
    }
    d.hbm_weight_bytes_saved_40l = uint64_t(kDsv41Layers) * saved_per_l;
    d.valid = true;
    d.reason = d.merged_f8_wqkv_active
                   ? (d.any_wqkv_1pass ? "ok_merged_f8_wqkv_with_a14_verified_1pass"
                                       : "ok_merged_f8_wqkv_full_hilo")
                   : "ok_partial_f8_wqa_or_wkv";
    return d;
}

}  // namespace g2m::wave4b
