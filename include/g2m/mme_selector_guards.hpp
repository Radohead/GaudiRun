#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace g2m {

// Phase 4A W0.1 (ICD-2 §4 / SE-5): Fail-closed MME template selectors & D4 compatibility guard.
// Zero hardware/Synapse dependencies so L0 unit tests (`test_safety_guards`) verify every throw path directly.

inline void validate_dfly2_offload_compat(bool dfly2_enabled, bool host_kv_offload) {
    if (dfly2_enabled && host_kv_offload) {
        throw std::runtime_error(
            "dsv41: fail-closed (D4): DFly2 drafter cannot be enabled with host_kv_offload "
            "(DFly2 is frozen with DP4; disable host_kv_offload or use --drafter dspark)");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_c1_tree_mme_checked(int T,
                                            const Tmpl& t6,
                                            const Tmpl& t8,
                                            const Tmpl& t12) {
    switch (T) {
        case 6:  return t6;
        case 8:  return t8;
        case 12: return t12;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_c1_tree_mme: unsupported C1 tree token count T=" + std::to_string(T) +
                " (supported: {6,8,12})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_verify_mme_checked(int T,
                                           const Tmpl& t6,
                                           const Tmpl& t12,
                                           const Tmpl& t24,
                                           const Tmpl& t48,
                                           const Tmpl& t96) {
    switch (T) {
        case 6:  return t6;
        case 12: return t12;
        case 24: return t24;
        case 48: return t48;
        case 96: return t96;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_ver_mme: unsupported verify token count T=" + std::to_string(T) +
                " (supported: {6,12,24,48,96})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_verify_mme_checked(int T,
                                           const Tmpl& t6,
                                           const Tmpl& t12,
                                           const Tmpl& t24,
                                           const Tmpl& t48,
                                           const Tmpl& t96,
                                           const Tmpl& t128) {
    switch (T) {
        case 6:   return t6;
        case 12:  return t12;
        case 24:  return t24;
        case 48:  return t48;
        case 96:  return t96;
        case 128: return t128;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_ver_mme: unsupported verify token count T=" + std::to_string(T) +
                " (supported: {6,12,24,48,96,128})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_draft_mme_checked(int B_local,
                                          const Tmpl& t5,
                                          const Tmpl& t12,
                                          const Tmpl& t24,
                                          const Tmpl& t40,
                                          const Tmpl& t80) {
    switch (B_local) {
        case 1:  return t5;
        case 2:  return t12;
        case 4:  return t24;
        case 8:  return t40;
        case 16: return t80;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_drf_mme: unsupported draft B_local=" + std::to_string(B_local) +
                " (supported: {1,2,4,8,16})");
    }
}

inline int pick_draft_m_mme_checked(int B_local) {
    switch (B_local) {
        case 1:  return 5;
        case 2:  return 12;
        case 4:  return 24;
        case 8:  return 40;
        case 16: return 80;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_draft_m_mme: unsupported draft B_local=" + std::to_string(B_local) +
                " (supported: {1,2,4,8,16})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_dfly_mme_checked(int T,
                                         const Tmpl& t6,
                                         const Tmpl& t12,
                                         const Tmpl& t24,
                                         const Tmpl& t48,
                                         const Tmpl& t96) {
    switch (T) {
        case 6:  return t6;
        case 12: return t12;
        case 24: return t24;
        case 48: return t48;
        case 96: return t96;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_mme (dfly2): unsupported T=" + std::to_string(T) +
                " (supported: {6,12,24,48,96})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_verify_b_mme_checked(int B_local,
                                             const Tmpl& b1,
                                             const Tmpl& b2,
                                             const Tmpl& b4,
                                             const Tmpl& b8,
                                             const Tmpl& b16) {
    switch (B_local) {
        case 1:  return b1;
        case 2:  return b2;
        case 4:  return b4;
        case 8:  return b8;
        case 16: return b16;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_ver_b_mme: unsupported verify B_local=" + std::to_string(B_local) +
                " (supported: {1,2,4,8,16})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_draft_tloc_mme_checked(int T_loc,
                                               const Tmpl& t5,
                                               const Tmpl& t10,
                                               const Tmpl& t20,
                                               const Tmpl& t40,
                                               const Tmpl& t80) {
    switch (T_loc) {
        case 5:  return t5;
        case 10: return t10;
        case 20: return t20;
        case 40: return t40;
        case 80: return t80;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_drf_tloc_mme: unsupported draft T_loc=" + std::to_string(T_loc) +
                " (supported: {5,10,20,40,80})");
    }
}

template <typename Tmpl>
inline const Tmpl& pick_dfly_b_mme_checked(int B_local,
                                           const Tmpl& t1,
                                           const Tmpl& t2,
                                           const Tmpl& t4,
                                           const Tmpl& t8,
                                           const Tmpl& t16) {
    switch (B_local) {
        case 1:  return t1;
        case 2:  return t2;
        case 4:  return t4;
        case 8:  return t8;
        case 16: return t16;
        default:
            throw std::invalid_argument(
                "dsv41: fail-closed pick_b (dfly2): unsupported B_local=" + std::to_string(B_local) +
                " (supported: {1,2,4,8,16})");
    }
}

// Lane B4 (TP4-MoE B=1, k_ver=6 NaN fix): route decision for SRAM FP8 MoE in verify plans.
// Under use_tp4_moe_ (F_loc=576, e_loc=384), the EP-only grouped TPC vmoe fallback hardcodes
// kInterDim=2304 (4x OOB read and NG=1152>>8 invalid for f8_vmoe_up). TG_ver=6 MUST use SRAM MoE.
inline bool dsv41_use_sram_moe_for_verify(bool use_t2,
                                          bool use_dyn_moe,
                                          bool use_sram_fp8_moe,
                                          bool use_tp4_dense,
                                          bool use_tp4_moe,
                                          uint32_t e_loc,
                                          bool high_sram_ok,
                                          int tg_ver) {
    const int sram_min_tg = use_tp4_moe ? 6 : (use_tp4_dense ? 12 : 24);
    const bool tg_supported = (use_tp4_moe && tg_ver == 6) ||
                              tg_ver == 12 || tg_ver == 24 || tg_ver == 48 ||
                              tg_ver == 96 || tg_ver == 128 || tg_ver == 192 || tg_ver == 384;
    return use_t2 && !use_dyn_moe && use_sram_fp8_moe &&
           (use_tp4_moe || (e_loc >= 96u && e_loc <= 128u)) &&
           high_sram_ok && (tg_ver >= sram_min_tg) && tg_supported;
}

inline void validate_ep_only_vmoe_allowed(bool use_tp_moe, bool use_tp_w13_tb, const char* site) {
    if (use_tp_moe || use_tp_w13_tb) {
        throw std::logic_error(
            std::string("dsv41: fail-closed: EP-only grouped vmoe fallback at ") +
            (site ? site : "unknown") +
            " is incompatible with TP-MoE (F_loc != kInterDim) or transposed W13 layout");
    }
}

// Wave 1.5 R1-1: Single SSOT for 4c/8c pf_att_sp plan_uh & dedicated sub-plan dedup.
// With W=32 (pf_attn_fp8>=2), UH=512 uses NW=16 waves (identical monitor count to UH=256, W=16)
// and cuts 4c T=2048 from 8 sub-plans to 4 dedicated plans -> 0 host flush_and_run_pre() syncs!
inline uint32_t dsv41_pf_att_sp_base_uh(bool pf_att_sp_dedup,
                                        bool can_w32_sp,
                                        uint32_t monitor_count,
                                        uint32_t ut) noexcept {
    if (monitor_count < 1264u) return 128u;
    if (pf_att_sp_dedup && can_w32_sp && ut >= 512u && (ut % 512u) == 0u) {
        return 512u;
    }
    return 256u;
}

inline bool dsv41_pf_att_sp_dedup_enabled(bool pf_att_sp_dedup,
                                          int world_size,
                                          int n_sp640_plans) noexcept {
    if (n_sp640_plans == 2) return true;
    return (world_size == 8 || pf_att_sp_dedup) &&
           n_sp640_plans >= 2 && n_sp640_plans <= 4;
}

// Wave 1.5 R1-2: Single SSOT for Route 3B (bmax128) layer gating + G2-BUG-58 grid-preserving flags.
// When route3b_l20_only is true, L2/L8/L14 skip bmax128 tail writes & bmax128_filter while keeping
// reduce_paged's 128-key pairing (0x400u) locked to build-time red_grid = 64 * k_ver.
inline bool dsv41_route3b_layer_active(bool route3b_l20_only, int layer_l) noexcept {
    return !route3b_l20_only || (layer_l == 20);
}

inline uint32_t dsv41_route3b_reduce_flags(bool use_route3b,
                                           bool use_route1c,
                                           bool route3b_l20_only,
                                           uint32_t idx_scores_stride_dp,
                                           int layer_l) noexcept {
    if (!use_route3b || idx_scores_stride_dp <= 8256u) return 0u;
    if (dsv41_route3b_layer_active(route3b_l20_only, layer_l)) return 0x200u;
    // G2-BUG-58: reduce_f8_r1c always pairs 128 keys/item (64*TW), so 0u cleanly omits tail write.
    // reduce_paged pairs 128 keys/item iff (flags & 0x600) != 0 -> pass 0x400u (pair without tail write).
    return use_route1c ? 0u : 0x400u;
}

// Wave 4A SSOT guards for C1 Route 3B, 1-pass 128K segment cap, Sinkhorn split, and 4K short-ctx Attn.
inline bool dsv41_c1_has_r3b_tail(bool use_route3b, uint32_t dp_stride) noexcept {
    // Only idx_scores_stride_dp (> 8256 and != 65536 ring stride) reserves the +8256 bmax128 tail!
    return use_route3b && (dp_stride > 8256u) && (dp_stride != 65536u);
}

inline bool dsv41_c1_r3b_pair128(bool use_route3b, bool use_route1c, uint32_t dp_stride) noexcept {
    // G2-BUG-58: Must stay 1:1 with dsv41_indexer_mme_reduce_gaudi2.c pair_128 & build-time red_grid = 64*K.
    return dsv41_c1_has_r3b_tail(use_route3b, dp_stride) && !use_route1c;
}

inline uint32_t dsv41_c1_idx_scores_stride(bool use_route3b,
                                           uint32_t base_stride,
                                           uint32_t dp_stride) noexcept {
    return dsv41_c1_has_r3b_tail(use_route3b, dp_stride) ? dp_stride : base_stride;
}

inline uint32_t dsv41_c1_idx_reduce_flags(bool use_route3b,
                                          bool use_route1c,
                                          bool route3b_l20_only,
                                          uint32_t dp_stride,
                                          int layer_l,
                                          bool do_stream) noexcept {
    const uint32_t eff_dp = dsv41_c1_has_r3b_tail(use_route3b, dp_stride) ? dp_stride : 0u;
    if (!do_stream) {
        return dsv41_route3b_reduce_flags(use_route3b, use_route1c, route3b_l20_only, eff_dp, layer_l);
    }
    // Streaming 64K-segment mode (do_stream == true): wrap scores modulo 65536 (into scores[0..65535])
    // and suppress bmax128 tail writes while preserving build-time 128-key pairing (G2-BUG-58).
    if (use_route1c) return 0x100u;  // reduce_f8_r1c stream_seg bit
    return (dsv41_c1_r3b_pair128(use_route3b, false, dp_stride) ? 0x400u : 0u) | 0x800u;
}

inline bool dsv41_c1_route3b_active(bool use_route3b,
                                    bool route3b_l20_only,
                                    int layer_l,
                                    uint32_t cand_mode,
                                    uint32_t dp_stride,
                                    bool has_filter_kernel) noexcept {
    const bool is_unpruned_r1 = (layer_l == 2 || layer_l == 8 || layer_l == 14 || layer_l == 20);
    return dsv41_c1_has_r3b_tail(use_route3b, dp_stride) && is_unpruned_r1 &&
           dsv41_route3b_layer_active(route3b_l20_only, layer_l) &&
           (cand_mode <= 1u) && has_filter_kernel;
}

inline uint32_t dsv41_c1_stream_idx_seg_cap(bool stream_idx_mirror,
                                            uint32_t eff_isc_stride,
                                            bool use_route3b) noexcept {
    const uint32_t min_128k_stride = use_route3b ? (131072u + 8256u) : 131072u;
    return (!stream_idx_mirror && eff_isc_stride >= min_128k_stride) ? 131072u : 65536u;
}

inline bool dsv41_c1_f63_idx_patch_eligible(bool chain_enabled,
                                            bool stream_idx_mirror,
                                            bool use_route1c,
                                            int clen) noexcept {
    // Route 1C runs synchronous DirectPlan::run() inside run_t6_stream_idx (pl_a->run() calls immediate
    // host-DMA flush_patches without Fence 63, followed by r1c_run_c1_prepare() & un-fenced patch_t6_128k(0)).
    // It MUST drain_ring() instead of using Fence-63 fast-patching, especially when Wave 4A rdec_surplus
    // unbinds stream_idx_mirror while preserving use_route1c=1!
    return chain_enabled && !stream_idx_mirror && !use_route1c && (clen <= 131072);
}

// Lane B18 (G2-BUG-80): Pure SSOT for dsv41_iq_to_f8_gaudi2 output tensor shape.
// The kernel packs 2 heads x 128B = 256B per vector store at oc={0, hp, t} (hp in [0..kIdxHeads/2)).
// Passing [128, 32, T] causes Gaudi2 hardware to silently clip bytes [128..255] on every odd head!
struct IqToF8OutDims {
    uint32_t dim0 = 256u;
    uint32_t dim1 = 16u;
};

inline IqToF8OutDims dsv41_iq_to_f8_out_dims(uint32_t k_idx_dim, uint32_t k_idx_heads) {
    // tpc/kernels/dsv41_iq_to_f8_gaudi2.c hard-codes hp in [0..16) -> 32 heads x 128B.
    if (k_idx_dim != 128u || k_idx_heads != 32u) {
        throw std::invalid_argument(
            "dsv41: invalid iq_to_f8 geometry (dim=" + std::to_string(k_idx_dim) +
            ", heads=" + std::to_string(k_idx_heads) + "; kernel requires dim=128, heads=32)");
    }
    return {2u * k_idx_dim, k_idx_heads / 2u};
}

inline void validate_iq_to_f8_out_shape(uint32_t dim0,
                                        uint32_t dim1,
                                        uint32_t k_idx_dim,
                                        uint32_t k_idx_heads) {
    const IqToF8OutDims want = dsv41_iq_to_f8_out_dims(k_idx_dim, k_idx_heads);
    if (dim0 != want.dim0 || dim1 != want.dim1) {
        throw std::logic_error(
            "dsv41: fail-closed (G2-BUG-80): iq_to_f8 output tensor shape [" +
            std::to_string(dim0) + "," + std::to_string(dim1) + "] != expected [" +
            std::to_string(want.dim0) + "," + std::to_string(want.dim1) +
            "] (256B pair-head store clips odd heads)");
    }
}

// Lane B18: Pure SSOT for Route 1C short-context (clen <= 4096) N=4096 fast-path & single-page
// Fence-63 device-chained execution (clen <= 8192 -> 1 page, 0 host drain_ring / DirectPlan::run stalls!).
inline constexpr bool dsv41_c1_route1c_use_4k_fast_path(bool use_route1c,
                                                        int clen,
                                                        bool has_4k_plan) noexcept {
    return use_route1c && has_4k_plan && (clen > 512) && (clen <= 4096);
}

inline constexpr bool dsv41_c1_route1c_single_page_chain_eligible(bool use_route1c,
                                                                  bool chain_enabled,
                                                                  int clen) noexcept {
    return use_route1c && chain_enabled && (clen > 512) && (clen <= 8192);
}

// Lane B18 (Blade 6-B): Pure SSOT for Group-1 Engram WKV execution mode matching Group 0 bit-for-bit.
enum class EngramWkvMode : uint8_t {
    Fp8_1Pass = 0,
    Fp8_HiLo = 1,
    Bf16_Mme = 2,
    Mxfp8_Tpc = 3,
};

inline constexpr EngramWkvMode dsv41_resolve_engram_wkv_mode(bool use_fp8_engwkv,
                                                             bool hilo_eng,
                                                             bool use_hbm_bf16_dense,
                                                             bool use_mxfp8_engwkv) noexcept {
    if (use_fp8_engwkv) return hilo_eng ? EngramWkvMode::Fp8_HiLo : EngramWkvMode::Fp8_1Pass;
    if (use_hbm_bf16_dense && !use_mxfp8_engwkv) return EngramWkvMode::Bf16_Mme;
    return EngramWkvMode::Mxfp8_Tpc;
}

inline bool dsv41_sinkhorn_split_eligible(uint32_t n_tok, uint32_t max_tpcs) noexcept {
    return (n_tok >= 1u) && (n_tok <= 12u) && (2u * n_tok <= max_tpcs);
}

inline uint32_t dsv41_sinkhorn_iters_arg(uint32_t iters, bool split_mode) noexcept {
    return (iters & 0xffffu) | (split_mode ? 0x10000u : 0u);
}

inline bool dsv41_c1_linear_l01_short4k_eligible(bool enabled,
                                                 bool has_kernel,
                                                 bool is_tree_capable,
                                                 bool fold_bucket,
                                                 bool single_slot_t12,
                                                 uint32_t ub,
                                                 uint32_t ut,
                                                 uint32_t verify_k,
                                                 bool has_cmp,
                                                 uint32_t h_loc) noexcept {
    return enabled && has_kernel && !is_tree_capable && !fold_bucket && !single_slot_t12 &&
           (ub == 1u) && (ut == verify_k) && !has_cmp && (h_loc == 8u || h_loc == 16u);
}

inline bool dsv41_c1_attn_short_4k_manifest_active(bool enabled,
                                                   bool has_kernel,
                                                   bool is_tree_capable,
                                                   bool dspark_enabled,
                                                   bool use_hbm_bf16_dense,
                                                   uint64_t sram_usable,
                                                   uint32_t h_loc) noexcept {
    return dspark_enabled && use_hbm_bf16_dense && (sram_usable >= (45ull << 20)) &&
           dsv41_c1_linear_l01_short4k_eligible(enabled, has_kernel, is_tree_capable,
                                                /*fold_bucket=*/false, /*single_slot_t12=*/false,
                                                /*ub=*/1u, /*ut=*/6u, /*verify_k=*/6u,
                                                /*has_cmp=*/false, h_loc);
}

inline bool dsv41_c1_attn_short_4k_eligible(bool enabled,
                                            bool has_kernel,
                                            uint32_t att_mode,
                                            uint32_t n_kv,
                                            uint32_t ub,
                                            uint32_t ut,
                                            uint32_t h_loc,
                                            bool single_slot_t12,
                                            bool is_tree_capable) noexcept {
    // Stage 1 hardcodes NC in {3, 4} (unconditionally writes 256 BF16 elements), so restrict strictly to {192, 256}.
    return enabled && has_kernel && !is_tree_capable && !single_slot_t12 &&
           (att_mode == 0u) && (n_kv == 192u || n_kv == 256u) && (ub == 1u) &&
           (ut >= 1u && ut <= 6u) && (h_loc == 8u || h_loc == 16u);
}

// Wave 1.5 R1-3: Single SSOT for W2HiLo dyn_m_cap selection (unlocks 256 when t512 + scratch fit).
inline uint32_t dsv41_w2_hilo_dyn_m_cap(bool is_dp2_tp4,
                                        int tg_ver,
                                        bool use_w2_hilo,
                                        bool dyn_ovf_batch,
                                        bool can_w2_hilo_256) noexcept {
    uint32_t cap = is_dp2_tp4
        ? ((tg_ver <= 12) ? 16u : ((tg_ver <= 24) ? 32u : ((tg_ver <= 64) ? 64u : 128u)))
        : ((tg_ver <= 12) ? 16u : ((tg_ver <= 48) ? 32u : ((tg_ver <= 96) ? 64u : ((tg_ver <= 192) ? 128u : 256u))));
    if (use_w2_hilo && cap > 128u && !(dyn_ovf_batch && can_w2_hilo_256)) {
        cap = 128u;
    }
    return cap;
}

// Wave 1.5 R1-3: Deterministic LPT (Longest Processing Time first) A/B expert partition.
// Greedily assigns active experts (descending cnt, tie-break lower expert id) to the lighter half
// subject to |half_a| <= e_half and |half_b| <= (e_loc - e_half).
inline void dsv41_lpt_assign_halves(const int* cnts,
                                    int e_loc,
                                    int e_half,
                                    std::vector<int>& half_a,
                                    std::vector<int>& half_b) {
    half_a.clear();
    half_b.clear();
    if (!cnts || e_loc <= 0) return;
    if (e_half < 0) e_half = 0;
    if (e_half > e_loc) e_half = e_loc;
    const int cap_a = e_half;
    const int cap_b = e_loc - e_half;

    std::vector<int> active;
    active.reserve(static_cast<size_t>(e_loc));
    for (int e = 0; e < e_loc; ++e) {
        if (cnts[e] > 0) active.push_back(e);
    }
    std::stable_sort(active.begin(), active.end(), [&](int a, int b) {
        if (cnts[a] != cnts[b]) return cnts[a] > cnts[b];
        return a < b;
    });

    int load_a = 0;
    int load_b = 0;
    for (int e : active) {
        const bool a_ok = static_cast<int>(half_a.size()) < cap_a;
        const bool b_ok = static_cast<int>(half_b.size()) < cap_b;
        if (a_ok && (!b_ok || load_a <= load_b)) {
            half_a.push_back(e);
            load_a += cnts[e];
        } else if (b_ok) {
            half_b.push_back(e);
            load_b += cnts[e];
        }
    }
}

// Wave 1.5 R1-3: Compute 128B-aligned slot row stride for 2-slot FP32 Split-K output [2*slot_rows, N].
inline uint32_t dsv41_split_k2_row_stride(uint32_t M, uint32_t N) noexcept {
    if (M == 0u || N == 0u) return 0u;
    const uint64_t row_bytes = static_cast<uint64_t>(N) * 4ull;
    // Find smallest rows >= M such that (rows * row_bytes) % 128 == 0.
    uint64_t r = M;
    while (((r * row_bytes) & 127ull) != 0ull) ++r;
    return static_cast<uint32_t>(r);
}

// Wave 1.5 R1-3: Single SSOT for dsv41_moe_mme_swiglu_f8_tp bit-12 (fixed_m_plane = 0x1000u).
// Fixed-size W13 plans (hbm_ovf_exp using fixed tm13_o at M=exec_m_cap_w13) MUST set 0x1000u;
// tiered DirectDynMmeSet plans (dyn_moe_exec / dyn_moe_exec_pipe / dyn_moe_ovf_exec using
// tm13_tab[tier]) MUST leave bit 12 clear (0u) so the kernel derives m_plane from tier(cnt_w13).
inline uint32_t dsv41_tp_w13_fixed_m_plane_flag(bool use_tp_w13_tb,
                                                bool fixed_m_template) noexcept {
    return (use_tp_w13_tb && fixed_m_template) ? 0x1000u : 0u;
}

// ============================================================================
// Wave 2A (R1-4): WHT-64 1-Pass MoE W2 Pure-Function SSOT & Fail-Closed Guards
// ============================================================================
inline constexpr uint64_t kDsv41LayerMaskAll40 = (uint64_t(1) << 40) - 1ull;
inline constexpr uint32_t kDsv41SwigluWht64Bit = 13u;   // par_shift & 0x2000 (rot=1)
inline constexpr uint32_t kDsv41SwigluWht32Bit = 14u;   // par_shift & 0x4000 (rot=2, _tp kernels)
inline constexpr uint32_t kDsv41DeqWht64RotBit = 16u;   // k_splits & 0x10000 (rot=1)
inline constexpr uint32_t kDsv41DeqWht64CsBit  = 17u;   // k_splits & 0x20000 (write_cscale)

enum class Wht64Scope : uint8_t {
    Hbm = 0,
    All40 = 1,
};

inline Wht64Scope parse_wht64_scope(std::string_view s) {
    if (s == "hbm") return Wht64Scope::Hbm;
    if (s == "all40") return Wht64Scope::All40;
    throw std::invalid_argument(
        "dsv41: fail-closed: invalid --moe-w2-wht64-scope '" + std::string(s) +
        "' (expected 'hbm' or 'all40')");
}

inline const char* wht64_scope_name(Wht64Scope sc) noexcept {
    return (sc == Wht64Scope::All40) ? "all40" : "hbm";
}

inline std::string_view trim_sv(std::string_view s) noexcept {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
        s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
        s.remove_suffix(1);
    }
    return s;
}

inline int parse_layer_idx40_strict(std::string_view tok) {
    tok = trim_sv(tok);
    if (!tok.empty() && (tok.front() == 'L' || tok.front() == 'l')) tok.remove_prefix(1);
    if (tok.empty()) throw std::invalid_argument("dsv41: empty layer index in 40-layer mask");
    int val = 0;
    for (char c : tok) {
        if (c < '0' || c > '9') {
            throw std::invalid_argument("dsv41: invalid layer index '" + std::string(tok) + "'");
        }
        val = val * 10 + (c - '0');
        if (val >= 40) {
            throw std::invalid_argument("dsv41: layer index out of [0..39]: '" + std::string(tok) + "'");
        }
    }
    return val;
}

// Parses a 40-layer bitmask from "", "none", "all", hex ("0x..."), or CSV/ranges ("0,1,3,37-39" / "L03,L01").
inline uint64_t parse_layer_mask40(std::string_view spec) {
    spec = trim_sv(spec);
    if (spec.empty() || spec == "none" || spec == "NONE") return 0ull;
    if (spec == "all" || spec == "ALL") return kDsv41LayerMaskAll40;
    if (spec.size() >= 2 && spec[0] == '0' && (spec[1] == 'x' || spec[1] == 'X')) {
        std::string_view hex = spec.substr(2);
        if (hex.empty() || hex.size() > 16) {
            throw std::invalid_argument("dsv41: invalid hex 40-layer mask '" + std::string(spec) + "'");
        }
        uint64_t v = 0ull;
        for (char c : hex) {
            uint64_t d = 0ull;
            if (c >= '0' && c <= '9') d = uint64_t(c - '0');
            else if (c >= 'a' && c <= 'f') d = uint64_t(10 + (c - 'a'));
            else if (c >= 'A' && c <= 'F') d = uint64_t(10 + (c - 'A'));
            else throw std::invalid_argument("dsv41: invalid hex char in 40-layer mask '" + std::string(spec) + "'");
            v = (v << 4) | d;
        }
        if ((v & ~kDsv41LayerMaskAll40) != 0ull) {
            throw std::invalid_argument("dsv41: hex 40-layer mask exceeds 40 bits: '" + std::string(spec) + "'");
        }
        return v;
    }
    uint64_t mask = 0ull;
    size_t pos = 0;
    while (pos <= spec.size()) {
        const size_t comma = spec.find(',', pos);
        const std::string_view item = trim_sv(
            (comma == std::string_view::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos));
        if (item.empty()) {
            throw std::invalid_argument("dsv41: empty CSV item in 40-layer mask '" + std::string(spec) + "'");
        }
        const size_t dash = item.find('-');
        if (dash != std::string_view::npos) {
            const int lo = parse_layer_idx40_strict(item.substr(0, dash));
            const int hi = parse_layer_idx40_strict(item.substr(dash + 1));
            if (lo > hi) {
                throw std::invalid_argument("dsv41: reversed range in 40-layer mask '" + std::string(item) + "'");
            }
            for (int l = lo; l <= hi; ++l) mask |= (uint64_t(1) << l);
        } else {
            const int l = parse_layer_idx40_strict(item);
            mask |= (uint64_t(1) << l);
        }
        if (comma == std::string_view::npos) break;
        pos = comma + 1;
    }
    return mask;
}

inline int popcount_mask40(uint64_t mask) noexcept {
    uint64_t m = mask & kDsv41LayerMaskAll40;
    int c = 0;
    while (m != 0ull) {
        m &= (m - 1ull);
        ++c;
    }
    return c;
}

inline std::string format_layer_mask40_hex(uint64_t mask) {
    static constexpr char kHex[] = "0123456789abcdef";
    const uint64_t m = mask & kDsv41LayerMaskAll40;
    std::string out = "0x";
    out.reserve(12);
    for (int nib = 9; nib >= 0; --nib) {
        out.push_back(kHex[(m >> (nib * 4)) & 0xfull]);
    }
    return out;
}

enum class WhtRotBlockSize : uint8_t {
    None = 0,
    Wht64 = 1,
    Wht32 = 2,
};

inline constexpr uint32_t kDsv41DeqWht32RotBit = 18u;  // k_splits & 0x40000 (WHT-32 rot=2)

struct WhtCliSelection {
    bool valid = true;
    WhtRotBlockSize rot = WhtRotBlockSize::None;
    const char* reason = "ok";
};

inline constexpr WhtCliSelection resolve_moe_w2_wht_cli(bool moe_w2_wht64, bool moe_w2_wht32) noexcept {
    if (moe_w2_wht64 && moe_w2_wht32) {
        return {false, WhtRotBlockSize::None,
                "conflicting --moe-w2-wht64 1 and --moe-w2-wht32 1 (mutually exclusive)"};
    }
    if (moe_w2_wht32) return {true, WhtRotBlockSize::Wht32, "wht32"};
    if (moe_w2_wht64) return {true, WhtRotBlockSize::Wht64, "wht64"};
    return {true, WhtRotBlockSize::None, "disabled"};
}

// Pre-fork CLI compatibility guard: explicit --moe-fp8-143 0 cannot be combined with WHT-64/WHT-32.
inline constexpr WhtCliSelection validate_wht_cli_fp8_143_compat(WhtRotBlockSize rot,
                                                                 int moe_fp8_143_cli) noexcept {
    if (rot != WhtRotBlockSize::None && moe_fp8_143_cli == 0) {
        return {false, rot, "moe_w2_wht requires --moe-fp8-143 1 (or auto), incompatible with --moe-fp8-143 0"};
    }
    return {true, rot, "ok"};
}

// Single-SSOT HBM WHT plan-variant split:
//   - all_hbm_wht:   every promoted HBM layer [0..hbmL-1] uses WHT -> primary plan carries WHT, no secondary plan needed.
//   - mixed_hbm_wht: some (not all) promoted HBM layers use WHT -> BOTH non-WHT primary and WHT secondary plans MUST be
//                    built (independent of --moe-w2-hilo 0|1, preventing silent unrotated fallback when w2_hilo=0!).
struct HbmWhtPlanSplit {
    bool any_hbm_wht = false;
    bool all_hbm_wht = false;
    bool mixed_hbm_wht = false;
};

inline constexpr HbmWhtPlanSplit resolve_hbm_wht_plan_split(int hbm_fp8_layers,
                                                            uint64_t layer_wht_mask) noexcept {
    if (hbm_fp8_layers <= 0) return {false, false, false};
    const uint64_t hm = (hbm_fp8_layers >= 40) ? kDsv41LayerMaskAll40 : ((uint64_t(1) << hbm_fp8_layers) - 1ull);
    const uint64_t eff = layer_wht_mask & hm;
    const bool any_w = (eff != 0ull);
    const bool all_w = (eff == hm);
    return {any_w, all_w, any_w && !all_w};
}

inline constexpr bool dsv41_any_wht_sram_layers(int hbm_fp8_layers, uint64_t layer_wht_mask) noexcept {
    if (hbm_fp8_layers >= 40) return false;
    const uint64_t hm = (hbm_fp8_layers <= 0) ? 0ull : ((uint64_t(1) << hbm_fp8_layers) - 1ull);
    const uint64_t sm = kDsv41LayerMaskAll40 & ~hm;
    return (layer_wht_mask & sm) != 0ull;
}

inline constexpr int wht_rot_block_size_int(WhtRotBlockSize rot) noexcept {
    return (rot == WhtRotBlockSize::Wht64) ? 64 : ((rot == WhtRotBlockSize::Wht32) ? 32 : 0);
}

// Fail-closed ABI encoder for SwiGLU activation rotation bits in par_shift[14:13]:
//   rot=None  -> 0x0000
//   rot=Wht64 -> 0x2000 (bit 13)
//   rot=Wht32 -> 0x4000 (bit 14; implemented ONLY in _tp SwiGLU kernels!)
inline uint32_t dsv41_swiglu_wht_par_shift_bits(WhtRotBlockSize rot) {
    switch (rot) {
        case WhtRotBlockSize::None:  return 0u;
        case WhtRotBlockSize::Wht64: return 1u << kDsv41SwigluWht64Bit;
        case WhtRotBlockSize::Wht32: return 1u << kDsv41SwigluWht32Bit;
    }
    throw std::invalid_argument("dsv41: fail-closed: invalid WhtRotBlockSize for SwiGLU par_shift");
}

struct Wht64MaskResult {
    uint64_t mask = 0ull;
    int layer_count = 0;
    bool valid = true;
    WhtRotBlockSize rot = WhtRotBlockSize::None;
    const char* reason = "ok";
};

inline Wht64MaskResult resolve_moe_w2_wht_mask(WhtRotBlockSize rot,
                                               Wht64Scope scope,
                                               int hbm_fp8_layers,
                                               bool use_moe_fp8_143,
                                               int moe_inter_dim,
                                               uint64_t hilo_keep_mask) noexcept {
    if (rot == WhtRotBlockSize::None) {
        return {0ull, 0, true, WhtRotBlockSize::None, "disabled"};
    }
    if (!use_moe_fp8_143) {
        return {0ull, 0, false, rot, "moe_w2_wht requires use_moe_fp8_143=true"};
    }
    if (rot == WhtRotBlockSize::Wht64) {
        if (moe_inter_dim <= 0 || (moe_inter_dim % 64) != 0) {
            return {0ull, 0, false, rot,
                    "moe_w2_wht64 requires moe_inter_dim % 64 == 0 (TP8 F_loc=288 unsupported)"};
        }
    } else if (rot == WhtRotBlockSize::Wht32) {
        if (moe_inter_dim <= 0 || (moe_inter_dim % 32) != 0) {
            return {0ull, 0, false, rot, "moe_w2_wht32 requires moe_inter_dim % 32 == 0"};
        }
    } else {
        return {0ull, 0, false, rot, "unknown WhtRotBlockSize"};
    }
    uint64_t base = 0ull;
    if (scope == Wht64Scope::All40) {
        base = kDsv41LayerMaskAll40;
    } else {
        const int clamped = std::clamp(hbm_fp8_layers, 0, 40);
        base = (clamped >= 40) ? kDsv41LayerMaskAll40
                               : ((clamped <= 0) ? 0ull : ((uint64_t(1) << clamped) - 1ull));
    }
    const uint64_t eff = base & ~(hilo_keep_mask & kDsv41LayerMaskAll40);
    return {eff, popcount_mask40(eff), true, rot, "ok"};
}

inline Wht64MaskResult resolve_moe_w2_wht64_mask(bool enabled,
                                                 Wht64Scope scope,
                                                 int hbm_fp8_layers,
                                                 bool use_moe_fp8_143,
                                                 int moe_inter_dim,
                                                 uint64_t hilo_keep_mask) noexcept {
    return resolve_moe_w2_wht_mask(enabled ? WhtRotBlockSize::Wht64 : WhtRotBlockSize::None,
                                   scope, hbm_fp8_layers, use_moe_fp8_143, moe_inter_dim, hilo_keep_mask);
}

// Fail-closed G2-BUG-38 symmetry guard: Prefill and Decode MUST share the exact same WHT rotation mode & 40-layer mask.
inline void validate_wht_pf_dec_symmetry(WhtRotBlockSize pf_rot,
                                         uint64_t pf_wht_mask,
                                         WhtRotBlockSize dec_rot,
                                         uint64_t dec_wht_mask) {
    const uint64_t pf = pf_wht_mask & kDsv41LayerMaskAll40;
    const uint64_t dec = dec_wht_mask & kDsv41LayerMaskAll40;
    if (pf_rot != dec_rot || pf != dec) {
        throw std::logic_error(
            "dsv41: fail-closed (G2-BUG-38): Prefill/Decode WHT asymmetry detected (pf_rot=" +
            std::to_string(wht_rot_block_size_int(pf_rot)) + ",pf=" + format_layer_mask40_hex(pf) +
            " != dec_rot=" + std::to_string(wht_rot_block_size_int(dec_rot)) + ",dec=" +
            format_layer_mask40_hex(dec) + ")");
    }
}

inline void validate_wht64_pf_dec_symmetry(uint64_t pf_wht64_mask, uint64_t dec_wht64_mask) {
    const WhtRotBlockSize r = ((pf_wht64_mask | dec_wht64_mask) & kDsv41LayerMaskAll40) != 0ull
                                  ? WhtRotBlockSize::Wht64
                                  : WhtRotBlockSize::None;
    validate_wht_pf_dec_symmetry(r, pf_wht64_mask, r, dec_wht64_mask);
}

inline bool dsv41_layer_uses_wht64(uint64_t layer_wht64_mask, int layer_l) noexcept {
    if (layer_l < 0 || layer_l >= 40) return false;
    return ((layer_wht64_mask >> layer_l) & 1ull) != 0ull;
}

inline bool dsv41_layer_uses_w2_hilo(bool use_moe_w2_hilo,
                                     bool pf_w2_1pass,
                                     uint64_t layer_wht64_mask,
                                     int layer_l,
                                     bool is_prefill) noexcept {
    if (dsv41_layer_uses_wht64(layer_wht64_mask, layer_l)) return false;
    return use_moe_w2_hilo && !(is_prefill && pf_w2_1pass);
}

// Fail-closed ABI guard for dsv41_mxfp4_deq_f8_143_gaudi2 k_splits packing (WHT-64 + reserved WHT-32 rot=2):
// bit 17 (write_cscale) is strictly forbidden when slot_idx >= 0, rot == None, or ks != 1
// (otherwise tensor 3 is i32 exp_list instead of bf16 w2_c_scale!).
inline uint32_t dsv41_mxfp4_deq_wht_ksplits(uint32_t ks,
                                            WhtRotBlockSize rot,
                                            bool write_cscale,
                                            int32_t slot_idx) {
    if (ks == 0u || ks > 0xffffu) {
        throw std::invalid_argument("dsv41: invalid mxfp4_deq_f8_143 ks=" + std::to_string(ks));
    }
    if (rot != WhtRotBlockSize::None && rot != WhtRotBlockSize::Wht64 && rot != WhtRotBlockSize::Wht32) {
        throw std::invalid_argument("dsv41: invalid WhtRotBlockSize");
    }
    const bool has_rot = (rot != WhtRotBlockSize::None);
    if (write_cscale && (!has_rot || slot_idx >= 0 || ks != 1u)) {
        throw std::logic_error(
            "dsv41: fail-closed: mxfp4_deq_f8_143 bit 17 (wht_write_cscale) forbidden when "
            "slot_idx>=0, rot==None, or ks!=1");
    }
    const uint32_t rot_bits = (rot == WhtRotBlockSize::Wht64)
                                  ? (1u << kDsv41DeqWht64RotBit)
                                  : ((rot == WhtRotBlockSize::Wht32) ? (1u << kDsv41DeqWht32RotBit) : 0u);
    return (ks & 0xffffu) | rot_bits | (write_cscale ? (1u << kDsv41DeqWht64CsBit) : 0u);
}

inline uint32_t dsv41_mxfp4_deq_wht64_ksplits(uint32_t ks,
                                              bool wht64_rot,
                                              bool write_cscale,
                                              int32_t slot_idx) {
    return dsv41_mxfp4_deq_wht_ksplits(
        ks, wht64_rot ? WhtRotBlockSize::Wht64 : WhtRotBlockSize::None, write_cscale, slot_idx);
}

// ============================================================================
// Wave 2A (R1-5): Dense 40-Layer Symmetric HiLo Mask SSOT & G2-BUG-38 Guard
// ============================================================================
// Bit layout matches --pf-hilo-mask:
//   bit 0 (1):  engram.wkv
//   bit 1 (2):  wqkv (attn.wq_a + attn.wkv)
//   bit 2 (4):  wq_b (+ idx.wq_b)
//   bit 3 (8):  wo_a
//   bit 4 (16): wo_b
//   bit 5 (32): shared.w13 (shared.w2 stays BF16 per G2-BUG-16)
inline constexpr uint8_t kDenseHiloBitEng  = 1u << 0;
inline constexpr uint8_t kDenseHiloBitWqkv = 1u << 1;
inline constexpr uint8_t kDenseHiloBitWqb  = 1u << 2;
inline constexpr uint8_t kDenseHiloBitWoa  = 1u << 3;
inline constexpr uint8_t kDenseHiloBitWob  = 1u << 4;
inline constexpr uint8_t kDenseHiloBitSh13 = 1u << 5;

inline uint8_t parse_dense_hilo_op_bit(std::string_view op) {
    op = trim_sv(op);
    if (op == "eng" || op == "engram") return kDenseHiloBitEng;
    if (op == "wqkv" || op == "qkv")   return kDenseHiloBitWqkv;
    if (op == "wqb" || op == "wq_b")   return kDenseHiloBitWqb;
    if (op == "woa" || op == "wo_a")   return kDenseHiloBitWoa;
    if (op == "wob" || op == "wo_b")   return kDenseHiloBitWob;
    if (op == "sh" || op == "sh13" || op == "shared") return kDenseHiloBitSh13;
    throw std::invalid_argument(
        "dsv41: fail-closed: unknown op '" + std::string(op) +
        "' in --dense-hilo-layers (expected eng|wqkv|wqb|woa|wob|sh13)");
}

// Resolves per-layer 6-bit HiLo masks from global base_mask (0..63) + optional semicolon-separated
// per-op overrides like "wqkv=2,8,14;woa=39;sh13=36,37" (each named op becomes 1-pass on all
// unlisted layers and HiLo ONLY on the listed layers).
inline std::array<uint8_t, 40> resolve_dense_layer_hilo_masks(int base_mask,
                                                              std::string_view overrides_spec) {
    if (base_mask < 0 || base_mask > 63) {
        throw std::invalid_argument("dsv41: invalid dense base hilo mask " + std::to_string(base_mask));
    }
    std::array<uint8_t, 40> out{};
    out.fill(static_cast<uint8_t>(base_mask & 63));
    overrides_spec = trim_sv(overrides_spec);
    if (overrides_spec.empty()) return out;

    size_t pos = 0;
    while (pos <= overrides_spec.size()) {
        const size_t semi = overrides_spec.find(';', pos);
        const std::string_view clause = trim_sv(
            (semi == std::string_view::npos) ? overrides_spec.substr(pos) : overrides_spec.substr(pos, semi - pos));
        if (!clause.empty()) {
            const size_t eq = clause.find('=');
            if (eq == std::string_view::npos) {
                throw std::invalid_argument(
                    "dsv41: invalid --dense-hilo-layers clause '" + std::string(clause) + "' (expected op=layers)");
            }
            const uint8_t bit = parse_dense_hilo_op_bit(clause.substr(0, eq));
            const uint64_t lmask = parse_layer_mask40(clause.substr(eq + 1));
            for (int l = 0; l < 40; ++l) {
                if (((lmask >> l) & 1ull) != 0ull) out[size_t(l)] |= bit;
                else                               out[size_t(l)] &= static_cast<uint8_t>(~bit);
            }
        }
        if (semi == std::string_view::npos) break;
        pos = semi + 1;
    }
    return out;
}

inline void validate_dense_pf_dec_symmetry(const std::array<uint8_t, 40>& pf_masks,
                                           const std::array<uint8_t, 40>& dec_masks) {
    for (int l = 0; l < 40; ++l) {
        const unsigned p = static_cast<unsigned>(pf_masks[size_t(l)] & 63u);
        const unsigned d = static_cast<unsigned>(dec_masks[size_t(l)] & 63u);
        if (p != d) {
            char phex[16], dhex[16];
            std::snprintf(phex, sizeof(phex), "0x%02x", p);
            std::snprintf(dhex, sizeof(dhex), "0x%02x", d);
            throw std::logic_error(
                "dsv41: fail-closed (G2-BUG-38): Prefill/Decode Dense HiLo asymmetry at layer " +
                std::to_string(l) + " (pf=" + std::string(phex) +
                " != dec=" + std::string(dhex) + ")");
        }
    }
}

// Fail-closed WHT-64 / WHT-32 flat prefill & kernel-support runtime topology guard:
//   - WHT-64 (rot=1): supported on 4c SRAM (e_loc in [96..128] or TP4-MoE) and 8c HBM EP8 (e_loc in [48..64]).
//   - WHT-32 (rot=2): implemented ONLY in _tp plane-split SwiGLU kernels (dsv41_moe_mme_swiglu_f8_tp_gaudi2 &
//     dsv41_moe_swiglu_flat_f8_tp_gaudi2), which are loaded ONLY when use_tp_w13_tb=true (8c DP2xTP4 TP8-MoE,
//     F_loc=288). Non-_tp interleaved kernels (EP4, EP8, 4c TP4-MoE) ignore par_shift bit 14 and MUST fail closed!
struct Wht64RuntimeSupportResult {
    bool valid = false;
    std::string reason;
};

inline Wht64RuntimeSupportResult validate_wht_flat_prefill_support(WhtRotBlockSize rot,
                                                                   bool wht_active,
                                                                   bool use_pf_paged_moe,
                                                                   bool use_hbm_fp8_moe,
                                                                   bool use_sram_fp8_moe,
                                                                   bool use_tp4_moe,
                                                                   bool use_tp8_moe,
                                                                   bool use_tp_w13_tb,
                                                                   int e_loc,
                                                                   bool any_wht_sram = false) {
    if (!wht_active || rot == WhtRotBlockSize::None) return {true, {}};
    if (rot == WhtRotBlockSize::Wht64) {
        if (!use_pf_paged_moe) {
            return {false, "moe_w2_wht64 requires flat paged prefill MoE (use_pf_paged_moe=1)"};
        }
        if (any_wht_sram && !use_sram_fp8_moe) {
            return {false, "moe_w2_wht64 scope=all40 sets WHT bits on unpromoted layers [hbmL..39], "
                           "but use_sram_fp8_moe=0 (use --moe-w2-wht64-scope hbm or promote all 40 layers)"};
        }
        const bool sram_flat_ok = !use_hbm_fp8_moe && use_sram_fp8_moe &&
                                  (use_tp4_moe || (e_loc >= 96 && e_loc <= 128));
        const bool hbm_flat_ok = use_hbm_fp8_moe && !use_tp8_moe && (e_loc >= 48 && e_loc <= 64);
        if (!sram_flat_ok && !hbm_flat_ok) {
            return {false, "moe_w2_wht64 requires supported flat prefill MoE topology (4c SRAM e_loc in [96..128]/TP4-MoE "
                           "or 8c HBM EP8 e_loc in [48..64], got hbm=" + std::to_string(use_hbm_fp8_moe ? 1 : 0) +
                           " sram=" + std::to_string(use_sram_fp8_moe ? 1 : 0) + " e_loc=" + std::to_string(e_loc) + ")"};
        }
        return {true, {}};
    }
    if (rot == WhtRotBlockSize::Wht32) {
        if (!use_pf_paged_moe) {
            return {false, "moe_w2_wht32 requires flat paged prefill MoE (use_pf_paged_moe=1)"};
        }
        if (!use_tp_w13_tb) {
            return {false, "moe_w2_wht32 (rot=2) requires _tp SwiGLU kernels (use_tp_w13_tb=1 / 8c DP2xTP4 TP8-MoE; "
                           "non-_tp interleaved kernels for EP4/EP8/TP4-MoE do not implement rot=2 — use --moe-w2-wht64 1 instead)"};
        }
        if (!use_hbm_fp8_moe || !use_tp8_moe) {
            return {false, "moe_w2_wht32 requires 8c DP2xTP4 HBM TP8-MoE topology (got hbm=" +
                           std::to_string(use_hbm_fp8_moe ? 1 : 0) + " tp8=" + std::to_string(use_tp8_moe ? 1 : 0) +
                           " tp4=" + std::to_string(use_tp4_moe ? 1 : 0) + " e_loc=" + std::to_string(e_loc) + ")"};
        }
        if (any_wht_sram) {
            return {false, "moe_w2_wht32 requires all WHT-32 layers to be HBM FP8 promoted "
                           "(got unpromoted layers [hbmL..39] in WHT mask; use --moe-w2-wht64-scope hbm)"};
        }
        return {true, {}};
    }
    return {false, "moe_w2_wht: unknown WhtRotBlockSize"};
}

inline Wht64RuntimeSupportResult validate_wht64_flat_prefill_support(bool wht64_active,
                                                                     bool use_pf_paged_moe,
                                                                     bool use_hbm_fp8_moe,
                                                                     bool use_sram_fp8_moe,
                                                                     bool use_tp4_moe,
                                                                     bool use_tp8_moe,
                                                                     int e_loc) {
    return validate_wht_flat_prefill_support(
        wht64_active ? WhtRotBlockSize::Wht64 : WhtRotBlockSize::None,
        wht64_active, use_pf_paged_moe, use_hbm_fp8_moe, use_sram_fp8_moe,
        use_tp4_moe, use_tp8_moe, use_tp8_moe, e_loc);
}

// Single-source-of-truth control-plane predicates for 8c DP8xEP8 Decode DB-folding & Prefill Engram variants:
//   1) 8c DP8xEP8 DB-folded shared_up_g_db / shared_dn_db bakes l=db(0,1) -> forbidden whenever sh13 varies across layers.
//   2) 8c DP8xEP8 DB-folded verify_hc_ffn_db (ep8_hc_sh13) must stay 100% in lockstep with dp_ep8_p9c_opt (!sym_dense_varies).
//   3) Prefill Engram only executes on L1 & L14; check those two layers directly (never rely solely on L0 bit 0!).
inline bool dsv41_dp_ep8_shared_db_allowed(bool use_sym_dense_hilo, uint8_t dense_hilo_var_bits) noexcept {
    return !(use_sym_dense_hilo && ((dense_hilo_var_bits & kDenseHiloBitSh13) != 0u));
}

inline bool dsv41_dp_ep8_hc_sh13_db_allowed(bool use_sym_dense_hilo, uint8_t dense_hilo_var_bits) noexcept {
    return !(use_sym_dense_hilo && (dense_hilo_var_bits != 0u));
}

inline bool dsv41_engram_pf_hilo_variant_needed(const std::array<uint8_t, 40>& masks,
                                                bool pf_eng_hilo_l0,
                                                bool want_hilo) noexcept {
    if (want_hilo == pf_eng_hilo_l0) return false;
    const bool l1_h = (masks[1] & kDenseHiloBitEng) != 0u;
    const bool l14_h = (masks[14] & kDenseHiloBitEng) != 0u;
    return (l1_h == want_hilo) || (l14_h == want_hilo);
}

inline std::string summarize_dense_layer_hilo_masks(const std::array<uint8_t, 40>& masks) {
    static const char* kNames[6] = {"eng", "wqkv", "wqb", "woa", "wob", "sh13"};
    std::string out;
    for (int b = 0; b < 6; ++b) {
        int cnt = 0;
        for (int l = 0; l < 40; ++l) {
            if (((masks[size_t(l)] >> b) & 1u) != 0u) ++cnt;
        }
        if (b > 0) out += ",";
        out += kNames[b];
        out += "=";
        out += std::to_string(cnt);
        out += "/40";
    }
    return out;
}

}  // namespace g2m
