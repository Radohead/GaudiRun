// DeepSeek-V4.1-Flash Layer-3 control laws & geometry-specific policies.
// Split from phase4a_control_laws.hpp during Stage M0 S2 refactoring; includes L2 serving_control_laws.hpp.
#pragma once

#include "g2m/compact_kv_codec.hpp"
#include "g2m/kv_pages.hpp"
#include "g2m/scal_ring.hpp"
#include "g2m/serving_control_laws.hpp"
#include "g2m/sync_audit.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace g2m {

// Phase 4A W2: Validate per-slot Decode hot-row capacity R_dec (0 -> default 4096).
// Enforces R_dec >= 1024 and power-of-2; throws std::invalid_argument on invalid overrides.
inline int validate_host_kv_hbm_rows(int requested, int default_rows = 4096) {
    const int r = (requested == 0) ? default_rows : requested;
    if (r < 1024 || (r & (r - 1)) != 0) {
        throw std::invalid_argument(
            "dsv41: host_kv_hbm_rows must be >= 1024 and a power of 2 (got " + std::to_string(requested) + ")");
    }
    return r;
}

// Strict CLI parser for --host-kv-hbm-rows: rejects empty, non-decimal, signed, whitespace, trailing garbage,
// 0, overflow, <1024, or non-power-of-2 values BEFORE forking worker processes.
inline int parse_host_kv_hbm_rows_cli(const char* arg) {
    if (!arg || *arg == '\0') {
        throw std::invalid_argument("dsv41: --host-kv-hbm-rows requires a positive power-of-2 integer >= 1024");
    }
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(arg); *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            throw std::invalid_argument(
                std::string("dsv41: invalid --host-kv-hbm-rows '") + arg +
                "' (must be a pure base-10 power-of-2 integer >= 1024)");
        }
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(arg, &end, 10);
    if (errno == ERANGE || end == arg || (end && *end != '\0') || v == 0ull || v > (1ull << 20)) {
        throw std::invalid_argument(
            std::string("dsv41: invalid --host-kv-hbm-rows '") + arg +
            "' (must be a power-of-2 integer in [1024, 1048576])");
    }
    return validate_host_kv_hbm_rows(static_cast<int>(v));
}

// Phase 4A W5a (ICD-2): Constant-T verify token cap & folded K_ver helpers.
// Note: g2m_server passes cfg.max_slots = slots_per_rank + 1 (dummy slot), so:
//   - slots_per_rank <= 16 (max_slots <= 16, or server N=17): <= 96 tokens (B<=16, K=6)
//   - slots_per_rank <= 32 (max_slots <= 33): 96 tokens (FB96: B=32, K=3 -> 32*3 = 96)
//   - slots_per_rank <= 64 (max_slots > 33, W5b): 128 tokens (FB128: B=64, K=2 -> 64*2 = 128)
inline constexpr int cap_verify_tokens(int n_slots) noexcept {
    if (n_slots <= 1) return 6;
    if (n_slots <= 16) return n_slots * 6;
    if (n_slots <= 33) return 96;
    return 128;
}

// Maximum token count covered by TP4 AllGather+FP32 reduction buffers (sc_.attn_out & sc_.y_moe_ag).
// Strictly bounded by max(96, cap_verify_tokens(n_slots)) so max_slots<=33 (S<=96) NEVER overflows o_ymag/o_ao
// on dynamic prefill tails T in [97..128], while max_slots>33 (S=128) covers FB128 (T=128) with +0 B extra HBM.
inline constexpr int tp4_ag_max_tokens(int n_slots) noexcept {
    const int cap = cap_verify_tokens(n_slots);
    return (cap > 96) ? cap : 96;
}

// Phase 4A W5b §0 #8 + Phase 4B W1.3 (#2A): layer eligibility for verify_pre_r2_db / verify_pre_r1_db folding.
// Covers L3..L36 (strictly excludes L37..39 h_mean4, KV sources L2/8/14/20, Engram L14, and any index-source layer):
//   - cb == 3 (is_index_src true for L2,8,14,20,24,28,32,36): exact 27 layers
//   - cb <  3 (is_index_src false for non-DFly2):             exact 31 layers (L3..36 minus {8,14,20})
inline constexpr bool verify_pre_db_layer_eligible(int layer, int kv_src_slot, bool is_index_src) noexcept {
    return (layer >= 3) && (layer <= 36) && (layer != 14) && (kv_src_slot < 0) && !is_index_src;
}

// Phase 4B W1.3 (#2A): Safe short-context cb=0 (<=116) / cb=1 (<=240) admission for B_local in {2,4,8,16} under
// host_offload. B_local > 16 (FB96/FB128) is PERMANENTLY locked to cb=3; cb=2 stays on cb=3; requires all active
// slots identity-resident across s=0..3 and enforces <= 78.0 MiB zero-eviction guard (reuses cb=3/cb=1 when tight).
// Note: callers MUST pass rank-symmetric `kv_trace_.enabled()` (NEVER rank-0-only `kv_file_open()`)
// so all TP4 ranks select the exact same `cb` and maintain lockstep `code_pool` state.
inline constexpr int select_dp_host_offload_cb(int B_local, int raw_cb, bool all_identity_resident,
                                               bool kv_trace_enabled, const bool ctx_built[4],
                                               uint64_t code_pool_used, uint64_t ctx_need_short,
                                               uint64_t target_bytes = (78ull << 20)) noexcept {
    if (B_local > 16) return 3;
    if (B_local < 2) return raw_cb;
    if (raw_cb >= 2 || !all_identity_resident || kv_trace_enabled) return 3;
    if (ctx_built[raw_cb]) return raw_cb;
    if (code_pool_used + ctx_need_short <= target_bytes) return raw_cb;
    if (raw_cb == 0 && ctx_built[1]) return 1;
    return 3;
}

// cl5_f2_any_rank_degraded() and k_fold_for_batch() hoisted to Layer-2 g2m/serving_control_laws.hpp

// Post-9 Stage P10-B2: Fail-closed physical Constant-T verify bucket selector for dynamic K_phys in {1,2,3,4,6}.
// Reuses existing compiled dspark_dp_ buckets (B_plan in {2,4,8,16} -> T_plan in {12,24,48,96}; +0 B extra HBM &
// +0 B extra verify-bucket code_pool!) via KV-ABI v2 slot_fold SRF tags on cb=3 + commit_plan.
inline int select_verify_plan_batch(int B_local, int k_ver) {
    if (k_ver != 1 && k_ver != 2 && k_ver != 3 && k_ver != 4 && k_ver != 6) {
        throw std::invalid_argument("dsv41: unsupported dynamic k_ver=" + std::to_string(k_ver) +
                                    " (supported: {1,2,3,4,6})");
    }
    if (B_local == 1) {
        if (k_ver != 6) {
            throw std::invalid_argument("dsv41: B_local=1 DP verify supports k_ver=6 only (got " +
                                        std::to_string(k_ver) + ")");
        }
        return 1;
    }
    if (B_local == 64) {
        if (k_ver != 2) {
            throw std::invalid_argument("dsv41: B_local=64 FB128 supports k_ver=2 only (got " +
                                        std::to_string(k_ver) + ")");
        }
        return 64;
    }
    if (B_local == 24 && k_ver == 4) {
        throw std::invalid_argument("dsv41: (B_local=24, k_ver=4) is blocked (NO-GO: LM_rows=96>80, +4.06 ms regression)");
    }
    if (B_local != 2 && B_local != 4 && B_local != 6 && B_local != 8 &&
        B_local != 12 && B_local != 16 && B_local != 20 && B_local != 24 &&
        B_local != 32 && B_local != 48) {
        throw std::invalid_argument("dsv41: unsupported B_local=" + std::to_string(B_local) +
                                    " for select_verify_plan_batch");
    }
    const int t_act = B_local * k_ver;
    if (t_act <= 12) return 2;
    if (t_act <= 24) return 4;
    if (t_act <= 48) return 8;
    if (t_act <= 96) return 16;
    throw std::invalid_argument("dsv41: (B_local=" + std::to_string(B_local) + ", k_ver=" + std::to_string(k_ver) +
                                ") exceeds T_plan=96 cap");
}

// dp_mme_idx_k_index() hoisted to Layer-2 g2m/serving_control_laws.hpp

inline constexpr uint32_t pack_slot_fold(int k_ver, int slot_base = 0, int t0 = 0) noexcept {
    return (uint32_t(k_ver) & 0xffu) | ((uint32_t(slot_base) & 0xffu) << 8) | ((uint32_t(t0) & 0xffffu) << 16);
}


// BorrowAndParkPolicy hoisted to Layer-2 g2m/serving_control_laws.hpp


// ============================================================================
// Phase 5 Wave 1.1a: Single source of truth for SP4 / prefill Indexer scratch-cap
// ============================================================================
inline constexpr uint64_t calc_kv_max_cmp_r1(int max_seq_len) noexcept {
    const uint64_t raw = (max_seq_len > 0) ? ((uint64_t(max_seq_len) + 4ull + 4095ull) & ~4095ull) : 4096ull;
    return (raw > 4096ull) ? raw : 4096ull;
}

inline constexpr uint64_t calc_kv_max_cmp_r2(int max_seq_len) noexcept {
    const uint64_t raw = (max_seq_len > 0) ? ((uint64_t((max_seq_len + 1) / 2) + 4ull + 4095ull) & ~4095ull) : 4096ull;
    return (raw > 4096ull) ? raw : 4096ull;
}

inline constexpr uint64_t calc_kv_bmax_stride(uint64_t max_cmp_rows) noexcept {
    return (((max_cmp_rows + 7ull) >> 3) + 63ull) & ~63ull;
}

// Aligns init_scratch() and build_pf_bucket() strictly:
//   max_seq_len <= 65532 -> max_cmp_r1 <= 65536 -> idx_stream_cap = false
//   max_seq_len >= 65536 -> max_cmp_r1 >= 69632 -> idx_stream_cap = use_pf_stream_idx
inline constexpr bool calc_idx_stream_cap(bool use_pf_stream_idx, uint64_t max_cmp_r1) noexcept {
    return use_pf_stream_idx && (max_cmp_r1 > 65536ull);
}

struct PrefillIdxStrideChoice {
    bool idx_stream_cap = false;
    uint32_t isc_stride = 0;
    uint32_t bmax_stride = 0;
};

inline constexpr PrefillIdxStrideChoice calc_prefill_idx_strides(
    bool idx_stream_cap, bool is_big_sp4, uint32_t sc_isc_stride, uint32_t sc_bmax_stride, int kv_max_cmp_r2) noexcept {
    const uint64_t r2 = (kv_max_cmp_r2 > 4096) ? uint64_t(kv_max_cmp_r2) : 4096ull;
    const uint32_t isc = idx_stream_cap ? sc_isc_stride : (is_big_sp4 ? uint32_t(r2) : sc_isc_stride);
    const uint32_t bmax = idx_stream_cap ? sc_bmax_stride
                                         : (is_big_sp4 ? uint32_t(calc_kv_bmax_stride(r2)) : sc_bmax_stride);
    return {idx_stream_cap, isc, bmax};
}

// ============================================================================
// Phase 4A W2 follow-up: --max-prefill HBM clamp (pure, deterministic, 0 new env vars)
// ============================================================================
// Non-SP4 prefill chunk cap is bounded by kWinCap (256). DSV4.1 SP4 macro prefill auto-scales to
// pf_macro_T=2048/rank independently (see Dsv41Engine ctor), so values > 256 only inflate
// init_scratch_impl() T/TG buffers and squeeze R_dec / hbmL.
struct Dsv41MaxPrefillNorm {
    int effective = 256;
    bool clamped_high = false;
    bool clamped_low = false;
};
inline constexpr int kDsv41MinPrefillTokens = 2;
inline constexpr int kDsv41MaxPrefillTokens = 256;  // kWinCap; SP4 macro_T auto-scales to 2048/rank independently

inline constexpr Dsv41MaxPrefillNorm normalize_dsv41_max_prefill_tokens(int requested) noexcept {
    if (requested < kDsv41MinPrefillTokens) {
        return {kDsv41MinPrefillTokens, false, true};
    }
    if (requested > kDsv41MaxPrefillTokens) {
        return {kDsv41MaxPrefillTokens, true, false};
    }
    return {requested, false, false};
}

// ============================================================================
// Phase 5 Wave 1.2 + Wave 4A: AdaptiveHbmBudgetSolver (pure, deterministic, 0 new env vars)
// ============================================================================
inline constexpr int kRDecLadder[7] = {4096, 16384, 32768, 65536, 131072, 262144, 524288};
inline constexpr int kRDecLadderBaseCount = 4;
inline constexpr double kRDecSurplusFloorGib = 3.0;

struct AdaptiveHbmBudgetInput {
    uint64_t total_bytes = 0;
    uint64_t free_bytes_pre_kv = 0;
    uint64_t allocated_fixed_bytes = 0;
    uint64_t future_fixed_bytes = 0;
    uint64_t scratch_bytes_unpaged = 0;
    uint64_t scratch_bytes_paged = 0;
    uint64_t mxfp4_layer_bytes = 0;
    uint64_t fp8_layer_bytes = 0;

    int world_size = 4;
    int max_seq_len = 131072;
    int max_slots = 17;
    bool use_hbm_fp8_moe = false;
    bool use_sram_fp8_moe = true;
    bool compact_cmp = true;
    bool compact_idx = true;
    bool index_mirror = true;
    bool compact_win = false;
    bool pf_stream_idx = true;
    bool dfly2_enabled = false;

    // Explicit overrides (-1 / 0 = auto):
    int explicit_host_offload = -1;      // -1 auto, 0 off, 1 on
    int explicit_kv_paged = -1;          // -1 auto, 0 off, 1 on
    int explicit_host_kv_hbm_rows = 0;   //  0 auto, >0 explicit pow2 >= 1024
    int explicit_hbm_fp8_layers = -1;    // -1 auto, >=0 explicit [0..40]

    // Wave 0 empirically calibrated constants:
    static constexpr int kDefaultHFloorHard = 3;
    static constexpr int kDefaultHFloorRec  = 4;
    static constexpr int kDefaultRDecCap    = 65536;
    static constexpr uint64_t kDefaultHbmFreeFloor  = 1536ull << 20;  // 1.50 GiB D2 hard floor
    static constexpr uint64_t kDefaultPoolFreeFloor = 1568ull << 20;  // 1.53125 GiB paged pool floor
    static constexpr uint64_t kDefaultSysReserve    = 512ull << 20;   // 512 MiB driver/SCAL reserve
    static constexpr int kHealthyPoolFramesFloor    = 3072;           // Preserves 1M C64 ~3539 frames vs h3 R64K 2112

    int h_floor_hard = kDefaultHFloorHard;
    int h_floor_rec  = kDefaultHFloorRec;
    int r_dec_cap    = kDefaultRDecCap;
    uint64_t hbm_free_floor  = kDefaultHbmFreeFloor;
    uint64_t pool_free_floor = kDefaultPoolFreeFloor;
    uint64_t sys_reserve     = kDefaultSysReserve;

    // Wave 4A 120K-512K HBM surplus cure: when post-Step-2b free HBM >= rdec_surplus_floor_gib (3.0 GiB),
    // promote R_dec along kRDecLadder up to r_dec_surplus_cap (524288) and unbind stream_idx_mirror while
    // preserving host_offload=1, kv_paged=1 (Route 1C active!), and the 3.0 GiB free HBM guard.
    bool enable_rdec_surplus = true;
    double rdec_surplus_floor_gib = kRDecSurplusFloorGib;
    int r_dec_surplus_cap = 524288;
};

struct AdaptiveHbmBudgetDecision {
    bool host_offload = false;
    bool kv_paged = false;
    bool stream_idx_mirror = false;
    int host_kv_hbm_rows = 0;     // 0 when !host_offload, else R_dec pow2 >= 1024
    int hbm_fp8_layers = 0;       // [0..40]
    int est_pool_frames = 0;      // 0 when !kv_paged
    uint64_t est_kv_fixed_bytes = 0;
    uint64_t est_kv_total_bytes = 0;
    uint64_t est_scratch_bytes = 0;
    uint64_t est_free_bytes = 0;
    uint64_t driver_used_bytes = 0;
    bool rdec_surplus_applied = false;
    bool stream_mir_unbound = false;
    std::string reason;
};

inline AdaptiveHbmBudgetDecision solve_adaptive_hbm_budget(const AdaptiveHbmBudgetInput& in) {
    auto align256 = [](uint64_t x) -> uint64_t { return (x + 255ull) & ~255ull; };

    if (in.explicit_host_kv_hbm_rows != 0) {
        (void)validate_host_kv_hbm_rows(in.explicit_host_kv_hbm_rows);
    }
    if (in.explicit_host_offload == 0 && in.explicit_host_kv_hbm_rows > 0) {
        throw std::invalid_argument(
            "dsv41: conflicting explicit G2M_HOST_KV_OFFLOAD=0 and --host-kv-hbm-rows=" +
            std::to_string(in.explicit_host_kv_hbm_rows));
    }
    const bool explicit_req_offload =
        (in.explicit_host_offload == 1) || (in.explicit_kv_paged == 1) || (in.explicit_host_kv_hbm_rows > 0);
    if (explicit_req_offload && in.dfly2_enabled) {
        throw std::runtime_error("dsv41: D4 fail-closed: DFly2 is incompatible with host_kv_offload");
    }
    if (explicit_req_offload && !in.compact_cmp) {
        throw std::invalid_argument("dsv41: host_kv_offload requires compact_cmp");
    }
    if (in.explicit_kv_paged == 1) {
        if (!in.compact_idx || !in.compact_cmp || in.dfly2_enabled || in.explicit_host_offload == 0) {
            throw std::invalid_argument("dsv41: --kv-paged 1 requires compact_idx_k and host_kv_offload");
        }
    }

    const int S = (in.max_slots > 1) ? in.max_slots : 1;
    const int max_cmp_r1 = int(calc_kv_max_cmp_r1(in.max_seq_len));
    const uint64_t delta_1l = (in.fp8_layer_bytes > in.mxfp4_layer_bytes)
                                  ? (in.fp8_layer_bytes - in.mxfp4_layer_bytes)
                                  : 1ull;
    const uint64_t driver_used = (in.total_bytes > in.free_bytes_pre_kv + in.allocated_fixed_bytes)
                                     ? (in.total_bytes - in.free_bytes_pre_kv - in.allocated_fixed_bytes)
                                     : 0ull;
    const uint64_t sys_guard_margin = (in.sys_reserve > driver_used) ? (in.sys_reserve - driver_used) : 0ull;
    const uint64_t eff_nonpaged_floor = in.hbm_free_floor + sys_guard_margin;
    const uint64_t pt_bytes = 4ull * align256(uint64_t(S) * uint64_t(KvGeometry::kMaxPages) * sizeof(int32_t));

    // Pinned hbmL dimension:
    int h_pinned = -1;
    if (in.use_hbm_fp8_moe) {
        h_pinned = 40;
    } else if (!in.use_sram_fp8_moe) {
        h_pinned = 0;
    } else if (in.explicit_hbm_fp8_layers >= 0) {
        h_pinned = std::clamp(in.explicit_hbm_fp8_layers, 0, 40);
    }

    // Effective offload pinning:
    bool offload_auto = false;
    bool offload_pinned_val = false;
    if (!in.compact_cmp || in.dfly2_enabled) {
        offload_pinned_val = false;
    } else if (in.explicit_host_offload == 0) {
        offload_pinned_val = false;
    } else if (in.explicit_host_offload == 1 || in.explicit_kv_paged == 1 || in.explicit_host_kv_hbm_rows > 0) {
        offload_pinned_val = true;
    } else {
        offload_auto = true;
    }

    auto ep_bytes_for = [&](int h) -> uint64_t {
        if (in.use_hbm_fp8_moe) return 40ull * in.fp8_layer_bytes + in.future_fixed_bytes;
        return 40ull * in.mxfp4_layer_bytes + uint64_t(std::max(0, h)) * delta_1l + in.future_fixed_bytes;
    };

    auto stream_mir_for = [&](bool paged) -> bool {
        if (!in.index_mirror || !in.pf_stream_idx) return false;
        if (in.max_seq_len > 525312) return true;
        if (in.max_seq_len >= 131072 && (in.max_slots > 1 || paged)) return true;
        return false;
    };

    struct EvalResult {
        bool fits_floor = false;
        bool fits_hard = false;
        bool stream_mir = false;
        int frames = 0;
        uint64_t scr_b = 0;
        uint64_t kv_fix_b = 0;
        uint64_t kv_tot_b = 0;
        uint64_t free_post = 0;
    };

    const uint64_t surplus_floor_bytes =
        (in.rdec_surplus_floor_gib > 0.0)
            ? static_cast<uint64_t>(in.rdec_surplus_floor_gib * double(1ull << 30))
            : 0ull;

    auto eval_cfg = [&](bool offload, bool paged, int r_dec, int h,
                        bool force_no_stream_mir = false) -> EvalResult {
        EvalResult r{};
        const bool eff_paged = paged && offload && in.compact_idx;
        r.stream_mir = force_no_stream_mir ? false : stream_mir_for(eff_paged);
        r.scr_b = eff_paged ? in.scratch_bytes_paged : in.scratch_bytes_unpaged;
        r.kv_fix_b = compact_kv::estimate_kv_arena_bytes_v2(
            in.max_seq_len, in.max_slots, in.compact_cmp, offload ? r_dec : 0,
            in.compact_idx, in.index_mirror, in.compact_win, r.stream_mir, eff_paged, /*pool_frames=*/0);
        const uint64_t non_pool = r.scr_b + r.kv_fix_b + ep_bytes_for(h);
        if (in.free_bytes_pre_kv <= non_pool) {
            r.kv_tot_b = r.kv_fix_b;
            r.free_post = 0ull;
            return r;
        }
        const uint64_t pre_pool_free = in.free_bytes_pre_kv - non_pool;
        if (eff_paged) {
            if (pre_pool_free <= in.pool_free_floor + pt_bytes) {
                r.frames = 0;
                r.kv_tot_b = r.kv_fix_b + pt_bytes;
                r.free_post = (pre_pool_free > pt_bytes) ? (pre_pool_free - pt_bytes) : 0ull;
                r.fits_floor = false;
                r.fits_hard = false;
                return r;
            }
            const uint64_t avail = pre_pool_free - in.pool_free_floor - pt_bytes;
            r.frames = int(std::min<uint64_t>(avail / uint64_t(KvGeometry::kFrameB),
                                              uint64_t(KvGeometry::kMaxSingleBankFrames)));
            const uint64_t pool_b = uint64_t(r.frames) * uint64_t(KvGeometry::kFrameB);
            r.kv_tot_b = r.kv_fix_b + pt_bytes + pool_b;
            r.free_post = pre_pool_free - pt_bytes - pool_b;
            r.fits_floor = (r.free_post >= in.hbm_free_floor);
            r.fits_hard = r.fits_floor;
        } else {
            r.frames = 0;
            r.kv_tot_b = r.kv_fix_b;
            r.free_post = pre_pool_free;
            r.fits_floor = (pre_pool_free >= eff_nonpaged_floor);
            r.fits_hard = (pre_pool_free >= in.hbm_free_floor);
        }
        return r;
    };

    auto make_decision = [&](bool offload, bool paged, int r_dec, int h, const EvalResult& ev,
                             const std::string& reason,
                             bool rdec_surplus_applied = false,
                             bool stream_mir_unbound = false) -> AdaptiveHbmBudgetDecision {
        AdaptiveHbmBudgetDecision d{};
        d.host_offload = offload;
        d.kv_paged = paged && offload && in.compact_idx;
        d.stream_idx_mirror = ev.stream_mir;
        d.host_kv_hbm_rows = offload ? r_dec : 0;
        d.hbm_fp8_layers = h;
        d.est_pool_frames = ev.frames;
        d.est_kv_fixed_bytes = ev.kv_fix_b;
        d.est_kv_total_bytes = ev.kv_tot_b;
        d.est_scratch_bytes = ev.scr_b;
        d.est_free_bytes = ev.free_post;
        d.driver_used_bytes = driver_used;
        d.rdec_surplus_applied = rdec_surplus_applied;
        d.stream_mir_unbound = stream_mir_unbound;
        d.reason = reason;
        return d;
    };

    const int h_floor_hard = std::clamp(in.h_floor_hard, 0, 40);
    const int h_floor_rec  = std::clamp(std::max(in.h_floor_rec, h_floor_hard), 0, 40);

    // Priority 1: Full HBM-resident KV (offload=0, paged=0)
    if (!offload_auto && !offload_pinned_val) {
        if (h_pinned >= 0) {
            const EvalResult ev = eval_cfg(false, false, 0, h_pinned);
            if (!ev.fits_hard) {
                throw std::runtime_error(
                    "dsv41: explicit offload=0 with hbmL=" + std::to_string(h_pinned) +
                    " violates 1.50 GiB HBM free floor (est_free=" +
                    std::to_string(ev.free_post >> 20) + " MiB < " +
                    std::to_string(in.hbm_free_floor >> 20) + " MiB)");
            }
            return make_decision(false, false, 0, h_pinned, ev, "explicit_offload0_pinned_hbmL");
        }
        int best_h = -1;
        EvalResult best_ev{};
        for (int h = 0; h <= 40; ++h) {
            const EvalResult ev = eval_cfg(false, false, 0, h);
            if (ev.fits_floor) {
                best_h = h;
                best_ev = ev;
            } else {
                break;
            }
        }
        if (best_h < h_floor_hard) {
            throw std::runtime_error(
                "dsv41: explicit offload=0 cannot satisfy h_floor_hard=" + std::to_string(h_floor_hard) +
                " above 1.50 GiB HBM free floor (max_feasible_hbmL=" + std::to_string(best_h) + ")");
        }
        return make_decision(false, false, 0, best_h, best_ev, "explicit_offload0_auto_hbmL");
    }

    if (offload_auto) {
        const int h_req = (h_pinned >= 0) ? h_pinned : h_floor_rec;
        const EvalResult ev_req = eval_cfg(false, false, 0, h_req);
        if (ev_req.fits_floor) {
            int h_best = h_req;
            EvalResult best_ev = ev_req;
            if (h_pinned < 0) {
                for (int h = h_req + 1; h <= 40; ++h) {
                    const EvalResult ev_next = eval_cfg(false, false, 0, h);
                    if (ev_next.fits_floor) {
                        h_best = h;
                        best_ev = ev_next;
                    } else {
                        break;
                    }
                }
            }
            bool mir_unbound = false;
            if (in.enable_rdec_surplus && best_ev.stream_mir && best_ev.free_post >= surplus_floor_bytes) {
                const EvalResult ev_nm = eval_cfg(false, false, 0, h_best, /*force_no_stream_mir=*/true);
                if (ev_nm.fits_floor && ev_nm.free_post >= surplus_floor_bytes) {
                    best_ev = ev_nm;
                    mir_unbound = true;
                }
            }
            return make_decision(false, false, 0, h_best, best_ev, "auto_offload0_hbm_resident",
                                 false, mir_unbound);
        }
    }

    // Priority 2: Host-KV offload (paged=1 unless --kv-paged 0) with R_dec priority over hbmL > h_floor_rec.
    const bool use_paged = (in.explicit_kv_paged == 0) ? false : in.compact_idx;
    std::vector<int> r_cands;
    if (in.explicit_host_kv_hbm_rows > 0) {
        r_cands.push_back(validate_host_kv_hbm_rows(in.explicit_host_kv_hbm_rows));
    } else {
        for (int idx = 0; idx < kRDecLadderBaseCount; ++idx) {
            const int r = kRDecLadder[idx];
            if (r == 4096 || (r <= in.r_dec_cap && r <= max_cmp_r1)) {
                r_cands.push_back(r);
            }
        }
    }
    const int r_base = r_cands.front();

    const int min_frames_hard = KvGeometry::pages_for_tokens(std::min(in.max_seq_len, 16384));
    const int st_seq = (in.max_seq_len > 16384) ? std::min(in.max_seq_len, 1048576) : 0;
    const int stage_plus_idx = ((st_seq > 0) ? KvGeometry::stage_frames_for(st_seq) : 0) +
                               KvGeometry::pages_for_tokens(in.max_seq_len) + 64;
    // Wave 3A P0-7: Every active slot requires >= 1 paged idx_k frame in each of the 4 CSA2/YOCO banks
    // (L2/L8/L14/L20) plus 64-frame post-solver drift margin (matching stage_plus_idx +64), preventing
    // hbmL=4 promotion from starving 32-slot DP4xEP4 (measured est=159 -> actual=116 < 132)!
    const int min_frames_slots = 4 * S + 64;
    const int min_viable_frames = std::min(
        KvGeometry::kMaxSingleBankFrames,
        std::max({min_frames_hard, stage_plus_idx, min_frames_slots}));
    const int healthy_pool_floor_eff = (in.explicit_host_offload < 0)
                                           ? std::min(AdaptiveHbmBudgetInput::kHealthyPoolFramesFloor,
                                                      S * KvGeometry::pages_for_tokens(in.max_seq_len) + stage_plus_idx)
                                           : AdaptiveHbmBudgetInput::kHealthyPoolFramesFloor;
    const int healthy_pool_frames = std::min(
        KvGeometry::kMaxSingleBankFrames,
        std::max({healthy_pool_floor_eff, stage_plus_idx + 4 * S, min_viable_frames}));

    auto viable_base = [&](const EvalResult& ev, bool strict_stage) -> bool {
        if (use_paged) {
            const int need = strict_stage ? min_viable_frames : min_frames_hard;
            return ev.fits_hard && (ev.frames >= need);
        }
        return (h_pinned >= 0) ? ev.fits_hard : ev.fits_floor;
    };

    int h_cur = 0;
    bool stepped_down_to_hard = false;
    if (h_pinned >= 0) {
        h_cur = h_pinned;
        const EvalResult ev = eval_cfg(true, use_paged, r_base, h_cur);
        if (!viable_base(ev, /*strict_stage=*/false)) {
            throw std::runtime_error(
                "dsv41: explicit offload=1 config (hbmL=" + std::to_string(h_cur) +
                ", R_dec=" + std::to_string(r_base) + ", paged=" + std::to_string(use_paged ? 1 : 0) +
                ") violates 1.50 GiB HBM free floor or min pool frames (est_free=" +
                std::to_string(ev.free_post >> 20) + " MiB, frames=" + std::to_string(ev.frames) +
                ", min_frames=" + std::to_string(min_frames_hard) + ")");
        }
    } else {
        const EvalResult ev_rec = eval_cfg(true, use_paged, r_base, h_floor_rec);
        const bool can_step_down = (h_floor_hard < h_floor_rec);
        if (viable_base(ev_rec, /*strict_stage=*/true)) {
            h_cur = h_floor_rec;
        } else {
            const EvalResult ev_hard = can_step_down ? eval_cfg(true, use_paged, r_base, h_floor_hard) : ev_rec;
            if (can_step_down && viable_base(ev_hard, /*strict_stage=*/true)) {
                h_cur = h_floor_hard;
                stepped_down_to_hard = true;
            } else if (viable_base(ev_rec, /*strict_stage=*/false)) {
                h_cur = h_floor_rec;
            } else if (can_step_down && viable_base(ev_hard, /*strict_stage=*/false)) {
                h_cur = h_floor_hard;
                stepped_down_to_hard = true;
            } else {
                throw std::runtime_error(
                    "dsv41: offload=1 cannot satisfy h_floor_hard=" + std::to_string(h_floor_hard) +
                    " with R_dec=" + std::to_string(r_base) + " above 1.50 GiB HBM free floor (est_free=" +
                    std::to_string(ev_hard.free_post >> 20) + " MiB, frames=" + std::to_string(ev_hard.frames) + ")");
            }
        }
    }

    // Step 2a: Maximize R_dec within healthy pool frames & >= 1.50 GiB free floor.
    int r_best = r_base;
    EvalResult best_ev = eval_cfg(true, use_paged, r_best, h_cur);
    if (r_cands.size() > 1u) {
        for (size_t idx = r_cands.size(); idx-- > 1u;) {
            const int r_try = r_cands[idx];
            const EvalResult ev_try = eval_cfg(true, use_paged, r_try, h_cur);
            const bool ok = use_paged
                                ? (ev_try.fits_hard && ev_try.frames >= healthy_pool_frames)
                                : ev_try.fits_floor;
            if (ok) {
                r_best = r_try;
                best_ev = ev_try;
                break;
            }
        }
    }

    // Step 2b: Refill surplus HBM into hbmL (> h_cur) while preserving healthy pool frames.
    const int step2b_frame_floor =
        (best_ev.frames >= healthy_pool_frames) ? healthy_pool_frames : best_ev.frames;
    if (h_pinned < 0) {
        for (int h_try = h_cur + 1; h_try <= 40; ++h_try) {
            const EvalResult ev_try = eval_cfg(true, use_paged, r_best, h_try);
            const bool ok = use_paged
                                ? (ev_try.fits_hard && ev_try.frames >= step2b_frame_floor &&
                                   ev_try.frames >= min_viable_frames)
                                : ev_try.fits_floor;
            if (ok) {
                h_cur = h_try;
                best_ev = ev_try;
            } else {
                break;
            }
        }
    }

    // Step 2c (Wave 4A Surplus Cure): when post-Step-2b free HBM >= 3.0 GiB (never starving HBM MoE
    // or tight 4c 1M pools), promote R_dec up kRDecLadder[4..6] ({131072, 262144, 524288}) and unbind
    // stream_idx_mirror while preserving host_offload=1, kv_paged=1 (Route 1C active!), healthy pool
    // frames, and the >= 3.0 GiB free HBM floor.
    // On C1 single-slot (S <= 2, incl. g2m_server dummy slot), Step 2b has already maxed hbmL so any
    // remaining free_post >= 3.0 GiB is stranded (< 1 full HBM FP8 layer); promoting R_dec costs only
    // ~47 MiB/slot and unlocks 4c 128K C1 without affecting multi-slot (S >= 9) HBM budgets.
    bool rdec_surplus_applied = false;
    bool stream_mir_unbound = false;
    if (in.enable_rdec_surplus && best_ev.fits_hard && best_ev.free_post >= surplus_floor_bytes) {
        const int surplus_frame_floor = std::max(step2b_frame_floor, use_paged ? min_viable_frames : 0);
        if (in.explicit_host_kv_hbm_rows == 0 && (h_pinned >= 0 || h_cur == 40 || S <= 2)) {
            const int r_cap_eff = std::min(in.r_dec_surplus_cap, max_cmp_r1);
            for (int idx = int(std::size(kRDecLadder)) - 1; idx >= kRDecLadderBaseCount; --idx) {
                const int r_try = kRDecLadder[idx];
                if (r_try <= r_best || r_try > r_cap_eff) continue;
                const EvalResult ev_try = eval_cfg(true, use_paged, r_try, h_cur);
                const bool ok = use_paged
                                    ? (ev_try.fits_hard && ev_try.frames >= surplus_frame_floor &&
                                       ev_try.free_post >= surplus_floor_bytes)
                                    : (ev_try.fits_floor && ev_try.free_post >= surplus_floor_bytes);
                if (ok) {
                    r_best = r_try;
                    best_ev = ev_try;
                    rdec_surplus_applied = true;
                    break;
                }
            }
        }
        if (best_ev.stream_mir && best_ev.free_post >= surplus_floor_bytes) {
            const EvalResult ev_nm = eval_cfg(true, use_paged, r_best, h_cur, /*force_no_stream_mir=*/true);
            const bool ok = use_paged
                                ? (ev_nm.fits_hard && ev_nm.frames >= surplus_frame_floor &&
                                   ev_nm.free_post >= surplus_floor_bytes)
                                : (ev_nm.fits_floor && ev_nm.free_post >= surplus_floor_bytes);
            if (ok) {
                best_ev = ev_nm;
                stream_mir_unbound = true;
            }
        }
    }

    std::string reason = offload_auto ? "auto_offload1_" : "explicit_offload1_";
    reason += use_paged ? "paged_" : "unpaged_";
    reason += (in.explicit_host_kv_hbm_rows > 0) ? "pinned_rdec" : "rdec_priority";
    if (stepped_down_to_hard) reason += "_h_floor_hard";
    if (rdec_surplus_applied) reason += "_rdec_surplus";
    if (stream_mir_unbound) reason += "_nomir";
    return make_decision(true, use_paged, r_best, h_cur, best_ev, reason,
                         rdec_surplus_applied, stream_mir_unbound);
}

// ============================================================================
// Wave 4A Blade 3d: 3L Draft TP-MME MTP MoE pure policy & layout calculator
// ============================================================================
struct DraftTpMoePolicyInput {
    bool requested = false;       // --draft-tp-moe 0|1
    bool dspark_enabled = false;
    bool dfly2_enabled = false;
    bool has_mtp_moe_weights = false;
    bool use_moe_fp8_143 = false;
    bool use_hbm_bf16_dense = false;
    bool has_ep8_shards = false;
    int world_size = 1;           // 4 (TP4) or 8 (DP2xTP4 / TP8)
    bool is_dp2_tp4 = false;
    int tp_size = 1;
    int max_slots = 1;            // C1-only (max_slots == 1); multi-slot batch Draft uses EP!
    int mtp_experts = 128;
    int inter_dim = 2304;
};

struct DraftTpMoeLayout {
    bool active = false;
    int tp_world = 1;             // 4 or 8
    int e_total = 128;
    int f_loc = 2304;             // inter_dim / tp_world (576 on 4c, 288 on 8c)
    bool use_w13_tb = false;      // true on 8c (f_loc=288 -> 2*f_loc=576 not 256-aligned)
    bool pad_w13_256 = false;     // true on 8c for MXFP4 staging alignment (matches set_tp_moe_slice)
    uint32_t zb_eloc = 16u;       // active QMAN slots (16 >= T=5*topK=3=15 hits!)
    uint32_t e_half = 8u;
    uint64_t w13_bytes_per_layer = 0; // FP8 HBM bytes: e_total * (2*f_loc) * 5120
    uint64_t w2_bytes_per_layer = 0;  // FP8 HBM bytes: e_total * 5120 * f_loc
    uint64_t ep_baseline_bytes_per_layer = 0;
    int64_t extra_hbm_bytes_3l = 0;   // 0 B extra HBM on both 4c and 8c!
    const char* reason = "disabled";
};

inline DraftTpMoeLayout resolve_draft_tp_moe_policy(const DraftTpMoePolicyInput& in) noexcept {
    DraftTpMoeLayout out{};
    out.e_total = in.mtp_experts;
    out.f_loc = in.inter_dim;
    if (!in.requested) { out.reason = "disabled"; return out; }
    if (!in.dspark_enabled) { out.reason = "no_dspark"; return out; }
    if (in.dfly2_enabled) { out.reason = "dfly2_unsupported"; return out; }
    if (!in.has_mtp_moe_weights) { out.reason = "no_mtp_weights"; return out; }
    if (!in.use_moe_fp8_143) { out.reason = "requires_moe_fp8_143"; return out; }
    if (!in.use_hbm_bf16_dense) { out.reason = "requires_hbm_bf16_dense"; return out; }
    if (!in.has_ep8_shards) { out.reason = "no_ep8_shards"; return out; }
    if (in.max_slots > 1) { out.reason = "disabled_multi_slot_batch_uses_ep"; return out; }
    if (in.world_size != 4 && in.world_size != 8) { out.reason = "unsupported_world_size"; return out; }
    if (in.mtp_experts != 128 || in.inter_dim <= 0 || (in.inter_dim % in.world_size) != 0) {
        out.reason = "unsupported_dims";
        return out;
    }
    const int f_loc = in.inter_dim / in.world_size;
    if ((f_loc % 32) != 0) {
        out.reason = "unaligned_f_loc";
        return out;
    }
    constexpr uint64_t kModelDim = 5120ull;
    const uint64_t w13_b = uint64_t(in.mtp_experts) * uint64_t(2 * f_loc) * kModelDim;
    const uint64_t w2_b  = uint64_t(in.mtp_experts) * kModelDim * uint64_t(f_loc);
    const uint64_t ep_eloc = uint64_t(in.mtp_experts / in.world_size);
    const uint64_t ep_base = ep_eloc * (uint64_t(2 * in.inter_dim) * kModelDim + kModelDim * uint64_t(in.inter_dim));
    out.active = true;
    out.tp_world = in.world_size;
    out.e_total = in.mtp_experts;
    out.f_loc = f_loc;
    out.use_w13_tb = (in.world_size == 8);
    out.pad_w13_256 = (in.world_size == 8);
    out.zb_eloc = 16u;
    out.e_half = 8u;
    out.w13_bytes_per_layer = w13_b;
    out.w2_bytes_per_layer = w2_b;
    out.ep_baseline_bytes_per_layer = ep_base;
    out.extra_hbm_bytes_3l = 3ll * (int64_t(w13_b + w2_b) - int64_t(ep_base));
    out.reason = (in.world_size == 8) ? (in.is_dp2_tp4 ? "active_dp2_tp4_mtp_tp8" : "active_tp8")
                                      : "active_tp4";
    return out;
}

// Pure control-plane guard: allow upgrading 4c TP4-MoE flat-MoE scratch row cap
// ONLY when the upgrade fits strictly inside stranded non-paged HBM headroom without
// changing hbm_fp8_layers, forcing host offload/paging, costing paged KV pool frames,
// or breaching the non-paged free-HBM floor (accounting for any extra DynMME code HBM).
inline constexpr bool can_upgrade_tp4_flat_rows(const AdaptiveHbmBudgetDecision& base,
                                                const AdaptiveHbmBudgetDecision& cand,
                                                const AdaptiveHbmBudgetInput& in,
                                                uint64_t extra_hbm_bytes = 0ull) noexcept {
    if (base.kv_paged || cand.kv_paged) return false;
    if (cand.host_offload != base.host_offload) return false;
    if (cand.stream_idx_mirror != base.stream_idx_mirror) return false;
    if (cand.hbm_fp8_layers != base.hbm_fp8_layers) return false;
    if (cand.est_pool_frames < base.est_pool_frames) return false;
    if (cand.host_kv_hbm_rows < base.host_kv_hbm_rows) return false;
    const uint64_t driver_used = (in.total_bytes > in.free_bytes_pre_kv + in.allocated_fixed_bytes)
                                     ? (in.total_bytes - in.free_bytes_pre_kv - in.allocated_fixed_bytes)
                                     : 0ull;
    const uint64_t sys_guard = (in.sys_reserve > driver_used) ? (in.sys_reserve - driver_used) : 0ull;
    const uint64_t eff_floor = in.hbm_free_floor + sys_guard;
    return cand.est_free_bytes >= eff_floor + extra_hbm_bytes;
}

// ============================================================================
// C1 zero-bounce / --hcl-fp32 precision policy (single pure-function SSOT)
// ============================================================================
// Decouples C1 zero-bounce structural eligibility from the `--hcl-fp32=1` precision switch:
//   - `zb_struct_eligible` depends ONLY on structural/plan terms (never on `use_hcl_fp32`).
//   - Precision never silently degrades: if `--hcl-fp32=1` is requested while the ZB collective
//     path cannot carry FP32 (`!zb_supports_f32_collectives`, true today because ZB plans are
//     BF16-only), zero-bounce is disabled (`f32_preempted_zb=true`) instead of running BF16 ZB.
//   - When a future ZB path supports FP32 collectives (`zb_supports_f32_collectives=true`), both
//     `use_zero_bounce` and `c1_ver_f32` may stay enabled simultaneously.
struct C1ZbF32Input {
    bool cfg_zero_bounce = false;
    bool use_sram_moe = false;
    bool use_moe_fp8_143 = false;
    bool zb_ep8_ok = false;
    bool use_p4_fused_path = false;
    bool use_tp4_dense = false;
    bool use_hcl_fp32 = false;
    int world_size = 1;
    bool zb_supports_f32_collectives = false;
};

struct C1ZbF32Decision {
    bool zb_struct_eligible = false;
    bool use_zero_bounce = false;
    bool keep_sram_moe = false;
    bool c1_ver_f32 = false;
    bool f32_preempted_zb = false;
};

inline constexpr C1ZbF32Decision resolve_c1_zb_and_f32_collectives(C1ZbF32Input in) noexcept {
    C1ZbF32Decision d{};
    d.zb_struct_eligible = in.cfg_zero_bounce && ((in.use_sram_moe && in.use_moe_fp8_143) || in.zb_ep8_ok) &&
                          in.use_p4_fused_path;
    d.use_zero_bounce = d.zb_struct_eligible && (!in.use_hcl_fp32 || in.zb_supports_f32_collectives);
    d.f32_preempted_zb = d.zb_struct_eligible && in.use_hcl_fp32 && !in.zb_supports_f32_collectives;
    d.keep_sram_moe = in.use_sram_moe && (!in.use_tp4_dense || d.use_zero_bounce);
    d.c1_ver_f32 = in.use_hcl_fp32 && (!in.use_tp4_dense || d.keep_sram_moe) &&
                   (!d.use_zero_bounce || in.zb_supports_f32_collectives) && (in.world_size > 1);
    return d;
}

// Wave 3A: Orthogonal --comm-rs-fp32 0|1 policy SSOT (decouples FP32 MoE RS/AR from disabling 1Cat!).
// - requested_comm_rs_fp32: -1 = unset (inherits legacy --hcl-fp32), 0 = explicit off, 1 = explicit on.
// - Explicit contradiction (--comm-rs-fp32 0 with --hcl-fp32) fails closed!
// - keep_pf_1cat_moe NEVER depends on comm_rs_fp32 (1Cat + FP32 is orthogonal via natural-F32 1Cat store/load).
struct CommRsFp32Input {
    int requested_comm_rs_fp32 = -1;
    bool legacy_hcl_fp32 = false;
    bool use_tp4_dense = false;
    int world_size = 1;
    bool use_pf_1cat_moe = true;
};

struct CommRsFp32Decision {
    bool valid = true;
    bool comm_rs_fp32 = false;
    bool keep_pf_1cat_moe = false;
    bool conflict = false;
    const char* reason = "ok";
};

inline constexpr CommRsFp32Decision resolve_comm_rs_fp32_policy(CommRsFp32Input in) noexcept {
    if (in.requested_comm_rs_fp32 < -1 || in.requested_comm_rs_fp32 > 1) {
        return {false, false, false, false, "invalid_comm_rs_fp32_value"};
    }
    if (in.requested_comm_rs_fp32 == 0 && in.legacy_hcl_fp32) {
        return {false, false, false, true, "conflicting_comm_rs_fp32_0_and_hcl_fp32"};
    }
    const bool req_on = (in.requested_comm_rs_fp32 >= 0) ? (in.requested_comm_rs_fp32 != 0) : in.legacy_hcl_fp32;
    const bool eff_fp32 = req_on && !in.use_tp4_dense && (in.world_size > 1);
    const bool keep_1cat = !in.use_tp4_dense && in.use_pf_1cat_moe;
    return {true, eff_fp32, keep_1cat, false, "ok"};
}

// Single pure SSOT for whether C1 Zero-Bounce carries native FP32 MoE collectives (DP4xEP4 / DP8xEP8).
inline constexpr bool resolve_c1_zb_supports_f32_collectives(bool use_tp4_dense, bool use_tp4_moe) noexcept {
    return !use_tp4_dense && !use_tp4_moe;
}

// Strict CLI parser for --comm-rs-fp32: accepts ONLY exact "0" or "1"; rejects null, empty,
// non-numeric ("foo"), trailing garbage ("1abc"), or out-of-range values before forking workers.
inline int parse_comm_rs_fp32_cli(const char* arg) {
    if (!arg || *arg == '\0') {
        throw std::invalid_argument("dsv41: --comm-rs-fp32 requires 0 or 1");
    }
    if (std::strcmp(arg, "0") == 0) return 0;
    if (std::strcmp(arg, "1") == 0) return 1;
    throw std::invalid_argument(
        std::string("dsv41: invalid --comm-rs-fp32 '") + arg + "' (expected 0 or 1)");
}

// ==============================================================================
// Wave 3B-P2: 8-Card Fence 59 Dual-Lane 2x1024 Prefill TBO Control Laws (SSOT)
// ==============================================================================
struct PfTboPolicyInput {
    int world_size = 1;
    bool use_tp4_dense = false;
    int requested_pf_tbo = 0;   // 0 (default off) or 1 (opt-in on 8c)
    uint32_t comm_lanes = 1u;   // EpCommunicator::max_concurrent_lanes()
    uint32_t bridge_lanes = 1u; // DirectRuntime::hcl_bridge_lanes()
};

struct PfTboPolicyDecision {
    bool valid = true;
    bool enabled = false;
    const char* reason = "ok";
};

inline constexpr PfTboPolicyDecision resolve_pf_tbo_policy(PfTboPolicyInput in) noexcept {
    if (in.requested_pf_tbo != 0 && in.requested_pf_tbo != 1) {
        return {false, false, "invalid --pf-tbo value (expected 0 or 1)"};
    }
    if (in.requested_pf_tbo == 0) {
        return {true, false, "ok"};
    }
    if (in.use_tp4_dense) {
        return {false, false, "--pf-tbo 1 unsupported on TP4 dense / 4-card topology (Fail-Closed)"};
    }
    if (in.world_size != 8) {
        return {false, false, "--pf-tbo 1 requires world_size == 8 (Fail-Closed)"};
    }
    if (in.comm_lanes < 2u) {
        return {false, false, "--pf-tbo 1 requires dual-lane ScaleUpArc comm (comm_lanes >= 2, Fail-Closed)"};
    }
    if (in.bridge_lanes < 2u) {
        return {false, false, "--pf-tbo 1 requires dual-lane Fence 59 DirectRuntime bridge (bridge_lanes >= 2, Fail-Closed)"};
    }
    return {true, true, "ok"};
}

inline int parse_pf_tbo_cli(const char* arg) {
    if (!arg || *arg == '\0') {
        throw std::invalid_argument("dsv41: --pf-tbo requires 0 or 1");
    }
    if (std::strcmp(arg, "0") == 0) return 0;
    if (std::strcmp(arg, "1") == 0) return 1;
    throw std::invalid_argument(
        std::string("dsv41: invalid --pf-tbo '") + arg + "' (expected 0 or 1)");
}

// Lane B18: Fail-closed validator for --tbo-debug-stop-layer (-1 = off, 0..19 = symmetric L0..L19 PostMoE tap).
inline constexpr bool dsv41_tbo_debug_stop_layer_valid(int layer) noexcept {
    return layer >= -1 && layer <= 19;
}

// Single pure SSOT for whether prefill_slot_range dispatches a 2x1024 (16,384-tok) TBO macro pair
// vs falling through cleanly to single-lane 1x1024 on <16K tails.
struct PfTboPairDispatchInput {
    bool pf_tbo_enabled = false;
    bool sp4_1024_ok = false;
    bool force_dyn_no_stage = false;
    int off = 0;
    int end_off = 0;
    int tail_start = 0;
    int sp4_macro_1024 = 8192;
    int win_cap = 256;
    bool hk_no_wrap_pair = false;
    bool allow_overshoot_pair = false;
};

inline constexpr bool should_dispatch_pf_tbo_pair(PfTboPairDispatchInput in) noexcept {
    if (!in.pf_tbo_enabled || !in.sp4_1024_ok || in.force_dyn_no_stage) return false;
    if (in.sp4_macro_1024 <= 0 || in.win_cap <= 0) return false;
    if (in.off < 0 || (in.off % in.win_cap) != 0) return false;
    if (!in.hk_no_wrap_pair) return false;
    const int64_t pair_end = int64_t(in.off) + 2ll * int64_t(in.sp4_macro_1024);
    if (pair_end > int64_t(in.end_off)) return false;
    return (pair_end <= int64_t(in.tail_start)) || in.allow_overshoot_pair;
}

// B14 persistent 64 MiB pack_kv cache-hit rule (mode=2 contiguous row pre-unpack).
// Because mode=2 unpacks row r in [0..clen) independently and kv_src >= 0 layers always invalidate
// unpacked_owner = -1 before MB0 runs, unpacked_clen >= clen_att guarantees bit-exact prefix reuse
// across MB0 and MB1 on all non-source layers (L3..7, L9..13, L15..19).
inline constexpr bool pf_tbo_pack_kv_cache_hit(bool can_persist, int unpacked_owner, int kv_owner,
                                               int unpacked_slot, int kv_slot,
                                               uint64_t unpacked_buf, uint64_t preunpack_buf,
                                               int unpacked_reg, int cur_reg,
                                               int unpacked_clen, int clen_att) noexcept {
    return can_persist && clen_att > 0 && unpacked_owner == kv_owner && unpacked_slot == kv_slot &&
           unpacked_buf == preunpack_buf && unpacked_reg == cur_reg && unpacked_clen >= clen_att;
}

// High patch_addr tags (>= 20) reserved exclusively for Wave 3B-P2 TBO boundary buffer rebinding
// (zero collision with existing Prefill128Plans tags 0..18).
struct TboPatchTag {
    static constexpr int kH          = 20;
    static constexpr int kXNorm      = 21;
    static constexpr int kHcPost     = 22;
    static constexpr int kHcComb     = 23;
    static constexpr int kXFfnF8     = 24;
    static constexpr int kShXScale   = 25;
    static constexpr int kAgSendF8   = 26;
    static constexpr int kShY        = 27;
    static constexpr int kShAct      = 28;
    static constexpr int kShActF8    = 29;
    static constexpr int kShActScale = 30;
    static constexpr int kSOut       = 31;
    static constexpr int kYMoeSum    = 32;
    static constexpr int kXGlob      = 33;
    static constexpr int kYMoeGlob   = 34;
    static constexpr int kEngramEmb  = 35;
    static constexpr int kPreMixA    = 36;
    static constexpr int kCIdxs      = 37;
};

struct TboBufSpan {
    const char* name = "";
    uint64_t addr = 0;
    uint64_t bytes = 0;
};

inline constexpr bool tbo_ranges_overlap(uint64_t a0, uint64_t n0, uint64_t a1, uint64_t n1) noexcept {
    if (n0 == 0 || n1 == 0) return false;
    const uint64_t e0 = a0 + n0;
    const uint64_t e1 = a1 + n1;
    return (a0 < e1) && (a1 < e0);
}

struct TboBoundaryAuditResult {
    bool ok = true;
    const char* reason = "ok";
};

struct TboBoundaryLayout {
    uint64_t union_base = 0;
    uint64_t union_len = 0;
    TboBufSpan ag_send_f8[2]{};
    TboBufSpan mb0_h{}, mb1_h{};
    TboBufSpan mb0_pre_mix_a{}, mb1_pre_mix_a{};
    TboBufSpan mb0_x_norm{}, mb1_x_norm{};
    TboBufSpan mb0_hc_post{}, mb1_hc_post{};
    TboBufSpan mb0_hc_comb{}, mb1_hc_comb{};
    TboBufSpan mb0_x_ffn_f8{}, mb1_x_ffn_f8{};
    TboBufSpan mb0_sh_x_scale{}, mb1_sh_x_scale{};
    TboBufSpan mb0_x_glob{}, mb1_x_glob{};
    TboBufSpan mb0_y_moe_glob{}, mb1_y_moe_glob{};
    TboBufSpan mb0_y_moe_sum{}, mb1_y_moe_sum{};
    TboBufSpan mb0_sh_y{}, mb1_sh_y{};
    TboBufSpan mb0_sh_act{}, mb1_sh_act{};
    TboBufSpan mb0_sh_act_f8{}, mb1_sh_act_f8{};
    TboBufSpan mb0_sh_act_scale{}, mb1_sh_act_scale{};
    TboBufSpan mb0_s_out{}, mb1_s_out{};
    TboBufSpan mb0_c_idxs{}, mb1_c_idxs{};
};

inline TboBoundaryAuditResult validate_tbo_boundary_layout(const TboBoundaryLayout& lay) noexcept {
    const std::array<TboBufSpan, 16> mb0_all = {
        lay.mb0_h, lay.mb0_pre_mix_a, lay.mb0_x_norm, lay.mb0_hc_post, lay.mb0_hc_comb,
        lay.mb0_x_ffn_f8, lay.mb0_sh_x_scale, lay.mb0_x_glob, lay.mb0_y_moe_glob,
        lay.mb0_y_moe_sum, lay.mb0_sh_y, lay.mb0_sh_act, lay.mb0_sh_act_f8,
        lay.mb0_sh_act_scale, lay.mb0_s_out, lay.mb0_c_idxs,
    };
    const std::array<TboBufSpan, 16> mb1_all = {
        lay.mb1_h, lay.mb1_pre_mix_a, lay.mb1_x_norm, lay.mb1_hc_post, lay.mb1_hc_comb,
        lay.mb1_x_ffn_f8, lay.mb1_sh_x_scale, lay.mb1_x_glob, lay.mb1_y_moe_glob,
        lay.mb1_y_moe_sum, lay.mb1_sh_y, lay.mb1_sh_act, lay.mb1_sh_act_f8,
        lay.mb1_sh_act_scale, lay.mb1_s_out, lay.mb1_c_idxs,
    };
    for (int i = 0; i < 2; ++i) {
        if (lay.ag_send_f8[i].addr == 0 || lay.ag_send_f8[i].bytes == 0) {
            return {false, "ag_send_f8 buffer unallocated"};
        }
        if (lay.union_len > 0 &&
            tbo_ranges_overlap(lay.ag_send_f8[i].addr, lay.ag_send_f8[i].bytes, lay.union_base, lay.union_len)) {
            return {false, "ag_send_f8 overlaps ephemeral scratch union (u_a2/sc_.act_f8 hazard)"};
        }
    }
    if (tbo_ranges_overlap(lay.ag_send_f8[0].addr, lay.ag_send_f8[0].bytes,
                           lay.ag_send_f8[1].addr, lay.ag_send_f8[1].bytes)) {
        return {false, "ag_send_f8[0] overlaps ag_send_f8[1]"};
    }
    const std::array<TboBufSpan, 14> mb0_cross_phase = {
        lay.mb0_h, lay.mb0_pre_mix_a, lay.mb0_x_norm, lay.mb0_hc_post, lay.mb0_hc_comb,
        lay.mb0_x_ffn_f8, lay.mb0_sh_x_scale, lay.mb0_x_glob, lay.mb0_y_moe_glob,
        lay.mb0_y_moe_sum, lay.mb0_sh_act, lay.mb0_sh_act_f8, lay.mb0_sh_act_scale,
        lay.mb0_c_idxs,
    };
    for (size_t i = 0; i < mb0_cross_phase.size(); ++i) {
        if (lay.union_len > 0 &&
            tbo_ranges_overlap(mb0_cross_phase[i].addr, mb0_cross_phase[i].bytes, lay.union_base, lay.union_len)) {
            return {false, "mb0 cross-phase persistent boundary buffer overlaps ephemeral scratch union"};
        }
    }
    for (size_t i = 0; i < mb0_all.size(); ++i) {
        if (mb0_all[i].addr == 0 || mb0_all[i].bytes == 0) return {false, "mb0 boundary buffer unallocated"};
        if (mb1_all[i].addr == 0 || mb1_all[i].bytes == 0) return {false, "mb1 boundary buffer unallocated"};
        if (lay.union_len > 0 &&
            tbo_ranges_overlap(mb1_all[i].addr, mb1_all[i].bytes, lay.union_base, lay.union_len)) {
            return {false, "mb1 boundary buffer overlaps ephemeral scratch union (u_base hazard)"};
        }
        if (tbo_ranges_overlap(mb0_all[i].addr, mb0_all[i].bytes, mb1_all[i].addr, mb1_all[i].bytes)) {
            return {false, "mb0 and mb1 boundary buffers alias"};
        }
        for (int k = 0; k < 2; ++k) {
            if (tbo_ranges_overlap(mb0_all[i].addr, mb0_all[i].bytes,
                                   lay.ag_send_f8[k].addr, lay.ag_send_f8[k].bytes) ||
                tbo_ranges_overlap(mb1_all[i].addr, mb1_all[i].bytes,
                                   lay.ag_send_f8[k].addr, lay.ag_send_f8[k].bytes)) {
                return {false, "ag_send_f8 aliases an mb0/mb1 boundary buffer"};
            }
        }
        for (size_t j = i + 1; j < mb1_all.size(); ++j) {
            if (tbo_ranges_overlap(mb1_all[i].addr, mb1_all[i].bytes, mb1_all[j].addr, mb1_all[j].bytes)) {
                return {false, "two distinct mb1 boundary buffers overlap"};
            }
        }
    }
    return {true, "ok"};
}

// Pure-host deterministic 21-layer L0..L20 MB0/MB1 half-layer interleaved TBO trajectory simulator.
// Generates the exact DualLaneBridgeOp stream audited by audit_dual_lane_bridge_trace() and checks
// MB0 KV_commit + pack_kv -> fence63 -> MB1 Indexer/Attn causality, zero ag_send_f8[0/1] aliasing,
// and <16K tail fallback to single-lane 1x1024.
struct TboCausalAuditSummary {
    bool causal_ok = true;
    std::string error;
    int tbo_pairs_dispatched = 0;
    int tail_1x1024_fallbacks = 0;
    uint32_t fence62_waits = 0;
    uint32_t fence59_waits = 0;
    uint32_t fence63_barriers = 0;
    uint32_t mb0_kv_before_mb1_attn_edges = 0;
    uint32_t pack_kv_misses = 0;
    uint32_t pack_kv_hits = 0;
    uint32_t ag_send_disjoint_checks = 0;
    uint32_t c_idxs_reuse_isolated_checks = 0;
};

struct TboScheduleSimResult {
    std::vector<DualLaneBridgeOp> bridge_ops;
    TboCausalAuditSummary summary;
};

inline TboScheduleSimResult simulate_dsv41_tbo_21l_schedule(int start_off, int end_off, int tail_start,
                                                            int num_layers = 21,
                                                            bool stop_after_l20_comp = true,
                                                            int inject_causal_bug = 0) {
    TboScheduleSimResult res;
    auto& ops = res.bridge_ops;
    auto& sum = res.summary;
    constexpr int kSp8Macro1024 = 8192;
    constexpr int kWinCap = 256;

    uint64_t comp_seq[2] = {0, 0};
    uint64_t comm_seq[2] = {0, 0};
    auto emit_sig = [&](uint32_t lane, bool fence63) -> uint64_t {
        ++comp_seq[lane];
        ops.push_back({DualLaneBridgeOpKind::SignalHcl, lane, kChainFenceId, comp_seq[lane]});
        if (fence63) ++sum.fence63_barriers;
        return comp_seq[lane];
    };
    auto emit_comm = [&](uint32_t lane, uint64_t dep_comp) -> uint64_t {
        ++comm_seq[lane];
        ops.push_back({DualLaneBridgeOpKind::CommLaunch, lane, 0u, dep_comp});
        return comm_seq[lane];
    };
    auto emit_wait = [&](uint32_t lane, uint64_t tgt) -> size_t {
        const uint32_t fid = hcl_wait_fence_id_for_lane(lane);
        ops.push_back({DualLaneBridgeOpKind::ArmWaitHcl, lane, fid, tgt});
        ops.push_back({DualLaneBridgeOpKind::FenceWaitHcl, lane, fid, tgt});
        if (lane == 0u) ++sum.fence62_waits;
        else ++sum.fence59_waits;
        return ops.size() - 1u;
    };

    auto kv_src_slot = [](int l) -> int {
        if (l == 2) return 0;
        if (l == 8) return 1;
        if (l == 14) return 2;
        if (l == 20) return 3;
        return -1;
    };
    auto kv_owner_slot = [](int l) -> int {
        if (l < 2) return -1;
        if (l < 8) return 0;
        if (l < 14) return 1;
        if (l < 20) return 2;
        return 3;
    };

    int off = start_off;
    while (off < end_off) {
        const bool can_pair = should_dispatch_pf_tbo_pair({
            /*pf_tbo_enabled=*/true, /*sp4_1024_ok=*/true, /*force_dyn_no_stage=*/false,
            off, end_off, tail_start, kSp8Macro1024, kWinCap,
            /*hk_no_wrap_pair=*/true, /*allow_overshoot_pair=*/false});
        if (!can_pair) {
            if (off + kSp8Macro1024 <= end_off && off + kSp8Macro1024 <= tail_start) {
                ++sum.tail_1x1024_fallbacks;
                off += kSp8Macro1024;
            } else {
                break;
            }
            continue;
        }
        ++sum.tbo_pairs_dispatched;
        const int clen_mb0_r2 = (off + kSp8Macro1024 + 1) >> 1;
        const int clen_mb1_r2 = (off + 2 * kSp8Macro1024 + 1) >> 1;

        uint64_t pending_rs[2] = {0, 0};
        bool ag_buf_in_flight[2] = {false, false};
        int unpacked_owner = -1;
        int unpacked_clen = 0;
        int c_idxs_owner_mb[2] = {-1, -1};  // which MB's top-512 indices reside in each MB's c_idxs buffer

        for (int l = 0; l < num_layers; ++l) {
            const int ksrc = kv_src_slot(l);
            const int kown = kv_owner_slot(l);
            const bool is_l20_stop = (stop_after_l20_comp && l == 20 && num_layers == 21);
            const bool is_idx_src_l = (l == 2 || l == 8 || l == 14);
            const bool reuses_c_idxs = (l >= 3 && l <= 19) && !is_idx_src_l;
            if (ksrc >= 0) {
                unpacked_owner = -1;
                unpacked_clen = 0;
            }

            // Phase 1: MB0 Half-A (Lane 0, Fence 62)
            if (pending_rs[0] != 0) {
                (void)emit_wait(0u, pending_rs[0]);
                pending_rs[0] = 0;
            }
            const uint64_t s_kv0 = emit_sig(0u, true);
            const uint64_t c_kv0 = emit_comm(0u, s_kv0);
            size_t mb0_kv_wait_op = (inject_causal_bug == 1 && l == 2) ? SIZE_MAX : emit_wait(0u, c_kv0);
            size_t mb0_pack_f63_op = mb0_kv_wait_op;

            if (!is_l20_stop) {
                if (is_idx_src_l) {
                    c_idxs_owner_mb[0] = 0;
                    if (inject_causal_bug == 3) c_idxs_owner_mb[1] = 0;  // single-buffer alias hazard
                } else if (reuses_c_idxs) {
                    if (c_idxs_owner_mb[0] != 0) {
                        sum.causal_ok = false;
                        sum.error = "MB0 read clobbered c_idxs owned by MB1 across L2->L3..7/L8->L9..13/L14->L15..19";
                        return res;
                    }
                    ++sum.c_idxs_reuse_isolated_checks;
                }
                if (kown >= 0) {
                    const bool hit = pf_tbo_pack_kv_cache_hit(
                        true, unpacked_owner, kown, 0, 0, 1u, 1u, 0, 0, unpacked_clen, clen_mb0_r2);
                    if (hit) {
                        ++sum.pack_kv_hits;
                    } else {
                        ++sum.pack_kv_misses;
                        unpacked_owner = kown;
                        unpacked_clen = clen_mb0_r2;
                        // B14 64 MiB pack_kv executes after MB0 KV wait and completes before Fence 63!
                        mb0_pack_f63_op = (inject_causal_bug == 2 && l == 2) ? SIZE_MAX : ops.size();
                    }
                }
                if (ag_buf_in_flight[0]) {
                    sum.causal_ok = false;
                    sum.error = "ag_send_f8[0] overwritten while Lane 0 AG still in flight";
                    return res;
                }
                ++sum.ag_send_disjoint_checks;
                const uint64_t s_ag0 = emit_sig(0u, /*fence63=*/(inject_causal_bug != 2 || l != 2));
                const uint64_t c_ag0 = emit_comm(0u, s_ag0);
                ag_buf_in_flight[0] = true;

                // Phase 2: MB1 Half-A (Lane 1, Fence 59) || MoE_AG_l(MB0) on Lane 0
                const size_t mb1_start_op = ops.size();
                if (mb0_kv_wait_op == SIZE_MAX || mb0_kv_wait_op >= mb1_start_op) {
                    sum.causal_ok = false;
                    sum.error = "MB1 started before MB0 KV commit wait in trace";
                    return res;
                }
                if (kown >= 0 && (mb0_pack_f63_op == SIZE_MAX || mb0_pack_f63_op >= mb1_start_op)) {
                    sum.causal_ok = false;
                    sum.error = "MB1 Indexer/Attn started before MB0 pack_kv Fence 63 witness";
                    return res;
                }
                ++sum.mb0_kv_before_mb1_attn_edges;
                if (pending_rs[1] != 0) {
                    (void)emit_wait(1u, pending_rs[1]);
                    pending_rs[1] = 0;
                }
                const uint64_t s_kv1 = emit_sig(1u, true);
                const uint64_t c_kv1 = emit_comm(1u, s_kv1);
                (void)emit_wait(1u, c_kv1);
                if (is_idx_src_l) {
                    c_idxs_owner_mb[1] = 1;
                    if (inject_causal_bug == 3) c_idxs_owner_mb[0] = 1;  // MB1 clobbers shared sc_.c_idxs!
                } else if (reuses_c_idxs) {
                    if (c_idxs_owner_mb[1] != 1) {
                        sum.causal_ok = false;
                        sum.error = "MB1 read clobbered c_idxs owned by MB0 across L2->L3..7/L8->L9..13/L14->L15..19";
                        return res;
                    }
                    ++sum.c_idxs_reuse_isolated_checks;
                }
                if (kown >= 0) {
                    const bool hit = pf_tbo_pack_kv_cache_hit(
                        true, unpacked_owner, kown, 0, 0, 1u, 1u, 0, 0, unpacked_clen, clen_mb1_r2);
                    if (hit) {
                        ++sum.pack_kv_hits;
                    } else {
                        ++sum.pack_kv_misses;
                        unpacked_owner = kown;
                        unpacked_clen = clen_mb1_r2;
                    }
                }
                if (ag_buf_in_flight[1]) {
                    sum.causal_ok = false;
                    sum.error = "ag_send_f8[1] overwritten while Lane 1 AG still in flight";
                    return res;
                }
                ++sum.ag_send_disjoint_checks;
                const uint64_t s_ag1 = emit_sig(1u, true);
                const uint64_t c_ag1 = emit_comm(1u, s_ag1);
                ag_buf_in_flight[1] = true;

                // Phase 3: MB0 Half-B (Lane 0, Fence 62) || MoE_AG_l(MB1) on Lane 1
                (void)emit_wait(0u, c_ag0);
                ag_buf_in_flight[0] = false;
                const uint64_t s_rs0 = emit_sig(0u, true);
                pending_rs[0] = emit_comm(0u, s_rs0);

                // Phase 4: MB1 Half-B (Lane 1, Fence 59) || MoE_RS_l(MB0) on Lane 0
                (void)emit_wait(1u, c_ag1);
                ag_buf_in_flight[1] = false;
                const uint64_t s_rs1 = emit_sig(1u, true);
                pending_rs[1] = emit_comm(1u, s_rs1);
            } else {
                // L20 stop_after_l20_comp: MB1 drains RS_19 then commits L20 KV on Lane 1
                const size_t mb1_start_op = ops.size();
                if (mb0_kv_wait_op == SIZE_MAX || mb0_kv_wait_op >= mb1_start_op) {
                    sum.causal_ok = false;
                    sum.error = "L20 MB1 started before MB0 KV commit wait";
                    return res;
                }
                ++sum.mb0_kv_before_mb1_attn_edges;
                if (pending_rs[1] != 0) {
                    (void)emit_wait(1u, pending_rs[1]);
                    pending_rs[1] = 0;
                }
                const uint64_t s_kv1 = emit_sig(1u, true);
                const uint64_t c_kv1 = emit_comm(1u, s_kv1);
                (void)emit_wait(1u, c_kv1);
            }
        }
        // Drain any remaining RS if stop_after_l20_comp == false
        for (uint32_t lane = 0u; lane < 2u; ++lane) {
            if (pending_rs[lane] != 0) {
                (void)emit_wait(lane, pending_rs[lane]);
                pending_rs[lane] = 0;
            }
        }
        off += 2 * kSp8Macro1024;
    }
    return res;
}

// Fail-closed bounds guard for DSpark draft batching (single pure SSOT; prevents silent zero-fill
// when B_local > 16 exceeds max_slots <= 16, or OOB slot_base / B_local <= 0).
inline void validate_dspark_draft_batch_bounds(int B_local, int slot_base, int max_slots, bool use_tp4_dense) {
    if (B_local <= 0 || B_local > 64) {
        throw std::invalid_argument("dsv41: dspark_draft_batch invalid B_local=" + std::to_string(B_local) +
                                    " (expected 1..64)");
    }
    if (max_slots <= 0) {
        throw std::invalid_argument("dsv41: dspark_draft_batch invalid max_slots=" + std::to_string(max_slots));
    }
    if (slot_base < 0 || slot_base >= max_slots || (slot_base > 0 && B_local != 32)) {
        throw std::invalid_argument("dsv41: dspark_draft_batch invalid slot_base=" + std::to_string(slot_base) +
                                    " (B_local=" + std::to_string(B_local) +
                                    ", max_slots=" + std::to_string(max_slots) + ")");
    }
    if (B_local > 32 && !use_tp4_dense) {
        throw std::runtime_error(
            "dsv41: FB128 (B>32) draft requires TP4-Dense profile (DP4/DP8 supports B<=32 via chunked 2x16 draft)");
    }
    if (B_local > 16 && max_slots <= 16) {
        throw std::invalid_argument("dsv41: dspark_draft_batch B_local=" + std::to_string(B_local) +
                                    " exceeds max_slots=" + std::to_string(max_slots) +
                                    " (requires max_slots > 16 for chunked B>16 draft)");
    }
    if (B_local > 32 && max_slots <= 32) {
        throw std::invalid_argument("dsv41: dspark_draft_batch B_local=" + std::to_string(B_local) +
                                    " exceeds max_slots=" + std::to_string(max_slots) +
                                    " (requires max_slots > 32 for FB128 B>32 draft)");
    }
}

// ============================================================================
// Phase 6 W2.3: Gaudi2-dsv41 (010d8c6) Snapshot Hardening Bounds & Triggers
// ============================================================================
struct KvExportBoundsResult {
    bool ok = false;
    const char* reason = "ok";
};

// Validates that exporting KV prefix at `end_pos` from a slot whose live committed length is `kv_seq_len`
// is strictly aligned, in bounds (`end_pos <= kv_seq_len <= max_seq_len`), and within SWA ring headroom
// (`kv_seq_len - end_pos <= win_cap - win_size`, default 256 - 128 = 128) so no active SWA ring row has wrapped.
// When `kv_seq_len <= 0` (caller did not track live length), only static bounds are enforced.
inline constexpr KvExportBoundsResult validate_kv_export_bounds(
    int end_pos, int kv_seq_len, int max_seq_len,
    int min_pos = 256, int win_cap = 256, int win_size = 128) noexcept {
    if (end_pos < min_pos) return {false, "end_pos_below_min"};
    if ((end_pos & 1) != 0) return {false, "end_pos_not_even"};
    if (max_seq_len > 0 && end_pos > max_seq_len) return {false, "end_pos_exceeds_max_seq"};
    if (kv_seq_len > 0) {
        if (end_pos > kv_seq_len) return {false, "end_pos_exceeds_seq_len"};
        const int headroom = win_cap - win_size;  // 256 - 128 = 128
        if (headroom >= 0 && (kv_seq_len - end_pos) > headroom) {
            return {false, "swa_ring_wrapped"};
        }
    }
    return {true, "ok"};
}

// ============================================================================
// G2-BUG-57: Pure SSOT CLI & control-plane policy guards (no silent overrides)
// ============================================================================
struct MoeFp8143PolicyResult {
    bool valid = true;
    bool use_moe_fp8_143 = false;
    const char* reason = "ok";
};

// Validates explicit `--moe-fp8-143` overrides across topologies:
//   - TP4-Dense (4c TP4xEP4 or 8c DP2xTP4xEP8) requires FP8_143_PC MoE weights; explicit 0 fails closed!
//   - Non-TP4-Dense (8c Track B DP8xEP8 / 4c DP4xEP4) honors explicit 0/1 and defaults auto(-1) to use_sram_fp8_moe.
inline constexpr MoeFp8143PolicyResult resolve_moe_fp8_143_policy(
    bool use_tp4_dense, int world_size, bool use_sram_fp8_moe, int requested_moe_fp8_143) noexcept {
    if (requested_moe_fp8_143 < -1 || requested_moe_fp8_143 > 1) {
        return {false, false, "invalid_moe_fp8_143_value"};
    }
    if (use_tp4_dense) {
        if (requested_moe_fp8_143 == 0) {
            return {false, true,
                    (world_size == 8) ? "dp2_tp4_ep8_requires_moe_fp8_143"
                                      : "tp4_dense_requires_moe_fp8_143"};
        }
        return {true, true, "ok"};
    }
    const bool eff = (requested_moe_fp8_143 >= 0) ? (requested_moe_fp8_143 != 0) : use_sram_fp8_moe;
    return {true, eff, "ok"};
}

// ============================================================================
// Lane B18 (#1A): 8-card DP8xEP8 Default Track Option A Promotion (Single SSOT)
// ============================================================================
// Promotes 8c DP8xEP8 (world_size == 8 && !use_tp4_dense && !dfly2_enabled) default track to:
//   Option A: moe_fp8_143=1 + pf_hilo_mask=63 + moe_w2_wht64=1 (scope=hbm, k=14 keep -> 26/40L WHT-64)
//             + comm_rs_fp32=1 + pf_tbo=0 (strictly off by default until 8c 0-ULP silicon proof!).
// Preserves ALL explicit escape hatches (--moe-fp8-143 0, --moe-w2-wht64 0, --comm-rs-fp32 0,
// --pf-hilo-mask N, --moe-w2-wht64-hilo-keep ..., --moe-w2-wht64-scope ...) and leaves 1c,
// 4c TP4xEP4, 4c DP4xEP4, and 8c DP2xTP4xEP8 100% untouched!
inline constexpr const char* kDp8OptionAWht64HiloKeep = "0,1,3,7,8,9,10,11,13,14,16,17,19,20";
inline constexpr int kDp8OptionAPfHiloMask = 63;

struct Dp8DefaultTrackInput {
    int world_size = 1;
    bool use_tp4_dense = false;
    bool dfly2_enabled = false;
    int requested_moe_fp8_143 = -1;     // -1=auto, 0=explicit off, 1=explicit on
    int requested_moe_w2_wht64 = -1;    // -1=unset, 0=explicit off, 1=explicit on
    bool requested_moe_w2_wht32 = false;
    int requested_pf_hilo_mask = -1;    // -1=unset, 0..63=explicit
    int requested_comm_rs_fp32 = -1;    // -1=unset, 0=explicit off, 1=explicit on
    int requested_pf_tbo = 0;           // NEVER promoted to 1 by default
    bool moe_w2_wht64_hilo_keep_set = false;
    std::string_view requested_hilo_keep;
    bool moe_w2_wht64_scope_set = false;
    std::string_view requested_scope = "hbm";
};

// Single SSOT builder shared by Dsv41Engine, g2m_server_dsv41, and g2m_dsv41_test so
// CLI *_set flags and programmatic config overrides never drift across call sites.
inline Dp8DefaultTrackInput make_dp8_default_track_input(
    int world_size,
    bool use_tp4_dense,
    bool dfly2_enabled,
    int moe_fp8_143,
    bool moe_w2_wht64,
    bool moe_w2_wht64_set,
    bool moe_w2_wht32,
    int pf_hilo_mask,
    bool pf_hilo_mask_set,
    int comm_rs_fp32,
    int pf_tbo,
    bool moe_w2_wht64_hilo_keep_set,
    std::string_view moe_w2_wht64_hilo_keep,
    bool moe_w2_wht64_scope_set,
    std::string_view moe_w2_wht64_scope) noexcept {
    Dp8DefaultTrackInput in{};
    in.world_size = world_size;
    in.use_tp4_dense = use_tp4_dense;
    in.dfly2_enabled = dfly2_enabled;
    in.requested_moe_fp8_143 = moe_fp8_143;
    in.requested_moe_w2_wht64 = moe_w2_wht64_set ? (moe_w2_wht64 ? 1 : 0) : (moe_w2_wht64 ? 1 : -1);
    in.requested_moe_w2_wht32 = moe_w2_wht32;
    in.requested_pf_hilo_mask = pf_hilo_mask_set ? pf_hilo_mask : ((pf_hilo_mask != 15) ? pf_hilo_mask : -1);
    in.requested_comm_rs_fp32 = comm_rs_fp32;
    in.requested_pf_tbo = pf_tbo;
    in.moe_w2_wht64_hilo_keep_set = moe_w2_wht64_hilo_keep_set || !moe_w2_wht64_hilo_keep.empty();
    in.requested_hilo_keep = moe_w2_wht64_hilo_keep;
    in.moe_w2_wht64_scope_set = moe_w2_wht64_scope_set || (moe_w2_wht64_scope != "hbm");
    in.requested_scope = moe_w2_wht64_scope;
    return in;
}

struct Dp8DefaultTrackResolved {
    bool is_dp8_ep8 = false;
    bool option_a_default_applied = false;
    bool option_a_defaults_untouched = false;
    int moe_fp8_143 = -1;
    bool moe_w2_wht64 = false;
    int pf_hilo_mask = 15;
    int comm_rs_fp32 = -1;
    int pf_tbo = 0;
    std::string moe_w2_wht64_hilo_keep;
    std::string moe_w2_wht64_scope = "hbm";
};

inline Dp8DefaultTrackResolved resolve_dp8_default_track(const Dp8DefaultTrackInput& in) {
    Dp8DefaultTrackResolved out{};
    out.is_dp8_ep8 = (in.world_size == 8) && !in.use_tp4_dense && !in.dfly2_enabled;
    out.pf_tbo = in.requested_pf_tbo;  // Always preserve caller; default stays 0!
    if (!out.is_dp8_ep8) {
        out.moe_fp8_143 = in.requested_moe_fp8_143;
        out.moe_w2_wht64 = (in.requested_moe_w2_wht64 == 1);
        out.pf_hilo_mask = (in.requested_pf_hilo_mask >= 0) ? in.requested_pf_hilo_mask : 15;
        out.comm_rs_fp32 = in.requested_comm_rs_fp32;
        out.moe_w2_wht64_hilo_keep = std::string(in.requested_hilo_keep);
        out.moe_w2_wht64_scope = in.requested_scope.empty() ? std::string("hbm") : std::string(in.requested_scope);
        return out;
    }

    const int eff_fp8 = (in.requested_moe_fp8_143 >= 0) ? in.requested_moe_fp8_143 : 1;
    const bool eff_wht64 = (in.requested_moe_w2_wht64 >= 0)
                               ? (in.requested_moe_w2_wht64 != 0)
                               : (eff_fp8 == 1 && !in.requested_moe_w2_wht32);
    const int eff_pf_hm = (in.requested_pf_hilo_mask >= 0) ? in.requested_pf_hilo_mask : kDp8OptionAPfHiloMask;
    const int eff_rs_f32 = (in.requested_comm_rs_fp32 >= 0) ? in.requested_comm_rs_fp32 : 1;
    const std::string eff_scope = in.moe_w2_wht64_scope_set
                                      ? std::string(in.requested_scope)
                                      : std::string("hbm");
    const std::string eff_keep = in.moe_w2_wht64_hilo_keep_set
                                     ? std::string(in.requested_hilo_keep)
                                     : (eff_wht64 ? std::string(kDp8OptionAWht64HiloKeep) : std::string{});

    out.moe_fp8_143 = eff_fp8;
    out.moe_w2_wht64 = eff_wht64;
    out.pf_hilo_mask = eff_pf_hm;
    out.comm_rs_fp32 = eff_rs_f32;
    out.moe_w2_wht64_scope = eff_scope;
    out.moe_w2_wht64_hilo_keep = eff_keep;
    out.option_a_default_applied =
        (eff_fp8 == 1) && eff_wht64 && (eff_pf_hm == kDp8OptionAPfHiloMask) && (eff_rs_f32 == 1) &&
        (eff_scope == "hbm") && (eff_keep == kDp8OptionAWht64HiloKeep) && (out.pf_tbo == 0);
    out.option_a_defaults_untouched =
        out.option_a_default_applied && (in.requested_moe_fp8_143 < 0) && (in.requested_moe_w2_wht64 < 0) &&
        !in.requested_moe_w2_wht32 && (in.requested_pf_hilo_mask < 0) && (in.requested_comm_rs_fp32 < 0) &&
        !in.moe_w2_wht64_hilo_keep_set && !in.moe_w2_wht64_scope_set;
    return out;
}

// Lane B18 (Task 3 / B12-PROBE): Single pure SSOT for whether 8c DP2xTP4 decode verify uses
// BF16 packed AllGather (fast default) vs full FP32 AllReduce (explicit --comm-rs-fp32 1 opt-in).
// Default (-1 / 0) keeps packed BF16 AllGather 100% unchanged; explicit 1 opts into FP32 AllReduce.
inline constexpr bool dsv41_dp2_use_packed_ag(
    bool is_dp2_tp4, bool use_small_t_ag, int T_loc, int tp4_ag_max_t,
    int requested_comm_rs_fp32) noexcept {
    return is_dp2_tp4 && use_small_t_ag && (T_loc <= tp4_ag_max_t) && (requested_comm_rs_fp32 != 1);
}

// Single pure SSOT for whether the fast MME dp_mme_idx_seg path can execute on multi-slot verify.
// Prevents G2-BUG-57 silent 16.8x fallback to TPC dsv41_indexer_score_gaudi2 when --no-kv-quant is passed.
inline constexpr bool resolve_dp_mme_idx_enabled(
    bool use_hbm_bf16_dense, uint64_t sram_usable_bytes, bool compact_idx, bool has_t1_8192) noexcept {
    return use_hbm_bf16_dense && (sram_usable_bytes >= (45ull << 20)) && compact_idx && has_t1_8192;
}

// Single pure SSOT for EP8 dynamic hot-replica eligibility (8c Track B DP8xEP8 only).
// FP8_152 (!use_moe_fp8_143) preserves auto (-1) and explicit (>0) behavior;
// FP8_143_PC (use_moe_fp8_143) is opt-in (requested > 0) until 8c Window 2 validates P2P scale transfers.
inline constexpr bool ep8_dyn_replicas_eligible(
    int world_size, bool use_tp4_dense, bool use_tp_moe, bool use_hbm_fp8_moe,
    bool use_moe_fp8_143, int hbm_fp8_layers, bool ep4_eplb_active, bool has_comm_coord,
    int requested_ep8_dyn_replicas) noexcept {
    if (world_size != 8 || use_tp4_dense || use_tp_moe || !use_hbm_fp8_moe ||
        hbm_fp8_layers != 40 || ep4_eplb_active || !has_comm_coord ||
        requested_ep8_dyn_replicas == 0) {
        return false;
    }
    return !use_moe_fp8_143 || (requested_ep8_dyn_replicas > 0);
}

// Exact extra HBM bytes per replica slot across all 40 layers (weights + FP8_143 per-channel code/scale tables).
inline constexpr uint64_t ep8_dyn_rep_bytes_per_slot_40l(
    uint64_t k_dim, uint64_t k_inter_dim, bool use_moe_fp8_143) noexcept {
    const uint64_t w_bytes = 40ull * (2ull * k_inter_dim * k_dim + k_dim * k_inter_dim);
    const uint64_t pc_bytes = use_moe_fp8_143 ? (40ull * (2ull * k_inter_dim * 3ull + k_dim * 3ull)) : 0ull;
    return w_bytes + pc_bytes;
}

// W5.5 Pillar 2: Auto replica-slot ladder 8 -> 6 -> 4 under strict 1.80 GiB safety reserve.
inline constexpr int ep8_dyn_replicas_target(
    uint64_t est_free_bytes, uint64_t one_rep_40l, int requested_ep8_dyn_replicas,
    uint64_t safety_reserve_bytes = 1932735283ull) noexcept {
    if (one_rep_40l == 0ull || requested_ep8_dyn_replicas == 0) return 0;
    if (requested_ep8_dyn_replicas > 0) {
        const int req_r = (requested_ep8_dyn_replicas > 16) ? 16 : requested_ep8_dyn_replicas;
        if (est_free_bytes >= uint64_t(req_r) * one_rep_40l + safety_reserve_bytes) return req_r;
        if (est_free_bytes > safety_reserve_bytes) {
            return int((est_free_bytes - safety_reserve_bytes) / one_rep_40l);
        }
        return 0;
    }
    if (est_free_bytes >= 8ull * one_rep_40l + safety_reserve_bytes) return 8;
    if (est_free_bytes >= 6ull * one_rep_40l + safety_reserve_bytes) return 6;
    if (est_free_bytes >= 4ull * one_rep_40l + safety_reserve_bytes) return 4;
    return 0;
}

// W5.5 Pillar 1: Expand !use_tp4_dense_ dp_ep8_p9c_opt / hcmix cliff from T<=48 to T<=96 (4c TP4 unchanged!).
inline constexpr bool w55_ep8_hcmix_t_allowed(bool use_tp4_dense, int T) noexcept {
    return !use_tp4_dense && T <= 96;
}
inline constexpr bool w55_mme_hcmix_sh13_t_allowed(int T_loc) noexcept {
    return T_loc == 24 || T_loc == 48 || T_loc == 96;
}

// P0-7 Single Pure SSOT: resolves effective use_tp4_dense identically across frontend & worker.
inline constexpr bool resolve_server_use_tp4_dense(
    int world_size, std::string_view main_profile, int requested_tp_size, bool dfly2_enabled) noexcept {
    if (dfly2_enabled) return false;
    const bool throughput_profile = (main_profile == "throughput");
    const bool allow_dp2_tp4 = (world_size == 8) && !throughput_profile;
    const int auto_tp_size = (world_size == 4) ? 4 : (allow_dp2_tp4 ? 4 : 1);
    const int req_tp_size = (requested_tp_size > 0) ? requested_tp_size : auto_tp_size;
    return (req_tp_size == 4 && (world_size == 4 || world_size == 8)) ||
           (req_tp_size == 0 && world_size == 4);
}

// P0-7 / Wave 3A Single Pure SSOT for --max-slots > 16 (FB96/FB128) across frontend & worker:
// - TP4-Dense DSpark allows up to 64 slots/rank (FB96/FB128).
// - Non-TP4-Dense DSpark (4c DP4xEP4 / 8c DP8xEP8) allows up to 32 slots/rank via 2x16 chunked draft
//   (unlocks true C128 on 4c and true C256 on 8c) and fails closed above 32!
inline constexpr bool allow_big_slots_for_engine(
    bool use_dspark, bool use_tp4_dense, bool dfly2_enabled, int max_slots) noexcept {
    if (max_slots <= 16) return true;
    if (!use_dspark || dfly2_enabled) return false;
    if (use_tp4_dense) return max_slots <= 64;
    return max_slots <= 32;
}

inline constexpr bool allow_big_slots_for_server(
    int world_size, std::string_view main_profile, int max_slots,
    int requested_tp_size = 0, bool use_dspark = true, bool dfly2_enabled = false) noexcept {
    if (max_slots <= 16) return true;
    const bool tp4_dense = resolve_server_use_tp4_dense(
        world_size, main_profile, requested_tp_size, dfly2_enabled);
    return allow_big_slots_for_engine(use_dspark, tp4_dense, dfly2_enabled, max_slots);
}

// P0-5 Fail-Fast validation for `--profile-tick-pos` before slow multi-card cold boot.
// Non-`_real` modes seed long context via seed_long_ctx_kv_for_bench(), requiring positive multiples of 256.
inline void validate_profile_tick_pos(std::string_view mode, int target_pos, int max_seq_len) {
    if (target_pos <= 0 || target_pos + 64 > max_seq_len) {
        throw std::invalid_argument(
            "g2m_dsv41_test: --profile-tick-pos " + std::to_string(target_pos) +
            " out of bounds for --max-seq-len " + std::to_string(max_seq_len) +
            " (requires 0 < pos and pos + 64 <= max_seq_len)");
    }
    const bool is_real_ctx = (mode.size() >= 6 && mode.substr(mode.size() - 5) == "_real");
    if (is_real_ctx) return;
    const bool is_batch = (mode.size() >= 2 && mode[0] == 'b');
    if (is_batch && target_pos == 256) return;
    if (target_pos <= 256 || (target_pos % 256) != 0) {
        throw std::invalid_argument(
            "g2m_dsv41_test: --profile-tick-pos " + std::to_string(target_pos) +
            " for mode '" + std::string(mode) +
            "' must be a multiple of 256 > 256 (mod 256 = " + std::to_string(target_pos % 256) + ")");
    }
}

// P0-4 / Structural Lock #1: Pure startup HBM layout invariant checker for moe_f8_scale_arena_
// and promoted FP8 expert weights. Throws std::runtime_error on any stride mismatch, inter-layer
// overlap, or arena tail overflow (catches e_loc=48 vs 56 early-allocation bugs before Step 0!).
struct HbmMoeLayoutCheckInput {
    int num_layers = 40;
    uint32_t e_loc = 0;
    uint64_t f_loc = 0;
    uint64_t k_dim = 0;
    bool check_scale_arena = false;
    uint64_t scale_arena_base = 0;
    uint64_t scale_arena_size = 0;
    uint64_t w13_c_code_base = 0;
    uint64_t w13_c_scale_base = 0;
    uint64_t w2_c_code_base = 0;
    uint64_t w2_c_scale_base = 0;
    const uint64_t* w13_c_code_addr = nullptr;
    const uint64_t* w13_c_scale_addr = nullptr;
    const uint64_t* w2_c_code_addr = nullptr;
    const uint64_t* w2_c_scale_addr = nullptr;
    int hbm_fp8_layers = 0;
    uint64_t fp8_arena_base = 0;
    uint64_t fp8_arena_size = 0;
    const uint64_t* fp8_w13_addr = nullptr;
    const uint64_t* fp8_w2_addr = nullptr;
};

inline void verify_hbm_moe_layout_invariants(const HbmMoeLayoutCheckInput& in) {
    if (in.num_layers <= 0 || in.e_loc == 0u || in.f_loc == 0ull || in.k_dim == 0ull) {
        throw std::runtime_error("verify_hbm_layout_invariants: invalid layer/expert geometry");
    }
    if (in.check_scale_arena) {
        if (in.scale_arena_base == 0ull || in.scale_arena_size == 0ull ||
            !in.w13_c_code_addr || !in.w13_c_scale_addr ||
            !in.w2_c_code_addr || !in.w2_c_scale_addr) {
            throw std::runtime_error("verify_hbm_layout_invariants: null moe_f8_scale_arena_ or layer tables");
        }
        const uint64_t arena_end = in.scale_arena_base + in.scale_arena_size;
        const uint64_t s13_c = uint64_t(in.e_loc) * (2ull * in.f_loc);
        const uint64_t s13_s = uint64_t(in.e_loc) * (2ull * in.f_loc) * 2ull;
        const uint64_t s2_c  = uint64_t(in.e_loc) * in.k_dim;
        const uint64_t s2_s  = uint64_t(in.e_loc) * in.k_dim * 2ull;
        if (in.w13_c_code_base < in.scale_arena_base || in.w13_c_scale_base < in.w13_c_code_base ||
            in.w2_c_code_base < in.w13_c_scale_base || in.w2_c_scale_base < in.w2_c_code_base) {
            throw std::runtime_error("verify_hbm_layout_invariants: moe_f8_scale_arena_ sub-bases out of order");
        }
        for (int l = 0; l < in.num_layers; ++l) {
            const uint64_t exp_13c = in.w13_c_code_base  + uint64_t(l) * s13_c;
            const uint64_t exp_13s = in.w13_c_scale_base + uint64_t(l) * s13_s;
            const uint64_t exp_2c  = in.w2_c_code_base   + uint64_t(l) * s2_c;
            const uint64_t exp_2s  = in.w2_c_scale_base  + uint64_t(l) * s2_s;
            if (in.w13_c_code_addr[l] != exp_13c || in.w13_c_scale_addr[l] != exp_13s ||
                in.w2_c_code_addr[l]  != exp_2c  || in.w2_c_scale_addr[l]  != exp_2s) {
                throw std::runtime_error(
                    "verify_hbm_layout_invariants: moe_f8_scale layer stride mismatch at l=" +
                    std::to_string(l) + " (e_loc=" + std::to_string(in.e_loc) + ")");
            }
        }
        const int last = in.num_layers - 1;
        if (in.w13_c_code_addr[last]  + s13_c > in.w13_c_scale_base ||
            in.w13_c_scale_addr[last] + s13_s > in.w2_c_code_base ||
            in.w2_c_code_addr[last]   + s2_c  > in.w2_c_scale_base ||
            in.w2_c_scale_addr[last]  + s2_s  > arena_end) {
            throw std::runtime_error(
                "verify_hbm_layout_invariants: moe_f8_scale_arena_ overlap or tail overflow (e_loc=" +
                std::to_string(in.e_loc) + ", arena_size=" + std::to_string(in.scale_arena_size) + ")");
        }
    }
    if (in.hbm_fp8_layers > 0) {
        if (in.fp8_arena_base == 0ull || in.fp8_arena_size == 0ull ||
            !in.fp8_w13_addr || !in.fp8_w2_addr) {
            throw std::runtime_error("verify_hbm_layout_invariants: null expert_fp8_arena_ or layer tables");
        }
        const uint64_t fp8_end = in.fp8_arena_base + in.fp8_arena_size;
        const uint64_t w13_b = uint64_t(in.e_loc) * (2ull * in.f_loc) * in.k_dim;
        const uint64_t w2_b  = uint64_t(in.e_loc) * in.k_dim * in.f_loc;
        for (int l = 0; l < in.hbm_fp8_layers; ++l) {
            if (in.fp8_w13_addr[l] < in.fp8_arena_base ||
                in.fp8_w13_addr[l] + w13_b > in.fp8_w2_addr[l] ||
                in.fp8_w2_addr[l] + w2_b > fp8_end) {
                throw std::runtime_error(
                    "verify_hbm_layout_invariants: expert_fp8_arena_ OOB/overlap at l=" + std::to_string(l));
            }
            if (l + 1 < in.hbm_fp8_layers && in.fp8_w2_addr[l] + w2_b > in.fp8_w13_addr[l + 1]) {
                throw std::runtime_error(
                    "verify_hbm_layout_invariants: expert_fp8_arena_ inter-layer overlap at l=" + std::to_string(l));
            }
        }
    }
}

// P0-8: Pure Route 1C sidecar page-cache invalidation & LazyPark partial-prefix reuse tracker.
// Shared math between Dsv41Engine and CPU L0 unit tests so every write/truncate path invalidates
// exact overlapping physical frames [row0 >> 13 .. (row1 - 1) >> 13].
struct R1cPageCacheTracker {
    std::vector<int32_t> valid_rows;
    std::vector<uint32_t> cached_gen;

    void init(int num_frames) {
        valid_rows.assign(size_t(std::max(0, num_frames)), 0);
        cached_gen.assign(size_t(std::max(0, num_frames)), 0u);
    }

    int num_frames() const noexcept { return int(valid_rows.size()); }

    void invalidate_range(const IdxPageAllocator& alloc, int kv_owner, int slot, int row0, int row1) noexcept {
        if (valid_rows.empty() || row1 <= row0) return;
        const int pg0 = std::max(0, row0 >> KvGeometry::kPageShift);
        const int pg1 = std::min(KvGeometry::kMaxPages - 1, (row1 - 1) >> KvGeometry::kPageShift);
        const int n_frames = int(valid_rows.size());
        for (int pg = pg0; pg <= pg1; ++pg) {
            const int phys = alloc.page_of(kv_owner, slot, pg);
            if (phys >= 0 && phys < n_frames) {
                valid_rows[size_t(phys)] = 0;
            }
        }
    }

    void invalidate_from_token_truncate(const IdxPageAllocator& alloc, int slot, int start_off_tok,
                                        int old_len_tok) noexcept {
        if (valid_rows.empty()) return;
        const int clamped = std::max(0, start_off_tok);
        const int max_rows = KvGeometry::kMaxPages * KvGeometry::kPageRows;
        for (int s = 0; s < 4; ++s) {
            const int ratio = (s < 3) ? 2 : 1;
            const int r0 = clamped / ratio;
            const int r1 = std::max((std::max(old_len_tok, clamped) + ratio - 1) / ratio, max_rows);
            invalidate_range(alloc, s, slot, r0, r1);
        }
    }

    // Returns true iff phys frame is currently valid (full 8192 rows unpacked) and matches live frame_gen.
    bool is_full_hit(const IdxPageAllocator& alloc, int phys) noexcept {
        if (phys < 0 || phys >= int(valid_rows.size())) return false;
        const uint32_t cur_gen = alloc.frame_gen(phys);
        if (cached_gen[size_t(phys)] != cur_gen) {
            cached_gen[size_t(phys)] = cur_gen;
            valid_rows[size_t(phys)] = 0;
            return false;
        }
        return valid_rows[size_t(phys)] == KvGeometry::kPageRows;
    }

    void mark_full_valid(const IdxPageAllocator& alloc, int phys) noexcept {
        if (phys < 0 || phys >= int(valid_rows.size())) return;
        cached_gen[size_t(phys)] = alloc.frame_gen(phys);
        valid_rows[size_t(phys)] = KvGeometry::kPageRows;
    }

    void mark_invalid(int phys) noexcept {
        if (phys >= 0 && phys < int(valid_rows.size())) valid_rows[size_t(phys)] = 0;
    }
};

// W7.5 Route 1C (132 B/row = 128 B FP8_143 + 4 B F32 k_scale = 1,056 KiB/page):
// Computes the symmetric 1:1 paged pool frame count preserving >= free_floor HBM headroom.
inline constexpr uint64_t kR1cDataB = 8192ull * 128ull;  // 1 MiB
inline constexpr uint64_t kR1cScaleB = 8192ull * 4ull;   // 32 KiB
inline constexpr uint64_t kR1cFrameB = kR1cDataB + kR1cScaleB;  // 1,056 KiB (132 B/row)
inline constexpr uint64_t kR1cPoolFreeFloorB = 1696ull << 20;   // 1.65625 GiB (leaves >= 1.50 GiB after lazy plans)

inline constexpr int calc_r1c_paged_pool_frames(
    uint64_t free_bytes_pre_pool, uint64_t pt_est_bytes, bool use_route1c,
    bool reserve_dummy_sink, uint64_t base_free_floor = (1568ull << 20)) noexcept {
    const uint64_t floor_b = use_route1c ? kR1cPoolFreeFloorB : base_free_floor;
    const uint64_t extra_dummy = use_route1c ? kR1cFrameB : 0ull;  // +1 zeroed dummy page for unmapped pg_b < 0
    if (free_bytes_pre_pool <= floor_b + pt_est_bytes + extra_dummy) return 0;
    const uint64_t avail = free_bytes_pre_pool - floor_b - pt_est_bytes - extra_dummy;
    const uint64_t per_frame = uint64_t(KvGeometry::kFrameB) + (use_route1c ? kR1cFrameB : 0ull);
    uint64_t frames = avail / per_frame;
    if (frames > uint64_t(KvGeometry::kMaxSingleBankFrames)) frames = uint64_t(KvGeometry::kMaxSingleBankFrames);
    if (reserve_dummy_sink && frames > 1ull) --frames;
    return int(frames);
}

// Unified ep_size >= 8 comm_rs_fp32 default SSOT across ALL 8-card
// topologies (DP8xEP8, DP2xTP4xEP8, TP8xEP8, 8c DFly2).
// - Preserves legacy resolve_dp8_default_track(), resolve_comm_rs_fp32_policy(), and
//   dsv41_dp2_use_packed_ag() contracts intact.
// - Whenever ep_size >= 8 (world_size == 8) and the caller did NOT pass --comm-rs-fp32 0,
//   resolves comm_rs_fp32 = 1 (FP32 MoE collectives / FP32 AR on DP2xTP4 decode verify).
// - Preserves explicit --comm-rs-fp32 0 escape hatch (and fails closed if combined with
//   legacy --hcl-fp32) and leaves <=4-card EP4 / 1-card defaults strictly false.
// - On 8c DP2xTP4 (use_tp4_dense=true, world_size=8), keeps use_hcl_fp32=false so C1 ZB,
//   c1_use_ep8_ag(), tp4_sh_direct(), and c1_wide stay active, while resolved_comm_rs_fp32=1
//   disables BF16 packed AG (dsv41_dp2_use_packed_ag -> false -> FP32 AR) and sets
//   effective_comm_rs_fp32=true for effective_manifest self-reporting.
[[nodiscard]] inline constexpr int dsv41_default_ep_size(int world_size) noexcept {
    return (world_size > 0) ? world_size : 0;
}

struct Dsv41CommRsFp32DefaultInput {
    int world_size = 1;
    int ep_size = 1;
    bool use_tp4_dense = false;
    int requested_comm_rs_fp32 = -1;  // -1 = unset, 0 = explicit off, 1 = explicit on
    bool legacy_hcl_fp32 = false;     // --hcl-fp32 legacy alias for --comm-rs-fp32 1
    bool use_pf_1cat_moe = false;
};

struct Dsv41CommRsFp32DefaultDecision {
    bool valid = false;
    bool conflict = false;
    bool default_promoted = false;
    int ep_size = 0;
    int resolved_comm_rs_fp32 = 0;    // 0 or 1 (written back into cfg_.comm_rs_fp32)
    bool use_hcl_fp32 = false;        // engine use_hcl_fp32_ (false on TP4-Dense to preserve C1 ZB)
    bool effective_comm_rs_fp32 = false;  // effective_manifest.comm_rs_fp32
    bool keep_pf_1cat_moe = false;    // 100% orthogonal to comm_rs_fp32
    const char* reason = "uninitialized";
};

[[nodiscard]] inline constexpr Dsv41CommRsFp32DefaultDecision resolve_dsv41_comm_rs_fp32_default(
    Dsv41CommRsFp32DefaultInput in) noexcept {
    Dsv41CommRsFp32DefaultDecision out{};
    if (in.world_size <= 0 || in.ep_size <= 0 || in.ep_size > in.world_size) {
        out.reason = "invalid_ep_or_world_size";
        return out;
    }
    const CommRsFp32Decision raw_pol = resolve_comm_rs_fp32_policy({
        in.requested_comm_rs_fp32,
        in.legacy_hcl_fp32,
        in.use_tp4_dense,
        in.world_size,
        in.use_pf_1cat_moe});
    if (!raw_pol.valid) {
        out.conflict = raw_pol.conflict;
        out.reason = raw_pol.reason;
        return out;
    }
    const bool promoted = (in.requested_comm_rs_fp32 < 0) && !in.legacy_hcl_fp32 && (in.ep_size >= 8);
    const int resolved = (in.requested_comm_rs_fp32 >= 0)
                             ? in.requested_comm_rs_fp32
                             : ((in.legacy_hcl_fp32 || promoted) ? 1 : 0);
    const CommRsFp32Decision eff_pol = resolve_comm_rs_fp32_policy({
        resolved,
        /*legacy_hcl_fp32=*/false,
        in.use_tp4_dense,
        in.world_size,
        in.use_pf_1cat_moe});
    const bool is_dp2_tp4 = in.use_tp4_dense && (in.world_size == 8);
    out.valid = eff_pol.valid;
    out.conflict = false;
    out.default_promoted = promoted;
    out.ep_size = in.ep_size;
    out.resolved_comm_rs_fp32 = resolved;
    out.use_hcl_fp32 = eff_pol.comm_rs_fp32;
    out.effective_comm_rs_fp32 = eff_pol.comm_rs_fp32 || (is_dp2_tp4 && (resolved == 1));
    out.keep_pf_1cat_moe = eff_pol.keep_pf_1cat_moe;
    out.reason = promoted
                     ? "ep8_default_fp32_promoted"
                     : (out.effective_comm_rs_fp32
                            ? "explicit_fp32_enabled"
                            : ((in.requested_comm_rs_fp32 == 0) ? "explicit_bf16_escape_hatch" : "default_bf16"));
    return out;
}

// Adaptive dedicated pre-unpacked FP8 cmp_kv scratch budget SSOT.
// - Trigger condition is strictly unchanged: (pf_attn_fp8 >= 1) && use_compact_kv &&
//   (world_size == 8 || max_slots <= 4). This guarantees 4-card 1M production serving
//   (world_size == 4, max_slots == 16/17) allocates 0 B dedicated scratch (3,855 KV frames untouched).
// - Step boundary at max_seq_len == 262144 (256K):
//   * max_seq_len <= 262144 -> 64 MiB (116,508 rows @ head_dim=576; zero extra HBM waste)
//   * max_seq_len >  262144 -> 256 MiB (466,033 rows @ head_dim=576; eliminates >256K 6x
//     pack_kv_f8 mode=2 cliff and 8c >820K mode=1 cliff up to 1M context).
// - Explicit compile-time macro override DSV41_EXP_PF_KV_F8_DED_MB passes compile_override_mb >= 0
//   and is validated fail-closed in [16, 512] MiB (compile_override_mb < 0 means unset/adaptive).
inline constexpr int kPfKvF8DedAdaptiveSeqThreshold = 262144;
inline constexpr uint64_t kPfKvF8DedDefaultMb = 64ull;
inline constexpr uint64_t kPfKvF8DedLongSeqMb = 256ull;
inline constexpr int kPfKvF8DedOverrideMinMb = 16;
inline constexpr int kPfKvF8DedOverrideMaxMb = 512;
inline constexpr uint64_t kPfKvF8DedHeadDim = 576ull;

struct PfKvF8DedInput {
    int pf_attn_fp8 = 0;
    bool use_compact_kv = false;
    int world_size = 1;
    int max_slots = 1;
    int max_seq_len = 0;
    int compile_override_mb = -1;  // -1 = unset (adaptive 64/256 MiB); >=0 = explicit override in [16, 512]
    uint64_t head_dim = kPfKvF8DedHeadDim;
};

struct PfKvF8DedDecision {
    bool valid = false;
    bool alloc_dedicated = false;
    bool adaptive_256m = false;
    bool override_applied = false;
    uint64_t bytes = 0ull;
    uint64_t persist_rows = 0ull;
    const char* reason = "uninitialized";
};

[[nodiscard]] inline constexpr PfKvF8DedDecision resolve_pf_kv_f8_ded_bytes(
    PfKvF8DedInput in) noexcept {
    PfKvF8DedDecision out{};
    if (in.head_dim == 0ull) {
        out.reason = "invalid_head_dim";
        return out;
    }
    if (in.compile_override_mb >= 0 &&
        (in.compile_override_mb < kPfKvF8DedOverrideMinMb ||
         in.compile_override_mb > kPfKvF8DedOverrideMaxMb)) {
        out.reason = "compile_override_mb_out_of_range";
        return out;
    }
    out.valid = true;
    out.alloc_dedicated = (in.pf_attn_fp8 >= 1) && in.use_compact_kv &&
                          ((in.world_size == 8) || (in.max_slots <= 4));
    if (!out.alloc_dedicated) {
        out.bytes = 0ull;
        out.persist_rows = 0ull;
        out.reason = "disabled_by_topology_or_slots";
        return out;
    }
    uint64_t mb = kPfKvF8DedDefaultMb;
    if (in.compile_override_mb >= 0) {
        mb = static_cast<uint64_t>(in.compile_override_mb);
        out.override_applied = true;
        out.reason = "compile_override_mb";
    } else if (in.max_seq_len > kPfKvF8DedAdaptiveSeqThreshold) {
        mb = kPfKvF8DedLongSeqMb;
        out.adaptive_256m = true;
        out.reason = "adaptive_256m_gt_256k";
    } else {
        mb = kPfKvF8DedDefaultMb;
        out.reason = "default_64m_le_256k";
    }
    out.bytes = mb << 20;
    out.persist_rows = out.bytes / in.head_dim;
    return out;
}

// Pure-function prefill indexer code_pool slimming SSOT (0-ULP identical):
// 1) share_idx_halves & n8k_slots: only enable 2-half sharing (4 x 8K slots) on idx_sub_T==1024
//    when pf2048_ is actually eligible (pf_macro_T >= 2048 || chunk_T == 2048). On 8c default
//    pf_macro_T == 1024 (no pf2048_), pf1024_ uses standard 2-slot ping-pong (reclaiming 2 full
//    32-wave split_2x idx_mme_8192 plans = ~2.5 MiB code_pool, bit-exact in both normal & TBO).
// 2) need_tpc_idx: skip unreachable TPC idx_score_r2/r1 on pf256_/pf128_ ONLY when tiled MME
//    indexer mathematically covers 100% of clen (use_tiled_mme_idx && !use_pf_cand_l24 &&
//    have_idx_4k && have_idx_8k && 4K-aligned max_cmp_r2/r1 & isc_stride >= 4096 &&
//    (use_pf_stream_idx || isc_stride >= max_cmp_r1)).
struct PfIdxPoolPolicyInput {
    int chunk_T = 128;
    int pf_macro_T = 256;
    bool sp4_only = false;
    bool use_tiled_mme_idx = true;
    bool use_pf_cand_l24 = false;
    bool have_idx_4k = false;
    bool have_idx_8k = false;
    bool use_pf_stream_idx = true;
    int max_cmp_r2 = 0;
    int max_cmp_r1 = 0;
    uint32_t isc_stride = 0u;
};

struct PfIdxPoolPolicyDecision {
    bool tiled_mme_total_cover = false;
    bool need_tpc_idx = true;
    bool trim_idx_pool = false;
    bool share_idx_halves = false;
    int n8k_slots = 2;
};

[[nodiscard]] inline constexpr PfIdxPoolPolicyDecision resolve_pf_idx_pool_policy(
    PfIdxPoolPolicyInput in) noexcept {
    PfIdxPoolPolicyDecision out{};
    const bool is2048 = (in.chunk_T == 2048);
    const bool is_big = (in.chunk_T == 512) || (in.chunk_T == 1024) || is2048;
    const uint32_t idx_sub_T = is2048 ? 1024u : ((in.chunk_T > 0) ? uint32_t(in.chunk_T) : 0u);

    out.tiled_mme_total_cover =
        in.use_tiled_mme_idx && !in.use_pf_cand_l24 && in.have_idx_4k && in.have_idx_8k &&
        (in.max_cmp_r2 >= 4096) && ((in.max_cmp_r2 % 4096) == 0) &&
        (in.max_cmp_r1 >= 4096) && ((in.max_cmp_r1 % 4096) == 0) &&
        (in.isc_stride >= 4096u) && ((in.isc_stride % 4096u) == 0u) &&
        (in.use_pf_stream_idx || (in.isc_stride >= uint32_t(in.max_cmp_r1)));

    out.need_tpc_idx = in.sp4_only
                           ? ((in.chunk_T <= 1024) && !in.use_tiled_mme_idx)
                           : !out.tiled_mme_total_cover;
    out.trim_idx_pool = in.sp4_only && is_big && in.have_idx_8k;
    out.share_idx_halves = (idx_sub_T == 1024u) && in.have_idx_8k && ((in.pf_macro_T >= 2048) || is2048);
    out.n8k_slots = out.share_idx_halves ? 4 : (is2048 ? 4 : 2);
    return out;
}

// strict_prompt_save_pos, should_flush_prefix_before_swa_wrap, DecodeReservePolicy,
// SpecTreeAdaptiveController, SP4/SP8 alignment helpers, DynKSlotTracker, SmartDynKController
// hoisted to Layer-2 g2m/serving_control_laws.hpp.

// ---------------------------------------------------------------------------
// Issue #10: Pure-CPU DSV4.1 B >= 2 parallel HPU stochastic Markov drafting
// ABI, +0 B scratch SSOT, byte unpacker, and RPC slot/q_dist selection SSOT.
// Kept free of SynapseAI dependencies so pure-CPU L0 / Sanitizer tests share
// the exact production definitions.
// ---------------------------------------------------------------------------
inline constexpr uint32_t kDsv41MarkovSampleModeLegacyC1 = 0u;
inline constexpr uint32_t kDsv41MarkovSampleModeBatchLin = 1u;
inline constexpr uint32_t kDsv41MarkovSampleModeTp4Pack  = 2u;
inline constexpr uint32_t kDsv41BatchStochFlagGreedy     = 1u;
inline constexpr uint32_t kDsv41BatchStochFlagUseSeedRng = 2u;
inline constexpr int      kDsv41BatchStochMaxPlanB       = 16;
inline constexpr int      kDsv41BatchStochTopK           = 192;
inline constexpr int      kDsv41BatchStochBlockSteps     = 5;
inline constexpr uint64_t kDsv41BatchStochParamsOffBytes = 0ull;
inline constexpr uint64_t kDsv41BatchStochProbOffBytes   = 4096ull;  // >= 16 * 64 * 4 B, 256B-aligned
inline constexpr uint64_t kDsv41BatchStochSlotBytes      =
    uint64_t(kDsv41BatchStochTopK) * uint64_t(kDsv41BatchStochBlockSteps) * 4ull;  // 3840 B (exact 15*256 B)

inline constexpr uint32_t dsv41_pack_markov_sample_step(int step, uint32_t mode,
                                                        bool packed_tp4 = false) noexcept {
    return uint32_t(step & 7) | ((mode & 3u) << 8) | (packed_tp4 ? (1u << 10) : 0u);
}

struct Dsv41BatchStochScratchSlice {
    uint64_t params_addr = 0;       // f32 [64, B_plan] inside sc_.dfly_cand_ids
    uint64_t cand_prob_addr = 0;    // f32 [192, 5, B_plan] inside sc_.dfly_cand_ids
    uint64_t cand_id_addr = 0;      // i32 [192, 5, B_plan] contiguous after cand_prob_addr
    uint64_t total_cand_bytes = 0;  // 2 * B_plan * 3840 B (<= 122,880 B at B_plan=16)
    uint64_t total_bytes = 0;       // 4096 + total_cand_bytes (<= 126,976 B << 288 KiB min dfly_cand_ids)
};

inline Dsv41BatchStochScratchSlice dsv41_batch_stoch_scratch_slice(uint64_t dfly_cand_ids_addr,
                                                                   int B_plan) noexcept {
    Dsv41BatchStochScratchSlice s{};
    if (dfly_cand_ids_addr == 0 || B_plan < 1 || B_plan > kDsv41BatchStochMaxPlanB) return s;
    const uint64_t half_bytes = uint64_t(B_plan) * kDsv41BatchStochSlotBytes;
    s.params_addr = dfly_cand_ids_addr + kDsv41BatchStochParamsOffBytes;
    s.cand_prob_addr = dfly_cand_ids_addr + kDsv41BatchStochProbOffBytes;
    s.cand_id_addr = s.cand_prob_addr + half_bytes;
    s.total_cand_bytes = 2ull * half_bytes;
    s.total_bytes = kDsv41BatchStochProbOffBytes + s.total_cand_bytes;
    return s;
}

// Fail-Closed validator for +0 B HBM scratch reuse (sc_.dfly_cand_ids + sc_.tp4_ag_part/recv).
inline bool dsv41_validate_batch_stoch_scratch(int B_plan,
                                               int max_slots,
                                               bool use_tp4_dense,
                                               bool dfly2_enabled,
                                               uint64_t dfly_cand_ids_addr,
                                               uint64_t tp4_ag_part_addr,
                                               uint64_t tp4_ag_recv_addr,
                                               uint64_t markov_sample_kernel,
                                               const char** out_reason = nullptr) noexcept {
    auto fail = [&](const char* r) {
        if (out_reason) *out_reason = r;
        return false;
    };
    if (dfly2_enabled) return fail("incompatible with dfly2_enabled");
    if (B_plan < 1 || B_plan > kDsv41BatchStochMaxPlanB) return fail("B_plan out of [1..16]");
    if (max_slots < 1) return fail("max_slots < 1");
    if (markov_sample_kernel == 0) return fail("markov_sample_top192 kernel missing");
    if (dfly_cand_ids_addr == 0) return fail("dfly_cand_ids scratch addr is null");
    // Mirrors init_scratch_impl exact lower bound across ALL topologies (including FB128 K=2):
    // S = max(48, cap_verify_tokens(max_slots)) >= 48 -> dfly_cand_ids >= 48 * 24 * 64 * 4 = 294,912 B,
    // and tp4_ag_part holds S >= 48 rows of 64 f32 (mode 2 uses 3 * B_plan <= 48 rows per rank).
    constexpr uint64_t kMinScratchS = 48ull;
    const uint64_t dfly_cid_cap_min = kMinScratchS * 24ull * 64ull * 4ull;
    const auto sl = dsv41_batch_stoch_scratch_slice(dfly_cand_ids_addr, B_plan);
    if (sl.total_bytes == 0 || sl.total_bytes > dfly_cid_cap_min) return fail("dfly_cand_ids capacity exceeded");
    if (((sl.params_addr | sl.cand_prob_addr | sl.cand_id_addr) & 255ull) != 0ull) {
        return fail("scratch sub-slice not 256B aligned");
    }
    if (use_tp4_dense) {
        if (tp4_ag_part_addr == 0 || tp4_ag_recv_addr == 0) return fail("tp4_ag scratch addr is null");
        if (uint64_t(3 * B_plan) > kMinScratchS) return fail("3 * B_plan exceeds tp4_ag_part row capacity");
    }
    if (out_reason) *out_reason = nullptr;
    return true;
}

// Per-slot stochastic/greedy drafting config for Dsv41Engine::dspark_draft_batch().
// NOTE for TP4 callers: all 4 TP ranks in a DP group MUST pass identical slot parameters and seeds
// (e.g. `sp.seed ^ (uint64_t(in_pos) * 0x9e3779b97f4a7c15ull)`) so every rank draws the exact same
// draft token into sc_.markov_prev for steps 1..4.
struct Dsv41BatchStochSlotParams {
    float temperature = 0.0f;    // <= 1e-4f -> greedy slot inside mixed batch
    int32_t top_k = 0;           // <= 0 -> full Top-192
    float top_p = 1.0f;          // in (0, 1) -> nucleus cutoff
    float cut_n = 20.0f;         // logit cutoff span below max
    uint64_t seed = 0;           // per-slot RNG seed (used when use_seed_rng == true)
    float u5[5] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f};  // explicit U[0,1) draws when use_seed_rng == false
    bool greedy = false;         // force greedy T=0 even if temperature > 0
    bool use_seed_rng = true;    // default: on-device Murmur3 PRNG(seed, slot_b, step)

    bool is_stochastic() const noexcept {
        return !greedy && std::isfinite(temperature) && temperature > 1e-4f;
    }
};

struct Dsv41BatchStochDraftConfig {
    const Dsv41BatchStochSlotParams* slots = nullptr;  // array of length >= count
    int count = 0;

    bool slot_is_stochastic(int b) const noexcept {
        if (!slots || b < 0 || b >= count) return false;
        return slots[b].is_stochastic();
    }
    bool any_stochastic(int B_local) const noexcept {
        if (!slots || B_local <= 0 || count <= 0) return false;
        const int n = std::min(B_local, count);
        for (int b = 0; b < n; ++b) {
            if (slots[b].is_stochastic()) return true;
        }
        return false;
    }
};

inline constexpr uint64_t dsv41_batch_stoch_slot_seed(uint64_t sp_seed, int32_t in_pos) noexcept {
    return sp_seed ^ (uint64_t(in_pos) * 0x9e3779b97f4a7c15ull);
}

// Single-SSOT RPC slot parameter builder: depends ONLY on shared-memory SpecDecodeSlotDesc fields
// so all 4 TP ranks in a DP group construct bit-identical drafting parameters and seeds.
inline Dsv41BatchStochSlotParams dsv41_make_rpc_batch_stoch_slot(bool slot_active,
                                                                 bool is_prefill,
                                                                 bool has_pre_draft,
                                                                 float temperature,
                                                                 int32_t top_k,
                                                                 float top_p,
                                                                 uint64_t sp_seed,
                                                                 int32_t in_pos) noexcept {
    Dsv41BatchStochSlotParams p{};
    if (slot_active && !is_prefill && !has_pre_draft &&
        std::isfinite(temperature) && temperature > 1e-4f) {
        p.temperature = temperature;
        p.top_k = top_k;
        p.top_p = top_p;
        p.seed = dsv41_batch_stoch_slot_seed(sp_seed, in_pos);
        p.greedy = false;
    } else {
        p.greedy = true;
    }
    return p;
}

inline void dsv41_pack_batch_stoch_params_row(float* row64, const Dsv41BatchStochSlotParams& p) noexcept {
    std::memset(row64, 0, 64u * sizeof(float));
    const bool eff_greedy = !p.is_stochastic();
    const float inv_t = eff_greedy ? 0.0f : (1.0f / p.temperature);
    const int32_t top_k = (p.top_k > 0) ? p.top_k : 0;
    const float top_p = (std::isfinite(p.top_p) && p.top_p > 0.0f && p.top_p < 1.0f) ? p.top_p : 1.0f;
    const float cut_n = (std::isfinite(p.cut_n) && p.cut_n > 0.0f) ? p.cut_n : 20.0f;
    const uint32_t flags = (eff_greedy ? kDsv41BatchStochFlagGreedy : 0u) |
                           (p.use_seed_rng ? kDsv41BatchStochFlagUseSeedRng : 0u);
    const uint32_t slo = uint32_t(p.seed & 0xffffffffull);
    const uint32_t shi = uint32_t((p.seed >> 32) & 0xffffffffull);
    row64[0] = inv_t;
    std::memcpy(&row64[1], &top_k, 4u);
    row64[2] = top_p;
    row64[3] = cut_n;
    for (int s = 0; s < kDsv41BatchStochBlockSteps; ++s) {
        float u = p.u5[s];
        if (!std::isfinite(u) || u < 0.0f) u = 0.0f;
        if (u >= 1.0f) u = 0.99999994f;
        row64[4 + s] = u;
    }
    std::memcpy(&row64[9], &flags, 4u);
    std::memcpy(&row64[10], &slo, 4u);
    std::memcpy(&row64[11], &shi, 4u);
}

inline void dsv41_unpack_markov_top192_q_dist(const float* prob192,
                                              const int32_t* id192,
                                              DraftSparseDist& out) {
    out.entries.clear();
    if (!prob192 || !id192) return;
    double sum = 0.0;
    out.entries.reserve(kDsv41BatchStochTopK);
    for (int i = 0; i < kDsv41BatchStochTopK; ++i) {
        const int32_t id = id192[i];
        const float p = prob192[i];
        if (id < 0 || !(p > 0.0f) || !std::isfinite(p)) break;
        out.entries.emplace_back(id, p);
        sum += double(p);
    }
    if (out.entries.empty() || !(sum > 0.0)) {
        out.entries.clear();
        return;
    }
    if (std::abs(sum - 1.0) > 1.0e-6) {
        const double inv_s = 1.0 / sum;
        for (auto& e : out.entries) e.second = float(double(e.second) * inv_s);
    }
    std::sort(out.entries.begin(), out.entries.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    // Defensive dedup merge in case of duplicate token IDs so lower_bound lookup is always exact.
    size_t wr = 0u;
    for (size_t i = 0u; i < out.entries.size(); ++i) {
        if (wr > 0u && out.entries[wr - 1u].first == out.entries[i].first) {
            out.entries[wr - 1u].second += out.entries[i].second;
        } else {
            out.entries[wr++] = out.entries[i];
        }
    }
    out.entries.resize(wr);
}

// Strict-aliasing-safe byte-buffer wrapper for PDMA D2H readback of contiguous [cand_prob, cand_id].
inline void dsv41_unpack_markov_top192_q_dist_bytes(const uint8_t* prob192_bytes,
                                                    const uint8_t* id192_bytes,
                                                    DraftSparseDist& out) {
    if (!prob192_bytes || !id192_bytes) {
        out.entries.clear();
        return;
    }
    float prob192[kDsv41BatchStochTopK];
    int32_t id192[kDsv41BatchStochTopK];
    std::memcpy(prob192, prob192_bytes, sizeof(prob192));
    std::memcpy(id192, id192_bytes, sizeof(id192));
    dsv41_unpack_markov_top192_q_dist(prob192, id192, out);
}

struct Dsv41DraftResult {
    std::vector<int32_t> draft_tokens;           // size B_local * 5 (5 proposed tokens d0..d4 per local stream)
    std::vector<float> conf_probs;               // optional size B_local * 5 (per-step mtp2.conf.proj sigmoid confidences)
    std::vector<DraftSparseDist> batch_q_dists;  // empty on greedy path; size B_local * 5 when batch stochastic ran
    std::vector<uint8_t> batch_slot_is_stoch;    // empty on greedy path; size B_local (1 = slot b has batch_q_dists[b*5..])
    bool is_tree = false;                        // true when C1 emitted S=6 Top-2 Root Tree [rA, a1, a2, rB, b1]
    double draft_ms = 0.0;

    // Convenience accessor for linear stochastic verification:
    // returns nullptr for greedy slots / greedy path and &batch_q_dists[b * 5] for stochastic slots.
    const DraftSparseDist* slot_q_dists(int b) const noexcept {
        if (b < 0 || size_t(b) >= batch_slot_is_stoch.size() || !batch_slot_is_stoch[size_t(b)]) return nullptr;
        const size_t off = size_t(b) * 5u;
        if (off + 5u > batch_q_dists.size()) return nullptr;
        return batch_q_dists.data() + off;
    }
};

// Single-SSOT RPC q_dists selector shared across all 3 verify_linear_*_cpu call sites:
// masks out Prompt Lookup (`has_pre_draft`) slots to nullptr (Dirac verification).
inline const DraftSparseDist* dsv41_select_slot_q_dists(bool has_pre_draft,
                                                        const Dsv41DraftResult& dr,
                                                        int local_idx) noexcept {
    return has_pre_draft ? nullptr : dr.slot_q_dists(local_idx);
}

}  // namespace g2m
