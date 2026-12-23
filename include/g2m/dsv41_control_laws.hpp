// DeepSeek-V4.1-Flash Layer-3 control laws & geometry-specific policies.
// Split from phase4a_control_laws.hpp during Stage M0 S2 refactoring; includes L2 serving_control_laws.hpp.
#pragma once

#include "g2m/compact_kv_codec.hpp"
#include "g2m/kv_pages.hpp"
#include "g2m/scal_ring.hpp"
#include "g2m/serving_control_laws.hpp"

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

// Cross-rank CL-5 -> F2 lockstep consensus helper (OR-reduction across all ranks after coord.barrier()).
inline bool cl5_f2_any_rank_degraded(const uint8_t* rank_votes, int world_size) noexcept {
    if (!rank_votes || world_size <= 0) return false;
    for (int r = 0; r < world_size; ++r) {
        if (rank_votes[r] != 0u) return true;
    }
    return false;
}

inline int k_fold_for_batch(int B_local) {
    if (B_local <= 0) {
        throw std::invalid_argument("dsv41: invalid B_local=" + std::to_string(B_local) + " for k_fold_for_batch");
    }
    if (B_local <= 16) return 6;
    if (B_local <= 32) return 3;
    if (B_local <= 64) return 2;
    throw std::invalid_argument("dsv41: unsupported B_local=" + std::to_string(B_local) + " for k_fold_for_batch");
}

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
    if (B_local != 2 && B_local != 4 && B_local != 8 && B_local != 16 && B_local != 32) {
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

// Map verify k_ver in {6,3,2,1,4} -> idx_mme_dp_seg_[k_idx] slot in [0..4] (-1 if unsupported).
inline constexpr int dp_mme_idx_k_index(int k_ver) noexcept {
    switch (k_ver) {
        case 6: return 0;
        case 3: return 1;
        case 2: return 2;
        case 1: return 3;
        case 4: return 4;
        default: return -1;
    }
}

inline constexpr uint32_t pack_slot_fold(int k_ver, int slot_base = 0, int t0 = 0) noexcept {
    return (uint32_t(k_ver) & 0xffu) | ((uint32_t(slot_base) & 0xffu) << 8) | ((uint32_t(t0) & 0xffffu) << 16);
}


// CL-3 & CL-4 constants (zero new tuning switches).
struct BorrowAndParkPolicy {
    static constexpr int    kMaxConcurrentTimeoutRemap = 1;
    static constexpr double kSoloExpandIdleMs          = 500.0;
    static constexpr double kParkGraceMs               = 100.0;
    static constexpr double kMinParkProtectSec         = 2.0;
    static constexpr double kStageQueueTimeoutSec      = 10.0;
    static constexpr int    kShortResumeDeltaCap       = 2048;
    static constexpr int    kCompactRemapMinTotal      = 16384;
    static constexpr int    kWrappedResumeStageMinDelta = 128;
    static constexpr int    kMultiDpParkRadixSlack      = 64;

    // Dual-mode continuation prefill predicate (ICD-1 §3 / RFC P1-1):
    //   - Short continuation (start_pos > 0 && delta_len < 2048 && total > 16384) -> compact remap (0 big page borrow)
    //   - Cold prefill > 16384 or long continuation (delta_len >= 2048) -> full-resident PrefillStage
    static constexpr bool should_borrow_prefill_stage(int start_pos, int delta_len) {
        const int total = start_pos + delta_len;
        if (total <= kCompactRemapMinTotal) return false;  // fits inside normal compact/solo path or small chunk
        if (start_pos > 0 && delta_len < kShortResumeDeltaCap) return false;
        return true;
    }

    // Issue #5 P0-1 (Option A): zero-Synapse pure helpers for bounded multi-DP resume slices and for
    // preferring Radix restore over multi-DP ResumeParked when park_delta would need many small slices.
    static constexpr int dp_resume_slice_cap(int decode_linear_cap) {
        const int raw = (decode_linear_cap / 512) & ~1;
        return (raw < 2) ? 2 : ((raw > 16) ? 16 : raw);
    }

    static constexpr bool should_prefer_radix_over_multi_dp_park(
        bool single_dp, bool host_kv_offload_enabled, bool park_found,
        int prompt_len, int park_resume_pos, int radix_hit_len,
        int decode_linear_cap, int min_radix_block = 256) {
        if (single_dp || !host_kv_offload_enabled || !park_found) return false;
        const int park_delta = prompt_len - park_resume_pos;
        if (park_delta <= dp_resume_slice_cap(decode_linear_cap)) return false;
        const int slack_min = park_resume_pos - kMultiDpParkRadixSlack;
        const int min_hit = (slack_min > min_radix_block) ? slack_min : min_radix_block;
        return radix_hit_len >= min_hit;
    }

    // Issue #5 P1-2: Promote multi-DP ResumeParked slot to replicated dummy_slot + PrefillStage
    // when delta exceeds dp_resume_slice_cap (even with --prefix-cache-mb 0 or evicted Radix).
    static constexpr bool should_promote_multi_dp_park_to_dummy(
        bool single_dp, bool host_kv_offload_enabled, bool resumed_from_park,
        int prompt_len, int park_resume_pos, int decode_linear_cap,
        int min_radix_block = 256) {
        if (single_dp || !host_kv_offload_enabled || !resumed_from_park) return false;
        if (park_resume_pos < min_radix_block || (park_resume_pos & 1) != 0) return false;
        return (prompt_len - park_resume_pos) > dp_resume_slice_cap(decode_linear_cap);
    }

    // Phase 4A W2 three-region prefill staging predicate (Issue #5 P0 fast-fix Option A):
    //   - Cold/resume fitting inside Decode HBM cap (total <= decode_hbm_cap): stays in Decode (0 borrow, 0 remap)
    //   - Exceeds PrefillStage capacity (total > stage_max_seq): stays in Decode remap (cannot fit stage)
    //   - Cold prefill > decode_hbm_cap (start_pos == 0): borrows PrefillStage
    //   - Any continuation crossing or starting at/beyond R_dec (total > decode_hbm_cap && delta_len >= 128):
    //     borrows PrefillStage upfront (handles start_pos == R_dec and 64K-straddling deltas cleanly)
    //   - Short tail continuation (delta_len < 128): stays in Decode remap (avoids stage upload)
    static constexpr bool should_borrow_prefill_stage_w2(int start_pos, int delta_len,
                                                         int decode_hbm_cap, int stage_max_seq) {
        if (stage_max_seq <= 0 || delta_len <= 0) return false;
        const int total = start_pos + delta_len;
        if (total <= decode_hbm_cap || total > stage_max_seq) return false;
        if (start_pos == 0) return true;
        if ((start_pos >= decode_hbm_cap || total > decode_hbm_cap) &&
            delta_len >= kWrappedResumeStageMinDelta) return true;
        return delta_len >= kShortResumeDeltaCap;
    }

    // Phase 4A W2: When host_offload is active in Decode (not PrefillStage) and PrefillStage cannot be
    // borrowed/upgraded (no stage or total > stage_max_seq), force bounded dyn_cap chunks once the next
    // chunk would leave linear Decode residency (prevents pf128/pf256/SP4 single-batch R_dec overflow).
    static constexpr bool should_force_dyn_no_stage_w2(bool host_offload_enabled, bool in_stage,
                                                       bool has_stage, int total, int stage_max_seq,
                                                       int cur_off, int min_chunk_tokens,
                                                       int hbm_r1, int hbm_r2, bool all_identity_resident,
                                                       int idx_topk = 512) {
        if (!host_offload_enabled || in_stage) return false;
        if (has_stage && total <= stage_max_seq) return false;
        const int min_hbm = (hbm_r1 < hbm_r2) ? hbm_r1 : hbm_r2;
        if (min_hbm >= min_chunk_tokens * idx_topk) return false;
        // While strictly linear within Decode HBM cap (no wrap yet), fast prefill plans cannot overflow.
        if (all_identity_resident && cur_off + min_chunk_tokens <= hbm_r1 &&
            ((cur_off + min_chunk_tokens) >> 1) <= hbm_r2) {
            return false;
        }
        return true;
    }
};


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
// Phase 5 Wave 1.2: AdaptiveHbmBudgetSolver (pure, deterministic, 0 new env vars)
// ============================================================================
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

    auto eval_cfg = [&](bool offload, bool paged, int r_dec, int h) -> EvalResult {
        EvalResult r{};
        const bool eff_paged = paged && offload && in.compact_idx;
        r.stream_mir = stream_mir_for(eff_paged);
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
                             const std::string& reason) -> AdaptiveHbmBudgetDecision {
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
            return make_decision(false, false, 0, h_best, best_ev, "auto_offload0_hbm_resident");
        }
    }

    // Priority 2: Host-KV offload (paged=1 unless --kv-paged 0) with R_dec priority over hbmL > h_floor_rec.
    const bool use_paged = (in.explicit_kv_paged == 0) ? false : in.compact_idx;
    std::vector<int> r_cands;
    if (in.explicit_host_kv_hbm_rows > 0) {
        r_cands.push_back(validate_host_kv_hbm_rows(in.explicit_host_kv_hbm_rows));
    } else {
        static constexpr int kRDecLadder[4] = {4096, 16384, 32768, 65536};
        for (int r : kRDecLadder) {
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
    const int min_viable_frames = std::min(
        KvGeometry::kMaxSingleBankFrames,
        std::max(min_frames_hard, stage_plus_idx));
    const int healthy_pool_floor_eff = (in.explicit_host_offload < 0)
                                           ? std::min(AdaptiveHbmBudgetInput::kHealthyPoolFramesFloor,
                                                      S * KvGeometry::pages_for_tokens(in.max_seq_len) + stage_plus_idx)
                                           : AdaptiveHbmBudgetInput::kHealthyPoolFramesFloor;
    const int healthy_pool_frames = std::min(
        KvGeometry::kMaxSingleBankFrames,
        std::max({healthy_pool_floor_eff, stage_plus_idx + 2 * S, min_viable_frames}));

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
    if (h_pinned < 0) {
        const int step2b_frame_floor =
            (best_ev.frames >= healthy_pool_frames) ? healthy_pool_frames : best_ev.frames;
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

    std::string reason = offload_auto ? "auto_offload1_" : "explicit_offload1_";
    reason += use_paged ? "paged_" : "unpaged_";
    reason += (in.explicit_host_kv_hbm_rows > 0) ? "pinned_rdec" : "rdec_priority";
    if (stepped_down_to_hard) reason += "_h_floor_hard";
    return make_decision(true, use_paged, r_best, h_cur, best_ev, reason);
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

// Strictly-before-turn-end prompt snapshot position (Gaudi2-dsv41 010d8c6):
// Even position strictly < plen so exact retry & Turn-2 thinking mode always leave >=1 live tail token
// and never snapshot across an uncommitted turn boundary. Returns 0 if plen < min_pos + 1.
inline constexpr int strict_prompt_save_pos(int plen, int min_pos = 256) noexcept {
    if (plen <= min_pos) return 0;
    const int p = (plen - 1) & ~1;
    return (p >= min_pos) ? p : 0;
}

// Should mid-decode trigger an automatic SWA-wraparound deferred-prompt flush?
// Triggers once when `kv_seq_len - target_pos` enters [swa_flush_margin .. max_headroom]:
//   - Default `max_headroom = 122` matches compact-SWA exact safe margin `256 - kSwaActRows(134) = 122`
//     (so all 134 exported SWA rows [target_pos - 134 .. target_pos) remain strictly un-overwritten!).
//   - Default `swa_flush_margin = 104` leaves 18-token runway before 122 so even a T=12 lookup step (+12 tok)
//     from 103 lands at 115 <= 122 without skipping the flush window or corrupting SWA rows.
inline constexpr bool should_flush_prefix_before_swa_wrap(
    int kv_seq_len, int target_pos, int last_saved_pos,
    int swa_flush_margin = 104, int max_headroom = 122, int min_pos = 256) noexcept {
    if (target_pos < min_pos || target_pos <= last_saved_pos) return false;
    if (kv_seq_len < target_pos) return false;
    const int diff = kv_seq_len - target_pos;
    return diff >= swa_flush_margin && diff <= max_headroom;
}

// ============================================================================
// Phase 7 W2.3: Elastic Decode Page & Host-KV Reservation Policy (max_tokens=262144)
// ============================================================================
// Decouples logical `max_tokens` cap (e.g. DeepSeek-V4.1-Flash-1214 official 262,144) from
// eager admission-time page/host reservations:
//   - For max_tokens <= kInitialDecodeHeadroom (8192): identical to full prompt+max_tokens reservation.
//   - For large max_tokens (e.g. 262,144): reserves `prompt + 8192` (1 full ratio-1 page of decode
//     headroom) at admission and grows elastically in 8192-token chunks before `pos + kGrowTriggerMargin`
//     crosses the reserved ceiling, with proactive Parked-slot LRU reclaim and fail-closed graceful
//     `finish_reason="length"` termination if live frames truly exhaust.
struct DecodeReservePolicy {
    static constexpr int kInitialDecodeHeadroom = 8192;  // 1 full ratio-1 page (kPageRows)
    static constexpr int kGrowStepTokens        = 8192;  // amortizes CMD_KV_RESERVE to 1/8192 tok
    static constexpr int kGrowTriggerMargin     = 576;   // > KvGeometry::kLookaheadRows(512) + kVerifyMax(12) + 4

    static constexpr int target_total_tokens(int prompt_len, int max_tokens, int gen_seq_cap) noexcept {
        if (gen_seq_cap <= 0) return 0;
        const int64_t sum = int64_t(std::max(0, prompt_len)) + int64_t(std::max(1, max_tokens));
        return (sum > int64_t(gen_seq_cap)) ? gen_seq_cap : int(sum);
    }

    static constexpr int min_required_tokens(int prompt_len, int gen_seq_cap) noexcept {
        if (gen_seq_cap <= 0) return 0;
        const int64_t sum = int64_t(std::max(0, prompt_len)) + 1;
        return (sum > int64_t(gen_seq_cap)) ? gen_seq_cap : int(sum);
    }

    // Returns initial token reservation for admission, or 0 if even `prompt_len + 1` exceeds `total_frames`
    // (fail-closed unservable). Clamps headroom cleanly if `prompt + 8192` would exceed a tight pool while
    // `prompt + 1` still fits.
    static constexpr int initial_reserve_tokens(int prompt_len, int max_tokens, int gen_seq_cap,
                                                int total_frames = 0) noexcept {
        const int target = target_total_tokens(prompt_len, max_tokens, gen_seq_cap);
        const int min_req = min_required_tokens(prompt_len, gen_seq_cap);
        if (target <= 0 || min_req <= 0) return 0;
        if (total_frames > 0 && KvGeometry::pages_for_tokens(min_req) > total_frames) {
            return 0;  // fail-closed: prompt + 1 token physically exceeds entire page pool
        }
        const int64_t want64 = int64_t(std::max(0, prompt_len)) + int64_t(kInitialDecodeHeadroom);
        int desired = (want64 < int64_t(target)) ? int(want64) : target;
        if (desired < min_req) desired = min_req;
        if (total_frames > 0 && KvGeometry::pages_for_tokens(desired) > total_frames) {
            // Binary-search largest reservation in [min_req .. desired] that fits within `total_frames`.
            int lo = min_req;
            int hi = desired;
            while (lo < hi) {
                const int mid = lo + (hi - lo + 1) / 2;
                if (KvGeometry::pages_for_tokens(mid) <= total_frames) lo = mid;
                else hi = mid - 1;
            }
            desired = lo;
        }
        return desired;
    }

    static constexpr bool needs_growth(int cur_pos, int reserved_tokens, int target_total) noexcept {
        if (reserved_tokens <= 0 || reserved_tokens >= target_total) return false;
        return (cur_pos + kGrowTriggerMargin) >= reserved_tokens;
    }

    static constexpr int next_reserve_tokens(int cur_pos, int reserved_tokens, int target_total) noexcept {
        const int base = std::max(reserved_tokens, cur_pos + kGrowTriggerMargin);
        const int64_t next64 = int64_t(base) + int64_t(kGrowStepTokens);
        return (next64 > int64_t(target_total)) ? target_total : int(next64);
    }

    static constexpr int minimal_step_reserve_tokens(int cur_pos, int seq_guard, int target_total) noexcept {
        const int step = std::max(16, seq_guard) + 16;
        const int64_t next64 = int64_t(std::max(0, cur_pos)) + int64_t(step);
        return (next64 > int64_t(target_total)) ? target_total : int(next64);
    }

    // Safe single-step decode guard covering both standard DSpark (k_ver=6..8) and C1 T=12 PromptLookup (k_ver=12).
    static constexpr int safe_step_guard(int seq_guard) noexcept {
        return (seq_guard > 12) ? seq_guard : 12;
    }

    // Largest token count in [0 .. target_total] whose KvGeometry::pages_for_tokens(tok) <= max_pages.
    // Allows zero-RPC advance to the already-reserved page ceiling and exact partial-page clamping
    // when a full +8192 step needs more frames than currently available.
    static constexpr int max_tokens_for_pages(int max_pages, int target_total) noexcept {
        if (target_total <= 0 || max_pages <= 0) return 0;
        if (KvGeometry::pages_for_tokens(target_total) <= max_pages) return target_total;
        int lo = 0;
        int hi = target_total;
        while (lo < hi) {
            const int mid = lo + (hi - lo + 1) / 2;
            if (KvGeometry::pages_for_tokens(mid) <= max_pages) lo = mid;
            else hi = mid - 1;
        }
        return lo;
    }

    // Clamp `desired_toks` to the largest token reservation in [old_toks .. desired_toks]
    // that fits `avail_total_pages` (when paged) and `avail_host_add_toks` (when host-budgeted).
    // Returns `old_toks` if no forward reservation progress can be made right now.
    static constexpr int clamped_growth_tokens(int old_toks, int desired_toks,
                                               bool paged_enabled, int avail_total_pages,
                                               bool host_budgeted, int avail_host_add_toks) noexcept {
        if (desired_toks <= old_toks) return old_toks;
        int lim = desired_toks;
        if (paged_enabled) {
            const int pg_lim = max_tokens_for_pages(avail_total_pages, desired_toks);
            if (pg_lim < lim) lim = pg_lim;
        }
        if (host_budgeted) {
            const int64_t h_lim64 = int64_t(old_toks) + int64_t(std::max(0, avail_host_add_toks));
            const int h_lim = (h_lim64 > int64_t(desired_toks)) ? desired_toks : int(h_lim64);
            if (h_lim < lim) lim = h_lim;
        }
        return (lim > old_toks) ? lim : old_toks;
    }
};

// Phase 8 W1.3: Deterministic per-stream unbiased truncated-geometric EWMA + per-depth γ/γ³ survival
// throughput-ratio (E[N]/C(N)) dual-hysteresis adaptive tree-budget controller (ZERO new G2M_* env vars!).
//
// Mathematical unbiasedness:
//   Let a_t = committed_t - 1 in [0, d_t] be accepted draft tokens with available tree depth d_t >= 1,
//   and c_t = 1[a_t >= d_t] be the right-censoring indicator.
//   Updating S <- gamma * S + a_t and M <- gamma * M + (a_t + (1 - c_t)) satisfies:
//     E[a_t] / E[a_t + (1 - c_t)] == p   identically for every geometric acceptance rate p in (0, 1)
//     and every truncation depth d_t >= 1!
//
// Per-depth survival with accelerated untested-tail decay (Apache-2.0 vllm-sm80 pattern) & E[N]/C(N):
//   - Tested depths k < min(a_t + 1, d_t) decay by kSurvGamma (0.95); untested tail depths decay by
//     kSurvGamma^3 (0.857375) so stale deep-position history never locks out regime transitions.
//   - Evaluates throughput ratio R_8_6 = (E_hat(8) / E_hat(6)) / (C_hat(8) / C_hat(6)) against silicon-
//     calibrated + online EMA step costs C(N) across (is_4c, ctx_pos >= 32768, temperature), expanding
//     6 -> 8 only when R_8_6 >= 1.015 for >= kMinDwell steps and shrinking 8 -> 6 when R_8_6 <= 0.985.
//   - Hard 4-card cap: max_n_cap is strictly clamped to <= 8 when `is_4c == true` (NEVER enables N=12 on 4c!).
struct SpecTreeAdaptiveController {
    static constexpr double kGamma       = 0.85;
    static constexpr double kPriorM0     = 4.0;
    static constexpr double kPriorP0     = 0.50;
    static constexpr double kSurvGamma   = 0.95;
    static constexpr double kSurvGamma3  = kSurvGamma * kSurvGamma * kSurvGamma;  // 0.857375
    static constexpr double kSurvPriorW  = 1.5;
    static constexpr double kCostEmaA    = 0.15;
    static constexpr double kThrUpRatio  = 1.015;
    static constexpr double kThrDnRatio  = 0.985;
    static constexpr double kExpand12Lo  = 0.55;
    static constexpr double kShrink12Lo  = 0.45;
    static constexpr double kExpand12Hi  = 0.82;
    static constexpr double kShrink12Hi  = 0.88;
    static constexpr int    kLongCtxPos  = 32768;
    static constexpr int    kMinDwell    = 3;

    double ewma_s = kPriorP0 * kPriorM0;
    double ewma_m = kPriorM0;
    double surv_num[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double surv_den[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double c_ema_6 = 0.0;
    double c_ema_8 = 0.0;
    int c_cnt_6 = 0;
    int c_cnt_8 = 0;
    int c_pos_6 = 0;
    int c_pos_8 = 0;
    int c_ema_bucket = -1;
    bool is_4c_cfg = false;
    int current_n = 6;
    int last_dispatched_n = 0;
    int max_n_cap = 6;
    bool allow_n8 = false;
    bool allow_n12 = false;
    int dwell_up = 0;
    int dwell_dn = 0;
    uint64_t steps_n6 = 0;
    uint64_t steps_n8 = 0;
    uint64_t steps_n12 = 0;

    static constexpr int cost_bucket_for_pos(int ctx_pos) noexcept {
        return (ctx_pos < 16384) ? 0 : ((ctx_pos < 65536) ? 1 : 2);
    }

    void configure(bool is_4c, bool enable_n8, bool enable_n12) noexcept {
        is_4c_cfg = is_4c;
        allow_n8 = enable_n8;
        allow_n12 = (!is_4c) && enable_n8 && enable_n12;
        max_n_cap = allow_n12 ? 12 : (allow_n8 ? 8 : 6);
        if (is_4c && max_n_cap > 8) max_n_cap = 8;
        reset();
    }

    void reset() noexcept {
        ewma_s = kPriorP0 * kPriorM0;
        ewma_m = kPriorM0;
        for (int k = 0; k < 5; ++k) {
            surv_num[k] = 0.0;
            surv_den[k] = 0.0;
        }
        c_ema_6 = 0.0;
        c_ema_8 = 0.0;
        c_cnt_6 = 0;
        c_cnt_8 = 0;
        c_pos_6 = 0;
        c_pos_8 = 0;
        c_ema_bucket = -1;
        current_n = 6;
        last_dispatched_n = 0;
        dwell_up = 0;
        dwell_dn = 0;
        steps_n6 = 0;
        steps_n8 = 0;
        steps_n12 = 0;
    }

    double p_hat() const noexcept {
        if (ewma_m <= 1e-12) return kPriorP0;
        const double p = ewma_s / ewma_m;
        return (p < 0.0) ? 0.0 : ((p > 1.0) ? 1.0 : p);
    }

    double depth_survival(int k) const noexcept {
        if (k < 0 || k >= 5) return p_hat();
        const double p = p_hat();
        const double s = (surv_num[k] + kSurvPriorW * p) / (surv_den[k] + kSurvPriorW);
        return (s < 0.0) ? 0.0 : ((s > 1.0) ? 1.0 : s);
    }

    int target_n() const noexcept { return current_n; }

    void record_dispatch(int n_used) noexcept {
        last_dispatched_n = (n_used >= 12) ? 12 : ((n_used >= 8) ? 8 : 6);
        if (n_used >= 12) ++steps_n12;
        else if (n_used >= 8) ++steps_n8;
        else ++steps_n6;
    }

    // Silicon-calibrated step-time cost priors C(6) & C(8) (ms) from Wave 1 8c/4c 4K/120K profiling.
    double prior_step_ms(int n, bool is_long) const noexcept {
        if (is_4c_cfg) {
            if (n >= 8) return is_long ? 26.9 : 23.1;
            return is_long ? 24.8 : 21.2;
        }
        if (n >= 8) return is_long ? 22.7 : 18.6;
        return is_long ? 21.0 : 17.4;
    }

    // Throughput ratio R_8_6 = (E_hat(8) / E_hat(6)) / (C_hat(8) / C_hat(6)).
    // Note: N=8 fits a full depth-5 trunk PLUS 2 branch slots (whereas N=6 must trade depth-5 for any branch),
    // so high-accept code/math (p = 0.70..0.88) retains full branch_opp=1.0 and only shrinks on true ceiling
    // saturation (p > 0.93) or low acceptance (p < 0.25).
    double eval_n8_throughput_ratio(float eff_temp, bool is_long, int cur_ctx_pos = 0) const noexcept {
        const double p = p_hat();
        double p_chain5 = 1.0;
        for (int k = 0; k < 5; ++k) p_chain5 *= depth_survival(k);
        const double p_cap = (p > 0.88) ? 0.88 : p;
        const double raw_opp = (1.0 - p_chain5) * (p_cap / 0.45);
        const double branch_opp = (raw_opp > 1.0) ? 1.0 : ((raw_opp < 0.0) ? 0.0 : raw_opp);

        double g0 = 0.120;
        if (is_4c_cfg) {
            if (is_long) g0 = (eff_temp > 1e-4f) ? 0.030 : 0.050;
            else if (eff_temp > 1e-4f) g0 = 0.035;
            else g0 = 0.120;
        } else {
            if (is_long) g0 = (eff_temp > 0.85f) ? 0.030 : 0.072;
            else if (eff_temp > 0.85f) g0 = 0.045;
            else if (eff_temp > 1e-4f) g0 = 0.115;
            else g0 = 0.120;
        }
        const double gain_ratio = 1.0 + g0 * branch_opp;

        const double c6_p = prior_step_ms(6, is_long);
        const double c8_p = prior_step_ms(8, is_long);
        double cost_ratio = c8_p / c6_p;
        const int cur_bkt = cost_bucket_for_pos(cur_ctx_pos);
        const int pos_gap = (c_pos_8 >= c_pos_6) ? (c_pos_8 - c_pos_6) : (c_pos_6 - c_pos_8);
        if (c_ema_bucket == cur_bkt && c_cnt_6 >= 3 && c_cnt_8 >= 3 && c_ema_6 > 1.0 && pos_gap <= 8192) {
            const double meas = c_ema_8 / c_ema_6;
            cost_ratio = (meas < 1.03) ? 1.03 : ((meas > 1.20) ? 1.20 : meas);
        }
        return gain_ratio / cost_ratio;
    }

    // Update unbiased truncated-geometric EWMA, γ/γ³ per-depth survival, and online C(N) EMA
    // after a step commits `n_emit` tokens (1..d_avail+1) on a tree of max depth `max_avail_depth` (1..5).
    int observe(int n_emit, int max_avail_depth, bool is_stochastic = false,
                float temperature = 0.0f, int ctx_pos = 0, double step_ms = 0.0) noexcept {
        const int d_t = (max_avail_depth < 1) ? 1 : ((max_avail_depth > 5) ? 5 : max_avail_depth);
        const int a_raw = (n_emit > 1) ? (n_emit - 1) : 0;
        const int a_t = (a_raw > d_t) ? d_t : a_raw;
        const int c_t = (a_t >= d_t) ? 1 : 0;

        ewma_s = kGamma * ewma_s + double(a_t);
        ewma_m = kGamma * ewma_m + double(a_t + (1 - c_t));

        const int tested = (a_t + 1 < d_t) ? (a_t + 1) : d_t;
        for (int k = 0; k < 5; ++k) {
            if (k < tested) {
                const double hit = (k < a_t) ? 1.0 : 0.0;
                surv_num[k] = kSurvGamma * surv_num[k] + hit;
                surv_den[k] = kSurvGamma * surv_den[k] + 1.0;
            } else {
                // Untested tail positions decay by γ^3 so stale history never locks out recovery!
                surv_num[k] *= kSurvGamma3;
                surv_den[k] *= kSurvGamma3;
            }
        }

        const bool is_long = (ctx_pos >= kLongCtxPos);
        const int cur_bkt = cost_bucket_for_pos(ctx_pos);
        const int obs_n = (last_dispatched_n > 0) ? last_dispatched_n : current_n;
        last_dispatched_n = 0;
        if (step_ms > 0.5) {
            if (c_ema_bucket != cur_bkt) {
                c_ema_6 = 0.0;
                c_ema_8 = 0.0;
                c_cnt_6 = 0;
                c_cnt_8 = 0;
                c_pos_6 = 0;
                c_pos_8 = 0;
                c_ema_bucket = cur_bkt;
            }
            const double p_ms = prior_step_ms(obs_n, is_long);
            // Ignore cold-compile / GC outlier spikes (>2.2x prior) so first wide compile never poisons C_ema!
            if (step_ms >= 0.5 * p_ms && step_ms <= 2.2 * p_ms) {
                if (obs_n == 6) {
                    c_ema_6 = (c_cnt_6 == 0) ? step_ms : ((1.0 - kCostEmaA) * c_ema_6 + kCostEmaA * step_ms);
                    ++c_cnt_6;
                    c_pos_6 = ctx_pos;
                } else if (obs_n == 8) {
                    c_ema_8 = (c_cnt_8 == 0) ? step_ms : ((1.0 - kCostEmaA) * c_ema_8 + kCostEmaA * step_ms);
                    ++c_cnt_8;
                    c_pos_8 = ctx_pos;
                }
            }
        }

        if (!allow_n8 || max_n_cap <= 6) {
            current_n = 6;
            dwell_up = 0;
            dwell_dn = 0;
            return current_n;
        }

        const float eff_temp = is_stochastic ? ((temperature > 1e-4f) ? temperature : 0.7f) : 0.0f;
        const double p = p_hat();
        const double r86 = eval_n8_throughput_ratio(eff_temp, is_long, ctx_pos);

        if (current_n == 6) {
            if (r86 >= kThrUpRatio) {
                ++dwell_up;
                dwell_dn = 0;
                if (dwell_up >= kMinDwell) {
                    current_n = 8;
                    dwell_up = 0;
                }
            } else {
                dwell_up = 0;
            }
        } else if (current_n == 8) {
            if (r86 <= kThrDnRatio) {
                ++dwell_dn;
                dwell_up = 0;
                if (dwell_dn >= kMinDwell) {
                    current_n = 6;
                    dwell_dn = 0;
                }
            } else if (allow_n12 && max_n_cap >= 12 && !is_long && eff_temp <= 1e-4f &&
                       p >= kExpand12Lo && p <= kExpand12Hi) {
                ++dwell_up;
                dwell_dn = 0;
                if (dwell_up >= kMinDwell) {
                    current_n = 12;
                    dwell_up = 0;
                }
            } else {
                dwell_up = 0;
                dwell_dn = 0;
            }
        } else {  // current_n == 12
            if (!allow_n12 || max_n_cap < 12 || is_long || eff_temp > 1e-4f ||
                p < kShrink12Lo || p > kShrink12Hi) {
                ++dwell_dn;
                dwell_up = 0;
                if (dwell_dn >= kMinDwell) {
                    current_n = 8;
                    dwell_dn = 0;
                }
            } else {
                dwell_dn = 0;
            }
        }

        if (current_n > max_n_cap) current_n = max_n_cap;
        return current_n;
    }
};

// =================================================================================================
// Post-Phase 9 Stage P10-B2: Smart Dynamic N Selection with True Physical Bucket Shrinking
// =================================================================================================
// Uses Step-1b 135-point 50 MHz silicon-calibrated T_step(topo, B, K, ctx) tables + online
// outlier-filtered EMA refinement + unbiased right-censored truncated-geometric acceptance EWMA
// fused with auto-calibrated mtp2.conf draft confidence to maximize Jensen-exact batch throughput
//   TPS(K) = (sum_{s in active} E[acc_s(K)]) / T_step(topo, B, K, ctx)
// with ITL tie-break preference, hysteresis dwell, fail-closed code_pool headroom guard, and
// zero-lockout K=1 recovery probing.
//
// Pareto pruning proved on 135-point silicon sweep (Step 1b):
//   - K=4 is 100% strictly dominated across all 27 (topo, B, ctx) configs (pruned from Auto).
//   - K=2 is 0.00% loss to prune on all B=16 and 7/9 B=8 configs (pruned from Auto to save
//     3.01 MiB/K on 8c Track B and 688 KiB/K on 8c Track A / 4c Track C).
//   - B <= 2 maps all K to B_plan=2 (no verify shrinking -> pruned; keeps default K=6).
//   - Auto explores Pareto-optimal {K=1, K=3, K=6} (+ N=6 dynamic tree on 8c Track B B in {4,8}).

enum class DynKTopology : uint8_t {
    TrackB_8c = 0,  // 8-card DP8xEP8 (pure HBM, batch_tree supported for B in {4, 8})
    TrackA_8c = 1,  // 8-card DP2xTP4 (BF16 dense, paged KV)
    TrackC_4c = 2,  // 4-card TP4-Dense (1M C64 AUTO, hard code_pool <= 75 MiB)
};

enum class DynKMode : uint8_t {
    Auto   = 0,
    Off    = 1,
    Fixed1 = 2,
    Fixed2 = 3,
    Fixed3 = 4,
    Fixed4 = 5,
    Fixed6 = 6,
};

inline bool parse_dyn_k_mode(const std::string& s, DynKMode& out) noexcept {
    if (s == "auto")   { out = DynKMode::Auto;   return true; }
    if (s == "off")    { out = DynKMode::Off;    return true; }
    if (s == "fixed1") { out = DynKMode::Fixed1; return true; }
    if (s == "fixed2") { out = DynKMode::Fixed2; return true; }
    if (s == "fixed3") { out = DynKMode::Fixed3; return true; }
    if (s == "fixed4") { out = DynKMode::Fixed4; return true; }
    if (s == "fixed6") { out = DynKMode::Fixed6; return true; }
    return false;
}

inline const char* dyn_k_mode_name(DynKMode m) noexcept {
    switch (m) {
        case DynKMode::Auto:   return "auto";
        case DynKMode::Off:    return "off";
        case DynKMode::Fixed1: return "fixed1";
        case DynKMode::Fixed2: return "fixed2";
        case DynKMode::Fixed3: return "fixed3";
        case DynKMode::Fixed4: return "fixed4";
        case DynKMode::Fixed6: return "fixed6";
    }
    return "unknown";
}

// Per-request unbiased right-censored acceptance + mtp2.conf fusion tracker (+0 B HBM).
struct DynKSlotTracker {
    static constexpr double kGamma     = 0.80;   // Fast adaptation (~5-step half-life) for entropy shifts
    static constexpr double kSurvGamma = 0.85;
    static constexpr double kSurvG3    = kSurvGamma * kSurvGamma * kSurvGamma;
    static constexpr double kPriorS    = 1.10;   // Weak neutral prior p_0 = 0.55 (allows rapid low/high move)
    static constexpr double kPriorM    = 2.00;
    static constexpr double kConfAlpha = 0.35;
    static constexpr double kBiasAlpha = 0.15;

    double ewma_s = kPriorS;
    double ewma_m = kPriorM;
    double surv_num[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double surv_den[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

    double ewma_conf_p = 0.55;
    double conf_bias_ema = 0.0;  // Online calibration offset: E[p_emp - p_conf]
    uint32_t emp_obs = 0;
    uint32_t conf_obs = 0;
    bool has_last_conf = false;
    double last_conf_p = 0.55;

    void reset() noexcept {
        ewma_s = kPriorS;
        ewma_m = kPriorM;
        for (int i = 0; i < 5; ++i) {
            surv_num[i] = 0.0;
            surv_den[i] = 0.0;
        }
        ewma_conf_p = 0.55;
        conf_bias_ema = 0.0;
        emp_obs = 0;
        conf_obs = 0;
        has_last_conf = false;
        last_conf_p = 0.55;
    }

    // Unbiased MLE geometric acceptance rate p_emp in [0.02, 0.98].
    double p_hat_emp() const noexcept {
        const double p = (ewma_m > 1e-9) ? (ewma_s / ewma_m) : 0.55;
        return std::clamp(p, 0.02, 0.98);
    }

    // Fused acceptance rate combining unbiased empirical EWMA + auto-calibrated mtp2.conf.
    double p_hat_fused() const noexcept {
        const double pe = p_hat_emp();
        if (conf_obs == 0) return pe;
        const double pc = std::clamp(ewma_conf_p + conf_bias_ema, 0.02, 0.98);
        // Cold-start (emp_obs <= 2): lean strongly on mtp2.conf for immediate high/low entropy detection;
        // Steady-state (emp_obs >= 4): anchor primarily on true empirical acceptance (75% emp / 25% conf).
        const double w_conf = (emp_obs == 0) ? 0.65
                            : (emp_obs == 1) ? 0.50
                            : (emp_obs == 2) ? 0.40
                            : (emp_obs == 3) ? 0.30
                                             : 0.25;
        return std::clamp((1.0 - w_conf) * pe + w_conf * pc, 0.02, 0.98);
    }

    // Bayesian forgetting during unobserved K=1 bypass steps:
    // Preserves posterior mean p_hat = ewma_s / ewma_m while decaying stale precision weight
    // (ewma_m -> floor 1.0, surv_den -> 0) so a single K=3 recovery probe cleanly detects a
    // genuine low-entropy regime shift without being drowned out by 16..32-step-old history.
    void observe_k1_bypass() noexcept {
        constexpr double kBypassDecay = 0.88;
        constexpr double kMinWeight   = 1.0;
        if (ewma_m > kMinWeight) {
            const double new_m = std::max(kMinWeight, ewma_m * kBypassDecay);
            const double scale = new_m / ewma_m;
            ewma_s *= scale;
            ewma_m = new_m;
        }
        for (int k = 0; k < 5; ++k) {
            surv_num[k] *= kBypassDecay;
            surv_den[k] *= kBypassDecay;
        }
    }

    // W3 G3: Bayesian forgetting during Prompt-Lookup (pre-draft) steps.
    // Prompt Lookup bypasses MTP drafting, so leaving ewma_m / surv_den frozen anchors the slot
    // to stale pre-PL history when it later falls back to MTP. Apply the same mean-preserving
    // precision decay as K=1 bypass so the first post-PL MTP steps adapt rapidly.
    void observe_pl_bypass() noexcept {
        observe_k1_bypass();
    }

    // Record one speculative verify step with `d_avail` draft tokens (1..5) and `n_emit` emitted tokens (1..d_avail+1).
    // When K=1 (d_avail == 0), applies mean-preserving Bayesian forgetting (no draft evidence was gathered).
    void observe_spec_step(int n_emit, int d_avail, bool conf_valid = false,
                           float conf_p1 = 0.0f, float conf_p_eff = 0.0f) noexcept {
        if (d_avail <= 0) {
            observe_k1_bypass();
            return;
        }
        const int d_t = std::clamp(d_avail, 1, 5);
        const int a_t = std::clamp(n_emit - 1, 0, d_t);
        const int c_t = (a_t >= d_t) ? 1 : 0;

        ewma_s = kGamma * ewma_s + double(a_t);
        ewma_m = kGamma * ewma_m + double(a_t + (1 - c_t));
        ++emp_obs;

        const int tested = (a_t + 1 < d_t) ? (a_t + 1) : d_t;
        for (int k = 0; k < 5; ++k) {
            if (k < tested) {
                const double hit = (k < a_t) ? 1.0 : 0.0;
                surv_num[k] = kSurvGamma * surv_num[k] + hit;
                surv_den[k] = kSurvGamma * surv_den[k] + 1.0;
            } else {
                surv_num[k] *= kSurvG3;
                surv_den[k] *= kSurvG3;
            }
        }

        if (conf_valid && std::isfinite(conf_p_eff) && conf_p_eff >= 0.0f && conf_p_eff <= 1.0f) {
            const double p_inst = std::clamp(
                (std::isfinite(conf_p1) && conf_p1 >= 0.0f && conf_p1 <= 1.0f)
                    ? (0.5 * double(conf_p1) + 0.5 * double(conf_p_eff))
                    : double(conf_p_eff),
                0.02, 0.98);
            ewma_conf_p = (conf_obs == 0) ? p_inst : ((1.0 - kConfAlpha) * ewma_conf_p + kConfAlpha * p_inst);
            last_conf_p = p_inst;
            has_last_conf = true;
            ++conf_obs;
            // Online auto-calibration of mtp2.conf against observed step acceptance (handles T=0.7 & OOD drift)
            const double obs_p = double(a_t) / double(std::max(1, a_t + (1 - c_t)));
            const double err = obs_p - p_inst;
            conf_bias_ema = std::clamp((1.0 - kBiasAlpha) * conf_bias_ema + kBiasAlpha * err, -0.35, 0.35);
        }
    }

    // Expected emitted tokens E[acc(K)] for K in {1, 2, 3, 4, 6}, blending fresh per-depth survival
    // with unbiased fused geometric continuation (so untested tail depths recover cleanly from K=3 -> K=6!).
    double expected_accept(int K, bool is_tree6 = false, bool is_stoch = false) const noexcept {
        if (K <= 1) return 1.0;
        const int d_max = std::clamp(K - 1, 1, 5);
        const double p_base = p_hat_fused();
        double e_tot = 1.0;
        double cum = 1.0;
        for (int k = 0; k < d_max; ++k) {
            // Only blend per-depth survival when fresh observations exist; untested depths smoothly fall back to p_base.
            const double w_s = surv_den[k] / (surv_den[k] + 2.5);
            const double s_k = (surv_den[k] > 1e-6) ? std::clamp(surv_num[k] / surv_den[k], 0.02, 0.98) : p_base;
            const double p_k = (1.0 - w_s) * p_base + w_s * s_k;
            cum *= p_k;
            e_tot += cum;
        }
        if (is_tree6 && K >= 6) {
            // Calibrated Phase 9C 0Tr-FGCB-Tree (N=6) branch gain on 8c Track B:
            // Tree allocates branch slots at uncertain depth 1..2; peaks at moderate p (0.35..0.75)
            // and vanishes at ceiling saturation (p -> 1) or ultra-flat high entropy (p -> 0).
            const double p_cap = std::min(p_base, 0.85);
            const double opp = std::clamp((1.0 - p_base * p_base * p_base) * (p_cap / 0.45), 0.0, 1.0);
            const double g0 = is_stoch ? 0.060 : 0.085;
            e_tot *= (1.0 + g0 * opp);
        }
        return e_tot;
    }
};

struct DynKDecision {
    int k_ver = 6;              // Selected physical K in {1, 2, 3, 4, 6}
    bool use_batch_tree = false; // True when 8c Track B B in {4,8} selects N=6 dynamic tree
    bool is_probe = false;      // True when running a periodic/new-request K=3 recovery probe from K=1
    bool switched = false;      // True when k_ver or tree mode changed vs previous decode step
    double est_tps_sel = 0.0;   // Predicted batch tokens/s for selected K
    double est_tps_k6  = 0.0;   // Predicted batch tokens/s for baseline K=6 / tree6
};

struct DynKSlotView {
    const DynKSlotTracker* tracker = nullptr;
    uint64_t req_uid = 0;
    int ctx_pos = 0;
    bool is_stoch = false;
    bool has_pre_draft = false;
};

struct DynKRankVote {
    int32_t best_k = 6;
    float tps_k1 = 0.0f;
    float tps_k3 = 0.0f;
    float tps_k6 = 0.0f;
    int32_t active_slots = 0;
};

// Live cross-rank Dsv41Engine DP plan residency bitmask (+0 B HBM, published via ServerRpcBoard):
//   bits  0..5 : dspark_dp_[bi].built          (bi = 0..5 -> B in {1,2,4,8,16,64})
//   bits  8..13: dspark_dp_[bi].ctx_built[3]   (bi = 0..5)
//   bits 16..20: idx_mme_dp_seg_[ki][0] != nullptr (ki = 0..4 -> K in {6,3,2,1,4})
//   bit  31    : valid sentinel (1u; 0u = legacy caller without residency telemetry)
inline constexpr uint32_t kDynKResidencyValidBit = (1u << 31);

class SmartDynKController {
public:
    static constexpr int kNumB = 3;    // B_local in {4, 8, 16}
    static constexpr int kNumK = 6;    // slots: 0->K1, 1->K2, 2->K3, 3->K4, 4->K6, 5->tree6
    static constexpr int kNumCtx = 4;  // ctx buckets: 0 (<=512 cb=0), 1 (513..8K), 2 (8K..48K), 3 (>48K)

    static constexpr double kDeadband     = 0.025;  // +2.5% net TPS required to change K
    static constexpr double kFastSwitch   = 0.080;  // >= +8.0% gain allows faster 2-step dwell
    static constexpr double kItlTieMargin = 0.010;  // Prefer lower K if within 1% of max TPS
    static constexpr int    kMinDwell     = 3;
    static constexpr double kCostEmaAlpha = 0.25;
    static constexpr int    kInitK1Probe  = 16;
    static constexpr int    kMaxK1Probe   = 32;

    static constexpr uint64_t kCodePoolLimit4cC = 73ull << 20;  // 75 MiB hard cap minus 2 MiB margin
    static constexpr uint64_t kCodePoolLimit8c  = 83ull << 20;  // 85 MiB hard cap minus 2 MiB margin

    void configure(DynKTopology topo, DynKMode mode) noexcept {
        topo_ = topo;
        mode_ = mode;
        reset();
    }

    void reset() noexcept {
        cur_k_ = 6;
        cur_tree_ = (topo_ == DynKTopology::TrackB_8c);
        last_b_ = 0;
        cand_k_ = 6;
        cand_tree_ = cur_tree_;
        dwell_cnt_ = 0;
        k1_steps_since_probe_ = 0;
        k1_probe_interval_ = kInitK1Probe;
        in_k1_probe_ = false;
        last_active_hash_ = 0;
        last_active_cnt_ = 0;
        k_built_mask_ = (1u << 4);  // K=6 base segment always assumed allocatable/first
        b_plan_built_mask_ = 0u;
        for (int b = 0; b < kNumB; ++b) {
            for (int c = 0; c < kNumCtx; ++c) {
                scale_ema_[b][c] = 1.0;
                scale_cnt_[b][c] = 0;
            }
            for (int k = 0; k < kNumK; ++k) {
                for (int c = 0; c < kNumCtx; ++c) {
                    t_ema_[b][k][c] = 0.0;
                    t_cnt_[b][k][c] = 0;
                }
            }
        }
    }

    DynKTopology topology() const noexcept { return topo_; }
    DynKMode mode() const noexcept { return mode_; }
    int current_k() const noexcept { return cur_k_; }
    bool current_tree() const noexcept { return cur_tree_; }

    static constexpr int b_slot_index(int B_local) noexcept {
        return (B_local == 4) ? 0 : ((B_local == 8) ? 1 : ((B_local == 16) ? 2 : -1));
    }

    static constexpr int dp_plan_bucket_idx(int B_plan) noexcept {
        return (B_plan == 1) ? 0 : ((B_plan == 2) ? 1 : ((B_plan == 4) ? 2 :
               ((B_plan == 8) ? 3 : ((B_plan == 16) ? 4 : ((B_plan == 64) ? 5 : -1)))));
    }

    static constexpr int k_slot_index(int K, bool is_tree6 = false) noexcept {
        if (is_tree6 && K == 6) return 5;
        switch (K) {
            case 1: return 0;
            case 2: return 1;
            case 3: return 2;
            case 4: return 3;
            case 6: return 4;
            default: return -1;
        }
    }

    static constexpr int ctx_bucket_index(int ctx_pos) noexcept {
        if (ctx_pos <= 512) return 0;
        if (ctx_pos <= 8192) return 1;
        if (ctx_pos <= 49152) return 2;
        return 3;
    }

    static uint64_t code_pool_soft_limit(DynKTopology topo) noexcept {
        return (topo == DynKTopology::TrackC_4c) ? kCodePoolLimit4cC : kCodePoolLimit8c;
    }

    static uint64_t extra_seg_bytes_est(DynKTopology topo, int K = 3) noexcept {
        // Compact 2-plan (flex=8, full=8) idx_mme_dp_seg_ for K!=6 on ALL tracks (~660 KiB -> 768 KiB est);
        // wide 3-plan (flex=16, full=32 x2) kept only for K=6 on 8c Track B (~3.03 MiB -> 3.25 MiB est).
        return (topo == DynKTopology::TrackB_8c && K == 6) ? (3328ull << 10) : (768ull << 10);
    }

    static uint64_t est_bucket_base_bytes(int B_plan) noexcept {
        if (B_plan <= 1) return 6ull << 20;
        if (B_plan == 2) return 2560ull << 10;
        if (B_plan == 4) return 3072ull << 10;
        if (B_plan == 64) return 5376ull << 10;
        return 3584ull << 10;  // B=8 / B=16
    }

    static uint64_t est_bucket_ctx3_bytes(DynKTopology topo, int B_plan) noexcept {
        if (topo == DynKTopology::TrackB_8c) {
            if (B_plan <= 2) return 5632ull << 10;
            if (B_plan == 4) return 6400ull << 10;
            if (B_plan == 8) return 6656ull << 10;
            return 7168ull << 10;
        }
        if (B_plan <= 2) return 5632ull << 10;
        if (B_plan == 4) return 5376ull << 10;
        if (B_plan == 8) return 5632ull << 10;
        return 6656ull << 10;
    }

    // Exact Step-1b 50 MHz silicon-calibrated T_step(topo, B_local, K, ctx_pos) in ms,
    // piecewise-linear interpolated across measured anchors {4096, 16384, 122880}.
    static double prior_step_ms(DynKTopology topo, int B_local, int K, int ctx_pos, bool is_tree6 = false) noexcept {
        const int bi = b_slot_index(B_local);
        const int ki = k_slot_index(K, is_tree6);
        if (bi < 0 || ki < 0) return 80.0;

        // [topo][b_idx: 4,8,16][k_idx: K1,K2,K3,K4,K6,tree6][ctx_anchor: 4K, 16K, 120K]
        static constexpr double kTable[3][3][6][3] = {
            // TrackB_8c (8c DP8xEP8, pure HBM)
            {
                // B=4
                {
                    {30.28, 32.20, 34.51},  // K1
                    {31.28, 33.37, 36.55},  // K2
                    {33.63, 35.21, 39.03},  // K3
                    {39.55, 41.26, 45.19},  // K4
                    {41.80, 44.53, 48.35},  // K6
                    {42.90, 45.70, 49.70},  // tree6
                },
                // B=8
                {
                    {27.03, 30.01, 36.77},  // K1
                    {38.04, 41.59, 48.14},  // K2
                    {39.89, 45.29, 52.76},  // K3
                    {52.84, 58.92, 67.07},  // K4
                    {54.59, 62.50, 70.75},  // K6
                    {55.69, 63.80, 73.15},  // tree6 (Step 1a measured 55.69 @ 4K, 73.15 @ 120K)
                },
                // B=16
                {
                    {34.55, 37.84, 50.32},  // K1
                    {52.26, 58.92, 73.70},  // K2
                    {55.62, 62.89, 79.44},  // K3
                    {86.00, 96.67, 115.94}, // K4
                    {82.77, 100.60, 123.22},// K6
                    {82.77, 100.60, 123.22},// tree6 (unsupported at B=16)
                },
            },
            // TrackA_8c (8c DP2xTP4, paged=1)
            {
                // B=4
                {
                    {25.42, 25.85, 29.92},
                    {27.23, 28.42, 33.24},
                    {28.21, 29.44, 34.35},
                    {34.47, 36.13, 42.36},
                    {36.00, 38.51, 44.69},
                    {36.00, 38.51, 44.69},
                },
                // B=8
                {
                    {26.33, 27.78, 36.77},
                    {35.20, 38.39, 46.50},
                    {36.57, 40.59, 49.42},
                    {47.73, 52.80, 64.04},
                    {49.74, 57.18, 71.23},
                    {49.74, 57.18, 71.23},
                },
                // B=16
                {
                    {32.61, 36.37, 51.23},
                    {48.02, 54.61, 70.58},
                    {50.37, 58.05, 75.30},
                    {71.58, 80.81, 101.73},
                    {76.17, 93.69, 119.57},
                    {76.17, 93.69, 119.57},
                },
            },
            // TrackC_4c (4c 1M C64 AUTO, paged=1)
            {
                // B=4
                {
                    {24.74, 25.85, 28.86},
                    {29.16, 30.28, 33.64},
                    {31.32, 32.52, 36.50},
                    {35.54, 37.24, 41.28},
                    {39.09, 41.78, 45.94},
                    {39.09, 41.78, 45.94},
                },
                // B=8
                {
                    {27.73, 28.48, 34.88},
                    {38.44, 39.56, 46.81},
                    {41.90, 43.20, 50.26},
                    {49.95, 54.83, 62.52},
                    {54.81, 58.45, 71.19},
                    {54.81, 58.45, 71.19},
                },
                // B=16
                {
                    {33.02, 36.61, 49.09},
                    {49.66, 54.84, 68.51},
                    {55.58, 61.02, 74.70},
                    {69.65, 76.95, 94.67},
                    {76.66, 87.66, 107.52},
                    {76.66, 87.66, 107.52},
                },
            },
        };

        const double* a = kTable[int(topo)][bi][ki];
        if (ctx_pos <= 4096) return a[0];
        if (ctx_pos <= 16384) {
            const double t = double(ctx_pos - 4096) / double(16384 - 4096);
            return a[0] + t * (a[1] - a[0]);
        }
        if (ctx_pos <= 122880) {
            const double t = double(ctx_pos - 16384) / double(122880 - 16384);
            return a[1] + t * (a[2] - a[1]);
        }
        return a[2];
    }

    double estimated_step_ms(int B_local, int K, int ctx_pos, bool is_tree6 = false) const noexcept {
        const double p_ms = prior_step_ms(topo_, B_local, K, ctx_pos, is_tree6);
        const int bi = b_slot_index(B_local);
        const int ki = k_slot_index(K, is_tree6);
        const int ci = ctx_bucket_index(ctx_pos);
        if (bi < 0 || ki < 0) return p_ms;
        if (t_cnt_[bi][ki][ci] >= 3 && t_ema_[bi][ki][ci] > 1.0) {
            // Blend 60% direct online EMA + 40% silicon prior (clamped within [0.55x, 1.45x] prior)
            const double blended = 0.60 * t_ema_[bi][ki][ci] + 0.40 * p_ms;
            return std::clamp(blended, 0.55 * p_ms, 1.45 * p_ms);
        }
        if (scale_cnt_[bi][ci] >= 3 && scale_ema_[bi][ci] > 0.1) {
            // Common-mode regime calibration for unvisited K: preserves exact silicon relative K ratios
            // (e.g. cb=0 short-context speedup vs 4K prior) without asymmetrically penalizing unvisited lower K.
            const double sc = std::clamp(0.60 * scale_ema_[bi][ci] + 0.40 * 1.0, 0.55, 1.45);
            return p_ms * sc;
        }
        return p_ms;
    }

    // Estimate exact unbuilt code_pool allocation bytes needed to execute (B_local, K) across all ranks.
    // Accounts for BOTH unbuilt target verify bucket dspark_dp_[B_plan] (base + cb=3) AND idx_mme_dp_seg_[K],
    // automatically reflecting any CL-5 eviction when live `residency_mask` (kDynKResidencyValidBit) is provided.
    uint64_t est_alloc_bytes_for(int B_local, int K, uint32_t residency_mask = 0u) const noexcept {
        if (K != 1 && K != 2 && K != 3 && K != 4 && K != 6) return ~0ull;
        if (B_local != 2 && B_local != 4 && B_local != 8 && B_local != 16) return ~0ull;
        const int t_act = B_local * K;
        const int B_plan = (t_act <= 12) ? 2 : ((t_act <= 24) ? 4 : ((t_act <= 48) ? 8 : 16));
        const int bi = dp_plan_bucket_idx(B_plan);
        const int seg_ki = dp_mme_idx_k_index(K);
        if (bi < 0 || seg_ki < 0) return ~0ull;

        uint64_t need = 0u;
        if ((residency_mask & kDynKResidencyValidBit) != 0u) {
            if (((residency_mask >> bi) & 1u) == 0u) {
                need += est_bucket_base_bytes(B_plan);
            }
            if (((residency_mask >> (8 + bi)) & 1u) == 0u) {
                need += est_bucket_ctx3_bytes(topo_, B_plan);
            }
            if (((residency_mask >> (16 + seg_ki)) & 1u) == 0u) {
                need += extra_seg_bytes_est(topo_, K);
            }
            return need;
        }
        // Fallback when live engine residency mask is absent (offline / unit-test callers):
        const int ks = k_slot_index(K, false);
        if (ks < 0) return ~0ull;
        if (B_plan != B_local && ((b_plan_built_mask_ & (1u << bi)) == 0u)) {
            need += est_bucket_base_bytes(B_plan) + est_bucket_ctx3_bytes(topo_, B_plan);
        }
        if ((k_built_mask_ & (1u << ks)) == 0u) {
            need += extra_seg_bytes_est(topo_, K);
        }
        return need;
    }

    bool can_allocate_k(int B_local, int K, uint64_t code_pool_used_bytes,
                        uint32_t residency_mask = 0u) const noexcept {
        if (K == 6) return true;
        if (k_slot_index(K, false) < 0) return false;
        const uint64_t need = est_alloc_bytes_for(B_local, K, residency_mask);
        if (need == ~0ull) return false;
        if (need == 0u || code_pool_used_bytes == 0u) return true;
        return (code_pool_used_bytes + need) <= code_pool_soft_limit(topo_);
    }

    // Legacy 2-argument convenience overload (checks B_local=16 without live engine residency mask).
    bool can_allocate_k(int K, uint64_t code_pool_used_bytes) const noexcept {
        return can_allocate_k(16, K, code_pool_used_bytes, 0u);
    }

    void observe_step_timing(int B_local, int K, bool is_tree6, int ctx_pos, double step_ms,
                             uint64_t code_pool_used_bytes = 0u, bool skip_timing_ema = false) noexcept {
        const int bi = b_slot_index(B_local);
        const int ki = k_slot_index(K, is_tree6);
        if (bi >= 0 && ki >= 0) {
            const int km = k_slot_index(K, false);
            if (km >= 0) k_built_mask_ |= (1u << km);
            const int t_act = B_local * K;
            const int B_plan = (t_act <= 12) ? 2 : ((t_act <= 24) ? 4 : ((t_act <= 48) ? 8 : 16));
            const int bpi = dp_plan_bucket_idx(B_plan);
            if (bpi >= 0) b_plan_built_mask_ |= (1u << bpi);
            if (!skip_timing_ema && step_ms > 0.5) {
                const double p_ms = prior_step_ms(topo_, B_local, K, ctx_pos, is_tree6);
                // Outlier filter: ignore cold-compile / OS jitter spikes outside [0.45x, 2.0x] prior
                if (step_ms >= 0.45 * p_ms && step_ms <= 2.0 * p_ms) {
                    const int ci = ctx_bucket_index(ctx_pos);
                    t_ema_[bi][ki][ci] = (t_cnt_[bi][ki][ci] == 0)
                        ? step_ms
                        : ((1.0 - kCostEmaAlpha) * t_ema_[bi][ki][ci] + kCostEmaAlpha * step_ms);
                    ++t_cnt_[bi][ki][ci];
                    const double ratio = std::clamp(step_ms / p_ms, 0.55, 1.45);
                    scale_ema_[bi][ci] = (scale_cnt_[bi][ci] == 0)
                        ? ratio
                        : ((1.0 - kCostEmaAlpha) * scale_ema_[bi][ci] + kCostEmaAlpha * ratio);
                    ++scale_cnt_[bi][ci];
                }
            }
        }
        (void)code_pool_used_bytes;
    }

    // Select physical K and tree mode for the upcoming DP decode step.
    DynKDecision select(int B_local,
                        const DynKSlotView* slots,
                        int n_slots,
                        bool any_prefill,
                        bool all_pre_draft,
                        bool batch_tree_avail,
                        uint64_t code_pool_used_bytes = 0u,
                        uint32_t residency_mask = 0u) noexcept {
        DynKDecision dec{};
        const int k_def = k_fold_for_batch(B_local);
        const bool tree_def = batch_tree_avail && (topo_ == DynKTopology::TrackB_8c) && (B_local == 4 || B_local == 8);

        // Prefill batches, 100% L3 Prompt Lookup batches, B<=1 (non-foldable T=6 verify plan),
        // or B>16 (FB96/FB128) always keep default K=k_def / tree_def (fail-closed against B_local=1 throw!).
        if (any_prefill || all_pre_draft || B_local <= 1 || B_local > 16) {
            dec.k_ver = k_def;
            dec.use_batch_tree = tree_def;
            return dec;
        }
        if (mode_ == DynKMode::Off || mode_ == DynKMode::Fixed6) {
            dec.k_ver = k_def;
            dec.use_batch_tree = tree_def;
            return dec;
        }
        if (mode_ != DynKMode::Auto) {
            int fk = k_def;
            if (mode_ == DynKMode::Fixed1) fk = 1;
            else if (mode_ == DynKMode::Fixed2) fk = 2;
            else if (mode_ == DynKMode::Fixed3) fk = 3;
            else if (mode_ == DynKMode::Fixed4) fk = 4;
            dec.k_ver = std::min(k_def, fk);
            dec.use_batch_tree = (dec.k_ver >= 6) && tree_def;
            return dec;
        }

        // B <= 2 maps all K to B_plan=2 -> pruned negative-gain regime (keep default K=6).
        if (b_slot_index(B_local) < 0 || n_slots <= 0 || !slots) {
            dec.k_ver = k_def;
            dec.use_batch_tree = tree_def;
            return dec;
        }

        // Compute effective batch context length (max ctx across active slots; Indexer/Paged cost is max-bound)
        // and detect new request arrivals (for immediate K=1 wake-up).
        int max_ctx = 0;
        uint64_t act_hash = 14695981039346656037ull;
        bool has_fresh_req = false;
        int n_pl_hits = 0;
        for (int i = 0; i < n_slots; ++i) {
            if (slots[i].ctx_pos > max_ctx) max_ctx = slots[i].ctx_pos;
            act_hash ^= slots[i].req_uid * 1099511628211ull;
            act_hash *= 1099511628211ull;
            if (slots[i].tracker && slots[i].tracker->emp_obs == 0) has_fresh_req = true;
            if (slots[i].has_pre_draft) ++n_pl_hits;
        }

        // Reset hysteresis cleanly on batch-size bucket changes.
        if (last_b_ != B_local) {
            last_b_ = B_local;
            if (cur_k_ > k_def) cur_k_ = k_def;
            cur_tree_ = (cur_k_ == 6) && tree_def;
            dwell_cnt_ = 0;
            cand_k_ = cur_k_;
            cand_tree_ = cur_tree_;
            k1_steps_since_probe_ = 0;
            in_k1_probe_ = false;
        }

        // Candidate list strictly pruned by Step-1b 135-point silicon Pareto analysis:
        //   B=16: {1, 3, 6}
        //   B=8:  {1, 3, 6(or tree6)}
        //   B=4:  {3, 6(or tree6)} on 8cB (K=1 pruned since B_plan=2 floor); {1, 3, 6} on 8cA/4cC
        struct Cand { int k; bool tree; double tps; };
        Cand cands[4];
        int nc = 0;
        const bool allow_k1 = (B_local >= 8) || (topo_ != DynKTopology::TrackB_8c);
        const bool k1_legal = allow_k1 && can_allocate_k(B_local, 1, code_pool_used_bytes, residency_mask);
        const bool k3_legal = can_allocate_k(B_local, 3, code_pool_used_bytes, residency_mask);
        if (k1_legal) {
            cands[nc++] = {1, false, 0.0};
        }
        if (k3_legal) {
            cands[nc++] = {3, false, 0.0};
        }
        cands[nc++] = {6, tree_def, 0.0};

        // Evaluate Jensen-exact batch TPS(K) = (sum_s E_s(K)) / T_hat(topo, B, K, max_ctx).
        auto eval_tps = [&](int K, bool is_tree) -> double {
            double sum_e = 0.0;
            for (int i = 0; i < n_slots; ++i) {
                if (slots[i].has_pre_draft) {
                    // Prompt Lookup hit has high expected acceptance (~3.5..4.5) and 0 draft cost.
                    sum_e += std::min<double>(double(K), is_tree ? 4.2 : 3.6);
                } else if (slots[i].tracker) {
                    sum_e += slots[i].tracker->expected_accept(K, is_tree, slots[i].is_stoch);
                } else {
                    sum_e += std::min<double>(double(K), 2.2);
                }
            }
            const double t_ms = estimated_step_ms(B_local, K, max_ctx, is_tree);
            return (t_ms > 0.1) ? (sum_e / (t_ms * 1e-3)) : 0.0;
        };

        double tps_k6 = 0.0;
        double tps_cur = 0.0;
        bool cur_in_cands = false;
        double best_tps = -1.0;
        int best_idx = nc - 1;
        for (int i = 0; i < nc; ++i) {
            cands[i].tps = eval_tps(cands[i].k, cands[i].tree);
            if (cands[i].k == 6) tps_k6 = cands[i].tps;
            if (cands[i].k == cur_k_ && cands[i].tree == cur_tree_) {
                tps_cur = cands[i].tps;
                cur_in_cands = true;
            }
            if (cands[i].tps > best_tps) {
                best_tps = cands[i].tps;
                best_idx = i;
            }
        }
        if (tps_cur <= 0.0) tps_cur = eval_tps(cur_k_, cur_tree_);

        // ITL tie-break: if a strictly lower K is within 1.0% of best_tps, prefer lower K for massive ITL win.
        for (int i = 0; i < nc; ++i) {
            if (cands[i].k < cands[best_idx].k && cands[i].tps >= best_tps * (1.0 - kItlTieMargin)) {
                best_idx = i;
                break;  // cands are ordered ascending in K -> picks lowest K within 1% of Pareto peak
            }
        }

        const int best_k = cands[best_idx].k;
        const bool best_tree = cands[best_idx].tree;
        const double best_sel_tps = cands[best_idx].tps;
        const int prev_k = cur_k_;
        const bool prev_tree = cur_tree_;

        // Enforce candidate-set legality immediately (prevents sticky pruned K=1 on 8cB B=4 or
        // unallocatable cur_k_ after CL-5 code_pool eviction!).
        if (!cur_in_cands) {
            cur_k_ = best_k;
            cur_tree_ = best_tree;
            dwell_cnt_ = 0;
            cand_k_ = cur_k_;
            cand_tree_ = cur_tree_;
            in_k1_probe_ = false;
            k1_steps_since_probe_ = 0;
            dec.k_ver = cur_k_;
            dec.use_batch_tree = cur_tree_;
            dec.switched = (cur_k_ != prev_k || cur_tree_ != prev_tree);
            dec.est_tps_sel = best_sel_tps;
            dec.est_tps_k6 = tps_k6;
            last_active_hash_ = act_hash;
            last_active_cnt_ = n_slots;
            return dec;
        }

        // If a majority of active decode slots have L3 Prompt Lookup hits, bias strongly toward K=6/tree6
        // (Zero-conflict L3 synergy).
        if (n_pl_hits * 2 >= n_slots && n_pl_hits > 0 && best_k < 6 &&
            tps_k6 >= best_sel_tps * 0.95) {
            cur_k_ = 6;
            cur_tree_ = tree_def;
            dwell_cnt_ = 0;
            in_k1_probe_ = false;
            k1_steps_since_probe_ = 0;
            dec.k_ver = 6;
            dec.use_batch_tree = tree_def;
            dec.switched = (cur_k_ != prev_k || cur_tree_ != prev_tree);
            dec.est_tps_sel = tps_k6;
            dec.est_tps_k6 = tps_k6;
            last_active_hash_ = act_hash;
            last_active_cnt_ = n_slots;
            return dec;
        }

        // Handle post-K1-probe immediate decision (no 3-step drag penalty if probe shows entropy still high!).
        if (in_k1_probe_) {
            in_k1_probe_ = false;
            if (!k1_legal || (best_k >= 3 && best_sel_tps >= eval_tps(1, false) * (1.0 + 0.015))) {
                // Recovery confirmed (or K=1 no longer legal) -> promote immediately out of K=1!
                cur_k_ = best_k;
                cur_tree_ = best_tree;
                k1_probe_interval_ = kInitK1Probe;
                k1_steps_since_probe_ = 0;
                dwell_cnt_ = 0;
            } else {
                // Still high entropy -> return straight to K=1 and back off probe interval gently (16->24->32).
                cur_k_ = 1;
                cur_tree_ = false;
                k1_probe_interval_ = std::min(kMaxK1Probe, k1_probe_interval_ + 8);
                k1_steps_since_probe_ = 0;
                dwell_cnt_ = 0;
            }
            dec.k_ver = cur_k_;
            dec.use_batch_tree = cur_tree_;
            dec.switched = (cur_k_ != prev_k || cur_tree_ != prev_tree);
            dec.est_tps_sel = (cur_k_ == best_k) ? best_sel_tps : eval_tps(cur_k_, cur_tree_);
            dec.est_tps_k6 = tps_k6;
            last_active_hash_ = act_hash;
            last_active_cnt_ = n_slots;
            return dec;
        }

        // Zero-lockout K=1 recovery probe:
        // Trigger a single K=3 probe when (a) a fresh unseen request enters the batch, or
        // (b) k1_probe_interval_ steps elapsed at K=1.
        if (cur_k_ == 1 && k3_legal) {
            const bool active_changed_new = has_fresh_req && (act_hash != last_active_hash_);
            ++k1_steps_since_probe_;
            if (active_changed_new || k1_steps_since_probe_ >= k1_probe_interval_) {
                in_k1_probe_ = true;
                k1_steps_since_probe_ = 0;
                dec.k_ver = 3;
                dec.use_batch_tree = false;
                dec.is_probe = true;
                dec.switched = true;
                dec.est_tps_sel = eval_tps(3, false);
                dec.est_tps_k6 = tps_k6;
                last_active_hash_ = act_hash;
                last_active_cnt_ = n_slots;
                return dec;
            }
        }

        // Hysteresis dwell filter: require >= +2.5% gain for kMinDwell consecutive steps (2 steps if >= +8%).
        if (best_k != cur_k_ || best_tree != cur_tree_) {
            const double gain = (tps_cur > 1e-6) ? ((best_sel_tps / tps_cur) - 1.0) : 1.0;
            if (gain >= kDeadband) {
                if (best_k == cand_k_ && best_tree == cand_tree_) {
                    ++dwell_cnt_;
                } else {
                    cand_k_ = best_k;
                    cand_tree_ = best_tree;
                    dwell_cnt_ = 1;
                }
                const int req_dwell = (gain >= kFastSwitch) ? 2 : kMinDwell;
                if (dwell_cnt_ >= req_dwell) {
                    cur_k_ = best_k;
                    cur_tree_ = best_tree;
                    dwell_cnt_ = 0;
                    if (cur_k_ == 1) {
                        k1_steps_since_probe_ = 0;
                    } else {
                        k1_probe_interval_ = kInitK1Probe;
                    }
                }
            } else {
                dwell_cnt_ = 0;
            }
        } else {
            dwell_cnt_ = 0;
        }

        dec.k_ver = cur_k_;
        dec.use_batch_tree = cur_tree_;
        dec.switched = (cur_k_ != prev_k || cur_tree_ != prev_tree);
        dec.est_tps_sel = (cur_k_ == best_k && cur_tree_ == best_tree) ? best_sel_tps : tps_cur;
        dec.est_tps_k6 = tps_k6;
        last_active_hash_ = act_hash;
        last_active_cnt_ = n_slots;
        return dec;
    }

    // Pure deterministic multi-rank vote reduction (sums predicted batch TPS across all ranks for K in {1,3,6},
    // ensuring every rank picks the exact same physical K in lockstep!).
    static int reduce_rank_votes(int world_size, const DynKRankVote* votes, bool allow_k1 = true) noexcept {
        if (world_size <= 0 || !votes) return 6;
        double sum_k1 = 0.0, sum_k3 = 0.0, sum_k6 = 0.0;
        int tot_act = 0;
        for (int r = 0; r < world_size; ++r) {
            if (votes[r].active_slots <= 0) continue;
            sum_k1 += double(votes[r].tps_k1);
            sum_k3 += double(votes[r].tps_k3);
            sum_k6 += double(votes[r].tps_k6);
            tot_act += votes[r].active_slots;
        }
        if (tot_act <= 0) return 6;
        double best = sum_k6;
        int best_k = 6;
        if (sum_k3 > best) { best = sum_k3; best_k = 3; }
        if (allow_k1 && sum_k1 > best) { best = sum_k1; best_k = 1; }
        // ITL tie-break within 1%
        if (allow_k1 && sum_k1 >= best * (1.0 - kItlTieMargin)) return 1;
        if (sum_k3 >= best * (1.0 - kItlTieMargin) && best_k > 3) return 3;
        return best_k;
    }

    // ShmCoord lockstep consensus template (works with real g2m::ShmCoord or mock coord in L0 tests).
    template <typename CoordT>
    static int sync_via_shm(CoordT& coord, int rank, const DynKRankVote& local_vote, bool allow_k1 = true) {
        const int W = coord.world_size();
        if (W <= 1) return reduce_rank_votes(1, &local_vote, allow_k1);
        if (W > 8 || rank < 0 || rank >= W) {
            throw std::invalid_argument("SmartDynKController::sync_via_shm requires 1<=W<=8 and 0<=rank<W");
        }
        auto& brd = coord.board();
        // Pack 4 int32 words per rank into bcast_i32[rank*4 .. rank*4+3] (fits W<=8 inside bcast_i32[32]).
        const auto pack_f = [](float x) -> int32_t {
            if (!std::isfinite(x)) return 0;
            return int32_t(std::lround(std::clamp(double(x), 0.0, 1e6) * 100.0));
        };
        brd.bcast_i32[rank * 4 + 0] = pack_f(local_vote.tps_k1);
        brd.bcast_i32[rank * 4 + 1] = pack_f(local_vote.tps_k3);
        brd.bcast_i32[rank * 4 + 2] = pack_f(local_vote.tps_k6);
        brd.bcast_i32[rank * 4 + 3] = local_vote.active_slots;
        coord.barrier();
        DynKRankVote all[8]{};
        for (int r = 0; r < W; ++r) {
            all[r].tps_k1 = float(brd.bcast_i32[r * 4 + 0]) * 0.01f;
            all[r].tps_k3 = float(brd.bcast_i32[r * 4 + 1]) * 0.01f;
            all[r].tps_k6 = float(brd.bcast_i32[r * 4 + 2]) * 0.01f;
            all[r].active_slots = brd.bcast_i32[r * 4 + 3];
        }
        coord.barrier();
        return reduce_rank_votes(W, all, allow_k1);
    }

private:
    DynKTopology topo_ = DynKTopology::TrackB_8c;
    DynKMode mode_ = DynKMode::Auto;
    int cur_k_ = 6;
    bool cur_tree_ = true;
    int last_b_ = 0;
    int cand_k_ = 6;
    bool cand_tree_ = true;
    int dwell_cnt_ = 0;
    int k1_steps_since_probe_ = 0;
    int k1_probe_interval_ = kInitK1Probe;
    bool in_k1_probe_ = false;
    uint64_t last_active_hash_ = 0;
    int last_active_cnt_ = 0;
    uint32_t k_built_mask_ = (1u << 4);
    uint32_t b_plan_built_mask_ = 0u;
    double t_ema_[kNumB][kNumK][kNumCtx]{};
    int    t_cnt_[kNumB][kNumK][kNumCtx]{};
    double scale_ema_[kNumB][kNumCtx]{};
    int    scale_cnt_[kNumB][kNumCtx]{};
};



}  // namespace g2m
