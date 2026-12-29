// Model-agnostic Layer-2 serving control laws (STL-only).
// Extracted from phase4a_control_laws.hpp during Stage M0 S2 refactoring:
//   - CL-1: Asymmetric cross-bucket hysteresis (BucketHysteresis)
//   - CL-2: Admission backpressure Schmitt controller (PcieBackpressureController)
//   - CL-4: Four-state Lazy Parking machine (LazyParkTable, configurable match_align)
//   - CL-5: Code-pool dual-watermark hysteresis (CodePoolHysteresis)
//   - Generic speculative-K cost profile (DynKCostProfile)
#pragma once

#include "g2m/kv_pages.hpp"
#include "g2m/spec_sampling.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace g2m {

// Model-agnostic cost profile for dynamic speculative-decode depth selection.
struct DynKCostProfile {
    int max_k = 1;
    std::vector<double> step_cost_ms;  // step_cost_ms[k] = est. latency for verify depth k
    double alpha_floor = 0.0;
    double alpha_ceil = 1.0;
};

// CL-5: SCAL code_pool dual-watermark hysteresis (84.0 MiB trigger -> 78.0 MiB target) & 60s eviction window.
// The static constexpr defaults are the DSV4.1 sealed watermarks (84/78/85 MiB) and must never change;
// other models parameterize their own instance watermarks via with_watermarks().
struct CodePoolHysteresis {
    static constexpr uint64_t kTriggerBytes = 84ull << 20;  // 84.0 MiB trigger watermark (hard ceiling = 85.0 MiB)
    static constexpr uint64_t kTargetBytes  = 78ull << 20;  // 78.0 MiB reclaim target (6 MiB hysteresis band)
    static constexpr uint64_t kHardLimitB   = 85ull << 20;  // 4A hard cap (leaves 23 MiB [85..108) for Phase 4B)
    static constexpr uint64_t kWindowNs     = 60ull * 1000000000ull;  // 60 s sliding window
    static constexpr size_t   kDegradeCount = 3u;           // >= 3 evictions in 60s -> degrade FB128 to F2

    // Per-instance watermarks (default to the DSV4.1 sealed constants above).
    uint64_t trigger_bytes = kTriggerBytes;
    uint64_t target_bytes = kTargetBytes;
    uint64_t hard_limit_bytes = kHardLimitB;

    uint64_t total_evictions = 0;
    bool fb128_degraded_to_f2 = false;
    std::deque<uint64_t> recent_evict_ts_ns;

    // Parameterized watermark factory (e.g. 65 MiB soft / 75 MiB hard) that leaves the DSV4.1
    // static constexpr defaults untouched. When `reclaim_target_bytes == 0`, the reclaim target is
    // derived as (soft - 7 MiB), or 90% of soft for sub-7 MiB watermarks.
    // NOTE: kept `static inline` rather than `static constexpr` because the struct owns a
    // non-literal `std::deque` member (C++20 literal-type rule for constexpr function return types).
    static inline CodePoolHysteresis with_watermarks(uint64_t soft_trigger_bytes,
                                                     uint64_t hard_bytes,
                                                     uint64_t reclaim_target_bytes = 0) noexcept {
        CodePoolHysteresis h{};
        h.trigger_bytes = soft_trigger_bytes;
        h.hard_limit_bytes = hard_bytes;
        h.target_bytes = (reclaim_target_bytes != 0u)
                             ? reclaim_target_bytes
                             : ((soft_trigger_bytes > (7ull << 20))
                                    ? (soft_trigger_bytes - (7ull << 20))
                                    : (soft_trigger_bytes * 9ull / 10ull));
        return h;
    }

    // Configured soft-trigger / hard-cap ratio (fallback 0.90 when either watermark is unset).
    double warn_ratio() const noexcept {
        return (hard_limit_bytes > 0 && trigger_bytes > 0)
                   ? (double(trigger_bytes) / double(hard_limit_bytes))
                   : 0.90;
    }

    // Instance-watermark counterpart of `should_evict()` (uses this instance's `trigger_bytes`).
    bool should_evict_configured(uint64_t used_bytes, uint64_t est_need_bytes) const noexcept {
        return should_evict(used_bytes, est_need_bytes, trigger_bytes);
    }

    // Returns true if eviction should trigger before allocating `est_need_bytes` when `used_bytes` is occupied.
    static constexpr bool should_evict(uint64_t used_bytes, uint64_t est_need_bytes,
                                       uint64_t trigger_bytes = kTriggerBytes) {
        return (used_bytes + est_need_bytes) > trigger_bytes;
    }

    // Returns the post-eviction target `used_bytes` so that `target_used + est_need_bytes <= target_bytes`.
    static constexpr uint64_t reclaim_target_used(uint64_t est_need_bytes,
                                                  uint64_t target_bytes = kTargetBytes) {
        return (target_bytes > est_need_bytes) ? (target_bytes - est_need_bytes) : 0ull;
    }

    // CL-5 superset ctx-bucket reuse: any already-built ctx bucket `sup > desired_cb` (especially universal
    // superset cb=3) is valid for smaller context lengths. When compiling an unbuilt smaller ctx bucket
    // would cross the CL-5 eviction watermark (84 MiB), reuse the smallest already-built superset instead
    // of triggering a code_pool eviction + ~20 ms cold-compile ITL spike.
    static constexpr int select_ctx_bucket_or_reuse(int desired_cb, const bool built[4],
                                                    uint64_t used_bytes, uint64_t est_need_bytes,
                                                    uint64_t trigger_bytes = kTriggerBytes) noexcept {
        if (desired_cb < 0 || desired_cb >= 3 || built[desired_cb]) return desired_cb;
        if (!should_evict(used_bytes, est_need_bytes, trigger_bytes)) return desired_cb;
        for (int sup = desired_cb + 1; sup <= 3; ++sup) {
            if (built[sup]) return sup;
        }
        return desired_cb;
    }

    // Record a real code_pool eviction event at monotonic timestamp `now_ns`.
    // Returns true if FB128->F2 auto-degradation is now active.
    bool record_eviction(uint64_t now_ns) {
        ++total_evictions;
        recent_evict_ts_ns.push_back(now_ns);
        while (!recent_evict_ts_ns.empty() && now_ns >= recent_evict_ts_ns.front() &&
               (now_ns - recent_evict_ts_ns.front()) > kWindowNs) {
            recent_evict_ts_ns.pop_front();
        }
        if (recent_evict_ts_ns.size() >= kDegradeCount) {
            fb128_degraded_to_f2 = true;
        }
        return fb128_degraded_to_f2;
    }

    size_t evictions_in_window(uint64_t now_ns) const {
        size_t cnt = 0;
        for (uint64_t ts : recent_evict_ts_ns) {
            if (now_ns >= ts && (now_ns - ts) <= kWindowNs) ++cnt;
        }
        return cnt;
    }
};

// CL-1: Asymmetric cross-bucket hysteresis (0-step immediate scale-up; N_down cooldown scale-down).
// Calibrated in W0.6 Track 0+ S-2: N_down = 8 reaches switching-rate convergence plateau with minimal waste.
struct BucketHysteresis {
    static constexpr int kDownCooldownSteps = 8;
    static constexpr int kDownMargin        = 2;

    int cur_bucket = 1;
    int down_streak = 0;

    static constexpr int raw_bucket(int active_slots, int max_bucket) {
        int b = 1;
        if (active_slots <= 1) b = 1;
        else if (active_slots <= 2) b = 2;
        else if (active_slots <= 4) b = 4;
        else if (active_slots <= 8) b = 8;
        else if (active_slots <= 16) b = 16;
        else if (active_slots <= 32) b = 32;
        else b = 64;
        return (b > max_bucket) ? max_bucket : b;
    }

    int update(int active_slots, int max_bucket) {
        if (active_slots <= 0) {
            cur_bucket = 1;
            down_streak = 0;
            return 1;
        }
        const int req = raw_bucket(active_slots, max_bucket);
        // Scale-up is ALWAYS 0-step immediate (prevents slot 17 / slot 33 starvation!).
        if (req >= cur_bucket) {
            cur_bucket = req;
            down_streak = 0;
            return cur_bucket;
        }
        // Only apply cooldown hysteresis across folded bucket boundaries (64->32->16) where mode/K changes.
        if (cur_bucket >= 32) {
            const int prev_thr = (cur_bucket == 64) ? 32 : 16;
            const int down_thr = prev_thr - kDownMargin;  // <= 30 for FB128->FB96, <= 14 for FB96->B16
            if (active_slots <= down_thr) {
                ++down_streak;
                if (down_streak >= kDownCooldownSteps) {
                    cur_bucket = req;
                    down_streak = 0;
                }
            } else {
                down_streak = 0;
            }
            return cur_bucket;
        }
        // Standard legacy buckets (16->8->4->2->1): immediate to keep C1/B2/B4/B8 crisp.
        cur_bucket = req;
        down_streak = 0;
        return cur_bucket;
    }

    struct DispatchChoice {
        int bucket = 1;
        bool use_c1_fast_path = false;
    };

    // Unified decode-step CL-1 routing: updates hysteresis BEFORE branching C1 vs DP so
    // 32->1 cooldown enters the C1 fast path directly, uses per-rank max_slot_p1 (safe under DP),
    // and optionally avoids DP B=1 when requested by the model engine.
    DispatchChoice select_dispatch(int max_slot_p1, int max_bucket, bool c1_eligible_base,
                                   bool c1_stage_blocked, bool avoid_dp_b1) {
        const int dp_min_b = (c1_stage_blocked || (!c1_eligible_base && avoid_dp_b1)) ? 2 : 1;
        const int demand = std::max(std::max(1, max_slot_p1), dp_min_b);
        const int b = update(demand, max_bucket);
        return {b, c1_eligible_base && (b == 1)};
    }
};

// CL-2: Admission dimension (d) Schmitt dual-threshold backpressure + 15s anti-starvation.
// Calibrated in W0.6 Track 0+ S-2: (theta_hi=0.25, theta_lo=0.15) uniquely stable under 1.25x overload.
struct PcieBackpressureController {
    static constexpr double kEmaAlpha       = 0.15;
    static constexpr double kThetaHi        = 0.25;
    static constexpr double kThetaLo        = 0.15;
    static constexpr double kPcieHi         = 0.035;
    static constexpr double kPcieLo         = 0.020;
    static constexpr double kMaxDeferSec    = 15.0;

    bool active = false;
    double miss_ema = 0.0;
    double pcie_frac_ema = 0.0;
    bool initialized = false;

    bool update(double step_miss_rate, double step_pcie_frac) {
        if (!initialized) {
            miss_ema = step_miss_rate;
            pcie_frac_ema = step_pcie_frac;
            initialized = true;
        } else {
            miss_ema = kEmaAlpha * step_miss_rate + (1.0 - kEmaAlpha) * miss_ema;
            pcie_frac_ema = kEmaAlpha * step_pcie_frac + (1.0 - kEmaAlpha) * pcie_frac_ema;
        }
        if (!active) {
            if (miss_ema > kThetaHi && pcie_frac_ema > kPcieHi) active = true;
        } else {
            if (miss_ema < kThetaLo || pcie_frac_ema < kPcieLo) active = false;
        }
        return active;
    }

    bool should_defer_long_request(int prompt_len, double waited_sec,
                                   double max_defer_sec = kMaxDeferSec) const {
        if (!active || prompt_len <= 65536) return false;
        const double bound = (max_defer_sec > 0.0) ? max_defer_sec : kMaxDeferSec;
        return waited_sec < bound;
    }
};

// Asymmetric speculative-batch gating hysteresis (B <= kMaxMtpBatch) with low-accept bypass & probe recovery.
struct SpecBatchHysteresis {
    static constexpr int    kMaxMtpBatch        = 5;
    static constexpr int    kDownCooldownSteps  = 2;
    static constexpr double kEmaAlpha           = 0.2;
    static constexpr double kInitAcceptEma      = 2.2;
    static constexpr double kLowAcceptThreshold = 1.4;
    static constexpr int    kLowAcceptStreak    = 4;
    static constexpr int    kBypassProbeSteps   = 8;

    // Wave P5.4 v2 constants (gamma in {0, 1, 3} covering B=1..8 with T=16 verify reuse).
    static constexpr int    kMaxGamma3Batch      = 4;
    static constexpr int    kMaxGamma1Batch      = 8;
    static constexpr int    kMagicDecPos         = 16384;
    static constexpr int    kDownCooldownStepsV2 = 8;
    static constexpr double kGamma1MinRate       = 0.45;
    static constexpr double kGamma1Margin        = 0.05;  // enter >= 0.50, exit < 0.40 (0.10 band)
    static constexpr double kInitAccRateEma      = 0.70;

    int    max_mtp_batch = kMaxMtpBatch;  // configurable (e.g., 4 if code_pool caps B=5)
    bool   in_high_batch = false;
    int    low_batch_streak = 0;
    double accept_ema = kInitAcceptEma;
    bool   accept_ema_init = false;
    int    low_accept_streak = 0;
    int    bypass_remaining = 0;
    bool   in_probe = false;

    // Wave P5.4 v2 / Commit-3 M5-S1.3 state.
    int    max_gamma3_batch = kMaxGamma3Batch;
    int    max_gamma1_batch = kMaxGamma1Batch;
    double gamma1_min_rate = kGamma1MinRate;
    double acc_rate_ema = kInitAccRateEma;
    bool   acc_rate_ema_init = false;
    bool   gamma1_enabled = true;
    bool   allow_magicdec_override = true;
    int    v2_down_cooldown_steps = kDownCooldownStepsV2;
    int    v2_high_batch_cooldown = 0;
    bool   v2_in_high_batch = false;

    void configure_for_tp(int tp_world) {
        if (tp_world <= 1) {
            max_gamma3_batch = 1;
            max_gamma1_batch = 1;
            gamma1_min_rate = 0.85;
            gamma1_enabled = false;
            allow_magicdec_override = false;
            v2_down_cooldown_steps = 4;
        } else {
            // M5-S1.3 TP2/TP4 calibrated inflection: B=1..4 uses gamma=3 (T_ver<=16, zero T_ver=20
            // eviction churn, -2.96 MiB code_pool); B>=5 scales out immediately to pure B*1 decode
            // (eliminates B=5 T=0.7/1.0 regression vs B=4 & cuts ITL ~3x), with 4-step cooldown on B=5->4.
            max_gamma3_batch = 4;
            max_gamma1_batch = 4;
            gamma1_min_rate = 0.85;
            gamma1_enabled = false;
            allow_magicdec_override = false;
            v2_down_cooldown_steps = 4;
        }
        v2_high_batch_cooldown = 0;
        v2_in_high_batch = false;
    }

    void reset() {
        in_high_batch = false;
        low_batch_streak = 0;
        accept_ema = kInitAcceptEma;
        accept_ema_init = false;
        low_accept_streak = 0;
        bypass_remaining = 0;
        in_probe = false;
        acc_rate_ema = kInitAccRateEma;
        acc_rate_ema_init = false;
        gamma1_enabled = true;
        v2_high_batch_cooldown = 0;
        v2_in_high_batch = false;
    }

    // Pure-function cost gate (Commit-2 M5-S1.1): decides whether splitting a mixed decode batch
    // (`b_mtp` MTP-eligible + `b_plain` constrained/penalty/logprobs slots) into two sequential
    // decode_batch passes beats a single unified plain decode_batch sharing one weight read.
    // On bandwidth-bound MoE decode, split wins iff:
    //   E > cost_mult + (cost_mult - 1.0) * (b_plain / b_mtp)
    // where cost_mult = (t_mtp + t_plain) / t_unified (~2.40 greedy, ~2.80 stochastic).
    // Transient plain slots (`rem_toks < 2` or tight `rem_kv`) never split so they retire in 1 step.
    static constexpr bool should_split_mtp_plain(int b_mtp, int b_plain,
                                                 double expected_emit_per_step,
                                                 bool any_stochastic,
                                                 bool plain_only_transient = false) noexcept {
        if (b_mtp <= 0) return false;
        if (b_plain <= 0) return true;
        if (plain_only_transient) return false;
        const double cost_mult = any_stochastic ? 2.80 : 2.40;
        const double break_even_emit =
            cost_mult + (cost_mult - 1.0) * (double(b_plain) / double(b_mtp));
        return expected_emit_per_step > break_even_emit;
    }

    // Call once per decode step with active batch size `B` (returns true if MTP should be attempted).
    bool allow_mtp(int B) {
        if (B <= 0) return false;
        // 1. Scale-out to B > max_mtp_batch is 0-step immediate.
        if (B > max_mtp_batch) {
            in_high_batch = true;
            low_batch_streak = 0;
            return false;
        }
        // 2. Scale-in from B > max_mtp_batch requires kDownCooldownSteps consecutive B <= max_mtp_batch steps.
        if (in_high_batch) {
            ++low_batch_streak;
            if (low_batch_streak < kDownCooldownSteps) return false;
            in_high_batch = false;
            low_batch_streak = 0;
        }
        // 3. Low-acceptance bypass with periodic 1-step probe recovery.
        if (bypass_remaining > 0) {
            --bypass_remaining;
            return false;
        }
        return true;
    }

    // Wave P5.4 v2 / M5-S1.3: select draft depth gamma in {0, 1, 3} for active batch size `B` and max sequence pos.
    // Applies 0-step immediate scale-out and `v2_down_cooldown_steps` scale-in cooldown at
    // `batch_cap = max(max_gamma3_batch, max_gamma1_batch)` (so TP4 B=4<->5 & TP1 B=1<->2 both get hysteresis).
    int select_gamma(int B, int max_pos = 0) {
        const int batch_cap = std::max(max_gamma3_batch, max_gamma1_batch);
        if (B <= 0 || B > batch_cap) {
            v2_in_high_batch = true;
            v2_high_batch_cooldown = 0;
            return 0;
        }
        if (v2_in_high_batch) {
            ++v2_high_batch_cooldown;
            const int cd = std::max(1, v2_down_cooldown_steps);
            if (v2_high_batch_cooldown < cd) return 0;
            v2_in_high_batch = false;
            v2_high_batch_cooldown = 0;
        }
        if (bypass_remaining > 0) {
            --bypass_remaining;
            return 0;
        }
        const bool magic_ok = allow_magicdec_override && (max_pos >= kMagicDecPos);
        if (B <= max_gamma3_batch || (B == 5 && max_gamma3_batch >= 4 && magic_ok)) {
            return 3;
        }
        return (gamma1_enabled || magic_ok) ? 1 : 0;
    }

    // Call after each MTP step with mean emitted tokens per step (e.g. 1.0..4.0).
    void record_accept(double mean_emitted_tok_per_step) {
        if (!accept_ema_init) {
            accept_ema = mean_emitted_tok_per_step;
            accept_ema_init = true;
        } else {
            accept_ema = kEmaAlpha * mean_emitted_tok_per_step + (1.0 - kEmaAlpha) * accept_ema;
        }
        if (in_probe) {
            if (mean_emitted_tok_per_step < kLowAcceptThreshold) {
                bypass_remaining = kBypassProbeSteps;
                in_probe = true;
                low_accept_streak = 0;
            } else {
                in_probe = false;
                accept_ema = mean_emitted_tok_per_step;
                low_accept_streak = 0;
            }
            return;
        }
        if (accept_ema < kLowAcceptThreshold) {
            ++low_accept_streak;
            if (low_accept_streak >= kLowAcceptStreak) {
                bypass_remaining = kBypassProbeSteps;
                in_probe = true;
                low_accept_streak = 0;
            }
        } else {
            low_accept_streak = 0;
        }
    }

    // Wave P5.4 v2: record both emitted tokens/step and per-draft acceptance rate [0, 1].
    // Asymmetric hysteresis on acc_rate_ema controls gamma=1 for B in [5..8].
    // For gamma==1, avoids false low-accept bypass when acc_rate_ema >= 0.25 (only bypasses severe collapse).
    void record_accept_v2(double mean_emitted_tok_per_step, double accept_rate_per_draft, int gamma = 3) {
        const double rate = std::clamp(accept_rate_per_draft, 0.0, 1.0);
        if (!acc_rate_ema_init) {
            acc_rate_ema = rate;
            acc_rate_ema_init = true;
        } else {
            acc_rate_ema = kEmaAlpha * rate + (1.0 - kEmaAlpha) * acc_rate_ema;
        }
        if (gamma1_enabled && acc_rate_ema < (gamma1_min_rate - kGamma1Margin)) {
            gamma1_enabled = false;
        } else if (!gamma1_enabled && acc_rate_ema >= (gamma1_min_rate + kGamma1Margin)) {
            gamma1_enabled = true;
        }
        if (gamma == 1) {
            // Update accept_ema without letting gamma=1's natural max (2.0) falsely trip gamma=3 bypass.
            if (!accept_ema_init) {
                accept_ema = mean_emitted_tok_per_step;
                accept_ema_init = true;
            } else {
                accept_ema = kEmaAlpha * mean_emitted_tok_per_step + (1.0 - kEmaAlpha) * accept_ema;
            }
            if (in_probe) {
                if (rate < 0.25) {
                    bypass_remaining = kBypassProbeSteps;
                    in_probe = true;
                    low_accept_streak = 0;
                } else {
                    in_probe = false;
                    low_accept_streak = 0;
                }
                return;
            }
            if (acc_rate_ema < 0.25) {
                ++low_accept_streak;
                if (low_accept_streak >= kLowAcceptStreak) {
                    bypass_remaining = kBypassProbeSteps;
                    in_probe = true;
                    low_accept_streak = 0;
                }
            } else {
                low_accept_streak = 0;
            }
            return;
        }
        record_accept(mean_emitted_tok_per_step);
    }
};


// Phase 4A Wave 4 (ICD-1 §4 & ICD-3 CL-4): Four-state Lazy Parking machine, Active/Parked compact partitioning,
// P0-hardened ResumeParked (LCP + EOS speculative over-commit tolerance <= 6 + even M_even alignment),
// and Rank-0 4-dimensional proactive LRU reclaim planner (slots / pages / host_bytes / stage_frames).
enum class SlotPhase : uint8_t {
    Free = 0,
    Active = 1,
    ParkPending = 2,
    Parked = 3,
};

struct ParkedVlSpan {
    int32_t start_pos = 0;
    int32_t n_tokens = 0;
    uint8_t sha256[32]{};
};

struct ParkedSlotMeta {
    SlotPhase phase = SlotPhase::Free;
    std::vector<int32_t> committed_tokens;  // exact committed tokens [0 .. committed_len) resident in HPU KV
    std::vector<ParkedVlSpan> vl_spans;     // Phase 9A: content SHA-256 of image/video spans for 0% resume collision
    int committed_len = 0;
    int replay_min_pos = 0;
    int last_saved_pfx_len = 0;
    int pages_reserved = 0;                 // shrunk via CMD_KV_RESERVE(s, committed_len) on entering ParkPending
    uint64_t est_private_bytes = 0;
    uint64_t prefix_lease_id = 0;
    uint64_t prefix_pin_id = 0;
    uint64_t prefix_pin_owner_id = 0;
    uint64_t park_pending_since_ns = 0;     // CL-4 100 ms grace window start
    uint64_t parked_since_ns = 0;           // CL-4 2.0 s minimum protection start
    uint64_t last_use_ns = 0;               // LRU timestamp
    bool c1_replicated = false;

    void clear_to_free() {
        phase = SlotPhase::Free;
        committed_tokens.clear();
        vl_spans.clear();
        committed_len = 0;
        replay_min_pos = 0;
        last_saved_pfx_len = 0;
        pages_reserved = 0;
        est_private_bytes = 0;
        prefix_lease_id = 0;
        prefix_pin_id = 0;
        prefix_pin_owner_id = 0;
        park_pending_since_ns = 0;
        parked_since_ns = 0;
        last_use_ns = 0;
        c1_replicated = false;
    }
};

struct ParkResumeMatch {
    bool found = false;
    int slot = -1;
    int lcp_len = 0;       // exact LCP M between committed_tokens and incoming prompt
    int resume_pos = 0;    // M_even = min(M, new_len - 1) & ~1 (strictly even and < new_len)
    int committed_len = 0;
    bool was_park_pending = false;
};

struct ParkCompactMove {
    int src = -1;
    int dst = -1;
    bool dst_was_free = false;  // true -> 1-way D2D copy + release src; false -> bidirectional swap
};

class LazyParkTable {
public:
    static constexpr uint64_t kParkGraceNs             = 100ull * 1000000ull;        // CL-4: 100 ms grace
    static constexpr uint64_t kMinParkProtectNs        = 2ull * 1000000000ull;       // CL-4: 2.0 s protection
    static constexpr uint64_t kIdleExpireInteractiveNs = 120ull * 1000000000ull;     // RFC §5.5 interactive TTL
    static constexpr uint64_t kIdleExpireThroughputNs  = 30ull * 1000000000ull;      // RFC §5.5 throughput TTL
    static constexpr int      kMaxSpecOvercommit       = 6;                          // §0 #3: committed - M <= 6
    static constexpr int      kMinResumeTokens         = 2;                          // minimum even M_even >= 2
    static constexpr int      kMinReplayMargin         = 128;                        // SWA window for YOCO rmin

    LazyParkTable() = default;

    void init(int num_slots, bool throughput_profile = false, int match_align = 2) {
        if (num_slots < 0) num_slots = 0;
        num_slots_ = num_slots;
        match_align_ = (match_align >= 1) ? match_align : 1;
        idle_expire_ns_ = throughput_profile ? kIdleExpireThroughputNs : kIdleExpireInteractiveNs;
        slots_.assign(size_t(num_slots_), ParkedSlotMeta{});
    }

    int num_slots() const noexcept { return num_slots_; }
    uint64_t idle_expire_ns() const noexcept { return idle_expire_ns_; }
    int match_align() const noexcept { return match_align_; }

    SlotPhase phase(int s) const noexcept {
        if (s < 0 || s >= num_slots_) return SlotPhase::Free;
        return slots_[size_t(s)].phase;
    }

    const ParkedSlotMeta& slot_meta(int s) const { return slots_.at(size_t(s)); }
    ParkedSlotMeta& slot_meta_mut(int s) { return slots_.at(size_t(s)); }

    int count_phase(SlotPhase p) const noexcept {
        int c = 0;
        for (const auto& m : slots_) {
            if (m.phase == p) ++c;
        }
        return c;
    }

    int active_count() const noexcept { return count_phase(SlotPhase::Active); }
    int park_pending_count() const noexcept { return count_phase(SlotPhase::ParkPending); }
    int parked_count() const noexcept { return count_phase(SlotPhase::Parked); }
    int free_count() const noexcept { return count_phase(SlotPhase::Free); }
    int a_eff() const noexcept { return active_count() + park_pending_count(); }

    void mark_active(int s, uint64_t now_ns) {
        if (s < 0 || s >= num_slots_) return;
        slots_[size_t(s)].clear_to_free();
        slots_[size_t(s)].phase = SlotPhase::Active;
        slots_[size_t(s)].last_use_ns = now_ns;
    }

    void mark_free(int s) {
        if (s < 0 || s >= num_slots_) return;
        slots_[size_t(s)].clear_to_free();
    }

    void enter_park_pending(int s, ParkedSlotMeta meta, uint64_t now_ns) {
        if (s < 0 || s >= num_slots_) return;
        meta.phase = SlotPhase::ParkPending;
        meta.committed_len = int(meta.committed_tokens.size());
        meta.park_pending_since_ns = now_ns;
        meta.parked_since_ns = now_ns;
        meta.last_use_ns = now_ns;
        slots_[size_t(s)] = std::move(meta);
    }

    ParkedSlotMeta take_for_resume(int s, uint64_t now_ns) {
        ParkedSlotMeta taken = std::move(slots_.at(size_t(s)));
        slots_[size_t(s)].clear_to_free();
        slots_[size_t(s)].phase = SlotPhase::Active;
        slots_[size_t(s)].last_use_ns = now_ns;
        return taken;
    }

    // Restore a previously claimed Parked/ParkPending slot (e.g. if a batch_admit entry is pushed back
    // before prefill begins), preserving its original parked_since_ns, committed_tokens, and lease.
    void restore_parked(int s, ParkedSlotMeta meta) {
        if (s < 0 || s >= num_slots_) return;
        meta.phase = SlotPhase::Parked;
        meta.committed_len = int(meta.committed_tokens.size());
        slots_[size_t(s)] = std::move(meta);
    }

    // Move a Parked or ParkPending slot `src` into a Free slot `dst` (promoting to Parked at `dst`).
    void displace_to_free(int src, int dst, uint64_t now_ns) {
        if (src < 0 || src >= num_slots_ || dst < 0 || dst >= num_slots_ || src == dst) return;
        ParkedSlotMeta moved = std::move(slots_[size_t(src)]);
        slots_[size_t(src)].clear_to_free();
        if (moved.phase == SlotPhase::ParkPending) {
            moved.phase = SlotPhase::Parked;
            moved.parked_since_ns = now_ns;
        }
        slots_[size_t(dst)] = std::move(moved);
    }

    static constexpr int bucket_for_count(int n, int max_slots) noexcept {
        if (n <= 0) return 0;
        int b = 1;
        if (n <= 1) b = 1;
        else if (n <= 2) b = 2;
        else if (n <= 4) b = 4;
        else if (n <= 8) b = 8;
        else if (n <= 16) b = 16;
        else if (n <= 32) b = 32;
        else b = 64;
        return (b > max_slots) ? max_slots : b;
    }

    static int compute_lcp(const std::vector<int32_t>& a, const std::vector<int32_t>& b) noexcept {
        const size_t lim = std::min(a.size(), b.size());
        size_t k = 0;
        while (k + 64u <= lim && std::memcmp(a.data() + k, b.data() + k, 64u * sizeof(int32_t)) == 0) {
            k += 64u;
        }
        while (k < lim && a[k] == b[k]) ++k;
        return int(k);
    }

    static int clamp_lcp_for_vl(int lcp, const std::vector<ParkedVlSpan>& a,
                                const std::vector<ParkedVlSpan>* b_ptr) noexcept {
        const bool b_empty = (!b_ptr || b_ptr->empty());
        if (a.empty() && b_empty) return lcp;
        const size_t na = a.size();
        const size_t nb = b_empty ? 0u : b_ptr->size();
        size_t ia = 0, ib = 0;
        while (ia < na || ib < nb) {
            const bool ha = (ia < na && a[ia].start_pos < lcp);
            const bool hb = (ib < nb && (*b_ptr)[ib].start_pos < lcp);
            if (!ha && !hb) break;
            if (ha && !hb) {
                lcp = std::min(lcp, int(a[ia].start_pos));
                break;
            }
            if (!ha && hb) {
                lcp = std::min(lcp, int((*b_ptr)[ib].start_pos));
                break;
            }
            const auto& sa = a[ia];
            const auto& sb = (*b_ptr)[ib];
            if (sa.start_pos != sb.start_pos || sa.n_tokens != sb.n_tokens ||
                std::memcmp(sa.sha256, sb.sha256, 32u) != 0) {
                lcp = std::min(lcp, int(std::min(sa.start_pos, sb.start_pos)));
                break;
            }
            // Never split inside an image/video span
            if (sa.start_pos + sa.n_tokens > lcp) {
                lcp = std::min(lcp, int(sa.start_pos));
                break;
            }
            ++ia;
            ++ib;
        }
        return lcp;
    }

    // Evaluate whether `prompt_ids` can resume from parked/park-pending slot `s` safely (§0 #3 + Phase 9A VL SHA-256).
    ParkResumeMatch match_slot(int s, const std::vector<int32_t>& prompt_ids, int pinned_prefill_slot = -1,
                               const std::vector<ParkedVlSpan>* prompt_vl_spans = nullptr) const noexcept {
        ParkResumeMatch out;
        if (s < 0 || s >= num_slots_ || s == pinned_prefill_slot) return out;
        const int new_len = int(prompt_ids.size());
        if (new_len <= kMinResumeTokens) return out;
        const auto& m = slots_[size_t(s)];
        if (m.phase != SlotPhase::ParkPending && m.phase != SlotPhase::Parked) return out;
        if (m.committed_len < kMinResumeTokens || int(m.committed_tokens.size()) < m.committed_len) return out;

        const int raw_lcp = compute_lcp(m.committed_tokens, prompt_ids);
        const int lcp = clamp_lcp_for_vl(raw_lcp, m.vl_spans, prompt_vl_spans);
        // §0 #3: tolerate EOS + up to 5 speculative over-committed tokens (`committed - M <= 6`).
        if (m.committed_len - lcp > kMaxSpecOvercommit) return out;
        // Must leave >= 1 token to prefill for next-token logits, and align start_off downward to EVEN parity
        // (some model architectures such as DSV4.1 require even parity via match_align=2).
        const int m_cap = std::min(lcp, new_len - 1);
        const int align = (match_align_ >= 1) ? match_align_ : 1;
        const int m_even = (align == 1) ? m_cap : ((m_cap / align) * align);
        if (m_even < kMinResumeTokens || m_even >= new_len) return out;
        // Preserve full 128-token SWA validity in decoder layers 21..39 when YOCO skipped earlier decoder layers.
        if (m.replay_min_pos > 0 && (m_even - m.replay_min_pos) < kMinReplayMargin) return out;

        out.found = true;
        out.slot = s;
        out.lcp_len = lcp;
        out.resume_pos = m_even;
        out.committed_len = m.committed_len;
        out.was_park_pending = (m.phase == SlotPhase::ParkPending);
        return out;
    }

    ParkResumeMatch find_best_resume(const std::vector<int32_t>& prompt_ids, int pinned_prefill_slot = -1,
                                     const std::vector<ParkedVlSpan>* prompt_vl_spans = nullptr) const noexcept {
        ParkResumeMatch best;
        uint64_t best_use_ns = 0;
        for (int s = 0; s < num_slots_; ++s) {
            const ParkResumeMatch cand = match_slot(s, prompt_ids, pinned_prefill_slot, prompt_vl_spans);
            if (!cand.found) continue;
            const uint64_t cand_use = slots_[size_t(s)].last_use_ns;
            const bool better =
                !best.found ||
                (cand.resume_pos > best.resume_pos) ||
                (cand.resume_pos == best.resume_pos && cand.was_park_pending && !best.was_park_pending) ||
                (cand.resume_pos == best.resume_pos && cand.was_park_pending == best.was_park_pending &&
                 cand_use > best_use_ns);
            if (better) {
                best = cand;
                best_use_ns = cand_use;
            }
        }
        return best;
    }

    // CL-4 deferred compaction & Active/Parked compact partitioning:
    //   - Promotes ParkPending -> Parked when grace >= 100 ms, OR when dropping a bucket boundary
    //     (especially 2->1 unlocking C1/C1 Tree!), OR when `force_promote_pending` is set.
    //   - Compacts Active U ParkPending into [0 .. A_eff-1] and Parked/Free into [A_eff .. N-1]
    //     with minimal swaps, NEVER moving `pinned_prefill_slot`!
    std::vector<ParkCompactMove> plan_compaction(uint64_t now_ns, int pinned_prefill_slot = -1,
                                                 bool force_promote_pending = false) {
        int act_cnt = 0;
        int pend_cnt = 0;
        int max_low_p1 = 0;
        int sole_active_slot = -1;
        for (int s = 0; s < num_slots_; ++s) {
            const SlotPhase p = slots_[size_t(s)].phase;
            if (p == SlotPhase::Active) {
                if (s != pinned_prefill_slot) {
                    ++act_cnt;
                    sole_active_slot = s;
                }
                max_low_p1 = s + 1;
            } else if (p == SlotPhase::ParkPending) {
                ++pend_cnt;
                max_low_p1 = s + 1;
            }
        }
        const bool need_c1_move = (act_cnt == 1 && sole_active_slot > 0 && pinned_prefill_slot != 0);
        const bool bucket_drops = (act_cnt > 0 && pend_cnt > 0) &&
                                  (bucket_for_count(act_cnt, num_slots_) < bucket_for_count(max_low_p1, num_slots_));
        const bool promote_all_pending = force_promote_pending || bucket_drops || need_c1_move;

        for (int s = 0; s < num_slots_; ++s) {
            auto& m = slots_[size_t(s)];
            if (m.phase == SlotPhase::ParkPending) {
                const bool grace_expired = (now_ns >= m.park_pending_since_ns) &&
                                           ((now_ns - m.park_pending_since_ns) >= kParkGraceNs);
                if (promote_all_pending || grace_expired) {
                    m.phase = SlotPhase::Parked;
                    m.parked_since_ns = now_ns;
                }
            }
        }

        auto is_low = [&](int s) -> bool {
            const SlotPhase p = slots_[size_t(s)].phase;
            return (p == SlotPhase::Active || p == SlotPhase::ParkPending);
        };
        std::vector<ParkCompactMove> moves;
        int lo = 0;
        int hi = num_slots_ - 1;
        while (lo < hi) {
            while (lo < hi && (lo == pinned_prefill_slot || is_low(lo))) ++lo;
            while (lo < hi && (hi == pinned_prefill_slot || !is_low(hi))) --hi;
            if (lo < hi) {
                const bool dst_free = (slots_[size_t(lo)].phase == SlotPhase::Free);
                moves.push_back(ParkCompactMove{hi, lo, dst_free});
                std::swap(slots_[size_t(hi)], slots_[size_t(lo)]);
                ++lo;
                --hi;
            }
        }
        return moves;
    }

    // Find lowest non-Active placement slot for a new request so Active stays packed in [0 .. A-1].
    // If that lowest slot holds a Parked/ParkPending entry, pairs it with the highest Free slot for 1-way displace.
    // Returns -1 if no Free slot exists (caller must invoke reclaim_parked_for(need_slots=1, ...)).
    int find_slot_for_new_active(int pinned_prefill_slot, int& out_displace_src, int& out_free_dst) const noexcept {
        out_displace_src = -1;
        out_free_dst = -1;
        int target = -1;
        for (int s = 0; s < num_slots_; ++s) {
            if (s == pinned_prefill_slot) continue;
            if (slots_[size_t(s)].phase != SlotPhase::Active) {
                target = s;
                break;
            }
        }
        if (target < 0) return -1;
        if (slots_[size_t(target)].phase == SlotPhase::Free) {
            return target;
        }
        for (int f = num_slots_ - 1; f > target; --f) {
            if (f == pinned_prefill_slot) continue;
            if (slots_[size_t(f)].phase == SlotPhase::Free) {
                out_displace_src = target;
                out_free_dst = f;
                return target;
            }
        }
        return -1;
    }

    // 4-dimensional deficit predicate shared by live Rank-0 reclaim loop and L0 planner.
    static constexpr bool has_reclaim_deficit(int cur_free_slots, int cur_admit_free_pages,
                                              uint64_t cur_avail_host_bytes, int cur_stage_avail_frames,
                                              int need_slots, int need_pages,
                                              uint64_t need_host_bytes, int need_stage_frames) noexcept {
        if (need_slots > 0 && cur_free_slots < need_slots) return true;
        if (need_pages > 0 && cur_admit_free_pages < need_pages) return true;
        if (need_host_bytes > 0 && cur_avail_host_bytes < need_host_bytes) return true;
        if (need_stage_frames > 0 && cur_stage_avail_frames < need_stage_frames) return true;
        return false;
    }

    // Pick next LRU eviction victim per ICD-3 CL-4:
    //   Tier 1: Parked with age >= 2.0 s (smallest last_use_ns, tie-break highest slot)
    //   Tier 2: Parked with age <  2.0 s (emergency break, smallest last_use_ns)
    //   Tier 3: ParkPending (last-resort emergency, smallest last_use_ns)
    int pick_evict_victim(uint64_t now_ns, int protect_slot = -1, int pinned_prefill_slot = -1) const noexcept {
        int best_t1 = -1, best_t2 = -1, best_t3 = -1;
        uint64_t best_ts1 = ~0ull, best_ts2 = ~0ull, best_ts3 = ~0ull;
        for (int s = num_slots_ - 1; s >= 0; --s) {
            if (s == protect_slot || s == pinned_prefill_slot) continue;
            const auto& m = slots_[size_t(s)];
            if (m.phase == SlotPhase::Parked) {
                const bool protected_2s = (now_ns < m.parked_since_ns) ||
                                          ((now_ns - m.parked_since_ns) < kMinParkProtectNs);
                if (!protected_2s) {
                    if (best_t1 < 0 || m.last_use_ns < best_ts1) {
                        best_t1 = s;
                        best_ts1 = m.last_use_ns;
                    }
                } else {
                    if (best_t2 < 0 || m.last_use_ns < best_ts2) {
                        best_t2 = s;
                        best_ts2 = m.last_use_ns;
                    }
                }
            } else if (m.phase == SlotPhase::ParkPending) {
                if (best_t3 < 0 || m.last_use_ns < best_ts3) {
                    best_t3 = s;
                    best_ts3 = m.last_use_ns;
                }
            }
        }
        if (best_t1 >= 0) return best_t1;
        if (best_t2 >= 0) return best_t2;
        return best_t3;
    }

    // Pure-CPU 4-dimensional reclaim planner (returns ordered victim list to satisfy slots/pages/host/stage).
    std::vector<int> plan_reclaim_for(int cur_free_slots, int cur_admit_free_pages,
                                      uint64_t cur_avail_host_bytes, int cur_stage_avail_frames,
                                      int need_slots, int need_pages,
                                      uint64_t need_host_bytes, int need_stage_frames,
                                      uint64_t now_ns, int protect_slot = -1,
                                      int pinned_prefill_slot = -1) const {
        std::vector<int> victims;
        std::vector<uint8_t> chosen(size_t(num_slots_), 0u);
        int f_slots = cur_free_slots;
        int f_pages = cur_admit_free_pages;
        uint64_t f_host = cur_avail_host_bytes;
        int f_stage = cur_stage_avail_frames;
        while (has_reclaim_deficit(f_slots, f_pages, f_host, f_stage,
                                   need_slots, need_pages, need_host_bytes, need_stage_frames)) {
            int best_t1 = -1, best_t2 = -1, best_t3 = -1;
            uint64_t best_ts1 = ~0ull, best_ts2 = ~0ull, best_ts3 = ~0ull;
            for (int s = num_slots_ - 1; s >= 0; --s) {
                if (chosen[size_t(s)] || s == protect_slot || s == pinned_prefill_slot) continue;
                const auto& m = slots_[size_t(s)];
                if (m.phase == SlotPhase::Parked) {
                    const bool prot = (now_ns < m.parked_since_ns) ||
                                      ((now_ns - m.parked_since_ns) < kMinParkProtectNs);
                    if (!prot) {
                        if (best_t1 < 0 || m.last_use_ns < best_ts1) { best_t1 = s; best_ts1 = m.last_use_ns; }
                    } else {
                        if (best_t2 < 0 || m.last_use_ns < best_ts2) { best_t2 = s; best_ts2 = m.last_use_ns; }
                    }
                } else if (m.phase == SlotPhase::ParkPending) {
                    if (best_t3 < 0 || m.last_use_ns < best_ts3) { best_t3 = s; best_ts3 = m.last_use_ns; }
                }
            }
            const int v = (best_t1 >= 0) ? best_t1 : ((best_t2 >= 0) ? best_t2 : best_t3);
            if (v < 0) break;
            chosen[size_t(v)] = 1u;
            victims.push_back(v);
            const auto& vm = slots_[size_t(v)];
            ++f_slots;
            f_pages += vm.pages_reserved;
            f_stage += vm.pages_reserved;
            f_host += vm.est_private_bytes;
        }
        return victims;
    }

    std::vector<int> expired_parked_slots(uint64_t now_ns, int pinned_prefill_slot = -1) const {
        std::vector<int> out;
        if (idle_expire_ns_ == 0ull) return out;
        for (int s = 0; s < num_slots_; ++s) {
            if (s == pinned_prefill_slot) continue;
            const auto& m = slots_[size_t(s)];
            if (m.phase == SlotPhase::Parked && now_ns >= m.parked_since_ns &&
                (now_ns - m.parked_since_ns) >= idle_expire_ns_) {
                out.push_back(s);
            }
        }
        return out;
    }

    uint64_t next_deadline_ns() const noexcept {
        uint64_t dl = 0ull;
        for (const auto& m : slots_) {
            uint64_t cand = 0ull;
            if (m.phase == SlotPhase::ParkPending) {
                cand = m.park_pending_since_ns + kParkGraceNs;
            } else if (m.phase == SlotPhase::Parked && idle_expire_ns_ > 0ull) {
                cand = m.parked_since_ns + idle_expire_ns_;
            }
            if (cand != 0ull && (dl == 0ull || cand < dl)) dl = cand;
        }
        return dl;
    }

    bool check_partition_invariant(int pinned_prefill_slot = -1) const noexcept {
        bool seen_high = false;
        for (int s = 0; s < num_slots_; ++s) {
            if (s == pinned_prefill_slot) continue;
            const SlotPhase p = slots_[size_t(s)].phase;
            const bool low = (p == SlotPhase::Active || p == SlotPhase::ParkPending);
            if (!low) seen_high = true;
            else if (seen_high) return false;
        }
        return true;
    }

private:
    int num_slots_ = 0;
    uint64_t idle_expire_ns_ = kIdleExpireInteractiveNs;
    int match_align_ = 2;
    std::vector<ParkedSlotMeta> slots_;
};



// ---------------------------------------------------------------------------
// Model-agnostic cluster serving control laws (hoisted to Layer-2 for Route 2A)
// ---------------------------------------------------------------------------

inline int k_fold_for_batch(int B_local) {
    if (B_local <= 0) {
        throw std::invalid_argument("g2m: invalid B_local=" + std::to_string(B_local) + " for k_fold_for_batch");
    }
    if (B_local <= 16) return 6;
    if (B_local <= 32) return 3;
    if (B_local <= 64) return 2;
    throw std::invalid_argument("g2m: unsupported B_local=" + std::to_string(B_local) + " for k_fold_for_batch");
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

    // Issue #5 P1-2 + W4.8 S8-8c: Promote multi-DP ResumeParked slot to replicated dummy_slot
    // so long continuations unlock full SP4/SP8 + PrefillStage instead of single-rank dp_mode=true:
    //   - host_kv_offload=true : promote whenever delta > dp_resume_slice_cap (prevents R_dec wrap)
    //   - host_kv_offload=false: promote whenever delta >= 2048 (escapes 21x single-rank 40L pf256
    //     cliff on 8c DP8xEP8 [~1.58K -> ~30K+ tok/s] while keeping short tails <2048 0-ms in-place)
    static constexpr bool should_promote_multi_dp_park_to_dummy(
        bool single_dp, bool host_kv_offload_enabled, bool resumed_from_park,
        int prompt_len, int park_resume_pos, int decode_linear_cap,
        int min_radix_block = 256) {
        if (single_dp || !resumed_from_park) return false;
        if (park_resume_pos < min_radix_block || (park_resume_pos & 1) != 0) return false;
        const int delta = prompt_len - park_resume_pos;
        if (host_kv_offload_enabled) {
            return delta > dp_resume_slice_cap(decode_linear_cap);
        }
        constexpr int kHbmResidentPromoteMinDelta = 2048;
        return delta >= kHbmResidentPromoteMinDelta;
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

// W4.5 S8: Single-source-of-truth SP4 256-token alignment base matching prefill_engine:5694-5717.
// On non-256-aligned cache hits, prefill requires >= 128 tokens of pf128_(21L) alignment headroom
// before entering 4-card/8-card SP4 macros (off % 256 == 0):
//   - off <= 0                      -> 0
//   - off % 256 == 0                -> off (already aligned; 0 headroom needed)
//   - off % 256 in [1..128]         -> next 256-aligned boundary (align_rem in [128..255])
//   - off % 256 in [129..255]       -> next 256-aligned boundary + 256 (headroom in [257..383])
// Closed-form `((off + 128) + 255) & ~255` covers both non-zero subcases identically to prefill_engine.
constexpr int sp4_align_base(int off) noexcept {
    if (off <= 0) return 0;
    return ((off % 256) == 0) ? off : (((off + 128) + 255) & ~255);
}

// W4.8 S8-8c: Topology-aware solo prefill slice & minimum SP4/SP8 alignment threshold.
// - 4c TP4 (ws=4, tp4=true): full SP4 macro = 8192 (4*2048); min SP4 macro under Track C host_offload = 4096 (4*1024).
// - 8c DP8xEP8 (ws=8, tp4=false): full SP8 macro = 8192 (8*1024); min SP8 macro = 1024 (8*128, sp4_128_ok).
// - 8c DP2xTP4 (ws=8, tp4=true): full SP macro = 8192; min SP macro = 4096 (8*512). Interactive slice=512
//   intentionally stays below min_sp_macro to preserve Gate 9 anti-jitter on active decode streams.
constexpr int sp_solo_slice_toks(int chunk_slice_toks, bool tp4, int world_size) noexcept {
    if (chunk_slice_toks <= 0) return 0;
    const int macro = (tp4 || world_size >= 8) ? 8192 : 4096;
    return (chunk_slice_toks > macro) ? chunk_slice_toks : macro;
}

constexpr int sp_min_align_macro_toks(bool tp4, int world_size) noexcept {
    if (tp4) return 4096;
    if (world_size >= 8) return 1024;
    return 4096;
}

constexpr int sp_aligned_slice_limit(int off, int total, int cur_slice_toks,
                                     bool tp4, int world_size) noexcept {
    if (cur_slice_toks <= 0) return total;
    const int min_macro = sp_min_align_macro_toks(tp4, world_size);
    const int slice_base = (cur_slice_toks >= min_macro && (off % 256) != 0)
                               ? sp4_align_base(off)
                               : off;
    const int lim = slice_base + cur_slice_toks;
    return (lim < total) ? lim : total;
}

// Per-request unbiased right-censored acceptance + mtp2.conf fusion tracker (+0 B HBM).
// W4.5: Dual-regime phase-aware tracking isolates <think> high-entropy tokens from post-</think>
// structured/tool_calls/answer output, and tracks per-slot Prompt Lookup acceptance honestly.
struct DynKSlotTracker {
    static constexpr double kGamma        = 0.80;   // Fast adaptation (~5-step half-life) for entropy shifts
    static constexpr double kSurvGamma    = 0.85;
    static constexpr double kSurvG3       = kSurvGamma * kSurvGamma * kSurvGamma;
    static constexpr double kPriorS       = 1.10;   // Weak neutral prior p_0 = 0.55 (allows rapid low/high move)
    static constexpr double kPriorM       = 2.00;
    static constexpr double kGuidedPriorP = 0.78;   // Calibrated constrained JSON/tool_calls cold-start prior
    static constexpr double kPlGamma      = 0.85;   // Prompt Lookup per-slot online acceptance decay
    static constexpr double kConfAlpha    = 0.35;
    static constexpr double kBiasAlpha    = 0.15;

    // Primary fields hold the Answer / Structured (!in_thinking) regime (100% legacy field compat).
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

    // Isolated <think> regime (prevents 100+ low-acceptance reasoning tokens from dragging down
    // structured tool_calls / JSON / answer speculation immediately after </think>).
    double think_ewma_s = kPriorS;
    double think_ewma_m = kPriorM;
    double think_surv_num[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double think_surv_den[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    double think_ewma_conf_p = 0.55;
    double think_conf_bias_ema = 0.0;
    uint32_t think_emp_obs = 0;
    uint32_t think_conf_obs = 0;

    // Online right-censored Prompt Lookup acceptance estimator for this slot.
    double pl_ewma_s = 0.0;
    double pl_ewma_m = 0.0;
    uint32_t pl_obs = 0;

    void reset() noexcept {
        ewma_s = kPriorS;
        ewma_m = kPriorM;
        think_ewma_s = kPriorS;
        think_ewma_m = kPriorM;
        for (int i = 0; i < 5; ++i) {
            surv_num[i] = 0.0;
            surv_den[i] = 0.0;
            think_surv_num[i] = 0.0;
            think_surv_den[i] = 0.0;
        }
        ewma_conf_p = 0.55;
        conf_bias_ema = 0.0;
        emp_obs = 0;
        conf_obs = 0;
        has_last_conf = false;
        last_conf_p = 0.55;
        think_ewma_conf_p = 0.55;
        think_conf_bias_ema = 0.0;
        think_emp_obs = 0;
        think_conf_obs = 0;
        pl_ewma_s = 0.0;
        pl_ewma_m = 0.0;
        pl_obs = 0;
    }

    // Unbiased MLE geometric acceptance rate p_emp in [0.02, 0.98].
    double p_hat_emp(bool in_thinking = false) const noexcept {
        const double s = in_thinking ? think_ewma_s : ewma_s;
        const double m = in_thinking ? think_ewma_m : ewma_m;
        const double p = (m > 1e-9) ? (s / m) : 0.55;
        return std::clamp(p, 0.02, 0.98);
    }

    // Fused acceptance rate combining unbiased empirical EWMA + auto-calibrated mtp2.conf.
    double p_hat_fused(bool in_thinking = false) const noexcept {
        const double pe = p_hat_emp(in_thinking);
        const uint32_t c_obs = in_thinking ? think_conf_obs : conf_obs;
        if (c_obs == 0) return pe;
        const double c_p = in_thinking ? think_ewma_conf_p : ewma_conf_p;
        const double c_b = in_thinking ? think_conf_bias_ema : conf_bias_ema;
        const uint32_t e_obs = in_thinking ? think_emp_obs : emp_obs;
        const double pc = std::clamp(c_p + c_b, 0.02, 0.98);
        // Cold-start (emp_obs <= 2): lean strongly on mtp2.conf for immediate high/low entropy detection;
        // Steady-state (emp_obs >= 4): anchor primarily on true empirical acceptance (75% emp / 25% conf).
        const double w_conf = (e_obs == 0) ? 0.65
                            : (e_obs == 1) ? 0.50
                            : (e_obs == 2) ? 0.40
                            : (e_obs == 3) ? 0.30
                                           : 0.25;
        return std::clamp((1.0 - w_conf) * pe + w_conf * pc, 0.02, 0.98);
    }

    static void decay_regime_precision(double& s, double& m, double (&sn)[5], double (&sd)[5]) noexcept {
        constexpr double kBypassDecay = 0.88;
        constexpr double kMinWeight   = 1.0;
        if (m > kMinWeight) {
            const double new_m = std::max(kMinWeight, m * kBypassDecay);
            const double scale = new_m / m;
            s *= scale;
            m = new_m;
        }
        for (int k = 0; k < 5; ++k) {
            sn[k] *= kBypassDecay;
            sd[k] *= kBypassDecay;
        }
    }

    // Bayesian forgetting during unobserved K=1 bypass steps:
    // Preserves posterior mean p_hat = ewma_s / ewma_m while decaying stale precision weight
    // (ewma_m -> floor 1.0, surv_den -> 0) so a single K=3 recovery probe cleanly detects a
    // genuine low-entropy regime shift without being drowned out by 16..32-step-old history.
    void observe_k1_bypass(bool in_thinking = false) noexcept {
        if (in_thinking) {
            decay_regime_precision(think_ewma_s, think_ewma_m, think_surv_num, think_surv_den);
        } else {
            decay_regime_precision(ewma_s, ewma_m, surv_num, surv_den);
        }
    }

    // W3 G3 + W4.5: Bayesian forgetting during Prompt-Lookup (pre-draft) steps + online PL acceptance tracking.
    // Prompt Lookup bypasses MTP drafting, so decay stale MTP precision weights on both regimes while
    // updating this slot's right-censored PL acceptance rate when `n_emit >= 1 && d_avail > 0`.
    void observe_pl_bypass(int n_emit = -1, int d_avail = 0) noexcept {
        decay_regime_precision(ewma_s, ewma_m, surv_num, surv_den);
        decay_regime_precision(think_ewma_s, think_ewma_m, think_surv_num, think_surv_den);
        if (n_emit >= 1 && d_avail > 0) {
            const int d_t = std::clamp(d_avail, 1, 5);
            const int a_t = std::clamp(n_emit - 1, 0, d_t);
            const int c_t = (a_t >= d_t) ? 1 : 0;
            pl_ewma_s = kPlGamma * pl_ewma_s + double(a_t);
            pl_ewma_m = kPlGamma * pl_ewma_m + double(a_t + (1 - c_t));
            ++pl_obs;
        }
    }

    // Honest right-censored expected accepted tokens E_PL(K) for Prompt Lookup hits given available
    // draft length `pre_draft_len` (0 => unknown/legacy caller, treated as full 5 drafts) and global PL rate.
    double expected_pl_accept(int K, int pre_draft_len, double global_pl_p) const noexcept {
        if (K <= 1) return 1.0;
        const int d_avail = (pre_draft_len > 0) ? std::min(pre_draft_len, 5) : 5;
        const int d_eff = std::clamp(std::min(K - 1, d_avail), 0, 5);
        if (d_eff <= 0) return 1.0;
        const double gp = std::clamp(global_pl_p, 0.10, 0.96);
        // Empirical Bayes shrinkage: smoothly blend per-slot PL rate with global PL prior.
        const double p_pl = (pl_obs > 0 && pl_ewma_m > 1e-9)
                                ? std::clamp((pl_ewma_s + 1.5 * gp) / (pl_ewma_m + 1.5), 0.08, 0.97)
                                : gp;
        double e_tot = 1.0;
        double cum = 1.0;
        for (int k = 0; k < d_eff; ++k) {
            cum *= p_pl;
            e_tot += cum;
        }
        return e_tot;
    }

    // Record one speculative verify step with `d_avail` draft tokens (1..5) and `n_emit` emitted tokens (1..d_avail+1).
    // When K=1 (d_avail == 0), applies mean-preserving Bayesian forgetting (no draft evidence was gathered).
    // W4.5: Routes `<think>` observations strictly into `think_*` so exiting `</think>` starts unpolluted.
    void observe_spec_step(int n_emit, int d_avail, bool conf_valid = false,
                           float conf_p1 = 0.0f, float conf_p_eff = 0.0f,
                           bool in_thinking = false) noexcept {
        if (d_avail <= 0) {
            observe_k1_bypass(in_thinking);
            return;
        }
        const int d_t = std::clamp(d_avail, 1, 5);
        const int a_t = std::clamp(n_emit - 1, 0, d_t);
        const int c_t = (a_t >= d_t) ? 1 : 0;

        double& r_s = in_thinking ? think_ewma_s : ewma_s;
        double& r_m = in_thinking ? think_ewma_m : ewma_m;
        double (&r_sn)[5] = in_thinking ? think_surv_num : surv_num;
        double (&r_sd)[5] = in_thinking ? think_surv_den : surv_den;
        double& r_cp = in_thinking ? think_ewma_conf_p : ewma_conf_p;
        double& r_cb = in_thinking ? think_conf_bias_ema : conf_bias_ema;
        uint32_t& r_eo = in_thinking ? think_emp_obs : emp_obs;
        uint32_t& r_co = in_thinking ? think_conf_obs : conf_obs;

        r_s = kGamma * r_s + double(a_t);
        r_m = kGamma * r_m + double(a_t + (1 - c_t));
        ++r_eo;

        const int tested = (a_t + 1 < d_t) ? (a_t + 1) : d_t;
        for (int k = 0; k < 5; ++k) {
            if (k < tested) {
                const double hit = (k < a_t) ? 1.0 : 0.0;
                r_sn[k] = kSurvGamma * r_sn[k] + hit;
                r_sd[k] = kSurvGamma * r_sd[k] + 1.0;
            } else {
                r_sn[k] *= kSurvG3;
                r_sd[k] *= kSurvG3;
            }
        }

        if (conf_valid && std::isfinite(conf_p_eff) && conf_p_eff >= 0.0f && conf_p_eff <= 1.0f) {
            const double p_inst = std::clamp(
                (std::isfinite(conf_p1) && conf_p1 >= 0.0f && conf_p1 <= 1.0f)
                    ? (0.5 * double(conf_p1) + 0.5 * double(conf_p_eff))
                    : double(conf_p_eff),
                0.02, 0.98);
            r_cp = (r_co == 0) ? p_inst : ((1.0 - kConfAlpha) * r_cp + kConfAlpha * p_inst);
            last_conf_p = p_inst;
            has_last_conf = true;
            ++r_co;
            // Online auto-calibration of mtp2.conf against observed step acceptance (handles T=0.7 & OOD drift)
            const double obs_p = double(a_t) / double(std::max(1, a_t + (1 - c_t)));
            const double err = obs_p - p_inst;
            r_cb = std::clamp((1.0 - kBiasAlpha) * r_cb + kBiasAlpha * err, -0.35, 0.35);
        }
    }

    // Expected emitted tokens E[acc(K)] for K in {1, 2, 3, 4, 6}, blending fresh per-depth survival
    // with unbiased fused geometric continuation (so untested tail depths recover cleanly from K=3 -> K=6!).
    // W4.5: Phase-aware (`in_thinking` selects isolated think regime; `!in_thinking && guided_constrained`
    // starts cold-start structured JSON/tool_calls from kGuidedPriorP instead of stale <think> history).
    double expected_accept(int K, bool is_tree6 = false, bool is_stoch = false,
                           bool in_thinking = false, bool guided_constrained = false) const noexcept {
        if (K <= 1) return 1.0;
        const int d_max = std::clamp(K - 1, 1, 5);
        double p_base = p_hat_fused(in_thinking);
        if (!in_thinking && guided_constrained && emp_obs <= 2) {
            // Smooth structured-grammar cold-start prior on immediate </think> -> JSON/tool_calls transition.
            const double w_g = 2.0 / (2.0 + double(emp_obs));
            p_base = std::clamp(w_g * std::max(p_base, kGuidedPriorP) + (1.0 - w_g) * p_base, 0.02, 0.98);
        }
        const double (&r_sn)[5] = in_thinking ? think_surv_num : surv_num;
        const double (&r_sd)[5] = in_thinking ? think_surv_den : surv_den;
        double e_tot = 1.0;
        double cum = 1.0;
        for (int k = 0; k < d_max; ++k) {
            // Only blend per-depth survival when fresh observations exist; untested depths smoothly fall back to p_base.
            const double w_s = r_sd[k] / (r_sd[k] + 2.5);
            const double s_k = (r_sd[k] > 1e-6) ? std::clamp(r_sn[k] / r_sd[k], 0.02, 0.98) : p_base;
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
    bool is_stoch_regime = false; // True when any active decode slot runs T>0 (isolated timing regime 1)
    int eff_ctx_pos = 0;        // Effective batch context length (straggler-weighted mean across active slots)
    double prior_ms_sel = 0.0;  // Batch-weighted prior step ms for (B_local, k_ver, use_batch_tree, slots)
};

struct DynKSlotView {
    const DynKSlotTracker* tracker = nullptr;
    uint64_t req_uid = 0;
    int ctx_pos = 0;
    bool is_stoch = false;
    bool has_pre_draft = false;
    int pre_draft_len = 0;
    bool in_thinking = false;
    bool guided_constrained = false;
};

struct DynKRankVote {
    int32_t best_k = 6;
    float tps_k1 = 0.0f;
    float tps_k3 = 0.0f;
    float tps_k6 = 0.0f;
    int32_t active_slots = 0;
};

// Live cross-rank Engine DP plan residency bitmask (+0 B HBM, published via ServerRpcBoard):
//   bits  0..5 : dspark_dp_[bi].built          (bi = 0..5 -> B in {1,2,4,8,16,64})
//   bits  8..13: dspark_dp_[bi].ctx_built[3]   (bi = 0..5)
//   bits 16..20: idx_mme_dp_seg_[ki][0] != nullptr (ki = 0..4 -> K in {6,3,2,1,4})
//   bit  31    : valid sentinel (1u; 0u = legacy caller without residency telemetry)
inline constexpr uint32_t kDynKResidencyValidBit = (1u << 31);

class SmartDynKController {
public:
    static constexpr int kNumRegimes = 2;  // 0: greedy (T<=1e-4), 1: stochastic (T>1e-4)
    static constexpr int kNumB = 5;    // B_local in {4, 6, 8, 12, 16}
    static constexpr int kNumK = 6;    // slots: 0->K1, 1->K2, 2->K3, 3->K4, 4->K6, 5->tree6
    static constexpr int kNumCtx = 6;  // ctx buckets: 0 (<=512), 1 (<=8K), 2 (<=48K), 3 (<=160K), 4 (<=384K), 5 (>384K)

    static constexpr double kDeadband     = 0.025;  // +2.5% net TPS required to change K
    static constexpr double kFastSwitch   = 0.080;  // >= +8.0% gain allows faster 2-step dwell
    static constexpr double kItlTieMargin = 0.010;  // Prefer lower K if within 1% of max TPS
    static constexpr double kMixedCtxMaxWeight = 0.15;  // 85% bandwidth-proportional mean + 15% straggler max
    static constexpr int    kMinDwell     = 3;
    static constexpr double kCostEmaAlpha = 0.25;
    static constexpr double kPlGlobalGamma = 0.92;
    static constexpr double kPlPriorS     = 1.70;   // Prior p_pl = 0.85 (~4.15 tok/step at K=6, matches live 4.23)
    static constexpr double kPlPriorM     = 2.00;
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
        has_last_regime_ = false;
        last_is_stoch_ = false;
        last_active_hash_ = 0;
        last_active_cnt_ = 0;
        k_built_mask_ = (1u << 4);  // K=6 base segment always assumed allocatable/first
        b_plan_built_mask_ = 0u;
        pl_s_ = kPlPriorS;
        pl_m_ = kPlPriorM;
        for (int rg = 0; rg < kNumRegimes; ++rg) {
            for (int b = 0; b < kNumB; ++b) {
                for (int c = 0; c < kNumCtx; ++c) {
                    scale_ema_[rg][b][c] = 1.0;
                    scale_cnt_[rg][b][c] = 0;
                }
                for (int k = 0; k < kNumK; ++k) {
                    for (int c = 0; c < kNumCtx; ++c) {
                        r_ema_[rg][b][k][c] = 1.0;
                        t_cnt_[rg][b][k][c] = 0;
                    }
                }
            }
        }
    }

    DynKTopology topology() const noexcept { return topo_; }
    DynKMode mode() const noexcept { return mode_; }
    int current_k() const noexcept { return cur_k_; }
    bool current_tree() const noexcept { return cur_tree_; }
    bool last_is_stoch() const noexcept { return last_is_stoch_; }
    bool has_last_regime() const noexcept { return has_last_regime_; }
    int dwell_count() const noexcept { return dwell_cnt_; }

    static constexpr int timing_regime_index(bool is_stoch) noexcept {
        return is_stoch ? 1 : 0;
    }

    static bool batch_is_stochastic(const DynKSlotView* slots, int n_slots) noexcept {
        if (!slots || n_slots <= 0) return false;
        for (int i = 0; i < n_slots; ++i) {
            if (slots[i].is_stoch) return true;
        }
        return false;
    }

    // Straggler-aware effective context length for HL-225 paged KV attention & indexer:
    // HBM traffic scales with mean(ctx_pos) across active slots while TPC straggler tail adds
    // a bounded max_ctx contribution. Exact identity on any uniform-context batch (16x4K, 16x520K).
    static int effective_batch_ctx(const DynKSlotView* slots, int n_slots) noexcept {
        if (!slots || n_slots <= 0) return 0;
        int64_t sum = 0;
        int mx = 0;
        for (int i = 0; i < n_slots; ++i) {
            const int c = std::max(0, slots[i].ctx_pos);
            sum += int64_t(c);
            if (c > mx) mx = c;
        }
        const double mean = double(sum) / double(n_slots);
        return int(std::llround((1.0 - kMixedCtxMaxWeight) * mean + kMixedCtxMaxWeight * double(mx)));
    }

    double global_pl_accept_rate() const noexcept {
        const double p = (pl_m_ > 1e-9) ? (pl_s_ / pl_m_) : 0.85;
        return std::clamp(p, 0.10, 0.96);
    }

    void observe_pl_accept(int n_emit, int d_avail) noexcept {
        if (n_emit < 1 || d_avail <= 0) return;
        const int d_t = std::clamp(d_avail, 1, 5);
        const int a_t = std::clamp(n_emit - 1, 0, d_t);
        const int c_t = (a_t >= d_t) ? 1 : 0;
        pl_s_ = kPlGlobalGamma * pl_s_ + double(a_t);
        pl_m_ = kPlGlobalGamma * pl_m_ + double(a_t + (1 - c_t));
    }

    static constexpr int b_slot_index(int B_local) noexcept {
        switch (B_local) {
            case  4: return 0;
            case  6: return 1;
            case  8: return 2;
            case 12: return 3;
            case 16: return 4;
            default: return -1;
        }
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
        if (ctx_pos <= 163840) return 3;
        if (ctx_pos <= 393216) return 4;
        return 5;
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

    // Silicon-calibrated T_step(topo, B_local, K, ctx_pos) in ms, piecewise-linear interpolated
    // across 5 anchors {4096, 16384, 122880, 262144, 524288} with bounded linear continuation to 1M.
    // W4.5: TrackC_4c recalibrated directly on W4 Gaudi2 silicon across all 75 (B, K, pos) points
    // (eliminating stale pre-W2a T6/T3 bias and 120K-frozen anchor bias at 200K-1M!).
    static double prior_step_ms(DynKTopology topo, int B_local, int K, int ctx_pos, bool is_tree6 = false) noexcept {
        const int bi = b_slot_index(B_local);
        const int ki = k_slot_index(K, is_tree6);
        if (bi < 0 || ki < 0) return 80.0;

        // [topo][b_idx: 4,6,8,12,16][k_idx: K1,K2,K3,K4,K6,tree6][ctx_anchor: 4K, 16K, 120K, 256K, 512K]
        static constexpr double kTable[3][5][6][5] = {
            // TrackB_8c (8c DP8xEP8, pure HBM; 4K/16K/120K silicon + linear KV continuation 256K/512K)
            {
                // B=4
                {
                    {30.28, 32.20, 34.51, 37.53, 43.22},  // K1
                    {31.28, 33.37, 36.55, 40.71, 48.54},  // K2
                    {33.63, 35.21, 39.03, 44.03, 53.43},  // K3
                    {39.55, 41.26, 45.19, 50.33, 60.00},  // K4
                    {41.80, 44.53, 48.35, 53.35, 62.75},  // K6
                    {42.90, 45.70, 49.70, 54.93, 64.78},  // tree6
                },
                // B=6 (TrackC_4c exact Stage 2 silicon 4K/120K, 16K interpolated, 256K/512K via
                //      TrackC_4c B=8 growth ratios; scaled by exact (TrackB B=8 / TrackC B=8) per (K, anchor))
                {
                    {26.22, 28.80, 35.07, 43.50, 59.37},  // K1
                    {37.29, 40.36, 47.21, 55.61, 71.42},  // K2
                    {38.17, 43.56, 50.52, 59.87, 77.49},  // K3
                    {48.09, 52.79, 57.22, 66.31, 83.42},  // K4
                    {53.67, 60.50, 69.73, 80.36, 100.38}, // K6
                    {53.67, 60.50, 69.73, 80.36, 100.38}, // tree6 (unsupported at B=6)
                },
                // B=8
                {
                    {27.03, 30.01, 36.77, 45.61, 62.25},  // K1
                    {38.04, 41.59, 48.14, 56.71, 72.83},  // K2
                    {39.89, 45.29, 52.76, 62.53, 80.92},  // K3
                    {52.84, 58.92, 67.07, 77.73, 97.79},  // K4
                    {54.59, 62.50, 70.75, 81.54, 101.85}, // K6
                    {55.69, 63.80, 73.15, 85.38, 108.39}, // tree6
                },
                // B=12 (TrackC_4c B=12 exact 4K/120K + B=16 growth ratios, scaled by
                //       exact (TrackB B=16 / TrackC B=16) per (K, anchor))
                {
                    {33.15, 34.58, 46.28, 61.29, 89.55},   // K1
                    {53.27, 58.31, 72.31, 91.28, 126.97},  // K2
                    {56.07, 60.86, 77.04, 98.02, 137.52},  // K3
                    {77.16, 82.98, 102.09, 124.28, 166.04},// K4
                    {91.01, 103.04, 133.56, 165.63, 225.98},// K6
                    {91.01, 103.04, 133.56, 165.63, 225.98},// tree6 (unsupported at B=12)
                },
                // B=16
                {
                    {34.55, 37.84, 50.32, 66.64, 97.36},   // K1
                    {52.26, 58.92, 73.70, 93.03, 129.41},  // K2
                    {55.62, 62.89, 79.44, 101.08, 141.82}, // K3
                    {86.00, 96.67, 115.94, 141.14, 188.57},// K4
                    {82.77, 100.60, 123.22, 152.80, 208.48},// K6
                    {82.77, 100.60, 123.22, 152.80, 208.48},// tree6 (unsupported at B=16)
                },
            },
            // TrackA_8c (8c DP2xTP4, paged=1; 4K/16K/120K silicon + linear KV continuation 256K/512K)
            {
                // B=4
                {
                    {25.42, 25.85, 29.92, 35.24, 45.26},
                    {27.23, 28.42, 33.24, 39.54, 51.41},
                    {28.21, 29.44, 34.35, 40.77, 52.86},
                    {34.47, 36.13, 42.36, 50.51, 65.84},
                    {36.00, 38.51, 44.69, 52.77, 67.98},
                    {36.00, 38.51, 44.69, 52.77, 67.98},
                },
                // B=6 (TrackC_4c B=6 shape scaled by exact (TrackA B=8 / TrackC B=8) per (K, anchor))
                {
                    {25.54, 26.66, 35.07, 46.29, 67.39},
                    {34.51, 37.25, 45.60, 56.01, 75.58},
                    {34.99, 39.04, 47.32, 58.38, 79.19},
                    {43.44, 47.31, 54.63, 67.17, 90.78},
                    {48.90, 55.35, 70.20, 88.31, 122.40},
                    {48.90, 55.35, 70.20, 88.31, 122.40},
                },
                // B=8
                {
                    {26.33, 27.78, 36.77, 48.53, 70.66},
                    {35.20, 38.39, 46.50, 57.11, 77.07},
                    {36.57, 40.59, 49.42, 60.97, 82.70},
                    {47.73, 52.80, 64.04, 78.74, 106.41},
                    {49.74, 57.18, 71.23, 89.60, 124.19},
                    {49.74, 57.18, 71.23, 89.60, 124.19},
                },
                // B=12 (TrackC_4c B=12 shape scaled by exact (TrackA B=16 / TrackC B=16) per (K, anchor))
                {
                    {31.29, 33.24, 47.12, 64.99, 98.64},
                    {48.95, 54.04, 69.25, 89.74, 128.30},
                    {50.77, 56.18, 73.02, 94.90, 136.07},
                    {64.23, 69.37, 89.58, 113.67, 159.01},
                    {83.75, 95.97, 129.61, 166.29, 235.35},
                    {83.75, 95.97, 129.61, 166.29, 235.35},
                },
                // B=16
                {
                    {32.61, 36.37, 51.23, 70.66, 107.24},
                    {48.02, 54.61, 70.58, 91.46, 130.77},
                    {50.37, 58.05, 75.30, 97.86, 140.32},
                    {71.58, 80.81, 101.73, 129.09, 180.58},
                    {76.17, 93.69, 119.57, 153.41, 217.12},
                    {76.17, 93.69, 119.57, 153.41, 217.12},
                },
            },
            // TrackC_4c (4c 1M C64 AUTO, paged=1; exact W4 silicon 5-anchor measurements 4K..512K)
            {
                // B=4
                {
                    {23.47, 24.16, 28.04, 32.33, 40.07},  // K1
                    {28.56, 29.44, 32.76, 37.22, 45.74},  // K2
                    {30.59, 32.92, 35.68, 39.98, 48.71},  // K3
                    {35.18, 36.55, 40.95, 46.73, 57.89},  // K4
                    {37.55, 40.00, 44.00, 50.73, 61.90},  // K6
                    {37.55, 40.00, 44.00, 50.73, 61.90},  // tree6 (unsupported on 4cC)
                },
                // B=6 (exact Stage 2 silicon 4K/120K; 16K interpolated; 256K/512K via B=8 growth ratios)
                {
                    {26.00, 26.62, 32.00, 38.59, 50.74},  // K1
                    {36.00, 36.72, 43.00, 51.79, 66.75},  // K2
                    {38.78, 39.48, 45.55, 54.54, 69.27},  // K3
                    {41.25, 41.94, 47.96, 57.38, 76.18},  // K4
                    {48.78, 50.00, 60.62, 71.71, 94.11},  // K6
                    {48.78, 50.00, 60.62, 71.71, 94.11},  // tree6 (unsupported on 4cC)
                },
                // B=8
                {
                    {26.80, 27.74, 33.55, 40.46, 53.20},  // K1
                    {36.72, 37.84, 43.85, 52.81, 68.07},  // K2
                    {40.53, 41.05, 47.57, 56.96, 72.34},  // K3
                    {45.32, 46.81, 56.22, 67.26, 89.30},  // K4
                    {49.62, 51.65, 61.51, 72.76, 95.49},  // K6
                    {49.62, 51.65, 61.51, 72.76, 95.49},  // tree6
                },
                // B=12 (exact Stage 2 silicon 4K/120K; 16K interpolated; 256K/512K via B=16 growth ratios)
                {
                    {30.50, 31.74, 42.50, 55.73, 79.10},   // K1
                    {46.00, 47.45, 60.00, 77.12, 106.70},  // K2
                    {50.25, 51.68, 64.08, 80.67, 111.07},  // K3
                    {55.10, 56.98, 73.26, 92.96, 130.24},  // K4
                    {74.00, 76.71, 100.21, 125.12, 173.27},// K6
                    {74.00, 76.71, 100.21, 125.12, 173.27},// tree6 (unsupported on 4cC)
                },
                // B=16
                {
                    {31.79, 34.73, 46.21, 60.59, 86.00},   // K1
                    {45.13, 47.95, 61.15, 78.60, 108.75},  // K2
                    {49.85, 53.40, 66.08, 83.19, 114.54},  // K3
                    {61.41, 66.38, 83.20, 105.57, 147.91}, // K4
                    {67.30, 74.89, 92.45, 115.43, 159.85}, // K6
                    {67.30, 74.89, 92.45, 115.43, 159.85}, // tree6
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
        if (ctx_pos <= 262144) {
            const double t = double(ctx_pos - 122880) / double(262144 - 122880);
            return a[2] + t * (a[3] - a[2]);
        }
        if (ctx_pos <= 524288) {
            const double t = double(ctx_pos - 262144) / double(524288 - 262144);
            return a[3] + t * (a[4] - a[3]);
        }
        // Bounded monotonic linear continuation past 512K (up to 1M context).
        const int clamped_pos = std::min(ctx_pos, 1048576);
        const double slope = std::max(0.0, (a[4] - a[3]) / double(524288 - 262144));
        return a[4] + slope * double(clamped_pos - 524288);
    }

    // Jensen-exact per-slot prior step time for mixed long/short batches (e.g., 1x520K + 15x4K):
    // Evaluates piecewise-linear prior_step_ms per slot so short 4K slots are not falsely charged
    // the >16K paged cliff or 520K KV scan cost, blending 85% mean + 15% max for TPC straggler tail.
    // Exact identity on any uniform-context batch (pure 16x4K or pure 16x520K).
    static double batch_prior_step_ms(DynKTopology topo, int B_local, int K,
                                      const DynKSlotView* slots, int n_slots,
                                      bool is_tree6 = false) noexcept {
        if (!slots || n_slots <= 0) return prior_step_ms(topo, B_local, K, 0, is_tree6);
        double sum_ms = 0.0;
        double max_ms = 0.0;
        for (int i = 0; i < n_slots; ++i) {
            const double m = prior_step_ms(topo, B_local, K, std::max(0, slots[i].ctx_pos), is_tree6);
            sum_ms += m;
            if (m > max_ms) max_ms = m;
        }
        const double mean_ms = sum_ms / double(n_slots);
        return (1.0 - kMixedCtxMaxWeight) * mean_ms + kMixedCtxMaxWeight * max_ms;
    }

    double regime_ratio_scale(int B_local, int K, int ctx_pos, bool is_tree6, bool is_stoch) const noexcept {
        const int rg = timing_regime_index(is_stoch);
        const int bi = b_slot_index(B_local);
        const int ki = k_slot_index(K, is_tree6);
        const int ci = ctx_bucket_index(ctx_pos);
        if (bi < 0 || ki < 0) return 1.0;
        if (t_cnt_[rg][bi][ki][ci] >= 3 && r_ema_[rg][bi][ki][ci] > 0.1) {
            // Issue #10: Regime-isolated normalized ratio EMA eliminates cross-temperature
            // (T=0 vs T>0) and cross-length ms contamination inside a ctx bucket.
            return std::clamp(0.60 * r_ema_[rg][bi][ki][ci] + 0.40 * 1.0, 0.55, 1.45);
        }
        if (scale_cnt_[rg][bi][ci] >= 3 && scale_ema_[rg][bi][ci] > 0.1) {
            // Common-mode regime calibration for unvisited K within the SAME temperature regime.
            return std::clamp(0.60 * scale_ema_[rg][bi][ci] + 0.40 * 1.0, 0.55, 1.45);
        }
        return 1.0;
    }

    double estimated_step_ms(int B_local, int K, int ctx_pos, bool is_tree6 = false,
                             bool is_stoch = false) const noexcept {
        const double p_ms = prior_step_ms(topo_, B_local, K, ctx_pos, is_tree6);
        return p_ms * regime_ratio_scale(B_local, K, ctx_pos, is_tree6, is_stoch);
    }

    double estimated_batch_step_ms(int B_local, int K, const DynKSlotView* slots, int n_slots,
                                   bool is_tree6 = false, bool is_stoch = false) const noexcept {
        const double p_ms = batch_prior_step_ms(topo_, B_local, K, slots, n_slots, is_tree6);
        const int eff_ctx = effective_batch_ctx(slots, n_slots);
        return p_ms * regime_ratio_scale(B_local, K, eff_ctx, is_tree6, is_stoch);
    }

    // Estimate exact unbuilt code_pool allocation bytes needed to execute (B_local, K) across all ranks.
    // Accounts for BOTH unbuilt target verify bucket dspark_dp_[B_plan] (base + cb=3) AND idx_mme_dp_seg_[K],
    // automatically reflecting any CL-5 eviction when live `residency_mask` (kDynKResidencyValidBit) is provided.
    uint64_t est_alloc_bytes_for(int B_local, int K, uint32_t residency_mask = 0u) const noexcept {
        if (K != 1 && K != 2 && K != 3 && K != 4 && K != 6) return ~0ull;
        if (B_local != 2 && B_local != 4 && B_local != 6 && B_local != 8 &&
            B_local != 12 && B_local != 16) return ~0ull;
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
                             uint64_t code_pool_used_bytes = 0u, bool skip_timing_ema = false,
                             bool is_stoch = false, double prior_ms_override = 0.0) noexcept {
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
                const double p_ms = (prior_ms_override > 0.1)
                    ? prior_ms_override
                    : prior_step_ms(topo_, B_local, K, ctx_pos, is_tree6);
                // Outlier filter: ignore cold-compile / OS jitter spikes outside [0.45x, 2.0x] prior
                if (step_ms >= 0.45 * p_ms && step_ms <= 2.0 * p_ms) {
                    const int rg = timing_regime_index(is_stoch);
                    const int ci = ctx_bucket_index(ctx_pos);
                    const double ratio = std::clamp(step_ms / p_ms, 0.55, 1.45);
                    r_ema_[rg][bi][ki][ci] = (t_cnt_[rg][bi][ki][ci] == 0)
                        ? ratio
                        : ((1.0 - kCostEmaAlpha) * r_ema_[rg][bi][ki][ci] + kCostEmaAlpha * ratio);
                    ++t_cnt_[rg][bi][ki][ci];
                    scale_ema_[rg][bi][ci] = (scale_cnt_[rg][bi][ci] == 0)
                        ? ratio
                        : ((1.0 - kCostEmaAlpha) * scale_ema_[rg][bi][ci] + kCostEmaAlpha * ratio);
                    ++scale_cnt_[rg][bi][ci];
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
        const bool cur_is_stoch = batch_is_stochastic(slots, n_slots);
        const int eff_ctx = effective_batch_ctx(slots, n_slots);
        dec.is_stoch_regime = cur_is_stoch;
        dec.eff_ctx_pos = eff_ctx;

        // Prefill batches, 100% L3 Prompt Lookup batches, B<=1 (non-foldable T=6 verify plan),
        // or B>16 (FB96/FB128) always keep default K=k_def / tree_def (fail-closed against B_local=1 throw!).
        if (any_prefill || all_pre_draft || B_local <= 1 || B_local > 16) {
            dec.k_ver = k_def;
            dec.use_batch_tree = tree_def;
            dec.prior_ms_sel = batch_prior_step_ms(topo_, B_local, dec.k_ver, slots, n_slots, dec.use_batch_tree);
            return dec;
        }
        if (mode_ == DynKMode::Off || mode_ == DynKMode::Fixed6) {
            dec.k_ver = k_def;
            dec.use_batch_tree = tree_def;
            dec.prior_ms_sel = batch_prior_step_ms(topo_, B_local, dec.k_ver, slots, n_slots, dec.use_batch_tree);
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
            dec.prior_ms_sel = batch_prior_step_ms(topo_, B_local, dec.k_ver, slots, n_slots, dec.use_batch_tree);
            return dec;
        }

        // B <= 2 maps all K to B_plan=2 -> pruned negative-gain regime (keep default K=6).
        if (b_slot_index(B_local) < 0 || n_slots <= 0 || !slots) {
            dec.k_ver = k_def;
            dec.use_batch_tree = tree_def;
            dec.prior_ms_sel = batch_prior_step_ms(topo_, B_local, dec.k_ver, slots, n_slots, dec.use_batch_tree);
            return dec;
        }

        // Detect new request arrivals or </think> -> structured phase transitions (for immediate K=1 wake-up).
        uint64_t act_hash = 14695981039346656037ull;
        bool has_fresh_req = false;
        int n_pl_hits = 0;
        int n_fresh_guided = 0;
        for (int i = 0; i < n_slots; ++i) {
            const uint64_t phase_bits = (slots[i].in_thinking ? 1ull : 0ull) |
                                        (slots[i].guided_constrained ? 2ull : 0ull) |
                                        (slots[i].is_stoch ? 4ull : 0ull);
            act_hash ^= (slots[i].req_uid * 1099511628211ull) ^ (phase_bits << 56);
            act_hash *= 1099511628211ull;
            if (slots[i].tracker) {
                const uint32_t reg_obs = slots[i].in_thinking ? slots[i].tracker->think_emp_obs
                                                              : slots[i].tracker->emp_obs;
                if (reg_obs == 0) has_fresh_req = true;
                if (!slots[i].in_thinking && slots[i].guided_constrained && slots[i].tracker->emp_obs == 0) {
                    ++n_fresh_guided;
                }
            }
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

        const bool regime_switched = has_last_regime_ && (last_is_stoch_ != cur_is_stoch);

        // Candidate list strictly pruned by Step-1b 135-point silicon Pareto analysis:
        //   B=16: {1, 3, 6}
        //   B=8:  {1, 3, 6(or tree6)}
        //   B=4:  {3, 6(or tree6)} on 8cB (K=1 pruned since B_plan=2 floor); {1, 3, 6} on 8cA/4cC
        //   B=6/12: {1, 3, 4, 6} (non-pow2 fold-6 batches; tree6 unsupported -> tree_def=false)
        struct Cand { int k; bool tree; double tps; };
        Cand cands[4];
        int nc = 0;
        const bool is_nonpow2_b = (B_local == 6 || B_local == 12);
        const bool allow_k1 = (B_local >= 8) || (topo_ != DynKTopology::TrackB_8c);
        const bool k1_legal = (is_nonpow2_b || allow_k1) &&
                              can_allocate_k(B_local, 1, code_pool_used_bytes, residency_mask);
        const bool k3_legal = can_allocate_k(B_local, 3, code_pool_used_bytes, residency_mask);
        if (k1_legal) {
            cands[nc++] = {1, false, 0.0};
        }
        if (k3_legal) {
            cands[nc++] = {3, false, 0.0};
        }
        if (is_nonpow2_b && can_allocate_k(B_local, 4, code_pool_used_bytes, residency_mask)) {
            cands[nc++] = {4, false, 0.0};
        }
        cands[nc++] = {6, tree_def, 0.0};

        // Evaluate Jensen-exact batch TPS(K) = (sum_s E_s(K)) / T_hat(topo, B, K, slots, cur_is_stoch).
        // Issue #10: Uses temperature-regime-isolated timing EMA AND straggler-weighted mixed-context prior.
        const double g_pl_p = global_pl_accept_rate();
        auto eval_tps = [&](int K, bool is_tree) -> double {
            double sum_e = 0.0;
            for (int i = 0; i < n_slots; ++i) {
                if (slots[i].has_pre_draft) {
                    if (slots[i].tracker) {
                        sum_e += slots[i].tracker->expected_pl_accept(K, slots[i].pre_draft_len, g_pl_p);
                    } else {
                        const int d_avail = (slots[i].pre_draft_len > 0) ? std::min(slots[i].pre_draft_len, 5) : 5;
                        const int d_eff = std::clamp(std::min(K - 1, d_avail), 0, 5);
                        double e = 1.0, cum = 1.0;
                        for (int k = 0; k < d_eff; ++k) { cum *= g_pl_p; e += cum; }
                        sum_e += e;
                    }
                } else if (slots[i].tracker) {
                    sum_e += slots[i].tracker->expected_accept(
                        K, is_tree, slots[i].is_stoch,
                        slots[i].in_thinking, slots[i].guided_constrained);
                } else {
                    sum_e += std::min<double>(double(K), 2.2);
                }
            }
            const double t_ms = estimated_batch_step_ms(B_local, K, slots, n_slots, is_tree, cur_is_stoch);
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

        auto finish_dec = [&](int sel_k, bool sel_tree, bool is_probe, double est_sel) noexcept -> DynKDecision {
            dec.k_ver = sel_k;
            dec.use_batch_tree = sel_tree;
            dec.is_probe = is_probe;
            dec.switched = is_probe || (sel_k != prev_k || sel_tree != prev_tree);
            dec.est_tps_sel = est_sel;
            dec.est_tps_k6 = tps_k6;
            dec.is_stoch_regime = cur_is_stoch;
            dec.eff_ctx_pos = eff_ctx;
            dec.prior_ms_sel = batch_prior_step_ms(topo_, B_local, sel_k, slots, n_slots, sel_tree);
            last_active_hash_ = act_hash;
            last_active_cnt_ = n_slots;
            has_last_regime_ = true;
            last_is_stoch_ = cur_is_stoch;
            return dec;
        };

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
            return finish_dec(cur_k_, cur_tree_, false, best_sel_tps);
        }

        // If a majority of active decode slots have L3 Prompt Lookup hits (or just exited </think> into
        // fresh guided constrained JSON/tool_calls where K=6 wins), promote immediately to K=6/tree6!
        const bool pl_synergy = (n_pl_hits * 2 >= n_slots && n_pl_hits > 0 && cur_k_ < 6 &&
                                 tps_k6 >= best_sel_tps * 0.95);
        const bool guided_fast_exit = (n_fresh_guided > 0 && act_hash != last_active_hash_ &&
                                       cur_k_ < 6 && best_k == 6 &&
                                       tps_k6 >= tps_cur * (1.0 + kDeadband));
        if (pl_synergy || guided_fast_exit) {
            cur_k_ = 6;
            cur_tree_ = tree_def;
            dwell_cnt_ = 0;
            cand_k_ = cur_k_;
            cand_tree_ = cur_tree_;
            in_k1_probe_ = false;
            k1_steps_since_probe_ = 0;
            return finish_dec(6, tree_def, false, tps_k6);
        }

        // Issue #10: Temperature regime transition (T=0 <-> T>0) invalidates the previous regime's
        // sticky K & dwell state. Clear dwell_cnt_ and adopt the new regime's Pareto optimum on step 1
        // so switching from T=1 (settled at K=3/K=1) back to pure T=0 immediately recovers K=6.
        if (regime_switched) {
            cur_k_ = best_k;
            cur_tree_ = best_tree;
            dwell_cnt_ = 0;
            cand_k_ = cur_k_;
            cand_tree_ = cur_tree_;
            in_k1_probe_ = false;
            k1_steps_since_probe_ = 0;
            k1_probe_interval_ = kInitK1Probe;
            return finish_dec(cur_k_, cur_tree_, false, best_sel_tps);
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
            return finish_dec(cur_k_, cur_tree_, false,
                              (cur_k_ == best_k) ? best_sel_tps : eval_tps(cur_k_, cur_tree_));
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
                return finish_dec(3, false, true, eval_tps(3, false));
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

        return finish_dec(cur_k_, cur_tree_, false,
                          (cur_k_ == best_k && cur_tree_ == best_tree) ? best_sel_tps : tps_cur);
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
    bool has_last_regime_ = false;
    bool last_is_stoch_ = false;
    uint64_t last_active_hash_ = 0;
    int last_active_cnt_ = 0;
    uint32_t k_built_mask_ = (1u << 4);
    uint32_t b_plan_built_mask_ = 0u;
    double pl_s_ = kPlPriorS;
    double pl_m_ = kPlPriorM;
    double r_ema_[kNumRegimes][kNumB][kNumK][kNumCtx]{};
    int    t_cnt_[kNumRegimes][kNumB][kNumK][kNumCtx]{};
    double scale_ema_[kNumRegimes][kNumB][kNumCtx]{};
    int    scale_cnt_[kNumRegimes][kNumB][kNumCtx]{};
};

// ============================================================================
// Issue #10: TP4 Minimal-Span Logit Gather Planner (Pure-Function SSOT)
// ============================================================================
// Converts a per-DP-group 256-bit fallback row mask (published by DP leader before
// coord.barrier() and read identically by all 4 TP4 ranks after barrier) into minimal
// contiguous [first_row, row_count) spans for symmetric collective gather_tp4_logits().
// Fails closed (valid == false) on invalid total_rows or any out-of-bounds set bit.

struct Tp4GatherMask256 {
    static constexpr int kMaxRows = 256;
    uint64_t words[4] = {};

    void clear() noexcept {
        words[0] = words[1] = words[2] = words[3] = 0ull;
    }

    bool empty() const noexcept {
        return (words[0] | words[1] | words[2] | words[3]) == 0ull;
    }

    static bool set_row(uint64_t w[4], int row, int total_rows) noexcept {
        if (!w || row < 0 || total_rows <= 0 || total_rows > kMaxRows || row >= total_rows) {
            return false;
        }
        w[size_t(row >> 6)] |= (uint64_t{1} << uint32_t(row & 63));
        return true;
    }

    static bool set_range(uint64_t w[4], int first_row, int count, int total_rows) noexcept {
        if (!w || first_row < 0 || count <= 0 || total_rows <= 0 || total_rows > kMaxRows ||
            first_row + count > total_rows) {
            return false;
        }
        for (int r = first_row; r < first_row + count; ++r) {
            w[size_t(r >> 6)] |= (uint64_t{1} << uint32_t(r & 63));
        }
        return true;
    }

    static bool test_row(const uint64_t w[4], int row) noexcept {
        if (!w || row < 0 || row >= kMaxRows) return false;
        return ((w[size_t(row >> 6)] >> uint32_t(row & 63)) & 1ull) != 0ull;
    }
};

struct Tp4GatherSpan {
    int first_row = 0;
    int row_count = 0;
};

struct Tp4GatherPlan {
    static constexpr int kMaxSpans = 32;
    Tp4GatherSpan spans[kMaxSpans]{};
    int n_spans = 0;
    int total_rows_gathered = 0;
    bool valid = true;

    static Tp4GatherPlan make_full(int total_rows) noexcept {
        Tp4GatherPlan p{};
        if (total_rows <= 0 || total_rows > Tp4GatherMask256::kMaxRows) {
            p.valid = false;
            return p;
        }
        p.spans[0] = {0, total_rows};
        p.n_spans = 1;
        p.total_rows_gathered = total_rows;
        p.valid = true;
        return p;
    }

    bool operator==(const Tp4GatherPlan& o) const noexcept {
        if (valid != o.valid || n_spans != o.n_spans ||
            total_rows_gathered != o.total_rows_gathered) {
            return false;
        }
        for (int i = 0; i < n_spans; ++i) {
            if (spans[i].first_row != o.spans[i].first_row ||
                spans[i].row_count != o.spans[i].row_count) {
                return false;
            }
        }
        return true;
    }
    bool operator!=(const Tp4GatherPlan& o) const noexcept { return !(*this == o); }
};

inline Tp4GatherPlan plan_tp4_gather_spans(const uint64_t mask_words[4], int total_rows) noexcept {
    Tp4GatherPlan plan{};
    if (!mask_words || total_rows < 0 || total_rows > Tp4GatherMask256::kMaxRows) {
        plan.valid = false;
        return plan;
    }
    // Fail-closed OOB audit: reject any set bit at index >= total_rows.
    for (int r = total_rows; r < Tp4GatherMask256::kMaxRows; ++r) {
        if (Tp4GatherMask256::test_row(mask_words, r)) {
            plan.valid = false;
            return plan;
        }
    }
    int r = 0;
    while (r < total_rows) {
        if (!Tp4GatherMask256::test_row(mask_words, r)) {
            ++r;
            continue;
        }
        const int start = r;
        while (r < total_rows && Tp4GatherMask256::test_row(mask_words, r)) {
            ++r;
        }
        const int cnt = r - start;
        if (plan.n_spans < Tp4GatherPlan::kMaxSpans) {
            plan.spans[plan.n_spans++] = {start, cnt};
        } else {
            // Bounded coalescing fallback if synthetic mask exceeds kMaxSpans disjoint runs.
            auto& last = plan.spans[Tp4GatherPlan::kMaxSpans - 1];
            last.row_count = r - last.first_row;
        }
    }
    int sum = 0;
    for (int i = 0; i < plan.n_spans; ++i) {
        sum += plan.spans[i].row_count;
    }
    plan.total_rows_gathered = sum;
    return plan;
}

// Verify all `tp_size` ranks in a TP group computed byte-identical gather plans (collective deadlock guard).
inline bool validate_tp4_gather_symmetry(const Tp4GatherPlan* rank_plans, int tp_size) noexcept {
    if (!rank_plans || tp_size <= 0) return false;
    if (!rank_plans[0].valid) return false;
    for (int r = 1; r < tp_size; ++r) {
        if (rank_plans[r] != rank_plans[0]) return false;
    }
    return true;
}

// ============================================================================
// Issue #10: Pure-CPU Deterministic Linear Speculative Verifiers
// ============================================================================
// Zero HPU / zero PDMA calls — safe to invoke concurrently across distinct slots
// on a persistent worker thread pool with disjoint VerifyWorkerScratch buffers.

struct VerifyWorkerScratch {
    std::vector<float> cand_v;
    std::vector<int32_t> cand_id;
    std::vector<std::pair<float, int32_t>> probs;
};

template <typename ParamsT, typename HistoryT>
inline void apply_penalties_sparse_cpu(float* vals, const int32_t* ids, size_t n,
                                       const ParamsT& sp, const HistoryT* hist,
                                       const int32_t* extra_toks = nullptr, int n_extra = 0) {
    if (!hist || !sp.has_penalties()) return;
    const bool do_rp = std::fabs(sp.repetition_penalty - 1.0f) > 1e-5f;
    const bool do_pf = std::fabs(sp.presence_penalty) > 1e-5f || std::fabs(sp.frequency_penalty) > 1e-5f;
    for (size_t i = 0; i < n; ++i) {
        const int32_t tid = ids[i];
        int extra_cnt = 0;
        for (int k = 0; k < n_extra; ++k) {
            if (extra_toks[k] == tid) ++extra_cnt;
        }
        auto git = hist->gen_counts.find(tid);
        const int gen_cnt = (git != hist->gen_counts.end()) ? git->second : 0;
        if (do_rp) {
            if (gen_cnt > 0 || extra_cnt > 0 || hist->prompt_set.find(tid) != hist->prompt_set.end()) {
                vals[i] = (vals[i] > 0.0f) ? (vals[i] / sp.repetition_penalty) : (vals[i] * sp.repetition_penalty);
            }
        }
        if (do_pf && (gen_cnt + extra_cnt > 0)) {
            vals[i] -= sp.frequency_penalty * float(gen_cnt + extra_cnt) + sp.presence_penalty;
        }
    }
}

template <typename ParamsT, typename HistoryT>
inline void apply_penalties_dense_cpu(float* logits, size_t vocab, const ParamsT& sp,
                                      const HistoryT* hist, const int32_t* extra_toks = nullptr,
                                      int n_extra = 0) {
    if (!hist || !sp.has_penalties()) return;
    const bool do_rp = std::fabs(sp.repetition_penalty - 1.0f) > 1e-5f;
    const bool do_pf = std::fabs(sp.presence_penalty) > 1e-5f || std::fabs(sp.frequency_penalty) > 1e-5f;

    auto apply_rp_one = [&](int32_t tid) {
        if (tid < 0 || size_t(tid) >= vocab) return;
        float& v = logits[size_t(tid)];
        v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
    };

    if (do_rp) {
        for (int32_t tid : hist->prompt_set) apply_rp_one(tid);
        for (const auto& kv : hist->gen_counts) {
            if (kv.second > 0 && hist->prompt_set.find(kv.first) == hist->prompt_set.end()) {
                apply_rp_one(kv.first);
            }
        }
        for (int k = 0; k < n_extra; ++k) {
            const int32_t tid = extra_toks[k];
            bool dup = (hist->prompt_set.find(tid) != hist->prompt_set.end()) ||
                       (hist->gen_counts.find(tid) != hist->gen_counts.end());
            for (int j = 0; !dup && j < k; ++j) {
                if (extra_toks[j] == tid) dup = true;
            }
            if (!dup) apply_rp_one(tid);
        }
    }

    if (do_pf) {
        for (const auto& kv : hist->gen_counts) {
            const int32_t tid = kv.first;
            const int cnt = kv.second;
            if (cnt <= 0 || tid < 0 || size_t(tid) >= vocab) continue;
            int total = cnt;
            for (int k = 0; k < n_extra; ++k) {
                if (extra_toks[k] == tid) ++total;
            }
            logits[size_t(tid)] -= sp.frequency_penalty * float(total) + sp.presence_penalty;
        }
        for (int k = 0; k < n_extra; ++k) {
            const int32_t tid = extra_toks[k];
            if (tid < 0 || size_t(tid) >= vocab) continue;
            if (hist->gen_counts.find(tid) != hist->gen_counts.end()) continue;
            bool seen_prev = false;
            for (int j = 0; j < k; ++j) {
                if (extra_toks[j] == tid) { seen_prev = true; break; }
            }
            if (seen_prev) continue;
            int cnt = 1;
            for (int j = k + 1; j < n_extra; ++j) {
                if (extra_toks[j] == tid) ++cnt;
            }
            logits[size_t(tid)] -= sp.frequency_penalty * float(cnt) + sp.presence_penalty;
        }
    }
}

inline int32_t argmax_logits_cpu(const float* logits, size_t n) noexcept {
    int32_t best = 0;
    float bv = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > bv && std::isfinite(v)) {
            bv = v;
            best = int32_t(i);
        }
    }
    return best;
}

inline float compute_token_logprob_cpu(const float* logits, size_t n, int32_t tok) noexcept {
    if (!logits || n == 0 || tok < 0 || size_t(tok) >= n) return -100.0f;
    float max_f = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > max_f && std::isfinite(v)) max_f = v;
    }
    if (!std::isfinite(max_f)) return -100.0f;
    const double max_v = double(max_f);
    const float cut = max_f - 30.0f;
    double sum_exp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v >= cut && std::isfinite(v)) sum_exp += std::exp(double(v) - max_v);
    }
    const double lse = max_v + std::log(std::max(sum_exp, 1.0e-300));
    const double tv = std::isfinite(logits[size_t(tok)]) ? double(logits[size_t(tok)]) : -1.0e30;
    return float(tv - lse);
}

template <typename ParamsT>
inline void build_filtered_dist_sparse_cpu(const float* vals, const int32_t* ids, size_t n,
                                           const ParamsT& sp,
                                           std::vector<std::pair<float, int32_t>>& probs,
                                           double& out_sum, size_t& out_keep) {
    probs.clear();
    float mx = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (ids[i] >= 0 && std::isfinite(vals[i]) && vals[i] > mx) mx = vals[i];
    }
    if (!std::isfinite(mx)) {
        out_sum = 0.0;
        out_keep = 0;
        return;
    }
    const float inv_t = 1.0f / sp.temperature;
    const float cut = mx - 20.0f * sp.temperature;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float v = vals[i];
        if (ids[i] >= 0 && v >= cut && std::isfinite(v)) {
            const float p = std::exp((v - mx) * inv_t);
            sum += p;
            probs.emplace_back(p, ids[i]);
        }
    }
    finish_filtered_dist(probs, sum, sp.top_k, sp.top_p, out_sum, out_keep, sp.min_p);
}

// Pure-CPU sparse top-K linear speculative verifier (0 PDMA calls, 100% deterministic for given seed).
// Returns emitted token count in [1 .. max_draft+1] on sparse hit, or -1 if any step requires full-vocab fallback.
// On return -1, *guided is left untouched so caller can deterministically re-run on full logits.
template <typename ParamsT, typename HistoryT, typename GuidedT, typename StatsT>
inline int verify_linear_sparse_cpu(const float* sp_vals_slot,
                                    const int32_t* sp_idxs_slot,
                                    size_t row_stride,
                                    int n_parts,
                                    int k_part,
                                    int32_t vocab_size,
                                    const int32_t* draft5,
                                    const ParamsT& sp,
                                    const HistoryT* hist,
                                    int max_draft,
                                    const DraftSparseDist* q_dists,
                                    GuidedT* guided,
                                    StatsT* gstats,
                                    VerifyWorkerScratch& scratch,
                                    int32_t* out_toks) {
    max_draft = std::clamp(max_draft, 0, 11);
    if (!sp_vals_slot || !sp_idxs_slot || n_parts <= 0 || k_part <= 0 ||
        row_stride != size_t(n_parts) * 64u || sp.temperature <= 1e-4f || !out_toks) {
        return -1;
    }
    const int n_cand_slot = n_parts * k_part;
    scratch.cand_v.resize(size_t(n_cand_slot));
    scratch.cand_id.resize(size_t(n_cand_slot));
    scratch.probs.reserve(size_t(n_cand_slot));

    std::mt19937_64 rng(sp.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    bool has_guided = false;
    [[maybe_unused]] typename std::conditional_t<std::is_same_v<GuidedT, std::nullptr_t>, int, GuidedT> g_cur{};
    if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
        has_guided = (guided != nullptr && guided->active());
        if (has_guided) g_cur = *guided;
    }

    auto eval_slot = [&](int k, bool need_draft_check, bool& ok_sparse,
                         double& sum_out, size_t& keep_out) {
        bool g_con = false;
        if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
            g_con = has_guided && !g_cur.is_unconstrained();
        }
        const float* sv = sp_vals_slot + size_t(k) * row_stride;
        const int32_t* si = sp_idxs_slot + size_t(k) * row_stride;
        int n_c = 0;
        float raw_max = -std::numeric_limits<float>::infinity();
        float allowed_max = -std::numeric_limits<float>::infinity();
        float worst_part_min = -std::numeric_limits<float>::infinity();
        bool draft_seen = !need_draft_check;
        const int32_t target_dk = need_draft_check ? draft5[k] : -1;
        if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
            if (g_con && need_draft_check && !g_cur.is_token_allowed(target_dk)) {
                draft_seen = true;
            }
        }
        for (int p = 0; p < n_parts; ++p) {
            const float* pv = sv + size_t(p) * 64u;
            const int32_t* pi = si + size_t(p) * 64u;
            float part_min = std::numeric_limits<float>::infinity();
            int p_cnt = 0;
            for (int c = 1; c <= k_part; ++c) {
                const int32_t tid = pi[c];
                const float val = pv[c];
                if (tid < 0 || tid >= vocab_size || !std::isfinite(val)) continue;
                if (val > raw_max) raw_max = val;
                if (val < part_min) part_min = val;
                ++p_cnt;
                if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
                    if (g_con && !g_cur.is_token_allowed(tid)) continue;
                }
                scratch.cand_id[size_t(n_c)] = tid;
                scratch.cand_v[size_t(n_c)] = val;
                if (val > allowed_max) allowed_max = val;
                if (tid == target_dk) draft_seen = true;
                ++n_c;
            }
            if (p_cnt < k_part) {
                ok_sparse = false;
                return;
            }
            if (part_min > worst_part_min) worst_part_min = part_min;
        }
        const float ref_max = g_con ? allowed_max : raw_max;
        const double tail_rel = (n_c > 0 && std::isfinite(ref_max) && std::isfinite(worst_part_min))
            ? std::exp(double(worst_part_min - ref_max) / double(sp.temperature))
            : 1.0;
        int n_strictly_above = 0;
        if (sp.top_k > 0 && !sp.has_penalties()) {
            for (int ci = 0; ci < n_c; ++ci) {
                if (scratch.cand_v[size_t(ci)] > worst_part_min) ++n_strictly_above;
            }
        }
        const bool exact_exempt = sparse_topk_exact_exempt(
            sp.top_k, sp.min_p, sp.has_penalties(), n_strictly_above, tail_rel);
        const double tail_lim = sp.has_penalties() ? 1e-5 : 1e-3;
        if (n_c == 0 || (!exact_exempt && (tail_rel > tail_lim || !draft_seen))) {
            ok_sparse = false;
            return;
        }
        apply_penalties_sparse_cpu(scratch.cand_v.data(), scratch.cand_id.data(),
                                   size_t(n_c), sp, hist, out_toks, k);
        build_filtered_dist_sparse_cpu(scratch.cand_v.data(), scratch.cand_id.data(),
                                       size_t(n_c), sp, scratch.probs, sum_out, keep_out);
        ok_sparse = (keep_out > 0 && sum_out > 0.0);
    };

    for (int k = 0; k < max_draft; ++k) {
        double sum = 0.0;
        size_t keep = 0;
        bool ok_sparse = false;
        eval_slot(k, /*need_draft_check=*/true, ok_sparse, sum, keep);
        if (!ok_sparse) return -1;
        if constexpr (!std::is_same_v<StatsT, std::nullptr_t>) {
            if (has_guided && gstats) ++gstats->fast_accepts;
        }
        const int32_t dk = draft5[k];
        bool dk_ok = true;
        bool g_con = false;
        if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
            g_con = has_guided && !g_cur.is_unconstrained();
            dk_ok = !g_con || g_cur.is_token_allowed(dk);
        }
        int32_t picked = scratch.probs[0].second;
        bool accepted = false;
        if (dk_ok) {
            accepted = leviathan_verify_step(
                scratch.probs, sum, keep, dk, g_con ? nullptr : (q_dists ? &q_dists[k] : nullptr),
                rng, picked);
        } else {
            double target = u01(rng) * sum;
            for (size_t i = 0; i < keep; ++i) {
                picked = scratch.probs[i].second;
                target -= scratch.probs[i].first;
                if (target <= 0.0) break;
            }
        }
        out_toks[k] = picked;
        if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
            if (has_guided) g_cur.advance(picked);
        }
        if (!accepted) {
            if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
                if (has_guided) *guided = std::move(g_cur);
            }
            return k + 1;
        }
    }

    double sum = 0.0;
    size_t keep = 0;
    bool ok_sparse = false;
    eval_slot(max_draft, /*need_draft_check=*/false, ok_sparse, sum, keep);
    if (!ok_sparse) return -1;
    if constexpr (!std::is_same_v<StatsT, std::nullptr_t>) {
        if (has_guided && gstats) ++gstats->fast_accepts;
    }
    double target = u01(rng) * sum;
    int32_t picked = scratch.probs[0].second;
    for (size_t i = 0; i < keep; ++i) {
        picked = scratch.probs[i].second;
        target -= scratch.probs[i].first;
        if (target <= 0.0) break;
    }
    out_toks[max_draft] = picked;
    if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
        if (has_guided) {
            g_cur.advance(picked);
            *guided = std::move(g_cur);
        }
    }
    return max_draft + 1;
}

// Pure-CPU dense full-vocab linear speculative verifier (0 PDMA calls, 100% deterministic for given seed).
// Mutates `logits_rows[0 .. (max_draft+1)*vocab - 1]` in place (disjoint per slot).
template <typename ParamsT, typename HistoryT, typename GuidedT, typename StatsT,
          typename BuildGuidedDistFn, typename GreedyGuidedArgmaxFn>
inline int verify_linear_dense_cpu(float* logits_rows,
                                   size_t vocab,
                                   const int32_t* draft5,
                                   const ParamsT& sp,
                                   const HistoryT* hist,
                                   int max_draft,
                                   const DraftSparseDist* q_dists,
                                   GuidedT* guided,
                                   StatsT* gstats,
                                   VerifyWorkerScratch& scratch,
                                   int32_t* out_toks,
                                   float* out_lps,
                                   BuildGuidedDistFn&& build_guided_dist,
                                   GreedyGuidedArgmaxFn&& greedy_guided_argmax) {
    max_draft = std::clamp(max_draft, 0, 11);
    if (!logits_rows || vocab == 0 || !out_toks) return 0;

    bool has_guided = false;
    [[maybe_unused]] typename std::conditional_t<std::is_same_v<GuidedT, std::nullptr_t>, int, GuidedT> g_cur{};
    if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
        has_guided = (guided != nullptr && guided->active());
        if (has_guided) g_cur = *guided;
    }

    auto guided_ptr = [&]() noexcept -> GuidedT* {
        if constexpr (std::is_same_v<GuidedT, std::nullptr_t>) {
            return nullptr;
        } else {
            return has_guided ? &g_cur : nullptr;
        }
    };

    if (sp.temperature <= 1e-4f) {
        for (int k = 0; k < max_draft; ++k) {
            float* row = logits_rows + size_t(k) * vocab;
            apply_penalties_dense_cpu(row, vocab, sp, hist, out_toks, k);
            const int32_t best = greedy_guided_argmax(row, vocab, guided_ptr(), gstats);
            out_toks[k] = best;
            if (out_lps) out_lps[k] = compute_token_logprob_cpu(row, vocab, best);
            if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
                if (has_guided) g_cur.advance(best);
            }
            if (best != draft5[k]) {
                if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
                    if (has_guided) *guided = std::move(g_cur);
                }
                return k + 1;
            }
        }
        float* last_row = logits_rows + size_t(max_draft) * vocab;
        apply_penalties_dense_cpu(last_row, vocab, sp, hist, out_toks, max_draft);
        out_toks[max_draft] = greedy_guided_argmax(last_row, vocab, guided_ptr(), gstats);
        if (out_lps) out_lps[max_draft] = compute_token_logprob_cpu(last_row, vocab, out_toks[max_draft]);
        if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
            if (has_guided) {
                g_cur.advance(out_toks[max_draft]);
                *guided = std::move(g_cur);
            }
        }
        return max_draft + 1;
    }

    std::mt19937_64 rng(sp.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    scratch.probs.reserve(512);

    for (int k = 0; k < max_draft; ++k) {
        float* row = logits_rows + size_t(k) * vocab;
        apply_penalties_dense_cpu(row, vocab, sp, hist, out_toks, k);
        double sum = 0.0;
        size_t keep = 0;
        build_guided_dist(row, vocab, sp, scratch.probs, sum, keep, guided_ptr(), gstats);
        if (keep == 0 || sum <= 0.0) {
            out_toks[k] = argmax_logits_cpu(row, vocab);
            if (out_lps) out_lps[k] = compute_token_logprob_cpu(row, vocab, out_toks[k]);
            if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
                if (has_guided) {
                    g_cur.advance(out_toks[k]);
                    *guided = std::move(g_cur);
                }
            }
            return k + 1;
        }
        const int32_t dk = draft5[k];
        bool dk_ok = true;
        bool g_con = false;
        if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
            g_con = has_guided && !g_cur.is_unconstrained();
            dk_ok = !g_con || g_cur.is_token_allowed(dk);
        }
        int32_t picked = scratch.probs[0].second;
        bool accepted = false;
        if (dk_ok) {
            accepted = leviathan_verify_step(
                scratch.probs, sum, keep, dk, g_con ? nullptr : (q_dists ? &q_dists[k] : nullptr),
                rng, picked);
        } else {
            double target = u01(rng) * sum;
            for (size_t i = 0; i < keep; ++i) {
                picked = scratch.probs[i].second;
                target -= scratch.probs[i].first;
                if (target <= 0.0) break;
            }
        }
        out_toks[k] = picked;
        if (out_lps) out_lps[k] = compute_token_logprob_cpu(row, vocab, picked);
        if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
            if (has_guided) g_cur.advance(picked);
        }
        if (!accepted) {
            if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
                if (has_guided) *guided = std::move(g_cur);
            }
            return k + 1;
        }
    }

    float* bonus_row = logits_rows + size_t(max_draft) * vocab;
    apply_penalties_dense_cpu(bonus_row, vocab, sp, hist, out_toks, max_draft);
    double sum = 0.0;
    size_t keep = 0;
    build_guided_dist(bonus_row, vocab, sp, scratch.probs, sum, keep, guided_ptr(), gstats);
    if (keep == 0 || sum <= 0.0) {
        out_toks[max_draft] = argmax_logits_cpu(bonus_row, vocab);
        if (out_lps) out_lps[max_draft] = compute_token_logprob_cpu(bonus_row, vocab, out_toks[max_draft]);
        if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
            if (has_guided) {
                g_cur.advance(out_toks[max_draft]);
                *guided = std::move(g_cur);
            }
        }
        return max_draft + 1;
    }
    double target = u01(rng) * sum;
    int32_t picked = scratch.probs[0].second;
    for (size_t i = 0; i < keep; ++i) {
        picked = scratch.probs[i].second;
        target -= scratch.probs[i].first;
        if (target <= 0.0) break;
    }
    out_toks[max_draft] = picked;
    if (out_lps) out_lps[max_draft] = compute_token_logprob_cpu(bonus_row, vocab, picked);
    if constexpr (!std::is_same_v<GuidedT, std::nullptr_t>) {
        if (has_guided) {
            g_cur.advance(picked);
            *guided = std::move(g_cur);
        }
    }
    return max_draft + 1;
}

// Cross-rank CL-5 -> F2 lockstep consensus helper (OR-reduction across all ranks after barrier).
inline bool cl5_f2_any_rank_degraded(const uint8_t* rank_votes, int world_size) noexcept {
    if (!rank_votes || world_size <= 0) return false;
    for (int r = 0; r < world_size; ++r) {
        if (rank_votes[r] != 0u) return true;
    }
    return false;
}

// Strictly-before-turn-end prompt snapshot position: even position strictly < plen so retry &
// thinking mode always leave >=1 live tail token and never snapshot across an uncommitted turn.
inline constexpr int strict_prompt_save_pos(int plen, int min_pos = 256) noexcept {
    if (plen <= min_pos) return 0;
    const int p = (plen - 1) & ~1;
    return (p >= min_pos) ? p : 0;
}

// Automatic SWA-wraparound deferred-prompt flush window check.
inline constexpr bool should_flush_prefix_before_swa_wrap(
    int kv_seq_len, int target_pos, int last_saved_pos,
    int swa_flush_margin = 104, int max_headroom = 122, int min_pos = 256) noexcept {
    if (target_pos < min_pos || target_pos <= last_saved_pos) return false;
    if (kv_seq_len < target_pos) return false;
    const int diff = kv_seq_len - target_pos;
    return diff >= swa_flush_margin && diff <= max_headroom;
}

}  // namespace g2m
