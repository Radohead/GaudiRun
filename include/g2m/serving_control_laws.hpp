// Model-agnostic Layer-2 serving control laws (STL-only).
// Extracted from phase4a_control_laws.hpp during Stage M0 S2 refactoring:
//   - CL-1: Asymmetric cross-bucket hysteresis (BucketHysteresis)
//   - CL-2: Admission backpressure Schmitt controller (PcieBackpressureController)
//   - CL-4: Four-state Lazy Parking machine (LazyParkTable, configurable match_align)
//   - CL-5: Code-pool dual-watermark hysteresis (CodePoolHysteresis)
//   - Generic speculative-K cost profile (DynKCostProfile)
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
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
struct CodePoolHysteresis {
    static constexpr uint64_t kTriggerBytes = 84ull << 20;  // 84.0 MiB trigger watermark (hard ceiling = 85.0 MiB)
    static constexpr uint64_t kTargetBytes  = 78ull << 20;  // 78.0 MiB reclaim target (6 MiB hysteresis band)
    static constexpr uint64_t kHardLimitB   = 85ull << 20;  // 4A hard cap (leaves 23 MiB [85..108) for Phase 4B)
    static constexpr uint64_t kWindowNs     = 60ull * 1000000000ull;  // 60 s sliding window
    static constexpr size_t   kDegradeCount = 3u;           // >= 3 evictions in 60s -> degrade FB128 to F2

    uint64_t total_evictions = 0;
    bool fb128_degraded_to_f2 = false;
    std::deque<uint64_t> recent_evict_ts_ns;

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

    // Wave P5.4 v2 state.
    int    max_gamma3_batch = kMaxGamma3Batch;
    int    max_gamma1_batch = kMaxGamma1Batch;
    double gamma1_min_rate = kGamma1MinRate;
    double acc_rate_ema = kInitAccRateEma;
    bool   acc_rate_ema_init = false;
    bool   gamma1_enabled = true;
    int    v2_high_batch_cooldown = 0;
    bool   v2_in_high_batch = false;

    void configure_for_tp(int tp_world) {
        if (tp_world <= 1) {
            max_gamma3_batch = 1;
            max_gamma1_batch = 1;
            gamma1_min_rate = 0.85;
            gamma1_enabled = false;
        } else {
            max_gamma3_batch = 5;
            max_gamma1_batch = 8;
            gamma1_min_rate = 0.85;
            gamma1_enabled = false;
        }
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

    // Wave P5.4 v2: select draft depth gamma in {0, 1, 3} for active batch size `B` and max sequence pos.
    // Reuses existing T=16 verify chain for B in [5..8] at gamma=1 (0 B new code_pool).
    int select_gamma(int B, int max_pos = 0) {
        if (B <= 0 || B > max_gamma1_batch) {
            v2_in_high_batch = true;
            v2_high_batch_cooldown = 0;
            return 0;
        }
        if (v2_in_high_batch) {
            ++v2_high_batch_cooldown;
            if (v2_high_batch_cooldown < kDownCooldownStepsV2) return 0;
            v2_in_high_batch = false;
            v2_high_batch_cooldown = 0;
        }
        if (bypass_remaining > 0) {
            --bypass_remaining;
            return 0;
        }
        if (B <= max_gamma3_batch || (B == 5 && max_gamma3_batch >= 4 && max_pos >= kMagicDecPos)) {
            return 3;
        }
        return (gamma1_enabled || max_pos >= kMagicDecPos) ? 1 : 0;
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


}  // namespace g2m
