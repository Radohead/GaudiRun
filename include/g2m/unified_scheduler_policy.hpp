// Model-agnostic Layer-2 Unified Scheduler Policy (STL-only, zero model-specific deps).
//
// Stage 0 of W4.9 + W7-Hybrid: one pure-function scheduling truth table shared by every
// serving topology (single-DP 4c, DP2xTP4 8c, DP8 8c) and every model engine:
//   - S10: AdaptivePrefillShareController (KV watermark Schmitt latch, asymmetric
//     hysteresis, 0-tick stall recovery, advisory single-lane slice hint)
//   - S8c: AdmissionGuard (unified admission verdicts, cross-DP parked hotspot migration
//     planner, scheduler idle conservation self-check)
//   - S9:  DpAllAnyVoteState (ALL/ANY rotating vote FSM with livelock immunity),
//     DpHeteroWavePacker (fixed buckets 48..2048 + pad metadata), SrptQueuePolicy wrapper
//   - StepPlanRouter (single pure-function routing truth table), CL-7
//     HybridBudgetController (5-mode hybrid decode+prefill budget FSM) and
//     HybridOptMaskBuilder (64-bit operator mask for fused hybrid steps).
#pragma once

#include "g2m/serving_control_laws.hpp"
#include "g2m/serving_prefill_scheduler.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

namespace g2m {

// ---------------------------------------------------------------------------
// W4.9 S10: Adaptive prefill share controller.
// ---------------------------------------------------------------------------

struct AdaptivePrefillShareInput {
    int base_share_pct = 50;       // Profile baseline (50 interactive, 75 throughput).
    int active_decode = 0;         // Actively decoding slots.
    int pending_count = 0;         // Queued (pending) requests.
    double oldest_wait_sec = 0.0;  // Wall-clock wait of the oldest pending request.
    double kv_used_ratio = 0.0;    // KV pool occupancy ratio.
    bool pcie_bp_active = false;   // CL-2 PCIe backpressure engaged.
    bool ap_overdue = false;       // Active prefill slice behind its starvation bound.
    bool single_lane_ap = false;   // Exactly one active_prefill lane is chunking.
};

struct AdaptivePrefillShareDecision {
    int share_pct = 50;           // Prefill share of the step budget in [25, 85].
    bool kv_wm_blocked = false;   // KV watermark latch active (admissions defer).
    bool pcie_bp_active = false;  // CL-2 backpressure mirror.
    int slice_hint = 0;           // Advisory active_prefill slice length (1024 or 0).
};

class AdaptivePrefillShareController {
public:
    static constexpr double kKvWatermarkHi = 0.90;
    static constexpr double kKvWatermarkLo = 0.85;
    static constexpr int kMinSharePct = 25;
    static constexpr int kMaxSharePct = 85;
    static constexpr int kDownCooldown = 8;
    static constexpr int kLowDecodeThr = 4;
    static constexpr int kBacklogPending = 4;
    static constexpr double kBacklogWaitSec = 3.0;
    static constexpr double kSevereWaitSec = 8.0;

    int cur_share_pct = 50;
    int down_streak = 0;
    bool kv_wm_active = false;
    bool initialized = false;

    // KV watermark admission defer. Never blocks the first request on an idle system,
    // zero-page requests, or otherwise relieves admission immediately when the latch
    // trips (overdue promotion is handled by the SRPT policy, not here).
    static constexpr bool should_defer_admission(bool kv_wm_blocked, bool is_first_when_idle,
                                                 int delta_pages, bool is_overdue) noexcept {
        (void)is_overdue;
        if (!kv_wm_blocked || is_first_when_idle || delta_pages <= 0) return false;
        return true;
    }

    AdaptivePrefillShareDecision update(const AdaptivePrefillShareInput& in) noexcept {
        const int base = std::clamp(in.base_share_pct, kMinSharePct, kMaxSharePct);
        if (!initialized) {
            cur_share_pct = base;
            initialized = true;
        }
        // 1. Schmitt latch on KV usage: >= 0.90 engages, <= 0.85 releases, band holds.
        if (in.kv_used_ratio >= kKvWatermarkHi) {
            kv_wm_active = true;
        } else if (in.kv_used_ratio <= kKvWatermarkLo) {
            kv_wm_active = false;
        }

        // 2. Target share.
        int target = base;
        if (in.active_decode <= 0) {
            target = kMaxSharePct;  // 85
        } else if (kv_wm_active || in.pcie_bp_active) {
            target = std::min(base, 35);
        } else if (in.ap_overdue) {
            target = std::max(base, 80);
        } else if (in.active_decode <= kLowDecodeThr && in.pending_count > 0) {
            target = (in.oldest_wait_sec >= kSevereWaitSec || in.pending_count >= kBacklogPending)
                         ? kMaxSharePct
                         : std::max(base, 75);
        } else if (in.pending_count >= kBacklogPending || in.oldest_wait_sec >= kBacklogWaitSec) {
            target = std::max(base, 70);
        } else if (in.active_decode >= 9 && in.pending_count <= 1 &&
                   in.oldest_wait_sec < kBacklogWaitSec) {
            target = std::min(base, 35);
        } else {
            target = base;
        }
        target = std::clamp(target, kMinSharePct, kMaxSharePct);

        // 3. Asymmetric hysteresis: scale-up and KV / PCIe relief are 0-tick immediate,
        //    while scale-down requires kDownCooldown consecutive ticks.
        if (target >= cur_share_pct || kv_wm_active || in.pcie_bp_active) {
            cur_share_pct = target;
            down_streak = 0;
        } else {
            ++down_streak;
            if (down_streak >= kDownCooldown) {
                cur_share_pct = target;
                down_streak = 0;
            }
        }

        // 4. Advisory single-lane active_prefill slice hint.
        int hint = 0;
        if (in.single_lane_ap && !kv_wm_active && !in.pcie_bp_active && in.active_decode <= 2 &&
            (in.pending_count >= 2 || in.oldest_wait_sec >= kBacklogWaitSec)) {
            hint = 1024;
        }

        initialized = true;
        AdaptivePrefillShareDecision dec;
        dec.share_pct = cur_share_pct;
        dec.kv_wm_blocked = kv_wm_active;
        dec.pcie_bp_active = in.pcie_bp_active;
        dec.slice_hint = hint;
        return dec;
    }
};

static_assert(std::is_trivially_copyable_v<AdaptivePrefillShareController>);
static_assert(sizeof(AdaptivePrefillShareController) <= 32);

// ---------------------------------------------------------------------------
// W4.9 S8c: Unified admission guard, cross-DP parked hotspot migration planner
// and scheduler idle conservation self-check.
// ---------------------------------------------------------------------------

struct AdmissionGuard {
    AdaptivePrefillShareController share_ctl{};

    static constexpr int kTrackC4cMaxSlots = 16;
    static constexpr bool track_c_4c_slots_safe(int max_slots) noexcept {
        return max_slots > 0 && max_slots <= kTrackC4cMaxSlots;
    }

    enum class AdmissionVerdict : uint8_t {
        Admit = 0,
        DeferSlotFull,
        DeferKvWatermark,
        SkipOversizedHol,
        DeferPages,
        DeferHostBytes,
        DeferPcieBackpressure,
        DeferCodePoolPressure,
    };

    struct AdmissionCheckInput {
        int free_slots = 0;
        int delta_pages = 0;
        int admit_free_pages = 0;
        int active_running_count = 0;
        uint64_t host_priv_bytes = 0;
        uint64_t need_host_bytes = 0;
        uint64_t host_priv_budget = 0;
        bool kv_wm_blocked = false;
        bool is_first_when_idle = false;
        bool is_overdue = false;
        bool pcie_bp_active = false;
        int prompt_len = 0;
        double waited_sec = 0.0;
        double pcie_max_defer_sec = PcieBackpressureController::kMaxDeferSec;
        uint64_t code_pool_used_bytes = 0;
        uint64_t code_pool_hard_bytes = 0;
    };

    static constexpr AdmissionVerdict evaluate_admission(const AdmissionCheckInput& in) noexcept {
        if (in.free_slots <= 0) return AdmissionVerdict::DeferSlotFull;
        if (in.code_pool_hard_bytes > 0 && in.code_pool_used_bytes >= in.code_pool_hard_bytes &&
            !in.is_first_when_idle) {
            return AdmissionVerdict::DeferCodePoolPressure;
        }
        if (AdaptivePrefillShareController::should_defer_admission(
                in.kv_wm_blocked, in.is_first_when_idle, in.delta_pages, in.is_overdue)) {
            return AdmissionVerdict::DeferKvWatermark;
        }
        if (in.delta_pages > in.admit_free_pages) {
            // Skip oversized HoL so smaller behind-it requests fit while 15s aging
            // (is_overdue) prevents starvation.
            if (in.active_running_count > 0 && !in.is_overdue && !in.is_first_when_idle) {
                return AdmissionVerdict::SkipOversizedHol;
            }
            return AdmissionVerdict::DeferPages;
        }
        if (in.need_host_bytes > 0 && in.host_priv_budget > 0 &&
            (in.host_priv_bytes + in.need_host_bytes > in.host_priv_budget) &&
            !in.is_first_when_idle) {
            return AdmissionVerdict::DeferHostBytes;
        }
        if (in.pcie_bp_active && in.prompt_len > 65536 && in.waited_sec < in.pcie_max_defer_sec &&
            !in.is_first_when_idle) {
            return AdmissionVerdict::DeferPcieBackpressure;
        }
        return AdmissionVerdict::Admit;
    }

    // 8c cross-DP parked hotspot migration planner (max 1 slot per call).
    static constexpr int kDpParkMigrateLoadDiff = 4;
    static constexpr uint64_t kDpParkMigrateFailCooldownNs = 5ull * 1000000000ull;

    struct DpParkMigrationCandidate {
        int dp_rank = -1;
        int slot = -1;
        bool is_parked = false;
        bool is_pinned = false;
        uint64_t parked_age_ns = 0;
        bool has_full_radix_backup = false;
        uint64_t last_use_ns = 0;
    };

    struct DpParkMigrationPlan {
        bool should_migrate = false;
        int src_rank = -1;
        int src_slot = -1;
        int dst_rank = -1;
    };

    static DpParkMigrationPlan plan_dp_park_migration(
        const int* rank_load, const int* rank_free_slots, const uint64_t* rank_cooldown_until_ns,
        int num_dp_groups, uint64_t now_ns,
        const std::vector<DpParkMigrationCandidate>& cands) noexcept {
        DpParkMigrationPlan plan;
        if (num_dp_groups < 2 || !rank_load || !rank_free_slots) return plan;
        int r_hi = -1;
        for (int r = 0; r < num_dp_groups; ++r) {
            if (r_hi < 0 || rank_load[r] > rank_load[r_hi]) r_hi = r;
        }
        int r_lo = -1;
        for (int r = 0; r < num_dp_groups; ++r) {
            if (r == r_hi) continue;
            if (rank_free_slots[r] < 1) continue;
            if (r_lo < 0 || rank_load[r] < rank_load[r_lo]) r_lo = r;
        }
        if (r_hi < 0 || r_lo < 0) return plan;
        if (rank_load[r_hi] - rank_load[r_lo] < kDpParkMigrateLoadDiff) return plan;
        if (rank_cooldown_until_ns && now_ns < rank_cooldown_until_ns[r_hi]) return plan;

        int best = -1;
        for (size_t i = 0; i < cands.size(); ++i) {
            const auto& c = cands[i];
            if (c.dp_rank != r_hi) continue;
            if (!c.is_parked || c.is_pinned) continue;
            if (c.parked_age_ns < LazyParkTable::kMinParkProtectNs) continue;
            if (!c.has_full_radix_backup) continue;
            if (best < 0 || c.last_use_ns < cands[size_t(best)].last_use_ns) best = int(i);
        }
        if (best < 0) return plan;
        plan.should_migrate = true;
        plan.src_rank = r_hi;
        plan.src_slot = cands[size_t(best)].slot;
        plan.dst_rank = r_lo;
        return plan;
    }

    // Scheduler idle conservation self-check (asserts only on a fully idle system).
    struct SchedulerIdleAuditInput {
        int active_requests = 0;
        int pending_requests = 0;
        bool has_active_prefill = false;
        int active_slots_total = 0;
        int park_pending_slots_total = 0;
        uint64_t active_leases = 0;
        uint64_t expected_parked_leases = 0;
        uint64_t active_pins = 0;
        int kv_pool_used_frames = 0;
        int kv_pool_parked_frames = 0;
        int stage_borrowed_frames = 0;
    };

    struct SchedulerIdleAuditResult {
        static constexpr uint32_t kErrActiveSlotLeak = 1u << 0;
        static constexpr uint32_t kErrLeaseLeak = 1u << 1;
        static constexpr uint32_t kErrPinLeak = 1u << 2;
        static constexpr uint32_t kErrStageBorrowLeak = 1u << 3;
        static constexpr uint32_t kErrKvFrameLeak = 1u << 4;
        bool ok = true;
        bool idle_checked = false;
        uint32_t error_mask = 0;
    };

    static SchedulerIdleAuditResult audit_idle_conservation(
        const SchedulerIdleAuditInput& in) noexcept {
        SchedulerIdleAuditResult res;
        const bool idle = (in.active_requests == 0 && in.pending_requests == 0 &&
                           !in.has_active_prefill && in.park_pending_slots_total == 0);
        if (!idle) return res;
        res.idle_checked = true;
        if (in.active_slots_total != 0) res.error_mask |= SchedulerIdleAuditResult::kErrActiveSlotLeak;
        if (in.active_leases != in.expected_parked_leases) {
            res.error_mask |= SchedulerIdleAuditResult::kErrLeaseLeak;
        }
        if (in.active_pins != 0) res.error_mask |= SchedulerIdleAuditResult::kErrPinLeak;
        if (in.stage_borrowed_frames != 0) {
            res.error_mask |= SchedulerIdleAuditResult::kErrStageBorrowLeak;
        }
        if (in.kv_pool_used_frames != in.kv_pool_parked_frames) {
            res.error_mask |= SchedulerIdleAuditResult::kErrKvFrameLeak;
        }
        res.ok = (res.error_mask == 0u);
        return res;
    }
};

// ---------------------------------------------------------------------------
// W4.9 S9: DP ALL/ANY rotating vote FSM, heterogeneous wave packer and the
// SRPT queue policy wrapper.
// ---------------------------------------------------------------------------

struct DpAllAnyVoteConfig {
    int all_interval = 4;
    int any_interval = 16;
    double kv_usage_cap = 0.90;

    static constexpr DpAllAnyVoteConfig interactive_default() noexcept {
        return DpAllAnyVoteConfig{4, 16, 0.90};
    }
    static constexpr DpAllAnyVoteConfig throughput_default() noexcept {
        return DpAllAnyVoteConfig{2, 32, 0.90};
    }
};

enum class DpVoteAction : uint8_t { DecodeStep = 0, PrefillStep = 1 };

struct DpAllAnyVoteState {
    int decode_step = 0;

    // Round 1: pure predicate over per-rank "wants a prefill step" bits.
    // `is_any` points (any_interval) trigger on ANY rank wanting prefill; `is_all` points
    // (all_interval) require ALL ranks; a coincident point uses ANY semantics.
    bool evaluate_round1(const DpAllAnyVoteConfig& cfg, int num_dp_groups, const double* kv_usage,
                         const uint8_t* has_schedulable_prefill,
                         bool* out_is_any = nullptr) const noexcept {
        if (num_dp_groups <= 0 || !kv_usage || !has_schedulable_prefill) {
            if (out_is_any) *out_is_any = false;
            return false;
        }
        const bool is_any = (cfg.any_interval > 0) && ((decode_step % cfg.any_interval) == 0);
        const bool is_all = (cfg.all_interval > 0) && ((decode_step % cfg.all_interval) == 0);
        if (out_is_any) *out_is_any = is_any;
        bool any_want = false;
        bool all_want = true;
        for (int r = 0; r < num_dp_groups; ++r) {
            const bool want = (kv_usage[r] <= cfg.kv_usage_cap) &&
                              (has_schedulable_prefill[r] != 0);
            any_want = any_want || want;
            all_want = all_want && want;
        }
        if (is_any) return any_want;  // Coincident point uses ANY semantics.
        if (is_all) return all_want;
        return false;
    }

    // Round 2: commit the outcome. An empty-handed Round-2 (Round-1 passed but nothing
    // was actually schedulable) MUST advance `decode_step` so the FSM can never stick
    // on the same ANY/ALL voting point (livelock immunity).
    DpVoteAction commit_round2(bool round1_pass, bool any_scheduled) noexcept {
        if (round1_pass && any_scheduled) {
            decode_step = 0;
            return DpVoteAction::PrefillStep;
        }
        ++decode_step;
        return DpVoteAction::DecodeStep;
    }

    // Decode-branch zombie cancellation cleanup: erase cancelled waiting entries so a
    // stale entry can never poison the next ALL vote.
    template <typename Entry, typename Pred>
    static size_t cleanup_cancelled_waiting(std::vector<Entry>& waiting, Pred is_cancelled) {
        const size_t before = waiting.size();
        waiting.erase(std::remove_if(waiting.begin(), waiting.end(),
                                     [&](const Entry& e) { return is_cancelled(e); }),
                      waiting.end());
        return before - waiting.size();
    }
};

struct DpHeteroWavePacker {
    static constexpr int kBuckets[6] = {48, 128, 256, 512, 1024, 2048};
    static constexpr int kDp2Tp4MaxBucket = 256;
    static constexpr int kDp8MaxBucket = 2048;
    static constexpr double kMinFillEfficiency = 0.50;
    static constexpr double kForceEmitWaitSec = 3.0;

    // Smallest fixed bucket >= max_delta capped by topology, or the cap when chunking a
    // multi-slice prompt (max_delta > cap). Every returned bucket is a multiple of 4.
    static constexpr int select_bucket(int max_delta, bool is_dp2_tp4) noexcept {
        if (max_delta <= 0) return 0;
        const int cap = is_dp2_tp4 ? kDp2Tp4MaxBucket : kDp8MaxBucket;
        for (int i = 0; i < 6; ++i) {
            if (kBuckets[i] > cap) break;
            if (kBuckets[i] >= max_delta) return kBuckets[i];
        }
        return cap;
    }

    struct DpWaveSlotSpec {
        int dp_rank = 0;
        int start_off = 0;
        int total_len = 0;  // Remaining prefill delta for this rank (may be < bucket_len).
        double waited_sec = 0.0;
        bool is_cold = true;
        bool valid = false;
    };

    struct DpWavePlan {
        bool emit = false;
        int bucket_len = 0;
        int wave_cnt = 0;
        double fill_efficiency = 0.0;
        std::array<int, 8> start_off{};
        std::array<int, 8> valid_len{};
        std::array<uint8_t, 8> reset_slot{};
        std::array<uint8_t, 8> is_final{};
    };

    static DpWavePlan plan_wave(const std::vector<DpWaveSlotSpec>& specs,
                                bool is_dp2_tp4) noexcept {
        DpWavePlan plan;
        std::array<DpWaveSlotSpec, 8> act{};
        std::array<uint8_t, 8> seen_rank{};
        int n = 0;
        int max_delta = 0;
        double max_wait = 0.0;
        for (const auto& s : specs) {
            if (n >= 8) break;
            if (!s.valid) continue;
            if (s.dp_rank < 0 || s.dp_rank >= 8) continue;
            if (seen_rank[size_t(s.dp_rank)]) continue;
            if (s.total_len <= 0) continue;
            seen_rank[size_t(s.dp_rank)] = 1u;
            act[size_t(n)] = s;
            max_delta = std::max(max_delta, s.total_len);
            max_wait = std::max(max_wait, s.waited_sec);
            ++n;
        }
        plan.wave_cnt = n;
        if (n < 2) return plan;
        const int bucket = select_bucket(max_delta, is_dp2_tp4);
        if (bucket <= 0) return plan;
        plan.bucket_len = bucket;

        int sum_valid = 0;
        for (int i = 0; i < n; ++i) {
            const auto& s = act[size_t(i)];
            const size_t r = size_t(s.dp_rank);
            const int rem = s.total_len;
            const bool final_chunk = (rem <= bucket);
            int vlen = std::min(rem, bucket);
            if (!final_chunk) {
                vlen = vlen & ~1;  // Non-final chunks stay even-aligned.
                if (vlen < 2) vlen = 2;
            }
            plan.start_off[r] = s.start_off;
            plan.valid_len[r] = vlen;
            plan.reset_slot[r] = (s.start_off == 0) ? 1u : 0u;
            plan.is_final[r] = final_chunk ? 1u : 0u;
            sum_valid += vlen;
        }
        plan.fill_efficiency = double(sum_valid) / double(n * bucket);
        plan.emit = (plan.fill_efficiency >= kMinFillEfficiency) ||
                    (max_wait >= kForceEmitWaitSec);
        return plan;
    }

    // Position / active mask / pad-token metadata: [0..t_valid) real tokens in order,
    // [t_valid..t_bucket) sentinel pad (pos = -6, act = 0, tok = 0).
    static void fill_pad_metadata(int t_valid, int t_bucket, int start_off, int32_t* pos_pad,
                                  int32_t* act_pad, int32_t* tok_pad) noexcept {
        if (t_bucket < 0) t_bucket = 0;
        const int v = std::clamp(t_valid, 0, t_bucket);
        for (int t = 0; t < v; ++t) {
            if (pos_pad) pos_pad[t] = start_off + t;
            if (act_pad) act_pad[t] = 1;
        }
        for (int t = v; t < t_bucket; ++t) {
            if (pos_pad) pos_pad[t] = -6;
            if (act_pad) act_pad[t] = 0;
            if (tok_pad) tok_pad[t] = 0;
        }
    }
};

// SRPT + HoL-bypass queue policy wrapper exposing the DP vote FSM and wave packer.
struct SrptQueuePolicy {
    PrefillSrptConfig cfg{};
    DpAllAnyVoteState vote_state{};

    static constexpr bool is_overdue(const PrefillCandidate& c,
                                     const PrefillSrptConfig& c2) noexcept {
        return PrefillSrptPolicy::is_overdue(c, c2);
    }

    static bool srpt_before(const PrefillCandidate& a, const PrefillCandidate& b,
                            const PrefillSrptConfig& c2) noexcept {
        return PrefillSrptPolicy::srpt_before(a, b, c2);
    }

    static std::vector<size_t> order_pending_srpt(
        const std::vector<PrefillCandidate>& cands, const PrefillSrptConfig& c2,
        const std::function<int(size_t, size_t)>& lcp_fn = nullptr, int lcp_min_tokens = 256,
        size_t* out_overdue_count = nullptr) {
        return PrefillSrptPolicy::order_pending_srpt(cands, c2, lcp_fn, lcp_min_tokens,
                                                     out_overdue_count);
    }

    static constexpr bool is_hol_bypass_eligible(const PrefillCandidate& c,
                                                 const PrefillSrptConfig& c2) noexcept {
        return PrefillSrptPolicy::is_hol_bypass_eligible(c, c2);
    }

    static HolBypassPlan select_hol_bypasses(const std::vector<PrefillCandidate>& pending,
                                             const PrefillSrptConfig& c2, int avail_slots,
                                             int bypasses_since_active_slice,
                                             bool active_prefill_overdue = false,
                                             bool aged_blocked_by_resources = false) {
        return PrefillSrptPolicy::select_hol_bypasses(pending, c2, avail_slots,
                                                      bypasses_since_active_slice,
                                                      active_prefill_overdue,
                                                      aged_blocked_by_resources);
    }

    static void record_passed_over(std::vector<int>& passed_over_counts,
                                   const std::vector<uint64_t>& enqueue_seqs,
                                   const std::vector<uint8_t>& admitted_mask) noexcept {
        PrefillSrptPolicy::record_passed_over(passed_over_counts, enqueue_seqs, admitted_mask);
    }
};

// ---------------------------------------------------------------------------
// Single pure-function unified step routing truth table.
// ---------------------------------------------------------------------------

struct StepPlanRouter {
    static constexpr int kDpIsPrefillMaxDelta = 48;
    static constexpr int kOneShotMaxDelta = 512;
    static constexpr int kLongPrefixYieldTokens = 16384;
    static constexpr double kHarvestNoCooldownHeadroomMs = 80.0;

    enum class PrefillSource : uint8_t {
        Cold = 0,
        RadixFull40L = 1,
        RadixPartial = 2,
        Parked = 3,
    };

    enum class TopologyKind : uint8_t {
        SingleDp4c = 0,
        Dp2Tp4_8c = 1,
        Dp8Ep8_8c = 2,
    };

    enum class StepRouteAction : uint8_t {
        DpIsPrefillMicro = 0,
        OneShotPrefillSlice = 1,
        HybridBatchStep = 2,
        DpHeteroWave = 3,
        ChunkedActivePrefill = 4,
        RejectBackToQueueSkipAp = 5,
        DeferWaitStage = 6,
    };

    struct StepRouteInput {
        int prompt_len = 0;
        int cached_len = 0;
        int decode_linear_cap = 65536;
        int stage_max_seq = 1048576;
        bool has_stage = true;
        bool start_off_aligned_256 = true;
        PrefillSource source = PrefillSource::Cold;
        int active_decode = 0;
        TopologyKind topology = TopologyKind::SingleDp4c;
        bool active_prefill_busy = false;
        bool has_vl_spans = false;
        bool has_prompt_logprobs = false;
        bool hybrid_batch_enabled = false;
        int hybrid_n_pf_budget = 0;
        bool dp_wave_ready = false;
        bool promote_park_to_dummy = false;
        double est_itl_headroom_ms = 200.0;
    };

    struct StepRouteDecision {
        StepRouteAction action = StepRouteAction::DeferWaitStage;
        bool use_stage = false;
        bool use_dummy_slot = false;
        bool use_dp_buf_zero_copy = false;
        bool set_hol_bypass_skip_ap = false;
        bool skip_cooldown_harvest_next = false;
        bool yield_after_prefix_load = false;
        int dp_bucket_len = 0;
    };

    static StepRouteDecision route(const StepRouteInput& in) noexcept {
        StepRouteDecision dec;
        const int plen = std::max(0, in.prompt_len);
        const int clen = std::clamp(in.cached_len, 0, std::max(0, plen - 1));
        const int delta = std::max(0, plen - clen);
        const bool needs_stage = (in.decode_linear_cap > 0) && (in.prompt_len > in.decode_linear_cap);
        const bool multi_dp = (in.topology != TopologyKind::SingleDp4c);

        // Long prefix restore yield: never block an active decode step behind a huge
        // Radix restore (>16K tokens).
        dec.yield_after_prefix_load =
            ((in.source == PrefillSource::RadixFull40L ||
              in.source == PrefillSource::RadixPartial) &&
             in.cached_len >= kLongPrefixYieldTokens && in.active_decode > 0);

        // VL spans or prompt_logprobs always run through chunked active prefill.
        if (in.has_vl_spans || in.has_prompt_logprobs) {
            if (in.active_prefill_busy) {
                dec.action = StepRouteAction::DeferWaitStage;
                dec.use_stage = false;
            } else {
                dec.action = StepRouteAction::ChunkedActivePrefill;
                dec.use_stage = needs_stage && in.has_stage;
                dec.use_dummy_slot = multi_dp;
            }
            return dec;
        }

        // Small delta: micro batched-decode-prefill.
        if (delta <= kDpIsPrefillMaxDelta) {
            const bool micro_ok =
                (in.source == PrefillSource::Parked ||
                 in.source == PrefillSource::RadixFull40L ||
                 (in.topology != TopologyKind::SingleDp4c &&
                  in.source == PrefillSource::Cold && in.prompt_len <= kDpIsPrefillMaxDelta));
            if (micro_ok) {
                dec.action = StepRouteAction::DpIsPrefillMicro;
                dec.use_stage = false;
                dec.use_dp_buf_zero_copy = in.active_prefill_busy;
                return dec;
            }
            // RadixPartial, Cold on SingleDp4c (BOS single-pass precision invariance),
            // or Cold with prompt_len > 48.
            if (needs_stage && in.active_prefill_busy) {
                dec.action = StepRouteAction::RejectBackToQueueSkipAp;
                dec.set_hol_bypass_skip_ap = true;
                return dec;
            }
            if (multi_dp && in.active_prefill_busy) {
                dec.action = StepRouteAction::RejectBackToQueueSkipAp;
                dec.set_hol_bypass_skip_ap = true;
                return dec;
            }
            dec.action = StepRouteAction::OneShotPrefillSlice;
            dec.use_stage = needs_stage && in.has_stage;
            dec.use_dummy_slot = multi_dp;
            dec.use_dp_buf_zero_copy = in.active_prefill_busy && !needs_stage && !multi_dp;
            dec.skip_cooldown_harvest_next =
                (!dec.use_stage && !multi_dp && !in.active_prefill_busy &&
                 in.est_itl_headroom_ms >= kHarvestNoCooldownHeadroomMs);
            return dec;
        }

        // Medium delta (48, 512]: hard rule, NEVER micro.
        if (delta <= kOneShotMaxDelta) {
            if (needs_stage && in.active_prefill_busy) {
                dec.action = StepRouteAction::RejectBackToQueueSkipAp;
                dec.set_hol_bypass_skip_ap = true;
                dec.use_stage = false;
                return dec;
            }
            if (needs_stage) {
                if (in.has_stage && in.prompt_len <= in.stage_max_seq) {
                    dec.action = StepRouteAction::OneShotPrefillSlice;
                    dec.use_stage = true;
                    dec.use_dummy_slot = multi_dp;
                    dec.skip_cooldown_harvest_next = false;
                } else {
                    dec.action = StepRouteAction::ChunkedActivePrefill;
                    dec.use_stage = in.has_stage;
                    dec.use_dummy_slot = multi_dp;
                }
                return dec;
            }
            if (in.hybrid_batch_enabled && in.active_decode > 0 && in.hybrid_n_pf_budget > 0 &&
                delta <= in.hybrid_n_pf_budget && in.source != PrefillSource::RadixPartial) {
                dec.action = StepRouteAction::HybridBatchStep;
                dec.use_stage = false;
                dec.use_dp_buf_zero_copy = in.active_prefill_busy;
                return dec;
            }
            if (multi_dp && !in.active_prefill_busy && in.dp_wave_ready) {
                dec.action = StepRouteAction::DpHeteroWave;
                dec.dp_bucket_len = DpHeteroWavePacker::select_bucket(
                    delta, in.topology == TopologyKind::Dp2Tp4_8c);
                dec.use_stage = false;
                return dec;
            }
            if (in.topology == TopologyKind::SingleDp4c) {
                dec.action = StepRouteAction::OneShotPrefillSlice;
                dec.use_stage = false;
                dec.use_dummy_slot = false;
                dec.use_dp_buf_zero_copy = in.active_prefill_busy;
                dec.skip_cooldown_harvest_next =
                    (in.est_itl_headroom_ms >= kHarvestNoCooldownHeadroomMs);
                return dec;
            }
            // Multi-DP without a ready wave: never touch an occupied dummy slot, never
            // fall back to micro.
            if (in.active_prefill_busy) {
                dec.action = StepRouteAction::RejectBackToQueueSkipAp;
                dec.set_hol_bypass_skip_ap = true;
                return dec;
            }
            dec.action = StepRouteAction::OneShotPrefillSlice;
            dec.use_stage = false;
            dec.use_dummy_slot = true;
            dec.skip_cooldown_harvest_next =
                (in.est_itl_headroom_ms >= kHarvestNoCooldownHeadroomMs);
            return dec;
        }

        // Large delta (> 512).
        if (in.active_prefill_busy) {
            dec.action = StepRouteAction::DeferWaitStage;
            dec.use_stage = false;
            return dec;
        }
        const int wave_cap = (in.topology == TopologyKind::Dp2Tp4_8c)
                                 ? DpHeteroWavePacker::kDp2Tp4MaxBucket
                                 : DpHeteroWavePacker::kDp8MaxBucket;
        if (multi_dp && in.dp_wave_ready && !needs_stage && delta <= wave_cap) {
            dec.action = StepRouteAction::DpHeteroWave;
            dec.dp_bucket_len = DpHeteroWavePacker::select_bucket(
                delta, in.topology == TopologyKind::Dp2Tp4_8c);
            return dec;
        }
        if (in.hybrid_batch_enabled && in.active_decode > 0 && in.hybrid_n_pf_budget > 0 &&
            !needs_stage && in.source != PrefillSource::RadixPartial) {
            dec.action = StepRouteAction::HybridBatchStep;
            dec.use_stage = false;
            return dec;
        }
        dec.action = StepRouteAction::ChunkedActivePrefill;
        dec.use_stage = needs_stage && in.has_stage;
        dec.use_dummy_slot = multi_dp && (needs_stage || in.promote_park_to_dummy ||
                                          in.source != PrefillSource::Parked);
        return dec;
    }
};

// ---------------------------------------------------------------------------
// CL-7: Hybrid decode + prefill budget controller (5-mode hysteresis FSM) and
// 64-bit operator mask builder for fused hybrid steps.
// ---------------------------------------------------------------------------

enum class HybridMode : uint8_t {
    EscapePF = 0,
    HybHigh = 1,
    HybMid = 2,
    HybLow = 3,
    DecOnly = 4,
};

struct HybridBudgetInput {
    int active_decode = 0;
    int pending_prefill = 0;
    int n_dec_tokens = 0;
    int pf_pos_end = 0;
    int pf_remaining = 0;
    double last_step_ms = 0.0;
    double itl_slo_ms = 100.0;
    double code_pool_used_mib = 0.0;
    bool is_4c_lite = false;
    bool align_mod4 = false;
    bool enabled = true;
};

struct HybridBudgetDecision {
    HybridMode mode = HybridMode::EscapePF;
    int t_budget = 0;
    int n_pf_tokens = 0;
    bool escape_to_pure_pf = false;
};

struct HybridBudgetController {
    static constexpr double kEmaAlpha = 0.20;
    static constexpr double kDownRatio = 0.85;
    static constexpr double kUpRatio = 0.65;
    static constexpr double kCodePoolStopMib = 68.0;
    static constexpr double kCodePoolResumeMib = 64.0;
    static constexpr int kDownStreak = 3;
    static constexpr int kUpStreak = 16;
    static constexpr int kCooldownSteps = 8;

    HybridMode mode = HybridMode::EscapePF;
    double step_ema_ms = 0.0;
    bool ema_initialized = false;
    int recover_streak = 0;
    int down_streak = 0;
    int up_streak = 0;
    int cooldown = 0;

    static constexpr int context_n_pf_cap(int pf_pos_end) noexcept {
        if (pf_pos_end <= 32768) return 192;
        if (pf_pos_end <= 262144) return 128;
        return 64;
    }

    // Little's Law Queue-Ramp Escape (4c W7-Lite single-DP only): when a burst backlog sits behind
    // a short/medium <=64K prompt (remaining <= 8192) while decode concurrency is under-saturated
    // (< 9 on burst >=3, or < 5 on trailing backlog >=1), briefly burst via EscapePF (SP4) to ramp
    // decode batching and prevent RL-2 queue explosion; giant/long prompts (> 8192 rem or > 64K ctx)
    // and 8c multi-DP (T=256) ALWAYS stay fused!
    static constexpr bool should_queue_ramp_escape(int active_decode, int pending_prefill,
                                                   int pf_remaining, int pf_pos_end,
                                                   bool is_4c_lite = true) noexcept {
        if (!is_4c_lite || active_decode <= 0 || pf_remaining <= 0 || pf_remaining > 8192 ||
            pf_pos_end > 65536) {
            return false;
        }
        return (pending_prefill >= 3 && active_decode < 9) ||
               (pending_prefill >= 1 && active_decode < 5);
    }

    HybridBudgetDecision update(const HybridBudgetInput& in) noexcept {
        HybridBudgetDecision dec;
        if (!in.enabled) {
            dec.mode = HybridMode::DecOnly;
            dec.t_budget = 0;
            dec.n_pf_tokens = 0;
            dec.escape_to_pure_pf = false;
            return dec;
        }
        if (in.active_decode <= 0 ||
            should_queue_ramp_escape(in.active_decode, in.pending_prefill,
                                     in.pf_remaining, in.pf_pos_end, in.is_4c_lite)) {
            mode = HybridMode::EscapePF;
            recover_streak = 0;
            down_streak = 0;
            up_streak = 0;
            cooldown = 0;
            dec.mode = HybridMode::EscapePF;
            dec.t_budget = 0;
            dec.n_pf_tokens = 0;
            dec.escape_to_pure_pf = true;
            return dec;
        }
        if (in.last_step_ms > 0.0) {
            if (!ema_initialized) {
                step_ema_ms = in.last_step_ms;
                ema_initialized = true;
            } else {
                step_ema_ms = kEmaAlpha * in.last_step_ms + (1.0 - kEmaAlpha) * step_ema_ms;
            }
        }

        const int t_cap = in.is_4c_lite ? 128 : 256;
        const bool press =
            (in.code_pool_used_mib >= kCodePoolStopMib) || (in.n_dec_tokens >= t_cap);
        const bool clear =
            (in.code_pool_used_mib < kCodePoolResumeMib) && (in.n_dec_tokens < t_cap);

        if (mode == HybridMode::EscapePF) {
            mode = press ? HybridMode::DecOnly : HybridMode::HybHigh;
            recover_streak = 0;
            down_streak = 0;
            up_streak = 0;
        }
        if (press) {
            mode = HybridMode::DecOnly;
            recover_streak = 0;
            down_streak = 0;
            up_streak = 0;
        }
        if (mode == HybridMode::DecOnly) {
            if (clear) {
                ++recover_streak;
                if (recover_streak >= kCooldownSteps) {
                    mode = HybridMode::HybLow;
                    recover_streak = 0;
                    cooldown = kCooldownSteps;
                }
            } else {
                recover_streak = 0;
            }
        } else if (ema_initialized) {
            if (step_ema_ms > kDownRatio * in.itl_slo_ms) {
                ++down_streak;
                up_streak = 0;
                if (down_streak >= kDownStreak) {
                    if (mode == HybridMode::HybHigh) mode = HybridMode::HybMid;
                    else if (mode == HybridMode::HybMid) mode = HybridMode::HybLow;
                    down_streak = 0;
                    cooldown = kCooldownSteps;
                } else if (cooldown > 0) {
                    --cooldown;
                }
            } else if (cooldown > 0) {
                --cooldown;
                down_streak = 0;
                up_streak = 0;
            } else if (step_ema_ms < kUpRatio * in.itl_slo_ms) {
                ++up_streak;
                down_streak = 0;
                if (up_streak >= kUpStreak) {
                    if (mode == HybridMode::HybLow) mode = HybridMode::HybMid;
                    else if (mode == HybridMode::HybMid) mode = HybridMode::HybHigh;
                    up_streak = 0;
                    cooldown = kCooldownSteps;
                }
            } else {
                down_streak = 0;
                up_streak = 0;
            }
        }

        int n_pf = 0;
        switch (mode) {
            case HybridMode::HybHigh: n_pf = 192; break;
            case HybridMode::HybMid: n_pf = 128; break;
            case HybridMode::HybLow: n_pf = 64; break;
            default: n_pf = 0; break;
        }
        if (n_pf > 0) {
            n_pf = std::min(n_pf, context_n_pf_cap(in.pf_pos_end));
            n_pf = std::min(n_pf, std::max(0, in.pf_remaining));
            n_pf = std::min(n_pf, std::max(0, t_cap - in.n_dec_tokens));
            const int align = in.align_mod4 ? 4 : 2;
            n_pf = (n_pf / align) * align;
        }
        int t_budget = 0;
        if (n_pf <= 0) {
            t_budget = 0;
        } else if (in.is_4c_lite) {
            t_budget = 128;
        } else {
            t_budget = (in.n_dec_tokens + n_pf <= 128) ? 128 : 256;
        }

        dec.mode = mode;
        dec.t_budget = t_budget;
        dec.n_pf_tokens = n_pf;
        dec.escape_to_pure_pf = false;
        return dec;
    }
};

static_assert(std::is_trivially_copyable_v<HybridBudgetController>);

struct HybridOptMaskBuilder {
    static constexpr uint64_t build(int max_pos_dec, int pf_pos_end, bool has_pf, int layer_idx,
                                    bool dec_tree_mode, bool pf_is_yoco_tail) noexcept {
        uint64_t mask = 0;
        // Decode position region: bit 16 for short contexts (<= 4096), otherwise one bit
        // per 64K span in [0..15]. Bit 16 is mutually exclusive with bits 0..15.
        if (max_pos_dec <= 4096) {
            mask |= (1ull << 16);
        } else {
            for (int k = 0; k < 16; ++k) {
                if (max_pos_dec > k * 65536) mask |= (1ull << k);
            }
        }
        if (has_pf) {
            mask |= (1ull << 33);
            for (int k = 0; k < 16; ++k) {
                if (pf_pos_end > k * 65536) mask |= (1ull << (17 + k));
            }
            if (layer_idx == 1 || layer_idx == 14) mask |= (1ull << 34);
            if (pf_is_yoco_tail) mask |= (1ull << 36);
        }
        if (dec_tree_mode) mask |= (1ull << 35);
        return mask;
    }
};

// ---------------------------------------------------------------------------
// Phase 1 Contract 2: YOCO tail coalescer, prefill cost calibrator, and
// PD coexistence controller (macro cost-adaptive TDM vs steady hybrid fusion).
// ---------------------------------------------------------------------------

// Coordinates multi-rank entry into the YOCO tail phase so ready ranks coalesce
// instead of entering one-by-one and serializing tail work.
//
// Edge case note (`ready_cnt == 0`): when no active rank is waiting at a YOCO
// boundary (or `ranks == nullptr` / `num_ranks <= 0`), nothing is held;
// `evaluate()` resets `wait_streak = 0` and returns `{true, 0, 0, 0}` so
// non-boundary ranks are never stalled.
struct YocoTailCoalescer {
    static constexpr int kMaxWaitSteps = 4;
    static constexpr int kSmallRemBypass = 512;

    struct RankState {
        bool active = false;
        bool at_yoco_boundary = false;
        bool already_in_yoco = false;
        bool overdue = false;
        int remaining = 0;
        // Total prompt length (>0): distinguishes genuine short prompts (prompt_total <= 512)
        // from long prompts arriving at yoco_start = ((total - 256) / 256) * 256 whose
        // remaining tail is algebraically always in [256, 511] <= kSmallRemBypass.
        int prompt_total = 0;
    };

    struct Decision {
        bool allow_yoco_tail = false;
        uint64_t rank_hold_mask = 0;
        int held_ranks = 0;
        int ready_ranks = 0;
    };

    int wait_streak = 0;

    Decision evaluate(const RankState* ranks, int num_ranks) noexcept {
        if (ranks == nullptr || num_ranks <= 0) {
            wait_streak = 0;
            return Decision{true, 0u, 0, 0};
        }
        int active_cnt = 0;
        int ready_cnt = 0;
        bool any_in_yoco = false;
        bool any_bypass = false;
        for (int r = 0; r < num_ranks; ++r) {
            const RankState& st = ranks[r];
            if (!st.active) continue;
            ++active_cnt;
            if (st.already_in_yoco) any_in_yoco = true;
            if (st.at_yoco_boundary) {
                ++ready_cnt;
                const int bypass_metric = (st.prompt_total > 0) ? st.prompt_total : st.remaining;
                if (st.overdue || bypass_metric <= kSmallRemBypass) {
                    any_bypass = true;
                }
            }
        }
        const bool release = (num_ranks <= 1) || any_in_yoco || (ready_cnt == 0) ||
                             (ready_cnt >= (active_cnt + 1) / 2) ||
                             (ready_cnt == active_cnt) || any_bypass ||
                             (wait_streak >= kMaxWaitSteps);
        if (release) {
            wait_streak = 0;
            return Decision{true, 0u, 0, ready_cnt};
        }
        ++wait_streak;
        uint64_t mask = 0u;
        for (int r = 0; r < num_ranks && r < 64; ++r) {
            if (ranks[r].active && ranks[r].at_yoco_boundary) {
                mask |= (uint64_t{1} << r);
            }
        }
        return Decision{false, mask, ready_cnt, ready_cnt};
    }
};

static_assert(std::is_trivially_copyable_v<YocoTailCoalescer>);

// Online prefill cost calibrator (sec/token) selecting from the {1024, 2048, 4096}
// macro slice ladder against a target decode pause budget.
struct PrefillCostCalibrator {
    static constexpr int kMinObsTokens = 128;
    static constexpr int kFullWidthTokens = 1024;
    static constexpr std::array<int, 3> kSliceLadder{1024, 2048, 4096};

    double sec_per_tok = 0.0;
    bool calibrated = false;
    bool saw_full_width = false;

    void observe(int tokens, double elapsed_sec) noexcept {
        if (tokens < kMinObsTokens || elapsed_sec <= 0.0 || !std::isfinite(elapsed_sec)) {
            return;
        }
        const double sample = elapsed_sec / double(tokens);
        if (!std::isfinite(sample) || sample <= 0.0) {
            return;
        }
        if (!calibrated) {
            sec_per_tok = sample;
            calibrated = true;
            if (tokens >= kFullWidthTokens) saw_full_width = true;
        } else if (tokens >= kFullWidthTokens && !saw_full_width) {
            sec_per_tok = sample;
            saw_full_width = true;
        } else if (tokens < kFullWidthTokens) {
            sec_per_tok = 0.90 * sec_per_tok + 0.10 * sample;
        } else {
            sec_per_tok = 0.75 * sec_per_tok + 0.25 * sample;
        }
    }

    int recommend_slice_toks(int target_pause_ms, int min_slice, int max_slice) const noexcept {
        if (min_slice > max_slice) {
            std::swap(min_slice, max_slice);
        }
        const int lo = std::max(1, min_slice);
        const int hi = std::max(lo, max_slice);
        // Uncalibrated or disabled pause target: return default max ladder step
        // clamped into [lo, hi] so behavior matches legacy default until observed.
        if (!calibrated || sec_per_tok <= 0.0 || target_pause_ms <= 0) {
            return std::clamp(kSliceLadder.back(), lo, hi);
        }
        const double target_ms = double(target_pause_ms);
        int best = 0;
        for (int s : kSliceLadder) {
            if (s < lo || s > hi) continue;
            const double est_ms = double(s) * sec_per_tok * 1000.0;
            if (est_ms <= target_ms) {
                best = s;
            }
        }
        if (best > 0) return best;
        for (int s : kSliceLadder) {
            if (s >= lo && s <= hi) return s;
        }
        return lo;
    }
};

static_assert(std::is_trivially_copyable_v<PrefillCostCalibrator>);

enum class PdCoexistenceState : int {
    MacroCostAdaptiveTdm = 0,
    SteadyHybridFusion = 1,
    PhysicalPdReserved = 2,
};

struct PdCoexistenceController {
    PrefillCostCalibrator cost_cal{};
    PdCoexistenceState cur_state = PdCoexistenceState::MacroCostAdaptiveTdm;

    static constexpr int decode_yield_rounds(int active_decode) noexcept {
        if (active_decode <= 2) return 4;
        if (active_decode <= 8) return 6;
        return 8;
    }

    struct Input {
        int active_decode = 0;
        int pending_prefill = 0;
        bool hybrid_enabled = false;
        bool hybrid_eligible = false;
        bool hybrid_code_pool_ready = false;
        bool queue_ramp_escape = false;
        int base_active_slice_toks = 4096;
        int slice_hint = 0;
        int target_pause_ms = 0;
        int min_macro_slice_toks = 1024;
        bool user_pinned_slice = false;
    };

    struct Decision {
        PdCoexistenceState state = PdCoexistenceState::MacroCostAdaptiveTdm;
        int macro_slice_toks = 4096;
        int min_decode_yield_rounds = 4;
        bool use_hybrid = false;
    };

    Decision evaluate(const Input& in) noexcept {
        const bool use_hybrid = in.hybrid_enabled && in.hybrid_eligible &&
                                in.hybrid_code_pool_ready && !in.queue_ramp_escape &&
                                in.active_decode > 0 && in.pending_prefill > 0;
        cur_state = use_hybrid ? PdCoexistenceState::SteadyHybridFusion
                               : PdCoexistenceState::MacroCostAdaptiveTdm;
        const int min_decode_yield = decode_yield_rounds(in.active_decode);
        int macro_slice = in.base_active_slice_toks;
        if (!in.user_pinned_slice) {
            macro_slice = (in.slice_hint > 0) ? in.slice_hint : in.base_active_slice_toks;
            if (in.target_pause_ms > 0 && cost_cal.calibrated) {
                const int floor_s = std::max(1024, in.min_macro_slice_toks);
                const int rec = cost_cal.recommend_slice_toks(
                    in.target_pause_ms, floor_s, std::max(floor_s, in.base_active_slice_toks));
                macro_slice = std::min(macro_slice, rec);
            }
        }
        return Decision{cur_state, macro_slice, min_decode_yield, use_hybrid};
    }
};

static_assert(std::is_trivially_copyable_v<PdCoexistenceController>);

}  // namespace g2m
