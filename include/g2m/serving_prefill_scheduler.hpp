// Model-agnostic Layer-2 SRPT + HoL-Bypass Prefill Scheduler Policy (STL-only).
// Combines:
//   - 4C-Serve Item 3: Short-tail / prefix-hit bypass while a long cold `active_prefill` is chunking,
//     routing small-delta requests directly into batched prefill without waiting behind 40K-100K+ prompts.
//   - FG3a (Gaudium-inspired SRPT): Shortest-Remaining-Prefill-Tokens ordering (respecting Radix/Parked
//     prefix cache hits) with dual starvation-prevention guarantees:
//       (a) Wall-clock aging (`waited_sec >= aging_sec`, aligned with CL-2 kMaxDeferSec = 15s)
//       (b) Bounded skip patience (`passed_over_count >= overdue_slice_patience`)
//       (c) Bounded short-bypass quota per active_prefill slice (`max_bypasses_per_long`)
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace g2m {

struct PrefillSrptConfig {
    int bypass_max_delta = 256;       // CLI --prefill-bypass-max-delta (0 = disable HoL bypass)
    double aging_sec = 15.0;          // CLI --prefill-aging-sec (wall-clock starvation bound)
    int max_bypasses_per_long = 4;    // CLI --prefill-bypass-quota (max short bypasses per active_prefill slice)
    int overdue_slice_patience = 8;   // Max times a newer shorter request may skip an older waiting request
};

struct PrefillCandidate {
    size_t index = 0;                 // Caller index into pending list
    uint64_t enqueue_seq = 0;         // Monotonic enqueue order (strict FIFO tie-break & skip accounting)
    int prompt_len = 0;               // Total prompt tokens
    int cached_prefix_len = 0;        // Best cache hit length: max(park_resume_pos, radix_hit_len)
    double waited_sec = 0.0;          // Wall-clock time waited since enqueue
    int passed_over_count = 0;        // Number of times a newer shorter request jumped ahead
    bool cancelled = false;
    bool has_prompt_logprobs = false;
    bool has_vl_spans = false;
    bool has_valid_cache_hit = false; // Valid Parked or full-layer Radix hit eligible for batch prefill
    bool fits_seq_cap = true;
    bool admission_ok = true;         // Passes 4B page/host/CL2/slot admission guards

    int remaining_delta() const noexcept {
        if (prompt_len <= 0) return 0;
        const int clamped_hit = std::clamp(cached_prefix_len, 0, std::max(0, prompt_len - 1));
        return std::max(0, prompt_len - clamped_hit);
    }
};

struct HolBypassPlan {
    std::vector<size_t> selected_indices;  // Indices into input `pending` vector, ordered by SRPT
    bool blocked_by_quota = false;
    bool blocked_by_active_overdue = false;
    bool blocked_by_aged_pressure = false;
};

struct PrefillSrptPolicy {
    // True when a waiting request has reached its starvation-prevention bound (wall-clock OR skip patience).
    static constexpr bool is_overdue(const PrefillCandidate& c, const PrefillSrptConfig& cfg) noexcept {
        const bool time_due = (cfg.aging_sec > 0.0) && (c.waited_sec >= cfg.aging_sec);
        const bool skip_due = (cfg.overdue_slice_patience > 0) && (c.passed_over_count >= cfg.overdue_slice_patience);
        return time_due || skip_due;
    }

    // Strict weak ordering implementing Gaudium-style starvation-free SRPT:
    //   1. Overdue requests always precede non-overdue requests (FIFO among overdue).
    //   2. Among non-overdue requests: shortest remaining uncached prefill delta first (SRPT).
    //   3. Tie-break equal delta by larger cached prefix hit (free reuse), then older enqueue_seq (FIFO).
    static bool srpt_before(const PrefillCandidate& a, const PrefillCandidate& b,
                            const PrefillSrptConfig& cfg) noexcept {
        const bool a_over = is_overdue(a, cfg);
        const bool b_over = is_overdue(b, cfg);
        if (a_over != b_over) return a_over;
        if (a_over && b_over) {
            if (a.enqueue_seq != b.enqueue_seq) return a.enqueue_seq < b.enqueue_seq;
            return a.waited_sec > b.waited_sec;
        }
        const int da = a.remaining_delta();
        const int db = b.remaining_delta();
        if (da != db) return da < db;
        if (a.cached_prefix_len != b.cached_prefix_len) return a.cached_prefix_len > b.cached_prefix_len;
        if (a.enqueue_seq != b.enqueue_seq) return a.enqueue_seq < b.enqueue_seq;
        return a.index < b.index;
    }

    // Order pending admission candidates by starvation-free SRPT, optionally preserving prefix-cache LCP
    // locality ONLY among peers in the same remaining-delta work tier (never letting a huge cold prompt
    // jump ahead of a genuinely short-delta request!).
    static std::vector<size_t> order_pending_srpt(
        const std::vector<PrefillCandidate>& cands,
        const PrefillSrptConfig& cfg,
        const std::function<int(size_t, size_t)>& lcp_fn = nullptr,
        int lcp_min_tokens = 256,
        size_t* out_overdue_count = nullptr) {
        const size_t n = cands.size();
        std::vector<size_t> order;
        order.reserve(n);
        if (out_overdue_count) *out_overdue_count = 0;
        if (n == 0) return order;

        std::vector<size_t> overdue;
        std::vector<size_t> fresh;
        overdue.reserve(n);
        fresh.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            if (cands[i].cancelled) continue;
            if (is_overdue(cands[i], cfg)) overdue.push_back(i);
            else fresh.push_back(i);
        }

        std::stable_sort(overdue.begin(), overdue.end(), [&](size_t ia, size_t ib) {
            return srpt_before(cands[ia], cands[ib], cfg);
        });
        if (out_overdue_count) *out_overdue_count = overdue.size();
        for (size_t idx : overdue) order.push_back(cands[idx].index);

        std::stable_sort(fresh.begin(), fresh.end(), [&](size_t ia, size_t ib) {
            return srpt_before(cands[ia], cands[ib], cfg);
        });

        if (!lcp_fn || fresh.size() <= 2) {
            for (size_t idx : fresh) order.push_back(cands[idx].index);
            return order;
        }

        // Prefix-aware SRPT: pick shortest-delta seed, then pull shared-LCP peers ONLY if their
        // remaining delta stays within the same work class: delta <= max(2 * seed_delta, seed_delta + 512).
        std::vector<uint8_t> used(fresh.size(), 0u);
        size_t emitted = 0;
        size_t last_local = 0;
        bool has_last = false;
        while (emitted < fresh.size()) {
            size_t pick = fresh.size();
            if (has_last) {
                const auto& prev_c = cands[fresh[last_local]];
                const int prev_d = prev_c.remaining_delta();
                const int tier_cap = std::max(prev_d * 2, prev_d + 512);
                int best_lcp = -1;
                for (size_t k = 0; k < fresh.size(); ++k) {
                    if (used[k]) continue;
                    const auto& ck = cands[fresh[k]];
                    if (ck.remaining_delta() > tier_cap) continue;
                    const int l = lcp_fn(prev_c.index, ck.index);
                    if (l < lcp_min_tokens) continue;
                    if (pick == fresh.size() || l > best_lcp ||
                        (l == best_lcp && srpt_before(ck, cands[fresh[pick]], cfg))) {
                        pick = k;
                        best_lcp = l;
                    }
                }
            }
            if (pick == fresh.size()) {
                for (size_t k = 0; k < fresh.size(); ++k) {
                    if (!used[k]) {
                        pick = k;
                        break;
                    }
                }
            }
            used[pick] = 1u;
            order.push_back(cands[fresh[pick]].index);
            last_local = pick;
            has_last = true;
            ++emitted;
        }
        return order;
    }

    // Eligibility predicate for bypassing an in-flight chunked `active_prefill` into batched decode-prefill.
    static constexpr bool is_hol_bypass_eligible(const PrefillCandidate& c,
                                                 const PrefillSrptConfig& cfg) noexcept {
        if (cfg.bypass_max_delta <= 0) return false;
        if (c.cancelled || c.has_prompt_logprobs || c.has_vl_spans) return false;
        if (!c.fits_seq_cap || !c.admission_ok) return false;
        if (c.prompt_len <= 0) return false;
        const int delta = c.remaining_delta();
        if (delta <= 0 || delta > cfg.bypass_max_delta) return false;
        return c.has_valid_cache_hit || (c.prompt_len <= cfg.bypass_max_delta);
    }

    // Select bounded short-delta requests from `pending` that can safely bypass an in-flight `active_prefill`
    // without starving `active_prefill` or starving aged requests blocked by KV/host pressure.
    static HolBypassPlan select_hol_bypasses(const std::vector<PrefillCandidate>& pending,
                                             const PrefillSrptConfig& cfg,
                                             int avail_slots,
                                             int bypasses_since_active_slice,
                                             bool active_prefill_overdue = false,
                                             bool aged_blocked_by_resources = false) {
        HolBypassPlan plan;
        if (cfg.bypass_max_delta <= 0 || avail_slots <= 0) return plan;
        if (active_prefill_overdue) {
            plan.blocked_by_active_overdue = true;
            return plan;
        }
        if (aged_blocked_by_resources) {
            plan.blocked_by_aged_pressure = true;
            return plan;
        }
        const int quota_rem = (cfg.max_bypasses_per_long > 0)
                                  ? std::max(0, cfg.max_bypasses_per_long - bypasses_since_active_slice)
                                  : avail_slots;
        if (quota_rem <= 0) {
            plan.blocked_by_quota = true;
            return plan;
        }

        std::vector<size_t> elig;
        elig.reserve(pending.size());
        for (size_t i = 0; i < pending.size(); ++i) {
            if (is_hol_bypass_eligible(pending[i], cfg)) elig.push_back(i);
        }
        std::stable_sort(elig.begin(), elig.end(), [&](size_t ia, size_t ib) {
            return srpt_before(pending[ia], pending[ib], cfg);
        });
        const size_t take = std::min<size_t>(elig.size(), size_t(std::min(avail_slots, quota_rem)));
        plan.selected_indices.reserve(take);
        for (size_t k = 0; k < take; ++k) {
            plan.selected_indices.push_back(pending[elig[k]].index);
        }
        return plan;
    }

    // Increment `passed_over_count` for any remaining waiting candidate whose `enqueue_seq` is strictly older
    // than at least one admitted candidate in the current scheduling wave (guarantees bounded skips).
    static void record_passed_over(std::vector<int>& passed_over_counts,
                                   const std::vector<uint64_t>& enqueue_seqs,
                                   const std::vector<uint8_t>& admitted_mask) noexcept {
        const size_t n = std::min({passed_over_counts.size(), enqueue_seqs.size(), admitted_mask.size()});
        uint64_t max_admitted_seq = 0;
        bool any_admitted = false;
        for (size_t i = 0; i < n; ++i) {
            if (admitted_mask[i]) {
                if (!any_admitted || enqueue_seqs[i] > max_admitted_seq) {
                    max_admitted_seq = enqueue_seqs[i];
                    any_admitted = true;
                }
            }
        }
        if (!any_admitted) return;
        for (size_t i = 0; i < n; ++i) {
            if (!admitted_mask[i] && enqueue_seqs[i] < max_admitted_seq) {
                ++passed_over_counts[i];
            }
        }
    }
};

}  // namespace g2m
