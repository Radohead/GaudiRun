// SPDX-License-Identifier: Apache-2.0
// Pure Layer-2 Length-Aware DP rank placement & anti-starvation policy (E7a).
// Zero model-specific or SynapseAI dependencies so CPU L0 / Sanitizer CI exhaustively verifies it.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace g2m {

struct DpRankLoadSnapshot {
    int active_slots = 0;
    int slots_per_rank = 1;
    int64_t kv_tokens = 0;
    int64_t watermark = 0;
    int pages_free = std::numeric_limits<int>::max() / 2;
    uint64_t host_priv_used = 0;
    uint64_t host_priv_budget = 0;
    int64_t oldest_wait_ms = 0;
    int64_t longest_ctx_toks = 0;
};

enum class DpPickReason : uint8_t {
    Legacy = 0,
    NoCandidate = 1,
    LengthShortGrouped = 2,
    LengthLongIsolated = 3,
    LengthBalancedFallback = 4,
    AntiStarvationOverride = 5,
};

struct DpPickStats {
    uint64_t legacy_calls = 0;
    uint64_t la_short_grouped = 0;
    uint64_t la_long_isolated = 0;
    uint64_t la_balanced_fallback = 0;
    uint64_t la_balance_override = 0;
};

struct DpPickConfig {
    bool enabled = false;
    int64_t short_ctx_thresh = 8192;    // Prompts <= 8K prefer ranks with shorter max context.
    int64_t long_ctx_thresh = 32768;    // Prompts >= 32K prefer already-long or emptiest ranks.
    int max_slot_imbalance = 2;         // Anti-starvation / anti-skew cap above min active_slots.
    int64_t starvation_wait_ms = 15000; // Wait >= 15s bypasses bucket affinity to prevent starving.
};

struct DpPickResult {
    int rank = -1;
    DpPickReason reason = DpPickReason::NoCandidate;
    int fit = 0;
    int over_watermark = 0;
};

// Pure deterministic rank selector:
//   - When cfg.enabled == false: preserves exact legacy tuple
//     (fit desc, over_watermark asc, active_slots asc, kv_tokens asc, rr order).
//   - When cfg.enabled == true:
//       1) Strictly prioritizes fit (pages & host budget) and !over_watermark.
//       2) Never allows a non-empty rank to exceed (min_fit_slots + max_slot_imbalance).
//       3) For wait_ms >= starvation_wait_ms, falls back directly to least-loaded feasible rank.
//       4) Otherwise groups short prompts (<= short_ctx_thresh) away from long-ctx ranks
//          and isolates long prompts (>= long_ctx_thresh) onto existing long or idle ranks
//          to minimize mixed short+1M indexer stalls within the same DP replica.
inline DpPickResult pick_length_aware_dp_rank(
    const DpRankLoadSnapshot* ranks,
    int n_ranks,
    int64_t incoming_toks,
    int need_pages,
    uint64_t req_host_bytes,
    const DpPickConfig& cfg,
    int rr_cursor,
    int64_t waited_ms = 0,
    DpPickStats* stats = nullptr) noexcept {
    DpPickResult out{};
    if (!ranks || n_ranks <= 0) return out;
    const int start = ((rr_cursor % n_ranks) + n_ranks) % n_ranks;
    const bool use_la = cfg.enabled && n_ranks > 1;

    auto eval_fit = [&](const DpRankLoadSnapshot& rk) -> int {
        const bool pg_ok = (rk.pages_free >= need_pages);
        const bool h_ok = (rk.host_priv_budget == 0) ||
                          (rk.host_priv_used + req_host_bytes <= rk.host_priv_budget);
        return (pg_ok && h_ok) ? 1 : 0;
    };
    auto eval_over = [&](const DpRankLoadSnapshot& rk) -> int {
        return (rk.watermark > 0 && (rk.kv_tokens + incoming_toks) > rk.watermark) ? 1 : 0;
    };

    // Legacy path or single rank: exact (fit desc, over asc, load asc, kv asc).
    if (!use_la) {
        int best_r = -1;
        int best_fit = -1;
        int best_over = 2;
        int best_load = std::numeric_limits<int>::max();
        int64_t best_kv = std::numeric_limits<int64_t>::max();
        for (int off = 0; off < n_ranks; ++off) {
            const int rr = (start + off) % n_ranks;
            const auto& rk = ranks[rr];
            if (rk.active_slots >= rk.slots_per_rank) continue;
            const int fit = eval_fit(rk);
            const int over = eval_over(rk);
            const bool better = (best_r < 0) ||
                                (fit > best_fit) ||
                                (fit == best_fit && over < best_over) ||
                                (fit == best_fit && over == best_over && rk.active_slots < best_load) ||
                                (fit == best_fit && over == best_over && rk.active_slots == best_load &&
                                 rk.kv_tokens < best_kv);
            if (better) {
                best_r = rr;
                best_fit = fit;
                best_over = over;
                best_load = rk.active_slots;
                best_kv = rk.kv_tokens;
            }
        }
        if (best_r >= 0) {
            out = {best_r, DpPickReason::Legacy, best_fit, best_over};
            if (stats) ++stats->legacy_calls;
        }
        return out;
    }

    // Pass 1: find best (fit, !over) tier and minimum active_slots inside that tier.
    int top_fit = -1;
    int top_over = 2;
    int min_slots_in_tier = std::numeric_limits<int>::max();
    for (int off = 0; off < n_ranks; ++off) {
        const int rr = (start + off) % n_ranks;
        const auto& rk = ranks[rr];
        if (rk.active_slots >= rk.slots_per_rank) continue;
        const int fit = eval_fit(rk);
        const int over = eval_over(rk);
        if (fit > top_fit || (fit == top_fit && over < top_over)) {
            top_fit = fit;
            top_over = over;
            min_slots_in_tier = rk.active_slots;
        } else if (fit == top_fit && over == top_over) {
            min_slots_in_tier = std::min(min_slots_in_tier, rk.active_slots);
        }
    }
    if (top_fit < 0) return out;

    const int max_imbal = std::max(0, cfg.max_slot_imbalance);
    const bool starved = (cfg.starvation_wait_ms > 0 && waited_ms >= cfg.starvation_wait_ms);
    const bool is_short = (incoming_toks <= cfg.short_ctx_thresh);
    const bool is_long = (incoming_toks >= cfg.long_ctx_thresh);

    auto pick_least_loaded = [&](int slot_cap, DpPickReason reason) -> DpPickResult {
        int best_r = -1;
        int best_load = std::numeric_limits<int>::max();
        int64_t best_kv = std::numeric_limits<int64_t>::max();
        for (int off = 0; off < n_ranks; ++off) {
            const int rr = (start + off) % n_ranks;
            const auto& rk = ranks[rr];
            if (rk.active_slots >= rk.slots_per_rank) continue;
            if (eval_fit(rk) != top_fit || eval_over(rk) != top_over) continue;
            if (rk.active_slots > slot_cap) continue;
            if (best_r < 0 || rk.active_slots < best_load ||
                (rk.active_slots == best_load && rk.kv_tokens < best_kv)) {
                best_r = rr;
                best_load = rk.active_slots;
                best_kv = rk.kv_tokens;
            }
        }
        return {best_r, reason, top_fit, top_over};
    };

    if (starved) {
        if (stats) ++stats->la_balance_override;
        return pick_least_loaded(std::numeric_limits<int>::max(), DpPickReason::AntiStarvationOverride);
    }

    // Pass 2: length-aware placement strictly bounded by min_slots_in_tier + max_imbal.
    const int cap_slots = min_slots_in_tier + max_imbal;
    int best_r = -1;
    int best_aff = 10;  // lower is better: 0=ideal bucket match, 1=neutral/idle, 2=mixed penalty
    int64_t best_kv = std::numeric_limits<int64_t>::max();
    int best_load = std::numeric_limits<int>::max();
    for (int off = 0; off < n_ranks; ++off) {
        const int rr = (start + off) % n_ranks;
        const auto& rk = ranks[rr];
        if (rk.active_slots >= rk.slots_per_rank) continue;
        if (eval_fit(rk) != top_fit || eval_over(rk) != top_over) continue;
        if (rk.active_slots > cap_slots) continue;

        int aff = 1;
        if (is_short) {
            if (rk.active_slots == 0) aff = 0;
            else if (rk.longest_ctx_toks <= cfg.short_ctx_thresh) aff = 0;
            else if (rk.longest_ctx_toks < cfg.long_ctx_thresh) aff = 1;
            else aff = 2;  // avoid putting short prompts on a rank carrying >=32K long contexts
        } else if (is_long) {
            if (rk.active_slots == 0) aff = 0;
            else if (rk.longest_ctx_toks >= cfg.long_ctx_thresh) aff = 0;
            else aff = 2;  // avoid polluting short-only decode ranks
        }
        const int64_t proj_kv = rk.kv_tokens + incoming_toks;
        const bool better = (best_r < 0) ||
                            (aff < best_aff) ||
                            (aff == best_aff && proj_kv < best_kv) ||
                            (aff == best_aff && proj_kv == best_kv && rk.active_slots < best_load);
        if (better) {
            best_r = rr;
            best_aff = aff;
            best_kv = proj_kv;
            best_load = rk.active_slots;
        }
    }

    if (best_r < 0) {
        if (stats) ++stats->la_balance_override;
        return pick_least_loaded(std::numeric_limits<int>::max(), DpPickReason::AntiStarvationOverride);
    }

    // Check if an affinity match beat a strictly emptier rank (informative telemetry counter).
    if (ranks[best_r].active_slots > min_slots_in_tier && stats) {
        ++stats->la_balance_override;
    }

    if (is_short && best_aff == 0) {
        if (stats) ++stats->la_short_grouped;
        return {best_r, DpPickReason::LengthShortGrouped, top_fit, top_over};
    }
    if (is_long && best_aff == 0) {
        if (stats) ++stats->la_long_isolated;
        return {best_r, DpPickReason::LengthLongIsolated, top_fit, top_over};
    }
    if (stats) ++stats->la_balanced_fallback;
    return {best_r, DpPickReason::LengthBalancedFallback, top_fit, top_over};
}

}  // namespace g2m
