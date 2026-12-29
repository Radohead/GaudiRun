// SPDX-License-Identifier: Apache-2.0
// Lane B-4C-AGENT pure-CPU control laws and prototypes (zero device/runtime deps, zero G2M_* env literals):
//   1. Per-DP-group lookahead-aware IDLE-AUDIT KV frame conservation policy (fixes mask=0x10 drift & multi-DP masking).
//   2. S0 interactive 4-card Agent dynamic chunk-active-slice control law (1024..2048, active >= 4 -> 1024).
//   3. S4 zero-coupling Suffix Automaton (SAM) prompt-lookup prototype + thread-safe SharedRepoPromptLookup.
#pragma once

#include "g2m/kv_pages.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <span>
#include <utility>
#include <vector>

namespace g2m::agent_4c {

// ============================================================================
// 1. IDLE-AUDIT Per-DP-Group Lookahead-Aware Conservation Policy
// ============================================================================
// Engine ensure_idx_mapped(slot, exact_tokens, lookahead) proactively maps physical idx_k
// frames up to `exact_tokens + KvGeometry::kLookaheadRows (512)`. Speculative verify (<= 12)
// and lazy-park resume overcommit (<= 6) + decode write pos (+1) add <= 24 tokens on top.
// Shrinking logical reservation via KvReserve(slot, committed_len) updates logical
// reserved_per_slot_ without unmapping already-allocated lookahead frames, causing
// 1..4 physical frames of legitimate lookahead slack whenever committed_len falls inside
// [8192*k - margin, 8192*k). Outside that narrow boundary (~93.5% of lengths), upper == logical
// (0 slack), and ANY leak on ANY rank (including peer DP ranks or 0-parked groups) fails closed.

inline constexpr int kAuditMaxWorldRanks = 16;
inline constexpr int kAuditMaxDpGroups = 16;
inline constexpr int kParkedSpecMarginToks = 24;  // >= kVerifyMax(12) + kMaxSpecOvercommit(6) + 1 + align
inline constexpr int kParkedLookaheadMarginToks = KvGeometry::kLookaheadRows + kParkedSpecMarginToks;  // 536

[[nodiscard]] inline constexpr int parked_slot_idx_logical_pages(int committed_len) noexcept {
    return (committed_len > 0) ? KvGeometry::pages_for_tokens(committed_len) : 0;
}

[[nodiscard]] inline constexpr int parked_slot_idx_upper_pages(int committed_len,
                                                               int pages_reserved_hint = 0) noexcept {
    if (committed_len <= 0) return (pages_reserved_hint > 0) ? pages_reserved_hint : 0;
    const int upper = KvGeometry::pages_for_tokens(committed_len + kParkedLookaheadMarginToks);
    return (pages_reserved_hint > upper) ? pages_reserved_hint : upper;
}

struct IdleIdxRankAuditInput {
    int sched_world = 1;  // number of DP scheduler groups (1 for 4c TP4xEP4, 2 for 8c DP2xTP4, 8 for 8c DP8xEP8)
    int world_size = 1;   // total physical ranks
    int tp_size = 1;      // ranks per DP group
    int rank_used_frames[kAuditMaxWorldRanks]{};
    bool rank_valid[kAuditMaxWorldRanks]{};
    // Optional per-peer-rank solo-region frame allowance:
    // - peer_solo_allowance_frames: exact live rank-0 solo_frames for DP group 0 peers (wr > 0 && rr == 0).
    // - peer_dp_solo_allowance_frames: non-zero ONLY on multi-DP topologies where SoloRegion is enabled
    //   (host_kv_offload && R_dec < 16384), applied solely to peer DP groups (rr > 0) with pcnt > 0 because
    //   peer telemetry reports total - free = used_idx + solo + stage without a separate solo field.
    int peer_solo_allowance_frames = 0;
    int peer_dp_solo_allowance_frames = 0;
    int group_parked_cnt[kAuditMaxDpGroups]{};
    int group_parked_logical_pages[kAuditMaxDpGroups]{};
    int group_parked_upper_pages[kAuditMaxDpGroups]{};
};

struct IdleIdxAuditDecision {
    bool ok = true;
    int audit_used_frames = 0;       // fed to AdmissionGuard::SchedulerIdleAuditInput::kv_pool_used_frames
    int audit_expected_frames = 0;   // fed to AdmissionGuard::SchedulerIdleAuditInput::kv_pool_parked_frames
    int lookahead_slack_frames = 0;  // max over checked ranks of max(0, used - logical) when ok
    int worst_rank = -1;
    int worst_group = -1;
    int worst_used_frames = 0;
    int worst_logical_pages = 0;
    int worst_upper_pages = 0;
};

[[nodiscard]] inline constexpr IdleIdxAuditDecision evaluate_idle_idx_conservation(
    const IdleIdxRankAuditInput& in) noexcept {
    IdleIdxAuditDecision dec{};
    const int sw = (in.sched_world > 0)
                       ? ((in.sched_world <= kAuditMaxDpGroups) ? in.sched_world : kAuditMaxDpGroups)
                       : 1;
    const int ws = (in.world_size > 0)
                       ? ((in.world_size <= kAuditMaxWorldRanks) ? in.world_size : kAuditMaxWorldRanks)
                       : 1;
    const int tp = (in.tp_size > 0) ? in.tp_size : 1;
    const int peer_solo = (in.peer_solo_allowance_frames > 0) ? in.peer_solo_allowance_frames : 0;
    const int peer_dp_solo = (in.peer_dp_solo_allowance_frames > 0) ? in.peer_dp_solo_allowance_frames : 0;

    int first_valid_used = 0;
    bool have_valid = false;
    int max_slack = 0;
    int worst_excess = -1;

    for (int wr = 0; wr < ws; ++wr) {
        if (!in.rank_valid[wr]) continue;
        const int rr = (wr / tp < sw) ? (wr / tp) : (sw - 1);
        const int used = in.rank_used_frames[wr];
        const int pcnt = (in.group_parked_cnt[rr] > 0) ? in.group_parked_cnt[rr] : 0;
        const int logical = (pcnt > 0 && in.group_parked_logical_pages[rr] > 0)
                                ? in.group_parked_logical_pages[rr]
                                : 0;
        const int base_upper = (pcnt > 0)
                                   ? ((in.group_parked_upper_pages[rr] > logical)
                                          ? in.group_parked_upper_pages[rr]
                                          : logical)
                                   : 0;
        // Peer ranks (wr > 0) in DP group 0 mirror rank 0's live solo_frames (0 whenever no solo is active);
        // peer DP groups (rr > 0) only receive peer_dp_solo_allowance_frames when SoloRegion is structurally
        // enabled (host_kv_offload && R_dec < 16384) and the group has >= 1 parked slot. When pcnt == 0,
        // upper is strictly 0 on every rank so leaked solo or idx frames always fail closed.
        const int solo_allow = (pcnt > 0 && wr > 0) ? ((rr == 0) ? peer_solo : peer_dp_solo) : 0;
        const int upper = base_upper + solo_allow;

        if (!have_valid) {
            first_valid_used = used;
            have_valid = true;
        }

        bool rank_ok = true;
        int excess = 0;
        if (used < 0) {
            rank_ok = false;
            excess = -used + 1;
        } else if (pcnt == 0) {
            if (used != 0) {
                rank_ok = false;
                excess = used;
            }
        } else {
            if (used > upper) {
                rank_ok = false;
                excess = used - upper;
            }
        }

        if (!rank_ok) {
            dec.ok = false;
            if (excess > worst_excess) {
                worst_excess = excess;
                dec.worst_rank = wr;
                dec.worst_group = rr;
                dec.worst_used_frames = used;
                dec.worst_logical_pages = logical;
                dec.worst_upper_pages = upper;
            }
        } else if (pcnt > 0 && used > logical) {
            const int slack = used - logical;
            if (slack > max_slack) max_slack = slack;
        }
    }

    if (dec.ok) {
        dec.audit_used_frames = have_valid ? first_valid_used : 0;
        dec.audit_expected_frames = dec.audit_used_frames;
        dec.lookahead_slack_frames = max_slack;
    } else {
        dec.audit_used_frames = dec.worst_used_frames;
        dec.audit_expected_frames = dec.worst_upper_pages;
        // Guarantee inequality for AdmissionGuard::audit_idle_conservation even if worst_used_frames < 0.
        if (dec.audit_used_frames == dec.audit_expected_frames) {
            dec.audit_expected_frames = (dec.audit_used_frames == 0) ? 1 : 0;
        }
        dec.lookahead_slack_frames = 0;
    }
    return dec;
}

// ============================================================================
// 2. S0 Interactive 4-Card Agent Chunk-Active-Slice Pure Control Law
// ============================================================================
// Grounded in live 4c Agent workload profile (p50=103.9K, p95=230.1K, >512K=0%,
// prefix cache hit=88.1%, <=C8=88.7%, pf_stolen=16.9%).
// Precedence:
//   1) Chunking disabled (chunk_slice_toks <= 0 || requested_active_slice <= 0) -> passthrough
//   2) Explicit user override (CLI --chunk-active-slice-toks > 0 or env explicit) -> verbatim passthrough
//   3) Throughput profile -> existing throughput behavior (passthrough, target_pause_ms=0)
//   4) Non-4c-TP4 topology -> existing behavior preserved verbatim
//   5) 4c TP4xEP4 interactive (auto) -> dynamic [1024, 2048] 256-aligned ladder,
//      strictly pressed to 1024 when active_decode >= 4, hard policy floor >= 1024,
//      preserving Gate-9 128-token YOCO tail anti-stall split.

inline constexpr int kSliceQuantum = 256;
inline constexpr int kFloorActiveSliceToks = 1024;
inline constexpr int kMidActiveSliceToks = 1536;
inline constexpr int kMaxActiveSliceToks = 2048;
inline constexpr int kActiveDecodePressThreshold = 4;  // active >= 4 -> strictly 1024
inline constexpr int kInteractivePauseMs4c = 90;
inline constexpr int kInteractivePauseMs8c = 120;

[[nodiscard]] inline constexpr int round_down_quantum(int toks, int quantum = kSliceQuantum) noexcept {
    if (toks <= 0 || quantum <= 0) return 0;
    return (toks / quantum) * quantum;
}

[[nodiscard]] inline constexpr bool topology_allows_agent_4c_dynamic(bool tp4,
                                                                     bool single_dp,
                                                                     int world_size) noexcept {
    return tp4 && single_dp && world_size == 4;
}

struct ActiveSlicePolicyInput {
    bool explicit_override = false;      // CLI --chunk-active-slice-toks > 0 || env explicit
    bool throughput_profile = false;     // --profile throughput
    int requested_active_slice = 0;      // resolved static chunk_active_slice_toks (0 = off)
    int chunk_slice_toks = 0;            // macro chunk_slice_toks (0 = chunking off)
    int active_decode = 0;               // live active decoding requests
    int pending_prefill = 0;             // queued + active prefill requests
    int cur_share_pct = 50;              // adaptive prefill share [0..95]
    int slice_hint_toks = 0;             // optional scheduler hint (e.g. 1024 from share controller)
    bool single_dp = false;
    bool tp4 = false;
    int world_size = 1;
};

struct ActiveSlicePolicyDecision {
    int active_slice_toks = 0;   // effective slice when active_decode > 0
    bool user_pinned = false;    // pass to PdCoexistenceController::Input::user_pinned_slice
    bool dynamic_engaged = false;
    int target_pause_ms = 0;
    bool yoco_tail_split = false;
};

[[nodiscard]] inline constexpr int interactive_agent_4c_slice_toks(int active_decode,
                                                                   int pending_prefill,
                                                                   int cur_share_pct,
                                                                   int slice_hint_toks,
                                                                   int chunk_slice_toks) noexcept {
    int cap = kMaxActiveSliceToks;
    if (chunk_slice_toks > 0 && chunk_slice_toks < cap) {
        cap = round_down_quantum(chunk_slice_toks);
        if (cap < kFloorActiveSliceToks) cap = kFloorActiveSliceToks;
    }

    // Treat cur_share_pct <= 0 (share pacing disabled) as neutral 50%, never as backpressure throttling.
    const int eff_share = (cur_share_pct > 0) ? cur_share_pct : 50;

    int slice = kMaxActiveSliceToks;
    if (active_decode >= kActiveDecodePressThreshold) {
        // Hard Agent coexistence rule: active >= 4 always presses prefill slice to 1024 floor.
        slice = kFloorActiveSliceToks;
    } else if (active_decode >= 2) {
        if (eff_share < 50) {
            slice = kFloorActiveSliceToks;
        } else if (pending_prefill >= 2) {
            slice = kMaxActiveSliceToks;
        } else {
            slice = kMidActiveSliceToks;
        }
    } else {
        // active_decode == 0 or 1
        slice = (eff_share <= 35) ? kMidActiveSliceToks : kMaxActiveSliceToks;
    }

    // Note: AdaptivePrefillShareController::slice_hint (1024) is an advisory backlog-lift floor from legacy
    // 512-tok defaults, NOT a downward throttle cap — never let it crush 1536/2048 backlog drain down to 1024.
    (void)slice_hint_toks;
    if (slice > cap) slice = cap;
    if (slice < kFloorActiveSliceToks) slice = kFloorActiveSliceToks;
    slice = round_down_quantum(slice);
    if (slice < kFloorActiveSliceToks) slice = kFloorActiveSliceToks;
    return slice;
}

[[nodiscard]] inline constexpr ActiveSlicePolicyDecision decide_active_slice(
    const ActiveSlicePolicyInput& in) noexcept {
    ActiveSlicePolicyDecision out{};
    // 1. Chunking disabled or active_slice unset passthrough (preserve legacy pause feedback when chunk_slice > 0)
    if (in.chunk_slice_toks <= 0 || in.requested_active_slice <= 0) {
        const int base_s = (in.requested_active_slice > 0) ? in.requested_active_slice : 4096;
        out.active_slice_toks = in.requested_active_slice;
        out.user_pinned = in.explicit_override;
        out.dynamic_engaged = false;
        out.target_pause_ms =
            (in.throughput_profile || in.chunk_slice_toks <= 0)
                ? 0
                : ((base_s >= kFloorActiveSliceToks)
                       ? (in.single_dp ? kInteractivePauseMs4c : kInteractivePauseMs8c)
                       : 0);
        out.yoco_tail_split = false;
        return out;
    }
    // 2. User explicit override strictly wins verbatim (never clamped or altered)
    if (in.explicit_override) {
        out.active_slice_toks = in.requested_active_slice;
        out.user_pinned = true;
        out.dynamic_engaged = false;
        out.target_pause_ms = in.throughput_profile
                                  ? 0
                                  : ((in.requested_active_slice >= kFloorActiveSliceToks)
                                         ? (in.single_dp ? kInteractivePauseMs4c : kInteractivePauseMs8c)
                                         : 0);
        out.yoco_tail_split = (in.requested_active_slice <= 512);
        return out;
    }
    // 3. Throughput profile keeps full throughput semantics untouched
    if (in.throughput_profile) {
        out.active_slice_toks = in.requested_active_slice;
        out.user_pinned = false;
        out.dynamic_engaged = false;
        out.target_pause_ms = 0;
        out.yoco_tail_split = false;
        return out;
    }
    // 4. Non-4c-TP4 topologies keep exact existing behavior
    if (!topology_allows_agent_4c_dynamic(in.tp4, in.single_dp, in.world_size)) {
        out.active_slice_toks = in.requested_active_slice;
        out.user_pinned = false;
        out.dynamic_engaged = false;
        out.target_pause_ms = (in.requested_active_slice >= kFloorActiveSliceToks)
                                  ? (in.single_dp ? kInteractivePauseMs4c : kInteractivePauseMs8c)
                                  : 0;
        out.yoco_tail_split = (in.requested_active_slice <= 512);
        return out;
    }
    // 5. 4c TP4xEP4 interactive Agent dynamic band [1024, 2048]
    out.active_slice_toks = interactive_agent_4c_slice_toks(
        in.active_decode, in.pending_prefill, in.cur_share_pct,
        in.slice_hint_toks, in.chunk_slice_toks);
    out.user_pinned = false;
    out.dynamic_engaged = true;
    out.target_pause_ms = kInteractivePauseMs4c;
    out.yoco_tail_split = true;  // preserve Gate-9 128-token YOCO tail anti-stall split
    return out;
}

[[nodiscard]] inline constexpr int active_chunk_entry_threshold(const ActiveSlicePolicyInput& in) noexcept {
    if (in.chunk_slice_toks <= 0 || in.active_decode <= 0 || in.throughput_profile ||
        !topology_allows_agent_4c_dynamic(in.tp4, in.single_dp, in.world_size)) {
        return in.chunk_slice_toks;
    }
    const auto d = decide_active_slice(in);
    return (d.active_slice_toks > 0 && d.active_slice_toks < in.chunk_slice_toks)
               ? d.active_slice_toks
               : in.chunk_slice_toks;
}

// ============================================================================
// 3. S4 Pure-CPU Suffix Automaton (SAM) Repo `prompt_lookup` Prototype
// ============================================================================
// Zero coupling to model engines or runtime headers; drop-in compatible with
// PromptLookupCandidate semantics (match_len, avail, match_pos, draft_len, draft[11]).
// - O(1) transition lookup & insertion across ALL states (including high-degree
//   root / newline / indentation states in large code repositories) via a flat
//   split open-addressed hash table paired with an intrusive edge pool for O(deg) cloning.
// - Dual occurrence tracking (last_endpos, prev_endpos) per state so live generation
//   tail self-matches cleanly fall back to the most recent prior occurrence with continuation.
// - O(1) amortized online append with bounded sliding-window compaction, O(N) exact
//   recency finalization for immutable repo snapshots, and thread-safe SharedRepoPromptLookup.

struct SuffixLookupCandidate {
    static constexpr int kMaxDraftK = 11;
    int match_len = 0;
    int avail = 0;
    int match_pos = -1;  // start position of the matched prefix in the indexed token buffer
    int draft_len = 0;
    std::array<int32_t, kMaxDraftK> draft{};
};

class SamPromptLookup {
public:
    static constexpr int kMaxDraftK = SuffixLookupCandidate::kMaxDraftK;
    static constexpr int kDefaultMaxTokens = 524288;  // 512K parity cap
    static constexpr int kHardMaxTokens = 2000000;
    static constexpr int kRecencyPropHops = 16;
    static constexpr int kOnlineRecencyMaxLen = 32;  // 100% exact O(1)-amortized online recency for all suffixes <= 32

    explicit SamPromptLookup(int max_tokens = kDefaultMaxTokens) noexcept
        : max_tokens_(std::clamp(max_tokens, 64, kHardMaxTokens)) {
        reset_empty();
    }

    void clear() {
        std::vector<int32_t>().swap(tokens_);
        std::vector<State>().swap(states_);
        std::vector<Edge>().swap(edges_);
        std::vector<uint64_t>().swap(trans_keys_);
        std::vector<int32_t>().swap(trans_edge_idx_);
        trans_count_ = 0;
        last_state_ = 0;
        short_state_ = 0;
        short_len_ = 0;
        recency_finalized_ = true;
        reset_empty();
    }

    void init(std::span<const int32_t> toks) {
        clear();
        if (toks.empty()) return;
        const size_t keep = std::min(toks.size(), size_t(max_tokens_));
        const size_t start = toks.size() - keep;
        const std::span<const int32_t> view = toks.subspan(start, keep);
        reserve_for(view.size());
        for (int32_t tok : view) {
            extend_one(tok, /*propagate_online=*/false);
        }
        finalize_recency();
        sync_short_cursor();
    }

    void append(std::span<const int32_t> delta) {
        if (delta.empty()) return;
        for (int32_t tok : delta) {
            append_one(tok);
        }
    }

    void append_one(int32_t tok) {
        if (int(tokens_.size()) >= max_tokens_) {
            compact_window();
        }
        extend_one(tok, /*propagate_online=*/true);
    }

    // Exact O(N) counting-sort topological pass propagating the top-2 most-recent
    // end positions (last_endpos, prev_endpos) down every suffix link.
    void finalize_recency() {
        const size_t n_states = states_.size();
        if (n_states <= 1u) {
            recency_finalized_ = true;
            return;
        }
        const int max_len = int(tokens_.size());
        std::vector<int32_t> cnt(size_t(max_len) + 1u, 0);
        for (const auto& st : states_) {
            const int l = std::clamp(st.len, 0, max_len);
            ++cnt[size_t(l)];
        }
        for (int l = 1; l <= max_len; ++l) {
            cnt[size_t(l)] += cnt[size_t(l - 1)];
        }
        std::vector<int32_t> order(n_states, 0);
        for (int i = int(n_states) - 1; i >= 0; --i) {
            const int l = std::clamp(states_[size_t(i)].len, 0, max_len);
            order[size_t(--cnt[size_t(l)])] = i;
        }
        for (int idx = int(n_states) - 1; idx >= 1; --idx) {
            const int u = order[size_t(idx)];
            const int p = states_[size_t(u)].link;
            if (p >= 0) {
                record_endpos(states_[size_t(p)], states_[size_t(u)].last_endpos);
                record_endpos(states_[size_t(p)], states_[size_t(u)].prev_endpos);
            }
        }
        recency_finalized_ = true;
    }

    // Match the longest suffix(es) of `tail` present in this SAM and extract up to `max_k`
    // continuation tokens. `exclude_end_ge`: if >= 0, ignore occurrences whose endpos >= exclude_end_ge
    // (pass `int(size()) - 1` when querying a session against its own live tail to prevent self-match).
    int try_match(std::span<const int32_t> tail,
                  int min_match,
                  int max_k,
                  SuffixLookupCandidate* out,
                  int max_cands,
                  int exclude_end_ge = -1) const noexcept {
        if (tail.empty() || tokens_.empty() || !out || max_cands <= 0 || states_.size() <= 1u) {
            return 0;
        }
        const int eff_min = (min_match > 0) ? min_match : 1;
        const int eff_k = std::clamp(max_k, 1, kMaxDraftK);
        const int n_toks = int(tokens_.size());

        int v = 0;
        int cur_len = 0;
        for (int32_t tok : tail) {
            while (v > 0 && find_trans_edge(v, tok) < 0) {
                v = states_[size_t(v)].link;
                cur_len = states_[size_t(v)].len;
            }
            const int e = find_trans_edge(v, tok);
            if (e >= 0) {
                v = edges_[size_t(e)].to;
                ++cur_len;
            } else {
                v = 0;
                cur_len = 0;
            }
        }

        int n_out = 0;
        int u = v;
        int mlen = cur_len;
        while (u > 0 && mlen >= eff_min && n_out < max_cands) {
            const auto& st = states_[size_t(u)];
            const int32_t eps[2] = {st.last_endpos, st.prev_endpos};
            for (int i = 0; i < 2 && n_out < max_cands; ++i) {
                const int32_t ep = eps[i];
                if (ep < 0 || ep + 1 >= n_toks) continue;
                if (exclude_end_ge >= 0 && ep >= exclude_end_ge) continue;
                if (ep < mlen - 1) continue;
                const int avail = n_toks - 1 - ep;
                const int dlen = std::min(eff_k, avail);
                if (dlen <= 0) continue;

                SuffixLookupCandidate cand{};
                cand.match_len = mlen;
                cand.avail = avail;
                cand.match_pos = ep - mlen + 1;
                cand.draft_len = dlen;
                for (int k = 0; k < dlen; ++k) {
                    cand.draft[size_t(k)] = tokens_[size_t(ep + 1 + k)];
                }

                bool dup = false;
                for (int j = 0; j < n_out; ++j) {
                    if (out[j].draft_len == cand.draft_len) {
                        bool same = true;
                        for (int k = 0; k < cand.draft_len; ++k) {
                            if (out[j].draft[size_t(k)] != cand.draft[size_t(k)]) {
                                same = false;
                                break;
                            }
                        }
                        if (same) {
                            dup = true;
                            break;
                        }
                    }
                }
                if (!dup) {
                    out[n_out++] = cand;
                }
            }
            u = st.link;
            if (u > 0) {
                mlen = std::min(mlen, states_[size_t(u)].len);
            }
        }
        return n_out;
    }

    size_t size() const noexcept { return tokens_.size(); }
    int max_tokens() const noexcept { return max_tokens_; }
    size_t state_count() const noexcept { return states_.size(); }
    size_t edge_count() const noexcept { return edges_.size(); }
    uint64_t compactions_total() const noexcept { return compactions_total_; }
    bool recency_finalized() const noexcept { return recency_finalized_; }

    size_t memory_bytes() const noexcept {
        return tokens_.capacity() * sizeof(int32_t) +
               states_.capacity() * sizeof(State) +
               edges_.capacity() * sizeof(Edge) +
               trans_keys_.capacity() * sizeof(uint64_t) +
               trans_edge_idx_.capacity() * sizeof(int32_t);
    }

private:
    struct State {
        int32_t len = 0;
        int32_t link = -1;
        int32_t last_endpos = -1;
        int32_t prev_endpos = -1;
        int32_t head_edge = -1;
    };

    struct Edge {
        int32_t tok = 0;
        int32_t to = -1;
        int32_t next_edge = -1;
    };

    static constexpr uint64_t pack_key(int32_t state, int32_t tok) noexcept {
        return (uint64_t(static_cast<uint32_t>(state)) << 32) | uint64_t(static_cast<uint32_t>(tok));
    }

    static constexpr uint64_t hash_key(uint64_t k) noexcept {
        k += 0x9e3779b97f4a7c15ull;
        k = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ull;
        k = (k ^ (k >> 27)) * 0x94d049bb133111ebull;
        return k ^ (k >> 31);
    }

    static constexpr void record_endpos(State& st, int32_t pos) noexcept {
        if (pos < 0) return;
        if (pos > st.last_endpos) {
            st.prev_endpos = st.last_endpos;
            st.last_endpos = pos;
        } else if (pos < st.last_endpos && pos > st.prev_endpos) {
            st.prev_endpos = pos;
        }
    }

    void reset_empty() {
        states_.assign(1u, State{});
        edges_.clear();
        trans_keys_.assign(64u, 0ull);
        trans_edge_idx_.assign(64u, -1);
        trans_count_ = 0;
        last_state_ = 0;
        short_state_ = 0;
        short_len_ = 0;
        recency_finalized_ = true;
    }

    void sync_short_cursor() noexcept {
        short_state_ = 0;
        short_len_ = 0;
        if (tokens_.empty() || states_.size() <= 1u) return;
        const size_t tail_n = std::min(tokens_.size(), size_t(kOnlineRecencyMaxLen));
        const size_t beg = tokens_.size() - tail_n;
        int32_t v = 0;
        int32_t clen = 0;
        for (size_t i = beg; i < tokens_.size(); ++i) {
            const int32_t tok = tokens_[i];
            while (v > 0 && find_trans_edge(v, tok) < 0) {
                v = states_[size_t(v)].link;
                clen = states_[size_t(v)].len;
            }
            const int32_t e = find_trans_edge(v, tok);
            if (e >= 0) {
                v = edges_[size_t(e)].to;
                ++clen;
            } else {
                v = 0;
                clen = 0;
            }
        }
        short_state_ = v;
        short_len_ = clen;
    }

    void reserve_for(size_t n_toks) {
        tokens_.reserve(n_toks);
        states_.reserve(n_toks * 2u + 2u);
        edges_.reserve(n_toks * 3u + 4u);
        size_t ht_cap = 64u;
        const size_t want = n_toks * 3u + 16u;
        while (ht_cap < want) ht_cap <<= 1u;
        trans_keys_.assign(ht_cap, 0ull);
        trans_edge_idx_.assign(ht_cap, -1);
        trans_count_ = 0;
    }

    void rehash(size_t new_cap) {
        std::vector<uint64_t> nk(new_cap, 0ull);
        std::vector<int32_t> nv(new_cap, -1);
        const size_t mask = new_cap - 1u;
        for (size_t i = 0; i < trans_edge_idx_.size(); ++i) {
            const int32_t eidx = trans_edge_idx_[i];
            if (eidx < 0) continue;
            const uint64_t key = trans_keys_[i];
            size_t slot = size_t(hash_key(key)) & mask;
            while (nv[slot] >= 0) slot = (slot + 1u) & mask;
            nk[slot] = key;
            nv[slot] = eidx;
        }
        trans_keys_.swap(nk);
        trans_edge_idx_.swap(nv);
    }

    int32_t find_trans_edge(int32_t state, int32_t tok) const noexcept {
        if (trans_edge_idx_.empty()) return -1;
        const size_t mask = trans_edge_idx_.size() - 1u;
        const uint64_t key = pack_key(state, tok);
        size_t slot = size_t(hash_key(key)) & mask;
        for (;;) {
            const int32_t eidx = trans_edge_idx_[slot];
            if (eidx < 0) return -1;
            if (trans_keys_[slot] == key) return eidx;
            slot = (slot + 1u) & mask;
        }
    }

    void set_trans(int32_t state, int32_t tok, int32_t to) {
        if ((trans_count_ + 1u) * 10u >= trans_edge_idx_.size() * 6u) {
            rehash(std::max<size_t>(64u, trans_edge_idx_.size() * 2u));
        }
        const size_t mask = trans_edge_idx_.size() - 1u;
        const uint64_t key = pack_key(state, tok);
        size_t slot = size_t(hash_key(key)) & mask;
        for (;;) {
            const int32_t eidx = trans_edge_idx_[slot];
            if (eidx < 0) {
                const int32_t new_e = int32_t(edges_.size());
                edges_.push_back(Edge{tok, to, states_[size_t(state)].head_edge});
                states_[size_t(state)].head_edge = new_e;
                trans_keys_[slot] = key;
                trans_edge_idx_[slot] = new_e;
                ++trans_count_;
                return;
            }
            if (trans_keys_[slot] == key) {
                edges_[size_t(eidx)].to = to;
                return;
            }
            slot = (slot + 1u) & mask;
        }
    }

    void extend_one(int32_t tok, bool propagate_online) {
        const int32_t pos = int32_t(tokens_.size());
        tokens_.push_back(tok);
        recency_finalized_ = false;

        const int32_t cur = int32_t(states_.size());
        states_.push_back(State{states_[size_t(last_state_)].len + 1, 0, pos, -1, -1});

        int32_t p = last_state_;
        while (p >= 0) {
            const int32_t pe = find_trans_edge(p, tok);
            if (pe >= 0) break;
            set_trans(p, tok, cur);
            p = states_[size_t(p)].link;
        }
        if (p < 0) {
            states_[size_t(cur)].link = 0;
        } else {
            const int32_t q = edges_[size_t(find_trans_edge(p, tok))].to;
            if (states_[size_t(p)].len + 1 == states_[size_t(q)].len) {
                states_[size_t(cur)].link = q;
            } else {
                const int32_t clone = int32_t(states_.size());
                State cl{};
                cl.len = states_[size_t(p)].len + 1;
                cl.link = states_[size_t(q)].link;
                cl.last_endpos = states_[size_t(q)].last_endpos;
                cl.prev_endpos = states_[size_t(q)].prev_endpos;
                cl.head_edge = -1;
                states_.push_back(cl);

                // Copy q's outgoing edges to clone via intrusive list (O(deg(q))).
                // Snapshot head_edge first since set_trans may reallocate edges_.
                int32_t e = states_[size_t(q)].head_edge;
                while (e >= 0) {
                    const int32_t etok = edges_[size_t(e)].tok;
                    const int32_t eto = edges_[size_t(e)].to;
                    const int32_t enext = edges_[size_t(e)].next_edge;
                    set_trans(clone, etok, eto);
                    e = enext;
                }
                while (p >= 0) {
                    const int32_t pe = find_trans_edge(p, tok);
                    if (pe < 0 || edges_[size_t(pe)].to != q) break;
                    edges_[size_t(pe)].to = clone;
                    p = states_[size_t(p)].link;
                }
                states_[size_t(q)].link = clone;
                states_[size_t(cur)].link = clone;
                if (propagate_online && short_state_ == q && short_len_ <= states_[size_t(clone)].len) {
                    short_state_ = clone;
                }
            }
        }
        last_state_ = cur;

        if (!propagate_online) return;

        // Maintain exact O(1) capped cursor (short_state_, short_len_ <= kOnlineRecencyMaxLen)
        // and walk all <= kOnlineRecencyMaxLen suffix-link ancestors so online append_one()
        // achieves 100% exact recency parity with finalize_recency() for all suffixes <= 32 tokens
        // (immune to O(N^2) blowup even on 512K identical repeated tokens).
        const int32_t se = find_trans_edge(short_state_, tok);
        if (se >= 0) {
            short_state_ = edges_[size_t(se)].to;
            ++short_len_;
            if (short_len_ > kOnlineRecencyMaxLen) {
                short_len_ = kOnlineRecencyMaxLen;
                while (short_state_ > 0 && states_[size_t(short_state_)].link >= 0 &&
                       states_[size_t(states_[size_t(short_state_)].link)].len >= short_len_) {
                    short_state_ = states_[size_t(short_state_)].link;
                }
            }
        } else {
            sync_short_cursor();
        }
        for (int32_t s = short_state_; s > 0; s = states_[size_t(s)].link) {
            record_endpos(states_[size_t(s)], pos);
        }
        // Also propagate up to kRecencyPropHops from cur for longer (> 32) suffix matches.
        int32_t anc = states_[size_t(cur)].link;
        for (int h = 0; h < kRecencyPropHops && anc > 0 && anc != short_state_; ++h) {
            record_endpos(states_[size_t(anc)], pos);
            anc = states_[size_t(anc)].link;
        }
    }

    void compact_window() {
        const size_t keep = std::max<size_t>(32u, size_t(max_tokens_) / 2u);
        if (tokens_.size() <= keep) return;
        std::vector<int32_t> retained(tokens_.end() - ptrdiff_t(keep), tokens_.end());
        ++compactions_total_;
        init(retained);
    }

    int max_tokens_ = kDefaultMaxTokens;
    std::vector<int32_t> tokens_;
    std::vector<State> states_;
    std::vector<Edge> edges_;
    std::vector<uint64_t> trans_keys_;
    std::vector<int32_t> trans_edge_idx_;
    size_t trans_count_ = 0;
    int32_t last_state_ = 0;
    int32_t short_state_ = 0;
    int32_t short_len_ = 0;
    uint64_t compactions_total_ = 0;
    bool recency_finalized_ = true;
};

// Thread-safe immutable-snapshot shared repository index for multi-session Agent workloads.
// Readers acquire a lock-free-style shared_ptr snapshot under brief shared_lock and query
// completely outside any lock; rebuilds construct off-lock and publish atomically.
class SharedRepoPromptLookup {
public:
    explicit SharedRepoPromptLookup(int max_tokens = SamPromptLookup::kDefaultMaxTokens) noexcept
        : max_tokens_(std::clamp(max_tokens, 64, SamPromptLookup::kHardMaxTokens)) {}

    void publish_repo_tokens(std::span<const int32_t> repo_tokens) {
        auto fresh = std::make_shared<SamPromptLookup>(max_tokens_);
        fresh->init(repo_tokens);  // calls finalize_recency() off-lock
        std::unique_lock<std::shared_mutex> lk(mu_);
        snap_ = std::move(fresh);
        ++version_;
    }

    void clear() {
        std::unique_lock<std::shared_mutex> lk(mu_);
        snap_.reset();
        ++version_;
    }

    std::shared_ptr<const SamPromptLookup> snapshot() const {
        std::shared_lock<std::shared_mutex> lk(mu_);
        return snap_;
    }

    uint64_t version() const noexcept {
        std::shared_lock<std::shared_mutex> lk(mu_);
        return version_;
    }

    int try_match(std::span<const int32_t> tail, int min_match, int max_k,
                  SuffixLookupCandidate* out, int max_cands) const {
        auto s = snapshot();
        if (!s) return 0;
        return s->try_match(tail, min_match, max_k, out, max_cands, /*exclude_end_ge=*/-1);
    }

    // Merge candidates from a per-session live SAM (excluding self-match at tail)
    // and the shared immutable repo snapshot, ranking strictly by match_len desc, then avail desc.
    int try_match_with_overlay(const SamPromptLookup* session_sam,
                               std::span<const int32_t> tail,
                               int min_match,
                               int max_k,
                               SuffixLookupCandidate* out,
                               int max_cands) const {
        if (!out || max_cands <= 0 || tail.empty()) return 0;
        constexpr int kStackCap = 16;
        SuffixLookupCandidate stack_tmp[kStackCap * 2]{};
        std::vector<SuffixLookupCandidate> heap_tmp;
        SuffixLookupCandidate* tmp = stack_tmp;
        if (max_cands > kStackCap) {
            heap_tmp.resize(size_t(max_cands) * 2u);
            tmp = heap_tmp.data();
        }
        int n = 0;
        if (session_sam && session_sam->size() > 0u) {
            const int excl = int(session_sam->size()) - 1;
            n += session_sam->try_match(tail, min_match, max_k, tmp, max_cands, excl);
        }
        auto repo = snapshot();
        if (repo && repo->size() > 0u) {
            n += repo->try_match(tail, min_match, max_k, tmp + n, max_cands, /*exclude_end_ge=*/-1);
        }
        if (n <= 0) return 0;
        std::stable_sort(tmp, tmp + n, [](const SuffixLookupCandidate& a, const SuffixLookupCandidate& b) {
            if (a.match_len != b.match_len) return a.match_len > b.match_len;
            return a.avail > b.avail;
        });
        int emitted = 0;
        for (int i = 0; i < n && emitted < max_cands; ++i) {
            bool dup = false;
            for (int j = 0; j < emitted; ++j) {
                if (out[j].draft_len == tmp[i].draft_len) {
                    bool same = true;
                    for (int k = 0; k < tmp[i].draft_len; ++k) {
                        if (out[j].draft[size_t(k)] != tmp[i].draft[size_t(k)]) {
                            same = false;
                            break;
                        }
                    }
                    if (same) {
                        dup = true;
                        break;
                    }
                }
            }
            if (!dup) out[emitted++] = tmp[i];
        }
        return emitted;
    }

private:
    int max_tokens_ = SamPromptLookup::kDefaultMaxTokens;
    mutable std::shared_mutex mu_;
    std::shared_ptr<const SamPromptLookup> snap_;
    uint64_t version_ = 0;
};

}  // namespace g2m::agent_4c
