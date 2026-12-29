#pragma once

#include "g2m/spec_sampling.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

namespace g2m {

// Post-9 L3-A: Single candidate continuation returned by multi-candidate Prompt Lookup.
struct PromptLookupCandidate {
    int match_len = 0;      // exact matched suffix length (3..16)
    int avail = 0;          // real non-wrapped continuation tokens available after match_pos
    size_t match_pos = 0;   // logical source position (larger = more recent)
    int draft_len = 0;      // valid tokens in draft[0..draft_len-1] (0..11)
    std::array<int32_t, 11> draft{};
};

// Post-9 L3-A: Per-request adaptive copy-momentum & false-positive backoff gate (+0 B HBM).
struct PromptLookupAdaptiveGate {
    int copy_streak = 0;
    int miss_streak = 0;
    int cooldown_steps = 0;

    void reset() noexcept {
        copy_streak = 0;
        miss_streak = 0;
        cooldown_steps = 0;
    }

    bool should_skip() noexcept {
        if (cooldown_steps > 0) {
            --cooldown_steps;
            return true;
        }
        return false;
    }

    int effective_min_match(int base_min_match, bool is_greedy) const noexcept {
        if (is_greedy && copy_streak >= 1 && base_min_match > 3) {
            return 3;  // fast re-lock right after a local diff edit during code copying
        }
        return base_min_match;
    }

    void observe_pl_step(int n_emit) noexcept {
        if (n_emit >= 3) {
            ++copy_streak;
            miss_streak = 0;
        } else if (n_emit <= 1) {
            copy_streak = 0;
            ++miss_streak;
            if (miss_streak >= 2) {
                cooldown_steps = 2;  // hand back to MTP drafter for 2 steps on repeated false n-gram hits
                miss_streak = 0;
            }
        } else {
            // n_emit == 2: neutral
            miss_streak = 0;
        }
    }

    void observe_mtp_step() noexcept {
        // Decay copy streak slowly when MTP runs so stale momentum doesn't over-trigger 3-gram hits
        if (copy_streak > 0) --copy_streak;
    }
};

// Phase 6 W2.2 (Topic 1C): Full <=512K Compact Cache-Friendly N-gram Prompt Lookup Drafter.
//   - Flat power-of-2 hash chains (zero std::unordered_map node allocations!):
//       * 5-gram chain covering up to 524,288 tokens (512K): head5_ (<=2 MiB) + prev5_ (<=2 MiB)
//       * 3-gram chain covering recent 65,536 tokens (64K):  head3_ (<=256 KiB) + prev3_ (<=256 KiB)
//       * tokens_ circular ring capped at 524,288 tokens (<=2 MiB) -> total memory <= 6.50 MiB (<= 8 MiB hard bound!)
//   - Deep collision-chain probe (kMaxProbeDepth = 256, newest-to-oldest recency preserved -> 100% parity on 4K anchors).
//   - O(1) append even beyond 512K (ring wrap with monotonic logical positions, zero reindex stalls).
//   - Supports read-only cross-slot lookup via `try_match_external` + `SharedPrefixLookupPool`.
class PromptLookupDrafter {
public:
    static constexpr int kMinN = 3;
    static constexpr int kMaxN = 16;
    static constexpr int kDraftK = 5;
    static constexpr int kMaxDraftK = 11;  // T=12 single-slot verify (1 anchor + 11 draft tokens)
    static constexpr size_t kMaxInitIndexTokens = 524288;  // 512K full-context rolling index
    static constexpr size_t kMax3GramWindow = 65536;       // 64K recent window for 3-gram matches
    static constexpr uint32_t kMaxProbeDepth = 256u;       // 16x deeper than legacy PosRing::kCap=16
    static constexpr uint32_t kNullPos = 0xffffffffu;

    void clear() {
        tokens_.clear();
        prev5_.clear();
        head5_.clear();
        prev3_.clear();
        head3_.clear();
        total_len_ = 0;
        ring5_cap_ = 0;
        ring3_cap_ = 0;
    }

    void init(const int32_t* toks, size_t n) {
        clear();
        if (!toks || n == 0) return;

        const size_t keep = std::min(n, kMaxInitIndexTokens);
        const size_t base = n - keep;
        const size_t cap5 = next_pow2_clamped(keep, 1024u, kMaxInitIndexTokens);
        const size_t cap3 = next_pow2_clamped(std::min(keep, kMax3GramWindow), 512u, kMax3GramWindow);
        const size_t h5_sz = next_pow2_clamped(keep, 1024u, kMaxInitIndexTokens);
        const size_t h3_sz = next_pow2_clamped(std::min(keep, kMax3GramWindow), 512u, kMax3GramWindow);

        ring5_cap_ = cap5;
        ring3_cap_ = cap3;
        tokens_.assign(cap5, 0);
        prev5_.assign(cap5, kNullPos);
        head5_.assign(h5_sz, kNullPos);
        prev3_.assign(cap3, kNullPos);
        head3_.assign(h3_sz, kNullPos);

        // Copy retained tail [base .. n) into logical ring slots and index every position.
        const size_t start3 = (n > kMax3GramWindow) ? (n - kMax3GramWindow) : 0;
        const size_t mask5 = cap5 - 1u;
        const size_t mask3 = cap3 - 1u;
        const size_t h5_mask = h5_sz - 1u;
        const size_t h3_mask = h3_sz - 1u;

        for (size_t i = 0; i < keep; ++i) {
            const size_t pos = base + i;
            tokens_[pos & mask5] = toks[pos];
        }
        total_len_ = n;

        for (size_t pos = base; pos < n; ++pos) {
            if (pos >= base + 4u) {
                const uint64_t h = hash5_at(pos);
                const size_t b = size_t(h) & h5_mask;
                prev5_[pos & mask5] = head5_[b];
                head5_[b] = uint32_t(pos);
            }
            if (pos >= std::max(base + 2u, start3 + 2u)) {
                const uint64_t h = hash3_at(pos);
                const size_t b = size_t(h) & h3_mask;
                prev3_[pos & mask3] = head3_[b];
                head3_[b] = uint32_t(pos);
            }
        }
    }

    void append(const int32_t* toks, size_t n) {
        if (!toks || n == 0) return;
        for (size_t k = 0; k < n; ++k) {
            append_one(toks[k]);
        }
    }

    void append_one(int32_t tok) {
        if (ring5_cap_ == 0) {
            ring5_cap_ = 1024u;
            ring3_cap_ = 512u;
            tokens_.assign(ring5_cap_, 0);
            prev5_.assign(ring5_cap_, kNullPos);
            head5_.assign(1024u, kNullPos);
            prev3_.assign(ring3_cap_, kNullPos);
            head3_.assign(512u, kNullPos);
            total_len_ = 0;
        }
        if (total_len_ >= ring5_cap_ && ring5_cap_ < kMaxInitIndexTokens) {
            grow_tables(std::min(ring5_cap_ * 2u, kMaxInitIndexTokens));
        } else if (total_len_ >= ring3_cap_ && ring3_cap_ < kMax3GramWindow) {
            grow_3gram(std::min(ring3_cap_ * 2u, kMax3GramWindow));
        }

        const size_t pos = total_len_;
        const size_t mask5 = ring5_cap_ - 1u;
        const size_t mask3 = ring3_cap_ - 1u;
        tokens_[pos & mask5] = tok;
        total_len_ = pos + 1u;

        const size_t min_valid5 = min_valid_pos5();
        if (pos >= min_valid5 + 4u) {
            const size_t b = size_t(hash5_at(pos)) & (head5_.size() - 1u);
            prev5_[pos & mask5] = head5_[b];
            head5_[b] = uint32_t(pos);
        }
        const size_t min_valid3 = min_valid_pos3();
        if (pos >= min_valid3 + 2u) {
            const size_t b = size_t(hash3_at(pos)) & (head3_.size() - 1u);
            prev3_[pos & mask3] = head3_[b];
            head3_[b] = uint32_t(pos);
        }
    }

    // Attempts to match the longest suffix [min_match .. 16] ending at the most recent token.
    // Returns true and fills out[0..max_k-1] (with periodic wrap if match sits near tail) on hit.
    bool try_match_n(int min_match, int32_t* out, int max_k,
                     int* out_match_len = nullptr, int* out_avail = nullptr) const {
        if (!out || max_k <= 0 || ring5_cap_ == 0) return false;
        const int req_n = std::clamp(min_match, kMinN, kMaxN);
        const size_t n = total_len_;
        const size_t min5 = min_valid_pos5();
        if (n < min5 + size_t(req_n) + 1u) return false;

        const size_t tail = n - 1u;
        const size_t mask5 = ring5_cap_ - 1u;
        size_t best_pos = 0;
        size_t best_len = 0;
        const size_t mask3 = ring3_cap_ - 1u;

        auto probe_chain = [&](uint32_t head_pos, size_t min_chain, bool chain5, size_t min_req) {
            uint32_t cur = head_pos;
            uint32_t probes = 0;
            while (cur != kNullPos && probes < kMaxProbeDepth) {
                const size_t pos = size_t(cur);
                if (pos < min_chain) break;
                const uint32_t next = chain5 ? prev5_[pos & mask5] : prev3_[pos & mask3];
                ++probes;

                if (pos + 1u < n && pos >= min5 + (min_req - 1u)) {
                    const size_t max_check = std::min<size_t>({size_t(kMaxN), pos - min5 + 1u, n - min5});
                    size_t m = 0;
                    while (m < max_check && tokens_[(pos - m) & mask5] == tokens_[(tail - m) & mask5]) {
                        ++m;
                    }
                    if (m >= min_req && m > best_len) {
                        best_len = m;
                        best_pos = pos;
                        if (best_len == size_t(kMaxN)) break;
                    }
                }
                if (next >= cur) break;  // monotonic safety guard
                cur = next;
            }
        };

        if (req_n >= 5) {
            if (head5_.empty()) return false;
            const uint32_t h5 = head5_[size_t(hash5_at(tail)) & (head5_.size() - 1u)];
            probe_chain(h5, min5, /*chain5=*/true, size_t(req_n));
        } else {
            if (!head3_.empty()) {
                const uint32_t h3 = head3_[size_t(hash3_at(tail)) & (head3_.size() - 1u)];
                probe_chain(h3, std::max(min5, min_valid_pos3()), /*chain5=*/false, size_t(req_n));
            }
            if (best_len < size_t(kMaxN) && total_len_ > ring3_cap_ && !head5_.empty() && n >= min5 + 6u) {
                const uint32_t h5 = head5_[size_t(hash5_at(tail)) & (head5_.size() - 1u)];
                probe_chain(h5, min5, /*chain5=*/true, 5u);
            }
        }

        if (best_len < size_t(req_n)) return false;

        const size_t avail = (n - 1u) - best_pos;  // >= 1
        for (int k = 0; k < max_k; ++k) {
            const size_t off = (size_t(k) < avail) ? size_t(k) : (size_t(k) % avail);
            out[k] = tokens_[(best_pos + 1u + off) & mask5];
        }
        if (out_match_len) *out_match_len = int(best_len);
        if (out_avail) *out_avail = int(avail);
        return true;
    }

    // Read-only cross-slot lookup: match the suffix of an external `query[0..query_len-1]` against
    // this drafter's indexed tokens (used by SharedPrefixLookupPool over Radix-cached prefixes).
    bool try_match_external(const int32_t* query, size_t query_len, int min_match,
                            int32_t* out, int max_k,
                            int* out_match_len = nullptr, int* out_avail = nullptr) const {
        if (!query || !out || max_k <= 0 || ring5_cap_ == 0) return false;
        const int req_n = std::clamp(min_match, 5, kMaxN);  // cross-slot requires >= 5-gram exact match
        if (query_len < size_t(req_n) || head5_.empty()) return false;
        const size_t n = total_len_;
        const size_t min5 = min_valid_pos5();
        if (n < min5 + size_t(req_n) + 1u) return false;

        const size_t q_tail = query_len - 1u;
        const uint64_t h = hash5_ptr(query + (query_len - 5u));
        uint32_t cur = head5_[size_t(h) & (head5_.size() - 1u)];
        const size_t mask5 = ring5_cap_ - 1u;

        size_t best_pos = 0;
        size_t best_len = 0;
        uint32_t probes = 0;
        while (cur != kNullPos && probes < kMaxProbeDepth) {
            const size_t pos = size_t(cur);
            if (pos < min5) break;
            const uint32_t next = prev5_[pos & mask5];
            ++probes;

            if (pos + 1u < n && pos >= min5 + size_t(req_n - 1)) {
                const size_t max_check = std::min<size_t>({size_t(kMaxN), pos - min5 + 1u, query_len});
                size_t m = 0;
                while (m < max_check && tokens_[(pos - m) & mask5] == query[q_tail - m]) {
                    ++m;
                }
                if (m >= size_t(req_n) && m > best_len) {
                    best_len = m;
                    best_pos = pos;
                    if (best_len == size_t(kMaxN)) break;
                }
            }
            if (next >= cur) break;
            cur = next;
        }
        if (best_len < size_t(req_n)) return false;

        const size_t avail = (n - 1u) - best_pos;  // >= 1
        for (int k = 0; k < max_k; ++k) {
            const size_t off = (size_t(k) < avail) ? size_t(k) : (size_t(k) % avail);
            out[k] = tokens_[(best_pos + 1u + off) & mask5];
        }
        if (out_match_len) *out_match_len = int(best_len);
        if (out_avail) *out_avail = int(avail);
        return true;
    }

    // Post-9 L3-A: Extract up to `max_cands` distinct-continuation suffix matches sorted by
    // (match_len DESC, match_pos DESC). Uses real non-wrapped continuations so Trie-merged
    // speculative trees never waste nodes on synthetic periodic wrapping.
    int try_match_candidates(int min_match, int max_k, PromptLookupCandidate* out_cands, int max_cands) const {
        if (!out_cands || max_cands <= 0 || max_k <= 0 || ring5_cap_ == 0) return 0;
        const int req_n = std::clamp(min_match, kMinN, kMaxN);
        const int eff_k = std::min(max_k, kMaxDraftK);
        const size_t n = total_len_;
        const size_t min5 = min_valid_pos5();
        if (n < min5 + size_t(req_n) + 1u) return 0;

        const size_t tail = n - 1u;
        const size_t mask5 = ring5_cap_ - 1u;
        const size_t mask3 = ring3_cap_ - 1u;

        std::array<PromptLookupCandidate, 8> pool{};
        int count = 0;
        const int cap = std::min(max_cands, 8);

        auto consider = [&](size_t pos, size_t m) {
            const size_t avail = (n - 1u) - pos;
            if (avail == 0) return;
            const int dlen = int(std::min<size_t>(size_t(eff_k), avail));
            if (dlen <= 0) return;
            std::array<int32_t, 11> draft{};
            for (int k = 0; k < dlen; ++k) {
                draft[size_t(k)] = tokens_[(pos + 1u + size_t(k)) & mask5];
            }
            // Deduplicate against existing candidates with identical continuation prefix
            for (int i = 0; i < count; ++i) {
                const int cmp_n = std::min(dlen, pool[size_t(i)].draft_len);
                bool same = (cmp_n > 0);
                for (int k = 0; k < cmp_n; ++k) {
                    if (pool[size_t(i)].draft[size_t(k)] != draft[size_t(k)]) {
                        same = false;
                        break;
                    }
                }
                if (same && dlen == pool[size_t(i)].draft_len) {
                    if (int(m) > pool[size_t(i)].match_len ||
                        (int(m) == pool[size_t(i)].match_len && pos > pool[size_t(i)].match_pos)) {
                        pool[size_t(i)].match_len = int(m);
                        pool[size_t(i)].avail = int(avail);
                        pool[size_t(i)].match_pos = pos;
                    }
                    return;
                }
            }
            PromptLookupCandidate cand;
            cand.match_len = int(m);
            cand.avail = int(avail);
            cand.match_pos = pos;
            cand.draft_len = dlen;
            cand.draft = draft;
            if (count < cap) {
                pool[size_t(count++)] = cand;
            } else {
                int worst = 0;
                for (int i = 1; i < count; ++i) {
                    if (pool[size_t(i)].match_len < pool[size_t(worst)].match_len ||
                        (pool[size_t(i)].match_len == pool[size_t(worst)].match_len &&
                         pool[size_t(i)].match_pos < pool[size_t(worst)].match_pos)) {
                        worst = i;
                    }
                }
                if (cand.match_len > pool[size_t(worst)].match_len ||
                    (cand.match_len == pool[size_t(worst)].match_len && cand.match_pos > pool[size_t(worst)].match_pos)) {
                    pool[size_t(worst)] = cand;
                }
            }
        };

        auto probe_chain = [&](uint32_t head_pos, size_t min_chain, bool chain5, size_t min_req) {
            uint32_t cur = head_pos;
            uint32_t probes = 0;
            while (cur != kNullPos && probes < kMaxProbeDepth) {
                const size_t pos = size_t(cur);
                if (pos < min_chain) break;
                const uint32_t next = chain5 ? prev5_[pos & mask5] : prev3_[pos & mask3];
                ++probes;
                if (pos + 1u < n && pos >= min5 + (min_req - 1u)) {
                    const size_t max_check = std::min<size_t>({size_t(kMaxN), pos - min5 + 1u, n - min5});
                    size_t m = 0;
                    while (m < max_check && tokens_[(pos - m) & mask5] == tokens_[(tail - m) & mask5]) {
                        ++m;
                    }
                    if (m >= min_req) {
                        consider(pos, m);
                    }
                }
                if (next >= cur) break;
                cur = next;
            }
        };

        if (req_n >= 5) {
            if (!head5_.empty()) {
                const uint32_t h5 = head5_[size_t(hash5_at(tail)) & (head5_.size() - 1u)];
                probe_chain(h5, min5, /*chain5=*/true, size_t(req_n));
            }
        } else {
            if (!head3_.empty()) {
                const uint32_t h3 = head3_[size_t(hash3_at(tail)) & (head3_.size() - 1u)];
                probe_chain(h3, std::max(min5, min_valid_pos3()), /*chain5=*/false, size_t(req_n));
            }
            if (!head5_.empty() && n >= min5 + 6u) {
                const uint32_t h5 = head5_[size_t(hash5_at(tail)) & (head5_.size() - 1u)];
                probe_chain(h5, min5, /*chain5=*/true, 5u);
            }
        }

        if (count <= 0) return 0;
        for (int i = 1; i < count; ++i) {
            PromptLookupCandidate key = pool[size_t(i)];
            int j = i - 1;
            while (j >= 0 &&
                   (key.match_len > pool[size_t(j)].match_len ||
                    (key.match_len == pool[size_t(j)].match_len &&
                     (key.draft_len > pool[size_t(j)].draft_len ||
                      (key.draft_len == pool[size_t(j)].draft_len && key.match_pos > pool[size_t(j)].match_pos))))) {
                pool[size_t(j + 1)] = pool[size_t(j)];
                --j;
            }
            pool[size_t(j + 1)] = key;
        }
        for (int i = 0; i < count; ++i) out_cands[i] = pool[size_t(i)];
        return count;
    }

    int try_match_external_candidates(const int32_t* query, size_t query_len, int min_match,
                                      int max_k, PromptLookupCandidate* out_cands, int max_cands) const {
        if (!query || !out_cands || max_cands <= 0 || max_k <= 0 || ring5_cap_ == 0) return 0;
        const int req_n = std::clamp(min_match, 5, kMaxN);
        const int eff_k = std::min(max_k, kMaxDraftK);
        if (query_len < size_t(req_n) || head5_.empty()) return 0;
        const size_t n = total_len_;
        const size_t min5 = min_valid_pos5();
        if (n < min5 + size_t(req_n) + 1u) return 0;

        const size_t q_tail = query_len - 1u;
        const uint64_t h = hash5_ptr(query + (query_len - 5u));
        uint32_t cur = head5_[size_t(h) & (head5_.size() - 1u)];
        const size_t mask5 = ring5_cap_ - 1u;

        std::array<PromptLookupCandidate, 8> pool{};
        int count = 0;
        const int cap = std::min(max_cands, 8);
        uint32_t probes = 0;
        while (cur != kNullPos && probes < kMaxProbeDepth) {
            const size_t pos = size_t(cur);
            if (pos < min5) break;
            const uint32_t next = prev5_[pos & mask5];
            ++probes;
            if (pos + 1u < n && pos >= min5 + size_t(req_n - 1)) {
                const size_t max_check = std::min<size_t>({size_t(kMaxN), pos - min5 + 1u, query_len});
                size_t m = 0;
                while (m < max_check && tokens_[(pos - m) & mask5] == query[q_tail - m]) ++m;
                if (m >= size_t(req_n)) {
                    const size_t avail = (n - 1u) - pos;
                    const int dlen = int(std::min<size_t>(size_t(eff_k), avail));
                    if (dlen > 0) {
                        PromptLookupCandidate cand;
                        cand.match_len = int(m);
                        cand.avail = int(avail);
                        cand.match_pos = pos;
                        cand.draft_len = dlen;
                        for (int k = 0; k < dlen; ++k) {
                            cand.draft[size_t(k)] = tokens_[(pos + 1u + size_t(k)) & mask5];
                        }
                        bool dup = false;
                        for (int i = 0; i < count; ++i) {
                            if (pool[size_t(i)].draft_len == dlen) {
                                bool eq = true;
                                for (int k = 0; k < dlen; ++k) {
                                    if (pool[size_t(i)].draft[size_t(k)] != cand.draft[size_t(k)]) {
                                        eq = false;
                                        break;
                                    }
                                }
                                if (eq) {
                                    if (cand.match_len > pool[size_t(i)].match_len) pool[size_t(i)] = cand;
                                    dup = true;
                                    break;
                                }
                            }
                        }
                        if (!dup) {
                            if (count < cap) {
                                pool[size_t(count++)] = cand;
                            } else {
                                int worst = 0;
                                for (int i = 1; i < count; ++i) {
                                    if (pool[size_t(i)].match_len < pool[size_t(worst)].match_len) worst = i;
                                }
                                if (cand.match_len > pool[size_t(worst)].match_len) pool[size_t(worst)] = cand;
                            }
                        }
                    }
                }
            }
            if (next >= cur) break;
            cur = next;
        }
        if (count <= 0) return 0;
        for (int i = 1; i < count; ++i) {
            PromptLookupCandidate key = pool[size_t(i)];
            int j = i - 1;
            while (j >= 0 &&
                   (key.match_len > pool[size_t(j)].match_len ||
                    (key.match_len == pool[size_t(j)].match_len &&
                     (key.draft_len > pool[size_t(j)].draft_len ||
                      (key.draft_len == pool[size_t(j)].draft_len && key.match_pos > pool[size_t(j)].match_pos))))) {
                pool[size_t(j + 1)] = pool[size_t(j)];
                --j;
            }
            pool[size_t(j + 1)] = key;
        }
        for (int i = 0; i < count; ++i) out_cands[i] = pool[size_t(i)];
        return count;
    }

    // Attempts to match the longest suffix [min_match .. 16] ending at the most recent token.
    bool try_match(int min_match, int32_t out5[kDraftK], int* out_match_len = nullptr) const {
        return try_match_n(min_match, out5, kDraftK, out_match_len, nullptr);
    }

    // Extract up to `max_n` most recent tokens into `dst` (oldest-to-newest) for cross-slot query.
    size_t copy_tail(int32_t* dst, size_t max_n) const noexcept {
        if (!dst || max_n == 0 || ring5_cap_ == 0 || total_len_ == 0) return 0;
        const size_t min5 = min_valid_pos5();
        const size_t cnt = std::min(max_n, total_len_ - min5);
        const size_t start = total_len_ - cnt;
        const size_t mask5 = ring5_cap_ - 1u;
        for (size_t i = 0; i < cnt; ++i) {
            dst[i] = tokens_[(start + i) & mask5];
        }
        return cnt;
    }

    size_t size() const noexcept { return total_len_; }
    size_t indexed_window() const noexcept {
        return (ring5_cap_ == 0) ? 0u : (total_len_ - min_valid_pos5());
    }
    size_t memory_bytes() const noexcept {
        return tokens_.capacity() * sizeof(int32_t) +
               prev5_.capacity() * sizeof(uint32_t) +
               head5_.capacity() * sizeof(uint32_t) +
               prev3_.capacity() * sizeof(uint32_t) +
               head3_.capacity() * sizeof(uint32_t);
    }

private:
    static inline size_t next_pow2_clamped(size_t n, size_t lo, size_t hi) noexcept {
        size_t p = lo;
        while (p < n && p < hi) p <<= 1u;
        return std::min(p, hi);
    }

    size_t min_valid_pos5() const noexcept {
        return (total_len_ > ring5_cap_) ? (total_len_ - ring5_cap_) : 0u;
    }
    size_t min_valid_pos3() const noexcept {
        return (total_len_ > ring3_cap_) ? (total_len_ - ring3_cap_) : 0u;
    }

    static inline uint64_t splitmix64(uint64_t x) noexcept {
        x += 0x9e3779b97f4a7c15ull;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
        return x ^ (x >> 31);
    }

    static inline uint64_t hash3_vals(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t h = splitmix64(uint64_t(uint32_t(a)));
        h = splitmix64(h ^ uint64_t(uint32_t(b)));
        return splitmix64(h ^ uint64_t(uint32_t(c)));
    }

    static inline uint64_t hash5_vals(int32_t a, int32_t b, int32_t c, int32_t d, int32_t e) noexcept {
        uint64_t h = splitmix64(uint64_t(uint32_t(a)));
        h = splitmix64(h ^ uint64_t(uint32_t(b)));
        h = splitmix64(h ^ uint64_t(uint32_t(c)));
        h = splitmix64(h ^ uint64_t(uint32_t(d)));
        return splitmix64(h ^ uint64_t(uint32_t(e)));
    }

    static inline uint64_t hash5_ptr(const int32_t* p) noexcept {
        return hash5_vals(p[0], p[1], p[2], p[3], p[4]);
    }

    inline uint64_t hash3_at(size_t pos) const noexcept {
        const size_t m = ring5_cap_ - 1u;
        return hash3_vals(tokens_[(pos - 2u) & m], tokens_[(pos - 1u) & m], tokens_[pos & m]);
    }

    inline uint64_t hash5_at(size_t pos) const noexcept {
        const size_t m = ring5_cap_ - 1u;
        return hash5_vals(tokens_[(pos - 4u) & m], tokens_[(pos - 3u) & m], tokens_[(pos - 2u) & m],
                          tokens_[(pos - 1u) & m], tokens_[pos & m]);
    }

    void grow_tables(size_t new_cap5) {
        const size_t old_cap5 = ring5_cap_;
        const size_t old_mask5 = old_cap5 - 1u;
        const size_t new_mask5 = new_cap5 - 1u;
        const size_t min5 = min_valid_pos5();

        std::vector<int32_t> new_toks(new_cap5, 0);
        for (size_t pos = min5; pos < total_len_; ++pos) {
            new_toks[pos & new_mask5] = tokens_[pos & old_mask5];
        }
        tokens_.swap(new_toks);
        ring5_cap_ = new_cap5;

        prev5_.assign(new_cap5, kNullPos);
        head5_.assign(new_cap5, kNullPos);
        const size_t h5_mask = head5_.size() - 1u;
        for (size_t pos = min5 + 4u; pos < total_len_; ++pos) {
            const size_t b = size_t(hash5_at(pos)) & h5_mask;
            prev5_[pos & new_mask5] = head5_[b];
            head5_[b] = uint32_t(pos);
        }

        const size_t want3 = std::min(new_cap5, kMax3GramWindow);
        if (want3 > ring3_cap_) {
            grow_3gram(want3);
        }
    }

    void grow_3gram(size_t new_cap3) {
        ring3_cap_ = new_cap3;
        prev3_.assign(new_cap3, kNullPos);
        head3_.assign(new_cap3, kNullPos);
        const size_t mask3 = new_cap3 - 1u;
        const size_t h3_mask = head3_.size() - 1u;
        const size_t min3 = std::max(min_valid_pos5(), min_valid_pos3());
        for (size_t pos = min3 + 2u; pos < total_len_; ++pos) {
            const size_t b = size_t(hash3_at(pos)) & h3_mask;
            prev3_[pos & mask3] = head3_[b];
            head3_[b] = uint32_t(pos);
        }
    }

    std::vector<int32_t> tokens_;
    std::vector<uint32_t> prev5_;
    std::vector<uint32_t> head5_;
    std::vector<uint32_t> prev3_;
    std::vector<uint32_t> head3_;
    size_t total_len_ = 0;
    size_t ring5_cap_ = 0;
    size_t ring3_cap_ = 0;
};

// Bounded read-only cross-slot shared-prefix PromptLookup index (+0 B HBM, +0 B code_pool).
// Default matches Phase 6 W2.2 contract (<= 4 entries, >= 4096 tok); L3-A server mode configures
// (kL3MaxEntries=8, kL3MinPrefixTokens=512). Queried on local lookup miss with min_match >= 6.
class SharedPrefixLookupPool {
public:
    static constexpr size_t kMaxEntries = 4;
    static constexpr size_t kMinPrefixTokens = 4096;
    static constexpr size_t kL3MaxEntries = 8;
    static constexpr size_t kL3MinPrefixTokens = 512;

    explicit SharedPrefixLookupPool(size_t max_entries = kMaxEntries,
                                    size_t min_prefix_tokens = kMinPrefixTokens)
        : max_entries_(std::max<size_t>(1, max_entries)),
          min_prefix_tokens_(std::max<size_t>(16, min_prefix_tokens)) {}

    void configure(size_t max_entries, size_t min_prefix_tokens) {
        max_entries_ = std::max<size_t>(1, max_entries);
        min_prefix_tokens_ = std::max<size_t>(16, min_prefix_tokens);
        while (entries_.size() > max_entries_) {
            auto lru = std::min_element(entries_.begin(), entries_.end(),
                                        [](const Entry& a, const Entry& b) { return a.last_used < b.last_used; });
            entries_.erase(lru);
        }
    }

    size_t max_entries() const noexcept { return max_entries_; }
    size_t min_prefix_tokens() const noexcept { return min_prefix_tokens_; }

    void clear() {
        entries_.clear();
        clock_ = 0;
    }

    size_t size() const noexcept { return entries_.size(); }

    void register_prefix(uint64_t key_hi, uint64_t key_lo, const int32_t* toks, size_t n) {
        if (!toks || n < min_prefix_tokens_ || (key_hi == 0 && key_lo == 0)) return;
        for (auto& e : entries_) {
            if (e.key_hi == key_hi && e.key_lo == key_lo) {
                e.last_used = ++clock_;
                return;
            }
        }
        Entry* target = nullptr;
        if (entries_.size() < max_entries_) {
            entries_.emplace_back();
            target = &entries_.back();
            target->drafter = std::make_unique<PromptLookupDrafter>();
        } else {
            auto lru = std::min_element(entries_.begin(), entries_.end(),
                                        [](const Entry& a, const Entry& b) { return a.last_used < b.last_used; });
            target = &(*lru);
        }
        target->key_hi = key_hi;
        target->key_lo = key_lo;
        target->last_used = ++clock_;
        target->drafter->init(toks, n);
    }

    bool try_match(const int32_t* query, size_t query_len, int min_match,
                   int32_t* out, int max_k,
                   int* out_match_len = nullptr, int* out_avail = nullptr,
                   uint64_t exclude_hi = 0, uint64_t exclude_lo = 0) const {
        if (entries_.empty() || !query || query_len < 6u || !out || max_k <= 0) return false;
        const int req = std::max(min_match, 6);
        int best_len = 0;
        int best_avail = 0;
        std::array<int32_t, PromptLookupDrafter::kMaxDraftK> best_out{};
        const int k_clamped = std::min(max_k, PromptLookupDrafter::kMaxDraftK);

        for (const auto& e : entries_) {
            if (!e.drafter) continue;
            if (exclude_hi != 0 || exclude_lo != 0) {
                if (e.key_hi == exclude_hi && e.key_lo == exclude_lo) continue;
            }
            std::array<int32_t, PromptLookupDrafter::kMaxDraftK> cand{};
            int ml = 0, av = 0;
            if (e.drafter->try_match_external(query, query_len, req, cand.data(), k_clamped, &ml, &av)) {
                if (ml > best_len) {
                    best_len = ml;
                    best_avail = av;
                    best_out = cand;
                    if (best_len >= PromptLookupDrafter::kMaxN) break;
                }
            }
        }
        if (best_len < req) return false;
        for (int i = 0; i < k_clamped; ++i) out[i] = best_out[size_t(i)];
        if (out_match_len) *out_match_len = best_len;
        if (out_avail) *out_avail = best_avail;
        return true;
    }

    int try_match_candidates(const int32_t* query, size_t query_len, int min_match,
                             int max_k, PromptLookupCandidate* out_cands, int max_cands,
                             uint64_t exclude_hi = 0, uint64_t exclude_lo = 0) const {
        if (entries_.empty() || !query || query_len < 6u || !out_cands || max_cands <= 0 || max_k <= 0) return 0;
        const int req = std::max(min_match, 6);
        std::array<PromptLookupCandidate, 8> merged{};
        int count = 0;
        const int cap = std::min(max_cands, 8);
        for (const auto& e : entries_) {
            if (!e.drafter) continue;
            if ((exclude_hi != 0 || exclude_lo != 0) && e.key_hi == exclude_hi && e.key_lo == exclude_lo) continue;
            PromptLookupCandidate tmp[4]{};
            const int n = e.drafter->try_match_external_candidates(query, query_len, req, max_k, tmp, std::min(4, cap));
            for (int j = 0; j < n; ++j) {
                bool dup = false;
                for (int i = 0; i < count; ++i) {
                    if (merged[size_t(i)].draft_len == tmp[j].draft_len) {
                        bool eq = true;
                        for (int k = 0; k < tmp[j].draft_len; ++k) {
                            if (merged[size_t(i)].draft[size_t(k)] != tmp[j].draft[size_t(k)]) { eq = false; break; }
                        }
                        if (eq) {
                            if (tmp[j].match_len > merged[size_t(i)].match_len) merged[size_t(i)] = tmp[j];
                            dup = true;
                            break;
                        }
                    }
                }
                if (!dup) {
                    if (count < cap) {
                        merged[size_t(count++)] = tmp[j];
                    } else {
                        int worst = 0;
                        for (int i = 1; i < count; ++i) {
                            if (merged[size_t(i)].match_len < merged[size_t(worst)].match_len) worst = i;
                        }
                        if (tmp[j].match_len > merged[size_t(worst)].match_len) merged[size_t(worst)] = tmp[j];
                    }
                }
            }
        }
        if (count <= 0) return 0;
        for (int i = 1; i < count; ++i) {
            PromptLookupCandidate key = merged[size_t(i)];
            int j = i - 1;
            while (j >= 0 &&
                   (key.match_len > merged[size_t(j)].match_len ||
                    (key.match_len == merged[size_t(j)].match_len && key.draft_len > merged[size_t(j)].draft_len))) {
                merged[size_t(j + 1)] = merged[size_t(j)];
                --j;
            }
            merged[size_t(j + 1)] = key;
        }
        for (int i = 0; i < count; ++i) out_cands[i] = merged[size_t(i)];
        return count;
    }

private:
    struct Entry {
        uint64_t key_hi = 0;
        uint64_t key_lo = 0;
        uint64_t last_used = 0;
        std::unique_ptr<PromptLookupDrafter> drafter;
    };
    std::vector<Entry> entries_;
    uint64_t clock_ = 0;
    size_t max_entries_ = kMaxEntries;
    size_t min_prefix_tokens_ = kMinPrefixTokens;
};

// Post-9 L3-A: Build a rooted SpecTreeTopology (target_n in {6, 8, 12}) directly from Prompt Lookup
// candidates via Trie merging (zero MTP draft cost, 0% accuracy compromise, exact greedy + Eq.11 lossless).
// - Dominant primary match -> full linear depth (up to 11/7/5 draft tokens on N=12/8/6).
// - Competing suffix continuations -> Trie-merged branching tree covering primary + alternative branch(es).
inline SpecTreeTopology build_lookup_spec_tree(int32_t root_tok, int pos0, int target_n,
                                               const PromptLookupCandidate* cands, int n_cands) {
    SpecTreeTopology tr;
    const int eff_n = (target_n >= 12) ? 12 : ((target_n >= 8) ? 8 : 6);
    tr.n_nodes = 1;
    tr.target_n = eff_n;
    tr.tok[0] = root_tok;
    tr.par[0] = -1;
    tr.dep[0] = 0;

    if (!cands || n_cands <= 0) {
        tr.is_gen_tree = (eff_n > 6);
        tr.build_derived(pos0);
        return tr;
    }

    uint8_t off_diag[SpecTreeTopology::kMaxNodes]{};
    // Hardware dsv41_kv_row_copy_gaudi2.c pair-list mode supports at most 6 off-diagonal (slot != depth)
    // KV relocations per committed path (primary contiguous spine slot == depth uses 0 moves up to depth 11!).
    static constexpr uint8_t kMaxOffDiagMoves = 6;

    auto find_or_insert = [&](int parent, int32_t tok) -> int {
        for (int c = parent + 1; c < tr.n_nodes; ++c) {
            if (int(tr.par[c]) == parent && tr.tok[c] == tok) return c;
        }
        if (tr.n_nodes >= eff_n) return -1;
        const int idx = tr.n_nodes;
        const uint8_t dep = uint8_t(tr.dep[parent] + 1);
        const uint8_t od = uint8_t(off_diag[parent] + ((idx != int(dep)) ? 1u : 0u));
        if (od > kMaxOffDiagMoves) return -1;
        ++tr.n_nodes;
        tr.tok[idx] = tok;
        tr.par[idx] = int8_t(parent);
        tr.dep[idx] = dep;
        off_diag[idx] = od;
        return idx;
    };

    const bool has_competitor =
        (n_cands >= 2) && (cands[1].draft_len > 0) &&
        (cands[1].match_len >= std::max(4, cands[0].match_len - 2));

    const int primary_cap = has_competitor
                                ? ((eff_n >= 12) ? 8 : ((eff_n >= 8) ? 5 : 4))
                                : (eff_n - 1);

    // 1. Insert primary branch up to primary_cap
    int p_tail = 0;
    const int p_init = std::min(cands[0].draft_len, primary_cap);
    for (int k = 0; k < p_init; ++k) {
        const int nxt = find_or_insert(p_tail, cands[0].draft[size_t(k)]);
        if (nxt < 0) break;
        p_tail = nxt;
    }

    // 2. Trie-merge competing candidates (sharing any common prefix with primary!)
    if (has_competitor || tr.n_nodes < eff_n) {
        for (int ci = 1; ci < n_cands && tr.n_nodes < eff_n; ++ci) {
            if (cands[ci].match_len < std::max(3, cands[0].match_len - 3) && tr.n_nodes > 1) continue;
            int cur = 0;
            const int lim = std::min(cands[ci].draft_len, eff_n - 1);
            for (int k = 0; k < lim && tr.n_nodes < eff_n; ++k) {
                const int nxt = find_or_insert(cur, cands[ci].draft[size_t(k)]);
                if (nxt < 0) break;
                cur = nxt;
            }
        }
    }

    // 3. If slots still remain, extend primary branch tail up to full eff_n
    for (int k = p_init; k < cands[0].draft_len && tr.n_nodes < eff_n; ++k) {
        const int nxt = find_or_insert(p_tail, cands[0].draft[size_t(k)]);
        if (nxt < 0) break;
        p_tail = nxt;
    }

    // 4. For N=6 linear chains, keep is_gen_tree=false (zero overhead linear verify);
    //    wide N=8/12 and any branching tree set is_gen_tree=true.
    tr.is_gen_tree = (!tr.is_linear_chain()) || (eff_n > 6);
    tr.build_derived(pos0);
    return tr;
}

// =================================================================================================
// W4.8 E6a-1: Pure Host RAM Super-PromptLookup (36.024 MiB flat ring, async SPSC write, lock-free
// read, strict Fail-Closed multi-tenant isolation & 1800s TTL zero-erasure; +0 B HBM, +0 B code_pool)
// =================================================================================================

// Unified local default shared bucket used ONLY when Authorization, X-G2M-Tenant, AND body["user"]
// are ALL empty/absent (maximizes single-user multi-Agent cross-session reuse).
inline constexpr uint64_t kDefaultLocalTenantKey = 0x47324D5F4C4F4341ULL;  // fixed non-zero default bucket sentinel

inline uint64_t compute_super_lookup_tenant_key(std::string_view auth,
                                                std::string_view x_tenant,
                                                std::string_view user) noexcept {
    if (auth.empty() && x_tenant.empty() && user.empty()) {
        return kDefaultLocalTenantKey;
    }
    auto mix_bytes = [](uint64_t h, std::string_view s) noexcept -> uint64_t {
        const uint64_t len = uint64_t(s.size());
        for (int b = 0; b < 8; ++b) {
            h ^= (len >> (b * 8)) & 0xffULL;
            h *= 0x100000001b3ULL;
        }
        for (unsigned char c : s) {
            h ^= uint64_t(c);
            h *= 0x100000001b3ULL;
        }
        h ^= 0xffULL;  // explicit NUL-domain field separator
        h *= 0x100000001b3ULL;
        return h;
    };
    uint64_t h = 0xcbf29ce484222325ULL;
    h = mix_bytes(h, auth);
    h = mix_bytes(h, x_tenant);
    h = mix_bytes(h, user);
    // SplitMix64 avalanche finalizer
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    if (h == 0ULL || h == kDefaultLocalTenantKey) {
        h ^= 0x9e3779b97f4a7c15ULL;
        if (h == 0ULL || h == kDefaultLocalTenantKey) h = 1ULL;
    }
    return h;
}

class SuperPromptLookupPool {
public:
    static constexpr size_t kCorpusCap = 4u * 1024u * 1024u;        // 4M int32_t = 16.000 MiB
    static constexpr size_t kCorpusMask = kCorpusCap - 1u;
    static constexpr size_t kHeadSize = 1u * 1024u * 1024u;         // 1M uint32_t = 4.000 MiB
    static constexpr size_t kHeadMask = kHeadSize - 1u;
    static constexpr size_t kSegTokens = 4096u;                     // 4096 tokens/segment
    static constexpr size_t kSegShift = 12u;
    static constexpr size_t kNumSegs = kCorpusCap / kSegTokens;     // 1024 segments
    static constexpr size_t kSafetyGapTokens = 65536u;              // 64K write-ahead safety gap
    static constexpr uint32_t kMaxCrossProbe = 64u;                 // <5 us worst-case lock-free probe
    static constexpr int kMinMatch = 6;
    static constexpr int kMaxMatch = 16;
    static constexpr size_t kQueueCap = 64u;                        // bounded SPSC queue, drop-on-full
    static constexpr uint64_t kDefaultTtlNs = 1800ULL * 1000000000ULL;  // 1800s (30 min)
    static constexpr uint32_t kNullPos = 0xffffffffu;
    static constexpr int32_t kEmptyTok = -1;

    struct SegMeta {
        std::atomic<uint64_t> tenant_key{0};
        std::atomic<uint64_t> expire_ns{0};
        std::atomic<uint64_t> session_uid{0};
    };
    static_assert(sizeof(SegMeta) == 24u, "SegMeta must remain 24 bytes (24 KiB for 1024 segs)");
    static_assert(sizeof(std::atomic<int32_t>) == 4u, "atomic<int32_t> must be 4 bytes");
    static_assert(sizeof(std::atomic<uint32_t>) == 4u, "atomic<uint32_t> must be 4 bytes");

    static constexpr size_t static_memory_bytes() noexcept {
        return kCorpusCap * sizeof(int32_t) +
               kHeadSize * sizeof(uint32_t) +
               kCorpusCap * sizeof(uint32_t) +
               kNumSegs * sizeof(SegMeta);  // 37,773,312 B = 36.024 MiB
    }

    static uint64_t monotonic_now_ns() noexcept {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count());
    }

    SuperPromptLookupPool() = default;
    ~SuperPromptLookupPool() { stop(); }

    SuperPromptLookupPool(const SuperPromptLookupPool&) = delete;
    SuperPromptLookupPool& operator=(const SuperPromptLookupPool&) = delete;

    bool active() const noexcept { return allocated_.load(std::memory_order_acquire); }

    void start() {
        ensure_allocated();
        bool expected = false;
        if (!running_.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;
        stop_req_.store(false, std::memory_order_release);
        worker_ = std::thread([this]() { worker_loop(); });
    }

    void stop() {
        if (!running_.exchange(false, std::memory_order_acq_rel)) return;
        {
            std::lock_guard<std::mutex> lk(wake_mu_);
            stop_req_.store(true, std::memory_order_release);
        }
        wake_cv_.notify_one();
        if (worker_.joinable()) worker_.join();
    }

    // Deterministic test initializer (allocates ring without spawning background thread).
    void init_sync_for_test() {
        stop();
        ensure_allocated();
    }

    // Non-blocking SPSC enqueue: drops immediately when bounded ring (cap=64) is full so
    // the scheduler loop NEVER stalls or backpressures.
    bool enqueue_async(uint64_t tenant_key, uint64_t session_uid,
                       const int32_t* toks, size_t n,
                       uint64_t ttl_ns = kDefaultTtlNs, uint64_t now_ns = 0) {
        if (!active() || tenant_key == 0ULL || !toks || n < size_t(kMinMatch + 1)) return false;
        const uint64_t tail = q_tail_.load(std::memory_order_relaxed);
        const uint64_t head = q_head_.load(std::memory_order_acquire);
        if ((tail - head) >= kQueueCap) {
            dropped_enqueues_.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        const size_t max_job_toks = kCorpusCap - kSafetyGapTokens - kSegTokens;
        const size_t keep = std::min(n, max_job_toks);
        const int32_t* src = toks + (n - keep);

        EnqueueJob& slot = queue_[size_t(tail % kQueueCap)];
        slot.tenant_key = tenant_key;
        slot.session_uid = session_uid;
        slot.ttl_ns = (ttl_ns > 0ULL) ? ttl_ns : kDefaultTtlNs;
        slot.enqueue_now_ns = now_ns;
        slot.tokens.assign(src, src + keep);

        q_tail_.store(tail + 1ULL, std::memory_order_release);
        enqueued_total_.fetch_add(1, std::memory_order_relaxed);
        if (running_.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(wake_mu_);
            wake_cv_.notify_one();
        }
        return true;
    }

    // Lock-free cross-session 6..16-gram reader (<5 us worst-case, Fail-Closed tenant & TTL).
    int try_match_candidates(const int32_t* query, size_t query_len, uint64_t tenant_key,
                             int min_match, int max_k,
                             PromptLookupCandidate* out_cands, int max_cands,
                             uint64_t exclude_session_uid = 0ULL,
                             uint64_t now_ns = 0ULL) const noexcept {
        if (!active() || tenant_key == 0ULL || !query || query_len < size_t(kMinMatch) ||
            !out_cands || max_cands <= 0 || max_k <= 0) {
            return 0;
        }
        const uint64_t cur_ns = (now_ns != 0ULL) ? now_ns : monotonic_now_ns();
        const int req = std::max(min_match, kMinMatch);
        if (query_len < size_t(req)) return 0;

        const uint64_t pub_tail = published_tail_pos_.load(std::memory_order_acquire);
        const uint64_t min_valid = min_valid_pos_.load(std::memory_order_acquire);
        if (pub_tail < min_valid + size_t(req)) return 0;

        const int32_t* q6 = query + (query_len - 6u);
        for (int i = 0; i < 6; ++i) {
            if (q6[i] < 0) return 0;
        }
        const size_t h6 = hash6(q6[0], q6[1], q6[2], q6[3], q6[4], q6[5]) & kHeadMask;
        uint32_t p = head6_[h6].load(std::memory_order_acquire);
        if (p == kNullPos) return 0;

        const int k_clamped = std::min(max_k, PromptLookupDrafter::kMaxDraftK);
        const int cap = std::min(max_cands, 8);
        std::array<PromptLookupCandidate, 8> merged{};
        int count = 0;

        auto seg_ok = [&](uint64_t pos) noexcept -> bool {
            const size_t seg = size_t((pos >> kSegShift) & (kNumSegs - 1u));
            const uint64_t tk = seg_meta_[seg].tenant_key.load(std::memory_order_acquire);
            if (tk != tenant_key) return false;
            const uint64_t exp = seg_meta_[seg].expire_ns.load(std::memory_order_relaxed);
            if (cur_ns >= exp) return false;
            if (exclude_session_uid != 0ULL &&
                seg_meta_[seg].session_uid.load(std::memory_order_relaxed) == exclude_session_uid) {
                return false;
            }
            return true;
        };

        uint32_t probes = 0;
        while (p != kNullPos && probes < kMaxCrossProbe) {
            ++probes;
            const uint64_t pos = uint64_t(p);
            if (pos < min_valid || pos < 5ULL) break;

            const uint32_t nxt = prev6_[size_t(pos & kCorpusMask)].load(std::memory_order_relaxed);
            if (pos < pub_tail && seg_ok(pos) && seg_ok(pos - 5ULL)) {
                bool eq6 = true;
                for (int i = 0; i < 6; ++i) {
                    const int32_t ct = corpus_ring_[size_t((pos - 5ULL + uint64_t(i)) & kCorpusMask)]
                                           .load(std::memory_order_relaxed);
                    if (ct != q6[i]) {
                        eq6 = false;
                        break;
                    }
                }
                if (eq6) {
                    int mlen = 6;
                    const int max_m = std::min<int>(kMaxMatch, int(query_len));
                    while (mlen < max_m && pos >= uint64_t(mlen) && (pos - uint64_t(mlen)) >= min_valid) {
                        const uint64_t bpos = pos - uint64_t(mlen);
                        if (!seg_ok(bpos)) break;
                        const int32_t ct = corpus_ring_[size_t(bpos & kCorpusMask)].load(std::memory_order_relaxed);
                        if (ct < 0 || ct != query[query_len - 1u - size_t(mlen)]) break;
                        ++mlen;
                    }
                    if (mlen >= req) {
                        PromptLookupCandidate cand{};
                        cand.match_len = mlen;
                        cand.match_pos = size_t(pos);
                        int avail = 0;
                        for (int d = 0; d < k_clamped; ++d) {
                            const uint64_t cpos = pos + 1ULL + uint64_t(d);
                            if (cpos >= pub_tail || !seg_ok(cpos)) break;
                            const int32_t ct = corpus_ring_[size_t(cpos & kCorpusMask)].load(std::memory_order_relaxed);
                            if (ct < 0) break;
                            cand.draft[size_t(d)] = ct;
                            ++avail;
                        }
                        // Re-verify metadata & ring min_valid AFTER reading tokens (atomic against wrap/TTL zero-erase).
                        const uint64_t min_after = min_valid_pos_.load(std::memory_order_acquire);
                        const bool still_valid =
                            (avail > 0) &&
                            (pos >= min_after + uint64_t(mlen - 1)) &&
                            seg_ok(pos - uint64_t(mlen - 1)) &&
                            seg_ok(pos) &&
                            seg_ok(pos + uint64_t(avail));
                        if (still_valid) {
                            cand.avail = avail;
                            cand.draft_len = avail;
                            bool dup = false;
                            for (int i = 0; i < count; ++i) {
                                if (merged[size_t(i)].draft_len == cand.draft_len) {
                                    bool same = true;
                                    for (int k = 0; k < cand.draft_len; ++k) {
                                        if (merged[size_t(i)].draft[size_t(k)] != cand.draft[size_t(k)]) {
                                            same = false;
                                            break;
                                        }
                                    }
                                    if (same) {
                                        if (cand.match_len > merged[size_t(i)].match_len) merged[size_t(i)] = cand;
                                        dup = true;
                                        break;
                                    }
                                }
                            }
                            if (!dup) {
                                if (count < cap) {
                                    merged[size_t(count++)] = cand;
                                } else {
                                    int worst = 0;
                                    for (int i = 1; i < count; ++i) {
                                        if (merged[size_t(i)].match_len < merged[size_t(worst)].match_len ||
                                            (merged[size_t(i)].match_len == merged[size_t(worst)].match_len &&
                                             merged[size_t(i)].draft_len < merged[size_t(worst)].draft_len)) {
                                            worst = i;
                                        }
                                    }
                                    if (cand.match_len > merged[size_t(worst)].match_len ||
                                        (cand.match_len == merged[size_t(worst)].match_len &&
                                         cand.draft_len > merged[size_t(worst)].draft_len)) {
                                        merged[size_t(worst)] = cand;
                                    }
                                }
                            }
                            if (count >= cap && merged[0].match_len >= kMaxMatch && merged[0].draft_len >= k_clamped) {
                                break;
                            }
                        }
                    }
                }
            }
            if (nxt == kNullPos || nxt >= p) break;
            p = nxt;
        }

        if (count <= 0) return 0;
        for (int i = 1; i < count; ++i) {
            PromptLookupCandidate key = merged[size_t(i)];
            int j = i - 1;
            while (j >= 0 &&
                   (key.match_len > merged[size_t(j)].match_len ||
                    (key.match_len == merged[size_t(j)].match_len && key.draft_len > merged[size_t(j)].draft_len) ||
                    (key.match_len == merged[size_t(j)].match_len && key.draft_len == merged[size_t(j)].draft_len &&
                     key.match_pos > merged[size_t(j)].match_pos))) {
                merged[size_t(j + 1)] = merged[size_t(j)];
                --j;
            }
            merged[size_t(j + 1)] = key;
        }
        for (int i = 0; i < count; ++i) out_cands[i] = merged[size_t(i)];
        return count;
    }

    // Synchronous test helpers (call only when background thread is stopped via init_sync_for_test()).
    size_t drain_sync_for_test(uint64_t now_ns = 0ULL) {
        size_t done = 0;
        while (drain_one_job(now_ns)) ++done;
        return done;
    }

    size_t sweep_expired_for_test(uint64_t now_ns) { return sweep_expired_locked(now_ns); }

    int32_t debug_corpus_at(size_t idx) const noexcept {
        if (!active() || idx >= kCorpusCap) return kEmptyTok;
        return corpus_ring_[idx].load(std::memory_order_relaxed);
    }

    uint64_t debug_seg_tenant(size_t seg) const noexcept {
        if (seg >= kNumSegs) return 0ULL;
        return seg_meta_[seg].tenant_key.load(std::memory_order_acquire);
    }

    uint64_t dropped_enqueues() const noexcept { return dropped_enqueues_.load(std::memory_order_relaxed); }
    uint64_t enqueued_total() const noexcept { return enqueued_total_.load(std::memory_order_relaxed); }
    uint64_t expired_erased_segs() const noexcept { return expired_erased_segs_.load(std::memory_order_relaxed); }
    uint64_t published_tail_pos() const noexcept { return published_tail_pos_.load(std::memory_order_acquire); }

private:
    struct EnqueueJob {
        uint64_t tenant_key = 0;
        uint64_t session_uid = 0;
        uint64_t ttl_ns = kDefaultTtlNs;
        uint64_t enqueue_now_ns = 0;
        std::vector<int32_t> tokens;
    };

    static inline uint64_t hash6(int32_t t0, int32_t t1, int32_t t2,
                                 int32_t t3, int32_t t4, int32_t t5) noexcept {
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        auto mix = [&](int32_t v) noexcept {
            h ^= uint64_t(uint32_t(v)) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h *= 0xbf58476d1ce4e5b9ULL;
        };
        mix(t0); mix(t1); mix(t2); mix(t3); mix(t4); mix(t5);
        h ^= h >> 30;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        return h;
    }

    void ensure_allocated() {
        if (allocated_.load(std::memory_order_acquire)) return;
        corpus_ring_ = std::make_unique<std::atomic<int32_t>[]>(kCorpusCap);
        head6_ = std::make_unique<std::atomic<uint32_t>[]>(kHeadSize);
        prev6_ = std::make_unique<std::atomic<uint32_t>[]>(kCorpusCap);
        for (size_t i = 0; i < kCorpusCap; ++i) {
            corpus_ring_[i].store(kEmptyTok, std::memory_order_relaxed);
            prev6_[i].store(kNullPos, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < kHeadSize; ++i) {
            head6_[i].store(kNullPos, std::memory_order_relaxed);
        }
        for (size_t s = 0; s < kNumSegs; ++s) {
            seg_meta_[s].tenant_key.store(0ULL, std::memory_order_relaxed);
            seg_meta_[s].expire_ns.store(0ULL, std::memory_order_relaxed);
            seg_meta_[s].session_uid.store(0ULL, std::memory_order_relaxed);
        }
        write_pos_ = 0ULL;
        min_valid_pos_.store(0ULL, std::memory_order_relaxed);
        published_tail_pos_.store(0ULL, std::memory_order_relaxed);
        allocated_.store(true, std::memory_order_release);
    }

    void reset_ring_locked() {
        for (size_t s = 0; s < kNumSegs; ++s) {
            seg_meta_[s].tenant_key.store(0ULL, std::memory_order_release);
            seg_meta_[s].expire_ns.store(0ULL, std::memory_order_release);
            seg_meta_[s].session_uid.store(0ULL, std::memory_order_relaxed);
        }
        published_tail_pos_.store(0ULL, std::memory_order_release);
        min_valid_pos_.store(0ULL, std::memory_order_release);
        for (size_t i = 0; i < kHeadSize; ++i) {
            head6_[i].store(kNullPos, std::memory_order_relaxed);
        }
        for (size_t i = 0; i < kCorpusCap; ++i) {
            corpus_ring_[i].store(kEmptyTok, std::memory_order_relaxed);
            prev6_[i].store(kNullPos, std::memory_order_relaxed);
        }
        write_pos_ = 0ULL;
    }

    size_t sweep_expired_locked(uint64_t now_ns) {
        size_t erased = 0;
        for (size_t s = 0; s < kNumSegs; ++s) {
            const uint64_t tk = seg_meta_[s].tenant_key.load(std::memory_order_relaxed);
            if (tk == 0ULL) continue;
            const uint64_t exp = seg_meta_[s].expire_ns.load(std::memory_order_relaxed);
            if (now_ns >= exp) {
                seg_meta_[s].tenant_key.store(0ULL, std::memory_order_release);
                seg_meta_[s].expire_ns.store(0ULL, std::memory_order_release);
                seg_meta_[s].session_uid.store(0ULL, std::memory_order_relaxed);
                const size_t base = s << kSegShift;
                for (size_t i = 0; i < kSegTokens; ++i) {
                    corpus_ring_[base + i].store(kEmptyTok, std::memory_order_relaxed);
                }
                ++erased;
            }
        }
        if (erased > 0) {
            expired_erased_segs_.fetch_add(uint64_t(erased), std::memory_order_relaxed);
        }
        return erased;
    }

    bool drain_one_job(uint64_t override_now_ns = 0ULL) {
        const uint64_t head = q_head_.load(std::memory_order_relaxed);
        const uint64_t tail = q_tail_.load(std::memory_order_acquire);
        if (head == tail) return false;

        EnqueueJob job = std::move(queue_[size_t(head % kQueueCap)]);
        queue_[size_t(head % kQueueCap)].tokens.clear();
        q_head_.store(head + 1ULL, std::memory_order_release);

        if (job.tenant_key == 0ULL || job.tokens.size() < size_t(kMinMatch + 1)) return true;

        const uint64_t now_ns = (override_now_ns != 0ULL)
                                    ? override_now_ns
                                    : ((job.enqueue_now_ns != 0ULL) ? job.enqueue_now_ns : monotonic_now_ns());
        const uint64_t expire_ns = (job.ttl_ns > UINT64_MAX - now_ns) ? UINT64_MAX : (now_ns + job.ttl_ns);

        const size_t n = job.tokens.size();
        const size_t padded_len = (n + kSegTokens - 1u) & ~(kSegTokens - 1u);
        uint64_t seg_base = (write_pos_ + kSegTokens - 1ULL) & ~(uint64_t(kSegTokens) - 1ULL);
        if (seg_base + uint64_t(padded_len) + uint64_t(kSafetyGapTokens) >= 0xFE000000ULL) {
            reset_ring_locked();
            seg_base = 0ULL;
        }

        for (size_t seg_off = 0; seg_off < padded_len; seg_off += kSegTokens) {
            const uint64_t s_base = seg_base + uint64_t(seg_off);
            const uint64_t s_end = s_base + uint64_t(kSegTokens);

            // 1. Advance min_valid_pos_ keeping >=64K write-ahead safety gap from readers.
            const uint64_t need_min =
                (s_end + uint64_t(kSafetyGapTokens) > uint64_t(kCorpusCap))
                    ? (s_end + uint64_t(kSafetyGapTokens) - uint64_t(kCorpusCap))
                    : 0ULL;
            const uint64_t prev_min = min_valid_pos_.load(std::memory_order_relaxed);
            if (need_min > prev_min) {
                min_valid_pos_.store(need_min, std::memory_order_release);
                for (uint64_t p = prev_min; p < need_min; p += uint64_t(kSegTokens)) {
                    const size_t inv_seg = size_t((p >> kSegShift) & (kNumSegs - 1u));
                    seg_meta_[inv_seg].tenant_key.store(0ULL, std::memory_order_release);
                    seg_meta_[inv_seg].expire_ns.store(0ULL, std::memory_order_release);
                    seg_meta_[inv_seg].session_uid.store(0ULL, std::memory_order_relaxed);
                }
            }

            // 2. Invalidate target segment before overwriting corpus_ring_ / prev6_.
            const size_t seg_idx = size_t((s_base >> kSegShift) & (kNumSegs - 1u));
            seg_meta_[seg_idx].tenant_key.store(0ULL, std::memory_order_release);
            seg_meta_[seg_idx].expire_ns.store(0ULL, std::memory_order_release);
            seg_meta_[seg_idx].session_uid.store(0ULL, std::memory_order_relaxed);

            // 3. Populate corpus_ring_ for this segment (pad tail with kEmptyTok).
            const size_t chunk_len = (seg_off < n) ? std::min<size_t>(kSegTokens, n - seg_off) : 0u;
            for (size_t i = 0; i < chunk_len; ++i) {
                const int32_t tk = job.tokens[seg_off + i];
                corpus_ring_[size_t((s_base + uint64_t(i)) & kCorpusMask)]
                    .store((tk >= 0) ? tk : kEmptyTok, std::memory_order_relaxed);
            }
            for (size_t i = chunk_len; i < kSegTokens; ++i) {
                corpus_ring_[size_t((s_base + uint64_t(i)) & kCorpusMask)]
                    .store(kEmptyTok, std::memory_order_relaxed);
                prev6_[size_t((s_base + uint64_t(i)) & kCorpusMask)]
                    .store(kNullPos, std::memory_order_relaxed);
            }

            // 4. Publish segment metadata & published_tail_pos_ BEFORE exposing new head6_ pointers.
            seg_meta_[seg_idx].session_uid.store(job.session_uid, std::memory_order_relaxed);
            seg_meta_[seg_idx].expire_ns.store(expire_ns, std::memory_order_relaxed);
            seg_meta_[seg_idx].tenant_key.store(job.tenant_key, std::memory_order_release);
            published_tail_pos_.store(s_end, std::memory_order_release);

            // 5. Link 6-gram hash chains for all valid 6-grams ending in this segment.
            for (size_t i = 0; i < chunk_len; ++i) {
                const size_t doc_idx = seg_off + i;
                const uint64_t abs_p = s_base + uint64_t(i);
                const size_t ring_idx = size_t(abs_p & kCorpusMask);
                if (doc_idx >= 5u) {
                    const int32_t t0 = job.tokens[doc_idx - 5u];
                    const int32_t t1 = job.tokens[doc_idx - 4u];
                    const int32_t t2 = job.tokens[doc_idx - 3u];
                    const int32_t t3 = job.tokens[doc_idx - 2u];
                    const int32_t t4 = job.tokens[doc_idx - 1u];
                    const int32_t t5 = job.tokens[doc_idx];
                    if (t0 >= 0 && t1 >= 0 && t2 >= 0 && t3 >= 0 && t4 >= 0 && t5 >= 0) {
                        const size_t h6 = hash6(t0, t1, t2, t3, t4, t5) & kHeadMask;
                        const uint32_t old_h = head6_[h6].load(std::memory_order_relaxed);
                        prev6_[ring_idx].store(old_h, std::memory_order_relaxed);
                        head6_[h6].store(uint32_t(abs_p), std::memory_order_release);
                    } else {
                        prev6_[ring_idx].store(kNullPos, std::memory_order_relaxed);
                    }
                } else {
                    prev6_[ring_idx].store(kNullPos, std::memory_order_relaxed);
                }
            }
            write_pos_ = s_end;
        }
        return true;
    }

    void worker_loop() {
        uint64_t last_sweep_ns = monotonic_now_ns();
        for (;;) {
            while (drain_one_job()) {
                if (stop_req_.load(std::memory_order_acquire)) break;
            }
            const uint64_t now_ns = monotonic_now_ns();
            if (now_ns - last_sweep_ns >= 1000000000ULL) {  // sweep expired TTL segments every 1s
                sweep_expired_locked(now_ns);
                last_sweep_ns = now_ns;
            }
            if (stop_req_.load(std::memory_order_acquire)) break;
            std::unique_lock<std::mutex> lk(wake_mu_);
            wake_cv_.wait_for(lk, std::chrono::milliseconds(200), [&]() {
                return stop_req_.load(std::memory_order_acquire) ||
                       (q_head_.load(std::memory_order_relaxed) != q_tail_.load(std::memory_order_acquire));
            });
            if (stop_req_.load(std::memory_order_acquire)) break;
        }
    }

    std::unique_ptr<std::atomic<int32_t>[]> corpus_ring_;
    std::unique_ptr<std::atomic<uint32_t>[]> head6_;
    std::unique_ptr<std::atomic<uint32_t>[]> prev6_;
    std::array<SegMeta, kNumSegs> seg_meta_{};

    uint64_t write_pos_ = 0ULL;
    std::atomic<uint64_t> min_valid_pos_{0ULL};
    std::atomic<uint64_t> published_tail_pos_{0ULL};
    std::atomic<bool> allocated_{false};

    std::array<EnqueueJob, kQueueCap> queue_{};
    std::atomic<uint64_t> q_head_{0ULL};
    std::atomic<uint64_t> q_tail_{0ULL};
    std::atomic<uint64_t> dropped_enqueues_{0ULL};
    std::atomic<uint64_t> enqueued_total_{0ULL};
    std::atomic<uint64_t> expired_erased_segs_{0ULL};

    std::atomic<bool> running_{false};
    std::atomic<bool> stop_req_{false};
    std::mutex wake_mu_;
    std::condition_variable wake_cv_;
    std::thread worker_;
};

}  // namespace g2m
