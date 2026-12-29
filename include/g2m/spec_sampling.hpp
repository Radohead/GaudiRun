#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace g2m {

struct DraftSparseDist {
    std::vector<std::pair<int32_t, float>> entries;  // normalized probs sorted by token_id

    void build_from_filtered(const std::vector<std::pair<float, int32_t>>& probs, double sum, size_t keep) {
        entries.clear();
        if (keep == 0 || sum <= 0.0) return;
        entries.reserve(keep);
        const double inv_s = 1.0 / sum;
        for (size_t i = 0; i < keep; ++i) {
            entries.emplace_back(probs[i].second, float(double(probs[i].first) * inv_s));
        }
        std::sort(entries.begin(), entries.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
    }

    double prob(int32_t tok) const {
        auto it = std::lower_bound(entries.begin(), entries.end(), tok,
                                   [](const auto& e, int32_t t) { return e.first < t; });
        return (it != entries.end() && it->first == tok) ? double(it->second) : 0.0;
    }
};

// Shared min_p + top_k + top_p truncation over an unnormalized candidate list `{exp((logit-max)/T), token_id}`.
// Strict NC-4 ordering: min_p -> top_k -> top_p (penalties and temperature applied prior to this call).
inline void finish_filtered_dist(std::vector<std::pair<float, int32_t>>& probs, double sum,
                                 int top_k, float top_p,
                                 double& out_sum, size_t& out_keep,
                                 float min_p = 0.0f) {
    if (probs.empty() || sum <= 0.0) {
        out_sum = 0.0;
        out_keep = 0;
        return;
    }
    if (min_p > 0.0f) {
        const float clamped_min_p = std::min(min_p, 1.0f);
        float p_max = 0.0f;
        for (const auto& pr : probs) {
            if (pr.first > p_max) p_max = pr.first;
        }
        const float min_thr = clamped_min_p * p_max;
        size_t wr = 0;
        double new_sum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            if (probs[i].first >= min_thr) {
                probs[wr++] = probs[i];
                new_sum += double(probs[i].first);
            }
        }
        if (wr == 0u) {
            // Defensive tie safety (e.g. NaN/denormal): keep the max element.
            size_t best_i = 0;
            for (size_t i = 1; i < probs.size(); ++i) {
                if (probs[i].first > probs[best_i].first ||
                    (probs[i].first == probs[best_i].first && probs[i].second < probs[best_i].second)) {
                    best_i = i;
                }
            }
            probs[0] = probs[best_i];
            wr = 1u;
            new_sum = double(probs[0].first);
        }
        probs.resize(wr);
        sum = new_sum;
    }
    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    if (top_k > 0 && size_t(top_k) < probs.size() && probs.size() > 256) {
        std::nth_element(probs.begin(), probs.begin() + top_k, probs.end(), cmp);
        probs.resize(size_t(top_k));
    }
    std::sort(probs.begin(), probs.end(), cmp);

    size_t keep = probs.size();
    if (top_k > 0 && size_t(top_k) <= keep) {
        keep = size_t(top_k);
        sum = 0.0;
        for (size_t i = 0; i < keep; ++i) sum += probs[i].first;
    }
    if (top_p > 0.0f && top_p < 1.0f && sum > 0.0 && keep > 1) {
        double cum = 0.0;
        const double thr = double(top_p) * sum;
        size_t new_keep = keep;
        for (size_t i = 0; i < keep; ++i) {
            cum += probs[i].first;
            if (cum >= thr) { new_keep = i + 1; break; }
        }
        keep = new_keep;
        sum = cum;
    }
    out_sum = sum;
    out_keep = keep;
}

// NC-4: Mathematically exact sparse top-K exemption predicate for partitioned hardware top-K verify.
// Every omitted token has raw logit <= worst_part_min. When no penalties mutate raw logits:
//   1. top_k exact exemption: if >= top_k allowed candidates are strictly above worst_part_min,
//      no omitted token can enter top_k (provably p == 0 for every omitted token).
//   2. min_p exact exemption: if exp((worst_part_min - ref_max) / T) < min_p * (1 - 1e-6),
//      every omitted token is strictly below min_p * p_max (provably eliminated by min_p).
inline bool sparse_topk_exact_exempt(int top_k,
                                     float min_p,
                                     bool has_penalties,
                                     int n_strictly_above,
                                     double tail_rel) noexcept {
    if (has_penalties) return false;
    if (top_k > 0 && n_strictly_above >= top_k) return true;
    if (min_p > 0.0f && tail_rel < double(min_p) * (1.0 - 1.0e-6)) return true;
    return false;
}

// NC-4: Model-agnostic repetition / presence / frequency penalty parameters & per-slot token history (+0 B HBM).
struct SamplingPenaltyParams {
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;

    bool has_penalties() const noexcept {
        return std::fabs(repetition_penalty - 1.0f) > 1e-5f ||
               std::fabs(presence_penalty) > 1e-5f ||
               std::fabs(frequency_penalty) > 1e-5f;
    }
    // Returns true if any active penalty can increase a token's logit (invalidating raw upper bounds).
    bool can_boost_logits() const noexcept {
        return (repetition_penalty < 1.0f - 1e-5f) ||
               (presence_penalty < -1e-5f) ||
               (frequency_penalty < -1e-5f);
    }
};

struct SamplingPenaltyHistory {
    std::unordered_set<int32_t> prompt_set;
    std::unordered_map<int32_t, int> gen_counts;

    void clear() {
        prompt_set.clear();
        gen_counts.clear();
    }
    void add_prompt_tokens(const int32_t* ids, size_t n) {
        if (!ids || n == 0u) return;
        if (prompt_set.empty()) prompt_set.reserve(std::min<size_t>(n, 4096u));
        for (size_t i = 0; i < n; ++i) prompt_set.insert(ids[i]);
    }
    void reset_with_prompt(const int32_t* ids, size_t n) {
        clear();
        add_prompt_tokens(ids, n);
    }
    void add_gen(int32_t tok) {
        if (tok >= 0) ++gen_counts[tok];
    }
    bool empty() const noexcept { return prompt_set.empty() && gen_counts.empty(); }
};

inline float apply_penalty_to_token(float v,
                                    int32_t tid,
                                    const SamplingPenaltyParams& pen,
                                    const SamplingPenaltyHistory* hist,
                                    const int32_t* extra_toks = nullptr,
                                    size_t n_extra = 0u) {
    if (!hist || !pen.has_penalties() || !std::isfinite(v)) return v;
    const bool do_rp = std::fabs(pen.repetition_penalty - 1.0f) > 1e-5f;
    const bool do_pf = std::fabs(pen.presence_penalty) > 1e-5f || std::fabs(pen.frequency_penalty) > 1e-5f;
    int extra_cnt = 0;
    for (size_t k = 0; k < n_extra; ++k) {
        if (extra_toks[k] == tid) ++extra_cnt;
    }
    auto git = hist->gen_counts.find(tid);
    const int gen_cnt = (git != hist->gen_counts.end()) ? git->second : 0;
    if (do_rp) {
        if (gen_cnt > 0 || extra_cnt > 0 || hist->prompt_set.find(tid) != hist->prompt_set.end()) {
            v = (v > 0.0f) ? (v / pen.repetition_penalty) : (v * pen.repetition_penalty);
        }
    }
    if (do_pf && (gen_cnt + extra_cnt > 0)) {
        v -= pen.frequency_penalty * float(gen_cnt + extra_cnt) + pen.presence_penalty;
    }
    return v;
}

inline void apply_penalties_to_span(float* logits,
                                    size_t vocab_size,
                                    const SamplingPenaltyParams& pen,
                                    const SamplingPenaltyHistory* hist,
                                    const int32_t* extra_toks = nullptr,
                                    size_t n_extra = 0u) {
    if (!logits || !hist || !pen.has_penalties()) return;
    const bool do_rp = std::fabs(pen.repetition_penalty - 1.0f) > 1e-5f;
    const bool do_pf = std::fabs(pen.presence_penalty) > 1e-5f || std::fabs(pen.frequency_penalty) > 1e-5f;

    auto apply_rp_one = [&](int32_t tid) {
        if (tid < 0 || size_t(tid) >= vocab_size) return;
        float& v = logits[size_t(tid)];
        if (std::isfinite(v)) {
            v = (v > 0.0f) ? (v / pen.repetition_penalty) : (v * pen.repetition_penalty);
        }
    };

    if (do_rp) {
        for (int32_t tid : hist->prompt_set) apply_rp_one(tid);
        for (const auto& kv : hist->gen_counts) {
            if (kv.second > 0 && hist->prompt_set.find(kv.first) == hist->prompt_set.end()) {
                apply_rp_one(kv.first);
            }
        }
        for (size_t k = 0; k < n_extra; ++k) {
            const int32_t tid = extra_toks[k];
            bool dup = (hist->prompt_set.find(tid) != hist->prompt_set.end()) ||
                       (hist->gen_counts.find(tid) != hist->gen_counts.end());
            for (size_t j = 0; !dup && j < k; ++j) {
                if (extra_toks[j] == tid) dup = true;
            }
            if (!dup) apply_rp_one(tid);
        }
    }

    if (do_pf) {
        for (const auto& kv : hist->gen_counts) {
            const int32_t tid = kv.first;
            if (kv.second <= 0 || tid < 0 || size_t(tid) >= vocab_size) continue;
            int total = kv.second;
            for (size_t k = 0; k < n_extra; ++k) {
                if (extra_toks[k] == tid) ++total;
            }
            float& v = logits[size_t(tid)];
            if (std::isfinite(v)) v -= pen.frequency_penalty * float(total) + pen.presence_penalty;
        }
        for (size_t k = 0; k < n_extra; ++k) {
            const int32_t tid = extra_toks[k];
            if (tid < 0 || size_t(tid) >= vocab_size) continue;
            if (hist->gen_counts.find(tid) != hist->gen_counts.end()) continue;
            bool seen_prev = false;
            for (size_t j = 0; j < k; ++j) {
                if (extra_toks[j] == tid) { seen_prev = true; break; }
            }
            if (seen_prev) continue;
            int cnt = 1;
            for (size_t j = k + 1; j < n_extra; ++j) {
                if (extra_toks[j] == tid) ++cnt;
            }
            float& v = logits[size_t(tid)];
            if (std::isfinite(v)) v -= pen.frequency_penalty * float(cnt) + pen.presence_penalty;
        }
    }
}

// NC-4: Mathematically lossless two-pass exact sparse sampler (`ATTEMPTS = [false, true]`).
// Pass 0 (`collect_all = false`): collects only candidates with exp((v - mx)/T) >= kFloor (1e-5),
// skips exp() on the ~99.8% low tail while maintaining an exact upper bound `omitted_cnt * kFloor`,
// and incrementally partial-sorts HEAD = 256 -> 1024 -> 4096 -> ...
// Returns `Pick::Certain` iff the cutoff / sampled token is mathematically invariant across the
// entire `[total_lo, total_hi]` interval; otherwise returns `Pick::Unsure` and retries Pass 1
// (`collect_all = true`), guaranteeing 100% bit-exact equivalence with full-vocab softmax + sort.
struct ExactTwoPassSampler {
    static constexpr float kFloor = 1.0e-5f;
    static constexpr float kFloorLogitSpan = 11.52f;  // > -ln(1e-5) = 11.512925f
    static constexpr float kZeroExpSpan = 88.5f;      // float32 exp(-88.5f) == 0.0f
    static constexpr size_t kInitialHead = 256u;

    enum class PickStatus : uint8_t { Certain, Unsure };

    struct Pick {
        PickStatus status = PickStatus::Unsure;
        int32_t token = 0;
    };

    static bool cand_cmp(const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) noexcept {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    }

    // Exact incremental HEAD partial-sort: extends sorted prefix `cands[0..sorted_end-1]` to `target_end`.
    static size_t ensure_sorted_prefix(std::vector<std::pair<float, int32_t>>& cands,
                                       size_t sorted_end,
                                       size_t target_end) {
        const size_t m = cands.size();
        if (target_end > m) target_end = m;
        if (target_end <= sorted_end) return sorted_end;
        if (target_end < m) {
            std::nth_element(cands.begin() + ptrdiff_t(sorted_end),
                             cands.begin() + ptrdiff_t(target_end),
                             cands.end(), cand_cmp);
        }
        std::sort(cands.begin() + ptrdiff_t(sorted_end),
                  cands.begin() + ptrdiff_t(target_end), cand_cmp);
        return target_end;
    }

    static bool build_filtered_dist(const float* logits,
                                    size_t n,
                                    float temperature,
                                    float min_p,
                                    int top_k,
                                    float top_p,
                                    std::vector<std::pair<float, int32_t>>& cands,
                                    double& out_sum,
                                    size_t& out_keep,
                                    bool* out_used_pass2 = nullptr) {
        cands.clear();
        out_sum = 0.0;
        out_keep = 0;
        if (out_used_pass2) *out_used_pass2 = false;
        if (!logits || n == 0u) return false;

        float mx = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        for (size_t i = 0; i < n; ++i) {
            const float v = logits[i];
            if (std::isfinite(v) && v > mx) {
                mx = v;
                best_id = int32_t(i);
            }
        }
        if (!std::isfinite(mx)) return false;

        if (temperature <= 1e-4f) {
            cands.emplace_back(1.0f, best_id);
            out_sum = 1.0;
            out_keep = 1u;
            return true;
        }

        const float inv_t = 1.0f / temperature;
        const float floor_cut = mx - kFloorLogitSpan * temperature;
        const float zero_cut = mx - kZeroExpSpan * temperature;
        const float clamped_min_p = (min_p > 0.0f) ? std::min(min_p, 1.0f) : 0.0f;

        static constexpr bool kAttempts[2] = {false, true};
        for (bool collect_all : kAttempts) {
            if (collect_all && out_used_pass2) *out_used_pass2 = true;
            cands.clear();
            double kept_sum = 0.0;
            size_t omitted_cnt = 0u;

            if (!collect_all) {
                for (size_t i = 0; i < n; ++i) {
                    const float v = logits[i];
                    if (v >= floor_cut) {
                        if (std::isfinite(v)) {
                            const float p = std::exp((v - mx) * inv_t);
                            if (p >= kFloor) {
                                cands.emplace_back(p, int32_t(i));
                                kept_sum += double(p);
                            } else if (p > 0.0f) {
                                ++omitted_cnt;
                            }
                        }
                    } else if (v >= zero_cut && std::isfinite(v)) {
                        ++omitted_cnt;
                    }
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const float v = logits[i];
                    if (v >= zero_cut && std::isfinite(v)) {
                        const float p = std::exp((v - mx) * inv_t);
                        if (p > 0.0f) {
                            cands.emplace_back(p, int32_t(i));
                            kept_sum += double(p);
                        }
                    }
                }
            }

            if (cands.empty() || kept_sum <= 0.0) {
                if (!collect_all) continue;
                cands.emplace_back(1.0f, best_id);
                out_sum = 1.0;
                out_keep = 1u;
                return true;
            }

            // Stage 1: min_p (strictly before top_k and top_p).
            if (clamped_min_p > 0.0f) {
                if (!collect_all && omitted_cnt > 0u && clamped_min_p < kFloor) {
                    continue;  // Pick::Unsure: omitted tail could satisfy p >= min_p
                }
                size_t wr = 0u;
                double new_sum = 0.0;
                for (size_t i = 0; i < cands.size(); ++i) {
                    if (cands[i].first >= clamped_min_p) {
                        cands[wr++] = cands[i];
                        new_sum += double(cands[i].first);
                    }
                }
                if (wr == 0u) {
                    cands.emplace_back(1.0f, best_id);
                    wr = 1u;
                    new_sum = 1.0;
                }
                cands.resize(wr);
                kept_sum = new_sum;
                omitted_cnt = 0u;  // min_p >= kFloor eliminates every omitted token!
            }

            // Stage 2: top_k.
            if (top_k > 0) {
                if (!collect_all && omitted_cnt > 0u && cands.size() < size_t(top_k)) {
                    continue;  // Pick::Unsure: omitted tokens belong in top_k
                }
                if (cands.size() > size_t(top_k)) {
                    std::nth_element(cands.begin(), cands.begin() + ptrdiff_t(top_k), cands.end(), cand_cmp);
                    cands.resize(size_t(top_k));
                }
                std::sort(cands.begin(), cands.end(), cand_cmp);
                kept_sum = 0.0;
                for (const auto& pr : cands) kept_sum += double(pr.first);
                omitted_cnt = 0u;
            }

            // Stage 3: top_p with incremental HEAD = 256 -> 1024 -> 4096 -> ...
            if (top_p > 0.0f && top_p < 1.0f && cands.size() > 1u) {
                const double omitted_ub = double(omitted_cnt) * double(kFloor);
                const double total_lo = (omitted_cnt > 0u) ? (kept_sum * (1.0 - 1.0e-11)) : kept_sum;
                const double total_hi = (omitted_cnt > 0u) ? ((kept_sum + omitted_ub) * (1.0 + 1.0e-11)) : kept_sum;
                const double thr_lo = double(top_p) * total_lo;
                const double thr_hi = double(top_p) * total_hi;

                size_t sorted_end = (top_k > 0) ? cands.size() : 0u;
                size_t head = kInitialHead;
                size_t scanned = 0u;
                double cum = 0.0;
                size_t m_lo = 0u;
                size_t m_hi = 0u;

                for (;;) {
                    if (sorted_end < cands.size()) {
                        sorted_end = ensure_sorted_prefix(cands, sorted_end, head);
                    }
                    while (scanned < sorted_end) {
                        cum += double(cands[scanned].first);
                        ++scanned;
                        if (m_lo == 0u && cum >= thr_lo) m_lo = scanned;
                        if (m_hi == 0u && cum >= thr_hi) { m_hi = scanned; break; }
                    }
                    if (m_hi != 0u) break;
                    if (sorted_end >= cands.size()) break;
                    head = (head <= cands.size() / 4u) ? (head * 4u) : cands.size();
                }

                if (!collect_all && omitted_cnt > 0u) {
                    if (m_lo == 0u || m_hi == 0u || m_lo != m_hi) {
                        continue;  // Pick::Unsure: cutoff straddles omitted tail mass
                    }
                }
                const size_t keep = (m_hi != 0u) ? m_hi : cands.size();
                out_keep = keep;
                out_sum = cum;
                return true;
            }

            // top_p >= 1.0f: full distribution requested -> Pass 0 only exact if omitted_cnt == 0.
            if (!collect_all && omitted_cnt > 0u) {
                continue;  // Pick::Unsure: caller needs complete support when top_p==1, top_k==0, min_p==0
            }
            if (top_k <= 0) {
                std::sort(cands.begin(), cands.end(), cand_cmp);
            }
            out_keep = cands.size();
            out_sum = kept_sum;
            return true;
        }
        return false;
    }

    static int32_t sample(const float* logits,
                          size_t n,
                          float temperature,
                          float min_p,
                          int top_k,
                          float top_p,
                          double u,
                          std::vector<std::pair<float, int32_t>>& cands,
                          bool* out_used_pass2 = nullptr) {
        if (out_used_pass2) *out_used_pass2 = false;
        if (!logits || n == 0u) return 0;

        float mx = -std::numeric_limits<float>::infinity();
        int32_t best_id = 0;
        for (size_t i = 0; i < n; ++i) {
            const float v = logits[i];
            if (std::isfinite(v) && v > mx) {
                mx = v;
                best_id = int32_t(i);
            }
        }
        if (!std::isfinite(mx) || temperature <= 1e-4f) return best_id;

        const double u_clamped = std::clamp(u, 0.0, 1.0 - 1.0e-16);
        const float inv_t = 1.0f / temperature;
        const float floor_cut = mx - kFloorLogitSpan * temperature;
        const float zero_cut = mx - kZeroExpSpan * temperature;
        const float clamped_min_p = (min_p > 0.0f) ? std::min(min_p, 1.0f) : 0.0f;

        static constexpr bool kAttempts[2] = {false, true};
        for (bool collect_all : kAttempts) {
            if (collect_all && out_used_pass2) *out_used_pass2 = true;
            cands.clear();
            double kept_sum = 0.0;
            size_t omitted_cnt = 0u;

            if (!collect_all) {
                for (size_t i = 0; i < n; ++i) {
                    const float v = logits[i];
                    if (v >= floor_cut) {
                        if (std::isfinite(v)) {
                            const float p = std::exp((v - mx) * inv_t);
                            if (p >= kFloor) {
                                cands.emplace_back(p, int32_t(i));
                                kept_sum += double(p);
                            } else if (p > 0.0f) {
                                ++omitted_cnt;
                            }
                        }
                    } else if (v >= zero_cut && std::isfinite(v)) {
                        ++omitted_cnt;
                    }
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    const float v = logits[i];
                    if (v >= zero_cut && std::isfinite(v)) {
                        const float p = std::exp((v - mx) * inv_t);
                        if (p > 0.0f) {
                            cands.emplace_back(p, int32_t(i));
                            kept_sum += double(p);
                        }
                    }
                }
            }

            if (cands.empty() || kept_sum <= 0.0) {
                if (!collect_all) continue;
                return best_id;
            }

            // Stage 1: min_p.
            if (clamped_min_p > 0.0f) {
                if (!collect_all && omitted_cnt > 0u && clamped_min_p < kFloor) {
                    continue;  // Pick::Unsure
                }
                size_t wr = 0u;
                double new_sum = 0.0;
                for (size_t i = 0; i < cands.size(); ++i) {
                    if (cands[i].first >= clamped_min_p) {
                        cands[wr++] = cands[i];
                        new_sum += double(cands[i].first);
                    }
                }
                if (wr == 0u) return best_id;
                cands.resize(wr);
                kept_sum = new_sum;
                omitted_cnt = 0u;
            }

            // Stage 2: top_k.
            if (top_k > 0) {
                if (!collect_all && omitted_cnt > 0u && cands.size() < size_t(top_k)) {
                    continue;  // Pick::Unsure
                }
                if (cands.size() > size_t(top_k)) {
                    std::nth_element(cands.begin(), cands.begin() + ptrdiff_t(top_k), cands.end(), cand_cmp);
                    cands.resize(size_t(top_k));
                }
                std::sort(cands.begin(), cands.end(), cand_cmp);
                kept_sum = 0.0;
                for (const auto& pr : cands) kept_sum += double(pr.first);
                omitted_cnt = 0u;
            }

            // Stage 3: top_p (or direct u-draw when top_p >= 1.0f) with incremental HEAD = 256 -> 1024 -> ...
            if (top_p > 0.0f && top_p < 1.0f && cands.size() > 1u) {
                const double omitted_ub = double(omitted_cnt) * double(kFloor);
                const double total_lo = (omitted_cnt > 0u) ? (kept_sum * (1.0 - 1.0e-11)) : kept_sum;
                const double total_hi = (omitted_cnt > 0u) ? ((kept_sum + omitted_ub) * (1.0 + 1.0e-11)) : kept_sum;
                const double thr_lo = double(top_p) * total_lo;
                const double thr_hi = double(top_p) * total_hi;

                size_t sorted_end = (top_k > 0) ? cands.size() : 0u;
                size_t head = kInitialHead;
                size_t scanned = 0u;
                double cum = 0.0;
                size_t m_lo = 0u;
                size_t m_hi = 0u;

                for (;;) {
                    if (sorted_end < cands.size()) {
                        sorted_end = ensure_sorted_prefix(cands, sorted_end, head);
                    }
                    while (scanned < sorted_end) {
                        cum += double(cands[scanned].first);
                        ++scanned;
                        if (m_lo == 0u && cum >= thr_lo) m_lo = scanned;
                        if (m_hi == 0u && cum >= thr_hi) { m_hi = scanned; break; }
                    }
                    if (m_hi != 0u) break;
                    if (sorted_end >= cands.size()) break;
                    head = (head <= cands.size() / 4u) ? (head * 4u) : cands.size();
                }

                if (!collect_all && omitted_cnt > 0u) {
                    if (m_lo == 0u || m_hi == 0u || m_lo != m_hi) {
                        continue;  // Pick::Unsure -> Pass 1
                    }
                }
                const size_t keep = (m_hi != 0u) ? m_hi : cands.size();
                double target = u_clamped * cum;
                int32_t picked = cands[0].second;
                for (size_t i = 0; i < keep; ++i) {
                    picked = cands[i].second;
                    target -= double(cands[i].first);
                    if (target <= 0.0) break;
                }
                return picked;
            }

            // Stage 3b: top_p >= 1.0f direct draw with exact Pick::Certain / Pick::Unsure interval test!
            const double omitted_ub = double(omitted_cnt) * double(kFloor);
            const double total_lo = (omitted_cnt > 0u) ? (kept_sum * (1.0 - 1.0e-11)) : kept_sum;
            const double total_hi = (omitted_cnt > 0u) ? ((kept_sum + omitted_ub) * (1.0 + 1.0e-11)) : kept_sum;
            const double target_lo = u_clamped * total_lo;
            const double target_hi = u_clamped * total_hi;

            size_t sorted_end = (top_k > 0) ? cands.size() : 0u;
            size_t head = kInitialHead;
            size_t scanned = 0u;
            double cum = 0.0;
            size_t idx_lo = SIZE_MAX;
            size_t idx_hi = SIZE_MAX;

            for (;;) {
                if (sorted_end < cands.size()) {
                    sorted_end = ensure_sorted_prefix(cands, sorted_end, head);
                }
                while (scanned < sorted_end) {
                    cum += double(cands[scanned].first);
                    if (idx_lo == SIZE_MAX && target_lo <= cum) idx_lo = scanned;
                    if (idx_hi == SIZE_MAX && target_hi <= cum) { idx_hi = scanned; break; }
                    ++scanned;
                }
                if (idx_hi != SIZE_MAX) break;
                if (sorted_end >= cands.size()) break;
                head = (head <= cands.size() / 4u) ? (head * 4u) : cands.size();
            }

            Pick pick{};
            if (omitted_cnt == 0u) {
                const size_t idx = (idx_hi != SIZE_MAX) ? idx_hi : (cands.size() - 1u);
                pick = Pick{PickStatus::Certain, cands[idx].second};
            } else if (idx_lo != SIZE_MAX && idx_hi != SIZE_MAX && idx_lo == idx_hi) {
                pick = Pick{PickStatus::Certain, cands[idx_lo].second};
            } else {
                pick = Pick{PickStatus::Unsure, 0};
            }
            if (pick.status == PickStatus::Certain) return pick.token;
            // Pick::Unsure (e.g. u landed in the < 1e-5 tail or straddled a boundary) -> Pass 1!
        }
        return best_id;
    }
};

// Exact lossless Leviathan et al. residual verification step given filtered target
// probabilities probs[0..keep-1] (unnormalized total `sum`) and proposed draft token `dk`.
// - If q_dist != nullptr && !q_dist->entries.empty(): accepts dk with min(1, p(dk)/q(dk));
//   else samples residual ~ max(0, p(x) - q(x)).
// - If q_dist == nullptr or q_dist->entries.empty(): Dirac proposal q(dk)=1
//   (MTP argmax / Prompt Lookup deterministic draft / empty-table fail-safe).
inline bool leviathan_verify_step(const std::vector<std::pair<float, int32_t>>& probs, double sum, size_t keep,
                                  int32_t dk, const DraftSparseDist* q_dist, std::mt19937_64& rng,
                                  int32_t& out_tok) {
    if (keep == 0 || sum <= 0.0) return false;
    if (q_dist && q_dist->entries.empty()) q_dist = nullptr;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double p_dk = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        if (probs[i].second == dk) {
            p_dk = double(probs[i].first) / sum;
            break;
        }
    }
    const double q_dk = q_dist ? q_dist->prob(dk) : 1.0;
    const double accept_p = (q_dk > 0.0) ? std::min(1.0, p_dk / q_dk) : ((p_dk > 0.0) ? 1.0 : 0.0);
    if (u01(rng) < accept_p) {
        out_tok = dk;
        return true;
    }

    if (!q_dist) {
        const double rem = sum * std::max(0.0, 1.0 - p_dk);
        if (rem <= 1e-12) {
            out_tok = probs[0].second;
            return false;
        }
        double target = u01(rng) * rem;
        int32_t picked = probs[0].second;
        for (size_t i = 0; i < keep; ++i) {
            if (probs[i].second == dk) continue;
            picked = probs[i].second;
            target -= probs[i].first;
            if (target <= 0.0) break;
        }
        out_tok = picked;
        return false;
    }

    double rem_mass = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        const double p_i = double(probs[i].first) / sum;
        const double q_i = q_dist->prob(probs[i].second);
        if (p_i > q_i) rem_mass += (p_i - q_i);
    }
    if (rem_mass <= 1e-12) {
        double target = u01(rng) * sum;
        int32_t picked = probs[0].second;
        for (size_t i = 0; i < keep; ++i) {
            picked = probs[i].second;
            target -= probs[i].first;
            if (target <= 0.0) break;
        }
        out_tok = picked;
        return false;
    }
    double target = u01(rng) * rem_mass;
    int32_t picked = probs[0].second;
    for (size_t i = 0; i < keep; ++i) {
        const double p_i = double(probs[i].first) / sum;
        const double q_i = q_dist->prob(probs[i].second);
        const double d = p_i - q_i;
        if (d <= 0.0) continue;
        picked = probs[i].second;
        target -= d;
        if (target <= 0.0) break;
    }
    out_tok = picked;
    return false;
}

// Exact lossless 2-candidate residual verification at the root of an S=6 Top-2 Speculative Tree.
// First tests Branch A root `rA` under `q_dist` (or Dirac if null); on rejection computes exact
// residual `p_res = norm(max(0, p - q))` and tests Branch B root `rB` with Dirac proposal against
// `p_res`; on second rejection samples from `p_res` conditioned on `x != rB`.
// Returns: 0 = accepted rA, 1 = accepted rB, -1 = rejected both (out_tok set to exact residual sample).
inline int leviathan_verify_tree2_root(const std::vector<std::pair<float, int32_t>>& probs, double sum, size_t keep,
                                       int32_t rA, int32_t rB, const DraftSparseDist* q_dist, std::mt19937_64& rng,
                                       int32_t& out_tok) {
    if (keep == 0 || sum <= 0.0) return -1;
    if (q_dist && q_dist->entries.empty()) q_dist = nullptr;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double inv_sum = 1.0 / sum;
    double p_rA = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        if (probs[i].second == rA) {
            p_rA = double(probs[i].first) * inv_sum;
            break;
        }
    }
    const double q_rA = q_dist ? q_dist->prob(rA) : 1.0;
    const double accept_a = (q_rA > 0.0) ? std::min(1.0, p_rA / q_rA) : ((p_rA > 0.0) ? 1.0 : 0.0);
    if (u01(rng) < accept_a) {
        out_tok = rA;
        return 0;
    }

    double rem_mass = 0.0;
    double res_rB = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        const int32_t id = probs[i].second;
        const double p_i = double(probs[i].first) * inv_sum;
        const double d = q_dist ? std::max(0.0, p_i - q_dist->prob(id)) : ((id == rA) ? 0.0 : p_i);
        rem_mass += d;
        if (id == rB && rB != rA) res_rB = d;
    }
    if (rem_mass <= 1e-12) {
        double target = u01(rng) * sum;
        int32_t picked = probs[0].second;
        for (size_t i = 0; i < keep; ++i) {
            picked = probs[i].second;
            target -= probs[i].first;
            if (target <= 0.0) break;
        }
        out_tok = picked;
        return -1;
    }
    if (rB != rA && res_rB > 0.0) {
        const double accept_b = std::min(1.0, res_rB / rem_mass);
        if (u01(rng) < accept_b) {
            out_tok = rB;
            return 1;
        }
    }

    const double rem2 = rem_mass - res_rB;
    if (rem2 <= 1e-12) {
        out_tok = probs[0].second;
        return -1;
    }
    double target = u01(rng) * rem2;
    int32_t picked = probs[0].second;
    for (size_t i = 0; i < keep; ++i) {
        const int32_t id = probs[i].second;
        if (id == rB && rB != rA) continue;
        const double p_i = double(probs[i].first) * inv_sum;
        const double d = q_dist ? std::max(0.0, p_i - q_dist->prob(id)) : ((id == rA) ? 0.0 : p_i);
        if (d <= 0.0) continue;
        picked = id;
        target -= d;
        if (target <= 0.0) break;
    }
    out_tok = picked;
    return -1;
}

// Phase 8 W1.1/W1.2: General Tree Topology Descriptor (shared by 0Tr-FGCB-Tree drafter, verify kernels, and commit).
// Encodes ANY rooted topological tree of up to 16 nodes (par[0] == -1, 0 <= par[t] < t, dep[t] == dep[par[t]] + 1).
// Packs into the existing 256-byte sc_.pos_buf[0..63] scratch buffer (+0 B HBM, 0 TPC ABI changes!):
//   [0..15]  : pos[t] = pos0 + dep[t]
//   [16]     : kGenTreePosMagic (0x54524545) when general tree active, 0 for linear
//   [17]     : (verify_N & 0xff) | ((n_r2 & 0xff) << 8)
//   [18]     : pos0
//   [21..36] : par_r2[t] = (u8(par[t])) | (u8(r2_off[t]) << 8) | (u8(dep[t]) << 16) | (u8(r2_clen_delta[t]) << 24)
//   [37..52] : vis[t]    = (u16(anc_mask[t])) | (u16(r2_vis_mask[t]) << 16)
static constexpr int32_t kGenTreePosMagic = 0x54524545;

struct SpecTreeTopology {
    static constexpr int kMaxNodes = 16;

    int n_nodes = 0;           // active distinct tree nodes (1..target_n)
    int target_n = 6;          // physical verify bucket width (6, 8, or 12)
    int32_t tok[kMaxNodes] = {};
    int8_t par[kMaxNodes] = {};
    uint8_t dep[kMaxNodes] = {};
    uint16_t anc_mask[kMaxNodes] = {};
    int8_t r2_off[kMaxNodes] = {};
    uint16_t r2_vis_mask[kMaxNodes] = {};
    uint8_t r2_clen_delta[kMaxNodes] = {};
    int n_r2 = 0;
    bool is_gen_tree = false;

    void build_derived(int pos0) {
        const int active_n = std::clamp(n_nodes, 1, kMaxNodes);
        const int phys_n = std::clamp(std::max(active_n, target_n), 1, kMaxNodes);
        n_nodes = active_n;
        target_n = phys_n;
        par[0] = -1;
        dep[0] = 0;
        for (int t = active_n; t < phys_n; ++t) {
            par[t] = 0;
            dep[t] = 1;
            tok[t] = tok[0];
        }
        n_r2 = 0;
        for (int t = 0; t < phys_n; ++t) {
            if (t > 0) {
                const int p = std::clamp(int(par[t]), 0, t - 1);
                par[t] = int8_t(p);
                dep[t] = uint8_t(dep[p] + 1);
            }
            anc_mask[t] = uint16_t((t == 0 ? 0u : uint32_t(anc_mask[par[t]])) | (1u << uint32_t(t)));
            const int pt = pos0 + int(dep[t]);
            if ((pt & 1) == 1) {
                r2_off[t] = int8_t(n_r2++);
            } else {
                r2_off[t] = -1;
            }
            uint32_t r2m = (t == 0) ? 0u : uint32_t(r2_vis_mask[par[t]]);
            if (r2_off[t] >= 0) r2m |= (1u << uint32_t(r2_off[t]));
            r2_vis_mask[t] = uint16_t(r2m);
            uint8_t delta = 0;
            if (r2m != 0u) {
                int hi = 0;
                for (int b = 0; b < kMaxNodes; ++b) {
                    if ((r2m >> uint32_t(b)) & 1u) hi = b;
                }
                delta = uint8_t(hi + 1);
            }
            r2_clen_delta[t] = delta;
        }
    }

    void pack_pos_buf_desc(int pos0, int32_t out64[64]) const {
        for (int i = 0; i < 64; ++i) out64[i] = 0;
        const int phys_n = std::clamp(std::max(n_nodes, target_n), 1, kMaxNodes);
        for (int t = 0; t < phys_n; ++t) out64[t] = pos0 + int(dep[t]);
        if (!is_gen_tree) return;
        out64[16] = kGenTreePosMagic;
        out64[17] = (phys_n & 0xff) | ((n_r2 & 0xff) << 8);
        out64[18] = pos0;
        for (int t = 0; t < phys_n; ++t) {
            const uint32_t p_u = uint32_t(uint8_t(par[t]));
            const uint32_t r_u = uint32_t(uint8_t(r2_off[t]));
            const uint32_t d_u = uint32_t(dep[t]);
            const uint32_t c_u = uint32_t(r2_clen_delta[t]);
            out64[21 + t] = int32_t(p_u | (r_u << 8) | (d_u << 16) | (c_u << 24));
            out64[37 + t] = int32_t(uint32_t(anc_mask[t]) | (uint32_t(r2_vis_mask[t]) << 16));
        }
    }

    static constexpr int32_t kMultiTreePosMagic = 0x54524546;

    void pack_mtree_stream_desc(int pos0, int32_t out16[16]) const {
        for (int i = 0; i < 16; ++i) out16[i] = 0;
        if (!is_gen_tree) return;
        const int phys_n = 6;
        out16[0] = 1 | ((phys_n & 0x7f) << 1) | ((n_r2 & 0xff) << 8);
        out16[1] = pos0;
        for (int t = 0; t < phys_n; ++t) {
            const uint32_t p_u = uint32_t(uint8_t(par[t]));
            const uint32_t r_u = uint32_t(uint8_t(r2_off[t]));
            const uint32_t d_u = uint32_t(dep[t]);
            const uint32_t c_u = uint32_t(r2_clen_delta[t]);
            out16[2 + t] = int32_t(p_u | (r_u << 8) | (d_u << 16) | (c_u << 24));
            out16[8 + t] = int32_t(uint32_t(anc_mask[t]) | (uint32_t(r2_vis_mask[t]) << 16));
        }
    }

    int children_of(int u, int out_children[kMaxNodes]) const {
        int cnt = 0;
        for (int t = u + 1; t < n_nodes; ++t) {
            if (int(par[t]) == u) out_children[cnt++] = t;
        }
        return cnt;
    }

    int max_depth() const {
        int md = 0;
        for (int t = 0; t < n_nodes; ++t) {
            if (int(dep[t]) > md) md = int(dep[t]);
        }
        return md;
    }

    bool is_linear_chain() const {
        for (int t = 1; t < n_nodes; ++t) {
            if (int(par[t]) != t - 1) return false;
        }
        return true;
    }

    static SpecTreeTopology make_linear(const int32_t* toks, int n, int pos0) {
        SpecTreeTopology tr;
        tr.n_nodes = std::clamp(n, 1, kMaxNodes);
        tr.target_n = tr.n_nodes;
        tr.is_gen_tree = false;
        for (int t = 0; t < tr.n_nodes; ++t) {
            tr.tok[t] = toks[t];
            tr.par[t] = int8_t(t - 1);
            tr.dep[t] = uint8_t(t);
        }
        tr.build_derived(pos0);
        return tr;
    }

    static SpecTreeTopology make_legacy_s6_tree(const int32_t toks6[6], int pos0) {
        SpecTreeTopology tr;
        tr.n_nodes = 6;
        tr.target_n = 6;
        tr.is_gen_tree = true;
        static constexpr int8_t kPar[6] = {-1, 0, 1, 2, 0, 4};
        for (int t = 0; t < 6; ++t) {
            tr.tok[t] = toks6[t];
            tr.par[t] = kPar[t];
        }
        tr.build_derived(pos0);
        return tr;
    }
};

// Exact T=0.0 greedy tree acceptance on ANY rooted tree topology (bit-exact to linear greedy verify).
// Writes emitted tokens into `out_emitted[0..n_emit-1]` and committed verify slot indices into `out_path[0..n_emit-1]`.
inline int verify_gen_tree_greedy(const SpecTreeTopology& tree, const int32_t* target_tokens,
                                  int32_t out_emitted[SpecTreeTopology::kMaxNodes],
                                  int out_path[SpecTreeTopology::kMaxNodes]) {
    int u = 0;
    int n_emit = 0;
    while (n_emit < SpecTreeTopology::kMaxNodes) {
        out_path[n_emit] = u;
        const int32_t tgt = target_tokens[u];
        out_emitted[n_emit++] = tgt;
        int matched_child = -1;
        for (int c = u + 1; c < tree.n_nodes; ++c) {
            if (int(tree.par[c]) == u && tree.tok[c] == tgt) {
                matched_child = c;
                break;
            }
        }
        if (matched_child < 0) break;
        u = matched_child;
    }
    return n_emit;
}

// Phase 8 W1.1: Exact lossless Eq. 11 without-replacement tree rejection sampling at one node `u`.
// Given filtered target distribution `probs[0..keep-1]` (sum `sum`), `n_children` distinct candidate tokens
// `child_toks[0..n_children-1]` drawn without replacement from `q_dist` (in exact draw order; or Dirac if
// `q_dist == nullptr`), tests each child sequentially:
//   - Accept child r with prob min(1, p_r(c_r) / q_r(c_r)), where q_r = q_dist conditioned on {not in c_0..c_{r-1}}.
//   - On reject, update residual target p_{r+1}(x) = norm(max(0, p_r(x) - q_r(x))) (note: p_{r+1} does not depend
//     on c_r and automatically zeroes c_r whenever c_r is rejected!).
//   - If all children reject, sample `out_tok` from final residual p_{n_children} and return -1.
// Mathematically preserves P(out_tok = x) == p(x) identically for ALL x in V (including x outside q_dist support!).
inline int leviathan_verify_tree_node_eq11(const std::vector<std::pair<float, int32_t>>& probs,
                                           double sum, size_t keep,
                                           const int32_t* child_toks, int n_children,
                                           const DraftSparseDist* q_dist,
                                           std::mt19937_64& rng,
                                           int32_t& out_tok) {
    if (keep == 0 || sum <= 0.0) return -1;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<double> p_cur(keep);
    const double inv_sum = 1.0 / sum;
    for (size_t i = 0; i < keep; ++i) p_cur[i] = double(probs[i].first) * inv_sum;

    int32_t removed[SpecTreeTopology::kMaxNodes]{};
    int n_removed = 0;
    auto is_removed = [&](int32_t tok) -> bool {
        for (int j = 0; j < n_removed; ++j) {
            if (removed[j] == tok) return true;
        }
        return false;
    };

    for (int r = 0; r < n_children; ++r) {
        const int32_t c = child_toks[r];
        if (is_removed(c)) continue;

        double p_c = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            if (probs[i].second == c) {
                p_c = p_cur[i];
                break;
            }
        }

        if (!q_dist) {
            const double accept_p = std::min(1.0, std::max(0.0, p_c));
            if (u01(rng) < accept_p) {
                out_tok = c;
                return r;
            }
            double z = 0.0;
            for (size_t i = 0; i < keep; ++i) {
                if (probs[i].second == c) p_cur[i] = 0.0;
                z += p_cur[i];
            }
            if (z <= 1e-15) {
                out_tok = probs[0].second;
                return -1;
            }
            const double inv_z = 1.0 / z;
            for (size_t i = 0; i < keep; ++i) p_cur[i] *= inv_z;
            if (n_removed < SpecTreeTopology::kMaxNodes) removed[n_removed++] = c;
            continue;
        }

        // Exact remaining proposal mass (recomputed directly over q_dist->entries to eliminate subtraction drift).
        double q_rem = 0.0;
        for (const auto& e : q_dist->entries) {
            if (!is_removed(e.first)) q_rem += double(e.second);
        }
        const double q_base_c = q_dist->prob(c);
        if (q_rem <= 1e-15 || q_base_c <= 0.0) break;
        const double inv_q_rem = 1.0 / q_rem;
        const double q_r_c = std::min(1.0, q_base_c * inv_q_rem);

        const double accept_p = std::min(1.0, p_c / q_r_c);
        if (u01(rng) < accept_p) {
            out_tok = c;
            return r;
        }

        double z = 0.0;
        for (size_t i = 0; i < keep; ++i) {
            const int32_t id = probs[i].second;
            const double q_r_i = is_removed(id) ? 0.0 : (q_dist->prob(id) * inv_q_rem);
            const double d = p_cur[i] - q_r_i;
            if (d > 0.0) z += d;
        }
        if (z <= 1e-15) {
            // Degenerate numerical tie (p_cur == q_r up to fp rounding): sample from pre-subtraction p_cur!
            double target = u01(rng);
            int32_t picked = probs[0].second;
            for (size_t i = 0; i < keep; ++i) {
                if (p_cur[i] <= 0.0) continue;
                picked = probs[i].second;
                target -= p_cur[i];
                if (target <= 0.0) break;
            }
            out_tok = picked;
            return -1;
        }
        const double inv_z = 1.0 / z;
        for (size_t i = 0; i < keep; ++i) {
            const int32_t id = probs[i].second;
            const double q_r_i = is_removed(id) ? 0.0 : (q_dist->prob(id) * inv_q_rem);
            const double d = p_cur[i] - q_r_i;
            p_cur[i] = (d > 0.0) ? (d * inv_z) : 0.0;
        }
        if (n_removed < SpecTreeTopology::kMaxNodes) removed[n_removed++] = c;
    }

    double target = u01(rng);
    int32_t picked = probs[0].second;
    for (size_t i = 0; i < keep; ++i) {
        if (p_cur[i] <= 0.0) continue;
        picked = probs[i].second;
        target -= p_cur[i];
        if (target <= 0.0) break;
    }
    out_tok = picked;
    return -1;
}

// Wave P5.4 + NC-4: Build filtered target probability distribution directly from raw F32 logits.
// Mirrors server sampling semantics (cut = max - 12*T, exp((v - max)/T), min_p -> top_k -> top_p).
inline void build_filtered_dist_from_logits(const float* logits, size_t n,
                                            float temperature, int top_k, float top_p,
                                            std::vector<std::pair<float, int32_t>>& probs,
                                            double& out_sum, size_t& out_keep,
                                            float min_p = 0.0f) {
    probs.clear();
    out_sum = 0.0;
    out_keep = 0;
    if (!logits || n == 0) return;

    float mx = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > mx && v < std::numeric_limits<float>::infinity()) mx = v;
    }
    if (!std::isfinite(mx)) return;

    if (temperature <= 1e-4f) {
        int32_t best = 0;
        float bv = logits[0];
        for (size_t i = 1; i < n; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = int32_t(i); }
        }
        probs.emplace_back(1.0f, best);
        out_sum = 1.0;
        out_keep = 1;
        return;
    }

    const float inv_t = 1.0f / temperature;
    const float cut = mx - 12.0f * temperature;
    probs.reserve(std::min<size_t>(n, 2048u));
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v >= cut && v < std::numeric_limits<float>::infinity()) {
            probs.emplace_back(v, int32_t(i));
        }
    }
    auto raw_cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
    };
    const size_t pre_cap = (top_k > 0) ? size_t(top_k) : 2048u;
    if (probs.size() > pre_cap) {
        std::nth_element(probs.begin(), probs.begin() + ptrdiff_t(pre_cap), probs.end(), raw_cmp);
        probs.resize(pre_cap);
    }
    double sum = 0.0;
    size_t out_n = 0;
    for (size_t i = 0; i < probs.size(); ++i) {
        const float p = std::exp((probs[i].first - mx) * inv_t);
        if (p > 0.0f) {
            probs[out_n++] = {p, probs[i].second};
            sum += double(p);
        }
    }
    probs.resize(out_n);
    finish_filtered_dist(probs, sum, top_k, top_p, out_sum, out_keep, min_p);
}

// Wave M5-P0.2: Exact sampled top-K certificate produced by the on-device lm_head sampling
// stage. `val[0..n_cands-1]` / `idx[0..n_cands-1]` hold the exact raw logits and token ids of
// every token whose logit clears the per-row threshold, while `max_bound` is a proven upper
// bound on the logit of every token NOT present in the candidate list (ties at `max_bound`
// are excluded by construction, so every retained candidate is strictly greater).
struct M5TopKCert {
    static constexpr uint32_t kMaxCands = 2048u;
    uint32_t n_cands = 0u;
    float max_bound = -std::numeric_limits<float>::infinity();
    float max_logit = -std::numeric_limits<float>::infinity();
    float row_xsc = 1.0f;
    std::array<float, kMaxCands> val{};
    std::array<int32_t, kMaxCands> idx{};
};

// Unconditionally exact greedy argmax (smallest-index tie-break) from certificate candidates.
inline int32_t argmax_from_cert(const M5TopKCert& cert) {
    if (cert.n_cands == 0u) return 0;
    float best_v = cert.val[0];
    int32_t best_i = cert.idx[0];
    for (uint32_t i = 1u; i < cert.n_cands; ++i) {
        const float v = cert.val[i];
        const int32_t id = cert.idx[i];
        if (v > best_v || (v == best_v && id < best_i)) {
            best_v = v;
            best_i = id;
        }
    }
    return best_i;
}

// NC-4: Exact penalty-aware greedy argmax from M5TopKCert.
// Returns true iff `out_tok` is mathematically proven to be the global penalized argmax (all
// penalties non-boosting so omitted tokens stay <= cert.max_bound, and the best penalized captured
// candidate remains strictly > cert.max_bound); returns false when full logits fallback is required.
inline bool argmax_from_cert_with_penalties(const M5TopKCert& cert,
                                            const SamplingPenaltyParams& pen,
                                            const SamplingPenaltyHistory* hist,
                                            const int32_t* extra_toks,
                                            size_t n_extra,
                                            int32_t& out_tok) {
    if (!pen.has_penalties() || !hist || hist->empty()) {
        if (cert.n_cands == 0u) return false;
        out_tok = argmax_from_cert(cert);
        return true;
    }
    if (pen.can_boost_logits()) return false;
    const uint32_t n_cands = std::min(cert.n_cands, M5TopKCert::kMaxCands);
    float best_v = -std::numeric_limits<float>::infinity();
    int32_t best_i = -1;
    for (uint32_t i = 0u; i < n_cands; ++i) {
        const float raw_v = cert.val[i];
        if (!std::isfinite(raw_v) || !(raw_v > cert.max_bound)) continue;
        const int32_t id = cert.idx[i];
        const float v = apply_penalty_to_token(raw_v, id, pen, hist, extra_toks, n_extra);
        if (v > cert.max_bound && (best_i < 0 || v > best_v || (v == best_v && id < best_i))) {
            best_v = v;
            best_i = id;
        }
    }
    if (best_i < 0) return false;
    out_tok = best_i;
    return true;
}

// Build exact filtered target distribution from M5TopKCert, matching
// build_filtered_dist_from_logits semantics bit-for-bit (penalties -> T -> min_p -> top_k -> top_p,
// cut = mx - 12.0f * T, pre_cap = top_k > 0 ? top_k : 2048, finish_filtered_dist).
// Returns true iff the certificate mathematically guarantees exactness; returns false when the
// caller must fall back to full HBM logits.
inline bool build_filtered_dist_from_cert(const M5TopKCert& cert,
                                          size_t vocab_size,
                                          float temperature,
                                          int top_k,
                                          float top_p,
                                          std::vector<std::pair<float, int32_t>>& probs,
                                          double& out_sum,
                                          size_t& out_keep,
                                          float min_p = 0.0f,
                                          const SamplingPenaltyParams* pen = nullptr,
                                          const SamplingPenaltyHistory* hist = nullptr,
                                          const int32_t* extra_toks = nullptr,
                                          size_t n_extra = 0u) {
    probs.clear();
    out_sum = 0.0;
    out_keep = 0;
    const bool apply_pen = (pen != nullptr && pen->has_penalties() && hist != nullptr && !hist->empty());
    if (apply_pen && pen->can_boost_logits()) return false;

    if (temperature <= 1e-4f) {
        int32_t best = 0;
        if (apply_pen) {
            if (!argmax_from_cert_with_penalties(cert, *pen, hist, extra_toks, n_extra, best)) return false;
        } else {
            if (cert.n_cands == 0u) return false;
            best = argmax_from_cert(cert);
        }
        probs.emplace_back(1.0f, best);
        out_sum = 1.0;
        out_keep = 1;
        return true;
    }

    // Keep only candidates strictly above `max_bound`: since penalties are non-boosting, every
    // omitted token remains <= max_bound, so any surviving penalized candidate strictly > max_bound
    // is strictly greater than every omitted token in the vocabulary.
    std::vector<std::pair<float, int32_t>> items;
    const uint32_t n_cands = std::min(cert.n_cands, M5TopKCert::kMaxCands);
    items.reserve(size_t(n_cands));
    for (uint32_t i = 0u; i < n_cands; ++i) {
        const float raw_v = cert.val[i];
        if (!std::isfinite(raw_v) || !(raw_v > cert.max_bound)) continue;
        const int32_t id = cert.idx[i];
        const float v = apply_pen ? apply_penalty_to_token(raw_v, id, *pen, hist, extra_toks, n_extra) : raw_v;
        if (std::isfinite(v) && v > cert.max_bound) items.emplace_back(v, id);
    }
    if (items.empty()) return false;
    std::sort(items.begin(), items.end(),
              [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                  return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
              });
    const float mx = items[0].first;
    const float inv_t = 1.0f / temperature;
    const float cut = mx - 12.0f * temperature;
    const size_t pre_cap = (top_k > 0) ? size_t(top_k) : 2048u;

    // Exactness: every omitted token has penalized logit <= cert.max_bound, so exactness holds iff:
    //   - min_p > 0 and exp((max_bound - mx)/T) < min_p (every omitted token is filtered by min_p), OR
    //   - enough strictly-greater candidates were captured to determine the top-K/pre_cap set, OR
    //   - every omitted token is provably below `cut`.
    const float clamped_min_p = (min_p > 0.0f) ? std::min(min_p, 1.0f) : 0.0f;
    const bool min_p_covers_tail =
        (clamped_min_p > 0.0f) && (std::exp((cert.max_bound - mx) * inv_t) < clamped_min_p);
    if (!min_p_covers_tail) {
        if (top_k > 0) {
            if (items.size() < std::min<size_t>(size_t(top_k), vocab_size) && !(cert.max_bound < cut)) {
                return false;
            }
        } else {
            if (items.size() < 2048u && !(cert.max_bound < cut)) return false;
        }
    }

    probs.reserve(std::min(items.size(), pre_cap));
    double sum = 0.0;
    for (size_t i = 0; i < items.size() && i < pre_cap; ++i) {
        if (items[i].first < cut) break;
        const float p = std::exp((items[i].first - mx) * inv_t);
        if (p > 0.0f) {
            probs.emplace_back(p, items[i].second);
            sum += double(p);
        }
    }
    finish_filtered_dist(probs, sum, top_k, top_p, out_sum, out_keep, min_p);
    return true;
}

// Wave P5.4: Exact categorical draw from filtered distribution probs[0..keep-1] with total weight `sum`.
inline int32_t sample_filtered_dist(const std::vector<std::pair<float, int32_t>>& probs,
                                    double sum, size_t keep, std::mt19937_64& rng) {
    if (keep == 0 || sum <= 0.0) return probs.empty() ? 0 : probs[0].second;
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    double target = u01(rng) * sum;
    int32_t picked = probs[0].second;
    for (size_t i = 0; i < keep; ++i) {
        picked = probs[i].second;
        target -= double(probs[i].first);
        if (target <= 0.0) break;
    }
    return picked;
}

// Wave P5.4: Exact lossless Leviathan verification across a linear draft chain of length `k_drafts`.
// `target_logits` must have length `k_drafts + 1` (row j verifies draft_toks[j]; row k_drafts draws bonus token).
// If `q_dists == nullptr`, treats each draft as a deterministic Dirac proposal (e.g. argmax MTP-3).
// Appends 1..(k_drafts + 1) tokens to `out_tokens` and returns the number of emitted tokens.
inline uint32_t leviathan_verify_linear_chain(const float* const* target_logits,
                                              size_t vocab_size,
                                              const int32_t* draft_toks,
                                              size_t k_drafts,
                                              const DraftSparseDist* q_dists,
                                              float temperature,
                                              int top_k,
                                              float top_p,
                                              std::mt19937_64& rng,
                                              std::vector<int32_t>& out_tokens) {
    out_tokens.clear();
    out_tokens.reserve(k_drafts + 1u);
    std::vector<std::pair<float, int32_t>> probs;

    if (temperature <= 1e-4f) {
        auto argmax_row = [vocab_size](const float* row) -> int32_t {
            int32_t best = 0;
            float bv = row[0];
            for (size_t i = 1; i < vocab_size; ++i) {
                if (row[i] > bv) { bv = row[i]; best = int32_t(i); }
            }
            return best;
        };
        for (size_t j = 0; j < k_drafts; ++j) {
            const int32_t tgt = argmax_row(target_logits[j]);
            out_tokens.push_back(tgt);
            if (draft_toks[j] != tgt) return uint32_t(j + 1u);
        }
        out_tokens.push_back(argmax_row(target_logits[k_drafts]));
        return uint32_t(k_drafts + 1u);
    }

    for (size_t j = 0; j < k_drafts; ++j) {
        double sum = 0.0;
        size_t keep = 0;
        build_filtered_dist_from_logits(target_logits[j], vocab_size, temperature, top_k, top_p,
                                        probs, sum, keep);
        if (keep == 0 || sum <= 0.0) {
            out_tokens.push_back(draft_toks[j]);
            return uint32_t(j + 1u);
        }
        int32_t picked = probs[0].second;
        const bool acc = leviathan_verify_step(probs, sum, keep, draft_toks[j],
                                               q_dists ? &q_dists[j] : nullptr, rng, picked);
        out_tokens.push_back(picked);
        if (!acc) return uint32_t(j + 1u);
    }

    double sum = 0.0;
    size_t keep = 0;
    build_filtered_dist_from_logits(target_logits[k_drafts], vocab_size, temperature, top_k, top_p,
                                    probs, sum, keep);
    out_tokens.push_back(sample_filtered_dist(probs, sum, keep, rng));
    return uint32_t(k_drafts + 1u);
}

}  // namespace g2m
