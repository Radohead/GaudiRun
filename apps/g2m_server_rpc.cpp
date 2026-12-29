#include "g2m_server_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <random>
#include <sys/mman.h>
#include <unistd.h>

namespace g2m {
namespace srv_detail {

// server_env_* moved to apps/g2m_server_cli.cpp (libg2m_server_frontend.a)

int server_replay_tail() {
    const int raw = server_env_int("G2M_DECODER_REPLAY_TAIL", 256);
    return (raw > 0) ? std::max(128, (raw + 1) & ~1) : 0;
}

void apply_penalties_span(float* logits, size_t V, const SamplingParams& sp, const SlotHistory* hist,
                          const int32_t* extra_toks = nullptr, int n_extra = 0) {
    if (!hist || !sp.has_penalties()) return;
    const bool do_rp = std::fabs(sp.repetition_penalty - 1.0f) > 1e-5f;
    const bool do_pf = std::fabs(sp.presence_penalty) > 1e-5f || std::fabs(sp.frequency_penalty) > 1e-5f;

    auto apply_rp_one = [&](int32_t tid) {
        if (tid < 0 || size_t(tid) >= V) return;
        float& v = logits[size_t(tid)];
        v = (v > 0.0f) ? (v / sp.repetition_penalty) : (v * sp.repetition_penalty);
    };

    if (do_rp) {
        for (int32_t tid : hist->prompt_set) apply_rp_one(tid);
        for (const auto& [tid, cnt] : hist->gen_counts) {
            if (cnt > 0 && hist->prompt_set.find(tid) == hist->prompt_set.end()) apply_rp_one(tid);
        }
        for (int k = 0; k < n_extra; ++k) {
            const int32_t tid = extra_toks[k];
            bool dup = (hist->prompt_set.find(tid) != hist->prompt_set.end()) ||
                       (hist->gen_counts.find(tid) != hist->gen_counts.end());
            for (int j = 0; !dup && j < k; ++j)
                if (extra_toks[j] == tid) dup = true;
            if (!dup) apply_rp_one(tid);
        }
    }

    if (do_pf) {
        for (const auto& [tid, cnt] : hist->gen_counts) {
            if (cnt <= 0 || tid < 0 || size_t(tid) >= V) continue;
            int total = cnt;
            for (int k = 0; k < n_extra; ++k)
                if (extra_toks[k] == tid) ++total;
            logits[size_t(tid)] -= sp.frequency_penalty * float(total) + sp.presence_penalty;
        }
        for (int k = 0; k < n_extra; ++k) {
            const int32_t tid = extra_toks[k];
            if (tid < 0 || size_t(tid) >= V) continue;
            if (hist->gen_counts.find(tid) != hist->gen_counts.end()) continue;
            bool seen_prev = false;
            for (int j = 0; j < k; ++j)
                if (extra_toks[j] == tid) { seen_prev = true; break; }
            if (seen_prev) continue;
            int cnt = 1;
            for (int j = k + 1; j < n_extra; ++j)
                if (extra_toks[j] == tid) ++cnt;
            logits[size_t(tid)] -= sp.frequency_penalty * float(cnt) + sp.presence_penalty;
        }
    }
}

void apply_penalties(std::vector<float>& logits, const SamplingParams& sp, const SlotHistory* hist,
                     const int32_t* extra_toks = nullptr, int n_extra = 0) {
    apply_penalties_span(logits.data(), logits.size(), sp, hist, extra_toks, n_extra);
}

int32_t argmax_logits_span(const float* logits, size_t n) {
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

int32_t argmax_logits(const std::vector<float>& logits) {
    return argmax_logits_span(logits.data(), logits.size());
}

float compute_token_logprob_span(const float* logits, size_t n, int32_t tok) {
    if (n == 0 || tok < 0 || size_t(tok) >= n) return -100.0f;
    float max_f = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v > max_f && std::isfinite(v)) max_f = v;
    }
    if (!std::isfinite(max_f)) return -100.0f;
    const double max_v = double(max_f);
    const float cut = max_f - 30.0f;  // exp(-30) = 9.3e-14 (below float32 logprob precision)
    double sum_exp = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float v = logits[i];
        if (v >= cut && std::isfinite(v)) sum_exp += std::exp(double(v) - max_v);
    }
    const double lse = max_v + std::log(std::max(sum_exp, 1.0e-300));
    const double tv = std::isfinite(logits[size_t(tok)]) ? double(logits[size_t(tok)]) : -1.0e30;
    return float(tv - lse);
}

float compute_token_logprob(const std::vector<float>& logits, int32_t tok) {
    return compute_token_logprob_span(logits.data(), logits.size(), tok);
}

// NC-4: Reusable thread-local scratch buffers eliminating the 4 per-step std::vector heap allocations
// across verify_dspark_stochastic / tree / gen_tree and sample_logits.
struct SparseVerifyScratch {
    std::vector<float> sp_vals;
    std::vector<int32_t> sp_idxs;
    std::vector<float> cand_v;
    std::vector<int32_t> cand_id;
    std::vector<std::pair<float, int32_t>> probs;
    std::vector<float> fb_row;
};

SparseVerifyScratch& tls_sparse_verify_scratch() {
    thread_local SparseVerifyScratch s;
    return s;
}

// Issue #10: Persistent per-worker verification thread pool & reusable host scratch buffers.
// Lazily constructed inside each worker process strictly AFTER fork() (never pre-fork).
struct WorkerVerifyRuntime {
    g2m::StochasticVerifyPool pool;
    std::vector<g2m::VerifyWorkerScratch> scratches;
    std::vector<float> batch_sp_vals;
    std::vector<int32_t> batch_sp_idxs;
    std::vector<std::vector<float>> dense_slot_bufs;
    std::vector<std::vector<float>> tp4_span_bufs;

    WorkerVerifyRuntime() : pool(g2m::StochasticVerifyPool::default_worker_count()) {
        scratches.resize(pool.num_workers());
    }
};

WorkerVerifyRuntime& worker_verify_runtime() {
    static WorkerVerifyRuntime rt;
    return rt;
}

// NC-4: Exact two-pass sparse distribution builder (`ATTEMPTS = [false, true]`, `FLOOR = 1e-5`,
// `HEAD = 256 -> 1024 -> ...`, strict `min_p -> top_k -> top_p` ordering).
void build_filtered_dist_span(const float* logits, size_t n, const SamplingParams& sp,
                              std::vector<std::pair<float, int32_t>>& probs, double& out_sum, size_t& out_keep) {
    (void)g2m::ExactTwoPassSampler::build_filtered_dist(
        logits, n, sp.temperature, sp.min_p, sp.top_k, sp.top_p, probs, out_sum, out_keep);
}

void apply_penalties_sparse(float* vals, const int32_t* ids, size_t n, const SamplingParams& sp,
                            const SlotHistory* hist, const int32_t* extra_toks = nullptr, int n_extra = 0) {
    if (!hist || !sp.has_penalties()) return;
    const bool do_rp = std::fabs(sp.repetition_penalty - 1.0f) > 1e-5f;
    const bool do_pf = std::fabs(sp.presence_penalty) > 1e-5f || std::fabs(sp.frequency_penalty) > 1e-5f;
    for (size_t i = 0; i < n; ++i) {
        const int32_t tid = ids[i];
        int extra_cnt = 0;
        for (int k = 0; k < n_extra; ++k)
            if (extra_toks[k] == tid) ++extra_cnt;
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

void build_filtered_dist_sparse(const float* vals, const int32_t* ids, size_t n, const SamplingParams& sp,
                                std::vector<std::pair<float, int32_t>>& probs, double& out_sum, size_t& out_keep) {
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
    g2m::finish_filtered_dist(probs, sum, sp.top_k, sp.top_p, out_sum, out_keep, sp.min_p);
}

void build_filtered_dist(const std::vector<float>& logits, const SamplingParams& sp,
                         std::vector<std::pair<float, int32_t>>& probs, double& out_sum, size_t& out_keep) {
    build_filtered_dist_span(logits.data(), logits.size(), sp, probs, out_sum, out_keep);
}

// Fast bit-exact guided sampling distribution builder: skips 16 KiB bitmask construction whenever
// the guided state is unconstrained or raw argmax is grammar-allowed with a tight top-tier tail.
void build_guided_filtered_dist_span(float* row, size_t vocab, const SamplingParams& sp,
                                     std::vector<std::pair<float, int32_t>>& probs,
                                     double& out_sum, size_t& out_keep,
                                     GuidedDecoder* guided, GuidedMaskStats* gstats) {
    if (guided && guided->active()) {
        if (!sp.want_logprobs && (sp.min_p <= 0.0f || sp.min_p >= 1.0e-6f)) {
            double fast_sum = 0.0;
            const auto res = guided->try_collect_sampling_candidates(
                row, vocab, sp.temperature, sp.top_p, probs, fast_sum, gstats);
            if (res == GuidedSampleFilterResult::Unconstrained) {
                build_filtered_dist_span(row, vocab, sp, probs, out_sum, out_keep);
                return;
            }
            if (res == GuidedSampleFilterResult::FastCandidatesReady) {
                g2m::finish_filtered_dist(probs, fast_sum, sp.top_k, sp.top_p, out_sum, out_keep, sp.min_p);
                return;
            }
        } else if (guided->is_unconstrained()) {
            if (gstats) ++gstats->fast_accepts;
            build_filtered_dist_span(row, vocab, sp, probs, out_sum, out_keep);
            return;
        }
        (void)guided->apply_mask_to_logits(row, vocab, gstats);
    }
    build_filtered_dist_span(row, vocab, sp, probs, out_sum, out_keep);
}

// Fast bit-exact guided greedy selector (used when temperature <= 1e-4 with penalties/logprobs).
int32_t greedy_guided_argmax_span(float* row, size_t vocab, GuidedDecoder* guided, GuidedMaskStats* gstats) {
    const int32_t raw_best = argmax_logits_span(row, vocab);
    if (!guided || !guided->active()) return raw_best;
    if (guided->is_unconstrained() || guided->is_token_allowed(raw_best)) {
        if (gstats) ++gstats->fast_accepts;
        return raw_best;
    }
    (void)guided->apply_mask_to_logits(row, vocab, gstats);
    if (gstats) ++gstats->interventions;
    return argmax_logits_span(row, vocab);
}

int32_t sample_logits(std::vector<float>& logits, const SamplingParams& sp, const SlotHistory* hist,
                      GuidedDecoder* guided, GuidedMaskStats* gstats) {
    if (logits.empty()) return 0;
    apply_penalties(logits, sp, hist);
    if (sp.temperature <= 1e-4f) {
        return greedy_guided_argmax_span(logits.data(), logits.size(), guided, gstats);
    }
    std::mt19937_64 rng(sp.seed);
    auto& probs = tls_sparse_verify_scratch().probs;
    double sum = 0.0;
    size_t keep = 0;
    build_guided_filtered_dist_span(logits.data(), logits.size(), sp, probs, sum, keep, guided, gstats);
    if (keep == 0 || sum <= 0.0) return argmax_logits(logits);
    std::uniform_real_distribution<double> uni(0.0, sum);
    double target = uni(rng);
    for (size_t i = 0; i < keep; ++i) {
        target -= probs[i].first;
        if (target <= 0.0) return probs[i].second;
    }
    return probs[0].second;
}

// Exact lossless speculative verification against a deterministic draft proposal d_k:
// Downloads all (max_draft + 1) contiguous logit rows in ONE batched PDMA D2H, applies identical
// penalties + temperature + top_k + top_p as sample_logits() with two-tier sparse pruning, and
// computes logprobs ONLY when out_lps != nullptr (sp.want_logprobs != 0).
int verify_dspark_stochastic(Dsv41Engine& engine, int logit_base, const int32_t* draft5,
                             const SamplingParams& sp, const SlotHistory* hist,
                             std::vector<float>& logits_tmp, int32_t* out_toks,
                             float* out_lps, int max_draft,
                             const g2m::DraftSparseDist* q_dists,
                             bool allow_sparse_topk,
                             bool allow_full_fallback,
                             GuidedDecoder* guided,
                             GuidedMaskStats* gstats) {
    max_draft = std::clamp(max_draft, 0, 11);
    const int n_rows = max_draft + 1;
    const bool has_guided = (guided != nullptr && guided->active());
    constexpr bool verify_sparse_topk_env = true;

    auto& scratch = tls_sparse_verify_scratch();
    if (allow_sparse_topk && verify_sparse_topk_env && logit_base >= 0 && !out_lps && sp.temperature > 1e-4f) {
        auto& sp_vals = scratch.sp_vals;
        auto& sp_idxs = scratch.sp_idxs;
        int k_part = 0;
        if (engine.download_verify_topk_sparse_range(logit_base, n_rows, sp_vals, sp_idxs, k_part)) {
            constexpr int32_t kVocabSize = 129280;
            const size_t row_stride = sp_vals.size() / size_t(n_rows);
            const int n_parts = int(row_stride / 64u);
            if (n_parts > 0 && row_stride == size_t(n_parts) * 64u &&
                sp_vals.size() == size_t(n_rows) * row_stride && sp_idxs.size() == sp_vals.size()) {
            const int n_cand_slot = n_parts * k_part;
            auto& cand_v = scratch.cand_v;
            auto& cand_id = scratch.cand_id;
            cand_v.resize(size_t(n_cand_slot));
            cand_id.resize(size_t(n_cand_slot));
            std::mt19937_64 rng(sp.seed);
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            auto& probs = scratch.probs;
            probs.reserve(size_t(n_cand_slot));
            auto& fb_row = scratch.fb_row;
            GuidedDecoder g_cur;
            if (has_guided) g_cur = *guided;

            auto eval_slot = [&](int k, bool need_draft_check, bool& ok_sparse,
                                 double& sum_out, size_t& keep_out) {
                const bool g_con = has_guided && !g_cur.is_unconstrained();
                const float* sv = sp_vals.data() + size_t(k) * row_stride;
                const int32_t* si = sp_idxs.data() + size_t(k) * row_stride;
                int n_c = 0;
                float raw_max = -std::numeric_limits<float>::infinity();
                float allowed_max = -std::numeric_limits<float>::infinity();
                float worst_part_min = -std::numeric_limits<float>::infinity();
                bool draft_seen = !need_draft_check;
                const int32_t target_dk = need_draft_check ? draft5[k] : -1;
                if (g_con && need_draft_check && !g_cur.is_token_allowed(target_dk)) {
                    draft_seen = true;  // disallowed draft has p=0, no need to require it in sparse top-K
                }
                for (int p = 0; p < n_parts; ++p) {
                    const float* pv = sv + size_t(p) * 64u;
                    const int32_t* pi = si + size_t(p) * 64u;
                    float part_min = std::numeric_limits<float>::infinity();
                    int p_cnt = 0;
                    for (int c = 1; c <= k_part; ++c) {
                        const int32_t tid = pi[c];
                        const float val = pv[c];
                        if (tid < 0 || tid >= kVocabSize || !std::isfinite(val)) continue;
                        if (val > raw_max) raw_max = val;
                        if (val < part_min) part_min = val;
                        ++p_cnt;
                        if (g_con && !g_cur.is_token_allowed(tid)) continue;
                        cand_id[size_t(n_c)] = tid;
                        cand_v[size_t(n_c)] = val;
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
                        if (cand_v[size_t(ci)] > worst_part_min) ++n_strictly_above;
                    }
                }
                const bool exact_exempt = g2m::sparse_topk_exact_exempt(
                    sp.top_k, sp.min_p, sp.has_penalties(), n_strictly_above, tail_rel);
                const double tail_lim = sp.has_penalties() ? 1e-5 : 1e-3;
                if (n_c == 0 || (!exact_exempt && (tail_rel > tail_lim || !draft_seen))) {
                    ok_sparse = false;
                    return;
                }
                apply_penalties_sparse(cand_v.data(), cand_id.data(), size_t(n_c), sp, hist, out_toks, k);
                build_filtered_dist_sparse(cand_v.data(), cand_id.data(), size_t(n_c), sp, probs, sum_out, keep_out);
                ok_sparse = (keep_out > 0 && sum_out > 0.0);
            };

            for (int k = 0; k < max_draft; ++k) {
                double sum = 0.0;
                size_t keep = 0;
                bool ok_sparse = false;
                eval_slot(k, /*need_draft_check=*/true, ok_sparse, sum, keep);
                if (!ok_sparse) {
                    if (!allow_full_fallback) return -1;
                    engine.download_slot_logits(logit_base + k, fb_row);
                    apply_penalties_span(fb_row.data(), fb_row.size(), sp, hist, out_toks, k);
                    build_guided_filtered_dist_span(fb_row.data(), fb_row.size(), sp, probs, sum, keep,
                                                    has_guided ? &g_cur : nullptr, gstats);
                    if (keep == 0 || sum <= 0.0) {
                        const int32_t fb = argmax_logits_span(fb_row.data(), fb_row.size());
                        out_toks[k] = fb;
                        if (has_guided) { g_cur.advance(fb); *guided = std::move(g_cur); }
                        return k + 1;
                    }
                } else if (has_guided && gstats) {
                    ++gstats->fast_accepts;
                }
                const int32_t dk = draft5[k];
                const bool dk_ok = !has_guided || g_cur.is_unconstrained() || g_cur.is_token_allowed(dk);
                int32_t picked = probs[0].second;
                bool accepted = false;
                if (dk_ok) {
                    accepted = g2m::leviathan_verify_step(
                        probs, sum, keep, dk, (has_guided && !g_cur.is_unconstrained()) ? nullptr : (q_dists ? &q_dists[k] : nullptr),
                        rng, picked);
                } else {
                    double target = u01(rng) * sum;
                    for (size_t i = 0; i < keep; ++i) {
                        picked = probs[i].second;
                        target -= probs[i].first;
                        if (target <= 0.0) break;
                    }
                }
                out_toks[k] = picked;
                if (has_guided) g_cur.advance(picked);
                if (!accepted) {
                    if (has_guided) *guided = std::move(g_cur);
                    return k + 1;
                }
            }

            double sum = 0.0;
            size_t keep = 0;
            bool ok_sparse = false;
            eval_slot(max_draft, /*need_draft_check=*/false, ok_sparse, sum, keep);
            if (!ok_sparse) {
                if (!allow_full_fallback) return -1;
                engine.download_slot_logits(logit_base + max_draft, fb_row);
                apply_penalties_span(fb_row.data(), fb_row.size(), sp, hist, out_toks, max_draft);
                build_guided_filtered_dist_span(fb_row.data(), fb_row.size(), sp, probs, sum, keep,
                                                has_guided ? &g_cur : nullptr, gstats);
                if (keep == 0 || sum <= 0.0) {
                    const int32_t fb = argmax_logits_span(fb_row.data(), fb_row.size());
                    out_toks[max_draft] = fb;
                    if (has_guided) { g_cur.advance(fb); *guided = std::move(g_cur); }
                    return max_draft + 1;
                }
            } else if (has_guided && gstats) {
                ++gstats->fast_accepts;
            }
            double target = u01(rng) * sum;
            int32_t picked = probs[0].second;
            for (size_t i = 0; i < keep; ++i) {
                picked = probs[i].second;
                target -= probs[i].first;
                if (target <= 0.0) break;
            }
            out_toks[max_draft] = picked;
            if (has_guided) { g_cur.advance(picked); *guided = std::move(g_cur); }
            return max_draft + 1;
            }
        }
    }

    if (!allow_full_fallback) return -1;
    engine.download_slot_logits_range(logit_base, n_rows, logits_tmp);
    const size_t vocab = logits_tmp.size() / size_t(n_rows);
    GuidedDecoder g_cur;
    if (has_guided) g_cur = *guided;

    if (sp.temperature <= 1e-4f) {
        // Exact greedy verification WITH penalties/guided active
        for (int k = 0; k < max_draft; ++k) {
            float* row = logits_tmp.data() + size_t(k) * vocab;
            apply_penalties_span(row, vocab, sp, hist, out_toks, k);
            const int32_t best = greedy_guided_argmax_span(row, vocab, has_guided ? &g_cur : nullptr, gstats);
            out_toks[k] = best;
            if (out_lps) out_lps[k] = compute_token_logprob_span(row, vocab, best);
            if (has_guided) g_cur.advance(best);
            if (best != draft5[k]) {
                if (has_guided) *guided = std::move(g_cur);
                return k + 1;
            }
        }
        float* last_row = logits_tmp.data() + size_t(max_draft) * vocab;
        apply_penalties_span(last_row, vocab, sp, hist, out_toks, max_draft);
        out_toks[max_draft] = greedy_guided_argmax_span(last_row, vocab, has_guided ? &g_cur : nullptr, gstats);
        if (out_lps) out_lps[max_draft] = compute_token_logprob_span(last_row, vocab, out_toks[max_draft]);
        if (has_guided) { g_cur.advance(out_toks[max_draft]); *guided = std::move(g_cur); }
        return max_draft + 1;
    }

    std::mt19937_64 rng(sp.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    auto& probs = scratch.probs;
    probs.reserve(512);

    for (int k = 0; k < max_draft; ++k) {
        float* row = logits_tmp.data() + size_t(k) * vocab;
        apply_penalties_span(row, vocab, sp, hist, out_toks, k);
        double sum = 0.0;
        size_t keep = 0;
        build_guided_filtered_dist_span(row, vocab, sp, probs, sum, keep, has_guided ? &g_cur : nullptr, gstats);
        if (keep == 0 || sum <= 0.0) {
            out_toks[k] = argmax_logits_span(row, vocab);
            if (out_lps) out_lps[k] = compute_token_logprob_span(row, vocab, out_toks[k]);
            if (has_guided) { g_cur.advance(out_toks[k]); *guided = std::move(g_cur); }
            return k + 1;
        }
        const int32_t dk = draft5[k];
        const bool dk_ok = !has_guided || g_cur.is_unconstrained() || g_cur.is_token_allowed(dk);
        int32_t picked = probs[0].second;
        bool accepted = false;
        if (dk_ok) {
            accepted = g2m::leviathan_verify_step(
                probs, sum, keep, dk, (has_guided && !g_cur.is_unconstrained()) ? nullptr : (q_dists ? &q_dists[k] : nullptr),
                rng, picked);
        } else {
            double target = u01(rng) * sum;
            for (size_t i = 0; i < keep; ++i) {
                picked = probs[i].second;
                target -= probs[i].first;
                if (target <= 0.0) break;
            }
        }
        out_toks[k] = picked;
        if (out_lps) out_lps[k] = compute_token_logprob_span(row, vocab, picked);
        if (has_guided) g_cur.advance(picked);
        if (!accepted) {
            if (has_guided) *guided = std::move(g_cur);
            return k + 1;
        }
    }

    // All max_draft tokens accepted -> sample bonus token from target row +max_draft!
    float* bonus_row = logits_tmp.data() + size_t(max_draft) * vocab;
    apply_penalties_span(bonus_row, vocab, sp, hist, out_toks, max_draft);
    double sum = 0.0;
    size_t keep = 0;
    build_guided_filtered_dist_span(bonus_row, vocab, sp, probs, sum, keep, has_guided ? &g_cur : nullptr, gstats);
    if (keep == 0 || sum <= 0.0) {
        out_toks[max_draft] = argmax_logits_span(bonus_row, vocab);
        if (out_lps) out_lps[max_draft] = compute_token_logprob_span(bonus_row, vocab, out_toks[max_draft]);
        if (has_guided) { g_cur.advance(out_toks[max_draft]); *guided = std::move(g_cur); }
        return max_draft + 1;
    }
    double target = u01(rng) * sum;
    int32_t picked = probs[0].second;
    for (size_t i = 0; i < keep; ++i) {
        picked = probs[i].second;
        target -= probs[i].first;
        if (target <= 0.0) break;
    }
    out_toks[max_draft] = picked;
    if (out_lps) out_lps[max_draft] = compute_token_logprob_span(bonus_row, vocab, picked);
    if (has_guided) { g_cur.advance(picked); *guided = std::move(g_cur); }
    return max_draft + 1;
}

// Phase 3C: Exact lossless S=6 Top-2 Root Speculative Tree verification (greedy-with-penalties + T>0 Leviathan).
// Verify layout: slot 0=anchor, 1=rA, 2=a1, 3=a2, 4=rB, 5=b1; draft5 = [rA, a1, a2, rB, b1].
// Sets *out_branch = 0 (Branch A / reject) or 1 (Branch B won); returns n_emit in [1..4] (or -1 on sparse fallback).
int verify_dspark_stochastic_tree(Dsv41Engine& engine,
                                  const int32_t draft5[5],
                                  const SamplingParams& sp,
                                  const SlotHistory* hist,
                                  std::vector<float>& logits_tmp,
                                  int32_t out_toks[6],
                                  float* out_lps,
                                  int& out_branch,
                                  const g2m::DraftSparseDist* q_dists,
                                  bool allow_sparse_topk,
                                  bool allow_full_fallback,
                                  GuidedDecoder* guided,
                                  GuidedMaskStats* gstats) {
    out_branch = 0;
    const int32_t rA = draft5[0];
    const int32_t rB = draft5[3];
    if (guided && guided->active()) {
        // Legacy S=6 tree path: delegate cleanly to unified verify_dspark_stochastic_gen_tree!
        int32_t toks6[6] = {0, draft5[0], draft5[1], draft5[2], draft5[3], draft5[4]};
        g2m::SpecTreeTopology tr = g2m::SpecTreeTopology::make_legacy_s6_tree(toks6, 0);
        int32_t out_toks12[12]{};
        float out_lps12[12]{};
        int32_t out_path[g2m::SpecTreeTopology::kMaxNodes]{};
        const int n = verify_dspark_stochastic_gen_tree(
            engine, tr, sp, hist, logits_tmp, out_toks12, out_lps ? out_lps12 : nullptr, out_path,
            nullptr, allow_sparse_topk, allow_full_fallback, 0, guided, gstats);
        if (n < 0) return -1;
        for (int k = 0; k < n && k < 6; ++k) {
            out_toks[k] = out_toks12[k];
            if (out_lps) out_lps[k] = out_lps12[k];
            if (out_path[k] >= 4) out_branch = 1;
        }
        return n;
    }

    auto& scratch = tls_sparse_verify_scratch();
    if (allow_sparse_topk && !out_lps && sp.temperature > 1e-4f) {
        auto& sp_vals = scratch.sp_vals;
        auto& sp_idxs = scratch.sp_idxs;
        int k_part = 0;
        if (engine.download_verify_topk_sparse(6, sp_vals, sp_idxs, k_part) && k_part >= 8) {
            constexpr int32_t kVocabSize = 129280;
            const int n_parts = int(sp_vals.size() / (6u * 64u));
            const size_t row_stride = size_t(n_parts) * 64u;
            if (n_parts >= 24 && sp_vals.size() >= 6u * row_stride && sp_idxs.size() >= 6u * row_stride) {
                std::mt19937_64 rng(sp.seed);
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                auto& cand_v = scratch.cand_v;
                auto& cand_id = scratch.cand_id;
                cand_v.resize(size_t(n_parts * k_part));
                cand_id.resize(size_t(n_parts * k_part));
                auto& probs = scratch.probs;
                probs.reserve(size_t(n_parts * k_part));
                auto& fb_row = scratch.fb_row;

                auto eval_slot = [&](int slot_idx, int out_len, int32_t chk0, int32_t chk1,
                                     bool& ok_sparse, double& sum_out, size_t& keep_out) {
                    const float* sv = sp_vals.data() + size_t(slot_idx) * row_stride;
                    const int32_t* si = sp_idxs.data() + size_t(slot_idx) * row_stride;
                    int n_c = 0;
                    float raw_max = -std::numeric_limits<float>::infinity();
                    float worst_part_min = -std::numeric_limits<float>::infinity();
                    bool seen0 = (chk0 < 0);
                    bool seen1 = (chk1 < 0);
                    for (int p = 0; p < n_parts; ++p) {
                        const float* pv = sv + size_t(p) * 64u;
                        const int32_t* pi = si + size_t(p) * 64u;
                        float part_min = std::numeric_limits<float>::infinity();
                        int p_cnt = 0;
                        for (int c = 1; c <= k_part; ++c) {
                            const int32_t tid = pi[c];
                            const float val = pv[c];
                            if (tid < 0 || tid >= kVocabSize || !std::isfinite(val)) continue;
                            cand_id[size_t(n_c)] = tid;
                            cand_v[size_t(n_c)] = val;
                            if (val > raw_max) raw_max = val;
                            if (val < part_min) part_min = val;
                            if (tid == chk0) seen0 = true;
                            if (tid == chk1) seen1 = true;
                            ++n_c;
                            ++p_cnt;
                        }
                        if (p_cnt < k_part) { ok_sparse = false; return; }
                        if (part_min > worst_part_min) worst_part_min = part_min;
                    }
                    const double tail_rel = (n_c > 0 && std::isfinite(raw_max) && std::isfinite(worst_part_min))
                        ? std::exp(double(worst_part_min - raw_max) / double(sp.temperature))
                        : 1.0;
                    int n_strictly_above = 0;
                    if (sp.top_k > 0 && !sp.has_penalties()) {
                        for (int ci = 0; ci < n_c; ++ci) {
                            if (cand_v[size_t(ci)] > worst_part_min) ++n_strictly_above;
                        }
                    }
                    const bool exact_exempt = g2m::sparse_topk_exact_exempt(
                        sp.top_k, sp.min_p, sp.has_penalties(), n_strictly_above, tail_rel);
                    const double tail_lim = sp.has_penalties() ? 1e-5 : 1e-3;
                    if (n_c == 0 || (!exact_exempt && (tail_rel > tail_lim || !seen0 || !seen1))) { ok_sparse = false; return; }
                    apply_penalties_sparse(cand_v.data(), cand_id.data(), size_t(n_c), sp, hist, out_toks, out_len);
                    build_filtered_dist_sparse(cand_v.data(), cand_id.data(), size_t(n_c), sp, probs, sum_out, keep_out);
                    ok_sparse = (keep_out > 0 && sum_out > 0.0);
                };

                auto load_slot = [&](int slot_idx, int out_len, int32_t chk0, int32_t chk1,
                                     double& sum_out, size_t& keep_out, int32_t& fallback_tok) -> int {
                    bool ok_sp = false;
                    eval_slot(slot_idx, out_len, chk0, chk1, ok_sp, sum_out, keep_out);
                    if (ok_sp) return 1;
                    if (!allow_full_fallback) return -1;
                    engine.download_slot_logits(slot_idx, fb_row);
                    apply_penalties_span(fb_row.data(), fb_row.size(), sp, hist, out_toks, out_len);
                    build_filtered_dist_span(fb_row.data(), fb_row.size(), sp, probs, sum_out, keep_out);
                    if (keep_out == 0 || sum_out <= 0.0) {
                        fallback_tok = argmax_logits_span(fb_row.data(), fb_row.size());
                        return 0;
                    }
                    return 1;
                };

                auto sample_bonus = [&](int slot_idx, int out_idx) -> int {
                    double sum = 0.0;
                    size_t keep = 0;
                    int32_t fb_tok = 0;
                    const int st = load_slot(slot_idx, out_idx, -1, -1, sum, keep, fb_tok);
                    if (st < 0) return -1;
                    if (st == 0) { out_toks[out_idx] = fb_tok; return out_idx + 1; }
                    double target = u01(rng) * sum;
                    int32_t picked = probs[0].second;
                    for (size_t i = 0; i < keep; ++i) {
                        picked = probs[i].second;
                        target -= probs[i].first;
                        if (target <= 0.0) break;
                    }
                    out_toks[out_idx] = picked;
                    return out_idx + 1;
                };

                double sum = 0.0;
                size_t keep = 0;
                int32_t fb_tok = 0;
                const int st0 = load_slot(0, 0, rA, rB, sum, keep, fb_tok);
                if (st0 < 0) return -1;
                if (st0 == 0) { out_toks[0] = fb_tok; return 1; }
                int32_t picked0 = probs[0].second;
                const int br = g2m::leviathan_verify_tree2_root(
                    probs, sum, keep, rA, rB, q_dists ? &q_dists[0] : nullptr, rng, picked0);
                out_toks[0] = picked0;
                if (br < 0) return 1;

                if (br == 0) {
                    out_branch = 0;
                    for (int k = 1; k <= 2; ++k) {
                        const int st = load_slot(k, k, draft5[k], -1, sum, keep, fb_tok);
                        if (st < 0) return -1;
                        if (st == 0) { out_toks[k] = fb_tok; return k + 1; }
                        int32_t pk = probs[0].second;
                        const bool acc = g2m::leviathan_verify_step(
                            probs, sum, keep, draft5[k], q_dists ? &q_dists[k] : nullptr, rng, pk);
                        out_toks[k] = pk;
                        if (!acc) return k + 1;
                    }
                    return sample_bonus(3, 3);
                } else {
                    out_branch = 1;
                    const int st4 = load_slot(4, 1, draft5[4], -1, sum, keep, fb_tok);
                    if (st4 < 0) return -1;
                    if (st4 == 0) { out_toks[1] = fb_tok; return 2; }
                    int32_t pk4 = probs[0].second;
                    const bool acc4 = g2m::leviathan_verify_step(
                        probs, sum, keep, draft5[4], q_dists ? &q_dists[4] : nullptr, rng, pk4);
                    out_toks[1] = pk4;
                    if (!acc4) return 2;
                    return sample_bonus(5, 2);
                }
            }
        }
    }

    if (!allow_full_fallback) return -1;
    engine.download_slot_logits_range(0, 6, logits_tmp);
    const size_t vocab = logits_tmp.size() / 6u;

    if (sp.temperature <= 1e-4f) {
        auto greedy_at = [&](int slot_idx, int out_idx) -> int32_t {
            float* row = logits_tmp.data() + size_t(slot_idx) * vocab;
            apply_penalties_span(row, vocab, sp, hist, out_toks, out_idx);
            const int32_t best = argmax_logits_span(row, vocab);
            out_toks[out_idx] = best;
            if (out_lps) out_lps[out_idx] = compute_token_logprob_span(row, vocab, best);
            return best;
        };
        const int32_t b0 = greedy_at(0, 0);
        if (b0 == rA) {
            out_branch = 0;
            if (greedy_at(1, 1) != draft5[1]) return 2;
            if (greedy_at(2, 2) != draft5[2]) return 3;
            greedy_at(3, 3);
            return 4;
        }
        if (b0 == rB) {
            out_branch = 1;
            if (greedy_at(4, 1) != draft5[4]) return 2;
            greedy_at(5, 2);
            return 3;
        }
        out_branch = 0;
        return 1;
    }

    std::mt19937_64 rng(sp.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    auto& probs = scratch.probs;
    probs.reserve(512);
    auto sample_bonus_full = [&](int slot_idx, int out_idx) -> int {
        float* row = logits_tmp.data() + size_t(slot_idx) * vocab;
        apply_penalties_span(row, vocab, sp, hist, out_toks, out_idx);
        double sum = 0.0;
        size_t keep = 0;
        build_filtered_dist_span(row, vocab, sp, probs, sum, keep);
        if (keep == 0 || sum <= 0.0) {
            out_toks[out_idx] = argmax_logits_span(row, vocab);
            if (out_lps) out_lps[out_idx] = compute_token_logprob_span(row, vocab, out_toks[out_idx]);
            return out_idx + 1;
        }
        double target = u01(rng) * sum;
        int32_t picked = probs[0].second;
        for (size_t i = 0; i < keep; ++i) {
            picked = probs[i].second;
            target -= probs[i].first;
            if (target <= 0.0) break;
        }
        out_toks[out_idx] = picked;
        if (out_lps) out_lps[out_idx] = compute_token_logprob_span(row, vocab, picked);
        return out_idx + 1;
    };

    float* row0 = logits_tmp.data();
    apply_penalties_span(row0, vocab, sp, hist, out_toks, 0);
    double sum0 = 0.0;
    size_t keep0 = 0;
    build_filtered_dist_span(row0, vocab, sp, probs, sum0, keep0);
    if (keep0 == 0 || sum0 <= 0.0) {
        out_toks[0] = argmax_logits_span(row0, vocab);
        if (out_lps) out_lps[0] = compute_token_logprob_span(row0, vocab, out_toks[0]);
        return 1;
    }
    int32_t picked0 = probs[0].second;
    const int br = g2m::leviathan_verify_tree2_root(
        probs, sum0, keep0, rA, rB, q_dists ? &q_dists[0] : nullptr, rng, picked0);
    out_toks[0] = picked0;
    if (out_lps) out_lps[0] = compute_token_logprob_span(row0, vocab, picked0);
    if (br < 0) return 1;

    if (br == 0) {
        out_branch = 0;
        for (int k = 1; k <= 2; ++k) {
            float* row = logits_tmp.data() + size_t(k) * vocab;
            apply_penalties_span(row, vocab, sp, hist, out_toks, k);
            double sum = 0.0;
            size_t keep = 0;
            build_filtered_dist_span(row, vocab, sp, probs, sum, keep);
            if (keep == 0 || sum <= 0.0) {
                out_toks[k] = argmax_logits_span(row, vocab);
                if (out_lps) out_lps[k] = compute_token_logprob_span(row, vocab, out_toks[k]);
                return k + 1;
            }
            int32_t pk = probs[0].second;
            const bool acc = g2m::leviathan_verify_step(
                probs, sum, keep, draft5[k], q_dists ? &q_dists[k] : nullptr, rng, pk);
            out_toks[k] = pk;
            if (out_lps) out_lps[k] = compute_token_logprob_span(row, vocab, pk);
            if (!acc) return k + 1;
        }
        return sample_bonus_full(3, 3);
    } else {
        out_branch = 1;
        float* row4 = logits_tmp.data() + 4u * vocab;
        apply_penalties_span(row4, vocab, sp, hist, out_toks, 1);
        double sum = 0.0;
        size_t keep = 0;
        build_filtered_dist_span(row4, vocab, sp, probs, sum, keep);
        if (keep == 0 || sum <= 0.0) {
            out_toks[1] = argmax_logits_span(row4, vocab);
            if (out_lps) out_lps[1] = compute_token_logprob_span(row4, vocab, out_toks[1]);
            return 2;
        }
        int32_t pk4 = probs[0].second;
        const bool acc4 = g2m::leviathan_verify_step(
            probs, sum, keep, draft5[4], q_dists ? &q_dists[4] : nullptr, rng, pk4);
        out_toks[1] = pk4;
        if (out_lps) out_lps[1] = compute_token_logprob_span(row4, vocab, pk4);
        if (!acc4) return 2;
        return sample_bonus_full(5, 2);
    }
}

// Phase 8 W1.1: Exact lossless Eq. 11 verification over ANY rooted 0Tr-FGCB-Tree topology!
// Supports fast sparse top-k verification (checking every child token is covered) + exact full-logits fallback,
// greedy with logprobs/penalties (T <= 1e-4), and T > 0 lossless without-replacement tree rejection sampling.
int verify_dspark_stochastic_gen_tree(Dsv41Engine& engine,
                                      const g2m::SpecTreeTopology& tree,
                                      const SamplingParams& sp,
                                      const SlotHistory* hist,
                                      std::vector<float>& logits_tmp,
                                      int32_t out_toks[12],
                                      float* out_lps,
                                      int32_t out_path[g2m::SpecTreeTopology::kMaxNodes],
                                      const g2m::DraftSparseDist* q_dists,
                                      bool allow_sparse_topk,
                                      bool allow_full_fallback,
                                      int slot_offset,
                                      GuidedDecoder* guided,
                                      GuidedMaskStats* gstats) {
    const int n_slots = std::clamp(std::max(tree.n_nodes, tree.target_n), 1, 12);
    const bool has_guided = (guided != nullptr && guided->active());

    auto& scratch = tls_sparse_verify_scratch();
    if (allow_sparse_topk && !out_lps && sp.temperature > 1e-4f) {
        auto& sp_vals = scratch.sp_vals;
        auto& sp_idxs = scratch.sp_idxs;
        int k_part = 0;
        if (engine.download_verify_topk_sparse_range(slot_offset, n_slots, sp_vals, sp_idxs, k_part) && k_part >= 8) {
            constexpr int32_t kVocabSize = 129280;
            const int n_parts = int(sp_vals.size() / (size_t(n_slots) * 64u));
            const size_t row_stride = size_t(n_parts) * 64u;
            if (n_parts >= 24 && sp_vals.size() >= size_t(n_slots) * row_stride &&
                sp_idxs.size() >= size_t(n_slots) * row_stride) {
                std::mt19937_64 rng(sp.seed);
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                auto& cand_v = scratch.cand_v;
                auto& cand_id = scratch.cand_id;
                cand_v.resize(size_t(n_parts * k_part));
                cand_id.resize(size_t(n_parts * k_part));
                auto& probs = scratch.probs;
                probs.reserve(size_t(n_parts * k_part));
                auto& fb_row = scratch.fb_row;
                GuidedDecoder g_cur;
                if (has_guided) g_cur = *guided;

                auto eval_slot = [&](int slot_idx, int out_len, const int32_t* chk_toks, int n_chk,
                                     bool& ok_sparse, double& sum_out, size_t& keep_out) {
                    const bool g_con = has_guided && !g_cur.is_unconstrained();
                    const float* sv = sp_vals.data() + size_t(slot_idx) * row_stride;
                    const int32_t* si = sp_idxs.data() + size_t(slot_idx) * row_stride;
                    int n_c = 0;
                    float raw_max = -std::numeric_limits<float>::infinity();
                    float allowed_max = -std::numeric_limits<float>::infinity();
                    float worst_part_min = -std::numeric_limits<float>::infinity();
                    uint32_t seen_mask = 0u;
                    const uint32_t want_mask = (n_chk > 0) ? ((1u << uint32_t(n_chk)) - 1u) : 0u;
                    for (int p = 0; p < n_parts; ++p) {
                        const float* pv = sv + size_t(p) * 64u;
                        const int32_t* pi = si + size_t(p) * 64u;
                        float part_min = std::numeric_limits<float>::infinity();
                        int p_cnt = 0;
                        for (int c = 1; c <= k_part; ++c) {
                            const int32_t tid = pi[c];
                            const float val = pv[c];
                            if (tid < 0 || tid >= kVocabSize || !std::isfinite(val)) continue;
                            if (val > raw_max) raw_max = val;
                            if (val < part_min) part_min = val;
                            ++p_cnt;
                            if (g_con && !g_cur.is_token_allowed(tid)) continue;
                            cand_id[size_t(n_c)] = tid;
                            cand_v[size_t(n_c)] = val;
                            if (val > allowed_max) allowed_max = val;
                            for (int ci = 0; ci < n_chk; ++ci) {
                                if (tid == chk_toks[ci]) seen_mask |= (1u << uint32_t(ci));
                            }
                            ++n_c;
                        }
                        if (p_cnt < k_part) { ok_sparse = false; return; }
                        if (part_min > worst_part_min) worst_part_min = part_min;
                    }
                    const float ref_max = g_con ? allowed_max : raw_max;
                    const double tail_rel = (n_c > 0 && std::isfinite(ref_max) && std::isfinite(worst_part_min))
                        ? std::exp(double(worst_part_min - ref_max) / double(sp.temperature))
                        : 1.0;
                    int n_strictly_above = 0;
                    if (sp.top_k > 0 && !sp.has_penalties()) {
                        for (int ci = 0; ci < n_c; ++ci) {
                            if (cand_v[size_t(ci)] > worst_part_min) ++n_strictly_above;
                        }
                    }
                    const bool exact_exempt = g2m::sparse_topk_exact_exempt(
                        sp.top_k, sp.min_p, sp.has_penalties(), n_strictly_above, tail_rel);
                    const double tail_lim = sp.has_penalties() ? 1e-5 : 1e-3;
                    if (n_c == 0 || (!exact_exempt && (tail_rel > tail_lim || (seen_mask != want_mask)))) {
                        ok_sparse = false;
                        return;
                    }
                    apply_penalties_sparse(cand_v.data(), cand_id.data(), size_t(n_c), sp, hist, out_toks, out_len);
                    build_filtered_dist_sparse(cand_v.data(), cand_id.data(), size_t(n_c), sp, probs, sum_out, keep_out);
                    ok_sparse = (keep_out > 0 && sum_out > 0.0);
                };

                auto load_slot = [&](int slot_idx, int out_len, const int32_t* chk_toks, int n_chk,
                                     double& sum_out, size_t& keep_out, int32_t& fallback_tok) -> int {
                    bool ok_sp = false;
                    eval_slot(slot_idx, out_len, chk_toks, n_chk, ok_sp, sum_out, keep_out);
                    if (ok_sp) {
                        if (has_guided && gstats) ++gstats->fast_accepts;
                        return 1;
                    }
                    if (!allow_full_fallback) return -1;
                    engine.download_slot_logits(slot_offset + slot_idx, fb_row);
                    apply_penalties_span(fb_row.data(), fb_row.size(), sp, hist, out_toks, out_len);
                    build_guided_filtered_dist_span(fb_row.data(), fb_row.size(), sp, probs, sum_out, keep_out,
                                                    has_guided ? &g_cur : nullptr, gstats);
                    if (keep_out == 0 || sum_out <= 0.0) {
                        fallback_tok = argmax_logits_span(fb_row.data(), fb_row.size());
                        return 0;
                    }
                    return 1;
                };

                int u = 0;
                int n_emit = 0;
                while (n_emit < 12) {
                    out_path[n_emit] = u;
                    int raw_ch[g2m::SpecTreeTopology::kMaxNodes]{};
                    const int n_raw = tree.children_of(u, raw_ch);
                    int ch_slots[g2m::SpecTreeTopology::kMaxNodes]{};
                    int32_t ch_toks[g2m::SpecTreeTopology::kMaxNodes]{};
                    int n_ch = 0;
                    const bool g_con = has_guided && !g_cur.is_unconstrained();
                    for (int r = 0; r < n_raw; ++r) {
                        const int32_t ct = tree.tok[raw_ch[r]];
                        if (!g_con || g_cur.is_token_allowed(ct)) {
                            ch_slots[n_ch] = raw_ch[r];
                            ch_toks[n_ch] = ct;
                            ++n_ch;
                        }
                    }

                    double sum = 0.0;
                    size_t keep = 0;
                    int32_t fb_tok = 0;
                    const int st = load_slot(u, n_emit, ch_toks, n_ch, sum, keep, fb_tok);
                    if (st < 0) return -1;
                    if (st == 0) {
                        out_toks[n_emit] = fb_tok;
                        if (has_guided) { g_cur.advance(fb_tok); *guided = std::move(g_cur); }
                        return n_emit + 1;
                    }
                    if (n_ch == 0) {
                        double target = u01(rng) * sum;
                        int32_t picked = probs[0].second;
                        for (size_t i = 0; i < keep; ++i) {
                            picked = probs[i].second;
                            target -= probs[i].first;
                            if (target <= 0.0) break;
                        }
                        out_toks[n_emit] = picked;
                        if (has_guided) { g_cur.advance(picked); *guided = std::move(g_cur); }
                        return n_emit + 1;
                    }
                    int32_t picked = probs[0].second;
                    const g2m::DraftSparseDist* qu =
                        (!g_con && q_dists && !q_dists[u].entries.empty()) ? &q_dists[u] : nullptr;
                    const int acc_r = g2m::leviathan_verify_tree_node_eq11(
                        probs, sum, keep, ch_toks, n_ch, qu, rng, picked);
                    out_toks[n_emit++] = picked;
                    if (has_guided) g_cur.advance(picked);
                    if (acc_r < 0) {
                        if (has_guided) *guided = std::move(g_cur);
                        return n_emit;
                    }
                    u = ch_slots[acc_r];
                }
                if (has_guided) *guided = std::move(g_cur);
                return n_emit;
            }
        }
    }

    if (!allow_full_fallback) return -1;
    engine.download_slot_logits_range(slot_offset, n_slots, logits_tmp);
    const size_t vocab = logits_tmp.size() / size_t(n_slots);
    GuidedDecoder g_cur;
    if (has_guided) g_cur = *guided;

    if (sp.temperature <= 1e-4f) {
        int u = 0;
        int n_emit = 0;
        while (n_emit < 12) {
            out_path[n_emit] = u;
            float* row = logits_tmp.data() + size_t(u) * vocab;
            apply_penalties_span(row, vocab, sp, hist, out_toks, n_emit);
            const int32_t best = greedy_guided_argmax_span(row, vocab, has_guided ? &g_cur : nullptr, gstats);
            out_toks[n_emit] = best;
            if (out_lps) out_lps[n_emit] = compute_token_logprob_span(row, vocab, best);
            if (has_guided) g_cur.advance(best);
            ++n_emit;
            int ch_slots[g2m::SpecTreeTopology::kMaxNodes]{};
            const int n_ch = tree.children_of(u, ch_slots);
            int next_u = -1;
            for (int r = 0; r < n_ch; ++r) {
                if (tree.tok[ch_slots[r]] == best) {
                    next_u = ch_slots[r];
                    break;
                }
            }
            if (next_u < 0) break;
            u = next_u;
        }
        if (has_guided) *guided = std::move(g_cur);
        return n_emit;
    }

    std::mt19937_64 rng(sp.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    auto& probs = scratch.probs;
    probs.reserve(512);

    int u = 0;
    int n_emit = 0;
    while (n_emit < 12) {
        out_path[n_emit] = u;
        float* row = logits_tmp.data() + size_t(u) * vocab;
        apply_penalties_span(row, vocab, sp, hist, out_toks, n_emit);
        const bool g_con = has_guided && !g_cur.is_unconstrained();
        double sum = 0.0;
        size_t keep = 0;
        build_guided_filtered_dist_span(row, vocab, sp, probs, sum, keep, has_guided ? &g_cur : nullptr, gstats);
        if (keep == 0 || sum <= 0.0) {
            const int32_t best = argmax_logits_span(row, vocab);
            out_toks[n_emit] = best;
            if (out_lps) out_lps[n_emit] = compute_token_logprob_span(row, vocab, best);
            if (has_guided) { g_cur.advance(best); *guided = std::move(g_cur); }
            return n_emit + 1;
        }
        int raw_ch[g2m::SpecTreeTopology::kMaxNodes]{};
        const int n_raw = tree.children_of(u, raw_ch);
        int ch_slots[g2m::SpecTreeTopology::kMaxNodes]{};
        int32_t ch_toks[g2m::SpecTreeTopology::kMaxNodes]{};
        int n_ch = 0;
        for (int r = 0; r < n_raw; ++r) {
            const int32_t ct = tree.tok[raw_ch[r]];
            if (!g_con || g_cur.is_token_allowed(ct)) {
                ch_slots[n_ch] = raw_ch[r];
                ch_toks[n_ch] = ct;
                ++n_ch;
            }
        }
        if (n_ch == 0) {
            double target = u01(rng) * sum;
            int32_t picked = probs[0].second;
            for (size_t i = 0; i < keep; ++i) {
                picked = probs[i].second;
                target -= probs[i].first;
                if (target <= 0.0) break;
            }
            out_toks[n_emit] = picked;
            if (out_lps) out_lps[n_emit] = compute_token_logprob_span(row, vocab, picked);
            if (has_guided) { g_cur.advance(picked); *guided = std::move(g_cur); }
            return n_emit + 1;
        }
        int32_t picked = probs[0].second;
        const g2m::DraftSparseDist* qu =
            (!g_con && q_dists && !q_dists[u].entries.empty()) ? &q_dists[u] : nullptr;
        const int acc_r = g2m::leviathan_verify_tree_node_eq11(
            probs, sum, keep, ch_toks, n_ch, qu, rng, picked);
        out_toks[n_emit] = picked;
        if (out_lps) out_lps[n_emit] = compute_token_logprob_span(row, vocab, picked);
        if (has_guided) g_cur.advance(picked);
        ++n_emit;
        if (acc_r < 0) {
            if (has_guided) *guided = std::move(g_cur);
            return n_emit;
        }
        u = ch_slots[acc_r];
    }
    if (has_guided) *guided = std::move(g_cur);
    return n_emit;
}

void execute_rpc_command(Dsv41Engine& engine, ShmCoord& coord, int rank, ServerRpcBoard* rpc,
                         std::vector<float>& logits_tmp, SlotHistory slot_hist[kMaxSlotsPerRank],
                         LocalPrefixStore& pfx_store, PrefixShmPool& pfx_pool, int slots_per_rank,
                         GuidedRuntimeCtx* guided_ctx) {
    // Route 2A invariant: StepFrameControl is strictly read-only (`const`) on every worker.
    const g2m::StepFrameControl& ctrl = rpc->ctrl;
    if (ctrl.hdr.abi_ver != g2m::kStepFrameAbiVersion) {
        coord.signal_error();
        return;
    }
    const g2m::StepFrameKind kind = ctrl.hdr.kind;
    const int dummy_slot = slots_per_rank;
    const bool tp4 = engine.tp4_dense_enabled();
    const bool single_dp = (engine.dp_groups() == 1);
    const int dp_r = engine.dp_rank();
    const bool is_dp_leader = (engine.tp_rank() == 0);
    auto flush_gstats = [&](const GuidedMaskStats& gs) {
        if (gs.cache_hits) rpc->telemetry.guided_mask_cache_hits.fetch_add(gs.cache_hits, std::memory_order_relaxed);
        if (gs.cache_misses) rpc->telemetry.guided_mask_cache_misses.fetch_add(gs.cache_misses, std::memory_order_relaxed);
        if (gs.total_mask_ns) rpc->telemetry.guided_mask_total_ns.fetch_add(gs.total_mask_ns, std::memory_order_relaxed);
        if (gs.fast_accepts) rpc->telemetry.guided_fast_accepts_total.fetch_add(gs.fast_accepts, std::memory_order_relaxed);
        if (gs.interventions) rpc->telemetry.guided_mask_interventions_total.fetch_add(gs.interventions, std::memory_order_relaxed);
    };
    auto reset_slot_hist_with_replay = [&](int s, const int32_t* ptoks, int n_toks, int replay_start) {
        if (s < 0 || s >= slots_per_rank) return;
        if (!ptoks || n_toks <= 0) {
            slot_hist[s].clear();
            return;
        }
        if (replay_start > 0 && replay_start < n_toks) {
            slot_hist[s].reset_with_prompt(ptoks, replay_start);
            for (int k = replay_start; k < n_toks; ++k) slot_hist[s].add_gen(ptoks[k]);
        } else {
            slot_hist[s].reset_with_prompt(ptoks, n_toks);
        }
    };
    auto bind_guided_slot = [&](int s, const char* spec_buf, uint32_t spec_len,
                                const int32_t* replay_toks = nullptr,
                                int replay_start = 0, int replay_end = 0) {
        if (!guided_ctx || !guided_ctx->enabled || !guided_ctx->vocab || s < 0 || s >= slots_per_rank) return;
        if (spec_len == 0 || !spec_buf) {
            guided_ctx->clear_slot(s);
            return;
        }
        CompiledGuidedGrammar gram;
        std::string gerr;
        if (guided_ctx->grammar_cache.get_or_compile(std::string_view(spec_buf, spec_len), *guided_ctx->vocab, gram, gerr) &&
            gram.valid()) {
            guided_ctx->slot_guided[s] = std::make_unique<GuidedDecoder>(guided_ctx->vocab, std::move(gram));
            if (replay_toks && replay_start > 0 && replay_start < replay_end) {
                GuidedDecoder* gd = guided_ctx->slot_guided[s].get();
                for (int k = replay_start; k < replay_end; ++k) {
                    gd->advance(replay_toks[k]);
                }
            }
            rpc->telemetry.guided_requests_total.fetch_add(1, std::memory_order_relaxed);
        } else {
            guided_ctx->clear_slot(s);
        }
    };
    auto apply_guided_tok0 = [&](int own_slot, int32_t raw_nt, std::vector<float>& logits_vec,
                                 const SamplingParams& sp, float& out_lp) -> int32_t {
        GuidedDecoder* gd = guided_ctx ? guided_ctx->get(own_slot) : nullptr;
        int32_t nt = raw_nt;
        GuidedMaskStats gs{};
        if (sp.need_cpu_logits()) {
            nt = sample_logits(logits_vec, sp, &slot_hist[own_slot], gd, &gs);
            if (sp.want_logprobs) out_lp = compute_token_logprob(logits_vec, nt);
            if (gd) {
                rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                gd->advance(nt);
                flush_gstats(gs);
                guided_ctx->schedule_shadow_prefetch(gd);
            }
        } else if (gd) {
            rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
            if (gd->is_unconstrained() || gd->is_token_allowed(nt)) {
                rpc->telemetry.guided_fast_accepts_total.fetch_add(1, std::memory_order_relaxed);
                gd->advance(nt);
            } else if (!logits_vec.empty()) {
                nt = gd->argmax_allowed_logits(logits_vec.data(), logits_vec.size(), &gs);
                gd->advance(nt);
                rpc->telemetry.guided_mask_interventions_total.fetch_add(1, std::memory_order_relaxed);
                flush_gstats(gs);
            }
            guided_ctx->schedule_shadow_prefetch(gd);
        }
        return nt;
    };
    auto bind_vl_spans_from = [&](MmappedVlSpans& mm, const RpcVlSpan* spans, int raw_cnt,
                                  int32_t range_lo, int32_t range_hi, bool map_data) -> const std::vector<VlSpan>* {
        const int cnt = std::clamp<int>(raw_cnt, 0, kMaxRpcVlSpans);
        if (cnt <= 0 || !spans) return nullptr;
        mm.spans.reserve(size_t(cnt));
        for (int i = 0; i < cnt; ++i) {
            const auto& rs = spans[i];
            const bool overlaps = map_data && (rs.shm_path[0] != '\0') &&
                                  (rs.start_pos < range_hi) && (rs.start_pos + rs.n_tokens > range_lo);
            if (overlaps) {
                mm.map_span(rs.start_pos, rs.n_tokens, rs.n_bytes, rs.sha256, rs.shm_path);
            } else {
                VlSpan s;
                s.start_pos = rs.start_pos;
                s.n_tokens = rs.n_tokens;
                s.bf16_data = nullptr;
                std::memcpy(s.sha256.data(), rs.sha256, 32u);
                mm.spans.push_back(s);
            }
        }
        return &mm.spans;
    };
    auto bind_rpc_vl_spans = [&](MmappedVlSpans& mm, int raw_cnt, int32_t range_lo, int32_t range_hi, bool map_data) -> const std::vector<VlSpan>* {
        return bind_vl_spans_from(mm, rpc->arena.pf_vl_spans, raw_cnt, range_lo, range_hi, map_data);
    };
    if (kind == g2m::StepFrameKind::PrefillSingle) {
        const g2m::PrefillSlicePayload& pf = ctrl.body.pf_slice;
        const bool in_owner_group = (dp_r == pf.target_rank);
        const bool is_owner = in_owner_group && is_dp_leader;
        const int slot = pf.replicate_slot0 ? 0 : (in_owner_group ? pf.target_slot : dummy_slot);
        const bool copy_lg = in_owner_group && (pf.sp.need_cpu_logits() || pf.guided_need_tok0 != 0);
        const bool any_plp = (pf.want_prompt_logprobs != 0);
        const bool want_plp = is_owner && any_plp;
        std::vector<PromptTokenLogprob> prompt_lps;
        MmappedVlSpans vl_mm;
        ScopedVlSpans vl_guard(engine, bind_rpc_vl_spans(vl_mm, pf.vl_span_cnt, 0, pf.n_tokens, /*map_data=*/true));
        const bool dp_iso = (!single_dp && pf.dp_isolated != 0 && !pf.replicate_slot0);
        const bool discard_dummy = (dp_iso && !in_owner_group);
        ScopedDummySinkSlot dummy_sink_guard(engine, discard_dummy ? dummy_slot : -1);
        engine.reset_slot(slot);
        int rmin = 0;
        const auto hk0 = engine.host_kv_stats_v2();
        auto res = engine.prefill_slot_range(slot, rpc->arena.pf_tokens, pf.n_tokens, 0, pf.n_tokens, rmin,
                                             /*dp_mode=*/dp_iso, /*copy_logits=*/copy_lg, nullptr,
                                             (any_plp && in_owner_group) ? &prompt_lps : nullptr,
                                             /*disable_replay=*/any_plp);
        const auto hk1 = engine.host_kv_stats_v2();
        if (pf.replicate_slot0 ? (rank == 0) : is_owner) {
            rpc->res.pf_stage_upload_us =
                (hk1.stage_upload_us >= hk0.stage_upload_us) ? (hk1.stage_upload_us - hk0.stage_upload_us) : 0ull;
            rpc->res.pf_stage_used = (hk1.stage_borrows > hk0.stage_borrows) ? 1 : 0;
        }
        if (is_owner) {
            const int own_slot = pf.target_slot;
            reset_slot_hist_with_replay(own_slot, rpc->arena.pf_tokens, pf.n_tokens, pf.guided_replay_start);
            bind_guided_slot(own_slot, rpc->arena.pf_guided_spec, uint32_t(std::max(0, pf.guided_len)),
                             rpc->arena.pf_tokens, pf.guided_replay_start, pf.n_tokens);
            float lp = 0.0f;
            const int32_t nt = apply_guided_tok0(own_slot, res.next_token, res.logits, pf.sp, lp);
            if (pf.sp.need_cpu_logits() && pf.sp.want_logprobs) rpc->res.out_logprobs[dp_r][own_slot] = lp;
            slot_hist[own_slot].add_gen(nt);
            rpc->res.out_tokens[dp_r][own_slot] = nt;
            rpc->res.out_rmin[dp_r][own_slot] = rmin;
            if (want_plp) {
                const int32_t n_plp = std::min<int32_t>(int32_t(prompt_lps.size()), int32_t(kMaxPromptLpTokens));
                rpc->res.pf_prompt_lp_count = n_plp;
                for (int32_t i = 0; i < n_plp; ++i) rpc->arena.pf_prompt_lps[i] = prompt_lps[size_t(i)];
            } else {
                rpc->res.pf_prompt_lp_count = 0;
            }
        } else if (!in_owner_group && !pf.replicate_slot0 && (engine.kv_paged_enabled() || engine.host_kv_offload_enabled())) {
            engine.kv_release(dummy_slot);
        }
    } else if (kind == g2m::StepFrameKind::PrefillSlice) {
        const g2m::PrefillSlicePayload& pf = ctrl.body.pf_slice;
        const bool in_owner_group = (dp_r == pf.target_rank);
        const bool is_owner = in_owner_group && is_dp_leader;
        const bool dp_resume = !single_dp && !pf.use_dummy;
        const int slot = pf.use_dummy
                             ? dummy_slot
                             : (pf.replicate_slot0 ? 0 : (in_owner_group ? pf.target_slot : dummy_slot));
        const bool is_final = ((pf.is_final_slice & 1) != 0);
        const bool allow_cross_ov128 = ((pf.is_final_slice & 2) != 0);
        const bool use_dp_buf = (pf.use_dp_buf != 0);
        const int32_t* ptoks = use_dp_buf ? rpc->arena.dp_pf_tokens[0] : rpc->arena.pf_tokens;
        const char* gspec = use_dp_buf ? rpc->arena.dp_pf_guided_spec[0] : rpc->arena.pf_guided_spec;
        const uint32_t glen = uint32_t(std::max(0, pf.guided_len));
        const uint8_t gtok0 = pf.guided_need_tok0;
        const bool copy_lg = is_final && in_owner_group && (pf.sp.need_cpu_logits() || gtok0 != 0);
        if (dp_resume && !in_owner_group) {
            // Multi-DP ResumeParked: only owner DP group holds the parked KV in [0..start_off);
            // non-owner DP groups execute an isolated dp_mode=true dummy slice of identical token count
            // so AllGather/ReduceScatter stays 100% lockstep without injecting stale KV into owner!
            ScopedDummySinkSlot dummy_sink_guard(engine, dummy_slot);
            engine.reset_slot(dummy_slot);
            const int n_slice = std::max(1, pf.end_off - pf.start_off);
            int rmin_dummy = 0;
            (void)engine.prefill_slot_range(dummy_slot, ptoks + pf.start_off, n_slice,
                                            0, n_slice, rmin_dummy,
                                            /*dp_mode=*/true, /*copy_logits=*/false);
            if (engine.kv_paged_enabled() || engine.host_kv_offload_enabled()) {
                engine.kv_release(dummy_slot);
            }
        } else {
            MmappedVlSpans vl_mm;
            ScopedVlSpans vl_guard(engine, use_dp_buf
                ? nullptr
                : bind_rpc_vl_spans(vl_mm, pf.vl_span_cnt, std::max<int32_t>(0, pf.start_off - 256),
                                    pf.end_off, /*map_data=*/true));
            if (pf.reset_slot) engine.reset_slot(slot);
            if (rank == 0 && pf.interior_cnt > 0) {
                std::vector<int> ipos;
                ipos.reserve(size_t(pf.interior_cnt));
                for (int k = 0; k < pf.interior_cnt && k < 4; ++k) ipos.push_back(pf.interior_pos[k]);
                engine.arm_interior_swa_capture(ipos);
            }
            const auto hk0 = engine.host_kv_stats_v2();
            int rmin = pf.replay_min_pos;
            auto res = engine.prefill_slot_range(slot, ptoks, pf.n_tokens,
                                                 pf.start_off, pf.end_off, rmin,
                                                 /*dp_mode=*/dp_resume, /*copy_logits=*/copy_lg,
                                                 nullptr, nullptr, /*disable_replay=*/false,
                                                 /*allow_cross_slice_ov128=*/allow_cross_ov128);
            const auto hk1 = engine.host_kv_stats_v2();
            if (dp_resume ? is_owner : (rank == 0)) {
                rpc->res.pf_stage_upload_us =
                    (hk1.stage_upload_us >= hk0.stage_upload_us) ? (hk1.stage_upload_us - hk0.stage_upload_us) : 0ull;
                rpc->res.pf_stage_used = (hk1.stage_borrows > hk0.stage_borrows) ? 1 : 0;
                if (pf.target_rank >= 0 && pf.target_rank < int32_t(g2m::kStepFrameMaxRanks) &&
                    pf.target_slot >= 0 && pf.target_slot < int32_t(g2m::kStepFrameMaxSlotsPerRank)) {
                    rpc->res.out_rmin[pf.target_rank][pf.target_slot] = rmin;
                }
            }
            if (is_final && is_owner) {
                const int own_slot = pf.target_slot;
                reset_slot_hist_with_replay(own_slot, ptoks, pf.n_tokens, pf.guided_replay_start);
                if (pf.guided_bind != 0 || glen > 0 || pf.reset_slot != 0) {
                    bind_guided_slot(own_slot, gspec, glen, ptoks, pf.guided_replay_start, pf.n_tokens);
                }
                float lp = 0.0f;
                const int32_t nt = apply_guided_tok0(own_slot, res.next_token, res.logits, pf.sp, lp);
                if (pf.sp.need_cpu_logits() && pf.sp.want_logprobs) rpc->res.out_logprobs[dp_r][own_slot] = lp;
                slot_hist[own_slot].add_gen(nt);
                rpc->res.out_tokens[dp_r][own_slot] = nt;
                rpc->res.pf_prompt_lp_count = 0;
            }
        }
    } else if (kind == g2m::StepFrameKind::PrefixSave) {
        const g2m::PrefixOpPayload& pfx = ctrl.body.prefix;
        MmappedVlSpans vl_mm;
        ScopedVlSpans vl_guard(engine, bind_rpc_vl_spans(vl_mm, pfx.vl_span_cnt, 0, pfx.len, /*map_data=*/false));
        if (pfx.use_radix) {
            const int W = engine.config().world_size;
            if (pfx.shm_share && pfx.owner_rank < 0 && W > 1 && pfx.num_blocks >= W - 1) {
                // Replicated dummy_slot in shared /dev/shm mode: load-balanced parallel sharded D2H!
                // Rank 0 pays win_kv D2H + CPU SWA pack (~24 blocks equiv), so give Ranks 1..W-1 more blocks!
                const int nb = pfx.num_blocks;
                constexpr int kCkptEquivBlocks = 24;
                const int r0_n = std::max(0, (nb + kCkptEquivBlocks) / W - kCkptEquivBlocks);
                const int rem_b = nb - r0_n;
                const int k0 = (rank == 0) ? 0 : (r0_n + ((rank - 1) * rem_b) / (W - 1));
                const int k1 = (rank == 0) ? r0_n : (r0_n + (rank * rem_b) / (W - 1));
                const int my_n = k1 - k0;
                uint8_t* bptrs[kMaxRadixBlocks];
                for (int k = 0; k < my_n; ++k) {
                    bptrs[k] = pfx_pool.block_ptr(uint32_t(rpc->arena.pfx_block_slots[k0 + k]));
                }
                const bool do_ckpt = (rank == 0);
                uint8_t* cptr = do_ckpt ? pfx_pool.ckpt_ptr(uint32_t(pfx.ckpt_slot)) : nullptr;
                const int32_t* ptoks = (pfx.has_tokens != 0) ? rpc->arena.pf_tokens : nullptr;
                engine.snapshot_kv_radix(pfx.slot, pfx.len, pfx.full_40l != 0,
                                         pfx.first_block + k0, my_n, bptrs,
                                         cptr, do_ckpt ? size_t(pfx.ckpt_bytes) : 0u, do_ckpt, ptoks);
            } else {
                const int owner_dp = std::max(0, int(pfx.owner_rank));
                const bool is_save_leader = (dp_r == owner_dp) && is_dp_leader;
                const bool is_save_tp_peer = tp4 && (dp_r == owner_dp) && !is_dp_leader;
                if (!pfx.shm_share || is_save_leader) {
                    uint8_t* bptrs[kMaxRadixBlocks];
                    for (int k = 0; k < pfx.num_blocks; ++k) {
                        bptrs[k] = pfx_pool.block_ptr(uint32_t(rpc->arena.pfx_block_slots[k]));
                    }
                    uint8_t* cptr = pfx_pool.ckpt_ptr(uint32_t(pfx.ckpt_slot));
                    const int32_t* ptoks = (pfx.has_tokens != 0) ? rpc->arena.pf_tokens : nullptr;
                    engine.snapshot_kv_radix(pfx.slot, pfx.len, pfx.full_40l != 0,
                                             pfx.first_block, pfx.num_blocks, bptrs,
                                             cptr, size_t(pfx.ckpt_bytes), /*save_ckpt=*/true, ptoks);
                } else if (is_save_tp_peer && pfx.has_tokens != 0) {
                    // Keep all TP4 ranks in the owning DP group symmetric in IdxPagePool CoW shared-page registration (zero DMA).
                    engine.snapshot_kv_radix(pfx.slot, pfx.len, pfx.full_40l != 0,
                                             0, 0, nullptr, nullptr, 0u, /*save_ckpt=*/false, rpc->arena.pf_tokens);
                }
            }
        } else {
            engine.snapshot_kv_prefix(pfx.slot, pfx.len, pfx.replay_min_pos,
                                      pfx.full_40l != 0, pfx_store.snapshots[pfx.cache_id]);
        }
    } else if (kind == g2m::StepFrameKind::PrefixLoad) {
        const g2m::PrefixOpPayload& pfx = ctrl.body.prefix;
        const bool match_r = single_dp || (pfx.owner_rank < 0) || (dp_r == pfx.owner_rank);
        const bool allow_sharded_ag = (single_dp || pfx.owner_rank < 0);
        const int32_t* ptoks = rpc->arena.pf_tokens;
        const char* gspec = rpc->arena.pf_guided_spec;
        const int ws = engine.config().world_size;
        bool local_ok = true;
        MmappedVlSpans vl_mm;
        const std::vector<VlSpan>* bound_vl = nullptr;
        const uint8_t* bptrs[kMaxRadixBlocks]{};
        uint64_t bdevvas[kMaxRadixBlocks]{};
        const uint8_t* cptr = nullptr;
        if (match_r) {
            try {
                bound_vl = bind_rpc_vl_spans(vl_mm, pfx.vl_span_cnt, 0, pfx.len, /*map_data=*/false);
                if (pfx.use_radix) {
                    for (int k = 0; k < pfx.num_blocks; ++k) {
                        const uint32_t bsl = uint32_t(rpc->arena.pfx_block_slots[k]);
                        bptrs[k] = pfx_pool.block_ptr_const(bsl);
                        bdevvas[k] = pfx_pool.block_dev_va(bsl);
                    }
                    cptr = pfx_pool.ckpt_ptr_const(uint32_t(pfx.ckpt_slot));
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[prefix_load] rank %d setup failed (falling back cleanly): %s\n", rank, e.what());
                local_ok = false;
            }
        }
        // When sharded HCCL AllGather may run inside restore_kv_radix, verify ALL ranks passed setup first
        // so a single-rank VL/pool error never leaves healthy peers deadlocked in comm_->all_gather().
        bool pre_all_ok = true;
        if (pfx.use_radix && allow_sharded_ag && ws > 1 &&
            !engine.host_kv_offload_enabled() && !engine.kv_paged_enabled()) {
            rpc->res.pfx_load_rank_ok[rank] = local_ok ? 1u : 0u;
            coord.barrier();
            for (int r = 0; r < ws; ++r) {
                if (rpc->res.pfx_load_rank_ok[r] == 0u) {
                    pre_all_ok = false;
                    break;
                }
            }
            coord.barrier();
        }
        if (match_r && local_ok && pre_all_ok) {
            try {
                ScopedVlSpans vl_guard(engine, bound_vl);
                if (pfx.use_radix) {
                    engine.restore_kv_radix(pfx.slot, pfx.len, pfx.full_40l != 0,
                                            pfx.num_blocks, bptrs, cptr, size_t(pfx.ckpt_bytes),
                                            ptoks, /*zero_copy_views=*/(pfx.shm_share != 0),
                                            /*allow_sharded_ag=*/allow_sharded_ag,
                                            bdevvas);
                } else {
                    auto it = pfx_store.snapshots.find(pfx.cache_id);
                    if (it == pfx_store.snapshots.end())
                        throw std::runtime_error("g2m_server: missing prefix cache snapshot on worker rank");
                    std::vector<int32_t> prefix_ids(ptoks, ptoks + it->second.prefix_len);
                    engine.reset_slot(pfx.slot);
                    engine.restore_kv_prefix(pfx.slot, it->second, prefix_ids);
                }
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[prefix_load] rank %d failed (falling back cleanly): %s\n", rank, e.what());
                local_ok = false;
            }
        } else if (!pre_all_ok) {
            local_ok = false;
        }
        rpc->res.pfx_load_rank_ok[rank] = local_ok ? 1u : 0u;
        coord.barrier();
        bool all_ok = true;
        for (int r = 0; r < ws; ++r) {
            if (rpc->res.pfx_load_rank_ok[r] == 0u) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) {
            if (match_r) {
                if (engine.kv_paged_enabled() || engine.host_kv_offload_enabled()) {
                    // Preserve pre-existing admission reservation when pfx_slot is an active request slot
                    // (e.g. http_batch_prefill loading into pl.s before cold fallback); release fully on dummy_slot.
                    if (pfx.slot == dummy_slot) {
                        engine.kv_release(pfx.slot);
                    } else {
                        engine.kv_release_keep_reservation(pfx.slot);
                    }
                }
                engine.reset_slot(pfx.slot);
            }
            if (rank == 0) rpc->res.pfx_load_ok = 0;
        } else {
            if (match_r && is_dp_leader && pfx.slot >= 0 && pfx.slot < slots_per_rank && pfx.has_tokens != 0) {
                const int s = pfx.slot;
                if (pfx.len > 0) {
                    slot_hist[s].reset_with_prompt(ptoks, pfx.len);
                } else {
                    slot_hist[s].clear();
                }
                bind_guided_slot(s, gspec, uint32_t(::strnlen(gspec, kMaxGuidedSpecBytes)));
            }
            if (rank == 0) rpc->res.pfx_load_ok = 1;
        }
    } else if (kind == g2m::StepFrameKind::PrefixEvict) {
        const g2m::PrefixOpPayload& pfx = ctrl.body.prefix;
        if (pfx.use_radix) {
            if (!pfx.shm_share && rank > 0) {
                for (int k = 0; k < pfx.evict_cnt; ++k) {
                    const uint32_t sl = uint32_t(rpc->arena.pfx_evict_slots[k]);
                    if (rpc->arena.pfx_evict_is_ckpt[k]) pfx_pool.release_ckpt_slot(sl);
                    else pfx_pool.release_block_slot(sl);
                }
            }
        } else {
            pfx_store.snapshots.erase(pfx.cache_id);
        }
    } else if (kind == g2m::StepFrameKind::CopySlot) {
        const g2m::SlotLifecyclePayload& so = ctrl.body.slot_op;
        if (single_dp || so.target_rank < 0 || dp_r == so.target_rank) {
            engine.copy_kv_slot(so.slot_a, so.slot_b, so.seq_len);
        }
    } else if (kind == g2m::StepFrameKind::SlotRelease) {
        const g2m::SlotLifecyclePayload& so = ctrl.body.slot_op;
        const bool match_r = single_dp || (so.target_rank == -1) ||
                             (so.target_rank == -2 && dp_r > 0) ||
                             (dp_r == so.target_rank);
        if (match_r) {
            const int s = so.slot_a;
            engine.kv_release(s);
            if (s >= 0 && s < slots_per_rank) {
                slot_hist[s].clear();
                if (guided_ctx && is_dp_leader) guided_ctx->clear_slot(s);
            }
        }
    } else if (kind == g2m::StepFrameKind::SlotPrepare) {
        const g2m::PrefillSlicePayload& pf = ctrl.body.pf_slice;
        const bool match_r = single_dp || (pf.target_rank < 0) || (dp_r == pf.target_rank);
        const bool use_dp_buf = (pf.use_dp_buf != 0);
        const int32_t* ptoks = use_dp_buf ? rpc->arena.dp_pf_tokens[0] : rpc->arena.pf_tokens;
        const char* gspec = use_dp_buf ? rpc->arena.dp_pf_guided_spec[0] : rpc->arena.pf_guided_spec;
        const uint32_t glen = uint32_t(std::max(0, pf.guided_len));
        if (match_r) {
            const int s = pf.target_slot;
            if (s >= 0 && s < slots_per_rank) {
                if (pf.reset_slot != 0) {
                    engine.reset_slot(s);
                } else if (pf.start_off >= 0) {
                    engine.truncate_slot_for_resume(s, pf.start_off);
                }
                if (is_dp_leader) {
                    if (pf.n_tokens > 0) {
                        reset_slot_hist_with_replay(s, ptoks, pf.n_tokens, pf.guided_replay_start);
                    } else if (pf.reset_slot != 0) {
                        slot_hist[s].clear();
                    }
                    if (pf.guided_bind != 0) {
                        bind_guided_slot(s, gspec, glen, ptoks, pf.guided_replay_start, pf.n_tokens);
                    }
                }
            }
        }
    } else if (kind == g2m::StepFrameKind::MoveSlot) {
        const g2m::SlotLifecyclePayload& so = ctrl.body.slot_op;
        if (single_dp || so.target_rank < 0 || dp_r == so.target_rank) {
            const int a = so.slot_a;
            const int b = so.slot_b;
            const bool discard_b = (so.release_a != 0);
            engine.kv_move_slot(a, b, discard_b);
            if (so.swap_hist && a >= 0 && a < slots_per_rank && b >= 0 && b < slots_per_rank) {
                std::swap(slot_hist[a], slot_hist[b]);
                if (guided_ctx && is_dp_leader) guided_ctx->swap_slots(a, b);
            }
            if (so.release_a) {
                engine.kv_release(a);
                if (a >= 0 && a < slots_per_rank) {
                    slot_hist[a].clear();
                    if (guided_ctx && is_dp_leader) guided_ctx->clear_slot(a);
                }
            }
            if (so.dst_reserve_tokens > 0) {
                (void)engine.kv_reserve(b, so.dst_reserve_tokens);
            }
        } else if (so.release_a && so.slot_a == dummy_slot) {
            engine.kv_release(so.slot_a);
        }
    } else if (kind == g2m::StepFrameKind::KvReserve) {
        const g2m::SlotLifecyclePayload& so = ctrl.body.slot_op;
        if (single_dp || so.target_rank < 0 || dp_r == so.target_rank) {
            rpc->res.res_ok[rank] = engine.kv_reserve(so.slot_a, so.reserve_tokens) ? 1 : 0;
        } else {
            rpc->res.res_ok[rank] = 1;
        }
    } else if (kind == g2m::StepFrameKind::PromoteParked) {
        const g2m::PromoteParkedPayload& pr = ctrl.body.promote;
        const int plen = pr.prefix_len;
        const bool rmin_ok = (pr.replay_min_pos >= 0 && pr.replay_min_pos <= plen);
        const bool full_40l = (pr.full_40l != 0) &&
                              (pr.replay_min_pos == 0 || (plen - pr.replay_min_pos) >= 128);
        const PrefixKvLayout layout = engine.prefix_kv_layout();
        const int num_blocks = (plen >= PrefixKvLayout::kBlockTokens) ? (plen / PrefixKvLayout::kBlockTokens) : 0;
        const uint64_t blk_bytes = layout.block_bytes;
        const uint64_t ckpt_bytes = (plen >= PrefixKvLayout::kBlockTokens) ? layout.ckpt_bytes(plen, full_40l) : 0ull;
        const uint64_t expect_bytes = uint64_t(num_blocks) * blk_bytes + ckpt_bytes;
        const bool name_terminated =
            std::memchr(pr.shm_name, '\0', sizeof(pr.shm_name)) != nullptr;
        const bool geom_ok = rmin_ok && name_terminated && (pr.shm_name[0] != '\0') &&
                             (plen >= PrefixKvLayout::kBlockTokens) && ((plen & 1) == 0) &&
                             (num_blocks > 0) && (expect_bytes > 0) &&
                             (pr.shm_bytes >= expect_bytes);
        MmappedVlSpans vl_mm;
        ScopedVlSpans vl_guard(engine, bind_rpc_vl_spans(vl_mm, 0, 0, plen, /*map_data=*/false));
        struct ShmMapGuard {
            int fd = -1;
            void* addr = nullptr;
            size_t len = 0;
            ~ShmMapGuard() {
                if (addr && addr != MAP_FAILED) (void)::munmap(addr, len);
                if (fd >= 0) (void)::close(fd);
            }
        };
        // Phase 1: Owner DP leader exports parked slot KV into ephemeral /dev/shm; TP peers stay CoW-symmetric.
        if (dp_r == pr.owner_dp && is_dp_leader) {
            rpc->res.promote_ok = 0;
            for (int r = 0; r < kMaxRanks; ++r) rpc->res.promote_rank_ok[r] = 0;
            try {
                if (!geom_ok) throw std::runtime_error("invalid promote geometry or shm name");
                ShmMapGuard mg;
                mg.fd = ::shm_open(pr.shm_name, O_RDWR, 0600);
                if (mg.fd < 0) throw std::runtime_error("shm_open(O_RDWR) failed");
                mg.len = size_t(pr.shm_bytes);
                mg.addr = ::mmap(nullptr, mg.len, PROT_READ | PROT_WRITE, MAP_SHARED, mg.fd, 0);
                if (mg.addr == MAP_FAILED) throw std::runtime_error("mmap(RW) failed");
                auto* base = static_cast<uint8_t*>(mg.addr);
                std::vector<uint8_t*> bptrs(static_cast<size_t>(num_blocks), nullptr);
                for (int b = 0; b < num_blocks; ++b) bptrs[size_t(b)] = base + uint64_t(b) * blk_bytes;
                uint8_t* cptr = base + uint64_t(num_blocks) * blk_bytes;
                engine.snapshot_kv_radix(pr.src_slot, plen, full_40l, 0, num_blocks,
                                         bptrs.data(), cptr, size_t(ckpt_bytes), /*save_ckpt=*/true,
                                         rpc->arena.pf_tokens);
                rpc->res.promote_ok = 1;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[promote_parked] snapshot failed: %s\n", e.what());
                rpc->res.promote_ok = 0;
            }
        } else if (tp4 && dp_r == pr.owner_dp && !is_dp_leader) {
            try {
                if (geom_ok) {
                    engine.snapshot_kv_radix(pr.src_slot, plen, full_40l, 0, 0,
                                             nullptr, nullptr, 0u, /*save_ckpt=*/false, rpc->arena.pf_tokens);
                }
            } catch (...) {}
        }
        coord.barrier();

        // Phase 2: ALL ranks restore into replicated dummy_slot (zero_copy_views=false so shm unlinks right after).
        rpc->res.promote_rank_ok[rank] = 0;
        if (rpc->res.promote_ok != 0 && geom_ok) {
            try {
                ShmMapGuard mg;
                mg.fd = ::shm_open(pr.shm_name, O_RDONLY, 0600);
                if (mg.fd < 0) throw std::runtime_error("shm_open(O_RDONLY) failed");
                mg.len = size_t(pr.shm_bytes);
                mg.addr = ::mmap(nullptr, mg.len, PROT_READ, MAP_SHARED, mg.fd, 0);
                if (mg.addr == MAP_FAILED) throw std::runtime_error("mmap(RO) failed");
                const auto* base = static_cast<const uint8_t*>(mg.addr);
                std::vector<const uint8_t*> bptrs(static_cast<size_t>(num_blocks), nullptr);
                for (int b = 0; b < num_blocks; ++b) bptrs[size_t(b)] = base + uint64_t(b) * blk_bytes;
                const uint8_t* cptr = base + uint64_t(num_blocks) * blk_bytes;
                engine.restore_kv_radix(pr.dst_slot, plen, full_40l, num_blocks,
                                        bptrs.data(), cptr, size_t(ckpt_bytes), rpc->arena.pf_tokens,
                                        /*zero_copy_views=*/false, /*allow_sharded_ag=*/false, nullptr);
                // Verify owner DP rank has exact admission headroom to re-reserve promote_src_slot
                // after releasing src_slot in Phase 3 (accounts for CoW refcnt>1 shared pages & unmapped res).
                bool reserve_headroom_ok = true;
                if (dp_r == pr.owner_dp && engine.kv_paged_enabled() && pr.reserve_tokens > 0) {
                    const int cur_admit = engine.kv_budget().admission_free_pages;
                    const int freed_by_src = engine.kv_release_freed_admission_pages(pr.src_slot);
                    const int need_res = KvGeometry::pages_for_tokens(pr.reserve_tokens);
                    if (cur_admit + freed_by_src < need_res) {
                        reserve_headroom_ok = false;
                        std::fprintf(stderr,
                                     "[promote_parked] rank %d insufficient pages to re-reserve src slot "
                                     "(admit=%d + freed_src=%d < need=%d)\n",
                                     rank, cur_admit, freed_by_src, need_res);
                    }
                }
                rpc->res.promote_rank_ok[rank] = reserve_headroom_ok ? 1 : 0;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[promote_parked] rank %d restore failed: %s\n", rank, e.what());
                rpc->res.promote_rank_ok[rank] = 0;
            }
        }
        coord.barrier();

        // Phase 3: Consensus across all ranks; release src on success (preserving reservation) or dst on failure.
        bool all_ok = (rpc->res.promote_ok != 0);
        const int ws = engine.config().world_size;
        for (int r = 0; r < ws; ++r) {
            if (rpc->res.promote_rank_ok[r] == 0) {
                all_ok = false;
                break;
            }
        }
        if (!all_ok) {
            if (rpc->res.promote_ok != 0) {
                if (engine.kv_paged_enabled() || engine.host_kv_offload_enabled()) {
                    engine.kv_release(pr.dst_slot);
                }
                engine.reset_slot(pr.dst_slot);
            }
            coord.barrier();
            if (rank == 0) rpc->res.promote_ok = 0;
        } else if (dp_r == pr.owner_dp) {
            if (is_dp_leader && pr.src_slot >= 0 && pr.src_slot < slots_per_rank) {
                // W7.4 B-6: prior generated tokens are now part of the resumed prompt prefix.
                auto& sh = slot_hist[pr.src_slot];
                for (const auto& [tid, cnt] : sh.gen_counts) {
                    if (cnt > 0) sh.prompt_set.insert(tid);
                }
                sh.gen_counts.clear();
            }
            if (engine.kv_paged_enabled() || engine.host_kv_offload_enabled()) {
                engine.kv_release(pr.src_slot);
                if (engine.kv_paged_enabled() && pr.reserve_tokens > 0) {
                    if (!engine.kv_reserve(pr.src_slot, pr.reserve_tokens)) {
                        std::fprintf(stderr,
                                     "[promote_parked] WARN rank %d kv_reserve(slot=%d, toks=%d) failed after release\n",
                                     rank, pr.src_slot, pr.reserve_tokens);
                    }
                }
            }
        }
    } else if (kind == g2m::StepFrameKind::PrefillDpWave) {
        const g2m::PrefillDpWavePayload& dpw = ctrl.body.pf_dp;
        const int slot = dpw.slot[dp_r];
        const bool is_real = (slot >= 0 && slot < slots_per_rank);
        if (dpw.hetero_mode != 0) {
            const int start_off = is_real ? dpw.start_off[dp_r] : 0;
            const int valid_len = is_real ? dpw.valid_len[dp_r] : 0;
            const int total_len = is_real ? dpw.total_len[dp_r] : dpw.bucket_len;
            const bool do_reset = !is_real || (dpw.wave_reset[dp_r] != 0);
            const bool is_final = is_real && (dpw.wave_is_final[dp_r] != 0);
            const bool copy_lg = is_final && (dpw.sp[dp_r].need_cpu_logits() || dpw.guided_need_tok0[dp_r] != 0);
            if (do_reset) {
                engine.reset_slot(is_real ? slot : dummy_slot);
            } else if (start_off > 0) {
                engine.truncate_slot_for_resume(slot, start_off);
            }
            int rmin = is_real ? dpw.replay_min_pos[dp_r] : 0;
            const bool wave_is_slice = (dpw.wave_is_slice != 0);
            const int32_t* wave_toks =
                is_real ? (wave_is_slice ? rpc->arena.dp_pf_tokens[dp_r] : (rpc->arena.dp_pf_tokens[dp_r] + start_off)) : nullptr;
            ScopedDummySinkSlot dummy_sink_guard(engine, !is_real ? dummy_slot : -1);
            auto res = engine.prefill_slot_hetero_dp(is_real ? slot : dummy_slot,
                                                     dummy_slot,
                                                     wave_toks,
                                                     start_off,
                                                     valid_len,
                                                     dpw.bucket_len,
                                                     dpw.valid_len,
                                                     engine.dp_groups(),
                                                     is_final,
                                                     copy_lg,
                                                     rmin);
            if (is_real && is_dp_leader) {
                rpc->res.out_rmin[dp_r][slot] = rmin;
                const int g_rep = dpw.guided_replay_start[dp_r];
                if (wave_is_slice) {
                    if (do_reset) slot_hist[slot].clear();
                    if (valid_len > 0) {
                        if (g_rep > 0 && start_off + valid_len > g_rep) {
                            const int p_cnt = std::max(0, g_rep - start_off);
                            if (p_cnt > 0) slot_hist[slot].add_prompt_tokens(wave_toks, p_cnt);
                            for (int k = p_cnt; k < valid_len; ++k) slot_hist[slot].add_gen(wave_toks[k]);
                        } else {
                            slot_hist[slot].add_prompt_tokens(wave_toks, valid_len);
                        }
                    }
                    if (is_final) {
                        // Replay directly inside [0..valid_len) of wave_toks (no out-of-bounds pointer subtraction).
                        const bool slice_has_rep = (g_rep > 0 && g_rep >= start_off && g_rep < start_off + valid_len);
                        const int32_t* rtoks = slice_has_rep ? wave_toks : nullptr;
                        const int rep_beg = slice_has_rep ? (g_rep - start_off) : 0;
                        const int rep_end = slice_has_rep ? valid_len : 0;
                        bind_guided_slot(slot, rpc->arena.dp_pf_guided_spec[dp_r], dpw.guided_len[dp_r],
                                         rtoks, rep_beg, rep_end);
                        float lp = 0.0f;
                        const int32_t nt = apply_guided_tok0(slot, res.next_token, res.logits, dpw.sp[dp_r], lp);
                        if (dpw.sp[dp_r].need_cpu_logits() && dpw.sp[dp_r].want_logprobs) {
                            rpc->res.out_logprobs[dp_r][slot] = lp;
                        }
                        slot_hist[slot].add_gen(nt);
                        rpc->res.out_tokens[dp_r][slot] = nt;
                    }
                } else if (is_final) {
                    reset_slot_hist_with_replay(slot, rpc->arena.dp_pf_tokens[dp_r], total_len, g_rep);
                    bind_guided_slot(slot, rpc->arena.dp_pf_guided_spec[dp_r], dpw.guided_len[dp_r],
                                     rpc->arena.dp_pf_tokens[dp_r], g_rep, total_len);
                    float lp = 0.0f;
                    const int32_t nt = apply_guided_tok0(slot, res.next_token, res.logits, dpw.sp[dp_r], lp);
                    if (dpw.sp[dp_r].need_cpu_logits() && dpw.sp[dp_r].want_logprobs) rpc->res.out_logprobs[dp_r][slot] = lp;
                    slot_hist[slot].add_gen(nt);
                    rpc->res.out_tokens[dp_r][slot] = nt;
                }
            } else if (!is_real && (engine.kv_paged_enabled() || engine.host_kv_offload_enabled())) {
                engine.kv_release(dummy_slot);
            }
        } else {
            const bool copy_lg = is_real && (dpw.sp[dp_r].need_cpu_logits() || dpw.guided_need_tok0[dp_r] != 0);
            MmappedVlSpans vl_mm;
            ScopedVlSpans vl_guard(engine, is_real
                ? bind_vl_spans_from(vl_mm, rpc->arena.dp_pf_vl_spans[dp_r], dpw.vl_cnt[dp_r],
                                     0, dpw.dp_pf_len, /*map_data=*/true)
                : nullptr);
            ScopedDummySinkSlot dummy_sink_guard(engine, !is_real ? dummy_slot : -1);
            engine.reset_slot(is_real ? slot : dummy_slot);
            int rmin = 0;
            auto res = engine.prefill_slot_range(is_real ? slot : dummy_slot,
                                                 rpc->arena.dp_pf_tokens[dp_r], dpw.dp_pf_len,
                                                 0, dpw.dp_pf_len, rmin,
                                                 /*dp_mode=*/true, /*copy_logits=*/copy_lg);
            if (is_real && is_dp_leader) {
                const int g_rep = dpw.guided_replay_start[dp_r];
                reset_slot_hist_with_replay(slot, rpc->arena.dp_pf_tokens[dp_r], dpw.dp_pf_len, g_rep);
                bind_guided_slot(slot, rpc->arena.dp_pf_guided_spec[dp_r], dpw.guided_len[dp_r],
                                 rpc->arena.dp_pf_tokens[dp_r], g_rep, dpw.dp_pf_len);
                float lp = 0.0f;
                const int32_t nt = apply_guided_tok0(slot, res.next_token, res.logits, dpw.sp[dp_r], lp);
                if (dpw.sp[dp_r].need_cpu_logits() && dpw.sp[dp_r].want_logprobs) rpc->res.out_logprobs[dp_r][slot] = lp;
                slot_hist[slot].add_gen(nt);
                rpc->res.out_tokens[dp_r][slot] = nt;
                rpc->res.out_rmin[dp_r][slot] = rmin;
            } else if (!is_real && (engine.kv_paged_enabled() || engine.host_kv_offload_enabled())) {
                engine.kv_release(dummy_slot);
            }
        }
    } else if (kind == g2m::StepFrameKind::DecodeC1) {
        const g2m::SpecDecodeC1Payload& c1 = ctrl.body.dec_c1;
        if (engine.is_dp2_tp4() && dp_r == 1) {
            engine.set_c1_g1_engram_prev(c1.pos, c1.aux_prev);
        }
        const bool in_g0 = (dp_r == 0);
        const bool copy_lg = in_g0 && (tp4 || rank == 0) &&
                             (c1.sp.need_cpu_logits() || c1.guided_active != 0);
        auto res = engine.decode_step(c1.tok, c1.pos, /*copy_logits=*/copy_lg, nullptr);
        if (rank == 0) {
            float lp = 0.0f;
            const int32_t nt = apply_guided_tok0(0, res.next_token, res.logits, c1.sp, lp);
            if (c1.sp.need_cpu_logits() && c1.sp.want_logprobs) rpc->res.out_logprobs[0][0] = lp;
            slot_hist[0].add_gen(nt);
            rpc->res.out_tokens[0][0] = nt;
        }
    } else if (kind == g2m::StepFrameKind::DecodeDp) {
        const g2m::SpecDecodeDpPayload& ddp = ctrl.body.dec_dp;
        const int B = ddp.b_local;
        const int eff_r = dp_r;
        const auto* dslots = rpc->arena.dec_slots[eff_r];
        int32_t in_tok_loc[kMaxSlotsPerRank]{};
        int32_t in_pos_loc[kMaxSlotsPerRank]{};
        for (int s = 0; s < B; ++s) {
            in_tok_loc[s] = dslots[s].in_tok;
            in_pos_loc[s] = dslots[s].in_pos;
        }
        auto br = engine.decode_batch(in_tok_loc, in_pos_loc, B, false, nullptr);
        if (tp4) {
            bool any_cpu = false;
            for (int s = 0; s < B; ++s) {
                if (ddp.slot_active(eff_r, s) &&
                    (dslots[s].sp.need_cpu_logits() || dslots[s].guided_active != 0)) {
                    any_cpu = true;
                    break;
                }
            }
            if (any_cpu) engine.gather_tp4_logits(0, B);
        }
        if (is_dp_leader) {
            for (int s = 0; s < B; ++s) {
                if (!ddp.slot_active(eff_r, s)) continue;
                int32_t nt = br.next_tokens[size_t(s)];
                GuidedDecoder* gd = guided_ctx ? guided_ctx->get(s) : nullptr;
                GuidedMaskStats gs{};
                if (dslots[s].sp.need_cpu_logits()) {
                    engine.download_slot_logits(s, logits_tmp);
                    nt = sample_logits(logits_tmp, dslots[s].sp, &slot_hist[s], gd, &gs);
                    if (dslots[s].sp.want_logprobs) {
                        rpc->res.out_logprobs[eff_r][s] = compute_token_logprob(logits_tmp, nt);
                    }
                    if (gd) {
                        rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                        gd->advance(nt);
                        flush_gstats(gs);
                    }
                } else if (gd) {
                    rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                    if (gd->is_unconstrained() || gd->is_token_allowed(nt)) {
                        rpc->telemetry.guided_fast_accepts_total.fetch_add(1, std::memory_order_relaxed);
                        gd->advance(nt);
                    } else {
                        engine.download_slot_logits(s, logits_tmp);
                        nt = gd->argmax_allowed_logits(logits_tmp.data(), logits_tmp.size(), &gs);
                        gd->advance(nt);
                        rpc->telemetry.guided_mask_interventions_total.fetch_add(1, std::memory_order_relaxed);
                        flush_gstats(gs);
                    }
                }
                slot_hist[s].add_gen(nt);
                rpc->res.out_tokens[eff_r][s] = nt;
            }
        }
    } else if (kind == g2m::StepFrameKind::SpecDecodeC1) {
        const g2m::SpecDecodeC1Payload& c1 = ctrl.body.dec_c1;
        g2m::SpecTreeTopology& c1_tree = rpc->arena.c1_exec_tree;
        if (engine.is_dp2_tp4() && dp_r == 1) {
            engine.set_c1_g1_engram_prev(c1.pos, c1.aux_prev);
        }
        const bool in_g0 = (dp_r == 0);
        const bool stage_active = engine.kv_paged_enabled() && (engine.kv_budget().stage_frames > 0);
        const bool use_c1_pre_tree = (c1.has_pre_draft != 0) && (c1.pre_tree_valid != 0) && !engine.dfly2_enabled();
        const bool use_c1_t12 = (c1.has_pre_draft != 0) && !use_c1_pre_tree &&
                                (c1.pre_draft_k == 11) &&
                                engine.c1_t12_supported() && !stage_active;
        const int k_draft = use_c1_t12 ? 11 : 5;
        const int k_ver_base = k_draft + 1;
        g2m::DraftSparseDist levi_q[5];
        g2m::DraftSparseDist levi_q_gen[g2m::SpecTreeTopology::kMaxNodes];
        bool use_levi_q = false;
        GuidedDecoder* g_dec = (rank == 0 && guided_ctx) ? guided_ctx->get(0) : nullptr;
        GuidedDecoder guided_fix_cursor;
        GuidedMaskStats gstats{};
        if (rank == 0 && g_dec != nullptr) {
            guided_ctx->schedule_shadow_prefetch(g_dec);
        }
        const bool use_gen_tree_path =
            !c1.has_pre_draft && !engine.dfly2_enabled() &&
            !(c1.leviathan && c1.sp.temperature > 1e-4f && c1.sp.has_penalties());
        if (use_c1_pre_tree) {
            // Post-9 L3-A: Zero-draft Prompt Lookup dynamic SpecTreeTopology (N=6/8/12, linear or Trie-merged)!
            if (rank == 0) {
                c1_tree = c1.tree;
                rpc->res.c1_is_gen_tree = 1;
                rpc->res.c1_is_tree = c1_tree.is_gen_tree ? 1 : 0;
                rpc->res.c1_tree_target_n = c1_tree.target_n;
                rpc->res.c1_tree_max_depth = c1_tree.max_depth();
                rpc->res.c1_tree_branch = 0;
            }
            coord.barrier();
        } else if (c1.has_pre_draft) {
            if (rank == 0) {
                rpc->res.c1_is_gen_tree = 0;
                rpc->res.c1_is_tree = 0;
                rpc->res.c1_tree_branch = 0;
                for (int k = 0; k < k_draft; ++k) rpc->res.out_multi[0][0][k] = c1.pre_draft[k];
            }
            coord.barrier();
        } else if (use_gen_tree_path) {
            const bool is_stoch_draft = (c1.leviathan != 0) && (c1.sp.temperature > 1e-4f);
            float u128[128]{};
            if (is_stoch_draft) {
                std::mt19937_64 d_rng(c1.sp.seed ^ 0x9e3779b97f4a7c15ull);
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                for (int i = 0; i < 128; ++i) u128[i] = float(u01(d_rng));
            }
            g2m::SpecTreeTopology tree_loc;
            engine.dspark_draft_c1_gen_tree(c1.tok, c1.pos, c1.target_n,
                                            is_stoch_draft, c1.sp.temperature, c1.sp.top_k, c1.sp.top_p,
                                            is_stoch_draft ? u128 : nullptr,
                                            tree_loc,
                                            (rank == 0 && is_stoch_draft) ? levi_q_gen : nullptr,
                                            /*force_mode=*/0);
            if (rank == 0) {
                c1_tree = tree_loc;
                rpc->res.c1_is_gen_tree = 1;
                rpc->res.c1_is_tree = tree_loc.is_gen_tree ? 1 : 0;
                rpc->res.c1_tree_target_n = tree_loc.target_n;
                rpc->res.c1_tree_max_depth = tree_loc.max_depth();
                rpc->res.c1_tree_branch = 0;
                use_levi_q = is_stoch_draft;
            }
            coord.barrier();
        } else if (c1.leviathan && c1.sp.temperature > 1e-4f && !engine.dfly2_enabled()) {
            if (rank == 0) {
                rpc->res.c1_is_gen_tree = 0;
                rpc->res.c1_is_tree = 0;
                rpc->res.c1_tree_branch = 0;
            }
            engine.dspark_draft_c1_backbone(c1.tok, c1.pos);
            std::vector<std::pair<float, int32_t>> q_probs;
            q_probs.reserve(192);
            float top_vals[192];
            int32_t top_ids[192];
            for (int k = 0; k < 5; ++k) {
                const int32_t prev = (k == 0) ? c1.tok : rpc->res.out_multi[0][0][k - 1];
                if (in_g0 && (tp4 || rank == 0)) {
                    engine.dspark_draft_c1_markov_step_topk(k, prev, top_vals, top_ids);
                }
                if (rank == 0) {
                    apply_penalties_sparse(top_vals, top_ids, 192, c1.sp, &slot_hist[0],
                                           rpc->res.out_multi[0][0], k);
                    double q_sum = 0.0;
                    size_t q_keep = 0;
                    build_filtered_dist_sparse(top_vals, top_ids, 192, c1.sp, q_probs, q_sum, q_keep);
                    int32_t dk = 0;
                    if (q_keep == 0 || q_sum <= 0.0) {
                        const size_t best_pos = size_t(argmax_logits_span(top_vals, 192));
                        dk = (top_ids[best_pos] >= 0) ? top_ids[best_pos] : 0;
                        levi_q[k].entries.clear();
                    } else {
                        levi_q[k].build_from_filtered(q_probs, q_sum, q_keep);
                        std::mt19937_64 d_rng(c1.sp.seed ^ (0x9e3779b97f4a7c15ull * uint64_t(k + 1)));
                        std::uniform_real_distribution<double> u01(0.0, 1.0);
                        double target = u01(d_rng) * q_sum;
                        dk = q_probs[0].second;
                        for (size_t i = 0; i < q_keep; ++i) {
                            dk = q_probs[i].second;
                            target -= q_probs[i].first;
                            if (target <= 0.0) break;
                        }
                    }
                    rpc->res.out_multi[0][0][k] = dk;
                }
                if (tp4) coord.barrier();
            }
            if (rank == 0) use_levi_q = true;
            if (!tp4) coord.barrier();
        } else {
            const auto dr = engine.dspark_draft_c1(c1.tok, c1.pos, /*force_tree=*/0);
            // Broadcast rank 0's draft tokens & tree flag via rpc so all ranks verify bit-identical inputs!
            if (rank == 0) {
                rpc->res.c1_is_gen_tree = 0;
                rpc->res.c1_is_tree = dr.is_tree ? 1 : 0;
                rpc->res.c1_tree_branch = 0;
                for (int k = 0; k < 5; ++k) rpc->res.out_multi[0][0][k] = dr.draft_tokens[size_t(k)];
            }
            coord.barrier();
        }
        const bool active_gen_tree = (rpc->res.c1_is_gen_tree != 0) && !use_c1_t12;
        const bool use_c1_tree = !use_c1_t12 && !active_gen_tree && (rpc->res.c1_is_tree != 0);
        const int k_ver = active_gen_tree ? std::clamp(c1_tree.target_n, 6, 12) : k_ver_base;
        int32_t toks_ver[12];
        toks_ver[0] = c1.tok;
        if (!active_gen_tree) {
            for (int k = 0; k < k_draft; ++k) toks_ver[1 + k] = rpc->res.out_multi[0][0][k];
        }
        const bool want_sparse_c1 = tp4 && !c1.sp.want_logprobs && c1.sp.need_cpu_logits() &&
                                    c1.sp.temperature > 1e-4f;
        const auto vr = use_c1_t12
            ? engine.dspark_verify_c1_t12(toks_ver, c1.pos, want_sparse_c1)
            : (active_gen_tree
                ? engine.dspark_verify_c1_gen_tree(c1_tree, c1.pos, want_sparse_c1)
                : engine.dspark_verify_c1(toks_ver, c1.pos, want_sparse_c1, use_c1_tree));
        if (tp4 && in_g0 && c1.sp.need_cpu_logits() && !want_sparse_c1) {
            engine.gather_tp4_logits(0, k_ver);
        }
        if (rank == 0) {
            int n_emit = 0;
            int tree_br = 0;
            rpc->res.c1_guided_fix_slot = -1;
            if (active_gen_tree) {
                if (c1.sp.need_cpu_logits()) {
                    int32_t emitted[12];
                    float emitted_lp[12]{};
                    float* lp_out = c1.sp.want_logprobs ? emitted_lp : nullptr;
                    n_emit = verify_dspark_stochastic_gen_tree(
                        engine, c1_tree, c1.sp, &slot_hist[0], logits_tmp,
                        emitted, lp_out, rpc->res.c1_tree_path,
                        use_levi_q ? levi_q_gen : nullptr,
                        /*allow_sparse_topk=*/!tp4 || want_sparse_c1,
                        /*allow_full_fallback=*/!tp4 || !want_sparse_c1,
                        /*slot_offset=*/0, g_dec, &gstats);
                    if (n_emit < 0) {
                        rpc->res.out_count[0][0] = -1;
                    } else {
                        for (int k = 0; k < n_emit; ++k) {
                            rpc->res.out_multi[0][0][k] = emitted[k];
                            rpc->res.out_multi_logprobs[0][0][k] = emitted_lp[k];
                            if (rpc->res.c1_tree_path[k] != k) tree_br = 1;
                            slot_hist[0].add_gen(emitted[k]);
                        }
                        rpc->res.out_count[0][0] = n_emit;
                        rpc->res.c1_tree_branch = uint8_t(tree_br);
                        if (g_dec) {
                            rpc->telemetry.guided_steps_total.fetch_add(uint64_t(n_emit), std::memory_order_relaxed);
                            flush_gstats(gstats);
                            guided_ctx->schedule_shadow_prefetch(g_dec);
                        }
                    }
                } else if (g_dec != nullptr) {
                    // Post-9 L3-B Zero-Slowdown Greedy Guided Fast-Path:
                    // Verifies HPU argmax in < 1 us with ZERO logit D2H / ZERO TP4 AllGather on valid tokens!
                    GuidedDecoder g_cur = *g_dec;
                    int u = 0;
                    int n_ok = 0;
                    bool violated = false;
                    while (n_ok < 12) {
                        rpc->res.c1_tree_path[n_ok] = u;
                        if (u != n_ok) tree_br = 1;
                        const int32_t tgt = vr.target_tokens[size_t(u)];
                        rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                        if (g_cur.is_unconstrained() || g_cur.is_token_allowed(tgt)) {
                            g_cur.advance(tgt);
                            rpc->res.out_multi[0][0][n_ok++] = tgt;
                            rpc->telemetry.guided_fast_accepts_total.fetch_add(1, std::memory_order_relaxed);
                            int matched_child = -1;
                            for (int c = u + 1; c < c1_tree.n_nodes; ++c) {
                                if (int(c1_tree.par[c]) == u && c1_tree.tok[c] == tgt) {
                                    matched_child = c;
                                    break;
                                }
                            }
                            if (matched_child < 0) break;
                            u = matched_child;
                        } else {
                            guided_fix_cursor = std::move(g_cur);
                            rpc->res.c1_guided_fix_slot = u;
                            rpc->res.out_count[0][0] = -(n_ok + 1);
                            rpc->res.c1_tree_branch = uint8_t(tree_br);
                            violated = true;
                            break;
                        }
                    }
                    if (!violated) {
                        for (int k = 0; k < n_ok; ++k) slot_hist[0].add_gen(rpc->res.out_multi[0][0][k]);
                        *g_dec = std::move(g_cur);
                        rpc->res.out_count[0][0] = n_ok;
                        rpc->res.c1_tree_branch = uint8_t(tree_br);
                        guided_ctx->schedule_shadow_prefetch(g_dec);
                    }
                } else {
                    int32_t emitted[g2m::SpecTreeTopology::kMaxNodes]{};
                    int path_loc[g2m::SpecTreeTopology::kMaxNodes]{};
                    n_emit = g2m::verify_gen_tree_greedy(c1_tree, vr.target_tokens.data(), emitted, path_loc);
                    for (int k = 0; k < n_emit; ++k) {
                        rpc->res.out_multi[0][0][k] = emitted[k];
                        rpc->res.c1_tree_path[k] = path_loc[k];
                        if (path_loc[k] != k) tree_br = 1;
                        slot_hist[0].add_gen(emitted[k]);
                    }
                    rpc->res.out_count[0][0] = n_emit;
                    rpc->res.c1_tree_branch = uint8_t(tree_br);
                }
            } else if (c1.sp.need_cpu_logits()) {
                int32_t emitted[12];
                float emitted_lp[12]{};
                float* lp_out = c1.sp.want_logprobs ? emitted_lp : nullptr;
                n_emit = use_c1_tree
                    ? verify_dspark_stochastic_tree(engine, &toks_ver[1], c1.sp, &slot_hist[0],
                                                    logits_tmp, emitted, lp_out, tree_br,
                                                    use_levi_q ? levi_q : nullptr,
                                                    /*allow_sparse_topk=*/!tp4 || want_sparse_c1,
                                                    /*allow_full_fallback=*/!tp4 || !want_sparse_c1,
                                                    g_dec, &gstats)
                    : verify_dspark_stochastic(engine, 0, &toks_ver[1], c1.sp, &slot_hist[0],
                                               logits_tmp, emitted, lp_out, k_draft,
                                               use_levi_q ? levi_q : nullptr,
                                               /*allow_sparse_topk=*/!tp4 || want_sparse_c1,
                                               /*allow_full_fallback=*/!tp4 || !want_sparse_c1,
                                               g_dec, &gstats);
                if (n_emit < 0) {
                    rpc->res.out_count[0][0] = -1;
                } else {
                    for (int k = 0; k < n_emit; ++k) {
                        rpc->res.out_multi[0][0][k] = emitted[k];
                        rpc->res.out_multi_logprobs[0][0][k] = emitted_lp[k];
                    }
                    rpc->res.out_count[0][0] = n_emit;
                    rpc->res.c1_tree_branch = uint8_t(tree_br);
                    for (int k = 0; k < n_emit; ++k) slot_hist[0].add_gen(rpc->res.out_multi[0][0][k]);
                    if (g_dec) {
                        rpc->telemetry.guided_steps_total.fetch_add(uint64_t(n_emit), std::memory_order_relaxed);
                        flush_gstats(gstats);
                        guided_ctx->schedule_shadow_prefetch(g_dec);
                    }
                }
            } else if (use_c1_tree) {
                if (g_dec != nullptr) {
                    int32_t t6[6] = {toks_ver[0], toks_ver[1], toks_ver[2], toks_ver[3], toks_ver[4], toks_ver[5]};
                    const auto leg_tr = g2m::SpecTreeTopology::make_legacy_s6_tree(t6, c1.pos);
                    GuidedDecoder g_cur = *g_dec;
                    int u = 0;
                    int n_ok = 0;
                    bool violated = false;
                    while (n_ok < 6) {
                        if (u >= 4) tree_br = 1;
                        const int32_t tgt = vr.target_tokens[size_t(u)];
                        rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                        if (g_cur.is_unconstrained() || g_cur.is_token_allowed(tgt)) {
                            g_cur.advance(tgt);
                            rpc->res.out_multi[0][0][n_ok++] = tgt;
                            rpc->telemetry.guided_fast_accepts_total.fetch_add(1, std::memory_order_relaxed);
                            int matched_child = -1;
                            for (int c = u + 1; c < leg_tr.n_nodes; ++c) {
                                if (int(leg_tr.par[c]) == u && leg_tr.tok[c] == tgt) { matched_child = c; break; }
                            }
                            if (matched_child < 0) break;
                            u = matched_child;
                        } else {
                            guided_fix_cursor = std::move(g_cur);
                            rpc->res.c1_guided_fix_slot = u;
                            rpc->res.out_count[0][0] = -(n_ok + 1);
                            rpc->res.c1_tree_branch = uint8_t(tree_br);
                            violated = true;
                            break;
                        }
                    }
                    if (!violated) {
                        for (int k = 0; k < n_ok; ++k) slot_hist[0].add_gen(rpc->res.out_multi[0][0][k]);
                        *g_dec = std::move(g_cur);
                        rpc->res.out_count[0][0] = n_ok;
                        rpc->res.c1_tree_branch = uint8_t(tree_br);
                        guided_ctx->schedule_shadow_prefetch(g_dec);
                    }
                } else {
                    const int32_t t0 = vr.target_tokens[0];
                    if (t0 == toks_ver[1]) {
                        tree_br = 0;
                        int acc = 1;
                        while (acc < 3 && vr.target_tokens[size_t(acc)] == toks_ver[1 + acc]) ++acc;
                        n_emit = acc + 1;
                        for (int k = 0; k < acc; ++k) rpc->res.out_multi[0][0][k] = toks_ver[1 + k];
                        rpc->res.out_multi[0][0][acc] = vr.target_tokens[size_t(acc)];
                    } else if (t0 == toks_ver[4]) {
                        tree_br = 1;
                        rpc->res.out_multi[0][0][0] = toks_ver[4];
                        if (vr.target_tokens[4] == toks_ver[5]) {
                            rpc->res.out_multi[0][0][1] = toks_ver[5];
                            rpc->res.out_multi[0][0][2] = vr.target_tokens[5];
                            n_emit = 3;
                        } else {
                            rpc->res.out_multi[0][0][1] = vr.target_tokens[4];
                            n_emit = 2;
                        }
                    } else {
                        tree_br = 0;
                        rpc->res.out_multi[0][0][0] = t0;
                        n_emit = 1;
                    }
                    rpc->res.out_count[0][0] = n_emit;
                    rpc->res.c1_tree_branch = uint8_t(tree_br);
                    for (int k = 0; k < n_emit; ++k) slot_hist[0].add_gen(rpc->res.out_multi[0][0][k]);
                }
            } else {
                if (g_dec != nullptr) {
                    GuidedDecoder g_cur = *g_dec;
                    int n_ok = 0;
                    bool violated = false;
                    for (int k = 0; k <= k_draft; ++k) {
                        const int32_t tgt = vr.target_tokens[size_t(k)];
                        rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                        if (g_cur.is_unconstrained() || g_cur.is_token_allowed(tgt)) {
                            g_cur.advance(tgt);
                            rpc->res.out_multi[0][0][n_ok++] = tgt;
                            rpc->telemetry.guided_fast_accepts_total.fetch_add(1, std::memory_order_relaxed);
                            if (k == k_draft || tgt != toks_ver[1 + k]) break;
                        } else {
                            guided_fix_cursor = std::move(g_cur);
                            rpc->res.c1_guided_fix_slot = k;
                            rpc->res.out_count[0][0] = -(n_ok + 1);
                            rpc->res.c1_tree_branch = 0;
                            violated = true;
                            break;
                        }
                    }
                    if (!violated) {
                        for (int k = 0; k < n_ok; ++k) slot_hist[0].add_gen(rpc->res.out_multi[0][0][k]);
                        *g_dec = std::move(g_cur);
                        rpc->res.out_count[0][0] = n_ok;
                        rpc->res.c1_tree_branch = 0;
                        guided_ctx->schedule_shadow_prefetch(g_dec);
                    }
                } else {
                    int acc = 0;
                    while (acc < k_draft && vr.target_tokens[size_t(acc)] == toks_ver[1 + acc]) ++acc;
                    n_emit = acc + 1;
                    for (int k = 0; k < acc; ++k) rpc->res.out_multi[0][0][k] = toks_ver[1 + k];
                    rpc->res.out_multi[0][0][acc] = vr.target_tokens[size_t(acc)];
                    rpc->res.out_count[0][0] = n_emit;
                    rpc->res.c1_tree_branch = 0;
                    for (int k = 0; k < n_emit; ++k) slot_hist[0].add_gen(rpc->res.out_multi[0][0][k]);
                }
            }
        }
        coord.barrier();
        if (tp4 && c1.sp.need_cpu_logits() && rpc->res.out_count[0][0] < 0) {
            if (in_g0) engine.gather_tp4_logits(0, k_ver);
            if (rank == 0) {
                int32_t emitted[12];
                float emitted_lp[12]{};
                float* lp_out = c1.sp.want_logprobs ? emitted_lp : nullptr;
                int tree_br = 0;
                const int n_emit = active_gen_tree
                    ? verify_dspark_stochastic_gen_tree(engine, c1_tree, c1.sp, &slot_hist[0],
                                                        logits_tmp, emitted, lp_out, rpc->res.c1_tree_path,
                                                        use_levi_q ? levi_q_gen : nullptr,
                                                        /*allow_sparse_topk=*/false,
                                                        /*allow_full_fallback=*/true,
                                                        /*slot_offset=*/0, g_dec, &gstats)
                    : (use_c1_tree
                        ? verify_dspark_stochastic_tree(engine, &toks_ver[1], c1.sp, &slot_hist[0],
                                                        logits_tmp, emitted, lp_out, tree_br,
                                                        use_levi_q ? levi_q : nullptr,
                                                        /*allow_sparse_topk=*/false,
                                                        /*allow_full_fallback=*/true,
                                                        g_dec, &gstats)
                        : verify_dspark_stochastic(engine, 0, &toks_ver[1], c1.sp, &slot_hist[0],
                                                   logits_tmp, emitted, lp_out, k_draft,
                                                   use_levi_q ? levi_q : nullptr,
                                                   /*allow_sparse_topk=*/false,
                                                   /*allow_full_fallback=*/true,
                                                   g_dec, &gstats));
                for (int k = 0; k < n_emit; ++k) {
                    rpc->res.out_multi[0][0][k] = emitted[k];
                    rpc->res.out_multi_logprobs[0][0][k] = emitted_lp[k];
                    if (active_gen_tree && rpc->res.c1_tree_path[k] != k) tree_br = 1;
                    slot_hist[0].add_gen(emitted[k]);
                }
                rpc->res.out_count[0][0] = n_emit;
                rpc->res.c1_tree_branch = uint8_t(tree_br);
                if (g_dec) {
                    rpc->telemetry.guided_steps_total.fetch_add(uint64_t(n_emit), std::memory_order_relaxed);
                    flush_gstats(gstats);
                    guided_ctx->schedule_shadow_prefetch(g_dec);
                }
            }
            coord.barrier();
        } else if (!c1.sp.need_cpu_logits() && rpc->res.out_count[0][0] < 0) {
            // Post-9 L3-B Guided Greedy Violation Intervention:
            // Symmetrically gathers ONLY the single violating verify slot (1 row) on TP4!
            const int fix_slot = rpc->res.c1_guided_fix_slot;
            if (tp4 && in_g0 && fix_slot >= 0) {
                engine.gather_tp4_logits(fix_slot, 1);
            }
            if (rank == 0 && g_dec != nullptr && fix_slot >= 0) {
                const int n_ok = -(rpc->res.out_count[0][0]) - 1;
                engine.download_slot_logits(fix_slot, logits_tmp);
                const int32_t fixed_tok =
                    guided_fix_cursor.argmax_allowed_logits(logits_tmp.data(), logits_tmp.size(), &gstats);
                guided_fix_cursor.advance(fixed_tok);
                rpc->res.out_multi[0][0][n_ok] = fixed_tok;
                for (int k = 0; k <= n_ok; ++k) slot_hist[0].add_gen(rpc->res.out_multi[0][0][k]);
                *g_dec = std::move(guided_fix_cursor);
                rpc->res.out_count[0][0] = n_ok + 1;
                rpc->telemetry.guided_mask_interventions_total.fetch_add(1, std::memory_order_relaxed);
                flush_gstats(gstats);
                guided_ctx->schedule_shadow_prefetch(g_dec);
            }
            coord.barrier();
        }
        if (use_c1_t12) {
            engine.dspark_commit_c1_t12(c1.pos, rpc->res.out_count[0][0]);
        } else if (active_gen_tree) {
            int path_c[g2m::SpecTreeTopology::kMaxNodes]{};
            for (int k = 0; k < g2m::SpecTreeTopology::kMaxNodes; ++k) path_c[k] = rpc->res.c1_tree_path[k];
            engine.dspark_commit_c1_gen_tree(c1.pos, c1_tree, path_c, rpc->res.out_count[0][0]);
        } else if (use_c1_tree) {
            engine.dspark_commit_c1_tree(c1.pos, rpc->res.out_count[0][0], int(rpc->res.c1_tree_branch));
        } else {
            engine.dspark_commit_c1(c1.pos, rpc->res.out_count[0][0]);
        }
    } else if (kind == g2m::StepFrameKind::SpecDecodeDp || kind == g2m::StepFrameKind::HybridStep) {
        const bool is_hybrid = (kind == g2m::StepFrameKind::HybridStep);
        const g2m::SpecDecodeDpPayload& dp = is_hybrid ? ctrl.body.hybrid.dec : ctrl.body.dec_dp;
        const g2m::HybridStepPayload& hyb = ctrl.body.hybrid;
        const int B_req = dp.b_local;
        const int eff_r = dp_r;
        const auto* dslots = rpc->arena.dec_slots[eff_r];
        // Phase 4A W5b CL-5 -> F2 cross-rank lockstep consensus:
        // All ranks MUST agree on FB128 (1x T=128) vs F2 (2x FB96 T=96) before any HCCL collective!
        bool f2_split = !is_hybrid && (B_req == 64) && (dp.f2_split != 0);
        int k_in_cap = f2_split ? 3 : k_fold_for_batch(B_req);
        if (B_req == 64) {
            if (f2_split) {
                engine.latch_fb128_f2();
            } else {
                const bool ok = engine.prepare_fb128_or_degrade();
                rpc->res.rank_fb128_f2[rank] = ok ? 0u : 1u;
                if (coord.world_size() > 1) coord.barrier();
                if (cl5_f2_any_rank_degraded(rpc->res.rank_fb128_f2, coord.world_size())) {
                    engine.latch_fb128_f2();
                    f2_split = true;  // Transition step: dec_slots.pf_tok6 was packed with K=2 -> pad into 2x FB96!
                }
            }
        }
        if (rank == 0) rpc->res.f2_split_active = f2_split ? 1 : 0;
        auto run_dspark_dp_slice = [&](int B, int sb, int max_k_in) {
            int32_t slice_in_pos[kMaxSlotsPerRank]{};
            uint8_t slice_active_mask[kMaxSlotsPerRank]{};
            uint8_t slice_is_prefill[kMaxSlotsPerRank]{};
            for (int i = 0; i < B; ++i) {
                const int s = sb + i;
                slice_in_pos[i] = dslots[s].in_pos;
                slice_active_mask[i] = dp.slot_active(eff_r, s) ? 1u : 0u;
                slice_is_prefill[i] = dslots[s].is_prefill;
            }
            const int k_ver_def = k_fold_for_batch(B);
            const int k_ver = (sb == 0 && B >= 2 && B <= 16 && !dp.all_prefill && dp.target_k > 0)
                                  ? std::clamp(int(dp.target_k), 1, k_ver_def)
                                  : k_ver_def;
            const int k_draft_eff = std::max(0, std::min(k_ver, max_k_in) - 1);
            const int T_ver = B * k_ver;
            if (is_dp_leader) {
                for (int i = 0; i < B; ++i) {
                    rpc->res.out_conf_valid[eff_r][sb + i] = 0;
                    rpc->res.out_draft_avail[eff_r][sb + i] = 0;
                }
            }
            if (sb > 0) {
                bool any_act = false;
                for (int rr = 0; rr < engine.dp_groups() && !any_act; ++rr) {
                    for (int i = 0; i < B; ++i) {
                        if (dp.slot_active(rr, sb + i)) { any_act = true; break; }
                    }
                }
                if (!any_act) {
                    if (is_dp_leader) {
                        for (int i = 0; i < B; ++i) {
                            rpc->res.out_count[eff_r][sb + i] = 0;
                            rpc->res.out_verify_len[eff_r][sb + i] = 0;
                        }
                    }
                    return;
                }
            }
            for (int i = 0; i < B; ++i) {
                const int s = sb + i;
                if (dslots[s].pf_reset) {
                    engine.reset_slot(s);
                    if (is_dp_leader) {
                        slot_hist[s].clear();
                        if (guided_ctx) guided_ctx->clear_slot(s);
                    }
                }
            }
            // Phase 9C W9C-4A + Post-9 L3-A: Multi-Stream 0Tr-FGCB-Tree (N=6) + Prompt Lookup Trie trees on 8c Track B.
            // Lockstep consensus across ALL DP ranks (never local-only!) so idle ranks never diverge from active ranks!
            bool any_dp_pre_tree = false;
            if (sb == 0 && !tp4) {
                for (int rr = 0; rr < engine.dp_groups() && !any_dp_pre_tree; ++rr) {
                    for (int i = 0; i < B; ++i) {
                        if (dp.slot_active(rr, i) && rpc->arena.dec_slots[rr][i].has_pre_tree) {
                            any_dp_pre_tree = true;
                            break;
                        }
                    }
                }
            }
            const bool use_batch_tree = !is_hybrid && (sb == 0) && !tp4 &&
                                        !dp.all_prefill && (!dp.all_pre_draft || any_dp_pre_tree) &&
                                        (std::min(k_ver, max_k_in) >= Dsv41Engine::kVerifyBlockK) &&
                                        (dp.use_batch_tree != 0 || any_dp_pre_tree) &&
                                        engine.batch_tree_supported(B);
            if (use_batch_tree) {
                if (rank == 0) rpc->res.out_used_batch_tree = 1;
                int32_t draft_tok[8] = {};
                int32_t draft_pos[8] = {};
                uint8_t is_stoch[8] = {};
                float temps[8] = {};
                int32_t top_ks[8] = {};
                float top_ps[8] = {};
                uint8_t allow_tree[8] = {};
                float u64_batch[8 * 64] = {};
                bool any_stoch_tree = false;
                bool any_stoch_verify = false;
                for (int i = 0; i < B; ++i) {
                    const bool dec_i = dp.slot_active(eff_r, i) && !dslots[i].is_prefill &&
                                       !dslots[i].has_pre_draft;
                    if (dp.slot_active(eff_r, i) && !dslots[i].is_prefill &&
                        dslots[i].sp.temperature > 1e-4f && !dslots[i].sp.want_logprobs) {
                        any_stoch_verify = true;
                    }
                    if (dec_i) {
                        draft_tok[i] = dslots[i].in_tok;
                        draft_pos[i] = dslots[i].in_pos;
                        allow_tree[i] = 1;
                        const auto& spi = dslots[i].sp;
                        if (spi.temperature > 1e-4f) {
                            is_stoch[i] = 1;
                            temps[i] = spi.temperature;
                            top_ks[i] = spi.top_k;
                            top_ps[i] = spi.top_p;
                            any_stoch_tree = true;
                            std::mt19937_64 dr_rng(spi.seed ^ 0x9e3779b97f4a7c15ull);
                            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                            for (int u = 0; u < 64; ++u) u64_batch[i * 64 + u] = u01(dr_rng);
                        } else {
                            temps[i] = 1.0f;
                            top_ps[i] = 1.0f;
                        }
                    } else {
                        temps[i] = 1.0f;
                        top_ps[i] = 1.0f;
                    }
                }
                g2m::SpecTreeTopology batch_trees[8];
                g2m::DraftSparseDist batch_q[8][g2m::SpecTreeTopology::kMaxNodes];
                if (!dp.all_pre_draft) {
                    engine.dspark_draft_batch_tree(draft_tok, draft_pos, B, is_stoch, temps, top_ks, top_ps,
                                                   u64_batch, batch_trees, any_stoch_tree ? batch_q : nullptr,
                                                   allow_tree, /*force_mode=*/0);
                }

                int32_t vlen[8] = {};
                bool need_vlen = false;
                for (int i = 0; i < B; ++i) {
                    vlen[i] = k_ver;
                    if (!dp.slot_active(eff_r, i)) {
                        batch_trees[i] = g2m::SpecTreeTopology{};
                        vlen[i] = 0;
                    } else if (dslots[i].is_prefill) {
                        const int take = std::clamp(int(dslots[i].pf_take), 1, k_ver);
                        int32_t pf6[6] = {};
                        for (int k = 0; k < take; ++k) pf6[k] = dslots[i].pf_tok6[k];
                        batch_trees[i] = g2m::SpecTreeTopology::make_linear(pf6, k_ver, dslots[i].in_pos);
                        batch_trees[i].is_gen_tree = false;
                        vlen[i] = take;
                        if (take < k_ver) need_vlen = true;
                        if (dslots[i].sp.has_penalties()) {
                            slot_hist[i].add_prompt_tokens(pf6, take);
                        }
                    } else if (dslots[i].has_pre_tree) {
                        batch_trees[i] = rpc->arena.dp_pre_tree[eff_r][i];
                        is_stoch[i] = 0;
                        if (!batch_trees[i].is_gen_tree) {
                            vlen[i] = std::clamp(batch_trees[i].n_nodes, 1, k_ver);
                            if (vlen[i] < k_ver) need_vlen = true;
                        }
                    } else if (dslots[i].has_pre_draft) {
                        int32_t pd6[6] = {};
                        pd6[0] = dslots[i].in_tok;
                        for (int k = 0; k < k_ver - 1; ++k) {
                            pd6[1 + k] = (k < k_draft_eff) ? dslots[i].pre_draft[k] : 0;
                        }
                        batch_trees[i] = g2m::SpecTreeTopology::make_linear(pd6, k_ver, dslots[i].in_pos);
                        batch_trees[i].is_gen_tree = false;
                        is_stoch[i] = 0;
                    }
                    rpc->res.out_verify_len[eff_r][i] = vlen[i];
                }

                const auto vr = engine.dspark_verify_batch_gen_tree(
                    batch_trees, slice_in_pos, B, slice_active_mask,
                    need_vlen ? vlen : nullptr, /*gather_sparse_topk=*/any_stoch_verify);

                int32_t comm[8] = {};
                int paths[8][g2m::SpecTreeTopology::kMaxNodes] = {};
                for (int i = 0; i < B; ++i) {
                    if (!dp.slot_active(eff_r, i)) {
                        comm[i] = 0;
                        rpc->res.out_count[eff_r][i] = 0;
                        continue;
                    }
                    if (dslots[i].is_prefill) {
                        const int take = std::clamp(int(dslots[i].pf_take), 1, k_ver);
                        comm[i] = take;
                        for (int k = 0; k < take && k < k_ver; ++k) paths[i][k] = k;
                        rpc->res.out_count[eff_r][i] = 0;
                        if (dslots[i].pf_final) {
                            const int slot_idx = i * k_ver + (take - 1);
                            int32_t nt = vr.target_tokens[size_t(slot_idx)];
                            float lp = 0.0f;
                            GuidedDecoder* gd = guided_ctx ? guided_ctx->get(i) : nullptr;
                            GuidedMaskStats gs{};
                            if (dslots[i].sp.need_cpu_logits()) {
                                engine.download_slot_logits(slot_idx, logits_tmp);
                                const bool apply_gd = (gd != nullptr && dslots[i].guided_need_tok0 != 0);
                                nt = sample_logits(logits_tmp, dslots[i].sp, &slot_hist[i],
                                                   apply_gd ? gd : nullptr, apply_gd ? &gs : nullptr);
                                if (dslots[i].sp.want_logprobs) lp = compute_token_logprob(logits_tmp, nt);
                                if (gd) {
                                    rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                                    gd->advance(nt);
                                    if (apply_gd) flush_gstats(gs);
                                    else rpc->telemetry.guided_fast_accepts_total.fetch_add(1, std::memory_order_relaxed);
                                    guided_ctx->schedule_shadow_prefetch(gd);
                                }
                            } else if (gd != nullptr) {
                                rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                                const bool need_mask = (dslots[i].guided_need_tok0 != 0);
                                if (!need_mask || gd->is_unconstrained() || gd->is_token_allowed(nt)) {
                                    gd->advance(nt);
                                    rpc->telemetry.guided_fast_accepts_total.fetch_add(1, std::memory_order_relaxed);
                                    guided_ctx->schedule_shadow_prefetch(gd);
                                } else {
                                    engine.download_slot_logits(slot_idx, logits_tmp);
                                    nt = gd->argmax_allowed_logits(logits_tmp.data(), logits_tmp.size(), &gs);
                                    gd->advance(nt);
                                    rpc->telemetry.guided_mask_interventions_total.fetch_add(1, std::memory_order_relaxed);
                                    flush_gstats(gs);
                                    guided_ctx->schedule_shadow_prefetch(gd);
                                }
                            }
                            slot_hist[i].add_gen(nt);
                            rpc->res.out_tokens[eff_r][i] = nt;
                            rpc->res.out_logprobs[eff_r][i] = lp;
                        }
                        continue;
                    }
                    GuidedDecoder* gd = guided_ctx ? guided_ctx->get(i) : nullptr;
                    GuidedMaskStats gs{};
                    int n_emit = 0;
                    if (batch_trees[i].is_gen_tree) {
                        if (dslots[i].sp.need_cpu_logits()) {
                            int32_t emitted12[12]{};
                            float emitted_lp[12]{};
                            int32_t path32[g2m::SpecTreeTopology::kMaxNodes]{};
                            float* lp_out = dslots[i].sp.want_logprobs ? emitted_lp : nullptr;
                            n_emit = verify_dspark_stochastic_gen_tree(
                                engine, batch_trees[i], dslots[i].sp, &slot_hist[i], logits_tmp,
                                emitted12, lp_out, path32, is_stoch[i] ? batch_q[i] : nullptr,
                                /*allow_sparse_topk=*/true, /*allow_full_fallback=*/true,
                                /*slot_offset=*/i * k_ver, gd, &gs);
                            for (int k = 0; k < n_emit; ++k) {
                                rpc->res.out_multi[eff_r][i][k] = emitted12[k];
                                rpc->res.out_multi_logprobs[eff_r][i][k] = emitted_lp[k];
                                paths[i][k] = int(path32[k]);
                            }
                            if (gd) { rpc->telemetry.guided_steps_total.fetch_add(uint64_t(n_emit), std::memory_order_relaxed); flush_gstats(gs); }
                        } else if (gd != nullptr) {
                            int u = 0;
                            while (n_emit < 12) {
                                paths[i][n_emit] = u;
                                int32_t tgt = vr.target_tokens[size_t(i * k_ver + u)];
                                rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                                if (gd->is_unconstrained() || gd->is_token_allowed(tgt)) {
                                    gd->advance(tgt);
                                    rpc->res.out_multi[eff_r][i][n_emit++] = tgt;
                                    rpc->telemetry.guided_fast_accepts_total.fetch_add(1, std::memory_order_relaxed);
                                    int matched = -1;
                                    for (int c = u + 1; c < batch_trees[i].n_nodes; ++c) {
                                        if (int(batch_trees[i].par[c]) == u && batch_trees[i].tok[c] == tgt) { matched = c; break; }
                                    }
                                    if (matched < 0) break;
                                    u = matched;
                                } else {
                                    engine.download_slot_logits(i * k_ver + u, logits_tmp);
                                    tgt = gd->argmax_allowed_logits(logits_tmp.data(), logits_tmp.size(), &gs);
                                    gd->advance(tgt);
                                    rpc->res.out_multi[eff_r][i][n_emit++] = tgt;
                                    rpc->telemetry.guided_mask_interventions_total.fetch_add(1, std::memory_order_relaxed);
                                    flush_gstats(gs);
                                    break;
                                }
                            }
                        } else {
                            int32_t emitted[g2m::SpecTreeTopology::kMaxNodes]{};
                            n_emit = g2m::verify_gen_tree_greedy(
                                batch_trees[i], vr.target_tokens.data() + size_t(i * k_ver),
                                emitted, paths[i]);
                            for (int k = 0; k < n_emit; ++k) {
                                rpc->res.out_multi[eff_r][i][k] = emitted[k];
                            }
                        }
                    } else {
                        const int max_draft = std::clamp(
                            std::min(int(vlen[i]), std::max(1, batch_trees[i].n_nodes)) - 1, 0, k_draft_eff);
                        if (dslots[i].sp.need_cpu_logits()) {
                            int32_t emitted[6]{};
                            float emitted_lp[6]{};
                            float* lp_out = dslots[i].sp.want_logprobs ? emitted_lp : nullptr;
                            n_emit = verify_dspark_stochastic(
                                engine, i * k_ver, &batch_trees[i].tok[1], dslots[i].sp,
                                &slot_hist[i], logits_tmp, emitted, lp_out, max_draft,
                                is_stoch[i] ? batch_q[i] : nullptr, /*allow_sparse_topk=*/true, /*allow_full_fallback=*/true,
                                gd, &gs);
                            for (int k = 0; k < n_emit; ++k) {
                                rpc->res.out_multi[eff_r][i][k] = emitted[k];
                                rpc->res.out_multi_logprobs[eff_r][i][k] = emitted_lp[k];
                                paths[i][k] = k;
                            }
                            if (gd) { rpc->telemetry.guided_steps_total.fetch_add(uint64_t(n_emit), std::memory_order_relaxed); flush_gstats(gs); }
                        } else if (gd != nullptr) {
                            for (int k = 0; k <= max_draft; ++k) {
                                paths[i][n_emit] = k;
                                int32_t tgt = vr.target_tokens[size_t(i * k_ver + k)];
                                rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                                if (gd->is_unconstrained() || gd->is_token_allowed(tgt)) {
                                    gd->advance(tgt);
                                    rpc->res.out_multi[eff_r][i][n_emit++] = tgt;
                                    rpc->telemetry.guided_fast_accepts_total.fetch_add(1, std::memory_order_relaxed);
                                    if (k == max_draft || tgt != batch_trees[i].tok[1 + k]) break;
                                } else {
                                    engine.download_slot_logits(i * k_ver + k, logits_tmp);
                                    tgt = gd->argmax_allowed_logits(logits_tmp.data(), logits_tmp.size(), &gs);
                                    gd->advance(tgt);
                                    rpc->res.out_multi[eff_r][i][n_emit++] = tgt;
                                    rpc->telemetry.guided_mask_interventions_total.fetch_add(1, std::memory_order_relaxed);
                                    flush_gstats(gs);
                                    break;
                                }
                            }
                        } else {
                            int acc = 0;
                            while (acc < max_draft &&
                                   vr.target_tokens[size_t(i * k_ver + acc)] == batch_trees[i].tok[1 + acc]) {
                                ++acc;
                            }
                            n_emit = acc + 1;
                            for (int k = 0; k < acc; ++k) {
                                rpc->res.out_multi[eff_r][i][k] = batch_trees[i].tok[1 + k];
                                paths[i][k] = k;
                            }
                            rpc->res.out_multi[eff_r][i][acc] = vr.target_tokens[size_t(i * k_ver + acc)];
                            paths[i][acc] = acc;
                        }
                    }
                    comm[i] = n_emit;
                    rpc->res.out_count[eff_r][i] = n_emit;
                    if (batch_trees[i].is_gen_tree) {
                        const int u_last = paths[i][std::clamp(n_emit - 1, 0, g2m::SpecTreeTopology::kMaxNodes - 1)];
                        bool u_has_child = false;
                        for (int c = u_last + 1; c < batch_trees[i].n_nodes; ++c) {
                            if (int(batch_trees[i].par[c]) == u_last) { u_has_child = true; break; }
                        }
                        if (!u_has_child) {
                            // Leaf reached -> right-censored at exact accepted branch depth (n_emit - 1)!
                            rpc->res.out_draft_avail[eff_r][i] = uint8_t(std::clamp(n_emit - 1, 0, 5));
                        } else {
                            // Rejected at internal node with child(ren) -> uncensored failure at depth (n_emit - 1).
                            rpc->res.out_draft_avail[eff_r][i] =
                                uint8_t(std::clamp(std::max(n_emit, batch_trees[i].max_depth()), 1, 5));
                        }
                    } else {
                        const int lin_d = std::clamp(
                            std::min(int(vlen[i]), std::max(1, batch_trees[i].n_nodes)) - 1, 0, k_draft_eff);
                        rpc->res.out_draft_avail[eff_r][i] = uint8_t(std::clamp(lin_d, 0, 5));
                    }
                    for (int k = 0; k < n_emit; ++k) slot_hist[i].add_gen(rpc->res.out_multi[eff_r][i][k]);
                }
                engine.dspark_commit_batch_gen_tree(slice_in_pos, batch_trees, paths, comm, B);
                return;
            }
            if (rank == 0 && sb == 0) rpc->res.out_used_batch_tree = 0;
            Dsv41DraftResult dr;
            if (!dp.all_prefill && !dp.all_pre_draft && k_draft_eff > 0) {
                int32_t draft_tok[kMaxSlotsPerRank];
                int32_t draft_pos[kMaxSlotsPerRank];
                g2m::Dsv41BatchStochSlotParams stoch_slots[kMaxSlotsPerRank]{};
                for (int i = 0; i < B; ++i) {
                    const int s = sb + i;
                    const bool act_s = dp.slot_active(eff_r, s);
                    if (act_s && !dslots[s].is_prefill) {
                        draft_tok[i] = dslots[s].in_tok;
                        draft_pos[i] = dslots[s].in_pos;
                    } else {
                        draft_tok[i] = 0;
                        draft_pos[i] = 0;
                    }
                    stoch_slots[i] = g2m::dsv41_make_rpc_batch_stoch_slot(
                        act_s, dslots[s].is_prefill != 0, dslots[s].has_pre_draft != 0,
                        dslots[s].sp.temperature, dslots[s].sp.top_k, dslots[s].sp.top_p,
                        dslots[s].sp.seed, dslots[s].in_pos);
                }
                const g2m::Dsv41BatchStochDraftConfig stoch_cfg{stoch_slots, B};
                dr = engine.dspark_draft_batch(draft_tok, draft_pos, B, sb, k_draft_eff, &stoch_cfg);
                if (is_dp_leader && !dr.conf_probs.empty()) {
                    const int n_conf_steps = std::clamp(k_draft_eff, 1, 5);
                    for (int i = 0; i < B; ++i) {
                        const int s = sb + i;
                        if (dp.slot_active(eff_r, s) && !dslots[s].is_prefill &&
                            !dslots[s].has_pre_draft &&
                            size_t(i * 5 + n_conf_steps) <= dr.conf_probs.size()) {
                            const float p1 = std::clamp(dr.conf_probs[size_t(i * 5)], 0.0f, 1.0f);
                            float sum_p = 0.0f;
                            for (int k = 0; k < n_conf_steps; ++k) {
                                sum_p += std::clamp(dr.conf_probs[size_t(i * 5 + k)], 0.0f, 1.0f);
                            }
                            rpc->res.out_conf_valid[eff_r][s] = 1;
                            rpc->res.out_conf_p1[eff_r][s] = p1;
                            rpc->res.out_conf_p_eff[eff_r][s] = sum_p / float(n_conf_steps);
                        }
                    }
                }
            }
            int32_t toks_ver[Dsv41Engine::kMaxVerifyTokens];
            for (int i = 0; i < B; ++i) {
                const int s = sb + i;
                if (!dp.slot_active(eff_r, s)) {
                    for (int k = 0; k < k_ver; ++k) toks_ver[i * k_ver + k] = 0;
                } else if (dslots[s].is_prefill) {
                    const int take = std::clamp(int(dslots[s].pf_take), 1, std::min(k_ver, max_k_in));
                    for (int k = 0; k < k_ver; ++k) {
                        toks_ver[i * k_ver + k] = (k < take) ? dslots[s].pf_tok6[k] : 0;
                    }
                    if (is_dp_leader && dslots[s].sp.has_penalties()) {
                        slot_hist[s].add_prompt_tokens(&toks_ver[i * k_ver], take);
                    }
                } else if (dslots[s].has_pre_draft) {
                    toks_ver[i * k_ver] = dslots[s].in_tok;
                    for (int k = 0; k < k_ver - 1; ++k) {
                        toks_ver[i * k_ver + 1 + k] = (k < k_draft_eff) ? dslots[s].pre_draft[k] : 0;
                    }
                } else {
                    toks_ver[i * k_ver] = dslots[s].in_tok;
                    for (int k = 0; k < k_ver - 1; ++k) {
                        toks_ver[i * k_ver + 1 + k] = (k < k_draft_eff) ? dr.draft_tokens[size_t(i * 5 + k)] : 0;
                    }
                }
            }
            int32_t vlen[kMaxSlotsPerRank];
            const int eff_k_max = std::min(k_ver, max_k_in);
            for (int i = 0; i < B; ++i) vlen[i] = eff_k_max;
            const bool run_varlen = (dp.mtp_varlen_enable != 0) && (sb == 0) && (B <= 16) &&
                                    (k_ver == Dsv41Engine::kVerifyBlockK);
            bool need_vlen = run_varlen || (eff_k_max < k_ver);
            if (run_varlen) {
                const float* probs = (!dp.all_prefill && !dr.conf_probs.empty())
                                         ? dr.conf_probs.data()
                                         : nullptr;
                int32_t pf_take_i32[kStepFrameMaxSlotsPerRank]{};
                for (int i = 0; i < B; ++i) pf_take_i32[i] = int32_t(dslots[i].pf_take);
                const auto prop = engine.mtp_varlen().prepare_rank(
                    B, slice_active_mask, slice_is_prefill,
                    pf_take_i32, probs);
                const int target_q = engine.mtp_varlen().sync_via_shm(coord, rank, prop);
                engine.mtp_varlen().assign_verify_lens(
                    B, slice_active_mask, slice_is_prefill,
                    pf_take_i32, prop, target_q, vlen);
            } else {
                for (int i = 0; i < B; ++i) {
                    const int s = sb + i;
                    if (!dp.slot_active(eff_r, s)) {
                        vlen[i] = 0;
                    } else if (dslots[s].is_prefill) {
                        vlen[i] = std::clamp(int(dslots[s].pf_take), 1, eff_k_max);
                        if (vlen[i] < k_ver) need_vlen = true;
                    }
                }
            }
            if (is_dp_leader) {
                for (int i = 0; i < B; ++i) rpc->res.out_verify_len[eff_r][sb + i] = vlen[i];
            }
            bool any_stoch_lin = false;
            bool any_need_full_logits = false;
            bool any_need_argmax = false;
            for (int i = 0; i < B; ++i) {
                const int s = sb + i;
                if (!dp.slot_active(eff_r, s)) continue;
                const auto& sp_i = dslots[s].sp;
                if (dslots[s].is_prefill) {
                    if (dslots[s].pf_final) {
                        if (sp_i.need_cpu_logits()) any_need_full_logits = true;
                        else any_need_argmax = true;
                    }
                    continue;
                }
                if (sp_i.need_cpu_logits()) {
                    if (sp_i.temperature > 1e-4f && !sp_i.want_logprobs) any_stoch_lin = true;
                    else any_need_full_logits = true;
                } else {
                    any_need_argmax = true;
                }
            }
            // W3.5 S1: Unlock TP4 multi-stream (B>=2) sparse top-k AllGather (24*24*4=2,304 candidates/tok,
            // 21x smaller HCL AllGather, 10.5x smaller PCIe D2H, 56x faster CPU softmax, +0 B HBM, +0 B code_pool)
            // with exact lazy full-vocab gather fallback on any sparse tail miss!
            const bool tp4_can_sparse =
                tp4 && engine.tp4_sparse_topk_supported(T_ver) && any_stoch_lin && !any_need_full_logits;
            const bool pass_sparse_verify =
                (!tp4 && any_stoch_lin) || (tp4_can_sparse && !any_need_argmax);
            const auto vr = is_hybrid
                ? [&]() {
                      Dsv41Engine::Dsv41HybridStepRequest hreq{};
                      hreq.t_budget = hyb.hyb_t_budget;
                      hreq.dec_toks = toks_ver;
                      hreq.dec_start_pos = slice_in_pos;
                      hreq.B_local = B;
                      hreq.dec_active_mask = slice_active_mask;
                      hreq.dec_verify_lens = need_vlen ? vlen : nullptr;
                      hreq.dec_slot_base = sb;
                      hreq.gather_sparse_topk = pass_sparse_verify;
                      hreq.k_ver_override = k_ver;
                      hreq.pf_slot = hyb.pf_slot[eff_r];
                      hreq.pf_tokens = (hyb.pf_n_tokens[eff_r] > 0) ? rpc->arena.hyb_pf_chunk_toks[eff_r] : nullptr;
                      hreq.pf_tokens_is_slice = true;
                      hreq.pf_start_off = hyb.pf_start_off[eff_r];
                      hreq.pf_n_tokens = hyb.pf_n_tokens[eff_r];
                      hreq.pf_total_len = hyb.pf_total_len[eff_r];
                      hreq.pf_replay_min_pos = hyb.pf_replay_min_pos[eff_r];
                      hreq.pf_reset_slot = (hyb.pf_reset[eff_r] != 0);
                      hreq.any_rank_yoco_tail = (hyb.any_yoco_tail != 0);
                      return engine.dspark_hybrid_verify_prefill_step(hreq);
                  }()
                : engine.dspark_verify_batch(toks_ver, slice_in_pos, B,
                                             slice_active_mask,
                                             need_vlen ? vlen : nullptr, sb, pass_sparse_verify, k_ver);
            bool tp4_gathered_all = false;
            if (tp4) {
                if (any_need_full_logits || (any_stoch_lin && !tp4_can_sparse)) {
                    engine.gather_tp4_logits(0, T_ver);
                    tp4_gathered_all = true;
                    if (is_dp_leader) {
                        rpc->res.step_tp4_gather_calls[eff_r] += 1u;
                        rpc->res.step_tp4_gather_rows_actual[eff_r] += uint32_t(T_ver);
                        rpc->res.step_tp4_gather_rows_full_batch[eff_r] += uint32_t(T_ver);
                        rpc->telemetry.tp4_gather_calls_total.fetch_add(1u, std::memory_order_relaxed);
                        rpc->telemetry.tp4_gather_rows_actual_total.fetch_add(
                            uint64_t(T_ver), std::memory_order_relaxed);
                        rpc->telemetry.tp4_gather_rows_full_batch_total.fetch_add(
                            uint64_t(T_ver), std::memory_order_relaxed);
                    }
                } else if (tp4_can_sparse && any_need_argmax) {
                    // Mixed greedy + stochastic batch: verify_argmax_reduce produced vr.target_tokens,
                    // now gather sparse top-k for stochastic slots without full-vocab gather!
                    engine.gather_tp4_verify_topk(T_ver);
                }
            }
            int32_t comm[kMaxSlotsPerRank] = {};
            int dp_g_fix_slot[kMaxSlotsPerRank];
            uint8_t dp_stoch_fallback[kMaxSlotsPerRank] = {};
            int dp_stoch_max_draft[kMaxSlotsPerRank] = {};
            for (int i = 0; i < B; ++i) dp_g_fix_slot[i] = -1;
            if (is_dp_leader) {
                rpc->res.dp_guided_need_gather[eff_r] = 0;
                std::memset(rpc->res.dp_gather_row_mask[eff_r], 0, sizeof(rpc->res.dp_gather_row_mask[eff_r]));

                struct LinearVerifyTask {
                    int i = 0;
                    int s = 0;
                    int logit_base = 0;
                    int max_draft = 0;
                    int n_rows = 1;
                    bool try_sparse = false;
                    bool tp4_lazy_fallback = false;
                    GuidedDecoder* gd = nullptr;
                };
                struct LinearVerifyOut {
                    int n_emit = -1;
                    int32_t emitted[12]{};
                    float emitted_lp[12]{};
                    GuidedMaskStats gs{};
                    GuidedDecoder guided_after;
                    bool has_guided_after = false;
                };
                LinearVerifyTask stoch_tasks[kMaxSlotsPerRank];
                LinearVerifyOut stoch_outs[kMaxSlotsPerRank];
                int n_stoch_tasks = 0;
                int sparse_task_ids[kMaxSlotsPerRank];
                int n_sparse_tasks = 0;
                int dense_task_ids[kMaxSlotsPerRank];
                int n_dense_tasks = 0;

                for (int i = 0; i < B; ++i) {
                    const int s = sb + i;
                    if (!dp.slot_active(eff_r, s)) {
                        comm[i] = 0;
                        rpc->res.out_count[eff_r][s] = 0;
                        continue;
                    }
                    if (dslots[s].is_prefill) {
                        const int take = dslots[s].pf_take;
                        comm[i] = take;
                        rpc->res.out_count[eff_r][s] = 0;
                        if (dslots[s].pf_final) {
                            const int slot_idx = i * k_ver + (take - 1);
                            int32_t nt = vr.target_tokens[size_t(slot_idx)];
                            float lp = 0.0f;
                            GuidedDecoder* gd = guided_ctx ? guided_ctx->get(s) : nullptr;
                            GuidedMaskStats gs{};
                            bool defer_tp4_fix = false;
                            if (dslots[s].sp.need_cpu_logits()) {
                                engine.download_slot_logits(slot_idx, logits_tmp);
                                const bool apply_gd = (gd != nullptr && dslots[s].guided_need_tok0 != 0);
                                nt = sample_logits(logits_tmp, dslots[s].sp, &slot_hist[s],
                                                   apply_gd ? gd : nullptr, apply_gd ? &gs : nullptr);
                                if (dslots[s].sp.want_logprobs) lp = compute_token_logprob(logits_tmp, nt);
                                if (gd) {
                                    rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                                    gd->advance(nt);
                                    if (apply_gd) flush_gstats(gs);
                                    else rpc->telemetry.guided_fast_accepts_total.fetch_add(1, std::memory_order_relaxed);
                                    guided_ctx->schedule_shadow_prefetch(gd);
                                }
                            } else if (gd != nullptr) {
                                rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                                const bool need_mask = (dslots[s].guided_need_tok0 != 0);
                                if (!need_mask || gd->is_unconstrained() || gd->is_token_allowed(nt)) {
                                    gd->advance(nt);
                                    rpc->telemetry.guided_fast_accepts_total.fetch_add(1, std::memory_order_relaxed);
                                    guided_ctx->schedule_shadow_prefetch(gd);
                                } else if (!tp4 || tp4_gathered_all) {
                                    engine.download_slot_logits(slot_idx, logits_tmp);
                                    nt = gd->argmax_allowed_logits(logits_tmp.data(), logits_tmp.size(), &gs);
                                    gd->advance(nt);
                                    rpc->telemetry.guided_mask_interventions_total.fetch_add(1, std::memory_order_relaxed);
                                    flush_gstats(gs);
                                    guided_ctx->schedule_shadow_prefetch(gd);
                                } else {
                                    dp_g_fix_slot[i] = slot_idx;
                                    (void)g2m::Tp4GatherMask256::set_row(
                                        rpc->res.dp_gather_row_mask[eff_r], slot_idx, T_ver);
                                    rpc->res.dp_guided_need_gather[eff_r] = 1;
                                    defer_tp4_fix = true;
                                }
                            }
                            if (!defer_tp4_fix) {
                                slot_hist[s].add_gen(nt);
                                rpc->res.out_tokens[eff_r][s] = nt;
                                rpc->res.out_logprobs[eff_r][s] = lp;
                            }
                        }
                        continue;
                    }
                    const int max_draft = std::clamp(int(vlen[i]) - 1, 0, k_draft_eff);
                    rpc->res.out_draft_avail[eff_r][s] = uint8_t(std::clamp(max_draft, 0, 5));
                    GuidedDecoder* gd = guided_ctx ? guided_ctx->get(s) : nullptr;
                    GuidedMaskStats gs{};
                    int n_emit = 0;
                    if (dslots[s].sp.need_cpu_logits()) {
                        const bool use_tp4_sparse_slot =
                            tp4_can_sparse && !tp4_gathered_all &&
                            dslots[s].sp.temperature > 1e-4f && !dslots[s].sp.want_logprobs;
                        const bool try_sparse =
                            (!tp4 || use_tp4_sparse_slot) &&
                            dslots[s].sp.temperature > 1e-4f && !dslots[s].sp.want_logprobs;
                        const int tidx = n_stoch_tasks++;
                        stoch_tasks[tidx] = LinearVerifyTask{
                            i, s, i * k_ver, max_draft, max_draft + 1, try_sparse, use_tp4_sparse_slot, gd};
                        if (try_sparse) sparse_task_ids[n_sparse_tasks++] = tidx;
                        else dense_task_ids[n_dense_tasks++] = tidx;
                        continue;
                    } else if (gd != nullptr) {
                        bool violated = false;
                        for (int k = 0; k <= max_draft; ++k) {
                            int32_t tgt = vr.target_tokens[size_t(i * k_ver + k)];
                            rpc->telemetry.guided_steps_total.fetch_add(1, std::memory_order_relaxed);
                            if (gd->is_unconstrained() || gd->is_token_allowed(tgt)) {
                                gd->advance(tgt);
                                rpc->res.out_multi[eff_r][s][n_emit++] = tgt;
                                rpc->telemetry.guided_fast_accepts_total.fetch_add(1, std::memory_order_relaxed);
                                if (k == max_draft || tgt != toks_ver[i * k_ver + 1 + k]) break;
                            } else if (!tp4 || tp4_gathered_all) {
                                engine.download_slot_logits(i * k_ver + k, logits_tmp);
                                tgt = gd->argmax_allowed_logits(logits_tmp.data(), logits_tmp.size(), &gs);
                                gd->advance(tgt);
                                rpc->res.out_multi[eff_r][s][n_emit++] = tgt;
                                rpc->telemetry.guided_mask_interventions_total.fetch_add(1, std::memory_order_relaxed);
                                flush_gstats(gs);
                                break;
                            } else {
                                const int fix_row = i * k_ver + k;
                                dp_g_fix_slot[i] = fix_row;
                                rpc->res.out_count[eff_r][s] = -(n_emit + 1);
                                (void)g2m::Tp4GatherMask256::set_row(
                                    rpc->res.dp_gather_row_mask[eff_r], fix_row, T_ver);
                                rpc->res.dp_guided_need_gather[eff_r] = 1;
                                violated = true;
                                break;
                            }
                        }
                        if (violated) continue;
                    } else {
                        int acc = 0;
                        while (acc < max_draft && vr.target_tokens[size_t(i * k_ver + acc)] == toks_ver[i * k_ver + 1 + acc]) ++acc;
                        n_emit = acc + 1;
                        for (int k = 0; k < acc; ++k) rpc->res.out_multi[eff_r][s][k] = toks_ver[i * k_ver + 1 + k];
                        rpc->res.out_multi[eff_r][s][acc] = vr.target_tokens[size_t(i * k_ver + acc)];
                    }
                    comm[i] = n_emit;
                    rpc->res.out_count[eff_r][s] = n_emit;
                    for (int k = 0; k < n_emit; ++k) slot_hist[s].add_gen(rpc->res.out_multi[eff_r][s][k]);
                }

                // Issue #10: Single-thread batched PDMA D2H + multi-core deterministic CPU verify
                // across all B >= 2 stochastic / CPU-logits slots (ZERO PDMA calls inside worker threads).
                if (n_stoch_tasks > 0) {
                    auto& vrt = worker_verify_runtime();
                    constexpr int32_t kVocabSize = 129280;

                    if (n_sparse_tasks > 0) {
                        rpc->res.step_sparse_verify_attempts[eff_r] += uint32_t(n_sparse_tasks);
                        rpc->telemetry.sparse_verify_attempts_total.fetch_add(
                            uint64_t(n_sparse_tasks), std::memory_order_relaxed);

                        const int sp_base_row =
                            (n_sparse_tasks == 1) ? stoch_tasks[sparse_task_ids[0]].logit_base : 0;
                        const int sp_dl_rows =
                            (n_sparse_tasks == 1) ? stoch_tasks[sparse_task_ids[0]].n_rows : T_ver;
                        int batch_k_part = 0;
                        const bool sp_ok_dl = engine.download_verify_topk_sparse_range(
                            sp_base_row, sp_dl_rows, vrt.batch_sp_vals, vrt.batch_sp_idxs, batch_k_part);
                        const size_t row_stride =
                            (sp_ok_dl && sp_dl_rows > 0) ? (vrt.batch_sp_vals.size() / size_t(sp_dl_rows)) : 0u;
                        const int n_parts = int(row_stride / 64u);
                        const bool sp_valid = sp_ok_dl && batch_k_part > 0 && n_parts > 0 &&
                                              row_stride == size_t(n_parts) * 64u &&
                                              vrt.batch_sp_vals.size() == size_t(sp_dl_rows) * row_stride &&
                                              vrt.batch_sp_idxs.size() == vrt.batch_sp_vals.size();

                        if (sp_valid) {
                            vrt.pool.parallel_for(size_t(n_sparse_tasks), [&](size_t idx, size_t wid) {
                                const int tidx = sparse_task_ids[idx];
                                const auto& t = stoch_tasks[tidx];
                                auto& out = stoch_outs[tidx];
                                auto& wscratch = vrt.scratches[wid];
                                GuidedDecoder g_local;
                                GuidedDecoder* g_ptr = nullptr;
                                if (t.gd && t.gd->active()) {
                                    g_local = *t.gd;
                                    g_ptr = &g_local;
                                }
                                const size_t rel_row = size_t(t.logit_base - sp_base_row);
                                const g2m::DraftSparseDist* slot_q =
                                    g2m::dsv41_select_slot_q_dists(dslots[t.s].has_pre_draft != 0, dr, t.i);
                                out.n_emit = g2m::verify_linear_sparse_cpu(
                                    vrt.batch_sp_vals.data() + rel_row * row_stride,
                                    vrt.batch_sp_idxs.data() + rel_row * row_stride,
                                    row_stride, n_parts, batch_k_part, kVocabSize,
                                    &toks_ver[t.logit_base + 1], dslots[t.s].sp, &slot_hist[t.s],
                                    t.max_draft, slot_q, g_ptr, &out.gs, wscratch, out.emitted);
                                if (out.n_emit > 0 && g_ptr != nullptr) {
                                    out.guided_after = std::move(g_local);
                                    out.has_guided_after = true;
                                }
                            });
                        }

                        uint32_t sp_hits = 0;
                        uint32_t sp_fbs = 0;
                        for (int k = 0; k < n_sparse_tasks; ++k) {
                            const int tidx = sparse_task_ids[k];
                            const auto& t = stoch_tasks[tidx];
                            if (stoch_outs[tidx].n_emit > 0) {
                                ++sp_hits;
                            } else {
                                ++sp_fbs;
                                if (t.tp4_lazy_fallback) {
                                    dp_stoch_fallback[t.i] = 1;
                                    dp_stoch_max_draft[t.i] = t.max_draft;
                                    (void)g2m::Tp4GatherMask256::set_range(
                                        rpc->res.dp_gather_row_mask[eff_r], t.logit_base, t.n_rows, T_ver);
                                    rpc->res.dp_guided_need_gather[eff_r] = 1;
                                } else {
                                    dense_task_ids[n_dense_tasks++] = tidx;
                                }
                            }
                        }
                        rpc->res.step_sparse_verify_hits[eff_r] += sp_hits;
                        rpc->res.step_sparse_verify_fallbacks[eff_r] += sp_fbs;
                        if (sp_hits) {
                            rpc->telemetry.sparse_verify_hits_total.fetch_add(sp_hits, std::memory_order_relaxed);
                        }
                        if (sp_fbs) {
                            rpc->telemetry.sparse_verify_fallbacks_total.fetch_add(sp_fbs, std::memory_order_relaxed);
                        }
                    }

                    if (n_dense_tasks > 0) {
                        if (vrt.dense_slot_bufs.size() < size_t(n_dense_tasks)) {
                            vrt.dense_slot_bufs.resize(size_t(n_dense_tasks));
                        }
                        // Main thread ONLY performs all PDMA D2H downloads into disjoint per-task host buffers.
                        for (int k = 0; k < n_dense_tasks; ++k) {
                            const auto& t = stoch_tasks[dense_task_ids[k]];
                            engine.download_slot_logits_range(t.logit_base, t.n_rows, vrt.dense_slot_bufs[size_t(k)]);
                        }
                        vrt.pool.parallel_for(size_t(n_dense_tasks), [&](size_t k, size_t wid) {
                            const int tidx = dense_task_ids[k];
                            const auto& t = stoch_tasks[tidx];
                            auto& out = stoch_outs[tidx];
                            auto& wscratch = vrt.scratches[wid];
                            auto& lbuf = vrt.dense_slot_bufs[k];
                            const size_t vocab = lbuf.size() / size_t(t.n_rows);
                            out.gs = GuidedMaskStats{};
                            GuidedDecoder g_local;
                            GuidedDecoder* g_ptr = nullptr;
                            if (t.gd && t.gd->active()) {
                                g_local = *t.gd;
                                g_ptr = &g_local;
                            }
                            float* lp_out = dslots[t.s].sp.want_logprobs ? out.emitted_lp : nullptr;
                            const g2m::DraftSparseDist* slot_q =
                                g2m::dsv41_select_slot_q_dists(dslots[t.s].has_pre_draft != 0, dr, t.i);
                            out.n_emit = g2m::verify_linear_dense_cpu(
                                lbuf.data(), vocab, &toks_ver[t.logit_base + 1], dslots[t.s].sp,
                                &slot_hist[t.s], t.max_draft, slot_q, g_ptr, &out.gs, wscratch,
                                out.emitted, lp_out, build_guided_filtered_dist_span, greedy_guided_argmax_span);
                            if (out.n_emit > 0 && g_ptr != nullptr) {
                                out.guided_after = std::move(g_local);
                                out.has_guided_after = true;
                            }
                        });
                    }

                    // Main thread ONLY commits results, GuidedDecoder state, SlotHistory, and telemetry.
                    for (int tidx = 0; tidx < n_stoch_tasks; ++tidx) {
                        const auto& t = stoch_tasks[tidx];
                        auto& out = stoch_outs[tidx];
                        if (out.n_emit < 0) continue;  // Deferred to TP4 minimal-span fallback below.
                        for (int k = 0; k < out.n_emit; ++k) {
                            rpc->res.out_multi[eff_r][t.s][k] = out.emitted[k];
                            rpc->res.out_multi_logprobs[eff_r][t.s][k] = out.emitted_lp[k];
                            slot_hist[t.s].add_gen(out.emitted[k]);
                        }
                        comm[t.i] = out.n_emit;
                        rpc->res.out_count[eff_r][t.s] = out.n_emit;
                        if (t.gd) {
                            if (out.has_guided_after) *t.gd = std::move(out.guided_after);
                            rpc->telemetry.guided_steps_total.fetch_add(
                                uint64_t(out.n_emit), std::memory_order_relaxed);
                            flush_gstats(out.gs);
                            guided_ctx->schedule_shadow_prefetch(t.gd);
                        }
                    }
                }
            }
            if (tp4) {
                coord.barrier();
                g2m::Tp4GatherPlan dp_plans[kMaxRanks]{};
                int max_spans = 0;
                for (int rr = 0; rr < engine.dp_groups(); ++rr) {
                    if (rpc->res.dp_guided_need_gather[rr] != 0) {
                        dp_plans[rr] = g2m::plan_tp4_gather_spans(rpc->res.dp_gather_row_mask[rr], T_ver);
                        if (!dp_plans[rr].valid || dp_plans[rr].n_spans == 0) {
                            // Fail-closed: all 4 ranks of rr read identical mask & T_ver -> identical full span.
                            dp_plans[rr].spans[0] = {0, T_ver};
                            dp_plans[rr].n_spans = 1;
                            dp_plans[rr].total_rows_gathered = T_ver;
                            dp_plans[rr].valid = true;
                        }
                        if (dp_plans[rr].n_spans > max_spans) max_spans = dp_plans[rr].n_spans;
                    }
                }
                if (max_spans > 0) {
                    const auto& my_plan = dp_plans[eff_r];
                    auto* vrt_ptr = (is_dp_leader && my_plan.n_spans > 0) ? &worker_verify_runtime() : nullptr;
                    if (vrt_ptr && vrt_ptr->tp4_span_bufs.size() < size_t(my_plan.n_spans)) {
                        vrt_ptr->tp4_span_bufs.resize(size_t(my_plan.n_spans));
                    }
                    // Symmetric collective loop across ALL world ranks (safe on both 4c TP4 and 8c DP2xTP4):
                    // Each TP4 group invokes gather_tp4_logits identically on all 4 ranks for each merged span;
                    // leader drains PDMA D2H for span `sp_i` BEFORE the inter-span barrier allows span `sp_i+1`
                    // to overwrite sc_.tp4_logits_full (+0 B HBM).
                    for (int sp_i = 0; sp_i < max_spans; ++sp_i) {
                        if (sp_i < my_plan.n_spans) {
                            const auto& sp_rng = my_plan.spans[sp_i];
                            engine.gather_tp4_logits(sp_rng.first_row, sp_rng.row_count);
                            if (vrt_ptr) {
                                engine.download_slot_logits_range(sp_rng.first_row, sp_rng.row_count,
                                                                  vrt_ptr->tp4_span_bufs[size_t(sp_i)]);
                            }
                        }
                        if (sp_i + 1 < max_spans) {
                            coord.barrier();
                        }
                    }
                    if (vrt_ptr) {
                        rpc->res.step_tp4_gather_calls[eff_r] += uint32_t(my_plan.n_spans);
                        rpc->res.step_tp4_gather_rows_actual[eff_r] += uint32_t(my_plan.total_rows_gathered);
                        rpc->res.step_tp4_gather_rows_full_batch[eff_r] += uint32_t(T_ver);
                        rpc->telemetry.tp4_gather_calls_total.fetch_add(
                            uint64_t(my_plan.n_spans), std::memory_order_relaxed);
                        rpc->telemetry.tp4_gather_rows_actual_total.fetch_add(
                            uint64_t(my_plan.total_rows_gathered), std::memory_order_relaxed);
                        rpc->telemetry.tp4_gather_rows_full_batch_total.fetch_add(
                            uint64_t(T_ver), std::memory_order_relaxed);

                        auto locate_host_rows = [&](int row0, int n_rows, size_t& out_vocab) -> float* {
                            for (int sp_i = 0; sp_i < my_plan.n_spans; ++sp_i) {
                                const auto& sp_rng = my_plan.spans[sp_i];
                                if (row0 >= sp_rng.first_row &&
                                    row0 + n_rows <= sp_rng.first_row + sp_rng.row_count) {
                                    auto& buf = vrt_ptr->tp4_span_bufs[size_t(sp_i)];
                                    out_vocab = buf.size() / size_t(sp_rng.row_count);
                                    return buf.data() + size_t(row0 - sp_rng.first_row) * out_vocab;
                                }
                            }
                            out_vocab = 0u;
                            return nullptr;
                        };

                        // Resolve all stochastic sparse fallbacks in parallel over disjoint host slices in tp4_span_bufs.
                        struct FbTask {
                            int i = 0;
                            int s = 0;
                            int logit_base = 0;
                            int max_draft = 0;
                            int n_rows = 1;
                            float* host_ptr = nullptr;
                            size_t vocab = 0;
                            GuidedDecoder* gd = nullptr;
                        };
                        struct FbOut {
                            int n_emit = 0;
                            int32_t emitted[12]{};
                            GuidedMaskStats gs{};
                            GuidedDecoder guided_after;
                            bool has_guided_after = false;
                        };
                        FbTask fb_tasks[kMaxSlotsPerRank];
                        FbOut fb_outs[kMaxSlotsPerRank];
                        int n_fb_tasks = 0;
                        for (int i = 0; i < B; ++i) {
                            if (dp_stoch_fallback[i] == 0) continue;
                            const int s = sb + i;
                            const int md = dp_stoch_max_draft[i];
                            const int nr = md + 1;
                            size_t vocab = 0;
                            float* ptr = locate_host_rows(i * k_ver, nr, vocab);
                            if (ptr && vocab > 0) {
                                fb_tasks[n_fb_tasks++] = FbTask{
                                    i, s, i * k_ver, md, nr, ptr, vocab,
                                    guided_ctx ? guided_ctx->get(s) : nullptr};
                            }
                        }
                        if (n_fb_tasks > 0) {
                            vrt_ptr->pool.parallel_for(size_t(n_fb_tasks), [&](size_t idx, size_t wid) {
                                const auto& ft = fb_tasks[idx];
                                auto& fo = fb_outs[idx];
                                auto& wscratch = vrt_ptr->scratches[wid];
                                GuidedDecoder g_local;
                                GuidedDecoder* g_ptr = nullptr;
                                if (ft.gd && ft.gd->active()) {
                                    g_local = *ft.gd;
                                    g_ptr = &g_local;
                                }
                                const g2m::DraftSparseDist* slot_q =
                                    g2m::dsv41_select_slot_q_dists(dslots[ft.s].has_pre_draft != 0, dr, ft.i);
                                fo.n_emit = g2m::verify_linear_dense_cpu(
                                    ft.host_ptr, ft.vocab, &toks_ver[ft.logit_base + 1], dslots[ft.s].sp,
                                    &slot_hist[ft.s], ft.max_draft, slot_q, g_ptr, &fo.gs, wscratch,
                                    fo.emitted, nullptr, build_guided_filtered_dist_span,
                                    greedy_guided_argmax_span);
                                if (fo.n_emit > 0 && g_ptr != nullptr) {
                                    fo.guided_after = std::move(g_local);
                                    fo.has_guided_after = true;
                                }
                            });
                            for (int idx = 0; idx < n_fb_tasks; ++idx) {
                                const auto& ft = fb_tasks[idx];
                                auto& fo = fb_outs[idx];
                                for (int k = 0; k < fo.n_emit; ++k) {
                                    rpc->res.out_multi[eff_r][ft.s][k] = fo.emitted[k];
                                    rpc->res.out_multi_logprobs[eff_r][ft.s][k] = 0.0f;
                                    slot_hist[ft.s].add_gen(fo.emitted[k]);
                                }
                                rpc->res.out_count[eff_r][ft.s] = fo.n_emit;
                                if (ft.gd) {
                                    if (fo.has_guided_after) *ft.gd = std::move(fo.guided_after);
                                    rpc->telemetry.guided_steps_total.fetch_add(
                                        uint64_t(fo.n_emit), std::memory_order_relaxed);
                                    flush_gstats(fo.gs);
                                    guided_ctx->schedule_shadow_prefetch(ft.gd);
                                }
                            }
                        }

                        // Resolve any deferred greedy/prefill guided fixes directly from host tp4_span_bufs (0 PDMA!).
                        GuidedMaskStats gs{};
                        for (int i = 0; i < B; ++i) {
                            if (dp_stoch_fallback[i] != 0 || dp_g_fix_slot[i] < 0) continue;
                            const int s = sb + i;
                            size_t vocab = 0;
                            float* row_ptr = locate_host_rows(dp_g_fix_slot[i], 1, vocab);
                            if (!row_ptr || vocab == 0) continue;
                            GuidedDecoder* gd = guided_ctx ? guided_ctx->get(s) : nullptr;
                            const int32_t fixed = gd ? gd->argmax_allowed_logits(row_ptr, vocab, &gs)
                                                     : argmax_logits_span(row_ptr, vocab);
                            if (gd) {
                                gd->advance(fixed);
                                guided_ctx->schedule_shadow_prefetch(gd);
                            }
                            if (dslots[s].is_prefill) {
                                slot_hist[s].add_gen(fixed);
                                rpc->res.out_tokens[eff_r][s] = fixed;
                                rpc->res.out_logprobs[eff_r][s] = 0.0f;
                            } else {
                                const int n_ok = -(rpc->res.out_count[eff_r][s]) - 1;
                                rpc->res.out_multi[eff_r][s][n_ok] = fixed;
                                for (int k = 0; k <= n_ok; ++k) slot_hist[s].add_gen(rpc->res.out_multi[eff_r][s][k]);
                                rpc->res.out_count[eff_r][s] = n_ok + 1;
                            }
                            rpc->telemetry.guided_mask_interventions_total.fetch_add(1, std::memory_order_relaxed);
                        }
                        flush_gstats(gs);
                    }
                    coord.barrier();
                }
                for (int i = 0; i < B; ++i) {
                    const int s = sb + i;
                    if (!dp.slot_active(eff_r, s)) comm[i] = 0;
                    else if (dslots[s].is_prefill) comm[i] = dslots[s].pf_take;
                    else comm[i] = rpc->res.out_count[eff_r][s];
                }
            }
            engine.dspark_commit_batch(slice_in_pos, comm, B, sb, k_ver);
            // W7.4 B-1/B-2/B-4: Incremental slot_hist update on every active PF rank,
            // and per-rank hyb_pf_in_yoco_tail gating for finalize_pf_head / seed_prefill_context
            // STRICTLY AFTER Decode sampling & dspark_commit_batch.
            if (is_hybrid) {
                const int pf_n = hyb.pf_n_tokens[eff_r];
                const int pf_sl = hyb.pf_slot[eff_r];
                const bool pf_fin = (hyb.pf_is_final[eff_r] != 0);
                const int own_s = hyb.pf_own_slot[eff_r];
                if (pf_n > 0 && pf_sl >= 0) {
                    const int g_rep = hyb.pf_guided_replay_start[eff_r];
                    if (is_dp_leader && own_s >= 0 && own_s < slots_per_rank) {
                        if (hyb.pf_reset[eff_r] != 0) slot_hist[own_s].clear();
                        if (g_rep > 0 && hyb.pf_start_off[eff_r] + pf_n > g_rep) {
                            const int p_cnt = std::max(0, g_rep - hyb.pf_start_off[eff_r]);
                            if (p_cnt > 0) slot_hist[own_s].add_prompt_tokens(rpc->arena.hyb_pf_chunk_toks[eff_r], p_cnt);
                            for (int k = p_cnt; k < pf_n; ++k) slot_hist[own_s].add_gen(rpc->arena.hyb_pf_chunk_toks[eff_r][k]);
                        } else {
                            slot_hist[own_s].add_prompt_tokens(rpc->arena.hyb_pf_chunk_toks[eff_r], pf_n);
                        }
                    }
                    if (hyb.pf_in_yoco_tail[eff_r] != 0) {
                        if (pf_fin) {
                            const auto& pf_sp = hyb.pf_sp[eff_r];
                            const char* pf_gspec = rpc->arena.dp_pf_guided_spec[eff_r];
                            const uint32_t pf_glen = (hyb.pf_guided_bind[eff_r] != 0)
                                                         ? uint32_t(::strnlen(pf_gspec, kMaxGuidedSpecBytes))
                                                         : 0u;
                            const bool pf_copy_lg = pf_sp.need_cpu_logits() || (pf_glen > 0);
                            auto pf_res = engine.dspark_hybrid_finalize_pf_head(pf_sl, hyb.hyb_t_budget, pf_copy_lg);
                            if (is_dp_leader) {
                                if (hyb.pf_guided_bind[eff_r] != 0 || pf_glen > 0 ||
                                    hyb.pf_reset[eff_r] != 0) {
                                    const int32_t* rtoks = (g_rep > 0 && g_rep < hyb.pf_total_len[eff_r])
                                                               ? rpc->arena.dp_pf_tokens[eff_r]
                                                               : nullptr;
                                    bind_guided_slot(own_s, pf_gspec, pf_glen, rtoks, g_rep, hyb.pf_total_len[eff_r]);
                                }
                                float pf_lp = 0.0f;
                                const int32_t pf_nt =
                                    apply_guided_tok0(own_s, pf_res.next_token, pf_res.logits, pf_sp, pf_lp);
                                slot_hist[own_s].add_gen(pf_nt);
                                rpc->res.hyb_pf_out_tok[eff_r] = pf_nt;
                                rpc->res.hyb_pf_out_lp[eff_r] =
                                    (pf_sp.need_cpu_logits() && pf_sp.want_logprobs) ? pf_lp : 0.0f;
                            }
                        }
                        engine.dspark_hybrid_seed_prefill_context(pf_sl, hyb.hyb_t_budget, pf_n,
                                                                  hyb.pf_start_off[eff_r],
                                                                  /*release_stage=*/pf_fin);
                    }
                }
            }
        };
        if (f2_split) {
            run_dspark_dp_slice(32, 0, k_in_cap);
            run_dspark_dp_slice(32, 32, k_in_cap);
        } else {
            run_dspark_dp_slice(B_req, 0, k_in_cap);
        }
    }
    // W4.5: Publish per-slot constrained guided-grammar phase for phase-aware SmartDynK (+0 B HBM).
    if (is_dp_leader && guided_ctx && dp_r >= 0 && dp_r < kMaxRanks) {
        const int ns = std::min(slots_per_rank, kMaxSlotsPerRank);
        for (int s = 0; s < ns; ++s) {
            const GuidedDecoder* gd = guided_ctx->get(s);
            rpc->telemetry.out_guided_constrained[dp_r][s] =
                (gd && gd->active() && !gd->is_unconstrained() && !gd->is_thinking_specials_only()) ? 1 : 0;
        }
    }
    // Phase 6 W1.3 + Post-9 P10-B2 + L6: Publish per-rank admission headroom, host private bytes & HBM/code_pool telemetry before coord.barrier().
    {
        const KvBudgetInfo kb = engine.kv_budget();
        if (engine.kv_paged_enabled() || engine.host_kv_offload_enabled()) {
            rpc->telemetry.rank_admit_free[rank] = kb.admission_free_pages;
            rpc->telemetry.rank_host_priv[rank] = kb.host_private_bytes;
        }
        rpc->telemetry.rank_kv_pool_total_frames[rank] = uint64_t(std::max(0, kb.total_frames));
        rpc->telemetry.rank_kv_pool_used_frames[rank] = uint64_t(std::max(0, kb.total_frames - kb.free_frames));
    }
    {
        const auto hb_cp = engine.hbm_breakdown();
        rpc->telemetry.rank_synapse_total_bytes[rank] = hb_cp.synapse_total_bytes;
        rpc->telemetry.rank_synapse_free_bytes[rank] = hb_cp.synapse_free_bytes;
        rpc->telemetry.rank_code_pool_used[rank] = hb_cp.code_pool_used_bytes;
        rpc->telemetry.rank_code_pool_cap[rank] = hb_cp.code_pool_cap_bytes;
        rpc->telemetry.rank_code_pool_evictions[rank] = engine.code_pool_eviction_count();
        rpc->telemetry.rank_dp_residency_mask[rank] = engine.dp_plan_residency_mask();
        const auto pc = engine.path_coverage();
        rpc->telemetry.rank_cov_verify_b6[rank] = pc.verify_b6_steps;
        rpc->telemetry.rank_cov_verify_b12[rank] = pc.verify_b12_steps;
        rpc->telemetry.rank_cov_verify_t6[rank] = pc.verify_t6_steps;
        rpc->telemetry.rank_cov_verify_t12[rank] = pc.verify_t12_steps;
        rpc->telemetry.rank_cov_verify_t24p[rank] = pc.verify_t24p_steps;
        rpc->telemetry.rank_cov_pf_attn_fp8_sp[rank] = pc.pf_attn_fp8_sp_calls;
        rpc->telemetry.rank_cov_two_stage_lmhead[rank] = pc.two_stage_lmhead_calls;
        rpc->telemetry.rank_cov_bf16_full_lmhead[rank] = pc.bf16_full_lmhead_calls;
        rpc->telemetry.rank_telemetry_valid[rank] = 1;
    }
}

}  // namespace srv_detail
}  // namespace g2m
