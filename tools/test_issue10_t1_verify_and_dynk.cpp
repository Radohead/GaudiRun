// SPDX-License-Identifier: Apache-2.0
// Pure-CPU L0 + ASan/UBSan/LSan + TSan Prove-RED / Prove-GREEN unit test suite
// for Issue #10 (stochastic speculative verification & SmartDynK):
//   1. SmartDynKController: T=0 vs T>0 dual-table timing isolation & step-1 regime recovery
//   2. SmartDynKController: mixed long/short batch (1x520K + 15x4K) straggler-weighted cost model
//   3. Tp4GatherMask256 / plan_tp4_gather_spans / validate_tp4_gather_symmetry (OOB & deadlock guards)
//   4. StochasticVerifyPool + verify_linear_sparse_cpu / verify_linear_dense_cpu bit-exactness,
//      real GuidedDecoder shared-cache thread safety, zero-churn persistent threads, & TSan stress.
//   5. Batch stochastic RPC glue integration: has_pre_draft q_dist masking, mixed T=0/T>0 & sb>0 F2 slices,
//      4-rank TP4 cross-card seed/param lockstep, real dsv41_unpack_markov_top192_q_dist_bytes ->
//      verify_linear_sparse_cpu / verify_linear_dense_cpu acceptance leap, & empty q_dist Dirac safety.

#include "g2m/dsv41_control_laws.hpp"
#include "g2m/guided_decoding.hpp"
#include "g2m/serving_control_laws.hpp"
#include "g2m/serving_control_plane.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/spec_sampling.hpp"
#include "g2m/step_frame.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

void build_guided_dist_test(float* row, size_t vocab, const g2m::SamplingParams& sp,
                            std::vector<std::pair<float, int32_t>>& probs,
                            double& out_sum, size_t& out_keep,
                            g2m::GuidedDecoder* guided, g2m::GuidedMaskStats* gstats) {
    if (guided && guided->active()) {
        if (!sp.want_logprobs && (sp.min_p <= 0.0f || sp.min_p >= 1.0e-6f)) {
            double fast_sum = 0.0;
            const auto res = guided->try_collect_sampling_candidates(
                row, vocab, sp.temperature, sp.top_p, probs, fast_sum, gstats);
            if (res == g2m::GuidedSampleFilterResult::Unconstrained) {
                (void)g2m::ExactTwoPassSampler::build_filtered_dist(
                    row, vocab, sp.temperature, sp.min_p, sp.top_k, sp.top_p, probs, out_sum, out_keep);
                return;
            }
            if (res == g2m::GuidedSampleFilterResult::FastCandidatesReady) {
                g2m::finish_filtered_dist(probs, fast_sum, sp.top_k, sp.top_p, out_sum, out_keep, sp.min_p);
                return;
            }
        } else if (guided->is_unconstrained()) {
            if (gstats) ++gstats->fast_accepts;
            (void)g2m::ExactTwoPassSampler::build_filtered_dist(
                row, vocab, sp.temperature, sp.min_p, sp.top_k, sp.top_p, probs, out_sum, out_keep);
            return;
        }
        (void)guided->apply_mask_to_logits(row, vocab, gstats);
    }
    (void)g2m::ExactTwoPassSampler::build_filtered_dist(
        row, vocab, sp.temperature, sp.min_p, sp.top_k, sp.top_p, probs, out_sum, out_keep);
}

int32_t greedy_guided_argmax_test(float* row, size_t vocab,
                                  g2m::GuidedDecoder* guided, g2m::GuidedMaskStats* gstats) {
    const int32_t raw_best = g2m::argmax_logits_cpu(row, vocab);
    if (!guided || !guided->active()) return raw_best;
    if (guided->is_unconstrained() || guided->is_token_allowed(raw_best)) {
        if (gstats) ++gstats->fast_accepts;
        return raw_best;
    }
    (void)guided->apply_mask_to_logits(row, vocab, gstats);
    if (gstats) ++gstats->interventions;
    return g2m::argmax_logits_cpu(row, vocab);
}

// Build a compact synthetic GuidedVocabIndex with JSON punctuation, ASCII letters/digits, and EOS.
g2m::GuidedVocabIndex make_test_guided_vocab() {
    std::vector<std::string> pieces;
    pieces.reserve(256);
    pieces.push_back("<eos>");      // 0: stop
    pieces.push_back("{");          // 1
    pieces.push_back("}");          // 2
    pieces.push_back("\"");         // 3
    pieces.push_back(":");          // 4
    pieces.push_back(",");          // 5
    pieces.push_back(" ");          // 6
    pieces.push_back("ok");         // 7
    pieces.push_back("true");       // 8
    pieces.push_back("false");      // 9
    pieces.push_back("status");     // 10
    pieces.push_back("score");      // 11
    pieces.push_back("0");          // 12
    pieces.push_back("1");          // 13
    pieces.push_back("42");         // 14
    pieces.push_back("99");         // 15
    for (int i = 16; i < 256; ++i) {
        pieces.push_back(std::string(1, char('a' + (i % 26))));
    }
    std::vector<uint8_t> specials(pieces.size(), 0);
    specials[0] = 1;
    g2m::GuidedVocabIndex vi;
    vi.build_from_vocab(pieces, specials, /*eos_id=*/0, /*eot_id=*/-1, /*think_end_id=*/-1);
    return vi;
}

// Synthesize partitioned sparse top-K buffers [n_rows, n_parts * 64] matching HL-225 format
// (slot 0 unused/metadata, slots 1..k_part carry top-k values and token IDs per partition).
struct SyntheticSparseBatch {
    int n_rows = 0;
    int n_parts = 4;
    int k_part = 8;
    int vocab = 256;
    size_t row_stride = 0;
    std::vector<float> sp_vals;
    std::vector<int32_t> sp_idxs;
    std::vector<float> dense_logits;  // [n_rows, vocab]
};

SyntheticSparseBatch make_synthetic_batch(int n_rows, int vocab, int n_parts, int k_part,
                                          uint64_t seed, bool sharp_tail) {
    SyntheticSparseBatch b;
    b.n_rows = n_rows;
    b.n_parts = n_parts;
    b.k_part = k_part;
    b.vocab = vocab;
    b.row_stride = size_t(n_parts) * 64u;
    b.sp_vals.assign(size_t(n_rows) * b.row_stride, -1e9f);
    b.sp_idxs.assign(size_t(n_rows) * b.row_stride, -1);
    b.dense_logits.assign(size_t(n_rows) * size_t(vocab), -40.0f);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> base_dist(sharp_tail ? -30.0f : -1.5f,
                                                    sharp_tail ? -18.0f : 1.5f);
    std::uniform_real_distribution<float> peak_dist(sharp_tail ? 6.0f : 1.0f,
                                                    sharp_tail ? 12.0f : 3.0f);

    const int part_w = (vocab + n_parts - 1) / n_parts;
    for (int r = 0; r < n_rows; ++r) {
        float* row = b.dense_logits.data() + size_t(r) * size_t(vocab);
        for (int v = 0; v < vocab; ++v) {
            row[v] = base_dist(rng);
        }
        // Plant 4 strong peaks across partitions
        for (int p = 0; p < 4; ++p) {
            const int tid = int((rng() % uint64_t(vocab)));
            row[tid] = peak_dist(rng);
        }
        // Extract exact per-partition top-k_part into [n_parts, 64]
        for (int p = 0; p < n_parts; ++p) {
            const int lo = p * part_w;
            const int hi = std::min(vocab, lo + part_w);
            std::vector<std::pair<float, int32_t>> items;
            items.reserve(size_t(std::max(0, hi - lo)));
            for (int v = lo; v < hi; ++v) {
                items.emplace_back(row[v], int32_t(v));
            }
            std::sort(items.begin(), items.end(),
                      [](const auto& a, const auto& b2) {
                          return (a.first != b2.first) ? (a.first > b2.first) : (a.second < b2.second);
                      });
            float* pv = b.sp_vals.data() + size_t(r) * b.row_stride + size_t(p) * 64u;
            int32_t* pi = b.sp_idxs.data() + size_t(r) * b.row_stride + size_t(p) * 64u;
            for (int c = 1; c <= k_part && (c - 1) < int(items.size()); ++c) {
                pv[c] = items[size_t(c - 1)].first;
                pi[c] = items[size_t(c - 1)].second;
            }
        }
    }
    return b;
}

// ---------------------------------------------------------------------------
// Test 1: SmartDynKController cross-temperature isolation & step-1 recovery
// ---------------------------------------------------------------------------
void test_smart_dynk_temperature_isolation() {
    using namespace g2m;

    SmartDynKController ctl;
    ctl.configure(DynKTopology::TrackC_4c, DynKMode::Auto);

    // Phase 1: Run T=1 (stochastic) with moderate/low acceptance & slow K=6 step timings (1.42x prior)
    // and normal K=3 timings -> settles firmly at K=3 and populates regime=1 EMA!
    constexpr int B = 16;
    constexpr int kCtx = 16384;
    DynKSlotTracker t1_tr[B];
    DynKSlotView t1_views[B];
    for (int i = 0; i < B; ++i) {
        for (int j = 0; j < 12; ++j) {
            t1_tr[i].observe_spec_step(/*n_emit=*/2, /*d_avail=*/5, true, 0.45f, 0.45f, false);
        }
        t1_views[i] = DynKSlotView{&t1_tr[i], uint64_t(100 + i), kCtx, /*is_stoch=*/true, false, 0, false, false};
    }

    // Feed 8 slow K=6 observations in stochastic regime (1.45x prior) + K=3 normal observations
    const double p6_16k = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, B, 6, kCtx, false);
    const double p3_16k = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, B, 3, kCtx, false);
    for (int s = 0; s < 8; ++s) {
        ctl.observe_step_timing(B, 6, false, kCtx, p6_16k * 1.45, 0u, false, /*is_stoch=*/true);
        ctl.observe_step_timing(B, 3, false, kCtx, p3_16k * 0.90, 0u, false, /*is_stoch=*/true);
    }

    DynKDecision d_t1{};
    for (int s = 0; s < 6; ++s) {
        d_t1 = ctl.select(B, t1_views, B, false, false, false, 40ull << 20);
        ctl.observe_step_timing(B, d_t1.k_ver, d_t1.use_batch_tree, d_t1.eff_ctx_pos,
                                SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, B, d_t1.k_ver, kCtx, false),
                                0u, false, d_t1.is_stoch_regime, d_t1.prior_ms_sel);
    }
    check(d_t1.k_ver == 3 && d_t1.is_stoch_regime && ctl.current_k() == 3,
          "DynK T=1: settles cleanly at K=3 under stochastic high-entropy + slow K=6");

    // Verify greedy timing table (regime 0) was 0% polluted by stochastic observations!
    const double est6_greedy = ctl.estimated_step_ms(B, 6, kCtx, false, /*is_stoch=*/false);
    const double est3_greedy = ctl.estimated_step_ms(B, 3, kCtx, false, /*is_stoch=*/false);
    const double est6_stoch  = ctl.estimated_step_ms(B, 6, kCtx, false, /*is_stoch=*/true);
    check(std::fabs(est6_greedy - p6_16k) < 1e-9 && std::fabs(est3_greedy - p3_16k) < 1e-9,
          "DynK isolation: greedy (regime 0) estimated_step_ms 100% unpolluted by T=1 observations");
    check(est6_stoch > p6_16k * 1.15,
          "DynK isolation: stochastic (regime 1) retains its own observed slowdown");

    // Phase 2: Immediately switch to pure T=0 (greedy, typical high acceptance p~0.84)
    DynKSlotTracker t0_tr[B];
    DynKSlotView t0_views[B];
    for (int i = 0; i < B; ++i) {
        for (int j = 0; j < 10; ++j) {
            t0_tr[i].observe_spec_step(/*n_emit=*/5, /*d_avail=*/5, true, 0.84f, 0.84f, false);
        }
        t0_views[i] = DynKSlotView{&t0_tr[i], uint64_t(200 + i), kCtx, /*is_stoch=*/false, false, 0, false, false};
    }
    const DynKDecision d_t0_step1 = ctl.select(B, t0_views, B, false, false, false, 40ull << 20);
    check(d_t0_step1.k_ver == 6 && d_t0_step1.switched && !d_t0_step1.is_stoch_regime &&
              ctl.dwell_count() == 0,
          "DynK T=1->T=0 transition: recovers K=6 on STEP 1 with dwell_cnt_ cleared");

    // Phase 3: Reverse check — T=0 fast timings do NOT pollute T=1 regime 1, and T=1 settled at K=1
    // immediately wakes straight back to K=6 when pure T=0 returns!
    for (int s = 0; s < 8; ++s) {
        ctl.observe_step_timing(B, 6, false, kCtx, p6_16k * 0.72, 0u, false, /*is_stoch=*/false);
    }
    const double est6_stoch_after = ctl.estimated_step_ms(B, 6, kCtx, false, /*is_stoch=*/true);
    check(std::fabs(est6_stoch_after - est6_stoch) < 1e-9,
          "DynK isolation: T=0 observations do NOT pollute T=1 (regime 1) EMA");

    // Force T=1 into K=1 (ultra-high entropy), then switch back to pure T=0 -> step 1 jumps K=1 -> K=6!
    DynKSlotTracker t1_k1_tr[B];
    DynKSlotView t1_k1_views[B];
    for (int i = 0; i < B; ++i) {
        for (int j = 0; j < 12; ++j) {
            t1_k1_tr[i].observe_spec_step(/*n_emit=*/1, /*d_avail=*/5, true, 0.12f, 0.12f, false);
        }
        t1_k1_views[i] = DynKSlotView{&t1_k1_tr[i], uint64_t(300 + i), kCtx, /*is_stoch=*/true, false, 0, false, false};
    }
    const DynKDecision d_t1_k1 = ctl.select(B, t1_k1_views, B, false, false, false, 40ull << 20);
    check(d_t1_k1.k_ver == 1 && d_t1_k1.is_stoch_regime,
          "DynK T=0->T=1 ultra-high-entropy transition: adopts K=1 on step 1");
    const DynKDecision d_t0_recover = ctl.select(B, t0_views, B, false, false, false, 40ull << 20);
    check(d_t0_recover.k_ver == 6 && d_t0_recover.switched && !d_t0_recover.is_stoch_regime,
          "DynK T=1(K=1)->T=0 transition: bypasses K=1 lockout and recovers K=6 on step 1");
}

// ---------------------------------------------------------------------------
// Test 2: Mixed long/short context batch (1x520K + 15x4K) & homogeneous parity
// ---------------------------------------------------------------------------
void test_smart_dynk_mixed_context() {
    using namespace g2m;

    constexpr int B = 16;
    constexpr int kLongCtx = 520000;
    constexpr int kShortCtx = 4096;

    // 2a. Homogeneous batches: exact identity vs prior_step_ms (zero regression on 16x520K & 16x4K)
    DynKSlotTracker tr_u[B];
    DynKSlotView v_520k[B], v_4k[B];
    for (int i = 0; i < B; ++i) {
        v_520k[i] = DynKSlotView{&tr_u[i], uint64_t(1 + i), kLongCtx, false, false, 0, false, false};
        v_4k[i]   = DynKSlotView{&tr_u[i], uint64_t(1 + i), kShortCtx, false, false, 0, false, false};
    }
    check(SmartDynKController::effective_batch_ctx(v_520k, B) == kLongCtx &&
              SmartDynKController::effective_batch_ctx(v_4k, B) == kShortCtx,
          "DynK mixed-ctx: pure 16x520K and pure 16x4K effective_batch_ctx exact identity");
    for (int K : {1, 3, 6}) {
        const double b520 = SmartDynKController::batch_prior_step_ms(DynKTopology::TrackC_4c, B, K, v_520k, B);
        const double p520 = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, B, K, kLongCtx);
        const double b4   = SmartDynKController::batch_prior_step_ms(DynKTopology::TrackC_4c, B, K, v_4k, B);
        const double p4   = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, B, K, kShortCtx);
        check(std::fabs(b520 - p520) < 1e-12 && std::fabs(b4 - p4) < 1e-12,
              "DynK mixed-ctx: pure 16x520K and pure 16x4K batch_prior_step_ms exact identity");
    }

    // 2b. Mixed 1x520K + 15x4K on TrackC_4c B=16:
    //     Verify effective_ctx << 520K, batch_prior_step_ms << prior(520K), lower K6/K3 cost ratio,
    //     and K=6 selection is preserved where legacy max_ctx=520K falsely crushed to K=3!
    DynKSlotTracker tr_mix[B];
    DynKSlotView v_mix[B];
    for (int i = 0; i < B; ++i) {
        // Seed acceptance around p_hat ~ 0.74 (E(K=6)/E(K=3) ~ 1.404):
        //   Legacy max_ctx=520K has K6/K3 = 1.396 -> within 1% ITL tie-break -> crushes to K=3!
        //   New batch_prior_step_ms has K6/K3 = 1.367 -> +2.7% TPS win for K=6 -> stays K=6!
        for (int j = 0; j < 20; ++j) {
            const int em = (j % 4 == 0) ? 2 : ((j % 4 == 1) ? 3 : ((j % 4 == 2) ? 4 : 6));
            tr_mix[i].observe_spec_step(em, 5, true, 0.74f, 0.74f, false);
        }
        v_mix[i] = DynKSlotView{&tr_mix[i], uint64_t(400 + i), (i == 0) ? kLongCtx : kShortCtx,
                                false, false, 0, false, false};
    }
    const int eff_mix = SmartDynKController::effective_batch_ctx(v_mix, B);
    check(eff_mix > 40000 && eff_mix < 160000 &&
              SmartDynKController::ctx_bucket_index(eff_mix) != SmartDynKController::ctx_bucket_index(kLongCtx),
          "DynK mixed-ctx: 1x520K+15x4K effective_batch_ctx isolated from >384K pure bucket");

    const double mix_k3 = SmartDynKController::batch_prior_step_ms(DynKTopology::TrackC_4c, B, 3, v_mix, B);
    const double mix_k6 = SmartDynKController::batch_prior_step_ms(DynKTopology::TrackC_4c, B, 6, v_mix, B);
    const double max_k3 = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, B, 3, kLongCtx);
    const double max_k6 = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, B, 6, kLongCtx);
    check(mix_k6 < max_k6 * 0.60 && (mix_k6 / mix_k3) < (max_k6 / max_k3) - 0.02,
          "DynK mixed-ctx: 1x520K+15x4K batch prior avoids 520K overestimate & tightens K6/K3 ratio");

    SmartDynKController ctl_mix;
    ctl_mix.configure(DynKTopology::TrackC_4c, DynKMode::Auto);
    DynKDecision d_mix{};
    for (int s = 0; s < 6; ++s) {
        d_mix = ctl_mix.select(B, v_mix, B, false, false, false, 40ull << 20);
        ctl_mix.observe_step_timing(B, d_mix.k_ver, d_mix.use_batch_tree, d_mix.eff_ctx_pos,
                                    d_mix.prior_ms_sel, 0u, false, d_mix.is_stoch_regime, d_mix.prior_ms_sel);
    }
    check(d_mix.k_ver == 6,
          "DynK mixed-ctx: 1x520K+15x4K keeps K=6 instead of being falsely crushed to K=3");

    // Verify 1x520K+15x4K timing observation does NOT pollute pure 16x520K (ci=5) or pure 16x4K (ci=1)
    check(std::fabs(ctl_mix.estimated_step_ms(B, 6, kLongCtx, false, false) - max_k6) < 1e-9 &&
              std::fabs(ctl_mix.estimated_step_ms(B, 6, kShortCtx, false, false) -
                        SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, B, 6, kShortCtx)) < 1e-9,
          "DynK mixed-ctx: mixed batch EMA does not pollute pure 16x520K or pure 16x4K buckets");
}

// ---------------------------------------------------------------------------
// Test 3: TP4 minimal-span gather planner, 4-rank symmetry & OOB fail-closed
// ---------------------------------------------------------------------------
void test_tp4_gather_span_planner() {
    using namespace g2m;

    // 3a. 0 fallback -> 0 spans, 0 rows
    {
        uint64_t m[4] = {};
        const auto p = plan_tp4_gather_spans(m, 96);
        check(p.valid && p.n_spans == 0 && p.total_rows_gathered == 0,
              "TP4 gather planner: 0 fallback -> 0 calls, 0 rows");
    }

    // 3b. 1 stochastic miss (slot 5, k_ver=6, T_ver=96) -> 1 span {30, 6} (93.75% saved!)
    {
        uint64_t m[4] = {};
        check(Tp4GatherMask256::set_range(m, 5 * 6, 6, 96), "TP4 mask set_range valid");
        const auto p = plan_tp4_gather_spans(m, 96);
        check(p.valid && p.n_spans == 1 && p.spans[0].first_row == 30 &&
                  p.spans[0].row_count == 6 && p.total_rows_gathered == 6,
              "TP4 gather planner: 1-slot miss pulls 6 rows (not 96; 93.75% saved)");
    }

    // 3c. 2 adjacent misses (slot 2 & slot 3, k_ver=6) -> 1 merged span {12, 12}
    {
        uint64_t m[4] = {};
        check(Tp4GatherMask256::set_range(m, 2 * 6, 6, 96) &&
                  Tp4GatherMask256::set_range(m, 3 * 6, 6, 96),
              "TP4 mask set_range adjacent");
        const auto p = plan_tp4_gather_spans(m, 96);
        check(p.valid && p.n_spans == 1 && p.spans[0].first_row == 12 &&
                  p.spans[0].row_count == 12 && p.total_rows_gathered == 12,
              "TP4 gather planner: 2 adjacent misses merge into 1 span of 12 rows");
    }

    // 3d. 2 disjoint misses (slot 1 & slot 10) + 1 guided row (row 41) -> 3 minimal spans (13 rows)
    {
        uint64_t m[4] = {};
        check(Tp4GatherMask256::set_range(m, 1 * 6, 6, 96) &&
                  Tp4GatherMask256::set_row(m, 41, 96) &&
                  Tp4GatherMask256::set_range(m, 10 * 6, 6, 96),
              "TP4 mask disjoint + guided");
        const auto p = plan_tp4_gather_spans(m, 96);
        check(p.valid && p.n_spans == 3 &&
                  p.spans[0].first_row == 6 && p.spans[0].row_count == 6 &&
                  p.spans[1].first_row == 41 && p.spans[1].row_count == 1 &&
                  p.spans[2].first_row == 60 && p.spans[2].row_count == 6 &&
                  p.total_rows_gathered == 13,
              "TP4 gather planner: disjoint stoch + guided yields 3 exact spans (13 rows vs 96)");
    }

    // 3e. High-bit T_ver=192 (B=64, k_ver=3) span across word boundaries
    {
        uint64_t m[4] = {};
        check(Tp4GatherMask256::set_range(m, 62, 6, 192) &&   // crosses word 0 -> word 1
                  Tp4GatherMask256::set_range(m, 189, 3, 192), // word 2 tail
              "TP4 mask T_ver=192 word-boundary ranges");
        const auto p = plan_tp4_gather_spans(m, 192);
        check(p.valid && p.n_spans == 2 &&
                  p.spans[0].first_row == 62 && p.spans[0].row_count == 6 &&
                  p.spans[1].first_row == 189 && p.spans[1].row_count == 3 &&
                  p.total_rows_gathered == 9,
              "TP4 gather planner: T_ver=192 cross-word spans exact");
    }

    // 3f. >kMaxSpans disjoint single-row bits coalesce safely with 100% coverage
    {
        uint64_t m[4] = {};
        for (int r = 0; r < 90; r += 2) {
            check(Tp4GatherMask256::set_row(m, r, 96), "TP4 mask dense checkerboard set");
        }
        const auto p = plan_tp4_gather_spans(m, 96);
        bool all_covered = p.valid && p.n_spans == Tp4GatherPlan::kMaxSpans;
        for (int r = 0; all_covered && r < 90; r += 2) {
            bool hit = false;
            for (int k = 0; k < p.n_spans; ++k) {
                if (r >= p.spans[k].first_row && r < p.spans[k].first_row + p.spans[k].row_count) {
                    hit = true;
                    break;
                }
            }
            if (!hit) all_covered = false;
        }
        check(all_covered, "TP4 gather planner: >32 disjoint runs coalesce safely with 100% coverage");
    }

    // 3g. 4-rank symmetric agreement + 8c DP2xTP4 asymmetric-DP barrier count parity
    {
        uint64_t dp_masks[2][4] = {};
        (void)Tp4GatherMask256::set_range(dp_masks[0], 6, 6, 96);
        (void)Tp4GatherMask256::set_range(dp_masks[0], 54, 6, 96);
        // dp_masks[1] stays 0 (DP group 1 had 0 fallbacks!)

        Tp4GatherPlan g0_plans[4]{};
        Tp4GatherPlan g1_plans[4]{};
        int barriers_hit[8] = {};
        int gathers_called[8] = {};
        for (int r = 0; r < 8; ++r) {
            const int dp_r = r / 4;
            Tp4GatherPlan dp_p[2] = {
                plan_tp4_gather_spans(dp_masks[0], 96),
                plan_tp4_gather_spans(dp_masks[1], 96),
            };
            if (dp_r == 0) g0_plans[r % 4] = dp_p[0];
            else g1_plans[r % 4] = dp_p[1];
            const int max_spans = std::max(dp_p[0].n_spans, dp_p[1].n_spans);
            for (int sp_i = 0; sp_i < max_spans; ++sp_i) {
                if (sp_i < dp_p[dp_r].n_spans) ++gathers_called[r];
                if (sp_i + 1 < max_spans) ++barriers_hit[r];
            }
        }
        check(validate_tp4_gather_symmetry(g0_plans, 4) && validate_tp4_gather_symmetry(g1_plans, 4),
              "TP4 gather symmetry: all 4 ranks in each DP group compute identical gather plans");
        bool sync_ok = true;
        for (int r = 0; r < 8; ++r) {
            if (barriers_hit[r] != 1) sync_ok = false;
            if ((r < 4 && gathers_called[r] != 2) || (r >= 4 && gathers_called[r] != 0)) sync_ok = false;
        }
        check(sync_ok,
              "8c DP2xTP4 deadlock guard: asymmetric DP fallbacks execute identical world barriers & per-TP4 gathers");
    }

    // 3h. Fail-closed OOB checks
    {
        uint64_t m[4] = {};
        check(!Tp4GatherMask256::set_row(m, -1, 96) && !Tp4GatherMask256::set_row(m, 96, 96) &&
                  !Tp4GatherMask256::set_range(m, 92, 6, 96) && !Tp4GatherMask256::set_range(m, 0, 0, 96),
              "TP4 mask set_row/set_range rejects negative and OOB ranges");
        m[1] |= (1ull << (96 - 64));  // manually inject OOB bit 96 when T_ver=96
        check(!plan_tp4_gather_spans(m, 96).valid,
              "TP4 gather planner fails closed when any bit >= T_ver is set");
        check(!plan_tp4_gather_spans(m, -1).valid && !plan_tp4_gather_spans(m, 257).valid,
              "TP4 gather planner fails closed on invalid T_ver");
    }
}

// ---------------------------------------------------------------------------
// Test 4: StochasticVerifyPool bit-exactness (B=1..16), GuidedDecoder & TSan
// ---------------------------------------------------------------------------
void test_parallel_verify_determinism_and_tsan() {
    using namespace g2m;

    const auto vocab_idx = make_test_guided_vocab();
    const int kVocab = int(vocab_idx.vocab_size());
    constexpr int kParts = 4;
    constexpr int kPerPart = 8;
    constexpr int kVer = 6;

    // Compile a real JSON schema grammar shared across multiple concurrent slots!
    GuidedRequestSpec gspec;
    gspec.mode = GuidedRequestSpec::Mode::JsonSchema;
    gspec.enable_thinking = false;
    gspec.schema_json = nlohmann::ordered_json::parse(
        R"({"type":"object","properties":{"status":{"type":"string"},"score":{"type":"integer"}},"required":["status","score"],"additionalProperties":false})");
    CompiledGuidedGrammar gram;
    std::string gerr;
    check(CompiledGuidedGrammar::compile(gspec, vocab_idx, gram, gerr) && gram.valid(),
          "GuidedDecoder: compiled test JSON schema grammar for concurrent verify");

    StochasticVerifyPool pool4(4);
    StochasticVerifyPool pool8(8);

    // 4a. Bit-exact parity across B in {1, 2, 4, 6, 8, 12, 16} for BOTH sparse and dense verifiers
    //     (including penalties, logprobs, greedy-with-penalties, T>0 Leviathan, and real GuidedDecoder).
    for (int B : {1, 2, 4, 6, 8, 12, 16}) {
        const int T_ver = B * kVer;
        const auto batch_sharp = make_synthetic_batch(T_ver, kVocab, kParts, kPerPart,
                                                      0x10590001ull + uint64_t(B), /*sharp_tail=*/true);
        const auto batch_flat = make_synthetic_batch(T_ver, kVocab, kParts, kPerPart,
                                                     0x10590055ull + uint64_t(B), /*sharp_tail=*/false);

        std::vector<SamplingParams> sps(static_cast<size_t>(B));
        std::vector<SamplingPenaltyHistory> hists(static_cast<size_t>(B));
        std::vector<int32_t> drafts(static_cast<size_t>(T_ver), 1);
        std::vector<int> max_drafts(static_cast<size_t>(B), kVer - 1);
        std::vector<GuidedDecoder> g_serial(static_cast<size_t>(B));
        std::vector<GuidedDecoder> g_par(static_cast<size_t>(B));
        std::vector<bool> use_guided(static_cast<size_t>(B), false);

        std::mt19937_64 d_rng(0x5EED1000ull + uint64_t(B));
        for (int i = 0; i < B; ++i) {
            auto& sp = sps[size_t(i)];
            sp.seed = 0x100000000ull * uint64_t(B) + uint64_t(i) * 9973ull + 17ull;
            sp.temperature = (i % 5 == 0) ? 0.0f : ((i % 3 == 0) ? 0.7f : ((i % 3 == 1) ? 1.0f : 1.25f));
            sp.top_k = (i % 4 == 0) ? 0 : ((i % 4 == 1) ? 16 : 40);
            sp.top_p = (i % 3 == 0) ? 1.0f : 0.92f;
            sp.min_p = (i % 4 == 2) ? 0.05f : 0.0f;
            if (i % 2 == 1) {
                sp.repetition_penalty = 1.12f;
                sp.presence_penalty = 0.25f;
                sp.frequency_penalty = 0.10f;
            }
            sp.want_logprobs = (i % 3 == 2) ? 1 : 0;

            int32_t prompt_toks[4] = {int32_t((i * 7 + 1) % kVocab), int32_t((i * 11 + 3) % kVocab), 10, 14};
            hists[size_t(i)].reset_with_prompt(prompt_toks, 4);
            hists[size_t(i)].add_gen(int32_t((i * 5 + 2) % kVocab));
            max_drafts[size_t(i)] = (i % 4 == 3) ? 2 : (kVer - 1);

            for (int k = 0; k < kVer; ++k) {
                // Plant one of the top candidates as draft so some drafts accept and some reject!
                const size_t row_off = size_t(i * kVer + k) * batch_sharp.row_stride;
                drafts[size_t(i * kVer + k)] =
                    (k % 2 == 0) ? batch_sharp.sp_idxs[row_off + 1] : int32_t(d_rng() % uint64_t(kVocab));
            }
            if (i % 3 == 0) {
                use_guided[size_t(i)] = true;
                g_serial[size_t(i)] = GuidedDecoder(&vocab_idx, gram);
                g_par[size_t(i)] = GuidedDecoder(&vocab_idx, gram);
            }
        }

        // --- Dense verifier: serial vs parallel (pool8) ---
        struct SlotOut {
            int n_emit = 0;
            int32_t toks[12]{};
            float lps[12]{};
            GuidedMaskStats gs{};
        };
        std::vector<SlotOut> ser_dense(static_cast<size_t>(B));
        std::vector<SlotOut> par_dense(static_cast<size_t>(B));
        {
            VerifyWorkerScratch ser_sc;
            for (int i = 0; i < B; ++i) {
                const int nr = max_drafts[size_t(i)] + 1;
                std::vector<float> buf(
                    batch_flat.dense_logits.begin() + ptrdiff_t(size_t(i * kVer) * size_t(kVocab)),
                    batch_flat.dense_logits.begin() + ptrdiff_t(size_t(i * kVer + nr) * size_t(kVocab)));
                float* lp_p = sps[size_t(i)].want_logprobs ? ser_dense[size_t(i)].lps : nullptr;
                ser_dense[size_t(i)].n_emit = verify_linear_dense_cpu(
                    buf.data(), size_t(kVocab), &drafts[size_t(i * kVer + 1)], sps[size_t(i)],
                    &hists[size_t(i)], max_drafts[size_t(i)], nullptr,
                    use_guided[size_t(i)] ? &g_serial[size_t(i)] : nullptr, &ser_dense[size_t(i)].gs,
                    ser_sc, ser_dense[size_t(i)].toks, lp_p,
                    build_guided_dist_test, greedy_guided_argmax_test);
            }
        }
        {
            std::vector<VerifyWorkerScratch> wsc(pool8.num_workers());
            std::vector<std::vector<float>> slot_bufs(static_cast<size_t>(B));
            for (int i = 0; i < B; ++i) {
                const int nr = max_drafts[size_t(i)] + 1;
                slot_bufs[size_t(i)].assign(
                    batch_flat.dense_logits.begin() + ptrdiff_t(size_t(i * kVer) * size_t(kVocab)),
                    batch_flat.dense_logits.begin() + ptrdiff_t(size_t(i * kVer + nr) * size_t(kVocab)));
            }
            pool8.parallel_for(size_t(B), [&](size_t i, size_t wid) {
                float* lp_p = sps[i].want_logprobs ? par_dense[i].lps : nullptr;
                par_dense[i].n_emit = verify_linear_dense_cpu(
                    slot_bufs[i].data(), size_t(kVocab), &drafts[i * size_t(kVer) + 1u], sps[i],
                    &hists[i], max_drafts[i], nullptr,
                    use_guided[i] ? &g_par[i] : nullptr, &par_dense[i].gs,
                    wsc[wid], par_dense[i].toks, lp_p,
                    build_guided_dist_test, greedy_guided_argmax_test);
            });
        }
        bool dense_bit_exact = true;
        for (int i = 0; i < B; ++i) {
            if (ser_dense[size_t(i)].n_emit != par_dense[size_t(i)].n_emit || ser_dense[size_t(i)].n_emit <= 0) {
                dense_bit_exact = false;
                break;
            }
            for (int k = 0; k < ser_dense[size_t(i)].n_emit; ++k) {
                if (ser_dense[size_t(i)].toks[k] != par_dense[size_t(i)].toks[k]) dense_bit_exact = false;
                if (std::memcmp(&ser_dense[size_t(i)].lps[k], &par_dense[size_t(i)].lps[k], sizeof(float)) != 0) {
                    dense_bit_exact = false;
                }
            }
            if (use_guided[size_t(i)] &&
                !(g_serial[size_t(i)].state_hash() == g_par[size_t(i)].state_hash())) {
                dense_bit_exact = false;
            }
        }
        check(dense_bit_exact,
              ("Parallel dense verify bit-exact parity (tokens + float32 logprobs + GuidedDecoder) B=" +
               std::to_string(B)).c_str());

        // --- Sparse verifier: serial vs parallel (pool4) including mixed sparse hits & misses ---
        std::vector<SlotOut> ser_sp(static_cast<size_t>(B));
        std::vector<SlotOut> par_sp(static_cast<size_t>(B));
        std::vector<GuidedDecoder> gs_s(static_cast<size_t>(B));
        std::vector<GuidedDecoder> gs_p(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            if (use_guided[size_t(i)]) {
                gs_s[size_t(i)] = GuidedDecoder(&vocab_idx, gram);
                gs_p[size_t(i)] = GuidedDecoder(&vocab_idx, gram);
            }
        }
        {
            VerifyWorkerScratch ser_sc;
            for (int i = 0; i < B; ++i) {
                auto sp_i = sps[size_t(i)];
                sp_i.temperature = (i % 2 == 0) ? 1.0f : 0.8f;
                sp_i.want_logprobs = 0;
                const auto& src = (i % 4 == 0) ? batch_flat : batch_sharp;
                ser_sp[size_t(i)].n_emit = verify_linear_sparse_cpu(
                    src.sp_vals.data() + size_t(i * kVer) * src.row_stride,
                    src.sp_idxs.data() + size_t(i * kVer) * src.row_stride,
                    src.row_stride, src.n_parts, src.k_part, kVocab,
                    &drafts[size_t(i * kVer + 1)], sp_i, &hists[size_t(i)],
                    max_drafts[size_t(i)], nullptr,
                    use_guided[size_t(i)] ? &gs_s[size_t(i)] : nullptr, &ser_sp[size_t(i)].gs,
                    ser_sc, ser_sp[size_t(i)].toks);
            }
        }
        {
            std::vector<VerifyWorkerScratch> wsc(pool4.num_workers());
            pool4.parallel_for(size_t(B), [&](size_t i, size_t wid) {
                auto sp_i = sps[i];
                sp_i.temperature = (i % 2 == 0) ? 1.0f : 0.8f;
                sp_i.want_logprobs = 0;
                const auto& src = (i % 4 == 0) ? batch_flat : batch_sharp;
                par_sp[i].n_emit = verify_linear_sparse_cpu(
                    src.sp_vals.data() + i * size_t(kVer) * src.row_stride,
                    src.sp_idxs.data() + i * size_t(kVer) * src.row_stride,
                    src.row_stride, src.n_parts, src.k_part, kVocab,
                    &drafts[i * size_t(kVer) + 1u], sp_i, &hists[i],
                    max_drafts[i], nullptr,
                    use_guided[i] ? &gs_p[i] : nullptr, &par_sp[i].gs,
                    wsc[wid], par_sp[i].toks);
            });
        }
        bool sparse_bit_exact = true;
        for (int i = 0; i < B; ++i) {
            if (ser_sp[size_t(i)].n_emit != par_sp[size_t(i)].n_emit) sparse_bit_exact = false;
            for (int k = 0; k < ser_sp[size_t(i)].n_emit; ++k) {
                if (ser_sp[size_t(i)].toks[k] != par_sp[size_t(i)].toks[k]) sparse_bit_exact = false;
            }
            if (use_guided[size_t(i)] &&
                !(gs_s[size_t(i)].state_hash() == gs_p[size_t(i)].state_hash())) {
                sparse_bit_exact = false;
            }
        }
        check(sparse_bit_exact,
              ("Parallel sparse verify bit-exact parity (hits, misses & GuidedDecoder) B=" +
               std::to_string(B)).c_str());
    }

    // 4b. Persistent thread pool TSan stress (200 steps x B=16 + concurrent /health reader)
    //     Also verifies ZERO per-step thread creation (distinct thread IDs <= pool8.num_workers()).
    {
        constexpr int kSteps = 200;
        constexpr int B = 16;
        const auto batch = make_synthetic_batch(B * kVer, kVocab, kParts, kPerPart, 0xCAFEBABEull, true);
        std::vector<int32_t> drafts(size_t(B * kVer), 1);
        for (int i = 0; i < B * kVer; ++i) {
            drafts[size_t(i)] = batch.sp_idxs[size_t(i) * batch.row_stride + 1];
        }
        std::vector<SamplingParams> sps(B);
        for (int i = 0; i < B; ++i) {
            sps[size_t(i)].temperature = 1.0f;
            sps[size_t(i)].top_p = 0.95f;
        }
        std::vector<VerifyWorkerScratch> wsc(pool8.num_workers());
        std::mutex tid_mu;
        std::set<std::thread::id> seen_tids;

        DpSkewCounters telem;
        std::atomic<bool> stop_reader{false};
        std::thread health_reader([&]() {
            uint64_t sink = 0;
            while (!stop_reader.load(std::memory_order_acquire)) {
                sink += telem.sparse_verify_attempts.load(std::memory_order_relaxed);
                sink += telem.sparse_verify_hits.load(std::memory_order_relaxed);
                sink += telem.sparse_verify_fallbacks.load(std::memory_order_relaxed);
                sink += telem.tp4_gather_rows_actual.load(std::memory_order_relaxed);
                sink += telem.tp4_gather_rows_full_batch.load(std::memory_order_relaxed);
                sink += telem.smart_dyn_k_regime.load(std::memory_order_relaxed);
            }
            (void)sink;
        });

        uint64_t exp_attempts = 0, exp_hits = 0, exp_fbs = 0;
        uint64_t exp_g_calls = 0, exp_g_act = 0, exp_g_full = 0;
        for (int st = 0; st < kSteps; ++st) {
            int emits[B]{};
            int32_t out_toks[B][12]{};
            pool8.parallel_for(size_t(B), [&](size_t i, size_t wid) {
                if (st < 10) {
                    std::lock_guard<std::mutex> lk(tid_mu);
                    seen_tids.insert(std::this_thread::get_id());
                }
                SamplingParams sp = sps[i];
                sp.seed = uint64_t(st) * 1009ull + uint64_t(i) * 31ull + 7ull;
                emits[i] = verify_linear_sparse_cpu(
                    batch.sp_vals.data() + i * size_t(kVer) * batch.row_stride,
                    batch.sp_idxs.data() + i * size_t(kVer) * batch.row_stride,
                    batch.row_stride, batch.n_parts, batch.k_part, kVocab,
                    &drafts[i * size_t(kVer) + 1u], sp, static_cast<const SamplingPenaltyHistory*>(nullptr),
                    kVer - 1, nullptr, static_cast<std::nullptr_t*>(nullptr),
                    static_cast<std::nullptr_t*>(nullptr), wsc[wid], out_toks[i]);
            });
            uint64_t mask[4] = {};
            uint64_t sh = 0, sf = 0;
            for (int i = 0; i < B; ++i) {
                if (emits[i] > 0) ++sh;
                else {
                    ++sf;
                    (void)Tp4GatherMask256::set_range(mask, i * kVer, kVer, B * kVer);
                }
            }
            const auto plan = plan_tp4_gather_spans(mask, B * kVer);
            const uint64_t gc = uint64_t(plan.n_spans);
            const uint64_t ga = uint64_t(plan.total_rows_gathered);
            const uint64_t gf = (plan.n_spans > 0) ? uint64_t(B * kVer) : 0ull;
            telem.record_sparse_verify(B, sh, sf, gc, ga, gf);
            telem.smart_dyn_k_regime.store(uint8_t(st & 1), std::memory_order_relaxed);
            exp_attempts += B;
            exp_hits += sh;
            exp_fbs += sf;
            exp_g_calls += gc;
            exp_g_act += ga;
            exp_g_full += gf;
        }
        stop_reader.store(true, std::memory_order_release);
        health_reader.join();

        check(seen_tids.size() <= pool8.num_workers() && !seen_tids.empty(),
              "Persistent pool: reuses fixed worker threads across 200 steps (0 per-step std::thread churn)");
        check(telem.sparse_verify_attempts.load() == exp_attempts &&
                  telem.sparse_verify_hits.load() == exp_hits &&
                  telem.sparse_verify_fallbacks.load() == exp_fbs &&
                  telem.sparse_verify_hits.load() + telem.sparse_verify_fallbacks.load() == exp_attempts &&
                  telem.tp4_gather_calls.load() == exp_g_calls &&
                  telem.tp4_gather_rows_actual.load() == exp_g_act &&
                  telem.tp4_gather_rows_full_batch.load() == exp_g_full,
              "Telemetry counters: exact horizontal balance (attempts == hits + fallbacks) under TSan stress");
    }
}

// ---------------------------------------------------------------------------
// Test 5: RPC batch-stochastic glue, has_pre_draft masking,
// 4-rank TP4 seed lockstep, real dsv41_unpack_markov_top192_q_dist_bytes ->
// verify_linear_sparse_cpu / verify_linear_dense_cpu acceptance leap & empty q_dist safety.
// ---------------------------------------------------------------------------
void test_issue10_rpc_glue_and_q_dist_integration() {
    using namespace g2m;

    // 5a. Pure T=0 batch -> any_stochastic(B) == false (100% zero-overhead greedy fast path)
    {
        constexpr int B = 16;
        Dsv41BatchStochSlotParams slots[B]{};
        for (int i = 0; i < B; ++i) {
            slots[i] = dsv41_make_rpc_batch_stoch_slot(
                /*slot_active=*/true, /*is_prefill=*/false, /*has_pre_draft=*/false,
                /*temperature=*/0.0f, /*top_k=*/0, /*top_p=*/0.95f,
                /*sp_seed=*/1000ull + uint64_t(i), /*in_pos=*/4096 + i);
            check(slots[i].greedy && !slots[i].is_stochastic(),
                  "Issue #10 RPC glue: T=0 slot forced greedy");
        }
        const Dsv41BatchStochDraftConfig cfg{slots, B};
        check(!cfg.any_stochastic(B),
              "Issue #10 RPC glue: pure T=0 batch has any_stochastic(B) == false (zero-overhead fast path)");
    }

    // 5b. Mixed T=0 / T>0 / has_pre_draft / is_prefill / inactive batch + sb=32 F2 slice indexing
    {
        constexpr int B = 16;
        constexpr int sb = 32;
        SpecDecodeSlotDesc arena_slots[64]{};
        uint64_t active_mask = 0ull;
        for (int i = 0; i < B; ++i) {
            const int s = sb + i;
            auto& d = arena_slots[s];
            const bool act = (i != 15);
            if (act) active_mask |= (1ull << uint32_t(s));
            d.active = act ? 1 : 0;
            d.is_prefill = (i == 0) ? 1 : 0;
            d.has_pre_draft = (i == 3 || i == 7) ? 1 : 0;
            d.in_pos = 8192 + i * 17;
            d.sp.temperature = (i % 2 == 1) ? 1.0f : 0.0f;
            d.sp.top_k = (i == 5) ? 40 : 0;
            d.sp.top_p = 0.95f;
            d.sp.seed = 0x10330000ull + uint64_t(s) * 131ull;
        }

        // Simulate 4 TP ranks reading identical shared-memory arena_slots -> bit-exact params & seeds!
        float packed_ranks[4][B][64]{};
        Dsv41BatchStochSlotParams rank0_slots[B]{};
        for (int r = 0; r < 4; ++r) {
            Dsv41BatchStochSlotParams r_slots[B]{};
            for (int i = 0; i < B; ++i) {
                const int s = sb + i;
                const bool act_s = ((active_mask >> uint32_t(s)) & 1ull) != 0ull;
                const auto& d = arena_slots[s];
                r_slots[i] = dsv41_make_rpc_batch_stoch_slot(
                    act_s, d.is_prefill != 0, d.has_pre_draft != 0,
                    d.sp.temperature, d.sp.top_k, d.sp.top_p, d.sp.seed, d.in_pos);
                dsv41_pack_batch_stoch_params_row(packed_ranks[r][i], r_slots[i]);
                if (r == 0) rank0_slots[i] = r_slots[i];
            }
        }
        bool tp4_bit_identical = true;
        for (int r = 1; r < 4; ++r) {
            if (std::memcmp(packed_ranks[0], packed_ranks[r], sizeof(packed_ranks[0])) != 0) {
                tp4_bit_identical = false;
            }
        }
        check(tp4_bit_identical,
              "Issue #10 TP4 lockstep: all 4 TP ranks build bit-identical stochastic draft params & seeds");

        const Dsv41BatchStochDraftConfig cfg{rank0_slots, B};
        check(cfg.any_stochastic(B),
              "Issue #10 RPC glue: mixed T=0/T>0 batch activates stochastic drafting");
        // Slot 0: prefill -> greedy; Slot 1,5,9,11,13: active stoch; Slot 3,7: has_pre_draft -> greedy;
        // Slot 2,4,6,8,10,12,14: T=0 -> greedy; Slot 15: inactive -> greedy!
        bool mask_ok = true;
        for (int i = 0; i < B; ++i) {
            const bool expect_stoch = (i == 1 || i == 5 || i == 9 || i == 11 || i == 13);
            if (cfg.slot_is_stochastic(i) != expect_stoch) mask_ok = false;
            if (expect_stoch) {
                const int s = sb + i;
                const uint64_t exp_seed =
                    arena_slots[s].sp.seed ^ (uint64_t(arena_slots[s].in_pos) * 0x9e3779b97f4a7c15ull);
                if (rank0_slots[i].seed != exp_seed) mask_ok = false;
            }
        }
        check(mask_ok,
              "Issue #10 RPC glue: mixed batch masks prefill/has_pre_draft/T=0/inactive slots & computes exact seeds");

        // Advancing in_pos produces fresh per-step RNG seed even when sp.seed is constant
        check(dsv41_batch_stoch_slot_seed(42ull, 100) != dsv41_batch_stoch_slot_seed(42ull, 101),
              "Issue #10 TP4 lockstep: distinct in_pos yields distinct per-step draft seeds");

        // Verify dsv41_select_slot_q_dists defensively masks has_pre_draft even if dr has entries at i!
        Dsv41DraftResult dr;
        dr.batch_q_dists.resize(size_t(B) * 5u);
        dr.batch_slot_is_stoch.assign(size_t(B), 0u);
        for (int i : {1, 3, 5, 7, 9}) {
            dr.batch_slot_is_stoch[size_t(i)] = 1u;  // intentionally mark pre_draft slots 3 & 7 too
            dr.batch_q_dists[size_t(i) * 5u].entries = {{10, 1.0f}};
        }
        check(dsv41_select_slot_q_dists(arena_slots[sb + 3].has_pre_draft != 0, dr, 3) == nullptr &&
                  dsv41_select_slot_q_dists(arena_slots[sb + 7].has_pre_draft != 0, dr, 7) == nullptr &&
                  dsv41_select_slot_q_dists(arena_slots[sb + 1].has_pre_draft != 0, dr, 1) ==
                      &dr.batch_q_dists[1u * 5u] &&
                  dsv41_select_slot_q_dists(arena_slots[sb + 2].has_pre_draft != 0, dr, 2) == nullptr,
              "Issue #10 RPC glue: dsv41_select_slot_q_dists masks has_pre_draft & greedy slots to nullptr");
    }

    // 5c. Real dsv41_unpack_markov_top192_q_dist_bytes -> verify_linear_sparse_cpu & verify_linear_dense_cpu
    //     Proves acceptance leap (Dirac ~36% -> matched q_dist >=88%), sparse==dense bit-exactness,
    //     AND empty-table Dirac degradation (accept_p == p_dk, NOT biased 1.0!).
    {
        constexpr int kVocab = 256;
        constexpr int kParts = 4;
        constexpr int kPerPart = 8;
        constexpr size_t kRowStride = size_t(kParts) * 64u;
        constexpr int kKVer = 6;

        // Build a 6-row target distribution where each row has 5 clear modes summing to ~1.0:
        // p = [0.36, 0.24, 0.18, 0.14, 0.08] on token IDs {10, 75, 140, 205, 15} (spread across all 4 parts),
        // and all other 251 tokens at logit -35.0 (tail_rel ~ exp(-35) << 1e-3 -> 100% sparse hit!).
        const int32_t mode_ids[5] = {10, 75, 140, 205, 15};
        const double p_true[5] = {0.36, 0.24, 0.18, 0.14, 0.08};
        const double q_prop[5] = {0.34, 0.26, 0.17, 0.15, 0.08};  // TV overlap sum min(p,q) = 0.97!
        std::vector<float> dense_rows(size_t(kKVer) * size_t(kVocab), -35.0f);
        std::vector<float> sp_vals(size_t(kKVer) * kRowStride, -1e9f);
        std::vector<int32_t> sp_idxs(size_t(kKVer) * kRowStride, -1);

        const int part_w = kVocab / kParts;
        for (int r = 0; r < kKVer; ++r) {
            float* row = dense_rows.data() + size_t(r) * size_t(kVocab);
            for (int m = 0; m < 5; ++m) {
                row[mode_ids[m]] = float(std::log(p_true[m]));
            }
            for (int p = 0; p < kParts; ++p) {
                std::vector<std::pair<float, int32_t>> items;
                for (int v = p * part_w; v < (p + 1) * part_w; ++v) items.emplace_back(row[v], v);
                std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
                float* pv = sp_vals.data() + size_t(r) * kRowStride + size_t(p) * 64u;
                int32_t* pi = sp_idxs.data() + size_t(r) * kRowStride + size_t(p) * 64u;
                for (int c = 1; c <= kPerPart; ++c) {
                    pv[c] = items[size_t(c - 1)].first;
                    pi[c] = items[size_t(c - 1)].second;
                }
            }
        }

        // Pack q_prop into a real HPU PDMA byte buffer [cand_prob(192*5*4), cand_id(192*5*4)]
        // intentionally unsorted in token-ID order + slightly unnormalized (x1.02) + -1/0.0 sentinels,
        // then unpack via PRODUCTION dsv41_unpack_markov_top192_q_dist_bytes!
        constexpr size_t kHalfBytes = size_t(kDsv41BatchStochSlotBytes);
        std::vector<uint8_t> pdma_raw(2u * kHalfBytes, 0u);
        for (int step = 0; step < 5; ++step) {
            float p192[kDsv41BatchStochTopK]{};
            int32_t i192[kDsv41BatchStochTopK];
            std::fill_n(i192, kDsv41BatchStochTopK, -1);
            // Reverse order to exercise sort + renorm in dsv41_unpack_markov_top192_q_dist_bytes
            for (int m = 0; m < 5; ++m) {
                p192[m] = float(q_prop[4 - m] * 1.02);
                i192[m] = mode_ids[4 - m];
            }
            const size_t off = size_t(step) * size_t(kDsv41BatchStochTopK) * sizeof(float);
            std::memcpy(pdma_raw.data() + off, p192, sizeof(p192));
            std::memcpy(pdma_raw.data() + kHalfBytes + off, i192, sizeof(i192));
        }

        Dsv41DraftResult dr;
        dr.batch_q_dists.resize(5u);
        dr.batch_slot_is_stoch.assign(1u, 1u);
        for (int step = 0; step < 5; ++step) {
            const size_t off = size_t(step) * size_t(kDsv41BatchStochTopK) * sizeof(float);
            dsv41_unpack_markov_top192_q_dist_bytes(
                pdma_raw.data() + off, pdma_raw.data() + kHalfBytes + off, dr.batch_q_dists[size_t(step)]);
        }
        const DraftSparseDist* slot_q = dsv41_select_slot_q_dists(/*has_pre_draft=*/false, dr, 0);
        check(slot_q != nullptr && slot_q[0].entries.size() == 5u &&
                  std::fabs(slot_q[0].prob(10) - q_prop[0]) < 1e-5,
              "Issue #10 unpacker: real dsv41_unpack_markov_top192_q_dist_bytes yields exact normalized q_dist");

        // Run 2,000 single-draft trials comparing Dirac greedy (nullptr) vs real unpacked slot_q
        // through BOTH verify_linear_sparse_cpu AND verify_linear_dense_cpu!
        constexpr int kTrials = 2000;
        std::mt19937_64 draw_rng(0x1033F001ull);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        VerifyWorkerScratch sc_sp, sc_dn;
        int acc_greedy_sp = 0, acc_stoch_sp = 0, acc_stoch_dn = 0;
        bool sp_dn_exact = true;
        int32_t greedy_draft5[5] = {mode_ids[0], mode_ids[0], mode_ids[0], mode_ids[0], mode_ids[0]};

        for (int tr = 0; tr < kTrials; ++tr) {
            sp.seed = 0x77770000ull + uint64_t(tr) * 19ull;
            int32_t stoch_draft5[5]{};
            for (int k = 0; k < 5; ++k) {
                double u = u01(draw_rng);
                int32_t pick = mode_ids[4];
                for (int m = 0; m < 5; ++m) {
                    u -= q_prop[m];
                    if (u <= 0.0) { pick = mode_ids[m]; break; }
                }
                stoch_draft5[k] = pick;
            }

            int32_t out_g[12]{}, out_s_sp[12]{}, out_s_dn[12]{};
            const int ng = verify_linear_sparse_cpu(
                sp_vals.data(), sp_idxs.data(), kRowStride, kParts, kPerPart, kVocab,
                greedy_draft5, sp, static_cast<const SamplingPenaltyHistory*>(nullptr),
                /*max_draft=*/1, /*q_dists=*/nullptr, static_cast<std::nullptr_t*>(nullptr),
                static_cast<std::nullptr_t*>(nullptr), sc_sp, out_g);
            const int ns_sp = verify_linear_sparse_cpu(
                sp_vals.data(), sp_idxs.data(), kRowStride, kParts, kPerPart, kVocab,
                stoch_draft5, sp, static_cast<const SamplingPenaltyHistory*>(nullptr),
                /*max_draft=*/1, slot_q, static_cast<std::nullptr_t*>(nullptr),
                static_cast<std::nullptr_t*>(nullptr), sc_sp, out_s_sp);
            std::vector<float> dense_copy(dense_rows.begin(), dense_rows.begin() + 2 * kVocab);
            const int ns_dn = verify_linear_dense_cpu(
                dense_copy.data(), size_t(kVocab), stoch_draft5, sp,
                static_cast<const SamplingPenaltyHistory*>(nullptr),
                /*max_draft=*/1, slot_q, static_cast<GuidedDecoder*>(nullptr),
                static_cast<GuidedMaskStats*>(nullptr), sc_dn, out_s_dn, nullptr,
                build_guided_dist_test, greedy_guided_argmax_test);

            if (ng == 2) ++acc_greedy_sp;
            if (ns_sp == 2) ++acc_stoch_sp;
            if (ns_dn == 2) ++acc_stoch_dn;
            if (ns_sp != ns_dn || ns_sp <= 0 ||
                std::memcmp(out_s_sp, out_s_dn, size_t(ns_sp) * sizeof(int32_t)) != 0) {
                sp_dn_exact = false;
            }
        }
        const double rate_greedy = double(acc_greedy_sp) / double(kTrials);
        const double rate_stoch_sp = double(acc_stoch_sp) / double(kTrials);
        const double rate_stoch_dn = double(acc_stoch_dn) / double(kTrials);
        check(rate_greedy > 0.30 && rate_greedy < 0.42 &&
                  rate_stoch_sp > 0.90 && rate_stoch_dn > 0.90 &&
                  rate_stoch_sp - rate_greedy > 0.50,
              "Issue #10 E2E acceptance leap: unpacked q_dists boosts sparse & dense acceptance (~36% -> >=90%)");
        check(sp_dn_exact,
              "Issue #10 E2E parity: verify_linear_sparse_cpu & verify_linear_dense_cpu bit-exact with real q_dists");

        // Empty DraftSparseDist safety (e.g., all-sentinel bytes unpacked -> entries.empty()):
        // MUST degrade safely to Dirac (accept_p == p_true[4] == 0.08, NOT biased 1.0!) on sparse & dense!
        std::vector<uint8_t> empty_prob_bytes(size_t(kDsv41BatchStochTopK) * sizeof(float), 0u);
        std::vector<int32_t> empty_ids(size_t(kDsv41BatchStochTopK), -1);
        std::vector<uint8_t> empty_id_bytes(size_t(kDsv41BatchStochTopK) * sizeof(int32_t));
        std::memcpy(empty_id_bytes.data(), empty_ids.data(), empty_id_bytes.size());
        DraftSparseDist empty_q5[5]{};
        for (int k = 0; k < 5; ++k) {
            dsv41_unpack_markov_top192_q_dist_bytes(
                empty_prob_bytes.data(), empty_id_bytes.data(), empty_q5[k]);
            check(empty_q5[k].entries.empty(),
                  "Issue #10 empty q_dist: all-sentinel unpack produces empty DraftSparseDist");
        }
        int32_t low_prob_draft5[5] = {mode_ids[4], mode_ids[4], mode_ids[4], mode_ids[4], mode_ids[4]};
        int acc_empty_sp = 0, acc_empty_dn = 0;
        for (int tr = 0; tr < kTrials; ++tr) {
            sp.seed = 0x99990000ull + uint64_t(tr) * 23ull;
            int32_t out_sp[12]{}, out_dn[12]{};
            const int n_sp = verify_linear_sparse_cpu(
                sp_vals.data(), sp_idxs.data(), kRowStride, kParts, kPerPart, kVocab,
                low_prob_draft5, sp, static_cast<const SamplingPenaltyHistory*>(nullptr),
                /*max_draft=*/1, empty_q5, static_cast<std::nullptr_t*>(nullptr),
                static_cast<std::nullptr_t*>(nullptr), sc_sp, out_sp);
            std::vector<float> dense_copy(dense_rows.begin(), dense_rows.begin() + 2 * kVocab);
            const int n_dn = verify_linear_dense_cpu(
                dense_copy.data(), size_t(kVocab), low_prob_draft5, sp,
                static_cast<const SamplingPenaltyHistory*>(nullptr),
                /*max_draft=*/1, empty_q5, static_cast<GuidedDecoder*>(nullptr),
                static_cast<GuidedMaskStats*>(nullptr), sc_dn, out_dn, nullptr,
                build_guided_dist_test, greedy_guided_argmax_test);
            if (n_sp == 2) ++acc_empty_sp;
            if (n_dn == 2) ++acc_empty_dn;
        }
        const double r_emp_sp = double(acc_empty_sp) / double(kTrials);
        const double r_emp_dn = double(acc_empty_dn) / double(kTrials);
        check(r_emp_sp > 0.04 && r_emp_sp < 0.13 && r_emp_dn > 0.04 && r_emp_dn < 0.13 &&
                  acc_empty_sp == acc_empty_dn,
              "Issue #10 empty q_dist safety: degrades cleanly to Dirac (p=0.08, NOT biased 1.0) in sparse & dense");

        // Also check leviathan_verify_tree2_root empty-table Dirac degradation directly
        std::vector<std::pair<float, int32_t>> p_list;
        for (int m = 0; m < 5; ++m) p_list.emplace_back(float(p_true[m]), mode_ids[m]);
        std::mt19937_64 t2_rng(0x515151ull);
        int t2_acc_a = 0;
        for (int tr = 0; tr < kTrials; ++tr) {
            int32_t out_tok = -1;
            if (leviathan_verify_tree2_root(p_list, 1.0, p_list.size(),
                                            mode_ids[4], mode_ids[0], &empty_q5[0], t2_rng, out_tok) == 0) {
                ++t2_acc_a;
            }
        }
        const double r_t2 = double(t2_acc_a) / double(kTrials);
        check(r_t2 > 0.04 && r_t2 < 0.13,
              "Issue #10 empty q_dist safety: leviathan_verify_tree2_root degrades cleanly to Dirac (p=0.08)");
    }
}

// ---------------------------------------------------------------------------
// Prove-RED mode: deliberately reproduce every Issue #10 fault class
// and assert each guard / invariant catches RED cleanly!
// ---------------------------------------------------------------------------
int run_prove_red() {
    using namespace g2m;
    int caught = 0;
    constexpr int kExpectedFaults = 8;

    // RED-1: Legacy single-table SmartDynK cross-temperature pollution locks T=0 at K=3!
    //        Reproduce by feeding slow T=1 K=6 timings into regime 0 (simulating un-isolated table)
    //        and checking that greedy TPS(K=6) drops below TPS(K=3), trapping pure T=0 at K=3!
    {
        SmartDynKController legacy_sim;
        legacy_sim.configure(DynKTopology::TrackC_4c, DynKMode::Auto);
        constexpr int B = 16;
        constexpr int kCtx = 16384;
        const double p6 = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, B, 6, kCtx);
        const double p3 = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, B, 3, kCtx);
        // Inject T=1 slow K=6 into regime 0 (what legacy shared table did!)
        for (int s = 0; s < 10; ++s) {
            legacy_sim.observe_step_timing(B, 6, false, kCtx, p6 * 1.45, 0u, false, /*is_stoch=*/false);
            legacy_sim.observe_step_timing(B, 3, false, kCtx, p3 * 0.85, 0u, false, /*is_stoch=*/false);
        }
        DynKSlotTracker tr[B];
        DynKSlotView views[B];
        for (int i = 0; i < B; ++i) {
            for (int j = 0; j < 10; ++j) tr[i].observe_spec_step(5, 5, true, 0.82f, 0.82f, false);
            views[i] = DynKSlotView{&tr[i], uint64_t(1 + i), kCtx, false, false, 0, false, false};
        }
        DynKDecision d{};
        for (int s = 0; s < 5; ++s) {
            d = legacy_sim.select(B, views, B, false, false, false, 40ull << 20);
        }
        if (d.k_ver == 3) {
            ++caught;
            std::printf("[PROVE-RED 1/8 CAUGHT] Legacy shared EMA table trapped pure T=0 at K=3 (Issue #10 repro)\n");
        } else {
            std::fprintf(stderr, "[PROVE-RED 1/8 MISSED] Expected K=3 trap, got K=%d\n", d.k_ver);
        }
    }

    // RED-2: Legacy max_ctx=520K for mixed 1x520K + 15x4K falsely crushes K=6 -> K=3!
    {
        constexpr int B = 16;
        constexpr int kLong = 520000;
        const double legacy_k3 = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, B, 3, kLong);
        const double legacy_k6 = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, B, 6, kLong);
        // At p_hat = 0.74, E(3) = 2.2876, E(6) = 3.2121 -> E(6)/E(3) = 1.4041
        // Legacy K6/K3 = 1.3956 -> TPS(6)/TPS(3) = 1.0061 -> within 1% ITL tie-break -> crushes to K=3!
        const double e3 = 1.0 + 0.74 + 0.74 * 0.74;
        const double e6 = e3 + std::pow(0.74, 3) + std::pow(0.74, 4) + std::pow(0.74, 5);
        const double tps3_legacy = e3 / (legacy_k3 * 1e-3);
        const double tps6_legacy = e6 / (legacy_k6 * 1e-3);
        const bool legacy_picks_k3 = (tps3_legacy >= tps6_legacy * (1.0 - SmartDynKController::kItlTieMargin));
        if (legacy_picks_k3) {
            ++caught;
            std::printf("[PROVE-RED 2/8 CAUGHT] Legacy max_ctx=520K falsely picked K=3 for 1x520K+15x4K (tps6=%.1f vs tps3=%.1f)\n",
                        tps6_legacy, tps3_legacy);
        } else {
            std::fprintf(stderr, "[PROVE-RED 2/8 MISSED] Legacy max_ctx did not crush to K=3\n");
        }
    }

    // RED-3: TP4 gather planner rejects out-of-bounds bit (>= T_ver) fail-closed!
    {
        uint64_t bad_mask[4] = {};
        bad_mask[1] |= (1ull << (100 - 64));  // bit 100 >= T_ver=96
        const auto plan = plan_tp4_gather_spans(bad_mask, 96);
        if (!plan.valid) {
            ++caught;
            std::printf("[PROVE-RED 3/8 CAUGHT] plan_tp4_gather_spans rejected OOB bit 100 >= T_ver=96\n");
        } else {
            std::fprintf(stderr, "[PROVE-RED 3/8 MISSED] OOB bit 100 was accepted!\n");
        }
    }

    // RED-4: TP4 4-rank collective divergence (leader sees 1 span, followers see 0 spans -> deadlock!) caught!
    {
        uint64_t m_leader[4] = {};
        uint64_t m_follower[4] = {};
        (void)Tp4GatherMask256::set_range(m_leader, 12, 6, 96);
        Tp4GatherPlan rank_plans[4] = {
            plan_tp4_gather_spans(m_leader, 96),
            plan_tp4_gather_spans(m_follower, 96),
            plan_tp4_gather_spans(m_follower, 96),
            plan_tp4_gather_spans(m_follower, 96),
        };
        if (!validate_tp4_gather_symmetry(rank_plans, 4)) {
            ++caught;
            std::printf("[PROVE-RED 4/8 CAUGHT] validate_tp4_gather_symmetry detected TP4 collective mismatch (deadlock guard)\n");
        } else {
            std::fprintf(stderr, "[PROVE-RED 4/8 MISSED] Asymmetric TP4 plans were accepted!\n");
        }
    }

    // RED-5: Sparse verifier refuses tail miss / missing draft (never silently accepts approximate dist!)
    //        and preserves GuidedDecoder state unmodified on return -1!
    {
        const auto vocab_idx = make_test_guided_vocab();
        GuidedRequestSpec gspec;
        gspec.mode = GuidedRequestSpec::Mode::JsonSchema;
        gspec.enable_thinking = false;
        gspec.schema_json = nlohmann::ordered_json::parse(
            R"({"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]})");
        CompiledGuidedGrammar gram;
        std::string gerr;
        (void)CompiledGuidedGrammar::compile(gspec, vocab_idx, gram, gerr);
        GuidedDecoder gd(&vocab_idx, gram);
        const auto hash_before = gd.state_hash();

        // Flat tail -> worst_part_min close to raw_max -> tail_rel >> 1e-3 -> MUST return -1!
        const auto flat = make_synthetic_batch(6, int(vocab_idx.vocab_size()), 4, 8, 0xBAD0001ull, false);
        int32_t draft5[5] = {1, 3, 7, 4, 12};
        SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_p = 1.0f;
        sp.seed = 42u;
        VerifyWorkerScratch sc;
        int32_t out_toks[12]{};
        const int rc = verify_linear_sparse_cpu(
            flat.sp_vals.data(), flat.sp_idxs.data(), flat.row_stride, flat.n_parts, flat.k_part,
            int32_t(vocab_idx.vocab_size()), draft5, sp,
            static_cast<const SamplingPenaltyHistory*>(nullptr), 5, nullptr, &gd,
            static_cast<GuidedMaskStats*>(nullptr), sc, out_toks);
        if (rc == -1 && gd.state_hash() == hash_before) {
            ++caught;
            std::printf("[PROVE-RED 5/8 CAUGHT] verify_linear_sparse_cpu rejected flat tail (rc=-1) & preserved GuidedDecoder state\n");
        } else {
            std::fprintf(stderr, "[PROVE-RED 5/8 MISSED] rc=%d (expected -1 with unchanged guided state)\n", rc);
        }
    }

    // RED-6: Seed perturbation causes deterministic divergence (proving bit-exact comparator is sensitive!)
    {
        const auto batch = make_synthetic_batch(6, 256, 4, 8, 0x99887766ull, false);
        int32_t draft5[5] = {1, 2, 3, 4, 5};
        SamplingParams sp_a, sp_b;
        sp_a.temperature = sp_b.temperature = 1.0f;
        sp_a.top_p = sp_b.top_p = 0.95f;
        sp_a.seed = 123456789ull;
        sp_b.seed = 123456790ull;  // 1-bit seed perturbation
        VerifyWorkerScratch sc;
        int32_t out_a[12]{}, out_b[12]{};
        bool diverged = false;
        for (int trial = 0; trial < 16 && !diverged; ++trial) {
            sp_a.seed = 1000ull + uint64_t(trial) * 2ull;
            sp_b.seed = sp_a.seed + 1ull;
            std::vector<float> buf_a = batch.dense_logits;
            std::vector<float> buf_b = batch.dense_logits;
            const int na = verify_linear_dense_cpu(
                buf_a.data(), 256u, draft5, sp_a, static_cast<const SamplingPenaltyHistory*>(nullptr), 5,
                nullptr, static_cast<GuidedDecoder*>(nullptr), static_cast<GuidedMaskStats*>(nullptr),
                sc, out_a, nullptr, build_guided_dist_test, greedy_guided_argmax_test);
            const int nb = verify_linear_dense_cpu(
                buf_b.data(), 256u, draft5, sp_b, static_cast<const SamplingPenaltyHistory*>(nullptr), 5,
                nullptr, static_cast<GuidedDecoder*>(nullptr), static_cast<GuidedMaskStats*>(nullptr),
                sc, out_b, nullptr, build_guided_dist_test, greedy_guided_argmax_test);
            if (na != nb || std::memcmp(out_a, out_b, size_t(na) * sizeof(int32_t)) != 0) diverged = true;
        }
        if (diverged) {
            ++caught;
            std::printf("[PROVE-RED 6/8 CAUGHT] Deterministic verifier sensitivity confirmed on 1-bit seed flip\n");
        } else {
            std::fprintf(stderr, "[PROVE-RED 6/8 MISSED] Verifier output did not respond to seed perturbation\n");
        }
    }

    // RED-7: Empty DraftSparseDist without Dirac fallback would compute q_dk=0 -> accept_p=1.0
    //              (100% biased acceptance of a p=0.08 token!). Verify fixed leviathan_verify_step
    //              catches & cures this by degrading empty q_dist to exact Dirac (accept ~8%, != 100%).
    {
        std::vector<std::pair<float, int32_t>> p_list = {{0.92f, 10}, {0.08f, 15}};
        const DraftSparseDist empty_q{};
        // Simulate legacy broken formula without empty-table guard:
        const double legacy_q_dk = empty_q.prob(15);  // 0.0
        const double legacy_accept_p = (legacy_q_dk > 0.0) ? std::min(1.0, 0.08 / legacy_q_dk) : 1.0;
        std::mt19937_64 rng(0x10337777ull);
        int fixed_acc = 0;
        for (int tr = 0; tr < 1000; ++tr) {
            int32_t out_tok = -1;
            if (leviathan_verify_step(p_list, 1.0, p_list.size(), 15, &empty_q, rng, out_tok)) ++fixed_acc;
        }
        const double fixed_rate = double(fixed_acc) / 1000.0;
        if (legacy_accept_p == 1.0 && fixed_rate > 0.04 && fixed_rate < 0.14) {
            ++caught;
            std::printf("[PROVE-RED 7/8 CAUGHT] Empty q_dist legacy accept_p=%.2f vs fixed Dirac rate=%.3f\n",
                        legacy_accept_p, fixed_rate);
        } else {
            std::fprintf(stderr, "[PROVE-RED 7/8 MISSED] legacy=%.2f fixed=%.3f\n", legacy_accept_p, fixed_rate);
        }
    }

    // RED-8: Unmasked has_pre_draft leaks non-null q_dists into Prompt Lookup slot AND
    //              rank-dependent seed perturbation breaks 4-rank TP4 param-row lockstep!
    {
        Dsv41DraftResult dr;
        dr.batch_q_dists.resize(10u);
        dr.batch_slot_is_stoch = {1u, 1u};
        dr.batch_q_dists[0].entries = {{7, 1.0f}};
        const bool raw_leaks = (dr.slot_q_dists(0) != nullptr);
        const bool guarded_clean = (dsv41_select_slot_q_dists(/*has_pre_draft=*/true, dr, 0) == nullptr);

        const auto p_r0 = dsv41_make_rpc_batch_stoch_slot(true, false, false, 1.0f, 0, 0.95f, 12345ull, 512);
        auto p_r1_bad = dsv41_make_rpc_batch_stoch_slot(true, false, false, 1.0f, 0, 0.95f, 12345ull ^ 1ull, 512);
        float row0[64]{}, row1_bad[64]{};
        dsv41_pack_batch_stoch_params_row(row0, p_r0);
        dsv41_pack_batch_stoch_params_row(row1_bad, p_r1_bad);
        const bool lockstep_mismatch_caught = (std::memcmp(row0, row1_bad, sizeof(row0)) != 0);

        if (raw_leaks && guarded_clean && lockstep_mismatch_caught) {
            ++caught;
            std::printf("[PROVE-RED 8/8 CAUGHT] has_pre_draft q_dist leak blocked & TP4 rank-seed divergence caught\n");
        } else {
            std::fprintf(stderr, "[PROVE-RED 8/8 MISSED] raw_leaks=%d guarded=%d mismatch=%d\n",
                         int(raw_leaks), int(guarded_clean), int(lockstep_mismatch_caught));
        }
    }

    std::printf("[PROVE-RED SUMMARY] %d/%d fault classes caught\n", caught, kExpectedFaults);
    return (caught == kExpectedFaults) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--prove-red") == 0) {
            return run_prove_red();
        }
    }
    test_smart_dynk_temperature_isolation();
    test_smart_dynk_mixed_context();
    test_tp4_gather_span_planner();
    test_parallel_verify_determinism_and_tsan();
    test_issue10_rpc_glue_and_q_dist_integration();

    std::printf("[test_issue10_t1_verify_and_dynk] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
