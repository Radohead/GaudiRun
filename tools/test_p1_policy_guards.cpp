// SPDX-License-Identifier: Apache-2.0
// Phase 1 Contract 2: Pure-CPU L0 unit tests for YocoTailCoalescer,
// PrefillCostCalibrator, PdCoexistenceController, and C1ZbF32 policy.
// Zero Habana/SynapseAI/server dependencies.
#include "g2m/dsv41_control_laws.hpp"
#include "g2m/unified_scheduler_policy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

bool approx_eq(double a, double b, double tol = 1e-12) {
    return std::fabs(a - b) <= tol;
}

#define CHECK(expr)                                                                         \
    do {                                                                                    \
        ++g_checks;                                                                         \
        if (!(expr)) {                                                                      \
            ++g_failures;                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #expr);          \
        }                                                                                   \
    } while (0)

#define CHECK_EQ(actual, expected)                                                          \
    do {                                                                                    \
        ++g_checks;                                                                         \
        const auto g2m_actual = (actual);                                                   \
        const auto g2m_expected = (expected);                                               \
        if (g2m_actual != g2m_expected) {                                                   \
            ++g_failures;                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s != %s\n", __FILE__, __LINE__, #actual,   \
                         #expected);                                                        \
        }                                                                                   \
    } while (0)

#define CHECK_NEAR(actual, expected, tol)                                                   \
    do {                                                                                    \
        ++g_checks;                                                                         \
        const double g2m_actual = (actual);                                                 \
        const double g2m_expected = (expected);                                             \
        if (!approx_eq(g2m_actual, g2m_expected, (tol))) {                                  \
            ++g_failures;                                                                   \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (%.15g) != %s (%.15g)\n", __FILE__,      \
                         __LINE__, #actual, g2m_actual, #expected, g2m_expected);           \
        }                                                                                   \
    } while (0)

using g2m::PdCoexistenceController;
using g2m::PdCoexistenceState;
using g2m::PrefillCostCalibrator;
using g2m::YocoTailCoalescer;

using RS = YocoTailCoalescer::RankState;

void test_yoco_edge_and_null_cases() {
    YocoTailCoalescer c;
    c.wait_streak = 3;
    auto d = c.evaluate(nullptr, 0);
    CHECK(d.allow_yoco_tail);
    CHECK_EQ(d.rank_hold_mask, uint64_t{0});
    CHECK_EQ(d.held_ranks, 0);
    CHECK_EQ(d.ready_ranks, 0);
    CHECK_EQ(c.wait_streak, 0);

    c.wait_streak = 2;
    RS dummy[4]{};
    d = c.evaluate(dummy, -3);
    CHECK(d.allow_yoco_tail);
    CHECK_EQ(d.rank_hold_mask, uint64_t{0});
    CHECK_EQ(d.held_ranks, 0);
    CHECK_EQ(d.ready_ranks, 0);
    CHECK_EQ(c.wait_streak, 0);

    // nullptr with positive num_ranks
    c.wait_streak = 2;
    d = c.evaluate(nullptr, 4);
    CHECK(d.allow_yoco_tail);
    CHECK_EQ(c.wait_streak, 0);

    // num_ranks == 1 always releases immediately even if below remaining threshold.
    RS one{true, true, false, false, 4096};
    c.wait_streak = 3;
    d = c.evaluate(&one, 1);
    CHECK(d.allow_yoco_tail);
    CHECK_EQ(d.rank_hold_mask, uint64_t{0});
    CHECK_EQ(d.held_ranks, 0);
    CHECK_EQ(d.ready_ranks, 1);
    CHECK_EQ(c.wait_streak, 0);

    // num_ranks == 4, all inactive -> ready == 0 -> release & reset streak.
    RS inactive[4]{};
    c.wait_streak = 3;
    d = c.evaluate(inactive, 4);
    CHECK(d.allow_yoco_tail);
    CHECK_EQ(d.rank_hold_mask, uint64_t{0});
    CHECK_EQ(d.held_ranks, 0);
    CHECK_EQ(d.ready_ranks, 0);
    CHECK_EQ(c.wait_streak, 0);

    // num_ranks == 4, active but none at boundary -> ready == 0 -> release & reset streak.
    RS active_no_ready[4]{
        {true, false, false, false, 2048},
        {true, false, false, false, 2048},
        {true, false, false, false, 2048},
        {true, false, false, false, 2048},
    };
    c.wait_streak = 2;
    d = c.evaluate(active_no_ready, 4);
    CHECK(d.allow_yoco_tail);
    CHECK_EQ(d.rank_hold_mask, uint64_t{0});
    CHECK_EQ(d.held_ranks, 0);
    CHECK_EQ(d.ready_ranks, 0);
    CHECK_EQ(c.wait_streak, 0);
}

void test_yoco_hold_streak_and_release() {
    // 4 active ranks, only rank 2 ready with remaining=513 (>512).
    // Steps 1..4 must hold with wait_streak advancing 1..4; step 5 must force release.
    YocoTailCoalescer c;
    RS ranks[4]{
        {true, false, false, false, 4096},
        {true, false, false, false, 4096},
        {true, true, false, false, 513},
        {true, false, false, false, 4096},
    };
    for (int step = 1; step <= YocoTailCoalescer::kMaxWaitSteps; ++step) {
        auto d = c.evaluate(ranks, 4);
        CHECK(!d.allow_yoco_tail);
        CHECK_EQ(d.rank_hold_mask, uint64_t{1} << 2);
        CHECK_EQ(d.held_ranks, 1);
        CHECK_EQ(d.ready_ranks, 1);
        CHECK_EQ(c.wait_streak, step);
    }
    auto rel = c.evaluate(ranks, 4);
    CHECK(rel.allow_yoco_tail);
    CHECK_EQ(rel.rank_hold_mask, uint64_t{0});
    CHECK_EQ(rel.held_ranks, 0);
    CHECK_EQ(rel.ready_ranks, 1);
    CHECK_EQ(c.wait_streak, 0);

    // 8 active ranks, ranks 1, 4, 6 ready (3 < ceil(8/2)=4) -> hold exact bitmask.
    RS r8[8]{};
    for (int i = 0; i < 8; ++i) r8[i] = {true, false, false, false, 2048};
    r8[1].at_yoco_boundary = true;
    r8[4].at_yoco_boundary = true;
    r8[6].at_yoco_boundary = true;
    auto d8 = c.evaluate(r8, 8);
    const uint64_t expect_mask = (uint64_t{1} << 1) | (uint64_t{1} << 4) | (uint64_t{1} << 6);
    CHECK(!d8.allow_yoco_tail);
    CHECK_EQ(d8.rank_hold_mask, expect_mask);
    CHECK_EQ(d8.held_ranks, 3);
    CHECK_EQ(d8.ready_ranks, 3);
    CHECK_EQ(c.wait_streak, 1);

    // Add 4th ready rank (4 >= ceil(8/2)=4) -> immediate release and reset streak.
    r8[7].at_yoco_boundary = true;
    d8 = c.evaluate(r8, 8);
    CHECK(d8.allow_yoco_tail);
    CHECK_EQ(d8.rank_hold_mask, uint64_t{0});
    CHECK_EQ(d8.held_ranks, 0);
    CHECK_EQ(d8.ready_ranks, 4);
    CHECK_EQ(c.wait_streak, 0);

    // All active ranks ready (when active < num_ranks): 2 active out of 4, 1 ready releases
    // because (2+1)/2 == 1; 3 active out of 4, 1 ready holds, 2 ready releases.
    RS r4_3act[4]{
        {true, true, false, false, 1024},
        {true, false, false, false, 1024},
        {true, false, false, false, 1024},
        {false, true, true, true, 0},  // inactive flags MUST be ignored
    };
    auto d3 = c.evaluate(r4_3act, 4);
    CHECK(!d3.allow_yoco_tail);
    CHECK_EQ(d3.rank_hold_mask, uint64_t{1} << 0);
    CHECK_EQ(d3.held_ranks, 1);
    CHECK_EQ(d3.ready_ranks, 1);
    CHECK_EQ(c.wait_streak, 1);

    r4_3act[2].at_yoco_boundary = true;
    d3 = c.evaluate(r4_3act, 4);
    CHECK(d3.allow_yoco_tail);
    CHECK_EQ(d3.ready_ranks, 2);
    CHECK_EQ(c.wait_streak, 0);
}

void test_yoco_bypass_conditions() {
    YocoTailCoalescer c;
    // already_in_yoco on another active rank forces release.
    RS in_yoco[4]{
        {true, false, true, false, 2048},
        {true, true, false, false, 2048},
        {true, false, false, false, 2048},
        {true, false, false, false, 2048},
    };
    c.wait_streak = 2;
    auto d = c.evaluate(in_yoco, 4);
    CHECK(d.allow_yoco_tail);
    CHECK_EQ(d.rank_hold_mask, uint64_t{0});
    CHECK_EQ(d.held_ranks, 0);
    CHECK_EQ(d.ready_ranks, 1);
    CHECK_EQ(c.wait_streak, 0);

    // overdue on a ready rank forces release.
    RS overdue_ready[4]{
        {true, true, false, true, 4096},
        {true, false, false, false, 4096},
        {true, false, false, false, 4096},
        {true, false, false, false, 4096},
    };
    d = c.evaluate(overdue_ready, 4);
    CHECK(d.allow_yoco_tail);
    CHECK_EQ(d.held_ranks, 0);
    CHECK_EQ(d.ready_ranks, 1);

    // overdue on a NON-ready active rank must NOT bypass!
    RS overdue_not_ready[4]{
        {true, true, false, false, 4096},
        {true, false, false, true, 128},
        {true, false, false, false, 4096},
        {true, false, false, false, 4096},
    };
    d = c.evaluate(overdue_not_ready, 4);
    CHECK(!d.allow_yoco_tail);
    CHECK_EQ(d.rank_hold_mask, uint64_t{1} << 0);
    CHECK_EQ(d.held_ranks, 1);

    // remaining == 512 bypasses; remaining == 513 holds.
    c.wait_streak = 0;
    RS rem512[4]{
        {true, false, false, false, 4096},
        {true, false, false, false, 4096},
        {true, false, false, false, 4096},
        {true, true, false, false, 512},
    };
    d = c.evaluate(rem512, 4);
    CHECK(d.allow_yoco_tail);
    CHECK_EQ(d.held_ranks, 0);
    CHECK_EQ(d.ready_ranks, 1);

    rem512[3].remaining = 513;
    d = c.evaluate(rem512, 4);
    CHECK(!d.allow_yoco_tail);
    CHECK_EQ(d.rank_hold_mask, uint64_t{1} << 3);
    CHECK_EQ(d.held_ranks, 1);

    // remaining == 0 bypasses as well.
    rem512[3].remaining = 0;
    d = c.evaluate(rem512, 4);
    CHECK(d.allow_yoco_tail);
    CHECK_EQ(c.wait_streak, 0);

    // >64 ranks bitmask safety check (bit 63 set, rank 64 counted in ready/held without UB).
    std::vector<RS> r66(66, RS{true, false, false, false, 2048});
    r66[63].at_yoco_boundary = true;
    r66[65].at_yoco_boundary = true;
    d = c.evaluate(r66.data(), 66);
    CHECK(!d.allow_yoco_tail);
    CHECK_EQ(d.ready_ranks, 2);
    CHECK_EQ(d.held_ranks, 2);
    CHECK_EQ(d.rank_hold_mask, uint64_t{1} << 63);
}

void test_cost_calibrator() {
    PrefillCostCalibrator cal;
    CHECK(!cal.calibrated);
    CHECK(!cal.saw_full_width);
    CHECK_NEAR(cal.sec_per_tok, 0.0, 0.0);

    // Uncalibrated ladder fallback clamped to [min, max].
    CHECK_EQ(cal.recommend_slice_toks(50, 1024, 4096), 4096);
    CHECK_EQ(cal.recommend_slice_toks(50, 1024, 2048), 2048);
    CHECK_EQ(cal.recommend_slice_toks(50, 1024, 8192), 4096);
    CHECK_EQ(cal.recommend_slice_toks(50, 512, 768), 768);

    // Invalid observations are ignored completely.
    cal.observe(0, 1.0);
    cal.observe(127, 0.5);
    cal.observe(1024, 0.0);
    cal.observe(1024, -0.1);
    cal.observe(1024, std::numeric_limits<double>::quiet_NaN());
    cal.observe(1024, std::numeric_limits<double>::infinity());
    cal.observe(1024, -std::numeric_limits<double>::infinity());
    CHECK(!cal.calibrated);
    CHECK(!cal.saw_full_width);

    // First valid <1024 observation sets calibrated=true, saw_full_width=false.
    cal.observe(128, 128 * 0.00020);
    CHECK(cal.calibrated);
    CHECK(!cal.saw_full_width);
    CHECK_NEAR(cal.sec_per_tok, 0.00020, 1e-12);

    // Another <1024 observation while !saw_full_width uses EMA 0.90/0.10.
    cal.observe(512, 512 * 0.00030);
    CHECK(cal.calibrated);
    CHECK(!cal.saw_full_width);
    CHECK_NEAR(cal.sec_per_tok, 0.90 * 0.00020 + 0.10 * 0.00030, 1e-12);

    // First >=1024 observation overrides completely and sets saw_full_width=true.
    cal.observe(1024, 1024 * 0.00005);
    CHECK(cal.calibrated);
    CHECK(cal.saw_full_width);
    CHECK_NEAR(cal.sec_per_tok, 0.00005, 1e-12);

    // Invalid observations after calibration must not corrupt state.
    cal.observe(127, 10.0);
    cal.observe(2048, std::numeric_limits<double>::quiet_NaN());
    cal.observe(2048, std::numeric_limits<double>::infinity());
    cal.observe(2048, -1.0);
    CHECK_NEAR(cal.sec_per_tok, 0.00005, 1e-12);

    // Post-override <1024 observation uses EMA 0.90/0.10.
    double expected = 0.00005;
    cal.observe(512, 512 * 0.00015);
    expected = 0.90 * expected + 0.10 * 0.00015;
    CHECK_NEAR(cal.sec_per_tok, expected, 1e-12);

    // Post-override >=1024 observation uses EMA 0.75/0.25.
    cal.observe(2048, 2048 * 0.00010);
    expected = 0.75 * expected + 0.25 * 0.00010;
    CHECK_NEAR(cal.sec_per_tok, expected, 1e-12);

    // Direct >=1024 first observation sets both flags at once.
    PrefillCostCalibrator cal2;
    cal2.observe(1024, 1024 * 0.00005);  // 50 us/tok: 1024=51.2ms, 2048=102.4ms, 4096=204.8ms
    CHECK(cal2.calibrated);
    CHECK(cal2.saw_full_width);
    CHECK_NEAR(cal2.sec_per_tok, 0.00005, 1e-12);

    // Ladder selection & boundary checks.
    CHECK_EQ(cal2.recommend_slice_toks(205, 1024, 4096), 4096);
    CHECK_EQ(cal2.recommend_slice_toks(204, 1024, 4096), 2048);
    CHECK_EQ(cal2.recommend_slice_toks(103, 1024, 4096), 2048);
    CHECK_EQ(cal2.recommend_slice_toks(102, 1024, 4096), 1024);
    CHECK_EQ(cal2.recommend_slice_toks(51, 1024, 4096), 1024);
    CHECK_EQ(cal2.recommend_slice_toks(1, 1024, 4096), 1024);
    // Clamped bounds and disabled target_pause_ms.
    CHECK_EQ(cal2.recommend_slice_toks(500, 1024, 2048), 2048);
    CHECK_EQ(cal2.recommend_slice_toks(1, 2048, 4096), 2048);
    CHECK_EQ(cal2.recommend_slice_toks(0, 1024, 4096), 4096);
    CHECK_EQ(cal2.recommend_slice_toks(-5, 1024, 2048), 2048);
    // Inverted min/max handled cleanly.
    CHECK_EQ(cal2.recommend_slice_toks(120, 4096, 1024), 2048);
    // Range containing no ladder value returns clamped lo.
    CHECK_EQ(cal2.recommend_slice_toks(120, 1500, 1800), 1500);
}

void test_pd_coexistence_controller() {
    // decode_yield_rounds boundary table.
    CHECK_EQ(PdCoexistenceController::decode_yield_rounds(0), 4);
    CHECK_EQ(PdCoexistenceController::decode_yield_rounds(1), 4);
    CHECK_EQ(PdCoexistenceController::decode_yield_rounds(2), 4);
    CHECK_EQ(PdCoexistenceController::decode_yield_rounds(3), 6);
    CHECK_EQ(PdCoexistenceController::decode_yield_rounds(8), 6);
    CHECK_EQ(PdCoexistenceController::decode_yield_rounds(9), 8);
    CHECK_EQ(PdCoexistenceController::decode_yield_rounds(64), 8);

    // Hybrid gate truth table: all 6 conditions satisfied -> SteadyHybridFusion.
    PdCoexistenceController ctl;
    PdCoexistenceController::Input base{};
    base.active_decode = 2;
    base.pending_prefill = 1;
    base.hybrid_enabled = true;
    base.hybrid_eligible = true;
    base.hybrid_code_pool_ready = true;
    base.queue_ramp_escape = false;
    base.base_active_slice_toks = 4096;

    auto d = ctl.evaluate(base);
    CHECK(d.use_hybrid);
    CHECK_EQ(d.state, PdCoexistenceState::SteadyHybridFusion);
    CHECK_EQ(ctl.cur_state, PdCoexistenceState::SteadyHybridFusion);
    CHECK_EQ(d.min_decode_yield_rounds, 4);
    CHECK_EQ(d.macro_slice_toks, 4096);

    // Flip each of the 6 gating inputs one-by-one -> MacroCostAdaptiveTdm.
    for (int i = 0; i < 6; ++i) {
        auto in = base;
        switch (i) {
            case 0: in.hybrid_enabled = false; break;
            case 1: in.hybrid_eligible = false; break;
            case 2: in.hybrid_code_pool_ready = false; break;
            case 3: in.queue_ramp_escape = true; break;
            case 4: in.active_decode = 0; break;
            case 5: in.pending_prefill = 0; break;
            default: break;
        }
        auto res = ctl.evaluate(in);
        CHECK(!res.use_hybrid);
        CHECK_EQ(res.state, PdCoexistenceState::MacroCostAdaptiveTdm);
        CHECK_EQ(ctl.cur_state, PdCoexistenceState::MacroCostAdaptiveTdm);
    }

    // Calibrated pause-target shrinking: 4096 -> 2048 -> 1024.
    PdCoexistenceController tdm;
    tdm.cost_cal.observe(4096, 4096 * 0.00005);  // 50 us/tok
    PdCoexistenceController::Input ti{};
    ti.active_decode = 8;
    ti.pending_prefill = 2;
    ti.base_active_slice_toks = 4096;

    ti.target_pause_ms = 250;
    auto td = tdm.evaluate(ti);
    CHECK_EQ(td.macro_slice_toks, 4096);
    CHECK_EQ(td.min_decode_yield_rounds, 6);

    ti.target_pause_ms = 120;
    td = tdm.evaluate(ti);
    CHECK_EQ(td.macro_slice_toks, 2048);

    ti.target_pause_ms = 60;
    td = tdm.evaluate(ti);
    CHECK_EQ(td.macro_slice_toks, 1024);

    // min_macro_slice_toks = 4096 keeps 4c TP4 at 4096 even under tight pause target.
    ti.min_macro_slice_toks = 4096;
    ti.target_pause_ms = 120;
    td = tdm.evaluate(ti);
    CHECK_EQ(td.macro_slice_toks, 4096);
    ti.target_pause_ms = 60;
    td = tdm.evaluate(ti);
    CHECK_EQ(td.macro_slice_toks, 4096);
    ti.target_pause_ms = 10;
    td = tdm.evaluate(ti);
    CHECK_EQ(td.macro_slice_toks, 4096);

    // min_macro_slice_toks = 2048 floors shrinking at 2048.
    ti.min_macro_slice_toks = 2048;
    ti.target_pause_ms = 250;
    CHECK_EQ(tdm.evaluate(ti).macro_slice_toks, 4096);
    ti.target_pause_ms = 120;
    CHECK_EQ(tdm.evaluate(ti).macro_slice_toks, 2048);
    ti.target_pause_ms = 60;
    CHECK_EQ(tdm.evaluate(ti).macro_slice_toks, 2048);

    // min_macro_slice_toks = 1024 (and < 1024 clamped to 1024) allows 8c DP8 4096 -> 2048 -> 1024.
    ti.min_macro_slice_toks = 1024;
    ti.target_pause_ms = 250;
    CHECK_EQ(tdm.evaluate(ti).macro_slice_toks, 4096);
    ti.target_pause_ms = 120;
    CHECK_EQ(tdm.evaluate(ti).macro_slice_toks, 2048);
    ti.target_pause_ms = 60;
    CHECK_EQ(tdm.evaluate(ti).macro_slice_toks, 1024);

    ti.min_macro_slice_toks = 0;
    ti.target_pause_ms = 60;
    CHECK_EQ(tdm.evaluate(ti).macro_slice_toks, 1024);

    // Restore default min_macro_slice_toks for remaining checks.
    ti.min_macro_slice_toks = 1024;

    // slice_hint tighter than pause target is preserved.
    ti.target_pause_ms = 250;
    ti.slice_hint = 1024;
    td = tdm.evaluate(ti);
    CHECK_EQ(td.macro_slice_toks, 1024);

    // user_pinned_slice overrides both calibration and slice_hint.
    ti.user_pinned_slice = true;
    ti.target_pause_ms = 10;
    ti.slice_hint = 1024;
    td = tdm.evaluate(ti);
    CHECK_EQ(td.macro_slice_toks, 4096);

    // Never exceeds base_active_slice_toks when base < 4096.
    ti.user_pinned_slice = false;
    ti.slice_hint = 0;
    ti.base_active_slice_toks = 2048;
    ti.target_pause_ms = 500;
    td = tdm.evaluate(ti);
    CHECK_EQ(td.macro_slice_toks, 2048);

    // active_decode > 8 yields 8 rounds.
    ti.active_decode = 12;
    td = tdm.evaluate(ti);
    CHECK_EQ(td.min_decode_yield_rounds, 8);

    // Enum backing values match Contract 2 ABI.
    CHECK_EQ(static_cast<int>(PdCoexistenceState::MacroCostAdaptiveTdm), 0);
    CHECK_EQ(static_cast<int>(PdCoexistenceState::SteadyHybridFusion), 1);
    CHECK_EQ(static_cast<int>(PdCoexistenceState::PhysicalPdReserved), 2);
}

void test_red_to_green_self_checks() {
    // Verify our test predicates genuinely detect deliberate bad states/inputs.
    YocoTailCoalescer c;
    RS ranks[4]{
        {true, true, false, false, 1000},
        {true, false, false, false, 1000},
        {true, false, false, false, 1000},
        {true, false, false, false, 1000},
    };
    auto hold = c.evaluate(ranks, 4);
    // Deliberate wrong expectation checks (inverted predicates must evaluate false):
    CHECK(!(hold.allow_yoco_tail == true));
    CHECK(!(hold.rank_hold_mask == 0u));
    CHECK(!(hold.rank_hold_mask == (uint64_t{1} << 1)));

    // Corrupt/bad observation rejected -> calibrated remains false (red check for bad data).
    PrefillCostCalibrator cal;
    cal.observe(64, 0.01);
    cal.observe(2048, -0.5);
    cal.observe(2048, std::numeric_limits<double>::quiet_NaN());
    CHECK(!(cal.calibrated == true));
    CHECK(!(cal.sec_per_tok > 0.0));

    // Queue-ramp escape must block hybrid even when everything else is ready.
    PdCoexistenceController ctl;
    PdCoexistenceController::Input in{};
    in.active_decode = 4;
    in.pending_prefill = 3;
    in.hybrid_enabled = true;
    in.hybrid_eligible = true;
    in.hybrid_code_pool_ready = true;
    in.queue_ramp_escape = true;
    auto esc = ctl.evaluate(in);
    CHECK(!(esc.use_hybrid == true));
    CHECK(!(esc.state == PdCoexistenceState::SteadyHybridFusion));
}

void test_c1_zb_and_f32_collectives_truth_table() {
    // Exhaustive 2^8 x 3 world sizes = 768 cells for Gate/Lane-C decoupling SSOT.
    int preempt_count = 0;
    int both_on_count = 0;
    for (int ws : {1, 4, 8}) {
        for (int mask = 0; mask < 256; ++mask) {
            g2m::C1ZbF32Input in{};
            in.cfg_zero_bounce = (mask & 1) != 0;
            in.use_sram_moe = (mask & 2) != 0;
            in.use_moe_fp8_143 = (mask & 4) != 0;
            in.zb_ep8_ok = (mask & 8) != 0;
            in.use_p4_fused_path = (mask & 16) != 0;
            in.use_tp4_dense = (mask & 32) != 0;
            in.use_hcl_fp32 = (mask & 64) != 0;
            in.world_size = ws;
            in.zb_supports_f32_collectives = (mask & 128) != 0;

            const auto d = g2m::resolve_c1_zb_and_f32_collectives(in);
            const bool expect_elig =
                in.cfg_zero_bounce &&
                ((in.use_sram_moe && in.use_moe_fp8_143) || in.zb_ep8_ok) &&
                in.use_p4_fused_path;
            CHECK_EQ(d.zb_struct_eligible, expect_elig);

            // Invariant 1: use_hcl_fp32 NEVER silently runs BF16-only ZB.
            if (in.use_hcl_fp32 && !in.zb_supports_f32_collectives) {
                CHECK(!d.use_zero_bounce);
                if (expect_elig) {
                    CHECK(d.f32_preempted_zb);
                    ++preempt_count;
                } else {
                    CHECK(!d.f32_preempted_zb);
                }
            } else {
                CHECK_EQ(d.use_zero_bounce, expect_elig);
                CHECK(!d.f32_preempted_zb);
            }

            // Invariant 2: When ZB supports FP32 collectives, BOTH can stay enabled together.
            if (expect_elig && in.use_hcl_fp32 && in.zb_supports_f32_collectives && ws > 1 &&
                (!in.use_tp4_dense || in.use_sram_moe)) {
                CHECK(d.use_zero_bounce && d.c1_ver_f32);
                ++both_on_count;
            }

            // Invariant 3: c1_ver_f32 never turns on for ws==1 or when !use_hcl_fp32.
            if (ws <= 1 || !in.use_hcl_fp32) CHECK(!d.c1_ver_f32);

            // Invariant 4: keep_sram_moe matches exact TP4 decoupling contract.
            CHECK_EQ(d.keep_sram_moe, in.use_sram_moe && (!in.use_tp4_dense || d.use_zero_bounce));
            CHECK_EQ(d.c1_ver_f32, in.use_hcl_fp32 && (!in.use_tp4_dense || d.keep_sram_moe) &&
                                       (!d.use_zero_bounce || in.zb_supports_f32_collectives) && (ws > 1));
        }
    }
    CHECK(preempt_count > 0);
    CHECK(both_on_count > 0);
}

void test_g2_bug_57_policy_guards() {
    // ------------------------------------------------------------------
    // resolve_moe_fp8_143_policy: exhaustive 2 x 3 x 2 x 5 = 60-cell table.
    // ------------------------------------------------------------------
    int tp4_reject_0_cells = 0;
    int invalid_override_cells = 0;
    for (int tp4_i = 0; tp4_i < 2; ++tp4_i) {
        const bool use_tp4_dense = (tp4_i != 0);
        for (int ws : {1, 4, 8}) {
            for (int sram_i = 0; sram_i < 2; ++sram_i) {
                const bool use_sram_fp8_moe = (sram_i != 0);
                for (int req = -2; req <= 2; ++req) {
                    const auto r =
                        g2m::resolve_moe_fp8_143_policy(use_tp4_dense, ws, use_sram_fp8_moe, req);
                    if (req < -1 || req > 1) {
                        CHECK(!r.valid);
                        CHECK(!r.use_moe_fp8_143);
                        CHECK(std::strcmp(r.reason, "invalid_moe_fp8_143_value") == 0);
                        ++invalid_override_cells;
                    } else if (use_tp4_dense) {
                        if (req == 0) {
                            CHECK(!r.valid);
                            CHECK(r.use_moe_fp8_143);
                            CHECK(std::strcmp(r.reason,
                                              (ws == 8) ? "dp2_tp4_ep8_requires_moe_fp8_143"
                                                        : "tp4_dense_requires_moe_fp8_143") == 0);
                            ++tp4_reject_0_cells;
                        } else {
                            CHECK(r.valid);
                            CHECK(r.use_moe_fp8_143);
                            CHECK(std::strcmp(r.reason, "ok") == 0);
                        }
                    } else {
                        const bool expect_eff = (req >= 0) ? (req != 0) : use_sram_fp8_moe;
                        CHECK(r.valid);
                        CHECK_EQ(r.use_moe_fp8_143, expect_eff);
                        CHECK(std::strcmp(r.reason, "ok") == 0);
                    }
                }
            }
        }
    }
    CHECK_EQ(invalid_override_cells, 2 * 3 * 2 * 2);  // req in {-2, 2}
    CHECK_EQ(tp4_reject_0_cells, 3 * 2);              // TP4-Dense x 3 world sizes x 2 sram flags

    // Explicit spot proofs for the G2-BUG-57 fail-closed contract.
    {
        const auto dp2 = g2m::resolve_moe_fp8_143_policy(true, 8, true, 0);
        CHECK(!dp2.valid);
        CHECK(dp2.use_moe_fp8_143);
        CHECK(std::strcmp(dp2.reason, "dp2_tp4_ep8_requires_moe_fp8_143") == 0);
    }
    {
        const auto tp4_4c = g2m::resolve_moe_fp8_143_policy(true, 4, false, 0);
        CHECK(!tp4_4c.valid);
        CHECK(tp4_4c.use_moe_fp8_143);
        CHECK(std::strcmp(tp4_4c.reason, "tp4_dense_requires_moe_fp8_143") == 0);
    }
    {
        const auto bad_lo = g2m::resolve_moe_fp8_143_policy(false, 8, true, -2);
        const auto bad_hi = g2m::resolve_moe_fp8_143_policy(false, 8, true, 2);
        CHECK(!bad_lo.valid && !bad_hi.valid);
        CHECK(!bad_lo.use_moe_fp8_143 && !bad_hi.use_moe_fp8_143);
        CHECK(std::strcmp(bad_lo.reason, "invalid_moe_fp8_143_value") == 0);
        CHECK(std::strcmp(bad_hi.reason, "invalid_moe_fp8_143_value") == 0);
    }
    {
        // Non-TP4 honors explicit 0/1 and auto (-1) follows use_sram_fp8_moe.
        const auto req0 = g2m::resolve_moe_fp8_143_policy(false, 8, true, 0);
        const auto req1 = g2m::resolve_moe_fp8_143_policy(false, 8, false, 1);
        const auto auto_on = g2m::resolve_moe_fp8_143_policy(false, 4, true, -1);
        const auto auto_off = g2m::resolve_moe_fp8_143_policy(false, 4, false, -1);
        CHECK(req0.valid && !req0.use_moe_fp8_143);
        CHECK(req1.valid && req1.use_moe_fp8_143);
        CHECK(auto_on.valid && auto_on.use_moe_fp8_143);
        CHECK(auto_off.valid && !auto_off.use_moe_fp8_143);
        CHECK(std::strcmp(req0.reason, "ok") == 0);
        CHECK(std::strcmp(req1.reason, "ok") == 0);
        CHECK(std::strcmp(auto_on.reason, "ok") == 0);
        CHECK(std::strcmp(auto_off.reason, "ok") == 0);
    }

    // ------------------------------------------------------------------
    // resolve_dp_mme_idx_enabled: exhaustive 2^4 boolean table + SRAM 45 MiB edge.
    // ------------------------------------------------------------------
    const uint64_t kSram45Mib = 45ull << 20;
    int dp_mme_on_cells = 0;
    for (int mask = 0; mask < 16; ++mask) {
        const bool use_hbm_bf16_dense = (mask & 1) != 0;
        const bool compact_idx = (mask & 2) != 0;
        const bool has_t1_8192 = (mask & 4) != 0;
        const bool sram_ge_45mib = (mask & 8) != 0;
        const uint64_t sram = sram_ge_45mib ? kSram45Mib : (kSram45Mib - 1ull);
        const bool got =
            g2m::resolve_dp_mme_idx_enabled(use_hbm_bf16_dense, sram, compact_idx, has_t1_8192);
        const bool expect = use_hbm_bf16_dense && sram_ge_45mib && compact_idx && has_t1_8192;
        CHECK_EQ(got, expect);
        if (got) ++dp_mme_on_cells;
    }
    CHECK_EQ(dp_mme_on_cells, 1);
    // SRAM threshold: 45 MiB - 1 byte fails, exactly 45 MiB passes; --no-kv-quant (compact_idx=false) fails closed.
    CHECK(!g2m::resolve_dp_mme_idx_enabled(true, kSram45Mib - 1ull, true, true));
    CHECK(g2m::resolve_dp_mme_idx_enabled(true, kSram45Mib, true, true));
    CHECK(g2m::resolve_dp_mme_idx_enabled(true, kSram45Mib + 4096ull, true, true));
    CHECK(!g2m::resolve_dp_mme_idx_enabled(true, kSram45Mib, false, true));
    CHECK(!g2m::resolve_dp_mme_idx_enabled(false, kSram45Mib, true, true));
    CHECK(!g2m::resolve_dp_mme_idx_enabled(true, kSram45Mib, true, false));

    // ------------------------------------------------------------------
    // ep8_dyn_replicas_eligible: exhaustive EP8 truth table + guard fail-closed checks.
    // ------------------------------------------------------------------
    int ep8_fp8_152_auto_cells = 0;
    int ep8_fp8_143_positive_cells = 0;
    for (int ws : {1, 4, 8}) {
        for (int mask = 0; mask < 64; ++mask) {
            const bool use_tp4_dense = (mask & 1) != 0;
            const bool use_tp_moe = (mask & 2) != 0;
            const bool use_hbm_fp8_moe = (mask & 4) != 0;
            const bool use_moe_fp8_143 = (mask & 8) != 0;
            const bool ep4_eplb_active = (mask & 16) != 0;
            const bool has_comm_coord = (mask & 32) != 0;
            for (int hbm_l : {0, 39, 40, 41}) {
                for (int req : {-1, 0, 4, 8}) {
                    const bool got = g2m::ep8_dyn_replicas_eligible(
                        ws, use_tp4_dense, use_tp_moe, use_hbm_fp8_moe, use_moe_fp8_143, hbm_l,
                        ep4_eplb_active, has_comm_coord, req);
                    const bool gates = (ws == 8) && !use_tp4_dense && !use_tp_moe &&
                                       use_hbm_fp8_moe && (hbm_l == 40) && !ep4_eplb_active &&
                                       has_comm_coord && (req != 0);
                    const bool expect = gates && (!use_moe_fp8_143 || (req > 0));
                    CHECK_EQ(got, expect);
                    if (got && !use_moe_fp8_143 && req == -1) ++ep8_fp8_152_auto_cells;
                    if (got && use_moe_fp8_143 && req > 0) ++ep8_fp8_143_positive_cells;
                }
            }
        }
    }
    CHECK(ep8_fp8_152_auto_cells > 0);
    CHECK(ep8_fp8_143_positive_cells > 0);

    // FP8_152 allows auto (-1) and >0; FP8_143 rejects -1 and 0 but allows >0.
    const bool fp8_152 = false;
    const bool fp8_143 = true;
    CHECK(g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_152, 40, false, true, -1));
    CHECK(g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_152, 40, false, true, 4));
    CHECK(g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_152, 40, false, true, 8));
    CHECK(!g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_152, 40, false, true, 0));
    CHECK(!g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_143, 40, false, true, -1));
    CHECK(!g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_143, 40, false, true, 0));
    CHECK(g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_143, 40, false, true, 4));
    CHECK(g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_143, 40, false, true, 8));

    // Every guard fails closed (world_size != 8 / TP4 / TP-MoE / no HBM FP8 MoE / hbmL != 40 / EPLB / no comm coord).
    CHECK(!g2m::ep8_dyn_replicas_eligible(4, false, false, true, fp8_152, 40, false, true, 8));
    CHECK(!g2m::ep8_dyn_replicas_eligible(1, false, false, true, fp8_152, 40, false, true, 8));
    CHECK(!g2m::ep8_dyn_replicas_eligible(8, true, false, true, fp8_152, 40, false, true, 8));
    CHECK(!g2m::ep8_dyn_replicas_eligible(8, false, true, true, fp8_152, 40, false, true, 8));
    CHECK(!g2m::ep8_dyn_replicas_eligible(8, false, false, false, fp8_152, 40, false, true, 8));
    CHECK(!g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_152, 0, false, true, 8));
    CHECK(!g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_152, 39, false, true, 8));
    CHECK(!g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_152, 41, false, true, 8));
    CHECK(!g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_152, 40, true, true, 8));
    CHECK(!g2m::ep8_dyn_replicas_eligible(8, false, false, true, fp8_152, 40, false, false, 8));

    // ------------------------------------------------------------------
    // ep8_dyn_rep_bytes_per_slot_40l: exact arithmetic for k_dim=5120, k_inter_dim=2048.
    // ------------------------------------------------------------------
    {
        const uint64_t w_bytes_152 = 40ull * (4096ull * 5120ull + 5120ull * 2048ull);
        const uint64_t pc_bytes = 40ull * (4096ull * 3ull + 5120ull * 3ull);
        CHECK_EQ(g2m::ep8_dyn_rep_bytes_per_slot_40l(5120ull, 2048ull, false), w_bytes_152);
        CHECK_EQ(g2m::ep8_dyn_rep_bytes_per_slot_40l(5120ull, 2048ull, true),
                 w_bytes_152 + pc_bytes);
        CHECK_EQ(w_bytes_152, uint64_t{1258291200ull});
        CHECK_EQ(pc_bytes, uint64_t{1105920ull});
        CHECK_EQ(g2m::ep8_dyn_rep_bytes_per_slot_40l(5120ull, 2048ull, true) -
                     g2m::ep8_dyn_rep_bytes_per_slot_40l(5120ull, 2048ull, false),
                 pc_bytes);
    }
}

}  // namespace

int main() {
    test_yoco_edge_and_null_cases();
    test_yoco_hold_streak_and_release();
    test_yoco_bypass_conditions();
    test_cost_calibrator();
    test_pd_coexistence_controller();
    test_red_to_green_self_checks();
    test_c1_zb_and_f32_collectives_truth_table();
    test_g2_bug_57_policy_guards();

    if (g_failures != 0) {
        std::fprintf(stderr, "test_p1_policy_guards: FAIL (%d/%d checks failed)\n", g_failures,
                     g_checks);
        return 1;
    }
    std::printf("test_p1_policy_guards: PASS (%d checks)\n", g_checks);
    return 0;
}
