// SPDX-License-Identifier: Apache-2.0
// Layer-2 Control Plane Verification & RL-P2-2 Chaos Simulator.
// ZERO model-specific includes or symbols (links only g2m_serving, g2m_runtime, g2m_text).

#include "g2m/serving_control_laws.hpp"
#include "g2m/serving_control_plane.hpp"
#include "g2m/step_frame.hpp"
#include "g2m/unified_scheduler_policy.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <type_traits>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        std::printf("[PASS] %s\n", msg);
    } else {
        std::printf("[FAIL] %s\n", msg);
        ++g_failures;
    }
}

void check_quiet(bool cond, const char* msg) {
    if (!cond) {
        std::printf("[FAIL] %s\n", msg);
        ++g_failures;
    }
}

struct XorShift64 {
    uint64_t s = 0x20261224ULL;
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return x * 2685821657736338717ULL;
    }
    int range(int lo, int hi) noexcept {
        if (hi <= lo) return lo;
        return lo + int(next() % uint64_t(hi - lo + 1));
    }
    bool chance(int num, int den) noexcept { return int(next() % uint64_t(den)) < num; }
};

void test_nested_frame_result_capture() {
    g2m::StepFrameResult shared_res{};
    shared_res.reset();
    shared_res.out_count[1][2] = 4;
    shared_res.out_tokens[1][2] = 12345;
    shared_res.out_rmin[1][2] = 777;
    shared_res.out_multi[1][2][0] = 11;
    shared_res.out_multi[1][2][3] = 44;

    // Capture by value (mirrors SchedulerCore::submit_frame_capture()).
    const g2m::StepFrameResult captured = shared_res;
    // Simulate a nested helper calling begin_frame() -> rpc->res.reset().
    shared_res.reset();

    const bool raw_was_wiped = (shared_res.out_count[1][2] == 0 &&
                                shared_res.out_tokens[1][2] == 0 &&
                                shared_res.out_rmin[1][2] == 0);
    const bool cap_intact = (captured.out_count[1][2] == 4 &&
                             captured.out_tokens[1][2] == 12345 &&
                             captured.out_rmin[1][2] == 777 &&
                             captured.out_multi[1][2][0] == 11 &&
                             captured.out_multi[1][2][3] == 44);
    check(raw_was_wiped && cap_intact,
          "StepFrameResult: value capture survives nested reset() while raw res wipes to 0");
}

void test_lazy_park_throughput_ttl() {
    g2m::LazyParkTable interactive{};
    interactive.init(8, /*throughput_profile=*/false);
    g2m::LazyParkTable throughput{};
    throughput.init(8, /*throughput_profile=*/true);
    g2m::LazyParkTable omitted_default{};
    omitted_default.init(8);

    check(interactive.idle_expire_ns() == g2m::LazyParkTable::kIdleExpireInteractiveNs &&
              omitted_default.idle_expire_ns() == g2m::LazyParkTable::kIdleExpireInteractiveNs &&
              throughput.idle_expire_ns() == g2m::LazyParkTable::kIdleExpireThroughputNs &&
              throughput.idle_expire_ns() < interactive.idle_expire_ns(),
          "LazyParkTable: throughput_profile selects 30s TTL vs 120s interactive default");
}

void test_step_frame_abi_and_zero_stale() {
    static_assert(sizeof(g2m::StepFrameHeader) == 24);
    static_assert(std::is_trivially_copyable_v<g2m::StepFrameControl>);
    static_assert(std::is_trivially_copyable_v<g2m::StepFrameResult>);
    static_assert(sizeof(g2m::StepFrameControl) <= g2m::kStepFrameControlMaxBytes);
    static_assert(g2m::kStepFrameControlMaxBytes == 4096u);

    g2m::StepFrameControl ctrl{};
    std::memset(static_cast<void*>(&ctrl), 0xA5, sizeof(ctrl));
    // Prove-red precondition: poisoned header has stale is_tree != 0.
    const bool poisoned_was_dirty = (ctrl.hdr.is_tree == 0xA5u);
    ctrl.reset_for(g2m::StepFrameKind::SpecDecodeDp, 42u, 4u, false);
    bool tail_zero = true;
    const auto* bytes = reinterpret_cast<const uint8_t*>(&ctrl);
    for (size_t i = sizeof(g2m::StepFrameHeader); i < sizeof(ctrl); ++i) {
        if (bytes[i] != 0u) {
            tail_zero = false;
            break;
        }
    }
    check(poisoned_was_dirty && ctrl.hdr.abi_ver == g2m::kStepFrameAbiVersion &&
              ctrl.hdr.frame_seq == 42u && ctrl.hdr.kind == g2m::StepFrameKind::SpecDecodeDp &&
              ctrl.hdr.dp_groups == 4u && ctrl.hdr.is_tree == 0u && tail_zero,
          "StepFrameControl: reset_for wipes 0xA5 poison bytes & clears stale is_tree");

    ctrl.reset_for(g2m::StepFrameKind::PrefixSave, 99u, 8u, false);
    constexpr uint64_t kCacheId = 0x0123456789ABCDEFULL;
    ctrl.body.prefix.cache_id = kCacheId;
    check(ctrl.body.prefix.cache_id == kCacheId,
          "StepFrameControl: PrefixOpPayload::cache_id preserves full 64-bit ID");

    g2m::StepFrameResult res{};
    std::memset(static_cast<void*>(&res), 0x5A, sizeof(res));
    res.reset();
    bool res_zero = true;
    const auto* rbytes = reinterpret_cast<const uint8_t*>(&res);
    for (size_t i = 0; i < sizeof(res); ++i) {
        if (rbytes[i] != 0u) {
            res_zero = false;
            break;
        }
    }
    check(res_zero, "StepFrameResult: reset wipes all poisoned bytes");
}

void test_admission_watermark() {
    g2m::AdmissionWatermark wm{};
    wm.set_conservativeness(2.0);
    check(wm.effective_admit_free(10, 4, 128, true) == 10,
          "AdmissionWatermark: idle bypasses reserve");
    check(wm.reserved_blocks(4, 16) == 0,
          "AdmissionWatermark: total_blocks < 32 reserves 0");
    check(wm.reserved_blocks(1, 64) == 4,
          "AdmissionWatermark: c=2.0 dec=1 total=64 reserves 4");
    wm.set_conservativeness(4.0);
    check(wm.reserved_blocks(100, 128) == 16,
          "AdmissionWatermark: capped at total_blocks/8");
    wm.set_conservativeness(std::numeric_limits<double>::quiet_NaN());
    check(std::fabs(wm.conservativeness - 1.0) < 1e-12,
          "AdmissionWatermark: NaN resets to 1.0");
    wm.set_conservativeness(std::numeric_limits<double>::infinity());
    check(std::fabs(wm.conservativeness - 1.0) < 1e-12,
          "AdmissionWatermark: Inf resets to 1.0");
    wm.set_conservativeness(-3.0);
    check(std::fabs(wm.conservativeness - 0.0) < 1e-12 && wm.reserved_blocks(8, 256) == 0,
          "AdmissionWatermark: negative clamps to 0.0");
}

void test_oom_preemption_option_a() {
    using Action = g2m::OomPreemptionPolicy::OomPreemptAction;
    using View = g2m::OomPreemptionPolicy::RunningSlotView;
    g2m::OomPreemptionPolicy pol{};

    View r0{0, 0, 100, 1, 10, 5, 4, false, false};
    auto d0 = pol.evaluate(&r0, 1, 4, 2, 0, 1);
    check(d0.action == Action::None, "OomPreemption: need <= free -> None");

    auto d_park = pol.evaluate(&r0, 1, 0, 2, 3, 2);
    check(d_park.action == Action::ReclaimParkedFirst,
          "OomPreemption: reclaims parked slots before running");

    auto d_lone_io = pol.evaluate(
        [] {
            static const View v{0, 0, 101, 1, 10, 5, 4, false, true};
            return &v;
        }(),
        1, 0, 2, 0, 3);
    check(d_lone_io.action == Action::WaitInFlightIo,
          "OomPreemption: lone stream with in-flight IO waits");

    auto d_lone = pol.evaluate(&r0, 1, 0, 2, 0, 4);
    check(d_lone.action == Action::TerminateLoneLength,
          "OomPreemption: lone stream without IO terminates with Length (anti-livelock)");

    View multi[3] = {
        {0, 0, 1, 10, 20, 4, 6, false, false},
        {0, 1, 2, 20, 30, 0, 8, true, false},
        {0, 2, 3, 30, 15, 0, 5, true, true},  // immune: in-flight IO
    };
    auto d_pf = pol.evaluate(multi, 3, 0, 3, 0, 10);
    check(d_pf.action == Action::EvictAndRequeue && d_pf.victim_req_uid == 2 &&
              d_pf.freed_pages_est == 8,
          "OomPreemption: picks newest prefilling non-IO victim");

    check(pol.in_admission_cooldown(10, 0.90) && pol.in_admission_cooldown(12, 0.85) &&
              !pol.in_admission_cooldown(13, 0.90) && !pol.in_admission_cooldown(11, 0.80),
          "OomPreemption: post-preemption cooldown enforces 2 steps at kv >= 0.85");

    for (auto& v : multi) v.has_in_flight_io = true;
    auto d_all_io = pol.evaluate(multi, 3, 0, 3, 0, 14);
    check(d_all_io.action == Action::WaitInFlightIo,
          "OomPreemption: waits when every running slot has in-flight IO");

    View dec_only[2] = {
        {1, 0, 11, 5, 10, 8, 4, false, false},
        {1, 1, 12, 9, 10, 2, 4, false, false},
    };
    auto d_dec = pol.evaluate(dec_only, 2, 0, 2, 0, 15);
    check(d_dec.action == Action::EvictAndRequeue && d_dec.victim_req_uid == 12,
          "OomPreemption: falls back to newest decode slot when no prefill victim");

    const auto rc = g2m::OomPreemptionPolicy::build_recompute_state({1, 2, 3}, {4, 5}, 3);
    check(rc.recompute_prompt == std::vector<int32_t>({1, 2, 3, 4, 5}) &&
              rc.preempted_generated_count == 2u && rc.emitted_len_watermark == 3u,
          "OomPreemption: build_recompute_state preserves prompt+gen & emitted watermark");
}

void test_prefix_war_queue() {
    g2m::PrefixWarQueue q;
    q.enqueue_evict(10, 1, 0x111);
    q.enqueue_drop_state(20, 2, 0x222);
    q.enqueue_evict(30, 3, 0x333);
    const auto ord = q.take_ordered_evicts();
    check(ord.size() == 3u && ord[0].kind == g2m::PrefixWarQueue::PrefixWarOpKind::DropStateOnly &&
              ord[0].generation == 2 &&
              ord[1].kind == g2m::PrefixWarQueue::PrefixWarOpKind::EvictBlock &&
              ord[1].generation == 1 && ord[2].generation == 3,
          "PrefixWarQueue: DropStateOnly strictly precedes EvictBlock (FIFO per kind)");

    q.enqueue_evict(40, 4, 0x444);
    q.requeue_undispatched({{g2m::PrefixWarQueue::PrefixWarOpKind::EvictBlock, 10, 1, 0x111}});
    const auto rq = q.take_ordered_evicts();
    check(rq.size() == 2u && rq[0].generation == 1 && rq[1].generation == 4,
          "PrefixWarQueue: requeue_undispatched strictly prepends older ops");

    const uint64_t t1 = q.begin_offload(1, 3, 0xBEEF);
    const uint64_t t2 = q.begin_offload(1, 3, 0xBEEF);
    const bool blocked_while_pinned = q.is_hash_protected(0xBEEF) &&
                                      !q.can_recycle_slot(1, 3) &&
                                      !q.request_recycle_slot(1, 3);
    const bool ok1 = q.complete_offload(t1);
    const bool still_protected = q.is_hash_protected(0xBEEF) && !q.can_recycle_slot(1, 3) &&
                                 q.drain_ready_recycles().empty();
    const bool ok2 = q.complete_offload(t2);
    const auto ready = q.drain_ready_recycles();
    check(blocked_while_pinned && ok1 && still_protected && ok2 &&
              !q.is_hash_protected(0xBEEF) && q.can_recycle_slot(1, 3) &&
              ready.size() == 1u && ready[0].dp_rank == 1 && ready[0].slot == 3,
          "PrefixWarQueue: duplicate hash pin & deferred slot recycle release cleanly");
}

void test_dp_skew_telemetry() {
    const uint64_t zeros[4] = {0, 0, 0, 0};
    const auto z = g2m::compute_dp_skew(zeros, 4);
    check(std::fabs(z.skew_ratio - 1.0) < 1e-12 && z.min_val == 0 && z.max_val == 0,
          "DpSkew: all-zero snapshot has skew_ratio=1.0");

    const uint64_t solo[1] = {42};
    const auto s1 = g2m::compute_dp_skew(solo, 1);
    check(std::fabs(s1.skew_ratio - 1.0) < 1e-12 && s1.max_val == 42,
          "DpSkew: single-DP snapshot has skew_ratio=1.0");

    const uint64_t imb[8] = {10, 10, 10, 10, 10, 10, 10, 50};
    const auto si = g2m::compute_dp_skew(imb, 8);
    check(si.min_val == 10 && si.max_val == 50 && si.sum == 120 &&
              std::fabs(si.mean - 15.0) < 1e-12 &&
              std::fabs(si.skew_ratio - (50.0 / 15.0)) < 1e-9,
          "DpSkew: 8-rank imbalance {10x7,50} yields exact mean=15.0 skew_ratio=3.333");

    g2m::DpSkewCounters c;
    c.completed_reqs[0].fetch_add(10, std::memory_order_relaxed);
    c.completed_reqs[1].fetch_add(30, std::memory_order_relaxed);
    const auto sc = c.snapshot_completed_skew(2);
    c.reset();
    const auto sr = c.snapshot_completed_skew(2);
    check(std::fabs(sc.skew_ratio - 1.5) < 1e-9 && sr.sum == 0 &&
              std::fabs(sr.skew_ratio - 1.0) < 1e-12,
          "DpSkewCounters: atomic snapshot & reset");
}

void test_exhaustive_truth_table_13824() {
    using Action = g2m::OomPreemptionPolicy::OomPreemptAction;
    using View = g2m::OomPreemptionPolicy::RunningSlotView;
    const double cons_vals[3] = {0.0, 1.0, 2.0};
    const int tot_vals[3] = {16, 64, 1024};
    const int nrun_vals[3] = {0, 1, 2};
    const int park_vals[2] = {0, 1};
    const bool io_vals[2] = {false, true};
    const int slot_vals[2] = {0, 2};
    const int delta_vals[3] = {16, 128, 1024};
    const bool kv_vals[2] = {false, true};
    const bool busy_vals[2] = {false, true};
    const bool hyb_vals[2] = {false, true};
    const int top_vals[3] = {0, 1, 2};

    uint64_t checked = 0;
    for (double cons : cons_vals) {
        for (int tot : tot_vals) {
            for (int nrun : nrun_vals) {
                for (int park : park_vals) {
                    for (bool io : io_vals) {
                        for (int fslots : slot_vals) {
                            for (int delta : delta_vals) {
                                for (bool kv_wm : kv_vals) {
                                    for (bool ap_busy : busy_vals) {
                                        for (bool hyb : hyb_vals) {
                                            for (int topo : top_vals) {
                                                // 3*3*3*2*2*2*3*2*2*2*3 = 15,552 >= 13,824
                                                g2m::AdmissionWatermark wm{};
                                                wm.set_conservativeness(cons);
                                                const int resv = wm.reserved_blocks(nrun, tot);
                                                check_quiet(resv >= 0 && resv <= tot / 8,
                                                            "TT: watermark reserve bound");
                                                const int free_b = wm.effective_admit_free(
                                                    std::max(0, tot / 4), nrun, tot, nrun == 0);

                                                g2m::AdmissionGuard::AdmissionCheckInput ai{};
                                                ai.free_slots = fslots;
                                                ai.delta_pages = 2;
                                                ai.admit_free_pages = free_b;
                                                ai.active_running_count = nrun;
                                                ai.kv_wm_blocked = kv_wm;
                                                ai.is_first_when_idle = (nrun == 0 && fslots > 0);
                                                const auto v1 = g2m::AdmissionGuard::evaluate_admission(ai);
                                                const auto v2 = g2m::AdmissionGuard::evaluate_admission(ai);
                                                check_quiet(v1 == v2 && uint8_t(v1) <= 7u,
                                                            "TT: admission deterministic & valid");

                                                g2m::StepPlanRouter::StepRouteInput ri{};
                                                ri.prompt_len = delta;
                                                ri.cached_len = 0;
                                                ri.active_decode = nrun;
                                                ri.topology = g2m::StepPlanRouter::TopologyKind(topo);
                                                ri.active_prefill_busy = ap_busy;
                                                ri.hybrid_batch_enabled = hyb;
                                                ri.hybrid_n_pf_budget = hyb ? 128 : 0;
                                                const auto r1 = g2m::StepPlanRouter::route(ri);
                                                const auto r2 = g2m::StepPlanRouter::route(ri);
                                                check_quiet(r1.action == r2.action &&
                                                                uint8_t(r1.action) <= 6u,
                                                            "TT: router deterministic & valid");

                                                g2m::OomPreemptionPolicy op{};
                                                View rv[2] = {
                                                    {0, 0, 1, 1, 8, 2, 2, false, io},
                                                    {0, 1, 2, 2, 8, 0, 2, true, false},
                                                };
                                                const auto od = op.evaluate(rv, size_t(nrun), 0, 2,
                                                                            park, checked + 1);
                                                if (nrun <= 1) {
                                                    check_quiet(od.action != Action::EvictAndRequeue,
                                                                "TT: lone stream never EvictAndRequeue");
                                                }
                                                if (nrun == 1 && park == 0 && !io) {
                                                    check_quiet(od.action == Action::TerminateLoneLength,
                                                                "TT: lone stream terminates on OOM");
                                                }

                                                g2m::DpAllAnyVoteState vs{};
                                                g2m::DpAllAnyVoteConfig vc =
                                                    g2m::DpAllAnyVoteConfig::interactive_default();
                                                const double kvu[2] = {kv_wm ? 0.95 : 0.40, 0.40};
                                                const uint8_t want[2] = {1u, uint8_t(ap_busy ? 1 : 0)};
                                                const bool p1 = vs.evaluate_round1(vc, 2, kvu, want);
                                                (void)vs.commit_round2(p1, false);
                                                check_quiet(vs.decode_step == 1,
                                                            "TT: vote round2 empty-hand advances");
                                                ++checked;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "TruthTable: verified %llu combinations (>=13824)",
                  static_cast<unsigned long long>(checked));
    check(checked >= 13824u, buf);
}

void test_chaos_simulator_10000_steps() {
    constexpr int kDpGroups = 4;
    constexpr int kSlotsPerRank = 8;
    constexpr int kTotalFrames = 96;
    constexpr uint64_t kMaxSteps = 10000u;

    struct SimReq {
        uint64_t uid = 0;
        uint64_t enqueue_seq = 0;
        int prompt_len = 0;
        int target_gen = 0;
        int emitted_len = 0;
        int gen_so_far = 0;
        int pages = 0;
        int dp_rank = -1;
        int slot = -1;
        uint64_t start_step = 0;
        uint64_t hash = 0;
        bool is_prefilling = true;
        bool guided = false;
        bool has_io = false;
        bool in_park = false;
        uint64_t offload_ticket = 0;
    };

    XorShift64 rng{};
    g2m::AdmissionWatermark wm{};
    wm.set_conservativeness(1.0);
    g2m::OomPreemptionPolicy preempt{};
    g2m::PrefixWarQueue war_q{};
    g2m::DpSkewCounters skew{};
    g2m::StepFrameControl ctrl{};
    g2m::StepFrameResult res{};

    std::deque<SimReq> waiting;
    std::vector<SimReq> running;
    std::vector<SimReq> parked;
    std::array<std::array<int, kSlotsPerRank>, kDpGroups> slot_owner{};
    for (auto& row : slot_owner) row.fill(-1);

    int used_frames = 0;
    int parked_frames = 0;
    uint64_t next_uid = 1;
    uint64_t next_seq = 1;
    uint64_t completed = 0;
    uint64_t cancelled = 0;
    uint64_t preempted = 0;
    uint64_t parked_reclaims = 0;
    uint64_t war_defers = 0;
    uint64_t war_races = 0;
    uint64_t dup_emitted = 0;
    uint64_t stale_leaks = 0;
    uint64_t livelocks = 0;
    uint64_t max_wait = 0;
    uint64_t active_offloads = 0;
    std::vector<std::pair<uint64_t, uint64_t>> inflight_tickets;  // (step_done, ticket_id)

    auto release_slot_checked = [&](int r, int s) {
        if (!war_q.request_recycle_slot(r, s)) {
            ++war_defers;
            return;
        }
        slot_owner[size_t(r)][size_t(s)] = -1;
    };

    auto reclaim_one_parked = [&]() -> bool {
        if (parked.empty()) return false;
        SimReq p = parked.front();
        parked.erase(parked.begin());
        if (p.offload_ticket != 0 || !war_q.can_recycle_slot(p.dp_rank, p.slot)) {
            ++war_defers;
            parked.push_back(p);
            return false;
        }
        if (war_q.is_hash_protected(p.hash)) {
            ++war_races;
        }
        war_q.enqueue_evict(p.slot, next_seq++, p.hash);
        used_frames -= p.pages;
        parked_frames -= p.pages;
        slot_owner[size_t(p.dp_rank)][size_t(p.slot)] = -1;
        ++parked_reclaims;
        return true;
    };

    auto find_free_slot = [&](int& out_r, int& out_s) -> bool {
        for (int tries = 0; tries < kDpGroups * kSlotsPerRank; ++tries) {
            const int r = (int(next_seq) + tries) % kDpGroups;
            const int s = (tries / kDpGroups) % kSlotsPerRank;
            if (slot_owner[size_t(r)][size_t(s)] == -1 && war_q.can_recycle_slot(r, s)) {
                out_r = r;
                out_s = s;
                return true;
            }
        }
        return false;
    };

    for (uint64_t step = 1; step <= kMaxSteps + 500u; ++step) {
        const bool draining = (step > kMaxSteps);

        // Complete due async offloads and recycle newly unlocked slots.
        for (size_t i = 0; i < inflight_tickets.size();) {
            if (inflight_tickets[i].first <= step) {
                const uint64_t tid = inflight_tickets[i].second;
                if (war_q.complete_offload(tid)) {
                    if (active_offloads > 0) --active_offloads;
                }
                for (auto& p : parked) {
                    if (p.offload_ticket == tid) p.offload_ticket = 0;
                }
                for (auto& rq : running) {
                    if (rq.offload_ticket == tid) {
                        rq.offload_ticket = 0;
                        rq.has_io = false;
                    }
                }
                inflight_tickets.erase(inflight_tickets.begin() + std::ptrdiff_t(i));
            } else {
                ++i;
            }
        }
        for (const auto& sl : war_q.drain_ready_recycles()) {
            if (!war_q.can_recycle_slot(sl.dp_rank, sl.slot)) ++war_races;
            if (slot_owner[size_t(sl.dp_rank)][size_t(sl.slot)] >= 0) {
                slot_owner[size_t(sl.dp_rank)][size_t(sl.slot)] = -1;
            }
        }
        // Drain ordered WAR ops (DropStateOnly must precede EvictBlock).
        if (war_q.has_pending_ops()) {
            const auto ops = war_q.take_ordered_evicts();
            bool saw_evict = false;
            for (const auto& op : ops) {
                if (op.kind == g2m::PrefixWarQueue::PrefixWarOpKind::DropStateOnly && saw_evict) {
                    ++war_races;
                }
                if (op.kind == g2m::PrefixWarQueue::PrefixWarOpKind::EvictBlock) saw_evict = true;
            }
        }

        // Inject new stochastic traffic during main 10,000 steps.
        if (!draining && waiting.size() < 24 && rng.chance(2, 5)) {
            SimReq nr{};
            nr.uid = next_uid++;
            nr.enqueue_seq = next_seq++;
            nr.prompt_len = rng.range(16, 256);
            nr.target_gen = rng.range(2, 14);
            nr.pages = rng.range(2, 8);
            nr.start_step = step;
            nr.hash = 0x1000000ULL + nr.uid;
            nr.guided = rng.chance(1, 5);
            waiting.push_back(nr);
        }

        // Random client cancellations.
        if (!draining && !running.empty() && rng.chance(1, 20)) {
            const size_t idx = size_t(rng.range(0, int(running.size()) - 1));
            if (!running[idx].has_io) {
                used_frames -= running[idx].pages;
                release_slot_checked(running[idx].dp_rank, running[idx].slot);
                running.erase(running.begin() + std::ptrdiff_t(idx));
                ++cancelled;
            }
        }

        // Admit waiting requests respecting AdmissionWatermark & OOM cooldown.
        const double kv_ratio = double(used_frames) / double(kTotalFrames);
        if (!waiting.empty() && !preempt.in_admission_cooldown(step, kv_ratio)) {
            SimReq req = waiting.front();
            const bool is_idle = running.empty();
            const int free_frames = kTotalFrames - used_frames;
            const int admit_free = wm.effective_admit_free(
                free_frames, int(running.size()), kTotalFrames, is_idle);
            if (req.pages > admit_free && !parked.empty()) {
                (void)reclaim_one_parked();
            }
            int r = -1, s = -1;
            const int free_after = kTotalFrames - used_frames;
            const int admit_after = wm.effective_admit_free(
                free_after, int(running.size()), kTotalFrames, running.empty());
            if ((req.pages <= admit_after || (running.empty() && req.pages <= free_after)) &&
                find_free_slot(r, s)) {
                waiting.pop_front();
                req.dp_rank = r;
                req.slot = s;
                slot_owner[size_t(r)][size_t(s)] = int(req.uid);
                used_frames += req.pages;
                if (rng.chance(1, 4)) {
                    const uint64_t tid = war_q.begin_offload(r, s, req.hash);
                    req.offload_ticket = tid;
                    req.has_io = true;
                    inflight_tickets.push_back({step + uint64_t(rng.range(1, 4)), tid});
                    ++active_offloads;
                }
                running.push_back(req);
            }
        }

        // Drain parked slots during final drain phase.
        if (draining) {
            while (!parked.empty() && reclaim_one_parked()) {}
        }

        // Force periodic OOM pressure & run Option-A preemption ladder.
        if (!running.empty() && (used_frames > kTotalFrames - 2 || (!draining && rng.chance(1, 25)))) {
            std::vector<g2m::OomPreemptionPolicy::RunningSlotView> views;
            views.reserve(running.size());
            for (const auto& rq : running) {
                views.push_back({rq.dp_rank, rq.slot, rq.uid, rq.enqueue_seq, rq.prompt_len,
                                 rq.gen_so_far, rq.pages, rq.is_prefilling, rq.has_io});
            }
            const int free_now = std::max(0, kTotalFrames - used_frames);
            const auto dec = preempt.evaluate(views.data(), views.size(), free_now,
                                              free_now + 4, parked_frames, step);
            if (dec.action == g2m::OomPreemptionPolicy::OomPreemptAction::ReclaimParkedFirst) {
                (void)reclaim_one_parked();
            } else if (dec.action == g2m::OomPreemptionPolicy::OomPreemptAction::EvictAndRequeue) {
                for (size_t i = 0; i < running.size(); ++i) {
                    if (running[i].uid == dec.victim_req_uid) {
                        SimReq v = running[i];
                        running.erase(running.begin() + std::ptrdiff_t(i));
                        used_frames -= v.pages;
                        release_slot_checked(v.dp_rank, v.slot);
                        v.dp_rank = -1;
                        v.slot = -1;
                        v.is_prefilling = true;
                        v.enqueue_seq = next_seq++;
                        waiting.push_front(v);
                        ++preempted;
                        break;
                    }
                }
            } else if (dec.action == g2m::OomPreemptionPolicy::OomPreemptAction::TerminateLoneLength) {
                SimReq v = running.front();
                running.erase(running.begin());
                used_frames -= v.pages;
                release_slot_checked(v.dp_rank, v.slot);
                ++completed;
            }
        }

        // Dispatch a poisoned StepFrameControl exercising C1 / DP(B=4,6,8,12,16) / Tree / Hybrid.
        static constexpr g2m::StepFrameKind kModes[5] = {
            g2m::StepFrameKind::SpecDecodeC1,
            g2m::StepFrameKind::SpecDecodeDp,
            g2m::StepFrameKind::HybridStep,
            g2m::StepFrameKind::PrefillDpWave,
            g2m::StepFrameKind::PrefillSlice,
        };
        const g2m::StepFrameKind kind = kModes[step % 5u];
        const bool is_tree = (kind == g2m::StepFrameKind::SpecDecodeC1 && rng.chance(1, 3));
        std::memset(static_cast<void*>(&ctrl), 0xA5, sizeof(ctrl));
        ctrl.reset_for(kind, step, kDpGroups, is_tree);
        res.reset();
        if (ctrl.hdr.is_tree != (is_tree ? 1u : 0u) || ctrl.hdr.frame_seq != step) ++stale_leaks;
        if (kind == g2m::StepFrameKind::SpecDecodeDp) {
            static constexpr int kBatchSet[5] = {4, 6, 8, 12, 16};
            ctrl.body.dec_dp.b_local = kBatchSet[step % 5u];
            if (ctrl.body.dec_dp.use_batch_tree != 0u) ++stale_leaks;
        }

        // Advance active requests (prefill -> decode -> emit -> finish/park).
        for (size_t i = 0; i < running.size();) {
            SimReq& rq = running[i];
            const uint64_t age = step - rq.start_step;
            if (age > max_wait) max_wait = age;
            if (age > 4000u) ++livelocks;
            if (rq.is_prefilling) {
                rq.is_prefilling = false;
                skew.prefill_steps[size_t(rq.dp_rank)].fetch_add(1, std::memory_order_relaxed);
                ++i;
                continue;
            }
            const int emit = std::min(rng.range(1, 3), rq.target_gen - rq.gen_so_far);
            const int prev_emitted = rq.emitted_len;
            rq.gen_so_far += emit;
            if (rq.gen_so_far > rq.emitted_len) {
                rq.emitted_len = rq.gen_so_far;
            }
            if (rq.emitted_len < prev_emitted) ++dup_emitted;
            skew.decode_steps[size_t(rq.dp_rank)].fetch_add(1, std::memory_order_relaxed);
            if (rq.gen_so_far >= rq.target_gen) {
                SimReq done = rq;
                running.erase(running.begin() + std::ptrdiff_t(i));
                skew.completed_reqs[size_t(done.dp_rank)].fetch_add(1, std::memory_order_relaxed);
                ++completed;
                if (!draining && parked.size() < 4 && !done.has_io && rng.chance(1, 3)) {
                    done.in_park = true;
                    parked.push_back(done);
                    parked_frames += done.pages;
                } else {
                    used_frames -= done.pages;
                    release_slot_checked(done.dp_rank, done.slot);
                }
            } else {
                ++i;
            }
        }
        if (draining && waiting.empty() && running.empty() && parked.empty() &&
            active_offloads == 0u) {
            break;
        }
    }

    // Final idle conservation check (NC-2).
    int live_slots = 0;
    for (const auto& row : slot_owner) {
        for (int owner : row) {
            if (owner != -1) ++live_slots;
        }
    }
    g2m::AdmissionGuard::SchedulerIdleAuditInput ai{};
    ai.active_requests = int(running.size());
    ai.pending_requests = int(waiting.size());
    ai.has_active_prefill = false;
    ai.active_slots_total = live_slots;
    ai.park_pending_slots_total = int(parked.size());
    ai.active_leases = active_offloads;
    ai.expected_parked_leases = 0;
    ai.active_pins = war_q.pending_offload_count();
    ai.kv_pool_used_frames = used_frames;
    ai.kv_pool_parked_frames = parked_frames;
    ai.stage_borrowed_frames = 0;
    const auto audit = g2m::AdmissionGuard::audit_idle_conservation(ai);
    const auto cskew = skew.snapshot_completed_skew(kDpGroups);

    std::printf(
        "[SIM] steps=10000 completed=%llu preempted=%llu parked_reclaims=%llu cancelled=%llu "
        "war_defers=%llu max_wait=%llu completed_skew=%.3f war_races=%llu dup=%llu stale=%llu "
        "livelocks=%llu idle_checked=%d idle_err=0x%x\n",
        static_cast<unsigned long long>(completed), static_cast<unsigned long long>(preempted),
        static_cast<unsigned long long>(parked_reclaims),
        static_cast<unsigned long long>(cancelled), static_cast<unsigned long long>(war_defers),
        static_cast<unsigned long long>(max_wait), cskew.skew_ratio,
        static_cast<unsigned long long>(war_races), static_cast<unsigned long long>(dup_emitted),
        static_cast<unsigned long long>(stale_leaks), static_cast<unsigned long long>(livelocks),
        audit.idle_checked ? 1 : 0, audit.error_mask);

    check(war_races == 0 && dup_emitted == 0 && stale_leaks == 0 && livelocks == 0 &&
              audit.idle_checked && audit.error_mask == 0u && completed > 1000u,
          "RL-P2-2: 10,000-step multi-mode chaos sim (0 WAR/dup/stale/livelock/leak)");
}

void test_p2_route2a_defect_regressions() {
    // 1. Compact StepFrameControl (<= 4 KiB) + active_slot_mask bitmask
    {
        g2m::StepFrameControl ctrl{};
        ctrl.reset_for(g2m::StepFrameKind::SpecDecodeDp, 7u, 8u, false);
        ctrl.body.dec_dp.set_slot_active(3, 17);
        ctrl.body.dec_dp.set_slot_active(7, 63);
        const bool ok = (sizeof(g2m::StepFrameControl) <= 4096u) &&
                        ctrl.body.dec_dp.slot_active(3, 17) &&
                        ctrl.body.dec_dp.slot_active(7, 63) &&
                        !ctrl.body.dec_dp.slot_active(3, 16) &&
                        !ctrl.body.dec_dp.slot_active(8, 0);
        check(ok, "P2-Route2A: compact StepFrameControl (<=4KiB) + active_slot_mask bitmask");
    }

    // 2. OOM Option-A Bug #1: 8c strict target_dp_rank isolation
    {
        using Action = g2m::OomPreemptionPolicy::OomPreemptAction;
        using View = g2m::OomPreemptionPolicy::RunningSlotView;
        g2m::OomPreemptionPolicy pol{};
        View views[4] = {
            {0, 0, 1, 10, 100, 5, 4, false, false, false},
            {1, 0, 2, 99, 100, 0, 8, true, false, false},   // newest prefill, WRONG rank
            {3, 0, 3, 20, 100, 5, 4, false, false, false},  // rank 3 older
            {3, 1, 4, 30, 100, 2, 4, false, false, false},  // rank 3 newer
        };
        const auto d_r3 = pol.evaluate(views, 4, 0, 2, 0, 100, /*target_dp_rank=*/3);
        // Only 1 slot on rank 2 even though ranks 0/1/3 have other slots -> TerminateLoneLength!
        View views_lone[3] = {
            {0, 0, 1, 10, 100, 5, 4, false, false, false},
            {1, 0, 2, 99, 100, 0, 8, true, false, false},
            {2, 0, 5, 15, 100, 5, 4, false, false, false},
        };
        const auto d_lone_r2 = pol.evaluate(views_lone, 3, 0, 2, 0, 101, /*target_dp_rank=*/2);
        check(d_r3.action == Action::EvictAndRequeue && d_r3.victim_dp_rank == 3 &&
                  d_r3.victim_slot == 1 && d_r3.victim_req_uid == 4 &&
                  d_lone_r2.action == Action::TerminateLoneLength,
              "P2-OOM#1: target_dp_rank strictly isolates multi-DP victim selection & lone termination");
    }

    // 3. OOM Option-A Bug #2/#3: Guided FSM deprioritization + single-source emitted_tokens continuity
    {
        using Action = g2m::OomPreemptionPolicy::OomPreemptAction;
        using View = g2m::OomPreemptionPolicy::RunningSlotView;
        g2m::OomPreemptionPolicy pol{};
        View guided_vs_plain[2] = {
            {0, 0, 10, 10, 100, 5, 4, false, false, false},  // older, non-guided
            {0, 1, 11, 50, 100, 5, 4, false, false, true},   // newer, active Guided FSM
        };
        const auto d_g = pol.evaluate(guided_vs_plain, 2, 0, 2, 0, 200, 0);
        // Single-source emitted_tokens includes last_tok (tok 502): prompt + [500, 501, 502]
        const auto rc = g2m::OomPreemptionPolicy::build_recompute_state({10, 20, 30}, {500, 501, 502}, 3);
        // Double OOM preemption: original prompt length stays immutable (=3), while recompute_prompt grows monotonically!
        const auto rc2 = g2m::OomPreemptionPolicy::build_recompute_state(rc.recompute_prompt, {503, 504}, 5);
        const bool orig_immutable_ok =
            (rc2.recompute_prompt == std::vector<int32_t>({10, 20, 30, 500, 501, 502, 503, 504})) &&
            (rc2.preempted_generated_count == 2u) &&
            (rc2.emitted_len_watermark == 5u);
        check(d_g.action == Action::EvictAndRequeue && d_g.victim_req_uid == 10 &&
                  rc.recompute_prompt == std::vector<int32_t>({10, 20, 30, 500, 501, 502}) &&
                  rc.preempted_generated_count == 3u && orig_immutable_ok,
              "P2-OOM#2/#3: prefers non-guided victim over active Guided FSM & keeps emitted last_tok across double preempt");
    }

    // 4. PrefixWarQueue ABA generation guard
    {
        g2m::PrefixWarQueue q{};
        const uint64_t t1 = q.begin_offload(0, 2, 0xCAFE, /*generation=*/1);
        const bool defer_ok = !q.request_recycle_slot(0, 2, /*generation=*/1);
        // Slot (0, 2) is forcibly hard-released & reallocated to generation=2 before t1 completes:
        q.invalidate_stale_recycles(0, 2, /*current_generation=*/2);
        const bool c1 = q.complete_offload(t1);
        const auto rec = q.drain_ready_recycles();
        check(defer_ok && c1 && rec.empty(),
              "P2-WAR-ABA: stale generation recycle invalidated before slot reuse");
    }

    // 5. YocoTailCoalescer algebraic deadness fix (real yoco_start with remaining=256, prompt_total=4096)
    {
        g2m::YocoTailCoalescer yc{};
        g2m::YocoTailCoalescer::RankState st[4]{};
        // Rank 0 reached yoco_start = ((4096 - 256) / 256) * 256 = 3840 -> remaining = 256!
        st[0].active = true;
        st[0].at_yoco_boundary = true;
        st[0].remaining = 256;
        st[0].prompt_total = 4096;
        // Ranks 1..3 still encoding long prompts (ready_cnt=1 < ceil(4/2)=2)
        for (int rr = 1; rr < 4; ++rr) {
            st[rr].active = true;
            st[rr].at_yoco_boundary = false;
            st[rr].remaining = 1280;
            st[rr].prompt_total = 4096;
        }
        const auto dec_hold = yc.evaluate(st, 4);
        // Contrast: genuine short prompt (prompt_total=384 <= 512) MUST bypass immediately!
        g2m::YocoTailCoalescer yc_short{};
        st[0].prompt_total = 384;
        const auto dec_short = yc_short.evaluate(st, 4);
        check(!dec_hold.allow_yoco_tail && dec_hold.held_ranks == 1 &&
                  (dec_hold.rank_hold_mask & 1ull) != 0ull && dec_short.allow_yoco_tail,
              "P2-YocoCoalescer: holds long-prompt rank at yoco_start (rem=256, tot=4096) & bypasses short (tot=384)");
    }

    // 6. PdCoexistenceController throughput profile disables pause-halving feedback (target_pause_ms=0)
    {
        g2m::PdCoexistenceController ctl_tp{};
        ctl_tp.cost_cal.observe(4096, 0.250);  // 250ms per 4K slice
        g2m::PdCoexistenceController::Input in{};
        in.active_decode = 8;
        in.pending_prefill = 4;
        in.hybrid_enabled = false;
        in.base_active_slice_toks = 4096;
        in.min_macro_slice_toks = 1024;
        in.target_pause_ms = 0;  // throughput profile
        const auto d_tp = ctl_tp.evaluate(in);

        g2m::PdCoexistenceController ctl_int{};
        ctl_int.cost_cal.observe(4096, 0.250);
        in.target_pause_ms = 90;  // interactive profile
        const auto d_int = ctl_int.evaluate(in);
        check(d_tp.macro_slice_toks == 4096 && d_int.macro_slice_toks < 4096,
              "P2-PdCoex: target_pause_ms=0 preserves full 4096 slice vs interactive halving");
    }
}

}  // namespace

int main() {
    test_step_frame_abi_and_zero_stale();
    test_nested_frame_result_capture();
    test_lazy_park_throughput_ttl();
    test_admission_watermark();
    test_oom_preemption_option_a();
    test_prefix_war_queue();
    test_dp_skew_telemetry();
    test_exhaustive_truth_table_13824();
    test_chaos_simulator_10000_steps();
    test_p2_route2a_defect_regressions();
    std::printf("test_control_plane summary: failures=%d\n", g_failures);
    return (g_failures == 0) ? 0 : 1;
}
