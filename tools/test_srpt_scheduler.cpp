// L0 Pure-CPU Unit Tests for 4C-Serve Item 3 + FG3a (HoL Prefill Bypass + Starvation-Free SRPT).
#include "g2m/serving_control_laws.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/serving_prefill_scheduler.hpp"
#include "g2m/unified_scheduler_policy.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <vector>

using namespace g2m;

namespace {

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
        std::fflush(stderr); \
        std::exit(1); \
    } \
} while (0)

void test_srpt_ordering_mixed_deltas_and_cache_hits() {
    PrefillSrptConfig cfg;
    cfg.bypass_max_delta = 256;
    cfg.aging_sec = 15.0;
    cfg.overdue_slice_patience = 8;

    // Mixed arrival order:
    //   0: 100K cold (delta=100000)
    //   1: 4000 cold (delta=4000)
    //   2: 50K prompt with 49.9K Radix hit (delta=100!)
    //   3: 512 cold (delta=512)
    //   4: 64 cold (delta=64)
    //   5: 4000 prompt with 3936 Parked hit (delta=64, ties with #4 -> larger cached hit wins!)
    std::vector<PrefillCandidate> cands(6);
    cands[0] = {0, 1, 100000, 0,     1.0, 0, false, false, false, false, true, true};
    cands[1] = {1, 2, 4000,   0,     0.9, 0, false, false, false, false, true, true};
    cands[2] = {2, 3, 50000,  49900, 0.8, 0, false, false, false, true,  true, true};
    cands[3] = {3, 4, 512,    0,     0.7, 0, false, false, false, false, true, true};
    cands[4] = {4, 5, 64,     0,     0.6, 0, false, false, false, false, true, true};
    cands[5] = {5, 6, 4000,   3936,  0.5, 0, false, false, false, true,  true, true};

    size_t overdue_cnt = 99;
    const auto ord = PrefillSrptPolicy::order_pending_srpt(cands, cfg, nullptr, 256, &overdue_cnt);
    REQUIRE(overdue_cnt == 0);
    REQUIRE(ord.size() == 6);
    // Expected SRPT order: #5 (delta=64, hit=3936), #4 (delta=64, hit=0), #2 (delta=100), #3 (delta=512), #1 (4000), #0 (100000)
    REQUIRE(ord[0] == 5);
    REQUIRE(ord[1] == 4);
    REQUIRE(ord[2] == 2);
    REQUIRE(ord[3] == 3);
    REQUIRE(ord[4] == 1);
    REQUIRE(ord[5] == 0);

    // Prefix-aware LCP clustering MUST keep same-tier peers adjacent without letting a 100K prompt
    // sharing a 512-token system prompt jump ahead of a 256-token prompt!
    std::vector<PrefillCandidate> lcp_cands(4);
    lcp_cands[0] = {0, 1, 100000, 0, 0.1, 0, false, false, false, false, true, true};  // shares 512 prefix with #1!
    lcp_cands[1] = {1, 2, 300,    0, 0.1, 0, false, false, false, false, true, true};  // shortest
    lcp_cands[2] = {2, 3, 450,    0, 0.1, 0, false, false, false, false, true, true};  // disjoint prefix
    lcp_cands[3] = {3, 4, 500,    0, 0.1, 0, false, false, false, false, true, true};  // shares 512 prefix with #1, same tier!
    auto lcp_fn = [](size_t a, size_t b) -> int {
        if ((a == 1 && b == 0) || (a == 0 && b == 1)) return 512;
        if ((a == 1 && b == 3) || (a == 3 && b == 1)) return 300;
        return 0;
    };
    const auto lord = PrefillSrptPolicy::order_pending_srpt(lcp_cands, cfg, lcp_fn, 256);
    REQUIRE(lord.size() == 4);
    REQUIRE(lord[0] == 1);  // shortest (300)
    REQUIRE(lord[1] == 3);  // LCP peer in same work tier (500 <= max(600, 812)) pulled ahead of disjoint 450
    REQUIRE(lord[2] == 2);  // 450 before 100K!
    REQUIRE(lord[3] == 0);  // 100K MUST stay last despite 512-tok shared system prompt!
    std::printf("[PASS] test_srpt_ordering_mixed_deltas_and_cache_hits\n");
}

void test_starvation_free_dual_aging() {
    PrefillSrptConfig cfg;
    cfg.bypass_max_delta = 256;
    cfg.aging_sec = 15.0;
    cfg.overdue_slice_patience = 4;

    // 1. Wall-clock aging: 100K request waiting 15.1s beats fresh 64-tok request; two aged requests go FIFO!
    {
        std::vector<PrefillCandidate> cands(3);
        cands[0] = {0, 10, 100000, 0, 15.1, 0, false, false, false, false, true, true};
        cands[1] = {1, 5,  80000,  0, 16.0, 0, false, false, false, false, true, true};
        cands[2] = {2, 20, 64,     0, 0.1,  0, false, false, false, false, true, true};
        size_t overdue_cnt = 0;
        const auto ord = PrefillSrptPolicy::order_pending_srpt(cands, cfg, nullptr, 256, &overdue_cnt);
        REQUIRE(overdue_cnt == 2);
        REQUIRE(ord[0] == 1);  // older enqueue_seq=5 FIFO first
        REQUIRE(ord[1] == 0);  // enqueue_seq=10 second
        REQUIRE(ord[2] == 2);  // fresh short request after both aged requests
    }

    // 2. Gaudium FG3a skip-patience aging: continuous flood of short requests at waited_sec=0.1s
    //    MUST promote the long request once passed_over_count reaches overdue_slice_patience=4!
    {
        std::vector<int> passed_over = {0, 0, 0};
        std::vector<uint64_t> seqs = {1, 100, 101};
        std::vector<uint8_t> admitted = {0, 1, 0};
        for (int wave = 0; wave < 4; ++wave) {
            PrefillSrptPolicy::record_passed_over(passed_over, seqs, admitted);
        }
        REQUIRE(passed_over[0] == 4);
        REQUIRE(passed_over[2] == 0);  // seq 101 is newer than admitted seq 100, not bypassed!

        std::vector<PrefillCandidate> cands(2);
        cands[0] = {0, 1,   100000, 0, 0.5, passed_over[0], false, false, false, false, true, true};
        cands[1] = {1, 200, 64,     0, 0.1, 0,              false, false, false, false, true, true};
        REQUIRE(PrefillSrptPolicy::is_overdue(cands[0], cfg));
        REQUIRE(!PrefillSrptPolicy::is_overdue(cands[1], cfg));
        const auto ord = PrefillSrptPolicy::order_pending_srpt(cands, cfg);
        REQUIRE(ord[0] == 0);  // Promoted long request wins despite delta=100K vs 64!
        REQUIRE(ord[1] == 1);
    }
    std::printf("[PASS] test_starvation_free_dual_aging\n");
}

void test_hol_bypass_under_100k_active_prefill_and_guards() {
    PrefillSrptConfig cfg;
    cfg.bypass_max_delta = 256;
    cfg.aging_sec = 15.0;
    cfg.max_bypasses_per_long = 3;
    cfg.overdue_slice_patience = 8;

    // Pending queue while a 100K cold request is actively chunking in `active_prefill`:
    //   0: 40K cold (delta=40000) -> NOT eligible
    //   1: 32K prompt with 31936 Radix hit (delta=64, valid cache hit) -> ELIGIBLE
    //   2: 8K prompt with 7744 Parked hit (delta=256, exact boundary) -> ELIGIBLE
    //   3: 8K prompt with 7743 Parked hit (delta=257, over threshold) -> NOT eligible
    //   4: 128 cold short prompt (delta=128 <= 256, no cache needed) -> ELIGIBLE
    //   5: 64 prompt with VL spans -> NOT eligible (never route VL through batch prefill!)
    //   6: 64 prompt with prompt_logprobs -> NOT eligible
    //   7: 64 prompt cancelled -> NOT eligible
    //   8: 64 prompt failing 4B KV admission_ok=false -> NOT eligible
    //   9: 64 prompt exceeding seq_cap -> NOT eligible
    //  10: 500 prompt with 400 hit (delta=100) but has_valid_cache_hit=false (e.g. non-full-40l) -> NOT eligible!
    //  11: 100 cold short prompt (delta=100) -> ELIGIBLE (4th eligible, tests quota cap=3!)
    std::vector<PrefillCandidate> pending = {
        {0,  1,  40000, 0,     2.0, 0, false, false, false, false, true,  true},
        {1,  2,  32000, 31936, 0.5, 0, false, false, false, true,  true,  true},
        {2,  3,  8000,  7744,  0.4, 0, false, false, false, true,  true,  true},
        {3,  4,  8000,  7743,  0.4, 0, false, false, false, true,  true,  true},
        {4,  5,  128,   0,     0.3, 0, false, false, false, false, true,  true},
        {5,  6,  64,    0,     0.3, 0, false, false, true,  false, true,  true},
        {6,  7,  64,    0,     0.3, 0, false, true,  false, false, true,  true},
        {7,  8,  64,    0,     0.3, 0, true,  false, false, false, true,  true},
        {8,  9,  64,    0,     0.3, 0, false, false, false, false, true,  false},
        {9,  10, 64,    0,     0.3, 0, false, false, false, false, false, true},
        {10, 11, 500,   400,   0.3, 0, false, false, false, false, true,  true},
        {11, 12, 100,   0,     0.2, 0, false, false, false, false, true,  true},
    };

    // Select with avail_slots=8, bypasses_since_active_slice=0 -> quota caps at 3, ordered by SRPT!
    const auto plan = PrefillSrptPolicy::select_hol_bypasses(pending, cfg, /*avail_slots=*/8,
                                                             /*bypasses_since_active_slice=*/0);
    REQUIRE(!plan.blocked_by_quota);
    REQUIRE(plan.selected_indices.size() == 3);
    REQUIRE(plan.selected_indices[0] == 1);   // delta=64
    REQUIRE(plan.selected_indices[1] == 11);  // delta=100
    REQUIRE(plan.selected_indices[2] == 4);   // delta=128 (256-delta #2 waits for next slice!)

    // Quota exhausted (3/3): MUST block further bypasses until active_prefill runs its slice!
    const auto plan_q = PrefillSrptPolicy::select_hol_bypasses(pending, cfg, 8, 3);
    REQUIRE(plan_q.selected_indices.empty());
    REQUIRE(plan_q.blocked_by_quota);

    // active_prefill overdue -> MUST pause bypasses so active_prefill drains!
    const auto plan_ap = PrefillSrptPolicy::select_hol_bypasses(pending, cfg, 8, 0, /*active_prefill_overdue=*/true);
    REQUIRE(plan_ap.selected_indices.empty());
    REQUIRE(plan_ap.blocked_by_active_overdue);

    // Aged pending request blocked by KV/host pressure -> MUST pause bypasses!
    const auto plan_aged = PrefillSrptPolicy::select_hol_bypasses(pending, cfg, 8, 0, false, /*aged_blocked=*/true);
    REQUIRE(plan_aged.selected_indices.empty());
    REQUIRE(plan_aged.blocked_by_aged_pressure);

    // Disabled via CLI (--prefill-bypass-max-delta 0) -> never bypasses
    PrefillSrptConfig cfg_off = cfg;
    cfg_off.bypass_max_delta = 0;
    const auto plan_off = PrefillSrptPolicy::select_hol_bypasses(pending, cfg_off, 8, 0);
    REQUIRE(plan_off.selected_indices.empty());

    std::printf("[PASS] test_hol_bypass_under_100k_active_prefill_and_guards\n");
}

void test_lazy_park_pin_isolation_and_mixed_simulation() {
    // Verify LazyParkTable strictly isolates `pinned_prefill_slot` (active_prefill->s) during HoL bypasses!
    LazyParkTable lpt;
    lpt.init(/*num_slots=*/8, /*throughput=*/false, /*match_align=*/2);
    const uint64_t t0 = 10000000000ull;

    // Slot 0 = active_prefill (100K cold, pinned!)
    lpt.mark_active(0, t0);
    // Slots 1..2 = decoding active
    lpt.mark_active(1, t0);
    lpt.mark_active(2, t0);
    // Slot 3 = Parked with 1024-tok prompt [1..1024]
    ParkedSlotMeta pm;
    pm.committed_tokens.resize(1024);
    for (int i = 0; i < 1024; ++i) pm.committed_tokens[size_t(i)] = i + 1;
    pm.committed_len = 1024;
    pm.pages_reserved = 1;
    lpt.enter_park_pending(3, pm, t0);
    (void)lpt.plan_compaction(t0 + LazyParkTable::kParkGraceNs + 1, /*pinned=*/0, true);
    REQUIRE(lpt.phase(3) == SlotPhase::Parked);

    // Also place a Parked slot at slot 0 check: slot 0 is Active & pinned, must NEVER be picked as victim or moved!
    const int vic = lpt.pick_evict_victim(t0 + 5000000000ull, /*protect=*/-1, /*pinned=*/0);
    REQUIRE(vic == 3);
    int disp_src = -1, disp_dst = -1;
    const int new_s = lpt.find_slot_for_new_active(/*pinned=*/0, disp_src, disp_dst);
    REQUIRE(new_s != 0 && new_s >= 3);
    REQUIRE(disp_src != 0 && disp_dst != 0);

    // Discrete-event simulation: 4 decoding + 1x100K active_prefill + 3xpartial hits (64/256/4000) + cancel mid-flight!
    PrefillSrptConfig cfg;
    cfg.bypass_max_delta = 256;
    cfg.aging_sec = 15.0;
    cfg.max_bypasses_per_long = 2;
    cfg.overdue_slice_patience = 4;

    struct SimReq {
        uint64_t id;
        int prompt_len;
        int cached_len;
        int rem;
        bool valid_hit;
        bool cancelled = false;
        int passed_over = 0;
        double enqueued_s = 0.0;
        int finished_step = -1;
    };

    std::vector<SimReq> pending = {
        {2, 20000, 19936, 64,   true,  false, 0, 0.0, -1},  // short Radix hit -> should bypass immediately!
        {3, 20000, 19744, 256,  true,  false, 0, 0.0, -1},  // short Parked hit -> should bypass immediately!
        {4, 20000, 16000, 4000, true,  false, 0, 0.0, -1},  // 4K delta -> waits for 100K active_prefill
        {5, 128,   0,     128,  false, true,  0, 0.0, -1},  // cancelled before bypass -> cleanly pruned!
    };
    int ap_rem = 100000;
    int active_slots = 4;
    const int max_slots = 8;
    int bypasses_since_slice = 0;
    int bypassed_active_rem[2] = {-1, -1};
    uint64_t bypassed_id[2] = {0, 0};
    int ap_done_step = -1;

    for (int step = 1; step <= 250; ++step) {
        // 1. HoL bypass admission while active_prefill is in flight
        if (ap_rem > 0 && active_slots < max_slots && !pending.empty()) {
            std::vector<PrefillCandidate> cands;
            for (size_t i = 0; i < pending.size(); ++i) {
                PrefillCandidate c;
                c.index = i;
                c.enqueue_seq = pending[i].id;
                c.prompt_len = pending[i].prompt_len;
                c.cached_prefix_len = pending[i].cached_len;
                c.waited_sec = double(step) * 0.1 - pending[i].enqueued_s;
                c.passed_over_count = pending[i].passed_over;
                c.cancelled = pending[i].cancelled;
                c.has_valid_cache_hit = pending[i].valid_hit;
                cands.push_back(c);
            }
            const auto bp = PrefillSrptPolicy::select_hol_bypasses(
                cands, cfg, max_slots - active_slots, bypasses_since_slice);
            std::vector<uint8_t> picked(pending.size(), 0u);
            for (size_t idx : bp.selected_indices) {
                picked[idx] = 1u;
                for (int bs = 0; bs < 2; ++bs) {
                    if (bypassed_active_rem[bs] < 0) {
                        bypassed_active_rem[bs] = pending[idx].rem;
                        bypassed_id[bs] = pending[idx].id;
                        ++active_slots;
                        ++bypasses_since_slice;
                        break;
                    }
                }
            }
            // Remove bypassed & cancelled entries
            std::vector<SimReq> next_p;
            for (size_t i = 0; i < pending.size(); ++i) {
                if (!picked[i] && !pending[i].cancelled) next_p.push_back(pending[i]);
            }
            pending.swap(next_p);
        }
        // 2. Advance active_prefill by 1 slice (1024 tokens) & reset bypass quota
        if (ap_rem > 0) {
            ap_rem = std::max(0, ap_rem - 1024);
            bypasses_since_slice = 0;
            if (ap_rem == 0) ap_done_step = step;
        }
        // 3. Advance bypassed short-tail requests in decode batch (6 tokens/step * 4 burst steps = 24 toks/iter)
        for (int bs = 0; bs < 2; ++bs) {
            if (bypassed_active_rem[bs] > 0) {
                bypassed_active_rem[bs] -= 24;
                if (bypassed_active_rem[bs] <= 0) {
                    bypassed_active_rem[bs] = -1;
                    --active_slots;
                    // Verify BOTH bypassed short requests finish LONG before 100K active_prefill finishes (~step 98)!
                    REQUIRE(bypassed_id[bs] == 2 || bypassed_id[bs] == 3);
                    REQUIRE(step < 20);
                    REQUIRE(ap_done_step < 0);
                }
            }
        }
    }
    REQUIRE(ap_done_step > 0 && ap_done_step <= 100);
    REQUIRE(active_slots == 4);
    REQUIRE(pending.size() == 1 && pending[0].id == 4);  // 4K delta waits cleanly without HoL corruption
    std::printf("[PASS] test_lazy_park_pin_isolation_and_mixed_simulation (100K ap_done_step=%d, short bypasses done < step 20)\n",
                ap_done_step);
}

void test_cli_flags_zero_env() {
    ServerArgs a{};
    int rc = 0;
    const char* av[] = {
        "g2m_server",
        "--prefill-bypass-max-delta", "512",
        "--prefill-aging-sec", "20",
        "--prefill-bypass-quota", "6",
    };
    REQUIRE(parse_server_args(int(sizeof(av) / sizeof(av[0])), const_cast<char**>(av), a, rc));
    REQUIRE(rc == 0);
    REQUIRE(a.prefill_bypass_max_delta == 512);
    REQUIRE(a.prefill_aging_sec == 20);
    REQUIRE(a.prefill_bypass_quota == 6);

    // Invalid value must fail closed with rc=2!
    ServerArgs bad{};
    int bad_rc = 0;
    const char* av_bad[] = {"g2m_server", "--prefill-bypass-max-delta", "-5"};
    REQUIRE(!parse_server_args(3, const_cast<char**>(av_bad), bad, bad_rc));
    REQUIRE(bad_rc == 2);
    std::printf("[PASS] test_cli_flags_zero_env\n");
}

void test_w35_s3_batch_delta_and_5s_aging_and_timing() {
    // 1. Default bypass_max_delta raised to 512 (covering 256-aligned Radix tails & tool prompts)
    //    while preserving 15s aging_sec so 100K cold prefills (~6s compute) never prematurely trip ap_overdue!
    ServerArgs def_args{};
    PrefillSrptConfig def_cfg{};
    REQUIRE(def_args.prefill_aging_sec == 15);
    REQUIRE(def_cfg.aging_sec == 15.0);
    REQUIRE(def_args.prefill_bypass_max_delta == 512);
    REQUIRE(def_cfg.bypass_max_delta == 512);

    // 2. d=131 / d=200 / d=274 / d=498 / d=512 MUST all be HoL-bypass eligible (closing legacy 128/256 cliffs!)
    std::vector<PrefillCandidate> cands = {
        {0, 1, 160000, 0,     1.0, 0, false, false, false, false, true, true},  // stg=1 cold 160K
        {1, 2, 16515,  16384, 0.2, 0, false, false, false, true,  true, true},  // d=131
        {2, 3, 1810,   1536,  0.2, 0, false, false, false, true,  true, true},  // d=274 (256-aligned Radix tail!)
        {3, 4, 498,    0,     0.2, 0, false, false, false, false, true, true},  // d=498 (fresh tool-schema prompt!)
        {4, 5, 25088,  24576, 0.2, 0, false, false, false, true,  true, true},  // d=512 (exact boundary)
        {5, 6, 25089,  24576, 0.2, 0, false, false, false, true,  true, true},  // d=513 (over threshold)
    };
    const auto bp = PrefillSrptPolicy::select_hol_bypasses(cands, def_cfg, /*avail_slots=*/8, 0);
    REQUIRE(bp.selected_indices.size() == 4);
    REQUIRE(bp.selected_indices[0] == 1);  // d=131
    REQUIRE(bp.selected_indices[1] == 2);  // d=274
    REQUIRE(bp.selected_indices[2] == 3);  // d=498
    REQUIRE(bp.selected_indices[3] == 4);  // d=512

    // 3. stg=0 (<64K) vs stg=1 (>=64K) anti-starvation & unified CL-2 defer bound (supports custom override + 15s default)
    PcieBackpressureController cl2;
    cl2.active = true;
    REQUIRE(cl2.should_defer_long_request(131072, 4.9, 5.0) == true);
    REQUIRE(cl2.should_defer_long_request(131072, 5.0, 5.0) == false);
    REQUIRE(cl2.should_defer_long_request(32768,  1.0, 5.0) == false);  // <64K NEVER CL-2 deferred!
    // Default parameter preserves kMaxDeferSec = 15.0
    REQUIRE(cl2.should_defer_long_request(131072, 14.9) == true);
    REQUIRE(cl2.should_defer_long_request(131072, 15.0) == false);

    // 4. Zero-blind-spot TTFT accounting: ttft == queue_wait + restore + stage_upload + post_restore_gap + tail_prefill
    {
        const uint64_t ttft = 1234567ull;
        const uint64_t qw   = 400000ull;
        const uint64_t rst  = 150000ull;
        const uint64_t up   = 80000ull;
        const uint64_t pf   = 590000ull;
        const uint64_t gap  = compute_post_restore_gap_us(ttft, qw, rst, up, pf);
        REQUIRE(gap == 14567ull);
        REQUIRE(qw + rst + up + gap + pf == ttft);
        // Underflow-safe clamp to 0 when sum of sub-components slightly exceeds ttft due to clock rounding
        REQUIRE(compute_post_restore_gap_us(1000ull, 500ull, 400ull, 200ull, 100ull) == 0ull);
    }
    std::printf("[PASS] test_w35_s3_batch_delta_and_5s_aging_and_timing\n");
}

void test_w49_s9_batch_pf_cap_48_and_exhaustive_router_truth_table() {
    REQUIRE(StepPlanRouter::kDpIsPrefillMaxDelta == 48);
    REQUIRE(StepPlanRouter::kOneShotMaxDelta == 512);

    // Full Cartesian grid covering every (delta x aligned x stage x source x active_decode x topology x ap_busy x hybrid x dp_wave).
    const int deltas[] = {1, 16, 48, 49, 64, 128, 256, 512, 513, 2048, 4096, 8192};
    const bool aligned_opts[] = {false, true};
    const bool stage_opts[] = {false, true};  // false -> prompt_len <= 64K; true -> prompt_len > 64K
    const StepPlanRouter::PrefillSource sources[] = {
        StepPlanRouter::PrefillSource::Cold,
        StepPlanRouter::PrefillSource::RadixFull40L,
        StepPlanRouter::PrefillSource::RadixPartial,
        StepPlanRouter::PrefillSource::Parked,
    };
    const int dec_opts[] = {0, 2, 12};
    const StepPlanRouter::TopologyKind topos[] = {
        StepPlanRouter::TopologyKind::SingleDp4c,
        StepPlanRouter::TopologyKind::Dp2Tp4_8c,
        StepPlanRouter::TopologyKind::Dp8Ep8_8c,
    };

    size_t cases_checked = 0;
    for (int delta : deltas) {
        for (bool aligned : aligned_opts) {
            for (bool needs_stage : stage_opts) {
                for (auto src : sources) {
                    // Cold has cached_len == 0, so needs_stage is only physically meaningful when delta > 64K;
                    // for Cold with needs_stage=true we test plen = 65536 + delta, clen = 0 (real delta > 64K).
                    int clen = 0;
                    int plen = delta;
                    if (src == StepPlanRouter::PrefillSource::Cold) {
                        if (needs_stage) {
                            plen = 65536 + delta;
                            clen = 0;
                        }
                    } else {
                        const int base_cache = needs_stage ? 65536 : 4096;
                        clen = aligned ? base_cache : (base_cache + 37);
                        plen = clen + delta;
                    }
                    const int eff_delta = plen - clen;
                    const bool eff_needs_stage = (plen > 65536);

                    for (int act_dec : dec_opts) {
                        for (auto topo : topos) {
                            for (int ap_b = 0; ap_b <= 1; ++ap_b) {
                                const bool ap_busy = (ap_b != 0);
                                for (int hyb = 0; hyb <= 1; ++hyb) {
                                    for (int dpw = 0; dpw <= 1; ++dpw) {
                                        StepPlanRouter::StepRouteInput in{};
                                        in.prompt_len = plen;
                                        in.cached_len = clen;
                                        in.decode_linear_cap = 65536;
                                        in.stage_max_seq = 1048576;
                                        in.has_stage = true;
                                        in.start_off_aligned_256 = aligned;
                                        in.source = src;
                                        in.active_decode = act_dec;
                                        in.topology = topo;
                                        in.active_prefill_busy = ap_busy;
                                        in.hybrid_batch_enabled = (hyb != 0);
                                        in.hybrid_n_pf_budget = (hyb != 0) ? 128 : 0;
                                        in.dp_wave_ready = (dpw != 0);
                                        in.est_itl_headroom_ms = 120.0;

                                        const auto dec = StepPlanRouter::route(in);
                                        ++cases_checked;

                                        // Hard Invariant 1 (S9): delta > 48 NEVER enters DpIsPrefillMicro!
                                        if (eff_delta > 48) {
                                            REQUIRE(dec.action != StepPlanRouter::StepRouteAction::DpIsPrefillMicro);
                                        }

                                        // Hard Invariant 8 (4c BOS precision): SingleDp4c Cold prompts (start_off==0)
                                        // NEVER enter DpIsPrefillMicro (prevents 6-token MXFP8 BOS KV compounding).
                                        if (topo == StepPlanRouter::TopologyKind::SingleDp4c &&
                                            src == StepPlanRouter::PrefillSource::Cold) {
                                            REQUIRE(dec.action != StepPlanRouter::StepRouteAction::DpIsPrefillMicro);
                                        }

                                        // Hard Invariant 2 (User ruling): >64K delta in (48,512] while ap_busy
                                        // MUST RejectBackToQueueSkipAp (set_hol_bypass_skip_ap=true), NEVER micro or stage!
                                        if (eff_needs_stage && ap_busy && eff_delta > 48 && eff_delta <= 512) {
                                            REQUIRE(dec.action == StepPlanRouter::StepRouteAction::RejectBackToQueueSkipAp);
                                            REQUIRE(dec.set_hol_bypass_skip_ap);
                                            REQUIRE(!dec.use_stage);
                                        }

                                        // Hard Invariant 3 (Single PrefillStage lock): active_prefill_busy NEVER leases stage or dummy!
                                        if (ap_busy) {
                                            REQUIRE(!dec.use_stage);
                                            REQUIRE(!dec.use_dummy_slot);
                                        }

                                        // Hard Invariant 4: 4c OneShotPrefillSlice while ap_busy MUST use zero-copy dp_buf!
                                        if (ap_busy && dec.action == StepPlanRouter::StepRouteAction::OneShotPrefillSlice) {
                                            REQUIRE(dec.use_dp_buf_zero_copy);
                                        }

                                        // Hard Invariant 5 (DP2xTP4 & DP8 mod-4): every DpHeteroWave bucket is %4==0 and capped.
                                        if (dec.action == StepPlanRouter::StepRouteAction::DpHeteroWave) {
                                            REQUIRE(dec.dp_bucket_len > 0);
                                            REQUIRE((dec.dp_bucket_len % 4) == 0);
                                            if (topo == StepPlanRouter::TopologyKind::Dp2Tp4_8c) {
                                                REQUIRE(dec.dp_bucket_len <= 256);
                                            }
                                        }

                                        // Hard Invariant 6 (yage #3): long Radix restore (>=16K) yields when active_decode > 0.
                                        const bool is_radix = (src == StepPlanRouter::PrefillSource::RadixFull40L ||
                                                               src == StepPlanRouter::PrefillSource::RadixPartial);
                                        REQUIRE(dec.yield_after_prefix_load == (is_radix && clen >= 16384 && act_dec > 0));

                                        // Hard Invariant 7 (yage #2): non-stage medium 1-shot enables no-cooldown harvest when headroom >= 80ms.
                                        if (dec.action == StepPlanRouter::StepRouteAction::OneShotPrefillSlice &&
                                            !dec.use_stage && eff_delta > 48 && eff_delta <= 512) {
                                            REQUIRE(dec.skip_cooldown_harvest_next);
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
    REQUIRE(cases_checked == 12u * 2u * 2u * 4u * 3u * 3u * 2u * 2u * 2u);

    // Explicit check: low ITL headroom (<80ms) disables no-cooldown harvest (Gate-9 safety!).
    {
        StepPlanRouter::StepRouteInput in{};
        in.prompt_len = 256;
        in.cached_len = 0;
        in.source = StepPlanRouter::PrefillSource::Cold;
        in.topology = StepPlanRouter::TopologyKind::SingleDp4c;
        in.est_itl_headroom_ms = 40.0;
        const auto dec = StepPlanRouter::route(in);
        REQUIRE(dec.action == StepPlanRouter::StepRouteAction::OneShotPrefillSlice);
        REQUIRE(!dec.skip_cooldown_harvest_next);
    }

    // Explicit check: VL spans and prompt_logprobs always force ChunkedActivePrefill (or DeferWaitStage if busy).
    {
        StepPlanRouter::StepRouteInput in{};
        in.prompt_len = 32;
        in.source = StepPlanRouter::PrefillSource::Cold;
        in.has_vl_spans = true;
        in.active_prefill_busy = false;
        REQUIRE(StepPlanRouter::route(in).action == StepPlanRouter::StepRouteAction::ChunkedActivePrefill);
        in.active_prefill_busy = true;
        REQUIRE(StepPlanRouter::route(in).action == StepPlanRouter::StepRouteAction::DeferWaitStage);
    }
    std::printf("[PASS] test_w49_s9_batch_pf_cap_48_and_exhaustive_router_truth_table (%zu grid cases)\n",
                cases_checked);
}

void test_w49_s10_adaptive_share_no_conflict_with_srpt_and_cl2() {
    // Verify SrptQueuePolicy facade preserves 15s aging and coordinates cleanly with S10 & CL-2.
    SrptQueuePolicy policy{};
    REQUIRE(policy.cfg.aging_sec == 15.0);
    REQUIRE(policy.cfg.bypass_max_delta == 512);

    AdaptivePrefillShareController s10{};
    AdaptivePrefillShareInput in{};
    in.base_share_pct = 50;
    in.active_decode = 6;
    in.pending_count = 1;
    in.ap_overdue = true;
    auto dec = s10.update(in);
    REQUIRE(dec.share_pct == 80);  // ap_overdue boosts prefill share to clear starvation!

    // When CL-2 engages simultaneously, CL-2 takes priority over ap_overdue so PCIe ring never stalls.
    in.pcie_bp_active = true;
    dec = s10.update(in);
    REQUIRE(dec.share_pct == 35 && dec.pcie_bp_active);

    // Once CL-2 clears while ap_overdue persists, immediately returns to 80% (0-tick scale-up).
    in.pcie_bp_active = false;
    dec = s10.update(in);
    REQUIRE(dec.share_pct == 80 && !dec.pcie_bp_active);
    std::printf("[PASS] test_w49_s10_adaptive_share_no_conflict_with_srpt_and_cl2\n");
}

void test_w49_dp_buf_zero_overwrite_guard_and_hybrid_cli() {
    // 1. CLI --hybrid-batch auto|0|1 default=-1 (auto), parses auto/-1/0/1/true/false/on/off cleanly, fails closed on invalid input.
    ServerArgs def{};
    REQUIRE(def.hybrid_batch == -1);

    ServerArgs a1{};
    int rc = 0;
    const char* av1[] = {"g2m_server", "--hybrid-batch", "1"};
    REQUIRE(parse_server_args(3, const_cast<char**>(av1), a1, rc));
    REQUIRE(rc == 0 && a1.hybrid_batch == 1);

    ServerArgs a0{};
    const char* av0[] = {"g2m_server", "--hybrid-batch", "0"};
    REQUIRE(parse_server_args(3, const_cast<char**>(av0), a0, rc));
    REQUIRE(rc == 0 && a0.hybrid_batch == 0);

    ServerArgs aa{};
    const char* ava[] = {"g2m_server", "--hybrid-batch", "auto"};
    REQUIRE(parse_server_args(3, const_cast<char**>(ava), aa, rc));
    REQUIRE(rc == 0 && aa.hybrid_batch == -1);

    ServerArgs abad{};
    int bad_rc = 0;
    const char* avbad[] = {"g2m_server", "--hybrid-batch", "2"};
    REQUIRE(!parse_server_args(3, const_cast<char**>(avbad), abad, bad_rc));
    REQUIRE(bad_rc == 2);

    // 1b. Exhaustive P0 truth table for --hybrid-batch auto split by --profile:
    //     8c DP8 interactive -> ON, 8c DP8 throughput -> OFF (preserves W4.9 179.6s),
    //     explicit 1/0 overrides profile, 4c/DP2 auto -> OFF, !dspark/!supports -> OFF.
    for (int arg : {-1, 0, 1}) {
        for (int sdp = 0; sdp <= 1; ++sdp) {
            for (int dp2 = 0; dp2 <= 1; ++dp2) {
                for (int tp = 0; tp <= 1; ++tp) {
                    for (int dsp = 0; dsp <= 1; ++dsp) {
                        for (int sup = 0; sup <= 1; ++sup) {
                            const bool got = resolve_hybrid_batch_enabled(
                                arg, sdp != 0, dp2 != 0, tp != 0, dsp != 0, sup != 0);
                            const bool want = (dsp != 0 && sup != 0) &&
                                ((arg > 0) || (arg < 0 && sdp == 0 && dp2 == 0 && tp == 0));
                            REQUIRE(got == want);
                        }
                    }
                }
            }
        }
    }
    REQUIRE(resolve_hybrid_batch_enabled(-1, false, false, false, true, true));   // 8c DP8 interactive -> ON
    REQUIRE(!resolve_hybrid_batch_enabled(-1, false, false, true, true, true));   // 8c DP8 throughput -> OFF
    REQUIRE(resolve_hybrid_batch_enabled(1, false, false, true, true, true));     // explicit 1 overrides throughput
    REQUIRE(!resolve_hybrid_batch_enabled(0, false, false, false, true, true));   // explicit 0 overrides interactive

    // 2. Active-prefill concurrent bypass on 4c <=64K ALWAYS sets use_dp_buf_zero_copy=true so
    //    rpc->pf_tokens (owned by active_prefill) is NEVER overwritten!
    for (int delta : {16, 48, 64, 256, 512}) {
        StepPlanRouter::StepRouteInput in{};
        in.prompt_len = 4096 + delta;
        in.cached_len = 4096;
        in.source = StepPlanRouter::PrefillSource::Parked;
        in.topology = StepPlanRouter::TopologyKind::SingleDp4c;
        in.active_prefill_busy = true;
        const auto dec = StepPlanRouter::route(in);
        REQUIRE(dec.use_dp_buf_zero_copy);
        REQUIRE(!dec.use_stage);
    }

    // 3. Non-offload 8c Track B (decode_linear_cap == 0): must NEVER misclassify prompt as needs_stage!
    {
        StepPlanRouter::StepRouteInput in{};
        in.prompt_len = 8192 + 256;
        in.cached_len = 8192;
        in.decode_linear_cap = 0;  // host_kv_offload disabled (8c HBM-resident Track B)
        in.has_stage = false;
        in.source = StepPlanRouter::PrefillSource::RadixFull40L;
        in.topology = StepPlanRouter::TopologyKind::Dp8Ep8_8c;
        in.active_prefill_busy = false;
        in.dp_wave_ready = true;
        const auto dec = StepPlanRouter::route(in);
        REQUIRE(dec.action == StepPlanRouter::StepRouteAction::DpHeteroWave);
        REQUIRE(!dec.use_stage);
        REQUIRE(dec.dp_bucket_len == 256);
    }
    std::printf("[PASS] test_w49_dp_buf_zero_overwrite_guard_and_hybrid_cli\n");
}

void test_wave3a_wht32_server_cli_prefork_guards() {
    // 1. Valid --moe-w2-wht32 0|1 and aliases --moe-w2-wht-scope / --moe-w2-wht-hilo-keep
    {
        ServerArgs a{};
        int rc = 0;
        const char* av[] = {"g2m_server", "--moe-w2-wht32", "1",
                            "--moe-w2-wht-scope", "all40",
                            "--moe-w2-wht-hilo-keep", "3,1,13"};
        REQUIRE(parse_server_args(7, const_cast<char**>(av), a, rc));
        REQUIRE(rc == 0 && a.moe_w2_wht32 && !a.moe_w2_wht64);
        REQUIRE(a.moe_w2_wht64_scope == "all40");
        REQUIRE(a.moe_w2_wht64_hilo_keep == "3,1,13");
    }
    {
        ServerArgs a{};
        int rc = 0;
        const char* av[] = {"g2m_server", "--moe-w2-wht32", "0"};
        REQUIRE(parse_server_args(3, const_cast<char**>(av), a, rc));
        REQUIRE(rc == 0 && !a.moe_w2_wht32 && !a.moe_w2_wht64);
    }
    // 2. Prove-RED: simultaneous --moe-w2-wht64 1 --moe-w2-wht32 1 MUST return rc=2 pre-fork!
    {
        ServerArgs a{};
        int rc = 0;
        const char* av[] = {"g2m_server", "--moe-w2-wht64", "1", "--moe-w2-wht32", "1"};
        REQUIRE(!parse_server_args(5, const_cast<char**>(av), a, rc));
        REQUIRE(rc == 2);
    }
    // 3. Prove-RED: invalid values and missing argument MUST return rc=2 pre-fork!
    for (const char* bad : {"2", "-1", "yes", "true", ""}) {
        ServerArgs a{};
        int rc = 0;
        const char* av[] = {"g2m_server", "--moe-w2-wht32", bad};
        REQUIRE(!parse_server_args(3, const_cast<char**>(av), a, rc));
        REQUIRE(rc == 2);
    }
    {
        ServerArgs a{};
        int rc = 0;
        const char* av[] = {"g2m_server", "--moe-w2-wht32"};
        REQUIRE(!parse_server_args(2, const_cast<char**>(av), a, rc));
        REQUIRE(rc == 2);
    }
    {
        ServerArgs a{};
        int rc = 0;
        const char* av[] = {"g2m_server", "--moe-w2-wht32", "1", "--moe-w2-wht64-hilo-keep", "99"};
        REQUIRE(!parse_server_args(5, const_cast<char**>(av), a, rc));
        REQUIRE(rc == 2);
    }
    // 4. Prove-RED: explicit --moe-fp8-143 0 with --moe-w2-wht32 1 or --moe-w2-wht64 1 MUST return rc=2 pre-fork!
    {
        ServerArgs a{};
        int rc = 0;
        const char* av[] = {"g2m_server", "--moe-w2-wht32", "1", "--moe-fp8-143", "0"};
        REQUIRE(!parse_server_args(5, const_cast<char**>(av), a, rc));
        REQUIRE(rc == 2);
    }
    {
        ServerArgs a{};
        int rc = 0;
        const char* av[] = {"g2m_server", "--moe-w2-wht64", "1", "--moe-fp8-143", "0"};
        REQUIRE(!parse_server_args(5, const_cast<char**>(av), a, rc));
        REQUIRE(rc == 2);
    }
    {
        ServerArgs a{};
        int rc = 0;
        const char* av[] = {"g2m_server", "--moe-w2-wht32", "1", "--moe-w2-wht-scope", "invalid_scope"};
        REQUIRE(!parse_server_args(5, const_cast<char**>(av), a, rc));
        REQUIRE(rc == 2);
    }
    std::printf("[PASS] test_wave3a_wht32_server_cli_prefork_guards\n");
}

}  // namespace

int main() {
    test_srpt_ordering_mixed_deltas_and_cache_hits();
    test_starvation_free_dual_aging();
    test_hol_bypass_under_100k_active_prefill_and_guards();
    test_lazy_park_pin_isolation_and_mixed_simulation();
    test_cli_flags_zero_env();
    test_w35_s3_batch_delta_and_5s_aging_and_timing();
    test_w49_s9_batch_pf_cap_48_and_exhaustive_router_truth_table();
    test_w49_s10_adaptive_share_no_conflict_with_srpt_and_cl2();
    test_w49_dp_buf_zero_overwrite_guard_and_hybrid_cli();
    test_wave3a_wht32_server_cli_prefork_guards();
    std::printf("ALL SRPT + HOL PREFILL BYPASS L0 UNIT TESTS PASSED!\n");
    return 0;
}
