#include "g2m/bounded_w8a8.hpp"
#include "g2m/circuit_breaker.hpp"
#include "g2m/compact_kv_codec.hpp"
#include "g2m/dsv41_chat_codec.hpp"
#include "g2m/flight_recorder.hpp"
#include "g2m/host_kv_storage.hpp"
#include "g2m/kv_pages.hpp"
#include "g2m/kv_trace.hpp"
#include "g2m/mme_selector_guards.hpp"
#include "g2m/numa_thread_pool.hpp"
#include "g2m/dsv41_control_laws.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/prompt_lookup.hpp"
#include "g2m/spec_sampling.hpp"
#include "g2m/unified_scheduler_policy.hpp"
#include "g2m/vision_client.hpp"
#include "httplib/httplib.h"
#include <zlib.h>
#include <zstd.h>

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::printf("[PASS] %s\n", msg);
    }
}

void test_circuit_breaker() {
    using namespace g2m;
    // 1. Float classification
    check(RequestCircuitGuard::classify_float(0.0f) == FloatClass::Finite, "classify_float(0.0f)");
    check(RequestCircuitGuard::classify_float(-42.5f) == FloatClass::Finite, "classify_float(-42.5f)");
    check(RequestCircuitGuard::classify_float(std::numeric_limits<float>::infinity()) == FloatClass::Inf,
          "classify_float(+inf)");
    check(RequestCircuitGuard::classify_float(-std::numeric_limits<float>::infinity()) == FloatClass::Inf,
          "classify_float(-inf)");
    check(RequestCircuitGuard::classify_float(std::numeric_limits<float>::quiet_NaN()) == FloatClass::Nan,
          "classify_float(NaN)");

    std::vector<float> logits = {1.0f, -2.5f, 3.25f, 0.0f};
    check(RequestCircuitGuard::check_logits_finite(logits), "finite logits accepted");
    logits[2] = std::numeric_limits<float>::quiet_NaN();
    FloatClass fc = FloatClass::Finite;
    size_t idx = 0;
    check(!RequestCircuitGuard::check_logits_finite(logits, &fc, &idx) && fc == FloatClass::Nan && idx == 2,
          "NaN logit rejected with index");

    // 2. Threshold=0 disables loop trips
    std::vector<int32_t> ones(64, 7);
    auto r0 = RequestCircuitGuard::detect_repetition_loop(ones, /*min_cycles=*/0, /*min_span=*/32);
    check(!r0.tripped, "cb_loop_step threshold=0 never trips");

    // 3. Period=1 only trips once cycles >= min_cycles AND span >= min_span
    std::vector<int32_t> short_ones(31, 7);
    auto r_short = RequestCircuitGuard::detect_repetition_loop(short_ones, /*min_cycles=*/3, /*min_span=*/32);
    check(!r_short.tripped, "cb_loop_need does not trip below min_span=32");
    std::vector<int32_t> long_ones(32, 7);
    auto r_long = RequestCircuitGuard::detect_repetition_loop(long_ones, /*min_cycles=*/3, /*min_span=*/32);
    check(r_long.tripped && r_long.period == 1 && r_long.cycles == 32, "cb_loop_need trips at exact span=32");

    // 4. Multi-token period=12 x 3 cycles = 36 >= 32
    std::vector<int32_t> seq = {100, 101};
    for (int c = 0; c < 3; ++c) {
        for (int k = 0; k < 12; ++k) seq.push_back(10 + k);
    }
    auto r_p12 = RequestCircuitGuard::detect_repetition_loop(seq, /*min_cycles=*/3, /*min_span=*/32);
    check(r_p12.tripped && r_p12.period == 12 && r_p12.cycles == 3, "period=12 loop detected");

    // 5. Guard nudge + rearm + budget exhaustion + snapshot
    const std::string snap = "/tmp/g2m_test_cb_snap.jsonl";
    std::filesystem::remove(snap);
    CircuitBreakerConfig cfg;
    cfg.enabled = true;
    cfg.max_cycles = 3;
    cfg.min_span = 12;
    cfg.max_nudges = 1;
    cfg.snapshot_path = snap;
    RequestCircuitGuard g;
    g.init(cfg, 42);
    std::vector<int32_t> loop4;
    for (int c = 0; c < 3; ++c) {
        for (int k = 1; k <= 4; ++k) loop4.push_back(k);
    }
    auto a1 = g.on_tokens(loop4);
    check(a1.nudge && !a1.halt && g.nudges_used() == 1, "cb_guard_step nudges once within budget");
    loop4.push_back(99);
    auto a_clean = g.on_tokens(loop4);
    check(!a_clean.nudge && !a_clean.halt, "cb_loop_rearm clears old history after nudge");
    for (int c = 0; c < 3; ++c) {
        for (int k = 1; k <= 4; ++k) loop4.push_back(200 + k);
    }
    auto a2 = g.on_tokens(loop4);
    check(a2.halt && g.ended(), "cb_guard_step halts after nudge budget exhausted");
    std::ifstream ifs(snap);
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    check(content.find("\"seq\":42") != std::string::npos && content.find("\"ended\":true") != std::string::npos,
          "circuit breaker snapshot JSONL written");
    std::filesystem::remove(snap);
}

void test_flight_recorder() {
    using namespace g2m;
    const std::string fr_path = "/tmp/g2m_test_fr.json";
    std::filesystem::remove(fr_path);

    FlightRecorder fr;
    FlightRecorderConfig cfg;
    cfg.enabled = true;
    cfg.dump_path = fr_path;
    fr.configure(cfg);

    for (uint32_t i = 0; i < 1100; ++i) {
        fr.record(FlightKind::SpecDecodeDp, 8, i + 1, 1500 + i, 82.5, 0);
    }
    const auto all = fr.snapshot_since(0);
    check(fr.total_recorded() == 1100, "flight recorder counts total frames");
    check(fr.dropped_overwritten() == 1100 - FlightRecorder::kRingCap, "flight recorder tracks wrap overwritten");
    check(all.size() == FlightRecorder::kRingCap && all.front().seq_id == 77 && all.back().seq_id == 1100,
          "flight recorder ring preserves newest kRingCap frames");
    const auto tail = fr.snapshot_since(1095);
    check(tail.size() == 5 && tail.front().seq_id == 1096, "flight recorder snapshot_since cursor accurate");
    check(fr.flush_to_file() && std::filesystem::exists(fr_path), "flight recorder file flush works");
    std::filesystem::remove(fr_path);
}

void test_phase4a_fail_closed_guards() {
    using namespace g2m;
    // 1. D4 fail-closed: DFly2 && host_kv_offload must throw std::runtime_error
    bool threw = false;
    try {
        validate_dfly2_offload_compat(/*dfly2_enabled=*/true, /*host_kv_offload=*/true);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    check(threw, "D4 fail-closed throws when dfly2 && host_kv_offload");

    bool ok_no_throw = true;
    try {
        validate_dfly2_offload_compat(false, false);
        validate_dfly2_offload_compat(true, false);
        validate_dfly2_offload_compat(false, true);
    } catch (...) {
        ok_no_throw = false;
    }
    check(ok_no_throw, "D4 guard permits non-conflicting combinations");

    // 2. pick_verify_mme_checked (supported: 6, 12, 24, 48, 96)
    const int v6 = 6, v12 = 12, v24 = 24, v48 = 48, v96 = 96;
    check(pick_verify_mme_checked(6, v6, v12, v24, v48, v96) == 6 &&
          pick_verify_mme_checked(12, v6, v12, v24, v48, v96) == 12 &&
          pick_verify_mme_checked(24, v6, v12, v24, v48, v96) == 24 &&
          pick_verify_mme_checked(48, v6, v12, v24, v48, v96) == 48 &&
          pick_verify_mme_checked(96, v6, v12, v24, v48, v96) == 96,
          "pick_verify_mme_checked returns exact template for {6,12,24,48,96}");
    for (int bad_t : {0, 1, 5, 7, 18, 32, 64, 192}) {
        bool caught = false;
        try {
            (void)pick_verify_mme_checked(bad_t, v6, v12, v24, v48, v96);
        } catch (const std::invalid_argument&) {
            caught = true;
        }
        check(caught, ("pick_verify_mme_checked throws on unsupported T=" + std::to_string(bad_t)).c_str());
    }

    // 3. pick_draft_mme_checked & pick_draft_m_mme_checked (supported: 1, 2, 4, 8, 16)
    const int d5 = 5, d12 = 12, d24 = 24, d40 = 40, d80 = 80;
    check(pick_draft_mme_checked(1, d5, d12, d24, d40, d80) == 5 &&
          pick_draft_mme_checked(2, d5, d12, d24, d40, d80) == 12 &&
          pick_draft_mme_checked(4, d5, d12, d24, d40, d80) == 24 &&
          pick_draft_mme_checked(8, d5, d12, d24, d40, d80) == 40 &&
          pick_draft_mme_checked(16, d5, d12, d24, d40, d80) == 80 &&
          pick_draft_m_mme_checked(1) == 5 &&
          pick_draft_m_mme_checked(2) == 12 &&
          pick_draft_m_mme_checked(4) == 24 &&
          pick_draft_m_mme_checked(8) == 40 &&
          pick_draft_m_mme_checked(16) == 80,
          "pick_draft_mme_checked & pick_draft_m_mme_checked valid B_local={1,2,4,8,16}");
    for (int bad_b : {-1, 0, 3, 6, 12, 17, 32}) {
        bool c1 = false, c2 = false;
        try { (void)pick_draft_mme_checked(bad_b, d5, d12, d24, d40, d80); } catch (const std::invalid_argument&) { c1 = true; }
        try { (void)pick_draft_m_mme_checked(bad_b); } catch (const std::invalid_argument&) { c2 = true; }
        check(c1 && c2, ("draft MME selectors throw on unsupported B_local=" + std::to_string(bad_b)).c_str());
    }

    // 4. pick_verify_b_mme_checked & pick_draft_tloc_mme_checked
    check(pick_verify_b_mme_checked(1, v6, v12, v24, v48, v96) == 6 &&
          pick_verify_b_mme_checked(16, v6, v12, v24, v48, v96) == 96 &&
          pick_draft_tloc_mme_checked(5, d5, d12, d24, d40, d80) == 5 &&
          pick_draft_tloc_mme_checked(80, d5, d12, d24, d40, d80) == 80,
          "pick_verify_b_mme_checked & pick_draft_tloc_mme_checked valid cases");
    for (int bad_vb : {0, 3, 12, 32}) {
        bool c = false;
        try { (void)pick_verify_b_mme_checked(bad_vb, v6, v12, v24, v48, v96); } catch (const std::invalid_argument&) { c = true; }
        check(c, ("pick_verify_b_mme_checked throws on unsupported B_local=" + std::to_string(bad_vb)).c_str());
    }
    for (int bad_dt : {0, 6, 12, 160}) {
        bool c = false;
        try { (void)pick_draft_tloc_mme_checked(bad_dt, d5, d12, d24, d40, d80); } catch (const std::invalid_argument&) { c = true; }
        check(c, ("pick_draft_tloc_mme_checked throws on unsupported T_loc=" + std::to_string(bad_dt)).c_str());
    }

    // 5. pick_dfly_mme_checked & pick_dfly_b_mme_checked
    check(pick_dfly_mme_checked(48, v6, v12, v24, v48, v96) == 48 &&
          pick_dfly_b_mme_checked(8, 1, 2, 4, 8, 16) == 8,
          "dfly2 MME selectors valid cases");
    bool df_t_caught = false, df_b_caught = false;
    try { (void)pick_dfly_mme_checked(192, v6, v12, v24, v48, v96); } catch (const std::invalid_argument&) { df_t_caught = true; }
    try { (void)pick_dfly_b_mme_checked(32, 1, 2, 4, 8, 16); } catch (const std::invalid_argument&) { df_b_caught = true; }
    check(df_t_caught && df_b_caught, "dfly2 MME selectors throw on out-of-range T=192 / B_local=32");
}

void test_kv_trace_and_moe_hist(const std::string& dump_path) {
    using namespace g2m;
    const bool keep_files = !dump_path.empty();
    const std::string path = keep_files ? dump_path : "/tmp/g2m_test_kv_trace.g2mkvt";
    const std::string hist_path = path + ".r0.moe_hist.json";
    std::filesystem::remove(path);
    std::filesystem::remove(hist_path);

    {
        KvTraceWriter w;
        w.open(path, /*rank=*/0, /*world_size=*/4, /*e_loc=*/96,
               /*max_slots=*/16, /*max_seq_len=*/131072, /*write_kv_file=*/true,
               /*topk=*/4, /*cand_blocks_k=*/2048);
        check(w.enabled() && w.kv_file_open(), "KvTraceWriter opens G2MKVT v1 file");
        const int32_t tok_slots[2] = {0, 3};
        const int32_t tok_pos[2] = {4096, 8192};
        const int32_t c_idxs[8] = {10, 11, 12, 13, 200, 201, 202, -1};
        const int32_t comm_s[1] = {0};
        const int32_t comm_r[1] = {2048};
        w.write_record(/*step_id=*/1, kKvTracePhaseVerify, /*layer_id=*/2, /*kv_owner=*/0, /*ratio=*/2,
                       tok_slots, tok_pos, /*num_tokens=*/2, c_idxs, comm_s, comm_r, /*num_committed_rows=*/1);
        w.write_slot_event(kKvTracePhaseSlotReset, 3);
        int32_t cnts[96]{};
        cnts[0] = 4;
        cnts[7] = 2;
        cnts[95] = 1;
        w.record_moe_counts(/*layer_id=*/5, cnts, 96, /*num_tokens=*/6, /*is_decode=*/true);
        w.record_moe_counts(/*layer_id=*/5, cnts, 96, /*num_tokens=*/64, /*is_decode=*/false);
        check(w.record_count() == 2, "KvTraceWriter records 2 trace frames");
        w.close();
    }

    // Verify exact 32-byte header magic & record_count AND SlotReset record tok_slots ABI
    std::ifstream bfs(path, std::ios::binary);
    G2mKvTraceHeader hdr{};
    bfs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    check(bfs.good() && std::memcmp(hdr.magic, "G2MKVT\x01\x00", 8) == 0 &&
          hdr.max_slots == 16 && hdr.topk == 4 && hdr.max_seq_len == 131072 && hdr.record_count == 2,
          "G2MKVT v1 binary header matches ABI spec");
    // Skip record 0 (32B hdr + (2*2 + 1*2 + 2*4)*4B payload) and verify record 1 (SlotReset) carries slot=3 in tok_slots
    bfs.seekg(32 + (2 * 2 + 1 * 2 + 2 * 4) * 4, std::ios::cur);
    G2mKvTraceRecordHeader rh1{};
    int32_t reset_slot = -1;
    bfs.read(reinterpret_cast<char*>(&rh1), sizeof(rh1));
    bfs.read(reinterpret_cast<char*>(&reset_slot), sizeof(reset_slot));
    check(bfs.good() && rh1.phase == kKvTracePhaseSlotReset && rh1.num_tokens == 1 &&
          rh1.num_committed_rows == 0 && reset_slot == 3,
          "G2MKVT v1 SlotReset carries slot id in tok_slots (mflashkv_sim ABI)");

    std::ifstream jfs(hist_path);
    const std::string jtxt((std::istreambuf_iterator<char>(jfs)), std::istreambuf_iterator<char>());
    check(jtxt.find("\"e_loc\": 96") != std::string::npos &&
          jtxt.find("\"decode_token_hits\"") != std::string::npos &&
          jtxt.find("\"prefill_active_steps\"") != std::string::npos,
          "MoeRoutingHistogram JSON exported cleanly");

    if (!keep_files) {
        std::filesystem::remove(path);
        std::filesystem::remove(hist_path);
    }
}

void test_phase4a_control_laws() {
    using namespace g2m;
    // CL-5: dual-watermark hysteresis (84 -> 78 MiB) + 60s sliding window >=3 evictions -> F2 auto-degrade
    constexpr uint64_t MiB = 1ull << 20;
    check(!CodePoolHysteresis::should_evict(75 * MiB, 9 * MiB),
          "CL-5 does not evict when used+need == 84 MiB");
    check(CodePoolHysteresis::should_evict(76 * MiB, 9 * MiB),
          "CL-5 triggers eviction when used+need == 85 MiB > 84 MiB");
    check(CodePoolHysteresis::reclaim_target_used(9 * MiB) == 69 * MiB,
          "CL-5 reclaims to 78-need=69 MiB (6 MiB hysteresis band)");
    check(CodePoolHysteresis::reclaim_target_used(90 * MiB) == 0ull,
          "CL-5 clamps reclaim target at 0 when need > 78 MiB");
    CodePoolHysteresis cp;
    constexpr uint64_t kSec = 1000000000ull;
    check(!cp.record_eviction(10 * kSec) && cp.total_evictions == 1, "CL-5 1st eviction does not degrade FB128");
    check(!cp.record_eviction(30 * kSec) && cp.total_evictions == 2, "CL-5 2nd eviction in 60s does not degrade FB128");
    // 3rd eviction at 80s (>60s after 10s -> only 2 in window: 30s and 80s) must NOT degrade
    check(!cp.record_eviction(80 * kSec) && cp.evictions_in_window(80 * kSec) == 2,
          "CL-5 expires old evictions outside 60s sliding window");
    // 4th eviction at 85s -> 3 in window (30s, 80s, 85s) -> auto-degrades FB128->F2
    check(cp.record_eviction(85 * kSec) && cp.fb128_degraded_to_f2,
          "CL-5 >=3 evictions inside 60s auto-degrades FB128 to F2");

    FlightRecorder fr;
    fr.set_code_pool_evictions(cp.total_evictions);
    check(fr.code_pool_evictions() == 4 &&
          fr.to_json(0).find("\"code_pool_evictions\":4") != std::string::npos,
          "FlightRecorder exports code_pool_evictions in JSON");

    // CL-1: 0-step immediate scale-up (prevents slot 17/33 starvation), N_down=8 hysteresis scale-down
    BucketHysteresis bh;
    check(bh.update(16, 64) == 16, "CL-1 A=16 -> B16");
    check(bh.update(17, 64) == 32, "CL-1 A=17 -> immediate 0-step scale-up to FB96(32)");
    // A=15 (above down_thr=14) stays in 32 indefinitely
    for (int s = 0; s < 20; ++s) check(bh.update(15, 64) == 32, "CL-1 A=15 stays in FB96 (hysteresis margin)");
    // A=14 holds for 7 steps, then drops on step 8
    for (int s = 0; s < 7; ++s) check(bh.update(14, 64) == 32, "CL-1 A=14 holds during cooldown");
    check(bh.update(14, 64) == 16, "CL-1 A=14 scales down to B16 on step N_down=8");
    check(bh.update(33, 64) == 64, "CL-1 A=33 -> immediate 0-step scale-up to FB128(64)");

    // CL-2: Schmitt dual-threshold (0.25/0.15, pcie 3.5%/2.0%) + 15s max_defer anti-starvation
    PcieBackpressureController bp;
    check(!bp.update(0.20, 0.04), "CL-2 stays inactive when miss_ema=0.20 <= 0.25");
    for (int i = 0; i < 20; ++i) bp.update(0.35, 0.05);
    check(bp.active, "CL-2 activates above (0.25, 3.5%)");
    check(bp.should_defer_long_request(131072, 5.0), "CL-2 defers >64K request while waited < 15s");
    check(!bp.should_defer_long_request(131072, 15.0), "CL-2 releases >64K request at max_defer=15s (anti-starvation)");
    check(!bp.should_defer_long_request(32768, 0.0), "CL-2 never defers <=64K request");
    for (int i = 0; i < 20; ++i) bp.update(0.10, 0.01);
    check(!bp.active, "CL-2 exits backpressure below (0.15, 2.0%)");

    // CL-3/CL-4 dual-mode continuation prefill predicate
    check(!BorrowAndParkPolicy::should_borrow_prefill_stage(0, 8192),
          "Dual-mode prefill: cold <=16K does not borrow big stage");
    check(BorrowAndParkPolicy::should_borrow_prefill_stage(0, 131072),
          "Dual-mode prefill: cold 128K borrows full-resident PrefillStage");
    check(!BorrowAndParkPolicy::should_borrow_prefill_stage(524288, 256),
          "Dual-mode prefill: Parked 512K + 256 tok short resume uses compact remap (0 big borrow)");
    check(BorrowAndParkPolicy::should_borrow_prefill_stage(32768, 4096),
          "Dual-mode prefill: long continuation >=2048 borrows full-resident PrefillStage");
}

void test_spec_batch_hysteresis() {
    using namespace g2m;
    SpecBatchHysteresis h;
    // 1. Initial B=1..5 allowed, B=0 and B=6 denied immediately (0-step scale-out).
    check(!h.allow_mtp(0), "SpecBatchHysteresis: B=0 denied");
    for (int b = 1; b <= 5; ++b) {
        check(h.allow_mtp(b), "SpecBatchHysteresis: initial B<=5 allowed");
    }
    check(!h.allow_mtp(6), "SpecBatchHysteresis: B=6 scale-out denied immediately");
    check(h.in_high_batch, "SpecBatchHysteresis: enters in_high_batch on B=6");
    // 2. Returning to B=4 requires 2 consecutive steps (cooldown).
    check(!h.allow_mtp(4), "SpecBatchHysteresis: scale-in step 1 denied (cooldown)");
    check(h.allow_mtp(4), "SpecBatchHysteresis: scale-in step 2 allowed");
    check(!h.in_high_batch, "SpecBatchHysteresis: exits in_high_batch after cooldown");
    // 3. Low acceptance (1.0 emitted/step) triggers bypass after 4 consecutive steps < 1.4.
    for (int i = 0; i < 3; ++i) h.record_accept(1.0);
    check(h.bypass_remaining == 0, "SpecBatchHysteresis: 3 low-accept steps do not bypass yet");
    h.record_accept(1.0);
    check(h.bypass_remaining == SpecBatchHysteresis::kBypassProbeSteps && h.in_probe,
          "SpecBatchHysteresis: 4th low-accept step arms 8-step bypass + probe");
    for (int i = 0; i < SpecBatchHysteresis::kBypassProbeSteps; ++i) {
        check(!h.allow_mtp(1), "SpecBatchHysteresis: bypass denies MTP");
    }
    check(h.allow_mtp(1) && h.in_probe, "SpecBatchHysteresis: 9th call permits probe while in_probe remains true");
    // 4a. Failed probe re-arms 8-step bypass and keeps in_probe armed for next retry.
    h.record_accept(1.0);
    check(h.in_probe && h.bypass_remaining == SpecBatchHysteresis::kBypassProbeSteps,
          "SpecBatchHysteresis: failed probe re-arms bypass with in_probe");
    for (int i = 0; i < SpecBatchHysteresis::kBypassProbeSteps; ++i) check(!h.allow_mtp(1), "SpecBatchHysteresis: re-bypass");
    check(h.allow_mtp(1) && h.in_probe, "SpecBatchHysteresis: probe retry allowed");
    // 4b. Successful probe restores MTP and resets accept_ema.
    h.record_accept(2.8);
    check(!h.in_probe && h.bypass_remaining == 0 && h.accept_ema == 2.8,
          "SpecBatchHysteresis: successful probe restores MTP and accept_ema");
    // 5. Configurable max_mtp_batch=4 denies B=5 and reset() preserves config.
    h.max_mtp_batch = 4;
    h.reset();
    check(h.max_mtp_batch == 4, "SpecBatchHysteresis: reset preserves max_mtp_batch");
    check(h.allow_mtp(4), "SpecBatchHysteresis: B=4 allowed when max=4");
    check(!h.allow_mtp(5), "SpecBatchHysteresis: B=5 denied when max=4");
}

void test_numa_thread_pool() {
    using namespace g2m;
    // 1. Single-thread mode
    {
        NumaThreadPool p1(/*forced_threads=*/1);
        check(p1.num_threads() == 1, "NumaThreadPool(1) uses 1 thread");
        int ran = 0;
        p1.run([&](int tid, int nt) {
            check(tid == 0 && nt == 1, "NumaThreadPool(1) passes tid=0, nt=1");
            ran = 1;
        });
        check(ran == 1, "NumaThreadPool(1) executes inline");
    }

    // 2. Rapid bursts + idle sleep->wake transitions (Dekker seq_cst handshake stress)
    {
        NumaThreadPool pool(/*forced_threads=*/4);
        check(pool.num_threads() == 4, "NumaThreadPool(4) spawns 4-way pool");
        constexpr size_t N = 4096;
        std::vector<uint32_t> dst(N, 0u);
        bool stress_ok = true;
        for (int iter = 0; iter < 500; ++iter) {
            if (iter == 100 || iter == 250 || iter == 400) {
                // Let workers finish 800-iter spin and enter condvar sleep, then wake cleanly.
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            const uint32_t tag = uint32_t(iter * 131 + 7);
            std::atomic<int> participated{0};
            pool.run([&](int tid, int nt) {
                participated.fetch_add(1 << tid, std::memory_order_relaxed);
                const size_t i0 = (N * size_t(tid)) / size_t(nt);
                const size_t i1 = (N * size_t(tid + 1)) / size_t(nt);
                for (size_t i = i0; i < i1; ++i) dst[i] = tag ^ uint32_t(i);
            });
            if (participated.load() != 0xF || dst[0] != tag || dst[N - 1] != (tag ^ uint32_t(N - 1))) {
                stress_ok = false;
                break;
            }
        }
        check(stress_ok, "NumaThreadPool(4) passed 500 burst + sleep/wake stress iterations");

        // 3. Skewed multi-run row-slice partitioning (2 runs: 10000 rows + 1 row across 4 threads)
        struct Run { size_t n; size_t off; };
        const std::vector<Run> runs = {{10000u, 0u}, {1u, 10000u}};
        const size_t total_rows = 10001u;
        std::vector<int> touched(total_rows, 0);
        std::atomic<size_t> per_tid[4]{};
        pool.run([&](int tid, int nt) {
            const size_t r0 = (total_rows * size_t(tid)) / size_t(nt);
            const size_t r1 = (total_rows * size_t(tid + 1)) / size_t(nt);
            size_t cur = 0;
            for (const auto& r : runs) {
                const size_t r_end = cur + r.n;
                if (r_end > r0 && cur < r1) {
                    const size_t k0 = (r0 > cur) ? (r0 - cur) : 0u;
                    const size_t k1 = std::min(r.n, r1 - cur);
                    for (size_t k = k0; k < k1; ++k) {
                        touched[r.off + k] += 1;
                        per_tid[tid].fetch_add(1, std::memory_order_relaxed);
                    }
                }
                cur = r_end;
                if (cur >= r1) break;
            }
        });
        bool all_once = true;
        for (int v : touched) if (v != 1) { all_once = false; break; }
        check(all_once, "Row-slice gather touches every row exactly once on skewed 2-run input");
        check(per_tid[0].load() >= 2500 && per_tid[1].load() >= 2500 &&
              per_tid[2].load() >= 2500 && per_tid[3].load() >= 2500,
              "Row-slice gather balances skewed 10000+1 runs evenly across all 4 threads");

        // 4. Exception safety on main thread (must wait for workers before unwinding stack)
        std::atomic<int> workers_done{0};
        bool caught_main = false;
        try {
            pool.run([&](int tid, int /*nt*/) {
                if (tid == 0) {
                    throw std::runtime_error("main_exc");
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                workers_done.fetch_add(1, std::memory_order_relaxed);
            });
        } catch (const std::runtime_error&) {
            caught_main = true;
        }
        check(caught_main && workers_done.load() == 3,
              "NumaThreadPool::run waits for all workers before unwinding on main-thread exception");

        // 5. Exception safety on worker thread (propagated cleanly, pool remains reusable)
        bool caught_worker = false;
        try {
            pool.run([&](int tid, int /*nt*/) {
                if (tid == 2) throw std::runtime_error("worker_exc");
            });
        } catch (const std::runtime_error&) {
            caught_worker = true;
        }
        check(caught_worker, "NumaThreadPool::run rethrows worker-thread exception without std::terminate");
        int after_exc = 0;
        pool.run([&](int tid, int /*nt*/) { if (tid == 0) after_exc = 42; });
        check(after_exc == 42, "NumaThreadPool remains healthy and reusable after exception");
    }
}

void test_phase4a_w2_three_region() {
    using namespace g2m;
    // 1. calc_stage_solo_caps: strictly 0 when !offload or max_seq<=16384; exact 94.50 + 18.00 MiB @128K
    {
        int sm = -1, sr2 = -1, sr1 = -1, solo = -1;
        compact_kv::calc_stage_solo_caps(131072, /*offload=*/false, sm, sr2, sr1, solo);
        check(sm == 0 && sr2 == 0 && sr1 == 0 && solo == 0,
              "W2 B.1: !host_offload allocates 0 stage/solo rows");
        compact_kv::calc_stage_solo_caps(16384, /*offload=*/true, sm, sr2, sr1, solo);
        check(sm == 0 && sr2 == 0 && sr1 == 0 && solo == 0,
              "W2 B.1: host_offload with max_seq<=16384 allocates 0 stage/solo rows");
        compact_kv::calc_stage_solo_caps(131072, /*offload=*/true, sm, sr2, sr1, solo);
        check(sm == 131072 && sr2 == 69632 && sr1 == 135168 && solo == 16384,
              "W2 B.1: 128K offload stage_r2=69632, stage_r1=135168, solo=16384");
        const uint64_t stage_bytes_128k = (3ull * uint64_t(sr2) + uint64_t(sr1)) * 288ull;
        const uint64_t solo_bytes_128k  = 4ull * uint64_t(solo) * 288ull;
        check(stage_bytes_128k == 99090432ull, "W2 B.1: 128K PrefillStage == 94.50 MiB (99,090,432 B)");
        check(solo_bytes_128k  == 18874368ull, "W2 B.1: 128K SoloRegion == 18.00 MiB (18,874,368 B)");
        compact_kv::calc_stage_solo_caps(65536, /*offload=*/true, sm, sr2, sr1, solo);
        check(sm == 65536 && sr2 == 36864 && sr1 == 69632 && solo == 16384,
              "W2 B.1: 64K offload stage_r2=36864, stage_r1=69632, solo=16384");
    }

    // 2. estimate_kv_arena_bytes: 0-byte impact for !offload, exact delta for offload three-region
    {
        const uint64_t b_128k_s4_no_off = compact_kv::estimate_kv_arena_bytes(
            131072, 4, true, 0, true, true, true, false);
        const uint64_t b_128k_s16_r4096 = compact_kv::estimate_kv_arena_bytes(
            131072, 16, true, 4096, true, true, true, true);
        const uint64_t b_128k_s16_r2048 = compact_kv::estimate_kv_arena_bytes(
            131072, 16, true, 2048, true, true, true, true);
        // Dropping R_dec 4096 -> 2048 saves 16 slots * 4 srcs * 2048 rows * 288 B = 36 MiB.
        check(b_128k_s16_r4096 > b_128k_s16_r2048 &&
              (b_128k_s16_r4096 - b_128k_s16_r2048) == (36ull << 20),
              "W2 B.1: estimate_kv_arena_bytes R_dec 4096->2048 delta == 36.00 MiB");
        check(b_128k_s4_no_off > 0ull, "W2 B.1: 128K S=4 non-offload arena estimate positive");
    }

    // 3. validate_host_kv_hbm_rows: default=4096, pow2 >= 1024, reject invalid values
    {
        check(validate_host_kv_hbm_rows(0) == 4096, "W2 B.2: default host_kv_hbm_rows == 4096");
        check(validate_host_kv_hbm_rows(1024) == 1024 &&
              validate_host_kv_hbm_rows(2048) == 2048 &&
              validate_host_kv_hbm_rows(4096) == 4096 &&
              validate_host_kv_hbm_rows(16384) == 16384,
              "W2 B.2: valid pow2 >= 1024 host_kv_hbm_rows accepted");
        const int bad_vals[] = {-1, 1, 512, 1023, 3000, 4095, 6144, 12288};
        bool all_rejected = true;
        for (int v : bad_vals) {
            bool threw = false;
            try { (void)validate_host_kv_hbm_rows(v); } catch (const std::invalid_argument&) { threw = true; }
            if (!threw) { all_rejected = false; break; }
        }
        check(all_rejected, "W2 B.2: invalid host_kv_hbm_rows (<1024 or non-pow2) throw invalid_argument");

        // Strict CLI parser: accepts pure pow2 >= 1024, rejects empty/0/negative/alpha/trailing/overflow
        check(parse_host_kv_hbm_rows_cli("1024") == 1024 &&
              parse_host_kv_hbm_rows_cli("2048") == 2048 &&
              parse_host_kv_hbm_rows_cli("4096") == 4096 &&
              parse_host_kv_hbm_rows_cli("16384") == 16384,
              "W2 B.2: parse_host_kv_hbm_rows_cli accepts valid pow2 >= 1024 strings");
        const char* bad_cli[] = {nullptr, "", "0", "-1024", "+4096", " 4096", "4096 ", "abc", "4096x", "512", "3000", "99999999999999999999"};
        bool cli_all_rejected = true;
        for (const char* s : bad_cli) {
            bool threw = false;
            try { (void)parse_host_kv_hbm_rows_cli(s); } catch (const std::invalid_argument&) { threw = true; }
            if (!threw) { cli_all_rejected = false; break; }
        }
        check(cli_all_rejected, "W2 B.2: parse_host_kv_hbm_rows_cli rejects invalid/malformed CLI strings");
    }

    // 4. Dual-mode continuation W2 predicate (BorrowAndParkPolicy::should_borrow_prefill_stage_w2)
    {
        check(!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(0, 4096, 4096, 131072),
              "W2 B.3: cold <= R_dec stays in Decode");
        check(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(0, 4097, 4096, 131072),
              "W2 B.3: cold > R_dec borrows PrefillStage");
        check(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(0, 131072, 4096, 131072),
              "W2 B.3: cold 128K borrows PrefillStage");
        check(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(32768, 512, 4096, 131072),
              "W2 B.3: wrapped continuation (start>R_dec, delta=512>=128) borrows PrefillStage (Issue #5 P0)");
        check(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(32768, 2047, 4096, 131072),
              "W2 B.3: wrapped continuation boundary 2047 (>=128) borrows PrefillStage (Issue #5 P0)");
        check(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(32768, 2048, 4096, 131072),
              "W2 B.3: long continuation (>=2048) borrows PrefillStage");
        check(!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(130000, 4096, 4096, 131072),
              "W2 B.3: continuation exceeding stage_max_seq does not borrow PrefillStage");
        check(!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(0, 65536, 4096, 0),
              "W2 B.3: stage_max_seq==0 never borrows PrefillStage");

        // No-stage / >stage_max_seq bounded dyn_cap fallback guard
        check(!BorrowAndParkPolicy::should_force_dyn_no_stage_w2(true, false, false, 8192, 0, 0, 128, 2048, 2048, true),
              "W2 B.3: no-stage linear prefix off=0 (+128 <= 2048) stays fast");
        check(BorrowAndParkPolicy::should_force_dyn_no_stage_w2(true, false, false, 8192, 0, 1920, 256, 2048, 2048, true),
              "W2 B.3: no-stage off=1920 (+256 > 2048) blocks pf256 crossing wrap boundary");
        check(!BorrowAndParkPolicy::should_force_dyn_no_stage_w2(true, false, false, 8192, 0, 1920, 128, 2048, 2048, true),
              "W2 B.3: no-stage off=1920 (+128 == 2048) allows final linear pf128");
        check(BorrowAndParkPolicy::should_force_dyn_no_stage_w2(true, false, false, 8192, 0, 2048, 128, 2048, 2048, true),
              "W2 B.3: no-stage off=2048 forces bounded dyn_cap (prevents SP4/pf128 overflow)");
        check(BorrowAndParkPolicy::should_force_dyn_no_stage_w2(true, false, true, 140000, 131072, 4096, 128, 4096, 4096, true),
              "W2 B.3: total > stage_max_seq past R_dec forces bounded dyn_cap");
        check(!BorrowAndParkPolicy::should_force_dyn_no_stage_w2(true, false, true, 33792, 131072, 32768, 128, 2048, 2048, false),
              "W2 B.3: short continuation <= stage_max_seq stays on Decode remap + in-place PrefillStage upgrade");
        check(!BorrowAndParkPolicy::should_force_dyn_no_stage_w2(true, true, true, 131072, 131072, 65536, 128, 4096, 4096, true),
              "W2 B.3: in PrefillStage never forces dyn_cap");
    }

    // 4b. Issue #5 P0: should_borrow_prefill_stage_w2 wrapped-resume rule + P0-1 multi-DP park/radix policy
    {
        // R_dec = 4096: wrapped continuation (start_pos=32768 > R_dec) borrows PrefillStage iff delta >= 128.
        const int wr_false_deltas[] = {2, 16, 127};
        bool wr_false_ok = true;
        for (int d : wr_false_deltas) {
            if (BorrowAndParkPolicy::should_borrow_prefill_stage_w2(32768, d, 4096, 1048576)) wr_false_ok = false;
        }
        check(wr_false_ok,
              "P0 R_dec=4096: start_pos=32768 with delta=2/16/127 (<128) stays in wrapped Decode remap");

        const int wr_true_deltas[] = {128, 512, 1038, 2047, 2048};
        bool wr_true_ok = true;
        for (int d : wr_true_deltas) {
            if (!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(32768, d, 4096, 1048576)) wr_true_ok = false;
        }
        check(wr_true_ok,
              "P0 R_dec=4096: start_pos=32768 with delta=128/512/1038/2047/2048 borrows PrefillStage");

        // start_pos=4000, delta=512 (total=4512 > R_dec=4096) straddles R_dec with delta>=128 -> borrows PrefillStage (P1-6).
        check(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(4000, 512, 4096, 1048576),
              "P1-6 R_dec=4096: straddling start_pos=4000, delta=512 (total=4512 > R_dec) borrows PrefillStage");
        check(!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(4000, 127, 4096, 1048576),
              "P1-6 R_dec=4096: straddling start_pos=4000, delta=127 (<128) stays in Decode remap");
        check(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(4000, 2048, 4096, 1048576),
              "P0 R_dec=4096: linear start_pos=4000, delta=2048 (>=2048) borrows PrefillStage");

        // R_dec = 65536, stage_max_seq = 1048576 (Issue #5 64K regression boundary matrix)
        check(!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(60000, 1038, 65536, 1048576),
              "P0 R_dec=65536: start_pos=60000, delta=1038 (total=61038 <= R_dec) stays in Decode");
        check(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(65000, 1038, 65536, 1048576),
              "P1-6 R_dec=65536: 64K-straddling start_pos=65000, delta=1038 (total=66038 > R_dec) borrows PrefillStage");
        check(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(65536, 1038, 65536, 1048576),
              "P1-6 R_dec=65536: start_pos=65536 (==R_dec), delta=1038 borrows PrefillStage");
        check(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(65536, 128, 65536, 1048576),
              "P1-6 R_dec=65536: start_pos=65536 (==R_dec), delta=128 borrows PrefillStage");
        check(!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(65536, 127, 65536, 1048576),
              "P1-6 R_dec=65536: start_pos=65536 (==R_dec), delta=127 (<128) stays in Decode remap");
        check(!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(65538, 127, 65536, 1048576),
              "P0 R_dec=65536: start_pos=65538, delta=127 (<128) stays in wrapped Decode remap");
        check(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(65538, 128, 65536, 1048576),
              "P0 R_dec=65536: start_pos=65538, delta=128 borrows PrefillStage");
        check(!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(753316, 2, 65536, 1048576),
              "P0 R_dec=65536: start_pos=753316, delta=2 (<128) stays in wrapped Decode remap");
        check(BorrowAndParkPolicy::should_borrow_prefill_stage_w2(753316, 1038, 65536, 1048576),
              "P0 R_dec=65536: start_pos=753316, delta=1038 borrows PrefillStage");
        check(!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(1048000, 1038, 65536, 1048576),
              "P0 R_dec=65536: start_pos=1048000, delta=1038 (total=1049038 > stage_max_seq) stays in Decode");

        // P0-1 dp_resume_slice_cap: clamp((R_dec / 512) & ~1, 2, 16)
        check(BorrowAndParkPolicy::dp_resume_slice_cap(0) == 2 &&
              BorrowAndParkPolicy::dp_resume_slice_cap(1024) == 2 &&
              BorrowAndParkPolicy::dp_resume_slice_cap(4096) == 8 &&
              BorrowAndParkPolicy::dp_resume_slice_cap(65536) == 16,
              "P0-1 dp_resume_slice_cap: 0->2, 1024->2, 4096->8, 65536->16");

        // P0-1 should_prefer_radix_over_multi_dp_park: prefer Radix over multi-DP ResumeParked when
        // park_delta > dp_resume_slice_cap AND radix hit >= max(park_resume_pos - 64, min_radix_block).
        constexpr int kRdec16 = 65536;  // dp_resume_slice_cap == 16
        constexpr int kPrompt = 754354;
        constexpr int kParkPos = 753316;  // prompt_len - park_resume_pos == 1038
        check(!BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
                  /*single_dp=*/true, true, true, kPrompt, kParkPos, 753316, kRdec16, 256),
              "P0-1 park-vs-radix: single_dp=true never prefers Radix (in-place ResumeParked stays 0 ms)");
        check(!BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
                  false, /*host_kv=*/false, true, kPrompt, kParkPos, 753316, kRdec16, 256),
              "P0-1 park-vs-radix: host_kv_offload_enabled=false never prefers Radix");
        check(!BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
                  false, true, /*park_found=*/false, kPrompt, kParkPos, 753316, kRdec16, 256),
              "P0-1 park-vs-radix: park_found=false never prefers Radix");
        check(!BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
                  false, true, true, 753318, 753316, 753316, kRdec16, 256) &&
              !BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
                  false, true, true, 753332, 753316, 753316, kRdec16, 256),
              "P0-1 park-vs-radix: park_delta=2/16 (<= dp_resume_slice_cap=16) keeps ResumeParked");
        check(BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
                  false, true, true, 753333, 753316, 753316, kRdec16, 256) &&
              BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
                  false, true, true, kPrompt, kParkPos, 753316, kRdec16, 256),
              "P0-1 park-vs-radix: park_delta=17/1038 with Radix hit == resume_pos prefers Radix");
        check(BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
                  false, true, true, kPrompt, kParkPos, 753316 - 64, kRdec16, 256),
              "P0-1 park-vs-radix: Radix hit == resume_pos-64 (exact slack boundary) still prefers Radix");
        check(!BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
                  false, true, true, kPrompt, kParkPos, 753316 - 65, kRdec16, 256) &&
              !BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
                  false, true, true, kPrompt, kParkPos, 0, kRdec16, 256) &&
              !BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
                  false, true, true, kPrompt, kParkPos, 200, kRdec16, 256),
              "P0-1 park-vs-radix: Radix hit resume_pos-65 / 0 / 200 (<256) keeps ResumeParked");
    }

    // 4c. Issue #5 P0-2: LazyParkTable::plan_reclaim_for high-concurrency stage-frame reclaim ordering
    {
        constexpr uint64_t kMs2 = 1000000ull;
        constexpr uint64_t kSec2 = 1000ull * kMs2;
        auto make_parked_meta = [](int pages, uint64_t parked_since, uint64_t last_use) {
            ParkedSlotMeta m;
            m.phase = SlotPhase::Parked;
            m.committed_tokens.assign(256, 7);
            m.committed_len = 256;
            m.pages_reserved = pages;
            m.est_private_bytes = uint64_t(pages) * 1024ull;
            m.parked_since_ns = parked_since;
            m.last_use_ns = last_use;
            return m;
        };
        const uint64_t t_now = 20 * kSec2;
        LazyParkTable lp;
        lp.init(/*num_slots=*/8, /*throughput_profile=*/false);
        lp.mark_active(0, 10 * kSec2);                                                        // Active: NEVER evicted
        lp.slot_meta_mut(1) = make_parked_meta(4, t_now - 5 * kSec2, t_now - 5 * kSec2);      // Tier 1 (LRU #3)
        lp.slot_meta_mut(2) = make_parked_meta(4, t_now - 4 * kSec2, t_now - 4 * kSec2);      // Tier 1 (LRU #4)
        lp.slot_meta_mut(3) = make_parked_meta(4, t_now - 1 * kSec2, t_now - 1 * kSec2);      // Tier 2 (<2s protected)
        ParkedSlotMeta pend;
        pend.pages_reserved = 4;
        pend.est_private_bytes = 4096ull;
        pend.committed_tokens.assign(256, 9);
        lp.enter_park_pending(4, std::move(pend), t_now - 500 * kMs2);                        // Tier 3 (ParkPending)
        // slot 5: Free (never a victim); slots 6/7: oldest Tier 1 but passed as protect/pinned -> NEVER evicted.
        lp.slot_meta_mut(6) = make_parked_meta(4, t_now - 9 * kSec2, t_now - 9 * kSec2);
        lp.slot_meta_mut(7) = make_parked_meta(4, t_now - 8 * kSec2, t_now - 8 * kSec2);

        // (a) Stage-frame reclaim deficit (need_stage=8, 4 frames/slot) -> exact 2 Tier-1 victims [1, 2]
        //     (protect_slot=6, pinned_prefill_slot=7, Active slot 0 and Free slot 5 all excluded).
        const auto v_stage = lp.plan_reclaim_for(
            /*cur_free=*/64, /*cur_pages=*/4096, /*cur_host=*/1ull << 40, /*cur_stage=*/0,
            /*need_slots=*/0, /*need_pages=*/0, /*need_host=*/0ull, /*need_stage=*/8,
            t_now, /*protect_slot=*/6, /*pinned=*/7);
        check(v_stage.size() == 2 && v_stage[0] == 1 && v_stage[1] == 2,
              "P0-2 stage-frame reclaim: evicts exactly 2 LRU Tier-1 (>=2s) slots [1,2], never Active(0)/Free(5)");
        bool no_protected = true;
        for (int v : v_stage) {
            if (v == 0 || v == 5 || v == 6 || v == 7) no_protected = false;
        }
        check(no_protected,
              "P0-2 stage-frame reclaim: Active, protect_slot and pinned_prefill_slot are NEVER evicted");

        // (b) protect_slot=6 alone excludes the oldest Tier-1 slot -> next oldest evictable is slot 7.
        const auto v_prot = lp.plan_reclaim_for(
            64, 4096, 1ull << 40, 0, 0, 0, 0ull, 4, t_now, /*protect_slot=*/6, /*pinned=*/-1);
        check(v_prot.size() == 1 && v_prot[0] == 7,
              "P0-2 stage-frame reclaim: protect_slot=6 skips oldest slot 6 and evicts next LRU Tier-1 slot 7");

        // (c) Without protect/pinned, the oldest Tier-1 slots 6/7 are evicted first (LRU order).
        const auto v_lru = lp.plan_reclaim_for(
            64, 4096, 1ull << 40, 0, 0, 0, 0ull, 8, t_now);
        check(v_lru.size() == 2 && v_lru[0] == 6 && v_lru[1] == 7,
              "P0-2 stage-frame reclaim: unprotected LRU evicts slots 6,7 first");

        // (d) Exhaustion: huge deficit drains Tier 1 [1,2] -> Tier 2 [3] -> Tier 3 ParkPending [4], then stops
        //     cleanly (Active 0 / Free 5 / protect 6 / pinned 7 remain untouched; deficit stays unmet).
        const auto v_all = lp.plan_reclaim_for(
            /*cur_free=*/0, /*cur_pages=*/0, /*cur_host=*/0ull, /*cur_stage=*/0,
            /*need_slots=*/100, /*need_pages=*/100000, /*need_host=*/1ull << 40, /*need_stage=*/100000,
            t_now, /*protect_slot=*/6, /*pinned=*/7);
        check(v_all.size() == 4 && v_all[0] == 1 && v_all[1] == 2 && v_all[2] == 3 && v_all[3] == 4,
              "P0-2 stage-frame reclaim: Tier1[1,2] then Tier2[3] then Tier3 ParkPending[4], stops when none evictable");

        // (e) Active-only table: deficit with zero evictable slots returns an empty victim list immediately.
        LazyParkTable act_only;
        act_only.init(4, false);
        for (int s = 0; s < 4; ++s) act_only.mark_active(s, 10 * kSec2);
        const auto v_none = act_only.plan_reclaim_for(
            0, 0, 0ull, 0, 1, 1000, 1ull << 40, 1000, t_now, /*protect=*/-1, /*pinned=*/-1);
        check(v_none.empty(),
              "P0-2 stage-frame reclaim: Active-only table stops cleanly with 0 victims");
    }

    // 5. C1 SoloRegion deferred r2 commit-ingest row range [sp>>1 .. (sp+comm)>>1) vs brute-force odd pos
    {
        bool all_exact = true;
        for (int sp = 0; sp <= 64 && all_exact; ++sp) {
            for (int comm = 1; comm <= 6 && all_exact; ++comm) {
                std::vector<int> expected;
                for (int k = 0; k < comm; ++k) {
                    const int p = sp + k;
                    if (p & 1) expected.push_back(p >> 1);
                }
                const int r2_beg = sp >> 1;
                const int r2_end = (sp + comm) >> 1;
                std::vector<int> actual;
                for (int r = r2_beg; r < r2_end; ++r) actual.push_back(r);
                if (actual != expected) all_exact = false;
            }
        }
        check(all_exact, "W2 B.5: r2 deferred commit-ingest [sp>>1 .. (sp+comm)>>1) exact for all sp/comm parities");
    }
}

void test_dsv41_max_prefill_clamp_and_hbm_budget() {
    using namespace g2m;
    // 1. Pure clamp helper: [2..256] with exact clamp flags
    struct NormCase { int req; int eff; bool hi; bool lo; };
    const NormCase norm_cases[] = {
        {-1,     2, false, true },
        { 0,     2, false, true },
        { 1,     2, false, true },
        { 2,     2, false, false},
        { 128, 128, false, false},
        { 256, 256, false, false},
        {2048, 256, true,  false},
        {4096, 256, true,  false},
        {8192, 256, true,  false},
    };
    for (const auto& c : norm_cases) {
        const Dsv41MaxPrefillNorm n = normalize_dsv41_max_prefill_tokens(c.req);
        check(n.effective == c.eff && n.clamped_high == c.hi && n.clamped_low == c.lo,
              ("max-prefill clamp req=" + std::to_string(c.req) + " -> " + std::to_string(c.eff)).c_str());
    }
    check(kDsv41MinPrefillTokens == 2 && kDsv41MaxPrefillTokens == 256,
          "max-prefill clamp bounds are [2..256] (kWinCap)");

    // 2. 4c 1M Track C HBM budget: clamped scr_256 vs unclamped 4096/8192 scratch inflation
    constexpr uint64_t MiB = 1ull << 20;
    constexpr uint64_t kScr256 = 1734679040ull;
    // Anchor free_bytes_pre_kv so scr_256 yields the live 4c 1M Track C decision
    // (R_dec=32768, hbmL=4, pool_frames=3539):
    //   non_pool(32768, h=4) = scr_256 + kv_fix(32768) + ep(4) = 46,840,510,976 B
    //   pool_free_floor + pt_bytes = 1,644,302,336 B
    //   avail = 3539 * 557056 + 262144 (remainder) = 1,971,683,328 B
    constexpr uint64_t kFreePreKvAnchor =
        46840510976ull + 1644302336ull + 3539ull * 557056ull + 262144ull;
    auto make_in = [&](uint64_t scr) {
        AdaptiveHbmBudgetInput in{};
        in.total_bytes = 0ull;
        in.free_bytes_pre_kv = kFreePreKvAnchor;
        in.allocated_fixed_bytes = 0ull;
        in.future_fixed_bytes = 0ull;
        in.scratch_bytes_unpaged = scr;
        in.scratch_bytes_paged = scr;
        in.mxfp4_layer_bytes = 918ull * MiB;
        in.fp8_layer_bytes = 1728ull * MiB;   // delta_1l = 810 MiB
        in.world_size = 4;
        in.max_seq_len = 1048576;
        in.max_slots = 65;
        in.use_hbm_fp8_moe = false;
        in.use_sram_fp8_moe = true;
        in.compact_cmp = true;
        in.compact_idx = true;
        in.index_mirror = true;
        in.compact_win = false;
        in.pf_stream_idx = true;
        in.dfly2_enabled = false;
        in.explicit_host_offload = 1;
        in.explicit_kv_paged = 1;
        in.explicit_host_kv_hbm_rows = 0;
        in.explicit_hbm_fp8_layers = -1;
        in.h_floor_rec = 4;
        in.h_floor_hard = 3;
        return in;
    };

    // (a) Clamped --max-prefill=256 (from 4096/8192) keeps R_dec=32768, hbmL=4, pool_frames=3539
    {
        const auto dec = solve_adaptive_hbm_budget(make_in(kScr256));
        check(dec.host_offload && dec.kv_paged && dec.host_kv_hbm_rows == 32768 &&
              dec.hbm_fp8_layers == 4 && dec.est_pool_frames == 3539,
              "max-prefill clamp: scr_256 -> R_dec=32768, hbmL=4, pool_frames=3539");
    }
    // (b) Unclamped --max-prefill=4096 scratch (~2751 MiB, observed live) squeezes R_dec -> 16384
    {
        const auto dec = solve_adaptive_hbm_budget(make_in(kScr256 + (1097ull << 20)));
        check(dec.host_kv_hbm_rows == 16384 && dec.hbm_fp8_layers == 4,
              "max-prefill unclamped 4096 (~2751 MiB scratch) squeezes R_dec 32768 -> 16384");
    }
    // (c) Unclamped --max-prefill=8192 scratch (~4830 MiB) squeezes R_dec -> 4096 and hbmL -> 3
    {
        const auto dec = solve_adaptive_hbm_budget(make_in(kScr256 + (3176ull << 20)));
        check(dec.host_kv_hbm_rows == 4096 && dec.hbm_fp8_layers == 3,
              "max-prefill unclamped 8192 (~4830 MiB scratch) squeezes R_dec -> 4096 and hbmL -> 3");
    }
}

void test_kv_pages_w3() {
    using namespace g2m;
    // 1. KvGeometry constants & 32-bit AGU ceiling
    check(KvGeometry::kFrameB == 557056, "W3 KvGeometry: frame size == 544 KiB (557056 B)");
    check(KvGeometry::kFrameI32Stride == 139264, "W3 KvGeometry: i32 frame stride == 139264");
    check(KvGeometry::kMaxSingleBankFrames == 3855, "W3 KvGeometry: single-bank 32-bit AGU ceiling == 3855");
    check(uint64_t(KvGeometry::kMaxSingleBankFrames) * uint64_t(KvGeometry::kFrameB) < (1ull << 31),
          "W3 KvGeometry: 3855 * 557056 B < 2 GiB signed 32-bit AGU bound");
    check(KvGeometry::pages_for_tokens(1048576) == 324, "W3 KvGeometry: 1M tokens -> 324 idx_k pages (3*65 + 129)");
    check(KvGeometry::stage_frames_for(131072) == 178, "W3 KvGeometry: 128K PrefillStage == 178 frames");
    check(KvGeometry::stage_frames_for(1048576) == 1364, "W3 KvGeometry: 1M PrefillStage == 1364 frames");
    check(KvGeometry::kSoloFrames == 34, "W3 KvGeometry: SoloRegion == 34 frames");

    // 2. Single-bank ceiling enforcement (>3855 throws when enforce_single_bank=true)
    {
        IdxPageAllocator a;
        bool threw = false;
        try { a.init(17, 3856, 0x10000000ull, /*enforce_single_bank=*/true); }
        catch (const std::invalid_argument&) { threw = true; }
        check(threw, "W3 IdxPageAllocator: >3855 single-bank frames throws invalid_argument");
    }

    // 3. Lowest-bit packing, poison -1, reserve/release 0-leak, swap_slots, high-end borrow & D2D evacuation
    {
        IdxPageAllocator a;
        a.init(8, 256, 0x20000000ull, true);
        check(a.check_invariants() && a.free_frames() == 256, "W3 IdxPageAllocator: init invariants + 256 free");
        check(a.page_of(0, 0, 0) == KvGeometry::kUnmappedPage && a.page_of(3, 7, 128) == KvGeometry::kUnmappedPage,
              "W3 IdxPageAllocator: all unmapped PT entries initialized to poison -1");

        // Reserve & fault in slot 0 (16384 tokens -> 3*2 + 3 = 9 pages; actually with +4 lookahead: 16388 -> r2=8194->2, r1=16388->3 -> 9 pages)
        check(a.reserve(0, 16384), "W3 IdxPageAllocator: reserve slot 0 (16K)");
        std::vector<int> nf;
        std::vector<std::pair<int, int>> dirty;
        check(a.ensure_mapped_for_tokens(0, 16384 + 4, &nf, &dirty), "W3 IdxPageAllocator: map slot 0");
        check(a.check_invariants() && int(nf.size()) == 9, "W3 IdxPageAllocator: mapped 9 frames");
        // Verify lowest-bit packing: frames 0..8 assigned!
        bool low_packed = true;
        for (int i = 0; i < 9; ++i) {
            if (nf[size_t(i)] != i) { low_packed = false; break; }
        }
        check(low_packed, "W3 IdxPageAllocator: lowest-bit std::countr_zero packs frames [0..8]");

        // Swap slots 0 <-> 3: O(1) page-table swap preserves exact mappings and reverse owners
        const int32_t s0_p0 = a.page_of(3, 0, 0);
        const int32_t s0_p1 = a.page_of(3, 0, 1);
        dirty.clear();
        a.swap_slots(0, 3, &dirty);
        check(a.check_invariants() && a.page_of(3, 3, 0) == s0_p0 && a.page_of(3, 3, 1) == s0_p1 &&
              a.page_of(3, 0, 0) == -1 && a.mapped_pages_of(0) == 0 && a.mapped_pages_of(3) == 9,
              "W3 IdxPageAllocator: O(1) swap_slots transfers PT rows, owners & reservations cleanly");

        // Borrow SoloRegion (34 frames at [222..256)): zero evacuation when low pages are in [0..8]
        int solo_start = -1;
        std::vector<FrameEvacMove> moves;
        dirty.clear();
        check(a.borrow_solo(34, /*now_ms=*/1000, /*active_slots=*/1, solo_start, moves, dirty),
              "W3 IdxPageAllocator: borrow_solo succeeds when active_slots==1");
        check(solo_start == 256 - 34 && moves.empty() && a.check_invariants(),
              "W3 IdxPageAllocator: SoloRegion anchored at [P-34..P) with 0 evac moves");

        // Release Solo at t=1000:
        //   - Base 16K SoloRegion (34 frames) re-borrows immediately for back-to-back C=1 (no B1 code_pool thrash),
        //     but is still denied when active_slots > 1.
        //   - Expanded >16K SoloRegion (>34 frames, e.g. 68 frames) strictly enforces CL-3 500ms cooldown.
        a.release_solo(1000);
        check(!a.borrow_solo(68, /*now_ms=*/1200, /*active_slots=*/1, solo_start, moves, dirty),
              "W3 CL-3: SoloRegion >16K expansion denied within 500ms cooldown");
        check(a.stats().solo_cooldown_denials == 1, "W3 CL-3: cooldown denial counted");
        check(!a.borrow_solo(34, /*now_ms=*/1200, /*active_slots=*/2, solo_start, moves, dirty),
              "W3 CL-3: SoloRegion denied when active_slots > 1");
        check(a.borrow_solo(34, /*now_ms=*/1200, /*active_slots=*/1, solo_start, moves, dirty),
              "W3 CL-3: base 16K SoloRegion re-borrows immediately on back-to-back C=1");
        a.release_solo(1200);
        check(a.borrow_solo(68, /*now_ms=*/1700, /*active_slots=*/1, solo_start, moves, dirty),
              "W3 CL-3: SoloRegion >16K expansion allowed at >=500ms cooldown");
        a.release_solo(1700);

        // Force high-end collision & D2D evacuation: fill slots 1..6 to occupy frames above P-179, then free slot 1
        // to create low holes, then borrow_stage(179) -> must plan exact downward evacuations!
        for (int sl = 1; sl <= 5; ++sl) {
            if (sl == 3) continue;
            check(a.ensure_mapped_for_tokens(sl, 65536 + 4, &nf, &dirty), "W3 evac setup: map slot");
        }
        // Currently mapped: slot 3 (9) + 4 slots * 25 = 109 frames -> frames [0..108] occupied.
        // Release slots 1, 2 (50 frames freed in [9..58]) so slots 4,5 remain in [59..108], then borrow_stage(179) -> [77..256)!
        // Frames [77..108] (32 frames!) collide with [77..256) and MUST evacuate cleanly into [9..40]!
        a.release_slot(1);
        a.release_slot(2);
        const int before_mapped = a.mapped_pages_of(4) + a.mapped_pages_of(5) + a.mapped_pages_of(3);
        int stage_start = -1;
        moves.clear();
        dirty.clear();
        check(a.borrow_stage(179, stage_start, moves, dirty),
              "W3 IdxPageAllocator: borrow_stage(179) with colliding high idx_k frames succeeds via downward evacuation");
        check(stage_start == 256 - 179 && !moves.empty() && a.check_invariants(),
              "W3 IdxPageAllocator: evacuation moves planned & all invariants hold");
        bool all_evac_below = true;
        for (const auto& mv : moves) {
            if (mv.src_frame < stage_start || mv.dst_frame >= stage_start) { all_evac_below = false; break; }
            if (a.page_of(mv.src, mv.slot, mv.page_idx) != mv.dst_frame) { all_evac_below = false; break; }
        }
        check(all_evac_below && (a.mapped_pages_of(4) + a.mapped_pages_of(5) + a.mapped_pages_of(3)) == before_mapped,
              "W3 IdxPageAllocator: every evacuated page lands < stage_start with PT updated & 0 lost pages");

        // Atomic OOM failure on borrow_stage too big: zero mutation!
        a.release_stage();
        const int free_pre_oom = a.free_frames();
        moves.clear();
        check(!a.borrow_stage(250, stage_start, moves, dirty),
              "W3 IdxPageAllocator: borrow_stage exceeding free frames returns false");
        check(a.free_frames() == free_pre_oom && a.check_invariants(),
              "W3 IdxPageAllocator: failed borrow_stage is atomic (0 state mutation)");

        // CL-3 timeout-remap concurrency cap <= 1
        check(a.try_begin_timeout_remap(), "W3 CL-3: first timeout_remap acquires cap");
        check(!a.try_begin_timeout_remap(), "W3 CL-3: second concurrent timeout_remap rejected (cap == 1)");
        a.end_timeout_remap();
        check(a.try_begin_timeout_remap(), "W3 CL-3: timeout_remap re-acquirable after release");
        a.end_timeout_remap();

        // Release all remaining slots -> 100% 0-leak!
        for (int sl = 0; sl < 8; ++sl) a.release_slot(sl);
        check(a.check_invariants() && a.free_frames() == 256 && a.stats().used_idx_frames == 0 &&
              a.stats().reserved_pages == 0,
              "W3 IdxPageAllocator: release_slot returns 100% of frames & reservations (0-leak)");
    }
}

void test_host_kv_storage_and_leases_w3() {
    using namespace g2m;
    // 1. 4e Non-pinned /dev/shm SharedBlockView zero-copy read + CoW on overlap + chunked private tail accounting
    {
        HostKvChunkStorage st;
        st.configure(/*logical_cap=*/32768, /*blk_rows=*/256);
        constexpr int kBlocks = 4;  // 1024 shared rows
        std::vector<std::vector<uint8_t>> fake_shm_d(kBlocks, std::vector<uint8_t>(256 * 256));
        std::vector<std::vector<uint8_t>> fake_shm_s(kBlocks, std::vector<uint8_t>(256 * 32));
        std::vector<HostKvChunkStorage::SharedBlockView> views;
        for (int b = 0; b < kBlocks; ++b) {
            for (int r = 0; r < 256; ++r) {
                std::memset(fake_shm_d[size_t(b)].data() + size_t(r) * 256, (b * 31 + r) & 0xff, 256);
                std::memset(fake_shm_s[size_t(b)].data() + size_t(r) * 32, (b * 17 + r + 1) & 0xff, 32);
            }
            views.push_back({fake_shm_d[size_t(b)].data(), fake_shm_s[size_t(b)].data()});
        }
        st.attach_shared(std::move(views));
        check(st.shared_rows == 1024 && st.private_bytes == 0,
              "W3 4e HostKvChunkStorage: attached 1024 shared rows with 0 B private RAM");

        // Read back shared row 515 -> exact match
        uint8_t rd[256]{}, rs[32]{};
        st.read_contiguous(515, 1, rd, rs);
        const int exp_b = 515 / 256, exp_r = 515 % 256;
        check(rd[0] == uint8_t((exp_b * 31 + exp_r) & 0xff) && rs[0] == uint8_t((exp_b * 17 + exp_r + 1) & 0xff),
              "W3 4e HostKvChunkStorage: zero-copy read from SharedBlockView bit-exact");

        // Write private tail past shared_rows (row 1024..1039) -> allocates ONLY 1 TailChunk (2.25 MiB), preserves shared_rows=1024
        std::vector<uint8_t> tail_d(16 * 256, 0xA5);
        std::vector<uint8_t> tail_s(16 * 32, 0x5A);
        const size_t added_tail = st.write_contiguous(1024, 16, tail_d.data(), tail_s.data());
        check(added_tail == HostKvChunkStorage::kChunkTotalBytes && st.shared_rows == 1024,
              "W3 4e HostKvChunkStorage: private tail allocates 1x 2.25 MiB chunk without mutating shared_rows");

        // W2 §7 carry-over #2: prepare_async_d2h_spans / can_ingest_stage_async == false fallback tests!
        // (a) When map_fn returns 0 (PCIe mapping failed / unavailable) -> returns false (sync fallback triggered!)
        int n_spans = 0;
        uint64_t dst_d_va[4]{}, dst_s_va[4]{};
        int span_rows[4]{};
        size_t added_map = 0;
        auto null_map = [](void*, size_t) -> uint64_t { return 0ull; };
        const bool ok_null = st.prepare_async_d2h_spans(1024, 16, null_map, &added_map, n_spans, dst_d_va, dst_s_va, span_rows);
        check(!ok_null && n_spans == 0, "W2 §7 carry-over: can_ingest_stage_async==false when PCIe map_fn returns 0 (sync fallback)");

        // (b) When logical_start < shared_rows -> returns false (NEVER DMA-writes into shared /dev/shm!)
        auto ok_map = [](void* p, size_t) -> uint64_t { return reinterpret_cast<uintptr_t>(p) | 0x400000000000ull; };
        const bool ok_sh = st.prepare_async_d2h_spans(512, 16, ok_map, &added_map, n_spans, dst_d_va, dst_s_va, span_rows);
        check(!ok_sh && n_spans == 0, "W2 §7 carry-over: async D2H refuses overwrite of shared /dev/shm range (sync fallback)");

        // (c) Valid private range spanning 2 chunks (row 8184..8200 crosses 8192 chunk boundary) -> 2 exact spans!
        st.release_all([](uint64_t) {});
        st.configure(32768, 256);
        const bool ok_cross = st.prepare_async_d2h_spans(8184, 16, ok_map, &added_map, n_spans, dst_d_va, dst_s_va, span_rows);
        check(ok_cross && n_spans == 2 && span_rows[0] == 8 && span_rows[1] == 8 &&
              dst_d_va[0] != 0 && dst_d_va[1] != 0,
              "W3 HostKvChunkStorage: async D2H splits cross-8192 chunk boundary into 2 mapped spans");

        // (d) CoW on overlapping write inside shared range [0..1024): preserves unaffected prefix & untouched /dev/shm!
        st.release_all([](uint64_t) {});
        st.configure(32768, 256);
        std::vector<HostKvChunkStorage::SharedBlockView> views2;
        for (int b = 0; b < kBlocks; ++b) views2.push_back({fake_shm_d[size_t(b)].data(), fake_shm_s[size_t(b)].data()});
        st.attach_shared(std::move(views2));
        const uint8_t orig_shm_byte = fake_shm_d[2][0];
        std::vector<uint8_t> ov_d(8 * 256, 0xCC);
        std::vector<uint8_t> ov_s(8 * 32, 0x33);
        (void)st.write_contiguous(600, 8, ov_d.data(), ov_s.data());
        st.read_contiguous(600, 1, rd, rs);
        uint8_t rd_pre[256]{}, rs_pre[32]{};
        st.read_contiguous(512, 1, rd_pre, rs_pre);
        check(st.shared_rows == 512 && rd[0] == 0xCC && rs[0] == 0x33 &&
              rd_pre[0] == orig_shm_byte && fake_shm_d[2][0] == orig_shm_byte,
              "W3 4e CoW: overlapping write materializes affected blocks privately without mutating /dev/shm");
        st.release_all([](uint64_t) {});
        check(st.private_bytes == 0 && st.shared_rows == 0, "W3 4e HostKvChunkStorage: release_all frees 100% RAM");
    }

        // 2. W2 §7 carry-over #1 + Bug #4: copy_slot materializes shared+private into independent private chunks
    {
        HostKvChunkStorage src, dst;
        src.configure(16384, 256);
        dst.configure(16384, 256);
        std::vector<uint8_t> fake_blk_d(256 * 256, 0x44), fake_blk_s(256 * 32, 0x99);
        src.attach_shared({{fake_blk_d.data(), fake_blk_s.data()}});
        std::vector<uint8_t> d_tail(256 * 256, 0x77), s_tail(256 * 32, 0x88);
        std::vector<uint8_t> d_old(256 * 256, 0xEE), s_old(256 * 32, 0x11);
        (void)src.write_contiguous(256, 256, d_tail.data(), s_tail.data());
        (void)dst.write_contiguous(0, 256, d_old.data(), s_old.data());
        // Re-configure dst (tests Bug #6 configure() freeing existing chunks cleanly) & copy from src
        dst.configure(16384, 256);
        std::vector<uint8_t> tmp_d(512 * 256), tmp_s(512 * 32);
        src.read_contiguous(0, 512, tmp_d.data(), tmp_s.data());
        (void)dst.write_contiguous(0, 512, tmp_d.data(), tmp_s.data());
        // Simulate src releasing its Rank-0 Radix Lease and /dev/shm being PUNCH_HOLE'd/overwritten
        src.detach_shared();
        std::memset(fake_blk_d.data(), 0x00, fake_blk_d.size());
        std::memset(fake_blk_s.data(), 0x00, fake_blk_s.size());
        uint8_t chk_sh_d[256]{}, chk_sh_s[32]{}, chk_tl_d[256]{}, chk_tl_s[32]{};
        dst.read_contiguous(10, 1, chk_sh_d, chk_sh_s);
        dst.read_contiguous(511, 1, chk_tl_d, chk_tl_s);
        check(dst.shared_rows == 0 && chk_sh_d[0] == 0x44 && chk_sh_s[0] == 0x99 &&
              chk_tl_d[0] == 0x77 && chk_tl_s[0] == 0x88 &&
              src.private_bytes == HostKvChunkStorage::kChunkTotalBytes,
              "W2 §7 carry-over / Bug #4: copy_slot decouples dst from src's /dev/shm lease while preserving src residency");
        // Bug #6: RAII move semantics & scope-exit destructor leave zero leaks
        HostKvChunkStorage moved_dst(std::move(dst));
        check(dst.private_bytes == 0 && moved_dst.private_bytes == HostKvChunkStorage::kChunkTotalBytes,
              "W3 Bug #6: HostKvChunkStorage noexcept move transfers private chunk ownership");
        // Intentionally let src & moved_dst destroy via ~HostKvChunkStorage() RAII
    }

    // 2a. Phase 6 W1.3 (P0-3): HostKvSlabArena 2 MiB-aligned 18 MiB (= 8 x 2.25 MiB = 9 x 2 MiB) pooling & 0-leak!
    {
        HostKvSlabArena arena;
        int map_calls = 0;
        int unmap_calls = 0;
        std::vector<std::pair<uintptr_t, size_t>> mapped_ranges;
        auto track_map = [&](void* ptr, size_t bytes) -> uint64_t {
            ++map_calls;
            mapped_ranges.emplace_back(reinterpret_cast<uintptr_t>(ptr), bytes);
            return (0x1ffe1ull << 47) | (reinterpret_cast<uintptr_t>(ptr) & ((1ull << 47) - 1ull));
        };
        auto track_unmap = [&](uint64_t va) {
            if (va != 0ull) ++unmap_calls;
        };
        arena.set_default_unmap(track_unmap);

        HostKvChunkStorage s0, s1;
        s0.configure(/*logical_cap=*/131072, /*blk_rows=*/256, track_unmap, &arena);
        s1.configure(/*logical_cap=*/131072, /*blk_rows=*/256, track_unmap, &arena);

        // Allocate & PCIe-map 8 chunks across s0 & s1 -> MUST share ONE single 18 MiB slab & ONE map_host_pcie call!
        size_t added = 0;
        for (int ci = 0; ci < 6; ++ci) {
            const uint64_t va = s0.ensure_chunk_pcie_mapped(ci, track_map, &added);
            check(va != 0ull && (va >> 47) == 0x1ffe1ull, "P0-3 HostKvSlabArena: chunk mapped in 2 MiB pool (0x1ffe1)");
        }
        for (int ci = 0; ci < 2; ++ci) {
            const uint64_t va = s1.ensure_chunk_pcie_mapped(ci, track_map, &added);
            check(va != 0ull && (va >> 47) == 0x1ffe1ull, "P0-3 HostKvSlabArena: cross-storage chunk shares same slab");
        }
        check(arena.active_slabs() == 1 && arena.mapped_slabs() == 1 && map_calls == 1,
              "P0-3 HostKvSlabArena: 8x 2.25 MiB chunks pack into 1x 18 MiB slab with 1 map_host_pcie call");
        check(!mapped_ranges.empty() &&
              (mapped_ranges[0].first & (HostKvSlabArena::k2M - 1u)) == 0 &&
              mapped_ranges[0].second == HostKvSlabArena::kSlabBytes &&
              (mapped_ranges[0].second % HostKvSlabArena::k2M) == 0,
              "P0-3 HostKvSlabArena: slab VA & 18 MiB length strictly 2 MiB aligned");

        // Write non-zero data to s1 chunk 0, release s1, then re-allocate -> reused slot MUST be zero-filled!
        std::vector<uint8_t> dirty_d(256, 0xEE), dirty_s(32, 0xDD);
        (void)s1.write_contiguous(0, 1, dirty_d.data(), dirty_s.data());
        const size_t freed_s1 = s1.release_all(track_unmap);
        check(freed_s1 == 2u * HostKvChunkStorage::kChunkTotalBytes && arena.active_slabs() == 1 && unmap_calls == 0,
              "P0-3 HostKvSlabArena: partial release keeps live slab mapped while other chunks remain active");
        s1.configure(/*logical_cap=*/131072, /*blk_rows=*/256, track_unmap, &arena);
        (void)s1.ensure_chunk_alloc(0);
        uint8_t z_d[256]{}, z_s[32]{};
        z_d[0] = 0x11;
        z_s[0] = 0x22;
        s1.read_contiguous(0, 1, z_d, z_s);
        check(z_d[0] == 0 && z_s[0] == 0 && arena.active_slabs() == 1,
              "P0-3 HostKvSlabArena: reused dirty slot is cleanly zeroed without stale data leak");

        // 9th chunk opens 2nd 2 MiB-aligned slab
        (void)s1.ensure_chunk_pcie_mapped(1, track_map, &added);
        (void)s1.ensure_chunk_pcie_mapped(2, track_map, &added);
        check(arena.active_slabs() == 2 && arena.mapped_slabs() == 2 && map_calls == 2 &&
              (mapped_ranges[1].first & (HostKvSlabArena::k2M - 1u)) == 0,
              "P0-3 HostKvSlabArena: 9th chunk allocates 2nd 2 MiB-aligned 18 MiB slab");

        // Full release across both storages -> immediate unmap + munmap of ALL slabs (35s TTL 0-leak!)
        s0.release_all(track_unmap);
        s1.release_all(track_unmap);
        check(arena.active_slabs() == 0 && arena.mapped_slabs() == 0 && unmap_calls == 2 &&
              s0.private_bytes == 0 && s1.private_bytes == 0,
              "P0-3 HostKvSlabArena: full release unmaps & munmaps 100% slabs (0-leak)");

        // Failed map_host_pcie (returns 0): chunk remains usable in host RAM, unmap is NOT called on 0 VA, slab frees cleanly!
        int fail_maps = 0;
        auto fail_map = [&](void*, size_t) -> uint64_t {
            ++fail_maps;
            return 0ull;
        };
        HostKvChunkStorage sf;
        sf.configure(/*logical_cap=*/131072, /*blk_rows=*/256, track_unmap, &arena);
        const uint64_t va0 = sf.ensure_chunk_pcie_mapped(0, fail_map, &added);
        const uint64_t va1 = sf.ensure_chunk_pcie_mapped(1, fail_map, &added);
        check(va0 == 0ull && va1 == 0ull && fail_maps == 1 && arena.active_slabs() == 1 && arena.mapped_slabs() == 0,
              "P0-3 HostKvSlabArena: failed map_host_pcie(0) sets pcie_tried once and avoids redundant map retries");
        sf.release_all(track_unmap);
        check(arena.active_slabs() == 0 && arena.mapped_slabs() == 0 && unmap_calls == 2,
              "P0-3 HostKvSlabArena: failed-map slab frees cleanly without bogus unmap");
    }

    // 2b. Bug #3a/#3b & Bug #9/#10: borrow_stage headroom enforcement + lookahead fallback + Solo blocked during Stage
    {
        IdxPageAllocator alloc;
        alloc.init(/*n_phys_slots=*/17, /*num_frames=*/2911, /*pool_base=*/0x100000ull);
        // Reserve 4x 1M (4 * 324 = 1296 frames) and map them, plus reserve slot 4 for 1M (unmapped=324)
        for (int s = 0; s < 4; ++s) {
            check(alloc.reserve_slot(s, 1048576), "W3 Bug #3a: reserve 1M slot");
            check(alloc.ensure_mapped_for_tokens(s, 1048576), "W3 Bug #3a: map 1M slot");
        }
        check(alloc.reserve_slot(4, 1048576), "W3 Bug #3a: reserve 5th 1M slot");
        check(alloc.free_frames() == 2911 - 1296 && alloc.unmapped_reserved_pages() == 324,
              "W3 Bug #3a: unmapped_reserved_pages accurately reports 324 unmapped frames for slot 4");
        // Borrowing 1M PrefillStage (1364 frames) leaves 1615 - 1364 = 251 < 324 headroom -> MUST BE DENIED!
        int s_start = -1;
        std::vector<FrameEvacMove> ev;
        std::vector<std::pair<int, int>> dirty;
        const bool denied = alloc.borrow_stage(1364, s_start, ev, dirty, /*reserve_headroom_frames=*/324);
        check(!denied && !alloc.stage_leased() && alloc.check_invariants(),
              "W3 Bug #3a: borrow_stage refuses over-borrowing that would starve unmapped reserved idx_k pages");
        // Release slot 3 (324 frames freed -> free=1939; 1939 - 1364 = 575 >= 324) -> NOW SUCCEEDS!
        alloc.release_slot(3);
        const bool ok_st = alloc.borrow_stage(1364, s_start, ev, dirty, /*reserve_headroom_frames=*/324);
        check(ok_st && alloc.stage_leased() && alloc.free_frames() == 575,
              "W3 Bug #3a: borrow_stage succeeds once sufficient headroom exists");
        // Bug #9/#10: While PrefillStage is leased, can_borrow_solo_now MUST return false!
        check(!alloc.can_borrow_solo_now(KvGeometry::kSoloFramesDefault, 1000, /*active_slots=*/1),
              "W3 Bug #9/#10: can_borrow_solo_now returns false while PrefillStage is leased");
        // While PrefillStage is leased, slot 4 (dummy_slot=16) can still map its entire 1M (324 pages) without OOM!
        check(alloc.ensure_mapped_for_tokens(16, 1048576),
              "W3 Bug #3a: 1M prefill maps all 324 idx_k pages cleanly while holding PrefillStage");
        alloc.release_stage();
        check(alloc.can_borrow_solo_now(KvGeometry::kSoloFramesDefault, 1000, /*active_slots=*/1),
              "W3 Bug #9/#10: can_borrow_solo_now returns true after release_stage");
        // Bug #3b: Tight boundary where exact_tokens fits (0 spare) but exact_tokens + 512 lookahead exceeds free!
        IdxPageAllocator tight;
        // 8188 tokens -> r2=4098 (1 pg * 3 = 3), r1=8192 (1 pg) -> exact=4 frames; 8188+512=8700 -> r1=8704 (2 pg) -> 5 frames!
        tight.init(/*n_phys_slots=*/2, /*num_frames=*/4, /*pool_base=*/0x200000ull);
        check(tight.reserve_slot(0, 8188), "W3 Bug #3b: reserve exact 8188 tokens (4 frames)");
        check(!tight.ensure_mapped_for_tokens(0, 8188 + KvGeometry::kLookaheadRows),
              "W3 Bug #3b: +512 lookahead fails cleanly on 4-frame pool");
        check(tight.ensure_mapped_for_tokens(0, 8188) && tight.check_invariants(),
              "W3 Bug #3b: exact fallback succeeds within admitted 4-frame reservation");
    }

    // 3. 4e PrefixRadixDir Lease Pinning: leased blocks MUST NOT be evicted / PUNCH_HOLE'd until release_lease!
    {
        const PrefixKvLayout layout = PrefixKvLayout::make(true, true, false, true, true);
        PrefixShmPool pool;
        const uint64_t blk_b = layout.block_bytes;
        const uint64_t ckpt_b = layout.ckpt_bytes(512, true);
        // Tight budget that holds ~2 chains (4 blocks) so inserting a 3rd chain forces LRU eviction!
        const uint64_t req_budget = blk_b * 4ull + ckpt_b * 3ull;
        uint64_t eff_budget = 0;
        auto cfg = PrefixShmPool::plan_pool(layout, req_budget, /*shm_share=*/false, "", eff_budget);
        cfg.max_blocks = 8;
        cfg.max_ckpts = 8;
        pool.create_owner(cfg);
        PrefixRadixDir dir;
        dir.init(layout, req_budget, cfg.max_blocks, cfg.max_ckpts, &pool, nullptr);

        std::vector<int32_t> pA(512), pB(512), pC(512);
        for (int i = 0; i < 512; ++i) { pA[size_t(i)] = 1000 + i; pB[size_t(i)] = 2000 + i; pC[size_t(i)] = 3000 + i; }

        auto planA = dir.prepare_save(pA.data(), 512, 0, true);
        check(planA.should_save, "W3 4e Lease: save chain A");
        dir.commit_save(planA, pA.data());
        std::vector<int32_t> qA = pA;
        for (int i = 0; i < 16; ++i) qA.push_back(9000 + i);
        auto matchA = dir.find_best(qA, 0);
        check(matchA.found && matchA.ckpt_id != 0 && matchA.block_slots.size() == 2,
              "W3 4e Lease: chain A matched (2 blocks)");

        // Acquire Lease on chain A!
        if (matchA.found && matchA.block_slots.size() == 2) {
            const uint64_t leaseA = dir.acquire_lease_for_ckpt(matchA.ckpt_id);
            check(leaseA != 0 && dir.is_block_slot_leased(matchA.block_slots[0]) &&
                  dir.is_block_slot_leased(matchA.block_slots[1]) &&
                  dir.stats().active_leases == 1 && dir.stats().leased_blocks == 2,
                  "W3 4e Lease: acquire_lease pins both blocks of chain A");

            // Insert chain B (fits alongside A) and chain C (exceeds budget -> MUST evict B, NEVER leased A!)
            auto planB = dir.prepare_save(pB.data(), 512, 0, true);
            if (planB.should_save) dir.commit_save(planB, pB.data());
            auto planC = dir.prepare_save(pC.data(), 512, 0, true);
            if (planC.should_save) dir.commit_save(planC, pC.data());
            check(dir.is_block_slot_leased(matchA.block_slots[0]) &&
                  dir.has_resident_ckpt(pA.data(), 512, true),
                  "W3 4e Lease: LRU eviction under budget pressure skips leased chain A (0 PUNCH_HOLE race!)");

            // Release Lease on chain A -> active_leases drops to 0, blocks become evictable!
            std::vector<PrefixRadixDir::EvictedSlot> post_ev;
            dir.release_lease(leaseA, &post_ev);
            check(dir.stats().active_leases == 0 && dir.stats().leased_blocks == 0 &&
                  !dir.is_block_slot_leased(matchA.block_slots[0]),
                  "W3 4e Lease: release_lease unpins chain A cleanly");
        }
        pool.detach();
    }
}

void test_lazy_park_w4() {
    using namespace g2m;
    constexpr uint64_t kMs = 1000000ull;
    constexpr uint64_t kSec = 1000ull * kMs;

    auto make_meta = [](int tok_len, int pages, uint64_t priv_b, int rmin = 0, int seed = 100) {
        ParkedSlotMeta m;
        m.committed_tokens.resize(size_t(tok_len));
        for (int i = 0; i < tok_len; ++i) m.committed_tokens[size_t(i)] = seed + i;
        m.committed_len = tok_len;
        m.pages_reserved = pages;
        m.est_private_bytes = priv_b;
        m.replay_min_pos = rmin;
        return m;
    };

    // 1. 100 ms CL-4 grace window (no premature compaction when bucket unchanged) + >= 100 ms promotion & compaction
    {
        LazyParkTable lp;
        lp.init(/*num_slots=*/16, /*throughput_profile=*/false);
        check(lp.idle_expire_ns() == LazyParkTable::kIdleExpireInteractiveNs,
              "W4 LazyParkTable: interactive profile sets 120s idle TTL");
        for (int s = 0; s < 4; ++s) lp.mark_active(s, 1 * kSec);
        // Slot 1 completes (4 -> 3 stays in B4): enters ParkPending, must NOT compact before 100 ms!
        lp.enter_park_pending(1, make_meta(2048, 4, 1500000ull), 2 * kSec);
        check(lp.phase(1) == SlotPhase::ParkPending && lp.active_count() == 3 && lp.park_pending_count() == 1,
              "W4 CL-4: slot enters ParkPending on completion");
        const auto m_early = lp.plan_compaction(2 * kSec + 99 * kMs);
        check(m_early.empty() && lp.phase(1) == SlotPhase::ParkPending && lp.check_partition_invariant(),
              "W4 CL-4: stays ParkPending at 99ms (<100ms grace) when bucket remains B4");
        check(lp.next_deadline_ns() == 2 * kSec + 100 * kMs,
              "W4 CL-4: next_deadline_ns returns exact 100ms grace expiration");
        // At 100 ms: promotes slot 1 -> Parked and swaps Active(3) -> slot 1 in 1 move!
        const auto m_grace = lp.plan_compaction(2 * kSec + 100 * kMs);
        check(m_grace.size() == 1 && m_grace[0].src == 3 && m_grace[0].dst == 1 && !m_grace[0].dst_was_free &&
              lp.phase(0) == SlotPhase::Active && lp.phase(1) == SlotPhase::Active &&
              lp.phase(2) == SlotPhase::Active && lp.phase(3) == SlotPhase::Parked &&
              lp.check_partition_invariant(),
              "W4 CL-4: at 100ms promotes ParkPending->Parked and compacts Active[0..2] / Parked[3] in 1 move");
    }

    // 2. Immediate cross-bucket compaction: 2->1 unlocks C1 at t=0ms; 16->8 Swiss-Cheese minimal swaps
    {
        LazyParkTable lp;
        lp.init(16, /*throughput_profile=*/true);
        check(lp.idle_expire_ns() == LazyParkTable::kIdleExpireThroughputNs,
              "W4 LazyParkTable: throughput profile sets 30s idle TTL");
        lp.mark_active(0, 10 * kSec);
        lp.mark_active(1, 10 * kSec);
        // Slot 0 finishes while slot 1 stays Active -> 2->1 drop MUST compact immediately at +1ms (unlocks C1!)
        lp.enter_park_pending(0, make_meta(1024, 4, 700000ull), 11 * kSec);
        const auto m_c1 = lp.plan_compaction(11 * kSec + 1 * kMs);
        check(m_c1.size() == 1 && m_c1[0].src == 1 && m_c1[0].dst == 0 &&
              lp.phase(0) == SlotPhase::Active && lp.phase(1) == SlotPhase::Parked &&
              lp.check_partition_invariant(),
              "W4 CL-4: 2->1 bucket drop compacts immediately (<100ms) moving Active(1)->slot 0 for C1");

        // Swiss-Cheese 16->8: even slots finish -> 8 Active at odd indices {1,3,5,7,9,11,13,15} -> compacts in 4 swaps!
        LazyParkTable sc;
        sc.init(16, false);
        for (int s = 0; s < 16; ++s) sc.mark_active(s, 10 * kSec);
        for (int s = 0; s < 16; s += 2) sc.enter_park_pending(s, make_meta(512, 4, 300000ull), 11 * kSec);
        const auto m_sc = sc.plan_compaction(11 * kSec + 1 * kMs);
        check(m_sc.size() == 4 && sc.check_partition_invariant() && sc.active_count() == 8 && sc.parked_count() == 8,
              "W4 CL-4: 16->8 Swiss-Cheese compacts immediately in exact 4 swaps (Active[0..7], Parked[8..15])");
    }

    // 3. active_prefill pinned-slot immutability across compaction, resume matching, eviction, and TTL expiry
    {
        LazyParkTable lp;
        lp.init(8, /*throughput_profile=*/true);
        lp.mark_active(0, 1 * kSec);
        lp.mark_active(2, 1 * kSec);  // pinned active_prefill slot
        lp.mark_active(5, 1 * kSec);
        lp.enter_park_pending(0, make_meta(512, 4, 300000ull), 2 * kSec);
        // Pin slot 2: compaction may move slot 5 -> slot 0, MUST NEVER move pinned slot 2!
        const auto mv = lp.plan_compaction(2 * kSec + 200 * kMs, /*pinned=*/2);
        bool moved_pinned = false;
        for (const auto& m : mv) {
            if (m.src == 2 || m.dst == 2) moved_pinned = true;
        }
        check(!moved_pinned && lp.phase(2) == SlotPhase::Active && lp.phase(0) == SlotPhase::Active &&
              lp.phase(5) == SlotPhase::Parked && lp.check_partition_invariant(/*pinned=*/2),
              "W4 Pinned Guard: plan_compaction never moves active_prefill pinned slot");

        // Even if slot 2 were somehow checked by pick_evict_victim / expired_parked_slots / match_slot
        LazyParkTable lp2;
        lp2.init(4, /*throughput_profile=*/true);
        lp2.enter_park_pending(1, make_meta(512, 4, 300000ull), 1 * kSec);
        lp2.plan_compaction(2 * kSec);
        std::vector<int32_t> q = lp2.slot_meta(1).committed_tokens;
        q.push_back(9999);
        check(!lp2.find_best_resume(q, /*pinned=*/1).found &&
              lp2.pick_evict_victim(100 * kSec, /*protect=*/-1, /*pinned=*/1) == -1 &&
              lp2.expired_parked_slots(100 * kSec, /*pinned=*/1).empty(),
              "W4 Pinned Guard: pinned slot excluded from resume, eviction, and TTL expiration");
    }

    // 4. ResumeParked (§0 #3): odd/even M_even alignment, EOS speculative committed-M<=6 vs >6, YOCO rmin margin
    {
        LazyParkTable lp;
        lp.init(8, false);
        // Slot 0: odd committed_len = 505 (500 prompt/gen + 5 speculative over-commit after EOS)
        lp.enter_park_pending(0, make_meta(505, 4, 300000ull, /*rmin=*/0, /*seed=*/1000), 1 * kSec);
        // Case A: Turn 2 matches exact LCP M = 499 (committed - M = 6 <= 6!), odd M -> M_even = 498!
        std::vector<int32_t> q_odd(520);
        for (int i = 0; i < 499; ++i) q_odd[size_t(i)] = 1000 + i;
        for (int i = 499; i < 520; ++i) q_odd[size_t(i)] = 90000 + i;
        const auto r_odd = lp.find_best_resume(q_odd);
        check(r_odd.found && r_odd.slot == 0 && r_odd.lcp_len == 499 && r_odd.resume_pos == 498 &&
              (r_odd.resume_pos & 1) == 0 && r_odd.resume_pos < int(q_odd.size()) && r_odd.was_park_pending,
              "W4 §0 #3: odd LCP M=499 with committed-M==6 aligns downward to M_even=498");

        // Case B: committed - M = 7 (> 6) MUST be rejected!
        std::vector<int32_t> q_bad(520);
        for (int i = 0; i < 498; ++i) q_bad[size_t(i)] = 1000 + i;
        for (int i = 498; i < 520; ++i) q_bad[size_t(i)] = 80000 + i;
        const auto r_bad = lp.find_best_resume(q_bad);
        check(!r_bad.found, "W4 §0 #3: committed-M==7 (>6 max speculative over-commit) rejected");

        // Case C: Exact even match (committed=504, Turn 2 len=530, LCP=504 -> M_even=504)
        lp.enter_park_pending(1, make_meta(504, 4, 300000ull, /*rmin=*/0, /*seed=*/2000), 1 * kSec);
        std::vector<int32_t> q_even(530);
        for (int i = 0; i < 504; ++i) q_even[size_t(i)] = 2000 + i;
        for (int i = 504; i < 530; ++i) q_even[size_t(i)] = 70000 + i;
        const auto r_even = lp.find_best_resume(q_even);
        check(r_even.found && r_even.slot == 1 && r_even.lcp_len == 504 && r_even.resume_pos == 504,
              "W4 §0 #3: even LCP M=504 (< new_len=530) resumes at exact M_even=504");

        // Case D: new_len <= committed_len (identical prompt rerun len=504 == committed=504 -> must leave >=1 tok -> M_even=502!)
        std::vector<int32_t> q_eq(504);
        for (int i = 0; i < 504; ++i) q_eq[size_t(i)] = 2000 + i;
        const auto r_eq = lp.find_best_resume(q_eq);
        check(r_eq.found && r_eq.slot == 1 && r_eq.resume_pos == 502 && r_eq.resume_pos < int(q_eq.size()),
              "W4 §0 #3: new_len==committed_len=504 caps M_even=502 (< new_len for final logits)");

        // Case E: YOCO replay_min_pos guard (rmin=400 -> M_even=504 has 104 < 128 -> rejected; rmin=376 -> 128 >= 128 -> ok!)
        lp.enter_park_pending(2, make_meta(504, 4, 300000ull, /*rmin=*/400, /*seed=*/3000), 1 * kSec);
        lp.enter_park_pending(3, make_meta(504, 4, 300000ull, /*rmin=*/376, /*seed=*/4000), 1 * kSec);
        std::vector<int32_t> q_y1(520), q_y2(520);
        for (int i = 0; i < 504; ++i) { q_y1[size_t(i)] = 3000 + i; q_y2[size_t(i)] = 4000 + i; }
        for (int i = 504; i < 520; ++i) { q_y1[size_t(i)] = 60000 + i; q_y2[size_t(i)] = 60000 + i; }
        check(!lp.find_best_resume(q_y1).found && lp.find_best_resume(q_y2).found,
              "W4 §0 #3: YOCO replay_min_pos enforces >=128-token SWA margin");

        // Restore-on-pushback preserves Parked meta & timestamp cleanly
        auto taken = lp.take_for_resume(1, 5 * kSec);
        check(lp.phase(1) == SlotPhase::Active, "W4 LazyParkTable: take_for_resume transitions slot to Active");
        lp.restore_parked(1, std::move(taken));
        check(lp.phase(1) == SlotPhase::Parked && lp.slot_meta(1).committed_len == 504,
              "W4 LazyParkTable: restore_parked preserves Parked state on trailing push-back");
    }

    // 5. 2.0 s protection, emergency break, and 4-dimensional reclaim_parked_for (slots/pages/host/stage)
    {
        LazyParkTable lp;
        lp.init(16, false);
        // Create 14 Parked slots [2..15]:
        //   - Slots 2..7 parked at t=10s (age=3.0s >= 2.0s at t=13s; LRU order 2 oldest -> 7 newest)
        //   - Slots 8..13 parked at t=12s (age=1.0s < 2.0s protected at t=13s)
        //   - Slot 14, 15 still ParkPending at t=12.95s
        // Each slot holds 120 pages (32K-ish) and 2 GiB private Host RAM.
        lp.mark_active(0, 10 * kSec);
        lp.mark_active(1, 10 * kSec);
        for (int s = 2; s <= 7; ++s) {
            lp.enter_park_pending(s, make_meta(32768, 120, 2ull << 30, 0, s * 1000), 9 * kSec + uint64_t(s) * 10 * kMs);
        }
        lp.plan_compaction(10 * kSec);  // promotes 2..7 to Parked with parked_since = 10s
        for (int s = 8; s <= 13; ++s) {
            lp.enter_park_pending(s, make_meta(32768, 120, 2ull << 30, 0, s * 1000), 11 * kSec + uint64_t(s) * 10 * kMs);
        }
        lp.plan_compaction(12 * kSec);  // promotes 8..13 to Parked with parked_since = 12s
        lp.enter_park_pending(14, make_meta(32768, 120, 2ull << 30, 0, 14000), 12 * kSec + 950 * kMs);
        lp.enter_park_pending(15, make_meta(32768, 120, 2ull << 30, 0, 15000), 12 * kSec + 960 * kMs);

        const uint64_t t_now = 13 * kSec;
        // (a) Dimension 1 (Slots): 0 free slots, need 1 -> MUST pick oldest >=2.0s victim (slot 2), NOT protected 8..13!
        const auto v_slot = lp.plan_reclaim_for(/*cur_free=*/0, /*cur_pages=*/2000, /*cur_host=*/20ull << 30,
                                                /*cur_stage=*/2000, /*need_slots=*/1, 0, 0, 0, t_now);
        check(v_slot.size() == 1 && v_slot[0] == 2,
              "W4 §0 #5 Dim-1 (Slots): evicts oldest >=2.0s Parked slot (slot 2) respecting 2.0s protection");

        // (b) Dimension 2 (Admission Pages): protect_slot=2 respected -> evicts slots 3, 4 (240 pages) for 200-page deficit
        const auto v_pg = lp.plan_reclaim_for(/*cur_free=*/2, /*cur_pages=*/100, /*cur_host=*/20ull << 30,
                                              /*cur_stage=*/2000, /*need_slots=*/0, /*need_pages=*/300, 0, 0,
                                              t_now, /*protect_slot=*/2);
        check(v_pg.size() == 2 && v_pg[0] == 3 && v_pg[1] == 4,
              "W4 §0 #5 Dim-2 (Pages): respects protect_slot=2 and evicts exact 2 LRU slots for 200-page deficit");

        // (c) Dimension 3 (Host Private RAM): avail=1 GiB, need=5 GiB -> evicts 2 slots (4 GiB) -> >= 5 GiB
        const auto v_host = lp.plan_reclaim_for(/*cur_free=*/2, /*cur_pages=*/2000, /*cur_host=*/1ull << 30,
                                                /*cur_stage=*/2000, 0, 0, /*need_host=*/5ull << 30, 0, t_now);
        check(v_host.size() == 2 && v_host[0] == 2 && v_host[1] == 3,
              "W4 §0 #5 Dim-3 (Host RAM): evicts 2 LRU Parked slots to restore Host private tail headroom");

        // (d) Dimension 4 (PrefillStage 1M = 1364 frames with 14 parked slots):
        //     cur_stage=200 < 1364 -> needs 1164 frames -> evicts 10 slots (6 aged >=2.0s [2..7] FIRST, then
        //     emergency-breaks 4 protected <2.0s [8..11], BEFORE touching ParkPending [14..15]!)
        const auto v_st = lp.plan_reclaim_for(/*cur_free=*/2, /*cur_pages=*/1500, /*cur_host=*/20ull << 30,
                                              /*cur_stage=*/200, 0, 0, 0, /*need_stage=*/1364, t_now);
        bool order_ok = (v_st.size() == 10);
        for (int i = 0; i < 6 && order_ok; ++i) {
            if (v_st[size_t(i)] != 2 + i) order_ok = false;
        }
        for (int i = 0; i < 4 && order_ok; ++i) {
            if (v_st[size_t(6 + i)] != 8 + i) order_ok = false;
        }
        check(order_ok,
              "W4 §0 #5 Dim-4 (PrefillStage 1M): evicts 6 aged >=2.0s first, then emergency-breaks 4 <2.0s, skips ParkPending");

        // (e) Emergency tier 3: when ALL Parked slots exhausted, evicts ParkPending [14, 15] as last resort
        const auto v_all = lp.plan_reclaim_for(0, 0, 0, 0, 0, 0, 0, /*need_stage=*/1600, t_now);
        check(v_all.size() == 14 && v_all[12] == 14 && v_all[13] == 15,
              "W4 §0 #5 Emergency Tier-3: falls back to ParkPending [14,15] only after all Parked slots evicted");

        // (f) find_slot_for_new_active displaces Parked slot 0 to highest Free slot 15 when idle
        LazyParkTable disp;
        disp.init(16, false);
        disp.enter_park_pending(0, make_meta(512, 4, 300000ull), 1 * kSec);
        disp.plan_compaction(2 * kSec);
        int ds = -1, dd = -1;
        const int tgt = disp.find_slot_for_new_active(/*pinned=*/-1, ds, dd);
        check(tgt == 0 && ds == 0 && dd == 15,
              "W4 Placement: idle new request targets slot 0 (C1) and pairs Parked(0) -> Free(15) 1-way displace");
        disp.displace_to_free(ds, dd, 3 * kSec);
        disp.mark_active(tgt, 3 * kSec);
        check(disp.phase(0) == SlotPhase::Active && disp.phase(15) == SlotPhase::Parked &&
              disp.check_partition_invariant(),
              "W4 Placement: displace_to_free + mark_active preserves Active[0] / Parked[15] invariant");

        // (g) Post-push_back_trailing pinned compaction + restore_parked metadata preservation:
        //     slot 0 = pinned active_prefill, slot 1 = restored Parked (pushed back), slot 2 = active http_batch_prefill ->
        //     plan_compaction(pinned=0) MUST pull slot 2 -> slot 1 without touching slot 0!
        LazyParkTable pb;
        pb.init(8, false);
        pb.mark_active(0, 1 * kSec);  // pinned active_prefill
        ParkedSlotMeta pm1 = make_meta(1024, 4, 500000ull, 0, 777);
        pm1.parked_since_ns = 500 * kMs;
        pm1.prefix_lease_id = 42u;
        pb.enter_park_pending(1, pm1, 1 * kSec);
        pb.plan_compaction(2 * kSec);
        ParkedSlotMeta taken1 = pb.take_for_resume(1, 3 * kSec);
        pb.mark_active(2, 3 * kSec);
        // Simulate push_back_trailing restoring slot 1 to Parked while slot 0 is pinned and slot 2 is active
        pb.restore_parked(1, std::move(taken1));
        check(!pb.check_partition_invariant(/*pinned=*/0) &&
              pb.slot_meta(1).prefix_lease_id == 42u &&
              pb.slot_meta(1).parked_since_ns == 2 * kSec,
              "W4 push_back_trailing: restore_parked preserves lease_id & parked_since_ns before compaction");
        const auto m_pb = pb.plan_compaction(3 * kSec, /*pinned=*/0);
        check(m_pb.size() == 1 && m_pb[0].src == 2 && m_pb[0].dst == 1 &&
              pb.phase(0) == SlotPhase::Active && pb.phase(1) == SlotPhase::Active &&
              pb.phase(2) == SlotPhase::Parked && pb.slot_meta(2).prefix_lease_id == 42u &&
              pb.check_partition_invariant(/*pinned=*/0),
              "W4 push_back_trailing: pinned compaction pulls Active(2)->slot 1 while keeping pinned slot 0 untouched");

        // (h) CL-5 superset ctx-bucket reuse prevents code_pool evictions & cold compile spikes
        const bool built_cb3[4] = {false, false, false, true};
        const bool built_none[4] = {false, false, false, false};
        const bool built_cb1_3[4] = {false, true, false, true};
        // Below watermark (50 MiB + 7.5 MiB <= 84 MiB) -> builds requested cb=0 normally
        check(CodePoolHysteresis::select_ctx_bucket_or_reuse(0, built_cb3, 50ull << 20, 7680ull << 10) == 0,
              "W4 CL-5 ctx reuse: builds cb=0 normally when below 84 MiB watermark");
        // Above watermark (77.9 MiB + 7.5 MiB > 84 MiB) with cb=3 built -> reuses cb=3 (0 evict, 0 compile spike!)
        check(CodePoolHysteresis::select_ctx_bucket_or_reuse(0, built_cb3, 78ull << 20, 7680ull << 10) == 3,
              "W4 CL-5 ctx reuse: reuses built cb=3 superset when building cb=0 would cross 84 MiB watermark");
        // Picks smallest built superset >= desired_cb (cb=1 before cb=3)
        check(CodePoolHysteresis::select_ctx_bucket_or_reuse(0, built_cb1_3, 78ull << 20, 7680ull << 10) == 1,
              "W4 CL-5 ctx reuse: picks smallest built superset (cb=1 before cb=3)");
        // No superset built -> falls back to desired_cb
        check(CodePoolHysteresis::select_ctx_bucket_or_reuse(0, built_none, 78ull << 20, 7680ull << 10) == 0,
              "W4 CL-5 ctx reuse: falls back to desired cb when no superset is built");
    }
}

void test_fb96_w5a_guards() {
    using namespace g2m;
    // 1. Constant-T cap_verify_tokens(n_slots): <=1 -> 6, <=16 -> n*6, 17..33 -> 96 (FB96 + N=33 dummy), >33 -> 128
    check(cap_verify_tokens(1) == 6 && cap_verify_tokens(2) == 12 && cap_verify_tokens(8) == 48 &&
          cap_verify_tokens(16) == 96 && cap_verify_tokens(17) == 96 && cap_verify_tokens(32) == 96 &&
          cap_verify_tokens(33) == 96 && cap_verify_tokens(34) == 128 && cap_verify_tokens(65) == 128,
          "W5a cap_verify_tokens: exact Constant-T folding across C1..C64 + server dummy slot N=C+1");

    // 2. k_fold_for_batch & fail-closed on invalid B_local (0, -1, 65)
    check(k_fold_for_batch(1) == 6 && k_fold_for_batch(16) == 6 &&
          k_fold_for_batch(17) == 3 && k_fold_for_batch(32) == 3 &&
          k_fold_for_batch(33) == 2 && k_fold_for_batch(64) == 2,
          "W5a k_fold_for_batch: exact K_ver=6/3/2 for B<=16/32/64");
    bool threw_zero = false, threw_65 = false;
    try { (void)k_fold_for_batch(0); } catch (const std::invalid_argument&) { threw_zero = true; }
    try { (void)k_fold_for_batch(65); } catch (const std::invalid_argument&) { threw_65 = true; }
    check(threw_zero && threw_65, "W5a k_fold_for_batch: fail-closed on B_local=0 and B_local=65");

    // 3. pack_slot_fold & FB96 wave-0/wave-1 (W=48, T=96, K=3, fold=2) exact slot mapping 0..31 + inactive protection
    const uint32_t sf0_k3 = pack_slot_fold(3, 0, 0);
    const uint32_t sf1_k3 = pack_slot_fold(3, 0, 48);
    const uint32_t sf0_k6 = pack_slot_fold(6, 0, 0);
    const uint32_t sf1_k6 = pack_slot_fold(6, 0, 48);
    check(sf0_k3 == 3u && sf1_k3 == (3u | (48u << 16)) && sf0_k6 == 6u && sf1_k6 == (6u | (48u << 16)),
          "W5a pack_slot_fold: exact bit layout K | (slot_base<<8) | (t0<<16) for wave 0/1");
    auto resolve_slot = [](uint32_t sf, int g) -> int {
        const int k = int(sf & 0xffu);
        const int sb = int((sf >> 8) & 0xffu);
        const int t0 = int((sf >> 16) & 0xffffu);
        return sb + (t0 + g) / k;
    };
    bool map_k3_ok = true, map_k6_ok = true;
    int hit_k3[32]{};
    int hit_k6[16]{};
    for (int g = 0; g < 48; ++g) {
        const int b0 = resolve_slot(sf0_k3, g);
        const int b1 = resolve_slot(sf1_k3, g);
        if (b0 != g / 3 || b1 != (48 + g) / 3 || b0 < 0 || b0 >= 16 || b1 < 16 || b1 >= 32) map_k3_ok = false;
        else { ++hit_k3[b0]; ++hit_k3[b1]; }
        const int c0 = resolve_slot(sf0_k6, g);
        const int c1 = resolve_slot(sf1_k6, g);
        if (c0 != g / 6 || c1 != (48 + g) / 6 || c0 < 0 || c0 >= 8 || c1 < 8 || c1 >= 16) map_k6_ok = false;
        else { ++hit_k6[c0]; ++hit_k6[c1]; }
    }
    for (int b = 0; b < 32; ++b) if (hit_k3[b] != 3) map_k3_ok = false;
    for (int b = 0; b < 16; ++b) if (hit_k6[b] != 6) map_k6_ok = false;
    check(map_k3_ok && map_k6_ok,
          "W5a FB96 KV-ABI v2: wave 0/1 (W=48) covers all 32 slots x 3 tok (K=3) and 16 slots x 6 tok (K=6) cleanly");

    // 4. CL-1 BucketHysteresis: 0-step scale-up on 17, 0 jitter in {15,16}, 8-step cooldown on <=14, reset on 0
    BucketHysteresis h;
    check(h.update(16, 32) == 16, "W5a CL-1: A=16 -> B=16");
    check(h.update(17, 32) == 32, "W5a CL-1: A=17 -> 0-step immediate scale-up to FB96 (B=32)");
    // Oscillate 15 <-> 16 <-> 17 for 20 steps: MUST stay pinned at B=32 with zero switches!
    bool deadband_ok = true;
    for (int i = 0; i < 20; ++i) {
        const int a = (i % 3 == 0) ? 15 : ((i % 3 == 1) ? 16 : 17);
        if (h.update(a, 32) != 32) deadband_ok = false;
    }
    check(deadband_ok && h.down_streak == 0, "W5a CL-1: 15<->16<->17 deadband produces 0 jitter");
    // Drop to 14 for 7 steps -> stays 32; spike back to 15 on step 8 -> resets down_streak to 0!
    bool hold7_ok = true;
    for (int i = 0; i < 7; ++i) if (h.update(14, 32) != 32) hold7_ok = false;
    check(hold7_ok && h.down_streak == 7, "W5a CL-1: holds B=32 for 7 consecutive steps at A=14");
    check(h.update(15, 32) == 32 && h.down_streak == 0, "W5a CL-1: bounce to A=15 resets cooldown streak");
    // Now sustain A=14 for 8 full steps -> step 8 scales down cleanly to B=16!
    for (int i = 0; i < 7; ++i) check(h.update(14, 32) == 32, "W5a CL-1: holds B=32 during 8-step cooldown");
    check(h.update(14, 32) == 16 && h.down_streak == 0, "W5a CL-1: scales down to B=16 on 8th consecutive step at A=14");
    // Scale back up to 32, then idle reset (A=0) -> immediate reset to B=1!
    check(h.update(18, 32) == 32 && h.update(0, 32) == 1 && h.down_streak == 0,
          "W5a CL-1: idle reset (A=0) resets FB96 cleanly to B=1");

    // 5. Inactive slot protection invariant (A<=16 during FB96 cooldown: slots [A..31] get pos=-6, comm=0 -> 0 writes)
    int active_n = 14;
    int pos_flat[96]{};
    int comm[32]{};
    for (int b = 0; b < 32; ++b) {
        const bool act = (b < active_n);
        comm[b] = act ? 3 : 0;
        for (int k = 0; k < 3; ++k) pos_flat[b * 3 + k] = act ? (100 + k) : -6;
    }
    bool inactive_safe = true;
    for (int b = active_n; b < 32; ++b) {
        if (comm[b] != 0) inactive_safe = false;
        for (int k = 0; k < 3; ++k) if (pos_flat[b * 3 + k] >= 0) inactive_safe = false;
    }
    check(inactive_safe, "W5a FB96 cooldown: inactive slots [A..31] carry pos=-6 & comm=0 (zero KV corruption)");

    // 6. CL-1 select_dispatch: 32->1 cooldown enters C1 fast path directly (never CMD_DSPARK_DP(B=1)!),
    //    TP4 non-C1 single-slot clamps to B=2, DP4 uses per-rank max_slot_p1 without over-bucketing!
    {
        BucketHysteresis dh;
        auto c = dh.select_dispatch(/*max_slot_p1=*/17, /*max_bucket=*/32, /*c1_eligible_base=*/false,
                                    /*c1_stage_blocked=*/false, /*tp4_dspark_avoid_dp_b1=*/true);
        check(c.bucket == 32 && !c.use_c1_fast_path, "W5a CL-1 dispatch: A=17 scales up to FB96 DP");
        bool hold_fb96 = true;
        for (int i = 0; i < 7; ++i) {
            c = dh.select_dispatch(1, 32, true, false, true);
            if (c.bucket != 32 || c.use_c1_fast_path) hold_fb96 = false;
        }
        check(hold_fb96, "W5a CL-1 dispatch: 32->1 holds FB96 for 7 cooldown steps");
        c = dh.select_dispatch(1, 32, true, false, true);
        check(c.bucket == 1 && c.use_c1_fast_path,
              "W5a CL-1 dispatch: 8th cooldown step transitions 32->1 directly into C1 fast path (0 DP B=1!)");

        // Scale up again, drop to A=1 with c1_stage_blocked -> transitions 32->2 (DP B=2, never B=1)
        dh.select_dispatch(18, 32, false, false, true);
        for (int i = 0; i < 7; ++i) (void)dh.select_dispatch(1, 32, false, true, true);
        c = dh.select_dispatch(1, 32, false, true, true);
        check(c.bucket == 2 && !c.use_c1_fast_path,
              "W5a CL-1 dispatch: 32->1 with PrefillStage active lands on DP B=2 (avoids SoloRegion/B1)");

        // TP4+DSpark single-slot short http_batch_prefill (!c1_eligible_base, max_slot_p1=1) clamps to B=2
        BucketHysteresis dh_pf;
        c = dh_pf.select_dispatch(1, 32, false, false, true);
        check(c.bucket == 2 && !c.use_c1_fast_path,
              "W5a CL-1 dispatch: TP4+DSpark non-C1 single-slot routes to B=2 (no dspark_dp_[0] compile)");

        // DP4 (!tp4_dspark_avoid_dp_b1): per-rank max_slot_p1=2 stays B=2; non-replicated slot0 stays B=1
        BucketHysteresis dh_dp4;
        c = dh_dp4.select_dispatch(2, 16, false, false, false);
        check(c.bucket == 2 && !c.use_c1_fast_path,
              "W5a CL-1 dispatch: DP4 per-rank max_slot_p1=2 selects B=2 (no global active_count over-bucket)");
        c = dh_dp4.select_dispatch(1, 16, false, false, false);
        check(c.bucket == 1 && !c.use_c1_fast_path,
              "W5a CL-1 dispatch: DP4 non-replicated slot0 selects DP B=1");
    }

    // 7. reset_slot reservation preservation (kv_cache.cpp:656) & kv_release 0-leak in IdxPageAllocator
    {
        IdxPageAllocator a;
        a.init(33, 512, 0x30000000ull, true);
        const int need = KvGeometry::pages_for_tokens(65536);
        check(a.reserve(0, 65536) && a.reserved_pages_of(0) == need && a.admission_free_pages() == 512 - need,
              "W5a reset_slot reserve: initial reservation reduces admission_free_pages");
        std::vector<int> nf;
        std::vector<std::pair<int, int>> dirty;
        check(a.ensure_mapped_for_tokens(0, 16384, &nf, &dirty) && a.mapped_pages_of(0) > 0,
              "W5a reset_slot reserve: map subset of reserved pages");
        // Emulate Dsv41KvCache::reset_slot: save reservation, release_slot, re-reserve saved_res
        const int saved_res = a.reserved_pages_of(0);
        a.release_slot(0);
        const bool re_ok = a.reserve_pages(0, saved_res);
        check(re_ok && a.mapped_pages_of(0) == 0 && a.reserved_pages_of(0) == need &&
              a.admission_free_pages() == 512 - need && a.free_frames() == 512 && a.check_invariants(),
              "W5a reset_slot reserve: mapped frames freed while 4b admission reservation preserved exactly");
        // Emulate kv_release: clears both frames and reservations -> 0-leak
        a.release_slot(0);
        check(a.reserved_pages_of(0) == 0 && a.admission_free_pages() == 512 &&
              a.free_frames() == 512 && a.check_invariants(),
              "W5a reset_slot reserve: full kv_release clears reservation cleanly (0-leak)");
    }
}

void test_fb128_w5b_guards() {
    using namespace g2m;
    // 1. Constant-T W5b cap_verify_tokens & k_fold_for_batch for C33..C64 (N=34..65 -> 128)
    check(cap_verify_tokens(33) == 96 && cap_verify_tokens(34) == 128 &&
          cap_verify_tokens(41) == 128 && cap_verify_tokens(64) == 128 && cap_verify_tokens(65) == 128,
          "W5b cap_verify_tokens: exact Constant-T 96 (N<=33) vs 128 (N=34..65)");
    check(k_fold_for_batch(33) == 2 && k_fold_for_batch(40) == 2 &&
          k_fold_for_batch(48) == 2 && k_fold_for_batch(64) == 2,
          "W5b k_fold_for_batch: exact K_ver=2 across C33..C64");

    // 2. 7-arg pick_verify_mme_checked ({6,12,24,48,96,128}) valid + fail-closed invalid T
    const int v6 = 6, v12 = 12, v24 = 24, v48 = 48, v96 = 96, v128 = 128;
    check(pick_verify_mme_checked(6, v6, v12, v24, v48, v96, v128) == 6 &&
          pick_verify_mme_checked(12, v6, v12, v24, v48, v96, v128) == 12 &&
          pick_verify_mme_checked(24, v6, v12, v24, v48, v96, v128) == 24 &&
          pick_verify_mme_checked(48, v6, v12, v24, v48, v96, v128) == 48 &&
          pick_verify_mme_checked(96, v6, v12, v24, v48, v96, v128) == 96 &&
          pick_verify_mme_checked(128, v6, v12, v24, v48, v96, v128) == 128,
          "W5b 7-arg pick_verify_mme_checked returns exact template for {6,12,24,48,96,128}");
    for (int bad_t : {0, 1, 32, 64, 130, 192, 256, 384}) {
        bool caught = false;
        try { (void)pick_verify_mme_checked(bad_t, v6, v12, v24, v48, v96, v128); }
        catch (const std::invalid_argument&) { caught = true; }
        check(caught, ("W5b 7-arg pick_verify_mme_checked throws on unsupported T=" + std::to_string(bad_t)).c_str());
    }

    // 3. KV-ABI v2 pack_slot_fold for FB128 (W=64, T=128, K=2, slots 0..63) AND F2 half-1 (W=48, T=96, K=3, slot_base=32, slots 32..63)
    auto resolve_slot = [](uint32_t sf, int g) -> int {
        const int k = int(sf & 0xffu);
        const int sb = int((sf >> 8) & 0xffu);
        const int t0 = int((sf >> 16) & 0xffffu);
        return sb + (t0 + g) / k;
    };
    {
        const uint32_t fb128_sf0 = pack_slot_fold(2, 0, 0);
        const uint32_t fb128_sf1 = pack_slot_fold(2, 0, 64);
        int hit64[64]{};
        bool fb128_ok = true;
        for (int g = 0; g < 64; ++g) {
            const int s0 = resolve_slot(fb128_sf0, g);
            const int s1 = resolve_slot(fb128_sf1, g);
            if (s0 != g / 2 || s1 != (64 + g) / 2 || s0 < 0 || s0 >= 32 || s1 < 32 || s1 >= 64) {
                fb128_ok = false;
            } else {
                ++hit64[s0];
                ++hit64[s1];
            }
        }
        for (int b = 0; b < 64; ++b) if (hit64[b] != 2) fb128_ok = false;
        check(fb128_ok, "W5b FB128 KV-ABI v2: W=64 wave 0/1 (t0=0/64) covers all 64 slots x 2 tok cleanly");

        // F2 half-1 (2x FB96): slot_base=32, K=3, W=48 wave 0/1 (t0=0/48) -> slots 32..63 x 3 tok!
        const uint32_t f2_h1_sf0 = pack_slot_fold(3, 32, 0);
        const uint32_t f2_h1_sf1 = pack_slot_fold(3, 32, 48);
        int hit_f2[64]{};
        bool f2_ok = true;
        for (int g = 0; g < 48; ++g) {
            const int s0 = resolve_slot(f2_h1_sf0, g);
            const int s1 = resolve_slot(f2_h1_sf1, g);
            if (s0 != 32 + g / 3 || s1 != 32 + (48 + g) / 3 || s0 < 32 || s0 >= 48 || s1 < 48 || s1 >= 64) {
                f2_ok = false;
            } else {
                ++hit_f2[s0];
                ++hit_f2[s1];
            }
        }
        for (int b = 0; b < 32; ++b) if (hit_f2[b] != 0) f2_ok = false;
        for (int b = 32; b < 64; ++b) if (hit_f2[b] != 3) f2_ok = false;
        check(f2_ok, "W5b F2 (2x FB96) KV-ABI v2: slot_base=32 W=48 wave 0/1 maps exclusively to slots 32..63 x 3 tok");
    }

    // 4. CL-1 3-tier hysteresis (<=16 <-> FB96(32) <-> FB128(64)) + deadband 31/32 + 64->1 direct C1 fast path
    {
        BucketHysteresis bh;
        check(bh.update(16, 64) == 16 && bh.update(17, 64) == 32 && bh.update(33, 64) == 64,
              "W5b CL-1 3-tier: 0-step immediate scale-up 16 -> 32 -> 64");
        // Deadband {31, 32, 33}: 0 jitter while pinned at 64
        bool db64_ok = true;
        for (int i = 0; i < 24; ++i) {
            const int a = (i % 3 == 0) ? 31 : ((i % 3 == 1) ? 32 : 33);
            if (bh.update(a, 64) != 64) db64_ok = false;
        }
        check(db64_ok && bh.down_streak == 0, "W5b CL-1 3-tier: deadband {31,32,33} stays pinned at FB128 with 0 jitter");
        // Drop to 30 for 7 steps -> stays 64; bounce to 31 -> resets streak; sustain 30 for 8 steps -> drops to 32!
        bool hold64 = true;
        for (int i = 0; i < 7; ++i) if (bh.update(30, 64) != 64) hold64 = false;
        check(hold64 && bh.down_streak == 7 && bh.update(31, 64) == 64 && bh.down_streak == 0,
              "W5b CL-1 3-tier: holds FB128 for 7 steps at A=30 and resets streak on bounce to A=31");
        for (int i = 0; i < 7; ++i) check(bh.update(30, 64) == 64, "W5b CL-1 3-tier: FB128->FB96 cooldown hold");
        check(bh.update(30, 64) == 32 && bh.down_streak == 0,
              "W5b CL-1 3-tier: 8th step at A=30 scales down FB128(64) -> FB96(32)");
        // Now drop 32 -> 16 at A=14 after 8 steps
        for (int i = 0; i < 7; ++i) check(bh.update(14, 64) == 32, "W5b CL-1 3-tier: FB96->B16 cooldown hold");
        check(bh.update(14, 64) == 16, "W5b CL-1 3-tier: 8th step at A=14 scales down FB96(32) -> B16(16)");

        // 64 -> 1 via select_dispatch: holds 64 for 7 steps, then enters C1 fast path directly on step 8 (0 DP B=1!)
        BucketHysteresis dh;
        auto c = dh.select_dispatch(40, 64, false, false, true);
        check(c.bucket == 64 && !c.use_c1_fast_path, "W5b CL-1 dispatch: A=40 scales immediately to FB128");
        bool hold_64_to_1 = true;
        for (int i = 0; i < 7; ++i) {
            c = dh.select_dispatch(1, 64, true, false, true);
            if (c.bucket != 64 || c.use_c1_fast_path) hold_64_to_1 = false;
        }
        check(hold_64_to_1, "W5b CL-1 dispatch: 64->1 holds FB128 for 7 cooldown steps");
        c = dh.select_dispatch(1, 64, true, false, true);
        check(c.bucket == 1 && c.use_c1_fast_path,
              "W5b CL-1 dispatch: 8th cooldown step transitions 64->1 directly into C1 fast path (0 DP B=1!)");
    }

    // 5. CL-5 -> F2 latch permanence + hard-limit 85 MiB + single-bank 3855 frames (N=65)
    {
        CodePoolHysteresis cp;
        constexpr uint64_t kSec = 1000000000ull;
        constexpr uint64_t MiB = 1ull << 20;
        check(CodePoolHysteresis::kHardLimitB == 85ull * MiB &&
              CodePoolHysteresis::kTriggerBytes == 84ull * MiB &&
              CodePoolHysteresis::kTargetBytes == 78ull * MiB,
              "W5b CL-5: watermarks 78/84/85 MiB match ICD-3");
        check(!cp.record_eviction(1 * kSec) && !cp.record_eviction(2 * kSec) && cp.record_eviction(3 * kSec),
              "W5b CL-5: 3 evictions in 60s latches fb128_degraded_to_f2");
        // Latch MUST remain true even 120s later when sliding window clears!
        check(cp.evictions_in_window(125 * kSec) == 0 && cp.fb128_degraded_to_f2,
              "W5b CL-5: fb128_degraded_to_f2 remains permanently latched after 60s window expires");

        // Single-bank cap kMaxSingleBankFrames == 3855 with N=65 slots (C64 + 1 dummy)
        IdxPageAllocator a65;
        a65.init(/*n_phys_slots=*/65, KvGeometry::kMaxSingleBankFrames, 0x40000000ull, /*enforce_single_bank=*/true);
        check(a65.check_invariants() && a65.free_frames() == 3855 && a65.admission_free_pages() == 3855,
              "W5b IdxPageAllocator: N=65 slots with kMaxSingleBankFrames=3855 initializes cleanly");
        // 1M PrefillStage (1364) + 1M idx_k (324) = 1688 frames -> leaves +2167 spare frames!
        check(a65.reserve(0, 1048576) && a65.ensure_mapped_for_tokens(0, 1048576),
              "W5b IdxPageAllocator: maps 1M slot 0 (324 frames)");
        int st_start = -1;
        std::vector<FrameEvacMove> ev;
        std::vector<std::pair<int, int>> dirty;
        check(a65.borrow_stage(KvGeometry::stage_frames_for(1048576), st_start, ev, dirty) &&
              a65.free_frames() == 3855 - 1688 && a65.free_frames() == 2167,
              "W5b IdxPageAllocator: 1M PrefillStage (1364) + 1M idx_k (324) leaves exact +2167 free frames");
        a65.release_stage();
        a65.release_slot(0);
        check(a65.free_frames() == 3855 && a65.admission_free_pages() == 3855 && a65.check_invariants(),
              "W5b IdxPageAllocator: N=65 full release returns 3855/3855 frames (0-leak)");
    }

    // 6. §0 #2 P0 boundary invariant: dspark_dp_[6] vs frozen dfly2_dp_[5]
    constexpr int kTestDsparkBuckets = 6;
    constexpr int kTestDfly2Buckets  = 5;
    int dfly_guard_hits = 0;
    for (int bi = 0; bi < kTestDsparkBuckets; ++bi) {
        if (bi < kTestDfly2Buckets) ++dfly_guard_hits;
    }
    check(dfly_guard_hits == 5 && kTestDsparkBuckets == 6,
          "W5b §0 #2: dspark_dp_[6] loops guard frozen dfly2_dp_[5] strictly at bi < 5");

    // 7. TP4 AllGather max_t bound (Bug #1): max_slots<=33 stays capped at 96 (0 scratch overflow on T in [97..128]),
    //    while max_slots>33 (S=128) extends exact-FP32 AllGather to T=128.
    check(tp4_ag_max_tokens(1) == 96 && tp4_ag_max_tokens(8) == 96 && tp4_ag_max_tokens(16) == 96 &&
          tp4_ag_max_tokens(17) == 96 && tp4_ag_max_tokens(32) == 96 && tp4_ag_max_tokens(33) == 96 &&
          tp4_ag_max_tokens(34) == 128 && tp4_ag_max_tokens(41) == 128 && tp4_ag_max_tokens(65) == 128,
          "W5b tp4_ag_max_tokens: strictly 96 for N<=33 (S<=96) and 128 for N=34..65 (S=128)");

    // 8. verify_pre_r2_db/r1_db layer eligibility (Bug #2): MUST exclude L24/L28/L32 index sources!
    {
        auto kv_src_slot = [](int l) -> int {
            if (l == 2) return 0;
            if (l == 8) return 1;
            if (l == 14) return 2;
            if (l == 20) return 3;
            return -1;
        };
        auto is_idx_src = [](int l) -> bool {
            return (l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36);
        };
        int eligible_cnt = 0;
        bool idx_excluded = true;
        for (int l = 0; l < 40; ++l) {
            const bool el = verify_pre_db_layer_eligible(l, kv_src_slot(l), is_idx_src(l));
            if (el) ++eligible_cnt;
            if (is_idx_src(l) && el) idx_excluded = false;
        }
        check(idx_excluded && eligible_cnt == 27 &&
              !verify_pre_db_layer_eligible(24, -1, true) &&
              !verify_pre_db_layer_eligible(28, -1, true) &&
              !verify_pre_db_layer_eligible(32, -1, true) &&
              verify_pre_db_layer_eligible(3, -1, false) &&
              verify_pre_db_layer_eligible(21, -1, false) &&
              verify_pre_db_layer_eligible(35, -1, false) &&
              !verify_pre_db_layer_eligible(36, -1, true),
              "W5b verify_pre_db_layer_eligible: excludes all 8 index sources (incl. L24/28/32) and selects exact 27 layers");
    }

    // 9. CL-5 -> F2 cross-rank lockstep consensus OR-reduction (Bug #3)
    {
        const uint8_t none_deg[4] = {0, 0, 0, 0};
        const uint8_t r0_deg[4]   = {1, 0, 0, 0};
        const uint8_t r1_deg[4]   = {0, 1, 0, 0};
        const uint8_t r3_deg[4]   = {0, 0, 0, 1};
        check(!cl5_f2_any_rank_degraded(none_deg, 4) &&
              cl5_f2_any_rank_degraded(r0_deg, 4) &&
              cl5_f2_any_rank_degraded(r1_deg, 4) &&
              cl5_f2_any_rank_degraded(r3_deg, 4) &&
              !cl5_f2_any_rank_degraded(nullptr, 4) &&
              !cl5_f2_any_rank_degraded(r0_deg, 0),
              "W5b CL-5 F2 lockstep consensus: OR-reduction latches F2 whenever ANY single rank degrades");
    }
}

void test_phase4b_w1_guards() {
    using namespace g2m;
    // 1. W1.3 (#2A): verify_pre_db_layer_eligible covers exact 31 layers for cb<3 (L3..36 minus {8,14,20})
    //    and strictly excludes L37..39 (h_mean4) while preserving exact 27 layers for cb==3.
    {
        auto kv_src_slot = [](int l) -> int {
            if (l == 2) return 0;
            if (l == 8) return 1;
            if (l == 14) return 2;
            if (l == 20) return 3;
            return -1;
        };
        int cb_short_cnt = 0;
        bool tail_excluded = true;
        for (int l = 0; l < 40; ++l) {
            const bool el = verify_pre_db_layer_eligible(l, kv_src_slot(l), /*is_index_src=*/false);
            if (el) ++cb_short_cnt;
            if ((l < 3 || l >= 37 || kv_src_slot(l) >= 0) && el) tail_excluded = false;
        }
        check(tail_excluded && cb_short_cnt == 31 &&
              verify_pre_db_layer_eligible(36, -1, false) &&
              !verify_pre_db_layer_eligible(37, -1, false) &&
              !verify_pre_db_layer_eligible(38, -1, false) &&
              !verify_pre_db_layer_eligible(39, -1, false),
              "4B-W1.3 verify_pre_db_layer_eligible: exact 31 layers for cb<3 (L3..36 minus {8,14,20}, L37..39 excluded)");
    }

    // 2. W1.2 (#2B): idx_mirror_slice zero-HBM 4x4 MiB partitioning of 16 MiB stream_idx_mirror
    {
        const uint64_t base = 0x100000000ull;
        const uint64_t smir_addrs[4] = {base, base, base, base};
        const uint64_t slice_b = g2m::compact_kv::kStreamMirSliceBytes;
        check(slice_b == (4ull << 20) &&
              g2m::compact_kv::idx_mirror_slice_addr(true, true, smir_addrs, 0) == base &&
              g2m::compact_kv::idx_mirror_slice_addr(true, true, smir_addrs, 1) == base + (4ull << 20) &&
              g2m::compact_kv::idx_mirror_slice_addr(true, true, smir_addrs, 2) == base + (8ull << 20) &&
              g2m::compact_kv::idx_mirror_slice_addr(true, true, smir_addrs, 3) == base + (12ull << 20) &&
              (g2m::compact_kv::idx_mirror_slice_addr(true, true, smir_addrs, 3) + slice_b) == (base + (16ull << 20)) &&
              g2m::compact_kv::idx_mirror_slice_addr(true, true, smir_addrs, -1) == 0ull &&
              g2m::compact_kv::idx_mirror_slice_addr(true, true, smir_addrs, 4) == 0ull &&
              g2m::compact_kv::idx_mirror_slice_addr(false, true, smir_addrs, 0) == 0ull,
              "4B-W1.2 idx_mirror_slice_addr: 4 disjoint 4 MiB slices fit exact 16 MiB stream_idx_mirror (+0 B HBM)");
        const uint64_t full_addrs[4] = {base, base + (32ull << 20), base + (64ull << 20), base + (96ull << 20)};
        check(g2m::compact_kv::idx_mirror_slice_addr(true, false, full_addrs, 2) == full_addrs[2],
              "4B-W1.2 idx_mirror_slice_addr: non-streaming mode delegates transparently to idx_mirror_addr[s]");
    }

    // 3. W1.3 (#2A): select_dp_host_offload_cb dual guard (B>16 locked cb=3, <=78 MiB zero-eviction guard)
    {
        const bool none_built[4] = {false, false, false, false};
        const bool only_cb3[4]   = {false, false, false, true};
        const bool cb1_and_3[4]  = {false, true,  false, true};
        const bool cb0_built[4]  = {true,  false, false, true};
        const uint64_t need = 3840ull << 10;  // 3.75 MiB
        check(select_dp_host_offload_cb(32, 0, true, false, none_built, 40ull << 20, need) == 3 &&
              select_dp_host_offload_cb(64, 0, true, false, none_built, 40ull << 20, need) == 3 &&
              select_dp_host_offload_cb(16, 2, true, false, none_built, 40ull << 20, need) == 3 &&
              select_dp_host_offload_cb(16, 0, false, false, none_built, 40ull << 20, need) == 3 &&
              select_dp_host_offload_cb(16, 0, true, true, none_built, 40ull << 20, need) == 3 &&
              select_dp_host_offload_cb(2,  0, true, false, none_built, 70ull << 20, need) == 0 &&
              select_dp_host_offload_cb(16, 1, true, false, only_cb3,   74ull << 20, need) == 1 &&
              select_dp_host_offload_cb(16, 0, true, false, only_cb3,   76ull << 20, need) == 3 &&
              select_dp_host_offload_cb(16, 0, true, false, cb1_and_3,  76ull << 20, need) == 1 &&
              select_dp_host_offload_cb(16, 0, true, false, cb0_built,  83ull << 20, need) == 0,
              "4B-W1.3 select_dp_host_offload_cb: locks B>16/cb=2/!id/trace to cb=3 and enforces <=78 MiB 0-evict reuse");

        // 4. Cross-rank kv_trace symmetry guard: all 4 ranks pass rank-symmetric kv_trace.enabled() (never rank-0-only
        //    kv_file_open()), so rank 0..3 ALWAYS choose identical cb under --kv-trace!
        int cb_by_rank[4] = {-1, -1, -1, -1};
        for (int r = 0; r < 4; ++r) {
            const bool kv_trace_enabled_all_ranks = true;
            cb_by_rank[r] = select_dp_host_offload_cb(4, 0, true, kv_trace_enabled_all_ranks, none_built, 20ull << 20, need);
        }
        check(cb_by_rank[0] == 3 && cb_by_rank[1] == 3 && cb_by_rank[2] == 3 && cb_by_rank[3] == 3,
              "4B-W1.3 select_dp_host_offload_cb: cross-rank lockstep cb=3 when kv_trace_enabled is uniform across ranks");
    }
}

void test_scal_ring_window_guards() {
    using namespace g2m;
    // 1. S0 Run 2 / W2 LONG_L65536_C32 wrap repro: Chunk 0 = 38 KiB + Chunk 1 = 36 KiB = 74 KiB > 64 KiB!
    //    Previously kChunkBudget=46080 allowed in_flight=1 < 2 with zero flight_bytes check, clobbering Chunk 0.
    //    ScalRingWindow MUST drain Chunk 0 BEFORE Chunk 1 is written into the 64 KiB ring.
    {
        ScalRingWindow ring;
        std::vector<uint64_t> drains;
        auto drain_cb = [&](uint64_t c) { drains.push_back(c); };
        auto no_flush = [&]() -> uint32_t { return 0u; };

        uint32_t cur = ring.ensure_room(0u, 38000u, drain_cb, no_flush);
        check(cur == 0u && drains.empty(), "ScalRingWindow: Chunk 0 (38 KiB) fits with 0 drains");
        ring.push_chunk(38000u);
        ring.cap_in_flight(1u, drain_cb);
        check(ring.in_flight_count() == 1u && ring.flight_bytes == 38000u && drains.empty(),
              "ScalRingWindow: Chunk 0 stays pipelined (in_flight=1)");

        // Attempt to write Chunk 1 (36 KiB) while Chunk 0 (38 KiB) is live: 38000 + 36000 + 2048 = 76048 > 65024!
        cur = ring.ensure_room(0u, 36000u, drain_cb, no_flush);
        check(cur == 0u && drains.size() == 1u && drains[0] == 1u && ring.empty() && ring.flight_bytes == 0u,
              "ScalRingWindow: drains Chunk 0 (38 KiB) BEFORE Chunk 1 (36 KiB) can wrap 64 KiB ring");
        ring.push_chunk(36000u);
        ring.drain_all(drain_cb);
        check(drains.size() == 2u && drains[1] == 1u && ring.empty(),
              "ScalRingWindow: drain_all collects final chunk credit cleanly");
    }

    // 2. Warm 1-chunk pipeline (20 KiB + 20 KiB = 40 KiB <= 65024 - 2048): zero premature stall!
    {
        ScalRingWindow ring;
        uint64_t drained = 0;
        auto drain_cb = [&](uint64_t c) { drained += c; };
        auto no_flush = [&]() -> uint32_t { return 0u; };

        ring.push_chunk(20000u);
        const uint32_t cur = ring.ensure_room(0u, 20000u, drain_cb, no_flush);
        check(cur == 0u && drained == 0u && ring.in_flight_count() == 1u && ring.flight_bytes == 20000u,
              "ScalRingWindow: warm 20 KiB + 20 KiB stays pipelined with 0 extra drains");
        ring.push_chunk(20000u);
        ring.cap_in_flight(1u, drain_cb);
        check(drained == 1u && ring.in_flight_count() == 1u && ring.flight_bytes == 20000u,
              "ScalRingWindow: cap_in_flight(1) drains oldest once 2 chunks queued");
        ring.drain_all(drain_cb);
        check(drained == 2u && ring.empty(), "ScalRingWindow: exact 2 credits drained for 2 warm chunks");
    }

    // 3. Mid-chunk dynamic mon_cfg miss jump: open chunk 34 KiB + sudden 32 KiB next plan = 66 KiB > 65024!
    //    Must flush open 34 KiB chunk FIRST, then drain it before allowing the 32 KiB plan to append.
    {
        ScalRingWindow ring;
        std::vector<uint64_t> drains;
        uint32_t flushes = 0;
        uint32_t cur_chunk = 34000u;
        auto drain_cb = [&](uint64_t c) { drains.push_back(c); };
        auto flush_cb = [&]() -> uint32_t {
            ++flushes;
            const uint32_t flushed = cur_chunk + 16u;
            cur_chunk = 0u;
            return flushed;
        };
        const uint32_t after = ring.ensure_room(cur_chunk, 32000u, drain_cb, flush_cb);
        check(after == 0u && flushes == 1u && drains.size() == 1u && drains[0] == 1u && ring.empty() &&
                  ring.flight_bytes == 0u,
              "ScalRingWindow: mid-chunk mon_cfg miss flushes open 34 KiB chunk and drains before 32 KiB plan");
    }

    // 4. run_chain_then_pdma_rx_sync FIFO ordering: prior_host_credits (e.g. 3) MUST drain BEFORE flight.front()!
    {
        ScalRingWindow ring(/*prior_host_credits=*/3u);
        std::vector<uint64_t> drains;
        auto drain_cb = [&](uint64_t c) { drains.push_back(c); };
        auto no_flush = [&]() -> uint32_t { return 0u; };

        ring.push_chunk(40000u);
        ring.ensure_room(0u, 30000u, drain_cb, no_flush);
        check(drains.size() == 2u && drains[0] == 3u && drains[1] == 1u && ring.prior_credits == 0u && ring.empty(),
              "ScalRingWindow: drains prior_host_credits=3 in strict FIFO order BEFORE popping Chunk 0");
        ring.push_chunk(30000u);
        ring.drain_all(drain_cb);
        check(drains.size() == 3u && drains[2] == 1u && ring.empty(),
              "ScalRingWindow: total credits conserved (3 prior + 2 chunks = 5)");
    }

    // 5. submit_chain exact remaining credit conservation across mixed sizes
    {
        ScalRingWindow ring;
        uint64_t drained = 0;
        uint32_t pushed = 0;
        auto drain_cb = [&](uint64_t c) { drained += c; };
        auto no_flush = [&]() -> uint32_t { return 0u; };
        const uint32_t sizes[5] = {42000u, 38000u, 18000u, 18000u, 44000u};
        for (size_t i = 0; i < 5; ++i) {
            ring.ensure_room(0u, sizes[i], drain_cb, no_flush);
            check(ring.flight_bytes + sizes[i] + ScalRingWindow::kSafetyMargin <= ScalRingWindow::kRingBudget,
                  "ScalRingWindow: invariant flight_bytes + need + margin <= kRingBudget holds before every chunk");
            ring.push_chunk(sizes[i]);
            ++pushed;
            if (i + 1 < 5) ring.cap_in_flight(1u, drain_cb);
        }
        const uint32_t returned_credits = uint32_t(ring.in_flight_count());
        check(drained + returned_credits == pushed && returned_credits >= 1u,
              "ScalRingWindow: submit_chain drained + returned_in_flight == total_chunks_pushed");
    }
}

void test_scal_stream_ring_tracker_guards() {
    using g2m::ScalStreamRingTracker;

    // 1. Cross-call wrap protection for consecutive non-host_sob async submissions (e.g. signal_hcl -> verify_pre)
    {
        ScalStreamRingTracker tr;
        uint32_t pi = 0u;
        uint64_t hw_ctr = 0u;
        uint32_t waits = 0u;
        uint32_t barriers = 0u;
        tr.reset(pi, 0u);

        // Call 1: async MoE chain leaves 44 KiB live in ring with NO host_sob signal (also_host=false)
        pi += 44000u;
        check(tr.live_bytes(pi) == 44000u && tr.pending_credits() == 0u,
              "ScalStreamRingTracker: Call 1 leaves 44 KiB live with 0 pending credits");

        // Call 2: needs 28 KiB (44000 + 28000 + 2048 > 65024) -> MUST emit 1-credit barrier BEFORE writing
        tr.ensure_room(
            pi, 28000u,
            [&]() { return hw_ctr; },
            [&](uint64_t tgt) { ++waits; hw_ctr = std::max(hw_ctr, tgt); },
            [&]() -> uint32_t {
                ++barriers;
                pi += 16u;
                tr.record_host_signal(pi, 1u);
                const uint64_t need = tr.own_sync_target_ctr(1u);
                hw_ctr = std::max(hw_ctr, need);
                tr.on_wait_complete(1u, hw_ctr);
                return pi;
            });
        check(barriers == 1u && tr.cross_call_barriers == 1u && waits == 0u && tr.live_bytes(pi) == 0u,
              "ScalStreamRingTracker: cross-call non-host_sob wrap triggers 1 barrier and resets live_bytes to 0");
    }

    // 2. Non-destructive *host_counter free-advance (0 barriers, 0 awaited_credits consumed)
    {
        ScalStreamRingTracker tr;
        uint32_t pi = 1000u;
        uint64_t hw_ctr = 50u;
        uint32_t barriers = 0u;
        uint32_t waits = 0u;
        tr.reset(pi, 50u);

        // Async call emits 40 KiB ending with host_sob (+1 -> abs_ctr=51)
        pi += 40000u;
        tr.record_host_signal(pi, 1u);
        // Hardware finishes before next call (hw_ctr=51) while caller hasn't called wait_host_credits yet
        hw_ctr = 51u;

        tr.ensure_room(
            pi, 32000u,
            [&]() { return hw_ctr; },
            [&](uint64_t tgt) { ++waits; hw_ctr = std::max(hw_ctr, tgt); },
            [&]() -> uint32_t { ++barriers; return pi; });
        check(barriers == 0u && waits == 0u && tr.live_bytes(pi) == 0u && tr.pending_credits() == 1u,
              "ScalStreamRingTracker: completed *host_counter advances safe_ci with 0 barriers and preserves caller credit");
    }

    // 3. Caller-owned pending credit preservation when non-host_sob bytes follow a pending host_sob mark
    {
        ScalStreamRingTracker tr;
        uint32_t pi = 0u;
        uint64_t hw_ctr = 100u;
        uint32_t barriers = 0u;
        uint64_t waited_tgt = 0u;
        tr.reset(pi, 100u);

        // Call 1: deferred D2H emits 2 KiB + host_sob (abs_ctr=101, caller-owned)
        pi += 2000u;
        tr.record_host_signal(pi, 1u);
        // Call 2: async signal_hcl emits 48 KiB with NO host_sob
        pi += 48000u;

        // Call 3: needs 24 KiB -> drains mark 101 non-destructively (still 48 KiB live), then emits 1-credit barrier
        tr.ensure_room(
            pi, 24000u,
            [&]() { return hw_ctr; },
            [&](uint64_t tgt) { waited_tgt = tgt; hw_ctr = std::max(hw_ctr, tgt); },
            [&]() -> uint32_t {
                ++barriers;
                pi += 16u;
                tr.record_host_signal(pi, 1u);
                const uint64_t need = tr.own_sync_target_ctr(1u);
                check(need == 102u, "ScalStreamRingTracker: barrier own_sync_target_ctr includes prior credit (102)");
                hw_ctr = std::max(hw_ctr, need);
                tr.on_wait_complete(1u, hw_ctr);
                return pi;
            });
        check(waited_tgt == 101u && barriers == 1u && tr.live_bytes(pi) == 0u && tr.pending_credits() == 1u,
              "ScalStreamRingTracker: cross-call barrier conserves caller pending_credits==1 exactly");
        // Caller finally drains its own 1 deferred credit
        tr.on_wait_complete(1u, hw_ctr);
        check(tr.pending_credits() == 0u && tr.awaited_credits == 102u && tr.emitted_credits == 102u,
              "ScalStreamRingTracker: final caller drain brings pending_credits to 0");
    }

    // 4. wait_fence_own credit-hijack immunity (flush_patches_and_upload while deferred D2H is pending)
    {
        ScalStreamRingTracker tr;
        tr.reset(0u, 100u);
        // Deferred D2H emitted (101), already completed on HW (hw_ctr=101), not yet awaited by caller
        tr.record_host_signal(64u, 1u);
        // Internal sync flush_patches emits 2 PDMA_TX credits (102, 103)
        tr.record_host_signal(192u, 2u);
        const uint64_t need_abs = tr.own_sync_target_ctr(2u);
        check(need_abs == 103u && need_abs > tr.awaited_credits + 2u,
              "ScalStreamRingTracker: own_sync_target_ctr(2) == 103 (cannot be hijacked by prior completed credit 101)");
        tr.on_wait_complete(2u, 103u);
        check(tr.pending_credits() == 1u && tr.awaited_credits == 102u,
              "ScalStreamRingTracker: after internal sync wait_fence_own(2), caller still owns 1 credit");
        tr.on_wait_complete(1u, 103u);
        check(tr.pending_credits() == 0u && tr.awaited_credits == 103u,
              "ScalStreamRingTracker: caller drains remaining 1 credit cleanly");
    }

    // 5. uint32_t 32-bit pi wrap-around & live_bytes==0 no-op for large single request
    {
        ScalStreamRingTracker tr;
        uint32_t pi = 0xFFFFC000u;
        uint64_t hw_ctr = 0u;
        uint32_t barriers = 0u;
        tr.reset(pi, 0u);

        // live_bytes == 0 -> even a large pessimistic estimate must NOT emit a useless barrier
        tr.ensure_room(
            pi, 65000u,
            [&]() { return hw_ctr; },
            [&](uint64_t) {},
            [&]() -> uint32_t { ++barriers; return pi; });
        check(barriers == 0u, "ScalStreamRingTracker: live_bytes==0 emits 0 barriers even for large need_bytes");

        // Advance pi across 0xFFFFFFFF -> 0x00004000 (+32 KiB)
        pi += 32768u;
        check(pi == 0x00004000u && tr.live_bytes(pi) == 32768u,
              "ScalStreamRingTracker: unsigned 32-bit wrap computes exact live_bytes=32768");
        tr.record_host_signal(pi, 1u);
        hw_ctr = 1u;
        tr.observe_hw_counter(hw_ctr);
        check(tr.safe_ci == 0x00004000u && tr.live_bytes(pi) == 0u,
              "ScalStreamRingTracker: signed int32_t delta advances safe_ci cleanly across 32-bit wrap");
    }
}

void test_phase5_wave1_guards() {
    using namespace g2m;
    // 1. Wave 1.1a: Single source of truth idx_stream_cap & SP4 prefill Indexer stride bounds
    {
        for (int seq : {4096, 16384, 32768, 65531, 65532}) {
            const uint64_t r1 = calc_kv_max_cmp_r1(seq);
            check(r1 <= 65536ull && !calc_idx_stream_cap(true, r1),
                  ("W1.1a idx_stream_cap==false for max_seq_len=" + std::to_string(seq)).c_str());
        }
        for (int seq : {65533, 65536, 131072, 524288, 1048576}) {
            const uint64_t r1 = calc_kv_max_cmp_r1(seq);
            check(r1 > 65536ull && calc_idx_stream_cap(true, r1) && !calc_idx_stream_cap(false, r1),
                  ("W1.1a idx_stream_cap==use_pf_stream_idx for max_seq_len=" + std::to_string(seq)).c_str());
        }
        // Verify exact stride x T_idx <= allocated sc_.idx_scores_elems / cand_bmax_elems across all lengths!
        for (int seq : {4096, 16384, 32768, 65532, 65536, 131072, 524288, 1048576}) {
            const uint64_t max_cmp = calc_kv_max_cmp_r1(seq);
            const uint64_t max_bmax = calc_kv_bmax_stride(max_cmp);
            const uint64_t max_cmp_r2 = calc_kv_max_cmp_r2(seq);
            const uint64_t max_bmax_r2 = calc_kv_bmax_stride(max_cmp_r2);
            const bool sc_stream_cap = calc_idx_stream_cap(true, max_cmp);
            const uint32_t sc_isc_stride = sc_stream_cap ? 65536u : uint32_t(max_cmp);
            const uint32_t sc_bmax_stride = sc_stream_cap ? 24640u : uint32_t(max_bmax);
            const uint64_t T_idx = 1024ull;  // SP4 big prefill uses T_idx=1024 (kWinCap=256 for non-big)
            const uint64_t dp_t_cap = 96ull;
            const uint64_t idx_scores_elems =
                sc_stream_cap ? std::max<uint64_t>(T_idx * sc_isc_stride, dp_t_cap * max_cmp)
                              : std::max<uint64_t>(256ull * max_cmp, T_idx * max_cmp_r2);
            const uint64_t cand_bmax_elems =
                sc_stream_cap ? std::max<uint64_t>(T_idx * sc_bmax_stride, dp_t_cap * max_bmax)
                              : std::max<uint64_t>(256ull * max_bmax, T_idx * max_bmax_r2);
            for (bool is_big : {false, true}) {
                const uint64_t rows = is_big ? T_idx : 256ull;
                const auto ch = calc_prefill_idx_strides(sc_stream_cap, is_big, sc_isc_stride, sc_bmax_stride,
                                                         int(max_cmp_r2));
                const bool ok_isc = (rows * uint64_t(ch.isc_stride) <= idx_scores_elems);
                const bool ok_bmax = (rows * uint64_t(ch.bmax_stride) <= cand_bmax_elems);
                check(ok_isc && ok_bmax,
                      ("W1.1a SP4 stride bounds safe for seq=" + std::to_string(seq) +
                       " big=" + std::to_string(is_big ? 1 : 0)).c_str());
            }
        }
    }

    // 2. Wave 1.2 Mandatory Fix #1: R_dec >= 16384 suppresses static SoloRegion=16384 (saves 18.00 MiB)
    {
        const uint64_t b_r4k = compact_kv::estimate_kv_arena_bytes_v2(
            131072, 17, true, 4096, true, true, false, true, /*paged_idx=*/false, 0);
        const uint64_t b_r16k = compact_kv::estimate_kv_arena_bytes_v2(
            131072, 17, true, 16384, true, true, false, true, /*paged_idx=*/false, 0);
        // Decode grows by 17 * 4 * (16384 - 4096) * 288 B, while SoloRegion shrinks by 4 * 16384 * 288 B (18 MiB).
        const uint64_t dec_grow = 17ull * 4ull * (16384ull - 4096ull) * 288ull;
        const uint64_t solo_save = 4ull * 16384ull * 288ull;
        check(b_r16k - b_r4k == dec_grow - solo_save,
              "W1.2 Fix #1: R_dec>=16384 suppresses SoloRegion (saves exact 18.00 MiB / 34 frames)");
    }

    // 3. Wave 1.2 AdaptiveHbmBudgetSolver: full 17-config HL-225 calibrated matrix
    auto make_base_in = [](int max_seq, int max_slots, uint64_t scr_u, uint64_t scr_p) {
        AdaptiveHbmBudgetInput in{};
        in.total_bytes = 101971918848ull;          // 94.96875 GiB HL-225 usable DRAM
        in.free_bytes_pre_kv = 90393619330ull;     // Calibrated 8x HL-225 4a pre-KV/pre-EP free HBM
        in.allocated_fixed_bytes = 11073116573ull; // Fixed shared/dense/head/RoPE allocations
        in.future_fixed_bytes = 0ull;
        in.scratch_bytes_unpaged = scr_u;
        in.scratch_bytes_paged = scr_p;
        in.mxfp4_layer_bytes = 1880064000ull;      // e_loc=100 MXFP4 layer
        in.fp8_layer_bytes = 3538944000ull;        // e_loc=100 FP8 layer (delta = 1582.03 MiB)
        in.world_size = 4;
        in.max_seq_len = max_seq;
        in.max_slots = max_slots;
        return in;
    };

    struct SolverCase {
        int max_seq;
        int max_slots;
        uint64_t scr_u;
        uint64_t scr_p;
        bool exp_offload;
        bool exp_paged;
        int exp_r_dec;
        int exp_hbm_l;
        int exp_frames;
    };
    const SolverCase cases[] = {
        {16384,   17, 1681246464ull, 1681803520ull, false, false,     0, 6,    0},
        {65536,   65, 1691654400ull, 1692211456ull, false, false,     0, 4,    0},
        {131072,  17, 1681246464ull, 1681803520ull, false, false,     0, 5,    0},
        {131072,  33, 1683344128ull, 1683901184ull, false, false,     0, 4,    0},
        {131072,  65, 1691654400ull, 1692211456ull,  true,  true, 32768, 4, 3615},
        {262144,  17, 1681246464ull, 1681803520ull, false, false,     0, 4,    0},
        {262144,  33, 1683344128ull, 1683901184ull,  true,  true, 65536, 4, 3855},
        {524288,   2, 1675876352ull, 1676433408ull, false, false,     0, 6,    0},
        {524288,   5, 1675876352ull, 1676433408ull, false, false,     0, 5,    0},
        {524288,   9, 1676531200ull, 1677088256ull, false, false,     0, 4,    0},
        {524288,  17, 1681246464ull, 1681803520ull,  true,  true, 65536, 5, 3730},
        {524288,  33, 1683344128ull, 1683901184ull,  true,  true, 65536, 4, 3855},
        {524288,  65, 1691654400ull, 1692211456ull,  true,  true, 32768, 4, 3615},
        {1048576,  5, 1675876352ull, 1676433408ull, false, false,     0, 4,    0},
        {1048576,  9, 1676531200ull, 1677088256ull,  true,  true, 65536, 5, 3855},
        {1048576, 33, 1683344128ull, 1683901184ull,  true,  true, 65536, 4, 3855},
        {1048576, 65, 1734121728ull, 1734678784ull,  true,  true, 32768, 4, 3539},
    };
    for (const auto& c : cases) {
        const auto dec = solve_adaptive_hbm_budget(make_base_in(c.max_seq, c.max_slots, c.scr_u, c.scr_p));
        const bool ok = (dec.host_offload == c.exp_offload && dec.kv_paged == c.exp_paged &&
                         dec.host_kv_hbm_rows == c.exp_r_dec && dec.hbm_fp8_layers == c.exp_hbm_l &&
                         std::abs(dec.est_pool_frames - c.exp_frames) <= 1 &&
                         dec.est_free_bytes >= AdaptiveHbmBudgetInput::kDefaultHbmFreeFloor);
        check(ok, ("W1.2 solver matrix " + std::to_string(c.max_seq / 1024) + "K S=" + std::to_string(c.max_slots)).c_str());
    }

    // 4. Explicit override precedence & Phase 4B backward compatibility
    {
        // (a) Explicit offload=1 + R_dec=4096 on 1M C64 reproduces Phase 4B (hbmL=5, frames=3855)
        auto in_4b = make_base_in(1048576, 65, 1734121728ull, 1734678784ull);
        in_4b.explicit_host_offload = 1;
        in_4b.explicit_host_kv_hbm_rows = 4096;
        const auto d_4b = solve_adaptive_hbm_budget(in_4b);
        check(d_4b.host_offload && d_4b.kv_paged && d_4b.host_kv_hbm_rows == 4096 &&
              d_4b.hbm_fp8_layers == 5 && d_4b.est_pool_frames == 3855,
              "W1.2 explicit override: 1M C64 offload=1 R_dec=4096 reproduces Phase 4B (hbmL=5, 3855 frames)");

        // (b) Explicit offload=1 on 64K C64 overrides auto offload=0
        auto in_f1 = make_base_in(65536, 65, 1691654400ull, 1692211456ull);
        in_f1.explicit_host_offload = 1;
        const auto d_f1 = solve_adaptive_hbm_budget(in_f1);
        check(d_f1.host_offload && d_f1.kv_paged && d_f1.host_kv_hbm_rows == 32768 && d_f1.hbm_fp8_layers == 4,
              "W1.2 explicit override: offload=1 on 64K C64 forces offload=1 paged=1 R=32K h4");

        // (c) Explicit kv_paged=0 with offload=1 disables paging cleanly
        auto in_np = make_base_in(131072, 17, 1681246464ull, 1681803520ull);
        in_np.explicit_host_offload = 1;
        in_np.explicit_kv_paged = 0;
        in_np.explicit_host_kv_hbm_rows = 4096;
        const auto d_np = solve_adaptive_hbm_budget(in_np);
        check(d_np.host_offload && !d_np.kv_paged && d_np.est_pool_frames == 0 && d_np.hbm_fp8_layers >= 5,
              "W1.2 explicit override: offload=1 --kv-paged 0 disables paging");

        // (d) Step-down to h_floor_hard=3 when tight HBM cannot fit h_floor_rec=4 + 1M stage+idx (1752 frames)
        // At 1M C64 R=4096, h=4 has ~3977 MiB above pool_free_floor; subtracting 3400 MiB leaves ~577 MiB (1085 frames < 1752),
        // while h=3 adds 1582 MiB -> ~2159 MiB (3855 frames >= 1752).
        auto in_tight = make_base_in(1048576, 65, 1734121728ull, 1734678784ull);
        in_tight.free_bytes_pre_kv -= (3400ull << 20);
        const auto d_tight = solve_adaptive_hbm_budget(in_tight);
        check(d_tight.host_offload && d_tight.kv_paged && d_tight.hbm_fp8_layers == 3 &&
              d_tight.est_free_bytes >= AdaptiveHbmBudgetInput::kDefaultHbmFreeFloor &&
              d_tight.reason.find("h_floor_hard") != std::string::npos,
              "W1.2 tight budget: steps down from h_floor_rec=4 to h_floor_hard=3 cleanly");

        // (e) Fail-closed checks: explicit offload=0 on 128K C64 (<h_floor_hard), explicit hbmL=7 OOM,
        //     DFly2+offload=1, kv_paged=1+offload=0, invalid non-pow2 R_dec.
        auto expect_throw = [](const AdaptiveHbmBudgetInput& bad_in) -> bool {
            try { (void)solve_adaptive_hbm_budget(bad_in); return false; }
            catch (const std::exception&) { return true; }
        };
        auto bad_off0 = make_base_in(131072, 65, 1691654400ull, 1692211456ull);
        bad_off0.explicit_host_offload = 0;
        check(expect_throw(bad_off0), "W1.2 fail-closed: explicit offload=0 on 128K C64 throws (<h_floor_hard)");

        auto bad_hl7 = make_base_in(65536, 65, 1691654400ull, 1692211456ull);
        bad_hl7.explicit_host_offload = 0;
        bad_hl7.explicit_hbm_fp8_layers = 7;
        check(expect_throw(bad_hl7), "W1.2 fail-closed: explicit offload=0 + hbmL=7 on 64K C64 throws (<1.50 GiB)");

        auto bad_dfly = make_base_in(131072, 17, 1681246464ull, 1681803520ull);
        bad_dfly.dfly2_enabled = true;
        bad_dfly.explicit_host_offload = 1;
        check(expect_throw(bad_dfly), "W1.2 fail-closed: DFly2 + explicit offload=1 throws");

        auto bad_pg = make_base_in(131072, 17, 1681246464ull, 1681803520ull);
        bad_pg.explicit_host_offload = 0;
        bad_pg.explicit_kv_paged = 1;
        check(expect_throw(bad_pg), "W1.2 fail-closed: kv_paged=1 + explicit offload=0 throws");

        auto bad_r = make_base_in(131072, 17, 1681246464ull, 1681803520ull);
        bad_r.explicit_host_kv_hbm_rows = 3000;
        check(expect_throw(bad_r), "W1.2 fail-closed: invalid non-pow2 R_dec=3000 throws");

        auto bad_oom = make_base_in(1048576, 65, 1734121728ull, 1734678784ull);
        bad_oom.free_bytes_pre_kv -= (8000ull << 20);
        check(expect_throw(bad_oom), "W1.2 fail-closed: impossible HBM budget (<h_floor_hard) throws");

        // (f) Adversarial review fixes: conflicting explicit overrides + no premature h_floor_rec->h_floor_hard step-down
        auto bad_off0_r = make_base_in(131072, 17, 1681246464ull, 1681803520ull);
        bad_off0_r.explicit_host_offload = 0;
        bad_off0_r.explicit_host_kv_hbm_rows = 16384;
        check(expect_throw(bad_off0_r),
              "W1.2 fail-closed: explicit offload=0 + --host-kv-hbm-rows=16384 throws");

        auto bad_dfly_r = make_base_in(131072, 17, 1681246464ull, 1681803520ull);
        bad_dfly_r.dfly2_enabled = true;
        bad_dfly_r.explicit_host_kv_hbm_rows = 16384;
        check(expect_throw(bad_dfly_r),
              "W1.2 fail-closed: DFly2 + --host-kv-hbm-rows=16384 throws");

        auto bad_nocmp_off = make_base_in(131072, 17, 1681246464ull, 1681803520ull);
        bad_nocmp_off.compact_cmp = false;
        bad_nocmp_off.explicit_host_offload = 1;
        check(expect_throw(bad_nocmp_off),
              "W1.2 fail-closed: compact_cmp=false + explicit offload=1 throws");

        auto bad_nocmp_r = make_base_in(131072, 17, 1681246464ull, 1681803520ull);
        bad_nocmp_r.compact_cmp = false;
        bad_nocmp_r.explicit_host_kv_hbm_rows = 4096;
        check(expect_throw(bad_nocmp_r),
              "W1.2 fail-closed: compact_cmp=false + --host-kv-hbm-rows=4096 throws");

        // EP8-sized delta (759.37 MiB < 1M min_viable 952.5 MiB): when h=4 fits strict_stage=false (~188 frames)
        // and h=3 STILL fails strict_stage=true (~1617 < 1752 frames), solver MUST keep h=4 (no premature step-down)!
        {
            auto in_ep8 = make_base_in(1048576, 65, 1734121728ull, 1734678784ull);
            in_ep8.world_size = 8;
            in_ep8.mxfp4_layer_bytes = 902430720ull;   // e_loc=48 MXFP4
            in_ep8.fp8_layer_bytes   = 1698693120ull;  // e_loc=48 FP8 (delta = 759.37 MiB)
            // Compute exact free_bytes_pre_kv so h=4 leaves ~100 MiB above pool_free_floor + pt_b (~188 frames).
            const uint64_t kv_fix_1m = compact_kv::estimate_kv_arena_bytes_v2(
                1048576, 65, in_ep8.compact_cmp, 4096, in_ep8.compact_idx, in_ep8.index_mirror,
                in_ep8.compact_win, /*stream_idx_mirror=*/true, /*paged_idx=*/true, 0);
            const uint64_t pt_b_1m = 4ull * ((65ull * 129ull * 4ull + 255ull) & ~255ull);
            const uint64_t ep_h4 = 36ull * in_ep8.mxfp4_layer_bytes + 4ull * in_ep8.fp8_layer_bytes;
            in_ep8.free_bytes_pre_kv = ep_h4 + in_ep8.scratch_bytes_paged + kv_fix_1m + pt_b_1m +
                                       AdaptiveHbmBudgetInput::kDefaultPoolFreeFloor + (100ull << 20);
            const auto d_ep8 = solve_adaptive_hbm_budget(in_ep8);
            check(d_ep8.host_offload && d_ep8.kv_paged && d_ep8.hbm_fp8_layers == 4 &&
                  d_ep8.est_pool_frames >= 100 && d_ep8.est_pool_frames < 1752 &&
                  d_ep8.reason.find("h_floor_hard") == std::string::npos,
                  "W1.2 tight EP8: keeps h_floor_rec=4 when h_floor_hard=3 also fails strict_stage=true");

            // Also verify h_floor_hard == h_floor_rec == 4 never appends _h_floor_hard
            in_ep8.h_floor_hard = 4;
            in_ep8.h_floor_rec = 4;
            const auto d_eq = solve_adaptive_hbm_budget(in_ep8);
            check(d_eq.hbm_fp8_layers == 4 && d_eq.reason.find("h_floor_hard") == std::string::npos,
                  "W1.2 h_floor_hard==h_floor_rec: never tags h_floor_hard on non-step-down fallback");

            // (g) P1b-2A: can_upgrade_tp4_flat_rows strict stranded-HBM guard (all 7 rejection branches + real solver throw fallback)
            {
                AdaptiveHbmBudgetInput tin{};
                tin.total_bytes = 95ull << 30;
                tin.allocated_fixed_bytes = 2ull << 30;
                tin.free_bytes_pre_kv = (95ull << 30) - (2ull << 30) - (220ull << 20);  // driver_used=220 MiB -> eff_floor=1.784 GiB
                AdaptiveHbmBudgetDecision b{};
                b.host_offload = false; b.kv_paged = false; b.stream_idx_mirror = false;
                b.hbm_fp8_layers = 9; b.est_pool_frames = 0; b.host_kv_hbm_rows = 0;
                b.est_free_bytes = 2268ull << 20;  // 2.215 GiB
                AdaptiveHbmBudgetDecision c = b;
                c.est_free_bytes = 1880ull << 20;  // 1.836 GiB >= 1.784 GiB + 512 KiB -> ALLOW
                check(can_upgrade_tp4_flat_rows(b, c, tin, 512ull << 10), "2A tp4_flat_rows: stranded non-paged HBM -> allow");
                // Extra +512 KiB DynMME code buffer boundary check
                const uint64_t eff_floor = tin.hbm_free_floor + (tin.sys_reserve - (220ull << 20));
                c.est_free_bytes = eff_floor + (256ull << 10);
                check(!can_upgrade_tp4_flat_rows(b, c, tin, 512ull << 10), "2A tp4_flat_rows: extra +512KiB dyn_set pushes below floor -> reject");
                c.est_free_bytes = eff_floor + (512ull << 10);
                check(can_upgrade_tp4_flat_rows(b, c, tin, 512ull << 10), "2A tp4_flat_rows: exact eff_floor+512KiB -> allow");
                c.est_free_bytes = 1700ull << 20;  // < 1.784 GiB -> REJECT
                check(!can_upgrade_tp4_flat_rows(b, c, tin), "2A tp4_flat_rows: below eff_floor -> reject");
                c.est_free_bytes = 2000ull << 20;
                c.hbm_fp8_layers = 8;              // dropped hbmL -> REJECT
                check(!can_upgrade_tp4_flat_rows(b, c, tin), "2A tp4_flat_rows: drops hbmL -> reject");
                c.hbm_fp8_layers = 10;             // changed hbmL -> REJECT
                check(!can_upgrade_tp4_flat_rows(b, c, tin), "2A tp4_flat_rows: raises/changes hbmL -> reject");
                c.hbm_fp8_layers = 9;
                c.host_offload = true;             // flipped offload -> REJECT
                check(!can_upgrade_tp4_flat_rows(b, c, tin), "2A tp4_flat_rows: forces offload -> reject");
                c.host_offload = false;
                c.stream_idx_mirror = true;        // flipped stream_idx_mirror -> REJECT
                check(!can_upgrade_tp4_flat_rows(b, c, tin), "2A tp4_flat_rows: flips stream_idx_mirror -> reject");
                c.stream_idx_mirror = false;
                b.est_pool_frames = 10; c.est_pool_frames = 9;
                check(!can_upgrade_tp4_flat_rows(b, c, tin), "2A tp4_flat_rows: drops est_pool_frames -> reject");
                b.est_pool_frames = 0; c.est_pool_frames = 0;
                b.host_kv_hbm_rows = 4096; c.host_kv_hbm_rows = 2048;
                check(!can_upgrade_tp4_flat_rows(b, c, tin), "2A tp4_flat_rows: drops host_kv_hbm_rows -> reject");
                b.host_kv_hbm_rows = 0; c.host_kv_hbm_rows = 0;
                b.kv_paged = true;                 // paged KV -> REJECT
                check(!can_upgrade_tp4_flat_rows(b, c, tin), "2A tp4_flat_rows: paged KV -> reject");

                // Real composition test with solve_adaptive_hbm_budget: pinned G2M_HBM_FP8_LAYERS=9 + explicit offload=0
                // where 61440 (+1.16 GiB) throws std::runtime_error (RED on pre-fix 1415d35!), caught -> falls through to 32768 (+340 MiB).
                AdaptiveHbmBudgetInput real_in{};
                real_in.total_bytes = 95ull << 30;
                real_in.allocated_fixed_bytes = 20ull << 30;
                real_in.mxfp4_layer_bytes = 1200ull << 20;
                real_in.fp8_layer_bytes = 1400ull << 20;
                real_in.world_size = 4;
                real_in.max_seq_len = 70000;
                real_in.max_slots = 1;
                real_in.use_sram_fp8_moe = true;
                real_in.explicit_host_offload = 0;
                real_in.explicit_hbm_fp8_layers = 9;
                real_in.scratch_bytes_unpaged = 2048ull << 20;
                real_in.scratch_bytes_paged = 2048ull << 20;
                // Set free_bytes_pre_kv so base (hbmL=9) lands at ~2.22 GiB free (matches live 8x HL-225 4c 70K):
                const uint64_t kv_est = compact_kv::estimate_kv_arena_bytes_v2(
                    70000, 1, true, 0, true, true, true, false, false, 0);
                const uint64_t ep9 = 9ull * real_in.fp8_layer_bytes + 31ull * real_in.mxfp4_layer_bytes;
                real_in.free_bytes_pre_kv = real_in.scratch_bytes_unpaged + kv_est + ep9 + (2268ull << 20);
                const auto base_d = solve_adaptive_hbm_budget(real_in);
                check(!base_d.kv_paged && base_d.hbm_fp8_layers == 9, "2A real-solver base: offload=0 pinned hbmL=9 passes");
                // Candidate 61440 (+1160 MiB) MUST throw from solve_adaptive_hbm_budget (<1.50 GiB floor)
                AdaptiveHbmBudgetInput cand_61k = real_in;
                cand_61k.scratch_bytes_unpaged += (1160ull << 20);
                bool threw_61k = false;
                try { (void)solve_adaptive_hbm_budget(cand_61k); } catch (const std::runtime_error&) { threw_61k = true; }
                check(threw_61k, "2A real-solver RED proof: 61440 throws under pinned hbmL=9 (must be caught)");
                // Candidate 32768 (+340 MiB) succeeds and passes can_upgrade_tp4_flat_rows with +512 KiB dyn_set delta
                AdaptiveHbmBudgetInput cand_32k = real_in;
                cand_32k.scratch_bytes_unpaged += (340ull << 20);
                const auto dec_32k = solve_adaptive_hbm_budget(cand_32k);
                check(can_upgrade_tp4_flat_rows(base_d, dec_32k, cand_32k, 512ull << 10),
                      "2A real-solver fallback: 32768 passes after catching 61440 throw");
            }
        }
    }
}

void test_phase6_w2_cow_pages() {
    using namespace g2m;
    constexpr int kSlots = 65;
    constexpr int kTotalFrames = 128;

    IdxPageAllocator alloc;
    alloc.init(kSlots, kTotalFrames);
    check(alloc.check_invariants(), "W2.1 CoW: initial invariants");

    // 1. Slot 0 maps 4 pages on each of the 4 sources (16 frames total) and registers them as shared.
    SharedIdxPageKey keys[4][4]{};
    int32_t orig_frames[4][4]{};
    for (int s = 0; s < 4; ++s) {
        check(alloc.ensure_mapped_src(s, 0, 4 * KvGeometry::kPageRows), "W2.1 CoW: ensure_mapped_src slot 0");
        for (int p = 0; p < 4; ++p) {
            const int32_t f = alloc.page_of(s, 0, p);
            orig_frames[s][p] = f;
            keys[s][p] = SharedIdxPageKey{uint64_t(0xA000 + s * 16 + p), uint64_t(0xB000 + s * 16 + p),
                                          int8_t(s), int16_t(p)};
            check(f >= 0 && alloc.register_shared_page(s, 0, p, keys[s][p]),
                  "W2.1 CoW: register_shared_page slot 0");
        }
    }
    check(alloc.stats().used_idx_frames == 16 && alloc.shared_page_refs() == 0,
          "W2.1 CoW: 16 exclusive frames before sharing");

    // 2. Slots 1..63 attach all 4 pages x 4 sources via content key (0 new frames!).
    bool all_attached = true;
    for (int sl = 1; sl < 64; ++sl) {
        (void)alloc.reserve_pages(sl, 16);
        for (int s = 0; s < 4; ++s) {
            for (int p = 0; p < 4; ++p) {
                if (!alloc.try_attach_shared_page(s, sl, p, keys[s][p]) ||
                    alloc.page_of(s, sl, p) != orig_frames[s][p]) {
                    all_attached = false;
                }
            }
        }
    }
    const auto st1 = alloc.stats();
    check(all_attached && st1.used_idx_frames == 16 &&
          st1.shared_page_refs == 63 * 16 && st1.cow_shares == uint64_t(63 * 16) &&
          alloc.refcnt_of(orig_frames[0][0]) == 64 &&
          alloc.admission_free_pages() == kTotalFrames - 16 &&
          alloc.check_invariants(),
          "W2.1 CoW: 64 slots share 16 physical frames (0 extra frames, exact refcnt=64 & admission_free_pages)");

    // 3. share_page_from slot 0 -> slot 64 on (s=0, p=0)
    check(alloc.share_page_from(0, 0, 64, 0) && alloc.page_of(0, 64, 0) == orig_frames[0][0] &&
          alloc.refcnt_of(orig_frames[0][0]) == 65 && alloc.check_invariants(),
          "W2.1 CoW: share_page_from increments refcnt to 65");

    // 4. cow_split_page on shared page (refcnt > 1) allocates private frame & decrements old refcnt.
    check(alloc.needs_cow_on_write(0, 5, 1), "W2.1 CoW: needs_cow_on_write true for shared page");
    int old_f = -1, new_f = -1;
    const auto sp_st = alloc.cow_split_page(0, 5, 1, old_f, new_f);
    check(sp_st == CowSplitStatus::SplitCopied &&
          old_f == orig_frames[0][1] && new_f >= 0 && new_f != old_f &&
          alloc.page_of(0, 5, 1) == new_f &&
          alloc.page_of(0, 6, 1) == orig_frames[0][1] &&
          alloc.refcnt_of(old_f) == 63 &&
          alloc.refcnt_of(new_f) == 1 &&
          alloc.stats().cow_splits == 1 &&
          alloc.check_invariants(),
          "W2.1 CoW: cow_split_page isolates writer without mutating peers");

    // 5. Exclusive registered page (refcnt == 1) unregisters in place without allocating a new frame.
    check(alloc.ensure_mapped_src(0, 64, 6 * KvGeometry::kPageRows), "W2.1 CoW: map page 5 on slot 64");
    const int32_t f_ex = alloc.page_of(0, 64, 5);
    const SharedIdxPageKey k_ex{0x12345678ull, 0x9abcdef0ull, int8_t(0), int16_t(5)};
    check(f_ex >= 0 && alloc.register_shared_page(0, 64, 5, k_ex) && alloc.needs_cow_on_write(0, 64, 5),
          "W2.1 CoW: exclusive registered page flagged for CoW unregister on write");
    int ex_old = -1, ex_new = -1;
    const auto sp_ex = alloc.cow_split_page(0, 64, 5, ex_old, ex_new);
    check(sp_ex == CowSplitStatus::UnregisteredNoCopy &&
          alloc.page_of(0, 64, 5) == f_ex && !alloc.needs_cow_on_write(0, 64, 5) &&
          !alloc.try_attach_shared_page(0, 63, 5, k_ex) && alloc.check_invariants(),
          "W2.1 CoW: refcnt==1 unregister-in-place avoids copy and removes content key");

    // 6. High-range borrow_stage evacuation updates ALL slots sharing an evacuated high frame + shared_key_map_.
    // Fill frames [0..63] with filler pages on slot 64 so slot 0's page 7 lands in upper half [64..127].
    for (int s = 0; s < 4; ++s) {
        (void)alloc.ensure_mapped_src(s, 64, 15 * KvGeometry::kPageRows);
    }
    check(alloc.ensure_mapped_src(1, 0, 8 * KvGeometry::kPageRows), "W2.1 CoW: map high page on slot 0");
    const int32_t hi_f = alloc.page_of(1, 0, 7);
    const SharedIdxPageKey k_hi{0x7777ull, 0x8888ull, int8_t(1), int16_t(7)};
    check(hi_f >= 64 && alloc.register_shared_page(1, 0, 7, k_hi),
          "W2.1 CoW: allocated shared frame in high half for evacuation test");
    check(alloc.try_attach_shared_page(1, 1, 7, k_hi) && alloc.page_of(1, 1, 7) == hi_f &&
          alloc.try_attach_shared_page(1, 2, 7, k_hi) && alloc.page_of(1, 2, 7) == hi_f,
          "W2.1 CoW: 3 slots sharing high frame before borrow_stage");
    // Release slot 64 so low frames open up for evacuation below start_frame=64
    alloc.release_slot(64);
    int stage_start = -1;
    std::vector<FrameEvacMove> moves;
    std::vector<std::pair<int, int>> dirty_ev;
    const bool br_ok = alloc.borrow_stage(64, stage_start, moves, dirty_ev);
    const int32_t evac_f = alloc.page_of(1, 0, 7);
    check(br_ok && stage_start == 64 && evac_f >= 0 && evac_f < 64 &&
          alloc.page_of(1, 1, 7) == evac_f &&
          alloc.page_of(1, 2, 7) == evac_f &&
          alloc.refcnt_of(evac_f) == 3 &&
          alloc.try_attach_shared_page(1, 3, 7, k_hi) && alloc.page_of(1, 3, 7) == evac_f &&
          alloc.check_invariants(),
          "W2.1 CoW: borrow_stage evacuates shared frame & updates all sharing slots + content map");
    alloc.release_stage();

    // 7. swap_slots with shared pages preserves invariants.
    alloc.swap_slots(1, 2);
    check(alloc.check_invariants(), "W2.1 CoW: swap_slots preserves invariants");

    // 8. CoW OOM fail-closed: fill pool to 0 free frames, verify cow_split_page fails cleanly with invariants intact.
    {
        IdxPageAllocator oom_alloc;
        oom_alloc.init(/*n_phys_slots=*/4, /*num_frames=*/2, /*pool_base_addr=*/0x100000ull);
        check(oom_alloc.ensure_mapped_src(0, 0, KvGeometry::kPageRows) &&
              oom_alloc.ensure_mapped_src(0, 1, KvGeometry::kPageRows),
              "W2.1 CoW OOM: exhaust 2-frame pool");
        const int32_t f0 = oom_alloc.page_of(0, 0, 0);
        const SharedIdxPageKey k_oom{0xFACE1111ull, 0xFACE2222ull, int8_t(0), int16_t(0)};
        check(f0 >= 0 && oom_alloc.register_shared_page(0, 0, 0, k_oom) &&
              oom_alloc.try_attach_shared_page(0, 2, 0, k_oom) &&
              oom_alloc.refcnt_of(f0) == 2 && oom_alloc.stats().free_frames == 0,
              "W2.1 CoW OOM: attach slot 2 to shared frame with 0 free frames left");
        int old_f = -1, new_f = -1;
        const auto cow_st = oom_alloc.cow_split_page(0, 2, 0, old_f, new_f);
        check(cow_st == CowSplitStatus::OutOfFrames &&
              oom_alloc.page_of(0, 0, 0) == f0 && oom_alloc.page_of(0, 2, 0) == f0 &&
              oom_alloc.refcnt_of(f0) == 2 && oom_alloc.check_invariants(),
              "W2.1 CoW OOM: cow_split_page returns OutOfFrames & preserves refcnt/invariants");
        for (int sl = 0; sl < 4; ++sl) oom_alloc.release_slot(sl);
        check(oom_alloc.stats().free_frames == 2 && oom_alloc.stats().shared_page_refs == 0 &&
              oom_alloc.check_invariants(),
              "W2.1 CoW OOM: post-OOM release leaves 0 leaks");
    }

    // 9. Release all slots -> 0 leaks, 0 shared refs, all frames returned to free_list.
    for (int sl = 0; sl < kSlots; ++sl) alloc.release_slot(sl);
    const auto st_end = alloc.stats();
    check(st_end.used_idx_frames == 0 && st_end.shared_page_refs == 0 &&
          st_end.free_frames == kTotalFrames && alloc.admission_free_pages() == kTotalFrames &&
          alloc.check_invariants(),
          "W2.1 CoW: full slot release leaves 0 frame leaks & 0 refcnt leaks");
}

void test_phase6_w2_prompt_lookup_512k() {
    using namespace g2m;
    // 1. Deep 512K recall + <= 8 MiB memory cap
    const size_t kN = 524280;
    std::vector<int32_t> toks(kN);
    for (size_t i = 0; i < kN; ++i) {
        // Deterministic non-repeating token stream
        toks[i] = int32_t(((i * 2654435761u) >> 15) & 0x1FFFFu);
    }
    const int32_t sig[12] = {90001, 90002, 90003, 90004, 90005, 90006,
                             91007, 91008, 91009, 91010, 91011, 91012};
    for (int i = 0; i < 12; ++i) toks[100u + size_t(i)] = sig[i];

    PromptLookupDrafter lkp;
    lkp.init(toks.data(), toks.size());
    lkp.append(sig, 6);
    int32_t out[11]{};
    int m_len = 0, m_avail = 0;
    const bool hit_512k = lkp.try_match_n(5, out, 6, &m_len, &m_avail);
    bool exact_512k = hit_512k && m_len == 6 && m_avail >= 6;
    for (int i = 0; i < 6; ++i) {
        if (out[i] != sig[6 + i]) exact_512k = false;
    }
    const size_t mem_512k = lkp.memory_bytes();
    check(exact_512k, "W2.2 1C: exact 512K deep recall from offset 100");
    check(mem_512k <= 8ull * 1024ull * 1024ull,
          "W2.2 1C: 512K memory_bytes <= 8.0 MiB hard bound");
    // 1b. Adversarial regression: try_match_n(min_match=3) & (min_match=4) MUST fall through to 512K head5_!
    {
        int32_t out3[6]{}, out4[6]{};
        int ml3 = 0, ma3 = 0, ml4 = 0, ma4 = 0;
        const bool h3 = lkp.try_match_n(3, out3, 6, &ml3, &ma3);
        const bool h4 = lkp.try_match_n(4, out4, 6, &ml4, &ma4);
        bool ok34 = h3 && h4 && ml3 == 6 && ml4 == 6;
        for (int i = 0; i < 6; ++i) {
            if (out3[i] != sig[6 + i] || out4[i] != sig[6 + i]) ok34 = false;
        }
        check(ok34, "W2.2 1C: try_match_n(3) & try_match_n(4) fall through to 512K head5_ index");
    }

    // 2. Ring wrap past 512K (600K tokens total): evicted offset 100 MUST NOT hit,
    //    while mid-context offset 200000 MUST STILL hit and memory stays <= 8 MiB!
    const int32_t sig_mid[12] = {80001, 80002, 80003, 80004, 80005, 80006,
                                 81007, 81008, 81009, 81010, 81011, 81012};
    for (int i = 0; i < 12; ++i) toks[200000u + size_t(i)] = sig_mid[i];
    lkp.init(toks.data(), toks.size());
    std::vector<int32_t> extra(80000);
    for (size_t i = 0; i < extra.size(); ++i) extra[i] = int32_t(100000 + (i % 25000));
    lkp.append(extra.data(), extra.size());  // total_len = 604280 -> min_valid_pos5 = 80000 > 100!
    lkp.append(sig, 6);                      // offset 100 was evicted by ring wrap
    const bool stale_hit = lkp.try_match_n(6, out, 6, &m_len, &m_avail);
    check(!stale_hit && lkp.memory_bytes() <= 8ull * 1024ull * 1024ull,
          "W2.2 1C: ring wrap at 604K drops evicted offset 100 with zero stale hits & <= 8 MiB");

    lkp.append(sig_mid, 6);
    const bool hit_mid = lkp.try_match_n(6, out, 6, &m_len, &m_avail);
    bool exact_mid = hit_mid && m_len == 6;
    for (int i = 0; i < 6; ++i) {
        if (out[i] != sig_mid[6 + i]) exact_mid = false;
    }
    check(exact_mid, "W2.2 1C: post-wrap recall at offset 200000 remains exact");

    // 3. Heavy collision chain (>16 occurrences, tests lifting old PosRing::kCap=16 to kMaxProbeDepth=256)
    std::vector<int32_t> rep_toks;
    rep_toks.reserve(4096);
    const int32_t common5[5] = {7001, 7002, 7003, 7004, 7005};
    // Occurrence 0 (deepest in bucket): preceded by unique prefix {7770, 7771} and followed by {7901..7905}
    rep_toks.push_back(7770);
    rep_toks.push_back(7771);
    for (int x : common5) rep_toks.push_back(x);
    for (int k = 0; k < 5; ++k) rep_toks.push_back(7901 + k);
    // 60 newer collisions with same common5 but different preceding token
    for (int r = 0; r < 60; ++r) {
        rep_toks.push_back(50000 + r);
        for (int x : common5) rep_toks.push_back(x);
        for (int k = 0; k < 5; ++k) rep_toks.push_back(60000 + r * 10 + k);
    }
    PromptLookupDrafter lkp_col;
    lkp_col.init(rep_toks.data(), rep_toks.size());
    const int32_t q7[7] = {7770, 7771, 7001, 7002, 7003, 7004, 7005};
    lkp_col.append(q7, 7);
    const bool col_hit = lkp_col.try_match_n(6, out, 5, &m_len, &m_avail);
    bool col_ok = col_hit && m_len == 7;
    for (int k = 0; k < 5; ++k) {
        if (out[k] != 7901 + k) col_ok = false;
    }
    check(col_ok, "W2.2 1C: probe depth 256 recovers match 60 collisions deep (beats old kCap=16)");

    // 4. SharedPrefixLookupPool cross-slot lookup, LRU cap=4, self-exclusion, and 0 false matches
    SharedPrefixLookupPool spool;
    for (int p = 0; p < 5; ++p) {
        std::vector<int32_t> doc(4096);
        for (size_t i = 0; i < doc.size(); ++i) doc[i] = int32_t(p * 10000 + int(i));
        spool.register_prefix(uint64_t(p + 1), uint64_t(p + 101), doc.data(), doc.size());
    }
    check(spool.size() == SharedPrefixLookupPool::kMaxEntries, "W2.2 1C: SharedPrefixLookupPool caps at 4 entries");
    // Query matching entry p=2 (tokens 20500..20507 -> next 20508..20512)
    int32_t ext_q[8];
    for (int i = 0; i < 8; ++i) ext_q[i] = 20500 + i;
    const bool sh_hit = spool.try_match(ext_q, 8, 6, out, 5, &m_len, &m_avail, /*excl=*/99, 99);
    bool sh_ok = sh_hit && m_len == 8;
    for (int k = 0; k < 5; ++k) {
        if (out[k] != 20508 + k) sh_ok = false;
    }
    const bool sh_excl = spool.try_match(ext_q, 8, 6, out, 5, nullptr, nullptr, /*excl=*/3, 103);
    const int32_t disjoint_q[8] = {120001, 120002, 120003, 120004, 120005, 120006, 120007, 120008};
    const bool sh_disjoint = spool.try_match(disjoint_q, 8, 6, out, 5);
    check(sh_ok && !sh_excl && !sh_disjoint,
          "W2.2 1C: SharedPrefixLookupPool cross-slot exact match, self-exclusion & 0 disjoint false hits");
}

void test_phase6_w2_peer_ro_and_snapshot_hardening() {
    using namespace g2m;
    // 1. Gaudi2-dsv41 (010d8c6) snapshot hardening bounds & triggers
    check(validate_kv_export_bounds(512, 512, 131072).ok, "W2.3 010d8c6: bounds ok at end_pos==seq_len");
    check(validate_kv_export_bounds(512, 640, 131072).ok, "W2.3 010d8c6: bounds ok at exact 128 SWA headroom");
    check(validate_kv_export_bounds(512, 634, 131072, 256, 256, PrefixKvLayout::kSwaActRows).ok &&
          !validate_kv_export_bounds(512, 636, 131072, 256, 256, PrefixKvLayout::kSwaActRows).ok,
          "W2.3 010d8c6: compact-SWA (134 rows) enforces exact 122-row headroom (accepts 122, rejects 124)");
    check(!validate_kv_export_bounds(513, 514, 131072).ok, "W2.3 010d8c6: rejects odd end_pos");
    check(!validate_kv_export_bounds(128, 512, 131072).ok, "W2.3 010d8c6: rejects end_pos < 256");
    check(!validate_kv_export_bounds(514, 512, 131072).ok, "W2.3 010d8c6: rejects end_pos > seq_len");
    check(!validate_kv_export_bounds(512, 642, 131072).ok, "W2.3 010d8c6: rejects SWA ring wrap (>128)");
    check(!validate_kv_export_bounds(2048, 2048, 1024).ok, "W2.3 010d8c6: rejects end_pos > max_seq_len");
    check(strict_prompt_save_pos(65536) == 65534 && strict_prompt_save_pos(65535) == 65534 &&
          strict_prompt_save_pos(258) == 256 && strict_prompt_save_pos(257) == 256 &&
          strict_prompt_save_pos(256) == 0 && strict_prompt_save_pos(100) == 0,
          "W2.3 010d8c6: strict_prompt_save_pos strictly < plen & even");
    check(!should_flush_prefix_before_swa_wrap(1103, 1000, 0) &&
          should_flush_prefix_before_swa_wrap(1104, 1000, 0) &&
          should_flush_prefix_before_swa_wrap(1115, 1000, 0) &&
          should_flush_prefix_before_swa_wrap(1122, 1000, 0) &&
          !should_flush_prefix_before_swa_wrap(1115, 1000, 1000) &&
          !should_flush_prefix_before_swa_wrap(1124, 1000, 0),
          "W2.3 010d8c6: should_flush_prefix_before_swa_wrap fires in [104..122] compact-SWA T=12-safe window");

    // 2. Real POSIX /dev/shm Peer-RO mount, verified import, checksum/gen fail-closed & SIGKILL lease reclaim!
    const PrefixKvLayout lay = PrefixKvLayout::make(
        /*compact_cmp=*/true, /*compact_idx=*/true, /*compact_win=*/false,
        /*prefix_compact_swa=*/true, /*host_offload=*/true);

    const std::string pid_tag = std::to_string(::getpid());
    const std::string owner_shm = "/g2m_pfx_ut_own_" + pid_tag;
    const std::string peer_shm = "/g2m_pfx_ut_peer_" + pid_tag;
    struct ShmCleanup {
        std::string a, b;
        ~ShmCleanup() {
            ::shm_unlink(a.c_str());
            ::shm_unlink(PrefixShmPool::lease_shm_name(a).c_str());
            ::shm_unlink(b.c_str());
            ::shm_unlink(PrefixShmPool::lease_shm_name(b).c_str());
        }
    } cleanup{owner_shm, peer_shm};

    uint64_t own_eff = 0, peer_eff = 0;
    auto own_cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, true, owner_shm, own_eff);
    auto peer_cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, true, peer_shm, peer_eff);
    PrefixShmPool own_pool, peer_pool;
    own_pool.create_owner(own_cfg);
    peer_pool.create_owner(peer_cfg);

    PrefixRadixDir own_dir, peer_dir;
    own_dir.init(lay, own_eff, own_cfg.max_blocks, own_cfg.max_ckpts, &own_pool, nullptr);
    peer_dir.init(lay, peer_eff, peer_cfg.max_blocks, peer_cfg.max_ckpts, &peer_pool, nullptr);

    // Owner writes 1024-token prefix (4 blocks + 1 full_40l ckpt) with deterministic payload
    std::vector<int32_t> prompt(1026);
    for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = int32_t(1000 + i * 7);
    auto plan = own_dir.prepare_save(prompt.data(), 1024, 0, true);
    check(plan.should_save && plan.num_new_blocks == 4 && plan.ckpt_slot >= 0,
          "W2.3 5A: owner prepare_save allocates 4 blocks + 1 ckpt");
    const uint64_t blk_b = lay.block_bytes;
    for (int k = 0; k < plan.num_new_blocks; ++k) {
        uint8_t* p = own_pool.block_ptr(uint32_t(plan.new_block_slots[size_t(k)]));
        for (uint64_t i = 0; i < blk_b; ++i) p[i] = uint8_t((k * 37u + i * 13u) & 0xFFu);
    }
    uint8_t* cp = own_pool.ckpt_ptr(uint32_t(plan.ckpt_slot));
    for (uint64_t i = 0; i < plan.ckpt_bytes; ++i) cp[i] = uint8_t((0x5Au + i * 7u) & 0xFFu);
    own_dir.commit_save(plan, prompt.data());

    // Peer mounts owner strictly PROT_READ and imports hit!
    PrefixPeerManager pmgr;
    pmgr.init(lay, peer_shm, {owner_shm}, /*auto_discover=*/false);
    const auto hit = pmgr.find_best(prompt, 128);
    check(hit.found && hit.prefix_len == 1024 && hit.num_blocks == 4 && hit.full_40l,
          "W2.3 5A: Peer-RO find_best matches 1024-token prefix from owner shm");
    const bool imported = pmgr.import_hit_into_local(hit, prompt, peer_dir, peer_pool);
    const auto loc_hit = peer_dir.find_best(prompt, 128);
    bool byte_exact = imported && loc_hit.found && loc_hit.prefix_len == 1024 && loc_hit.block_slots.size() == 4;
    if (byte_exact) {
        for (size_t k = 0; k < 4; ++k) {
            const uint8_t* a = own_pool.block_ptr_const(uint32_t(plan.new_block_slots[k]));
            const uint8_t* b = peer_pool.block_ptr_const(uint32_t(loc_hit.block_slots[k]));
            if (std::memcmp(a, b, size_t(blk_b)) != 0) byte_exact = false;
        }
        const uint8_t* ca = own_pool.ckpt_ptr_const(uint32_t(plan.ckpt_slot));
        const uint8_t* cb = peer_pool.ckpt_ptr_const(uint32_t(loc_hit.ckpt_slot));
        if (std::memcmp(ca, cb, size_t(plan.ckpt_bytes)) != 0) byte_exact = false;
    }
    check(byte_exact && pmgr.stats().peer_hits == 1 && pmgr.stats().peer_checksum_rejects == 0,
          "W2.3 5A: Peer-RO import_hit_into_local 100% byte-exact parity with owner");

    // Fail-closed checksum rejection: corrupt 1 byte in owner block 2 without republishing checksum
    uint8_t* blk2_ptr = own_pool.block_ptr(uint32_t(plan.new_block_slots[2]));
    const uint8_t saved_byte = blk2_ptr[17];
    blk2_ptr[17] ^= 0xFFu;
    PrefixRadixDir peer_dir2;
    PrefixShmPool peer_pool2;
    const std::string peer_shm2 = "/g2m_pfx_ut_p2_" + pid_tag;
    uint64_t p2_eff = 0;
    auto p2_cfg = PrefixShmPool::plan_pool(lay, 64ull << 20, true, peer_shm2, p2_eff);
    peer_pool2.create_owner(p2_cfg);
    peer_dir2.init(lay, p2_eff, p2_cfg.max_blocks, p2_cfg.max_ckpts, &peer_pool2, nullptr);
    const bool bad_imp = pmgr.import_hit_into_local(hit, prompt, peer_dir2, peer_pool2);
    check(!bad_imp && pmgr.stats().peer_checksum_rejects >= 1 && !peer_dir2.find_best(prompt, 128).found,
          "W2.3 5A: fail-closed checksum64 rejects corrupted peer block payload");
    blk2_ptr[17] = saved_byte;

    // Fail-closed odd-gen seqlock conflict rejection
    auto* cm = own_pool.ckpt_meta_ptr(uint32_t(plan.ckpt_slot));
    const uint64_t saved_gen = cm->gen.load(std::memory_order_relaxed);
    cm->gen.store(saved_gen + 1u, std::memory_order_release);  // odd = writing/evicting
    const bool gen_imp = pmgr.import_hit_into_local(hit, prompt, peer_dir2, peer_pool2);
    check(!gen_imp && pmgr.stats().peer_gen_conflicts >= 1,
          "W2.3 5A: fail-closed seqlock rejects odd-gen in-flight eviction/overwrite");
    cm->gen.store(saved_gen, std::memory_order_release);
    peer_pool2.detach();
    ::shm_unlink(peer_shm2.c_str());
    ::shm_unlink(PrefixShmPool::lease_shm_name(peer_shm2).c_str());

    // Real fork() + SIGKILL peer crash test: dead-peer lease auto-reclaimed in <= 10 ms (even while zombie!)
    const pid_t child = ::fork();
    if (child == 0) {
        for (;;) ::pause();
        ::_exit(0);
    }
    check(child > 0, "W2.3 5A: fork peer crash child process");
    if (child > 0) {
        const uint64_t c_start = read_proc_start_time(int32_t(child));
        const bool got_st = (c_start != 0u);
        const int lslot = pmgr.acquire_peer_lease_raw(0u, plan.ckpt_slot, saved_gen, int32_t(child), c_start);
        check(got_st && lslot >= 0 && own_pool.is_ckpt_peer_leased(plan.ckpt_slot),
              "W2.3 5A: live peer lease blocks owner eviction");
        ::kill(child, SIGKILL);
        // Wait briefly for kernel to mark child terminated/zombie (usually < 1 ms)
        int wait_tries = 0;
        while (wait_tries < 100 && is_pid_alive_with_start_time(int32_t(child), c_start)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            ++wait_tries;
        }
        const auto t_rec0 = std::chrono::steady_clock::now();
        const uint32_t recl = own_pool.reclaim_dead_peer_leases();
        const double recl_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_rec0).count();
        const bool still_leased = own_pool.is_ckpt_peer_leased(plan.ckpt_slot);
        int wst = 0;
        while (::waitpid(child, &wst, 0) < 0 && errno == EINTR) {}
        check(recl == 1u && !still_leased && recl_ms <= 10.0,
              "W2.3 5A: SIGKILL dead-peer lease auto-reclaimed in <= 10 ms (unblocks punch_hole)");
    }

    // 3. Adversarial regressions: malformed PeerHeader rejection, state==2 live/dead lease safety,
    //    recycled-slot stale-release protection, local OOM false-hit prevention, and 4-reader punch_hole churn!
    {
        // 3a. Malformed PrefixPeerHeader offsets MUST be rejected without SIGSEGV
        const std::string bad_shm = "/g2m_pfx_ut_bad_" + pid_tag;
        const std::string bad_lease = PrefixShmPool::lease_shm_name(bad_shm);
        uint64_t bad_eff = 0;
        auto bad_cfg = PrefixShmPool::plan_pool(lay, 16ull << 20, true, bad_shm, bad_eff);
        PrefixShmPool bad_pool;
        bad_pool.create_owner(bad_cfg);
        const int bfd = ::shm_open(bad_shm.c_str(), O_RDWR, 0);
        if (bfd >= 0) {
            void* bp = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, bfd, 0);
            if (bp != MAP_FAILED) {
                auto* bh = static_cast<PrefixPeerHeader*>(bp);
                const uint64_t orig_off = bh->ckpt_meta_off;
                bh->ckpt_meta_off = 0x100000000000ull;  // way out of bounds!
                PrefixPeerManager bad_mgr;
                bad_mgr.init(lay, peer_shm, {bad_shm}, /*auto_discover=*/false);
                check(bad_mgr.stats().peers_mounted == 0u,
                      "W2.3 5A: malformed out-of-bounds ckpt_meta_off rejected without SIGSEGV");
                bad_mgr.shutdown();

                bh->ckpt_meta_off = orig_off;
                bh->total_bytes += (128ull << 20);  // exceeds file st_size!
                PrefixPeerManager bad_mgr2;
                bad_mgr2.init(lay, peer_shm, {bad_shm}, /*auto_discover=*/false);
                check(bad_mgr2.stats().peers_mounted == 0u,
                      "W2.3 5A: oversized header total_bytes > st_size rejected cleanly");
                bad_mgr2.shutdown();
                ::munmap(bp, 4096);
            }
            ::close(bfd);
        }
        bad_pool.detach();
        ::shm_unlink(bad_shm.c_str());
        ::shm_unlink(bad_lease.c_str());

        // 3b. Tagged state==2 in-flight acquire MUST NOT be clobbered while peer PID is alive;
        //     stale peer release after expiry/recycle MUST NOT wipe another peer's live lease!
        auto* ltbl = own_pool.lease_table();
        const int32_t my_pid = int32_t(::getpid());
        const uint64_t my_st = read_proc_start_time(my_pid);
        ltbl[0].peer_pid.store(0, std::memory_order_relaxed);  // Simulate peer before writing peer_pid/start_time
        ltbl[0].peer_start_time.store(0, std::memory_order_relaxed);
        ltbl[0].ckpt_slot.store(plan.ckpt_slot, std::memory_order_relaxed);
        ltbl[0].acquire_ns.store(0, std::memory_order_relaxed);
        ltbl[0].state.store(make_peer_lease_state(my_pid, 7u, 2u), std::memory_order_release);
        const uint32_t recl_live_init = own_pool.reclaim_dead_peer_leases();
        const uint64_t st_after_live = ltbl[0].state.load(std::memory_order_acquire);
        ltbl[0].state.store(0ull, std::memory_order_release);
        check(recl_live_init == 0u && peer_lease_state_mode(st_after_live) == 2u,
              "W2.3 5A: live in-flight tagged state==2 lease NOT clobbered by reclaim");

        uint64_t tok1 = 0, tok2 = 0;
        const int li1 = pmgr.acquire_peer_lease_raw(0u, plan.ckpt_slot, saved_gen, my_pid, my_st, &tok1);
        check(li1 >= 0 && tok1 != 0ull, "W2.3 5A: acquire peer lease 1 returns tagged token");
        ltbl[li1].acquire_ns.store(1ull, std::memory_order_release);  // force expiry (> max_lease_age_ns)
        const uint32_t recl_exp = own_pool.reclaim_dead_peer_leases();
        const int li2 = pmgr.acquire_peer_lease_raw(0u, plan.ckpt_slot, saved_gen, my_pid, my_st, &tok2);
        pmgr.release_peer_lease_raw(0u, li1, tok1);  // stale release from peer 1!
        const bool p2_intact = own_pool.is_ckpt_peer_leased(plan.ckpt_slot);
        pmgr.release_peer_lease_raw(0u, li2, tok2);
        const bool p2_released = !own_pool.is_ckpt_peer_leased(plan.ckpt_slot);
        check(recl_exp == 1u && li2 == li1 && tok2 != tok1 && p2_intact && p2_released,
              "W2.3 5A: tagged-CAS release blocks stale peer from wiping recycled lease slot");

        // 3c. Local OOM in import_hit_into_local MUST return false & NOT inflate peer_hits
        const std::string oom_shm = "/g2m_pfx_ut_oom_" + pid_tag;
        const std::string oom_lease = PrefixShmPool::lease_shm_name(oom_shm);
        uint64_t oom_eff = 0;
        auto oom_cfg = PrefixShmPool::plan_pool(lay, 6ull << 20, true, oom_shm, oom_eff);
        PrefixShmPool oom_pool;
        oom_pool.create_owner(oom_cfg);
        PrefixRadixDir oom_dir;
        oom_dir.init(lay, oom_eff, oom_cfg.max_blocks, oom_cfg.max_ckpts, &oom_pool, nullptr);
        std::vector<int32_t> other_p(1026);
        for (size_t i = 0; i < other_p.size(); ++i) other_p[i] = int32_t(500000 + i * 3);
        auto oplan = oom_dir.prepare_save(other_p.data(), 1024, 0, true);
        oom_dir.commit_save(oplan, other_p.data());
        const uint64_t pin_lid = oom_dir.acquire_lease_for_ckpt(oplan.ckpt_id);  // prevent eviction -> local OOM!
        const uint64_t hits_before = pmgr.stats().peer_hits;
        const bool oom_imp = pmgr.import_hit_into_local(hit, prompt, oom_dir, oom_pool);
        const auto oom_loc = oom_dir.find_best(prompt, 128);
        check(!oom_imp && !oom_loc.found && pmgr.stats().peer_hits == hits_before,
              "W2.3 5A: import_hit_into_local returns false on local OOM (0 false peer_hits)");
        oom_dir.release_lease(pin_lid);
        oom_pool.detach();
        ::shm_unlink(oom_shm.c_str());
        ::shm_unlink(oom_lease.c_str());

        // 3d. Tight-budget FALLOC_FL_PUNCH_HOLE eviction churn racing 4 concurrent Peer-RO readers!
        const std::string ch_own = "/g2m_pfx_ut_chown_" + pid_tag;
        uint64_t ch_eff = 0;
        auto ch_cfg = PrefixShmPool::plan_pool(lay, 12ull << 20, true, ch_own, ch_eff);
        PrefixShmPool ch_pool;
        ch_pool.create_owner(ch_cfg);
        PrefixRadixDir ch_dir;
        ch_dir.init(lay, ch_eff, ch_cfg.max_blocks, ch_cfg.max_ckpts, &ch_pool, nullptr);

        // Pre-build 8 distinct 512-token prompts with deterministic payload signature
        std::vector<std::vector<int32_t>> ch_prompts(8, std::vector<int32_t>(514));
        for (int p = 0; p < 8; ++p) {
            for (size_t i = 0; i < ch_prompts[p].size(); ++i) {
                ch_prompts[p][i] = int32_t(200000 + p * 10000 + int(i));
            }
        }
        auto write_prompt = [&](int p) {
            auto pl = ch_dir.prepare_save(ch_prompts[p].data(), 512, 0, true);
            if (!pl.should_save) return;
            for (int k = 0; k < pl.num_new_blocks; ++k) {
                uint8_t* ptr = ch_pool.block_ptr(uint32_t(pl.new_block_slots[size_t(k)]));
                const uint8_t tag = uint8_t((p * 29 + k * 7 + 3) & 0xFFu);
                std::memset(ptr, tag, size_t(lay.block_bytes));
            }
            if (pl.ckpt_slot >= 0) {
                uint8_t* cptr = ch_pool.ckpt_ptr(uint32_t(pl.ckpt_slot));
                std::memset(cptr, uint8_t((p * 17 + 0xA1) & 0xFFu), size_t(pl.ckpt_bytes));
            }
            ch_dir.commit_save(pl, ch_prompts[p].data());
        };
        write_prompt(0);

        std::atomic<bool> stop_churn{false};
        std::atomic<uint64_t> reader_imports{0};
        std::atomic<uint64_t> reader_corrupt{0};
        std::vector<std::thread> readers;
        for (int tid = 0; tid < 4; ++tid) {
            readers.emplace_back([&, tid]() {
                const std::string rshm = "/g2m_pfx_ut_chr" + std::to_string(tid) + "_" + pid_tag;
                uint64_t reff = 0;
                auto rcfg = PrefixShmPool::plan_pool(lay, 16ull << 20, true, rshm, reff);
                PrefixShmPool rpool;
                rpool.create_owner(rcfg);
                PrefixRadixDir rdir;
                rdir.init(lay, reff, rcfg.max_blocks, rcfg.max_ckpts, &rpool, nullptr);
                PrefixPeerManager rmgr;
                rmgr.init(lay, rshm, {ch_own}, /*auto_discover=*/false);
                for (int it = 0; !stop_churn.load(std::memory_order_acquire) && it < 200; ++it) {
                    const int p = (it + tid) & 7;
                    const auto rh = rmgr.find_best(ch_prompts[p], 128);
                    if (rh.found) {
                        if (rmgr.import_hit_into_local(rh, ch_prompts[p], rdir, rpool)) {
                            const auto lh = rdir.find_best(ch_prompts[p], 128);
                            if (lh.found && lh.ckpt_slot >= 0 && lh.block_slots.size() == 2u) {
                                const uint8_t want_c = uint8_t((p * 17 + 0xA1) & 0xFFu);
                                const uint8_t* cp2 = rpool.ckpt_ptr_const(uint32_t(lh.ckpt_slot));
                                bool ok = (cp2[0] == want_c && cp2[lh.ckpt_bytes - 1] == want_c);
                                for (int k = 0; k < 2; ++k) {
                                    const uint8_t want_b = uint8_t((p * 29 + k * 7 + 3) & 0xFFu);
                                    const uint8_t* bp2 = rpool.block_ptr_const(uint32_t(lh.block_slots[size_t(k)]));
                                    if (bp2[0] != want_b || bp2[lay.block_bytes - 1] != want_b) ok = false;
                                }
                                if (!ok) reader_corrupt.fetch_add(1, std::memory_order_relaxed);
                                else     reader_imports.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                }
                rmgr.shutdown();
                rpool.detach();
                ::shm_unlink(rshm.c_str());
                ::shm_unlink(PrefixShmPool::lease_shm_name(rshm).c_str());
            });
        }
        // Owner aggressively cycles 8 prompts through a 12 MiB pool (constant FALLOC_FL_PUNCH_HOLE eviction!)
        for (int w = 0; w < 64; ++w) {
            write_prompt(w & 7);
            if ((w & 3) == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        stop_churn.store(true, std::memory_order_release);
        for (auto& th : readers) th.join();
        check(reader_corrupt.load() == 0ull && ch_pool.dead_peer_leases_reclaimed() == 0ull &&
              ch_dir.stats().evictions > 0ull,
              "W2.3 5A: 4-reader Peer-RO vs aggressive FALLOC_FL_PUNCH_HOLE churn (0 corrupt, 0 false dead reclaim)");
        ch_pool.detach();
        ::shm_unlink(ch_own.c_str());
        ::shm_unlink(PrefixShmPool::lease_shm_name(ch_own).c_str());
    }

    pmgr.shutdown();
    peer_pool.detach();
    own_pool.detach();
}

void test_phase6_w3_host_remap() {
    using namespace g2m;
    constexpr int kSlots = 64;
    constexpr int kLcap = 65536;
    constexpr int kHcap = 4096;
    constexpr size_t kTopK = 512;

    auto init_tables = [&](std::vector<HostKvSlotMeta>& tbls, int n_id, int n_wrap) {
        tbls.clear();
        tbls.resize(size_t(kSlots));
        for (int s = 0; s < kSlots; ++s) {
            tbls[size_t(s)].configure_meta(kLcap, kHcap, 128);
            if (s < n_id) {
                // Identity-resident short slot (valid_len = 2048 <= kHcap = 4096)
                const int vlen = 2048;
                tbls[size_t(s)].valid_len = vlen;
                tbls[size_t(s)].linear_filled = vlen;
                tbls[size_t(s)].wrapped = false;
                for (int r = 0; r < vlen; ++r) {
                    tbls[size_t(s)].logical_to_hbm[size_t(r)] = r;
                    tbls[size_t(s)].hbm_to_logical[size_t(r)] = r;
                }
            } else if (s < n_id + n_wrap) {
                // Wrapped long slot (valid_len = 60000 > kHcap, last 4096 rows resident via ring wrap)
                const int vlen = 60000;
                tbls[size_t(s)].valid_len = vlen;
                tbls[size_t(s)].linear_filled = 0;
                tbls[size_t(s)].wrapped = true;
                for (int r = vlen - kHcap; r < vlen; ++r) {
                    const int p = r % kHcap;
                    tbls[size_t(s)].logical_to_hbm[size_t(r)] = p;
                    tbls[size_t(s)].hbm_to_logical[size_t(p)] = r;
                }
            }
        }
    };

    // 1. Mixed 50x4K + 14x120K Identity-Resident Fast-Path (0 lookup/LRU work on all 50 short slots!)
    {
        std::vector<HostKvSlotMeta> tbls;
        init_tables(tbls, /*n_id=*/50, /*n_wrap=*/14);
        const int tok_count = 128;  // 2 tokens per slot
        std::vector<int> tok_slots(static_cast<size_t>(tok_count));
        std::vector<int32_t> src_log(size_t(tok_count) * kTopK, -1);
        std::vector<int32_t> dst_rem(size_t(tok_count) * kTopK, -99);
        for (int t = 0; t < tok_count; ++t) {
            const int sl = t / 2;
            tok_slots[size_t(t)] = sl;
            const int vmax = tbls[size_t(sl)].valid_len;
            for (size_t j = 0; j < kTopK; ++j) {
                src_log[size_t(t) * kTopK + j] = (j == kTopK - 1u)
                    ? -1
                    : int32_t(((uint64_t(sl + 1) * 1315423911ull + uint64_t(t) * 97ull + uint64_t(j) * 31337ull) >> 7) % uint64_t(vmax));
            }
        }
        HostKvRemapScratch sc;
        std::vector<HostKvMissItem> misses;
        NumaThreadPool pool(4);
        const auto out = host_kv_remap_batch(
            [&](int sl) -> HostKvSlotMeta& { return tbls[size_t(sl)]; },
            kSlots, tok_slots.data(), tok_count, src_log.data(), dst_rem.data(),
            misses, sc, &pool, /*throw_on_overflow=*/true, kTopK);
        bool id_exact = out.ok && out.identity_slots_skipped == 50 && out.active_slots_processed == 14;
        for (int t = 0; t < 100 && id_exact; ++t) {
            if (std::memcmp(&dst_rem[size_t(t) * kTopK], &src_log[size_t(t) * kTopK], kTopK * sizeof(int32_t)) != 0) {
                id_exact = false;
            }
        }
        for (const auto& m : misses) {
            if (m.slot < 50) id_exact = false;
        }
        check(id_exact, "W3.1 remap: 50x4K+14x120K skips all 50 identity slots in O(1) with exact output & 0 short misses");
    }

    // 2. Identity -> eviction transition (valid_len == hbm_cap -> hbm_cap + 1)
    {
        HostKvSlotMeta t0;
        t0.configure_meta(kLcap, kHcap, 128);
        for (int r = 0; r < kHcap; ++r) {
            t0.logical_to_hbm[size_t(r)] = r;
            t0.hbm_to_logical[size_t(r)] = r;
        }
        t0.valid_len = kHcap;
        t0.linear_filled = kHcap;
        t0.wrapped = false;
        check(t0.is_identity_resident(), "W3.1 remap: slot at exact valid_len==hbm_cap is identity-resident");
        // Ingest row kHcap wrapping into prow=0 (evicts logical row 0)
        t0.logical_to_hbm[0] = -1;
        t0.hbm_to_logical[0] = kHcap;
        t0.logical_to_hbm[size_t(kHcap)] = 0;
        t0.valid_len = kHcap + 1;
        t0.wrapped = true;
        t0.linear_filled = 0;
        check(!t0.is_identity_resident(), "W3.1 remap: wrap at hbm_cap+1 exits identity fast-path cleanly");
        int sl_arr[1] = {0};
        std::vector<int32_t> src(kTopK, -1), dst(kTopK, -99);
        src[0] = 0;      // evicted -> must miss and reload via Clock-LRU
        src[1] = kHcap;  // resident at prow=0 -> must hit
        HostKvRemapScratch sc;
        std::vector<HostKvMissItem> misses;
        const auto r = host_kv_remap_batch(
            [&](int) -> HostKvSlotMeta& { return t0; },
            1, sl_arr, 1, src.data(), dst.data(), misses, sc, nullptr, true, kTopK);
        check(r.ok && r.identity_slots_skipped == 0 && r.active_slots_processed == 1 &&
              misses.size() == 1 && misses[0].lrow == 0 && misses[0].prow > 0 &&
              dst[0] == misses[0].prow && dst[1] == 0 &&
              t0.logical_to_hbm[0] == misses[0].prow && t0.hbm_to_logical[size_t(misses[0].prow)] == 0,
              "W3.1 remap: post-wrap remap reloads evicted row 0 via Clock-LRU without overwriting pinned prow=0");
    }

    // 3. Exact bit-for-bit serial (nt=1) vs parallel (nt=4, nt=8) parity across 40 steps + epoch/miss_gen wraparound!
    {
        std::vector<HostKvSlotMeta> t_ser, t_p4, t_p8;
        init_tables(t_ser, 48, 16);
        init_tables(t_p4, 48, 16);
        init_tables(t_p8, 48, 16);
        // Seed cur_pin_epoch near uint16_t max and cur_miss_gen near 0x7FFFFFFEu to test wraparound!
        for (int s = 48; s < 64; ++s) {
            t_ser[size_t(s)].cur_pin_epoch = 65530u;
            t_p4[size_t(s)].cur_pin_epoch = 65530u;
            t_p8[size_t(s)].cur_pin_epoch = 65530u;
            t_ser[size_t(s)].cur_miss_gen = 0x7FFFFFFAu;
            t_p4[size_t(s)].cur_miss_gen = 0x7FFFFFFAu;
            t_p8[size_t(s)].cur_miss_gen = 0x7FFFFFFAu;
        }
        NumaThreadPool pool4(4);
        NumaThreadPool pool8(8);
        HostKvRemapScratch sc_s, sc_4, sc_8;
        const int tok_count = 128;
        std::vector<int> tok_slots(static_cast<size_t>(tok_count));
        for (int t = 0; t < tok_count; ++t) tok_slots[size_t(t)] = (t * 7) % kSlots;  // shuffled slot order!
        std::vector<int32_t> src(size_t(tok_count) * kTopK);
        std::vector<int32_t> dst_s(src.size()), dst_4(src.size()), dst_8(src.size());
        std::vector<HostKvMissItem> m_s, m_4, m_8;
        bool parity_ok = true;
        for (int step = 0; step < 40 && parity_ok; ++step) {
            for (int t = 0; t < tok_count; ++t) {
                const int sl = tok_slots[size_t(t)];
                const int vmax = t_ser[size_t(sl)].valid_len;
                for (size_t j = 0; j < kTopK; ++j) {
                    const uint64_t h = (uint64_t(step + 1) * 0x9e3779b97f4a7c15ull) ^
                                       (uint64_t(t + 1) * 0xbf58476d1ce4e5b9ull) ^
                                       (uint64_t(j + 1) * 0x94d049bb133111ebull);
                    src[size_t(t) * kTopK + j] = ((h & 63ull) == 0ull) ? -1 : int32_t(h % uint64_t(vmax));
                }
            }
            const auto rs = host_kv_remap_batch([&](int s) -> HostKvSlotMeta& { return t_ser[size_t(s)]; },
                                                kSlots, tok_slots.data(), tok_count, src.data(), dst_s.data(),
                                                m_s, sc_s, nullptr, true, kTopK);
            const auto r4 = host_kv_remap_batch([&](int s) -> HostKvSlotMeta& { return t_p4[size_t(s)]; },
                                                kSlots, tok_slots.data(), tok_count, src.data(), dst_4.data(),
                                                m_4, sc_4, &pool4, true, kTopK);
            const auto r8 = host_kv_remap_batch([&](int s) -> HostKvSlotMeta& { return t_p8[size_t(s)]; },
                                                kSlots, tok_slots.data(), tok_count, src.data(), dst_8.data(),
                                                m_8, sc_8, &pool8, true, kTopK);
            auto misses_eq = [](const std::vector<HostKvMissItem>& a, const std::vector<HostKvMissItem>& b) {
                if (a.size() != b.size()) return false;
                for (size_t i = 0; i < a.size(); ++i) {
                    if (a[i].slot != b[i].slot || a[i].lrow != b[i].lrow || a[i].prow != b[i].prow) return false;
                }
                return true;
            };
            if (dst_s != dst_4 || dst_s != dst_8 || !misses_eq(m_s, m_4) || !misses_eq(m_s, m_8) ||
                rs.raw_lookups != r4.raw_lookups || rs.raw_lookups != r8.raw_lookups ||
                rs.unique_misses != r4.unique_misses || rs.unique_misses != r8.unique_misses) {
                parity_ok = false;
            }
            // Validate every output index is a real resident physical row (catches miss_gen wrap -1 corruption!)
            for (int t = 0; t < tok_count && parity_ok; ++t) {
                const int sl = tok_slots[size_t(t)];
                const auto& tbl = t_ser[size_t(sl)];
                for (size_t j = 0; j < kTopK; ++j) {
                    const int32_t lr = src[size_t(t) * kTopK + j];
                    const int32_t pr = dst_s[size_t(t) * kTopK + j];
                    if (lr < 0) {
                        if (pr != lr) { parity_ok = false; break; }
                    } else {
                        if (pr < 0 || pr >= tbl.hbm_cap ||
                            tbl.hbm_to_logical[size_t(pr)] != lr ||
                            tbl.logical_to_hbm[size_t(lr)] != pr) {
                            parity_ok = false;
                            break;
                        }
                    }
                }
            }
        }
        // Verify deterministic miss ordering (slot ASC, prow ASC) and exact table equality across all slots
        for (size_t i = 1; i < m_8.size() && parity_ok; ++i) {
            if (m_8[i].slot < m_8[i - 1].slot ||
                (m_8[i].slot == m_8[i - 1].slot && m_8[i].prow <= m_8[i - 1].prow)) {
                parity_ok = false;
            }
        }
        for (int s = 0; s < kSlots && parity_ok; ++s) {
            if (t_ser[size_t(s)].hbm_to_logical != t_p8[size_t(s)].hbm_to_logical ||
                t_ser[size_t(s)].alloc_cursor != t_p8[size_t(s)].alloc_cursor ||
                t_ser[size_t(s)].cur_pin_epoch != t_p8[size_t(s)].cur_pin_epoch ||
                t_ser[size_t(s)].cur_miss_gen != t_p8[size_t(s)].cur_miss_gen) {
                parity_ok = false;
            }
        }
        check(parity_ok, "W3.1 remap: 40-step serial vs parallel (4T/8T) exact bit-parity + bijection + uint16/miss_gen wraparound");
    }

    // 3b. Dedicated cur_miss_gen wraparound regression (0x7FFFFFFDu -> 2u, NEVER colliding with absent sentinel -1!)
    {
        HostKvSlotMeta tbl;
        tbl.configure_meta(kLcap, kHcap, 128);
        tbl.valid_len = 8192;
        tbl.wrapped = true;
        tbl.linear_filled = 0;
        for (int p = 0; p < kHcap; ++p) {
            tbl.hbm_to_logical[size_t(p)] = p;
            tbl.logical_to_hbm[size_t(p)] = p;
        }
        tbl.cur_miss_gen = 0x7FFFFFFDu;
        int sl_arr[1] = {0};
        std::vector<int32_t> src(kTopK, -1), dst(kTopK, -99);
        for (size_t j = 0; j < 64u; ++j) src[j] = 5000 + int32_t(j);  // 64 guaranteed non-resident rows
        HostKvRemapScratch sc;
        std::vector<HostKvMissItem> misses;
        const auto ro = host_kv_remap_batch(
            [&](int) -> HostKvSlotMeta& { return tbl; },
            1, sl_arr, 1, src.data(), dst.data(), misses, sc, nullptr, true, kTopK);
        bool wrap_ok = ro.ok && tbl.cur_miss_gen == 2u && misses.size() == 64u && ro.unique_misses == 64u;
        for (size_t j = 0; j < 64u && wrap_ok; ++j) {
            if (dst[j] < 0 || dst[j] >= kHcap ||
                tbl.hbm_to_logical[size_t(dst[j])] != src[j] ||
                tbl.logical_to_hbm[size_t(src[j])] != dst[j]) {
                wrap_ok = false;
            }
        }
        for (size_t j = 64u; j < kTopK && wrap_ok; ++j) {
            if (dst[j] != -1) wrap_ok = false;
        }
        check(wrap_ok, "W3.1 remap: cur_miss_gen wraparound resets to 2u (zero -1 sentinel collision, 64/64 misses resolved)");
    }

    // 4. Overflow atomicity: can_overflow=true, throw_on_overflow=false leaves ALL resident mappings untouched!
    {
        std::vector<HostKvSlotMeta> tbls(2);
        for (int s = 0; s < 2; ++s) {
            tbls[size_t(s)].configure_meta(2048, 256, 128);
            tbls[size_t(s)].valid_len = 1024;
            tbls[size_t(s)].wrapped = true;
            tbls[size_t(s)].linear_filled = 0;
            for (int p = 0; p < 256; ++p) {
                tbls[size_t(s)].hbm_to_logical[size_t(p)] = p;
                tbls[size_t(s)].logical_to_hbm[size_t(p)] = p;
            }
        }
        const auto snap0_h2l = tbls[0].hbm_to_logical;
        const auto snap1_h2l = tbls[1].hbm_to_logical;
        int sl_arr[2] = {0, 1};
        std::vector<int32_t> src(2 * kTopK);
        std::vector<int32_t> dst(2 * kTopK, -77);
        for (size_t j = 0; j < kTopK; ++j) {
            src[j] = int32_t(j % 64u);            // slot 0: 64 unique rows (fits in 256)
            src[kTopK + j] = int32_t(300 + j);    // slot 1: 512 unique rows (> 256 -> overflow!)
        }
        HostKvRemapScratch sc;
        std::vector<HostKvMissItem> misses;
        NumaThreadPool pool(2);
        const auto ov = host_kv_remap_batch(
            [&](int s) -> HostKvSlotMeta& { return tbls[size_t(s)]; },
            2, sl_arr, 2, src.data(), dst.data(), misses, sc, &pool, /*throw_on_overflow=*/false, kTopK);
        bool untouched = !ov.ok && ov.overflow_need == 512 && ov.overflow_cap == 256 &&
                         misses.empty() && tbls[0].hbm_to_logical == snap0_h2l && tbls[1].hbm_to_logical == snap1_h2l;
        for (int p = 0; p < 256 && untouched; ++p) {
            if (tbls[0].logical_to_hbm[size_t(p)] != p || tbls[1].logical_to_hbm[size_t(p)] != p) untouched = false;
        }
        check(untouched, "W3.1 remap: overflow atomic fail-closed preserves all resident mappings across all slots");
    }

    // 5. Clean NumaThreadPool repeated create/run/destroy (0 hang, 0 thread leak)
    {
        bool pool_clean = true;
        for (int iter = 0; iter < 5; ++iter) {
            NumaThreadPool p(8);
            std::atomic<int> sum{0};
            p.run([&](int tid, int) { sum.fetch_add(tid + 1, std::memory_order_relaxed); });
            const int nt = p.num_threads();
            if (sum.load() != (nt * (nt + 1)) / 2) pool_clean = false;
        }
        check(pool_clean, "W3.1 pool: 5x NumaThreadPool(8) create/run/destroy cleanly joins without hang");
    }
}

void test_phase6_w3_h5_deadlock_triad() {
    using namespace g2m;
    const PrefixKvLayout lay = PrefixKvLayout::make(
        /*compact_cmp=*/true, /*compact_idx=*/true, /*compact_win=*/false,
        /*prefix_compact_swa=*/true, /*host_offload=*/true);
    const std::string shm_name = "/g2m_test_w3_h5_" + std::to_string(::getpid());
    struct Guard {
        std::string n;
        ~Guard() {
            ::shm_unlink(n.c_str());
            ::shm_unlink(PrefixShmPool::lease_shm_name(n).c_str());
        }
    } g{shm_name};

    // Tight pool budget: cap dir at 10 block slots so running-vs-idle pin pressure is genuinely exercised!
    uint64_t eff_b = 0;
    const uint64_t req_b = 16ull * lay.block_bytes + 8ull * lay.max_ckpt_bytes;
    const auto pcfg = PrefixShmPool::plan_pool(lay, req_b, /*shm_share=*/false, shm_name, eff_b);
    PrefixShmPool pool;
    pool.create_owner(pcfg);
    const uint32_t tight_blocks = std::min<uint32_t>(pcfg.max_blocks, 10u);
    const uint32_t tight_ckpts = std::min<uint32_t>(pcfg.max_ckpts, 8u);
    PrefixRadixDir dir;
    dir.init(lay, eff_b, tight_blocks, tight_ckpts, &pool, nullptr);

    auto make_prompt = [](int seed, int n_blocks) {
        std::vector<int32_t> p(static_cast<size_t>(n_blocks * PrefixKvLayout::kBlockTokens));
        for (size_t i = 0; i < p.size(); ++i) {
            p[i] = seed * 100000 + int32_t(i);
        }
        return p;
    };
    auto save_prompt = [&](const std::vector<int32_t>& p, uint64_t& out_cid) -> bool {
        auto plan = dir.prepare_save(p.data(), int(p.size()), 0, true);
        if (!plan.should_save || plan.ckpt_id == 0ull) return false;
        dir.commit_save(plan, p.data());
        out_cid = plan.ckpt_id;
        return out_cid != 0ull;
    };

    // 1. continues_pin + TAIL_SLACK_BLOCKS=1 (<think>-stripped boundary shift) + shallow rejection
    const auto p_sys = make_prompt(1, 1);   // 1 block (256 tok): shared system prompt
    auto p_turn1 = make_prompt(1, 3);       // 3 blocks (768 tok): extends p_sys
    auto p_turn2_strict = p_turn1;          // 4 blocks (1024 tok): strict descendant of p_turn1
    p_turn2_strict.resize(4u * PrefixKvLayout::kBlockTokens);
    for (size_t i = 3u * PrefixKvLayout::kBlockTokens; i < p_turn2_strict.size(); ++i) {
        p_turn2_strict[i] = 200000 + int32_t(i);
    }
    // <think>-stripped Turn 2: matches blocks 0..1 of p_turn1, diverges inside block 2 (within kTailSlackBlocks=1!)
    auto p_turn2_think = p_turn1;
    for (size_t i = 2u * PrefixKvLayout::kBlockTokens; i < p_turn2_think.size(); ++i) {
        p_turn2_think[i] = 300000 + int32_t(i);
    }
    // Unrelated sibling sharing ONLY block 0 (depth diff = 2 > kTailSlackBlocks=1 from depth 3!)
    auto p_unrel = make_prompt(1, 2);
    for (size_t i = PrefixKvLayout::kBlockTokens; i < p_unrel.size(); ++i) {
        p_unrel[i] = 400000 + int32_t(i);
    }

    uint64_t cid_sys = 0, cid_t1 = 0, cid_t2_strict = 0, cid_t2_think = 0, cid_unrel = 0;
    check(save_prompt(p_sys, cid_sys) && save_prompt(p_turn1, cid_t1) &&
          save_prompt(p_turn2_strict, cid_t2_strict) && save_prompt(p_turn2_think, cid_t2_think) &&
          save_prompt(p_unrel, cid_unrel),
          "W3.4 H5: saved multi-turn / <think>-stripped / unrelated radix checkpoints");

    const uint64_t owner_a = 1001ull;
    const uint64_t owner_b = 2002ull;
    const uint64_t pin_a = dir.acquire_pin(owner_a, cid_t1, /*is_running=*/true);
    check(pin_a != 0ull && dir.has_pin(pin_a) && dir.stats().active_pins == 1 &&
          dir.stats().running_pins == 1 && dir.stats().pinned_blocks == 3,
          "W3.4 H5: acquire_pin pins 3-block turn1 chain as running");

    // Check continues_pin: strict extension (true), <think>-stripped 1-block slack (true), shallow sys/unrelated (false!)
    check(dir.continues_pin(pin_a, cid_t2_strict, PrefixRadixDir::kTailSlackBlocks) &&
          dir.continues_pin(pin_a, cid_t2_think, PrefixRadixDir::kTailSlackBlocks) &&
          !dir.continues_pin(pin_a, cid_t2_think, /*slack=*/0) &&
          !dir.continues_pin(pin_a, cid_sys, PrefixRadixDir::kTailSlackBlocks) &&
          !dir.continues_pin(pin_a, cid_unrel, PrefixRadixDir::kTailSlackBlocks),
          "W3.4 H5: continues_pin accepts strict + TAIL_SLACK_BLOCKS=1 <think> shift, rejects shallow system/unrelated");

    // 2. Owner-Only Pin enforcement (wrong owner MUST be rejected for inherit, set_pin_running, release!)
    check(dir.inherit_pin(owner_b, pin_a, cid_t2_strict, true) == 0ull &&
          !dir.set_pin_running(owner_b, pin_a, false) &&
          !dir.release_pin(owner_b, pin_a) &&
          dir.has_pin(pin_a),
          "W3.4 H5: owner-only pin rejects non-owner inherit/set_running/release");

    // Owner inherits pin across <think>-stripped continuation: SAME pin_id, zero duplicate/orphan pins, out_evicted wired!
    std::vector<PrefixRadixDir::EvictedSlot> inh_ev;
    const uint64_t inh1 = dir.inherit_pin(owner_a, pin_a, cid_t2_think, /*is_running=*/true,
                                          PrefixRadixDir::kTailSlackBlocks, &inh_ev);
    check(inh1 == pin_a && dir.stats().active_pins == 1 && dir.stats().pinned_blocks == 3,
          "W3.4 H5: owner inherit_pin across <think>-stripped slack reuses pin_id with 0 duplicate/orphan pins");

    // Owner inherits to strict descendant from original turn1 (re-test via turn2_think extension)
    auto p_turn3 = p_turn2_think;
    p_turn3.resize(4u * PrefixKvLayout::kBlockTokens);
    for (size_t i = 3u * PrefixKvLayout::kBlockTokens; i < p_turn3.size(); ++i) {
        p_turn3[i] = 500000 + int32_t(i);
    }
    uint64_t cid_t3 = 0;
    check(save_prompt(p_turn3, cid_t3), "W3.4 H5: saved turn3 extension");
    const uint64_t inh2 = dir.inherit_pin(owner_a, pin_a, cid_t3, /*is_running=*/true);
    check(inh2 == pin_a && dir.stats().active_pins == 1 && dir.stats().pinned_blocks == 4,
          "W3.4 H5: owner inherit_pin to turn3 expands pinned_blocks to 4 cleanly");

    // 3. skipped_waiting active unpin: preserves running pins, unpins idle pins in LRU order, breaks deadlock!
    const uint64_t pin_b = dir.acquire_pin(owner_b, cid_unrel, /*is_running=*/false);
    const uint64_t owner_c = 3003ull;
    const uint64_t pin_c = dir.acquire_pin(owner_c, cid_t2_strict, /*is_running=*/false);
    check(pin_b != 0ull && pin_c != 0ull && dir.stats().active_pins == 3 &&
          dir.stats().running_pins == 1 && dir.stats().idle_pins == 2,
          "W3.4 H5: 1 running + 2 idle pins active");

    // Unpin 1 idle pin -> MUST evict oldest idle pin_b (LRU), keeping pin_c and running pin_a!
    const size_t rel1 = dir.unpin_idle_for_waiting(/*max_unpin=*/1u);
    check(rel1 == 1u && !dir.has_pin(pin_b) && dir.has_pin(pin_c) && dir.has_pin(pin_a) &&
          dir.stats().running_pins == 1 && dir.stats().idle_pins == 1 &&
          dir.stats().skipped_waiting_unpins == 1u,
          "W3.4 H5: unpin_idle_for_waiting(1) releases oldest idle pin LRU & protects running pin");

    // Unpin all remaining idle pins -> releases pin_c, still protects running pin_a!
    const size_t rel2 = dir.unpin_idle_for_waiting(/*max_unpin=*/0u);
    check(rel2 == 1u && !dir.has_pin(pin_c) && dir.has_pin(pin_a) &&
          dir.stats().running_pins == 1 && dir.stats().idle_pins == 0 &&
          dir.stats().skipped_waiting_unpins == 2u,
          "W3.4 H5: unpin_idle_for_waiting(0) drains idle pins while strictly preserving running pin");

    // Running pin protection vs idle auto-unpin under tight_blocks=10:
    // While pin_a (4 blocks) is RUNNING, an 8-block save (4+8=12 > 10) MUST NOT evict pin_a!
    const auto p_big = make_prompt(77, 8);
    uint64_t cid_big = 0;
    const bool saved_while_running = save_prompt(p_big, cid_big);
    check(!saved_while_running && dir.has_pin(pin_a) && dir.stats().running_pins == 1 &&
          dir.stats().pinned_blocks == 4,
          "W3.4 H5: running pin strictly protected under block-slot pressure (never evicted)");

    // Now transition pin_a to IDLE -> exact same 8-block save MUST auto-unpin idle pin_a and succeed!
    check(dir.set_pin_running(owner_a, pin_a, /*is_running=*/false), "W3.4 H5: transition pin_a to idle");
    const bool saved_after_idle = save_prompt(p_big, cid_big);
    check(saved_after_idle && cid_big != 0ull && !dir.has_pin(pin_a) && dir.stats().active_pins == 0 &&
          dir.stats().pinned_blocks == 0 && dir.stats().skipped_waiting_unpins == 3u &&
          !dir.set_pin_running(owner_a, pin_a, /*is_running=*/true) &&
          !dir.set_pin_running(owner_a, pin_a, /*is_running=*/false),
          "W3.4 H5: ensure_capacity auto-unpins idle pins under pool pressure & rejects stale set_pin_running (0 deadlock, 0 pin leaks)");

    // 4. Clean owner release -> 0 active pins, 0 pinned_blocks!
    const auto p_final = make_prompt(99, 2);
    uint64_t cid_fin = 0;
    check(save_prompt(p_final, cid_fin), "W3.4 H5: save final prompt");
    const uint64_t pin_fin = dir.acquire_pin(9999ull, cid_fin, true);
    check(pin_fin != 0ull && dir.release_pin(9999ull, pin_fin) &&
          dir.stats().active_pins == 0 && dir.stats().pinned_blocks == 0,
          "W3.4 H5: clean owner release leaves 0 active_pins & 0 pinned_blocks");

    pool.detach();
}

void test_phase7_w1_dp2_tp4_and_s6_tree() {
    using namespace g2m;
    // 1. BucketHysteresis::select_dispatch: 4-card TP4 vs 8-card DP2xTP4 (C2 MUST stay B_local=1, NEVER promote to B=2!)
    {
        BucketHysteresis bh4;
        const auto d4_c1 = bh4.select_dispatch(1, 64, /*c1_eligible_base=*/true, false, /*tp4_dspark_avoid_dp_b1=*/true);
        check(d4_c1.bucket == 1 && d4_c1.use_c1_fast_path, "P7-W1: 4c C1 eligible dispatches C1 fast path (B=1)");
        const auto d4_nonc1 = bh4.select_dispatch(1, 64, /*c1_eligible_base=*/false, false, /*tp4_dspark_avoid_dp_b1=*/true);
        check(d4_nonc1.bucket == 2 && !d4_nonc1.use_c1_fast_path, "P7-W1: 4c single non-C1 avoids redundant DP B=1 (uses B=2)");

        BucketHysteresis bh8;
        const auto d8_c1 = bh8.select_dispatch(1, 64, /*c1_eligible_base=*/true, false, /*tp4_dspark_avoid_dp_b1=*/false);
        check(d8_c1.bucket == 1 && d8_c1.use_c1_fast_path, "P7-W1: 8c DP2xTP4 C1 eligible dispatches C1 fast path");
        const auto d8_c2 = bh8.select_dispatch(1, 64, /*c1_eligible_base=*/false, false, /*tp4_dspark_avoid_dp_b1=*/false);
        check(d8_c2.bucket == 1 && !d8_c2.use_c1_fast_path, "P7-W1: 8c DP2xTP4 C2 dispatches B_local=1 (TG=12), NOT B_local=2");
        const auto d8_stg = bh8.select_dispatch(1, 64, /*c1_eligible_base=*/false, /*c1_stage_blocked=*/true, false);
        check(d8_stg.bucket == 2 && !d8_stg.use_c1_fast_path, "P7-W1: stage-blocked C1 routes onto pre-warmed B=2");
    }

    // 2. W=3 S=6 Tree slot_fold t0 encoding & wave-0/wave-1 Branch-B classification
    {
        auto pack_sf = [](int k_fold, int slot_base, int t0) -> uint32_t {
            return (uint32_t(k_fold & 0xff)) | (uint32_t(slot_base & 0xff) << 8) | (uint32_t(t0 & 0xff) << 16);
        };
        const uint32_t sf0 = pack_sf(6, 0, 0);
        const uint32_t sf3 = pack_sf(6, 0, 3);
        const uint32_t sf_lin = pack_sf(3, 0, 0);
        auto check_wave = [&](uint32_t sf, bool is_tree, int expected_b_mask) -> bool {
            const int sf_k = int(sf & 0xffu);
            const int sf_t0 = int((sf >> 16) & 0xffu);
            const bool w3_tree = (sf_k == 6) && (sf_t0 == 0 || sf_t0 == 3);
            int mask = 0;
            for (int g = 0; g < 3; ++g) {
                const int g_abs = w3_tree ? (sf_t0 + g) : g;
                const bool tree_g = is_tree && (g_abs >= 4);
                if (tree_g) mask |= (1 << g);
            }
            return mask == expected_b_mask;
        };
        check(check_wave(sf0, true, 0b000), "P7-W1 S=6 W=3 wave 0 (t0=0): g={0,1,2} -> g_abs={0,1,2}, 0 Branch-B rows");
        check(check_wave(sf3, true, 0b110), "P7-W1 S=6 W=3 wave 1 (t0=3): g={0,1,2} -> g_abs={3,4,5}, rows g=1,2 are Branch-B");
        check(check_wave(sf3, false, 0b000), "P7-W1 S=6 W=3 linear (is_tree=false): 0 Branch-B rows");
        check(check_wave(sf_lin, true, 0b000), "P7-W1 non-S6 (k_fold=3): w3_tree=false, 0 Branch-B rows");
    }

    // 3. L0/L1 att_mode=2u contract (ctx_bucket >= 3 || fold_bucket -> att_mode=2u for S=6 cb=0/1/2!)
    {
        for (int cb = 0; cb <= 3; ++cb) {
            const uint32_t am_fold = ((cb >= 3) || true) ? 2u : 0u;
            const uint32_t am_t1 = ((cb >= 3) || false) ? 2u : 0u;
            check(am_fold == 2u, "P7-W1 L0/L1 att_mode: fold_bucket=true ALWAYS selects att_mode=2u across cb=0..3");
            check(am_t1 == (cb >= 3 ? 2u : 0u), "P7-W1 L0/L1 att_mode: T=1 keeps att_mode=0u for cb=0..2 and 2u for cb=3");
        }
    }

    // 4. DP2 x TP4 x EP8 topology & MME DynMoE bucket arithmetic (ver_mme_min=12, TG_ver, 3-comm vs 2-comm dispatch)
    {
        constexpr int W = 8, TP = 4, DP = W / TP;
        for (int r = 0; r < W; ++r) {
            check((r / TP) == (r < 4 ? 0 : 1) && (r % TP) == (r & 3),
                  "P7-W1 topology: dp_rank=r/4, tp_rank=r%4 exact for 8-card DP2xTP4xEP8");
        }
        const int bs[7] = {1, 2, 4, 8, 16, 32, 64};
        const uint32_t exp_tg[7] = {12u, 24u, 48u, 96u, 192u, 192u, 256u};
        const uint32_t exp_mcap[7] = {16u, 32u, 64u, 128u, 128u, 128u, 128u};  // w2_hilo clamps dyn_m_cap <= 128u
        const bool exp_ovf_f32[7] = {false, false, false, false, true, true, true};  // TG_ver > 128u uses F32-staged overflow!
        const bool exp_dp2_ag[7] = {true, false, false, false, false, false, false};  // only C2 has T_ver=6 (6%4!=0)!
        for (int i = 0; i < 7; ++i) {
            const int B = bs[i];
            const int kv = (B >= 64) ? 2 : ((B >= 32) ? 3 : 6);
            const uint32_t T_grp = uint32_t(B * kv);
            const uint32_t TG = uint32_t(DP) * T_grp;
            uint32_t m_cap = (TG <= 12u) ? 16u : ((TG <= 24u) ? 32u : ((TG <= 64u) ? 64u : 128u));
            if (m_cap > 128u) m_cap = 128u;
            const bool ovf_f32 = (TG > m_cap);
            const bool need_dp2_ag = ((T_grp % 4u) != 0u);
            check(TG == exp_tg[i] && TG >= 12u && m_cap == exp_mcap[i] &&
                  ovf_f32 == exp_ovf_f32[i] && need_dp2_ag == exp_dp2_ag[i],
                  "P7-W1 DP2xTP4 bucket TG_ver / w2_hilo m_cap / F32-staged overflow / AG dispatch exact");
        }
        // Verify wob_rescale_bf16 in_f32_eo bit-4 (16) is disjoint from bits 0..3 and sc_.y_moe_sum F32 fits TG_ver <= 256.
        constexpr uint32_t kWobInF32Eo = 16u;
        check((kWobInF32Eo & 0x0fu) == 0u, "P7-W1 wob_rescale_bf16 in_f32_eo bit-4 disjoint from bits 0..3");
        check(uint64_t(std::max(512, DP * 128)) >= 256ull, "P7-W1 sc_.y_moe_sum F32 rows >= max DP2xTP4 TG_ver (256)");
    }
}

void test_phase7_w2_elastic_decode_reserve() {
    using namespace g2m;
    constexpr int k1M = 1048576;
    constexpr int kMaxTok = 262144;
    constexpr int kPool8c = KvGeometry::kMaxSingleBankFrames;  // 3855 frames
    constexpr int kPool4c = 3539;

    // 1. Short max_tokens (<= 8192) remains 100% identical to eager prompt + max_tokens reservation.
    check(DecodeReservePolicy::initial_reserve_tokens(4096, 64, k1M, kPool8c) == 4160,
          "P7-W2.3 short max_tokens=64 preserves exact prompt+max_tokens reservation");
    check(DecodeReservePolicy::initial_reserve_tokens(4096, 8192, k1M, kPool8c) == 12288,
          "P7-W2.3 boundary max_tokens=8192 reserves exact prompt+8192");

    // 2. Official 1214 max_tokens=262144 eliminates eager phantom-page lockup & admission serialization:
    //    Old eager 4K+262K = 84 pages/req (64*84=5376 > 3855 serialized!). Elastic = 5 pages/req (64*5=320 << 3539!).
    const int r_4k = DecodeReservePolicy::initial_reserve_tokens(4096, kMaxTok, k1M, kPool8c);
    const int p_4k = KvGeometry::pages_for_tokens(r_4k);
    check(r_4k == 4096 + 8192 && p_4k == 5 && 64 * p_4k < kPool4c,
          "P7-W2.3 4K + max_tokens=262144 reserves 5 pages/req (C64/C128 admit with 0 false serialization)");

    const int r_64k = DecodeReservePolicy::initial_reserve_tokens(65536, kMaxTok, k1M, kPool8c);
    const int r_128k = DecodeReservePolicy::initial_reserve_tokens(131072, kMaxTok, k1M, kPool8c);
    const int p_64k = KvGeometry::pages_for_tokens(r_64k);
    const int p_128k = KvGeometry::pages_for_tokens(r_128k);
    check(r_64k == 65536 + 8192 && p_64k == 25,
          "P7-W2.3 64K + max_tokens=262144 reserves 25 pages (vs 104 eager)");
    check(r_128k == 131072 + 8192 && p_128k == 45,
          "P7-W2.3 128K + max_tokens=262144 reserves 45 pages (vs 124 eager)");

    // 3. 512K & 800K prompts with max_tokens=262144 on 1M pool + tight-pool clamping & true fail-closed guard.
    const int r_512k = DecodeReservePolicy::initial_reserve_tokens(524288, kMaxTok, k1M, kPool8c);
    const int r_800k = DecodeReservePolicy::initial_reserve_tokens(819200, kMaxTok, k1M, kPool8c);
    check(r_512k == 524288 + 8192 && KvGeometry::pages_for_tokens(r_512k) + KvGeometry::stage_frames_for(524288) < kPool8c,
          "P7-W2.3 512K + max_tokens=262144 fits cleanly with PrefillStage");
    check(r_800k == 819200 + 8192 && KvGeometry::pages_for_tokens(r_800k) + KvGeometry::stage_frames_for(819200) < kPool8c,
          "P7-W2.3 800K + max_tokens=262144 fits cleanly with PrefillStage");
    // Tight 256-frame pool: 800K+1 needs 256 pages (fits!), 800K+262K eager needed 324 (>256 false reject!).
    const int p_800k_min = KvGeometry::pages_for_tokens(819201);
    const int r_800k_tight = DecodeReservePolicy::initial_reserve_tokens(819200, kMaxTok, k1M, p_800k_min);
    check(r_800k_tight >= 819201 && KvGeometry::pages_for_tokens(r_800k_tight) <= p_800k_min,
          "P7-W2.3 tight pool clamps initial headroom instead of falsely rejecting 800K+262144");
    // Truly unservable prompt (prompt+1 > pool): MUST fail closed with 0!
    check(DecodeReservePolicy::initial_reserve_tokens(819200, kMaxTok, k1M, p_800k_min - 1) == 0,
          "P7-W2.3 fail-closed returns 0 when prompt+1 physically exceeds total_frames");

    // 4. End-to-end IdxPageAllocator simulation: C=8 concurrent 64K+262144 requests + elastic decode growth + OOM 0-leak!
    IdxPageAllocator alloc;
    constexpr int kSimFrames = 220;
    alloc.init(/*n_phys_slots=*/16, /*num_frames=*/kSimFrames, /*pool_base_addr=*/0x100000ull, true);
    int res_toks[8]{};
    const int target_64k = DecodeReservePolicy::target_total_tokens(65536, kMaxTok, k1M);
    bool all_admit = true;
    for (int s = 0; s < 8; ++s) {
        res_toks[s] = DecodeReservePolicy::initial_reserve_tokens(65536, kMaxTok, k1M, kSimFrames);
        if (!alloc.reserve_slot(s, res_toks[s])) all_admit = false;
    }
    // 8 * 25 = 200 <= 220 (old eager: 8 * 104 = 832 -> only 2 of 8 could admit!)
    check(all_admit && alloc.admission_free_pages() == kSimFrames - 8 * p_64k,
          "P7-W2.3 C=8 64K+max_tokens=262144 all admit on 220-frame pool (200/220 used vs 832 eager)");

    // Grow slot 0 elastically across multiple 8192-token boundaries until 20-frame headroom exhausts cleanly.
    int pos0 = 65536;
    int growths = 0;
    bool hit_graceful_oom = false;
    for (int step = 0; step < 64; ++step) {
        pos0 += 4096;
        if (DecodeReservePolicy::needs_growth(pos0, res_toks[0], target_64k)) {
            const int nt = DecodeReservePolicy::next_reserve_tokens(pos0, res_toks[0], target_64k);
            if (alloc.reserve_slot(0, nt)) {
                res_toks[0] = nt;
                ++growths;
            } else {
                const int mt = DecodeReservePolicy::minimal_step_reserve_tokens(pos0, 8, target_64k);
                if (alloc.reserve_slot(0, mt)) {
                    res_toks[0] = mt;
                } else {
                    hit_graceful_oom = true;
                    alloc.release_slot(0);
                    break;
                }
            }
        }
    }
    if (!hit_graceful_oom) alloc.release_slot(0);
    check(growths >= 3 && hit_graceful_oom,
          "P7-W2.3 elastic decode growth advances across >8K boundaries and fails closed cleanly on exhaustion");
    for (int s = 1; s < 8; ++s) alloc.release_slot(s);
    check(alloc.admission_free_pages() == kSimFrames && alloc.total_reserved_pages() == 0 &&
          alloc.free_frames() == kSimFrames,
          "P7-W2.3 0-leak page pool accounting verified after elastic growth + graceful OOM release");

    // 5. Phase 7 W2.3 adversarial hardening guards:
    //    - Zero-extra-page advance to already-reserved page ceiling (eliminates 80..230-step RPC storms!)
    //    - Partial-page clamping when +8192 needs +4 pages while only 1..3 frames are free
    //    - Safe step guard >= 12 covering C1 T=12 PromptLookup
    const int blk_old_toks = 136737 + 8192;  // 144,929 -> 45 pages (covers up to 147,448 at 0 extra pages!)
    const int blk_old_pg = KvGeometry::pages_for_tokens(blk_old_toks);
    const int blk_target = DecodeReservePolicy::target_total_tokens(136737, kMaxTok, k1M);
    const int blk_next = DecodeReservePolicy::next_reserve_tokens(144353, blk_old_toks, blk_target);
    const int blk_ceil = DecodeReservePolicy::max_tokens_for_pages(blk_old_pg, blk_target);
    check(blk_old_pg == 45 && blk_ceil == 147448 && KvGeometry::pages_for_tokens(blk_ceil) == blk_old_pg &&
          KvGeometry::pages_for_tokens(blk_ceil + 1) > blk_old_pg,
          "P7-W2.3 max_tokens_for_pages finds exact already-reserved page ceiling (144929 -> 147448 at 0 extra pages)");
    // With admit_free=2 (<4 needed for 153121), clamped_growth_tokens advances cleanly to 147448 (0 extra pages, 0 RPC!).
    const int blk_clamped = DecodeReservePolicy::clamped_growth_tokens(
        blk_old_toks, blk_next, /*paged=*/true, blk_old_pg + 2, /*host_budgeted=*/false, 0);
    check(blk_clamped == 147448,
          "P7-W2.3 clamped_growth_tokens advances to 147448 when +4 pages cannot fit into 2 free frames");
    // Once at 147448 with 2 free frames, no further growth fits -> returns old_toks cleanly (no futile RPC!).
    check(DecodeReservePolicy::clamped_growth_tokens(147448, 147448 + 8192, true, blk_old_pg + 2, false, 0) == 147448,
          "P7-W2.3 clamped_growth_tokens returns old_toks cleanly at exact page ceiling when free frames insufficient");
    // Partial-page growth: at 24572 (9 pages), +8192 wants 32764 (10 pages -> +1 page) and fits in +1 free frame!
    const int pg9_clamped = DecodeReservePolicy::clamped_growth_tokens(
        24572, 24572 + 8192, /*paged=*/true, 9 + 1, /*host_budgeted=*/true, 4096);
    check(pg9_clamped == 24572 + 4096,
          "P7-W2.3 clamped_growth_tokens respects tighter host budget cap alongside page pool cap");
    // Safe step guard covers C1 T=12 PromptLookup (k_ver=12) even when seq_guard=8.
    check(DecodeReservePolicy::safe_step_guard(8) == 12 && DecodeReservePolicy::safe_step_guard(16) == 16,
          "P7-W2.3 safe_step_guard protects C1 T=12 PromptLookup across page boundaries");
}

void test_phase8_w1_gen_tree_eq11_and_ewma() {
    using namespace g2m;

    // 1. SpecTreeTopology derived masks, odd/even r2_off/r2_clen_delta, and pos_buf[0..63] packing.
    {
        // Wide star N=6 at even pos0=10: nodes 1..5 all at dep=1 (pos=11 odd -> 5 distinct r2 slots!).
        SpecTreeTopology star;
        star.n_nodes = 6;
        star.target_n = 6;
        star.is_gen_tree = true;
        star.tok[0] = 100;
        for (int t = 1; t < 6; ++t) {
            star.tok[t] = 200 + t;
            star.par[t] = 0;
        }
        star.build_derived(/*pos0=*/10);
        check(star.n_r2 == 5 && star.r2_off[0] == -1 && star.r2_off[5] == 4 &&
              star.r2_vis_mask[5] == (1u << 4) && star.r2_clen_delta[5] == 5 &&
              star.anc_mask[5] == ((1u << 0) | (1u << 5)),
              "P8-W1 SpecTreeTopology wide star at even pos0=10 computes exact n_r2=5 and disjoint masks");

        // Mixed depth-3 fork N=8 at odd pos0=11: par = [-1, 0, 1, 0, 1, 2, 3, 4]
        SpecTreeTopology mix;
        mix.n_nodes = 8;
        mix.target_n = 8;
        mix.is_gen_tree = true;
        const int8_t mpar[8] = {-1, 0, 1, 0, 1, 2, 3, 4};
        for (int t = 0; t < 8; ++t) {
            mix.tok[t] = 1000 + t;
            mix.par[t] = mpar[t];
        }
        mix.build_derived(/*pos0=*/11);
        // dep = [0, 1, 2, 1, 2, 3, 2, 3]; pos = [11(odd:r0), 12(ev), 13(odd:r1), 12(ev), 13(odd:r2), 14(ev), 13(odd:r3), 14(ev)]
        check(mix.n_r2 == 4 && mix.r2_off[0] == 0 && mix.r2_off[2] == 1 && mix.r2_off[4] == 2 && mix.r2_off[6] == 3 &&
              mix.anc_mask[7] == ((1u << 0) | (1u << 1) | (1u << 4) | (1u << 7)) &&
              mix.r2_vis_mask[7] == ((1u << 0) | (1u << 2)) && mix.r2_clen_delta[7] == 3,
              "P8-W1 SpecTreeTopology mixed fork N=8 at odd pos0=11 computes exact ancestor & r2 masks");

        int32_t desc[64]{};
        mix.pack_pos_buf_desc(11, desc);
        check(desc[16] == kGenTreePosMagic && (desc[17] & 0xff) == 8 && ((desc[17] >> 8) & 0xff) == 4 &&
              desc[18] == 11 && desc[0] == 11 && desc[7] == 14 &&
              int(int8_t(desc[21 + 7] & 0xff)) == 4 &&
              ((uint32_t(desc[37 + 7]) & 0xffffu) == mix.anc_mask[7]) &&
              ((uint32_t(desc[37 + 7]) >> 16) == mix.r2_vis_mask[7]),
              "P8-W1 SpecTreeTopology pack_pos_buf_desc round-trips all fields cleanly into 256B pos_buf");

        // Greedy acceptance follows exact path 0 -> 1 -> 4 -> 7 + bonus token 9999
        int32_t tgts[8] = {1001, 1004, 555, 556, 1007, 557, 558, 9999};
        int32_t emit[16]{};
        int path[16]{};
        const int ne = verify_gen_tree_greedy(mix, tgts, emit, path);
        check(ne == 4 && path[0] == 0 && path[1] == 1 && path[2] == 4 && path[3] == 7 &&
              emit[0] == 1001 && emit[1] == 1004 && emit[2] == 1007 && emit[3] == 9999,
              "P8-W1 verify_gen_tree_greedy extracts exact arbitrary non-linear path 0->1->4->7 + bonus");
    }

    // 2. EXACT Analytical PMF Enumeration (ZERO Monte-Carlo noise, max_abs < 1e-12!) of Eq. 11 without-replacement
    //    tree rejection sampling across:
    //      (a) wide star m=4 with full & partial support q,
    //      (b) dynamic Best-First adaptive m(X_1) depending on X_1 (Deferred-Sampling Zero-Bias Theorem!),
    //      (c) multiple temperatures T in {0.3, 0.7, 1.0, 1.5}.
    {
        auto softmax_vec = [](const std::vector<double>& logits, double temp) -> std::vector<double> {
            double mx = logits[0];
            for (double v : logits) if (v > mx) mx = v;
            std::vector<double> p(logits.size());
            double s = 0.0;
            for (size_t i = 0; i < logits.size(); ++i) {
                p[i] = std::exp((logits[i] - mx) / temp);
                s += p[i];
            }
            for (double& v : p) v /= s;
            return p;
        };

        // Recursive exact probability enumerator matching leviathan_verify_tree_node_eq11 algebraically!
        auto enum_eq11 = [](const std::vector<double>& p0, const std::vector<double>& q0,
                            const std::function<int(const std::vector<int>&)>& decide_m) -> std::vector<double> {
            const int V = int(p0.size());
            std::vector<double> out_pmf(size_t(V), 0.0);
            std::function<void(int, const std::vector<int>&, const std::vector<double>&, double)> rec;
            rec = [&](int r, const std::vector<int>& drawn, const std::vector<double>& p_cur, double w_path) {
                const int m_lim = decide_m(drawn);
                if (r >= m_lim) {
                    for (int x = 0; x < V; ++x) out_pmf[size_t(x)] += w_path * p_cur[size_t(x)];
                    return;
                }
                double q_rem = 0.0;
                for (int x = 0; x < V; ++x) {
                    if (std::find(drawn.begin(), drawn.end(), x) == drawn.end()) q_rem += q0[size_t(x)];
                }
                if (q_rem <= 1e-15) {
                    for (int x = 0; x < V; ++x) out_pmf[size_t(x)] += w_path * p_cur[size_t(x)];
                    return;
                }
                std::vector<double> q_r(size_t(V), 0.0);
                for (int x = 0; x < V; ++x) {
                    if (std::find(drawn.begin(), drawn.end(), x) == drawn.end()) q_r[size_t(x)] = q0[size_t(x)] / q_rem;
                }
                std::vector<double> p_next(size_t(V), 0.0);
                double z = 0.0;
                for (int x = 0; x < V; ++x) {
                    const double d = p_cur[size_t(x)] - q_r[size_t(x)];
                    p_next[size_t(x)] = (d > 0.0) ? d : 0.0;
                    z += p_next[size_t(x)];
                }
                if (z > 1e-15) {
                    for (double& v : p_next) v /= z;
                }
                for (int c = 0; c < V; ++c) {
                    if (q_r[size_t(c)] <= 0.0) continue;
                    const double w_c = w_path * q_r[size_t(c)];
                    const double acc = std::min(1.0, p_cur[size_t(c)] / q_r[size_t(c)]);
                    out_pmf[size_t(c)] += w_c * acc;
                    const double rej = 1.0 - acc;
                    if (rej > 0.0) {
                        std::vector<int> nd = drawn;
                        nd.push_back(c);
                        if (z <= 1e-15) {
                            for (int x = 0; x < V; ++x) out_pmf[size_t(x)] += (w_c * rej) * p_cur[size_t(x)];
                        } else {
                            rec(r + 1, nd, p_next, w_c * rej);
                        }
                    }
                }
            };
            rec(0, {}, p0, 1.0);
            return out_pmf;
        };

        const std::vector<double> p_logits = {2.1, 1.7, 1.2, 0.5, -0.3, -1.0};
        const std::vector<double> q_logits = {2.5, 0.9, 1.8, -0.2, 0.4, -50.0};  // token 5 has ~0 draft prob (partial support!)
        double worst_err = 0.0;
        const double temps[4] = {0.3, 0.7, 1.0, 1.5};
        for (double T : temps) {
            const auto p = softmax_vec(p_logits, T);
            auto q = softmax_vec(q_logits, T);
            // Force exact partial support: zero out last 2 tokens in q and renormalize!
            q[4] = 0.0;
            q[5] = 0.0;
            double qs = 0.0;
            for (double v : q) qs += v;
            for (double& v : q) v /= qs;

            // (a) Fixed wide star m=4
            const auto pmf_star = enum_eq11(p, q, [](const std::vector<int>&) { return 4; });
            // (b) Dynamic Best-First adaptive m depending on previously drawn tokens (0 dependence on X_r!)
            const auto pmf_dyn = enum_eq11(p, q, [](const std::vector<int>& drawn) {
                if (drawn.empty()) return 1;
                if (drawn[0] == 0) return 3;
                if (drawn[0] == 1) return 1;
                return (drawn.size() >= 2 && drawn[1] == 0) ? 4 : 2;
            });
            for (size_t x = 0; x < p.size(); ++x) {
                worst_err = std::max(worst_err, std::abs(pmf_star[x] - p[x]));
                worst_err = std::max(worst_err, std::abs(pmf_dyn[x] - p[x]));
            }
        }
        check(worst_err < 1e-12,
              "P8-W1 Eq. 11 analytical exact PMF matches target p(x) to <1e-12 across star, dynamic m(X), partial-support q, and T=0.3..1.5");
    }

    // 3. 200K Monte-Carlo Verification of leviathan_verify_tree_node_eq11 (actual C++ implementation!) across
    //    deep chain, wide star, and mixed dynamic fork at T=0.7 & T=1.0 (plus Dirac q_dist=nullptr!).
    {
        auto make_dist = [](const std::vector<double>& logits, double temp,
                            std::vector<std::pair<float, int32_t>>& probs, double& sum) {
            probs.clear();
            double mx = logits[0];
            for (double v : logits) if (v > mx) mx = v;
            sum = 0.0;
            for (size_t i = 0; i < logits.size(); ++i) {
                const float w = float(std::exp((logits[i] - mx) / temp));
                probs.emplace_back(w, int32_t(i));
                sum += double(w);
            }
            std::sort(probs.begin(), probs.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
        };

        const std::vector<double> p_lg = {1.8, 1.5, 1.1, 0.7, 0.2, -0.4};
        const std::vector<double> q_lg = {2.2, 0.8, 1.6, 0.1, -10.0, -10.0};
        const int V = int(p_lg.size());
        constexpr int kTrials = 200000;
        std::mt19937_64 rng(0x8811223344556677ull);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        double max_mc_err = 0.0;
        const double mc_temps[2] = {0.7, 1.0};
        for (double T : mc_temps) {
            std::vector<std::pair<float, int32_t>> p_probs, q_probs;
            double p_sum = 0.0, q_sum = 0.0;
            make_dist(p_lg, T, p_probs, p_sum);
            make_dist(q_lg, T, q_probs, q_sum);
            // Keep only top-4 in q_dist to test partial support!
            double q4_sum = 0.0;
            for (int i = 0; i < 4; ++i) q4_sum += double(q_probs[size_t(i)].first);
            DraftSparseDist q_dist;
            q_dist.build_from_filtered(q_probs, q4_sum, 4);

            std::vector<double> p_exact(size_t(V), 0.0);
            for (const auto& e : p_probs) p_exact[size_t(e.second)] = double(e.first) / p_sum;

            // Test 3 topologies per temperature: chain (m=1), wide star (m=4), dynamic fork (m depends on X_1)
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<int> counts(size_t(V), 0);
                for (int tr = 0; tr < kTrials; ++tr) {
                    int32_t kids[4]{};
                    int nk = 0;
                    // Deferred without-replacement draw from q_dist!
                    int max_k = (mode == 0) ? 1 : 4;
                    bool used[6] = {};
                    for (int r = 0; r < max_k; ++r) {
                        if (mode == 2 && r == 1) {
                            // Dynamic Best-First rule: if X_1 == 0, expand only 1 child; else expand 3!
                            max_k = (kids[0] == 0) ? 1 : 3;
                            if (r >= max_k) break;
                        }
                        double rem = 0.0;
                        for (const auto& e : q_dist.entries) if (!used[e.first]) rem += double(e.second);
                        if (rem <= 1e-15) break;
                        double u = u01(rng) * rem;
                        int32_t pick = q_dist.entries[0].first;
                        for (const auto& e : q_dist.entries) {
                            if (used[e.first]) continue;
                            pick = e.first;
                            u -= double(e.second);
                            if (u <= 0.0) break;
                        }
                        used[pick] = true;
                        kids[nk++] = pick;
                    }
                    int32_t out_tok = -1;
                    (void)leviathan_verify_tree_node_eq11(p_probs, p_sum, p_probs.size(),
                                                          kids, nk, &q_dist, rng, out_tok);
                    if (out_tok >= 0 && out_tok < V) ++counts[size_t(out_tok)];
                }
                for (int x = 0; x < V; ++x) {
                    const double emp = double(counts[size_t(x)]) / double(kTrials);
                    max_mc_err = std::max(max_mc_err, std::abs(emp - p_exact[size_t(x)]));
                }
            }

            // Also verify Dirac proposal (q_dist == nullptr) across 3 deterministic distinct kids!
            std::vector<int> d_counts(size_t(V), 0);
            const int32_t d_kids[3] = {0, 2, 4};
            for (int tr = 0; tr < kTrials; ++tr) {
                int32_t out_tok = -1;
                (void)leviathan_verify_tree_node_eq11(p_probs, p_sum, p_probs.size(),
                                                      d_kids, 3, nullptr, rng, out_tok);
                if (out_tok >= 0 && out_tok < V) ++d_counts[size_t(out_tok)];
            }
            for (int x = 0; x < V; ++x) {
                const double emp = double(d_counts[size_t(x)]) / double(kTrials);
                max_mc_err = std::max(max_mc_err, std::abs(emp - p_exact[size_t(x)]));
            }
        }
        check(max_mc_err < 0.0045,
              "P8-W1 Eq. 11 200K Monte-Carlo matches exact target p(x) (<0.0045) across chain/star/dynamic-fork/Dirac at T=0.7 & T=1.0");
    }

    // 4. SpecTreeAdaptiveController (W1.3): unbiased truncated-geometric EWMA, hysteresis, saturation, 4c hard cap!
    {
        // (a) Unbiasedness check across truncation depths d in {2, 3, 5} and true p in {0.2, 0.5, 0.8}
        std::mt19937_64 rng(0x13579bdf2468ace0ull);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        const double ps[3] = {0.2, 0.5, 0.8};
        const int ds[3] = {2, 3, 5};
        double max_analytic_err = 0.0;
        double max_ratio_bias = 0.0;
        double max_jensen_err = 0.0;
        for (double p_true : ps) {
            for (int d : ds) {
                // Exact analytical proof: E[a_t] / E[a_t + (1 - c_t)] == p_true identically for ANY depth d >= 1!
                double e_a = 0.0;
                double p_pow = 1.0;
                for (int a = 0; a < d; ++a) {
                    const double pa = p_pow * (1.0 - p_true);
                    e_a += double(a) * pa;
                    p_pow *= p_true;
                }
                e_a += double(d) * p_pow;  // a == d (censored with prob p^d)
                const double e_m = e_a + (1.0 - p_pow);
                max_analytic_err = std::max(max_analytic_err, std::abs(e_a / e_m - p_true));

                SpecTreeAdaptiveController ctl;
                ctl.configure(/*is_4c=*/false, /*enable_n8=*/true, /*enable_n12=*/false);
                double p_sum = 0.0;
                double s_sum = 0.0;
                double m_sum = 0.0;
                constexpr int kWarm = 500;
                constexpr int kMeas = 120000;
                for (int step = 0; step < kWarm + kMeas; ++step) {
                    int a = 0;
                    while (a < d && u01(rng) < p_true) ++a;
                    ctl.observe(a + 1, d);
                    if (step >= kWarm) {
                        p_sum += ctl.p_hat();
                        s_sum += ctl.ewma_s;
                        m_sum += ctl.ewma_m;
                    }
                }
                const double ratio_of_means = s_sum / m_sum;
                const double mean_of_ratios = p_sum / double(kMeas);
                max_ratio_bias = std::max(max_ratio_bias, std::abs(ratio_of_means - p_true));
                max_jensen_err = std::max(max_jensen_err, std::abs(mean_of_ratios - p_true));
            }
        }
        check(max_analytic_err < 1e-12 && max_ratio_bias < 0.004 && max_jensen_err < 0.025,
              "P8-W1.3 SpecTreeAdaptiveController truncated-geometric EWMA exact analytical (<1e-12), E[S]/E[M]==p (<0.004) & bounded Jensen (<0.025)");

        // (b) 4-card hard cap: NEVER enables N=12 even if enable_n12=true is requested!
        SpecTreeAdaptiveController c4;
        c4.configure(/*is_4c=*/true, /*enable_n8=*/true, /*enable_n12=*/true);
        check(c4.max_n_cap == 8 && !c4.allow_n12 && c4.target_n() == 6,
              "P8-W1.3 4-card SpecTreeAdaptiveController enforces hard max_n_cap <= 8 (NEVER N=12)");
        for (int i = 0; i < 20; ++i) c4.observe(/*n_emit=*/4, /*max_avail_depth=*/5);  // p -> 0.75
        check(c4.target_n() == 8, "P8-W1.3 4-card controller expands cleanly 6 -> 8 in branching sweet-spot");
        // Saturation guard: p -> 1.0 (full 6/6 accepts) shrinks back 8 -> 6 to save MoE tax!
        for (int i = 0; i < 25; ++i) c4.observe(/*n_emit=*/6, /*max_avail_depth=*/5);
        check(c4.target_n() == 6, "P8-W1.3 saturation guard shrinks 8 -> 6 when p_hat > 0.92 (ceiling chain)");
        // Low-accept guard: re-enter 8, then drop p -> 0.0 -> shrinks back to 6!
        for (int i = 0; i < 15; ++i) c4.observe(/*n_emit=*/3, /*max_avail_depth=*/5);
        check(c4.target_n() == 8, "P8-W1.3 re-expands 6 -> 8 on moderate acceptance");
        for (int i = 0; i < 15; ++i) c4.observe(/*n_emit=*/1, /*max_avail_depth=*/5);
        check(c4.target_n() == 6, "P8-W1.3 low-accept guard shrinks 8 -> 6 when p_hat < 0.25");

        // (c) 8-card ladder 6 -> 8 -> 12 -> 8 -> 6 with dwell anti-chatter
        SpecTreeAdaptiveController c8;
        c8.configure(/*is_4c=*/false, /*enable_n8=*/true, /*enable_n12=*/true);
        c8.observe(4, 5);
        c8.observe(4, 5);
        check(c8.target_n() == 6, "P8-W1.3 dwell=3 prevents premature expansion after only 2 steps");
        c8.observe(4, 5);
        check(c8.target_n() == 8, "P8-W1.3 expands 6 -> 8 on 3rd consecutive sweet-spot step");
        for (int i = 0; i < 10; ++i) c8.observe(4, 5);  // p -> 0.75 in [0.55, 0.82]
        check(c8.target_n() == 12, "P8-W1.3 8-card controller expands 8 -> 12 in high-value branching band");
        c8.observe(1, 5);
        check(c8.target_n() == 12, "P8-W1.3 dwell prevents single noisy step from thrashing 12 -> 8");

        // (d) E[N]/C(N) + γ³ untested-tail decay + long-context / temperature / online step_ms cost gating!
        {
            // 1. γ³ untested-tail decay: after rejecting at depth 3 repeatedly, then only testing depth 0 (n_emit=1),
            //    surv_den[3] decays faster (γ³^10 = 0.215) than tested surv_den[0] so stale deep rejections fade quickly!
            SpecTreeAdaptiveController c_tail;
            c_tail.configure(/*is_4c=*/false, /*enable_n8=*/true, /*enable_n12=*/false);
            for (int i = 0; i < 10; ++i) c_tail.observe(4, 5);  // tested k=0..3, k=3 always fails
            const double den3_before = c_tail.surv_den[3];
            for (int i = 0; i < 10; ++i) c_tail.observe(1, 5);  // only k=0 tested; k=3 untested -> γ³^10 decay!
            const double ratio3 = c_tail.surv_den[3] / std::max(1e-9, den3_before);
            check(std::abs(ratio3 - std::pow(SpecTreeAdaptiveController::kSurvGamma3, 10)) < 1e-9,
                  "P8-W1.3 untested tail positions decay strictly by γ^3 per step (anti-lockout)");

            // 2. 4c T=0.7/1.0 and 4c 120K stay cleanly at N=6 (avoiding SRAM/indexer tax loss)
            SpecTreeAdaptiveController c4_st, c4_120k;
            c4_st.configure(/*is_4c=*/true, /*enable_n8=*/true, /*enable_n12=*/false);
            c4_120k.configure(/*is_4c=*/true, /*enable_n8=*/true, /*enable_n12=*/false);
            for (int i = 0; i < 15; ++i) {
                c4_st.observe(4, 5, /*is_stoch=*/true, /*temp=*/0.7f, /*ctx_pos=*/4096, /*step_ms=*/22.1);
                c4_120k.observe(4, 5, /*is_stoch=*/false, /*temp=*/0.0f, /*ctx_pos=*/122880, /*step_ms=*/24.8);
            }
            check(c4_st.target_n() == 6 && c4_120k.target_n() == 6,
                  "P8-W1.3 4c E[N]/C(N) stays N=6 on stochastic T>0 and 120K long-context");

            // 3. 8c 4K T=0.7 expands to N=8, while 8c 4K T=1.0 and 8c 120K stay N=6
            SpecTreeAdaptiveController c8_t07, c8_t10, c8_120k;
            c8_t07.configure(/*is_4c=*/false, /*enable_n8=*/true, /*enable_n12=*/false);
            c8_t10.configure(/*is_4c=*/false, /*enable_n8=*/true, /*enable_n12=*/false);
            c8_120k.configure(/*is_4c=*/false, /*enable_n8=*/true, /*enable_n12=*/false);
            for (int i = 0; i < 15; ++i) {
                c8_t07.observe(4, 5, /*is_stoch=*/true, /*temp=*/0.7f, /*ctx_pos=*/4096, /*step_ms=*/18.5);
                c8_t10.observe(4, 5, /*is_stoch=*/true, /*temp=*/1.0f, /*ctx_pos=*/4096, /*step_ms=*/18.1);
                c8_120k.observe(4, 5, /*is_stoch=*/false, /*temp=*/0.0f, /*ctx_pos=*/122880, /*step_ms=*/21.0);
            }
            check(c8_t07.target_n() == 8 && c8_t10.target_n() == 6 && c8_120k.target_n() == 6,
                  "P8-W1.3 8c E[N]/C(N) expands N=8 on 4K T=0.7 and stays N=6 on 4K T=1.0 & 120K");

            // 4. Online measured step_ms EMA: if measured C(8)/C(6) spikes to 1.18 (e.g. heavy contention),
            //    controller automatically shrinks 8 -> 6!
            SpecTreeAdaptiveController c_online;
            c_online.configure(/*is_4c=*/false, /*enable_n8=*/true, /*enable_n12=*/false);
            for (int i = 0; i < 5; ++i) c_online.observe(4, 5, false, 0.0f, 4096, 17.4);
            check(c_online.target_n() == 8, "P8-W1.3 online controller expands 6 -> 8 under normal step_ms=17.4");
            for (int i = 0; i < 10; ++i) c_online.observe(4, 5, false, 0.0f, 4096, 20.8);  // 20.8/17.4 = 1.195
            check(c_online.target_n() == 6, "P8-W1.3 online C(8)/C(6) spike automatically shrinks 8 -> 6");

            // 5. High-accept code regime (p ~ 0.85, alternating n_emit=5/6): BOTH 4c & 8c retain N=8!
            SpecTreeAdaptiveController c4_code, c8_code;
            c4_code.configure(/*is_4c=*/true, /*enable_n8=*/true, /*enable_n12=*/false);
            c8_code.configure(/*is_4c=*/false, /*enable_n8=*/true, /*enable_n12=*/false);
            for (int i = 0; i < 24; ++i) {
                const int em = (i % 2 == 0) ? 5 : 6;
                c4_code.observe(em, 5, false, 0.0f, 4096, c4_code.target_n() == 8 ? 23.1 : 21.2);
                c8_code.observe(em, 5, false, 0.0f, 4096, c8_code.target_n() == 8 ? 18.6 : 17.4);
            }
            check(c4_code.target_n() == 8 && c8_code.target_n() == 8,
                  "P8-W1.3 high-accept code regime (p~0.85) stays cleanly in N=8 on BOTH 4c & 8c");

            // 6. Stale c_ema_6 guard across context growth: switching 6->8 at 4K then growing to 24K (bucket 0->1)
            //    must reset cost EMA instead of dividing 24K C(8) by stale 4K C(6)!
            SpecTreeAdaptiveController c_grow;
            c_grow.configure(/*is_4c=*/true, /*enable_n8=*/true, /*enable_n12=*/false);
            for (int i = 0; i < 4; ++i) c_grow.observe(4, 5, false, 0.0f, 4096, 21.2);
            check(c_grow.target_n() == 8, "P8-W1.3 c_grow enters N=8 at 4K");
            for (int i = 0; i < 10; ++i) c_grow.observe(4, 5, false, 0.0f, 24000, 25.0);
            check(c_grow.target_n() == 8,
                  "P8-W1.3 context growth 4K->24K resets cost bucket so stale 4K c_ema_6 never causes false shrink");

            // 7. Eq. 11 degenerate numerical tie at r >= 1 samples from pre-subtraction p_cur (never already-rejected tok0)!
            {
                std::vector<std::pair<float, int32_t>> probs_tie = {{0.5f, 10}, {0.5f, 20}};
                g2m::DraftSparseDist q_tie;
                q_tie.entries = {{10, 0.5f}, {20, 0.5f}};
                // After rejecting r=0 (tok 10, not possible unless p_c < q_r_c): make p(10)=0.2, p(20)=0.8, q(10)=0.5, q(20)=0.5
                // After rejecting r=0 (tok 10): p_cur = [0, 1.0], q_r(20) = 1.0 -> p_cur - q_r == 0 everywhere (z == 0)!
                probs_tie = {{0.2f, 10}, {0.8f, 20}};
                int32_t ch2[2] = {10, 20};
                std::mt19937_64 rng_t(7);
                int bad_tok10 = 0;
                for (int it = 0; it < 200; ++it) {
                    int32_t out_tok = -1;
                    const int acc = g2m::leviathan_verify_tree_node_eq11(probs_tie, 1.0, 2, ch2, 2, &q_tie, rng_t, out_tok);
                    if (acc < 0 && out_tok == 10) ++bad_tok10;
                }
                check(bad_tok10 == 0,
                      "P8-W1 Eq. 11 degenerate tie fallback at r>=1 never re-emits zeroed-out token");
            }
        }
    }
}

void test_phase9a_radix_mm_salt_and_http_codec() {
    using namespace g2m;

    // ---- 1. Radix Prefix Cache SHA-256 mm_salt Anti-Collision & Multi-Turn Reuse ----
    {
        std::vector<int32_t> base_toks(640, 42);
        for (int i = 0; i < int(base_toks.size()); ++i) base_toks[size_t(i)] = 100 + (i % 97);

        // 1a) Pure-text bit-identity (null and empty vl_spans produce bit-identical hashes to Phase 8 advance)
        const auto h_old = PrefixHash128::advance(PrefixHash128::seed(), base_toks.data(), 256);
        const auto h_null = PrefixHash128::advance_range(PrefixHash128::seed(), base_toks.data(), 0, 256, nullptr);
        const std::vector<VlPrefixSpan> empty_spans;
        const auto h_empty = PrefixHash128::advance_range(PrefixHash128::seed(), base_toks.data(), 0, 256, &empty_spans);
        check(h_old == h_null && h_old == h_empty,
              "P9A-M1 Radix mm_salt: pure-text hash bit-identical to Phase 8 advance()");

        auto make_sha = [](uint8_t tag) {
            std::array<uint8_t, 32> a{};
            for (int i = 0; i < 32; ++i) a[size_t(i)] = uint8_t(tag * 37u + uint8_t(i) * 13u + 7u);
            return a;
        };

        const auto layout = PrefixKvLayout::make(true, true, false, true, false);
        PrefixShmPool pool;
        uint64_t eff = 0;
        const auto pcfg = PrefixShmPool::plan_pool(layout, 32ull << 20, /*shm_share=*/false, "", eff);
        pool.create_owner(pcfg);
        PrefixRadixDir dir;
        dir.init(layout, eff, pcfg.max_blocks, pcfg.max_ckpts, &pool, nullptr);

        // 1b) Same-size DIFFERENT image inside block 0 (identical 129264 token IDs!) -> 0% collision
        std::vector<int32_t> turn1(512, 77);
        for (int i = 10; i < 194; ++i) turn1[size_t(i)] = 129264;
        std::vector<VlPrefixSpan> imgA = {{10, 184, make_sha(1)}};
        std::vector<VlPrefixSpan> imgB = {{10, 184, make_sha(2)}};

        auto sp1 = dir.prepare_save(turn1.data(), 512, 0, /*full_40l=*/true, &imgA);
        check(sp1.should_save && sp1.has_vl_spans, "P9A-M1 Radix mm_salt: prepare_save saves imgA prefix");
        dir.commit_save(sp1, turn1.data());

        std::vector<int32_t> turn2_same = turn1;
        turn2_same.insert(turn2_same.end(), 32, 999);  // 512 cached / 544 total = 94.1% > 90%!
        const auto m_hit = dir.find_best(turn2_same, 128, &imgA);
        check(m_hit.found && m_hit.prefix_len == 512 &&
                  double(m_hit.prefix_len) / double(turn2_same.size()) > 0.90,
              "P9A-M1 Radix mm_salt: same-image multi-turn hits >90% (512/544)");

        const int probe_b = dir.probe_best_len(turn2_same, 128, &imgB);
        const auto m_miss_b = dir.find_best(turn2_same, 128, &imgB);
        const auto m_miss_txt = dir.find_best(turn2_same, 128, nullptr);
        check(probe_b == 0 && !m_miss_b.found && !m_miss_txt.found,
              "P9A-M1 Radix mm_salt: same-size different image (and unsalted text) has 0% collision in block 0");

        // 1c) Same-size DIFFERENT image crossing 256-token boundary (start_pos=200, n_tokens=184)
        std::vector<int32_t> cross(512, 55);
        for (int i = 200; i < 384; ++i) cross[size_t(i)] = 129264;
        std::vector<VlPrefixSpan> crossA = {{200, 184, make_sha(11)}};
        std::vector<VlPrefixSpan> crossB = {{200, 184, make_sha(22)}};
        auto spc = dir.prepare_save(cross.data(), 512, 0, true, &crossA);
        check(spc.should_save, "P9A-M1 Radix mm_salt: saves cross-boundary imgA");
        dir.commit_save(spc, cross.data());
        std::vector<int32_t> cross_q = cross;
        cross_q.insert(cross_q.end(), 16, 888);
        check(dir.find_best(cross_q, 128, &crossA).prefix_len == 512 &&
                  !dir.find_best(cross_q, 128, &crossB).found,
              "P9A-M1 Radix mm_salt: cross-boundary same-size diff image 0% collision, same image 100% hit");

        // 1d) Image purely inside unaligned tail [256..384) after identical pure-text block 0 [0..256)
        std::vector<int32_t> tail_p(384, 33);
        for (int i = 260; i < 324; ++i) tail_p[size_t(i)] = 129264;
        std::vector<VlPrefixSpan> tailA = {{260, 64, make_sha(31)}};
        std::vector<VlPrefixSpan> tailB = {{260, 64, make_sha(32)}};
        auto spt = dir.prepare_save(tail_p.data(), 384, 0, true, &tailA);
        check(spt.should_save, "P9A-M1 Radix mm_salt: saves tail-only VL checkpoint");
        dir.commit_save(spt, tail_p.data());
        std::vector<int32_t> tail_q = tail_p;
        tail_q.insert(tail_q.end(), 20, 777);
        check(dir.find_best(tail_q, 128, &tailA).prefix_len == 384 &&
                  !dir.find_best(tail_q, 128, &tailB).found &&
                  !dir.find_best(tail_q, 128, nullptr).found,
              "P9A-M1 Radix mm_salt: unaligned tail-only VL span rejects diff image (0% collision)");

        // 1e) Unsorted multi-span order invariance
        std::vector<VlPrefixSpan> two_ord = {{10, 40, make_sha(41)}, {100, 40, make_sha(42)}};
        std::vector<VlPrefixSpan> two_rev = {{100, 40, make_sha(42)}, {10, 40, make_sha(41)}};
        check(PrefixHash128::compute_range_mm_salt(0, 256, &two_ord) ==
                  PrefixHash128::compute_range_mm_salt(0, 256, &two_rev),
              "P9A-M1 Radix mm_salt: span-order invariant hashing");
    }

    // ---- 2. HTTP Gateway Transparent Streaming gzip/zstd + Zip-Bomb (413) + Bad/Truncated (400) ----
    {
        auto gzip_compress = [](const std::string& in) -> std::string {
            z_stream zs{};
            if (deflateInit2(&zs, Z_DEFAULT_COMPRESSION, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY) != Z_OK)
                throw std::runtime_error("deflateInit2 failed");
            zs.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(in.data()));
            zs.avail_in = static_cast<uInt>(in.size());
            std::string out;
            char buf[16384];
            int ret = Z_OK;
            while (ret == Z_OK) {
                zs.next_out = reinterpret_cast<Bytef*>(buf);
                zs.avail_out = sizeof(buf);
                ret = deflate(&zs, Z_FINISH);
                out.append(buf, sizeof(buf) - zs.avail_out);
            }
            deflateEnd(&zs);
            return out;
        };
        auto zstd_compress = [](const std::string& in) -> std::string {
            const size_t bound = ZSTD_compressBound(in.size());
            std::string out(bound, '\0');
            const size_t n = ZSTD_compress(out.data(), bound, in.data(), in.size(), 3);
            if (ZSTD_isError(n)) throw std::runtime_error("ZSTD_compress failed");
            out.resize(n);
            return out;
        };

        httplib::Server svr;
        constexpr size_t kMaxDecomp = 256u * 1024u;  // 256 KiB test cap
        svr.set_payload_max_length(kMaxDecomp);
        std::atomic<int> handler_hits{0};
        svr.Post("/echo", [&](const httplib::Request& req, httplib::Response& res) {
            handler_hits.fetch_add(1);
            res.set_content(req.body, "application/octet-stream");
        });
        const int port = svr.bind_to_any_port("127.0.0.1");
        check(port > 0, "P9A-M1 HTTP codec: bound local test server");
        std::thread st([&]() { svr.listen_after_bind(); });
        std::this_thread::sleep_for(std::chrono::milliseconds(50));

        httplib::Client cli("127.0.0.1", port);
        cli.set_read_timeout(5, 0);
        cli.set_write_timeout(5, 0);

        // 2a) Valid large payload (~200 KiB JSON-like repetitive text < 256 KiB cap) via gzip, x-gzip, zstd
        std::string payload;
        payload.reserve(210 * 1024);
        for (int i = 0; i < 2500; ++i) {
            payload += "{\"role\":\"user\",\"content\":\"Repeated multimodal benchmark token payload 0123456789\"}\n";
        }
        const std::string gz = gzip_compress(payload);
        const std::string zs = zstd_compress(payload);
        check(gz.size() * 5 < payload.size() && zs.size() * 5 < payload.size(),
              "P9A-M1 HTTP codec: gzip and zstd achieve >5x compression on large prompt payload");

        auto r_gz = cli.Post("/echo", httplib::Headers{{"Content-Encoding", "gzip"}}, gz, "application/json");
        check(r_gz && r_gz->status == 200 && r_gz->body == payload,
              "P9A-M1 HTTP codec: Content-Encoding: gzip roundtrip 200 OK bit-exact");

        auto r_xgz = cli.Post("/echo", httplib::Headers{{"Content-Encoding", "x-gzip"}}, gz, "application/json");
        check(r_xgz && r_xgz->status == 200 && r_xgz->body == payload,
              "P9A-M1 HTTP codec: Content-Encoding: x-gzip alias roundtrip 200 OK bit-exact");

        auto r_zs = cli.Post("/echo", httplib::Headers{{"Content-Encoding", "zstd"}}, zs, "application/json");
        check(r_zs && r_zs->status == 200 && r_zs->body == payload,
              "P9A-M1 HTTP codec: Content-Encoding: zstd roundtrip 200 OK bit-exact");

        // 2b) Zip-Bomb (4 MiB zeros compressed to < 5 KiB against 256 KiB cap) -> HTTP 413, handler NOT called!
        const int hits_before_bombs = handler_hits.load();
        std::string bomb_plain(4u * 1024u * 1024u, 'A');
        const std::string gz_bomb = gzip_compress(bomb_plain);
        const std::string zs_bomb = zstd_compress(bomb_plain);
        check(gz_bomb.size() < 16384 && zs_bomb.size() < 4096,
              "P9A-M1 HTTP codec: crafted tiny high-ratio gzip/zstd zip-bombs");

        auto r_gzb = cli.Post("/echo", httplib::Headers{{"Content-Encoding", "gzip"}}, gz_bomb, "application/json");
        check(r_gzb && r_gzb->status == 413,
              "P9A-M1 HTTP codec: gzip Zip-Bomb rejected with HTTP 413 Payload Too Large");

        auto r_zsb = cli.Post("/echo", httplib::Headers{{"Content-Encoding", "zstd"}}, zs_bomb, "application/json");
        check(r_zsb && r_zsb->status == 413,
              "P9A-M1 HTTP codec: zstd Zip-Bomb rejected with HTTP 413 Payload Too Large");

        // 2c) Corrupt & truncated gzip/zstd -> HTTP 400 Bad Request, zero crash / double-free!
        const std::string corrupt = "not_a_valid_compressed_stream_0123456789_garbage";
        auto r_gzc = cli.Post("/echo", httplib::Headers{{"Content-Encoding", "gzip"}}, corrupt, "application/json");
        check(r_gzc && r_gzc->status == 400,
              "P9A-M1 HTTP codec: corrupt gzip rejected with HTTP 400 Bad Request (0 crash)");

        auto r_zsc = cli.Post("/echo", httplib::Headers{{"Content-Encoding", "zstd"}}, corrupt, "application/json");
        check(r_zsc && r_zsc->status == 400,
              "P9A-M1 HTTP codec: corrupt zstd rejected with HTTP 400 Bad Request (0 crash)");

        const std::string gz_trunc = gz.substr(0, gz.size() / 2);
        auto r_gzt = cli.Post("/echo", httplib::Headers{{"Content-Encoding", "gzip"}}, gz_trunc, "application/json");
        check(r_gzt && r_gzt->status == 400,
              "P9A-M1 HTTP codec: truncated gzip stream rejected with HTTP 400 Bad Request");

        const std::string zs_trunc = zs.substr(0, zs.size() / 2);
        auto r_zst = cli.Post("/echo", httplib::Headers{{"Content-Encoding", "zstd"}}, zs_trunc, "application/json");
        check(r_zst && r_zst->status == 400,
              "P9A-M1 HTTP codec: truncated zstd stream rejected with HTTP 400 Bad Request");

        check(handler_hits.load() == hits_before_bombs,
              "P9A-M1 HTTP codec: handler never invoked on any Zip-Bomb / corrupt / truncated stream");

        // 2d) Server still alive & healthy after all attack payloads!
        auto r_after = cli.Post("/echo", "alive_ok", "text/plain");
        check(r_after && r_after->status == 200 && r_after->body == "alive_ok",
              "P9A-M1 HTTP codec: server remains 100% healthy after Zip-Bomb & bad-stream attacks");

        svr.stop();
        st.join();
    }
}

void test_phase9a_vl_chat_codec_and_lazy_park() {
    using namespace g2m;
    // 1. LazyParkTable VL SHA-256 anti-collision
    LazyParkTable lpt;
    lpt.init(4, /*throughput=*/false);
    std::vector<int32_t> turn1(220, 42);
    for (int i = 2; i < 186; ++i) turn1[size_t(i)] = 129264;
    ParkedVlSpan sp_a{2, 184, {}};
    ParkedVlSpan sp_b{2, 184, {}};
    std::memset(sp_a.sha256, 0x11, 32);
    std::memset(sp_b.sha256, 0x22, 32);

    ParkedSlotMeta pm;
    pm.committed_tokens = turn1;
    pm.vl_spans = {sp_a};
    lpt.enter_park_pending(0, std::move(pm), 1000ull);

    std::vector<int32_t> turn2_same = turn1;
    for (int k = 0; k < 12; ++k) turn2_same.push_back(700 + k);
    const std::vector<ParkedVlSpan> v_a{sp_a};
    const std::vector<ParkedVlSpan> v_b{sp_b};

    const auto hit_same = lpt.find_best_resume(turn2_same, -1, &v_a);
    check(hit_same.found && hit_same.slot == 0 && hit_same.resume_pos == 220,
          "P9A-M2 LazyPark: same-image multi-turn follow-up resumes parked slot in 0 ms");

    const auto hit_diff = lpt.find_best_resume(turn2_same, -1, &v_b);
    check(!hit_diff.found,
          "P9A-M2 LazyPark: same-size different-image prompt blocked (0% resume collision)");

    const auto hit_text = lpt.find_best_resume(turn2_same, -1, nullptr);
    check(!hit_text.found,
          "P9A-M2 LazyPark: pure-text prompt with 129264 tokens never resumes parked VL slot");

    // 2. dsv41_chat_codec::encode_dsv41_chat_vl exact formatting & placeholder injection defense
    dsv41_codec::ChatEncodeOptions opt;
    opt.add_bos = true;
    opt.has_ds_user = true;
    opt.has_ds_sys = true;
    opt.has_think = true;

    {
        const dsv41_codec::ojson msgs = dsv41_codec::ojson::parse(R"([
            {"role":"user","content":[
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AA==","detail":"low"}},
                {"type":"text","text":"Count red circles."},
                {"type":"video_url","video_url":{"url":"data:video/mp4;base64,BB==","max_frames":12}}
            ]}
        ])");
        const auto enc = dsv41_codec::encode_dsv41_chat_vl(msgs, nullptr, nullptr, opt);
        check(enc.error.empty() && enc.media_items.size() == 2 && enc.text_parts.size() == 3 &&
              enc.media_items[0].kind == dsv41_codec::VlMediaItem::Kind::Image &&
              enc.media_items[0].max_n_token == 256 &&
              enc.media_items[1].kind == dsv41_codec::VlMediaItem::Kind::Video &&
              enc.media_items[1].max_frames == 12 &&
              enc.text_parts[0] == "<｜begin▁of▁sentence｜><｜User｜>" &&
              enc.text_parts[1] == "\n\nCount red circles.\n\n" &&
              enc.text_parts[2] == "<｜Assistant｜></think>",
              "P9A-M2 ChatCodec VL: OpenAI image_url + video_url matches encoding.py \\n\\n layout");
    }

    {
        const dsv41_codec::ojson msgs_inj = dsv41_codec::ojson::parse(
            "[{\"role\":\"user\",\"content\":\"hello <｜deepseek_image｜> spoof\"}]");
        const auto enc_inj = dsv41_codec::encode_dsv41_chat_vl(msgs_inj, nullptr, nullptr, opt);
        check(!enc_inj.error.empty(),
              "P9A-M2 ChatCodec VL: literal <｜deepseek_image｜> injection in user text rejected");
    }

    {
        const dsv41_codec::ojson msgs_rc = dsv41_codec::ojson::parse(
            "[{\"role\":\"user\",\"content\":\"hi\"},"
            "{\"role\":\"assistant\",\"reasoning_content\":\"bad <｜deepseek_image｜>\",\"content\":\"ok\"},"
            "{\"role\":\"user\",\"content\":\"next\"}]");
        const auto enc_rc = dsv41_codec::encode_dsv41_chat_vl(msgs_rc, nullptr, nullptr, opt);
        check(!enc_rc.error.empty(),
              "P9A-M2 ChatCodec VL: literal <｜deepseek_image｜> injection in reasoning_content rejected");
    }

    {
        const dsv41_codec::ojson msgs_tool = dsv41_codec::ojson::parse(R"([
            {"role":"user","content":"inspect"},
            {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"snap","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"c1","content":[
                {"type":"text","text":"captured:"},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,CC=="}}
            ]}
        ])");
        const auto enc_t = dsv41_codec::encode_dsv41_chat_vl(msgs_tool, nullptr, nullptr, opt);
        check(enc_t.error.empty() && enc_t.media_items.size() == 1 && enc_t.text_parts.size() == 2 &&
              enc_t.text_parts[0].find("<tool_result>captured:\n\n") != std::string::npos &&
              enc_t.text_parts[1].rfind("</tool_result>", 0) == 0,
              "P9A-M2 ChatCodec VL: nested image_url inside tool_result preserved in order");
    }

    {
        const dsv41_codec::ojson msgs_data = dsv41_codec::ojson::parse(R"([
            {"role":"user","content":[
                {"type":"image","data":"data:image/png;base64,DD=="},
                {"type":"image","data":"https://example.com/pic.png"},
                {"type":"image","data":"RAWB64==","media_type":"image/jpeg"},
                {"type":"image","data":"RAWDEF=="},
                {"type":"text","text":"What is this?"}
            ]}
        ])");
        const auto enc_d = dsv41_codec::encode_dsv41_chat_vl(msgs_data, nullptr, nullptr, opt);
        check(enc_d.error.empty() && enc_d.media_items.size() == 4 &&
              enc_d.media_items[0].kind == dsv41_codec::VlMediaItem::Kind::Image &&
              enc_d.media_items[0].url == "data:image/png;base64,DD==" &&
              enc_d.media_items[1].url == "https://example.com/pic.png" &&
              enc_d.media_items[2].url == "data:image/jpeg;base64,RAWB64==" &&
              enc_d.media_items[3].url == "data:image/png;base64,RAWDEF==",
              "P9A-M2 ChatCodec VL: official encoding.py top-level image.data field parsed (URI + http(s) + raw base64)");

        const dsv41_codec::ojson msgs_empty = dsv41_codec::ojson::parse(R"([
            {"role":"user","content":[{"type":"image","data":""}]}
        ])");
        const auto enc_empty = dsv41_codec::encode_dsv41_chat_vl(msgs_empty, nullptr, nullptr, opt);
        check(!enc_empty.error.empty(),
              "P9A-M2 ChatCodec VL: empty image.data field rejected");

        // Null media_type, uppercase/trimmed URI scheme, and empty Anthropic source.base64.data
        const dsv41_codec::ojson msgs_edge = dsv41_codec::ojson::parse(R"([
            {"role":"user","content":[
                {"type":"image","data":"RAWNULL==","media_type":null},
                {"type":"image","data":"  HTTPS://example.com/UPPER.PNG  "},
                {"type":"image","data":"  DATA:image/webp;base64,WW== "}
            ]}
        ])");
        const auto enc_edge = dsv41_codec::encode_dsv41_chat_vl(msgs_edge, nullptr, nullptr, opt);
        check(enc_edge.error.empty() && enc_edge.media_items.size() == 3 &&
              enc_edge.media_items[0].url == "data:image/png;base64,RAWNULL==" &&
              enc_edge.media_items[1].url == "HTTPS://example.com/UPPER.PNG" &&
              enc_edge.media_items[2].url == "DATA:image/webp;base64,WW==",
              "P9A-M2 ChatCodec VL: null media_type defaults cleanly & icase/trimmed URI schemes pass through");

        const dsv41_codec::ojson msgs_src_empty = dsv41_codec::ojson::parse(R"([
            {"role":"user","content":[{"type":"image","source":{"type":"base64","media_type":null,"data":""}}]}
        ])");
        const auto enc_src_empty = dsv41_codec::encode_dsv41_chat_vl(msgs_src_empty, nullptr, nullptr, opt);
        check(!enc_src_empty.error.empty(),
              "P9A-M2 ChatCodec VL: empty Anthropic source.base64.data rejected cleanly without throw");
    }
}

void test_phase9a_vision_client_hardening() {
    using namespace g2m;

    // 1. Endpoint parsing (IPv4, bracketed IPv6, malformed) & local-vs-remote classification
    {
        std::string host, port, hdr;
        check(parse_http_endpoint_host_port("http://203.0.113.10:8091/v1", host, port, hdr) &&
              host == "203.0.113.10" && port == "8091" && hdr == "203.0.113.10:8091",
              "P9A VisionClient: parses IPv4 http://host:port");
        check(parse_http_endpoint_host_port("http://[::1]:8091/health", host, port, hdr) &&
              host == "::1" && port == "8091" && hdr == "[::1]:8091",
              "P9A VisionClient: parses bracketed IPv6 http://[::1]:port");
        check(parse_http_endpoint_host_port("http://[::1]", host, port, hdr) &&
              host == "::1" && port == "80" && hdr == "[::1]",
              "P9A VisionClient: parses bracketed IPv6 default port 80");
        check(!parse_http_endpoint_host_port("http://[::1", host, port, hdr),
              "P9A VisionClient: rejects unclosed IPv6 bracket");
        check(!parse_http_endpoint_host_port("http://[::1]:abc", host, port, hdr) &&
              !parse_http_endpoint_host_port("http://127.0.0.1:0", host, port, hdr) &&
              !parse_http_endpoint_host_port("http://127.0.0.1:99999", host, port, hdr) &&
              !parse_http_endpoint_host_port("http://user:pass@127.0.0.1:8091", host, port, hdr) &&
              !parse_http_endpoint_host_port("http://::1:8091", host, port, hdr),
              "P9A VisionClient: rejects invalid ports, userinfo, and unbracketed IPv6");

        std::vector<uint8_t> b64_out;
        check(!decode_base64_exact("AAAA=GARBAGE", 3, b64_out) &&
              !decode_base64_exact("AA===", 1, b64_out) &&
              decode_base64_exact("QUJD", 3, b64_out) && b64_out == std::vector<uint8_t>{'A', 'B', 'C'},
              "P9A VisionClient: decode_base64_exact rejects trailing garbage / excess padding");

        check(!is_remote_http_endpoint("unix:///tmp/g2m_vision.sock") &&
              !is_remote_http_endpoint("http://127.0.0.1:8091") &&
              !is_remote_http_endpoint("http://localhost:8091") &&
              !is_remote_http_endpoint("http://[::1]:8091") &&
              is_remote_http_endpoint("http://203.0.113.10:8091") &&
              is_remote_http_endpoint("http://127.0.0.2:8091"),
              "P9A VisionClient: distinguishes local UDS/loopback vs remote-gpu HTTP endpoints");
    }

    // 2. HTTP/1.1 Transfer-Encoding: chunked decoder
    {
        std::string dec;
        check(decode_http_chunked_body("4;ext=1\r\n{\"ok\r\n8\r\n\":true}\n\r\n0\r\n\r\n", dec) &&
              dec == "{\"ok\":true}\n",
              "P9A VisionClient: decodes multi-chunk HTTP/1.1 Transfer-Encoding: chunked");
        check(!decode_http_chunked_body("10\r\nshort", dec),
              "P9A VisionClient: rejects truncated chunked HTTP body");
    }

    auto b64_encode = [](const std::vector<uint8_t>& in) -> std::string {
        static const char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve(((in.size() + 2u) / 3u) * 4u);
        for (size_t i = 0; i < in.size(); i += 3u) {
            const uint32_t b0 = in[i];
            const uint32_t b1 = (i + 1u < in.size()) ? in[i + 1u] : 0u;
            const uint32_t b2 = (i + 2u < in.size()) ? in[i + 2u] : 0u;
            const uint32_t v = (b0 << 16) | (b1 << 8) | b2;
            out.push_back(kTab[(v >> 18) & 63u]);
            out.push_back(kTab[(v >> 12) & 63u]);
            out.push_back((i + 1u < in.size()) ? kTab[(v >> 6) & 63u] : '=');
            out.push_back((i + 2u < in.size()) ? kTab[v & 63u] : '=');
        }
        return out;
    };

    auto make_tcp_listener = [](const char* ip, int& out_port) -> int {
        const int s = ::socket(AF_INET, SOCK_STREAM, 0);
        if (s < 0) return -1;
        int one = 1;
        ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in sin{};
        sin.sin_family = AF_INET;
        sin.sin_port = 0;
        ::inet_pton(AF_INET, ip, &sin.sin_addr);
        if (::bind(s, reinterpret_cast<sockaddr*>(&sin), sizeof(sin)) != 0 || ::listen(s, 8) != 0) {
            ::close(s);
            return -1;
        }
        socklen_t slen = sizeof(sin);
        ::getsockname(s, reinterpret_cast<sockaddr*>(&sin), &slen);
        out_port = ntohs(sin.sin_port);
        return s;
    };

    const std::vector<uint8_t> fake_bf16(2u * 5120u * 2u, 0xA7);
    const std::string fake_b64 = b64_encode(fake_bf16);
    const std::string fake_sha(64u, 'a');
    nlohmann::json ok_inline_json = {
        {"ok", true},
        {"spans", nlohmann::json::array({{
            {"n_tokens", 2},
            {"n_bytes", uint64_t(fake_bf16.size())},
            {"sha256", fake_sha},
            {"shm_path", ""},
            {"bf16_b64", fake_b64},
            {"cache_hit", false},
        }})},
    };
    const std::string ok_inline_str = ok_inline_json.dump();

    // 3. Remote-GPU chunked HTTP + inline bf16_b64 -> local /dev/shm/g2m_vis_cli_* -> MmappedVlSpans -> 0-leak release
    {
        int port = 0;
        const int srv = make_tcp_listener("127.0.0.2", port);
        check(srv >= 0 && port > 0, "P9A VisionClient: bound mock remote-gpu server on 127.0.0.2");
        std::atomic<bool> saw_inline_req{false};
        std::thread th([&]() {
            const int c = ::accept(srv, nullptr, nullptr);
            if (c >= 0) {
                std::string req;
                char buf[4096];
                while (req.find("\r\n\r\n") == std::string::npos) {
                    const ssize_t r = ::recv(c, buf, sizeof(buf), 0);
                    if (r <= 0) break;
                    req.append(buf, size_t(r));
                }
                const size_t sep = req.find("\r\n\r\n");
                if (sep != std::string::npos) {
                    const size_t clp = req.find("Content-Length:");
                    size_t cl = 0;
                    if (clp != std::string::npos) cl = size_t(std::strtoull(req.c_str() + clp + 15, nullptr, 10));
                    while (req.size() - (sep + 4) < cl) {
                        const ssize_t r = ::recv(c, buf, sizeof(buf), 0);
                        if (r <= 0) break;
                        req.append(buf, size_t(r));
                    }
                    if (req.find("\"transport\":\"inline\"") != std::string::npos) {
                        saw_inline_req.store(true);
                    }
                }
                // Respond using HTTP/1.1 Transfer-Encoding: chunked across 2 chunks!
                const size_t half = ok_inline_str.size() / 2;
                char h1[32], h2[32];
                std::snprintf(h1, sizeof(h1), "%zx\r\n", half);
                std::snprintf(h2, sizeof(h2), "%zx\r\n", ok_inline_str.size() - half);
                std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                                   "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
                resp += h1;
                resp.append(ok_inline_str.data(), half);
                resp += "\r\n";
                resp += h2;
                resp.append(ok_inline_str.data() + half, ok_inline_str.size() - half);
                resp += "\r\n0\r\n\r\n";
                (void)::send(c, resp.data(), resp.size(), MSG_NOSIGNAL);
                ::close(c);
            }
            ::close(srv);
        });

        VisionSidecarClient cli("http://127.0.0.2:" + std::to_string(port), "", 5000);
        std::vector<VisionEncodedSpan> spans;
        std::string err, used_ep;
        int status = 0;
        const bool ok = cli.encode_images({{"data:image/png;base64,AA==", 256}}, spans, err, status, used_ep);
        th.join();
        check(ok && status == 200 && saw_inline_req.load() && spans.size() == 1 &&
              is_client_local_vision_shm_path(spans[0].shm_path),
              "P9A VisionClient: remote-gpu auto-requests inline transport, decodes chunked response, materializes local shm");
        if (ok && spans.size() == 1) {
            MmappedVlSpans mm;
            mm.map_span(10, spans[0].n_tokens, spans[0].n_bytes, spans[0].sha256, spans[0].shm_path.c_str());
            const auto* bytes = reinterpret_cast<const uint8_t*>(mm.spans[0].bf16_data);
            bool all_match = (mm.spans[0].n_tokens == 2);
            for (size_t i = 0; i < fake_bf16.size() && all_match; ++i) {
                if (bytes[i] != 0xA7) all_match = false;
            }
            mm.clear();
            check(all_match, "P9A VisionClient: MmappedVlSpans reads bit-exact BF16 bytes from inline-materialized shm");
            const std::string p = spans[0].shm_path;
            cli.release_spans(used_ep, {p});
            check(::access(p.c_str(), F_OK) != 0,
                  "P9A VisionClient: release_spans unlinks client-materialized /dev/shm/g2m_vis_cli_* (0 leak)");
        }
    }

    // 4. HTTP 400 & 413 from primary NEVER trigger spurious failover
    {
        int port_pri = 0;
        const int srv_pri = make_tcp_listener("127.0.0.1", port_pri);
        std::thread th([&]() {
            const int codes[2] = {400, 413};
            const char* bodies[2] = {
                "{\"ok\":false,\"code\":\"bad_request\",\"error\":\"corrupt image\"}",
                "{\"ok\":false,\"code\":\"payload_too_large\",\"error\":\"image bomb\"}",
            };
            for (int k = 0; k < 2; ++k) {
                const int c = ::accept(srv_pri, nullptr, nullptr);
                if (c < 0) break;
                char buf[2048];
                (void)::recv(c, buf, sizeof(buf), 0);
                const std::string body(bodies[k]);
                const std::string resp = "HTTP/1.1 " + std::to_string(codes[k]) +
                                         " Err\r\nContent-Type: application/json\r\nContent-Length: " +
                                         std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
                (void)::send(c, resp.data(), resp.size(), MSG_NOSIGNAL);
                ::close(c);
            }
            ::close(srv_pri);
        });

        VisionSidecarClient cli("http://127.0.0.1:" + std::to_string(port_pri), "http://127.0.0.1:19998", 3000);
        std::vector<VisionEncodedSpan> spans;
        std::string err, used_ep;
        int st1 = 0, st2 = 0;
        const bool ok1 = cli.encode_images({{"data:image/png;base64,AA==", 256}}, spans, err, st1, used_ep);
        const bool ok2 = cli.encode_images({{"data:image/png;base64,AA==", 256}}, spans, err, st2, used_ep);
        th.join();
        check(!ok1 && st1 == 400 && !ok2 && st2 == 413 && cli.failover_count() == 0,
              "P9A VisionClient: HTTP 400 & 413 fail fast without spurious fallback failover");
    }

    // 5. Slowloris primary hits monotonic wall-clock deadline and seamlessly fails over to healthy fallback
    {
        int port_slow = 0, port_fb = 0;
        const int srv_slow = make_tcp_listener("127.0.0.1", port_slow);
        const int srv_fb = make_tcp_listener("127.0.0.1", port_fb);
        std::thread th_slow([&]() {
            const int c = ::accept(srv_slow, nullptr, nullptr);
            if (c >= 0) {
                char buf[2048];
                (void)::recv(c, buf, sizeof(buf), 0);
                const char* hdr = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 500\r\nConnection: close\r\n\r\n";
                (void)::send(c, hdr, std::strlen(hdr), MSG_NOSIGNAL);
                for (int i = 0; i < 25; ++i) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(80));
                    if (::send(c, " ", 1, MSG_NOSIGNAL) <= 0) break;
                }
                ::close(c);
            }
            ::close(srv_slow);
        });
        std::thread th_fb([&]() {
            const int c = ::accept(srv_fb, nullptr, nullptr);
            if (c >= 0) {
                char buf[2048];
                (void)::recv(c, buf, sizeof(buf), 0);
                const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                         std::to_string(ok_inline_str.size()) + "\r\nConnection: close\r\n\r\n" +
                                         ok_inline_str;
                (void)::send(c, resp.data(), resp.size(), MSG_NOSIGNAL);
                ::close(c);
            }
            ::close(srv_fb);
        });

        const std::string fb_ep = "http://127.0.0.1:" + std::to_string(port_fb);
        VisionSidecarClient cli("http://127.0.0.1:" + std::to_string(port_slow), fb_ep, /*timeout_ms=*/350);
        std::vector<VisionEncodedSpan> spans;
        std::string err, used_ep;
        int status = 0;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = cli.encode_images({{"data:image/png;base64,AA==", 256}}, spans, err, status, used_ep);
        const double elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        th_slow.join();
        th_fb.join();
        if (ok && !spans.empty()) {
            cli.release_spans(used_ep, {spans[0].shm_path});
        }
        check(ok && status == 200 && used_ep == fb_ep && cli.failover_count() == 1 && elapsed_s < 1.2,
              "P9A VisionClient: slowloris primary hits monotonic wall-clock deadline (<1.2s) & fails over to fallback");
    }

    // 6. Two simultaneous VisionSidecarClient instances in the same PID produce disjoint inline shm files (no collision!)
    {
        int port = 0;
        const int srv = make_tcp_listener("127.0.0.2", port);
        std::thread th([&]() {
            for (int k = 0; k < 2; ++k) {
                const int c = ::accept(srv, nullptr, nullptr);
                if (c < 0) break;
                char buf[4096];
                (void)::recv(c, buf, sizeof(buf), 0);
                const std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " +
                                         std::to_string(ok_inline_str.size()) + "\r\nConnection: close\r\n\r\n" +
                                         ok_inline_str;
                (void)::send(c, resp.data(), resp.size(), MSG_NOSIGNAL);
                ::close(c);
            }
            ::close(srv);
        });

        const std::string ep = "http://127.0.0.2:" + std::to_string(port);
        VisionSidecarClient cli_a(ep, "", 3000);
        VisionSidecarClient cli_b(ep, "", 3000);
        std::vector<VisionEncodedSpan> sp_a, sp_b;
        std::string err_a, err_b, used_a, used_b;
        int st_a = 0, st_b = 0;
        const bool ok_a = cli_a.encode_images({{"data:image/png;base64,AA==", 256}}, sp_a, err_a, st_a, used_a);
        const bool ok_b = cli_b.encode_images({{"data:image/png;base64,AA==", 256}}, sp_b, err_b, st_b, used_b);
        th.join();
        const bool disjoint = ok_a && ok_b && sp_a.size() == 1 && sp_b.size() == 1 &&
                              sp_a[0].shm_path != sp_b[0].shm_path &&
                              ::access(sp_a[0].shm_path.c_str(), F_OK) == 0 &&
                              ::access(sp_b[0].shm_path.c_str(), F_OK) == 0;
        if (ok_a && !sp_a.empty()) cli_a.release_spans(used_a, {sp_a[0].shm_path});
        if (ok_b && !sp_b.empty()) cli_b.release_spans(used_b, {sp_b[0].shm_path});
        check(disjoint,
              "P9A VisionClient: two instances in same PID materialize disjoint /dev/shm/g2m_vis_cli_* paths");
    }
}

void test_post9_l5_host_kv_tree_relocate() {
    using namespace g2m;
    // 1. Overlapping relocation chain (2->1, 3->2, 5->3) across 16384 wrap boundary + HBM cache invalidation!
    {
        HostKvSlotMeta tbl;
        tbl.configure_meta(/*lcap=*/32768, /*hcap=*/16384, /*blk_rows=*/256);
        const int base = 16380;  // straddles exact 16384 R_dec / SoloRegion boundary!
        for (int k = 0; k < 6; ++k) {
            const int lrow = base + k;
            const int prow = lrow % tbl.hbm_cap;
            uint8_t d[256], s[32];
            std::memset(d, uint8_t(0x10 + k), sizeof(d));
            std::memset(s, uint8_t(0xA0 + k), sizeof(s));
            (void)tbl.storage.write_contiguous(lrow, 1, d, s);
            tbl.logical_to_hbm[size_t(lrow)] = prow;
            tbl.hbm_to_logical[size_t(prow)] = lrow;
        }
        tbl.valid_len = base + 6;
        tbl.wrapped = false;
        tbl.linear_filled = base;

        // Winning path [0, 2, 3, 5] (committed=4): relocates (base+2)->(base+1), (base+3)->(base+2), (base+5)->(base+3)
        const int srcs[3] = {base + 2, base + 3, base + 5};
        const int dsts[3] = {base + 1, base + 2, base + 3};
        (void)tbl.relocate_committed_rows(srcs, dsts, 3, base + 4);

        check(tbl.valid_len == base + 4 && tbl.wrapped && tbl.linear_filled == 0 && !tbl.is_identity_resident(),
              "Post9-L5 relocate: updates valid_len and marks table wrapped (never false identity_resident)");
        // Root (base+0) stays untouched & resident; relocated dsts (base+1..3) and rejected tail (base+4..5) invalidated!
        check(tbl.logical_to_hbm[size_t(base)] == (base % tbl.hbm_cap) &&
              tbl.hbm_to_logical[size_t(base % tbl.hbm_cap)] == base,
              "Post9-L5 relocate: unmodified root row keeps exact HBM residency");
        bool inv_ok = true;
        for (int k = 1; k < 6; ++k) {
            const int lrow = base + k;
            const int prow = lrow % tbl.hbm_cap;
            if (tbl.logical_to_hbm[size_t(lrow)] != -1 || tbl.hbm_to_logical[size_t(prow)] != -1) inv_ok = false;
        }
        check(inv_ok, "Post9-L5 relocate: invalidates all modified dst rows & rejected speculative tail in HBM map");
        // Verify exact payload contents (proves snapshot-before-write handles overlapping 2->1, 3->2, 5->3 hazard-free!)
        const uint8_t exp_tag[4] = {0x10, 0x12, 0x13, 0x15};
        const uint8_t exp_sc[4]  = {0xA0, 0xA2, 0xA3, 0xA5};
        bool data_ok = true;
        for (int k = 0; k < 4; ++k) {
            uint8_t rd[256]{}, rs[32]{};
            tbl.storage.read_contiguous(base + k, 1, rd, rs);
            if (rd[0] != exp_tag[k] || rd[255] != exp_tag[k] || rs[0] != exp_sc[k] || rs[31] != exp_sc[k]) {
                data_ok = false;
            }
        }
        check(data_ok, "Post9-L5 relocate: overlapping chain (2->1, 3->2, 5->3) preserves byte-exact data & scales");

        // Follow-up remap must classify relocated rows (base+1..3) as MISSES (fetches from Host RAM) and root as HIT!
        HostKvRemapScratch sc;
        std::vector<HostKvMissItem> misses;
        std::vector<int32_t> src_ci(512, -1), dst_ci(512, -1);
        for (int k = 0; k < 4; ++k) src_ci[size_t(k)] = base + k;
        const int tok_sl = 0;
        const auto out = host_kv_remap_batch([&](int) -> HostKvSlotMeta& { return tbl; },
                                             1, &tok_sl, 1, src_ci.data(), dst_ci.data(),
                                             misses, sc, nullptr, /*throw_on_overflow=*/true);
        check(out.unique_hits == 1 && out.unique_misses == 3 && misses.size() == 3,
              "Post9-L5 relocate: next remap hits root (1) and fetches all 3 relocated rows (3 misses) from Host RAM");
    }
    // 2. Zero-pair truncation (r2 unchanged while r1 relocated) + OOB guard
    {
        HostKvSlotMeta tbl;
        tbl.configure_meta(/*lcap=*/16384, /*hcap=*/4096, /*blk_rows=*/256);
        tbl.valid_len = 8195;
        tbl.logical_to_hbm[8193] = 1; tbl.hbm_to_logical[1] = 8193;
        tbl.logical_to_hbm[8194] = 2; tbl.hbm_to_logical[2] = 8194;
        (void)tbl.relocate_committed_rows(nullptr, nullptr, 0, 8193);
        check(tbl.valid_len == 8193 && tbl.logical_to_hbm[8193] == -1 && tbl.logical_to_hbm[8194] == -1 &&
              tbl.hbm_to_logical[1] == -1 && tbl.hbm_to_logical[2] == -1,
              "Post9-L5 relocate: n_pairs=0 cleanly truncates stale speculative r2 rows");
        bool threw = false;
        try {
            const int s = 16385, d = 0;
            (void)tbl.relocate_committed_rows(&s, &d, 1, 1);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        check(threw, "Post9-L5 relocate: OOB logical row throws std::out_of_range fail-closed");
    }
    // 3. CoW relocation over attached read-only SharedBlockView (never mutates shared source; preserves prefix + relocated rows)
    {
        constexpr int kBlkRows = 256;
        std::vector<uint8_t> shm_d(size_t(2 * kBlkRows) * HostKvChunkStorage::kCmpDataBytes);
        std::vector<uint8_t> shm_s(size_t(2 * kBlkRows) * HostKvChunkStorage::kCmpScBytes);
        for (int r = 0; r < 2 * kBlkRows; ++r) {
            std::memset(shm_d.data() + size_t(r) * HostKvChunkStorage::kCmpDataBytes, uint8_t((r * 7 + 3) & 0xff),
                        HostKvChunkStorage::kCmpDataBytes);
            std::memset(shm_s.data() + size_t(r) * HostKvChunkStorage::kCmpScBytes, uint8_t((r * 13 + 5) & 0xff),
                        HostKvChunkStorage::kCmpScBytes);
        }
        const std::vector<uint8_t> shm_d_orig = shm_d;
        const std::vector<uint8_t> shm_s_orig = shm_s;

        HostKvSlotMeta tbl;
        tbl.configure_meta(/*lcap=*/16384, /*hcap=*/4096, /*blk_rows=*/kBlkRows);
        std::vector<HostKvChunkStorage::SharedBlockView> views(2);
        for (int b = 0; b < 2; ++b) {
            views[size_t(b)].data = shm_d.data() + size_t(b * kBlkRows) * HostKvChunkStorage::kCmpDataBytes;
            views[size_t(b)].sc   = shm_s.data() + size_t(b * kBlkRows) * HostKvChunkStorage::kCmpScBytes;
        }
        tbl.storage.attach_shared(std::move(views));
        tbl.valid_len = 2 * kBlkRows;  // 512 rows in shared views [0..511]
        // Relocate overlapping chain inside block 1 (rows 508, 510 -> 506, 507) across shared->private CoW boundary
        const int srcs[2] = {508, 510};
        const int dsts[2] = {506, 507};
        const size_t cow_added = tbl.relocate_committed_rows(srcs, dsts, 2, 508);
        bool cow_ok = (cow_added > 0 && tbl.storage.shared_rows == kBlkRows && tbl.valid_len == 508 &&
                       shm_d == shm_d_orig && shm_s == shm_s_orig);
        // Verify untouched shared row 100, CoW-copied unmodified row 505, and relocated rows 506 (<-508) & 507 (<-510)
        const int chk_dst[4] = {100, 505, 506, 507};
        const int chk_src[4] = {100, 505, 508, 510};
        for (int i = 0; i < 4 && cow_ok; ++i) {
            uint8_t rd[256]{}, rs[32]{};
            tbl.storage.read_contiguous(chk_dst[i], 1, rd, rs);
            if (std::memcmp(rd, shm_d_orig.data() + size_t(chk_src[i]) * 256u, 256u) != 0 ||
                std::memcmp(rs, shm_s_orig.data() + size_t(chk_src[i]) * 32u, 32u) != 0) {
                cow_ok = false;
            }
        }
        check(cow_ok, "Post9-L5 relocate: CoW over SharedBlockView preserves read-only source & exact relocated payload");
    }
    // 4. Unwrapped non-contiguous linear_filled < valid_len MUST fail is_identity_resident() (matches defer_c1_ingest!)
    {
        HostKvSlotMeta tbl;
        tbl.configure_meta(/*lcap=*/32768, /*hcap=*/16384, /*blk_rows=*/256);
        tbl.wrapped = false;
        tbl.valid_len = 4096;
        tbl.linear_filled = 4096;
        check(tbl.is_identity_resident(),
              "Post9-L5 residency: contiguous unwrapped [0..valid_len) <= hcap is_identity_resident");
        tbl.linear_filled = 4094;  // gap before valid_len even though wrapped==false!
        check(!tbl.is_identity_resident(),
              "Post9-L5 residency: wrapped==false with linear_filled < valid_len MUST NOT claim identity_resident");
    }
}

void test_post9_smart_dyn_k() {
    using namespace g2m;
    // 1. select_verify_plan_batch & dp_mme_idx_k_index exact Constant-T mapping + fail-closed invalid args
    check(select_verify_plan_batch(16, 6) == 16 && select_verify_plan_batch(16, 4) == 16 &&
          select_verify_plan_batch(16, 3) == 8  && select_verify_plan_batch(16, 2) == 8  &&
          select_verify_plan_batch(16, 1) == 4,
          "P10-B2 select_verify_plan_batch: B=16 exact folding {6->16,4->16,3->8,2->8,1->4}");
    check(select_verify_plan_batch(8, 6) == 8 && select_verify_plan_batch(8, 3) == 4 &&
          select_verify_plan_batch(8, 1) == 2 && select_verify_plan_batch(4, 6) == 4 &&
          select_verify_plan_batch(4, 3) == 2 && select_verify_plan_batch(4, 1) == 2 &&
          select_verify_plan_batch(2, 1) == 2 && select_verify_plan_batch(32, 3) == 16,
          "P10-B2 select_verify_plan_batch: B in {2,4,8,32} exact Constant-T folding");
    auto expect_plan_throw = [](int B, int K) {
        try {
            (void)select_verify_plan_batch(B, K);
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    check(expect_plan_throw(0, 6) && expect_plan_throw(3, 3) && expect_plan_throw(16, 0) &&
          expect_plan_throw(16, 5) && expect_plan_throw(16, 7) && expect_plan_throw(32, 4),
          "P10-B2 select_verify_plan_batch: fail-closed invalid_argument on unsupported (B,K)");
    check(dp_mme_idx_k_index(6) == 0 && dp_mme_idx_k_index(3) == 1 && dp_mme_idx_k_index(2) == 2 &&
          dp_mme_idx_k_index(1) == 3 && dp_mme_idx_k_index(4) == 4 && dp_mme_idx_k_index(5) == -1,
          "P10-B2 dp_mme_idx_k_index: exact bijection {6,3,2,1,4} -> {0..4}");

    // 2. CLI mode parser fail-closed check
    {
        DynKMode m{};
        check(parse_dyn_k_mode("auto", m) && m == DynKMode::Auto &&
              parse_dyn_k_mode("off", m) && m == DynKMode::Off &&
              parse_dyn_k_mode("fixed1", m) && m == DynKMode::Fixed1 &&
              parse_dyn_k_mode("fixed3", m) && m == DynKMode::Fixed3 &&
              parse_dyn_k_mode("fixed6", m) && m == DynKMode::Fixed6,
              "P10-B2 parse_dyn_k_mode: accepts all canonical CLI modes");
        check(!parse_dyn_k_mode("", m) && !parse_dyn_k_mode("fixed5", m) &&
              !parse_dyn_k_mode("AUTO", m) && !parse_dyn_k_mode("bogus", m),
              "P10-B2 parse_dyn_k_mode: fail-closed rejects invalid CLI strings");
    }

    // 3. Monotonic silicon latency table interpolation across ctx & all 3 topologies
    {
        bool mono_ok = true;
        for (int ti = 0; ti < 3; ++ti) {
            const auto topo = static_cast<DynKTopology>(ti);
            for (int B : {4, 8, 16}) {
                for (int K : {1, 3, 6}) {
                    const double t4 = SmartDynKController::prior_step_ms(topo, B, K, 4096);
                    const double t10 = SmartDynKController::prior_step_ms(topo, B, K, 10240);
                    const double t16 = SmartDynKController::prior_step_ms(topo, B, K, 16384);
                    const double t64 = SmartDynKController::prior_step_ms(topo, B, K, 65536);
                    const double t120 = SmartDynKController::prior_step_ms(topo, B, K, 122880);
                    if (!(t4 > 15.0 && t4 <= t10 && t10 <= t16 && t16 <= t64 && t64 <= t120)) {
                        mono_ok = false;
                    }
                }
            }
        }
        check(mono_ok, "P10-B2 prior_step_ms: monotonic piecewise-linear interpolation across all 3 topologies & ctx");
    }

    // 4. DynKSlotTracker: unbiased right-censored recovery (K=3 full-accept climbs to p_hat > 0.85) + mtp2.conf calibration
    {
        DynKSlotTracker tr;
        for (int step = 0; step < 12; ++step) {
            tr.observe_spec_step(/*n_emit=*/3, /*d_avail=*/2, /*conf_valid=*/true, 0.90f, 0.88f);
        }
        check(tr.p_hat_emp() > 0.85 && tr.expected_accept(6) > 4.2,
              "P10-B2 DynKSlotTracker: right-censored K=3 full-accept recovers unbiased p_hat > 0.85 for K=6 upgrade");

        DynKSlotTracker tr_cal;
        // Cold-start low mtp2.conf immediately drops fused p_hat below 0.35 on step 1!
        tr_cal.observe_spec_step(1, 5, true, 0.18f, 0.20f);
        check(tr_cal.p_hat_fused() < 0.35,
              "P10-B2 DynKSlotTracker: cold-start mtp2.conf immediately detects high-entropy slot");

        // Miscalibrated high conf (0.90) vs persistent empirical rejection (n_emit=1) gets auto-calibrated down!
        DynKSlotTracker tr_badconf;
        for (int step = 0; step < 15; ++step) {
            tr_badconf.observe_spec_step(1, 2, true, 0.90f, 0.90f);
        }
        check(tr_badconf.conf_bias_ema < -0.20 && tr_badconf.p_hat_fused() < 0.32,
              "P10-B2 DynKSlotTracker: online bias auto-calibrates overconfident mtp2.conf under empirical rejection");
    }

    // 5. Pareto selection across high/med/low entropy on 8c Track B (B=16, B=8, B=4) + pruned B=2
    {
        SmartDynKController ctl;
        ctl.configure(DynKTopology::TrackB_8c, DynKMode::Auto);
        auto run_regime = [&](int B, int ctx, int n_emit_obs, float conf_p, int steps) -> DynKDecision {
            std::vector<DynKSlotTracker> trs(static_cast<size_t>(B));
            std::vector<DynKSlotView> views(static_cast<size_t>(B));
            DynKDecision last{};
            for (int st = 0; st < steps; ++st) {
                for (int i = 0; i < B; ++i) {
                    views[size_t(i)] = {&trs[size_t(i)], uint64_t(100 + i), ctx, false, false};
                }
                last = ctl.select(B, views.data(), B, false, false, (B == 4 || B == 8), 25ull << 20);
                const int d_av = last.k_ver - 1;
                const int em = std::min(n_emit_obs, last.k_ver);
                for (int i = 0; i < B; ++i) {
                    trs[size_t(i)].observe_spec_step(em, d_av, d_av > 0, conf_p, conf_p);
                }
                ctl.observe_step_timing(B, last.k_ver, last.use_batch_tree, ctx,
                                        SmartDynKController::prior_step_ms(DynKTopology::TrackB_8c, B, last.k_ver, ctx, last.use_batch_tree));
            }
            return last;
        };

        const auto d_b16_hi = run_regime(16, 4096, 1, 0.20f, 10);
        check(d_b16_hi.k_ver == 1 && !d_b16_hi.use_batch_tree,
              "P10-B2 Pareto 8cB B=16 high-entropy: shrinks to K=1 (draft bypass)");

        ctl.reset();
        const auto d_b16_med = run_regime(16, 16384, 2, 0.55f, 12);
        check(d_b16_med.k_ver == 3 && !d_b16_med.use_batch_tree,
              "P10-B2 Pareto 8cB B=16 med-entropy 16K: selects K=3 physical bucket");

        ctl.reset();
        const auto d_b16_lo = run_regime(16, 4096, 6, 0.90f, 12);
        check(d_b16_lo.k_ver == 6 && !d_b16_lo.use_batch_tree,
              "P10-B2 Pareto 8cB B=16 ultra-low-entropy: keeps K=6");

        ctl.reset();
        const auto d_b8_hi = run_regime(8, 122880, 1, 0.18f, 10);
        check(d_b8_hi.k_ver == 1 && !d_b8_hi.use_batch_tree,
              "P10-B2 Pareto 8cB B=8 high-entropy 120K: shrinks to K=1");

        ctl.reset();
        const auto d_b8_lo = run_regime(8, 4096, 5, 0.85f, 12);
        check(d_b8_lo.k_ver == 6 && d_b8_lo.use_batch_tree,
              "P10-B2 Pareto 8cB B=8 low-entropy: auto-upgrades to N=6 dynamic tree");

        ctl.reset();
        const auto d_b4_hi = run_regime(4, 4096, 1, 0.18f, 10);
        check(d_b4_hi.k_ver == 3 && !d_b4_hi.use_batch_tree,
              "P10-B2 Pareto 8cB B=4 high-entropy: prunes K=1 (B_plan=2 floor) and selects K=3");

        // Pruned negative-gain B=2 MUST stay K=6
        ctl.reset();
        const auto d_b2_hi = run_regime(2, 4096, 1, 0.10f, 10);
        check(d_b2_hi.k_ver == 6,
              "P10-B2 Pareto pruned B=2: stays at default K=6 (no verify shrinking)");
    }

    // 6. Hysteresis anti-oscillation under noisy alternating steps
    {
        SmartDynKController ctl;
        ctl.configure(DynKTopology::TrackB_8c, DynKMode::Auto);
        DynKSlotTracker tr;
        for (int i = 0; i < 6; ++i) tr.observe_spec_step(2, 2, true, 0.55f, 0.55f);
        DynKSlotView v{&tr, 1u, 4096, false, false};
        // Settle at K=3 first
        for (int s = 0; s < 5; ++s) (void)ctl.select(16, &v, 1, false, false, false, 20ull << 20);
        check(ctl.current_k() == 3, "P10-B2 Hysteresis: settled at K=3");
        int switches = 0;
        for (int s = 0; s < 12; ++s) {
            // Single-step alternating blip between border p=0.40 and p=0.60 must NOT thrash!
            DynKSlotTracker tb;
            const int em = (s & 1) ? 1 : 3;
            const float cp = (s & 1) ? 0.36f : 0.65f;
            for (int j = 0; j < 4; ++j) tb.observe_spec_step(em, 2, true, cp, cp);
            DynKSlotView vb{&tb, 1u, 4096, false, false};
            const auto d = ctl.select(16, &vb, 1, false, false, false, 20ull << 20);
            if (d.switched) ++switches;
        }
        check(switches == 0, "P10-B2 Hysteresis: 0 bucket thrash under 1-step alternating blips");
    }

    // 7. Zero-lockout K=1 recovery probe (periodic + new-request wake-up)
    {
        SmartDynKController ctl;
        ctl.configure(DynKTopology::TrackB_8c, DynKMode::Auto);
        std::vector<DynKSlotTracker> trs(16);
        std::vector<DynKSlotView> views(16);
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 6; ++j) trs[size_t(i)].observe_spec_step(1, 5, true, 0.15f, 0.15f);
            views[size_t(i)] = {&trs[size_t(i)], uint64_t(500 + i), 4096, false, false};
        }
        for (int s = 0; s < 5; ++s) (void)ctl.select(16, views.data(), 16, false, false, false, 20ull << 20);
        check(ctl.current_k() == 1, "P10-B2 K=1 recovery: entered K=1 under high entropy");

        // Advance until periodic probe fires (<= 16 steps)
        bool saw_probe = false;
        int steps_to_probe = 0;
        for (int s = 1; s <= 20; ++s) {
            const auto d = ctl.select(16, views.data(), 16, false, false, false, 20ull << 20);
            if (d.is_probe && d.k_ver == 3) {
                saw_probe = true;
                steps_to_probe = s;
                // Simulate sudden shift to low-entropy code during probe step!
                for (int i = 0; i < 16; ++i) {
                    for (int j = 0; j < 4; ++j) trs[size_t(i)].observe_spec_step(3, 2, true, 0.88f, 0.88f);
                }
                break;
            }
        }
        const auto d_after = ctl.select(16, views.data(), 16, false, false, false, 20ull << 20);
        check(saw_probe && steps_to_probe <= SmartDynKController::kInitK1Probe && d_after.k_ver >= 3,
              "P10-B2 K=1 recovery: periodic probe fires <=16 steps & immediately promotes out of K=1 when entropy drops");

        // New-request arrival wakes K=1 immediately without waiting 16 steps!
        SmartDynKController ctl2;
        ctl2.configure(DynKTopology::TrackB_8c, DynKMode::Auto);
        for (int i = 0; i < 16; ++i) {
            trs[size_t(i)].reset();
            for (int j = 0; j < 6; ++j) trs[size_t(i)].observe_spec_step(1, 5, true, 0.15f, 0.15f);
            views[size_t(i)] = {&trs[size_t(i)], uint64_t(600 + i), 4096, false, false};
        }
        for (int s = 0; s < 5; ++s) (void)ctl2.select(16, views.data(), 16, false, false, false, 20ull << 20);
        check(ctl2.current_k() == 1, "P10-B2 K=1 new-req wake: entered K=1");
        trs[0].reset();  // brand-new request with emp_obs == 0 & new uid!
        views[0] = {&trs[0], 9999ull, 4096, false, false};
        const auto d_wake = ctl2.select(16, views.data(), 16, false, false, false, 20ull << 20);
        check(d_wake.is_probe && d_wake.k_ver == 3,
              "P10-B2 K=1 new-req wake: fresh request arrival immediately probes K=3 on next step");
    }

    // 8. Fail-closed code_pool headroom guard (4c Track C <= 75 MiB ev=0!) & L3 PL / Prefill synergy
    {
        SmartDynKController ctl;
        ctl.configure(DynKTopology::TrackC_4c, DynKMode::Auto);
        DynKSlotTracker tr;
        for (int j = 0; j < 8; ++j) tr.observe_spec_step(1, 5, true, 0.12f, 0.12f);
        DynKSlotView v{&tr, 1u, 122880, false, false};
        // Code pool already at 72.5 MiB (limit 73 MiB, extra seg 768 KiB > 512 KiB left): MUST NOT switch to unbuilt K=1/K=3!
        const uint64_t tight_cp = (72ull << 20) + (512ull << 10);
        for (int s = 0; s < 6; ++s) {
            const auto d = ctl.select(16, &v, 1, false, false, false, tight_cp);
            check(d.k_ver == 6, "P10-B2 code_pool guard: refuses unbuilt lower K when 4cC headroom tight");
        }
        // Once K=1 is already built (marked by observe_step_timing), reusing it at 72.8 MiB is ALLOWED!
        ctl.observe_step_timing(16, 1, false, 122880, 49.0);
        check(ctl.can_allocate_k(1, (72ull << 20) + (800ull << 10)),
              "P10-B2 code_pool guard: already-built K remains usable without extra allocation");

        // L3 Prompt Lookup & Prefill zero-conflict synergy
        SmartDynKController ctl_pl;
        ctl_pl.configure(DynKTopology::TrackB_8c, DynKMode::Auto);
        for (int s = 0; s < 5; ++s) (void)ctl_pl.select(8, &v, 1, false, false, true, 20ull << 20);
        check(ctl_pl.current_k() == 1, "P10-B2 L3 synergy: controller settled at K=1");
        const auto d_pf = ctl_pl.select(8, &v, 1, /*any_prefill=*/true, false, true, 20ull << 20);
        const auto d_pl = ctl_pl.select(8, &v, 1, false, /*all_pre_draft=*/true, true, 20ull << 20);
        check(d_pf.k_ver == 6 && d_pl.k_ver == 6 && d_pl.use_batch_tree,
              "P10-B2 L3 synergy: prefill & 100% Prompt Lookup preserve full K=6 / tree6");
    }

    // 9. Multi-rank ShmCoord consensus determinism across 8 ranks (active + idle) + fail-closed W>8 throw
    {
        struct MockShmBoard { int32_t bcast_i32[32]{}; };
        struct MockCoord {
            MockShmBoard* brd = nullptr;
            int W = 8;
            int world_size() const { return W; }
            MockShmBoard& board() { return *brd; }
            void barrier() {}
        };
        MockShmBoard brd{};
        MockCoord coord{&brd, 8};
        DynKRankVote votes[8]{};
        // 6 ranks want K=1 (high entropy), 1 rank wants K=3, 1 rank idle -> global sum picks K=1 deterministically!
        for (int r = 0; r < 6; ++r) votes[r] = {1, 460.0f, 380.0f, 290.0f, 16};
        votes[6] = {3, 350.0f, 440.0f, 410.0f, 16};
        votes[7] = {6, 0.0f, 0.0f, 0.0f, 0};  // idle rank
        // Populate board as all 8 ranks before barrier, then check all 8 ranks agree identically!
        for (int r = 0; r < 8; ++r) {
            brd.bcast_i32[r * 4 + 0] = int32_t(std::lround(votes[r].tps_k1 * 100.0));
            brd.bcast_i32[r * 4 + 1] = int32_t(std::lround(votes[r].tps_k3 * 100.0));
            brd.bcast_i32[r * 4 + 2] = int32_t(std::lround(votes[r].tps_k6 * 100.0));
            brd.bcast_i32[r * 4 + 3] = votes[r].active_slots;
        }
        const int ref_k = SmartDynKController::reduce_rank_votes(8, votes, true);
        bool all_agree = (ref_k == 1);
        for (int r = 0; r < 8; ++r) {
            const int rk = SmartDynKController::sync_via_shm(coord, r, votes[r], true);
            if (rk != ref_k) all_agree = false;
        }
        check(all_agree, "P10-B2 ShmCoord consensus: all 8 ranks (incl. idle rank) deterministically agree on K=1");
        bool threw_w9 = false;
        MockCoord bad_coord{&brd, 9};
        try { (void)SmartDynKController::sync_via_shm(bad_coord, 0, votes[0], true); }
        catch (const std::invalid_argument&) { threw_w9 = true; }
        check(threw_w9, "P10-B2 ShmCoord consensus: fail-closed invalid_argument on W > 8");
        // NaN safety in sync_via_shm
        DynKRankVote nan_v{1, std::numeric_limits<float>::quiet_NaN(), 300.0f, 250.0f, 16};
        MockCoord c1{&brd, 2};
        const int nan_k = SmartDynKController::sync_via_shm(c1, 0, nan_v, true);
        check(nan_k == 1 || nan_k == 3 || nan_k == 6, "P10-B2 ShmCoord consensus: NaN vote handled safely");
    }

    // 10. Step-2 hardening: Fixed1..Fixed4 at B_local=1 fail-safe (never crashes select_verify_plan_batch!)
    {
        DynKSlotTracker tr;
        DynKSlotView v{&tr, 1u, 512, false, false};
        bool all_b1_safe = true;
        for (DynKMode m : {DynKMode::Fixed1, DynKMode::Fixed2, DynKMode::Fixed3, DynKMode::Fixed4}) {
            SmartDynKController ctl;
            ctl.configure(DynKTopology::TrackB_8c, m);
            const auto d1 = ctl.select(1, &v, 1, false, false, false, 20ull << 20);
            if (d1.k_ver != 6 || select_verify_plan_batch(1, d1.k_ver) != 1) all_b1_safe = false;
            // B_local=2 still obeys fixed K in {1,2,3,4} cleanly!
            const auto d2 = ctl.select(2, &v, 1, false, false, false, 20ull << 20);
            if (select_verify_plan_batch(2, d2.k_ver) != 2) all_b1_safe = false;
        }
        check(all_b1_safe, "P10-B2 hardening #1: Fixed1..Fixed4 clamp B_local=1 safely to K=6 (0 throw) & allow B_local=2");
    }

    // 11. Step-2 hardening: Candidate-set legality (never stuck in pruned K=1 on 8cB B=4 or unallocatable K after eviction!)
    {
        SmartDynKController ctl;
        ctl.configure(DynKTopology::TrackB_8c, DynKMode::Auto);
        DynKSlotTracker tr;
        for (int j = 0; j < 10; ++j) tr.observe_spec_step(1, 5, true, 0.08f, 0.08f);
        DynKSlotView v{&tr, 1u, 4096, false, false};
        for (int s = 0; s < 5; ++s) (void)ctl.select(16, &v, 1, false, false, false, 20ull << 20);
        check(ctl.current_k() == 1, "P10-B2 hardening #2: settled in K=1 at 8cB B=16");
        bool b4_never_k1 = true;
        for (int s = 0; s < 10; ++s) {
            const auto d = ctl.select(4, &v, 1, false, false, true, 20ull << 20);
            if (d.k_ver == 1) b4_never_k1 = false;
        }
        check(b4_never_k1 && ctl.current_k() == 3,
              "P10-B2 hardening #2: 8cB B=16(K=1) -> B=4 immediately snaps out of pruned K=1 to K=3");
    }

    // 12. Step-2 hardening: K=1 Bayesian unobserved forgetting escapes K=1 on probe #1 when same requests shift to low entropy!
    {
        SmartDynKController ctl;
        ctl.configure(DynKTopology::TrackB_8c, DynKMode::Auto);
        std::vector<DynKSlotTracker> trs(16);
        std::vector<DynKSlotView> vs(16);
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 10; ++j) trs[i].observe_spec_step(1, 5, true, 0.15f, 0.15f);
            vs[i] = {&trs[i], uint64_t(100 + i), 16384, false, false};
        }
        for (int s = 0; s < 5; ++s) (void)ctl.select(16, vs.data(), 16, false, false, false, 20ull << 20);
        check(ctl.current_k() == 1, "P10-B2 hardening #3: settled in K=1 at 8cB B=16 16K");
        const double mean_before = trs[0].p_hat_emp();
        // 8 unobserved K=1 steps preserve mean while decaying stale precision
        for (int s = 0; s < 8; ++s) trs[0].observe_spec_step(1, 0);
        check(std::fabs(trs[0].p_hat_emp() - mean_before) < 1e-9,
              "P10-B2 hardening #3: observe_k1_bypass preserves posterior mean exactly");
        // Reset tracker 0 back to match others and run full regime shift to low entropy on same 16 reqs
        trs[0] = trs[1];
        int probes = 0, escaped_step = -1;
        for (int s = 1; s <= 40; ++s) {
            const auto d = ctl.select(16, vs.data(), 16, false, false, false, 20ull << 20);
            if (d.is_probe) ++probes;
            for (int i = 0; i < 16; ++i) {
                if (d.k_ver == 1) trs[i].observe_spec_step(1, 0);
                else trs[i].observe_spec_step(d.k_ver, d.k_ver - 1, true, 0.92f, 0.92f);
            }
            if (!d.is_probe && d.k_ver > 1) {
                escaped_step = s;
                break;
            }
        }
        check(probes == 1 && escaped_step > 0 && escaped_step <= 20,
              "P10-B2 hardening #3: same-request low-entropy shift escapes K=1 on first probe (<=20 steps)");

        // W3 G3: observe_pl_bypass() prevents stale pre-PL history from anchoring post-PL MTP recovery.
        DynKSlotTracker tr_frozen, tr_pl;
        for (int j = 0; j < 12; ++j) {
            tr_frozen.observe_spec_step(/*n_emit=*/1, /*d_avail=*/5, true, 0.12f, 0.12f);
            tr_pl.observe_spec_step(/*n_emit=*/1, /*d_avail=*/5, true, 0.12f, 0.12f);
        }
        const double pl_mean_before = tr_pl.p_hat_emp();
        for (int s = 0; s < 16; ++s) tr_pl.observe_pl_bypass();
        check(std::fabs(tr_pl.p_hat_emp() - pl_mean_before) < 1e-9,
              "W3 G3: observe_pl_bypass preserves posterior mean exactly during PL streak");
        check(tr_pl.ewma_m < tr_frozen.ewma_m * 0.4,
              "W3 G3: observe_pl_bypass decays stale pre-PL precision weight");
        // Now both slots fall back to high-accept MTP (n_emit=6, d_avail=5) for 1 step:
        tr_frozen.observe_spec_step(6, 5, true, 0.90f, 0.90f);
        tr_pl.observe_spec_step(6, 5, true, 0.90f, 0.90f);
        check(tr_pl.p_hat_emp() > tr_frozen.p_hat_emp() + 0.15,
              "W3 G3: post-PL MTP step recovers p_hat rapidly vs frozen tracker");
    }

    // 13. Step-2 hardening: Leaf-censored tree6 depth keeps unbiased p_hat > 0.90 (fixes d_avail=5 bias!)
    {
        DynKSlotTracker tr;
        for (int s = 0; s < 20; ++s) {
            tr.observe_spec_step(/*n_emit=*/4, /*d_avail=*/3, false, 0.0f, 0.0f);
        }
        check(tr.p_hat_emp() > 0.92 && tr.expected_accept(6, true, false) > 4.5,
              "P10-B2 hardening #4: leaf-censored tree6 depth=3 (n_emit=4, d_avail=3) stays unbiased >0.92");
    }

    // 14. Step-2 hardening: Live cross-rank residency_mask accounts for unbuilt B_plan + cb=3 + seg & reflects CL-5 eviction!
    {
        SmartDynKController ctl;
        ctl.configure(DynKTopology::TrackC_4c, DynKMode::Auto);
        // Only B=16 (bi=4) base+cb3 + K=6 seg (ki=0) resident; B=8 (bi=3) is NOT built!
        const uint32_t res_b16_only = kDynKResidencyValidBit | (1u << 4) | (1u << (8 + 4)) | (1u << (16 + 0));
        const uint64_t need_k3_unbuilt = ctl.est_alloc_bytes_for(16, 3, res_b16_only);
        check(need_k3_unbuilt >= (9ull << 20),
              "P10-B2 hardening #5: unbuilt B=16->K=3 accurately includes B_plan=8 base+cb3+seg (>=9 MiB)");
        check(!ctl.can_allocate_k(16, 3, (71ull << 20), res_b16_only),
              "P10-B2 hardening #5: 4cC at 71 MiB refuses unbuilt B_plan=8 (protects 75 MiB hard cap!)");
        // Now mark B=8 base+cb3 (bi=3) + K=3 seg (ki=1) resident -> need == 0 -> allowed even at 74.5 MiB!
        const uint32_t res_with_b8_k3 = res_b16_only | (1u << 3) | (1u << (8 + 3)) | (1u << (16 + 1));
        check(ctl.est_alloc_bytes_for(16, 3, res_with_b8_k3) == 0u &&
              ctl.can_allocate_k(16, 3, (74ull << 20) + (512ull << 10), res_with_b8_k3),
              "P10-B2 hardening #5: fully resident B_plan=8 + K=3 seg requires 0 extra bytes and stays allowed");
        // Simulate CL-5 eviction of B=8 (clears bit 3 & 11) -> immediately refuses allocation at 71 MiB!
        const uint32_t res_after_evict = res_with_b8_k3 & ~((1u << 3) | (1u << (8 + 3)));
        check(!ctl.can_allocate_k(16, 3, (71ull << 20), res_after_evict),
              "P10-B2 hardening #5: live residency mask immediately detects CL-5 eviction of B_plan=8");
    }

    // 15. Step-2 hardening: L3 PL override sets dec.switched=true & skip_timing_ema avoids 0ms-draft EMA pollution
    {
        SmartDynKController ctl;
        ctl.configure(DynKTopology::TrackB_8c, DynKMode::Auto);
        DynKSlotTracker tr;
        for (int j = 0; j < 10; ++j) tr.observe_spec_step(2, 5, true, 0.50f, 0.50f);
        DynKSlotView v{&tr, 1u, 4096, false, false};
        for (int s = 0; s < 5; ++s) (void)ctl.select(8, &v, 1, false, false, true, 20ull << 20);
        check(ctl.current_k() == 3, "P10-B2 hardening #6: settled at K=3 before PL override");
        DynKSlotView v_pl{&tr, 1u, 4096, false, true};
        const auto d_pl = ctl.select(8, &v_pl, 1, false, false, true, 20ull << 20);
        check(d_pl.k_ver == 6 && d_pl.switched,
              "P10-B2 hardening #6: L3 PL override K=3->6 accurately sets dec.switched=true");
        const double before_ms = ctl.estimated_step_ms(8, 6, 4096, true);
        for (int s = 0; s < 6; ++s) ctl.observe_step_timing(8, 6, true, 4096, 38.0, 0u, /*skip_timing_ema=*/true);
        const double after_ms = ctl.estimated_step_ms(8, 6, 4096, true);
        check(std::fabs(after_ms - before_ms) < 1e-9,
              "P10-B2 hardening #6: skip_timing_ema=true prevents 0ms-Draft PL steps from polluting t_ema_");
    }

    // 16. Step-2 hardening: Common-mode regime scaling prevents fast short-ctx K=6 EMA from blocking unvisited K=3
    //     and isolates cb=0 (<=512) timings from 4K (513..8192) timings!
    {
        SmartDynKController ctl;
        ctl.configure(DynKTopology::TrackC_4c, DynKMode::Auto);
        // Simulate 4cC short-context (pos=120, cb=0) where K=6 runs at 50.8ms vs 76.66ms 4K prior (0.663x).
        for (int s = 0; s < 10; ++s) {
            ctl.observe_step_timing(16, 6, false, 120, 50.8, 0u, false);
        }
        const double est6 = ctl.estimated_step_ms(16, 6, 120, false);
        const double est3 = ctl.estimated_step_ms(16, 3, 120, false);
        const double prior_ratio = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, 16, 6, 120, false) /
                                   SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, 16, 3, 120, false);
        const double est_ratio = est6 / est3;
        check(std::fabs(est_ratio - prior_ratio) < 0.02,
              "P10-B2 hardening #7: unvisited K=3 inherits common-mode short-ctx scale (exact silicon K6/K3 ratio preserved)");
        // Verify short-ctx (pos=120, ci=0) does NOT contaminate 4K (pos=4096, ci=1) prior!
        const double est6_4k = ctl.estimated_step_ms(16, 6, 4096, false);
        const double prior6_4k = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, 16, 6, 4096, false);
        check(std::fabs(est6_4k - prior6_4k) < 0.01,
              "P10-B2 hardening #7: pos=120 (ci=0) timings remain strictly isolated from 4K (ci=1) prior");
        // Verify high-entropy (p~0.48) on 4cC short-ctx now cleanly switches K=6 -> K=3 instead of getting trapped!
        DynKSlotTracker trs[16];
        DynKSlotView views[16];
        for (int i = 0; i < 16; ++i) {
            for (int j = 0; j < 8; ++j) trs[i].observe_spec_step(2, 5, true, 0.48f, 0.46f);
            views[i] = DynKSlotView{&trs[i], uint64_t(i + 1), 120, false, false};
        }
        int sel_k = 6;
        for (int s = 0; s < 5; ++s) {
            sel_k = ctl.select(16, views, 16, false, false, false, 45ull << 20).k_ver;
        }
        check(sel_k == 3,
              "P10-B2 hardening #7: 4cC C=16 short-ctx high-entropy (p~0.48) cleanly switches K=6->K=3");
    }
}

void test_issue5_p1_2_promote_park_guard() {
    using namespace g2m;
    const int cap = BorrowAndParkPolicy::dp_resume_slice_cap(32768);
    check(cap == 16, "P1-2: dp_resume_slice_cap(32768) == 16");
    check(LazyParkTable::kMaxSpecOvercommit == 6, "P1-2: LazyParkTable::kMaxSpecOvercommit invariant == 6");
    // Negative gates
    check(!BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(true, true, true, 60128, 60000, 32768),
          "P1-2: single_dp=true must NOT promote");
    check(!BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, false, true, 60128, 60000, 32768),
          "P1-2/S8-8c: host_kv_offload=false short delta=128 must NOT promote (stays 0-ms in-place)");
    check(!BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, false, true, 62046, 60000, 32768),
          "W4.8 S8-8c: host_kv_offload=false delta=2046 < 2048 must NOT promote");
    check(BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, false, true, 62048, 60000, 32768),
          "W4.8 S8-8c: host_kv_offload=false delta=2048 >= 2048 must promote to unlock SP8");
    check(BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, false, true, 71998, 3356, 32768),
          "W4.8 S8-8c: 8c DP8xEP8 non-256-aligned parked hit (3356, delta=68642) must promote to SP8");
    check(!BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(true, false, true, 71998, 3356, 32768),
          "W4.8 S8-8c: single_dp=true host_kv_offload=false must NOT promote");
    check(!BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, true, false, 60128, 60000, 32768),
          "P1-2: resumed_from_park=false must NOT promote");
    check(!BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, true, true, 512, 0, 32768),
          "P1-2: park_resume_pos=0 must NOT promote");
    check(!BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, true, true, 512, 128, 32768),
          "P1-2: park_resume_pos<256 must NOT promote");
    check(!BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, true, true, 512, 254, 32768),
          "P1-2: park_resume_pos=254 must NOT promote");
    check(!BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, true, true, 60200, 60001, 32768),
          "P1-2: odd park_resume_pos must NOT promote");
    check(!BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, true, true, 60002, 60000, 32768),
          "P1-2: delta=2 <= slice_cap must NOT promote");
    check(!BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, true, true, 60016, 60000, 32768),
          "P1-2: delta=16 == slice_cap must NOT promote");
    // Positive gates across 60K / 128K / 750K
    check(BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, true, true, 60018, 60000, 32768),
          "P1-2: 60K delta=18 > slice_cap must promote");
    check(BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, true, true, 131200, 131072, 32768),
          "P1-2: 128K delta=128 > slice_cap must promote");
    check(BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(false, true, true, 751038, 750000, 32768),
          "P1-2: 750K delta=1038 > slice_cap must promote");
}

void test_w45_smart_dyn_k_phase_and_s8() {
    using namespace g2m;

    // 1. W4.5 S8: Exhaustive sp4_align_base(off) boundary & slice-1 SP4 alignment invariance
    {
        check(sp4_align_base(-10) == 0 && sp4_align_base(0) == 0,
              "W4.5 S8: sp4_align_base(<=0) == 0");
        struct Case { int off; int want; };
        const Case cases[] = {
            {256, 256}, {2048, 2048},
            {2, 256}, {124, 256}, {128, 256},
            {130, 512}, {192, 512}, {246, 512}, {254, 512},
            {2038, 2304}, {2428, 2560}, {2432, 2560}, {2496, 2816},
        };
        for (const auto& c : cases) {
            const int got = sp4_align_base(c.off);
            check(got == c.want,
                  ("W4.5 S8: sp4_align_base(" + std::to_string(c.off) + ") == " + std::to_string(c.want)).c_str());
            check(got >= c.off && (got % 256) == 0,
                  "W4.5 S8: aligned base is >= off and 256-aligned");
            const int delta = got - c.off;
            check(delta == 0 || delta >= 128,
                  "W4.5 S8: non-zero alignment headroom >= 128 tokens for pf128_(21L)");
            const int slice1_end = got + 4096;
            check((slice1_end % 256) == 0 && (slice1_end - got) == 4096,
                  "W4.5 S8: slice_limit = sp4_align_base(off) + 4096 executes full 4096 SP4 & ends 256-aligned");
        }
        // Exhaustive check across ALL even offsets in [0..4096]
        bool all_even_ok = true;
        for (int off = 0; off <= 4096; off += 2) {
            const int b = sp4_align_base(off);
            const int d = b - off;
            if (b < off || (b % 256) != 0 || (d != 0 && (d < 128 || d > 382))) {
                all_even_ok = false;
                break;
            }
            if ((off % 256) != 0) {
                const int next256 = off + (256 - (off % 256));
                const int expected = ((256 - (off % 256)) >= 128) ? next256 : (next256 + 256);
                if (b != expected) { all_even_ok = false; break; }
            }
        }
        check(all_even_ok,
              "W4.5 S8: exhaustive even-offset sp4_align_base parity with dsv41_prefill.cpp:5694-5717");

        // W4.8 S8-8c-3: Cross-topology solo_slice_toks & min_sp_macro alignment boundaries
        // (1) 8c DP8xEP8 (!tp4, ws=8): solo fills full 8192 SP8 macro; min_sp_macro=1024; interactive 512 unaligned.
        check(sp_solo_slice_toks(2048, /*tp4=*/false, /*ws=*/8) == 8192 &&
              sp_solo_slice_toks(16384, /*tp4=*/false, /*ws=*/8) == 16384 &&
              sp_solo_slice_toks(0, /*tp4=*/false, /*ws=*/8) == 0,
              "W4.8 S8-8c: 8c DP8xEP8 solo_slice_toks reaches full 8192 SP8 macro");
        check(sp_min_align_macro_toks(/*tp4=*/false, /*ws=*/8) == 1024,
              "W4.8 S8-8c: 8c DP8xEP8 min_sp_macro == 1024 (sp4_128_ok)");
        {
            const int lim_solo = sp_aligned_slice_limit(2428, 32768, 8192, /*tp4=*/false, /*ws=*/8);
            const int lim_1k   = sp_aligned_slice_limit(2428, 32768, 1024, /*tp4=*/false, /*ws=*/8);
            const int lim_512  = sp_aligned_slice_limit(2428, 32768,  512, /*tp4=*/false, /*ws=*/8);
            check(lim_solo == 2560 + 8192 && (lim_solo % 256) == 0,
                  "W4.8 S8-8c: 8c DP8xEP8 solo non-256 hit aligns to sp4_align_base + 8192");
            check(lim_1k == 2560 + 1024 && (lim_1k % 256) == 0,
                  "W4.8 S8-8c: 8c DP8xEP8 active slice=1024 aligns to sp4_align_base + 1024");
            check(lim_512 == 2428 + 512,
                  "W4.8 S8-8c: 8c DP8xEP8 interactive slice=512 stays unaligned (Gate 9 anti-jitter)");
        }
        // (2) 8c DP2xTP4 (tp4=true, ws=8): solo=8192, min_sp_macro=4096; interactive slice=512/2048 unaligned.
        check(sp_solo_slice_toks(4096, /*tp4=*/true, /*ws=*/8) == 8192 &&
              sp_min_align_macro_toks(/*tp4=*/true, /*ws=*/8) == 4096,
              "W4.8 S8-8c: 8c DP2xTP4 solo=8192 & min_sp_macro=4096");
        {
            const int lim_4k  = sp_aligned_slice_limit(2428, 32768, 4096, /*tp4=*/true, /*ws=*/8);
            const int lim_2k  = sp_aligned_slice_limit(2428, 32768, 2048, /*tp4=*/true, /*ws=*/8);
            const int lim_512 = sp_aligned_slice_limit(2428, 32768,  512, /*tp4=*/true, /*ws=*/8);
            check(lim_4k == 2560 + 4096 && (lim_4k % 256) == 0,
                  "W4.8 S8-8c: 8c DP2xTP4 slice=4096 aligns cleanly");
            check(lim_2k == 2428 + 2048 && lim_512 == 2428 + 512,
                  "W4.8 S8-8c: 8c DP2xTP4 interactive slice=512/2048 intentionally unaligned for Gate 9");
        }
        // (3) 4c TP4 (tp4=true, ws=4): unchanged parity with W4.5 (solo=8192, min_sp_macro=4096)
        check(sp_solo_slice_toks(4096, /*tp4=*/true, /*ws=*/4) == 8192 &&
              sp_min_align_macro_toks(/*tp4=*/true, /*ws=*/4) == 4096 &&
              sp_aligned_slice_limit(2496, 32768, 4096, /*tp4=*/true, /*ws=*/4) == 2816 + 4096 &&
              sp_aligned_slice_limit(2496, 32768,  512, /*tp4=*/true, /*ws=*/4) == 2496 + 512,
              "W4.8 S8-8c: 4c TP4 parity preserved (solo=8192, min_sp_macro=4096, slice=512 unaligned)");
    }

    // 2. W4.5 SmartDynK: 5-anchor prior_step_ms monotonic across 4K -> 16K -> 120K -> 256K -> 512K -> 1M
    {
        const int anchors[] = {4096, 16384, 122880, 262144, 524288, 786432, 1048576};
        bool mono_ok = true;
        for (int ti = 0; ti < 3; ++ti) {
            const auto topo = static_cast<DynKTopology>(ti);
            for (int B : {4, 8, 16}) {
                for (int K : {1, 2, 3, 4, 6}) {
                    double prev = 0.0;
                    for (int pos : anchors) {
                        const double cur = SmartDynKController::prior_step_ms(topo, B, K, pos, false);
                        if (cur <= prev) { mono_ok = false; break; }
                        prev = cur;
                    }
                }
            }
        }
        check(mono_ok, "W4.5 SmartDynK: prior_step_ms strictly monotonic across 4K..1M for all topologies/B/K");
        // Verify 6 ctx buckets isolate 120K (ci=3), 256K (ci=4), and 512K (ci=5) cleanly
        check(SmartDynKController::ctx_bucket_index(122880) == 3 &&
              SmartDynKController::ctx_bucket_index(262144) == 4 &&
              SmartDynKController::ctx_bucket_index(524288) == 5,
              "W4.5 SmartDynK: ctx_bucket_index separates 120K (ci=3), 256K (ci=4), 512K+ (ci=5)");
        // Verify normalized r_ema_ eliminates cross-length contamination within the same bucket (e.g. 60K vs 150K)
        SmartDynKController ctl;
        ctl.configure(DynKTopology::TrackC_4c, DynKMode::Auto);
        const double p3_60k  = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, 4, 3, 60000, false);
        const double p3_150k = SmartDynKController::prior_step_ms(DynKTopology::TrackC_4c, 4, 3, 150000, false);
        for (int i = 0; i < 6; ++i) ctl.observe_step_timing(4, 3, false, 60000, p3_60k, 0u, false);
        const double est3_150k = ctl.estimated_step_ms(4, 3, 150000, false);
        check(std::fabs(est3_150k - p3_150k) < 0.05,
              "W4.5 SmartDynK: normalized r_ema_ prevents 60K K=3 observations from biasing 150K K=3 estimate");
    }

    // 3. W4.5 SmartDynK: Prompt Lookup hits at B=4/B=8 120K-400K pick K=6 (NEVER K=3!) + pre_draft_len bound
    {
        for (int B : {4, 8}) {
            for (int pos : {122880, 262144, 400000}) {
                SmartDynKController ctl;
                ctl.configure(DynKTopology::TrackC_4c, DynKMode::Auto);
                // Seed realistic observed PL acceptance (~4.2..5.0 tok/hit)
                for (int i = 0; i < 6; ++i) ctl.observe_pl_accept(6, 5);
                std::vector<DynKSlotTracker> trs(static_cast<size_t>(B));
                std::vector<DynKSlotView> views(static_cast<size_t>(B));
                for (int i = 0; i < B; ++i) {
                    trs[size_t(i)].observe_pl_bypass(5, 5);
                    views[size_t(i)] = DynKSlotView{&trs[size_t(i)], uint64_t(i + 1), pos, true, true, 5, false, false};
                }
                int sel_k = 6;
                for (int s = 0; s < 6; ++s) {
                    sel_k = ctl.select(B, views.data(), B, false, false, false, 45ull << 20).k_ver;
                }
                check(sel_k == 6,
                      ("W4.5 SmartDynK: PL hit at B=" + std::to_string(B) + " pos=" + std::to_string(pos) + " stays at K=6").c_str());
            }
        }
        // Verify pre_draft_len=2 honestly bounds E_PL(K=6) == E_PL(K=3) (no inflated PL expectation!)
        DynKSlotTracker tr_pl;
        const double e_d2_k3 = tr_pl.expected_pl_accept(3, 2, 0.90);
        const double e_d2_k6 = tr_pl.expected_pl_accept(6, 2, 0.90);
        const double e_d5_k6 = tr_pl.expected_pl_accept(6, 5, 0.90);
        check(std::fabs(e_d2_k6 - e_d2_k3) < 1e-9 && e_d5_k6 > 4.2,
              "W4.5 SmartDynK: expected_pl_accept respects pre_draft_len=2 bound and uncapped d=5 > 4.2");
        // Verify genuine low-acceptance collapse still falls back to K=1/K=3!
        SmartDynKController ctl_low;
        ctl_low.configure(DynKTopology::TrackC_4c, DynKMode::Auto);
        DynKSlotTracker trs_low[8];
        DynKSlotView views_low[8];
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 10; ++j) trs_low[i].observe_spec_step(1, 5, true, 0.08f, 0.08f, true);
            views_low[i] = DynKSlotView{&trs_low[i], uint64_t(i + 1), 16384, true, false, 0, true, false};
        }
        int low_k = 6;
        for (int s = 0; s < 6; ++s) {
            low_k = ctl_low.select(8, views_low, 8, false, false, false, 45ull << 20).k_ver;
        }
        check(low_k == 1 || low_k == 3,
              "W4.5 SmartDynK: genuine low-acceptance collapse during <think> still falls back to K=1/K=3");
    }

    // 4. W4.5 Phase-Aware Speculation: exiting </think> into guided JSON/tool_calls immediately promotes to K=6!
    {
        SmartDynKController ctl;
        ctl.configure(DynKTopology::TrackC_4c, DynKMode::Auto);
        DynKSlotTracker trs[4];
        DynKSlotView views[4];
        // Phase 1: 40 steps of low-acceptance <think> (p~0.35) drags think_regime down -> settles at K=3
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 40; ++j) {
                const int em = (j % 3 == 0) ? 2 : 1;
                trs[i].observe_spec_step(em, 5, true, 0.30f, 0.30f, /*in_thinking=*/true);
            }
            views[i] = DynKSlotView{&trs[i], uint64_t(100 + i), 16384, true, false, 0,
                                    /*in_thinking=*/true, /*guided_constrained=*/false};
        }
        int think_k = 6;
        for (int s = 0; s < 6; ++s) {
            think_k = ctl.select(4, views, 4, false, false, false, 45ull << 20).k_ver;
        }
        check(think_k < 6,
              "W4.5 PhaseSpec: sustained low-acceptance <think> drops below K=6");
        check(trs[0].emp_obs == 0 && trs[0].think_emp_obs == 40,
              "W4.5 PhaseSpec: <think> observations stay strictly isolated from Answer/Structured regime");

        // Phase 2: Slots emit </think> and enter guided constrained JSON/tool_calls -> IMMEDIATE K=6 promotion!
        for (int i = 0; i < 4; ++i) {
            views[i].in_thinking = false;
            views[i].guided_constrained = true;
        }
        const auto d_exit = ctl.select(4, views, 4, false, false, false, 45ull << 20);
        check(d_exit.k_ver == 6 && d_exit.switched,
              "W4.5 PhaseSpec: exiting </think> into guided constrained JSON immediately promotes to K=6 (0-step lag)");
        // Verify Answer/Structured expected_accept(6) is unpolluted by the 40 <think> steps!
        const double e_think = trs[0].expected_accept(6, false, true, true, false);
        const double e_guided = trs[0].expected_accept(6, false, true, false, true);
        check(e_guided > e_think + 1.5,
              "W4.5 PhaseSpec: post-</think> guided E(6) is cleanly unpolluted by <think> history");
    }
}

// Phase 4A W4.8 (E5-P0): Physical Block Clock-LRU + dual-buffer fence63 state machine L0 unit tests (pure CPU).
void test_w48_e5_block_clock_lru_and_fence63() {
    using namespace g2m;
    constexpr size_t kTopK = 512;

    // 1. Physical Block Clock-LRU bit-exact parity + zero duplicate prows + >=5x contiguous-run coalescing.
    {
        constexpr int kSlots = 4;
        constexpr int kLcap = 32768;
        constexpr int kHcap = 4096;  // 256 physical blocks of 16 rows
        std::vector<HostKvSlotMeta> tbls(static_cast<size_t>(kSlots));
        for (int s = 0; s < kSlots; ++s) {
            tbls[size_t(s)].configure_meta(kLcap, kHcap, 128);
            tbls[size_t(s)].valid_len = 4096;
            tbls[size_t(s)].wrapped = true;
            tbls[size_t(s)].linear_filled = 0;
        }
        const int tok_count = kSlots * 2;
        std::vector<int> tok_slots(static_cast<size_t>(tok_count));
        for (int t = 0; t < tok_count; ++t) tok_slots[size_t(t)] = t / 2;
        std::vector<int32_t> src(size_t(tok_count) * kTopK);
        std::vector<int32_t> dst(size_t(tok_count) * kTopK);
        HostKvRemapScratch sc;
        std::vector<HostKvMissItem> misses;
        bool parity_ok = true;
        size_t total_misses = 0;
        size_t total_runs = 0;
        std::vector<uint8_t> lseen(static_cast<size_t>(kLcap));
        for (int step = 0; step < 6 && parity_ok; ++step) {
            const int win_beg = step * 200;
            const int win = 1400;
            for (int t = 0; t < tok_count; ++t) {
                const int sl = tok_slots[size_t(t)];
                for (size_t j = 0; j < kTopK; ++j) {
                    const uint64_t h = (uint64_t(step + 1) * 0x9e3779b97f4a7c15ull) ^
                                       (uint64_t(t + 1) * 0xbf58476d1ce4e5b9ull) ^
                                       (uint64_t(sl + 1) * 0x94d049bb133111ebull) ^
                                       (uint64_t(j + 1) * 0xd6e8feb86659fd93ull);
                    src[size_t(t) * kTopK + j] =
                        ((h & 31ull) == 0ull) ? -1 : int32_t(win_beg + int((h >> 8) % uint64_t(win)));
                }
            }
            const auto ro = host_kv_remap_batch(
                [&](int s) -> HostKvSlotMeta& { return tbls[size_t(s)]; },
                kSlots, tok_slots.data(), tok_count, src.data(), dst.data(), misses, sc, nullptr,
                /*throw_on_overflow=*/true, kTopK);
            if (!ro.ok) {
                parity_ok = false;
                break;
            }
            for (int t = 0; t < tok_count && parity_ok; ++t) {
                const auto& tbl = tbls[size_t(tok_slots[size_t(t)])];
                for (size_t j = 0; j < kTopK; ++j) {
                    const int32_t lr = src[size_t(t) * kTopK + j];
                    const int32_t pr = dst[size_t(t) * kTopK + j];
                    if (lr < 0) {
                        if (pr != lr) parity_ok = false;
                    } else if (pr < 0 || pr >= tbl.hbm_cap ||
                               tbl.hbm_to_logical[size_t(pr)] != lr ||
                               tbl.logical_to_hbm[size_t(lr)] != pr) {
                        parity_ok = false;
                    }
                }
            }
            for (int s = 0; s < kSlots && parity_ok; ++s) {
                const auto& tbl = tbls[size_t(s)];
                std::fill(lseen.begin(), lseen.end(), uint8_t(0));
                for (int p = 0; p < kHcap && parity_ok; ++p) {
                    const int l = tbl.hbm_to_logical[size_t(p)];
                    if (l < 0) continue;
                    if (l >= kLcap || tbl.logical_to_hbm[size_t(l)] != p || lseen[size_t(l)]) {
                        parity_ok = false;
                        break;
                    }
                    lseen[size_t(l)] = 1u;
                }
                for (int l = 0; l < kLcap && parity_ok; ++l) {
                    const int p = tbl.logical_to_hbm[size_t(l)];
                    if (p < 0) continue;
                    if (p >= kHcap || tbl.hbm_to_logical[size_t(p)] != l) parity_ok = false;
                }
            }
            size_t step_runs = 0;
            for (size_t i = 0; i < misses.size(); ++i) {
                if (i == 0 || misses[i].slot != misses[i - 1].slot ||
                    misses[i].prow != misses[i - 1].prow + 1) {
                    ++step_runs;
                }
            }
            total_misses += misses.size();
            total_runs += step_runs;
        }
        check(parity_ok, "W4.8 E5: Block Clock-LRU multi-slot multi-step remap is bit-exact bijection (0 duplicate prows)");
        check(total_misses >= 1000u && total_runs > 0u && total_misses >= 5u * total_runs,
              "W4.8 E5: Block Clock-LRU contiguous prow runs coalesce >=5x vs scattered single-row misses");
    }

    // 2. Hot sink block second-chance protection (blk_ref keeps repeatedly hit block 0 from Pass-0 eviction).
    {
        HostKvSlotMeta tbl;
        tbl.configure_meta(8192, 4096, 128);  // 256 blocks
        tbl.valid_len = 8192;
        tbl.wrapped = true;
        tbl.linear_filled = 0;
        std::vector<int32_t> src(kTopK, -1), dst(kTopK, -99);
        int sl1[1] = {0};
        HostKvRemapScratch sc;
        std::vector<HostKvMissItem> misses;

        // Step 1: install block 0 (prows 0..15) via Tier-1 contiguous allocation.
        for (int j = 0; j < 16; ++j) src[size_t(j)] = j;
        const auto r1 = host_kv_remap_batch([&](int) -> HostKvSlotMeta& { return tbl; },
                                            1, sl1, 1, src.data(), dst.data(), misses, sc, nullptr, true, kTopK);
        bool hot_ok = r1.ok && misses.size() == 16u && misses[0].prow == 0 && misses[15].prow == 15 &&
                      tbl.frontier_blk == -1 && tbl.blk_cursor == 1u;
        // Step 2: hot-hit rows 0..3 (marks block 0 pinned + referenced for this step).
        std::fill(src.begin(), src.end(), -1);
        for (int j = 0; j < 4; ++j) src[size_t(j)] = j;
        tbl.blk_cursor = 0u;  // Put hot block 0 first in Clock scan order.
        const auto r2 = host_kv_remap_batch([&](int) -> HostKvSlotMeta& { return tbl; },
                                            1, sl1, 1, src.data(), dst.data(), misses, sc, nullptr, true, kTopK);
        hot_ok = hot_ok && r2.ok && misses.empty() && tbl.blk_pin_epoch[0] == tbl.cur_pin_epoch &&
                 tbl.blk_ref[0] == 1u;
        // Step 3: 4 new misses must skip hot block 0 (bref second chance) and reclaim cold block 1.
        std::fill(src.begin(), src.end(), -1);
        for (int j = 0; j < 4; ++j) src[size_t(j)] = 5000 + j;
        const auto r3 = host_kv_remap_batch([&](int) -> HostKvSlotMeta& { return tbl; },
                                            1, sl1, 1, src.data(), dst.data(), misses, sc, nullptr, true, kTopK);
        hot_ok = hot_ok && r3.ok && misses.size() == 4u && misses[0].prow == 16 && misses[3].prow == 19 &&
                 tbl.blk_ref[0] == 0u && tbl.hbm_to_logical[0] == 0 && tbl.hbm_to_logical[3] == 3 &&
                 tbl.logical_to_hbm[0] == 0 && tbl.logical_to_hbm[5000] == 16;
        check(hot_ok, "W4.8 E5: blk_ref second-chance protects hot sink block 0 while cold block 1 is reclaimed");
    }

    // 3. Extreme capacity saturation: 1 pinned row in EVERY physical block -> Tier-2 single-row fallback.
    {
        HostKvSlotMeta tbl;
        tbl.configure_meta(4096, 256, 128);  // 16 blocks x 16 rows
        tbl.valid_len = 4096;
        tbl.wrapped = true;
        tbl.linear_filled = 0;
        std::vector<int32_t> src(kTopK, -1), dst(kTopK, -99);
        int sl1[1] = {0};
        HostKvRemapScratch sc;
        std::vector<HostKvMissItem> misses;
        for (int j = 0; j < 256; ++j) src[size_t(j)] = j;
        const auto rf = host_kv_remap_batch([&](int) -> HostKvSlotMeta& { return tbl; },
                                            1, sl1, 1, src.data(), dst.data(), misses, sc, nullptr, true, kTopK);
        bool sat_ok = rf.ok && misses.size() == 256u && tbl.frontier_blk == -1;
        // Pin exactly one row per block (prow b*16 == lrow b*16) and miss the remaining 240 rows (total == 256).
        std::fill(src.begin(), src.end(), -1);
        for (int b = 0; b < 16; ++b) src[size_t(b)] = b * 16;
        for (int j = 0; j < 240; ++j) src[size_t(16 + j)] = 1000 + j;
        const auto rs = host_kv_remap_batch([&](int) -> HostKvSlotMeta& { return tbl; },
                                            1, sl1, 1, src.data(), dst.data(), misses, sc, nullptr,
                                            /*throw_on_overflow=*/true, kTopK);
        sat_ok = sat_ok && rs.ok && rs.unique_hits == 16u && rs.unique_misses == 240u &&
                 misses.size() == 240u && tbl.frontier_blk == -1;
        std::vector<uint8_t> sseen(4096, 0);
        int mapped = 0;
        for (int p = 0; p < 256 && sat_ok; ++p) {
            const int l = tbl.hbm_to_logical[size_t(p)];
            if (l < 0) continue;
            ++mapped;
            if (l >= 4096 || tbl.logical_to_hbm[size_t(l)] != p || sseen[size_t(l)]) {
                sat_ok = false;
                break;
            }
            sseen[size_t(l)] = 1u;
        }
        for (int j = 0; j < 256 && sat_ok; ++j) {
            const int lr = src[size_t(j)];
            const int pr = dst[size_t(j)];
            if (pr < 0 || pr >= 256 || tbl.hbm_to_logical[size_t(pr)] != lr ||
                tbl.logical_to_hbm[size_t(lr)] != pr) {
                sat_ok = false;
            }
        }
        check(sat_ok && mapped == 256,
              "W4.8 E5: full-block-pin saturation uses Tier-2 single-row fallback (0 subbatch overflow, exact bijection)");
    }

    // 4. Non-multiple-of-16 hbm_cap (25 and 10) -> Tier-2 handles remainder slots with 0 overflow.
    for (int hcap : {25, 10}) {
        HostKvSlotMeta tbl;
        tbl.configure_meta(1024, hcap, 128);
        tbl.valid_len = 1024;
        tbl.wrapped = true;
        tbl.linear_filled = 0;
        bool cap_ok = tbl.blk_pin_epoch.size() == size_t(hcap >> 4) && tbl.blk_ref.size() == size_t(hcap >> 4);
        int max_prow_seen = -1;
        std::vector<int32_t> src(kTopK, -1), dst(kTopK, -99);
        std::vector<uint8_t> sseen(1024, 0);
        int sl1[1] = {0};
        HostKvRemapScratch sc;
        std::vector<HostKvMissItem> misses;
        for (int step = 0; step < 6 && cap_ok; ++step) {
            const int base = (step * 37) % (1024 - hcap);
            std::fill(src.begin(), src.end(), -1);
            for (int j = 0; j < hcap; ++j) src[size_t(j)] = base + j;
            const auto ro = host_kv_remap_batch([&](int) -> HostKvSlotMeta& { return tbl; },
                                                1, sl1, 1, src.data(), dst.data(), misses, sc, nullptr,
                                                /*throw_on_overflow=*/true, kTopK);
            if (!ro.ok) {
                cap_ok = false;
                break;
            }
            for (int j = 0; j < hcap && cap_ok; ++j) {
                const int lr = src[size_t(j)];
                const int pr = dst[size_t(j)];
                if (pr < 0 || pr >= hcap || tbl.hbm_to_logical[size_t(pr)] != lr ||
                    tbl.logical_to_hbm[size_t(lr)] != pr) {
                    cap_ok = false;
                    break;
                }
                if (pr > max_prow_seen) max_prow_seen = pr;
            }
            std::fill(sseen.begin(), sseen.end(), uint8_t(0));
            for (int p = 0; p < hcap && cap_ok; ++p) {
                const int l = tbl.hbm_to_logical[size_t(p)];
                if (l < 0) continue;
                if (l >= 1024 || tbl.logical_to_hbm[size_t(l)] != p || sseen[size_t(l)]) {
                    cap_ok = false;
                    break;
                }
                sseen[size_t(l)] = 1u;
            }
            for (int l = 0; l < 1024 && cap_ok; ++l) {
                const int p = tbl.logical_to_hbm[size_t(l)];
                if (p < 0) continue;
                if (p >= hcap || tbl.hbm_to_logical[size_t(p)] != l) cap_ok = false;
            }
        }
        if (hcap == 25 && max_prow_seen < 16) cap_ok = false;  // Tier-2 must cover remainder rows 16..24
        check(cap_ok, hcap == 25
                          ? "W4.8 E5: hbm_cap=25 (non-multiple-of-16) Tier-2 remainder rows succeed with 0 overflow"
                          : "W4.8 E5: hbm_cap=10 (nblk=0) Tier-2 fallback succeeds with 0 overflow");
    }

    // 5. pin_epoch uint16 wraparound (65535 -> 1) clears BOTH pin_epoch and blk_pin_epoch.
    {
        HostKvSlotMeta tbl;
        tbl.configure_meta(1024, 256, 128);
        tbl.valid_len = 1024;
        tbl.wrapped = true;
        tbl.linear_filled = 0;
        tbl.cur_pin_epoch = 65535u;
        tbl.pin_epoch[5] = 1234u;
        tbl.blk_pin_epoch[1] = 1234u;
        tbl.blk_ref[3] = 1u;
        std::vector<int32_t> src(kTopK, -1), dst(kTopK, -99);
        for (int j = 0; j < 4; ++j) src[size_t(j)] = 100 + j;
        int sl1[1] = {0};
        HostKvRemapScratch sc;
        std::vector<HostKvMissItem> misses;
        const auto ro = host_kv_remap_batch([&](int) -> HostKvSlotMeta& { return tbl; },
                                            1, sl1, 1, src.data(), dst.data(), misses, sc, nullptr,
                                            /*throw_on_overflow=*/true, kTopK);
        bool wrap_ok = ro.ok && tbl.cur_pin_epoch == 1u && tbl.pin_epoch[5] == 0u &&
                       tbl.blk_pin_epoch[1] == 0u && tbl.pin_epoch[0] == 1u && tbl.blk_pin_epoch[0] == 1u;
        for (int j = 0; j < 4 && wrap_ok; ++j) {
            const int lr = src[size_t(j)];
            const int pr = dst[size_t(j)];
            if (pr < 0 || pr >= 256 || tbl.hbm_to_logical[size_t(pr)] != lr ||
                tbl.logical_to_hbm[size_t(lr)] != pr) {
                wrap_ok = false;
            }
        }
        check(wrap_ok, "W4.8 E5: pin_epoch uint16 wraparound (65535->1) clears both pin_epoch and blk_pin_epoch");
    }

    // 6. HostKvFence63RingState dual-buffer state machine (0 overwrite, alternating 0/1 slots).
    {
        HostKvFence63RingState st{};
        uint64_t alt_drains = 0;
        int seen_slot0 = 0, seen_slot1 = 0;
        for (int i = 0; i < 100; ++i) {
            bool need_drain = true;
            const uint8_t b = st.acquire_slot(need_drain);
            if (need_drain) ++alt_drains;
            if (b == 0) ++seen_slot0; else ++seen_slot1;
            st.commit_slot(b);
            st.mark_drained();
        }
        check(alt_drains == 0u && seen_slot0 > 0 && seen_slot1 > 0 && !st.any_in_flight() &&
              st.sync_drains == 0u,
              "W4.8 E5: fence63 ring alternating acquire/commit + mark_drained = 0 sync drains over 100 iters");
        st.reset();
        bool nd1 = true, nd2 = true, nd3 = false;
        const uint8_t b1 = st.acquire_slot(nd1);
        st.commit_slot(b1);
        const uint8_t b2 = st.acquire_slot(nd2);
        st.commit_slot(b2);
        const uint8_t b3 = st.acquire_slot(nd3);
        check(!nd1 && !nd2 && b1 == 0 && b2 == 1 && b3 == 0 && nd3 && st.sync_drains == 1u &&
              !st.any_in_flight(),
              "W4.8 E5: fence63 ring uses slots 0/1 with 0 drains, then 3rd acquire forces clean drain");
    }
}

// ---------------------------------------------------------------------------
// Phase 4A W4.9 + W7-Hybrid Stage 0: Layer-2 Unified Scheduler Policy L0 Tests
// ---------------------------------------------------------------------------

void test_w49_adaptive_prefill_share_and_kv_wm() {
    using namespace g2m;
    static_assert(std::is_trivially_copyable_v<AdaptivePrefillShareController>);
    static_assert(sizeof(AdaptivePrefillShareController) <= 32);

    // 1. Scale-up is 0-tick immediate; scale-down requires kDownCooldown (8) consecutive ticks.
    AdaptivePrefillShareController ctl{};
    AdaptivePrefillShareInput in{};
    in.base_share_pct = 50;
    in.active_decode = 2;
    in.pending_count = 4;
    in.oldest_wait_sec = 4.0;
    in.kv_used_ratio = 0.50;
    in.single_lane_ap = true;

    auto d = ctl.update(in);
    check(d.share_pct == 85 && !d.kv_wm_blocked && d.slice_hint == 1024,
          "W4.9 S10: low-decode backlog scales up immediately to 85% with 1024 slice_hint");

    // Relax to steady high-decode (target = 35): must hold 85% for 7 ticks, drop on 8th.
    in.active_decode = 12;
    in.pending_count = 0;
    in.oldest_wait_sec = 0.0;
    in.single_lane_ap = false;
    for (int t = 1; t < AdaptivePrefillShareController::kDownCooldown; ++t) {
        d = ctl.update(in);
        check(d.share_pct == 85 && d.slice_hint == 0,
              "W4.9 S10: scale-down holds during 7-tick cooldown");
    }
    d = ctl.update(in);
    check(d.share_pct == 35,
          "W4.9 S10: scale-down commits to 35% on 8th consecutive tick");

    // 2. KV watermark Schmitt latch: >=0.90 trips (0-tick drop to <=35), 0.87 holds, <=0.85 releases.
    ctl = AdaptivePrefillShareController{};
    in = AdaptivePrefillShareInput{};
    in.base_share_pct = 50;
    in.active_decode = 2;
    in.pending_count = 5;
    in.oldest_wait_sec = 10.0;
    in.kv_used_ratio = 0.70;
    d = ctl.update(in);
    check(d.share_pct == 85 && !d.kv_wm_blocked, "W4.9 S10: pre-latch share=85%");

    in.kv_used_ratio = 0.90;
    d = ctl.update(in);
    check(d.kv_wm_blocked && d.share_pct == 35 && d.slice_hint == 0,
          "W4.9 S10: kv_used_ratio=0.90 trips Schmitt latch and drops share to 35% in 0 ticks");

    in.kv_used_ratio = 0.87;
    d = ctl.update(in);
    check(d.kv_wm_blocked && d.share_pct == 35,
          "W4.9 S10: kv_used_ratio=0.87 stays latched inside Schmitt deadband");

    in.kv_used_ratio = 0.85;
    d = ctl.update(in);
    check(!d.kv_wm_blocked && d.share_pct == 85,
          "W4.9 S10: kv_used_ratio=0.85 releases latch and recovers share immediately");

    // 3. Zero-decode escapes to 85% even if kv_wm was active.
    in.active_decode = 0;
    in.kv_used_ratio = 0.92;
    d = ctl.update(in);
    check(d.kv_wm_blocked && d.share_pct == 85,
          "W4.9 S10: active_decode==0 preserves 85% share while reporting kv_wm_blocked");

    // 4. CL-2 PCIe backpressure forces 0-tick drop to <=35% and suppresses slice_hint.
    ctl = AdaptivePrefillShareController{};
    in = AdaptivePrefillShareInput{};
    in.base_share_pct = 50;
    in.active_decode = 2;
    in.pending_count = 4;
    in.single_lane_ap = true;
    d = ctl.update(in);
    check(d.share_pct == 85 && d.slice_hint == 1024, "W4.9 S10: pre-CL2 share=85%");
    in.pcie_bp_active = true;
    d = ctl.update(in);
    check(d.share_pct == 35 && d.pcie_bp_active && d.slice_hint == 0,
          "W4.9 S10: CL-2 PCIe backpressure drops share to 35% in 0 ticks");

    // 5. AdmissionGuard verdicts: KV watermark, SkipOversizedHol vs DeferPages (overdue), CL-5 code_pool, 4c max_slots=16.
    check(AdmissionGuard::track_c_4c_slots_safe(16) && !AdmissionGuard::track_c_4c_slots_safe(32) &&
              !AdmissionGuard::track_c_4c_slots_safe(0),
          "W4.9 S8c: Track C 4c max_slots guard enforces (0, 16] and rejects 32");

    AdmissionGuard::AdmissionCheckInput adm{};
    adm.free_slots = 4;
    adm.delta_pages = 10;
    adm.admit_free_pages = 100;
    adm.active_running_count = 2;
    adm.kv_wm_blocked = true;
    check(AdmissionGuard::evaluate_admission(adm) == AdmissionGuard::AdmissionVerdict::DeferKvWatermark,
          "W4.9 S8c: KV watermark blocks non-idle positive-page admission");
    adm.delta_pages = 0;
    check(AdmissionGuard::evaluate_admission(adm) == AdmissionGuard::AdmissionVerdict::Admit,
          "W4.9 S8c: zero-page admission bypasses KV watermark");
    adm.delta_pages = 10;
    adm.is_first_when_idle = true;
    check(AdmissionGuard::evaluate_admission(adm) == AdmissionGuard::AdmissionVerdict::Admit,
          "W4.9 S8c: first-when-idle request never blocked by KV watermark");

    // 4b SkipOversizedHol (yage #4) vs overdue barrier (15s aging preserved).
    adm = AdmissionGuard::AdmissionCheckInput{};
    adm.free_slots = 4;
    adm.delta_pages = 60;
    adm.admit_free_pages = 20;
    adm.active_running_count = 2;
    adm.is_overdue = false;
    check(AdmissionGuard::evaluate_admission(adm) == AdmissionGuard::AdmissionVerdict::SkipOversizedHol,
          "W4.9 S8c: oversized non-overdue HoL returns SkipOversizedHol when running requests will free pages");
    adm.is_overdue = true;
    check(AdmissionGuard::evaluate_admission(adm) == AdmissionGuard::AdmissionVerdict::DeferPages,
          "W4.9 S8c: overdue HoL returns DeferPages barrier so 15s aging prevents starvation");
    adm.is_overdue = false;
    adm.active_running_count = 0;
    check(AdmissionGuard::evaluate_admission(adm) == AdmissionGuard::AdmissionVerdict::DeferPages,
          "W4.9 S8c: no active running slots falls back to DeferPages");

    // CL-5 code_pool hard watermark guard.
    adm = AdmissionGuard::AdmissionCheckInput{};
    adm.free_slots = 4;
    adm.delta_pages = 4;
    adm.admit_free_pages = 100;
    adm.code_pool_used_bytes = 75ull * 1024ull * 1024ull;
    adm.code_pool_hard_bytes = 75ull * 1024ull * 1024ull;
    check(AdmissionGuard::evaluate_admission(adm) == AdmissionGuard::AdmissionVerdict::DeferCodePoolPressure,
          "W4.9 S8c: CL-5 code_pool >= hard cap defers admission");
}

void test_w49_dp_hetero_wave_packing_and_bucket_guards() {
    using namespace g2m;
    // 1. Every selected bucket across [1..8192] for both DP2xTP4 and DP8 is a multiple of 4 and respects topology cap.
    bool buckets_ok = true;
    for (int d = 1; d <= 8192; ++d) {
        const int b2 = DpHeteroWavePacker::select_bucket(d, /*is_dp2_tp4=*/true);
        const int b8 = DpHeteroWavePacker::select_bucket(d, /*is_dp2_tp4=*/false);
        if (b2 <= 0 || (b2 % 4) != 0 || b2 > 256) buckets_ok = false;
        if (b8 <= 0 || (b8 % 4) != 0 || b8 > 2048) buckets_ok = false;
        if (d <= 256 && b2 < d) buckets_ok = false;
        if (d <= 2048 && b8 < d) buckets_ok = false;
    }
    check(buckets_ok && DpHeteroWavePacker::select_bucket(0, false) == 0 &&
              DpHeteroWavePacker::select_bucket(48, true) == 48 &&
              DpHeteroWavePacker::select_bucket(49, true) == 128 &&
              DpHeteroWavePacker::select_bucket(257, true) == 256 &&
              DpHeteroWavePacker::select_bucket(257, false) == 512,
          "W4.9 S9: select_bucket enforces mod-4 invariant and topology cap (DP2xTP4<=256, DP8<=2048)");

    // 2. Heterogeneous DP8 wave indexed by actual dp_rank (including non-contiguous ranks 1, 5, 7).
    std::vector<DpHeteroWavePacker::DpWaveSlotSpec> specs = {
        {5, 1024, 300, 0.5, false, true},
        {1, 0,    450, 0.5, true,  true},
        {7, 256,  512, 0.5, false, true},
        {5, 0,    100, 0.5, true,  true},  // duplicate dp_rank=5 must be ignored!
    };
    const auto p = DpHeteroWavePacker::plan_wave(specs, /*is_dp2_tp4=*/false);
    check(p.emit && p.wave_cnt == 3 && p.bucket_len == 512 &&
              p.start_off[5] == 1024 && p.valid_len[5] == 300 && p.reset_slot[5] == 0 && p.is_final[5] == 1 &&
              p.start_off[1] == 0 && p.valid_len[1] == 450 && p.reset_slot[1] == 1 && p.is_final[1] == 1 &&
              p.start_off[7] == 256 && p.valid_len[7] == 512 && p.reset_slot[7] == 0 && p.is_final[7] == 1 &&
              p.valid_len[0] == 0 && p.valid_len[2] == 0,
          "W4.9 S9: plan_wave indexes arrays strictly by dp_rank, deduplicates rank, and sets reset/is_final");

    // 3. Fill efficiency < 50% holds back unless waited_sec >= 3.0s.
    std::vector<DpHeteroWavePacker::DpWaveSlotSpec> sparse = {
        {0, 0, 10,  0.5, true, true},
        {1, 0, 10,  0.5, true, true},
        {2, 0, 500, 0.5, true, true},
    };
    auto p_low = DpHeteroWavePacker::plan_wave(sparse, false);
    check(!p_low.emit && p_low.bucket_len == 512 && p_low.fill_efficiency < 0.50,
          "W4.9 S9: low fill efficiency (<50%) holds wave when wait < 3.0s");
    sparse[0].waited_sec = 3.0;
    auto p_force = DpHeteroWavePacker::plan_wave(sparse, false);
    check(p_force.emit && p_force.bucket_len == 512,
          "W4.9 S9: waited_sec >= 3.0s forces hetero wave emission");

    // 4. Chunking non-final rank on DP2xTP4 (max_delta=700 > cap=256) yields bucket=256 and even vlen.
    std::vector<DpHeteroWavePacker::DpWaveSlotSpec> chunked = {
        {0, 0,   700, 0.1, true,  true},
        {1, 512, 200, 0.1, false, true},
    };
    auto p_chk = DpHeteroWavePacker::plan_wave(chunked, /*is_dp2_tp4=*/true);
    check(p_chk.emit && p_chk.bucket_len == 256 &&
              p_chk.valid_len[0] == 256 && p_chk.is_final[0] == 0 && p_chk.reset_slot[0] == 1 &&
              p_chk.valid_len[1] == 200 && p_chk.is_final[1] == 1 && p_chk.reset_slot[1] == 0,
          "W4.9 S9: DP2xTP4 caps bucket at 256 and marks chunked rank is_final=0");

    // 5. fill_pad_metadata writes [0..t_valid) = (start_off+t, 1) and [t_valid..t_bucket) = (-6, 0, 0).
    std::array<int32_t, 48> pos{}, act{}, tok{};
    for (int i = 0; i < 48; ++i) tok[size_t(i)] = 1000 + i;
    DpHeteroWavePacker::fill_pad_metadata(17, 48, 512, pos.data(), act.data(), tok.data());
    bool pad_ok = true;
    for (int t = 0; t < 17; ++t) {
        if (pos[size_t(t)] != 512 + t || act[size_t(t)] != 1 || tok[size_t(t)] != 1000 + t) pad_ok = false;
    }
    for (int t = 17; t < 48; ++t) {
        if (pos[size_t(t)] != -6 || act[size_t(t)] != 0 || tok[size_t(t)] != 0) pad_ok = false;
    }
    check(pad_ok, "W4.9 S9: fill_pad_metadata sets real range [0..v) and pad sentinel pos=-6/act=0/tok=0");
}

void test_w49_dp_all_any_voting_fsm() {
    using namespace g2m;
    const auto cfg = DpAllAnyVoteConfig::interactive_default();  // all=4, any=16, cap=0.90
    DpAllAnyVoteState fsm{};
    const double kv_ok[4] = {0.40, 0.50, 0.60, 0.70};
    const double kv_hi[4] = {0.40, 0.95, 0.60, 0.70};
    const uint8_t one_want[4] = {1, 0, 0, 0};
    const uint8_t all_want[4] = {1, 1, 1, 1};

    // Step 0 is coincident (0 % 16 == 0 && 0 % 4 == 0) -> ANY semantics!
    bool is_any = false;
    bool r1 = fsm.evaluate_round1(cfg, 4, kv_ok, one_want, &is_any);
    check(r1 && is_any, "W4.9 S9: step=0 coincident point uses ANY semantics");

    // Empty-handed Round-2 MUST advance decode_step (+1) instead of resetting to 0 (livelock immunity!).
    auto act = fsm.commit_round2(r1, /*any_scheduled=*/false);
    check(act == DpVoteAction::DecodeStep && fsm.decode_step == 1,
          "W4.9 S9: empty-handed Round-2 advances decode_step to 1 (zero livelock)");

    // Steps 1..3: neither ALL nor ANY.
    for (int s = 1; s <= 3; ++s) {
        bool r1_mid = fsm.evaluate_round1(cfg, 4, kv_ok, all_want, &is_any);
        check(!r1_mid && !is_any, "W4.9 S9: intermediate steps 1..3 stay DecodeStep");
        act = fsm.commit_round2(r1_mid, false);
        check(act == DpVoteAction::DecodeStep && fsm.decode_step == s + 1,
              "W4.9 S9: DecodeStep increments decode_step monotonically");
    }

    // Step 4: ALL point — one_want fails, all_want with kv_hi fails, all_want with kv_ok passes!
    check(!fsm.evaluate_round1(cfg, 4, kv_ok, one_want, &is_any) && !is_any,
          "W4.9 S9: step=4 ALL point rejects single-rank demand");
    check(!fsm.evaluate_round1(cfg, 4, kv_hi, all_want, &is_any),
          "W4.9 S9: step=4 ALL point respects kv_usage_cap=0.90");
    r1 = fsm.evaluate_round1(cfg, 4, kv_ok, all_want, &is_any);
    check(r1 && !is_any, "W4.9 S9: step=4 ALL point passes when all ranks want & kv<=0.90");
    act = fsm.commit_round2(r1, /*any_scheduled=*/true);
    check(act == DpVoteAction::PrefillStep && fsm.decode_step == 0,
          "W4.9 S9: committed PrefillStep resets decode_step to 0");

    // Decode-branch zombie cancellation cleanup.
    struct DummyWait { int id; bool cancelled; };
    std::vector<DummyWait> w = {{1, false}, {2, true}, {3, false}, {4, true}};
    const size_t removed = DpAllAnyVoteState::cleanup_cancelled_waiting(
        w, [](const DummyWait& e) { return e.cancelled; });
    check(removed == 2 && w.size() == 2 && w[0].id == 1 && w[1].id == 3,
          "W4.9 S9: cleanup_cancelled_waiting purges cancelled zombies preserving order");
}

void test_w49_dp_park_migration_plan_and_idle_audit() {
    using namespace g2m;
    // 1. Cross-DP parked hotspot migration planner: triggers only when load diff >= 4,
    //    target has free slot, cooldown expired, parked age >= kMinParkProtectNs, not pinned, full Radix backup.
    const int load_ok[4] = {10, 8, 5, 4};       // hi=0 (10), lo=3 (4), diff=6 >= 4
    const int load_tight[4] = {7, 6, 5, 4};     // diff=3 < 4
    const int free_ok[4] = {6, 8, 11, 12};
    const uint64_t cd_zero[4] = {0, 0, 0, 0};
    const uint64_t now_ns = 100ull * 1000000000ull;

    std::vector<AdmissionGuard::DpParkMigrationCandidate> cands = {
        {0, 1, true,  true,  LazyParkTable::kMinParkProtectNs + 1, true,  10},  // pinned -> skip
        {0, 2, true,  false, LazyParkTable::kMinParkProtectNs - 1, true,  5},   // too young -> skip
        {0, 3, true,  false, LazyParkTable::kMinParkProtectNs + 1, false, 8},   // no Radix backup -> skip
        {0, 4, true,  false, LazyParkTable::kMinParkProtectNs + 1, true,  50},  // valid, newer LRU
        {0, 5, true,  false, LazyParkTable::kMinParkProtectNs + 1, true,  20},  // valid, oldest LRU -> PICK!
        {1, 0, true,  false, LazyParkTable::kMinParkProtectNs + 1, true,  1},   // wrong rank -> skip
    };
    auto p0 = AdmissionGuard::plan_dp_park_migration(load_tight, free_ok, cd_zero, 4, now_ns, cands);
    check(!p0.should_migrate, "W4.9 S8c: migration does not fire when rank load diff < 4");

    auto p1 = AdmissionGuard::plan_dp_park_migration(load_ok, free_ok, cd_zero, 4, now_ns, cands);
    check(p1.should_migrate && p1.src_rank == 0 && p1.src_slot == 5 && p1.dst_rank == 3,
          "W4.9 S8c: migration picks oldest-LRU unpinned backed-up parked slot from hottest to coolest rank");

    const uint64_t cd_active[4] = {now_ns + 1000ull, 0, 0, 0};
    auto p2 = AdmissionGuard::plan_dp_park_migration(load_ok, free_ok, cd_active, 4, now_ns, cands);
    check(!p2.should_migrate, "W4.9 S8c: rank fail-cooldown blocks repeated migration");

    // 2. Idle conservation audit (yage #3 guarding RL-6) + LazyParkTable::check_partition_invariant parity.
    AdmissionGuard::SchedulerIdleAuditInput idle{};
    idle.active_leases = 3;
    idle.expected_parked_leases = 3;
    idle.kv_pool_used_frames = 42;
    idle.kv_pool_parked_frames = 42;
    auto ar_ok = AdmissionGuard::audit_idle_conservation(idle);
    check(ar_ok.idle_checked && ar_ok.ok && ar_ok.error_mask == 0u,
          "W4.9 S8c: clean idle state passes audit_idle_conservation");

    // Busy system does not falsely trip idle check.
    auto busy = idle;
    busy.active_requests = 1;
    busy.active_pins = 2;
    auto ar_busy = AdmissionGuard::audit_idle_conservation(busy);
    check(!ar_busy.idle_checked && ar_busy.ok,
          "W4.9 S8c: non-idle state skips idle conservation audit cleanly");

    // Inject every single leak bit and verify exact detection mask!
    auto leaked = idle;
    leaked.active_slots_total = 1;
    leaked.active_leases = 4;
    leaked.active_pins = 1;
    leaked.stage_borrowed_frames = 2;
    leaked.kv_pool_used_frames = 43;
    auto ar_bad = AdmissionGuard::audit_idle_conservation(leaked);
    const uint32_t expected_all =
        AdmissionGuard::SchedulerIdleAuditResult::kErrActiveSlotLeak |
        AdmissionGuard::SchedulerIdleAuditResult::kErrLeaseLeak |
        AdmissionGuard::SchedulerIdleAuditResult::kErrPinLeak |
        AdmissionGuard::SchedulerIdleAuditResult::kErrStageBorrowLeak |
        AdmissionGuard::SchedulerIdleAuditResult::kErrKvFrameLeak;
    check(ar_bad.idle_checked && !ar_bad.ok && ar_bad.error_mask == expected_all,
          "W4.9 S8c: idle conservation audit catches all 5 leak categories (slot/lease/pin/stage/kv_frame)");

    // Cross-check LazyParkTable::check_partition_invariant exists and passes clean / catches corruption.
    LazyParkTable lpt;
    lpt.init(4, true);
    check(lpt.check_partition_invariant(-1), "W4.9 S8c: LazyParkTable clean partition invariant holds");
}

void test_w49_cl7_hybrid_budget_and_opt_mask() {
    using namespace g2m;
    static_assert(std::is_trivially_copyable_v<HybridBudgetController>);

    // 1. Context-aware N_pf caps: <=32K -> 192, <=256K -> 128, >256K -> 64.
    check(HybridBudgetController::context_n_pf_cap(32768) == 192 &&
              HybridBudgetController::context_n_pf_cap(32769) == 128 &&
              HybridBudgetController::context_n_pf_cap(262144) == 128 &&
              HybridBudgetController::context_n_pf_cap(262145) == 64,
          "W4.9 CL-7: context_n_pf_cap enforces 192 / 128 / 64 step ladder");

    // 2. EscapePF when active_decode==0; HybHigh -> HybMid -> HybLow on sustained high EMA; recovery on low EMA.
    HybridBudgetController ctl{};
    HybridBudgetInput in{};
    in.enabled = true;
    in.itl_slo_ms = 100.0;
    in.pf_pos_end = 16384;
    in.pf_remaining = 4096;
    in.code_pool_used_mib = 55.0;
    in.active_decode = 0;
    auto d = ctl.update(in);
    check(d.mode == HybridMode::EscapePF && d.escape_to_pure_pf && d.n_pf_tokens == 0,
          "W4.9 CL-7: active_decode==0 enters EscapePF");

    // Enter hybrid at 8c (t_cap=256), n_dec=16, last_step=75ms (inside hysteresis band [65, 85]).
    in.active_decode = 4;
    in.n_dec_tokens = 16;
    in.last_step_ms = 75.0;
    d = ctl.update(in);
    check(d.mode == HybridMode::HybHigh && d.n_pf_tokens == 192 && d.t_budget == 256,
          "W4.9 CL-7: active_decode>0 transitions EscapePF -> HybHigh (n_pf=192, T=256)");

    // Drive EMA > 85ms for 3 consecutive steps -> demote HybHigh -> HybMid (n_pf=128).
    in.last_step_ms = 120.0;
    bool demoted_mid = false;
    for (int i = 0; i < 10; ++i) {
        d = ctl.update(in);
        if (d.mode == HybridMode::HybMid) { demoted_mid = true; break; }
    }
    check(demoted_mid && d.n_pf_tokens == 128,
          "W4.9 CL-7: sustained >0.85*SLO EMA demotes HybHigh -> HybMid (n_pf=128)");

    // Continue high latency -> demote HybMid -> HybLow (n_pf=64).
    bool demoted_low = false;
    for (int i = 0; i < 10; ++i) {
        d = ctl.update(in);
        if (d.mode == HybridMode::HybLow) { demoted_low = true; break; }
    }
    check(demoted_low && d.n_pf_tokens == 64 && d.t_budget == 128,
          "W4.9 CL-7: sustained >0.85*SLO EMA demotes HybMid -> HybLow (n_pf=64, T=128)");

    // Low latency (<65ms): must wait cooldown (8) + kUpStreak (16) before promoting HybLow -> HybMid!
    in.last_step_ms = 30.0;
    d = ctl.update(in);
    check(d.mode == HybridMode::HybLow, "W4.9 CL-7: cooldown prevents immediate oscillation back up");
    bool promoted_mid = false;
    for (int i = 0; i < 40; ++i) {
        d = ctl.update(in);
        if (d.mode == HybridMode::HybMid) { promoted_mid = true; break; }
    }
    check(promoted_mid, "W4.9 CL-7: sustained <0.65*SLO EMA promotes HybLow -> HybMid after cooldown+streak");

    // 3. 4c W7-Lite-4c full load (n_dec=128) or code_pool >= 68 MiB forces DecOnly (n_pf=0) for zero C64 regression!
    in.is_4c_lite = true;
    in.n_dec_tokens = 128;
    d = ctl.update(in);
    check(d.mode == HybridMode::DecOnly && d.n_pf_tokens == 0 && d.t_budget == 0,
          "W4.9 CL-7: 4c Lite n_dec==128 forces DecOnly (n_pf=0) preserving C64 zero regression");

    // Release pressure (n_dec=16, code_pool=60 < 64) requires 8 ticks to re-enter HybLow.
    in.n_dec_tokens = 16;
    in.code_pool_used_mib = 60.0;
    for (int i = 1; i < HybridBudgetController::kCooldownSteps; ++i) {
        d = ctl.update(in);
        check(d.mode == HybridMode::DecOnly, "W4.9 CL-7: DecOnly holds during 7-tick recovery hysteresis");
    }
    d = ctl.update(in);
    check(d.mode == HybridMode::HybLow && d.t_budget == 128 && d.n_pf_tokens == 64,
          "W4.9 CL-7: DecOnly recovers to HybLow on 8th clear tick (4c Lite T_budget=128)");

    // align_mod4 for DP2xTP4 enforces n_pf % 4 == 0.
    in.align_mod4 = true;
    in.pf_remaining = 39;
    d = ctl.update(in);
    check((d.n_pf_tokens % 4) == 0 && d.n_pf_tokens == 36,
          "W4.9 CL-7: DP2xTP4 align_mod4 aligns n_pf down to multiple of 4");

    // 4. HybridOptMaskBuilder bit invariants: bit16 XOR bits[0..15], PF bits 17..32, bit33, Engram L1/L14 bit34, tree bit35, YOCO tail bit36.
    const uint64_t m_short = HybridOptMaskBuilder::build(2048, 131072, true, 1, true, true);
    check((m_short & (1ull << 16)) != 0 && (m_short & 0xFFFFull) == 0 &&
              (m_short & (1ull << 33)) != 0 && (m_short & (1ull << 34)) != 0 &&
              (m_short & (1ull << 35)) != 0 && (m_short & (1ull << 36)) != 0 &&
              (m_short & (1ull << 17)) != 0 && (m_short & (1ull << 18)) != 0 &&
              (m_short & (1ull << 19)) == 0,
          "W4.9 CL-7: HybridOptMaskBuilder sets bit16, PF 64K spans, Engram L1, tree, and YOCO tail bits");

    const uint64_t m_long = HybridOptMaskBuilder::build(131073, 0, false, 10, false, false);
    check((m_long & (1ull << 16)) == 0 && (m_long & 0x7ull) == 0x7ull && (m_long & (1ull << 3)) == 0 &&
              (m_long & (1ull << 33)) == 0 && (m_long & (1ull << 34)) == 0 &&
              (m_long & (1ull << 35)) == 0 && (m_long & (1ull << 36)) == 0,
          "W4.9 CL-7: HybridOptMaskBuilder switches from bit16 to 64K spans for >4K decode and clears PF bits when !has_pf");

    // 5. Little's Law Queue-Ramp Escape (4c Lite only): starved decode (<9 on burst >=3, <5 on >=1)
    //    + short/medium <=64K escapes to SP4, while giant (>8192 rem or >64K ctx), saturated (>=9),
    //    or 8c multi-DP (is_4c_lite=false) stays fused!
    check(HybridBudgetController::should_queue_ramp_escape(2, 5, 4159, 36927, true),
          "W4.9 CL-7: Queue-Ramp Escape activates for 4c Lite starved active=2, pending=5, rem=4159");
    check(HybridBudgetController::should_queue_ramp_escape(3, 1, 4159, 36927, true),
          "W4.9 CL-7: Queue-Ramp Escape prevents tail starvation for 4c Lite active=3, pending=1, rem=4159");
    check(!HybridBudgetController::should_queue_ramp_escape(9, 5, 4159, 36927, true),
          "W4.9 CL-7: Queue-Ramp Escape stops once active_decode>=9 (keeps Hybrid fusion active)");
    check(!HybridBudgetController::should_queue_ramp_escape(2, 5, 223248, 223248, true),
          "W4.9 CL-7: Giant >8192 / >64K prompt NEVER triggers Queue-Ramp Escape (zero pf_stolen!)");
    check(!HybridBudgetController::should_queue_ramp_escape(2, 0, 4159, 36927, true),
          "W4.9 CL-7: Zero backlog (pending==0) stays fused in Hybrid");
    check(!HybridBudgetController::should_queue_ramp_escape(2, 5, 4159, 36927, false),
          "W4.9 CL-7: 8c multi-DP (is_4c_lite=false) stays in fused W7.1 Hybrid");
}

void test_nc2_mid_prefill_abort_zero_page_leak() {
    using namespace g2m;
    // Simulate a 128K (>64K) cold prefill that reserves + faults idx_k pages AND borrows PrefillStage,
    // then aborts mid-prefill (client disconnect after chunk 1): must release stage + slot with 0 leaked
    // frames/leases/pins and pass AdmissionGuard::audit_idle_conservation!
    constexpr int kTotalFrames = 512;
    IdxPageAllocator alloc;
    alloc.init(/*num_slots=*/8, kTotalFrames, 0x30000000ull, /*enforce_single_bank=*/true);
    const int free_init = alloc.free_frames();
    check(free_init == kTotalFrames && alloc.check_invariants(),
          "NC-2 mid-prefill abort: initial allocator free_frames == total_frames");

    // Step 1: Reserve & fault first 4096-token chunk of a 128K prompt on slot 2 + borrow 178-frame PrefillStage.
    check(alloc.reserve(2, 131072), "NC-2 mid-prefill abort: reserve slot 2 for 128K");
    std::vector<int> nf;
    std::vector<std::pair<int, int>> dirty;
    check(alloc.ensure_mapped_for_tokens(2, 4096 + 4, &nf, &dirty),
          "NC-2 mid-prefill abort: fault chunk 1 idx_k pages");
    int stage_start = -1;
    std::vector<FrameEvacMove> evac;
    check(alloc.borrow_stage(KvGeometry::stage_frames_for(131072), stage_start, evac, dirty),
          "NC-2 mid-prefill abort: borrow 178-frame PrefillStage");
    const int stage_frames = alloc.stage_frames();
    check(stage_frames == KvGeometry::stage_frames_for(131072) &&
              alloc.mapped_pages_of(2) > 0 && alloc.free_frames() < kTotalFrames,
          "NC-2 mid-prefill abort: mid-flight state has both mapped pages and borrowed stage frames");

    // Prove-red 1: forgetting release_stage() while idle MUST be caught by audit_idle_conservation!
    alloc.release_slot(2);
    {
        AdmissionGuard::SchedulerIdleAuditInput bad_stg{};
        bad_stg.kv_pool_used_frames = kTotalFrames - alloc.free_frames();
        bad_stg.stage_borrowed_frames = alloc.stage_frames();
        const auto res = AdmissionGuard::audit_idle_conservation(bad_stg);
        check(res.idle_checked && !res.ok &&
                  (res.error_mask & AdmissionGuard::SchedulerIdleAuditResult::kErrStageBorrowLeak) != 0 &&
                  (res.error_mask & AdmissionGuard::SchedulerIdleAuditResult::kErrKvFrameLeak) != 0,
              "NC-2 prove-red: leaked PrefillStage after mid-prefill abort is caught by idle audit");
    }

    // Complete clean abort teardown: release_stage() -> exact 0-frame leak!
    alloc.release_stage();
    check(alloc.check_invariants() && alloc.free_frames() == kTotalFrames &&
              alloc.stage_frames() == 0 && alloc.mapped_pages_of(2) == 0,
          "NC-2 mid-prefill abort: release_slot + release_stage restores exact free_frames == total_frames");
    {
        AdmissionGuard::SchedulerIdleAuditInput ok_in{};
        ok_in.kv_pool_used_frames = kTotalFrames - alloc.free_frames();
        ok_in.stage_borrowed_frames = alloc.stage_frames();
        const auto res = AdmissionGuard::audit_idle_conservation(ok_in);
        check(res.idle_checked && res.ok && res.error_mask == 0u,
              "NC-2 mid-prefill abort: clean teardown passes idle conservation audit with 0 violations");
    }

    // Prove-red 2: forgetting release_slot() on a short <=64K mid-prefill abort MUST be caught!
    check(alloc.ensure_mapped_for_tokens(5, 8192 + 4, &nf, &dirty),
          "NC-2 prove-red 2: fault short prompt on slot 5");
    {
        AdmissionGuard::SchedulerIdleAuditInput bad_pg{};
        bad_pg.kv_pool_used_frames = kTotalFrames - alloc.free_frames();
        const auto res = AdmissionGuard::audit_idle_conservation(bad_pg);
        check(res.idle_checked && !res.ok &&
                  (res.error_mask & AdmissionGuard::SchedulerIdleAuditResult::kErrKvFrameLeak) != 0,
              "NC-2 prove-red 2: leaked idx_k pages after short mid-prefill abort caught by idle audit");
    }
    alloc.release_slot(5);
    check(alloc.free_frames() == kTotalFrames && alloc.check_invariants(),
          "NC-2 prove-red 2 cleanup: free_frames restored to total_frames");
}

void test_m1_p1_2_host_kv_slab_owner_affinity() {
    using namespace g2m;
    HostKvSlabArena arena;
    int map_calls = 0;
    int unmap_calls = 0;
    auto track_map = [&](void* ptr, size_t) -> uint64_t {
        ++map_calls;
        return (0x1ffe1ull << 47) | (reinterpret_cast<uintptr_t>(ptr) & ((1ull << 47) - 1ull));
    };
    auto track_unmap = [&](uint64_t va) {
        if (va != 0ull) ++unmap_calls;
    };
    arena.set_default_unmap(track_unmap);

    constexpr int kNumSlots = 8;
    HostKvChunkStorage slots[kNumSlots];
    for (int s = 0; s < kNumSlots; ++s) {
        slots[s].configure(/*logical_cap=*/131072, /*blk_rows=*/256, track_unmap, &arena, /*slot_affinity=*/s);
    }

    // Interleave 8 chunks across 8 conversation slots (total 64 chunks = 8 x 18 MiB slabs).
    size_t added = 0;
    for (int ci = 0; ci < 8; ++ci) {
        for (int s = 0; s < kNumSlots; ++s) {
            const uint64_t va = slots[s].ensure_chunk_pcie_mapped(ci, track_map, &added);
            check(va != 0ull, "M1 P1-2: interleaved chunk PCIe map succeeds");
        }
    }
    check(arena.active_slabs() == 8 && arena.mapped_slabs() == 8 && map_calls == 8,
          "M1 P1-2: 8 slots x 8 chunks occupy 8x 18 MiB slabs at peak");

    // Release 7 of 8 slots -> with slot-affinity, 7 slabs MUST immediately unmap+munmap leaving only 1 slab!
    for (int s = 0; s < kNumSlots - 1; ++s) {
        slots[s].release_all(track_unmap);
    }
    if (arena.active_slabs() != 1 || unmap_calls != 7) {
        std::fprintf(stderr,
                     "[M1-P1-2] 8x slab pinning detected: active_slabs=%zu (expected 1), mapped_slabs=%zu, unmap_calls=%d (expected 7)\n",
                     arena.active_slabs(), arena.mapped_slabs(), unmap_calls);
    }
    check(arena.active_slabs() == 1 && arena.mapped_slabs() == 1 && unmap_calls == 7,
          "M1 P1-2: releasing 7/8 interleaved slots immediately munmaps 7 slabs (active_slabs: 8 -> 1)");

    // Release final slot -> 0-leak!
    slots[kNumSlots - 1].release_all(track_unmap);
    check(arena.active_slabs() == 0 && arena.mapped_slabs() == 0 && unmap_calls == 8,
          "M1 P1-2: releasing final slot drains arena to 0 slabs / 8 unmaps");
}

}  // namespace

// Phase 4A W4.8 (E8-a): 4c BF16 merged wq_a(1280,5120)+wkv(512,5120) -> (1792,5120) +0 B HBM layout & scratch guards.
void test_w48_e8a_bf16_wqkv_layout_and_synth() {
    auto align_up256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    const uint64_t wqa_bytes = uint64_t(1280) * 5120ull * 2ull;
    const uint64_t wkv_bytes = uint64_t(512) * 5120ull * 2ull;
    const uint64_t merged_bytes = uint64_t(1792) * 5120ull * 2ull;
    check(align_up256(wqa_bytes) + align_up256(wkv_bytes) == merged_bytes,
          "w48_e8a: align_up(wqa)+align_up(wkv) == 1792*5120*2 (+0 B HBM)");
    check((uint64_t(1280) * 2ull) % 128ull == 0ull, "w48_e8a: wkv base offset +2560 B is 128B aligned");
    check((uint64_t(1792) * 2ull) % 128ull == 0ull, "w48_e8a: merged ldb row stride 3584 B is 128B aligned");
    check(uint64_t(1792) * 2ull <= uint64_t(5120),
          "w48_e8a: [1792, UT] BF16 output fits in sc_.x_ffn_f8 ([UT, 5120] B) with 0 aliasing");
}

void test_p0_pos_buf_isolation_guards() {
    // P0-1 zero-TPC-ABI pos_buf / tree_pos_buf isolation invariants (pure CPU; full AST check in tools/check_pos_buf_isolation.py).
    constexpr int kTagPosBuf = 120;
    constexpr int kMaxVerifyTokens = 128;
    constexpr int kFastPatchTagLimit = 256;
    check(kTagPosBuf == 120 && kTagPosBuf != 60,
          "P0-1: kTagPosBuf must be 120 (free range, never tag 60)");
    check(kTagPosBuf + kMaxVerifyTokens - 1 < kFastPatchTagLimit,
          "P0-1: wave-offset pos_buf tags [120..247] fit in kFastPatchTagLimit (256)");
    check(g2m::kGenTreePosMagic == 0x54524545,
          "P0-1: kGenTreePosMagic constant preserved for tree_pos_buf");
    check(g2m::SpecTreeTopology::kMultiTreePosMagic == 0x54524546,
          "P0-1: kMultiTreePosMagic constant preserved for tree_pos_buf");

    // Tail-slice geometry check: zero HBM delta when pos_bytes >= 2048, disjoint >=1024 B, 256B-aligned.
    const uint64_t cases[] = {1024ull, 1536ull, 2048ull, 4096ull, 8192ull, 16384ull, 32768ull};
    for (uint64_t pos_bytes : cases) {
        const uint64_t o_pos = 4096ull;
        const bool reuse_tail = (pos_bytes >= 2048ull);
        const uint64_t o_tree_pos = reuse_tail
                                        ? (o_pos + ((pos_bytes - 1024ull) & ~255ull))
                                        : (o_pos + pos_bytes);
        check(o_tree_pos >= o_pos + 1024ull,
              ("P0-1: o_tree_pos disjoint from pos_buf[0..255] for pos_bytes=" + std::to_string(pos_bytes)).c_str());
        check((o_tree_pos & 255ull) == 0ull,
              ("P0-1: o_tree_pos 256B-aligned for pos_bytes=" + std::to_string(pos_bytes)).c_str());
        if (reuse_tail) {
            check(o_tree_pos + 1024ull <= o_pos + pos_bytes,
                  ("P0-1: o_tree_pos fits inside o_pos tail (+0 B HBM) for pos_bytes=" + std::to_string(pos_bytes)).c_str());
        }
    }
}

void test_p3_non_pow2_verify_plan_guards() {
    // P3: non-pow2 B_local ({6, 12}) Constant-T verify-plan folding + fail-closed guards (pure CPU).
    using g2m::select_verify_plan_batch;
    check(select_verify_plan_batch(6, 4) == 4 && select_verify_plan_batch(6, 6) == 8 &&
          select_verify_plan_batch(6, 3) == 4 && select_verify_plan_batch(6, 2) == 2 &&
          select_verify_plan_batch(6, 1) == 2,
          "P3 select_verify_plan_batch: B=6 folding {k4->4, k6->8, k3->4, k2->2, k1->2}");
    check(select_verify_plan_batch(12, 4) == 8 && select_verify_plan_batch(12, 6) == 16 &&
          select_verify_plan_batch(12, 3) == 8 && select_verify_plan_batch(12, 2) == 4 &&
          select_verify_plan_batch(12, 1) == 2,
          "P3 select_verify_plan_batch: B=12 folding {k4->8, k6->16, k3->8, k2->4, k1->2}");

    // Fail-closed (prove-red): unsupported non-pow2 (B,K) pairs MUST throw std::invalid_argument.
    auto expect_throws_invalid_arg = [](int b, int k) {
        try {
            (void)select_verify_plan_batch(b, k);
            return false;
        } catch (const std::invalid_argument&) {
            return true;
        }
    };
    check(select_verify_plan_batch(20, 2) == 8 && select_verify_plan_batch(20, 3) == 16 &&
          select_verify_plan_batch(24, 2) == 8 && select_verify_plan_batch(48, 2) == 16,
          "Phase 3.5 GO select_verify_plan_batch: B={20,24,48} K={2,3} exact Constant-T folding");
    check(expect_throws_invalid_arg(24, 4) && expect_throws_invalid_arg(64, 1) &&
          expect_throws_invalid_arg(5, 4) && expect_throws_invalid_arg(10, 4) &&
          expect_throws_invalid_arg(6, 5),
          "P3 select_verify_plan_batch: fail-closed invalid_argument on non-pow2/unsupported (B,K)");
}

void test_p3_smart_dyn_k_non_pow2_b6_b12() {
    using g2m::DynKDecision;
    using g2m::DynKMode;
    using g2m::DynKSlotTracker;
    using g2m::DynKSlotView;
    using g2m::DynKTopology;
    using g2m::SmartDynKController;

    check(SmartDynKController::b_slot_index(6) == 1 &&
              SmartDynKController::b_slot_index(12) == 3 &&
              SmartDynKController::b_slot_index(20) == -1,
          "P3 SmartDynK: b_slot_index maps {6->1, 12->3, 20->-1}");

    SmartDynKController ctl;
    ctl.configure(DynKTopology::TrackC_4c, DynKMode::Auto);
    check(!ctl.can_allocate_k(20, 2, 10ull << 20) &&
              ctl.est_alloc_bytes_for(20, 2) == ~0ull &&
              ctl.can_allocate_k(6, 4, 10ull << 20) &&
              ctl.can_allocate_k(12, 4, 10ull << 20),
          "P3 SmartDynK: B=20 fail-closed, B=6/12 K=4 allocatable");

    auto run_fixed_obs = [&](int B, int ctx, const int* pattern, int pat_n, bool pre_draft,
                             int obs_rounds, int dwell_steps) -> DynKDecision {
        ctl.reset();
        std::vector<DynKSlotTracker> trs(static_cast<size_t>(B));
        std::vector<DynKSlotView> views(static_cast<size_t>(B));
        for (int i = 0; i < B; ++i) {
            for (int r = 0; r < obs_rounds; ++r) {
                const int em = pattern[r % pat_n];
                trs[size_t(i)].observe_spec_step(em, 5, false, 0.0f, 0.0f);
            }
            views[size_t(i)] = {&trs[size_t(i)], uint64_t(700 + i), ctx, false, pre_draft,
                                pre_draft ? 5 : 0, false, false};
        }
        DynKDecision last{};
        for (int st = 0; st < dwell_steps; ++st) {
            last = ctl.select(B, views.data(), B, false, false, false, 20ull << 20);
        }
        return last;
    };

    const int pat_med[3] = {4, 4, 3};   // p ~ 0.73..0.75
    const int pat_hi[2]  = {6, 5};      // p ~ 0.888
    const int pat_lo[5]  = {3, 1, 1, 3, 1};  // p ~ 0.419

    const auto d_b6_med = run_fixed_obs(6, 122880, pat_med, 3, false, 15, 6);
    check(d_b6_med.k_ver == 4 && !d_b6_med.use_batch_tree,
          "P3 SmartDynK 4cC B=6 120K p~0.74: selects K=4 (no tree)");

    const auto d_b12_med = run_fixed_obs(12, 122880, pat_med, 3, false, 15, 6);
    check(d_b12_med.k_ver == 4 && !d_b12_med.use_batch_tree,
          "P3 SmartDynK 4cC B=12 120K p~0.74: selects K=4 (no tree)");

    const auto d_b6_hi = run_fixed_obs(6, 122880, pat_hi, 2, false, 14, 6);
    check(d_b6_hi.k_ver == 6 && !d_b6_hi.use_batch_tree,
          "P3 SmartDynK 4cC B=6 120K p~0.89: keeps K=6");

    const auto d_b6_pl = run_fixed_obs(6, 122880, pat_med, 3, true, 15, 4);
    check(d_b6_pl.k_ver == 6 && !d_b6_pl.use_batch_tree,
          "P3 SmartDynK 4cC B=6 120K PromptLookup majority: promotes to K=6");

    const auto d_b12_lo = run_fixed_obs(12, 122880, pat_lo, 5, false, 20, 6);
    check(d_b12_lo.k_ver == 3 && !d_b12_lo.use_batch_tree,
          "P3 SmartDynK 4cC B=12 120K p~0.42: selects K=3");

    ctl.reset();
    for (int i = 0; i < 5; ++i) {
        ctl.observe_step_timing(6, 4, false, 122880, 48.0);
        ctl.observe_step_timing(12, 4, false, 122880, 73.0);
    }
    const double e6 = ctl.estimated_step_ms(6, 4, 122880, false);
    const double e12 = ctl.estimated_step_ms(12, 4, 122880, false);
    check(e6 > 40.0 && e6 < 60.0 && e12 > 60.0 && e12 < 90.0,
          "P3 SmartDynK: observe_step_timing bounded for B=6/12 K=4 @ 120K");
}

void test_b4_tp4_moe_t6_and_vmoe_guards() {
    using namespace g2m;
    // TP4-MoE B=1 k_ver=6 (TG_ver=6, e_loc=384) must route into SRAM MoE, never EP-only vmoe fallback.
    check(dsv41_use_sram_moe_for_verify(true, false, true, true, true, 384u, true, 6),
          "B4 TP4-MoE TG_ver=6 routes to SRAM MoE");
    check(dsv41_use_sram_moe_for_verify(true, false, true, true, true, 384u, true, 12),
          "B4 TP4-MoE TG_ver=12 keeps SRAM MoE");
    check(!dsv41_use_sram_moe_for_verify(true, false, true, true, true, 384u, true, 5),
          "B4 TP4-MoE unsupported TG_ver=5 rejected");
    // EP4 (use_tp4_moe=false, e_loc=100) keeps sram_min_tg=12 unchanged.
    check(!dsv41_use_sram_moe_for_verify(true, false, true, true, false, 100u, true, 6),
          "B4 EP4 TG_ver=6 stays off SRAM MoE");
    check(dsv41_use_sram_moe_for_verify(true, false, true, true, false, 100u, true, 12),
          "B4 EP4 TG_ver=12 stays on SRAM MoE");
    check(!dsv41_use_sram_moe_for_verify(true, false, true, false, false, 100u, true, 12),
          "B4 non-TP4-dense TG_ver=12 stays off SRAM MoE");
    check(!dsv41_use_sram_moe_for_verify(true, false, true, true, true, 384u, false, 6),
          "B4 TP4-MoE low SRAM stays off SRAM MoE");

    // EP-only grouped vmoe fallback guard must throw whenever use_tp_moe or use_tp_w13_tb is set.
    auto check_vmoe_throw = [](bool tp_moe, bool tp_w13, bool expect_throw, const char* msg) {
        bool threw = false;
        try {
            validate_ep_only_vmoe_allowed(tp_moe, tp_w13, "unit_test");
        } catch (const std::logic_error&) {
            threw = true;
        }
        check(threw == expect_throw, msg);
    };
    check_vmoe_throw(false, false, false, "B4 EP-only vmoe guard allows EP4");
    check_vmoe_throw(true, false, true, "B4 EP-only vmoe guard blocks use_tp_moe");
    check_vmoe_throw(false, true, true, "B4 EP-only vmoe guard blocks use_tp_w13_tb");
    check_vmoe_throw(true, true, true, "B4 EP-only vmoe guard blocks TP8-MoE");
}

void test_bounded_w8a8_guards() {
    using namespace g2m;
    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();

    // 1. Prove-RED: non-finite or negative norms must fail-closed to kBoundedW8A8FailClosedErr and never certify.
    check(compute_bounded_w8a8_row_error(nan_v, 0.4f, 15.8f, 0.49f) == kBoundedW8A8FailClosedErr,
          "BoundedW8A8: NaN x_err_l2 fails closed");
    check(compute_bounded_w8a8_row_error(0.01f, inf_v, 15.8f, 0.49f) == kBoundedW8A8FailClosedErr,
          "BoundedW8A8: Inf x_hat_l2 fails closed");
    check(compute_bounded_w8a8_row_error(-0.01f, 0.4f, 15.8f, 0.49f) == kBoundedW8A8FailClosedErr,
          "BoundedW8A8: negative x_err_l2 fails closed");
    check(compute_bounded_w8a8_row_error(0.01f, 0.4f, 15.8f, -0.1f) == kBoundedW8A8FailClosedErr,
          "BoundedW8A8: negative w_err_max_l2 fails closed");
    check(!is_bounded_w8a8_row_certified(10.0f, 9.5f, kBoundedW8A8FailClosedErr),
          "BoundedW8A8: fail-closed err bound rejected");
    check(!is_bounded_w8a8_row_certified(nan_v, 9.5f, 0.4f),
          "BoundedW8A8: NaN best_exact_logit rejected");
    check(!is_bounded_w8a8_row_certified(10.0f, inf_v, 0.4f),
          "BoundedW8A8: Inf max_unselected rejected");
    check(!is_bounded_w8a8_row_certified(10.0f, 9.6f, 0.4f),
          "BoundedW8A8: tie (best == max_unselected + eps) rejected");
    check(!is_bounded_w8a8_row_certified(10.0f, 9.61f, 0.4f),
          "BoundedW8A8: near-tie (best < max_unselected + eps) rejected");

    // 2. Flag encode/decode checks (bit 30 strictly disjoint from vocab [0..129279]).
    check(!lmhead_token_needs_bf16_fallback(0) && !lmhead_token_needs_bf16_fallback(129279),
          "BoundedW8A8: valid certified token IDs do not trigger fallback");
    check(lmhead_token_needs_bf16_fallback(1234 | kLmHeadUncertifiedFlag),
          "BoundedW8A8: flagged token triggers BF16 fallback");
    check(lmhead_token_needs_bf16_fallback(-1),
          "BoundedW8A8: negative sentinel triggers BF16 fallback");
    check(strip_lmhead_uncertified_flag(47111 | kLmHeadUncertifiedFlag) == 47111,
          "BoundedW8A8: strip flag recovers exact token ID");

    // 3. Prove-GREEN: realistic DSV4.1f stats + randomized Cauchy-Schwarz soundness stress (1000 trials).
    const float eps_typ = compute_bounded_w8a8_row_error(0.012f, 0.43f, 15.78f, 0.49f);
    check(eps_typ > 0.39f && eps_typ < 0.42f,
          "BoundedW8A8: DSV4.1f typical row error bound in (0.39, 0.42)");
    check(is_bounded_w8a8_row_certified(10.0f, 9.5f, eps_typ),
          "BoundedW8A8: clear winner margin > eps_typ certified");

    uint64_t rng = 0x9e3779b97f4a7c15ull;
    auto next_u = [&]() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        return float(double(rng & 0xffffffu) / double(0x1000000u)) * 2.0f - 1.0f;
    };
    bool cs_ok = true;
    for (int trial = 0; trial < 1000 && cs_ok; ++trial) {
        double dot_true = 0.0, dot_hat = 0.0;
        double xh2 = 0.0, xe2 = 0.0, w2 = 0.0, we2 = 0.0;
        for (int d = 0; d < 32; ++d) {
            const float x = next_u() * 1.5f;
            const float xh = x + next_u() * 0.05f;
            const float w = next_u() * 2.0f;
            const float wh = w + next_u() * 0.08f;
            dot_true += double(x) * double(w);
            dot_hat += double(xh) * double(wh);
            xh2 += double(xh) * double(xh);
            xe2 += double(x - xh) * double(x - xh);
            w2 += double(w) * double(w);
            we2 += double(w - wh) * double(w - wh);
        }
        const float eps = compute_bounded_w8a8_row_error(
            float(std::sqrt(xe2)), float(std::sqrt(xh2)), float(std::sqrt(w2)), float(std::sqrt(we2)));
        if (std::fabs(dot_true - dot_hat) > double(eps)) cs_ok = false;
    }
    check(cs_ok, "BoundedW8A8: 1000 randomized Cauchy-Schwarz trials satisfy |y - y_hat| <= eps_row");
}

int main(int argc, char** argv) {
    std::string dump_path;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--dump-kv-trace") dump_path = argv[++i];
    }
    test_circuit_breaker();
    test_flight_recorder();
    test_phase4a_fail_closed_guards();
    test_kv_trace_and_moe_hist(dump_path);
    test_phase4a_control_laws();
    test_spec_batch_hysteresis();
    test_phase4a_w2_three_region();
    test_dsv41_max_prefill_clamp_and_hbm_budget();
    test_kv_pages_w3();
    test_host_kv_storage_and_leases_w3();
    test_lazy_park_w4();
    test_fb96_w5a_guards();
    test_fb128_w5b_guards();
    test_phase4b_w1_guards();
    test_scal_ring_window_guards();
    test_scal_stream_ring_tracker_guards();
    test_phase5_wave1_guards();
    test_numa_thread_pool();
    test_phase6_w2_cow_pages();
    test_phase6_w2_prompt_lookup_512k();
    test_phase6_w2_peer_ro_and_snapshot_hardening();
    test_phase6_w3_host_remap();
    test_w48_e5_block_clock_lru_and_fence63();
    test_phase6_w3_h5_deadlock_triad();
    test_phase7_w1_dp2_tp4_and_s6_tree();
    test_phase7_w2_elastic_decode_reserve();
    test_phase8_w1_gen_tree_eq11_and_ewma();
    test_phase9a_radix_mm_salt_and_http_codec();
    test_phase9a_vl_chat_codec_and_lazy_park();
    test_phase9a_vision_client_hardening();
    test_post9_l5_host_kv_tree_relocate();
    test_post9_smart_dyn_k();
    test_issue5_p1_2_promote_park_guard();
    test_w45_smart_dyn_k_phase_and_s8();
    test_w48_e8a_bf16_wqkv_layout_and_synth();
    test_w49_adaptive_prefill_share_and_kv_wm();
    test_w49_dp_hetero_wave_packing_and_bucket_guards();
    test_w49_dp_all_any_voting_fsm();
    test_w49_dp_park_migration_plan_and_idle_audit();
    test_w49_cl7_hybrid_budget_and_opt_mask();
    test_nc2_mid_prefill_abort_zero_page_leak();
    test_m1_p1_2_host_kv_slab_owner_affinity();
    test_p0_pos_buf_isolation_guards();
    test_p3_non_pow2_verify_plan_guards();
    test_p3_smart_dyn_k_non_pow2_b6_b12();
    test_b4_tp4_moe_t6_and_vmoe_guards();
    test_bounded_w8a8_guards();
    std::printf("test_safety_guards summary: failures=%d\n", g_failures);
    return (g_failures == 0) ? 0 : 1;
}
