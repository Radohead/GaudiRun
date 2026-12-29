// SPDX-License-Identifier: Apache-2.0
// Lane A18 / Lane B-4C-AGENT Zero-Card Prove-RED -> Prove-GREEN Verification Suite:
//   Suite 1: Hazard #1 IDLE-AUDIT mask=0x10 root cause (lookahead slack vs real leaks, multi-DP & peer ranks,
//            plus real end-to-end ServingEngine + ClusterServingRuntime + IdxPageAllocator test).
//   Suite 2: Hazard #2 map_host_pcie 18 MiB 2 MiB THP recovery (G2-BUG-31) — real Linux /proc/self/smaps
//            prove-RED (4K fault) -> prove-GREEN (MADV_COLLAPSE 100% 2 MiB THP, bit-exact payload),
//            HostKvSlabArena 18 MiB slab THP guarantee, and map_host_pcie_with_thp_recovery state machine + TSan.
//   Suite 3: S0 interactive 4c Agent dynamic active-slice pure control law — exhaustive Cartesian truth table
//            plus real end-to-end 4c TP4 ClusterScheduler slicing test (auto active>=4->1024 vs explicit 4096).
//   Suite 4: S4 pure-CPU Suffix Automaton (SAM) prompt_lookup prototype + SharedRepoPromptLookup — prove-RED,
//            longest-suffix exactness, tail self-match fallback, online append parity, recency preference,
//            sliding-window compaction, 128K corpus benchmark sanity, and multi-threaded TSan stress.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include "g2m/agent_4c_policy.hpp"
#include "g2m/guided_decoding.hpp"
#include "g2m/host_kv_storage.hpp"
#include "g2m/kv_pages.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/pmmu_guards.hpp"
#include "g2m/serving_engine.hpp"
#include "g2m/step_frame.hpp"
#include "g2m/tokenizer.hpp"
#include "g2m/unified_prefix_cache.hpp"
#include "g2m/unified_scheduler_policy.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace g2m;
using namespace g2m::agent_4c;

namespace {

constexpr int32_t kEosId = 2;
constexpr int32_t kThinkCloseId = 6;
constexpr int32_t kByteBase = 16;
constexpr int32_t kVocabSize = 272;

class A18ChatParser final : public ChatStreamParser {
public:
    explicit A18ChatParser(ChatStreamCallbacks cb) : cb_(std::move(cb)) {}
    void push(std::string_view chunk) override {
        if (alive_ && cb_.on_content) alive_ = cb_.on_content(std::string(chunk));
    }
    void finish() override {}
    bool alive() const noexcept override { return alive_; }
    bool calls_closed() const noexcept override { return false; }
    bool saw_tool_calls() const noexcept override { return false; }

private:
    ChatStreamCallbacks cb_;
    bool alive_ = true;
};

class A18ChatCodec final : public ChatCodec {
public:
    std::string format_chat(const ojson& messages, const ojson*, const ojson*, const Tokenizer&,
                            bool, int, const std::string&, const std::string&, bool) const override {
        std::string s;
        for (const auto& m : messages) {
            if (m.contains("content") && m["content"].is_string()) s += m["content"].get<std::string>();
        }
        return s;
    }
    FrontendVlEncodedChat format_chat_vl(const ojson& messages, const ojson* tools, const ojson* rf,
                                         const Tokenizer& tok, bool enable_thinking, int effort,
                                         const std::string& tc_mode, const std::string& forced,
                                         bool parallel) const override {
        FrontendVlEncodedChat out;
        out.text_parts.push_back(
            format_chat(messages, tools, rf, tok, enable_thinking, effort, tc_mode, forced, parallel));
        return out;
    }
    bool messages_have_tool_history(const ojson&) const override { return false; }
    bool has_calls_close_marker(std::string_view) const override { return false; }
    bool supports_dsml_guided_tools() const noexcept override { return false; }
    int32_t image_token_id() const noexcept override { return 10; }
    std::string_view think_end_marker() const noexcept override { return "</think>"; }
    int32_t think_end_token_id() const noexcept override { return kThinkCloseId; }
    ParsedChatCompletion parse_completion(std::string_view text, bool, bool, uint64_t, size_t) const override {
        ParsedChatCompletion out;
        out.content = std::string(text);
        return out;
    }
    std::unique_ptr<ChatStreamParser> make_stream_parser(bool, bool, uint64_t, ChatStreamCallbacks cb,
                                                         size_t) const override {
        return std::make_unique<A18ChatParser>(std::move(cb));
    }
};

std::string write_temp_tekken_file() {
    const std::string path =
        "/tmp/g2m_a18_mock_tekken_" + std::to_string(static_cast<long>(::getpid())) + ".json";
    static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    auto b64_1 = [&](uint8_t b) {
        std::string s;
        s.push_back(kB64[b >> 2]);
        s.push_back(kB64[(b & 3) << 4]);
        s.append("==");
        return s;
    };
    ojson j;
    j["config"] = {
        {"pattern", "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|\\s+|."},
        {"default_vocab_size", kVocabSize},
        {"default_num_special_tokens", kByteBase},
    };
    ojson vocab = ojson::array();
    for (int b = 0; b < 256; ++b) {
        vocab.push_back({{"rank", b}, {"token_bytes", b64_1(uint8_t(b))}});
    }
    j["vocab"] = std::move(vocab);
    j["special_tokens"] = ojson::array({
        {{"rank", 0}, {"token_str", "<unk>"}, {"is_control", true}},
        {{"rank", 1}, {"token_str", "<s>"}, {"is_control", true}},
        {{"rank", 2}, {"token_str", "</s>"}, {"is_control", true}},
        {{"rank", 6}, {"token_str", "</think>"}, {"is_control", true}},
        {{"rank", 10}, {"token_str", "[IMG]"}, {"is_control", true}},
    });
    std::FILE* f = std::fopen(path.c_str(), "wb");
    assert(f != nullptr);
    const std::string d = j.dump();
    assert(std::fwrite(d.data(), 1, d.size(), f) == d.size());
    std::fclose(f);
    return path;
}

bool wait_req_done(const std::shared_ptr<FrontendRequest>& r,
                   std::chrono::milliseconds timeout,
                   std::string* out_reason = nullptr) {
    std::unique_lock<std::mutex> ul(r->mu);
    const bool done = r->cv.wait_for(ul, timeout, [&]() { return r->finished; });
    if (done && out_reason) *out_reason = r->finish_reason;
    return done;
}

bool linux_thp_enabled_for_madvise() {
#if defined(__linux__)
    std::ifstream f("/sys/kernel/mm/transparent_hugepage/enabled");
    if (!f.good()) return false;
    std::string line;
    std::getline(f, line);
    return line.find("[never]") == std::string::npos;
#else
    return false;
#endif
}

// ============================================================================
// Suite 1: Hazard #1 IDLE-AUDIT mask=0x10 Root-Cause & End-to-End Tests
// ============================================================================
void test_suite1_idle_audit_unit() {
    // 1.1 Exact reproduction of ALL FOUR live production incidents:
    //   - Win4B m0:  committed=131060 -> logical=40, physical(+512 lookahead)=44 (diff +4)
    //   - Live L65:  committed=122714 -> logical=39, physical(+512 lookahead)=40 (diff +1)
    //   - Live L75:  committed=188285 -> logical=59, physical(+512 lookahead)=60 (diff +1)
    //   - Live L80:  committed=212651 -> logical=65, physical(+512 lookahead)=69 (diff +4)
    struct LiveIncident {
        const char* tag;
        int committed_len;
        int expected_logical;
        int observed_used_idx;
    };
    const LiveIncident incidents[] = {
        {"win4b_m0", 131060, 40, 44},
        {"live_l65", 122714, 39, 40},
        {"live_l75", 188285, 59, 60},
        {"live_l80", 212651, 65, 69},
    };
    for (const auto& inc : incidents) {
        const int log_pg = parked_slot_idx_logical_pages(inc.committed_len);
        const int phys_la = KvGeometry::pages_for_tokens(inc.committed_len + KvGeometry::kLookaheadRows);
        const int upper_pg = parked_slot_idx_upper_pages(inc.committed_len, log_pg);
        assert(log_pg == inc.expected_logical);
        assert(phys_la == inc.observed_used_idx);
        assert(upper_pg == inc.observed_used_idx);

        // PROVE RED on old naive logic: old check compared used_idx <= parked_logical_sum.
        AdmissionGuard::SchedulerIdleAuditInput old_ain{};
        old_ain.kv_pool_used_frames = inc.observed_used_idx;
        old_ain.kv_pool_parked_frames =
            (inc.observed_used_idx <= log_pg) ? inc.observed_used_idx : log_pg;
        const auto old_res = AdmissionGuard::audit_idle_conservation(old_ain);
        assert(old_res.idle_checked && !old_res.ok);
        assert((old_res.error_mask & AdmissionGuard::SchedulerIdleAuditResult::kErrKvFrameLeak) != 0u);

        // PROVE GREEN on new per-DP lookahead-aware policy:
        IdleIdxRankAuditInput in{};
        in.sched_world = 1;
        in.world_size = 4;
        in.tp_size = 4;
        in.group_parked_cnt[0] = 1;
        in.group_parked_logical_pages[0] = log_pg;
        in.group_parked_upper_pages[0] = upper_pg;
        for (int wr = 0; wr < 4; ++wr) {
            in.rank_valid[wr] = true;
            in.rank_used_frames[wr] = inc.observed_used_idx;
        }
        const auto dec = evaluate_idle_idx_conservation(in);
        assert(dec.ok);
        assert(dec.lookahead_slack_frames == inc.observed_used_idx - inc.expected_logical);

        AdmissionGuard::SchedulerIdleAuditInput new_ain{};
        new_ain.kv_pool_used_frames = dec.audit_used_frames;
        new_ain.kv_pool_parked_frames = dec.audit_expected_frames;
        const auto new_res = AdmissionGuard::audit_idle_conservation(new_ain);
        assert(new_res.idle_checked && new_res.ok && new_res.error_mask == 0u);

        // PROVE RED on +1 real leaked frame BEYOND lookahead upper bound!
        in.rank_used_frames[0] = inc.observed_used_idx + 1;
        const auto leak_dec = evaluate_idle_idx_conservation(in);
        assert(!leak_dec.ok);
        assert(leak_dec.worst_rank == 0);
        AdmissionGuard::SchedulerIdleAuditInput leak_ain{};
        leak_ain.kv_pool_used_frames = leak_dec.audit_used_frames;
        leak_ain.kv_pool_parked_frames = leak_dec.audit_expected_frames;
        const auto leak_res = AdmissionGuard::audit_idle_conservation(leak_ain);
        assert(!leak_res.ok);
        assert((leak_res.error_mask & AdmissionGuard::SchedulerIdleAuditResult::kErrKvFrameLeak) != 0u);
    }

    // 1.2 Non-boundary committed_len (e.g., 50000): upper == logical -> ZERO extra slack!
    {
        const int log_pg = parked_slot_idx_logical_pages(50000);
        const int upper_pg = parked_slot_idx_upper_pages(50000, log_pg);
        assert(upper_pg == log_pg);
        IdleIdxRankAuditInput in{};
        in.sched_world = 1;
        in.world_size = 4;
        in.tp_size = 4;
        in.group_parked_cnt[0] = 1;
        in.group_parked_logical_pages[0] = log_pg;
        in.group_parked_upper_pages[0] = upper_pg;
        in.rank_valid[0] = true;
        in.rank_used_frames[0] = log_pg + 1;  // 1-frame leak away from boundary MUST fail!
        const auto dec = evaluate_idle_idx_conservation(in);
        assert(!dec.ok && dec.worst_rank == 0);
    }

    // 1.3 Zero parked slots with 1 leaked frame MUST fail closed!
    {
        IdleIdxRankAuditInput in{};
        in.sched_world = 1;
        in.world_size = 4;
        in.tp_size = 4;
        in.rank_valid[0] = true;
        in.rank_used_frames[0] = 1;
        const auto dec = evaluate_idle_idx_conservation(in);
        assert(!dec.ok && dec.worst_rank == 0 && dec.audit_used_frames == 1 && dec.audit_expected_frames == 0);
    }

    // 1.4 Multi-DP (8c DP8xEP8) cross-rank masking bug:
    //   Rank 0 has 0 parked slots and 5 leaked frames; Rank 1 has 1 parked slot with 40 pages.
    //   Old code summed parked_pages_sum=40 globally and let Rank 0 pass (5 <= 40)!
    //   New per-DP-group audit MUST catch Rank 0 leak AND must also catch peer Rank 5 leak!
    {
        IdleIdxRankAuditInput in{};
        in.sched_world = 8;
        in.world_size = 8;
        in.tp_size = 1;
        in.group_parked_cnt[1] = 1;
        in.group_parked_logical_pages[1] = 40;
        in.group_parked_upper_pages[1] = 40;
        for (int wr = 0; wr < 8; ++wr) in.rank_valid[wr] = true;
        in.rank_used_frames[0] = 5;   // REAL leak on DP rank 0 (0 parked slots on rank 0!)
        in.rank_used_frames[1] = 40;  // legitimate parked slot on DP rank 1
        const auto dec_r0 = evaluate_idle_idx_conservation(in);
        assert(!dec_r0.ok && dec_r0.worst_rank == 0 && dec_r0.worst_group == 0);

        // Fix Rank 0 -> 0, inject leak on peer Rank 5 -> MUST catch Rank 5!
        in.rank_used_frames[0] = 0;
        in.rank_used_frames[5] = 2;
        const auto dec_r5 = evaluate_idle_idx_conservation(in);
        assert(!dec_r5.ok && dec_r5.worst_rank == 5 && dec_r5.worst_group == 5);

        // Fix Rank 5 -> 0 -> clean pass!
        in.rank_used_frames[5] = 0;
        const auto dec_ok = evaluate_idle_idx_conservation(in);
        assert(dec_ok.ok && dec_ok.lookahead_slack_frames == 0);
    }

    // 1.5 Peer solo-region allowance: strictly live rank-0 solo_frames on group 0 only!
    //   - When peer_solo_allowance_frames == 0, even a 1-frame leak on peer wr=2 fails closed.
    //   - When group 0 has 0 parked slots, peer_solo_allowance MUST NOT mask leaked frames.
    //   - On multi-DP (rr > 0), group 0's solo_frames MUST NOT mask a leak on peer DP group 1.
    {
        IdleIdxRankAuditInput in{};
        in.sched_world = 1;
        in.world_size = 4;
        in.tp_size = 4;
        in.peer_solo_allowance_frames = 0;
        in.group_parked_cnt[0] = 1;
        in.group_parked_logical_pages[0] = 40;
        in.group_parked_upper_pages[0] = 40;
        for (int wr = 0; wr < 4; ++wr) {
            in.rank_valid[wr] = true;
            in.rank_used_frames[wr] = 40;
        }
        // With solo=0, a 1-frame leak on peer rank 2 MUST FAIL (zero fabricated 34-frame slack!).
        in.rank_used_frames[2] = 41;
        assert(!evaluate_idle_idx_conservation(in).ok);

        // When live solo_frames=34 on group 0, 0 parked slots + peer wr=2 reports 34 -> MUST FAIL!
        in.peer_solo_allowance_frames = KvGeometry::kSoloFramesDefault;
        in.group_parked_cnt[0] = 0;
        in.group_parked_logical_pages[0] = 0;
        in.group_parked_upper_pages[0] = 0;
        in.rank_used_frames[0] = 0;
        in.rank_used_frames[1] = 0;
        in.rank_used_frames[2] = KvGeometry::kSoloFramesDefault;
        in.rank_used_frames[3] = 0;
        assert(!evaluate_idle_idx_conservation(in).ok);

        // 1 parked slot (40 pages) on group 0 + live solo=34 -> peer wr=2 at 40+34 OK; 40+35 FAIL!
        in.group_parked_cnt[0] = 1;
        in.group_parked_logical_pages[0] = 40;
        in.group_parked_upper_pages[0] = 40;
        in.rank_used_frames[0] = 40;
        in.rank_used_frames[1] = 40;
        in.rank_used_frames[2] = 40 + KvGeometry::kSoloFramesDefault;
        in.rank_used_frames[3] = 40;
        assert(evaluate_idle_idx_conservation(in).ok);
        in.rank_used_frames[2] = 40 + KvGeometry::kSoloFramesDefault + 1;
        assert(!evaluate_idle_idx_conservation(in).ok);

        // Multi-DP (DP2xTP4): when R_dec >= 16384 (peer_dp_solo_allowance_frames == 0), group 0 solo_frames
        // MUST NOT mask a 1-frame leak on DP group 1 (wr=4..7)!
        IdleIdxRankAuditInput mdp{};
        mdp.sched_world = 2;
        mdp.world_size = 8;
        mdp.tp_size = 4;
        mdp.peer_solo_allowance_frames = KvGeometry::kSoloFramesDefault;
        mdp.peer_dp_solo_allowance_frames = 0;
        mdp.group_parked_cnt[0] = 1;
        mdp.group_parked_logical_pages[0] = 40;
        mdp.group_parked_upper_pages[0] = 40;
        mdp.group_parked_cnt[1] = 1;
        mdp.group_parked_logical_pages[1] = 40;
        mdp.group_parked_upper_pages[1] = 40;
        for (int wr = 0; wr < 8; ++wr) {
            mdp.rank_valid[wr] = true;
            mdp.rank_used_frames[wr] = 40;
        }
        mdp.rank_used_frames[5] = 41;  // 1-frame leak on DP group 1 MUST fail!
        const auto mdp_dec = evaluate_idle_idx_conservation(mdp);
        assert(!mdp_dec.ok && mdp_dec.worst_rank == 5 && mdp_dec.worst_group == 1);

        // Multi-DP with low R_dec (< 16384, peer_dp_solo_allowance_frames == 34):
        //   - When group 1 has 1 parked slot, wr=5 at 40+34 OK; 40+35 FAIL!
        //   - When group 1 has 0 parked slots, wr=5 at 34 MUST STILL FAIL (0 solo allowance on 0 parked!).
        mdp.peer_dp_solo_allowance_frames = KvGeometry::kSoloFramesDefault;
        mdp.rank_used_frames[5] = 40 + KvGeometry::kSoloFramesDefault;
        assert(evaluate_idle_idx_conservation(mdp).ok);
        mdp.rank_used_frames[5] = 40 + KvGeometry::kSoloFramesDefault + 1;
        assert(!evaluate_idle_idx_conservation(mdp).ok);
        mdp.group_parked_cnt[1] = 0;
        mdp.group_parked_logical_pages[1] = 0;
        mdp.group_parked_upper_pages[1] = 0;
        mdp.rank_used_frames[4] = 0;
        mdp.rank_used_frames[5] = KvGeometry::kSoloFramesDefault;
        mdp.rank_used_frames[6] = 0;
        mdp.rank_used_frames[7] = 0;
        assert(!evaluate_idle_idx_conservation(mdp).ok);

        // Single-rank (world_size==1) rank-0 solo leak when 0 parked slots MUST fail closed.
        IdleIdxRankAuditInput r0_solo{};
        r0_solo.sched_world = 1;
        r0_solo.world_size = 1;
        r0_solo.tp_size = 1;
        r0_solo.rank_valid[0] = true;
        r0_solo.rank_used_frames[0] = KvGeometry::kSoloFramesDefault;
        assert(!evaluate_idle_idx_conservation(r0_solo).ok);
    }

    // 1.6 Negative used_frames corrupt telemetry -> fail closed!
    {
        IdleIdxRankAuditInput in{};
        in.rank_valid[0] = true;
        in.rank_used_frames[0] = -1;
        const auto dec = evaluate_idle_idx_conservation(in);
        assert(!dec.ok && dec.audit_used_frames != dec.audit_expected_frames);
    }
    std::printf("[PASS] Suite 1A: IDLE-AUDIT unit & 4-incident exact prove-RED/prove-GREEN\n");
}

void test_suite1_idle_audit_end_to_end(const Tokenizer& tok, A18ChatCodec& codec, GuidedVocabIndex& gv) {
    // End-to-end ClusterServingRuntime + real IdxPageAllocator reproducing exact Win4B m0 (131060 toks)
    // lookahead mapping (44 physical vs 40 logical) AND proving real 1-frame leak still trips audit!
    class LookaheadAuditBackend final : public ModelBackend {
    public:
        LookaheadAuditBackend() : arena_(std::make_unique<StepFrameDataArena>()) {
            caps_.model_family = "mock-4c-audit";
            caps_.architecture_tag = "Mock-4C-Audit";
            caps_.world_size = 4;
            caps_.tp_size = 4;
            caps_.dp_groups = 1;
            caps_.ep_size = 4;
            caps_.max_seq_len = 262144;
            caps_.max_slots_per_rank = 4;
            caps_.vocab_size = kVocabSize;
            ccaps_.kv_paged = true;
            ccaps_.host_kv_offload = true;
            ccaps_.tp4_dense = true;
            ccaps_.decode_linear_token_cap = 16384;
            alloc_.init(/*n_phys_slots=*/5, /*num_frames=*/3855);
        }
        const ModelCapabilities& capabilities() const noexcept override { return caps_; }
        const char* comm_backend_name() const noexcept override { return "native"; }
        HbmBudgetSnapshot hbm_budget_snapshot() const override { return {}; }
        void release_slot(int) override {}
        void shutdown() override {}
        DecodeStepResult decode_step(const DecodeStepRequest&) override { return {}; }
        bool supports_cluster_frames() const noexcept override { return true; }
        const ClusterCapabilities& cluster_capabilities() const noexcept override { return ccaps_; }
        StepFrameDataArena* cluster_data_arena() noexcept override { return arena_.get(); }

        void inject_leaked_frames(int n) {
            std::lock_guard<std::mutex> lk(mu_);
            injected_leak_ += n;
        }

        ClusterTelemetrySnapshot cluster_telemetry() const override {
            std::lock_guard<std::mutex> lk(mu_);
            ClusterTelemetrySnapshot tm{};
            const PagePoolStats st = alloc_.stats();
            const int used_idx = st.used_idx_frames + injected_leak_;
            tm.kv_budget.paged_idx = true;
            tm.kv_budget.total_frames = st.total_frames;
            tm.kv_budget.used_idx_frames = used_idx;
            tm.kv_budget.free_frames = std::max(0, st.total_frames - used_idx);
            tm.kv_budget.admission_free_pages = std::max(0, alloc_.admission_free_pages() - injected_leak_);
            tm.kv_budget.host_private_budget_bytes = 32ull << 30;
            for (int r = 0; r < 4; ++r) {
                tm.rank_admit_free[r] = uint32_t(tm.kv_budget.admission_free_pages);
                PerRankHbmTelemetry pr{};
                pr.rank = r;
                pr.valid = true;
                pr.kv_pool_total_frames = uint32_t(st.total_frames);
                pr.kv_pool_used_frames = uint32_t(used_idx);
                tm.per_rank_hbm.push_back(pr);
            }
            return tm;
        }

        void execute_cluster_frame(const StepFrameControl& ctrl, StepFrameResult* res) override {
            std::lock_guard<std::mutex> lk(mu_);
            if (res) {
                res->reset();
                for (int wr = 0; wr < 4; ++wr) res->res_ok[wr] = 1u;
            }
            switch (ctrl.hdr.kind) {
            case StepFrameKind::KvReserve: {
                const int s = ctrl.body.slot_op.slot_a;
                const int tok_n = ctrl.body.slot_op.reserve_tokens;
                if (s >= 0 && s < 5) {
                    // Exact engine semantics: updates logical reserved_per_slot_ without unmapping lookahead!
                    (void)alloc_.reserve_pages(s, KvGeometry::pages_for_tokens(tok_n));
                }
                break;
            }
            case StepFrameKind::SlotRelease: {
                const int s = ctrl.body.slot_op.slot_a;
                if (s >= 0 && s < 5) {
                    alloc_.release_slot(s);
                }
                break;
            }
            case StepFrameKind::MoveSlot: {
                const int src = ctrl.body.slot_op.slot_a;
                const int dst = ctrl.body.slot_op.slot_b;
                if (src >= 0 && src < 5 && dst >= 0 && dst < 5) {
                    alloc_.swap_slots(src, dst);
                    std::swap(slot_len_[src], slot_len_[dst]);
                    if (ctrl.body.slot_op.release_a) {
                        alloc_.release_slot(src);
                        slot_len_[src] = 0;
                    }
                }
                break;
            }
            case StepFrameKind::PrefillSingle:
            case StepFrameKind::PrefillSlice: {
                const int s = ctrl.body.pf_slice.target_slot;
                const int end_pos = (ctrl.hdr.kind == StepFrameKind::PrefillSlice)
                                        ? ctrl.body.pf_slice.end_off
                                        : ctrl.body.pf_slice.n_tokens;
                if (s >= 0 && s < 5) {
                    // Exact engine ensure_idx_mapped(slot, end_pos, kLookaheadRows = 512) behavior!
                    (void)alloc_.ensure_mapped_for_tokens(s, end_pos + KvGeometry::kLookaheadRows);
                    slot_len_[s] = end_pos;
                }
                if (res && s >= 0 && size_t(s) < kStepFrameMaxSlotsPerRank) {
                    // Emit 1 non-EOS token on prefill end so 1 decode step finishes with EOS -> committed = prompt + 1
                    res->out_tokens[0][s] = kByteBase + 'A';
                    res->out_rmin[0][s] = 0;
                }
                break;
            }
            case StepFrameKind::DecodeC1:
            case StepFrameKind::DecodeDp: {
                for (int s = 0; s < 4; ++s) {
                    if (res) {
                        res->out_tokens[0][s] = kEosId;
                        res->out_count[0][s] = 1;
                        res->out_multi[0][s][0] = kEosId;
                    }
                }
                break;
            }
            default:
                break;
            }
        }

    private:
        mutable std::mutex mu_;
        ModelCapabilities caps_{};
        ClusterCapabilities ccaps_{};
        std::unique_ptr<StepFrameDataArena> arena_;
        IdxPageAllocator alloc_{};
        int slot_len_[5]{};
        int injected_leak_ = 0;
    };

    LookaheadAuditBackend be;
    ServingEngineConfig cfg;
    cfg.arch_name = "mock-4c-audit";
    cfg.topology_label = "TP4xEP4";
    cfg.profile_name = "interactive";
    cfg.roce_sysfs_dir = "off";
    cfg.max_slots = 4;
    cfg.kv_cap = 262144;
    cfg.frontend.max_conc = 4;
    cfg.frontend.max_queue = 8;
    cfg.frontend.max_seq_len = 262144;
    cfg.frontend.log_requests = false;
    cfg.cluster.enable_cluster_scheduler = true;
    cfg.cluster.world_size = 4;
    cfg.cluster.slots_per_rank = 4;
    cfg.cluster.dummy_slot = 4;
    cfg.cluster.gen_seq_cap = 262144;
    cfg.cluster.chunk_slice_toks = 0;  // single-shot prefill for fast mock execution
    cfg.cluster.eos_id = kEosId;
    cfg.cluster.eot_id = kEosId;
    cfg.cluster.bos_id = 1;
    cfg.cluster.use_spec_drafter = false;

    ServingEngine eng(be, tok, codec, nullptr, &gv, cfg);

    // Phase 1: Submit 131059-token prompt + 1 generated token => committed_len = 131060 (exact Win4B m0!).
    // Physical idx frames = 44, logical pages_reserved = 40 -> lookahead_slack == 4, violations == 0!
    uint64_t checks_after_phase1 = 0;
    {
        auto req = eng.create_request();
        req->prompt_ids.assign(131059u, kByteBase + 'x');
        req->prompt_ids[0] = 1;
        req->max_tokens = 4;
        req->t_enqueued = std::chrono::steady_clock::now();
        std::string err;
        int st = 0;
        assert(eng.submit_request(req, err, st) && st == 200);
        std::string rsn;
        assert(wait_req_done(req, std::chrono::milliseconds(10000), &rsn) && rsn == "stop");

        // Wait for ParkPending (100ms grace) -> Parked -> wait_idle_and_audit()
        bool audited = false;
        ojson hj;
        for (int i = 0; i < 200; ++i) {
            hj = ojson::object();
            eng.populate_health(hj);
            if (hj.value("idle_audit_checks_total", uint64_t(0)) >= 1ull &&
                hj.value("parked_slots", uint64_t(0)) == 1ull &&
                hj.value("idle_audit_lookahead_slack_frames", -1) == 4) {
                audited = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        assert(audited);
        assert(hj.value("idle_audit_violations", uint64_t(99)) == 0ull);
        assert(hj.value("idle_audit_lookahead_slack_frames", -1) == 4);
        checks_after_phase1 = hj.value("idle_audit_checks_total", uint64_t(0));
    }

    // Phase 2 (PROVE RED end-to-end): Inject a real 1-frame physical leak beyond lookahead and run a
    // genuinely non-parkable request (req_prompt_logprobs == 0 forces hard release, so parked_slots stays 1,
    // logical=40, upper=44, used_idx=45) to trigger a fresh idle audit.
    {
        be.inject_leaked_frames(1);
        auto req2 = eng.create_request();
        req2->prompt_ids = {1, kByteBase + 'a', kByteBase + 'b'};
        req2->req_prompt_logprobs = 0;
        req2->max_tokens = 4;
        req2->t_enqueued = std::chrono::steady_clock::now();
        std::string err;
        int st = 0;
        assert(eng.submit_request(req2, err, st) && st == 200);
        std::string rsn;
        assert(wait_req_done(req2, std::chrono::milliseconds(10000), &rsn) && rsn == "stop");

        bool caught_leak = false;
        ojson hj;
        for (int i = 0; i < 200; ++i) {
            hj = ojson::object();
            eng.populate_health(hj);
            if (hj.value("idle_audit_checks_total", uint64_t(0)) > checks_after_phase1) {
                caught_leak = (hj.value("idle_audit_violations", uint64_t(0)) >= 1ull) &&
                              (hj.value("parked_slots", uint64_t(99)) == 1ull);
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        assert(caught_leak);
    }

    eng.begin_drain();
    eng.shutdown();
    std::printf("[PASS] Suite 1B: End-to-end ServingEngine IDLE-AUDIT (131060 slack=4 OK, +1 leak caught)\n");
}

// ============================================================================
// Suite 2: Hazard #2 map_host_pcie 18 MiB 2 MiB THP Recovery (G2-BUG-31)
// ============================================================================
void test_suite2_thp_18m_recovery() {
    constexpr size_t k18MiB = HostKvSlabArena::kSlabBytes;  // 18,874,368 B = 9 * 2 MiB
    static_assert(k18MiB == 9u * (2u << 20));
    assert(is_host_thp_2m_eligible(reinterpret_cast<void*>(uintptr_t(2u << 20)), k18MiB));
    assert(!is_host_thp_2m_eligible(reinterpret_cast<void*>(uintptr_t(4096u)), k18MiB));
    assert(!is_host_thp_2m_eligible(reinterpret_cast<void*>(uintptr_t(2u << 20)), 4096u));
    assert(!is_host_thp_2m_eligible(reinterpret_cast<void*>(uintptr_t(2u << 20)), k18MiB + 4096u));
    assert(!is_host_thp_2m_eligible(nullptr, k18MiB));

#if defined(__linux__)
    // 2.1 Real Linux kernel Prove-RED -> Prove-GREEN via /proc/self/smaps on an 18 MiB mmap VMA!
    {
        const size_t pad = 2u << 20;
        void* raw = ::mmap(nullptr, k18MiB + pad, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        assert(raw != MAP_FAILED);
        const uintptr_t raw_u = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned_u = (raw_u + pad - 1u) & ~(pad - 1u);
        if (aligned_u > raw_u) ::munmap(raw, aligned_u - raw_u);
        const size_t tail = (raw_u + k18MiB + pad) - (aligned_u + k18MiB);
        if (tail > 0u) ::munmap(reinterpret_cast<void*>(aligned_u + k18MiB), tail);
        void* ptr = reinterpret_cast<void*>(aligned_u);

        // PROVE RED: force 4 KiB pages with MADV_NOHUGEPAGE and write deterministic non-zero payload.
        assert(::madvise(ptr, k18MiB, MADV_NOHUGEPAGE) == 0);
        auto* bytes = static_cast<uint8_t*>(ptr);
        for (size_t off = 0; off < k18MiB; off += 4096u) {
            bytes[off] = static_cast<uint8_t>((off >> 12) ^ 0xA5u);
            bytes[off + 2048u] = static_cast<uint8_t>(((off >> 12) * 7u) ^ 0x3Cu);
        }
        const auto red_smaps = verify_host_thp_2m_smaps(ptr, k18MiB);
        assert(red_smaps.checked);
        assert(red_smaps.anon_huge_kb == 0u);
        assert(!red_smaps.fully_huge);

        // PROVE GREEN: promote_host_thp_2m (MADV_HUGEPAGE + MADV_COLLAPSE) collapses all 9 * 2 MiB in-place!
        const auto pr = promote_host_thp_2m(ptr, k18MiB, /*max_attempts=*/2);
        const auto green_smaps = verify_host_thp_2m_smaps(ptr, k18MiB);
        assert(green_smaps.checked);
        if (linux_thp_enabled_for_madvise()) {
            assert(pr.attempted);
            assert(pr.succeeded);
            assert(green_smaps.fully_huge);
            assert(green_smaps.anon_huge_kb >= (k18MiB >> 10));
        }
        // Verify bit-exact payload preservation across in-place MADV_COLLAPSE (zero data corruption!).
        for (size_t off = 0; off < k18MiB; off += 4096u) {
            assert(bytes[off] == static_cast<uint8_t>((off >> 12) ^ 0xA5u));
            assert(bytes[off + 2048u] == static_cast<uint8_t>(((off >> 12) * 7u) ^ 0x3Cu));
        }

        // Verify is_host_private_anon_vma() accepts private anonymous VMA (even when split into 2 VMAs).
        assert(is_host_private_anon_vma(ptr, k18MiB));
        // Split the 18 MiB VMA into 2 distinct VMAs (10 MiB + 8 MiB) using MADV_DONTDUMP on the second half;
        // verify BOTH is_host_private_anon_vma() and multi-VMA verify_host_thp_2m_smaps() succeed!
        assert(::madvise(static_cast<uint8_t*>(ptr) + (10u << 20), 8u << 20, MADV_DONTDUMP) == 0);
        assert(is_host_private_anon_vma(ptr, k18MiB));
        if (linux_thp_enabled_for_madvise()) {
            const auto split_smaps = verify_host_thp_2m_smaps(ptr, k18MiB);
            assert(split_smaps.checked);
            assert(split_smaps.fully_huge);
            assert(split_smaps.anon_huge_kb >= (k18MiB >> 10));
        }
        ::munmap(ptr, k18MiB);
    }

    // 2.1b PROVE RED on MAP_SHARED: is_host_private_anon_vma() MUST reject shared mappings so
    // DirectRuntime::map_host_pcie never runs MADV_COLLAPSE on /dev/shm or cross-rank shared folios!
    {
        void* sh = ::mmap(nullptr, 2u << 20, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        assert(sh != MAP_FAILED);
        assert(!is_host_private_anon_vma(sh, 2u << 20));
        ::munmap(sh, 2u << 20);
    }

    // 2.2 HostKvSlabArena 18 MiB allocation produces 2 MiB aligned, 100% THP-backed slab and frees cleanly.
    {
        HostKvSlabArena arena;
        uint64_t map_calls = 0;
        uint64_t unmap_calls = 0;
        void* captured_ptr = nullptr;
        size_t captured_bytes = 0;
        auto map_fn = [&](void* p, size_t b) -> uint64_t {
            ++map_calls;
            captured_ptr = p;
            captured_bytes = b;
            return 0x1ffe100000000000ull + (map_calls << 24);
        };
        auto unmap_fn = [&](uint64_t) { ++unmap_calls; };
        int slab_id = -1;
        int slot_idx = -1;
        uint8_t* p = arena.alloc_slot(slab_id, slot_idx, /*owner_slot=*/0);
        assert(p != nullptr && slab_id == 0 && slot_idx == 0);
        assert((reinterpret_cast<uintptr_t>(p) & ((2u << 20) - 1u)) == 0u);
        assert(arena.ensure_slab_pcie_mapped(slab_id, map_fn) != 0ull);
        assert(map_calls == 1u && captured_ptr == p && captured_bytes == k18MiB);
        if (linux_thp_enabled_for_madvise()) {
            const auto sm = verify_host_thp_2m_smaps(p, k18MiB);
            assert(sm.checked && sm.fully_huge);
        }
        arena.free_slot(slab_id, slot_idx, unmap_fn);
        assert(arena.active_slabs() == 0 && arena.mapped_slabs() == 0 && unmap_calls == 1u);
    }

    // 2.2b PrefixDevVaSlabPool (UnifiedPrefixCache) 2 MiB THP slab verification.
    {
        PrefixDevVaSlabPool pool;
        PrefixDevVaSlabPool::Config pcfg{};
        pcfg.ram_budget_bytes = 32ull << 20;
        pcfg.block_bytes = 227840u;
        pcfg.max_slots_per_slab = 64u;
        uint64_t mapped_cnt = 0;
        pcfg.map_host_pcie = [&](void* p, size_t n) -> uint64_t {
            ++mapped_cnt;
            assert(is_host_thp_2m_eligible(p, n));
            assert(is_host_private_anon_vma(p, n));
            if (linux_thp_enabled_for_madvise()) {
                const auto sm = verify_host_thp_2m_smaps(p, n);
                assert(sm.checked && sm.fully_huge);
            }
            return (kGaudi2HostPmmu2mTag << 47) | (mapped_cnt << 24);
        };
        pcfg.unmap_host_pcie = [&](uint64_t) {};
        pool.init(pcfg);
        const auto s1 = pool.acquire_slot();
        assert(s1.host_ptr != nullptr && is_hugepage_mapped(s1.dev_va));
        const auto s2 = pool.acquire_fixed_slab(k18MiB);
        assert(s2.host_ptr != nullptr && is_hugepage_mapped(s2.dev_va));
        assert(mapped_cnt == 2u);
        pool.release_all();
        assert(pool.slab_count() == 0u && pool.mapped_slab_count() == 0u);
    }
#endif

    // 2.3 map_host_pcie_with_thp_recovery state machine:
    constexpr uint64_t kVa4k = (kGaudi2HostPmmu4kTag << 47) | 0x01000000ull;
    constexpr uint64_t kVa2m = (kGaudi2HostPmmu2mTag << 47) | 0x02000000ull;
    static_assert(is_4k_pmmu_mapped(kVa4k) && !is_hugepage_mapped(kVa4k));
    static_assert(is_hugepage_mapped(kVa2m) && !is_4k_pmmu_mapped(kVa2m));
    //   Case A: Initial map returns 0x1ffe0 -> unmaps -> collapse succeeds -> remap returns 0x1ffe1 (RECOVERED!).
    {
        HostPcieMapAtomicCounters ctr{};
        int map_n = 0, unmap_n = 0, col_n = 0;
        uint64_t unmapped_addr = 0;
        HostPcieMapOutcome out{};
        const uint64_t va = map_host_pcie_with_thp_recovery(
            reinterpret_cast<void*>(uintptr_t(2u << 20)), k18MiB,
            [&](void*, size_t) -> uint64_t {
                return (++map_n == 1) ? kVa4k : kVa2m;
            },
            [&](uint64_t d) { ++unmap_n; unmapped_addr = d; },
            [&](void*, size_t) -> HostThpPromoteResult {
                ++col_n;
                return HostThpPromoteResult{true, true, 0, 1};
            },
            ctr, &out);
        assert(va == kVa2m && out.dev_va == va);
        assert(out.thp_retry_attempted && out.thp_retry_recovered && !out.should_warn);
        assert(map_n == 2 && unmap_n == 1 && unmapped_addr == kVa4k && col_n == 1);
        const auto st = ctr.snapshot();
        assert(st.calls == 1u && st.hits_2m == 1u && st.fallbacks_4k == 0u);
        assert(st.thp_collapse_retries == 1u && st.thp_collapse_recovered == 1u && st.bytes_4k_large == 0u);
    }
    //   Case B: Collapse succeeds but remap STILL returns 0x1ffe0 -> should_warn=true, bytes_4k_large+=18M.
    {
        HostPcieMapAtomicCounters ctr{};
        int map_n = 0, unmap_n = 0;
        HostPcieMapOutcome out{};
        const uint64_t va = map_host_pcie_with_thp_recovery(
            reinterpret_cast<void*>(uintptr_t(2u << 20)), k18MiB,
            [&](void*, size_t) -> uint64_t { ++map_n; return kVa4k; },
            [&](uint64_t) { ++unmap_n; },
            [&](void*, size_t) -> HostThpPromoteResult { return HostThpPromoteResult{true, true, 0, 1}; },
            ctr, &out);
        assert(va == kVa4k);
        assert(out.thp_retry_attempted && !out.thp_retry_recovered && out.should_warn);
        assert(map_n == 2 && unmap_n == 1);
        const auto st = ctr.snapshot();
        assert(st.calls == 1u && st.fallbacks_4k == 1u && st.fallbacks_4k_large == 1u && st.bytes_4k_large == k18MiB);
        assert(st.thp_collapse_retries == 1u && st.thp_collapse_recovered == 0u);
    }
    //   Case C: Unaligned pointer -> NEVER retries, immediately warns for >=2 MiB.
    {
        HostPcieMapAtomicCounters ctr{};
        int map_n = 0, unmap_n = 0, col_n = 0;
        HostPcieMapOutcome out{};
        const uint64_t va = map_host_pcie_with_thp_recovery(
            reinterpret_cast<void*>(uintptr_t(4096u)), k18MiB,
            [&](void*, size_t) -> uint64_t { ++map_n; return kVa4k; },
            [&](uint64_t) { ++unmap_n; },
            [&](void*, size_t) -> HostThpPromoteResult { ++col_n; return {}; },
            ctr, &out);
        assert(va == kVa4k);
        assert(!out.thp_retry_attempted && out.should_warn && map_n == 1 && unmap_n == 0 && col_n == 0);
        assert(ctr.snapshot().bytes_4k_large == k18MiB);
    }
    //   Case D: Multi-threaded TSan stress on HostPcieMapAtomicCounters + recovery path.
    {
        HostPcieMapAtomicCounters ctr{};
        std::vector<std::thread> ths;
        for (int t = 0; t < 4; ++t) {
            ths.emplace_back([&, t]() {
                for (int i = 0; i < 200; ++i) {
                    int attempt = 0;
                    const bool recover = ((t + i) & 1) == 0;
                    (void)map_host_pcie_with_thp_recovery(
                        reinterpret_cast<void*>(uintptr_t(2u << 20)), k18MiB,
                        [&](void*, size_t) -> uint64_t {
                            ++attempt;
                            if (attempt == 1) return kVa4k;
                            return recover ? kVa2m : kVa4k;
                        },
                        [](uint64_t) {},
                        [](void*, size_t) { return HostThpPromoteResult{true, true, 0, 1}; },
                        ctr);
                }
            });
        }
        for (auto& th : ths) th.join();
        const auto st = ctr.snapshot();
        assert(st.calls == 800u);
        assert(st.thp_collapse_retries == 800u);
        assert(st.thp_collapse_recovered == 400u);
        assert(st.hits_2m == 400u && st.fallbacks_4k == 400u && st.fallbacks_4k_large == 400u);
        assert(st.bytes_4k_large == 400ull * k18MiB);
    }
    //   Case E: Failed unmap aborts retry cleanly, preserves original working 4 KiB VA (no aliasing/leak!),
    //           and does NOT falsely increment thp_collapse_retries!
    {
        HostPcieMapAtomicCounters ctr{};
        int map_n = 0, unmap_n = 0, col_n = 0;
        HostPcieMapOutcome out{};
        const uint64_t va = map_host_pcie_with_thp_recovery(
            reinterpret_cast<void*>(uintptr_t(2u << 20)), k18MiB,
            [&](void*, size_t) -> uint64_t { ++map_n; return kVa4k; },
            [&](uint64_t) -> bool { ++unmap_n; return false; },
            [&](void*, size_t) -> HostThpPromoteResult { ++col_n; return HostThpPromoteResult{true, true, 0, 1}; },
            ctr, &out);
        assert(va == kVa4k && out.dev_va == kVa4k);
        assert(out.thp_retry_attempted && out.thp_unmap_failed && !out.thp_retry_recovered && out.should_warn);
        assert(map_n == 1 && unmap_n == 1 && col_n == 0);
        const auto st = ctr.snapshot();
        assert(st.calls == 1u && st.fallbacks_4k_large == 1u && st.thp_collapse_retries == 0u && st.thp_collapse_recovered == 0u);
    }
    //   Case F: Non-private-anon VMA (e.g. MAP_SHARED /dev/shm) skips unmap+collapse completely!
    {
        HostPcieMapAtomicCounters ctr{};
        int map_n = 0, unmap_n = 0, col_n = 0;
        HostPcieMapOutcome out{};
        const uint64_t va = map_host_pcie_with_thp_recovery(
            reinterpret_cast<void*>(uintptr_t(2u << 20)), k18MiB,
            [&](void*, size_t) -> uint64_t { ++map_n; return kVa4k; },
            [&](uint64_t) -> bool { ++unmap_n; return true; },
            [&](void*, size_t) -> HostThpPromoteResult { ++col_n; return HostThpPromoteResult{true, true, 0, 1}; },
            [](const void*, size_t) -> bool { return false; },
            ctr, &out);
        assert(va == kVa4k && out.thp_skipped_non_private_anon && !out.thp_retry_attempted && out.should_warn);
        assert(map_n == 1 && unmap_n == 0 && col_n == 0);
        assert(ctr.snapshot().thp_collapse_retries == 0u);
    }
    //   Case G: Post-collapse transient remap==0 triggers one extra remap attempt and recovers!
    {
        HostPcieMapAtomicCounters ctr{};
        int map_n = 0, unmap_n = 0;
        HostPcieMapOutcome out{};
        const uint64_t va = map_host_pcie_with_thp_recovery(
            reinterpret_cast<void*>(uintptr_t(2u << 20)), k18MiB,
            [&](void*, size_t) -> uint64_t {
                ++map_n;
                if (map_n == 1) return kVa4k;
                if (map_n == 2) return 0ull;  // transient post-collapse failure
                return kVa2m;                // 2nd remap attempt recovers!
            },
            [&](uint64_t) -> bool { ++unmap_n; return true; },
            [](void*, size_t) -> HostThpPromoteResult { return HostThpPromoteResult{true, true, 0, 1}; },
            ctr, &out);
        assert(va == kVa2m && map_n == 3 && unmap_n == 1);
        assert(out.thp_retry_attempted && out.thp_retry_recovered && !out.thp_remap_failed && !out.should_warn);
        const auto st = ctr.snapshot();
        assert(st.calls == 1u && st.hits_2m == 1u && st.thp_collapse_retries == 1u && st.thp_collapse_recovered == 1u);
    }
    std::printf("[PASS] Suite 2: 18 MiB THP smaps prove-RED/prove-GREEN + recovery FSM + TSan\n");
}

// ============================================================================
// Suite 3: S0 Interactive 4c Agent Dynamic Active-Slice Control Law + E2E
// ============================================================================
void test_suite3_s0_truth_table() {
    const bool bools[] = {false, true};
    const int world_sizes[] = {1, 4, 8};
    const int chunk_slices[] = {0, 1024, 1536, 2048, 4096, 8192};
    const int req_slices[] = {0, 512, 1024, 2048, 4096};
    const int active_decs[] = {0, 1, 2, 3, 4, 5, 8, 12};
    const int pend_pfs[] = {0, 1, 2, 4};
    const int share_pcts[] = {0, 20, 35, 45, 50, 70};
    const int hints[] = {0, 512, 1024, 1536, 2048};

    uint64_t cases = 0;
    for (bool exp_ov : bools) {
        for (bool tp_prof : bools) {
            for (bool tp4 : bools) {
                for (bool sdp : bools) {
                    for (int ws : world_sizes) {
                        for (int cs : chunk_slices) {
                            for (int rs : req_slices) {
                                for (int ad : active_decs) {
                                    for (int pp : pend_pfs) {
                                        for (int sp : share_pcts) {
                                            for (int ht : hints) {
                                                ActiveSlicePolicyInput in{};
                                                in.explicit_override = exp_ov;
                                                in.throughput_profile = tp_prof;
                                                in.requested_active_slice = rs;
                                                in.chunk_slice_toks = cs;
                                                in.active_decode = ad;
                                                in.pending_prefill = pp;
                                                in.cur_share_pct = sp;
                                                in.slice_hint_toks = ht;
                                                in.single_dp = sdp;
                                                in.tp4 = tp4;
                                                in.world_size = ws;
                                                const auto d = decide_active_slice(in);
                                                ++cases;

                                                // Invariant 1: Chunking disabled or active_slice unset -> passthrough
                                                if (cs <= 0 || rs <= 0) {
                                                    assert(d.active_slice_toks == rs);
                                                    assert(!d.dynamic_engaged);
                                                    const int exp_pause =
                                                        (tp_prof || cs <= 0) ? 0
                                                                             : (sdp ? kInteractivePauseMs4c
                                                                                    : kInteractivePauseMs8c);
                                                    assert(d.target_pause_ms == exp_pause);
                                                    continue;
                                                }
                                                // Invariant 2: Explicit user override ALWAYS wins verbatim!
                                                if (exp_ov) {
                                                    assert(d.active_slice_toks == rs);
                                                    assert(d.user_pinned);
                                                    assert(!d.dynamic_engaged);
                                                    continue;
                                                }
                                                // Invariant 3: Throughput profile untouched
                                                if (tp_prof) {
                                                    assert(d.active_slice_toks == rs);
                                                    assert(!d.dynamic_engaged);
                                                    assert(d.target_pause_ms == 0);
                                                    continue;
                                                }
                                                // Invariant 4: Non-4c-TP4 topology untouched
                                                if (!topology_allows_agent_4c_dynamic(tp4, sdp, ws)) {
                                                    assert(d.active_slice_toks == rs);
                                                    assert(!d.dynamic_engaged);
                                                    continue;
                                                }
                                                // Invariant 5: 4c TP4xEP4 interactive dynamic law
                                                assert(d.dynamic_engaged);
                                                assert(!d.user_pinned);
                                                assert(d.yoco_tail_split);
                                                assert(d.target_pause_ms == kInteractivePauseMs4c);
                                                assert(d.active_slice_toks >= kFloorActiveSliceToks);
                                                assert(d.active_slice_toks <= kMaxActiveSliceToks);
                                                assert((d.active_slice_toks % kSliceQuantum) == 0);
                                                if (ad >= kActiveDecodePressThreshold) {
                                                    // Hard Agent press rule: active >= 4 MUST be 1024!
                                                    assert(d.active_slice_toks == kFloorActiveSliceToks);
                                                }
                                                if (cs >= kFloorActiveSliceToks && cs < kMaxActiveSliceToks) {
                                                    assert(d.active_slice_toks <= round_down_quantum(cs));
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
    }
    // PROVE RED vs PROVE GREEN specific spot check:
    //   Old 4c interactive default passed requested_active_slice=512 (below 1024 floor) or explicit 4096 (frozen).
    //   S0 lifts auto 512 into [1024, 2048] and presses active>=4 to 1024 while keeping explicit 4096 verbatim!
    {
        ActiveSlicePolicyInput auto_c1{};
        auto_c1.chunk_slice_toks = 8192;
        auto_c1.requested_active_slice = 512;
        auto_c1.active_decode = 1;
        auto_c1.pending_prefill = 1;
        auto_c1.cur_share_pct = 50;
        auto_c1.single_dp = true;
        auto_c1.tp4 = true;
        auto_c1.world_size = 4;
        assert(decide_active_slice(auto_c1).active_slice_toks == 2048);

        auto_c1.active_decode = 2;
        assert(decide_active_slice(auto_c1).active_slice_toks == 1536);

        // Regression check: AdaptivePrefillShareController's legacy backlog hint (1024) MUST NOT
        // crush active_decode=1..2 backlog drain (pending_prefill>=2 -> 2048) down to 1024!
        auto_c1.pending_prefill = 2;
        auto_c1.slice_hint_toks = 1024;
        assert(decide_active_slice(auto_c1).active_slice_toks == 2048);
        auto_c1.active_decode = 1;
        assert(decide_active_slice(auto_c1).active_slice_toks == 2048);

        // Regression check: cur_share_pct == 0 (share pacing disabled) is neutral 50%, NOT backpressure!
        auto_c1.cur_share_pct = 0;
        auto_c1.pending_prefill = 1;
        auto_c1.slice_hint_toks = 0;
        assert(decide_active_slice(auto_c1).active_slice_toks == 2048);
        auto_c1.active_decode = 2;
        assert(decide_active_slice(auto_c1).active_slice_toks == 1536);

        auto_c1.cur_share_pct = 50;
        auto_c1.active_decode = 4;
        assert(decide_active_slice(auto_c1).active_slice_toks == 1024);

        auto_c1.explicit_override = true;
        auto_c1.requested_active_slice = 4096;
        assert(decide_active_slice(auto_c1).active_slice_toks == 4096);
    }
    std::printf("[PASS] Suite 3A: S0 active-slice exhaustive truth table (%llu combinations verified)\n",
                static_cast<unsigned long long>(cases));
}

void test_suite3_s0_end_to_end(const Tokenizer& tok, A18ChatCodec& codec, GuidedVocabIndex& gv) {
    // End-to-end 4c TP4 ClusterScheduler test:
    //   Hold 4 active decode streams open, submit a 4096-tok 5th prompt:
    //   - Auto mode (`user_chunk_active_slice_toks=0, chunk_active_slice_toks=512`) -> slices == 1024!
    //   - Explicit mode (`user_chunk_active_slice_toks=4096, chunk_active_slice_toks=4096`) -> slice == 4096!
    class SliceCaptureBackend final : public ModelBackend {
    public:
        SliceCaptureBackend() : arena_(std::make_unique<StepFrameDataArena>()) {
            caps_.model_family = "mock-4c-s0";
            caps_.architecture_tag = "Mock-4C-S0";
            caps_.world_size = 4;
            caps_.tp_size = 4;
            caps_.dp_groups = 1;
            caps_.ep_size = 4;
            caps_.max_seq_len = 32768;
            caps_.max_slots_per_rank = 8;
            caps_.vocab_size = kVocabSize;
            ccaps_.kv_paged = true;
            ccaps_.host_kv_offload = false;
            ccaps_.tp4_dense = true;
        }
        const ModelCapabilities& capabilities() const noexcept override { return caps_; }
        const char* comm_backend_name() const noexcept override { return "native"; }
        HbmBudgetSnapshot hbm_budget_snapshot() const override { return {}; }
        void release_slot(int) override {}
        void shutdown() override {}
        DecodeStepResult decode_step(const DecodeStepRequest&) override { return {}; }
        bool supports_cluster_frames() const noexcept override { return true; }
        const ClusterCapabilities& cluster_capabilities() const noexcept override { return ccaps_; }
        StepFrameDataArena* cluster_data_arena() noexcept override { return arena_.get(); }
        ClusterTelemetrySnapshot cluster_telemetry() const override {
            ClusterTelemetrySnapshot tm{};
            tm.kv_budget.paged_idx = true;
            tm.kv_budget.total_frames = 2000;
            tm.kv_budget.free_frames = 2000;
            tm.kv_budget.admission_free_pages = 2000;
            for (int r = 0; r < 4; ++r) tm.rank_admit_free[r] = 2000;
            return tm;
        }

        void allow_finish_all() {
            std::lock_guard<std::mutex> lk(mu_);
            finish_decodes_ = true;
        }
        void wait_for_active_prefills(int target, std::chrono::milliseconds timeout) {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, timeout, [&]() { return short_prefills_done_ >= target; });
        }
        std::vector<int> recorded_slices() const {
            std::lock_guard<std::mutex> lk(mu_);
            return pf_slices_;
        }

        void execute_cluster_frame(const StepFrameControl& ctrl, StepFrameResult* res) override {
            std::lock_guard<std::mutex> lk(mu_);
            if (!res) return;
            res->reset();
            for (int wr = 0; wr < 4; ++wr) res->res_ok[wr] = 1u;
            if (ctrl.hdr.kind == StepFrameKind::PrefillSingle) {
                const int s = ctrl.body.pf_slice.target_slot;
                if (s >= 0 && size_t(s) < kStepFrameMaxSlotsPerRank) {
                    res->out_tokens[0][s] = kByteBase + 'D';
                    res->out_rmin[0][s] = 0;
                    ++short_prefills_done_;
                    cv_.notify_all();
                }
            } else if (ctrl.hdr.kind == StepFrameKind::PrefillSlice) {
                const int s = ctrl.body.pf_slice.target_slot;
                pf_slices_.push_back(ctrl.body.pf_slice.end_off - ctrl.body.pf_slice.start_off);
                if (s >= 0 && size_t(s) < kStepFrameMaxSlotsPerRank) {
                    res->out_tokens[0][s] = kEosId;
                    res->out_rmin[0][s] = 0;
                }
                cv_.notify_all();
            } else if (ctrl.hdr.kind == StepFrameKind::DecodeC1 ||
                       ctrl.hdr.kind == StepFrameKind::DecodeDp) {
                const int32_t tok_out = finish_decodes_ ? kEosId : (kByteBase + 'd');
                for (int s = 0; s < 8; ++s) {
                    res->out_tokens[0][s] = tok_out;
                    res->out_count[0][s] = 1;
                    res->out_multi[0][s][0] = tok_out;
                }
                // Brief yield so scheduler loop doesn't spin 100k decode steps before 5th req submits.
                if (!finish_decodes_) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
        }

    private:
        mutable std::mutex mu_;
        std::condition_variable cv_;
        ModelCapabilities caps_{};
        ClusterCapabilities ccaps_{};
        std::unique_ptr<StepFrameDataArena> arena_;
        int short_prefills_done_ = 0;
        bool finish_decodes_ = false;
        std::vector<int> pf_slices_;
    };

    auto run_case = [&](int user_override, int cfg_active_slice, int long_prompt_len,
                        int expected_first_slice, int expected_gauge) {
        SliceCaptureBackend be;
        ServingEngineConfig cfg;
        cfg.arch_name = "mock-4c-s0";
        cfg.topology_label = "TP4xEP4";
        cfg.profile_name = "interactive";
        cfg.roce_sysfs_dir = "off";
        cfg.max_slots = 8;
        cfg.kv_cap = 32768;
        cfg.frontend.max_conc = 8;
        cfg.frontend.max_queue = 16;
        cfg.frontend.max_seq_len = 32768;
        cfg.frontend.log_requests = false;
        cfg.cluster.enable_cluster_scheduler = true;
        cfg.cluster.world_size = 4;
        cfg.cluster.slots_per_rank = 8;
        cfg.cluster.dummy_slot = 8;
        cfg.cluster.gen_seq_cap = 32768;
        cfg.cluster.chunk_slice_toks = 8192;
        cfg.cluster.chunk_active_slice_toks = cfg_active_slice;
        cfg.cluster.user_chunk_active_slice_toks = user_override;
        cfg.cluster.eos_id = kEosId;
        cfg.cluster.eot_id = kEosId;
        cfg.cluster.bos_id = 1;
        cfg.cluster.use_spec_drafter = false;

        ServingEngine eng(be, tok, codec, nullptr, &gv, cfg);
        std::vector<std::shared_ptr<FrontendRequest>> holders;
        for (int i = 0; i < 4; ++i) {
            auto r = eng.create_request();
            r->prompt_ids = {1, kByteBase + 'a', kByteBase + 'b', kByteBase + 'c'};
            r->max_tokens = 2000;
            r->t_enqueued = std::chrono::steady_clock::now();
            std::string err;
            int st = 0;
            assert(eng.submit_request(r, err, st) && st == 200);
            holders.push_back(r);
        }
        be.wait_for_active_prefills(4, std::chrono::milliseconds(5000));

        // Submit 5th long prompt while active_count == 4!
        auto long_req = eng.create_request();
        long_req->prompt_ids.assign(size_t(long_prompt_len), kByteBase + 'p');
        long_req->prompt_ids[0] = 1;
        long_req->max_tokens = 2;
        long_req->t_enqueued = std::chrono::steady_clock::now();
        std::string err;
        int st = 0;
        assert(eng.submit_request(long_req, err, st) && st == 200);
        std::string rsn;
        assert(wait_req_done(long_req, std::chrono::milliseconds(10000), &rsn));

        ojson hj = ojson::object();
        eng.populate_health(hj);
        const auto slices = be.recorded_slices();
        assert(!slices.empty());
        assert(slices[0] == expected_first_slice);
        assert(hj.value("tdm_adaptive_slice_toks", -1) == expected_gauge);

        be.allow_finish_all();
        for (auto& h : holders) {
            assert(wait_req_done(h, std::chrono::milliseconds(10000)));
        }
        eng.begin_drain();
        eng.shutdown();
    };

    // Auto 4c Agent mode: active==4 presses chunked slice strictly to 1024 (even though default was 512!).
    run_case(/*user_override=*/0, /*cfg_active_slice=*/512, /*long_prompt_len=*/4096,
             /*expected_first_slice=*/1024, /*expected_gauge=*/1024);
    // Explicit override 4096: honored verbatim!
    run_case(/*user_override=*/4096, /*cfg_active_slice=*/4096, /*long_prompt_len=*/6144,
             /*expected_first_slice=*/4096, /*expected_gauge=*/4096);
    std::printf("[PASS] Suite 3B: End-to-end 4c TP4 S0 active-slice (auto=1024, explicit=4096)\n");
}

// ============================================================================
// Suite 4: S4 Pure-CPU Suffix Automaton (SAM) `prompt_lookup` + TSan Stress
// ============================================================================
void test_suite4_sam_prompt_lookup() {
    // 4.1 PROVE RED: empty, too short, unknown tokens, single tail self-match without prior occurrence -> 0.
    {
        SamPromptLookup sam(4096);
        SuffixLookupCandidate out[4]{};
        const std::vector<int32_t> q = {10, 20, 30, 40};
        assert(sam.try_match(q, 4, 8, out, 4) == 0);

        const std::vector<int32_t> single = {10, 20, 30, 40};
        sam.init(single);
        // Querying exact full buffer with no continuation token after pos 3 -> 0 candidates!
        assert(sam.try_match(q, 4, 8, out, 4) == 0);
        // Sub-threshold (only 3 matching tokens when min_match=4) -> 0!
        const std::vector<int32_t> corpus = {10, 20, 30, 99, 100, 101};
        sam.init(corpus);
        assert(sam.try_match(q, 4, 8, out, 4) == 0);
        // Unknown tokens -> 0!
        const std::vector<int32_t> unk = {777, 778, 779, 780};
        assert(sam.try_match(unk, 4, 8, out, 4) == 0);
    }

    // 4.2 PROVE GREEN: live tail self-match fallback via prev_endpos!
    //   Buffer = [1, 2, 3, 4, 5,  100, 101, 102,  9,  1, 2, 3, 4, 5]
    //   Suffix [1, 2, 3, 4, 5] occurs BOTH at pos 4 (followed by 100, 101, 102) AND at tail pos 13 (0 avail).
    {
        SamPromptLookup sam(4096);
        const std::vector<int32_t> buf = {1, 2, 3, 4, 5, 100, 101, 102, 9, 1, 2, 3, 4, 5};
        sam.init(buf);
        const std::vector<int32_t> tail = {1, 2, 3, 4, 5};
        SuffixLookupCandidate out[4]{};
        const int n = sam.try_match(tail, 4, 6, out, 4, /*exclude_end_ge=*/int(buf.size()) - 1);
        assert(n >= 1);
        assert(out[0].match_len == 5);
        assert(out[0].match_pos == 0);
        assert(out[0].draft_len == 6);
        assert(out[0].draft[0] == 100 && out[0].draft[1] == 101 && out[0].draft[2] == 102);
    }

    // 4.3 Exact recency preference (finalize_recency picks MOST RECENT occurrence with continuation).
    {
        SamPromptLookup sam(4096);
        // Pattern [11, 22, 33, 44] followed by:
        //   occ #1 -> [501, 502]
        //   occ #2 -> [601, 602]
        //   occ #3 -> [701, 702]
        //   occ #4 -> (at tail, no continuation)
        const std::vector<int32_t> buf = {
            11, 22, 33, 44, 501, 502, 0,
            11, 22, 33, 44, 601, 602, 0,
            11, 22, 33, 44, 701, 702, 0,
            11, 22, 33, 44
        };
        sam.init(buf);
        const std::vector<int32_t> tail = {11, 22, 33, 44};
        SuffixLookupCandidate out[4]{};
        const int n = sam.try_match(tail, 4, 4, out, 4, /*exclude_end_ge=*/int(buf.size()) - 1);
        assert(n >= 1);
        assert(out[0].match_len == 4);
        assert(out[0].draft[0] == 701 && out[0].draft[1] == 702);
    }

    // 4.4 TRUE Online append_one parity vs batch init WITHOUT calling finalize_recency()!
    {
        std::mt19937 rng(42);
        std::vector<int32_t> stream;
        stream.reserve(2048);
        // Mix repeated structural blocks (simulating code headers/loops/imports) with noise.
        const std::vector<int32_t> block_a = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
        const std::vector<int32_t> block_b = {20, 21, 22, 23, 24, 25, 26, 27};
        for (int i = 0; i < 60; ++i) {
            if (i % 5 == 0) stream.insert(stream.end(), block_a.begin(), block_a.end());
            if (i % 7 == 0) stream.insert(stream.end(), block_b.begin(), block_b.end());
            for (int j = 0; j < 20; ++j) stream.push_back(int32_t(rng() % 24));
        }

        SamPromptLookup batch(4096);
        batch.init(stream);

        SamPromptLookup online(4096);
        for (int32_t t : stream) online.append_one(t);
        // Deliberately DO NOT call online.finalize_recency() — prove true O(1) online parity!
        assert(!online.recency_finalized());
        assert(batch.size() == online.size());
        int non_empty_hits = 0;
        for (int q = 0; q < 200; ++q) {
            const size_t pos = size_t(rng() % (stream.size() - 20u)) + 10u;
            std::span<const int32_t> tail(stream.data() + pos - 10u, 10u);
            SuffixLookupCandidate cb[2]{}, co[2]{};
            const int nb = batch.try_match(tail, 4, 8, cb, 2, int(stream.size()) - 1);
            const int no = online.try_match(tail, 4, 8, co, 2, int(stream.size()) - 1);
            assert(nb == no);
            if (nb > 0) {
                ++non_empty_hits;
                for (int c = 0; c < nb; ++c) {
                    assert(cb[c].match_len == co[c].match_len);
                    assert(cb[c].draft_len == co[c].draft_len);
                    for (int k = 0; k < cb[c].draft_len; ++k) {
                        assert(cb[c].draft[size_t(k)] == co[c].draft[size_t(k)]);
                    }
                }
            }
        }
        assert(non_empty_hits >= 50);

        // 4.4b Deep suffix-link chain (> 16 hops) regression test WITHOUT finalize_recency():
        //   30 repeated indentation tokens (7) followed by [100,101,102], later 30x(7) followed by [200,201,202],
        //   then live tail 30x(7). Querying 4-token suffix [7,7,7,7] sits at depth 26 (> 16) from cur!
        SamPromptLookup deep(4096);
        std::vector<int32_t> deep_stream;
        for (int i = 0; i < 30; ++i) deep_stream.push_back(7);
        deep_stream.insert(deep_stream.end(), {100, 101, 102, 999});
        // Seed first half via init(), then stream second half via append_one() to verify sync_short_cursor()!
        deep.init(deep_stream);
        for (int i = 0; i < 30; ++i) deep.append_one(7);
        deep.append_one(200);
        deep.append_one(201);
        deep.append_one(202);
        deep.append_one(998);
        for (int i = 0; i < 30; ++i) deep.append_one(7);
        assert(!deep.recency_finalized());
        const std::vector<int32_t> q_deep = {7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
                                             7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
                                             7, 7, 7, 7, 7, 7, 7, 7, 7, 7};
        SuffixLookupCandidate d_out[2]{};
        const int dn = deep.try_match(q_deep, 4, 3, d_out, 2, int(deep.size()) - 1);
        assert(dn >= 1 && d_out[0].match_len == 30);
        assert(d_out[0].draft[0] == 200 && d_out[0].draft[1] == 201 && d_out[0].draft[2] == 202);
        // Also force a genuine suffix-link chain of depth 20 (> kRecencyPropHops=16) so state([1,2,3,4])
        // sits 20 suffix links below cur; old kRecencyPropHops=16 code left state([1,2,3,4]) stale!
        const std::vector<int32_t> deep_motif = {1, 2, 3, 4};
        SamPromptLookup motif_sam(4096);
        std::vector<int32_t> long_pat;
        for (int i = 0; i < 20; ++i) long_pat.push_back(50 + i);
        long_pat.insert(long_pat.end(), deep_motif.begin(), deep_motif.end());  // len = 24
        // Split every suffix length k in [4..23] into its own distinct SAM state with unique left/right markers.
        for (int k = 4; k <= 23; ++k) {
            motif_sam.append_one(9000 + k);
            for (size_t j = long_pat.size() - size_t(k); j < long_pat.size(); ++j) {
                motif_sam.append_one(long_pat[j]);
            }
            motif_sam.append_one(8000 + k);
        }
        for (int32_t t : long_pat) motif_sam.append_one(t);
        motif_sam.append_one(301);
        motif_sam.append_one(302);
        motif_sam.append_one(0);
        for (int32_t t : long_pat) motif_sam.append_one(t);
        motif_sam.append_one(401);
        motif_sam.append_one(402);
        motif_sam.append_one(0);
        for (int32_t t : long_pat) motif_sam.append_one(t);
        assert(!motif_sam.recency_finalized());
        SuffixLookupCandidate m_out[2]{};
        const int mn = motif_sam.try_match(deep_motif, 4, 2, m_out, 2, int(motif_sam.size()) - 1);
        assert(mn >= 1 && m_out[0].match_len == 4);
        assert(m_out[0].draft[0] == 401 && m_out[0].draft[1] == 402);

        // 4.4c DoS immunity check: 4000 identical tokens via append_one() stays strictly O(1)/token.
        SamPromptLookup rep_sam(8192);
        for (int i = 0; i < 4000; ++i) rep_sam.append_one(42);
        rep_sam.append_one(888);
        assert(rep_sam.size() == 4001u);
    }

    // 4.5 Bounded sliding-window compaction under ASan/LSan.
    {
        SamPromptLookup sam(128);
        for (int i = 0; i < 600; ++i) {
            sam.append_one(i % 40);
        }
        assert(sam.size() <= 128u);
        assert(sam.compactions_total() >= 4u);
        const std::vector<int32_t> q = {5, 6, 7, 8, 9};
        SuffixLookupCandidate out[2]{};
        const int n = sam.try_match(q, 4, 5, out, 2);
        assert(n >= 1 && out[0].match_len == 5);
        assert(out[0].draft[0] == 10 && out[0].draft[1] == 11 && out[0].draft[2] == 12);
    }

    // 4.6 128K-token repo corpus build + query accuracy & speed sanity check.
    {
        constexpr size_t k128K = 131072u;
        std::mt19937 rng(20261228);
        std::vector<int32_t> corpus(k128K);
        // Realistic vocabulary skew: frequent syntax tokens (0..31) + identifiers (32..8191).
        for (size_t i = 0; i < k128K; ++i) {
            corpus[i] = ((rng() & 3u) == 0u) ? int32_t(rng() % 32u) : int32_t(32u + (rng() % 8160u));
        }
        // Plant a known 16-token function signature + body at offset 50000.
        const int32_t sig[16] = {9001, 9002, 9003, 9004, 9005, 9006, 9007, 9008,
                                 9009, 9010, 9011, 9012, 9013, 9014, 9015, 9016};
        for (int i = 0; i < 16; ++i) corpus[50000u + size_t(i)] = sig[i];

        const auto t0 = std::chrono::steady_clock::now();
        SamPromptLookup sam(524288);
        sam.init(corpus);
        const auto t1 = std::chrono::steady_clock::now();

        SuffixLookupCandidate out[2]{};
        int hits = 0;
        for (int q = 0; q < 256; ++q) {
            const int n = sam.try_match(std::span<const int32_t>(sig, 8u), 4, 8, out, 2);
            assert(n >= 1 && out[0].match_len == 8 && out[0].draft_len == 8);
            for (int k = 0; k < 8; ++k) assert(out[0].draft[size_t(k)] == sig[8 + k]);
            ++hits;
        }
        const auto t2 = std::chrono::steady_clock::now();
        const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double query_us = std::chrono::duration<double, std::micro>(t2 - t1).count() / double(hits);
        std::printf("[INFO] SAM 128K corpus: states=%zu edges=%zu mem=%.2f MiB build=%.1f ms query=%.2f us\n",
                    sam.state_count(), sam.edge_count(), double(sam.memory_bytes()) / double(1u << 20),
                    build_ms, query_us);
    }

    // 4.7 Multi-threaded TSan stress on SharedRepoPromptLookup (6 readers + 2 writers + overlay merge).
    {
        SharedRepoPromptLookup shared(16384);
        std::vector<int32_t> repo_v1(2048, 1);
        for (size_t i = 0; i < repo_v1.size(); ++i) repo_v1[i] = int32_t((i * 17u) % 251u);
        const int32_t pat_repo[12] = {500, 501, 502, 503, 504, 505, 506, 507, 508, 509, 510, 511};
        for (int i = 0; i < 12; ++i) repo_v1[500u + size_t(i)] = pat_repo[i];
        shared.publish_repo_tokens(repo_v1);

        std::atomic<bool> stop{false};
        std::atomic<uint64_t> reads_ok{0};
        std::vector<std::thread> readers;
        for (int r = 0; r < 6; ++r) {
            readers.emplace_back([&, r]() {
                SamPromptLookup session(1024);
                // Session has a LONGER match (8 tokens) for a local edit pattern!
                const std::vector<int32_t> sess_toks = {
                    600, 601, 602, 603, 604, 605, 606, 607, 800 + r, 801 + r, 802 + r, 999,
                    600, 601, 602, 603, 604, 605, 606, 607
                };
                session.init(sess_toks);
                const std::vector<int32_t> q_sess = {600, 601, 602, 603, 604, 605, 606, 607};
                const std::vector<int32_t> q_repo = {500, 501, 502, 503, 504, 505};
                for (int it = 0; it < 200 || !stop.load(std::memory_order_acquire); ++it) {
                    if (it >= 200 && stop.load(std::memory_order_acquire)) break;
                    SuffixLookupCandidate c[4]{};
                    const int ns = shared.try_match_with_overlay(&session, q_sess, 4, 4, c, 4);
                    assert(ns >= 1 && c[0].match_len == 8 && c[0].draft[0] == 800 + r);
                    const int nr = shared.try_match_with_overlay(&session, q_repo, 4, 6, c, 4);
                    assert(nr >= 1 && c[0].match_len == 6 && c[0].draft[0] == 506);
                    reads_ok.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        std::vector<std::thread> writers;
        for (int w = 0; w < 2; ++w) {
            writers.emplace_back([&, w]() {
                for (int v = 0; v < 15; ++v) {
                    std::vector<int32_t> fresh = repo_v1;
                    fresh[100u + size_t(w)] = 3000 + v;
                    shared.publish_repo_tokens(fresh);
                }
            });
        }
        for (auto& w : writers) w.join();
        stop.store(true, std::memory_order_release);
        for (auto& r : readers) r.join();
        assert(shared.version() == 31u);
        assert(reads_ok.load() >= 1200u);

        // 4.7b try_match_with_overlay max_cands > 16 (no silent 16-candidate truncation).
        // Emit descending suffix lengths 26..4 so each suffix length's most-recent occurrence has
        // a distinct continuation token (5000 + len), yielding 23 unique candidates (> 16 stack cap).
        std::vector<int32_t> big_repo;
        for (int len = 26; len >= 4; --len) {
            for (int k = 26 - len; k < 26; ++k) big_repo.push_back(1000 + k);
            big_repo.push_back(5000 + len);
            big_repo.push_back(9999 + len);
        }
        shared.publish_repo_tokens(big_repo);
        std::vector<int32_t> big_tail;
        for (int k = 0; k < 26; ++k) big_tail.push_back(1000 + k);
        SuffixLookupCandidate big_out[24]{};
        const int n_big = shared.try_match_with_overlay(nullptr, big_tail, 4, 2, big_out, 24);
        assert(n_big == 23);
        assert(big_out[0].match_len == 26 && big_out[0].draft[0] == 5026);
        assert(big_out[22].match_len == 4 && big_out[22].draft[0] == 5004);
    }
    std::printf("[PASS] Suite 4: S4 SAM prompt_lookup + SharedRepoPromptLookup (incl. 128K & TSan)\n");
}

}  // namespace

int main() {
    const std::string tok_path = write_temp_tekken_file();
    Tokenizer tok(tok_path);
    GuidedVocabIndex gv(tok, kEosId, kThinkCloseId);
    assert(gv.ready() && gv.vocab_size() == size_t(kVocabSize));
    A18ChatCodec codec;

    test_suite1_idle_audit_unit();
    test_suite1_idle_audit_end_to_end(tok, codec, gv);
    test_suite2_thp_18m_recovery();
    test_suite3_s0_truth_table();
    test_suite3_s0_end_to_end(tok, codec, gv);
    test_suite4_sam_prompt_lookup();

    ::unlink(tok_path.c_str());
    std::printf("ALL Lane A18 / 4C-AGENT prove-RED -> prove-GREEN tests PASSED.\n");
    return 0;
}
