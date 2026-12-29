// Stage M0 S2 Compile, Link & Runtime Isolation Test:
// Links ONLY g2m_server_frontend + g2m_serving + g2m_runtime + g2m_text + g2m_httplib (ZERO g2m_dsv41!).
// Exercises L1 (ScalRingWindow, ScalStreamRingTracker, PlanBuilder), L2 (serving_control_laws,
// LazyParkTable match_align=1/2, BucketHysteresis, CodePoolHysteresis, PcieBackpressureController),
// L2b (MistralChatCodec), and a live MockServingBackend + httplib::Server HTTP round-trip.

#ifdef NDEBUG
#undef NDEBUG
#endif
#include "g2m/guided_decoding.hpp"
#include "g2m/mistral_chat_codec.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/plan_builder.hpp"
#include "g2m/scal_ring.hpp"
#include "g2m/serving_control_laws.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/tokenizer.hpp"
#include "g2m/unified_scheduler_policy.hpp"
#include "g2m/serving_control_plane.hpp"
#include "g2m/step_frame.hpp"
#include "g2m/weights.hpp"
#include "httplib/httplib.h"

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace g2m;

namespace {

class DummyStreamParser final : public ChatStreamParser {
public:
    DummyStreamParser(ChatStreamCallbacks cb) : cb_(std::move(cb)) {}
    void push(std::string_view chunk) override {
        if (!alive_) return;
        if (cb_.on_content) alive_ = cb_.on_content(std::string(chunk));
    }
    void finish() override {}
    bool alive() const noexcept override { return alive_; }
    bool calls_closed() const noexcept override { return false; }
    bool saw_tool_calls() const noexcept override { return false; }

private:
    ChatStreamCallbacks cb_;
    bool alive_ = true;
};

class DummyChatCodec final : public ChatCodec {
public:
    std::string format_chat(const ojson& messages, const ojson* tools, const ojson* rf,
                            const Tokenizer&, bool enable_thinking, int,
                            const std::string& tc_mode, const std::string& forced,
                            bool parallel) const override {
        mistral_codec::ChatEncodeOptions opt;
        opt.add_bos = true;
        opt.enable_thinking = enable_thinking;
        opt.tool_choice_mode = tc_mode;
        opt.forced_tool_name = forced;
        opt.parallel_tool_calls = parallel;
        return mistral_codec::encode_mistral_chat(messages, tools, rf, opt);
    }

    FrontendVlEncodedChat format_chat_vl(const ojson& messages, const ojson* tools, const ojson* rf,
                                         const Tokenizer& tok, bool enable_thinking, int effort,
                                         const std::string& tc_mode, const std::string& forced,
                                         bool parallel) const override {
        FrontendVlEncodedChat out;
        out.text_parts.push_back(format_chat(messages, tools, rf, tok, enable_thinking, effort, tc_mode, forced, parallel));
        return out;
    }

    bool messages_have_tool_history(const ojson& messages) const override {
        return mistral_codec::messages_have_tool_history(messages);
    }
    bool has_calls_close_marker(std::string_view text) const override {
        return text.find(mistral_codec::kToolCalls) != std::string_view::npos;
    }
    int32_t image_token_id() const noexcept override { return 10; }
    std::string_view think_end_marker() const noexcept override { return mistral_codec::kThinkClose; }
    int32_t think_end_token_id() const noexcept override { return mistral_codec::kThinkCloseId; }

    ParsedChatCompletion parse_completion(std::string_view text, bool enable_thinking, bool parse_tools,
                                          uint64_t req_id, size_t max_tc) const override {
        const auto p = mistral_codec::parse_mistral_completion(text, enable_thinking, parse_tools, req_id, max_tc);
        ParsedChatCompletion out;
        out.reasoning_content = p.reasoning_content;
        out.content = p.content;
        out.calls_closed = p.calls_closed;
        for (const auto& tc : p.tool_calls) out.tool_calls.push_back({tc.id, tc.name, tc.arguments_json});
        return out;
    }

    std::unique_ptr<ChatStreamParser> make_stream_parser(bool, bool, uint64_t, ChatStreamCallbacks cb,
                                                         size_t) const override {
        return std::make_unique<DummyStreamParser>(std::move(cb));
    }
};

class MockServingBackend final : public ServingBackend {
public:
    explicit MockServingBackend(const Tokenizer& tok) : tok_(tok) {
        cfg_.served_name = "mock-model";
        cfg_.max_seq_len = 4096;
        cfg_.gen_seq_cap = 4096;
        cfg_.max_conc = 4;
        cfg_.max_queue = 8;
        cfg_.default_max_tokens = 32;
        cfg_.log_requests = false;
        vl_ = std::make_shared<VisionSidecarClient>("", "");
    }

    const Tokenizer& tokenizer() const override { return tok_; }
    const ChatCodec& chat_codec() const override { return codec_; }
    const FrontendConfig& config() const override { return cfg_; }
    std::shared_ptr<VisionSidecarClient> vision_client() const override { return vl_; }
    FlightRecorder* flight_recorder() override { return nullptr; }
    FrontendCounters& counters() override { return counters_; }
    const GuidedVocabIndex* guided_vocab() const override { return nullptr; }
    bool is_draining() const override { return false; }
    bool supports_prompt_logprobs() const override { return false; }

    bool submit_request(std::shared_ptr<FrontendRequest> req, std::string&, int& http_status) override {
        req->id = ++counters_.req_counter;
        req->t_first_tok = std::chrono::steady_clock::now();
        req->has_first_tok.store(true, std::memory_order_release);
        // Emit 3 deterministic tokens and finish with "stop"
        const int32_t out_toks[3] = {1000 + 'O', 1000 + 'K', 2};
        req->push_tokens_batch(out_toks, nullptr, 2, true, "stop");
        (void)out_toks[2];
        http_status = 200;
        return true;
    }

    void populate_health(ojson& j) const override {
        j["status"] = "ok";
        j["mock"] = true;
    }

    void append_prometheus_metrics(std::string& out) const override {
        out += "# TYPE mock_up gauge\nmock_up 1\n";
    }

private:
    const Tokenizer& tok_;
    DummyChatCodec codec_;
    FrontendConfig cfg_{};
    FrontendCounters counters_{};
    std::shared_ptr<VisionSidecarClient> vl_;
};

// Minimal concrete ModelBackend used to prove ICD-V2-4 hybrid_step is opt-in / fail-closed.
class MinimalModelBackend final : public ModelBackend {
public:
    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    HbmBudgetSnapshot hbm_budget_snapshot() const override { return {}; }
    void release_slot(int slot) override { (void)slot; }
    void shutdown() override {}
    DecodeStepResult decode_step(const DecodeStepRequest& req) override {
        (void)req;
        return {};
    }

private:
    ModelCapabilities caps_{};
};

void test_l1_scal_and_plan_builder() {
    ScalRingWindow rw;
    rw.push_chunk(32768);
    assert(rw.in_flight_count() == 1);
    int drains = 0;
    uint32_t cur = rw.ensure_room(32000, 8192, [&](uint64_t) { ++drains; }, [&]() { return 32000u; });
    assert(cur == 32000u && drains == 1);
    int flushes = 0;
    cur = rw.ensure_room(60000, 8192, [&](uint64_t) { ++drains; }, [&]() { ++flushes; return 60000u; });
    assert(cur == 0u && flushes == 1);

    ScalStreamRingTracker tr;
    tr.reset(0, 0);
    tr.record_host_signal(16384, 1);
    tr.observe_hw_counter(1);
    assert(tr.safe_ci == 16384u);
    assert(tr.pending_credits() == 1u);
    tr.on_wait_complete(1, 1);
    assert(tr.pending_credits() == 0u);

    SobTracker sob;
    sob.next_sob = 10;
    const auto t2 = tpc_tensor_2d(0x1000ull, DType::BF16, 4, 8);
    assert(t2.sizes[0] == 4 && t2.sizes[1] == 8);
    assert(tpc_tensor_1d(0x2000ull, DType::F32, 16).dtype == DType::F32);
    assert(tpc_tensor_3d(0x3000ull, DType::U8, 2, 3, 4).sizes[2] == 4);
    assert(tpc_tensor_4d(0x4000ull, DType::I32, 1, 2, 3, 4).sizes[3] == 4);
    const auto ts = tpc_tensor_strided(0x5000ull, DType::BF16, 2, {4, 8, 1, 1, 1}, {1, 8, 0, 0, 0});
    assert(ts.strides[1] == 8 && sob.next_sob == 10);
    std::printf("[PASS] L1 ScalRingWindow + ScalStreamRingTracker + SobTracker + PlanBuilder helpers\n");
}

void test_l2_control_laws() {
    BucketHysteresis bh;
    const auto ch = bh.select_dispatch(1, 16, /*c1_eligible_base=*/false, /*c1_stage_blocked=*/false,
                                       /*avoid_dp_b1=*/true);
    assert(ch.bucket == 2 && !ch.use_c1_fast_path);

    CodePoolHysteresis cp;
    assert(CodePoolHysteresis::should_evict(80ull << 20, 6ull << 20));
    assert(!cp.record_eviction(1000));
    assert(!cp.record_eviction(2000));
    assert(cp.record_eviction(3000));

    PcieBackpressureController bp;
    for (int i = 0; i < 40; ++i) bp.update(0.5, 0.08);
    assert(bp.active && bp.should_defer_long_request(131072, 1.0));
    assert(!bp.should_defer_long_request(131072, 20.0));

    // LazyParkTable match_align=2 (DSV4.1 even parity) vs match_align=1 (Mistral5 arbitrary parity)
    LazyParkTable p2;
    p2.init(4, false, /*match_align=*/2);
    ParkedSlotMeta m;
    m.committed_tokens = {1, 2, 3, 4, 5, 6};
    p2.enter_park_pending(0, m, 100);
    auto r2 = p2.match_slot(0, {1, 2, 3, 4, 5, 99});
    assert(r2.found && r2.resume_pos == 4);  // even-aligned down from 5 -> 4

    LazyParkTable p1;
    p1.init(4, false, /*match_align=*/1);
    p1.enter_park_pending(0, m, 100);
    auto r1 = p1.match_slot(0, {1, 2, 3, 4, 5, 99});
    assert(r1.found && r1.resume_pos == 5);  // arbitrary parity allowed!

    DynKCostProfile prof{4, {0.0, 1.0, 1.2, 1.5, 1.9}, 0.2, 0.95};
    assert(prof.max_k == 4 && prof.step_cost_ms.size() == 5);
    std::printf("[PASS] L2 control laws (BucketHysteresis, CodePool, Backpressure, LazyPark align=1/2)\n");
}

void test_l2b_mistral_codec() {
    ojson msgs = ojson::array({
        {{"role", "system"}, {"content", "Be concise."}},
        {{"role", "user"}, {"content", "What is 2+2?"}},
    });
    mistral_codec::ChatEncodeOptions opt;
    opt.add_bos = true;
    opt.enable_thinking = true;
    const std::string prompt = mistral_codec::encode_mistral_chat(msgs, nullptr, nullptr, opt);
    assert(prompt ==
           "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]"
           "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
           "[INST]What is 2+2?[/INST][THINK]");

    const std::string raw = "[THINK]2+2=4[/THINK]4[TOOL_CALLS]calc[CALL_ID]c1[ARGS]{\"x\":4}</s>";
    const auto parsed = mistral_codec::parse_mistral_completion(raw, true, true, 1, 0);
    assert(parsed.reasoning_content == "2+2=4");
    assert(parsed.content == "4");
    assert(parsed.tool_calls.size() == 1);
    assert(parsed.tool_calls[0].name == "calc");
    assert(parsed.tool_calls[0].id == "c1");
    assert(parsed.tool_calls[0].arguments_json == "{\"x\": 4}");

    std::string sr, sc, sn, sa;
    size_t args_chunks = 0;
    mistral_codec::MistralStreamParser sp(
        true, true, 7,
        {
            [&](const std::string& d) { sr += d; return true; },
            [&](const std::string& d) { sc += d; return true; },
            [&](size_t, const std::string&, const std::string& n) { sn = n; return true; },
            [&](size_t, const std::string& a) { sa += a; ++args_chunks; return true; },
        });
    for (char ch : raw) sp.push(std::string_view(&ch, 1));
    sp.finish();
    assert(sr == "2+2=4" && sc == "4" && sn == "calc" && sa == "{\"x\":4}" && args_chunks >= 2u);
    std::printf("[PASS] L2b MistralChatCodec v15 encode/parse/incremental byte-by-byte stream\n");
}

// ---------------------------------------------------------------------------
// Stage M4: Mistral5 multimodal (Pixtral) codec + vision sidecar + VL shm mapping.
// ---------------------------------------------------------------------------

void test_m4_mistral_vl_codec() {
    mistral_codec::ChatEncodeOptions opt;
    opt.add_bos = true;

    // 1. Text-only VL encode must be byte-identical to the text-only encoder.
    const ojson text_msgs = ojson::array({
        {{"role", "system"}, {"content", "Be concise."}},
        {{"role", "user"}, {"content", "What is 2+2?"}},
    });
    const auto vl_text = mistral_codec::encode_mistral_chat_vl(text_msgs, nullptr, nullptr, opt);
    assert(vl_text.error.empty());
    assert(vl_text.media_items.empty());
    assert(vl_text.text_parts.size() == 1);
    assert(vl_text.text_parts[0] == mistral_codec::encode_mistral_chat(text_msgs, nullptr, nullptr, opt));

    // 2. Single OpenAI image_url block.
    const ojson img_msgs = ojson::array({
        {{"role", "user"},
         {"content", ojson::array({
                         {{"type", "text"}, {"text", "What is in this image?"}},
                         {{"type", "image_url"}, {"image_url", {{"url", "https://example.com/cat.png"}}}},
                     })}},
    });
    const auto vl_img = mistral_codec::encode_mistral_chat_vl(img_msgs, nullptr, nullptr, opt);
    assert(vl_img.error.empty());
    assert(vl_img.media_items.size() == 1);
    assert(vl_img.text_parts.size() == 2);
    assert(static_cast<uint8_t>(vl_img.media_items[0].kind) == 0u);  // Image
    assert(vl_img.media_items[0].url == "https://example.com/cat.png");
    assert(vl_img.text_parts[0].find("What is in this image?") != std::string::npos);

    // 3. Multi-image interleaved text order: text_parts.size() == media_items.size() + 1.
    const ojson multi_msgs = ojson::array({
        {{"role", "user"},
         {"content", ojson::array({
                         {{"type", "text"}, {"text", "FIRST_SEG"}},
                         {{"type", "image_url"}, {"image_url", {{"url", "https://example.com/a.png"}}}},
                         {{"type", "text"}, {"text", "SECOND_SEG"}},
                         {{"type", "image_url"}, {"image_url", {{"url", "https://example.com/b.png"}}}},
                         {{"type", "text"}, {"text", "THIRD_SEG"}},
                     })}},
    });
    const auto vl_multi = mistral_codec::encode_mistral_chat_vl(multi_msgs, nullptr, nullptr, opt);
    assert(vl_multi.error.empty());
    assert(vl_multi.media_items.size() == 2);
    assert(vl_multi.text_parts.size() == vl_multi.media_items.size() + 1);
    assert(vl_multi.media_items[0].url == "https://example.com/a.png");
    assert(vl_multi.media_items[1].url == "https://example.com/b.png");
    assert(vl_multi.text_parts[0].find("FIRST_SEG") != std::string::npos);
    assert(vl_multi.text_parts[1].find("SECOND_SEG") != std::string::npos);
    assert(vl_multi.text_parts[2].find("THIRD_SEG") != std::string::npos);
    const std::string joined = vl_multi.text_parts[0] + vl_multi.text_parts[1] + vl_multi.text_parts[2];
    assert(joined.find("FIRST_SEG") < joined.find("SECOND_SEG"));
    assert(joined.find("SECOND_SEG") < joined.find("THIRD_SEG"));

    // 4. Anthropic image base64 block.
    const ojson anth_msgs = ojson::array({
        {{"role", "user"},
         {"content", ojson::array({
                         {{"type", "image"},
                          {"source",
                           {{"type", "base64"},
                            {"media_type", "image/png"},
                            {"data", "iVBORw0KGgoAAAANSUhEUg=="}}}},
                         {{"type", "text"}, {"text", "Describe it"}},
                     })}},
    });
    const auto vl_anth = mistral_codec::encode_mistral_chat_vl(anth_msgs, nullptr, nullptr, opt);
    assert(vl_anth.error.empty());
    assert(vl_anth.media_items.size() == 1);
    assert(static_cast<uint8_t>(vl_anth.media_items[0].kind) == 0u);  // Image
    assert(vl_anth.media_items[0].url.find("iVBORw0KGgoAAAANSUhEUg==") != std::string::npos);
    assert(vl_anth.text_parts.size() == 2);
    assert(vl_anth.text_parts[1].find("Describe it") != std::string::npos);

    // 5. Fail-closed rejection of literal [IMG] placeholder injection in user text.
    const ojson inject_msgs = ojson::array({
        {{"role", "user"}, {"content", "hello [IMG] world"}},
    });
    const auto vl_inject = mistral_codec::encode_mistral_chat_vl(inject_msgs, nullptr, nullptr, opt);
    assert(!vl_inject.error.empty());

    std::printf("[PASS] M4 mistral_codec::encode_mistral_chat_vl (text-only, image_url, multi-image order, Anthropic base64, [IMG] fail-closed)\n");
}

void test_m4_vision_client_hidden_dim() {
    VisionSidecarClient vc("", "", 5000, /*hidden_dim=*/3072u);
    assert(vc.hidden_dim() == 3072u);
    assert(!vc.enabled());
    assert(vc.request_count() == 0u && vc.failover_count() == 0u);
    std::printf("[PASS] M4 VisionSidecarClient hidden_dim=3072\n");
}

#ifdef __linux__
void test_m4_vl_shm_map() {
    const std::string path = "/dev/shm/g2m_vis_test_" + std::to_string(long(::getpid())) + ".bin";
    const int32_t n_tokens = 2;
    const uint64_t good_bytes = uint64_t(n_tokens) * 3072ull * 2ull;
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        assert(f != nullptr);
        const std::vector<uint8_t> buf(size_t(good_bytes), 0x5a);
        assert(std::fwrite(buf.data(), 1, buf.size(), f) == buf.size());
        std::fclose(f);
    }
    uint8_t sha[32]{};
    for (int i = 0; i < 32; ++i) sha[i] = uint8_t(i);

    // Exact n_tokens * 3072 * 2 bytes maps cleanly.
    {
        MmappedVlSpans mm;
        mm.map_span(/*start_pos=*/7, n_tokens, good_bytes, sha, path.c_str(), /*hidden_dim=*/3072u);
        assert(mm.spans.size() == 1);
        assert(mm.spans[0].start_pos == 7 && mm.spans[0].n_tokens == n_tokens);
        assert(mm.spans[0].bf16_data != nullptr);
        assert(mm.spans[0].bf16_data[0] == uint16_t(0x5a5a));
        assert(mm.spans[0].sha256[31] == 31u);
        mm.clear();
        assert(mm.spans.empty());
    }
    // Wrong byte count must throw (fail-closed).
    {
        MmappedVlSpans mm;
        bool threw = false;
        try {
            mm.map_span(0, n_tokens, good_bytes - 2u, sha, path.c_str(), 3072u);
        } catch (const std::exception&) {
            threw = true;
        }
        assert(threw);
        assert(mm.spans.empty());
    }
    // Wrong hidden_dim (5120 default) must throw too.
    {
        MmappedVlSpans mm;
        bool threw = false;
        try {
            mm.map_span(0, n_tokens, good_bytes, sha, path.c_str());
        } catch (const std::exception&) {
            threw = true;
        }
        assert(threw);
    }
    assert(::unlink(path.c_str()) == 0);
    std::printf("[PASS] M4 MmappedVlSpans::map_span hidden_dim=3072 (exact bytes ok, mismatch throws, unlink clean)\n");
}
#endif

// W4.9 + W7-Hybrid Stage 0: unified Layer-2 scheduler policy + ICD-V2-4 freeze.
void test_w49_stage0_unified_policy_and_icd() {
    // S9 batch prefill delta cap (iron law: delta > 48 is never a micro batch step).
    assert(StepPlanRouter::kDpIsPrefillMaxDelta == 48);
    assert(StepPlanRouter::kOneShotMaxDelta == 512);
    assert(StepPlanRouter::kLongPrefixYieldTokens == 16384);

    // S10 AdaptivePrefillShareController: 0-step scale-up, N_down=8 cooldown, KV Schmitt latch.
    AdaptivePrefillShareController share;
    AdaptivePrefillShareInput si;
    si.active_decode = 3;
    si.pending_count = 5;
    si.oldest_wait_sec = 4.0;
    si.kv_used_ratio = 0.40;
    auto sd = share.update(si);
    assert(sd.share_pct == 85 && share.cur_share_pct == 85);
    si.active_decode = 9;
    si.pending_count = 0;
    si.oldest_wait_sec = 0.0;
    for (int t = 1; t <= 7; ++t) {
        sd = share.update(si);
        assert(sd.share_pct == 85);
    }
    sd = share.update(si);
    assert(sd.share_pct == 35);
    si.active_decode = 4;
    si.kv_used_ratio = 0.90;
    sd = share.update(si);
    assert(sd.kv_wm_blocked && sd.share_pct <= 35);

    // CL-7 HybridBudgetController: EscapePF at active_decode=0, HybHigh once decode is live.
    HybridBudgetController hc;
    HybridBudgetInput hi;
    hi.active_decode = 0;
    auto hd = hc.update(hi);
    assert(hd.mode == HybridMode::EscapePF && hd.escape_to_pure_pf && hd.n_pf_tokens == 0);
    hi.active_decode = 8;
    hi.n_dec_tokens = 32;
    hi.pf_pos_end = 8192;
    hi.pf_remaining = 8192;
    hi.last_step_ms = 30.0;
    hd = hc.update(hi);
    assert(hd.mode == HybridMode::HybHigh && hd.n_pf_tokens == 192 && hd.t_budget == 256);

    // ICD-V2-4 freeze: ModelBackend::hybrid_step is opt-in and fails closed by default.
    MinimalModelBackend mb;
    assert(!mb.supports_hybrid_step());
    bool threw = false;
    try {
        HybridBatchDesc hbd;
        HybridBatchResult hbr;
        mb.hybrid_step(hbd, hbr);
    } catch (const std::logic_error&) {
        threw = true;
    }
    assert(threw);
    std::printf("[PASS] W4.9 S0 unified scheduler policy (StepPlanRouter cap=48, AdaptiveShare, CL-7 HybridBudget, ICD-V2-4 hybrid_step)\n");
}

void test_frontend_http_mock() {
    // Regression guard: default SamplingParams must NOT trigger CPU penalties/logits path
    {
        const SamplingParams sp{};
        assert(sp.temperature == 0.0f);
        assert(sp.top_p == 1.0f);
        assert(sp.repetition_penalty == 1.0f);
        assert(sp.presence_penalty == 0.0f);
        assert(sp.frequency_penalty == 0.0f);
        assert(!sp.has_penalties());
        assert(!sp.need_cpu_logits());
    }
    // Also exercise g2m_server_cli.cpp (parse_server_args) to prove L2c CLI link & isolation
    {
        ServerArgs parsed_args;
        int rc = 0;
        char arg0[] = "mock_srv";
        char arg1[] = "--arch";
        char arg2[] = "mistral5";
        char arg3[] = "--port";
        char arg4[] = "19090";
        char* av[] = {arg0, arg1, arg2, arg3, arg4};
        assert(parse_server_args(5, av, parsed_args, rc) && rc == 0);
        assert(parsed_args.arch == "mistral5" && parsed_args.port == 19090);
    }
    // Exercise PR #3 CLI flags mapped into model-agnostic ServerArgs::table_cache
    {
        ServerArgs parsed_args;
        int rc = 0;
        char arg0[] = "mock_srv";
        char a1[] = "--engram-pack"; char v1[] = "/tmp/table.g2ep";
        char a2[] = "--engram-residency"; char v2[] = "mlock";
        char a3[] = "--engram-residency-reserve-gb"; char v3[] = "48";
        char a4[] = "--engram-min-residency"; char v4[] = "0.92";
        char a5[] = "--engram-cache-gb"; char v5[] = "24.5";
        char a6[] = "--engram-cache-share"; char v6[] = "0";
        char a7[] = "--engram-io-engine"; char v7[] = "uring";
        char a8[] = "--engram-direct-io"; char v8[] = "on";
        char a9[] = "--engram-io-qd"; char v9[] = "64";
        char* av[] = {arg0, a1, v1, a2, v2, a3, v3, a4, v4, a5, v5, a6, v6, a7, v7, a8, v8, a9, v9};
        assert(parse_server_args(19, av, parsed_args, rc) && rc == 0);
        assert(parsed_args.table_cache.pack_path == "/tmp/table.g2ep");
        assert(parsed_args.table_cache.residency == "mlock");
        assert(parsed_args.table_cache.residency_reserve_gb == 48);
        assert(parsed_args.table_cache.min_residency > 0.919 && parsed_args.table_cache.min_residency < 0.921);
        assert(parsed_args.table_cache.cache_gb > 24.4 && parsed_args.table_cache.cache_gb < 24.6);
        assert(!parsed_args.table_cache.cache_share);
        assert(parsed_args.table_cache.io_engine == "uring");
        assert(parsed_args.table_cache.direct_io == "on");
        assert(parsed_args.table_cache.io_qd == 64);
    }
    // Write a tiny synthetic Tekken JSON tokenizer (256 single bytes + <s>, </s>)
    const std::string tok_path = "/tmp/g2m_iso_mock_tekken.json";
    {
        ojson j;
        j["config"] = {
            {"pattern", "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))|\\p{N}{1,2}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},
            {"default_vocab_size", 1256},
            {"default_num_special_tokens", 1000},
        };
        static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        auto b64_1 = [&](uint8_t b) {
            std::string s;
            s.push_back(kB64[b >> 2]);
            s.push_back(kB64[(b & 3) << 4]);
            s.append("==");
            return s;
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
            {{"rank", 3}, {"token_str", "[INST]"}, {"is_control", true}},
            {{"rank", 4}, {"token_str", "[/INST]"}, {"is_control", true}},
        });
        std::FILE* f = std::fopen(tok_path.c_str(), "wb");
        assert(f != nullptr);
        const std::string dump = j.dump();
        assert(std::fwrite(dump.data(), 1, dump.size(), f) == dump.size());
        std::fclose(f);
    }

    Tokenizer tok(tok_path);
    MockServingBackend backend(tok);
    httplib::Server svr;
    register_frontend_routes(svr, backend);
    const int port = svr.bind_to_any_port("127.0.0.1");
    assert(port > 0);
    std::thread th([&]() { svr.listen_after_bind(); });

    httplib::Client cli("127.0.0.1", port);
    auto r_health = cli.Get("/health");
    assert(r_health && r_health->status == 200 && r_health->body.find("\"mock\":true") != std::string::npos);

    auto r_models = cli.Get("/v1/models");
    assert(r_models && r_models->status == 200 && r_models->body.find("mock-model") != std::string::npos);
    assert(r_models->body.find("\"max_context_tokens\":4096") != std::string::npos);
    assert(r_models->body.find("\"default_max_tokens\":32") != std::string::npos);
    assert(r_models->body.find("\"input_modalities\":[\"text\"]") != std::string::npos);
    assert(r_models->body.find("\"output_modalities\":[\"text\"]") != std::string::npos);

    auto r_metrics = cli.Get("/metrics");
    assert(r_metrics && r_metrics->status == 200 && r_metrics->body.find("mock_up 1") != std::string::npos);

    const std::string req_body = R"({"model":"mock-model","messages":[{"role":"user","content":"hi"}],"max_tokens":8})";
    auto r_chat = cli.Post("/v1/chat/completions", req_body, "application/json");
    assert(r_chat && r_chat->status == 200 && r_chat->body.find("\"OK\"") != std::string::npos);

    svr.stop();
    th.join();
    std::remove(tok_path.c_str());
    std::printf("[PASS] L2c MockServingBackend HTTP round-trip (/health, /v1/models, /metrics, /v1/chat/completions)\n");
}

void test_control_plane_compile_and_usage() {
    g2m::StepFrameControl ctrl{};
    ctrl.reset_for(g2m::StepFrameKind::SpecDecodeDp, 7u, 4u, false);
    assert(ctrl.hdr.abi_ver == g2m::kStepFrameAbiVersion && ctrl.hdr.frame_seq == 7u && ctrl.hdr.is_tree == 0u);
    g2m::StepFrameResult res{};
    res.reset();
    g2m::AdmissionWatermark wm{};
    wm.set_conservativeness(2.0);
    assert(wm.reserved_blocks(1, 64) == 4);
    g2m::OomPreemptionPolicy op{};
    g2m::OomPreemptionPolicy::RunningSlotView v{};
    assert(op.evaluate(&v, 1, 0, 2, 0, 1).action ==
           g2m::OomPreemptionPolicy::OomPreemptAction::TerminateLoneLength);
    g2m::PrefixWarQueue wq;
    const uint64_t tid = wq.begin_offload(0, 1, 0x1234);
    assert(wq.is_hash_protected(0x1234) && !wq.can_recycle_slot(0, 1));
    assert(wq.complete_offload(tid) && wq.can_recycle_slot(0, 1));
    g2m::DpSkewCounters sk;
    sk.completed_reqs[0].fetch_add(1, std::memory_order_relaxed);
    assert(sk.snapshot_completed_skew(1).sum == 1u);
    std::printf("[PASS] P2-A Layer-2 StepFrame & control-plane headers (zero dsv41 link)\n");
}

}  // namespace

int main() {
    test_l1_scal_and_plan_builder();
    test_l2_control_laws();
    test_l2b_mistral_codec();
    test_m4_mistral_vl_codec();
    test_m4_vision_client_hidden_dim();
#ifdef __linux__
    test_m4_vl_shm_map();
#endif
    test_frontend_http_mock();
    test_w49_stage0_unified_policy_and_icd();
    test_control_plane_compile_and_usage();
    std::printf("[PASS] ALL S2 runtime/serving/frontend isolation checks succeeded.\n");
    return 0;
}
