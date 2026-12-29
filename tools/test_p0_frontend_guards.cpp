// SPDX-License-Identifier: Apache-2.0
// RL-P0-3: Pure-CPU red-then-green regression test for P0-2 / P0-3 frontend hardening:
//   1. Pre-routing 429 + Retry-After: 1 under queue flood (zero JSON parse / chat format / vision / submit)
//      + open-queue control case proving pipeline executes and pre_enqueue_inflight returns to 0.
//   2. Independent GET /ready + 180s stall watchdog (idle, active+progressing 75s prefill,
//      draining, stalled >=180s, recovered, idle-after-active reset) + /health diagnostic mirror.
//   3. SSE anti-buffering headers (Cache-Control: no-cache, X-Accel-Buffering: no, X-Request-Id)
//      and CORS Allow/Expose-Headers containing X-Request-Id.
//   4. constant_time_equals unit matrix + live HTTP 401/200 API key matrix + /ready auth bypass
//      + X-Request-Id echo, CRLF/control-char sanitization, 128-char cap, and auto-generation.
//   5. Pure helper check: smart_dyn_k_supersedes_legacy_varlen returns true for both tp4=true and
//      tp4=false whenever SmartDynK is enabled.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "g2m/serving_frontend.hpp"
#include "g2m/tokenizer.hpp"
#include "httplib/httplib.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace g2m;

namespace {

constexpr int32_t kThinkCloseId = 6;
constexpr int32_t kByteBase = 16;
constexpr int32_t kVocabSize = 272;
constexpr int64_t kSecNs = 1000000000LL;

class DummyStreamParser final : public ChatStreamParser {
public:
    explicit DummyStreamParser(ChatStreamCallbacks cb) : cb_(std::move(cb)) {}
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

class InstrumentedChatCodec final : public ChatCodec {
public:
    std::string format_chat(const ojson& messages, const ojson*, const ojson*, const Tokenizer&,
                            bool, int, const std::string&, const std::string&, bool) const override {
        std::string s;
        for (const auto& m : messages) {
            if (m.contains("content") && m["content"].is_string()) {
                s += m["content"].get<std::string>();
            }
        }
        return s;
    }

    FrontendVlEncodedChat format_chat_vl(const ojson& messages, const ojson* tools, const ojson* rf,
                                         const Tokenizer& tok, bool enable_thinking, int effort,
                                         const std::string& tc_mode, const std::string& forced,
                                         bool parallel) const override {
        format_chat_vl_calls.fetch_add(1, std::memory_order_relaxed);
        FrontendVlEncodedChat out;
        bool has_img = false;
        for (const auto& m : messages) {
            if (m.contains("content") && m["content"].is_array()) {
                for (const auto& part : m["content"]) {
                    if (part.is_object() && part.value("type", "") == "image_url") {
                        has_img = true;
                    }
                }
            }
        }
        if (has_img) {
            out.text_parts.push_back("pre");
            out.text_parts.push_back("post");
            FrontendVlMediaItem item;
            item.kind = FrontendVlMediaItem::Kind::Image;
            item.url = "data:image/png;base64,iVBORw0KGgo=";
            item.max_n_token = 64;
            out.media_items.push_back(std::move(item));
            return out;
        }
        out.text_parts.push_back(
            format_chat(messages, tools, rf, tok, enable_thinking, effort, tc_mode, forced, parallel));
        return out;
    }

    bool messages_have_tool_history(const ojson&) const override { return false; }
    bool has_calls_close_marker(std::string_view) const override { return false; }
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
        return std::make_unique<DummyStreamParser>(std::move(cb));
    }

    mutable std::atomic<uint64_t> format_chat_vl_calls{0};
};

class InstrumentedServingBackend final : public ServingBackend {
public:
    InstrumentedServingBackend(const Tokenizer& tok,
                               InstrumentedChatCodec& codec,
                               std::shared_ptr<VisionSidecarClient> vc,
                               FrontendConfig cfg)
        : tok_(tok), codec_(codec), vc_(std::move(vc)), cfg_(std::move(cfg)) {}

    const Tokenizer& tokenizer() const override { return tok_; }
    const ChatCodec& chat_codec() const override { return codec_; }
    const FrontendConfig& config() const override { return cfg_; }
    std::shared_ptr<VisionSidecarClient> vision_client() const override { return vc_; }
    FlightRecorder* flight_recorder() override { return nullptr; }
    FrontendCounters& counters() override { return counters_; }
    const GuidedVocabIndex* guided_vocab() const override { return nullptr; }
    bool is_draining() const override { return draining.load(std::memory_order_acquire); }
    int64_t steady_now_ns() const override { return fake_now_ns.load(std::memory_order_acquire); }
    bool has_active_work() const override {
        return counters_.active_gauge.load(std::memory_order_relaxed) > 0 ||
               counters_.pending_gauge.load(std::memory_order_relaxed) > 0 ||
               prefilling_gauge.load(std::memory_order_relaxed) > 0;
    }
    bool supports_prompt_logprobs() const override { return false; }

    bool submit_request(std::shared_ptr<FrontendRequest> req, std::string& err_msg, int& http_status) override {
        submit_calls.fetch_add(1, std::memory_order_relaxed);
        if (draining.load(std::memory_order_acquire)) {
            err_msg = "Server is shutting down";
            http_status = 503;
            return false;
        }
        req->id = counters_.req_counter.fetch_add(1, std::memory_order_relaxed) + 1;
        req->finalize_first_token_timing(std::chrono::steady_clock::now());
        const int32_t tok_hi = kByteBase + int32_t('O');
        const int32_t tok_k = kByteBase + int32_t('K');
        const int32_t toks[2] = {tok_hi, tok_k};
        req->push_tokens_batch(toks, nullptr, 2, /*done=*/true, "stop");
        http_status = 200;
        return true;
    }

    void populate_health(ojson& j) const override {
        j["status"] = "ok";
        j["active_requests"] = counters_.active_gauge.load(std::memory_order_relaxed);
        j["pending_requests"] = counters_.pending_gauge.load(std::memory_order_relaxed);
        j["prefilling_requests"] = prefilling_gauge.load(std::memory_order_relaxed);
        if (!custom_manifest_commit.empty()) {
            j["effective_manifest"] = ojson::object();
            j["effective_manifest"]["git_commit"] = custom_manifest_commit;
        }
    }

    void append_prometheus_metrics(std::string& out) const override {
        out += "# TYPE g2m_test_up gauge\ng2m_test_up 1\n";
    }

    std::atomic<bool> draining{false};
    std::atomic<int64_t> fake_now_ns{1000LL * kSecNs};
    std::atomic<int> prefilling_gauge{0};
    std::atomic<uint64_t> submit_calls{0};
    std::string custom_manifest_commit;

private:
    const Tokenizer& tok_;
    InstrumentedChatCodec& codec_;
    std::shared_ptr<VisionSidecarClient> vc_;
    FrontendConfig cfg_;
    FrontendCounters counters_{};
};

std::string write_mock_tekken() {
    const std::string path = "/tmp/g2m_p0_fe_guards_tok_" + std::to_string(long(::getpid())) + ".json";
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

void test_constant_time_and_sanitizer_units() {
    assert(constant_time_equals("", ""));
    assert(constant_time_equals("secret-key-123", "secret-key-123"));
    assert(!constant_time_equals("secret-key-123", "Xecret-key-123"));
    assert(!constant_time_equals("secret-key-123", "secret-key-124"));
    assert(!constant_time_equals("secret-key-123", "secret-key-12"));
    assert(!constant_time_equals("secret-key-12", "secret-key-123"));
    assert(!constant_time_equals("", "a"));
    assert(!constant_time_equals("a", ""));
    const std::string nul_a = std::string("ab\0c", 4);
    const std::string nul_b = std::string("ab\0d", 4);
    assert(constant_time_equals(nul_a, nul_a));
    assert(!constant_time_equals(nul_a, nul_b));

    assert(sanitize_request_id("req-ok_123") == "req-ok_123");
    assert(sanitize_request_id("abc\r\nX-Evil: 1\t\x01\x7f" "def") == "abcX-Evil: 1def");
    assert(sanitize_request_id("\r\n\x07").empty());
    const std::string long_id(250, 'Z');
    const std::string trunc = sanitize_request_id(long_id);
    assert(trunc.size() == 128u);
    assert(trunc == std::string(128, 'Z'));

    // Test 5: SmartDynK supersedes legacy mtp_varlen on ALL topologies (both 4c tp4=true and 8c tp4=false)
    assert(smart_dyn_k_supersedes_legacy_varlen(/*tp4=*/true, /*smart_dyn_k_enabled=*/true));
    assert(smart_dyn_k_supersedes_legacy_varlen(/*tp4=*/false, /*smart_dyn_k_enabled=*/true));
    assert(!smart_dyn_k_supersedes_legacy_varlen(/*tp4=*/true, /*smart_dyn_k_enabled=*/false));
    assert(!smart_dyn_k_supersedes_legacy_varlen(/*tp4=*/false, /*smart_dyn_k_enabled=*/false));
    std::printf("[PASS] unit: constant_time_equals + sanitize_request_id + smart_dyn_k_supersedes_legacy_varlen\n");
}

void test_queue_flood_and_sse_and_readiness(const Tokenizer& tok) {
    InstrumentedChatCodec codec;
    auto vc = std::make_shared<VisionSidecarClient>("", "", 1000, 5120u);
    std::atomic<uint64_t> vision_calls{0};
    vc->set_local_image_encoder(
        [&vision_calls](const std::vector<VisionImageReqSpec>&,
                        std::vector<VisionEncodedSpan>&,
                        std::string& err, int& status, std::string&, bool& allow_fb) {
            vision_calls.fetch_add(1, std::memory_order_relaxed);
            err = "mock vision invoked";
            status = 500;
            allow_fb = false;
            return false;
        },
        "mock-local");

    FrontendConfig cfg;
    cfg.served_name = "p0-guard-model";
    cfg.max_seq_len = 4096;
    cfg.gen_seq_cap = 4096;
    cfg.max_conc = 4;
    cfg.max_queue = 4;
    cfg.default_max_tokens = 16;
    cfg.log_requests = false;
    cfg.server_role = "bench";
    cfg.listen_port = 18099;

    InstrumentedServingBackend backend(tok, codec, vc, cfg);
    httplib::Server svr;
    register_frontend_routes(svr, backend);
    const int port = svr.bind_to_any_port("127.0.0.1");
    assert(port > 0);
    std::thread thr([&]() { svr.listen_after_bind(); });

    // --- Test 1: Queue flood (32 concurrent requests incl. malformed JSON + multimodal image payload) ---
    backend.counters().pending_gauge.store(cfg.max_queue, std::memory_order_release);
    std::atomic<int> got_429{0};
    std::atomic<int> got_retry_after_1{0};
    std::atomic<int> got_req_id{0};
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(32);
    for (int i = 0; i < 32; ++i) {
        workers.emplace_back([&, i]() {
            httplib::Client cli("127.0.0.1", port);
            httplib::Result r;
            if (i % 4 == 0) {
                r = cli.Post("/v1/chat/completions", "{malformed-json", "application/json");
            } else if (i % 4 == 1) {
                r = cli.Post("/v1/chat/completions",
                             R"({"model":"p0-guard-model","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]})",
                             "application/json");
            } else if (i % 4 == 2) {
                r = cli.Post("/v1/completions",
                             R"({"model":"p0-guard-model","prompt":"flood test"})",
                             "application/json");
            } else {
                r = cli.Post("/v1/chat/completions",
                             R"({"model":"p0-guard-model","messages":[{"role":"user","content":"hi"}]})",
                             "application/json");
            }
            if (r && r->status == 429) got_429.fetch_add(1, std::memory_order_relaxed);
            if (r && r->get_header_value("Retry-After") == "1") {
                got_retry_after_1.fetch_add(1, std::memory_order_relaxed);
            }
            if (r && !r->get_header_value("X-Request-Id").empty()) {
                got_req_id.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) w.join();
    const auto flood_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - t0).count();
    assert(got_429.load() == 32);
    assert(got_retry_after_1.load() == 32);
    assert(got_req_id.load() == 32);
    assert(flood_ms < 5000);
    assert(codec.format_chat_vl_calls.load() == 0u);
    assert(vision_calls.load() == 0u);
    assert(backend.submit_calls.load() == 0u);
    assert(backend.counters().pre_enqueue_inflight.load() == 0);
    assert(backend.counters().req_rejected_429.load() == 32u);

    // Control case: queue open -> pipeline executes (red-then-green) and pre_enqueue_inflight returns to 0
    backend.counters().pending_gauge.store(0, std::memory_order_release);
    httplib::Client cli("127.0.0.1", port);
    {
        auto r_ok = cli.Post("/v1/chat/completions",
                             R"({"model":"p0-guard-model","messages":[{"role":"user","content":"hello"}],"max_tokens":4})",
                             "application/json");
        assert(r_ok && r_ok->status == 200);
        assert(!r_ok->get_header_value("X-Request-Id").empty());
        assert(codec.format_chat_vl_calls.load() == 1u);
        assert(backend.submit_calls.load() == 1u);
        assert(backend.counters().pre_enqueue_inflight.load() == 0);
        // Malformed JSON with queue open must hit 400 and still release pre_enqueue_inflight!
        auto r_bad = cli.Post("/v1/chat/completions", "{bad", "application/json");
        assert(r_bad && r_bad->status == 400);
        assert(!r_bad->get_header_value("X-Request-Id").empty());
        assert(backend.counters().pre_enqueue_inflight.load() == 0);
    }
    std::printf("[PASS] Test 1: queue flood 32/32 -> 429 + Retry-After: 1 in %lld ms, 0 format/vision/submit, inflight=0\n",
                static_cast<long long>(flood_ms));

    // --- Test 2: /ready + 180s stall watchdog + /health mirror ---
    auto& c = backend.counters();
    // Idle even after +1000s with zero ticks -> 200 "ok"
    backend.fake_now_ns.store(2000LL * kSecNs, std::memory_order_release);
    {
        auto r = cli.Get("/ready");
        assert(r && r->status == 200);
        auto j = nlohmann::json::parse(r->body);
        assert(j["ready"].get<bool>() == true);
        assert(j["reason"].get<std::string>() == "ok");
        assert(j["stalled"].get<bool>() == false);
    }
    // Active prefill (75s 1M prefill with periodic slice progress ticks every 25s) -> stays 200 "ok"
    c.note_work_active(2000LL * kSecNs);
    backend.prefilling_gauge.store(1, std::memory_order_release);
    for (int t = 25; t <= 200; t += 25) {
        c.record_step_progress((2000LL + t) * kSecNs);
        backend.fake_now_ns.store((2000LL + t + 10) * kSecNs, std::memory_order_release);
        auto r = cli.Get("/ready");
        assert(r && r->status == 200);
    }
    // Freeze progress for 180s -> 503 "stalled", mirrored in /health
    const int64_t last_prog_s = 2200LL;
    backend.fake_now_ns.store((last_prog_s + 180LL) * kSecNs, std::memory_order_release);
    {
        auto r = cli.Get("/ready");
        assert(r && r->status == 503);
        auto j = nlohmann::json::parse(r->body);
        assert(j["ready"].get<bool>() == false);
        assert(j["reason"].get<std::string>() == "stalled");
        assert(j["stalled"].get<bool>() == true);
        assert(j["stall_sec"].get<double>() >= 180.0);

        auto rh = cli.Get("/health");
        assert(rh && rh->status == 200);
        auto jh = nlohmann::json::parse(rh->body);
        assert(jh["ready"].get<bool>() == false);
        assert(jh["ready_reason"].get<std::string>() == "stalled");
        assert(jh["stalled"].get<bool>() == true);
        assert(jh["step_progress_counter"].get<uint64_t>() == j["step_progress_counter"].get<uint64_t>());
        assert(jh["stall_sec"].get<double>() >= 180.0);
        // Wave 1.5 R1-2: Mistral 5 /health fallback MUST inject non-empty effective_manifest.git_commit
        assert(jh.contains("effective_manifest") && jh["effective_manifest"].is_object());
        assert(jh["effective_manifest"].contains("git_commit") && jh["effective_manifest"]["git_commit"].is_string());
        assert(!jh["effective_manifest"]["git_commit"].get<std::string>().empty());
    }
    // Verify backend-provided effective_manifest.git_commit (DSV4.1 path) is preserved verbatim
    backend.custom_manifest_commit = "dsv41-backend-commit-sentinel";
    {
        auto rh = cli.Get("/health");
        assert(rh && rh->status == 200);
        auto jh = nlohmann::json::parse(rh->body);
        assert(jh["effective_manifest"]["git_commit"].get<std::string>() == "dsv41-backend-commit-sentinel");
    }
    backend.custom_manifest_commit.clear();
    // Progress tick resumes -> recovers to 200 "ok"
    c.record_step_progress((last_prog_s + 181LL) * kSecNs);
    backend.fake_now_ns.store((last_prog_s + 182LL) * kSecNs, std::memory_order_release);
    {
        auto r = cli.Get("/ready");
        assert(r && r->status == 200);
        auto j = nlohmann::json::parse(r->body);
        assert(j["ready"].get<bool>() == true);
        assert(j["reason"].get<std::string>() == "ok");
    }
    // Draining -> 503 "draining"
    backend.draining.store(true, std::memory_order_release);
    {
        auto r = cli.Get("/ready");
        assert(r && r->status == 503);
        auto j = nlohmann::json::parse(r->body);
        assert(j["ready"].get<bool>() == false);
        assert(j["reason"].get<std::string>() == "draining");
        assert(j["stalled"].get<bool>() == false);
    }
    backend.draining.store(false, std::memory_order_release);
    // Idle reset then new work much later -> zero false stall from stale last_step_progress_ns
    backend.prefilling_gauge.store(0, std::memory_order_release);
    c.clear_active_work_if_idle();
    backend.fake_now_ns.store(9000LL * kSecNs, std::memory_order_release);
    c.note_work_active(9000LL * kSecNs);
    backend.prefilling_gauge.store(1, std::memory_order_release);
    {
        auto r = cli.Get("/ready");
        assert(r && r->status == 200);
    }
    backend.prefilling_gauge.store(0, std::memory_order_release);
    c.clear_active_work_if_idle();
    std::printf("[PASS] Test 2: /ready + 180s stall watchdog + /health mirror\n");

    // --- Test 3: SSE anti-buffering + X-Request-Id + CORS headers ---
    {
        httplib::Headers hdrs = {{"X-Request-Id", "sse-trace-42"}};
        auto rs = cli.Post("/v1/chat/completions", hdrs,
                           R"({"model":"p0-guard-model","messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":4})",
                           "application/json");
        assert(rs && rs->status == 200);
        assert(rs->get_header_value("Cache-Control") == "no-cache");
        assert(rs->get_header_value("X-Accel-Buffering") == "no");
        assert(rs->get_header_value("X-Request-Id") == "sse-trace-42");
        assert(rs->get_header_value("Access-Control-Allow-Headers").find("X-Request-Id") != std::string::npos);
        assert(rs->get_header_value("Access-Control-Expose-Headers").find("X-Request-Id") != std::string::npos);
        assert(rs->body.find("data: [DONE]") != std::string::npos);
    }
    std::printf("[PASS] Test 3: SSE anti-buffering + X-Request-Id + CORS headers\n");

    svr.stop();
    thr.join();
}

void test_auth_matrix_and_request_id(const Tokenizer& tok) {
    InstrumentedChatCodec codec;
    auto vc = std::make_shared<VisionSidecarClient>("", "", 1000, 5120u);

    FrontendConfig cfg;
    cfg.served_name = "p0-auth-model";
    cfg.api_key = "top-secret-token";
    cfg.max_seq_len = 4096;
    cfg.gen_seq_cap = 4096;
    cfg.max_conc = 4;
    cfg.max_queue = 8;
    cfg.default_max_tokens = 16;
    cfg.log_requests = false;

    InstrumentedServingBackend backend(tok, codec, vc, cfg);
    httplib::Server svr;
    register_frontend_routes(svr, backend);
    const int port = svr.bind_to_any_port("127.0.0.1");
    assert(port > 0);
    std::thread thr([&]() { svr.listen_after_bind(); });
    httplib::Client cli("127.0.0.1", port);

    // /ready, /health, /metrics bypass auth
    assert(cli.Get("/ready")->status == 200);
    assert(cli.Get("/health")->status == 200);
    assert(cli.Get("/metrics")->status == 200);

    // 401 matrix
    auto r_noauth = cli.Get("/v1/models");
    assert(r_noauth && r_noauth->status == 401);
    const std::string gen_id_1 = r_noauth->get_header_value("X-Request-Id");
    assert(gen_id_1.find("req-") == 0);

    auto r_wrong = cli.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer wrong-token-0000"}});
    assert(r_wrong && r_wrong->status == 401);
    const std::string gen_id_2 = r_wrong->get_header_value("X-Request-Id");
    assert(gen_id_2.find("req-") == 0 && gen_id_2 != gen_id_1);

    auto r_scheme = cli.Get("/v1/models", httplib::Headers{{"Authorization", "Basic top-secret-token"}});
    assert(r_scheme && r_scheme->status == 401);

    auto r_short = cli.Get("/v1/models", httplib::Headers{{"Authorization", "Bearer top-secret-toke"}});
    assert(r_short && r_short->status == 401);

    // 200 with valid key + echoed X-Request-Id + >128 char truncation
    auto r_ok = cli.Get("/v1/models", httplib::Headers{
        {"Authorization", "Bearer top-secret-token"},
        {"X-Request-Id", "caller-id-abc"},
    });
    assert(r_ok && r_ok->status == 200);
    assert(r_ok->get_header_value("X-Request-Id") == "caller-id-abc");

    const std::string long_id(200, 'X');
    auto r_trunc = cli.Get("/v1/models", httplib::Headers{
        {"Authorization", "Bearer top-secret-token"},
        {"X-Request-Id", long_id},
    });
    assert(r_trunc && r_trunc->status == 200);
    assert(r_trunc->get_header_value("X-Request-Id").size() == 128u);

    // Draining 503 also carries X-Request-Id
    backend.draining.store(true, std::memory_order_release);
    auto r_drain = cli.Get("/v1/models", httplib::Headers{
        {"Authorization", "Bearer top-secret-token"},
        {"X-Request-Id", "drain-id-9"},
    });
    assert(r_drain && r_drain->status == 503);
    assert(r_drain->get_header_value("X-Request-Id") == "drain-id-9");

    svr.stop();
    thr.join();
    std::printf("[PASS] Test 4: API key auth matrix + /ready auth bypass + X-Request-Id echo/gen/truncation\n");
}

}  // namespace

int main() {
    test_constant_time_and_sanitizer_units();
    const std::string tok_path = write_mock_tekken();
    Tokenizer tok(tok_path);
    test_queue_flood_and_sse_and_readiness(tok);
    test_auth_matrix_and_request_id(tok);
    ::unlink(tok_path.c_str());
    std::printf("ALL P0 FRONTEND GUARD TESTS PASSED\n");
    return 0;
}
