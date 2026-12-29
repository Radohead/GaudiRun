// SPDX-License-Identifier: Apache-2.0
// L0 Pure-CPU Unit Test for Layer-2 ServingEngine + ICD-V2-4 5-Primitive ModelBackend
// (HTTP round-trip, Guided JSON FSM override, Leviathan T>0 speculative bursts,
//  prefix cache Match/Restore/Save, cancel + immediate release_slot, graceful drain).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "g2m/ep_comm.hpp"
#include "g2m/guided_decoding.hpp"
#include "g2m/mistral_chat_codec.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/serving_dp_router.hpp"
#include "g2m/serving_engine.hpp"
#include "g2m/step_frame.hpp"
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
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace g2m;

namespace {

constexpr int32_t kEosId = 2;
constexpr int32_t kThinkCloseId = 6;
constexpr int32_t kByteBase = 16;   // token = 16 + byte_value for bytes 0..255
constexpr int32_t kVocabSize = 272; // 16 specials + 256 single-byte tokens

class TestChatParser final : public ChatStreamParser {
public:
    explicit TestChatParser(ChatStreamCallbacks cb) : cb_(std::move(cb)) {}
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

class TestChatCodec final : public ChatCodec {
public:
    std::string format_chat(const ojson& messages, const ojson*, const ojson*, const Tokenizer&,
                            bool enable_thinking, int, const std::string&, const std::string&,
                            bool) const override {
        std::string s;
        for (const auto& m : messages) {
            if (m.contains("content") && m["content"].is_string()) {
                s += m["content"].get<std::string>();
            }
        }
        if (enable_thinking) s += "[THINK]";
        return s;
    }
    FrontendVlEncodedChat format_chat_vl(const ojson& messages, const ojson* tools, const ojson* rf,
                                         const Tokenizer& tok, bool enable_thinking, int effort,
                                         const std::string& tc_mode, const std::string& forced,
                                         bool parallel) const override {
        FrontendVlEncodedChat out;
        out.text_parts.push_back(format_chat(messages, tools, rf, tok, enable_thinking, effort, tc_mode, forced, parallel));
        return out;
    }
    bool messages_have_tool_history(const ojson&) const override { return false; }
    bool has_calls_close_marker(std::string_view) const override { return false; }
    bool supports_dsml_guided_tools() const noexcept override { return false; }
    int32_t image_token_id() const noexcept override { return 10; }
    std::string_view think_end_marker() const noexcept override { return "</think>"; }
    int32_t think_end_token_id() const noexcept override { return kThinkCloseId; }
    ParsedChatCompletion parse_completion(std::string_view text, bool enable_thinking, bool, uint64_t, size_t) const override {
        ParsedChatCompletion out;
        if (enable_thinking) {
            const size_t p = text.find("</think>");
            if (p != std::string_view::npos) {
                out.reasoning_content = std::string(text.substr(0, p));
                out.content = std::string(text.substr(p + 8));
                return out;
            }
        }
        out.content = std::string(text);
        return out;
    }
    std::unique_ptr<ChatStreamParser> make_stream_parser(bool, bool, uint64_t, ChatStreamCallbacks cb,
                                                         size_t) const override {
        return std::make_unique<TestChatParser>(std::move(cb));
    }
};

// Mock backend implementing all 5 ICD-V2-4 primitives.
// Emits programmable byte sequences via logits or greedy argmax, tracks prefix/spec/release calls.
class MockModelBackend final : public ModelBackend {
public:
    MockModelBackend() {
        caps_.model_family = "mock-v24";
        caps_.architecture_tag = "Mock-ICD-V2-4";
        caps_.world_size = 1;
        caps_.tp_size = 1;
        caps_.dp_groups = 1;
        caps_.ep_size = 1;
        caps_.max_seq_len = 4096;
        caps_.max_slots_per_rank = 4;
        caps_.vocab_size = kVocabSize;
        caps_.supports_paged_kv = true;
        caps_.supports_speculative_decode = true;
        caps_.supports_guided_decoding = true;
    }

    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    const char* comm_backend_name() const noexcept override { return comm_backend_name_str_.c_str(); }
    void set_comm_backend_name(std::string name) { comm_backend_name_str_ = std::move(name); }
    HbmBudgetSnapshot hbm_budget_snapshot() const override {
        HbmBudgetSnapshot hb{};
        hb.kv_pages_total = 1024;
        hb.kv_pages_used = active_slots_held.load();
        hb.synapse_free_bytes = 8ull << 30;
        hb.code_pool_cap_bytes = 75ull << 20;
        return hb;
    }
    size_t slot_position(int slot) const noexcept override {
        std::lock_guard<std::mutex> lk(mu_);
        return (slot >= 0 && slot < 8) ? slot_pos_[slot] : 0u;
    }
    bool can_admit_slot_tokens(size_t) const noexcept override { return true; }
    void release_slot(int slot) override {
        if (throw_on_release.load(std::memory_order_relaxed)) {
            throw std::runtime_error("simulated release error");
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (slot >= 0 && slot < 8) {
            slot_pos_[slot] = 0u;
            slot_seq_idx_[slot] = 0u;
            slot_has_last_h_[slot].store(false, std::memory_order_relaxed);
        }
        release_calls.fetch_add(1);
    }
    void poll_auxiliary_work() override { aux_polls.fetch_add(1); }
    void shutdown() override { shutdown_calls.fetch_add(1); }

    void set_supports_on_device_sampling(bool en) { caps_.supports_on_device_sampling = en; }
    void set_supports_on_device_penalties(bool en) { caps_.supports_on_device_penalties = en; }
    void set_supports_speculative_decode(bool en) { caps_.supports_speculative_decode = en; }
    BackendSamplingConfig last_sampling_cfg() const {
        std::lock_guard<std::mutex> lk(mu_);
        return last_sampling_cfg_;
    }

    void set_scripted_bytes(const std::string& s, bool include_eos = true) {
        std::lock_guard<std::mutex> lk(mu_);
        scripted_.clear();
        for (unsigned char c : s) scripted_.push_back(kByteBase + int32_t(c));
        if (include_eos) scripted_.push_back(kEosId);
    }

    void set_scripted_tokens(const std::vector<int32_t>& toks) {
        std::lock_guard<std::mutex> lk(mu_);
        scripted_ = toks;
    }

    void prefill_chunk(const PrefillChunkRequest& req, PrefillChunkResult& out) override {
        out = PrefillChunkResult{};
        prefill_calls.fetch_add(1);
        // Test-only deterministic gate: block this slice until the test thread releases it.
        if (prefill_gate_engaged.load(std::memory_order_acquire)) {
            for (int i = 0; i < 3000 && !prefill_gate_open.load(std::memory_order_acquire); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        const int slice_delay = prefill_slice_delay_ms.load(std::memory_order_relaxed);
        if (slice_delay > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(slice_delay));
        }
        if (throw_kv_exhausted.load(std::memory_order_relaxed)) {
            throw std::runtime_error("paged KV pool exhausted");
        }
        std::lock_guard<std::mutex> lk(mu_);
        if (req.reset_slot_first) {
            slot_pos_[req.slot] = 0u;
            slot_seq_idx_[req.slot] = 0u;
        }
        if (req.slot >= 0 && req.slot < 8) {
            slot_has_last_h_[req.slot].store(true, std::memory_order_relaxed);
        }
        recorded_prefill_lens_.push_back(req.n_tokens);
        slot_pos_[req.slot] += req.n_tokens;
        if (!req.want_logits && !req.want_argmax) {
            return;
        }
        const int32_t tok = next_scripted_locked(req.slot);
        if (req.want_logits) {
            out.logits.assign(size_t(kVocabSize), -10.0f);
            if (force_illegal_first_tok) {
                // Make 'X' highest logit, valid '{' second-highest so Guided JSON must override argmax!
                out.logits[size_t(kByteBase + 'X')] = 50.0f;
                out.logits[size_t(kByteBase + '{')] = 40.0f;
            } else {
                out.logits[size_t(tok)] = 50.0f;
            }
        } else {
            out.next_token = tok;
        }
    }

    bool supports_prefill_batch() const noexcept override {
        return enable_prefill_batch.load(std::memory_order_relaxed);
    }

    void prefill_batch(const PrefillBatchRequest& req, PrefillBatchResult& out) override {
        out = PrefillBatchResult{};
        prefill_batch_calls.fetch_add(1);
        const int batch_delay = prefill_batch_delay_ms.load(std::memory_order_relaxed);
        if (batch_delay > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(batch_delay));
        }
        std::lock_guard<std::mutex> lk(mu_);
        out.next_tokens.assign(req.slots.size(), kEosId);
        out.logits.resize(req.slots.size());
        for (size_t i = 0; i < req.slots.size(); ++i) {
            const int s = req.slots[i];
            if (s >= 0 && s < 8) {
                slot_has_last_h_[s].store(true, std::memory_order_relaxed);
            }
            slot_pos_[s] += (i < req.token_lens.size()) ? req.token_lens[i] : 0u;
            const int32_t tok = next_scripted_locked(s);
            out.next_tokens[i] = tok;
            if (i < req.want_logits.size() && req.want_logits[i] != 0u) {
                out.logits[i].assign(size_t(kVocabSize), -10.0f);
                out.logits[i][size_t(tok)] = 50.0f;
            }
        }
    }

    DecodeStepResult decode_step(const DecodeStepRequest& req) override {
        DecodeStepResult r{};
        std::lock_guard<std::mutex> lk(mu_);
        slot_pos_[req.slot] += 1u;
        r.accepted_count = 1;
        r.tokens[0] = next_scripted_locked(req.slot);
        return r;
    }

    void decode_batch(const DecodeBatchRequest& req, DecodeBatchResult& out) override {
        out = DecodeBatchResult{};
        decode_batch_calls.fetch_add(1);
        std::lock_guard<std::mutex> lk(mu_);
        if (req.spec_gamma > 0 && !req.want_logits) {
            spec_calls.fetch_add(1);
            spec_slots_total.fetch_add(req.slots.size());
            if (!req.sampling.empty()) {
                last_sampling_cfg_ = req.sampling[0];
                if (req.sampling[0].temperature > 0.1f) saw_nonzero_temp_spec.store(true);
            }
            out.used_spec = true;
            out.drafted = uint32_t(req.slots.size() * size_t(req.spec_gamma));
            out.accepted = uint32_t(req.slots.size());
            out.bursts.resize(req.slots.size());
            for (size_t i = 0; i < req.slots.size(); ++i) {
                const int s = req.slots[i];
                const int32_t stop_tok = (i < req.sampling.size()) ? req.sampling[i].stop_burst_tok : -1;
                if (stop_tok >= 0) saw_stop_burst_tok_count.fetch_add(1);
                const int32_t t0 = next_scripted_locked(s);
                out.bursts[i].push_back(t0);
                slot_pos_[s] += 1u;
                const int exact_b = mock_exact_burst_len.load(std::memory_order_relaxed);
                const int max_burst = (exact_b >= 1) ? exact_b
                                                     : std::max(2, mock_burst_len.load(std::memory_order_relaxed));
                int32_t last_t = t0;
                for (int b_i = 1; b_i < max_burst; ++b_i) {
                    if (last_t == kEosId || (stop_tok >= 0 && last_t == stop_tok) ||
                        req.rem_tokens[i] < uint32_t(b_i + 1)) {
                        break;
                    }
                    last_t = next_scripted_locked(s);
                    out.bursts[i].push_back(last_t);
                    slot_pos_[s] += 1u;
                }
            }
            return;
        }
        if (req.want_logits) {
            logits_download_calls.fetch_add(1);
            plain_logits_slots_total.fetch_add(req.slots.size());
        } else if (!req.sampling.empty()) {
            last_sampling_cfg_ = req.sampling[0];
            dev_sample_calls.fetch_add(1);
        }
        out.next_tokens.resize(req.slots.size(), kEosId);
        if (req.want_logits) out.logits.assign(req.slots.size() * size_t(kVocabSize), -10.0f);
        for (size_t i = 0; i < req.slots.size(); ++i) {
            const int s = req.slots[i];
            slot_pos_[s] += 1u;
            if (plain_clears_spec_ready.load(std::memory_order_relaxed) && s >= 0 && s < 8) {
                slot_has_last_h_[s].store(false, std::memory_order_relaxed);
            }
            const int32_t tok = next_scripted_locked(s);
            out.next_tokens[i] = tok;
            if (req.want_logits) {
                float* row = out.logits.data() + i * size_t(kVocabSize);
                if (force_illegal_first_tok && tok == kByteBase + '{') {
                    row[size_t(kByteBase + 'X')] = 50.0f;
                    row[size_t(tok)] = 40.0f;
                } else {
                    row[size_t(tok)] = 50.0f;
                }
            }
        }
    }

    bool slot_spec_ready(int s) const noexcept override {
        if (!plain_clears_spec_ready.load(std::memory_order_relaxed)) return true;
        return s >= 0 && s < 8 && slot_has_last_h_[s].load(std::memory_order_relaxed);
    }
    int spec_depth() const noexcept override { return mock_spec_depth.load(std::memory_order_relaxed); }

    std::vector<size_t> recorded_prefill_lens() const {
        std::lock_guard<std::mutex> lk(mu_);
        return recorded_prefill_lens_;
    }
    size_t last_saved_prefix_len() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cached_prefix_len_;
    }
    std::atomic<uint64_t> prefix_match_calls{0};

    void prefix_capture_restore(const PrefixTransferRequest& req, PrefixTransferResult& out) override {
        out = PrefixTransferResult{};
        if (req.mode == PrefixTransferMode::Match) {
            prefix_match_calls.fetch_add(1);
            if (req.n_prompt_ids >= 32u && cached_prefix_len_ > 0u) {
                out.ok = true;
                out.matched_len = std::min(cached_prefix_len_, req.n_prompt_ids);
                out.elapsed_ms = 0.4;
                if (req.record_telemetry) saw_record_telemetry.store(true);
                prefix_matches.fetch_add(1);
            }
        } else if (req.mode == PrefixTransferMode::Restore && cached_prefix_len_ > 0u) {
            out.ok = true;
            out.matched_len = req.prefix_len;
            out.elapsed_ms = 12.3;
            prefix_restores.fetch_add(1);
        } else if (req.mode == PrefixTransferMode::Save) {
            cached_prefix_len_ = req.prefix_len;
            out.ok = true;
            out.matched_len = req.prefix_len;
            prefix_saves.fetch_add(1);
        }
    }

    std::atomic<uint64_t> active_slots_held{0};
    std::atomic<uint64_t> release_calls{0};
    std::atomic<uint64_t> aux_polls{0};
    std::atomic<uint64_t> shutdown_calls{0};
    std::atomic<uint64_t> prefill_calls{0};
    std::atomic<uint64_t> spec_calls{0};
    std::atomic<bool> saw_nonzero_temp_spec{false};
    std::atomic<uint64_t> prefix_matches{0};
    std::atomic<uint64_t> prefix_restores{0};
    std::atomic<uint64_t> prefix_saves{0};
    std::atomic<bool> saw_record_telemetry{false};
    bool force_illegal_first_tok = false;

private:
    int32_t next_scripted_locked(int slot) {
        if (slow_delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(slow_delay_ms));
        }
        if (scripted_.empty()) return kEosId;
        const size_t idx = slot_seq_idx_[slot];
        if (idx >= scripted_.size()) return kEosId;
        slot_seq_idx_[slot] = idx + 1u;
        return scripted_[idx];
    }

    mutable std::mutex mu_;
    std::string comm_backend_name_str_ = "single";
    ModelCapabilities caps_{};
    size_t slot_pos_[8]{};
    size_t slot_seq_idx_[8]{};
    std::atomic<bool> slot_has_last_h_[8]{};
    size_t cached_prefix_len_ = 0u;
    std::vector<int32_t> scripted_;
    std::vector<size_t> recorded_prefill_lens_;
    BackendSamplingConfig last_sampling_cfg_{};
public:
    int slow_delay_ms = 0;
    // Commit-1 (M5-S0.1/S0.2) programmable fault & timing knobs used by the Layer-2 unit tests.
    std::atomic<bool> enable_prefill_batch{false};
    std::atomic<int> prefill_slice_delay_ms{0};
    std::atomic<int> prefill_batch_delay_ms{0};
    std::atomic<bool> throw_kv_exhausted{false};
    std::atomic<bool> throw_on_release{false};
    std::atomic<bool> prefill_gate_engaged{false};
    std::atomic<bool> prefill_gate_open{false};
    std::atomic<uint64_t> prefill_batch_calls{0};
    std::atomic<uint64_t> decode_batch_calls{0};
    // Commit-2 (M5-S1.1) telemetry knobs for MTP/plain split & on-device `[THINK]` sampling tests.
    std::atomic<int> mock_spec_depth{3};
    std::atomic<int> mock_burst_len{2};
    std::atomic<int> mock_exact_burst_len{-1};
    std::atomic<bool> plain_clears_spec_ready{false};
    std::atomic<uint64_t> saw_stop_burst_tok_count{0};
    std::atomic<uint64_t> dev_sample_calls{0};
    std::atomic<uint64_t> logits_download_calls{0};
    std::atomic<uint64_t> spec_slots_total{0};
    std::atomic<uint64_t> plain_logits_slots_total{0};
};

bool wait_req_finished(const std::shared_ptr<FrontendRequest>& r,
                       std::chrono::milliseconds timeout,
                       std::string* out_reason = nullptr) {
    std::unique_lock<std::mutex> ul(r->mu);
    const bool done = r->cv.wait_for(ul, timeout, [&]() { return r->finished; });
    if (done && out_reason != nullptr) *out_reason = r->finish_reason;
    return done;
}

std::string write_mock_tekken() {
    const std::string path = "/tmp/g2m_serving_eng_mock_tekken.json";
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

}  // namespace

int main() {
    const std::string tok_path = write_mock_tekken();
    Tokenizer tok(tok_path);
    GuidedVocabIndex gv(tok, kEosId, kThinkCloseId);
    assert(gv.ready() && gv.vocab_size() == size_t(kVocabSize));

    TestChatCodec codec;
    MockModelBackend backend;
    auto vp = std::make_shared<VisionPipeline>();
    vp->init_sidecar("", "", 5000, 3072u);

    ServingEngineConfig cfg;
    cfg.arch_name = "mock";
    cfg.topology_label = "TP1";
    cfg.profile_name = "interactive";
    cfg.max_slots = 4;
    cfg.kv_cap = 4096;
    cfg.frontend.served_name = "mock-v24";
    cfg.frontend.max_seq_len = 4096;
    cfg.frontend.gen_seq_cap = 4096;
    cfg.frontend.max_conc = 4;
    cfg.frontend.max_queue = 16;
    cfg.frontend.default_max_tokens = 64;
    cfg.frontend.log_requests = false;
    cfg.frontend.server_role = "bench";
    cfg.frontend.listen_port = 18081;
    cfg.enable_prefix_cache_save = true;

    ServingEngine engine(backend, tok, codec, vp, &gv, cfg);
    httplib::Server svr;
    register_frontend_routes(svr, engine);
    const int port = svr.bind_to_any_port("127.0.0.1");
    assert(port > 0);
    std::thread http_thr([&]() { svr.listen_after_bind(); });
    httplib::Client cli("127.0.0.1", port);

    // 1. Basic health/metrics/models + W4.5 server_role / server_instance_id / uptime_sec
    auto r_h = cli.Get("/health");
    assert(r_h && r_h->status == 200 && r_h->body.find("\"guided_decoding\":true") != std::string::npos);
    {
        auto jh = nlohmann::json::parse(r_h->body);
        assert(jh["server_role"].get<std::string>() == "bench");
        assert(!jh["server_instance_id"].get<std::string>().empty());
        assert(jh["server_instance_id"].get<std::string>().find("bench-18081-") == 0);
        assert(jh["uptime_sec"].get<double>() >= 0.0);
        assert(jh["prefilling_requests"].get<int>() == 0);
        assert(jh["active_prefill_tokens_done"].get<int>() == 0);
        assert(jh["active_prefill_tokens_total"].get<int>() == 0);
    }
    auto r_m = cli.Get("/metrics");
    assert(r_m && r_m->status == 200 && r_m->body.find("g2m_requests_total") != std::string::npos);
    assert(r_m->body.find("g2m_prefilling_requests 0") != std::string::npos);
    assert(r_m->body.find("g2m_active_prefill_tokens_done 0") != std::string::npos);
    assert(r_m->body.find("g2m_active_prefill_tokens_total 0") != std::string::npos);
    assert(r_m->body.find("g2m_server_uptime_seconds") != std::string::npos);
    assert(r_m->body.find("g2m_server_info{role=\"bench\"") != std::string::npos);

    // 2. Greedy chat + immediate release_slot + EOS not inflated in completion_tokens / logprobs + single-counted metrics
    backend.set_scripted_bytes("OK!");
    const uint64_t rel_before = backend.release_calls.load();
    auto r1 = cli.Post("/v1/chat/completions",
                       R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"temperature":0.0,"logprobs":true})",
                       "application/json");
    assert(r1 && r1->status == 200 && r1->body.find("\"OK!\"") != std::string::npos);
    {
        auto j1 = nlohmann::json::parse(r1->body);
        assert(j1["usage"]["completion_tokens"].get<int>() == 3);
        assert(j1["choices"][0]["logprobs"]["token_ids"].size() == 3u);
        assert(engine.counters().wall_count.load() == 1u);
        assert(engine.counters().req_done_stop.load() == 1u);
        const auto& pct = j1["usage"]["prompt_cache_timing"];
        assert(pct.contains("avg_act_dec") && pct["avg_act_dec"].get<double>() >= 0.99);
        assert(pct.contains("pf_stolen_ms") && pct["pf_stolen_ms"].get<double>() >= 0.0);
    }
    assert(backend.release_calls.load() > rel_before);
    std::printf("[PASS] (1) HTTP /health + /metrics + greedy chat + EOS non-inflation + single-counted metrics\n");

    // 2b. Malformed JSON field types MUST return HTTP 400 (never 500) + make_comm_options mask check
    {
        for (const char* bad_body : {
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"stream":"yes"})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"ignore_eos":123})",
                 R"({"model":123,"messages":[{"role":"user","content":"hi"}]})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"return_tokens_as_token_ids":"yes"})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"stream_options":"bad"})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"max_tokens":5000000000})",
                 R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"logprobs":5000000000})",
             }) {
            auto rb = cli.Post("/v1/chat/completions", bad_body, "application/json");
            assert(rb && rb->status == 400);
        }
        // null stream/ignore_eos/model must gracefully fall back to defaults (HTTP 200)
        backend.set_scripted_bytes("OK");
        auto rnull = cli.Post("/v1/chat/completions",
                              R"({"model":null,"messages":[{"role":"user","content":"hi"}],"stream":null,"ignore_eos":null,"max_tokens":8,"temperature":0.0})",
                              "application/json");
        assert(rnull && rnull->status == 200);
        // P0-7: make_comm_options dynamic card mask for modules 4..7 and 0..7
        const auto co47 = make_comm_options(CommBackendKind::Native, {4, 5, 6, 7});
        assert(co47.allowed_card_mask == 0xF0u && co47.allow_all_modules);
        const auto co07 = make_comm_options(CommBackendKind::Native, {0, 1, 2, 3, 4, 5, 6, 7});
        assert(co07.allowed_card_mask == 0xFFu && co07.allow_all_modules);
        std::printf("[PASS] (1b) Malformed JSON/64-bit-overflow->400, null defaults->200, make_comm_options 4..7/0..7 masks\n");
    }

    // 3. Guided JSON schema overrides illegal greedy first token 'X' -> '{' -> valid JSON!
    backend.force_illegal_first_tok = true;
    backend.set_scripted_bytes(R"({"answer":42})");
    auto r2 = cli.Post(
        "/v1/chat/completions",
        R"({"model":"mock-v24","messages":[{"role":"user","content":"json"}],"max_tokens":32,"temperature":0.0,"response_format":{"type":"json_schema","json_schema":{"name":"ans","schema":{"type":"object","properties":{"answer":{"type":"integer"}},"required":["answer"],"additionalProperties":false}}}})",
        "application/json");
    assert(r2 && r2->status == 200);
    auto j2 = nlohmann::json::parse(r2->body);
    const std::string c2 = j2["choices"][0]["message"]["content"].get<std::string>();
    auto parsed_c2 = nlohmann::json::parse(c2);
    assert(parsed_c2["answer"].get<int>() == 42);
    backend.force_illegal_first_tok = false;
    std::printf("[PASS] (2) Guided JSON Schema overrides illegal argmax -> %s\n", c2.c_str());

    // 4. Leviathan T>0 speculative decode path (spec_gamma > 0 with temperature=0.7)
    backend.set_scripted_bytes("SPEC_OK");
    auto r3 = cli.Post("/v1/chat/completions",
                       R"({"model":"mock-v24","messages":[{"role":"user","content":"hi"}],"max_tokens":16,"temperature":0.7,"top_p":0.95})",
                       "application/json");
    assert(r3 && r3->status == 200);
    assert(backend.spec_calls.load() > 0u && backend.saw_nonzero_temp_spec.load());
    std::printf("[PASS] (3) Leviathan T>0 speculative decode bursts invoked (spec_calls=%llu)\n",
                static_cast<unsigned long long>(backend.spec_calls.load()));

    // 5. Prefix cache Save -> Match -> Restore lifecycle (>32 tokens)
    const std::string long_prompt(48, 'A');
    backend.set_scripted_bytes("P1");
    auto rp1 = cli.Post("/v1/chat/completions",
                        std::string(R"({"model":"mock-v24","messages":[{"role":"user","content":")") + long_prompt +
                            R"("}],"max_tokens":8,"temperature":0.0})",
                        "application/json");
    assert(rp1 && rp1->status == 200);
    assert(backend.prefix_saves.load() >= 1u);
    backend.set_scripted_bytes("P2");
    auto rp2 = cli.Post("/v1/chat/completions",
                        std::string(R"({"model":"mock-v24","messages":[{"role":"user","content":")") + long_prompt +
                            R"("}],"max_tokens":8,"temperature":0.0})",
                        "application/json");
    assert(rp2 && rp2->status == 200);
    assert(backend.prefix_restores.load() >= 1u);
    assert(backend.saw_record_telemetry.load());
    {
        auto jp2 = nlohmann::json::parse(rp2->body);
        const double rst_ms = jp2["usage"]["prompt_cache_timing"]["restore_ms"].get<double>();
        assert(rst_ms >= 12.0 && rst_ms <= 12.6);  // rres.elapsed_ms (12.3), NOT mres.elapsed_ms (0.4)!
    }
    std::printf("[PASS] (4) Prefix cache Save/Match/Restore lifecycle + restore_ms=rres.elapsed_ms (saves=%llu, restores=%llu)\n",
                static_cast<unsigned long long>(backend.prefix_saves.load()),
                static_cast<unsigned long long>(backend.prefix_restores.load()));

    // 6. Mid-flight cancellation + immediate release_slot
    backend.slow_delay_ms = 10;
    backend.set_scripted_bytes(std::string(20, 'Z'), /*include_eos=*/false);
    auto creq = std::make_shared<FrontendRequest>();
    creq->prompt_ids = {1, kByteBase + 'a', kByteBase + 'b'};
    creq->max_tokens = 20;
    creq->t_enqueued = std::chrono::steady_clock::now();
    std::string cerr;
    int cst = 0;
    const uint64_t rel_c0 = backend.release_calls.load();
    assert(engine.submit_request(creq, cerr, cst) && cst == 200);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    creq->cancelled.store(true, std::memory_order_release);
    {
        std::unique_lock<std::mutex> ul(creq->mu);
        const bool done = creq->cv.wait_for(ul, std::chrono::seconds(5), [&]() { return creq->finished; });
        assert(done && creq->finish_reason == "abort");
    }
    assert(backend.release_calls.load() > rel_c0);
    backend.slow_delay_ms = 0;
    std::printf("[PASS] (5) Mid-flight cancel -> abort + immediate release_slot\n");

    // 6b. W4.8 S8-M5: Active prefill observability gauges visible during slow prefill and reset to 0 after
    {
        backend.slow_delay_ms = 60;
        backend.set_scripted_bytes("X");
        auto pfreq = std::make_shared<FrontendRequest>();
        pfreq->prompt_ids.assign(64, kByteBase + 'p');
        pfreq->max_tokens = 4;
        pfreq->t_enqueued = std::chrono::steady_clock::now();
        std::string perr;
        int pst = 0;
        assert(engine.submit_request(pfreq, perr, pst) && pst == 200);
        bool saw_prefill = false;
        for (int iter = 0; iter < 40; ++iter) {
            ojson hj;
            engine.populate_health(hj);
            if (hj["prefilling_requests"].get<int>() >= 1 &&
                hj["active_prefill_tokens_total"].get<int>() == 64) {
                saw_prefill = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        assert(saw_prefill);
        {
            std::unique_lock<std::mutex> ul(pfreq->mu);
            const bool done = pfreq->cv.wait_for(ul, std::chrono::seconds(5), [&]() { return pfreq->finished; });
            assert(done);
        }
        ojson hj_after;
        engine.populate_health(hj_after);
        assert(hj_after["prefilling_requests"].get<int>() == 0);
        assert(hj_after["active_prefill_tokens_done"].get<int>() == 0);
        assert(hj_after["active_prefill_tokens_total"].get<int>() == 0);
        backend.slow_delay_ms = 0;
        std::printf("[PASS] (5b) W4.8 S8-M5 Layer-2 prefilling_requests / active_prefill_tokens_{done,total} live + reset\n");
    }

    // 6c. Commit-1 M5-S0.1: CodePoolHysteresis DSV4.1 sealed defaults (84/78/85 MiB) + parameterized
    //     per-model watermarks (65/75 MiB -> 58 MiB target) + /health & /metrics observability parity.
    {
        constexpr uint64_t MiB = 1ull << 20;
        // DSV4.1 sealed static defaults must never drift.
        assert(CodePoolHysteresis::kTriggerBytes == 84ull * MiB);
        assert(CodePoolHysteresis::kTargetBytes == 78ull * MiB);
        assert(CodePoolHysteresis::kHardLimitB == 85ull * MiB);
        const CodePoolHysteresis dflt{};
        assert(dflt.trigger_bytes == 84ull * MiB);
        assert(dflt.target_bytes == 78ull * MiB);
        assert(dflt.hard_limit_bytes == 85ull * MiB);
        assert(std::fabs(dflt.warn_ratio() - 84.0 / 85.0) < 1e-12);
        assert(!CodePoolHysteresis::should_evict(84ull * MiB, 0ull));
        assert(CodePoolHysteresis::should_evict(84ull * MiB, 1ull));
        assert(CodePoolHysteresis::reclaim_target_used(1ull * MiB) == 77ull * MiB);

        // Parameterized watermarks (65 MiB soft / 75 MiB hard) leave the DSV4.1 statics untouched.
        const CodePoolHysteresis tuned = CodePoolHysteresis::with_watermarks(65ull * MiB, 75ull * MiB);
        assert(tuned.trigger_bytes == 65ull * MiB);
        assert(tuned.hard_limit_bytes == 75ull * MiB);
        assert(tuned.target_bytes == 58ull * MiB);  // soft - 7 MiB hysteresis band
        assert(std::fabs(tuned.warn_ratio() - 65.0 / 75.0) < 1e-12);
        assert(!tuned.should_evict_configured(64ull * MiB, 0ull));
        assert(tuned.should_evict_configured(66ull * MiB, 0ull));
        assert(!tuned.should_evict_configured(65ull * MiB, 0ull));
        assert(tuned.should_evict_configured(65ull * MiB, 1ull));
        assert(CodePoolHysteresis::kTriggerBytes == 84ull * MiB);
        assert(CodePoolHysteresis::kTargetBytes == 78ull * MiB);
        assert(CodePoolHysteresis::kHardLimitB == 85ull * MiB);

        // /health observability parity (slow-path alerts, guided, code pool, KV pages, RoCE, HBM breakdown).
        auto r_h2 = cli.Get("/health");
        assert(r_h2 && r_h2->status == 200);
        {
            auto jh = nlohmann::json::parse(r_h2->body);
            for (const char* key : {"slowpath_degraded", "slowpath_alerts", "guided_steps_total",
                                    "guided_fast_accepts_total", "slot_release_errors",
                                    "code_pool_used_bytes", "code_pool_cap_bytes", "code_pool_evictions",
                                    "hbm_breakdown", "kv_pages_used", "kv_pages_total",
                                    "roce_degraded", "roce_uncorrectable_delta"}) {
                assert(jh.contains(key));
            }
            assert(jh["slowpath_alerts"].is_array());
            assert(jh["hbm_breakdown"].is_object());
            assert(jh["hbm_breakdown"].contains("weights_bytes"));
            assert(jh["hbm_breakdown"].contains("kv_fix_bytes"));
            assert(jh["hbm_breakdown"].contains("synapse_free_bytes"));
            assert(jh["hbm_breakdown"].contains("code_pool_used_bytes"));
            assert(jh["hbm_breakdown"].contains("code_pool_cap_bytes"));
            assert(jh["hbm_breakdown"].contains("code_pool_evictions"));
            assert(jh["hbm_breakdown"]["code_pool_cap_bytes"].get<uint64_t>() == 75ull * MiB);
            assert(jh["code_pool_cap_bytes"].get<uint64_t>() == 75ull * MiB);
            assert(jh["kv_pages_total"].get<uint64_t>() == 1024u);
            assert(jh["slot_release_errors"].get<uint64_t>() == 0u);
            assert(jh["roce_degraded"].get<bool>() == false);
            assert(jh["roce_uncorrectable_delta"].get<uint64_t>() == 0u);
        }
        auto r_m2 = cli.Get("/metrics");
        assert(r_m2 && r_m2->status == 200);
        for (const char* metric : {"g2m_slowpath_degraded", "g2m_slowpath_alert",
                                   "g2m_guided_steps_total", "g2m_guided_fast_accepts_total",
                                   "g2m_code_pool_cap_bytes", "g2m_code_pool_evictions_total",
                                   "g2m_kv_pages_used", "g2m_kv_pages_total",
                                   "g2m_roce_degraded", "g2m_roce_uncorrectable_delta"}) {
            assert(r_m2->body.find(metric) != std::string::npos);
        }
        assert(r_m2->body.find("g2m_code_pool_cap_bytes 78643200\n") != std::string::npos);
        assert(r_m2->body.find("g2m_kv_pages_total 1024\n") != std::string::npos);
        assert(r_m2->body.find("g2m_roce_degraded 0\n") != std::string::npos);
        assert(r_m2->body.find("g2m_roce_uncorrectable_delta 0\n") != std::string::npos);
        assert(r_m2->body.find("g2m_slowpath_alert{alert=\"slot_release_error\"} 0\n") != std::string::npos);
        std::printf("[PASS] (6c) CodePoolHysteresis 84/78/85 MiB sealed + 65/75->58 MiB tuned + /health & /metrics parity\n");
    }

    // 6d. Commit-1 M5-S0.2: KV pool exhaustion -> HTTP 503 + Retry-After: 2 (never HTTP 200 abort)
    {
        backend.throw_kv_exhausted.store(true, std::memory_order_relaxed);
        auto r_kv = cli.Post(
            "/v1/chat/completions",
            R"({"model":"mock-v24","messages":[{"role":"user","content":"kv"}],"max_tokens":8,"temperature":0.0})",
            "application/json");
        backend.throw_kv_exhausted.store(false, std::memory_order_relaxed);
        assert(r_kv && r_kv->status == 503);
        assert(r_kv->get_header_value("Retry-After") == "2");
        assert(r_kv->body.find("service_unavailable") != std::string::npos);
        // The engine must recover cleanly: no leaked slot, next request is HTTP 200.
        backend.set_scripted_bytes("OK!");
        auto r_kv_ok = cli.Post(
            "/v1/chat/completions",
            R"({"model":"mock-v24","messages":[{"role":"user","content":"kv2"}],"max_tokens":8,"temperature":0.0})",
            "application/json");
        assert(r_kv_ok && r_kv_ok->status == 200);
        std::printf("[PASS] (6d) KV exhaustion -> HTTP 503 + Retry-After: 2 (not 200 abort) + clean recovery\n");
    }

    // 6e. Commit-5 NC-4: HTTP route min_p validation ([0, 1] accepted, <0 / >1 / non-number -> HTTP 400)
    {
        auto r_bad1 = cli.Post(
            "/v1/chat/completions",
            R"({"model":"mock-v24","messages":[{"role":"user","content":"mp"}],"max_tokens":4,"min_p":-0.1})",
            "application/json");
        assert(r_bad1 && r_bad1->status == 400);
        auto r_bad2 = cli.Post(
            "/v1/chat/completions",
            R"({"model":"mock-v24","messages":[{"role":"user","content":"mp"}],"max_tokens":4,"min_p":1.1})",
            "application/json");
        assert(r_bad2 && r_bad2->status == 400);
        auto r_bad3 = cli.Post(
            "/v1/chat/completions",
            R"({"model":"mock-v24","messages":[{"role":"user","content":"mp"}],"max_tokens":4,"min_p":"bad"})",
            "application/json");
        assert(r_bad3 && r_bad3->status == 400);
        backend.set_scripted_bytes("OK");
        auto r_ok = cli.Post(
            "/v1/chat/completions",
            R"({"model":"mock-v24","messages":[{"role":"user","content":"mp"}],"max_tokens":4,"temperature":0.7,"min_p":0.05})",
            "application/json");
        assert(r_ok && r_ok->status == 200);
        std::printf("[PASS] (6e) Commit-5 NC-4 HTTP min_p validation (-0.1/1.1/string -> 400; 0.05 -> 200)\n");
    }

    // 7. Graceful drain rejects new requests with HTTP 503
    engine.begin_drain();
    auto r_drain = cli.Post("/v1/chat/completions",
                            R"({"model":"mock-v24","messages":[{"role":"user","content":"bye"}],"max_tokens":4})",
                            "application/json");
    assert(r_drain && r_drain->status == 503);
    engine.shutdown();
    assert(backend.shutdown_calls.load() == 1u);

    // 8. DpRouterServingBackend HPU vision RPC timeout must close vis_fd_ (no stream desync on req #2!)
    {
        int data_sv[2] = {-1, -1};
        int vis_sv[2] = {-1, -1};
        assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, data_sv) == 0);
        assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, vis_sv) == 0);
        DpSharedBoard board{};
        board.replicas[0].ready.store(1u, std::memory_order_release);
        board.replicas[0].prefilling_reqs.store(2, std::memory_order_release);
        board.replicas[0].active_prefill_tokens_done.store(4096u, std::memory_order_release);
        board.replicas[0].active_prefill_tokens_total.store(16384u, std::memory_order_release);
        DpRouterConfig rc{};
        rc.arch_name = "mock";
        rc.topo.dp_size = 1;
        rc.topo.tp_size = 1;
        rc.topo.label = "TP1";
        rc.use_hpu_vision_rpc = true;
        rc.vision_timeout_ms = 200;
        rc.vision_hidden_dim = 3072u;
        DpRouterServingBackend router(rc, tok, codec, &gv, std::vector<int>{data_sv[0]}, vis_sv[0], &board);
        {
            ojson rj;
            router.populate_health(rj);
            assert(rj["prefilling_requests"].get<uint64_t>() == 2u);
            assert(rj["active_prefill_tokens_done"].get<uint64_t>() == 4096u);
            assert(rj["active_prefill_tokens_total"].get<uint64_t>() == 16384u);
            std::string rm;
            router.append_prometheus_metrics(rm);
            assert(rm.find("g2m_prefilling_requests 2\n") != std::string::npos);
            assert(rm.find("g2m_active_prefill_tokens_done 4096\n") != std::string::npos);
            assert(rm.find("g2m_active_prefill_tokens_total 16384\n") != std::string::npos);
        }
        auto vc = router.vision_client();
        assert(vc != nullptr && vc->enabled());

        // Peer sleeps past 200ms timeout, then writes huge garbage elen=0x7FFFFFFF to catch any unclosed socket!
        std::thread slow_peer([&]() {
            uint8_t sink[256];
            const ssize_t rn = ::read(vis_sv[1], sink, sizeof(sink));
            (void)rn;
            std::this_thread::sleep_for(std::chrono::milliseconds(320));
            const uint8_t bogus[10] = {1u, 0u, 0xC8, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0x7F};
            const ssize_t wn = ::send(vis_sv[1], bogus, sizeof(bogus), MSG_NOSIGNAL);
            (void)wn;
            ::close(vis_sv[1]);
        });

        std::vector<VisionImageReqSpec> specs = {{"data:image/png;base64,AA==", 256}};
        std::vector<VisionEncodedSpan> spans;
        std::string verr, uep;
        int vcode = 0;
        const bool ok1 = vc->encode_images(specs, spans, verr, vcode, uep);
        assert(!ok1 && vcode == 504);

        slow_peer.join();
        spans.clear();
        verr.clear();
        vcode = 0;
        const auto t2_0 = std::chrono::steady_clock::now();
        const bool ok2 = vc->encode_images(specs, spans, verr, vcode, uep);
        const double t2_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2_0).count();
        assert(!ok2 && vcode == 503 && t2_ms < 100.0);

        ::close(data_sv[1]);
        router.shutdown();
        std::printf("[PASS] (6) DpRouter HPU vision RPC timeout closes vis_fd_ (req1=504, req2=503 in %.1f ms, 0 desync)\n",
                    t2_ms);
    }

    // 9. W4.5 pure-CPU observability accounting (avg_act_dec, pf_stolen_ms, early cancel, --server-role CLI)
    {
        // Single-stream decode with zero prefill steals
        FrontendRequest r_single;
        for (int s = 0; s < 10; ++s) r_single.record_decode_step_concurrency(1);
        assert(std::fabs(r_single.avg_active_decode_slots() - 1.0) < 1e-9);
        assert(std::fabs(r_single.prefill_stolen_ms() - 0.0) < 1e-9);

        // Concurrent multi-stream decode (4@4 + 4@8 + 2@2 = 52 / 10 = 5.20) + 3 prefill preemptions (250.0ms)
        FrontendRequest r_multi;
        for (int s = 0; s < 4; ++s) r_multi.record_decode_step_concurrency(4);
        for (int s = 0; s < 4; ++s) r_multi.record_decode_step_concurrency(8);
        for (int s = 0; s < 2; ++s) r_multi.record_decode_step_concurrency(2);
        r_multi.record_prefill_stolen_us(120500ull);
        r_multi.record_prefill_stolen_us(80000ull);
        r_multi.record_prefill_stolen_us(49500ull);
        assert(std::fabs(r_multi.avg_active_decode_slots() - 5.20) < 1e-9);
        assert(std::fabs(r_multi.prefill_stolen_ms() - 250.0) < 1e-9);

        // Early cancel before first decode step -> 0.0; mid-decode cancel preserves accumulated stats
        FrontendRequest r_cancel_pf;
        r_cancel_pf.cancelled.store(true, std::memory_order_release);
        assert(std::fabs(r_cancel_pf.avg_active_decode_slots() - 0.0) < 1e-9);
        assert(std::fabs(r_cancel_pf.prefill_stolen_ms() - 0.0) < 1e-9);

        FrontendRequest r_cancel_dec;
        for (int s = 0; s < 3; ++s) r_cancel_dec.record_decode_step_concurrency(4);
        r_cancel_dec.record_prefill_stolen_us(50000ull);
        r_cancel_dec.cancelled.store(true, std::memory_order_release);
        assert(std::fabs(r_cancel_dec.avg_active_decode_slots() - 4.0) < 1e-9);
        assert(std::fabs(r_cancel_dec.prefill_stolen_ms() - 50.0) < 1e-9);

        // CLI --server-role parser fail-closed check
        assert(is_valid_server_role("prod") && is_valid_server_role("bench") && is_valid_server_role("staging"));
        assert(!is_valid_server_role("") && !is_valid_server_role("PROD") && !is_valid_server_role("bogus"));
        {
            ServerArgs sa;
            int rc = 0;
            char a0[] = "g2m_server";
            char a1[] = "--server-role";
            char a2[] = "bench";
            char* argv_ok[] = {a0, a1, a2};
            assert(parse_server_args(3, argv_ok, sa, rc) && sa.server_role == "bench");
        }
        {
            ServerArgs sa;
            int rc = 0;
            char a0[] = "g2m_server";
            char a1[] = "--server-role";
            char a2[] = "invalid_role";
            char* argv_bad[] = {a0, a1, a2};
            assert(!parse_server_args(3, argv_bad, sa, rc) && rc == 2);
        }
        std::printf("[PASS] (7) W4.5 avg_act_dec & pf_stolen_ms accounting (single/multi/preempt/cancel) + --server-role CLI\n");
    }

    // 10. Commit-1 M5-S0.1: Mid-prefill abort zero-leak (256-token prompt @ idle_slice_toks=64 = 4 slices)
    {
        MockModelBackend pfb;
        pfb.prefill_slice_delay_ms.store(40, std::memory_order_relaxed);
        pfb.set_scripted_bytes("Z");

        ServingEngineConfig pcfg;
        pcfg.arch_name = "mock";
        pcfg.topology_label = "TP1";
        pcfg.profile_name = "interactive";
        pcfg.max_slots = 2;
        pcfg.kv_cap = 1024;
        pcfg.idle_slice_toks = 64;  // 256-token prompt -> 4 prefill slices
        pcfg.frontend.max_conc = 2;
        pcfg.frontend.max_queue = 8;
        pcfg.frontend.log_requests = false;
        pcfg.enable_prefix_cache_save = false;  // clean 64/64/64/64 slice ladder (no penultimate split)
        ServingEngine pf_engine(pfb, tok, codec, nullptr, &gv, pcfg);

        auto pfreq = std::make_shared<FrontendRequest>();
        pfreq->prompt_ids.assign(256, kByteBase + 'p');
        pfreq->max_tokens = 8;
        pfreq->t_enqueued = std::chrono::steady_clock::now();
        std::string pf_err;
        int pf_st = 0;
        assert(pf_engine.submit_request(pfreq, pf_err, pf_st) && pf_st == 200);

        // Poll /health until the request is observed mid-prefill (some slices done, not the last one).
        bool saw_mid_prefill = false;
        for (int iter = 0; iter < 500; ++iter) {
            ojson hj;
            pf_engine.populate_health(hj);
            const int done = hj["active_prefill_tokens_done"].get<int>();
            if (hj["prefilling_requests"].get<int>() == 1 && done > 0 && done < 256 &&
                hj["active_prefill_tokens_total"].get<int>() == 256) {
                saw_mid_prefill = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        assert(saw_mid_prefill);

        pfreq->cancelled.store(true, std::memory_order_release);
        std::string pf_reason;
        assert(wait_req_finished(pfreq, std::chrono::milliseconds(5000), &pf_reason));
        assert(pf_reason == "abort");
        // finish_slot() pushes the final token before release_slot(): wait for the release to land.
        for (int iter = 0; iter < 500 && pfb.release_calls.load() == 0u; ++iter) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        // Mid-prefill abort must release the KV slot exactly once (zero slot leak).
        assert(pfb.release_calls.load() == 1u);

        ojson hj_after;
        pf_engine.populate_health(hj_after);
        assert(hj_after["prefilling_requests"].get<int>() == 0);
        assert(hj_after["active_prefill_tokens_done"].get<int>() == 0);
        assert(hj_after["active_prefill_tokens_total"].get<int>() == 0);
        assert(hj_after["active_requests"].get<int>() == 0);
        assert(hj_after["pending_requests"].get<int>() == 0);
        std::string pmet;
        pf_engine.append_prometheus_metrics(pmet);
        assert(pmet.find("g2m_prefilling_requests 0\n") != std::string::npos);
        assert(pmet.find("g2m_active_prefill_tokens_done 0\n") != std::string::npos);
        assert(pmet.find("g2m_active_prefill_tokens_total 0\n") != std::string::npos);
        pf_engine.begin_drain();
        pf_engine.shutdown();
        std::printf("[PASS] (8) Commit-1 mid-prefill abort zero-leak (slices=%llu, release_calls=1, gauges reset)\n",
                    static_cast<unsigned long long>(pfb.prefill_calls.load()));
    }

    // 11. Commit-1 M5-S0.2: pending_q_ cancelled-request pruning prevents false HTTP 429
    {
        MockModelBackend qb;
        qb.slow_delay_ms = 8;
        qb.set_scripted_bytes(std::string(240, 'Q'), /*include_eos=*/false);

        ServingEngineConfig qcfg;
        qcfg.arch_name = "mock";
        qcfg.topology_label = "TP1";
        qcfg.max_slots = 1;
        qcfg.kv_cap = 1024;
        qcfg.frontend.max_conc = 1;
        qcfg.frontend.max_queue = 2;  // queue capacity == 2
        qcfg.frontend.log_requests = false;
        qcfg.enable_prefix_cache_save = false;
        ServingEngine q_engine(qb, tok, codec, nullptr, &gv, qcfg);

        auto mk_qreq = [](int prompt_len, int max_toks) {
            auto r = std::make_shared<FrontendRequest>();
            r->prompt_ids.assign(size_t(prompt_len), kByteBase + 'q');
            r->max_tokens = max_toks;
            r->t_enqueued = std::chrono::steady_clock::now();
            return r;
        };
        std::string q_err;
        int q_st = 0;
        auto busy = mk_qreq(8, 200);
        assert(q_engine.submit_request(busy, q_err, q_st) && q_st == 200);
        bool busy_decoding = false;
        for (int iter = 0; iter < 500; ++iter) {
            ojson hj;
            q_engine.populate_health(hj);
            if (hj["active_requests"].get<int>() == 1 && hj["prefilling_requests"].get<int>() == 0) {
                busy_decoding = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        assert(busy_decoding);

        auto qa = mk_qreq(8, 4);
        auto qb_req = mk_qreq(8, 4);
        assert(q_engine.submit_request(qa, q_err, q_st) && q_st == 200);
        assert(q_engine.submit_request(qb_req, q_err, q_st) && q_st == 200);
        // Queue is full (2/2): a live 3rd request is rejected with HTTP 429.
        auto probe = mk_qreq(8, 4);
        assert(!q_engine.submit_request(probe, q_err, q_st) && q_st == 429);
        // Cancelled queued requests must be pruned instead of pinning queue capacity.
        qa->cancelled.store(true, std::memory_order_release);
        qb_req->cancelled.store(true, std::memory_order_release);
        auto qc = mk_qreq(8, 4);
        assert(q_engine.submit_request(qc, q_err, q_st) && q_st == 200);  // NOT 429
        std::string qa_reason, qb_reason;
        assert(wait_req_finished(qa, std::chrono::milliseconds(2000), &qa_reason) && qa_reason == "abort");
        assert(wait_req_finished(qb_req, std::chrono::milliseconds(2000), &qb_reason) && qb_reason == "abort");

        ojson hj_q;
        q_engine.populate_health(hj_q);
        assert(hj_q["pending_requests"].get<int>() == 1);  // only qc remains queued
        assert(hj_q["active_requests"].get<int>() == 1);   // busy still holds the only slot

        qc->cancelled.store(true, std::memory_order_release);
        busy->cancelled.store(true, std::memory_order_release);
        std::string qc_reason, busy_reason;
        assert(wait_req_finished(qc, std::chrono::milliseconds(2000), &qc_reason) && qc_reason == "abort");
        assert(wait_req_finished(busy, std::chrono::milliseconds(5000), &busy_reason) && busy_reason == "abort");
        std::string qmet;
        q_engine.append_prometheus_metrics(qmet);
        assert(qmet.find("g2m_requests_rejected_total 1\n") != std::string::npos);
        q_engine.begin_drain();
        q_engine.shutdown();
        std::printf("[PASS] (9) Commit-1 pending_q_ cancelled pruning: full(2/2)->429, cancel x2 -> 3rd accepted 200\n");
    }

    // 12. Commit-1 M5-S0.1: finish_slot release_slot exception -> slot_release_errors + slowpath_degraded
    {
        MockModelBackend rb;
        rb.throw_on_release.store(true, std::memory_order_relaxed);
        rb.set_scripted_bytes("A");

        ServingEngineConfig rcfg;
        rcfg.arch_name = "mock";
        rcfg.topology_label = "TP1";
        rcfg.max_slots = 2;
        rcfg.kv_cap = 512;
        rcfg.frontend.max_conc = 2;
        rcfg.frontend.max_queue = 4;
        rcfg.frontend.log_requests = false;
        rcfg.enable_prefix_cache_save = false;
        ServingEngine rel_engine(rb, tok, codec, nullptr, &gv, rcfg);
        {
            ojson hj0;
            rel_engine.populate_health(hj0);
            assert(hj0["slot_release_errors"].get<uint64_t>() == 0u);
            assert(hj0["slowpath_degraded"].get<bool>() == false);
            assert(hj0["slowpath_alerts"].empty());
        }
        auto rreq = std::make_shared<FrontendRequest>();
        rreq->prompt_ids = {1, kByteBase + 'a', kByteBase + 'b'};
        rreq->max_tokens = 8;
        rreq->t_enqueued = std::chrono::steady_clock::now();
        std::string r_err;
        int r_st = 0;
        assert(rel_engine.submit_request(rreq, r_err, r_st) && r_st == 200);
        std::string r_reason;
        assert(wait_req_finished(rreq, std::chrono::milliseconds(5000), &r_reason));
        assert(r_reason == "stop");
        // finish_slot() pushes the final token before release_slot(): wait for the error counter to land.
        ojson hj1;
        bool saw_release_err = false;
        for (int iter = 0; iter < 500; ++iter) {
            rel_engine.populate_health(hj1);
            if (hj1["slot_release_errors"].get<uint64_t>() >= 1u) {
                saw_release_err = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        assert(saw_release_err);
        assert(hj1["slot_release_errors"].get<uint64_t>() == 1u);
        assert(hj1["slowpath_degraded"].get<bool>() == true);
        assert(hj1["slowpath_alerts"].size() == 1u);
        bool saw_slot_release_alert = false;
        for (const auto& a : hj1["slowpath_alerts"]) {
            if (a.get<std::string>() == "slot_release_error") saw_slot_release_alert = true;
        }
        assert(saw_slot_release_alert);
        assert(hj1["active_requests"].get<int>() == 0);
        std::string rmet;
        rel_engine.append_prometheus_metrics(rmet);
        assert(rmet.find("g2m_slot_release_errors_total 1\n") != std::string::npos);
        assert(rmet.find("g2m_slowpath_alert{alert=\"slot_release_error\"} 1\n") != std::string::npos);
        assert(rmet.find("g2m_slowpath_degraded 1\n") != std::string::npos);
        rel_engine.begin_drain();
        rel_engine.shutdown();
        std::printf("[PASS] (10) finish_slot release_slot exception -> slot_release_errors=1, "
                    "slowpath_degraded, alert=\"slot_release_error\"\n");
    }

    // 13a. Commit-1 M5-S0.2: step_prefill_short_batch records queue_wait_us + tail_prefill_us
    {
        MockModelBackend sb;
        sb.enable_prefill_batch.store(true, std::memory_order_relaxed);
        sb.prefill_batch_delay_ms.store(3, std::memory_order_relaxed);
        sb.set_scripted_bytes("OK");

        ServingEngineConfig scfg;
        scfg.arch_name = "mock";
        scfg.topology_label = "TP1";
        scfg.max_slots = 3;  // 1 blocker slot + 2 short-batch slots
        scfg.kv_cap = 512;
        scfg.short_batch_max_prompt = 64;
        scfg.short_batch_max_slots = 8;
        scfg.frontend.max_conc = 3;
        scfg.frontend.max_queue = 8;
        scfg.frontend.log_requests = false;
        scfg.enable_prefix_cache_save = false;
        ServingEngine sb_engine(sb, tok, codec, nullptr, &gv, scfg);

        auto mk_sb = [](int prompt_len, int max_toks) {
            auto r = std::make_shared<FrontendRequest>();
            r->prompt_ids.assign(size_t(prompt_len), kByteBase + 's');
            r->max_tokens = max_toks;
            // Simulate ~5 ms of queue time so record_queue_wait_at() stores a measurable value.
            r->t_enqueued = std::chrono::steady_clock::now() - std::chrono::milliseconds(5);
            return r;
        };
        std::string s_err;
        int s_st = 0;

        // Blocker parks the scheduler inside prefill_chunk until both short prompts are queued.
        sb.prefill_gate_engaged.store(true, std::memory_order_relaxed);
        sb.prefill_gate_open.store(false, std::memory_order_relaxed);
        auto blocker = mk_sb(8, 4);
        assert(sb_engine.submit_request(blocker, s_err, s_st) && s_st == 200);
        for (int iter = 0; iter < 500 && sb.prefill_calls.load() == 0u; ++iter) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        assert(sb.prefill_calls.load() >= 1u);

        auto s1 = mk_sb(16, 4);
        auto s2 = mk_sb(16, 4);
        assert(sb_engine.submit_request(s1, s_err, s_st) && s_st == 200);
        assert(sb_engine.submit_request(s2, s_err, s_st) && s_st == 200);
        ojson hj_s;
        sb_engine.populate_health(hj_s);
        assert(hj_s["pending_requests"].get<int>() == 2);  // both short prompts wait for one batch
        sb.prefill_gate_open.store(true, std::memory_order_relaxed);

        std::string s1_reason, s2_reason, b_reason;
        assert(wait_req_finished(s1, std::chrono::milliseconds(3000), &s1_reason) && s1_reason == "stop");
        assert(wait_req_finished(s2, std::chrono::milliseconds(3000), &s2_reason) && s2_reason == "stop");
        assert(wait_req_finished(blocker, std::chrono::milliseconds(3000), &b_reason) && b_reason == "stop");
        assert(sb.prefill_batch_calls.load() >= 1u);  // 2-slot short batch path actually taken
        for (const auto& r : {s1, s2}) {
            assert(r->queue_wait_recorded.load(std::memory_order_acquire));
            assert(r->queue_wait_us.load(std::memory_order_relaxed) >= 4000ull);
            assert(r->tail_prefill_us.load(std::memory_order_relaxed) >= 1500ull);
        }
        sb.prefill_gate_engaged.store(false, std::memory_order_relaxed);
        sb_engine.begin_drain();
        sb_engine.shutdown();
        std::printf("[PASS] (11) step_prefill_short_batch: prefill_batch_calls=%llu, queue_wait_us=%llu, "
                    "tail_prefill_us=%llu\n",
                    static_cast<unsigned long long>(sb.prefill_batch_calls.load()),
                    static_cast<unsigned long long>(s1->queue_wait_us.load(std::memory_order_relaxed)),
                    static_cast<unsigned long long>(s1->tail_prefill_us.load(std::memory_order_relaxed)));
    }

    // 13b. Commit-1 M5-S0.2: DpTokenHdr forwards dec_steps_seen / dec_act_sum / pf_stolen_us /
    //      error_http_status across a real socketpair + DpRouterServingBackend.
    {
        int data_sv[2] = {-1, -1};
        assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, data_sv) == 0);

        MockModelBackend dpb;
        dpb.slow_delay_ms = 10;
        dpb.prefill_slice_delay_ms.store(20, std::memory_order_relaxed);
        dpb.set_scripted_bytes(std::string(200, 'D'), /*include_eos=*/false);

        ServingEngineConfig dcfg;
        dcfg.arch_name = "mock";
        dcfg.topology_label = "TP1";
        dcfg.max_slots = 2;
        dcfg.kv_cap = 1024;
        dcfg.idle_slice_toks = 2048;
        dcfg.active_slice_toks = 128;
        dcfg.frontend.max_conc = 2;
        dcfg.frontend.max_queue = 8;
        dcfg.frontend.log_requests = false;
        dcfg.enable_prefix_cache_save = false;
        ServingEngine dp_engine(dpb, tok, codec, nullptr, &gv, dcfg);

        DpSharedBoard dp_board{};
        dp_board.replicas[0].ready.store(1u, std::memory_order_release);
        std::atomic<uint32_t> dp_shutdown_req{0u};
        std::thread bridge_thr([&]() {
            run_dp_replica_bridge(dp_engine, data_sv[1], /*vis_fd=*/-1, dp_board.replicas[0],
                                  dp_shutdown_req, /*group_id=*/0);
        });
        for (int iter = 0; iter < 1500 &&
                           dp_board.replicas[0].ready.load(std::memory_order_acquire) == 0u; ++iter) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        assert(dp_board.replicas[0].ready.load(std::memory_order_acquire) != 0u);

        DpRouterConfig drc{};
        drc.arch_name = "mock";
        drc.topo.dp_size = 1;
        drc.topo.tp_size = 1;
        drc.topo.label = "TP1";
        drc.slots_per_replica = 4;
        drc.kv_cap = 1024;
        drc.frontend.served_name = "mock-v24";
        drc.frontend.max_conc = 4;
        drc.frontend.max_queue = 8;
        drc.use_hpu_vision_rpc = false;
        drc.vision_timeout_ms = 200;
        DpRouterServingBackend dp_router(drc, tok, codec, &gv, std::vector<int>{data_sv[0]},
                                         /*vis_fd=*/-1, &dp_board);

        auto mk_dp = [](int prompt_len, int max_toks) {
            auto r = std::make_shared<FrontendRequest>();
            r->prompt_ids.assign(size_t(prompt_len), kByteBase + 'd');
            r->max_tokens = max_toks;
            r->t_enqueued = std::chrono::steady_clock::now();
            return r;
        };
        std::string d_err;
        int d_st = 0;

        // reqA decodes while reqB's prefill slice steals time from it (pf_stolen_us > 0).
        auto dp_a = mk_dp(8, 20);
        assert(dp_router.submit_request(dp_a, d_err, d_st) && d_st == 200);
        for (int iter = 0; iter < 1500 && dpb.decode_batch_calls.load() == 0u; ++iter) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        assert(dpb.decode_batch_calls.load() > 0u);
        auto dp_b = mk_dp(8, 1);
        assert(dp_router.submit_request(dp_b, d_err, d_st) && d_st == 200);

        std::string a_reason, b_reason;
        assert(wait_req_finished(dp_a, std::chrono::milliseconds(8000), &a_reason) && a_reason == "length");
        assert(wait_req_finished(dp_b, std::chrono::milliseconds(8000), &b_reason) && b_reason == "length");
        const uint64_t a_steps = dp_a->dec_steps_seen.load(std::memory_order_acquire);
        const uint64_t a_act = dp_a->dec_act_sum.load(std::memory_order_acquire);
        const uint64_t a_stolen = dp_a->pf_stolen_us.load(std::memory_order_acquire);
        assert(a_steps >= 2u);
        assert(a_act == a_steps);  // single decoding stream -> avg_active_decode_slots == 1.0
        assert(std::fabs(dp_a->avg_active_decode_slots() - 1.0) < 1e-9);
        assert(a_stolen > 0u);

        // Hard KV error on the replica must surface as error_http_status=503 through DpTokenHdr.
        dpb.throw_kv_exhausted.store(true, std::memory_order_relaxed);
        auto dp_c = mk_dp(8, 4);
        assert(dp_router.submit_request(dp_c, d_err, d_st) && d_st == 200);
        std::string c_reason;
        assert(wait_req_finished(dp_c, std::chrono::milliseconds(8000), &c_reason) && c_reason == "abort");
        dpb.throw_kv_exhausted.store(false, std::memory_order_relaxed);
        assert(dp_c->error_http_status.load(std::memory_order_acquire) == 503);

        dp_router.shutdown();
        bridge_thr.join();
        std::printf("[PASS] (12) DpTokenHdr forwarding over socketpair: dec_steps_seen=%llu dec_act_sum=%llu "
                    "pf_stolen_us=%llu error_http_status=%d\n",
                    static_cast<unsigned long long>(a_steps),
                    static_cast<unsigned long long>(a_act),
                    static_cast<unsigned long long>(a_stolen),
                    dp_c->error_http_status.load(std::memory_order_acquire));
    }

    // 13. Commit-2 M5-S1.1: `[THINK]` + json_schema stays on speculative MTP with stop_burst_tok=</think>,
    //     then seamlessly hands off to Guided JSON PDA right at '{' (overriding illegal 'X' argmax).
    {
        MockModelBackend tb;
        tb.force_illegal_first_tok = true;
        std::vector<int32_t> toks;
        // Length 9 ("plan_alph"): prefill='p', 4x 2-tok bursts ("la","n_","al","ph"), then
        // t0=kThinkCloseId which MUST truncate the burst via stop_burst_tok before '{'!
        for (unsigned char c : std::string("plan_alph")) toks.push_back(kByteBase + int32_t(c));
        toks.push_back(kThinkCloseId);
        for (unsigned char c : std::string(R"({"ok":1})")) toks.push_back(kByteBase + int32_t(c));
        toks.push_back(kEosId);
        tb.set_scripted_tokens(toks);

        ServingEngineConfig tcfg;
        tcfg.arch_name = "mock";
        tcfg.topology_label = "TP1";
        tcfg.max_slots = 2;
        tcfg.kv_cap = 512;
        tcfg.frontend.max_conc = 2;
        tcfg.frontend.max_queue = 4;
        tcfg.frontend.log_requests = false;
        tcfg.enable_prefix_cache_save = false;
        ServingEngine t_engine(tb, tok, codec, nullptr, &gv, tcfg);

        GuidedRequestSpec gspec{};
        gspec.mode = GuidedRequestSpec::Mode::JsonSchema;
        gspec.enable_thinking = true;
        gspec.schema_json = nlohmann::ordered_json::parse(
            R"({"type":"object","properties":{"ok":{"type":"integer"}},"required":["ok"],"additionalProperties":false})");
        auto treq = std::make_shared<FrontendRequest>();
        treq->prompt_ids = {1, kByteBase + 'h', kByteBase + 'i'};
        treq->max_tokens = 64;
        treq->sp.temperature = 0.0f;
        treq->guided_wire_spec = gspec.serialize();
        treq->t_enqueued = std::chrono::steady_clock::now();

        std::string terr;
        int tst = 0;
        assert(t_engine.submit_request(treq, terr, tst) && tst == 200);
        std::string trsn;
        assert(wait_req_finished(treq, std::chrono::milliseconds(5000), &trsn) && trsn == "stop");
        std::vector<int32_t> emitted;
        {
            std::lock_guard<std::mutex> lk(treq->mu);
            emitted.assign(treq->out_q.begin(), treq->out_q.end());
        }
        std::string after_think;
        bool saw_close = false;
        for (int32_t id : emitted) {
            if (id == kThinkCloseId) {
                saw_close = true;
            } else if (saw_close && id >= kByteBase && id < kByteBase + 256) {
                after_think.push_back(char(id - kByteBase));
            }
        }
        assert(saw_close);
        assert(after_think == R"({"ok":1})");
        assert(tb.spec_calls.load() >= 4u);                // `[THINK]` stayed on MTP!
        assert(tb.saw_stop_burst_tok_count.load() >= 4u);  // stop_burst_tok == </think> passed!
        assert(tb.logits_download_calls.load() >= 1u);     // ActivePda JSON ran host guided mask!
        ojson thj;
        t_engine.populate_health(thj);
        assert(thj["guided_steps_total"].get<uint64_t>() >= emitted.size());
        assert(thj["guided_fast_accepts_total"].get<uint64_t>() >= 10u);
        t_engine.begin_drain();
        t_engine.shutdown();
        std::printf("[PASS] (13) Commit-2 `[THINK]`+json_schema MTP + stop_burst_tok handoff "
                    "(spec_calls=%llu, stop_tok_seen=%llu, guided_fast=%llu/%llu)\n",
                    static_cast<unsigned long long>(tb.spec_calls.load()),
                    static_cast<unsigned long long>(tb.saw_stop_burst_tok_count.load()),
                    static_cast<unsigned long long>(thj["guided_fast_accepts_total"].get<uint64_t>()),
                    static_cast<unsigned long long>(thj["guided_steps_total"].get<uint64_t>()));
    }

    // 14. Commit-2 M5-S1.1: Cost-gated `mtp_group / plain_group` split:
    //     (a) Pure-function truth table for `SpecBatchHysteresis::should_split_mtp_plain`:
    //         merges low-E stochastic/transient mixed batches (avoiding double weight-read regression),
    //         splits high-E greedy mixed batches when split strictly beats unified plain.
    //     (b) Live ServingEngine test: warm accept_ema >= 3.5 -> 3 greedy MTP siblings stay on MTP
    //         while 1 penalty sibling runs in `plain_slots` without wiping out MTP or downloading sibling logits.
    //     (c) Low-E stochastic mixed batch (T=0.8, E=2.0 <= 3.40) stays merged in a single unified batch.
    {
        // (a) Exhaustive truth-table checks on `should_split_mtp_plain`.
        assert(SpecBatchHysteresis::should_split_mtp_plain(3, 0, 2.0, true, false) == true);
        assert(SpecBatchHysteresis::should_split_mtp_plain(0, 2, 4.0, false, false) == false);
        assert(SpecBatchHysteresis::should_split_mtp_plain(3, 1, 3.9, false, true) == false);   // transient rem<2
        assert(SpecBatchHysteresis::should_split_mtp_plain(3, 1, 2.36, true, false) == false);  // T=0.8 E=2.36 <= 3.40
        assert(SpecBatchHysteresis::should_split_mtp_plain(3, 1, 3.50, true, false) == true);   // T=0.8 E=3.50 > 3.40
        assert(SpecBatchHysteresis::should_split_mtp_plain(3, 1, 2.80, false, false) == false); // greedy E=2.80 <= 2.867
        assert(SpecBatchHysteresis::should_split_mtp_plain(3, 1, 3.00, false, false) == true);  // greedy E=3.00 > 2.867
        assert(SpecBatchHysteresis::should_split_mtp_plain(1, 1, 3.50, false, false) == false); // 1+1 needs E > 3.80

        // (b) High-E greedy mixed batch -> splits `mtp_slots` (3) vs `plain_slots` (1).
        MockModelBackend mb;
        mb.slow_delay_ms = 2;
        mb.mock_burst_len.store(4, std::memory_order_relaxed);
        mb.set_scripted_bytes(std::string(64, 'M'), /*include_eos=*/false);

        ServingEngineConfig mcfg;
        mcfg.arch_name = "mock";
        mcfg.topology_label = "TP4";
        mcfg.tp_size = 4;  // TP4 configures max_gamma3_batch >= 4 so 3 MTP siblings stay on MTP!
        mcfg.max_slots = 4;
        mcfg.kv_cap = 512;
        mcfg.frontend.max_conc = 4;
        mcfg.frontend.max_queue = 8;
        mcfg.frontend.log_requests = false;
        mcfg.enable_prefix_cache_save = false;
        ServingEngine m_engine(mb, tok, codec, nullptr, &gv, mcfg);

        // Warm accept_ema with 1 unconstrained greedy request emitting 4-tok bursts (accept_ema -> 4.0 > 2.867).
        {
            auto warm = std::make_shared<FrontendRequest>();
            warm->prompt_ids = {1, kByteBase + 'w', kByteBase + '0'};
            warm->max_tokens = 12;
            warm->sp.temperature = 0.0f;
            warm->t_enqueued = std::chrono::steady_clock::now();
            std::string werr;
            int wst = 0;
            assert(m_engine.submit_request(warm, werr, wst) && wst == 200);
            std::string wrsn;
            assert(wait_req_finished(warm, std::chrono::milliseconds(5000), &wrsn) && wrsn == "length");
            assert(mb.spec_calls.load() >= 2u);
        }
        const uint64_t sc_before = mb.spec_calls.load();
        const uint64_t ss_before = mb.spec_slots_total.load();
        const uint64_t lc_before = mb.logits_download_calls.load();
        const uint64_t pls_before = mb.plain_logits_slots_total.load();

        // Hold scheduler briefly inside prefill so all 4 mixed requests overlap in decode_step_all().
        mb.prefill_gate_engaged.store(true, std::memory_order_relaxed);
        mb.prefill_gate_open.store(false, std::memory_order_relaxed);
        std::vector<std::shared_ptr<FrontendRequest>> reqs;
        for (int k = 0; k < 4; ++k) {
            auto r = std::make_shared<FrontendRequest>();
            r->prompt_ids = {1, kByteBase + 'a', kByteBase + char('0' + k)};
            r->max_tokens = 32;
            r->sp.temperature = 0.0f;
            if (k == 0) r->sp.repetition_penalty = 1.15f;  // ONLY slot 0 requires plain host logits
            r->t_enqueued = std::chrono::steady_clock::now();
            std::string merr;
            int mst = 0;
            assert(m_engine.submit_request(r, merr, mst) && mst == 200);
            reqs.push_back(std::move(r));
        }
        for (int iter = 0; iter < 500 && mb.prefill_calls.load() <= 1u; ++iter) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        mb.prefill_gate_open.store(true, std::memory_order_relaxed);
        for (auto& r : reqs) {
            std::string rsn;
            assert(wait_req_finished(r, std::chrono::milliseconds(8000), &rsn) && rsn == "length");
        }
        const uint64_t sc = mb.spec_calls.load() - sc_before;
        const uint64_t ss = mb.spec_slots_total.load() - ss_before;
        const uint64_t lc = mb.logits_download_calls.load() - lc_before;
        const uint64_t pls = mb.plain_logits_slots_total.load() - pls_before;
        assert(sc >= 6u);          // 3 sibling slots ran MTP throughout!
        assert(ss >= 18u);
        assert(lc >= 20u);         // penalty slot ran plain logits path!
        assert(pls <= lc + 6u);    // siblings NOT dragged into full-vocab logit download!
        m_engine.begin_drain();
        m_engine.shutdown();

        // (c) Low-E stochastic mixed batch (T=0.8, E=2.0 <= 3.40): cost gate merges into unified batch!
        MockModelBackend lb;
        lb.slow_delay_ms = 2;
        lb.mock_burst_len.store(2, std::memory_order_relaxed);
        lb.set_scripted_bytes(std::string(40, 'L'), /*include_eos=*/false);
        ServingEngine l_engine(lb, tok, codec, nullptr, &gv, mcfg);
        lb.prefill_gate_engaged.store(true, std::memory_order_relaxed);
        lb.prefill_gate_open.store(false, std::memory_order_relaxed);
        std::vector<std::shared_ptr<FrontendRequest>> lreqs;
        for (int k = 0; k < 4; ++k) {
            auto r = std::make_shared<FrontendRequest>();
            r->prompt_ids = {1, kByteBase + 'b', kByteBase + char('0' + k)};
            r->max_tokens = 16;
            r->sp.temperature = 0.8f;
            r->sp.top_p = 0.95f;
            if (k == 0) r->sp.repetition_penalty = 1.15f;
            r->t_enqueued = std::chrono::steady_clock::now();
            std::string lerr;
            int lst = 0;
            assert(l_engine.submit_request(r, lerr, lst) && lst == 200);
            lreqs.push_back(std::move(r));
        }
        for (int iter = 0; iter < 500 && lb.prefill_calls.load() == 0u; ++iter) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        lb.prefill_gate_open.store(true, std::memory_order_relaxed);
        for (auto& r : lreqs) {
            std::string rsn;
            assert(wait_req_finished(r, std::chrono::milliseconds(8000), &rsn) && rsn == "length");
        }
        // Low-E stochastic mixed batch MUST merge rather than pay double weight-read tax!
        assert(lb.logits_download_calls.load() >= 10u);
        assert(lb.plain_logits_slots_total.load() > lb.logits_download_calls.load());
        l_engine.begin_drain();
        l_engine.shutdown();
        std::printf("[PASS] (14) Commit-2 cost-gated mtp_group/plain_group split + anti-regression merge "
                    "(hiE: spec_calls=%llu spec_slots=%llu plain_slots=%llu/%llu; loE: unified_slots=%llu/%llu)\n",
                    static_cast<unsigned long long>(sc),
                    static_cast<unsigned long long>(ss),
                    static_cast<unsigned long long>(pls),
                    static_cast<unsigned long long>(lc),
                    static_cast<unsigned long long>(lb.plain_logits_slots_total.load()),
                    static_cast<unsigned long long>(lb.logits_download_calls.load()));
    }

    // 15. Commit-2 M5-S1.1: `[THINK]` + json_schema with spec_depth=0 & supports_on_device_sampling=true
    //     uses on-device sampling (`want_logits=false`) during `[THINK]`, then Guided logits post-`</think>`.
    {
        MockModelBackend db;
        db.set_supports_speculative_decode(false);
        db.mock_spec_depth.store(0, std::memory_order_relaxed);
        db.set_supports_on_device_sampling(true);
        db.force_illegal_first_tok = true;
        std::vector<int32_t> toks;
        for (unsigned char c : std::string("think_dev")) toks.push_back(kByteBase + int32_t(c));
        toks.push_back(kThinkCloseId);
        for (unsigned char c : std::string(R"({"ok":7})")) toks.push_back(kByteBase + int32_t(c));
        toks.push_back(kEosId);
        db.set_scripted_tokens(toks);

        ServingEngineConfig dcfg;
        dcfg.arch_name = "mock";
        dcfg.topology_label = "TP1";
        dcfg.max_slots = 2;
        dcfg.kv_cap = 512;
        dcfg.frontend.max_conc = 2;
        dcfg.frontend.max_queue = 4;
        dcfg.frontend.log_requests = false;
        dcfg.enable_prefix_cache_save = false;
        ServingEngine d_engine(db, tok, codec, nullptr, &gv, dcfg);

        GuidedRequestSpec gspec{};
        gspec.mode = GuidedRequestSpec::Mode::JsonSchema;
        gspec.enable_thinking = true;
        gspec.schema_json = nlohmann::ordered_json::parse(
            R"({"type":"object","properties":{"ok":{"type":"integer"}},"required":["ok"],"additionalProperties":false})");
        auto dreq = std::make_shared<FrontendRequest>();
        dreq->prompt_ids = {1, kByteBase + 'x', kByteBase + 'y'};
        dreq->max_tokens = 64;
        dreq->sp.temperature = 0.8f;
        dreq->sp.top_p = 0.95f;
        dreq->guided_wire_spec = gspec.serialize();
        dreq->t_enqueued = std::chrono::steady_clock::now();

        std::string derr;
        int dst = 0;
        assert(d_engine.submit_request(dreq, derr, dst) && dst == 200);
        std::string drsn;
        assert(wait_req_finished(dreq, std::chrono::milliseconds(5000), &drsn) && drsn == "stop");
        std::vector<int32_t> emitted;
        {
            std::lock_guard<std::mutex> lk(dreq->mu);
            emitted.assign(dreq->out_q.begin(), dreq->out_q.end());
        }
        std::string after_think;
        bool saw_close = false;
        for (int32_t id : emitted) {
            if (id == kThinkCloseId) {
                saw_close = true;
            } else if (saw_close && id >= kByteBase && id < kByteBase + 256) {
                after_think.push_back(char(id - kByteBase));
            }
        }
        assert(saw_close);
        assert(after_think == R"({"ok":7})");
        assert(db.spec_calls.load() == 0u);
        assert(db.dev_sample_calls.load() >= 8u);      // `[THINK]` ran on-device sampling (`want_logits=false`)!
        assert(db.logits_download_calls.load() >= 8u); // JSON tokens ran host Guided PDA!
        ojson dhj;
        d_engine.populate_health(dhj);
        assert(dhj["guided_fast_accepts_total"].get<uint64_t>() >= 9u);
        d_engine.begin_drain();
        d_engine.shutdown();
        std::printf("[PASS] (15) Commit-2 `[THINK]`+json_schema on-device sampling (spec_depth=0): "
                    "dev_sample_calls=%llu, logits_calls=%llu, guided_fast=%llu/%llu\n",
                    static_cast<unsigned long long>(db.dev_sample_calls.load()),
                    static_cast<unsigned long long>(db.logits_download_calls.load()),
                    static_cast<unsigned long long>(dhj["guided_fast_accepts_total"].get<uint64_t>()),
                    static_cast<unsigned long long>(dhj["guided_steps_total"].get<uint64_t>()));
    }

    // 16. Commit-3 M5-S1.2: Aligned slicing (prefill_align_quantum=256), no remaining-1 tail split,
    //     is_last prefix save at prompt_len, and fail-closed HTTP 400 when want_plp > max_rpc_tokens_cap.
    {
        MockModelBackend ab;
        ab.set_scripted_bytes("OK");

        ServingEngineConfig acfg;
        acfg.arch_name = "mock";
        acfg.topology_label = "TP4";
        acfg.tp_size = 4;
        acfg.max_slots = 2;
        acfg.kv_cap = 2048;
        acfg.idle_slice_toks = 512;
        acfg.active_slice_toks = 512;
        acfg.prefill_align_quantum = 256;
        acfg.max_rpc_tokens_cap = 512;
        acfg.enable_prefix_cache_save = true;
        acfg.frontend.max_conc = 2;
        acfg.frontend.max_queue = 4;
        acfg.frontend.log_requests = false;
        ServingEngine a_engine(ab, tok, codec, nullptr, &gv, acfg);

        auto req1 = std::make_shared<FrontendRequest>();
        req1->prompt_ids.assign(1100, kByteBase + 'a');
        req1->max_tokens = 4;
        req1->t_enqueued = std::chrono::steady_clock::now();
        std::string aerr;
        int ast = 0;
        assert(a_engine.submit_request(req1, aerr, ast) && ast == 200);
        std::string arsn;
        assert(wait_req_finished(req1, std::chrono::milliseconds(5000), &arsn) && arsn == "stop");
        const auto lens = ab.recorded_prefill_lens();
        assert(lens.size() == 3u && lens[0] == 512u && lens[1] == 512u && lens[2] == 76u);  // NO 75+1 split!
        assert(ab.prefix_saves.load() == 1u && ab.last_saved_prefix_len() == 1100u);

        // want_plp over max_rpc_tokens_cap (600 > 512) MUST fail closed with HTTP 400 (no silent truncation).
        auto req2 = std::make_shared<FrontendRequest>();
        req2->prompt_ids.assign(600, kByteBase + 'b');
        req2->max_tokens = 4;
        req2->req_prompt_logprobs = 0;
        req2->t_enqueued = std::chrono::steady_clock::now();
        assert(a_engine.submit_request(req2, aerr, ast) && ast == 200);
        std::string arsn2;
        assert(wait_req_finished(req2, std::chrono::milliseconds(5000), &arsn2) && arsn2 == "abort");
        assert(req2->error_http_status.load(std::memory_order_acquire) == 400);

        a_engine.begin_drain();
        a_engine.shutdown();
        std::printf("[PASS] (16) Commit-3 M5-S1.2 aligned slicing [512,512,76] (no rem-1 split, save=1100) "
                    "+ want_plp>cap fail-closed 400\n");
    }

    // 17. Commit-3 M5-S1.2: prefill_share_pct=0 anti-starvation floor + short_batch Match probe memoization.
    {
        MockModelBackend zb;
        zb.slow_delay_ms = 2;
        zb.enable_prefill_batch.store(true, std::memory_order_relaxed);
        zb.set_scripted_bytes(std::string(30, 'Z'), /*include_eos=*/false);

        ServingEngineConfig zcfg;
        zcfg.arch_name = "mock";
        zcfg.topology_label = "TP4";
        zcfg.tp_size = 4;
        zcfg.max_slots = 3;
        zcfg.kv_cap = 1024;
        zcfg.prefill_share_pct = 0;  // previously starved prefill forever while decoding!
        zcfg.short_batch_max_prompt = 64;
        zcfg.frontend.max_conc = 3;
        zcfg.frontend.max_queue = 8;
        zcfg.frontend.log_requests = false;
        zcfg.enable_prefix_cache_save = false;
        ServingEngine z_engine(zb, tok, codec, nullptr, &gv, zcfg);

        auto dec_req = std::make_shared<FrontendRequest>();
        dec_req->prompt_ids.assign(16, kByteBase + 'd');
        dec_req->max_tokens = 30;
        dec_req->t_enqueued = std::chrono::steady_clock::now();
        std::string zerr;
        int zst = 0;
        assert(z_engine.submit_request(dec_req, zerr, zst) && zst == 200);
        for (int iter = 0; iter < 500 && zb.decode_batch_calls.load() == 0u; ++iter) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        assert(zb.decode_batch_calls.load() > 0u);

        // Submit two 40-token short prompts (>=32 so Match probe runs) while dec_req is actively decoding.
        auto sh1 = std::make_shared<FrontendRequest>();
        sh1->prompt_ids.assign(40, kByteBase + 's');
        sh1->max_tokens = 4;
        sh1->t_enqueued = std::chrono::steady_clock::now();
        auto sh2 = std::make_shared<FrontendRequest>();
        sh2->prompt_ids.assign(40, kByteBase + 't');
        sh2->max_tokens = 4;
        sh2->t_enqueued = std::chrono::steady_clock::now();
        assert(z_engine.submit_request(sh1, zerr, zst) && zst == 200);
        assert(z_engine.submit_request(sh2, zerr, zst) && zst == 200);

        std::string r0, r1, r2;
        assert(wait_req_finished(sh1, std::chrono::milliseconds(6000), &r1) && r1 == "length");
        assert(wait_req_finished(sh2, std::chrono::milliseconds(6000), &r2) && r2 == "length");
        assert(wait_req_finished(dec_req, std::chrono::milliseconds(6000), &r0) && r0 == "length");
        // Match probe must be memoized per slot (at most 1 short_batch probe + 1 step_prefill probe per slot).
        assert(zb.prefix_match_calls.load() <= 4u);
        z_engine.begin_drain();
        z_engine.shutdown();
        std::printf("[PASS] (17) Commit-3 M5-S1.2 prefill_share_pct=0 anti-starvation + short_batch Match "
                    "memoization (match_calls=%llu)\n",
                    static_cast<unsigned long long>(zb.prefix_match_calls.load()));
    }

    // 18. Commit-5 NC-4: serving_sample_logits (penalties -> T -> min_p -> top_k -> top_p) +
    //     supports_on_device_penalties keeps penalty+min_p slots on MTP/on-device fast path!
    {
        // (a) Direct serving_sample_logits min_p + penalty ordering check:
        // Token 20 has raw logit 0.0 (p=1.0), token 21 has log(0.2) (p=0.2).
        // With min_p=0.5, token 21 MUST NEVER be sampled across 100 seeds.
        // With min_p=0.0, token 21 MUST be sampled at least once across 100 seeds.
        std::vector<int32_t> empty_ids;
        SamplingParams sp_mp{};
        sp_mp.temperature = 1.0f;
        sp_mp.top_p = 1.0f;
        sp_mp.min_p = 0.5f;
        int cnt21_mp = 0;
        for (uint64_t sd = 1; sd <= 100; ++sd) {
            std::vector<float> lg(kVocabSize, -50.0f);
            lg[20] = 0.0f;
            lg[21] = std::log(0.2f);
            const int32_t tok = serving_sample_logits(lg.data(), lg.size(), sp_mp, empty_ids, empty_ids, sd, nullptr);
            assert(tok == 20);
            if (tok == 21) ++cnt21_mp;
        }
        assert(cnt21_mp == 0);
        sp_mp.min_p = 0.0f;
        int cnt21_no = 0;
        for (uint64_t sd = 1; sd <= 100; ++sd) {
            std::vector<float> lg(kVocabSize, -50.0f);
            lg[20] = 0.0f;
            lg[21] = std::log(0.2f);
            const int32_t tok = serving_sample_logits(lg.data(), lg.size(), sp_mp, empty_ids, empty_ids, sd, nullptr);
            if (tok == 21) ++cnt21_no;
        }
        assert(cnt21_no > 0);
        // Penalties applied BEFORE T & min_p: penalize token 20 heavily -> token 21 becomes new max!
        SamplingParams sp_pen{};
        sp_pen.temperature = 1.0f;
        sp_pen.top_p = 1.0f;
        sp_pen.min_p = 0.9f;
        sp_pen.presence_penalty = 5.0f;
        std::vector<int32_t> gen_ids = {20};
        std::vector<float> lg_p(kVocabSize, -50.0f);
        lg_p[20] = 0.0f;
        lg_p[21] = -1.0f;
        assert(serving_sample_logits(lg_p.data(), lg_p.size(), sp_pen, empty_ids, gen_ids, 777u, nullptr) == 21);

        // (b) Backend with supports_on_device_penalties=true keeps penalty+min_p request on MTP path
        //     and forwards min_p + repetition/presence/frequency_penalty accurately!
        MockModelBackend pb;
        pb.set_supports_on_device_sampling(true);
        pb.set_supports_on_device_penalties(true);
        pb.set_supports_speculative_decode(true);
        pb.mock_spec_depth.store(3);
        pb.set_scripted_bytes("ABCDEFGHIJ");
        ServingEngineConfig pcfg;
        pcfg.arch_name = "mock";
        pcfg.topology_label = "TP4";
        pcfg.tp_size = 4;
        pcfg.max_slots = 2;
        pcfg.kv_cap = 1024;
        pcfg.frontend.max_conc = 2;
        pcfg.frontend.max_queue = 4;
        pcfg.frontend.log_requests = false;
        pcfg.enable_prefix_cache_save = false;
        ServingEngine p_engine(pb, tok, codec, nullptr, &gv, pcfg);

        auto preq = std::make_shared<FrontendRequest>();
        preq->prompt_ids = {1, kByteBase + 'a', kByteBase + 'b'};
        preq->max_tokens = 12;
        preq->sp.temperature = 0.7f;
        preq->sp.min_p = 0.08f;
        preq->sp.repetition_penalty = 1.15f;
        preq->sp.presence_penalty = 0.25f;
        preq->sp.frequency_penalty = 0.35f;
        preq->t_enqueued = std::chrono::steady_clock::now();
        std::string perr;
        int pst = 0;
        assert(p_engine.submit_request(preq, perr, pst) && pst == 200);
        std::string prsn;
        assert(wait_req_finished(preq, std::chrono::milliseconds(5000), &prsn) && prsn == "stop");
        assert(pb.spec_calls.load() >= 1u);
        assert(pb.logits_download_calls.load() == 0u);  // Stayed on device despite penalties!
        const BackendSamplingConfig got_sc = pb.last_sampling_cfg();
        assert(std::fabs(got_sc.min_p - 0.08f) < 1e-6f);
        assert(std::fabs(got_sc.repetition_penalty - 1.15f) < 1e-6f);
        assert(std::fabs(got_sc.presence_penalty - 0.25f) < 1e-6f);
        assert(std::fabs(got_sc.frequency_penalty - 0.35f) < 1e-6f);
        p_engine.begin_drain();
        p_engine.shutdown();
        std::printf("[PASS] (18) Commit-5 NC-4 serving_sample_logits min_p+penalties ordering + "
                    "on-device penalty forwarding (spec_calls=%llu, logits_calls=0)\n",
                    static_cast<unsigned long long>(pb.spec_calls.load()));
    }

    // 19. comm_backend /health export (ServingEngine + DpRouterServingBackend) & void submit_frame() zero-copy dispatch.
    {
        // (a) ServingEngine::populate_health must report "single", "hcl", "native" (never null/missing).
        MockModelBackend cb;
        ServingEngineConfig ccfg;
        ccfg.arch_name = "mistral5";
        ccfg.topology_label = "TP2";
        ccfg.tp_size = 2;
        ccfg.max_slots = 2;
        ccfg.kv_cap = 512;
        ccfg.frontend.max_conc = 2;
        ccfg.frontend.max_queue = 4;
        ccfg.frontend.log_requests = false;
        ccfg.enable_prefix_cache_save = false;
        ServingEngine c_eng(cb, tok, codec, nullptr, &gv, ccfg);
        {
            ojson h;
            c_eng.populate_health(h);
            assert(h.contains("comm_backend") && h["comm_backend"].is_string() &&
                   h["comm_backend"].get<std::string>() == "single");
        }
        cb.set_comm_backend_name("hcl");
        {
            ojson h;
            c_eng.populate_health(h);
            assert(h["comm_backend"].get<std::string>() == "hcl");
        }
        cb.set_comm_backend_name("native");
        {
            ojson h;
            c_eng.populate_health(h);
            assert(h["comm_backend"].get<std::string>() == "native");
        }
        c_eng.begin_drain();
        c_eng.shutdown();

        // (b) DpRouterServingBackend::populate_health exports comm_backend ("native" / "hcl" / fallback "single").
        for (const auto& [cfg_val, exp_val] : std::vector<std::pair<std::string, std::string>>{
                 {"native", "native"}, {"hcl", "hcl"}, {"", "single"}}) {
            int sv[2] = {-1, -1};
            assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
            DpSharedBoard brd{};
            brd.replicas[0].ready.store(1u, std::memory_order_release);
            DpRouterConfig drc{};
            drc.arch_name = "mistral5";
            drc.comm_backend = cfg_val;
            drc.topo.dp_size = 1;
            drc.topo.tp_size = 2;
            drc.topo.label = "TP2";
            DpRouterServingBackend dr(drc, tok, codec, &gv, std::vector<int>{sv[0]}, -1, &brd);
            ojson rh;
            dr.populate_health(rh);
            assert(rh.contains("comm_backend") && rh["comm_backend"].is_string() &&
                   rh["comm_backend"].get<std::string>() == exp_val);
            std::string rm;
            dr.append_prometheus_metrics(rm);
            const std::string exp_gauge =
                (exp_val == "native") ? "g2m_comm_backend_native 1\n" : "g2m_comm_backend_native 0\n";
            assert(rm.find(exp_gauge) != std::string::npos);
            dr.begin_drain();
            dr.shutdown();
            ::close(sv[1]);
        }

        // (c) ClusterServingRuntime::submit_frame() dispatches with StepFrameResult* == nullptr
        //     (zero 60 KB stack copy on void frames like SlotRelease), while capture frames pass non-null.
        class MockClusterBackend final : public ModelBackend {
        public:
            MockClusterBackend() : arena_(std::make_unique<StepFrameDataArena>()) {
                caps_.model_family = "mock-cluster";
                caps_.architecture_tag = "Mock-Cluster";
                caps_.world_size = 1;
                caps_.tp_size = 1;
                caps_.dp_groups = 1;
                caps_.ep_size = 1;
                caps_.max_seq_len = 2048;
                caps_.max_slots_per_rank = 2;
                caps_.vocab_size = kVocabSize;
                ccaps_.kv_paged = true;
                ccaps_.host_kv_offload = false;
                ccaps_.tp4_dense = false;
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
                tm.kv_budget.total_frames = 100;
                tm.kv_budget.free_frames = 100;
                tm.kv_budget.admission_free_pages = 100;
                tm.rank_admit_free[0] = 100;
                return tm;
            }
            void execute_cluster_frame(const StepFrameControl& ctrl, StepFrameResult* res) override {
                if (res == nullptr) {
                    void_frames.fetch_add(1u, std::memory_order_relaxed);
                    if (ctrl.hdr.kind == StepFrameKind::SlotRelease) {
                        void_slot_releases.fetch_add(1u, std::memory_order_relaxed);
                    }
                    return;
                }
                capture_frames.fetch_add(1u, std::memory_order_relaxed);
                res->reset();
                res->res_ok[0] = 1u;
                if (ctrl.hdr.kind == StepFrameKind::PrefillSingle) {
                    const int s = ctrl.body.pf_slice.target_slot;
                    if (s >= 0 && size_t(s) < kStepFrameMaxSlotsPerRank) {
                        res->out_tokens[0][s] = kByteBase + 'O';
                        res->out_rmin[0][s] = 0;
                    }
                } else if (ctrl.hdr.kind == StepFrameKind::DecodeC1) {
                    res->out_tokens[0][0] = kEosId;
                    res->out_count[0][0] = 1;
                    res->out_multi[0][0][0] = kEosId;
                } else if (ctrl.hdr.kind == StepFrameKind::DecodeDp) {
                    for (int s = 0; s < 2; ++s) {
                        res->out_tokens[0][s] = kEosId;
                        res->out_count[0][s] = 1;
                        res->out_multi[0][s][0] = kEosId;
                    }
                }
            }
            std::atomic<uint64_t> void_frames{0};
            std::atomic<uint64_t> void_slot_releases{0};
            std::atomic<uint64_t> capture_frames{0};
        private:
            ModelCapabilities caps_{};
            ClusterCapabilities ccaps_{};
            std::unique_ptr<StepFrameDataArena> arena_;
        };

        MockClusterBackend clb;
        ServingEngineConfig clcfg;
        clcfg.arch_name = "mock-cluster";
        clcfg.topology_label = "TP1";
        clcfg.profile_name = "interactive";
        clcfg.roce_sysfs_dir = "off";
        clcfg.max_slots = 2;
        clcfg.kv_cap = 2048;
        clcfg.frontend.max_conc = 2;
        clcfg.frontend.max_queue = 4;
        clcfg.frontend.log_requests = false;
        clcfg.cluster.enable_cluster_scheduler = true;
        clcfg.cluster.world_size = 1;
        clcfg.cluster.slots_per_rank = 2;
        clcfg.cluster.dummy_slot = 2;
        clcfg.cluster.gen_seq_cap = 2048;
        clcfg.cluster.eos_id = kEosId;
        clcfg.cluster.eot_id = kEosId;
        clcfg.cluster.bos_id = 1;
        clcfg.cluster.use_spec_drafter = false;
        ServingEngine cl_eng(clb, tok, codec, nullptr, &gv, clcfg);
        auto cl_req = cl_eng.create_request();
        cl_req->prompt_ids = {1, kByteBase + 'h', kByteBase + 'i'};
        cl_req->max_tokens = 4;
        cl_req->t_enqueued = std::chrono::steady_clock::now();
        std::string cl_err;
        int cl_st = 0;
        assert(cl_eng.submit_request(cl_req, cl_err, cl_st) && cl_st == 200);
        std::string cl_rsn;
        assert(wait_req_finished(cl_req, std::chrono::milliseconds(5000), &cl_rsn) && cl_rsn == "stop");
        // Wait briefly for post-completion SlotRelease void frame (or shutdown drain).
        for (int i = 0; i < 100 && clb.void_slot_releases.load() == 0u; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        cl_eng.begin_drain();
        cl_eng.shutdown();
        assert(clb.capture_frames.load() >= 1u);
        assert(clb.void_frames.load() >= 1u);
        assert(clb.void_slot_releases.load() >= 1u);
        // (d) Multi-DP ClusterScheduler routes PrefillSingle with dp_isolated=1 ONLY when a peer DP
        //     rank lacks physical free frames for dummy_slot, and keeps dp_isolated=0 (full SP) otherwise.
        class MockMultiDpClusterBackend final : public ModelBackend {
        public:
            explicit MockMultiDpClusterBackend(int peer_free)
                : peer_free_(peer_free), arena_(std::make_unique<StepFrameDataArena>()) {
                caps_.model_family = "mock-dp2";
                caps_.architecture_tag = "Mock-DP2";
                caps_.world_size = 2;
                caps_.tp_size = 1;
                caps_.dp_groups = 2;
                caps_.ep_size = 2;
                caps_.max_seq_len = 2048;
                caps_.max_slots_per_rank = 2;
                caps_.vocab_size = kVocabSize;
                ccaps_.kv_paged = true;
                ccaps_.host_kv_offload = false;
                ccaps_.tp4_dense = false;
                ccaps_.is_dp2_tp4 = false;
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
                tm.kv_budget.total_frames = 10;
                tm.kv_budget.free_frames = 10;
                tm.kv_budget.admission_free_pages = 10;
                tm.rank_admit_free[0] = 10;
                tm.rank_admit_free[1] = peer_free_;
                tm.per_rank_hbm.resize(2);
                tm.per_rank_hbm[0].valid = true;
                tm.per_rank_hbm[0].kv_pool_total_frames = 10;
                tm.per_rank_hbm[0].kv_pool_used_frames = 0;
                tm.per_rank_hbm[1].valid = true;
                tm.per_rank_hbm[1].kv_pool_total_frames = 10;
                tm.per_rank_hbm[1].kv_pool_used_frames = uint64_t(10 - peer_free_);
                return tm;
            }
            void execute_cluster_frame(const StepFrameControl& ctrl, StepFrameResult* res) override {
                if (res == nullptr) return;
                res->reset();
                res->res_ok[0] = 1u;
                res->res_ok[1] = 1u;
                if (ctrl.hdr.kind == StepFrameKind::PrefillSingle) {
                    const int r = ctrl.body.pf_slice.target_rank;
                    const int s = ctrl.body.pf_slice.target_slot;
                    pf_dp_isolated.store(ctrl.body.pf_slice.dp_isolated, std::memory_order_relaxed);
                    pf_replicate_slot0.store(ctrl.body.pf_slice.replicate_slot0, std::memory_order_relaxed);
                    res->out_tokens[r][s] = kByteBase + 'O';
                    res->out_rmin[r][s] = 0;
                } else if (ctrl.hdr.kind == StepFrameKind::DecodeC1 || ctrl.hdr.kind == StepFrameKind::DecodeDp) {
                    for (int r = 0; r < 2; ++r) {
                        for (int s = 0; s < 2; ++s) {
                            res->out_tokens[r][s] = kEosId;
                            res->out_count[r][s] = 1;
                            res->out_multi[r][s][0] = kEosId;
                        }
                    }
                }
            }
            std::atomic<int> pf_dp_isolated{-1};
            std::atomic<int> pf_replicate_slot0{-1};
        private:
            int peer_free_ = 10;
            ModelCapabilities caps_{};
            ClusterCapabilities ccaps_{};
            std::unique_ptr<StepFrameDataArena> arena_;
        };

        auto run_dp2_case = [&](int peer_free, int expect_iso, int expect_rep) {
            MockMultiDpClusterBackend mb(peer_free);
            ServingEngineConfig cfg;
            cfg.arch_name = "mock-dp2";
            cfg.topology_label = "DP2";
            cfg.profile_name = "interactive";
            cfg.roce_sysfs_dir = "off";
            cfg.dp_size = 2;
            cfg.tp_size = 1;
            cfg.max_slots = 4;
            cfg.kv_cap = 2048;
            cfg.frontend.max_conc = 4;
            cfg.frontend.max_queue = 8;
            cfg.frontend.log_requests = false;
            cfg.cluster.enable_cluster_scheduler = true;
            cfg.cluster.world_size = 2;
            cfg.cluster.slots_per_rank = 2;
            cfg.cluster.dummy_slot = 2;
            cfg.cluster.gen_seq_cap = 2048;
            cfg.cluster.eos_id = kEosId;
            cfg.cluster.eot_id = kEosId;
            cfg.cluster.bos_id = 1;
            cfg.cluster.use_spec_drafter = false;
            ServingEngine eng(mb, tok, codec, nullptr, &gv, cfg);
            auto r = eng.create_request();
            r->prompt_ids = {1, kByteBase + 'h', kByteBase + 'i'};
            r->max_tokens = 4;
            r->t_enqueued = std::chrono::steady_clock::now();
            std::string err;
            int st = 0;
            assert(eng.submit_request(r, err, st) && st == 200);
            std::string rsn;
            assert(wait_req_finished(r, std::chrono::milliseconds(5000), &rsn) && rsn == "stop");
            eng.begin_drain();
            eng.shutdown();
            assert(mb.pf_dp_isolated.load() == expect_iso);
            assert(mb.pf_replicate_slot0.load() == expect_rep);
        };
        // Peer has 10/10 free (>= 4 needed) -> full SP (dp_isolated=0, replicate_slot0=1).
        run_dp2_case(/*peer_free=*/10, /*expect_iso=*/0, /*expect_rep=*/1);
        // Peer has only 1/10 free (< 4 needed) -> isolated dp_mode=true (dp_isolated=1, replicate_slot0=0).
        run_dp2_case(/*peer_free=*/1, /*expect_iso=*/1, /*expect_rep=*/0);
        std::printf("[PASS] (19) comm_backend /health+/metrics export + void submit_frame() zero-copy "
                    "(capture=%llu, void=%llu, slot_rel=%llu) + multi-DP peer-pressure dp_isolated routing\n",
                    static_cast<unsigned long long>(clb.capture_frames.load()),
                    static_cast<unsigned long long>(clb.void_frames.load()),
                    static_cast<unsigned long long>(clb.void_slot_releases.load()));
    }

    // 20. M5-Serve P2: SpecBatchHysteresis bypass_remaining=8 / v2_in_high_batch vs plain_slots clearing has_last_h.
    //     (a) Backend mirroring Mistral5Engine (plain decode clears slots_[sl].has_last_h = false):
    //         Req 1 emits 4 low-accept steps (burst=1) -> trips bypass_remaining=8 -> step 5 runs plain_slots
    //         and clears has_last_h=false. Subsequent fresh high-accept Reqs 2..4 MUST immediately run MTP
    //         (never poisoned by stale bypass_remaining=7 / in_probe=true / low accept_ema!).
    //     (b) High-batch B=5 (> TP4 batch_cap=4) clears has_last_h on all 5 slots -> subsequent fresh B=1
    //         high-accept request MUST run MTP immediately (never poisoned by stale v2_in_high_batch cooldown!).
    //     (c) Non-dropping backend (plain decode preserves slot_spec_ready=true): bypass runs all 8 plain steps
    //         and probes/resumes MTP on step 9 unchanged.
    {
        ServingEngineConfig hcfg;
        hcfg.arch_name = "mistral5";
        hcfg.topology_label = "TP4";
        hcfg.tp_size = 4;
        hcfg.max_slots = 6;
        hcfg.kv_cap = 1024;
        hcfg.frontend.max_conc = 6;
        hcfg.frontend.max_queue = 8;
        hcfg.frontend.log_requests = false;
        hcfg.enable_prefix_cache_save = false;

        // (a) Low-accept bypass cascade regression guard on has_last_h-dropping backend.
        {
            MockModelBackend hb;
            hb.set_supports_speculative_decode(true);
            hb.mock_spec_depth.store(3);
            hb.mock_exact_burst_len.store(1);  // emit=1.0 < 1.4 -> trips bypass_remaining=8 after 4 steps
            hb.plain_clears_spec_ready.store(true);
            hb.set_scripted_bytes(std::string(64, 'A'), /*include_eos=*/false);
            ServingEngine heng(hb, tok, codec, nullptr, &gv, hcfg);

            auto r1 = std::make_shared<FrontendRequest>();
            r1->prompt_ids = {1, kByteBase + 'a', kByteBase + '1'};
            r1->max_tokens = 14;
            r1->sp.temperature = 0.0f;
            r1->t_enqueued = std::chrono::steady_clock::now();
            std::string err;
            int st = 0;
            assert(heng.submit_request(r1, err, st) && st == 200);
            std::string rsn;
            assert(wait_req_finished(r1, std::chrono::milliseconds(5000), &rsn) && rsn == "length");
            assert(hb.spec_calls.load() >= 4u);  // r1 tripped bypass after 4 low-accept MTP steps

            // Switch to high-accept (burst=4); fresh requests MUST NOT be poisoned by stale bypass_remaining!
            hb.mock_exact_burst_len.store(4);
            for (int ri = 2; ri <= 4; ++ri) {
                const uint64_t sc0 = hb.spec_calls.load();
                auto r = std::make_shared<FrontendRequest>();
                r->prompt_ids = {1, kByteBase + 'b', kByteBase + char('0' + ri)};
                r->max_tokens = 16;
                r->sp.temperature = 0.0f;
                r->t_enqueued = std::chrono::steady_clock::now();
                assert(heng.submit_request(r, err, st) && st == 200);
                assert(wait_req_finished(r, std::chrono::milliseconds(5000), &rsn) && rsn == "length");
                const uint64_t sc_delta = hb.spec_calls.load() - sc0;
                if (sc_delta == 0u) {
                    std::fprintf(stderr, "[RED-FAIL] (20a) Req %d poisoned off MTP by stale bypass_remaining "
                                 "(spec_calls_delta=0)\n", ri);
                    heng.begin_drain();
                    heng.shutdown();
                    svr.stop();
                    http_thr.join();
                    return 1;
                }
            }
            heng.begin_drain();
            heng.shutdown();
        }

        // (b) High-batch B=5 (> TP4 batch_cap=4) cooldown cascade guard on has_last_h-dropping backend.
        {
            MockModelBackend hb;
            hb.set_supports_speculative_decode(true);
            hb.mock_spec_depth.store(3);
            hb.mock_exact_burst_len.store(4);
            hb.plain_clears_spec_ready.store(true);
            hb.set_scripted_bytes(std::string(64, 'B'), /*include_eos=*/false);
            ServingEngine heng(hb, tok, codec, nullptr, &gv, hcfg);

            hb.prefill_gate_engaged.store(true, std::memory_order_relaxed);
            hb.prefill_gate_open.store(false, std::memory_order_relaxed);
            std::vector<std::shared_ptr<FrontendRequest>> b5;
            std::string err;
            int st = 0;
            for (int k = 0; k < 5; ++k) {
                auto r = std::make_shared<FrontendRequest>();
                r->prompt_ids = {1, kByteBase + 'c', kByteBase + char('0' + k)};
                r->max_tokens = 2;  // retires right after high-batch plain step wipes has_last_h!
                r->sp.temperature = 0.0f;
                r->t_enqueued = std::chrono::steady_clock::now();
                assert(heng.submit_request(r, err, st) && st == 200);
                b5.push_back(std::move(r));
            }
            for (int iter = 0; iter < 500 && hb.prefill_calls.load() == 0u; ++iter) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            hb.prefill_gate_open.store(true, std::memory_order_relaxed);
            std::string rsn;
            for (auto& r : b5) {
                assert(wait_req_finished(r, std::chrono::milliseconds(5000), &rsn) && rsn == "length");
            }

            const uint64_t sc0 = hb.spec_calls.load();
            auto r_after = std::make_shared<FrontendRequest>();
            r_after->prompt_ids = {1, kByteBase + 'z', kByteBase + '9'};
            r_after->max_tokens = 12;
            r_after->sp.temperature = 0.0f;
            r_after->t_enqueued = std::chrono::steady_clock::now();
            assert(heng.submit_request(r_after, err, st) && st == 200);
            assert(wait_req_finished(r_after, std::chrono::milliseconds(5000), &rsn) && rsn == "length");
            if (hb.spec_calls.load() - sc0 == 0u) {
                std::fprintf(stderr, "[RED-FAIL] (20b) Fresh B=1 req poisoned off MTP by stale v2_in_high_batch "
                             "cooldown (spec_calls_delta=0)\n");
                heng.begin_drain();
                heng.shutdown();
                svr.stop();
                http_thr.join();
                return 1;
            }
            heng.begin_drain();
            heng.shutdown();
        }

        // (c) Non-dropping backend preserves 8-step bypass + step-9 MTP probe recovery unchanged.
        {
            MockModelBackend nb;
            nb.set_supports_speculative_decode(true);
            nb.mock_spec_depth.store(3);
            nb.mock_exact_burst_len.store(1);  // trips bypass after 4 steps
            nb.plain_clears_spec_ready.store(false);
            nb.set_scripted_bytes(std::string(64, 'C'), /*include_eos=*/false);
            ServingEngine neng(nb, tok, codec, nullptr, &gv, hcfg);

            auto r = std::make_shared<FrontendRequest>();
            r->prompt_ids = {1, kByteBase + 'n', kByteBase + '0'};
            r->max_tokens = 15;  // prefill(1) + 4 MTP(1) + 8 bypass plain(1) + 1 probe MTP(1) + ...
            r->sp.temperature = 0.0f;
            r->t_enqueued = std::chrono::steady_clock::now();
            std::string err;
            int st = 0;
            assert(neng.submit_request(r, err, st) && st == 200);
            std::string rsn;
            assert(wait_req_finished(r, std::chrono::milliseconds(5000), &rsn) && rsn == "length");
            // Exactly 4 initial MTP steps + 1 probe step on step 13 (8 plain bypass steps in between)!
            assert(nb.spec_calls.load() == 5u);
            assert(nb.decode_batch_calls.load() >= 13u);
            neng.begin_drain();
            neng.shutdown();
        }
        std::printf("[PASS] (20) M5-Serve P2 SpecBatchHysteresis bypass_remaining/high_batch has_last_h "
                    "self-healing + non-dropping 8-step probe preservation\n");
    }

    svr.stop();
    http_thr.join();
    std::remove(tok_path.c_str());
    std::printf("[PASS] ALL test_serving_engine checks succeeded.\n");
    return 0;
}
