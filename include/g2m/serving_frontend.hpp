#pragma once

// Model-agnostic Layer-2 HTTP/OpenAI serving frontend contract.
// ZERO dependencies on any model-specific engine (DSV4.1, Engram, Mistral5, etc.).
// Keeps httplib.h forward-declared so consumers pay zero HTTP compile tax unless registering routes.

#include "g2m/circuit_breaker.hpp"
#include "g2m/flight_recorder.hpp"
#include "g2m/guided_decoding.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/models_metadata.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/serving_control_laws.hpp"
#include "g2m/tokenizer.hpp"
#include "g2m/vision_client.hpp"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace httplib {
class Server;
}  // namespace httplib

namespace g2m {

#ifndef G2M_OJSON_DEFINED
#define G2M_OJSON_DEFINED
using ojson = nlohmann::ordered_json;
#endif

inline constexpr int kFrontendMaxRanks = 8;
inline constexpr int kFrontendMaxSlotsPerRank = 64;
inline constexpr int kFrontendDefaultSlotsPerRank = 8;
inline constexpr uint32_t kFrontendMaxRpcTokens = 1048576;
inline constexpr int kFrontendMaxRpcVlSpans = 64;
inline constexpr size_t kFrontendMaxGuidedSpecBytes = 524288;

struct RpcVlSpan {
    int32_t start_pos = 0;
    int32_t n_tokens = 0;
    uint64_t n_bytes = 0;
    uint8_t sha256[32]{};
    char shm_path[128]{};
};

struct SamplingParams {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    uint64_t seed = 0;
    uint8_t want_logprobs = 0;

    bool has_penalties() const {
        return std::fabs(repetition_penalty - 1.0f) > 1e-5f ||
               std::fabs(presence_penalty) > 1e-5f ||
               std::fabs(frequency_penalty) > 1e-5f;
    }
    bool need_cpu_logits() const { return temperature > 1e-4f || has_penalties() || want_logprobs != 0; }
};

// Model-agnostic host lookup-table cache tuning (populated by the --*-pack / residency / io flags).
struct HostTableCliArgs {
    std::string pack_path;
    std::string residency = "auto";
    int residency_reserve_gb = 32;
    double min_residency = 0.95;
    double cache_gb = 0.0;
    bool cache_share = true;
    std::string io_engine = "auto";
    std::string direct_io = "auto";
    int io_qd = 0;
};

struct ServerArgs {
    std::string arch = "auto";  // --arch auto|dsv41|mistral5
    std::vector<int> modules = {0, 1, 2, 3, 4, 5, 6, 7};
    std::string weight_dir = "/dev/shm/g2m/dsv41_ep8";
    std::string ckpt_dir;
    std::string engram_meta = "/dev/shm/g2m/engram_meta.bin";
    std::string mme_desc_dir = "./mme_descs";
    std::string scal_cfg;
    std::string tpc_obj_dir;
    std::string dfly2_dir;
    int dfly2_topk = 3;
    std::string host = "0.0.0.0";
    std::string served_name = "DeepSeek-V4.1-Flash";
    std::string api_key;
    int port = 8080;
    int max_seq_len = 32768;
    int max_prefill = 256;
    int max_slots = kFrontendDefaultSlotsPerRank;
    int max_queue = 64;
    bool max_queue_set = false;
    int default_max_tokens = 32768;
    int keepalive_sec = 10;
    int coalesce_ms = 2;
    bool coalesce_ms_set = false;
    std::string profile;
    bool dspark = true;
    std::string flight_recorder_path;
    bool circuit_breaker = false;
    int cb_max_cycles = 3;
    int cb_min_span = 32;
    int cb_max_nudges = 0;
    std::string cb_snapshot_path;
    std::string kv_trace_path;
    int host_kv_hbm_rows = 0;
    std::string host_kv_hbm_rows_raw;
    int kv_paged = -1;
    bool fb128_force_f2 = false;
    std::string prefix_shm_name;
    std::vector<std::string> prefix_peer_shms;
    bool prefix_peer_auto = true;
    bool hcl_fp32 = false;
    std::string comm_backend = "hcl";  // --comm-backend hcl|native
    std::string c1_tree_mode = "auto";
    std::string vision_endpoint;
    std::string vision_fallback_endpoint;
    std::string bias_vl_path;
    int ep8_dyn_replicas = -1;
    int vision_timeout_ms = 180000;
    int max_decompress_mb = 64;
    int chunk_active_slice_toks = 0;
    int prefill_bypass_max_delta = 512;  // --prefill-bypass-max-delta N (0 = disable active_prefill HoL bypass)
    int prefill_aging_sec = 15;          // --prefill-aging-sec N (SRPT starvation-prevention wall-clock bound)
    int prefill_bypass_quota = 4;        // --prefill-bypass-quota N (max short bypasses per active_prefill slice)
    int64_t prefix_cache_mb = -1;
    std::string prefix_disk_dir;
    int64_t prefix_disk_max_mb = 16384;
    bool prefix_disk_async = true;
    int prefix_disk_io_threads = 4;
    std::string prefix_disk_fp_salt;
    bool prefix_async_snapshot = true;        // --prefix-async-snapshot 0|1 (default 1)
    std::string prefix_think_snapshot = "auto";  // --prefix-think-snapshot auto|always|off (default auto)
    bool prefix_post_decode_snapshot = true;  // --prefix-post-decode-snapshot 0|1 (default 1)
    int prompt_lookup = 1;
    bool guided_decoding = true;
    std::string smart_dyn_k_mode = "auto";
    int shutdown_timeout_sec = 30;
    std::string roce_sysfs_dir = "/sys/class/infiniband";
    int tp_size = 0;               // --tp-size 0|1|2|4 (0 = auto)
    int pf_hilo_mask = 15;         // --pf-hilo-mask 0..63 (prefill selective HiLo bitmask; default 15 = wo_b+sh 1-pass)
    bool pf_w2_1pass = false;      // --pf-w2-1pass 0|1 (prefill MoE W2 1-pass FP8; default 0 = HiLo)
    int pf_attn_fp8 = 2;           // --pf-attn-fp8 0|1|2 (V1-1 prefill attention FP8_143 MME, default=2 QK+PV W=32)
    HostTableCliArgs table_cache{};
};

// Model-agnostic chat & multimodal encoding contract implemented by each model codec.
struct FrontendVlMediaItem {
    enum class Kind : uint8_t { Image = 0, Video = 1 };
    Kind kind = Kind::Image;
    std::string url;
    int max_n_token = 0;
    int max_frames = 16;
    int target_total_tokens = 0;
};

struct FrontendVlEncodedChat {
    std::vector<std::string> text_parts;
    std::vector<FrontendVlMediaItem> media_items;
    std::string error;
};

struct ParsedChatToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ParsedChatCompletion {
    std::string reasoning_content;
    std::string content;
    std::vector<ParsedChatToolCall> tool_calls;
    bool calls_closed = false;
};

struct ChatStreamCallbacks {
    std::function<bool(const std::string&)> on_reasoning;
    std::function<bool(const std::string&)> on_content;
    std::function<bool(size_t, const std::string&, const std::string&)> on_tool_call_start;
    std::function<bool(size_t, const std::string&)> on_tool_call_args;
};

class ChatStreamParser {
public:
    virtual ~ChatStreamParser() = default;
    virtual void push(std::string_view chunk) = 0;
    virtual void finish() = 0;
    virtual bool alive() const noexcept = 0;
    virtual bool calls_closed() const noexcept = 0;
    virtual bool saw_tool_calls() const noexcept = 0;
};

class ChatCodec {
public:
    virtual ~ChatCodec() = default;

    virtual std::string format_chat(const ojson& messages, const ojson* tools, const ojson* response_format,
                                    const Tokenizer& tok, bool enable_thinking, int reasoning_effort,
                                    const std::string& tool_choice_mode, const std::string& forced_tool_name,
                                    bool parallel_tool_calls) const = 0;

    virtual FrontendVlEncodedChat format_chat_vl(const ojson& messages, const ojson* tools,
                                                 const ojson* response_format, const Tokenizer& tok,
                                                 bool enable_thinking, int reasoning_effort,
                                                 const std::string& tool_choice_mode,
                                                 const std::string& forced_tool_name,
                                                 bool parallel_tool_calls) const = 0;

    virtual bool messages_have_tool_history(const ojson& messages) const = 0;
    virtual bool has_calls_close_marker(std::string_view text) const = 0;
    virtual bool supports_dsml_guided_tools() const noexcept { return false; }
    virtual int32_t image_token_id() const noexcept = 0;
    virtual uint64_t vision_hidden_dim() const noexcept { return 5120u; }
    virtual std::string_view think_end_marker() const noexcept = 0;
    virtual int32_t think_end_token_id() const noexcept = 0;
    // Returns true if a tokenizer-marked special/control token carries structural chat semantics
    // (e.g. tool-call / thinking delimiters) and must be retained when detokenizing assistant output.
    virtual bool keep_special_token(int32_t /*token_id*/, bool /*parse_tools*/,
                                    bool /*enable_thinking*/) const noexcept {
        return false;
    }

    virtual ParsedChatCompletion parse_completion(std::string_view text, bool enable_thinking, bool parse_tools,
                                                    uint64_t req_id, size_t max_tool_calls) const = 0;

    virtual std::unique_ptr<ChatStreamParser> make_stream_parser(bool enable_thinking, bool parse_tools,
                                                                 uint64_t req_id, ChatStreamCallbacks cb,
                                                                 size_t max_tool_calls) const = 0;
};

// Per-request prompt-cache source classification surfaced in [req #...] logs and
// usage.prompt_cache_timing telemetry.
enum class PromptCacheSource : uint8_t {
    None = 0,
    Parked = 1,
    Radix = 2,
};

inline const char* prompt_cache_source_str(uint8_t src) noexcept {
    switch (static_cast<PromptCacheSource>(src)) {
        case PromptCacheSource::Parked: return "parked";
        case PromptCacheSource::Radix: return "radix";
        default: return "none";
    }
}

inline uint64_t compute_post_restore_gap_us(uint64_t ttft_us,
                                            uint64_t queue_wait_us,
                                            uint64_t restore_us,
                                            uint64_t stage_upload_us,
                                            uint64_t tail_prefill_us) noexcept {
    auto sat_add = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (a > UINT64_MAX - b) ? UINT64_MAX : (a + b);
    };
    const uint64_t clamped_qw = (queue_wait_us > ttft_us) ? ttft_us : queue_wait_us;
    const uint64_t accounted =
        sat_add(sat_add(sat_add(clamped_qw, restore_us), stage_upload_us), tail_prefill_us);
    return (ttft_us > accounted) ? (ttft_us - accounted) : 0ull;
}

struct FrontendRequest {
    uint64_t id = 0;
    std::vector<int32_t> prompt_ids;
    std::vector<VlPrefixSpan> vl_prefix_spans;
    std::vector<ParkedVlSpan> vl_parked_spans;
    std::vector<RpcVlSpan> vl_rpc_spans;
    std::shared_ptr<VisionSidecarClient> vl_client;
    std::vector<std::pair<std::string, std::string>> vl_shm_leases;
    std::atomic<bool> vl_shm_released{false};
    int max_tokens = 256;
    SamplingParams sp{};
    bool ignore_eos = false;
    bool enable_thinking = false;
    bool parse_tools = false;
    bool parallel_tool_calls = true;
    bool include_stream_usage = false;
    int req_prompt_logprobs = -1;
    int req_logprobs = 0;
    bool return_tokens_as_token_ids = false;
    std::vector<std::string> stop_seqs;
    uint64_t rng_state = 1;
    std::string guided_wire_spec;
    bool guided_need_tok0 = false;
    std::chrono::steady_clock::time_point t_enqueued;
    std::chrono::steady_clock::time_point t_first_tok;
    std::chrono::steady_clock::time_point t_last_tok;
    bool has_last_tok = false;
    std::atomic<bool> has_first_tok{false};

    // Producer-consumer token delivery (backend -> HTTP handler thread)
    std::mutex mu;
    std::condition_variable cv;
    std::deque<int32_t> out_q;
    std::deque<float> out_lp_q;
    std::vector<PromptTokenLogprob> prompt_lps;
    bool finished = false;
    std::string finish_reason = "length";
    std::atomic<bool> cancelled{false};
    std::atomic<bool> stop_keep_cache{false};
    std::atomic<int> cached_prompt_tokens{0};
    std::atomic<uint64_t> ttft_us{0};
    std::atomic<uint64_t> queue_wait_us{0};
    std::atomic<bool> queue_wait_recorded{false};
    std::atomic<uint64_t> restore_us{0};
    std::atomic<uint64_t> stage_upload_us{0};
    std::atomic<uint64_t> tail_prefill_us{0};
    std::atomic<uint64_t> post_restore_gap_us{0};
    std::atomic<uint8_t> cache_source{0};
    std::atomic<bool> prefill_stage_used{false};

    void record_queue_wait_at(std::chrono::steady_clock::time_point now_tp) noexcept {
        bool expected = false;
        if (!queue_wait_recorded.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return;
        const auto d_us = std::chrono::duration_cast<std::chrono::microseconds>(now_tp - t_enqueued).count();
        queue_wait_us.store(d_us > 0 ? uint64_t(d_us) : 0ull, std::memory_order_relaxed);
    }

    void finalize_first_token_timing(std::chrono::steady_clock::time_point now_tp) noexcept {
        t_first_tok = now_tp;
        const auto ttft_signed =
            std::chrono::duration_cast<std::chrono::microseconds>(now_tp - t_enqueued).count();
        const uint64_t ttft_u = (ttft_signed > 0) ? uint64_t(ttft_signed) : 0ull;
        ttft_us.store(ttft_u, std::memory_order_relaxed);
        const uint64_t gap_u = compute_post_restore_gap_us(
            ttft_u,
            queue_wait_us.load(std::memory_order_relaxed),
            restore_us.load(std::memory_order_relaxed),
            stage_upload_us.load(std::memory_order_relaxed),
            tail_prefill_us.load(std::memory_order_relaxed));
        post_restore_gap_us.store(gap_u, std::memory_order_relaxed);
        has_first_tok.store(true, std::memory_order_release);
    }

    virtual ~FrontendRequest() { release_vl_shm(); }

    void release_vl_shm() noexcept {
        if (vl_shm_leases.empty() || !vl_client) return;
        bool expect = false;
        if (!vl_shm_released.compare_exchange_strong(expect, true, std::memory_order_acq_rel)) return;
        try {
            std::unordered_map<std::string, std::vector<std::string>> by_ep;
            for (const auto& kv : vl_shm_leases) by_ep[kv.first].push_back(kv.second);
            for (const auto& kv : by_ep) vl_client->release_spans(kv.first, kv.second);
        } catch (...) {
        }
        vl_shm_leases.clear();
        for (auto& rs : vl_rpc_spans) rs.shm_path[0] = '\0';
    }

    uint64_t next_seed() {
        rng_state = rng_state * 6364136223846793005ull + 1442695040888963407ull;
        return rng_state;
    }

    void push_tokens_batch(const int32_t* toks, const float* lps, int n, bool done, const char* reason = nullptr) {
        {
            std::lock_guard lk(mu);
            for (int i = 0; i < n; ++i) {
                if (toks[i] >= 0) {
                    out_q.push_back(toks[i]);
                    out_lp_q.push_back(lps ? lps[i] : 0.0f);
                }
            }
            if (done) {
                finished = true;
                if (reason) finish_reason = reason;
            }
        }
        cv.notify_one();
    }

    void push_token(int32_t tok, bool done, const char* reason = nullptr, float lp = 0.0f) {
        const int n = (tok >= 0) ? 1 : 0;
        push_tokens_batch(&tok, &lp, n, done, reason);
    }
};

struct FrontendConfig {
    std::string served_name;
    std::string api_key;
    std::string ckpt_dir;
    int max_seq_len = 32768;
    int gen_seq_cap = 32768;
    int seq_guard_cfg = 8;
    int max_conc = 8;
    int max_queue = 64;
    int default_max_tokens = 32768;
    int keepalive_sec = 10;
    float default_temperature = 1.0f;
    float default_top_p = 1.0f;
    bool log_requests = true;
    int max_decompress_mb = 64;
    bool guided_decoding_enabled = false;
};

struct FrontendCounters {
    std::atomic<int> active_gauge{0};
    std::atomic<int> pending_gauge{0};
    std::atomic<uint64_t> req_counter{0};
    std::atomic<uint64_t> req_done_stop{0};
    std::atomic<uint64_t> req_done_tool_calls{0};
    std::atomic<uint64_t> req_done_length{0};
    std::atomic<uint64_t> req_done_abort{0};
    std::atomic<uint64_t> req_rejected_429{0};
    std::atomic<uint64_t> ttft_us_sum{0};
    std::atomic<uint64_t> ttft_count{0};
    std::atomic<uint64_t> wall_us_sum{0};
    std::atomic<uint64_t> wall_count{0};
};

class ServingBackend {
public:
    virtual ~ServingBackend() = default;

    virtual const Tokenizer& tokenizer() const = 0;
    virtual const ChatCodec& chat_codec() const = 0;
    virtual const FrontendConfig& config() const = 0;
    virtual std::shared_ptr<VisionSidecarClient> vision_client() const = 0;
    virtual FlightRecorder* flight_recorder() = 0;
    virtual FrontendCounters& counters() = 0;
    virtual const GuidedVocabIndex* guided_vocab() const = 0;
    virtual bool is_draining() const = 0;
    virtual bool supports_prompt_logprobs() const = 0;
    virtual bool is_prompt_logprobs_over_cap(size_t n_tokens) const { (void)n_tokens; return false; }

    // Advertised /v1/models capability card. Derived from the generic frontend contract;
    // model-specific backends override this to report richer metadata.
    virtual ModelsMetadata models_metadata() const {
        const FrontendConfig& cfg = config();
        const std::shared_ptr<VisionSidecarClient> vc = vision_client();
        ModelsMetadata m;
        m.served_name = cfg.served_name;
        m.ckpt_dir = cfg.ckpt_dir;
        m.max_seq_len = cfg.max_seq_len;
        m.default_max_tokens = cfg.default_max_tokens;
        m.supports_vision = (vc != nullptr) && vc->enabled();
        m.supports_video = false;
        m.supports_reasoning = chat_codec().think_end_token_id() >= 0;
        m.thinking_levels.clear();
        m.supports_prompt_caching = false;
        m.supports_function_calling = true;
        m.supports_prompt_logprobs = supports_prompt_logprobs();
        m.spec_decoding = false;
        m.default_temperature = cfg.default_temperature;
        m.default_top_p = cfg.default_top_p;
        return m;
    }

    virtual bool validate_guided_spec(const std::string& wire_spec, std::string& err_msg) {
        (void)wire_spec;
        (void)err_msg;
        return true;
    }

    virtual std::shared_ptr<FrontendRequest> create_request() const {
        return std::make_shared<FrontendRequest>();
    }
    virtual bool submit_request(std::shared_ptr<FrontendRequest> req, std::string& err_msg, int& http_status) = 0;
    virtual void populate_health(ojson& j) const = 0;
    virtual void append_prometheus_metrics(std::string& out) const = 0;
};

// Model-agnostic CLI & HTTP utility functions implemented in g2m_server_cli.cpp / g2m_server_routes.cpp
int server_env_int(const char* name, int def);
int64_t server_env_int64(const char* name, int64_t def);
std::string server_env_str(const char* name, const char* def = "");
double server_env_double(const char* name, double def);

std::vector<int> parse_modules(const std::string& s);
bool parse_server_args(int argc, char** argv, ServerArgs& args, int& exit_code);
void append_json_escaped_ascii(std::string& dst, std::string_view s);
int round_bucket(int max_slot_plus_1, int slots_per_rank);

void register_frontend_routes(httplib::Server& svr, ServingBackend& backend);

}  // namespace g2m
