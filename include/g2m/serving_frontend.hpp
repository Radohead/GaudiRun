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
#include "g2m/vision_meta_cache.hpp"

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
    float min_p = 0.0f;
    int32_t top_k = 0;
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
    int kv_pool_max_frames = 0;
    bool fb128_force_f2 = false;
    std::string prefix_shm_name;
    std::vector<std::string> prefix_peer_shms;
    bool prefix_peer_auto = true;
    bool hcl_fp32 = false;
    int comm_rs_fp32 = -1;  // --comm-rs-fp32 0|1 (default -1 = inherit hcl_fp32, effective 0)
    int pf_tbo = 0;         // --pf-tbo 0|1 (default 0; opt-in 8c Fence 59 2x1024 half-layer TBO)
    std::string comm_backend = "auto";  // --comm-backend auto|native|native-arc|native-host|hcl (auto: dsv41 native for 4c/8c; mistral5 native for TP4 only)
    std::string c1_tree_mode = "auto";
    std::string vision_endpoint;
    std::string vision_fallback_endpoint;
    std::string vision_hpu_mode = "auto";  // --vision-hpu-mode auto|resident|stream
    int vision_meta_cache_mb = 16;         // --vision-meta-cache-mb N (0 = off)
    std::string video_decoder = "auto";    // --video-decoder auto|libav|pyav
    std::string bias_vl_path;
    int ep8_dyn_replicas = -1;
    bool eplb_trickle = false;
    int vision_timeout_ms = 180000;
    int max_decompress_mb = 64;
    int chunk_active_slice_toks = 0;
    int prefill_bypass_max_delta = 512;  // --prefill-bypass-max-delta N (0 = disable active_prefill HoL bypass)
    int prefill_aging_sec = 15;          // --prefill-aging-sec N (SRPT starvation-prevention wall-clock bound)
    int prefill_bypass_quota = 4;        // --prefill-bypass-quota N (max short bypasses per active_prefill slice)
    int hybrid_batch = -1;               // --hybrid-batch auto|0|1 (-1=auto [8c DP8 interactive: 1, throughput/4c/DP2: 0], 0=off, 1=on)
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
    int sram_code_pool_kb = 0;  // --sram-code-pool-kb 0..2560 (Feature 1 SRAM TPC code pool)
    int tp_size = 0;               // --tp-size 0|1|2|4 (0 = auto)
    int pf_hilo_mask = 15;         // --pf-hilo-mask 0..63 (prefill selective HiLo bitmask; default 15, auto-promoted to 63 on 8c DP8xEP8)
    bool pf_hilo_mask_set = false;
    bool pf_w2_1pass = false;      // --pf-w2-1pass 0|1 (prefill MoE W2 1-pass FP8; default 0 = HiLo)
    int pf_attn_fp8 = 2;           // --pf-attn-fp8 0|1|2 (V1-1 prefill attention FP8_143 MME, default=2 QK+PV W=32)
    bool route3b = false;       // --route3b 0|1 (W7.5 Route 3B F32 bmax128 + L20 tau_2047 pruning)
    bool route3b_l20_only = true;  // --route3b-l20-only 0|1 (Wave 1.5: skip bmax128 tail writes on L2/L8/L14)
    bool route1c = false;       // --route1c 0|1 (W7.5 Route 1C persistent FP8_143 + F32 k_scale, 132 B/row)
    bool pf_idx_fp8 = false;    // --pf-idx-fp8 0|1 (W7.5-PF FP8_152 Dual-SQZ prefill indexer)
    bool pf_att_sp_dedup = true;   // --pf-att-sp-dedup 0|1 (Wave 1.5 R1-1: eliminate 4c pf_att_sp 7x host sync drain)
    bool dsv41_mme_merge = true;   // --dsv41-mme-merge 0|1 (Wave 1.5 R1-2: DirectPlan set_mme_merge on safe static DSV4.1 plans)
    bool dyn_ovf_batch = true;     // --dyn-ovf-batch 0|1 (Wave 1.5 R1-3: W2HiLo dyn_m_cap=256 + batched overflow + LPT A/B)
    bool mme_splitk = false;       // --mme-splitk 0|1 (Wave 1.5 R1-3 opt-in: deterministic 2-slot FP32 fused Split-K; default 0 per 4c E2E & B6/B12 gate)
    bool moe_w2_wht64 = false;     // --moe-w2-wht64 0|1 (Wave 2A R1-4: WHT-64 1-Pass FP8_143 MoE W2; auto-promoted on 8c DP8xEP8)
    bool moe_w2_wht64_set = false;
    bool moe_w2_wht32 = false;     // --moe-w2-wht32 0|1 (Wave 3A: WHT-32 rot=2 1-Pass FP8_143 MoE W2 for TP8 F_loc=288)
    std::string moe_w2_wht64_scope = "hbm";  // --moe-w2-wht64-scope hbm|all40
    bool moe_w2_wht64_scope_set = false;
    std::string moe_w2_wht64_hilo_keep;      // --moe-w2-wht64-hilo-keep csv|hex
    bool moe_w2_wht64_hilo_keep_set = false;
    bool pf_idx_zero_survivor = true;        // --pf-idx-zero-survivor 0|1 (Wave 2A R1-6)
    std::string dense_hilo_layers;           // --dense-hilo-layers spec (Wave 2A R1-5)
    std::string sq_calib_path;               // --sq-calib path (Wave 2A R1-5)
    bool epilogue_f8_fuse = false;           // --epilogue-f8-fuse 0|1 (Wave 2A R1-5)
    bool rdec_surplus = true;                // --rdec-surplus 0|1 (Wave 4A 120K R_dec/stream_mir surplus cure)
    bool c1_attn_short_4k = true;            // --c1-attn-short-4k 0|1 (Wave 4A Blade 2A-4K fused linear short-ctx Attn)
    bool engram_l1_prelaunch = true;         // --engram-l1-prelaunch 0|1 (Wave 4A Blade 3c Draft->Verify Engram L1 pre-launch)
    bool draft_tp_moe = false;               // --draft-tp-moe 0|1 (Wave 4A Blade 3d 3L Draft TP-MME MTP MoE)
    bool dp_length_aware = false; // --dp-length-aware 0|1 (E7a length-aware DP rank placement, default 0)
    int moe_fp8_143 = -1;          // --moe-fp8-143 auto|0|1 (-1=auto, 0=FP8_152 on Track B, 1=FP8_143+w2_hilo)
    bool lmhead_bounded_cert = false; // --lmhead-bounded-cert 0|1 (default 0; global Cauchy-Schwarz triggers ~100% BF16 fallback)
    int m5_draft_vocab_limit = 0;  // --m5-draft-vocab-limit N (0 = full vocab; MTP draft FP8 lm_head prefix truncation)
    std::string server_role = "prod"; // --server-role prod|bench|staging (W4.5 monitor isolation; 0 new G2M_* env vars)
    HostTableCliArgs table_cache{};
};

// Pure P0 routing helpers: explicit, side-effect-free, and truth-table testable.
// Gate #1 model selector for the single `--comm-backend` auto/explicit SSOT below.
enum class CommAutoModel : uint8_t { Dsv41 = 0, Mistral5 = 1 };

// Single SSOT for `--comm-backend` auto/explicit resolution (Gate #1).
// Preserves `--comm-backend hcl` as an unconditional rollback escape hatch.
// Unknown / empty / uppercase strings fail closed to HCL.
// Kept dependency-free in serving_frontend.hpp so pure-CPU L0 targets can include it without
// SynapseAI `<hccl.h>`/`<synapse_api.h>`; the explicit-native token set is kept in sync with
// `is_explicit_native_comm_backend()` in include/g2m/ep_comm.hpp (guard #6 enforces parity).
//   - world_size <= 1 -> false (single-card never uses multi-card Native RDMA)
//   - "native" / "native-arc" / "native-host" -> native for world_size > 1 (explicit opt-in)
//   - "hcl"           -> hcl on any world_size (explicit opt-out / rollback escape hatch)
//   - "auto"          -> Dsv41: native iff world_size == 4 || world_size == 8
//                        Mistral5: native iff world_size == 4 && tp_size == 4 (TP4 only)
//   - invalid         -> fail-closed hcl
inline bool resolve_comm_backend_is_native(std::string_view comm_backend,
                                           int world_size,
                                           CommAutoModel model = CommAutoModel::Dsv41,
                                           int tp_size = 0) noexcept {
    if (world_size <= 1) return false;
    if (comm_backend == "native" || comm_backend == "native-arc" ||
        comm_backend == "native-host") return true;
    if (comm_backend == "hcl") return false;
    if (comm_backend == "auto") {
        if (model == CommAutoModel::Dsv41) {
            return (world_size == 4 || world_size == 8);
        }
        if (model == CommAutoModel::Mistral5) {
            // Gate #1 enables auto->native for Mistral 5 TP4 only (keeps DP4/DP2/TP2 on HCL unless explicit).
            return (world_size == 4 && tp_size == 4);
        }
    }
    return false;
}

inline bool resolve_dsv41_comm_backend_is_native(std::string_view comm_backend,
                                                 int world_size) noexcept {
    // Delegates to the single Gate #1 `--comm-backend` SSOT above.
    return resolve_comm_backend_is_native(comm_backend, world_size, CommAutoModel::Dsv41);
}

inline bool resolve_hybrid_batch_enabled(int hybrid_batch_arg, bool single_dp, bool is_dp2_tp4,
                                         bool throughput_profile, bool use_dspark,
                                         bool supports_hybrid_step) noexcept {
    if (!use_dspark || !supports_hybrid_step) return false;
    if (hybrid_batch_arg > 0) return true;
    if (hybrid_batch_arg == 0) return false;
    // auto (-1): ON only for 8c DP8 interactive profile; throughput defaults OFF to protect W4.9 throughput.
    return !single_dp && !is_dp2_tp4 && !throughput_profile;
}

// Model-agnostic chat & multimodal encoding contract implemented by each model codec.
struct FrontendVlMediaItem {
    enum class Kind : uint8_t { Image = 0, Video = 1 };
    Kind kind = Kind::Image;
    std::string url;
    int max_n_token = 0;
    int max_frames = 16;
    int target_total_tokens = 0;
};

struct FrontendVlMsgAnchor {
    size_t part_idx = 0u;
    size_t byte_off = 0u;
};

struct FrontendVlEncodedChat {
    std::vector<std::string> text_parts;
    std::vector<FrontendVlMediaItem> media_items;
    // Optional exact per-input-message text boundaries in (text_parts[part_idx], byte_off)
    // populated by codecs (e.g. Dsv41ChatCodec) so CanonPrefixHash v2 binds each segment
    // to its true physical KV blocks rather than linear unit interpolation (P1-14).
    std::vector<FrontendVlMsgAnchor> msg_start_anchors;
    std::vector<FrontendVlMsgAnchor> msg_end_anchors;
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
    uint64_t tenant_key = 0x47324D5F4C4F4341ULL;  // W4.8 E6a-1: kDefaultLocalTenantKey unless auth/X-G2M-Tenant/user set
    std::vector<int32_t> prompt_ids;
    // Canonical utf8_canon_sha256_b256_v2 bindings (key -> covering 256-tok block idx) for /v1/radix_digest v2.
    std::shared_ptr<const std::vector<CanonKeyEntry>> canon_prefix_bindings;
    // Immutable original prompt token count captured before submission so HTTP usage/metrics
    // never race with or get inflated by Option-A OOM recompute appending emitted_tokens.
    int32_t orig_prompt_tokens = 0;
    std::vector<VlPrefixSpan> vl_prefix_spans;
    std::vector<ParkedVlSpan> vl_parked_spans;
    std::vector<RpcVlSpan> vl_rpc_spans;
    struct DeferredVlItem {
        uint8_t media_kind = 0;  // 0 = image
        int32_t start_pos = 0;
        int32_t n_tokens = 0;
        int32_t max_n_token = 1024;
        std::array<uint8_t, 32> raw_sha256{};
        std::array<uint8_t, 32> span_sha256{};
        std::vector<uint8_t> raw_bytes;
        bool materialized = false;
        std::string used_endpoint;
        std::string shm_path;
    };
    std::vector<DeferredVlItem> vl_deferred_items;
    size_t vl_deferred_raw_bytes = 0;
    std::shared_ptr<VisionSidecarClient> vl_client;
    std::vector<std::pair<std::string, std::string>> vl_shm_leases;
    std::atomic<bool> vl_shm_released{false};
    int vl_materialize_retries = 0;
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
    std::atomic<int> error_http_status{0};
    std::string error_message;  // guarded by `mu` alongside finish_reason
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
    // W4.5/W4.9: Decode-interval concurrency, prefill-preemption & DP wave observability (+0 B HBM)
    std::atomic<uint64_t> dec_steps_seen{0};
    std::atomic<uint64_t> dec_act_sum{0};
    std::atomic<uint64_t> pf_stolen_us{0};
    std::atomic<int> assigned_dp_rank{-1};
    std::atomic<uint8_t> used_dp_wave{0};

    void record_decode_step_concurrency(int active_decode_slots) noexcept {
        if (active_decode_slots <= 0) return;
        dec_steps_seen.fetch_add(1, std::memory_order_relaxed);
        dec_act_sum.fetch_add(uint64_t(active_decode_slots), std::memory_order_relaxed);
    }

    void record_prefill_stolen_us(uint64_t us) noexcept {
        if (us == 0) return;
        pf_stolen_us.fetch_add(us, std::memory_order_relaxed);
    }

    double avg_active_decode_slots() const noexcept {
        const uint64_t steps = dec_steps_seen.load(std::memory_order_relaxed);
        if (steps == 0) return 0.0;
        return double(dec_act_sum.load(std::memory_order_relaxed)) / double(steps);
    }

    double prefill_stolen_ms() const noexcept {
        return double(pf_stolen_us.load(std::memory_order_relaxed)) / 1000.0;
    }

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

    virtual ~FrontendRequest() { release_vl_shm(); release_vl_deferred_raw(); }

    void release_vl_deferred_raw() noexcept {
        if (vl_deferred_raw_bytes > 0 && vl_client) {
            vl_client->deferred_raw_budget().release(vl_deferred_raw_bytes);
        }
        vl_deferred_raw_bytes = 0;
        for (auto& d : vl_deferred_items) {
            std::vector<uint8_t>().swap(d.raw_bytes);
        }
    }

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

    // Propagates an engine-level hard error (e.g. HTTP 503 KV cache exhaustion) to the HTTP
    // handler instead of silently completing the request with finish_reason="abort".
    void push_error(int http_status, std::string msg, const char* reason = "abort") {
        error_http_status.store(http_status, std::memory_order_release);
        {
            std::lock_guard lk(mu);
            error_message = std::move(msg);
            finished = true;
            if (reason) finish_reason = reason;
        }
        cv.notify_one();
    }
};

// Single pure-function SSOT checking whether a request carries any eager, cached-prefix, or deferred VL spans.
[[nodiscard]] inline bool req_has_vl(const FrontendRequest& req) noexcept {
    return !req.vl_rpc_spans.empty() || !req.vl_prefix_spans.empty() || !req.vl_deferred_items.empty();
}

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
    float default_temperature = 0.0f;
    float default_top_p = 1.0f;
    bool log_requests = true;
    int max_decompress_mb = 64;
    bool guided_decoding_enabled = false;
    std::string server_role = "prod";
    int listen_port = 8080;
};

inline bool is_valid_server_role(std::string_view role) noexcept {
    return role == "prod" || role == "bench" || role == "staging";
}

// Constant-time string comparison (volatile accumulator, no early exit, length mismatch folded).
inline bool constant_time_equals(std::string_view a, std::string_view b) noexcept {
    volatile unsigned char diff = static_cast<unsigned char>((a.size() != b.size()) ? 1u : 0u);
    const size_t max_len = (a.size() > b.size()) ? a.size() : b.size();
    for (size_t i = 0; i < max_len; ++i) {
        const unsigned char ca = (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char cb = (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0u;
        diff = static_cast<unsigned char>(diff | static_cast<unsigned char>(ca ^ cb));
    }
    return diff == 0u;
}

// Sanitize caller-supplied X-Request-Id: strip CR/LF and ASCII control chars, cap at 128 chars.
inline std::string sanitize_request_id(std::string_view raw) {
    std::string out;
    out.reserve(raw.size() < 128u ? raw.size() : 128u);
    for (unsigned char c : raw) {
        if (c < 0x20u || c == 0x7fu) continue;
        out.push_back(static_cast<char>(c));
        if (out.size() >= 128u) break;
    }
    return out;
}

// SmartDynK physically shrinks K across all topologies; legacy tok_active-only MTPVarlen is retired whenever enabled.
constexpr bool smart_dyn_k_supersedes_legacy_varlen(bool /*tp4*/, bool smart_dyn_k_enabled) noexcept {
    return smart_dyn_k_enabled;
}

inline constexpr int64_t kDefaultStallThresholdNs = 180LL * 1000000000LL;

struct ReadinessStatus {
    bool ready = true;
    const char* reason = "ok";
    double stall_sec = 0.0;
    uint64_t step_progress_counter = 0;
};

struct FrontendCounters {
    std::atomic<int> active_gauge{0};
    std::atomic<int> pending_gauge{0};
    std::atomic<int> pre_enqueue_inflight{0};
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
    std::atomic<uint64_t> step_progress_counter{0};
    std::atomic<int64_t> last_step_progress_ns{0};
    std::atomic<int64_t> active_work_since_ns{0};

    void record_step_progress(int64_t now_ns) noexcept {
        last_step_progress_ns.store(now_ns, std::memory_order_release);
        step_progress_counter.fetch_add(1, std::memory_order_release);
    }

    void note_work_active(int64_t now_ns) noexcept {
        int64_t expected = 0;
        if (active_work_since_ns.load(std::memory_order_acquire) == 0) {
            active_work_since_ns.compare_exchange_strong(
                expected, now_ns, std::memory_order_acq_rel, std::memory_order_acquire);
        }
    }

    void clear_active_work_if_idle() noexcept {
        active_work_since_ns.store(0, std::memory_order_release);
    }
};

inline ReadinessStatus evaluate_readiness(bool draining,
                                          bool has_active_work,
                                          const FrontendCounters& c,
                                          int64_t now_ns,
                                          int64_t stall_threshold_ns = kDefaultStallThresholdNs) noexcept {
    ReadinessStatus st{};
    st.step_progress_counter = c.step_progress_counter.load(std::memory_order_acquire);
    if (draining) {
        st.ready = false;
        st.reason = "draining";
        return st;
    }
    if (!has_active_work) {
        st.ready = true;
        st.reason = "ok";
        return st;
    }
    const int64_t last_prog = c.last_step_progress_ns.load(std::memory_order_acquire);
    const int64_t active_since = c.active_work_since_ns.load(std::memory_order_acquire);
    const int64_t baseline = (last_prog > active_since) ? last_prog : active_since;
    if (baseline > 0 && now_ns > baseline) {
        const int64_t elapsed_ns = now_ns - baseline;
        st.stall_sec = double(elapsed_ns) / 1e9;
        if (stall_threshold_ns > 0 && elapsed_ns >= stall_threshold_ns) {
            st.ready = false;
            st.reason = "stalled";
            return st;
        }
    }
    st.ready = true;
    st.reason = "ok";
    return st;
}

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
    virtual int64_t steady_now_ns() const {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    virtual bool has_active_work() const {
        const auto& c = const_cast<ServingBackend*>(this)->counters();
        return c.active_gauge.load(std::memory_order_relaxed) > 0 ||
               c.pending_gauge.load(std::memory_order_relaxed) > 0;
    }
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
