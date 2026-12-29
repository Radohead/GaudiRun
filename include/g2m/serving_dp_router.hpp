// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic DP replica Unix socket IPC bridge & prefix-affinity DP router.
#pragma once

#include "g2m/guided_decoding.hpp"
#include "g2m/serving_engine.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/serving_slowpath_alerts.hpp"
#include "g2m/telemetry.hpp"
#include "g2m/vision_encoder.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace g2m {

struct DpTopologyPlan {
    std::string profile = "interactive";
    int dp_size = 1;
    int tp_size = 1;
    std::string label = "TP1";
};

struct alignas(64) DpReplicaStats {
    std::atomic<uint32_t> ready{0};
    std::atomic<uint32_t> error{0};
    std::atomic<int32_t> active_reqs{0};
    std::atomic<int32_t> pending_reqs{0};
    std::atomic<int32_t> prefilling_reqs{0};
    std::atomic<uint64_t> active_prefill_tokens_done{0};
    std::atomic<uint64_t> active_prefill_tokens_total{0};
    std::atomic<uint64_t> total_reqs{0};
    std::atomic<uint64_t> gen_tokens{0};
    std::atomic<uint64_t> decode_steps{0};
    std::atomic<uint32_t> spec_enabled{0};
    std::atomic<uint32_t> spec_depth{0};
    std::atomic<uint64_t> spec_steps{0};
    std::atomic<uint64_t> spec_drafted{0};
    std::atomic<uint64_t> spec_accepted{0};
    std::atomic<uint64_t> spec_emitted{0};
    std::atomic<uint64_t> hbm_weights_bytes{0};
    std::atomic<uint64_t> hbm_kv_bytes{0};
    std::atomic<uint64_t> hbm_free_bytes{0};
    std::atomic<uint64_t> kv_pages_used{0};
    std::atomic<uint64_t> kv_pages_total{0};
    std::atomic<uint64_t> code_pool_bytes{0};
    std::atomic<uint64_t> code_pool_cap_bytes{0};
    std::atomic<uint64_t> code_pool_evictions{0};
    std::atomic<uint32_t> prefix_cache_enabled{0};
    std::atomic<uint64_t> pc_used_bytes{0};
    std::atomic<uint64_t> pc_budget_bytes{0};
    std::atomic<uint64_t> pc_blocks{0};
    std::atomic<uint64_t> pc_ckpts{0};
    std::atomic<uint64_t> pc_hits{0};
    std::atomic<uint64_t> pc_misses{0};
    std::atomic<uint64_t> pc_cached_tokens{0};
    std::atomic<uint64_t> pc_disk_hits{0};
    std::atomic<uint64_t> pc_disk_writes{0};
    std::atomic<uint64_t> pc_disk_corrupt{0};
    std::atomic<uint64_t> vis_hpu_encodes{0};
    std::atomic<uint64_t> vis_cache_hits{0};
    std::atomic<uint64_t> vis_cache_misses{0};
    std::atomic<uint64_t> guided_steps_total{0};
    std::atomic<uint64_t> guided_fast_accepts_total{0};
    std::atomic<uint64_t> slot_release_errors{0};
    std::atomic<uint32_t> slowpath_degraded{0};
    std::atomic<uint32_t> slowpath_alert_mask{0};
    std::atomic<uint32_t> roce_degraded{0};
    std::atomic<uint64_t> roce_uncorrectable_delta{0};
    std::atomic<uint64_t> roce_link_toggles_delta{0};
};

struct DpSharedBoard {
    std::atomic<uint32_t> shutdown_req{0};
    DpReplicaStats replicas[8]{};
};

constexpr uint32_t kDpOpSubmit = 1u;
constexpr uint32_t kDpOpCancel = 2u;
constexpr uint32_t kDpOpDrain  = 3u;
constexpr uint32_t kDpOpToken  = 10u;

struct DpSubmitHdr {
    uint64_t req_id = 0;
    int32_t max_tokens = 0;
    int32_t req_prompt_logprobs = -1;
    int32_t req_logprobs = 0;
    uint32_t flags = 0;  // bit0=ignore_eos, bit1=enable_thinking, bit2=parse_tools, bit3=parallel_tools, bit4=want_logprobs, bit5=guided_need_tok0
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int32_t top_k = 0;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    uint64_t seed = 0;
    uint32_t n_prompt = 0;
    uint32_t n_vl_rpc = 0;
    uint32_t n_vl_prefix = 0;
    uint32_t n_stops = 0;
    uint32_t guided_spec_bytes = 0;
};

struct DpTokenHdr {
    uint64_t req_id = 0;
    int32_t tok = -1;
    float lp = 0.0f;
    int32_t cached_tokens = 0;
    uint32_t done = 0;
    uint32_t reason_code = 0;  // 0=stop, 1=length, 2=abort, 3=tool_calls
    uint32_t n_plp = 0;
    uint8_t cache_source = 0;
    uint8_t prefill_stage_used = 0;
    uint16_t error_http_status = 0;  // >= 400: propagate hard error (e.g. 503 KV exhausted) to router
    uint64_t queue_wait_us = 0;
    uint64_t restore_us = 0;
    uint64_t stage_upload_us = 0;
    uint64_t tail_prefill_us = 0;
    uint64_t post_restore_gap_us = 0;
    uint64_t dec_steps_seen = 0;
    uint64_t dec_act_sum = 0;
    uint64_t pf_stolen_us = 0;
};

bool dp_sock_write_all(int fd, const void* data, size_t bytes) noexcept;
bool dp_sock_read_all(int fd, void* data, size_t bytes) noexcept;

// Runs inside a DP replica child process: bridges Unix socketpair commands into a local ServingEngine.
void run_dp_replica_bridge(ServingEngine& engine,
                           int data_fd,
                           int vis_fd,
                           DpReplicaStats& stats,
                           std::atomic<uint32_t>& shutdown_req,
                           int group_id,
                           std::atomic<uint32_t>* local_sig_cnt = nullptr,
                           int parent_pid = -1);

struct DpRouterConfig {
    FrontendConfig frontend{};
    std::string arch_name = "generic";
    std::string comm_backend = "single";
    DpTopologyPlan topo{};
    int slots_per_replica = 8;
    int kv_cap = 2048;
    size_t prompt_logprobs_cap = 8192;
    std::string vision_fallback_endpoint;
    int vision_timeout_ms = 180000;
    uint64_t vision_hidden_dim = 3072u;
    bool use_hpu_vision_rpc = false;
    std::string vision_primary_endpoint;
    std::string roce_sysfs_dir;  // empty = disabled
    std::vector<int> roce_modules;
    uint64_t code_pool_soft_bytes = 0;
    uint64_t code_pool_hard_bytes = 0;
};

// Model-agnostic multi-replica DP router with least-in-flight + 256-tok prefix-affinity routing,
// optional HPU vision RPC delegation to replica 0, and Guided JSON wire forwarding.
class DpRouterServingBackend final : public ServingBackend {
public:
    DpRouterServingBackend(const DpRouterConfig& cfg,
                           const Tokenizer& tok,
                           const ChatCodec& codec,
                           const GuidedVocabIndex* guided_vocab,
                           std::vector<int> data_fds,
                           int vis_fd,
                           DpSharedBoard* board);
    ~DpRouterServingBackend() override;

    const Tokenizer& tokenizer() const override { return tok_; }
    const ChatCodec& chat_codec() const override { return codec_; }
    const FrontendConfig& config() const override { return cfg_.frontend; }
    std::shared_ptr<VisionSidecarClient> vision_client() const override { return vision_client_; }
    FlightRecorder* flight_recorder() override { return &flight_recorder_; }
    FrontendCounters& counters() override { return counters_; }
    const GuidedVocabIndex* guided_vocab() const override { return guided_vocab_; }
    bool is_draining() const override { return draining_.load(std::memory_order_acquire); }
    bool supports_prompt_logprobs() const override { return true; }
    bool is_prompt_logprobs_over_cap(size_t n_tokens) const override {
        return n_tokens > cfg_.prompt_logprobs_cap;
    }
    [[nodiscard]] bool validate_guided_spec(const std::string& wire_spec, std::string& err_msg) override;
    [[nodiscard]] bool submit_request(std::shared_ptr<FrontendRequest> req, std::string& err_msg, int& http_status) override;
    ModelsMetadata models_metadata() const override;
    void populate_health(ojson& j) const override;
    void append_prometheus_metrics(std::string& out) const override;

    void begin_drain();
    void shutdown();

private:
    struct ActiveEntry {
        std::shared_ptr<FrontendRequest> req;
        int group = 0;
        bool cancel_sent = false;
    };

    struct AggStats {
        uint64_t pending_reqs = 0;
        uint64_t prefilling_reqs = 0;
        uint64_t active_prefill_tokens_done = 0;
        uint64_t active_prefill_tokens_total = 0;
        uint64_t gen_tokens = 0;
        uint64_t decode_steps = 0;
        bool spec_enabled = false;
        uint32_t spec_depth = 0;
        uint64_t spec_steps = 0;
        uint64_t spec_drafted = 0;
        uint64_t spec_accepted = 0;
        uint64_t spec_emitted = 0;
        uint64_t hbm_weights_bytes = 0;
        uint64_t hbm_kv_bytes = 0;
        uint64_t hbm_free_bytes = 0;
        uint64_t kv_pages_used = 0;
        uint64_t kv_pages_total = 0;
        uint64_t code_pool_bytes = 0;
        uint64_t code_pool_cap_bytes = 0;
        uint64_t code_pool_evictions = 0;
        bool pc_enabled = false;
        uint64_t pc_used_bytes = 0;
        uint64_t pc_budget_bytes = 0;
        uint64_t pc_blocks = 0;
        uint64_t pc_ckpts = 0;
        uint64_t pc_hits = 0;
        uint64_t pc_misses = 0;
        uint64_t pc_cached_tokens = 0;
        uint64_t pc_disk_hits = 0;
        uint64_t pc_disk_writes = 0;
        uint64_t pc_disk_corrupt = 0;
        uint64_t vis_hpu_encodes = 0;
        uint64_t vis_cache_hits = 0;
        uint64_t vis_cache_misses = 0;
        uint64_t guided_steps_total = 0;
        uint64_t guided_fast_accepts_total = 0;
        uint64_t slot_release_errors = 0;
        bool slowpath_degraded = false;
        uint32_t slowpath_alert_mask = 0;
        bool roce_degraded = false;
        uint64_t roce_uncorrectable_delta = 0;
        uint64_t roce_link_toggles_delta = 0;
    };

    AggStats aggregate() const noexcept;
    RoceHealthSnapshot effective_roce_snapshot(const AggStats& a) const;
    SlowPathAlertEval evaluate_router_slowpath(const AggStats& a,
                                               const RoceHealthSnapshot& roce) const;
    bool rpc_hpu_vision(const std::vector<VisionImageReqSpec>& specs,
                        std::vector<VisionEncodedSpan>& out_spans,
                        std::string& err, int& out_http_status,
                        std::string& used_endpoint, bool& allow_sidecar_fallback);
    void reader_loop(int g);
    void cancel_loop();

    DpRouterConfig cfg_{};
    const Tokenizer& tok_;
    const ChatCodec& codec_;
    const GuidedVocabIndex* guided_vocab_ = nullptr;
    GuidedGrammarCache grammar_cache_{64};
    std::vector<int> data_fds_;
    std::unique_ptr<std::mutex[]> tx_mus_;
    int vis_fd_ = -1;
    std::mutex vis_rpc_mu_;
    DpSharedBoard* board_ = nullptr;
    std::shared_ptr<VisionPipeline> vision_;
    std::shared_ptr<VisionSidecarClient> vision_client_;
    FrontendCounters counters_{};
    FlightRecorder flight_recorder_{};

    std::atomic<bool> draining_{false};
    std::atomic<bool> stop_{false};
    std::atomic<bool> shutdown_done_{false};

    std::mutex mu_;
    std::vector<int> in_flight_;
    std::unordered_map<uint64_t, ActiveEntry> active_;
    std::unordered_map<uint64_t, int> aff_map_;
    int rr_ = 0;

    std::vector<std::thread> reader_threads_;
    std::thread cancel_thread_;
    std::unique_ptr<RoceHealthMonitor> roce_monitor_;
    CodePoolHysteresis code_pool_hyst_{};
};

}  // namespace g2m
