// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic unified ServingEngine (chunked prefill, short-batch prefill,
// batched decode + speculative hysteresis + Leviathan T>0, Guided JSON FSM, prefix cache,
// flight recorder, HPU vision draining, immediate release_slot, graceful drain).
#pragma once

#include "g2m/circuit_breaker.hpp"
#include "g2m/guided_decoding.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/serving_async_snapshot.hpp"
#include "g2m/serving_control_laws.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/serving_slowpath_alerts.hpp"
#include "g2m/telemetry.hpp"
#include "g2m/vision_encoder.hpp"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace g2m {

struct DpReplicaStats;
class ClusterServingRuntime;

// Shared CPU sampling helpers (supports optional GuidedDecoder bitset masking).
int32_t serving_argmax(const float* v, size_t n);
float serving_log_softmax_prob(const float* logits, size_t n, int32_t tok);
int32_t serving_sample_logits(float* logits, size_t n, const SamplingParams& sp,
                              const std::vector<int32_t>& prompt_ids,
                              const std::vector<int32_t>& gen_ids,
                              uint64_t seed, float* out_lp,
                              const GuidedDecoder* guided = nullptr,
                              GuidedMaskStats* guided_stats = nullptr);

// Optional multi-rank StepFrame cluster-scheduler configuration (Route 2A).
// Activated ONLY when `enable_cluster_scheduler == true && backend.supports_cluster_frames() == true`.
// Single-replica backends (e.g. Mistral 5, unit-test mocks) leave this disabled with zero behavior change.
struct ClusterServingConfig {
    bool enable_cluster_scheduler = false;
    int world_size = 1;
    int slots_per_rank = kFrontendDefaultSlotsPerRank;
    int dummy_slot = kFrontendDefaultSlotsPerRank;
    int gen_seq_cap = 32768;
    int seq_guard_cfg = 8;
    bool throughput_profile = false;
    bool use_spec_drafter = false;
    DynKMode smart_dyn_k_mode = DynKMode::Auto;
    int32_t eos_id = -1;
    int32_t eot_id = -1;
    int32_t think_end_id = -1;
    int32_t bos_id = 0;
    int chunk_slice_toks = 0;
    int chunk_active_slice_toks = 0;
    int user_chunk_active_slice_toks = 0;
    bool slice_env_explicit = false;
    bool hybrid_batch_enabled = false;
    int prefill_share_pct = 50;
    int eff_coalesce_ms = 2;
    bool allow_dp_prefill = false;
    bool http_batch_prefill = false;
    bool mtp_varlen = false;
    bool prompt_lookup_enabled = false;
    bool dp_length_aware = false;
    bool c1_t12_enabled = false;
    int c1_t12_max_pos = 0;
    bool leviathan_draft = false;
    bool adaptive_spec = false;
    std::string c1_tree_mode = "auto";
    int replay_tail = 256;
    int prefill_bypass_max_delta = 1024;
    double prefill_aging_sec = 30.0;
    int prefill_bypass_quota = 4;
    PrefixSnapshotPolicy snap_policy{};
    bool prefix_post_decode_snapshot = true;
    bool prefix_async_snapshot = true;
    std::string prefix_think_snapshot = "auto";
    bool prefix_peer_auto = false;
    std::vector<std::string> prefix_peer_shms;
    std::string prefix_shm_name;
    uint64_t prefix_eff_budget_bytes = 0;
    int64_t prefix_req_mb = 0;
    PrefixShmPool* pfx_pool = nullptr;
    PrefixDiskStore* pfx_disk = nullptr;
    PrefixRadixDir* radix_dir = nullptr;
    std::shared_ptr<VisionSidecarClient> vision_client;
    std::function<bool()> vision_has_pending_fn;
    std::function<void(bool has_active_decode, bool has_active_prefill, double last_itl_ms)> vision_drain_fn;
    CircuitBreakerConfig cb_cfg{};
    FlightRecorderConfig fr_cfg{};
};

struct ServingEngineConfig {
    FrontendConfig frontend{};
    std::string arch_name = "generic";
    std::string topology_label = "TP1";
    std::string profile_name = "interactive";
    int dp_size = 1;
    int tp_size = 1;
    int max_slots = 8;
    int kv_cap = 2048;
    size_t prompt_logprobs_cap = 8192;
    size_t idle_slice_toks = 2048;
    size_t active_slice_toks = 512;
    size_t prefill_align_quantum = 256;  // M5-S1.2: snap intermediate prefill slices to this block boundary (0=off)
    int prefill_share_pct = 50;
    size_t short_batch_max_prompt = 64;
    size_t short_batch_max_slots = 8;
    size_t max_rpc_tokens_cap = 0;  // 0 = unlimited
    bool enable_prefix_cache_save = true;
    std::string flight_recorder_path;
    // L6 RoCE sysfs root (empty = monitor disabled; unit tests never scan host sysfs unless configured).
    std::string roce_sysfs_dir;
    // Physical Gaudi2 module IDs scoping RoCE counter scans (empty = scan all hbl_* devices).
    std::vector<int> roce_modules;
    // Model-specific CL-5 code_pool watermarks (0/0 = keep DSV4.1 sealed 84/78/85 MiB statics + 0.90 ratio).
    uint64_t code_pool_soft_bytes = 0;
    uint64_t code_pool_hard_bytes = 0;
    // Route 2A: optional multi-rank cluster continuous-batching mode.
    ClusterServingConfig cluster{};
};

class ServingEngine final : public ServingBackend {
public:
    ServingEngine(ModelBackend& backend,
                  const Tokenizer& tok,
                  const ChatCodec& codec,
                  std::shared_ptr<VisionPipeline> vision,
                  const GuidedVocabIndex* guided_vocab,
                  const ServingEngineConfig& cfg);
    ~ServingEngine() override;

    ServingEngine(const ServingEngine&) = delete;
    ServingEngine& operator=(const ServingEngine&) = delete;

    const Tokenizer& tokenizer() const override { return tok_; }
    const ChatCodec& chat_codec() const override { return codec_; }
    const FrontendConfig& config() const override { return cfg_.frontend; }
    std::shared_ptr<VisionSidecarClient> vision_client() const override { return vision_client_; }
    FlightRecorder* flight_recorder() override { return &flight_recorder_; }
    FrontendCounters& counters() override { return counters_; }
    const GuidedVocabIndex* guided_vocab() const override { return guided_vocab_; }
    bool is_draining() const override { return draining_.load(std::memory_order_acquire); }
    bool has_active_work() const override;
    bool supports_prompt_logprobs() const override { return true; }
    bool is_prompt_logprobs_over_cap(size_t n_tokens) const override {
        return n_tokens > cfg_.prompt_logprobs_cap;
    }
    [[nodiscard]] bool validate_guided_spec(const std::string& wire_spec, std::string& err_msg) override;
    std::shared_ptr<FrontendRequest> create_request() const override;
    [[nodiscard]] bool submit_request(std::shared_ptr<FrontendRequest> req, std::string& err_msg, int& http_status) override;
    ModelsMetadata models_metadata() const override;
    void populate_health(ojson& j) const override;
    void append_prometheus_metrics(std::string& out) const override;
    const PrefixRadixDir* radix_dir() const noexcept { return cfg_.cluster.radix_dir; }

    void export_dp_stats(DpReplicaStats& out) const;
    void wake_scheduler();
    void begin_drain();
    void shutdown();

    bool encode_vision_rpc(const std::vector<VisionImageReqSpec>& specs,
                           std::vector<VisionEncodedSpan>& out_spans,
                           std::string& err, int& out_http_status,
                           std::string& used_endpoint, bool& allow_sidecar_fallback);

private:
    struct ActiveSlot {
        std::shared_ptr<FrontendRequest> req;
        std::vector<int32_t> gen_ids;
        int32_t cur_tok = -1;
        bool active = false;
        bool prefilling = false;
        bool prefill_reset_done = false;
        size_t prefill_off = 0;
        size_t prefix_restored_len = 0;
        int8_t short_batch_pfx_probe = -1;  // -1=unprobed, 0=miss, 1=hit (memoized across decode steps)
        std::unique_ptr<MmappedVlSpans> vl_mm;
        size_t prompt_len = 0;
        int max_tokens = 0;
        int gen_count = 0;
        size_t max_stop_len = 0;
        std::string decoded_tail;
        std::unique_ptr<Detokenizer> detok;
        GuidedDecoder guided;
        bool guided_active = false;
    };

    void sync_prefill_gauges() noexcept;
    void finish_slot(int s, int32_t tok, const char* reason, float lp,
                     int err_http_status = 0, const std::string& err_msg = {});
    void deliver_token(int s, int32_t tok, float lp);
    bool admit_slot(int s, std::shared_ptr<FrontendRequest> req);
    double step_prefill_slice(int s, size_t max_slice_toks);
    double step_prefill_short_batch(const std::vector<int>& short_slots);
    void decode_step_all();
    void abort_pending();
    void sched_loop();
    // Caller must hold `q_mu_`.
    void prune_cancelled_pending_locked();
    SlowPathAlertEval evaluate_engine_slowpath(const HbmBudgetSnapshot& hb,
                                               const RoceHealthSnapshot& roce) const;
    void note_guided_token_sampled(bool fast_accept, uint64_t fast_accept_delta) noexcept;
    // A guided slot is fast-eligible when it needs no full 16 KiB logit mask: free-text
    // unconstrained, or `[THINK]` specials-only (O(|specials|) sparse mask).
    static bool slot_guided_fast_eligible(const ActiveSlot& a) noexcept;

    ModelBackend& backend_;
    const Tokenizer& tok_;
    const ChatCodec& codec_;
    std::shared_ptr<VisionPipeline> vision_;
    std::shared_ptr<VisionSidecarClient> vision_client_;
    const GuidedVocabIndex* guided_vocab_ = nullptr;
    GuidedGrammarCache grammar_cache_{64};
    GuidedMaskStats guided_stats_{};
    ServingEngineConfig cfg_{};
    FrontendCounters counters_{};
    FlightRecorder flight_recorder_{};

    std::atomic<bool> draining_{false};
    std::atomic<bool> stop_sched_{false};
    std::atomic<bool> shutdown_done_{false};

    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<std::shared_ptr<FrontendRequest>> pending_q_;
    bool aux_wake_ = false;

    std::atomic<uint64_t> gen_tokens_total_{0};
    std::atomic<uint64_t> decode_steps_total_{0};
    std::atomic<uint64_t> spec_steps_total_{0};
    std::atomic<uint64_t> spec_drafted_total_{0};
    std::atomic<uint64_t> spec_accepted_total_{0};
    std::atomic<uint64_t> spec_emitted_tokens_total_{0};
    std::atomic<int> prefilling_requests_gauge_{0};
    std::atomic<int> active_prefill_tokens_done_gauge_{0};
    std::atomic<int> active_prefill_tokens_total_gauge_{0};
    std::atomic<uint64_t> guided_steps_total_{0};
    std::atomic<uint64_t> guided_fast_accepts_total_{0};
    std::atomic<uint64_t> release_slot_errors_total_{0};

    double pf_credit_ms_ = 0.0;
    int pf_rr_ = 0;
    SpecBatchHysteresis spec_hyst_{};
    CodePoolHysteresis code_pool_hyst_{};
    std::vector<float> logits_batch_;
    std::vector<ActiveSlot> slots_;
    std::thread sched_thread_;
    std::unique_ptr<RoceHealthMonitor> roce_monitor_;
    std::unique_ptr<ClusterServingRuntime> cluster_rt_;
};

}  // namespace g2m
