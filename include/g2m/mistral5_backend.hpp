// SPDX-License-Identifier: Apache-2.0
// Layer 3: Mistral 5 Nano ICD-V2-4 5-primitive ModelBackend + multi-rank TP RPC worker.
#pragma once

#include "g2m/mistral5_engine.hpp"
#include "g2m/mistral5_prefix_cache.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/vision_encoder.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace g2m {

enum M5RpcCmd : uint32_t {
    M5_CMD_NONE = 0,
    M5_CMD_RESET_SLOT = 1,
    M5_CMD_PREFILL = 2,
    M5_CMD_DECODE_BATCH = 3,
    M5_CMD_QUIT = 4,
    M5_CMD_DECODE_MTP = 5,
    M5_CMD_DECODE_MTP_BATCH = 6,
    M5_CMD_PREFIX_RESTORE = 7,
    M5_CMD_PREFIX_SAVE = 8,
    M5_CMD_PREFILL_SHORT_BATCH = 9,
};

struct alignas(64) M5ServerRpc {
    std::atomic<uint64_t> seq{0};
    std::atomic<uint32_t> done_workers{0};
    std::atomic<uint32_t> shutdown_req{0};
    std::atomic<uint32_t> worker_error{0};
    std::atomic<int32_t> rank0_pid{0};
    std::atomic<uint32_t> rank0_exited{0};
    uint32_t cmd = M5_CMD_NONE;
    uint32_t slot = 0;
    uint32_t n_tokens = 0;
    uint32_t n_batch = 0;
    uint32_t want_logits = 0;
    uint32_t want_argmax = 0;
    uint32_t want_prompt_logprobs = 0;
    uint32_t decode_slots[8]{};
    int32_t decode_tokens[8]{};
    uint32_t decode_sampled = 0;
    M5MtpSampleConfig decode_samples[8]{};
    uint32_t mtp_slot = 0;
    int32_t mtp_last_tok = 0;
    uint32_t mtp_max_new = 0;
    uint32_t mtp_out_count = 0;
    uint32_t mtp_drafted = 0;
    uint32_t mtp_accepted = 0;
    int32_t mtp_out_toks[8]{};
    uint32_t mtp_batch_n = 0;
    uint32_t mtp_batch_slots[8]{};
    int32_t mtp_batch_last_toks[8]{};
    uint32_t mtp_batch_max_new[8]{};
    uint32_t mtp_gamma = 3u;
    M5MtpSampleConfig mtp_sample{};
    uint32_t mtp_batch_gamma = 3u;
    M5MtpSampleConfig mtp_batch_samples[8]{};
    uint32_t pf_batch_n = 0;
    uint32_t pf_batch_slots[8]{};
    uint32_t pf_batch_offs[8]{};
    uint32_t pf_batch_lens[8]{};
    uint8_t pf_batch_want_logits[8]{};
    uint32_t mtp_enabled = 0;
    uint32_t mtp_depth = 0;
    uint64_t mtp_steps_total = 0;
    uint64_t mtp_drafted_total = 0;
    uint64_t mtp_accepted_total = 0;
    double rank_hbm_weights_mib[8]{};
    double rank_hbm_kv_mib[8]{};
    double rank_hbm_free_mib[8]{};
    double rank_code_pool_mib[8]{};
    uint64_t rank_code_pool_cap_bytes[8]{};
    uint64_t rank_code_pool_evictions[8]{};
    uint64_t rank_kv_pages_used[8]{};
    uint64_t rank_kv_pages_total[8]{};
    std::atomic<uint32_t> rank_hbm_valid[8]{};
    uint32_t pf_vl_span_count = 0;
    RpcVlSpan pf_vl_spans[kFrontendMaxRpcVlSpans]{};
    uint32_t pc_prefix_len = 0;
    uint32_t pc_vl_span_count = 0;
    VlPrefixSpan pc_vl_spans[kFrontendMaxRpcVlSpans]{};
    std::atomic<uint32_t> pc_rank_ok[8]{};
};

std::string m5_resolve_g2w(const ServerArgs& args);
std::string m5_resolve_tekken(const ServerArgs& args, const std::string& g2w_path);
std::unique_ptr<Mistral5PrefixCache> m5_make_prefix_cache(const ServerArgs& args,
                                                          const std::string& g2w_path,
                                                          Mistral5Engine& eng,
                                                          int rank,
                                                          int dp_replica_id = -1);
void m5_publish_hbm(M5ServerRpc* rpc, int rank, const HbmBudgetSnapshot& hb);
std::unique_ptr<ChatCodec> make_mistral5_chat_codec();

int run_m5_worker_rank(ServerArgs& args, int rank, int world_size, int module_id,
                       const std::string& shm_name, M5ServerRpc* rpc, int32_t* rpc_toks,
                       int dp_replica_id = -1);

class Mistral5ModelBackend final : public ModelBackend {
public:
    // Standalone single-rank compatibility constructor.
    explicit Mistral5ModelBackend(Mistral5Engine& engine);

    // Full ICD-V2-4 serving constructor (single-rank or TP leader with optional prefix cache & HPU vision).
    Mistral5ModelBackend(Mistral5Engine& engine,
                         int tp_rank,
                         int tp_world,
                         ShmCoord* coord,
                         M5ServerRpc* rpc,
                         int32_t* rpc_toks,
                         size_t rpc_toks_cap,
                         Mistral5PrefixCache* prefix_cache,
                         std::shared_ptr<VisionPipeline> vision,
                         bool guided_enabled = false);

    // Primitive 5: Lifecycle & budget.
    const ModelCapabilities& capabilities() const noexcept override { return caps_; }
    HbmBudgetSnapshot hbm_budget_snapshot() const override;
    size_t slot_position(int slot) const noexcept override;
    bool can_admit_slot_tokens(size_t est_tokens) const noexcept override;
    void release_slot(int slot) override;
    void poll_auxiliary_work() override;
    void shutdown() override;

    // Primitive 1: Prefill chunk & short-batch prefill.
    void prefill_chunk(const PrefillChunkRequest& req, PrefillChunkResult& out) override;
    bool supports_prefill_batch() const noexcept override { return true; }
    void prefill_batch(const PrefillBatchRequest& req, PrefillBatchResult& out) override;

    // Primitive 2: Single-slot & batched decode (with MTP + Leviathan T>0).
    DecodeStepResult decode_step(const DecodeStepRequest& req) override;
    void decode_batch(const DecodeBatchRequest& req, DecodeBatchResult& out) override;
    bool slot_spec_ready(int slot) const noexcept override;
    int spec_depth() const noexcept override;

    // Primitive 3: Unified prefix cache Match / Save / Restore.
    void prefix_capture_restore(const PrefixTransferRequest& req, PrefixTransferResult& out) override;
    PrefixCacheTelemetry prefix_cache_telemetry() const override;

    // Primitive 4: Optional dual-backend vision encoding.
    bool encode_vision(const VisionEncodeRequest& req, VisionEncodeResult& out) override;

    // Telemetry extensions.
    const char* comm_backend_name() const noexcept override { return engine_.comm_backend_name(); }
    void populate_backend_health(nlohmann::ordered_json& j) const override;
    void append_backend_metrics(std::string& out) const override;

    Mistral5Engine& engine() noexcept { return engine_; }
    const Mistral5Engine& engine() const noexcept { return engine_; }

private:
    void rpc_begin(uint32_t cmd);
    void rpc_wait();
    void clear_pending_junction(int slot) noexcept;
    void save_pending_junction(int slot);

    Mistral5Engine& engine_;
    int tp_rank_ = 0;
    int tp_world_ = 1;
    ShmCoord* coord_ = nullptr;
    M5ServerRpc* rpc_ = nullptr;
    int32_t* rpc_toks_ = nullptr;
    size_t rpc_toks_cap_ = 0;
    Mistral5PrefixCache* prefix_cache_ = nullptr;
    std::shared_ptr<VisionPipeline> vision_;
    bool rpc_in_flight_ = false;
    bool quit_sent_ = false;
    ModelCapabilities caps_{};
    // Y4: per-slot 64-tok grid junction snapshot captured during prefill_chunk when crossing `pos`.
    uint32_t pending_junction_pos_[8]{};
    std::vector<int32_t> pending_junction_prompt_[8];
    std::vector<VlPrefixSpan> pending_junction_vl_[8];
};

}  // namespace g2m
