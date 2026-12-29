// SPDX-License-Identifier: Apache-2.0
#pragma once

// ICD-V2-4: Model-agnostic 5-primitive inference backend contract separating the generic
// Direct-SCAL serving foundation (g2m_runtime + g2m_serving + g2m_vision) from model engines.
//
// The 5 control-plane primitives:
//   1. prefill_chunk (plus optional prefill_batch fast-path)
//   2. decode_step / decode_batch (compatible with target_k >= 1 MTP / DSpark / Leviathan T>0)
//   3. prefix_capture_restore (Match / Save / Restore)
//   4. encode_vision (optional, delegates to g2m_vision dual-backend)
//   5. slot_lifecycle_budget (capabilities / hbm_budget_snapshot / slot_position /
//      can_admit_slot_tokens / release_slot / poll_auxiliary_work / shutdown)
//
// Design rule: control-plane & lifecycle calls cross this lightweight virtual boundary; inner QMAN
// descriptor submission stays devirtualized inside each concrete backend (zero hot-path tax).

#include "g2m/kv_pages.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/serving_control_laws.hpp"
#include "g2m/serving_slowpath_alerts.hpp"
#include "g2m/telemetry.hpp"
#include "g2m/vision_client.hpp"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace g2m {

struct StepFrameControl;
struct StepFrameResult;
struct StepFrameDataArena;

// Layer-2 model-agnostic KV/paged-pool budget & snapshot types (shared across ServingEngine & backends).
struct KvBudgetInfo {
    bool paged_idx = false;
    int total_frames = 0;
    int free_frames = 0;
    int admission_free_pages = 0;
    int used_idx_frames = 0;
    int solo_frames = 0;
    int stage_frames = 0;
    int reserved_pages = 0;
    int low_watermark = 0;
    int stage_max_seq = 0;
    uint64_t host_private_bytes = 0;
    uint64_t host_private_budget_bytes = 0;
    uint64_t total_evac_moves = 0;
    uint64_t stage_borrows = 0;
    uint64_t stage_borrow_denials = 0;
    int shared_page_refs = 0;
    uint64_t cow_shares = 0;
    uint64_t cow_splits = 0;
};

struct PrefixKvSnapshot {
    int prefix_len = 0;
    int replay_min_pos = 0;
    bool full_40l = false;
    std::vector<uint8_t> data;
    std::vector<uint8_t> host_cmp_data;
};

struct InteriorSwaCapture {
    int prefix_len = 0;
    std::vector<uint8_t> ckpt_blob;
};

struct SharedIdxStats {
    uint64_t batched_pages = 0;
    uint64_t batched_slot_pages = 0;
    uint64_t batched_tokens = 0;
    uint64_t single_pages = 0;
    uint64_t reuse_plan_runs = 0;
    uint64_t multi_plan_runs = 0;
};

struct HbmBreakdown {
    uint64_t synapse_total_bytes = 0;
    uint64_t synapse_free_bytes = 0;
    uint64_t weights_bytes = 0;
    uint64_t kv_fix_bytes = 0;
    uint64_t kv_pool_bytes = 0;
    uint64_t kv_frame_bytes = KvGeometry::kFrameB;
    uint64_t scratch_bytes = 0;
    uint64_t code_pool_used_bytes = 0;
    uint64_t code_pool_cap_bytes = CodePoolHysteresis::kHardLimitB;
};

// Route 2A Layer-2 Cluster Backend Capabilities (populated when ModelBackend::supports_cluster_frames() == true).
struct ClusterCapabilities {
    bool kv_paged = false;
    bool host_kv_offload = false;
    bool is_dp2_tp4 = false;
    bool tp4_dense = false;
    bool use_tp4_moe = false;
    bool supports_hybrid_step = false;
    bool batch_tree_supported = false;
    bool c1_wide_supported = false;
    bool c1_t12_supported = false;
    int c1_t12_max_pos = 0;
    bool mtp_varlen_enabled = false;
    bool alt_drafter_enabled = false;
    int verify_block_k = 6;
    int decode_linear_token_cap = 0;
    int host_kv_hbm_rows = 0;
    std::string drafter_name = "none";
    PrefixKvLayout prefix_kv_layout{};
};

struct ClusterGuidedTelemetry {
    uint64_t requests_total = 0;
    uint64_t steps_total = 0;
    uint64_t fast_accepts_total = 0;
    uint64_t mask_interventions_total = 0;
    uint64_t mask_cache_hits = 0;
    uint64_t mask_cache_misses = 0;
    uint64_t mask_total_ns = 0;
};

// Live cluster telemetry snapshot exported by a cluster ModelBackend to Layer-2 ServingEngine.
struct ClusterTelemetrySnapshot {
    static constexpr size_t kMaxClusterRanks = 8u;
    KvBudgetInfo kv_budget{};
    SharedIdxStats shared_idx{};
    HbmBreakdown hbm_r0{};
    uint64_t host_kv_unique_hits = 0;
    uint64_t host_kv_unique_misses = 0;
    uint64_t host_kv_pdma_h2d_us = 0;
    uint64_t code_pool_used_bytes = 0;
    uint64_t code_pool_cap_bytes = 0;
    uint64_t code_pool_evictions = 0;
    uint32_t dp_plan_residency_mask = 0;
    bool fb128_degraded_to_f2 = false;
    int32_t rank_admit_free[kMaxClusterRanks]{};
    uint64_t rank_host_priv[kMaxClusterRanks]{};
    uint64_t rank_code_pool_used[kMaxClusterRanks]{};
    uint32_t rank_dp_residency_mask[kMaxClusterRanks]{};
    uint8_t out_guided_constrained[kMaxClusterRanks][64]{};
    std::vector<PerRankHbmTelemetry> per_rank_hbm;
    ClusterGuidedTelemetry guided{};
};

struct ModelCapabilities {
    std::string model_family;
    std::string architecture_tag;
    int world_size = 1;
    int tp_size = 1;
    int dp_groups = 1;
    int ep_size = 1;
    int max_seq_len = 0;
    int max_slots_per_rank = 1;
    int vocab_size = 0;
    bool supports_paged_kv = false;
    bool supports_speculative_decode = false;
    bool supports_vision = false;
    bool supports_nvme_prefix_l2 = false;
    bool supports_guided_decoding = false;
    bool supports_on_device_sampling = false;
    bool supports_on_device_penalties = false;
};

struct HbmBudgetSnapshot {
    int rank = 0;
    uint64_t synapse_total_bytes = 0;
    uint64_t synapse_free_bytes = 0;
    uint64_t weights_bytes = 0;
    uint64_t kv_fix_bytes = 0;
    uint64_t kv_pool_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t code_pool_used_bytes = 0;
    uint64_t code_pool_cap_bytes = 0;
    uint64_t code_pool_evictions = 0;
    uint64_t kv_pages_used = 0;
    uint64_t kv_pages_total = 0;
    uint64_t host_kv_bytes = 0;
};

struct PromptTokenLogprob {
    int32_t token_id = 0;
    float logprob = 0.0f;
    int32_t rank = 0;          // 1-based rank (1 == argmax)
    int32_t top1_id = 0;
    float top1_logprob = 0.0f;
};

struct BackendVlSpan {
    int32_t start_pos = 0;
    int32_t n_tokens = 0;
    const uint16_t* bf16_data = nullptr;
    uint8_t sha256[32]{};
    char shm_path[128]{};
    uint64_t n_bytes = 0;
};

struct BackendSamplingConfig {
    float temperature = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    uint64_t seed = 0;
    // >= 0: stop a speculative burst immediately after emitting this token (e.g. [/THINK]) so the
    // caller can switch its guided FSM strategy for the very next token with zero KV/GDP desync.
    int32_t stop_burst_tok = -1;
    // NC-4: unified min_p & native backend penalty parameters (+0 B HBM).
    float min_p = 0.0f;
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
};

// Primitive 1: Prefill chunk (and optional batched short-prompt prefill).
struct PrefillChunkRequest {
    int slot = 0;
    const int32_t* tokens = nullptr;
    size_t n_tokens = 0;
    const BackendVlSpan* vl_spans = nullptr;
    size_t n_vl_spans = 0;
    bool reset_slot_first = false;
    bool want_argmax = false;
    bool want_logits = false;
    bool want_prompt_logprobs = false;
};

struct PrefillChunkResult {
    int32_t next_token = -1;
    std::vector<float> logits;
    std::vector<PromptTokenLogprob> prompt_lps;
    double prefill_ms = 0.0;
};

struct PrefillBatchRequest {
    std::vector<int> slots;
    std::vector<const int32_t*> token_ptrs;
    std::vector<size_t> token_lens;
    std::vector<uint8_t> want_logits;
};

struct PrefillBatchResult {
    std::vector<int32_t> next_tokens;
    std::vector<std::vector<float>> logits;
    double prefill_ms = 0.0;
};

// Primitive 2: Single-slot & batched decode (with optional speculative burst).
struct DecodeStepRequest {
    int slot = 0;
    int32_t token_id = 0;
    int32_t position = 0;
    int32_t target_k = 1;
    bool copy_logits = false;
};

struct DecodeStepResult {
    static constexpr int kMaxTokensPerStep = 12;
    int accepted_count = 0;
    int32_t tokens[kMaxTokensPerStep]{};
    float logprobs[kMaxTokensPerStep]{};
    double step_ms = 0.0;
};

struct DecodeBatchRequest {
    std::vector<int> slots;
    std::vector<int32_t> cur_tokens;
    std::vector<uint32_t> rem_tokens;
    std::vector<BackendSamplingConfig> sampling;
    bool want_logits = false;
    int spec_gamma = 0;
};

struct DecodeBatchResult {
    std::vector<int32_t> next_tokens;
    std::vector<float> logits;  // flat [slots.size() * vocab_size] when want_logits
    std::vector<std::vector<int32_t>> bursts;
    bool used_spec = false;
    uint32_t drafted = 0;
    uint32_t accepted = 0;
    double step_ms = 0.0;
};

// Primitive 2b (ICD-V2-4, W7-Hybrid): Fused heterogeneous decode + prefill step.
// The scheduler packs a decode batch and a short prefill slice into one token budget
// (`t_budget` <= 128 or 256) and hands the backend a single fused step description.
struct HybridBatchDesc {
    int t_budget = 0;       // Total fused step token budget (0 = not a hybrid step).
    int n_dec_tokens = 0;   // Decode tokens (slots * target_k) in this step.
    int n_pf_tokens = 0;    // Prefill tokens fused into this step.
    std::vector<int> dec_slots;
    std::vector<int32_t> dec_tokens;
    std::vector<int32_t> dec_positions;
    std::vector<int> pf_slots;
    std::vector<const int32_t*> pf_token_ptrs;
    std::vector<size_t> pf_token_lens;
    std::vector<int32_t> pf_start_offsets;
    bool pf_reset_slot = false;
    bool pf_is_final = false;
    uint64_t opt_mask = 0;  // HybridOptMaskBuilder operator mask for this step.
};

struct HybridBatchResult {
    bool ok = false;
    int n_dec_out = 0;
    int n_pf_out = 0;
    std::vector<int32_t> dec_next_tokens;
    std::vector<std::vector<float>> dec_logits;
    std::vector<int32_t> pf_next_tokens;
    std::vector<std::vector<float>> pf_logits;
    double step_ms = 0.0;
    std::string err;
};

// Primitive 3: Unified Prefix Cache Match / Save / Restore.
enum class PrefixTransferMode : uint8_t {
    Match = 0,
    Save = 1,
    Restore = 2,
};

struct PrefixTransferRequest {
    PrefixTransferMode mode = PrefixTransferMode::Match;
    int slot = 0;
    const int32_t* prompt_ids = nullptr;
    size_t n_prompt_ids = 0;
    const VlPrefixSpan* vl_prefix_spans = nullptr;
    size_t n_vl_prefix_spans = 0;
    size_t prefix_len = 0;
    bool record_telemetry = false;
};

struct PrefixTransferResult {
    bool ok = false;
    size_t matched_len = 0;
    double elapsed_ms = 0.0;
};

struct PrefixCacheTelemetry {
    bool enabled = false;
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t cached_tokens_total = 0;
    uint64_t used_bytes = 0;
    uint64_t budget_bytes = 0;
    uint64_t blocks = 0;
    uint64_t ckpts = 0;
    uint64_t disk_hits = 0;
    uint64_t disk_writes = 0;
    uint64_t disk_corrupt_rejects = 0;
};

// Primitive 4: Optional multimodal vision encoding request/result.
struct VisionEncodeRequest {
    const VisionImageReqSpec* specs = nullptr;
    size_t n_specs = 0;
};

struct VisionEncodeResult {
    bool ok = false;
    std::vector<VisionEncodedSpan> spans;
    std::string used_endpoint;
    bool allow_sidecar_fallback = false;
    int http_status = 500;
    std::string err;
};

class ModelBackend {
public:
    virtual ~ModelBackend() = default;

    // Primitive 5: Lifecycle & budget contract.
    virtual const ModelCapabilities& capabilities() const noexcept = 0;
    virtual HbmBudgetSnapshot hbm_budget_snapshot() const = 0;
    virtual size_t slot_position(int slot) const noexcept {
        (void)slot;
        return 0;
    }
    virtual bool can_admit_slot_tokens(size_t est_tokens) const noexcept {
        (void)est_tokens;
        return true;
    }
    virtual void release_slot(int slot) = 0;
    virtual void poll_auxiliary_work() {}
    virtual void shutdown() = 0;

    // Primitive 1: Prefill chunk & optional batched short-prompt prefill.
    virtual void prefill_chunk(const PrefillChunkRequest& req, PrefillChunkResult& out) {
        (void)req;
        (void)out;
        throw std::logic_error("ModelBackend::prefill_chunk not implemented");
    }
    virtual bool supports_prefill_batch() const noexcept { return false; }
    virtual void prefill_batch(const PrefillBatchRequest& req, PrefillBatchResult& out) {
        (void)req;
        (void)out;
        throw std::logic_error("ModelBackend::prefill_batch not implemented");
    }

    // Primitive 2: Single-slot & batched decode (speculative-capable).
    virtual DecodeStepResult decode_step(const DecodeStepRequest& req) = 0;
    virtual void decode_batch(const DecodeBatchRequest& req, DecodeBatchResult& out) {
        out = DecodeBatchResult{};
        out.next_tokens.resize(req.slots.size(), -1);
        for (size_t i = 0; i < req.slots.size(); ++i) {
            DecodeStepRequest sr;
            sr.slot = req.slots[i];
            sr.token_id = (i < req.cur_tokens.size()) ? req.cur_tokens[i] : 0;
            sr.position = int32_t(slot_position(sr.slot));
            sr.copy_logits = req.want_logits;
            const DecodeStepResult r = decode_step(sr);
            out.step_ms += r.step_ms;
            if (r.accepted_count > 0) out.next_tokens[i] = r.tokens[0];
        }
    }
    virtual bool slot_spec_ready(int slot) const noexcept {
        (void)slot;
        return false;
    }
    virtual int spec_depth() const noexcept { return 0; }

    // Primitive 2b (ICD-V2-4, W7-Hybrid): optional fused decode + prefill step.
    virtual bool supports_hybrid_step() const noexcept { return false; }
    virtual void hybrid_step(const HybridBatchDesc& desc, HybridBatchResult& out) {
        (void)desc;
        (void)out;
        throw std::logic_error("ModelBackend::hybrid_step not implemented");
    }

    // Primitive 3: Unified prefix cache capture/restore.
    virtual void prefix_capture_restore(const PrefixTransferRequest& req, PrefixTransferResult& out) {
        (void)req;
        out = PrefixTransferResult{};
    }
    virtual PrefixCacheTelemetry prefix_cache_telemetry() const { return {}; }

    // Primitive 4: Optional vision encoder delegation.
    virtual bool encode_vision(const VisionEncodeRequest& req, VisionEncodeResult& out) {
        (void)req;
        out = VisionEncodeResult{};
        out.err = "Vision encoding is not supported by this backend";
        out.http_status = 400;
        return false;
    }

    // Optional backend-specific health & Prometheus metrics extensions.
    virtual const char* comm_backend_name() const noexcept { return "single"; }
    virtual void populate_backend_health(nlohmann::ordered_json& j) const { (void)j; }
    virtual void append_backend_metrics(std::string& out) const { (void)out; }

    // -------------------------------------------------------------------------
    // Route 2A: 4 Cluster Primitives for multi-rank StepFrame-driven ServingEngine
    // (default-disabled for single-replica backends; zero impact on Mistral 5 / L0 mocks).
    //   C1: supports_cluster_frames / cluster_capabilities
    //   C2: cluster_data_arena / execute_cluster_frame (immutable const StepFrameControl&)
    //   C3: cluster_telemetry (lock-free cross-rank HBM / KV / code_pool / guided snapshot)
    //   C4: cluster runtime hooks (code_pool readiness, C1 tree/wide queries, aux history, SWA captures, teardown)
    // -------------------------------------------------------------------------
    virtual bool supports_cluster_frames() const noexcept { return false; }
    virtual const ClusterCapabilities& cluster_capabilities() const noexcept {
        static const ClusterCapabilities kEmpty{};
        return kEmpty;
    }
    virtual StepFrameDataArena* cluster_data_arena() noexcept { return nullptr; }
    // Dispatch a cluster StepFrame. When `res == nullptr` (void frames such as SlotRelease /
    // PrefixSave), the backend skips copying the ~60 KB StepFrameResult back to the caller.
    virtual void execute_cluster_frame(const StepFrameControl& ctrl, StepFrameResult* res) {
        (void)ctrl;
        (void)res;
        throw std::logic_error("ModelBackend::execute_cluster_frame not implemented");
    }
    virtual ClusterTelemetrySnapshot cluster_telemetry() const { return {}; }
    virtual uint64_t cluster_code_pool_used_bytes() const noexcept { return 0; }
    virtual uint64_t cluster_code_pool_evictions() const noexcept { return 0; }
    virtual bool hybrid_step_code_pool_ready(int t_budget) const noexcept {
        (void)t_budget;
        return false;
    }
    virtual bool batch_tree_supported(int B) const noexcept {
        (void)B;
        return false;
    }
    virtual bool c1_tree_supported_for(int slot, int pos, int n) const noexcept {
        (void)slot;
        (void)pos;
        (void)n;
        return false;
    }
    virtual bool c1_wide_supported(int n) const noexcept {
        (void)n;
        return false;
    }
    virtual bool c1_wide_built(int n) const noexcept {
        (void)n;
        return false;
    }
    virtual uint64_t c1_wide_est_code_bytes(int n) const noexcept {
        (void)n;
        return 0;
    }
    virtual void slot_aux_prev3(int slot, int pos, int32_t out[3]) const noexcept {
        (void)slot;
        (void)pos;
        if (out) { out[0] = -1; out[1] = -1; out[2] = -1; }
    }
    virtual std::vector<InteriorSwaCapture> take_interior_swa_captures() { return {}; }
    virtual void clear_local_guided_slot(int slot) { (void)slot; }
    virtual void populate_cluster_slowpath_inputs(SlowPathHealthInputs& spi,
                                                  SlowPathAlertLabels& labels) const {
        (void)spi;
        (void)labels;
    }
    virtual void cluster_shutdown_workers() {}
};

}  // namespace g2m
