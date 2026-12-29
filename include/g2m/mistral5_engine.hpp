// SPDX-License-Identifier: Apache-2.0
// Layer 3: Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) Pure Direct-SCAL Engine on Gaudi2.
// ZERO dependencies on g2m_dsv41 or g2m_tpc_dsv41.
#pragma once

#include "g2m/direct_mme.hpp"
#include "g2m/ep_comm.hpp"
#include "g2m/kv_pages.hpp"
#include "g2m/mistral5_prefix_cache.hpp"
#include "g2m/mistral5_weightpack_3d.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/plan_builder.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/runtime.hpp"
#include "g2m/shm_coord.hpp"
#include "g2m/spec_sampling.hpp"
#include "g2m/weights.hpp"

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace g2m {
namespace ops {
class VliwKernelCache;
}

enum class M5MixerKind : uint8_t { GDP, SparseMQA };
enum class M5FfnKind : uint8_t { None, Dense, MoE };

struct Mistral5Config {
    uint32_t blocks = 40;
    uint32_t hidden = 3072;
    uint32_t vocab = 262144;
    uint32_t num_residuals = 3;
    float max_forget = 0.1f;
    float rms_norm_eps = 1e-5f;
    uint32_t max_position_embeddings = 1048576;

    // Sparse MQA + DSA Lightning Indexer
    uint32_t heads = 16;
    uint32_t kv_heads = 1;
    uint32_t head_dim = 256;
    uint32_t index_topk = 2048;
    uint32_t index_heads = 4;
    uint32_t index_head_dim = 128;
    float indexer_norm_eps = 1e-6f;

    // Gated DeltaProduct (GDP)
    uint32_t gdp_heads = 24;
    uint32_t gdp_k_dim = 128;
    uint32_t gdp_v_dim = 64;
    uint32_t gdp_conv_kernel = 4;
    uint32_t gdp_householder = 3;

    // Dense FFN & Latent MXFP4 MoE
    uint32_t dense_inter = 12288;
    float clamp_scale = 16.0f;
    uint32_t experts = 512;
    uint32_t topk = 10;
    uint32_t moe_inter = 4096;
    uint32_t moe_latent = 768;
    uint32_t shared_inter = 4096;
    float routed_scale = 3.16f;

    // Special token IDs (Tekken v15)
    int32_t bos_token_id = 1;
    int32_t eos_token_id = 2;
    int32_t image_token_id = 10;
    int32_t think_start_id = 34;
    int32_t think_end_id = 35;

    // Multi-Token Prediction (MTP-3)
    bool has_mtp = false;
    uint32_t mtp_depth = 0;

    std::vector<M5MixerKind> mixer_types;
    std::vector<M5FfnKind> ffn_types;

    static Mistral5Config from_header_json(const std::string& header_json);
    uint32_t streams_width() const noexcept { return num_residuals * hidden; }
    uint32_t gdp_q_dim() const noexcept { return gdp_heads * gdp_k_dim; }
    uint32_t gdp_k_dim_total() const noexcept { return gdp_heads * gdp_householder * gdp_k_dim; }
    uint32_t gdp_v_dim_total() const noexcept { return gdp_heads * gdp_householder * gdp_v_dim; }
    uint32_t gdp_conv_dim() const noexcept { return gdp_q_dim() + gdp_k_dim_total() + gdp_v_dim_total(); }
    uint32_t gdp_out_dim() const noexcept { return gdp_heads * gdp_v_dim; }
};

struct M5BlockDump {
    // BF16->F32 last-token 3-stream trace [9216] for each of the 40 blocks
    std::vector<std::vector<float>> block_traces;
    std::vector<float> h_final;      // [3072]
    std::vector<float> last_logits;  // [262144]
};

struct M5KernelSet {
    uint64_t embed_wide = 0;
    uint64_t embed_wide_vl = 0;
    uint64_t wide_read_norm = 0;
    uint64_t wide_read_norm_f8 = 0;
    uint64_t wide_write = 0;
    uint64_t clamped_relu2 = 0;
    uint64_t pf_clamped_relu2 = 0;
    uint64_t clamped_relu2_f8s = 0;
    uint64_t gdp_conv_silu_f8s = 0;
    uint64_t gdp_recur_f32 = 0;
    uint64_t gdp_conv_batch_f8s = 0;
    uint64_t gdp_recur_multi = 0;
    uint64_t gdp_prep_qkv = 0;
    uint64_t gdp_recur_pf_f32 = 0;
    uint64_t pf_gdp_seq1 = 0;
    uint64_t gdp_y_transpose = 0;
    // Wave P5.2b: Householder-3 chunk16 (C=16, m=48) WY MME Prefill GDP (Variant S block-doubling).
    uint64_t gdp_wy_db_prep = 0;
    uint64_t gdp_wy_prep = 0;
    uint64_t gdp_wy_solve_init = 0;
    uint64_t gdp_wy_dbl_step = 0;
    uint64_t gdp_wy_s2_u = 0;
    uint64_t gdp_wy_s2_upd = 0;
    uint64_t gdp_wy_y_out = 0;
    uint64_t gdp_onorm_f8s = 0;
    uint64_t mqa_qkv_commit = 0;
    uint64_t layernorm = 0;
    uint64_t idx_score = 0;
    uint64_t idx_topk2048_pf1 = 0;
    uint64_t idx_topk2048_pf2 = 0;
    uint64_t idx_topk2048_pf_sqz = 0;
    // Wave P5.1: VPU 24-TPC top-2048 (radix x4 -> bm -> emit) + 2-stage W=3 prefill pf1/pf2.
    uint64_t idx_topk2048_dec_vpu_radix = 0;
    uint64_t idx_topk2048_dec_vpu_bm = 0;
    uint64_t idx_topk2048_dec_vpu_emit = 0;
    uint64_t mqa_gather_kv = 0;
    uint64_t mqa_softmax = 0;
    uint64_t route512 = 0;
    uint64_t f32_to_bf16 = 0;
    uint64_t moe_up_mxfp4 = 0;
    uint64_t moe_dn_mxfp4 = 0;
    uint64_t moe_combine_norm = 0;
    uint64_t moe_pack_ar = 0;
    uint64_t moe_unpack_norm = 0;
    uint64_t moe_plan = 0;
    uint64_t moe_vup_mxfp4 = 0;
    uint64_t moe_vdn_mxfp4 = 0;
    uint64_t moe_deq_sram = 0;
    uint64_t moe_pf_gather = 0;
    uint64_t moe_pf_scatter = 0;
    uint64_t tp_ag_reduce = 0;
    uint64_t tp_ag_wide_write = 0;
    uint64_t mtp_prep = 0;
    uint64_t rmsnorm = 0;
    uint64_t bf16_add = 0;
    uint64_t argmax_f32 = 0;
    // Wave M5-P0.2: on-device sampling primitives.
    uint64_t logits_topk_f32 = 0;
    uint64_t rmsnorm_f8 = 0;
    uint64_t bf16_copy = 0;
};

struct M5ScratchAddrs {
    uint64_t tok_ids = 0;
    uint64_t vl_emb = 0;           // [H, kMaxVlPrefillChunk] BF16 visual token rows
    uint64_t vl_idx = 0;           // [kMaxVlPrefillChunk] I32 (-1 = text token)
    uint64_t pos0 = 0;
    uint64_t streams_a = 0;
    uint64_t streams_b = 0;
    uint64_t x_attn = 0;
    uint64_t x_attn_f8 = 0;
    uint64_t x_attn_sc = 0;
    uint64_t x_sc = 0;
    uint64_t x_ffn = 0;
    uint64_t x_ffn_f8 = 0;
    uint64_t x_ffn_sc = 0;
    uint64_t upd_a = 0;
    uint64_t upd_b = 0;
    uint64_t qkvg = 0;
    uint64_t qkv_c = 0;
    uint64_t db = 0;
    uint64_t y_gdp = 0;
    uint64_t gdp_prep_qk = 0;
    uint64_t gdp_prep_db = 0;
    uint64_t gdp_y_t = 0;
    uint64_t gdp_ssm_tmp[2] = {0, 0};  // [128, 64, gh_loc] F32 per-128-token GDP recurrence scratch
    uint64_t og_gdp = 0;
    uint64_t mqa_qkv = 0;
    uint64_t mqa_q = 0;
    uint64_t mqa_o = 0;
    uint64_t mqa_scores_f32 = 0;   // distinct F32 buffer for QK^T scores
    uint64_t mqa_probs_bf16 = 0;   // distinct BF16 buffer for softmax output
    uint64_t mqa_k_sel = 0;
    uint64_t mqa_v_sel = 0;
    uint64_t idx_q_in = 0;
    uint64_t idx_iq = 0;
    uint64_t idx_ikw = 0;
    uint64_t idx_raw_f32 = 0;
    uint64_t idx_sc_u16 = 0;
    uint64_t idx_tile_max_u16 = 0;  // [S/128, T] u16 128-key tile-max summary from idx_score
    uint64_t idx_bm = 0;            // [S/16, T] F32 bitmask (replaces idx_gt_bm + idx_eq_bm)
    uint64_t idx_tnz = 0;
    uint64_t idx_pf_meta = 0;
    uint64_t idx_topk_hist = 0;
    uint64_t idx_topk_lo = 0;
    uint64_t idx_topk_tmp = 0;
    uint64_t idx_topk_cnt = 0;
    uint64_t idx_sel_i32 = 0;
    uint64_t dense_h1 = 0;
    uint64_t dense_a1 = 0;
    uint64_t rlogits_f32 = 0;
    uint64_t top_idx_i32 = 0;
    uint64_t top_rw_f32 = 0;
    uint64_t moe_grp_i32 = 0;
    uint64_t moe_meta_i32 = 0;
    uint64_t gdp_in_sb = 0;        // [20] I32 unified state-bank indices
    uint64_t gdp_out_sb = 0;       // [20] I32 unified state-bank indices
    uint64_t moe_lat = 0;
    uint64_t moe_act = 0;
    uint64_t moe_ys = 0;
    uint64_t moe_comb = 0;
    uint64_t moe_exp_ids = 0;
    uint64_t moe_cur_layer = 0;
    uint64_t moe_gather_tok = 0;
    uint64_t moe_scatter_pos = 0;
    uint64_t moe_x_sorted = 0;
    uint64_t moe_h_sorted = 0;
    uint64_t moe_a_sorted = 0;
    uint64_t moe_y_sorted = 0;
    uint64_t sh_h1 = 0;
    uint64_t sh_a1 = 0;
    // Commit 1 (Y3): decode-only MoE scratch (overlay tail, disjoint from GDP/MQA/Dense/MoE branches).
    uint64_t dec_moe_gd_f32 = 0;
    uint64_t dec_moe_lat = 0;
    uint64_t dec_moe_grp_i32 = 0;
    uint64_t dec_moe_meta_i32 = 0;
    uint64_t dec_moe_act = 0;
    uint64_t dec_moe_ys = 0;
    uint64_t dec_moe_comb = 0;
    uint64_t dec_sh_h1 = 0;
    uint64_t dec_sh_a1 = 0;
    uint64_t h_final = 0;
    uint64_t logits_lo = 0;        // [B, 131072] F32
    uint64_t logits_hi = 0;        // [B, 131072] F32
    uint64_t logits_full = 0;      // [262144] F32 (single-token contiguous view for argmax)
    uint64_t logits_gather = 0;    // [tp_world, B, V_loc] F32 (only allocated when tp_world > 1)
    uint64_t ar_send = 0;          // [3840, T] BF16 (fused MoE+shared or 3072 mixer/dense partial)
    uint64_t ar_recv = 0;          // [3840, T] BF16 (AllReduce/AG-reduce output buffer)
    uint64_t ag_buf = 0;           // [W, 3840, kMaxBatch] BF16 (AllGather output for T<=8 TP>1)
    uint64_t ag_buf_alt = 0;       // [W, 3840, kMaxVerifyTokens] BF16 (ping-pong AllGather buffer for Zero-RTR)
    uint64_t mtp_tok_ids = 0;      // [kMaxMtpPrefillChunk] I32
    uint64_t mtp_pos0 = 0;         // [kMaxMtpPrefillChunk * 256B] I32 slots
    uint64_t mtp_eh = 0;           // [6144, kMaxMtpPrefillChunk] BF16
    uint64_t mtp_x_m = 0;          // [3072, kMaxMtpPrefillChunk] BF16
    uint64_t mtp_x_mid = 0;        // [3072, kMaxMtpPrefillChunk] BF16
    uint64_t mtp_x_out = 0;        // [3072, kMaxMtpPrefillChunk] BF16
    uint64_t mtp_h_final = 0;      // [3072, kMaxMtpPrefillChunk] BF16
    uint64_t mtp_h_in = 0;         // [3072, kMaxMtpPrefillChunk] BF16
    uint64_t mtp_h_final_f8 = 0;   // [3072, kMaxVerifyTokens] U8 FP8_143 lm_head activation
    uint64_t mtp_h_final_sc = 0;   // [kMaxVerifyTokens] F32 per-row lm_head activation scale
    uint64_t mtp_draft_h = 0;      // [3072] BF16 (drafting depth feedback mh_final)
    uint64_t mtp_trunk_h = 0;      // [kMaxBatch, 3072] BF16 (saved verify trunk h_final)
    uint64_t arg_pv = 0;
    uint64_t arg_pi = 0;
    uint64_t arg_out = 0;
    uint64_t topk_part_val = 0;    // [256, 6, kMaxVerifyTokens] F32 per-partition top-4 values
    uint64_t topk_part_idx = 0;    // [256, 6, kMaxVerifyTokens] I32 per-partition top-4 vocab ids
    uint64_t topk_part_meta = 0;   // [64, 6, kMaxVerifyTokens] F32 (max64(m5), max64(m1), row_xsc)
};

struct M5BlockWeights {
    uint64_t attn_read_logit = 0;
    uint64_t attn_write_logit = 0;
    uint64_t attn_ret_logit = 0;
    uint64_t attn_norm = 0;

    // GDP
    uint64_t gdp_wqkvg = 0;
    uint64_t gdp_wqkvg_sc = 0;
    uint64_t gdp_wdb_pad = 0;  // padded [128, 3072] BF16
    uint64_t gdp_conv = 0;
    uint64_t gdp_a_log = 0;
    uint64_t gdp_dt_bias = 0;
    uint64_t gdp_o_norm = 0;
    uint64_t gdp_wo = 0;

    // Sparse MQA + DSA Indexer
    uint64_t mqa_wqkv = 0;
    uint64_t mqa_wo = 0;
    uint64_t idx_q_norm_w = 0;
    uint64_t idx_q_norm_b = 0;
    uint64_t idx_wq = 0;
    uint64_t idx_wkw = 0;
    uint64_t idx_k_norm_w = 0;
    uint64_t idx_k_norm_b = 0;

    // FFN
    uint64_t ffn_read_logit = 0;
    uint64_t ffn_write_logit = 0;
    uint64_t ffn_ret_logit = 0;
    uint64_t ffn_norm = 0;
    uint64_t ffn_w1 = 0;
    uint64_t ffn_w1_sc = 0;
    uint64_t ffn_w2 = 0;

    // Shortcut MXFP4 MoE
    uint64_t sc_read_logit = 0;
    uint64_t sc_norm = 0;
    uint64_t moe_gate_bf16 = 0;  // cast F32 -> BF16 [512, 3072]
    uint64_t moe_bias = 0;
    uint64_t moe_down = 0;
    uint64_t moe_norm = 0;
    uint64_t moe_up = 0;
    uint64_t moe_w1_wq = 0;
    uint64_t moe_w1_bs = 0;
    uint64_t moe_w2_wq = 0;
    uint64_t moe_w2_bs = 0;
    uint64_t sh_w1 = 0;
    uint64_t sh_w1_sc = 0;
    uint64_t sh_w2 = 0;
};

struct M5MtpWeights {
    uint64_t norm_e = 0;
    uint64_t norm_h = 0;
    uint64_t linear = 0;
    uint64_t norm = 0;
    M5BlockWeights l0{};
};

struct M5MtpStats {
    uint64_t steps = 0;
    uint64_t drafted = 0;
    uint64_t accepted = 0;  // bonus draft tokens accepted (emitted - steps)
};

struct M5MtpTickBreakdown {
    std::vector<std::vector<DirectTickEvent>> draft_events;  // 1..depth vectors (each T=1 draft)
    std::vector<double> draft_host_ms;
    std::vector<DirectTickEvent> verify_events;              // T=4 verify chain
    double verify_host_ms = 0.0;
    std::vector<DirectTickEvent> kvsync_events;              // post-verify sync_mtp_kv_rows (if accept > 1)
    double kvsync_host_ms = 0.0;
    uint32_t accepted_tokens = 0;                            // total emitted (1..4)
    uint32_t dropped_ticks = 0;
};

struct M5SlotState {
    static constexpr int kStateBanks = 5;
    uint32_t pos = 0;
    int state_bank = 0;
    // Wave V2.3: dynamic contiguous extent inside Mistral5Engine::kv_pool_buf_ (0 when idle).
    uint32_t kv_cap = 0;
    uint64_t kv_base = 0;
    // Last trunk h_final [H] BF16 for MTP-3 step-0 drafting
    DeviceBuffer last_h_final;  // BF16 [3072] (allocated when has_mtp)
    std::vector<uint16_t> last_h_host;  // BF16 [3072] host mirror (6 KiB/slot for batched draft packing)
    bool has_last_h = false;
    // NC-4: Host-RAM token history for repetition / presence / frequency penalties (+0 B HBM).
    SamplingPenaltyHistory history;
};

struct M5GdpPatchSet;
struct M5CachedDecodeChain;
struct M5CachedMtpChain;
struct M5CachedMqaTok;
struct M5CachedMqaTokPair;
struct M5CachedDsaTok;
struct M5CachedDsaVerify4;
struct M5CachedDensePf32;
struct M5CachedDsaPf32;
struct M5CachedGdpWy;
struct M5CachedPrefillChain;

// Wave P5.4 + NC-4: per-slot sampling & penalty config for MTP/batched decode (T<=1e-4 => greedy argmax).
struct M5MtpSampleConfig {
    float temperature = 0.0f;  // <= 1e-4f => greedy argmax (zero-download path unless penalized)
    int32_t top_k = 0;         // <= 0 => disabled
    float top_p = 1.0f;        // >= 1.0f => disabled
    uint64_t seed = 0;         // deterministic per-step seed
    int32_t stop_burst_tok = -1;  // >= 0 => burst stops right after emitting this token
    float min_p = 0.0f;        // NC-4: min_p threshold in [0, 1] (applied before top_k & top_p)
    float repetition_penalty = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;

    SamplingPenaltyParams penalty_params() const noexcept {
        return SamplingPenaltyParams{repetition_penalty, presence_penalty, frequency_penalty};
    }
    bool has_penalties() const noexcept { return penalty_params().has_penalties(); }
};

class Mistral5Engine {
public:
    static constexpr uint32_t kMaxBatch = 8;
    static constexpr uint32_t kMaxMtpBatch = 8;
    static constexpr uint32_t kMaxVerifyTokens = 20;
    static constexpr uint32_t kMaxPrefillChunk = 4096;
    static constexpr uint32_t kMaxMtpPrefillChunk = 512;
    static constexpr uint32_t kMaxVlPrefillChunk = 128;
    static constexpr uint32_t kMoeSramMPadMax = 61440;
    static constexpr uint32_t kGdpWySlots = 8;
    static constexpr uint32_t kMqaDsa32Slots = 8;

    Mistral5Engine(const std::string& g2w_path,
                   const std::string& mme_desc_dir,
                   int module_id = 0,
                   uint32_t max_slots = 8,
                   uint32_t kv_cap = 32768,
                   const std::string& tpc_obj_dir = "",
                   int tp_rank = 0,
                   int tp_world = 1,
                   ShmCoord* coord = nullptr,
                   CommOptions comm_opts = {},
                   uint32_t draft_vocab_limit = 0u);
    ~Mistral5Engine();
    Mistral5Engine(const Mistral5Engine&) = delete;
    Mistral5Engine& operator=(const Mistral5Engine&) = delete;

    const Mistral5Config& config() const noexcept { return cfg_; }
    // Wave P4.1: DirectRuntime handles for in-process HPU vision encoding (strictly single-threaded!).
    Device& device() noexcept { return *dev_; }
    Stream& stream() noexcept { return *stream_; }
    DirectRuntime& direct_runtime() noexcept { return *rt_; }
    uint32_t max_slots() const noexcept { return max_slots_; }
    uint32_t kv_cap() const noexcept { return kv_cap_; }
    int tp_rank() const noexcept { return tp_rank_; }
    int tp_world() const noexcept { return tp_world_; }
    bool comm_is_native() const noexcept {
        return comm_ && tp_world_ > 1 && comm_->backend_kind() == CommBackendKind::Native;
    }
    const char* comm_backend_name() const noexcept {
        if (!comm_ || tp_world_ <= 1) return "single";
        return comm_is_native() ? "native" : "hcl";
    }
    CommStats comm_stats() const noexcept {
        return comm_ ? comm_->comm_stats() : CommStats{};
    }
    uint32_t slot_position(uint32_t slot) const;
    bool slot_mtp_ready(uint32_t slot) const noexcept;
    bool can_admit_slot_tokens(uint32_t min_tokens) const noexcept;
    HbmBudgetSnapshot hbm_budget() const;

    bool has_mtp() const noexcept { return has_mtp_; }
    uint32_t mtp_depth() const noexcept { return has_mtp_ ? cfg_.mtp_depth : 0u; }
    uint32_t draft_vocab() const noexcept { return draft_vocab_; }
    M5MtpStats mtp_stats() const noexcept { return mtp_stats_; }

    // 50 MHz DEVICE_TICK hardware profiler pass-throughs (0 overhead when disabled).
    void enable_device_tick_profiler(uint32_t max_slots = 98304u);
    bool device_tick_enabled() const;
    double device_tick_mhz() const;
    void set_device_tick_mhz(double mhz);
    void reset_device_tick_buffer();
    uint32_t device_tick_dropped() const;
    std::vector<DirectTickEvent> collect_device_ticks();

    void set_prefill_tick_capture(bool enable);
    const std::vector<DirectTickEvent>& last_pf_tick_events() const;
    double last_pf_tick_chunk_ms() const;
    uint32_t last_pf_tick_chunk_T() const;
    uint32_t last_pf_tick_chunk_pos0() const;

    // Opt-in host timing stats for Rolling-SRAM MoE (zero overhead when disabled).
    struct M5SramMoeHostStats {
        bool enabled = false;
        uint64_t d2h_calls = 0;
        uint64_t d2h_us = 0;
        uint64_t d2h_bytes = 0;
        uint64_t prep_calls = 0;
        uint64_t prep_us = 0;
        uint64_t prep_dyn_us = 0;
        uint64_t prep_overlapped_calls = 0;
        uint64_t commit_calls = 0;
        uint64_t commit_us = 0;
        uint64_t pdma_memcpy_us = 0;
        uint64_t pdma_submit_wait_us = 0;
        uint64_t pdma_host_bytes = 0;
        uint64_t pdma_devva_bytes = 0;
        uint64_t pdma_dirty_bytes = 0;
        uint64_t pdma_max_xfers = 0;
        int last_cpu = -1;
        uint32_t max_n_act = 0;
        uint32_t max_m_pad = 0;
        uint32_t max_waves = 0;
    };
    void set_sram_moe_host_stats_enabled(bool enable) noexcept {
        sram_host_stats_.enabled = enable;
        if (rt_) rt_->set_pdma_scatter_stats_enabled(enable);
    }
    void reset_sram_moe_host_stats() noexcept {
        const bool en = sram_host_stats_.enabled;
        sram_host_stats_ = M5SramMoeHostStats{};
        sram_host_stats_.enabled = en;
        if (rt_) rt_->reset_pdma_scatter_stats();
    }
    const M5SramMoeHostStats& sram_moe_host_stats() const noexcept { return sram_host_stats_; }

    void reset_slot(uint32_t slot);
    // NC-4: Seed host-side penalty history after a prefix-cache restore (+0 B HBM).
    void reset_slot_prompt_history(uint32_t slot, std::span<const int32_t> prompt_tokens);

    // Wave P4.2: Content-hashed prefix cache snapshot/restore API (strict MTP row-index invariant).
    M5PrefixLayout prefix_layout() const noexcept;
    void export_kv_blocks(uint32_t slot,
                          const std::vector<uint32_t>& block_indices,
                          const std::vector<uint8_t*>& dst_blocks,
                          const std::vector<uint64_t>* dst_dev_vas = nullptr);
    void import_kv_blocks(uint32_t slot,
                          uint32_t start_block,
                          const std::vector<const uint8_t*>& src_blocks,
                          const std::vector<uint64_t>* src_dev_vas = nullptr);
    void export_boundary_state(uint32_t slot, M5BoundarySnapshot& out);
    void import_boundary_state(uint32_t slot, const M5BoundarySnapshot& snap);

    // Prefill tokens into `slot` (supports arbitrary prompt length via {128,32,8,4,2,1} chunking).
    // If out_next != nullptr, returns greedy argmax token ID of the last prompt token.
    // If out_logits != nullptr, fills [vocab] F32 logits of the last prompt token.
    // If dump != nullptr, records per-block stream traces, h_final, and last_logits.
    void prefill_slot(uint32_t slot,
                      std::span<const int32_t> tokens,
                      int32_t* out_next = nullptr,
                      std::vector<float>* out_logits = nullptr,
                      M5BlockDump* dump = nullptr,
                      std::span<const VlSpan> vl_spans = {},
                      std::vector<PromptTokenLogprob>* out_prompt_logprobs = nullptr,
                      bool compute_prompt_logprobs_all_ranks = false);

    // True batched multi-slot decode: B in [1..8] active slots in ONE Direct-SCAL forward pass.
    // Shared batched MMEs + WideRes + MoE + LM head across all B slots; per-slot GDP & MQA inside the plan.
    // If out_logits_batch != nullptr, fills [B * vocab] F32 logits.
    void decode_batch(std::span<const uint32_t> slots,
                      std::span<const int32_t> tokens,
                      std::vector<int32_t>* out_next,
                      std::vector<float>* out_logits_batch = nullptr);

    // Wave M5-P0.2: batched decode with on-device top-K certificate sampling (zero full-logits download).
    void decode_batch_sampled(std::span<const uint32_t> slots,
                              std::span<const int32_t> tokens,
                              std::span<const M5MtpSampleConfig> sample_cfgs,
                              std::vector<int32_t>& out_next);

    // Stage M3: Evaluate MTP-1 logits on `prompt_ids` followed by `pred0` (Golden Oracle parity check).
    void eval_mtp1_oracle(std::span<const int32_t> prompt_ids,
                          int32_t pred0,
                          std::vector<float>& out_mtp1_logits);

    // Stage M3: Single-slot greedy MTP-3 speculative decode step (1..1+depth verified tokens).
    // Guarantees 100% token-for-token exact greedy match with non-MTP decode_batch.
    void decode_mtp_step(uint32_t slot,
                         int32_t last_tok,
                         uint32_t max_new_tokens,
                         std::vector<int32_t>& out_tokens,
                         uint32_t* out_drafted = nullptr,
                         uint32_t* out_accepted = nullptr,
                         M5MtpTickBreakdown* out_ticks = nullptr,
                         uint32_t max_draft_depth = 3u,
                         const M5MtpSampleConfig* sample_cfg = nullptr);

    // Batched greedy MTP-3 speculative decode for B in [1..kMaxMtpBatch] slots.
    void decode_mtp_batch(std::span<const uint32_t> slots,
                          std::span<const int32_t> last_toks,
                          std::span<const uint32_t> max_new_tokens,
                          std::vector<std::vector<int32_t>>& out_tokens_batch,
                          uint32_t* out_drafted = nullptr,
                          uint32_t* out_accepted = nullptr,
                          uint32_t max_draft_depth = 3u,
                          std::span<const M5MtpSampleConfig> sample_cfgs = {});

    // Wave P5.4: batched short-prompt prefill (len <= 256) in ONE cached verify chain stream.
    // Resets each slot internally; out_next_batch / out_logits_batch are index-parallel to `slots`.
    void prefill_short_batch(std::span<const uint32_t> slots,
                             const std::vector<std::span<const int32_t>>& tokens_batch,
                             std::span<const uint8_t> want_logits_mask,
                             std::vector<int32_t>* out_next_batch,
                             std::vector<std::vector<float>>* out_logits_batch = nullptr);

    // Wave P2.1 L1 silicon parity test for multi-TPC top-2048 & >65536 causal masking.
    bool test_topk();

    // Wave P2.3 L1 silicon parity test & T=128 benchmark for Rolling-SRAM BF16 MXFP4 MoE.
    bool test_sram_moe();

    // Wave P5.2 L1 silicon parity test & benchmark for chunk16 WY MME Prefill GDP.
    bool test_gdp_wy();

    // Wave P5.4 L1/L2 parity & benchmark: Leviathan T>0 MTP, adaptive gamma(B), prefill_short_batch.
    bool test_p54();

    // Wave M5-P0.2 L1 silicon parity test: on-device top-K certificate sampling primitives.
    bool test_p02();

private:
    void compute_chunk_prompt_logprobs(uint32_t score_n,
                                       const int32_t* targets,
                                       std::vector<PromptTokenLogprob>* out);
    const MmeTemplate& require_mme(const std::string& name) const;
    uint32_t mqa_kv_bucket(uint32_t avail) const noexcept;
    std::vector<uint32_t> idx_chunks_for(uint32_t avail) const;

    uint32_t slot_kv_cap(uint32_t slot) const noexcept;
    uint32_t padded_kv_target_tokens(uint32_t min_tokens) const noexcept;
    void ensure_slot_kv_cap(uint32_t slot, uint32_t min_tokens);
    uint32_t gdp_heads_loc() const noexcept { return cfg_.gdp_heads / uint32_t(tp_world_); }
    uint32_t gdp_q_dim_loc() const noexcept { return gdp_heads_loc() * cfg_.gdp_k_dim; }
    uint32_t gdp_k_dim_tot_loc() const noexcept { return gdp_heads_loc() * cfg_.gdp_householder * cfg_.gdp_k_dim; }
    uint32_t gdp_v_dim_tot_loc() const noexcept { return gdp_heads_loc() * cfg_.gdp_householder * cfg_.gdp_v_dim; }
    uint32_t gdp_conv_dim_loc() const noexcept { return gdp_q_dim_loc() + gdp_k_dim_tot_loc() + gdp_v_dim_tot_loc(); }
    uint32_t gdp_qkvg_loc() const noexcept { return gdp_conv_dim_loc() + gdp_out_dim_loc(); }
    uint32_t gdp_out_dim_loc() const noexcept { return gdp_heads_loc() * cfg_.gdp_v_dim; }
    uint32_t mqa_heads_loc() const noexcept { return cfg_.heads / uint32_t(tp_world_); }
    uint32_t mqa_q_loc() const noexcept { return mqa_heads_loc() * cfg_.head_dim; }
    uint32_t mqa_qkv_loc() const noexcept { return mqa_q_loc() + 2u * cfg_.kv_heads * cfg_.head_dim; }
    uint32_t dense_inter_loc() const noexcept { return cfg_.dense_inter / uint32_t(tp_world_); }
    uint32_t moe_inter_loc() const noexcept { return cfg_.moe_inter / uint32_t(tp_world_); }
    uint32_t shared_inter_loc() const noexcept { return cfg_.shared_inter / uint32_t(tp_world_); }
    uint32_t vocab_loc() const noexcept { return cfg_.vocab / uint32_t(tp_world_); }

    uint32_t num_state_banks() const noexcept { return (max_slots_ + 1u) * M5SlotState::kStateBanks; }
    uint32_t sb_index(uint32_t slot, int bank) const noexcept {
        return slot * M5SlotState::kStateBanks + uint32_t(bank);
    }
    uint64_t conv_pool_layer_addr(uint32_t gdp_idx) const;
    uint64_t ssm_pool_layer_addr(uint32_t gdp_idx) const;
    uint64_t conv_slice_addr(uint32_t slot, int side, uint32_t gdp_idx) const;
    uint64_t ssm_slice_addr(uint32_t slot, int side, uint32_t gdp_idx) const;
    uint64_t k_slice_addr(uint32_t slot, uint32_t mqa_idx) const;
    uint64_t v_slice_addr(uint32_t slot, uint32_t mqa_idx) const;
    uint64_t ik_slice_addr(uint32_t slot, uint32_t mqa_idx) const;

    void init_derived_weights();
    void load_tpc_and_mme(const std::string& tpc_obj_dir, const std::string& mme_desc_dir);
    void alloc_scratch_and_slots();

    struct TpSegment {
        std::vector<DirectPlan*> plans;
        uint64_t ar_send_addr = 0;
        uint64_t ar_recv_addr = 0;
        size_t ar_elems = 0;
        bool use_ag = false;
        uint64_t ag_buf = 0;
    };
    void run_tp_segments(const std::vector<TpSegment>& segs);
    void run_tp_segments_with_host_work(const std::vector<TpSegment>& segs,
                                        const std::function<void()>& host_work);
    void merge_distributed_argmax(uint32_t n_real, std::vector<int32_t>& out_next);

    void run_forward_chunk(std::span<const uint32_t> slot_per_tok,
                           std::span<const int32_t> tokens,
                           bool is_single_slot,
                           bool want_logits,
                           bool want_argmax,
                           int32_t* out_argmax,
                           std::vector<float>* out_logits,
                           M5BlockDump* dump,
                           bool want_h_final = false,
                           bool want_all_argmax = false,
                           std::vector<int32_t>* out_all_argmax = nullptr,
                           bool defer_slot_advance = false,
                           const uint16_t* chunk_vl_emb = nullptr,
                           const int32_t* chunk_vl_idx = nullptr,
                           uint32_t chunk_vl_rows = 0);

    void run_mtp_forward_chunk(uint32_t slot,
                               std::span<const int32_t> tokens,
                               uint64_t h_in_addr,
                               uint32_t mtp_pos0,
                               bool want_logits,
                               bool want_argmax,
                               int32_t* out_argmax,
                               std::vector<float>* out_logits,
                               uint64_t out_mh_final_addr);

    void sync_mtp_kv_rows(uint32_t slot,
                          std::span<const int32_t> tokens,
                          const uint16_t* h_in_bf16,
                          uint32_t mtp_pos0);

    void sync_mtp_kv_chunk_device(uint32_t slot,
                                  std::span<const int32_t> tokens,
                                  uint64_t h_in_dev_addr,
                                  uint32_t mtp_pos0);

    const M5BlockWeights& mqa_layer_weights(uint32_t mi) const noexcept;
    uint32_t mtp_mqa_idx() const noexcept { return n_mqa_; }
    uint32_t n_mqa_total() const noexcept { return n_mqa_ + (has_mtp_ ? 1u : 0u); }

    // Prepared Decode & MTP Plan Caches (zero per-step prepare()).
    std::unique_ptr<M5CachedDecodeChain> build_decode_chain(uint32_t T, uint32_t k_steps);
    void populate_gdp_post_plans(M5CachedDecodeChain& cc, uint32_t k_steps);
    M5CachedDecodeChain& ensure_decode_chain(uint32_t T);
    M5CachedDecodeChain& ensure_verify_chain(uint32_t B, uint32_t k_steps = 4u);
    M5CachedMtpChain& ensure_mtp_chain(uint32_t T);
    M5CachedMqaTok& ensure_mqa_tok_plan(uint32_t mi, uint32_t t, uint32_t Sb);
    M5CachedMqaTokPair& ensure_mqa_tok_pair_plan(uint32_t mi, uint32_t pair_slot, uint32_t Sb);
    void emit_mqa_tok_range(uint32_t mi,
                            uint32_t t_begin, uint32_t t_end,
                            std::span<const uint32_t> slots_arr,
                            std::span<const uint32_t> pos_arr,
                            uint32_t& pair_slot,
                            std::vector<DirectPlan*>& cur_seg,
                            std::vector<TpSegment>& segs);
    void emit_mqa_tok_dsa(uint32_t sl, uint32_t mi, uint32_t t, uint32_t pos,
                          std::vector<DirectPlan*>& cur_seg, std::vector<TpSegment>& segs);
    void emit_mqa_verify4_dsa(uint32_t sl, uint32_t mi, uint32_t t_base, uint32_t pos0,
                              std::vector<DirectPlan*>& cur_seg, std::vector<TpSegment>& segs);
    std::unique_ptr<M5CachedPrefillChain> build_prefill_chain(uint32_t T);
    M5CachedPrefillChain& ensure_prefill_chain(uint32_t T);
    void ensure_sram_moe_plans();
    struct SramMoePrepared {
        uint32_t b = 0;
        int32_t moe_layer = 0;
        int ti = 0;
        size_t bi = 0;
        uint32_t n_chunks = 0;
        uint32_t M_pad = 0;
    };
    bool prepare_sram_moe_host(uint32_t b, uint32_t T, const int32_t* top_idx_ptr,
                               uint32_t T_valid, SramMoePrepared& out);
    void commit_sram_moe_device(const SramMoePrepared& prep, std::vector<DirectPlan*>& cur_seg);
    void run_sram_moe_layer(uint32_t b, uint32_t T,
                            std::vector<DirectPlan*>& cur_seg,
                            std::vector<TpSegment>& tp_segs,
                            const int32_t* host_top_idx_override = nullptr,
                            uint32_t T_valid = 0u);
    void run_cached_prefill_chunk(uint32_t sl,
                                  std::span<const int32_t> tokens,
                                  bool want_argmax,
                                  int32_t* out_argmax,
                                  bool want_h_final,
                                  uint32_t T_pad = 0u,
                                  bool want_logits = false,
                                  std::vector<float>* out_logits = nullptr);
    void run_cached_decode(std::span<const uint32_t> slots_pad,
                           std::span<const int32_t> tokens_pad,
                           uint32_t n_real,
                           std::vector<int32_t>* out_next,
                           std::vector<float>* out_logits_batch);
    void run_cached_mtp_batch(std::span<const uint32_t> slots_pad,
                              std::span<const int32_t> tokens_pad,
                              std::span<const uint32_t> pos_pad,
                              uint32_t n_real,
                              uint64_t h_in_addr,
                              bool want_argmax,
                              std::vector<int32_t>* out_argmax_vec,
                              uint64_t out_mh_final_addr,
                              std::vector<float>* out_logits_vec = nullptr,
                              std::vector<M5TopKCert>* out_certs = nullptr);
    void download_batch_logits(uint32_t T_chain, uint32_t n_real, std::vector<float>& out_logits,
                               uint32_t vocab_override = 0u);
    uint32_t topk_part_count_for(uint32_t T) const noexcept;
    void emit_logits_topk_stages(PlanBuilder& pb, uint32_t T, bool use_wsc, uint64_t x_sc_addr,
                                 SobHandle wait_sob, SobHandle sig_sob, uint32_t vocab_override = 0u);
    void download_topk_certs(uint32_t T_chain, uint32_t n_real, std::vector<M5TopKCert>& out_certs);
    void extract_argmax_from_topk(uint32_t T_chain, uint32_t n_real, std::vector<int32_t>& out_toks);
    void run_cached_mtp_step(uint32_t slot,
                             std::span<const int32_t> tokens,
                             uint64_t h_in_addr,
                             uint32_t mtp_pos0,
                             bool want_argmax,
                             int32_t* out_argmax,
                             uint64_t out_mh_final_addr);
    void run_cached_verify(uint32_t slot,
                           std::span<const int32_t> ver_toks_pad,
                           uint32_t n_ver,
                           std::vector<int32_t>& out_targets,
                           uint32_t k_steps = 4u,
                           std::vector<float>* out_logits = nullptr,
                           std::vector<M5TopKCert>* out_certs = nullptr);
    void run_cached_verify_batch(std::span<const uint32_t> slots_ver,
                                 std::span<const int32_t> ver_toks_pad,
                                 std::span<const uint32_t> pos_ver,
                                 std::span<const int32_t> in_sb,
                                 std::span<const int32_t> out_sb,
                                 uint32_t B_ver,
                                 uint32_t n_real_toks,
                                 std::vector<int32_t>& out_targets,
                                 uint32_t k_steps = 4u,
                                 std::vector<float>* out_logits = nullptr,
                                 std::vector<M5TopKCert>* out_certs = nullptr);

    std::unique_ptr<Device> dev_;
    std::unique_ptr<Stream> stream_;
    std::unique_ptr<DirectRuntime> rt_;
    std::unique_ptr<ops::VliwKernelCache> vliw_cache_;
    // Destroy comm_ BEFORE rt_/stream_/dev_!
    std::unique_ptr<EpCommunicator> comm_;
    std::unique_ptr<WeightPack> pack_;
    Mistral5Config cfg_;

    int tp_rank_ = 0;
    int tp_world_ = 1;
    ShmCoord* coord_ = nullptr;
    CommOptions comm_opts_{};
    uint32_t max_slots_ = 8;
    uint32_t kv_cap_ = 32768;
    uint32_t draft_vocab_limit_ = 0;
    uint32_t draft_vocab_ = 0;
    uint32_t dummy_slot_ = 0;
    uint32_t draft_vocab_loc() const noexcept { return draft_vocab_ / uint32_t(tp_world_); }
    uint32_t n_gdp_ = 0;
    uint32_t n_mqa_ = 0;
    bool has_mtp_ = false;
    M5MtpStats mtp_stats_{};
    std::vector<int> gdp_idx_;
    std::vector<int> mqa_idx_;
    std::vector<uint32_t> moe_blocks_;
    std::vector<int> moe_layer_idx_;
    M5PackedMoe3dLayout moe_3d_layout_{};

    uint64_t embed_w_ = 0;
    uint64_t readout_logit_ = 0;
    uint64_t final_norm_w_ = 0;
    uint64_t lm_head_w_ = 0;
    std::vector<M5BlockWeights> bw_;
    M5MtpWeights mtp_{};
    DeviceBuffer derived_w_buf_;  // padded gdp.wdb + cast moe.gate BF16 + TP-sliced packed weights
    DeviceBuffer scratch_buf_;
    DeviceBuffer gdp_conv_pool_;  // BF16 [n_gdp, num_sb, 3, gconv_loc] unified layer-outermost pool
    DeviceBuffer gdp_ssm_pool_;   // F32  [n_gdp, num_sb, gh_loc, 64, 128] unified layer-outermost pool
    // Wave V2.3: shared Layer-2 dynamic PagedKvBlockPool backing all active slots (unlocks 8x1M on TP4!).
    DeviceBuffer dummy_k_buf_;
    DeviceBuffer dummy_v_buf_;
    DeviceBuffer dummy_ik_buf_;
    DeviceBuffer kv_pool_buf_;
    PagedKvBlockPool kv_pool_;
    M5ScratchAddrs sc_{};
    std::vector<M5SlotState> slots_;

    M5KernelSet k_{};
    std::unordered_map<std::string, MmeTemplate> mme_;
    HbmBudgetSnapshot hbm_{};

    std::array<std::unique_ptr<M5CachedDecodeChain>, 4> decode_chains_;
    std::unique_ptr<M5CachedDecodeChain> verify_large_chain_; // B in {4,5} (T=16/20), single-slot evicting
    std::array<std::unique_ptr<M5CachedMtpChain>, 4> mtp_chains_;
    std::array<std::unique_ptr<M5CachedMqaTok>, 9 * 4 * 4 + 9 * (kMaxVerifyTokens - 4)> mqa_tok_cache_;
    std::array<std::unique_ptr<M5CachedMqaTokPair>, 9 * 2 * 4 + 9 * (kMaxVerifyTokens / 2 - 2)> mqa_tok_pair_cache_;
    std::unique_ptr<M5CachedDsaTok> dsa_tok_shared_;
    std::unique_ptr<M5CachedDsaVerify4> dsa_verify4_shared_;
    std::array<std::unique_ptr<M5CachedPrefillChain>, 4> prefill_chains_;  // [0]=128, [1]=512, [2]=2048, [3]=4096

    // Wave P2.3 + Lane B11: Rolling-SRAM BF16 MXFP4 MoE ping-pong engine backed by
    // a single contiguous 28-layer 3D trunk WeightPack tensor (0 B w1/w2 dirty, 1 shared plan pair).
    struct M5SramChunkPlan {
        uint32_t wave_base = 0;
        uint32_t wave_cnt = 0;
        uint32_t stage_base = 0;
        std::unique_ptr<DirectPlan> plan;
    };
    bool sram_moe_ready_ = false;
    uint32_t sram_moe_W_ = 0;
    uint64_t sram_moe_exp_bytes_ = 0;
    uint64_t sram_moe_buf_[2] = {0, 0};
    std::unique_ptr<DirectDynMmeSet> sram_moe_dyn_;
    std::vector<M5SramChunkPlan> sram_w1_plans_;  // [ci]: stage_base=ci*43, 43 waves (shared across all 28 MoE layers)
    std::vector<M5SramChunkPlan> sram_w2_plans_;  // [ci]: stage_base=(n_chunk_plans+ci)*43, 43 waves (shared across all 28 MoE layers)
    std::vector<uint32_t> sram_mpad_buckets_;
    struct M5SramHostScratch {
        int32_t cur_layer_idx = 0;
        std::vector<int32_t> top_idx_host;
        std::array<uint32_t, 512> counts{};
        std::array<uint32_t, 513> offsets{};
        std::array<uint32_t, 512> cur_fill{};
        std::vector<uint32_t> act_exps;
        std::vector<uint32_t> csr_tok;
        std::vector<uint32_t> csr_pos;
        struct TileJob {
            uint32_t exp_pos = 0;
            uint32_t row_off = 0;
            uint32_t m_tile = 0;
        };
        std::vector<TileJob> tiles;
        std::vector<int32_t> gather_tok;
        std::vector<int32_t> scatter_pos;
        std::vector<uint32_t> exp_tile_head;
        std::vector<uint32_t> exp_tile_next;
        std::vector<uint32_t> exp_load;
        std::vector<uint32_t> order;
        std::vector<uint32_t> wave_load;
        std::vector<uint32_t> wave_exp_off;
        std::vector<uint32_t> wave_exp_cnt;
        std::vector<int32_t> all_exp_ids;
        struct SortJob {
            uint32_t m_tile = 0;
            DirectMmeJob job{};
        };
        std::vector<DirectMmeJob> jobs_w;
        std::vector<SortJob> sjobs;
    };
    M5SramHostScratch sram_host_;
    std::vector<std::unique_ptr<DirectPlan>> sram_gather_plans_;
    std::unique_ptr<DirectPlan> sram_relu2_plan_;
    SrfPatchHandle sram_relu2_h_rtot_{};
    std::array<std::unique_ptr<DirectPlan>, 4> sram_scatter_plans_;  // [0]=128, [1]=512, [2]=2048, [3]=4096
    std::array<AddrPatchHandle, 4> sram_scatter_h_norm_{};
    // Shared 4-sub-slot MQA prefill caches reused across T=128 and T=512 (keeps code_pool < 65 MiB).
    std::array<std::array<std::unique_ptr<M5CachedDensePf32>, 4>, 4> mqa_dense32_plans_;
    std::array<std::unique_ptr<M5CachedDsaPf32>, kMqaDsa32Slots> mqa_dsa32_shared_;
    // Wave P5.2: Shared 2-slot ping-pong WY MME Prefill GDP plans ([0]=T128, [1]=T512).
    std::array<std::array<std::unique_ptr<M5CachedGdpWy>, kGdpWySlots>, 2> gdp_wy_shared_;
    M5CachedGdpWy& ensure_gdp_wy_slot(uint32_t T, uint32_t slot);

    // Wave M5-P0.2: on-device sampling plan caches (MTP KV row sync + trunk h commit).
    struct M5CachedMtpKvSync {
        uint32_t csz = 0;
        std::unique_ptr<DirectPlan> plan;
        AddrPatchHandle h_h_in, h_k, h_v, h_ik;
    };
    struct M5CachedCommitH {
        std::unique_ptr<DirectPlan> plan;
        AddrPatchHandle h_src, h_dst;
    };
    uint64_t lm_head_f8_w_ = 0;
    uint64_t lm_head_f8_sc_ = 0;
    std::vector<float> lm_head_f8_sc_host_;
    std::array<std::unique_ptr<M5CachedMtpKvSync>, 8> mtp_kvsync_plans_;
    std::array<std::unique_ptr<M5CachedCommitH>, kMaxMtpBatch> commit_h_plans_;
    M5CachedMtpKvSync& ensure_mtp_kvsync_plan(uint32_t csz);
    M5CachedCommitH& ensure_commit_h_plan(uint32_t slot_idx);

    // Wave V2.2: Autonomous LRU + pin-safe SCAL code_pool reclamation (soft 65 MiB / hard 75 MiB).
    enum M5PlanGroup : uint32_t {
        kGrpDecode0 = 0,
        kGrpDecode1 = 1,
        kGrpDecode2 = 2,
        kGrpDecode3 = 3,
        kGrpVerifyLarge = 4,
        kGrpMtp0 = 5,
        kGrpMtp1 = 6,
        kGrpMtp2 = 7,
        kGrpMtp3 = 8,
        kGrpPrefill0 = 9,
        kGrpPrefill1 = 10,
        kGrpPrefill2 = 11,
        kGrpPrefill3 = 12,
        kGrpMqaTok = 13,
        kGrpDsaTok = 14,
        kGrpDsaVerify4 = 15,
        kGrpMqaDense32 = 16,
        kGrpMqaDsa32 = 17,
        kGrpGdpWy0 = 18,
        kGrpGdpWy1 = 19,
        kGrpMtpKvSync = 20,
        kGrpCount = 21
    };
    static constexpr uint32_t grp_bit(M5PlanGroup g) noexcept { return 1u << static_cast<uint32_t>(g); }
    static constexpr uint32_t grp_bit_idx(uint32_t g) noexcept { return 1u << g; }
    struct ScopedM5PlanPin {
        Mistral5Engine* eng = nullptr;
        uint32_t added_bits = 0u;
        ScopedM5PlanPin(Mistral5Engine* e, uint32_t mask) noexcept : eng(e) {
            if (!eng) return;
            added_bits = mask & ~eng->active_plan_pin_mask_;
            eng->active_plan_pin_mask_ |= mask;
            const uint64_t stamp = ++eng->plan_lru_clock_;
            for (uint32_t g = 0u; g < kGrpCount; ++g) {
                if (mask & (1u << g)) eng->plan_group_lru_[g] = stamp;
            }
        }
        ~ScopedM5PlanPin() noexcept {
            if (eng) eng->active_plan_pin_mask_ &= ~added_bits;
        }
        ScopedM5PlanPin(const ScopedM5PlanPin&) = delete;
        ScopedM5PlanPin& operator=(const ScopedM5PlanPin&) = delete;
    };
    bool plan_group_populated(uint32_t g) const noexcept;
    bool plan_group_inflight(uint32_t g) const noexcept;
    void evict_plan_group(uint32_t g);
    uint64_t reclaim_cached_plans(uint64_t bytes_needed, bool hard, uint64_t* out_evicted);

    uint32_t active_plan_pin_mask_ = 0u;
    uint64_t plan_lru_clock_ = 0ull;
    std::array<uint64_t, kGrpCount> plan_group_lru_{};
    // Declared AFTER plan caches and explicitly reset first in ~Mistral5Engine().
    DirectCodePoolAllocator::ReclaimerGuard code_pool_reclaimer_;

    bool pf_tick_capture_armed_ = false;
    std::vector<DirectTickEvent> last_pf_tick_events_;
    double last_pf_tick_chunk_ms_ = 0.0;
    uint32_t last_pf_tick_chunk_T_ = 0;
    uint32_t last_pf_tick_chunk_pos0_ = 0;
    M5SramMoeHostStats sram_host_stats_{};

    // Wave P5.4: persistent host scratch buffers (zero per-step mmap/munmap page faults).
    std::vector<float> host_logits_gat_;
    std::vector<float> host_logits_lo_;
    std::vector<float> host_logits_hi_;
    std::vector<float> host_draft_logits_;
    std::vector<float> host_ver_logits_;
    std::vector<std::pair<float, int32_t>> host_probs_buf_;
    // Wave M5-P0.2: persistent host scratch for top-K certificate downloads (zero per-step allocation).
    std::vector<float> host_topk_val_;
    std::vector<int32_t> host_topk_idx_;
    std::vector<float> host_topk_meta_;
};

struct M5GdpPatchSet {
    std::array<AddrPatchHandle, Mistral5Engine::kMaxBatch> conv_in{};
    std::array<AddrPatchHandle, Mistral5Engine::kMaxBatch> conv_out{};
    std::array<AddrPatchHandle, Mistral5Engine::kMaxBatch> ssm_in{};
    std::array<AddrPatchHandle, Mistral5Engine::kMaxBatch> ssm_out{};
};

struct M5CachedDecodeChain {
    uint32_t T = 0;
    bool gdp_decode_ready = false;
    bool gdp_verify_ready = false;
    bool gdp_verify_k2_ready = false;
    std::vector<uint64_t> block_s_in;
    std::vector<uint64_t> block_s_mid;
    std::vector<uint64_t> mix_ag_buf;                          // size cfg_.blocks (TP>1: ping-pong AG buffer addr for mixer)
    std::vector<uint64_t> ffn_ag_buf;                          // size cfg_.blocks (TP>1: ping-pong AG buffer addr for FFN)
    std::unique_ptr<DirectPlan> embed;
    std::vector<std::unique_ptr<DirectPlan>> pre_plans;      // size cfg_.blocks
    std::vector<std::unique_ptr<DirectPlan>> post_mix_plans;    // size cfg_.blocks (TP1: includes wide_write; TP>1: ends at upd_a)
    std::vector<std::unique_ptr<DirectPlan>> gdp_verify_post_plans; // size cfg_.blocks (k_steps=4 GDP post plans; MQA null)
    std::vector<std::unique_ptr<DirectPlan>> gdp_verify_k2_post_plans; // size cfg_.blocks (k_steps=2 GDP post plans; MQA null)
    std::vector<std::unique_ptr<DirectPlan>> post_mix_ar_plans; // size cfg_.blocks (TP>1: tp_ag_wide_write after mixer AR)
    std::vector<std::unique_ptr<DirectPlan>> ffn_plans;         // size cfg_.blocks (nullptr for None; TP>1: ends at upd_a or ar_send)
    std::vector<std::unique_ptr<DirectPlan>> ffn_post_ar_plans; // size cfg_.blocks (TP>1: Dense tp_ag_wide_write or MoE unpack+up+add+write)
    std::vector<std::unique_ptr<DirectPlan>> lmhead_plans;      // wide_read_norm + lmhead + chunked argmax (<=4 rows/plan for T>8)
};

struct M5CachedMtpChain {
    uint32_t T = 0;
    std::unique_ptr<DirectPlan> pre_plan;
    AddrPatchHandle h_h_in{};
    std::unique_ptr<DirectPlan> mqa_wo_plan;
    std::unique_ptr<DirectPlan> mqa_post_ar_plan;
    std::unique_ptr<DirectPlan> moe_plan;
    std::unique_ptr<DirectPlan> moe_post_ar_plan;
    AddrPatchHandle h_mh_out{};
    std::unique_ptr<DirectPlan> lmhead_plan;
    AddrPatchHandle h_lm_in_lo{};
    AddrPatchHandle h_lm_in_hi{};
};

struct M5CachedMqaTok {
    uint32_t sb = 0;
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_k{};
    AddrPatchHandle h_v{};
    AddrPatchHandle h_ik{};
};

// G6-A: 2-token paired dense MQA plan (Dual-MME mme_pair QK/PV + overlapped TPC layernorm).
struct M5CachedMqaTokPair {
    uint32_t sb = 0;
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_qkv0{}, h_pos0{}, h_q0{}, h_k0{}, h_v0{}, h_ikw0{}, h_ik0{}, h_o0{};
    AddrPatchHandle h_qkv1{}, h_pos1{}, h_q1{}, h_k1{}, h_v1{}, h_ikw1{}, h_ik1{}, h_o1{};
};

struct M5CachedDsaTok {
    uint32_t chunks_sig = 0;
    std::vector<std::unique_ptr<DirectPlan>> plans;
    // Plan-0 handles
    AddrPatchHandle h_qkv{}, h_pos_0{}, h_q_0{}, h_k_0{}, h_v_0{};
    AddrPatchHandle h_ikw_0{}, h_kn_w{}, h_kn_b{}, h_ik_0{};
    AddrPatchHandle h_x_attn{}, h_qn_w{}, h_qn_b{}, h_wq{};
    // Per-plan idx_score handles (parallel to `plans`, invalid {} when a plan has no idx_score)
    std::vector<AddrPatchHandle> h_ikw_plan;
    std::vector<AddrPatchHandle> h_pos_plan;
    // Per-chunk IK handles
    std::vector<AddrPatchHandle> h_ik_chunks;
    std::vector<size_t> h_ik_plan_idx;
    // Tail plan handles (on plans.back())
    AddrPatchHandle h_k_tail{}, h_v_tail{}, h_q_tail{}, h_pos_tail{}, h_o_tail{};
};

// Wave P5.1: 4-token DSA verify plan cache (mirrors M5CachedDsaTok; per-token Q/O tails).
struct M5CachedDsaVerify4 {
    uint32_t chunks_sig = 0;
    std::vector<std::unique_ptr<DirectPlan>> plans;
    // Plan-0 handles
    AddrPatchHandle h_qkv{}, h_pos_0{}, h_q_0{}, h_k_0{}, h_v_0{};
    AddrPatchHandle h_ikw_0{}, h_kn_w{}, h_kn_b{}, h_ik_0{};
    AddrPatchHandle h_x_attn{}, h_qn_w{}, h_qn_b{}, h_wq{};
    // Per-plan idx_score handles (parallel to `plans`, invalid {} when a plan has no idx_score)
    std::vector<AddrPatchHandle> h_ikw_plan;
    std::vector<AddrPatchHandle> h_pos_plan;
    // Per-chunk IK handles
    std::vector<AddrPatchHandle> h_ik_chunks;
    std::vector<size_t> h_ik_plan_idx;
    // Tail plan handles (on plans.back())
    AddrPatchHandle h_k_tail{}, h_v_tail{}, h_pos_tail{};
    // Wave V2.1b: single batched (B=4) QK/PV handles for the tail plan.
    AddrPatchHandle h_q_tail{}, h_o_tail{};
};

struct M5CachedDensePf32 {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_q{};
    AddrPatchHandle h_k{};
    AddrPatchHandle h_pos{};
    AddrPatchHandle h_v{};
    AddrPatchHandle h_o{};
};

struct M5CachedDsaPf32 {
    uint32_t s_total = 0;
    bool hoisted_iq = false;
    std::vector<std::unique_ptr<DirectPlan>> score_plans;
    AddrPatchHandle h_x_attn{};
    AddrPatchHandle h_qn_w{}, h_qn_b{}, h_wq{};
    std::vector<AddrPatchHandle> h_iq_plan;
    std::vector<AddrPatchHandle> h_ikw_plan;
    std::vector<AddrPatchHandle> h_pos_plan;
    std::vector<AddrPatchHandle> h_ik_chunks;
    std::vector<size_t> h_ik_plan_idx;
    std::array<std::unique_ptr<DirectPlan>, 2> g_plans;
    std::array<std::array<AddrPatchHandle, 2>, 2> h_k{};
    std::array<std::array<AddrPatchHandle, 2>, 2> h_v{};
    std::array<std::array<AddrPatchHandle, 2>, 2> h_pos_sm{};
    // Wave V2.1b: single batched (B=8) QK/PV handles per (g_pair, gi) micro-group.
    std::array<std::array<AddrPatchHandle, 2>, 2> h_q{};
    std::array<std::array<AddrPatchHandle, 2>, 2> h_o{};
};

struct M5CachedGdpWy {
    uint32_t T = 0;
    std::unique_ptr<DirectPlan> s1_plan;
    AddrPatchHandle h_a_log{};
    AddrPatchHandle h_dt_bias{};
    std::vector<std::unique_ptr<DirectPlan>> s2_plans;
    AddrPatchHandle h_ssm_in{};
    AddrPatchHandle h_ssm_out{};
    std::unique_ptr<DirectPlan> post_plan;
    AddrPatchHandle h_db{};
    AddrPatchHandle h_qkv_c{};
    AddrPatchHandle h_y_out{};
};

// Wave M5-P0.1: layer-shared prefill chain plans (patched per block / per slot instead of 40x duplicated).
struct M5PfGdpPrePlan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_s_in{}, h_sc_rl{}, h_sc_norm{}, h_attn_rl{}, h_attn_norm{};
    AddrPatchHandle h_wqkvg{}, h_wdb{}, h_wqkvg_sc{}, h_conv_in{}, h_conv_w{}, h_conv_out{};
    AddrPatchHandle h_gate{}, h_bias{};  // Wave M5-P2: is_moe only (hoisted moe_gate + route512)
    SrfPatchHandle h_conv_n_valid{};
};
struct M5PfGdpSeq1Plan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_ssm_in{}, h_qkv_c{}, h_db{}, h_a_log{}, h_dt_bias{}, h_ssm_out{}, h_y_out{};
    SrfPatchHandle h_n_rows{};
};
struct M5PfGdpPostPlan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_wqkvg_sc{}, h_onorm{}, h_wo{};
    AddrPatchHandle h_s_in{}, h_attn_wl{}, h_attn_ret{}, h_s_mid{}; // TP1 only
};
struct M5PfMqaPrePlan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_s_in{}, h_sc_rl{}, h_sc_norm{}, h_attn_rl{}, h_attn_norm{};
    AddrPatchHandle h_wqkv{}, h_idx_wkw{};
    AddrPatchHandle h_gate{}, h_bias{};  // Wave M5-P2: is_moe only (hoisted moe_gate + route512)
};
struct M5PfMqaCommitPlan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_k{}, h_v{}, h_ik_nw{}, h_ik_nb{}, h_ik_dst{};
    SrfPatchHandle h_n_valid{};
};
struct M5PfMqaIdxIqPlan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_qn_w{}, h_qn_b{}, h_wq{};
};
struct M5PfMqaWoPlan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_wo{};
    AddrPatchHandle h_s_in{}, h_attn_wl{}, h_attn_ret{}, h_s_mid{}; // TP1 only
};
struct M5PfWideWritePlan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_s_in{}, h_wl{}, h_ret{}, h_s_out{};
};
struct M5PfDenseFfnPlan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_s_mid{}, h_ffn_rl{}, h_ffn_norm{}, h_w1{}, h_w1_sc{}, h_w2{};
    AddrPatchHandle h_ffn_wl{}, h_ffn_ret{}, h_s_out{}; // TP1 only
};
struct M5PfMoeSramPrePlan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_s_mid{}, h_ffn_rl{}, h_ffn_norm{};
    AddrPatchHandle h_down{};
    AddrPatchHandle h_sh_w1{}, h_sh_w1_sc{}, h_sh_w2{}; // TP>1 only
};
struct M5PfMoeSramPostPlan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_moe_up{}, h_sh_w1{}, h_sh_w1_sc{}, h_sh_w2{};
    AddrPatchHandle h_s_mid{}, h_ffn_wl{}, h_ffn_ret{}, h_s_out{};
};
struct M5PfMoePostArPlan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_moe_norm{}, h_moe_up{};
    AddrPatchHandle h_s_mid{}, h_ffn_wl{}, h_ffn_ret{}, h_s_out{};
};
struct M5PfHeadPlan {
    std::unique_ptr<DirectPlan> plan;
    AddrPatchHandle h_streams{};
    AddrPatchHandle h_h_last{};
};
struct M5CachedPrefillChain {
    uint32_t T = 0;
    std::unique_ptr<DirectPlan> embed;
    std::array<std::array<M5PfGdpPrePlan, 2>, 2> gdp_pre;   // [is_moe][slot]
    std::array<M5PfGdpSeq1Plan, 2> gdp_seq1;                 // [slot] TP1 or partial chunk
    std::array<M5PfGdpPostPlan, 2> gdp_post;                 // [slot]
    std::array<M5PfMqaPrePlan, 2> mqa_pre;                   // [is_moe]
    M5PfMqaCommitPlan mqa_commit;
    M5PfMqaIdxIqPlan mqa_idx_iq;
    M5PfMqaWoPlan mqa_wo;
    std::array<M5PfWideWritePlan, 2> mix_post_ar;            // [slot] TP>1
    std::array<M5PfDenseFfnPlan, 2> dense_ffn;               // [slot]
    std::array<M5PfWideWritePlan, 2> dense_post_ar;          // [slot] TP>1
    M5PfMoeSramPrePlan moe_sram_pre;
    M5PfMoeSramPostPlan moe_sram_post;                       // TP1
    M5PfMoePostArPlan moe_post_ar;                           // TP>1
    M5PfHeadPlan h_final_plan;
    M5PfHeadPlan lmhead_last_plan;
};

}  // namespace g2m
