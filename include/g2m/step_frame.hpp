#pragma once

// Layer-2 StepFrame: model-agnostic POD dispatch frame + result slab exchanged between the
// serving control plane and a cluster/engine executor (in-process or over an RPC/shm ring).
//
// Zero model-specific dependencies. Every payload is trivially copyable, so a frame can be
// memcpy'd verbatim across a shared-memory ring or an RPC boundary. Bulk buffers (prompt
// tokens, prompt_lps, vl_spans, guided spec bytes, radix block slots and the dp_pre_tree
// arena) are NOT inlined: they are referenced by explicit (offset, len) pairs that the
// executor resolves against buffers staged alongside the frame.

#include "g2m/model_backend.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/spec_sampling.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace g2m {

inline constexpr uint32_t kStepFrameAbiVersion = 2u;
inline constexpr size_t kStepFrameMaxRanks = static_cast<size_t>(kFrontendMaxRanks);
inline constexpr size_t kStepFrameMaxSlotsPerRank = static_cast<size_t>(kFrontendMaxSlotsPerRank);
inline constexpr size_t kStepFrameHybridChunkCap = 128u;
inline constexpr size_t kStepFrameMaxMultiTokens = 12u;  // == DecodeStepResult::kMaxTokensPerStep
inline constexpr size_t kStepFrameMaxPreDraft = kStepFrameMaxMultiTokens - 1u;
inline constexpr size_t kStepFrameControlMaxBytes = 4096u;
inline constexpr uint32_t kStepFrameMaxRpcTokens = kFrontendMaxRpcTokens;
inline constexpr uint32_t kStepFrameMaxPromptLpTokens = 270336u;
inline constexpr uint32_t kStepFrameMaxDpPfTokens = 131072u;
inline constexpr uint32_t kStepFrameMaxRadixBlocks = kStepFrameMaxRpcTokens / 256u;
inline constexpr int kStepFrameMaxRpcVlSpans = kFrontendMaxRpcVlSpans;
inline constexpr size_t kStepFrameMaxGuidedSpecBytes = kFrontendMaxGuidedSpecBytes;

// ABI prerequisites: both types are inlined by value into the StepFrameControl union.
static_assert(std::is_trivially_copyable_v<SamplingParams>);
static_assert(std::is_trivially_copyable_v<SpecTreeTopology>);

enum class StepFrameKind : uint8_t {
    None = 0,
    PrefillSingle,
    PrefillSlice,
    PrefillDpWave,
    DecodeC1,
    DecodeDp,
    SpecDecodeC1,
    SpecDecodeDp,
    HybridStep,
    PrefixLoad,
    PrefixSave,
    PrefixEvict,
    CopySlot,
    SlotRelease,
    SlotPrepare,
    MoveSlot,
    KvReserve,
    PromoteParked,
    Quit,
};

struct StepFrameHeader {
    uint32_t abi_ver = kStepFrameAbiVersion;
    uint32_t flags = 0;
    uint64_t frame_seq = 0;
    StepFrameKind kind = StepFrameKind::None;
    uint8_t dp_groups = 1;
    uint8_t is_tree = 0;
    uint8_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(StepFrameHeader) == 24);
static_assert(std::is_trivially_copyable_v<StepFrameHeader>);

// ---------------------------------------------------------------------------
// Compact immutable control-header payloads (total StepFrameControl <= 4 KiB).
// Bulk per-slot decode tables, hybrid prefill chunks, prompt token buffers, VL spans,
// guided specs, and radix block lists live out-of-band in StepFrameDataArena.
// ---------------------------------------------------------------------------

// Prefill of tokens [start_off, end_off) into (target_rank, target_slot).
struct PrefillSlicePayload {
    int32_t target_rank = 0;
    int32_t target_slot = 0;
    int32_t n_tokens = 0;
    int32_t start_off = 0;  // offset into the out-of-band prompt token buffer
    int32_t end_off = 0;
    int32_t replay_min_pos = 0;
    int32_t interior_cnt = 0;
    int32_t interior_pos[4] = {};
    int32_t vl_span_cnt = 0;  // len into the out-of-band vl span table
    int32_t guided_len = 0;   // len into the out-of-band guided spec buffer
    // >0 on OOM recompute: replay tokens [guided_replay_start, n_tokens) into GuidedDecoder & slot_hist.
    int32_t guided_replay_start = 0;
    uint8_t guided_bind = 0;
    uint8_t replicate_slot0 = 0;
    uint8_t want_prompt_logprobs = 0;
    uint8_t reset_slot = 0;
    uint8_t use_dummy = 0;
    uint8_t is_final_slice = 0;
    uint8_t use_dp_buf = 0;
    uint8_t guided_need_tok0 = 0;
    uint8_t dp_isolated = 0;  // 1 => multi-DP isolated dp_mode=true (peer DP uses dummy_sink_frame)
    SamplingParams sp{};
};

// One heterogeneous DP prefill wave: per-rank slices share a single step bucket.
struct PrefillDpWavePayload {
    int32_t dp_pf_len = 0;
    int32_t bucket_len = 0;
    int32_t start_off[kStepFrameMaxRanks] = {};
    int32_t valid_len[kStepFrameMaxRanks] = {};
    int32_t total_len[kStepFrameMaxRanks] = {};
    int32_t replay_min_pos[kStepFrameMaxRanks] = {};
    int32_t slot[kStepFrameMaxRanks] = {};
    int32_t vl_cnt[kStepFrameMaxRanks] = {};
    int32_t guided_len[kStepFrameMaxRanks] = {};
    int32_t guided_replay_start[kStepFrameMaxRanks] = {};
    uint8_t hetero_mode = 0;
    uint8_t wave_is_slice = 0;
    uint8_t wave_reset[kStepFrameMaxRanks] = {};
    uint8_t wave_is_final[kStepFrameMaxRanks] = {};
    uint8_t guided_need_tok0[kStepFrameMaxRanks] = {};
    SamplingParams sp[kStepFrameMaxRanks] = {};
};

// Single-slot speculative decode step (optionally tree-shaped verify).
struct SpecDecodeC1Payload {
    int32_t tok = 0;
    int32_t pos = 0;
    int32_t aux_prev[3] = {};  // model-agnostic auxiliary per-step history
    int32_t target_n = 0;
    int32_t pre_draft_k = 0;
    int32_t pre_draft[kStepFrameMaxPreDraft] = {};
    SamplingParams sp{};
    uint8_t has_pre_draft = 0;
    uint8_t pre_tree_valid = 0;
    uint8_t guided_active = 0;
    uint8_t leviathan = 0;
    SpecTreeTopology tree{};
};

// Out-of-band per-slot descriptor for batched speculative/plain DP decode (stored in StepFrameDataArena).
struct SpecDecodeSlotDesc {
    uint8_t active = 0;
    uint8_t is_prefill = 0;
    uint8_t has_pre_draft = 0;
    uint8_t has_pre_tree = 0;
    uint8_t guided_active = 0;
    uint8_t guided_need_tok0 = 0;
    uint8_t pf_reset = 0;
    uint8_t pf_final = 0;
    uint8_t pf_take = 0;
    int32_t pf_tok6[6] = {};
    int32_t pre_draft[5] = {};
    int32_t in_tok = 0;
    int32_t in_pos = 0;
    SamplingParams sp{};
};
static_assert(std::is_trivially_copyable_v<SpecDecodeSlotDesc>);

// Compact header for batched speculative decode across DP ranks x slots.
// Per-slot descriptors for bit `s` set in `active_slot_mask[r]` live in `StepFrameDataArena::dec_slots[r][s]`.
struct SpecDecodeDpPayload {
    int32_t b_local = 0;
    int32_t target_k = 0;
    uint8_t use_batch_tree = 0;
    uint8_t all_prefill = 0;
    uint8_t all_pre_draft = 0;
    uint8_t mtp_varlen_enable = 0;
    uint8_t f2_split = 0;
    uint64_t active_slot_mask[kStepFrameMaxRanks] = {};

    bool slot_active(int r, int s) const noexcept {
        if (r < 0 || r >= int(kStepFrameMaxRanks) || s < 0 || s >= int(kStepFrameMaxSlotsPerRank)) {
            return false;
        }
        return ((active_slot_mask[r] >> uint32_t(s)) & 1ull) != 0ull;
    }
    void set_slot_active(int r, int s) noexcept {
        if (r >= 0 && r < int(kStepFrameMaxRanks) && s >= 0 && s < int(kStepFrameMaxSlotsPerRank)) {
            active_slot_mask[r] |= (uint64_t{1} << uint32_t(s));
        }
    }
};

// Compact header for fused decode + prefill step (chunk tokens live in StepFrameDataArena::hyb_pf_chunk_toks).
struct HybridStepPayload {
    SpecDecodeDpPayload dec{};
    int32_t hyb_t_budget = 0;
    uint8_t any_yoco_tail = 0;
    uint8_t pf_in_yoco_tail[kStepFrameMaxRanks] = {};
    uint8_t pf_guided_bind[kStepFrameMaxRanks] = {};
    int32_t pf_slot[kStepFrameMaxRanks] = {};
    int32_t pf_own_slot[kStepFrameMaxRanks] = {};
    int32_t pf_start_off[kStepFrameMaxRanks] = {};
    int32_t pf_n_tokens[kStepFrameMaxRanks] = {};
    int32_t pf_total_len[kStepFrameMaxRanks] = {};
    int32_t pf_replay_min_pos[kStepFrameMaxRanks] = {};
    int32_t pf_guided_replay_start[kStepFrameMaxRanks] = {};
    uint8_t pf_reset[kStepFrameMaxRanks] = {};
    uint8_t pf_is_final[kStepFrameMaxRanks] = {};
    SamplingParams pf_sp[kStepFrameMaxRanks] = {};
};

// Prefix cache load / save / evict. Radix block lists are (first_block, num_blocks) slices
// into the out-of-band block slot arena.
struct PrefixOpPayload {
    uint64_t cache_id = 0;
    int32_t len = 0;
    int32_t replay_min_pos = 0;
    int32_t slot = 0;
    int32_t owner_rank = 0;
    int32_t first_block = 0;
    int32_t num_blocks = 0;
    int32_t ckpt_slot = 0;
    int32_t evict_cnt = 0;
    int32_t vl_span_cnt = 0;
    uint64_t ckpt_bytes = 0;
    uint8_t full_40l = 0;
    uint8_t use_radix = 0;
    uint8_t shm_share = 0;
    uint8_t has_tokens = 0;
};

// Slot prepare / release / copy / move / kv reserve.
struct SlotLifecyclePayload {
    int32_t target_rank = 0;
    int32_t slot_a = 0;
    int32_t slot_b = -1;
    int32_t seq_len = 0;
    int32_t reserve_tokens = 0;
    int32_t dst_reserve_tokens = 0;
    uint8_t swap_hist = 0;
    uint8_t release_a = 0;
};

struct PromoteParkedPayload {
    int32_t owner_dp = 0;
    int32_t src_slot = 0;
    int32_t dst_slot = 0;
    int32_t prefix_len = 0;
    int32_t replay_min_pos = 0;
    int32_t reserve_tokens = 0;
    uint64_t shm_bytes = 0;
    uint8_t full_40l = 0;
    char shm_name[64] = {};
};

// ---------------------------------------------------------------------------
// Compact immutable frame control: header + tagged payload union (<= 4 KiB, 64B aligned).
// Workers MUST treat StepFrameControl as strictly read-only (`const StepFrameControl&`).
// ---------------------------------------------------------------------------

struct alignas(64) StepFrameControl {
    StepFrameHeader hdr{};
    union Payload {
        uint8_t raw[1] = {};  // sole initializer keeps the union default-constructible
        PrefillSlicePayload pf_slice;
        PrefillDpWavePayload pf_dp;
        SpecDecodeC1Payload dec_c1;
        SpecDecodeDpPayload dec_dp;
        HybridStepPayload hybrid;
        PrefixOpPayload prefix;
        SlotLifecyclePayload slot_op;
        PromoteParkedPayload promote;
    } body{};

    void reset_for(StepFrameKind k, uint64_t seq, uint8_t dp_groups = 1, bool is_tree = false) noexcept {
        std::memset(static_cast<void*>(this), 0, sizeof(*this));
        hdr.abi_ver = kStepFrameAbiVersion;
        hdr.frame_seq = seq;
        hdr.kind = k;
        hdr.dp_groups = dp_groups;
        hdr.is_tree = is_tree ? uint8_t{1} : uint8_t{0};
    }
};
static_assert(std::is_trivially_copyable_v<StepFrameControl>);
static_assert(sizeof(StepFrameControl) <= kStepFrameControlMaxBytes);

// Out-of-band bulk buffers & per-slot descriptor arena shared across cluster ranks.
// Allocated once (e.g. in mmap/shm), NEVER copied onto the stack per step.
struct StepFrameDataArena {
    int32_t pf_tokens[kStepFrameMaxRpcTokens]{};
    PromptTokenLogprob pf_prompt_lps[kStepFrameMaxPromptLpTokens]{};
    RpcVlSpan pf_vl_spans[kStepFrameMaxRpcVlSpans]{};
    char pf_guided_spec[kStepFrameMaxGuidedSpecBytes]{};

    int32_t dp_pf_tokens[kStepFrameMaxRanks][kStepFrameMaxDpPfTokens]{};
    RpcVlSpan dp_pf_vl_spans[kStepFrameMaxRanks][kStepFrameMaxRpcVlSpans]{};
    char dp_pf_guided_spec[kStepFrameMaxRanks][kStepFrameMaxGuidedSpecBytes]{};
    SpecTreeTopology dp_pre_tree[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank]{};

    // Out-of-band batched decode slot descriptors, hybrid prefill chunks, and C1 worker tree broadcast.
    SpecDecodeSlotDesc dec_slots[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank]{};
    int32_t hyb_pf_chunk_toks[kStepFrameMaxRanks][kStepFrameHybridChunkCap]{};
    SpecTreeTopology c1_exec_tree{};

    int32_t pfx_block_slots[kStepFrameMaxRadixBlocks]{};
    int32_t pfx_evict_slots[512]{};
    uint8_t pfx_evict_is_ckpt[512]{};
    uint64_t host_kv_private_budget_bytes = 0;

    // Prefix SHM pool startup handshake (Rank 0 -> Workers 1..W-1).
    uint8_t pfx_pool_enabled = 0;
    uint8_t pfx_pool_shm_share = 0;
    uint64_t pfx_pool_block_stride = 0;
    uint64_t pfx_pool_ckpt_stride = 0;
    uint32_t pfx_pool_max_blocks = 0;
    uint32_t pfx_pool_max_ckpts = 0;
    uint64_t pfx_pool_block_data_off = 0;
    uint64_t pfx_pool_ckpt_data_off = 0;
    uint64_t pfx_pool_total_bytes = 0;
};
static_assert(std::is_trivially_copyable_v<StepFrameDataArena>);

// ---------------------------------------------------------------------------
// Result slab: per-rank / per-slot outputs of one dispatched frame.
// Persistent per-rank HBM/code_pool telemetry lives on the persistent telemetry board,
// NOT here (10 unused rank_* arrays removed in Phase 2 Route 2A cleanup).
// ---------------------------------------------------------------------------

struct alignas(64) StepFrameResult {
    int32_t out_tokens[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank] = {};
    int32_t out_rmin[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank] = {};
    int32_t out_count[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank] = {};
    int32_t out_verify_len[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank] = {};
    int32_t out_multi[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank][kStepFrameMaxMultiTokens] = {};
    float out_logprobs[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank] = {};
    float out_multi_logprobs[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank][kStepFrameMaxMultiTokens] = {};
    uint8_t out_used_batch_tree = 0;
    uint8_t out_draft_avail[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank] = {};
    uint8_t out_guided_constrained[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank] = {};
    uint8_t out_conf_valid[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank] = {};
    float out_conf_p1[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank] = {};
    float out_conf_p_eff[kStepFrameMaxRanks][kStepFrameMaxSlotsPerRank] = {};
    int32_t c1_tree_branch = 0;
    int32_t c1_tree_path[SpecTreeTopology::kMaxNodes] = {};
    int32_t c1_guided_fix_slot = -1;
    int32_t c1_tree_target_n = 0;
    int32_t c1_tree_max_depth = 0;
    uint8_t c1_is_gen_tree = 0;
    uint8_t c1_is_tree = 0;
    uint8_t f2_split_active = 0;
    int32_t hyb_pf_out_tok[kStepFrameMaxRanks] = {};
    float hyb_pf_out_lp[kStepFrameMaxRanks] = {};
    uint64_t pf_stage_upload_us = 0;
    uint8_t pf_stage_used = 0;
    int32_t pf_prompt_lp_count = 0;
    uint8_t pfx_load_rank_ok[kStepFrameMaxRanks] = {};
    uint8_t pfx_load_ok = 0;
    uint8_t promote_ok = 0;
    uint8_t promote_rank_ok[kStepFrameMaxRanks] = {};
    uint8_t res_ok[kStepFrameMaxRanks] = {};
    uint8_t rank_fb128_f2[kStepFrameMaxRanks] = {};
    uint8_t dp_guided_need_gather[kStepFrameMaxRanks] = {};
    // Issue #10: per-DP-group exact TP4 fallback row mask (256 rows cap) & sparse verify deltas.
    uint64_t dp_gather_row_mask[kStepFrameMaxRanks][4] = {};
    uint32_t step_sparse_verify_attempts[kStepFrameMaxRanks] = {};
    uint32_t step_sparse_verify_hits[kStepFrameMaxRanks] = {};
    uint32_t step_sparse_verify_fallbacks[kStepFrameMaxRanks] = {};
    uint32_t step_tp4_gather_rows_actual[kStepFrameMaxRanks] = {};
    uint32_t step_tp4_gather_rows_full_batch[kStepFrameMaxRanks] = {};
    uint32_t step_tp4_gather_calls[kStepFrameMaxRanks] = {};

    void reset() noexcept { std::memset(static_cast<void*>(this), 0, sizeof(*this)); }
};
static_assert(std::is_trivially_copyable_v<StepFrameResult>);

}  // namespace g2m
