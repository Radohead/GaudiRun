#pragma once

#include "g2m/serving_frontend.hpp"
#include "g2m/dsv41_backend.hpp"
#include "g2m/dsv41_chat_codec.hpp"
#include "g2m/dsv41_control_laws.hpp"
#include "g2m/dsv41_engine.hpp"
#include "g2m/direct_mme.hpp"
#include "g2m/ep_comm.hpp"
#include "g2m/graph.hpp"
#include "g2m/prompt_lookup.hpp"
#include "g2m/runtime.hpp"
#include "g2m/shm_coord.hpp"
#include "g2m/spec_sampling.hpp"
#include "g2m/telemetry.hpp"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace g2m {
namespace srv_detail {

// Phase 4A Wave 4 (ICD-1 §4 & ICD-3 CL-4): Four-state Lazy Parking types shared with L0 unit tests.
using g2m::SlotPhase;
using g2m::ParkedSlotMeta;
using g2m::ParkResumeMatch;
using g2m::ParkCompactMove;
using g2m::LazyParkTable;

constexpr int kMaxSlotsPerRank = kFrontendMaxSlotsPerRank;
constexpr int kDefaultSlotsPerRank = kFrontendDefaultSlotsPerRank;
constexpr uint32_t kMaxRpcTokens = kFrontendMaxRpcTokens;
constexpr uint32_t kMaxPromptLpTokens = 270336;  // Prompt logprobs RPC buffer cap (eval_ppl <= 128K + 256K Replay gate)
constexpr uint32_t kMaxDpPfTokens = 131072;      // Parallel DP equal-length prompt prefill cap
constexpr uint32_t kMaxRadixBlocks = kMaxRpcTokens / PrefixKvLayout::kBlockTokens;  // 4096 blocks @ 1M
constexpr int kMaxRpcVlSpans = kFrontendMaxRpcVlSpans;
constexpr size_t kMaxGuidedSpecBytes = kFrontendMaxGuidedSpecBytes;

using g2m::RpcVlSpan;
using g2m::SamplingParams;

struct SlotHistory {
    std::unordered_set<int32_t> prompt_set;
    std::unordered_map<int32_t, int> gen_counts;

    void clear() {
        prompt_set.clear();
        gen_counts.clear();
    }
    void add_prompt_tokens(const int32_t* ids, int n) {
        if (ids && n > 0) {
            for (int i = 0; i < n; ++i) prompt_set.insert(ids[i]);
        }
    }
    void reset_with_prompt(const int32_t* ids, int n) {
        prompt_set.clear();
        gen_counts.clear();
        if (ids && n > 0) {
            prompt_set.reserve(size_t(std::min(n, 4096)));
            for (int i = 0; i < n; ++i) prompt_set.insert(ids[i]);
        }
    }
    void add_gen(int32_t tok) { ++gen_counts[tok]; }
};

enum RpcCmd : uint32_t {
    CMD_NONE = 0,
    CMD_PREFILL_SINGLE = 1,
    CMD_PREFILL_DP = 2,
    CMD_DECODE_C1 = 3,
    CMD_DECODE_DP = 4,
    CMD_QUIT = 5,
    CMD_DSPARK_C1 = 6,
    CMD_DSPARK_DP = 7,
    CMD_PREFILL_SLICE = 8,
    CMD_PREFIX_LOAD = 9,
    CMD_PREFIX_SAVE = 10,
    CMD_PREFIX_EVICT = 11,
    CMD_COPY_SLOT = 12,
    CMD_SLOT_RELEASE = 13,
    CMD_MOVE_SLOT = 14,
    CMD_KV_RESERVE = 15,
    CMD_SLOT_PREPARE = 16,
    CMD_PROMOTE_PARKED = 17,
};

struct alignas(64) ServerRpcBoard {
    std::atomic<uint64_t> seq{0};
    uint32_t cmd = CMD_NONE;

    // CMD_PREFILL_SINGLE & CMD_PREFILL_SLICE
    int32_t pf_target_rank = 0;
    int32_t pf_target_slot = 0;
    int32_t pf_n_tokens = 0;
    int32_t pf_start_off = 0;
    int32_t pf_end_off = 0;
    int32_t pf_replay_min_pos = 0;
    uint8_t pf_replicate_slot0 = 0;
    uint8_t pf_want_prompt_logprobs = 0;
    uint8_t pf_reset_slot = 0;
    uint8_t pf_use_dummy = 0;
    uint8_t pf_is_final_slice = 0;
    uint64_t pf_stage_upload_us = 0;
    uint8_t pf_stage_used = 0;
    int32_t pf_interior_cnt = 0;
    int32_t pf_interior_pos[4]{};
    int32_t pf_prompt_lp_count = 0;
    SamplingParams pf_sp{};
    int32_t pf_vl_span_cnt = 0;
    RpcVlSpan pf_vl_spans[kMaxRpcVlSpans]{};
    int32_t pf_tokens[kMaxRpcTokens]{};
    PromptTokenLogprob pf_prompt_lps[kMaxPromptLpTokens]{};

    // CMD_PREFIX_* & CMD_COPY_SLOT (Phase 2 Radix + Legacy rollback)
    uint64_t pfx_cache_id = 0;
    int32_t pfx_len = 0;
    int32_t pfx_replay_min_pos = 0;
    int32_t pfx_slot = kDefaultSlotsPerRank;
    int32_t pfx_owner_rank = 0;
    uint8_t pfx_full_40l = 0;
    uint8_t pfx_use_radix = 0;
    uint8_t pfx_shm_share = 0;
    uint8_t pfx_has_tokens = 0;
    int32_t pfx_first_block = 0;
    int32_t pfx_num_blocks = 0;
    int32_t pfx_ckpt_slot = -1;
    uint64_t pfx_ckpt_bytes = 0;
    int32_t pfx_block_slots[kMaxRadixBlocks]{};
    int32_t pfx_evict_cnt = 0;
    int32_t pfx_evict_slots[512]{};
    uint8_t pfx_evict_is_ckpt[512]{};
    uint8_t pfx_load_rank_ok[kMaxRanks]{};
    int32_t pfx_load_ok = 0;
    uint64_t host_kv_private_budget_bytes = 0;

    // Prefix SHM pool startup handshake (Rank 0 -> Workers 1..W-1)
    uint8_t pfx_pool_enabled = 0;
    uint8_t pfx_pool_shm_share = 0;
    uint64_t pfx_pool_block_stride = 0;
    uint64_t pfx_pool_ckpt_stride = 0;
    uint32_t pfx_pool_max_blocks = 0;
    uint32_t pfx_pool_max_ckpts = 0;
    uint64_t pfx_pool_block_data_off = 0;
    uint64_t pfx_pool_ckpt_data_off = 0;
    uint64_t pfx_pool_total_bytes = 0;

    int32_t copy_src_slot = kDefaultSlotsPerRank;
    int32_t copy_dst_slot = 0;
    int32_t copy_target_rank = -1;  // -1 = copy across ALL ranks (c1_replicated)
    int32_t copy_seq_len = 0;

    // Issue #5 P1-2: Multi-DP ResumeParked -> dummy_slot promotion via ephemeral /dev/shm handoff
    int32_t promote_owner_dp = 0;
    int32_t promote_src_slot = 0;
    int32_t promote_dst_slot = kDefaultSlotsPerRank;
    int32_t promote_prefix_len = 0;
    int32_t promote_replay_min_pos = 0;
    int32_t promote_reserve_tokens = 0;
    uint8_t promote_full_40l = 1;
    uint8_t promote_ok = 0;
    uint8_t promote_rank_ok[kMaxRanks]{};
    uint64_t promote_shm_bytes = 0;
    char promote_shm_name[64]{};

    // Phase 4A W3: CMD_SLOT_RELEASE, CMD_MOVE_SLOT, CMD_KV_RESERVE
    int32_t rel_target_rank = -1;
    int32_t rel_slot = 0;
    int32_t move_target_rank = -1;
    int32_t move_slot_a = 0;
    int32_t move_slot_b = 0;
    uint8_t move_swap_hist = 1;
    uint8_t move_release_a = 0;
    int32_t move_dst_reserve_tokens = 0;
    int32_t res_target_rank = -1;
    int32_t res_slot = 0;
    int32_t res_tokens = 0;
    uint8_t res_ok[kMaxRanks]{};
    // Phase 6 W1.3: Per-rank live paged_idx & host_private telemetry published before coord.barrier() for DP8 1M admission!
    int32_t rank_admit_free[kMaxRanks]{};
    uint64_t rank_host_priv[kMaxRanks]{};

    // CMD_PREFILL_DP (up to W equal-length prompts prefilled in parallel across all W ranks, incl. VL spans!)
    int32_t dp_pf_len = 0;
    int32_t dp_pf_slot[kMaxRanks]{};
    SamplingParams dp_pf_sp[kMaxRanks]{};
    int32_t dp_pf_vl_cnt[kMaxRanks]{};
    RpcVlSpan dp_pf_vl_spans[kMaxRanks][kMaxRpcVlSpans]{};
    int32_t dp_pf_tokens[kMaxRanks][kMaxDpPfTokens]{};

    // CMD_DECODE_C1 / CMD_DSPARK_C1 (single active stream at rank 0 slot 0)
    int32_t c1_tok = 0;
    int32_t c1_pos = 0;
    int32_t c1_engram_prev[3]{-1, -1, -1};
    SamplingParams c1_sp{};
    uint8_t c1_has_pre_draft = 0;
    uint8_t c1_pre_draft_k = 0;  // 5 (T=6) or 11 (T=12 PromptLookup)
    uint8_t c1_pre_tree_valid = 0;  // Post-9 L3-A: 1 when c1_tree was pre-populated by Prompt Lookup
    uint8_t c1_guided_active = 0;   // Post-9 L3-B: 1 when slot 0 has an active guided decoder
    int32_t c1_guided_fix_slot = -1;  // Post-9 L3-B: verify slot needing symmetric TP4 logit gather on greedy violation
    uint8_t c1_leviathan = 0;
    uint8_t c1_is_tree = 0;      // Phase 3C/8: 1 when speculative tree is active
    uint8_t c1_is_gen_tree = 0;  // Phase 8 W1.1: 1 when 0Tr-FGCB-Tree unified path is active
    uint8_t c1_tree_branch = 0;  // Phase 3C/8: 1 when a non-prefix branch won
    int32_t c1_target_n = 6;     // Phase 8 W1.3: adaptive target tree size N in {6, 8, 12}
    int32_t c1_pre_draft[11]{};
    g2m::SpecTreeTopology c1_tree{};
    int32_t c1_tree_path[g2m::SpecTreeTopology::kMaxNodes]{};

    // CMD_DECODE_DP / CMD_DSPARK_DP (multi-stream DP decode + unified batched short-prompt prefill!)
    int32_t b_local = 1;
    int32_t dp_target_k = 6;      // Post-9 P10-B2: physical dynamic verify K in {1,2,3,4,6} (Rank-0 lockstep broadcast)
    uint8_t dp_use_batch_tree = 1;// Post-9 P10-B2: 1 when 8c Track B B in {4,8} uses N=6 dynamic tree
    uint8_t dp_all_prefill = 0;
    uint8_t dp_all_pre_draft = 0;
    uint8_t mtp_varlen_enable = 0;
    uint8_t dp_f2_split = 0;  // Phase 4A W5b CL-5: 1 when B=64 runs F2 (2x FB96 at K=3, slot_base=0/32)
    uint8_t rank_fb128_f2[kMaxRanks]{};  // Per-rank CL-5 F2 lockstep consensus vote (OR-reduced under coord.barrier())
    uint8_t active_mask[kMaxRanks][kMaxSlotsPerRank]{};
    uint8_t dp_is_prefill[kMaxRanks][kMaxSlotsPerRank]{};
    uint8_t dp_has_pre_draft[kMaxRanks][kMaxSlotsPerRank]{};
    uint8_t dp_has_pre_tree[kMaxRanks][kMaxSlotsPerRank]{};  // Post-9 L3-A: per-slot Prompt Lookup SpecTreeTopology
    uint8_t dp_guided_active[kMaxRanks][kMaxSlotsPerRank]{};  // Post-9 L3-B: per-slot guided active flag
    uint8_t dp_guided_need_tok0[kMaxRanks][kMaxSlotsPerRank]{};  // Plan 2A: per-slot Token-0 guided check flag
    uint8_t dp_guided_need_gather[kMaxRanks]{};               // Post-9 L3-B: TP4 symmetric gather trigger on greedy violation
    uint8_t dp_pf_reset[kMaxRanks][kMaxSlotsPerRank]{};
    uint8_t dp_pf_final[kMaxRanks][kMaxSlotsPerRank]{};
    int32_t dp_pf_take[kMaxRanks][kMaxSlotsPerRank]{};
    int32_t dp_pf_tok6[kMaxRanks][kMaxSlotsPerRank][6]{};
    int32_t dp_pre_draft[kMaxRanks][kMaxSlotsPerRank][5]{};
    g2m::SpecTreeTopology dp_pre_tree[kMaxRanks][kMaxSlotsPerRank]{};
    int32_t in_tok[kMaxRanks][kMaxSlotsPerRank]{};
    int32_t in_pos[kMaxRanks][kMaxSlotsPerRank]{};
    SamplingParams sp[kMaxRanks][kMaxSlotsPerRank]{};

    // Post-9 L3-B: Guided JSON / Schema / Tool-Call wire spec & cross-rank atomic telemetry (+0 B HBM)
    uint32_t pf_guided_len = 0;
    uint8_t pf_guided_bind = 0;        // 1 = bind/clear slot_guided on this prefill cmd
    uint8_t pf_guided_need_tok0 = 0;   // 1 = copy_logits needed on prefill for Token-0 guided validation
    char pf_guided_spec[kMaxGuidedSpecBytes]{};
    uint32_t dp_pf_guided_len[kMaxRanks]{};
    uint8_t dp_pf_guided_need_tok0[kMaxRanks]{};
    char dp_pf_guided_spec[kMaxRanks][kMaxGuidedSpecBytes]{};
    std::atomic<uint64_t> guided_requests_total{0};
    std::atomic<uint64_t> guided_steps_total{0};
    std::atomic<uint64_t> guided_fast_accepts_total{0};
    std::atomic<uint64_t> guided_mask_interventions_total{0};
    std::atomic<uint64_t> guided_mask_cache_hits{0};
    std::atomic<uint64_t> guided_mask_cache_misses{0};
    std::atomic<uint64_t> guided_mask_total_ns{0};

    // Outputs written by each owning rank before coord.barrier()
    int32_t out_tokens[kMaxRanks][kMaxSlotsPerRank]{};
    int32_t out_rmin[kMaxRanks][kMaxSlotsPerRank]{};
    int32_t out_count[kMaxRanks][kMaxSlotsPerRank]{};
    int32_t out_verify_len[kMaxRanks][kMaxSlotsPerRank]{};
    int32_t out_multi[kMaxRanks][kMaxSlotsPerRank][12]{};
    float out_logprobs[kMaxRanks][kMaxSlotsPerRank]{};
    float out_multi_logprobs[kMaxRanks][kMaxSlotsPerRank][12]{};
    // Post-9 P10-B2: Per-slot mtp2.conf summary, exact leaf-censored draft depth & cross-rank code_pool/residency
    uint8_t out_used_batch_tree = 0;
    uint8_t out_draft_avail[kMaxRanks][kMaxSlotsPerRank]{};
    uint8_t out_conf_valid[kMaxRanks][kMaxSlotsPerRank]{};
    float out_conf_p1[kMaxRanks][kMaxSlotsPerRank]{};
    float out_conf_p_eff[kMaxRanks][kMaxSlotsPerRank]{};
    uint64_t rank_code_pool_used[kMaxRanks]{};
    uint64_t rank_code_pool_cap[kMaxRanks]{};
    uint32_t rank_dp_residency_mask[kMaxRanks]{};
    // Post-9 L6: Per-rank HBM/code_pool/KV telemetry & orderly graceful shutdown handshakes (+0 B HBM)
    uint64_t rank_synapse_total_bytes[kMaxRanks]{};
    uint64_t rank_synapse_free_bytes[kMaxRanks]{};
    uint64_t rank_code_pool_evictions[kMaxRanks]{};
    uint64_t rank_kv_pool_used_frames[kMaxRanks]{};
    uint64_t rank_kv_pool_total_frames[kMaxRanks]{};
    uint8_t rank_telemetry_valid[kMaxRanks]{};
    // Engram host-table residency & tiered cache telemetry (written by parent before fork & periodically during reap; read by Rank 0 /health & /metrics)
    std::atomic<uint64_t> engram_total_bytes{0};
    std::atomic<uint64_t> engram_locked_bytes{0};
    std::atomic<uint64_t> engram_reused_locked_bytes{0};
    std::atomic<uint64_t> engram_prewarmed_bytes{0};
    std::atomic<uint64_t> engram_rewarm_count{0};
    std::atomic<uint64_t> engram_mlock_failures{0};
    std::atomic<uint64_t> engram_resident_ratio_bits{0};
    std::atomic<uint64_t> engram_l1_ratio_bits{0};
    std::atomic<uint64_t> engram_l14_ratio_bits{0};
    std::atomic<uint64_t> engram_prewarm_sec_bits{0};
    std::atomic<uint32_t> engram_keeper_detected{0};
    std::atomic<uint32_t> engram_active_residency_mode{0};
    std::atomic<uint32_t> engram_residency_ready{0};
    std::atomic<uint64_t> engram_cache_hits{0};
    std::atomic<uint64_t> engram_cache_misses{0};
    std::atomic<uint64_t> engram_cache_cold_skips{0};
    std::atomic<uint64_t> engram_cache_admissions{0};
    std::atomic<uint64_t> engram_cache_evictions{0};
    std::atomic<uint64_t> engram_cache_rejections{0};
    std::atomic<uint64_t> engram_dedup_saved_rows{0};
    std::atomic<uint64_t> engram_io_reads{0};
    std::atomic<uint64_t> engram_io_bytes{0};
    std::atomic<uint64_t> engram_io_errors{0};
    std::atomic<uint64_t> engram_cache_slots{0};
    std::atomic<uint64_t> engram_cache_bytes{0};
    std::atomic<uint64_t> engram_gather_p50_us_bits{0};
    std::atomic<uint64_t> engram_gather_p99_us_bits{0};
    std::atomic<uint32_t> engram_using_uring{0};
    std::atomic<uint32_t> engram_direct_io_active{0};
    std::atomic<uint32_t> engram_using_avx512{0};
    // Issue #5 P1-5: host RAM claimed by sibling subsystems (prefix cache + host KV) & headroom verdict
    std::atomic<uint64_t> engram_other_claim_bytes{0};
    std::atomic<uint8_t> engram_headroom_insufficient{0};
    std::atomic<uint32_t> shutdown_requested{0};
    std::atomic<uint32_t> quit_acked_mask{0};
};

// ServerArgs & server_env_* live in g2m/serving_frontend.hpp (L2 model-agnostic ABI)
using g2m::ServerArgs;
using g2m::server_env_int;
using g2m::server_env_int64;
using g2m::server_env_str;
using g2m::server_env_double;

struct LocalPrefixStore {
    std::unordered_map<uint64_t, PrefixKvSnapshot> snapshots;
};

int server_replay_tail();

// Per-DP-leader Guided FSM runtime bundle (all host RAM, +0 B HBM, 0 overhead when slot_guided[s] == nullptr).
// Includes a lightweight single-thread HPU-shadow mask prefetcher (wakes ONLY for guided requests).
struct GuidedRuntimeCtx {
    const GuidedVocabIndex* vocab = nullptr;
    GuidedGrammarCache grammar_cache{64};
    std::unique_ptr<GuidedDecoder> slot_guided[kMaxSlotsPerRank];
    bool enabled = false;

    std::mutex pf_mu;
    std::condition_variable pf_cv;
    bool pf_stop = false;
    bool pf_has_job = false;
    GuidedDecoder pf_cursor;
    std::thread pf_thread;

    ~GuidedRuntimeCtx() { stop_prefetcher(); }

    void start_prefetcher() {
        if (pf_thread.joinable()) return;
        pf_stop = false;
        pf_thread = std::thread([this]() {
            while (true) {
                GuidedDecoder job;
                {
                    std::unique_lock<std::mutex> lk(pf_mu);
                    pf_cv.wait(lk, [&]() { return pf_stop || pf_has_job; });
                    if (pf_stop) break;
                    job = std::move(pf_cursor);
                    pf_has_job = false;
                }
                if (job.active() && !job.is_unconstrained()) {
                    job.prefetch_mask(nullptr);
                }
            }
        });
    }

    void stop_prefetcher() {
        if (!pf_thread.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(pf_mu);
            pf_stop = true;
        }
        pf_cv.notify_all();
        pf_thread.join();
    }

    void schedule_shadow_prefetch(const GuidedDecoder* dec) {
        if (!dec || !dec->active() || dec->is_unconstrained()) return;
        if (!pf_thread.joinable()) start_prefetcher();
        {
            std::unique_lock<std::mutex> lk(pf_mu, std::try_to_lock);
            if (!lk.owns_lock() || pf_has_job) return;  // never block hot path
            pf_cursor = *dec;
            pf_has_job = true;
        }
        pf_cv.notify_one();
    }

    void clear_slot(int s) {
        if (s >= 0 && s < kMaxSlotsPerRank) slot_guided[s].reset();
    }
    void swap_slots(int a, int b) {
        if (a >= 0 && a < kMaxSlotsPerRank && b >= 0 && b < kMaxSlotsPerRank) {
            std::swap(slot_guided[a], slot_guided[b]);
        }
    }
    GuidedDecoder* get(int s) const noexcept {
        return (enabled && s >= 0 && s < kMaxSlotsPerRank) ? slot_guided[s].get() : nullptr;
    }
};

int32_t sample_logits(std::vector<float>& logits, const SamplingParams& sp, const SlotHistory* hist = nullptr,
                      GuidedDecoder* guided = nullptr, GuidedMaskStats* gstats = nullptr);
float compute_token_logprob(const std::vector<float>& logits, int32_t tok_id);
int verify_dspark_stochastic(Dsv41Engine& engine, int logit_base, const int32_t* draft5,
                             const SamplingParams& sp, const SlotHistory* hist,
                             std::vector<float>& logits_tmp, int32_t* out_toks,
                             float* out_lps = nullptr, int max_draft = 5,
                             const g2m::DraftSparseDist* q_dists = nullptr,
                             bool allow_sparse_topk = true, bool allow_full_fallback = true,
                             GuidedDecoder* guided = nullptr, GuidedMaskStats* gstats = nullptr);
int verify_dspark_stochastic_tree(Dsv41Engine& engine,
                                  const int32_t draft5[5],
                                  const SamplingParams& sp,
                                  const SlotHistory* hist,
                                  std::vector<float>& logits_tmp,
                                  int32_t out_toks[6],
                                  float* out_lps,
                                  int& out_branch,
                                  const g2m::DraftSparseDist* q_dists = nullptr,
                                  bool allow_sparse_topk = true,
                                  bool allow_full_fallback = true,
                                  GuidedDecoder* guided = nullptr,
                                  GuidedMaskStats* gstats = nullptr);
int verify_dspark_stochastic_gen_tree(Dsv41Engine& engine,
                                      const g2m::SpecTreeTopology& tree,
                                      const SamplingParams& sp,
                                      const SlotHistory* hist,
                                      std::vector<float>& logits_tmp,
                                      int32_t out_toks[12],
                                      float* out_lps,
                                      int32_t out_path[g2m::SpecTreeTopology::kMaxNodes],
                                      const g2m::DraftSparseDist* q_dists = nullptr,
                                      bool allow_sparse_topk = true,
                                      bool allow_full_fallback = true,
                                      int slot_offset = 0,
                                      GuidedDecoder* guided = nullptr,
                                      GuidedMaskStats* gstats = nullptr);
void execute_rpc_command(Dsv41Engine& engine, ShmCoord& coord, int rank, ServerRpcBoard* rpc,
                         std::vector<float>& logits_tmp, SlotHistory slot_hist[kMaxSlotsPerRank],
                         LocalPrefixStore& pfx_store, PrefixShmPool& pfx_pool, int slots_per_rank,
                         GuidedRuntimeCtx* guided_ctx = nullptr);

// ---- L6 Decomposed Server Helpers (g2m_server_cli.cpp) ----
using ojson = nlohmann::ordered_json;

struct RequestState : public g2m::FrontendRequest {
    // DSV4.1 scheduler-only tracking (mutated only by scheduler thread)
    int pos = 0;
    int gen_count = 0;
    int32_t last_tok = 0;
    int replay_min_pos = 0;
    int last_saved_pfx_len = 0;
    bool think_end_saved = false;
    bool swa_wrap_saved = false;
    uint64_t own_prefix_hash_h1 = 0;
    uint64_t own_prefix_hash_h2 = 0;
    int64_t kv_tokens_accounted = 0;
    int kv_reserved_pages = 0;
    int kv_reserved_tokens = 0;
    int kv_target_total_tokens = 0;
    int kv_grow_defer_pos = 0;
    uint64_t kv_est_private_bytes = 0;
    uint64_t prefix_lease_id = 0;
    uint64_t prefix_pin_id = 0;
    uint64_t prefix_pin_owner_id = 0;
    std::vector<int32_t> gen_committed;
    g2m::PromptLookupDrafter lookup;
    g2m::PromptLookupAdaptiveGate pl_gate{};
    g2m::SpecTreeAdaptiveController tree_ctl{};
    g2m::DynKSlotTracker dyn_k_slot{};
    bool c1_replicated = false;
    bool prefilling = false;
    int pf_off = 0;
    bool pf_need_reset = false;
    double ema_acc = 4.0;
    uint64_t spec_rounds = 0;
    bool spec_paused = false;
    int pause_steps_left = 0;
    int low_acc_streak = 0;
    RequestCircuitGuard cb;
    std::vector<int32_t> cb_tokens;
    bool cb_tripped = false;
    int srpt_passed_over = 0;
    uint64_t hol_bypass_skip_ap_id = 0;
};

struct PendingDelivery {
    std::shared_ptr<RequestState> req;
    int32_t toks[12]{};
    float lps[12]{};
    int n = 0;
    bool done = false;
    const char* reason = nullptr;
};

using g2m::parse_modules;
using g2m::parse_server_args;
using g2m::append_json_escaped_ascii;
using g2m::round_bucket;
// Issue #5 P0-4: prompt-cache source classification (L2 contract re-exported for sched/routes).
using g2m::PromptCacheSource;
using g2m::prompt_cache_source_str;
bool validate_dsv41_server_args(const ServerArgs& args, int& exit_code);
int run_dsv41_server(ServerArgs& args);
std::string format_deepseek_chat(const ojson& messages, const ojson* tools, const ojson* response_format,
                                 const Tokenizer& tok, bool enable_thinking, int reasoning_effort,
                                 const std::string& tool_choice_mode = "auto",
                                 const std::string& forced_tool_name = {},
                                 bool parallel_tool_calls = true);
dsv41_codec::VlEncodedChat format_deepseek_chat_vl(const ojson& messages, const ojson* tools, const ojson* response_format,
                                                   const Tokenizer& tok, bool enable_thinking, int reasoning_effort,
                                                   const std::string& tool_choice_mode = "auto",
                                                   const std::string& forced_tool_name = {},
                                                   bool parallel_tool_calls = true);
void publish_rank_telemetry(const Dsv41Engine& engine, int rank, ServerRpcBoard* rpc);

}  // namespace srv_detail
}  // namespace g2m
