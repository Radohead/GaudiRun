#pragma once

#include "g2m/serving_control_plane.hpp"
#include "g2m/serving_frontend.hpp"
#include "g2m/step_frame.hpp"
#include "g2m/unified_scheduler_policy.hpp"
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

// Out-of-band bulk buffers & one-time startup handshake shared across forked ranks.
// Reuses the Layer-2 StepFrameDataArena layout directly so ServingEngine and RPC workers share one ABI.
using RpcDataArena = g2m::StepFrameDataArena;

// Persistent cross-rank telemetry board: NEVER cleared by per-step StepFrameResult::reset()!
// HTTP /health (collect_per_rank_hbm) reads this concurrently with the scheduler thread.
struct RpcTelemetryBoard {
    uint8_t out_guided_constrained[kMaxRanks][kMaxSlotsPerRank]{};
    int32_t rank_admit_free[kMaxRanks]{};
    uint64_t rank_host_priv[kMaxRanks]{};
    uint64_t rank_code_pool_used[kMaxRanks]{};
    uint64_t rank_code_pool_cap[kMaxRanks]{};
    uint32_t rank_dp_residency_mask[kMaxRanks]{};
    uint64_t rank_synapse_total_bytes[kMaxRanks]{};
    uint64_t rank_synapse_free_bytes[kMaxRanks]{};
    uint64_t rank_code_pool_evictions[kMaxRanks]{};
    uint64_t rank_kv_pool_used_frames[kMaxRanks]{};
    uint64_t rank_kv_pool_total_frames[kMaxRanks]{};
    uint64_t rank_cov_verify_b6[kMaxRanks]{};
    uint64_t rank_cov_verify_b12[kMaxRanks]{};
    uint64_t rank_cov_verify_t6[kMaxRanks]{};
    uint64_t rank_cov_verify_t12[kMaxRanks]{};
    uint64_t rank_cov_verify_t24p[kMaxRanks]{};
    uint64_t rank_cov_pf_attn_fp8_sp[kMaxRanks]{};
    uint64_t rank_cov_two_stage_lmhead[kMaxRanks]{};
    uint64_t rank_cov_bf16_full_lmhead[kMaxRanks]{};
    uint8_t rank_telemetry_valid[kMaxRanks]{};

    // Post-9 L3-B: cross-rank guided decoding atomic telemetry (+0 B HBM)
    std::atomic<uint64_t> guided_requests_total{0};
    std::atomic<uint64_t> guided_steps_total{0};
    std::atomic<uint64_t> guided_fast_accepts_total{0};
    std::atomic<uint64_t> guided_mask_interventions_total{0};
    std::atomic<uint64_t> guided_mask_cache_hits{0};
    std::atomic<uint64_t> guided_mask_cache_misses{0};
    std::atomic<uint64_t> guided_mask_total_ns{0};

    // Issue #10: cross-rank sparse verify & TP4 minimal-span logit gather telemetry (+0 B HBM)
    std::atomic<uint64_t> sparse_verify_attempts_total{0};
    std::atomic<uint64_t> sparse_verify_hits_total{0};
    std::atomic<uint64_t> sparse_verify_fallbacks_total{0};
    std::atomic<uint64_t> tp4_gather_calls_total{0};
    std::atomic<uint64_t> tp4_gather_rows_actual_total{0};
    std::atomic<uint64_t> tp4_gather_rows_full_batch_total{0};

    // Host-table residency & tiered cache telemetry (written by parent; read by Rank 0 /health & /metrics)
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
    std::atomic<uint64_t> engram_other_claim_bytes{0};
    std::atomic<uint8_t> engram_headroom_insufficient{0};
    std::atomic<uint32_t> shutdown_requested{0};
    std::atomic<uint32_t> quit_acked_mask{0};
};

struct alignas(64) ServerRpcBoard {
    std::atomic<uint64_t> seq{0};
    g2m::StepFrameControl ctrl{};
    g2m::StepFrameResult res{};
    RpcDataArena arena{};
    RpcTelemetryBoard telemetry{};
};
static_assert(std::is_trivially_copyable_v<g2m::StepFrameControl>);
static_assert(sizeof(g2m::StepFrameControl) <= g2m::kStepFrameControlMaxBytes);
static_assert(std::is_trivially_copyable_v<g2m::StepFrameResult>);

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
