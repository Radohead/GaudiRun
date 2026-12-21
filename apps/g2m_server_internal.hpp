#pragma once

#include "g2m/direct_mme.hpp"
#include "g2m/dsv41_chat_codec.hpp"
#include "g2m/dsv41_engine.hpp"
#include "g2m/ep_comm.hpp"
#include "g2m/graph.hpp"
#include "g2m/guided_decoding.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/prompt_lookup.hpp"
#include "g2m/runtime.hpp"
#include "g2m/shm_coord.hpp"
#include "g2m/spec_sampling.hpp"
#include "g2m/tokenizer.hpp"

#include "g2m/circuit_breaker.hpp"
#include "g2m/dsv41_backend.hpp"
#include "g2m/flight_recorder.hpp"
#include "g2m/phase4a_control_laws.hpp"
#include "g2m/telemetry.hpp"
#include "g2m/vision_client.hpp"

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

constexpr int kMaxSlotsPerRank = 64;     // Wave 5b live user streams upper bound per card (FB96 C32 + FB128 C64 on TP4)
constexpr int kDefaultSlotsPerRank = 8;  // default live user streams per card (preserves 32K/128K KV budget)
constexpr uint32_t kMaxRpcTokens = 1048576;      // P9-2: up to 1M tokens for ShadowKV long-context prefill!
constexpr uint32_t kMaxPromptLpTokens = 270336;  // Prompt logprobs RPC buffer cap (eval_ppl <= 128K + 256K Replay gate)
constexpr uint32_t kMaxDpPfTokens = 131072;      // Parallel DP equal-length prompt prefill cap
constexpr uint32_t kMaxRadixBlocks = kMaxRpcTokens / PrefixKvLayout::kBlockTokens;  // 4096 blocks @ 1M
constexpr int kMaxRpcVlSpans = 64;  // Up to 64 images or 32+ video frames per prompt
constexpr size_t kMaxGuidedSpecBytes = 524288;  // Post-9 L3-B: up to 512 KiB canonical JSON/Tool schema spec per request (+0 B HBM, host anon mmap only)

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
    std::atomic<uint32_t> shutdown_requested{0};
    std::atomic<uint32_t> quit_acked_mask{0};
};

struct ServerArgs {
    std::vector<int> modules = {0, 1, 2, 3, 4, 5, 6, 7};
    std::string weight_dir = "/dev/shm/g2m/dsv41_ep8";
    std::string ckpt_dir = "/mnt/dsv41/DeepSeek-V4.1-Flash";
    std::string engram_meta = "/dev/shm/g2m/engram_meta.bin";
    std::string engram_pack_path;
    std::string engram_residency = "auto";
    int engram_residency_reserve_gb = 32;
    double engram_min_residency = 0.95;
    double engram_cache_gb = 0.0;
    bool engram_cache_share = true;
    std::string engram_io_engine = "auto";
    std::string engram_direct_io = "auto";
    int engram_io_qd = 0;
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
    int max_prefill = 256;       // engine chunk buffer size (256 -> fast pf256_ chunked prefill!)
    int max_slots = kDefaultSlotsPerRank;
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
    std::string kv_trace_path;  // Phase 4A W0.2 diagnostic CLI (--kv-trace PATH, default OFF)
    int host_kv_hbm_rows = 0;   // Phase 4A W2 diagnostic CLI (--host-kv-hbm-rows N, 0 -> default 4096)
    int kv_paged = -1;          // Phase 4A W3 diagnostic CLI (--kv-paged 0|1, -1 = auto)
    bool fb128_force_f2 = false;  // Phase 4A W5b diagnostic CLI (--fb128-mode auto|f2)
    // Phase 6 W2.3 (Topic 5A): Cross-instance Peer-RO /dev/shm prefix sharing CLI (0 new G2M_* env vars!)
    std::string prefix_shm_name;
    std::vector<std::string> prefix_peer_shms;
    bool prefix_peer_auto = true;
    bool hcl_fp32 = false;  // Phase 6 W3.2 opt-in CLI (--hcl-fp32): FP32 MoE AR/RS on 8-card Form A
    std::string c1_tree_mode = "auto";  // Phase 8 W1 CLI (--c1-tree-mode auto|n6|n8|n12|fixed6|fixed8|fixed12)
    // Phase 9A Multimodal & Anti-Stall SLA CLI (0 new G2M_* env vars!)
    std::string vision_endpoint;           // --vision-endpoint unix:///tmp/g2m_vision.sock | http://host:port
    std::string vision_fallback_endpoint;  // --vision-fallback-endpoint unix:///tmp/g2m_vision.sock
    std::string bias_vl_path;              // --bias-vl /dev/shm/g2m/vision/bias_vl.bin (auto when vision enabled; empty -> +0 B HBM!)
    int ep8_dyn_replicas = -1;             // --ep8-dyn-replicas -1/0/4/8 (-1=auto on 8c Track B, 0 on 4c Track C / Track A)
    int vision_timeout_ms = 180000;        // --vision-timeout-ms N (3 min default for multi-image CPU/video batches)
    int max_decompress_mb = 64;            // --max-decompress-mb N (Zip-Bomb cap for gzip/zstd + HTTP payload)
    int chunk_active_slice_toks = 0;       // --chunk-active-slice-toks N (0 -> auto calibrated Gate 9 anti-stall slice)
    // Post-9 L2 + L3 CLI controls (ZERO net new G2M_* env vars!)
    int64_t prefix_cache_mb = -1;          // --prefix-cache-mb N (-1 = fall back to sealed G2M_PREFIX_CACHE_MB)
    std::string prefix_disk_dir;           // --prefix-disk-dir PATH (empty = fall back to sealed G2M_PREFIX_DISK_DIR)
    int64_t prefix_disk_max_mb = 16384;    // --prefix-disk-max-mb N (default 16 GiB, 0 = unlimited)
    bool prefix_disk_async = true;         // --prefix-disk-async 0|1 (default 1)
    int prefix_disk_io_threads = 4;        // --prefix-disk-io-threads N (default 4)
    std::string prefix_disk_fp_salt;       // --prefix-disk-fp-salt STR (diagnostic model-fingerprint salt)
    int prompt_lookup = 1;                 // --prompt-lookup 0|1 (default 1 when DSpark enabled)
    bool guided_decoding = true;           // --guided-decoding 0|1 (default 1)
    // Post-9 P10-B2: Smart Dynamic N with True Physical Bucket Shrinking (0 new G2M_* env vars!)
    std::string smart_dyn_k_mode = "auto"; // --smart-dyn-k auto|off|fixed1|fixed2|fixed3|fixed4|fixed6
    // Post-9 L6: Production teardown & RoCE sysfs telemetry CLI flags (0 new G2M_* env vars!)
    int shutdown_timeout_sec = 30;         // --shutdown-timeout-sec N (1..120, default 30s for 8-card /dev/accel scrub)
    std::string roce_sysfs_dir = "/sys/class/infiniband";  // --roce-sysfs-dir PATH
};

struct LocalPrefixStore {
    std::unordered_map<uint64_t, PrefixKvSnapshot> snapshots;
};

int server_env_int(const char* name, int def);
int64_t server_env_int64(const char* name, int64_t def);
std::string server_env_str(const char* name, const char* def = "");
double server_env_double(const char* name, double def);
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

// Issue #5 P0-4: per-request prompt-cache source classification for [req #...] logs & usage.prompt_cache_timing.
enum class PromptCacheSource : uint8_t {
    None = 0,
    Parked = 1,
    Radix = 2,
};

inline const char* prompt_cache_source_str(uint8_t src) noexcept {
    switch (static_cast<PromptCacheSource>(src)) {
        case PromptCacheSource::Parked: return "parked";
        case PromptCacheSource::Radix:  return "radix";
        default:                        return "none";
    }
}

struct RequestState {
    uint64_t id = 0;
    std::vector<int32_t> prompt_ids;
    std::vector<VlPrefixSpan> vl_prefix_spans;
    std::vector<ParkedVlSpan> vl_parked_spans;
    std::vector<RpcVlSpan> vl_rpc_spans;
    std::shared_ptr<VisionSidecarClient> vl_client;
    std::vector<std::pair<std::string, std::string>> vl_shm_leases;  // (endpoint, shm_path)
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

    // Runtime tracking (mutated only by scheduler thread)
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
    g2m::PromptLookupAdaptiveGate pl_gate{};     // Post-9 L3-A: copy-momentum & false-positive backoff gate
    g2m::SpecTreeAdaptiveController tree_ctl{};  // Phase 8 W1.3: per-stream unbiased EWMA + E[N]/C(N) adaptive tree controller
    g2m::DynKSlotTracker dyn_k_slot{};           // Post-9 P10-B2: unbiased right-censored EWMA + mtp2.conf tracker (+0 B HBM)
    std::string guided_wire_spec;                // Post-9 L3-B: canonical JSON/Schema/DSML guided spec (empty = 0% overhead)
    bool guided_need_tok0 = false;               // Post-9 L3-B: true when Token 0 must be grammar-checked during prefill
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
    std::chrono::steady_clock::time_point t_enqueued;
    std::chrono::steady_clock::time_point t_first_tok;
    std::chrono::steady_clock::time_point t_last_tok;  // Mutated only by delivery thread (rolling ITL telemetry)
    bool has_last_tok = false;
    std::atomic<bool> has_first_tok{false};

    // Producer-consumer token delivery (scheduler -> HTTP handler thread)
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
    std::atomic<uint64_t> restore_us{0};
    std::atomic<uint64_t> stage_upload_us{0};
    std::atomic<uint64_t> tail_prefill_us{0};
    std::atomic<uint8_t> cache_source{0};
    std::atomic<bool> prefill_stage_used{false};

    ~RequestState() { release_vl_shm(); }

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

struct PendingDelivery {
    std::shared_ptr<RequestState> req;
    int32_t toks[12]{};
    float lps[12]{};
    int n = 0;
    bool done = false;
    const char* reason = nullptr;
};

std::vector<int> parse_modules(const std::string& s);
bool parse_server_args(int argc, char** argv, ServerArgs& args, int& exit_code);
void append_json_escaped_ascii(std::string& dst, std::string_view s);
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
int round_bucket(int max_slot_plus_1, int slots_per_rank);
void publish_rank_telemetry(const Dsv41Engine& engine, int rank, ServerRpcBoard* rpc);

}  // namespace srv_detail
}  // namespace g2m
