// Native C++20 Multi-Card DeepSeek-V4.1-Flash Direct MME + TPC + Tier-2 HCCL Engine.
// Supports 8-card DP8xEP8, 4-card DP4xEP4, and 1-card debug (with shared+EP .g2w packs).
#pragma once

#include "g2m/bounded_w8a8.hpp"
#include "g2m/direct_mme.hpp"
#include "g2m/engram.hpp"
#include "g2m/ep_comm.hpp"
#include "g2m/host_kv_offload.hpp"
#include "g2m/kv_cache.hpp"
#include "g2m/kv_trace.hpp"
#include "g2m/mtp_varlen.hpp"
#include "g2m/dsv41_control_laws.hpp"
#include "g2m/eplb_double_buffer.hpp"
#include "g2m/mme_selector_guards.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/unified_prefix_cache.hpp"
#include "g2m/runtime.hpp"
#include "g2m/spec_sampling.hpp"
#include "g2m/vision_encoder.hpp"
#include "g2m/weights.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace g2m {

struct Dsv41Config {
    std::string weight_dir = "/dev/shm/g2m/dsv41_ep8";
    std::string ckpt_dir = "/mnt/dsv41/DeepSeek-V4.1-Flash";
    std::string engram_meta_path = "/dev/shm/g2m/engram_meta.bin";
    std::string engram_pack_path;
    double engram_cache_gb = 0.0;
    bool engram_cache_share = true;
    std::string engram_io_engine = "auto";
    std::string engram_direct_io = "auto";
    int engram_io_qd = 0;
    bool engram_residency_locked[2] = {false, false};
    TinyLfuRowCache* engram_shared_caches[2] = {nullptr, nullptr};
    std::string mme_desc_dir = "./mme_descs";
    std::string tpc_obj_dir;   // empty = auto-resolve (<exe>/../tpc, <exe>/tpc, ./tpc, ./build/tpc, G2M_TPC_OBJ_DIR)
    int world_size = 8;
    int rank = 0;
    int max_seq_len = 4096;
    int max_prefill_tokens = 256;
    int max_slots = 8;         // max concurrent local streams per card (8 -> C64 on 8 cards!; g2m_server adds +1 dummy_slot)
    int max_live_slots = 0;    // <=0 -> same as max_slots; g2m_server sets slots_per_rank (excluding dummy_slot)
    bool kv_quant_sim = true;  // true = exact FP8/FP4 KV quant-dequant matching model.py
    bool enable_dspark = true; // auto-enabled if MTP weights exist in shared pack & G2M_DSPARK != 0
    std::string dfly2_dir;     // non-empty (or env G2M_DFLY2_DIR): load AngelSlim DS-V4.1-Flash-DFly2-B6 drafter
    int dfly2_top_k = 3;       // DFly2 MoE experts per token (official dfly2_dsv41_flash_draft_config.json = 3!)
    std::string kv_trace_path; // non-tuning diagnostic CLI (--kv-trace PATH): G2MKVT v1 + 4B MoE routing histogram
    int host_kv_hbm_rows = 0;  // Phase 4A W2: Decode hot-row cap R_dec (0 -> default 4096; diagnostic CLI override >=1024 pow2)
    uint64_t host_kv_private_budget_bytes = 0;  // 0 = default (24 GiB/rank); >0 = dynamic cap from post-residency RAM
    int kv_paged = -1;         // Phase 4A W3: -1 = auto (on when host_offload && compact_idx), 0 = off, 1 = on (diagnostic CLI)
    int kv_pool_max_frames = 0;  // Optional diagnostic cap on paged idx_k pool frames (0 = auto/unbounded)
    bool fb128_force_f2 = false;  // Phase 4A W5b diagnostic CLI (--fb128-mode f2): latch CL-5 F2 (2x FB96) for L2 verification
    bool hcl_fp32 = false;        // Phase 6 W3.2 opt-in CLI (--hcl-fp32): legacy alias for --comm-rs-fp32 1
    int comm_rs_fp32 = -1;        // Wave 3A CLI (--comm-rs-fp32 0|1): orthogonal FP32 MoE RS/AR (-1 = inherit hcl_fp32)
    int pf_tbo = 0;               // Wave 3B-P2 opt-in CLI (--pf-tbo 0|1): 8c Fence 59 2x1024 half-layer TBO (default 0)
    int tbo_debug_stop_layer = -1; // Lane B18 diagnostic bisect hook (--tbo-debug-stop-layer L; -1 = off, zero overhead)
    bool pf_tbo_test_allow_4c = false; // Strictly g2m_dsv41_test-only 4c DP4xEP4 TBO reproducer (never in g2m_server!)
    int tp_size = 0;              // Phase 7 W1.2: Dense TP degree (0 = auto: 4 on 4c, 1 on 8c; 4 on 8c -> DP2xTP4xEP8)
    bool profile_device_tick = false;  // Phase 8 W0.1 opt-in CLI (--profile-device-tick): 50 MHz zero-fence HW ticks (0 new env!)
    bool c1_exact_moe = false;         // Phase 8 W1 diagnostic CLI (--c1-exact-moe): disable 4c kcap=8 split for bit-exactness test
    std::string bias_vl_path;          // Phase 9A opt-in CLI (--bias-vl PATH): 60 KiB [40,384] F32 VL MoE bias (empty -> +0 B HBM!)
    int ep8_dyn_replicas = -1;         // Phase 9C-3 CLI (--ep8-dyn-replicas -1/0/4/8): -1=auto on 8c Track B (0 on 4c Track C / Track A!)
    int pf_hilo_mask = 15;             // Track S CLI (--pf-hilo-mask 0..63): prefill selective HiLo bitmask (auto-promoted to 63 on 8c DP8xEP8)
    bool pf_hilo_mask_set = false;
    bool pf_w2_1pass = false;          // Track S CLI (--pf-w2-1pass 0|1): prefill MoE W2 single-pass FP8
    int pf_attn_fp8 = 2;               // W2b V1-1 CLI (--pf-attn-fp8 0|1|2): 0=BF16, 1=QK FP8+PV BF16, 2=QK+PV FP8 W=32 (default)
    int moe_fp8_143 = -1;              // P3 CLI (--moe-fp8-143 auto|0|1): -1=auto, 0=FP8_152 on Track B, 1=FP8_143+w2_hilo
    bool lmhead_bounded_cert = false;  // Opt-in CLI (--lmhead-bounded-cert 0|1): global Cauchy-Schwarz BoundedW8A8 fallback (default 0)
    bool route3b = false;              // W7.5 Route 3B CLI (--route3b 0|1): +8256-float bmax128 tail on DP idx_scores + L20 tau_2047
    bool route1c = false;              // W7.5 Route 1C CLI (--route1c 0|1): persistent FP8_143 + F32 k_scale (132 B/row) indexer
    bool pf_idx_fp8 = false;           // CLI (--pf-idx-fp8 0|1): opt-in FP8_143 MME prefill Indexer (gated by compact_idx+stream+templates)
    bool eplb_trickle = kDefaultEplbTrickle;  // Opt-in CLI (--eplb-trickle 0|1, default 0): E7b Mode S1 micro-drip P2P
    bool pf_att_sp_dedup = true;       // Wave 1.5 R1-1 CLI (--pf-att-sp-dedup 0|1): eliminate 4c pf_att_sp 7x host sync drain
    bool dsv41_mme_merge = true;       // Wave 1.5 R1-2 CLI (--dsv41-mme-merge 0|1): enable DirectPlan::set_mme_merge on safe static DSV4.1 plans
    bool route3b_l20_only = true;      // Wave 1.5 R1-2 CLI (--route3b-l20-only 0|1): limit Route 3B bmax128 tail writes to L20
    bool dyn_ovf_batch = true;         // Wave 1.5 R1-3 CLI (--dyn-ovf-batch 0|1): W2HiLo dyn_m_cap=256 + batched overflow + LPT A/B balance
    bool mme_splitk = false;           // Wave 1.5 R1-3 opt-in CLI (--mme-splitk 0|1): deterministic 2-slot FP32 SRAM fused Split-K (default 0: 4c E2E neutral/B6 regression)
    bool moe_w2_wht64 = false;         // Wave 2A R1-4 CLI (--moe-w2-wht64 0|1): WHT-64 1-Pass FP8_143 MoE W2 (auto-promoted on 8c DP8xEP8)
    bool moe_w2_wht64_set = false;
    bool moe_w2_wht32 = false;         // Wave 3A CLI (--moe-w2-wht32 0|1): WHT-32 (rot=2) 1-Pass FP8_143 MoE W2 for TP8 F_loc=288
    std::string moe_w2_wht64_scope = "hbm";  // Wave 2A R1-4 CLI (--moe-w2-wht64-scope hbm|all40): HBM pre-deq layers only vs all 40L
    bool moe_w2_wht64_scope_set = false;
    std::string moe_w2_wht64_hilo_keep;      // Wave 2A R1-4 CLI (--moe-w2-wht64-hilo-keep csv|hex): layers kept on W2HiLo
    bool moe_w2_wht64_hilo_keep_set = false;
    bool pf_idx_zero_survivor = true;  // Wave 2A R1-6 CLI (--pf-idx-zero-survivor 0|1): default 1 (0 sets cand_mode |= 0x8000 kill-switch)
    std::string dense_hilo_layers;     // Wave 2A R1-5 CLI (--dense-hilo-layers spec): symmetric per-op 40L HiLo overrides
    std::string sq_calib_path;         // Wave 2A R1-5 CLI (--sq-calib path): offline SmoothQuant static-fold JSON
    bool epilogue_f8_fuse = false;     // Wave 2A R1-5 CLI (--epilogue-f8-fuse 0|1): fused pre-norm 1-Pass FP8 epilogue
    bool rdec_surplus = true;          // Wave 4A CLI (--rdec-surplus 0|1): 120K-512K R_dec ladder & stream_mir surplus cure
    bool c1_attn_short_4k = true;      // Wave 4A CLI (--c1-attn-short-4k 0|1): Blade 2A-4K fused linear short-ctx Attn
    bool engram_l1_prelaunch = true;   // Wave 4A CLI (--engram-l1-prelaunch 0|1): Blade 3c Draft->Verify Engram L1 pre-launch
    bool draft_tp_moe = false;         // Wave 4A CLI (--draft-tp-moe 0|1): Blade 3d 3L Draft TP-MME MTP MoE (default 0 pre-silicon A/B)
};

// KvBudgetInfo hoisted to Layer-2 g2m/model_backend.hpp.

// Wave 1.5: Streaming per-layer per-op activation outlier & quantization sensitivity accumulator.
struct Dsv41ActOpStats {
    std::vector<float> chan_amax;       // per-channel max(|x[:, c]|) across all sampled rows
    double sum_x = 0.0;                 // 1st..4th raw moments for exact sample excess kurtosis
    double sum_x2 = 0.0;
    double sum_x3 = 0.0;
    double sum_x4 = 0.0;
    double sum_abs = 0.0;
    double fp8_err2 = 0.0;              // sum((x - q_fp8_143_1pass(x))^2) for simulated 1-pass FP8_143 rel_l2
    double row_ratio_sum = 0.0;         // sum of per-row (max(|row|) / median(|row|))
    float row_ratio_max = 0.0f;
    float global_amax = 0.0f;
    uint64_t n_elems = 0;
    uint64_t n_rows = 0;
};

// Optional diagnostic capture of intermediate layer outputs (for bit-faithful comparison vs Golden Oracle).
struct Dsv41StepDebug {
    bool enabled = false;
    bool capture_act_stats = false;  // Wave 1.5: capture per-layer activation stats (40L x 6 ops) for Wave 2A
    std::vector<int> layers = {0, 1, 2, 3, 8, 14, 20, 24, 39};
    std::map<std::string, std::vector<float>> f32_tensors;
    std::map<std::string, std::vector<int32_t>> i32_tensors;
    std::map<std::string, std::vector<int64_t>> i64_tensors;
    // Keyed by "l<0..39>.<op>" where op in {wqkv, wq_b, wo_a, wo_b, sh13, moe_w2}.
    std::map<std::string, Dsv41ActOpStats> act_stats;
};

struct Dsv41StepResult {
    int32_t next_token = 0;
    float max_logit = 0.0f;
    double step_ms = 0.0;
    std::vector<float> logits;  // filled if copy_logits=true
};

// PromptTokenLogprob moved to g2m/model_backend.hpp (L2 model-agnostic ABI)

struct Dsv41BatchResult {
    std::vector<int32_t> next_tokens;  // size B_local
    std::vector<float> max_logits;     // size B_local
    double step_ms = 0.0;
};

// Issue #10: Dsv41BatchStoch*, dsv41_unpack_markov_top192_q_dist*, Dsv41DraftResult,
// and RPC batch-stochastic glue SSOT helpers live in g2m/dsv41_control_laws.hpp (pure-CPU L0 testable).

struct Dsv41VerifyResult {
    std::vector<int32_t> target_tokens;  // size B_local * 6 (target argmax for positions 0..5 per local stream!)
    double verify_ms = 0.0;
};

// PrefixKvSnapshot and InteriorSwaCapture hoisted to Layer-2 g2m/model_backend.hpp.

inline constexpr uint64_t kDsv41HighSramMinUsable = (45ull << 20) + (448ull << 10);  // 45.4375 MiB (fits 45.29 MiB peak w/ 2.5 MiB code pool)

inline uint64_t align256_u(uint64_t x) { return (x + 255ull) & ~255ull; }
inline uint64_t align4k_u(uint64_t x) { return (x + 4095ull) & ~4095ull; }
inline void sram_route_addrs(uint64_t sram_base, bool high_sram,
                             uint64_t& s_cnt, uint64_t& s_hits, uint32_t& cnt_stride,
                             uint32_t e_loc_hint = 0u) {
    if (high_sram) {
        cnt_stride = (e_loc_hint > 128u) ? 384u : 128u;
        const uint64_t sb = align4k_u(sram_base);
        constexpr uint64_t kW13Pair = 45ull << 20;  // 2 * (2 * 2304 * 5120) = 45.00 MiB
        s_cnt = align256_u(sb + kW13Pair + (128ull << 10));
        s_hits = align256_u(s_cnt + uint64_t(cnt_stride) * 24ull * 4ull);
    } else {
        cnt_stride = (e_loc_hint > 128u) ? 384u : 64u;
        s_cnt = align256_u(sram_base);
        s_hits = align256_u(s_cnt + uint64_t(cnt_stride) * 24ull * 4ull);
    }
}

class Dsv41Engine {
public:
    Dsv41Engine(const Dsv41Config& cfg,
                const Device& dev,
                const Stream& syn_st,
                DirectRuntime& rt,
                EpCommunicator* comm,
                EpCommunicator* tp_comm = nullptr,
                EpCommunicator* dp_comm = nullptr);
    ~Dsv41Engine();
    Dsv41Engine(const Dsv41Engine&) = delete;
    Dsv41Engine& operator=(const Dsv41Engine&) = delete;

    // Reset all KV cache slots and Engram token histories.
    void reset();
    // Reset a single local KV cache slot [0..max_slots-1] and its Engram history.
    void reset_slot(int slot);

    // Phase 4A Wave 3 (ICD-1 §4 / 4b / 4e): Paged KV reservation, atomic slot swap, budget telemetry & 4e detach.
    bool kv_paged_enabled() const { return kv_.paged_idx; }
    // Phase 9A: Opt-in VL image/video span binding for upcoming prefill calls (nullptr = pure text, 0 overhead).
    void set_active_vl_spans(const std::vector<VlSpan>* spans) noexcept { active_vl_spans_ = spans; }
    const std::vector<VlSpan>* active_vl_spans() const noexcept { return active_vl_spans_; }
    // Opt-in discardable dummy-slot sink routing for non-owner multi-DP lockstep prefills.
    void set_dummy_sink_slot(int slot) noexcept { dummy_sink_slot_ = slot; }
    int dummy_sink_slot() const noexcept { return dummy_sink_slot_; }
    bool bias_vl_loaded() const noexcept { return bias_vl_buf_ != nullptr; }
    // Ephemeral scratch arena view (strictly dead between LLM steps) for zero-HBM VisionHpuMode::Stream.
    BorrowedScratchView ephemeral_prefill_scratch_view() const noexcept {
        return BorrowedScratchView{ephemeral_union_base_, ephemeral_union_len_, &in_llm_step_};
    }
    struct ScopedLlmStepGuard {
        std::atomic<bool>& flag;
        bool prev;
        explicit ScopedLlmStepGuard(std::atomic<bool>& f) noexcept
            : flag(f), prev(f.exchange(true, std::memory_order_acq_rel)) {}
        ~ScopedLlmStepGuard() noexcept { flag.store(prev, std::memory_order_release); }
        ScopedLlmStepGuard(const ScopedLlmStepGuard&) = delete;
        ScopedLlmStepGuard& operator=(const ScopedLlmStepGuard&) = delete;
    };
    ScopedLlmStepGuard scoped_llm_step_guard() noexcept { return ScopedLlmStepGuard(in_llm_step_); }
    bool in_llm_step() const noexcept { return in_llm_step_.load(std::memory_order_acquire); }
    bool kv_reserve(int slot, int total_tokens);
    void kv_release(int slot);
    // Release mapped KV/shared blocks for `slot` while preserving its pre-existing paged admission reservation.
    void kv_release_keep_reservation(int slot);
    // Exact increase in `kv_budget().admission_free_pages` if `kv_release(slot)` were called right now.
    int kv_release_freed_admission_pages(int slot) const noexcept;
    void kv_move_slot(int a, int b, bool discard_b = false);
    KvBudgetInfo kv_budget() const;
    void detach_host_kv_shared_blocks(int slot);

    // Prefill prompt tokens starting at pos=0 into slot 0 (replicated C1 mode).
    Dsv41StepResult prefill(const std::vector<int32_t>& token_ids,
                            bool copy_logits = false,
                            Dsv41StepDebug* dbg = nullptr,
                            std::vector<PromptTokenLogprob>* out_prompt_logprobs = nullptr);

    // Prefill prompt tokens starting at pos=0 into a specific local KV slot [0..max_slots-1].
    // Supports arbitrary prompt lengths up to max_seq_len (128K) via exact chunked prefill!
    // dp_mode=false: replicated across all ranks (AllReduce); dp_mode=true: independent per rank (AllGather+ReduceScatter)!
    Dsv41StepResult prefill_slot(int slot,
                                 const std::vector<int32_t>& token_ids,
                                 bool dp_mode = false,
                                 bool copy_logits = false,
                                 Dsv41StepDebug* dbg = nullptr,
                                 std::vector<PromptTokenLogprob>* out_prompt_logprobs = nullptr,
                                 bool disable_replay = false);

    // Resumable range prefill [start_off, end_off) of token_ids (supports Chunked Prefill & Prefix Cache!).
    Dsv41StepResult prefill_slot_range(int slot,
                                       const std::vector<int32_t>& token_ids,
                                       int start_off,
                                       int end_off,
                                       int& replay_min_pos,
                                       bool dp_mode = false,
                                       bool copy_logits = false,
                                       Dsv41StepDebug* dbg = nullptr,
                                       std::vector<PromptTokenLogprob>* out_prompt_logprobs = nullptr,
                                       bool disable_replay = false);
    Dsv41StepResult prefill_slot_range(int slot,
                                       const int32_t* token_ids,
                                       int total,
                                       int start_off,
                                       int end_off,
                                       int& replay_min_pos,
                                       bool dp_mode = false,
                                       bool copy_logits = false,
                                       Dsv41StepDebug* dbg = nullptr,
                                       std::vector<PromptTokenLogprob>* out_prompt_logprobs = nullptr,
                                       bool disable_replay = false,
                                       bool allow_cross_slice_ov128 = false);
    // W4.9 Escape-PF: heterogeneous fixed-bucket parallel DP prefill across all DP groups.
    // Every DP rank executes identical bucket_len (%4==0) chunks in lockstep; ranks with valid_len < bucket_len
    // mask padded rows via pf_tok_active_loc/glob (+0 B HBM) and evaluate LM Head at row (valid_len - 1).
    Dsv41StepResult prefill_slot_hetero_dp(int slot,
                                           int dummy_slot,
                                           const int32_t* token_ids,
                                           int start_off,
                                           int valid_len,
                                           int bucket_len,
                                           const int32_t* dp_valid_lens,
                                           int dp_groups_n,
                                           bool is_final,
                                           bool copy_logits,
                                           int& replay_min_pos);

    // P5-1/P5-2 KV slot HBM copy & host RAM prefix cache snapshot/restore.
    void copy_kv_slot(int src_slot, int dst_slot, int seq_len);
    void snapshot_kv_prefix(int slot, int prefix_len, int replay_min_pos, bool full_40l, PrefixKvSnapshot& out);
    void restore_kv_prefix(int slot, const PrefixKvSnapshot& snap, const std::vector<int32_t>& prefix_tokens);

    // Phase 2 Block-Shared Radix Prefix Cache batched double-buffered DMA snapshot/restore & interior SWA capture.
    PrefixKvLayout prefix_kv_layout() const;
    PrefixHash128 prefix_model_fingerprint() const;
    void warm_prefix_stage_bufs();
    bool host_kv_offload_enabled() const { return host_kv_.enabled(); }
    int host_kv_hbm_rows() const { return host_kv_hbm_rows_; }
    // Exact linear Decode compressed-KV token capacity (min(2 * r2_rows, r1_rows)) shared by prefill & server admission.
    int decode_linear_token_cap() const {
        return host_kv_.enabled() ? std::min(2 * kv_.cmp_hbm_cap(0), kv_.cmp_hbm_cap(3)) : 0;
    }
    HostKvStats host_kv_stats() const { return host_kv_.stats(); }
    HostKvStatsV2 host_kv_stats_v2() const { return host_kv_.stats_v2(); }
    void reset_host_kv_stats() { host_kv_.reset_stats(); }
    void print_host_kv_stats_v2(const char* tag = "summary") const;
    void print_r1c_stats() const;
    bool kv_trace_enabled() const { return kv_trace_.enabled(); }
    void flush_kv_trace();
    using SharedIdxStats = g2m::SharedIdxStats;
    using HbmBreakdown = g2m::HbmBreakdown;

    struct EffectiveManifest {
        std::string git_commit;
        std::string topology;
        std::string comm_backend;
        std::string dense_weight_dtype;
        std::string dense_act_prefill;
        std::string dense_act_decode;
        std::string moe_weight_dtype;
        std::string moe_act_dtype;
        std::string kv_dtype;
        std::string lm_head_dtype;
        std::string collective_dtype;
        int world_size = 1;
        int tp_size = 1;
        int dp_size = 1;
        int pf_hilo_mask = 15;
        int pf_attn_fp8 = 2;
        bool pf_w2_1pass = false;
        bool use_two_stage_lmhead = false;
        bool use_hcl_fp32 = false;
        bool comm_rs_fp32 = false;
        bool pf_1cat_moe = false;
        bool pf_tbo = false;
        uint32_t comm_max_lanes = 1u;
        bool use_moe_fp8_143 = false;
        bool use_moe_w2_hilo = false;
        bool use_hbm_bf16_dense = false;
        bool use_hbm_fp8_dense = false;
        int hbm_fp8_layers = 0;
        uint64_t tp4_flat_min_rows = 18432ull;
        int ep8_dyn_replicas = 0;
        bool eplb_trickle = false;
        bool dp_mme_idx_enabled = false;
        bool route3b = false;
        bool route3b_l20_only = true;
        bool route1c = false;
        bool pf_idx_fp8 = false;
        bool pf_att_sp_dedup = true;
        bool dsv41_mme_merge = true;
        bool dyn_ovf_batch = true;
        bool mme_splitk = false;
        bool moe_w2_wht64 = false;
        int moe_w2_wht_rot = 0;
        bool moe_w2_wht32 = false;
        int moe_w2_wht32_layers = 0;
        std::string moe_w2_wht64_scope = "hbm";
        std::string layer_wht64_mask_hex = "0x0000000000";
        std::string layer_wht_mask_hex = "0x0000000000";
        int wht64_layer_count = 0;
        bool pf_idx_zero_survivor = true;
        std::string dense_hilo_summary;
        std::string sq_calib_sha256;
        bool epilogue_f8_fuse = false;
        bool kv_paged = false;
        bool host_kv_offload = false;
        int host_kv_hbm_rows = 0;
        bool stream_idx_mirror = false;
        bool rdec_surplus = true;
        bool rdec_surplus_applied = false;
        bool stream_mir_unbound = false;
        bool c1_route3b = false;
        bool c1_attn_short_4k = true;
        bool c1_attn_short_4k_active = false;
        bool engram_l1_prelaunch = true;
        bool draft_tp_moe = false;
        int draft_tp_moe_f_loc = 0;
        std::string draft_tp_moe_reason = "disabled";
        bool dspark_enabled = false;
        std::string weight_dir;
        std::string ckpt_dir;
        std::string weight_fingerprint;
    };

    struct PathCoverageCounters {
        uint64_t verify_b6_steps = 0;
        uint64_t verify_b12_steps = 0;
        uint64_t verify_t6_steps = 0;
        uint64_t verify_t12_steps = 0;
        uint64_t verify_t24p_steps = 0;
        uint64_t pf_attn_fp8_sp_calls = 0;
        uint64_t two_stage_lmhead_calls = 0;
        uint64_t bf16_full_lmhead_calls = 0;
        bool verify_b6_applicable = false;
        bool verify_b12_applicable = false;
        bool verify_t6_applicable = false;
        bool verify_t12_applicable = false;
        bool pf_attn_fp8_sp_applicable = false;
        bool two_stage_lmhead_applicable = false;
    };

    EffectiveManifest effective_manifest() const;
    PathCoverageCounters path_coverage() const noexcept;
    HbmBreakdown hbm_breakdown() const noexcept {
        HbmBreakdown out = hbm_post_init_snap_;
        out.code_pool_used_bytes = rt_.code_pool_used_bytes();
        return out;
    }
    HostPcieMapStats host_pcie_map_stats() const noexcept {
        return rt_.host_pcie_map_stats();
    }
    SramCodePoolStats sram_code_pool_stats() const noexcept {
        return rt_.sram_code_pool_stats();
    }

    SharedIdxStats shared_idx_stats() const noexcept { return shared_idx_stats_; }
    void reset_shared_idx_stats() noexcept { shared_idx_stats_ = SharedIdxStats{}; }
    int slot_kv_seq_len(int slot) const noexcept {
        return (slot >= 0 && slot < int(slot_kv_seq_len_.size())) ? slot_kv_seq_len_[size_t(slot)] : 0;
    }
    void set_slot_kv_seq_len(int slot, int seq_len) noexcept {
        if (slot >= 0 && slot < int(slot_kv_seq_len_.size())) slot_kv_seq_len_[size_t(slot)] = std::max(0, seq_len);
    }
    void truncate_slot_for_resume(int slot, int start_off);

    void snapshot_kv_radix(int slot, int prefix_len, bool full_40l,
                           int first_block, int num_blocks, uint8_t* const* block_ptrs,
                           uint8_t* ckpt_dst, size_t ckpt_bytes, bool save_ckpt = true,
                           const int32_t* prefix_tokens = nullptr);
    void restore_kv_radix(int slot, int prefix_len, bool full_40l,
                          int num_blocks, const uint8_t* const* block_ptrs,
                          const uint8_t* ckpt_src, size_t ckpt_bytes,
                          const int32_t* prefix_tokens,
                          bool zero_copy_views = false,
                          bool allow_sharded_ag = true,
                          const uint64_t* block_dev_vas = nullptr);
    void arm_interior_swa_capture(const std::vector<int>& positions);
    std::vector<InteriorSwaCapture> take_interior_swa_captures();

    // Deterministic long-context benchmark helper (e.g. seeding 128K KV from a real 256-tok prefill + YaRN RoPE shift).
    void seed_long_ctx_kv_for_bench(int kv_slot, int prefix_len, int target_pos);

    // Single-token C1 decode step at `pos` using pre-built zero-rebuild DirectPlans + Tier-2 HCL overlap!
    Dsv41StepResult decode_step(int32_t token_id,
                                int pos,
                                bool copy_logits = false,
                                Dsv41StepDebug* dbg = nullptr);

    // Multi-stream DP8xEP8 / DP4xEP4 batched decode step!
    // Each card decodes B_local in {1, 2, 4, 8} independent local streams (slots 0..B_local-1) with arbitrary
    // per-stream positions pos[0..B_local-1], achieving C = world_size * B_local (C8, C16, C32, C64 on 8 cards!).
    // Uses zero-rebuild DirectPlans, BM=4 MXFP8 weight reuse, Grouped MXFP4 MoE, Batched MME LM Head,
    // and full Tier-2 SM2<->SM3 LongSO hardware chaining (AllGather || Shared Expert -> Grouped MoE -> ReduceScatter)!
    Dsv41BatchResult decode_batch(const int32_t* token_ids,
                                  const int32_t* positions,
                                  int B_local,
                                  bool copy_slot0_logits = false,
                                  std::vector<float>* out_slot0_logits = nullptr);

    // Pre-build DPxEP bucket plans for B_local in {1, 2, 4, 8} (also called lazily by decode_batch).
    void prepare_dp_bucket(int B_local);

    // Download full F32 logits [129280] for a specific row [0..47] after decode_batch() / dspark_verify_*().
    void download_slot_logits(int slot, std::vector<float>& out);
    // Download `count` contiguous F32 logit rows [first_slot .. first_slot + count - 1] in a single PDMA D2H.
    void download_slot_logits_range(int first_slot, int count, std::vector<float>& out);
    // Download packed [64, 24 or 96, n_slots] sparse rescored BF16 top candidates (lanes 1..lmhead_k_part_) from sc_.argmax_{val,idx}.
    bool download_verify_topk_sparse(int n_slots, std::vector<float>& vals_out,
                                     std::vector<int32_t>& idxs_out, int& k_per_part_out);
    // Download packed [64, 24 or 96, n_slots] sparse top candidates starting at `first_slot` (supports full DP B=4/8/16/32!).
    bool download_verify_topk_sparse_range(int first_slot, int n_slots, std::vector<float>& vals_out,
                                           std::vector<int32_t>& idxs_out, int& k_per_part_out);
    // Collective TP4 logit AllGather [count, 32320] per rank -> sc_.tp4_logits_full (all 4 ranks MUST call symmetrically!).
    void gather_tp4_logits(int first_slot, int count);
    // Collective TP4 sparse top-k AllGather for stochastic verification (all 4 ranks MUST call symmetrically!).
    void gather_tp4_verify_topk(int n_slots);
    bool use_tp4_dense() const { return use_tp4_dense_; }
    bool tp4_dense_enabled() const { return use_tp4_dense_; }
    int tp_size() const { return tp_size_; }
    int dp_groups() const { return dp_groups_; }
    int tp_rank() const { return tp_rank_; }
    int dp_rank() const { return dp_rank_; }
    bool is_dp2_tp4() const { return use_tp4_dense_ && dp_groups_ > 1; }
    bool use_tp4_moe() const { return use_tp4_moe_; }
    EpCommunicator* tp_comm_eff() const { return tp_comm_ ? tp_comm_ : comm_; }
    EpCommunicator* dp_comm() const { return dp_comm_; }
    // Active collective transport name for startup telemetry ("single" when world_size <= 1).
    bool comm_is_native() const noexcept {
        return comm_ && cfg_.world_size > 1 && comm_->backend_kind() == CommBackendKind::Native;
    }
    const char* comm_backend_name() const noexcept {
        if (!comm_ || cfg_.world_size <= 1) return "single";
        return comm_is_native() ? "native" : "hcl";
    }
    // Aggregated paired fast/slow-path collective telemetry across world/TP/DP communicators.
    CommStats comm_stats() const noexcept {
        CommStats s{};
        if (comm_) s += comm_->comm_stats();
        if (tp_comm_) s += tp_comm_->comm_stats();
        if (dp_comm_) s += dp_comm_->comm_stats();
        return s;
    }
    void get_engram_prev3(int slot, int pos, int32_t out_prev3[3]) const;
    void set_c1_g1_engram_prev(int pos, const int32_t prev3[3]);
    // True only when fast DP prefill kernels exist (8-card HBM FP8 MoE); 4-card SRAM MoE uses fast SP4 instead.
    bool supports_fast_dp_prefill() const {
        const int e_loc = ep_local_experts();
        return use_hbm_fp8_moe_ && (e_loc >= 48 && e_loc <= 64);
    }

    // ---- Phase 4/5: Speculative Decoding (DSpark MTP 0..2 or AngelSlim DFly2-B6, verify K=6) ----
    bool dspark_enabled() const { return dspark_enabled_ || dfly2_enabled_; }
    bool dfly2_enabled() const { return dfly2_enabled_; }
    const char* drafter_name() const { return dfly2_enabled_ ? "dfly2" : (dspark_enabled_ ? "dspark" : "none"); }
    void prepare_dspark_c1();
    bool c1_wide_supported(int target_n) const;
    bool c1_wide_built(int target_n) const {
        if (target_n == 8) return dspark_c1_.c1_wide[0].built;
        if (target_n == 12) return dspark_c1_.c1_wide[1].built;
        return true;
    }
    static constexpr uint64_t c1_wide_est_code_bytes(int target_n) noexcept {
        if (target_n >= 12) return 7680ull << 10;   // Phase 8 W2.0 DB-patched wide bucket (~6.5-7.5 MiB)
        if (target_n >= 8)  return 6400ull << 10;   // Phase 8 W2.0 DB-patched wide bucket (~5.95 MiB measured)
        return 0ull;
    }
    void ensure_dspark_c1_wide(int target_n);
    void prepare_dspark_dp(int B_local, bool allow_c1_t12 = false);
    void ensure_dspark_dp_ctx(int B_local, int ctx_bucket, int k_ver_override = 0);
    bool c1_t12_supported() const {
        const bool solo_avail = kv_.has_solo_region() &&
                                (!kv_.paged_idx || kv_.solo_region_active() ||
                                 kv_.idx_pool.can_borrow_solo_now(KvGeometry::kSoloFrames, 1));
        const int t12_hcap = solo_avail
            ? kv_.solo_cmp_rows
            : std::min(kv_.hbm_cmp_r2, kv_.hbm_cmp_r1);
        // Phase 8 W0/W1 ruling: disable legacy B2/T12 (29.95 ms, +5.1 MiB code_pool) on 4-card TP4xEP4;
        // 4c caps at fast C1 ZB N<=8 and preserves 0-eviction code_pool headroom across 1M C64 interactive & throughput.
        return is_dp2_tp4() && use_tp4_dense_ && dspark_enabled_ && !dfly2_enabled_ && use_sram_fp8_moe_ &&
               use_moe_fp8_143_ && use_hbm_bf16_dense_ &&
               (rt_.sram_usable() >= kDsv41HighSramMinUsable) &&
               (!host_kv_.enabled() || t12_hcap >= 12 * 512) && c1_t12_enabled_;
    }
    int c1_t12_max_pos() const {
        if (!c1_t12_supported()) return 0;
        return std::min<int>(kv_max_pos(), int(sc_.idx_scores_stride));
    }

    static constexpr int kC1TreeMaxPos = 16300;
    static constexpr int kVerifyBatchMax = 64;     // Phase 4A W5b: C17-C32 FB96 + C33-C64 FB128
    static constexpr int kVerifyBlockK = 6;        // max verify tokens per slot (B<=16: K=6, B=32: K=3, B=64: K=2)
    static constexpr int kMaxVerifyTokens = 128;   // Constant-T W5b cap: 16*6=96, 32*3=96, 64*2=128
    static_assert(kMaxVerifyTokens >= 16 * kVerifyBlockK && kMaxVerifyTokens >= 32 * 3 && kMaxVerifyTokens >= 64 * 2,
                  "Verify scratch & stack buffers sized for Constant-T FB96/FB128 (B<=16 K=6, B=32 K=3, B=64 K=2)");
    int c1_tree_max_pos() const {
        return std::max(0, kv_max_pos() - 24);
    }
    bool c1_tree_supported() const {
        return dspark_enabled_ && !dfly2_enabled_ &&
               (!host_kv_.enabled() || kv_.has_c1_linear_region()) && c1_tree_enabled_;
    }
    bool c1_tree_supported_for(int slot, int pos, int target_n = kVerifyBlockK) const {
        const bool solo_avail = !kv_.paged_idx || !kv_.has_solo_region() ||
                                kv_.solo_region_active() ||
                                kv_.idx_pool.can_borrow_solo_now(KvGeometry::kSoloFrames, 1);
        const int lim = c1_tree_max_pos();
        const int eff_n = std::clamp(target_n, kVerifyBlockK, 12);
        // Post-9C L5: N=6 (kVerifyBlockK) is unlocked across full [0..lim] under host_offload=1
        // (+0 B HBM, +0 B code_pool); wide buckets (N=8/12) still require linear identity residency.
        const bool offload_ok = !host_kv_.enabled() || (eff_n == kVerifyBlockK) ||
                                host_kv_.solo_identity_resident_for(kv_, slot, pos + 2 * eff_n);
        return c1_tree_supported() && solo_avail && slot == 0 && pos >= 0 && pos <= lim && offload_ok;
    }

    // Single-stream C1 DSpark: draft 5 tokens (~2.3 ms) -> verify 6 tokens (~18 ms) -> commit accepted 1..6 (~0.12 ms)!
    // force_tree: -1 = linear (default for callers not handling tree), 0 = adaptive auto, 1 = force tree for tests!
    Dsv41DraftResult dspark_draft_c1(int32_t anchor_tok, int next_pos, int force_tree = -1);
    // Phase 8 W1.1/W1.2: Unified 0Tr-FGCB-Tree zero-training dynamic Best-First C1 drafter, general verifier & committer.
    // force_mode: 0 = auto (tree when supported), -1 = force linear, +1 = force tree.
    void dspark_draft_c1_gen_tree(int32_t anchor_tok, int next_pos, int target_n,
                                  bool is_stoch, float temperature, int top_k, float top_p,
                                  const float* u128,
                                  SpecTreeTopology& out_tree,
                                  DraftSparseDist out_q[SpecTreeTopology::kMaxNodes],
                                  int force_mode = 0);
    Dsv41VerifyResult dspark_verify_c1_gen_tree(const SpecTreeTopology& tree, int start_pos,
                                                bool gather_sparse_topk = false);
    void dspark_commit_c1_gen_tree(int start_pos, const SpecTreeTopology& tree,
                                   const int* path, int committed);
    // Temperature-aligned Leviathan C1 drafting: shared MTP backbone -> per-step host logit/top-192 readout.
    void dspark_draft_c1_backbone(int32_t anchor_tok, int next_pos);
    void dspark_draft_c1_markov_step(int step, int32_t prev_tok, std::vector<float>& out_logits);
    void dspark_draft_c1_markov_step_topk(int step, int32_t prev_tok, float out_vals[192], int32_t out_ids[192]);
    void dspark_draft_c1_stochastic(int32_t anchor_tok, int next_pos,
                                    float temperature, int top_k, float top_p,
                                    const float u5[5], int32_t out_toks[5],
                                    float out_probs[5 * 192], int32_t out_ids[5 * 192],
                                    bool* out_is_tree = nullptr, int force_tree = -1);
    Dsv41VerifyResult dspark_verify_c1(const int32_t toks6[6], int start_pos,
                                       bool gather_sparse_topk = false, bool is_tree = false);
    void dspark_commit_c1(int start_pos, int committed);
    void dspark_commit_c1_tree(int start_pos, int committed, int branch);
    Dsv41VerifyResult dspark_verify_c1_t12(const int32_t toks12[12], int start_pos, bool gather_sparse_topk = false);
    void dspark_commit_c1_t12(int start_pos, int committed);

    // Multi-stream DP/TP4 DSpark (B_local in {1, 2, 4, 8, 16, 32, 64}; slot_base for F2 2x FB96 split):
    // When stoch_cfg == nullptr or all slots are T=0 greedy, runs the original zero-overhead greedy path.
    Dsv41DraftResult dspark_draft_batch(const int32_t* anchor_toks, const int32_t* next_positions, int B_local,
                                        int slot_base = 0, int max_steps_override = 0,
                                        const Dsv41BatchStochDraftConfig* stoch_cfg = nullptr);
    // Phase 9C W9C-4A: Multi-stream 0Tr-FGCB-Tree (N=6, width-2) for 8c Track B (B_local in {4, 8})
    bool batch_tree_supported(int B_local) const {
        return !use_tp4_dense_ && cfg_.world_size == 8 && !dfly2_enabled_ && dspark_enabled_ &&
               !host_kv_.enabled() && (B_local == 4 || B_local == 8) && (k_.tree_build_batch != 0);
    }
    void dspark_draft_batch_tree(const int32_t* anchor_toks, const int32_t* next_positions, int B_local,
                                 const uint8_t* is_stoch_mask, const float* temperatures,
                                 const int32_t* top_ks, const float* top_ps,
                                 const float* u64_batch,
                                 SpecTreeTopology* out_trees,
                                 DraftSparseDist (*out_q)[SpecTreeTopology::kMaxNodes],
                                 const uint8_t* allow_tree_mask = nullptr,
                                 int force_mode = 0);
    Dsv41VerifyResult dspark_verify_batch_gen_tree(const SpecTreeTopology* trees,
                                                   const int32_t* start_positions, int B_local,
                                                   const uint8_t* active_mask = nullptr,
                                                   const int32_t* verify_lens = nullptr,
                                                   bool gather_sparse_topk = false);
    void dspark_commit_batch_gen_tree(const int32_t* start_positions,
                                      const SpecTreeTopology* trees,
                                      const int (*paths)[SpecTreeTopology::kMaxNodes],
                                      const int32_t* committed, int B_local);
    Dsv41VerifyResult dspark_verify_batch(const int32_t* toks6_batch, const int32_t* start_positions, int B_local,
                                          const uint8_t* active_mask = nullptr,
                                          const int32_t* verify_lens = nullptr,
                                          int slot_base = 0,
                                          bool gather_sparse_topk = false,
                                          int k_ver_override = 0);
    Dsv41VerifyResult dspark_verify_batch_from_layer(int start_layer,
                                                     const int32_t* toks6_batch, const int32_t* start_positions,
                                                     int B_local,
                                                     const uint8_t* active_mask = nullptr,
                                                     const int32_t* verify_lens = nullptr,
                                                     int slot_base = 0,
                                                     bool gather_sparse_topk = false,
                                                     int k_ver_override = 0);
    void dspark_commit_batch(const int32_t* start_positions, const int32_t* committed, int B_local,
                             int slot_base = 0, int k_ver_override = 0);

    // W7.1 (8c) + W7.2 (4c W7-Lite-4c) True Hybrid Batch (shared Dense + MoE L0..L20, native YOCO L21..L39 shrink).
    struct Dsv41HybridStepRequest {
        int t_budget = 128;                 // 128 (4c Lite / 8c) or 256 (8c)
        const int32_t* dec_toks = nullptr;
        const int32_t* dec_start_pos = nullptr;
        int B_local = 0;
        const uint8_t* dec_active_mask = nullptr;
        const int32_t* dec_verify_lens = nullptr;
        int dec_slot_base = 0;
        bool gather_sparse_topk = false;
        int k_ver_override = 0;
        int pf_slot = -1;
        const int32_t* pf_tokens = nullptr; // prompt token array of length >= pf_start_off + pf_n_tokens (or >= pf_n_tokens when pf_tokens_is_slice=true)
        int pf_start_off = 0;
        int pf_n_tokens = 0;
        int pf_total_len = 0;
        int pf_replay_min_pos = 0;
        bool pf_reset_slot = false;
        bool pf_tokens_is_slice = false;    // when true, pf_tokens[0..pf_n_tokens-1] is already the current chunk slice
        bool any_rank_yoco_tail = false;    // lockstep: true if ANY DP rank enters final 256 YOCO tail
    };
    bool supports_hybrid_step() const noexcept;
    bool hybrid_step_code_pool_ready(int t_budget) const noexcept;
    static uint64_t hybrid_est_code_bytes(int t_budget) noexcept;
    Dsv41VerifyResult dspark_hybrid_verify_prefill_step(const Dsv41HybridStepRequest& req);
    Dsv41StepResult dspark_hybrid_finalize_pf_head(int pf_slot, int t_budget, bool copy_logits);
    void dspark_hybrid_seed_prefill_context(int pf_slot, int t_budget, int pf_n_tokens, int pf_start_off,
                                            bool release_stage = true);

    // Per-component timing breakdown from C1 decode (rank 0).
    void profile_c1_breakdown(int pos);
    // Per-component timing breakdown for DPxEP multi-stream buckets (B=1/2/4/8, rank 0).
    void profile_dp_breakdown();
    // Phase 4 DSpark diagnostic: exact verify vs decode_step diff + per-phase microsecond profile (C1..C64).
    void profile_dspark_breakdown();
    void dump_c1_idx_state(int slot, int32_t out_cc[4], std::vector<int32_t>& out_cb, std::vector<int32_t>& out_ci);

    const Dsv41Config& config() const { return cfg_; }
    void set_prefill_tick_capture_last_chunk(bool en) { pf_tick_capture_last_chunk_ = en; }
    const std::vector<DirectTickEvent>& last_pf_tick_events() const { return last_pf_tick_events_; }
    double last_pf_tick_chunk_ms() const { return last_pf_tick_chunk_ms_; }
    int last_pf_tick_chunk_T() const { return last_pf_tick_chunk_T_; }
    int last_pf_tick_chunk_pos0() const { return last_pf_tick_chunk_pos0_; }
    const EngramTable& engram() const { return *engram_; }
    int kv_max_pos() const { return std::min(rope_.max_pos, std::min(kv_.max_cmp_r1, 2 * kv_.max_cmp_r2)); }
    bool mtp_varlen_enabled() const { return use_mtp_varlen_; }
    void set_smart_dyn_k_conf(bool en) { smart_dyn_k_conf_ = en; }
    bool smart_dyn_k_conf_enabled() const { return smart_dyn_k_conf_; }
    bool mtp_conf_debug() const { return mtp_conf_debug_; }
    uint64_t mtp2_conf_proj_addr() const { return mtp2_conf_proj_addr_; }
    const MTPVarlenScheduler& mtp_varlen() const { return mtp_varlen_; }
    bool tp4_sparse_topk_supported(int n_slots) const noexcept {
        return use_tp4_dense_ && comm_ != nullptr && use_two_stage_lmhead_ &&
               fp8_head_addr_ != 0 && lmhead_k_part_ > 0 && lmhead_k_part_ <= 63 &&
               n_slots > 0 && n_slots <= sc_.argmax_max_slots;
    }
    uint64_t code_pool_eviction_count() const { return cp_hyst_.total_evictions + rt_.code_pool_evictions(); }
    bool fb128_degraded_to_f2() const { return cp_hyst_.fb128_degraded_to_f2; }
    // P0-1: Zero-TPC-ABI pos_buf / tree_pos_buf isolation fast-patch tags (free range [120..247] < kFastPatchTagLimit=256).
    // Tag 120 patches offset-0 bindings; wave-offset bindings t1(sc_.pos_buf + t0*4) use kTagPosBuf + t0.
    // NEVER reuse tag 60.
    static constexpr int kTagPosBuf = 120;
    static constexpr int kTagPosBufWaveMax = kTagPosBuf + kMaxVerifyTokens - 1;
    static int pos_buf_tag_for_offset(uint32_t t0) {
        if (t0 >= uint32_t(kMaxVerifyTokens)) {
            throw std::out_of_range("dsv41: pos_buf wave offset exceeds kMaxVerifyTokens");
        }
        return kTagPosBuf + int(t0);
    }
    static void patch_plan_pos_buf(DirectPlan* pl, uint64_t base_addr) {
        if (!pl) return;
        pl->patch_addr(kTagPosBuf, base_addr);
        for (int t0 = 1; t0 < kMaxVerifyTokens; ++t0) {
            pl->patch_addr(kTagPosBuf + t0, base_addr + uint64_t(t0) * 4ull);
        }
    }

    uint64_t pos_buf_dev_addr() const noexcept { return sc_.pos_buf; }
    uint64_t tree_pos_buf_dev_addr() const noexcept { return sc_.tree_pos_buf; }
    void set_c1_chain_commit_for_test(bool en);
    void pdma_h2d_for_test(uint64_t dev_addr, const void* host, uint32_t bytes);
    uint64_t synapse_free_bytes_for_test() const;

    // Live DP bucket & idx_mme_dp_seg residency bitmask for zero-eviction SmartDynK code_pool budgeting (+0 B HBM).
    uint32_t dp_plan_residency_mask() const noexcept {
        uint32_t m = kDynKResidencyValidBit;
        for (int bi = 0; bi < kNumDsparkDpBuckets; ++bi) {
            if (dspark_dp_[bi].built) m |= (1u << bi);
            if (dspark_dp_[bi].ctx_built[3]) m |= (1u << (8 + bi));
        }
        for (int ki = 0; ki < kNumDpIdxK; ++ki) {
            if (idx_mme_dp_seg_[ki][0] != nullptr) m |= (1u << (16 + ki));
        }
        return m;
    }
    // Lockstep multi-rank CL-5 helper: prepares FB128 (base + cb=3) or latches F2 degradation if >85 MiB / >=3 evicts.
    // Returns true if FB128 is ready; false if degraded to F2 (2x FB96).
    bool prepare_fb128_or_degrade();
    // Idempotent cross-rank lockstep F2 latch (called by all ranks whenever ANY rank degrades to F2).
    void latch_fb128_f2();

private:
    struct Kernels {
        uint64_t mxfp8_gemv = 0;
        uint64_t mxfp8_gemv_sk = 0;
        uint64_t mxfp8_gemm_b = 0;
        uint64_t mxfp8_swiglu = 0;
        uint64_t mxfp8_swiglu_b = 0;
        uint64_t mxfp8_deq = 0;
        uint64_t mxfp8_deq_f8_pc = 0;
        uint64_t mxfp8_deq_f8_pc_sq = 0;
        uint64_t bf16_to_f8 = 0;
        uint64_t bf16_to_f8_hilo = 0;
        uint64_t f8_col_gemm = 0;
        uint64_t q_rescale_rope = 0;
        uint64_t woa_rescale_quant = 0;
        uint64_t hc_post_f8 = 0;
        uint64_t mega_mhc_f8 = 0;
        uint64_t mega_mhc_s24 = 0;
        uint64_t wob_rescale_bf16 = 0;
        uint64_t tp4_unpack_wqb = 0;
        uint64_t sh_swiglu_f8 = 0;
        uint64_t final_norm_f8_hilo = 0;
        uint64_t rmsnorm_rescale_f8 = 0;
        uint64_t kv_norm_rope_commit_f8 = 0;
        uint64_t engram_gate_f8 = 0;
        uint64_t iq_rescale_rope = 0;
        uint64_t mxfp4_deq_fp8 = 0;
        uint64_t mxfp4_deq2_fp8 = 0;
        uint64_t mxfp4_chan_scale = 0;
        uint64_t mxfp4_deq_f8_143 = 0;
        uint64_t mxfp4_deq2_f8_143 = 0;
        uint64_t mxfp4_deq_tp4_batched_f8_143 = 0;
        uint64_t fp8_deinterleave_t = 0;
        uint64_t bf16_to_f8_dyn = 0;
        uint64_t route_pkt_f8 = 0;
        uint64_t moe_gather_sram_f8 = 0;
        uint64_t c1_zb_gather_qman = 0;
        uint64_t moe_sram_swiglu_f8 = 0;
        uint64_t moe_mme_swiglu_f8 = 0;
        uint64_t moe_mme_swiglu_f8_tp = 0;
        uint64_t moe_mme_reduce_f8 = 0;
        uint64_t bf16_swiglu = 0;
        uint64_t bf16_col_gemm = 0;
        uint64_t sk_rmsnorm = 0;
        uint64_t bf16_gemm4 = 0;
        uint64_t moe_plan = 0;
        uint64_t mxfp4_moe_up = 0;
        uint64_t mxfp4_moe_dn = 0;
        uint64_t mxfp4_vmoe_up = 0;
        uint64_t mxfp4_vmoe_dn = 0;
        uint64_t mxfp4_vmoe_f8_up = 0;
        uint64_t mxfp4_vmoe_f8_dn = 0;
        uint64_t h8_moe_up = 0;
        uint64_t h8_moe_dn = 0;
        uint64_t h8_vmoe_up = 0;
        uint64_t h8_vmoe_dn = 0;
        uint64_t f8_moe_up = 0;
        uint64_t f8_moe_up_tp = 0;
        uint64_t f8_moe_dn = 0;
        uint64_t f8_vmoe_up = 0;
        uint64_t f8_vmoe_dn = 0;
        uint64_t f8_vmoe_f8_up = 0;
        uint64_t f8_vmoe_f8_dn = 0;
        uint64_t bf16_to_h8 = 0;
        uint64_t moe_mme_gather = 0;
        uint64_t moe_route_pack = 0;
        uint64_t route_pkt = 0;
        uint64_t moe_gather_sram = 0;
        uint64_t moe_mme_swiglu = 0;
        uint64_t moe_sram_swiglu = 0;
        uint64_t moe_mme_reduce = 0;
        uint64_t moe_mme_reduce_slice = 0;
        uint64_t woa_transpose = 0;
        uint64_t moe_reduce = 0;
        uint64_t embed_init = 0;
        uint64_t engram_gate = 0;
        uint64_t hc_mix_proj = 0;
        uint64_t hc_mix_proj_bf16 = 0;
        uint64_t hc_sinkhorn_pre_norm = 0;
        uint64_t hc_post = 0;
        uint64_t bf16_gemv_f32 = 0;
        uint64_t bf16_gemv_bf16 = 0;
        uint64_t route_gate = 0;
        uint64_t route_gate_eplb = 0;
        uint64_t route_gate_vl = 0;       // lazy: loaded ONLY when bias_vl_buf_ is present (+0 B when VL disabled!)
        uint64_t route_gate_eplb_vl = 0;  // lazy: loaded ONLY when bias_vl_buf_ is present (+0 B when VL disabled!)
        uint64_t route_pkt_f8_eplb = 0;
        uint64_t rmsnorm = 0;
        uint64_t rope_64 = 0;
        uint64_t kv_commit = 0;
        uint64_t kv_commit_f4 = 0;
        uint64_t compressor = 0;
        uint64_t indexer_score = 0;
        uint64_t indexer_score_f4 = 0;
        uint64_t indexer_mme_reduce = 0;
        uint64_t indexer_mme_reduce_paged = 0;
        uint64_t indexer_mme_reduce_bf16 = 0;
        uint64_t indexer_mme_reduce_f8_bf16 = 0;
        uint64_t indexer_mme_reduce_f8_r1c = 0;
        uint64_t indexer_mme_reduce_f8_152_sqz = 0;
        uint64_t iq_to_f8 = 0;
        uint64_t indexer_pack_cand_k = 0;
        uint64_t indexer_pack_cand_k_f4 = 0;
        uint64_t indexer_pack_cand_k_f4_f8 = 0;
        uint64_t idx_unpack_f4 = 0;
        uint64_t idx_unpack_f4_f8 = 0;
        uint64_t idx_unpack_page_sram = 0;
        uint64_t idx_gather_iq = 0;
        uint64_t indexer_mme_reduce_shared = 0;
        uint64_t idx_page_scatter = 0;
        uint64_t win_unpack_f8 = 0;
        uint64_t indexer_topk_p1 = 0;
        uint64_t indexer_bmax128_filter = 0;
        uint64_t indexer_topk = 0;
        uint64_t indexer_topk_pf0 = 0;
        uint64_t indexer_topk_pf1 = 0;
        uint64_t indexer_topk_pf2 = 0;
        uint64_t csa2_attn = 0;
        uint64_t csa2_attn_f4 = 0;
        uint64_t csa2_attn_swa = 0;
        uint64_t csa2_attn_h4 = 0;
        uint64_t csa2_attn_h4_f4 = 0;
        uint64_t csa2_attn_h4_swa = 0;
        uint64_t mme_attn_pack_kv = 0;
        uint64_t mme_attn_pack_kv_f4 = 0;
        uint64_t mme_attn_pack_kv_f4_p1 = 0;
        uint64_t mme_attn_pack_kv_swa = 0;
        uint64_t mme_attn_pack_kv_f8 = 0;
        uint64_t c1_attn_short_4k = 0;
        uint64_t mme_attn_softmax = 0;
        uint64_t mme_attn_softmax_split = 0;
        uint64_t mme_attn_softmax_split_f8 = 0;
        uint64_t mme_attn_softmax_split_qsc = 0;
        uint64_t o_invrope_tr = 0;
        uint64_t o_invrope_add_tr = 0;
        uint64_t o_invrope_add_tr_sc = 0;
        uint64_t o_invrope_add_f8 = 0;
        uint64_t h_mean4 = 0;
        uint64_t dspark_attn = 0;
        uint64_t markov_embed = 0;
        uint64_t markov_add_argmax = 0;
        uint64_t markov_sample_top192 = 0;
        uint64_t conf_head = 0;
        uint64_t comp_rollback = 0;
        uint64_t final_norm = 0;
        uint64_t argmax = 0;
        uint64_t final_norm_f8 = 0;
        uint64_t lmhead_topk_cand = 0;
        uint64_t lmhead_rescore = 0;
        uint64_t rmsnorm_f8_hilo = 0;
        uint64_t o_invrope_f8_hilo = 0;
        uint64_t kv_norm_rope_commit = 0;
        uint64_t kv_norm_rope_commit_swa = 0;
        uint64_t kv_norm_rope_commit_f8_swa = 0;
        uint64_t hc_sinkhorn_only = 0;
        uint64_t hc_pre_norm_s64 = 0;
        uint64_t sinkhorn_64lane = 0;
        // Phase 5: AngelSlim DFly2-B6 Direct TPC kernels
        uint64_t dfly_mtp_prep = 0;
        uint64_t dfly_embed_fuse = 0;
        uint64_t dfly_pack_kv = 0;
        uint64_t dfly_pack_kv_f4 = 0;
        uint64_t dfly_pack_kv_swa = 0;
        uint64_t dfly_softmax = 0;
        uint64_t dfly_embed_norm = 0;
        uint64_t dfly_hc_fuse = 0;
        uint64_t dfly_blk_attn = 0;
        uint64_t dfly_add3 = 0;
        uint64_t dfly_save_state = 0;
        uint64_t dfly_topk_cand = 0;
        uint64_t dfly_cand_lmhead = 0;
        // Phase P9-1: C1 Zero-Bounce MoE Pack + Overflow Reduce
        uint64_t c1_moe_pack = 0;
        uint64_t zb_moe_pack = 0;
        uint64_t c1_sram_tp4_pack = 0;
        uint64_t moe_mme_reduce_f8_ovf = 0;
        // Phase P7: Paged Flat-Row MoE
        uint64_t moe_gather_flat_f8 = 0;
        uint64_t moe_swiglu_flat_f8 = 0;
        uint64_t moe_reduce_flat_f8 = 0;
        uint64_t moe_swiglu_flat_h8 = 0;
        uint64_t moe_reduce_flat_h8 = 0;
        uint64_t zero_u8 = 0;
        // Boost Prefill: 8-Query Union-Gather Big-M Sparse Attention
        uint64_t attn_union_build = 0;
        uint64_t attn_union_pack_kv_f4 = 0;
        uint64_t attn_union_sm = 0;
        uint64_t attn_union_acc = 0;
        // Phase 3C Adaptive Top-2 Root Tree Branch-B KV row copy
        uint64_t kv_row_copy = 0;
        // Phase 8 W1.1 0Tr-FGCB-Tree dynamic Best-First speculative tree builder
        uint64_t tree_topk_reduce = 0;
        uint64_t tree_build = 0;
        uint64_t tree_build_batch = 0;
    };

    struct Scratch {
        std::unique_ptr<DeviceBuffer> arena;
        uint64_t tok_ids = 0;        // i32  [max_T]
        uint64_t pos_buf = 0;        // i32  [max_T] (linear/decode/commit positions; NEVER receives tree magics)
        uint64_t tree_pos_buf = 0;   // i32  [256] (1024 B dedicated tree descriptor buffer; tail slice of o_pos when >=2048 B)
        uint64_t pos_tail_buf = 0;   // i32  [1]
        uint64_t h = 0;              // bf16 [max_T, 4, 5120]
        uint64_t pre_mix_a = 0;      // f32  [max_T, 4]
        uint64_t pre_mix_b = 0;      // f32  [max_T, 4]
        uint64_t hc_mixes = 0;       // f32  [max_T, 24]
        uint64_t hc_post = 0;        // f32  [max_T, 4]
        uint64_t hc_comb = 0;        // f32  [max_T, 16]
        uint64_t x_norm = 0;         // bf16 [max_T, 5120]
        uint64_t act_f8 = 0;         // u8   [max_T, 32768] (reused scratch for dense FP8_143 MME inputs)
        uint64_t x_ffn_f8 = 0;       // u8   [max_T, 5120]  (or [2*max_T, 5120] Hi+Lo FP8_143 input for sh13)
        uint64_t sh_act_f8 = 0;      // u8   [max_T, 2304]  (or [2*max_T, 2304] Hi+Lo FP8_143 input for sh2)
        uint64_t sh_x_scale = 0;     // f32  [max_T, 64]    (per-token dynamic scale for sh13 FP8_143)
        uint64_t sh_act_scale = 0;   // f32  [max_T, 64]    (per-token dynamic scale for sh2 FP8_143)
        uint64_t x_glob = 0;         // bf16 [max_T_glob, 5120]  (AllGather buffer for DPxEP!)
        uint64_t engram_emb_l1 = 0;  // bf16 [max_T, 6144]
        uint64_t engram_emb_l14 = 0; // bf16 [max_T, 6144]
        uint64_t engram_kv = 0;      // bf16 [max_T, 25600]
        uint64_t qr = 0;             // bf16 [max_T, 1280]
        uint64_t qr_part = 0;        // f32  [max_T, 4, 1280] (Split-K=4 partial for wq_a)
        uint64_t q = 0;              // bf16 [max_T, 64, 512]
        uint64_t kv_cur = 0;         // bf16 [max_T, 512]
        uint64_t kv_part = 0;        // f32  [max_T, 8, 512]  (Split-K=8 partial for wkv)
        uint64_t ckv_f32 = 0;        // f32  [max_T, 512]
        uint64_t csc_f32 = 0;        // f32  [max_T, 512]
        uint64_t latent = 0;         // bf16 [max_T, 512]
        uint64_t iq = 0;             // bf16 [max_T, 32, 128]
        uint64_t iq_f8 = 0;          // u8   [max_T, 32, 128] (G2M_PF_IDX_FP8 dynamic FP8_143 iq)
        uint64_t ik_new = 0;         // bf16 [max_T, 128]
        uint64_t iw = 0;             // f32  [max_T, 32]
        uint64_t iw_eff = 0;         // f32  [max_T, 32]      (G2M_PF_IDX_FP8 fused iw * q_scale)
        uint64_t ik_f8 = 0;          // u8   [65536, 128]     (G2M_PF_IDX_FP8 active 64K FP8_143 idx_k)
        uint64_t ik_kscale = 0;      // f32  [65536]          (G2M_PF_IDX_FP8 per-key exact F32 scale)
        bool idx_stream_cap = false;     // Phase 5 W1.1a: single source of truth (use_pf_stream_idx_ && max_cmp > 65536)
        uint64_t idx_scores_elems = 0;   // allocated f32 elements in idx_scores
        uint64_t cand_bmax_elems = 0;    // allocated f32 elements in cand_bmax
        uint32_t idx_scores_stride = 0;  // aligned multiple of 64 (65536 when streaming, else max_cmp)
        uint32_t cand_bmax_stride = 0;   // aligned multiple of 64 (8960 when streaming, else (max_cmp + 7) / 8)
        uint32_t idx_scores_stride_dp = 0;  // full max_cmp stride for B > 1 DP buckets when <= 256 MiB
        uint32_t cand_bmax_stride_dp = 0;
        uint64_t idx_scores = 0;         // f32  [idx_scores_stride, max_T]
        uint64_t cand_blocks = 0;        // i32  [2048, max_T]
        uint64_t cand_cnt = 0;           // i32  [64, max_T]
        uint64_t cand_bmax = 0;          // f32  [cand_bmax_stride, max_T]
        uint64_t topk_tmp_val = 0;       // f32  [512, 24, max_T]
        uint64_t topk_tmp_idx = 0;       // i32  [512, 24, max_T]
        uint64_t topk_tmp_cnt = 0;       // i32  [64, 24, max_T]
        uint64_t stream_topk_val = 0;    // f32  [512, T_idx] (Phase 1 streaming online Top-512 scores)
        uint64_t stream_cand_val = 0;    // f32  [2048, T_idx] (Phase 1 streaming online L20 Top-2048 block maxes)
        uint64_t c_idxs = 0;             // i32  [max_T, 512]
        uint64_t o = 0;              // bf16 [max_T, 64, 512]
        uint64_t o_grp = 0;          // bf16 [8, max_T, 4096] (transposed for wo_a Direct BF16 MME)
        uint64_t o_proj_grp = 0;     // bf16 [8, max_T, 1024]
        uint64_t o_proj = 0;         // bf16 [max_T, 8, 1024]
        uint64_t attn_out = 0;       // bf16 [max_T, 5120]
        uint64_t gate_logits = 0;    // f32  [max_T_glob, 384]
        uint64_t idx_local = 0;      // i32  [max_T_glob, 6]
        uint64_t idx_glob = 0;       // i32  [max_T_glob, 6]
        uint64_t top_w = 0;          // f32  [max_T_glob, 6]
        uint64_t moe_grp = 0;        // i32  [4, 384]  (grouped MoE planner output)
        uint64_t moe_meta = 0;       // i32  [64]      (meta[0] = num_groups)
        uint64_t moe_act = 0;        // bf16 [max_T_glob, 6, 2304]
        uint64_t y_moe_grp = 0;      // bf16 [max_T_glob, 6, 5120] (per-slot grouped down output)
        uint64_t y_moe_glob = 0;     // bf16 [max_T_glob, 5120]    (local EP sum before ReduceScatter)
        uint64_t y_moe_part = 0;     // bf16 [max_T, 5120]
        uint64_t y_moe_sum = 0;      // bf16 [max_T, 5120]
        uint64_t y_moe_ag = 0;       // bf16/f32 [world_size, max(96, S), 5120] (Deterministic rank-order AllGather)
        uint64_t sh_y = 0;           // bf16 [max_T, 4608] (Direct BF16 MME shared.w13 output before SwiGLU)
        uint64_t sh_act = 0;         // bf16 [max_T, 2304]
        uint64_t s_out = 0;          // bf16 [max_T, 5120]
        uint64_t h_norm = 0;         // bf16 [max_T, 5120]
        uint64_t logits = 0;         // f32  [max_slots, 129280]
        uint64_t argmax_val = 0;     // f32  [max_slots, 24, 64]
        uint64_t argmax_idx = 0;     // i32  [max_slots, 24, 64]
        int argmax_max_slots = 0;    // allocated S rows in argmax_val / argmax_idx (+0 B HBM)
        // Zero-dequant FP8_152 Direct MME MoE scratch (48 local experts x M_cap <= 64):
        uint64_t x_glob_fp8 = 0;     // u8   [max_T_glob, 5120] (pre-cast natural FP8_152!)
        uint64_t moe_x_exp = 0;      // u8   [48, 64, 5120]
        uint64_t moe_y_w13 = 0;      // bf16 [48, 64, 4608]
        uint64_t moe_act_exp = 0;    // u8   [48, 64, 2304]
        uint64_t moe_y_w2 = 0;       // bf16 [48, 64, 5120]
        uint64_t moe_y_w2_rows = 0;  // allocated total rows in moe_y_w2 / moe_act_exp (W2HiLo cap=256 guard)
        uint64_t moe_exp_cnt = 0;    // i32  [48, 64]
        uint64_t moe_route_cnt = 0;  // i32  [24, 64] (HBM mirror of sram_cnt from moe_route_pack for overlapped PDMA_RX!)
        uint64_t moe_exp_tw = 0;     // f32  [48, 64]
        uint64_t moe_tok_em = 0;     // i32  [max_T_glob, 6, 64]
        uint64_t moe_x_scale = 0;    // f32  [64, TG_dp]   (dynamic PoT scale for FP8_143 MoE input)
        uint64_t moe_exp_sx = 0;     // f32  [E_loc, 256]  (gathered per-expert input PoT scale)
        uint64_t moe_exp_as = 0;     // f32  [E_loc, 256, 64] (dynamic per-expert SwiGLU output PoT scale)
        uint64_t dense_x_scale = 0;  // f32  [64, 8 * max_T] (per-token PoT scale for wq_b / grouped wo_a FP8_143)
        uint64_t dense_x_scale_b = 0;// f32  [64, max_T]     (per-token PoT scale for wo_b FP8_143)
        uint64_t tok_active = 0;     // i32  [128]           (per-token active mask for C2/C3 idle-rank skip)
        uint64_t pf_tok_active_loc = 0;   // i32 [<=2048] aliased onto dfly_h_corr (+0 B HBM; prefill-only!)
        uint64_t pf_tok_active_glob = 0;  // i32 [<=4096] aliased onto dfly_h_corr+8192 (+0 B HBM; prefill-only!)
        // Phase 4 DSpark scratch:
        uint64_t main_hidden = 0;    // bf16 [max_T, 15360] (L37, L38, L39 h.mean(dim=2))
        uint64_t main_x = 0;         // bf16 [max_T, 5120]  (rmsnorm(main_proj(main_hidden)))
        uint64_t draft_kv = 0;       // bf16 [48, 512]      (MTP current block KV)
        uint64_t markov_prev = 0;    // i32  [64]           (previous token ids for Markov step)
        uint64_t markov_emb = 0;     // bf16 [8, 256]
        uint64_t markov_bias = 0;    // f32  [8, 129280]
        uint64_t mtp_conf = 0;       // f32  [64, 5, max_slots] (256B-isolated mtp2.conf.proj sigmoid confidences)
        uint64_t next_pos_buf = 0;   // i32  [64]           (per-stream next_pos for DSpark attn & rollback)
        uint64_t committed_buf = 0;  // i32  [64]           (per-stream committed count 1..6)
        uint64_t commit_pos_buf = 0; // i32  [64]           (Phase P9-1 disjoint C1 async commit pos_buf)
        uint64_t commit_next_pos_buf = 0; // i32 [64]       (Phase P9-1 disjoint C1 async commit next_pos)
        uint64_t commit_cnt_buf = 0; // i32  [64]           (Phase P9-1 disjoint C1 async commit committed)
        uint64_t comp_ckv_save[3]{}; // f32  [48, 512] x 3  (saved ckv for exact ratio-2 compressor rollback!)
        uint64_t comp_csc_save[3]{}; // f32  [48, 512] x 3  (saved csc for exact ratio-2 compressor rollback!)
        // Phase 5 DFly2-B6 persistent state + correction scratch:
        uint64_t dfly_prev_h = 0;    // bf16 [5120, max_slots]     (target final_norm at anchor-1)
        uint64_t dfly_c_idxs = 0;    // i32  [512, max_slots, 3]   (3 contiguous [512, max_slots] planes for L28/32/36)
        uint64_t dfly_tmp_cidx = 0;  // i32  [512, 48, 3]          (verify-step c_idxs saved before commit)
        uint64_t dfly_eh_in = 0;     // bf16 [10240, 8]
        uint64_t dfly_eh_out = 0;    // bf16 [5120, 8]
        uint64_t dfly_draft_h = 0;   // bf16 [5120, 48]            (post-L2 final_norm hidden states)
        uint64_t dfly_hc_h = 0;      // bf16 [12096, 48]           (precomputed hc_in_h @ hidden_norm(draft_h))
        uint64_t dfly_hc_e = 0;      // bf16 [12096, 8]            (per-slot hc_in_e @ embed_norm(E(prev_tok)))
        uint64_t dfly_hc_act = 0;    // bf16 [5120, 8]             (SwiGLU activation)
        uint64_t dfly_hc_mlp = 0;    // bf16 [5120, 8]             (down_proj output)
        uint64_t dfly_bg_gate = 0;   // f32  [64, 8]               (tanh block gate, even 0..31 / odd 32..63)
        uint64_t dfly_prev_tok = 0;  // i32  [64]                  (per-slot prev_tok ids)
        uint64_t dfly_enorm = 0;     // bf16 [5120, 8]             (embed_norm(E(prev_tok)))
        uint64_t dfly_h_corr = 0;    // bf16 [5120, 8]             (draft_h + delta_mlp + delta_attn)
        uint64_t dfly_cand_ids = 0;  // i32  [512, 5, 8]           (top-K uncorrected candidate token IDs!)
        uint64_t dfly_out_toks = 0;  // i32  [64]                  (5*B predicted draft tokens written on device!)
        uint64_t draft_stoch_params = 0;  // u32 [64] (inv_t, top_k, top_p, cut, u5[0..4])
        uint64_t draft_stoch_out = 0;     // 8192 B: [0..255]=out_toks[5], [256..4095]=cand_prob[192,5], [4096..8191]=cand_id[192,5]
        // Phase P3-3 SP4 sequence-parallel prefill staging (1.31 MiB):
        uint64_t sp4_kv_glob = 0;    // bf16 [4, 256, 512]         (AllGather(kv_cur) across 4 ranks)
        uint64_t sp4_cmp_send = 0;   // bf16 [256, 512]            (non-aliasing AllGather send for cmp_kv)
        uint64_t sp4_cmp_sc_send = 0;// u8   [256, 32]             (non-aliasing AllGather send for cmp_sc)
        uint64_t sp4_idx_send = 0;   // bf16 [256, 128] or u8 [256, 64] (non-aliasing AllGather send for idx_k)
        uint64_t sp4_idx_sc_send = 0;// u8   [256, 4]              (non-aliasing AllGather send for idx_sc)
        uint64_t sp4_idx_gather = 0; // 544 KiB (512 KiB data + 32 KiB sc) non-aliasing SP4 cross-page gather staging
        uint32_t moe_flat_max_rows = 0;
        uint32_t moe_flat_max_rows_1p = 0;
        uint32_t moe_flat_y13_rows = 0;
        uint64_t moe_y_w2_bytes = 0;
        // Boost Prefill: 8-Query Union-Gather Sparse Attention scratch (2.53 MiB total)
        uint64_t u_keys = 0;         // i32 [4096, B_max]
        uint64_t u_bmask = 0;        // i32 [128, 8, B_max]
        uint64_t u_cnt = 0;          // i32 [64, B_max]
        // Phase 3A TP4-Dense scratch & AllGather staging:
        uint64_t attn_out_part = 0;  // bf16 [max_T, 5120] (wo_b_tp4 rank-local partial before Attn AG/AR)
        uint64_t tp4_ag_part = 0;    // f32  [64, 96]       (24->1 local max (val, i32 idx) per tok before 4-way AG)
        uint64_t tp4_ag_recv = 0;    // f32  [64, 96, 4]    (4-rank AllGather recv for tp4_ag_part)
        uint64_t tp4_ag_val = 0;     // f32  [64, 24, 96, 4] (sparse verify topk AllGather val)
        uint64_t tp4_ag_idx = 0;     // i32  [64, 24, 96, 4] (sparse verify topk AllGather idx)
        uint64_t tp4_mk_part = 0;    // f32/i32 [64, 6]     (1536 B top-48 packed Markov stochastic candidates)
        uint64_t tp4_mk_ag = 0;      // f32/i32 [64, 24]    (6144 B 4-rank gathered 192 candidates -> markov_sample_top192)
        uint64_t tp4_logits_full = 0;// f32  [max(48, cap_verify_tokens(max_slots)), 129280] (4-rank gathered logits)
        // Phase 3B FSDP-Prefetch SP4=8192 BF16 reconstructed full-width weight buffers (224 MiB total):
        uint64_t sp4_w_wqb = 0;      // bf16 [32768, 1280] (80 MiB)
        uint64_t sp4_w_woa = 0;      // bf16 [1024, 4096, 8] (64 MiB)
        uint64_t sp4_w_wob = 0;      // bf16 [5120, 8192] (80 MiB; also temp AG recv for wq_b!)
        // Phase 6 W1.1 Path 1: cross-layer sequential BF16 Cmp cache [512, 512, p1_cmp_bf16_max_t].
        // On 4-card TP4 (tp4_fsdp_sp4_enabled_), aliases prefill-only sp4_w_woa (64 MiB -> +0 B extra HBM!).
        uint64_t p1_cmp_bf16 = 0;
        uint32_t p1_cmp_bf16_max_t = 0;
        // Phase 9B Batch 4: Fixed 256 B HBM slot for active layer's attn.sink (8c only; 0 on 4c Track C -> +0 B!).
        // Eliminates per-layer dirty ECB copies (~2 MiB/layer) across att_win/att_sh768/att_sp640/att_union!
        uint64_t cur_attn_sink = 0;
        // Wave 3A Target 4 (+0 B extra HBM!): pre-unpacked FP8_143 cmp_kv scratch windows inside dead union tail:
        //   pf_cmp_kv_f8:         [align_up(u_a2) .. u_union_end) — valid across att_sp of a single layer
        //   pf_cmp_kv_f8_persist: [align_up(max(u_a2, u_b)) .. u_union_end) — persists across 6-layer CSA2 group!
        uint64_t pf_cmp_kv_f8 = 0;
        uint64_t pf_cmp_kv_f8_cap_rows = 0;
        uint64_t pf_cmp_kv_f8_persist = 0;
        uint64_t pf_cmp_kv_f8_persist_rows = 0;
        bool pf_cmp_kv_f8_persist_dedicated = false;
    };

    // Wave 3B-P2: Dedicated union-external boundary buffers for MB1 + ag_send_f8[0/1]
    // Allocated ONLY when pf_tbo_enabled_ == true (strictly +0 B when --pf-tbo 0!).
    struct TboMbBoundaryBufs {
        uint64_t h = 0;
        uint64_t pre_mix_a = 0;
        uint64_t x_norm = 0;
        uint64_t hc_post = 0;
        uint64_t hc_comb = 0;
        uint64_t x_ffn_f8 = 0;
        uint64_t sh_x_scale = 0;
        uint64_t x_glob = 0;
        uint64_t y_moe_glob = 0;
        uint64_t y_moe_sum = 0;
        uint64_t sh_y = 0;
        uint64_t sh_act = 0;
        uint64_t sh_act_f8 = 0;
        uint64_t sh_act_scale = 0;
        uint64_t s_out = 0;
        uint64_t engram_emb_l1 = 0;
        uint64_t engram_emb_l14 = 0;
        uint64_t c_idxs = 0;
    };

    struct TboMicroBatchView {
        uint32_t lane = 0u;     // 0 = MB0 (Fence 62, SM3 1920, db=0), 1 = MB1 (Fence 59, SM3 1912, db=1)
        int db = 0;
        int start_pos = 0;
        uint64_t h = 0;
        uint64_t pre_mix_a = 0;
        uint64_t x_norm = 0;
        uint64_t hc_post = 0;
        uint64_t hc_comb = 0;
        uint64_t x_ffn_f8 = 0;
        uint64_t sh_x_scale = 0;
        uint64_t ag_send_f8 = 0;
        uint64_t x_glob = 0;
        uint64_t y_moe_glob = 0;
        uint64_t y_moe_sum = 0;
        uint64_t sh_y = 0;
        uint64_t sh_act = 0;
        uint64_t sh_act_f8 = 0;
        uint64_t sh_act_scale = 0;
        uint64_t s_out = 0;
        uint64_t engram_emb_l1 = 0;
        uint64_t engram_emb_l14 = 0;
        uint64_t c_idxs = 0;
    };

    // Per-layer reusable T=1 C1 decode plans:
    //   plan_pre_moe[l][parity] -> (HCL AllReduce y_moe_part->y_moe_sum || plan_shared[l]) -> dec_post_moe_
    struct LayerDecodePlans {
        std::unique_ptr<DirectPlan> pre_moe[2];
        std::unique_ptr<DirectPlan> post_attn;
        std::unique_ptr<DirectPlan> shared;
    };

    // Per-layer reusable DPxEP multi-stream plans (for B_local in {1, 2, 4, 8}):
    //   pre_attn(B) -> (HCL AllGather(x_norm->x_glob) || shared(B)) -> moe_glob(W*B) -> HCL ReduceScatter -> post_moe(B)
    struct DpLayerPlans {
        std::unique_ptr<DirectPlan> pre_attn[2];  // [1] only used for B_local==1 r2 parity; B>=2 handles mixed parity in [0]!
        std::unique_ptr<DirectPlan> post_attn;
        std::unique_ptr<DirectPlan> shared;
        std::unique_ptr<DirectPlan> shared_up;    // Split shared part 1 (sh_w13 MME -> overlapped with AllGather!)
        std::unique_ptr<DirectPlan> shared_up_g;  // Decoupled sh_w13 MME signaling gather_sob (overlapped with PDMA/gather!)
        std::unique_ptr<DirectPlan> shared_dn;    // Split shared part 2 (swiglu + sh_w2 MME -> overlapped with ReduceScatter!)
        std::unique_ptr<DirectPlan> moe_glob;
        std::unique_ptr<DirectPlan> moe_prep;     // Active-only DynMME / SRAM-PP path: gate+cast+route(+gather fallback)!
    };
    struct DpBucket {
        int B_local = 0;
        bool built = false;
        bool lc_built = false;
        bool use_dyn_moe = false;
        bool use_sram_moe = false;
        uint32_t sram_m_cap = 16u;
        std::unique_ptr<DirectPlan> embed;
        DpLayerPlans layers[40];
        std::unique_ptr<DirectPlan> pre_attn_lc[40][2];     // B_local==1 pos>127: SRAM MME attn (L2..L39 non-idx)
        std::unique_ptr<DirectPlan> pre_attn_idx_a[8][2];   // B_local==1 pos>127: split index layers (up to iw)
        std::unique_ptr<DirectPlan> pre_attn_idx_b[8][2];   // B_local==1 pos>127: split index layers (topk_p1..ffn_norm)
        std::unique_ptr<DirectPlan> pre_attn_hk_a[8][2];    // host_kv_ split stage A (up to idx commit / topk)
        std::unique_ptr<DirectPlan> pre_attn_hk_b[8][2];    // host_kv_ split stage B (attn .. ffn_norm)
        std::unique_ptr<DirectPlan> moe_gather;             // Active-only / SRAM-PP SRAM gather (signals gather_sob!)
        std::unique_ptr<DirectDynMmeSet> sram_dyn_set;      // Active-only 192-stage tiered FP8 MME set for SRAM Ping-Pong!
        std::unique_ptr<DirectPlan> sram_w13[4];            // Zero-patch active-only SRAM ping-pong w13+swiglu (24e/chunk)
        std::unique_ptr<DirectPlan> sram_w2[4];             // Zero-patch active-only SRAM ping-pong w2 (24e/chunk)
        std::unique_ptr<DirectPlan> sram_reduce;            // Standalone moe_mme_reduce after active SRAM w2 chunks
        std::unique_ptr<DirectPlan> moe_gather_ovf;         // Lossless overflow gather (patchable m_start)
        std::unique_ptr<DirectPlan> sram_ovf_exp;           // 1-expert patchable SRAM ping-pong overflow plan
        std::unique_ptr<DirectPlan> sram_ovf_red;           // Lossless overflow accumulate reduce_slice(accum=1)
        std::unique_ptr<DirectDynMmeSet> dyn_moe_set;       // B_local==1 active-only 4-stage FP8_152 MME set (TG=8)
        std::unique_ptr<DirectPlan> dyn_moe_exec;           // Fallback 2-stage active-only plan (TG=8)
        std::unique_ptr<DirectPlan> dyn_moe_exec_pipe;      // 4-stage MME||TPC pipelined plan (TG=8)
        std::unique_ptr<DirectPlan> post_moe;
        std::unique_ptr<DirectPlan> post_moe_l[40];
        DirectPlan* post_moe_for(int l) const { return post_moe_l[l] ? post_moe_l[l].get() : post_moe.get(); }
        std::unique_ptr<DirectPlan> head;
        bool head_is_two_stage = false;
    };

    // Phase 4: Zero-rebuild DSpark C1 plans (replicated EP8 AllReduce, verify T=6, draft T=5!)
    // Bucket 0: N_kv=256 (pos<=116, 128 win + <=117 cmp, skips redundant idx score);
    // Bucket 1: N_kv=256 r2 (<=124 cmp) / N_kv=640 r1 (pos<=240, skips redundant idx score);
    // Bucket 2: N_kv=640 (pos<=500, skips redundant idx score);
    // Bucket 3: N_kv=640 general per-token sparse (pos>500 up to 1M ctx, full indexer_score!).
    struct DsparkC1Plans {
        bool built = false;
        std::unique_ptr<DirectPlan> verify_embed;
        std::unique_ptr<DirectPlan> verify_pre[40][4];  // [l][ctx_bucket 0..3], built lazily!
        std::unique_ptr<DirectPlan> verify_pre_r2_db[2];  // W7.0 FG3b: DB-patched non-idx R2 layers (cb=3)
        std::unique_ptr<DirectPlan> verify_pre_r1_db[2];  // W7.0 FG3b: DB-patched non-idx R1 layers (cb=3)
        std::unique_ptr<DirectPlan> verify_pre_g1[40];  // Phase 7 W1.3: DP2xTP4 Group-1 lightweight C1 verify pre (Engram+hc_attn)
        std::unique_ptr<DirectPlan> verify_pre_idx_a[8];  // Split cb=3 index layers (up to iw) for Direct MME Indexer!
        std::unique_ptr<DirectPlan> verify_pre_idx_a_r1_db[2]; // W7.0 FG3b: DB-patched R1 idx_a (L24/28/32/36)
        std::shared_ptr<DirectPlan> verify_pre_idx_topk[8]; // Split cb=3 topk+commit only (when G2M_HOST_KV_OFFLOAD=1; shared across identical ratio/cand_mode)!
        std::unique_ptr<DirectPlan> verify_pre_idx_b[8];  // Split cb=3 index layers (topk_p1..moe, or attn..moe on offload)!
        std::unique_ptr<DirectPlan> verify_pre_idx_b_r2_db[2]; // W7.0 FG3b: DB-patched R2 idx_b (L2/8/14, host_offload)
        std::unique_ptr<DirectPlan> verify_pre_idx_b_r1_db[2]; // W7.0 FG3b: DB-patched R1 idx_b (L20/24/28/32/36, host_offload)
        std::shared_ptr<DirectPlan> idx_mme_t6_4096[8];   // Zero-patch 1-tile 4K MME indexer plans (ii=4..7 share ii=3, identical kv_owner=3, ratio=1)!
        std::unique_ptr<DirectPlan> idx_mme_t6_64k[2];    // Double-buffered 16x8192 (128K, dynamic opt_mask!) MME indexer plans!
        std::unique_ptr<DirectPlan> idx_tail_t6[2];       // Double-buffered 24-TPC F32-exact tail scorer (rem <= 512 keys!)
        std::unique_ptr<DirectPlan> idx_mme_t6_pruned;    // Zero-patch 6-tok SRAM cand_k MME indexer plan (L24..36 >16K, slot 3!)
        std::unique_ptr<DirectPlan> idx_topk_stream_t6[2]; // Double-buffered T=6 streaming 64K-segment Top-K plans!
        bool ctx_built[4] = {false, false, false, false};
        bool use_sram_moe = false;
        bool use_zero_bounce = false;
        bool c1_ver_ag = false;
        bool c1_fuse_pm_pre = false;
        bool direct_shared = false;
        bool draft_direct_shared = false;
        LayerDecodePlans verify_layers[40];  // uses shared (when !use_sram_moe)
        std::unique_ptr<DirectPlan> verify_post_attn[40];
        std::unique_ptr<DirectPlan> verify_post_attn_mme_db[2];  // DB-patched HBM c1_zb_mme post-attn (2 vs up to 40!)
        std::unique_ptr<DirectPlan> verify_post_attn_sram_db[2]; // DB-patched SRAM c1_zb_sram post-attn (2 vs 33!)
        DirectPlan* verify_post_attn_for(int l, int hbm_l, int sram_l0) const {
            if (verify_post_attn[l]) return verify_post_attn[l].get();
            if (l < hbm_l && verify_post_attn_mme_db[l & 1]) return verify_post_attn_mme_db[l & 1].get();
            if (l >= sram_l0 && verify_post_attn_sram_db[l & 1]) return verify_post_attn_sram_db[l & 1].get();
            return nullptr;
        }
        std::unique_ptr<DirectPlan> verify_hc_ffn[40];      // Legacy per-layer slot (kept for fallback)
        std::unique_ptr<DirectPlan> verify_hc_ffn_db[2];    // Phase 8 W2.0/W2.1: DB-patched hc_ffn (2 plans vs 40 -> -1.9 MiB!)
        DirectPlan* verify_hc_ffn_for(int l) const {
            return verify_hc_ffn[l] ? verify_hc_ffn[l].get() : verify_hc_ffn_db[l & 1].get();
        }
        std::unique_ptr<DirectPlan> verify_shared_up_g[40];
        std::unique_ptr<DirectPlan> verify_shared_dn[40];
        std::unique_ptr<DirectPlan> verify_moe_prep[40];
        std::unique_ptr<DirectPlan> moe_gather;
        std::unique_ptr<DirectDynMmeSet> sram_dyn_set;
        std::unique_ptr<DirectDynMmeSet> dyn_moe_set;
        std::unique_ptr<DirectPlan> sram_w13[4];
        std::unique_ptr<DirectPlan> sram_w2[4];
        std::unique_ptr<DirectPlan> sram_reduce;
        std::unique_ptr<DirectPlan> dyn_moe_exec;
        std::unique_ptr<DirectPlan> sram_w13_wht64[4];
        std::unique_ptr<DirectPlan> sram_w2_wht64[4];
        std::unique_ptr<DirectPlan> sram_reduce_wht64;
        std::unique_ptr<DirectPlan> dyn_moe_exec_wht64;
        // Phase P9-1: Zero-Bounce Device-Driven Compact SRAM Ping-Pong MoE + On-Device Argmax Reduce!
        std::unique_ptr<DirectPlan> c1_zb_w13;
        std::unique_ptr<DirectPlan> c1_zb_w13_wht64;
        std::unique_ptr<DirectPlan> c1_zb_w2;
        std::unique_ptr<DirectPlan> c1_zb_reduce_ovf;
        // Phase 7 W2.1-C + Phase 8 W2.1: Zero-Bounce 4-Stage MME DynMoE for 8c DP2xTP4 & 4c HBM layers (+0 B synapse_free via hbm_pool!)
        bool use_c1_zb_mme = false;
        uint32_t c1_zb_qman_bytes = 32768u;
        uint64_t c1_zb_qman_addr = 0ull;
        uint64_t c1_zb_cfg_addr = 0ull;
        uint64_t c1_zb_qman_addr_wht64 = 0ull;
        uint64_t c1_zb_cfg_addr_wht64 = 0ull;
        uint64_t c1_zb_layer_w_addr = 0ull;
        std::unique_ptr<DirectDynMmeSet> c1_zb_dyn_set;
        std::unique_ptr<DirectDynMmeSet> c1_zb_dyn_set_wht64;
        std::unique_ptr<DeviceBuffer> c1_zb_qman_buf;
        std::unique_ptr<DeviceBuffer> c1_zb_cfg_buf;
        std::unique_ptr<DirectPlan> c1_zb_mme_exec;
        std::unique_ptr<DirectPlan> c1_zb_mme_exec_wht64;
        // Phase 8 W3.2: 4c 128K Full TP4-MoE QMAN-skipped Batched 4e/8e SRAM Ping-Pong (0% skew, 0% overflow, +0 B HBM!)
        uint32_t c1_sram_tp4_qman_bytes = 0u;
        uint64_t c1_sram_tp4_qman_addr = 0ull;
        uint64_t c1_sram_tp4_cfg_addr = 0ull;
        std::unique_ptr<DirectDynMmeSet> c1_sram_tp4_dyn_set;
        std::unique_ptr<DirectPlan> verify_argmax_reduce;
        std::unique_ptr<DirectPlan> verify_post_moe;
        std::unique_ptr<DirectPlan> verify_post_moe_l[40];
        DirectPlan* verify_post_moe_for(int l) const { return verify_post_moe_l[l] ? verify_post_moe_l[l].get() : verify_post_moe.get(); }
        std::unique_ptr<DirectPlan> verify_head;
        bool verify_head_is_two_stage = false;
        std::unique_ptr<DirectPlan> commit_plan;
        std::unique_ptr<DirectPlan> c1_tree_fixup_b;  // Phase 3C: parallel KV row fixup when Branch B wins (~10 us!)
        std::unique_ptr<DirectPlan> draft_embed;
        LayerDecodePlans draft_layers[3];
        std::unique_ptr<DirectPlan> draft_post_moe;
        std::unique_ptr<DirectPlan> draft_head_base;
        std::unique_ptr<DirectPlan> draft_markov[5];
        std::unique_ptr<DirectPlan> draft_markov_logits[5]; // Leviathan: outputs full F32 logits [kVocab] to sc_.markov_bias
        std::unique_ptr<DirectPlan> draft_head_fused;       // P9-1: single-plan fused draft_head_base + 5x markov!
        std::unique_ptr<DirectPlan> draft_head_fused_stoch; // Wave 2B: single-plan on-device top-192 softmax+top_k/top_p+sample!
        // Phase 3A TP4 C1 DSpark draft plans (shared across greedy/stochastic Markov AG steps):
        std::unique_ptr<DirectPlan> draft_post_attn[3];
        // Wave 4A Blade 3d: 3L Draft TP-MME MTP MoE DirectDynMmeSet & execution plan (chained after draft_post_attn[m])
        bool use_draft_tp_mme = false;
        std::unique_ptr<DirectDynMmeSet> draft_tp_dyn_set;
        uint64_t draft_tp_qman_addr = 0;
        uint64_t draft_tp_cfg_addr = 0;
        uint64_t draft_tp_layer_w_addr = 0;
        std::unique_ptr<DirectPlan> draft_tp_mme_exec;
        std::unique_ptr<DirectPlan> draft_pre_g1[3];    // Phase 7 W1.3: DP2xTP4 Group-1 lightweight C1 draft pre (hc_attn)
        std::unique_ptr<DirectPlan> draft_head_step0;
        std::unique_ptr<DirectPlan> draft_markov_tp4[4];       // steps 1..4 (reduce 4->1 + embed + markov MME + markov_add + 24->1)
        std::unique_ptr<DirectPlan> draft_markov_tp4_fin;      // step 4 global 4->1 argmax reduce -> dfly_out_toks[0..4]
        std::unique_ptr<DirectPlan> draft_head_stoch_step0;
        std::unique_ptr<DirectPlan> draft_markov_stoch_tp4[4]; // steps 1..4 (sample_top192(step-1) + embed + markov MME + markov_add + mode 5)
        std::unique_ptr<DirectPlan> draft_markov_stoch_tp4_fin;// step 4 final sample_top192 -> draft_stoch_out
        // Phase 8 W1.1: Unified 0Tr-FGCB-Tree 5-round exact full-vocab dynamic Best-First draft plans (TP4 & DP8/1c)
        std::unique_ptr<DirectPlan> draft_tree_step0;          // TP4 step 0: final_norm + lmhead + markov_t1 + topk_reduce(1)
        std::unique_ptr<DirectPlan> draft_tree_step[4];        // TP4 steps 1..4: tree_build(s-1) + embed4 + markov_t4 + topk_reduce(1)
        std::unique_ptr<DirectPlan> draft_tree_fin;            // TP4 step 4 final: tree_build(4) -> out_buf
        std::unique_ptr<DirectPlan> draft_tree_fused;          // DP8/1c single fused 5-round exact full-vocab tree builder
        // Phase 3C Direction 3.2: Single-slot T=12 variable-length PromptLookup verify/commit plans (shares B=2 MoE/head!)
        bool t12_built = false;
        bool t12_ctx_built[4] = {false, false, false, false};
        std::unique_ptr<DirectPlan> verify_pre_t12[40][4];
        std::unique_ptr<DirectPlan> verify_pre_t12_r2_db[4][2];
        std::unique_ptr<DirectPlan> verify_pre_t12_r1_db[4][2];
        std::unique_ptr<DirectPlan> verify_pre_t12_idx_topk[8];
        std::unique_ptr<DirectPlan> verify_pre_t12_idx_b[8];
        std::unique_ptr<DirectPlan> commit_plan_t12;
        // Phase 8 W1.2 (Step 1B): Fast Native C1 Zero-Bounce Wide Tree Plans
        //   [0]: N=8  (8c DP2xTP4 c1_zb_mme & 4c TP4xEP4 c1_zb; +0 B HBM!)
        //   [1]: N=12 (8c DP2xTP4 c1_zb_mme ONLY; HARD-CAPPED OFF on 4c!)
        struct C1WideBucket {
            int target_n = 0;
            bool built = false;
            std::unique_ptr<DirectPlan> verify_embed;
            std::unique_ptr<DirectPlan> verify_pre[40];
            std::unique_ptr<DirectPlan> verify_pre_r2_db[2];
            std::unique_ptr<DirectPlan> verify_pre_r1_db[2];
            std::unique_ptr<DirectPlan> verify_pre_idx_a[8];
            std::unique_ptr<DirectPlan> verify_pre_idx_a_r1_db[2];
            std::shared_ptr<DirectPlan> verify_pre_idx_topk[8];
            std::unique_ptr<DirectPlan> verify_pre_idx_b[8];
            std::unique_ptr<DirectPlan> verify_pre_idx_b_r2_db[2];
            std::unique_ptr<DirectPlan> verify_pre_idx_b_r1_db[2];
            std::shared_ptr<DirectPlan> idx_mme_4096[8];
            std::unique_ptr<DirectPlan> idx_mme_64k[2];
            std::unique_ptr<DirectPlan> idx_mme_pruned;
            std::unique_ptr<DirectPlan> idx_tail[2];
            std::unique_ptr<DirectPlan> idx_topk_stream[2];
            std::unique_ptr<DirectPlan> verify_pre_g1[40];
            std::unique_ptr<DirectPlan> verify_post_attn[40];
            std::unique_ptr<DirectPlan> verify_post_attn_mme_db[2];
            std::unique_ptr<DirectPlan> verify_post_attn_sram_db[2];
            std::unique_ptr<DirectPlan> verify_hc_ffn[40];
            std::unique_ptr<DirectPlan> verify_hc_ffn_db[2];
            std::unique_ptr<DirectPlan> verify_shared_dn[40];
            std::unique_ptr<DirectPlan> verify_post_moe_l[40];
            std::unique_ptr<DirectPlan> verify_post_moe_db[2];
            std::unique_ptr<DirectPlan> verify_post_moe_nonorm;
            std::unique_ptr<DirectPlan> verify_post_moe;
            DirectPlan* verify_post_moe_for(int l) const {
                if (verify_post_moe_l[l]) return verify_post_moe_l[l].get();
                if (verify_post_moe_db[0] && (l + 1 < 40) && (l + 1 != 1) && (l + 1 != 14)) {
                    return verify_post_moe_db[l & 1].get();
                }
                if (verify_post_moe_nonorm) return verify_post_moe_nonorm.get();
                return verify_post_moe.get();
            }
            DirectPlan* verify_hc_ffn_for(int l) const {
                return verify_hc_ffn[l] ? verify_hc_ffn[l].get() : verify_hc_ffn_db[l & 1].get();
            }
            std::unique_ptr<DirectDynMmeSet> c1_zb_dyn_set;  // N=12 (8c only); N=8 reuses dc.c1_zb_dyn_set (+0 B HBM!)
            std::unique_ptr<DirectDynMmeSet> c1_zb_dyn_set_wht64;
            uint64_t c1_zb_qman_addr = 0ull;
            uint64_t c1_zb_cfg_addr = 0ull;
            uint64_t c1_zb_qman_addr_wht64 = 0ull;
            uint64_t c1_zb_cfg_addr_wht64 = 0ull;
            std::unique_ptr<DeviceBuffer> c1_zb_qman_buf;
            std::unique_ptr<DeviceBuffer> c1_zb_cfg_buf;
            std::unique_ptr<DirectPlan> c1_zb_mme_exec;
            std::unique_ptr<DirectPlan> c1_zb_mme_exec_wht64;
            uint32_t c1_sram_tp4_qman_bytes = 0u;
            uint64_t c1_sram_tp4_qman_addr = 0ull;
            uint64_t c1_sram_tp4_cfg_addr = 0ull;
            std::unique_ptr<DirectDynMmeSet> c1_sram_tp4_dyn_set;
            std::unique_ptr<DirectPlan> c1_zb_w13;           // 4c N=8 SRAM Ping-Pong MoE (+0 B HBM!)
            std::unique_ptr<DirectPlan> c1_zb_w13_wht64;
            std::unique_ptr<DirectPlan> verify_head;
            bool verify_head_is_two_stage = false;
            std::unique_ptr<DirectPlan> verify_argmax_reduce;
            std::unique_ptr<DirectPlan> commit_plan;
            void reset_plans() {
                verify_embed.reset();
                for (auto& p : verify_pre) p.reset();
                for (auto& p : verify_pre_r2_db) p.reset();
                for (auto& p : verify_pre_r1_db) p.reset();
                for (auto& p : verify_pre_idx_a) p.reset();
                for (auto& p : verify_pre_idx_a_r1_db) p.reset();
                for (auto& p : verify_pre_idx_topk) p.reset();
                for (auto& p : verify_pre_idx_b) p.reset();
                for (auto& p : verify_pre_idx_b_r2_db) p.reset();
                for (auto& p : verify_pre_idx_b_r1_db) p.reset();
                for (auto& p : idx_mme_4096) p.reset();
                for (auto& p : idx_mme_64k) p.reset();
                idx_mme_pruned.reset();
                for (auto& p : idx_tail) p.reset();
                for (auto& p : idx_topk_stream) p.reset();
                for (auto& p : verify_pre_g1) p.reset();
                for (auto& p : verify_post_attn) p.reset();
                for (auto& p : verify_post_attn_mme_db) p.reset();
                for (auto& p : verify_post_attn_sram_db) p.reset();
                for (auto& p : verify_hc_ffn) p.reset();
                for (auto& p : verify_hc_ffn_db) p.reset();
                for (auto& p : verify_shared_dn) p.reset();
                for (auto& p : verify_post_moe_l) p.reset();
                for (auto& p : verify_post_moe_db) p.reset();
                verify_post_moe_nonorm.reset();
                verify_post_moe.reset();
                c1_zb_dyn_set.reset();
                c1_zb_dyn_set_wht64.reset();
                c1_zb_qman_addr = 0ull;
                c1_zb_cfg_addr = 0ull;
                c1_zb_qman_addr_wht64 = 0ull;
                c1_zb_cfg_addr_wht64 = 0ull;
                c1_zb_mme_exec.reset();
                c1_zb_mme_exec_wht64.reset();
                c1_sram_tp4_dyn_set.reset();
                c1_zb_w13.reset();
                c1_zb_w13_wht64.reset();
                verify_head.reset();
                verify_argmax_reduce.reset();
                commit_plan.reset();
                built = false;
            }
        };
        C1WideBucket c1_wide[2];
    };

    // Phase 4: Zero-rebuild DSpark DPxEP multi-stream plans (B_local in {1, 2, 4, 8, 16} -> up to C64 on 4 cards!)
    struct DsparkDpBucket {
        int B_local = 0;
        bool built = false;
        bool ctx_built[4] = {false, false, false, false};
        uint32_t cur_verify_fold_sf0 = 0u; // W5a/W5b: active KV-ABI v2 slot_fold tag0 on cb=3 (K | (slot_base<<8))
        uint32_t cur_commit_fold_sf0 = 0u; // W5a/W5b: active KV-ABI v2 slot_fold tag0 on commit_plan
        int cur_draft_slot_base = 0;       // W5a/W5b: active mtp_win_kv slot base delta (0/16/32/48) on dspark_dp_[4] draft plans
        uint64_t last_used_seq = 0;  // W5a CL-5: monotonic LRU stamp to prevent pf2048 <-> B16/FB96 ping-pong eviction
        bool use_dyn_moe = false;
        bool use_sram_moe = false;
        bool use_fp8_ag = false;
        bool use_w13_hilo = false;
        bool use_hbm_w13_hilo = false;
        bool use_w2_hilo = false;
        bool use_sram_w2_hilo = false;
        bool fused_post_prep = false;
        bool direct_shared = false;
        bool dp2_packed_ag = false;
        bool use_lpt_pipe = false;       // Wave 1.5 R1-3: LPT A/B half balance via moe_sram_swiglu_f8 + exp_meta
        uint32_t dyn_m_cap = 0u;         // Wave 1.5 R1-3: exact build-time dyn_m_cap SSOT
        uint32_t sram_m_cap = 32u;
        uint32_t hbm_m_cap = 0u;
        std::unique_ptr<DirectPlan> verify_embed;
        std::unique_ptr<DirectPlan> verify_pre[40][4];  // [l][ctx_bucket 0..3]
        std::unique_ptr<DirectPlan> verify_pre_r2_db[4][2];  // W5b+4B-W1.3: double-buffered non-idx r2 layers per cb
        std::unique_ptr<DirectPlan> verify_pre_r1_db[4][2];  // W5b+4B-W1.3: double-buffered non-idx r1 layers per cb
        std::unique_ptr<DirectPlan> verify_pre_idx_a[8];    // Split B_local==1 cb=3 index layers (up to iw) for Direct MME Indexer!
        std::unique_ptr<DirectPlan> verify_pre_idx_a_r1_db[2]; // W7.0 FG3b: DB-patched R1 idx_a (L24/28/32/36)
        std::unique_ptr<DirectPlan> verify_pre_idx_topk[8]; // Split cb=3 topk+commit only (when G2M_HOST_KV_OFFLOAD=1)!
        std::unique_ptr<DirectPlan> verify_pre_idx_b[8];    // Split cb=3 index layers (topk_p1..ffn_norm or post-host_kv attn)
        std::unique_ptr<DirectPlan> verify_pre_idx_b_r2_db[2]; // W7.0 FG3b: DB-patched R2 idx_b (L2/8/14, host_offload)
        std::unique_ptr<DirectPlan> verify_pre_idx_b_r1_db[2]; // W7.0 FG3b: DB-patched R1 idx_b (L20/24/28/32/36, host_offload)
        DpLayerPlans verify_layers[40];
        std::unique_ptr<DirectPlan> moe_prep_pkt;       // Shared layer-invariant route_pkt mode 1 (unpack+route_pack)
        std::unique_ptr<DirectPlan> moe_gather;         // Shared layer-invariant moe_gather_sram (signals gather_sob!)
        std::unique_ptr<DirectPlan> moe_gather_hilo;    // Early-layer HBM w13_hilo gather (4c 1M EP4 L0..hbmL-1)
        std::unique_ptr<DirectDynMmeSet> sram_dyn_set;  // Active-only 192-stage tiered FP8 MME set for SRAM Ping-Pong!
        std::unique_ptr<DirectPlan> sram_w13[4];        // Zero-patch active-only SRAM ping-pong w13+swiglu (24e/chunk)
        std::unique_ptr<DirectPlan> sram_swiglu[4];     // 4B-W1.3: per-bucket SwiGLU tail paired with dp_shared_sram_w13_core_
        std::unique_ptr<DirectPlan> sram_w2[4];         // Zero-patch active-only SRAM ping-pong w2 (24e/chunk)
        std::unique_ptr<DirectPlan> sram_reduce;        // Standalone moe_mme_reduce after active SRAM w2 chunks
        std::unique_ptr<DirectPlan> sram_w13_wht64[4];
        std::unique_ptr<DirectPlan> sram_swiglu_wht64[4];
        std::unique_ptr<DirectPlan> sram_w2_wht64[4];
        std::unique_ptr<DirectPlan> sram_reduce_wht64;
        std::unique_ptr<DirectPlan> moe_gather_ovf;     // Lossless overflow gather (patchable m_start)
        std::unique_ptr<DirectPlan> hbm_moe_gather_ovf_hilo; // Lossless overflow gather for HBM w13_hilo (B=16)
        std::unique_ptr<DirectPlan> sram_ovf_exp;       // 1-expert patchable SRAM ping-pong overflow plan
        std::unique_ptr<DirectPlan> sram_ovf_red;       // Lossless overflow accumulate reduce_slice(accum=1)
        std::unique_ptr<DirectPlan> sram_ovf_exp_wht64;
        std::unique_ptr<DirectPlan> sram_ovf_red_wht64;
        std::unique_ptr<DirectPlan> hbm_ovf_exp;        // Lossless overflow 1-expert HBM FP8 plan for promoted layers
        std::unique_ptr<DirectPlan> hbm_ovf_red;        // Separate HBM overflow reduce when use_w2_hilo != use_sram_w2_hilo
        std::unique_ptr<DirectPlan> hbm_ovf_red_init;   // Phase 7 W1 fix: exact FP32 Pass-0 init into sc_.y_moe_sum for BF16 packed-AG overflow
        std::unique_ptr<DirectPlan> hbm_ovf_exp_wht64;
        std::unique_ptr<DirectPlan> hbm_ovf_red_wht64;
        std::unique_ptr<DirectPlan> hbm_ovf_red_init_wht64;
        std::unique_ptr<DirectPlan> hbm_ovf_fin;        // Phase 7 W1 fix: single-round FP32->BF16 finalize sc_.y_moe_sum -> sc_.y_moe_glob
        std::unique_ptr<DirectPlan> sram_ovf_save_sh;   // Phase 8 W3.2: save direct_shared y_moe_part -> s_out before HBM overflow exec_pl
        std::unique_ptr<DirectPlan> sram_ovf_rest_sh;   // Phase 8 W3.2: restore direct_shared s_out -> y_moe_part before ovf_fin
        std::unique_ptr<DirectPlan> verify_post_moe;    // Shared layer-invariant hc_post (T=6*B_local)
        std::unique_ptr<DirectPlan> verify_post_moe_l[40];
        std::unique_ptr<DirectPlan> verify_post_moe_db[2];
        DirectPlan* verify_post_moe_for(int l) const {
            if (verify_post_moe_l[l]) return verify_post_moe_l[l].get();
            if (verify_post_moe_db[0] && (l + 1 < 40) && (l + 1 != 1) && (l + 1 != 14)) {
                return verify_post_moe_db[l & 1].get();
            }
            return verify_post_moe.get();
        }
        std::shared_ptr<DirectDynMmeSet> dyn_moe_set;   // Reusable active-only 4-stage MME set (shared across DP buckets!)
        std::unique_ptr<DirectPlan> dyn_moe_exec;       // Fallback 2-stage active-only w13->swiglu->w2->reduce plan!
        std::unique_ptr<DirectPlan> dyn_moe_exec_pipe;  // 4-stage MME||TPC pipelined (w13_A||sw_A, w13_B||sw_A, w2_A||sw_B)!
        std::unique_ptr<DirectPlan> dyn_moe_ovf_exec;   // Wave 1.5 R1-3: batched dyn_mme_set overflow (0 serial per-expert host loops!)
        std::unique_ptr<DirectPlan> dyn_moe_exec_wht64;
        std::unique_ptr<DirectPlan> dyn_moe_exec_pipe_wht64;
        std::unique_ptr<DirectPlan> dyn_moe_ovf_exec_wht64;
        std::unique_ptr<DirectPlan> verify_head;
        bool verify_head_has_sparse = false;
        std::unique_ptr<DirectPlan> verify_sparse_topk;  // Lazy BF16-head sparse top-k extractor (built only on B>=8 T>0!)
        std::unique_ptr<DirectPlan> l21_seam;            // W7-Hybrid YOCO shrink seam: final_norm(h, pre_mix_a, l21.attn_norm)
        std::unique_ptr<DirectPlan> commit_plan;
        std::unique_ptr<DirectPlan> draft_embed;
        DpLayerPlans draft_layers[3];
        bool draft_use_dyn_moe = false;
        uint32_t draft_sh13_credits = 0u;
        std::unique_ptr<DirectPlan> draft_moe_gather;
        std::unique_ptr<DirectPlan> draft_dyn_moe_exec;
        std::unique_ptr<DirectPlan> draft_dyn_moe_exec_pipe;
        std::unique_ptr<DirectPlan> draft_moe_gather_ovf;
        std::unique_ptr<DirectPlan> draft_moe_ovf_exp;
        std::unique_ptr<DirectPlan> draft_moe_ovf_red;
        std::unique_ptr<DirectPlan> draft_post_moe;     // Shared layer-invariant hc_post (T=5*B_local)
        std::unique_ptr<DirectPlan> draft_post_attn[3];
        std::unique_ptr<DirectPlan> draft_pre_g1[3];    // Phase 7 W1.3: DP2xTP4 Group-1 lightweight C1 draft pre (hc_attn)
        std::unique_ptr<DirectPlan> draft_head_base;
        bool draft_fp8_head_used = false;
        std::unique_ptr<DirectPlan> draft_markov[5];
        bool draft_stoch_built = false;                  // Issue #10: lazy (+0 B code_pool when greedy)
        std::unique_ptr<DirectPlan> draft_markov_stoch[5];
        std::unique_ptr<DirectPlan> draft_markov_stoch_reduce[5];
        std::unique_ptr<DirectPlan> verify_post_attn[40];
        std::unique_ptr<DirectPlan> verify_post_attn_db[2];
        std::unique_ptr<DirectPlan> verify_post_attn_hilo_db[2];
        std::unique_ptr<DirectPlan> verify_hc_ffn_db[2];
        std::unique_ptr<DirectPlan> shared_up_g_db[2];
        std::unique_ptr<DirectPlan> shared_dn_db[2];
        std::unique_ptr<DirectPlan> moe_prep_db[2];
        DirectPlan* verify_post_attn_for(int l, int hbm_l = 0) const {
            if (verify_post_attn[l]) return verify_post_attn[l].get();
            if (use_hbm_w13_hilo && l < hbm_l && verify_post_attn_hilo_db[l & 1]) {
                return verify_post_attn_hilo_db[l & 1].get();
            }
            return verify_post_attn_db[l & 1].get();
        }
        DirectPlan* verify_hc_ffn_for(int l) const {
            return verify_hc_ffn_db[l & 1].get();
        }
        DirectPlan* shared_up_g_for(int l) const {
            return verify_layers[l].shared_up_g ? verify_layers[l].shared_up_g.get() : shared_up_g_db[l & 1].get();
        }
        DirectPlan* shared_dn_for(int l) const {
            return verify_layers[l].shared_dn ? verify_layers[l].shared_dn.get() : shared_dn_db[l & 1].get();
        }
        DirectPlan* moe_prep_for(int l) const {
            return verify_layers[l].moe_prep ? verify_layers[l].moe_prep.get() : moe_prep_db[l & 1].get();
        }
        std::unique_ptr<DirectPlan> verify_argmax_reduce;
        std::unique_ptr<DirectPlan> draft_markov_reduce[5];
        std::unique_ptr<DirectPlan> draft_tree_fused;   // Phase 9C W9C-4A: 8c Track B B4/B8 5-round N=6 multi-stream tree
        std::unique_ptr<DirectPlan> tree_fixup;         // Phase 9C W9C-4A: 8c Track B B4/B8 multi-stream KV row compaction
    };

    // Wave 2.1: Standalone lazy single-batch B=32 (T_drf=160, max_steps=2) TP4-Dense DSpark draft bucket
    // Kept separate from dspark_dp_[4] (B_plan=16) so B=16 and F2 fallback remain untouched & cleanly evictable.
    struct DsparkDraftBucket {
        int B_local = 0;
        bool built = false;
        int cur_draft_slot_base = 0;
        uint64_t last_used_seq = 0;
        bool draft_use_dyn_moe = false;
        uint32_t draft_sh13_credits = 0u;
        std::unique_ptr<DirectPlan> draft_embed;
        DpLayerPlans draft_layers[3];
        std::unique_ptr<DirectPlan> draft_post_attn[3];
        std::unique_ptr<DirectPlan> draft_pre_g1[3];    // Phase 7 W1.3: DP2xTP4 Group-1 lightweight C1 draft pre (hc_attn)
        std::unique_ptr<DirectPlan> draft_moe_gather;
        std::shared_ptr<DirectDynMmeSet> dyn_moe_set;
        std::unique_ptr<DirectPlan> draft_dyn_moe_exec;
        std::unique_ptr<DirectPlan> draft_dyn_moe_exec_pipe;
        std::unique_ptr<DirectPlan> draft_post_moe;
        std::unique_ptr<DirectPlan> draft_head_base;
        std::unique_ptr<DirectPlan> draft_markov[5];
        std::unique_ptr<DirectPlan> draft_markov_reduce[5];
        void reset() { *this = DsparkDraftBucket{}; }
    };

    // Phase 5: Zero-rebuild DFly2-B6 C1 & DPxEP draft plans (block_size=6, 3 MoE layers, 5-step attentive correction!)
    struct Dfly2C1Plans {
        bool built = false;
        bool ctx_built[3] = {false, false, false};
        std::unique_ptr<DirectPlan> embed;
        std::unique_ptr<DirectPlan> layer_pre[3][3];  // [m][cb 0..2]
        LayerDecodePlans layers[3];                   // uses shared
        std::unique_ptr<DirectPlan> post_moe;
        std::unique_ptr<DirectPlan> hc_prep[3];       // [cb 0..2]: final_norm + hc_in_h + L36 SRAM pack_kv + slot0 K_blk[0]!
        std::unique_ptr<DirectPlan> hc_step[3][5];    // [cb 0..2][slot_k 1..5]: hc_in_e -> hc_fuse -> down + ac_attn -> add3 -> lm_head + argmax!
    };
    struct Dfly2DpBucket {
        int B_local = 0;
        bool built = false;
        bool ctx_built[3] = {false, false, false};
        bool use_dyn_moe = false;
        std::unique_ptr<DirectPlan> embed;
        std::unique_ptr<DirectPlan> layer_pre[3][3];  // [m][cb 0..2]
        DpLayerPlans layers[3];                       // uses shared_up, shared_dn, moe_prep/moe_glob
        std::unique_ptr<DirectPlan> moe_gather;       // Shared layer-invariant moe_gather_sram (signals gather_sob!)
        std::unique_ptr<DirectPlan> post_moe;         // Shared layer-invariant hc_post (T=6*B_local)
        std::unique_ptr<DirectPlan> dyn_moe_exec;     // Active-only 2-stage fallback (reuses dspark_dp_.dyn_moe_set!)
        std::unique_ptr<DirectPlan> dyn_moe_exec_pipe;// Active-only 4-stage MME||TPC pipelined DFly2 MoE!
        std::unique_ptr<DirectPlan> hc_prep[3];       // [cb 0..2]
        std::unique_ptr<DirectPlan> hc_step[3][5];    // [cb 0..2][slot_k 1..5]
    };

    Dsv41Config cfg_;
    const Device& dev_;
    const Stream& syn_st_;
    DirectRuntime& rt_;
    EpCommunicator* comm_ = nullptr;     // global EP communicator (nullptr if world_size == 1)
    EpCommunicator* tp_comm_ = nullptr;  // optional TP4 subgroup communicator ({0..3}/{4..7} on 8c DP2xTP4)
    EpCommunicator* dp_comm_ = nullptr;  // optional DP2 subgroup communicator ({0,4}..{3,7} on 8c DP2xTP4)
    std::vector<std::pair<EpCommunicator*, uint64_t>> registered_comm_bufs_;  // Native RDMA MR registry (unregistered in ~Dsv41Engine; 0 B HBM)
    int tp_size_ = 1;
    int dp_groups_ = 1;
    int tp_rank_ = 0;
    int dp_rank_ = 0;

    std::unique_ptr<WeightPack> shared_w_;
    std::unique_ptr<WeightPack> expert_w_;
    std::unique_ptr<WeightPack> dfly2_shared_w_;
    std::unique_ptr<WeightPack> dfly2_expert_w_;
    // On 8-card EP8: pre-dequantized zero-runtime-dequant HBM arenas (fits in 88.4 GiB / 95.25 GiB HBM!):
    bool use_tp4_dense_ = false;
    bool tp4_fsdp_sp4_enabled_ = false;  // Phase 3B: FSDP-Prefetch SP4=8192 for TP4+BF16 Dense
    bool use_hbm_fp8_moe_ = false;
    bool use_sram_fp8_moe_ = false;
    bool use_moe_fp8_143_ = false;
    bool use_moe_w2_hilo_ = false;
    WhtRotBlockSize layer_wht_rot_ = WhtRotBlockSize::None;  // Wave 2A/3A: active rotation (None, Wht64=rot1, Wht32=rot2)
    uint64_t layer_wht64_mask_ = 0ull;   // Wave 2A/3A: 40-bit symmetric PF/Dec WHT-64/32 1-Pass W2 mask
    uint64_t pf_wht64_mask_ = 0ull;
    uint64_t dec_wht64_mask_ = 0ull;
    std::array<uint8_t, 40> layer_hilo_mask_{};  // Wave 2A R1-5: 40L symmetric PF/Dec 6-bit Dense HiLo masks
    bool use_sym_dense_hilo_ = false;            // True when explicit --dense-hilo-layers or non-default --pf-hilo-mask active on FP8 Dense
    uint8_t dense_hilo_union_mask_ = 15u;        // Bitwise OR across all 40 layers (for scratch buffer sizing)
    uint8_t dense_hilo_var_bits_ = 0u;           // Bits that vary across layers 0..39 (OR ^ AND)
    std::string sq_calib_sha256_;
    bool layer_dense_hilo(int l, uint8_t bit, bool fallback_default) const noexcept {
        if (!use_sym_dense_hilo_ || l < 0 || l >= 40) return fallback_default;
        return (layer_hilo_mask_[size_t(l)] & bit) != 0u;
    }
    bool layer_sh_hilo(int l, int T) const noexcept {
        const bool def_h = c1_sh_hilo(T);
        if (!use_sym_dense_hilo_) return def_h;
        return use_fp8_shared_expert_ && layer_dense_hilo(l, kDenseHiloBitSh13, def_h);
    }
    bool layer_uses_wht64(int l) const noexcept {
        return (l >= 0 && l < 40) && (((layer_wht64_mask_ >> l) & 1ull) != 0ull);
    }
    WhtRotBlockSize layer_wht_rot(int l) const noexcept {
        return layer_uses_wht64(l) ? layer_wht_rot_ : WhtRotBlockSize::None;
    }
    bool layer_uses_w2_hilo(int l, bool is_prefill) const noexcept {
        if (layer_uses_wht64(l)) return false;
        return use_moe_w2_hilo_ && !(is_prefill && use_pf_w2_1pass_);
    }
    bool any_wht64_hbm() const noexcept {
        return resolve_hbm_wht_plan_split(hbm_fp8_layers_, layer_wht64_mask_).any_hbm_wht;
    }
    bool all_hbm_wht64() const noexcept {
        return resolve_hbm_wht_plan_split(hbm_fp8_layers_, layer_wht64_mask_).all_hbm_wht;
    }
    bool mixed_hbm_wht64() const noexcept {
        return resolve_hbm_wht_plan_split(hbm_fp8_layers_, layer_wht64_mask_).mixed_hbm_wht;
    }
    bool any_wht64_sram() const noexcept {
        return dsv41_any_wht_sram_layers(hbm_fp8_layers_, layer_wht64_mask_);
    }
    bool any_w2_hilo_hbm(bool is_prefill) const noexcept {
        for (int l = 0; l < hbm_fp8_layers_ && l < 40; ++l) {
            if (layer_uses_w2_hilo(l, is_prefill)) return true;
        }
        return false;
    }
    bool any_w2_hilo_sram(bool is_prefill) const noexcept {
        for (int l = std::max(0, hbm_fp8_layers_); l < 40; ++l) {
            if (layer_uses_w2_hilo(l, is_prefill)) return true;
        }
        return false;
    }
    bool any_w2_hilo_any(bool is_prefill) const noexcept {
        return any_w2_hilo_hbm(is_prefill) || any_w2_hilo_sram(is_prefill);
    }
    bool use_hcl_fp32_ = false;
    int hbm_fp8_layers_ = 0;     // Hybrid EP4: layers [0..hbm_fp8_layers_-1] promoted to HBM FP8_152; rest SRAM Ping-Pong!
    bool use_draft_fp8_moe_ = false;
    bool use_mtp_mxfp4_f8_ = false;         // Use FP8-MAC mxfp4_vmoe_f8_up/dn for 3L MTP routed MoE when draft_fp8_moe=0 (~2.7 MiB scales).
    bool use_hbm_bf16_dense_ = false;
    bool use_hbm_fp8_dense_ = false;       // Store 40L target Big-3 dense weights as Per-Channel FP8_143 (+bias_shift=4), freeing +4.37 GiB HBM!
    bool use_hbm_fp8_dense_hilo_ = false;  // One-Pass Hi+Lo [2T, K] stacked FP8_143 MME for Big-3 dense (7-bit BF16-equiv activation precision!)
    bool use_fp8_shared_expert_ = false;   // Store 40L target shared.w13 as Tight PoT FP8_143 (+bias_shift=4, +0.88 GiB HBM on normalized x_norm).
    bool use_fp8_sh2_ = false;             // Store shared.w2 as FP8_143 (default 0 keeps exact BF16 to avoid SwiGLU outlier spikes).
    bool use_fp8_sh_hilo_ = false;         // Hi+Lo stacked FP8_143 MME for shared.w13 (and shared.w2 when use_fp8_sh2_=1).
    bool use_fp8_wqa_ = false;             // Store 40L target attn.wq_a as Tight PoT FP8_143 (+0.244 GiB HBM).
    bool use_fp8_wkv_ = false;             // Store 40L target attn.wkv as Tight PoT FP8_143 (+0.098 GiB HBM).
    bool use_bf16_wqkv_ = false;           // Phase 4A W4.8 (E8-a): 4c TP4 BF16 merged wq_a+wkv [K=5120,N=1792] in-place (+0 B HBM, 0-ULP).
    bool use_fp8_engwkv_ = false;          // Store L1/L14 engram.wkv as FP8_143 (default 0 keeps exact BF16 for unnormalized engram_emb).
    bool use_fp8_idxqb_ = false;           // Store 8x idx.wq_b as Tight PoT FP8_143 (+0.039 GiB HBM).
    bool dedup_shared_hbm_ = false;
    mutable PrefixHash128 cached_prefix_fp_{};
    mutable bool cached_prefix_fp_ready_ = false;
    int sram_moe_max_mcap_ = 256;
    bool dspark_enabled_ = false;
    bool use_mtp_varlen_ = false;
    bool smart_dyn_k_conf_ = false;
    bool c1_t12_enabled_ = false;
    bool c1_tree_enabled_ = false;
    bool rdec_surplus_applied_ = false;
    bool stream_mir_unbound_ = false;
    DraftTpMoeLayout draft_tp_moe_layout_{};
    bool use_draft_tp_moe_ = false;
    C1EngramPrelaunchController c1_engram_prelaunch_;
    void prelaunch_c1_engram(const SpecTreeTopology& tree, int start_pos, int K, bool g1);
    void drain_c1_engram_prelaunch();
    int mtp_moe_inter_dim() const noexcept { return use_draft_tp_moe_ ? draft_tp_moe_layout_.f_loc : 2304; }
    float c1_tree_max_p1_ = 0.65f;
    float c1_tree_min_p2_ = 0.15f;
    float c1_tree_min_ratio_ = 0.35f;
    int32_t last_tree_b_toks_[2] = {0, 0};
    bool mtp_conf_debug_ = false;
    std::array<float, 5> mtp_conf_temp_{1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    bool dfly2_enabled_ = false;
    bool dfly2_fp8_head_ = false;
    bool draft_fp8_head_ = false;
    int dfly2_top_k_ = 3;
    int dfly2_topk_head_ = 0;    // 0=exact full 129280 LM head (FP8_143 MME when dfly2_fp8_head_ else BF16); 256/512=sparse cand!
    bool use_two_stage_lmhead_ = false;
    int lmhead_k_part_ = 24;
    float lmhead_w_max_l2_ = kBoundedW8A8FailClosedErr;
    float lmhead_w_err_max_l2_ = kBoundedW8A8FailClosedErr;
    std::atomic<uint64_t> cov_lmhead_bounded_certified_{0};
    std::atomic<uint64_t> cov_lmhead_bounded_fallbacks_{0};
    bool last_verify_has_sparse_ = false;
    bool use_p4_fused_path_ = true;
    bool use_compact_kv_ = false;
    bool use_compact_idx_k_ = false;
    bool use_index_mirror_ = false;
    bool use_compact_win_ = false;
    bool use_prefix_compact_swa_ = true;
    bool use_mxfp8_engwkv_ = false;
    int idx_mirror_slot_ = 0;
    // Phase P9-1 feature flags & bounded C6WriteJournal:
    bool use_c1_zero_bounce_ = true;
    bool use_c1_chain_commit_ = true;
    bool use_c6_journal_ = true;
    bool use_small_t_ag_ = true;
    int c1_sram_kcap_ = 10;
    bool use_c1_mega_mhc_ = true;
    int c1_credit_stride_ = 6;
    bool use_c1_sram_oproj_ = true;
    int c1_dense_1pass_ = 1;
    bool use_c1_async_engram_ = true;
    struct C1KcapStats {
        bool enabled = false;
        int rank = 0;
        int kcap = 8;
        uint64_t steps = 0;
        uint64_t layers = 0;
        uint64_t ovf_layers = 0;
        uint64_t ovf_groups = 0;
        uint64_t ovf_hits = 0;
        uint64_t sram_slots = 0;
        int max_ovf_groups = 0;
        ~C1KcapStats() { report(true); }
        void record(int n_sram, int n_ovf, int n_hits) {
            ++layers;
            sram_slots += uint64_t(n_sram);
            if (n_ovf > 0) {
                ++ovf_layers;
                ovf_groups += uint64_t(n_ovf);
                ovf_hits += uint64_t(n_hits);
                if (n_ovf > max_ovf_groups) max_ovf_groups = n_ovf;
            }
        }
        void step_done() {
            ++steps;
            if (enabled && rank == 0 && (steps % 20u == 0u)) report(false);
        }
        void report(bool is_final) const {
            if (!enabled || rank != 0 || layers == 0) return;
            const double ovf_pct = 100.0 * double(ovf_layers) / double(layers);
            const double avg_slots = double(sram_slots) / double(layers);
            const double avg_ovf_grp = double(ovf_groups) / double(layers);
            const double avg_ovf_hits = double(ovf_hits) / double(layers);
            std::printf("[dsv41] C1_KCAP_STATS%s kcap=%d steps=%llu sram_layers=%llu ovf_layers=%llu (%.2f%%) "
                        "avg_sram_slots=%.2f avg_ovf_grp=%.2f avg_ovf_hits=%.2f max_ovf_grp=%d\n",
                        is_final ? "(final)" : "", kcap,
                        static_cast<unsigned long long>(steps),
                        static_cast<unsigned long long>(layers),
                        static_cast<unsigned long long>(ovf_layers),
                        ovf_pct, avg_slots, avg_ovf_grp, avg_ovf_hits, max_ovf_groups);
        }
    };
    C1KcapStats c1_kcap_stats_;
    bool c1_commit_pending_ = false;
    bool c1_deferred_ingest_pending_ = false;  // Phase 4A W2: SoloRegion deferred post-commit ingest pending
    uint32_t c1_deferred_d2h_credits_ = 0u;    // Phase 4B W1.2 (#2B): Pending async solo D2H host_sob credits
    struct C6WriteJournal {
        bool active = false;
        int slot = 0;
        int start_pos = 0;
        int speculative_len = 0;
        size_t prev_hist_len = 0;
        int32_t spec_toks[12] = {};
        uint64_t rounds_committed = 0;
        uint64_t rounds_rolled_back = 0;
        void begin(int s, int pos, size_t hist_len = 0, const int32_t* toks = nullptr, int k_ver = 6) {
            active = true;
            slot = s;
            start_pos = pos;
            speculative_len = k_ver;
            prev_hist_len = hist_len;
            if (toks) {
                const int n = std::min(k_ver, 12);
                for (int i = 0; i < n; ++i) spec_toks[i] = toks[i];
            }
        }
        void commit(int committed, int k_ver = 6) {
            if (active) {
                ++rounds_committed;
                if (committed < k_ver) ++rounds_rolled_back;
            }
            active = false;
            speculative_len = 0;
        }
    };
    C6WriteJournal c6_journal_;
    void drain_c1_commit();
    // Phase P9-2: 512K-1M ShadowKV Host RAM Offload (G2M_HOST_KV_OFFLOAD=1 or auto >=256K):
    bool use_host_kv_offload_ = false;
    int host_kv_hbm_rows_ = 0;
    HostKvOffloadStore host_kv_;
    HbmBreakdown hbm_post_init_snap_{};
    mutable bool host_kv_stats_printed_ = false;
    KvTraceWriter kv_trace_;
    std::vector<int32_t> trace_cidx_tmp_;
    std::vector<int32_t> trace_cand_tmp_;
    void trace_emit_c_idxs(uint32_t step_id, uint8_t phase, int layer_id, int kv_owner, int ratio,
                           const int32_t* tok_slots, const int32_t* tok_pos, int T,
                           bool from_host_kv_cache, bool capture_cand_blocks = false,
                           const int32_t* committed_slots = nullptr,
                           const int32_t* committed_lrows = nullptr, int num_committed = 0,
                           const uint8_t* tok_active = nullptr);
    // Phase P7 prefill breakthrough flags:
    bool use_sinkhorn_64lane_ = true;
    bool use_sp4_dev_chain_ = true;
    bool use_pf_paged_moe_ = true;
    bool use_online_sram_idx_ = true;    // G2M_ONLINE_SRAM_IDX: 64K 2-stage VLM Regime-1 Top-K + 4-way batched idx_mme
    bool use_pf_w2_1pass_ = false;       // G2M_PF_W2_1PASS: 0=exact Hi+Lo W2 (passes eval_ppl_logprob + 0 overflow @ T=2048!), 1=single-pass PoT W2
    bool use_pf_sp4_512_tail_ = true;    // G2M_PF_SP4_512_TAIL: pf128 SP4/SP8 tail for remainder prefix tokens
    bool use_pf_split_attn_ = true;      // G2M_PF_SPLIT_ATTN: split att_sp640 into shared 256 win + 512 sparse (2-pass MME!)
    int pf_attn_fp8_ = 2;                // W2b V1-1 CLI (--pf-attn-fp8): 0=BF16, 1=QK FP8+PV BF16, 2=QK+PV FP8 W=32 (default)
    bool use_pf_union_attn_ = false;     // G2M_PF_UNION_ATTN: Unified Q=16/32/64 Union-Gather Big-M (M=1024, N=512) FlashAttention!
    int pf_union_q_ = 64;                // G2M_PF_UNION_Q: query block size in {16, 32, 64}
    bool use_pf_1cat_moe_ = true;        // G2M_PF_1CAT_MOE: 1Cat delayed 256-col de-interleave after ReduceScatter!
    // Boost Wave 3: True M=1024 1-pass FP8 Dense + v41f Wq.A+Wkv + 5376B FP8 Packet AG + Async Engram + Overlapped MoE
    bool use_pf_dense_1pass_ = true;     // G2M_PF_DENSE_1PASS: enable M=1024/2048 big-M tiled FP8 Dense on prefill
    int pf_hilo_mask_ = 15;              // Selective Hi+Lo bitmask (b0=eng,b1=wqkv,b2=wqb+idx,b3=woa,b4=wob,b5=sh; default 15 = wo_b+sh 1-pass)
    int pf_dec_hilo_mode_ = 0;           // G2M_PF_DEC_HILO: optional selective decoder Hi+Lo override (0=off; full Hi+Lo W2 enabled by default!)
    bool use_v41f_wqkv_ = true;          // G2M_V41F_WQKV: merged Wq.A+Wkv [1792, 5120] single FP8 MME on L0..19
    bool use_pf_fp8_ag_ = true;          // G2M_PF_FP8_AG: pre-AG local route + 5376B FP8 packet AllGather
    bool use_pf_async_engram_ = true;    // G2M_PF_ASYNC_ENGRAM: ZOS async Engram H2D overlapped behind L0 & L10..13
    bool use_pf_idx_bf16_out_ = true;    // G2M_PF_IDX_BF16_OUT: 128-wide BF16-out 8192-key MME Indexer (2x less SRAM traffic!)
    bool use_pf_idx_fp8_ = false;        // G2M_PF_IDX_FP8: FP8_143 MME Indexer (2x MME peak & 2x less HBM read!)
    bool use_route3b_ = false;           // W7.5 Route 3B: +8256-float bmax128 tail in DP idx_scores (HBM BF16 dense + compact idx_k only)
    bool use_route1c_ = false;           // W7.5 Route 1C: persistent 132 B/row FP8_143 + F32 k_scale indexer sidecar pool
    bool use_pf_cand_l24_ = false;       // G2M_PF_CAND_L24: TPC Candidate-Block cross-layer sparse Indexer on L24..36 (default 0: MME 8192-key is 5x faster in prefill; L20 still emits cand_blocks!)
    bool use_pf_cand_mme_ = true;        // G2M_PF_CAND_MME: MME-accelerated L20->L24..36 Candidate-Block sparse Indexer (O(1) 16K keys above min_pos!)
    int pf_cand_mme_min_pos_ = 32768;    // G2M_PF_CAND_MME_MIN_POS: min chunk start_pos for MME candidate-block sparse Indexer on L24..36
    bool use_pf_sp4_overshoot_ = true;   // G2M_PF_SP4_OVERSHOOT: eliminate power-of-2 tail stair-step via exact 256-row win_sync rollback!
    bool use_pf_attn_bgemm_ = true;      // G2M_PF_ATTN_BGEMM: hardware BGEMM [16/8/4, 64, 512] replacing 16x serial M=64 MME calls!
    bool use_rope_half_ = true;          // G2M_ROPE_HALF: half-width [max_pos, 32] RoPE tables (saves 512 MiB @ 1M!)
    bool use_rope_2d_ = true;            // G2M_ROPE_2D: 2D decomposed [dim0, d1, 2] RoPE tables (~1 MiB up to 1M+, saves 255-511 MiB!)
    bool use_pf_stream_idx_ = true;      // G2M_PF_STREAM_IDX: 64K-segment streaming online Indexer Top-K (caps o_isc<=256 MiB!)
    bool use_pf_topk_1t_ = true;         // G2M_PF_TOPK_1T: 1-token-per-workitem 2-phase prefill Indexer Top-K (0 tmp_idx / pure-SLM merge!)
    bool use_pf_topk_vpu_radix_ = true;  // G2M_PF_TOPK_VPU_RADIX: 100% VPU 32-bit exact Radix merge on cnt_s>512 (eliminates scalar heap cliff!)
    bool use_pf_idx_reduce_fuse_ = true; // G2M_PF_IDX_REDUCE_FUSE: fuse online T_run survivor mask + tile_cnt into reduce_bf16 (skips pf0 scores read!)
    bool use_stream_idx_mirror_ = false; // G2M_STREAM_IDX_MIRROR: single 16 MiB streaming BF16 idx_mirror (auto >128K!)
    bool use_kv_paged_ = false;          // Phase 4A W3: unified elastic 544 KiB paged idx_k + tail-borrowed Solo/PrefillStage
    bool pf_tick_capture_last_chunk_ = false;
    bool pf_tick_capture_armed_ = false;
    double last_pf_tick_chunk_ms_ = 0.0;
    int last_pf_tick_chunk_T_ = 0;
    int last_pf_tick_chunk_pos0_ = 0;
    std::vector<DirectTickEvent> last_pf_tick_events_;
    uint32_t flat_sram_kchunk_ = 48u;    // 50 for e_loc=100 (2 chunks instead of 3!), 48 for e_loc=96
    uint32_t moe_grp_cap_ = 384u;        // Phase 9B W9B.0: dynamic grp[G_max, 4] cap (384 on 4c +0 B; >= E_loc+TG*6/4 on 8c)
    static DirectTpcTensor rope_tensor(uint64_t addr, const Dsv41RopeTables& r, uint32_t pad = 0u) {
        const uint32_t ndims = (r.dim2 > 1u) ? 3u : 2u;
        return {addr, DType::F32, ndims, {r.dim0, r.dim1, r.dim2, 1u, 1u}, {0u, 0u, 0u, 0u, 0u}, pad};
    }
    // Boost Wave 2: DeepInfer EPLB (+R pow2 redundant experts/rank, minimizing sum_step max_rank)
    bool ep4_eplb_active_ = false;
    int ep4_redundant_ = 0;
    int ep4_eplb_decode_coalesce_min_t_ = 12;  // G2M_EPLB_COALESCE_MIN_T: keep T<min_t (T=1,5,6) exact, coalesce T in [min_t..max_t]
    int ep4_eplb_decode_coalesce_max_t_ = 128;  // G2M_EPLB_DECODE_COALESCE: coalesces replicas onto balanced (ge+l) & rmask
    std::unique_ptr<DeviceBuffer> ep4_eplb_lut_buf_[2];  // E7b double-buffered i32 [40, 384] packed rank-local EPLB LUT (+60 KiB)
    EplbDoubleBufferController eplb_ctrl_{};
    bool eplb_trickle_active_ = false;
    std::vector<int> eplb_dirty_layers_;
    std::vector<EplbCopyOp> eplb_pending_copies_;
    size_t eplb_layer_copy_cursor_ = 0;
    std::vector<int32_t> ep8_dyn_lut_staging_;
    std::array<std::array<int8_t, 384>, 40> ep8_dyn_owner_staging_{};
    std::array<std::array<int8_t, 384>, 40> ep8_dyn_split_peer_staging_{};
    std::array<std::array<std::array<int16_t, 64>, 40>, 8> ep8_dyn_slot_ge_staging_{};
    // P0-2: Snapshot of previous active routing shadow tables (for O(1) rollback without rewinding slot_ge_).
    std::vector<int32_t> ep8_dyn_lut_prev_;
    std::array<std::array<int8_t, 384>, 40> ep8_dyn_owner_prev_{};
    std::array<std::array<int8_t, 384>, 40> ep8_dyn_split_peer_prev_{};
    bool ep8_dyn_has_prev_snapshot_ = false;
    // P0-1: Rank-0 synchronized monotonic clock (ns) for 8-rank lockstep guard/cooldown boundaries.
    uint64_t eplb_last_synced_ns_ = 0ull;
    bool eplb_trickle_enabled() const noexcept {
        return eplb_trickle_effective(ep8_dyn_rep_active_, cfg_.eplb_trickle, eplb_ctrl_.partition());
    }
    // Phase 9C-3: 48+8 Identity-Primary + Online Augmenting-Path Dynamic Hot Replicas (8c Track B only; C<=8 strict freeze!)
    bool ep8_dyn_rep_active_ = false;
    int ep8_dyn_rep_slots_ = 0;        // 0, 4, or 8 replica slots [48..48+R-1] per layer
    int ep8_dyn_rep_steps_ = 0;
    int ep8_dyn_rep_rebalances_ = 0;
    std::vector<int32_t> ep8_dyn_lut_host_;                          // [40 * 384] rank-local LUT shadow
    std::array<std::array<std::array<int16_t, 64>, 40>, 8> ep8_dyn_slot_ge_{};
    std::array<std::array<int8_t, 384>, 40> ep8_dyn_owner_{};
    std::array<std::array<int8_t, 384>, 40> ep8_dyn_split_peer_{};
    std::array<std::array<float, 384>, 40> ep8_dyn_ema_{};
    std::array<std::array<uint32_t, 64>, 40> ep8_dyn_win_cnt_{};
    void maybe_rebalance_ep8_dyn_replicas(int B_local, int TG_ver);
    // Phase 8 W3: Full TP-MoE (8c DP2xTP4 -> TP8 F_loc=288; 4c 128K -> TP4 F_loc=576).
    bool use_tp8_moe_ = false;
    bool use_tp4_moe_ = false;
    bool use_tp_moe() const { return use_tp8_moe_ || use_tp4_moe_; }
    bool use_tp_w13_tb() const { return use_tp8_moe_; }
    int moe_inter_dim() const { return use_tp8_moe_ ? (2304 / 8) : (use_tp4_moe_ ? (2304 / 4) : 2304); }
    int ep_local_experts() const { return use_tp_moe() ? 384 : (384 / cfg_.world_size + ep4_redundant_); }
    int ep_e_start_default() const {
        if (ep8_dyn_rep_active_) return -1000000 - cfg_.rank * 48;
        return use_tp_moe() ? 0 : (cfg_.rank * ep_local_experts());
    }
    // Early layers [0..6] stay on exact BF16-activation vMoE in C1 zero-bounce on EP4
    // (when hbmL < 7, layers [hbmL..6] run MXFP4 vMoE at 0 B HBM cost, preserving 0% accuracy loss!).
    // Under Full TP4-MoE (F_loc=576), all non-HBM layers use TP4 batched SRAM PP (MXFP4 vMoE hardcodes F=2304).
    int c1_zb_sram_start() const {
        if (cfg_.c1_exact_moe) return 40;
        if (any_wht64_sram()) return std::min(40, hbm_fp8_layers_);
        return std::min(40, std::max(hbm_fp8_layers_, use_tp4_moe_ ? 0 : 7));
    }
    uint64_t eplb_lut_addr(int l) const {
        const auto& buf = ep4_eplb_lut_buf_[eplb_ctrl_.active_buf()];
        return buf ? (buf->address() + uint64_t(l) * 384ull * 4ull) : 0ull;
    }
    uint32_t eplb_route_e_start(int l, int T_tokens, uint32_t default_e_start, bool allow_dyn_rep = false) const {
        if (ep8_dyn_rep_active_) {
            // Hard C<=8 (B_local<=1, TG<=48) & Prefill identity freeze gate -> 100% bit-exact BatchInv & Oracle!
            return (allow_dyn_rep && T_tokens > 48) ? 0u : uint32_t(-1000000 - cfg_.rank * 48);
        }
        return (ep4_eplb_active_ &&
                (cfg_.c1_exact_moe ||
                 (ep4_eplb_decode_coalesce_max_t_ > 0 &&
                  T_tokens >= ep4_eplb_decode_coalesce_min_t_ && T_tokens <= ep4_eplb_decode_coalesce_max_t_)))
                   ? uint32_t(-(l + 1))
                   : default_e_start;
    }
    int pf_macro_T_ = 256;
    uint64_t tp4_flat_min_rows_ = 18432ull;
    int cur_prefill_total_hint_ = 0;  // Active prefill_slot_range total length so in-flight stage_upgrade never undersizes PrefillStage
    int moe_mme_min_tg_ = 64;
    std::unique_ptr<DeviceBuffer> shared_bf16_arena_;
    uint64_t f8_wqkv_addr_[40] = {};  // Wave 1.5 R1-2: 40L in-place [K=5120, N=1792] FP8 Wq.A+Wkv (+0 B HBM; f8_wqkv_arena_ deleted!)
    bool use_comp_pair_ = false;      // Wave 1.5 R1-2: L2/L8/L14 adjacent comp.wkv+comp.wgate merged N=1024 GEMM (+0 B HBM)
    std::unique_ptr<DeviceBuffer> dense_f8_scale_arena_;
    uint64_t f8_wqb_scale_addr_[40] = {};
    uint64_t f8_woa_scale_addr_[40] = {};
    uint64_t f8_wob_scale_addr_[40] = {};
    uint64_t f8_sh13_scale_addr_[40] = {};
    uint64_t f8_sh2_scale_addr_[40] = {};
    uint64_t f8_wqa_scale_addr_[40] = {};
    uint64_t f8_wkv_scale_addr_[40] = {};
    uint64_t f8_engwkv_scale_addr_[2] = {};   // 0:L1, 1:L14
    uint64_t f8_idxqb_scale_addr_[40] = {};   // non-zero on index_source_layers
    std::unique_ptr<DeviceBuffer> expert_fp8_arena_;
    std::unique_ptr<DeviceBuffer> mtp_bf16_arena_;
    std::unique_ptr<DeviceBuffer> mtp_fp8_arena_;
    std::unique_ptr<DeviceBuffer> fp8_head_buf_;
    uint64_t fp8_head_addr_ = 0;
    uint64_t bf16_wqa_addr_[40] = {};
    uint64_t bf16_wkv_addr_[40] = {};
    uint64_t bf16_wqb_addr_[40] = {};
    uint64_t bf16_woa_addr_[40] = {};
    uint64_t bf16_wob_addr_[40] = {};
    uint64_t bf16_sh13_addr_[40] = {};
    uint64_t bf16_sh2_addr_[40] = {};
    uint64_t bf16_engwkv_addr_[2] = {};  // 0:L1, 1:L14
    uint64_t bf16_idxqb_addr_[40] = {};  // non-zero on index_source_layers
    uint64_t bf16_hc_attn_fn_[40] = {};  // BF16 copy of hc_attn.fn [24, 20480] for Direct MME hc_mix!
    uint64_t bf16_hc_ffn_fn_[40] = {};   // BF16 copy of hc_ffn.fn  [24, 20480] for Direct MME hc_mix!
    uint64_t bf16_mtp_hc_attn_fn_[3] = {};
    uint64_t bf16_mtp_hc_ffn_fn_[3] = {};
    uint64_t fp8_w13_addr_[40] = {};
    uint64_t fp8_w2_addr_[40] = {};
    uint64_t mxfp4_w13_w_addr_[40] = {};
    uint64_t mxfp4_w13_s_addr_[40] = {};
    uint64_t mxfp4_w2_w_addr_[40] = {};
    uint64_t mxfp4_w2_s_addr_[40] = {};
    std::unique_ptr<DeviceBuffer> moe_f8_scale_arena_;
    uint64_t w13_c_code_base_ = 0, w13_c_scale_base_ = 0, w2_c_code_base_ = 0, w2_c_scale_base_ = 0;
    uint64_t w13_c_code_addr_[40] = {}, w13_c_scale_addr_[40] = {}, w2_c_code_addr_[40] = {}, w2_c_scale_addr_[40] = {};
    std::unique_ptr<DeviceBuffer> mtp_moe_f8_scale_arena_;
    uint64_t mtp_w13_c_code_addr_[3] = {}, mtp_w13_c_scale_addr_[3] = {};
    uint64_t mtp_w2_c_code_addr_[3] = {}, mtp_w2_c_scale_addr_[3] = {};
    uint64_t bf16_mtp_mainproj_addr_ = 0;
    uint64_t bf16_mtp_wqa_addr_[3] = {};
    uint64_t bf16_mtp_wkv_addr_[3] = {};
    uint64_t bf16_mtp_wqb_addr_[3] = {};
    uint64_t bf16_mtp_woa_addr_[3] = {};
    uint64_t bf16_mtp_wob_addr_[3] = {};
    uint64_t bf16_mtp_sh13_addr_[3] = {};
    uint64_t bf16_mtp_sh2_addr_[3] = {};
    uint64_t fp8_mtp_w13_addr_[3] = {};
    uint64_t fp8_mtp_w2_addr_[3] = {};
    uint64_t mtp2_conf_proj_addr_ = 0;

    std::unique_ptr<EngramTable> engram_;
    MTPVarlenScheduler mtp_varlen_;
    Dsv41RopeTables rope_;
    Dsv41KvCache kv_;
    Kernels k_;
    MmeTemplate mme_lmhead_t1_, mme_lmhead_t4_, mme_lmhead_t5_, mme_lmhead_t6_, mme_lmhead_t8_;
    MmeTemplate mme_lmhead_t12_, mme_lmhead_t16_, mme_lmhead_t24_, mme_lmhead_t40_, mme_lmhead_t48_, mme_lmhead_t80_, mme_lmhead_t96_;
    MmeTemplate mme_markov_t1_, mme_markov_t2_, mme_markov_t4_, mme_markov_t8_, mme_markov_t16_;
    MmeTemplate mme_gate_t6_, mme_gate_t8_, mme_gate_t16_, mme_gate_t32_, mme_gate_t48_;
    MmeTemplate mme_gate_t64_, mme_gate_t96_, mme_gate_t192_, mme_gate_t384_;
    MmeTemplate mme_mtpgate_t5_, mme_mtpgate_t40_, mme_mtpgate_t80_, mme_mtpgate_t160_, mme_mtpgate_t320_;
    MmeTemplate mme_wqb_t4_, mme_wqb_t5_, mme_wqb_t6_, mme_wqb_t8_, mme_wqb_t12_, mme_wqb_t16_, mme_wqb_t24_, mme_wqb_t40_, mme_wqb_t48_, mme_wqb_t80_, mme_wqb_t96_;
    MmeTemplate mme_woa_t4_, mme_woa_t5_, mme_woa_t6_, mme_woa_t8_, mme_woa_t12_, mme_woa_t16_, mme_woa_t24_, mme_woa_t40_, mme_woa_t48_, mme_woa_t80_, mme_woa_t96_;
    MmeTemplate mme_woa_s8_t4_, mme_woa_s8_t5_, mme_woa_s8_t6_, mme_woa_s8_t8_, mme_woa_s8_t12_, mme_woa_s8_t16_, mme_woa_s8_t24_, mme_woa_s8_t40_, mme_woa_s8_t48_, mme_woa_s8_t80_, mme_woa_s8_t96_;
    MmeTemplate mme_woa_s8_p128_, mme_woa_s8_p256_, mme_woa_s8_p512_;
    // Track S S4: Synthesized BF16 row-interleaved V4B (dual_io_ldc, G=tp4_woa_grps()) & V4A (out_ldc, G=8 DFly2)
    // eliminating dsv41_woa_transpose + per-group MME loop on M<=128 (verified -64..-83 us/40L at 50 MHz).
    static MmeTemplate synth_woa_bf16_v4(uint32_t M, uint32_t G, bool dual_io);
    MmeTemplate mme_woa_v4b_t1_, mme_woa_v4b_t4_, mme_woa_v4b_t5_, mme_woa_v4b_t6_, mme_woa_v4b_t8_;
    MmeTemplate mme_woa_v4b_t12_, mme_woa_v4b_t16_, mme_woa_v4b_t24_, mme_woa_v4b_t40_, mme_woa_v4b_t48_;
    MmeTemplate mme_woa_v4b_t80_, mme_woa_v4b_t96_, mme_woa_v4b_p128_;
    MmeTemplate mme_woa_v4a_g8_t1_, mme_woa_v4a_g8_t2_, mme_woa_v4a_g8_t4_, mme_woa_v4a_g8_t6_, mme_woa_v4a_g8_t8_;
    MmeTemplate mme_woa_v4a_g8_t12_, mme_woa_v4a_g8_t16_, mme_woa_v4a_g8_t24_, mme_woa_v4a_g8_t48_, mme_woa_v4a_g8_t96_;
    MmeTemplate mme_wob_t4_, mme_wob_t5_, mme_wob_t6_, mme_wob_t8_, mme_wob_t12_, mme_wob_t16_, mme_wob_t24_, mme_wob_t40_, mme_wob_t48_, mme_wob_t80_, mme_wob_t96_;
    MmeTemplate mme_sh13_t4_, mme_sh13_t5_, mme_sh13_t6_, mme_sh13_t8_, mme_sh13_t12_, mme_sh13_t16_, mme_sh13_t24_, mme_sh13_t40_, mme_sh13_t48_, mme_sh13_t80_, mme_sh13_t96_;
    MmeTemplate mme_sh2_t4_, mme_sh2_t5_, mme_sh2_t6_, mme_sh2_t8_, mme_sh2_t12_, mme_sh2_t16_, mme_sh2_t24_, mme_sh2_t40_, mme_sh2_t48_, mme_sh2_t80_, mme_sh2_t96_;
    MmeTemplate mme_comp_t4_, mme_comp_t6_, mme_comp_t8_, mme_comp_t12_, mme_comp_t16_, mme_comp_t24_, mme_comp_t48_, mme_comp_t96_;
    MmeTemplate mme_comp_pair_t4_, mme_comp_pair_t6_, mme_comp_pair_t8_, mme_comp_pair_t12_, mme_comp_pair_t16_, mme_comp_pair_t24_, mme_comp_pair_t48_, mme_comp_pair_t96_;
    MmeTemplate mme_p_comp_pair_128_, mme_p_comp_pair_256_, mme_p_comp_pair_512_, mme_p_comp_pair_1024_, mme_p_comp_pair_2048_;
    MmeTemplate mme_hcmix_sk2_t6_, mme_hcmix_sk2_t8_, mme_hcmix_sk2_t12_, mme_hcmix_sk2_t16_, mme_hcmix_sk2_t24_, mme_hcmix_sk2_t48_, mme_hcmix_sk2_t96_, mme_p_hcmix_sk2_128_;
    MmeTemplate mme_gate_sk2_t6_, mme_gate_sk2_t8_, mme_gate_sk2_t12_, mme_gate_sk2_t16_, mme_gate_sk2_t24_, mme_gate_sk2_t32_, mme_gate_sk2_t48_, mme_gate_sk2_t64_, mme_gate_sk2_t96_, mme_p_gate_sk2_128_;
    MmeTemplate mme_mainproj_t6_, mme_mainproj_t12_, mme_mainproj_t24_, mme_mainproj_t48_, mme_mainproj_t96_;
    MmeTemplate mme_wqa_t5_, mme_wqa_t6_, mme_wqa_t12_, mme_wqa_t16_, mme_wqa_t24_, mme_wqa_t40_, mme_wqa_t48_, mme_wqa_t80_, mme_wqa_t96_;
    MmeTemplate mme_wkv_t5_, mme_wkv_t6_, mme_wkv_t12_, mme_wkv_t16_, mme_wkv_t24_, mme_wkv_t40_, mme_wkv_t48_, mme_wkv_t80_, mme_wkv_t96_;
    // Phase 4A W4.8 (E8-a): synthesized 4c BF16 merged wq_a+wkv [K=5120, N=1792] (G_4w1h, M>=24 decode/verify)
    // + 0-ULP strided wqa/wkv (ldb=1792, force_k_chunk=2560 for C1/B2/pf48 & Auto for M>=128 prefill/YOCO).
    static MmeTemplate synth_bf16_wqkv(uint32_t M);
    static MmeTemplate synth_bf16_wqa_strided(uint32_t M, MmeGeometry geo = MmeGeometry::Auto,
                                              uint32_t force_k_chunk = 0u);
    static MmeTemplate synth_bf16_wkv_strided(uint32_t M);
    MmeTemplate mme_wqkv_t6_, mme_wqkv_t12_, mme_wqkv_t16_, mme_wqkv_t24_, mme_wqkv_t48_, mme_wqkv_t96_;
    MmeTemplate mme_p_wqkv_128_;
    MmeTemplate mme_wqa_s1792_t6_, mme_wqa_s1792_t12_, mme_wqa_s1792_t48_;
    MmeTemplate mme_wkv_s1792_t6_, mme_wkv_s1792_t12_, mme_wkv_s1792_t48_;
    MmeTemplate mme_p_wqa_s1792_128_, mme_p_wqa_s1792_256_, mme_p_wqa_s1792_512_;
    MmeTemplate mme_p_wkv_s1792_128_, mme_p_wkv_s1792_256_, mme_p_wkv_s1792_512_;
    MmeTemplate mme_engwkv_t6_, mme_engwkv_t12_, mme_engwkv_t16_, mme_engwkv_t24_, mme_engwkv_t48_, mme_engwkv_t96_;
    MmeTemplate mme_idxqb_t6_, mme_idxqb_t12_, mme_idxqb_t16_, mme_idxqb_t24_, mme_idxqb_t48_, mme_idxqb_t96_;
    MmeTemplate mme_moe13_fp8_t8_, mme_moe13_fp8_t16_, mme_moe13_fp8_t32_, mme_moe13_fp8_t64_, mme_moe13_fp8_t128_, mme_moe13_fp8_t256_;
    MmeTemplate mme_moe2_fp8_t8_, mme_moe2_fp8_t16_, mme_moe2_fp8_t32_, mme_moe2_fp8_t64_, mme_moe2_fp8_t128_, mme_moe2_fp8_t256_;
    MmeTemplate mme_moe13_f8_t8_, mme_moe13_f8_t16_, mme_moe13_f8_t32_, mme_moe13_f8_t64_, mme_moe13_f8_t128_, mme_moe13_f8_t256_, mme_moe13_f8_t512_;
    MmeTemplate mme_mtp_moe13_f8_t16_, mme_mtp_moe2_f8_t16_;
    MmeTemplate mme_moe2_f8_t8_, mme_moe2_f8_t16_, mme_moe2_f8_t32_, mme_moe2_f8_t64_, mme_moe2_f8_t128_, mme_moe2_f8_t256_, mme_moe2_f8_t512_;
    MmeTemplate mme_att_qk_384_256_, mme_att_pv_384_256_;
    MmeTemplate mme_att_qk_384_640_, mme_att_pv_384_640_;
    MmeTemplate mme_att_qk_64_640_,  mme_att_pv_64_640_;
    MmeTemplate mme_att_qk_320_256_, mme_att_pv_320_256_;
    MmeTemplate mme_hcmix_t5_, mme_hcmix_t6_, mme_hcmix_t12_, mme_hcmix_t16_, mme_hcmix_t24_, mme_hcmix_t40_, mme_hcmix_t48_, mme_hcmix_t80_, mme_hcmix_t96_;
    // Phase 5: AngelSlim DFly2-B6 Direct MME templates
    MmeTemplate mme_att_qk_384_768_, mme_att_pv_384_768_;
    MmeTemplate mme_att_qk_64_256_,  mme_att_pv_64_256_;
    MmeTemplate mme_mtpgate_t6_, mme_mtpgate_t48_, mme_mtpgate_t96_, mme_mtpgate_t192_, mme_mtpgate_t384_;
    MmeTemplate mme_dfly_eh_t1_, mme_dfly_eh_t2_, mme_dfly_eh_t4_, mme_dfly_eh_t8_, mme_dfly_eh_t16_;
    MmeTemplate mme_dfly_hcin_t1_, mme_dfly_hcin_t2_, mme_dfly_hcin_t4_, mme_dfly_hcin_t6_;
    MmeTemplate mme_dfly_hcin_t8_, mme_dfly_hcin_t12_, mme_dfly_hcin_t16_, mme_dfly_hcin_t24_, mme_dfly_hcin_t48_, mme_dfly_hcin_t96_;
    MmeTemplate mme_dfly_hcdn_t1_, mme_dfly_hcdn_t2_, mme_dfly_hcdn_t4_, mme_dfly_hcdn_t8_, mme_dfly_hcdn_t16_;
    MmeTemplate mme_wqb_t1_, mme_wqb_t2_, mme_woa_t1_, mme_woa_t2_, mme_wob_t1_, mme_wob_t2_, mme_lmhead_t2_;
    MmeTemplate mme_lmhead_f8_t1_, mme_lmhead_f8_t2_, mme_lmhead_f8_t4_, mme_lmhead_f8_t8_, mme_lmhead_f8_t12_, mme_lmhead_f8_t16_, mme_lmhead_f8_t24_, mme_lmhead_f8_t40_, mme_lmhead_f8_t80_;
    // EAT Iter 1: T=128 Reusable Direct MME Prefill + L20 BF16 Compressor templates
    MmeTemplate mme_p_wqa_128_, mme_p_wkv_128_, mme_p_wqb_128_, mme_p_woa_128_, mme_p_wob_128_;
    MmeTemplate mme_p_sh13_128_, mme_p_sh2_128_, mme_p_engwkv_128_, mme_p_idxqb_128_, mme_p_hcmix_128_;
    MmeTemplate mme_p_gate_128_, mme_p_comp_128_, mme_p_comp_bf16_128_, mme_p_idxwk_64_, mme_p_idxwk_128_;
    MmeTemplate mme_p_att_qk_512_256_, mme_p_att_pv_512_256_, mme_p_att_qk_512_768_, mme_p_att_pv_512_768_;
    MmeTemplate mme_att_qk_64_512_, mme_att_pv_64_512_;
    MmeTemplate mme_comp_bf16_t6_, mme_comp_bf16_t12_, mme_comp_bf16_t16_, mme_comp_bf16_t24_, mme_comp_bf16_t48_, mme_comp_bf16_t96_;
    // EAT Iter 3: Direct MME Indexer dot-product templates
    MmeTemplate mme_p_idx_dot_t8_1024_, mme_p_idx_dot_t8_2048_;
    MmeTemplate mme_d_idx_dot_t6_4096_, mme_d_idx_dot_t6_8192_, mme_d_idx_dot_t1_8192_;
    MmeTemplate mme_d_idx_dot_t3_8192_, mme_d_idx_dot_t2_8192_;
    MmeTemplate mme_d_idx_dot_f8_bf16_t6_4096_, mme_d_idx_dot_f8_bf16_t6_8192_, mme_d_idx_dot_f8_bf16_t1_8192_;
    MmeTemplate mme_d_idx_dot_f8_bf16_t3_8192_, mme_d_idx_dot_f8_bf16_t2_8192_;
    MmeTemplate mme_d_idx_dot_f8_bf16_t16_4096_, mme_d_idx_dot_f8_bf16_t16_8192_;
    // EAT Iter 4: T=256 Direct MME Prefill templates
    MmeTemplate mme_p_wqa_256_, mme_p_wkv_256_, mme_p_wqb_256_, mme_p_woa_256_, mme_p_wob_256_;
    MmeTemplate mme_p_sh13_256_, mme_p_sh2_256_, mme_p_engwkv_256_, mme_p_idxqb_256_, mme_p_hcmix_256_;
    MmeTemplate mme_p_gate_256_, mme_p_comp_256_, mme_p_comp_bf16_256_, mme_p_idxwk_256_;
    MmeTemplate mme_p_idx_dot_t16_1024_, mme_p_idx_dot_t16_2048_;
    // 4-card Long-Context T=512 Direct MME Prefill templates
    MmeTemplate mme_p_wqa_512_, mme_p_wkv_512_, mme_p_wqb_512_, mme_p_woa_512_, mme_p_wob_512_;
    MmeTemplate mme_p_sh13_512_, mme_p_sh2_512_, mme_p_engwkv_512_, mme_p_idxqb_512_, mme_p_hcmix_512_;
    MmeTemplate mme_p_gate_512_, mme_p_gate_1024_, mme_p_gate_2048_, mme_p_gate_4096_, mme_p_comp_512_, mme_p_comp_bf16_512_, mme_p_idxwk_512_;
    MmeTemplate mme_p_hcmix_1024_, mme_p_comp_1024_, mme_p_comp_bf16_1024_, mme_p_idxwk_1024_, mme_p_sh_w2_1024_;
    MmeTemplate mme_p_hcmix_2048_, mme_p_comp_2048_, mme_p_comp_bf16_2048_, mme_p_idxwk_2048_, mme_p_sh_w2_2048_;
    MmeTemplate mme_p_idx_dot_t16_4096_, mme_p_idx_dot_t16_8192_;
    MmeTemplate mme_p_idx_dot_t32_1024_, mme_p_idx_dot_t32_2048_, mme_p_idx_dot_t32_4096_, mme_p_idx_dot_f8_t32_4096_;
    MmeTemplate mme_p_idx_dot_bf16_t16_8192_, mme_p_idx_dot_bf16_t16_4096_;
    MmeTemplate mme_p_idx_dot_f8_bf16_t32_8192_, mme_p_idx_dot_f8_bf16_t16_8192_;
    MmeTemplate mme_p_idx_dot_f8_bf16_t32_4096_, mme_p_idx_dot_f8_bf16_t16_4096_, mme_p_idx_dot_f8_bf16_t8_4096_;
    MmeTemplate mme_p_idx_dot_f8_152_t32_8192_, mme_p_idx_dot_f8_152_t16_8192_;
    MmeTemplate mme_p_idx_dot_f8_152_t32_4096_, mme_p_idx_dot_f8_152_t16_4096_, mme_p_idx_dot_f8_152_t8_4096_;
    MmeTemplate mme_p_att_qk_512_512_, mme_p_att_pv_512_512_, mme_p_att_qk_512_1024_, mme_p_att_pv_512_1024_;
    MmeTemplate mme_p_att_qk_1024_512_, mme_p_att_pv_1024_512_;
    MmeTemplate mme_p_att_bgemm_qk_16_64_512_, mme_p_att_bgemm_pv_16_64_512_;
    MmeTemplate mme_p_att_bgemm_qk_8_64_512_, mme_p_att_bgemm_pv_8_64_512_;
    MmeTemplate mme_p_att_bgemm_qk_4_64_512_, mme_p_att_bgemm_pv_4_64_512_;
    MmeTemplate mme_p_att_qk_f8_b16_, mme_p_att_qk_f8_b32_;
    MmeTemplate mme_p_att_pv_f8_b16_, mme_p_att_pv_f8_b32_;
    MmeTemplate mme_p_att_qk_f8_win_, mme_p_att_pv_f8_win_;
    struct DenseF8Mmes {
        MmeTemplate t1, t2, t4, t6, t8, t12, t16, t24, t32, t48, t96, t192;
        MmeTemplate p128, p256, p512, p1024, p2048;
    };
    DenseF8Mmes f8_wqa_, f8_wkv_, f8_wqkv_, f8_wqb_, f8_woa_, f8_wob_, f8_sh13_, f8_sh2_, f8_engwkv_, f8_idxqb_;
    DenseF8Mmes f8_wqb_tp4_, f8_wob_tp4_, f8_sh13_tp4_, f8_sh2_tp4_;
    MmeTemplate mme_wqb_tp4_t4_, mme_wqb_tp4_t5_, mme_wqb_tp4_t6_, mme_wqb_tp4_t8_, mme_wqb_tp4_t12_, mme_wqb_tp4_t16_;
    MmeTemplate mme_wqb_tp4_t24_, mme_wqb_tp4_t40_, mme_wqb_tp4_t48_, mme_wqb_tp4_t80_, mme_wqb_tp4_t96_;
    MmeTemplate mme_wob_tp4_t4_, mme_wob_tp4_t5_, mme_wob_tp4_t6_, mme_wob_tp4_t8_, mme_wob_tp4_t12_, mme_wob_tp4_t16_;
    MmeTemplate mme_wob_tp4_t24_, mme_wob_tp4_t40_, mme_wob_tp4_t48_, mme_wob_tp4_t80_, mme_wob_tp4_t96_;
    MmeTemplate mme_sh13_tp4_t4_, mme_sh13_tp4_t5_, mme_sh13_tp4_t6_, mme_sh13_tp4_t8_, mme_sh13_tp4_t12_, mme_sh13_tp4_t16_;
    MmeTemplate mme_sh13_tp4_t24_, mme_sh13_tp4_t40_, mme_sh13_tp4_t48_, mme_sh13_tp4_t80_, mme_sh13_tp4_t96_;
    MmeTemplate mme_sh2_tp4_t1_, mme_sh2_tp4_t2_, mme_sh2_tp4_t4_, mme_sh2_tp4_t5_, mme_sh2_tp4_t6_, mme_sh2_tp4_t8_;
    MmeTemplate mme_sh2_tp4_t12_, mme_sh2_tp4_t16_, mme_sh2_tp4_t24_, mme_sh2_tp4_t40_, mme_sh2_tp4_t48_, mme_sh2_tp4_t80_, mme_sh2_tp4_t96_;
    MmeTemplate mme_p_sh2_tp4_128_, mme_p_sh2_tp4_256_, mme_p_sh2_tp4_512_;
    MmeTemplate mme_p_wqb_tp4_128_, mme_p_wqb_tp4_256_, mme_p_wqb_tp4_512_;
    MmeTemplate mme_p_wob_tp4_128_, mme_p_wob_tp4_256_, mme_p_wob_tp4_512_;
    MmeTemplate mme_p_sh13_tp4_128_, mme_p_sh13_tp4_256_, mme_p_sh13_tp4_512_;
    MmeTemplate mme_lmhead_tp4_t1_, mme_lmhead_tp4_t4_, mme_lmhead_tp4_t5_, mme_lmhead_tp4_t6_, mme_lmhead_tp4_t8_;
    MmeTemplate mme_lmhead_tp4_t12_, mme_lmhead_tp4_t16_, mme_lmhead_tp4_t24_, mme_lmhead_tp4_t40_, mme_lmhead_tp4_t48_, mme_lmhead_tp4_t80_, mme_lmhead_tp4_t96_;
    MmeTemplate mme_lmhead_tp4_f8_t1_, mme_lmhead_tp4_f8_t4_, mme_lmhead_tp4_f8_t6_, mme_lmhead_tp4_f8_t8_, mme_lmhead_tp4_f8_t12_;
    MmeTemplate mme_lmhead_tp4_f8_t16_, mme_lmhead_tp4_f8_t24_, mme_lmhead_tp4_f8_t40_, mme_lmhead_tp4_f8_t48_, mme_lmhead_tp4_f8_t80_, mme_lmhead_tp4_f8_t96_;
    MmeTemplate mme_markov_tp4_t1_, mme_markov_tp4_t2_, mme_markov_tp4_t4_, mme_markov_tp4_t8_, mme_markov_tp4_t16_;
    MmeTemplate mme_att_qk_16_256_, mme_att_pv_16_256_, mme_att_qk_16_640_, mme_att_pv_16_640_;
    MmeTemplate mme_att_qk_16_512_, mme_att_pv_16_512_, mme_att_qk_80_256_, mme_att_pv_80_256_;
    MmeTemplate mme_att_qk_96_256_, mme_att_pv_96_256_, mme_att_qk_96_640_, mme_att_pv_96_640_;
    MmeTemplate mme_p_att_bgemm_qk_16_16_512_, mme_p_att_bgemm_pv_16_16_512_;

    int tp4_heads() const { return use_tp4_dense_ ? 16 : 64; }
    int tp4_woa_grps() const { return use_tp4_dense_ ? 2 : 8; }
    int tp4_vocab() const { return use_tp4_dense_ ? 32320 : 129280; }
    int tp4_vocab_off() const { return use_tp4_dense_ ? (tp_rank_ * 32320) : 0; }
    int tp4_sh_inter() const { return use_tp4_dense_ ? 768 : 2304; }
    int tp4_sh_w13_dim() const { return use_tp4_dense_ ? 1536 : 4608; }
    uint64_t attn_sink_addr(uint64_t base) const { return use_tp4_dense_ ? (base + uint64_t(tp_rank_) * 16ull * 4ull) : base; }
    // Covers up to max(96, cap_verify_tokens(max_slots)) for deterministic rank-order AllGather+FP32 reduction:
    // - max_slots <= 33 (S <= 96): capped at 96 so dynamic prefill tails T in [97..128] NEVER overflow sc_.y_moe_ag/sc_.attn_out.
    // - max_slots > 33 (S == 128, FB128): extends exact-FP32 AllGather+reduce to T<=128 (+0 B extra HBM) to avoid
    //   4-card hcclBfloat16 AllReduce cyclic ring non-associative BF16 rounding drift at T=128.
    int tp4_ag_max_t() const {
        return (use_tp4_dense_ && !is_dp2_tp4()) ? std::max(128, tp4_ag_max_tokens(cfg_.max_slots))
                                                 : tp4_ag_max_tokens(cfg_.max_slots);
    }
    bool tp4_use_ag(int T) const { return use_small_t_ag_ && !is_dp2_tp4() && (T <= tp4_ag_max_t()); }
    bool c1_use_ep8_ag() const { return use_small_t_ag_ && (cfg_.world_size > 1) && !use_hcl_fp32_; }
    bool dp2_tp4_att_ag(int T) const { return use_small_t_ag_ && (T <= tp4_ag_max_t()); }
    bool dp2_moe_f32() const { return is_dp2_tp4() && (cfg_.world_size > 1); }
    bool dp2_ver_packed_ag(int T_loc) const {
        return dsv41_dp2_use_packed_ag(is_dp2_tp4(), use_small_t_ag_, T_loc, tp4_ag_max_t(), cfg_.comm_rs_fp32);
    }
    bool tp4_sh_direct() const {
        return use_tp4_dense_ && use_hbm_bf16_dense_ && !use_fp8_shared_expert_ && !use_hcl_fp32_;
    }
    bool c1_direct_sh_owner() const { return tp4_sh_direct() && (!is_dp2_tp4() || dp_rank_ == 0); }
    int tp4_logits_base_ = 0;
    int tp4_logits_rows_ = 0;
    int tp4_sparse_rows_ = 0;
    Scratch sc_;

    std::vector<std::vector<int32_t>> comp_hist_;  // size max_slots
    std::vector<int32_t> c1_g1_hist_;              // Phase 7 W1.3: isolated C1 Engram history on DP2xTP4 Group 1
    int c1_g1_prev_pos_ = -1;
    int32_t c1_g1_prev3_[3] = {0, 0, 0};
    std::vector<int32_t> dfly_last_tok_;           // size max_slots (raw vocab id at pos-1 for slot-0 prev_tok!)
    int32_t dfly_verify_toks_[kMaxVerifyTokens] = {};  // last verified toks6_batch [B_local * 6] to update dfly_last_tok_ on commit!
    std::unique_ptr<HostBuffer> h_engram_l1_;
    std::unique_ptr<HostBuffer> h_engram_l1_next_;
    std::unique_ptr<HostBuffer> h_engram_l14_;
    std::unique_ptr<HostBuffer> h_small_;
    std::unique_ptr<HostBuffer> prefix_stage_buf_[2];
    std::unique_ptr<Event> prefix_stage_ev_[2];
    // Wave V2.3: lazy host-only 2x16 MiB THP DevVA staging pool (+0 B HBM; unmapped on destruction).
    std::unique_ptr<PrefixDevVaSlabPool> prefix_devva_pool_;
    uint8_t* prefix_devva_ptr_[2] = {nullptr, nullptr};
    uint64_t prefix_devva_va_[2] = {0ull, 0ull};
    bool prefix_devva_init_tried_ = false;
    std::vector<int> interior_cap_pos_;
    std::vector<InteriorSwaCapture> interior_captures_;

    void ensure_prefix_stage_bufs(bool double_buf);
    void ensure_prefix_devva_stage_bufs();
    std::vector<std::pair<uint64_t, uint64_t>> build_prefix_segments(int slot, int prefix_len, bool full_40l) const;

    // Pre-cached flat per-layer shared weight addresses (eliminates ~800 string map probes/chunk in prefill!)
    struct LayerWeightAddrs {
        uint64_t hc_attn_fn = 0, hc_attn_scale = 0, hc_attn_base = 0, attn_norm = 0;
        uint64_t q_norm = 0, kv_norm = 0, attn_sink = 0, attn_sink_full = 0;
        uint64_t hc_ffn_fn = 0, hc_ffn_scale = 0, hc_ffn_base = 0, ffn_norm = 0;
        uint64_t gate_w = 0, gate_bias = 0;
        uint64_t engram_qk_w = 0;
        uint64_t comp_wkv = 0, comp_wgate = 0, comp_norm = 0;
        uint64_t idx_wk = 0, idx_k_norm = 0, idx_wproj = 0;
    };
    LayerWeightAddrs laddr_[40];
    float host_attn_sink_full_[40][64] = {};

    // Pre-built reusable T=1 C1 decode plans
    std::unique_ptr<DirectPlan> dec_embed_;
    LayerDecodePlans dec_layers_[40];
    std::unique_ptr<DirectPlan> dec_pre_g1_[40];  // Phase 7 W1.3: DP2xTP4 Group-1 lightweight T=1 decode pre (Engram+hc_attn)
    std::unique_ptr<DirectPlan> dec_post_moe_;
    std::unique_ptr<DirectPlan> dec_post_moe_l_[40];
    DirectPlan* dec_post_moe_for(int l) const { return dec_post_moe_l_[l] ? dec_post_moe_l_[l].get() : dec_post_moe_.get(); }
    std::unique_ptr<DirectPlan> dec_layers_lc_pre_[40][2];  // Lazy SRAM MME attn (pos > 256 -> LC_128k_pure!)
    std::unique_ptr<DirectPlan> dec_lc_idx_a_[8][2];        // Split LC T=1 index layers (up to iw) for Direct MME Indexer!
    std::unique_ptr<DirectPlan> dec_lc_idx_topk_[8][2];     // Split LC T=1 topk+commit only (when G2M_HOST_KV_OFFLOAD=1)!
    std::unique_ptr<DirectPlan> dec_lc_idx_b_[8][2];        // Split LC T=1 index layers (topk_p1..moe, or attn..moe on offload)!
    std::unique_ptr<DirectPlan> idx_mme_t1_64k_[2];         // Double-buffered 16x8192 (128K, dynamic opt_mask!) T=1 MME indexer plans!
    std::unique_ptr<DirectPlan> idx_tail_t1_[2];            // Double-buffered 24-TPC F32-exact tail scorer for T=1 (rem <= 512)!
    std::unique_ptr<DirectPlan> idx_mme_t1_pruned_;         // Zero-patch T=1 SRAM cand_k MME indexer plan (L24..36 >16K, slot 3!)
    std::unique_ptr<DirectPlan> idx_topk_stream_t1_;        // Shared T=1 streaming 64K-segment Top-K plan (~5 KiB code_pool!)
    std::unique_ptr<DirectPlan> idx_unpack_seg_[4];         // 4-buf balanced-24-TPC MXFP4->BF16 idx_k unpacker (~6 KiB total!)
    std::unique_ptr<DirectPlan> idx_page_scatter_pl_;       // Phase 4A W3: 24-TPC SP4 cross-page idx_k scatter (~1.5 KiB!)
    // W7.5 Route 1C persistent 132 B/row (FP8_143 + F32 k_scale) sidecar pool (+0 B when route1c=0).
    std::unique_ptr<DeviceBuffer> r1c_pool_;
    int r1c_pool_frames_ = 0;
    uint64_t r1c_dummy_page_ = 0;
    R1cPageCacheTracker r1c_cache_{};
    std::unique_ptr<DirectPlan> r1c_iq_pl_;
    int r1c_iq_pl_t_ = 0;
    std::unique_ptr<DirectPlan> r1c_iq_c1_pl_;
    std::unique_ptr<DirectPlan> r1c_unpack_pl_;
    std::unique_ptr<DirectPlan> r1c_unpack_c1_pl_[4];
    DirectPlan* r1c_prepare_unpack_c1_plan(int kv_owner, int slot, uint32_t k_base,
                                           int n_rows, int phys, int ratio, uint64_t active_pos_buf);
    uint64_t r1c_hits_ = 0, r1c_full_unpacks_ = 0, r1c_tail_unpacks_ = 0;
    uint64_t r1c_dp_calls_ = 0, r1c_c1_calls_ = 0;
    uint64_t r1c_f8_addr(int phys) const noexcept {
        return (r1c_pool_ && phys >= 0 && phys < r1c_pool_frames_)
                   ? (r1c_pool_->address() + uint64_t(phys) * kR1cFrameB)
                   : r1c_dummy_page_;
    }
    uint64_t r1c_ksc_addr(int phys) const noexcept {
        return (r1c_pool_ && phys >= 0 && phys < r1c_pool_frames_)
                   ? (r1c_pool_->address() + uint64_t(phys) * kR1cFrameB + kR1cDataB)
                   : (r1c_dummy_page_ + kR1cDataB);
    }
    void r1c_invalidate_slot_pages(int kv_owner, int slot, int row0, int row1) noexcept;
    DirectPlan* r1c_ensure_iq_plan(int T_iq);
    void r1c_ensure_pages(int kv_owner, const int* slots, const uint32_t* k_bases, const int* p_lo_per_job,
                          const int* clen_per_job, int n_jobs, std::vector<int>& out_tail_idx);
    void r1c_run_unpack_job(int kv_owner, int slot, uint32_t k_base, int n_rows, int phys, int ratio);
    void r1c_run_c1_prepare(int kv_owner, int slot, uint32_t k_base, uint32_t n_tiles, int clen, int ratio, bool run_iq, int T_iq = 6);
    struct DpIdxPageJob {
        int slot_b = 0;
        int t_base = 0;
        uint32_t k_base = 0u;
    };
    void patch_dp_mme_seg_plan(int dp_k_idx, int bi, int k_ver, int kv_owner, int ratio,
                               uint64_t active_pos_buf, const DpIdxPageJob* jobs, int n_tiles,
                               int layer_l = -1);
    void patch_dp_cand_mme_plan(DirectPlan& pl, int k_ver, int slot_base, uint64_t active_pos_buf,
                                int t_off, int n_tok, int layer_l = -1);
    std::unique_ptr<DirectPlan> idx_unpack_f8_seg_;         // Shared balanced-24-TPC MXFP4->FP8_143+kscale unpacker (~1.5 KiB!)
    std::unique_ptr<DirectPlan> idx_cand_mme_t8_[4];        // Shared 4x 8-token SRAM ping-pong MME L24..36 candidate-block indexer (~44 KiB!)
    // Phase 4B W2 (#3) / Phase 9C-4B / Post-9 P10-B2: Shared multi-slot B>=2 SRAM-direct paged MME Indexer plans (K in {6,3,2,1,4})
    // 8c Track B K=6: [0]=flex 1..16, [1]=full 32 A, [2]=full 32 B; all K!=6 & 4cC/8cA: compact [0]=flex 1..8, [1]=full 8 (+0 B!)
    static constexpr int kNumDpIdxK = 5;
    std::unique_ptr<DirectPlan> idx_mme_dp_seg_[kNumDpIdxK][3];
    int dp_idx_seg_flex_tiles_[kNumDpIdxK] = {8, 8, 8, 8, 8};
    int dp_idx_seg_full_tiles_[kNumDpIdxK] = {8, 8, 8, 8, 8};
    // Phase 6 W2.1 (Topic 2A): Prefix-Aware Shared-Page Batched F32 MME Indexer (p_idx_dot_t16_8192 + R(16), 36.25 MiB SRAM)
    std::unique_ptr<DirectPlan> idx_mme_dp_sh_multi_;       // Plan A: 1..8 distinct shared pages (<=16 tokens each, 1 round/page)
    std::unique_ptr<DirectPlan> idx_mme_dp_sh_reuse_;       // Plan B: 1 shared page, 1 unpack -> 2..8 MME rounds (<=128 tokens!)
    SharedIdxStats shared_idx_stats_{};
    std::vector<int> slot_kv_seq_len_;                      // Exact committed KV seq_len per slot (Gaudi2-dsv41 010d8c6 bounds guard)
    std::unique_ptr<DirectPlan> dp_idx_cand_mme_t8_[2];     // 2-buf 8-token DP pruned L24..36 SRAM ping-pong MME (24 MiB SRAM)
    std::unique_ptr<DirectPlan> dp_idx_cand_mme_t4_;        // 4-token DP pruned L24..36 tail for B=2 T=12 (16 MiB SRAM)
    bool dec_plans_built_ = false;
    bool dec_lc_built_ = false;
    std::unique_ptr<DirectPlan> dec_head_;
    bool dec_head_is_two_stage_ = false;
    std::atomic<uint64_t> cov_verify_b6_steps_{0};
    std::atomic<uint64_t> cov_verify_b12_steps_{0};
    std::atomic<uint64_t> cov_verify_t6_steps_{0};
    std::atomic<uint64_t> cov_verify_t12_steps_{0};
    std::atomic<uint64_t> cov_verify_t24p_steps_{0};
    std::atomic<uint64_t> cov_pf_attn_fp8_sp_calls_{0};
    std::atomic<uint64_t> cov_two_stage_lmhead_calls_{0};
    std::atomic<uint64_t> cov_bf16_full_lmhead_calls_{0};

    // Lazily pre-built DPxEP multi-stream buckets: idx 0=B1, 1=B2, 2=B4, 3=B8, 4=B16 (C64 on 4 cards!)
    DpBucket dp_buckets_[5];

    // Reusable patched DirectPlans for T=128 chunked prefill (C1 & DP8, ~2.5 MiB ECB total!)
    struct Prefill128Plans {
        bool built = false;
        bool dp_built = false;
        bool sp4_only = false;
        bool linear_win = false;
        uint32_t idx_scores_stride = 0;
        uint32_t cand_bmax_stride = 0;
        bool idx_mme_4k_bf16 = false;
        bool idx_mme_8k_bf16 = false;
        int n_sp640_plans = 1;
        int sp640_plan_uh = 128;
        uint32_t sp640_wave_w = 16u;
        uint32_t sp640_q_h_loc = 64;
        bool sp640_has_preunpack = false;
        std::unique_ptr<DirectPlan> embed;
        std::unique_ptr<DirectPlan> hmean;
        std::unique_ptr<DirectPlan> engram;
        std::unique_ptr<DirectPlan> engram_var[2];    // Wave 2A R1-5: L1/L14 per-layer Engram HiLo variants (key = eng_hilo)
        std::unique_ptr<DirectPlan> qkv;
        std::unique_ptr<DirectPlan> qkv_idx;          // Wave 1.5 R1-2: 8 index layers wq_b+idx.wq_b colocated in merged MME FIFO
        std::unique_ptr<DirectPlan> q_proj;
        std::unique_ptr<DirectPlan> q_proj_idx;       // Wave 1.5 R1-2: 8c SP4 index layers wq_b+idx.wq_b colocated in merged MME FIFO
        std::unique_ptr<DirectPlan> qkv_kv_only;
        // Wave 2A R1-5: Per-layer Dense HiLo variants (built ONLY when dense_hilo_var_bits_ != 0!)
        std::unique_ptr<DirectPlan> qkv_var[4];       // key = (wqkv_hilo << 1) | wqb_hilo
        std::unique_ptr<DirectPlan> qkv_idx_var[4];
        std::unique_ptr<DirectPlan> q_proj_var[2];    // key = wqb_hilo
        std::unique_ptr<DirectPlan> q_proj_idx_var[2];
        std::unique_ptr<DirectPlan> idx_prep_var[2];
        std::unique_ptr<DirectPlan> idx_prep_nomme_var[2];
        std::unique_ptr<DirectPlan> post_attn_var[4]; // key = (woa_hilo << 1) | wob_hilo
        std::unique_ptr<DirectPlan> shared_hilo[2][2];
        std::unique_ptr<DirectPlan> shared_up_hilo[2][2];
        bool shared_fused_epilogue = false;
        std::unique_ptr<DirectPlan> comp_r2;
        std::unique_ptr<DirectPlan> comp_r1;
        std::unique_ptr<DirectPlan> idx_score_r2;
        std::unique_ptr<DirectPlan> idx_score_r1;
        std::unique_ptr<DirectPlan> idx_score_r2_var[2];
        std::unique_ptr<DirectPlan> idx_score_r1_var[2];
        std::unique_ptr<DirectPlan> idx_prep;
        std::unique_ptr<DirectPlan> idx_prep_nomme;   // Wave 1.5 R1-2: idx_prep skipping duplicate idx.wq_b MME when qkv_idx/q_proj_idx ran
        std::shared_ptr<DirectPlan> idx_mme_1024[2];
        std::shared_ptr<DirectPlan> idx_mme_2048[2];
        std::shared_ptr<DirectPlan> idx_mme_4096[4];
        std::shared_ptr<DirectPlan> idx_mme_8192[8];
        bool idx_half_shared = false;
        int idx_8k_last_hi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int idx_4k_last_hi = 0;
        int* idx_8k_last_hi_ptr = idx_8k_last_hi;
        int* idx_4k_last_hi_ptr = &idx_4k_last_hi;
        std::shared_ptr<DirectPlan> idx_topk[2];
        std::unique_ptr<DirectPlan> dfly_save;
        std::unique_ptr<DirectPlan> win_commit_hi;  // T=256 only: commits kv_cur[128..255] after Half 0 attention!
        std::unique_ptr<DirectPlan> att_win[4];
        std::unique_ptr<DirectPlan> att_sh768_r2[4];
        std::unique_ptr<DirectPlan> att_sh768_r1[2];
        std::unique_ptr<DirectPlan> att_sp640_r2;          // 4B-W1.3 (#2A): merged delta-patched plan (or p=0 when att_sp640_r2_extra[0] exists)
        std::unique_ptr<DirectPlan> att_sp640_r2_extra[3]; // Dedicated p=1..3 (pf512 p=1 on 4c/8c; pf1024 p=1..3 on 8c -> 0 host syncs!)
        std::unique_ptr<DirectPlan> att_sp640_r1;
        bool use_union_attn = false;
        uint32_t union_q_blk = 64u;
        uint32_t union_max_tiles = 22u;
        int n_union_win = 0;
        int n_union_blk = 0;
        uint64_t union_last_cmp_a = 0;
        std::unique_ptr<DirectPlan> att_union_build;
        std::unique_ptr<DirectPlan> att_union_win[16];
        std::unique_ptr<DirectPlan> att_union_blk[64];
        std::unique_ptr<DirectPlan> post_attn;
        std::unique_ptr<DirectPlan> post_attn_b;
        std::unique_ptr<DirectPlan> moe_c1;
        std::unique_ptr<DirectPlan> moe_dp;
        bool use_sram_moe = false;
        bool use_flat_moe = false;
        bool use_fp8_ag = false;
        bool use_v41f_wqkv = false;
        uint32_t sram_m_cap = 0;
        std::unique_ptr<DirectPlan> moe_pre_ag;
        std::unique_ptr<DirectPlan> moe_prep_c1;
        std::unique_ptr<DirectPlan> moe_prep_dp;
        std::unique_ptr<DirectPlan> moe_route_c1;
        std::unique_ptr<DirectPlan> moe_route_dp;
        // Phase 9A lazy VL route plans (built ONLY on first chunk containing image tokens -> +0 B code_pool on text!)
        std::unique_ptr<DirectPlan> moe_pre_ag_vl;
        std::unique_ptr<DirectPlan> moe_prep_c1_vl;
        std::unique_ptr<DirectPlan> moe_prep_dp_vl;
        std::unique_ptr<DirectPlan> moe_route_c1_vl;
        std::unique_ptr<DirectPlan> moe_route_dp_vl;
        std::unique_ptr<DirectPlan> moe_route_pkt_dp;
        std::unique_ptr<DirectPlan> moe_gather_flat_c1;
        std::unique_ptr<DirectPlan> moe_gather_flat_dp;
        std::unique_ptr<DirectPlan> moe_reduce_flat_c1;
        std::unique_ptr<DirectPlan> moe_reduce_flat_acc_c1;
        std::unique_ptr<DirectPlan> moe_reduce_flat_dp;
        std::unique_ptr<DirectPlan> moe_reduce_flat_acc_dp;
        std::unique_ptr<DirectPlan> moe_gather_flat_c1_wht64;
        std::unique_ptr<DirectPlan> moe_gather_flat_dp_wht64;
        std::unique_ptr<DirectPlan> moe_reduce_flat_c1_wht64;
        std::unique_ptr<DirectPlan> moe_reduce_flat_acc_c1_wht64;
        std::unique_ptr<DirectPlan> moe_reduce_flat_dp_wht64;
        std::unique_ptr<DirectPlan> moe_reduce_flat_acc_dp_wht64;
        std::unique_ptr<DirectPlan> moe_gather_ovf_c1;
        std::unique_ptr<DirectPlan> moe_gather_ovf_dp;
        std::unique_ptr<DirectDynMmeSet> dyn_moe_set;
        std::unique_ptr<DirectPlan> dyn_moe_exec_c1;
        std::unique_ptr<DirectPlan> dyn_moe_exec_pipe_c1;
        std::unique_ptr<DirectPlan> dyn_moe_exec_dp;
        std::unique_ptr<DirectPlan> dyn_moe_exec_pipe_dp;
        std::unique_ptr<DirectPlan> dyn_moe_exec_ovf_dp;
        std::unique_ptr<DirectDynMmeSet> sram_dyn_set;
        std::unique_ptr<DirectPlan> sram_w13[4];
        std::unique_ptr<DirectPlan> sram_w2[4];
        std::unique_ptr<DirectPlan> sram_reduce_c1;
        std::unique_ptr<DirectPlan> sram_reduce_dp;
        std::unique_ptr<DirectPlan> sram_ovf_exp;
        std::unique_ptr<DirectPlan> sram_ovf_red_c1;
        std::unique_ptr<DirectPlan> sram_ovf_red_dp;
        std::unique_ptr<DirectPlan> hbm_ovf_exp_c1;
        std::unique_ptr<DirectPlan> sp4_stage_cmp_r2;
        std::unique_ptr<DirectPlan> sp4_stage_cmp_r1;
        std::unique_ptr<DirectPlan> sp4_win_copy;
        std::unique_ptr<DirectPlan> sp4_win_head_copy;
        std::unique_ptr<DirectPlan> sp4_win_sync_256;
        std::unique_ptr<DirectPlan> shared[2];
        std::unique_ptr<DirectPlan> shared_up[2];
        std::unique_ptr<DirectPlan> shared_dn[2];
        std::unique_ptr<DirectPlan> add_sh_to_moe[2];
        std::unique_ptr<DirectPlan> shared_tp4_sp4[2];  // Phase 3B: 4-segment rank-local TP4 shared expert on x_glob -> y_moe_glob += s_out
        std::unique_ptr<DirectPlan> post_moe;
        std::unique_ptr<DirectPlan> post_moe_db[2];
        DirectPlan* post_moe_for(int db) const { return post_moe_db[db] ? post_moe_db[db].get() : post_moe.get(); }
        std::unique_ptr<DirectPlan> head;
        void reset() {
            *this = Prefill128Plans{};
            idx_8k_last_hi_ptr = idx_8k_last_hi;
            idx_4k_last_hi_ptr = &idx_4k_last_hi;
        }
    };
    Prefill128Plans pf48_;
    Prefill128Plans pf128_;
    Prefill128Plans pf256_;
    Prefill128Plans pf256_dec_;
    Prefill128Plans pf512_;
    Prefill128Plans pf1024_;
    Prefill128Plans pf2048_;
    std::unique_ptr<DirectPlan> sp4_unpack_wqb_;    // Shared zero-patch unpack sc_.sp4_w_wob [8192,1280,4] -> sc_.sp4_w_wqb [32768,1280]
    std::unique_ptr<DirectPlan> pf_pack_cmp_kv_f8_; // Wave 3A Target 4: shared 24-TPC linear MXFP4->FP8_143 pre-unpack plan (~12 KiB)

    // Shared prefill Indexer MME/Top-K plans across pf2048_/pf1024_ (idx_sub_T=1024) and pf256_/pf256_dec_ (idx_sub_T=256)
    // -> reclaims ~2.3-3.3 MiB code_pool so 131K --max-slots 2 --drafter dspark stays comfortably < 105 MiB!
    struct SharedPfIdxPlans {
        bool built = false;
        bool half_shared = false;
        bool mme_4k_bf16 = false;
        bool mme_8k_bf16 = false;
        bool trim_idx_pool = false;
        uint32_t isc_stride = 0;
        uint32_t bmax_stride = 0;
        std::shared_ptr<DirectPlan> mme_1024[2];
        std::shared_ptr<DirectPlan> mme_2048[2];
        std::shared_ptr<DirectPlan> mme_4096[4];
        std::shared_ptr<DirectPlan> mme_8192[8];
        std::shared_ptr<DirectPlan> topk[2];
        int mme_8k_last_hi[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int mme_4k_last_hi = 0;
    };
    SharedPfIdxPlans shared_idx1024_;
    SharedPfIdxPlans shared_idx256_;

    // Shared Paged Flat-Row Zero-Overflow MoE plans (built ONCE, shared across pf128/pf256/pf512/pf1024 -> saves ~11 MiB/bucket code_pool!)
    bool flat_moe_built_ = false;
    // Phase 9A opt-in VL state (+0 B HBM & 0 code_pool when cfg_.bias_vl_path is empty!)
    std::unique_ptr<DeviceBuffer> bias_vl_buf_;   // f32 [40, 384] = 61,440 B (60 KiB)
    std::unique_ptr<DeviceBuffer> vl_mask_buf_;   // lazy i32 [16384] = 64 KiB, allocated on first VL chunk
    const std::vector<VlSpan>* active_vl_spans_ = nullptr;
    bool dyn_chunk_has_vl_ = false;
    uint64_t bias_vl_addr(int l) const noexcept {
        return bias_vl_buf_ ? (bias_vl_buf_->address() + uint64_t(l) * 384ull * 4ull) : 0ull;
    }
    uint64_t vl_mask_addr() const noexcept { return vl_mask_buf_ ? vl_mask_buf_->address() : 0ull; }
    void ensure_vl_kernels_and_mask();
    void apply_vl_embed_overwrite(int start_pos, int T);
    bool prepare_chunk_vl_mask(const int32_t* token_ids, int start_pos, int T, bool global_sp4,
                               bool dp_need_ag, bool sp4_local_consensus = false);
    void ensure_pf_vl_route_c1(Prefill128Plans& pf, int chunk_T, const Prefill128Plans* keep_pf = nullptr);
    void ensure_pf_vl_route_dp(Prefill128Plans& pf, int chunk_T, const Prefill128Plans* keep_pf = nullptr);
    void ensure_pf48_vl_route_c1();
    std::unique_ptr<DirectDynMmeSet> flat_sram_dyn_set_;
    std::unique_ptr<DirectPlan> flat_sram_w13_[4];
    std::unique_ptr<DirectPlan> flat_sram_w2_[4];
    std::unique_ptr<DirectPlan> flat_sram_w13_wht64_[4];
    std::unique_ptr<DirectPlan> flat_sram_w2_wht64_[4];
    std::unique_ptr<DirectDynMmeSet> flat_hbm_dyn_set_;
    std::unique_ptr<DirectPlan> flat_hbm_exec_2s_;
    std::unique_ptr<DirectPlan> flat_hbm_exec_4s_;
    std::unique_ptr<DirectPlan> flat_hbm_exec_2s_wht64_;
    std::unique_ptr<DirectPlan> flat_hbm_exec_4s_wht64_;
    void ensure_flat_moe_plans();
    std::unique_ptr<DeviceBuffer> zb_layer_w_buf_;  // Lazy 40x4 u32 {w13_lo,w13_hi,w2_lo,w2_hi} (DP2xTP4 only, 0 B on Track B/C!)
    void ensure_zb_layer_w_buf();

    // 4B-W1.3 (#2A): Shared DP SRAM Ping-Pong MoE core plans (built ONCE across B2/B4/B8/B16/B64 -> saves ~11.8 MiB code_pool!)
    bool dp_shared_sram_built_ = false;
    std::unique_ptr<DirectDynMmeSet> dp_shared_sram_dyn_set_;
    std::shared_ptr<DirectDynMmeSet> dp_shared_dyn_moe_set_;
    std::unique_ptr<DirectPlan> dp_shared_sram_w13_core_[4];
    std::unique_ptr<DirectPlan> dp_shared_sram_w2_[4];
    std::unique_ptr<DirectPlan> dp_shared_sram_w2_wht64_[4];
    void ensure_dp_shared_sram_moe_plans();

    // Lazily pre-built DSpark (B=1,2,4,8,16/32,64) / DFly2 (frozen B=1,2,4,8,16) C1 + DPxEP buckets
    static constexpr int kNumDsparkDpBuckets = 6;
    static constexpr int kNumDfly2DpBuckets  = 5;
    DsparkC1Plans dspark_c1_;
    DsparkDpBucket dspark_dp_[kNumDsparkDpBuckets];
    DsparkDraftBucket dspark_draft_b32_;
    // W7.1/W7.2 True Hybrid Batch plans (T_budget in {128, 256}; reuses pf128_/pf256_ Dense/MoE/Head plans, +0 B HBM!)
    struct HybridPlans {
        int t_budget = 0;
        bool built = false;
        bool dp_built = false;
        bool fuse_o_f8 = false;
        uint64_t hyb_pos_dec = 0ull;
        uint64_t hyb_pos_pf = 0ull;
        std::unique_ptr<DirectPlan> qkv;
        std::unique_ptr<DirectPlan> comp_r2;
        std::unique_ptr<DirectPlan> comp_r1;
        std::unique_ptr<DirectPlan> idx_prep;
        std::unique_ptr<DirectPlan> idx_mme_pf;
        std::unique_ptr<DirectPlan> idx_cand_pf;
        std::unique_ptr<DirectPlan> idx_topk_pf[2];    // [0]=r2, [1]=r1 (128-row streaming Top-K over [UT-128..UT-1])
        std::unique_ptr<DirectPlan> idx_topk_dec[2];   // [0]=r2, [1]=r1 (128-row DP Top-K over [0..127], stride_dp)
        std::unique_ptr<DirectPlan> idx_topk_dec1[2];  // [0]=r2, [1]=r1 (16-row B=1 streaming Top-K over [0..15])
        std::unique_ptr<DirectPlan> attn_swa[2];       // [0]=rows [0..127], [1]=rows [128..255] when UT==256
        std::unique_ptr<DirectPlan> attn_r2[2];
        std::unique_ptr<DirectPlan> attn_r1[2];
        void reset() { *this = HybridPlans{}; }
    };
    HybridPlans hyb_plans_[2];  // [0]=T=128 (4c Lite + 8c), [1]=T=256 (8c)

    uint64_t dp_lru_clock_ = 0;
    Dfly2C1Plans dfly2_c1_;
    Dfly2DpBucket dfly2_dp_[kNumDfly2DpBuckets];

    static int dp_bucket_index(int B_local);
    void load_kernels();
    void load_dspark_templates();
    void load_dfly2_templates();
    void init_predequant_fixed_weights();
    void init_promoted_ep_weights(double t0_predeq);
    void verify_hbm_layout_invariants() const;
    uint64_t init_scratch_impl(bool dry_run, bool paged_idx, bool stream_idx_mirror);
    uint64_t calc_scratch_bytes(bool paged_idx, bool stream_idx_mirror) {
        return init_scratch_impl(/*dry_run=*/true, paged_idx, stream_idx_mirror);
    }
    void init_scratch() {
        (void)init_scratch_impl(/*dry_run=*/false, use_kv_paged_, use_stream_idx_mirror_);
    }
    void ensure_idx_unpack_plan();
    void ensure_idx_unpack_f8_plan();
    void ensure_idx_page_scatter_plan();
    void patch_idx_page_scatter(int s, int slot, int row0, int n_rows);
    bool ensure_idx_mapped(int slot, int exact_tokens, int lookahead = KvGeometry::kLookaheadRows);
    void patch_idx_unpack_f8_seg(int s, int slot, int row_start, int count, int ratio);
    void ensure_pf_cand_mme_plans();
    bool dp_mme_idx_supported(int B_local) const;
    bool dp_shared_idx_supported() const;
    void ensure_dp_mme_idx_plans(int k_ver, int keep_bi = -1);
    void ensure_dp_shared_idx_plans(int keep_bi = -1);
    void ensure_dp_cand_mme_plans(int keep_bi = -1);
    void patch_idx_unpack_seg(int s, int slot, int row_start, int count, int ratio, bool zero_base_dst,
                              int buf = 0, uint64_t dst_override = 0ull);
    void sync_idx_mirror_range(int s, int slot, int row_start, int count);
    void ensure_idx_mirror(int slot, int max_r1_rows = -1);
    void build_decode_plans();
    void ensure_decode_plans() { if (!dec_plans_built_) build_decode_plans(); }
    void ensure_decode_lc_plans();
    void ensure_dp_b1_lc_plans();
    struct PrefillEngramLookahead {
        std::future<void> fut_l1;
        int ready_pos = -1;
        int ready_len = 0;
        int next_chunk_pos = -1;
        int next_chunk_len = 0;
        int buf_idx = 0;  // 0 -> h_engram_l1_, 1 -> h_engram_l1_next_
    };
    PrefillEngramLookahead pf_lookahead_;
    int pf_lookahead_slot_ = -1;
    void drain_pf_lookahead();

    void prepare_prefill_chunk(Prefill128Plans& pf, int chunk_T, bool need_dp, bool force_hilo = false);
    void build_prefill_dp_plans(Prefill128Plans& pf, int chunk_T);
    void prepare_pf48_plans();
    Dsv41StepResult run_pf48_chunk(int kv_slot,
                                   const std::vector<int32_t>& token_ids,
                                   int start_pos,
                                   bool copy_logits,
                                   bool compute_logits,
                                   bool seed_dspark,
                                   int max_layers = 40);
    Dsv41StepResult run_prefill_chunk(Prefill128Plans& pf,
                                      int chunk_T,
                                      int kv_slot,
                                      const std::vector<int32_t>& token_ids,
                                      int start_pos,
                                      bool dp_mode,
                                      bool copy_logits,
                                      bool compute_logits,
                                      bool seed_dspark,
                                      PrefillEngramLookahead* lookahead = nullptr,
                                      const int32_t* score_targets = nullptr,
                                      int score_n = 0,
                                      std::vector<PromptTokenLogprob>* out_prompt_logprobs = nullptr,
                                      int max_layers = 40,
                                      int replay_min_pos = 0,
                                      bool sp4_mode = false,
                                      int sp4_win_sync_back = 0,
                                      int valid_len_override = -1,
                                      const int32_t* dp_chunk_valid_lens = nullptr,
                                      int dp_groups_n = 0);

    // Wave 3B-P2: 8-card Fence 59 2x1024 half-layer interleaved TBO macro pair executor.
    // Reuses pf1024_ via patch_addr + flush_patches_fence63 + [db=0/1] (+0 MiB plan duplication).
    void run_prefill_tbo_pair(Prefill128Plans& pf,
                              int chunk_T,
                              int kv_slot,
                              const std::vector<int32_t>& mb0_tokens,
                              int mb0_start_pos,
                              const std::vector<int32_t>& mb1_tokens,
                              int mb1_start_pos,
                              int sp4_win_sync_back_mb1 = 0);

    TboMicroBatchView make_tbo_mb_view(uint32_t lane, int start_pos) const noexcept;
    void patch_tbo_plans_for_mb(Prefill128Plans& pf, const TboMicroBatchView& mb,
                                std::vector<DirectPlan*>& dirty_out);
    void restore_tbo_plans_to_mb0(Prefill128Plans& pf);

    static int index_source_ordinal(int l) {
        switch (l) {
            case 2:  return 0;
            case 8:  return 1;
            case 14: return 2;
            case 20: return 3;
            case 24: return 4;
            case 28: return 5;
            case 32: return 6;
            case 36: return 7;
            default: return -1;
        }
    }

    // Plan-construction helpers
    void emit_layer_pre_moe(DirectPlan& pl, int l, int T, bool is_prefill, bool emit_r2_latent,
                            int prefill_cmp_new_r2, bool record_sublayers, int kv_slot = 0,
                            bool use_mme_attn_lc = false, int idx_split = 0,
                            bool short_ctx_mme = false, int replay_min_pos = 0,
                            bool stop_after_attn = false);
    void emit_layer_post_attn(DirectPlan& pl, int l, int T, bool ag_reduce, bool include_moe = true,
                              int ag_w_override = 0, bool f32_moe_out = false);
    void emit_layer_dp_pre_attn(DirectPlan& pl, int l, int B_local, bool emit_r2_latent, int idx_split = 0);
    void emit_layer_dp_moe_glob(DirectPlan& pl, int l, int T_glob, uint64_t x_in_addr, uint64_t y_out_addr);
    void emit_layer_shared(DirectPlan& pl, int l, int T, bool add_to_ymoe = false, uint64_t y_dst_override = 0ull);
    void emit_layer_shared_t1_up(DirectPlan& pl, int l);
    void emit_layer_shared_t1_dn(DirectPlan& pl, int l);
    void emit_layer_post_moe(DirectPlan& pl, int l, int T, bool f32_moe_sum = false,
                             bool fp8_sh2 = false, int c_scale_tag = -1, bool ag_reduce = false,
                             bool comb_tr = false, int sh_hilo_override = -1, bool deinter_sub = false,
                             bool no_aux = false, uint64_t y_sum_override = 0ull,
                             bool add_tbo_tags = false);
    bool emit_lmhead_plan(DirectPlan& pl, int T, const MmeTemplate& bf16_tmpl, const MmeTemplate* f8_tmpl,
                          const MmeTemplate* bf16_tmpl2 = nullptr, const MmeTemplate* f8_tmpl2 = nullptr,
                          int t_split = 0);
    const MmeTemplate& pick_f8_sh_mme(const DenseF8Mmes& g, int T) const;
    bool c1_sh_hilo(int T) const {
        if (T != 6 || c1_dense_1pass_ <= 0) return use_fp8_sh_hilo_;
        const bool one_pass = (c1_dense_1pass_ >= 2) || !use_fp8_sh2_;
        return use_fp8_sh_hilo_ && !one_pass;
    }
    const MmeTemplate& pick_ver_f8_sh(const DenseF8Mmes& g, int T, bool sh_hilo) const {
        const int M = sh_hilo ? (2 * T) : T;
        switch (M) {
            case 1:   return g.t1;
            case 2:   return g.t2;
            case 4:   return g.t4;
            case 6:   return g.t6;
            case 8:   return g.t8;
            case 12:  return g.t12;
            case 16:  return g.t16;
            case 24:  return g.t24;
            case 32:  return g.t32;
            case 48:  return g.t48;
            case 96:  return g.t96;
            case 128: return g.p128;
            case 192: return g.t192;
            case 256: return g.p256;
            case 512: return g.p512;
            default:  return pick_f8_sh_mme(g, T);
        }
    }
    const MmeTemplate& pick_f8_dense_mme_h(const DenseF8Mmes& g, int T, bool hilo) const {
        const int M = hilo ? (2 * T) : T;
        switch (M) {
            case 1:   return g.t1;
            case 2:   return g.t2;
            case 4:   return g.t4;
            case 6:   return g.t6;
            case 8:   return g.t8;
            case 12:  return g.t12;
            case 16:  return g.t16;
            case 24:  return g.t24;
            case 32:  return g.t32;
            case 48:  return g.t48;
            case 96:  return g.t96;
            case 128: return g.p128;
            case 192: return g.t192;
            case 256: return g.p256;
            case 512: return g.p512;
            default:
                throw std::invalid_argument("dsv41: unsupported dense FP8 M=" + std::to_string(M));
        }
    }
    const MmeTemplate& pick_f8_dense_mme(const DenseF8Mmes& g, int T) const {
        return pick_f8_dense_mme_h(g, T, use_hbm_fp8_dense_hilo_);
    }
    const MmeTemplate* pick_bf16_sh2_mme(int T) const {
        if (use_tp4_dense_) {
            if (T <= 1) return &mme_sh2_tp4_t1_;
            if (T <= 2) return &mme_sh2_tp4_t2_;
            if (T <= 4) return &mme_sh2_tp4_t4_;
            if (T == 5 && mme_sh2_tp4_t5_.signal_count > 0) return &mme_sh2_tp4_t5_;
            if (T == 6 && mme_sh2_tp4_t6_.signal_count > 0) return &mme_sh2_tp4_t6_;
            if (T <= 8) return &mme_sh2_tp4_t8_;
            if (T == 12 && mme_sh2_tp4_t12_.signal_count > 0) return &mme_sh2_tp4_t12_;
            if (T <= 16 && mme_sh2_tp4_t16_.signal_count > 0) return &mme_sh2_tp4_t16_;
            if (T == 24 && mme_sh2_tp4_t24_.signal_count > 0) return &mme_sh2_tp4_t24_;
            if (T == 40 && mme_sh2_tp4_t40_.signal_count > 0) return &mme_sh2_tp4_t40_;
            if (T == 48 && mme_sh2_tp4_t48_.signal_count > 0) return &mme_sh2_tp4_t48_;
            if (T == 80 && mme_sh2_tp4_t80_.signal_count > 0) return &mme_sh2_tp4_t80_;
            if (T == 96 && mme_sh2_tp4_t96_.signal_count > 0) return &mme_sh2_tp4_t96_;
            if (T == 128 && mme_p_sh2_tp4_128_.signal_count > 0) return &mme_p_sh2_tp4_128_;
            if (T == 256 && mme_p_sh2_tp4_256_.signal_count > 0) return &mme_p_sh2_tp4_256_;
            return nullptr;
        }
        if (T <= 4) return &mme_sh2_t4_;
        if (T == 6 && mme_sh2_t6_.signal_count > 0) return &mme_sh2_t6_;
        if (T <= 8) return &mme_sh2_t8_;
        if (T == 12 && mme_sh2_t12_.signal_count > 0) return &mme_sh2_t12_;
        if (T <= 16 && mme_sh2_t16_.signal_count > 0) return &mme_sh2_t16_;
        if (T == 24 && mme_sh2_t24_.signal_count > 0) return &mme_sh2_t24_;
        if (T == 48 && mme_sh2_t48_.signal_count > 0) return &mme_sh2_t48_;
        if (T == 96 && mme_sh2_t96_.signal_count > 0) return &mme_sh2_t96_;
        if (T == 128 && mme_p_sh2_128_.signal_count > 0) return &mme_p_sh2_128_;
        if (T == 256 && mme_p_sh2_256_.signal_count > 0) return &mme_p_sh2_256_;
        return nullptr;
    }
    static bool is_exact_sh_mme_t(int T) {
        return T == 1 || T == 2 || T == 4 || T == 6 || T == 8 || T == 12 ||
               T == 16 || T == 24 || T == 48 || T == 96 || T == 128 || T == 256;
    }

    // DSpark plan helpers & ICD-3 CL-5 dual-watermark code_pool hysteresis (84 -> 78 MiB)
    CodePoolHysteresis cp_hyst_{};
    void ensure_code_pool_headroom(uint64_t est_need_bytes, int keep_bi = -1,
                                   const Prefill128Plans* keep_pf = nullptr,
                                   int keep_ctx = -1, bool allow_pf = true,
                                   int keep_k_idx = -1);
    void evict_code_pool_if_needed(uint64_t target_bytes, int keep_bi = -1,
                                   const Prefill128Plans* keep_pf = nullptr,
                                   int keep_ctx = -1, bool allow_pf = true,
                                   int keep_k_idx = -1);
    void evict_idle_dp_plans(int keep_bi);
    void dspark_seed_prefill_context(int kv_slot, int T);
    void dspark_seed_prefill_context_range(int kv_slot, int t_off, int n_toks);
    void prepare_hybrid_plans(int t_budget, bool need_dp);
    void ensure_dspark_dp_l21_seam(DsparkDpBucket& bk, int T_ver);
    void ensure_dspark_dp_stoch_draft(DsparkDpBucket& bk);
    void ensure_t6_mme_idx_plans();
    void ensure_dspark_c1_ctx(int ctx_bucket);
    void prepare_dspark_c1_t12();
    void ensure_dspark_c1_t12_ctx(int ctx_bucket);
    Dsv41VerifyResult dspark_verify_batch_impl(const int32_t* toks_batch, const int32_t* start_positions, int B_local,
                                               const uint8_t* active_mask, const int32_t* verify_lens,
                                               bool single_slot_t12, bool gather_sparse_topk, int slot_base = 0,
                                               const SpecTreeTopology* trees = nullptr,
                                               int k_ver_override = 0,
                                               int start_layer = 0);
    void ensure_c1_wide_mme_idx_plans(int wi, int K, bool need_long = true);
    void emit_verify_layer_pre(DirectPlan& pl, int l, int B_local, bool include_c1_moe, int ctx_bucket, int idx_split = 0,
                               bool pack_fp8_ag = false, bool include_c1_sram_prep = false, int c1_zb_mode = 0,
                               bool skip_pre_norm = false, bool single_slot_t12 = false,
                               bool use_solo_region = false, bool pre_db_patch = false, int k_ver_override = 0,
                               bool fuse_prev_post_moe = false, bool defer_hc_ffn = false);
    void emit_verify_layer_post_attn(DirectPlan& pl, int l, int B_local, bool c1_zb_sram = false,
                                     bool dp_sram_prep = false, bool overlap_sh13 = false,
                                     int dp_zb_mode = 0, uint32_t dp_zb_kcap = 0u, uint32_t dp_zb_mcap = 0u,
                                     bool db_patch = false, bool for_dp = false, bool defer_hc_ffn = false,
                                     bool c1_zb_mme = false, uint64_t c1_zb_qman_addr = 0ull, uint64_t c1_zb_cfg_addr = 0ull,
                                     int k_ver_override = 0, uint64_t c1_zb_lw_addr = 0ull, uint32_t c1_zb_qman_bytes = 32768u,
                                     bool dp_w13_hilo = false);
    void emit_verify_layer_hc_ffn(DirectPlan& pl, int l, int T_loc, bool db_patch = false, bool with_sh13 = false);
    void emit_verify_layer_pre_g1(DirectPlan& pl, int l, int T, bool fuse_prev_post_moe = false,
                                  bool single_slot_t12 = false);
    void emit_mtp_layer_pre_g1(DirectPlan& pl, int m, int T);
    void emit_mtp_layer_post_attn(DirectPlan& pl, int m, int B_local, bool fuse_moe_prep = false,
                                  bool include_c1_moe = true);
    void emit_dp_layer_post_attn(DirectPlan& pl, int l, int B_local);
    void emit_verify_layer_moe_glob(DirectPlan& pl, int l, int T_glob, uint64_t x_in_addr, uint64_t y_out_addr);
    void emit_verify_layer_moe_prep(DirectPlan& pl, int l, int T_glob, uint64_t x_in_addr, uint32_t m_cap,
                                    bool route_only = false, bool fp8_143 = false, bool db_patch = false,
                                    bool w13_hilo = false);
    void emit_moe_gather_plan(DirectPlan& pl, int T_glob, uint32_t m_cap, uint32_t topk, uint32_t e_loc,
                              bool high_sram = false, uint64_t x_addr = 0, uint32_t x_row_stride = 0,
                              bool fp8_143 = false, bool w13_hilo = false);
    void emit_sram_moe_chunks(int T_glob, uint32_t m_cap, uint64_t y_out_addr,
                              DirectDynMmeSet* dyn_set,
                              std::unique_ptr<DirectPlan> w13[4], std::unique_ptr<DirectPlan> w2[4],
                              std::unique_ptr<DirectPlan>& reduce_pl, uint32_t k_chunk = 48u,
                              int w2_hilo_override = -1, bool reduce_accum = false,
                              bool use_wht64 = false);
    void emit_sram_moe_bucket_tails(int T_glob, uint32_t m_cap, uint64_t y_out_addr,
                                    std::unique_ptr<DirectPlan> swiglu[4],
                                    std::unique_ptr<DirectPlan>& reduce_pl, uint32_t k_chunk = 48u,
                                    int w2_hilo_override = -1, bool reduce_accum = false,
                                    bool use_wht64 = false);
    void emit_sram_moe_overflow_plans(int T_glob, uint32_t m_cap, uint64_t y_out_addr,
                                      std::unique_ptr<DirectPlan>& gather_ovf,
                                      std::unique_ptr<DirectPlan>& exp_ovf,
                                      std::unique_ptr<DirectPlan>& red_ovf,
                                      uint64_t x_addr = 0, uint32_t x_row_stride = 0,
                                      int w2_hilo_override = -1, bool use_wht64 = false);
    void emit_verify_layer_shared(DirectPlan& pl, int l, int T_loc, bool skip_sh13 = false);
    void emit_verify_layer_shared_up(DirectPlan& pl, int l, int T_loc);
    void emit_verify_layer_shared_up_gather(DirectPlan& pl, int l, int T_loc, bool direct_to_ymoe = false,
                                            bool skip_sh13 = false, bool db_patch = false,
                                            bool sh_full_to_sout = false, uint64_t sh_dst_override = 0ull);
    void emit_verify_layer_shared_dn(DirectPlan& pl, int l, int T_loc, bool db_patch = false,
                                     uint64_t y_dst_override = 0ull);
    void emit_mtp_layer_pre(DirectPlan& pl, int m, int B_local, bool include_c1_moe);
    void emit_mtp_layer_moe_glob(DirectPlan& pl, int m, int T_glob, uint64_t x_in_addr, uint64_t y_out_addr);
    void emit_mtp_layer_moe_prep(DirectPlan& pl, int m, int T_glob, uint64_t x_in_addr, uint32_t m_cap, bool route_only = false);
    void emit_mtp_layer_shared(DirectPlan& pl, int m, int T_loc, bool skip_sh13 = false, uint64_t y_dst_override = 0ull);
    void emit_mtp_layer_shared_up(DirectPlan& pl, int m, int T_loc);
    uint32_t emit_mtp_layer_shared_up_gather(DirectPlan& pl, int m, int T_loc);
    void emit_mtp_layer_shared_dn(DirectPlan& pl, int m, int T_loc, uint64_t y_dst_override = 0ull);
    bool build_tp4_big_draft_plans(int B_drf, int max_steps,
                                   std::unique_ptr<DirectPlan>& draft_embed,
                                   DpLayerPlans draft_layers[3],
                                   std::unique_ptr<DirectPlan> draft_post_attn[3],
                                   std::unique_ptr<DirectPlan>& draft_moe_gather,
                                   std::shared_ptr<DirectDynMmeSet>& dyn_moe_set,
                                   std::unique_ptr<DirectPlan>& draft_dyn_moe_exec,
                                   std::unique_ptr<DirectPlan>& draft_dyn_moe_exec_pipe,
                                   std::unique_ptr<DirectPlan>& draft_post_moe,
                                   std::unique_ptr<DirectPlan>& draft_head_base,
                                   std::unique_ptr<DirectPlan> draft_markov[5],
                                   std::unique_ptr<DirectPlan> draft_markov_reduce[5],
                                   bool& draft_use_dyn_moe,
                                   uint32_t& draft_sh13_credits,
                                   std::unique_ptr<DirectPlan>* draft_moe_gather_ovf = nullptr,
                                   std::unique_ptr<DirectPlan>* draft_moe_ovf_exp = nullptr,
                                   std::unique_ptr<DirectPlan>* draft_moe_ovf_red = nullptr);
    bool prepare_dspark_draft_b32();
    void emit_commit_plan(DirectPlan& pl, int B_local, bool single_slot_c1, int k_ver_override = 0);

    // Phase 5: AngelSlim DFly2-B6 plan & execution helpers (implemented in src/dsv41_dfly2.cpp)
    void prepare_dfly2_c1();
    void ensure_dfly2_c1_ctx(int ctx_bucket);
    void prepare_dfly2_dp(int B_local);
    void ensure_dfly2_dp_ctx(int B_local, int ctx_bucket);
    void emit_dfly_embed(DirectPlan& pl, int B_local);
    void emit_dfly_layer_pre(DirectPlan& pl, int m, int B_local, bool include_c1_moe, int ctx_bucket);
    void emit_dfly_layer_moe_glob(DirectPlan& pl, int m, int T_glob, uint64_t x_in_addr, uint64_t y_out_addr);
    void emit_dfly_layer_moe_prep(DirectPlan& pl, int m, int T_glob, uint64_t x_in_addr, uint32_t m_cap, bool route_only = false);
    void emit_dfly_layer_shared(DirectPlan& pl, int m, int T_loc, bool skip_sh13 = false);
    void emit_dfly_layer_shared_up(DirectPlan& pl, int m, int T_loc);
    void emit_dfly_layer_shared_dn(DirectPlan& pl, int m, int T_loc);
    void emit_dfly_hc_prep(DirectPlan& pl, int B_local, int ctx_bucket);
    void emit_dfly_hc_step(DirectPlan& pl, int B_local, int ctx_bucket, int slot_k);
    Dsv41DraftResult dfly2_draft_c1(int32_t anchor_tok, int next_pos);
    Dsv41DraftResult dfly2_draft_batch(const int32_t* anchor_toks, const int32_t* next_positions, int B_local);
    void profile_dfly2_breakdown();

    // Run one forward pass (prefill chunk or debug-stepped decode) with full sublayer dump support.
    void run_tp8_wht_moe_dynamic(int l, int T_in, uint64_t x_in_addr, uint64_t y_out_addr,
                                 bool f32_moe_out, bool do_tp4_sh, int T_sh = 0, uint64_t sh_dst = 0ull);
    Dsv41StepResult run_forward_dynamic(int kv_slot,
                                        const std::vector<int32_t>& token_ids,
                                        int start_pos,
                                        bool is_prefill,
                                        bool dp_mode,
                                        bool copy_logits,
                                        Dsv41StepDebug* dbg,
                                        bool compute_logits = true,
                                        bool seed_dspark = true,
                                        const int32_t* score_targets = nullptr,
                                        int score_n = 0,
                                        std::vector<PromptTokenLogprob>* out_prompt_logprobs = nullptr,
                                        int max_layers = 40,
                                        int replay_min_pos = 0,
                                        int valid_len_override = -1);

    void compute_chunk_prompt_logprobs(int T, const int32_t* targets, int score_n,
                                       std::vector<PromptTokenLogprob>& out);
    void resolve_bounded_lmhead_fallbacks(int n_rows, std::vector<int32_t>& target_tokens);

    void dump_bf16_last(const std::string& key, uint64_t addr, int T, int elems_per_tok, Dsv41StepDebug& dbg);
    void dump_f32_last(const std::string& key, uint64_t addr, int T, int elems_per_tok, Dsv41StepDebug& dbg);
    void dump_i32_last(const std::string& key, uint64_t addr, int T, int elems_per_tok, Dsv41StepDebug& dbg);

    // Native RDMA comm-buffer registration (sc_/kv_ arenas; no-op on HCL, lockstep collective on Native, 0 B HBM).
    void register_comm_buffers();
    bool all_ranks_agree_and(bool local_val) const;
    int dummy_sink_slot_ = -1;
    uint64_t ephemeral_union_base_ = 0;
    uint64_t ephemeral_union_len_ = 0;
    bool pf_tbo_enabled_ = false;
    std::unique_ptr<DeviceBuffer> tbo_arena_;
    TboMbBoundaryBufs sc_mb1_{};
    uint64_t ag_send_f8_[2] = {0, 0};
    uint64_t ag_send_f8_bytes_ = 0;
    std::unique_ptr<HostBuffer> h_engram_l1_mb1_;
    std::unique_ptr<HostBuffer> h_engram_l14_mb1_;
    mutable std::atomic<bool> in_llm_step_{false};
};

struct ScopedDummySinkSlot {
    Dsv41Engine& eng;
    int prev = -1;
    ScopedDummySinkSlot(Dsv41Engine& e, int slot) noexcept
        : eng(e), prev(e.dummy_sink_slot()) {
        eng.set_dummy_sink_slot(slot);
    }
    ~ScopedDummySinkSlot() noexcept { eng.set_dummy_sink_slot(prev); }
    ScopedDummySinkSlot(const ScopedDummySinkSlot&) = delete;
    ScopedDummySinkSlot& operator=(const ScopedDummySinkSlot&) = delete;
};

struct ScopedVlSpans {
    Dsv41Engine& eng;
    const std::vector<VlSpan>* prev = nullptr;
    ScopedVlSpans(Dsv41Engine& e, const std::vector<VlSpan>* spans) noexcept
        : eng(e), prev(e.active_vl_spans()) {
        eng.set_active_vl_spans(spans);
    }
    ~ScopedVlSpans() noexcept { eng.set_active_vl_spans(prev); }
    ScopedVlSpans(const ScopedVlSpans&) = delete;
    ScopedVlSpans& operator=(const ScopedVlSpans&) = delete;
};

}  // namespace g2m
