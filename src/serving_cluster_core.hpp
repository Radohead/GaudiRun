// SPDX-License-Identifier: Apache-2.0
// Layer-2 model-agnostic multi-rank cluster continuous-batching scheduler core (Route 2A).
// Talks exclusively to ModelBackend's 4 cluster primitives + StepFrameControl/StepFrameDataArena.
// ZERO model-specific includes or symbols (verified by check_layer_isolation.py).
#pragma once

#include "g2m/circuit_breaker.hpp"
#include "g2m/dp_length_aware.hpp"
#include "g2m/flight_recorder.hpp"
#include "g2m/model_backend.hpp"
#include "g2m/prefix_radix_cache.hpp"
#include "g2m/prompt_lookup.hpp"
#include "g2m/serving_async_snapshot.hpp"
#include "g2m/serving_control_laws.hpp"
#include "g2m/serving_control_plane.hpp"
#include "g2m/serving_engine.hpp"
#include "g2m/serving_prefill_scheduler.hpp"
#include "g2m/step_frame.hpp"
#include "g2m/telemetry.hpp"
#include "g2m/unified_scheduler_policy.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace g2m {

inline constexpr int kClusterMaxRanks = kFrontendMaxRanks;
inline constexpr int kClusterMaxSlotsPerRank = kFrontendMaxSlotsPerRank;
inline constexpr uint32_t kClusterMaxRpcTokens = kStepFrameMaxRpcTokens;
inline constexpr uint32_t kClusterMaxPromptLpTokens = kStepFrameMaxPromptLpTokens;
inline constexpr uint32_t kClusterMaxDpPfTokens = kStepFrameMaxDpPfTokens;
inline constexpr int kClusterMaxRpcVlSpans = kStepFrameMaxRpcVlSpans;
inline constexpr size_t kClusterMaxGuidedSpecBytes = kStepFrameMaxGuidedSpecBytes;

struct ClusterRequestState : public FrontendRequest {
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
    // Committed KV token history (for post-decode Radix write-back; omits anchor-less last_tok).
    std::vector<int32_t> gen_committed;
    // Single-source emitted token history (includes first token & last_tok; used by OOM recompute
    // so neither dropped nor duplicated tokens can occur across Option-A preemption).
    std::vector<int32_t> emitted_tokens;
    // Immutable original prompt length recorded before any Option-A OOM recompute appends
    // emitted_tokens (used for both Guided FSM replay and non-guided slot_hist penalty replay).
    size_t guided_orig_prompt_len = 0;
    PromptLookupDrafter lookup;
    PromptLookupAdaptiveGate pl_gate{};
    bool super_prompt_enqueued = false;
    SpecTreeAdaptiveController tree_ctl{};
    DynKSlotTracker dyn_k_slot{};
    bool in_thinking = false;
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
    int oom_preempt_count = 0;
    size_t oom_emitted_watermark = 0;
};

struct ClusterPendingDelivery {
    std::shared_ptr<ClusterRequestState> req;
    int32_t toks[12]{};
    float lps[12]{};
    int n = 0;
    bool done = false;
    const char* reason = nullptr;
};

struct ClusterSavePoint {
    int len = 0;
    bool full_40l = false;
};

struct ClusterActivePrefill {
    int r = 0, s = 0;
    std::shared_ptr<ClusterRequestState> req;
    int initial_off = 0;
    int off = 0;
    int total = 0;
    int replay_min_pos = 0;
    bool need_reset = true;
    bool use_dummy = true;
    bool hist_seeded = false;
    int bypasses_since_slice = 0;
    bool rpc_tokens_dirty = false;
    std::chrono::steady_clock::time_point started_at = std::chrono::steady_clock::now();
    std::vector<ClusterSavePoint> save_points;
    std::vector<int> interior_pos;
    std::vector<InteriorSwaCapture> pending_interior_caps;
};

struct ClusterPlaced {
    int r = 0, s = 0;
    std::shared_ptr<ClusterRequestState> req;
    bool resumed_from_park = false;
    bool resume_from_copy = false;
    int resume_start_off = 0;
    int resume_replay_min_pos = 0;
    int resume_last_saved_pfx_len = 0;
    ParkedSlotMeta saved_park_meta{};
};

// Unified Layer-2 runtime state owned by ServingEngine when backend.supports_cluster_frames() == true.
class ClusterServingRuntime {
public:
    ClusterServingRuntime(ModelBackend& backend,
                          const Tokenizer& tok,
                          const ChatCodec& codec,
                          const GuidedVocabIndex* guided_vocab,
                          const ServingEngineConfig& eng_cfg,
                          FrontendCounters& shared_counters,
                          FlightRecorder& shared_fr);
    ~ClusterServingRuntime();

    ClusterServingRuntime(const ClusterServingRuntime&) = delete;
    ClusterServingRuntime& operator=(const ClusterServingRuntime&) = delete;

    std::shared_ptr<FrontendRequest> create_request() const;
    bool submit_request(std::shared_ptr<FrontendRequest> req, std::string& err_msg, int& http_status);
    bool has_active_work() const noexcept;
    bool is_draining() const noexcept { return draining.load(std::memory_order_acquire); }
    ModelsMetadata models_metadata() const;
    void populate_health(ojson& j) const;
    void append_prometheus_metrics(std::string& out) const;
    void wake_scheduler();
    void begin_drain();
    void shutdown();

    bool is_stop_tok(int32_t nt) const noexcept {
        return (eos_id >= 0 && nt == eos_id) || (eot_id >= 0 && nt == eot_id);
    }

    StepFrameControl& begin_frame(StepFrameKind kind, bool is_tree = false) noexcept;
    StepFrameResult submit_frame_capture();
    void submit_frame();
    void flush_deliveries(std::vector<ClusterPendingDelivery>& batch);

    // Core references & immutable capabilities
    ModelBackend& backend;
    const ClusterCapabilities& ccaps;
    StepFrameDataArena* arena = nullptr;
    const Tokenizer& tok;
    const ChatCodec& codec;
    const GuidedVocabIndex* guided_vocab = nullptr;
    ServingEngineConfig eng_cfg;
    const ClusterServingConfig& ccfg;
    FrontendCounters& fe_counters;
    FlightRecorder& flight_recorder;

    int world_size = 1;
    std::string serving_profile;
    std::string topo_mode;
    bool throughput_profile = false;
    int slots_per_rank = kFrontendDefaultSlotsPerRank;
    int dummy_slot = kFrontendDefaultSlotsPerRank;
    int gen_seq_cap = 32768;
    int seq_guard_cfg = 8;
    bool use_spec = true;
    DynKMode smart_dyn_k_mode = DynKMode::Auto;
    int32_t eos_id = -1;
    int32_t eot_id = -1;
    int32_t think_end_id = -1;
    int32_t bos_id = 0;
    bool tp4 = false;
    int tp_sz = 1;
    int sched_world = 1;
    bool single_dp = false;
    int max_conc = 8;
    int64_t pfx_budget_mb = 0;
    int chunk_slice_toks = 0;
    int chunk_active_slice_toks = 0;
    bool slice_env_explicit = false;
    bool hybrid_batch_enabled = false;
    int prefill_share_pct = 50;
    int eff_coalesce_ms = 2;
    bool allow_dp_prefill = false;
    bool http_batch_prefill = false;
    bool mtp_varlen = false;
    bool prompt_lookup_enabled = false;
    bool c1_t12_enabled = false;
    int c1_t12_max_pos = 0;
    bool leviathan_draft = false;
    bool adaptive_spec = false;
    int replay_tail = 256;

    PrefixShmPool* pfx_pool = nullptr;
    PrefixDiskStore* pfx_disk = nullptr;
    PrefixRadixDir* radix_dir = nullptr;
    std::shared_ptr<VisionSidecarClient> vision_client;

    // Compact immutable control header (< 4 KiB) built by scheduler thread before dispatch
    StepFrameControl cur_ctrl{};

    // Queues & shutdown controls
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<std::shared_ptr<ClusterRequestState>> pending_q;
    std::atomic<bool> draining{false};
    std::atomic<bool> stop_sched{false};
    std::atomic<bool> shutdown_done{false};

    std::mutex deliv_mu;
    std::condition_variable deliv_cv;
    std::vector<ClusterPendingDelivery> deliv_q;
    bool stop_deliv = false;

    // Gauges & counters
    std::atomic<int>& active_gauge;
    std::atomic<int>& pending_gauge;
    std::atomic<uint64_t>& req_counter;
    std::atomic<int> prefilling_requests_gauge{0};
    std::atomic<int> active_prefill_tokens_done_gauge{0};
    std::atomic<int> active_prefill_tokens_total_gauge{0};
    std::atomic<int64_t> active_kv_tokens_gauge{0};
    std::atomic<uint64_t> recent_gen_tps_bits{0};
    std::atomic<int64_t> last_decode_ns{0};
    std::atomic<int> low_accept_gauge{0};
    std::atomic<int> spec_paused_gauge{0};
    std::atomic<uint64_t> total_prompt_tokens{0};
    std::atomic<uint64_t> total_gen_tokens{0};
    std::atomic<uint64_t> total_decode_steps{0};
    std::atomic<uint64_t> total_decode_wall_us{0};
    std::atomic<int> cl1_cur_bucket_gauge{1};
    std::atomic<uint64_t> cl1_scale_ups_total{0};
    std::atomic<uint64_t> cl1_scale_downs_total{0};
    std::atomic<uint64_t> cl1_fb128_steps_total{0};
    std::atomic<uint64_t> cl1_fb128_f2_steps_total{0};
    std::atomic<uint64_t> cl1_fb96_steps_total{0};
    std::atomic<uint64_t> cl1_b16_steps_total{0};
    std::atomic<uint64_t> total_spec_tokens{0};
    std::atomic<uint64_t> total_spec_slot_steps{0};
    std::atomic<uint64_t> spec_acc_hist[6]{};

    SmartDynKController smart_dyn_k;
    std::atomic<int> smart_dyn_k_cur_gauge{6};
    std::atomic<uint64_t> smart_dyn_k_k1_steps{0};
    std::atomic<uint64_t> smart_dyn_k_k2_steps{0};
    std::atomic<uint64_t> smart_dyn_k_k3_steps{0};
    std::atomic<uint64_t> smart_dyn_k_k4_steps{0};
    std::atomic<uint64_t> smart_dyn_k_k6_steps{0};
    std::atomic<uint64_t> smart_dyn_k_tree6_steps{0};
    std::atomic<uint64_t> smart_dyn_k_transitions{0};
    std::atomic<uint64_t> smart_dyn_k_k1_probes{0};
    std::atomic<uint64_t> smart_dyn_k_k_sum{0};
    std::atomic<uint64_t> smart_dyn_k_steps_total{0};

    std::atomic<uint64_t> prompt_lookup_hits{0};
    std::atomic<uint64_t> prompt_lookup_t12_hits{0};
    std::atomic<uint64_t> prompt_lookup_shared_hits{0};
    std::atomic<uint64_t> prompt_lookup_super_hits{0};
    std::atomic<uint64_t> prompt_lookup_tree_hits{0};
    std::atomic<uint64_t> prompt_lookup_n8_hits{0};
    std::atomic<uint64_t> prompt_lookup_n12_hits{0};
    std::atomic<uint64_t> prompt_lookup_tokens_accepted{0};
    std::atomic<uint64_t> prompt_lookup_super_tokens_accepted{0};
    std::atomic<uint64_t> c1_tree_steps{0};
    std::atomic<uint64_t> c1_tree_branch_b_wins{0};
    std::atomic<uint64_t> c1_tree_n6_steps{0};
    std::atomic<uint64_t> c1_tree_n8_steps{0};
    std::atomic<uint64_t> c1_tree_n12_steps{0};
    std::atomic<uint64_t> total_mtp_verify_tokens{0};
    std::atomic<uint64_t> total_mtp_verify_slots{0};
    std::atomic<uint64_t> cb_trips_total{0};
    std::atomic<uint64_t> cb_nudges_total{0};
    CircuitBreakerConfig cb_cfg{};

    std::atomic<int> pfx_entries_gauge{0};
    std::atomic<uint64_t> pfx_blocks_gauge{0};
    std::atomic<uint64_t> pfx_block_bytes_gauge{0};
    std::atomic<uint64_t> pfx_ckpt_bytes_gauge{0};
    std::atomic<uint64_t> pfx_used_bytes_gauge{0};
    std::atomic<uint64_t> pfx_hits_gauge{0};
    std::atomic<uint64_t> pfx_misses_gauge{0};
    std::atomic<uint64_t> pfx_saved_toks_gauge{0};
    std::atomic<uint64_t> pfx_prompt_toks_gauge{0};
    std::atomic<uint64_t> pfx_post_decode_saves_gauge{0};
    std::atomic<uint64_t> pfx_interior_saves_gauge{0};
    std::atomic<uint64_t> pfx_think_saves_gauge{0};
    std::atomic<uint64_t> pfx_think_deferred_total{0};
    std::atomic<uint64_t> pfx_async_commits_total{0};
    std::atomic<uint64_t> pfx_async_aborts_total{0};
    std::atomic<uint64_t> pfx_async_backpressure_drops{0};
    std::atomic<uint64_t> pfx_cancel_saves_gauge{0};
    std::atomic<uint64_t> pfx_evictions_gauge{0};
    std::atomic<uint64_t> pfx_disk_hits_gauge{0};
    std::atomic<uint64_t> pfx_peer_mounted_gauge{0};
    std::atomic<uint64_t> pfx_peer_hits_gauge{0};
    std::atomic<uint64_t> pfx_peer_misses_gauge{0};
    std::atomic<uint64_t> pfx_peer_csum_rej_gauge{0};
    std::atomic<uint64_t> pfx_peer_gen_conf_gauge{0};
    std::atomic<uint64_t> pfx_peer_bytes_gauge{0};
    std::atomic<uint64_t> pfx_peer_last_copy_us_gauge{0};
    std::atomic<uint64_t> pfx_peer_dead_recl_gauge{0};
    std::atomic<uint64_t> pfx_peer_last_recl_us_gauge{0};
    std::atomic<uint64_t> pfx_last_restore_us_gauge{0};
    std::atomic<uint64_t> pfx_total_restore_us_gauge{0};
    std::atomic<uint64_t> pfx_restore_count_gauge{0};
    std::atomic<uint64_t> pfx_active_leases_gauge{0};
    std::atomic<uint64_t> pfx_leased_blocks_gauge{0};
    std::atomic<uint64_t> pfx_active_pins_gauge{0};
    std::atomic<uint64_t> pfx_skipped_waiting_unpins_gauge{0};
    std::atomic<uint64_t> admit_4b_page_defers{0};
    std::atomic<uint64_t> admit_4b_host_defers{0};
    std::atomic<uint64_t> admit_4b_cl2_defers{0};
    std::atomic<uint64_t> park_parked_slots_gauge{0};
    std::atomic<uint64_t> park_pending_slots_gauge{0};
    std::atomic<uint64_t> park_resumes_total{0};
    std::atomic<uint64_t> park_evictions_total{0};
    std::atomic<uint64_t> park_compacts_total{0};
    std::atomic<uint64_t> srpt_hol_bypasses_total{0};
    std::atomic<uint64_t> srpt_overdue_promotions_total{0};

    AdmissionGuard admission_guard{};
    DpAllAnyVoteState dp_vote_state{};
    HybridBudgetController hybrid_budget_ctl{};
    PdCoexistenceController pd_coex_ctl{};
    YocoTailCoalescer yoco_coalescer{};
    uint64_t dp_park_migrate_cd_until[kClusterMaxRanks]{};
    std::atomic<int> adaptive_prefill_share_gauge{50};
    std::atomic<uint8_t> kv_wm_blocked_gauge{0};
    std::atomic<uint64_t> dp_hetero_waves_total{0};
    std::atomic<uint64_t> dp_park_migrations_total{0};
    std::atomic<uint64_t> idle_audit_checks_total{0};
    std::atomic<uint64_t> idle_audit_violations_total{0};
    std::atomic<int> idle_audit_lookahead_slack_gauge{0};
    std::atomic<uint64_t> dp_is_prefill_over48_total{0};
    std::atomic<uint64_t> hybrid_steps_total{0};
    std::atomic<int> hybrid_mode_gauge{0};
    std::atomic<int> pd_coex_state_gauge{0};
    std::atomic<int> tdm_adaptive_slice_gauge{0};
    std::atomic<uint64_t> hyb_parallel_ranks_sum{0};
    std::atomic<uint64_t> hyb_parallel_steps{0};
    std::atomic<uint64_t> hyb_yoco_coalesce_holds{0};

    DpSkewCounters dp_skew{};
    std::atomic<uint64_t> oom_preemptions_total{0};
    std::atomic<uint64_t> oom_lone_length_terminations_total{0};
    std::atomic<uint64_t> prefix_war_deferred_recycles_total{0};
    std::atomic<uint64_t> step_frame_seq{0};

    mutable std::mutex stats_mu;
    KvBudgetInfo kv_budget_snap{};
    SharedIdxStats shared_idx_snap{};
    ClusterTelemetrySnapshot last_telem_snap{};
    PcieBackpressureController pcie_bp{};
    uint64_t prev_bp_hits = 0;
    uint64_t prev_bp_misses = 0;
    uint64_t prev_bp_pdma_us = 0;

    RollingItlTracker itl_tracker{4096};
    RoceHealthMonitor roce_monitor;

private:
    void submit_frame_impl(StepFrameResult* out_res);

    std::thread delivery_thread_;
    std::thread sched_thread_;
};

// Layer-2 multi-rank cluster continuous-batching scheduler.
struct ClusterScheduler {
    explicit ClusterScheduler(ClusterServingRuntime& rt_in);
    ~ClusterScheduler() = default;

    ClusterScheduler(const ClusterScheduler&) = delete;
    ClusterScheduler& operator=(const ClusterScheduler&) = delete;

    ClusterServingRuntime& ctx;
    ModelBackend& backend;
    const ClusterCapabilities& ccaps;
    StepFrameDataArena* arena = nullptr;
    int world_size = 1;
    bool throughput_profile = false;
    int slots_per_rank = kFrontendDefaultSlotsPerRank;
    int dummy_slot = kFrontendDefaultSlotsPerRank;
    int gen_seq_cap = 32768;
    int seq_guard_cfg = 8;
    PrefixShmPool* pfx_pool = nullptr;
    PrefixDiskStore* pfx_disk = nullptr;
    PrefixRadixDir* radix_dir = nullptr;
    std::string pfx_shm_name;

    bool use_spec = true;
    DynKMode smart_dyn_k_mode = DynKMode::Auto;
    int32_t think_end_id = -1;
    int32_t bos_id = 0;
    bool tp4 = false;
    int tp_sz = 1;
    int sched_world = 1;
    bool single_dp = false;
    int max_conc = 8;
    int chunk_slice_toks = 0;
    int chunk_active_slice_toks = 0;
    int prefill_share_pct = 50;
    int eff_coalesce_ms = 2;
    bool allow_dp_prefill = false;
    bool http_batch_prefill = false;
    bool mtp_varlen = false;
    bool prompt_lookup_enabled = false;
    bool c1_t12_enabled = false;
    int c1_t12_max_pos = 0;
    bool leviathan_draft = false;
    bool adaptive_spec = false;
    int replay_tail = 256;

    static constexpr int kChunkDecodeBurst = 2;
    static constexpr int kChunkDecodeMaxBurst = 64;
    static constexpr bool kPfxPriority = true;
    static constexpr size_t kDpPfMaxLen = 2048u;
    static constexpr int kLookupC1MinMatch = 5;
    static constexpr int kLookupC1GreedyMinMatch = 4;
    static constexpr int kLookupDpMinMatch = 6;
    static constexpr int kLookupT12MinMatch = 6;
    static constexpr int kLookupT12MinAvail = 8;
    static constexpr double kAdaptiveSpecThresh = 1.35;
    static constexpr int kAdaptiveProbeSteps = 16;
    static constexpr int kTtftDirectMax = 4352;
    static constexpr bool kDeferPfxSave = true;

    PrefixSnapshotPolicy snap_policy{};
    bool pfx_post_decode_en = true;
    bool pfx_enabled = false;
    PrefillSrptConfig srpt_cfg{};
    int batch_pf_max_len = 48;
    StepPlanRouter::TopologyKind router_topo = StepPlanRouter::TopologyKind::SingleDp4c;
    DpAllAnyVoteConfig dp_vote_cfg{};
    int max_dp_bucket = 16;
    int64_t hbm_kv_watermark = 0;
    bool lazy_park_enabled = false;

    // Mutable cluster & scheduler state
    std::shared_ptr<ClusterRequestState> slots[kClusterMaxRanks][kClusterMaxSlotsPerRank];
    bool reserved_mask[kClusterMaxRanks][kClusterMaxSlotsPerRank] = {};
    // Monotonic per-slot occupant generation counter preventing PrefixWarQueue deferred-recycle ABA.
    uint64_t slot_generation[kClusterMaxRanks][kClusterMaxSlotsPerRank] = {};
    uint64_t next_slot_gen = 1;
    int rank_load[kClusterMaxRanks] = {};
    int64_t rank_kv_tokens[kClusterMaxRanks] = {};
    int active_count = 0;
    BucketHysteresis bucket_hyst{};

    SuperPromptLookupPool super_lookup_pool;
    PrefixPeerManager peer_mgr;
    AsyncPrefixSnapshotWorker async_snap_worker;
    std::unordered_map<uint64_t, std::weak_ptr<ClusterRequestState>> async_pin_targets;
    std::unordered_map<uint64_t, uint64_t> async_offload_tickets;

    std::array<std::unique_ptr<ClusterActivePrefill>, kClusterMaxRanks> active_prefills{};
    std::array<int, kClusterMaxRanks> ap_hybrid_defer_streak{};
    LazyParkTable lazy_parks[kClusterMaxRanks]{};

    double last_prefill_slice_ms = 0.0;
    double last_decode_step_ms = 0.0;
    int cur_min_decode_yield_rounds = 4;
    int last_macro_slice_toks = 4096;
    bool yield_after_long_prefix_load = false;
    bool idle_audited = false;
    uint64_t last_malloc_trim_ns = 0ull;
    int dp_rr_cursor = 0;
    DpPickConfig dp_pick_cfg{};
    mutable DpPickStats dp_pick_stats{};
    uint64_t promote_xfer_seq = 0;

    AdmissionWatermark watermark{};
    OomPreemptionPolicy oom_preempt{};
    PrefixWarQueue war_queue{};
    struct ThinkScanCursor {
        uint64_t req_id = 0;
        size_t scanned = 0;
    };
    ThinkScanCursor think_scan_[kClusterMaxRanks][kClusterMaxSlotsPerRank] = {};
    uint64_t step_seq = 0;

    bool dp_vote_active = false;
    bool dp_vote_r1_pass = true;
    bool dp_vote_any_scheduled = false;
    bool any_admitted = false;
    int bypass_admitted_count = 0;
    int cur_share_pct = 50;
    bool cur_kv_wm_blocked = false;
    int cur_slice_hint = 0;
    std::vector<ClusterPendingDelivery> round_deliveries;

    struct UnifiedAdmitInput {
        int target_r = 0;
        int delta_pages = 0;
        uint64_t delta_host_bytes = 0;
        uint64_t active_est_priv = 0;
        uint64_t batch_est_priv = 0;
        int prompt_len = 0;
        double waited_sec = 0.0;
        bool is_first_when_idle = false;
        bool is_overdue = false;
        int protect_slot = -1;
    };

    bool is_stop_tok(int32_t nt) const noexcept { return ctx.is_stop_tok(nt); }
    StepFrameControl& begin_frame(StepFrameKind kind, bool is_tree = false) noexcept {
        return ctx.begin_frame(kind, is_tree);
    }
    void submit_frame() { ctx.submit_frame(); }
    StepFrameResult submit_frame_capture() { return ctx.submit_frame_capture(); }
    void flush_deliveries(std::vector<ClusterPendingDelivery>& batch) { ctx.flush_deliveries(batch); }
    uint64_t bump_slot_generation(int r, int s) noexcept {
        if (r < 0 || r >= kClusterMaxRanks || s < 0 || s >= kClusterMaxSlotsPerRank) return 0;
        const uint64_t g = ++next_slot_gen;
        slot_generation[r][s] = g;
        war_queue.invalidate_stale_recycles(r, s, g);
        return g;
    }
    static uint64_t mono_now_ns() noexcept {
        return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch())
                            .count());
    }
    static int32_t guided_replay_start_for(const std::shared_ptr<ClusterRequestState>& req) noexcept {
        if (!req) return 0;
        const size_t orig = (req->guided_orig_prompt_len > 0)
                                ? req->guided_orig_prompt_len
                                : (req->orig_prompt_tokens > 0 ? size_t(req->orig_prompt_tokens) : 0u);
        if (orig == 0 || req->prompt_ids.size() <= orig) return 0;
        return int32_t(orig);
    }

    int count_active_prefills() const noexcept;
    bool any_active_prefill() const noexcept;
    bool any_dummy_active_prefill() const noexcept;
    ClusterActivePrefill* first_active_prefill() const noexcept;
    void sync_prefill_gauges();
    void maybe_reset_cl1_idle();
    void sync_kv_tokens_gauge();
    void record_decode_tps(uint64_t d_toks, double dt_s);
    void enqueue_super_lookup_prompt(const std::shared_ptr<ClusterRequestState>& req);
    void sync_peer_gauges();
    void sync_radix_gauges();
    void set_rpc_vl_spans(const std::vector<RpcVlSpan>& spans, int dp_rank = -1);
    void set_rpc_vl_meta(const std::vector<VlPrefixSpan>* spans, int dp_rank = -1);
    bool prepare_req_vl_for_launch(const std::shared_ptr<ClusterRequestState>& req,
                                   int32_t eff_hit_pos, int32_t replay_min_pos,
                                   bool defer_release_raw = false,
                                   bool* out_salt_mismatch = nullptr);
    void abort_placed_prefill(ClusterPlaced& pl);
    void charge_pf_stolen(uint64_t us, const ClusterRequestState* exclude_req = nullptr);
    void fill_guided_rpc_single(const std::shared_ptr<ClusterRequestState>& r_ptr, PrefillSlicePayload& pf);
    void fill_guided_rpc_dp(const std::shared_ptr<ClusterRequestState>& r_ptr, int dp_rank,
                            PrefillDpWavePayload& pf);
    KvBudgetInfo live_kv_budget() const;

    // Module: serving_cluster_loop.cpp
    void run_loop();
    void run_hybrid_parallel_admit();

    // Module: serving_cluster_delivery.cpp
    bool deliver_first_token(int r, int s, int32_t next_tok, float next_lp, bool defer_free = false);
    void queue_delivery(const std::shared_ptr<ClusterRequestState>& req, const int32_t* toks,
                        const float* lps, int n, bool done, const char* reason);
    bool deliver_first_token_async(int r, int s, int32_t next_tok, float next_lp, bool defer_free = false);
    void deliver_burst(int r, int s, const int32_t* toks, const float* lps, int n_emit, bool spec_step);
    void abort_pending_on_shutdown();

    // Module: serving_cluster_prefix.cpp
    void dispatch_local_evicts(const std::vector<PrefixRadixDir::EvictedSlot>& evs);
    int probe_hit_len(const std::vector<int32_t>& prompt,
                      const std::vector<VlPrefixSpan>* vl_spans = nullptr) const;
    bool maybe_save_prefix(int slot, int owner_rank, const int32_t* prompt, int P, int rmin,
                           bool full_40l, bool is_post_decode,
                           uint64_t* out_hash_h1 = nullptr, uint64_t* out_hash_h2 = nullptr,
                           uint64_t* out_ckpt_id = nullptr,
                           const std::vector<VlPrefixSpan>* vl_spans = nullptr,
                           bool allow_async = false, bool is_think_save = false,
                           const std::shared_ptr<ClusterRequestState>& async_req = nullptr);
    void update_req_radix_pin(const std::shared_ptr<ClusterRequestState>& req, uint64_t ckpt_id, bool running);
    void release_idle_radix_pins_for_waiting(bool force_unpin = false);
    void drain_async_snapshots(bool shutdown_mode);
    std::vector<ClusterSavePoint> build_save_points(const std::vector<int32_t>& prompt, int total,
                                                    int start_off,
                                                    std::vector<int>* out_interior = nullptr) const;
    void run_mid_decode_snapshots();

    // Module: serving_cluster_park.cpp
    int rank_admit_free_now(int r) const noexcept;
    bool peers_have_dummy_pages(int owner_r, int need_pages, bool require_admit) const noexcept;
    uint64_t rank_host_priv_now(int r) const noexcept;
    void sync_park_gauges();
    int pinned_prefill_slot_for(int r) const noexcept;
    void release_parked_slot_hard(int r, int s, bool count_eviction);
    void displace_parked_to_free(int r, int src, int dst, uint64_t now_ns);
    void run_lazy_park_compaction(uint64_t now_ns, int pinned_r = -1, int pinned_s = -1,
                                  bool force_promote_pending = false,
                                  int* out_displaced_r = nullptr,
                                  int* out_displaced_src = nullptr,
                                  int* out_displaced_dst = nullptr);
    void tick_lazy_park(uint64_t now_ns);
    int reclaim_parked_for(int r, int need_slots, int need_pages, uint64_t need_host_bytes,
                           int need_stage_frames, uint64_t now_ns, int protect_slot = -1,
                           bool stage_need_includes_pages = true);
    void free_slot(int r, int s, bool allow_post_decode, bool force_hard_release = false,
                   bool release_vl = true);
    bool find_best_free(int& out_r, int& out_s, int64_t incoming_toks,
                        int need_pages = 0, int64_t waited_ms = 0);
    int64_t rank_longest_ctx_toks(int r) const noexcept;
    int pick_dp_rank_policy(int64_t inc_toks_in, int req_pages_in, uint64_t req_host_in,
                            uint64_t priv_budget_in, int64_t waited_ms,
                            const uint64_t* batch_est_priv_r, const uint64_t* active_est_priv_r);
    bool wait_idle_and_audit();
    void tick_park_and_migrate();

    // Module: serving_cluster_admit.cpp
    AdmissionGuard::AdmissionVerdict evaluate_unified_admission(const UnifiedAdmitInput& in,
                                                                KvBudgetInfo& live_b,
                                                                bool* out_aged_pages = nullptr,
                                                                bool* out_aged_host = nullptr);
    void run_dp_vote_round1();
    std::vector<ClusterPlaced> run_srpt_admit_and_place();

    // Module: serving_cluster_pf_wave.cpp
    void run_section2_and_dp_waves(std::vector<ClusterPlaced>& placed);

    // Module: serving_cluster_pf_launch.cpp
    bool launch_single_placed(std::vector<ClusterPlaced>& placed,
                              std::vector<uint8_t>& done_pf,
                              size_t i);
    void commit_dp_vote_round2();

    // Module: serving_cluster_hol_bypass.cpp
    void run_hol_bypass();

    // Module: serving_cluster_ap.cpp
    void cancel_active_prefill(int r_ap);
    void finalize_active_prefill(int r_ap, int32_t first_tok, float first_lp);
    bool is_ap_hybrid_eligible(int r_ap) const noexcept;
    bool any_ap_hybrid_eligible() const noexcept;
    void run_active_prefill_step(bool& out_coex_allow_hybrid,
                                 std::array<bool, kClusterMaxRanks>& out_ap_deferred_to_hybrid);

    // Module: serving_cluster_oom_c1.cpp
    void run_adaptive_share_update();
    void run_elastic_kv_grow_with_oom_preempt();
    void run_c1_decode_step(int B);

    // Module: serving_cluster_dp_step.cpp
    void run_decode_step(bool coex_allow_hybrid,
                         const std::array<bool, kClusterMaxRanks>& ap_deferred_to_hybrid);
    void run_dp_decode_step(int B, int max_slot_p1, bool run_spec_dp_eligible,
                            bool any_prefill, bool any_decode, bool all_decode_paused,
                            bool coex_allow_hybrid,
                            std::array<bool, kClusterMaxRanks>& ap_hybrid_advanced,
                            std::array<bool, kClusterMaxRanks>& ap_yoco_held);
};

void run_cluster_delivery_loop(ClusterServingRuntime& rt);
void run_cluster_scheduler_loop(ClusterServingRuntime& rt);

}  // namespace g2m
