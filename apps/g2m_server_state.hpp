#pragma once

#include "g2m_server_internal.hpp"
#include "httplib/httplib.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace g2m {
namespace srv_detail {

// Shared Rank-0 serving state bridging g2m_server.cpp (lifecycle), g2m_server_sched.cpp (scheduler/delivery),
// and g2m_server_routes.cpp (HTTP OpenAI routes + /health + /metrics telemetry).
struct ServerRuntimeContext {
    const ServerArgs& args;
    int world_size = 1;
    std::string serving_profile;
    std::string topo_mode;
    bool throughput_profile = false;
    int slots_per_rank = kDefaultSlotsPerRank;
    int dummy_slot = kDefaultSlotsPerRank;
    int gen_seq_cap = 32768;
    int seq_guard_cfg = 8;

    Dsv41Engine& engine;
    Dsv41ModelBackend& backend;
    DirectRuntime& rt;
    ShmCoord& coord;
    ServerRpcBoard* rpc = nullptr;
    const Tokenizer& tok;
    std::vector<float>& logits_tmp;
    SlotHistory (&slot_hist)[kMaxSlotsPerRank];
    LocalPrefixStore& pfx_store;
    PrefixShmPool& pfx_pool;
    GuidedRuntimeCtx& guided_ctx;
    std::string pfx_shm_name;
    PrefixDiskStore& pfx_disk;
    PrefixRadixDir& radix_dir;
    std::shared_ptr<VisionSidecarClient> vision_client;
    uint64_t pfx_eff_budget_bytes = 0;

    // Derived serving capabilities & knobs
    bool use_dspark = true;
    g2m::DynKMode smart_dyn_k_mode = g2m::DynKMode::Auto;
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
    int prefill_share_pct = 50;
    int eff_coalesce_ms = 2;
    bool allow_dp_prefill = false;
    bool http_batch_prefill = false;
    bool mtp_varlen = false;
    bool prompt_lookup_enabled = false;
    bool c1_t12_enabled = false;
    int c1_t12_max_pos = 0;
    bool leviathan_draft = false;
    bool adaptive_dspark = false;
    float default_temperature = 1.0f;
    float default_top_p = 1.0f;
    std::string api_key;
    int max_queue = 64;
    int default_max_tokens = 32768;
    int keepalive_sec = 10;
    bool log_requests = true;

    // Queues & shutdown controls
    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<std::shared_ptr<RequestState>> pending_q;
    std::atomic<bool> draining{false};
    std::atomic<bool> stop_sched{false};

    std::mutex deliv_mu;
    std::condition_variable deliv_cv;
    std::vector<PendingDelivery> deliv_q;
    bool stop_deliv = false;

    // Gauges & counters (backed by L2 FrontendCounters for zero-drift HTTP route sharing)
    FrontendCounters fe_counters{};
    std::atomic<int>& active_gauge = fe_counters.active_gauge;
    std::atomic<int>& pending_gauge = fe_counters.pending_gauge;
    std::atomic<int64_t> active_kv_tokens_gauge{0};
    std::atomic<uint64_t> recent_gen_tps_bits{0};
    std::atomic<int64_t> last_decode_ns{0};
    std::atomic<int> low_accept_gauge{0};
    std::atomic<int> spec_paused_gauge{0};
    std::atomic<uint64_t>& req_counter = fe_counters.req_counter;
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
    std::atomic<uint64_t> total_dspark_tokens{0};
    std::atomic<uint64_t> total_dspark_slot_steps{0};
    std::atomic<uint64_t> dspark_acc_hist[6]{};

    g2m::SmartDynKController smart_dyn_k;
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
    std::atomic<uint64_t> prompt_lookup_tree_hits{0};
    std::atomic<uint64_t> prompt_lookup_n8_hits{0};
    std::atomic<uint64_t> prompt_lookup_n12_hits{0};
    std::atomic<uint64_t> prompt_lookup_tokens_accepted{0};
    std::atomic<uint64_t> c1_tree_steps{0};
    std::atomic<uint64_t> c1_tree_branch_b_wins{0};
    std::atomic<uint64_t> c1_tree_n6_steps{0};
    std::atomic<uint64_t> c1_tree_n8_steps{0};
    std::atomic<uint64_t> c1_tree_n12_steps{0};
    std::atomic<uint64_t> total_mtp_verify_tokens{0};
    std::atomic<uint64_t> total_mtp_verify_slots{0};
    std::atomic<uint64_t>& req_done_stop = fe_counters.req_done_stop;
    std::atomic<uint64_t>& req_done_tool_calls = fe_counters.req_done_tool_calls;
    std::atomic<uint64_t>& req_done_length = fe_counters.req_done_length;
    std::atomic<uint64_t>& req_done_abort = fe_counters.req_done_abort;
    std::atomic<uint64_t>& req_rejected_429 = fe_counters.req_rejected_429;
    std::atomic<uint64_t>& ttft_us_sum = fe_counters.ttft_us_sum;
    std::atomic<uint64_t>& ttft_count = fe_counters.ttft_count;
    std::atomic<uint64_t>& wall_us_sum = fe_counters.wall_us_sum;
    std::atomic<uint64_t>& wall_count = fe_counters.wall_count;
    std::atomic<uint64_t> cb_trips_total{0};
    std::atomic<uint64_t> cb_nudges_total{0};

    FlightRecorder flight_recorder;
    CircuitBreakerConfig cb_cfg;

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

    std::mutex hk_stats_mu;
    HostKvStatsV2 hk_stats_snap{};
    KvBudgetInfo kv_budget_snap{};
    Dsv41Engine::SharedIdxStats shared_idx_snap{};
    PcieBackpressureController pcie_bp{};
    uint64_t prev_bp_hits = 0;
    uint64_t prev_bp_misses = 0;
    uint64_t prev_bp_pdma_us = 0;

    // L6 Production Telemetry: rolling ITL quantiles & non-blocking RoCE NIC health monitor
    RollingItlTracker itl_tracker{4096};
    RoceHealthMonitor roce_monitor;

    ServerRuntimeContext(const ServerArgs& a, Dsv41Engine& eng, Dsv41ModelBackend& bk, DirectRuntime& r,
                         ShmCoord& c, ServerRpcBoard* b, const Tokenizer& t, std::vector<float>& lt,
                         SlotHistory (&sh)[kMaxSlotsPerRank], LocalPrefixStore& ps, PrefixShmPool& pp,
                         GuidedRuntimeCtx& gc, PrefixDiskStore& pd, PrefixRadixDir& rd)
        : args(a),
          engine(eng),
          backend(bk),
          rt(r),
          coord(c),
          rpc(b),
          tok(t),
          logits_tmp(lt),
          slot_hist(sh),
          pfx_store(ps),
          pfx_pool(pp),
          guided_ctx(gc),
          pfx_disk(pd),
          radix_dir(rd),
          roce_monitor(a.roce_sysfs_dir) {}

    bool is_stop_tok(int32_t nt) const noexcept {
        return (eos_id >= 0 && nt == eos_id) || (eot_id >= 0 && nt == eot_id);
    }

    void flush_deliveries(std::vector<PendingDelivery>& batch);
    void dispatch_cmd(uint32_t cmd);
    std::vector<PerRankHbmTelemetry> collect_per_rank_hbm() const;
};

void run_delivery_loop(ServerRuntimeContext& ctx);
void run_scheduler_loop(ServerRuntimeContext& ctx);
void dsv41_populate_health(ServerRuntimeContext& ctx, ojson& j);
void dsv41_append_prometheus_metrics(ServerRuntimeContext& ctx, std::string& m);

}  // namespace srv_detail
}  // namespace g2m
