// SPDX-License-Identifier: Apache-2.0
// Layer-2 model-agnostic ClusterServingRuntime lifecycle, request admission, and telemetry (/health + /metrics).
// ZERO model-specific includes or symbols (verified by check_layer_isolation.py).
#include "serving_cluster_core.hpp"
#include "g2m/serving_slowpath_alerts.hpp"
#include "g2m/serving_supervisor.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <utility>

namespace g2m {

namespace {

SlowPathAlertEval evaluate_cluster_slowpath(const ClusterServingRuntime& rt,
                                            const ClusterTelemetrySnapshot& tm,
                                            const KvBudgetInfo& kb,
                                            const SharedIdxStats& sh,
                                            const RoceHealthSnapshot& roce,
                                            SlowPathAlertLabels& sp_labels) {
    SlowPathHealthInputs spi{};
    spi.guided_enabled = rt.eng_cfg.frontend.guided_decoding_enabled;
    spi.guided_steps_total = tm.guided.steps_total;
    spi.guided_fast_accepts_total = tm.guided.fast_accepts_total;
    spi.kv_pool_cow_shares = kb.cow_shares;
    spi.shared_idx_batched_pages = sh.batched_pages;
    spi.shared_idx_single_pages = sh.single_pages;
    spi.code_pool_used_bytes = tm.hbm_r0.code_pool_used_bytes;
    spi.code_pool_cap_bytes = tm.hbm_r0.code_pool_cap_bytes;
    spi.code_pool_evictions = tm.code_pool_evictions;
    spi.code_pool_fb128_degraded_f2 = tm.fb128_degraded_to_f2;
    spi.roce_degraded = roce.degraded;
    spi.roce_uncorrectable_delta = roce.uncorrectable_delta;
    spi.roce_link_toggles_delta = roce.link_toggles_delta;
    rt.backend.populate_cluster_slowpath_inputs(spi, sp_labels);
    return evaluate_slowpath_alerts(spi, sp_labels);
}

}  // namespace

void ClusterServingRuntime::populate_health(ojson& j) const {
    const ClusterTelemetrySnapshot tm = backend.cluster_telemetry();
    const uint64_t ss = total_spec_slot_steps.load(std::memory_order_relaxed);
    const uint64_t dt = total_spec_tokens.load(std::memory_order_relaxed);
    const uint64_t mvs = total_mtp_verify_slots.load(std::memory_order_relaxed);
    const uint64_t mvt = total_mtp_verify_tokens.load(std::memory_order_relaxed);
    const uint64_t saved_t = pfx_saved_toks_gauge.load(std::memory_order_relaxed);
    const uint64_t prompt_t = pfx_prompt_toks_gauge.load(std::memory_order_relaxed);
    const uint64_t rst_cnt = pfx_restore_count_gauge.load(std::memory_order_relaxed);
    const uint64_t rst_tot_us = pfx_total_restore_us_gauge.load(std::memory_order_relaxed);

    j["status"] = "ok";
    j["world_size"] = world_size;
    j["topology"] = topo_mode;
    j["tp_size"] = tp_sz;
    j["dp_groups"] = sched_world;
    j["ep_size"] = world_size;
    j["serving_profile"] = serving_profile;
    j["tp4_dense_enabled"] = tp4;
    j["dspark_enabled"] = use_spec;
    j["drafter"] = use_spec ? ccaps.drafter_name : std::string("none");
    j["max_seq_len"] = eng_cfg.frontend.max_seq_len;
    j["max_concurrency"] = max_conc;
    j["active_requests"] = active_gauge.load(std::memory_order_relaxed);
    j["pending_requests"] = pending_gauge.load(std::memory_order_relaxed);
    j["prefilling_requests"] = prefilling_requests_gauge.load(std::memory_order_relaxed);
    j["active_prefill_tokens_done"] = active_prefill_tokens_done_gauge.load(std::memory_order_relaxed);
    j["active_prefill_tokens_total"] = active_prefill_tokens_total_gauge.load(std::memory_order_relaxed);
    j["total_requests"] = req_counter.load(std::memory_order_relaxed);
    j["total_gen_tokens"] = total_gen_tokens.load(std::memory_order_relaxed);
    j["total_decode_steps"] = total_decode_steps.load(std::memory_order_relaxed);
    j["total_decode_wall_us"] = total_decode_wall_us.load(std::memory_order_relaxed);
    j["cl1_cur_bucket"] = cl1_cur_bucket_gauge.load(std::memory_order_relaxed);
    j["cl1_scale_ups_total"] = cl1_scale_ups_total.load(std::memory_order_relaxed);
    j["cl1_scale_downs_total"] = cl1_scale_downs_total.load(std::memory_order_relaxed);
    j["cl1_fb128_steps_total"] = cl1_fb128_steps_total.load(std::memory_order_relaxed);
    j["cl1_fb128_f2_steps_total"] = cl1_fb128_f2_steps_total.load(std::memory_order_relaxed);
    j["cl1_fb96_steps_total"] = cl1_fb96_steps_total.load(std::memory_order_relaxed);
    j["cl1_b16_steps_total"] = cl1_b16_steps_total.load(std::memory_order_relaxed);
    j["code_pool_evictions_total"] = tm.code_pool_evictions;
    j["code_pool_fb128_degraded_f2"] = tm.fb128_degraded_to_f2;
    j["avg_tok_per_step"] = (ss > 0) ? (double(dt) / double(ss)) : 0.0;
    j["total_dspark_tokens"] = dt;
    j["total_dspark_slot_steps"] = ss;
    j["dspark_acc_hist"] = nlohmann::json::array({
        spec_acc_hist[0].load(std::memory_order_relaxed),
        spec_acc_hist[1].load(std::memory_order_relaxed),
        spec_acc_hist[2].load(std::memory_order_relaxed),
        spec_acc_hist[3].load(std::memory_order_relaxed),
        spec_acc_hist[4].load(std::memory_order_relaxed),
        spec_acc_hist[5].load(std::memory_order_relaxed),
    });
    {
        const uint64_t dk_tot = smart_dyn_k_steps_total.load(std::memory_order_relaxed);
        const uint64_t dk_sum = smart_dyn_k_k_sum.load(std::memory_order_relaxed);
        j["smart_dyn_k_mode"] = dyn_k_mode_name(smart_dyn_k_mode);
        j["smart_dyn_k_cur"] = smart_dyn_k_cur_gauge.load(std::memory_order_relaxed);
        j["smart_dyn_k_avg"] = (dk_tot > 0) ? (double(dk_sum) / double(dk_tot)) : 6.0;
        j["smart_dyn_k_k1_steps"] = smart_dyn_k_k1_steps.load(std::memory_order_relaxed);
        j["smart_dyn_k_k2_steps"] = smart_dyn_k_k2_steps.load(std::memory_order_relaxed);
        j["smart_dyn_k_k3_steps"] = smart_dyn_k_k3_steps.load(std::memory_order_relaxed);
        j["smart_dyn_k_k4_steps"] = smart_dyn_k_k4_steps.load(std::memory_order_relaxed);
        j["smart_dyn_k_k6_steps"] = smart_dyn_k_k6_steps.load(std::memory_order_relaxed);
        j["smart_dyn_k_tree6_steps"] = smart_dyn_k_tree6_steps.load(std::memory_order_relaxed);
        j["smart_dyn_k_transitions"] = smart_dyn_k_transitions.load(std::memory_order_relaxed);
        j["smart_dyn_k_k1_probes"] = smart_dyn_k_k1_probes.load(std::memory_order_relaxed);
        j["smart_dyn_k_regime"] =
            (dp_skew.smart_dyn_k_regime.load(std::memory_order_relaxed) != 0u) ? "stoch" : "greedy";
    }
    {
        const uint64_t sp_att = dp_skew.sparse_verify_attempts.load(std::memory_order_relaxed);
        const uint64_t sp_hit = dp_skew.sparse_verify_hits.load(std::memory_order_relaxed);
        const uint64_t sp_fb = dp_skew.sparse_verify_fallbacks.load(std::memory_order_relaxed);
        const uint64_t g_calls = dp_skew.tp4_gather_calls.load(std::memory_order_relaxed);
        const uint64_t g_act = dp_skew.tp4_gather_rows_actual.load(std::memory_order_relaxed);
        const uint64_t g_full = dp_skew.tp4_gather_rows_full_batch.load(std::memory_order_relaxed);
        j["sparse_verify_attempts_total"] = sp_att;
        j["sparse_verify_hits_total"] = sp_hit;
        j["sparse_verify_fallbacks_total"] = sp_fb;
        j["sparse_verify_hit_rate"] = (sp_att > 0) ? (double(sp_hit) / double(sp_att)) : 1.0;
        j["tp4_gather_calls_total"] = g_calls;
        j["tp4_gather_rows_actual_total"] = g_act;
        j["tp4_gather_rows_full_batch_total"] = g_full;
        j["tp4_gather_rows_saved_ratio"] =
            (g_full > 0 && g_act <= g_full) ? (double(g_full - g_act) / double(g_full)) : 0.0;
    }
    j["low_accept_streams"] = low_accept_gauge.load(std::memory_order_relaxed);
    j["spec_paused_streams"] = spec_paused_gauge.load(std::memory_order_relaxed);
    j["adaptive_dspark"] = adaptive_spec;
    j["mtp_varlen"] = mtp_varlen;
    j["mtp_avg_verify_len"] = (mvs > 0) ? (double(mvt) / double(mvs)) : 0.0;
    j["http_batch_prefill"] = http_batch_prefill;
    j["async_deliver"] = true;
    j["sse_batch_flush"] = true;
    j["fast_sse_json"] = true;
    j["prefill_share_pct"] = prefill_share_pct;
    j["coalesce_ms"] = eff_coalesce_ms;
    j["prefix_priority"] = true;
    j["chunked_prefill_slice"] = chunk_slice_toks;
    j["chunked_prefill_active_slice"] = chunk_active_slice_toks;
    j["prefill_bypass_max_delta"] = ccfg.prefill_bypass_max_delta;
    j["prefill_aging_sec"] = ccfg.prefill_aging_sec;
    j["prefill_bypass_quota"] = ccfg.prefill_bypass_quota;
    j["srpt_hol_bypasses_total"] = srpt_hol_bypasses_total.load(std::memory_order_relaxed);
    j["srpt_overdue_promotions_total"] = srpt_overdue_promotions_total.load(std::memory_order_relaxed);
    j["prefix_cache_mb"] = pfx_budget_mb;
    j["prefix_radix_enabled"] = true;
    j["prefix_shm_share"] = true;
    j["prefix_post_decode"] = ccfg.prefix_post_decode_snapshot;
    j["prefix_async_snapshot"] = ccfg.prefix_async_snapshot;
    j["prefix_think_snapshot"] = ccfg.prefix_think_snapshot;
    j["prefix_async_commits_total"] = pfx_async_commits_total.load(std::memory_order_relaxed);
    j["prefix_async_aborts_total"] = pfx_async_aborts_total.load(std::memory_order_relaxed);
    j["prefix_async_backpressure_drops"] = pfx_async_backpressure_drops.load(std::memory_order_relaxed);
    j["prefix_think_deferred_total"] = pfx_think_deferred_total.load(std::memory_order_relaxed);
    const PrefixDiskStats dsk = pfx_disk ? pfx_disk->stats() : PrefixDiskStats{};
    j["prefix_disk_enabled"] = dsk.enabled;
    j["prefix_disk_async"] = dsk.async_writes;
    j["prefix_disk_used_mb"] = double(dsk.disk_used_bytes) / double(1ull << 20);
    j["prefix_disk_budget_mb"] = double(dsk.disk_budget_bytes) / double(1ull << 20);
    j["prefix_disk_blocks"] = dsk.disk_blocks;
    j["prefix_disk_ckpts"] = dsk.disk_ckpts;
    j["prefix_disk_evictions"] = dsk.disk_evictions;
    j["prefix_disk_writes"] = dsk.disk_writes;
    j["prefix_disk_write_errors"] = dsk.disk_write_errors;
    j["prefix_disk_corrupt_rejects"] = dsk.disk_corrupt_rejects;
    j["prefix_disk_fingerprint_mismatches"] = dsk.disk_fingerprint_mismatches;
    j["prefix_disk_async_pending"] = dsk.disk_async_pending;
    j["prefix_disk_last_save_ms"] = dsk.last_save_ms;
    j["prefix_disk_last_load_ms"] = dsk.last_load_ms;
    if (dsk.enabled && pfx_disk) j["prefix_disk_fingerprint"] = pfx_disk->model_fingerprint().hex();
    j["prefix_cache_entries"] = pfx_entries_gauge.load(std::memory_order_relaxed);
    j["prefix_cache_blocks"] = pfx_blocks_gauge.load(std::memory_order_relaxed);
    j["prefix_cache_block_bytes_mb"] = double(pfx_block_bytes_gauge.load(std::memory_order_relaxed)) / double(1ull << 20);
    j["prefix_cache_ckpt_bytes_mb"] = double(pfx_ckpt_bytes_gauge.load(std::memory_order_relaxed)) / double(1ull << 20);
    j["prefix_cache_used_mb"] = double(pfx_used_bytes_gauge.load(std::memory_order_relaxed)) / double(1ull << 20);
    j["prefix_cache_hits"] = pfx_hits_gauge.load(std::memory_order_relaxed);
    j["prefix_cache_misses"] = pfx_misses_gauge.load(std::memory_order_relaxed);
    j["prefix_cache_saved_tokens"] = saved_t;
    j["prefix_cache_prompt_tokens"] = prompt_t;
    j["prefix_cache_token_hit_rate"] = (prompt_t > 0) ? (double(saved_t) / double(prompt_t)) : 0.0;
    j["prefix_cache_post_decode_saves"] = pfx_post_decode_saves_gauge.load(std::memory_order_relaxed);
    j["prefix_cache_interior_saves"] = pfx_interior_saves_gauge.load(std::memory_order_relaxed);
    j["prefix_cache_think_saves"] = pfx_think_saves_gauge.load(std::memory_order_relaxed);
    j["prefix_cache_cancel_saves"] = pfx_cancel_saves_gauge.load(std::memory_order_relaxed);
    j["prefix_cache_evictions"] = pfx_evictions_gauge.load(std::memory_order_relaxed);
    j["prefix_cache_disk_hits"] = pfx_disk_hits_gauge.load(std::memory_order_relaxed);
    j["prefix_shm_name"] = ccfg.prefix_shm_name;
    j["prefix_peer_mounted"] = pfx_peer_mounted_gauge.load(std::memory_order_relaxed);
    j["prefix_peer_hits"] = pfx_peer_hits_gauge.load(std::memory_order_relaxed);
    j["prefix_peer_misses"] = pfx_peer_misses_gauge.load(std::memory_order_relaxed);
    j["prefix_peer_checksum_rejects"] = pfx_peer_csum_rej_gauge.load(std::memory_order_relaxed);
    j["prefix_peer_gen_conflicts"] = pfx_peer_gen_conf_gauge.load(std::memory_order_relaxed);
    j["prefix_peer_bytes_copied"] = pfx_peer_bytes_gauge.load(std::memory_order_relaxed);
    j["prefix_peer_last_copy_ms"] = double(pfx_peer_last_copy_us_gauge.load(std::memory_order_relaxed)) / 1000.0;
    j["prefix_peer_dead_leases_reclaimed"] = pfx_peer_dead_recl_gauge.load(std::memory_order_relaxed);
    j["prefix_peer_last_reclaim_ms"] = double(pfx_peer_last_recl_us_gauge.load(std::memory_order_relaxed)) / 1000.0;
    j["prefix_cache_last_restore_ms"] = double(pfx_last_restore_us_gauge.load(std::memory_order_relaxed)) / 1000.0;
    j["prefix_cache_avg_restore_ms"] = (rst_cnt > 0) ? (double(rst_tot_us) / (1000.0 * double(rst_cnt))) : 0.0;
    j["default_temperature"] = eng_cfg.frontend.default_temperature;
    j["default_top_p"] = eng_cfg.frontend.default_top_p;
    j["default_max_tokens"] = eng_cfg.frontend.default_max_tokens;
    j["max_queue"] = eng_cfg.frontend.max_queue;
    j["keepalive_sec"] = eng_cfg.frontend.keepalive_sec;
    j["draining"] = draining.load(std::memory_order_acquire);
    j["tcp_nodelay"] = true;
    j["dp_prefill_enabled"] = allow_dp_prefill;
    j["prompt_lookup_enabled"] = prompt_lookup_enabled;
    j["prompt_lookup_hits"] = prompt_lookup_hits.load(std::memory_order_relaxed);
    j["prompt_lookup_shared_hits"] = prompt_lookup_shared_hits.load(std::memory_order_relaxed);
    j["prompt_lookup_super_hits"] = prompt_lookup_super_hits.load(std::memory_order_relaxed);
    j["prompt_lookup_t12_enabled"] = c1_t12_enabled;
    j["prompt_lookup_t12_hits"] = prompt_lookup_t12_hits.load(std::memory_order_relaxed);
    j["prompt_lookup_tree_hits"] = prompt_lookup_tree_hits.load(std::memory_order_relaxed);
    j["prompt_lookup_n8_hits"] = prompt_lookup_n8_hits.load(std::memory_order_relaxed);
    j["prompt_lookup_n12_hits"] = prompt_lookup_n12_hits.load(std::memory_order_relaxed);
    j["prompt_lookup_tokens_accepted"] = prompt_lookup_tokens_accepted.load(std::memory_order_relaxed);
    j["prompt_lookup_super_tokens_accepted"] = prompt_lookup_super_tokens_accepted.load(std::memory_order_relaxed);
    {
        const uint64_t g_tot = tm.guided.mask_cache_hits + tm.guided.mask_cache_misses;
        j["guided_decoding_enabled"] = eng_cfg.frontend.guided_decoding_enabled;
        j["guided_requests_total"] = tm.guided.requests_total;
        j["guided_steps_total"] = tm.guided.steps_total;
        j["guided_fast_accepts_total"] = tm.guided.fast_accepts_total;
        j["guided_mask_interventions_total"] = tm.guided.mask_interventions_total;
        j["guided_mask_cache_hits"] = tm.guided.mask_cache_hits;
        j["guided_mask_cache_misses"] = tm.guided.mask_cache_misses;
        j["guided_avg_mask_us"] = (g_tot > 0) ? (double(tm.guided.mask_total_ns) / (1000.0 * double(g_tot))) : 0.0;
    }
    j["c1_tree_steps"] = c1_tree_steps.load(std::memory_order_relaxed);
    j["c1_tree_branch_b_wins"] = c1_tree_branch_b_wins.load(std::memory_order_relaxed);
    j["c1_tree_n6_steps"] = c1_tree_n6_steps.load(std::memory_order_relaxed);
    j["c1_tree_n8_steps"] = c1_tree_n8_steps.load(std::memory_order_relaxed);
    j["c1_tree_n12_steps"] = c1_tree_n12_steps.load(std::memory_order_relaxed);
    j["leviathan_draft_enabled"] = leviathan_draft;
    j["flight_recorder_enabled"] = flight_recorder.enabled();
    j["flight_recorder_frames"] = flight_recorder.total_recorded();
    j["circuit_breaker_enabled"] = cb_cfg.enabled;
    j["circuit_breaker_trips"] = cb_trips_total.load(std::memory_order_relaxed);
    j["circuit_breaker_nudges"] = cb_nudges_total.load(std::memory_order_relaxed);
    j["auth_enabled"] = !eng_cfg.frontend.api_key.empty();
    j["requests_rejected_429"] = fe_counters.req_rejected_429.load(std::memory_order_relaxed);
    j["gzip_zstd_decompress"] = true;
    j["max_decompress_mb"] = eng_cfg.frontend.max_decompress_mb;
    j["vision_enabled"] = vision_client->enabled();
    j["vision_endpoint"] = vision_client->primary_endpoint();
    j["vision_fallback_endpoint"] = vision_client->fallback_endpoint();
    j["vision_hpu_mode"] = vision_client->hpu_mode_label();
    j["vision_video_decoder"] = vision_client->video_backend_label();
    j["vision_requests"] = vision_client->request_count();
    j["vision_encoder_calls"] = vision_client->encoder_invocations();
    j["vision_failovers"] = vision_client->failover_count();
    j["vision_deferred_skips"] = vision_client->deferred_skips();
    j["vision_deferred_materializes"] = vision_client->deferred_materializes();
    j["vision_deferred_raw_bytes"] = vision_client->deferred_raw_budget().used_bytes();
    if (auto mc = vision_client->meta_cache()) {
        j["vision_meta_cache_hits"] = mc->hits();
        j["vision_meta_cache_misses"] = mc->misses();
        j["vision_meta_cache_entries"] = mc->entry_count();
        j["vision_meta_cache_bytes"] = mc->approx_bytes();
        j["vision_salt_mismatches"] = mc->salt_mismatches();
        j["vision_meta_cache_epoch"] = mc->current_epoch().generation;
    } else {
        j["vision_meta_cache_hits"] = 0;
        j["vision_meta_cache_misses"] = 0;
        j["vision_meta_cache_entries"] = 0;
        j["vision_salt_mismatches"] = 0;
    }

    KvBudgetInfo kb{};
    SharedIdxStats sh{};
    bool bp_act = false;
    {
        std::lock_guard lk(stats_mu);
        kb = kv_budget_snap;
        sh = shared_idx_snap;
        bp_act = pcie_bp.active;
    }
    j["kv_paged"] = kb.paged_idx;
    j["kv_pool_total_frames"] = kb.total_frames;
    j["kv_pool_free_frames"] = kb.free_frames;
    j["kv_pool_admission_free_pages"] = kb.admission_free_pages;
    j["kv_pool_used_idx_frames"] = kb.used_idx_frames;
    j["kv_pool_solo_frames"] = kb.solo_frames;
    j["kv_pool_stage_frames"] = kb.stage_frames;
    j["kv_pool_stage_max_seq"] = kb.stage_max_seq;
    j["kv_pool_evac_moves"] = kb.total_evac_moves;
    j["kv_pool_stage_borrows"] = kb.stage_borrows;
    j["kv_pool_stage_borrow_denials"] = kb.stage_borrow_denials;
    j["kv_pool_shared_page_refs"] = kb.shared_page_refs;
    j["kv_pool_cow_shares"] = kb.cow_shares;
    j["kv_pool_cow_splits"] = kb.cow_splits;
    j["shared_idx_batched_pages"] = sh.batched_pages;
    j["shared_idx_batched_slot_pages"] = sh.batched_slot_pages;
    j["shared_idx_batched_tokens"] = sh.batched_tokens;
    j["shared_idx_single_pages"] = sh.single_pages;
    j["shared_idx_reuse_plan_runs"] = sh.reuse_plan_runs;
    j["shared_idx_multi_plan_runs"] = sh.multi_plan_runs;
    j["host_private_mb"] = double(kb.host_private_bytes) / double(1ull << 20);
    j["host_private_budget_mb"] = double(kb.host_private_budget_bytes) / double(1ull << 20);
    j["prefix_active_leases"] = pfx_active_leases_gauge.load(std::memory_order_relaxed);
    j["prefix_leased_blocks"] = pfx_leased_blocks_gauge.load(std::memory_order_relaxed);
    j["prefix_active_pins"] = pfx_active_pins_gauge.load(std::memory_order_relaxed);
    j["prefix_skipped_waiting_unpins"] = pfx_skipped_waiting_unpins_gauge.load(std::memory_order_relaxed);
    j["admit_4b_page_defers"] = admit_4b_page_defers.load(std::memory_order_relaxed);
    j["admit_4b_host_defers"] = admit_4b_host_defers.load(std::memory_order_relaxed);
    j["admit_4b_cl2_defers"] = admit_4b_cl2_defers.load(std::memory_order_relaxed);
    j["cl2_pcie_backpressure_active"] = bp_act;
    j["parked_slots"] = park_parked_slots_gauge.load(std::memory_order_relaxed);
    j["park_pending_slots"] = park_pending_slots_gauge.load(std::memory_order_relaxed);
    j["park_resumes_total"] = park_resumes_total.load(std::memory_order_relaxed);
    j["park_evictions_total"] = park_evictions_total.load(std::memory_order_relaxed);
    j["park_compacts_total"] = park_compacts_total.load(std::memory_order_relaxed);
    j["adaptive_prefill_share_pct"] = adaptive_prefill_share_gauge.load(std::memory_order_relaxed);
    j["kv_wm_blocked"] = (kv_wm_blocked_gauge.load(std::memory_order_relaxed) != 0);
    j["dp_hetero_waves_total"] = dp_hetero_waves_total.load(std::memory_order_relaxed);
    j["dp_park_migrations_total"] = dp_park_migrations_total.load(std::memory_order_relaxed);
    j["idle_audit_checks_total"] = idle_audit_checks_total.load(std::memory_order_acquire);
    j["idle_audit_violations"] = idle_audit_violations_total.load(std::memory_order_relaxed);
    j["idle_audit_lookahead_slack_frames"] =
        idle_audit_lookahead_slack_gauge.load(std::memory_order_relaxed);
    j["dp_is_prefill_over48_total"] = dp_is_prefill_over48_total.load(std::memory_order_relaxed);
    j["hybrid_batch_enabled"] = hybrid_batch_enabled;
    j["hybrid_steps_total"] = hybrid_steps_total.load(std::memory_order_relaxed);
    j["hybrid_mode"] = hybrid_mode_gauge.load(std::memory_order_relaxed);
    {
        const uint64_t hps = hyb_parallel_steps.load(std::memory_order_relaxed);
        const uint64_t hpr = hyb_parallel_ranks_sum.load(std::memory_order_relaxed);
        j["pd_coex_state"] = pd_coex_state_gauge.load(std::memory_order_relaxed);
        j["tdm_adaptive_slice_toks"] = tdm_adaptive_slice_gauge.load(std::memory_order_relaxed);
        j["hyb_parallel_avg_ranks"] = (hps > 0) ? (double(hpr) / double(hps)) : 0.0;
        j["hyb_yoco_coalesce_holds"] = hyb_yoco_coalesce_holds.load(std::memory_order_relaxed);
    }
    {
        ojson hbj;
        hbj["synapse_total_bytes"] = tm.hbm_r0.synapse_total_bytes;
        hbj["synapse_free_bytes"] = tm.hbm_r0.synapse_free_bytes;
        hbj["weights_bytes"] = tm.hbm_r0.weights_bytes;
        hbj["kv_fix_bytes"] = tm.hbm_r0.kv_fix_bytes;
        hbj["kv_pool_bytes"] = tm.hbm_r0.kv_pool_bytes;
        hbj["kv_frame_bytes"] = tm.hbm_r0.kv_frame_bytes;
        hbj["scratch_bytes"] = tm.hbm_r0.scratch_bytes;
        hbj["code_pool_used_bytes"] = tm.hbm_r0.code_pool_used_bytes;
        hbj["code_pool_cap_bytes"] = tm.hbm_r0.code_pool_cap_bytes;
        hbj["code_pool_evictions"] = tm.code_pool_evictions;
        hbj["kv_pool_utilization"] = (!tm.per_rank_hbm.empty()) ? tm.per_rank_hbm[0].kv_pool_utilization() : 0.0;
        ojson ranks_arr = ojson::array();
        for (const auto& r : tm.per_rank_hbm) {
            ojson rj;
            rj["rank"] = r.rank;
            rj["valid"] = r.valid;
            rj["synapse_total_bytes"] = r.synapse_total_bytes;
            rj["synapse_free_bytes"] = r.synapse_free_bytes;
            rj["code_pool_used_bytes"] = r.code_pool_used_bytes;
            rj["code_pool_cap_bytes"] = r.code_pool_cap_bytes;
            rj["code_pool_evictions"] = r.code_pool_evictions;
            rj["kv_pool_used_frames"] = r.kv_pool_used_frames;
            rj["kv_pool_total_frames"] = r.kv_pool_total_frames;
            rj["kv_pool_utilization"] = r.kv_pool_utilization();
            ranks_arr.push_back(std::move(rj));
        }
        hbj["ranks"] = std::move(ranks_arr);
        j["hbm_breakdown"] = std::move(hbj);
    }
    {
        const auto itl = itl_tracker.snapshot();
        ojson itlj;
        itlj["itl_p50_ms"] = itl.itl_p50_ms;
        itlj["itl_p95_ms"] = itl.itl_p95_ms;
        itlj["itl_p99_ms"] = itl.itl_p99_ms;
        itlj["itl_max_ms"] = itl.itl_max_ms;
        itlj["sample_count"] = itl.sample_count;
        itlj["total_samples"] = itl.total_samples;
        j["itl"] = std::move(itlj);
        j["itl_p50_ms"] = itl.itl_p50_ms;
        j["itl_p95_ms"] = itl.itl_p95_ms;
        j["itl_p99_ms"] = itl.itl_p99_ms;
        j["itl_max_ms"] = itl.itl_max_ms;
        j["itl_sample_count"] = itl.sample_count;
    }
    const auto roce = roce_monitor.snapshot();
    {
        ojson rj;
        rj["available"] = roce.available;
        rj["devices_scanned"] = roce.devices_scanned;
        rj["ports_scanned"] = roce.ports_scanned;
        rj["unmapped_devices_skipped"] = roce.unmapped_devices_skipped;
        {
            ojson sm_arr = ojson::array();
            for (int m : roce.scoped_modules) sm_arr.push_back(m);
            rj["scoped_modules"] = std::move(sm_arr);
            ojson dev_arr = ojson::array();
            for (const auto& d : roce.devices) {
                ojson dj;
                dj["name"] = d.name;
                dj["module_id"] = d.module_id;
                dj["bdf"] = d.bdf;
                dj["ports_scanned"] = d.ports_scanned;
                dev_arr.push_back(std::move(dj));
            }
            rj["devices"] = std::move(dev_arr);
        }
        rj["baseline_uncorrectable"] = roce.baseline_uncorrectable;
        rj["current_uncorrectable"] = roce.current_uncorrectable;
        rj["roce_uncorrectable_delta"] = roce.uncorrectable_delta;
        rj["baseline_corrected"] = roce.baseline_corrected;
        rj["current_corrected"] = roce.current_corrected;
        rj["roce_corrected_delta"] = roce.corrected_delta;
        rj["baseline_link_toggles"] = roce.baseline_link_toggles;
        rj["current_link_toggles"] = roce.current_link_toggles;
        rj["roce_link_toggles_delta"] = roce.link_toggles_delta;
        rj["roce_degraded"] = roce.degraded;
        rj["last_refresh_unix_ms"] = roce.last_refresh_unix_ms;
        {
            ojson pd_arr = ojson::array();
            for (const auto& pd : roce.port_deltas) {
                ojson pj;
                pj["id"] = pd.id;
                pj["device"] = pd.device;
                pj["module_id"] = pd.module_id;
                pj["port"] = pd.port;
                pj["uncorrectable_delta"] = pd.uncorrectable_delta;
                pj["corrected_delta"] = pd.corrected_delta;
                pj["link_toggles_delta"] = pd.link_toggles_delta;
                pd_arr.push_back(std::move(pj));
            }
            rj["port_deltas"] = std::move(pd_arr);
        }
        j["roce"] = std::move(rj);
        j["roce_uncorrectable_delta"] = roce.uncorrectable_delta;
        j["roce_link_toggles_delta"] = roce.link_toggles_delta;
        j["roce_degraded"] = roce.degraded;
    }
    {
        SlowPathAlertLabels sp_labels{};
        const auto sp_eval = evaluate_cluster_slowpath(*this, tm, kb, sh, roce, sp_labels);
        j["slowpath_degraded"] = sp_eval.degraded;
        ojson sp_arr = ojson::array();
        for (const auto& a : sp_eval.alerts) sp_arr.push_back(a);
        j["slowpath_alerts"] = std::move(sp_arr);
    }
    {
        const int dp_groups_n = std::clamp(sched_world, 1, kClusterMaxRanks);
        j["dp_skew_ratio"] = dp_skew.snapshot_completed_skew(sched_world).skew_ratio;
        ojson arr_active_slots = ojson::array();
        ojson arr_completed_reqs = ojson::array();
        ojson arr_prefill_steps = ojson::array();
        ojson arr_decode_steps = ojson::array();
        for (int dpr = 0; dpr < dp_groups_n; ++dpr) {
            const size_t dpi = static_cast<size_t>(dpr);
            arr_active_slots.push_back(dp_skew.active_slots[dpi].load(std::memory_order_relaxed));
            arr_completed_reqs.push_back(dp_skew.completed_reqs[dpi].load(std::memory_order_relaxed));
            arr_prefill_steps.push_back(dp_skew.prefill_steps[dpi].load(std::memory_order_relaxed));
            arr_decode_steps.push_back(dp_skew.decode_steps[dpi].load(std::memory_order_relaxed));
        }
        j["dp_rank_active_slots"] = std::move(arr_active_slots);
        j["dp_rank_completed_reqs"] = std::move(arr_completed_reqs);
        j["dp_rank_prefill_steps"] = std::move(arr_prefill_steps);
        j["dp_rank_decode_steps"] = std::move(arr_decode_steps);
        j["oom_preemptions_total"] = oom_preemptions_total.load(std::memory_order_relaxed);
        j["oom_lone_length_terminations_total"] =
            oom_lone_length_terminations_total.load(std::memory_order_relaxed);
        j["prefix_war_deferred_recycles_total"] =
            prefix_war_deferred_recycles_total.load(std::memory_order_relaxed);
        j["step_frame_seq"] = step_frame_seq.load(std::memory_order_relaxed);
    }
    j["model"] = eng_cfg.frontend.served_name;
    backend.populate_backend_health(j);
}

void ClusterServingRuntime::append_prometheus_metrics(std::string& m) const {
    const ClusterTelemetrySnapshot tm = backend.cluster_telemetry();
    const uint64_t ss = total_spec_slot_steps.load(std::memory_order_relaxed);
    const uint64_t dt = total_spec_tokens.load(std::memory_order_relaxed);
    const uint64_t saved_t = pfx_saved_toks_gauge.load(std::memory_order_relaxed);
    const uint64_t prompt_t = pfx_prompt_toks_gauge.load(std::memory_order_relaxed);
    const double avg_step = (ss > 0) ? (double(dt) / double(ss)) : 0.0;
    const double hit_ratio = (prompt_t > 0) ? (double(saved_t) / double(prompt_t)) : 0.0;
    const double ttft_sum_s = double(fe_counters.ttft_us_sum.load(std::memory_order_relaxed)) / 1e6;
    const double wall_sum_s = double(fe_counters.wall_us_sum.load(std::memory_order_relaxed)) / 1e6;
    const uint64_t running = uint64_t(std::max(0, active_gauge.load(std::memory_order_relaxed)));
    const uint64_t waiting = uint64_t(std::max(0, pending_gauge.load(std::memory_order_relaxed)));
    const int64_t kv_used = std::max<int64_t>(0, active_kv_tokens_gauge.load(std::memory_order_relaxed));
    const int64_t kv_cap = std::max<int64_t>(
        1, int64_t(sched_world) * int64_t(slots_per_rank) * int64_t(eng_cfg.frontend.max_seq_len));
    const double kv_ratio = std::clamp(double(kv_used) / double(kv_cap), 0.0, 1.0);
    const uint64_t tps_bits = recent_gen_tps_bits.load(std::memory_order_relaxed);
    double gen_tps = 0.0;
    std::memcpy(&gen_tps, &tps_bits, sizeof(double));
    const int64_t now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    const int64_t last_ns = last_decode_ns.load(std::memory_order_relaxed);
    if (running == 0 && (now_ns - last_ns) > 5000000000LL) gen_tps = 0.0;

    m.reserve(3072);
    PrometheusTextWriter pw(m);
    auto add_u64 = [&](const char* name, const char* type, uint64_t val) { pw.add_u64(name, type, val); };
    auto add_f64 = [&](const char* name, const char* type, double val) { pw.add_f64(name, type, val); };
    add_u64("g2m_requests_running", "gauge", running);
    add_u64("g2m_requests_waiting", "gauge", waiting);
    add_u64("g2m_active_requests", "gauge", running);
    add_u64("g2m_pending_requests", "gauge", waiting);
    add_u64("g2m_prefilling_requests", "gauge",
            uint64_t(std::max(0, prefilling_requests_gauge.load(std::memory_order_relaxed))));
    add_u64("g2m_active_prefill_tokens_done", "gauge",
            uint64_t(std::max(0, active_prefill_tokens_done_gauge.load(std::memory_order_relaxed))));
    add_u64("g2m_active_prefill_tokens_total", "gauge",
            uint64_t(std::max(0, active_prefill_tokens_total_gauge.load(std::memory_order_relaxed))));
    add_u64("g2m_kv_cache_used_tokens", "gauge", uint64_t(kv_used));
    add_u64("g2m_kv_cache_capacity_tokens", "gauge", uint64_t(kv_cap));
    add_f64("g2m_kv_cache_usage_ratio", "gauge", kv_ratio);
    add_u64("vllm:num_requests_running", "gauge", running);
    add_u64("vllm:num_requests_waiting", "gauge", waiting);
    add_f64("vllm:gpu_cache_usage_factor", "gauge", kv_ratio);
    add_f64("vllm:kv_cache_usage_perc", "gauge", kv_ratio * 100.0);
    add_f64("vllm:avg_generation_throughput_toks_per_s", "gauge", gen_tps);
    add_u64("g2m_requests_total", "counter", req_counter.load(std::memory_order_relaxed));
    add_u64("g2m_requests_rejected_total", "counter",
            fe_counters.req_rejected_429.load(std::memory_order_relaxed));
    m += "# TYPE g2m_requests_completed_total counter\n";
    m += "g2m_requests_completed_total{finish_reason=\"stop\"} " +
         std::to_string(fe_counters.req_done_stop.load(std::memory_order_relaxed)) + "\n";
    m += "g2m_requests_completed_total{finish_reason=\"tool_calls\"} " +
         std::to_string(fe_counters.req_done_tool_calls.load(std::memory_order_relaxed)) + "\n";
    m += "g2m_requests_completed_total{finish_reason=\"length\"} " +
         std::to_string(fe_counters.req_done_length.load(std::memory_order_relaxed)) + "\n";
    m += "g2m_requests_completed_total{finish_reason=\"abort\"} " +
         std::to_string(fe_counters.req_done_abort.load(std::memory_order_relaxed)) + "\n";
    add_u64("g2m_prompt_tokens_total", "counter", total_prompt_tokens.load(std::memory_order_relaxed));
    add_u64("g2m_generation_tokens_total", "counter", total_gen_tokens.load(std::memory_order_relaxed));
    add_u64("g2m_decode_steps_total", "counter", total_decode_steps.load(std::memory_order_relaxed));
    add_u64("g2m_decode_wall_us_total", "counter", total_decode_wall_us.load(std::memory_order_relaxed));
    add_u64("g2m_cl1_cur_bucket", "gauge", uint64_t(cl1_cur_bucket_gauge.load(std::memory_order_relaxed)));
    add_u64("g2m_cl1_scale_ups_total", "counter", cl1_scale_ups_total.load(std::memory_order_relaxed));
    add_u64("g2m_cl1_scale_downs_total", "counter", cl1_scale_downs_total.load(std::memory_order_relaxed));
    add_u64("g2m_cl1_fb128_steps_total", "counter", cl1_fb128_steps_total.load(std::memory_order_relaxed));
    add_u64("g2m_cl1_fb128_f2_steps_total", "counter", cl1_fb128_f2_steps_total.load(std::memory_order_relaxed));
    add_u64("g2m_cl1_fb96_steps_total", "counter", cl1_fb96_steps_total.load(std::memory_order_relaxed));
    add_u64("g2m_cl1_b16_steps_total", "counter", cl1_b16_steps_total.load(std::memory_order_relaxed));
    add_f64("g2m_dspark_avg_tokens_per_step", "gauge", avg_step);
    add_u64("g2m_prompt_lookup_hits_total", "counter", prompt_lookup_hits.load(std::memory_order_relaxed));
    add_u64("g2m_prompt_lookup_shared_hits_total", "counter", prompt_lookup_shared_hits.load(std::memory_order_relaxed));
    add_u64("g2m_prompt_lookup_super_hits_total", "counter", prompt_lookup_super_hits.load(std::memory_order_relaxed));
    add_u64("g2m_prompt_lookup_t12_hits_total", "counter", prompt_lookup_t12_hits.load(std::memory_order_relaxed));
    add_u64("g2m_prompt_lookup_tree_hits_total", "counter", prompt_lookup_tree_hits.load(std::memory_order_relaxed));
    add_u64("g2m_prompt_lookup_n8_hits_total", "counter", prompt_lookup_n8_hits.load(std::memory_order_relaxed));
    add_u64("g2m_prompt_lookup_n12_hits_total", "counter", prompt_lookup_n12_hits.load(std::memory_order_relaxed));
    add_u64("g2m_prompt_lookup_tokens_accepted_total", "counter", prompt_lookup_tokens_accepted.load(std::memory_order_relaxed));
    add_u64("g2m_prompt_lookup_super_tokens_accepted_total", "counter", prompt_lookup_super_tokens_accepted.load(std::memory_order_relaxed));
    add_u64("g2m_guided_requests_total", "counter", tm.guided.requests_total);
    add_u64("g2m_guided_steps_total", "counter", tm.guided.steps_total);
    add_u64("g2m_guided_fast_accepts_total", "counter", tm.guided.fast_accepts_total);
    add_u64("g2m_guided_mask_interventions_total", "counter", tm.guided.mask_interventions_total);
    add_u64("g2m_guided_mask_cache_hits_total", "counter", tm.guided.mask_cache_hits);
    add_u64("g2m_guided_mask_cache_misses_total", "counter", tm.guided.mask_cache_misses);
    {
        const PrefixDiskStats dsk = pfx_disk ? pfx_disk->stats() : PrefixDiskStats{};
        add_u64("g2m_prefix_disk_enabled", "gauge", dsk.enabled ? 1ull : 0ull);
        add_u64("g2m_prefix_disk_used_bytes", "gauge", dsk.disk_used_bytes);
        add_u64("g2m_prefix_disk_blocks", "gauge", dsk.disk_blocks);
        add_u64("g2m_prefix_disk_ckpts", "gauge", dsk.disk_ckpts);
        add_u64("g2m_prefix_disk_evictions_total", "counter", dsk.disk_evictions);
        add_u64("g2m_prefix_disk_corrupt_rejects_total", "counter", dsk.disk_corrupt_rejects);
        add_u64("g2m_prefix_disk_fingerprint_mismatches_total", "counter", dsk.disk_fingerprint_mismatches);
    }
    add_u64("g2m_c1_tree_steps_total", "counter", c1_tree_steps.load(std::memory_order_relaxed));
    add_u64("g2m_c1_tree_branch_b_wins_total", "counter", c1_tree_branch_b_wins.load(std::memory_order_relaxed));
    add_u64("g2m_c1_tree_n6_steps_total", "counter", c1_tree_n6_steps.load(std::memory_order_relaxed));
    add_u64("g2m_c1_tree_n8_steps_total", "counter", c1_tree_n8_steps.load(std::memory_order_relaxed));
    add_u64("g2m_c1_tree_n12_steps_total", "counter", c1_tree_n12_steps.load(std::memory_order_relaxed));
    add_u64("g2m_smart_dyn_k_cur", "gauge", uint64_t(smart_dyn_k_cur_gauge.load(std::memory_order_relaxed)));
    add_u64("g2m_smart_dyn_k_k1_steps_total", "counter", smart_dyn_k_k1_steps.load(std::memory_order_relaxed));
    add_u64("g2m_smart_dyn_k_k2_steps_total", "counter", smart_dyn_k_k2_steps.load(std::memory_order_relaxed));
    add_u64("g2m_smart_dyn_k_k3_steps_total", "counter", smart_dyn_k_k3_steps.load(std::memory_order_relaxed));
    add_u64("g2m_smart_dyn_k_k4_steps_total", "counter", smart_dyn_k_k4_steps.load(std::memory_order_relaxed));
    add_u64("g2m_smart_dyn_k_k6_steps_total", "counter", smart_dyn_k_k6_steps.load(std::memory_order_relaxed));
    add_u64("g2m_smart_dyn_k_tree6_steps_total", "counter", smart_dyn_k_tree6_steps.load(std::memory_order_relaxed));
    add_u64("g2m_smart_dyn_k_transitions_total", "counter", smart_dyn_k_transitions.load(std::memory_order_relaxed));
    add_u64("g2m_smart_dyn_k_k1_probes_total", "counter", smart_dyn_k_k1_probes.load(std::memory_order_relaxed));
    {
        const uint64_t sp_att = dp_skew.sparse_verify_attempts.load(std::memory_order_relaxed);
        const uint64_t sp_hit = dp_skew.sparse_verify_hits.load(std::memory_order_relaxed);
        const uint64_t sp_fb = dp_skew.sparse_verify_fallbacks.load(std::memory_order_relaxed);
        const uint64_t g_calls = dp_skew.tp4_gather_calls.load(std::memory_order_relaxed);
        const uint64_t g_act = dp_skew.tp4_gather_rows_actual.load(std::memory_order_relaxed);
        const uint64_t g_full = dp_skew.tp4_gather_rows_full_batch.load(std::memory_order_relaxed);
        const double saved_ratio =
            (g_full > 0 && g_act <= g_full) ? (double(g_full - g_act) / double(g_full)) : 0.0;
        add_u64("g2m_sparse_verify_attempts_total", "counter", sp_att);
        add_u64("g2m_sparse_verify_hits_total", "counter", sp_hit);
        add_u64("g2m_sparse_verify_fallbacks_total", "counter", sp_fb);
        add_u64("g2m_tp4_gather_calls_total", "counter", g_calls);
        add_u64("g2m_tp4_gather_rows_actual_total", "counter", g_act);
        add_u64("g2m_tp4_gather_rows_full_batch_total", "counter", g_full);
        add_f64("g2m_tp4_gather_rows_saved_ratio", "gauge", saved_ratio);
    }
    add_u64("g2m_prefix_cache_hits_total", "counter", pfx_hits_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_cache_misses_total", "counter", pfx_misses_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_cache_saved_tokens_total", "counter", saved_t);
    add_u64("g2m_prefix_cache_used_bytes", "gauge", pfx_used_bytes_gauge.load(std::memory_order_relaxed));
    add_f64("g2m_prefix_cache_hit_ratio", "gauge", hit_ratio);
    add_u64("g2m_prefix_cache_think_saves_total", "counter", pfx_think_saves_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_cache_think_deferred_total", "counter", pfx_think_deferred_total.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_cache_async_commits_total", "counter", pfx_async_commits_total.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_cache_async_aborts_total", "counter", pfx_async_aborts_total.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_cache_async_backpressure_drops_total", "counter", pfx_async_backpressure_drops.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_cache_cancel_saves_total", "counter", pfx_cancel_saves_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_peer_mounted", "gauge", pfx_peer_mounted_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_peer_hits_total", "counter", pfx_peer_hits_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_peer_misses_total", "counter", pfx_peer_misses_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_peer_checksum_rejects_total", "counter", pfx_peer_csum_rej_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_peer_gen_conflicts_total", "counter", pfx_peer_gen_conf_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_peer_bytes_copied_total", "counter", pfx_peer_bytes_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_peer_dead_leases_reclaimed_total", "counter", pfx_peer_dead_recl_gauge.load(std::memory_order_relaxed));
    add_f64("g2m_ttft_seconds_sum", "counter", ttft_sum_s);
    add_u64("g2m_ttft_seconds_count", "counter", fe_counters.ttft_count.load(std::memory_order_relaxed));
    add_f64("g2m_request_duration_seconds_sum", "counter", wall_sum_s);
    add_u64("g2m_request_duration_seconds_count", "counter", fe_counters.wall_count.load(std::memory_order_relaxed));
    add_u64("g2m_circuit_breaker_trips_total", "counter", cb_trips_total.load(std::memory_order_relaxed));
    add_u64("g2m_circuit_breaker_nudges_total", "counter", cb_nudges_total.load(std::memory_order_relaxed));
    add_u64("g2m_flight_recorder_frames_total", "counter", flight_recorder.total_recorded());
    add_u64("g2m_code_pool_evictions_total", "counter", tm.code_pool_evictions);
    add_u64("g2m_code_pool_fb128_degraded_f2", "gauge", tm.fb128_degraded_to_f2 ? 1ull : 0ull);
    add_u64("g2m_srpt_hol_bypasses_total", "counter", srpt_hol_bypasses_total.load(std::memory_order_relaxed));
    add_u64("g2m_srpt_overdue_promotions_total", "counter", srpt_overdue_promotions_total.load(std::memory_order_relaxed));
    add_u64("g2m_adaptive_prefill_share_pct", "gauge",
            uint64_t(std::max(0, adaptive_prefill_share_gauge.load(std::memory_order_relaxed))));
    add_u64("g2m_kv_wm_blocked", "gauge", uint64_t(kv_wm_blocked_gauge.load(std::memory_order_relaxed)));
    add_u64("g2m_dp_hetero_waves_total", "counter", dp_hetero_waves_total.load(std::memory_order_relaxed));
    add_u64("g2m_dp_park_migrations_total", "counter", dp_park_migrations_total.load(std::memory_order_relaxed));
    add_f64("g2m_dp_skew_ratio", "gauge", dp_skew.snapshot_completed_skew(sched_world).skew_ratio);
    add_u64("g2m_oom_preemptions_total", "counter", oom_preemptions_total.load(std::memory_order_relaxed));
    add_u64("g2m_oom_lone_length_terminations_total", "counter",
            oom_lone_length_terminations_total.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_war_deferred_recycles_total", "counter",
            prefix_war_deferred_recycles_total.load(std::memory_order_relaxed));
    add_u64("g2m_step_frame_seq", "counter", step_frame_seq.load(std::memory_order_relaxed));
    add_u64("g2m_idle_audit_checks_total", "counter", idle_audit_checks_total.load(std::memory_order_acquire));
    add_u64("g2m_idle_audit_violations_total", "counter", idle_audit_violations_total.load(std::memory_order_relaxed));
    add_u64("g2m_idle_audit_lookahead_slack_frames", "gauge",
            uint64_t(std::max(0, idle_audit_lookahead_slack_gauge.load(std::memory_order_relaxed))));
    add_u64("g2m_dp_is_prefill_over48_total", "counter", dp_is_prefill_over48_total.load(std::memory_order_relaxed));
    add_u64("g2m_hybrid_steps_total", "counter", hybrid_steps_total.load(std::memory_order_relaxed));
    add_u64("g2m_hybrid_mode", "gauge", uint64_t(std::max(0, hybrid_mode_gauge.load(std::memory_order_relaxed))));
    {
        const uint64_t hps = hyb_parallel_steps.load(std::memory_order_relaxed);
        const uint64_t hpr = hyb_parallel_ranks_sum.load(std::memory_order_relaxed);
        add_u64("g2m_pd_coex_state", "gauge",
                uint64_t(std::max(0, pd_coex_state_gauge.load(std::memory_order_relaxed))));
        add_u64("g2m_tdm_adaptive_slice_toks", "gauge",
                uint64_t(std::max(0, tdm_adaptive_slice_gauge.load(std::memory_order_relaxed))));
        add_f64("g2m_hyb_parallel_avg_ranks", "gauge", (hps > 0) ? (double(hpr) / double(hps)) : 0.0);
        add_u64("g2m_hyb_yoco_coalesce_holds_total", "counter",
                hyb_yoco_coalesce_holds.load(std::memory_order_relaxed));
    }

    KvBudgetInfo kb{};
    SharedIdxStats sh{};
    {
        std::lock_guard lk(stats_mu);
        kb = kv_budget_snap;
        sh = shared_idx_snap;
    }
    add_u64("g2m_kv_paged_enabled", "gauge", kb.paged_idx ? 1ull : 0ull);
    add_u64("g2m_kv_pool_total_frames", "gauge", uint64_t(std::max(0, kb.total_frames)));
    add_u64("g2m_kv_pool_free_frames", "gauge", uint64_t(std::max(0, kb.free_frames)));
    add_u64("g2m_kv_pool_admission_free_pages", "gauge", uint64_t(std::max(0, kb.admission_free_pages)));
    add_u64("g2m_kv_pool_used_idx_frames", "gauge", uint64_t(std::max(0, kb.used_idx_frames)));
    add_u64("g2m_kv_pool_solo_frames", "gauge", uint64_t(std::max(0, kb.solo_frames)));
    add_u64("g2m_kv_pool_stage_frames", "gauge", uint64_t(std::max(0, kb.stage_frames)));
    add_u64("g2m_kv_pool_evac_moves_total", "counter", kb.total_evac_moves);
    add_u64("g2m_kv_pool_stage_borrows_total", "counter", kb.stage_borrows);
    add_u64("g2m_kv_pool_stage_borrow_denials_total", "counter", kb.stage_borrow_denials);
    add_u64("g2m_kv_pool_shared_page_refs", "gauge", uint64_t(std::max(0, kb.shared_page_refs)));
    add_u64("g2m_kv_pool_cow_shares_total", "counter", kb.cow_shares);
    add_u64("g2m_kv_pool_cow_splits_total", "counter", kb.cow_splits);
    add_u64("g2m_shared_idx_batched_pages_total", "counter", sh.batched_pages);
    add_u64("g2m_shared_idx_batched_slot_pages_total", "counter", sh.batched_slot_pages);
    add_u64("g2m_shared_idx_batched_tokens_total", "counter", sh.batched_tokens);
    add_u64("g2m_shared_idx_single_pages_total", "counter", sh.single_pages);
    add_u64("g2m_shared_idx_reuse_plan_runs_total", "counter", sh.reuse_plan_runs);
    add_u64("g2m_shared_idx_multi_plan_runs_total", "counter", sh.multi_plan_runs);
    add_u64("g2m_host_kv_private_bytes", "gauge", kb.host_private_bytes);
    add_u64("g2m_prefix_active_leases", "gauge", pfx_active_leases_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_prefix_leased_blocks", "gauge", pfx_leased_blocks_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_admit_4b_page_defers_total", "counter", admit_4b_page_defers.load(std::memory_order_relaxed));
    add_u64("g2m_admit_4b_host_defers_total", "counter", admit_4b_host_defers.load(std::memory_order_relaxed));
    add_u64("g2m_admit_4b_cl2_defers_total", "counter", admit_4b_cl2_defers.load(std::memory_order_relaxed));
    add_u64("g2m_parked_slots", "gauge", park_parked_slots_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_park_pending_slots", "gauge", park_pending_slots_gauge.load(std::memory_order_relaxed));
    add_u64("g2m_park_resumes_total", "counter", park_resumes_total.load(std::memory_order_relaxed));
    add_u64("g2m_park_evictions_total", "counter", park_evictions_total.load(std::memory_order_relaxed));
    add_u64("g2m_park_compacts_total", "counter", park_compacts_total.load(std::memory_order_relaxed));

    const auto roce = roce_monitor.snapshot();
    append_l6_prometheus_telemetry(m, tm.per_rank_hbm, itl_tracker.snapshot(), roce);
    {
        SlowPathAlertLabels sp_labels{};
        const auto sp_eval = evaluate_cluster_slowpath(*this, tm, kb, sh, roce, sp_labels);
        add_u64("g2m_slowpath_degraded", "gauge", sp_eval.degraded ? 1ull : 0ull);
        m += "# TYPE g2m_slowpath_alert gauge\n";
        const auto alert_names = slowpath_alert_names(sp_labels);
        for (size_t k = 0; k < kSlowPathAlertCount; ++k) {
            m += "g2m_slowpath_alert{alert=\""; m += alert_names[k]; m += "\"} ";
            m += sp_eval.flags[k] ? "1\n" : "0\n";
        }
    }
    backend.append_backend_metrics(m);
}

}  // namespace g2m
