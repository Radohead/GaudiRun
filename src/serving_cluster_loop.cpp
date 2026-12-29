// SPDX-License-Identifier: Apache-2.0
// ClusterScheduler constructor & main continuous-batching event loop (Phase 2B).
// Replaces the 6,554-line g2m_server_sched.cpp monolith with clean phased orchestration.
#include "serving_cluster_core.hpp"
#include "g2m/serving_supervisor.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace g2m {

ClusterServingRuntime::ClusterServingRuntime(ModelBackend& backend_in,
                                             const Tokenizer& tok_in,
                                             const ChatCodec& codec_in,
                                             const GuidedVocabIndex* guided_vocab_in,
                                             const ServingEngineConfig& eng_cfg_in,
                                             FrontendCounters& shared_counters,
                                             FlightRecorder& shared_fr)
    : backend(backend_in),
      ccaps(backend_in.cluster_capabilities()),
      arena(backend_in.cluster_data_arena()),
      tok(tok_in),
      codec(codec_in),
      guided_vocab(guided_vocab_in),
      eng_cfg(eng_cfg_in),
      ccfg(eng_cfg.cluster),
      fe_counters(shared_counters),
      flight_recorder(shared_fr),
      active_gauge(shared_counters.active_gauge),
      pending_gauge(shared_counters.pending_gauge),
      req_counter(shared_counters.req_counter),
      roce_monitor(eng_cfg_in.roce_sysfs_dir.empty() ? std::string("/sys/class/infiniband")
                                                     : eng_cfg_in.roce_sysfs_dir,
                   RoceHealthMonitor::kDefaultRefreshIntervalMs,
                   eng_cfg_in.roce_modules) {
    const ModelCapabilities& mcaps = backend.capabilities();
    world_size = std::max(1, ccfg.world_size);
    serving_profile = eng_cfg.profile_name;
    topo_mode = mcaps.architecture_tag.empty() ? eng_cfg.topology_label : mcaps.architecture_tag;
    throughput_profile = ccfg.throughput_profile;
    slots_per_rank = std::clamp(ccfg.slots_per_rank, 1, kClusterMaxSlotsPerRank);
    dummy_slot = ccfg.dummy_slot;
    gen_seq_cap = ccfg.gen_seq_cap;
    seq_guard_cfg = ccfg.seq_guard_cfg;
    use_spec = ccfg.use_spec_drafter;
    smart_dyn_k_mode = ccfg.smart_dyn_k_mode;
    eos_id = ccfg.eos_id;
    eot_id = ccfg.eot_id;
    think_end_id = ccfg.think_end_id;
    bos_id = ccfg.bos_id;
    tp4 = ccaps.tp4_dense;
    tp_sz = std::max(1, mcaps.tp_size);
    sched_world = std::max(1, mcaps.dp_groups);
    single_dp = (sched_world == 1);
    max_conc = sched_world * slots_per_rank;
    pfx_budget_mb = int64_t(ccfg.prefix_eff_budget_bytes >> 20);
    chunk_slice_toks = ccfg.chunk_slice_toks;
    chunk_active_slice_toks = ccfg.chunk_active_slice_toks;
    slice_env_explicit = ccfg.slice_env_explicit;
    hybrid_batch_enabled = ccfg.hybrid_batch_enabled;
    prefill_share_pct = ccfg.prefill_share_pct;
    eff_coalesce_ms = ccfg.eff_coalesce_ms;
    allow_dp_prefill = ccfg.allow_dp_prefill;
    http_batch_prefill = ccfg.http_batch_prefill;
    mtp_varlen = ccfg.mtp_varlen;
    prompt_lookup_enabled = ccfg.prompt_lookup_enabled;
    c1_t12_enabled = ccfg.c1_t12_enabled;
    c1_t12_max_pos = ccfg.c1_t12_max_pos;
    leviathan_draft = ccfg.leviathan_draft;
    adaptive_spec = ccfg.adaptive_spec;
    replay_tail = ccfg.replay_tail;
    pfx_pool = ccfg.pfx_pool;
    pfx_disk = ccfg.pfx_disk;
    radix_dir = ccfg.radix_dir;
    vision_client = ccfg.vision_client;
    if (!vision_client) {
        vision_client = std::make_shared<VisionSidecarClient>(
            std::string{}, std::string{}, 5000, codec.vision_hidden_dim());
    }
    cb_cfg = ccfg.cb_cfg;
    if (ccfg.fr_cfg.enabled || !ccfg.fr_cfg.dump_path.empty()) {
        flight_recorder.configure(ccfg.fr_cfg);
    }

    const DynKTopology dk_topo =
        (tp4 && !ccaps.is_dp2_tp4) ? DynKTopology::TrackC_4c
        : (ccaps.is_dp2_tp4 ? DynKTopology::TrackA_8c : DynKTopology::TrackB_8c);
    smart_dyn_k.configure(dk_topo, smart_dyn_k_mode);

    {
        const ClusterTelemetrySnapshot tm = backend.cluster_telemetry();
        std::lock_guard lk(stats_mu);
        kv_budget_snap = tm.kv_budget;
        shared_idx_snap = tm.shared_idx;
        last_telem_snap = tm;
    }

    if (eng_cfg.roce_sysfs_dir != "off") {
        roce_monitor.start_background();
    }
    delivery_thread_ = std::thread([this]() { run_cluster_delivery_loop(*this); });
    sched_thread_ = std::thread([this]() { run_cluster_scheduler_loop(*this); });
}

ClusterServingRuntime::~ClusterServingRuntime() {
    shutdown();
}

std::shared_ptr<FrontendRequest> ClusterServingRuntime::create_request() const {
    auto st = std::make_shared<ClusterRequestState>();
    const bool is_4c_srv = (world_size == 4);
    const bool is_dp2_tp4_srv = (world_size == 8) && !throughput_profile;
    if (ccfg.c1_tree_mode == "n6" || ccfg.c1_tree_mode == "fixed6") {
        st->tree_ctl.configure(is_4c_srv, false, false);
    } else if (ccfg.c1_tree_mode == "n8" || ccfg.c1_tree_mode == "fixed8") {
        st->tree_ctl.configure(is_4c_srv, (is_4c_srv || is_dp2_tp4_srv), false);
    } else if (ccfg.c1_tree_mode == "n12" || ccfg.c1_tree_mode == "fixed12") {
        st->tree_ctl.configure(is_4c_srv, (is_4c_srv || is_dp2_tp4_srv), is_dp2_tp4_srv);
    } else {
        st->tree_ctl.configure(is_4c_srv, (is_4c_srv || is_dp2_tp4_srv), false);
    }
    return st;
}

bool ClusterServingRuntime::submit_request(std::shared_ptr<FrontendRequest> req,
                                           std::string& err_msg,
                                           int& http_status) {
    auto st = std::static_pointer_cast<ClusterRequestState>(std::move(req));
    uint64_t rid = 0;
    {
        std::lock_guard lk(q_mu);
        if (draining.load(std::memory_order_acquire) || stop_sched.load(std::memory_order_acquire)) {
            err_msg = "Server is shutting down";
            http_status = 503;
            return false;
        }
        if (eng_cfg.frontend.max_queue > 0 && int(pending_q.size()) >= eng_cfg.frontend.max_queue) {
            err_msg = "server queue full (" + std::to_string(pending_q.size()) + "/" +
                      std::to_string(eng_cfg.frontend.max_queue) + ")";
            http_status = 429;
            return false;
        }
        rid = req_counter.fetch_add(1, std::memory_order_relaxed) + 1u;
        st->id = rid;
        if (st->orig_prompt_tokens <= 0) {
            st->orig_prompt_tokens = int32_t(st->prompt_ids.size());
        }
        st->rng_state ^= (rid * 0x9e3779b97f4a7c15ull);
        pending_q.push_back(st);
        pending_gauge.store(int(pending_q.size()), std::memory_order_relaxed);
        fe_counters.note_work_active(int64_t(ClusterScheduler::mono_now_ns()));
    }
    total_prompt_tokens.fetch_add(uint64_t(st->orig_prompt_tokens), std::memory_order_relaxed);
    q_cv.notify_one();
    http_status = 200;
    return true;
}

bool ClusterServingRuntime::has_active_work() const noexcept {
    return active_gauge.load(std::memory_order_relaxed) > 0 ||
           pending_gauge.load(std::memory_order_relaxed) > 0 ||
           prefilling_requests_gauge.load(std::memory_order_relaxed) > 0;
}

ModelsMetadata ClusterServingRuntime::models_metadata() const {
    ModelsMetadata m;
    m.served_name = eng_cfg.frontend.served_name;
    m.ckpt_dir = eng_cfg.frontend.ckpt_dir;
    m.max_seq_len = eng_cfg.frontend.max_seq_len;
    m.default_max_tokens = eng_cfg.frontend.default_max_tokens;
    m.supports_vision = (vision_client != nullptr && vision_client->enabled()) &&
                        backend.capabilities().supports_vision;
    m.supports_video = m.supports_vision;
    m.supports_reasoning = (think_end_id >= 0);
    m.thinking_levels = m.supports_reasoning
                            ? std::vector<std::string>{"low", "medium", "high", "xhigh", "max"}
                            : std::vector<std::string>{};
    m.supports_prompt_caching =
        (ccfg.prefix_eff_budget_bytes > 0 || (pfx_disk != nullptr && pfx_disk->enabled()));
    m.supports_function_calling = true;
    m.supports_prompt_logprobs = true;
    m.spec_decoding = use_spec;
    m.default_temperature = eng_cfg.frontend.default_temperature;
    m.default_top_p = eng_cfg.frontend.default_top_p;
    return m;
}

void ClusterServingRuntime::wake_scheduler() {
    q_cv.notify_one();
}

void ClusterServingRuntime::begin_drain() {
    draining.store(true, std::memory_order_release);
    q_cv.notify_all();
}

void ClusterServingRuntime::shutdown() {
    if (shutdown_done.exchange(true, std::memory_order_acq_rel)) return;
    draining.store(true, std::memory_order_release);
    stop_sched.store(true, std::memory_order_release);
    q_cv.notify_all();
    if (sched_thread_.joinable()) sched_thread_.join();
    roce_monitor.stop_background();
    if (pfx_disk) pfx_disk->shutdown();
    if (flight_recorder.enabled()) flight_recorder.flush_to_file();
    backend.shutdown();
    {
        std::lock_guard lk(deliv_mu);
        stop_deliv = true;
    }
    deliv_cv.notify_all();
    if (delivery_thread_.joinable()) delivery_thread_.join();
    backend.cluster_shutdown_workers();
}

ClusterScheduler::ClusterScheduler(ClusterServingRuntime& c)
    : ctx(c),
      backend(c.backend),
      ccaps(c.ccaps),
      arena(c.arena),
      world_size(c.world_size),
      throughput_profile(c.throughput_profile),
      slots_per_rank(c.slots_per_rank),
      dummy_slot(c.dummy_slot),
      gen_seq_cap(c.gen_seq_cap),
      seq_guard_cfg(c.seq_guard_cfg),
      pfx_pool(c.pfx_pool),
      pfx_disk(c.pfx_disk),
      radix_dir(c.radix_dir),
      pfx_shm_name(c.ccfg.prefix_shm_name),
      use_spec(c.use_spec),
      smart_dyn_k_mode(c.smart_dyn_k_mode),
      think_end_id(c.think_end_id),
      bos_id(c.bos_id),
      tp4(c.tp4),
      tp_sz(c.tp_sz),
      sched_world(c.sched_world),
      single_dp(c.single_dp),
      max_conc(c.max_conc),
      chunk_slice_toks(c.chunk_slice_toks),
      chunk_active_slice_toks(c.chunk_active_slice_toks),
      prefill_share_pct(c.prefill_share_pct),
      eff_coalesce_ms(c.eff_coalesce_ms),
      allow_dp_prefill(c.allow_dp_prefill),
      http_batch_prefill(c.http_batch_prefill),
      mtp_varlen(c.mtp_varlen),
      prompt_lookup_enabled(c.prompt_lookup_enabled),
      c1_t12_enabled(c.c1_t12_enabled),
      c1_t12_max_pos(c.c1_t12_max_pos),
      leviathan_draft(c.leviathan_draft),
      adaptive_spec(c.adaptive_spec),
      replay_tail(c.replay_tail) {
    snap_policy = c.ccfg.snap_policy;
    snap_policy.async_finalize = c.ccfg.prefix_async_snapshot;
    (void)PrefixSnapshotPolicy::parse_think_mode(c.ccfg.prefix_think_snapshot, snap_policy.think_mode);
    snap_policy.post_decode_enabled = c.ccfg.prefix_post_decode_snapshot;
    pfx_post_decode_en = snap_policy.post_decode_enabled;
    pfx_enabled = (radix_dir != nullptr) && radix_dir->enabled();

    srpt_cfg.bypass_max_delta = c.ccfg.prefill_bypass_max_delta;
    srpt_cfg.aging_sec = c.ccfg.prefill_aging_sec;
    srpt_cfg.max_bypasses_per_long = c.ccfg.prefill_bypass_quota;
    srpt_cfg.overdue_slice_patience = 8;

    batch_pf_max_len =
        std::min(std::max(0, srpt_cfg.bypass_max_delta), StepPlanRouter::kDpIsPrefillMaxDelta);
    router_topo = single_dp
                      ? StepPlanRouter::TopologyKind::SingleDp4c
                      : (ccaps.is_dp2_tp4 ? StepPlanRouter::TopologyKind::Dp2Tp4_8c
                                          : StepPlanRouter::TopologyKind::Dp8Ep8_8c);
    dp_vote_cfg = throughput_profile ? DpAllAnyVoteConfig::throughput_default()
                                     : DpAllAnyVoteConfig::interactive_default();

    const int init_share = std::clamp(
        (prefill_share_pct > 0) ? prefill_share_pct : 50,
        AdaptivePrefillShareController::kMinSharePct,
        AdaptivePrefillShareController::kMaxSharePct);
    cur_share_pct = init_share;
    ctx.adaptive_prefill_share_gauge.store(prefill_share_pct, std::memory_order_relaxed);
    ctx.admission_guard.share_ctl.cur_share_pct = init_share;

    max_dp_bucket = (slots_per_rank <= 1)    ? 1
                    : (slots_per_rank <= 2)  ? 2
                    : (slots_per_rank <= 4)  ? 4
                    : (slots_per_rank <= 8)  ? 8
                    : (slots_per_rank <= 16) ? 16
                    : (slots_per_rank <= 32) ? 32
                                             : 64;
    hbm_kv_watermark = ccaps.host_kv_offload
                           ? (int64_t(ccaps.host_kv_hbm_rows) * 2ll)
                           : (int64_t(ctx.eng_cfg.frontend.max_seq_len) * 3ll / 4ll);
    last_macro_slice_toks = (chunk_active_slice_toks > 0) ? chunk_active_slice_toks : 4096;
    dp_pick_cfg.enabled = c.ccfg.dp_length_aware;

    lazy_park_enabled = ccaps.kv_paged || ccaps.host_kv_offload;
    for (int r = 0; r < kClusterMaxRanks; ++r) {
        lazy_parks[r].init(slots_per_rank, throughput_profile);
    }

    // Phase 2 Layer-2 admission watermark (default conservativeness=1.0).
    watermark.set_conservativeness(1.0);

    if (prompt_lookup_enabled) super_lookup_pool.start();
    if (pfx_pool && pfx_pool->active()) {
        peer_mgr.init(ccaps.prefix_kv_layout, pfx_shm_name, c.ccfg.prefix_peer_shms,
                      c.ccfg.prefix_peer_auto);
    }
    if (pfx_enabled && pfx_pool && pfx_disk && snap_policy.async_finalize) {
        async_snap_worker.start(ccaps.prefix_kv_layout, pfx_pool, pfx_disk);
    }
    sync_radix_gauges();
}

void ClusterScheduler::run_hybrid_parallel_admit() {
    // 2-hyb. Multi-DP parallel private-slot (use_dummy=false) Hybrid ActivePrefill admission:
    // up to 1 private-slot Hybrid ActivePrefill per DP rank while active decode streams run.
    // Unified behind SRPT ordering + evaluate_unified_admission() (OOM cooldown + AdmissionWatermark + AdmissionGuard).
    if (single_dp || !ctx.hybrid_batch_enabled || !use_spec || !ccaps.supports_hybrid_step ||
        !any_active_prefill() || any_dummy_active_prefill() || active_count <= 0 ||
        count_active_prefills() >= sched_world || ctx.stop_sched.load(std::memory_order_acquire)) {
        return;
    }
    uint64_t hyb_adm_est_priv[kClusterMaxRanks]{};
    for (int ar = 0; ar < sched_world; ++ar) {
        for (int as = 0; as < slots_per_rank; ++as) {
            if (slots[ar][as]) hyb_adm_est_priv[ar] += slots[ar][as]->kv_est_private_bytes;
        }
        if (active_prefills[size_t(ar)]) {
            hyb_adm_est_priv[ar] += active_prefills[size_t(ar)]->req->kv_est_private_bytes;
        }
    }
    const auto hyb_now = std::chrono::steady_clock::now();
    const int hyb_lin_cap = ccaps.decode_linear_token_cap;
    const int hyb_stage_cap = (!tp4) ? live_kv_budget().stage_max_seq : 0;
    for (int rk_step = 0; rk_step < sched_world; ++rk_step) {
        if (count_active_prefills() >= sched_world || active_count + count_active_prefills() >= max_conc) {
            break;
        }
        const int rr = (dp_rr_cursor + rk_step) % sched_world;
        if (active_prefills[size_t(rr)] || rank_load[rr] >= slots_per_rank) continue;
        std::shared_ptr<ClusterRequestState> pick_req;
        {
            // SRPT selection (aging-protected shortest remaining prompt first, matching main admit).
            std::lock_guard lk(ctx.q_mu);
            auto best_it = ctx.pending_q.end();
            bool best_aged = false;
            size_t best_len = std::numeric_limits<size_t>::max();
            for (auto it = ctx.pending_q.begin(); it != ctx.pending_q.end(); ++it) {
                auto& pr = *it;
                if (!pr || pr->cancelled.load(std::memory_order_acquire)) continue;
                if (pr->req_prompt_logprobs >= 0 || req_has_vl(*pr)) {
                    continue;
                }
                const size_t pln = pr->prompt_ids.size();
                if (pln == 0 || int(pln) <= batch_pf_max_len ||
                    int(pln) + ccaps.verify_block_k > gen_seq_cap) {
                    continue;
                }
                if (ccaps.host_kv_offload && int(pln) > hyb_lin_cap &&
                    int(pln) > hyb_stage_cap) {
                    continue;
                }
                const double waited_s = std::chrono::duration<double>(hyb_now - pr->t_enqueued).count();
                const bool aged = (srpt_cfg.aging_sec > 0.0 && waited_s >= srpt_cfg.aging_sec);
                const bool better = (best_it == ctx.pending_q.end()) ||
                                    (aged && !best_aged) ||
                                    (aged == best_aged && pln < best_len);
                if (better) {
                    best_it = it;
                    best_aged = aged;
                    best_len = pln;
                }
            }
            if (best_it != ctx.pending_q.end()) {
                pick_req = std::move(*best_it);
                ctx.pending_q.erase(best_it);
                ctx.pending_gauge.store(int(ctx.pending_q.size()), std::memory_order_relaxed);
            }
        }
        if (!pick_req) break;
        auto requeue_hyb = [&](std::shared_ptr<ClusterRequestState>&& rb) {
            std::lock_guard lk(ctx.q_mu);
            ctx.pending_q.push_front(std::move(rb));
            ctx.pending_gauge.store(int(ctx.pending_q.size()), std::memory_order_relaxed);
        };
        const size_t plen = pick_req->prompt_ids.size();
        const int64_t inc_toks = int64_t(plen);
        KvBudgetInfo live_b = live_kv_budget();
        const int target_total = DecodeReservePolicy::target_total_tokens(
            int(plen), pick_req->max_tokens, gen_seq_cap);
        const int est_total = DecodeReservePolicy::initial_reserve_tokens(
            int(plen), pick_req->max_tokens, gen_seq_cap,
            ccaps.kv_paged ? live_b.total_frames : 0);
        if (ccaps.kv_paged && live_b.total_frames > 0 && est_total <= 0) {
            pick_req->push_token(-1, true, "length");
            continue;
        }
        const int need_pages = KvGeometry::pages_for_tokens(est_total);
        const uint64_t est_priv_b = uint64_t(std::max(0, est_total)) * 720ull;
        const int st_frames_rr =
            (ccaps.kv_paged && ccaps.host_kv_offload &&
             int(plen) > hyb_lin_cap && live_b.stage_max_seq >= int(plen))
                ? KvGeometry::stage_frames_for(int(plen))
                : 0;
        if (lazy_park_enabled) {
            (void)reclaim_parked_for(rr, /*need_slots=*/1, need_pages, est_priv_b,
                                     /*need_stage_frames=*/st_frames_rr, mono_now_ns(),
                                     /*protect_slot=*/-1, /*stage_need_includes_pages=*/true);
            live_b = live_kv_budget();
        }
        {
            UnifiedAdmitInput uin;
            uin.target_r = rr;
            uin.delta_pages = need_pages;
            uin.delta_host_bytes = est_priv_b;
            uin.active_est_priv = hyb_adm_est_priv[rr];
            uin.batch_est_priv = 0ull;
            uin.prompt_len = int(plen);
            uin.waited_sec = std::chrono::duration<double>(hyb_now - pick_req->t_enqueued).count();
            uin.is_first_when_idle = false;
            uin.is_overdue = (srpt_cfg.aging_sec > 0.0 && uin.waited_sec >= srpt_cfg.aging_sec);
            uin.protect_slot = -1;
            if (evaluate_unified_admission(uin, live_b) != AdmissionGuard::AdmissionVerdict::Admit) {
                requeue_hyb(std::move(pick_req));
                continue;
            }
        }
        if (pick_req->guided_orig_prompt_len == 0) {
            pick_req->guided_orig_prompt_len = (pick_req->orig_prompt_tokens > 0)
                                                   ? size_t(pick_req->orig_prompt_tokens)
                                                   : pick_req->prompt_ids.size();
        }
        int s = -1;
        if (lazy_park_enabled) {
            int disp_src = -1, disp_dst = -1;
            s = lazy_parks[size_t(rr)].find_slot_for_new_active(
                pinned_prefill_slot_for(rr), disp_src, disp_dst);
            if (s >= 0 && disp_src >= 0 && disp_dst >= 0) {
                displace_parked_to_free(rr, disp_src, disp_dst, mono_now_ns());
            }
        } else {
            for (int cand_s = 0; cand_s < slots_per_rank; ++cand_s) {
                if (!slots[rr][cand_s] && !reserved_mask[rr][cand_s] &&
                    cand_s != pinned_prefill_slot_for(rr)) {
                    s = cand_s;
                    break;
                }
            }
        }
        if (s < 0) {
            requeue_hyb(std::move(pick_req));
            continue;
        }
        if (ccaps.kv_paged) {
            auto& so = begin_frame(g2m::StepFrameKind::KvReserve).body.slot_op;
            so.target_rank = rr;
            so.slot_a = s;
            so.reserve_tokens = est_total;
            const StepFrameResult kres = submit_frame_capture();
            bool all_ok = true;
            for (int wr = rr * tp_sz; wr < std::min(world_size, (rr + 1) * tp_sz); ++wr) {
                if (!kres.res_ok[wr]) { all_ok = false; break; }
            }
            if (!all_ok) {
                auto& rso = begin_frame(g2m::StepFrameKind::SlotRelease).body.slot_op;
                rso.target_rank = rr;
                rso.slot_a = s;
                submit_frame();
                ctx.admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
                requeue_hyb(std::move(pick_req));
                continue;
            }
            pick_req->kv_reserved_pages = need_pages;
        }
        if (lazy_park_enabled) {
            lazy_parks[size_t(rr)].mark_active(s, mono_now_ns());
            sync_park_gauges();
        }
        bump_slot_generation(rr, s);
        if (ctx.cb_cfg.enabled) {
            pick_req->cb.init(ctx.cb_cfg, pick_req->id);
            pick_req->cb_tokens.clear();
        }
        pick_req->kv_reserved_tokens = est_total;
        pick_req->kv_target_total_tokens = target_total;
        pick_req->kv_est_private_bytes = est_priv_b;
        hyb_adm_est_priv[rr] += est_priv_b;
        reserved_mask[rr][s] = true;
        ++rank_load[rr];
        rank_kv_tokens[rr] += inc_toks;
        pick_req->kv_tokens_accounted = inc_toks;
        pick_req->record_queue_wait_at(std::chrono::steady_clock::now());
        auto& ap_new = active_prefills[size_t(rr)];
        ap_new = std::make_unique<ClusterActivePrefill>();
        ap_new->r = rr;
        ap_new->s = s;
        ap_new->req = pick_req;
        ap_new->total = int(plen);
        ap_new->use_dummy = false;
        ap_new->off = 0;
        ap_new->replay_min_pos = 0;
        ap_new->need_reset = true; ap_new->hist_seeded = true; ap_new->rpc_tokens_dirty = true;
        pick_req->cache_source.store(uint8_t(PromptCacheSource::None), std::memory_order_relaxed);
        pick_req->restore_us.store(0ull, std::memory_order_relaxed);
        pick_req->stage_upload_us.store(0ull, std::memory_order_relaxed);
        pick_req->tail_prefill_us.store(0ull, std::memory_order_relaxed);
        pick_req->prefill_stage_used.store(false, std::memory_order_relaxed);

        if (pfx_enabled && plen <= size_t(kClusterMaxDpPfTokens)) {
            auto rhit = radix_dir->find_best(pick_req->prompt_ids, replay_tail, nullptr);
            if (!rhit.evicted_slots.empty()) dispatch_local_evicts(rhit.evicted_slots);
            sync_radix_gauges();
            if (rhit.found && rhit.prefix_len > 0 && rhit.prefix_len < int(plen)) {
                const auto t_rst0 = std::chrono::steady_clock::now();
                if (ccaps.host_kv_offload && rhit.ckpt_id != 0) {
                    pick_req->prefix_lease_id = radix_dir->acquire_lease_for_ckpt(rhit.ckpt_id);
                    sync_radix_gauges();
                }
                if (rhit.ckpt_id != 0) update_req_radix_pin(pick_req, rhit.ckpt_id, /*running=*/true);
                std::memcpy(arena->dp_pf_tokens[0], pick_req->prompt_ids.data(),
                            plen * sizeof(int32_t));
                {
                    auto& sp = begin_frame(g2m::StepFrameKind::SlotPrepare).body.pf_slice;
                    sp.target_rank = rr;
                    sp.target_slot = s;
                    sp.use_dp_buf = 1;
                    sp.n_tokens = rhit.prefix_len;
                    sp.guided_bind = 1;
                    sp.guided_len = 0;
                    sp.guided_need_tok0 = 0;
                    submit_frame();
                }
                auto& px = begin_frame(g2m::StepFrameKind::PrefixLoad).body.prefix;
                px.use_radix = 1; px.shm_share = 1;
                px.slot = s; px.owner_rank = rr;
                px.len = rhit.prefix_len; px.replay_min_pos = rhit.replay_min_pos;
                px.full_40l = rhit.full_40l ? 1 : 0; px.first_block = 0;
                px.num_blocks = int32_t(rhit.block_slots.size());
                px.ckpt_slot = rhit.ckpt_slot; px.ckpt_bytes = rhit.ckpt_bytes;
                for (size_t b = 0; b < rhit.block_slots.size(); ++b) {
                    arena->pfx_block_slots[b] = rhit.block_slots[b];
                }
                const StepFrameResult px_res = submit_frame_capture();
                if (px_res.pfx_load_ok != 0) {
                    const uint64_t rst_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t_rst0).count());
                    ap_new->off = rhit.prefix_len;
                    ap_new->replay_min_pos = rhit.replay_min_pos;
                    ap_new->need_reset = false;
                    ap_new->hist_seeded = true;
                    pick_req->cached_prompt_tokens.store(ap_new->off, std::memory_order_relaxed);
                    pick_req->cache_source.store(uint8_t(PromptCacheSource::Radix),
                                                 std::memory_order_relaxed);
                    pick_req->restore_us.store(rst_us, std::memory_order_relaxed);
                    ctx.pfx_last_restore_us_gauge.store(rst_us, std::memory_order_relaxed);
                    ctx.pfx_total_restore_us_gauge.fetch_add(rst_us, std::memory_order_relaxed);
                    ctx.pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
                    ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                    ctx.pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                    ctx.pfx_saved_toks_gauge.fetch_add(uint64_t(ap_new->off), std::memory_order_relaxed);
                } else {
                    if (pick_req->prefix_lease_id != 0) {
                        radix_dir->release_lease(pick_req->prefix_lease_id);
                        pick_req->prefix_lease_id = 0;
                        sync_radix_gauges();
                    }
                    update_req_radix_pin(pick_req, 0, /*running=*/true);
                    ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                    ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
            }
        } else if (pfx_enabled) {
            ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
            ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
        }
        ap_new->initial_off = ap_new->off;
        ap_new->save_points =
            build_save_points(pick_req->prompt_ids, ap_new->total, ap_new->off, &ap_new->interior_pos);
        dp_rr_cursor = (rr + 1) % sched_world;
    }
    sync_prefill_gauges();
}

void ClusterScheduler::run_loop() {
    round_deliveries.reserve(64);
    for (;;) {
        ++step_seq;
        if (!wait_idle_and_audit()) break;
        if (ctx.stop_sched.load(std::memory_order_acquire)) break;
        if (ctx.ccfg.vision_drain_fn) {
            ctx.ccfg.vision_drain_fn(active_count > 0, any_active_prefill(), /*last_itl_ms=*/0.0);
        }

        tick_park_and_migrate();
        run_dp_vote_round1();
        while (!any_active_prefill() && dp_vote_r1_pass &&
               !ctx.stop_sched.load(std::memory_order_acquire)) {
            std::vector<ClusterPlaced> placed = run_srpt_admit_and_place();
            if (placed.empty()) break;
            run_section2_and_dp_waves(placed);
            break;  // run at least one prefill slice or decode step before re-admitting
        }
        commit_dp_vote_round2();
        run_hybrid_parallel_admit();
        run_hol_bypass();

        bool coex_allow_hybrid = false;
        std::array<bool, kClusterMaxRanks> ap_deferred_to_hybrid{};
        run_active_prefill_step(coex_allow_hybrid, ap_deferred_to_hybrid);
        sync_kv_tokens_gauge();
        if (active_count == 0) {
            maybe_reset_cl1_idle();
            continue;
        }
        run_decode_step(coex_allow_hybrid, ap_deferred_to_hybrid);
        maybe_reset_cl1_idle();

        if (ctx.stop_sched.load(std::memory_order_acquire)) break;
    }

    drain_async_snapshots(/*shutdown_mode=*/true);
    for (int r = 0; r < sched_world; ++r) {
        for (int s = 0; s < slots_per_rank; ++s) {
            if (lazy_park_enabled && lazy_parks[r].phase(s) != SlotPhase::Free) {
                release_parked_slot_hard(r, s, /*count_eviction=*/false);
            }
        }
    }
    peer_mgr.shutdown();
    super_lookup_pool.stop();
    abort_pending_on_shutdown();
}

void run_cluster_scheduler_loop(ClusterServingRuntime& ctx) {
    ClusterScheduler core(ctx);
    core.run_loop();
}

}  // namespace g2m
