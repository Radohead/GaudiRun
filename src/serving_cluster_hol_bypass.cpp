// SPDX-License-Identifier: Apache-2.0
// ClusterScheduler module: Section 2a HoL bypass while ActivePrefill(s) are in flight.
// Zero CMD_* / rpc->cmd tokens; every dispatch uses StepFrameControl via begin_frame() + submit_frame().
#include "serving_cluster_core.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace g2m {

namespace {

bool stage_bp_tokens_and_guided(ClusterScheduler& sc, const std::shared_ptr<ClusterRequestState>& r_ptr,
                                bool bind_guided, g2m::PrefillSlicePayload& pf) {
    const size_t n_tok = r_ptr->prompt_ids.size();
    const bool use_dp = (n_tok <= size_t(kClusterMaxDpPfTokens));
    const size_t glen =
        bind_guided ? std::min(r_ptr->guided_wire_spec.size(), kClusterMaxGuidedSpecBytes) : 0u;
    const uint8_t gtok0 = (glen > 0 && r_ptr->guided_need_tok0) ? uint8_t{1} : uint8_t{0};
    pf.use_dp_buf = use_dp ? 1 : 0;
    pf.guided_bind = bind_guided ? 1 : 0;
    pf.guided_len = int32_t(glen);
    pf.guided_need_tok0 = gtok0;
    pf.guided_replay_start = ClusterScheduler::guided_replay_start_for(r_ptr);
    if (use_dp) {
        std::memcpy(sc.arena->dp_pf_tokens[0], r_ptr->prompt_ids.data(),
                    n_tok * sizeof(int32_t));
        if (glen > 0) {
            std::memcpy(sc.arena->dp_pf_guided_spec[0], r_ptr->guided_wire_spec.data(), glen);
        }
    } else {
        std::memcpy(sc.arena->pf_tokens, r_ptr->prompt_ids.data(), n_tok * sizeof(int32_t));
        for (int rr = 0; rr < sc.sched_world; ++rr) {
            if (sc.active_prefills[size_t(rr)]) {
                sc.active_prefills[size_t(rr)]->rpc_tokens_dirty = true;
            }
        }
        if (glen > 0) {
            std::memcpy(sc.arena->pf_guided_spec, r_ptr->guided_wire_spec.data(), glen);
        }
    }
    return use_dp;
}

void fill_bp_guided_only(ClusterScheduler& sc, const std::shared_ptr<ClusterRequestState>& r_ptr,
                         bool use_dp, g2m::PrefillSlicePayload& pf) {
    const size_t glen = std::min(r_ptr->guided_wire_spec.size(), kClusterMaxGuidedSpecBytes);
    const uint8_t gtok0 = (glen > 0 && r_ptr->guided_need_tok0) ? uint8_t{1} : uint8_t{0};
    pf.use_dp_buf = use_dp ? 1 : 0;
    pf.guided_bind = 1;
    pf.guided_len = int32_t(glen);
    pf.guided_need_tok0 = gtok0;
    pf.guided_replay_start = ClusterScheduler::guided_replay_start_for(r_ptr);
    if (glen > 0) {
        char* dst = use_dp ? sc.arena->dp_pf_guided_spec[0] : sc.arena->pf_guided_spec;
        std::memcpy(dst, r_ptr->guided_wire_spec.data(), glen);
    }
}

bool reserve_slot_kv(ClusterScheduler& sc, int r, int s, int est_total, bool release_on_fail) {
    if (!sc.ccaps.kv_paged) return true;
    auto& fc = sc.begin_frame(g2m::StepFrameKind::KvReserve);
    fc.body.slot_op.target_rank = sc.single_dp ? -1 : r;
    fc.body.slot_op.slot_a = s;
    fc.body.slot_op.reserve_tokens = est_total;
    const g2m::StepFrameResult frame_res = sc.submit_frame_capture();
    const int wr_end = std::min(sc.world_size, (r + 1) * sc.tp_sz);
    for (int wr = r * sc.tp_sz; wr < wr_end; ++wr) {
        if (!frame_res.res_ok[wr]) {
            if (release_on_fail) {
                auto& rfc = sc.begin_frame(g2m::StepFrameKind::SlotRelease);
                rfc.body.slot_op.target_rank = sc.single_dp ? -1 : r;
                rfc.body.slot_op.slot_a = s;
                sc.submit_frame();
            }
            return false;
        }
    }
    return true;
}

void exec_bp_oneshot_slice(ClusterScheduler& sc, int r, int s,
                           const std::shared_ptr<ClusterRequestState>& req, int start_off,
                           int replay_min_pos, bool reset_slot, bool stage_tokens,
                           bool use_dp_preset, uint8_t cache_src, int cached_len,
                           bool record_wait) {
    const size_t plen = req->prompt_ids.size();
    auto& fc = sc.begin_frame(g2m::StepFrameKind::PrefillSlice);
    auto& pf = fc.body.pf_slice;
    pf.vl_span_cnt = 0;
    pf.target_rank = r;
    pf.target_slot = s;
    pf.n_tokens = int32_t(plen);
    if (stage_tokens) {
        (void)stage_bp_tokens_and_guided(sc, req, /*bind_guided=*/true, pf);
    } else {
        fill_bp_guided_only(sc, req, use_dp_preset, pf);
    }
    pf.replicate_slot0 = 0;
    pf.want_prompt_logprobs = 0;
    pf.use_dummy = 0;
    pf.start_off = start_off;
    pf.end_off = int32_t(plen);
    pf.replay_min_pos = replay_min_pos;
    pf.reset_slot = reset_slot ? 1 : 0;
    pf.is_final_slice = 1;
    pf.interior_cnt = 0;
    pf.sp = req->sp;
    pf.sp.seed = req->next_seed();
    const auto t_pf0 = std::chrono::steady_clock::now();
    if (record_wait) req->record_queue_wait_at(t_pf0);
    const g2m::StepFrameResult frame_res = sc.submit_frame_capture();
    const uint64_t pf_wall_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - t_pf0).count());
    sc.charge_pf_stolen(pf_wall_us, req.get());
    const uint64_t up_us = frame_res.pf_stage_upload_us;
    req->cache_source.store(cache_src, std::memory_order_relaxed);
    if (cached_len >= 0) req->cached_prompt_tokens.store(cached_len, std::memory_order_relaxed);
    req->stage_upload_us.store(up_us, std::memory_order_relaxed);
    req->tail_prefill_us.store((pf_wall_us > up_us) ? (pf_wall_us - up_us) : 0ull,
                               std::memory_order_relaxed);
    req->prefill_stage_used.store(frame_res.pf_stage_used != 0, std::memory_order_relaxed);
    req->prefilling = false;
    req->pf_off = int(plen);
    req->pf_need_reset = false;
    req->pos = int(plen);
    req->replay_min_pos = frame_res.out_rmin[r][s];
    req->c1_replicated = false;
    sc.slots[r][s] = req;
    ++sc.active_count;
    sc.ctx.active_gauge.store(sc.active_count, std::memory_order_relaxed);
    if (sc.deliver_first_token(r, s, frame_res.out_tokens[r][s],
                               frame_res.out_logprobs[r][s], /*defer_free=*/false)) {
        sc.free_slot(r, s, /*allow_post_decode=*/false);
    }
}

void exec_bp_slot_prepare(ClusterScheduler& sc, int r, int s,
                          const std::shared_ptr<ClusterRequestState>& req,
                          bool reset_slot, int start_off) {
    auto& fc = sc.begin_frame(g2m::StepFrameKind::SlotPrepare);
    auto& pf = fc.body.pf_slice;
    pf.target_rank = sc.single_dp ? -1 : r;
    pf.target_slot = s;
    pf.reset_slot = reset_slot ? 1 : 0;
    pf.start_off = start_off;
    pf.n_tokens = int32_t(req->prompt_ids.size());
    (void)stage_bp_tokens_and_guided(sc, req, /*bind_guided=*/true, pf);
    sc.submit_frame();
}

}  // namespace

void ClusterScheduler::run_hol_bypass() {
    if (!any_active_prefill() || !http_batch_prefill || srpt_cfg.bypass_max_delta <= 0) return;
    const int avail_bypass = std::max(0, max_conc - active_count - 1);
    if (avail_bypass <= 0) return;

    std::vector<std::shared_ptr<ClusterRequestState>> snap;
    {
        std::lock_guard lk(ctx.q_mu);
        if (!ctx.pending_q.empty()) {
            snap.reserve(ctx.pending_q.size());
            for (const auto& r : ctx.pending_q) {
                if (r && !r->cancelled.load(std::memory_order_acquire)) snap.push_back(r);
            }
        }
    }
    if (snap.empty()) return;

    const auto bp_now = std::chrono::steady_clock::now();
    ClusterActivePrefill* const first_ap = first_active_prefill();
    const uint64_t ap_id = first_ap ? first_ap->req->id : 0ull;
    bool ap_overdue = false;
    int max_bp_since_slice = 0;
    for (int rr = 0; rr < sched_world; ++rr) {
        if (!active_prefills[size_t(rr)]) continue;
        const double waited_rr = std::chrono::duration<double>(
            bp_now - active_prefills[size_t(rr)]->req->t_enqueued).count();
        if (srpt_cfg.aging_sec > 0.0 && waited_rr >= srpt_cfg.aging_sec) ap_overdue = true;
        if (active_prefills[size_t(rr)]->bypasses_since_slice > max_bp_since_slice) {
            max_bp_since_slice = active_prefills[size_t(rr)]->bypasses_since_slice;
        }
    }

    std::vector<PrefillCandidate> bcands;
    bcands.reserve(snap.size());
    for (size_t i = 0; i < snap.size(); ++i) {
        const auto& req = snap[i];
        const size_t plen = req->prompt_ids.size();
        const bool skip_ap = (req->hol_bypass_skip_ap_id == ap_id);
        int best_hit = 0;
        if (!skip_ap && req->req_prompt_logprobs < 0 && !req_has_vl(*req) && plen > 0) {
            if (pfx_enabled) best_hit = std::max(best_hit, probe_hit_len(req->prompt_ids));
            if (lazy_park_enabled) {
                for (int rr = 0; rr < sched_world; ++rr) {
                    const auto pm = lazy_parks[size_t(rr)].find_best_resume(
                        req->prompt_ids, pinned_prefill_slot_for(rr), nullptr);
                    if (pm.found && pm.resume_pos > best_hit) best_hit = pm.resume_pos;
                }
            }
        }
        PrefillCandidate c;
        c.index = i;
        c.enqueue_seq = req->id;
        c.prompt_len = int(plen);
        c.cached_prefix_len = best_hit;
        c.waited_sec = std::chrono::duration<double>(bp_now - req->t_enqueued).count();
        c.passed_over_count = req->srpt_passed_over;
        c.cancelled = req->cancelled.load(std::memory_order_acquire);
        c.has_prompt_logprobs = (req->req_prompt_logprobs >= 0);
        c.has_vl_spans = req_has_vl(*req);
        c.has_valid_cache_hit = (best_hit > 0);
        c.fits_seq_cap = (plen > 0) && (int(plen) + ccaps.verify_block_k <= gen_seq_cap);
        c.admission_ok = !skip_ap;
        bcands.push_back(c);
    }
    const auto bplan = PrefillSrptPolicy::select_hol_bypasses(
        bcands, srpt_cfg, avail_bypass, max_bp_since_slice, ap_overdue, false);
    if (bplan.selected_indices.empty()) return;

    uint64_t active_est_priv_r[kClusterMaxRanks]{};
    for (int ar = 0; ar < sched_world; ++ar) {
        for (int as = 0; as < slots_per_rank; ++as) {
            if (slots[ar][as]) active_est_priv_r[ar] += slots[ar][as]->kv_est_private_bytes;
        }
        if (active_prefills[size_t(ar)]) {
            active_est_priv_r[ar] += active_prefills[size_t(ar)]->req->kv_est_private_bytes;
        }
    }

    auto requeue_bp = [&](std::shared_ptr<ClusterRequestState>&& r_back) {
        std::lock_guard lk(ctx.q_mu);
        ctx.pending_q.push_front(std::move(r_back));
        ctx.pending_gauge.store(int(ctx.pending_q.size()), std::memory_order_relaxed);
    };

    uint64_t max_bypass_admitted_id = 0;
    bool any_bp_admitted = false;
    const int bp_lin_cap = ccaps.decode_linear_token_cap;

    for (size_t si : bplan.selected_indices) {
        if (active_count + 1 >= max_conc) break;
        auto target_req = snap[si];
        bool popped = false;
        {
            std::lock_guard lk(ctx.q_mu);
            for (auto it = ctx.pending_q.begin(); it != ctx.pending_q.end(); ++it) {
                if (*it == target_req) {
                    ctx.pending_q.erase(it);
                    popped = true;
                    break;
                }
            }
            ctx.pending_gauge.store(int(ctx.pending_q.size()), std::memory_order_relaxed);
        }
        if (!popped || target_req->cancelled.load(std::memory_order_acquire)) continue;

        const size_t plen = target_req->prompt_ids.size();
        const int64_t inc_toks = int64_t(plen);
        KvBudgetInfo live_b = live_kv_budget();
        const int target_total =
            DecodeReservePolicy::target_total_tokens(int(plen), target_req->max_tokens, gen_seq_cap);
        const int est_total = DecodeReservePolicy::initial_reserve_tokens(
            int(plen), target_req->max_tokens, gen_seq_cap,
            ccaps.kv_paged ? live_b.total_frames : 0);
        if (ccaps.kv_paged && live_b.total_frames > 0 && est_total <= 0) {
            target_req->push_token(-1, true, "length");
            continue;
        }
        const int need_pages = KvGeometry::pages_for_tokens(est_total);
        const int rad_probe = pfx_enabled ? probe_hit_len(target_req->prompt_ids) : 0;

        ParkResumeMatch pm;
        int pm_r = 0;
        if (lazy_park_enabled) {
            for (int rr = 0; rr < sched_world; ++rr) {
                const auto cand = lazy_parks[size_t(rr)].find_best_resume(
                    target_req->prompt_ids, pinned_prefill_slot_for(rr), nullptr);
                if (cand.found && (!pm.found || cand.resume_pos > pm.resume_pos)) {
                    pm = cand;
                    pm_r = rr;
                }
            }
        }
        const bool park_delta_ok =
            pm.found && pm.resume_pos > 0 && pm.resume_pos < int(plen) &&
            (int(plen) - pm.resume_pos) <= srpt_cfg.bypass_max_delta;
        const bool avoid_multi_dp_park = BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
            single_dp, ccaps.host_kv_offload, park_delta_ok, int(plen), pm.resume_pos,
            rad_probe, bp_lin_cap, PrefixKvLayout::kBlockTokens);
        bool use_park_resume = park_delta_ok && (pm.resume_pos >= rad_probe) && !avoid_multi_dp_park;
        if (use_park_resume) {
            const auto& pmeta = lazy_parks[size_t(pm_r)].slot_meta(pm.slot);
            if (pmeta.replay_min_pos != 0 && (pm.resume_pos - pmeta.replay_min_pos) < 128) {
                use_park_resume = false;
            }
        }

        const bool can_direct_slice_bp = single_dp && (bp_lin_cap <= 0 || int(plen) <= bp_lin_cap);
        PrefixRadixDir::MatchResult radix_hit;
        bool use_radix_bp = false;
        if (!use_park_resume && rad_probe > 0 && pfx_enabled && radix_dir) {
            radix_hit = radix_dir->find_best(target_req->prompt_ids, replay_tail, nullptr);
            if (!radix_hit.evicted_slots.empty()) dispatch_local_evicts(radix_hit.evicted_slots);
            sync_radix_gauges();
            use_radix_bp =
                radix_hit.found && (radix_hit.full_40l || can_direct_slice_bp) &&
                radix_hit.ckpt_slot >= 0 && radix_hit.ckpt_bytes > 0 &&
                !radix_hit.block_slots.empty() && radix_hit.prefix_len > 0 &&
                radix_hit.prefix_len < int(plen) &&
                (int(plen) - radix_hit.prefix_len) <= srpt_cfg.bypass_max_delta &&
                (!radix_hit.full_40l || radix_hit.replay_min_pos == 0 ||
                 (radix_hit.prefix_len - radix_hit.replay_min_pos) >= 128);
        }
        const bool use_cold_bp =
            !use_park_resume && !use_radix_bp && (plen <= size_t(srpt_cfg.bypass_max_delta));
        if (!use_park_resume && !use_radix_bp && !use_cold_bp) {
            target_req->hol_bypass_skip_ap_id = ap_id;
            requeue_bp(std::move(target_req));
            continue;
        }

        StepPlanRouter::StepRouteInput bp_rin;
        bp_rin.prompt_len = int(plen);
        bp_rin.cached_len =
            use_park_resume ? pm.resume_pos : (use_radix_bp ? radix_hit.prefix_len : 0);
        bp_rin.decode_linear_cap = bp_lin_cap;
        bp_rin.stage_max_seq = live_b.stage_max_seq;
        bp_rin.has_stage = (live_b.stage_max_seq > 0);
        bp_rin.source = use_park_resume
                            ? StepPlanRouter::PrefillSource::Parked
                            : (use_radix_bp ? (radix_hit.full_40l
                                                   ? StepPlanRouter::PrefillSource::RadixFull40L
                                                   : StepPlanRouter::PrefillSource::RadixPartial)
                                            : StepPlanRouter::PrefillSource::Cold);
        bp_rin.active_decode = active_count;
        bp_rin.topology = router_topo;
        bp_rin.active_prefill_busy = true;
        bp_rin.est_itl_headroom_ms = std::max(0.0, 200.0 - last_decode_step_ms);
        const auto bp_rdec = StepPlanRouter::route(bp_rin);
        if (bp_rdec.action != StepPlanRouter::StepRouteAction::DpIsPrefillMicro &&
            bp_rdec.action != StepPlanRouter::StepRouteAction::OneShotPrefillSlice) {
            if (bp_rdec.set_hol_bypass_skip_ap ||
                bp_rdec.action == StepPlanRouter::StepRouteAction::RejectBackToQueueSkipAp) {
                target_req->hol_bypass_skip_ap_id = ap_id;
            }
            requeue_bp(std::move(target_req));
            continue;
        }
        const bool bp_oneshot =
            (bp_rdec.action == StepPlanRouter::StepRouteAction::OneShotPrefillSlice);
        const int bp_delta = int(plen) - bp_rin.cached_len;
        if (!bp_oneshot && bp_delta > batch_pf_max_len) {
            target_req->hol_bypass_skip_ap_id = ap_id;
            requeue_bp(std::move(target_req));
            continue;
        }

        const int hit_eff = bp_rin.cached_len;
        const uint64_t est_priv_b = uint64_t(std::max(0, est_total - hit_eff)) * 720ull;
        int target_r = -1;
        if (use_park_resume) {
            target_r = pm_r;
        } else if (sched_world <= 1) {
            target_r = (rank_load[0] < slots_per_rank) ? 0 : -1;
        } else {
            const int64_t req_wait_ms = std::max<int64_t>(
                0, std::chrono::duration_cast<std::chrono::milliseconds>(
                       std::chrono::steady_clock::now() - target_req->t_enqueued).count());
            target_r = pick_dp_rank_policy(inc_toks, need_pages, est_priv_b,
                                           live_b.host_private_budget_bytes, req_wait_ms,
                                           nullptr, nullptr);
        }
        if (target_r < 0) {
            requeue_bp(std::move(target_req));
            continue;
        }

        const int protect_slot = use_park_resume ? pm.slot : -1;
        const int delta_pages =
            use_park_resume
                ? std::max(0, need_pages - lazy_parks[size_t(target_r)].slot_meta(pm.slot).pages_reserved)
                : need_pages;
        const uint64_t delta_host_bytes =
            use_park_resume ? uint64_t(std::max(0, est_total - pm.committed_len)) * 720ull
                            : est_priv_b;
        if (lazy_park_enabled) {
            const int ev_cnt = reclaim_parked_for(
                target_r, use_park_resume ? 0 : 1, delta_pages, delta_host_bytes, 0, mono_now_ns(),
                protect_slot, true);
            if (ev_cnt > 0) live_b = live_kv_budget();
        }
        // Unified admission guard (OOM cooldown + KV watermark + AdmissionWatermark + AdmissionGuard).
        {
            UnifiedAdmitInput uin;
            uin.target_r = target_r;
            uin.delta_pages = delta_pages;
            uin.delta_host_bytes = delta_host_bytes;
            uin.active_est_priv = active_est_priv_r[target_r];
            uin.batch_est_priv = 0ull;
            uin.prompt_len = std::max(0, int(plen) - hit_eff);
            uin.waited_sec = std::chrono::duration<double>(bp_now - target_req->t_enqueued).count();
            uin.is_first_when_idle = false;
            uin.is_overdue = (srpt_cfg.aging_sec > 0.0 && uin.waited_sec >= srpt_cfg.aging_sec);
            uin.protect_slot = protect_slot;
            if (evaluate_unified_admission(uin, live_b) != AdmissionGuard::AdmissionVerdict::Admit) {
                requeue_bp(std::move(target_req));
                continue;
            }
        }
        if (target_req->guided_orig_prompt_len == 0) {
            target_req->guided_orig_prompt_len = (target_req->orig_prompt_tokens > 0)
                                                     ? size_t(target_req->orig_prompt_tokens)
                                                     : target_req->prompt_ids.size();
        }
        if (ccaps.kv_paged &&
            KvGeometry::pages_for_tokens(int(plen) + ccaps.verify_block_k) > need_pages) {
            target_req->hol_bypass_skip_ap_id = ap_id;
            requeue_bp(std::move(target_req));
            continue;
        }

        int r = target_r;
        int s = -1;
        target_req->assigned_dp_rank.store(r, std::memory_order_relaxed);

        if (use_park_resume) {
            s = pm.slot;
            if (!reserve_slot_kv(*this, r, s, est_total, /*release_on_fail=*/false)) {
                (void)reserve_slot_kv(*this, r, s, pm.committed_len, /*release_on_fail=*/false);
                ctx.admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
                requeue_bp(std::move(target_req));
                continue;
            }
            target_req->kv_reserved_pages = ccaps.kv_paged ? need_pages : 0;
            target_req->kv_reserved_tokens = est_total;
            target_req->kv_target_total_tokens = target_total;
            ParkedSlotMeta taken = lazy_parks[size_t(r)].take_for_resume(s, mono_now_ns());
            target_req->prefix_lease_id = taken.prefix_lease_id;
            target_req->prefix_pin_id = taken.prefix_pin_id;
            target_req->prefix_pin_owner_id = taken.prefix_pin_owner_id;
            if (target_req->prefix_pin_id != 0 && radix_dir) {
                if (!radix_dir->set_pin_running(target_req->prefix_pin_owner_id,
                                               target_req->prefix_pin_id, true)) {
                    target_req->prefix_pin_id = 0;
                    target_req->prefix_pin_owner_id = 0;
                }
                sync_radix_gauges();
            }
            bump_slot_generation(r, s);
            target_req->kv_est_private_bytes = taken.est_private_bytes + delta_host_bytes;
            active_est_priv_r[r] += delta_host_bytes;
            if (ctx.cb_cfg.enabled) {
                target_req->cb.init(ctx.cb_cfg, target_req->id);
                target_req->cb_tokens.clear();
            }
            ++rank_load[r];
            rank_kv_tokens[r] += inc_toks;
            target_req->kv_tokens_accounted = inc_toks;
            target_req->last_saved_pfx_len = std::min(taken.last_saved_pfx_len, pm.resume_pos);
            if (bp_oneshot) {
                exec_bp_oneshot_slice(*this, r, s, target_req, pm.resume_pos, taken.replay_min_pos,
                                      /*reset_slot=*/false, /*stage_tokens=*/true, false,
                                      uint8_t(PromptCacheSource::Parked), pm.resume_pos, true);
            } else {
                if (bp_delta > StepPlanRouter::kDpIsPrefillMaxDelta) {
                    ctx.dp_is_prefill_over48_total.fetch_add(1, std::memory_order_relaxed);
                }
                exec_bp_slot_prepare(*this, r, s, target_req, false, pm.resume_pos);
                target_req->prefilling = true;
                target_req->pf_off = pm.resume_pos;
                target_req->pf_need_reset = false;
                target_req->pos = pm.resume_pos;
                target_req->replay_min_pos = taken.replay_min_pos;
                target_req->record_queue_wait_at(std::chrono::steady_clock::now());
                target_req->cached_prompt_tokens.store(pm.resume_pos, std::memory_order_relaxed);
                target_req->cache_source.store(uint8_t(PromptCacheSource::Parked), std::memory_order_relaxed);
                target_req->c1_replicated = false;
                slots[r][s] = target_req;
                ++active_count;
            }
            ctx.park_resumes_total.fetch_add(1, std::memory_order_relaxed);
            if (pfx_enabled) {
                ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                ctx.pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                ctx.pfx_saved_toks_gauge.fetch_add(uint64_t(pm.resume_pos), std::memory_order_relaxed);
                ctx.pfx_last_restore_us_gauge.store(0ull, std::memory_order_relaxed);
                ctx.pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
            }
            sync_park_gauges();
        } else {
            if (lazy_park_enabled) {
                int disp_src = -1, disp_dst = -1;
                s = lazy_parks[size_t(r)].find_slot_for_new_active(pinned_prefill_slot_for(r),
                                                                   disp_src, disp_dst);
                if (s < 0) {
                    requeue_bp(std::move(target_req));
                    continue;
                }
                if (disp_src >= 0 && disp_dst >= 0) {
                    displace_parked_to_free(r, disp_src, disp_dst, mono_now_ns());
                }
            } else if (!find_best_free(
                           r, s, inc_toks, need_pages,
                           std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::milliseconds>(
                                                    bp_now - target_req->t_enqueued)
                                                    .count()))) {
                requeue_bp(std::move(target_req));
                continue;
            }
            target_req->assigned_dp_rank.store(r, std::memory_order_relaxed);
            if (!reserve_slot_kv(*this, r, s, est_total, /*release_on_fail=*/true)) {
                ctx.admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
                requeue_bp(std::move(target_req));
                continue;
            }
            target_req->kv_reserved_pages = ccaps.kv_paged ? need_pages : 0;
            target_req->kv_reserved_tokens = est_total;
            target_req->kv_target_total_tokens = target_total;
            if (ctx.cb_cfg.enabled) {
                target_req->cb.init(ctx.cb_cfg, target_req->id);
                target_req->cb_tokens.clear();
            }

            if (use_radix_bp) {
                if (ccaps.host_kv_offload && radix_hit.ckpt_id != 0) {
                    target_req->prefix_lease_id = radix_dir->acquire_lease_for_ckpt(radix_hit.ckpt_id);
                }
                if (radix_hit.ckpt_id != 0) update_req_radix_pin(target_req, radix_hit.ckpt_id, true);
                sync_radix_gauges();
                const auto t_rst0 = std::chrono::steady_clock::now();
                target_req->record_queue_wait_at(t_rst0);
                g2m::PrefillSlicePayload stage_pf{};
                const bool use_dp = stage_bp_tokens_and_guided(*this, target_req, !bp_oneshot, stage_pf);
                auto& lfc = begin_frame(g2m::StepFrameKind::PrefixLoad);
                auto& pfx = lfc.body.prefix;
                pfx.use_radix = 1;
                pfx.shm_share = 1;
                pfx.slot = s;
                pfx.owner_rank = single_dp ? -1 : r;
                pfx.len = radix_hit.prefix_len;
                pfx.replay_min_pos = radix_hit.replay_min_pos;
                pfx.full_40l = radix_hit.full_40l ? 1 : 0;
                pfx.num_blocks = int32_t(radix_hit.block_slots.size());
                pfx.ckpt_slot = radix_hit.ckpt_slot;
                pfx.ckpt_bytes = radix_hit.ckpt_bytes;
                pfx.vl_span_cnt = 0;
                for (size_t b = 0; b < radix_hit.block_slots.size(); ++b) {
                    arena->pfx_block_slots[b] = radix_hit.block_slots[b];
                }
                const g2m::StepFrameResult frame_res = submit_frame_capture();
                if (frame_res.pfx_load_ok == 0) {
                    if (ccaps.kv_paged || ccaps.host_kv_offload) {
                        auto& rfc = begin_frame(g2m::StepFrameKind::SlotRelease);
                        rfc.body.slot_op.target_rank = single_dp ? -1 : r;
                        rfc.body.slot_op.slot_a = s;
                        submit_frame();
                        target_req->kv_reserved_pages = 0;
                        target_req->kv_reserved_tokens = 0;
                    }
                    std::vector<PrefixRadixDir::EvictedSlot> rev;
                    if (target_req->prefix_lease_id != 0) {
                        radix_dir->release_lease(target_req->prefix_lease_id, &rev);
                        target_req->prefix_lease_id = 0;
                    }
                    if (target_req->prefix_pin_id != 0) {
                        (void)radix_dir->release_pin(target_req->prefix_pin_owner_id,
                                              target_req->prefix_pin_id, &rev);
                        target_req->prefix_pin_id = 0;
                        target_req->prefix_pin_owner_id = 0;
                    }
                    if (!rev.empty()) dispatch_local_evicts(rev);
                    sync_radix_gauges();
                    ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                    target_req->hol_bypass_skip_ap_id = ap_id;
                    requeue_bp(std::move(target_req));
                    continue;
                }
                const uint64_t rst_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_rst0).count());
                ctx.pfx_last_restore_us_gauge.store(rst_us, std::memory_order_relaxed);
                ctx.pfx_total_restore_us_gauge.fetch_add(rst_us, std::memory_order_relaxed);
                ctx.pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
                ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                ctx.pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                ctx.pfx_saved_toks_gauge.fetch_add(uint64_t(radix_hit.prefix_len), std::memory_order_relaxed);
                if (lazy_park_enabled) {
                    lazy_parks[size_t(r)].mark_active(s, mono_now_ns());
                    sync_park_gauges();
                }
                target_req->kv_est_private_bytes = delta_host_bytes;
                active_est_priv_r[r] += delta_host_bytes;
                ++rank_load[r];
                rank_kv_tokens[r] += inc_toks;
                target_req->kv_tokens_accounted = inc_toks;
                target_req->restore_us.store(rst_us, std::memory_order_relaxed);
                target_req->last_saved_pfx_len = radix_hit.prefix_len;
                if (bp_oneshot) {
                    exec_bp_oneshot_slice(*this, r, s, target_req, radix_hit.prefix_len,
                                          radix_hit.replay_min_pos, false, false, use_dp,
                                          uint8_t(PromptCacheSource::Radix), radix_hit.prefix_len,
                                          false);
                } else {
                    target_req->cached_prompt_tokens.store(radix_hit.prefix_len, std::memory_order_relaxed);
                    target_req->cache_source.store(uint8_t(PromptCacheSource::Radix), std::memory_order_relaxed);
                    target_req->prefilling = true;
                    target_req->pf_off = radix_hit.prefix_len;
                    target_req->pf_need_reset = false;
                    target_req->pos = radix_hit.prefix_len;
                    target_req->replay_min_pos = radix_hit.replay_min_pos;
                    target_req->c1_replicated = false;
                    slots[r][s] = target_req;
                    ++active_count;
                }
            } else {
                if (lazy_park_enabled) {
                    lazy_parks[size_t(r)].mark_active(s, mono_now_ns());
                    sync_park_gauges();
                }
                target_req->kv_est_private_bytes = delta_host_bytes;
                active_est_priv_r[r] += delta_host_bytes;
                ++rank_load[r];
                rank_kv_tokens[r] += inc_toks;
                target_req->kv_tokens_accounted = inc_toks;
                if (bp_oneshot) {
                    exec_bp_oneshot_slice(*this, r, s, target_req, 0, 0, true, true, false,
                                          uint8_t(PromptCacheSource::None), 0, true);
                } else {
                    bool need_reset_in_dp = true;
                    if (!target_req->guided_wire_spec.empty() || target_req->sp.has_penalties()) {
                        exec_bp_slot_prepare(*this, r, s, target_req, true, -1);
                        need_reset_in_dp = false;
                    }
                    target_req->cache_source.store(uint8_t(PromptCacheSource::None), std::memory_order_relaxed);
                    target_req->prefilling = true;
                    target_req->pf_off = 0;
                    target_req->pf_need_reset = need_reset_in_dp;
                    target_req->pos = 0;
                    target_req->replay_min_pos = 0;
                    target_req->c1_replicated = false;
                    target_req->record_queue_wait_at(std::chrono::steady_clock::now());
                    slots[r][s] = target_req;
                    ++active_count;
                }
                if (pfx_enabled) {
                    ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                    ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
        for (int rr = 0; rr < sched_world; ++rr) {
            if (active_prefills[size_t(rr)]) ++active_prefills[size_t(rr)]->bypasses_since_slice;
        }
        ctx.srpt_hol_bypasses_total.fetch_add(1, std::memory_order_relaxed);
        max_bypass_admitted_id = std::max(max_bypass_admitted_id, target_req->id);
        any_bp_admitted = true;
    }

    if (any_bp_admitted) {
        if (slots[0][0]) slots[0][0]->c1_replicated = false;
        ctx.active_gauge.store(active_count, std::memory_order_relaxed);
        sync_kv_tokens_gauge();
        if (lazy_park_enabled) run_lazy_park_compaction(mono_now_ns());
        std::lock_guard lk(ctx.q_mu);
        for (auto& r : ctx.pending_q) {
            if (r && r->id < max_bypass_admitted_id) ++r->srpt_passed_over;
        }
    }
}

}  // namespace g2m
