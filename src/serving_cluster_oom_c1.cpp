// SPDX-License-Identifier: Apache-2.0
// Module: Adaptive prefill share latch, elastic decode-time KV growth with Phase 2 Option-A OOM
// preemption (Evict&Recompute / lone-length termination), and the C1 single-stream decode step.
#include "serving_cluster_core.hpp"

#include <atomic>
#include <utility>

namespace g2m {

// ---------------------------------------------------------------------------
// W4.9 S10: AdaptivePrefillShareController (90%/85% KV Schmitt latch + [25..85%] asymmetric
// hysteresis). Publishes the per-iteration share decision into the transient core state.
// ---------------------------------------------------------------------------
void ClusterScheduler::run_adaptive_share_update() {
    const auto t_now = std::chrono::steady_clock::now();
    int n_act_dec = 0;
    for (int rr = 0; rr < sched_world; ++rr) {
        for (int ss = 0; ss < slots_per_rank; ++ss) {
            if (slots[rr][ss] && !slots[rr][ss]->prefilling) ++n_act_dec;
        }
    }
    int n_pend = 0;
    double max_wait_s = 0.0;
    {
        std::lock_guard<std::mutex> lk(ctx.q_mu);
        for (const auto& pr : ctx.pending_q) {
            if (!pr || pr->cancelled.load(std::memory_order_acquire)) continue;
            ++n_pend;
            const double ws = std::chrono::duration<double>(t_now - pr->t_enqueued).count();
            if (ws > max_wait_s) max_wait_s = ws;
        }
    }
    const KvBudgetInfo kb_sh = live_kv_budget();
    const double kv_ratio = (ccaps.kv_paged && kb_sh.total_frames > 0)
                                ? (double(std::max(0, kb_sh.total_frames - kb_sh.free_frames)) /
                                   double(kb_sh.total_frames))
                                : 0.0;
    bool ap_ov = false;
    for (int rr = 0; rr < sched_world; ++rr) {
        if (active_prefills[size_t(rr)] && srpt_cfg.aging_sec > 0.0 &&
            std::chrono::duration<double>(t_now - active_prefills[size_t(rr)]->req->t_enqueued).count() >=
                srpt_cfg.aging_sec) {
            ap_ov = true;
            break;
        }
    }
    AdaptivePrefillShareInput sh_in;
    sh_in.base_share_pct = (prefill_share_pct > 0) ? prefill_share_pct : 50;
    sh_in.active_decode = n_act_dec;
    sh_in.pending_count = n_pend;
    sh_in.oldest_wait_sec = max_wait_s;
    sh_in.kv_used_ratio = kv_ratio;
    sh_in.pcie_bp_active = ccaps.host_kv_offload && ctx.pcie_bp.active;
    sh_in.ap_overdue = ap_ov;
    sh_in.single_lane_ap = (count_active_prefills() == 1);
    const auto sh_dec = ctx.admission_guard.share_ctl.update(sh_in);
    ctx.adaptive_prefill_share_gauge.store(sh_dec.share_pct, std::memory_order_relaxed);
    ctx.kv_wm_blocked_gauge.store(sh_dec.kv_wm_blocked ? 1u : 0u, std::memory_order_relaxed);
    cur_share_pct = (prefill_share_pct > 0) ? sh_dec.share_pct : 0;
    cur_kv_wm_blocked = sh_dec.kv_wm_blocked;
    cur_slice_hint = sh_dec.slice_hint;
}

// ---------------------------------------------------------------------------
// Phase 7 W2.3: Elastic decode-time KV page & host reservation growth (max_tokens > 8192, e.g.
// 262144). Proactively reclaims Parked slots / idle Radix pins before growing, clamps cleanly to
// available pages/host budget, and — when KvReserve still fails after reclaiming parked slots —
// runs the Phase 2 Option-A OOM preemption ladder (evict & requeue for recompute, or gracefully
// terminate the lone running request with finish_reason="length").
// ---------------------------------------------------------------------------
void ClusterScheduler::run_elastic_kv_grow_with_oom_preempt() {
    if (!ccaps.kv_paged && !ccaps.host_kv_offload) return;
    const int seq_guard = use_spec ? 8 : 1;
    const int step_guard = DecodeReservePolicy::safe_step_guard(seq_guard);
    auto active_est_priv_on = [&](int rr) -> uint64_t {
        uint64_t sum = 0ull;
        for (int as = 0; as < slots_per_rank; ++as) {
            if (slots[rr][as]) sum += slots[rr][as]->kv_est_private_bytes;
        }
        return sum;
    };
    for (int r = 0; r < sched_world; ++r) {
        uint64_t act_priv_r = 0ull;
        bool act_priv_valid = false;
        for (int s = 0; s < slots_per_rank; ++s) {
            auto req = slots[r][s];
            if (!req || req->prefilling) continue;
            if (!DecodeReservePolicy::needs_growth(req->pos, req->kv_reserved_tokens,
                                                   req->kv_target_total_tokens)) {
                continue;
            }
            const int old_toks = req->kv_reserved_tokens;
            const int old_pages = req->kv_reserved_pages;
            const int step_need_pages =
                ccaps.kv_paged ? KvGeometry::pages_for_tokens(req->pos + step_guard + 4) : 0;
            const bool at_hard_edge = (ccaps.kv_paged && (step_need_pages > old_pages)) ||
                                      ((req->pos + step_guard + 4) > old_toks);
            if (!at_hard_edge && req->kv_grow_defer_pos > 0 && req->pos < req->kv_grow_defer_pos) continue;
            const int next_toks =
                DecodeReservePolicy::next_reserve_tokens(req->pos, old_toks, req->kv_target_total_tokens);
            const int next_pages =
                ccaps.kv_paged ? KvGeometry::pages_for_tokens(next_toks) : 0;
            const int extra_pages = std::max(0, next_pages - old_pages);
            const uint64_t extra_priv_b = uint64_t(std::max(0, next_toks - old_toks)) * 720ull;
            if (!act_priv_valid) {
                act_priv_r = active_est_priv_on(r);
                act_priv_valid = true;
            }
            int rk_beg = (!single_dp && req->c1_replicated) ? 0 : r;
            int rk_end = (!single_dp && req->c1_replicated) ? sched_world : (r + 1);
            const KvBudgetInfo cur_kb = live_kv_budget();
            const uint64_t priv_budget = cur_kb.host_private_budget_bytes;
            const bool host_budgeted = ccaps.host_kv_offload && (priv_budget > 0ull);
            auto min_admit_free_ranks = [&]() -> int {
                if (!ccaps.kv_paged) return std::numeric_limits<int>::max() / 2;
                int mn = std::numeric_limits<int>::max() / 2;
                for (int rr = rk_beg; rr < rk_end; ++rr) {
                    const int af = rank_admit_free_now(rr);
                    if (af < mn) mn = af;
                }
                return mn;
            };
            auto min_avail_host_bytes = [&]() -> uint64_t {
                if (!host_budgeted) return std::numeric_limits<uint64_t>::max() / 2;
                uint64_t mn = std::numeric_limits<uint64_t>::max();
                for (int rr = rk_beg; rr < rk_end; ++rr) {
                    const uint64_t est_rr = (rr == r) ? act_priv_r : active_est_priv_on(rr);
                    const uint64_t base_p = std::max(rank_host_priv_now(rr), est_rr);
                    const uint64_t av = (priv_budget > base_p) ? (priv_budget - base_p) : 0ull;
                    if (av < mn) mn = av;
                }
                return mn;
            };
            auto host_ok_for = [&](uint64_t add_b) -> bool {
                return !host_budgeted || (add_b <= min_avail_host_bytes());
            };
            auto reclaim_all_ranks = [&](int need_pg, uint64_t need_hb) {
                if (!lazy_park_enabled || (need_pg <= 0 && need_hb == 0ull)) return;
                const uint64_t now_ns = mono_now_ns();
                for (int rr = rk_beg; rr < rk_end; ++rr) {
                    (void)reclaim_parked_for(rr, /*need_slots=*/0, need_pg, need_hb, /*need_stage_frames=*/0,
                                             now_ns, /*protect_slot=*/(rr == r) ? s : -1,
                                             /*stage_need_includes_pages=*/false);
                }
            };
            auto demote_c1_peers = [&]() {
                if (!single_dp && req->c1_replicated && r == 0) {
                    auto& op = begin_frame(g2m::StepFrameKind::SlotRelease).body.slot_op;
                    op.target_rank = -2;
                    op.slot_a = s;
                    op.release_a = 1;
                    submit_frame();
                    req->c1_replicated = false;
                    rk_beg = r;
                    rk_end = r + 1;
                }
            };
            auto try_reserve_toks = [&](int want_toks) -> bool {
                const int target_rk = (single_dp || req->c1_replicated) ? -1 : r;
                auto& kv_op = begin_frame(g2m::StepFrameKind::KvReserve).body.slot_op;
                kv_op.target_rank = target_rk;
                kv_op.slot_a = s;
                kv_op.reserve_tokens = want_toks;
                const g2m::StepFrameResult kv_res = submit_frame_capture();
                const int wr0 = (target_rk < 0) ? 0 : (r * tp_sz);
                const int wr1 = (target_rk < 0) ? world_size : std::min(world_size, (r + 1) * tp_sz);
                bool all_ok = true;
                for (int wr = wr0; wr < wr1; ++wr) {
                    if (!kv_res.res_ok[wr]) {
                        all_ok = false;
                        break;
                    }
                }
                if (!all_ok) {
                    // Roll back any partial per-rank increase to preserve 0-leak accounting.
                    auto& op = begin_frame(g2m::StepFrameKind::KvReserve).body.slot_op;
                    op.target_rank = (!single_dp && target_rk < 0) ? r : target_rk;
                    op.slot_a = s;
                    op.reserve_tokens = old_toks;
                    submit_frame();
                    if (!single_dp && target_rk < 0) demote_c1_peers();
                }
                return all_ok;
            };

            reclaim_all_ranks(extra_pages, extra_priv_b);
            bool grew = false;
            int chosen_toks = next_toks;
            uint64_t chosen_add_b = extra_priv_b;
            auto try_commit_target = [&](int cand_toks) -> bool {
                if (cand_toks <= old_toks) return false;
                const int cand_pg =
                    ccaps.kv_paged ? KvGeometry::pages_for_tokens(cand_toks) : 0;
                const int cand_extra_pg = std::max(0, cand_pg - old_pages);
                const uint64_t cand_add_b = uint64_t(cand_toks - old_toks) * 720ull;
                if (!host_ok_for(cand_add_b)) return false;
                if (ccaps.kv_paged && cand_extra_pg > 0) {
                    if (min_admit_free_ranks() < cand_extra_pg) return false;
                    if (!try_reserve_toks(cand_toks)) return false;
                }
                chosen_toks = cand_toks;
                chosen_add_b = cand_add_b;
                return true;
            };
            auto try_clamped_commit = [&]() -> bool {
                // Clamp cleanly to the largest token ceiling fitting free pages + host budget
                // (advances free to the already-reserved page ceiling with 0 extra pages / 0 RPC).
                const int av_pg_total =
                    ccaps.kv_paged ? (old_pages + std::max(0, min_admit_free_ranks())) : 0;
                const uint64_t av_hb = min_avail_host_bytes();
                const int av_htoks =
                    host_budgeted
                        ? int(std::min<uint64_t>(uint64_t(std::numeric_limits<int>::max()), av_hb / 720ull))
                        : std::numeric_limits<int>::max();
                const int clamped_toks = DecodeReservePolicy::clamped_growth_tokens(
                    old_toks, next_toks, ccaps.kv_paged, av_pg_total, host_budgeted, av_htoks);
                return (clamped_toks > old_toks) && try_commit_target(clamped_toks);
            };

            grew = try_commit_target(next_toks);
            if (!grew) {
                // Free any idle Radix pins and re-attempt the full +8192 step before clamping.
                release_idle_radix_pins_for_waiting(/*force_unpin=*/true);
                reclaim_all_ranks(extra_pages, extra_priv_b);
                grew = try_commit_target(next_toks);
            }
            if (!grew && !single_dp && req->c1_replicated && r == 0) {
                // If a peer DP rank blocked growth, drop C1 peer copies and grow on owning rank 0.
                demote_c1_peers();
                grew = try_commit_target(next_toks);
            }
            if (!grew) grew = try_clamped_commit();

            // ---- Phase 2 Option-A OOM Preemption (wired when KvReserve still fails) ----
            bool slot_released = false;
            if (!grew && ccaps.kv_paged && (step_need_pages > old_pages)) {
                std::vector<g2m::OomPreemptionPolicy::RunningSlotView> views;
                views.reserve(size_t(sched_world * slots_per_rank));
                for (int rr = 0; rr < sched_world; ++rr) {
                    for (int ss = 0; ss < slots_per_rank; ++ss) {
                        auto sreq = slots[rr][ss];
                        if (!sreq) continue;
                        g2m::OomPreemptionPolicy::RunningSlotView v;
                        v.dp_rank = rr;
                        v.slot = ss;
                        v.req_uid = sreq->id;
                        // Request ids are allocated monotonically at admission: id is the enqueue order.
                        v.enqueue_seq = sreq->id;
                        v.prompt_len = int(sreq->prompt_ids.size());
                        v.generated_len = int(sreq->emitted_tokens.size());
                        v.reserved_pages = sreq->kv_reserved_pages;
                        v.is_prefilling = sreq->prefilling;
                        v.has_in_flight_io = !war_queue.can_recycle_slot(rr, ss);
                        v.has_active_guided_fsm = !sreq->guided_wire_spec.empty();
                        views.push_back(v);
                    }
                }
                const int free_now = ccaps.kv_paged ? min_admit_free_ranks() : 0;
                const int need_extra = std::max(0, step_need_pages - old_pages);
                int parked_pages_now = 0;
                if (lazy_park_enabled) {
                    const int n_park_slots = lazy_parks[size_t(r)].num_slots();
                    for (int ss = 0; ss < n_park_slots; ++ss) {
                        const SlotPhase ph = lazy_parks[size_t(r)].phase(ss);
                        if (ph == SlotPhase::Parked || ph == SlotPhase::ParkPending) {
                            parked_pages_now += lazy_parks[size_t(r)].slot_meta(ss).pages_reserved;
                        }
                    }
                }
                // P2 OOM fix #1: filter victims strictly to the OOM-ing DP rank on multi-DP topologies.
                const int oom_target_rank = (!single_dp && !req->c1_replicated) ? r : -1;
                const auto oom_dec = oom_preempt.evaluate(views.data(), views.size(), free_now, need_extra,
                                                          parked_pages_now, step_seq, oom_target_rank);
                if (oom_dec.action == g2m::OomPreemptionPolicy::OomPreemptAction::EvictAndRequeue) {
                    const int vr = oom_dec.victim_dp_rank;
                    const int vs = oom_dec.victim_slot;
                    if (vr >= 0 && vr < sched_world && vs >= 0 && vs < slots_per_rank && slots[vr][vs]) {
                        auto vreq = slots[vr][vs];
                        // P2 OOM fix #2 & #3: preserve original prompt boundary unconditionally for
                        // BOTH Guided FSM replay AND non-guided slot_hist penalty replay, and build
                        // recompute payload from single-source `emitted_tokens` (includes `last_tok`!)
                        // so ZERO tokens are dropped or duplicated across preemption.
                        if (vreq->guided_orig_prompt_len == 0) {
                            vreq->guided_orig_prompt_len = (vreq->orig_prompt_tokens > 0)
                                                               ? size_t(vreq->orig_prompt_tokens)
                                                               : vreq->prompt_ids.size();
                        }
                        auto rc = g2m::OomPreemptionPolicy::build_recompute_state(
                            vreq->prompt_ids, vreq->emitted_tokens, vreq->oom_emitted_watermark);
                        vreq->prompt_ids = std::move(rc.recompute_prompt);
                        vreq->gen_committed.clear();
                        vreq->emitted_tokens.clear();
                        vreq->oom_emitted_watermark = rc.emitted_len_watermark;
                        if (!vreq->guided_wire_spec.empty()) {
                            vreq->guided_need_tok0 = true;
                        }
                        vreq->pos = 0;
                        vreq->replay_min_pos = 0;
                        vreq->last_saved_pfx_len = 0;
                        vreq->kv_grow_defer_pos = 0;
                        vreq->pf_off = 0;
                        vreq->pf_need_reset = true;
                        vreq->prefilling = false;
                        vreq->srpt_passed_over = srpt_cfg.overdue_slice_patience;
                        vreq->oom_preempt_count += 1;
                        // P1-7: preserve vl_shm_leases & shm_path across EvictAndRequeue so recompute prefill succeeds.
                        free_slot(vr, vs, /*allow_post_decode=*/false, /*force_hard_release=*/true,
                                  /*release_vl=*/false);
                        {
                            std::lock_guard<std::mutex> lk(ctx.q_mu);
                            ctx.pending_q.push_front(vreq);
                            ctx.pending_gauge.store(int(ctx.pending_q.size()), std::memory_order_relaxed);
                        }
                        ctx.oom_preemptions_total.fetch_add(1, std::memory_order_relaxed);
                        if (vr == r && vs == s) {
                            act_priv_valid = false;
                            slot_released = true;
                        } else {
                            // Retry the reservation now that the victim's pages are free again.
                            reclaim_all_ranks(extra_pages, extra_priv_b);
                            grew = try_commit_target(next_toks);
                            if (!grew) grew = try_clamped_commit();
                        }
                    }
                } else if (oom_dec.action == g2m::OomPreemptionPolicy::OomPreemptAction::TerminateLoneLength) {
                    // Terminate the lone OOM-ing request (r, s) on this DP rank cleanly.
                    if (slots[r][s]) {
                        auto vreq = slots[r][s];
                        vreq->push_token(-1, true, "length");
                        free_slot(r, s, /*allow_post_decode=*/false, /*force_hard_release=*/true);
                        ctx.oom_lone_length_terminations_total.fetch_add(1, std::memory_order_relaxed);
                        act_priv_valid = false;
                        slot_released = true;
                    }
                }
            }
            if (slot_released) continue;

            if (grew) {
                req->kv_reserved_tokens = chosen_toks;
                if (ccaps.kv_paged) req->kv_reserved_pages = KvGeometry::pages_for_tokens(chosen_toks);
                req->kv_est_private_bytes += chosen_add_b;
                req->kv_grow_defer_pos = 0;
                act_priv_r += chosen_add_b;
            } else {
                const int step_need_toks = req->pos + step_guard + 4;
                const bool page_blocked = ccaps.kv_paged && (step_need_pages > old_pages);
                const bool host_blocked = host_budgeted && (step_need_toks > old_toks) &&
                                          !host_ok_for(uint64_t(step_need_toks - old_toks) * 720ull);
                if (page_blocked || host_blocked) {
                    req->push_token(-1, true, "length");
                    // Hard release immediately (NO post-decode save, NO LazyPark retention).
                    free_slot(r, s, /*allow_post_decode=*/false, /*force_hard_release=*/true);
                    act_priv_valid = false;
                } else {
                    // Still safe inside already-reserved pages: defer the retry to avoid a per-step
                    // RPC storm, waking up before crossing `old_toks - step_guard - 4`.
                    const int hard_pos = std::max(req->pos + 1, old_toks - step_guard - 4);
                    req->kv_grow_defer_pos = std::min(hard_pos, req->pos + 128);
                }
            }
        }
    }
    if (lazy_park_enabled) run_lazy_park_compaction(mono_now_ns());
}

// ---------------------------------------------------------------------------
// C1 single-stream decode fast path (rank 0 slot 0): SpecDecodeC1 (DSpark / Prompt-Lookup tree
// or linear draft) with DecodeC1 fallback. Updates Phase 2 DpSkew decode telemetry.
// ---------------------------------------------------------------------------
void ClusterScheduler::run_c1_decode_step(int B) {
    (void)B;  // C1 is single-stream; bucket geometry is fixed by the CL-1 dispatcher.
    const auto t_dec0 = std::chrono::steady_clock::now();
    const uint64_t gen_before = ctx.total_gen_tokens.load(std::memory_order_relaxed);
    auto& req = slots[0][0];
    if (!req) return;
    ctx.total_decode_steps.fetch_add(1, std::memory_order_relaxed);
    req->record_decode_step_concurrency(1);
    const bool run_spec_c1 = use_spec && (!adaptive_spec || !req->spec_paused);
    int n_emit_total = 0;

    if (run_spec_c1) {
        const bool is_greedy_c1 = (req->sp.temperature <= 1e-4f);
        const int base_min_m = is_greedy_c1 ? kLookupC1GreedyMinMatch : kLookupC1MinMatch;
        const int c1_min_m = req->pl_gate.effective_min_match(base_min_m, is_greedy_c1);
        g2m::PromptLookupCandidate pl_cands[4]{};
        int n_pl_cands = 0;
        bool got_lkp_shared = false;
        if (prompt_lookup_enabled && !req->pl_gate.should_skip()) {
            n_pl_cands = req->lookup.try_match_candidates(c1_min_m, 11, pl_cands, 4);
            if (n_pl_cands == 0 && super_lookup_pool.active()) {
                int32_t tail_q[16];
                const size_t tqn = req->lookup.copy_tail(tail_q, 16);
                if (tqn >= size_t(SuperPromptLookupPool::kMinMatch)) {
                    n_pl_cands = super_lookup_pool.try_match_candidates(
                        tail_q, tqn, req->tenant_key, std::max(c1_min_m, SuperPromptLookupPool::kMinMatch), 11,
                        pl_cands, 4, req->id);
                    if (n_pl_cands > 0) got_lkp_shared = true;
                }
            }
        }
        const bool got_lkp = (n_pl_cands > 0) && (c1_min_m > 3 || pl_cands[0].avail >= 3);
        bool has_pre_draft = false;
        bool pre_tree_valid = false;
        int pre_draft_k = 0;
        int pl_tree_n = 0;
        g2m::SpecTreeTopology pl_tree{};
        int32_t pre_draft_buf[kStepFrameMaxPreDraft]{};
        if (got_lkp) {
            const int m_len = pl_cands[0].match_len;
            const int m_avail = pl_cands[0].avail;
            const int rem_tok = req->max_tokens - req->gen_count;
            const int max_mode_n = (ctx.ccfg.c1_tree_mode == "fixed6" || ctx.ccfg.c1_tree_mode == "n6")
                                       ? 6
                                       : ((ctx.ccfg.c1_tree_mode == "fixed8" || ctx.ccfg.c1_tree_mode == "n8") ? 8 : 12);
            auto wide_cl5_ok = [&](int wn) -> bool {
                if (wn <= 6) return true;
                if (!backend.c1_wide_supported(wn)) return false;
                if (backend.c1_wide_built(wn)) return true;
                return !CodePoolHysteresis::should_evict(backend.cluster_code_pool_used_bytes(),
                                                         backend.c1_wide_est_code_bytes(wn));
            };
            const bool no_ap_now = !any_active_prefill();
            const bool can_pl_n12 =
                (max_mode_n >= 12) && no_ap_now && !ccaps.alt_drafter_enabled && wide_cl5_ok(12) &&
                backend.c1_tree_supported_for(0, req->pos, 12) && (rem_tok > 6) &&
                (req->pos + 12 + seq_guard_cfg < gen_seq_cap) &&
                ((m_len >= 5 && pl_cands[0].draft_len >= 7) || (n_pl_cands >= 2 && pl_cands[0].draft_len >= 5));
            const bool can_pl_n8 =
                !can_pl_n12 && (max_mode_n >= 8) && no_ap_now && !ccaps.alt_drafter_enabled && wide_cl5_ok(8) &&
                backend.c1_tree_supported_for(0, req->pos, 8) && (rem_tok > 4) &&
                (req->pos + 8 + seq_guard_cfg < gen_seq_cap) &&
                (pl_cands[0].draft_len >= 5 || n_pl_cands >= 2);
            const bool can_pl_n6 = !can_pl_n12 && !can_pl_n8 && no_ap_now && !ccaps.alt_drafter_enabled &&
                                   backend.c1_tree_supported_for(0, req->pos, 6) &&
                                   (req->pos + 6 + seq_guard_cfg < gen_seq_cap);
            const bool want_t12_fallback =
                !can_pl_n12 && c1_t12_enabled && no_ap_now && (m_len >= kLookupT12MinMatch) &&
                (m_avail >= kLookupT12MinAvail) && (rem_tok > 6) &&
                (req->pos + 12 + seq_guard_cfg < gen_seq_cap) && (req->pos + 12 <= c1_t12_max_pos);

            has_pre_draft = true;
            if (want_t12_fallback) {
                pre_draft_k = 11;
                for (int k = 0; k < 11; ++k) {
                    pre_draft_buf[k] = (k < pl_cands[0].draft_len)
                                           ? pl_cands[0].draft[size_t(k)]
                                           : pl_cands[0].draft[size_t(k % std::max(1, pl_cands[0].draft_len))];
                }
                ctx.prompt_lookup_t12_hits.fetch_add(1, std::memory_order_relaxed);
            } else if (can_pl_n12 || can_pl_n8 || can_pl_n6) {
                pl_tree_n = can_pl_n12 ? 12 : (can_pl_n8 ? 8 : 6);
                pl_tree = g2m::build_lookup_spec_tree(req->last_tok, req->pos, pl_tree_n, pl_cands, n_pl_cands);
                pre_tree_valid = true;
                pre_draft_k = pl_tree_n - 1;
                ctx.prompt_lookup_tree_hits.fetch_add(1, std::memory_order_relaxed);
                if (pl_tree_n == 12) ctx.prompt_lookup_n12_hits.fetch_add(1, std::memory_order_relaxed);
                else if (pl_tree_n == 8) ctx.prompt_lookup_n8_hits.fetch_add(1, std::memory_order_relaxed);
            } else {
                pre_draft_k = 5;
                for (int k = 0; k < 5; ++k) {
                    pre_draft_buf[k] = (k < pl_cands[0].draft_len)
                                           ? pl_cands[0].draft[size_t(k)]
                                           : pl_cands[0].draft[size_t(k % std::max(1, pl_cands[0].draft_len))];
                }
            }
            ctx.prompt_lookup_hits.fetch_add(1, std::memory_order_relaxed);
            if (got_lkp_shared) {
                ctx.prompt_lookup_shared_hits.fetch_add(1, std::memory_order_relaxed);
                ctx.prompt_lookup_super_hits.fetch_add(1, std::memory_order_relaxed);
            }
        }
        int target_n = 6;
        if (ctx.ccfg.c1_tree_mode == "fixed6" || ctx.ccfg.c1_tree_mode == "n6") {
            target_n = 6;
        } else if (ctx.ccfg.c1_tree_mode == "fixed8") {
            target_n = 8;
        } else if (ctx.ccfg.c1_tree_mode == "fixed12") {
            target_n = (world_size == 4) ? 8 : 12;
        } else {
            int want_n = req->tree_ctl.target_n();
            // CL-5 zero-eviction guard: never evict code_pool just to compile an optional wide C1 bucket.
            if (want_n > 6 && !backend.c1_wide_built(want_n)) {
                const uint64_t need_b = backend.c1_wide_est_code_bytes(want_n);
                if (CodePoolHysteresis::should_evict(backend.cluster_code_pool_used_bytes(), need_b)) {
                    want_n = (want_n == 12 && backend.c1_wide_built(8)) ? 8 : 6;
                }
            }
            target_n = want_n;
        }
        // Tree bookkeeping: a lookup pre-tree is armed when pre_tree_valid; otherwise the executor
        // builds the generated tree of `target_n` nodes (unless linear draft only).
        const bool gen_tree_ok = !ccaps.alt_drafter_enabled &&
                                 !(leviathan_draft && req->sp.temperature > 1e-4f && req->sp.has_penalties());
        const bool use_gen_tree = !has_pre_draft && gen_tree_ok && target_n > 1;
        const bool is_tree = pre_tree_valid || use_gen_tree;

        auto& c1p = begin_frame(g2m::StepFrameKind::SpecDecodeC1, is_tree).body.dec_c1;
        c1p.tok = req->last_tok;
        c1p.pos = req->pos;
        backend.slot_aux_prev3(0, req->pos, c1p.aux_prev);
        c1p.sp = req->sp;
        c1p.sp.seed = req->next_seed();
        c1p.guided_active = req->guided_wire_spec.empty() ? 0 : 1;
        c1p.leviathan = leviathan_draft ? 1 : 0;
        c1p.target_n = target_n;
        c1p.has_pre_draft = has_pre_draft ? 1 : 0;
        c1p.pre_tree_valid = pre_tree_valid ? 1 : 0;
        c1p.pre_draft_k = pre_draft_k;
        for (int k = 0; k < int(kStepFrameMaxPreDraft); ++k) c1p.pre_draft[k] = pre_draft_buf[k];
        if (pre_tree_valid) c1p.tree = pl_tree;

        const auto t_c1_cmd0 = std::chrono::steady_clock::now();
        const g2m::StepFrameResult frame_res = submit_frame_capture();
        const double c1_step_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c1_cmd0).count();
        // Workers treat StepFrameControl as strictly read-only; realized tree outcomes return via StepFrameResult.
        if (frame_res.c1_is_tree != 0) ctx.c1_tree_steps.fetch_add(1, std::memory_order_relaxed);
        if (frame_res.c1_tree_branch != 0) ctx.c1_tree_branch_b_wins.fetch_add(1, std::memory_order_relaxed);
        if (got_lkp) {
            req->pl_gate.observe_pl_step(frame_res.out_count[0][0]);
            const uint64_t n_acc_u64 = uint64_t(std::max(0, int(frame_res.out_count[0][0])));
            ctx.prompt_lookup_tokens_accepted.fetch_add(n_acc_u64, std::memory_order_relaxed);
            if (got_lkp_shared) {
                ctx.prompt_lookup_super_tokens_accepted.fetch_add(n_acc_u64, std::memory_order_relaxed);
            }
        } else {
            req->pl_gate.observe_mtp_step();
        }
        if (frame_res.c1_is_gen_tree != 0) {
            const int tn_used = (frame_res.c1_tree_target_n > 0) ? frame_res.c1_tree_target_n : target_n;
            if (tn_used >= 12) ctx.c1_tree_n12_steps.fetch_add(1, std::memory_order_relaxed);
            else if (tn_used >= 8) ctx.c1_tree_n8_steps.fetch_add(1, std::memory_order_relaxed);
            else ctx.c1_tree_n6_steps.fetch_add(1, std::memory_order_relaxed);
            if (!got_lkp) {
                const int md_used =
                    (frame_res.c1_tree_max_depth > 0) ? frame_res.c1_tree_max_depth : pl_tree.max_depth();
                req->tree_ctl.record_dispatch(tn_used);
                req->tree_ctl.observe(frame_res.out_count[0][0], md_used,
                                      c1p.sp.temperature > 1e-4f, c1p.sp.temperature, c1p.pos, c1_step_ms);
            }
        }
        n_emit_total = int(frame_res.out_count[0][0]);
        deliver_burst(0, 0, frame_res.out_multi[0][0], frame_res.out_multi_logprobs[0][0],
                      frame_res.out_count[0][0], /*spec_step=*/true);
    } else {
        auto& dec = begin_frame(g2m::StepFrameKind::DecodeC1).body.dec_c1;
        dec.tok = req->last_tok;
        dec.pos = req->pos;
        backend.slot_aux_prev3(0, req->pos, dec.aux_prev);
        dec.sp = req->sp;
        dec.sp.seed = req->next_seed();
        dec.guided_active = req->guided_wire_spec.empty() ? 0 : 1;
        const g2m::StepFrameResult frame_res = submit_frame_capture();
        const int32_t nt = frame_res.out_tokens[0][0];
        const float lp = frame_res.out_logprobs[0][0];
        deliver_burst(0, 0, &nt, &lp, 1, /*spec_step=*/false);
        n_emit_total = 1;
    }

    flush_deliveries(round_deliveries);
    run_mid_decode_snapshots();
    const double dt_dec_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    last_decode_step_ms = dt_dec_s * 1000.0;
    // Phase 2 DpSkew telemetry for the single-stream C1 path (DP group 0).
    ctx.dp_skew.decode_steps[0].fetch_add(1, std::memory_order_relaxed);
    ctx.dp_skew.decode_tokens[0].fetch_add(uint64_t(std::max(0, n_emit_total)), std::memory_order_relaxed);
    const uint64_t gen_after = ctx.total_gen_tokens.load(std::memory_order_relaxed);
    if (gen_after > gen_before) record_decode_tps(gen_after - gen_before, dt_dec_s);
    sync_kv_tokens_gauge();
    if (lazy_park_enabled) tick_lazy_park(mono_now_ns());
}

}  // namespace g2m
