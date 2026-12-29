// SPDX-License-Identifier: Apache-2.0
// Modular Cluster continuous-batching scheduler: decode step (CL-1 bucket routing + DP decode,
// speculative DP decode, fused Hybrid decode+prefill). StepFrame-only dispatch
// (begin_frame/submit_frame); extracted from g2m_server_sched.cpp (Phase 2B retirement).

#include "serving_cluster_core.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace g2m {

// ---------------------------------------------------------------------------
// Module: g2m_server_sched_dp_step.cpp
// ---------------------------------------------------------------------------

void ClusterScheduler::run_decode_step(bool coex_allow_hybrid,
                                    const std::array<bool, kClusterMaxRanks>& ap_deferred_to_hybrid) {
    run_mid_decode_snapshots();
    run_adaptive_share_update();
    const auto t_burst_start = std::chrono::steady_clock::now();
    const bool has_any_ap = any_active_prefill();
    const int hyb_yield_rounds = has_any_ap
        ? std::max(kChunkDecodeBurst, cur_min_decode_yield_rounds)
        : 1;
    const double decode_budget_ms =
        (has_any_ap && cur_share_pct > 0 && last_prefill_slice_ms > 0.0)
            ? (last_prefill_slice_ms * double(100 - cur_share_pct) / double(cur_share_pct))
            : 0.0;
    const int max_burst_iters =
        (decode_budget_ms > 0.0) ? kChunkDecodeMaxBurst : hyb_yield_rounds;
    std::array<bool, kClusterMaxRanks> ap_hybrid_advanced{};
    std::array<bool, kClusterMaxRanks> ap_yoco_held{};

    for (int dbi = 0; dbi < max_burst_iters && active_count > 0 &&
                      !ctx.stop_sched.load(std::memory_order_acquire); ++dbi) {
        // Prune any client-cancelled slots before running decode
        for (int r = 0; r < sched_world; ++r) {
            for (int s = 0; s < slots_per_rank; ++s) {
                if (slots[r][s] && slots[r][s]->cancelled.load(std::memory_order_acquire)) {
                    const bool keep_pfx = slots[r][s]->stop_keep_cache.load(std::memory_order_relaxed);
                    free_slot(r, s, /*allow_post_decode=*/keep_pfx);
                }
            }
        }
        run_elastic_kv_grow_with_oom_preempt();
        if (active_count == 0) break;

        int max_slot_p1 = 1;
        bool any_prefill = false;
        bool any_decode = false;
        bool all_decode_paused = true;
        for (int r = 0; r < sched_world; ++r) {
            for (int s = 0; s < slots_per_rank; ++s) {
                if (!slots[r][s]) continue;
                if ((s + 1) > max_slot_p1) max_slot_p1 = s + 1;
                if (slots[r][s]->prefilling) any_prefill = true;
                else {
                    any_decode = true;
                    if (!slots[r][s]->spec_paused) all_decode_paused = false;
                }
            }
        }
        bool any_deferred_hyb = false;
        for (int rr = 0; rr < sched_world; ++rr) {
            if (ap_deferred_to_hybrid[size_t(rr)] && is_ap_hybrid_eligible(rr)) {
                any_deferred_hyb = true;
                break;
            }
        }
        const bool force_hybrid_dp = any_deferred_hyb;
        const bool c1_stage_blocked =
            (use_spec && ccaps.kv_paged && ccaps.host_kv_offload &&
             any_active_prefill() && (live_kv_budget().stage_frames > 0) && (slots_per_rank >= 2)) ||
            (force_hybrid_dp && tp4 && single_dp && (slots_per_rank >= 2));
        const bool c1_eligible_base = (active_count == 1) && (slots[0][0] != nullptr) &&
                                      (tp4 || slots[0][0]->c1_replicated) && !slots[0][0]->prefilling &&
                                      !c1_stage_blocked && !force_hybrid_dp;
        const int prev_b = bucket_hyst.cur_bucket;
        const auto dispatch_choice = bucket_hyst.select_dispatch(
            max_slot_p1, max_dp_bucket, c1_eligible_base, c1_stage_blocked,
            (tp4 && single_dp) && use_spec && (slots_per_rank >= 2));
        const int B = dispatch_choice.bucket;
        ctx.cl1_cur_bucket_gauge.store(B, std::memory_order_relaxed);
        if (B != prev_b && (B >= 32 || prev_b >= 32)) {
            if (B > prev_b) ctx.cl1_scale_ups_total.fetch_add(1, std::memory_order_relaxed);
            else ctx.cl1_scale_downs_total.fetch_add(1, std::memory_order_relaxed);
            std::fprintf(stderr, "[g2m][CL-1] bucket %d -> %d (active=%d max_slot_p1=%d)\n", prev_b, B,
                         active_count, max_slot_p1);
        }
        const bool run_spec_dp_eligible =
            use_spec && (B > 16 || any_prefill || !adaptive_spec ||
                           smart_dyn_k_mode != g2m::DynKMode::Off || !all_decode_paused);
        if (dispatch_choice.use_c1_fast_path) {
            run_c1_decode_step(B);
        } else {
            run_dp_decode_step(B, max_slot_p1, run_spec_dp_eligible, any_prefill, any_decode,
                               all_decode_paused, coex_allow_hybrid, ap_hybrid_advanced, ap_yoco_held);
        }
        if (use_spec) {
            int low_acc = 0, paused_cnt = 0;
            for (int r = 0; r < sched_world; ++r) {
                for (int s = 0; s < slots_per_rank; ++s) {
                    if (!slots[r][s]) continue;
                    if (slots[r][s]->spec_rounds >= 4 && slots[r][s]->ema_acc < 1.8) ++low_acc;
                    if (slots[r][s]->spec_paused) ++paused_cnt;
                }
            }
            ctx.low_accept_gauge.store(low_acc, std::memory_order_relaxed);
            ctx.spec_paused_gauge.store(paused_cnt, std::memory_order_relaxed);
        }
        if (decode_budget_ms > 0.0 && (dbi + 1) >= hyb_yield_rounds) {
            const double dec_elapsed_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_burst_start).count();
            if (dec_elapsed_ms >= decode_budget_ms) break;
        }
    }
    for (int rr = 0; rr < sched_world; ++rr) {
        if (ap_deferred_to_hybrid[size_t(rr)] && !ap_hybrid_advanced[size_t(rr)] &&
            !ap_yoco_held[size_t(rr)] && active_prefills[size_t(rr)]) {
            ++ap_hybrid_defer_streak[size_t(rr)];
        }
    }
}

void ClusterScheduler::run_dp_decode_step(int B, int max_slot_p1, bool run_spec_dp_eligible,
                                       bool any_prefill, bool any_decode, bool all_decode_paused,
                                       bool coex_allow_hybrid,
                                       std::array<bool, kClusterMaxRanks>& ap_hybrid_advanced,
                                       std::array<bool, kClusterMaxRanks>& ap_yoco_held) {
    (void)all_decode_paused;  // already folded into run_spec_dp_eligible by run_decode_step()
    const auto t_dec0 = std::chrono::steady_clock::now();
    const uint64_t gen_before = ctx.total_gen_tokens.load(std::memory_order_relaxed);
    if (slots[0][0]) slots[0][0]->c1_replicated = false;

    const bool run_spec_dp = run_spec_dp_eligible;
    const bool use_f2_dp = run_spec_dp && (B == 64) && backend.cluster_telemetry().fb128_degraded_to_f2;

    // CRITICAL SAFETY GUARD — Native Phase 3 B_local in {6, 12} folding is allowed ONLY on 4c TP4 +
    // speculative DP + ZERO prefill + Auto SmartDynK. 8c DP8 (!tp4) and plain DecodeDp
    // (!run_spec_dp) can NEVER fold. Every live slot index satisfies s < max_slot_p1 <= B_eff, so
    // narrowing loop bounds to B_eff can never drop an active slot.
    const int B_eff = (tp4 && run_spec_dp && !any_prefill && smart_dyn_k_mode == g2m::DynKMode::Auto)
                          ? ((B == 8 && max_slot_p1 <= 6) ? 6 : ((B == 16 && max_slot_p1 <= 12) ? 12 : B))
                          : B;
    const int k_ver_dp = run_spec_dp ? (use_f2_dp ? 3 : k_fold_for_batch(B_eff)) : 1;

    // ---- Populate the decode payload into a local (begin_frame() resets the control block) ----
    g2m::SpecDecodeDpPayload dec{};
    dec.b_local = B_eff;
    dec.f2_split = use_f2_dp ? 1 : 0;
    dec.all_prefill = (any_prefill && !any_decode) ? 1 : 0;
    dec.all_pre_draft = 0;
    const int varlen_min_b = tp4 ? 2 : 4;
    const bool smart_supersedes_varlen =
        g2m::smart_dyn_k_supersedes_legacy_varlen(tp4, smart_dyn_k_mode != g2m::DynKMode::Off);
    dec.mtp_varlen_enable = (mtp_varlen && !smart_supersedes_varlen && !dec.all_prefill &&
                             (B_eff >= varlen_min_b && B_eff <= 16)) ? 1 : 0;
    if (!dec.all_prefill) {
        ctx.total_decode_steps.fetch_add(1, std::memory_order_relaxed);
        if (B >= 64) {
            ctx.cl1_fb128_steps_total.fetch_add(1, std::memory_order_relaxed);
            if (use_f2_dp) ctx.cl1_fb128_f2_steps_total.fetch_add(1, std::memory_order_relaxed);
        } else if (B >= 32) ctx.cl1_fb96_steps_total.fetch_add(1, std::memory_order_relaxed);
        else ctx.cl1_b16_steps_total.fetch_add(1, std::memory_order_relaxed);
    }

    bool all_dp_hit = (any_decode && run_spec_dp && prompt_lookup_enabled);
    int dp_pre_draft_len[kClusterMaxRanks][kClusterMaxSlotsPerRank]{};
    bool dp_lkp_super_mask[kClusterMaxRanks][kClusterMaxSlotsPerRank]{};
    int n_dec_slots_step = 0;
    for (int r = 0; r < sched_world; ++r) {
        for (int s = 0; s < B_eff; ++s) {
            auto& dslot = arena->dec_slots[r][s];
            dslot = SpecDecodeSlotDesc{};
            dp_pre_draft_len[r][s] = 0;
            if (slots[r][s]) {
                auto& req = slots[r][s];
                dec.set_slot_active(r, s);
                dslot.active = 1;
                dslot.sp = req->sp;
                dslot.sp.seed = req->next_seed();
                dslot.guided_active = req->guided_wire_spec.empty() ? 0 : 1;
                dslot.guided_need_tok0 =
                    (!req->guided_wire_spec.empty() && req->guided_need_tok0) ? 1 : 0;
                if (req->prefilling) {
                    const int plen = int(req->prompt_ids.size());
                    const int take = std::min(k_ver_dp, plen - req->pf_off);
                    dslot.is_prefill = 1;
                    dslot.pf_reset = req->pf_need_reset ? 1 : 0;
                    req->pf_need_reset = false;
                    dslot.pf_take = uint8_t(take);
                    dslot.pf_final = (req->pf_off + take >= plen) ? 1 : 0;
                    for (int k = 0; k < k_ver_dp; ++k) {
                        dslot.pf_tok6[k] = (k < take) ? req->prompt_ids[size_t(req->pf_off + k)] : bos_id;
                    }
                    dslot.in_tok = dslot.pf_tok6[0];
                    dslot.in_pos = req->pf_off;
                } else {
                    ++n_dec_slots_step;
                    dslot.is_prefill = dslot.pf_reset = 0;
                    dslot.pf_final = dslot.pf_take = 0;
                    dslot.in_tok = req->last_tok;
                    dslot.in_pos = req->pos;
                    bool dp_lkp = false;
                    bool dp_lkp_shared = false;
                    g2m::PromptLookupCandidate dp_cands[4]{};
                    int n_dp_cands = 0;
                    if (run_spec_dp && prompt_lookup_enabled && !req->pl_gate.should_skip()) {
                        n_dp_cands = req->lookup.try_match_candidates(kLookupDpMinMatch, 5, dp_cands, 4);
                        if (n_dp_cands == 0 && super_lookup_pool.active()) {
                            int32_t tail_q[16];
                            const size_t tqn = req->lookup.copy_tail(tail_q, 16);
                            if (tqn >= size_t(SuperPromptLookupPool::kMinMatch)) {
                                n_dp_cands = super_lookup_pool.try_match_candidates(
                                    tail_q, tqn, req->tenant_key,
                                    std::max(kLookupDpMinMatch, SuperPromptLookupPool::kMinMatch), 5,
                                    dp_cands, 4, req->id);
                                if (n_dp_cands > 0) dp_lkp_shared = true;
                            }
                        }
                        dp_lkp = (n_dp_cands > 0);
                    }
                    if (dp_lkp) {
                        dslot.has_pre_draft = 1;
                        const int d_len = std::max(1, dp_cands[0].draft_len);
                        dp_pre_draft_len[r][s] = std::clamp(dp_cands[0].draft_len, 1, 5);
                        for (int k = 0; k < 5; ++k) {
                            dslot.pre_draft[k] = (k < dp_cands[0].draft_len)
                                                     ? dp_cands[0].draft[size_t(k)]
                                                     : dp_cands[0].draft[size_t(k % d_len)];
                        }
                        if (!tp4 && backend.batch_tree_supported(B)) {
                            arena->dp_pre_tree[r][s] =
                                g2m::build_lookup_spec_tree(req->last_tok, req->pos, 6, dp_cands, n_dp_cands);
                            dslot.has_pre_tree = 1;
                            ctx.prompt_lookup_tree_hits.fetch_add(1, std::memory_order_relaxed);
                        }
                        ctx.prompt_lookup_hits.fetch_add(1, std::memory_order_relaxed);
                        if (dp_lkp_shared) {
                            dp_lkp_super_mask[r][s] = true;
                            ctx.prompt_lookup_shared_hits.fetch_add(1, std::memory_order_relaxed);
                            ctx.prompt_lookup_super_hits.fetch_add(1, std::memory_order_relaxed);
                        }
                    } else {
                        all_dp_hit = false;
                    }
                }
            } else {
                dslot.in_tok = bos_id;
                dslot.in_pos = -1;
            }
        }
    }
    dec.all_pre_draft = (!any_prefill && any_decode && all_dp_hit) ? 1 : 0;

    struct PostDpPfSave {
        int r;
        int s;
        bool need_free;
    };
    std::vector<PostDpPfSave> post_dp_pf_saves;
    int act_slots_r[kClusterMaxRanks] = {};
    uint64_t dec_toks_r[kClusterMaxRanks] = {};
    auto publish_dp_skew = [&]() {
        for (int r = 0; r < sched_world && r < int(g2m::kStepFrameMaxRanks); ++r) {
            ctx.dp_skew.active_slots[size_t(r)].store(uint64_t(act_slots_r[r]), std::memory_order_relaxed);
            if (act_slots_r[r] > 0) ctx.dp_skew.decode_steps[size_t(r)].fetch_add(1, std::memory_order_relaxed);
            if (dec_toks_r[r] > 0) ctx.dp_skew.decode_tokens[size_t(r)].fetch_add(dec_toks_r[r], std::memory_order_relaxed);
        }
    };

    if (run_spec_dp) {
        g2m::DynKDecision dk_dec{};
        if (!use_f2_dp && B_eff <= 16) {
            const auto telem_pre = backend.cluster_telemetry();
            g2m::DynKSlotView dk_views[kClusterMaxRanks * kClusterMaxSlotsPerRank];
            int n_dk = 0;
            for (int r = 0; r < sched_world; ++r) {
                for (int s = 0; s < B_eff; ++s) {
                    const auto& dslot = arena->dec_slots[r][s];
                    if (!slots[r][s] || dslot.is_prefill) continue;
                    auto& rq = slots[r][s];
                    dk_views[n_dk].tracker = &rq->dyn_k_slot;
                    dk_views[n_dk].req_uid = rq->id;
                    dk_views[n_dk].ctx_pos = rq->pos;
                    dk_views[n_dk].is_stoch = (rq->sp.temperature > 1e-4f);
                    dk_views[n_dk].has_pre_draft = (dslot.has_pre_draft != 0);
                    dk_views[n_dk].pre_draft_len = dp_pre_draft_len[r][s];
                    dk_views[n_dk].in_thinking = rq->in_thinking;
                    dk_views[n_dk].guided_constrained = (telem_pre.out_guided_constrained[r][s] != 0);
                    ++n_dk;
                }
            }
            uint64_t max_cp_used = telem_pre.hbm_r0.code_pool_used_bytes;
            uint32_t common_res = telem_pre.dp_plan_residency_mask;
            for (int r = 0; r < world_size; ++r) {
                if (telem_pre.rank_code_pool_used[r] > max_cp_used) {
                    max_cp_used = telem_pre.rank_code_pool_used[r];
                }
                if ((telem_pre.rank_dp_residency_mask[r] & g2m::kDynKResidencyValidBit) != 0u) {
                    common_res &= telem_pre.rank_dp_residency_mask[r];
                }
            }
            const bool btree_avail = !ccaps.tp4_dense && backend.batch_tree_supported(B);
            dk_dec = ctx.smart_dyn_k.select(B_eff, dk_views, n_dk, any_prefill, dec.all_pre_draft != 0,
                                            btree_avail, max_cp_used, common_res);
            dec.target_k = dk_dec.k_ver;
            dec.use_batch_tree = dk_dec.use_batch_tree ? 1 : 0;
            if (dk_dec.k_ver < ccaps.verify_block_k) dec.mtp_varlen_enable = 0;
        } else {
            dk_dec.k_ver = k_ver_dp;
            dk_dec.use_batch_tree = false;
            dec.target_k = k_ver_dp;
            dec.use_batch_tree = 0;
        }

        bool dispatched_hybrid = false;
        int n_hyb_ranks = 0;
        g2m::HybridStepPayload hyb{};
        std::array<int, kClusterMaxRanks> hyb_take_pf{};
        std::array<int, kClusterMaxRanks> hyb_sp_idx{};
        hyb_sp_idx.fill(-1);
        if (coex_allow_hybrid && any_ap_hybrid_eligible() && !use_f2_dp && !any_prefill && B <= 16) {
            const int t_ver_eff = B_eff * dk_dec.k_ver;
            const int n_dec_pad = ((t_ver_eff + 15) / 16) * 16;
            const bool rdy_256 = backend.hybrid_step_code_pool_ready(256);
            const int t_cap_hyb = rdy_256 ? 256 : 128;
            int pend_pf_s6 = 0;
            {
                std::lock_guard<std::mutex> lk(ctx.q_mu);
                for (const auto& pr : ctx.pending_q)
                    if (pr && !pr->cancelled.load(std::memory_order_acquire)) ++pend_pf_s6;
            }
            int min_rem_s6 = std::numeric_limits<int>::max();
            int max_end_s6 = 0;
            for (int rr = 0; rr < sched_world; ++rr) {
                if (!is_ap_hybrid_eligible(rr)) continue;
                const auto& apr = *active_prefills[size_t(rr)];
                min_rem_s6 = std::min(min_rem_s6, apr.total - apr.off);
                max_end_s6 = std::max(max_end_s6, std::min(apr.total, apr.off + 128));
            }
            if (min_rem_s6 == std::numeric_limits<int>::max()) min_rem_s6 = 0;
            g2m::HybridBudgetInput hin;
            hin.active_decode = active_count;
            hin.pending_prefill = pend_pf_s6;
            hin.n_dec_tokens = n_dec_pad;
            hin.pf_pos_end = max_end_s6;
            hin.pf_remaining = min_rem_s6;
            hin.last_step_ms = last_decode_step_ms;
            hin.itl_slo_ms = 100.0;
            hin.code_pool_used_mib = backend.hybrid_step_code_pool_ready(128)
                                         ? 0.0 : (g2m::HybridBudgetController::kCodePoolStopMib + 1.0);
            hin.is_4c_lite = !rdy_256;
            hin.align_mod4 = false;
            hin.enabled = true;
            const auto hdec = ctx.hybrid_budget_ctl.update(hin);
            ctx.hybrid_mode_gauge.store(int(hdec.mode), std::memory_order_relaxed);
            const int budget_pf_base = hdec.n_pf_tokens;
            const int pf_room = std::min(128, std::max(0, t_cap_hyb - n_dec_pad));

            // Contract 2: YocoTailCoalescer synchronizes YOCO 40L tail entry across DP ranks.
            g2m::YocoTailCoalescer::RankState yoco_ranks[kClusterMaxRanks]{};
            std::array<int, kClusterMaxRanks> yoco_start_r{};
            for (int rr = 0; rr < sched_world; ++rr) {
                if (!is_ap_hybrid_eligible(rr)) continue;
                const auto& apr = *active_prefills[size_t(rr)];
                const int ys = (apr.total >= 512) ? (((apr.total - 256) / 256) * 256) : std::max(0, apr.total - 256);
                yoco_start_r[size_t(rr)] = ys;
                yoco_ranks[rr].active = true;
                yoco_ranks[rr].already_in_yoco = (apr.off > ys);
                yoco_ranks[rr].at_yoco_boundary = (apr.off == ys);
                yoco_ranks[rr].overdue = (srpt_cfg.aging_sec > 0.0) &&
                    (std::chrono::duration<double>(t_dec0 - apr.req->t_enqueued).count() >= srpt_cfg.aging_sec);
                yoco_ranks[rr].remaining = apr.total - apr.off;
                yoco_ranks[rr].prompt_total = apr.total;
            }
            const auto yoco_dec = ctx.yoco_coalescer.evaluate(yoco_ranks, sched_world);
            if (!yoco_dec.allow_yoco_tail && yoco_dec.held_ranks > 0) {
                ctx.hyb_yoco_coalesce_holds.fetch_add(uint64_t(yoco_dec.held_ranks), std::memory_order_relaxed);
            }

            // W7.4 B-1: seed slot_hist[ap.s] once for any resumed rank whose history wasn't seeded
            // yet. Runs BEFORE the decode frame (each seed is its own SlotPrepare frame).
            for (int rr = 0; rr < sched_world; ++rr) {
                if (!is_ap_hybrid_eligible(rr)) continue;
                auto& ap = *active_prefills[size_t(rr)];
                if (ap.off > 0 && !ap.hist_seeded && !ap.need_reset) {
                    const bool use_dp_seed = (ap.off <= int(kClusterMaxDpPfTokens));
                    if (use_dp_seed) {
                        std::memcpy(arena->dp_pf_tokens[0], ap.req->prompt_ids.data(),
                                    size_t(ap.off) * sizeof(int32_t));
                    } else {
                        std::memcpy(arena->pf_tokens, ap.req->prompt_ids.data(),
                                    size_t(ap.off) * sizeof(int32_t));
                        for (int r2 = 0; r2 < sched_world; ++r2)
                            if (active_prefills[size_t(r2)]) active_prefills[size_t(r2)]->rpc_tokens_dirty = (r2 != rr);
                    }
                    auto& pf = begin_frame(g2m::StepFrameKind::SlotPrepare).body.pf_slice;
                    pf.target_rank = single_dp ? -1 : ap.r;
                    pf.target_slot = ap.s;
                    pf.reset_slot = 0;
                    pf.start_off = -1;
                    pf.n_tokens = ap.off;
                    pf.guided_bind = 0;
                    pf.guided_len = 0;
                    pf.use_dp_buf = use_dp_seed ? 1 : 0;
                    submit_frame();
                    ap.hist_seeded = true;
                }
            }

            // hyb{} is value-initialized: only pf_slot needs the -1 sentinel.
            for (int rr = 0; rr < sched_world; ++rr) hyb.pf_slot[rr] = -1;
            int max_take_pf = 0;
            bool any_yoco_tail = false;
            for (int rr = 0; rr < sched_world; ++rr) {
                if (!is_ap_hybrid_eligible(rr)) continue;
                if (!yoco_dec.allow_yoco_tail && rr < 64 &&
                    ((yoco_dec.rank_hold_mask >> uint32_t(rr)) & 1ull) != 0ull) {
                    ap_yoco_held[size_t(rr)] = true;
                    continue;  // held at the YOCO boundary by the coalescer
                }
                auto& ap = *active_prefills[size_t(rr)];
                int take_pf = budget_pf_base;
                if (take_pf == 0 && (ap.total - ap.off) == 1 &&
                    hdec.mode != g2m::HybridMode::DecOnly && hdec.mode != g2m::HybridMode::EscapePF &&
                    (n_dec_pad + 1) <= t_cap_hyb) {
                    take_pf = 1;
                }
                if (take_pf <= 0) continue;
                take_pf = std::min(std::min(take_pf, pf_room), ap.total - ap.off);
                // Clamp at next save_point boundary so intermediate Radix checkpoints still fire.
                int sp_hit = -1;
                for (size_t k = 0; k < ap.save_points.size(); ++k) {
                    const auto& sp_pt = ap.save_points[k];
                    if (sp_pt.len > ap.off && sp_pt.len <= ap.off + take_pf) {
                        take_pf = sp_pt.len - ap.off;
                        sp_hit = int(k);
                        break;
                    }
                }
                // Clamp at the YOCO encoder -> 40L tail boundary (256-aligned to match save_points).
                const int yoco_start = yoco_start_r[size_t(rr)];
                if (ap.off < yoco_start && (ap.off + take_pf) > yoco_start) {
                    take_pf = yoco_start - ap.off;
                    sp_hit = -1;
                }
                const bool is_pf_final = (ap.off + take_pf >= ap.total);
                if (!is_pf_final) {
                    take_pf &= ~1;
                    if (sp_hit >= 0 && (ap.off + take_pf) != ap.save_points[size_t(sp_hit)].len) sp_hit = -1;
                }
                if (take_pf <= 0) continue;
                const bool in_yoco_tail = ((ap.off + take_pf) > yoco_start);
                ap.interior_pos.clear();
                std::memcpy(arena->hyb_pf_chunk_toks[rr], ap.req->prompt_ids.data() + ap.off,
                            size_t(take_pf) * sizeof(int32_t));
                hyb.pf_slot[rr] = ap.use_dummy ? dummy_slot : ap.s;
                hyb.pf_own_slot[rr] = ap.s;
                hyb.pf_start_off[rr] = ap.off;
                hyb.pf_n_tokens[rr] = take_pf;
                hyb.pf_total_len[rr] = ap.total;
                hyb.pf_replay_min_pos[rr] = ap.replay_min_pos;
                hyb.pf_guided_replay_start[rr] = guided_replay_start_for(ap.req);
                hyb.pf_reset[rr] = ap.need_reset ? 1 : 0;
                hyb.pf_is_final[rr] = is_pf_final ? 1 : 0;
                hyb.pf_in_yoco_tail[rr] = in_yoco_tail ? 1 : 0;
                hyb.pf_sp[rr] = ap.req->sp;
                if (is_pf_final) {
                    hyb.pf_sp[rr].seed = ap.req->next_seed();
                    const size_t glen =
                        std::min(ap.req->guided_wire_spec.size(), kClusterMaxGuidedSpecBytes - 1u);
                    hyb.pf_guided_bind[rr] = 1;
                    if (glen > 0) {
                        std::memcpy(arena->dp_pf_guided_spec[rr], ap.req->guided_wire_spec.data(), glen);
                    }
                    // NUL-terminate so the executor can length-scan the arena guided spec.
                    arena->dp_pf_guided_spec[rr][glen] = '\0';
                    if (hyb.pf_guided_replay_start[rr] > 0 &&
                        ap.req->prompt_ids.size() <= size_t(kClusterMaxDpPfTokens)) {
                        std::memcpy(arena->dp_pf_tokens[rr], ap.req->prompt_ids.data(),
                                    ap.req->prompt_ids.size() * sizeof(int32_t));
                    }
                }
                if (in_yoco_tail) any_yoco_tail = true;
                if (take_pf > max_take_pf) max_take_pf = take_pf;
                hyb_take_pf[size_t(rr)] = take_pf;
                hyb_sp_idx[size_t(rr)] = sp_hit;
                ++n_hyb_ranks;
            }

            const int tb_use = (max_take_pf > 0)
                                   ? ((n_dec_pad + max_take_pf <= 128) ? 128 : (rdy_256 ? 256 : 0))
                                   : 0;
            if (n_hyb_ranks > 0 && tb_use > 0 && backend.hybrid_step_code_pool_ready(tb_use)) {
                hyb.hyb_t_budget = tb_use;
                hyb.any_yoco_tail = any_yoco_tail ? 1 : 0;
                dec.mtp_varlen_enable = 0;
                dec.use_batch_tree = 0;
                dispatched_hybrid = true;
            }
        }

        // ---- Single decode frame: kind decided FIRST, then payload copied into the frame ----
        const auto t_dp_pf0 = std::chrono::steady_clock::now();
        if (dispatched_hybrid) {
            hyb.dec = dec;
            auto& ctrl = begin_frame(g2m::StepFrameKind::HybridStep);
            ctrl.body.hybrid = hyb;
        } else {
            auto& ctrl = begin_frame(g2m::StepFrameKind::SpecDecodeDp);
            ctrl.body.dec_dp = dec;
        }
        const g2m::StepFrameResult step_res = submit_frame_capture();
        const uint64_t dp_step_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t_dp_pf0).count());
        const double dk_step_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        if (dispatched_hybrid) {
            ctx.hybrid_steps_total.fetch_add(1, std::memory_order_relaxed);
            ctx.hyb_parallel_ranks_sum.fetch_add(uint64_t(n_hyb_ranks), std::memory_order_relaxed);
            ctx.hyb_parallel_steps.fetch_add(1, std::memory_order_relaxed);
            // W7.4 B-7: loop hyb_sp_idx[rr] across all ranks for save_points, replay_min_pos,
            // cancel & finalize.
            for (int rr = 0; rr < sched_world; ++rr) {
                const int take_rr = hyb_take_pf[size_t(rr)];
                if (take_rr <= 0 || !active_prefills[size_t(rr)]) continue;
                ap_hybrid_advanced[size_t(rr)] = true;
                ap_hybrid_defer_streak[size_t(rr)] = 0;
                auto& ap = *active_prefills[size_t(rr)];
                ap.req->tail_prefill_us.fetch_add(dp_step_us, std::memory_order_relaxed);
                ap.off += take_rr;
                // L21..L39 skipped in encoder-only Hybrid step on rank rr.
                if (hyb.pf_in_yoco_tail[rr] == 0) ap.replay_min_pos = std::max(ap.replay_min_pos, ap.off);
                ap.need_reset = false;
                ap.hist_seeded = true;
                ap.bypasses_since_slice = 0;
                if (ap.req->cancelled.load(std::memory_order_acquire) ||
                    ctx.stop_sched.load(std::memory_order_acquire)) {
                    cancel_active_prefill(rr);
                    continue;
                }
                const int sp_i = hyb_sp_idx[size_t(rr)];
                if (sp_i >= 0 && sp_i < int(ap.save_points.size())) {
                    const auto& sp_pt = ap.save_points[size_t(sp_i)];
                    const int rt_cfg = replay_tail;
                    const int min_21l = (rt_cfg > 0) ? rt_cfg : 256;
                    const bool ok_save =
                        sp_pt.full_40l ? (ap.replay_min_pos == 0 || (sp_pt.len - ap.replay_min_pos) >= 128)
                                       : ((ap.total - sp_pt.len) >= min_21l);
                    if (ok_save) {
                        const int pf_slot_sv = ap.use_dummy ? dummy_slot : ap.s;
                        const int owner_r_sv = single_dp ? -1 : ap.r;
                        if (maybe_save_prefix(pf_slot_sv, owner_r_sv, ap.req->prompt_ids.data(), sp_pt.len,
                                              ap.replay_min_pos, sp_pt.full_40l,
                                              /*is_post_decode=*/false, nullptr, nullptr, nullptr,
                                              nullptr, /*allow_async=*/false, /*is_think_save=*/false,
                                              ap.req)) {
                            ap.req->last_saved_pfx_len = std::max(ap.req->last_saved_pfx_len, sp_pt.len);
                        }
                    }
                    ap.save_points.erase(ap.save_points.begin() + sp_i);
                }
                if (ap.off >= ap.total) {
                    finalize_active_prefill(rr, step_res.hyb_pf_out_tok[rr], step_res.hyb_pf_out_lp[rr]);
                }
            }
            sync_prefill_gauges();
        }
        if (!dec.all_prefill && B >= 64 && !use_f2_dp &&
            g2m::cl5_f2_any_rank_degraded(step_res.rank_fb128_f2, world_size)) {
            ctx.cl1_fb128_f2_steps_total.fetch_add(1, std::memory_order_relaxed);
        }
        if (!any_prefill && !use_f2_dp && B <= 16) {
            const auto telem_post = backend.cluster_telemetry();
            uint64_t max_cp_after = telem_post.hbm_r0.code_pool_used_bytes;
            for (int r = 0; r < world_size; ++r) {
                if (telem_post.rank_code_pool_used[r] > max_cp_after) {
                    max_cp_after = telem_post.rank_code_pool_used[r];
                }
            }
            const bool actual_tree6 = (dk_dec.k_ver == 6) && (step_res.out_used_batch_tree != 0);
            const bool skip_t_ema = (dec.all_pre_draft != 0);
            ctx.smart_dyn_k.observe_step_timing(B_eff, dk_dec.k_ver, actual_tree6, dk_dec.eff_ctx_pos,
                                                dk_step_ms, max_cp_after, skip_t_ema,
                                                dk_dec.is_stoch_regime, dk_dec.prior_ms_sel);
            ctx.dp_skew.smart_dyn_k_regime.store(dk_dec.is_stoch_regime ? uint8_t{1} : uint8_t{0},
                                                 std::memory_order_relaxed);
            ctx.smart_dyn_k_cur_gauge.store(dk_dec.k_ver, std::memory_order_relaxed);
            ctx.smart_dyn_k_k_sum.fetch_add(uint64_t(dk_dec.k_ver), std::memory_order_relaxed);
            ctx.smart_dyn_k_steps_total.fetch_add(1, std::memory_order_relaxed);
            if (actual_tree6) ctx.smart_dyn_k_tree6_steps.fetch_add(1, std::memory_order_relaxed);
            else if (dk_dec.k_ver == 1) ctx.smart_dyn_k_k1_steps.fetch_add(1, std::memory_order_relaxed);
            else if (dk_dec.k_ver == 2) ctx.smart_dyn_k_k2_steps.fetch_add(1, std::memory_order_relaxed);
            else if (dk_dec.k_ver == 3) ctx.smart_dyn_k_k3_steps.fetch_add(1, std::memory_order_relaxed);
            else if (dk_dec.k_ver == 4) ctx.smart_dyn_k_k4_steps.fetch_add(1, std::memory_order_relaxed);
            else ctx.smart_dyn_k_k6_steps.fetch_add(1, std::memory_order_relaxed);
            if (dk_dec.switched) ctx.smart_dyn_k_transitions.fetch_add(1, std::memory_order_relaxed);
            if (dk_dec.is_probe) ctx.smart_dyn_k_k1_probes.fetch_add(1, std::memory_order_relaxed);
        }
        for (int r = 0; r < sched_world; ++r) {
            int act_r = 0;
            for (int s = 0; s < B_eff; ++s) {
                if (!slots[r][s]) continue;
                ++act_r;
                if (arena->dec_slots[r][s].is_prefill) {
                    auto& req = slots[r][s];
                    req->tail_prefill_us.fetch_add(dp_step_us, std::memory_order_relaxed);
                    req->pf_off += int(arena->dec_slots[r][s].pf_take);
                    req->pos = req->pf_off;
                    if (arena->dec_slots[r][s].pf_final) {
                        req->prefilling = false;
                        const bool need_free =
                            deliver_first_token_async(r, s, step_res.out_tokens[r][s],
                                                      step_res.out_logprobs[r][s], /*defer_free=*/true);
                        post_dp_pf_saves.push_back({r, s, need_free});
                    }
                } else {
                    if (dec.mtp_varlen_enable) {
                        ctx.total_mtp_verify_tokens.fetch_add(uint64_t(step_res.out_verify_len[r][s]),
                                                             std::memory_order_relaxed);
                        ctx.total_mtp_verify_slots.fetch_add(1, std::memory_order_relaxed);
                    }
                    const int n_em = int(step_res.out_count[r][s]);
                    if (n_em >= 1) {
                        ctx.spec_acc_hist[std::clamp(n_em, 1, 6) - 1].fetch_add(1, std::memory_order_relaxed);
                    }
                    if (!dec.all_prefill && n_dec_slots_step > 0) {
                        slots[r][s]->record_decode_step_concurrency(n_dec_slots_step);
                    }
                    dec_toks_r[r] += uint64_t(std::max(0, n_em));
                    if (arena->dec_slots[r][s].has_pre_draft) {
                        const int d_pl = std::clamp(
                            std::min(dp_pre_draft_len[r][s], std::max(0, dk_dec.k_ver - 1)), 0, 5);
                        slots[r][s]->pl_gate.observe_pl_step(n_em);
                        slots[r][s]->dyn_k_slot.observe_pl_bypass(n_em, d_pl);
                        if (d_pl > 0) ctx.smart_dyn_k.observe_pl_accept(n_em, d_pl);
                        const uint64_t n_acc_u64 = uint64_t(std::max(0, n_em));
                        ctx.prompt_lookup_tokens_accepted.fetch_add(n_acc_u64, std::memory_order_relaxed);
                        if (dp_lkp_super_mask[r][s]) {
                            ctx.prompt_lookup_super_tokens_accepted.fetch_add(n_acc_u64,
                                                                             std::memory_order_relaxed);
                        }
                    } else {
                        slots[r][s]->pl_gate.observe_mtp_step();
                        const int d_av = int(step_res.out_draft_avail[r][s]);
                        slots[r][s]->dyn_k_slot.observe_spec_step(n_em, d_av,
                                                                  step_res.out_conf_valid[r][s] != 0,
                                                                  step_res.out_conf_p1[r][s],
                                                                  step_res.out_conf_p_eff[r][s],
                                                                  slots[r][s]->in_thinking);
                    }
                    deliver_burst(r, s, step_res.out_multi[r][s], step_res.out_multi_logprobs[r][s], n_em, true);
                }
            }
            act_slots_r[r] = act_r;
        }
        {
            uint64_t sp_att = 0, sp_hit = 0, sp_fb = 0, g_calls = 0, g_act = 0, g_full = 0;
            for (int r = 0; r < sched_world && r < int(g2m::kStepFrameMaxRanks); ++r) {
                sp_att += step_res.step_sparse_verify_attempts[r];
                sp_hit += step_res.step_sparse_verify_hits[r];
                sp_fb += step_res.step_sparse_verify_fallbacks[r];
                g_calls += step_res.step_tp4_gather_calls[r];
                g_act += step_res.step_tp4_gather_rows_actual[r];
                g_full += step_res.step_tp4_gather_rows_full_batch[r];
            }
            ctx.dp_skew.record_sparse_verify(sp_att, sp_hit, sp_fb, g_calls, g_act, g_full);
            if (sp_fb > 0) {
                const uint64_t tot_fb = ctx.dp_skew.sparse_verify_fallbacks.load(std::memory_order_relaxed);
                if (tot_fb <= 10u || (tot_fb % 100u) < sp_fb) {
                    const double saved_pct = (g_full > 0 && g_act <= g_full)
                        ? (100.0 * double(g_full - g_act) / double(g_full))
                        : 0.0;
                    std::fprintf(stderr,
                                 "[g2m][sparse-verify] fallback slots=%llu (cum=%llu) hits=%llu/%llu "
                                 "tp4_gather_rows=%llu/%llu (saved=%.1f%%)\n",
                                 (unsigned long long)sp_fb, (unsigned long long)tot_fb,
                                 (unsigned long long)sp_hit, (unsigned long long)sp_att,
                                 (unsigned long long)g_act, (unsigned long long)g_full, saved_pct);
                }
            }
        }
        publish_dp_skew();
    } else {
        const bool dp_pf_time = any_prefill;
        const auto t_dp_step0 = dp_pf_time ? std::chrono::steady_clock::now()
                                           : std::chrono::steady_clock::time_point{};
        auto& ctrl = begin_frame(g2m::StepFrameKind::DecodeDp);
        ctrl.body.dec_dp = dec;
        const g2m::StepFrameResult dec_res = submit_frame_capture();
        const uint64_t dp_step_us =
            dp_pf_time ? uint64_t(std::max<int64_t>(
                             0, std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - t_dp_step0).count()))
                       : 0ull;
        for (int r = 0; r < sched_world; ++r) {
            int act_r = 0;
            for (int s = 0; s < B_eff; ++s) {
                if (!slots[r][s]) continue;
                ++act_r;
                if (arena->dec_slots[r][s].is_prefill) {
                    slots[r][s]->tail_prefill_us.fetch_add(dp_step_us, std::memory_order_relaxed);
                } else {
                    if (!dec.all_prefill && n_dec_slots_step > 0) {
                        slots[r][s]->record_decode_step_concurrency(n_dec_slots_step);
                    }
                    dec_toks_r[r] += 1ull;
                }
                const int32_t nt = dec_res.out_tokens[r][s];
                const float lp = dec_res.out_logprobs[r][s];
                deliver_burst(r, s, &nt, &lp, 1, false);
            }
            act_slots_r[r] = act_r;
        }
        publish_dp_skew();
    }

    flush_deliveries(round_deliveries);
    run_mid_decode_snapshots();
    for (const auto& item : post_dp_pf_saves) {
        if (auto& req = slots[item.r][item.s]) {
            if (!req->cancelled.load(std::memory_order_acquire) && !req->cb_tripped && pfx_enabled &&
                radix_dir && req->req_prompt_logprobs < 0) {
                const int p_save = strict_prompt_save_pos(int(req->prompt_ids.size()));
                const bool rmin_ok = (req->replay_min_pos == 0) || ((p_save - req->replay_min_pos) >= 128);
                if (p_save >= PrefixKvLayout::kBlockTokens && p_save > req->last_saved_pfx_len && rmin_ok) {
                    if (maybe_save_prefix(item.s, single_dp ? -1 : item.r, req->prompt_ids.data(), p_save,
                                          req->replay_min_pos, /*full_40l=*/true,
                                          /*is_post_decode=*/false, nullptr, nullptr, nullptr,
                                          nullptr, /*allow_async=*/false, /*is_think_save=*/false,
                                          req)) {
                        req->last_saved_pfx_len = p_save;
                    }
                }
            }
            if (item.need_free) free_slot(item.r, item.s, /*allow_post_decode=*/false);
        }
    }
    const double dt_dec_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    last_decode_step_ms = dt_dec_s * 1000.0;
    const uint64_t gen_after = ctx.total_gen_tokens.load(std::memory_order_relaxed);
    if (gen_after > gen_before) record_decode_tps(gen_after - gen_before, dt_dec_s);
    sync_kv_tokens_gauge();
    if (lazy_park_enabled) tick_lazy_park(mono_now_ns());
}

}  // namespace g2m
