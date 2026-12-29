// SPDX-License-Identifier: Apache-2.0
// Module: ActivePrefill drain — W7.4 parallel Hetero-DP wave (StepFrameKind::PrefillDpWave) and
// PdCoexistenceController macro cost-adaptive TDM slice (StepFrameKind::PrefillSlice), plus
// interior SWA checkpoint capture and Phase 2 DpSkew prefill telemetry.
#include "serving_cluster_core.hpp"
#include "g2m/agent_4c_policy.hpp"

#include <cstring>
#include <utility>

namespace g2m {

void ClusterScheduler::cancel_active_prefill(int r_ap) {
    if (r_ap < 0 || r_ap >= kClusterMaxRanks || !active_prefills[size_t(r_ap)]) return;
    auto& apc = *active_prefills[size_t(r_ap)];
    // Phase 6 W2.3 (Gaudi2-Cluster 010d8c6): Cancel(save_prefix=True) preserves already-prefilled
    // blocks/checkpoint on client disconnect BEFORE releasing slot KV.
    if (!apc.req->stop_keep_cache.load(std::memory_order_relaxed) && async_snap_worker.running()) {
        async_snap_worker.cancel_queued_for_req(apc.req->id);
    }
    if (apc.req->stop_keep_cache.load(std::memory_order_relaxed) && !apc.req->cb_tripped && pfx_enabled &&
        radix_dir && apc.req->req_prompt_logprobs < 0 && apc.off >= PrefixKvLayout::kBlockTokens) {
        const bool can_40l = (apc.replay_min_pos == 0) || ((apc.off - apc.replay_min_pos) >= 128);
        const int p_save = can_40l ? (apc.off & ~1)
                                   : ((apc.off / PrefixKvLayout::kBlockTokens) * PrefixKvLayout::kBlockTokens);
        const int swa_max_gap = ccaps.prefix_kv_layout.prefix_compact_swa
                                    ? (PrefixKvLayout::kWinCap - PrefixKvLayout::kSwaActRows)
                                    : 128;
        const bool swa_ok = (apc.off - p_save) <= swa_max_gap;
        if (p_save >= PrefixKvLayout::kBlockTokens && p_save > apc.req->last_saved_pfx_len && swa_ok) {
            if (apc.rpc_tokens_dirty || count_active_prefills() > 1) {
                std::memcpy(arena->pf_tokens, apc.req->prompt_ids.data(), size_t(apc.total) * sizeof(int32_t));
                set_rpc_vl_spans(apc.req->vl_rpc_spans);
                for (int rr = 0; rr < sched_world; ++rr) {
                    if (active_prefills[size_t(rr)]) active_prefills[size_t(rr)]->rpc_tokens_dirty = (rr != r_ap);
                }
            }
            const int pf_slot = apc.use_dummy ? dummy_slot : apc.s;
            const int owner_r = (apc.use_dummy || single_dp) ? -1 : apc.r;
            const auto* ap_vl = apc.req->vl_prefix_spans.empty() ? nullptr : &apc.req->vl_prefix_spans;
            if (maybe_save_prefix(pf_slot, owner_r, apc.req->prompt_ids.data(), p_save, apc.replay_min_pos,
                                  /*full_40l=*/can_40l, /*is_post_decode=*/false,
                                  nullptr, nullptr, nullptr, ap_vl,
                                  /*allow_async=*/false, /*is_think_save=*/false, apc.req)) {
                apc.req->last_saved_pfx_len = p_save;
                ctx.pfx_cancel_saves_gauge.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    apc.req->release_vl_shm();
    apc.req->release_vl_deferred_raw();
    if (ccaps.kv_paged || ccaps.host_kv_offload || apc.req->prefix_lease_id != 0) {
        auto release_slot = [&](int target_rank, int slot) {
            auto& op = begin_frame(g2m::StepFrameKind::SlotRelease).body.slot_op;
            op.target_rank = target_rank;
            op.slot_a = slot;
            op.release_a = 1;
            submit_frame();
        };
        if (apc.use_dummy) {
            release_slot(-1, dummy_slot);
            if (apc.req->kv_reserved_pages > 0) {
                release_slot(single_dp ? -1 : apc.r, apc.s);
                apc.req->kv_reserved_pages = 0;
                apc.req->kv_reserved_tokens = 0;
            }
        } else {
            release_slot(single_dp ? -1 : apc.r, apc.s);
            apc.req->kv_reserved_pages = 0;
            apc.req->kv_reserved_tokens = 0;
        }
    }
    if ((apc.req->prefix_lease_id != 0 || apc.req->prefix_pin_id != 0) && radix_dir) {
        std::vector<PrefixRadixDir::EvictedSlot> lease_ev;
        if (apc.req->prefix_lease_id != 0) {
            radix_dir->release_lease(apc.req->prefix_lease_id, &lease_ev);
            apc.req->prefix_lease_id = 0;
        }
        if (apc.req->prefix_pin_id != 0) {
            (void)radix_dir->release_pin(apc.req->prefix_pin_owner_id, apc.req->prefix_pin_id, &lease_ev);
            apc.req->prefix_pin_id = 0;
            apc.req->prefix_pin_owner_id = 0;
        }
        if (!lease_ev.empty()) dispatch_local_evicts(lease_ev);
        sync_radix_gauges();
    }
    if (lazy_park_enabled) {
        lazy_parks[size_t(apc.r)].mark_free(apc.s);
        sync_park_gauges();
    }
    reserved_mask[apc.r][apc.s] = false;
    --rank_load[apc.r];
    if (apc.req->kv_tokens_accounted > 0) {
        rank_kv_tokens[apc.r] = std::max<int64_t>(0, rank_kv_tokens[apc.r] - apc.req->kv_tokens_accounted);
        apc.req->kv_tokens_accounted = 0;
    }
    active_prefills[size_t(r_ap)].reset();
    ap_hybrid_defer_streak[size_t(r_ap)] = 0;
    sync_prefill_gauges();
    if (lazy_park_enabled) run_lazy_park_compaction(mono_now_ns());
}

void ClusterScheduler::finalize_active_prefill(int r_ap, int32_t first_tok, float first_lp) {
    if (r_ap < 0 || r_ap >= kClusterMaxRanks || !active_prefills[size_t(r_ap)]) return;
    auto& ap = *active_prefills[size_t(r_ap)];
    // P1-7: keep vl_shm_leases alive across decode in case OOM EvictAndRequeue recomputes this request;
    // terminal free_slot() / cancel_active_prefill() / ~FrontendRequest() release them deterministically.
    const bool rep_c1 = !ccaps.is_dp2_tp4 && (single_dp || ap.use_dummy) &&
                        (active_count == 0 && ap.r == 0 && ap.s == 0);
    if (!rep_c1 && slots[0][0]) slots[0][0]->c1_replicated = false;
    const int dst_slot = rep_c1 ? 0 : ap.s;
    const bool use_move_handoff = ccaps.kv_paged || ccaps.host_kv_offload;
    if (ap.use_dummy) {
        if (use_move_handoff) {
            auto& op = begin_frame(g2m::StepFrameKind::MoveSlot).body.slot_op;
            op.target_rank = (single_dp || rep_c1) ? -1 : ap.r;
            op.slot_a = dummy_slot;
            op.slot_b = dst_slot;
            op.swap_hist = 0;
            op.release_a = 1;
            op.dst_reserve_tokens = (ap.req->kv_reserved_tokens > 0)
                                        ? ap.req->kv_reserved_tokens
                                        : DecodeReservePolicy::initial_reserve_tokens(
                                              ap.total, ap.req->max_tokens, gen_seq_cap, 0);
            submit_frame();
        } else {
            auto& op = begin_frame(g2m::StepFrameKind::CopySlot).body.slot_op;
            op.slot_a = dummy_slot;
            op.slot_b = dst_slot;
            op.target_rank = (single_dp || rep_c1) ? -1 : ap.r;
            op.seq_len = ap.total;
            submit_frame();
        }
    }
    ap.req->replay_min_pos = ap.replay_min_pos;
    auto do_save_chunked = [&]() {
        if (!pfx_enabled || ap.total < PrefixKvLayout::kBlockTokens) return;
        const int p_save = strict_prompt_save_pos(ap.total);
        const bool rmin_ok = (ap.replay_min_pos == 0) || ((p_save - ap.replay_min_pos) >= 128);
        if (p_save < PrefixKvLayout::kBlockTokens || !rmin_ok) return;
        const int save_slot = (!ap.use_dummy || use_move_handoff) ? dst_slot : dummy_slot;
        const int save_owner = (!ap.use_dummy || use_move_handoff) ? ((single_dp || rep_c1) ? -1 : ap.r) : -1;
        const auto* ap_vl = ap.req->vl_prefix_spans.empty() ? nullptr : &ap.req->vl_prefix_spans;
        // req_ref lets maybe_save_prefix pin the fresh radix lease for the running request.
        if (maybe_save_prefix(save_slot, save_owner, ap.req->prompt_ids.data(), p_save, ap.replay_min_pos,
                              /*full_40l=*/true, /*is_post_decode=*/false,
                              nullptr, nullptr, nullptr, ap_vl,
                              /*allow_async=*/false, /*is_think_save=*/false, ap.req)) {
            ap.req->last_saved_pfx_len = p_save;
            if (!ap.pending_interior_caps.empty() && radix_dir) {
                for (const auto& cap : ap.pending_interior_caps) {
                    if (radix_dir->attach_interior_ckpt(ap.req->prompt_ids.data(), cap.prefix_len,
                                                       /*rmin=*/cap.prefix_len, cap.ckpt_blob.data(),
                                                       cap.ckpt_blob.size(), nullptr, ap_vl)) {
                        ctx.pfx_interior_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                ap.pending_interior_caps.clear();
                sync_radix_gauges();
            }
        }
    };
    if (!kDeferPfxSave) do_save_chunked();
    reserved_mask[ap.r][ap.s] = false;
    slots[ap.r][ap.s] = ap.req;
    ap.req->c1_replicated = rep_c1;
    ++active_count;
    ctx.active_gauge.store(active_count, std::memory_order_relaxed);
    sync_kv_tokens_gauge();
    const bool need_free_chunked =
        deliver_first_token(ap.r, ap.s, first_tok, first_lp, /*defer_free=*/kDeferPfxSave);
    if (kDeferPfxSave && !ap.req->cancelled.load(std::memory_order_acquire)) do_save_chunked();
    if (need_free_chunked) free_slot(ap.r, ap.s, /*allow_post_decode=*/false);
    sync_kv_tokens_gauge();
    active_prefills[size_t(r_ap)].reset();
    ap_hybrid_defer_streak[size_t(r_ap)] = 0;
    sync_prefill_gauges();
    if (lazy_park_enabled) run_lazy_park_compaction(mono_now_ns());
}

bool ClusterScheduler::is_ap_hybrid_eligible(int r_ap) const noexcept {
    if (r_ap < 0 || r_ap >= sched_world || !active_prefills[size_t(r_ap)] || !ctx.hybrid_batch_enabled ||
        !use_spec || !ccaps.supports_hybrid_step) {
        return false;
    }
    const auto& apc = *active_prefills[size_t(r_ap)];
    // Ironclad multi-DP invariant: never run single-rank Hybrid PF into a replicated dummy_slot!
    if (!single_dp && apc.use_dummy) return false;
    if (req_has_vl(*apc.req) || apc.req->req_prompt_logprobs >= 0) {
        return false;
    }
    if (apc.off >= apc.total) return false;
    // Guided OOM recompute exceeding dp_pf_tokens capacity routes through standalone PrefillSlice
    // so workers always have full [guided_replay_start .. total) in arena->pf_tokens.
    if (guided_replay_start_for(apc.req) > 0 && apc.total > int(kClusterMaxDpPfTokens)) {
        return false;
    }
    // W7.4 B-5: no replay_min_pos gate — per-wave/shared w_min SRF tags are wired in attn/hyb plans.
    if (apc.req->cancelled.load(std::memory_order_acquire) ||
        ctx.stop_sched.load(std::memory_order_acquire)) {
        return false;
    }
    return true;
}

bool ClusterScheduler::any_ap_hybrid_eligible() const noexcept {
    for (int rr = 0; rr < sched_world; ++rr) {
        if (is_ap_hybrid_eligible(rr)) return true;
    }
    return false;
}

void ClusterScheduler::run_active_prefill_step(bool& out_coex_allow_hybrid,
                                            std::array<bool, kClusterMaxRanks>& out_ap_deferred_to_hybrid) {
    out_coex_allow_hybrid = false;
    out_ap_deferred_to_hybrid.fill(false);
    last_prefill_slice_ms = 0.0;
    for (int rr = 0; rr < sched_world; ++rr) {
        if (!active_prefills[size_t(rr)]) continue;
        if (active_prefills[size_t(rr)]->req->cancelled.load(std::memory_order_acquire) ||
            ctx.stop_sched.load(std::memory_order_acquire)) {
            yield_after_long_prefix_load = false;
            cancel_active_prefill(rr);
        }
    }
    if (!any_active_prefill()) return;
    const auto t_pf_slice_start = std::chrono::steady_clock::now();
    int pend_pf_now = 0;
    {
        std::lock_guard<std::mutex> lk(ctx.q_mu);
        for (const auto& pr : ctx.pending_q) {
            if (pr && !pr->cancelled.load(std::memory_order_acquire)) ++pend_pf_now;
        }
    }
    const bool is_4c_lite_hyb = !backend.hybrid_step_code_pool_ready(256);
    const bool hyb_rdy_128 = backend.hybrid_step_code_pool_ready(128);
    int min_pf_rem = std::numeric_limits<int>::max();
    int max_pf_tot = 0;
    for (int rr = 0; rr < sched_world; ++rr) {
        if (!active_prefills[size_t(rr)]) continue;
        const auto& apr = *active_prefills[size_t(rr)];
        min_pf_rem = std::min(min_pf_rem, apr.total - apr.off);
        max_pf_tot = std::max(max_pf_tot, apr.total);
    }
    if (min_pf_rem == std::numeric_limits<int>::max()) min_pf_rem = 0;
    const bool hyb_q_ramp = HybridBudgetController::should_queue_ramp_escape(active_count, pend_pf_now, min_pf_rem,
                                                                            max_pf_tot, is_4c_lite_hyb);

    // Lane B-4C-AGENT S0: single pure-function active-slice policy (explicit override verbatim,
    // 4c TP4xEP4 interactive dynamic [1024..2048] with active >= 4 pressed strictly to 1024).
    g2m::agent_4c::ActiveSlicePolicyInput as_in;
    as_in.explicit_override = (ctx.ccfg.user_chunk_active_slice_toks > 0) || ctx.slice_env_explicit;
    as_in.throughput_profile = throughput_profile;
    as_in.requested_active_slice = chunk_active_slice_toks;
    as_in.chunk_slice_toks = chunk_slice_toks;
    as_in.active_decode = active_count;
    as_in.pending_prefill = pend_pf_now + count_active_prefills();
    as_in.cur_share_pct = cur_share_pct;
    as_in.slice_hint_toks = cur_slice_hint;
    as_in.single_dp = single_dp;
    as_in.tp4 = tp4;
    as_in.world_size = world_size;
    const auto as_dec = g2m::agent_4c::decide_active_slice(as_in);

    // Contract 2: PdCoexistenceController governs Hybrid vs Macro Cost-Adaptive TDM & yield rounds.
    PdCoexistenceController::Input coex_in;
    coex_in.active_decode = active_count;
    coex_in.pending_prefill = as_in.pending_prefill;
    coex_in.hybrid_enabled = ctx.hybrid_batch_enabled;
    coex_in.hybrid_eligible = any_ap_hybrid_eligible();
    coex_in.hybrid_code_pool_ready = hyb_rdy_128;
    coex_in.queue_ramp_escape = hyb_q_ramp;
    coex_in.slice_hint = as_dec.dynamic_engaged ? 0 : cur_slice_hint;
    coex_in.user_pinned_slice = as_dec.user_pinned;
    coex_in.base_active_slice_toks = (as_dec.active_slice_toks > 0) ? as_dec.active_slice_toks : 4096;
    coex_in.min_macro_slice_toks = as_dec.dynamic_engaged
                                       ? g2m::agent_4c::kFloorActiveSliceToks
                                       : g2m::sp_min_align_macro_toks(tp4, world_size);
    coex_in.target_pause_ms = as_dec.target_pause_ms;
    const auto coex_dec = ctx.pd_coex_ctl.evaluate(coex_in);
    const int eff_active_slice_toks =
        as_dec.dynamic_engaged
            ? std::max(g2m::agent_4c::kFloorActiveSliceToks,
                       std::min(as_dec.active_slice_toks, coex_dec.macro_slice_toks))
            : ((as_dec.active_slice_toks >= 1024 && !as_dec.user_pinned)
                   ? std::min(as_dec.active_slice_toks, coex_dec.macro_slice_toks)
                   : as_dec.active_slice_toks);
    out_coex_allow_hybrid = coex_dec.use_hybrid;
    cur_min_decode_yield_rounds = coex_dec.min_decode_yield_rounds;
    last_macro_slice_toks = as_dec.dynamic_engaged ? eff_active_slice_toks : coex_dec.macro_slice_toks;
    ctx.pd_coex_state_gauge.store(int(coex_dec.state), std::memory_order_relaxed);
    ctx.tdm_adaptive_slice_gauge.store(last_macro_slice_toks, std::memory_order_relaxed);

    int standalone_r = -1;
    if (yield_after_long_prefix_load && active_count > 0) {
        // yage #3: Yield 1 decode turn after >=16K Radix prefix load before slicing!
        yield_after_long_prefix_load = false;
        return;
    }
    yield_after_long_prefix_load = false;
    bool can_defer_shape = false;
    if (active_count > 0 && coex_dec.use_hybrid) {
        int max_sp1_pre = 1;
        bool any_micro_pf = false;
        for (int rr = 0; rr < sched_world; ++rr) {
            for (int ss = 0; ss < slots_per_rank; ++ss) {
                if (!slots[rr][ss]) continue;
                if (ss + 1 > max_sp1_pre) max_sp1_pre = ss + 1;
                if (slots[rr][ss]->prefilling) any_micro_pf = true;
            }
        }
        int b_pre = (max_sp1_pre <= 2 && tp4 && single_dp) ? 2 : std::min(max_dp_bucket, max_sp1_pre);
        if (b_pre > 2 && b_pre <= 4) b_pre = 4;
        else if (b_pre > 4 && b_pre <= 8) b_pre = 8;
        else if (b_pre > 8 && b_pre <= 16) b_pre = 16;
        else if (b_pre > 16) b_pre = 32;
        const int t_ver_pre = b_pre * k_fold_for_batch(b_pre);
        const int n_dec_pad_pre = ((t_ver_pre + 15) / 16) * 16;
        const int t_cap_pre = is_4c_lite_hyb ? 128 : 256;
        can_defer_shape = (!any_micro_pf && b_pre <= 16 && n_dec_pad_pre < t_cap_pre);
    }
    if ((active_count == 0 || hyb_q_ramp) && ctx.hybrid_batch_enabled) {
        HybridBudgetInput hin_esc;
        hin_esc.active_decode = active_count;
        hin_esc.pending_prefill = pend_pf_now;
        hin_esc.pf_remaining = min_pf_rem;
        hin_esc.pf_pos_end = max_pf_tot;
        hin_esc.is_4c_lite = is_4c_lite_hyb;
        hin_esc.enabled = true;
        const auto hdec_esc = ctx.hybrid_budget_ctl.update(hin_esc);
        ctx.hybrid_mode_gauge.store(int(hdec_esc.mode), std::memory_order_relaxed);
        for (int rr = 0; rr < sched_world; ++rr) ap_hybrid_defer_streak[size_t(rr)] = 0;
    } else if (can_defer_shape) {
        for (int rr = 0; rr < sched_world; ++rr) {
            if (is_ap_hybrid_eligible(rr) && ap_hybrid_defer_streak[size_t(rr)] < 2) {
                out_ap_deferred_to_hybrid[size_t(rr)] = true;
            }
        }
    }
    for (int rr = 0; rr < sched_world; ++rr) {
        if (active_prefills[size_t(rr)] && !out_ap_deferred_to_hybrid[size_t(rr)]) {
            standalone_r = rr;
            break;
        }
    }
    const int solo_slice_toks = g2m::sp_solo_slice_toks(chunk_slice_toks, tp4, world_size);
    const int cur_slice_toks = (active_count > 0) ? eff_active_slice_toks : solo_slice_toks;

    // W7.4: Parallel Hetero-DP Drain (PrefillDpWave, hetero_mode=1, wave_is_slice=1).
    // Avoids the dp_res_cap=16 (run_forward_dynamic) cliff when private-slot multi-DP active_prefills
    // drain without hybrid fusion (e.g. active_count==0 or defer_streak>=2).
    if (!single_dp && !tp4 && !any_dummy_active_prefill() && standalone_r >= 0) {
        const int dec_cap_w = ccaps.decode_linear_token_cap;
        const int cap_w = (active_count > 0) ? std::min(2048, std::max(1024, cur_slice_toks)) : 2048;
        std::array<int, kClusterMaxRanks> wave_want{};
        std::array<int, kClusterMaxRanks> wave_sp_idx{};
        wave_sp_idx.fill(-1);
        int n_wave = 0;
        int max_want = 0;
        int sum_valid = 0;
        for (int rr = 0; rr < sched_world; ++rr) {
            if (!active_prefills[size_t(rr)] || out_ap_deferred_to_hybrid[size_t(rr)]) continue;
            auto& apr = *active_prefills[size_t(rr)];
            if (ccaps.host_kv_offload && apr.total > dec_cap_w) continue;
            // Guided OOM-recomputed requests starting before apr.off route via standalone PrefillSlice.
            const int g_rep_w = guided_replay_start_for(apr.req);
            if (g_rep_w > 0 && g_rep_w < apr.off) continue;
            if ((apr.off & 1) != 0 || (apr.total - apr.off) < 2) continue;
            int want = std::min(apr.total - apr.off, cap_w);
            int sp_hit = -1;
            for (size_t k = 0; k < apr.save_points.size(); ++k) {
                const auto& sp_pt = apr.save_points[k];
                if (sp_pt.len > apr.off && sp_pt.len <= apr.off + want) {
                    want = sp_pt.len - apr.off;
                    sp_hit = int(k);
                    break;
                }
            }
            want &= ~1;
            if (sp_hit >= 0 && (apr.off + want) != apr.save_points[size_t(sp_hit)].len) sp_hit = -1;
            if (want < 2) continue;
            wave_want[size_t(rr)] = want;
            wave_sp_idx[size_t(rr)] = sp_hit;
            if (want > max_want) max_want = want;
            sum_valid += want;
            ++n_wave;
        }
        if (n_wave >= 1) {
            const int bucket_len =
                (max_want >= 256) ? std::min(2048, ((max_want + 255) / 256) * 256)
                                  : (max_want >= 128 ? (max_want == 128 ? 128 : 256)
                                                     : std::max(4, ((max_want + 3) / 4) * 4));
            // Seed slot_hist[ap.s] once for any wave rank resumed with unseeded history.
            for (int rr = 0; rr < sched_world; ++rr) {
                if (wave_want[size_t(rr)] <= 0) continue;
                auto& apr = *active_prefills[size_t(rr)];
                if (apr.off > 0 && !apr.hist_seeded && !apr.need_reset) {
                    const bool use_dp_seed = (apr.off <= int(kClusterMaxDpPfTokens));
                    if (use_dp_seed) {
                        std::memcpy(arena->dp_pf_tokens[0], apr.req->prompt_ids.data(),
                                    size_t(apr.off) * sizeof(int32_t));
                    } else {
                        std::memcpy(arena->pf_tokens, apr.req->prompt_ids.data(),
                                    size_t(apr.off) * sizeof(int32_t));
                        for (int r2 = 0; r2 < sched_world; ++r2) {
                            if (active_prefills[size_t(r2)]) {
                                active_prefills[size_t(r2)]->rpc_tokens_dirty = (r2 != rr);
                            }
                        }
                    }
                    // SlotPrepare seeds slot_hist through the pf_slice payload (start_off=-1 => no slice).
                    auto& pfs = begin_frame(g2m::StepFrameKind::SlotPrepare).body.pf_slice;
                    pfs.target_rank = apr.r;
                    pfs.target_slot = apr.s;
                    pfs.reset_slot = 0;
                    pfs.start_off = -1;
                    pfs.n_tokens = apr.off;
                    pfs.use_dp_buf = use_dp_seed ? 1 : 0;
                    pfs.guided_bind = 0;
                    submit_frame();
                    apr.hist_seeded = true;
                }
            }
            auto& pfd = begin_frame(g2m::StepFrameKind::PrefillDpWave).body.pf_dp;
            pfd.hetero_mode = 1;
            pfd.wave_is_slice = 1;
            pfd.bucket_len = bucket_len;
            pfd.dp_pf_len = bucket_len;
            for (int rr = 0; rr < sched_world; ++rr) {
                const int want = wave_want[size_t(rr)];
                pfd.guided_len[rr] = 0;
                pfd.guided_need_tok0[rr] = 0;
                pfd.guided_replay_start[rr] = 0;
                if (want <= 0) {
                    pfd.slot[rr] = -1;
                    pfd.start_off[rr] = 0;
                    pfd.valid_len[rr] = 0;
                    pfd.total_len[rr] = bucket_len;
                    pfd.replay_min_pos[rr] = 0;
                    pfd.wave_reset[rr] = 1;
                    pfd.wave_is_final[rr] = 0;
                    pfd.sp[rr] = SamplingParams{};
                    continue;
                }
                auto& apr = *active_prefills[size_t(rr)];
                const bool is_fin = (apr.off + want >= apr.total);
                std::memcpy(arena->dp_pf_tokens[rr], apr.req->prompt_ids.data() + apr.off,
                            size_t(want) * sizeof(int32_t));
                pfd.slot[rr] = apr.s;
                pfd.start_off[rr] = apr.off;
                pfd.valid_len[rr] = want;
                pfd.total_len[rr] = apr.total;
                pfd.replay_min_pos[rr] = apr.replay_min_pos;
                pfd.wave_reset[rr] = apr.need_reset ? 1 : 0;
                pfd.wave_is_final[rr] = is_fin ? 1 : 0;
                pfd.sp[rr] = apr.req->sp;
                if (is_fin) {
                    pfd.sp[rr].seed = apr.req->next_seed();
                    const size_t glen = std::min(apr.req->guided_wire_spec.size(), kClusterMaxGuidedSpecBytes);
                    pfd.guided_len[rr] = int32_t(glen);
                    pfd.guided_need_tok0[rr] = (glen > 0 && apr.req->guided_need_tok0) ? 1 : 0;
                    pfd.guided_replay_start[rr] = guided_replay_start_for(apr.req);
                    if (glen > 0) {
                        std::memcpy(arena->dp_pf_guided_spec[rr], apr.req->guided_wire_spec.data(), glen);
                    }
                }
            }
            const auto t_hw0 = std::chrono::steady_clock::now();
            const g2m::StepFrameResult wave_res = submit_frame_capture();
            const uint64_t hw_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_hw0).count());
            ctx.dp_hetero_waves_total.fetch_add(1, std::memory_order_relaxed);
            charge_pf_stolen(hw_us);
            if (sum_valid >= 1024 && hw_us > 0) {
                ctx.pd_coex_ctl.cost_cal.observe(sum_valid, double(hw_us) * 1e-6);
            }
            for (int rr = 0; rr < sched_world; ++rr) {
                const int want = wave_want[size_t(rr)];
                if (want <= 0 || !active_prefills[size_t(rr)]) continue;
                auto& apr = *active_prefills[size_t(rr)];
                // Phase 2 DpSkew telemetry: every dispatched prefill rank is accounted.
                ctx.dp_skew.prefill_steps[rr].fetch_add(1, std::memory_order_relaxed);
                ctx.dp_skew.prefill_tokens[rr].fetch_add(uint64_t(want), std::memory_order_relaxed);
                apr.req->tail_prefill_us.fetch_add(hw_us, std::memory_order_relaxed);
                apr.off += want;
                apr.replay_min_pos = wave_res.out_rmin[rr][apr.s];
                apr.need_reset = false;
                apr.hist_seeded = true;
                apr.bypasses_since_slice = 0;
                ap_hybrid_defer_streak[size_t(rr)] = 0;
                if (apr.req->cancelled.load(std::memory_order_acquire) ||
                    ctx.stop_sched.load(std::memory_order_acquire)) {
                    cancel_active_prefill(rr);
                    continue;
                }
                const int sp_i = wave_sp_idx[size_t(rr)];
                if (sp_i >= 0 && sp_i < int(apr.save_points.size())) {
                    const auto& sp_pt = apr.save_points[size_t(sp_i)];
                    const int rt_cfg = replay_tail;
                    const int min_21l = (rt_cfg > 0) ? rt_cfg : 256;
                    const bool ok_save = sp_pt.full_40l
                                             ? (apr.replay_min_pos == 0 || (sp_pt.len - apr.replay_min_pos) >= 128)
                                             : ((apr.total - sp_pt.len) >= min_21l);
                    if (ok_save) {
                        if (maybe_save_prefix(apr.s, apr.r, apr.req->prompt_ids.data(), sp_pt.len,
                                              apr.replay_min_pos, sp_pt.full_40l,
                                              /*is_post_decode=*/false, nullptr, nullptr, nullptr,
                                              nullptr, /*allow_async=*/false, /*is_think_save=*/false,
                                              apr.req)) {
                            apr.req->last_saved_pfx_len = std::max(apr.req->last_saved_pfx_len, sp_pt.len);
                        }
                    }
                    apr.save_points.erase(apr.save_points.begin() + sp_i);
                }
                if (apr.off >= apr.total) {
                    finalize_active_prefill(rr, wave_res.out_tokens[rr][apr.s], wave_res.out_logprobs[rr][apr.s]);
                }
            }
            sync_prefill_gauges();
            standalone_r = -1;
            last_prefill_slice_ms = double(hw_us) / 1000.0;
        }
    }

    if (standalone_r >= 0) {
        auto& ap = *active_prefills[size_t(standalone_r)];
        ap_hybrid_defer_streak[size_t(standalone_r)] = 0;
        // Topology-aware SP4/SP8 alignment threshold (TP4=4096, 8c DP8xEP8=1024); on 8c DP2xTP4
        // interactive (slice=512 < 4096) alignment is intentionally skipped (Gate 9 anti-jitter).
        int slice_limit = g2m::sp_aligned_slice_limit(ap.off, ap.total, cur_slice_toks, tp4, world_size);
        bool hyb_split_yoco_tail = false;
        if (!single_dp && !ap.use_dummy && ccaps.host_kv_offload) {
            // Keep multi-DP ResumeParked under host_kv inside dynamic chunk size (<128) so owner
            // (pos=ap.off) and non-owner dummy (pos=0) always execute lockstep collective sizes.
            const int dp_res_cap = BorrowAndParkPolicy::dp_resume_slice_cap(ccaps.decode_linear_token_cap);
            slice_limit = std::min(slice_limit, ap.off + dp_res_cap);
        } else {
            const int absorb_cap = (cur_slice_toks >= 1024) ? 256 : 64;
            if (slice_limit < ap.total && (ap.total - slice_limit) <= absorb_cap) slice_limit = ap.total;
            // Gate 9 anti-stall boundary: align encoder->40L YOCO tail transition to a 128-token
            // boundary, then run the 40-layer tail in <=128-token slices.
            const int yoco_start_split =
                (ap.total >= 512) ? (((ap.total - 256) / 256) * 256) : std::max(0, ap.total - 256);
            hyb_split_yoco_tail =
                (ctx.hybrid_batch_enabled && active_count > 0 && ap.total > 512 && ap.off >= yoco_start_split);
            if ((((active_count > 0 && as_dec.yoco_tail_split) ||
                  (cur_slice_toks > 0 && cur_slice_toks <= 512)) &&
                 ap.total > 512) ||
                hyb_split_yoco_tail) {
                const int yoco_tail_128 = ((ap.total - 256) / 128) * 128;
                if (ap.off < yoco_tail_128 && slice_limit > yoco_tail_128) {
                    slice_limit = yoco_tail_128;
                } else if (ap.off >= yoco_tail_128 || hyb_split_yoco_tail) {
                    int tail_lim = std::min(ap.total, ap.off + 128);
                    const bool can_cross_ov = ((ap.off - ap.initial_off) >= 256);
                    if (!hyb_split_yoco_tail && !can_cross_ov && tail_lim < ap.total &&
                        (ap.total - tail_lim) < 128) {
                        tail_lim = ap.total;
                    }
                    slice_limit = std::min(slice_limit, tail_lim);
                }
            }
        }
        // Restore prompt tokens if a HoL bypass or another rank overwrote the shared RPC buffer.
        if (ap.rpc_tokens_dirty || count_active_prefills() > 1) {
            std::memcpy(arena->pf_tokens, ap.req->prompt_ids.data(), size_t(ap.total) * sizeof(int32_t));
            for (int rr = 0; rr < sched_world; ++rr) {
                if (active_prefills[size_t(rr)]) active_prefills[size_t(rr)]->rpc_tokens_dirty = (rr != standalone_r);
            }
        }
        int32_t final_tok = 0;
        float final_lp = 0.0f;
        while (ap.off < slice_limit) {
            if (ap.req->cancelled.load(std::memory_order_acquire) ||
                ctx.stop_sched.load(std::memory_order_acquire)) {
                break;
            }
            int sp_idx = -1;
            int sub_end = slice_limit;
            for (size_t k = 0; k < ap.save_points.size(); ++k) {
                const auto& sp = ap.save_points[k];
                if (sp.len > ap.off && sp.len <= slice_limit) {
                    sp_idx = int(k);
                    sub_end = sp.len;
                    break;
                }
            }
            bool armed_interior = false;
            bool sp_will_save = false;
            if (ap.off < sub_end) {
                auto& pf = begin_frame(g2m::StepFrameKind::PrefillSlice).body.pf_slice;
                pf.target_rank = ap.r;
                pf.target_slot = ap.s;
                pf.n_tokens = ap.total;
                pf.replicate_slot0 = 0;
                pf.want_prompt_logprobs = 0;
                pf.use_dp_buf = 0;
                pf.use_dummy = ap.use_dummy ? 1 : 0;
                pf.sp = ap.req->sp;
                set_rpc_vl_spans(ap.req->vl_rpc_spans);
                pf.vl_span_cnt = int(std::min<size_t>(ap.req->vl_rpc_spans.size(), kClusterMaxRpcVlSpans));
                const bool is_final = (sub_end == ap.total);
                if (is_final) {
                    pf.sp.seed = ap.req->next_seed();
                    const size_t glen = std::min(ap.req->guided_wire_spec.size(), kClusterMaxGuidedSpecBytes);
                    pf.guided_len = int32_t(glen);
                    pf.guided_bind = 1;
                    pf.guided_need_tok0 = (glen > 0 && ap.req->guided_need_tok0) ? 1 : 0;
                    pf.guided_replay_start = guided_replay_start_for(ap.req);
                    if (glen > 0) {
                        std::memcpy(arena->pf_guided_spec, ap.req->guided_wire_spec.data(), glen);
                    }
                } else {
                    pf.guided_len = 0;
                    pf.guided_bind = 0;
                    pf.guided_need_tok0 = 0;
                    pf.guided_replay_start = 0;
                }
                pf.start_off = ap.off;
                pf.end_off = sub_end;
                pf.replay_min_pos = ap.replay_min_pos;
                pf.reset_slot = ap.need_reset ? 1 : 0;
                const bool can_cross_ov128 = is_final && ((ap.off - ap.initial_off) >= 256);
                pf.is_final_slice = uint8_t((is_final ? 1 : 0) | (can_cross_ov128 ? 2 : 0));
                pf.interior_cnt = 0;
                sp_will_save = (sp_idx >= 0 && !ap.save_points[size_t(sp_idx)].full_40l);
                if (ap.off == 0 && !ap.interior_pos.empty() && sub_end >= 4096 && (sp_will_save || is_final)) {
                    int cnt = 0;
                    for (int ip : ap.interior_pos) {
                        if (ip < sub_end && cnt < 4) pf.interior_pos[cnt++] = ip;
                    }
                    pf.interior_cnt = cnt;
                    armed_interior = (cnt > 0);
                }
                ap.interior_pos.clear();
                const auto t_slice0 = std::chrono::steady_clock::now();
                const g2m::StepFrameResult slice_res = submit_frame_capture();
                const uint64_t slice_exec_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_slice0).count());
                const int slice_obs_toks = sub_end - ap.off;
                ctx.dp_skew.prefill_steps[ap.r].fetch_add(1, std::memory_order_relaxed);
                ctx.dp_skew.prefill_tokens[ap.r].fetch_add(uint64_t(std::max(0, slice_obs_toks)),
                                                           std::memory_order_relaxed);
                if (slice_obs_toks >= 128 && slice_exec_us > 0) {
                    ctx.pd_coex_ctl.cost_cal.observe(slice_obs_toks, double(slice_exec_us) * 1e-6);
                }
                charge_pf_stolen(slice_exec_us, ap.req.get());
                const uint64_t up_us = slice_res.pf_stage_upload_us;
                ap.req->stage_upload_us.fetch_add(up_us, std::memory_order_relaxed);
                ap.req->tail_prefill_us.fetch_add((slice_exec_us > up_us) ? (slice_exec_us - up_us) : 0ull,
                                                  std::memory_order_relaxed);
                if (slice_res.pf_stage_used != 0) {
                    ap.req->prefill_stage_used.store(true, std::memory_order_relaxed);
                }
                ap.off = sub_end;
                sync_prefill_gauges();
                ap.need_reset = false;
                ap.bypasses_since_slice = 0;
                ap.replay_min_pos = slice_res.out_rmin[ap.r][ap.s];
                if (is_final) {
                    final_tok = slice_res.out_tokens[ap.r][ap.s];
                    final_lp = slice_res.out_logprobs[ap.r][ap.s];
                }
                // yage #4: immediate mid-prefill disconnect reclamation right after the slice.
                if (ap.req->cancelled.load(std::memory_order_acquire) ||
                    ctx.stop_sched.load(std::memory_order_acquire)) {
                    break;
                }
            }
            if (sp_idx >= 0) {
                const auto& sp = ap.save_points[size_t(sp_idx)];
                const int rt_cfg = replay_tail;
                const int min_21l = (rt_cfg > 0) ? rt_cfg : 256;
                const bool ok_save = sp.full_40l ? (ap.replay_min_pos == 0 || (sp.len - ap.replay_min_pos) >= 128)
                                                 : ((ap.total - sp.len) >= min_21l);
                if (ok_save) {
                    const int pf_slot = ap.use_dummy ? dummy_slot : ap.s;
                    const int owner_r = (ap.use_dummy || single_dp) ? -1 : ap.r;
                    const auto* ap_vl = ap.req->vl_prefix_spans.empty() ? nullptr : &ap.req->vl_prefix_spans;
                    maybe_save_prefix(pf_slot, owner_r, ap.req->prompt_ids.data(), sp.len, ap.replay_min_pos,
                                      sp.full_40l, /*is_post_decode=*/false,
                                      nullptr, nullptr, nullptr, ap_vl,
                                      /*allow_async=*/false, /*is_think_save=*/false, ap.req);
                }
                ap.save_points.erase(ap.save_points.begin() + sp_idx);
            }
            // Never run two consecutive standalone sub-slices inside one tick under Hybrid YOCO tail.
            if (hyb_split_yoco_tail) break;
            // Attach zero-cost non-splitting interior checkpoints captured on Rank 0 from sp4_kv_glob.
            if (armed_interior && radix_dir) {
                auto caps = backend.take_interior_swa_captures();
                const auto* ap_vl = ap.req->vl_prefix_spans.empty() ? nullptr : &ap.req->vl_prefix_spans;
                if (sp_will_save) {
                    for (const auto& cap : caps) {
                        if (radix_dir->attach_interior_ckpt(ap.req->prompt_ids.data(), cap.prefix_len,
                                                           /*rmin=*/cap.prefix_len, cap.ckpt_blob.data(),
                                                           cap.ckpt_blob.size(), nullptr, ap_vl)) {
                            ctx.pfx_interior_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    sync_radix_gauges();
                } else {
                    for (auto& cap : caps) ap.pending_interior_caps.push_back(std::move(cap));
                }
            }
        }
        if (ap.req->cancelled.load(std::memory_order_acquire)) {
            cancel_active_prefill(standalone_r);
        } else if (ap.off >= ap.total) {
            finalize_active_prefill(standalone_r, final_tok, final_lp);
        }
        last_prefill_slice_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf_slice_start).count();
    }
}

}  // namespace g2m
