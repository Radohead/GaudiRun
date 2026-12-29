// SPDX-License-Identifier: Apache-2.0
// Scheduler module: W4.9 Section-2 one-shot/micro prefill, equal-length DP prefill waves and the
// Escape-PF heterogeneous fixed-bucket wave. Phase 2: typed StepFrame dispatch (no legacy cmds).
#include "serving_cluster_core.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <utility>
#include <vector>

namespace g2m {

namespace {

// Stage optional guided-spec bytes into an arena buffer; optionally report the need_tok0 flag.
size_t stage_guided(char* dst, const std::shared_ptr<ClusterRequestState>& req, uint8_t* out_need0 = nullptr) {
    const size_t glen = std::min(req->guided_wire_spec.size(), kClusterMaxGuidedSpecBytes);
    if (glen > 0) std::memcpy(dst, req->guided_wire_spec.data(), glen);
    if (out_need0) *out_need0 = (glen > 0 && req->guided_need_tok0) ? uint8_t{1} : uint8_t{0};
    return glen;
}

// Fail-closed per-TP-group prefix-load success check on the StepFrame result slab.
bool pfx_load_ok_for(const g2m::StepFrameResult& res, int r, int tp_sz, int world_size) noexcept {
    if (res.pfx_load_ok == 0) return false;
    for (int wr = r * tp_sz; wr < std::min(world_size, (r + 1) * tp_sz); ++wr) {
        if (res.pfx_load_rank_ok[wr] == 0) return false;
    }
    return true;
}

int lcp_pair_len(const std::vector<int32_t>& a, const std::vector<int32_t>& b) noexcept {
    const size_t lim = std::min(a.size(), b.size());
    size_t k = 0;
    while (k + 64 <= lim && std::memcmp(a.data() + k, b.data() + k, 64 * sizeof(int32_t)) == 0) k += 64;
    while (k < lim && a[k] == b[k]) ++k;
    return int(k);
}

}  // namespace

void ClusterScheduler::run_section2_and_dp_waves(std::vector<ClusterPlaced>& placed) {
    if (placed.empty()) return;
    const int dec_min_cap_cfg = ccaps.decode_linear_token_cap;
    std::vector<uint8_t> done_pf(placed.size(), 0);

    // SlotPrepare (`pf_slice` payload, tokens in the arena): bind history + guided; start_off = -1
    // keeps the existing KV intact, reset_slot = 1 restarts the slot.
    auto send_slot_prepare = [&](const ClusterPlaced& p, int32_t start_off, bool reset_sl) {
        const auto& ids = p.req->prompt_ids;
        auto& pf = begin_frame(g2m::StepFrameKind::SlotPrepare).body.pf_slice;
        pf.target_rank = single_dp ? -1 : p.r;
        pf.target_slot = p.s;
        pf.reset_slot = reset_sl ? uint8_t{1} : uint8_t{0};
        pf.start_off = start_off;
        pf.n_tokens = int32_t(ids.size());
        pf.use_dp_buf = 0; pf.vl_span_cnt = 0;
        if (!ids.empty()) std::memcpy(arena->pf_tokens, ids.data(), ids.size() * sizeof(int32_t));
        pf.guided_len = int32_t(stage_guided(arena->pf_guided_spec, p.req, &pf.guided_need_tok0));
        pf.guided_bind = 1;
        pf.guided_replay_start = guided_replay_start_for(p.req);
        submit_frame();
    };
    // PrefixLoad: radix block list in the block-slot arena, prompt tokens in pf_tokens.
    auto send_prefix_load = [&](const ClusterPlaced& pl, const PrefixRadixDir::MatchResult& rh) {
        auto& px = begin_frame(g2m::StepFrameKind::PrefixLoad).body.prefix;
        px.cache_id = rh.ckpt_id;
        px.len = rh.prefix_len; px.replay_min_pos = rh.replay_min_pos;
        px.slot = pl.s; px.owner_rank = single_dp ? -1 : pl.r;
        px.first_block = 0; px.num_blocks = int32_t(rh.block_slots.size());
        px.ckpt_slot = rh.ckpt_slot; px.ckpt_bytes = rh.ckpt_bytes;
        px.full_40l = rh.full_40l ? uint8_t{1} : uint8_t{0};
        px.use_radix = 1; px.shm_share = 1;
        px.has_tokens = 1; px.evict_cnt = 0;
        for (size_t b = 0; b < rh.block_slots.size(); ++b) arena->pfx_block_slots[b] = rh.block_slots[b];
        std::memcpy(arena->pf_tokens, pl.req->prompt_ids.data(),
                    pl.req->prompt_ids.size() * sizeof(int32_t));
        return submit_frame_capture();
    };
    // Radix checkpoint lease + running pin for a restore candidate, and its abort path.
    auto begin_prefix_pin = [&](ClusterPlaced& pl, uint64_t ckpt_id) {
        if (ccaps.host_kv_offload && ckpt_id != 0) {
            pl.req->prefix_lease_id = radix_dir->acquire_lease_for_ckpt(ckpt_id);
        }
        if (ckpt_id != 0) update_req_radix_pin(pl.req, ckpt_id, /*running=*/true);
        sync_radix_gauges();
    };
    auto abort_prefix_restore = [&](ClusterPlaced& pl) {
        if (pl.req->prefix_lease_id != 0) {
            radix_dir->release_lease(pl.req->prefix_lease_id);
            pl.req->prefix_lease_id = 0;
            sync_radix_gauges();
        }
        update_req_radix_pin(pl.req, 0, /*running=*/true);
    };
    // Save a DP-prefilled prompt into the shared Radix cache (post-wave, before deliver_first_token).
    auto save_dp_prompt = [&](const ClusterPlaced& pl, int tot_r, int rmin,
                              const std::vector<VlPrefixSpan>* pl_vl, bool require_progress) {
        if (!pfx_enabled || !radix_dir) return;
        if (tot_r < PrefixKvLayout::kBlockTokens) return;
        const int p_save = strict_prompt_save_pos(tot_r);
        if (p_save < PrefixKvLayout::kBlockTokens) return;
        if (require_progress && p_save <= pl.req->last_saved_pfx_len) return;
        if (!(rmin == 0 || (p_save - rmin) >= 128)) return;
        uint64_t dp_cid = 0;
        if (maybe_save_prefix(pl.s, pl.r, pl.req->prompt_ids.data(), p_save, rmin, /*full_40l=*/true,
                              /*is_post_decode=*/false, &pl.req->own_prefix_hash_h1,
                              &pl.req->own_prefix_hash_h2, &dp_cid, pl_vl,
                              /*allow_async=*/false, /*is_think_save=*/false, pl.req)) {
            pl.req->last_saved_pfx_len = p_save;
            if (dp_cid != 0) update_req_radix_pin(pl.req, dp_cid, /*running=*/true);
        }
    };

    // W4.9 Unified StepPlanRouter (Section 2): delta <= 48 -> DpIsPrefillMicro, delta in (48, 512]
    // on single_dp -> 1-shot PrefillSlice; a clean 1-shot with ITL headroom >= 80ms harvests the
    // next short tail (yage #2).
    if (http_batch_prefill && (active_count > 0 || placed.size() >= 2)) {
        auto note_pfx_parked_hit = [&](uint64_t prompt_toks, uint64_t saved_toks) {
            if (!pfx_enabled) return;
            ctx.pfx_prompt_toks_gauge.fetch_add(prompt_toks, std::memory_order_relaxed);
            ctx.pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
            ctx.pfx_saved_toks_gauge.fetch_add(saved_toks, std::memory_order_relaxed);
            ctx.pfx_last_restore_us_gauge.store(0ull, std::memory_order_relaxed);
            ctx.pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
        };
        // Shared post-admission state for a "prefilling" (chunked / micro) launch.
        auto mark_prefilling = [&](ClusterPlaced& pl, int off, int rmin, int last_saved, bool need_reset,
                                   PromptCacheSource src, uint64_t rst_us, bool set_cached) {
            reserved_mask[pl.r][pl.s] = false;
            pl.req->prefilling = true;
            pl.req->pf_off = off; pl.req->pf_need_reset = need_reset;
            pl.req->pos = off; pl.req->replay_min_pos = rmin;
            pl.req->last_saved_pfx_len = last_saved; pl.req->c1_replicated = false;
            if (set_cached) pl.req->cached_prompt_tokens.store(off, std::memory_order_relaxed);
            pl.req->cache_source.store(uint8_t(src), std::memory_order_relaxed);
            pl.req->restore_us.store(rst_us, std::memory_order_relaxed);
            pl.req->stage_upload_us.store(0ull, std::memory_order_relaxed);
            pl.req->tail_prefill_us.store(0ull, std::memory_order_relaxed);
            pl.req->prefill_stage_used.store(false, std::memory_order_relaxed);
            slots[pl.r][pl.s] = pl.req;
            ++active_count;
        };
        auto run_oneshot_sec2 = [&](ClusterPlaced& pl, int start_off, int rmin, bool reset_sl,
                                    int last_saved_pfx, PromptCacheSource src_tag, uint64_t restore_us_val,
                                    bool need_stage_reclaim) {
            const size_t plen = pl.req->prompt_ids.size();
            const KvBudgetInfo kb_st = live_kv_budget();
            const int st_f = (need_stage_reclaim && lazy_park_enabled && ccaps.kv_paged &&
                              ccaps.host_kv_offload && kb_st.stage_max_seq > 0 &&
                              int(plen) <= kb_st.stage_max_seq)
                                 ? KvGeometry::stage_frames_for(int(plen))
                                 : 0;
            if (st_f > 0) {
                reclaim_parked_for(pl.r, 0, 0, 0ull, st_f, mono_now_ns(), pl.s,
                                   /*stage_need_includes_pages=*/false);
            }
            auto& pf = begin_frame(g2m::StepFrameKind::PrefillSlice).body.pf_slice;
            pf.target_rank = pl.r; pf.target_slot = pl.s;
            pf.n_tokens = int32_t(plen);
            pf.start_off = start_off; pf.end_off = int32_t(plen);
            pf.replay_min_pos = rmin; pf.reset_slot = reset_sl ? uint8_t{1} : uint8_t{0};
            pf.is_final_slice = 1; pf.interior_cnt = 0; pf.vl_span_cnt = 0;
            pf.use_dp_buf = 0; pf.use_dummy = 0; pf.replicate_slot0 = 0; pf.want_prompt_logprobs = 0;
            pf.sp = pl.req->sp; pf.sp.seed = pl.req->next_seed();
            std::memcpy(arena->pf_tokens, pl.req->prompt_ids.data(), plen * sizeof(int32_t));
            pf.guided_len = int32_t(stage_guided(arena->pf_guided_spec, pl.req, &pf.guided_need_tok0));
            pf.guided_bind = 1;
            pf.guided_replay_start = guided_replay_start_for(pl.req);
            const auto t_pf0 = std::chrono::steady_clock::now();
            if (restore_us_val == 0ull) pl.req->record_queue_wait_at(t_pf0);
            const g2m::StepFrameResult os_res = submit_frame_capture();
            const uint64_t pf_wall_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_pf0).count());
            charge_pf_stolen(pf_wall_us, pl.req.get());
            const uint64_t up_us = os_res.pf_stage_upload_us;
            pl.req->cached_prompt_tokens.store(start_off, std::memory_order_relaxed);
            pl.req->cache_source.store(uint8_t(src_tag), std::memory_order_relaxed);
            pl.req->restore_us.store(restore_us_val, std::memory_order_relaxed);
            pl.req->stage_upload_us.store(up_us, std::memory_order_relaxed);
            pl.req->tail_prefill_us.store(pf_wall_us > up_us ? (pf_wall_us - up_us) : 0ull,
                                          std::memory_order_relaxed);
            pl.req->prefill_stage_used.store(os_res.pf_stage_used != 0, std::memory_order_relaxed);
            pl.req->prefilling = false;
            pl.req->pf_off = int(plen); pl.req->pf_need_reset = false;
            pl.req->pos = int(plen); pl.req->replay_min_pos = rmin;
            pl.req->last_saved_pfx_len = last_saved_pfx; pl.req->c1_replicated = false;
            reserved_mask[pl.r][pl.s] = false;
            slots[pl.r][pl.s] = pl.req;
            ++active_count;
            ctx.active_gauge.store(active_count, std::memory_order_relaxed);
            if (deliver_first_token(pl.r, pl.s, os_res.out_tokens[pl.r][pl.s],
                                    os_res.out_logprobs[pl.r][pl.s], /*defer_free=*/false)) {
                free_slot(pl.r, pl.s, /*allow_post_decode=*/false);
            }
        };
        const double est_itl_headroom = std::max(0.0, 200.0 - last_decode_step_ms);
        const KvBudgetInfo sec2_kb = live_kv_budget();
        bool sec2_any_admitted = false;
        int oneshot_in_tick = 0;
        constexpr int kMaxOneShotPerTick = 4;
        for (size_t i = 0; i < placed.size(); ++i) {
            auto& pl = placed[i];
            const size_t plen = pl.req->prompt_ids.size();
            if (pl.req->req_prompt_logprobs >= 0) continue;
            if (req_has_vl(*pl.req)) continue;
            if (plen == 0) continue;
            if (int(plen) + ccaps.verify_block_k > gen_seq_cap) continue;
            if (ccaps.kv_paged &&
                KvGeometry::pages_for_tokens(int(plen) + ccaps.verify_block_k) > pl.req->kv_reserved_pages)
                continue;
            auto make_rin = [&](int cached_len, StepPlanRouter::PrefillSource src) {
                StepPlanRouter::StepRouteInput rin;
                rin.prompt_len = int(plen);
                rin.cached_len = cached_len;
                rin.decode_linear_cap = dec_min_cap_cfg;
                rin.stage_max_seq = sec2_kb.stage_max_seq;
                rin.has_stage = (sec2_kb.stage_max_seq > 0);
                rin.source = src;
                rin.active_decode = active_count;
                rin.topology = router_topo;
                rin.active_prefill_busy = false;
                rin.est_itl_headroom_ms = est_itl_headroom;
                return rin;
            };
            if (pl.resumed_from_park) {
                const int start_off = pl.resume_start_off;
                const int rmin = pl.resume_replay_min_pos;
                const int delta = int(plen) - start_off;
                if (start_off <= 0 || delta <= 0) continue;
                if (rmin != 0 && (start_off - rmin) < 128) continue;
                const auto rdec =
                    StepPlanRouter::route(make_rin(start_off, StepPlanRouter::PrefillSource::Parked));
                if (rdec.action == StepPlanRouter::StepRouteAction::DpIsPrefillMicro &&
                    delta <= batch_pf_max_len) {
                    if (delta > StepPlanRouter::kDpIsPrefillMaxDelta) {
                        ctx.dp_is_prefill_over48_total.fetch_add(1, std::memory_order_relaxed);
                    }
                    send_slot_prepare(pl, int32_t(start_off), /*reset_sl=*/false);
                    done_pf[i] = 1;
                    mark_prefilling(pl, start_off, rmin, pl.resume_last_saved_pfx_len, false,
                                    PromptCacheSource::Parked, 0ull, /*set_cached=*/true);
                    pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
                    pl.saved_park_meta = ParkedSlotMeta{};
                    sec2_any_admitted = true;
                    ctx.park_resumes_total.fetch_add(1, std::memory_order_relaxed);
                    note_pfx_parked_hit(uint64_t(plen), uint64_t(start_off));
                    continue;
                }
                if (single_dp && rdec.action == StepPlanRouter::StepRouteAction::OneShotPrefillSlice) {
                    done_pf[i] = 1;
                    pl.saved_park_meta = ParkedSlotMeta{};
                    ctx.park_resumes_total.fetch_add(1, std::memory_order_relaxed);
                    note_pfx_parked_hit(uint64_t(plen), uint64_t(start_off));
                    run_oneshot_sec2(pl, start_off, rmin, /*reset_sl=*/false, pl.resume_last_saved_pfx_len,
                                     PromptCacheSource::Parked, 0ull, rdec.use_stage);
                    sec2_any_admitted = true;
                    if (!rdec.skip_cooldown_harvest_next || ++oneshot_in_tick >= kMaxOneShotPerTick) break;
                    continue;
                }
                continue;
            }
            const int hit_probe = probe_hit_len(pl.req->prompt_ids);
            if (hit_probe > 0) {
                if (!pfx_enabled || !radix_dir) continue;
                PrefixRadixDir::MatchResult radix_hit =
                    radix_dir->find_best(pl.req->prompt_ids, replay_tail, nullptr);
                if (!radix_hit.evicted_slots.empty()) dispatch_local_evicts(radix_hit.evicted_slots);
                sync_radix_gauges();
                const int rdelta = radix_hit.found ? (int(plen) - radix_hit.prefix_len) : -1;
                const auto rdec = StepPlanRouter::route(make_rin(
                    radix_hit.prefix_len,
                    radix_hit.full_40l ? StepPlanRouter::PrefillSource::RadixFull40L
                                       : StepPlanRouter::PrefillSource::RadixPartial));
                const bool route_micro =
                    (rdec.action == StepPlanRouter::StepRouteAction::DpIsPrefillMicro) &&
                    (rdelta > 0 && rdelta <= batch_pf_max_len);
                const bool route_oneshot =
                    single_dp && (rdec.action == StepPlanRouter::StepRouteAction::OneShotPrefillSlice) &&
                    (rdelta > 0 && rdelta <= StepPlanRouter::kOneShotMaxDelta);
                const bool hit_ok =
                    radix_hit.found && (route_micro || route_oneshot) &&
                    (radix_hit.full_40l || route_oneshot) && radix_hit.ckpt_slot >= 0 &&
                    radix_hit.ckpt_bytes > 0 && !radix_hit.block_slots.empty() &&
                    radix_hit.prefix_len > 0 && radix_hit.prefix_len < int(plen) &&
                    (!radix_hit.full_40l || radix_hit.replay_min_pos == 0 ||
                     (radix_hit.prefix_len - radix_hit.replay_min_pos) >= 128);
                if (!hit_ok) continue;
                begin_prefix_pin(pl, radix_hit.ckpt_id);
                const auto t_rst0 = std::chrono::steady_clock::now();
                pl.req->record_queue_wait_at(t_rst0);
                const g2m::StepFrameResult px_res = send_prefix_load(pl, radix_hit);
                if (!pfx_load_ok_for(px_res, pl.r, tp_sz, world_size)) {
                    abort_prefix_restore(pl);
                    ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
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
                done_pf[i] = 1;
                if (route_oneshot) {
                    run_oneshot_sec2(pl, radix_hit.prefix_len, radix_hit.replay_min_pos, /*reset_sl=*/false,
                                     radix_hit.prefix_len, PromptCacheSource::Radix, rst_us, rdec.use_stage);
                    sec2_any_admitted = true;
                    if (!rdec.skip_cooldown_harvest_next || ++oneshot_in_tick >= kMaxOneShotPerTick) break;
                    continue;
                }
                if (rdelta > StepPlanRouter::kDpIsPrefillMaxDelta) {
                    ctx.dp_is_prefill_over48_total.fetch_add(1, std::memory_order_relaxed);
                }
                // Micro residual over the restored KV: bind hist/guided (start_off = -1 keeps the KV).
                send_slot_prepare(pl, -1, /*reset_sl=*/false);
                mark_prefilling(pl, radix_hit.prefix_len, radix_hit.replay_min_pos, radix_hit.prefix_len,
                                false, PromptCacheSource::Radix, rst_us, /*set_cached=*/true);
                sec2_any_admitted = true;
                continue;
            }
            const auto rdec = StepPlanRouter::route(make_rin(0, StepPlanRouter::PrefillSource::Cold));
            if (single_dp && rdec.action == StepPlanRouter::StepRouteAction::OneShotPrefillSlice &&
                plen <= size_t(StepPlanRouter::kOneShotMaxDelta)) {
                done_pf[i] = 1;
                if (pfx_enabled) {
                    ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                    ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                }
                run_oneshot_sec2(pl, 0, 0, /*reset_sl=*/true, 0, PromptCacheSource::None, 0ull,
                                 rdec.use_stage);
                sec2_any_admitted = true;
                if (!rdec.skip_cooldown_harvest_next || ++oneshot_in_tick >= kMaxOneShotPerTick) break;
                continue;
            }
            if (rdec.action != StepPlanRouter::StepRouteAction::DpIsPrefillMicro ||
                plen > size_t(batch_pf_max_len)) {
                continue;
            }
            if (int(plen) > StepPlanRouter::kDpIsPrefillMaxDelta) {
                ctx.dp_is_prefill_over48_total.fetch_add(1, std::memory_order_relaxed);
            }
            // Plan 2A: Cold micro prompt (<= 48 tokens); guided/penalty prompts pre-reset the slot here.
            bool need_reset_in_dp = true;
            if (!pl.req->guided_wire_spec.empty() || pl.req->sp.has_penalties()) {
                send_slot_prepare(pl, -1, /*reset_sl=*/true);
                need_reset_in_dp = false;
            }
            done_pf[i] = 1;
            mark_prefilling(pl, 0, 0, 0, need_reset_in_dp, PromptCacheSource::None, 0ull,
                            /*set_cached=*/false);
            pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
            sec2_any_admitted = true;
            if (pfx_enabled) {
                ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (sec2_any_admitted) {
            if (slots[0][0]) slots[0][0]->c1_replicated = false;
            ctx.active_gauge.store(active_count, std::memory_order_relaxed);
            sync_kv_tokens_gauge();
        }
    }

    // DP waves: equal-length PrefillDpWave first, then the W4.9 Escape-PF hetero fixed-bucket wave.
    for (size_t i = 0; i < placed.size(); ++i) {
        if (done_pf[i] || !placed[i].req) continue;
        const size_t plen = placed[i].req->prompt_ids.size();
        const auto* i_vl =
            placed[i].req->vl_prefix_spans.empty() ? nullptr : &placed[i].req->vl_prefix_spans;
        const int i_hit = (placed[i].req->req_prompt_logprobs < 0)
                              ? probe_hit_len(placed[i].req->prompt_ids, i_vl)
                              : 0;
        const bool i_prefer_cache =
            (i_hit >= PrefixKvLayout::kBlockTokens) && (i_hit >= 512 || (i_hit * 4 >= int(plen)));
        // DP wave of distinct ranks sharing `plen` (never bypassing substantial prefix hits or huge
        // shared-LCP long prompts); DP2xTP4 keeps <=128 pure-text prompts on the sp4 path.
        const size_t dp_exact_max = ccaps.is_dp2_tp4
                                        ? std::min(kDpPfMaxLen, size_t(DpHeteroWavePacker::kDp2Tp4MaxBucket))
                                        : kDpPfMaxLen;
        const bool dp_pf_len_ok =
            (plen <= dp_exact_max) && (plen <= kClusterMaxDpPfTokens) &&
            (!ccaps.is_dp2_tp4 || (i_vl != nullptr) || plen > size_t(batch_pf_max_len));
        int wave_idx[kClusterMaxRanks];
        for (int r = 0; r < kClusterMaxRanks; ++r) wave_idx[r] = -1;
        int wave_cnt = 0;
        if (allow_dp_prefill && sched_world > 1 && !placed[i].resumed_from_park &&
            placed[i].req->req_prompt_logprobs < 0 &&
            placed[i].req->vl_deferred_items.empty() &&
            placed[i].req->vl_rpc_spans.size() <= size_t(kClusterMaxRpcVlSpans) && dp_pf_len_ok &&
            !i_prefer_cache) {
            for (size_t j = i; j < placed.size(); ++j) {
                if (done_pf[j] || placed[j].resumed_from_park) continue;
                if (placed[j].req->req_prompt_logprobs >= 0) continue;
                if (!placed[j].req->vl_deferred_items.empty()) continue;
                if (placed[j].req->vl_rpc_spans.size() > size_t(kClusterMaxRpcVlSpans)) continue;
                if (placed[j].req->prompt_ids.size() != plen) continue;
                const auto* j_vl =
                    placed[j].req->vl_prefix_spans.empty() ? nullptr : &placed[j].req->vl_prefix_spans;
                if (ccaps.is_dp2_tp4 && !j_vl && plen <= size_t(batch_pf_max_len)) continue;
                if (j > i) {
                    const int j_hit = probe_hit_len(placed[j].req->prompt_ids, j_vl);
                    if (j_hit >= PrefixKvLayout::kBlockTokens &&
                        (j_hit >= 512 || (j_hit * 4 >= int(plen)))) {
                        continue;
                    }
                    // Shared >=50% LCP (>=512) on >=1K non-VL prompts: run placed[i] first via sp4 so
                    // placed[j] hits the warmed Radix cache instead of a 40L DP prefill.
                    if (!i_vl && !j_vl && pfx_enabled && radix_dir && plen >= 1024) {
                        const int sh = lcp_pair_len(placed[i].req->prompt_ids, placed[j].req->prompt_ids);
                        if (sh >= 512 && sh * 2 >= int(plen)) continue;
                    }
                }
                const int rr = placed[j].r;
                if (wave_idx[rr] >= 0) continue;
                wave_idx[rr] = int(j);
                ++wave_cnt;
            }
        }

        if (wave_cnt >= 2) {
            if (slots[0][0]) slots[0][0]->c1_replicated = false;
            auto& dp = begin_frame(g2m::StepFrameKind::PrefillDpWave).body.pf_dp;
            dp.hetero_mode = 0; dp.wave_is_slice = 0;
            dp.dp_pf_len = int32_t(plen); dp.bucket_len = int32_t(plen);
            for (int r = 0; r < sched_world; ++r) {
                if (wave_idx[r] >= 0) {
                    const auto& pl = placed[size_t(wave_idx[r])];
                    dp.slot[r] = pl.s; dp.start_off[r] = 0;
                    dp.valid_len[r] = int32_t(plen); dp.total_len[r] = int32_t(plen);
                    dp.replay_min_pos[r] = 0;
                    dp.wave_reset[r] = 1; dp.wave_is_final[r] = 1;
                    dp.sp[r] = pl.req->sp; dp.sp[r].seed = pl.req->next_seed();
                    const int n_vl = std::min<int>(int(pl.req->vl_rpc_spans.size()), kClusterMaxRpcVlSpans);
                    dp.vl_cnt[r] = n_vl;
                    for (int vi = 0; vi < n_vl; ++vi) {
                        arena->dp_pf_vl_spans[r][vi] = pl.req->vl_rpc_spans[size_t(vi)];
                    }
                    std::memcpy(arena->dp_pf_tokens[r], pl.req->prompt_ids.data(),
                                plen * sizeof(int32_t));
                    dp.guided_len[r] = int32_t(stage_guided(arena->dp_pf_guided_spec[r], pl.req,
                                                           &dp.guided_need_tok0[r]));
                    dp.guided_replay_start[r] = guided_replay_start_for(pl.req);
                    done_pf[size_t(wave_idx[r])] = 1;
                    if (pfx_enabled) {
                        ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                        ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                    }
                } else {
                    dp.slot[r] = -1; dp.sp[r] = SamplingParams{};
                    dp.vl_cnt[r] = 0; dp.guided_len[r] = 0; dp.guided_need_tok0[r] = 0;
                    dp.guided_replay_start[r] = 0;
                    dp.total_len[r] = int32_t(plen);
                    dp.wave_reset[r] = 1; dp.wave_is_final[r] = 0;
                    for (size_t k = 0; k < plen; ++k) arena->dp_pf_tokens[r][k] = bos_id;
                }
            }
            const auto t_dp_pf0 = std::chrono::steady_clock::now();
            for (int r = 0; r < sched_world; ++r) {
                if (wave_idx[r] >= 0) placed[size_t(wave_idx[r])].req->record_queue_wait_at(t_dp_pf0);
            }
            const g2m::StepFrameResult dp_res = submit_frame_capture();
            const uint64_t dp_pf_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t_dp_pf0).count());
            charge_pf_stolen(dp_pf_us);
            for (int r = 0; r < sched_world; ++r) {
                if (wave_idx[r] < 0) continue;
                const auto& pl = placed[size_t(wave_idx[r])];
                pl.req->used_dp_wave.store(1u, std::memory_order_relaxed);
                // P1-7: retain vl_shm_leases until terminal free_slot() so OOM EvictAndRequeue stays valid.
                const int rmin = dp_res.out_rmin[pl.r][pl.s];
                pl.req->replay_min_pos = rmin;
                pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
                pl.req->cache_source.store(uint8_t(PromptCacheSource::None), std::memory_order_relaxed);
                pl.req->restore_us.store(0ull, std::memory_order_relaxed);
                pl.req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                pl.req->tail_prefill_us.store(dp_pf_us, std::memory_order_relaxed);
                pl.req->prefill_stage_used.store(false, std::memory_order_relaxed);
                save_dp_prompt(pl, int(plen), rmin,
                               pl.req->vl_prefix_spans.empty() ? nullptr : &pl.req->vl_prefix_spans,
                               /*require_progress=*/false);
                reserved_mask[pl.r][pl.s] = false;
                slots[pl.r][pl.s] = pl.req;
                ++active_count;
                ctx.active_gauge.store(active_count, std::memory_order_relaxed);
                (void)deliver_first_token(pl.r, pl.s, dp_res.out_tokens[pl.r][pl.s],
                                          dp_res.out_logprobs[pl.r][pl.s]);
            }
        } else {
            // W4.9 Escape-PF: hetero fixed-bucket PrefillDpWave over distinct DP ranks (mixed lengths +
            // Parked/Radix residual tails; fill >= 50% or waited >= 3s, bucket % 4 == 0).
            bool ran_hetero_wave = false;
            if (allow_dp_prefill && sched_world > 1) {
                const int h_wave_cap =
                    ccaps.is_dp2_tp4 ? DpHeteroWavePacker::kDp2Tp4MaxBucket : DpHeteroWavePacker::kDp8MaxBucket;
                const auto hw_now = std::chrono::steady_clock::now();
                int h_idx[kClusterMaxRanks];
                int h_start[kClusterMaxRanks]{}, h_rmin[kClusterMaxRanks]{}, h_last_saved[kClusterMaxRanks]{};
                int h_vlen[kClusterMaxRanks]{};
                uint8_t h_final[kClusterMaxRanks]{};
                PromptCacheSource h_src[kClusterMaxRanks]{};
                uint64_t h_rst_us[kClusterMaxRanks]{};
                PrefixRadixDir::MatchResult h_radix[kClusterMaxRanks]{};
                for (int rr = 0; rr < kClusterMaxRanks; ++rr) h_idx[rr] = -1;
                std::vector<DpHeteroWavePacker::DpWaveSlotSpec> h_specs;
                h_specs.reserve(size_t(sched_world));
                for (size_t j = i; j < placed.size(); ++j) {
                    if (done_pf[j]) continue;
                    auto& pj = placed[j];
                    const size_t jlen = pj.req->prompt_ids.size();
                    if (pj.req->req_prompt_logprobs >= 0) continue;
                    if (req_has_vl(*pj.req)) continue;
                    if (jlen == 0 || jlen > size_t(kClusterMaxDpPfTokens) ||
                        (dec_min_cap_cfg > 0 && int(jlen) > dec_min_cap_cfg)) continue;
                    const int rr = pj.r;
                    if (rr < 0 || rr >= sched_world || h_idx[rr] >= 0) continue;
                    int s_off = 0, rmin_j = 0, lsaved_j = 0;
                    PromptCacheSource src_j = PromptCacheSource::None;
                    PrefixRadixDir::MatchResult rhit_j;
                    if (pj.resumed_from_park) {
                        if (ccaps.host_kv_offload) continue;  // host_kv uses promote_to_dummy
                        s_off = pj.resume_start_off;
                        rmin_j = pj.resume_replay_min_pos;
                        lsaved_j = pj.resume_last_saved_pfx_len;
                        src_j = PromptCacheSource::Parked;
                        if (s_off <= 0 || (s_off & 1) != 0) continue;
                        if (rmin_j != 0 && (s_off - rmin_j) < 128) continue;
                    } else {
                        const int hp = probe_hit_len(pj.req->prompt_ids);
                        if (hp > 0 && pfx_enabled && radix_dir) {
                            rhit_j = radix_dir->find_best(pj.req->prompt_ids, replay_tail, nullptr);
                            if (!rhit_j.evicted_slots.empty()) dispatch_local_evicts(rhit_j.evicted_slots);
                            sync_radix_gauges();
                            if (rhit_j.found && rhit_j.full_40l && rhit_j.ckpt_slot >= 0 &&
                                rhit_j.ckpt_bytes > 0 && !rhit_j.block_slots.empty() &&
                                rhit_j.prefix_len > 0 && rhit_j.prefix_len < int(jlen) &&
                                (rhit_j.prefix_len & 1) == 0 &&
                                (rhit_j.replay_min_pos == 0 ||
                                 (rhit_j.prefix_len - rhit_j.replay_min_pos) >= 128)) {
                                s_off = rhit_j.prefix_len;
                                rmin_j = rhit_j.replay_min_pos;
                                lsaved_j = rhit_j.prefix_len;
                                src_j = PromptCacheSource::Radix;
                            } else {
                                continue;  // Keep partial-Radix hits on the normal SP4/chunked path
                            }
                        } else if (j > i && pfx_enabled && radix_dir && jlen >= 1024 && plen >= 1024) {
                            const int sh = lcp_pair_len(placed[i].req->prompt_ids, pj.req->prompt_ids);
                            if (sh >= 512 && sh * 2 >= int(jlen)) continue;
                        }
                    }
                    const int delta_j = int(jlen) - s_off;
                    if (delta_j <= StepPlanRouter::kDpIsPrefillMaxDelta || delta_j > h_wave_cap) continue;
                    DpHeteroWavePacker::DpWaveSlotSpec sp;
                    sp.dp_rank = rr;
                    sp.start_off = s_off;
                    sp.total_len = delta_j;
                    sp.waited_sec = std::chrono::duration<double>(hw_now - pj.req->t_enqueued).count();
                    sp.is_cold = (s_off == 0);
                    sp.valid = true;
                    h_idx[rr] = int(j);
                    h_start[rr] = s_off; h_rmin[rr] = rmin_j; h_last_saved[rr] = lsaved_j;
                    h_src[rr] = src_j;
                    h_radix[rr] = std::move(rhit_j);
                    h_specs.push_back(sp);
                }
                const auto wplan = DpHeteroWavePacker::plan_wave(h_specs, ccaps.is_dp2_tp4);
                if (wplan.emit && wplan.wave_cnt >= 2 && wplan.bucket_len > 0 &&
                    (wplan.bucket_len % 4) == 0) {
                    // Load any RadixFull40L participants into their own slots before launching the wave.
                    bool all_radix_ok = true;
                    for (int rr = 0; rr < sched_world; ++rr) {
                        if (h_idx[rr] < 0 || h_src[rr] != PromptCacheSource::Radix) continue;
                        auto& pl = placed[size_t(h_idx[rr])];
                        const auto& rh = h_radix[rr];
                        begin_prefix_pin(pl, rh.ckpt_id);
                        const auto t_r0 = std::chrono::steady_clock::now();
                        const g2m::StepFrameResult px_res = send_prefix_load(pl, rh);
                        if (!pfx_load_ok_for(px_res, pl.r, tp_sz, world_size)) {
                            abort_prefix_restore(pl);
                            h_idx[rr] = -1;
                            all_radix_ok = false;
                        } else {
                            h_rst_us[rr] = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t_r0).count());
                            ctx.pfx_last_restore_us_gauge.store(h_rst_us[rr], std::memory_order_relaxed);
                            ctx.pfx_total_restore_us_gauge.fetch_add(h_rst_us[rr], std::memory_order_relaxed);
                            ctx.pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
                            ctx.pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                            ctx.pfx_saved_toks_gauge.fetch_add(uint64_t(rh.prefix_len),
                                                               std::memory_order_relaxed);
                        }
                    }
                    int live_hw = 0;
                    for (int rr = 0; rr < sched_world; ++rr) live_hw += (h_idx[rr] >= 0) ? 1 : 0;
                    if (live_hw >= 2 || (!all_radix_ok && live_hw >= 1)) {
                        if (slots[0][0]) slots[0][0]->c1_replicated = false;
                        auto& dp = begin_frame(g2m::StepFrameKind::PrefillDpWave).body.pf_dp;
                        dp.hetero_mode = 1; dp.wave_is_slice = 0;
                        dp.bucket_len = wplan.bucket_len; dp.dp_pf_len = wplan.bucket_len;
                        for (int rr = 0; rr < sched_world; ++rr) {
                            if (h_idx[rr] >= 0) {
                                const auto& pl = placed[size_t(h_idx[rr])];
                                const int tot_r = int(pl.req->prompt_ids.size());
                                const int s_off = h_start[rr];
                                int vlen = wplan.valid_len[size_t(rr)];
                                uint8_t is_fin = wplan.is_final[size_t(rr)];
                                // Non-final chunks stay even for compressor parity; a 1-tok odd tail
                                // finishes in the next dp_is_prefill micro-step.
                                if (vlen < wplan.bucket_len && (vlen & 1) != 0) { vlen &= ~1; is_fin = 0; }
                                h_vlen[rr] = vlen; h_final[rr] = is_fin;
                                dp.slot[rr] = pl.s; dp.start_off[rr] = s_off;
                                dp.valid_len[rr] = vlen; dp.total_len[rr] = tot_r;
                                dp.replay_min_pos[rr] = h_rmin[rr];
                                dp.wave_reset[rr] = (s_off == 0) ? uint8_t{1} : uint8_t{0};
                                dp.wave_is_final[rr] = is_fin;
                                dp.sp[rr] = pl.req->sp; dp.sp[rr].seed = pl.req->next_seed();
                                dp.vl_cnt[rr] = 0;
                                std::memcpy(arena->dp_pf_tokens[rr], pl.req->prompt_ids.data(),
                                            size_t(tot_r) * sizeof(int32_t));
                                dp.guided_len[rr] = int32_t(stage_guided(arena->dp_pf_guided_spec[rr],
                                                                         pl.req, &dp.guided_need_tok0[rr]));
                                dp.guided_replay_start[rr] = guided_replay_start_for(pl.req);
                                done_pf[size_t(h_idx[rr])] = 1;
                                if (pfx_enabled) {
                                    ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(tot_r), std::memory_order_relaxed);
                                    if (h_src[rr] == PromptCacheSource::None) {
                                        ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                                    } else if (h_src[rr] == PromptCacheSource::Parked) {
                                        ctx.park_resumes_total.fetch_add(1, std::memory_order_relaxed);
                                        ctx.pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                                        ctx.pfx_saved_toks_gauge.fetch_add(uint64_t(s_off), std::memory_order_relaxed);
                                    }
                                }
                            } else {
                                dp.slot[rr] = -1; dp.start_off[rr] = 0; dp.valid_len[rr] = 0;
                                dp.total_len[rr] = wplan.bucket_len; dp.replay_min_pos[rr] = 0;
                                dp.wave_reset[rr] = 1; dp.wave_is_final[rr] = 0;
                                dp.sp[rr] = SamplingParams{};
                                dp.vl_cnt[rr] = 0; dp.guided_len[rr] = 0; dp.guided_need_tok0[rr] = 0;
                                dp.guided_replay_start[rr] = 0;
                            }
                        }
                        const auto t_hw0 = std::chrono::steady_clock::now();
                        for (int rr = 0; rr < sched_world; ++rr) {
                            if (h_idx[rr] >= 0) placed[size_t(h_idx[rr])].req->record_queue_wait_at(t_hw0);
                        }
                        const g2m::StepFrameResult hw_res = submit_frame_capture();
                        ctx.dp_hetero_waves_total.fetch_add(1, std::memory_order_relaxed);
                        const uint64_t hw_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t_hw0).count());
                        charge_pf_stolen(hw_us);
                        for (int rr = 0; rr < sched_world; ++rr) {
                            if (h_idx[rr] < 0) continue;
                            auto& pl = placed[size_t(h_idx[rr])];
                            pl.req->used_dp_wave.store(1u, std::memory_order_relaxed);
                            const int tot_r = int(pl.req->prompt_ids.size());
                            const int rmin = hw_res.out_rmin[pl.r][pl.s];
                            pl.req->replay_min_pos = rmin;
                            pl.req->cached_prompt_tokens.store(h_start[rr], std::memory_order_relaxed);
                            pl.req->cache_source.store(uint8_t(h_src[rr]), std::memory_order_relaxed);
                            pl.req->restore_us.store(h_rst_us[rr], std::memory_order_relaxed);
                            pl.req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                            pl.req->tail_prefill_us.store(hw_us, std::memory_order_relaxed);
                            pl.req->prefill_stage_used.store(false, std::memory_order_relaxed);
                            pl.req->last_saved_pfx_len = h_last_saved[rr];
                            pl.saved_park_meta = ParkedSlotMeta{};
                            reserved_mask[pl.r][pl.s] = false;
                            if (h_final[rr] != 0) {
                                save_dp_prompt(pl, tot_r, rmin, nullptr, /*require_progress=*/true);
                                slots[pl.r][pl.s] = pl.req;
                                ++active_count;
                                ctx.active_gauge.store(active_count, std::memory_order_relaxed);
                                (void)deliver_first_token(pl.r, pl.s, hw_res.out_tokens[pl.r][pl.s],
                                                          hw_res.out_logprobs[pl.r][pl.s]);
                            } else {
                                // 1-token odd tail left -> bind hist/guided, dp_is_prefill finishes it.
                                const int new_off = h_start[rr] + h_vlen[rr];
                                send_slot_prepare(pl, -1, /*reset_sl=*/false);
                                pl.req->prefilling = true;
                                pl.req->pf_off = new_off; pl.req->pf_need_reset = false;
                                pl.req->pos = new_off;
                                slots[pl.r][pl.s] = pl.req;
                                ++active_count;
                                ctx.active_gauge.store(active_count, std::memory_order_relaxed);
                            }
                        }
                        sync_kv_tokens_gauge();
                        ran_hetero_wave = true;
                    }
                }
            }
            if (ran_hetero_wave) continue;
            // Fall through to the single-request launcher (owns push-back of still-unlaunched placed
            // items and reservation restore). A non-chunked PrefillSingle returns false so the loop
            // continues and the remaining items can still form a dp_wave=1 / hetero wave.
            done_pf[i] = 1;
            if (launch_single_placed(placed, done_pf, i)) break;
        }
    }
}

}  // namespace g2m
