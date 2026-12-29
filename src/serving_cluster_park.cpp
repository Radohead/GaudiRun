// SPDX-License-Identifier: Apache-2.0
// ClusterScheduler module: four-state lazy parking, per-rank KV/host admission accounting, slot
// lifecycle (free / park / compact), NC-2 idle conservation audit and 8c cross-DP park migration.
// Phase 2 Layer-2 StepFrame wired: every dispatch goes through begin_frame() + submit_frame().
#include "serving_cluster_core.hpp"
#include "g2m/agent_4c_policy.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace g2m {

// ---------------------------------------------------------------------------
// Per-rank admission resource accounting (worst case across the TP group).
// ---------------------------------------------------------------------------

int ClusterScheduler::rank_admit_free_now(int r) const noexcept {
    if (!ccaps.kv_paged) return std::numeric_limits<int>::max() / 2;
    const ClusterTelemetrySnapshot tm = backend.cluster_telemetry();
    if (r < 0 || r >= sched_world) return tm.kv_budget.admission_free_pages;
    const int r0 = r * tp_sz;
    const int r1 = std::min(world_size, r0 + tp_sz);
    int mn = std::numeric_limits<int>::max() / 2;
    for (int wr = r0; wr < r1; ++wr) {
        const int v = (wr == 0) ? tm.kv_budget.admission_free_pages : int(tm.rank_admit_free[wr]);
        if (v < mn) mn = v;
    }
    return mn;
}

bool ClusterScheduler::peers_have_dummy_pages(int owner_r, int need_pages, bool require_admit) const noexcept {
    if (single_dp || !ccaps.kv_paged || need_pages <= 0) return true;
    const ClusterTelemetrySnapshot tm = backend.cluster_telemetry();
    for (int rr = 0; rr < sched_world; ++rr) {
        if (rr == owner_r) continue;
        const int r0 = rr * tp_sz;
        const int r1 = std::min(world_size, r0 + tp_sz);
        for (int wr = r0; wr < r1; ++wr) {
            const int admit_free = (wr == 0) ? tm.kv_budget.admission_free_pages
                                             : int(tm.rank_admit_free[wr]);
            int phys_free = admit_free;
            if (wr == 0) {
                phys_free = tm.kv_budget.free_frames;
            } else if (wr < int(tm.per_rank_hbm.size()) && tm.per_rank_hbm[size_t(wr)].valid &&
                       tm.per_rank_hbm[size_t(wr)].kv_pool_total_frames > 0u) {
                const auto& pr = tm.per_rank_hbm[size_t(wr)];
                phys_free = (pr.kv_pool_total_frames >= pr.kv_pool_used_frames)
                                ? int(pr.kv_pool_total_frames - pr.kv_pool_used_frames)
                                : 0;
            }
            if (phys_free < need_pages) return false;
            if (require_admit && admit_free < need_pages) return false;
        }
    }
    return true;
}

uint64_t ClusterScheduler::rank_host_priv_now(int r) const noexcept {
    if (!ccaps.host_kv_offload) return 0ull;
    const ClusterTelemetrySnapshot tm = backend.cluster_telemetry();
    if (r < 0 || r >= sched_world) return tm.kv_budget.host_private_bytes;
    const int r0 = r * tp_sz;
    const int r1 = std::min(world_size, r0 + tp_sz);
    uint64_t mx = 0ull;
    for (int wr = r0; wr < r1; ++wr) {
        const uint64_t v = (wr == 0) ? tm.kv_budget.host_private_bytes : tm.rank_host_priv[wr];
        if (v > mx) mx = v;
    }
    return mx;
}

// ---------------------------------------------------------------------------
// Phase 4A Wave 4 + Phase 6 W1.3: Four-state Lazy Parking + Active/Parked compact partitioning
// (supports both 4-card TP4 sched_world=1 and 8-card DP8 Form A sched_world=8).
// Active U ParkPending <= [0 .. A_eff-1], Parked <= [A_eff .. N-2]; NEVER moves active_prefills[r]->s.
// ---------------------------------------------------------------------------

void ClusterScheduler::sync_park_gauges() {
    if (!lazy_park_enabled) return;
    uint64_t tot_parked = 0, tot_pending = 0;
    for (int r = 0; r < sched_world; ++r) {
        tot_parked += uint64_t(lazy_parks[size_t(r)].parked_count());
        tot_pending += uint64_t(lazy_parks[size_t(r)].park_pending_count());
    }
    ctx.park_parked_slots_gauge.store(tot_parked, std::memory_order_relaxed);
    ctx.park_pending_slots_gauge.store(tot_pending, std::memory_order_relaxed);
}

int ClusterScheduler::pinned_prefill_slot_for(int r) const noexcept {
    return (lazy_park_enabled && r >= 0 && r < kClusterMaxRanks && active_prefills[size_t(r)] &&
            active_prefills[size_t(r)]->r == r)
               ? active_prefills[size_t(r)]->s
               : -1;
}

void ClusterScheduler::release_parked_slot_hard(int r, int s, bool count_eviction) {
    if (!lazy_park_enabled || r < 0 || r >= sched_world || s < 0 || s >= slots_per_rank) return;
    auto& lp = lazy_parks[size_t(r)];
    const auto& pm = lp.slot_meta(s);
    if (pm.phase == SlotPhase::Free || pm.phase == SlotPhase::Active) return;
    const uint64_t lease_id = pm.prefix_lease_id;
    const uint64_t pin_id = pm.prefix_pin_id;
    const uint64_t pin_owner = pm.prefix_pin_owner_id;
    if (ccaps.kv_paged || ccaps.host_kv_offload || lease_id != 0) {
        g2m::StepFrameControl& fc = begin_frame(g2m::StepFrameKind::SlotRelease);
        fc.body.slot_op.target_rank = single_dp ? -1 : r;
        fc.body.slot_op.slot_a = s;
        submit_frame();
    }
    if ((lease_id != 0 || pin_id != 0) && radix_dir) {
        std::vector<PrefixRadixDir::EvictedSlot> lease_ev;
        if (lease_id != 0) radix_dir->release_lease(lease_id, &lease_ev);
        if (pin_id != 0) (void)radix_dir->release_pin(pin_owner, pin_id, &lease_ev);
        if (!lease_ev.empty()) dispatch_local_evicts(lease_ev);
        sync_radix_gauges();
    }
    lp.mark_free(s);
    bump_slot_generation(r, s);
    if (count_eviction) {
        ctx.park_evictions_total.fetch_add(1, std::memory_order_relaxed);
    }
    sync_park_gauges();
}

void ClusterScheduler::displace_parked_to_free(int r, int src, int dst, uint64_t now_ns) {
    if (!lazy_park_enabled || r < 0 || r >= sched_world || src < 0 || dst < 0 || src == dst) return;
    {
        g2m::StepFrameControl& fc = begin_frame(g2m::StepFrameKind::MoveSlot);
        fc.body.slot_op.target_rank = single_dp ? -1 : r;
        fc.body.slot_op.slot_a = src;
        fc.body.slot_op.slot_b = dst;
        fc.body.slot_op.swap_hist = 1;
        fc.body.slot_op.release_a = 1;
        fc.body.slot_op.dst_reserve_tokens = 0;
        submit_frame();
    }
    lazy_parks[size_t(r)].displace_to_free(src, dst, now_ns);
    bump_slot_generation(r, src);
    bump_slot_generation(r, dst);
    ctx.park_compacts_total.fetch_add(1, std::memory_order_relaxed);
    sync_park_gauges();
}

// Compacts every rank; `out_displaced_r/src/dst` reports a compaction move that touched the tracked
// slot `pinned_s` on rank `pinned_r` (so the caller can remap a slot index it is holding).
void ClusterScheduler::run_lazy_park_compaction(uint64_t now_ns, int pinned_r, int pinned_s,
                                             bool force_promote_pending, int* out_displaced_r,
                                             int* out_displaced_src, int* out_displaced_dst) {
    if (!lazy_park_enabled) return;
    const int track_rank = (pinned_r >= 0) ? pinned_r : 0;
    const int track_slot = (pinned_r >= 0 && pinned_s >= 0) ? pinned_s : -1;
    for (int r = 0; r < sched_world; ++r) {
        const int pinned = (pinned_r == r) ? pinned_s : pinned_prefill_slot_for(r);
        const auto moves = lazy_parks[size_t(r)].plan_compaction(now_ns, pinned, force_promote_pending);
        for (const auto& mv : moves) {
            {
                g2m::StepFrameControl& fc = begin_frame(g2m::StepFrameKind::MoveSlot);
                fc.body.slot_op.target_rank = single_dp ? -1 : r;
                fc.body.slot_op.slot_a = mv.src;
                fc.body.slot_op.slot_b = mv.dst;
                fc.body.slot_op.swap_hist = 1;
                fc.body.slot_op.release_a = mv.dst_was_free ? 1 : 0;
                fc.body.slot_op.dst_reserve_tokens = 0;
                submit_frame();
            }
            std::swap(slots[r][mv.src], slots[r][mv.dst]);
            std::swap(reserved_mask[r][mv.src], reserved_mask[r][mv.dst]);
            if (track_slot >= 0 && r == track_rank && (mv.src == track_slot || mv.dst == track_slot)) {
                if (out_displaced_r) *out_displaced_r = r;
                if (out_displaced_src) *out_displaced_src = mv.src;
                if (out_displaced_dst) *out_displaced_dst = mv.dst;
            }
            ctx.park_compacts_total.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (single_dp && active_count == 1 && slots[0][0] != nullptr) {
        slots[0][0]->c1_replicated = true;
    }
    sync_park_gauges();
}

void ClusterScheduler::tick_lazy_park(uint64_t now_ns) {
    if (!lazy_park_enabled) return;
    run_lazy_park_compaction(now_ns);
    for (int r = 0; r < sched_world; ++r) {
        const int pinned = pinned_prefill_slot_for(r);
        const auto expired = lazy_parks[size_t(r)].expired_parked_slots(now_ns, pinned);
        for (int es : expired) {
            release_parked_slot_hard(r, es, /*count_eviction=*/true);
        }
    }
}

// Phase 4A W4 (§0 #5) + Phase 6 W1.3: Per-rank proactive LRU reclaim across 4 dimensions
// (slots / admission_pages / host_private_bytes / PrefillStage contiguous frames) BEFORE 4b
// admission checks and BEFORE PrefillStage prefill launch. The caller folds any in-flight batch
// reservation into `need_pages` / `need_host_bytes`.
int ClusterScheduler::reclaim_parked_for(int r, int need_slots, int need_pages, uint64_t need_host_bytes,
                                      int need_stage_frames, uint64_t now_ns, int protect_slot,
                                      bool stage_need_includes_pages) {
    if (!lazy_park_enabled || r < 0 || r >= sched_world) return 0;
    const int pinned = pinned_prefill_slot_for(r);
    const uint64_t priv_budget_b = live_kv_budget().host_private_budget_bytes;
    int evicted = 0;
    for (;;) {
        const int cur_free_slots = lazy_parks[size_t(r)].free_count();
        const int cur_admit_free = ccaps.kv_paged
            ? std::max(0, rank_admit_free_now(r))
            : std::numeric_limits<int>::max() / 2;
        const uint64_t cur_used_priv = rank_host_priv_now(r);
        const uint64_t cur_avail_host =
            (ccaps.host_kv_offload && priv_budget_b > 0)
                ? ((priv_budget_b > cur_used_priv) ? (priv_budget_b - cur_used_priv) : 0ull)
                : std::numeric_limits<uint64_t>::max() / 2;
        const int cur_stage_avail = (ccaps.kv_paged && need_stage_frames > 0)
            ? std::max(0, cur_admit_free - (stage_need_includes_pages ? need_pages : 0))
            : std::numeric_limits<int>::max() / 2;
        if (!LazyParkTable::has_reclaim_deficit(cur_free_slots, cur_admit_free, cur_avail_host, cur_stage_avail,
                                                need_slots, ccaps.kv_paged ? need_pages : 0,
                                                (ccaps.host_kv_offload && priv_budget_b > 0)
                                                    ? need_host_bytes
                                                    : 0ull,
                                                ccaps.kv_paged ? need_stage_frames : 0)) {
            break;
        }
        const int victim = lazy_parks[size_t(r)].pick_evict_victim(now_ns, protect_slot, pinned);
        if (victim < 0) break;
        release_parked_slot_hard(r, victim, /*count_eviction=*/true);
        ++evicted;
    }
    return evicted;
}

// ---------------------------------------------------------------------------
// free_slot: post-decode radix write-back + Super-PromptLookup publish, then either
// ParkPending (lazy parking) or hard release (SlotRelease + lease/pin teardown).
// ---------------------------------------------------------------------------

void ClusterScheduler::free_slot(int r, int s, bool allow_post_decode, bool force_hard_release,
                                 bool release_vl) {
    if (r < 0 || r >= sched_world || s < 0 || s >= slots_per_rank || !slots[r][s]) {
        ctx.idle_audit_violations_total.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr,
                     "[g2m][FAIL-CLOSED] free_slot refused empty/invalid slot (r=%d s=%d active=%d)\n",
                     r, s, active_count);
        return;
    }
    auto req = slots[r][s];
    const bool can_keep_cache =
        req && !force_hard_release && !req->cb_tripped &&
        (!req->cancelled.load(std::memory_order_acquire) ||
         req->stop_keep_cache.load(std::memory_order_relaxed));
    if (req && !can_keep_cache && async_snap_worker.running()) {
        async_snap_worker.cancel_queued_for_req(req->id);
    }
    if (allow_post_decode && !force_hard_release && pfx_post_decode_en && pfx_enabled &&
        req && req->req_prompt_logprobs < 0 && can_keep_cache && !req->gen_committed.empty()) {
        const int committed_len = int(req->prompt_ids.size()) + int(req->gen_committed.size());
        const int P = committed_len & ~1;
        const bool rmin_ok = (req->replay_min_pos == 0) || ((P - req->replay_min_pos) >= 128);
        if (P >= PrefixKvLayout::kBlockTokens && P > req->last_saved_pfx_len && rmin_ok) {
            std::vector<int32_t> full_toks;
            full_toks.reserve(size_t(P));
            const size_t p_n = std::min<size_t>(req->prompt_ids.size(), size_t(P));
            full_toks.insert(full_toks.end(), req->prompt_ids.begin(), req->prompt_ids.begin() + ptrdiff_t(p_n));
            const size_t g_need = size_t(P) - full_toks.size();
            if (g_need > 0) {
                full_toks.insert(full_toks.end(), req->gen_committed.begin(),
                                 req->gen_committed.begin() + ptrdiff_t(g_need));
            }
            const int owner_r = r;
            uint64_t post_cid = 0;
            if (maybe_save_prefix(s, owner_r, full_toks.data(), P, req->replay_min_pos,
                                  /*full_40l=*/true, /*is_post_decode=*/true,
                                  nullptr, nullptr, &post_cid,
                                  req->vl_prefix_spans.empty() ? nullptr : &req->vl_prefix_spans,
                                  /*allow_async=*/snap_policy.async_finalize, /*is_think_save=*/false, req)) {
                req->last_saved_pfx_len = P;
                if (post_cid != 0) update_req_radix_pin(req, post_cid, /*running=*/true);
                if (req->cancelled.load(std::memory_order_acquire)) {
                    ctx.pfx_cancel_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    }
    if (prompt_lookup_enabled && req && !req->cb_tripped &&
        req->gen_committed.size() >= size_t(SuperPromptLookupPool::kMinMatch + 1)) {
        // W4.8 E6a-1: publish completed generation output into tenant-scoped Super-PromptLookup async.
        super_lookup_pool.enqueue_async(req->tenant_key, req->id,
                                        req->gen_committed.data(), req->gen_committed.size());
    }
    if (req && req->kv_tokens_accounted > 0) {
        rank_kv_tokens[r] = std::max<int64_t>(0, rank_kv_tokens[r] - req->kv_tokens_accounted);
        req->kv_tokens_accounted = 0;
    }
    const int committed_len = req ? (int(req->prompt_ids.size()) + int(req->gen_committed.size())) : 0;
    const bool can_lazy_park =
        lazy_park_enabled && req &&
        !req->cb_tripped &&
        req->req_prompt_logprobs < 0 &&
        can_keep_cache &&
        !req->prefilling &&
        committed_len >= LazyParkTable::kMinResumeTokens;
    if (can_lazy_park) {
        // On multi-DP (!single_dp), drop replicated slot-0 copies on peer DP groups when parking group 0's C1 stream.
        if (!single_dp && world_size > 1 && req->c1_replicated && r == 0 &&
            (ccaps.kv_paged || ccaps.host_kv_offload)) {
            g2m::StepFrameControl& fc = begin_frame(g2m::StepFrameKind::SlotRelease);
            fc.body.slot_op.target_rank = -2;
            fc.body.slot_op.slot_a = s;
            submit_frame();
        }
        // Phase 4A W4 (CL-4 & §0 #5): enter ParkPending instead of eager release; immediately shrink
        // HBM page reservation to actual committed_len so unmapped max_tokens pages return to pool.
        if (ccaps.kv_paged) {
            g2m::StepFrameControl& fc = begin_frame(g2m::StepFrameKind::KvReserve);
            fc.body.slot_op.target_rank = single_dp ? -1 : r;
            fc.body.slot_op.slot_a = s;
            fc.body.slot_op.reserve_tokens = committed_len;
            submit_frame();
        }
        ParkedSlotMeta pm;
        pm.committed_tokens.reserve(size_t(committed_len));
        pm.committed_tokens.insert(pm.committed_tokens.end(), req->prompt_ids.begin(), req->prompt_ids.end());
        pm.committed_tokens.insert(pm.committed_tokens.end(), req->gen_committed.begin(), req->gen_committed.end());
        pm.vl_spans = req->vl_parked_spans;
        pm.committed_len = committed_len;
        pm.replay_min_pos = req->replay_min_pos;
        pm.last_saved_pfx_len = req->last_saved_pfx_len;
        pm.pages_reserved = ccaps.kv_paged ? KvGeometry::pages_for_tokens(committed_len) : 0;
        const int priv_toks =
            std::max(0, committed_len - req->cached_prompt_tokens.load(std::memory_order_relaxed));
        pm.est_private_bytes = uint64_t(priv_toks) * 720ull;
        pm.prefix_lease_id = req->prefix_lease_id;
        pm.prefix_pin_id = req->prefix_pin_id;
        pm.prefix_pin_owner_id = req->prefix_pin_owner_id;
        pm.c1_replicated = single_dp ? req->c1_replicated : false;
        if (pm.prefix_pin_id != 0 && radix_dir) {
            if (!radix_dir->set_pin_running(pm.prefix_pin_owner_id, pm.prefix_pin_id, /*is_running=*/false)) {
                pm.prefix_pin_id = 0;
                pm.prefix_pin_owner_id = 0;
            }
            sync_radix_gauges();
        }
        req->prefix_lease_id = 0;
        req->prefix_pin_id = 0;
        req->prefix_pin_owner_id = 0;
        req->kv_reserved_pages = 0;
        req->kv_reserved_tokens = 0;
        req->kv_grow_defer_pos = 0;
        lazy_parks[size_t(r)].enter_park_pending(s, std::move(pm), mono_now_ns());
        if (req && !req->guided_wire_spec.empty()) {
            if (single_dp) {
                backend.clear_local_guided_slot(s);
            } else {
                g2m::StepFrameControl& fc = begin_frame(g2m::StepFrameKind::SlotPrepare);
                fc.body.pf_slice.use_dp_buf = 0;
                fc.body.pf_slice.target_rank = r;
                fc.body.pf_slice.target_slot = s;
                fc.body.pf_slice.reset_slot = 0;
                fc.body.pf_slice.start_off = -1;
                fc.body.pf_slice.n_tokens = 0;
                fc.body.pf_slice.guided_bind = 1;
                fc.body.pf_slice.guided_len = 0;
                submit_frame();
            }
        }
        sync_park_gauges();
    } else {
        // Phase 4A W3 (4e + paged idx_k + host_offload): synchronous worker detach + page/host
        // release BEFORE Rank-0 unlease/PUNCH_HOLE.
        if (ccaps.kv_paged || ccaps.host_kv_offload || (req && req->prefix_lease_id != 0) ||
            (req && !req->guided_wire_spec.empty())) {
            g2m::StepFrameControl& fc = begin_frame(g2m::StepFrameKind::SlotRelease);
            fc.body.slot_op.target_rank = (single_dp || (req && req->c1_replicated)) ? -1 : r;
            fc.body.slot_op.slot_a = s;
            submit_frame();
            // Phase 2 WAR ordering: tag deferred recycle with current slot_generation (ABA-safe).
            const uint64_t rel_gen = slot_generation[r][s];
            if (!war_queue.request_recycle_slot(r, s, rel_gen)) {
                ctx.prefix_war_deferred_recycles_total.fetch_add(1, std::memory_order_relaxed);
            }
            if (req) {
                req->kv_reserved_pages = 0;
                req->kv_reserved_tokens = 0;
                req->kv_grow_defer_pos = 0;
            }
        }
        if (req && (req->prefix_lease_id != 0 || req->prefix_pin_id != 0) && radix_dir) {
            std::vector<PrefixRadixDir::EvictedSlot> lease_ev;
            if (req->prefix_lease_id != 0) {
                radix_dir->release_lease(req->prefix_lease_id, &lease_ev);
                req->prefix_lease_id = 0;
            }
            if (req->prefix_pin_id != 0) {
                (void)radix_dir->release_pin(req->prefix_pin_owner_id, req->prefix_pin_id, &lease_ev);
                req->prefix_pin_id = 0;
                req->prefix_pin_owner_id = 0;
            }
            if (!lease_ev.empty()) dispatch_local_evicts(lease_ev);
            sync_radix_gauges();
        }
        if (lazy_park_enabled) {
            lazy_parks[size_t(r)].mark_free(s);
            sync_park_gauges();
        }
    }
    if (release_vl && req) {
        req->release_vl_shm();
        req->release_vl_deferred_raw();
    }
    slots[r][s].reset();
    --rank_load[r];
    --active_count;
    ctx.active_gauge.store(active_count, std::memory_order_relaxed);
    // Phase 2 DP imbalance telemetry (relaxed, observability-only).
    if (r >= 0 && r < int(g2m::kStepFrameMaxRanks)) {
        ctx.dp_skew.active_slots[r].store(uint64_t(std::max(0, rank_load[r])), std::memory_order_relaxed);
        if (allow_post_decode) {
            ctx.dp_skew.completed_reqs[r].fetch_add(1, std::memory_order_relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// DualPath (over_watermark, rank_load, rank_kv_tokens, rank) placement: preserves rank 0 slot 0
// when completely idle for the C1 fast path; balances KV tokens across ranks under load.
// ---------------------------------------------------------------------------

int64_t ClusterScheduler::rank_longest_ctx_toks(int r) const noexcept {
    int64_t longest = 0;
    for (int s = 0; s < slots_per_rank; ++s) {
        if (slots[r][s]) {
            longest = std::max(longest, slots[r][s]->kv_tokens_accounted);
        }
    }
    if (r >= 0 && r < kClusterMaxRanks && active_prefills[size_t(r)] && active_prefills[size_t(r)]->req) {
        const auto& ar = active_prefills[size_t(r)]->req;
        longest = std::max(longest, std::max<int64_t>(int64_t(ar->prompt_ids.size()), ar->kv_tokens_accounted));
    }
    return longest;
}

int ClusterScheduler::pick_dp_rank_policy(int64_t inc_toks_in, int req_pages_in, uint64_t req_host_in,
                                          uint64_t priv_budget_in, int64_t waited_ms,
                                          const uint64_t* batch_est_priv_r,
                                          const uint64_t* active_est_priv_r) {
    if (sched_world <= 1) return (rank_load[0] < slots_per_rank) ? 0 : -1;
    if (active_count == 0 && rank_load[0] == 0 &&
        slots[0][0] == nullptr && !reserved_mask[0][0]) {
        bool all_zero = true;
        for (int rr = 0; rr < sched_world; ++rr) {
            if (batch_est_priv_r && batch_est_priv_r[rr] != 0) all_zero = false;
        }
        if (all_zero) return 0;
    }
    DpRankLoadSnapshot snaps[kClusterMaxRanks]{};
    for (int rr = 0; rr < sched_world; ++rr) {
        int park_pages = 0;
        uint64_t park_priv = 0;
        if (lazy_park_enabled) {
            for (int ss = 0; ss < slots_per_rank; ++ss) {
                const auto& m = lazy_parks[size_t(rr)].slot_meta(ss);
                if (m.phase == SlotPhase::Parked || m.phase == SlotPhase::ParkPending) {
                    park_pages += m.pages_reserved;
                    park_priv += m.est_private_bytes;
                }
            }
        }
        const uint64_t act_p = active_est_priv_r ? active_est_priv_r[rr] : 0ull;
        const uint64_t bat_p = batch_est_priv_r ? batch_est_priv_r[rr] : 0ull;
        const uint64_t base_p = std::max(rank_host_priv_now(rr), act_p);
        const uint64_t eff_p = (base_p > park_priv) ? (base_p - park_priv) : 0ull;
        snaps[rr].active_slots = rank_load[rr];
        snaps[rr].slots_per_rank = slots_per_rank;
        snaps[rr].kv_tokens = rank_kv_tokens[rr];
        snaps[rr].watermark = hbm_kv_watermark;
        snaps[rr].pages_free = ccaps.kv_paged ? (rank_admit_free_now(rr) + park_pages)
                                              : (std::numeric_limits<int>::max() / 2);
        snaps[rr].host_priv_used = eff_p + bat_p;
        snaps[rr].host_priv_budget = (ccaps.host_kv_offload && priv_budget_in > 0) ? priv_budget_in : 0ull;
        snaps[rr].longest_ctx_toks = rank_longest_ctx_toks(rr);
    }
    const auto res = pick_length_aware_dp_rank(
        snaps, sched_world, inc_toks_in, ccaps.kv_paged ? req_pages_in : 0,
        req_host_in, dp_pick_cfg, dp_rr_cursor, waited_ms, &dp_pick_stats);
    if (res.rank >= 0) dp_rr_cursor = (res.rank + 1) % sched_world;
    return res.rank;
}

bool ClusterScheduler::find_best_free(int& out_r, int& out_s, int64_t incoming_toks,
                                      int need_pages, int64_t waited_ms) {
    auto slot_is_free = [&](int rr, int ss) -> bool {
        if (slots[rr][ss] || reserved_mask[rr][ss]) return false;
        if (lazy_park_enabled && lazy_parks[size_t(rr)].phase(ss) != SlotPhase::Free) return false;
        return true;
    };
    if (active_count == 0 && rank_load[0] == 0 && slot_is_free(0, 0)) {
        out_r = 0;
        out_s = 0;
        if (sched_world > 0) dp_rr_cursor = 1 % sched_world;
        return true;
    }
    DpRankLoadSnapshot snaps[kClusterMaxRanks]{};
    int free_slot[kClusterMaxRanks]{};
    for (int r = 0; r < sched_world; ++r) {
        free_slot[r] = -1;
        for (int s = 0; s < slots_per_rank; ++s) {
            if (slot_is_free(r, s)) { free_slot[r] = s; break; }
        }
        snaps[r].active_slots = (free_slot[r] >= 0) ? rank_load[r] : slots_per_rank;
        snaps[r].slots_per_rank = slots_per_rank;
        snaps[r].kv_tokens = rank_kv_tokens[r];
        snaps[r].watermark = hbm_kv_watermark;
        snaps[r].pages_free = ccaps.kv_paged ? rank_admit_free_now(r)
                                             : (std::numeric_limits<int>::max() / 2);
        snaps[r].longest_ctx_toks = rank_longest_ctx_toks(r);
    }
    const auto res = pick_length_aware_dp_rank(
        snaps, sched_world, incoming_toks, ccaps.kv_paged ? need_pages : 0, 0ull,
        dp_pick_cfg, dp_rr_cursor, waited_ms, &dp_pick_stats);
    if (res.rank < 0 || free_slot[res.rank] < 0) return false;
    if (sched_world > 0) dp_rr_cursor = (res.rank + 1) % sched_world;
    out_r = res.rank;
    out_s = free_slot[res.rank];
    return true;
}

// ---------------------------------------------------------------------------
// wait_idle_and_audit: idle wait (waking early for CL-4 100 ms grace or idle park TTL) with
// NC-2 zero-overhead conservation self-check and 60 s malloc_trim(0).
// Returns false when `stop_sched` triggered the shutdown break.
// ---------------------------------------------------------------------------

bool ClusterScheduler::wait_idle_and_audit() {
    std::unique_lock lk(ctx.q_mu);
    if (active_count == 0 && !any_active_prefill() && ctx.pending_q.empty() && !ctx.stop_sched.load()) {
        if (!idle_audited) {
            // W4.9 / NC-2: Zero-overhead idle KV page / lease / pin conservation self-check.
            AdmissionGuard::SchedulerIdleAuditInput ain;
            ain.active_requests = active_count;
            ain.pending_requests = int(ctx.pending_q.size());
            ain.has_active_prefill = any_active_prefill();
            int live_slot_cnt = 0;
            int park_pend_cnt = 0;
            int parked_logical_sum = 0;
            int parked_upper_sum = 0;
            int group_parked_cnt[g2m::agent_4c::kAuditMaxDpGroups]{};
            int group_parked_logical[g2m::agent_4c::kAuditMaxDpGroups]{};
            int group_parked_upper[g2m::agent_4c::kAuditMaxDpGroups]{};
            uint64_t exp_parked_leases = 0;
            uint64_t parked_pins = 0;
            for (int rr = 0; rr < sched_world; ++rr) {
                for (int ss = 0; ss < slots_per_rank; ++ss) {
                    if (slots[rr][ss]) ++live_slot_cnt;
                    if (lazy_park_enabled) {
                        const auto& m = lazy_parks[size_t(rr)].slot_meta(ss);
                        if (m.phase == SlotPhase::ParkPending) ++park_pend_cnt;
                        else if (m.phase == SlotPhase::Parked) {
                            const int log_pg =
                                (m.pages_reserved > 0)
                                    ? m.pages_reserved
                                    : g2m::agent_4c::parked_slot_idx_logical_pages(m.committed_len);
                            const int upper_pg =
                                g2m::agent_4c::parked_slot_idx_upper_pages(m.committed_len, log_pg);
                            parked_logical_sum += log_pg;
                            parked_upper_sum += upper_pg;
                            if (rr < g2m::agent_4c::kAuditMaxDpGroups) {
                                ++group_parked_cnt[rr];
                                group_parked_logical[rr] += log_pg;
                                group_parked_upper[rr] += upper_pg;
                            }
                            if (m.prefix_lease_id != 0ull) ++exp_parked_leases;
                            if (m.prefix_pin_id != 0ull) ++parked_pins;
                        }
                    }
                }
            }
            ain.active_slots_total = live_slot_cnt;
            ain.park_pending_slots_total = park_pend_cnt;
            ain.active_leases = ctx.pfx_active_leases_gauge.load(std::memory_order_relaxed);
            ain.expected_parked_leases = exp_parked_leases;
            const uint64_t cur_pins = ctx.pfx_active_pins_gauge.load(std::memory_order_relaxed);
            ain.active_pins = (cur_pins > parked_pins) ? (cur_pins - parked_pins) : 0ull;
            const ClusterTelemetrySnapshot idle_tm = backend.cluster_telemetry();
            const KvBudgetInfo& idle_kb = idle_tm.kv_budget;
            ain.stage_borrowed_frames = idle_kb.stage_frames;
            int worst_rank_log = -1;
            int parked_upper_log = parked_upper_sum;
            int parked_logical_log = parked_logical_sum;
            if (ccaps.kv_paged) {
                g2m::agent_4c::IdleIdxRankAuditInput idx_in;
                idx_in.sched_world = sched_world;
                idx_in.world_size = world_size;
                idx_in.tp_size = tp_sz;
                // Live rank-0 solo_frames only for DP group 0 peers; peer DP groups (rr > 0) receive
                // kSoloFramesDefault ONLY when SoloRegion is structurally enabled (host_kv && R_dec < 16384).
                idx_in.peer_solo_allowance_frames = std::max(0, idle_kb.solo_frames);
                const bool peer_dp_solo_possible =
                    ccaps.host_kv_offload && ccaps.decode_linear_token_cap > 0 &&
                    ccaps.decode_linear_token_cap < KvGeometry::kSoloRowsDefault;
                idx_in.peer_dp_solo_allowance_frames =
                    peer_dp_solo_possible ? KvGeometry::kSoloFramesDefault : 0;
                for (int rr = 0; rr < sched_world && rr < g2m::agent_4c::kAuditMaxDpGroups; ++rr) {
                    idx_in.group_parked_cnt[rr] = group_parked_cnt[rr];
                    idx_in.group_parked_logical_pages[rr] = group_parked_logical[rr];
                    idx_in.group_parked_upper_pages[rr] = group_parked_upper[rr];
                }
                idx_in.rank_valid[0] = true;
                // When DP group 0 has 0 parked slots, fold live solo_frames into rank 0 so a leaked
                // SoloRegion is caught even on world_size == 1.
                idx_in.rank_used_frames[0] =
                    (group_parked_cnt[0] == 0)
                        ? (idle_kb.used_idx_frames + std::max(0, idle_kb.solo_frames))
                        : idle_kb.used_idx_frames;
                for (int wr = 1; wr < world_size && wr < g2m::agent_4c::kAuditMaxWorldRanks; ++wr) {
                    if (wr < int(idle_tm.per_rank_hbm.size()) &&
                        idle_tm.per_rank_hbm[size_t(wr)].valid &&
                        idle_tm.per_rank_hbm[size_t(wr)].kv_pool_total_frames > 0u) {
                        idx_in.rank_valid[wr] = true;
                        idx_in.rank_used_frames[wr] = int(idle_tm.per_rank_hbm[size_t(wr)].kv_pool_used_frames);
                    }
                }
                const auto idx_dec = g2m::agent_4c::evaluate_idle_idx_conservation(idx_in);
                ctx.idle_audit_lookahead_slack_gauge.store(idx_dec.lookahead_slack_frames,
                                                           std::memory_order_relaxed);
                ain.kv_pool_used_frames = idx_dec.audit_used_frames;
                ain.kv_pool_parked_frames = idx_dec.audit_expected_frames;
                if (!idx_dec.ok) {
                    worst_rank_log = idx_dec.worst_rank;
                    parked_logical_log = idx_dec.worst_logical_pages;
                    parked_upper_log = idx_dec.worst_upper_pages;
                }
            } else {
                ctx.idle_audit_lookahead_slack_gauge.store(0, std::memory_order_relaxed);
            }
            const auto ares = AdmissionGuard::audit_idle_conservation(ain);
            if (ares.idle_checked) {
                idle_audited = true;
                if (!ares.ok) {
                    ctx.idle_audit_violations_total.fetch_add(1, std::memory_order_relaxed);
                    std::fprintf(stderr,
                                 "[g2m][IDLE-AUDIT] WARN conservation violation mask=0x%x "
                                 "(slots=%d leases=%llu/%llu pins=%llu used_idx=%d parked_pg=%d "
                                 "parked_upper=%d worst_rank=%d stage=%d)\n",
                                 ares.error_mask, ain.active_slots_total,
                                 static_cast<unsigned long long>(ain.active_leases),
                                 static_cast<unsigned long long>(ain.expected_parked_leases),
                                 static_cast<unsigned long long>(ain.active_pins),
                                 ain.kv_pool_used_frames, parked_logical_log,
                                 parked_upper_log, worst_rank_log,
                                 ain.stage_borrowed_frames);
                }
                ctx.idle_audit_checks_total.fetch_add(1, std::memory_order_release);
            }
        }
#ifdef __GLIBC__
        {
            const uint64_t trim_now_ns = mono_now_ns();
            if (last_malloc_trim_ns == 0ull ||
                (trim_now_ns >= last_malloc_trim_ns &&
                 (trim_now_ns - last_malloc_trim_ns) >= 60ull * 1000000000ull)) {
                last_malloc_trim_ns = trim_now_ns;
                lk.unlock();
                (void)::malloc_trim(0);
                lk.lock();
            }
        }
#endif
        if (active_count == 0 && !any_active_prefill() && ctx.pending_q.empty() && !ctx.stop_sched.load() &&
            !(ctx.ccfg.vision_has_pending_fn && ctx.ccfg.vision_has_pending_fn())) {
            ctx.fe_counters.clear_active_work_if_idle();
            uint64_t next_dl = 0ull;
            if (lazy_park_enabled) {
                for (int r = 0; r < sched_world; ++r) {
                    const uint64_t dl = lazy_parks[size_t(r)].next_deadline_ns();
                    if (dl > 0ull && (next_dl == 0ull || dl < next_dl)) next_dl = dl;
                }
            }
            auto wake_pred = [&]() {
                return !ctx.pending_q.empty() || ctx.stop_sched.load() ||
                       (ctx.ccfg.vision_has_pending_fn && ctx.ccfg.vision_has_pending_fn());
            };
            if (next_dl > 0ull) {
                const uint64_t now_ns = mono_now_ns();
                if (next_dl > now_ns) {
                    const uint64_t wait_ns =
                        (pfx_pool && pfx_pool->active())
                            ? std::min<uint64_t>(next_dl - now_ns, 500ull * 1000000ull)
                            : (next_dl - now_ns);
                    ctx.q_cv.wait_for(lk, std::chrono::nanoseconds(wait_ns), wake_pred);
                }
            } else if (pfx_pool && pfx_pool->active()) {
                ctx.q_cv.wait_for(lk, std::chrono::milliseconds(500), wake_pred);
            } else {
                ctx.q_cv.wait(lk, wake_pred);
            }
        }
    }
    if (ctx.stop_sched.load(std::memory_order_acquire)) {
        lk.unlock();
        drain_async_snapshots(/*shutdown_mode=*/true);
        if (lazy_park_enabled) {
            for (int r = 0; r < sched_world; ++r) {
                for (int ps = 0; ps < slots_per_rank; ++ps) {
                    release_parked_slot_hard(r, ps, /*count_eviction=*/false);
                }
            }
        }
        peer_mgr.shutdown();
        return false;
    }
    // Optional tiny coalescing window on idle->busy transition so concurrent bursts batch into DP prefill.
    if (active_count == 0 && !any_active_prefill() && !ctx.pending_q.empty() && eff_coalesce_ms > 0) {
        lk.unlock();
        std::this_thread::sleep_for(std::chrono::milliseconds(eff_coalesce_ms));
    }
    return true;
}

// ---------------------------------------------------------------------------
// tick_park_and_migrate: async snapshot drain, peer/shm lease housekeeping, lazy park tick and
// W4.9 S8c cross-DP parked hotspot eviction/migration (max 1 slot/tick, lease-safe, strictly
// requires load_diff >= 4, parked_age >= 2 s, unpinned, full Radix backup).
// ---------------------------------------------------------------------------

void ClusterScheduler::tick_park_and_migrate() {
    drain_async_snapshots(/*shutdown_mode=*/false);
    if (pfx_pool && pfx_pool->active()) {
        const uint32_t recl = pfx_pool->reclaim_dead_peer_leases();
        peer_mgr.refresh_peers(/*force=*/false);
        if (recl > 0u ||
            peer_mgr.stats().peers_mounted != ctx.pfx_peer_mounted_gauge.load(std::memory_order_relaxed)) {
            sync_peer_gauges();
        }
    }
    if (lazy_park_enabled) {
        const uint64_t tick_now_ns = mono_now_ns();
        tick_lazy_park(tick_now_ns);
        if (!single_dp && sched_world > 1) {
            int rank_free_sl[kClusterMaxRanks]{};
            std::vector<AdmissionGuard::DpParkMigrationCandidate> mcands;
            for (int rr = 0; rr < sched_world; ++rr) {
                rank_free_sl[rr] = std::max(0, slots_per_rank - rank_load[rr]);
                const int pinned_s = pinned_prefill_slot_for(rr);
                for (int ss = 0; ss < slots_per_rank; ++ss) {
                    const auto& m = lazy_parks[size_t(rr)].slot_meta(ss);
                    if (m.phase != SlotPhase::Parked) continue;
                    AdmissionGuard::DpParkMigrationCandidate mc;
                    mc.dp_rank = rr;
                    mc.slot = ss;
                    mc.is_parked = true;
                    mc.is_pinned = (ss == pinned_s);
                    mc.parked_age_ns = (tick_now_ns > m.parked_since_ns) ? (tick_now_ns - m.parked_since_ns) : 0ull;
                    mc.has_full_radix_backup =
                        pfx_enabled &&
                        (m.last_saved_pfx_len >= PrefixKvLayout::kBlockTokens) &&
                        (m.last_saved_pfx_len + PrefixKvLayout::kBlockTokens >= m.committed_len);
                    mc.last_use_ns = m.last_use_ns;
                    mcands.push_back(mc);
                }
            }
            const auto mplan = AdmissionGuard::plan_dp_park_migration(
                rank_load, rank_free_sl, ctx.dp_park_migrate_cd_until, sched_world, tick_now_ns, mcands);
            if (mplan.should_migrate) {
                release_parked_slot_hard(mplan.src_rank, mplan.src_slot, /*count_eviction=*/true);
                ctx.dp_park_migrations_total.fetch_add(1, std::memory_order_relaxed);
            }
        }
    }
    if (active_count > 0 || any_active_prefill()) idle_audited = false;
}

}  // namespace g2m
