// SPDX-License-Identifier: Apache-2.0
// Module: trailing prefill launches — in-place ResumeParked, one-shot PrefillSingle, chunked
// Radix PrefixLoad, plus multi-DP private-slot Hybrid ActivePrefill admission.
#include "serving_cluster_core.hpp"
#include "g2m/agent_4c_policy.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace g2m {
namespace {

// Copy the guided-decoding wire spec into an out-of-band arena buffer, returning its length.
size_t stage_guided_spec(const std::string& spec, char* dst) {
    const size_t glen = std::min(spec.size(), kClusterMaxGuidedSpecBytes);
    if (glen > 0) std::memcpy(dst, spec.data(), glen);
    return glen;
}

void set_req_cache_meta(ClusterRequestState& req, PromptCacheSource src, uint64_t restore_us,
                        uint64_t stage_up_us = 0ull, uint64_t tail_us = 0ull, bool stage_used = false) {
    req.cache_source.store(uint8_t(src), std::memory_order_relaxed);
    req.restore_us.store(restore_us, std::memory_order_relaxed);
    req.stage_upload_us.store(stage_up_us, std::memory_order_relaxed);
    req.tail_prefill_us.store(tail_us, std::memory_order_relaxed);
    req.prefill_stage_used.store(stage_used, std::memory_order_relaxed);
}

void fill_radix_prefix_load(g2m::PrefixOpPayload& px, int32_t slot, int32_t owner_rank, int32_t len,
                            int32_t replay_min_pos, bool full_40l, bool shm_share,
                            const std::vector<int32_t>& block_slots, int32_t ckpt_slot,
                            uint64_t ckpt_bytes, int32_t* arena_block_slots) {
    px.use_radix = 1; px.shm_share = shm_share ? 1 : 0;
    px.slot = slot; px.owner_rank = owner_rank;
    px.len = len; px.replay_min_pos = replay_min_pos;
    px.full_40l = full_40l ? 1 : 0; px.first_block = 0;
    px.num_blocks = int32_t(block_slots.size());
    px.ckpt_slot = ckpt_slot; px.ckpt_bytes = ckpt_bytes;
    for (size_t b = 0; b < block_slots.size(); ++b) arena_block_slots[b] = block_slots[b];
}

// P0-1 RAII transaction guard: owns an uncommitted ClusterPlaced slot until launch commits.
// Any early return (e.g., VL materialization failure) deterministically invokes abort_placed_prefill().
class PlacedSlotGuard {
public:
    PlacedSlotGuard(ClusterScheduler& sched, ClusterPlaced& pl) noexcept
        : sched_(sched), pl_(pl) {}
    ~PlacedSlotGuard() noexcept {
        if (armed_) sched_.abort_placed_prefill(pl_);
    }
    void commit() noexcept { armed_ = false; }
    PlacedSlotGuard(const PlacedSlotGuard&) = delete;
    PlacedSlotGuard& operator=(const PlacedSlotGuard&) = delete;

private:
    ClusterScheduler& sched_;
    ClusterPlaced& pl_;
    bool armed_ = true;
};

}  // namespace

void ClusterScheduler::abort_placed_prefill(ClusterPlaced& pl) {
    const int r = pl.r;
    const int s = pl.s;
    if (r < 0 || r >= sched_world || s < 0 || s >= slots_per_rank) return;
    if (active_prefills[size_t(r)] && active_prefills[size_t(r)]->req == pl.req) {
        const bool used_dummy = active_prefills[size_t(r)]->use_dummy;
        if (used_dummy && (ccaps.kv_paged || ccaps.host_kv_offload ||
                           (pl.req && pl.req->prefix_lease_id != 0))) {
            auto& so = begin_frame(g2m::StepFrameKind::SlotRelease).body.slot_op;
            so.target_rank = -1;
            so.slot_a = dummy_slot;
            so.release_a = 1;
            submit_frame();
        }
        active_prefills[size_t(r)].reset();
        ap_hybrid_defer_streak[size_t(r)] = 0;
        sync_prefill_gauges();
    }
    const bool need_slot_rel =
        ccaps.kv_paged || ccaps.host_kv_offload || pl.resumed_from_park ||
        (pl.req && (pl.req->prefix_lease_id != 0 || !pl.req->guided_wire_spec.empty()));
    if (need_slot_rel) {
        auto& so = begin_frame(g2m::StepFrameKind::SlotRelease).body.slot_op;
        so.target_rank = single_dp ? -1 : r;
        so.slot_a = s;
        so.release_a = 1;
        submit_frame();
        const uint64_t rel_gen = slot_generation[r][s];
        if (!war_queue.request_recycle_slot(r, s, rel_gen)) {
            ctx.prefix_war_deferred_recycles_total.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (pl.req) {
        pl.req->kv_reserved_pages = 0;
        pl.req->kv_reserved_tokens = 0;
        pl.req->kv_grow_defer_pos = 0;
        if ((pl.req->prefix_lease_id != 0 || pl.req->prefix_pin_id != 0) && radix_dir) {
            std::vector<PrefixRadixDir::EvictedSlot> lease_ev;
            if (pl.req->prefix_lease_id != 0) {
                radix_dir->release_lease(pl.req->prefix_lease_id, &lease_ev);
                pl.req->prefix_lease_id = 0;
            }
            if (pl.req->prefix_pin_id != 0) {
                (void)radix_dir->release_pin(pl.req->prefix_pin_owner_id, pl.req->prefix_pin_id, &lease_ev);
                pl.req->prefix_pin_id = 0;
                pl.req->prefix_pin_owner_id = 0;
            }
            if (!lease_ev.empty()) dispatch_local_evicts(lease_ev);
            sync_radix_gauges();
        }
        pl.req->release_vl_deferred_raw();
        pl.req->release_vl_shm();
        if (pl.req->kv_tokens_accounted > 0) {
            rank_kv_tokens[r] = std::max<int64_t>(0, rank_kv_tokens[r] - pl.req->kv_tokens_accounted);
            pl.req->kv_tokens_accounted = 0;
        }
        bool already_finished = false;
        {
            std::lock_guard<std::mutex> lk(pl.req->mu);
            already_finished = pl.req->finished;
        }
        if (!already_finished) {
            pl.req->push_error(500, "prefill launch aborted");
        }
    }
    pl.saved_park_meta = ParkedSlotMeta{};
    if (lazy_park_enabled) {
        lazy_parks[size_t(r)].mark_free(s);
        // P0-1 WAR safety: when need_slot_rel enqueued a deferred recycle tagged with rel_gen,
        // do NOT call bump_slot_generation(r, s) here (which would immediately cancel that recycle
        // via invalidate_stale_recycles). Matches free_slot() in serving_cluster_park.cpp.
        if (!need_slot_rel) bump_slot_generation(r, s);
        sync_park_gauges();
    }
    reserved_mask[r][s] = false;
    if (rank_load[r] > 0) --rank_load[r];
    sync_kv_tokens_gauge();
    if (r >= 0 && r < int(g2m::kStepFrameMaxRanks)) {
        ctx.dp_skew.active_slots[r].store(uint64_t(std::max(0, rank_load[r])), std::memory_order_relaxed);
    }
}

void ClusterScheduler::commit_dp_vote_round2() {
    if (dp_vote_active && dp_vote_r1_pass) {
        (void)ctx.dp_vote_state.commit_round2(true, dp_vote_any_scheduled);
    }
}

bool ClusterScheduler::launch_single_placed(std::vector<ClusterPlaced>& placed,
                                         std::vector<uint8_t>& done_pf, size_t i) {
    auto& pl = placed[i];
    PlacedSlotGuard slot_guard(*this, pl);
    const size_t plen = pl.req->prompt_ids.size();
    const int dec_min_cap_cfg = ccaps.decode_linear_token_cap;
    const bool pfx_radix_en = (radix_dir != nullptr);
    constexpr bool defer_pfx_save = kDeferPfxSave;
    constexpr int ttft_direct_max = kTtftDirectMax;

    // Per-rank private-host estimates for this admission wave (mirrors run_srpt_admit_and_place).
    uint64_t active_est_priv_r[kClusterMaxRanks]{};
    uint64_t batch_est_priv_r[kClusterMaxRanks]{};
    for (int ar = 0; ar < sched_world; ++ar) {
        for (int as = 0; as < slots_per_rank; ++as) {
            if (slots[ar][as]) active_est_priv_r[ar] += slots[ar][as]->kv_est_private_bytes;
        }
        if (active_prefills[size_t(ar)]) {
            active_est_priv_r[ar] += active_prefills[size_t(ar)]->req->kv_est_private_bytes;
        }
    }
    // Placed-but-not-yet-launched requests still hold their private-page charge.
    for (size_t j = i; j < placed.size(); ++j) {
        if (j != i && done_pf[j]) continue;
        const auto& tp = placed[j];
        if (tp.req && tp.r >= 0 && tp.r < sched_world) batch_est_priv_r[tp.r] += tp.req->kv_est_private_bytes;
    }

    // Push every still-unlaunched placed item back to the queue head, preserving LCP
    // order and keeping Parked slots intact.
    auto push_back_trailing = [&]() {
        std::vector<std::shared_ptr<ClusterRequestState>> push_back_reqs;
        for (size_t j = placed.size(); j > i + 1; --j) {
            if (done_pf[j - 1] || !placed[j - 1].req) continue;
            auto& tr = placed[j - 1];
            if (lazy_park_enabled && tr.resumed_from_park && !tr.resume_from_copy) {
                // Preserve resumed Parked slot intact (shrink reservation & restore Parked meta + lease!)
                if (ccaps.kv_paged) {
                    auto& so = begin_frame(g2m::StepFrameKind::KvReserve).body.slot_op;
                    so.target_rank = single_dp ? -1 : tr.r;
                    so.slot_a = tr.s;
                    so.reserve_tokens = tr.saved_park_meta.committed_len;
                    submit_frame();
                }
                tr.saved_park_meta.prefix_lease_id = tr.req->prefix_lease_id;
                tr.saved_park_meta.prefix_pin_id = tr.req->prefix_pin_id;
                tr.saved_park_meta.prefix_pin_owner_id = tr.req->prefix_pin_owner_id;
                if (tr.saved_park_meta.prefix_pin_id != 0 && pfx_radix_en) {
                    if (!radix_dir->set_pin_running(tr.saved_park_meta.prefix_pin_owner_id,
                                                   tr.saved_park_meta.prefix_pin_id, /*is_running=*/false)) {
                        tr.saved_park_meta.prefix_pin_id = 0;
                        tr.saved_park_meta.prefix_pin_owner_id = 0;
                    }
                    sync_radix_gauges();
                }
                tr.req->prefix_lease_id = 0;
                tr.req->prefix_pin_id = 0;
                tr.req->prefix_pin_owner_id = 0;
                tr.req->kv_reserved_pages = 0;
                tr.req->kv_reserved_tokens = 0;
                lazy_parks[size_t(tr.r)].restore_parked(tr.s, std::move(tr.saved_park_meta));
                sync_park_gauges();
            } else {
                if (tr.resume_from_copy ||
                    (ccaps.kv_paged && tr.req->kv_reserved_pages > 0) ||
                    ccaps.host_kv_offload) {
                    auto& so = begin_frame(g2m::StepFrameKind::SlotRelease).body.slot_op;
                    so.target_rank = single_dp ? -1 : tr.r;
                    so.slot_a = tr.s;
                    submit_frame();
                    tr.req->kv_reserved_pages = 0;
                    tr.req->kv_reserved_tokens = 0;
                }
                if (lazy_park_enabled) {
                    lazy_parks[size_t(tr.r)].mark_free(tr.s);
                    sync_park_gauges();
                }
            }
            reserved_mask[tr.r][tr.s] = false;
            --rank_load[tr.r];
            if (tr.req->kv_tokens_accounted > 0) {
                rank_kv_tokens[tr.r] = std::max<int64_t>(0, rank_kv_tokens[tr.r] - tr.req->kv_tokens_accounted);
                tr.req->kv_tokens_accounted = 0;
            }
            done_pf[j - 1] = 1;
            push_back_reqs.push_back(std::move(tr.req));
        }
        if (!push_back_reqs.empty()) {
            {
                std::lock_guard lk(ctx.q_mu);
                for (auto& pr : push_back_reqs) ctx.pending_q.push_front(std::move(pr));
                ctx.pending_gauge.store(int(ctx.pending_q.size()), std::memory_order_relaxed);
            }
            release_idle_radix_pins_for_waiting(/*force_unpin=*/false);
            if (lazy_park_enabled && active_count > 0) {
                run_lazy_park_compaction(mono_now_ns(), /*pinned_r=*/pl.r, /*pinned_s=*/pl.s);
            }
        }
    };

    // Borrow PrefillStage frames by reclaiming Parked slots when a prefill needs the stage path.
    auto reclaim_stage_before_prefill = [&](int pf_r, int pf_start_off, int pf_total, int prot_s) {
        if (!lazy_park_enabled || !ccaps.kv_paged || !ccaps.host_kv_offload) return;
        const KvBudgetInfo cur_b = live_kv_budget();
        if (cur_b.stage_max_seq <= 0) return;
        if (!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
                pf_start_off, std::max(0, pf_total - pf_start_off),
                dec_min_cap_cfg, cur_b.stage_max_seq)) {
            return;
        }
        const int st_frames = KvGeometry::stage_frames_for(pf_total);
        if (st_frames > 0) {
            reclaim_parked_for(pf_r, /*need_slots=*/0, /*need_pages=*/0, /*need_host_bytes=*/0ull,
                               /*need_stage_frames=*/st_frames, mono_now_ns(), /*protect_slot=*/prot_s,
                               /*stage_need_includes_pages=*/false);
        }
    };

    // W4 (§0 #3): In-place ResumeParked (0 ms HBM reload, incremental prefill [M_even .. plen))
    if (pl.resumed_from_park) {
        // P0-1: materialize deferred VL BEFORE push_back_trailing() and active_prefills[pl.r] creation.
        bool vl_salt_mismatch = false;
        if (!prepare_req_vl_for_launch(pl.req, pl.resume_start_off, pl.resume_replay_min_pos,
                                       /*defer_release_raw=*/false, &vl_salt_mismatch)) {
            return false;  // ~PlacedSlotGuard() runs abort_placed_prefill(pl); trailing items stay intact.
        }
        if (vl_salt_mismatch) {
            // P1-6: Parked KV was computed under an outdated visual salt; synchronously detach any
            // worker zero-copy /dev/shm views via SlotPrepare(reset_slot=1) BEFORE releasing the
            // Radix lease / dispatching evicts (Phase 4A W3 WAR invariant), then cold-prefill.
            if (ccaps.host_kv_offload || pl.req->prefix_lease_id != 0) {
                auto& sp_rst = begin_frame(g2m::StepFrameKind::SlotPrepare).body.pf_slice;
                sp_rst.target_rank = single_dp ? -1 : pl.r;
                sp_rst.target_slot = pl.s;
                sp_rst.reset_slot = 1;
                sp_rst.start_off = 0;
                sp_rst.n_tokens = 0;
                sp_rst.use_dp_buf = 0;
                sp_rst.vl_span_cnt = 0;
                sp_rst.guided_bind = 0;
                sp_rst.guided_len = 0;
                submit_frame();
            }
            if ((pl.req->prefix_lease_id != 0 || pl.req->prefix_pin_id != 0) && radix_dir) {
                std::vector<PrefixRadixDir::EvictedSlot> lease_ev;
                if (pl.req->prefix_lease_id != 0) {
                    radix_dir->release_lease(pl.req->prefix_lease_id, &lease_ev);
                    pl.req->prefix_lease_id = 0;
                }
                if (pl.req->prefix_pin_id != 0) {
                    (void)radix_dir->release_pin(pl.req->prefix_pin_owner_id, pl.req->prefix_pin_id, &lease_ev);
                    pl.req->prefix_pin_id = 0;
                    pl.req->prefix_pin_owner_id = 0;
                }
                if (!lease_ev.empty()) dispatch_local_evicts(lease_ev);
                sync_radix_gauges();
            }
            pl.resume_start_off = 0;
            pl.resume_replay_min_pos = 0;
            pl.resume_last_saved_pfx_len = 0;
            pl.saved_park_meta = ParkedSlotMeta{};
        }
        push_back_trailing();
        pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
        auto& ap_new = active_prefills[size_t(pl.r)];
        ap_new = std::make_unique<ClusterActivePrefill>();
        ap_new->r = pl.r;
        ap_new->s = pl.s;
        ap_new->req = pl.req;
        ap_new->total = int(plen);
        ap_new->initial_off = pl.resume_start_off;
        ap_new->off = pl.resume_start_off;
        ap_new->replay_min_pos = pl.resume_replay_min_pos;
        ap_new->need_reset = vl_salt_mismatch;
        ap_new->use_dummy = false;
        ap_new->hist_seeded = vl_salt_mismatch;
        pl.req->last_saved_pfx_len = pl.resume_last_saved_pfx_len;
        pl.req->cached_prompt_tokens.store(pl.resume_start_off, std::memory_order_relaxed);
        set_req_cache_meta(*pl.req,
                           vl_salt_mismatch ? PromptCacheSource::None : PromptCacheSource::Parked,
                           0ull);
        if (!vl_salt_mismatch) {
            ctx.park_resumes_total.fetch_add(1, std::memory_order_relaxed);
            if (pfx_enabled) {
                ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                ctx.pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                ctx.pfx_saved_toks_gauge.fetch_add(uint64_t(pl.resume_start_off), std::memory_order_relaxed);
                ctx.pfx_last_restore_us_gauge.store(0ull, std::memory_order_relaxed);
                ctx.pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
            }
        } else if (pfx_enabled) {
            ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
            ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
        }
        std::memcpy(arena->pf_tokens, pl.req->prompt_ids.data(), plen * sizeof(int32_t));
        set_rpc_vl_spans(pl.req->vl_rpc_spans);
        bool promoted_to_dummy = false;
        const bool try_promote_dummy =
            !vl_salt_mismatch &&
            BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(
                single_dp, ccaps.host_kv_offload, /*resumed_from_park=*/true,
                int(plen), pl.resume_start_off, dec_min_cap_cfg, PrefixKvLayout::kBlockTokens) &&
            pl.req->vl_rpc_spans.size() <= size_t(kClusterMaxRpcVlSpans);
        if (try_promote_dummy) {
            const PrefixKvLayout p_layout = ccaps.prefix_kv_layout;
            const bool p_full_40l = (pl.resume_replay_min_pos == 0 ||
                                     (pl.resume_start_off - pl.resume_replay_min_pos) >= 128);
            const int p_num_blocks = pl.resume_start_off / PrefixKvLayout::kBlockTokens;
            const uint64_t p_ckpt_b = p_layout.ckpt_bytes(pl.resume_start_off, p_full_40l);
            const uint64_t total_shm_b = uint64_t(p_num_blocks) * p_layout.block_bytes + p_ckpt_b;
            const KvBudgetInfo cur_b_prom = live_kv_budget();
            const uint64_t est_priv_prom = uint64_t(pl.resume_start_off) * 720ull;
            bool host_ok = true;
            if (cur_b_prom.host_private_budget_bytes > 0) {
                for (int rr = 0; rr < sched_world; ++rr) {
                    const uint64_t base_r = active_est_priv_r[rr] + batch_est_priv_r[rr];
                    if (base_r + est_priv_prom > cur_b_prom.host_private_budget_bytes) {
                        host_ok = false;
                        break;
                    }
                }
            }
            const bool shm_ok = (total_shm_b > 0) &&
                                (PrefixShmPool::query_shm_avail_bytes() >= total_shm_b + (256ull << 20));
            const std::string p_shm_name =
                "/g2m_pkx_" + std::to_string(::getpid()) + "_" + std::to_string(++promote_xfer_seq);
            if (host_ok && shm_ok && p_shm_name.size() < sizeof(ctx.cur_ctrl.body.promote.shm_name)) {
                // Free parked slots across ALL DP ranks before creating the ephemeral /dev/shm handoff.
                const int st_frames_prom =
                    (ccaps.kv_paged && cur_b_prom.stage_max_seq > 0 &&
                     ap_new->total <= cur_b_prom.stage_max_seq)
                        ? KvGeometry::stage_frames_for(ap_new->total)
                        : 0;
                const int need_pg_prom = ccaps.kv_paged ? KvGeometry::pages_for_tokens(int(plen)) : 0;
                for (int rr = 0; rr < sched_world; ++rr) {
                    if (rr == pl.r) {
                        reclaim_stage_before_prefill(rr, ap_new->off, ap_new->total, pl.s);
                    } else {
                        reclaim_parked_for(rr, /*need_slots=*/0, /*need_pages=*/need_pg_prom,
                                           /*need_host_bytes=*/est_priv_prom,
                                           /*need_stage_frames=*/st_frames_prom, mono_now_ns(),
                                           /*protect_slot=*/-1, /*stage_need_includes_pages=*/true);
                    }
                }
                const bool prom_peers_ok =
                    single_dp || peers_have_dummy_pages(pl.r, need_pg_prom, /*require_admit=*/true);
                struct EphemeralShmGuard {
                    std::string name;
                    int fd = -1;
                    ~EphemeralShmGuard() {
                        if (fd >= 0) {
                            const int ft_rc = ::ftruncate(fd, 0);
                            (void)ft_rc;
                            (void)::close(fd);
                        }
                        if (!name.empty()) (void)::shm_unlink(name.c_str());
                    }
                } shm_guard{prom_peers_ok ? p_shm_name : std::string{}, -1};
                if (prom_peers_ok) shm_guard.fd = ::shm_open(p_shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
                int prom_fa = -1;
                if (shm_guard.fd >= 0) {
                    do {
                        prom_fa = ::posix_fallocate(shm_guard.fd, 0, off_t(total_shm_b));
                    } while (prom_fa == EINTR);
                }
                if (shm_guard.fd >= 0 && (prom_fa == 0 || prom_fa == EOPNOTSUPP) &&
                    ::ftruncate(shm_guard.fd, off_t(total_shm_b)) == 0) {
                    auto& pp = begin_frame(g2m::StepFrameKind::PromoteParked).body.promote;
                    pp.owner_dp = pl.r;
                    pp.src_slot = pl.s;
                    pp.dst_slot = dummy_slot;
                    pp.prefix_len = pl.resume_start_off;
                    pp.replay_min_pos = pl.resume_replay_min_pos;
                    pp.reserve_tokens = pl.req->kv_reserved_tokens;
                    pp.full_40l = p_full_40l ? 1 : 0;
                    pp.shm_bytes = total_shm_b;
                    std::memcpy(pp.shm_name, p_shm_name.c_str(), p_shm_name.size() + 1);
                    const auto t_prom0 = std::chrono::steady_clock::now();
                    const g2m::StepFrameResult prom_res = submit_frame_capture();
                    const uint64_t prom_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::steady_clock::now() - t_prom0).count());
                    if (prom_res.promote_ok != 0) {
                        promoted_to_dummy = true;
                        ap_new->use_dummy = true;
                        ap_new->need_reset = false;
                        ap_new->hist_seeded = true;  // B-6: merged gen_counts into prompt_set
                        if (!p_full_40l) {
                            ap_new->replay_min_pos =
                                std::max(pl.resume_replay_min_pos, pl.resume_start_off);
                        }
                        pl.req->restore_us.store(prom_us, std::memory_order_relaxed);
                    }
                }
            }
        }
        if (promoted_to_dummy) {
            for (int rr = 0; rr < sched_world; ++rr) {
                reclaim_stage_before_prefill(rr, ap_new->off, ap_new->total, (rr == pl.r) ? pl.s : -1);
            }
        } else {
            reclaim_stage_before_prefill(pl.r, ap_new->off, ap_new->total, pl.s);
        }
        ap_new->save_points =
            build_save_points(pl.req->prompt_ids, ap_new->total, ap_new->off, &ap_new->interior_pos);
        sync_prefill_gauges();
        slot_guard.commit();
        return true;
    }

    PrefixRadixDir::MatchResult radix_hit;
    const auto* pl_vl = pl.req->vl_prefix_spans.empty() ? nullptr : &pl.req->vl_prefix_spans;
    if (pl.req->req_prompt_logprobs < 0 && pfx_enabled) {
        ctx.pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
        if (pfx_radix_en) {
            radix_hit = radix_dir->find_best(pl.req->prompt_ids, replay_tail, pl_vl);
            if (!radix_hit.evicted_slots.empty()) dispatch_local_evicts(radix_hit.evicted_slots);
            // Cross-instance Peer-RO /dev/shm lookup on local miss or shorter local hit.
            if (pfx_pool && pfx_pool->active() &&
                (!radix_hit.found || radix_hit.prefix_len + 2 < int(plen))) {
                const auto phit = peer_mgr.find_best(pl.req->prompt_ids, replay_tail, pl_vl);
                if (phit.found && (!radix_hit.found || phit.prefix_len > radix_hit.prefix_len)) {
                    std::vector<std::pair<bool, int32_t>> peer_ev;
                    if (peer_mgr.import_hit_into_local(phit, pl.req->prompt_ids, *radix_dir, *pfx_pool,
                                                       &peer_ev, pl_vl)) {
                        if (!peer_ev.empty()) {
                            std::vector<PrefixRadixDir::EvictedSlot> evs;
                            evs.reserve(peer_ev.size());
                            for (const auto& kv : peer_ev) evs.push_back({kv.first, kv.second});
                            dispatch_local_evicts(evs);
                        }
                        radix_hit = radix_dir->find_best(pl.req->prompt_ids, replay_tail, pl_vl);
                        if (!radix_hit.evicted_slots.empty()) dispatch_local_evicts(radix_hit.evicted_slots);
                    }
                }
            }
            sync_radix_gauges();
        }
    }
    bool has_hit = radix_hit.found;
    // W3.5 S3: with prefix caching enabled, let >=1024-tok idle prompts capture their
    // block-aligned replay_boundary checkpoint on Turn 1 (zero Turn-2 cold miss!).
    const int eff_direct_max = pfx_enabled ? std::min(ttft_direct_max, 1023) : ttft_direct_max;
    const bool direct_short_idle =
        (active_count == 0 && !has_hit && eff_direct_max > 0 && plen <= size_t(eff_direct_max));
    const int active_chunk_thresh = g2m::agent_4c::active_chunk_entry_threshold(
        {(ctx.ccfg.user_chunk_active_slice_toks > 0) || ctx.slice_env_explicit, throughput_profile,
         chunk_active_slice_toks, chunk_slice_toks, active_count, count_active_prefills() + 1,
         cur_share_pct, cur_slice_hint, single_dp, tp4, world_size});
    const bool use_chunked = (pl.req->req_prompt_logprobs < 0) &&
                             (has_hit ||
                              (chunk_slice_toks > 0 && active_count > 0 && plen > size_t(active_chunk_thresh)) ||
                              (pfx_enabled && plen >= 512 && !direct_short_idle));

    if (!use_chunked) {
        // P0-1: materialize deferred VL BEFORE begin_frame() / stage reclaim so failures roll back cleanly.
        if (!prepare_req_vl_for_launch(pl.req, 0, 0)) {
            return false;  // ~PlacedSlotGuard() runs abort_placed_prefill(pl).
        }
        if (pl.req->req_prompt_logprobs < 0 && pfx_enabled) {
            ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
        }
        for (int rr = 0; rr < sched_world; ++rr) {
            reclaim_stage_before_prefill(rr, 0, int(plen), (rr == pl.r) ? pl.s : -1);
        }
        const int need_dummy_pg = ccaps.kv_paged ? KvGeometry::pages_for_tokens(int(plen)) : 0;
        bool peers_ok_dummy = single_dp || peers_have_dummy_pages(pl.r, need_dummy_pg, /*require_admit=*/false);
        if (!peers_ok_dummy && lazy_park_enabled) {
            for (int rr = 0; rr < sched_world; ++rr) {
                if (rr != pl.r) {
                    reclaim_parked_for(rr, /*need_slots=*/0, /*need_pages=*/need_dummy_pg,
                                       /*need_host_bytes=*/0ull, /*need_stage_frames=*/0,
                                       mono_now_ns(), /*protect_slot=*/-1, /*stage_need_includes_pages=*/false);
                }
            }
            peers_ok_dummy = peers_have_dummy_pages(pl.r, need_dummy_pg, /*require_admit=*/false);
        }
        const bool dp_isolated = !single_dp && !peers_ok_dummy;
        const bool rep_c1 = !ccaps.is_dp2_tp4 && !dp_isolated && (active_count == 0 && pl.r == 0 && pl.s == 0);
        if (!rep_c1 && slots[0][0]) slots[0][0]->c1_replicated = false;
        pl.req->c1_replicated = rep_c1;
        auto& pf = begin_frame(g2m::StepFrameKind::PrefillSingle).body.pf_slice;
        pf.target_rank = pl.r;
        pf.target_slot = pl.s;
        pf.n_tokens = int32_t(plen);
        pf.replicate_slot0 = rep_c1 ? 1 : 0;
        pf.dp_isolated = dp_isolated ? 1 : 0;
        pf.want_prompt_logprobs = (pl.req->req_prompt_logprobs >= 0) ? 1 : 0;
        pf.sp = pl.req->sp;
        pf.sp.seed = pl.req->next_seed();
        const size_t glen = stage_guided_spec(pl.req->guided_wire_spec, arena->pf_guided_spec);
        pf.guided_len = int32_t(glen);
        pf.guided_bind = 1;
        pf.guided_need_tok0 = (glen > 0 && pl.req->guided_need_tok0) ? 1 : 0;
        pf.guided_replay_start = guided_replay_start_for(pl.req);
        std::memcpy(arena->pf_tokens, pl.req->prompt_ids.data(), plen * sizeof(int32_t));
        set_rpc_vl_spans(pl.req->vl_rpc_spans);
        const auto t_pf_wall0 = std::chrono::steady_clock::now();
        pl.req->record_queue_wait_at(t_pf_wall0);
        const g2m::StepFrameResult pf_res = submit_frame_capture();
        const uint64_t pf_wall_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t_pf_wall0).count());
        charge_pf_stolen(pf_wall_us, pl.req.get());
        const uint64_t pf_up_us = pf_res.pf_stage_upload_us;
        pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
        set_req_cache_meta(*pl.req, PromptCacheSource::None, 0ull, pf_up_us,
                           (pf_wall_us > pf_up_us) ? (pf_wall_us - pf_up_us) : 0ull,
                           pf_res.pf_stage_used != 0);
        // P1-7: keep vl_shm_leases alive until terminal free_slot() so OOM EvictAndRequeue recompute stays valid.
        const int rmin = pf_res.out_rmin[pl.r][pl.s];
        pl.req->replay_min_pos = rmin;
        if (pl.req->req_prompt_logprobs >= 0 && pf_res.pf_prompt_lp_count > 0) {
            pl.req->prompt_lps.assign(arena->pf_prompt_lps,
                                      arena->pf_prompt_lps + pf_res.pf_prompt_lp_count);
        }
        auto do_save_single = [&]() {
            if (pl.req->req_prompt_logprobs < 0 && pfx_enabled && pfx_radix_en &&
                plen >= size_t(PrefixKvLayout::kBlockTokens)) {
                const int p_save = strict_prompt_save_pos(int(plen));
                if (p_save >= PrefixKvLayout::kBlockTokens && (rmin == 0 || (p_save - rmin) >= 128)) {
                    const int owner_r = pl.r;
                    const int save_slot = rep_c1 ? 0 : pl.s;
                    uint64_t single_cid = 0;
                    if (maybe_save_prefix(save_slot, owner_r, pl.req->prompt_ids.data(), p_save, rmin,
                                          /*full_40l=*/true, /*is_post_decode=*/false,
                                          &pl.req->own_prefix_hash_h1, &pl.req->own_prefix_hash_h2,
                                          &single_cid, pl_vl, /*allow_async=*/false,
                                          /*is_think_save=*/false, pl.req)) {
                        pl.req->last_saved_pfx_len = p_save;
                        if (single_cid != 0) update_req_radix_pin(pl.req, single_cid, /*running=*/true);
                    }
                }
            }
        };
        if (!defer_pfx_save) do_save_single();
        reserved_mask[pl.r][pl.s] = false;
        slots[pl.r][pl.s] = pl.req;
        ++active_count;
        slot_guard.commit();
        ctx.active_gauge.store(active_count, std::memory_order_relaxed);
        sync_kv_tokens_gauge();
        const bool need_free_single = deliver_first_token(
            pl.r, pl.s, pf_res.out_tokens[pl.r][pl.s], pf_res.out_logprobs[pl.r][pl.s],
            /*defer_free=*/defer_pfx_save);
        if (defer_pfx_save && !pl.req->cancelled.load(std::memory_order_acquire)) {
            do_save_single();
        }
        if (need_free_single) free_slot(pl.r, pl.s, /*allow_post_decode=*/false);
        sync_kv_tokens_gauge();
        return false;
    } else {
        // P0-1: materialize deferred VL BEFORE push_back_trailing() and active_prefills[pl.r] creation!
        bool defer_vl_rel = has_hit && pfx_radix_en && !pl.req->vl_deferred_items.empty();
        bool vl_salt_mismatch = false;
        if (!prepare_req_vl_for_launch(pl.req, has_hit ? radix_hit.prefix_len : 0,
                                       has_hit ? radix_hit.replay_min_pos : 0,
                                       defer_vl_rel, &vl_salt_mismatch)) {
            return false;  // ~PlacedSlotGuard() runs abort_placed_prefill(pl); trailing items stay intact.
        }
        if (vl_salt_mismatch) {
            // P1-6: invalidate stale radix_hit computed with outdated visual salt and re-query Radix
            // with refreshed vl_prefix_spans. All visual spans are already materialized from pos 0.
            radix_hit = PrefixRadixDir::MatchResult{};
            has_hit = false;
            defer_vl_rel = false;
            if (pl.req->req_prompt_logprobs < 0 && pfx_enabled && pfx_radix_en) {
                const auto* updated_vl = pl.req->vl_prefix_spans.empty() ? nullptr : &pl.req->vl_prefix_spans;
                radix_hit = radix_dir->find_best(pl.req->prompt_ids, replay_tail, updated_vl);
                if (!radix_hit.evicted_slots.empty()) dispatch_local_evicts(radix_hit.evicted_slots);
                sync_radix_gauges();
                has_hit = radix_hit.found;
            }
        }
        push_back_trailing();
        pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
        auto& ap_new = active_prefills[size_t(pl.r)];
        ap_new = std::make_unique<ClusterActivePrefill>();
        ap_new->r = pl.r;
        ap_new->s = pl.s;
        ap_new->req = pl.req;
        ap_new->total = int(plen);
        // 8c multi-DP invariant: the hybrid step updates PF KV ONLY on ap.r (never replicated),
        // so multi-DP Hybrid ActivePrefill stays strictly on ap.r's private slot (use_dummy=false).
        const bool hyb_stage_ok =
            !ccaps.host_kv_offload ||
            int(plen) <= ccaps.decode_linear_token_cap ||
            (!tp4 && live_kv_budget().stage_max_seq >= int(plen));
        const bool use_private_hyb_dp =
            !single_dp && ctx.hybrid_batch_enabled && use_spec && ccaps.supports_hybrid_step &&
            active_count > 0 && !req_has_vl(*pl.req) &&
            pl.req->req_prompt_logprobs < 0 && hyb_stage_ok;
        const int need_dummy_pg = ccaps.kv_paged ? KvGeometry::pages_for_tokens(int(plen)) : 0;
        bool peers_ok_dummy = single_dp || use_private_hyb_dp ||
                              peers_have_dummy_pages(pl.r, need_dummy_pg, /*require_admit=*/true);
        if (!peers_ok_dummy && lazy_park_enabled) {
            for (int rr = 0; rr < sched_world; ++rr) {
                if (rr != pl.r) {
                    reclaim_parked_for(rr, /*need_slots=*/0, /*need_pages=*/need_dummy_pg,
                                       /*need_host_bytes=*/0ull, /*need_stage_frames=*/0,
                                       mono_now_ns(), /*protect_slot=*/-1, /*stage_need_includes_pages=*/false);
                }
            }
            peers_ok_dummy = peers_have_dummy_pages(pl.r, need_dummy_pg, /*require_admit=*/true);
        }
        ap_new->use_dummy = !use_private_hyb_dp && peers_ok_dummy;
        std::memcpy(arena->pf_tokens, pl.req->prompt_ids.data(), plen * sizeof(int32_t));
        set_rpc_vl_spans(pl.req->vl_rpc_spans);
        bool load_ok = false;
        if (has_hit) {
            // Reclaim parked slots across ALL DP ranks BEFORE the prefix load so non-owner DP ranks
            // never OOM while loading into the replicated dummy_slot.
            if (pfx_radix_en) {
                const KvBudgetInfo cur_b_ld = live_kv_budget();
                const int need_pg_ld = ccaps.kv_paged
                                           ? KvGeometry::pages_for_tokens(radix_hit.prefix_len)
                                           : 0;
                const int st_frames_ld =
                    (ccaps.kv_paged && cur_b_ld.stage_max_seq > 0 &&
                     ap_new->total <= cur_b_ld.stage_max_seq &&
                     BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
                         radix_hit.prefix_len, std::max(0, ap_new->total - radix_hit.prefix_len),
                         dec_min_cap_cfg, cur_b_ld.stage_max_seq))
                        ? KvGeometry::stage_frames_for(ap_new->total)
                        : 0;
                const uint64_t est_priv_ld =
                    ccaps.host_kv_offload ? 0ull : (uint64_t(radix_hit.prefix_len) * 720ull);
                for (int rr = 0; rr < sched_world; ++rr) {
                    reclaim_parked_for(rr, /*need_slots=*/0, /*need_pages=*/need_pg_ld,
                                       /*need_host_bytes=*/est_priv_ld,
                                       /*need_stage_frames=*/st_frames_ld, mono_now_ns(),
                                       /*protect_slot=*/(rr == pl.r) ? pl.s : -1,
                                       /*stage_need_includes_pages=*/true);
                }
            }
            const auto t_rst0 = std::chrono::steady_clock::now();
            if (pfx_radix_en) {
                // Lease pinning: pin shared /dev/shm blocks BEFORE workers attach zero-copy views!
                if (ccaps.host_kv_offload && radix_hit.ckpt_id != 0) {
                    pl.req->prefix_lease_id = radix_dir->acquire_lease_for_ckpt(radix_hit.ckpt_id);
                    sync_radix_gauges();
                }
                // Owner-only soft session pin (inherits cleanly via continues_pin!)
                if (radix_hit.ckpt_id != 0) {
                    update_req_radix_pin(pl.req, radix_hit.ckpt_id, /*running=*/true);
                }
                auto& px = begin_frame(g2m::StepFrameKind::PrefixLoad).body.prefix;
                fill_radix_prefix_load(px, ap_new->use_dummy ? dummy_slot : pl.s,
                                       (ap_new->use_dummy || single_dp) ? -1 : pl.r,
                                       radix_hit.prefix_len, radix_hit.replay_min_pos,
                                       radix_hit.full_40l, /*shm_share=*/true,
                                       radix_hit.block_slots, radix_hit.ckpt_slot,
                                       radix_hit.ckpt_bytes, arena->pfx_block_slots);
                const g2m::StepFrameResult px_res = submit_frame_capture();
                load_ok = (px_res.pfx_load_ok != 0);
                if (load_ok) {
                    ap_new->off = radix_hit.prefix_len;
                    ap_new->replay_min_pos = radix_hit.replay_min_pos;
                } else {
                    if (pl.req->prefix_lease_id != 0) {
                        radix_dir->release_lease(pl.req->prefix_lease_id);
                        pl.req->prefix_lease_id = 0;
                        sync_radix_gauges();
                    }
                    update_req_radix_pin(pl.req, 0, /*running=*/true);
                }
            }
            if (load_ok) {
                const uint64_t rst_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t_rst0).count());
                ctx.pfx_last_restore_us_gauge.store(rst_us, std::memory_order_relaxed);
                ctx.pfx_total_restore_us_gauge.fetch_add(rst_us, std::memory_order_relaxed);
                ctx.pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
                ap_new->need_reset = false;
                ap_new->hist_seeded = false;
                pl.req->cached_prompt_tokens.store(ap_new->off, std::memory_order_relaxed);
                set_req_cache_meta(*pl.req, PromptCacheSource::Radix, rst_us);
                ctx.pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                ctx.pfx_saved_toks_gauge.fetch_add(uint64_t(ap_new->off), std::memory_order_relaxed);
                // Yield 1 decode turn after a long (>=16K) prefix restore so active decode ITL stays smooth!
                if (active_count > 0 && ap_new->off >= StepPlanRouter::kLongPrefixYieldTokens) {
                    yield_after_long_prefix_load = true;
                }
            }
        }
        if (!load_ok) {
            if (defer_vl_rel && !pl.req->vl_deferred_items.empty()) {
                // PrefixLoad failed after VL prep skipped [0, radix_hit.prefix_len):
                // re-materialize at eff_hit_pos=0 before dropping deferred raw payloads.
                if (!prepare_req_vl_for_launch(pl.req, 0, 0, /*defer_release_raw=*/false)) {
                    // ~PlacedSlotGuard() runs abort_placed_prefill(pl) (resets active_prefills[pl.r] too).
                    // push_back_trailing() already returned trailing items to pending_q & marked done_pf.
                    return true;
                }
                set_rpc_vl_spans(pl.req->vl_rpc_spans);
            }
            ap_new->off = 0; ap_new->replay_min_pos = 0;
            ap_new->need_reset = true; ap_new->hist_seeded = true;
            if (pfx_enabled) ctx.pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
            pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
            set_req_cache_meta(*pl.req, PromptCacheSource::None, 0ull);
        }
        if (defer_vl_rel) pl.req->release_vl_deferred_raw();
        // Reclaim Parked slots across ALL DP ranks AFTER the prefix load so the dummy_slot
        // mapped pages don't starve PrefillStage.
        ap_new->initial_off = ap_new->off;
        for (int rr = 0; rr < sched_world; ++rr) {
            reclaim_stage_before_prefill(rr, ap_new->off, ap_new->total, (rr == pl.r) ? pl.s : -1);
        }
        ap_new->save_points =
            build_save_points(pl.req->prompt_ids, ap_new->total, ap_new->off, &ap_new->interior_pos);
        sync_prefill_gauges();
        slot_guard.commit();
        return true;
    }
}

}  // namespace g2m
