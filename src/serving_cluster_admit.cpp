// SPDX-License-Identifier: Apache-2.0
// Scheduler module: DP ALL/ANY vote round-1 + starvation-free SRPT admission & 4b slot placement.
// Phase 2: every control-plane op is dispatched as a typed StepFrame (no legacy cmd tokens).
#include "serving_cluster_core.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>

namespace g2m {

namespace {

// Per-worker-rank TP fan-out check on the StepFrame result slab (`res_ok` is filled per rank).
bool ranks_res_ok(const g2m::StepFrameResult& res, int r_lo, int r_hi) noexcept {
    for (int wr = r_lo; wr < r_hi; ++wr) {
        if (res.res_ok[wr] == 0) return false;
    }
    return true;
}

}  // namespace

AdmissionGuard::AdmissionVerdict ClusterScheduler::evaluate_unified_admission(
    const UnifiedAdmitInput& in, KvBudgetInfo& live_b,
    bool* out_aged_pages, bool* out_aged_host) {
    // 1. OOM post-preemption admission cooldown gate (exempts first request when idle).
    double kv_ratio_cd = 0.0;
    if (ccaps.kv_paged && live_b.total_frames > 0) {
        kv_ratio_cd = std::clamp(
            double(std::max(0, live_b.total_frames - live_b.free_frames)) /
                double(live_b.total_frames),
            0.0, 1.0);
    } else {
        int64_t used_toks = 0, cap_toks = 0;
        for (int rr = 0; rr < sched_world; ++rr) {
            used_toks += std::max<int64_t>(0, rank_kv_tokens[rr]);
            cap_toks += std::max<int64_t>(1, int64_t(slots_per_rank) * int64_t(gen_seq_cap));
        }
        kv_ratio_cd =
            (cap_toks > 0) ? std::clamp(double(used_toks) / double(cap_toks), 0.0, 1.0) : 0.0;
    }
    if (!in.is_first_when_idle && oom_preempt.in_admission_cooldown(step_seq, kv_ratio_cd)) {
        ctx.admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
        return AdmissionGuard::AdmissionVerdict::DeferPages;
    }

    // 2. Reclaim parked slots under KV watermark BEFORE deferring.
    bool eff_kv_wm = ctx.admission_guard.share_ctl.kv_wm_active;
    if (eff_kv_wm && lazy_park_enabled && ccaps.kv_paged && live_b.total_frames > 0) {
        const int want_free_lo =
            std::max(in.delta_pages, int(std::ceil(0.16 * double(live_b.total_frames))));
        if (reclaim_parked_for(in.target_r, /*need_slots=*/0, want_free_lo,
                               /*need_host_bytes=*/0ull, /*need_stage_frames=*/0, mono_now_ns(),
                               in.protect_slot, /*stage_need_includes_pages=*/false) > 0) {
            live_b = live_kv_budget();
            const double new_ratio =
                double(std::max(0, live_b.total_frames - live_b.free_frames)) /
                double(live_b.total_frames);
            if (new_ratio <= AdaptivePrefillShareController::kKvWatermarkLo) {
                ctx.admission_guard.share_ctl.kv_wm_active = false;
                ctx.kv_wm_blocked_gauge.store(0, std::memory_order_relaxed);
                eff_kv_wm = false;
            }
        }
    }

    // 3. Unified AdmissionWatermark + AdmissionGuard verdict.
    AdmissionGuard::AdmissionCheckInput adm_in;
    adm_in.free_slots = std::max(0, slots_per_rank - rank_load[in.target_r]);
    if (in.protect_slot >= 0 && adm_in.free_slots == 0) adm_in.free_slots = 1;
    adm_in.delta_pages = ccaps.kv_paged ? in.delta_pages : 0;
    const int admit_free_raw =
        ccaps.kv_paged ? rank_admit_free_now(in.target_r) : in.delta_pages;
    adm_in.admit_free_pages =
        ccaps.kv_paged
            ? watermark.effective_admit_free(admit_free_raw, active_count, live_b.total_frames,
                                             active_count == 0)
            : in.delta_pages;
    adm_in.active_running_count = active_count;
    const uint64_t base_priv_now =
        ccaps.host_kv_offload ? std::max(rank_host_priv_now(in.target_r), in.active_est_priv)
                              : 0ull;
    adm_in.host_priv_bytes = base_priv_now + in.batch_est_priv;
    adm_in.need_host_bytes = ccaps.host_kv_offload ? in.delta_host_bytes : 0ull;
    adm_in.host_priv_budget = ccaps.host_kv_offload ? live_b.host_private_budget_bytes : 0ull;
    adm_in.kv_wm_blocked = eff_kv_wm;
    adm_in.is_first_when_idle = in.is_first_when_idle;
    adm_in.is_overdue = in.is_overdue;
    adm_in.pcie_bp_active = ccaps.host_kv_offload && ctx.pcie_bp.active;
    adm_in.prompt_len = in.prompt_len;
    adm_in.waited_sec = in.waited_sec;
    adm_in.pcie_max_defer_sec =
        (srpt_cfg.aging_sec > 0.0) ? srpt_cfg.aging_sec : PcieBackpressureController::kMaxDeferSec;
    const auto adm_v = AdmissionGuard::evaluate_admission(adm_in);
    if (adm_v != AdmissionGuard::AdmissionVerdict::Admit) {
        if (adm_v == AdmissionGuard::AdmissionVerdict::DeferPages) {
            if (in.is_overdue && out_aged_pages) *out_aged_pages = true;
            ctx.admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
        } else if (adm_v == AdmissionGuard::AdmissionVerdict::SkipOversizedHol ||
                   adm_v == AdmissionGuard::AdmissionVerdict::DeferKvWatermark) {
            ctx.admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
        } else if (adm_v == AdmissionGuard::AdmissionVerdict::DeferHostBytes) {
            if (in.is_overdue && out_aged_host) *out_aged_host = true;
            ctx.admit_4b_host_defers.fetch_add(1, std::memory_order_relaxed);
        } else if (adm_v == AdmissionGuard::AdmissionVerdict::DeferPcieBackpressure) {
            ctx.admit_4b_cl2_defers.fetch_add(1, std::memory_order_relaxed);
        }
    }
    return adm_v;
}

void ClusterScheduler::run_dp_vote_round1() {
    dp_vote_active = false;
    dp_vote_r1_pass = true;
    dp_vote_any_scheduled = false;
    any_admitted = false;
    bypass_admitted_count = 0;
    if (any_active_prefill() || single_dp || sched_world <= 1 ||
        ctx.stop_sched.load(std::memory_order_acquire)) {
        return;
    }
    if (active_count == 0) {
        ctx.dp_vote_state.decode_step = 0;
        return;
    }

    // Decode-branch zombie cancel cleanup before Round-1 voting (livelock immunity!)
    bool has_live_waiting = false;
    {
        std::lock_guard lk(ctx.q_mu);
        if (!ctx.pending_q.empty()) {
            std::vector<std::shared_ptr<ClusterRequestState>> tmp_w(ctx.pending_q.begin(), ctx.pending_q.end());
            const size_t removed = DpAllAnyVoteState::cleanup_cancelled_waiting(
                tmp_w, [](const std::shared_ptr<ClusterRequestState>& r) {
                    return !r || r->cancelled.load(std::memory_order_acquire);
                });
            if (removed > 0) {
                ctx.pending_q.assign(tmp_w.begin(), tmp_w.end());
                ctx.pending_gauge.store(int(ctx.pending_q.size()), std::memory_order_relaxed);
            }
            has_live_waiting = !ctx.pending_q.empty();
        }
    }
    if (!has_live_waiting) return;
    dp_vote_active = true;
    double r_kv[kClusterMaxRanks]{};
    uint8_t r_want[kClusterMaxRanks]{};
    const KvBudgetInfo vkb = live_kv_budget();
    const int n_vote_ranks = std::min(sched_world, kClusterMaxRanks);
    for (int rr = 0; rr < n_vote_ranks; ++rr) {
        if (ccaps.kv_paged && vkb.total_frames > 0) {
            const int af = rank_admit_free_now(rr);
            r_kv[rr] = std::clamp(1.0 - double(af) / double(vkb.total_frames), 0.0, 1.0);
        } else {
            const int64_t rcap = std::max<int64_t>(1, int64_t(slots_per_rank) * int64_t(gen_seq_cap));
            r_kv[rr] = std::clamp(double(rank_kv_tokens[rr]) / double(rcap), 0.0, 1.0);
        }
        r_want[rr] = (rank_load[rr] < slots_per_rank) ? 1u : 0u;
    }
    dp_vote_r1_pass = ctx.dp_vote_state.evaluate_round1(dp_vote_cfg, n_vote_ranks, r_kv, r_want);
    if (!dp_vote_r1_pass) {
        (void)ctx.dp_vote_state.commit_round2(false, false);
    }
}

std::vector<ClusterPlaced> ClusterScheduler::run_srpt_admit_and_place() {
    std::vector<ClusterPlaced> placed;
    if (any_active_prefill() || !dp_vote_r1_pass || ctx.stop_sched.load(std::memory_order_acquire)) {
        return placed;
    }
    idle_audited = false;
    const int avail = max_conc - active_count;
    if (avail <= 0) return placed;

    std::vector<std::shared_ptr<ClusterRequestState>> all_pending;
    {
        std::lock_guard lk(ctx.q_mu);
        if (ctx.pending_q.empty()) return placed;
        all_pending.reserve(ctx.pending_q.size());
        while (!ctx.pending_q.empty()) {
            auto r = std::move(ctx.pending_q.front());
            ctx.pending_q.pop_front();
            if (!r->cancelled.load(std::memory_order_acquire)) {
                all_pending.push_back(std::move(r));
            }
        }
        ctx.pending_gauge.store(int(ctx.pending_q.size()), std::memory_order_relaxed);
    }
    if (all_pending.empty()) return placed;
    // FG3a Starvation-Free SRPT + bounded same-tier LCP clustering over the full pending queue:
    //   1. Overdue requests (aged OR passed_over >= patience) go FIFO first; 2. the rest order by
    //   shortest remaining uncached delta (Parked + Radix aware); 3. unselected keep passed_over.
    const auto sort_now = std::chrono::steady_clock::now();
    std::vector<PrefillCandidate> srpt_cands;
    srpt_cands.reserve(all_pending.size());
    for (size_t i = 0; i < all_pending.size(); ++i) {
        const auto& r = all_pending[i];
        int best_hit = 0;
        if (r->req_prompt_logprobs < 0) {
            if (pfx_enabled) {
                const int rh = probe_hit_len(
                    r->prompt_ids, r->vl_prefix_spans.empty() ? nullptr : &r->vl_prefix_spans);
                best_hit = std::max(best_hit, rh);
            }
            if (lazy_park_enabled) {
                const auto* vl_p = r->vl_parked_spans.empty() ? nullptr : &r->vl_parked_spans;
                for (int rr = 0; rr < sched_world; ++rr) {
                    const auto pm = lazy_parks[size_t(rr)].find_best_resume(
                        r->prompt_ids, pinned_prefill_slot_for(rr), vl_p);
                    if (pm.found && pm.resume_pos > best_hit) best_hit = pm.resume_pos;
                }
            }
        }
        PrefillCandidate c;
        c.index = i;
        c.enqueue_seq = r->id;
        c.prompt_len = int(r->prompt_ids.size());
        c.cached_prefix_len = best_hit;
        c.waited_sec = std::chrono::duration<double>(sort_now - r->t_enqueued).count();
        c.passed_over_count = r->srpt_passed_over;
        c.cancelled = r->cancelled.load(std::memory_order_acquire);
        c.has_prompt_logprobs = (r->req_prompt_logprobs >= 0);
        c.has_vl_spans = req_has_vl(*r);
        c.has_valid_cache_hit = (best_hit > 0);
        c.fits_seq_cap = true;
        c.admission_ok = true;
        srpt_cands.push_back(c);
    }
    std::function<int(size_t, size_t)> lcp_fn = nullptr;
    if (kPfxPriority && pfx_enabled && all_pending.size() > 2) {
        lcp_fn = [&](size_t ia, size_t ib) -> int {
            const auto& a = all_pending[ia]->prompt_ids;
            const auto& b = all_pending[ib]->prompt_ids;
            const size_t lim = std::min(a.size(), b.size());
            size_t k = 0;
            while (k + 64 <= lim &&
                   std::memcmp(a.data() + k, b.data() + k, 64 * sizeof(int32_t)) == 0) {
                k += 64;
            }
            while (k < lim && a[k] == b[k]) ++k;
            return int(k);
        };
    }
    size_t overdue_cnt = 0;
    const auto srpt_ord = PrefillSrptPolicy::order_pending_srpt(
        srpt_cands, srpt_cfg, lcp_fn, PrefixKvLayout::kBlockTokens, &overdue_cnt);

    const size_t take = std::min<size_t>(size_t(avail), srpt_ord.size());
    std::vector<uint8_t> admitted_mask(all_pending.size(), 0u);
    std::vector<int> passed_counts(all_pending.size(), 0);
    std::vector<uint64_t> enq_seqs(all_pending.size(), 0ull);
    for (size_t i = 0; i < all_pending.size(); ++i) {
        passed_counts[i] = all_pending[i]->srpt_passed_over;
        enq_seqs[i] = all_pending[i]->id;
    }
    std::vector<std::shared_ptr<ClusterRequestState>> batch_admit;
    batch_admit.reserve(take);
    for (size_t k = 0; k < take; ++k) {
        const size_t idx = srpt_ord[k];
        admitted_mask[idx] = 1u;
        auto& r = all_pending[idx];
        if (ctx.cb_cfg.enabled) {
            r->cb.init(ctx.cb_cfg, r->id);
            r->cb_tokens.clear();
        }
        batch_admit.push_back(std::move(r));
    }
    bool pending_still_waiting = false;
    if (take < srpt_ord.size()) {
        PrefillSrptPolicy::record_passed_over(passed_counts, enq_seqs, admitted_mask);
        std::vector<std::shared_ptr<ClusterRequestState>> keep_waiting;
        keep_waiting.reserve(srpt_ord.size() - take);
        for (size_t k = take; k < srpt_ord.size(); ++k) {
            const size_t idx = srpt_ord[k];
            if (all_pending[idx]) {
                all_pending[idx]->srpt_passed_over = passed_counts[idx];
                keep_waiting.push_back(std::move(all_pending[idx]));
            }
        }
        std::lock_guard lk(ctx.q_mu);
        for (size_t k = keep_waiting.size(); k > 0; --k) {
            ctx.pending_q.push_front(std::move(keep_waiting[k - 1]));
        }
        ctx.pending_gauge.store(int(ctx.pending_q.size()), std::memory_order_relaxed);
        pending_still_waiting = !ctx.pending_q.empty();
    } else {
        std::lock_guard lk(ctx.q_mu);
        ctx.pending_gauge.store(int(ctx.pending_q.size()), std::memory_order_relaxed);
        pending_still_waiting = !ctx.pending_q.empty();
    }
    if (pending_still_waiting) {
        // W3.5 S7: unpin idle Radix sessions only under real Radix capacity pressure (>=80%).
        release_idle_radix_pins_for_waiting(/*force_unpin=*/false);
    }
    if (batch_admit.empty()) return placed;
    const size_t aged_cnt = std::min<size_t>(overdue_cnt, batch_admit.size());
    if (aged_cnt > 0) {
        ctx.srpt_overdue_promotions_total.fetch_add(uint64_t(aged_cnt), std::memory_order_relaxed);
    }

    placed.reserve(batch_admit.size());
    std::vector<std::shared_ptr<ClusterRequestState>> deferred_4b;
    uint64_t active_est_priv_r[kClusterMaxRanks]{};
    for (int ar = 0; ar < sched_world; ++ar) {
        for (int as = 0; as < slots_per_rank; ++as) {
            if (slots[ar][as]) active_est_priv_r[ar] += slots[ar][as]->kv_est_private_bytes;
        }
    }
    uint64_t batch_est_priv_r[kClusterMaxRanks]{};
    bool aged_blocked_pages = false;
    bool aged_blocked_host = false;
    const auto admit_now = std::chrono::steady_clock::now();
    const int dec_min_cap_cfg = ccaps.decode_linear_token_cap;

    // Typed StepFrame shorthands: KV reserve (with per-worker `res_ok` rollback signal) + slot release.
    auto kv_reserve = [&](int r, int s, int tokens) -> bool {
        auto& so = begin_frame(g2m::StepFrameKind::KvReserve).body.slot_op;
        so.target_rank = single_dp ? -1 : r;
        so.slot_a = s;
        so.reserve_tokens = tokens;
        const StepFrameResult res = submit_frame_capture();
        return ranks_res_ok(res, r * tp_sz, std::min(world_size, (r + 1) * tp_sz));
    };
    auto slot_release = [&](int r, int s) {
        auto& so = begin_frame(g2m::StepFrameKind::SlotRelease).body.slot_op;
        so.target_rank = single_dp ? -1 : r;
        so.slot_a = s;
        submit_frame();
    };

    auto pick_dp_rank = [&](int64_t inc_toks_in, int req_pages_in, uint64_t req_host_in,
                            uint64_t priv_budget_in, int64_t waited_ms_in) -> int {
        return pick_dp_rank_policy(inc_toks_in, req_pages_in, req_host_in, priv_budget_in,
                                   waited_ms_in, batch_est_priv_r, active_est_priv_r);
    };

    for (size_t bi = 0; bi < batch_admit.size(); ++bi) {
        auto& req = batch_admit[bi];
        const bool is_aged = (bi < aged_cnt);
        const int64_t inc_toks = int64_t(req->prompt_ids.size());
        const int target_total = DecodeReservePolicy::target_total_tokens(
            int(req->prompt_ids.size()), req->max_tokens, gen_seq_cap);
        KvBudgetInfo live_b = live_kv_budget();
        const int est_total = DecodeReservePolicy::initial_reserve_tokens(
            int(req->prompt_ids.size()), req->max_tokens, gen_seq_cap,
            ccaps.kv_paged ? live_b.total_frames : 0);
        const int need_pages = KvGeometry::pages_for_tokens(est_total);
        const int hit_len = (req->req_prompt_logprobs < 0 && pfx_enabled)
                                ? probe_hit_len(req->prompt_ids,
                                                req->vl_prefix_spans.empty() ? nullptr : &req->vl_prefix_spans)
                                : 0;
        const int priv_toks = std::max(0, est_total - hit_len);
        const uint64_t est_priv_b = uint64_t(priv_toks) * 720ull;  // 2.5 rows/tok * 288 B/row
        const bool is_first_when_idle = (active_count == 0 && placed.empty());

        // Fail-closed guard: reject ONLY if prompt + 1 token physically exceeds the entire page pool.
        if (ccaps.kv_paged && live_b.total_frames > 0 && est_total <= 0) {
            req->push_token(-1, true, "length");
            continue;
        }

        // Anti-starvation barrier: an aged (>= 15s) request blocked on pages/host blocks fresh ones.
        if (!is_aged && (aged_blocked_pages || aged_blocked_host)) {
            if (aged_blocked_pages) ctx.admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
            else ctx.admit_4b_host_defers.fetch_add(1, std::memory_order_relaxed);
            deferred_4b.push_back(std::move(req));
            continue;
        }

        // Phase 4A W4 (§0 #3) + Phase 6 W1.3: Probe per-rank LazyParkTable for 0-ms in-place ResumeParked
        ParkResumeMatch pm;
        int pm_r = 0;
        if (lazy_park_enabled && req->req_prompt_logprobs < 0) {
            const auto* vl_p = req->vl_parked_spans.empty() ? nullptr : &req->vl_parked_spans;
            for (int rr = 0; rr < sched_world; ++rr) {
                const ParkResumeMatch cand = lazy_parks[size_t(rr)].find_best_resume(
                    req->prompt_ids, pinned_prefill_slot_for(rr), vl_p);
                if (cand.found && (!pm.found || cand.resume_pos > pm.resume_pos)) {
                    pm = cand;
                    pm_r = rr;
                }
            }
        }
        const bool avoid_multi_dp_park = BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
            single_dp, ccaps.host_kv_offload, pm.found,
            int(req->prompt_ids.size()), pm.resume_pos, hit_len,
            ccaps.decode_linear_token_cap, PrefixKvLayout::kBlockTokens);
        const bool use_park_resume = pm.found && (pm.resume_pos >= hit_len) && !avoid_multi_dp_park;
        bool has_peer_park_match = false;
        if (use_park_resume) {
            for (size_t bj = bi + 1; bj < batch_admit.size(); ++bj) {
                const auto* bj_vl = batch_admit[bj]->vl_parked_spans.empty()
                                        ? nullptr
                                        : &batch_admit[bj]->vl_parked_spans;
                if (batch_admit[bj]->req_prompt_logprobs < 0 &&
                    lazy_parks[size_t(pm_r)].match_slot(pm.slot, batch_admit[bj]->prompt_ids,
                                                        pinned_prefill_slot_for(pm_r), bj_vl).found) {
                    has_peer_park_match = true;
                    break;
                }
            }
        }

        const int64_t req_wait_ms = std::max<int64_t>(
            0, std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now() - req->t_enqueued).count());
        int target_r = use_park_resume
                           ? pm_r
                           : pick_dp_rank(inc_toks, need_pages, est_priv_b, live_b.host_private_budget_bytes, req_wait_ms);
        if (target_r < 0) {
            for (size_t k = bi; k < batch_admit.size(); ++k) deferred_4b.push_back(std::move(batch_admit[k]));
            break;
        }

        int need_slots_req = 1;
        int delta_pages = need_pages;
        uint64_t delta_host_bytes = est_priv_b;
        int protect_slot = -1;
        if (use_park_resume) {
            protect_slot = pm.slot;
            if (!has_peer_park_match) {
                need_slots_req = 0;
                delta_pages =
                    std::max(0, need_pages - lazy_parks[size_t(target_r)].slot_meta(pm.slot).pages_reserved);
                delta_host_bytes = uint64_t(std::max(0, est_total - pm.committed_len)) * 720ull;
            } else {
                need_slots_req = 1;
                delta_pages = need_pages;
                delta_host_bytes = uint64_t(est_total) * 720ull;
            }
        }
        const int eff_start_off = use_park_resume ? pm.resume_pos : hit_len;
        const int new_pf_toks = std::max(0, int(req->prompt_ids.size()) - eff_start_off);
        const bool want_stage =
            ccaps.kv_paged && ccaps.host_kv_offload && live_b.stage_max_seq > 0 &&
            BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
                eff_start_off, new_pf_toks, dec_min_cap_cfg, live_b.stage_max_seq);
        const int need_stage_frames =
            want_stage ? KvGeometry::stage_frames_for(int(req->prompt_ids.size())) : 0;

        // W4 (§0 #5) + W1.3: proactive LRU reclaim BEFORE 4b checks so Parked slots never cause false defers!
        if (lazy_park_enabled) {
            const uint64_t cur_priv_now = rank_host_priv_now(target_r);
            const uint64_t priv_inflight =
                batch_est_priv_r[target_r] +
                (active_est_priv_r[target_r] > cur_priv_now ? (active_est_priv_r[target_r] - cur_priv_now) : 0ull);
            const uint64_t now_ns = mono_now_ns();
            const int ev_cnt = reclaim_parked_for(
                target_r, need_slots_req, delta_pages, delta_host_bytes + priv_inflight,
                need_stage_frames, now_ns, protect_slot, /*stage_need_includes_pages=*/true);
            if (ev_cnt > 0) live_b = live_kv_budget();
            // Fork cannot fit a 2nd slot / duplicate pages / host budget -> 0-slot in-place ResumeParked.
            if (use_park_resume && has_peer_park_match) {
                const bool fork_no_slot = (lazy_parks[size_t(target_r)].free_count() < 1);
                const bool fork_no_pages = ccaps.kv_paged && !is_first_when_idle &&
                                           (rank_admit_free_now(target_r) < delta_pages);
                const uint64_t base_priv_chk = std::max(rank_host_priv_now(target_r), active_est_priv_r[target_r]);
                const bool fork_no_host =
                    ccaps.host_kv_offload && !is_first_when_idle &&
                    live_b.host_private_budget_bytes > 0 &&
                    (base_priv_chk + batch_est_priv_r[target_r] + delta_host_bytes >
                     live_b.host_private_budget_bytes);
                if (fork_no_slot || fork_no_pages || fork_no_host) {
                    has_peer_park_match = false;
                    need_slots_req = 0;
                    delta_pages = std::max(
                        0, need_pages - lazy_parks[size_t(target_r)].slot_meta(pm.slot).pages_reserved);
                    delta_host_bytes = uint64_t(std::max(0, est_total - pm.committed_len)) * 720ull;
                    const uint64_t cur_priv_fb = rank_host_priv_now(target_r);
                    const uint64_t priv_inflight_fb =
                        batch_est_priv_r[target_r] +
                        (active_est_priv_r[target_r] > cur_priv_fb ? (active_est_priv_r[target_r] - cur_priv_fb) : 0ull);
                    const int ev_fb = reclaim_parked_for(
                        target_r, need_slots_req, delta_pages, delta_host_bytes + priv_inflight_fb,
                        need_stage_frames, now_ns, protect_slot, /*stage_need_includes_pages=*/true);
                    if (ev_fb > 0) live_b = live_kv_budget();
                }
            }
        }

        // Unified admission guard (OOM cooldown + KV watermark + AdmissionWatermark + AdmissionGuard).
        {
            UnifiedAdmitInput uin;
            uin.target_r = target_r;
            uin.delta_pages = delta_pages;
            uin.delta_host_bytes = delta_host_bytes;
            uin.active_est_priv = active_est_priv_r[target_r];
            uin.batch_est_priv = batch_est_priv_r[target_r];
            uin.prompt_len = use_park_resume ? new_pf_toks : int(req->prompt_ids.size());
            uin.waited_sec = std::chrono::duration<double>(admit_now - req->t_enqueued).count();
            uin.is_first_when_idle = is_first_when_idle;
            uin.is_overdue = is_aged;
            uin.protect_slot = protect_slot;
            if (evaluate_unified_admission(uin, live_b, &aged_blocked_pages, &aged_blocked_host) !=
                AdmissionGuard::AdmissionVerdict::Admit) {
                deferred_4b.push_back(std::move(req));
                continue;
            }
        }

        // On DP2xTP4xEP8, dp_mode=true disables MME pf128/pf256 (hbm_pf_ok = !(is_dp2_tp4 && dp_mode)),
        // causing a ~100x TPC-GEMV cliff on long prompts (e.g. 185s vs 2s for 16K OOM recompute).
        // While active requests are running, defer >2048-tok non-park-resume prompts if a peer DP rank
        // cannot spare real SP8 dummy_slot frames (even after parked reclaim), so they launch at full
        // 8-card SP8 speed as soon as peer frames free up (zero livelock: never defers when idle).
        if (ccaps.is_dp2_tp4 && !single_dp && ccaps.kv_paged && !use_park_resume &&
            (active_count > 0 || !placed.empty()) && int(req->prompt_ids.size()) > 2048) {
            const int plen_i = int(req->prompt_ids.size());
            const int need_dummy_pg = KvGeometry::pages_for_tokens(plen_i);
            const bool need_chunked_admit = (chunk_slice_toks > 0 && plen_i > chunk_slice_toks);
            bool peers_ok = peers_have_dummy_pages(target_r, need_dummy_pg, need_chunked_admit);
            if (!peers_ok && lazy_park_enabled) {
                const uint64_t now_ns = mono_now_ns();
                for (int rr = 0; rr < sched_world; ++rr) {
                    if (rr != target_r) {
                        (void)reclaim_parked_for(rr, /*need_slots=*/0, /*need_pages=*/need_dummy_pg,
                                                 /*need_host_bytes=*/0ull, /*need_stage_frames=*/0,
                                                 now_ns, /*protect_slot=*/-1, /*stage_need_includes_pages=*/false);
                    }
                }
                peers_ok = peers_have_dummy_pages(target_r, need_dummy_pg, need_chunked_admit);
            }
            if (!peers_ok) {
                if (is_aged) aged_blocked_pages = true;
                ctx.admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
                deferred_4b.push_back(std::move(req));
                continue;
            }
        }

        // 4b Dimension (a): Slot placement (in-place ResumeParked, concurrent fork CopySlot, or fresh)
        if (use_park_resume && !has_peer_park_match) {
            const int r = target_r;
            const int s = pm.slot;
            if (ccaps.kv_paged) {
                if (!kv_reserve(r, s, est_total)) {
                    // Restore shrunk reservation without destroying Parked KV!
                    (void)kv_reserve(r, s, pm.committed_len);
                    if (is_first_when_idle) {
                        req->push_token(-1, true, "length");
                        continue;
                    }
                    if (is_aged) aged_blocked_pages = true;
                    ctx.admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
                    deferred_4b.push_back(std::move(req));
                    continue;
                }
                req->kv_reserved_pages = need_pages;
            }
            req->kv_reserved_tokens = est_total;
            req->kv_target_total_tokens = target_total;
            ParkedSlotMeta taken = lazy_parks[size_t(r)].take_for_resume(s, mono_now_ns());
            req->prefix_lease_id = taken.prefix_lease_id;
            req->prefix_pin_id = taken.prefix_pin_id;
            req->prefix_pin_owner_id = taken.prefix_pin_owner_id;
            if (req->prefix_pin_id != 0 && radix_dir) {
                if (!radix_dir->set_pin_running(req->prefix_pin_owner_id, req->prefix_pin_id,
                                               /*is_running=*/true)) {
                    req->prefix_pin_id = 0;
                    req->prefix_pin_owner_id = 0;
                }
                sync_radix_gauges();
            }
            taken.prefix_lease_id = 0;
            taken.prefix_pin_id = 0;
            taken.prefix_pin_owner_id = 0;
            req->kv_est_private_bytes = taken.est_private_bytes + delta_host_bytes;
            batch_est_priv_r[r] += delta_host_bytes;
            reserved_mask[r][s] = true;
            bump_slot_generation(r, s);
            ++rank_load[r];
            rank_kv_tokens[r] += inc_toks;
            req->kv_tokens_accounted = inc_toks;
            ClusterPlaced pl_item;
            pl_item.r = r;
            pl_item.s = s;
            pl_item.req = req;
            req->assigned_dp_rank.store(r, std::memory_order_relaxed);
            pl_item.resumed_from_park = true;
            pl_item.resume_from_copy = false;
            pl_item.resume_start_off = pm.resume_pos;
            pl_item.resume_replay_min_pos = taken.replay_min_pos;
            pl_item.resume_last_saved_pfx_len = std::min(taken.last_saved_pfx_len, pm.resume_pos);
            pl_item.saved_park_meta = std::move(taken);
            placed.push_back(std::move(pl_item));
            sync_park_gauges();
            continue;
        }

        int r = target_r, s = -1;
        int copy_src_slot = use_park_resume ? pm.slot : -1;
        if (lazy_park_enabled) {
            int disp_src = -1, disp_dst = -1;
            const int target_s = lazy_parks[size_t(r)].find_slot_for_new_active(
                pinned_prefill_slot_for(r), disp_src, disp_dst);
            if (target_s < 0) {
                for (size_t k = bi; k < batch_admit.size(); ++k) {
                    deferred_4b.push_back(std::move(batch_admit[k]));
                }
                break;
            }
            if (disp_src >= 0 && disp_dst >= 0) {
                displace_parked_to_free(r, disp_src, disp_dst, mono_now_ns());
                if (copy_src_slot == disp_src) copy_src_slot = disp_dst;
            }
            s = target_s;
        } else if (!find_best_free(
                       r, s, inc_toks, need_pages,
                       std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::milliseconds>(
                                                admit_now - req->t_enqueued)
                                                .count()))) {
            for (size_t k = bi; k < batch_admit.size(); ++k) {
                deferred_4b.push_back(std::move(batch_admit[k]));
            }
            break;
        }
        if (ccaps.kv_paged) {
            if (!kv_reserve(r, s, est_total)) {
                // Roll back partial reservations cleanly before deferring (or rejecting if idle)!
                slot_release(r, s);
                if (is_first_when_idle) {
                    req->push_token(-1, true, "length");
                    continue;
                }
                if (is_aged) aged_blocked_pages = true;
                ctx.admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
                deferred_4b.push_back(std::move(req));
                continue;
            }
            req->kv_reserved_pages = need_pages;
        }
        req->kv_reserved_tokens = est_total;
        req->kv_target_total_tokens = target_total;
        ClusterPlaced pl_item;
        pl_item.r = r;
        pl_item.s = s;
        pl_item.req = req;
        req->assigned_dp_rank.store(r, std::memory_order_relaxed);
        if (use_park_resume && has_peer_park_match && copy_src_slot >= 0) {
            // Concurrent multi-way fork from Parked slot via live CopySlot (leaves Parked intact for peers!)
            const auto& src_meta = lazy_parks[size_t(r)].slot_meta(copy_src_slot);
            const int src_rmin = src_meta.replay_min_pos;
            const int src_saved = src_meta.last_saved_pfx_len;
            auto& so = begin_frame(g2m::StepFrameKind::CopySlot).body.slot_op;
            so.target_rank = single_dp ? -1 : r;
            so.slot_a = copy_src_slot;
            so.slot_b = s;
            so.seq_len = pm.resume_pos;
            submit_frame();
            pl_item.resumed_from_park = true;
            pl_item.resume_from_copy = true;
            pl_item.resume_start_off = pm.resume_pos;
            pl_item.resume_replay_min_pos = src_rmin;
            pl_item.resume_last_saved_pfx_len = std::min(src_saved, pm.resume_pos);
        }
        if (lazy_park_enabled) {
            lazy_parks[size_t(r)].mark_active(s, mono_now_ns());
            sync_park_gauges();
        }
        req->kv_est_private_bytes = delta_host_bytes;
        batch_est_priv_r[r] += delta_host_bytes;
        reserved_mask[r][s] = true;
        bump_slot_generation(r, s);
        ++rank_load[r];
        rank_kv_tokens[r] += inc_toks;
        req->kv_tokens_accounted = inc_toks;
        placed.push_back(std::move(pl_item));
    }

    if (!deferred_4b.empty()) {
        // Phase 6 W3.4 (H5): release non-running Radix session pins whenever admissions defer.
        release_idle_radix_pins_for_waiting(/*force_unpin=*/true);
        std::lock_guard lk(ctx.q_mu);
        for (size_t k = deferred_4b.size(); k > 0; --k) {
            ctx.pending_q.push_front(std::move(deferred_4b[k - 1]));
        }
        ctx.pending_gauge.store(int(ctx.pending_q.size()), std::memory_order_relaxed);
    }
    if (placed.empty()) return placed;
    dp_vote_any_scheduled = true;

    // Keep Active U ParkPending compact in [0 .. A_eff-1] BEFORE launching prefill (e.g. pull resumed slot 15 -> 0!)
    if (lazy_park_enabled) {
        const uint64_t comp_now = mono_now_ns();
        for (int r = 0; r < sched_world; ++r) {
            const auto moves = lazy_parks[size_t(r)].plan_compaction(
                comp_now, pinned_prefill_slot_for(r), /*force_promote=*/false);
            for (const auto& mv : moves) {
                auto& so = begin_frame(g2m::StepFrameKind::MoveSlot).body.slot_op;
                so.target_rank = single_dp ? -1 : r;
                so.slot_a = mv.src;
                so.slot_b = mv.dst;
                so.swap_hist = 1;
                so.release_a = mv.dst_was_free ? 1 : 0;
                so.dst_reserve_tokens = 0;
                submit_frame();
                std::swap(slots[r][mv.src], slots[r][mv.dst]);
                std::swap(reserved_mask[r][mv.src], reserved_mask[r][mv.dst]);
                std::swap(slot_generation[r][mv.src], slot_generation[r][mv.dst]);
                war_queue.invalidate_stale_recycles(r, mv.src, slot_generation[r][mv.src]);
                war_queue.invalidate_stale_recycles(r, mv.dst, slot_generation[r][mv.dst]);
                for (auto& pl_ref : placed) {
                    if (pl_ref.r == r) {
                        if (pl_ref.s == mv.src) pl_ref.s = mv.dst;
                        else if (pl_ref.s == mv.dst) pl_ref.s = mv.src;
                    }
                }
                ctx.park_compacts_total.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (single_dp && active_count == 1 && slots[0][0] != nullptr) {
            slots[0][0]->c1_replicated = true;
        }
        sync_park_gauges();
    }
    return placed;
}

}  // namespace g2m
