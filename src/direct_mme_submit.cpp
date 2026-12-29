// Direct Gaudi2 Tier-2 async submission engine: HCL bridge overlap/join/route,
// PDMA-fence63 pipelines, chain/wave execution, and descriptor patch flushing.
#include "direct_mme_internal.hpp"

namespace g2m {

// ---- Tier-2 Async Hardware Direct <-> HCL Primitives ----
template <class DrainFn, class FlushOpenFn>
static uint32_t ensure_chunk_ring_room(DirectRuntime::Impl& s, ScalRingWindow& ring, uint32_t& chunk_start_pi,
                                       uint32_t need_this, DrainFn&& drain_fn, FlushOpenFn&& flush_open_fn,
                                       const char* tag) {
    uint32_t cur_chunk = ring.ensure_room(s.pi - chunk_start_pi, need_this, drain_fn, flush_open_fn);
    auto cross_over = [&]() -> bool {
        const uint32_t live = s.ring_tracker.live_bytes(s.pi);
        return live > 0u &&
               (uint64_t(live) + uint64_t(need_this) + uint64_t(ScalStreamRingTracker::kSafetyMargin) >
                uint64_t(ScalStreamRingTracker::kRingBudget));
    };
    if (cross_over()) {
        s.ring_tracker.observe_hw_counter(s.poll_hw_counter());
        if (cross_over()) {
            if (s.pi != chunk_start_pi) ring.push_chunk(flush_open_fn());
            ring.drain_all(drain_fn);
            s.ensure_ring_room(need_this, tag);
            s.begin();
            chunk_start_pi = s.pi;
            cur_chunk = 0u;
        }
    }
    return cur_chunk;
}

uint64_t DirectRuntime::submit_plan_signal_hcl(DirectPlan& plan, bool also_fence63, bool also_host,
                                               uint32_t comm_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(comm_lane, "DirectRuntime::submit_plan_signal_hcl");
    if (also_fence63 && also_host) throw std::invalid_argument("direct_mme: cannot set both also_fence63 and also_host");
    auto& p = plan.impl();
    if (!p.prepared) plan.prepare();
    if (p.any_dirty) {
        DirectPlan* ptr = &plan;
        flush_patches(std::span<DirectPlan* const>(&ptr, 1));
    }
    std::array<uint32_t, 64> skip_sig;
    const uint32_t eff_host = effective_host_credits(p, skip_sig);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    s.ensure_ring_room(est_plan_cmd_bytes(s, p) + 256u, "submit_plan_signal_hcl_ring");
    s.begin();
    s.lbw(sm2 + s.chain_sob * 4, 0);
    const uint32_t cmon = s.select_hcl_chain_mon(comm_lane, also_fence63, also_host);
    s.arm_only(cmon, s.chain_sob, eff_host);
    emit_plan_stages(s, p, skip_sig);
    s.note_chain_mon_signal(cmon);
    if (also_fence63) s.fence_wait(Impl::kChainFenceId, 1);
    s.submit();
    return s.next_hcl_out_seq(comm_lane);
}

uint64_t DirectRuntime::submit_chain_signal_hcl(std::span<DirectPlan* const> plans, bool also_fence63, bool also_host,
                                                uint32_t comm_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(comm_lane, "DirectRuntime::submit_chain_signal_hcl");
    if (also_fence63 && also_host) throw std::invalid_argument("direct_mme: cannot set both also_fence63 and also_host");
    std::vector<DirectPlan*> active;
    active.reserve(plans.size());
    bool any_dirty = false;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) pl->prepare();
        if (pl->impl().any_dirty) any_dirty = true;
        active.push_back(pl);
    }
    if (active.empty()) throw std::invalid_argument("direct_mme: submit_chain_signal_hcl needs >=1 plan");
    if (any_dirty) flush_patches(active);
    if (active.size() == 1) return submit_plan_signal_hcl(*active[0], also_fence63, also_host, comm_lane);

    constexpr uint32_t kChunkBudget = 20480u;
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    ScalRingWindow ring;
    s.ensure_ring_room(est_plan_cmd_bytes(s, active[0]->impl()) + 256u, "submit_chain_signal_hcl_ring");
    const uint64_t ext_pending = s.ring_tracker.pending_credits();
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    auto drain_fn = [&](uint64_t c) {
        s.wait_fence_with_ext_pending(c, ext_pending, Impl::kDefaultWaitTimeoutUs, "submit_chain_signal_hcl");
    };
    auto flush_open_fn = [&]() -> uint32_t {
        s.lbw(sm2 + s.host_sob * 4, 0x80000001u);
        s.submit();
        const uint32_t nb = s.pi - chunk_start_pi;
        s.begin();
        chunk_start_pi = s.pi;
        return nb;
    };
    for (size_t i = 0; i < active.size(); ++i) {
        auto& p = active[i]->impl();
        const bool is_final = (i + 1 == active.size());
        const uint32_t need_this = est_plan_cmd_bytes(s, p);
        const uint32_t need_next = is_final ? 0u : est_plan_cmd_bytes(s, active[i + 1]->impl());
        const uint32_t cur_chunk = ensure_chunk_ring_room(s, ring, chunk_start_pi, need_this, drain_fn, flush_open_fn,
                                                          "submit_chain_signal_hcl_ring");
        const bool is_chunk_end = !is_final && (cur_chunk + need_this + need_next > kChunkBudget);

        std::array<uint32_t, 64> skip_sig;
        const uint32_t eff_host = effective_host_credits(p, skip_sig);
        s.lbw(sm2 + s.chain_sob * 4, 0);
        uint32_t cmon = is_chunk_end ? s.chain_mon_both : s.chain_mon_fence;
        bool emit_f63 = true;
        if (is_final) {
            cmon = s.select_hcl_chain_mon(comm_lane, also_fence63, also_host);
            emit_f63 = also_fence63;
        }
        s.arm_only(cmon, s.chain_sob, eff_host);
        emit_plan_stages(s, p, skip_sig);
        s.note_chain_mon_signal(cmon);
        if (emit_f63) s.fence_wait(Impl::kChainFenceId, 1);

        if (is_final || is_chunk_end) {
            s.submit();
            if (!is_final) {
                ring.push_chunk(s.pi - chunk_start_pi);
                s.begin();
                chunk_start_pi = s.pi;
                ring.cap_in_flight(1u, drain_fn);
            } else {
                ring.drain_all(drain_fn);
            }
        }
    }
    return s.next_hcl_out_seq(comm_lane);
}

uint64_t DirectRuntime::submit_chained(std::span<DirectPlan* const> plans, uint32_t comm_lane,
                                       bool also_fence63, bool also_host) {
    return submit_chain_signal_hcl(plans, also_fence63, also_host, comm_lane);
}

void DirectRuntime::wait_hcl_lane(uint32_t comm_lane, uint32_t hcl_long_so_idx, uint64_t hcl_target,
                                  bool signal_host) {
    auto& s = *impl_;
    s.require_hcl_lane(comm_lane, "DirectRuntime::wait_hcl_lane");
    if (hcl_target == 0u && !signal_host) return;
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    s.ensure_ring_room(256u, "wait_hcl_lane_ring");
    s.begin();
    if (hcl_target != 0u) {
        s.emit_arm_sm3_long_monitor_lane(comm_lane, hcl_long_so_idx, hcl_target);
        s.fence_wait(g2m::hcl_wait_fence_id_for_lane(comm_lane), 1);
    }
    if (signal_host) {
        s.lbw(sm2 + s.host_sob * 4, 0x80000001u);  // lbw() auto-calls note_host_signal(1u)
    }
    s.submit();
}

void DirectRuntime::submit_plan_after_hcl(uint32_t hcl_long_so_idx, uint64_t hcl_target, DirectPlan& plan,
                                          bool signal_host, uint64_t* out_hcl_seq, bool also_fence63,
                                          std::span<DirectPlan* const> next_flush,
                                          uint32_t wait_lane, uint32_t out_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(wait_lane, "DirectRuntime::submit_plan_after_hcl(wait_lane)");
    if (out_hcl_seq != nullptr) {
        s.require_hcl_lane(out_lane, "DirectRuntime::submit_plan_after_hcl(out_lane)");
        if (also_fence63 && signal_host) {
            throw std::invalid_argument("direct_mme: submit_plan_after_hcl cannot set both also_fence63 and signal_host with out_hcl_seq");
        }
    }
    auto& p = plan.impl();
    if (!p.prepared) plan.prepare();

    // Optional overlapped PDMA_TX patch flush of `plan` + disjoint `next_flush` plans concurrently with HCL.
    // Only taken when caller explicitly passes non-empty `next_flush` (guaranteeing prior command emitted fence63!).
    std::vector<sched_arc_pdma_commands_params_t> nf_xfers;
    if (!next_flush.empty() && s.chain_enabled && s.opt.pdma_patches) {
        size_t nf_total = 0;
        if (p.any_dirty) {
            for (PreparedEcb* ecb : p.dirty_ecbs) nf_total += ecb->shadow.size();
        }
        for (DirectPlan* pl : next_flush) {
            if (!pl || pl == &plan) continue;
            auto& pi = pl->impl();
            if (!pi.prepared) pl->prepare();
            if (!pi.any_dirty) continue;
            for (PreparedEcb* ecb : pi.dirty_ecbs) nf_total += ecb->shadow.size();
        }
        if (nf_total > 0) {
            const size_t aligned_total = (nf_total + 63u) & ~size_t(63u);
            const size_t want_cap = std::max<size_t>(8192u << 10, aligned_total + 4096u);
            if (s.pdma_f63_buf && want_cap > s.pdma_f63_cap) drain_fence63_sync();
            s.ensure_pdma_f63_buf(want_cap);
            if (s.pdma_tx_ring_off + aligned_total + 4096u > s.pdma_f63_cap) {
                drain_fence63_sync();
                s.pdma_tx_ring_off = 0;
            }
            size_t off = s.pdma_tx_ring_off;
            s.pdma_tx_ring_off += aligned_total;
            nf_xfers.reserve(32);
            auto pack_plan = [&](DirectPlan* pl) {
                if (!pl) return;
                auto& pi = pl->impl();
                if (!pi.any_dirty) return;
                std::sort(pi.dirty_ecbs.begin(), pi.dirty_ecbs.end(),
                          [](const PreparedEcb* a, const PreparedEcb* b) { return a->code_dev_addr < b->code_dev_addr; });
                size_t i = 0;
                while (i < pi.dirty_ecbs.size()) {
                    const uint64_t dst0 = pi.dirty_ecbs[i]->code_dev_addr;
                    const size_t src_off0 = off;
                    uint64_t run_bytes = 0;
                    while (i < pi.dirty_ecbs.size() && pi.dirty_ecbs[i]->code_dev_addr == dst0 + run_bytes) {
                        PreparedEcb* ecb = pi.dirty_ecbs[i++];
                        std::memcpy(static_cast<char*>(s.pdma_f63_host) + off, ecb->shadow.data(), ecb->shadow.size());
                        off += ecb->shadow.size();
                        run_bytes += ecb->shadow.size();
                        ecb->dirty = false;
                    }
                    nf_xfers.push_back({uint32_t(run_bytes), s.pdma_f63_dev + src_off0, dst0});
                }
                pi.dirty_ecbs.clear();
                pi.any_dirty = false;
            };
            pack_plan(&plan);
            for (DirectPlan* pl : next_flush) {
                if (pl != &plan) pack_plan(pl);
            }
        }
    } else {
        if (p.any_dirty) {
            DirectPlan* ptr = &plan;
            flush_patches(std::span<DirectPlan* const>(&ptr, 1));
        }
        if (!next_flush.empty()) flush_patches(next_flush);
    }
    const uint32_t nf_sigs = uint32_t((nf_xfers.size() + 1u) / 2u);

    std::array<uint32_t, 64> skip_sig;
    const uint32_t eff_host = effective_host_credits(p, skip_sig);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    s.ensure_ring_room(est_plan_cmd_bytes(s, p) + nf_sigs * 64u + 512u, "submit_plan_after_hcl_ring");
    s.begin();
    if (!nf_xfers.empty()) {
        s.lbw(sm2 + s.chain_sob * 4, 0);
        s.arm_only(s.chain_mon_fence, s.chain_sob, nf_sigs);
        for (size_t i = 0; i < nf_xfers.size(); i += 2) {
            const uint32_t cnt = (i + 2 <= nf_xfers.size()) ? 2u : 1u;
            s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &nf_xfers[i], cnt, s.chain_sob);
        }
    }
    // Wait for HCL collective's SM3 LongSO (and any overlapped next_flush PDMA_TX) before dispatching `plan`.
    if (hcl_target > 0u) {
        s.emit_arm_sm3_long_monitor_lane(wait_lane, hcl_long_so_idx, hcl_target);
    }
    if (!nf_xfers.empty()) s.fence_wait(Impl::kChainFenceId, 1);
    if (hcl_target > 0u) {
        s.fence_wait(g2m::hcl_wait_fence_id_for_lane(wait_lane), 1);
    }

    s.lbw(sm2 + s.chain_sob * 4, 0);
    uint32_t cmon = s.chain_mon_host;
    bool emit_f63_wait = false;
    if (out_hcl_seq != nullptr) {
        cmon = s.select_hcl_chain_mon(out_lane, also_fence63, signal_host);
        emit_f63_wait = also_fence63;
        *out_hcl_seq = s.next_hcl_out_seq(out_lane);
    } else if (signal_host && also_fence63) {
        cmon = s.chain_mon_both;
        emit_f63_wait = true;
    } else if (signal_host) {
        cmon = s.chain_mon_host;
    } else {
        cmon = s.chain_mon_fence;
        emit_f63_wait = true;
    }
    s.arm_only(cmon, s.chain_sob, eff_host);
    emit_plan_stages(s, p, skip_sig);
    s.note_chain_mon_signal(cmon);
    if (emit_f63_wait) s.fence_wait(Impl::kChainFenceId, 1);
    s.submit();
}

void DirectRuntime::submit_overlap_then_join_hcl(DirectPlan& overlap_plan, uint32_t hcl_long_so_idx, uint64_t hcl_target,
                                                 DirectPlan& post_plan, bool signal_host,
                                                 uint64_t* out_hcl_seq, bool also_fence63,
                                                 std::span<DirectPlan* const> next_flush,
                                                 uint32_t wait_lane, uint32_t out_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(wait_lane, "DirectRuntime::submit_overlap_then_join_hcl(wait_lane)");
    if (out_hcl_seq != nullptr) {
        s.require_hcl_lane(out_lane, "DirectRuntime::submit_overlap_then_join_hcl(out_lane)");
        if (also_fence63 && signal_host) {
            throw std::invalid_argument("direct_mme: submit_overlap_then_join_hcl cannot set both also_fence63 and signal_host with out_hcl_seq");
        }
    }
    auto& po = overlap_plan.impl();
    auto& pp = post_plan.impl();
    if (!po.prepared) overlap_plan.prepare();
    if (!pp.prepared) post_plan.prepare();
    if (po.any_dirty) {
        DirectPlan* ptrs[1] = {&overlap_plan};
        if (s.chain_enabled && s.opt.pdma_patches) flush_patches_fence63(std::span<DirectPlan* const>(ptrs, 1));
        else flush_patches(std::span<DirectPlan* const>(ptrs, 1));
    }

    // Optional Phase 9C-2 early PDMA_TX patch flush of post_plan + layer l+1's disjoint DB plans
    // concurrently with overlap_plan & HCL! (Both post_plan and next_flush are fenced before post_plan starts.)
    std::vector<sched_arc_pdma_commands_params_t> nf_xfers;
    if ((pp.any_dirty || !next_flush.empty()) && s.chain_enabled && s.opt.pdma_patches) {
        size_t nf_total = 0;
        if (pp.any_dirty) {
            for (PreparedEcb* ecb : pp.dirty_ecbs) nf_total += ecb->shadow.size();
        }
        for (DirectPlan* pl : next_flush) {
            if (!pl || pl == &post_plan) continue;
            auto& p = pl->impl();
            if (!p.prepared) pl->prepare();
            if (!p.any_dirty) continue;
            for (PreparedEcb* ecb : p.dirty_ecbs) nf_total += ecb->shadow.size();
        }
        if (nf_total > 0) {
            const size_t aligned_total = (nf_total + 63u) & ~size_t(63u);
            const size_t want_cap = std::max<size_t>(8192u << 10, aligned_total + 4096u);
            if (s.pdma_f63_buf && want_cap > s.pdma_f63_cap) drain_fence63_sync();
            s.ensure_pdma_f63_buf(want_cap);
            if (s.pdma_tx_ring_off + aligned_total + 4096u > s.pdma_f63_cap) {
                drain_fence63_sync();
                s.pdma_tx_ring_off = 0;
            }
            size_t off = s.pdma_tx_ring_off;
            s.pdma_tx_ring_off += aligned_total;
            nf_xfers.reserve(32);
            auto pack_plan = [&](DirectPlan* pl) {
                if (!pl) return;
                auto& p = pl->impl();
                if (!p.any_dirty) return;
                std::sort(p.dirty_ecbs.begin(), p.dirty_ecbs.end(),
                          [](const PreparedEcb* a, const PreparedEcb* b) { return a->code_dev_addr < b->code_dev_addr; });
                size_t i = 0;
                while (i < p.dirty_ecbs.size()) {
                    const uint64_t dst0 = p.dirty_ecbs[i]->code_dev_addr;
                    const size_t src_off0 = off;
                    uint64_t run_bytes = 0;
                    while (i < p.dirty_ecbs.size() && p.dirty_ecbs[i]->code_dev_addr == dst0 + run_bytes) {
                        PreparedEcb* ecb = p.dirty_ecbs[i++];
                        std::memcpy(static_cast<char*>(s.pdma_f63_host) + off, ecb->shadow.data(), ecb->shadow.size());
                        off += ecb->shadow.size();
                        run_bytes += ecb->shadow.size();
                        ecb->dirty = false;
                    }
                    nf_xfers.push_back({uint32_t(run_bytes), s.pdma_f63_dev + src_off0, dst0});
                }
                p.dirty_ecbs.clear();
                p.any_dirty = false;
            };
            pack_plan(&post_plan);
            for (DirectPlan* pl : next_flush) {
                if (pl != &post_plan) pack_plan(pl);
            }
        }
    } else {
        if (pp.any_dirty) {
            DirectPlan* ptrs[1] = {&post_plan};
            flush_patches(std::span<DirectPlan* const>(ptrs, 1));
        }
        if (!next_flush.empty()) flush_patches(next_flush);
    }
    const uint32_t nf_sigs = uint32_t((nf_xfers.size() + 1u) / 2u);

    std::array<uint32_t, 64> skip_o, skip_p;
    const uint32_t eff_o = po.host_credits - compute_skip_sig(po, skip_o);
    const uint32_t eff_p = pp.host_credits - compute_skip_sig(pp, skip_p);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;

    s.ensure_ring_room(est_plan_cmd_bytes(s, po) + est_plan_cmd_bytes(s, pp) + nf_sigs * 64u + 512u,
                       "submit_overlap_then_join_hcl_ring");
    s.begin();
    // 1) Launch overlap_plan + optional next_flush PDMA_TX immediately (concurrent with HCL on NIC+EDMA).
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, eff_o + nf_sigs);
    for (size_t i = 0; i < nf_xfers.size(); i += 2) {
        const uint32_t cnt = (i + 2 <= nf_xfers.size()) ? 2u : 1u;
        s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &nf_xfers[i], cnt, s.chain_sob);
    }
    emit_plan_stages(s, po, skip_o);

    // 2) Arm SM3 LongMonitor for HCL completion while overlap_plan + next_flush PDMA are running, then wait for BOTH fences.
    if (hcl_target > 0u) {
        s.emit_arm_sm3_long_monitor_lane(wait_lane, hcl_long_so_idx, hcl_target);
    }
    s.fence_wait(Impl::kChainFenceId, 1);                        // overlap_plan + next_flush PDMA done
    if (hcl_target > 0u) {
        s.fence_wait(g2m::hcl_wait_fence_id_for_lane(wait_lane), 1); // HCL collective done
    }

    // 3) Launch post_plan once both overlap_plan and HCL are complete.
    s.lbw(sm2 + s.chain_sob * 4, 0);
    uint32_t cmon = s.chain_mon_host;
    bool emit_f63_wait = false;
    if (out_hcl_seq != nullptr) {
        cmon = s.select_hcl_chain_mon(out_lane, also_fence63, signal_host);
        emit_f63_wait = also_fence63;
        *out_hcl_seq = s.next_hcl_out_seq(out_lane);
    } else if (signal_host && also_fence63) {
        cmon = s.chain_mon_both;
        emit_f63_wait = true;
    } else if (signal_host) {
        cmon = s.chain_mon_host;
    } else {
        cmon = s.chain_mon_fence;
        emit_f63_wait = true;
    }
    s.arm_only(cmon, s.chain_sob, eff_p);
    emit_plan_stages(s, pp, skip_p);
    s.note_chain_mon_signal(cmon);
    if (emit_f63_wait) s.fence_wait(Impl::kChainFenceId, 1);
    s.submit();
}

void DirectRuntime::submit_overlap_chain_after_hcl(DirectPlan* overlap_plan, uint32_t hcl_long_so_idx,
                                                   uint64_t hcl_target, std::span<DirectPlan* const> post_plans,
                                                   bool signal_host, uint64_t* out_hcl_seq, bool also_fence63,
                                                   uint32_t wait_lane, uint32_t out_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(wait_lane, "DirectRuntime::submit_overlap_chain_after_hcl(wait_lane)");
    if (out_hcl_seq != nullptr) {
        s.require_hcl_lane(out_lane, "DirectRuntime::submit_overlap_chain_after_hcl(out_lane)");
        if (also_fence63 && signal_host) {
            throw std::invalid_argument("direct_mme: submit_overlap_chain_after_hcl cannot set both also_fence63 and signal_host with out_hcl_seq");
        }
    }
    std::vector<DirectPlan*> active;
    active.reserve(post_plans.size());
    bool post_any_dirty = false;
    if (overlap_plan) {
        if (!overlap_plan->impl().prepared) overlap_plan->prepare();
        if (overlap_plan->impl().any_dirty) {
            DirectPlan* ptrs[1] = {overlap_plan};
            if (s.chain_enabled && s.opt.pdma_patches) flush_patches_fence63(std::span<DirectPlan* const>(ptrs, 1));
            else flush_patches(std::span<DirectPlan* const>(ptrs, 1));
        }
    }
    for (DirectPlan* pl : post_plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) pl->prepare();
        if (pl->impl().any_dirty) post_any_dirty = true;
        active.push_back(pl);
    }
    if (active.empty()) throw std::invalid_argument("direct_mme: submit_overlap_chain_after_hcl needs >=1 post plan");

    // Overlap dirty post_plans PDMA_TX patches concurrently with overlap_plan + HCL (zero extra fence63/submission!).
    std::vector<sched_arc_pdma_commands_params_t> nf_xfers;
    if (post_any_dirty && s.chain_enabled && s.opt.pdma_patches) {
        size_t nf_total = 0;
        for (DirectPlan* pl : active) {
            auto& p = pl->impl();
            if (!p.any_dirty) continue;
            for (PreparedEcb* ecb : p.dirty_ecbs) nf_total += ecb->shadow.size();
        }
        if (nf_total > 0) {
            const size_t aligned_total = (nf_total + 63u) & ~size_t(63u);
            const size_t want_cap = std::max<size_t>(8192u << 10, aligned_total + 4096u);
            if (s.pdma_f63_buf && want_cap > s.pdma_f63_cap) drain_fence63_sync();
            s.ensure_pdma_f63_buf(want_cap);
            if (s.pdma_tx_ring_off + aligned_total + 4096u > s.pdma_f63_cap) {
                drain_fence63_sync();
                s.pdma_tx_ring_off = 0;
            }
            size_t off = s.pdma_tx_ring_off;
            s.pdma_tx_ring_off += aligned_total;
            nf_xfers.reserve(32);
            for (DirectPlan* pl : active) {
                auto& p = pl->impl();
                if (!p.any_dirty) continue;
                std::sort(p.dirty_ecbs.begin(), p.dirty_ecbs.end(),
                          [](const PreparedEcb* a, const PreparedEcb* b) { return a->code_dev_addr < b->code_dev_addr; });
                size_t i = 0;
                while (i < p.dirty_ecbs.size()) {
                    const uint64_t dst0 = p.dirty_ecbs[i]->code_dev_addr;
                    const size_t src_off0 = off;
                    uint64_t run_bytes = 0;
                    while (i < p.dirty_ecbs.size() && p.dirty_ecbs[i]->code_dev_addr == dst0 + run_bytes) {
                        PreparedEcb* ecb = p.dirty_ecbs[i++];
                        std::memcpy(static_cast<char*>(s.pdma_f63_host) + off, ecb->shadow.data(), ecb->shadow.size());
                        off += ecb->shadow.size();
                        run_bytes += ecb->shadow.size();
                        ecb->dirty = false;
                    }
                    nf_xfers.push_back({uint32_t(run_bytes), s.pdma_f63_dev + src_off0, dst0});
                }
                p.dirty_ecbs.clear();
                p.any_dirty = false;
            }
        }
    } else if (post_any_dirty) {
        flush_patches(active);
    }
    const uint32_t nf_sigs = uint32_t((nf_xfers.size() + 1u) / 2u);

    constexpr uint32_t kChunkBudget = 20480u;
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    ScalRingWindow ring;

    s.ensure_ring_room((overlap_plan ? est_plan_cmd_bytes(s, overlap_plan->impl()) : 0u) + nf_sigs * 64u + 512u,
                       "submit_overlap_chain_after_hcl_ring");
    const uint64_t ext_pending = s.ring_tracker.pending_credits();
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    auto drain_fn = [&](uint64_t c) {
        s.wait_fence_with_ext_pending(c, ext_pending, Impl::kDefaultWaitTimeoutUs, "submit_overlap_chain_after_hcl");
    };
    auto flush_open_fn = [&]() -> uint32_t {
        s.lbw(sm2 + s.host_sob * 4, 0x80000001u);
        s.submit();
        const uint32_t nb = s.pi - chunk_start_pi;
        s.begin();
        chunk_start_pi = s.pi;
        return nb;
    };
    if (overlap_plan) {
        auto& po = overlap_plan->impl();
        std::array<uint32_t, 64> skip_o;
        const uint32_t eff_o = effective_host_credits(po, skip_o);
        s.lbw(sm2 + s.chain_sob * 4, 0);
        s.arm_only(s.chain_mon_fence, s.chain_sob, eff_o + nf_sigs);
        for (size_t i = 0; i < nf_xfers.size(); i += 2) {
            const uint32_t cnt = (i + 2 <= nf_xfers.size()) ? 2u : 1u;
            s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &nf_xfers[i], cnt, s.chain_sob);
        }
        emit_plan_stages(s, po, skip_o);
        if (hcl_target > 0u) s.emit_arm_sm3_long_monitor_lane(wait_lane, hcl_long_so_idx, hcl_target);
        s.fence_wait(Impl::kChainFenceId, 1);
        if (hcl_target > 0u) s.fence_wait(g2m::hcl_wait_fence_id_for_lane(wait_lane), 1);
    } else if (!nf_xfers.empty()) {
        s.lbw(sm2 + s.chain_sob * 4, 0);
        s.arm_only(s.chain_mon_fence, s.chain_sob, nf_sigs);
        for (size_t i = 0; i < nf_xfers.size(); i += 2) {
            const uint32_t cnt = (i + 2 <= nf_xfers.size()) ? 2u : 1u;
            s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &nf_xfers[i], cnt, s.chain_sob);
        }
        if (hcl_target > 0u) s.emit_arm_sm3_long_monitor_lane(wait_lane, hcl_long_so_idx, hcl_target);
        s.fence_wait(Impl::kChainFenceId, 1);
        if (hcl_target > 0u) s.fence_wait(g2m::hcl_wait_fence_id_for_lane(wait_lane), 1);
    } else if (hcl_target > 0u) {
        s.emit_arm_sm3_long_monitor_lane(wait_lane, hcl_long_so_idx, hcl_target);
        s.fence_wait(g2m::hcl_wait_fence_id_for_lane(wait_lane), 1);
    }

    if ((s.pi - chunk_start_pi) + est_plan_cmd_bytes(s, active[0]->impl()) > kChunkBudget) {
        ring.push_chunk(flush_open_fn());
    }

    for (size_t i = 0; i < active.size(); ++i) {
        auto& p = active[i]->impl();
        const bool is_final = (i + 1 == active.size());
        const uint32_t need_this = est_plan_cmd_bytes(s, p);
        const uint32_t need_next = is_final ? 0u : est_plan_cmd_bytes(s, active[i + 1]->impl());
        const uint32_t cur_chunk = ensure_chunk_ring_room(s, ring, chunk_start_pi, need_this, drain_fn, flush_open_fn,
                                                          "submit_overlap_chain_after_hcl_ring");
        const bool is_chunk_end = !is_final && (cur_chunk + need_this + need_next > kChunkBudget);

        std::array<uint32_t, 64> skip_sig;
        const uint32_t eff_host = effective_host_credits(p, skip_sig);
        s.lbw(sm2 + s.chain_sob * 4, 0);
        uint32_t cmon = is_chunk_end ? s.chain_mon_both : s.chain_mon_fence;
        bool emit_f63_wait = true;
        if (is_final) {
            emit_f63_wait = false;
            if (out_hcl_seq != nullptr) {
                cmon = s.select_hcl_chain_mon(out_lane, also_fence63, signal_host);
                emit_f63_wait = also_fence63;
                *out_hcl_seq = s.next_hcl_out_seq(out_lane);
            } else if (signal_host && also_fence63) {
                cmon = s.chain_mon_both;
                emit_f63_wait = true;
            } else if (signal_host) {
                cmon = s.chain_mon_host;
            } else {
                cmon = s.chain_mon_fence;
                emit_f63_wait = true;
            }
        }
        s.arm_only(cmon, s.chain_sob, eff_host);
        emit_plan_stages(s, p, skip_sig);
        s.note_chain_mon_signal(cmon);
        if (emit_f63_wait) s.fence_wait(Impl::kChainFenceId, 1);

        if (is_final || is_chunk_end) {
            s.submit();
            if (!is_final) {
                ring.push_chunk(s.pi - chunk_start_pi);
                s.begin();
                chunk_start_pi = s.pi;
                ring.cap_in_flight(1u, drain_fn);
            } else {
                ring.drain_all(drain_fn);
            }
        }
    }
}

void DirectRuntime::submit_overlap_then_join_hcl_only(DirectPlan* overlap_plan, uint32_t hcl_long_so_idx,
                                                      uint64_t hcl_target, bool signal_host, uint32_t wait_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(wait_lane, "DirectRuntime::submit_overlap_then_join_hcl_only");
    if (overlap_plan) {
        if (!overlap_plan->impl().prepared) overlap_plan->prepare();
        if (overlap_plan->impl().any_dirty) flush_patches(std::span<DirectPlan* const>(&overlap_plan, 1));
    }
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    s.ensure_ring_room((overlap_plan ? est_plan_cmd_bytes(s, overlap_plan->impl()) : 0u) + 512u,
                       "submit_overlap_then_join_hcl_only_ring");
    s.begin();
    if (overlap_plan) {
        auto& po = overlap_plan->impl();
        std::array<uint32_t, 64> skip_o;
        const uint32_t eff_o = effective_host_credits(po, skip_o);
        s.lbw(sm2 + s.chain_sob * 4, 0);
        s.arm_only(s.chain_mon_fence, s.chain_sob, eff_o);
        emit_plan_stages(s, po, skip_o);
        if (hcl_target > 0u) s.emit_arm_sm3_long_monitor_lane(wait_lane, hcl_long_so_idx, hcl_target);
        s.fence_wait(Impl::kChainFenceId, 1);
        if (hcl_target > 0u) s.fence_wait(g2m::hcl_wait_fence_id_for_lane(wait_lane), 1);
    } else if (hcl_target > 0u) {
        s.emit_arm_sm3_long_monitor_lane(wait_lane, hcl_long_so_idx, hcl_target);
        s.fence_wait(g2m::hcl_wait_fence_id_for_lane(wait_lane), 1);
    }
    if (signal_host) {
        s.lbw(sm2 + s.host_sob * 4, 0x80000001u);  // lbw() auto-calls note_host_signal(1u)!
    }
    s.submit();
}

void DirectRuntime::submit_overlap_then_route_rx_gather(DirectPlan& overlap_plan, uint32_t hcl_long_so_idx,
                                                        uint64_t hcl_target, DirectPlan& route_plan,
                                                        uint64_t rx_src_addr, uint32_t rx_bytes,
                                                        DirectPlan& gather_plan, uint32_t wait_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(wait_lane, "DirectRuntime::submit_overlap_then_route_rx_gather");
    if (rx_bytes > Impl::kPdmaTxOff - 16384u) throw std::invalid_argument("direct_mme: rx_bytes exceeds kPdmaTxOff - 16384");
    auto& po = overlap_plan.impl();
    auto& pr = route_plan.impl();
    auto& pg = gather_plan.impl();
    if (!po.prepared) overlap_plan.prepare();
    if (!pr.prepared) route_plan.prepare();
    if (!pg.prepared) gather_plan.prepare();
    if (po.any_dirty || pr.any_dirty || pg.any_dirty) {
        DirectPlan* ptrs[3] = {&overlap_plan, &route_plan, &gather_plan};
        flush_patches(std::span<DirectPlan* const>(ptrs, 3));
    }
    s.ensure_pdma_dyn_buf(512u << 10);
    std::array<uint32_t, 64> skip_o, skip_r, skip_g;
    const uint32_t eff_o = po.host_credits - compute_skip_sig(po, skip_o);
    const uint32_t eff_r = pr.host_credits - compute_skip_sig(pr, skip_r);
    compute_skip_sig(pg, skip_g);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;

    s.ensure_ring_room(est_plan_cmd_bytes(s, po) + est_plan_cmd_bytes(s, pr) + est_plan_cmd_bytes(s, pg) + 512u,
                       "submit_overlap_then_route_rx_gather_ring");
    s.begin();
    // 1) Launch overlap_plan concurrently with HCL AllGather, then wait for BOTH overlap_plan & HCL.
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, eff_o);
    emit_plan_stages(s, po, skip_o);
    s.emit_arm_sm3_long_monitor_lane(wait_lane, hcl_long_so_idx, hcl_target);
    s.fence_wait(Impl::kChainFenceId, 1);
    s.fence_wait(g2m::hcl_wait_fence_id_for_lane(wait_lane), 1);

    // 2) Run route_plan (gate || bf16_to_h8 -> route_gate -> moe_route_pack) and wait on fence63.
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, eff_r);
    emit_plan_stages(s, pr, skip_r);
    s.fence_wait(Impl::kChainFenceId, 1);

    // 3) Launch PDMA_RX (hbm_cnt -> host, signals host_sob) AND gather_plan (signals gather_sob, NO fence wait)!
    s.emit_pdma_1(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, rx_src_addr, s.pdma_dyn_dev, rx_bytes, s.host_sob);
    s.lbw(sm2 + s.gather_sob * 4, 0);
    emit_plan_stages(s, pg, skip_g);
    s.submit();
}

void DirectRuntime::submit_overlap_then_route_rx(DirectPlan& overlap_plan, uint32_t hcl_long_so_idx,
                                                 uint64_t hcl_target, DirectPlan& route_plan,
                                                 uint64_t rx_src_addr, uint32_t rx_bytes, uint32_t wait_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(wait_lane, "DirectRuntime::submit_overlap_then_route_rx");
    if (rx_bytes > Impl::kPdmaTxOff - 16384u) throw std::invalid_argument("direct_mme: rx_bytes exceeds kPdmaTxOff - 16384");
    auto& po = overlap_plan.impl();
    auto& pr = route_plan.impl();
    if (!po.prepared) overlap_plan.prepare();
    if (!pr.prepared) route_plan.prepare();
    if (po.any_dirty || pr.any_dirty) {
        DirectPlan* ptrs[2] = {&overlap_plan, &route_plan};
        flush_patches(std::span<DirectPlan* const>(ptrs, 2));
    }
    s.ensure_pdma_dyn_buf(512u << 10);
    std::array<uint32_t, 64> skip_o, skip_r;
    const uint32_t eff_o = po.host_credits - compute_skip_sig(po, skip_o);
    const uint32_t eff_r = pr.host_credits - compute_skip_sig(pr, skip_r);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;

    s.ensure_ring_room(est_plan_cmd_bytes(s, po) + est_plan_cmd_bytes(s, pr) + 512u,
                       "submit_overlap_then_route_rx_ring");
    s.begin();
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, eff_o);
    emit_plan_stages(s, po, skip_o);
    s.emit_arm_sm3_long_monitor_lane(wait_lane, hcl_long_so_idx, hcl_target);
    s.fence_wait(Impl::kChainFenceId, 1);
    s.fence_wait(g2m::hcl_wait_fence_id_for_lane(wait_lane), 1);

    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, eff_r);
    emit_plan_stages(s, pr, skip_r);
    s.fence_wait(Impl::kChainFenceId, 1);

    s.emit_pdma_1(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, rx_src_addr, s.pdma_dyn_dev, rx_bytes, s.host_sob);
    s.submit();
}

void DirectRuntime::submit_wait_hcl_then_route_rx_gather_sh(uint32_t hcl_long_so_idx, uint64_t hcl_target,
                                                            DirectPlan& route_plan, uint64_t rx_src_addr,
                                                            uint32_t rx_bytes, DirectPlan& gather_plan,
                                                            DirectPlan& sh_gather_plan, uint32_t wait_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(wait_lane, "DirectRuntime::submit_wait_hcl_then_route_rx_gather_sh");
    if (rx_bytes > Impl::kPdmaTxOff - 16384u) throw std::invalid_argument("direct_mme: rx_bytes exceeds kPdmaTxOff - 16384");
    auto& pr = route_plan.impl();
    auto& pg = gather_plan.impl();
    auto& psh = sh_gather_plan.impl();
    if (!pr.prepared) route_plan.prepare();
    if (!pg.prepared) gather_plan.prepare();
    if (!psh.prepared) sh_gather_plan.prepare();
    if (pr.any_dirty || pg.any_dirty || psh.any_dirty) {
        DirectPlan* ptrs[3] = {&route_plan, &gather_plan, &sh_gather_plan};
        flush_patches(std::span<DirectPlan* const>(ptrs, 3));
    }
    s.ensure_pdma_dyn_buf(512u << 10);
    std::array<uint32_t, 64> skip_r, skip_g, skip_sh;
    const uint32_t eff_r = pr.host_credits - compute_skip_sig(pr, skip_r);
    compute_skip_sig(pg, skip_g);
    compute_skip_sig(psh, skip_sh);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;

    s.ensure_ring_room(est_plan_cmd_bytes(s, pr) + est_plan_cmd_bytes(s, pg) + est_plan_cmd_bytes(s, psh) + 512u,
                       "submit_wait_hcl_then_route_rx_gather_sh_ring");
    s.begin();
    // 1) Wait ONLY for HCL AllGather (zero shared_up stall before route_plan!).
    s.emit_arm_sm3_long_monitor_lane(wait_lane, hcl_long_so_idx, hcl_target);
    s.fence_wait(g2m::hcl_wait_fence_id_for_lane(wait_lane), 1);

    // 2) Run route_plan (gate || bf16_to_h8 -> route_gate -> moe_route_pack) and wait on fence63.
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, eff_r);
    emit_plan_stages(s, pr, skip_r);
    s.fence_wait(Impl::kChainFenceId, 1);

    // 3) Concurrently launch PDMA_RX (signals host_sob) || gather_plan (TPC -> gather_sob) || sh_gather_plan (MME -> gather_sob)!
    s.emit_pdma_1(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, rx_src_addr, s.pdma_dyn_dev, rx_bytes, s.host_sob);
    s.lbw(sm2 + s.gather_sob * 4, 0);
    emit_plan_stages(s, psh, skip_sh);
    emit_plan_stages(s, pg, skip_g);
    s.submit();
}

void DirectRuntime::submit_overlap_then_route_rx_gather_sh(DirectPlan& overlap_plan, uint32_t hcl_long_so_idx,
                                                           uint64_t hcl_target, DirectPlan& route_plan,
                                                           uint64_t rx_src_addr, uint32_t rx_bytes,
                                                           DirectPlan& gather_plan, DirectPlan& sh_gather_plan,
                                                           uint32_t wait_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(wait_lane, "DirectRuntime::submit_overlap_then_route_rx_gather_sh");
    if (rx_bytes > Impl::kPdmaTxOff - 16384u) throw std::invalid_argument("direct_mme: rx_bytes exceeds kPdmaTxOff - 16384");
    auto& po = overlap_plan.impl();
    auto& pr = route_plan.impl();
    auto& pg = gather_plan.impl();
    auto& psh = sh_gather_plan.impl();
    if (!po.prepared) overlap_plan.prepare();
    if (!pr.prepared) route_plan.prepare();
    if (!pg.prepared) gather_plan.prepare();
    if (!psh.prepared) sh_gather_plan.prepare();
    if (po.any_dirty || pr.any_dirty || pg.any_dirty || psh.any_dirty) {
        DirectPlan* ptrs[4] = {&overlap_plan, &route_plan, &gather_plan, &sh_gather_plan};
        flush_patches(std::span<DirectPlan* const>(ptrs, 4));
    }
    s.ensure_pdma_dyn_buf(512u << 10);
    std::array<uint32_t, 64> skip_o, skip_r, skip_g, skip_sh;
    const uint32_t eff_o = po.host_credits - compute_skip_sig(po, skip_o);
    const uint32_t eff_r = pr.host_credits - compute_skip_sig(pr, skip_r);
    compute_skip_sig(pg, skip_g);
    compute_skip_sig(psh, skip_sh);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;

    s.ensure_ring_room(est_plan_cmd_bytes(s, po) + est_plan_cmd_bytes(s, pr) + est_plan_cmd_bytes(s, pg) +
                           est_plan_cmd_bytes(s, psh) + 512u,
                       "submit_overlap_then_route_rx_gather_sh_ring");
    s.begin();
    // 1) Launch overlap_plan (e.g. hc_ffn) concurrently with HCL AllGather, then wait for BOTH.
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, eff_o);
    emit_plan_stages(s, po, skip_o);
    s.emit_arm_sm3_long_monitor_lane(wait_lane, hcl_long_so_idx, hcl_target);
    s.fence_wait(Impl::kChainFenceId, 1);
    s.fence_wait(g2m::hcl_wait_fence_id_for_lane(wait_lane), 1);

    // 2) Run route_plan (gate || bf16_to_h8 -> route_gate -> moe_route_pack) and wait on fence63.
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, eff_r);
    emit_plan_stages(s, pr, skip_r);
    s.fence_wait(Impl::kChainFenceId, 1);

    // 3) Launch PDMA_RX (host_sob) || gather_plan (TPC first -> gather_sob) || sh_gather_plan (MME sh13 -> TPC swiglu -> MME sh2 -> gather_sob).
    // Emitting pg before psh lets moe_gather start immediately on TPC at t=0 concurrently with mme_sh13 on MME!
    s.emit_pdma_1(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, rx_src_addr, s.pdma_dyn_dev, rx_bytes, s.host_sob);
    s.lbw(sm2 + s.gather_sob * 4, 0);
    emit_plan_stages(s, pg, skip_g);
    emit_plan_stages(s, psh, skip_sh);
    s.submit();
}

void DirectRuntime::submit_chain_route_rx_gather_sh(std::span<DirectPlan* const> pre_and_route,
                                                    uint64_t rx_src_addr, uint32_t rx_bytes,
                                                    DirectPlan& gather_plan, DirectPlan& sh_gather_plan) {
    auto& s = *impl_;
    if (!s.hcl_bridge_enabled) throw std::runtime_error("direct_mme: HCL bridge not enabled (use scal-g2m.json)");
    if (rx_bytes > Impl::kPdmaTxOff - 16384u) throw std::invalid_argument("direct_mme: rx_bytes exceeds kPdmaTxOff - 16384");
    std::vector<DirectPlan*> dirty_ptrs;
    dirty_ptrs.reserve(pre_and_route.size() + 2);
    for (DirectPlan* p : pre_and_route) {
        if (!p) continue;
        if (!p->impl().prepared) p->prepare();
        if (p->impl().any_dirty) dirty_ptrs.push_back(p);
    }
    auto& pg = gather_plan.impl();
    auto& psh = sh_gather_plan.impl();
    if (!pg.prepared) gather_plan.prepare();
    if (!psh.prepared) sh_gather_plan.prepare();
    if (pg.any_dirty) dirty_ptrs.push_back(&gather_plan);
    if (psh.any_dirty) dirty_ptrs.push_back(&sh_gather_plan);
    if (!dirty_ptrs.empty()) flush_patches(dirty_ptrs);

    s.ensure_pdma_dyn_buf(512u << 10);
    std::array<uint32_t, 64> skip_g, skip_sh;
    compute_skip_sig(pg, skip_g);
    compute_skip_sig(psh, skip_sh);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;

    uint32_t est_tot = est_plan_cmd_bytes(s, pg) + est_plan_cmd_bytes(s, psh) + 512u;
    for (DirectPlan* p : pre_and_route)
        if (p) est_tot += est_plan_cmd_bytes(s, p->impl());
    s.ensure_ring_room(est_tot, "submit_chain_route_rx_gather_sh_ring");
    s.begin();
    for (DirectPlan* p : pre_and_route) {
        if (!p) continue;
        auto& pi = p->impl();
        std::array<uint32_t, 64> skip_p;
        const uint32_t eff_p = effective_host_credits(pi, skip_p);
        s.lbw(sm2 + s.chain_sob * 4, 0);
        s.arm_only(s.chain_mon_fence, s.chain_sob, eff_p);
        emit_plan_stages(s, pi, skip_p);
        s.fence_wait(Impl::kChainFenceId, 1);
    }

    s.emit_pdma_1(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, rx_src_addr, s.pdma_dyn_dev, rx_bytes, s.host_sob);
    s.lbw(sm2 + s.gather_sob * 4, 0);
    emit_plan_stages(s, psh, skip_sh);
    emit_plan_stages(s, pg, skip_g);
    s.submit();
}

uint64_t DirectRuntime::submit_dyn_upload_join_gather_signal_hcl(DirectDynMmeSet* dyn_set, uint32_t gather_credits,
                                                                 DirectPlan& exec_plan, bool also_fence63,
                                                                 bool also_host, uint32_t comm_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(comm_lane, "DirectRuntime::submit_dyn_upload_join_gather_signal_hcl");
    if (also_fence63 && also_host) throw std::invalid_argument("direct_mme: cannot set both also_fence63 and also_host");
    auto& pe = exec_plan.impl();
    if (!pe.prepared) exec_plan.prepare();
    if (pe.any_dirty) {
        DirectPlan* ptr = &exec_plan;
        if (s.chain_enabled && s.opt.pdma_patches) flush_patches_fence63(std::span<DirectPlan* const>(&ptr, 1));
        else flush_patches(std::span<DirectPlan* const>(&ptr, 1));
    }
    std::array<uint32_t, 64> skip_e;
    const uint32_t eff_e = effective_host_credits(pe, skip_e);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;

    const bool has_tx = (dyn_set != nullptr && dyn_set->impl().code_used > 0);
    s.ensure_ring_room(est_plan_cmd_bytes(s, pe) + 512u, "submit_dyn_upload_join_gather_signal_hcl_ring");
    s.begin();
    // 1) Join PDMA_TX (overlapping gather_plan!) AND gather_plan (gather_sob >= gather_credits) on chain_sob -> fence63!
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, has_tx ? 2u : 1u);
    if (has_tx) {
        const auto& d = dyn_set->impl();
        s.emit_pdma_1(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV,
                      s.pdma_dyn_dev + Impl::kPdmaTxOff, d.code_dev, uint32_t(d.code_used), s.chain_sob);
    }
    s.arm_only(s.chain_mon_gather, s.gather_sob, gather_credits);
    s.fence_wait(Impl::kChainFenceId, 1);

    // 2) Immediately dispatch exec_plan (DynMME or overflow fallback) and signal HCL SM3 LongSO[comm_lane] (+ optional fence63/host)!
    s.lbw(sm2 + s.chain_sob * 4, 0);
    const uint32_t cmon = s.select_hcl_chain_mon(comm_lane, also_fence63, also_host);
    s.arm_only(cmon, s.chain_sob, eff_e);
    emit_plan_stages(s, pe, skip_e);
    s.note_chain_mon_signal(cmon);
    if (also_fence63) s.fence_wait(Impl::kChainFenceId, 1);
    s.submit();
    return s.next_hcl_out_seq(comm_lane);
}

uint64_t DirectRuntime::submit_join_gather_chain_signal_hcl(uint32_t gather_credits,
                                                            std::span<DirectPlan* const> plans,
                                                            bool also_fence63, bool also_host,
                                                            uint32_t comm_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(comm_lane, "DirectRuntime::submit_join_gather_chain_signal_hcl");
    if (also_fence63 && also_host) throw std::invalid_argument("direct_mme: cannot set both also_fence63 and also_host");
    std::vector<DirectPlan*> active;
    active.reserve(plans.size());
    bool any_dirty = false;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) pl->prepare();
        if (pl->impl().any_dirty) any_dirty = true;
        active.push_back(pl);
    }
    if (active.empty()) throw std::invalid_argument("direct_mme: submit_join_gather_chain_signal_hcl needs >=1 plan");
    if (any_dirty) flush_patches(active);

    constexpr uint32_t kChunkBudget = 20480u;
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    ScalRingWindow ring;

    s.ensure_ring_room(est_plan_cmd_bytes(s, active[0]->impl()) + 512u, "submit_join_gather_chain_signal_hcl_ring");
    const uint64_t ext_pending = s.ring_tracker.pending_credits();
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    auto drain_fn = [&](uint64_t c) {
        s.wait_fence_with_ext_pending(c, ext_pending, Impl::kDefaultWaitTimeoutUs, "submit_join_gather_chain_signal_hcl");
    };
    auto flush_open_fn = [&]() -> uint32_t {
        s.lbw(sm2 + s.host_sob * 4, 0x80000001u);
        s.submit();
        const uint32_t nb = s.pi - chunk_start_pi;
        s.begin();
        chunk_start_pi = s.pi;
        return nb;
    };
    // 1) Join async gather_plan (gather_sob >= gather_credits) on chain_sob -> fence63.
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, 1u);
    s.arm_only(s.chain_mon_gather, s.gather_sob, gather_credits);
    s.fence_wait(Impl::kChainFenceId, 1);

    // 2) Chain all plans on-device via fence63, pipelining 1 SCAL ring chunk ahead with strict 64 KiB wrap protection.
    for (size_t i = 0; i < active.size(); ++i) {
        auto& p = active[i]->impl();
        const bool is_final = (i + 1 == active.size());
        const uint32_t need_this = est_plan_cmd_bytes(s, p);
        const uint32_t need_next = is_final ? 0u : est_plan_cmd_bytes(s, active[i + 1]->impl());
        const uint32_t cur_chunk = ensure_chunk_ring_room(s, ring, chunk_start_pi, need_this, drain_fn, flush_open_fn,
                                                          "submit_join_gather_chain_signal_hcl_ring");
        const bool is_chunk_end = !is_final && (cur_chunk + need_this + need_next > kChunkBudget);

        std::array<uint32_t, 64> skip_sig;
        const uint32_t eff_host = effective_host_credits(p, skip_sig);
        s.lbw(sm2 + s.chain_sob * 4, 0);
        uint32_t cmon = is_chunk_end ? s.chain_mon_both : s.chain_mon_fence;
        bool emit_f63 = true;
        if (is_final) {
            cmon = s.select_hcl_chain_mon(comm_lane, also_fence63, also_host);
            emit_f63 = also_fence63;
        }
        s.arm_only(cmon, s.chain_sob, eff_host);
        emit_plan_stages(s, p, skip_sig);
        s.note_chain_mon_signal(cmon);
        if (emit_f63) s.fence_wait(Impl::kChainFenceId, 1);

        if (is_final || is_chunk_end) {
            s.submit();
            if (!is_final) {
                ring.push_chunk(s.pi - chunk_start_pi);
                s.begin();
                chunk_start_pi = s.pi;
                ring.cap_in_flight(1u, drain_fn);
            } else {
                ring.drain_all(drain_fn);
            }
        }
    }
    return s.next_hcl_out_seq(comm_lane);
}

void DirectRuntime::submit_join_gather_chain_sync(uint32_t gather_credits, std::span<DirectPlan* const> plans) {
    auto& s = *impl_;
    if (!s.chain_enabled) throw std::runtime_error("direct_mme: submit_join_gather_chain_sync needs chaining");
    std::vector<DirectPlan*> active;
    active.reserve(plans.size());
    bool any_dirty = false;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) pl->prepare();
        if (pl->impl().any_dirty) any_dirty = true;
        active.push_back(pl);
    }
    if (active.empty()) return;
    if (any_dirty) flush_patches(active);

    constexpr uint32_t kChunkBudget = 20480u;
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    ScalRingWindow ring;
    s.ensure_ring_room(est_plan_cmd_bytes(s, active[0]->impl()) + 512u, "submit_join_gather_chain_sync_ring");
    const uint64_t ext_pending = s.ring_tracker.pending_credits();
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    auto drain_fn = [&](uint64_t c) {
        s.wait_fence_with_ext_pending(c, ext_pending, Impl::kDefaultWaitTimeoutUs, "submit_join_gather_chain_sync");
    };
    auto flush_open_fn = [&]() -> uint32_t {
        s.lbw(sm2 + s.host_sob * 4, 0x80000001u);
        s.submit();
        const uint32_t nb = s.pi - chunk_start_pi;
        s.begin();
        chunk_start_pi = s.pi;
        return nb;
    };
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, 1u);
    s.arm_only(s.chain_mon_gather, s.gather_sob, gather_credits);
    s.fence_wait(Impl::kChainFenceId, 1);

    for (size_t i = 0; i < active.size(); ++i) {
        auto& p = active[i]->impl();
        const bool is_final = (i + 1 == active.size());
        const uint32_t need_this = est_plan_cmd_bytes(s, p);
        const uint32_t need_next = is_final ? 0u : est_plan_cmd_bytes(s, active[i + 1]->impl());
        const uint32_t cur_chunk = ensure_chunk_ring_room(s, ring, chunk_start_pi, need_this, drain_fn, flush_open_fn,
                                                          "submit_join_gather_chain_sync_ring");
        const bool is_chunk_end = !is_final && (cur_chunk + need_this + need_next > kChunkBudget);

        std::array<uint32_t, 64> skip_sig;
        const uint32_t eff_host = effective_host_credits(p, skip_sig);
        s.lbw(sm2 + s.chain_sob * 4, 0);
        const uint32_t cmon = is_final ? s.chain_mon_host : (is_chunk_end ? s.chain_mon_both : s.chain_mon_fence);
        s.arm_only(cmon, s.chain_sob, eff_host);
        emit_plan_stages(s, p, skip_sig);
        if (is_final || is_chunk_end) s.note_host_signal(1u);
        if (!is_final) s.fence_wait(Impl::kChainFenceId, 1);

        if (is_final || is_chunk_end) {
            s.submit();
            ring.push_chunk(s.pi - chunk_start_pi);
            if (!is_final) {
                s.begin();
                chunk_start_pi = s.pi;
                ring.cap_in_flight(1u, drain_fn);
            }
        }
    }
    ring.drain_all(drain_fn);
}

uint64_t DirectRuntime::submit_dyn_upload_join_gather_chain_signal_hcl(DirectDynMmeSet* dyn_set,
                                                                       const void* meta_src, uint64_t meta_dst,
                                                                       uint32_t meta_bytes, uint32_t gather_credits,
                                                                       std::span<DirectPlan* const> plans,
                                                                       bool also_fence63, bool also_host,
                                                                       uint32_t comm_lane) {
    auto& s = *impl_;
    s.require_hcl_lane(comm_lane, "DirectRuntime::submit_dyn_upload_join_gather_chain_signal_hcl");
    if (also_fence63 && also_host) throw std::invalid_argument("direct_mme: cannot set both also_fence63 and also_host");
    if (meta_bytes > 16384u) throw std::invalid_argument("direct_mme: meta_bytes exceeds 16384");
    std::vector<DirectPlan*> active;
    active.reserve(plans.size());
    bool any_dirty = false;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) pl->prepare();
        if (pl->impl().any_dirty) any_dirty = true;
        active.push_back(pl);
    }
    if (active.empty()) throw std::invalid_argument("direct_mme: submit_dyn_upload_join_gather_chain_signal_hcl needs >=1 plan");
    if (any_dirty) {
        if (s.chain_enabled && s.opt.pdma_patches) flush_patches_fence63(active);
        else flush_patches(active);
    }

    constexpr size_t kMetaHostOff = Impl::kPdmaTxOff - 16384u;
    sched_arc_pdma_commands_params_t xfers[2];
    uint32_t n_xfers = 0;
    if (dyn_set != nullptr && dyn_set->impl().code_used > 0) {
        const auto& d = dyn_set->impl();
        xfers[n_xfers++] = {uint32_t(d.code_used), s.pdma_dyn_dev + Impl::kPdmaTxOff, d.code_dev};
    }
    if (meta_src != nullptr && meta_bytes > 0) {
        std::memcpy(static_cast<char*>(s.pdma_dyn_host) + kMetaHostOff, meta_src, meta_bytes);
        xfers[n_xfers++] = {meta_bytes, s.pdma_dyn_dev + kMetaHostOff, meta_dst};
    }

    constexpr uint32_t kChunkBudget = 46080u;
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    ScalRingWindow ring;

    s.ensure_ring_room(est_plan_cmd_bytes(s, active[0]->impl()) + 512u,
                       "submit_dyn_upload_join_gather_chain_signal_hcl_ring");
    const uint64_t ext_pending = s.ring_tracker.pending_credits();
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    auto drain_fn = [&](uint64_t c) {
        s.wait_fence_with_ext_pending(c, ext_pending, Impl::kDefaultWaitTimeoutUs,
                                      "submit_dyn_upload_join_gather_chain_signal_hcl");
    };
    auto flush_open_fn = [&]() -> uint32_t {
        s.lbw(sm2 + s.host_sob * 4, 0x80000001u);
        s.submit();
        const uint32_t nb = s.pi - chunk_start_pi;
        s.begin();
        chunk_start_pi = s.pi;
        return nb;
    };
    // 1) Overlap PDMA_TX (dyn MME ECBs + active expert meta list) with async gather (+ optional shared_up_g) -> fence63!
    const uint32_t init_wait = (n_xfers > 0 ? 1u : 0u) + (gather_credits > 0u ? 1u : 0u);
    if (init_wait > 0u) {
        s.lbw(sm2 + s.chain_sob * 4, 0);
        s.arm_only(s.chain_mon_fence, s.chain_sob, init_wait);
        if (n_xfers > 0) {
            s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, xfers, n_xfers, s.chain_sob);
        }
        if (gather_credits > 0u) {
            s.arm_only(s.chain_mon_gather, s.gather_sob, gather_credits);
        }
        s.fence_wait(Impl::kChainFenceId, 1);
    }

    // 2) Chain all active plans on-device via fence63 (warm <=45 KiB fits in 1 zero-sync chunk; cold/multi-chunk
    //    enforces strict 64 KiB SCAL ring window via ScalRingWindow + ScalStreamRingTracker!).
    for (size_t i = 0; i < active.size(); ++i) {
        auto& p = active[i]->impl();
        const bool is_final = (i + 1 == active.size());
        const uint32_t need_this = est_plan_cmd_bytes(s, p);
        const uint32_t need_next = is_final ? 0u : est_plan_cmd_bytes(s, active[i + 1]->impl());
        const uint32_t cur_chunk = ensure_chunk_ring_room(s, ring, chunk_start_pi, need_this, drain_fn, flush_open_fn,
                                                          "submit_dyn_upload_join_gather_chain_signal_hcl_ring");
        const bool is_chunk_end = !is_final && (cur_chunk + need_this + need_next > kChunkBudget);

        std::array<uint32_t, 64> skip_sig;
        const uint32_t eff_host = effective_host_credits(p, skip_sig);
        s.lbw(sm2 + s.chain_sob * 4, 0);
        uint32_t cmon = is_chunk_end ? s.chain_mon_both : s.chain_mon_fence;
        bool emit_f63 = true;
        if (is_final) {
            cmon = s.select_hcl_chain_mon(comm_lane, also_fence63, also_host);
            emit_f63 = also_fence63;
        }
        s.arm_only(cmon, s.chain_sob, eff_host);
        emit_plan_stages(s, p, skip_sig);
        s.note_chain_mon_signal(cmon);
        if (emit_f63) s.fence_wait(Impl::kChainFenceId, 1);

        if (is_final || is_chunk_end) {
            s.submit();
            if (!is_final) {
                ring.push_chunk(s.pi - chunk_start_pi);
                s.begin();
                chunk_start_pi = s.pi;
                ring.cap_in_flight(1u, drain_fn);
            } else {
                ring.drain_all(drain_fn);
            }
        }
    }
    return s.next_hcl_out_seq(comm_lane);
}

void DirectRuntime::submit_dyn_upload_join_gather_chain_sync(DirectDynMmeSet* dyn_set,
                                                             const void* meta_src, uint64_t meta_dst,
                                                             uint32_t meta_bytes, uint32_t gather_credits,
                                                             std::span<DirectPlan* const> plans) {
    auto& s = *impl_;
    if (!s.chain_enabled) throw std::runtime_error("direct_mme: submit_dyn_upload_join_gather_chain_sync needs chaining");
    if (meta_bytes > 16384u) throw std::invalid_argument("direct_mme: meta_bytes exceeds 16384");
    std::vector<DirectPlan*> active;
    active.reserve(plans.size());
    bool any_dirty = false;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) pl->prepare();
        if (pl->impl().any_dirty) any_dirty = true;
        active.push_back(pl);
    }
    if (active.empty()) return;
    if (any_dirty) {
        if (s.chain_enabled && s.opt.pdma_patches) flush_patches_fence63(active);
        else flush_patches(active);
    }

    constexpr size_t kMetaHostOff = Impl::kPdmaTxOff - 16384u;
    sched_arc_pdma_commands_params_t xfers[2];
    uint32_t n_xfers = 0;
    if (dyn_set != nullptr && dyn_set->impl().code_used > 0) {
        const auto& d = dyn_set->impl();
        xfers[n_xfers++] = {uint32_t(d.code_used), s.pdma_dyn_dev + Impl::kPdmaTxOff, d.code_dev};
    }
    if (meta_src != nullptr && meta_bytes > 0) {
        std::memcpy(static_cast<char*>(s.pdma_dyn_host) + kMetaHostOff, meta_src, meta_bytes);
        xfers[n_xfers++] = {meta_bytes, s.pdma_dyn_dev + kMetaHostOff, meta_dst};
    }

    constexpr uint32_t kChunkBudget = 46080u;
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    ScalRingWindow ring;
    s.ensure_ring_room(est_plan_cmd_bytes(s, active[0]->impl()) + 512u,
                       "submit_dyn_upload_join_gather_chain_sync_ring");
    const uint64_t ext_pending = s.ring_tracker.pending_credits();
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    auto drain_fn = [&](uint64_t c) {
        s.wait_fence_with_ext_pending(c, ext_pending, Impl::kDefaultWaitTimeoutUs,
                                      "submit_dyn_upload_join_gather_chain_sync");
    };
    auto flush_open_fn = [&]() -> uint32_t {
        s.lbw(sm2 + s.host_sob * 4, 0x80000001u);
        s.submit();
        const uint32_t nb = s.pi - chunk_start_pi;
        s.begin();
        chunk_start_pi = s.pi;
        return nb;
    };
    const uint32_t init_wait = (n_xfers > 0 ? 1u : 0u) + (gather_credits > 0u ? 1u : 0u);
    if (init_wait > 0u) {
        s.lbw(sm2 + s.chain_sob * 4, 0);
        s.arm_only(s.chain_mon_fence, s.chain_sob, init_wait);
        if (n_xfers > 0) {
            s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, xfers, n_xfers, s.chain_sob);
        }
        if (gather_credits > 0u) {
            s.arm_only(s.chain_mon_gather, s.gather_sob, gather_credits);
        }
        s.fence_wait(Impl::kChainFenceId, 1);
    }

    for (size_t i = 0; i < active.size(); ++i) {
        auto& p = active[i]->impl();
        const bool is_final = (i + 1 == active.size());
        const uint32_t need_this = est_plan_cmd_bytes(s, p);
        const uint32_t need_next = is_final ? 0u : est_plan_cmd_bytes(s, active[i + 1]->impl());
        const uint32_t cur_chunk = ensure_chunk_ring_room(s, ring, chunk_start_pi, need_this, drain_fn, flush_open_fn,
                                                          "submit_dyn_upload_join_gather_chain_sync_ring");
        const bool is_chunk_end = !is_final && (cur_chunk + need_this + need_next > kChunkBudget);

        std::array<uint32_t, 64> skip_sig;
        const uint32_t eff_host = effective_host_credits(p, skip_sig);
        s.lbw(sm2 + s.chain_sob * 4, 0);
        const uint32_t cmon = is_final ? s.chain_mon_host : (is_chunk_end ? s.chain_mon_both : s.chain_mon_fence);
        s.arm_only(cmon, s.chain_sob, eff_host);
        emit_plan_stages(s, p, skip_sig);
        if (is_final || is_chunk_end) s.note_host_signal(1u);
        if (!is_final) s.fence_wait(Impl::kChainFenceId, 1);

        if (is_final || is_chunk_end) {
            s.submit();
            ring.push_chunk(s.pi - chunk_start_pi);
            if (!is_final) {
                s.begin();
                chunk_start_pi = s.pi;
                ring.cap_in_flight(1u, drain_fn);
            }
        }
    }
    ring.drain_all(drain_fn);
}

void DirectRuntime::wait_host_credits(uint64_t credits, uint64_t timeout_us) {
    if (credits > 0) {
        impl_->wait_fence(credits, timeout_us, "wait_host_credits");
        if (!impl_->inflight_chains.empty()) {
            impl_->release_inflight_chains_for_credits(credits);
        }
    }
}

void DirectRuntime::submit_pdma_h2d_scatter_fence63(std::span<const PdmaH2D> xfers) {
    if (xfers.empty()) return;
    auto& s = *impl_;
    if (!s.chain_enabled) {
        pdma_h2d_scatter_sync(xfers);
        return;
    }
    size_t total = 0;
    for (const auto& x : xfers) total += (size_t(x.bytes) + 7) & ~size_t(7);
    const size_t aligned_total = (total + 63u) & ~size_t(63u);
    if (s.pdma_f63_buf && aligned_total + 4096u > s.pdma_f63_cap) {
        drain_fence63_sync();
    }
    s.ensure_pdma_f63_buf(std::max<size_t>(1024u << 10, aligned_total + 4096u));
    if (s.pdma_tx_ring_off + aligned_total + 4096u > s.pdma_f63_cap) {
        drain_fence63_sync();
        s.pdma_tx_ring_off = 0;
    }
    size_t off = s.pdma_tx_ring_off;
    s.pdma_tx_ring_off += aligned_total;
    std::vector<sched_arc_pdma_commands_params_t> ps;
    ps.reserve(xfers.size());
    for (const auto& x : xfers) {
        if (!x.bytes) continue;
        std::memcpy(static_cast<char*>(s.pdma_f63_host) + off, x.src, x.bytes);
        ps.push_back({x.bytes, s.pdma_f63_dev + off, x.dst});
        off += (size_t(x.bytes) + 7) & ~size_t(7);
    }
    if (ps.empty()) return;
    const uint32_t sigs = uint32_t((ps.size() + 1) / 2);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    s.ensure_ring_room(sigs * 64u + 256u, "submit_pdma_h2d_scatter_fence63_ring");
    s.begin();
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, sigs);
    for (size_t i = 0; i < ps.size(); i += 2) {
        const uint32_t cnt = uint32_t(std::min<size_t>(2, ps.size() - i));
        s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &ps[i], cnt, s.chain_sob);
    }
    s.fence_wait(Impl::kChainFenceId, 1);
    s.submit();
}

// Phase 4A W4.8 (E5-P0): zero-copy PDMA_H2D scatter of host PCIe DevVA -> HBM VAs chained on fence63.
// Splits >4 MiB transfers, drains >512-xfer overflow synchronously (own host_sob credits), then submits ONE
// fence63-fenced async batch so the next DirectPlan on the chain observes the data with 0 host round trips.
void DirectRuntime::submit_pdma_h2d_devva_scatter_fence63(std::span<const PdmaDevVaXfer> xfers) {
    if (xfers.empty()) return;
    for (const auto& x : xfers) {
        if (x.bytes && (x.src_va == 0ull || x.dst_va == 0ull)) {
            throw std::invalid_argument("direct_mme: submit_pdma_h2d_devva_scatter_fence63 null VA with non-zero bytes");
        }
    }
    auto& s = *impl_;
    if (!s.chain_enabled) {
        pdma_h2d_devva_scatter_sync(xfers);
        return;
    }
    constexpr uint32_t kMaxSingleB = 4u << 20;  // 4 MiB max per PDMA descriptor
    constexpr size_t kMaxBatchXfers = 512u;     // 256 Cmd2 (~14 KiB < 64 KiB ring budget)
    std::vector<sched_arc_pdma_commands_params_t> ps;
    ps.reserve(std::min<size_t>(xfers.size(), kMaxBatchXfers));
    for (const auto& x : xfers) {
        if (!x.bytes) continue;
        uint32_t rem = x.bytes;
        uint64_t src = x.src_va;
        uint64_t dst = x.dst_va;
        while (rem > 0) {
            const uint32_t take = std::min(rem, kMaxSingleB);
            ps.push_back({take, src, dst});
            src += take;
            dst += take;
            rem -= take;
        }
    }
    if (ps.empty()) return;
    if (ps.size() > kMaxBatchXfers) {
        // Drain the leading excess synchronously (<=512 chunk) so the final async fence63 batch fits the ring.
        const size_t sync_n = ps.size() - kMaxBatchXfers;
        size_t pos = 0;
        while (pos < sync_n) {
            const size_t n = std::min(kMaxBatchXfers, sync_n - pos);
            s.ensure_ring_room(uint32_t(((n + 1u) / 2u) * 64u + 128u),
                               "submit_pdma_h2d_devva_scatter_fence63_drain_ring");
            s.begin();
            uint32_t sigs = 0;
            for (size_t i = 0; i < n; i += 2) {
                const uint32_t cnt = uint32_t(std::min<size_t>(2, n - i));
                s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &ps[pos + i], cnt, s.host_sob);
                ++sigs;
            }
            s.submit();
            s.wait_fence_own(sigs, Impl::kDefaultWaitTimeoutUs, "submit_pdma_h2d_devva_scatter_fence63_drain");
            pos += n;
        }
        ps.erase(ps.begin(), ps.begin() + ptrdiff_t(sync_n));
    }
    const uint32_t sigs = uint32_t((ps.size() + 1u) / 2u);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    s.ensure_ring_room(sigs * 64u + 256u, "submit_pdma_h2d_devva_scatter_fence63_ring");
    s.begin();
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, sigs);
    for (size_t i = 0; i < ps.size(); i += 2) {
        const uint32_t cnt = uint32_t(std::min<size_t>(2, ps.size() - i));
        s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &ps[i], cnt, s.chain_sob);
    }
    s.fence_wait(Impl::kChainFenceId, 1);
    s.submit();
}

void DirectRuntime::submit_pdma_h2d_then_plan_fence63(std::span<const PdmaH2D> xfers, DirectPlan& plan) {
    auto& s = *impl_;
    if (!s.chain_enabled) {
        pdma_h2d_scatter_sync(xfers);
        plan.run();
        return;
    }
    auto& p = plan.impl();
    if (!p.prepared) plan.prepare();
    if (p.any_dirty) {
        DirectPlan* ptr = &plan;
        flush_patches(std::span<DirectPlan* const>(&ptr, 1));
    }
    s.ensure_pdma_ctrl_buf();
    const size_t slot_off = size_t(s.pdma_ctrl_slot & 1u) * 2048u;
    s.pdma_ctrl_slot ^= 1u;

    std::vector<sched_arc_pdma_commands_params_t> ps;
    ps.reserve(xfers.size());
    size_t off = 0;
    for (const auto& x : xfers) {
        if (!x.bytes) continue;
        if (off + x.bytes > 2048u) throw std::invalid_argument("direct_mme: ctrl pdma exceeds 2048 bytes");
        std::memcpy(static_cast<char*>(s.pdma_ctrl_host) + slot_off + off, x.src, x.bytes);
        ps.push_back({x.bytes, s.pdma_ctrl_dev + slot_off + off, x.dst});
        off += (size_t(x.bytes) + 7) & ~size_t(7);
    }

    std::array<uint32_t, 64> skip_p;
    const uint32_t eff_p = effective_host_credits(p, skip_p);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    s.ensure_ring_room(est_plan_cmd_bytes(s, p) + uint32_t(((ps.size() + 1u) / 2u) * 64u + 256u),
                       "submit_pdma_h2d_then_plan_fence63_ring");
    s.begin();
    if (!ps.empty()) {
        const uint32_t sigs = uint32_t((ps.size() + 1) / 2);
        s.lbw(sm2 + s.chain_sob * 4, 0);
        s.arm_only(s.chain_mon_fence, s.chain_sob, sigs);
        for (size_t i = 0; i < ps.size(); i += 2) {
            const uint32_t cnt = uint32_t(std::min<size_t>(2, ps.size() - i));
            s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &ps[i], cnt, s.chain_sob);
        }
        s.fence_wait(Impl::kChainFenceId, 1);
    }
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, eff_p);
    emit_plan_stages(s, p, skip_p);
    s.fence_wait(Impl::kChainFenceId, 1);
    s.submit();
}

void DirectRuntime::drain_fence63_sync() {
    auto& s = *impl_;
    if (!s.chain_enabled) return;
    s.ensure_ring_room(128u, "drain_fence63_sync_ring");
    s.begin();
    s.lbw(mmDCORE2_SYNC_MNGR_OBJS_BASE + s.host_sob * 4, 0x80000001u);
    s.submit();
    s.wait_fence_own(1, Impl::kDefaultWaitTimeoutUs, "drain_fence63_sync");
}

void DirectRuntime::run_chain_then_pdma_rx_sync(std::span<DirectPlan* const> plans, uint64_t rx_src_addr,
                                                void* dst_host, uint32_t rx_bytes, uint64_t prior_host_credits) {
    auto& s = *impl_;
    if (!s.chain_enabled) {
        if (prior_host_credits > 0) s.wait_fence(prior_host_credits, Impl::kDefaultWaitTimeoutUs, "run_chain_then_pdma_rx_sync_prior");
        run_chain(plans);
        if (rx_bytes > 0) pdma_d2h_sync(rx_src_addr, dst_host, rx_bytes);
        return;
    }
    std::vector<DirectPlan*> active;
    active.reserve(plans.size());
    bool any_dirty = false;
    bool any_unprepared = false;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) any_unprepared = true;
        if (pl->impl().any_dirty) any_dirty = true;
        active.push_back(pl);
    }
    if (prior_host_credits > 0 && (any_unprepared || any_dirty)) {
        // Drain caller-owned prior host_sob credits strictly before prepare()/flush_patches()
        // so internal PDMA_TX/mon_cfg waits never race ahead of or overlap prior credits.
        s.wait_fence(prior_host_credits, Impl::kDefaultWaitTimeoutUs, "run_chain_then_pdma_rx_sync_prior_pre_flush");
        prior_host_credits = 0;
    }
    if (any_unprepared) {
        for (DirectPlan* pl : active)
            if (!pl->impl().prepared) pl->prepare();
    }
    if (any_dirty) flush_patches(active);
    constexpr size_t kRxOff = 4096u;
    s.ensure_pdma_buf(kRxOff + size_t(rx_bytes));

    constexpr uint32_t kChunkBudget = 20480u;
    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    ScalRingWindow ring(prior_host_credits);
    const uint32_t est0 = active.empty() ? 256u : (est_plan_cmd_bytes(s, active[0]->impl()) + 256u);
    s.ensure_ring_room(est0, "run_chain_then_pdma_rx_sync_ring");
    const uint64_t ext_pending = (s.ring_tracker.pending_credits() > prior_host_credits)
                                     ? (s.ring_tracker.pending_credits() - prior_host_credits)
                                     : 0ull;
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    auto drain_fn = [&](uint64_t c) {
        s.wait_fence_with_ext_pending(c, ext_pending, Impl::kDefaultWaitTimeoutUs, "run_chain_then_pdma_rx_sync");
    };
    auto flush_open_fn = [&]() -> uint32_t {
        s.lbw(base + s.host_sob * 4, 0x80000001u);
        s.submit();
        const uint32_t nb = s.pi - chunk_start_pi;
        s.begin();
        chunk_start_pi = s.pi;
        return nb;
    };

    for (size_t i = 0; i < active.size(); ++i) {
        auto& p = active[i]->impl();
        const bool is_final = (i + 1 == active.size());
        const uint32_t need_this = est_plan_cmd_bytes(s, p);
        const uint32_t need_next = is_final ? 128u : est_plan_cmd_bytes(s, active[i + 1]->impl());
        const uint32_t cur_chunk = ensure_chunk_ring_room(s, ring, chunk_start_pi, need_this, drain_fn, flush_open_fn,
                                                          "run_chain_then_pdma_rx_sync_ring");
        const bool is_chunk_end = !is_final && (cur_chunk + need_this + need_next > kChunkBudget);

        std::array<uint32_t, 64> skip_sig;
        const uint32_t eff_host = effective_host_credits(p, skip_sig);
        s.lbw(base + s.chain_sob * 4, 0);
        const uint32_t cmon = is_chunk_end ? s.chain_mon_both : s.chain_mon_fence;
        s.arm_only(cmon, s.chain_sob, eff_host);
        emit_plan_stages(s, p, skip_sig);
        if (is_chunk_end) s.note_host_signal(1u);
        s.fence_wait(Impl::kChainFenceId, 1);

        if (is_chunk_end) {
            s.submit();
            ring.push_chunk(s.pi - chunk_start_pi);
            s.begin();
            chunk_start_pi = s.pi;
            ring.cap_in_flight(1u, drain_fn);
        }
    }
    ensure_chunk_ring_room(s, ring, chunk_start_pi, 128u, drain_fn, flush_open_fn, "run_chain_then_pdma_rx_sync_ring");
    if (rx_bytes > 0) {
        s.emit_pdma_1(SCAL_PDMA_RX_GROUP, PDMA_DIR_DEV2HOST, rx_src_addr, s.pdma_dev + kRxOff, rx_bytes, s.host_sob);
    } else {
        s.lbw(base + s.host_sob * 4, 0x80000001u);
    }
    s.submit();
    ring.push_chunk(s.pi - chunk_start_pi);
    ring.drain_all(drain_fn);
    if (rx_bytes > 0) {
        std::memcpy(dst_host, static_cast<const char*>(s.pdma_host) + kRxOff, rx_bytes);
    }
}

double DirectRuntime::run_chain(std::span<DirectPlan* const> plans) {
    auto& s = *impl_;
    if (plans.empty()) return 0.0;
    if (!s.chain_enabled || plans.size() == 1) {
        double tot = 0.0;
        for (DirectPlan* pl : plans)
            if (pl) tot += pl->run();
        return tot;
    }
    bool any_dirty = false;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) pl->prepare();
        if (pl->impl().any_dirty) any_dirty = true;
    }
    if (any_dirty) flush_patches(plans);

    std::vector<DirectPlan*> active;
    active.reserve(plans.size());
    for (DirectPlan* pl : plans)
        if (pl) active.push_back(pl);
    if (active.empty()) return 0.0;

    struct ScopedPlanPins {
        const std::vector<DirectPlan*>& pls;
        bool active = true;
        explicit ScopedPlanPins(const std::vector<DirectPlan*>& v) noexcept : pls(v) {
            for (DirectPlan* pl : pls) if (pl) pl->pin_inflight();
        }
        ~ScopedPlanPins() {
            if (!active) return;
            for (DirectPlan* pl : pls) if (pl) pl->unpin_inflight();
        }
    } pin_guard(active);

    constexpr uint32_t kChunkBudget = 20480u;
    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    const double t0 = now_us();
    ScalRingWindow ring;
    s.ensure_ring_room(est_plan_cmd_bytes(s, active[0]->impl()) + 256u, "run_chain_ring");
    const uint64_t ext_pending = s.ring_tracker.pending_credits();
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    auto drain_fn = [&](uint64_t c) {
        s.wait_fence_with_ext_pending(c, ext_pending, Impl::kDefaultWaitTimeoutUs, "run_chain");
    };
    auto flush_open_fn = [&]() -> uint32_t {
        s.lbw(base + s.host_sob * 4, 0x80000001u);
        s.submit();
        const uint32_t nb = s.pi - chunk_start_pi;
        s.begin();
        chunk_start_pi = s.pi;
        return nb;
    };

    for (size_t i = 0; i < active.size(); ++i) {
        auto& p = active[i]->impl();
        const bool is_final = (i + 1 == active.size());
        const uint32_t need_this = est_plan_cmd_bytes(s, p);
        const uint32_t need_next = is_final ? 0u : est_plan_cmd_bytes(s, active[i + 1]->impl());
        const uint32_t cur_chunk = ensure_chunk_ring_room(s, ring, chunk_start_pi, need_this, drain_fn, flush_open_fn,
                                                          "run_chain_ring");
        const bool is_chunk_end = !is_final && (cur_chunk + need_this + need_next > kChunkBudget);

        std::array<uint32_t, 64> skip_sig;
        const uint32_t eff_host = effective_host_credits(p, skip_sig);
        s.lbw(base + s.chain_sob * 4, 0);
        const uint32_t cmon = is_final ? s.chain_mon_host : (is_chunk_end ? s.chain_mon_both : s.chain_mon_fence);
        s.arm_only(cmon, s.chain_sob, eff_host);
        emit_plan_stages(s, p, skip_sig);
        if (is_final || is_chunk_end) s.note_host_signal(1u);
        if (!is_final) s.fence_wait(Impl::kChainFenceId, 1);

        if (is_final || is_chunk_end) {
            s.submit();
            ring.push_chunk(s.pi - chunk_start_pi);
            if (!is_final) {
                s.begin();
                chunk_start_pi = s.pi;
                ring.cap_in_flight(1u, drain_fn);
            }
        }
    }
    ring.drain_all(drain_fn);
    return now_us() - t0;
}

uint32_t DirectRuntime::submit_chain(std::span<DirectPlan* const> plans, bool also_fence63,
                                     std::span<DirectPlan* const> next_flush) {
    auto& s = *impl_;
    if (plans.empty()) return 0u;
    if (!s.chain_enabled) {
        run_chain(plans);
        return 0u;
    }
    std::vector<DirectPlan*> active;
    active.reserve(plans.size());
    bool any_dirty = false;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        if (!pl->impl().prepared) pl->prepare();
        if (pl->impl().any_dirty) any_dirty = true;
        active.push_back(pl);
    }
    if (active.empty()) return 0u;
    if (any_dirty) {
        if (also_fence63) flush_patches_fence63(active);
        else flush_patches(active);
    }

    // Optional P1.3-1 overlapped PDMA_TX patch flush of disjoint `next_flush` plans concurrently
    // with the final active plan's compute, joined onto the same chain_sob -> fence63 barrier!
    std::vector<sched_arc_pdma_commands_params_t> nf_xfers;
    if (!next_flush.empty() && also_fence63 && s.chain_enabled && s.opt.pdma_patches) {
        auto is_in_active = [&](DirectPlan* pl) {
            for (DirectPlan* a : active) {
                if (a == pl) return true;
            }
            return false;
        };
        size_t nf_total = 0;
        for (DirectPlan* pl : next_flush) {
            if (!pl || is_in_active(pl)) continue;
            auto& p = pl->impl();
            if (!p.prepared) pl->prepare();
            if (!p.any_dirty) continue;
            for (PreparedEcb* ecb : p.dirty_ecbs) nf_total += ecb->shadow.size();
        }
        if (nf_total > 0) {
            const size_t aligned_total = (nf_total + 63u) & ~size_t(63u);
            const size_t want_cap = std::max<size_t>(8192u << 10, aligned_total + 4096u);
            if (s.pdma_f63_buf && want_cap > s.pdma_f63_cap) drain_fence63_sync();
            s.ensure_pdma_f63_buf(want_cap);
            if (s.pdma_tx_ring_off + aligned_total + 4096u > s.pdma_f63_cap) {
                drain_fence63_sync();
                s.pdma_tx_ring_off = 0;
            }
            size_t off = s.pdma_tx_ring_off;
            s.pdma_tx_ring_off += aligned_total;
            nf_xfers.reserve(32);
            for (DirectPlan* pl : next_flush) {
                if (!pl || is_in_active(pl)) continue;
                auto& p = pl->impl();
                if (!p.any_dirty) continue;
                std::sort(p.dirty_ecbs.begin(), p.dirty_ecbs.end(),
                          [](const PreparedEcb* a, const PreparedEcb* b) { return a->code_dev_addr < b->code_dev_addr; });
                size_t di = 0;
                while (di < p.dirty_ecbs.size()) {
                    const uint64_t dst0 = p.dirty_ecbs[di]->code_dev_addr;
                    const size_t src_off0 = off;
                    uint64_t run_bytes = 0;
                    while (di < p.dirty_ecbs.size() && p.dirty_ecbs[di]->code_dev_addr == dst0 + run_bytes) {
                        PreparedEcb* ecb = p.dirty_ecbs[di++];
                        std::memcpy(static_cast<char*>(s.pdma_f63_host) + off, ecb->shadow.data(), ecb->shadow.size());
                        off += ecb->shadow.size();
                        run_bytes += ecb->shadow.size();
                        ecb->dirty = false;
                    }
                    nf_xfers.push_back({uint32_t(run_bytes), s.pdma_f63_dev + src_off0, dst0});
                }
                p.dirty_ecbs.clear();
                p.any_dirty = false;
            }
        }
    }
    const uint32_t nf_sigs = uint32_t((nf_xfers.size() + 1u) / 2u);

    struct ScopedSubmitPins {
        const std::vector<DirectPlan*>& pls;
        bool own = true;
        explicit ScopedSubmitPins(const std::vector<DirectPlan*>& v) noexcept : pls(v) {
            for (DirectPlan* pl : pls) if (pl) pl->pin_inflight();
        }
        ~ScopedSubmitPins() {
            if (!own) return;
            for (DirectPlan* pl : pls) if (pl) pl->unpin_inflight();
        }
    } pin_guard(active);

    constexpr uint32_t kChunkBudget = 20480u;
    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    ScalRingWindow ring;
    s.ensure_ring_room(est_plan_cmd_bytes(s, active[0]->impl()) + ((active.size() == 1u ? nf_sigs : 0u) * 64u) + 256u,
                       "submit_chain_ring");
    const uint64_t ext_pending = s.ring_tracker.pending_credits();
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    auto drain_fn = [&](uint64_t c) {
        s.wait_fence_with_ext_pending(c, ext_pending, Impl::kDefaultWaitTimeoutUs, "submit_chain");
    };
    auto flush_open_fn = [&]() -> uint32_t {
        s.lbw(base + s.host_sob * 4, 0x80000001u);
        s.submit();
        const uint32_t nb = s.pi - chunk_start_pi;
        s.begin();
        chunk_start_pi = s.pi;
        return nb;
    };
    for (size_t i = 0; i < active.size(); ++i) {
        auto& p = active[i]->impl();
        const bool is_final = (i + 1 == active.size());
        const uint32_t nf_bytes = is_final ? (nf_sigs * 64u) : 0u;
        const uint32_t need_this = est_plan_cmd_bytes(s, p) + nf_bytes;
        const uint32_t need_next = is_final ? 0u : (est_plan_cmd_bytes(s, active[i + 1]->impl()) +
                                                    ((i + 2 == active.size()) ? (nf_sigs * 64u) : 0u));
        const uint32_t cur_chunk = ensure_chunk_ring_room(s, ring, chunk_start_pi, need_this, drain_fn, flush_open_fn,
                                                          "submit_chain_ring");
        const bool is_chunk_end = !is_final && (cur_chunk + need_this + need_next > kChunkBudget);

        std::array<uint32_t, 64> skip_sig;
        const uint32_t eff_host = effective_host_credits(p, skip_sig);
        s.lbw(base + s.chain_sob * 4, 0);
        const uint32_t cmon = is_final ? (also_fence63 ? s.chain_mon_both : s.chain_mon_host)
                                       : (is_chunk_end ? s.chain_mon_both : s.chain_mon_fence);
        s.arm_only(cmon, s.chain_sob, eff_host + (is_final ? nf_sigs : 0u));
        if (is_final && !nf_xfers.empty()) {
            for (size_t xi = 0; xi < nf_xfers.size(); xi += 2) {
                const uint32_t cnt = (xi + 2 <= nf_xfers.size()) ? 2u : 1u;
                s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &nf_xfers[xi], cnt, s.chain_sob);
            }
        }
        emit_plan_stages(s, p, skip_sig);
        if (is_final || is_chunk_end) s.note_host_signal(1u);
        if (!is_final || also_fence63) s.fence_wait(Impl::kChainFenceId, 1);

        if (is_final || is_chunk_end) {
            s.submit();
            ring.push_chunk(s.pi - chunk_start_pi);
            if (!is_final) {
                s.begin();
                chunk_start_pi = s.pi;
                ring.cap_in_flight(1u, drain_fn);
            }
        }
    }
    const uint32_t in_flight = uint32_t(ring.in_flight_count());
    if (in_flight > 0u) {
        pin_guard.own = false;
        s.inflight_chains.push_back(Impl::InflightChainRec{in_flight, std::move(active)});
    }
    return in_flight;
}

void DirectRuntime::wait_chain(uint32_t in_flight) {
    if (in_flight > 0) {
        impl_->wait_fence(in_flight, Impl::kDefaultWaitTimeoutUs, "wait_chain");
        impl_->release_inflight_chains_for_credits(in_flight);
    }
}

double DirectRuntime::run_waves(std::span<const DirectWave> steps) {
    auto& s = *impl_;
    if (steps.empty()) return 0.0;
    if (!s.chain_enabled) throw std::runtime_error("direct_mme: run_waves needs on-device chaining");
    std::vector<DirectPlan*> all;
    for (const auto& w : steps)
        for (DirectPlan* pl : {w.a, w.b})
            if (pl) {
                if (!pl->impl().prepared) pl->prepare();
                all.push_back(pl);
            }
    for (const auto& w : steps) {
        if (!w.a) throw std::invalid_argument("direct_mme: wave step needs first plan");
        if (w.b && (w.a->impl().lane == 0 || w.b->impl().lane == 0 || w.a->impl().lane == w.b->impl().lane))
            throw std::invalid_argument("direct_mme: wave plans need distinct non-zero lanes");
    }
    bool any_dirty = false;
    for (DirectPlan* pl : all) any_dirty |= pl->impl().any_dirty;
    if (any_dirty) flush_patches(all);

    auto need = [&](const DirectWave& w) {
        return est_plan_cmd_bytes(s, w.a->impl()) + (w.b ? est_plan_cmd_bytes(s, w.b->impl()) : 0u) + 128u;
    };
    constexpr uint32_t kChunkBudget = 20480u;
    const uint64_t base = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    const double t0 = now_us();
    ScalRingWindow ring;
    s.ensure_ring_room(need(steps[0]) + need(steps[0]) / 4u + 256u, "run_waves_ring");
    const uint64_t ext_pending = s.ring_tracker.pending_credits();
    s.begin();
    uint32_t chunk_start_pi = s.pi;
    auto drain_fn = [&](uint64_t c) {
        s.wait_fence_with_ext_pending(c, ext_pending, Impl::kDefaultWaitTimeoutUs, "run_waves");
    };
    auto flush_open_fn = [&]() -> uint32_t {
        s.lbw(base + s.host_sob * 4, 0x80000001u);
        s.submit();
        const uint32_t nb = s.pi - chunk_start_pi;
        s.begin();
        chunk_start_pi = s.pi;
        return nb;
    };
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto& w = steps[i];
        const bool is_final = i + 1 == steps.size();
        const uint32_t need_this = need(w), need_next = is_final ? 0u : need(steps[i + 1]);
        const uint32_t cur_chunk = ensure_chunk_ring_room(s, ring, chunk_start_pi, need_this + need_this / 4u,
                                                          drain_fn, flush_open_fn, "run_waves_ring");
        const bool is_chunk_end = !is_final && (cur_chunk + need_this + need_next > kChunkBudget);
        const auto& pa = w.a->impl();
        std::array<uint32_t, 64> skip_a, skip_b;
        const uint32_t cred_a = pa.host_credits - compute_skip_sig(pa, skip_a);
        const uint32_t cred_b = w.b ? (w.b->impl().host_credits - compute_skip_sig(w.b->impl(), skip_b)) : 0u;
        const uint32_t credits = cred_a + cred_b;
        s.lbw(base + s.chain_sob * 4, 0);
        const uint32_t cmon = is_final ? s.chain_mon_host : (is_chunk_end ? s.chain_mon_both : s.chain_mon_fence);
        s.arm_only(cmon, s.chain_sob, credits);
        if (!w.b) {
            emit_plan_stages(s, pa, skip_a);
        } else {
            const auto& pb = w.b->impl();
            emit_sob_resets(s, pa);
            emit_sob_resets(s, pb);
            std::vector<uint8_t> seen_a(pa.stages.size(), 0), seen_b(pb.stages.size(), 0);
            for (uint16_t o : w.order) {
                const size_t k = o & 0x7fffu;
                if (!(o & 0x8000u) && k < pa.stages.size() && !seen_a[k]) {
                    emit_stage(s, pa, pa.stages[k], skip_a);
                    seen_a[k] = 1;
                } else if ((o & 0x8000u) && k < pb.stages.size() && !seen_b[k]) {
                    emit_stage(s, pb, pb.stages[k], skip_b);
                    seen_b[k] = 1;
                }
            }
            for (size_t k = 0; k < pa.stages.size(); ++k)
                if (!seen_a[k]) emit_stage(s, pa, pa.stages[k], skip_a);
            for (size_t k = 0; k < pb.stages.size(); ++k)
                if (!seen_b[k]) emit_stage(s, pb, pb.stages[k], skip_b);
        }
        if (is_final || is_chunk_end) s.note_host_signal(1u);
        if (!is_final) s.fence_wait(Impl::kChainFenceId, 1);
        if (is_final || is_chunk_end) {
            s.submit();
            ring.push_chunk(s.pi - chunk_start_pi);
            if (!is_final) {
                s.begin();
                chunk_start_pi = s.pi;
                ring.cap_in_flight(1u, drain_fn);
            }
        }
    }
    ring.drain_all(drain_fn);
    return now_us() - t0;
}

void DirectRuntime::flush_patches(std::span<DirectPlan* const> plans) {
    flush_patches_and_upload(plans, 0, nullptr, 0);
}

void DirectRuntime::flush_patches_fence63(std::span<DirectPlan* const> plans,
                                          uint64_t extra_dst, const void* extra_src, size_t extra_bytes) {
    auto& s = *impl_;
    const bool has_extra = (extra_dst != 0 && extra_src != nullptr && extra_bytes > 0);
    if (!s.chain_enabled || !s.opt.pdma_patches) {
        if (s.chain_enabled) drain_fence63_sync();
        flush_patches_and_upload(plans, has_extra ? extra_dst : 0, has_extra ? extra_src : nullptr,
                                 has_extra ? extra_bytes : 0);
        return;
    }
    size_t total = has_extra ? extra_bytes : 0;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        auto& p = pl->impl();
        if (!p.any_dirty) continue;
        for (PreparedEcb* ecb : p.dirty_ecbs) total += ecb->shadow.size();
    }
    if (!total) {
        for (DirectPlan* pl : plans) {
            if (!pl) continue;
            pl->impl().dirty_ecbs.clear();
            pl->impl().any_dirty = false;
        }
        return;
    }
    const size_t aligned_total = (total + 63u) & ~size_t(63u);
    const size_t want_cap = std::max<size_t>(8192u << 10, aligned_total + 4096u);
    if (s.pdma_f63_buf && want_cap > s.pdma_f63_cap) {
        drain_fence63_sync();
    }
    s.ensure_pdma_f63_buf(want_cap);
    if (s.pdma_tx_ring_off + aligned_total + 4096u > s.pdma_f63_cap) {
        drain_fence63_sync();
        s.pdma_tx_ring_off = 0;
    }
    size_t off = s.pdma_tx_ring_off;
    s.pdma_tx_ring_off += aligned_total;
    std::vector<sched_arc_pdma_commands_params_t> xfers;
    xfers.reserve(64);
    if (has_extra) {
        const size_t ex_off = off;
        std::memcpy(static_cast<char*>(s.pdma_f63_host) + off, extra_src, extra_bytes);
        off += extra_bytes;
        xfers.push_back({uint32_t(extra_bytes), s.pdma_f63_dev + ex_off, extra_dst});
    }
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        auto& p = pl->impl();
        if (!p.any_dirty) continue;
        std::sort(p.dirty_ecbs.begin(), p.dirty_ecbs.end(),
                  [](const PreparedEcb* a, const PreparedEcb* b) { return a->code_dev_addr < b->code_dev_addr; });
        size_t i = 0;
        while (i < p.dirty_ecbs.size()) {
            const uint64_t dst0 = p.dirty_ecbs[i]->code_dev_addr;
            const size_t src_off0 = off;
            uint64_t run_bytes = 0;
            while (i < p.dirty_ecbs.size() && p.dirty_ecbs[i]->code_dev_addr == dst0 + run_bytes) {
                PreparedEcb* ecb = p.dirty_ecbs[i++];
                std::memcpy(static_cast<char*>(s.pdma_f63_host) + off, ecb->shadow.data(), ecb->shadow.size());
                off += ecb->shadow.size();
                run_bytes += ecb->shadow.size();
                ecb->dirty = false;
            }
            xfers.push_back({uint32_t(run_bytes), s.pdma_f63_dev + src_off0, dst0});
        }
        p.dirty_ecbs.clear();
        p.any_dirty = false;
    }
    if (xfers.empty()) return;
    const uint32_t sigs = uint32_t((xfers.size() + 1u) / 2u);
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    s.ensure_ring_room(sigs * 64u + 256u, "flush_patches_fence63_ring");
    s.begin();
    s.lbw(sm2 + s.chain_sob * 4, 0);
    s.arm_only(s.chain_mon_fence, s.chain_sob, sigs);
    for (size_t i = 0; i < xfers.size(); i += 2) {
        const uint32_t cnt = (i + 2 <= xfers.size()) ? 2u : 1u;
        s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &xfers[i], cnt, s.chain_sob);
    }
    s.fence_wait(Impl::kChainFenceId, 1);
    s.submit();
}

void DirectRuntime::flush_patches_and_upload_async(std::span<DirectPlan* const> plans, uint64_t dst_addr,
                                                   const void* src, size_t bytes) {
    auto& s = *impl_;
    size_t total = bytes;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        auto& p = pl->impl();
        if (!p.any_dirty) continue;
        for (PreparedEcb* ecb : p.dirty_ecbs) total += ecb->shadow.size();
    }
    if (!total) {
        for (DirectPlan* pl : plans) {
            if (!pl) continue;
            pl->impl().dirty_ecbs.clear();
            pl->impl().any_dirty = false;
        }
        return;
    }
    s.ensure_patch_buf(total);
    size_t off = 0;
    if (bytes && src) {
        std::memcpy(static_cast<char*>(s.patch_stage), src, bytes);
        check(synMemCopyAsync(s.patch_stream, reinterpret_cast<uintptr_t>(s.patch_stage),
                              bytes, dst_addr, HOST_TO_DRAM), "direct_mme ctrl upload");
        off += bytes;
    }
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        auto& p = pl->impl();
        if (!p.any_dirty) continue;
        std::sort(p.dirty_ecbs.begin(), p.dirty_ecbs.end(),
                  [](const PreparedEcb* a, const PreparedEcb* b) { return a->code_dev_addr < b->code_dev_addr; });
        size_t i = 0;
        while (i < p.dirty_ecbs.size()) {
            const uint64_t run_dst = p.dirty_ecbs[i]->code_dev_addr;
            const size_t run_off = off;
            uint64_t run_bytes = 0;
            while (i < p.dirty_ecbs.size() && p.dirty_ecbs[i]->code_dev_addr == run_dst + run_bytes) {
                auto* ecb = p.dirty_ecbs[i++];
                std::memcpy(static_cast<char*>(s.patch_stage) + off, ecb->shadow.data(), ecb->shadow.size());
                off += ecb->shadow.size();
                run_bytes += ecb->shadow.size();
                ecb->dirty = false;
            }
            check(synMemCopyAsync(s.patch_stream, reinterpret_cast<uintptr_t>(s.patch_stage) + run_off,
                                  run_bytes, run_dst, HOST_TO_DRAM), "direct_mme batch patch upload");
        }
        p.dirty_ecbs.clear();
        p.any_dirty = false;
    }
}

void DirectRuntime::wait_patches() {
    check(synStreamSynchronize(impl_->patch_stream), "direct_mme batch patch sync");
}

void DirectRuntime::flush_patches_and_upload(std::span<DirectPlan* const> plans, uint64_t dst_addr,
                                             const void* src, size_t bytes) {
    auto& s = *impl_;
    if (!s.opt.pdma_patches) {
        flush_patches_and_upload_async(plans, dst_addr, src, bytes);
        wait_patches();
        return;
    }
    size_t total = bytes;
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        auto& p = pl->impl();
        if (!p.any_dirty) continue;
        for (PreparedEcb* ecb : p.dirty_ecbs) total += ecb->shadow.size();
    }
    if (!total) {
        for (DirectPlan* pl : plans) {
            if (!pl) continue;
            pl->impl().dirty_ecbs.clear();
            pl->impl().any_dirty = false;
        }
        return;
    }
    s.ensure_pdma_buf(total);
    std::vector<sched_arc_pdma_commands_params_t> xfers;
    xfers.reserve(64);
    size_t off = 0;
    if (bytes && src) {
        std::memcpy(static_cast<char*>(s.pdma_host), src, bytes);
        xfers.push_back({uint32_t(bytes), s.pdma_dev, dst_addr});
        off += bytes;
    }
    for (DirectPlan* pl : plans) {
        if (!pl) continue;
        auto& p = pl->impl();
        if (!p.any_dirty) continue;
        std::sort(p.dirty_ecbs.begin(), p.dirty_ecbs.end(),
                  [](const PreparedEcb* a, const PreparedEcb* b) { return a->code_dev_addr < b->code_dev_addr; });
        size_t i = 0;
        while (i < p.dirty_ecbs.size()) {
            const uint64_t dst0 = p.dirty_ecbs[i]->code_dev_addr;
            const size_t src_off0 = off;
            uint64_t run_bytes = 0;
            while (i < p.dirty_ecbs.size() && p.dirty_ecbs[i]->code_dev_addr == dst0 + run_bytes) {
                PreparedEcb* ecb = p.dirty_ecbs[i++];
                std::memcpy(static_cast<char*>(s.pdma_host) + off, ecb->shadow.data(), ecb->shadow.size());
                off += ecb->shadow.size();
                run_bytes += ecb->shadow.size();
                ecb->dirty = false;
            }
            xfers.push_back({uint32_t(run_bytes), s.pdma_dev + src_off0, dst0});
        }
        p.dirty_ecbs.clear();
        p.any_dirty = false;
    }
    if (xfers.empty()) return;
    s.ensure_ring_room(uint32_t(((xfers.size() + 1u) / 2u) * 64u + 256u), "flush_patches_and_upload_ring");
    s.begin();
    uint32_t ncmds = 0;
    for (size_t i = 0; i < xfers.size(); i += 2) {
        const uint32_t cnt = (i + 2 <= xfers.size()) ? 2u : 1u;
        s.emit_pdma_batch(SCAL_PDMA_TX_DATA_GROUP, PDMA_DIR_HOST2DEV, &xfers[i], cnt, s.host_sob);
        ++ncmds;
    }
    s.submit();
    s.wait_fence_own(ncmds, Impl::kDefaultWaitTimeoutUs, "flush_patches_and_upload");
}

uint64_t DirectRuntime::submit_comm_tpc_after_hcl(uint32_t comm_long_so_idx, uint64_t comm_target, DirectPlan& plan) {
    auto& s = *impl_;
    if (!s.comm_tpc_enabled) {
        uint64_t seq_out = 0;
        submit_plan_after_hcl(comm_long_so_idx, comm_target, plan, /*signal_host=*/false, &seq_out, /*also_fence63=*/true);
        return seq_out;
    }
    auto& p = plan.impl();
    if (!p.prepared) plan.prepare();
    if (p.recipe_base_idx != 5u || p.stages.size() != 1u || p.stages[0].group != SCAL_TPC_COMPUTE_GROUP ||
        p.stages[0].wait_sob >= 0 || p.stages[0].sig_sob_rel != -3 || p.stages[0].ecbs.empty()) {
        throw std::invalid_argument("direct_mme: submit_comm_tpc_after_hcl requires a single-stage comm_tpc TPC plan");
    }
    std::lock_guard<std::mutex> comm_tpc_lk(s.comm_tpc_mu);
    if (p.any_dirty) {
        // Upload dirty ECB patches via Synapse patch_stream (never flush_patches() on
        // mme_attention0/host_sob) so mme_attention1 remains 100% disjoint from mme_attention0.
        DirectPlan* ptrs[1] = {&plan};
        flush_patches_and_upload_async(std::span<DirectPlan* const>(ptrs, 1), 0, nullptr, 0);
        wait_patches();
    }

    // Reap completed mme_attention1 ring entries so the 64 KiB CCB never wraps onto live ARC commands.
    const uint32_t need_bytes = 384u + 64u * static_cast<uint32_t>(p.stages[0].ecbs.size());
    if (!s.comm_tpc_ring_q.empty() &&
        static_cast<uint32_t>(s.comm_tpc_pi - s.comm_tpc_ring_q.front().first) + need_bytes >= kOwnRing) {
        uint64_t cur = s.read_comm_tpc_long_so();
        while (!s.comm_tpc_ring_q.empty() && cur >= s.comm_tpc_ring_q.front().second) {
            s.comm_tpc_ring_q.pop_front();
        }
        while (!s.comm_tpc_ring_q.empty() &&
               static_cast<uint32_t>(s.comm_tpc_pi - s.comm_tpc_ring_q.front().first) + need_bytes >= kOwnRing) {
            s.wait_comm_tpc_seq(s.comm_tpc_ring_q.front().second);
            s.comm_tpc_ring_q.pop_front();
            cur = s.read_comm_tpc_long_so();
            while (!s.comm_tpc_ring_q.empty() && cur >= s.comm_tpc_ring_q.front().second) {
                s.comm_tpc_ring_q.pop_front();
            }
        }
    }

    const uint32_t pi_start = s.comm_tpc_pi;
    const uint64_t sm2 = mmDCORE2_SYNC_MNGR_OBJS_BASE;
    if (comm_target > 0u) {
        s.comm_tpc_arm_sm3_long_monitor(comm_long_so_idx, comm_target);
        s.comm_tpc_fence_wait(Impl::kCommTpcWaitFenceId, 1u);
    }
    s.comm_tpc_lbw(sm2 + s.comm_tpc_sob * 4, 0u);
    s.comm_tpc_lbw(sm2 + 0xe000 + s.comm_tpc_mon * 4, build_sm_arm_val(s.comm_tpc_sob, p.host_credits));
    for (const auto& ecb : p.stages[0].ecbs) {
        s.comm_tpc_queue_ecb(ecb);
    }
    s.comm_tpc_fence_wait(Impl::kCommTpcDoneFenceId, 1u);
    s.comm_tpc_submit();
    const uint64_t out_seq = s.comm_tpc_seq.fetch_add(1ull, std::memory_order_acq_rel) + 1ull;
    s.comm_tpc_ring_q.emplace_back(pi_start, out_seq);
    return out_seq;
}


}  // namespace g2m
