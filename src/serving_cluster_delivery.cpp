// SPDX-License-Identifier: Apache-2.0
// g2m_server_sched_delivery.cpp: Layer-2 StepFrame transport, async token delivery pipeline and
// ClusterScheduler delivery/telemetry helpers (Phase 2B split of g2m_server_sched.cpp).
#include "serving_cluster_core.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <utility>

namespace g2m {

void ClusterServingRuntime::flush_deliveries(std::vector<ClusterPendingDelivery>& batch) {
    if (batch.empty()) return;
    {
        std::lock_guard lk(deliv_mu);
        if (deliv_q.empty()) {
            deliv_q.swap(batch);
        } else {
            deliv_q.insert(deliv_q.end(), std::make_move_iterator(batch.begin()),
                           std::make_move_iterator(batch.end()));
            batch.clear();
        }
    }
    deliv_cv.notify_one();
}

g2m::StepFrameControl& ClusterServingRuntime::begin_frame(g2m::StepFrameKind kind, bool is_tree) noexcept {
    using K = g2m::StepFrameKind;
    const uint64_t next_seq = step_frame_seq.load(std::memory_order_relaxed) + 1u;
    cur_ctrl.reset_for(kind, next_seq, uint8_t(std::clamp(sched_world, 1, kClusterMaxRanks)), is_tree);
    auto& body = cur_ctrl.body;
    if (kind == K::PrefixLoad || kind == K::PrefixSave) {
        body.prefix.ckpt_slot = -1;
    } else if (kind == K::SpecDecodeC1 || kind == K::DecodeC1) {
        body.dec_c1.aux_prev[0] = body.dec_c1.aux_prev[1] = body.dec_c1.aux_prev[2] = -1;
    } else if (kind == K::CopySlot || kind == K::SlotRelease || kind == K::MoveSlot || kind == K::KvReserve) {
        body.slot_op.target_rank = -1;
    } else if (kind == K::SlotPrepare) {
        body.pf_slice.target_rank = -1;
        body.pf_slice.start_off = -1;
    }
    return cur_ctrl;
}

void ClusterServingRuntime::submit_frame_impl(StepFrameResult* out_res) {
    using K = g2m::StepFrameKind;
    const K kind = cur_ctrl.hdr.kind;
    const bool fr_on = flight_recorder.enabled();
    const bool is_dec_cmd = (kind == K::DecodeC1 || kind == K::DecodeDp || kind == K::SpecDecodeC1 ||
                             kind == K::SpecDecodeDp || kind == K::HybridStep);
    const bool is_progress_cmd = is_dec_cmd || kind == K::PrefillSingle || kind == K::PrefillSlice ||
                                 kind == K::PrefillDpWave;
    const bool need_time = fr_on || is_dec_cmd || is_progress_cmd;
    const auto t_fr0 = need_time ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    backend.execute_cluster_frame(cur_ctrl, out_res);
    const auto t_step_done = need_time ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    step_frame_seq.store(cur_ctrl.hdr.frame_seq, std::memory_order_release);
    if (is_progress_cmd) {
        fe_counters.record_step_progress(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t_step_done.time_since_epoch()).count());
    }
    const uint64_t dt_us_64 = need_time
        ? uint64_t(std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::microseconds>(
              t_step_done - t_fr0).count()))
        : 0ull;
    if (is_dec_cmd && !(kind == K::SpecDecodeDp && cur_ctrl.body.dec_dp.all_prefill)) {
        total_decode_wall_us.fetch_add(dt_us_64, std::memory_order_relaxed);
    }
    if (ccaps.host_kv_offload || ccaps.kv_paged) {
        const ClusterTelemetrySnapshot tm = backend.cluster_telemetry();
        if (is_dec_cmd && ccaps.host_kv_offload) {
            const uint64_t h = tm.host_kv_unique_hits;
            const uint64_t m = tm.host_kv_unique_misses;
            const uint64_t dh = (h >= prev_bp_hits) ? (h - prev_bp_hits) : 0ull;
            const uint64_t dm = (m >= prev_bp_misses) ? (m - prev_bp_misses) : 0ull;
            const uint64_t dp = (tm.host_kv_pdma_h2d_us >= prev_bp_pdma_us)
                                    ? (tm.host_kv_pdma_h2d_us - prev_bp_pdma_us)
                                    : 0ull;
            prev_bp_hits = h;
            prev_bp_misses = m;
            prev_bp_pdma_us = tm.host_kv_pdma_h2d_us;
            if (dh + dm > 0 && dt_us_64 > 0) {
                pcie_bp.update(double(dm) / double(dh + dm), std::min(1.0, double(dp) / double(dt_us_64)));
            } else {
                pcie_bp.update(0.0, 0.0);
            }
        }
        std::lock_guard lk(stats_mu);
        kv_budget_snap = tm.kv_budget;
        shared_idx_snap = tm.shared_idx;
        last_telem_snap = tm;
    }
    if (fr_on) {
        const auto dt_us = uint32_t(dt_us_64);
        const auto& body = cur_ctrl.body;
        FlightKind fk = FlightKind::DecodeDp;
        uint16_t bs = 1;
        uint32_t ntok = 1;
        if (kind == K::SpecDecodeC1) {
            fk = FlightKind::SpecDecodeC1;
            ntok = 6;
        } else if (kind == K::HybridStep) {
            // Strictly read the active union member `body.hybrid` (fixes union UB).
            fk = FlightKind::SpecDecodeDp;
            bs = uint16_t(body.hybrid.dec.b_local);
            ntok = uint32_t(body.hybrid.hyb_t_budget);
        } else if (kind == K::SpecDecodeDp) {
            fk = FlightKind::SpecDecodeDp;
            bs = uint16_t(body.dec_dp.b_local);
            const bool f2_used = (body.dec_dp.f2_split != 0) ||
                                 (out_res != nullptr && out_res->f2_split_active != 0);
            ntok = f2_used ? 192u : (uint32_t(body.dec_dp.b_local) *
                                     uint32_t(k_fold_for_batch(body.dec_dp.b_local)));
        } else if (kind == K::DecodeC1) {
            fk = FlightKind::DecodeC1;  // single-slot decode: bs=1, ntok=1
        } else if (kind == K::DecodeDp) {
            fk = FlightKind::DecodeDp;
            bs = uint16_t(body.dec_dp.b_local);
            ntok = uint32_t(body.dec_dp.b_local);
        } else if (kind == K::PrefillSingle || kind == K::PrefillSlice || kind == K::PrefillDpWave) {
            fk = FlightKind::PrefillChunk;
            const int n_pf = (kind == K::PrefillSlice)
                                 ? (body.pf_slice.end_off - body.pf_slice.start_off)
                                 : (kind == K::PrefillDpWave ? body.pf_dp.dp_pf_len : body.pf_slice.n_tokens);
            ntok = uint32_t(std::max(0, n_pf));
        }
        flight_recorder.set_code_pool_evictions(backend.cluster_code_pool_evictions());
        flight_recorder.record(fk, bs, ntok, dt_us, double(backend.cluster_code_pool_used_bytes()) / double(1ull << 20), 0u);
    }
}

void ClusterServingRuntime::submit_frame() {
    submit_frame_impl(nullptr);
}

g2m::StepFrameResult ClusterServingRuntime::submit_frame_capture() {
    StepFrameResult out_res{};
    submit_frame_impl(&out_res);
    return out_res;
}

void run_cluster_delivery_loop(ClusterServingRuntime& ctx) {
    std::vector<ClusterPendingDelivery> local;
    local.reserve(64);
    for (;;) {
        {
            std::unique_lock lk(ctx.deliv_mu);
            ctx.deliv_cv.wait(lk, [&]() { return !ctx.deliv_q.empty() || ctx.stop_deliv; });
            if (ctx.deliv_q.empty() && ctx.stop_deliv) break;
            local.swap(ctx.deliv_q);
        }
        const auto now_tp = std::chrono::steady_clock::now();
        for (const auto& d : local) {
            if (d.n > 0 && d.req) {
                if (d.req->has_last_tok) {
                    const double dt_ms = std::chrono::duration<double, std::milli>(now_tp - d.req->t_last_tok).count();
                    ctx.itl_tracker.record(dt_ms);
                } else {
                    d.req->has_last_tok = true;
                }
                d.req->t_last_tok = now_tp;
            }
            if (d.req) d.req->push_tokens_batch(d.toks, d.lps, d.n, d.done, d.reason);
        }
        local.clear();
    }
}

// ---- ClusterScheduler small helpers ------------------------------------------------------------
int ClusterScheduler::count_active_prefills() const noexcept {
    int n = 0;
    for (int rr = 0; rr < sched_world; ++rr)
        if (active_prefills[size_t(rr)]) ++n;
    return n;
}
bool ClusterScheduler::any_active_prefill() const noexcept {
    for (int rr = 0; rr < sched_world; ++rr)
        if (active_prefills[size_t(rr)]) return true;
    return false;
}
bool ClusterScheduler::any_dummy_active_prefill() const noexcept {
    for (int rr = 0; rr < sched_world; ++rr)
        if (active_prefills[size_t(rr)] && active_prefills[size_t(rr)]->use_dummy) return true;
    return false;
}
ClusterActivePrefill* ClusterScheduler::first_active_prefill() const noexcept {
    for (int rr = 0; rr < sched_world; ++rr)
        if (active_prefills[size_t(rr)]) return active_prefills[size_t(rr)].get();
    return nullptr;
}
void ClusterScheduler::sync_prefill_gauges() {
    int cnt = 0, done_sum = 0, tot_sum = 0;
    for (int rr = 0; rr < sched_world; ++rr) {
        if (const auto& apx = active_prefills[size_t(rr)]) {
            ++cnt; done_sum += apx->off; tot_sum += apx->total;
        }
    }
    ctx.prefilling_requests_gauge.store(cnt, std::memory_order_relaxed);
    ctx.active_prefill_tokens_done_gauge.store(done_sum, std::memory_order_relaxed);
    ctx.active_prefill_tokens_total_gauge.store(tot_sum, std::memory_order_relaxed);
}
void ClusterScheduler::maybe_reset_cl1_idle() {
    if (active_count != 0 || bucket_hyst.cur_bucket == 1) return;
    const int prev_b = bucket_hyst.cur_bucket;
    bucket_hyst.update(0, max_dp_bucket);
    ctx.cl1_cur_bucket_gauge.store(bucket_hyst.cur_bucket, std::memory_order_relaxed);
    if (prev_b >= 32) {
        ctx.cl1_scale_downs_total.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "[g2m][CL-1] bucket %d -> %d (idle reset, active=0)\n", prev_b, bucket_hyst.cur_bucket);
    }
}
void ClusterScheduler::sync_kv_tokens_gauge() {
    int64_t sum = 0;
    for (int r = 0; r < sched_world; ++r) sum += std::max<int64_t>(0, rank_kv_tokens[r]);
    ctx.active_kv_tokens_gauge.store(sum, std::memory_order_relaxed);
}
void ClusterScheduler::record_decode_tps(uint64_t d_toks, double dt_s) {
    if (d_toks == 0 || dt_s <= 1e-6) return;
    const double inst = double(d_toks) / dt_s;
    const uint64_t prev_bits = ctx.recent_gen_tps_bits.load(std::memory_order_relaxed);
    double prev = 0.0;
    std::memcpy(&prev, &prev_bits, sizeof(double));
    const double ema = (prev > 0.0) ? (0.8 * prev + 0.2 * inst) : inst;
    uint64_t next_bits = 0;
    std::memcpy(&next_bits, &ema, sizeof(double));
    ctx.recent_gen_tps_bits.store(next_bits, std::memory_order_relaxed);
    ctx.last_decode_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(), std::memory_order_relaxed);
}
void ClusterScheduler::enqueue_super_lookup_prompt(const std::shared_ptr<ClusterRequestState>& req) {
    if (!prompt_lookup_enabled || !req || req->super_prompt_enqueued) return;
    req->super_prompt_enqueued = true;
    if (req->prompt_ids.size() >= size_t(SuperPromptLookupPool::kMinMatch + 1)) {
        super_lookup_pool.enqueue_async(req->tenant_key, req->id, req->prompt_ids.data(), req->prompt_ids.size());
    }
}
void ClusterScheduler::sync_peer_gauges() {
    if (!pfx_pool) return;
    const auto pst = peer_mgr.stats();
    constexpr auto rel = std::memory_order_relaxed;
    ctx.pfx_peer_mounted_gauge.store(pst.peers_mounted, rel);
    ctx.pfx_peer_hits_gauge.store(pst.peer_hits, rel);
    ctx.pfx_peer_misses_gauge.store(pst.peer_misses, rel);
    ctx.pfx_peer_csum_rej_gauge.store(pst.peer_checksum_rejects, rel);
    ctx.pfx_peer_gen_conf_gauge.store(pst.peer_gen_conflicts, rel);
    ctx.pfx_peer_bytes_gauge.store(pst.peer_bytes_copied, rel);
    ctx.pfx_peer_last_copy_us_gauge.store(uint64_t(std::max(0.0, pst.last_restore_copy_ms * 1000.0)), rel);
    ctx.pfx_peer_dead_recl_gauge.store(pfx_pool->dead_peer_leases_reclaimed(), rel);
    ctx.pfx_peer_last_recl_us_gauge.store(uint64_t(std::max(0.0, pfx_pool->last_reclaim_us())), rel);
}
void ClusterScheduler::sync_radix_gauges() {
    if (!radix_dir) return;
    const auto st = radix_dir->stats();
    constexpr auto rel = std::memory_order_relaxed;
    ctx.pfx_entries_gauge.store(int(st.live_ckpts), rel);
    ctx.pfx_blocks_gauge.store(st.live_blocks, rel);
    ctx.pfx_block_bytes_gauge.store(st.live_block_bytes, rel);
    ctx.pfx_ckpt_bytes_gauge.store(st.live_ckpt_bytes, rel);
    ctx.pfx_used_bytes_gauge.store(st.used_bytes, rel);
    ctx.pfx_evictions_gauge.store(st.evictions, rel);
    ctx.pfx_disk_hits_gauge.store(st.disk_hits, rel);
    ctx.pfx_active_leases_gauge.store(st.active_leases, rel);
    ctx.pfx_leased_blocks_gauge.store(st.leased_blocks, rel);
    ctx.pfx_active_pins_gauge.store(st.active_pins, rel);
    ctx.pfx_skipped_waiting_unpins_gauge.store(st.skipped_waiting_unpins, rel);
    sync_peer_gauges();
}
void ClusterScheduler::set_rpc_vl_spans(const std::vector<RpcVlSpan>& spans, int dp_rank) {
    const int cnt = std::min<int>(int(spans.size()), kClusterMaxRpcVlSpans);
    if (dp_rank < 0) {
        ctx.cur_ctrl.body.pf_slice.vl_span_cnt = cnt;
        for (int k = 0; k < cnt; ++k) arena->pf_vl_spans[k] = spans[size_t(k)];
    } else if (dp_rank < kClusterMaxRanks) {
        ctx.cur_ctrl.body.pf_dp.vl_cnt[dp_rank] = cnt;
        for (int k = 0; k < cnt; ++k) arena->dp_pf_vl_spans[dp_rank][k] = spans[size_t(k)];
    }
}
void ClusterScheduler::set_rpc_vl_meta(const std::vector<VlPrefixSpan>* spans, int dp_rank) {
    if (dp_rank >= kClusterMaxRanks) return;
    const int cnt = (spans && !spans->empty()) ? std::min<int>(int(spans->size()), kClusterMaxRpcVlSpans) : 0;
    if (dp_rank < 0) ctx.cur_ctrl.body.pf_slice.vl_span_cnt = cnt;
    else ctx.cur_ctrl.body.pf_dp.vl_cnt[dp_rank] = cnt;
    for (int k = 0; k < cnt; ++k) {
        RpcVlSpan rs{};
        rs.start_pos = (*spans)[size_t(k)].start_pos;
        rs.n_tokens = (*spans)[size_t(k)].n_tokens;
        std::memcpy(rs.sha256, (*spans)[size_t(k)].sha256.data(), 32u);
        if (dp_rank < 0) arena->pf_vl_spans[k] = rs;
        else arena->dp_pf_vl_spans[dp_rank][k] = rs;
    }
}
void ClusterScheduler::charge_pf_stolen(uint64_t us, const ClusterRequestState* exclude_req) {
    if (us == 0 || active_count <= 0) return;
    for (int rr = 0; rr < sched_world; ++rr) {
        for (int ss = 0; ss < slots_per_rank; ++ss) {
            auto& sq = slots[rr][ss];
            if (sq && !sq->prefilling && sq.get() != exclude_req) sq->record_prefill_stolen_us(us);
        }
    }
}
void ClusterScheduler::fill_guided_rpc_single(const std::shared_ptr<ClusterRequestState>& r_ptr,
                                           g2m::PrefillSlicePayload& pf) {
    if (!r_ptr) return;
    const size_t glen = std::min(r_ptr->guided_wire_spec.size(), kClusterMaxGuidedSpecBytes);
    pf.guided_len = int32_t(glen);
    pf.guided_bind = 1;
    pf.guided_need_tok0 = (glen > 0 && r_ptr->guided_need_tok0) ? 1 : 0;
    pf.guided_replay_start = guided_replay_start_for(r_ptr);
    if (glen > 0) std::memcpy(arena->pf_guided_spec, r_ptr->guided_wire_spec.data(), glen);
}
void ClusterScheduler::fill_guided_rpc_dp(const std::shared_ptr<ClusterRequestState>& r_ptr, int dp_rank,
                                       g2m::PrefillDpWavePayload& pf) {
    if (!r_ptr || dp_rank < 0 || dp_rank >= kClusterMaxRanks) return;
    const size_t glen = std::min(r_ptr->guided_wire_spec.size(), kClusterMaxGuidedSpecBytes);
    pf.guided_len[dp_rank] = int32_t(glen);
    pf.guided_need_tok0[dp_rank] = (glen > 0 && r_ptr->guided_need_tok0) ? 1 : 0;
    pf.guided_replay_start[dp_rank] = guided_replay_start_for(r_ptr);
    if (glen > 0) std::memcpy(arena->dp_pf_guided_spec[dp_rank], r_ptr->guided_wire_spec.data(), glen);
}
KvBudgetInfo ClusterScheduler::live_kv_budget() const {
    return backend.cluster_telemetry().kv_budget;
}

// ---- Token delivery -------------------------------------------------------------------------
namespace {
struct FirstTokStep {
    bool stop = false;
    bool done = false;
    const char* reason = nullptr;
};
// Shared first-token bookkeeping (timing/thinking state/CB probe) for the sync + async delivery paths.
FirstTokStep first_tok_commit(ClusterScheduler& core, const std::shared_ptr<ClusterRequestState>& req, int32_t next_tok) {
    constexpr auto rel = std::memory_order_relaxed;
    if (req->oom_preempt_count == 0) req->finalize_first_token_timing(std::chrono::steady_clock::now());
    req->pos = int(req->prompt_ids.size());
    req->in_thinking = req->enable_thinking && !(core.think_end_id >= 0 && next_tok == core.think_end_id);
    if ((!req->ignore_eos && core.is_stop_tok(next_tok)) || req->cancelled.load(std::memory_order_acquire)) {
        return FirstTokStep{true, false, "stop"};
    }
    req->gen_count = int(req->oom_emitted_watermark) + 1;
    req->emitted_tokens.push_back(next_tok);
    req->oom_emitted_watermark = std::max(req->oom_emitted_watermark, size_t(req->gen_count));
    req->last_tok = next_tok;
    if (core.ctx.cb_cfg.enabled) req->cb_tokens.push_back(next_tok);
    if (core.prompt_lookup_enabled) {
        req->lookup.init(req->prompt_ids.data(), req->prompt_ids.size());
        req->lookup.append_one(next_tok);
        core.enqueue_super_lookup_prompt(req);
    }
    core.ctx.total_gen_tokens.fetch_add(1, rel);
    bool done = (req->gen_count >= req->max_tokens || req->pos + core.seq_guard_cfg >= core.gen_seq_cap);
    const char* reason = done ? "length" : nullptr;
    if (core.ctx.cb_cfg.enabled && !done) {
        const auto act_lg = req->cb.on_step_logits(req->gen_count, {});
        if (act_lg.halt) {
            core.ctx.cb_trips_total.fetch_add(1, rel);
            req->cb_tripped = true;
            done = true; reason = "stop";
        }
    }
    return FirstTokStep{false, done, reason};
}
}  // namespace

bool ClusterScheduler::deliver_first_token(int r, int s, int32_t next_tok, float next_lp, bool defer_free) {
    auto& req = slots[r][s];
    const FirstTokStep o = first_tok_commit(*this, req, next_tok);
    if (o.stop) req->push_token(-1, true, o.reason);
    else req->push_token(next_tok, o.done, o.reason, next_lp);
    if (o.stop || o.done) {
        if (defer_free) return true;
        free_slot(r, s, /*allow_post_decode=*/false);
    }
    return false;
}

void ClusterScheduler::queue_delivery(const std::shared_ptr<ClusterRequestState>& req, const int32_t* toks,
                                   const float* lps, int n, bool done, const char* reason) {
    ClusterPendingDelivery d;
    d.req = req;
    d.n = n;
    for (int i = 0; i < n; ++i) {
        d.toks[i] = toks[i];
        d.lps[i] = lps ? lps[i] : 0.0f;
    }
    d.done = done;
    d.reason = reason;
    round_deliveries.push_back(std::move(d));
}

bool ClusterScheduler::deliver_first_token_async(int r, int s, int32_t next_tok, float next_lp, bool defer_free) {
    auto req = slots[r][s];
    const FirstTokStep o = first_tok_commit(*this, req, next_tok);
    if (o.stop) queue_delivery(req, nullptr, nullptr, 0, true, o.reason);
    else queue_delivery(req, &next_tok, &next_lp, 1, o.done, o.reason);
    if (o.stop || o.done) {
        if (defer_free) return true;
        free_slot(r, s, /*allow_post_decode=*/false);
    }
    return false;
}

void ClusterScheduler::deliver_burst(int r, int s, const int32_t* toks, const float* lps, int n_emit, bool spec_step) {
    constexpr auto rel = std::memory_order_relaxed;
    auto req = slots[r][s];
    if (!req) return;
    if (spec_step) {
        ctx.total_spec_tokens.fetch_add(uint64_t(n_emit), rel);
        ctx.total_spec_slot_steps.fetch_add(1, rel);
        if (use_spec && n_emit > 0) {
            req->ema_acc = (req->spec_rounds == 0) ? double(n_emit) : (0.8 * req->ema_acc + 0.2 * double(n_emit));
            req->spec_rounds += 1;
            if (n_emit <= 1) {
                req->low_acc_streak += 1;
            } else {
                req->low_acc_streak = 0; req->spec_paused = false; req->pause_steps_left = 0;
            }
            if (adaptive_spec && !req->spec_paused && req->spec_rounds >= 6 &&
                req->ema_acc < kAdaptiveSpecThresh && req->low_acc_streak >= 3) {
                req->spec_paused = true;
                req->pause_steps_left = kAdaptiveProbeSteps;
            }
        }
    } else if (req->spec_paused) {
        // Periodic re-probe (Hard No-Go #14 compliant: NEVER permanently clamp/lock out a stream!)
        if (--req->pause_steps_left <= 0) {
            req->spec_paused = false; req->low_acc_streak = 0;
            req->ema_acc = std::max(req->ema_acc, 2.2);
        }
    }
    // Track exact committed tokens in HPU KV for Post-Decode Radix write-back:
    // anchor_tok (req->last_tok) was committed at pos0 and toks[0..n_emit-2] were ALREADY
    // committed into HPU KV/SWA by commit/decode_step regardless of mid-step cancel/EOS!
    if (n_emit > 0) {
        req->gen_committed.push_back(req->last_tok);
        for (int k = 0; k + 1 < n_emit; ++k) req->gen_committed.push_back(toks[k]);
    }
    const int seq_guard = use_spec ? 8 : 1;
    int32_t batch_toks[12];
    float batch_lps[12];
    int batch_n = 0;
    bool done = false;
    const char* reason = nullptr;
    for (int k = 0; k < n_emit; ++k) {
        const int32_t nt = toks[k];
        const float lp = lps ? lps[k] : 0.0f;
        req->pos += 1;
        if ((!req->ignore_eos && is_stop_tok(nt)) || req->cancelled.load(std::memory_order_acquire)) {
            done = true; reason = "stop";
            break;
        }
        batch_toks[batch_n] = nt;
        batch_lps[batch_n] = lp;
        ++batch_n;
        req->gen_count += 1;
        req->last_tok = nt;
        req->emitted_tokens.push_back(nt);
        req->oom_emitted_watermark = std::max(req->oom_emitted_watermark, size_t(req->gen_count));
        if (req->in_thinking && think_end_id >= 0 && nt == think_end_id) req->in_thinking = false;
        if (ctx.cb_cfg.enabled) {
            req->cb_tokens.push_back(nt);
            const auto act_lg = req->cb.on_step_logits(req->gen_count, {});
            const auto act_lp = act_lg.halt ? CircuitBreakerAction{} : req->cb.on_tokens(req->cb_tokens);
            if (act_lg.halt || act_lp.halt) {
                ctx.cb_trips_total.fetch_add(1, rel);
                req->cb_tripped = true; done = true; reason = "stop";
                break;
            }
            if (act_lp.nudge) {
                ctx.cb_nudges_total.fetch_add(1, rel);
                req->sp.temperature = std::max(req->sp.temperature, 0.7f);
                req->sp.repetition_penalty = std::max(req->sp.repetition_penalty, 1.15f);
            }
        }
        if (req->gen_count >= req->max_tokens || req->pos + seq_guard >= gen_seq_cap) {
            done = true; reason = "length";
            break;
        }
    }
    if (batch_n > 0) {
        if (prompt_lookup_enabled) req->lookup.append(batch_toks, size_t(batch_n));
        ctx.total_gen_tokens.fetch_add(uint64_t(batch_n), rel);
        rank_kv_tokens[r] += int64_t(batch_n);
        req->kv_tokens_accounted += int64_t(batch_n);
    }
    if (batch_n > 0 || done) queue_delivery(req, batch_toks, batch_lps, batch_n, done, reason);
    // Mid-decode snapshots run ONCE per step after flush_deliveries() in run_dp_decode_step / run_c1_decode_step.
    if (done) free_slot(r, s, /*allow_post_decode=*/(!req->cancelled.load(std::memory_order_acquire) ||
                                                     req->stop_keep_cache.load(std::memory_order_relaxed)));
}

void ClusterScheduler::abort_pending_on_shutdown() {
    // L6 Graceful Teardown: abort & wake any remaining active/queued requests so HTTP handlers drain cleanly.
    auto abort_req_cleanup = [&](std::shared_ptr<ClusterRequestState>& req) {
        if (!req) return;
        if ((req->prefix_lease_id != 0 || req->prefix_pin_id != 0) && radix_dir) {
            std::vector<PrefixRadixDir::EvictedSlot> lease_ev;
            if (req->prefix_lease_id != 0) {
                radix_dir->release_lease(req->prefix_lease_id, &lease_ev);
                req->prefix_lease_id = 0;
            }
            if (req->prefix_pin_id != 0) {
                (void)radix_dir->release_pin(req->prefix_pin_owner_id, req->prefix_pin_id, &lease_ev);
                req->prefix_pin_id = 0; req->prefix_pin_owner_id = 0;
            }
        }
        req->cancelled.store(true, std::memory_order_release);
        req->push_token(-1, /*done=*/true, "abort");
        req->release_vl_shm();
        req->release_vl_deferred_raw();
        req.reset();
    };
    for (int r = 0; r < sched_world; ++r) {
        for (int s = 0; s < slots_per_rank; ++s) {
            if (slots[r][s] && r == 0) backend.clear_local_guided_slot(s);
            abort_req_cleanup(slots[r][s]);
        }
    }
    for (int rr = 0; rr < sched_world; ++rr) {
        if (active_prefills[size_t(rr)]) {
            abort_req_cleanup(active_prefills[size_t(rr)]->req);
            active_prefills[size_t(rr)].reset();
        }
    }
    ctx.prefilling_requests_gauge.store(0, std::memory_order_relaxed);
    ctx.active_prefill_tokens_done_gauge.store(0, std::memory_order_relaxed);
    ctx.active_prefill_tokens_total_gauge.store(0, std::memory_order_relaxed);
    {
        std::lock_guard lk(ctx.q_mu);
        while (!ctx.pending_q.empty()) {
            auto req = std::move(ctx.pending_q.front());
            ctx.pending_q.pop_front();
            abort_req_cleanup(req);
        }
        ctx.pending_gauge.store(0, std::memory_order_relaxed);
        ctx.fe_counters.clear_active_work_if_idle();
    }
    super_lookup_pool.stop();
    ctx.active_gauge.store(0, std::memory_order_relaxed);
}

}  // namespace g2m
