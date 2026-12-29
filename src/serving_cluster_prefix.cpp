// SPDX-License-Identifier: Apache-2.0
// ClusterScheduler module: Radix prefix pins, snapshot save (sync + async), WAR-ordered local
// eviction drain and mid-decode auto-snapshots. Phase 2 Layer-2 StepFrame control-plane wired:
// zero `CMD_*` / `rpc->cmd` tokens; every dispatch goes through begin_frame() + submit_frame().
#include "serving_cluster_core.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace g2m {

// ---------------------------------------------------------------------------
// Shared /dev/shm PrefixShmPool reclaims blocks directly on Rank 0; no worker RPC needed.
// ---------------------------------------------------------------------------

void ClusterScheduler::dispatch_local_evicts(const std::vector<PrefixRadixDir::EvictedSlot>& evs) {
    (void)evs;
}

// ---------------------------------------------------------------------------
// Prefix probe & save-point planning (pure readers, no dispatch).
// ---------------------------------------------------------------------------

int ClusterScheduler::probe_hit_len(const std::vector<int32_t>& prompt,
                                 const std::vector<VlPrefixSpan>* vl_spans) const {
    if (!pfx_enabled) return 0;
    const bool has_vl = (vl_spans && !vl_spans->empty());
    return radix_dir->probe_best_len(prompt, replay_tail, has_vl ? vl_spans : nullptr);
}

std::vector<ClusterSavePoint> ClusterScheduler::build_save_points(const std::vector<int32_t>& prompt,
                                                             int total, int start_off,
                                                             std::vector<int>* out_interior) const {
    std::vector<ClusterSavePoint> pts;
    if (out_interior) out_interior->clear();
    if (!pfx_enabled || total < 512) return pts;
    const int rt_tail = replay_tail;
    const int min_tail = (rt_tail > 0) ? rt_tail : 256;
    const int tail_start = (rt_tail > 0 && total > rt_tail) ? ((total - rt_tail) & ~1) : 0;
    const int replay_boundary = (tail_start > 0 && total >= 512) ? ((tail_start / 256) * 256) : 0;
    auto add_pre = [&](int p) {
        if (p > start_off && p >= 512 && p <= replay_boundary && (total - p) >= min_tail) {
            for (const auto& sp : pts)
                if (sp.len == p && !sp.full_40l) return;
            pts.push_back({p, false});
        }
    };
    auto push_interior = [&](int ip) {
        if (ip <= replay_boundary && (total - ip) >= min_tail &&
            !radix_dir->has_resident_ckpt(prompt.data(), ip, false)) {
            if (out_interior) out_interior->push_back(ip);
        }
    };
    // Keep pf2048(sp4) 8192-token macro chunks AND sp4_overshoot 100% unsplit on long prompts!
    // Adaptive stride (8K <=16K, 16K <=64K, 32K <=256K, 64K >256K) + boundary last_8k keeps cold-miss
    // overhead < 1% across 64K-1M while capturing interior {2048,4096,6144} on the first 8K chunk!
    if (replay_boundary >= 8192 || (start_off == 0 && total >= 8192)) {
        const int sp4_base = g2m::sp4_align_base(start_off);
        int p = sp4_base + 8192;
        int last_p = 0;
        while (p <= replay_boundary) {
            add_pre(p);
            last_p = p;
            const int step = (p < 16384) ? 8192
                           : (p < 65536) ? 16384
                           : (p < 262144) ? 32768
                                          : 65536;
            p += step;
        }
        if (replay_boundary >= sp4_base + 8192) {
            const int last_8k = sp4_base + ((replay_boundary - sp4_base) / 8192) * 8192;
            if (last_8k >= 8192 && last_8k > last_p &&
                ((total - last_8k) <= 4096 || (last_8k - last_p) >= 16384)) {
                add_pre(last_8k);
            }
        }
        if (start_off == 0 && radix_dir) {
            for (int ip : {2048, 4096, 6144}) push_interior(ip);
        }
    } else if (replay_boundary >= 4096 || (tp4 && start_off == 0 && total >= 4096)) {
        if (start_off == 0) {
            add_pre(4096);
            add_pre(6144);
            if (radix_dir) {
                for (int ip : {512, 1024, 2048}) push_interior(ip);
            }
        } else {
            const int sp4_base = g2m::sp4_align_base(start_off);
            add_pre(sp4_base + 4096);
            add_pre(sp4_base + 6144);
        }
        if (!tp4 && replay_boundary >= 512) add_pre(replay_boundary);
    } else if (tp4 && start_off == 0 && total >= 2048) {
        // Under TP4-Dense, minimum SP4 macro is pf512(sp4) = 2048 tokens; avoid emitting
        // sub-2048 save points (512/1024/1792) that shatter SP4 into non-SP4 pf256 chunks.
        add_pre(2048);
    } else {
        for (int p : {512, 1024, 2048}) add_pre(p);
        if (replay_boundary >= 512) add_pre(replay_boundary);
    }
    std::sort(pts.begin(), pts.end(), [](const ClusterSavePoint& a, const ClusterSavePoint& b) {
        return (a.len != b.len) ? (a.len < b.len) : (!a.full_40l && b.full_40l);
    });
    return pts;
}

// ---------------------------------------------------------------------------
// maybe_save_prefix: PrefixSave StepFrame dispatch + sync commit / async offload handoff.
// `save_mode` bit0 marks a post-decode write-back (counts `pfx_post_decode_saves_gauge`).
// `req_id` / `req_ref` carry the owning request so the radix pin is renewed for both paths.
// ---------------------------------------------------------------------------

bool ClusterScheduler::maybe_save_prefix(int slot, int owner_rank, const int32_t* prompt, int P, int rmin,
                                      bool full_40l, bool is_post_decode,
                                      uint64_t* out_hash_h1, uint64_t* out_hash_h2,
                                      uint64_t* out_ckpt_id,
                                      const std::vector<VlPrefixSpan>* vl_spans,
                                      bool allow_async, bool is_think_save,
                                      const std::shared_ptr<ClusterRequestState>& async_req) {
    if (out_ckpt_id) *out_ckpt_id = 0ull;
    const uint64_t req_id = async_req ? async_req->id : 0ull;
    const auto& req_ref = async_req;
    if (!pfx_enabled || !prompt || P < PrefixKvLayout::kBlockTokens) return false;
    if (full_40l ? ((P & 1) != 0) : ((P % PrefixKvLayout::kBlockTokens) != 0)) return false;
    const bool has_vl = (vl_spans && !vl_spans->empty());
    if (!radix_dir) return false;
    auto plan = radix_dir->prepare_save(prompt, P, rmin, full_40l, has_vl ? vl_spans : nullptr);
    if (!plan.evicted_slots.empty()) dispatch_local_evicts(plan.evicted_slots);
    if (!plan.should_save) {
        sync_radix_gauges();
        return false;
    }
    // Guard arena->pf_tokens / pf_vl_spans: NEVER overwrite while any active_prefills[r] holds
    // a different prompt with staged tokens.
    bool have_toks = false;
    int32_t vl_cnt = 0;
    if (!any_active_prefill()) {
        if (P <= int(kClusterMaxRpcTokens)) {
            std::memcpy(arena->pf_tokens, prompt, size_t(P) * sizeof(int32_t));
            set_rpc_vl_meta(has_vl ? vl_spans : nullptr);
            vl_cnt = has_vl ? int32_t(std::min<size_t>(vl_spans->size(), kClusterMaxRpcVlSpans)) : 0;
            have_toks = true;
        }
    } else {
        for (int rr = 0; rr < sched_world; ++rr) {
            const auto& apx = active_prefills[size_t(rr)];
            if (apx && prompt == apx->req->prompt_ids.data() && !apx->rpc_tokens_dirty &&
                apx->total >= P) {
                vl_cnt = has_vl ? int32_t(std::min<size_t>(vl_spans->size(), kClusterMaxRpcVlSpans)) : 0;
                have_toks = true;
                break;
            }
        }
    }
    try {
        g2m::StepFrameControl& fc = begin_frame(g2m::StepFrameKind::PrefixSave);
        fc.body.prefix.use_radix = 1;
        fc.body.prefix.shm_share = 1;
        fc.body.prefix.has_tokens = have_toks ? 1 : 0;
        fc.body.prefix.vl_span_cnt = vl_cnt;
        fc.body.prefix.owner_rank = owner_rank;
        fc.body.prefix.slot = slot;
        fc.body.prefix.len = P;
        fc.body.prefix.replay_min_pos = rmin;
        fc.body.prefix.full_40l = full_40l ? 1 : 0;
        fc.body.prefix.first_block = plan.first_new_block;
        fc.body.prefix.num_blocks = plan.num_new_blocks;
        fc.body.prefix.ckpt_slot = plan.ckpt_slot;
        fc.body.prefix.ckpt_bytes = plan.ckpt_bytes;
        for (int k = 0; k < plan.num_new_blocks; ++k) {
            arena->pfx_block_slots[k] = plan.new_block_slots[size_t(k)];
        }
        submit_frame();
    } catch (...) {
        radix_dir->abort_save(plan);
        sync_radix_gauges();
        throw;
    }
    // 4C-Serve Item 4: offload heavy CPU checksum64 + NVMe L2 persistence + lookup hash off the
    // decode thread, while PrefixWarQueue pins the offload so no evict/recycle can race the reader.
    if (allow_async && async_snap_worker.running()) {
        AsyncSnapshotJob job;
        job.req_id = req_id;
        job.is_post_decode = is_post_decode;
        job.is_think_save = is_think_save;
        job.compute_lookup_hash = false;
        job.plan = std::move(plan);
        job.tokens = std::make_shared<std::vector<int32_t>>(prompt, prompt + P);
        if (has_vl) job.vl_spans = std::make_shared<std::vector<VlPrefixSpan>>(*vl_spans);
        if (req_ref && req_ref->canon_prefix_bindings) job.canon_bindings = req_ref->canon_prefix_bindings;
        job.full_chain_complete = radix_dir->capture_save_chain(
            job.plan, job.full_chain_block_slots, job.full_chain_block_keys, job.full_chain_block_salts);
        job.est_memory_bytes = uint64_t(P) * sizeof(int32_t) + job.plan.ckpt_bytes;
        const uint64_t ckpt_id = job.plan.ckpt_id;
        if (async_snap_worker.try_submit(std::move(job))) {
            const uint64_t gen = (owner_rank >= 0 && owner_rank < kClusterMaxRanks &&
                                  slot >= 0 && slot < kClusterMaxSlotsPerRank)
                                     ? slot_generation[owner_rank][slot]
                                     : 0ull;
            const uint64_t tid = (ckpt_id != 0ull)
                                     ? war_queue.begin_offload(owner_rank, slot, ckpt_id, gen)
                                     : 0ull;
            if (tid != 0ull) async_offload_tickets[ckpt_id] = tid;
            if (req_ref && req_ref->id != 0ull) async_pin_targets[req_ref->id] = req_ref;
            if (out_ckpt_id) *out_ckpt_id = ckpt_id;
            sync_radix_gauges();
            return true;
        }
        // Bounded host queue full: never leak SavePlan! Abort optional mid-decode think save or fall back sync.
        ctx.pfx_async_backpressure_drops.fetch_add(1, std::memory_order_relaxed);
        if (is_think_save) {
            radix_dir->abort_save(job.plan);
            sync_radix_gauges();
            return false;
        }
        plan = std::move(job.plan);
    }
    radix_dir->commit_save(plan, prompt,
                           (req_ref && req_ref->canon_prefix_bindings)
                               ? req_ref->canon_prefix_bindings.get()
                               : nullptr);
    if (out_hash_h1) *out_hash_h1 = 0ull;
    if (out_hash_h2) *out_hash_h2 = 0ull;
    if (out_ckpt_id) *out_ckpt_id = plan.ckpt_id;
    if (req_ref && !req_ref->cancelled.load(std::memory_order_acquire) && req_ref->kv_tokens_accounted > 0) {
        update_req_radix_pin(req_ref, plan.ckpt_id, /*running=*/true);
    }
    if (is_post_decode) ctx.pfx_post_decode_saves_gauge.fetch_add(1, std::memory_order_relaxed);
    if (is_think_save) ctx.pfx_think_saves_gauge.fetch_add(1, std::memory_order_relaxed);
    sync_radix_gauges();
    return true;
}

// ---------------------------------------------------------------------------
// Phase 6 W3.4 (Clean-Room H5): Owner-only pin acquisition / continues_pin inheritance helper.
// ---------------------------------------------------------------------------

void ClusterScheduler::update_req_radix_pin(const std::shared_ptr<ClusterRequestState>& req, uint64_t ckpt_id,
                                         bool running) {
    if (!req || !radix_dir || ckpt_id == 0ull) return;
    const uint64_t owner = (req->prefix_pin_owner_id != 0ull) ? req->prefix_pin_owner_id : req->id;
    if (owner == 0ull) return;
    if (req->prefix_pin_id != 0ull) {
        std::vector<PrefixRadixDir::EvictedSlot> inh_ev;
        const uint64_t inh = radix_dir->inherit_pin(
            owner, req->prefix_pin_id, ckpt_id, running, PrefixRadixDir::kTailSlackBlocks, &inh_ev);
        if (!inh_ev.empty()) dispatch_local_evicts(inh_ev);
        if (inh != 0ull) {
            req->prefix_pin_id = inh;
            req->prefix_pin_owner_id = owner;
            sync_radix_gauges();
            return;
        }
        std::vector<PrefixRadixDir::EvictedSlot> old_ev;
        (void)radix_dir->release_pin(owner, req->prefix_pin_id, &old_ev);
        req->prefix_pin_id = 0ull;
        if (!old_ev.empty()) dispatch_local_evicts(old_ev);
    }
    const uint64_t pid = radix_dir->acquire_pin(owner, ckpt_id, running);
    if (pid != 0ull) {
        req->prefix_pin_id = pid;
        req->prefix_pin_owner_id = owner;
    }
    sync_radix_gauges();
}

void ClusterScheduler::release_idle_radix_pins_for_waiting(bool force_unpin) {
    if (!radix_dir || !radix_dir->enabled()) return;
    if (!force_unpin) {
        const auto rs = radix_dir->stats();
        const bool byte_pressure =
            (rs.budget_bytes > 0ull) && (rs.used_bytes * 100ull >= rs.budget_bytes * 80ull);
        const bool block_pressure =
            (arena->pfx_pool_max_blocks > 0u) &&
            (rs.live_blocks * 100ull >= uint64_t(arena->pfx_pool_max_blocks) * 80ull);
        const bool ckpt_pressure =
            (arena->pfx_pool_max_ckpts > 0u) &&
            (rs.live_ckpts * 100ull >= uint64_t(arena->pfx_pool_max_ckpts) * 80ull);
        if (!byte_pressure && !block_pressure && !ckpt_pressure) return;
    }
    std::vector<PrefixRadixDir::EvictedSlot> pin_ev;
    if (radix_dir->unpin_idle_for_waiting(/*max_unpin=*/0u, &pin_ev) > 0u) {
        if (!pin_ev.empty()) dispatch_local_evicts(pin_ev);
        sync_radix_gauges();
    }
}

// ---------------------------------------------------------------------------
// drain_async_snapshots: commit/abort finalized async snapshots, complete the matching WAR-queue
// offload tickets and release every slot recycle that was deferred while an offload was in flight.
// ---------------------------------------------------------------------------

void ClusterScheduler::drain_async_snapshots(bool shutdown_mode) {
    if (!pfx_enabled || !radix_dir) return;
    std::vector<AsyncSnapshotJob> done = shutdown_mode
        ? async_snap_worker.drain_and_stop(/*abort_unstarted=*/true)
        : async_snap_worker.poll_completed();
    if (!done.empty()) {
        for (auto& j : done) {
            // WAR queue: the offload pin must be dropped for commit and abort alike.
            if (j.plan.ckpt_id != 0ull) {
                auto tit = async_offload_tickets.find(j.plan.ckpt_id);
                if (tit != async_offload_tickets.end()) {
                    (void)war_queue.complete_offload(tit->second);
                    async_offload_tickets.erase(tit);
                }
            }
            if (shutdown_mode || j.abort_only || !j.tokens) {
                radix_dir->abort_save(j.plan);
                async_snap_worker.record_aborted();
                ctx.pfx_async_aborts_total.fetch_add(1, std::memory_order_relaxed);
            } else {
                const bool disk_handled = j.disk_persisted_sync || j.disk_queued_async;
                radix_dir->commit_save_precomputed(
                    j.plan, j.tokens->data(),
                    j.has_precomputed_checksums ? &j.new_block_checksums : nullptr,
                    j.has_precomputed_checksums, j.ckpt_checksum,
                    j.full_chain_complete ? &j.full_chain_block_slots : nullptr,
                    disk_handled, j.disk_persisted_sync,
                    j.canon_bindings ? j.canon_bindings.get() : nullptr);
                async_snap_worker.record_committed();
                ctx.pfx_async_commits_total.fetch_add(1, std::memory_order_relaxed);
                if (j.is_post_decode) {
                    ctx.pfx_post_decode_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                }
                if (j.is_think_save) ctx.pfx_think_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                if (j.req_id != 0ull) {
                    auto it = async_pin_targets.find(j.req_id);
                    if (it != async_pin_targets.end()) {
                        if (auto req = it->second.lock()) {
                            if (j.has_lookup_hash) {
                                req->own_prefix_hash_h1 = j.lookup_hash.h1;
                                req->own_prefix_hash_h2 = j.lookup_hash.h2;
                            }
                            if (!req->cancelled.load(std::memory_order_acquire) &&
                                req->kv_tokens_accounted > 0) {
                                update_req_radix_pin(req, j.plan.ckpt_id, /*running=*/true);
                            }
                        } else {
                            async_pin_targets.erase(it);
                        }
                    }
                }
            }
        }
        if (shutdown_mode) async_pin_targets.clear();
        else if (async_pin_targets.size() > 256u) {
            for (auto it = async_pin_targets.begin(); it != async_pin_targets.end(); ) {
                if (it->second.expired()) it = async_pin_targets.erase(it);
                else ++it;
            }
        }
        sync_radix_gauges();
    }
    if (shutdown_mode) async_offload_tickets.clear();
    // Release any hard-release recycle that was deferred behind a now-finished offload, guarded by
    // slot_generation to prevent ABA against a newly admitted & parked subsequent occupant.
    const std::vector<g2m::PrefixWarQueue::SlotId> ready = war_queue.drain_ready_recycles();
    for (const g2m::PrefixWarQueue::SlotId& id : ready) {
        if (id.dp_rank < 0 || id.dp_rank >= sched_world) continue;
        if (id.slot < 0 || id.slot >= slots_per_rank) continue;
        if (id.generation != 0ull && id.generation != slot_generation[id.dp_rank][id.slot]) continue;
        if (slots[id.dp_rank][id.slot]) continue;  // already re-admitted to a live request
        if (!lazy_park_enabled) continue;
        const SlotPhase ph = lazy_parks[size_t(id.dp_rank)].phase(id.slot);
        if (ph == SlotPhase::Parked || ph == SlotPhase::ParkPending) {
            release_parked_slot_hard(id.dp_rank, id.slot, /*count_eviction=*/false);
        }
    }
}

void ClusterScheduler::run_mid_decode_snapshots() {
    if (!pfx_enabled || !radix_dir) return;
    int active_decode_slots = 0;
    for (int rr = 0; rr < sched_world; ++rr) {
        for (int ss = 0; ss < slots_per_rank; ++ss) {
            if (slots[rr][ss] && !slots[rr][ss]->prefilling) ++active_decode_slots;
        }
    }
    for (int r = 0; r < sched_world; ++r) {
        for (int s = 0; s < slots_per_rank; ++s) {
            const auto& req = slots[r][s];
            if (!req || req->prefilling || req->cb_tripped) continue;
            if (req->req_prompt_logprobs >= 0) continue;
            if (req->cancelled.load(std::memory_order_acquire)) continue;
            const int committed_len = int(req->prompt_ids.size()) + int(req->gen_committed.size());
            const int owner_r = r;

            // 1) `think_end` snapshot (scanned once per request via the per-slot cursor).
            if (think_end_id >= 0 && !req->think_end_saved) {
                ThinkScanCursor& cur = think_scan_[r][s];
                const size_t gen_sz = req->gen_committed.size();
                const bool same_req = (req->id != 0ull && cur.req_id == req->id);
                const size_t gi_start = same_req ? std::min(cur.scanned, gen_sz) : 0u;
                size_t hit_idx = gen_sz;
                for (size_t gi = gi_start; gi < gen_sz; ++gi) {
                    if (req->gen_committed[gi] == think_end_id) {
                        hit_idx = gi;
                        break;
                    }
                }
                cur.req_id = req->id;
                cur.scanned = gen_sz;
                if (hit_idx < gen_sz) {
                    req->think_end_saved = true;
                    if (!snap_policy.should_capture_think_snapshot(active_decode_slots)) {
                        ctx.pfx_think_deferred_total.fetch_add(1, std::memory_order_relaxed);
                    } else {
                        const int p_think = (int(req->prompt_ids.size()) + int(hit_idx)) & ~1;
                        const bool rmin_ok =
                            (req->replay_min_pos == 0) || ((p_think - req->replay_min_pos) >= 128);
                        const int swa_max_gap = ccaps.prefix_kv_layout.prefix_compact_swa
                                                    ? (PrefixKvLayout::kWinCap - PrefixKvLayout::kSwaActRows)
                                                    : 128;
                        if (p_think >= PrefixKvLayout::kBlockTokens && p_think > req->last_saved_pfx_len &&
                            p_think <= committed_len && (committed_len - p_think) <= swa_max_gap && rmin_ok) {
                            std::vector<int32_t> full_toks;
                            full_toks.reserve(size_t(p_think));
                            const size_t p_n = std::min<size_t>(req->prompt_ids.size(), size_t(p_think));
                            full_toks.insert(full_toks.end(), req->prompt_ids.begin(),
                                             req->prompt_ids.begin() + ptrdiff_t(p_n));
                            const size_t g_need = size_t(p_think) - full_toks.size();
                            if (g_need > 0) {
                                full_toks.insert(full_toks.end(), req->gen_committed.begin(),
                                                 req->gen_committed.begin() + ptrdiff_t(g_need));
                            }
                            if (maybe_save_prefix(
                                    s, owner_r, full_toks.data(), p_think, req->replay_min_pos,
                                    /*full_40l=*/true, /*is_post_decode=*/false,
                                    nullptr, nullptr, nullptr,
                                    req->vl_prefix_spans.empty() ? nullptr : &req->vl_prefix_spans,
                                    /*allow_async=*/snap_policy.async_finalize,
                                    /*is_think_save=*/true, req)) {
                                req->last_saved_pfx_len = p_think;
                            }
                        }
                    }
                }
            }

            // 2) SWA wrap flush (single-shot per request).
            if (!req->swa_wrap_saved) {
                const int p_prompt = strict_prompt_save_pos(int(req->prompt_ids.size()));
                if (should_flush_prefix_before_swa_wrap(committed_len, p_prompt, req->last_saved_pfx_len)) {
                    req->swa_wrap_saved = true;
                    const bool rmin_ok =
                        (req->replay_min_pos == 0) || ((p_prompt - req->replay_min_pos) >= 128);
                    if (rmin_ok &&
                        snap_policy.should_capture_swa_wrap_snapshot(active_decode_slots, p_prompt) &&
                        maybe_save_prefix(s, owner_r, req->prompt_ids.data(), p_prompt,
                                          req->replay_min_pos, /*full_40l=*/true,
                                          /*is_post_decode=*/false, nullptr, nullptr, nullptr,
                                          req->vl_prefix_spans.empty() ? nullptr : &req->vl_prefix_spans,
                                          /*allow_async=*/snap_policy.async_finalize,
                                          /*is_think_save=*/false, req)) {
                        req->last_saved_pfx_len = p_prompt;
                    }
                }
            }
        }
    }
}

bool ClusterScheduler::prepare_req_vl_for_launch(const std::shared_ptr<ClusterRequestState>& req,
                                                 int32_t eff_hit_pos, int32_t replay_min_pos,
                                                 bool defer_release_raw,
                                                 bool* out_salt_mismatch) {
    if (out_salt_mismatch) *out_salt_mismatch = false;
    if (!req || req->vl_deferred_items.empty()) return true;
    auto cli = req->vl_client;
    if (!cli) {
        req->release_vl_deferred_raw();
        return true;
    }
    // In StepFrame semantics, `replay_min_pos` is YOCO's L21..L39 KV-valid lower bound
    // (w_min, e.g. 256 after an encoder-only 21L prefix chunk), NOT an input-embedding rewind target:
    // `apply_vl_embed_overwrite()` only consumes visual spans overlapping `[start_off, total)`.
    // Pass `embed_lo = eff_hit_pos` so cached historical images in `[w_min, eff_hit_pos)` are skipped.
    (void)replay_min_pos;
    const int32_t embed_lo = (eff_hit_pos > 0) ? eff_hit_pos : 0;
    auto mc = cli->meta_cache();
    bool salt_mismatch = false;
    bool had_salt_mismatch = false;
    int32_t active_hit = eff_hit_pos;
    int32_t active_embed_lo = embed_lo;
    for (;;) {
        std::vector<VisionSpanRange> ranges;
        ranges.reserve(req->vl_deferred_items.size());
        for (const auto& d : req->vl_deferred_items) {
            VisionSpanRange r;
            r.start_pos = d.start_pos;
            r.n_tokens = d.n_tokens;
            r.materialized = d.materialized;
            r.raw_available = !d.raw_bytes.empty();
            r.raw_bytes = d.raw_bytes.size();
            r.span_sha256 = d.span_sha256;
            ranges.push_back(r);
        }
        const auto plan = plan_vision_materialization(
            ranges, active_hit, active_embed_lo,
            cli->deferred_raw_budget().used_bytes(), req->vl_deferred_raw_bytes,
            req->vl_materialize_retries, salt_mismatch);
        if (plan.action == VisionMaterializeAction::FailClosedRetryExhausted) {
            req->release_vl_deferred_raw();
            req->push_error(500, "vision deferred materialization failed closed after retries");
            return false;
        }
        auto rebuild_rpc = [&](const std::vector<size_t>& idxs) {
            req->vl_rpc_spans.clear();
            for (size_t idx : idxs) {
                if (int(req->vl_rpc_spans.size()) >= kFrontendMaxRpcVlSpans) break;
                const auto& d = req->vl_deferred_items[idx];
                RpcVlSpan rs{};
                rs.start_pos = d.start_pos;
                rs.n_tokens = d.n_tokens;
                rs.n_bytes = uint64_t(d.n_tokens) * cli->hidden_dim() * 2ull;
                std::memcpy(rs.sha256, d.span_sha256.data(), 32u);
                if (d.materialized && !d.shm_path.empty()) {
                    std::snprintf(rs.shm_path, sizeof(rs.shm_path), "%s", d.shm_path.c_str());
                }
                req->vl_rpc_spans.push_back(rs);
            }
        };
        if (plan.action == VisionMaterializeAction::SkipAllCached) {
            cli->note_deferred_skip();
            rebuild_rpc(plan.rpc_span_indices);
            if (!defer_release_raw) req->release_vl_deferred_raw();
            if (out_salt_mismatch) *out_salt_mismatch = had_salt_mismatch;
            return true;
        }
        bool any_salt_bad = false;
        for (size_t idx : plan.materialize_indices) {
            auto& d = req->vl_deferred_items[idx];
            // P1-6: never re-encode already-materialized items (e.g. eagerly encoded spans whose raw_bytes is empty).
            if (d.materialized && !d.shm_path.empty()) continue;
            if (d.raw_bytes.empty()) {
                req->release_vl_deferred_raw();
                req->push_error(500, "vision deferred raw payload unavailable for materialization");
                return false;
            }
            VisionEncodedSpan sp;
            std::string verr, used_ep;
            int vcode = 500;
            if (!cli->encode_raw_image_inline(d.raw_bytes.data(), d.raw_bytes.size(),
                                              d.max_n_token, sp, verr, vcode, used_ep)) {
                req->release_vl_deferred_raw();
                req->push_error((vcode >= 400 && vcode < 600) ? vcode : 500,
                                "deferred vision encode failed: " + verr);
                return false;
            }
            std::array<uint8_t, 32> actual_sha{};
            std::memcpy(actual_sha.data(), sp.sha256, 32u);
            if (mc) {
                const auto key = mc->make_key(d.raw_sha256.data(), d.max_n_token, d.media_kind);
                if (!mc->verify_or_invalidate_salt(key, actual_sha)) any_salt_bad = true;
            }
            if (d.span_sha256 != actual_sha) {
                d.span_sha256 = actual_sha;
                for (auto& ps : req->vl_prefix_spans) {
                    if (ps.start_pos == d.start_pos && ps.n_tokens == d.n_tokens) {
                        ps.sha256 = actual_sha;
                    }
                }
                for (auto& pks : req->vl_parked_spans) {
                    if (pks.start_pos == d.start_pos && pks.n_tokens == d.n_tokens) {
                        std::memcpy(pks.sha256, actual_sha.data(), 32u);
                    }
                }
            }
            d.shm_path = sp.shm_path;
            d.used_endpoint = used_ep;
            d.materialized = true;
            req->vl_shm_released.store(false, std::memory_order_release);
            req->vl_shm_leases.emplace_back(used_ep, sp.shm_path);
            cli->note_deferred_materialize();
        }
        if (any_salt_bad) {
            had_salt_mismatch = true;
            // Rewind to pos 0 & retry ONLY if any deferred span is still unmaterialized.
            // Once all spans are materialized from pos 0, stale VisionMetaCache entries have
            // been invalidated and every span holds its fresh actual_sha + live shm_path.
            bool any_unmaterialized = false;
            for (const auto& d : req->vl_deferred_items) {
                if (!d.materialized) {
                    any_unmaterialized = true;
                    break;
                }
            }
            if (any_unmaterialized) {
                ++req->vl_materialize_retries;
                salt_mismatch = true;
                active_hit = 0;
                active_embed_lo = 0;
                continue;
            }
        }
        // P1-6: if any salt_mismatch occurred, the caller invalidates its pre-mismatch Radix/Parked hit
        // and may cold-prefill from pos 0. Ensure ALL spans in vl_deferred_items are emitted into
        // vl_rpc_spans — never truncate to the partial pre-mismatch active_hit > 0 tail when all
        // prefix spans were already materialized eagerly!
        std::vector<size_t> all_span_indices;
        const std::vector<size_t>* rpc_indices = &plan.rpc_span_indices;
        if (had_salt_mismatch && plan.rpc_span_indices.size() < req->vl_deferred_items.size()) {
            all_span_indices.resize(req->vl_deferred_items.size());
            for (size_t k = 0; k < req->vl_deferred_items.size(); ++k) all_span_indices[k] = k;
            rpc_indices = &all_span_indices;
        }
        if (rpc_indices->size() > size_t(kFrontendMaxRpcVlSpans)) {
            req->release_vl_deferred_raw();
            req->push_error(400, "tail visual span count exceeds RPC limit (64)");
            return false;
        }
        rebuild_rpc(*rpc_indices);
        if (!defer_release_raw) req->release_vl_deferred_raw();
        if (out_salt_mismatch) *out_salt_mismatch = had_salt_mismatch;
        return true;
    }
}

}  // namespace g2m
