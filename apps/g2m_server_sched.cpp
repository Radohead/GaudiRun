// g2m_server_sched.cpp: Continuous-batching scheduler loop, async token delivery + rolling ITL capture,
// and RPC dispatch helpers.
#include "g2m_server_state.hpp"
#include "g2m/serving_async_snapshot.hpp"
#include "g2m/serving_prefill_scheduler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <sys/mman.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace g2m {
namespace srv_detail {

void ServerRuntimeContext::flush_deliveries(std::vector<PendingDelivery>& batch) {
    if (batch.empty()) return;
    {
        std::lock_guard lk(deliv_mu);
        if (deliv_q.empty()) {
            deliv_q.swap(batch);
        } else {
            deliv_q.insert(deliv_q.end(),
                           std::make_move_iterator(batch.begin()),
                           std::make_move_iterator(batch.end()));
            batch.clear();
        }
    }
    deliv_cv.notify_one();
}

void ServerRuntimeContext::dispatch_cmd(uint32_t cmd) {
    const bool fr_on = flight_recorder.enabled();
    const bool is_dec_cmd = (cmd == CMD_DECODE_C1 || cmd == CMD_DECODE_DP ||
                             cmd == CMD_DSPARK_C1 || cmd == CMD_DSPARK_DP);
    const bool need_time = fr_on || is_dec_cmd;
    const auto t_fr0 = need_time ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    rpc->cmd = cmd;
    rpc->seq.fetch_add(1, std::memory_order_release);
    try {
        execute_rpc_command(engine, coord, 0, rpc, logits_tmp, slot_hist, pfx_store, pfx_pool, slots_per_rank, &guided_ctx);
    } catch (...) {
        coord.signal_error();
        throw;
    }
    coord.barrier();
    const uint64_t dt_us_64 = need_time
        ? uint64_t(std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::microseconds>(
              std::chrono::steady_clock::now() - t_fr0).count()))
        : 0ull;
    if (is_dec_cmd && !(cmd == CMD_DSPARK_DP && rpc->dp_all_prefill)) {
        total_decode_wall_us.fetch_add(dt_us_64, std::memory_order_relaxed);
    }
    if (engine.host_kv_offload_enabled() || engine.kv_paged_enabled()) {
        const HostKvStatsV2 cur = engine.host_kv_offload_enabled() ? engine.host_kv_stats_v2() : HostKvStatsV2{};
        const KvBudgetInfo cur_b = engine.kv_budget();
        if (is_dec_cmd && engine.host_kv_offload_enabled()) {
            uint64_t h = 0, m = 0;
            for (int s = 0; s < 4; ++s) {
                h += cur.by_src[s].unique_hits;
                m += cur.by_src[s].unique_misses;
            }
            const uint64_t dh = (h >= prev_bp_hits) ? (h - prev_bp_hits) : 0ull;
            const uint64_t dm = (m >= prev_bp_misses) ? (m - prev_bp_misses) : 0ull;
            const uint64_t dp = (cur.pdma_h2d_kv_us >= prev_bp_pdma_us) ? (cur.pdma_h2d_kv_us - prev_bp_pdma_us) : 0ull;
            prev_bp_hits = h;
            prev_bp_misses = m;
            prev_bp_pdma_us = cur.pdma_h2d_kv_us;
            if (dh + dm > 0 && dt_us_64 > 0) {
                const double step_miss = double(dm) / double(dh + dm);
                const double step_pcie = std::min(1.0, double(dp) / double(dt_us_64));
                pcie_bp.update(step_miss, step_pcie);
            } else {
                pcie_bp.update(0.0, 0.0);
            }
        }
        const Dsv41Engine::SharedIdxStats cur_sh = engine.shared_idx_stats();
        std::lock_guard lk(hk_stats_mu);
        hk_stats_snap = cur;
        kv_budget_snap = cur_b;
        shared_idx_snap = cur_sh;
    }
    if (fr_on) {
        const auto dt_us = uint32_t(dt_us_64);
        FlightKind fk = FlightKind::DecodeDp;
        uint16_t bs = 1;
        uint32_t ntok = 1;
        if (cmd == CMD_DSPARK_C1) { fk = FlightKind::SpecDecodeC1; ntok = 6; }
        else if (cmd == CMD_DSPARK_DP) {
            fk = FlightKind::SpecDecodeDp;
            bs = uint16_t(rpc->b_local);
            ntok = rpc->dp_f2_split ? 192u : (uint32_t(rpc->b_local) * uint32_t(k_fold_for_batch(rpc->b_local)));
        }
        else if (cmd == CMD_DECODE_C1) { fk = FlightKind::DecodeC1; ntok = 1; }
        else if (cmd == CMD_DECODE_DP) { fk = FlightKind::DecodeDp; bs = uint16_t(rpc->b_local); ntok = uint32_t(rpc->b_local); }
        else if (cmd == CMD_PREFILL_SINGLE || cmd == CMD_PREFILL_SLICE || cmd == CMD_PREFILL_DP) {
            fk = FlightKind::PrefillChunk;
            ntok = uint32_t(std::max(0, (cmd == CMD_PREFILL_SLICE) ? (rpc->pf_end_off - rpc->pf_start_off) : rpc->pf_n_tokens));
        }
        flight_recorder.set_code_pool_evictions(engine.code_pool_eviction_count());
        flight_recorder.record(fk, bs, ntok, dt_us, double(rt.code_pool_used_bytes()) / double(1ull << 20), 0u);
    }
}

std::vector<PerRankHbmTelemetry> ServerRuntimeContext::collect_per_rank_hbm() const {
    std::vector<PerRankHbmTelemetry> out;
    out.reserve(size_t(world_size));
    for (int r = 0; r < world_size && r < kMaxRanks; ++r) {
        PerRankHbmTelemetry item;
        item.rank = r;
        if (r == 0) {
            const auto hb = engine.hbm_breakdown();
            const auto kb = engine.kv_budget();
            item.valid = true;
            item.synapse_total_bytes = hb.synapse_total_bytes;
            item.synapse_free_bytes = hb.synapse_free_bytes;
            item.code_pool_used_bytes = hb.code_pool_used_bytes;
            item.code_pool_cap_bytes = hb.code_pool_cap_bytes;
            item.code_pool_evictions = engine.code_pool_eviction_count();
            item.kv_pool_total_frames = uint64_t(std::max(0, kb.total_frames));
            item.kv_pool_used_frames = uint64_t(std::max(0, kb.total_frames - kb.free_frames));
        } else {
            item.valid = (rpc->rank_telemetry_valid[r] != 0);
            item.synapse_total_bytes = rpc->rank_synapse_total_bytes[r];
            item.synapse_free_bytes = rpc->rank_synapse_free_bytes[r];
            item.code_pool_used_bytes = rpc->rank_code_pool_used[r];
            item.code_pool_cap_bytes = rpc->rank_code_pool_cap[r];
            item.code_pool_evictions = rpc->rank_code_pool_evictions[r];
            item.kv_pool_total_frames = rpc->rank_kv_pool_total_frames[r];
            item.kv_pool_used_frames = rpc->rank_kv_pool_used_frames[r];
        }
        out.push_back(item);
    }
    return out;
}

void run_delivery_loop(ServerRuntimeContext& ctx) {
    std::vector<PendingDelivery> local;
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

void run_scheduler_loop(ServerRuntimeContext& ctx) {
    const auto& args = ctx.args;
    const int world_size = ctx.world_size;
    const bool throughput_profile = ctx.throughput_profile;
    const int slots_per_rank = ctx.slots_per_rank;
    const int dummy_slot = ctx.dummy_slot;
    const int gen_seq_cap = ctx.gen_seq_cap;
    const int seq_guard_cfg = ctx.seq_guard_cfg;
    auto& engine = ctx.engine;
    auto& rt = ctx.rt;
    auto& rpc = ctx.rpc;
    const auto& tok = ctx.tok;
    auto& pfx_pool = ctx.pfx_pool;
    auto& guided_ctx = ctx.guided_ctx;
    const auto& pfx_shm_name = ctx.pfx_shm_name;
    auto& pfx_disk = ctx.pfx_disk;
    auto& radix_dir = ctx.radix_dir;
    const bool use_dspark = ctx.use_dspark;
    const auto smart_dyn_k_mode = ctx.smart_dyn_k_mode;
    const int32_t think_end_id = ctx.think_end_id;
    const int32_t bos_id = ctx.bos_id;
    const bool tp4 = ctx.tp4;
    const int tp_sz = ctx.tp_sz;
    const int sched_world = ctx.sched_world;
    const bool single_dp = ctx.single_dp;
    const int max_conc = ctx.max_conc;
    const int chunk_slice_toks = ctx.chunk_slice_toks;
    const int chunk_active_slice_toks = ctx.chunk_active_slice_toks;
    const int prefill_share_pct = ctx.prefill_share_pct;
    const int eff_coalesce_ms = ctx.eff_coalesce_ms;
    const bool allow_dp_prefill = ctx.allow_dp_prefill;
    const bool http_batch_prefill = ctx.http_batch_prefill;
    const bool mtp_varlen = ctx.mtp_varlen;
    const bool prompt_lookup_enabled = ctx.prompt_lookup_enabled;
    const bool c1_t12_enabled = ctx.c1_t12_enabled;
    const int c1_t12_max_pos = ctx.c1_t12_max_pos;
    const bool leviathan_draft = ctx.leviathan_draft;
    const bool adaptive_dspark = ctx.adaptive_dspark;
    constexpr bool pfx_radix_en = true;
    PrefixSnapshotPolicy snap_policy;
    snap_policy.async_finalize = args.prefix_async_snapshot;
    (void)PrefixSnapshotPolicy::parse_think_mode(args.prefix_think_snapshot, snap_policy.think_mode);
    snap_policy.post_decode_enabled = args.prefix_post_decode_snapshot;
    const bool pfx_post_decode_en = snap_policy.post_decode_enabled;
    constexpr bool pfx_shm_share_en = true;
    constexpr int chunk_decode_burst = 2;
    constexpr int chunk_decode_max_burst = 64;
    constexpr bool pfx_priority = true;
    constexpr size_t dp_pf_max_len = 2048u;
    PrefillSrptConfig srpt_cfg;
    srpt_cfg.bypass_max_delta = args.prefill_bypass_max_delta;
    srpt_cfg.aging_sec = double(args.prefill_aging_sec);
    srpt_cfg.max_bypasses_per_long = args.prefill_bypass_quota;
    srpt_cfg.overdue_slice_patience = 8;
    // Cap http_batch_prefill (6 tok/step) at 256 so 257..512-tok prompts stay on fast ~220ms MME prefill
    // while still batching #34-style d=131..256 continuations without stalling!
    const int batch_pf_max_len = std::clamp(srpt_cfg.bypass_max_delta, 128, 256);
    constexpr int lookup_c1_min_match = 5;
    constexpr int lookup_c1_greedy_min_match = 4;
    constexpr int lookup_dp_min_match = 6;
    constexpr int lookup_t12_min_match = 6;
    constexpr int lookup_t12_min_avail = 8;
    constexpr double adaptive_dspark_thresh = 1.35;
    constexpr int adaptive_probe_steps = 16;
    constexpr int ttft_direct_max = 4352;
    constexpr bool defer_pfx_save = true;
    (void)world_size; (void)throughput_profile; (void)rt; (void)tok; (void)pfx_disk; (void)single_dp; (void)guided_ctx;

    auto& q_mu = ctx.q_mu;
    auto& q_cv = ctx.q_cv;
    auto& pending_q = ctx.pending_q;
    auto& stop_sched = ctx.stop_sched;
    auto& active_gauge = ctx.active_gauge;
    auto& pending_gauge = ctx.pending_gauge;
    auto& active_kv_tokens_gauge = ctx.active_kv_tokens_gauge;
    auto& recent_gen_tps_bits = ctx.recent_gen_tps_bits;
    auto& last_decode_ns = ctx.last_decode_ns;
    auto& low_accept_gauge = ctx.low_accept_gauge;
    auto& spec_paused_gauge = ctx.spec_paused_gauge;
    auto& total_gen_tokens = ctx.total_gen_tokens;
    auto& total_decode_steps = ctx.total_decode_steps;
    auto& cl1_cur_bucket_gauge = ctx.cl1_cur_bucket_gauge;
    auto& cl1_scale_ups_total = ctx.cl1_scale_ups_total;
    auto& cl1_scale_downs_total = ctx.cl1_scale_downs_total;
    auto& cl1_fb128_steps_total = ctx.cl1_fb128_steps_total;
    auto& cl1_fb128_f2_steps_total = ctx.cl1_fb128_f2_steps_total;
    auto& cl1_fb96_steps_total = ctx.cl1_fb96_steps_total;
    auto& cl1_b16_steps_total = ctx.cl1_b16_steps_total;
    auto& total_dspark_tokens = ctx.total_dspark_tokens;
    auto& total_dspark_slot_steps = ctx.total_dspark_slot_steps;
    auto& dspark_acc_hist = ctx.dspark_acc_hist;
    auto& smart_dyn_k = ctx.smart_dyn_k;
    auto& smart_dyn_k_cur_gauge = ctx.smart_dyn_k_cur_gauge;
    auto& smart_dyn_k_k1_steps = ctx.smart_dyn_k_k1_steps;
    auto& smart_dyn_k_k2_steps = ctx.smart_dyn_k_k2_steps;
    auto& smart_dyn_k_k3_steps = ctx.smart_dyn_k_k3_steps;
    auto& smart_dyn_k_k4_steps = ctx.smart_dyn_k_k4_steps;
    auto& smart_dyn_k_k6_steps = ctx.smart_dyn_k_k6_steps;
    auto& smart_dyn_k_tree6_steps = ctx.smart_dyn_k_tree6_steps;
    auto& smart_dyn_k_transitions = ctx.smart_dyn_k_transitions;
    auto& smart_dyn_k_k1_probes = ctx.smart_dyn_k_k1_probes;
    auto& smart_dyn_k_k_sum = ctx.smart_dyn_k_k_sum;
    auto& smart_dyn_k_steps_total = ctx.smart_dyn_k_steps_total;
    auto& prompt_lookup_hits = ctx.prompt_lookup_hits;
    auto& prompt_lookup_t12_hits = ctx.prompt_lookup_t12_hits;
    auto& prompt_lookup_shared_hits = ctx.prompt_lookup_shared_hits;
    auto& prompt_lookup_tree_hits = ctx.prompt_lookup_tree_hits;
    auto& prompt_lookup_n8_hits = ctx.prompt_lookup_n8_hits;
    auto& prompt_lookup_n12_hits = ctx.prompt_lookup_n12_hits;
    auto& prompt_lookup_tokens_accepted = ctx.prompt_lookup_tokens_accepted;
    auto& c1_tree_steps = ctx.c1_tree_steps;
    auto& c1_tree_branch_b_wins = ctx.c1_tree_branch_b_wins;
    auto& c1_tree_n6_steps = ctx.c1_tree_n6_steps;
    auto& c1_tree_n8_steps = ctx.c1_tree_n8_steps;
    auto& c1_tree_n12_steps = ctx.c1_tree_n12_steps;
    auto& total_mtp_verify_tokens = ctx.total_mtp_verify_tokens;
    auto& total_mtp_verify_slots = ctx.total_mtp_verify_slots;
    auto& cb_trips_total = ctx.cb_trips_total;
    auto& cb_nudges_total = ctx.cb_nudges_total;
    auto& cb_cfg = ctx.cb_cfg;
    auto& pfx_entries_gauge = ctx.pfx_entries_gauge;
    auto& pfx_blocks_gauge = ctx.pfx_blocks_gauge;
    auto& pfx_block_bytes_gauge = ctx.pfx_block_bytes_gauge;
    auto& pfx_ckpt_bytes_gauge = ctx.pfx_ckpt_bytes_gauge;
    auto& pfx_used_bytes_gauge = ctx.pfx_used_bytes_gauge;
    auto& pfx_hits_gauge = ctx.pfx_hits_gauge;
    auto& pfx_misses_gauge = ctx.pfx_misses_gauge;
    auto& pfx_saved_toks_gauge = ctx.pfx_saved_toks_gauge;
    auto& pfx_prompt_toks_gauge = ctx.pfx_prompt_toks_gauge;
    auto& pfx_post_decode_saves_gauge = ctx.pfx_post_decode_saves_gauge;
    auto& pfx_interior_saves_gauge = ctx.pfx_interior_saves_gauge;
    auto& pfx_think_saves_gauge = ctx.pfx_think_saves_gauge;
    auto& pfx_think_deferred_total = ctx.pfx_think_deferred_total;
    auto& pfx_async_commits_total = ctx.pfx_async_commits_total;
    auto& pfx_async_aborts_total = ctx.pfx_async_aborts_total;
    auto& pfx_async_backpressure_drops = ctx.pfx_async_backpressure_drops;
    auto& pfx_cancel_saves_gauge = ctx.pfx_cancel_saves_gauge;
    auto& pfx_evictions_gauge = ctx.pfx_evictions_gauge;
    auto& pfx_disk_hits_gauge = ctx.pfx_disk_hits_gauge;
    auto& pfx_peer_mounted_gauge = ctx.pfx_peer_mounted_gauge;
    auto& pfx_peer_hits_gauge = ctx.pfx_peer_hits_gauge;
    auto& pfx_peer_misses_gauge = ctx.pfx_peer_misses_gauge;
    auto& pfx_peer_csum_rej_gauge = ctx.pfx_peer_csum_rej_gauge;
    auto& pfx_peer_gen_conf_gauge = ctx.pfx_peer_gen_conf_gauge;
    auto& pfx_peer_bytes_gauge = ctx.pfx_peer_bytes_gauge;
    auto& pfx_peer_last_copy_us_gauge = ctx.pfx_peer_last_copy_us_gauge;
    auto& pfx_peer_dead_recl_gauge = ctx.pfx_peer_dead_recl_gauge;
    auto& pfx_peer_last_recl_us_gauge = ctx.pfx_peer_last_recl_us_gauge;
    auto& pfx_last_restore_us_gauge = ctx.pfx_last_restore_us_gauge;
    auto& pfx_total_restore_us_gauge = ctx.pfx_total_restore_us_gauge;
    auto& pfx_restore_count_gauge = ctx.pfx_restore_count_gauge;
    auto& pfx_active_leases_gauge = ctx.pfx_active_leases_gauge;
    auto& pfx_leased_blocks_gauge = ctx.pfx_leased_blocks_gauge;
    auto& pfx_active_pins_gauge = ctx.pfx_active_pins_gauge;
    auto& pfx_skipped_waiting_unpins_gauge = ctx.pfx_skipped_waiting_unpins_gauge;
    auto& admit_4b_page_defers = ctx.admit_4b_page_defers;
    auto& admit_4b_host_defers = ctx.admit_4b_host_defers;
    auto& admit_4b_cl2_defers = ctx.admit_4b_cl2_defers;
    auto& park_parked_slots_gauge = ctx.park_parked_slots_gauge;
    auto& park_pending_slots_gauge = ctx.park_pending_slots_gauge;
    auto& park_resumes_total = ctx.park_resumes_total;
    auto& park_evictions_total = ctx.park_evictions_total;
    auto& park_compacts_total = ctx.park_compacts_total;
    auto& srpt_hol_bypasses_total = ctx.srpt_hol_bypasses_total;
    auto& srpt_overdue_promotions_total = ctx.srpt_overdue_promotions_total;
    auto& pcie_bp = ctx.pcie_bp;

    auto is_stop_tok = [&](int32_t nt) -> bool { return ctx.is_stop_tok(nt); };
    auto dispatch_cmd = [&](uint32_t cmd) { ctx.dispatch_cmd(cmd); };
    auto flush_deliveries = [&](std::vector<PendingDelivery>& batch) { ctx.flush_deliveries(batch); };

        std::shared_ptr<RequestState> slots[kMaxRanks][kMaxSlotsPerRank];
        bool reserved_mask[kMaxRanks][kMaxSlotsPerRank] = {};
        int rank_load[kMaxRanks] = {};
        int64_t rank_kv_tokens[kMaxRanks] = {};
        int active_count = 0;
        BucketHysteresis bucket_hyst;
        const int max_dp_bucket = (slots_per_rank <= 1) ? 1
                                : (slots_per_rank <= 2) ? 2
                                : (slots_per_rank <= 4) ? 4
                                : (slots_per_rank <= 8) ? 8
                                : (slots_per_rank <= 16) ? 16
                                : (slots_per_rank <= 32) ? 32 : 64;
        auto maybe_reset_cl1_idle = [&]() {
            if (active_count == 0 && bucket_hyst.cur_bucket != 1) {
                const int prev_b = bucket_hyst.cur_bucket;
                bucket_hyst.update(0, max_dp_bucket);
                cl1_cur_bucket_gauge.store(bucket_hyst.cur_bucket, std::memory_order_relaxed);
                if (prev_b >= 32) {
                    cl1_scale_downs_total.fetch_add(1, std::memory_order_relaxed);
                    std::fprintf(stderr, "[g2m][CL-1] bucket %d -> %d (idle reset, active=0)\n",
                                 prev_b, bucket_hyst.cur_bucket);
                }
            }
        };
        const int64_t hbm_kv_watermark =
            engine.host_kv_offload_enabled()
                ? (int64_t(engine.host_kv_hbm_rows()) * 2ll)
                : (int64_t(args.max_seq_len) * 3ll / 4ll);
        auto sync_kv_tokens_gauge = [&]() {
            int64_t sum = 0;
            for (int r = 0; r < sched_world; ++r) sum += std::max<int64_t>(0, rank_kv_tokens[r]);
            active_kv_tokens_gauge.store(sum, std::memory_order_relaxed);
        };
        auto record_decode_tps = [&](uint64_t d_toks, double dt_s) {
            if (d_toks == 0 || dt_s <= 1e-6) return;
            const double inst = double(d_toks) / dt_s;
            const uint64_t prev_bits = recent_gen_tps_bits.load(std::memory_order_relaxed);
            double prev = 0.0;
            std::memcpy(&prev, &prev_bits, sizeof(double));
            const double ema = (prev > 0.0) ? (0.8 * prev + 0.2 * inst) : inst;
            uint64_t next_bits = 0;
            std::memcpy(&next_bits, &ema, sizeof(double));
            recent_gen_tps_bits.store(next_bits, std::memory_order_relaxed);
            last_decode_ns.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                                 std::memory_order_relaxed);
        };

        const bool pfx_enabled = radix_dir.enabled();

        // Phase 6 W2.2 (Topic 1C): Bounded cross-slot read-only shared-prefix PromptLookup pool (<=4 prefixes).
        SharedPrefixLookupPool shared_lookup_pool(SharedPrefixLookupPool::kL3MaxEntries,
                                                  SharedPrefixLookupPool::kL3MinPrefixTokens);
        // Phase 6 W2.3 (Topic 5A): Cross-instance Peer-RO /dev/shm Radix Prefix Pool reader.
        PrefixPeerManager peer_mgr;
        if (pfx_radix_en && pfx_shm_share_en && pfx_pool.active()) {
            peer_mgr.init(engine.prefix_kv_layout(), pfx_shm_name, args.prefix_peer_shms, args.prefix_peer_auto);
        }
        // 4C-Serve Item 4: Bounded background worker offloading CPU checksum64 + NVMe L2 persistence off decode thread!
        AsyncPrefixSnapshotWorker async_snap_worker;
        std::unordered_map<uint64_t, std::weak_ptr<RequestState>> async_pin_targets;
        if (pfx_enabled && pfx_radix_en && pfx_shm_share_en && snap_policy.async_finalize) {
            async_snap_worker.start(engine.prefix_kv_layout(), &pfx_pool, &pfx_disk);
        }

        auto sync_peer_gauges = [&]() {
            if (!pfx_radix_en || !pfx_shm_share_en) return;
            const auto pst = peer_mgr.stats();
            pfx_peer_mounted_gauge.store(pst.peers_mounted, std::memory_order_relaxed);
            pfx_peer_hits_gauge.store(pst.peer_hits, std::memory_order_relaxed);
            pfx_peer_misses_gauge.store(pst.peer_misses, std::memory_order_relaxed);
            pfx_peer_csum_rej_gauge.store(pst.peer_checksum_rejects, std::memory_order_relaxed);
            pfx_peer_gen_conf_gauge.store(pst.peer_gen_conflicts, std::memory_order_relaxed);
            pfx_peer_bytes_gauge.store(pst.peer_bytes_copied, std::memory_order_relaxed);
            pfx_peer_last_copy_us_gauge.store(uint64_t(std::max(0.0, pst.last_restore_copy_ms * 1000.0)),
                                              std::memory_order_relaxed);
            pfx_peer_dead_recl_gauge.store(pfx_pool.dead_peer_leases_reclaimed(), std::memory_order_relaxed);
            pfx_peer_last_recl_us_gauge.store(uint64_t(std::max(0.0, pfx_pool.last_reclaim_us())),
                                              std::memory_order_relaxed);
        };

        auto sync_radix_gauges = [&]() {
            if (!pfx_radix_en) return;
            const auto st = radix_dir.stats();
            pfx_entries_gauge.store(int(st.live_ckpts), std::memory_order_relaxed);
            pfx_blocks_gauge.store(st.live_blocks, std::memory_order_relaxed);
            pfx_block_bytes_gauge.store(st.live_block_bytes, std::memory_order_relaxed);
            pfx_ckpt_bytes_gauge.store(st.live_ckpt_bytes, std::memory_order_relaxed);
            pfx_used_bytes_gauge.store(st.used_bytes, std::memory_order_relaxed);
            pfx_evictions_gauge.store(st.evictions, std::memory_order_relaxed);
            pfx_disk_hits_gauge.store(st.disk_hits, std::memory_order_relaxed);
            pfx_active_leases_gauge.store(st.active_leases, std::memory_order_relaxed);
            pfx_leased_blocks_gauge.store(st.leased_blocks, std::memory_order_relaxed);
            pfx_active_pins_gauge.store(st.active_pins, std::memory_order_relaxed);
            pfx_skipped_waiting_unpins_gauge.store(st.skipped_waiting_unpins, std::memory_order_relaxed);
            sync_peer_gauges();
        };
        sync_radix_gauges();

        struct SavePoint {
            int len = 0;
            bool full_40l = false;
        };
        struct ActivePrefill {
            int r = 0, s = 0;
            std::shared_ptr<RequestState> req;
            int initial_off = 0;
            int off = 0;
            int total = 0;
            int replay_min_pos = 0;
            bool need_reset = true;
            bool use_dummy = true;  // false for in-place ResumeParked (0 ms HBM reload, 0 handoff copy!)
            int bypasses_since_slice = 0;
            bool rpc_tokens_dirty = false;
            std::chrono::steady_clock::time_point started_at = std::chrono::steady_clock::now();
            std::vector<SavePoint> save_points;
            std::vector<int> interior_pos;
            std::vector<InteriorSwaCapture> pending_interior_caps;
        };
        std::unique_ptr<ActivePrefill> active_prefill;
        double last_prefill_slice_ms = 0.0;
        uint64_t promote_xfer_seq = 0;

        auto dispatch_local_evicts = [&](const std::vector<PrefixRadixDir::EvictedSlot>& evs) {
            if (evs.empty() || pfx_shm_share_en) return;
            size_t i = 0;
            while (i < evs.size()) {
                const int cnt = int(std::min<size_t>(512, evs.size() - i));
                rpc->pfx_use_radix = 1;
                rpc->pfx_shm_share = 0;
                rpc->pfx_evict_cnt = cnt;
                for (int k = 0; k < cnt; ++k) {
                    rpc->pfx_evict_is_ckpt[k] = evs[i + size_t(k)].is_ckpt ? 1 : 0;
                    rpc->pfx_evict_slots[k] = evs[i + size_t(k)].slot;
                }
                dispatch_cmd(CMD_PREFIX_EVICT);
                i += size_t(cnt);
            }
        };

        auto set_rpc_vl_spans = [&](const std::vector<RpcVlSpan>& spans) {
            const int cnt = std::min<int>(int(spans.size()), kMaxRpcVlSpans);
            rpc->pf_vl_span_cnt = cnt;
            for (int k = 0; k < cnt; ++k) rpc->pf_vl_spans[k] = spans[size_t(k)];
        };
        auto set_rpc_vl_meta = [&](const std::vector<VlPrefixSpan>* spans) {
            if (!spans || spans->empty()) {
                rpc->pf_vl_span_cnt = 0;
                return;
            }
            const int cnt = std::min<int>(int(spans->size()), kMaxRpcVlSpans);
            rpc->pf_vl_span_cnt = cnt;
            for (int k = 0; k < cnt; ++k) {
                RpcVlSpan rs{};
                rs.start_pos = (*spans)[size_t(k)].start_pos;
                rs.n_tokens = (*spans)[size_t(k)].n_tokens;
                rs.n_bytes = 0;
                std::memcpy(rs.sha256, (*spans)[size_t(k)].sha256.data(), 32u);
                rs.shm_path[0] = '\0';
                rpc->pf_vl_spans[k] = rs;
            }
        };

        auto probe_hit_len = [&](const std::vector<int32_t>& prompt,
                                 const std::vector<VlPrefixSpan>* vl_spans = nullptr) -> int {
            if (!pfx_enabled) return 0;
            const bool has_vl = (vl_spans && !vl_spans->empty());
            return radix_dir.probe_best_len(prompt, server_replay_tail(), has_vl ? vl_spans : nullptr);
        };

        auto maybe_save_prefix = [&](int slot, int owner_rank, const int32_t* prompt, int P, int rmin,
                                     bool full_40l, bool is_post_decode,
                                     uint64_t* out_hash_h1 = nullptr, uint64_t* out_hash_h2 = nullptr,
                                     uint64_t* out_ckpt_id = nullptr,
                                     const std::vector<VlPrefixSpan>* vl_spans = nullptr,
                                     bool allow_async = false, bool is_think_save = false,
                                     const std::shared_ptr<RequestState>& async_req = nullptr) -> bool {
            if (out_ckpt_id) *out_ckpt_id = 0ull;
            if (!pfx_enabled || !prompt || P < PrefixKvLayout::kBlockTokens) return false;
            if (full_40l ? ((P & 1) != 0) : ((P % PrefixKvLayout::kBlockTokens) != 0)) return false;
            const bool has_vl = (vl_spans && !vl_spans->empty());
            if (pfx_radix_en) {
                if (!pfx_shm_share_en && owner_rank >= 0) {
                    // Without /dev/shm sharing, only replicated slots (owner_rank == -1) can be snapshotted across all ranks
                    return false;
                }
                auto plan = radix_dir.prepare_save(prompt, P, rmin, full_40l, has_vl ? vl_spans : nullptr);
                if (!plan.evicted_slots.empty()) dispatch_local_evicts(plan.evicted_slots);
                if (!plan.should_save) {
                    sync_radix_gauges();
                    return false;
                }
                // Guard rpc->pf_tokens & rpc->pf_vl_spans: NEVER overwrite while active_prefill holds a different prompt!
                bool have_toks = false;
                if (!active_prefill) {
                    if (P <= int(kMaxRpcTokens)) {
                        std::memcpy(rpc->pf_tokens, prompt, size_t(P) * sizeof(int32_t));
                        rpc->pf_n_tokens = P;
                        set_rpc_vl_meta(has_vl ? vl_spans : nullptr);
                        have_toks = true;
                    }
                } else if (prompt == active_prefill->req->prompt_ids.data() && !active_prefill->rpc_tokens_dirty &&
                           rpc->pf_n_tokens >= P) {
                    have_toks = true;
                }
                rpc->pfx_use_radix = 1;
                rpc->pfx_shm_share = pfx_shm_share_en ? 1 : 0;
                rpc->pfx_has_tokens = have_toks ? 1 : 0;
                rpc->pfx_owner_rank = owner_rank;
                rpc->pfx_slot = slot;
                rpc->pfx_len = P;
                rpc->pfx_replay_min_pos = rmin;
                rpc->pfx_full_40l = full_40l ? 1 : 0;
                rpc->pfx_first_block = plan.first_new_block;
                rpc->pfx_num_blocks = plan.num_new_blocks;
                rpc->pfx_ckpt_slot = plan.ckpt_slot;
                rpc->pfx_ckpt_bytes = plan.ckpt_bytes;
                for (int k = 0; k < plan.num_new_blocks; ++k) {
                    rpc->pfx_block_slots[k] = plan.new_block_slots[size_t(k)];
                }
                try {
                    dispatch_cmd(CMD_PREFIX_SAVE);
                } catch (...) {
                    radix_dir.abort_save(plan);
                    sync_radix_gauges();
                    throw;
                }
                // 4C-Serve Item 4: Offload heavy CPU checksum64 + NVMe L2 persistence + lookup hash off decode thread!
                if (allow_async && async_snap_worker.running() && pfx_shm_share_en) {
                    AsyncSnapshotJob job;
                    job.req_id = async_req ? async_req->id : 0ull;
                    job.is_post_decode = is_post_decode;
                    job.is_think_save = is_think_save;
                    job.compute_lookup_hash =
                        prompt_lookup_enabled && P >= int(shared_lookup_pool.min_prefix_tokens());
                    job.plan = std::move(plan);
                    job.tokens = std::make_shared<std::vector<int32_t>>(prompt, prompt + P);
                    if (has_vl) job.vl_spans = std::make_shared<std::vector<VlPrefixSpan>>(*vl_spans);
                    job.full_chain_complete = radix_dir.capture_save_chain(
                        job.plan, job.full_chain_block_slots, job.full_chain_block_keys, job.full_chain_block_salts);
                    job.est_memory_bytes = uint64_t(P) * sizeof(int32_t) + job.plan.ckpt_bytes;
                    if (async_snap_worker.try_submit(std::move(job))) {
                        if (async_req && async_req->id != 0ull) async_pin_targets[async_req->id] = async_req;
                        sync_radix_gauges();
                        return true;
                    }
                    // Bounded host queue full: never leak SavePlan! Abort optional mid-decode think save or fall back sync.
                    pfx_async_backpressure_drops.fetch_add(1, std::memory_order_relaxed);
                    if (is_think_save) {
                        radix_dir.abort_save(job.plan);
                        sync_radix_gauges();
                        return false;
                    }
                    plan = std::move(job.plan);
                }
                radix_dir.commit_save(plan, prompt);
                if (out_ckpt_id) *out_ckpt_id = plan.ckpt_id;
                if (prompt_lookup_enabled && P >= int(shared_lookup_pool.min_prefix_tokens())) {
                    const PrefixHash128 ph = has_vl
                        ? PrefixHash128::advance_range(PrefixHash128::seed(), prompt, 0, P, vl_spans)
                        : PrefixHash128::advance(PrefixHash128::seed(), prompt, P);
                    shared_lookup_pool.register_prefix(ph.h1, ph.h2, prompt, size_t(P));
                    if (out_hash_h1) *out_hash_h1 = ph.h1;
                    if (out_hash_h2) *out_hash_h2 = ph.h2;
                }
                if (is_post_decode) pfx_post_decode_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                if (is_think_save) pfx_think_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                sync_radix_gauges();
                return true;
            }
            return false;
        };

        // Phase 6 W3.4 (Clean-Room H5): Owner-only pin acquisition / continues_pin inheritance helper.
        auto update_req_radix_pin = [&](const std::shared_ptr<RequestState>& req, uint64_t ckpt_id, bool running) {
            if (!req || !pfx_radix_en || ckpt_id == 0ull) return;
            const uint64_t owner = (req->prefix_pin_owner_id != 0ull) ? req->prefix_pin_owner_id : req->id;
            if (owner == 0ull) return;
            if (req->prefix_pin_id != 0ull) {
                std::vector<PrefixRadixDir::EvictedSlot> inh_ev;
                const uint64_t inh = radix_dir.inherit_pin(
                    owner, req->prefix_pin_id, ckpt_id, running, PrefixRadixDir::kTailSlackBlocks, &inh_ev);
                if (!inh_ev.empty()) dispatch_local_evicts(inh_ev);
                if (inh != 0ull) {
                    req->prefix_pin_id = inh;
                    req->prefix_pin_owner_id = owner;
                    sync_radix_gauges();
                    return;
                }
                std::vector<PrefixRadixDir::EvictedSlot> old_ev;
                radix_dir.release_pin(owner, req->prefix_pin_id, &old_ev);
                req->prefix_pin_id = 0ull;
                if (!old_ev.empty()) dispatch_local_evicts(old_ev);
            }
            const uint64_t pid = radix_dir.acquire_pin(owner, ckpt_id, running);
            if (pid != 0ull) {
                req->prefix_pin_id = pid;
                req->prefix_pin_owner_id = owner;
            }
            sync_radix_gauges();
        };
        auto release_idle_radix_pins_for_waiting = [&](bool force_unpin = false) {
            if (!pfx_radix_en || !radix_dir.enabled()) return;
            if (!force_unpin) {
                const auto rs = radix_dir.stats();
                const bool byte_pressure =
                    (rs.budget_bytes > 0ull) && (rs.used_bytes * 100ull >= rs.budget_bytes * 80ull);
                const bool block_pressure =
                    (rpc->pfx_pool_max_blocks > 0u) &&
                    (rs.live_blocks * 100ull >= uint64_t(rpc->pfx_pool_max_blocks) * 80ull);
                const bool ckpt_pressure =
                    (rpc->pfx_pool_max_ckpts > 0u) &&
                    (rs.live_ckpts * 100ull >= uint64_t(rpc->pfx_pool_max_ckpts) * 80ull);
                if (!byte_pressure && !block_pressure && !ckpt_pressure) return;
            }
            std::vector<PrefixRadixDir::EvictedSlot> pin_ev;
            if (radix_dir.unpin_idle_for_waiting(/*max_unpin=*/0u, &pin_ev) > 0u) {
                if (!pin_ev.empty()) dispatch_local_evicts(pin_ev);
                sync_radix_gauges();
            }
        };
        auto drain_async_snapshots = [&](bool shutdown_mode) {
            if (!pfx_enabled || !pfx_radix_en) return;
            std::vector<AsyncSnapshotJob> done = shutdown_mode
                ? async_snap_worker.drain_and_stop(/*abort_unstarted=*/true)
                : async_snap_worker.poll_completed();
            if (done.empty()) return;
            for (auto& j : done) {
                if (shutdown_mode || j.abort_only || !j.tokens) {
                    radix_dir.abort_save(j.plan);
                    async_snap_worker.record_aborted();
                    pfx_async_aborts_total.fetch_add(1, std::memory_order_relaxed);
                } else {
                    const bool disk_handled = j.disk_persisted_sync || j.disk_queued_async;
                    radix_dir.commit_save_precomputed(
                        j.plan, j.tokens->data(),
                        j.has_precomputed_checksums ? &j.new_block_checksums : nullptr,
                        j.has_precomputed_checksums, j.ckpt_checksum,
                        j.full_chain_complete ? &j.full_chain_block_slots : nullptr,
                        disk_handled, j.disk_persisted_sync);
                    async_snap_worker.record_committed();
                    pfx_async_commits_total.fetch_add(1, std::memory_order_relaxed);
                    if (j.is_post_decode) pfx_post_decode_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                    if (j.is_think_save) pfx_think_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                    if (prompt_lookup_enabled && j.has_lookup_hash &&
                        j.plan.prefix_len >= int(shared_lookup_pool.min_prefix_tokens())) {
                        shared_lookup_pool.register_prefix(
                            j.lookup_hash.h1, j.lookup_hash.h2, j.tokens->data(), size_t(j.plan.prefix_len));
                    }
                    if (j.req_id != 0ull) {
                        auto it = async_pin_targets.find(j.req_id);
                        if (it != async_pin_targets.end()) {
                            if (auto req = it->second.lock()) {
                                if (j.has_lookup_hash) {
                                    req->own_prefix_hash_h1 = j.lookup_hash.h1;
                                    req->own_prefix_hash_h2 = j.lookup_hash.h2;
                                }
                                if (!req->cancelled.load(std::memory_order_acquire) && req->kv_tokens_accounted > 0) {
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
        };

        // Phase 4A Wave 4 + Phase 6 W1.3: Per-rank Four-state Lazy Parking + Active/Parked compact partitioning
        // (supports both 4-card TP4 sched_world=1 and 8-card DP8 Form A sched_world=8!).
        // Active U ParkPending <= [0 .. A_eff-1], Parked <= [A_eff .. N-2]; NEVER moves active_prefill->s.
        const bool lazy_park_enabled = (slots_per_rank >= 1);
        std::array<LazyParkTable, kMaxRanks> lazy_parks;
        if (lazy_park_enabled) {
            for (int r = 0; r < sched_world; ++r) {
                lazy_parks[size_t(r)].init(slots_per_rank, throughput_profile);
            }
        }
        auto rank_admit_free_now = [&](int r) -> int {
            if (!engine.kv_paged_enabled()) return std::numeric_limits<int>::max() / 2;
            if (r < 0 || r >= sched_world) return engine.kv_budget().admission_free_pages;
            const int r0 = r * tp_sz;
            const int r1 = std::min(world_size, r0 + tp_sz);
            int mn = std::numeric_limits<int>::max() / 2;
            for (int wr = r0; wr < r1; ++wr) {
                const int v = (wr == 0) ? engine.kv_budget().admission_free_pages : int(rpc->rank_admit_free[wr]);
                if (v < mn) mn = v;
            }
            return mn;
        };
        auto rank_host_priv_now = [&](int r) -> uint64_t {
            if (!engine.host_kv_offload_enabled()) return 0ull;
            if (r < 0 || r >= sched_world) return engine.kv_budget().host_private_bytes;
            const int r0 = r * tp_sz;
            const int r1 = std::min(world_size, r0 + tp_sz);
            uint64_t mx = 0ull;
            for (int wr = r0; wr < r1; ++wr) {
                const uint64_t v = (wr == 0) ? engine.kv_budget().host_private_bytes : rpc->rank_host_priv[wr];
                if (v > mx) mx = v;
            }
            return mx;
        };
        auto mono_now_ns = []() -> uint64_t {
            return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
        };
        auto sync_park_gauges = [&]() {
            if (!lazy_park_enabled) return;
            uint64_t tot_parked = 0, tot_pending = 0;
            for (int r = 0; r < sched_world; ++r) {
                tot_parked += uint64_t(lazy_parks[size_t(r)].parked_count());
                tot_pending += uint64_t(lazy_parks[size_t(r)].park_pending_count());
            }
            park_parked_slots_gauge.store(tot_parked, std::memory_order_relaxed);
            park_pending_slots_gauge.store(tot_pending, std::memory_order_relaxed);
        };
        auto pinned_prefill_slot_for = [&](int r) -> int {
            return (lazy_park_enabled && active_prefill && active_prefill->r == r) ? active_prefill->s : -1;
        };
        auto release_parked_slot_hard = [&](int r, int s, bool count_eviction) {
            if (!lazy_park_enabled || r < 0 || r >= sched_world || s < 0 || s >= slots_per_rank) return;
            auto& lp = lazy_parks[size_t(r)];
            const auto& pm = lp.slot_meta(s);
            if (pm.phase == SlotPhase::Free || pm.phase == SlotPhase::Active) return;
            const uint64_t lease_id = pm.prefix_lease_id;
            const uint64_t pin_id = pm.prefix_pin_id;
            const uint64_t pin_owner = pm.prefix_pin_owner_id;
            if (engine.kv_paged_enabled() || engine.host_kv_offload_enabled() || lease_id != 0) {
                rpc->rel_target_rank = single_dp ? -1 : r;
                rpc->rel_slot = s;
                dispatch_cmd(CMD_SLOT_RELEASE);
            }
            if ((lease_id != 0 || pin_id != 0) && pfx_radix_en) {
                std::vector<PrefixRadixDir::EvictedSlot> lease_ev;
                if (lease_id != 0) radix_dir.release_lease(lease_id, &lease_ev);
                if (pin_id != 0) radix_dir.release_pin(pin_owner, pin_id, &lease_ev);
                if (!lease_ev.empty()) dispatch_local_evicts(lease_ev);
                sync_radix_gauges();
            }
            lp.mark_free(s);
            if (count_eviction) {
                park_evictions_total.fetch_add(1, std::memory_order_relaxed);
            }
            sync_park_gauges();
        };
        auto displace_parked_to_free = [&](int r, int src, int dst, uint64_t now_ns) {
            if (!lazy_park_enabled || r < 0 || r >= sched_world || src < 0 || dst < 0 || src == dst) return;
            rpc->move_target_rank = single_dp ? -1 : r;
            rpc->move_slot_a = src;
            rpc->move_slot_b = dst;
            rpc->move_swap_hist = 1;
            rpc->move_release_a = 1;
            rpc->move_dst_reserve_tokens = 0;
            dispatch_cmd(CMD_MOVE_SLOT);
            lazy_parks[size_t(r)].displace_to_free(src, dst, now_ns);
            park_compacts_total.fetch_add(1, std::memory_order_relaxed);
            sync_park_gauges();
        };
        auto run_lazy_park_compaction = [&](uint64_t now_ns, int pinned_r = -1, int pinned_s = -1,
                                            bool force_promote_pending = false,
                                            int* track_slot = nullptr) {
            if (!lazy_park_enabled) return;
            for (int r = 0; r < sched_world; ++r) {
                const int pinned = (pinned_r == r) ? pinned_s : pinned_prefill_slot_for(r);
                const auto moves = lazy_parks[size_t(r)].plan_compaction(now_ns, pinned, force_promote_pending);
                for (const auto& mv : moves) {
                    rpc->move_target_rank = single_dp ? -1 : r;
                    rpc->move_slot_a = mv.src;
                    rpc->move_slot_b = mv.dst;
                    rpc->move_swap_hist = 1;
                    rpc->move_release_a = mv.dst_was_free ? 1 : 0;
                    rpc->move_dst_reserve_tokens = 0;
                    dispatch_cmd(CMD_MOVE_SLOT);
                    std::swap(slots[r][mv.src], slots[r][mv.dst]);
                    std::swap(reserved_mask[r][mv.src], reserved_mask[r][mv.dst]);
                    if (track_slot && r == (pinned_r >= 0 ? pinned_r : 0)) {
                        if (*track_slot == mv.src) *track_slot = mv.dst;
                        else if (*track_slot == mv.dst) *track_slot = mv.src;
                    }
                    park_compacts_total.fetch_add(1, std::memory_order_relaxed);
                }
            }
            if (single_dp && active_count == 1 && slots[0][0] != nullptr) {
                slots[0][0]->c1_replicated = true;
            }
            sync_park_gauges();
        };
        auto tick_lazy_park = [&](uint64_t now_ns) {
            if (!lazy_park_enabled) return;
            run_lazy_park_compaction(now_ns);
            for (int r = 0; r < sched_world; ++r) {
                const int pinned = pinned_prefill_slot_for(r);
                const auto expired = lazy_parks[size_t(r)].expired_parked_slots(now_ns, pinned);
                for (int es : expired) {
                    release_parked_slot_hard(r, es, /*count_eviction=*/true);
                }
            }
        };
        // Phase 4A W4 (§0 #5) + Phase 6 W1.3: Per-rank proactive LRU reclaim across 4 dimensions
        // (slots / admission_pages / host_private_bytes / PrefillStage contiguous frames)
        // BEFORE 4b admission checks and BEFORE PrefillStage prefill launch!
        auto reclaim_parked_for = [&](int r, int need_slots, int need_pages, uint64_t need_host_bytes,
                                      int need_stage_frames, int batch_res_pages_cur,
                                      uint64_t active_est_priv_cur, uint64_t batch_est_priv_cur,
                                      int protect_slot = -1, bool stage_need_includes_pages = true) -> int {
            if (!lazy_park_enabled || r < 0 || r >= sched_world) return 0;
            const uint64_t now_ns = mono_now_ns();
            const int pinned = pinned_prefill_slot_for(r);
            const uint64_t priv_budget_b = engine.kv_budget().host_private_budget_bytes;
            int evicted = 0;
            for (;;) {
                const int cur_free_slots = lazy_parks[size_t(r)].free_count();
                const int cur_admit_free = engine.kv_paged_enabled()
                    ? std::max(0, rank_admit_free_now(r) - batch_res_pages_cur)
                    : std::numeric_limits<int>::max() / 2;
                const uint64_t cur_used_priv = std::max(rank_host_priv_now(r), active_est_priv_cur) + batch_est_priv_cur;
                const uint64_t cur_avail_host =
                    (engine.host_kv_offload_enabled() && priv_budget_b > 0)
                        ? ((priv_budget_b > cur_used_priv) ? (priv_budget_b - cur_used_priv) : 0ull)
                        : std::numeric_limits<uint64_t>::max() / 2;
                const int cur_stage_avail = (engine.kv_paged_enabled() && need_stage_frames > 0)
                    ? std::max(0, cur_admit_free - (stage_need_includes_pages ? need_pages : 0))
                    : std::numeric_limits<int>::max() / 2;
                if (!LazyParkTable::has_reclaim_deficit(cur_free_slots, cur_admit_free, cur_avail_host, cur_stage_avail,
                                                        need_slots, engine.kv_paged_enabled() ? need_pages : 0,
                                                        (engine.host_kv_offload_enabled() && priv_budget_b > 0)
                                                            ? need_host_bytes
                                                            : 0ull,
                                                        engine.kv_paged_enabled() ? need_stage_frames : 0)) {
                    break;
                }
                const int victim = lazy_parks[size_t(r)].pick_evict_victim(now_ns, protect_slot, pinned);
                if (victim < 0) break;
                release_parked_slot_hard(r, victim, /*count_eviction=*/true);
                ++evicted;
            }
            return evicted;
        };

        auto free_slot = [&](int r, int s, bool allow_post_decode, bool force_hard_release = false) {
            auto req = slots[r][s];
            const bool can_keep_cache =
                req && !force_hard_release && !req->cb_tripped &&
                (!req->cancelled.load(std::memory_order_acquire) ||
                 req->stop_keep_cache.load(std::memory_order_relaxed));
            if (req && !can_keep_cache && async_snap_worker.running()) {
                async_snap_worker.cancel_queued_for_req(req->id);
            }
            if (allow_post_decode && !force_hard_release && pfx_post_decode_en && pfx_radix_en && pfx_enabled &&
                req && req->req_prompt_logprobs < 0 && can_keep_cache &&
                !req->gen_committed.empty()) {
                const int committed_len = int(req->prompt_ids.size()) + int(req->gen_committed.size());
                const int P = committed_len & ~1;
                const bool rmin_ok = (req->replay_min_pos == 0) || ((P - req->replay_min_pos) >= 128);
                const bool rank_ok = pfx_shm_share_en || req->c1_replicated;
                if (P >= PrefixKvLayout::kBlockTokens && P > req->last_saved_pfx_len && rmin_ok && rank_ok) {
                    std::vector<int32_t> full_toks;
                    full_toks.reserve(size_t(P));
                    const size_t p_n = std::min<size_t>(req->prompt_ids.size(), size_t(P));
                    full_toks.insert(full_toks.end(), req->prompt_ids.begin(), req->prompt_ids.begin() + ptrdiff_t(p_n));
                    const size_t g_need = size_t(P) - full_toks.size();
                    if (g_need > 0) {
                        full_toks.insert(full_toks.end(), req->gen_committed.begin(),
                                         req->gen_committed.begin() + ptrdiff_t(g_need));
                    }
                    const int owner_r = (req->c1_replicated && !pfx_shm_share_en) ? -1 : r;
                    uint64_t post_cid = 0;
                    if (maybe_save_prefix(s, owner_r, full_toks.data(), P, req->replay_min_pos,
                                          /*full_40l=*/true, /*is_post_decode=*/true,
                                          nullptr, nullptr, &post_cid,
                                          req->vl_prefix_spans.empty() ? nullptr : &req->vl_prefix_spans,
                                          /*allow_async=*/snap_policy.async_finalize, /*is_think_save=*/false, req)) {
                        req->last_saved_pfx_len = P;
                        if (post_cid != 0) update_req_radix_pin(req, post_cid, /*running=*/true);
                        if (req->cancelled.load(std::memory_order_acquire)) {
                            pfx_cancel_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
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
                // On multi-DP (!single_dp), drop replicated slot-0 copies on peer DP groups when parking group 0's C1 stream!
                if (!single_dp && world_size > 1 && req->c1_replicated && r == 0 &&
                    (engine.kv_paged_enabled() || engine.host_kv_offload_enabled())) {
                    rpc->rel_target_rank = -2;
                    rpc->rel_slot = s;
                    dispatch_cmd(CMD_SLOT_RELEASE);
                }
                // Phase 4A W4 (CL-4 & §0 #5): Enter ParkPending instead of eager release; immediately shrink
                // HBM page reservation to actual committed_len so unmapped max_tokens pages return to pool!
                if (engine.kv_paged_enabled()) {
                    rpc->res_target_rank = single_dp ? -1 : r;
                    rpc->res_slot = s;
                    rpc->res_tokens = committed_len;
                    dispatch_cmd(CMD_KV_RESERVE);
                }
                ParkedSlotMeta pm;
                pm.committed_tokens.reserve(size_t(committed_len));
                pm.committed_tokens.insert(pm.committed_tokens.end(), req->prompt_ids.begin(), req->prompt_ids.end());
                pm.committed_tokens.insert(pm.committed_tokens.end(), req->gen_committed.begin(), req->gen_committed.end());
                pm.vl_spans = req->vl_parked_spans;
                pm.committed_len = committed_len;
                pm.replay_min_pos = req->replay_min_pos;
                pm.last_saved_pfx_len = req->last_saved_pfx_len;
                pm.pages_reserved = engine.kv_paged_enabled() ? KvGeometry::pages_for_tokens(committed_len) : 0;
                const int priv_toks = std::max(0, committed_len - req->cached_prompt_tokens.load(std::memory_order_relaxed));
                pm.est_private_bytes = uint64_t(priv_toks) * 720ull;
                pm.prefix_lease_id = req->prefix_lease_id;
                pm.prefix_pin_id = req->prefix_pin_id;
                pm.prefix_pin_owner_id = req->prefix_pin_owner_id;
                pm.c1_replicated = single_dp ? req->c1_replicated : false;
                if (pm.prefix_pin_id != 0 && pfx_radix_en) {
                    if (!radix_dir.set_pin_running(pm.prefix_pin_owner_id, pm.prefix_pin_id, /*is_running=*/false)) {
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
                        guided_ctx.clear_slot(s);
                    } else {
                        rpc->pf_target_rank = r;
                        rpc->pf_target_slot = s;
                        rpc->pf_reset_slot = 0;
                        rpc->pf_start_off = -1;
                        rpc->pf_n_tokens = 0;
                        rpc->pf_guided_bind = 1;
                        rpc->pf_guided_len = 0;
                        dispatch_cmd(CMD_SLOT_PREPARE);
                    }
                }
                sync_park_gauges();
            } else {
                // Phase 4A W3 (4e + paged idx_k + host_offload): Synchronous worker detach + page/host release BEFORE Rank-0 unlease/PUNCH_HOLE!
                if (engine.kv_paged_enabled() || engine.host_kv_offload_enabled() || (req && req->prefix_lease_id != 0) ||
                    (req && !req->guided_wire_spec.empty())) {
                    rpc->rel_target_rank = (single_dp || (req && req->c1_replicated)) ? -1 : r;
                    rpc->rel_slot = s;
                    dispatch_cmd(CMD_SLOT_RELEASE);
                    if (req) {
                        req->kv_reserved_pages = 0;
                        req->kv_reserved_tokens = 0;
                        req->kv_grow_defer_pos = 0;
                    }
                }
                if (req && (req->prefix_lease_id != 0 || req->prefix_pin_id != 0) && pfx_radix_en) {
                    std::vector<PrefixRadixDir::EvictedSlot> lease_ev;
                    if (req->prefix_lease_id != 0) {
                        radix_dir.release_lease(req->prefix_lease_id, &lease_ev);
                        req->prefix_lease_id = 0;
                    }
                    if (req->prefix_pin_id != 0) {
                        radix_dir.release_pin(req->prefix_pin_owner_id, req->prefix_pin_id, &lease_ev);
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
            slots[r][s].reset();
            --rank_load[r];
            --active_count;
            active_gauge.store(active_count, std::memory_order_relaxed);
        };

        auto find_best_free = [&](int& out_r, int& out_s, int64_t incoming_toks) -> bool {
            // DualPath (over_watermark, rank_load, rank_kv_tokens, rank) placement!
            // Preserves rank 0 slot 0 when completely idle for C1 fast path; balances KV tokens across ranks under load.
            auto slot_is_free = [&](int rr, int ss) -> bool {
                if (slots[rr][ss] || reserved_mask[rr][ss]) return false;
                if (lazy_park_enabled && lazy_parks[size_t(rr)].phase(ss) != SlotPhase::Free) return false;
                return true;
            };
            if (active_count == 0 && rank_load[0] == 0 && slot_is_free(0, 0)) {
                out_r = 0;
                out_s = 0;
                return true;
            }
            int best_r = -1, best_s = -1;
            int best_over = 2;
            int best_load = 1000000;
            int64_t best_kv = std::numeric_limits<int64_t>::max();
            for (int r = 0; r < sched_world; ++r) {
                if (rank_load[r] >= slots_per_rank) continue;
                int s_free = -1;
                for (int s = 0; s < slots_per_rank; ++s) {
                    if (slot_is_free(r, s)) { s_free = s; break; }
                }
                if (s_free < 0) continue;
                const int over = (hbm_kv_watermark > 0 && (rank_kv_tokens[r] + incoming_toks) > hbm_kv_watermark) ? 1 : 0;
                const bool better =
                    (best_r < 0) ||
                    (over < best_over) ||
                    (over == best_over && rank_load[r] < best_load) ||
                    (over == best_over && rank_load[r] == best_load && rank_kv_tokens[r] < best_kv);
                if (better) {
                    best_over = over;
                    best_load = rank_load[r];
                    best_kv = rank_kv_tokens[r];
                    best_r = r;
                    best_s = s_free;
                }
            }
            if (best_r < 0) return false;
            out_r = best_r;
            out_s = best_s;
            return true;
        };

        auto deliver_first_token = [&](int r, int s, int32_t next_tok, float next_lp,
                                       bool defer_free = false) -> bool {
            auto& req = slots[r][s];
            req->finalize_first_token_timing(std::chrono::steady_clock::now());
            req->pos = int(req->prompt_ids.size());
            if ((!req->ignore_eos && is_stop_tok(next_tok)) || req->cancelled.load(std::memory_order_acquire)) {
                req->push_token(-1, true, "stop");
                if (defer_free) return true;
                free_slot(r, s, /*allow_post_decode=*/false);
                return false;
            }
            req->gen_count = 1;
            req->last_tok = next_tok;
            if (cb_cfg.enabled) {
                req->cb_tokens.push_back(next_tok);
            }
            if (prompt_lookup_enabled) {
                req->lookup.init(req->prompt_ids.data(), req->prompt_ids.size());
                req->lookup.append_one(next_tok);
            }
            total_gen_tokens.fetch_add(1, std::memory_order_relaxed);
            bool done = (req->gen_count >= req->max_tokens || req->pos + seq_guard_cfg >= gen_seq_cap);
            const char* first_reason = done ? "length" : nullptr;
            if (cb_cfg.enabled && !done) {
                const auto act_lg = req->cb.on_step_logits(req->gen_count, {});
                if (act_lg.halt) {
                    cb_trips_total.fetch_add(1, std::memory_order_relaxed);
                    req->cb_tripped = true;
                    done = true;
                    first_reason = "stop";
                }
            }
            req->push_token(next_tok, done, first_reason, next_lp);
            if (done) {
                if (defer_free) return true;
                free_slot(r, s, /*allow_post_decode=*/false);
            }
            return false;
        };

        auto build_save_points = [&](const std::vector<int32_t>& prompt, int total, int start_off,
                                     std::vector<int>& out_interior) {
            std::vector<SavePoint> pts;
            out_interior.clear();
            if (!pfx_enabled || total < 512) return pts;
            const int replay_tail = server_replay_tail();
            const int min_tail = (replay_tail > 0) ? replay_tail : 256;
            const int tail_start = (replay_tail > 0 && total > replay_tail) ? ((total - replay_tail) & ~1) : 0;
            const int replay_boundary = (tail_start > 0 && total >= 512) ? ((tail_start / 256) * 256) : 0;
            auto add_pre = [&](int p) {
                if (p > start_off && p >= 512 && p <= replay_boundary && (total - p) >= min_tail) {
                    for (const auto& sp : pts)
                        if (sp.len == p && !sp.full_40l) return;
                    pts.push_back({p, false});
                }
            };
            // Keep pf2048(sp4) 8192-token macro chunks AND sp4_overshoot 100% unsplit on long prompts!
            // Adaptive stride (8K <=16K, 16K <=64K, 32K <=256K, 64K >256K) + boundary last_8k keeps cold-miss
            // overhead < 1% across 64K-1M while capturing interior {2048,4096,6144} on the first 8K chunk!
            if (replay_boundary >= 8192 || (start_off == 0 && total >= 8192)) {
                const int sp4_base = (start_off == 0) ? 0 : ((start_off + 255) & ~255);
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
                if (start_off == 0 && pfx_radix_en && pfx_shm_share_en) {
                    for (int ip : {2048, 4096, 6144}) {
                        if (ip <= replay_boundary && (total - ip) >= min_tail &&
                            !radix_dir.has_resident_ckpt(prompt.data(), ip, false)) {
                            out_interior.push_back(ip);
                        }
                    }
                }
            } else if (replay_boundary >= 4096 || (tp4 && start_off == 0 && total >= 4096)) {
                if (start_off == 0) {
                    add_pre(4096);
                    add_pre(6144);
                    if (pfx_radix_en && pfx_shm_share_en) {
                        for (int ip : {512, 1024, 2048}) {
                            if (ip <= replay_boundary && (total - ip) >= min_tail &&
                                !radix_dir.has_resident_ckpt(prompt.data(), ip, false)) {
                                out_interior.push_back(ip);
                            }
                        }
                    }
                } else {
                    for (int p : {4096, 6144}) add_pre(p);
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
            std::sort(pts.begin(), pts.end(), [](const SavePoint& a, const SavePoint& b) {
                return (a.len != b.len) ? (a.len < b.len) : (!a.full_40l && b.full_40l);
            });
            return pts;
        };

        for (;;) {
            // 1. Wait when completely idle (waking early for CL-4 100 ms grace or idle park TTL!)
            {
                std::unique_lock lk(q_mu);
                if (active_count == 0 && !active_prefill && pending_q.empty() && !stop_sched.load()) {
                    uint64_t next_dl = 0ull;
                    if (lazy_park_enabled) {
                        for (int r = 0; r < sched_world; ++r) {
                            const uint64_t dl = lazy_parks[size_t(r)].next_deadline_ns();
                            if (dl > 0ull && (next_dl == 0ull || dl < next_dl)) next_dl = dl;
                        }
                    }
                    if (next_dl > 0ull) {
                        const uint64_t now_ns = mono_now_ns();
                        if (next_dl > now_ns) {
                            const uint64_t wait_ns =
                                (pfx_radix_en && pfx_shm_share_en && pfx_pool.active())
                                    ? std::min<uint64_t>(next_dl - now_ns, 500ull * 1000000ull)
                                    : (next_dl - now_ns);
                            q_cv.wait_for(lk, std::chrono::nanoseconds(wait_ns),
                                          [&]() { return !pending_q.empty() || stop_sched.load(); });
                        }
                    } else if (pfx_radix_en && pfx_shm_share_en && pfx_pool.active()) {
                        q_cv.wait_for(lk, std::chrono::milliseconds(500),
                                      [&]() { return !pending_q.empty() || stop_sched.load(); });
                    } else {
                        q_cv.wait(lk, [&]() { return !pending_q.empty() || stop_sched.load(); });
                    }
                }
                if (stop_sched.load(std::memory_order_acquire)) {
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
                    break;
                }

                // Optional tiny coalescing window on idle->busy transition so concurrent bursts batch into DP prefill!
                if (active_count == 0 && !active_prefill && !pending_q.empty() && eff_coalesce_ms > 0) {
                    lk.unlock();
                    std::this_thread::sleep_for(std::chrono::milliseconds(eff_coalesce_ms));
                }
            }
            drain_async_snapshots(/*shutdown_mode=*/false);
            if (pfx_radix_en && pfx_shm_share_en && pfx_pool.active()) {
                const uint32_t recl = pfx_pool.reclaim_dead_peer_leases();
                peer_mgr.refresh_peers(/*force=*/false);
                if (recl > 0u || peer_mgr.stats().peers_mounted != pfx_peer_mounted_gauge.load(std::memory_order_relaxed)) {
                    sync_peer_gauges();
                }
            }
            if (lazy_park_enabled) {
                tick_lazy_park(mono_now_ns());
            }

            // 2. Admit & prefill waiting requests while free slots exist (FG3a starvation-free SRPT + LCP + DP prefill + Radix hit!)
            while (!active_prefill && !stop_sched.load(std::memory_order_acquire)) {
                const int avail = max_conc - active_count;
                if (avail <= 0) break;
                std::vector<std::shared_ptr<RequestState>> all_pending;
                {
                    std::lock_guard lk(q_mu);
                    if (pending_q.empty()) break;
                    all_pending.reserve(pending_q.size());
                    while (!pending_q.empty()) {
                        auto r = std::move(pending_q.front());
                        pending_q.pop_front();
                        if (!r->cancelled.load(std::memory_order_acquire)) {
                            all_pending.push_back(std::move(r));
                        }
                    }
                    pending_gauge.store(int(pending_q.size()), std::memory_order_relaxed);
                }
                if (all_pending.empty()) break;

                // FG3a Starvation-Free SRPT + bounded same-tier LCP clustering over the full pending queue:
                //   1. Overdue requests (waited >= prefill_aging_sec OR passed_over >= overdue_slice_patience) go FIFO first.
                //   2. Non-overdue requests order by shortest remaining uncached delta (respecting Parked + Radix hits).
                //   3. Remaining unselected requests keep exact passed_over accounting so no long request ever starves!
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
                    c.has_vl_spans = !r->vl_rpc_spans.empty() || !r->vl_prefix_spans.empty();
                    c.has_valid_cache_hit = (best_hit > 0);
                    c.fits_seq_cap = true;
                    c.admission_ok = true;
                    srpt_cands.push_back(c);
                }
                std::function<int(size_t, size_t)> lcp_fn = nullptr;
                if (pfx_priority && pfx_enabled && all_pending.size() > 2) {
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
                std::vector<std::shared_ptr<RequestState>> batch_admit;
                batch_admit.reserve(take);
                for (size_t k = 0; k < take; ++k) {
                    const size_t idx = srpt_ord[k];
                    admitted_mask[idx] = 1u;
                    auto& r = all_pending[idx];
                    if (cb_cfg.enabled) {
                        r->cb.init(cb_cfg, r->id);
                        r->cb_tokens.clear();
                    }
                    batch_admit.push_back(std::move(r));
                }
                bool pending_still_waiting = false;
                if (take < srpt_ord.size()) {
                    PrefillSrptPolicy::record_passed_over(passed_counts, enq_seqs, admitted_mask);
                    std::vector<std::shared_ptr<RequestState>> keep_waiting;
                    keep_waiting.reserve(srpt_ord.size() - take);
                    for (size_t k = take; k < srpt_ord.size(); ++k) {
                        const size_t idx = srpt_ord[k];
                        if (all_pending[idx]) {
                            all_pending[idx]->srpt_passed_over = passed_counts[idx];
                            keep_waiting.push_back(std::move(all_pending[idx]));
                        }
                    }
                    std::lock_guard lk(q_mu);
                    for (size_t k = keep_waiting.size(); k > 0; --k) {
                        pending_q.push_front(std::move(keep_waiting[k - 1]));
                    }
                    pending_gauge.store(int(pending_q.size()), std::memory_order_relaxed);
                    pending_still_waiting = !pending_q.empty();
                } else {
                    std::lock_guard lk(q_mu);
                    pending_gauge.store(int(pending_q.size()), std::memory_order_relaxed);
                    pending_still_waiting = !pending_q.empty();
                }
                if (pending_still_waiting) {
                    // W3.5 S7: Only unpin idle Radix sessions under real Radix capacity pressure (>=80%);
                    // routine slot-busy queuing with abundant free Radix space preserves session pins!
                    release_idle_radix_pins_for_waiting(/*force_unpin=*/false);
                }
                if (batch_admit.empty()) break;
                const size_t aged_cnt = std::min<size_t>(overdue_cnt, batch_admit.size());
                if (aged_cnt > 0) {
                    srpt_overdue_promotions_total.fetch_add(uint64_t(aged_cnt), std::memory_order_relaxed);
                }

                struct Placed {
                    int r = 0, s = 0;
                    std::shared_ptr<RequestState> req;
                    bool resumed_from_park = false;
                    bool resume_from_copy = false;
                    int resume_start_off = 0;
                    int resume_replay_min_pos = 0;
                    int resume_last_saved_pfx_len = 0;
                    ParkedSlotMeta saved_park_meta;
                };
                std::vector<Placed> placed;
                placed.reserve(batch_admit.size());
                std::vector<std::shared_ptr<RequestState>> deferred_4b;
                uint64_t active_est_priv_r[kMaxRanks]{};
                for (int ar = 0; ar < sched_world; ++ar) {
                    for (int as = 0; as < slots_per_rank; ++as) {
                        if (slots[ar][as]) active_est_priv_r[ar] += slots[ar][as]->kv_est_private_bytes;
                    }
                }
                uint64_t batch_est_priv_r[kMaxRanks]{};
                bool aged_blocked_pages = false;
                bool aged_blocked_host = false;
                const auto admit_now = std::chrono::steady_clock::now();
                const int dec_min_cap_cfg = engine.decode_linear_token_cap();
                auto pick_dp_rank = [&](int64_t inc_toks_in, int req_pages_in, uint64_t req_host_in,
                                        uint64_t priv_budget_in) -> int {
                    if (sched_world <= 1) return 0;
                    if (active_count == 0 && rank_load[0] == 0 && slots[0][0] == nullptr && !reserved_mask[0][0]) {
                        return 0;
                    }
                    int best_r = -1;
                    int best_fit = -1;
                    int best_over = 2;
                    int best_load = 1000000;
                    int64_t best_kv = std::numeric_limits<int64_t>::max();
                    for (int rr = 0; rr < sched_world; ++rr) {
                        if (rank_load[rr] >= slots_per_rank) continue;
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
                        const bool pg_ok = !engine.kv_paged_enabled() ||
                                           (rank_admit_free_now(rr) + park_pages >= req_pages_in);
                        const uint64_t base_p = std::max(rank_host_priv_now(rr), active_est_priv_r[rr]);
                        const uint64_t eff_p = (base_p > park_priv) ? (base_p - park_priv) : 0ull;
                        const bool h_ok = !engine.host_kv_offload_enabled() || priv_budget_in == 0 ||
                                          (eff_p + batch_est_priv_r[rr] + req_host_in <= priv_budget_in);
                        const int fit = (pg_ok && h_ok) ? 1 : 0;
                        const int over = (hbm_kv_watermark > 0 && (rank_kv_tokens[rr] + inc_toks_in) > hbm_kv_watermark) ? 1 : 0;
                        const bool better =
                            (best_r < 0) ||
                            (fit > best_fit) ||
                            (fit == best_fit && over < best_over) ||
                            (fit == best_fit && over == best_over && rank_load[rr] < best_load) ||
                            (fit == best_fit && over == best_over && rank_load[rr] == best_load && rank_kv_tokens[rr] < best_kv);
                        if (better) {
                            best_r = rr;
                            best_fit = fit;
                            best_over = over;
                            best_load = rank_load[rr];
                            best_kv = rank_kv_tokens[rr];
                        }
                    }
                    return best_r;
                };
                for (size_t bi = 0; bi < batch_admit.size(); ++bi) {
                    auto& req = batch_admit[bi];
                    const bool is_aged = (bi < aged_cnt);
                    const int64_t inc_toks = int64_t(req->prompt_ids.size());
                    const int target_total = DecodeReservePolicy::target_total_tokens(
                        int(req->prompt_ids.size()), req->max_tokens, gen_seq_cap);
                    KvBudgetInfo live_b = engine.kv_budget();
                    const int est_total = DecodeReservePolicy::initial_reserve_tokens(
                        int(req->prompt_ids.size()), req->max_tokens, gen_seq_cap,
                        engine.kv_paged_enabled() ? live_b.total_frames : 0);
                    const int need_pages = KvGeometry::pages_for_tokens(est_total);
                    const int hit_len = (req->req_prompt_logprobs < 0 && pfx_enabled && pfx_radix_en && pfx_shm_share_en)
                                            ? probe_hit_len(req->prompt_ids,
                                                            req->vl_prefix_spans.empty() ? nullptr : &req->vl_prefix_spans)
                                            : 0;
                    const int priv_toks = std::max(0, est_total - hit_len);
                    const uint64_t est_priv_b = uint64_t(priv_toks) * 720ull;  // 2.5 rows/tok * 288 B/row
                    const bool is_first_when_idle = (active_count == 0 && placed.empty());

                    // Fail-closed guard: reject ONLY if prompt + 1 token physically exceeds the entire page pool
                    // (never falsely reject max_tokens=262144 when prompt + elastic decode headroom fits!).
                    if (engine.kv_paged_enabled() && live_b.total_frames > 0 && est_total <= 0) {
                        req->push_token(-1, true, "length");
                        continue;
                    }

                    // Anti-starvation barrier: if an aged (>= 15s) request is waiting for pages or host budget,
                    // do not let fresh requests behind it consume capacity and starve it indefinitely.
                    if (!is_aged && (aged_blocked_pages || aged_blocked_host)) {
                        if (aged_blocked_pages) admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
                        else admit_4b_host_defers.fetch_add(1, std::memory_order_relaxed);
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
                        single_dp, engine.host_kv_offload_enabled(), pm.found,
                        int(req->prompt_ids.size()), pm.resume_pos, hit_len,
                        engine.decode_linear_token_cap(), PrefixKvLayout::kBlockTokens);
                    const bool use_park_resume = pm.found && (pm.resume_pos >= hit_len) && !avoid_multi_dp_park;
                    bool has_peer_park_match = false;
                    if (use_park_resume) {
                        for (size_t bj = bi + 1; bj < batch_admit.size(); ++bj) {
                            const auto* bj_vl = batch_admit[bj]->vl_parked_spans.empty() ? nullptr : &batch_admit[bj]->vl_parked_spans;
                            if (batch_admit[bj]->req_prompt_logprobs < 0 &&
                                lazy_parks[size_t(pm_r)].match_slot(pm.slot, batch_admit[bj]->prompt_ids,
                                                                    pinned_prefill_slot_for(pm_r), bj_vl).found) {
                                has_peer_park_match = true;
                                break;
                            }
                        }
                    }

                    int target_r = use_park_resume ? pm_r : pick_dp_rank(inc_toks, need_pages, est_priv_b, live_b.host_private_budget_bytes);
                    if (target_r < 0) {
                        for (size_t k = bi; k < batch_admit.size(); ++k) {
                            deferred_4b.push_back(std::move(batch_admit[k]));
                        }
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
                            delta_pages = std::max(0, need_pages - lazy_parks[size_t(target_r)].slot_meta(pm.slot).pages_reserved);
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
                        engine.kv_paged_enabled() && engine.host_kv_offload_enabled() && live_b.stage_max_seq > 0 &&
                        BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
                            eff_start_off, new_pf_toks, dec_min_cap_cfg, live_b.stage_max_seq);
                    const int need_stage_frames =
                        want_stage ? KvGeometry::stage_frames_for(int(req->prompt_ids.size())) : 0;

                    // Phase 4A W4 (§0 #5) + W1.3: Per-rank proactive LRU reclaim BEFORE 4b admission checks so Parked
                    // slots NEVER cause false 4b defers or silent borrow_stage() denials!
                    if (lazy_park_enabled) {
                        const int ev_cnt = reclaim_parked_for(
                            target_r, need_slots_req, delta_pages, delta_host_bytes, need_stage_frames,
                            /*batch_res_pages_cur=*/0, active_est_priv_r[target_r], batch_est_priv_r[target_r],
                            protect_slot, /*stage_need_includes_pages=*/true);
                        if (ev_cnt > 0) live_b = engine.kv_budget();
                        // If multi-way fork cannot fit a 2nd slot / duplicate pages / host budget, fall back to
                        // 0-slot in-place ResumeParked rather than starving/deadlocking peers behind an aged barrier!
                        if (use_park_resume && has_peer_park_match) {
                            const bool fork_no_slot = (lazy_parks[size_t(target_r)].free_count() < 1);
                            const bool fork_no_pages =
                                engine.kv_paged_enabled() && !is_first_when_idle && (rank_admit_free_now(target_r) < delta_pages);
                            const uint64_t base_priv_chk = std::max(rank_host_priv_now(target_r), active_est_priv_r[target_r]);
                            const bool fork_no_host =
                                engine.host_kv_offload_enabled() && !is_first_when_idle &&
                                live_b.host_private_budget_bytes > 0 &&
                                (base_priv_chk + batch_est_priv_r[target_r] + delta_host_bytes > live_b.host_private_budget_bytes);
                            if (fork_no_slot || fork_no_pages || fork_no_host) {
                                has_peer_park_match = false;
                                need_slots_req = 0;
                                delta_pages = std::max(0, need_pages - lazy_parks[size_t(target_r)].slot_meta(pm.slot).pages_reserved);
                                delta_host_bytes = uint64_t(std::max(0, est_total - pm.committed_len)) * 720ull;
                                const int ev_fb = reclaim_parked_for(
                                    target_r, need_slots_req, delta_pages, delta_host_bytes, need_stage_frames,
                                    /*batch_res_pages_cur=*/0, active_est_priv_r[target_r], batch_est_priv_r[target_r],
                                    protect_slot, /*stage_need_includes_pages=*/true);
                                if (ev_fb > 0) live_b = engine.kv_budget();
                            }
                        }
                    }

                    // 4b Dimension (b): Unified paged idx_k admission headroom check (per target rank!)
                    if (engine.kv_paged_enabled() && !is_first_when_idle) {
                        if (rank_admit_free_now(target_r) < delta_pages) {
                            if (is_aged) aged_blocked_pages = true;
                            admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
                            deferred_4b.push_back(std::move(req));
                            continue;
                        }
                    }
                    // 4b Dimension (c): Host private tail <= 24 GiB/rank budget (shared Radix blocks = 0 private bytes!)
                    if (engine.host_kv_offload_enabled() && !is_first_when_idle &&
                        live_b.host_private_budget_bytes > 0) {
                        const uint64_t base_priv_now = std::max(rank_host_priv_now(target_r), active_est_priv_r[target_r]);
                        if (base_priv_now + batch_est_priv_r[target_r] + delta_host_bytes > live_b.host_private_budget_bytes) {
                            if (is_aged) aged_blocked_host = true;
                            admit_4b_host_defers.fetch_add(1, std::memory_order_relaxed);
                            deferred_4b.push_back(std::move(req));
                            continue;
                        }
                    }
                    // 4b Dimension (d): CL-2 Schmitt dual-threshold PCIe backpressure (bound unified with SRPT aging_sec)
                    if (engine.host_kv_offload_enabled() && !is_first_when_idle) {
                        const double waited_s = std::chrono::duration<double>(admit_now - req->t_enqueued).count();
                        const int cl2_toks = use_park_resume ? new_pf_toks : int(req->prompt_ids.size());
                        const double cl2_max_defer_s =
                            (srpt_cfg.aging_sec > 0.0) ? srpt_cfg.aging_sec : PcieBackpressureController::kMaxDeferSec;
                        if (pcie_bp.should_defer_long_request(cl2_toks, waited_s, cl2_max_defer_s)) {
                            admit_4b_cl2_defers.fetch_add(1, std::memory_order_relaxed);
                            deferred_4b.push_back(std::move(req));
                            continue;
                        }
                    }

                    // 4b Dimension (a): Slot placement (in-place ResumeParked, concurrent fork CMD_COPY_SLOT, or fresh)
                    if (use_park_resume && !has_peer_park_match) {
                        const int r = target_r;
                        const int s = pm.slot;
                        if (engine.kv_paged_enabled()) {
                            rpc->res_target_rank = single_dp ? -1 : r;
                            rpc->res_slot = s;
                            rpc->res_tokens = est_total;
                            dispatch_cmd(CMD_KV_RESERVE);
                            bool all_ok = true;
                            for (int wr = r * tp_sz; wr < std::min(world_size, (r + 1) * tp_sz); ++wr) {
                                if (!rpc->res_ok[wr]) { all_ok = false; break; }
                            }
                            if (!all_ok) {
                                // Restore shrunk reservation without destroying Parked KV!
                                rpc->res_target_rank = single_dp ? -1 : r;
                                rpc->res_slot = s;
                                rpc->res_tokens = pm.committed_len;
                                dispatch_cmd(CMD_KV_RESERVE);
                                if (is_first_when_idle) {
                                    req->push_token(-1, true, "length");
                                    continue;
                                }
                                if (is_aged) aged_blocked_pages = true;
                                admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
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
                        if (req->prefix_pin_id != 0 && pfx_radix_en) {
                            if (!radix_dir.set_pin_running(req->prefix_pin_owner_id, req->prefix_pin_id, /*is_running=*/true)) {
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
                        ++rank_load[r];
                        rank_kv_tokens[r] += inc_toks;
                        req->kv_tokens_accounted = inc_toks;
                        Placed pl_item;
                        pl_item.r = r;
                        pl_item.s = s;
                        pl_item.req = req;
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
                    } else if (!find_best_free(r, s, inc_toks)) {
                        for (size_t k = bi; k < batch_admit.size(); ++k) {
                            deferred_4b.push_back(std::move(batch_admit[k]));
                        }
                        break;
                    }
                    if (engine.kv_paged_enabled()) {
                        rpc->res_target_rank = single_dp ? -1 : r;
                        rpc->res_slot = s;
                        rpc->res_tokens = est_total;
                        dispatch_cmd(CMD_KV_RESERVE);
                        bool all_ok = true;
                        for (int wr = r * tp_sz; wr < std::min(world_size, (r + 1) * tp_sz); ++wr) {
                            if (!rpc->res_ok[wr]) { all_ok = false; break; }
                        }
                        if (!all_ok) {
                            // Roll back partial reservations cleanly before deferring (or rejecting if idle)!
                            rpc->rel_target_rank = single_dp ? -1 : r;
                            rpc->rel_slot = s;
                            dispatch_cmd(CMD_SLOT_RELEASE);
                            if (is_first_when_idle) {
                                req->push_token(-1, true, "length");
                                continue;
                            }
                            if (is_aged) aged_blocked_pages = true;
                            admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
                            deferred_4b.push_back(std::move(req));
                            continue;
                        }
                        req->kv_reserved_pages = need_pages;
                    }
                    req->kv_reserved_tokens = est_total;
                    req->kv_target_total_tokens = target_total;
                    Placed pl_item;
                    pl_item.r = r;
                    pl_item.s = s;
                    pl_item.req = req;
                    if (use_park_resume && has_peer_park_match && copy_src_slot >= 0) {
                        // Concurrent multi-way fork from Parked slot via live CMD_COPY_SLOT (leaves Parked intact for peers!)
                        const auto& src_meta = lazy_parks[size_t(r)].slot_meta(copy_src_slot);
                        const int src_rmin = src_meta.replay_min_pos;
                        const int src_saved = src_meta.last_saved_pfx_len;
                        rpc->copy_src_slot = copy_src_slot;
                        rpc->copy_dst_slot = s;
                        rpc->copy_target_rank = single_dp ? -1 : r;
                        rpc->copy_seq_len = pm.resume_pos;
                        dispatch_cmd(CMD_COPY_SLOT);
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
                    ++rank_load[r];
                    rank_kv_tokens[r] += inc_toks;
                    req->kv_tokens_accounted = inc_toks;
                    placed.push_back(std::move(pl_item));
                }
                if (!deferred_4b.empty()) {
                    // Phase 6 W3.4 (H5 skipped_waiting active unpin): release non-running Radix session pins
                    // whenever waiting requests are deferred due to slot/page/host pressure!
                    release_idle_radix_pins_for_waiting(/*force_unpin=*/true);
                    std::lock_guard lk(q_mu);
                    for (size_t k = deferred_4b.size(); k > 0; --k) {
                        pending_q.push_front(std::move(deferred_4b[k - 1]));
                    }
                    pending_gauge.store(int(pending_q.size()), std::memory_order_relaxed);
                }
                if (placed.empty()) break;

                // Keep Active U ParkPending compact in [0 .. A_eff-1] BEFORE launching prefill (e.g. pull resumed slot 15 -> 0!)
                if (lazy_park_enabled) {
                    const uint64_t comp_now = mono_now_ns();
                    for (int r = 0; r < sched_world; ++r) {
                        const auto moves = lazy_parks[size_t(r)].plan_compaction(
                            comp_now, pinned_prefill_slot_for(r), /*force_promote=*/false);
                        for (const auto& mv : moves) {
                            rpc->move_target_rank = single_dp ? -1 : r;
                            rpc->move_slot_a = mv.src;
                            rpc->move_slot_b = mv.dst;
                            rpc->move_swap_hist = 1;
                            rpc->move_release_a = mv.dst_was_free ? 1 : 0;
                            rpc->move_dst_reserve_tokens = 0;
                            dispatch_cmd(CMD_MOVE_SLOT);
                            std::swap(slots[r][mv.src], slots[r][mv.dst]);
                            std::swap(reserved_mask[r][mv.src], reserved_mask[r][mv.dst]);
                            for (auto& pl_ref : placed) {
                                if (pl_ref.r == r) {
                                    if (pl_ref.s == mv.src) pl_ref.s = mv.dst;
                                    else if (pl_ref.s == mv.dst) pl_ref.s = mv.src;
                                }
                            }
                            park_compacts_total.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    if (single_dp && active_count == 1 && slots[0][0] != nullptr) {
                        slots[0][0]->c1_replicated = true;
                    }
                    sync_park_gauges();
                }

                std::vector<uint8_t> done_pf(placed.size(), 0);
                // P8-3 + Plan 2 (2A guided + 2B Radix full_40l / ResumeParked short-tail): Unified Batched Prefill Queue
                if (http_batch_prefill && (active_count > 0 || placed.size() >= 2)) {
                    auto fill_guided_rpc = [&](const std::shared_ptr<RequestState>& r_ptr) {
                        const size_t glen = std::min(r_ptr->guided_wire_spec.size(), kMaxGuidedSpecBytes);
                        rpc->pf_guided_len = uint32_t(glen);
                        rpc->pf_guided_bind = 1;
                        rpc->pf_guided_need_tok0 = (glen > 0 && r_ptr->guided_need_tok0) ? 1 : 0;
                        if (glen > 0) std::memcpy(rpc->pf_guided_spec, r_ptr->guided_wire_spec.data(), glen);
                    };
                    bool any_admitted = false;
                    for (size_t i = 0; i < placed.size(); ++i) {
                        auto& pl = placed[i];
                        const size_t plen = pl.req->prompt_ids.size();
                        if (pl.req->req_prompt_logprobs >= 0) continue;
                        if (!pl.req->vl_rpc_spans.empty() || !pl.req->vl_prefix_spans.empty()) continue;  // Never route VL requests through DSpark batch prefill!
                        if (plen == 0) continue;
                        // Fail-closed seq cap & page reservation guard (prevents unreserved page crossing near 8192 boundary)
                        if (int(plen) + Dsv41Engine::kVerifyBlockK > gen_seq_cap) continue;
                        if (engine.kv_paged_enabled() &&
                            KvGeometry::pages_for_tokens(int(plen) + Dsv41Engine::kVerifyBlockK) > pl.req->kv_reserved_pages) {
                            continue;
                        }
                        if (pl.resumed_from_park) {
                            // Plan 2B: ResumeParked short-tail (in-place or multi-way CMD_COPY_SLOT fork)
                            const int start_off = pl.resume_start_off;
                            const int rmin = pl.resume_replay_min_pos;
                            const int delta = int(plen) - start_off;
                            if (start_off <= 0 || delta <= 0 || delta > batch_pf_max_len) continue;
                            if (rmin != 0 && (start_off - rmin) < 128) continue;
                            rpc->pf_target_rank = single_dp ? -1 : pl.r;
                            rpc->pf_target_slot = pl.s;
                            rpc->pf_reset_slot = 0;
                            rpc->pf_start_off = start_off;
                            rpc->pf_n_tokens = int32_t(plen);
                            std::memcpy(rpc->pf_tokens, pl.req->prompt_ids.data(), plen * sizeof(int32_t));
                            fill_guided_rpc(pl.req);
                            dispatch_cmd(CMD_SLOT_PREPARE);
                            done_pf[i] = 1;
                            reserved_mask[pl.r][pl.s] = false;
                            pl.req->prefilling = true;
                            pl.req->pf_off = start_off;
                            pl.req->pf_need_reset = false;
                            pl.req->pos = start_off;
                            pl.req->replay_min_pos = rmin;
                            pl.req->last_saved_pfx_len = pl.resume_last_saved_pfx_len;
                            pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
                            pl.req->cached_prompt_tokens.store(start_off, std::memory_order_relaxed);
                            pl.req->cache_source.store(uint8_t(PromptCacheSource::Parked), std::memory_order_relaxed);
                            pl.req->restore_us.store(0ull, std::memory_order_relaxed);
                            pl.req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                            pl.req->tail_prefill_us.store(0ull, std::memory_order_relaxed);
                            pl.req->prefill_stage_used.store(false, std::memory_order_relaxed);
                            pl.req->c1_replicated = false;
                            pl.saved_park_meta = ParkedSlotMeta{};
                            slots[pl.r][pl.s] = pl.req;
                            ++active_count;
                            any_admitted = true;
                            park_resumes_total.fetch_add(1, std::memory_order_relaxed);
                            if (pfx_enabled) {
                                pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                                pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                                pfx_saved_toks_gauge.fetch_add(uint64_t(start_off), std::memory_order_relaxed);
                                pfx_last_restore_us_gauge.store(0ull, std::memory_order_relaxed);
                                pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
                            }
                            continue;
                        }
                        const int hit_probe = probe_hit_len(pl.req->prompt_ids);
                        if (hit_probe > 0) {
                            // Plan 2B: Radix full_40l short-tail hit directly loaded into target slot pl.s
                            if (!pfx_enabled || !pfx_radix_en) continue;
                            PrefixRadixDir::MatchResult radix_hit =
                                radix_dir.find_best(pl.req->prompt_ids, server_replay_tail(), nullptr);
                            if (!radix_hit.evicted_slots.empty()) dispatch_local_evicts(radix_hit.evicted_slots);
                            sync_radix_gauges();
                            const bool hit_ok =
                                radix_hit.found &&
                                radix_hit.full_40l &&
                                radix_hit.ckpt_slot >= 0 &&
                                radix_hit.ckpt_bytes > 0 &&
                                !radix_hit.block_slots.empty() &&
                                radix_hit.prefix_len > 0 &&
                                radix_hit.prefix_len < int(plen) &&
                                (int(plen) - radix_hit.prefix_len) <= batch_pf_max_len &&
                                (radix_hit.replay_min_pos == 0 ||
                                 (radix_hit.prefix_len - radix_hit.replay_min_pos) >= 128);
                            if (!hit_ok) continue;  // Fail-closed back to standard single-channel path
                            if (pfx_shm_share_en && engine.host_kv_offload_enabled() && radix_hit.ckpt_id != 0) {
                                pl.req->prefix_lease_id = radix_dir.acquire_lease_for_ckpt(radix_hit.ckpt_id);
                            }
                            if (radix_hit.ckpt_id != 0) {
                                update_req_radix_pin(pl.req, radix_hit.ckpt_id, /*running=*/true);
                            }
                            sync_radix_gauges();
                            const auto t_rst0 = std::chrono::steady_clock::now();
                            pl.req->record_queue_wait_at(t_rst0);
                            rpc->pf_vl_span_cnt = 0;
                            rpc->pf_n_tokens = int32_t(plen);
                            std::memcpy(rpc->pf_tokens, pl.req->prompt_ids.data(), plen * sizeof(int32_t));
                            rpc->pfx_use_radix = 1;
                            rpc->pfx_shm_share = pfx_shm_share_en ? 1 : 0;
                            rpc->pfx_slot = pl.s;
                            rpc->pfx_owner_rank = single_dp ? -1 : pl.r;
                            rpc->pfx_len = radix_hit.prefix_len;
                            rpc->pfx_replay_min_pos = radix_hit.replay_min_pos;
                            rpc->pfx_full_40l = 1;
                            rpc->pfx_num_blocks = int32_t(radix_hit.block_slots.size());
                            rpc->pfx_ckpt_slot = radix_hit.ckpt_slot;
                            rpc->pfx_ckpt_bytes = radix_hit.ckpt_bytes;
                            for (size_t b = 0; b < radix_hit.block_slots.size(); ++b) {
                                rpc->pfx_block_slots[b] = radix_hit.block_slots[b];
                            }
                            fill_guided_rpc(pl.req);
                            dispatch_cmd(CMD_PREFIX_LOAD);
                            if (rpc->pfx_load_ok == 0) {
                                if (pl.req->prefix_lease_id != 0) {
                                    radix_dir.release_lease(pl.req->prefix_lease_id);
                                    pl.req->prefix_lease_id = 0;
                                    sync_radix_gauges();
                                }
                                update_req_radix_pin(pl.req, 0, /*running=*/true);
                                pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                                continue;
                            }
                            if (prompt_lookup_enabled &&
                                radix_hit.prefix_len >= int(shared_lookup_pool.min_prefix_tokens())) {
                                const PrefixHash128 ph = PrefixHash128::advance(
                                    PrefixHash128::seed(), pl.req->prompt_ids.data(), radix_hit.prefix_len);
                                shared_lookup_pool.register_prefix(ph.h1, ph.h2, pl.req->prompt_ids.data(),
                                                                   size_t(radix_hit.prefix_len));
                                pl.req->own_prefix_hash_h1 = ph.h1;
                                pl.req->own_prefix_hash_h2 = ph.h2;
                            }
                            const uint64_t rst_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t_rst0).count());
                            pfx_last_restore_us_gauge.store(rst_us, std::memory_order_relaxed);
                            pfx_total_restore_us_gauge.fetch_add(rst_us, std::memory_order_relaxed);
                            pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
                            pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                            pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                            pfx_saved_toks_gauge.fetch_add(uint64_t(radix_hit.prefix_len), std::memory_order_relaxed);
                            done_pf[i] = 1;
                            reserved_mask[pl.r][pl.s] = false;
                            pl.req->prefilling = true;
                            pl.req->pf_off = radix_hit.prefix_len;
                            pl.req->pf_need_reset = false;
                            pl.req->pos = radix_hit.prefix_len;
                            pl.req->replay_min_pos = radix_hit.replay_min_pos;
                            pl.req->last_saved_pfx_len = radix_hit.prefix_len;
                            pl.req->cached_prompt_tokens.store(radix_hit.prefix_len, std::memory_order_relaxed);
                            pl.req->cache_source.store(uint8_t(PromptCacheSource::Radix), std::memory_order_relaxed);
                            pl.req->restore_us.store(rst_us, std::memory_order_relaxed);
                            pl.req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                            pl.req->tail_prefill_us.store(0ull, std::memory_order_relaxed);
                            pl.req->prefill_stage_used.store(false, std::memory_order_relaxed);
                            pl.req->c1_replicated = false;
                            slots[pl.r][pl.s] = pl.req;
                            ++active_count;
                            any_admitted = true;
                            continue;
                        }
                        if (plen > size_t(batch_pf_max_len)) continue;
                        // Plan 2A: Cold short prompt (now supports guided_wire_spec & sampling penalties)
                        bool need_reset_in_dp = true;
                        if (!pl.req->guided_wire_spec.empty() || pl.req->sp.has_penalties()) {
                            rpc->pf_target_rank = single_dp ? -1 : pl.r;
                            rpc->pf_target_slot = pl.s;
                            rpc->pf_reset_slot = 1;
                            rpc->pf_start_off = -1;
                            rpc->pf_n_tokens = int32_t(plen);
                            std::memcpy(rpc->pf_tokens, pl.req->prompt_ids.data(), plen * sizeof(int32_t));
                            fill_guided_rpc(pl.req);
                            dispatch_cmd(CMD_SLOT_PREPARE);
                            need_reset_in_dp = false;  // Already reset + hist populated + guided bound; avoid wiping FSM!
                        }
                        done_pf[i] = 1;
                        reserved_mask[pl.r][pl.s] = false;
                        pl.req->prefilling = true;
                        pl.req->pf_off = 0;
                        pl.req->pf_need_reset = need_reset_in_dp;
                        pl.req->pos = 0;
                        pl.req->replay_min_pos = 0;
                        pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
                        pl.req->cache_source.store(uint8_t(PromptCacheSource::None), std::memory_order_relaxed);
                        pl.req->restore_us.store(0ull, std::memory_order_relaxed);
                        pl.req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                        pl.req->tail_prefill_us.store(0ull, std::memory_order_relaxed);
                        pl.req->prefill_stage_used.store(false, std::memory_order_relaxed);
                        pl.req->c1_replicated = false;
                        slots[pl.r][pl.s] = pl.req;
                        ++active_count;
                        any_admitted = true;
                        if (pfx_enabled) {
                            pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                            pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    if (any_admitted) {
                        if (slots[0][0]) slots[0][0]->c1_replicated = false;
                        active_gauge.store(active_count, std::memory_order_relaxed);
                        sync_kv_tokens_gauge();
                    }
                }
                auto lcp_pair = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b) -> int {
                    const size_t lim = std::min(a.size(), b.size());
                    size_t k = 0;
                    while (k + 64 <= lim && std::memcmp(a.data() + k, b.data() + k, 64 * sizeof(int32_t)) == 0) k += 64;
                    while (k < lim && a[k] == b[k]) ++k;
                    return int(k);
                };
                for (size_t i = 0; i < placed.size(); ++i) {
                    if (done_pf[i]) continue;
                    const size_t plen = placed[i].req->prompt_ids.size();
                    const auto* i_vl = placed[i].req->vl_prefix_spans.empty() ? nullptr : &placed[i].req->vl_prefix_spans;
                    const int i_hit = (placed[i].req->req_prompt_logprobs < 0) ? probe_hit_len(placed[i].req->prompt_ids, i_vl) : 0;
                    const bool i_prefer_cache = (i_hit >= PrefixKvLayout::kBlockTokens) &&
                                                (i_hit >= 512 || (i_hit * 4 >= int(plen)));

                    // Try to form a DP prefill wave of distinct ranks sharing prompt length `plen`,
                    // NEVER bypassing substantial prefix hits or huge shared-LCP long prompts!
                    // On DP2xTP4, keep <=128 pure-text prompts on single-pass C1-identical prefill (BatchInv parity).
                    const bool dp_pf_len_ok = (plen <= dp_pf_max_len) && (plen <= kMaxDpPfTokens) &&
                                              (!engine.is_dp2_tp4() || (i_vl != nullptr) || plen > size_t(batch_pf_max_len));
                    int wave_idx[kMaxRanks];
                    for (int r = 0; r < kMaxRanks; ++r) wave_idx[r] = -1;
                    int wave_cnt = 0;
                    if (allow_dp_prefill && sched_world > 1 && !placed[i].resumed_from_park &&
                        placed[i].req->req_prompt_logprobs < 0 &&
                        placed[i].req->vl_rpc_spans.size() <= size_t(kMaxRpcVlSpans) &&
                        dp_pf_len_ok && !i_prefer_cache) {
                        for (size_t j = i; j < placed.size(); ++j) {
                            if (done_pf[j] || placed[j].resumed_from_park) continue;
                            if (placed[j].req->req_prompt_logprobs >= 0) continue;
                            if (placed[j].req->vl_rpc_spans.size() > size_t(kMaxRpcVlSpans)) continue;
                            if (placed[j].req->prompt_ids.size() != plen) continue;
                            const auto* j_vl = placed[j].req->vl_prefix_spans.empty() ? nullptr : &placed[j].req->vl_prefix_spans;
                            if (engine.is_dp2_tp4() && !j_vl && plen <= size_t(batch_pf_max_len)) continue;
                            if (j > i) {
                                const int j_hit = probe_hit_len(placed[j].req->prompt_ids, j_vl);
                                if (j_hit >= PrefixKvLayout::kBlockTokens && (j_hit >= 512 || (j_hit * 4 >= int(plen)))) {
                                    continue;
                                }
                                // If non-VL prompts (>=1K) share >=50% LCP (>=512) with placed[i], run placed[i] first
                                // via fast sp4 so placed[j] hits the warmed Radix cache instead of 40L DP prefill!
                                if (!i_vl && !j_vl && pfx_enabled && pfx_radix_en && plen >= 1024) {
                                    const int sh = lcp_pair(placed[i].req->prompt_ids, placed[j].req->prompt_ids);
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
                        rpc->dp_pf_len = int32_t(plen);
                        for (int r = 0; r < sched_world; ++r) {
                            if (wave_idx[r] >= 0) {
                                const auto& pl = placed[size_t(wave_idx[r])];
                                rpc->dp_pf_slot[r] = pl.s;
                                rpc->dp_pf_sp[r] = pl.req->sp;
                                rpc->dp_pf_sp[r].seed = pl.req->next_seed();
                                const int n_vl = std::min<int>(int(pl.req->vl_rpc_spans.size()), kMaxRpcVlSpans);
                                rpc->dp_pf_vl_cnt[r] = n_vl;
                                for (int vi = 0; vi < n_vl; ++vi) {
                                    rpc->dp_pf_vl_spans[r][vi] = pl.req->vl_rpc_spans[size_t(vi)];
                                }
                                std::memcpy(rpc->dp_pf_tokens[r], pl.req->prompt_ids.data(), plen * sizeof(int32_t));
                                const size_t glen = std::min(pl.req->guided_wire_spec.size(), kMaxGuidedSpecBytes);
                                rpc->dp_pf_guided_len[r] = uint32_t(glen);
                                rpc->dp_pf_guided_need_tok0[r] = (glen > 0 && pl.req->guided_need_tok0) ? 1 : 0;
                                if (glen > 0) std::memcpy(rpc->dp_pf_guided_spec[r], pl.req->guided_wire_spec.data(), glen);
                                done_pf[size_t(wave_idx[r])] = 1;
                                if (pfx_enabled) {
                                    pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                                    pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                                }
                            } else {
                                rpc->dp_pf_slot[r] = -1;
                                rpc->dp_pf_sp[r] = SamplingParams{};
                                rpc->dp_pf_vl_cnt[r] = 0;
                                rpc->dp_pf_guided_len[r] = 0;
                                rpc->dp_pf_guided_need_tok0[r] = 0;
                                for (size_t k = 0; k < plen; ++k) rpc->dp_pf_tokens[r][k] = bos_id;
                            }
                        }
                        const auto t_dp_pf0 = std::chrono::steady_clock::now();
                        for (int r = 0; r < sched_world; ++r) {
                            if (wave_idx[r] >= 0) placed[size_t(wave_idx[r])].req->record_queue_wait_at(t_dp_pf0);
                        }
                        dispatch_cmd(CMD_PREFILL_DP);
                        const uint64_t dp_pf_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t_dp_pf0).count());
                        for (int r = 0; r < sched_world; ++r) {
                            if (wave_idx[r] >= 0) {
                                const auto& pl = placed[size_t(wave_idx[r])];
                                pl.req->release_vl_shm();
                                const int rmin = rpc->out_rmin[pl.r][pl.s];
                                pl.req->replay_min_pos = rmin;
                                pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
                        pl.req->cache_source.store(uint8_t(PromptCacheSource::None), std::memory_order_relaxed);
                                pl.req->restore_us.store(0ull, std::memory_order_relaxed);
                                pl.req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                                pl.req->tail_prefill_us.store(dp_pf_us, std::memory_order_relaxed);
                                pl.req->prefill_stage_used.store(false, std::memory_order_relaxed);
                                // Save DP-prefilled prompt from owning rank r into shared Radix cache BEFORE deliver_first_token!
                                if (pfx_enabled && pfx_radix_en && pfx_shm_share_en && plen >= PrefixKvLayout::kBlockTokens) {
                                    const int p_save = strict_prompt_save_pos(int(plen));
                                    if (p_save >= PrefixKvLayout::kBlockTokens && (rmin == 0 || (p_save - rmin) >= 128)) {
                                        const auto* pl_vl = pl.req->vl_prefix_spans.empty() ? nullptr : &pl.req->vl_prefix_spans;
                                        uint64_t dp_cid = 0;
                                        if (maybe_save_prefix(pl.s, pl.r, pl.req->prompt_ids.data(), p_save, rmin,
                                                              /*full_40l=*/true, /*is_post_decode=*/false,
                                                              &pl.req->own_prefix_hash_h1, &pl.req->own_prefix_hash_h2,
                                                              &dp_cid, pl_vl)) {
                                            pl.req->last_saved_pfx_len = p_save;
                                            if (dp_cid != 0) update_req_radix_pin(pl.req, dp_cid, /*running=*/true);
                                        }
                                    }
                                }
                                reserved_mask[pl.r][pl.s] = false;
                                slots[pl.r][pl.s] = pl.req;
                                ++active_count;
                                active_gauge.store(active_count, std::memory_order_relaxed);
                                deliver_first_token(pl.r, pl.s, rpc->out_tokens[pl.r][pl.s],
                                                    rpc->out_logprobs[pl.r][pl.s]);
                            }
                        }
                    } else {
                        auto& pl = placed[i];
                        done_pf[i] = 1;
                        auto push_back_trailing = [&]() {
                            std::vector<std::shared_ptr<RequestState>> push_back_reqs;
                            for (size_t j = placed.size(); j > i + 1; --j) {
                                if (done_pf[j - 1]) continue;
                                auto& tr = placed[j - 1];
                                if (lazy_park_enabled && tr.resumed_from_park && !tr.resume_from_copy) {
                                    // Preserve resumed Parked slot intact (shrink reservation & restore Parked meta + lease!)
                                    if (engine.kv_paged_enabled()) {
                                        rpc->res_target_rank = single_dp ? -1 : tr.r;
                                        rpc->res_slot = tr.s;
                                        rpc->res_tokens = tr.saved_park_meta.committed_len;
                                        dispatch_cmd(CMD_KV_RESERVE);
                                    }
                                    tr.saved_park_meta.prefix_lease_id = tr.req->prefix_lease_id;
                                    tr.saved_park_meta.prefix_pin_id = tr.req->prefix_pin_id;
                                    tr.saved_park_meta.prefix_pin_owner_id = tr.req->prefix_pin_owner_id;
                                    if (tr.saved_park_meta.prefix_pin_id != 0 && pfx_radix_en) {
                                        if (!radix_dir.set_pin_running(tr.saved_park_meta.prefix_pin_owner_id,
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
                                        (engine.kv_paged_enabled() && tr.req->kv_reserved_pages > 0) ||
                                        engine.host_kv_offload_enabled()) {
                                        rpc->rel_target_rank = single_dp ? -1 : tr.r;
                                        rpc->rel_slot = tr.s;
                                        dispatch_cmd(CMD_SLOT_RELEASE);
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
                                push_back_reqs.push_back(std::move(tr.req));
                            }
                            if (!push_back_reqs.empty()) {
                                {
                                    std::lock_guard lk(q_mu);
                                    for (auto& pr : push_back_reqs) pending_q.push_front(std::move(pr));
                                    pending_gauge.store(int(pending_q.size()), std::memory_order_relaxed);
                                }
                                release_idle_radix_pins_for_waiting(/*force_unpin=*/false);
                                if (lazy_park_enabled && active_count > 0) {
                                    run_lazy_park_compaction(mono_now_ns(), /*pinned_r=*/pl.r, /*pinned_s=*/pl.s);
                                }
                            }
                        };
                        auto reclaim_stage_before_prefill = [&](int pf_r, int pf_start_off, int pf_total, int prot_s) {
                            if (!lazy_park_enabled || !engine.kv_paged_enabled() || !engine.host_kv_offload_enabled()) return;
                            const KvBudgetInfo cur_b = engine.kv_budget();
                            if (cur_b.stage_max_seq <= 0) return;
                            if (!BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
                                    pf_start_off, std::max(0, pf_total - pf_start_off),
                                    dec_min_cap_cfg, cur_b.stage_max_seq)) {
                                return;
                            }
                            const int st_frames = KvGeometry::stage_frames_for(pf_total);
                            if (st_frames > 0) {
                                reclaim_parked_for(pf_r, /*need_slots=*/0, /*need_pages=*/0, /*need_host_bytes=*/0ull,
                                                   /*need_stage_frames=*/st_frames, /*batch_res_pages_cur=*/0,
                                                   active_est_priv_r[pf_r], /*batch_est_priv_cur=*/0ull,
                                                   /*protect_slot=*/prot_s, /*stage_need_includes_pages=*/false);
                            }
                        };

                        // Phase 4A W4 (§0 #3): In-place ResumeParked (0 ms HBM reload, incremental prefill [M_even .. plen))
                        if (pl.resumed_from_park) {
                            push_back_trailing();
                            pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
                            active_prefill = std::make_unique<ActivePrefill>();
                            active_prefill->r = pl.r;
                            active_prefill->s = pl.s;
                            active_prefill->req = pl.req;
                            active_prefill->total = int(plen);
                            active_prefill->initial_off = pl.resume_start_off;
                            active_prefill->off = pl.resume_start_off;
                            active_prefill->replay_min_pos = pl.resume_replay_min_pos;
                            active_prefill->need_reset = false;
                            active_prefill->use_dummy = false;
                            pl.req->last_saved_pfx_len = pl.resume_last_saved_pfx_len;
                            pl.req->cached_prompt_tokens.store(pl.resume_start_off, std::memory_order_relaxed);
                            pl.req->cache_source.store(uint8_t(PromptCacheSource::Parked), std::memory_order_relaxed);
                            pl.req->restore_us.store(0ull, std::memory_order_relaxed);
                            pl.req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                            pl.req->tail_prefill_us.store(0ull, std::memory_order_relaxed);
                            pl.req->prefill_stage_used.store(false, std::memory_order_relaxed);
                            park_resumes_total.fetch_add(1, std::memory_order_relaxed);
                            if (pfx_enabled) {
                                pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                                pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                                pfx_saved_toks_gauge.fetch_add(uint64_t(pl.resume_start_off), std::memory_order_relaxed);
                                pfx_last_restore_us_gauge.store(0ull, std::memory_order_relaxed);
                                pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
                            }
                            std::memcpy(rpc->pf_tokens, pl.req->prompt_ids.data(), plen * sizeof(int32_t));
                            set_rpc_vl_spans(pl.req->vl_rpc_spans);
                            bool promoted_to_dummy = false;
                            const bool try_promote_dummy =
                                BorrowAndParkPolicy::should_promote_multi_dp_park_to_dummy(
                                    single_dp, engine.host_kv_offload_enabled(), /*resumed_from_park=*/true,
                                    int(plen), pl.resume_start_off, dec_min_cap_cfg, PrefixKvLayout::kBlockTokens) &&
                                pl.req->vl_rpc_spans.size() <= size_t(kMaxRpcVlSpans);
                            if (try_promote_dummy) {
                                const PrefixKvLayout p_layout = engine.prefix_kv_layout();
                                const bool p_full_40l = (pl.resume_replay_min_pos == 0 ||
                                                         (pl.resume_start_off - pl.resume_replay_min_pos) >= 128);
                                const int p_num_blocks = pl.resume_start_off / PrefixKvLayout::kBlockTokens;
                                const uint64_t p_ckpt_b = p_layout.ckpt_bytes(pl.resume_start_off, p_full_40l);
                                const uint64_t total_shm_b = uint64_t(p_num_blocks) * p_layout.block_bytes + p_ckpt_b;
                                const KvBudgetInfo cur_b_prom = engine.kv_budget();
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
                                if (host_ok && shm_ok && p_shm_name.size() < sizeof(rpc->promote_shm_name)) {
                                    // Free parked slots across ALL DP ranks before creating ephemeral /dev/shm handoff.
                                    const int st_frames_prom =
                                        (engine.kv_paged_enabled() && cur_b_prom.stage_max_seq > 0 &&
                                         active_prefill->total <= cur_b_prom.stage_max_seq)
                                            ? KvGeometry::stage_frames_for(active_prefill->total)
                                            : 0;
                                    for (int rr = 0; rr < sched_world; ++rr) {
                                        if (rr == pl.r) {
                                            reclaim_stage_before_prefill(rr, active_prefill->off, active_prefill->total, pl.s);
                                        } else {
                                            const int need_pg = engine.kv_paged_enabled()
                                                                    ? KvGeometry::pages_for_tokens(pl.resume_start_off)
                                                                    : 0;
                                            reclaim_parked_for(rr, /*need_slots=*/0, /*need_pages=*/need_pg,
                                                               /*need_host_bytes=*/est_priv_prom,
                                                               /*need_stage_frames=*/st_frames_prom,
                                                               /*batch_res_pages_cur=*/0,
                                                               active_est_priv_r[rr], batch_est_priv_r[rr],
                                                               /*protect_slot=*/-1, /*stage_need_includes_pages=*/true);
                                        }
                                    }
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
                                    } shm_guard{p_shm_name, -1};
                                    shm_guard.fd = ::shm_open(p_shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
                                    int prom_fa = -1;
                                    if (shm_guard.fd >= 0) {
                                        do {
                                            prom_fa = ::posix_fallocate(shm_guard.fd, 0, off_t(total_shm_b));
                                        } while (prom_fa == EINTR);
                                    }
                                    if (shm_guard.fd >= 0 && (prom_fa == 0 || prom_fa == EOPNOTSUPP) &&
                                        ::ftruncate(shm_guard.fd, off_t(total_shm_b)) == 0) {
                                        rpc->promote_owner_dp = pl.r;
                                        rpc->promote_src_slot = pl.s;
                                        rpc->promote_dst_slot = dummy_slot;
                                        rpc->promote_prefix_len = pl.resume_start_off;
                                        rpc->promote_replay_min_pos = pl.resume_replay_min_pos;
                                        rpc->promote_reserve_tokens = pl.req->kv_reserved_tokens;
                                        rpc->promote_full_40l = p_full_40l ? 1 : 0;
                                        rpc->promote_ok = 0;
                                        rpc->promote_shm_bytes = total_shm_b;
                                        std::memcpy(rpc->promote_shm_name, p_shm_name.c_str(), p_shm_name.size() + 1);
                                        const auto t_prom0 = std::chrono::steady_clock::now();
                                        dispatch_cmd(CMD_PROMOTE_PARKED);
                                        const uint64_t prom_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - t_prom0).count());
                                        if (rpc->promote_ok != 0) {
                                            promoted_to_dummy = true;
                                            active_prefill->use_dummy = true;
                                            active_prefill->need_reset = false;
                                            if (!p_full_40l) {
                                                active_prefill->replay_min_pos =
                                                    std::max(pl.resume_replay_min_pos, pl.resume_start_off);
                                            }
                                            pl.req->restore_us.store(prom_us, std::memory_order_relaxed);
                                        }
                                    }
                                }
                            }
                            if (promoted_to_dummy) {
                                for (int rr = 0; rr < sched_world; ++rr) {
                                    reclaim_stage_before_prefill(rr, active_prefill->off, active_prefill->total,
                                                                 (rr == pl.r) ? pl.s : -1);
                                }
                            } else {
                                reclaim_stage_before_prefill(pl.r, active_prefill->off, active_prefill->total, pl.s);
                            }
                            active_prefill->save_points =
                                build_save_points(pl.req->prompt_ids, active_prefill->total, active_prefill->off,
                                                  active_prefill->interior_pos);
                            break;
                        }

                        PrefixRadixDir::MatchResult radix_hit;
                        const auto* pl_vl = pl.req->vl_prefix_spans.empty() ? nullptr : &pl.req->vl_prefix_spans;
                        if (pl.req->req_prompt_logprobs < 0 && pfx_enabled) {
                            pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                            if (pfx_radix_en) {
                                radix_hit = radix_dir.find_best(pl.req->prompt_ids, server_replay_tail(), pl_vl);
                                if (!radix_hit.evicted_slots.empty()) dispatch_local_evicts(radix_hit.evicted_slots);
                                // Phase 6 W2.3 (Topic 5A): Cross-instance Peer-RO /dev/shm lookup on local miss or shorter local hit!
                                if (pfx_shm_share_en && pfx_pool.active() &&
                                    (!radix_hit.found || radix_hit.prefix_len + 2 < int(plen))) {
                                    const auto phit = peer_mgr.find_best(pl.req->prompt_ids, server_replay_tail(), pl_vl);
                                    if (phit.found && (!radix_hit.found || phit.prefix_len > radix_hit.prefix_len)) {
                                        std::vector<std::pair<bool, int32_t>> peer_ev;
                                        if (peer_mgr.import_hit_into_local(phit, pl.req->prompt_ids, radix_dir, pfx_pool, &peer_ev, pl_vl)) {
                                            if (!peer_ev.empty()) {
                                                std::vector<PrefixRadixDir::EvictedSlot> evs;
                                                evs.reserve(peer_ev.size());
                                                for (const auto& kv : peer_ev) evs.push_back({kv.first, kv.second});
                                                dispatch_local_evicts(evs);
                                            }
                                            radix_hit = radix_dir.find_best(pl.req->prompt_ids, server_replay_tail(), pl_vl);
                                            if (!radix_hit.evicted_slots.empty()) dispatch_local_evicts(radix_hit.evicted_slots);
                                        }
                                    }
                                }
                                sync_radix_gauges();
                            }
                        }
                        const bool has_hit = radix_hit.found;
                        // W3.5 S3: When prefix caching is enabled, let >=1024-tok idle prompts capture
                        // their block-aligned replay_boundary checkpoint on Turn 1 (zero Turn-2 cold miss!).
                        const int eff_direct_max =
                            pfx_enabled ? std::min(ttft_direct_max, 1023) : ttft_direct_max;
                        const bool direct_short_idle =
                            (active_count == 0 && !has_hit && eff_direct_max > 0 && plen <= size_t(eff_direct_max));
                        const bool use_chunked = (pl.req->req_prompt_logprobs < 0) &&
                                                 (has_hit ||
                                                  (chunk_slice_toks > 0 && active_count > 0 && plen > size_t(chunk_slice_toks)) ||
                                                  (pfx_enabled && plen >= 512 && !direct_short_idle));
                        if (!use_chunked) {
                            if (pl.req->req_prompt_logprobs < 0 && pfx_enabled) {
                                pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                            }
                            for (int rr = 0; rr < sched_world; ++rr) {
                                reclaim_stage_before_prefill(rr, 0, int(plen), (rr == pl.r) ? pl.s : -1);
                            }
                            const bool rep_c1 = !engine.is_dp2_tp4() && (active_count == 0 && pl.r == 0 && pl.s == 0);
                            if (!rep_c1 && slots[0][0]) slots[0][0]->c1_replicated = false;
                            pl.req->c1_replicated = rep_c1;
                            rpc->pf_target_rank = pl.r;
                            rpc->pf_target_slot = pl.s;
                            rpc->pf_n_tokens = int32_t(plen);
                            rpc->pf_replicate_slot0 = rep_c1 ? 1 : 0;
                            rpc->pf_want_prompt_logprobs = (pl.req->req_prompt_logprobs >= 0) ? 1 : 0;
                            rpc->pf_prompt_lp_count = 0;
                            rpc->pf_sp = pl.req->sp;
                            rpc->pf_sp.seed = pl.req->next_seed();
                            const size_t glen = std::min(pl.req->guided_wire_spec.size(), kMaxGuidedSpecBytes);
                            rpc->pf_guided_len = uint32_t(glen);
                            rpc->pf_guided_bind = 1;
                            rpc->pf_guided_need_tok0 = (glen > 0 && pl.req->guided_need_tok0) ? 1 : 0;
                            if (glen > 0) std::memcpy(rpc->pf_guided_spec, pl.req->guided_wire_spec.data(), glen);
                            std::memcpy(rpc->pf_tokens, pl.req->prompt_ids.data(), plen * sizeof(int32_t));
                            set_rpc_vl_spans(pl.req->vl_rpc_spans);
                            rpc->pf_stage_upload_us = 0;
                            rpc->pf_stage_used = 0;
                            const auto t_pf_wall0 = std::chrono::steady_clock::now();
                            pl.req->record_queue_wait_at(t_pf_wall0);
                            dispatch_cmd(CMD_PREFILL_SINGLE);
                            const uint64_t pf_wall_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t_pf_wall0).count());
                            const uint64_t pf_up_us = rpc->pf_stage_upload_us;
                            pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
                        pl.req->cache_source.store(uint8_t(PromptCacheSource::None), std::memory_order_relaxed);
                            pl.req->restore_us.store(0ull, std::memory_order_relaxed);
                            pl.req->stage_upload_us.store(pf_up_us, std::memory_order_relaxed);
                            pl.req->prefill_stage_used.store(rpc->pf_stage_used != 0, std::memory_order_relaxed);
                            pl.req->tail_prefill_us.store((pf_wall_us > pf_up_us) ? (pf_wall_us - pf_up_us) : 0ull,
                                                          std::memory_order_relaxed);
                            pl.req->release_vl_shm();
                            const int rmin = rpc->out_rmin[pl.r][pl.s];
                            pl.req->replay_min_pos = rmin;
                            if (pl.req->req_prompt_logprobs >= 0 && rpc->pf_prompt_lp_count > 0) {
                                pl.req->prompt_lps.assign(rpc->pf_prompt_lps,
                                                          rpc->pf_prompt_lps + rpc->pf_prompt_lp_count);
                            }
                            auto do_save_single = [&]() {
                                if (pl.req->req_prompt_logprobs < 0 && pfx_enabled && pfx_radix_en &&
                                    plen >= PrefixKvLayout::kBlockTokens && (pfx_shm_share_en || rep_c1)) {
                                    const int p_save = strict_prompt_save_pos(int(plen));
                                    if (p_save >= PrefixKvLayout::kBlockTokens && (rmin == 0 || (p_save - rmin) >= 128)) {
                                        const int owner_r = (rep_c1 && !pfx_shm_share_en) ? -1 : pl.r;
                                        const int save_slot = rep_c1 ? 0 : pl.s;
                                        uint64_t single_cid = 0;
                                        if (maybe_save_prefix(save_slot, owner_r, pl.req->prompt_ids.data(), p_save,
                                                              rmin, /*full_40l=*/true, /*is_post_decode=*/false,
                                                              &pl.req->own_prefix_hash_h1, &pl.req->own_prefix_hash_h2,
                                                              &single_cid, pl_vl)) {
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
                            active_gauge.store(active_count, std::memory_order_relaxed);
                            sync_kv_tokens_gauge();
                            const bool need_free_single = deliver_first_token(
                                pl.r, pl.s, rpc->out_tokens[pl.r][pl.s], rpc->out_logprobs[pl.r][pl.s],
                                /*defer_free=*/defer_pfx_save);
                            if (defer_pfx_save && !pl.req->cancelled.load(std::memory_order_acquire)) {
                                do_save_single();
                            }
                            if (need_free_single) free_slot(pl.r, pl.s, /*allow_post_decode=*/false);
                            sync_kv_tokens_gauge();
                        } else {
                            // Push any trailing unstarted requests back (preserving LCP order & Parked slots!)
                            push_back_trailing();
                            pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
                            active_prefill = std::make_unique<ActivePrefill>();
                            active_prefill->r = pl.r;
                            active_prefill->s = pl.s;
                            active_prefill->req = pl.req;
                            active_prefill->total = int(plen);
                            active_prefill->use_dummy = true;
                            std::memcpy(rpc->pf_tokens, pl.req->prompt_ids.data(), plen * sizeof(int32_t));
                            set_rpc_vl_spans(pl.req->vl_rpc_spans);
                            if (has_hit) {
                                // Reclaim parked slots across ALL DP ranks BEFORE CMD_PREFIX_LOAD so non-owner
                                // DP ranks never OOM while loading into replicated dummy_slot.
                                if (pfx_radix_en) {
                                    const KvBudgetInfo cur_b_ld = engine.kv_budget();
                                    const int need_pg_ld = engine.kv_paged_enabled()
                                                               ? KvGeometry::pages_for_tokens(radix_hit.prefix_len)
                                                               : 0;
                                    const int st_frames_ld =
                                        (engine.kv_paged_enabled() && cur_b_ld.stage_max_seq > 0 &&
                                         active_prefill->total <= cur_b_ld.stage_max_seq &&
                                         BorrowAndParkPolicy::should_borrow_prefill_stage_w2(
                                             radix_hit.prefix_len,
                                             std::max(0, active_prefill->total - radix_hit.prefix_len),
                                             dec_min_cap_cfg, cur_b_ld.stage_max_seq))
                                            ? KvGeometry::stage_frames_for(active_prefill->total)
                                            : 0;
                                    const uint64_t est_priv_ld =
                                        (pfx_shm_share_en && engine.host_kv_offload_enabled())
                                            ? 0ull
                                            : (uint64_t(radix_hit.prefix_len) * 720ull);
                                    for (int rr = 0; rr < sched_world; ++rr) {
                                        reclaim_parked_for(rr, /*need_slots=*/0, /*need_pages=*/need_pg_ld,
                                                           /*need_host_bytes=*/est_priv_ld,
                                                           /*need_stage_frames=*/st_frames_ld,
                                                           /*batch_res_pages_cur=*/0,
                                                           active_est_priv_r[rr], batch_est_priv_r[rr],
                                                           /*protect_slot=*/(rr == pl.r) ? pl.s : -1,
                                                           /*stage_need_includes_pages=*/true);
                                    }
                                }
                                const auto t_rst0 = std::chrono::steady_clock::now();
                                bool load_ok = false;
                                if (pfx_radix_en) {
                                    // 4e Lease pinning: pin shared /dev/shm blocks BEFORE workers attach zero-copy views!
                                    if (pfx_shm_share_en && engine.host_kv_offload_enabled() && radix_hit.ckpt_id != 0) {
                                        pl.req->prefix_lease_id = radix_dir.acquire_lease_for_ckpt(radix_hit.ckpt_id);
                                        sync_radix_gauges();
                                    }
                                    // Phase 6 W3.4 (H5): Owner-only soft session pin (inherits cleanly via continues_pin!)
                                    if (radix_hit.ckpt_id != 0) {
                                        update_req_radix_pin(pl.req, radix_hit.ckpt_id, /*running=*/true);
                                    }
                                    rpc->pfx_use_radix = 1;
                                    rpc->pfx_shm_share = pfx_shm_share_en ? 1 : 0;
                                    rpc->pfx_slot = dummy_slot;
                                    rpc->pfx_owner_rank = -1;
                                    rpc->pf_guided_bind = 0;
                                    rpc->pf_guided_len = 0;
                                    rpc->pfx_len = radix_hit.prefix_len;
                                    rpc->pfx_replay_min_pos = radix_hit.replay_min_pos;
                                    rpc->pfx_full_40l = radix_hit.full_40l ? 1 : 0;
                                    rpc->pfx_num_blocks = int32_t(radix_hit.block_slots.size());
                                    rpc->pfx_ckpt_slot = radix_hit.ckpt_slot;
                                    rpc->pfx_ckpt_bytes = radix_hit.ckpt_bytes;
                                    for (size_t b = 0; b < radix_hit.block_slots.size(); ++b) {
                                        rpc->pfx_block_slots[b] = radix_hit.block_slots[b];
                                    }
                                    dispatch_cmd(CMD_PREFIX_LOAD);
                                    load_ok = (rpc->pfx_load_ok != 0);
                                    if (load_ok) {
                                        active_prefill->off = radix_hit.prefix_len;
                                        active_prefill->replay_min_pos = radix_hit.replay_min_pos;
                                        if (prompt_lookup_enabled &&
                                            radix_hit.prefix_len >= int(shared_lookup_pool.min_prefix_tokens())) {
                                            const PrefixHash128 ph = pl_vl
                                                ? PrefixHash128::advance_range(PrefixHash128::seed(), pl.req->prompt_ids.data(),
                                                                               0, radix_hit.prefix_len, pl_vl)
                                                : PrefixHash128::advance(PrefixHash128::seed(), pl.req->prompt_ids.data(),
                                                                         radix_hit.prefix_len);
                                            shared_lookup_pool.register_prefix(ph.h1, ph.h2, pl.req->prompt_ids.data(),
                                                                               size_t(radix_hit.prefix_len));
                                            pl.req->own_prefix_hash_h1 = ph.h1;
                                            pl.req->own_prefix_hash_h2 = ph.h2;
                                        }
                                    } else {
                                        if (pl.req->prefix_lease_id != 0) {
                                            radix_dir.release_lease(pl.req->prefix_lease_id);
                                            pl.req->prefix_lease_id = 0;
                                            sync_radix_gauges();
                                        }
                                        update_req_radix_pin(pl.req, 0, /*running=*/true);
                                    }
                                }
                                if (load_ok) {
                                    const uint64_t rst_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - t_rst0).count());
                                    pfx_last_restore_us_gauge.store(rst_us, std::memory_order_relaxed);
                                    pfx_total_restore_us_gauge.fetch_add(rst_us, std::memory_order_relaxed);
                                    pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
                                    active_prefill->need_reset = false;
                                    pl.req->cached_prompt_tokens.store(active_prefill->off, std::memory_order_relaxed);
                                    pl.req->cache_source.store(uint8_t(PromptCacheSource::Radix), std::memory_order_relaxed);
                                    pl.req->restore_us.store(rst_us, std::memory_order_relaxed);
                                    pl.req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                                    pl.req->tail_prefill_us.store(0ull, std::memory_order_relaxed);
                                    pl.req->prefill_stage_used.store(false, std::memory_order_relaxed);
                                    pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                                    pfx_saved_toks_gauge.fetch_add(uint64_t(active_prefill->off), std::memory_order_relaxed);
                                } else {
                                    active_prefill->off = 0;
                                    active_prefill->replay_min_pos = 0;
                                    active_prefill->need_reset = true;
                                    if (pfx_enabled) pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                                    pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
                                    pl.req->cache_source.store(uint8_t(PromptCacheSource::None), std::memory_order_relaxed);
                                    pl.req->restore_us.store(0ull, std::memory_order_relaxed);
                                    pl.req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                                    pl.req->tail_prefill_us.store(0ull, std::memory_order_relaxed);
                                    pl.req->prefill_stage_used.store(false, std::memory_order_relaxed);
                                }
                            } else {
                                active_prefill->off = 0;
                                active_prefill->replay_min_pos = 0;
                                active_prefill->need_reset = true;
                                if (pfx_enabled) pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                                pl.req->record_queue_wait_at(std::chrono::steady_clock::now());
                                pl.req->cache_source.store(uint8_t(PromptCacheSource::None), std::memory_order_relaxed);
                                pl.req->restore_us.store(0ull, std::memory_order_relaxed);
                                pl.req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                                pl.req->tail_prefill_us.store(0ull, std::memory_order_relaxed);
                                pl.req->prefill_stage_used.store(false, std::memory_order_relaxed);
                            }
                            // Reclaim Parked slots across ALL DP ranks AFTER CMD_PREFIX_LOAD so dummy_slot mapped pages don't starve PrefillStage!
                            active_prefill->initial_off = active_prefill->off;
                            for (int rr = 0; rr < sched_world; ++rr) {
                                reclaim_stage_before_prefill(rr, active_prefill->off, active_prefill->total,
                                                             (rr == pl.r) ? pl.s : -1);
                            }
                            active_prefill->save_points =
                                build_save_points(pl.req->prompt_ids, active_prefill->total, active_prefill->off,
                                                  active_prefill->interior_pos);
                            break;
                        }
                    }
                }
                break;  // run at least one prefill slice or decode step before re-admitting
            }

            // 2a. 4C-Serve Item 3: Short-tail / prefix-hit HoL Bypass while `active_prefill` is chunking!
            // Safely admits small-delta (<= prefill_bypass_max_delta) requests into `http_batch_prefill` slots
            // without touching `active_prefill`'s pinned slot, `dummy_slot`, or `PrefillStage`, while honoring
            // full 4B admission guards and bounded per-slice bypass quota.
            if (active_prefill && http_batch_prefill && srpt_cfg.bypass_max_delta > 0 &&
                !stop_sched.load(std::memory_order_acquire)) {
                const int avail_bypass = max_conc - active_count - 1;  // -1 reserves active_prefill's slot!
                if (avail_bypass > 0) {
                    std::vector<std::shared_ptr<RequestState>> snap;
                    {
                        std::lock_guard lk(q_mu);
                        if (!pending_q.empty()) {
                            snap.reserve(pending_q.size());
                            for (const auto& r : pending_q) {
                                if (r && !r->cancelled.load(std::memory_order_acquire)) snap.push_back(r);
                            }
                        }
                    }
                    if (!snap.empty()) {
                        const auto bp_now = std::chrono::steady_clock::now();
                        const uint64_t ap_id = active_prefill->req->id;
                        const double ap_waited_s =
                            std::chrono::duration<double>(bp_now - active_prefill->req->t_enqueued).count();
                        const bool ap_overdue = (srpt_cfg.aging_sec > 0.0) && (ap_waited_s >= srpt_cfg.aging_sec);
                        std::vector<PrefillCandidate> bcands;
                        bcands.reserve(snap.size());
                        for (size_t i = 0; i < snap.size(); ++i) {
                            const auto& req = snap[i];
                            const size_t plen = req->prompt_ids.size();
                            const bool skip_ap = (req->hol_bypass_skip_ap_id == ap_id);
                            int best_hit = 0;
                            if (!skip_ap && req->req_prompt_logprobs < 0 &&
                                req->vl_rpc_spans.empty() && req->vl_prefix_spans.empty() && plen > 0) {
                                if (pfx_enabled) {
                                    best_hit = std::max(best_hit, probe_hit_len(req->prompt_ids));
                                }
                                if (lazy_park_enabled) {
                                    for (int rr = 0; rr < sched_world; ++rr) {
                                        const auto pm = lazy_parks[size_t(rr)].find_best_resume(
                                            req->prompt_ids, pinned_prefill_slot_for(rr), nullptr);
                                        if (pm.found && pm.resume_pos > best_hit) best_hit = pm.resume_pos;
                                    }
                                }
                            }
                            PrefillCandidate c;
                            c.index = i;
                            c.enqueue_seq = req->id;
                            c.prompt_len = int(plen);
                            c.cached_prefix_len = best_hit;
                            c.waited_sec = std::chrono::duration<double>(bp_now - req->t_enqueued).count();
                            c.passed_over_count = req->srpt_passed_over;
                            c.cancelled = req->cancelled.load(std::memory_order_acquire);
                            c.has_prompt_logprobs = (req->req_prompt_logprobs >= 0);
                            c.has_vl_spans = !req->vl_rpc_spans.empty() || !req->vl_prefix_spans.empty();
                            c.has_valid_cache_hit = (best_hit > 0);
                            c.fits_seq_cap = (plen > 0) && (int(plen) + Dsv41Engine::kVerifyBlockK <= gen_seq_cap);
                            c.admission_ok = !skip_ap;
                            bcands.push_back(c);
                        }
                        const auto bplan = PrefillSrptPolicy::select_hol_bypasses(
                            bcands, srpt_cfg, avail_bypass, active_prefill->bypasses_since_slice,
                            ap_overdue, /*aged_blocked_by_resources=*/false);

                        if (!bplan.selected_indices.empty()) {
                            auto fill_guided_rpc_bp = [&](const std::shared_ptr<RequestState>& r_ptr) {
                                const size_t glen = std::min(r_ptr->guided_wire_spec.size(), kMaxGuidedSpecBytes);
                                rpc->pf_guided_len = uint32_t(glen);
                                rpc->pf_guided_bind = 1;
                                rpc->pf_guided_need_tok0 = (glen > 0 && r_ptr->guided_need_tok0) ? 1 : 0;
                                if (glen > 0) std::memcpy(rpc->pf_guided_spec, r_ptr->guided_wire_spec.data(), glen);
                            };
                            uint64_t active_est_priv_r[kMaxRanks]{};
                            for (int ar = 0; ar < sched_world; ++ar) {
                                for (int as = 0; as < slots_per_rank; ++as) {
                                    if (slots[ar][as]) active_est_priv_r[ar] += slots[ar][as]->kv_est_private_bytes;
                                }
                            }
                            if (active_prefill) {
                                active_est_priv_r[active_prefill->r] += active_prefill->req->kv_est_private_bytes;
                            }
                            uint64_t max_bypass_admitted_id = 0;
                            bool any_bp_admitted = false;

                            for (size_t si : bplan.selected_indices) {
                                if (active_count + 1 >= max_conc) break;
                                auto target_req = snap[si];
                                // Atomically pop target_req from pending_q if still queued & live
                                bool popped = false;
                                {
                                    std::lock_guard lk(q_mu);
                                    for (auto it = pending_q.begin(); it != pending_q.end(); ++it) {
                                        if (*it == target_req) {
                                            pending_q.erase(it);
                                            popped = true;
                                            break;
                                        }
                                    }
                                    pending_gauge.store(int(pending_q.size()), std::memory_order_relaxed);
                                }
                                if (!popped || target_req->cancelled.load(std::memory_order_acquire)) continue;

                                auto requeue_bp = [&](std::shared_ptr<RequestState>&& r_back) {
                                    std::lock_guard lk(q_mu);
                                    pending_q.push_front(std::move(r_back));
                                    pending_gauge.store(int(pending_q.size()), std::memory_order_relaxed);
                                };

                                const size_t plen = target_req->prompt_ids.size();
                                const int64_t inc_toks = int64_t(plen);
                                KvBudgetInfo live_b = engine.kv_budget();
                                const int target_total = DecodeReservePolicy::target_total_tokens(
                                    int(plen), target_req->max_tokens, gen_seq_cap);
                                const int est_total = DecodeReservePolicy::initial_reserve_tokens(
                                    int(plen), target_req->max_tokens, gen_seq_cap,
                                    engine.kv_paged_enabled() ? live_b.total_frames : 0);
                                if (engine.kv_paged_enabled() && live_b.total_frames > 0 && est_total <= 0) {
                                    target_req->push_token(-1, true, "length");
                                    continue;
                                }
                                const int need_pages = KvGeometry::pages_for_tokens(est_total);
                                const int rad_probe = (pfx_enabled && pfx_radix_en && pfx_shm_share_en)
                                                          ? probe_hit_len(target_req->prompt_ids)
                                                          : 0;
                                ParkResumeMatch pm;
                                int pm_r = 0;
                                if (lazy_park_enabled) {
                                    for (int rr = 0; rr < sched_world; ++rr) {
                                        const auto cand = lazy_parks[size_t(rr)].find_best_resume(
                                            target_req->prompt_ids, pinned_prefill_slot_for(rr), nullptr);
                                        if (cand.found && (!pm.found || cand.resume_pos > pm.resume_pos)) {
                                            pm = cand;
                                            pm_r = rr;
                                        }
                                    }
                                }
                                const bool park_delta_ok =
                                    pm.found && pm.resume_pos > 0 && pm.resume_pos < int(plen) &&
                                    (int(plen) - pm.resume_pos) <= srpt_cfg.bypass_max_delta;
                                const bool avoid_multi_dp_park = BorrowAndParkPolicy::should_prefer_radix_over_multi_dp_park(
                                    single_dp, engine.host_kv_offload_enabled(), park_delta_ok,
                                    int(plen), pm.resume_pos, rad_probe,
                                    engine.decode_linear_token_cap(), PrefixKvLayout::kBlockTokens);
                                bool use_park_resume = park_delta_ok && (pm.resume_pos >= rad_probe) && !avoid_multi_dp_park;
                                if (use_park_resume) {
                                    const auto& pmeta = lazy_parks[size_t(pm_r)].slot_meta(pm.slot);
                                    if (pmeta.replay_min_pos != 0 && (pm.resume_pos - pmeta.replay_min_pos) < 128) {
                                        use_park_resume = false;
                                    }
                                }

                                // On single_dp (4c TP4), any <64K (<= dec_min_cap_cfg) request can bypass directly
                                // via 1-shot CMD_PREFILL_SLICE on its own slot s (zero dummy_slot / PrefillStage
                                // conflict!), unlocking BOTH non-full_40l Radix block hits AND 129..512-tok tails!
                                const bool can_direct_slice_bp =
                                    single_dp && (int(plen) <= engine.decode_linear_token_cap());
                                PrefixRadixDir::MatchResult radix_hit;
                                bool use_radix_bp = false;
                                if (!use_park_resume && rad_probe > 0 && pfx_enabled && pfx_radix_en) {
                                    radix_hit = radix_dir.find_best(target_req->prompt_ids, server_replay_tail(), nullptr);
                                    if (!radix_hit.evicted_slots.empty()) dispatch_local_evicts(radix_hit.evicted_slots);
                                    sync_radix_gauges();
                                    use_radix_bp =
                                        radix_hit.found &&
                                        (radix_hit.full_40l || can_direct_slice_bp) &&
                                        radix_hit.ckpt_slot >= 0 &&
                                        radix_hit.ckpt_bytes > 0 &&
                                        !radix_hit.block_slots.empty() &&
                                        radix_hit.prefix_len > 0 &&
                                        radix_hit.prefix_len < int(plen) &&
                                        (int(plen) - radix_hit.prefix_len) <= srpt_cfg.bypass_max_delta &&
                                        (!radix_hit.full_40l || radix_hit.replay_min_pos == 0 ||
                                         (radix_hit.prefix_len - radix_hit.replay_min_pos) >= 128);
                                }
                                const bool use_cold_bp =
                                    !use_park_resume && !use_radix_bp && (plen <= size_t(srpt_cfg.bypass_max_delta));
                                if (!use_park_resume && !use_radix_bp && !use_cold_bp) {
                                    target_req->hol_bypass_skip_ap_id = ap_id;
                                    requeue_bp(std::move(target_req));
                                    continue;
                                }

                                const int hit_eff = use_park_resume ? pm.resume_pos : (use_radix_bp ? radix_hit.prefix_len : 0);
                                const int priv_toks = std::max(0, est_total - hit_eff);
                                const uint64_t est_priv_b = uint64_t(priv_toks) * 720ull;

                                // Pick target rank cleanly (never touching full ranks or active_prefill's pinned slot!)
                                int target_r = -1;
                                if (use_park_resume) {
                                    target_r = pm_r;
                                } else if (sched_world <= 1) {
                                    target_r = (rank_load[0] < slots_per_rank) ? 0 : -1;
                                } else {
                                    int best_load = 1000000;
                                    int64_t best_kv = std::numeric_limits<int64_t>::max();
                                    for (int rr = 0; rr < sched_world; ++rr) {
                                        if (rank_load[rr] >= slots_per_rank) continue;
                                        if (target_r < 0 || rank_load[rr] < best_load ||
                                            (rank_load[rr] == best_load && rank_kv_tokens[rr] < best_kv)) {
                                            target_r = rr;
                                            best_load = rank_load[rr];
                                            best_kv = rank_kv_tokens[rr];
                                        }
                                    }
                                }
                                if (target_r < 0) {
                                    requeue_bp(std::move(target_req));
                                    continue;
                                }

                                const int need_slots_req = use_park_resume ? 0 : 1;
                                const int protect_slot = use_park_resume ? pm.slot : -1;
                                const int delta_pages = use_park_resume
                                    ? std::max(0, need_pages - lazy_parks[size_t(target_r)].slot_meta(pm.slot).pages_reserved)
                                    : need_pages;
                                const uint64_t delta_host_bytes = use_park_resume
                                    ? uint64_t(std::max(0, est_total - pm.committed_len)) * 720ull
                                    : est_priv_b;

                                if (lazy_park_enabled) {
                                    const int ev_cnt = reclaim_parked_for(
                                        target_r, need_slots_req, delta_pages, delta_host_bytes,
                                        /*need_stage_frames=*/0, /*batch_res_pages_cur=*/0,
                                        active_est_priv_r[target_r], /*batch_est_priv_cur=*/0ull,
                                        protect_slot, /*stage_need_includes_pages=*/true);
                                    if (ev_cnt > 0) live_b = engine.kv_budget();
                                }
                                // 4B admission guards (exact parity with Section 2!)
                                if (engine.kv_paged_enabled() && rank_admit_free_now(target_r) < delta_pages) {
                                    admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
                                    requeue_bp(std::move(target_req));
                                    continue;
                                }
                                if (engine.host_kv_offload_enabled() && live_b.host_private_budget_bytes > 0) {
                                    const uint64_t base_priv_now = std::max(rank_host_priv_now(target_r), active_est_priv_r[target_r]);
                                    if (base_priv_now + delta_host_bytes > live_b.host_private_budget_bytes) {
                                        admit_4b_host_defers.fetch_add(1, std::memory_order_relaxed);
                                        requeue_bp(std::move(target_req));
                                        continue;
                                    }
                                }
                                if (engine.host_kv_offload_enabled()) {
                                    const double waited_s = std::chrono::duration<double>(bp_now - target_req->t_enqueued).count();
                                    const int cl2_toks = std::max(0, int(plen) - hit_eff);
                                    const double cl2_max_defer_s =
                                        (srpt_cfg.aging_sec > 0.0) ? srpt_cfg.aging_sec : PcieBackpressureController::kMaxDeferSec;
                                    if (pcie_bp.should_defer_long_request(cl2_toks, waited_s, cl2_max_defer_s)) {
                                        admit_4b_cl2_defers.fetch_add(1, std::memory_order_relaxed);
                                        requeue_bp(std::move(target_req));
                                        continue;
                                    }
                                }
                                if (engine.kv_paged_enabled() &&
                                    KvGeometry::pages_for_tokens(int(plen) + Dsv41Engine::kVerifyBlockK) > need_pages) {
                                    target_req->hol_bypass_skip_ap_id = ap_id;
                                    requeue_bp(std::move(target_req));
                                    continue;
                                }

                                int r = target_r;
                                int s = -1;
                                if (use_park_resume) {
                                    s = pm.slot;
                                    if (engine.kv_paged_enabled()) {
                                        rpc->res_target_rank = single_dp ? -1 : r;
                                        rpc->res_slot = s;
                                        rpc->res_tokens = est_total;
                                        dispatch_cmd(CMD_KV_RESERVE);
                                        bool all_ok = true;
                                        for (int wr = r * tp_sz; wr < std::min(world_size, (r + 1) * tp_sz); ++wr) {
                                            if (!rpc->res_ok[wr]) { all_ok = false; break; }
                                        }
                                        if (!all_ok) {
                                            rpc->res_target_rank = single_dp ? -1 : r;
                                            rpc->res_slot = s;
                                            rpc->res_tokens = pm.committed_len;
                                            dispatch_cmd(CMD_KV_RESERVE);
                                            admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
                                            requeue_bp(std::move(target_req));
                                            continue;
                                        }
                                        target_req->kv_reserved_pages = need_pages;
                                    }
                                    target_req->kv_reserved_tokens = est_total;
                                    target_req->kv_target_total_tokens = target_total;
                                    ParkedSlotMeta taken = lazy_parks[size_t(r)].take_for_resume(s, mono_now_ns());
                                    target_req->prefix_lease_id = taken.prefix_lease_id;
                                    target_req->prefix_pin_id = taken.prefix_pin_id;
                                    target_req->prefix_pin_owner_id = taken.prefix_pin_owner_id;
                                    if (target_req->prefix_pin_id != 0 && pfx_radix_en) {
                                        if (!radix_dir.set_pin_running(target_req->prefix_pin_owner_id,
                                                                       target_req->prefix_pin_id, /*is_running=*/true)) {
                                            target_req->prefix_pin_id = 0;
                                            target_req->prefix_pin_owner_id = 0;
                                        }
                                        sync_radix_gauges();
                                    }
                                    target_req->kv_est_private_bytes = taken.est_private_bytes + delta_host_bytes;
                                    active_est_priv_r[r] += delta_host_bytes;
                                    if (cb_cfg.enabled) {
                                        target_req->cb.init(cb_cfg, target_req->id);
                                        target_req->cb_tokens.clear();
                                    }
                                    rpc->pf_target_rank = single_dp ? -1 : r;
                                    rpc->pf_target_slot = s;
                                    rpc->pf_reset_slot = 0;
                                    rpc->pf_start_off = pm.resume_pos;
                                    rpc->pf_n_tokens = int32_t(plen);
                                    std::memcpy(rpc->pf_tokens, target_req->prompt_ids.data(), plen * sizeof(int32_t));
                                    active_prefill->rpc_tokens_dirty = true;
                                    fill_guided_rpc_bp(target_req);
                                    dispatch_cmd(CMD_SLOT_PREPARE);
                                    ++rank_load[r];
                                    rank_kv_tokens[r] += inc_toks;
                                    target_req->kv_tokens_accounted = inc_toks;
                                    target_req->prefilling = true;
                                    target_req->pf_off = pm.resume_pos;
                                    target_req->pf_need_reset = false;
                                    target_req->pos = pm.resume_pos;
                                    target_req->replay_min_pos = taken.replay_min_pos;
                                    target_req->last_saved_pfx_len = std::min(taken.last_saved_pfx_len, pm.resume_pos);
                                    target_req->record_queue_wait_at(std::chrono::steady_clock::now());
                                    target_req->cached_prompt_tokens.store(pm.resume_pos, std::memory_order_relaxed);
                                    target_req->cache_source.store(uint8_t(PromptCacheSource::Parked), std::memory_order_relaxed);
                                    target_req->restore_us.store(0ull, std::memory_order_relaxed);
                                    target_req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                                    target_req->tail_prefill_us.store(0ull, std::memory_order_relaxed);
                                    target_req->prefill_stage_used.store(false, std::memory_order_relaxed);
                                    target_req->c1_replicated = false;
                                    slots[r][s] = target_req;
                                    ++active_count;
                                    ++active_prefill->bypasses_since_slice;
                                    srpt_hol_bypasses_total.fetch_add(1, std::memory_order_relaxed);
                                    park_resumes_total.fetch_add(1, std::memory_order_relaxed);
                                    if (pfx_enabled) {
                                        pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                                        pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                                        pfx_saved_toks_gauge.fetch_add(uint64_t(pm.resume_pos), std::memory_order_relaxed);
                                        pfx_last_restore_us_gauge.store(0ull, std::memory_order_relaxed);
                                        pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
                                    }
                                    sync_park_gauges();
                                    max_bypass_admitted_id = std::max(max_bypass_admitted_id, target_req->id);
                                    any_bp_admitted = true;
                                    continue;
                                }

                                // Non-parked bypass (Radix full_40l short-tail OR Cold short prompt <= bypass_max_delta)
                                if (lazy_park_enabled) {
                                    int disp_src = -1, disp_dst = -1;
                                    const int target_s = lazy_parks[size_t(r)].find_slot_for_new_active(
                                        pinned_prefill_slot_for(r), disp_src, disp_dst);
                                    if (target_s < 0) {
                                        requeue_bp(std::move(target_req));
                                        continue;
                                    }
                                    if (disp_src >= 0 && disp_dst >= 0) {
                                        displace_parked_to_free(r, disp_src, disp_dst, mono_now_ns());
                                    }
                                    s = target_s;
                                } else if (!find_best_free(r, s, inc_toks)) {
                                    requeue_bp(std::move(target_req));
                                    continue;
                                }
                                if (engine.kv_paged_enabled()) {
                                    rpc->res_target_rank = single_dp ? -1 : r;
                                    rpc->res_slot = s;
                                    rpc->res_tokens = est_total;
                                    dispatch_cmd(CMD_KV_RESERVE);
                                    bool all_ok = true;
                                    for (int wr = r * tp_sz; wr < std::min(world_size, (r + 1) * tp_sz); ++wr) {
                                        if (!rpc->res_ok[wr]) { all_ok = false; break; }
                                    }
                                    if (!all_ok) {
                                        rpc->rel_target_rank = single_dp ? -1 : r;
                                        rpc->rel_slot = s;
                                        dispatch_cmd(CMD_SLOT_RELEASE);
                                        admit_4b_page_defers.fetch_add(1, std::memory_order_relaxed);
                                        requeue_bp(std::move(target_req));
                                        continue;
                                    }
                                    target_req->kv_reserved_pages = need_pages;
                                }
                                target_req->kv_reserved_tokens = est_total;
                                target_req->kv_target_total_tokens = target_total;
                                if (cb_cfg.enabled) {
                                    target_req->cb.init(cb_cfg, target_req->id);
                                    target_req->cb_tokens.clear();
                                }

                                if (use_radix_bp) {
                                    const bool use_direct_slice_radix =
                                        can_direct_slice_bp &&
                                        (!radix_hit.full_40l || (int(plen) - radix_hit.prefix_len) > 128);
                                    if (pfx_shm_share_en && engine.host_kv_offload_enabled() && radix_hit.ckpt_id != 0) {
                                        target_req->prefix_lease_id = radix_dir.acquire_lease_for_ckpt(radix_hit.ckpt_id);
                                    }
                                    if (radix_hit.ckpt_id != 0) {
                                        update_req_radix_pin(target_req, radix_hit.ckpt_id, /*running=*/true);
                                    }
                                    sync_radix_gauges();
                                    const auto t_rst0 = std::chrono::steady_clock::now();
                                    target_req->record_queue_wait_at(t_rst0);
                                    rpc->pf_vl_span_cnt = 0;
                                    rpc->pf_n_tokens = int32_t(plen);
                                    std::memcpy(rpc->pf_tokens, target_req->prompt_ids.data(), plen * sizeof(int32_t));
                                    active_prefill->rpc_tokens_dirty = true;
                                    rpc->pfx_use_radix = 1;
                                    rpc->pfx_shm_share = pfx_shm_share_en ? 1 : 0;
                                    rpc->pfx_slot = s;
                                    rpc->pfx_owner_rank = single_dp ? -1 : r;
                                    rpc->pfx_len = radix_hit.prefix_len;
                                    rpc->pfx_replay_min_pos = radix_hit.replay_min_pos;
                                    rpc->pfx_full_40l = radix_hit.full_40l ? 1 : 0;
                                    rpc->pfx_num_blocks = int32_t(radix_hit.block_slots.size());
                                    rpc->pfx_ckpt_slot = radix_hit.ckpt_slot;
                                    rpc->pfx_ckpt_bytes = radix_hit.ckpt_bytes;
                                    for (size_t b = 0; b < radix_hit.block_slots.size(); ++b) {
                                        rpc->pfx_block_slots[b] = radix_hit.block_slots[b];
                                    }
                                    if (use_direct_slice_radix) {
                                        rpc->pf_guided_bind = 0;
                                        rpc->pf_guided_len = 0;
                                        rpc->pf_guided_need_tok0 = 0;
                                    } else {
                                        fill_guided_rpc_bp(target_req);
                                    }
                                    dispatch_cmd(CMD_PREFIX_LOAD);
                                    if (rpc->pfx_load_ok == 0) {
                                        // Clean rollback on worker load failure
                                        if (engine.kv_paged_enabled() || engine.host_kv_offload_enabled()) {
                                            rpc->rel_target_rank = single_dp ? -1 : r;
                                            rpc->rel_slot = s;
                                            dispatch_cmd(CMD_SLOT_RELEASE);
                                            target_req->kv_reserved_pages = 0;
                                            target_req->kv_reserved_tokens = 0;
                                        }
                                        if (target_req->prefix_lease_id != 0 || target_req->prefix_pin_id != 0) {
                                            std::vector<PrefixRadixDir::EvictedSlot> rev;
                                            if (target_req->prefix_lease_id != 0) {
                                                radix_dir.release_lease(target_req->prefix_lease_id, &rev);
                                                target_req->prefix_lease_id = 0;
                                            }
                                            if (target_req->prefix_pin_id != 0) {
                                                radix_dir.release_pin(target_req->prefix_pin_owner_id, target_req->prefix_pin_id, &rev);
                                                target_req->prefix_pin_id = 0;
                                                target_req->prefix_pin_owner_id = 0;
                                            }
                                            if (!rev.empty()) dispatch_local_evicts(rev);
                                            sync_radix_gauges();
                                        }
                                        pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                                        target_req->hol_bypass_skip_ap_id = ap_id;
                                        requeue_bp(std::move(target_req));
                                        continue;
                                    }
                                    if (prompt_lookup_enabled &&
                                        radix_hit.prefix_len >= int(shared_lookup_pool.min_prefix_tokens())) {
                                        const PrefixHash128 ph = PrefixHash128::advance(
                                            PrefixHash128::seed(), target_req->prompt_ids.data(), radix_hit.prefix_len);
                                        shared_lookup_pool.register_prefix(ph.h1, ph.h2, target_req->prompt_ids.data(),
                                                                           size_t(radix_hit.prefix_len));
                                        target_req->own_prefix_hash_h1 = ph.h1;
                                        target_req->own_prefix_hash_h2 = ph.h2;
                                    }
                                    const uint64_t rst_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                        std::chrono::steady_clock::now() - t_rst0).count());
                                    pfx_last_restore_us_gauge.store(rst_us, std::memory_order_relaxed);
                                    pfx_total_restore_us_gauge.fetch_add(rst_us, std::memory_order_relaxed);
                                    pfx_restore_count_gauge.fetch_add(1, std::memory_order_relaxed);
                                    pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                                    pfx_hits_gauge.fetch_add(1, std::memory_order_relaxed);
                                    pfx_saved_toks_gauge.fetch_add(uint64_t(radix_hit.prefix_len), std::memory_order_relaxed);
                                    if (lazy_park_enabled) {
                                        lazy_parks[size_t(r)].mark_active(s, mono_now_ns());
                                        sync_park_gauges();
                                    }
                                    target_req->kv_est_private_bytes = delta_host_bytes;
                                    active_est_priv_r[r] += delta_host_bytes;
                                    ++rank_load[r];
                                    rank_kv_tokens[r] += inc_toks;
                                    target_req->kv_tokens_accounted = inc_toks;
                                    target_req->cached_prompt_tokens.store(radix_hit.prefix_len, std::memory_order_relaxed);
                                    target_req->cache_source.store(uint8_t(PromptCacheSource::Radix), std::memory_order_relaxed);
                                    target_req->restore_us.store(rst_us, std::memory_order_relaxed);
                                    target_req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                                    target_req->tail_prefill_us.store(0ull, std::memory_order_relaxed);
                                    target_req->prefill_stage_used.store(false, std::memory_order_relaxed);
                                    target_req->c1_replicated = false;
                                    if (use_direct_slice_radix) {
                                        rpc->pf_target_rank = r;
                                        rpc->pf_target_slot = s;
                                        rpc->pf_n_tokens = int32_t(plen);
                                        rpc->pf_replicate_slot0 = 0;
                                        rpc->pf_want_prompt_logprobs = 0;
                                        rpc->pf_use_dummy = 0;
                                        rpc->pf_start_off = radix_hit.prefix_len;
                                        rpc->pf_end_off = int32_t(plen);
                                        rpc->pf_replay_min_pos = radix_hit.replay_min_pos;
                                        rpc->pf_reset_slot = 0;
                                        rpc->pf_is_final_slice = 1;
                                        rpc->pf_interior_cnt = 0;
                                        rpc->pf_sp = target_req->sp;
                                        rpc->pf_sp.seed = target_req->next_seed();
                                        rpc->pf_stage_upload_us = 0;
                                        rpc->pf_stage_used = 0;
                                        fill_guided_rpc_bp(target_req);
                                        const auto t_pf0 = std::chrono::steady_clock::now();
                                        dispatch_cmd(CMD_PREFILL_SLICE);
                                        const uint64_t pf_wall_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - t_pf0).count());
                                        const uint64_t up_us = rpc->pf_stage_upload_us;
                                        target_req->stage_upload_us.store(up_us, std::memory_order_relaxed);
                                        target_req->tail_prefill_us.store((pf_wall_us > up_us) ? (pf_wall_us - up_us) : 0ull,
                                                                          std::memory_order_relaxed);
                                        if (rpc->pf_stage_used != 0) target_req->prefill_stage_used.store(true, std::memory_order_relaxed);
                                        target_req->prefilling = false;
                                        target_req->pf_off = int(plen);
                                        target_req->pf_need_reset = false;
                                        target_req->pos = int(plen);
                                        target_req->replay_min_pos = rpc->pf_replay_min_pos;
                                        target_req->last_saved_pfx_len = radix_hit.prefix_len;
                                        slots[r][s] = target_req;
                                        ++active_count;
                                        active_gauge.store(active_count, std::memory_order_relaxed);
                                        if (deliver_first_token(r, s, rpc->out_tokens[r][s], rpc->out_logprobs[r][s],
                                                                /*defer_free=*/false)) {
                                            free_slot(r, s, /*allow_post_decode=*/false);
                                        }
                                    } else {
                                        target_req->prefilling = true;
                                        target_req->pf_off = radix_hit.prefix_len;
                                        target_req->pf_need_reset = false;
                                        target_req->pos = radix_hit.prefix_len;
                                        target_req->replay_min_pos = radix_hit.replay_min_pos;
                                        target_req->last_saved_pfx_len = radix_hit.prefix_len;
                                        slots[r][s] = target_req;
                                        ++active_count;
                                    }
                                    ++active_prefill->bypasses_since_slice;
                                    srpt_hol_bypasses_total.fetch_add(1, std::memory_order_relaxed);
                                    max_bypass_admitted_id = std::max(max_bypass_admitted_id, target_req->id);
                                    any_bp_admitted = true;
                                } else {
                                    // Cold short prompt bypass (plen <= srpt_cfg.bypass_max_delta)
                                    const bool use_direct_slice_cold = can_direct_slice_bp && (plen > 128u);
                                    if (lazy_park_enabled) {
                                        lazy_parks[size_t(r)].mark_active(s, mono_now_ns());
                                        sync_park_gauges();
                                    }
                                    target_req->kv_est_private_bytes = delta_host_bytes;
                                    active_est_priv_r[r] += delta_host_bytes;
                                    ++rank_load[r];
                                    rank_kv_tokens[r] += inc_toks;
                                    target_req->kv_tokens_accounted = inc_toks;
                                    target_req->cache_source.store(uint8_t(PromptCacheSource::None), std::memory_order_relaxed);
                                    target_req->restore_us.store(0ull, std::memory_order_relaxed);
                                    target_req->stage_upload_us.store(0ull, std::memory_order_relaxed);
                                    target_req->tail_prefill_us.store(0ull, std::memory_order_relaxed);
                                    target_req->prefill_stage_used.store(false, std::memory_order_relaxed);
                                    target_req->c1_replicated = false;
                                    if (use_direct_slice_cold) {
                                        const auto t_pf0 = std::chrono::steady_clock::now();
                                        target_req->record_queue_wait_at(t_pf0);
                                        rpc->pf_vl_span_cnt = 0;
                                        rpc->pf_target_rank = r;
                                        rpc->pf_target_slot = s;
                                        rpc->pf_n_tokens = int32_t(plen);
                                        std::memcpy(rpc->pf_tokens, target_req->prompt_ids.data(), plen * sizeof(int32_t));
                                        active_prefill->rpc_tokens_dirty = true;
                                        rpc->pf_replicate_slot0 = 0;
                                        rpc->pf_want_prompt_logprobs = 0;
                                        rpc->pf_use_dummy = 0;
                                        rpc->pf_start_off = 0;
                                        rpc->pf_end_off = int32_t(plen);
                                        rpc->pf_replay_min_pos = 0;
                                        rpc->pf_reset_slot = 1;
                                        rpc->pf_is_final_slice = 1;
                                        rpc->pf_interior_cnt = 0;
                                        rpc->pf_sp = target_req->sp;
                                        rpc->pf_sp.seed = target_req->next_seed();
                                        rpc->pf_stage_upload_us = 0;
                                        rpc->pf_stage_used = 0;
                                        fill_guided_rpc_bp(target_req);
                                        dispatch_cmd(CMD_PREFILL_SLICE);
                                        const uint64_t pf_wall_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - t_pf0).count());
                                        const uint64_t up_us = rpc->pf_stage_upload_us;
                                        target_req->stage_upload_us.store(up_us, std::memory_order_relaxed);
                                        target_req->tail_prefill_us.store((pf_wall_us > up_us) ? (pf_wall_us - up_us) : 0ull,
                                                                          std::memory_order_relaxed);
                                        if (rpc->pf_stage_used != 0) target_req->prefill_stage_used.store(true, std::memory_order_relaxed);
                                        target_req->prefilling = false;
                                        target_req->pf_off = int(plen);
                                        target_req->pf_need_reset = false;
                                        target_req->pos = int(plen);
                                        target_req->replay_min_pos = rpc->pf_replay_min_pos;
                                        slots[r][s] = target_req;
                                        ++active_count;
                                        active_gauge.store(active_count, std::memory_order_relaxed);
                                        if (deliver_first_token(r, s, rpc->out_tokens[r][s], rpc->out_logprobs[r][s],
                                                                /*defer_free=*/false)) {
                                            free_slot(r, s, /*allow_post_decode=*/false);
                                        }
                                    } else {
                                        bool need_reset_in_dp = true;
                                        if (!target_req->guided_wire_spec.empty() || target_req->sp.has_penalties()) {
                                            rpc->pf_target_rank = single_dp ? -1 : r;
                                            rpc->pf_target_slot = s;
                                            rpc->pf_reset_slot = 1;
                                            rpc->pf_start_off = -1;
                                            rpc->pf_n_tokens = int32_t(plen);
                                            std::memcpy(rpc->pf_tokens, target_req->prompt_ids.data(), plen * sizeof(int32_t));
                                            active_prefill->rpc_tokens_dirty = true;
                                            fill_guided_rpc_bp(target_req);
                                            dispatch_cmd(CMD_SLOT_PREPARE);
                                            need_reset_in_dp = false;
                                        }
                                        target_req->prefilling = true;
                                        target_req->pf_off = 0;
                                        target_req->pf_need_reset = need_reset_in_dp;
                                        target_req->pos = 0;
                                        target_req->replay_min_pos = 0;
                                        target_req->record_queue_wait_at(std::chrono::steady_clock::now());
                                        slots[r][s] = target_req;
                                        ++active_count;
                                    }
                                    ++active_prefill->bypasses_since_slice;
                                    srpt_hol_bypasses_total.fetch_add(1, std::memory_order_relaxed);
                                    if (pfx_enabled) {
                                        pfx_prompt_toks_gauge.fetch_add(uint64_t(plen), std::memory_order_relaxed);
                                        pfx_misses_gauge.fetch_add(1, std::memory_order_relaxed);
                                    }
                                    max_bypass_admitted_id = std::max(max_bypass_admitted_id, target_req->id);
                                    any_bp_admitted = true;
                                }
                            }
                            if (any_bp_admitted) {
                                if (slots[0][0]) slots[0][0]->c1_replicated = false;
                                active_gauge.store(active_count, std::memory_order_relaxed);
                                sync_kv_tokens_gauge();
                                if (lazy_park_enabled) run_lazy_park_compaction(mono_now_ns());
                                // Advance skip-patience counter for any strictly older waiting request bypassed by this wave
                                std::lock_guard lk(q_mu);
                                for (auto& r : pending_q) {
                                    if (r && r->id < max_bypass_admitted_id) ++r->srpt_passed_over;
                                }
                            }
                        }
                    }
                }
            }

            // 2b. Advance ActivePrefill by up to 1 resumable slice (staged in dummy_slot, zero decode interference!)
            last_prefill_slice_ms = 0.0;
            if (active_prefill) {
                auto cancel_active_prefill = [&]() {
                    auto& apc = *active_prefill;
                    // Phase 6 W2.3 (Gaudi2-dsv41 010d8c6): Cancel(save_prefix=True) preserves already-prefilled
                    // blocks/checkpoint on client disconnect BEFORE releasing slot KV!
                    if (!apc.req->stop_keep_cache.load(std::memory_order_relaxed) && async_snap_worker.running()) {
                        async_snap_worker.cancel_queued_for_req(apc.req->id);
                    }
                    if (apc.req->stop_keep_cache.load(std::memory_order_relaxed) && !apc.req->cb_tripped &&
                        pfx_enabled && pfx_radix_en && apc.req->req_prompt_logprobs < 0 &&
                        apc.off >= PrefixKvLayout::kBlockTokens) {
                        const bool can_40l = (apc.replay_min_pos == 0) || ((apc.off - apc.replay_min_pos) >= 128);
                        const int p_save = can_40l ? (apc.off & ~1)
                                                   : ((apc.off / PrefixKvLayout::kBlockTokens) * PrefixKvLayout::kBlockTokens);
                        const int swa_max_gap = engine.prefix_kv_layout().prefix_compact_swa
                                                    ? (PrefixKvLayout::kWinCap - PrefixKvLayout::kSwaActRows)
                                                    : 128;
                        const bool swa_ok = (apc.off - p_save) <= swa_max_gap;
                        const bool rank_ok = pfx_shm_share_en || apc.use_dummy;
                        if (p_save >= PrefixKvLayout::kBlockTokens && p_save > apc.req->last_saved_pfx_len &&
                            swa_ok && rank_ok) {
                            if (apc.rpc_tokens_dirty) {
                                std::memcpy(rpc->pf_tokens, apc.req->prompt_ids.data(),
                                            size_t(apc.total) * sizeof(int32_t));
                                rpc->pf_n_tokens = apc.total;
                                set_rpc_vl_spans(apc.req->vl_rpc_spans);
                                apc.rpc_tokens_dirty = false;
                            }
                            const int pf_slot = apc.use_dummy ? dummy_slot : apc.s;
                            const int owner_r = (apc.use_dummy || single_dp) ? -1 : apc.r;
                            if (maybe_save_prefix(pf_slot, owner_r, apc.req->prompt_ids.data(), p_save,
                                                  apc.replay_min_pos, /*full_40l=*/can_40l,
                                                  /*is_post_decode=*/false, nullptr, nullptr, nullptr,
                                                  apc.req->vl_prefix_spans.empty() ? nullptr : &apc.req->vl_prefix_spans)) {
                                apc.req->last_saved_pfx_len = p_save;
                                pfx_cancel_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                            }
                        }
                    }
                    apc.req->release_vl_shm();
                    if (engine.kv_paged_enabled() || engine.host_kv_offload_enabled() || apc.req->prefix_lease_id != 0) {
                        if (apc.use_dummy) {
                            rpc->rel_target_rank = -1;
                            rpc->rel_slot = dummy_slot;
                            dispatch_cmd(CMD_SLOT_RELEASE);
                            if (apc.req->kv_reserved_pages > 0) {
                                rpc->rel_target_rank = single_dp ? -1 : apc.r;
                                rpc->rel_slot = apc.s;
                                dispatch_cmd(CMD_SLOT_RELEASE);
                                apc.req->kv_reserved_pages = 0;
                                apc.req->kv_reserved_tokens = 0;
                            }
                        } else {
                            rpc->rel_target_rank = single_dp ? -1 : apc.r;
                            rpc->rel_slot = apc.s;
                            dispatch_cmd(CMD_SLOT_RELEASE);
                            apc.req->kv_reserved_pages = 0;
                            apc.req->kv_reserved_tokens = 0;
                        }
                    }
                    if ((apc.req->prefix_lease_id != 0 || apc.req->prefix_pin_id != 0) && pfx_radix_en) {
                        std::vector<PrefixRadixDir::EvictedSlot> lease_ev;
                        if (apc.req->prefix_lease_id != 0) {
                            radix_dir.release_lease(apc.req->prefix_lease_id, &lease_ev);
                            apc.req->prefix_lease_id = 0;
                        }
                        if (apc.req->prefix_pin_id != 0) {
                            radix_dir.release_pin(apc.req->prefix_pin_owner_id, apc.req->prefix_pin_id, &lease_ev);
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
                    active_prefill.reset();
                    if (lazy_park_enabled) run_lazy_park_compaction(mono_now_ns());
                };
                const auto t_pf_slice_start = std::chrono::steady_clock::now();
                auto& ap = *active_prefill;
                if (ap.req->cancelled.load(std::memory_order_acquire) || stop_sched.load(std::memory_order_acquire)) {
                    cancel_active_prefill();
                } else {
                    // W3.5 S3: Even when active_count == 0, yield at 1 unsplit SP4 macro (8192 tok on TP4,
                    // ~430 ms; 4096 tok on DP8) so a solo 100K-1M cold prefill NEVER locks out newly arriving
                    // short requests in pending_q for 6-30 seconds!
                    const int solo_slice_toks = (chunk_slice_toks > 0)
                        ? (tp4 ? std::max(8192, chunk_slice_toks) : std::max(4096, chunk_slice_toks))
                        : 0;
                    const int cur_slice_toks = (active_count > 0) ? chunk_active_slice_toks : solo_slice_toks;
                    int slice_limit = (cur_slice_toks > 0)
                                          ? std::min(ap.total, ap.off + cur_slice_toks)
                                          : ap.total;
                    if (!single_dp && !ap.use_dummy && engine.host_kv_offload_enabled()) {
                        // Keep multi-DP ResumeParked under host_kv strictly inside dynamic chunk size (<128)
                        // so owner (pos=ap.off) and non-owner dummy (pos=0) always execute lockstep collective sizes!
                        const int dp_res_cap = BorrowAndParkPolicy::dp_resume_slice_cap(engine.decode_linear_token_cap());
                        slice_limit = std::min(slice_limit, ap.off + dp_res_cap);
                    } else {
                        const int absorb_cap = (cur_slice_toks >= 1024) ? 256 : 64;
                        if (slice_limit < ap.total && (ap.total - slice_limit) <= absorb_cap) {
                            // Absorb tiny remainder (e.g. chat template +9 tokens) into the final slice
                            // without ballooning an interactive <=512 anti-stall slice.
                            slice_limit = ap.total;
                        }
                        // Gate 9 anti-stall boundary: align encoder->40L YOCO tail transition strictly to
                        // a 128-token boundary (zero <128 remainder into slow run_forward_dynamic), then
                        // run the 40-layer tail in <=128-token slices (cross-slice overlap-pf128 when >=256 live!).
                        if (cur_slice_toks > 0 && cur_slice_toks <= 512 && ap.total > 512) {
                            const int yoco_tail_128 = ((ap.total - 256) / 128) * 128;
                            if (ap.off < yoco_tail_128 && slice_limit > yoco_tail_128) {
                                slice_limit = yoco_tail_128;
                            } else if (ap.off >= yoco_tail_128) {
                                int tail_lim = std::min(ap.total, ap.off + 128);
                                const bool can_cross_ov = ((ap.off - ap.initial_off) >= 256);
                                if (!can_cross_ov && tail_lim < ap.total && (ap.total - tail_lim) < 128) {
                                    tail_lim = ap.total;
                                }
                                slice_limit = std::min(slice_limit, tail_lim);
                            }
                        }
                    }
                    // Restore rpc->pf_tokens & rpc->pf_vl_spans if a HoL bypass command overwrote the shared RPC buffer.
                    if (ap.rpc_tokens_dirty) {
                        std::memcpy(rpc->pf_tokens, ap.req->prompt_ids.data(), size_t(ap.total) * sizeof(int32_t));
                        set_rpc_vl_spans(ap.req->vl_rpc_spans);
                        ap.rpc_tokens_dirty = false;
                    }
                    rpc->pf_target_rank = ap.r;
                    rpc->pf_target_slot = ap.s;
                    rpc->pf_n_tokens = ap.total;
                    rpc->pf_replicate_slot0 = 0;
                    rpc->pf_want_prompt_logprobs = 0;
                    rpc->pf_use_dummy = ap.use_dummy ? 1 : 0;
                    rpc->pf_sp = ap.req->sp;

                    while (ap.off < slice_limit) {
                        if (ap.req->cancelled.load(std::memory_order_acquire) || stop_sched.load(std::memory_order_acquire)) break;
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
                            const bool is_final = (sub_end == ap.total);
                            if (is_final) {
                                rpc->pf_sp.seed = ap.req->next_seed();
                                const size_t glen = std::min(ap.req->guided_wire_spec.size(), kMaxGuidedSpecBytes);
                                rpc->pf_guided_len = uint32_t(glen);
                                rpc->pf_guided_bind = 1;
                                rpc->pf_guided_need_tok0 = (glen > 0 && ap.req->guided_need_tok0) ? 1 : 0;
                                if (glen > 0) std::memcpy(rpc->pf_guided_spec, ap.req->guided_wire_spec.data(), glen);
                            } else {
                                rpc->pf_guided_len = 0;
                                rpc->pf_guided_bind = 0;
                                rpc->pf_guided_need_tok0 = 0;
                            }
                            rpc->pf_start_off = ap.off;
                            rpc->pf_end_off = sub_end;
                            rpc->pf_replay_min_pos = ap.replay_min_pos;
                            rpc->pf_reset_slot = ap.need_reset ? 1 : 0;
                            const bool can_cross_ov128 = is_final && ((ap.off - ap.initial_off) >= 256);
                            rpc->pf_is_final_slice = (is_final ? 1 : 0) | (can_cross_ov128 ? 2 : 0);
                            rpc->pf_interior_cnt = 0;
                            sp_will_save = (sp_idx >= 0 && !ap.save_points[size_t(sp_idx)].full_40l);
                            if (ap.off == 0 && !ap.interior_pos.empty() && sub_end >= 4096 && (sp_will_save || is_final)) {
                                int cnt = 0;
                                for (int ip : ap.interior_pos) {
                                    if (ip < sub_end && cnt < 4) rpc->pf_interior_pos[cnt++] = ip;
                                }
                                rpc->pf_interior_cnt = cnt;
                                armed_interior = (cnt > 0);
                            }
                            ap.interior_pos.clear();
                            rpc->pf_stage_upload_us = 0;
                            rpc->pf_stage_used = 0;
                            const auto t_slice0 = std::chrono::steady_clock::now();
                            dispatch_cmd(CMD_PREFILL_SLICE);
                            const uint64_t slice_exec_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                std::chrono::steady_clock::now() - t_slice0).count());
                            const uint64_t up_us = rpc->pf_stage_upload_us;
                            ap.req->stage_upload_us.fetch_add(up_us, std::memory_order_relaxed);
                            ap.req->tail_prefill_us.fetch_add((slice_exec_us > up_us) ? (slice_exec_us - up_us) : 0ull,
                                                              std::memory_order_relaxed);
                            if (rpc->pf_stage_used != 0) ap.req->prefill_stage_used.store(true, std::memory_order_relaxed);
                            rpc->pf_interior_cnt = 0;
                            ap.off = sub_end;
                            ap.need_reset = false;
                            ap.bypasses_since_slice = 0;
                            ap.replay_min_pos = rpc->pf_replay_min_pos;
                        }
                        if (sp_idx >= 0) {
                            const auto& sp = ap.save_points[size_t(sp_idx)];
                            const int rt_cfg = server_replay_tail();
                            const int min_21l = (rt_cfg > 0) ? rt_cfg : 256;
                            const bool ok_save = sp.full_40l ? (ap.replay_min_pos == 0 || (sp.len - ap.replay_min_pos) >= 128)
                                                             : ((ap.total - sp.len) >= min_21l);
                            if (ok_save) {
                                const int pf_slot = ap.use_dummy ? dummy_slot : ap.s;
                                const int owner_r = (ap.use_dummy || single_dp) ? -1 : ap.r;
                                maybe_save_prefix(pf_slot, owner_r, ap.req->prompt_ids.data(), sp.len,
                                                  ap.replay_min_pos, sp.full_40l, /*is_post_decode=*/false,
                                                  nullptr, nullptr, nullptr,
                                                  ap.req->vl_prefix_spans.empty() ? nullptr : &ap.req->vl_prefix_spans);
                            }
                            ap.save_points.erase(ap.save_points.begin() + sp_idx);
                        }
                        // Attach zero-cost non-splitting interior checkpoints captured on Rank 0 from sp4_kv_glob!
                        // When no intermediate save point committed Radix blocks yet (e.g. unsplit cold 8K/4K),
                        // defer attachment until do_save_chunked() inserts the full Radix block chain.
                        if (armed_interior && pfx_radix_en && pfx_shm_share_en) {
                            auto caps = engine.take_interior_swa_captures();
                            const auto* ap_vl = ap.req->vl_prefix_spans.empty() ? nullptr : &ap.req->vl_prefix_spans;
                            if (sp_will_save) {
                                for (const auto& cap : caps) {
                                    if (radix_dir.attach_interior_ckpt(ap.req->prompt_ids.data(), cap.prefix_len,
                                                                       /*rmin=*/cap.prefix_len,
                                                                       cap.ckpt_blob.data(), cap.ckpt_blob.size(),
                                                                       nullptr, ap_vl)) {
                                        pfx_interior_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                                    }
                                }
                                sync_radix_gauges();
                            } else {
                                for (auto& cap : caps) ap.pending_interior_caps.push_back(std::move(cap));
                            }
                        }
                    }

                    if (ap.req->cancelled.load(std::memory_order_acquire)) {
                        cancel_active_prefill();
                    } else if (ap.off >= ap.total) {
                        ap.req->release_vl_shm();
                        const bool rep_c1 = !engine.is_dp2_tp4() && (active_count == 0 && ap.r == 0 && ap.s == 0);
                        if (!rep_c1 && slots[0][0]) slots[0][0]->c1_replicated = false;
                        const int32_t first_tok = rpc->out_tokens[ap.r][ap.s];
                        const float first_lp = rpc->out_logprobs[ap.r][ap.s];
                        const int dst_slot = rep_c1 ? 0 : ap.s;
                        const bool use_move_handoff = engine.kv_paged_enabled() || engine.host_kv_offload_enabled();
                        if (ap.use_dummy) {
                            if (use_move_handoff) {
                                // Wave 3 O(1) atomic handoff: swap dummy_slot <-> dst_slot (0 idx_k D2D copy, 0 Host RAM copy!)
                                // and immediately release dummy_slot frames back to IdxPagePool!
                                rpc->move_target_rank = (single_dp || rep_c1) ? -1 : ap.r;
                                rpc->move_slot_a = dummy_slot;
                                rpc->move_slot_b = dst_slot;
                                rpc->move_swap_hist = 0;
                                rpc->move_release_a = 1;
                                rpc->move_dst_reserve_tokens = (ap.req->kv_reserved_tokens > 0)
                                    ? ap.req->kv_reserved_tokens
                                    : DecodeReservePolicy::initial_reserve_tokens(
                                          ap.total, ap.req->max_tokens, gen_seq_cap, 0);
                                dispatch_cmd(CMD_MOVE_SLOT);
                            } else {
                                rpc->copy_src_slot = dummy_slot;
                                rpc->copy_dst_slot = dst_slot;
                                rpc->copy_target_rank = (single_dp || rep_c1) ? -1 : ap.r;
                                rpc->copy_seq_len = ap.total;
                                dispatch_cmd(CMD_COPY_SLOT);
                            }
                        }

                        ap.req->replay_min_pos = ap.replay_min_pos;
                        auto do_save_chunked = [&]() {
                            // Phase 6 W2.3 (Gaudi2-dsv41 010d8c6): Save strictly-before-turn-end even position
                            // strict_prompt_save_pos(total) = (total - 1) & ~1 so exact retry & Turn-2 always hit!
                            if (pfx_enabled && ap.total >= PrefixKvLayout::kBlockTokens) {
                                const int p_save = strict_prompt_save_pos(ap.total);
                                const bool rmin_ok = (ap.replay_min_pos == 0) || ((p_save - ap.replay_min_pos) >= 128);
                                if (p_save >= PrefixKvLayout::kBlockTokens && rmin_ok) {
                                    const int save_slot = (!ap.use_dummy || use_move_handoff) ? dst_slot : dummy_slot;
                                    const int save_owner =
                                        (!ap.use_dummy || use_move_handoff) ? ((single_dp || rep_c1) ? -1 : ap.r) : -1;
                                    uint64_t chunk_cid = 0;
                                    const auto* ap_vl = ap.req->vl_prefix_spans.empty() ? nullptr : &ap.req->vl_prefix_spans;
                                    if (maybe_save_prefix(save_slot, save_owner, ap.req->prompt_ids.data(), p_save,
                                                          ap.replay_min_pos, /*full_40l=*/true, /*is_post_decode=*/false,
                                                          &ap.req->own_prefix_hash_h1, &ap.req->own_prefix_hash_h2,
                                                          &chunk_cid, ap_vl)) {
                                        ap.req->last_saved_pfx_len = p_save;
                                        if (chunk_cid != 0) update_req_radix_pin(ap.req, chunk_cid, /*running=*/true);
                                        if (!ap.pending_interior_caps.empty() && pfx_radix_en && pfx_shm_share_en) {
                                            for (const auto& cap : ap.pending_interior_caps) {
                                                if (radix_dir.attach_interior_ckpt(ap.req->prompt_ids.data(), cap.prefix_len,
                                                                                   /*rmin=*/cap.prefix_len,
                                                                                   cap.ckpt_blob.data(), cap.ckpt_blob.size(),
                                                                                   nullptr, ap_vl)) {
                                                    pfx_interior_saves_gauge.fetch_add(1, std::memory_order_relaxed);
                                                }
                                            }
                                            ap.pending_interior_caps.clear();
                                            sync_radix_gauges();
                                        }
                                    }
                                }
                            }
                        };
                        if (!defer_pfx_save) do_save_chunked();

                        reserved_mask[ap.r][ap.s] = false;
                        slots[ap.r][ap.s] = ap.req;
                        ap.req->c1_replicated = rep_c1;
                        ++active_count;
                        active_gauge.store(active_count, std::memory_order_relaxed);
                        sync_kv_tokens_gauge();
                        const bool need_free_chunked = deliver_first_token(
                            ap.r, ap.s, first_tok, first_lp, /*defer_free=*/defer_pfx_save);
                        if (defer_pfx_save && !ap.req->cancelled.load(std::memory_order_acquire)) {
                            do_save_chunked();
                        }
                        if (need_free_chunked) free_slot(ap.r, ap.s, /*allow_post_decode=*/false);
                        sync_kv_tokens_gauge();
                        active_prefill.reset();
                        if (lazy_park_enabled) run_lazy_park_compaction(mono_now_ns());
                    }
                }
                last_prefill_slice_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_pf_slice_start).count();
            }

            sync_kv_tokens_gauge();
            if (active_count == 0) {
                maybe_reset_cl1_idle();
                continue;
            }

            // 3. Execute Decode step(s) (per-round batched async delivery + unified short prefill + adaptive DSpark!)
            const int seq_guard = use_dspark ? 8 : 1;
            std::vector<PendingDelivery> round_deliveries;
            round_deliveries.reserve(64);
            auto queue_delivery = [&](const std::shared_ptr<RequestState>& req,
                                      const int32_t* toks, const float* lps, int n, bool done, const char* reason) {
                PendingDelivery d;
                d.req = req;
                d.n = n;
                for (int i = 0; i < n; ++i) {
                    d.toks[i] = toks[i];
                    d.lps[i] = lps ? lps[i] : 0.0f;
                }
                d.done = done;
                d.reason = reason;
                round_deliveries.push_back(std::move(d));
            };
            auto deliver_first_token_async = [&](int r, int s, int32_t next_tok, float next_lp,
                                                 bool defer_free = false) -> bool {
                auto req = slots[r][s];
                req->finalize_first_token_timing(std::chrono::steady_clock::now());
                req->pos = int(req->prompt_ids.size());
                if ((!req->ignore_eos && is_stop_tok(next_tok)) || req->cancelled.load(std::memory_order_acquire)) {
                    queue_delivery(req, nullptr, nullptr, 0, true, "stop");
                    if (defer_free) return true;
                    free_slot(r, s, /*allow_post_decode=*/false);
                    return false;
                }
                req->gen_count = 1;
                req->last_tok = next_tok;
                if (cb_cfg.enabled) {
                    req->cb_tokens.push_back(next_tok);
                }
                if (prompt_lookup_enabled) {
                    req->lookup.init(req->prompt_ids.data(), req->prompt_ids.size());
                    req->lookup.append_one(next_tok);
                }
                total_gen_tokens.fetch_add(1, std::memory_order_relaxed);
                bool done = (req->gen_count >= req->max_tokens || req->pos + seq_guard_cfg >= gen_seq_cap);
                const char* first_reason = done ? "length" : nullptr;
                if (cb_cfg.enabled && !done) {
                    const auto act_lg = req->cb.on_step_logits(req->gen_count, {});
                    if (act_lg.halt) {
                        cb_trips_total.fetch_add(1, std::memory_order_relaxed);
                        req->cb_tripped = true;
                        done = true;
                        first_reason = "stop";
                    }
                }
                queue_delivery(req, &next_tok, &next_lp, 1, done, first_reason);
                if (done) {
                    if (defer_free) return true;
                    free_slot(r, s, /*allow_post_decode=*/false);
                }
                return false;
            };
            auto deliver_burst = [&](int r, int s, const int32_t* toks, const float* lps, int n_emit, bool spec_step) {
                auto req = slots[r][s];
                if (spec_step) {
                    total_dspark_tokens.fetch_add(uint64_t(n_emit), std::memory_order_relaxed);
                    total_dspark_slot_steps.fetch_add(1, std::memory_order_relaxed);
                    if (use_dspark && n_emit > 0) {
                        req->ema_acc = (req->spec_rounds == 0)
                                           ? double(n_emit)
                                           : (0.8 * req->ema_acc + 0.2 * double(n_emit));
                        req->spec_rounds += 1;
                        if (n_emit <= 1) {
                            req->low_acc_streak += 1;
                        } else {
                            req->low_acc_streak = 0;
                            req->spec_paused = false;
                            req->pause_steps_left = 0;
                        }
                        if (adaptive_dspark && !req->spec_paused && req->spec_rounds >= 6 &&
                            req->ema_acc < adaptive_dspark_thresh && req->low_acc_streak >= 3) {
                            req->spec_paused = true;
                            req->pause_steps_left = adaptive_probe_steps;
                        }
                    }
                } else if (req->spec_paused) {
                    // Periodic re-probe (Hard No-Go #14 compliant: NEVER permanently clamp/lock out a stream!)
                    if (--req->pause_steps_left <= 0) {
                        req->spec_paused = false;
                        req->low_acc_streak = 0;
                        req->ema_acc = std::max(req->ema_acc, 2.2);
                    }
                }
                // Track exact committed tokens in HPU KV for Post-Decode Radix write-back:
                // anchor_tok (req->last_tok) was committed at pos0 and toks[0..n_emit-2] were ALREADY
                // committed into HPU KV/SWA by dspark_commit/decode_step regardless of mid-step cancel/EOS!
                const size_t prev_gc_sz = req->gen_committed.size();
                if (n_emit > 0) {
                    req->gen_committed.push_back(req->last_tok);
                    for (int k = 0; k + 1 < n_emit; ++k) {
                        req->gen_committed.push_back(toks[k]);
                    }
                }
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
                        done = true;
                        reason = "stop";
                        break;
                    }
                    batch_toks[batch_n] = nt;
                    batch_lps[batch_n] = lp;
                    ++batch_n;
                    req->gen_count += 1;
                    req->last_tok = nt;
                    if (cb_cfg.enabled) {
                        req->cb_tokens.push_back(nt);
                        const auto act_lg = req->cb.on_step_logits(req->gen_count, {});
                        const auto act_lp = act_lg.halt ? CircuitBreakerAction{} : req->cb.on_tokens(req->cb_tokens);
                        if (act_lg.halt || act_lp.halt) {
                            cb_trips_total.fetch_add(1, std::memory_order_relaxed);
                            req->cb_tripped = true;
                            done = true;
                            reason = "stop";
                            break;
                        }
                        if (act_lp.nudge) {
                            cb_nudges_total.fetch_add(1, std::memory_order_relaxed);
                            req->sp.temperature = std::max(req->sp.temperature, 0.7f);
                            req->sp.repetition_penalty = std::max(req->sp.repetition_penalty, 1.15f);
                        }
                    }
                    if (req->gen_count >= req->max_tokens || req->pos + seq_guard >= gen_seq_cap) {
                        done = true;
                        reason = "length";
                        break;
                    }
                }
                if (batch_n > 0) {
                    if (prompt_lookup_enabled) req->lookup.append(batch_toks, size_t(batch_n));
                    total_gen_tokens.fetch_add(uint64_t(batch_n), std::memory_order_relaxed);
                    rank_kv_tokens[r] += int64_t(batch_n);
                    req->kv_tokens_accounted += int64_t(batch_n);
                }
                if (batch_n > 0 || done) queue_delivery(req, batch_toks, batch_lps, batch_n, done, reason);
                // Phase 6 W2.3 + 4C-Serve Item 4: Mid-decode auto-snapshots before </think> & before SWA wrap,
                // with active-batch deferral (default auto: skip mid-batch </think> stall when >=2 decode streams)
                // and non-blocking async CPU/SHM/NVMe finalization!
                if (!done && !req->cb_tripped && pfx_enabled && pfx_radix_en && req->req_prompt_logprobs < 0 &&
                    (pfx_shm_share_en || req->c1_replicated)) {
                    int active_decode_slots = 0;
                    for (int rr = 0; rr < sched_world; ++rr) {
                        for (int ss = 0; ss < slots_per_rank; ++ss) {
                            if (slots[rr][ss] && !slots[rr][ss]->prefilling) ++active_decode_slots;
                        }
                    }
                    const int committed_len = int(req->prompt_ids.size()) + int(req->gen_committed.size());
                    const int owner_r = (req->c1_replicated && !pfx_shm_share_en) ? -1 : r;
                    if (think_end_id >= 0 && !req->think_end_saved) {
                        for (size_t gi = prev_gc_sz; gi < req->gen_committed.size(); ++gi) {
                            if (req->gen_committed[gi] == think_end_id) {
                                req->think_end_saved = true;
                                if (!snap_policy.should_capture_think_snapshot(active_decode_slots)) {
                                    pfx_think_deferred_total.fetch_add(1, std::memory_order_relaxed);
                                    break;
                                }
                                const int p_think = (int(req->prompt_ids.size()) + int(gi)) & ~1;
                                const bool rmin_ok = (req->replay_min_pos == 0) || ((p_think - req->replay_min_pos) >= 128);
                                const int swa_max_gap = engine.prefix_kv_layout().prefix_compact_swa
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
                                    uint64_t think_cid = 0;
                                    if (maybe_save_prefix(s, owner_r, full_toks.data(), p_think, req->replay_min_pos,
                                                          /*full_40l=*/true, /*is_post_decode=*/false,
                                                          nullptr, nullptr, &think_cid,
                                                          req->vl_prefix_spans.empty() ? nullptr : &req->vl_prefix_spans,
                                                          /*allow_async=*/snap_policy.async_finalize,
                                                          /*is_think_save=*/true, req)) {
                                        req->last_saved_pfx_len = p_think;
                                        if (think_cid != 0) update_req_radix_pin(req, think_cid, /*running=*/true);
                                    }
                                }
                                break;
                            }
                        }
                    }
                    if (!req->swa_wrap_saved) {
                        const int p_prompt = strict_prompt_save_pos(int(req->prompt_ids.size()));
                        if (should_flush_prefix_before_swa_wrap(committed_len, p_prompt, req->last_saved_pfx_len)) {
                            req->swa_wrap_saved = true;
                            const bool rmin_ok = (req->replay_min_pos == 0) || ((p_prompt - req->replay_min_pos) >= 128);
                            uint64_t swa_cid = 0;
                            if (rmin_ok && snap_policy.should_capture_swa_wrap_snapshot(active_decode_slots, p_prompt) &&
                                maybe_save_prefix(s, owner_r, req->prompt_ids.data(), p_prompt,
                                                  req->replay_min_pos, /*full_40l=*/true,
                                                  /*is_post_decode=*/false, nullptr, nullptr, &swa_cid,
                                                  req->vl_prefix_spans.empty() ? nullptr : &req->vl_prefix_spans,
                                                  /*allow_async=*/snap_policy.async_finalize,
                                                  /*is_think_save=*/false, req)) {
                                req->last_saved_pfx_len = p_prompt;
                                if (swa_cid != 0) update_req_radix_pin(req, swa_cid, /*running=*/true);
                            }
                        }
                    }
                }
                if (done) free_slot(r, s, /*allow_post_decode=*/(!req->cancelled.load(std::memory_order_acquire) ||
                                                                 req->stop_keep_cache.load(std::memory_order_relaxed)));
            };

            const auto t_burst_start = std::chrono::steady_clock::now();
            const double decode_budget_ms =
                (active_prefill && prefill_share_pct > 0 && last_prefill_slice_ms > 0.0)
                    ? (last_prefill_slice_ms * double(100 - prefill_share_pct) / double(prefill_share_pct))
                    : 0.0;
            const int max_burst_iters =
                (decode_budget_ms > 0.0) ? chunk_decode_max_burst : (active_prefill ? chunk_decode_burst : 1);

            for (int dbi = 0; dbi < max_burst_iters && active_count > 0 && !stop_sched.load(std::memory_order_acquire); ++dbi) {
                // Prune any client-cancelled slots before running decode
                for (int r = 0; r < sched_world; ++r) {
                    for (int s = 0; s < slots_per_rank; ++s) {
                        if (slots[r][s] && slots[r][s]->cancelled.load(std::memory_order_acquire)) {
                            const bool keep_pfx = slots[r][s]->stop_keep_cache.load(std::memory_order_relaxed);
                            free_slot(r, s, /*allow_post_decode=*/keep_pfx);
                        }
                    }
                }
                // Phase 7 W2.3: Elastic decode-time KV page & host reservation growth (for max_tokens > 8192, e.g. 262144).
                // Proactively reclaims Parked slots / idle Radix pins before growing, clamps cleanly to available
                // pages/host budget (avoiding per-step RPC storms), and hard-releases (`force_hard_release=true`,
                // NO lazy park or post-decode save!) with `finish_reason="length"` if live frames truly exhaust.
                if (engine.kv_paged_enabled() || engine.host_kv_offload_enabled()) {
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
                            const int step_need_pages = engine.kv_paged_enabled()
                                                            ? KvGeometry::pages_for_tokens(req->pos + step_guard + 4)
                                                            : 0;
                            const bool at_hard_edge =
                                (engine.kv_paged_enabled() && (step_need_pages > old_pages)) ||
                                ((req->pos + step_guard + 4) > old_toks);
                            if (!at_hard_edge && req->kv_grow_defer_pos > 0 && req->pos < req->kv_grow_defer_pos) {
                                continue;
                            }
                            const int next_toks = DecodeReservePolicy::next_reserve_tokens(
                                req->pos, old_toks, req->kv_target_total_tokens);
                            const int next_pages = engine.kv_paged_enabled()
                                                       ? KvGeometry::pages_for_tokens(next_toks)
                                                       : 0;
                            const int extra_pages = std::max(0, next_pages - old_pages);
                            const uint64_t extra_priv_b =
                                uint64_t(std::max(0, next_toks - old_toks)) * 720ull;
                            if (!act_priv_valid) {
                                act_priv_r = active_est_priv_on(r);
                                act_priv_valid = true;
                            }
                            int rk_beg = (!single_dp && req->c1_replicated) ? 0 : r;
                            int rk_end = (!single_dp && req->c1_replicated) ? sched_world : (r + 1);
                            const KvBudgetInfo cur_kb = engine.kv_budget();
                            const uint64_t priv_budget = cur_kb.host_private_budget_bytes;
                            const bool host_budgeted = engine.host_kv_offload_enabled() && (priv_budget > 0ull);
                            auto min_admit_free_ranks = [&]() -> int {
                                if (!engine.kv_paged_enabled()) return std::numeric_limits<int>::max() / 2;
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
                                for (int rr = rk_beg; rr < rk_end; ++rr) {
                                    const uint64_t est_rr = (rr == r) ? act_priv_r : active_est_priv_on(rr);
                                    (void)reclaim_parked_for(rr, /*need_slots=*/0, need_pg, need_hb,
                                                             /*need_stage_frames=*/0, /*batch_res_pages_cur=*/0,
                                                             est_rr, /*batch_est_priv_cur=*/0ull,
                                                             /*protect_slot=*/(rr == r) ? s : -1,
                                                             /*stage_need_includes_pages=*/false);
                                }
                            };
                            auto demote_c1_peers = [&]() {
                                if (!single_dp && req->c1_replicated && r == 0) {
                                    rpc->rel_target_rank = -2;
                                    rpc->rel_slot = s;
                                    dispatch_cmd(CMD_SLOT_RELEASE);
                                    req->c1_replicated = false;
                                    rk_beg = r;
                                    rk_end = r + 1;
                                }
                            };
                            auto try_reserve_toks = [&](int want_toks) -> bool {
                                const int target_rk = (single_dp || req->c1_replicated) ? -1 : r;
                                rpc->res_target_rank = target_rk;
                                rpc->res_slot = s;
                                rpc->res_tokens = want_toks;
                                dispatch_cmd(CMD_KV_RESERVE);
                                const int wr0 = (target_rk < 0) ? 0 : (r * tp_sz);
                                const int wr1 = (target_rk < 0) ? world_size : std::min(world_size, (r + 1) * tp_sz);
                                bool all_ok = true;
                                for (int wr = wr0; wr < wr1; ++wr) {
                                    if (!rpc->res_ok[wr]) { all_ok = false; break; }
                                }
                                if (!all_ok) {
                                    // Roll back any partial per-rank increase to preserve 0-leak accounting.
                                    if (!single_dp && target_rk < 0) {
                                        // Replicated C1 peer failure: restore owning rank r only and release peer copies.
                                        rpc->res_target_rank = r;
                                        rpc->res_slot = s;
                                        rpc->res_tokens = old_toks;
                                        dispatch_cmd(CMD_KV_RESERVE);
                                        demote_c1_peers();
                                    } else {
                                        rpc->res_target_rank = target_rk;
                                        rpc->res_slot = s;
                                        rpc->res_tokens = old_toks;
                                        dispatch_cmd(CMD_KV_RESERVE);
                                    }
                                }
                                return all_ok;
                            };

                            reclaim_all_ranks(extra_pages, extra_priv_b);
                            bool grew = false;
                            int chosen_toks = next_toks;
                            uint64_t chosen_add_b = extra_priv_b;
                            auto try_commit_target = [&](int cand_toks) -> bool {
                                if (cand_toks <= old_toks) return false;
                                const int cand_pg = engine.kv_paged_enabled()
                                                        ? KvGeometry::pages_for_tokens(cand_toks)
                                                        : 0;
                                const int cand_extra_pg = std::max(0, cand_pg - old_pages);
                                const uint64_t cand_add_b = uint64_t(cand_toks - old_toks) * 720ull;
                                if (!host_ok_for(cand_add_b)) return false;
                                if (engine.kv_paged_enabled() && cand_extra_pg > 0) {
                                    if (min_admit_free_ranks() < cand_extra_pg) return false;
                                    if (!try_reserve_toks(cand_toks)) return false;
                                }
                                chosen_toks = cand_toks;
                                chosen_add_b = cand_add_b;
                                return true;
                            };
                            auto try_clamped_commit = [&]() -> bool {
                                // Clamp cleanly to the largest token ceiling fitting currently free pages + host budget
                                // (advances free to already-reserved page ceiling with 0 extra pages / 0 RPC!).
                                const int av_pg_total = engine.kv_paged_enabled()
                                                            ? (old_pages + std::max(0, min_admit_free_ranks()))
                                                            : 0;
                                const uint64_t av_hb = min_avail_host_bytes();
                                const int av_htoks = host_budgeted
                                                         ? int(std::min<uint64_t>(uint64_t(std::numeric_limits<int>::max()),
                                                                                  av_hb / 720ull))
                                                         : std::numeric_limits<int>::max();
                                const int clamped_toks = DecodeReservePolicy::clamped_growth_tokens(
                                    old_toks, next_toks, engine.kv_paged_enabled(), av_pg_total,
                                    host_budgeted, av_htoks);
                                return (clamped_toks > old_toks) && try_commit_target(clamped_toks);
                            };

                            grew = try_commit_target(next_toks);
                            if (!grew) {
                                // Free any idle Radix pins and re-attempt full +8192 step before clamping!
                                release_idle_radix_pins_for_waiting(/*force_unpin=*/true);
                                reclaim_all_ranks(extra_pages, extra_priv_b);
                                grew = try_commit_target(next_toks);
                            }
                            if (!grew && !single_dp && req->c1_replicated && r == 0) {
                                // If a peer DP rank blocked growth, drop C1 peer copies and grow on owning rank 0!
                                demote_c1_peers();
                                grew = try_commit_target(next_toks);
                            }
                            if (!grew) {
                                grew = try_clamped_commit();
                            }
                            if (grew) {
                                req->kv_reserved_tokens = chosen_toks;
                                if (engine.kv_paged_enabled()) {
                                    req->kv_reserved_pages = KvGeometry::pages_for_tokens(chosen_toks);
                                }
                                req->kv_est_private_bytes += chosen_add_b;
                                req->kv_grow_defer_pos = 0;
                                act_priv_r += chosen_add_b;
                            } else {
                                const int step_need_toks = req->pos + step_guard + 4;
                                const bool page_blocked = engine.kv_paged_enabled() && (step_need_pages > old_pages);
                                const bool host_blocked =
                                    host_budgeted && (step_need_toks > old_toks) &&
                                    !host_ok_for(uint64_t(step_need_toks - old_toks) * 720ull);
                                if (page_blocked || host_blocked) {
                                    req->push_token(-1, true, "length");
                                    // Hard release immediately (NO post-decode save, NO LazyPark retention!)
                                    free_slot(r, s, /*allow_post_decode=*/false, /*force_hard_release=*/true);
                                    act_priv_valid = false;
                                } else {
                                    // Still safe inside already-reserved pages: defer retry to avoid per-step RPC storm,
                                    // while ALWAYS waking up before crossing `old_toks - step_guard - 4`!
                                    const int hard_pos = std::max(req->pos + 1, old_toks - step_guard - 4);
                                    req->kv_grow_defer_pos = std::min(hard_pos, req->pos + 128);
                                }
                            }
                        }
                    }
                }
                if (lazy_park_enabled) {
                    run_lazy_park_compaction(mono_now_ns());
                }
                if (active_count == 0) break;

                // When PrefillStage is leased by chunked active_prefill, C1 cannot borrow SoloRegion and would
                // fall back inside dspark_verify_c1 to non-SRAM-MoE B_local=1 (+16.4 MiB redundant code_pool).
                // Route temporary interleaved single-stream decode onto pre-built B2 (active_mask={1,0}) instead!
                // Evaluate CL-1 hysteresis BEFORE branching C1 vs DP so 32->1 cooldown enters CMD_DSPARK_C1 directly!
                int max_slot_p1 = 1;
                bool any_prefill = false;
                bool any_decode = false;
                bool all_decode_paused = true;
                for (int r = 0; r < sched_world; ++r) {
                    for (int s = 0; s < slots_per_rank; ++s) {
                        if (!slots[r][s]) continue;
                        if ((s + 1) > max_slot_p1) max_slot_p1 = s + 1;
                        if (slots[r][s]->prefilling) {
                            any_prefill = true;
                        } else {
                            any_decode = true;
                            if (!slots[r][s]->spec_paused) all_decode_paused = false;
                        }
                    }
                }
                const bool c1_stage_blocked =
                    use_dspark && engine.kv_paged_enabled() && engine.host_kv_offload_enabled() &&
                    active_prefill && (engine.kv_budget().stage_frames > 0) && (slots_per_rank >= 2);
                const bool c1_eligible_base =
                    (active_count == 1) && (slots[0][0] != nullptr) && (tp4 || slots[0][0]->c1_replicated) &&
                    !slots[0][0]->prefilling && !c1_stage_blocked;
                const int prev_b = bucket_hyst.cur_bucket;
                const auto dispatch_choice = bucket_hyst.select_dispatch(
                    max_slot_p1, max_dp_bucket, c1_eligible_base, c1_stage_blocked,
                    (tp4 && single_dp) && use_dspark && (slots_per_rank >= 2));
                const int B = dispatch_choice.bucket;
                cl1_cur_bucket_gauge.store(B, std::memory_order_relaxed);
                if (B != prev_b && (B >= 32 || prev_b >= 32)) {
                    if (B > prev_b) cl1_scale_ups_total.fetch_add(1, std::memory_order_relaxed);
                    else cl1_scale_downs_total.fetch_add(1, std::memory_order_relaxed);
                    std::fprintf(stderr, "[g2m][CL-1] bucket %d -> %d (active=%d max_slot_p1=%d)\n",
                                 prev_b, B, active_count, max_slot_p1);
                }
                if (dispatch_choice.use_c1_fast_path) {
                    cl1_b16_steps_total.fetch_add(1, std::memory_order_relaxed);
                    const auto t_dec0 = std::chrono::steady_clock::now();
                    const uint64_t gen_before = total_gen_tokens.load(std::memory_order_relaxed);
                    total_decode_steps.fetch_add(1, std::memory_order_relaxed);
                    auto& req = slots[0][0];
                    rpc->c1_tok = req->last_tok;
                    rpc->c1_pos = req->pos;
                    engine.get_engram_prev3(0, req->pos, rpc->c1_engram_prev);
                    rpc->c1_sp = req->sp;
                    rpc->c1_sp.seed = req->next_seed();
                    rpc->c1_guided_active = req->guided_wire_spec.empty() ? 0 : 1;
                    const bool run_spec_c1 = use_dspark && (!adaptive_dspark || !req->spec_paused);
                    if (run_spec_c1) {
                        rpc->c1_leviathan = leviathan_draft ? 1 : 0;
                        const bool is_greedy_c1 = (rpc->c1_sp.temperature <= 1e-4f);
                        const int base_min_m = is_greedy_c1 ? lookup_c1_greedy_min_match : lookup_c1_min_match;
                        const int c1_min_m = req->pl_gate.effective_min_match(base_min_m, is_greedy_c1);
                        g2m::PromptLookupCandidate pl_cands[4]{};
                        int n_pl_cands = 0;
                        bool got_lkp_shared = false;
                        const bool pl_allowed = prompt_lookup_enabled && !req->pl_gate.should_skip();
                        if (pl_allowed) {
                            n_pl_cands = req->lookup.try_match_candidates(c1_min_m, 11, pl_cands, 4);
                            if (n_pl_cands == 0 && shared_lookup_pool.size() > 0) {
                                int32_t tail_q[16];
                                const size_t tqn = req->lookup.copy_tail(tail_q, 16);
                                if (tqn >= 6u) {
                                    n_pl_cands = shared_lookup_pool.try_match_candidates(
                                        tail_q, tqn, std::max(c1_min_m, 6), 11, pl_cands, 4,
                                        req->own_prefix_hash_h1, req->own_prefix_hash_h2);
                                    if (n_pl_cands > 0) got_lkp_shared = true;
                                }
                            }
                        }
                        const bool got_lkp = (n_pl_cands > 0) &&
                                             (c1_min_m > 3 || pl_cands[0].avail >= 3);
                        rpc->c1_pre_tree_valid = 0;
                        if (got_lkp) {
                            const int m_len = pl_cands[0].match_len;
                            const int m_avail = pl_cands[0].avail;
                            const int rem_tok = req->max_tokens - req->gen_count;
                            const int max_mode_n =
                                (args.c1_tree_mode == "fixed6" || args.c1_tree_mode == "n6") ? 6
                                : ((args.c1_tree_mode == "fixed8" || args.c1_tree_mode == "n8") ? 8 : 12);
                            auto wide_cl5_ok = [&](int wn) -> bool {
                                if (wn <= 6) return true;
                                if (!engine.c1_wide_supported(wn)) return false;
                                if (engine.c1_wide_built(wn)) return true;
                                return !CodePoolHysteresis::should_evict(
                                    rt.code_pool_used_bytes(), Dsv41Engine::c1_wide_est_code_bytes(wn));
                            };
                            const bool can_pl_n12 =
                                (max_mode_n >= 12) && !active_prefill && !engine.dfly2_enabled() &&
                                wide_cl5_ok(12) && engine.c1_tree_supported_for(0, req->pos, 12) &&
                                (rem_tok > 6) && (req->pos + 12 + seq_guard < gen_seq_cap) &&
                                ((m_len >= 5 && pl_cands[0].draft_len >= 7) || (n_pl_cands >= 2 && pl_cands[0].draft_len >= 5));
                            const bool can_pl_n8 =
                                !can_pl_n12 && (max_mode_n >= 8) && !active_prefill && !engine.dfly2_enabled() &&
                                wide_cl5_ok(8) && engine.c1_tree_supported_for(0, req->pos, 8) &&
                                (rem_tok > 4) && (req->pos + 8 + seq_guard < gen_seq_cap) &&
                                (pl_cands[0].draft_len >= 5 || n_pl_cands >= 2);
                            const bool can_pl_n6 =
                                !can_pl_n12 && !can_pl_n8 && !active_prefill && !engine.dfly2_enabled() &&
                                engine.c1_tree_supported_for(0, req->pos, 6) &&
                                (req->pos + 6 + seq_guard < gen_seq_cap);
                            const bool want_t12_fallback =
                                !can_pl_n12 && c1_t12_enabled && !active_prefill &&
                                (m_len >= lookup_t12_min_match) && (m_avail >= lookup_t12_min_avail) &&
                                (rem_tok > 6) && (req->pos + 12 + seq_guard < gen_seq_cap) &&
                                (req->pos + 12 <= c1_t12_max_pos);

                            rpc->c1_has_pre_draft = 1;
                            if (want_t12_fallback) {
                                rpc->c1_pre_tree_valid = 0;
                                rpc->c1_pre_draft_k = 11;
                                for (int k = 0; k < 11; ++k) {
                                    rpc->c1_pre_draft[k] = (k < pl_cands[0].draft_len)
                                                               ? pl_cands[0].draft[size_t(k)]
                                                               : pl_cands[0].draft[size_t(k % std::max(1, pl_cands[0].draft_len))];
                                }
                                prompt_lookup_t12_hits.fetch_add(1, std::memory_order_relaxed);
                            } else if (can_pl_n12 || can_pl_n8 || can_pl_n6) {
                                const int pl_n = can_pl_n12 ? 12 : (can_pl_n8 ? 8 : 6);
                                rpc->c1_tree = g2m::build_lookup_spec_tree(
                                    req->last_tok, req->pos, pl_n, pl_cands, n_pl_cands);
                                rpc->c1_pre_tree_valid = 1;
                                rpc->c1_pre_draft_k = uint8_t(pl_n - 1);
                                prompt_lookup_tree_hits.fetch_add(1, std::memory_order_relaxed);
                                if (pl_n == 12) prompt_lookup_n12_hits.fetch_add(1, std::memory_order_relaxed);
                                else if (pl_n == 8) prompt_lookup_n8_hits.fetch_add(1, std::memory_order_relaxed);
                            } else {
                                rpc->c1_pre_tree_valid = 0;
                                rpc->c1_pre_draft_k = 5;
                                for (int k = 0; k < 5; ++k) {
                                    rpc->c1_pre_draft[k] = (k < pl_cands[0].draft_len)
                                                               ? pl_cands[0].draft[size_t(k)]
                                                               : pl_cands[0].draft[size_t(k % std::max(1, pl_cands[0].draft_len))];
                                }
                            }
                            prompt_lookup_hits.fetch_add(1, std::memory_order_relaxed);
                            if (got_lkp_shared) prompt_lookup_shared_hits.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            rpc->c1_has_pre_draft = 0;
                            rpc->c1_pre_draft_k = 0;
                        }
                        if (args.c1_tree_mode == "fixed6" || args.c1_tree_mode == "n6") {
                            rpc->c1_target_n = 6;
                        } else if (args.c1_tree_mode == "fixed8") {
                            rpc->c1_target_n = 8;
                        } else if (args.c1_tree_mode == "fixed12") {
                            rpc->c1_target_n = (args.modules.size() == 4) ? 8 : 12;
                        } else {
                            int want_n = req->tree_ctl.target_n();
                            // CL-5 zero-eviction guard: never trigger code_pool eviction just to compile an optional wide C1 bucket!
                            if (want_n > 6 && !engine.c1_wide_built(want_n)) {
                                const uint64_t need_b = Dsv41Engine::c1_wide_est_code_bytes(want_n);
                                if (CodePoolHysteresis::should_evict(rt.code_pool_used_bytes(), need_b)) {
                                    want_n = (want_n == 12 && engine.c1_wide_built(8)) ? 8 : 6;
                                }
                            }
                            rpc->c1_target_n = want_n;
                        }
                        const auto t_c1_cmd0 = std::chrono::steady_clock::now();
                        dispatch_cmd(CMD_DSPARK_C1);
                        const double c1_cmd_ms =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_c1_cmd0).count();
                        if (rpc->c1_is_tree) c1_tree_steps.fetch_add(1, std::memory_order_relaxed);
                        if (rpc->c1_tree_branch) c1_tree_branch_b_wins.fetch_add(1, std::memory_order_relaxed);
                        if (got_lkp) {
                            req->pl_gate.observe_pl_step(rpc->out_count[0][0]);
                            prompt_lookup_tokens_accepted.fetch_add(
                                uint64_t(std::max(0, int(rpc->out_count[0][0]))), std::memory_order_relaxed);
                        } else {
                            req->pl_gate.observe_mtp_step();
                        }
                        if (rpc->c1_is_gen_tree) {
                            const int tn_used = rpc->c1_tree.target_n;
                            if (tn_used >= 12) c1_tree_n12_steps.fetch_add(1, std::memory_order_relaxed);
                            else if (tn_used >= 8) c1_tree_n8_steps.fetch_add(1, std::memory_order_relaxed);
                            else c1_tree_n6_steps.fetch_add(1, std::memory_order_relaxed);
                            if (!got_lkp) {
                                req->tree_ctl.record_dispatch(tn_used);
                                req->tree_ctl.observe(rpc->out_count[0][0], rpc->c1_tree.max_depth(),
                                                      rpc->c1_sp.temperature > 1e-4f, rpc->c1_sp.temperature,
                                                      rpc->c1_pos, c1_cmd_ms);
                            }
                        }
                        deliver_burst(0, 0, rpc->out_multi[0][0], rpc->out_multi_logprobs[0][0], rpc->out_count[0][0], true);
                    } else {
                        dispatch_cmd(CMD_DECODE_C1);
                        const int32_t nt = rpc->out_tokens[0][0];
                        const float lp = rpc->out_logprobs[0][0];
                        deliver_burst(0, 0, &nt, &lp, 1, false);
                    }
                    flush_deliveries(round_deliveries);
                    const double dt_dec_s =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
                    const uint64_t gen_after = total_gen_tokens.load(std::memory_order_relaxed);
                    if (gen_after > gen_before) record_decode_tps(gen_after - gen_before, dt_dec_s);
                    sync_kv_tokens_gauge();
                    if (lazy_park_enabled) tick_lazy_park(mono_now_ns());
                } else {
                    const auto t_dec0 = std::chrono::steady_clock::now();
                    const uint64_t gen_before = total_gen_tokens.load(std::memory_order_relaxed);
                    if (slots[0][0]) slots[0][0]->c1_replicated = false;
                    rpc->b_local = B;
                    const bool run_spec_dp = use_dspark && (B > 16 || any_prefill || !adaptive_dspark ||
                                                            smart_dyn_k_mode != g2m::DynKMode::Off || !all_decode_paused);
                    const bool use_f2_dp = run_spec_dp && (B == 64) && engine.fb128_degraded_to_f2();
                    rpc->dp_f2_split = use_f2_dp ? 1 : 0;
                    const int k_ver_dp = run_spec_dp ? (use_f2_dp ? 3 : k_fold_for_batch(B)) : 1;
                    rpc->dp_all_prefill = (any_prefill && !any_decode) ? 1 : 0;
                    rpc->dp_all_pre_draft = 0;
                    const int varlen_min_b = tp4 ? 2 : 4;
                    // Post-9 P10-B2: On 8c Track B (!tp4), SmartDynK physically shrinks K (Draft+Dense+Attn+HCL+MoE);
                    // legacy tok_active-only MTPVarlen regresses C=128 by -20..-24% without shrinking step time -> supersede it!
                    const bool smart_supersedes_varlen = !tp4 && (smart_dyn_k_mode != g2m::DynKMode::Off);
                    rpc->mtp_varlen_enable =
                        (mtp_varlen && !smart_supersedes_varlen && !rpc->dp_all_prefill && (B >= varlen_min_b && B <= 16)) ? 1 : 0;
                    if (!rpc->dp_all_prefill) {
                        total_decode_steps.fetch_add(1, std::memory_order_relaxed);
                        if (B >= 64) {
                            cl1_fb128_steps_total.fetch_add(1, std::memory_order_relaxed);
                            if (use_f2_dp) cl1_fb128_f2_steps_total.fetch_add(1, std::memory_order_relaxed);
                        } else if (B >= 32) {
                            cl1_fb96_steps_total.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            cl1_b16_steps_total.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    bool all_dp_hit = (any_decode && run_spec_dp && prompt_lookup_enabled);
                    for (int r = 0; r < sched_world; ++r) {
                        for (int s = 0; s < B; ++s) {
                            rpc->dp_has_pre_draft[r][s] = 0;
                            rpc->dp_has_pre_tree[r][s] = 0;
                            rpc->dp_guided_active[r][s] = 0;
                            rpc->dp_guided_need_tok0[r][s] = 0;
                            if (slots[r][s]) {
                                auto& req = slots[r][s];
                                rpc->active_mask[r][s] = 1;
                                rpc->sp[r][s] = req->sp;
                                rpc->sp[r][s].seed = req->next_seed();
                                rpc->dp_guided_active[r][s] = req->guided_wire_spec.empty() ? 0 : 1;
                                rpc->dp_guided_need_tok0[r][s] = (!req->guided_wire_spec.empty() && req->guided_need_tok0) ? 1 : 0;
                                if (req->prefilling) {
                                    const int plen = int(req->prompt_ids.size());
                                    const int rem = plen - req->pf_off;
                                    const int take = std::min(k_ver_dp, rem);
                                    rpc->dp_is_prefill[r][s] = 1;
                                    rpc->dp_pf_reset[r][s] = req->pf_need_reset ? 1 : 0;
                                    req->pf_need_reset = false;
                                    rpc->dp_pf_take[r][s] = take;
                                    rpc->dp_pf_final[r][s] = (req->pf_off + take >= plen) ? 1 : 0;
                                    for (int k = 0; k < k_ver_dp; ++k) {
                                        rpc->dp_pf_tok6[r][s][k] = (k < take) ? req->prompt_ids[size_t(req->pf_off + k)] : bos_id;
                                    }
                                    rpc->in_tok[r][s] = rpc->dp_pf_tok6[r][s][0];
                                    rpc->in_pos[r][s] = req->pf_off;
                                } else {
                                    rpc->dp_is_prefill[r][s] = 0;
                                    rpc->dp_pf_reset[r][s] = 0;
                                    rpc->dp_pf_final[r][s] = 0;
                                    rpc->dp_pf_take[r][s] = 0;
                                    rpc->in_tok[r][s] = req->last_tok;
                                    rpc->in_pos[r][s] = req->pos;
                                    bool dp_lkp = false;
                                    bool dp_lkp_shared = false;
                                    g2m::PromptLookupCandidate dp_cands[4]{};
                                    int n_dp_cands = 0;
                                    if (run_spec_dp && prompt_lookup_enabled && !req->pl_gate.should_skip()) {
                                        n_dp_cands = req->lookup.try_match_candidates(lookup_dp_min_match, 5, dp_cands, 4);
                                        if (n_dp_cands == 0 && shared_lookup_pool.size() > 0) {
                                            int32_t tail_q[16];
                                            const size_t tqn = req->lookup.copy_tail(tail_q, 16);
                                            if (tqn >= 6u) {
                                                n_dp_cands = shared_lookup_pool.try_match_candidates(
                                                    tail_q, tqn, std::max(lookup_dp_min_match, 6), 5, dp_cands, 4,
                                                    req->own_prefix_hash_h1, req->own_prefix_hash_h2);
                                                if (n_dp_cands > 0) dp_lkp_shared = true;
                                            }
                                        }
                                        dp_lkp = (n_dp_cands > 0);
                                    }
                                    if (dp_lkp) {
                                        rpc->dp_has_pre_draft[r][s] = 1;
                                        for (int k = 0; k < 5; ++k) {
                                            rpc->dp_pre_draft[r][s][k] =
                                                (k < dp_cands[0].draft_len)
                                                    ? dp_cands[0].draft[size_t(k)]
                                                    : dp_cands[0].draft[size_t(k % std::max(1, dp_cands[0].draft_len))];
                                        }
                                        if (!tp4 && engine.batch_tree_supported(B)) {
                                            rpc->dp_pre_tree[r][s] = g2m::build_lookup_spec_tree(
                                                req->last_tok, req->pos, 6, dp_cands, n_dp_cands);
                                            rpc->dp_has_pre_tree[r][s] = 1;
                                            prompt_lookup_tree_hits.fetch_add(1, std::memory_order_relaxed);
                                        }
                                        prompt_lookup_hits.fetch_add(1, std::memory_order_relaxed);
                                        if (dp_lkp_shared) prompt_lookup_shared_hits.fetch_add(1, std::memory_order_relaxed);
                                    } else {
                                        all_dp_hit = false;
                                    }
                                }
                            } else {
                                rpc->active_mask[r][s] = 0;
                                rpc->dp_is_prefill[r][s] = 0;
                                rpc->dp_pf_reset[r][s] = 0;
                                rpc->dp_pf_final[r][s] = 0;
                                rpc->dp_pf_take[r][s] = 0;
                                rpc->in_tok[r][s] = bos_id;
                                rpc->in_pos[r][s] = -1;
                                rpc->sp[r][s] = SamplingParams{};
                            }
                        }
                    }
                    rpc->dp_all_pre_draft = (!any_prefill && any_decode && all_dp_hit) ? 1 : 0;
                    struct PostDpPfSave {
                        int r;
                        int s;
                        bool need_free;
                    };
                    std::vector<PostDpPfSave> post_dp_pf_saves;
                    if (run_spec_dp) {
                        g2m::DynKDecision dk_dec{};
                        int max_dk_ctx = 0;
                        if (!use_f2_dp && B <= 16) {
                            g2m::DynKSlotView dk_views[kMaxRanks * kMaxSlotsPerRank];
                            int n_dk = 0;
                            for (int r = 0; r < sched_world; ++r) {
                                for (int s = 0; s < B; ++s) {
                                    if (!slots[r][s] || rpc->dp_is_prefill[r][s]) continue;
                                    auto& rq = slots[r][s];
                                    dk_views[n_dk].tracker = &rq->dyn_k_slot;
                                    dk_views[n_dk].req_uid = rq->id;
                                    dk_views[n_dk].ctx_pos = rq->pos;
                                    dk_views[n_dk].is_stoch = (rq->sp.temperature > 1e-4f);
                                    dk_views[n_dk].has_pre_draft = (rpc->dp_has_pre_draft[r][s] != 0);
                                    if (rq->pos > max_dk_ctx) max_dk_ctx = rq->pos;
                                    ++n_dk;
                                }
                            }
                            uint64_t max_cp_used = engine.hbm_breakdown().code_pool_used_bytes;
                            uint32_t common_res = engine.dp_plan_residency_mask();
                            for (int r = 0; r < world_size; ++r) {
                                if (rpc->rank_code_pool_used[r] > max_cp_used) {
                                    max_cp_used = rpc->rank_code_pool_used[r];
                                }
                                if ((rpc->rank_dp_residency_mask[r] & g2m::kDynKResidencyValidBit) != 0u) {
                                    common_res &= rpc->rank_dp_residency_mask[r];
                                }
                            }
                            const bool btree_avail = !engine.tp4_dense_enabled() && engine.batch_tree_supported(B);
                            dk_dec = smart_dyn_k.select(B, dk_views, n_dk, any_prefill,
                                                        rpc->dp_all_pre_draft != 0, btree_avail,
                                                        max_cp_used, common_res);
                            rpc->dp_target_k = dk_dec.k_ver;
                            rpc->dp_use_batch_tree = dk_dec.use_batch_tree ? 1 : 0;
                            if (dk_dec.k_ver < Dsv41Engine::kVerifyBlockK) {
                                rpc->mtp_varlen_enable = 0;
                            }
                        } else {
                            dk_dec.k_ver = k_ver_dp;
                            dk_dec.use_batch_tree = false;
                            rpc->dp_target_k = k_ver_dp;
                            rpc->dp_use_batch_tree = 0;
                        }
                        const auto t_dp_pf0 = std::chrono::steady_clock::now();
                        dispatch_cmd(CMD_DSPARK_DP);
                        const uint64_t dp_step_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                            std::chrono::steady_clock::now() - t_dp_pf0).count());
                        const double dk_step_ms =
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
                        if (!rpc->dp_all_prefill && B >= 64 && !use_f2_dp && rpc->dp_f2_split != 0) {
                            cl1_fb128_f2_steps_total.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (!any_prefill && !use_f2_dp && B <= 16) {
                            uint64_t max_cp_after = engine.hbm_breakdown().code_pool_used_bytes;
                            for (int r = 0; r < world_size; ++r) {
                                if (rpc->rank_code_pool_used[r] > max_cp_after) {
                                    max_cp_after = rpc->rank_code_pool_used[r];
                                }
                            }
                            const bool actual_tree6 = (dk_dec.k_ver == 6) && (rpc->out_used_batch_tree != 0);
                            const bool skip_t_ema = (rpc->dp_all_pre_draft != 0);
                            smart_dyn_k.observe_step_timing(B, dk_dec.k_ver, actual_tree6,
                                                            max_dk_ctx, dk_step_ms, max_cp_after, skip_t_ema);
                            smart_dyn_k_cur_gauge.store(dk_dec.k_ver, std::memory_order_relaxed);
                            smart_dyn_k_k_sum.fetch_add(uint64_t(dk_dec.k_ver), std::memory_order_relaxed);
                            smart_dyn_k_steps_total.fetch_add(1, std::memory_order_relaxed);
                            if (actual_tree6) {
                                smart_dyn_k_tree6_steps.fetch_add(1, std::memory_order_relaxed);
                            } else if (dk_dec.k_ver == 1) {
                                smart_dyn_k_k1_steps.fetch_add(1, std::memory_order_relaxed);
                            } else if (dk_dec.k_ver == 2) {
                                smart_dyn_k_k2_steps.fetch_add(1, std::memory_order_relaxed);
                            } else if (dk_dec.k_ver == 3) {
                                smart_dyn_k_k3_steps.fetch_add(1, std::memory_order_relaxed);
                            } else if (dk_dec.k_ver == 4) {
                                smart_dyn_k_k4_steps.fetch_add(1, std::memory_order_relaxed);
                            } else {
                                smart_dyn_k_k6_steps.fetch_add(1, std::memory_order_relaxed);
                            }
                            if (dk_dec.switched) smart_dyn_k_transitions.fetch_add(1, std::memory_order_relaxed);
                            if (dk_dec.is_probe) smart_dyn_k_k1_probes.fetch_add(1, std::memory_order_relaxed);
                        }
                        for (int r = 0; r < sched_world; ++r) {
                            for (int s = 0; s < B; ++s) {
                                if (!slots[r][s]) continue;
                                if (rpc->dp_is_prefill[r][s]) {
                                    auto& req = slots[r][s];
                                    req->tail_prefill_us.fetch_add(dp_step_us, std::memory_order_relaxed);
                                    req->pf_off += rpc->dp_pf_take[r][s];
                                    req->pos = req->pf_off;
                                    if (rpc->dp_pf_final[r][s]) {
                                        req->prefilling = false;
                                        const bool need_free = deliver_first_token_async(
                                            r, s, rpc->out_tokens[r][s], rpc->out_logprobs[r][s], /*defer_free=*/true);
                                        post_dp_pf_saves.push_back({r, s, need_free});
                                    }
                                } else {
                                    if (rpc->mtp_varlen_enable) {
                                        total_mtp_verify_tokens.fetch_add(uint64_t(rpc->out_verify_len[r][s]), std::memory_order_relaxed);
                                        total_mtp_verify_slots.fetch_add(1, std::memory_order_relaxed);
                                    }
                                    const int n_em = int(rpc->out_count[r][s]);
                                    if (n_em >= 1) {
                                        dspark_acc_hist[std::clamp(n_em, 1, 6) - 1].fetch_add(1, std::memory_order_relaxed);
                                    }
                                    if (rpc->dp_has_pre_draft[r][s]) {
                                        slots[r][s]->pl_gate.observe_pl_step(n_em);
                                        slots[r][s]->dyn_k_slot.observe_pl_bypass();
                                        prompt_lookup_tokens_accepted.fetch_add(
                                            uint64_t(std::max(0, n_em)), std::memory_order_relaxed);
                                    } else {
                                        slots[r][s]->pl_gate.observe_mtp_step();
                                        const int d_av = int(rpc->out_draft_avail[r][s]);
                                        slots[r][s]->dyn_k_slot.observe_spec_step(
                                            n_em, d_av,
                                            rpc->out_conf_valid[r][s] != 0,
                                            rpc->out_conf_p1[r][s],
                                            rpc->out_conf_p_eff[r][s]);
                                    }
                                    deliver_burst(r, s, rpc->out_multi[r][s], rpc->out_multi_logprobs[r][s],
                                                  n_em, true);
                                }
                            }
                        }
                    } else {
                        const bool dp_pf_time = any_prefill;
                        const auto t_dp_step0 = dp_pf_time ? std::chrono::steady_clock::now()
                                                           : std::chrono::steady_clock::time_point{};
                        dispatch_cmd(CMD_DECODE_DP);
                        const uint64_t dp_step_us = dp_pf_time
                            ? uint64_t(std::max<int64_t>(0, std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - t_dp_step0).count()))
                            : 0ull;
                        for (int r = 0; r < sched_world; ++r) {
                            for (int s = 0; s < B; ++s) {
                                if (!slots[r][s]) continue;
                                if (rpc->dp_is_prefill[r][s]) {
                                    slots[r][s]->tail_prefill_us.fetch_add(dp_step_us, std::memory_order_relaxed);
                                }
                                const int32_t nt = rpc->out_tokens[r][s];
                                const float lp = rpc->out_logprobs[r][s];
                                deliver_burst(r, s, &nt, &lp, 1, false);
                            }
                        }
                    }
                    flush_deliveries(round_deliveries);
                    for (const auto& item : post_dp_pf_saves) {
                        if (auto& req = slots[item.r][item.s]) {
                            if (!req->cancelled.load(std::memory_order_acquire) && !req->cb_tripped &&
                                pfx_enabled && pfx_radix_en && req->req_prompt_logprobs < 0 &&
                                (pfx_shm_share_en || single_dp)) {
                                const int p_save = strict_prompt_save_pos(int(req->prompt_ids.size()));
                                const bool rmin_ok = (req->replay_min_pos == 0) ||
                                                     ((p_save - req->replay_min_pos) >= 128);
                                if (p_save >= PrefixKvLayout::kBlockTokens &&
                                    p_save > req->last_saved_pfx_len && rmin_ok) {
                                    uint64_t cid = 0;
                                    if (maybe_save_prefix(item.s, single_dp ? -1 : item.r, req->prompt_ids.data(), p_save,
                                                          req->replay_min_pos, /*full_40l=*/true,
                                                          /*is_post_decode=*/false,
                                                          &req->own_prefix_hash_h1,
                                                          &req->own_prefix_hash_h2,
                                                          &cid, nullptr)) {
                                        req->last_saved_pfx_len = p_save;
                                        if (cid != 0) update_req_radix_pin(req, cid, /*running=*/true);
                                    }
                                }
                            }
                            if (item.need_free) {
                                free_slot(item.r, item.s, /*allow_post_decode=*/false);
                            }
                        }
                    }
                    const double dt_dec_s =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
                    const uint64_t gen_after = total_gen_tokens.load(std::memory_order_relaxed);
                    if (gen_after > gen_before) record_decode_tps(gen_after - gen_before, dt_dec_s);
                    sync_kv_tokens_gauge();
                    if (lazy_park_enabled) tick_lazy_park(mono_now_ns());
                }
                if (use_dspark) {
                    int low_acc = 0, paused_cnt = 0;
                    for (int r = 0; r < sched_world; ++r) {
                        for (int s = 0; s < slots_per_rank; ++s) {
                            if (!slots[r][s]) continue;
                            if (slots[r][s]->spec_rounds >= 4 && slots[r][s]->ema_acc < 1.8) ++low_acc;
                            if (slots[r][s]->spec_paused) ++paused_cnt;
                        }
                    }
                    low_accept_gauge.store(low_acc, std::memory_order_relaxed);
                    spec_paused_gauge.store(paused_cnt, std::memory_order_relaxed);
                }
                if (decode_budget_ms > 0.0 && (dbi + 1) >= chunk_decode_burst) {
                    const double dec_elapsed_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_burst_start).count();
                    if (dec_elapsed_ms >= decode_budget_ms) break;
                }
            }
            maybe_reset_cl1_idle();
        }

    // L6 Graceful Teardown: abort & wake any remaining active/queued requests so HTTP handlers drain cleanly.
    auto abort_req_cleanup = [&](std::shared_ptr<RequestState>& req) {
        if (!req) return;
        if ((req->prefix_lease_id != 0 || req->prefix_pin_id != 0) && pfx_radix_en) {
            std::vector<PrefixRadixDir::EvictedSlot> lease_ev;
            if (req->prefix_lease_id != 0) {
                radix_dir.release_lease(req->prefix_lease_id, &lease_ev);
                req->prefix_lease_id = 0;
            }
            if (req->prefix_pin_id != 0) {
                radix_dir.release_pin(req->prefix_pin_owner_id, req->prefix_pin_id, &lease_ev);
                req->prefix_pin_id = 0;
                req->prefix_pin_owner_id = 0;
            }
        }
        req->cancelled.store(true, std::memory_order_release);
        req->push_token(-1, /*done=*/true, "abort");
        req->release_vl_shm();
        req.reset();
    };
    for (int r = 0; r < sched_world; ++r) {
        for (int s = 0; s < slots_per_rank; ++s) {
            if (slots[r][s] && r == 0) guided_ctx.clear_slot(s);
            abort_req_cleanup(slots[r][s]);
        }
    }
    if (active_prefill) {
        abort_req_cleanup(active_prefill->req);
        active_prefill.reset();
    }
    {
        std::lock_guard lk(q_mu);
        while (!pending_q.empty()) {
            auto req = std::move(pending_q.front());
            pending_q.pop_front();
            abort_req_cleanup(req);
        }
        pending_gauge.store(0, std::memory_order_relaxed);
    }
    active_gauge.store(0, std::memory_order_relaxed);
}

}  // namespace srv_detail
}  // namespace g2m
