// DSpark DP batched plans, SCAL code_pool eviction/residency, and TP4 big-draft plan builders.
#include "dsv41_internal.hpp"

namespace g2m {
using namespace dsv41_detail;

void Dsv41Engine::ensure_code_pool_headroom(uint64_t est_need_bytes, int keep_bi,
                                            const Prefill128Plans* keep_pf,
                                            int keep_ctx, bool allow_pf,
                                            int keep_k_idx) {
    const uint64_t used = rt_.code_pool_used_bytes();
    if (!CodePoolHysteresis::should_evict(used, est_need_bytes)) return;
    const uint64_t target_used = CodePoolHysteresis::reclaim_target_used(est_need_bytes);
    evict_code_pool_if_needed(target_used, keep_bi, keep_pf, keep_ctx, allow_pf, keep_k_idx);
}

void Dsv41Engine::evict_code_pool_if_needed(uint64_t target_bytes, int keep_bi,
                                            const Prefill128Plans* keep_pf,
                                            int keep_ctx, bool allow_pf,
                                            int keep_k_idx) {
    const uint64_t cp_before = rt_.code_pool_used_bytes();
    if (cp_before <= target_bytes) return;
    struct EvictLogGuard {
        const DirectRuntime& rt;
        CodePoolHysteresis& hyst;
        int rank;
        uint64_t target;
        uint64_t before;
        ~EvictLogGuard() {
            const uint64_t after = rt.code_pool_used_bytes();
            if (after < before) {
                const uint64_t now_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count());
                const bool degraded = hyst.record_eviction(now_ns);
                if (rank == 0) {
                    std::printf("[dsv41][CODE_POOL] evict target=%.2f MiB: %.2f -> %.2f MiB (reclaimed=%.1f KiB, total_evicts=%llu, fb128_f2=%d)\n",
                                double(target) / double(1ull << 20),
                                double(before) / double(1ull << 20),
                                double(after) / double(1ull << 20),
                                double(before - after) / 1024.0,
                                static_cast<unsigned long long>(hyst.total_evictions),
                                degraded ? 1 : 0);
                }
            }
        }
    } evict_log_guard{rt_, cp_hyst_, cfg_.rank, target_bytes, cp_before};
    // Tier 1: evict legacy DP buckets + optional lazy B=32 single-batch draft bucket
    for (int bi = 0; bi < 5; ++bi) {
        if (dp_buckets_[bi].built) dp_buckets_[bi] = DpBucket{};
    }
    if (dspark_draft_b32_.built && keep_bi != 99) {
        dspark_draft_b32_.reset();
    }
    // W7-Hybrid: evict idle hybrid plans before evicting their backing pf128_/pf256_ buckets.
    for (int hi = 1; hi >= 0; --hi) {
        const Prefill128Plans* backing = (hi == 0) ? &pf128_ : &pf256_;
        if (hyb_plans_[hi].built && keep_pf != backing) {
            hyb_plans_[hi].reset();
            if (rt_.code_pool_used_bytes() <= target_bytes) return;
        }
    }
    if (rt_.code_pool_used_bytes() <= target_bytes) return;
    auto evict_big_pf = [&]() {
        if (!allow_pf || rt_.code_pool_used_bytes() <= target_bytes) return;
        Prefill128Plans* big_pf[4] = {
            &pf256_dec_,
            &pf2048_,
            &pf1024_,
            &pf512_,
        };
        for (Prefill128Plans* p : big_pf) {
            if (p == keep_pf) continue;
            if (p->built) {
                p->reset();
                if (rt_.code_pool_used_bytes() <= target_bytes) return;
            }
        }
    };
    auto evict_pf_buckets = [&]() {
        if (!allow_pf || rt_.code_pool_used_bytes() <= target_bytes) return;
        Prefill128Plans* pf_list[7] = {
            &pf256_dec_,
            use_tp4_dense_ ? &pf2048_ : &pf512_,
            &pf1024_,
            use_tp4_dense_ ? &pf512_ : &pf256_,
            use_tp4_dense_ ? &pf256_ : &pf2048_,
            &pf128_,
            &pf48_,
        };
        for (Prefill128Plans* p : pf_list) {
            if (p == keep_pf) continue;
            if (keep_pf == &pf256_dec_ && p == &pf256_) continue;
            if (p->built) {
                p->reset();
                if (rt_.code_pool_used_bytes() <= target_bytes) return;
            }
        }
    };
    // Under TP4-Dense, when preparing any prefill bucket, reclaim idle ctx buckets FIRST (e.g. cb=0/1 during
    // long-ctx prefill) BEFORE evicting sibling big prefill buckets (pf2048/pf1024/pf512) so multi-length prompts
    // do not ping-pong evict pf2048 <-> pf1024 <-> pf512 while keeping active decode buckets intact.
    if (!use_tp4_dense_ && (keep_pf == &pf512_ || keep_pf == &pf256_ || keep_pf == &pf128_ || keep_pf == &pf48_)) {
        evict_pf_buckets();
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
    }
    auto evict_ctx_buckets = [&](bool include_cb3) {
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        const int max_other = include_cb3 ? 4 : 3;
        for (int other = 0; other < max_other; ++other) {
            if (other == keep_ctx) continue;
            if (dspark_c1_.ctx_built[other]) {
                for (int l = 0; l < 40; ++l) dspark_c1_.verify_pre[l][other].reset();
                if (other == 3) {
                    for (int db = 0; db < 2; ++db) {
                        dspark_c1_.verify_pre_r2_db[db].reset();
                        dspark_c1_.verify_pre_r1_db[db].reset();
                        dspark_c1_.verify_pre_idx_a_r1_db[db].reset();
                        dspark_c1_.verify_pre_idx_b_r2_db[db].reset();
                        dspark_c1_.verify_pre_idx_b_r1_db[db].reset();
                    }
                    for (int ii = 0; ii < 8; ++ii) {
                        dspark_c1_.verify_pre_idx_a[ii].reset();
                        dspark_c1_.verify_pre_idx_topk[ii].reset();
                        dspark_c1_.verify_pre_idx_b[ii].reset();
                    }
                }
                dspark_c1_.ctx_built[other] = false;
                if (rt_.code_pool_used_bytes() <= target_bytes) return;
            }
            if (dspark_c1_.t12_ctx_built[other]) {
                for (int l = 0; l < 40; ++l) dspark_c1_.verify_pre_t12[l][other].reset();
                for (int db = 0; db < 2; ++db) {
                    dspark_c1_.verify_pre_t12_r2_db[other][db].reset();
                    dspark_c1_.verify_pre_t12_r1_db[other][db].reset();
                }
                if (other == 3) {
                    for (int ii = 0; ii < 8; ++ii) {
                        dspark_c1_.verify_pre_t12_idx_topk[ii].reset();
                        dspark_c1_.verify_pre_t12_idx_b[ii].reset();
                    }
                }
                dspark_c1_.t12_ctx_built[other] = false;
                if (rt_.code_pool_used_bytes() <= target_bytes) return;
            }
            for (int bi = kNumDsparkDpBuckets - 1; bi >= 0; --bi) {
                if (!dspark_dp_[bi].ctx_built[other]) continue;
                for (int l = 0; l < 40; ++l) dspark_dp_[bi].verify_pre[l][other].reset();
                for (int db = 0; db < 2; ++db) {
                    dspark_dp_[bi].verify_pre_r2_db[other][db].reset();
                    dspark_dp_[bi].verify_pre_r1_db[other][db].reset();
                }
                if (other == 3) {
                    for (int db = 0; db < 2; ++db) {
                        dspark_dp_[bi].verify_pre_idx_a_r1_db[db].reset();
                        dspark_dp_[bi].verify_pre_idx_b_r2_db[db].reset();
                        dspark_dp_[bi].verify_pre_idx_b_r1_db[db].reset();
                    }
                    for (int ii = 0; ii < 8; ++ii) {
                        dspark_dp_[bi].verify_pre_idx_a[ii].reset();
                        dspark_dp_[bi].verify_pre_idx_topk[ii].reset();
                        dspark_dp_[bi].verify_pre_idx_b[ii].reset();
                    }
                    dspark_dp_[bi].cur_verify_fold_sf0 = 0u;
                }
                dspark_dp_[bi].ctx_built[other] = false;
                if (rt_.code_pool_used_bytes() <= target_bytes) return;
            }
        }
    };
    auto evict_c1_t12_all = [&]() {
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        for (int wi = 1; wi >= 0; --wi) {
            if (keep_ctx == 10 + wi) continue;
            if (dspark_c1_.c1_wide[wi].built) {
                dspark_c1_.c1_wide[wi].reset_plans();
                if (rt_.code_pool_used_bytes() <= target_bytes) return;
            }
        }
        for (int other = 0; other < 4; ++other) {
            if (!dspark_c1_.t12_ctx_built[other]) continue;
            for (int l = 0; l < 40; ++l) dspark_c1_.verify_pre_t12[l][other].reset();
            for (int db = 0; db < 2; ++db) {
                dspark_c1_.verify_pre_t12_r2_db[other][db].reset();
                dspark_c1_.verify_pre_t12_r1_db[other][db].reset();
            }
            if (other == 3) {
                for (int ii = 0; ii < 8; ++ii) {
                    dspark_c1_.verify_pre_t12_idx_topk[ii].reset();
                    dspark_c1_.verify_pre_t12_idx_b[ii].reset();
                }
            }
            dspark_c1_.t12_ctx_built[other] = false;
            if (rt_.code_pool_used_bytes() <= target_bytes) return;
        }
    };
    auto evict_c1_cb3 = [&]() {
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        if (!dspark_c1_.ctx_built[3]) return;
        for (int l = 0; l < 40; ++l) dspark_c1_.verify_pre[l][3].reset();
        for (int db = 0; db < 2; ++db) {
            dspark_c1_.verify_pre_r2_db[db].reset();
            dspark_c1_.verify_pre_r1_db[db].reset();
            dspark_c1_.verify_pre_idx_a_r1_db[db].reset();
            dspark_c1_.verify_pre_idx_b_r2_db[db].reset();
            dspark_c1_.verify_pre_idx_b_r1_db[db].reset();
        }
        for (int ii = 0; ii < 8; ++ii) {
            dspark_c1_.verify_pre_idx_a[ii].reset();
            dspark_c1_.verify_pre_idx_topk[ii].reset();
            dspark_c1_.verify_pre_idx_b[ii].reset();
        }
        dspark_c1_.ctx_built[3] = false;
    };
    auto evict_idle_dp_lru = [&](int skip_bi, bool protect_mru, bool protect_b16 = false, bool protect_b64 = false) {
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        int mru_bi = -1;
        uint64_t mru_seq = 0;
        if (protect_mru) {
            for (int bi = 0; bi < kNumDsparkDpBuckets; ++bi) {
                if (dspark_dp_[bi].built && dspark_dp_[bi].last_used_seq > mru_seq) {
                    mru_seq = dspark_dp_[bi].last_used_seq;
                    mru_bi = bi;
                }
            }
        }
        int order[kNumDsparkDpBuckets] = {0, 1, 2, 3, 4, 5};
        std::stable_sort(order, order + kNumDsparkDpBuckets, [&](int a, int b) {
            return dspark_dp_[a].last_used_seq < dspark_dp_[b].last_used_seq;
        });
        for (int bi : order) {
            if (bi == skip_bi || bi == mru_bi || (protect_b16 && bi == 4) || (protect_b64 && bi == 5)) continue;
            if (dspark_dp_[bi].built) dspark_dp_[bi] = DsparkDpBucket{};
            if (bi < kNumDfly2DpBuckets && dfly2_dp_[bi].built) dfly2_dp_[bi] = Dfly2DpBucket{};
            if (rt_.code_pool_used_bytes() <= target_bytes) return;
        }
    };
    // If CL-5 already latched FB128->F2 degradation, reclaim unused FB128 bucket and K=2 MME seg immediately first.
    if (cp_hyst_.fb128_degraded_to_f2 && keep_bi != 5 &&
        (dspark_dp_[5].built || (keep_k_idx != 2 && idx_mme_dp_seg_[2][0]))) {
        dspark_dp_[5] = DsparkDpBucket{};
        if (keep_k_idx != 2) {
            idx_mme_dp_seg_[2][0].reset();
            idx_mme_dp_seg_[2][1].reset();
            idx_mme_dp_seg_[2][2].reset();
        }
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
    }
    // Tier 2: LRU-aware eviction of idle DSpark / DFly2 DP buckets (never ping-pong active B16/FB96 <-> pf2048!)
    const bool c1_ctx_only = (keep_bi == -1 && keep_pf == nullptr && keep_ctx >= 0);
    if (use_tp4_dense_ && keep_pf != nullptr) {
        evict_ctx_buckets(/*include_cb3=*/false);
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_c1_t12_all();
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_idle_dp_lru(/*skip_bi=*/-1, /*protect_mru=*/true, /*protect_b16=*/true, /*protect_b64=*/true);
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_big_pf();
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_ctx_buckets(/*include_cb3=*/true);
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_idle_dp_lru(/*skip_bi=*/-1, /*protect_mru=*/false, /*protect_b16=*/false, /*protect_b64=*/false);
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
    }
    if (use_tp4_dense_ && keep_bi >= 0) {
        // Reclaim non-cb3 ctx & rare C1-T12/idle C1-cb3 first so DP buckets (B2..B16/FB128) + pf1024 fit without ring thrash!
        evict_ctx_buckets(/*include_cb3=*/false);
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_c1_t12_all();
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        if (keep_bi >= 1 && keep_ctx != 3) {
            evict_c1_cb3();
            if (rt_.code_pool_used_bytes() <= target_bytes) return;
        }
        // Protect B16 (bi=4) & B64 (bi=5) during first pass so tail-drain buckets (B2/B4/B8) never evict hot throughput anchors!
        evict_idle_dp_lru(/*skip_bi=*/keep_bi, /*protect_mru=*/false, /*protect_b16=*/true, /*protect_b64=*/true);
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_big_pf();
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_pf_buckets();
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_idle_dp_lru(/*skip_bi=*/keep_bi, /*protect_mru=*/false, /*protect_b16=*/(keep_bi == 5), /*protect_b64=*/false);
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_ctx_buckets(/*include_cb3=*/true);
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
    } else if (use_tp4_dense_ && c1_ctx_only) {
        // C1 ctx build on TP4-Dense: reclaim non-cb3 ctx, rare C1-T12, and cold small DP buckets BEFORE touching B16/B64!
        evict_ctx_buckets(/*include_cb3=*/false);
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_c1_t12_all();
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_idle_dp_lru(/*skip_bi=*/-1, /*protect_mru=*/false, /*protect_b16=*/true, /*protect_b64=*/true);
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_big_pf();
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_pf_buckets();
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        evict_idle_dp_lru(/*skip_bi=*/-1, /*protect_mru=*/false, /*protect_b16=*/false, /*protect_b64=*/false);
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
    } else {
        // LRU-aware eviction on 8c Track B (!use_tp4_dense_): protect hot B16 / MRU bucket when
        // reclaiming for cold prefill (never wipe active B16 first before cold B1/B2/idle prefill!).
        if (keep_pf != nullptr) {
            evict_idle_dp_lru(/*skip_bi=*/keep_bi, /*protect_mru=*/true, /*protect_b16=*/true, /*protect_b64=*/false);
            if (rt_.code_pool_used_bytes() <= target_bytes) return;
            evict_pf_buckets();
            if (rt_.code_pool_used_bytes() <= target_bytes) return;
        }
        evict_idle_dp_lru(/*skip_bi=*/keep_bi, /*protect_mru=*/false, /*protect_b16=*/false, /*protect_b64=*/false);
        if (rt_.code_pool_used_bytes() <= target_bytes) return;
        if (c1_ctx_only) {
            evict_ctx_buckets(/*include_cb3=*/true);
            if (rt_.code_pool_used_bytes() <= target_bytes) return;
        }
    }
    // Tier 3: evict idle Prefill macro buckets (smallest reuse priority first)
    evict_pf_buckets();
    // Tier 4: evict idle verify_pre context buckets across DP & C1
    evict_c1_t12_all();
    evict_ctx_buckets(/*include_cb3=*/true);
}

void Dsv41Engine::evict_idle_dp_plans(int keep_bi) {
    ensure_code_pool_headroom(0ull, keep_bi, nullptr, -1, /*allow_pf=*/false);
}

bool Dsv41Engine::prepare_fb128_or_degrade() {
    if (cp_hyst_.fb128_degraded_to_f2) {
        prepare_dspark_dp(16);
        ensure_dspark_dp_ctx(16, 3);
        return false;
    }
    prepare_dspark_dp(64);
    if (!cp_hyst_.fb128_degraded_to_f2) {
        ensure_dspark_dp_ctx(64, 3);
    }
    if (cp_hyst_.fb128_degraded_to_f2) {
        prepare_dspark_dp(16);
        ensure_dspark_dp_ctx(16, 3);
        return false;
    }
    return true;
}

void Dsv41Engine::latch_fb128_f2() {
    const bool was_degraded = cp_hyst_.fb128_degraded_to_f2;
    cp_hyst_.fb128_degraded_to_f2 = true;
    if (dspark_dp_[5].built || dspark_dp_[5].verify_embed || idx_mme_dp_seg_[2][0]) {
        dspark_dp_[5] = DsparkDpBucket{};
        idx_mme_dp_seg_[2][0].reset();
        idx_mme_dp_seg_[2][1].reset();
        idx_mme_dp_seg_[2][2].reset();
    }
    if (!was_degraded && cfg_.rank == 0) {
        std::printf("[dsv41][CL-5] FB128 latched to F2 (2x FB96, cross-rank lockstep): code_pool=%.2f MiB\n",
                    double(rt_.code_pool_used_bytes()) / double(1ull << 20));
    }
    prepare_dspark_dp(16);
    ensure_dspark_dp_ctx(16, 3);
}

void Dsv41Engine::ensure_dspark_dp_ctx(int B_local, int ctx_bucket, int k_ver_override) {
    if (B_local <= 0 || B_local > kVerifyBatchMax) {
        throw std::invalid_argument("dsv41: ensure_dspark_dp_ctx B_local out of range: " + std::to_string(B_local));
    }
    if (B_local == 64 && ctx_bucket != 3) {
        throw std::invalid_argument("dsv41: FB128 (B_local=64) supports cb=3 only (got cb=" + std::to_string(ctx_bucket) + ")");
    }
    if (B_local == 64 && cp_hyst_.fb128_degraded_to_f2) {
        return;
    }
    const int keep_bi = dp_bucket_index(B_local);
    const int orig_B = B_local;
    // Constant-T FB96 (B=32, K=3, T=96) shares dspark_dp_[4] (B_plan=16, T=96) via KV-ABI v2 SRF tags.
    B_local = (B_local == 32) ? 16 : B_local;
    auto& bk = dspark_dp_[keep_bi];
    bk.last_used_seq = ++dp_lru_clock_;
    const int k_ver_plan = k_fold_for_batch(B_local);
    const int k_ver_orig = (k_ver_override > 0) ? k_ver_override : k_fold_for_batch(orig_B);
    const int k_idx_orig = dp_mme_idx_k_index(k_ver_orig);
    if (bk.ctx_built[ctx_bucket]) {
        if (ctx_bucket == 3 && B_local >= 2 && bk.verify_pre_idx_a[0]) {
            ensure_dp_mme_idx_plans(k_ver_orig, keep_bi);
            ensure_dp_cand_mme_plans(keep_bi);
        }
        return;
    }
    const bool use_dp_mme_idx = (B_local >= 2) && (ctx_bucket == 3) && dp_mme_idx_supported(B_local);
    if (ctx_bucket == 3) {
        bk.cur_verify_fold_sf0 = (B_local >= 2) ? pack_slot_fold(k_ver_plan, 0, 0) : 0u;
    }
    const bool use_mme_attn = (rt_.sram_usable() >= (45ull << 20));
    const bool p4_fused_ver = use_hbm_bf16_dense_ && (use_hbm_fp8_dense_ || use_tp4_dense_) && use_p4_fused_path_;
    const int T_ver = k_ver_plan * B_local;
    const bool dp_mme_hcmix = use_hbm_bf16_dense_ && (T_ver > (use_tp4_dense_ ? 128 : 24));
    const bool sym_dense_varies = use_sym_dense_hilo_ && (dense_hilo_var_bits_ != 0u);
    const bool dp_ep8_p9c_opt = !use_tp4_dense_ && !bk.use_sram_moe && bk.use_dyn_moe &&
                                use_c1_mega_mhc_ && use_hbm_bf16_dense_ && use_hbm_fp8_dense_ &&
                                use_p4_fused_path_ && !use_fp8_sh2_ &&
                                dsv41_dp_ep8_hc_sh13_db_allowed(use_sym_dense_hilo_, dense_hilo_var_bits_) &&
                                w55_ep8_hcmix_t_allowed(use_tp4_dense_, T_ver);
    const bool dp_mega_seam_b = (use_tp4_dense_ && use_c1_mega_mhc_ && use_hbm_bf16_dense_ &&
                                 use_p4_fused_path_ && !dp_mme_hcmix) ||
                                dp_ep8_p9c_opt;
    const bool dp_defer_hc_ffn = dp_ep8_p9c_opt && (bk.verify_hc_ffn_db[0] != nullptr);
    // W5b §0 #8 + 4B-W1.3 (#2A) + Phase 6 W1.1: double-buffered r2_db[cb][2] & r1_db[cb][2] replace 27 layers (cb==3)
    // or 31 layers (cb<3, L3..36 minus {8,14,20}; L37..39 h_mean4 stays static) across BOTH 4-card TP4 AND 8-card Form A!
    const bool use_pre_db_tp4 = (B_local >= (is_dp2_tp4() ? 1 : 2)) && (bk.use_sram_moe || bk.use_dyn_moe) &&
                                use_tp4_dense_ && use_mme_attn && p4_fused_ver && !dp_mme_hcmix &&
                                kv_.compact_cmp && (!use_hbm_fp8_dense_ || !sym_dense_varies) && (tp4_woa_grps() == 2);
    const bool use_pre_db_ep8 = (B_local >= 1) && !use_tp4_dense_ && (!bk.use_sram_moe || !bk.use_fp8_ag) &&
                                use_hbm_bf16_dense_ && use_hbm_fp8_dense_ && p4_fused_ver &&
                                use_mme_attn && kv_.compact_cmp && !dfly2_enabled_ && !sym_dense_varies && (tp4_woa_grps() == 8);
    const bool use_pre_db = use_pre_db_tp4 || use_pre_db_ep8;
    const uint64_t dp_idx_extra =
        use_dp_mme_idx
            ? (((k_idx_orig >= 0 && !idx_mme_dp_seg_[k_idx_orig][0])
                    ? ((cfg_.world_size == 8 && !use_tp4_dense_ && k_idx_orig == 0) ? (3600ull << 10) : (672ull << 10))
                    : 0ull) +
               (!dp_idx_cand_mme_t8_[0] ? (528ull << 10) : 0ull))
            : 0ull;
    const uint64_t ctx_need = (use_pre_db
                                   ? ((ctx_bucket < 3)
                                          ? ((B_local >= 16) ? (3840ull << 10) : ((B_local >= 4) ? (3584ull << 10) : (2816ull << 10)))
                                          : ((B_local >= 16) ? (6656ull << 10) : ((B_local >= 4) ? (5120ull << 10) : (4096ull << 10))))
                                   : ((B_local >= 16) ? (12288ull << 10)
                                                      : ((B_local >= 4) ? (8704ull << 10) : (7680ull << 10)))) +
                              dp_idx_extra;
    ensure_code_pool_headroom(ctx_need, keep_bi, nullptr, ctx_bucket, /*allow_pf=*/true);
    if (B_local == 64 &&
        (cp_hyst_.fb128_degraded_to_f2 ||
         (rt_.code_pool_used_bytes() + ctx_need) > CodePoolHysteresis::kHardLimitB)) {
        const bool was_degraded = cp_hyst_.fb128_degraded_to_f2;
        cp_hyst_.fb128_degraded_to_f2 = true;
        dspark_dp_[keep_bi] = DsparkDpBucket{};
        idx_mme_dp_seg_[2][0].reset();
        idx_mme_dp_seg_[2][1].reset();
        idx_mme_dp_seg_[2][2].reset();
        if (cfg_.rank == 0) {
            const char* reason = was_degraded ? "evict_thrash_or_forced" : "hard_limit_85MiB";
            std::printf("[dsv41][CL-5] FB128 cb=3 degraded to F2 (2x FB96, reason=%s): code_pool=%.2f MiB need=%.2f MiB limit=85.00 MiB\n",
                        reason,
                        double(rt_.code_pool_used_bytes()) / double(1ull << 20),
                        double(ctx_need) / double(1ull << 20));
        }
        return;
    }
    const uint64_t cp_before = rt_.code_pool_used_bytes();
    const bool use_t6_mme_idx = (B_local == 1) && (ctx_bucket == 3) && use_hbm_bf16_dense_ &&
                                (rt_.sram_usable() >= (45ull << 20)) && (kv_.max_cmp_r2 >= 8192) &&
                                (!kv_.compact_idx || kv_.index_mirror);
    const bool use_mme_idx = use_t6_mme_idx || use_dp_mme_idx;
    if (use_t6_mme_idx) ensure_t6_mme_idx_plans();
    if (use_dp_mme_idx) {
        ensure_dp_mme_idx_plans(k_ver_orig, keep_bi);
        ensure_dp_cand_mme_plans(keep_bi);
    }
    const bool pack_fp8_ag = bk.use_sram_moe && bk.use_fp8_ag;
    const bool use_dp_idx_db = use_pre_db && (ctx_bucket == 3) && use_mme_idx && kv_.host_offload && !dfly2_enabled_;
    if (use_pre_db) {
        for (int db = 0; db < 2; ++db) {
            bk.verify_pre_r2_db[ctx_bucket][db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*bk.verify_pre_r2_db[ctx_bucket][db], /*l=*/3, B_local, /*include_c1_moe=*/false, ctx_bucket, 0,
                                  pack_fp8_ag, false, 0, dp_mega_seam_b, false, false, /*pre_db_patch=*/true,
                                  0, false, dp_defer_hc_ffn);
            if (rt_.device_tick_enabled()) bk.verify_pre_r2_db[ctx_bucket][db]->set_prof_tag("dp_pre_r2_db" + std::to_string(db));
            bk.verify_pre_r2_db[ctx_bucket][db]->prepare();

            bk.verify_pre_r1_db[ctx_bucket][db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*bk.verify_pre_r1_db[ctx_bucket][db], /*l=*/21, B_local, /*include_c1_moe=*/false, ctx_bucket, 0,
                                  pack_fp8_ag, false, 0, dp_mega_seam_b, false, false, /*pre_db_patch=*/true,
                                  0, false, dp_defer_hc_ffn);
            if (rt_.device_tick_enabled()) bk.verify_pre_r1_db[ctx_bucket][db]->set_prof_tag("dp_pre_r1_db" + std::to_string(db));
            bk.verify_pre_r1_db[ctx_bucket][db]->prepare();
        }
    }
    if (use_dp_idx_db) {
        for (int db = 0; db < 2; ++db) {
            bk.verify_pre_idx_a_r1_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*bk.verify_pre_idx_a_r1_db[db], /*l=*/24, B_local, /*include_c1_moe=*/false,
                                  ctx_bucket, /*idx_split=*/1, false, false, 0, dp_mega_seam_b, false, false,
                                  /*pre_db_patch=*/true);
            if (rt_.device_tick_enabled()) bk.verify_pre_idx_a_r1_db[db]->set_prof_tag("dp_idx_a_r1_db" + std::to_string(db));
            bk.verify_pre_idx_a_r1_db[db]->prepare();

            bk.verify_pre_idx_b_r2_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*bk.verify_pre_idx_b_r2_db[db], /*l=*/2, B_local, /*include_c1_moe=*/false,
                                  ctx_bucket, /*idx_split=*/4, pack_fp8_ag, false, 0, false, false, false,
                                  /*pre_db_patch=*/true, 0, false, dp_defer_hc_ffn);
            if (rt_.device_tick_enabled()) bk.verify_pre_idx_b_r2_db[db]->set_prof_tag("dp_idx_b_r2_db" + std::to_string(db));
            bk.verify_pre_idx_b_r2_db[db]->prepare();

            bk.verify_pre_idx_b_r1_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*bk.verify_pre_idx_b_r1_db[db], /*l=*/20, B_local, /*include_c1_moe=*/false,
                                  ctx_bucket, /*idx_split=*/4, pack_fp8_ag, false, 0, false, false, false,
                                  /*pre_db_patch=*/true, 0, false, dp_defer_hc_ffn);
            if (rt_.device_tick_enabled()) bk.verify_pre_idx_b_r1_db[db]->set_prof_tag("dp_idx_b_r1_db" + std::to_string(db));
            bk.verify_pre_idx_b_r1_db[db]->prepare();
        }
    }
    for (int l = 0; l < 40; ++l) {
        const bool skip_pre_norm = dp_mega_seam_b && (l > 0) && (l != 1) && (l != 14);
        const int ii = (ctx_bucket == 3) ? index_source_ordinal(l) : -1;
        const bool is_special_idx = (ii >= 0) || (dfly2_enabled_ && (l == 28 || l == 32 || l == 36));
        if (ii >= 0 && (use_mme_idx || kv_.host_offload)) {
            if (use_mme_idx && !(use_dp_idx_db && ii >= 4)) {
                bk.verify_pre_idx_a[ii] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_pre(*bk.verify_pre_idx_a[ii], l, B_local, /*include_c1_moe=*/false, ctx_bucket,
                                      /*idx_split=*/1, false, false, 0, skip_pre_norm);
                if (rt_.device_tick_enabled()) bk.verify_pre_idx_a[ii]->set_prof_tag("dp_pre_idx_a_L" + std::to_string(l));
                bk.verify_pre_idx_a[ii]->prepare();
            }
            if (kv_.host_offload) {
                const int topk_sp = use_mme_idx ? 5 : 3;
                const bool share_topk = use_dp_mme_idx && !dfly2_enabled_ && (k_idx_orig >= 0) &&
                                        (idx_mme_dp_seg_[k_idx_orig][0] != nullptr) &&
                                        (dp_idx_cand_mme_t8_[0] != nullptr) && (ii != 0 && ii != 3 && ii != 4);
                if (!share_topk) {
                    bk.verify_pre_idx_topk[ii] = std::make_unique<DirectPlan>(rt_);
                    emit_verify_layer_pre(*bk.verify_pre_idx_topk[ii], l, B_local, /*include_c1_moe=*/false, ctx_bucket, /*idx_split=*/topk_sp);
                    if (rt_.device_tick_enabled()) bk.verify_pre_idx_topk[ii]->set_prof_tag("dp_pre_idx_topk_L" + std::to_string(l));
                    bk.verify_pre_idx_topk[ii]->prepare();
                }

                if (!use_dp_idx_db) {
                    bk.verify_pre_idx_b[ii] = std::make_unique<DirectPlan>(rt_);
                    emit_verify_layer_pre(*bk.verify_pre_idx_b[ii], l, B_local, /*include_c1_moe=*/false, ctx_bucket, /*idx_split=*/4,
                                          pack_fp8_ag, false, 0, false, false, false, false, 0, false, dp_defer_hc_ffn);
                    if (rt_.device_tick_enabled()) bk.verify_pre_idx_b[ii]->set_prof_tag("dp_pre_idx_b_L" + std::to_string(l));
                    bk.verify_pre_idx_b[ii]->prepare();
                }
            } else {
                bk.verify_pre_idx_b[ii] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_pre(*bk.verify_pre_idx_b[ii], l, B_local, /*include_c1_moe=*/false, ctx_bucket, /*idx_split=*/2,
                                      pack_fp8_ag, false, 0, false, false, false, false, 0, false, dp_defer_hc_ffn);
                if (rt_.device_tick_enabled()) bk.verify_pre_idx_b[ii]->set_prof_tag("dp_pre_idx_b_L" + std::to_string(l));
                bk.verify_pre_idx_b[ii]->prepare();
            }
        } else if (use_pre_db && verify_pre_db_layer_eligible(l, Dsv41KvCache::kv_src_slot(l), is_special_idx)) {
            continue;  // Served by verify_pre_r2_db[cb][l&1] / verify_pre_r1_db[cb][l&1] (excludes kv_src, idx & L37..39!)
        } else {
            bk.verify_pre[l][ctx_bucket] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*bk.verify_pre[l][ctx_bucket], l, B_local, /*include_c1_moe=*/false, ctx_bucket, 0,
                                  pack_fp8_ag, false, 0, skip_pre_norm, false, false, false, 0, false, dp_defer_hc_ffn);
            if (rt_.device_tick_enabled()) bk.verify_pre[l][ctx_bucket]->set_prof_tag("dp_pre_L" + std::to_string(l));
            bk.verify_pre[l][ctx_bucket]->prepare();
        }
    }
    if (B_local == 64 && rt_.code_pool_used_bytes() > CodePoolHysteresis::kHardLimitB) {
        const uint64_t over_b = rt_.code_pool_used_bytes();
        cp_hyst_.fb128_degraded_to_f2 = true;
        dspark_dp_[keep_bi] = DsparkDpBucket{};
        idx_mme_dp_seg_[2][0].reset();
        idx_mme_dp_seg_[2][1].reset();
        idx_mme_dp_seg_[2][2].reset();
        if (cfg_.rank == 0) {
            std::printf("[dsv41][CL-5] FB128 cb=3 degraded to F2 (reason=post_build_hard_limit_85MiB): "
                        "peak=%.2f MiB -> after_reclaim=%.2f MiB (limit=85.00 MiB)\n",
                        double(over_b) / double(1ull << 20),
                        double(rt_.code_pool_used_bytes()) / double(1ull << 20));
        }
        return;
    }
    bk.ctx_built[ctx_bucket] = true;
    if (cfg_.rank == 0) {
        const uint64_t cp_after = rt_.code_pool_used_bytes();
        const int64_t delta_b = int64_t(cp_after) - int64_t(cp_before);
        std::printf("[dsv41][CODE_POOL] bucket=B%d phase=ctx cb=%d delta=%+.1f KiB (total=%.2f MiB / 85.00 MiB)\n",
                    B_local, ctx_bucket, double(delta_b) / 1024.0, double(cp_after) / double(1ull << 20));
    }
}


void Dsv41Engine::ensure_zb_layer_w_buf() {
    if (zb_layer_w_buf_) return;
    zb_layer_w_buf_ = std::make_unique<DeviceBuffer>(dev_, 1024u);
    uint32_t tbl[40 * 4] = {};
    for (int l = 0; l < 40; ++l) {
        tbl[l * 4 + 0] = uint32_t(fp8_w13_addr_[l]);
        tbl[l * 4 + 1] = uint32_t(fp8_w13_addr_[l] >> 32);
        tbl[l * 4 + 2] = uint32_t(fp8_w2_addr_[l]);
        tbl[l * 4 + 3] = uint32_t(fp8_w2_addr_[l] >> 32);
    }
    rt_.pdma_h2d_sync(tbl, zb_layer_w_buf_->address(), sizeof(tbl));
}

void Dsv41Engine::prepare_dspark_dp(int B_local, bool allow_c1_t12) {
    if (!dspark_enabled_ && !dfly2_enabled_) throw std::runtime_error("dsv41: speculative drafter not enabled");
    if (B_local <= 0 || B_local > kVerifyBatchMax) {
        throw std::invalid_argument("dsv41: prepare_dspark_dp B_local out of range: " + std::to_string(B_local));
    }
    const int B_plan = (B_local == 32) ? 16 : B_local;
    const bool slots_too_small =
        (B_local == 64) ? (cap_verify_tokens(cfg_.max_slots) < 128)
                        : ((B_local > 16) ? (cfg_.max_slots <= 16) : (B_plan > cfg_.max_slots));
    if (slots_too_small && !(allow_c1_t12 && B_plan == 2)) {
        throw std::invalid_argument("dsv41: B_local exceeds cfg.max_slots");
    }
    if (B_plan == 64 && !use_tp4_dense_) {
        throw std::invalid_argument("dsv41: FB128 (B_local=64) requires 4-card TP4-Dense profile");
    }
    if (B_plan == 64 && cp_hyst_.fb128_degraded_to_f2) {
        prepare_dspark_dp(16, allow_c1_t12);
        return;
    }
    const int bi = dp_bucket_index(B_local);
    // Constant-T FB96 (B=32, K=3, T=96) shares dspark_dp_[4] (B_plan=16, T=96) via KV-ABI v2 SRF tags.
    B_local = B_plan;
    auto& bk = dspark_dp_[bi];
    if (bk.built) return;
    const int k_ver_plan = k_fold_for_batch(B_local);
    bk.cur_verify_fold_sf0 = (B_local >= 2) ? pack_slot_fold(k_ver_plan, 0, 0) : 0u;
    bk.cur_commit_fold_sf0 = (B_local >= 2 && !dfly2_enabled_) ? pack_slot_fold(k_ver_plan, 0, 0) : 0u;
    bk.cur_draft_slot_base = 0;
    if (B_local == 1) {
        c1_dense_1pass_ = 1;
    }
    // 4B-W1.3 (#2A): Accurate post-share base-bucket need (shared DP SRAM-MoE core built ONCE -> ~3.0 MiB saved per bucket!).
    const uint64_t sram_core_extra = (!dp_shared_sram_built_ && !use_hbm_fp8_moe_ && use_sram_fp8_moe_ &&
                                      (B_local >= 2)) ? (3328ull << 10) : 0ull;
    const uint64_t dp_need = (B_local <= 1) ? (6ull << 20)
                           : (B_local == 2) ? ((2560ull << 10) + sram_core_extra)
                           : (B_local == 4) ? ((3072ull << 10) + sram_core_extra)
                           : (B_local == 64) ? ((5376ull << 10) + sram_core_extra)
                                             : ((3584ull << 10) + sram_core_extra);
    if (use_tp4_dense_) {
        ensure_code_pool_headroom(dp_need, bi, nullptr, -1, /*allow_pf=*/true);
        if (B_local == 64 &&
            (cp_hyst_.fb128_degraded_to_f2 ||
             (rt_.code_pool_used_bytes() + dp_need) > CodePoolHysteresis::kHardLimitB)) {
            const bool was_degraded = cp_hyst_.fb128_degraded_to_f2;
            cp_hyst_.fb128_degraded_to_f2 = true;
            dspark_dp_[bi] = DsparkDpBucket{};
            if (cfg_.rank == 0) {
                const char* reason = was_degraded ? "evict_thrash_or_forced" : "hard_limit_85MiB";
                std::printf("[dsv41][CL-5] FB128 base degraded to F2 (2x FB96, reason=%s): code_pool=%.2f MiB need=%.2f MiB limit=85.00 MiB\n",
                            reason,
                            double(rt_.code_pool_used_bytes()) / double(1ull << 20),
                            double(dp_need) / double(1ull << 20));
            }
            prepare_dspark_dp(16, allow_c1_t12);
            return;
        }
    } else {
        ensure_code_pool_headroom(dp_need, bi, nullptr, -1, /*allow_pf=*/true);
    }
    const uint64_t cp_dp_start = rt_.code_pool_used_bytes();
    uint64_t cp_dp_prev = cp_dp_start;
    bk.B_local = B_local;

    const int T_ver = k_ver_plan * B_local;
    const int TG_ver = dp_groups_ * T_ver;
    const int T_drf = (B_local == 64) ? 0 : (kBlockSize * B_local);
    const int TG_drf = dp_groups_ * T_drf;
    const uint32_t UB = uint32_t(B_local);
    const uint32_t UTV = uint32_t(T_ver);
    const uint32_t UTD = uint32_t(T_drf);
    const uint64_t x_moe_in = (dp_groups_ > 1) ? sc_.x_glob : sc_.x_norm;
    const uint64_t y_moe_out = (cfg_.world_size > 1)
                                   ? ((dp_groups_ > 1) ? sc_.y_moe_glob : sc_.y_moe_part)
                                   : sc_.y_moe_sum;

    // 1. Verify plans (40 target layers)
    bk.verify_embed = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_em[4] = {
            t1(sc_.tok_ids, DType::I32, UTV),
            t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
            t3(sc_.h, DType::BF16, kDim, 4, UTV),
            t2(sc_.pre_mix_a, DType::F32, 4, UTV),
        };
        bk.verify_embed->add_tpc_grid(k_.embed_init, t_em, {}, {40u * UTV, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        if (rt_.device_tick_enabled()) bk.verify_embed->set_prof_tag("dp_embed");
        bk.verify_embed->prepare();
    }
    const int dyn_max_b = is_dp2_tp4() ? 64 : 16;
    const int ver_mme_min = is_dp2_tp4() ? 12 : 48;
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const uint32_t e_loc_u = uint32_t(ep_local_experts());
    bk.use_dyn_moe = (!use_tp4_dense_ || is_dp2_tp4()) && use_t2 && use_hbm_fp8_moe_ && (e_loc_u <= 64u || use_tp8_moe_) &&
                     (B_local <= dyn_max_b) && (TG_ver >= ver_mme_min) &&
                     (TG_ver == 12 || TG_ver == 24 || TG_ver == 48 || TG_ver == 96 ||
                      TG_ver == 192 || TG_ver == 256 || TG_ver == 384 || TG_ver == 768);
    bk.use_sram_moe = dsv41_use_sram_moe_for_verify(
        use_t2, bk.use_dyn_moe, use_sram_fp8_moe_, use_tp4_dense_, use_tp4_moe_,
        e_loc_u, rt_.sram_usable() >= kDsv41HighSramMinUsable, TG_ver);
    bk.use_fp8_ag = false;
    const bool can_w2_hilo_256 = !use_tp_moe() && (mme_moe2_f8_t512_.signal_count > 0) &&
                                 (uint64_t(e_loc_u) * 512ull <= sc_.moe_y_w2_rows);
    const bool hbm_all_wht64 = all_hbm_wht64();
    const bool hbm_mixed_wht64 = mixed_hbm_wht64();
    const bool any_hbm_w2_hilo = any_w2_hilo_hbm(/*is_prefill=*/false);
    const bool any_sram_w2_hilo = any_w2_hilo_sram(/*is_prefill=*/false);
    uint32_t dyn_m_cap = dsv41_w2_hilo_dyn_m_cap(
        is_dp2_tp4(), TG_ver, any_hbm_w2_hilo, cfg_.dyn_ovf_batch, can_w2_hilo_256);
    bk.dyn_m_cap = dyn_m_cap;
    uint32_t sram_m_cap = (TG_ver <= 12) ? 16u : ((TG_ver <= 24) ? 32u : ((TG_ver <= 64) ? 64u : ((TG_ver <= 128) ? 128u : 256u)));
    if (sram_m_cap <= 8u) sram_m_cap = 8u;
    else if (sram_m_cap <= 16u) sram_m_cap = 16u;
    else if (sram_m_cap <= 32u) sram_m_cap = 32u;
    else if (sram_m_cap <= 64u) sram_m_cap = 64u;
    else if (sram_m_cap <= 128u) sram_m_cap = 128u;
    else sram_m_cap = 256u;
    bk.use_w2_hilo = any_hbm_w2_hilo;
    bk.use_w13_hilo = is_dp2_tp4() && use_moe_fp8_143_ && bk.use_w2_hilo && bk.use_dyn_moe;
    bk.use_sram_w2_hilo = any_sram_w2_hilo;
    if ((bk.use_w2_hilo || bk.use_sram_w2_hilo) && sram_m_cap > 128u) sram_m_cap = 128u;
    if (use_tp4_moe_) sram_m_cap = std::min<uint32_t>(sram_m_cap, (bk.use_w2_hilo || bk.use_sram_w2_hilo) ? 32u : 64u);
    bk.sram_m_cap = sram_m_cap;
    bk.fused_post_prep = use_tp4_dense_ && bk.use_sram_moe && use_moe_fp8_143_ && use_hbm_bf16_dense_ &&
                         use_p4_fused_path_ && !use_hcl_fp32_;
    bk.direct_shared = tp4_sh_direct() && bk.use_sram_moe && use_moe_fp8_143_;
    // Preserve Prefill/Decode W13 arithmetic symmetry on L0..hbmL-1:
    // pf128_/pf256_/pf48_/C1 all run 1-pass FP8_143 W13 on early layers;
    // enabling HiLo W13 solely in dspark_verify_batch breaks PF/Decode symmetry.
    bk.use_hbm_w13_hilo = false;
    const uint32_t hbm_m_cap = bk.use_hbm_w13_hilo ? std::min<uint32_t>(sram_m_cap, 64u) : sram_m_cap;
    bk.hbm_m_cap = hbm_m_cap;

    auto cp_lap = [&](const char* phase) {
        const uint64_t now = rt_.code_pool_used_bytes();
        if (cfg_.rank == 0) {
            const int64_t d = int64_t(now) - int64_t(cp_dp_prev);
            std::printf("[dsv41][CODE_POOL] bucket=B%d phase=%s cb=-1 delta=%+.1f KiB (total=%.2f MiB / 85.00 MiB)\n",
                        B_local, phase, double(d) / 1024.0, double(now) / double(1ull << 20));
        }
        cp_dp_prev = now;
    };

    const bool split_shared = (use_tp4_dense_ ? (bk.use_sram_moe || bk.use_dyn_moe) : true) && use_t2 && use_hbm_bf16_dense_;
    const bool use_async_gather = bk.use_dyn_moe && (int(e_loc_u) <= 64 || use_tp8_moe_) && (rt_.sram_usable() >= (256ull << 10));
    const bool dp2_packed_ag = dp2_ver_packed_ag(T_ver) && split_shared && bk.use_dyn_moe && use_async_gather && !bk.direct_shared;
    bk.dp2_packed_ag = dp2_packed_ag;
    const uint64_t dp2_elem_b = (dp2_moe_f32() && !dp2_packed_ag) ? 4ull : 2ull;
    const uint64_t dp2_ver_sh_dst = is_dp2_tp4()
        ? (sc_.y_moe_glob + uint64_t(dp_rank_) * uint64_t(T_ver) * uint64_t(kDim) * dp2_elem_b)
        : 0ull;
    const uint64_t dp2_packed_sh_dst = dp2_packed_ag
        ? (sc_.y_moe_glob + uint64_t(TG_ver) * uint64_t(kDim) * 2ull)
        : 0ull;
    if (use_tp4_dense_ && bk.fused_post_prep && bk.direct_shared && split_shared &&
        !bk.use_dyn_moe && bk.use_sram_moe &&
        (!use_fp8_shared_expert_ || dsv41_dp_ep8_shared_db_allowed(use_sym_dense_hilo_, dense_hilo_var_bits_))) {
        for (int db = 0; db < 2; ++db) {
            bk.verify_post_attn_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_post_attn(*bk.verify_post_attn_db[db], db, B_local, /*c1_zb_sram=*/false,
                                        /*dp_sram_prep=*/bk.fused_post_prep,
                                        /*overlap_sh13=*/bk.fused_post_prep && bk.direct_shared,
                                        /*dp_zb_mode=*/0, /*dp_zb_kcap=*/0u, /*dp_zb_mcap=*/sram_m_cap);
            bk.verify_post_attn_db[db]->prepare();
            if (bk.use_hbm_w13_hilo) {
                bk.verify_post_attn_hilo_db[db] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_post_attn(*bk.verify_post_attn_hilo_db[db], db, B_local, /*c1_zb_sram=*/false,
                                            /*dp_sram_prep=*/bk.fused_post_prep,
                                            /*overlap_sh13=*/bk.fused_post_prep && bk.direct_shared,
                                            /*dp_zb_mode=*/0, /*dp_zb_kcap=*/0u, /*dp_zb_mcap=*/hbm_m_cap,
                                            /*db_patch=*/false, /*for_dp=*/false, /*defer_hc_ffn=*/false,
                                            /*c1_zb_mme=*/false, 0ull, 0ull, 0, 0ull, 32768u,
                                            /*dp_w13_hilo=*/true);
                bk.verify_post_attn_hilo_db[db]->prepare();
            }

            bk.shared_up_g_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_shared_up_gather(*bk.shared_up_g_db[db], db, T_ver,
                                               /*direct_to_ymoe=*/bk.direct_shared,
                                               /*skip_sh13=*/bk.fused_post_prep && bk.direct_shared);
            bk.shared_up_g_db[db]->prepare();
        }
    } else if (((!use_tp4_dense_ && dsv41_dp_ep8_shared_db_allowed(use_sym_dense_hilo_, dense_hilo_var_bits_)) ||
                (is_dp2_tp4() && (!use_fp8_shared_expert_ ||
                                  dsv41_dp_ep8_shared_db_allowed(use_sym_dense_hilo_, dense_hilo_var_bits_)))) &&
               split_shared && bk.use_dyn_moe && use_async_gather && !bk.direct_shared) {
        // Phase 6 W1.3 + Phase 7 W1.3: DB-patched verify_post_attn / shared_up_g / shared_dn / moe_prep
        // keeps ALL DP2xTP4 & DP8 buckets cleanly <= 85 MiB code_pool (0 evict)!
        for (int db = 0; db < 2; ++db) {
            if (is_dp2_tp4()) {
                bk.verify_post_attn_db[db] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_post_attn(*bk.verify_post_attn_db[db], db, B_local, /*c1_zb_sram=*/false,
                                            /*dp_sram_prep=*/false, /*overlap_sh13=*/false,
                                            /*dp_zb_mode=*/0, /*dp_zb_kcap=*/0u, /*dp_zb_mcap=*/0u,
                                            /*db_patch=*/true, /*for_dp=*/true, /*defer_hc_ffn=*/true);
                if (rt_.device_tick_enabled()) bk.verify_post_attn_db[db]->set_prof_tag("dp_post_attn_db" + std::to_string(db));
                bk.verify_post_attn_db[db]->prepare();

                bk.verify_hc_ffn_db[db] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_hc_ffn(*bk.verify_hc_ffn_db[db], db, T_ver, /*db_patch=*/true);
                if (rt_.device_tick_enabled()) bk.verify_hc_ffn_db[db]->set_prof_tag("dp_hc_ffn_db" + std::to_string(db));
                bk.verify_hc_ffn_db[db]->prepare();
            } else if (w55_ep8_hcmix_t_allowed(use_tp4_dense_, T_ver) && use_c1_mega_mhc_ &&
                       use_hbm_bf16_dense_ && use_hbm_fp8_dense_ && use_p4_fused_path_ && !use_fp8_sh2_ &&
                       dsv41_dp_ep8_hc_sh13_db_allowed(use_sym_dense_hilo_, dense_hilo_var_bits_)) {
                // Phase 9C-2 Track B: Overlap (hc_ffn + bf16_to_f8_hilo + d_sh13_f8) 100% behind HCL AllGather!
                bk.verify_hc_ffn_db[db] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_hc_ffn(*bk.verify_hc_ffn_db[db], db, T_ver, /*db_patch=*/true, /*with_sh13=*/true);
                if (rt_.device_tick_enabled()) bk.verify_hc_ffn_db[db]->set_prof_tag("dp_hc_ffn_sh13_db" + std::to_string(db));
                bk.verify_hc_ffn_db[db]->prepare();
            }
            bk.shared_up_g_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_shared_up_gather(*bk.shared_up_g_db[db], db, T_ver,
                                               /*direct_to_ymoe=*/false, /*skip_sh13=*/false,
                                               /*db_patch=*/true, /*sh_full_to_sout=*/is_dp2_tp4(),
                                               dp2_packed_sh_dst);
            if (rt_.device_tick_enabled()) bk.shared_up_g_db[db]->set_prof_tag("dp_shared_db" + std::to_string(db));
            bk.shared_up_g_db[db]->prepare();

            if (!is_dp2_tp4()) {
                bk.shared_dn_db[db] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_shared_dn(*bk.shared_dn_db[db], db, T_ver, /*db_patch=*/true, dp2_ver_sh_dst);
                if (rt_.device_tick_enabled()) bk.shared_dn_db[db]->set_prof_tag("dp_shared_dn_db" + std::to_string(db));
                bk.shared_dn_db[db]->prepare();
            }

            bk.moe_prep_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_moe_prep(*bk.moe_prep_db[db], db, TG_ver, x_moe_in, dyn_m_cap,
                                       /*route_only=*/true, /*fp8_143=*/use_moe_fp8_143_, /*db_patch=*/true,
                                       /*w13_hilo=*/bk.use_w13_hilo);
            if (rt_.device_tick_enabled()) bk.moe_prep_db[db]->set_prof_tag("dp_moe_prep_db" + std::to_string(db));
            bk.moe_prep_db[db]->prepare();
        }
    } else {
        for (int l = 0; l < 40; ++l) {
            auto& dl = bk.verify_layers[l];
            if (use_tp4_dense_) {
                bk.verify_post_attn[l] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_post_attn(*bk.verify_post_attn[l], l, B_local, /*c1_zb_sram=*/false,
                                            /*dp_sram_prep=*/bk.fused_post_prep,
                                            /*overlap_sh13=*/bk.fused_post_prep && bk.direct_shared,
                                            /*dp_zb_mode=*/0,
                                            /*dp_zb_kcap=*/0u,
                                            /*dp_zb_mcap=*/sram_m_cap,
                                            /*db_patch=*/false, /*for_dp=*/is_dp2_tp4());
                bk.verify_post_attn[l]->prepare();
            }
            if (split_shared) {
                if (!(use_tp4_dense_ && bk.use_sram_moe)) {
                    dl.shared_up = std::make_unique<DirectPlan>(rt_);
                    emit_verify_layer_shared_up(*dl.shared_up, l, T_ver);
                    dl.shared_up->prepare();
                }
                if (use_async_gather || bk.use_sram_moe) {
                    dl.shared_up_g = std::make_unique<DirectPlan>(rt_);
                    emit_verify_layer_shared_up_gather(*dl.shared_up_g, l, T_ver, /*direct_to_ymoe=*/bk.direct_shared,
                                                       /*skip_sh13=*/bk.fused_post_prep && bk.direct_shared);
                    dl.shared_up_g->prepare();
                }
                if (!bk.direct_shared) {
                    dl.shared_dn = std::make_unique<DirectPlan>(rt_);
                    emit_verify_layer_shared_dn(*dl.shared_dn, l, T_ver, false, dp2_ver_sh_dst);
                    dl.shared_dn->prepare();
                }
            } else {
                dl.shared = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_shared(*dl.shared, l, T_ver);
                dl.shared->prepare();
            }

            if (bk.use_dyn_moe) {
                dl.moe_prep = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_moe_prep(*dl.moe_prep, l, TG_ver, x_moe_in, dyn_m_cap,
                                           /*route_only=*/use_async_gather, /*fp8_143=*/use_moe_fp8_143_,
                                           /*db_patch=*/false, /*w13_hilo=*/bk.use_w13_hilo);
                dl.moe_prep->prepare();
            } else if (bk.use_sram_moe) {
                if (!bk.use_fp8_ag && !bk.fused_post_prep) {
                    dl.moe_prep = std::make_unique<DirectPlan>(rt_);
                    emit_verify_layer_moe_prep(*dl.moe_prep, l, TG_ver, x_moe_in, sram_m_cap, /*route_only=*/true, /*fp8_143=*/use_moe_fp8_143_);
                    dl.moe_prep->prepare();
                }
            } else {
                dl.moe_glob = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_moe_glob(*dl.moe_glob, l, TG_ver, x_moe_in, y_moe_out);
                dl.moe_glob->prepare();
            }
        }
    }
    cp_lap("ver_post+sh40");
    if (use_async_gather) {
        bk.moe_gather = std::make_unique<DirectPlan>(rt_);
        emit_moe_gather_plan(*bk.moe_gather, TG_ver, dyn_m_cap, uint32_t(kTopK), e_loc_u,
                             /*high_sram=*/false, 0, 0, /*fp8_143=*/use_moe_fp8_143_,
                             /*w13_hilo=*/bk.use_w13_hilo);
        if (rt_.device_tick_enabled()) bk.moe_gather->set_prof_tag("dp_moe_gather");
        bk.moe_gather->prepare();
    } else if (bk.use_sram_moe) {
        const uint64_t ag_x = bk.use_fp8_ag ? sc_.x_glob : 0ull;
        const uint32_t ag_stride = bk.use_fp8_ag ? 5376u : 0u;
        if (bk.use_fp8_ag) {
            const uint32_t max_per_tpc = std::max<uint32_t>(4u, (uint32_t(TG_ver) + 23u) / 24u);
            uint64_t s_cnt = 0, s_hits = 0;
            uint32_t cnt_stride = 64u;
            sram_route_addrs(rt_.sram_base(), /*high_sram=*/true, s_cnt, s_hits, cnt_stride, e_loc_u);
            bk.moe_prep_pkt = std::make_unique<DirectPlan>(rt_);
            const uint32_t s_mpkt[4] = {1u, uint32_t(kTopK),
                                        eplb_route_e_start(0, TG_ver, uint32_t(ep_e_start_default())), e_loc_u};
            if (use_moe_fp8_143_) {
                if (ep4_eplb_active_) {
                    DirectTpcTensor t_mpkt[10] = {
                        t2(sc_.x_glob, DType::I32, 1344u, uint32_t(TG_ver)),
                        t2(sc_.idx_glob, DType::I32, kTopK, uint32_t(TG_ver)),
                        t2(sc_.idx_local, DType::I32, kTopK, uint32_t(TG_ver)),
                        t2(sc_.top_w, DType::I32, kTopK, uint32_t(TG_ver)),
                        t2(s_cnt, DType::I32, cnt_stride, 24u),
                        t3(s_hits, DType::I32, max_per_tpc, e_loc_u, 24u),
                        t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                        t2(sc_.moe_x_scale, DType::I32, 64u, uint32_t(TG_ver)),
                        t1(sc_.tok_active, DType::I32, uint32_t(TG_ver)),
                        t1(eplb_lut_addr(0), DType::I32, kNumExperts),
                    };
                    const int tt_mpkt[10] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 0};
                    const int st_mpkt[4] = {-1, -1, 0, -1};
                    bk.moe_prep_pkt->add_tpc_grid(k_.route_pkt_f8_eplb, t_mpkt, s_mpkt, {24u, 1, 1, 1, 1},
                                                  0, 24, -1, 0, /*sig_sob=*/-1, 0xa, tt_mpkt, 0u, st_mpkt);
                } else {
                    DirectTpcTensor t_mpkt[9] = {
                        t2(sc_.x_glob, DType::I32, 1344u, uint32_t(TG_ver)),
                        t2(sc_.idx_glob, DType::I32, kTopK, uint32_t(TG_ver)),
                        t2(sc_.idx_local, DType::I32, kTopK, uint32_t(TG_ver)),
                        t2(sc_.top_w, DType::I32, kTopK, uint32_t(TG_ver)),
                        t2(s_cnt, DType::I32, cnt_stride, 24u),
                        t3(s_hits, DType::I32, max_per_tpc, e_loc_u, 24u),
                        t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                        t2(sc_.moe_x_scale, DType::I32, 64u, uint32_t(TG_ver)),
                        t1(sc_.tok_active, DType::I32, uint32_t(TG_ver)),
                    };
                    bk.moe_prep_pkt->add_tpc_grid(k_.route_pkt_f8, t_mpkt, s_mpkt, {24u, 1, 1, 1, 1}, 0, 24, -1, 0, /*sig_sob=*/-1);
                }
            } else {
                DirectTpcTensor t_mpkt[8] = {
                    t2(sc_.x_glob, DType::I32, 1344u, uint32_t(TG_ver)),
                    t2(sc_.idx_glob, DType::I32, kTopK, uint32_t(TG_ver)),
                    t2(sc_.idx_local, DType::I32, kTopK, uint32_t(TG_ver)),
                    t2(sc_.top_w, DType::I32, kTopK, uint32_t(TG_ver)),
                    t2(s_cnt, DType::I32, cnt_stride, 24u),
                    t3(s_hits, DType::I32, max_per_tpc, e_loc_u, 24u),
                    t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                    t1(sc_.tok_active, DType::I32, uint32_t(TG_ver)),
                };
                bk.moe_prep_pkt->add_tpc_grid(k_.route_pkt, t_mpkt, s_mpkt, {24u, 1, 1, 1, 1}, 0, 24, -1, 0, /*sig_sob=*/-1);
            }
            bk.moe_prep_pkt->prepare();
        }
        {
            bk.moe_gather = std::make_unique<DirectPlan>(rt_);
            emit_moe_gather_plan(*bk.moe_gather, TG_ver, sram_m_cap, uint32_t(kTopK), e_loc_u, /*high_sram=*/true, ag_x, ag_stride, /*fp8_143=*/use_moe_fp8_143_);
            bk.moe_gather->prepare();
            if (bk.use_hbm_w13_hilo) {
                bk.moe_gather_hilo = std::make_unique<DirectPlan>(rt_);
                emit_moe_gather_plan(*bk.moe_gather_hilo, TG_ver, hbm_m_cap, uint32_t(kTopK), e_loc_u,
                                     /*high_sram=*/true, ag_x, ag_stride, /*fp8_143=*/true, /*w13_hilo=*/true);
                bk.moe_gather_hilo->prepare();
            }
            ensure_dp_shared_sram_moe_plans();
            emit_sram_moe_bucket_tails(TG_ver, sram_m_cap, y_moe_out, bk.sram_swiglu, bk.sram_reduce,
                                       use_tp4_moe_ ? 96u : 48u, bk.use_sram_w2_hilo ? 1 : 0, /*reduce_accum=*/bk.direct_shared);
            emit_sram_moe_overflow_plans(TG_ver, sram_m_cap, y_moe_out, bk.moe_gather_ovf, bk.sram_ovf_exp, bk.sram_ovf_red,
                                         ag_x, ag_stride, bk.use_sram_w2_hilo ? 1 : 0);
            if (any_wht64_sram()) {
                emit_sram_moe_bucket_tails(TG_ver, sram_m_cap, y_moe_out, bk.sram_swiglu_wht64, bk.sram_reduce_wht64,
                                           use_tp4_moe_ ? 96u : 48u, /*w2_hilo_override=*/0, /*reduce_accum=*/bk.direct_shared,
                                           /*use_wht64=*/true);
                std::unique_ptr<DirectPlan> unused_gather_ovf;
                emit_sram_moe_overflow_plans(TG_ver, sram_m_cap, y_moe_out, unused_gather_ovf,
                                             bk.sram_ovf_exp_wht64, bk.sram_ovf_red_wht64,
                                             ag_x, ag_stride, /*w2_hilo_override=*/0, /*use_wht64=*/true);
            }
            if (use_tp4_moe_ && use_moe_fp8_143_ && !use_hcl_fp32_ && (kTopK == 6) &&
                (2 * TG_ver <= cfg_.max_prefill_tokens)) {
                // Phase 8 W3.2: Canonical j=0..5 F32 EO overflow staging into dead sc_.y_moe_grp (+0 B HBM)
                // so multi-pass identical-prompt C7..C64 overflow is 100% bit-identical to single-pass reduce!
                const uint32_t g_sh = (uint32_t(TG_ver) >= 48u) ? 1u : 0u;
                const uint32_t m_cap_w2_s = bk.use_sram_w2_hilo ? (2u * sram_m_cap) : sram_m_cap;
                const uint32_t rd_hilo_s  = bk.use_sram_w2_hilo ? 0x200u : 0u;
                const uint32_t ovf_rows   = uint32_t(kTopK) * uint32_t(TG_ver);
                DirectTpcTensor t_rd[7] = {
                    t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap_w2_s, e_loc_u),
                    t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                    t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                    t2(sc_.idx_local, DType::I32, uint32_t(kTopK), uint32_t(TG_ver)),
                    t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kTopK), uint32_t(TG_ver)),
                    t2(sc_.y_moe_grp, DType::F32, kDim, ovf_rows),
                    t1(sc_.moe_meta, DType::I32, 384u),
                };
                const int srd_tags[2] = {-1, 0};
                bk.sram_ovf_red = std::make_unique<DirectPlan>(rt_);
                const uint32_t s_rd1[2] = {g_sh | 0x100u | rd_hilo_s | 0x400u | 0x1000u, 0u};
                bk.sram_ovf_red->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd1, {uint32_t(TG_ver) << g_sh, 1, 1, 1, 1},
                                              0, 24, -1, 0, -1, 0xa, {}, 0, srd_tags);
                bk.sram_ovf_red->prepare();

                bk.hbm_ovf_red_init = std::make_unique<DirectPlan>(rt_);
                const uint32_t s_rd0[2] = {g_sh | rd_hilo_s | 0x400u | 0x1000u, 0u};
                bk.hbm_ovf_red_init->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd0, {uint32_t(TG_ver) << g_sh, 1, 1, 1, 1},
                                                  0, 24, -1, 0, -1, 0xa, {}, 0, srd_tags);
                bk.hbm_ovf_red_init->prepare();

                if (any_wht64_sram() || any_wht64_hbm()) {
                    DirectTpcTensor t_rd_w[7] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, sram_m_cap, e_loc_u),
                        t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                        t2(sc_.idx_local, DType::I32, uint32_t(kTopK), uint32_t(TG_ver)),
                        t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kTopK), uint32_t(TG_ver)),
                        t2(sc_.y_moe_grp, DType::F32, kDim, ovf_rows),
                        t1(sc_.moe_meta, DType::I32, 384u),
                    };
                    bk.sram_ovf_red_wht64 = std::make_unique<DirectPlan>(rt_);
                    const uint32_t s_rd1w[2] = {g_sh | 0x100u | 0x400u | 0x1000u, 0u};
                    bk.sram_ovf_red_wht64->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd_w, s_rd1w, {uint32_t(TG_ver) << g_sh, 1, 1, 1, 1},
                                                        0, 24, -1, 0, -1, 0xa, {}, 0, srd_tags);
                    bk.sram_ovf_red_wht64->prepare();

                    bk.hbm_ovf_red_init_wht64 = std::make_unique<DirectPlan>(rt_);
                    const uint32_t s_rd0w[2] = {g_sh | 0x400u | 0x1000u, 0u};
                    bk.hbm_ovf_red_init_wht64->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd_w, s_rd0w, {uint32_t(TG_ver) << g_sh, 1, 1, 1, 1},
                                                            0, 24, -1, 0, -1, 0xa, {}, 0, srd_tags);
                    bk.hbm_ovf_red_init_wht64->prepare();
                }

                bk.hbm_ovf_fin = std::make_unique<DirectPlan>(rt_);
                DirectTpcTensor t_fin[4] = {
                    t2(sc_.y_moe_grp, DType::F32, kDim, ovf_rows),
                    t1(shared_w_->addr("l0.ffn_norm"), DType::F32, kDim),
                    t2(sc_.sh_act_scale, DType::F32, 64u, UTV),
                    t2(y_moe_out, DType::BF16, kDim, uint32_t(TG_ver)),
                };
                const uint32_t s_fin[1] = {32u | (bk.direct_shared ? 2u : 0u)};
                bk.hbm_ovf_fin->add_tpc_grid(k_.wob_rescale_bf16, t_fin, s_fin,
                                             {40u * uint32_t(TG_ver), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                bk.hbm_ovf_fin->prepare();

                if (bk.direct_shared && hbm_fp8_layers_ > 0) {
                    const uint32_t s_cp[1] = {64u};
                    bk.sram_ovf_save_sh = std::make_unique<DirectPlan>(rt_);
                    DirectTpcTensor t_sv[4] = {
                        t2(y_moe_out, DType::BF16, kDim, uint32_t(TG_ver)),
                        t1(shared_w_->addr("l0.ffn_norm"), DType::F32, kDim),
                        t2(sc_.sh_act_scale, DType::F32, 64u, UTV),
                        t2(sc_.s_out, DType::BF16, kDim, uint32_t(TG_ver)),
                    };
                    bk.sram_ovf_save_sh->add_tpc_grid(k_.wob_rescale_bf16, t_sv, s_cp,
                                                      {40u * uint32_t(TG_ver), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    bk.sram_ovf_save_sh->prepare();

                    bk.sram_ovf_rest_sh = std::make_unique<DirectPlan>(rt_);
                    DirectTpcTensor t_rs[4] = {
                        t2(sc_.s_out, DType::BF16, kDim, uint32_t(TG_ver)),
                        t1(shared_w_->addr("l0.ffn_norm"), DType::F32, kDim),
                        t2(sc_.sh_act_scale, DType::F32, 64u, UTV),
                        t2(y_moe_out, DType::BF16, kDim, uint32_t(TG_ver)),
                    };
                    bk.sram_ovf_rest_sh->add_tpc_grid(k_.wob_rescale_bf16, t_rs, s_cp,
                                                      {40u * uint32_t(TG_ver), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                    bk.sram_ovf_rest_sh->prepare();
                }
            }
            if (cfg_.rank == 0) {
                std::printf("[dsv41] DP4xEP4 Hybrid SRAM Ping-Pong MoE ready: B_local=%d TG_ver=%d m_cap=%u hbmL=%d/40 fp8_ag=%d w2_hilo=%d(sram=%d) hbm_w13_hilo=%d hcl_fp32=%d fused_prep=%d direct_sh=%d code_pool=%.1f MiB\n",
                            B_local, TG_ver, sram_m_cap, hbm_fp8_layers_, bk.use_fp8_ag ? 1 : 0,
                            bk.use_w2_hilo ? 1 : 0, bk.use_sram_w2_hilo ? 1 : 0,
                            bk.use_hbm_w13_hilo ? 1 : 0, use_hcl_fp32_ ? 1 : 0,
                            bk.fused_post_prep ? 1 : 0, bk.direct_shared ? 1 : 0,
                            double(rt_.code_pool_used_bytes()) / double(1ull << 20));
            }
        }
    }
    cp_lap("sram_moe_chunks");
    const bool dp_mme_hcmix = use_hbm_bf16_dense_ && (T_ver > (use_tp4_dense_ ? 128 : 24));
    const bool dp_ep8_p9c_opt = !use_tp4_dense_ && !bk.use_sram_moe && bk.use_dyn_moe &&
                                use_c1_mega_mhc_ && use_hbm_bf16_dense_ && use_hbm_fp8_dense_ &&
                                use_p4_fused_path_ && !use_fp8_sh2_ &&
                                dsv41_dp_ep8_hc_sh13_db_allowed(use_sym_dense_hilo_, dense_hilo_var_bits_) &&
                                w55_ep8_hcmix_t_allowed(use_tp4_dense_, T_ver);
    const bool dp_mega_seam_b = (use_tp4_dense_ && use_c1_mega_mhc_ && use_hbm_bf16_dense_ &&
                                 use_p4_fused_path_ && !dp_mme_hcmix) ||
                                dp_ep8_p9c_opt;
    const uint64_t dp2_ver_ysum = is_dp2_tp4()
        ? (sc_.y_moe_sum + uint64_t(dp_rank_) * uint64_t(T_ver) * uint64_t(kDim) * dp2_elem_b)
        : 0ull;
    if (dp_mega_seam_b) {
        const bool dp_ver_ag = use_tp4_dense_ && tp4_use_ag(T_ver);
        const bool dp_ver_f32 = use_tp4_dense_ ? (dp2_moe_f32() && !dp2_packed_ag)
                                               : (use_hcl_fp32_ && (cfg_.world_size > 1));
        const bool dp_1p_safe = (B_local == 1) && (c1_dense_1pass_ >= 1);
        const bool b8_1p = false;
        const bool hilo_qkv = layer_dense_hilo(0, kDenseHiloBitWqkv, use_hbm_fp8_dense_hilo_ && !b8_1p && !dp_1p_safe);
        const uint32_t hm_qkv = hilo_qkv ? 2u : 1u;
        const bool need_xnorm_f8 = use_fp8_wqa_ || use_fp8_wkv_;
        const uint32_t W = uint32_t(cfg_.world_size);
        const uint32_t ag_stride_e = 3u * UTV * uint32_t(kDim);
        const uint64_t packed_sub_addr = sc_.y_moe_ag + uint64_t(dp_rank_) * uint64_t(T_ver) * uint64_t(kDim) * 2ull;
        const uint64_t packed_aux_addr = sc_.y_moe_ag + uint64_t(dp_rank_ * 12 + 2) * uint64_t(T_ver) * uint64_t(kDim) * 2ull;
        bk.verify_post_moe = std::make_unique<DirectPlan>(rt_);
        if (dp2_packed_ag) {
            DirectTpcTensor t_sub_p = t3(packed_sub_addr, DType::BF16, kDim, UTV, W);
            t_sub_p.strides[0] = 1u;
            t_sub_p.strides[1] = kDim;
            t_sub_p.strides[2] = ag_stride_e;
            DirectTpcTensor t_aux_p = t3(packed_aux_addr, DType::BF16, kDim, UTV, uint32_t(tp_size_));
            t_aux_p.strides[0] = 1u;
            t_aux_p.strides[1] = kDim;
            t_aux_p.strides[2] = ag_stride_e;
            DirectTpcTensor t_hp[6] = {
                t_sub_p,
                t_aux_p,
                t3(sc_.h, DType::BF16, kDim, 4, UTV),
                t2(sc_.hc_post, DType::F32, 4, UTV),
                t2(sc_.hc_comb, DType::F32, 16, UTV),
                t3(sc_.h, DType::BF16, kDim, 4, UTV),
            };
            const uint32_t s_hp[1] = {1u /*aux*/ | 4u /*ag_reduce*/ | 32u /*aux_ag*/};
            bk.verify_post_moe->add_tpc_grid(k_.hc_post, t_hp, s_hp, {40u * UTV, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        } else {
            emit_layer_post_moe(*bk.verify_post_moe, 0, T_ver, dp_ver_f32, false, -1, dp_ver_ag,
                                false, -1, false, /*no_aux=*/use_tp4_dense_, dp2_ver_ysum);
        }
        if (rt_.device_tick_enabled()) bk.verify_post_moe->set_prof_tag("dp_post_moe");
        bk.verify_post_moe->prepare();

        const uint64_t sub_addr = dp2_packed_ag ? packed_sub_addr
                                                : (dp_ver_ag ? sc_.y_moe_ag : (dp2_ver_ysum ? dp2_ver_ysum : sc_.y_moe_sum));
        const uint32_t mm_b_flags = (dp2_packed_ag ? (1u /*MM_AUX*/ | 16u /*MM_AG_REDUCE*/ | 1024u /*MM_AUX_AG*/)
                                                   : ((!use_tp4_dense_) ? 1u /*MM_AUX: add sc_.s_out!*/ : 0u))
            | ((!dp2_packed_ag && dp_ver_ag) ? 16u /*MM_AG_REDUCE*/ : 0u)
            | 32u /*MM_DO_NORM*/
            | 64u /*MM_OUT_BF16*/
            | (need_xnorm_f8 ? 128u /*MM_OUT_F8*/ : 0u)
            | ((need_xnorm_f8 && hilo_qkv) ? 256u /*MM_OUT_HILO*/ : 0u)
            | (dp_ver_f32 ? 512u /*MM_F32_SUB*/ : 0u);
        const uint32_t s_mm_b[2] = {mm_b_flags, f32_bits(kNormEps)};
        const int tt_mm_b[13] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1};
        for (int db = 0; db < 2; ++db) {
            const std::string nlp = "l" + std::to_string(2 + db);
            bk.verify_post_moe_db[db] = std::make_unique<DirectPlan>(rt_);
            DirectTpcTensor t_sub = (dp_ver_ag || dp2_packed_ag)
                ? t3(sub_addr, DType::BF16, kDim, UTV, W)
                : t2(sub_addr, dp_ver_f32 ? DType::F32 : DType::BF16, kDim, UTV);
            DirectTpcTensor t_aux = dp2_packed_ag
                ? t3(packed_aux_addr, DType::BF16, kDim, UTV, uint32_t(tp_size_))
                : t2(sc_.s_out, DType::BF16, kDim, UTV);
            if (dp2_packed_ag) {
                t_sub.strides[0] = 1u; t_sub.strides[1] = kDim; t_sub.strides[2] = ag_stride_e;
                t_aux.strides[0] = 1u; t_aux.strides[1] = kDim; t_aux.strides[2] = ag_stride_e;
            }
            DirectTpcTensor t_mm_b[13] = {
                t_sub,
                t_aux,
                t3(sc_.h, DType::BF16, kDim, 4, UTV),
                t2(sc_.hc_post, DType::F32, 4, UTV),
                t2(sc_.hc_comb, DType::F32, 16, UTV),
                t3(sc_.h, DType::BF16, kDim, 4, UTV),
                t1(sc_.dense_x_scale_b, DType::F32, 64u),
                t2(sc_.dense_x_scale_b, DType::F32, 64u, UTV),
                t2(sc_.pre_mix_a, DType::F32, 4, UTV),
                t1(shared_w_->addr(nlp + ".attn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UTV),
                t2(sc_.x_ffn_f8, DType::U8, kDim, hm_qkv * UTV),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UTV),
            };
            bk.verify_post_moe_db[db]->add_tpc_grid(k_.mega_mhc_f8, t_mm_b, s_mm_b,
                                                   {UTV, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa, tt_mm_b);
            if (rt_.device_tick_enabled()) bk.verify_post_moe_db[db]->set_prof_tag("dp_post_moe_db" + std::to_string(db));
            bk.verify_post_moe_db[db]->prepare();
        }
    } else if (use_fp8_sh2_ && !use_tp4_dense_) {
        const bool dp_ver_f32 = use_hcl_fp32_ && (cfg_.world_size > 1);
        for (int l = 0; l < 40; ++l) {
            const int sh_ov = (B_local == 1) ? (layer_sh_hilo(l, T_ver) ? 1 : 0) : -1;
            bk.verify_post_moe_l[l] = std::make_unique<DirectPlan>(rt_);
            emit_layer_post_moe(*bk.verify_post_moe_l[l], l, T_ver, dp_ver_f32,
                                /*fp8_sh2=*/true, -1, false, false, sh_ov);
            if (rt_.device_tick_enabled()) bk.verify_post_moe_l[l]->set_prof_tag("dp_post_moe_L" + std::to_string(l));
            bk.verify_post_moe_l[l]->prepare();
        }
    } else {
        bk.verify_post_moe = std::make_unique<DirectPlan>(rt_);
        emit_layer_post_moe(*bk.verify_post_moe, 0, T_ver,
                            (!use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1)) || dp2_moe_f32(),
                            /*fp8_sh2=*/false, -1, use_tp4_dense_ && tp4_use_ag(T_ver), false, -1, false,
                            /*no_aux=*/use_tp4_dense_, dp2_ver_ysum);
        if (rt_.device_tick_enabled()) bk.verify_post_moe->set_prof_tag("dp_post_moe");
        bk.verify_post_moe->prepare();
    }
    cp_lap("ver_post_moe");
    const bool build_dyn_exec = bk.use_dyn_moe || (bk.use_sram_moe && hbm_fp8_layers_ > 0);
    if (build_dyn_exec) {
        if (!dp_shared_dyn_moe_set_) {
            dp_shared_dyn_moe_set_ = std::make_shared<DirectDynMmeSet>(
                rt_, 4u, use_tp_moe() ? 512u : 128u, use_tp_moe() ? (512u << 10) : (256u << 10));
        }
        bk.dyn_moe_set = dp_shared_dyn_moe_set_;
    } else if (!use_tp4_dense_ && use_t2 && (use_hbm_fp8_moe_ || use_draft_fp8_moe_) && fp8_mtp_w13_addr_[0] != 0) {
        bk.dyn_moe_set = std::make_shared<DirectDynMmeSet>(rt_, 4u, 128u, 128u << 10);
    }
    if (build_dyn_exec) {
        const uint32_t F_loc = uint32_t(moe_inter_dim());
        const bool exec_w13_hilo = bk.use_dyn_moe ? bk.use_w13_hilo : bk.use_hbm_w13_hilo;
        const uint32_t exec_m_cap = bk.use_dyn_moe ? dyn_m_cap : hbm_m_cap;
        const uint32_t exec_m_cap_w13 = exec_w13_hilo ? (2u * exec_m_cap) : exec_m_cap;
        const uint32_t rd_acc_bit  = bk.direct_shared ? 0x100u : 0u;
        const bool exec_f32 = (!use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1)) || (dp2_moe_f32() && !dp2_packed_ag);
        const bool exec_add_sh = is_dp2_tp4() && !dp2_packed_ag;
        const DType y_out_dt = exec_f32 ? DType::F32 : DType::BF16;
        const uint32_t rd_f32_bit = exec_f32 ? 0x400u : 0u;
        const uint32_t wr_add_flags = 4u | (exec_f32 ? 8u : 0u);
        const uint32_t par_shift = use_tp_moe() ? ((exec_m_cap >= 32u) ? 1u : 0u)
                                                : ((exec_m_cap >= 32u) ? 2u : 1u);
        const uint32_t p_step = 1u << par_shift;
        auto build_dyn_exec_variant = [&](bool wht64, bool is_primary,
                                          std::unique_ptr<DirectPlan>& out_exec,
                                          std::unique_ptr<DirectPlan>& out_pipe,
                                          std::unique_ptr<DirectPlan>& out_ovf_exec,
                                          std::unique_ptr<DirectPlan>& out_hbm_ovf_exp,
                                          std::unique_ptr<DirectPlan>& out_hbm_ovf_red,
                                          std::unique_ptr<DirectPlan>& out_hbm_ovf_red_init) {
            const bool v_w2_hilo = !wht64 && bk.use_w2_hilo;
            const uint32_t exec_m_cap_w2 = v_w2_hilo ? (2u * exec_m_cap) : exec_m_cap;
            const uint32_t sw_w2_bit = wht64 ? dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) : (v_w2_hilo ? 0x100u : 0u);
            const uint32_t sw_hilo_bit = sw_w2_bit | (exec_w13_hilo ? 0x200u : 0u);
            const uint32_t rd_hilo_bit = v_w2_hilo ? 0x200u : 0u;
            // A) Fallback 2-stage plan (used only if one expert half has 0 active experts)
            out_exec = std::make_unique<DirectPlan>(rt_);
            {
                auto& pe = *out_exec;
                pe.add_dyn_mme(bk.dyn_moe_set.get(), 0u, -1, 0);
                pe.set_next_dyn_wait(0);
                if (use_moe_fp8_143_) {
                    DirectTpcTensor t_sw[8] = {
                        use_tp_w13_tb() ? t3(sc_.moe_y_w13, DType::BF16, F_loc, 2u * exec_m_cap_w13, e_loc_u)
                                        : t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, exec_m_cap_w13, e_loc_u),
                        t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                        t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                        t3(sc_.moe_act_exp, DType::U8, F_loc, exec_m_cap_w2, e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t s_sw[3] = {f32_bits(kSwigluLimit), 0u, par_shift | sw_hilo_bit};
                    pe.add_tpc_grid(k_.moe_mme_swiglu_f8, t_sw, s_sw, {p_step * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
                    pe.add_dyn_mme(bk.dyn_moe_set.get(), 1u, 1, 2);
                    pe.set_next_dyn_wait(1);
                    DirectTpcTensor t_rd[7] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, exec_m_cap_w2, e_loc_u),
                        t2(w2_c_scale_addr_[0], DType::BF16, kDim, 40u * e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, uint32_t(TG_ver)),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(TG_ver)),
                        t2(y_moe_out, y_out_dt, kDim, uint32_t(TG_ver)),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t g_sh = (uint32_t(TG_ver) == 12u || (uint32_t(TG_ver) >= 48u && uint32_t(TG_ver) < 192u)) ? 1u : 0u;
                    const uint32_t s_rd[2] = {g_sh | rd_acc_bit | rd_hilo_bit | rd_f32_bit, uint32_t(-1)};
                    const uint32_t rd_rows = uint32_t(TG_ver) << g_sh;
                    if (exec_add_sh) {
                        pe.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {rd_rows, 1, 1, 1, 1}, 0, 24, 2, 1, 3);
                        DirectTpcTensor t_wr[4] = {
                            t2(sc_.s_out, DType::BF16, kDim, UTV),
                            t1(shared_w_->addr("l0.ffn_norm"), DType::F32, kDim),
                            t2(sc_.sh_act_scale, DType::F32, 64u, UTV),
                            t2(dp2_ver_sh_dst, y_out_dt, kDim, UTV),
                        };
                        const uint32_t s_wr[1] = {wr_add_flags};
                        pe.add_tpc_grid(k_.wob_rescale_bf16, t_wr, s_wr, {40u * UTV, 1, 1, 1, 1}, 0, 24,
                                        3, std::min<uint32_t>(24u, rd_rows), -1);
                    } else {
                        pe.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {rd_rows, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
                    }
                } else {
                    DirectTpcTensor t_sw[4] = {
                        t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, exec_m_cap, e_loc_u),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                        t3(sc_.moe_act_exp, DType::U8, kInterDim, exec_m_cap, e_loc_u),
                    };
                    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
                    pe.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
                    pe.add_dyn_mme(bk.dyn_moe_set.get(), 1u, 1, 2);
                    pe.set_next_dyn_wait(1);
                    DirectTpcTensor t_rd[4] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, exec_m_cap, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, uint32_t(TG_ver)),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(TG_ver)),
                        t2(y_moe_out, y_out_dt, kDim, uint32_t(TG_ver)),
                    };
                    const uint32_t g_sh = (uint32_t(TG_ver) == 12u || uint32_t(TG_ver) >= 48u) ? 1u : 0u;
                    const uint32_t s_rd[1] = {g_sh | rd_f32_bit};
                    const uint32_t rd_rows = uint32_t(TG_ver) << g_sh;
                    if (exec_add_sh) {
                        pe.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {rd_rows, 1, 1, 1, 1}, 0, 24, 2, 1, 3);
                        DirectTpcTensor t_wr[4] = {
                            t2(sc_.s_out, DType::BF16, kDim, UTV),
                            t1(shared_w_->addr("l0.ffn_norm"), DType::F32, kDim),
                            t2(sc_.sh_act_scale, DType::F32, 64u, UTV),
                            t2(dp2_ver_sh_dst, y_out_dt, kDim, UTV),
                        };
                        const uint32_t s_wr[1] = {wr_add_flags};
                        pe.add_tpc_grid(k_.wob_rescale_bf16, t_wr, s_wr, {40u * UTV, 1, 1, 1, 1}, 0, 24,
                                        3, std::min<uint32_t>(24u, rd_rows), -1);
                    } else {
                        pe.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {rd_rows, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
                    }
                }
                if (rt_.device_tick_enabled()) pe.set_prof_tag(wht64 ? "dp_dyn_moe_exec_wht64" : "dp_dyn_moe_exec");
                pe.prepare();
            }
            // B) Primary 4-stage MME||TPC pipelined plan (hides 100% of swiglu behind MME w13_B and w2_A!)
            if (e_loc_u >= 16u) {
                const uint32_t e_half = e_loc_u / 2u;
                const uint64_t y13_stride = uint64_t(exec_m_cap_w13) * (2u * F_loc) * 2ull;
                const uint64_t a_stride   = uint64_t(exec_m_cap_w2) * F_loc;
                const uint32_t s_lim[1]   = {f32_bits(kSwigluLimit)};
                if (is_primary) {
                    bk.use_lpt_pipe = bk.use_dyn_moe && !bk.use_sram_moe && cfg_.dyn_ovf_batch && use_moe_fp8_143_ &&
                                      !exec_w13_hilo && !use_tp_w13_tb() && (F_loc == 2304u) &&
                                      (e_loc_u <= 96u);
                }
                out_pipe = std::make_unique<DirectPlan>(rt_);
                auto& pp = *out_pipe;
                // Stage 0: w13[A] -> sob 0 (dyn_wait 0), parity-isolated fence 3
                pp.add_dyn_mme(bk.dyn_moe_set.get(), 0u, -1, 0, 3);
                // Stage 1: w13[B] -> sob 1 (dyn_wait 1), runs immediately on MME after w13[A], parity-isolated fence 2
                pp.add_dyn_mme(bk.dyn_moe_set.get(), 1u, -1, 1, 2);
                if (use_moe_fp8_143_) {
                    if (bk.use_lpt_pipe) {
                        // Wave 1.5 R1-3: LPT-balanced A/B halves via indirect exp_meta[96,2] (0..191),
                        // 100% disjoint from sc_.moe_meta[256] (eb) and race-free across act_exp/exp_as!
                        pp.set_next_dyn_wait(0);
                        DirectTpcTensor t_swa[8] = {
                            t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, exec_m_cap_w13, e_half),
                            t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                            t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                            t2(sc_.moe_meta, DType::I32, 96, 2),
                            t3(sc_.moe_act_exp, DType::U8, F_loc, exec_m_cap_w2, e_loc_u),
                            t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        };
                        const uint32_t s_swa[4] = {f32_bits(kSwigluLimit), 0u, e_half, 0x400u | sw_hilo_bit};
                        pp.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swa, s_swa, {24u, 1, 1, 1, 1}, 0, 24, 0, 1, 2,
                                        0xa, {}, 0, {}, 3);
                        pp.set_next_dyn_wait(1);
                        DirectTpcTensor t_swb[8] = {
                            t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_stride, DType::BF16, 2u * F_loc, exec_m_cap_w13, e_loc_u - e_half),
                            t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                            t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                            t2(sc_.moe_meta, DType::I32, 96, 2),
                            t3(sc_.moe_act_exp, DType::U8, F_loc, exec_m_cap_w2, e_loc_u),
                            t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        };
                        const uint32_t s_swb[4] = {f32_bits(kSwigluLimit), e_half, e_loc_u - e_half, 0x400u | sw_hilo_bit};
                        pp.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swb, s_swb, {24u, 1, 1, 1, 1}, 0, 24, 1, 1, 3,
                                        0xa, {}, 0, {}, 2);
                    } else {
                        // Stage 2: swiglu_f8[A] -> sob 2 = 24, overlaps w13[B]!
                        pp.set_next_dyn_wait(0);
                        DirectTpcTensor t_swa[8] = {
                            use_tp_w13_tb() ? t3(sc_.moe_y_w13, DType::BF16, F_loc, 2u * exec_m_cap_w13, e_half)
                                            : t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, exec_m_cap_w13, e_half),
                            t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_half),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_half),
                            t2(sc_.moe_exp_sx, DType::F32, 256, e_half),
                            t3(sc_.moe_act_exp, DType::U8, F_loc, exec_m_cap_w2, e_half),
                            t3(sc_.moe_exp_as, DType::F32, 64, 256, e_half),
                            t1(sc_.moe_meta, DType::I32, 384),
                        };
                        const uint32_t s_swa[3] = {f32_bits(kSwigluLimit), 0u, par_shift | sw_hilo_bit};
                        pp.add_tpc_grid(k_.moe_mme_swiglu_f8, t_swa, s_swa, {p_step * e_half, 1, 1, 1, 1}, 0, 24, 0, 1, 2,
                                        0xa, {}, 0, {}, 3);
                        // Stage 3: swiglu_f8[B] -> sob 3 = 24, overlaps w2[A]!
                        pp.set_next_dyn_wait(1);
                        DirectTpcTensor t_swb[8] = {
                            use_tp_w13_tb() ? t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_stride, DType::BF16, F_loc, 2u * exec_m_cap_w13, e_loc_u - e_half)
                                            : t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_stride, DType::BF16, 2u * F_loc, exec_m_cap_w13, e_loc_u - e_half),
                            t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                            t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, e_loc_u - e_half),
                            t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_loc_u - e_half),
                            t2(sc_.moe_exp_sx + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_loc_u - e_half),
                            t3(sc_.moe_act_exp + uint64_t(e_half) * a_stride, DType::U8, F_loc, exec_m_cap_w2, e_loc_u - e_half),
                            t3(sc_.moe_exp_as + uint64_t(e_half) * 64ull * 256ull * 4ull, DType::F32, 64, 256, e_loc_u - e_half),
                            t1(sc_.moe_meta, DType::I32, 384),
                        };
                        const uint32_t s_swb[3] = {f32_bits(kSwigluLimit), e_half, par_shift | sw_hilo_bit};
                        pp.add_tpc_grid(k_.moe_mme_swiglu_f8, t_swb, s_swb, {p_step * (e_loc_u - e_half), 1, 1, 1, 1}, 0, 24, 1, 1, 3,
                                        0xa, {}, 0, {}, 2);
                    }
                    // Stage 4/5: w2[A] (fence 3) & w2[B] (fence 2)
                    pp.add_dyn_mme(bk.dyn_moe_set.get(), 2u, 2, 4, 3);
                    pp.add_dyn_mme(bk.dyn_moe_set.get(), 3u, 3, 4, 2);
                    // Stage 6: reduce_f8 (waits sob 4 >= c2_a + c2_b)
                    pp.set_next_dyn_wait(2);
                    DirectTpcTensor t_rd[7] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, exec_m_cap_w2, e_loc_u),
                        t2(w2_c_scale_addr_[0], DType::BF16, kDim, 40u * e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, uint32_t(TG_ver)),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(TG_ver)),
                        t2(y_moe_out, y_out_dt, kDim, uint32_t(TG_ver)),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t g_sh = (uint32_t(TG_ver) == 12u || (uint32_t(TG_ver) >= 48u && uint32_t(TG_ver) < 192u)) ? 1u : 0u;
                    const uint32_t s_rd[2] = {g_sh | rd_acc_bit | rd_hilo_bit | rd_f32_bit, uint32_t(-1)};
                    const uint32_t rd_rows = uint32_t(TG_ver) << g_sh;
                    if (exec_add_sh) {
                        pp.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {rd_rows, 1, 1, 1, 1}, 0, 24, 4, 1, 5,
                                        0xa, {}, 0, {}, 3);
                        DirectTpcTensor t_wr[4] = {
                            t2(sc_.s_out, DType::BF16, kDim, UTV),
                            t1(shared_w_->addr("l0.ffn_norm"), DType::F32, kDim),
                            t2(sc_.sh_act_scale, DType::F32, 64u, UTV),
                            t2(dp2_ver_sh_dst, y_out_dt, kDim, UTV),
                        };
                        const uint32_t s_wr[1] = {wr_add_flags};
                        pp.add_tpc_grid(k_.wob_rescale_bf16, t_wr, s_wr, {40u * UTV, 1, 1, 1, 1}, 0, 24,
                                        5, std::min<uint32_t>(24u, rd_rows), -1, 0xa, {}, 0, {}, 3);
                    } else {
                        pp.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {rd_rows, 1, 1, 1, 1}, 0, 24, 4, 1, -1,
                                        0xa, {}, 0, {}, 3);
                    }
                } else {
                    // Stage 2: swiglu[A] (waits sob 0 >= c13_a, signals sob 2 = 24), overlaps w13[B]!
                    pp.set_next_dyn_wait(0);
                    DirectTpcTensor t_swa[4] = {
                        t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, exec_m_cap, e_half),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_half),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_half),
                        t3(sc_.moe_act_exp, DType::U8, kInterDim, exec_m_cap, e_half),
                    };
                    pp.add_tpc_grid(k_.moe_mme_swiglu, t_swa, s_lim, {3u * e_half, 1, 1, 1, 1}, 0, 24, 0, 1, 2,
                                    0xa, {}, 0, {}, 3);
                    // Stage 3: swiglu[B] (waits sob 1 >= c13_b, signals sob 3 = 24), overlaps w2[A]!
                    pp.set_next_dyn_wait(1);
                    DirectTpcTensor t_swb[4] = {
                        t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_stride, DType::BF16, 2 * kInterDim, exec_m_cap, e_loc_u - e_half),
                        t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, e_loc_u - e_half),
                        t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_loc_u - e_half),
                        t3(sc_.moe_act_exp + uint64_t(e_half) * a_stride, DType::U8, kInterDim, exec_m_cap, e_loc_u - e_half),
                    };
                    pp.add_tpc_grid(k_.moe_mme_swiglu, t_swb, s_lim, {3u * (e_loc_u - e_half), 1, 1, 1, 1}, 0, 24, 1, 1, 3,
                                    0xa, {}, 0, {}, 2);
                    // Stage 4: w2[A] (waits sob 2 >= 24, signals sob 4, fence 3)
                    pp.add_dyn_mme(bk.dyn_moe_set.get(), 2u, 2, 4, 3);
                    // Stage 5: w2[B] (waits sob 3 >= 24, signals sob 4, fence 2)
                    pp.add_dyn_mme(bk.dyn_moe_set.get(), 3u, 3, 4, 2);
                    // Stage 6: reduce (waits sob 4 >= c2_a + c2_b, is_final)
                    pp.set_next_dyn_wait(2);
                    DirectTpcTensor t_rd[4] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, exec_m_cap, e_loc_u),
                        t2(sc_.idx_local, DType::I32, kTopK, uint32_t(TG_ver)),
                        t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(TG_ver)),
                        t2(y_moe_out, y_out_dt, kDim, uint32_t(TG_ver)),
                    };
                    const uint32_t g_sh = (uint32_t(TG_ver) == 12u || uint32_t(TG_ver) >= 48u) ? 1u : 0u;
                    const uint32_t s_rd[1] = {g_sh | rd_f32_bit};
                    const uint32_t rd_rows = uint32_t(TG_ver) << g_sh;
                    if (exec_add_sh) {
                        pp.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {rd_rows, 1, 1, 1, 1}, 0, 24, 4, 1, 5,
                                        0xa, {}, 0, {}, 3);
                        DirectTpcTensor t_wr[4] = {
                            t2(sc_.s_out, DType::BF16, kDim, UTV),
                            t1(shared_w_->addr("l0.ffn_norm"), DType::F32, kDim),
                            t2(sc_.sh_act_scale, DType::F32, 64u, UTV),
                            t2(dp2_ver_sh_dst, y_out_dt, kDim, UTV),
                        };
                        const uint32_t s_wr[1] = {wr_add_flags};
                        pp.add_tpc_grid(k_.wob_rescale_bf16, t_wr, s_wr, {40u * UTV, 1, 1, 1, 1}, 0, 24,
                                        5, std::min<uint32_t>(24u, rd_rows), -1, 0xa, {}, 0, {}, 3);
                    } else {
                        pp.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {rd_rows, 1, 1, 1, 1}, 0, 24, 4, 1, -1,
                                        0xa, {}, 0, {}, 3);
                    }
                }
                if (rt_.device_tick_enabled()) pp.set_prof_tag(wht64 ? "dp_dyn_moe_pipe_wht64" : "dp_dyn_moe_pipe");
                pp.prepare();
            }
            if (bk.use_dyn_moe && use_async_gather && TG_ver > int(dyn_m_cap)) {
                const MmeTemplate& tm13_o = use_moe_fp8_143_
                                          ? ((exec_m_cap_w13 <= 32u) ? mme_moe13_f8_t32_
                                          : ((exec_m_cap_w13 <= 64u) ? mme_moe13_f8_t64_
                                          : ((exec_m_cap_w13 <= 128u) ? mme_moe13_f8_t128_ : mme_moe13_f8_t256_)))
                                          : ((dyn_m_cap <= 32u) ? mme_moe13_fp8_t32_
                                          : ((dyn_m_cap <= 64u) ? mme_moe13_fp8_t64_
                                          : ((dyn_m_cap <= 128u) ? mme_moe13_fp8_t128_ : mme_moe13_fp8_t256_)));
                const MmeTemplate& tm2_o  = use_moe_fp8_143_
                                          ? ((exec_m_cap_w2 <= 32u) ? mme_moe2_f8_t32_
                                          : ((exec_m_cap_w2 <= 64u) ? mme_moe2_f8_t64_
                                          : ((exec_m_cap_w2 <= 128u) ? mme_moe2_f8_t128_
                                          : ((exec_m_cap_w2 <= 256u) ? mme_moe2_f8_t256_ : mme_moe2_f8_t512_))))
                                          : ((dyn_m_cap <= 32u) ? mme_moe2_fp8_t32_
                                          : ((dyn_m_cap <= 64u) ? mme_moe2_fp8_t64_
                                          : ((dyn_m_cap <= 128u) ? mme_moe2_fp8_t128_ : mme_moe2_fp8_t256_)));
                if (is_primary) {
                    const uint32_t max_per_tpc = std::max<uint32_t>(4u, (uint32_t(TG_ver) + 23u) / 24u);
                    uint64_t s_cnt = 0, s_hits = 0;
                    uint32_t cnt_stride = 64u;
                    sram_route_addrs(rt_.sram_base(), /*high_sram=*/false, s_cnt, s_hits, cnt_stride, e_loc_u);

                    bk.moe_gather_ovf = std::make_unique<DirectPlan>(rt_);
                    const uint32_t w13_hm_ovf = bk.use_w13_hilo ? 2u : 1u;
                    const uint32_t s_gs[2] = {dyn_m_cap | ((dyn_m_cap >> 4) << 24),
                                              uint32_t(kTopK) | (bk.use_w13_hilo ? (1u << 10) : 0u)};
                    const int st_gs[2] = {0, -1};
                    if (use_moe_fp8_143_) {
                        DirectTpcTensor t_gs[10] = {
                            t2(sc_.x_glob_fp8, DType::U8, kDim, w13_hm_ovf * uint32_t(TG_ver)),
                            t1(sc_.top_w, DType::F32, uint32_t(kTopK) * uint32_t(TG_ver)),
                            t2(sc_.moe_x_scale, DType::F32, 64u, uint32_t(TG_ver)),
                            t2(s_cnt, DType::I32, cnt_stride, 24u),
                            t3(s_hits, DType::I32, max_per_tpc, e_loc_u, 24u),
                            t3(sc_.moe_x_exp, DType::U8, kDim, w13_hm_ovf * dyn_m_cap, e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                            t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                            t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kTopK), uint32_t(TG_ver)),
                        };
                        bk.moe_gather_ovf->add_tpc_grid(k_.moe_gather_sram_f8, t_gs, s_gs,
                                                        {e_loc_u, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa, {}, 0u, st_gs);
                    } else {
                        DirectTpcTensor t_gs[8] = {
                            t2(sc_.x_glob_fp8, DType::U8, kDim, uint32_t(TG_ver)),
                            t1(sc_.top_w, DType::F32, uint32_t(kTopK) * uint32_t(TG_ver)),
                            t2(s_cnt, DType::I32, cnt_stride, 24u),
                            t3(s_hits, DType::I32, max_per_tpc, e_loc_u, 24u),
                            t3(sc_.moe_x_exp, DType::U8, kDim, dyn_m_cap, e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                            t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kTopK), uint32_t(TG_ver)),
                        };
                        bk.moe_gather_ovf->add_tpc_grid(k_.moe_gather_sram, t_gs, s_gs,
                                                        {e_loc_u, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa, {}, 0u, st_gs);
                    }
                    if (rt_.device_tick_enabled()) bk.moe_gather_ovf->set_prof_tag("dp_ovf_gather");
                    bk.moe_gather_ovf->prepare();
                }

                if (!cfg_.dyn_ovf_batch) {
                    out_hbm_ovf_exp = std::make_unique<DirectPlan>(rt_);
                    {
                        auto& ho = *out_hbm_ovf_exp;
                        ho.add_mme(tm13_o, sc_.moe_x_exp, fp8_w13_addr_[0], sc_.moe_y_w13,
                                   0, -1, 0, 0, {0, 1, -1, -1});
                        if (use_moe_fp8_143_) {
                            DirectTpcTensor t_sw[8] = {
                                use_tp_w13_tb() ? t3(sc_.moe_y_w13, DType::BF16, F_loc, 2u * exec_m_cap_w13, 1u)
                                                : t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, exec_m_cap_w13, 1u),
                                t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                                t2(sc_.moe_exp_cnt, DType::I32, 64, 1u),
                                t2(sc_.moe_exp_tw, DType::F32, 256, 1u),
                                t2(sc_.moe_exp_sx, DType::F32, 256, 1u),
                                t3(sc_.moe_act_exp, DType::U8, F_loc, exec_m_cap_w2, 1u),
                                t3(sc_.moe_exp_as, DType::F32, 64, 256, 1u),
                                t1(sc_.moe_meta, DType::I32, 384),
                            };
                            const uint32_t s_sw[3] = {f32_bits(kSwigluLimit), 0u,
                                                      2u | sw_hilo_bit | dsv41_tp_w13_fixed_m_plane_flag(use_tp_w13_tb(), /*fixed_m_template=*/true)};
                            const int tsw_tags[8] = {-1, -1, 2, 3, 4, 5, 6, -1};
                            const int st_sw[3] = {-1, 0, -1};
                            ho.add_tpc_grid(k_.moe_mme_swiglu_f8, t_sw, s_sw, {4u, 1, 1, 1, 1},
                                            0, 4, 0, tm13_o.signal_count, 1, 0xa, tsw_tags, 0, st_sw);
                            ho.add_mme(tm2_o, sc_.moe_act_exp, fp8_w2_addr_[0], sc_.moe_y_w2,
                                       0, 1, 4u, -1, {5, 7, 8, -1});
                        } else {
                            DirectTpcTensor t_sw[4] = {
                                t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, dyn_m_cap, 1u),
                                t2(sc_.moe_exp_cnt, DType::I32, 64, 1u),
                                t2(sc_.moe_exp_tw, DType::F32, 256, 1u),
                                t3(sc_.moe_act_exp, DType::U8, kInterDim, dyn_m_cap, 1u),
                            };
                            const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
                            const int tsw_tags[4] = {-1, 2, 3, 4};
                            ho.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u, 1, 1, 1, 1},
                                            0, 3, 0, tm13_o.signal_count, 1, 0xa, tsw_tags);
                            ho.add_mme(tm2_o, sc_.moe_act_exp, fp8_w2_addr_[0], sc_.moe_y_w2,
                                       0, 1, 3u, -1, {4, 5, 6, -1});
                        }
                        if (rt_.device_tick_enabled()) ho.set_prof_tag(wht64 ? "dp_ovf_exp_wht64" : "dp_ovf_exp");
                        ho.prepare();
                    }
                }

                {
                    if (use_moe_fp8_143_) {
                        const uint32_t g_sh = (uint32_t(TG_ver) >= 48u && uint32_t(TG_ver) < 192u) ? 1u : 0u;
                        const bool ovf_f32_stage = dp2_packed_ag && !exec_f32;
                        const bool ovf_stage_j = ovf_f32_stage && (kTopK == 6);
                        const uint64_t ovf_dst = ovf_stage_j ? sc_.y_moe_ag
                                                             : (ovf_f32_stage ? sc_.y_moe_sum : y_moe_out);
                        const uint32_t ovf_dst_rows = ovf_stage_j ? (uint32_t(kTopK) * uint32_t(TG_ver))
                                                                  : uint32_t(TG_ver);
                        const DType ovf_dt = (ovf_f32_stage || exec_f32) ? DType::F32 : DType::BF16;
                        const uint32_t ovf_f32_bit = (ovf_f32_stage || exec_f32) ? 0x400u : 0u;
                        const uint32_t ovf_stage_bit = ovf_stage_j ? 0x1000u : 0u;
                        DirectTpcTensor t_rd[7] = {
                            t3(sc_.moe_y_w2, DType::BF16, kDim, exec_m_cap_w2, e_loc_u),
                            t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                            t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                            t2(sc_.idx_local, DType::I32, uint32_t(kTopK), uint32_t(TG_ver)),
                            t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kTopK), uint32_t(TG_ver)),
                            t2(ovf_dst, ovf_dt, kDim, ovf_dst_rows),
                            t1(sc_.moe_meta, DType::I32, 384u),
                        };
                        const int srd_tags[2] = {-1, 0};
                        if (!cfg_.dyn_ovf_batch) {
                            out_hbm_ovf_red = std::make_unique<DirectPlan>(rt_);
                            const uint32_t s_rd[2] = {g_sh | 0x100u | rd_hilo_bit | ovf_f32_bit | ovf_stage_bit, 0u};
                            out_hbm_ovf_red->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {uint32_t(TG_ver) << g_sh, 1, 1, 1, 1},
                                                          0, 24, -1, 0, -1, 0xa, {}, 0, srd_tags);
                            if (rt_.device_tick_enabled()) out_hbm_ovf_red->set_prof_tag(wht64 ? "dp_ovf_red_wht64" : "dp_ovf_red");
                            out_hbm_ovf_red->prepare();
                        }
                        if (ovf_f32_stage) {
                            out_hbm_ovf_red_init = std::make_unique<DirectPlan>(rt_);
                            const uint32_t s_rd0[2] = {g_sh | rd_hilo_bit | 0x400u | ovf_stage_bit, 0u};
                            out_hbm_ovf_red_init->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd0, {uint32_t(TG_ver) << g_sh, 1, 1, 1, 1},
                                                               0, 24, -1, 0, -1, 0xa, {}, 0, srd_tags);
                            out_hbm_ovf_red_init->prepare();

                            if (is_primary) {
                                bk.hbm_ovf_fin = std::make_unique<DirectPlan>(rt_);
                                DirectTpcTensor t_fin[4] = {
                                    t2(ovf_dst, DType::F32, kDim, ovf_dst_rows),
                                    t1(shared_w_->addr("l0.ffn_norm"), DType::F32, kDim),
                                    t2(sc_.sh_act_scale, DType::F32, 64u, UTV),
                                    t2(y_moe_out, DType::BF16, kDim, uint32_t(TG_ver)),
                                };
                                const uint32_t s_fin[1] = {ovf_stage_j ? 32u : 16u};
                                bk.hbm_ovf_fin->add_tpc_grid(k_.wob_rescale_bf16, t_fin, s_fin,
                                                             {40u * uint32_t(TG_ver), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                                bk.hbm_ovf_fin->prepare();
                            }
                        }
                    } else if (!cfg_.dyn_ovf_batch) {
                        out_hbm_ovf_red = std::make_unique<DirectPlan>(rt_);
                        DirectTpcTensor t_rd[4] = {
                            t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap, e_loc_u),
                            t2(sc_.idx_local, DType::I32, uint32_t(kTopK), uint32_t(TG_ver)),
                            t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kTopK), uint32_t(TG_ver)),
                            t2(y_moe_out, y_out_dt, kDim, uint32_t(TG_ver)),
                        };
                        const uint32_t s_rd[3] = {0u, e_loc_u, 1u | (exec_f32 ? 2u : 0u)};
                        out_hbm_ovf_red->add_tpc_grid(k_.moe_mme_reduce_slice, t_rd, s_rd,
                                                      {uint32_t(TG_ver), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                        if (rt_.device_tick_enabled()) out_hbm_ovf_red->set_prof_tag(wht64 ? "dp_ovf_red_wht64" : "dp_ovf_red");
                        out_hbm_ovf_red->prepare();
                    }
                }

                if (cfg_.dyn_ovf_batch) {
                    out_ovf_exec = std::make_unique<DirectPlan>(rt_);
                    auto& po = *out_ovf_exec;
                    po.add_dyn_mme(bk.dyn_moe_set.get(), 0u, -1, 0);
                    po.set_next_dyn_wait(0);
                    if (use_moe_fp8_143_) {
                        DirectTpcTensor t_sw[8] = {
                            use_tp_w13_tb() ? t3(sc_.moe_y_w13, DType::BF16, F_loc, 2u * exec_m_cap_w13, e_loc_u)
                                            : t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, exec_m_cap_w13, e_loc_u),
                            t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                            t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                            t3(sc_.moe_act_exp, DType::U8, F_loc, exec_m_cap_w2, e_loc_u),
                            t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                            t1(sc_.moe_meta, DType::I32, 384),
                        };
                        const uint32_t s_sw[3] = {f32_bits(kSwigluLimit), 0u,
                                                  par_shift | sw_hilo_bit | dsv41_tp_w13_fixed_m_plane_flag(use_tp_w13_tb(), /*fixed_m_template=*/false)};
                        po.add_tpc_grid(k_.moe_mme_swiglu_f8, t_sw, s_sw, {p_step * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
                        po.add_dyn_mme(bk.dyn_moe_set.get(), 1u, 1, 2);
                        po.set_next_dyn_wait(1);
                        const uint32_t g_sh = (uint32_t(TG_ver) >= 48u && uint32_t(TG_ver) < 192u) ? 1u : 0u;
                        const bool ovf_f32_stage = dp2_packed_ag && !exec_f32;
                        const bool ovf_stage_j = ovf_f32_stage && (kTopK == 6);
                        const uint64_t ovf_dst = ovf_stage_j ? sc_.y_moe_ag
                                                             : (ovf_f32_stage ? sc_.y_moe_sum : y_moe_out);
                        const uint32_t ovf_dst_rows = ovf_stage_j ? (uint32_t(kTopK) * uint32_t(TG_ver))
                                                                  : uint32_t(TG_ver);
                        const DType ovf_dt = (ovf_f32_stage || exec_f32) ? DType::F32 : DType::BF16;
                        const uint32_t ovf_f32_bit = (ovf_f32_stage || exec_f32) ? 0x400u : 0u;
                        const uint32_t ovf_stage_bit = ovf_stage_j ? 0x1000u : 0u;
                        DirectTpcTensor t_rd[7] = {
                            t3(sc_.moe_y_w2, DType::BF16, kDim, exec_m_cap_w2, e_loc_u),
                            t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                            t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                            t2(sc_.idx_local, DType::I32, uint32_t(kTopK), uint32_t(TG_ver)),
                            t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kTopK), uint32_t(TG_ver)),
                            t2(ovf_dst, ovf_dt, kDim, ovf_dst_rows),
                            t1(sc_.moe_meta, DType::I32, 384u),
                        };
                        const uint32_t s_rd[2] = {g_sh | 0x100u | rd_hilo_bit | ovf_f32_bit | ovf_stage_bit, uint32_t(-1)};
                        po.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {uint32_t(TG_ver) << g_sh, 1, 1, 1, 1},
                                        0, 24, 2, 1, -1);
                    } else {
                        DirectTpcTensor t_sw[4] = {
                            t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, dyn_m_cap, e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                            t3(sc_.moe_act_exp, DType::U8, kInterDim, dyn_m_cap, e_loc_u),
                        };
                        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
                        po.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
                        po.add_dyn_mme(bk.dyn_moe_set.get(), 1u, 1, 2);
                        po.set_next_dyn_wait(1);
                        DirectTpcTensor t_rd[4] = {
                            t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap, e_loc_u),
                            t2(sc_.idx_local, DType::I32, uint32_t(kTopK), uint32_t(TG_ver)),
                            t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kTopK), uint32_t(TG_ver)),
                            t2(y_moe_out, y_out_dt, kDim, uint32_t(TG_ver)),
                        };
                        const uint32_t s_rd[3] = {0u, e_loc_u, 1u | (exec_f32 ? 2u : 0u)};
                        po.add_tpc_grid(k_.moe_mme_reduce_slice, t_rd, s_rd, {uint32_t(TG_ver), 1, 1, 1, 1}, 0, 24, 2, 1, -1);
                    }
                    if (rt_.device_tick_enabled()) po.set_prof_tag(wht64 ? "dp_dyn_moe_ovf_wht64" : "dp_dyn_moe_ovf");
                    po.prepare();
                }
            }
            if (bk.use_sram_moe && hbm_fp8_layers_ > 0) {
                const uint32_t hbm_m_cap_w13 = exec_w13_hilo ? (2u * hbm_m_cap) : hbm_m_cap;
                const uint32_t hbm_m_cap_w2  = v_w2_hilo ? (2u * hbm_m_cap) : hbm_m_cap;
                const MmeTemplate& tm13 = use_moe_fp8_143_
                                              ? ((hbm_m_cap_w13 <= 8u)   ? mme_moe13_f8_t8_
                                              : ((hbm_m_cap_w13 <= 16u)  ? mme_moe13_f8_t16_
                                              : ((hbm_m_cap_w13 <= 32u)  ? mme_moe13_f8_t32_
                                              : ((hbm_m_cap_w13 <= 64u)  ? mme_moe13_f8_t64_
                                              : ((hbm_m_cap_w13 <= 128u) ? mme_moe13_f8_t128_ : mme_moe13_f8_t256_)))))
                                              : ((hbm_m_cap <= 8u)   ? mme_moe13_fp8_t8_
                                              : ((hbm_m_cap <= 16u)  ? mme_moe13_fp8_t16_
                                              : ((hbm_m_cap <= 32u)  ? mme_moe13_fp8_t32_
                                              : ((hbm_m_cap <= 64u)  ? mme_moe13_fp8_t64_
                                              : ((hbm_m_cap <= 128u) ? mme_moe13_fp8_t128_ : mme_moe13_fp8_t256_)))));
                const MmeTemplate& tm2  = use_moe_fp8_143_
                                              ? ((hbm_m_cap_w2 <= 8u)   ? mme_moe2_f8_t8_
                                              : ((hbm_m_cap_w2 <= 16u)  ? mme_moe2_f8_t16_
                                              : ((hbm_m_cap_w2 <= 32u)  ? mme_moe2_f8_t32_
                                              : ((hbm_m_cap_w2 <= 64u)  ? mme_moe2_f8_t64_
                                              : ((hbm_m_cap_w2 <= 128u) ? mme_moe2_f8_t128_ : mme_moe2_f8_t256_)))))
                                              : ((hbm_m_cap <= 8u)   ? mme_moe2_fp8_t8_
                                              : ((hbm_m_cap <= 16u)  ? mme_moe2_fp8_t16_
                                              : ((hbm_m_cap <= 32u)  ? mme_moe2_fp8_t32_
                                              : ((hbm_m_cap <= 64u)  ? mme_moe2_fp8_t64_
                                              : ((hbm_m_cap <= 128u) ? mme_moe2_fp8_t128_ : mme_moe2_fp8_t256_)))));
                if (is_primary && bk.use_hbm_w13_hilo && (TG_ver > int(hbm_m_cap))) {
                    uint64_t s_cnt = 0, s_hits = 0;
                    uint32_t cnt_stride = 64u;
                    sram_route_addrs(rt_.sram_base(), /*high_sram=*/true, s_cnt, s_hits, cnt_stride, e_loc_u);
                    const uint32_t max_per_tpc = std::max<uint32_t>(4u, (uint32_t(TG_ver) + 23u) / 24u);
                    bk.hbm_moe_gather_ovf_hilo = std::make_unique<DirectPlan>(rt_);
                    DirectTpcTensor t_gs[10] = {
                        t2(sc_.x_glob_fp8, DType::U8, kDim, 2u * uint32_t(TG_ver)),
                        t1(sc_.top_w, DType::F32, uint32_t(kTopK) * uint32_t(TG_ver)),
                        t2(sc_.moe_x_scale, DType::F32, 64u, uint32_t(TG_ver)),
                        t2(s_cnt, DType::I32, cnt_stride, 24u),
                        t3(s_hits, DType::I32, max_per_tpc, e_loc_u, 24u),
                        t3(sc_.moe_x_exp, DType::U8, kDim, 2u * hbm_m_cap, e_loc_u),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                        t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                        t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kTopK), uint32_t(TG_ver)),
                    };
                    const uint32_t s_gs[2] = {hbm_m_cap | ((hbm_m_cap >> 4) << 24),
                                              uint32_t(kTopK) | (1u << 10)};
                    const int st_gs[2] = {0, -1};
                    bk.hbm_moe_gather_ovf_hilo->add_tpc_grid(k_.moe_gather_sram_f8, t_gs, s_gs,
                                                             {e_loc_u, 1, 1, 1, 1}, 0, 24, -1, 0, -1,
                                                             0xa, {}, 0u, st_gs);
                    bk.hbm_moe_gather_ovf_hilo->prepare();
                }
                if (!(cfg_.dyn_ovf_batch && use_moe_fp8_143_)) {
                    out_hbm_ovf_exp = std::make_unique<DirectPlan>(rt_);
                    auto& ho = *out_hbm_ovf_exp;
                    ho.add_mme(tm13, sc_.moe_x_exp, fp8_w13_addr_[0], sc_.moe_y_w13, 0, -1, 0, 0, {0, 1, -1, -1});
                    if (use_moe_fp8_143_) {
                        DirectTpcTensor t_sw[8] = {
                            t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, hbm_m_cap_w13, 1u),
                            t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, 1u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, 1u),
                            t2(sc_.moe_exp_sx, DType::F32, 256, 1u),
                            t3(sc_.moe_act_exp, DType::U8, F_loc, hbm_m_cap_w2, 1u),
                            t3(sc_.moe_exp_as, DType::F32, 64, 256, 1u),
                            t1(sc_.moe_meta, DType::I32, 384),
                        };
                        const uint32_t s_sw[3] = {f32_bits(kSwigluLimit), 0u, 2u | sw_hilo_bit};
                        const int tsw_tags[8] = {-1, -1, 2, 3, 4, 5, 6, -1};
                        const int st_sw[3] = {-1, 0, -1};
                        ho.add_tpc_grid(k_.moe_mme_swiglu_f8, t_sw, s_sw, {4u, 1, 1, 1, 1},
                                        0, 4, 0, tm13.signal_count, 1, 0xa, tsw_tags, 0, st_sw);
                        ho.add_mme(tm2, sc_.moe_act_exp, fp8_w2_addr_[0], sc_.moe_y_w2, 0, 1, 4u, -1, {5, 7, 8, -1});
                    } else {
                        DirectTpcTensor t_sw[4] = {
                            t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, hbm_m_cap, 1u),
                            t2(sc_.moe_exp_cnt, DType::I32, 64, 1u),
                            t2(sc_.moe_exp_tw, DType::F32, 256, 1u),
                            t3(sc_.moe_act_exp, DType::U8, kInterDim, hbm_m_cap, 1u),
                        };
                        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
                        const int tsw_tags[4] = {-1, 2, 3, 4};
                        ho.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u, 1, 1, 1, 1},
                                        0, 3, 0, tm13.signal_count, 1, 0xa, tsw_tags);
                        ho.add_mme(tm2, sc_.moe_act_exp, fp8_w2_addr_[0], sc_.moe_y_w2, 0, 1, 3u, -1, {4, 5, 6, -1});
                    }
                    if (rt_.device_tick_enabled()) ho.set_prof_tag(wht64 ? "dp_ovf_exp_wht64" : "dp_ovf_exp");
                    ho.prepare();
                    if (use_moe_fp8_143_ && (!is_primary || !bk.sram_ovf_red || v_w2_hilo != bk.use_sram_w2_hilo || hbm_m_cap != sram_m_cap)) {
                        out_hbm_ovf_red = std::make_unique<DirectPlan>(rt_);
                        const bool sram_ovf_stage = (bk.hbm_ovf_red_init != nullptr && bk.hbm_ovf_fin != nullptr);
                        const uint32_t g_sh = (uint32_t(TG_ver) >= 48u) ? 1u : 0u;
                        const uint64_t ovf_dst = sram_ovf_stage ? sc_.y_moe_grp : y_moe_out;
                        const uint32_t ovf_dst_rows = sram_ovf_stage ? (uint32_t(kTopK) * uint32_t(TG_ver)) : uint32_t(TG_ver);
                        const DType y_out_dt_s = (sram_ovf_stage || use_hcl_fp32_) ? DType::F32 : DType::BF16;
                        const uint32_t rd_f32_bit_s = (sram_ovf_stage || use_hcl_fp32_) ? 0x400u : 0u;
                        const uint32_t rd_stage_bit_s = sram_ovf_stage ? 0x1000u : 0u;
                        DirectTpcTensor t_rd[7] = {
                            t3(sc_.moe_y_w2, DType::BF16, kDim, hbm_m_cap_w2, e_loc_u),
                            t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                            t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                            t2(sc_.idx_local, DType::I32, kTopK, uint32_t(TG_ver)),
                            t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(TG_ver)),
                            t2(ovf_dst, y_out_dt_s, kDim, ovf_dst_rows),
                            t1(sc_.moe_meta, DType::I32, 384u),
                        };
                        const uint32_t s_rd[2] = {g_sh | 0x100u | rd_hilo_bit | rd_f32_bit_s | rd_stage_bit_s, 0u};
                        const int srd_tags[2] = {-1, 0};
                        out_hbm_ovf_red->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {uint32_t(TG_ver) << g_sh, 1, 1, 1, 1},
                                                      0, 24, -1, 0, -1, 0xa, {}, 0, srd_tags);
                        if (rt_.device_tick_enabled()) out_hbm_ovf_red->set_prof_tag(wht64 ? "dp_ovf_red_wht64" : "dp_ovf_red");
                        out_hbm_ovf_red->prepare();
                    }
                }
                if (cfg_.dyn_ovf_batch && use_moe_fp8_143_) {
                    out_ovf_exec = std::make_unique<DirectPlan>(rt_);
                    auto& po = *out_ovf_exec;
                    po.add_dyn_mme(bk.dyn_moe_set.get(), 0u, -1, 0);
                    po.set_next_dyn_wait(0);
                    DirectTpcTensor t_sw[8] = {
                        use_tp_w13_tb() ? t3(sc_.moe_y_w13, DType::BF16, F_loc, 2u * hbm_m_cap_w13, e_loc_u)
                                        : t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, hbm_m_cap_w13, e_loc_u),
                        t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                        t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                        t3(sc_.moe_act_exp, DType::U8, F_loc, hbm_m_cap_w2, e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64, 256, e_loc_u),
                        t1(sc_.moe_meta, DType::I32, 384),
                    };
                    const uint32_t s_sw[3] = {f32_bits(kSwigluLimit), 0u,
                                              par_shift | sw_hilo_bit | dsv41_tp_w13_fixed_m_plane_flag(use_tp_w13_tb(), /*fixed_m_template=*/false)};
                    po.add_tpc_grid(k_.moe_mme_swiglu_f8, t_sw, s_sw, {p_step * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
                    po.add_dyn_mme(bk.dyn_moe_set.get(), 1u, 1, 2);
                    po.set_next_dyn_wait(1);
                    const bool sram_ovf_stage = (bk.hbm_ovf_red_init != nullptr && bk.hbm_ovf_fin != nullptr);
                    const uint32_t g_sh = (uint32_t(TG_ver) >= 48u) ? 1u : 0u;
                    const uint64_t ovf_dst = sram_ovf_stage ? sc_.y_moe_grp : y_moe_out;
                    const uint32_t ovf_dst_rows = sram_ovf_stage ? (uint32_t(kTopK) * uint32_t(TG_ver)) : uint32_t(TG_ver);
                    const DType ovf_dt = (sram_ovf_stage || use_hcl_fp32_) ? DType::F32 : DType::BF16;
                    const uint32_t ovf_f32_bit = (sram_ovf_stage || use_hcl_fp32_) ? 0x400u : 0u;
                    const uint32_t ovf_stage_bit = sram_ovf_stage ? 0x1000u : 0u;
                    DirectTpcTensor t_rd[7] = {
                        t3(sc_.moe_y_w2, DType::BF16, kDim, hbm_m_cap_w2, e_loc_u),
                        t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                        t2(sc_.idx_local, DType::I32, uint32_t(kTopK), uint32_t(TG_ver)),
                        t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kTopK), uint32_t(TG_ver)),
                        t2(ovf_dst, ovf_dt, kDim, ovf_dst_rows),
                        t1(sc_.moe_meta, DType::I32, 384u),
                    };
                    const uint32_t s_rd[2] = {g_sh | 0x100u | rd_hilo_bit | ovf_f32_bit | ovf_stage_bit, uint32_t(-1)};
                    po.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {uint32_t(TG_ver) << g_sh, 1, 1, 1, 1},
                                    0, 24, 2, 1, -1);
                    if (rt_.device_tick_enabled()) po.set_prof_tag(wht64 ? "dp_dyn_moe_ovf_wht64" : "dp_dyn_moe_ovf");
                    po.prepare();
                }
            }
        };
        build_dyn_exec_variant(hbm_all_wht64, /*is_primary=*/true,
                               bk.dyn_moe_exec, bk.dyn_moe_exec_pipe, bk.dyn_moe_ovf_exec,
                               bk.hbm_ovf_exp, bk.hbm_ovf_red, bk.hbm_ovf_red_init);
        if (hbm_mixed_wht64) {
            build_dyn_exec_variant(/*wht64=*/true, /*is_primary=*/false,
                                   bk.dyn_moe_exec_wht64, bk.dyn_moe_exec_pipe_wht64, bk.dyn_moe_ovf_exec_wht64,
                                   bk.hbm_ovf_exp_wht64, bk.hbm_ovf_red_wht64, bk.hbm_ovf_red_init_wht64);
        }
    }
    cp_lap("dyn_exec+ovf");
    // Phase 4A W1 CL-5: build DP ctx buckets lazily on first verify (avoids 7-8 MiB/bucket unused cb=0 in R4/long-ctx).
    const uint32_t V_loc = uint32_t(tp4_vocab());
    const uint32_t v_off = uint32_t(tp4_vocab_off());
    bk.verify_head = std::make_unique<DirectPlan>(rt_);
    bk.verify_head_has_sparse = false;
    {
        if (T_ver == 128) {
            emit_lmhead_plan(*bk.verify_head, 128, mme_lmhead_tp4_t80_, &mme_lmhead_tp4_f8_t80_,
                             &mme_lmhead_tp4_t48_, &mme_lmhead_tp4_f8_t48_, /*t_split=*/80);
            bk.verify_head_has_sparse = use_two_stage_lmhead_ && (fp8_head_addr_ != 0) &&
                                        (mme_lmhead_tp4_f8_t80_.signal_count > 0) &&
                                        (mme_lmhead_tp4_f8_t48_.signal_count > 0);
        } else {
            const MmeTemplate& tmpl = use_tp4_dense_
                ? pick_verify_b_mme_checked(B_local, mme_lmhead_tp4_t6_, mme_lmhead_tp4_t12_, mme_lmhead_tp4_t24_, mme_lmhead_tp4_t48_, mme_lmhead_tp4_t96_)
                : pick_verify_b_mme_checked(B_local, mme_lmhead_t6_,     mme_lmhead_t12_,     mme_lmhead_t24_,     mme_lmhead_t48_,     mme_lmhead_t96_);
            const MmeTemplate* f8_tmpl = use_tp4_dense_
                ? &pick_verify_b_mme_checked(B_local, mme_lmhead_tp4_f8_t6_, mme_lmhead_tp4_f8_t12_, mme_lmhead_tp4_f8_t24_, mme_lmhead_tp4_f8_t48_, mme_lmhead_tp4_f8_t96_)
                : ((B_local == 1) ? &mme_lmhead_f8_t8_     : ((B_local == 2) ? &mme_lmhead_f8_t12_     : ((B_local == 4) ? &mme_lmhead_f8_t24_     : nullptr)));
            emit_lmhead_plan(*bk.verify_head, T_ver, tmpl, f8_tmpl);
            bk.verify_head_has_sparse = use_two_stage_lmhead_ && (fp8_head_addr_ != 0) &&
                                        (f8_tmpl != nullptr) && (f8_tmpl->signal_count > 0);
        }
        if (rt_.device_tick_enabled()) bk.verify_head->set_prof_tag("dp_lmhead");
        bk.verify_head->prepare();
    }
    if (use_tp4_dense_) {
        bk.verify_argmax_reduce = std::make_unique<DirectPlan>(rt_);
        DirectTpcTensor t_rd[7] = {
            t2(sc_.h_norm, DType::BF16, kDim, UTV),
            t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
            t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, UB),
            t3(sc_.tp4_ag_recv, DType::F32, 64, UTV, 4u),
            t3(sc_.argmax_idx, DType::I32, 64, 24, UTV),
            t1(sc_.markov_prev, DType::I32, 64u),
            t1(sc_.dfly_out_toks, DType::I32, UTV),
        };
        const uint32_t s_rd[2] = {uint32_t(-1), 4u};
        bk.verify_argmax_reduce->add_tpc_grid(k_.dfly_cand_lmhead, t_rd, s_rd, {UTV, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        if (rt_.device_tick_enabled()) bk.verify_argmax_reduce->set_prof_tag("dp_argmax_rd");
        bk.verify_argmax_reduce->prepare();
    }
    cp_lap("ver_head+argm");
    if (B_local != 64 && B_local > cfg_.max_slots) {
        bk.built = true;
        return;
    }

    // 2. Commit plan
    bk.commit_plan = std::make_unique<DirectPlan>(rt_);
    emit_commit_plan(*bk.commit_plan, B_local, /*single_slot_c1=*/false, k_ver_plan);
    bk.commit_plan->prepare();

    // Wave 2.1: Single-batch FB128 (B=64, K=2, max_steps=1, T_drf=320) TP4-Dense MTP draft plans:
    //   Replaces 4x serial B=16 microbatches (28 HCLs, 4x MTP/LM-head weight reads, 320 LM-head rows)
    //   with 1 single B=64 batch (7 HCLs, 1x weight reads, strided 64-row LM-head, active-only DirectDynMmeSet!).
    if (B_local == 64) {
        if (!dfly2_enabled_ && dspark_enabled_) {
            build_tp4_big_draft_plans(64, 1, bk.draft_embed, bk.draft_layers, bk.draft_post_attn,
                                      bk.draft_moe_gather, bk.dyn_moe_set, bk.draft_dyn_moe_exec,
                                      bk.draft_dyn_moe_exec_pipe, bk.draft_post_moe, bk.draft_head_base,
                                      bk.draft_markov, bk.draft_markov_reduce, bk.draft_use_dyn_moe,
                                      bk.draft_sh13_credits, &bk.draft_moe_gather_ovf,
                                      &bk.draft_moe_ovf_exp, &bk.draft_moe_ovf_red);
        }
        if (rt_.code_pool_used_bytes() > CodePoolHysteresis::kHardLimitB) {
            const uint64_t over_b = rt_.code_pool_used_bytes();
            cp_hyst_.fb128_degraded_to_f2 = true;
            dspark_dp_[bi] = DsparkDpBucket{};
            if (cfg_.rank == 0) {
                std::printf("[dsv41][CL-5] FB128 base degraded to F2 (reason=post_build_hard_limit_85MiB): "
                            "peak=%.2f MiB -> after_reclaim=%.2f MiB (limit=85.00 MiB)\n",
                            double(over_b) / double(1ull << 20),
                            double(rt_.code_pool_used_bytes()) / double(1ull << 20));
            }
            prepare_dspark_dp(16, allow_c1_t12);
            return;
        }
        bk.built = true;
        cp_lap(bk.draft_embed ? "commit+draft_fb128" : "commit+skip_draft_fb128");
        return;
    }

    // 3. Draft plans (DFly2-B6 OR DSpark MTP 0..2)
    if (dfly2_enabled_) {
        prepare_dfly2_dp(B_local);
        bk.built = true;
        return;
    }

    // DSpark Draft plans (3 MTP layers + base LM head + 5 Markov steps)
    bk.draft_embed = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_em[4] = {
            t1(sc_.tok_ids, DType::I32, UTD),
            t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
            t3(sc_.h, DType::BF16, kDim, 4, UTD),
            t2(sc_.pre_mix_a, DType::F32, 4, UTD),
        };
        bk.draft_embed->add_tpc_grid(k_.embed_init, t_em, {}, {40u * UTD, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        bk.draft_embed->prepare();
    }
    const uint32_t mtp_e_loc = uint32_t(kMtpExperts / cfg_.world_size);
    const uint32_t mtp_m_cap = (TG_drf <= 64) ? 64u : ((TG_drf <= 160) ? 128u : 256u);
    bk.draft_use_dyn_moe = (!use_tp4_dense_ || is_dp2_tp4()) && use_t2 && (use_hbm_fp8_moe_ || use_draft_fp8_moe_) &&
                           (bk.dyn_moe_set != nullptr) && (fp8_mtp_w13_addr_[0] != 0) &&
                           (B_local <= dyn_max_b) &&
                           (TG_drf == 40 || TG_drf == 80 || TG_drf == 160 || TG_drf == 320 || TG_drf == 640) &&
                           (int(mtp_e_loc) <= 64) && (rt_.sram_usable() >= (256ull << 10));
    const bool draft_split_sh = (!use_tp4_dense_ || is_dp2_tp4()) && split_shared;
    const uint64_t dp2_drf_sh_dst = is_dp2_tp4()
        ? (sc_.y_moe_glob + uint64_t(dp_rank_) * uint64_t(T_drf) * uint64_t(kDim) * 2ull)
        : 0ull;
    const uint64_t dp2_drf_ysum = is_dp2_tp4()
        ? (sc_.y_moe_sum + uint64_t(dp_rank_) * uint64_t(T_drf) * uint64_t(kDim) * 2ull)
        : 0ull;
    for (int m = 0; m < 3; ++m) {
        auto& dl = bk.draft_layers[m];
        dl.pre_attn[0] = std::make_unique<DirectPlan>(rt_);
        emit_mtp_layer_pre(*dl.pre_attn[0], m, B_local, /*include_c1_moe=*/false);
        dl.pre_attn[0]->prepare();

        if (use_tp4_dense_) {
            bk.draft_post_attn[m] = std::make_unique<DirectPlan>(rt_);
            emit_mtp_layer_post_attn(*bk.draft_post_attn[m], m, B_local, /*fuse_moe_prep=*/false,
                                     /*include_c1_moe=*/!is_dp2_tp4());
            bk.draft_post_attn[m]->prepare();
        }

        if (draft_split_sh) {
            dl.shared_up = std::make_unique<DirectPlan>(rt_);
            emit_mtp_layer_shared_up(*dl.shared_up, m, T_drf);
            dl.shared_up->prepare();

            dl.shared_dn = std::make_unique<DirectPlan>(rt_);
            emit_mtp_layer_shared_dn(*dl.shared_dn, m, T_drf, dp2_drf_sh_dst);
            dl.shared_dn->prepare();
        } else {
            dl.shared = std::make_unique<DirectPlan>(rt_);
            emit_mtp_layer_shared(*dl.shared, m, T_drf, false, dp2_drf_sh_dst);
            dl.shared->prepare();
        }

        if (bk.draft_use_dyn_moe) {
            dl.moe_prep = std::make_unique<DirectPlan>(rt_);
            emit_mtp_layer_moe_prep(*dl.moe_prep, m, TG_drf, x_moe_in, mtp_m_cap, /*route_only=*/true);
            dl.moe_prep->prepare();
            if (TG_drf > int(mtp_m_cap)) {
                dl.moe_glob = std::make_unique<DirectPlan>(rt_);
                emit_mtp_layer_moe_glob(*dl.moe_glob, m, TG_drf, x_moe_in, y_moe_out);
                dl.moe_glob->prepare();
            }
        } else {
            dl.moe_glob = std::make_unique<DirectPlan>(rt_);
            emit_mtp_layer_moe_glob(*dl.moe_glob, m, TG_drf, x_moe_in, y_moe_out);
            dl.moe_glob->prepare();
        }
    }
    if (bk.draft_use_dyn_moe) {
        DirectDynMmeSet* dset = bk.dyn_moe_set.get();
        bk.draft_moe_gather = std::make_unique<DirectPlan>(rt_);
        emit_moe_gather_plan(*bk.draft_moe_gather, TG_drf, mtp_m_cap, uint32_t(kMtpTopK), mtp_e_loc);
        bk.draft_moe_gather->prepare();

        bk.draft_dyn_moe_exec = std::make_unique<DirectPlan>(rt_);
        {
            auto& pe = *bk.draft_dyn_moe_exec;
            pe.add_dyn_mme(dset, 0u, -1, 0);
            pe.set_next_dyn_wait(0);
            DirectTpcTensor t_sw[4] = {
                t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, mtp_m_cap, mtp_e_loc),
                t2(sc_.moe_exp_cnt, DType::I32, 64, mtp_e_loc),
                t2(sc_.moe_exp_tw, DType::F32, 256, mtp_e_loc),
                t3(sc_.moe_act_exp, DType::U8, kInterDim, mtp_m_cap, mtp_e_loc),
            };
            const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
            pe.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u * mtp_e_loc, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
            pe.add_dyn_mme(dset, 1u, 1, 2);
            pe.set_next_dyn_wait(1);
            DirectTpcTensor t_rd[4] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, mtp_m_cap, mtp_e_loc),
                t2(sc_.idx_local, DType::I32, uint32_t(kMtpTopK), uint32_t(TG_drf)),
                t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kMtpTopK), uint32_t(TG_drf)),
                t2(y_moe_out, DType::BF16, kDim, uint32_t(TG_drf)),
            };
            const uint32_t g_sh = (uint32_t(TG_drf) >= 48u) ? 1u : 0u;
            const uint32_t s_rd[1] = {g_sh};
            pe.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {uint32_t(TG_drf) << g_sh, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
            pe.prepare();
        }
        if (mtp_e_loc >= 16u) {
            const uint32_t e_half = mtp_e_loc / 2u;
            const uint64_t y13_stride = uint64_t(mtp_m_cap) * (2 * kInterDim) * 2ull;
            const uint64_t a_stride   = uint64_t(mtp_m_cap) * kInterDim;
            const uint32_t s_lim[1]   = {f32_bits(kSwigluLimit)};
            bk.draft_dyn_moe_exec_pipe = std::make_unique<DirectPlan>(rt_);
            auto& pp = *bk.draft_dyn_moe_exec_pipe;
            pp.add_dyn_mme(dset, 0u, -1, 0, 3);
            pp.add_dyn_mme(dset, 1u, -1, 1, 2);
            pp.set_next_dyn_wait(0);
            DirectTpcTensor t_swa[4] = {
                t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, mtp_m_cap, e_half),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_half),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_half),
                t3(sc_.moe_act_exp, DType::U8, kInterDim, mtp_m_cap, e_half),
            };
            pp.add_tpc_grid(k_.moe_mme_swiglu, t_swa, s_lim, {3u * e_half, 1, 1, 1, 1}, 0, 24, 0, 1, 2,
                            0xa, {}, 0, {}, 3);
            pp.set_next_dyn_wait(1);
            DirectTpcTensor t_swb[4] = {
                t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_stride, DType::BF16, 2 * kInterDim, mtp_m_cap, mtp_e_loc - e_half),
                t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, mtp_e_loc - e_half),
                t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, mtp_e_loc - e_half),
                t3(sc_.moe_act_exp + uint64_t(e_half) * a_stride, DType::U8, kInterDim, mtp_m_cap, mtp_e_loc - e_half),
            };
            pp.add_tpc_grid(k_.moe_mme_swiglu, t_swb, s_lim, {3u * (mtp_e_loc - e_half), 1, 1, 1, 1}, 0, 24, 1, 1, 3,
                            0xa, {}, 0, {}, 2);
            pp.add_dyn_mme(dset, 2u, 2, 4, 3);
            pp.add_dyn_mme(dset, 3u, 3, 4, 2);
            pp.set_next_dyn_wait(2);
            DirectTpcTensor t_rd[4] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, mtp_m_cap, mtp_e_loc),
                t2(sc_.idx_local, DType::I32, uint32_t(kMtpTopK), uint32_t(TG_drf)),
                t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kMtpTopK), uint32_t(TG_drf)),
                t2(y_moe_out, DType::BF16, kDim, uint32_t(TG_drf)),
            };
            const uint32_t g_sh = (uint32_t(TG_drf) >= 48u) ? 1u : 0u;
            const uint32_t s_rd[1] = {g_sh};
            pp.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {uint32_t(TG_drf) << g_sh, 1, 1, 1, 1}, 0, 24, 4, 1, -1,
                            0xa, {}, 0, {}, 3);
            pp.prepare();
        }
        if (TG_drf > int(mtp_m_cap)) {
            // Phase 9C-2: Lossless single-expert multi-pass overflow for Draft MTP DynMoE (replaces 987 us all-32 static fallback!).
            const MmeTemplate& tm13_do = (mtp_m_cap <= 64u) ? mme_moe13_fp8_t64_
                                       : ((mtp_m_cap <= 128u) ? mme_moe13_fp8_t128_ : mme_moe13_fp8_t256_);
            const MmeTemplate& tm2_do  = (mtp_m_cap <= 64u) ? mme_moe2_fp8_t64_
                                       : ((mtp_m_cap <= 128u) ? mme_moe2_fp8_t128_ : mme_moe2_fp8_t256_);
            const uint32_t max_per_tpc = std::max<uint32_t>(4u, (uint32_t(TG_drf) + 23u) / 24u);
            uint64_t s_cnt = 0, s_hits = 0;
            uint32_t cnt_stride = 64u;
            sram_route_addrs(rt_.sram_base(), /*high_sram=*/false, s_cnt, s_hits, cnt_stride, mtp_e_loc);

            bk.draft_moe_gather_ovf = std::make_unique<DirectPlan>(rt_);
            {
                const uint32_t s_gs[2] = {mtp_m_cap | ((mtp_m_cap >> 4) << 24), uint32_t(kMtpTopK)};
                const int st_gs[2] = {0, -1};
                DirectTpcTensor t_gs[8] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, uint32_t(TG_drf)),
                    t1(sc_.top_w, DType::F32, uint32_t(kMtpTopK) * uint32_t(TG_drf)),
                    t2(s_cnt, DType::I32, cnt_stride, 24u),
                    t3(s_hits, DType::I32, max_per_tpc, mtp_e_loc, 24u),
                    t3(sc_.moe_x_exp, DType::U8, kDim, mtp_m_cap, mtp_e_loc),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, mtp_e_loc),
                    t2(sc_.moe_exp_tw, DType::F32, 256, mtp_e_loc),
                    t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kMtpTopK), uint32_t(TG_drf)),
                };
                bk.draft_moe_gather_ovf->add_tpc_grid(k_.moe_gather_sram, t_gs, s_gs,
                                                      {mtp_e_loc, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa, {}, 0u, st_gs);
                bk.draft_moe_gather_ovf->prepare();
            }
            bk.draft_moe_ovf_exp = std::make_unique<DirectPlan>(rt_);
            {
                auto& ho = *bk.draft_moe_ovf_exp;
                ho.add_mme(tm13_do, sc_.moe_x_exp, fp8_mtp_w13_addr_[0], sc_.moe_y_w13,
                           0, -1, 0, 0, {0, 1, -1, -1});
                DirectTpcTensor t_sw[4] = {
                    t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, mtp_m_cap, 1u),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, 1u),
                    t2(sc_.moe_exp_tw, DType::F32, 256, 1u),
                    t3(sc_.moe_act_exp, DType::U8, kInterDim, mtp_m_cap, 1u),
                };
                const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
                const int tsw_tags[4] = {-1, 2, 3, 4};
                ho.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u, 1, 1, 1, 1},
                                0, 3, 0, tm13_do.signal_count, 1, 0xa, tsw_tags);
                ho.add_mme(tm2_do, sc_.moe_act_exp, fp8_mtp_w2_addr_[0], sc_.moe_y_w2,
                           0, 1, 3u, -1, {4, 5, 6, -1});
                ho.prepare();
            }
            bk.draft_moe_ovf_red = std::make_unique<DirectPlan>(rt_);
            {
                DirectTpcTensor t_rd[4] = {
                    t3(sc_.moe_y_w2, DType::BF16, kDim, mtp_m_cap, mtp_e_loc),
                    t2(sc_.idx_local, DType::I32, uint32_t(kMtpTopK), uint32_t(TG_drf)),
                    t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kMtpTopK), uint32_t(TG_drf)),
                    t2(y_moe_out, DType::BF16, kDim, uint32_t(TG_drf)),
                };
                const uint32_t s_rd[3] = {0u, mtp_e_loc, 1u};
                bk.draft_moe_ovf_red->add_tpc_grid(k_.moe_mme_reduce_slice, t_rd, s_rd,
                                                   {uint32_t(TG_drf), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
                bk.draft_moe_ovf_red->prepare();
            }
        }
    }
    bk.draft_post_moe = std::make_unique<DirectPlan>(rt_);
    emit_layer_post_moe(*bk.draft_post_moe, 0, T_drf, false, false, -1,
                        use_tp4_dense_ && tp4_use_ag(T_drf), false, -1, false, /*no_aux=*/use_tp4_dense_,
                        dp2_drf_ysum);
    bk.draft_post_moe->prepare();
    const MmeTemplate& tmpl_lm_f8 = use_tp4_dense_
        ? pick_draft_mme_checked(B_local, mme_lmhead_tp4_f8_t6_, mme_lmhead_tp4_f8_t12_, mme_lmhead_tp4_f8_t24_, mme_lmhead_tp4_f8_t40_, mme_lmhead_tp4_f8_t80_)
        : pick_draft_mme_checked(B_local, mme_lmhead_f8_t8_,     mme_lmhead_f8_t12_,     mme_lmhead_f8_t24_,     mme_lmhead_f8_t40_,     mme_lmhead_f8_t80_);
    const bool use_fp8_draft_head = draft_fp8_head_ && fp8_head_addr_ != 0 && (tmpl_lm_f8.signal_count > 0);
    bk.draft_fp8_head_used = use_fp8_draft_head;
    bk.draft_head_base = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_fn[4] = {
            t3(sc_.h, DType::BF16, kDim, 4, UTD),
            t2(sc_.pre_mix_a, DType::F32, 4, UTD),
            t1(shared_w_->addr("mtp2.norm"), DType::BF16, kDim),
            t2(sc_.h_norm, DType::BF16, kDim, UTD),
        };
        const uint32_t s_eps[1] = {f32_bits(kNormEps)};
        bk.draft_head_base->add_tpc_grid(k_.final_norm, t_fn, s_eps, {UTD, 1, 1, 1, 1}, 0, 24, -1, 0, 0);
        if (use_fp8_draft_head) {
            DirectTpcTensor t_q[4] = {
                t2(sc_.h_norm, DType::BF16, kDim, UTD),
                t2(sc_.h_norm, DType::BF16, kDim, UTD),
                t2(sc_.h_norm, DType::BF16, kDim, UTD),
                t2(sc_.dfly_h_corr, DType::U8, kDim, UTD),
            };
            const uint32_t s_q[3] = {0u, 2u /*mode=2*/, f32_bits(8.0f)};
            bk.draft_head_base->add_tpc_grid(k_.dfly_add3, t_q, s_q, {UTD, 1, 1, 1, 1}, 0, 24,
                                             0, std::min<uint32_t>(24u, UTD), 1);
            bk.draft_head_base->add_mme(tmpl_lm_f8, sc_.dfly_h_corr, fp8_head_addr_, sc_.logits, 0,
                                        1, std::min<uint32_t>(24u, UTD), -1);
        } else {
            const MmeTemplate& tmpl_lm = use_tp4_dense_
                ? pick_draft_mme_checked(B_local, mme_lmhead_tp4_t5_, mme_lmhead_tp4_t12_, mme_lmhead_tp4_t24_, mme_lmhead_tp4_t40_, mme_lmhead_tp4_t80_)
                : pick_draft_mme_checked(B_local, mme_lmhead_t5_,     mme_lmhead_t12_,     mme_lmhead_t24_,     mme_lmhead_t40_,     mme_lmhead_t80_);
            bk.draft_head_base->add_mme(tmpl_lm, sc_.h_norm, shared_w_->addr("head.weight"), sc_.logits, 0,
                                        0, std::min<uint32_t>(24u, UTD), -1);
        }
        bk.draft_head_base->prepare();
    }
    const uint32_t dp_mk_flags = use_fp8_draft_head ? 2u : 0u;
    const int varlen_min_b = use_tp4_dense_ ? 2 : 4;
    const bool emit_conf_head = (((use_mtp_varlen_ || smart_dyn_k_conf_) && B_local >= varlen_min_b) || mtp_conf_debug_) &&
                                (mtp2_conf_proj_addr_ != 0) && (k_.conf_head != 0);
    const MmeTemplate& tmpl_mk = use_tp4_dense_
        ? pick_verify_b_mme_checked(B_local, mme_markov_tp4_t1_, mme_markov_tp4_t2_, mme_markov_tp4_t4_, mme_markov_tp4_t8_, mme_markov_tp4_t16_)
        : pick_verify_b_mme_checked(B_local, mme_markov_t1_,     mme_markov_t2_,     mme_markov_t4_,     mme_markov_t8_,     mme_markov_t16_);
    for (int step = 0; step < kBlockSize; ++step) {
        bk.draft_markov[step] = std::make_unique<DirectPlan>(rt_);
        auto& pm = *bk.draft_markov[step];
        const uint32_t c_me = std::min<uint32_t>(24u, 2u * UB);
        DirectTpcTensor t_me[3] = {
            t1(sc_.markov_prev, DType::I32, UB),
            t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
            t2(sc_.markov_emb, DType::BF16, 256, UB),
        };
        pm.add_tpc_grid(k_.markov_embed, t_me, {}, {2u * UB, 1, 1, 1, 1}, 0, 24, -1, 0, 0);
        pm.add_mme(tmpl_mk, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"), sc_.markov_bias, 0,
                   0, c_me, 1);
        uint32_t wait_dp_mk = tmpl_mk.signal_count;
        if (emit_conf_head) {
            DirectTpcTensor t_cf[5] = {
                t3(sc_.h, DType::BF16, kDim, 4, UTD),
                t2(sc_.pre_mix_a, DType::F32, 4, UTD),
                t2(sc_.markov_emb, DType::BF16, 256, UB),
                t1(mtp2_conf_proj_addr_, DType::BF16, kDim + 256),
                t3(sc_.mtp_conf, DType::F32, 64u, kBlockSize, UB),
            };
            const uint32_t s_cf[2] = {uint32_t(step), f32_bits(1.0f / mtp_conf_temp_[size_t(step)])};
            pm.add_tpc_grid(k_.conf_head, t_cf, s_cf, {UB, 1, 1, 1, 1}, 0, 24, 0, c_me, 1);
            wait_dp_mk += std::min<uint32_t>(24u, UB);
        }
        DirectTpcTensor t_ma[4] = {
            t3(sc_.logits, DType::F32, V_loc, kBlockSize, UB),
            t2(sc_.markov_bias, DType::F32, V_loc, UB),
            t3(sc_.argmax_val, DType::F32, 64, 24, UB),
            t3(sc_.argmax_idx, DType::I32, 64, 24, UB),
        };
        const uint32_t s_ma[4] = {V_loc, uint32_t(step), dp_mk_flags, v_off};
        pm.add_tpc_grid(k_.markov_add_argmax, t_ma, s_ma, {24u * UB, 1, 1, 1, 1}, 0, 24,
                        1, wait_dp_mk, 2);
        // On-device 24-way argmax reduce: mode 1 (DP4) or mode 3 -> tp4_ag_part (TP4)
        DirectTpcTensor t_rd[7] = {
            t2(sc_.h_norm, DType::BF16, kDim, UB),
            t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
            t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, UB),
            t3(sc_.argmax_val, DType::F32, 64, 24, UB),
            t3(sc_.argmax_idx, DType::I32, 64, 24, UB),
            t1(sc_.markov_prev, DType::I32, UB),
            use_tp4_dense_ ? t2(sc_.tp4_ag_part, DType::F32, 64, UB)
                           : t1(sc_.dfly_out_toks, DType::I32, kBlockSize * UB),
        };
        const uint32_t s_rd[2] = {use_tp4_dense_ ? 0u : uint32_t(step), use_tp4_dense_ ? 3u : 1u};
        pm.add_tpc_grid(k_.dfly_cand_lmhead, t_rd, s_rd, {UB, 1, 1, 1, 1}, 0, 24, 2, 24u, -1);
        pm.prepare();

        if (use_tp4_dense_) {
            bk.draft_markov_reduce[step] = std::make_unique<DirectPlan>(rt_);
            DirectTpcTensor t_r4[7] = {
                t2(sc_.h_norm, DType::BF16, kDim, UB),
                t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
                t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, UB),
                t3(sc_.tp4_ag_recv, DType::F32, 64, UB, 4u),
                t3(sc_.argmax_idx, DType::I32, 64, 24, UB),
                t1(sc_.markov_prev, DType::I32, UB),
                t1(sc_.dfly_out_toks, DType::I32, kBlockSize * UB),
            };
            const uint32_t s_r4[2] = {uint32_t(step), 4u};
            bk.draft_markov_reduce[step]->add_tpc_grid(k_.dfly_cand_lmhead, t_r4, s_r4, {UB, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            bk.draft_markov_reduce[step]->prepare();
        }
    }

    // Phase 9C W9C-4A: Multi-Stream 0Tr-FGCB-Tree (N=6, width-2) fused draft builder + KV compaction fixup
    // ONLY built on 8c Track B (B_local in {4, 8}, !use_tp4_dense_, !host_kv_) -> +0 B on 4c Track C & Track A!
    if (batch_tree_supported(B_local) && mme_markov_t8_.signal_count > 0 &&
        (B_local == 4 ? (mme_markov_t4_.signal_count > 0) : true)) {
        bk.draft_tree_fused = std::make_unique<DirectPlan>(rt_);
        auto& pf = *bk.draft_tree_fused;
        SobTracker sob;
        const int s_fn = sob.next_sob++;
        const int s_me0 = sob.next_sob++;
        DirectTpcTensor t_fn[4] = {
            t3(sc_.h, DType::BF16, kDim, 4, UTD),
            t2(sc_.pre_mix_a, DType::F32, 4, UTD),
            t1(shared_w_->addr("mtp2.norm"), DType::BF16, kDim),
            t2(sc_.h_norm, DType::BF16, kDim, UTD),
        };
        const uint32_t s_eps[1] = {f32_bits(kNormEps)};
        const uint32_t c_fn = sob.add_tpc_into(pf, k_.final_norm, t_fn, s_eps, UTD, -1, 0u, s_fn);
        DirectTpcTensor t_me0[3] = {
            t1(sc_.markov_prev, DType::I32, UB),
            t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
            t2(sc_.markov_emb, DType::BF16, 256, UB),
        };
        const uint32_t c_me0 = sob.add_tpc_into(pf, k_.markov_embed, t_me0, {}, 2u * UB, -1, 0u, s_me0);

        const int s_lm = sob.next_sob++;
        uint32_t c_lm = 0u;
        if (use_fp8_draft_head) {
            const int s_q = sob.next_sob++;
            DirectTpcTensor t_q[4] = {
                t2(sc_.h_norm, DType::BF16, kDim, UTD),
                t2(sc_.h_norm, DType::BF16, kDim, UTD),
                t2(sc_.h_norm, DType::BF16, kDim, UTD),
                t2(sc_.dfly_h_corr, DType::U8, kDim, UTD),
            };
            const uint32_t s_qa[3] = {0u, 2u, f32_bits(8.0f)};
            const uint32_t c_q = sob.add_tpc_into(pf, k_.dfly_add3, t_q, s_qa, UTD, s_fn, c_fn, s_q);
            c_lm += sob.add_mme_into(pf, tmpl_lm_f8, sc_.dfly_h_corr, fp8_head_addr_, sc_.logits, s_q, c_q, s_lm);
        } else {
            const MmeTemplate& tmpl_lm =
                pick_draft_mme_checked(B_local, mme_lmhead_t5_, mme_lmhead_t12_, mme_lmhead_t24_, mme_lmhead_t40_, mme_lmhead_t80_);
            c_lm += sob.add_mme_into(pf, tmpl_lm, sc_.h_norm, shared_w_->addr("head.weight"), sc_.logits, s_fn, c_fn, s_lm);
        }
        pf.add_mme(tmpl_mk, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"),
                   sc_.markov_bias, 0, s_me0, c_me0, s_lm, {-1, -1, -1, -1}, /*override_fence=*/2);
        c_lm += tmpl_mk.signal_count;
        sob.last_sob = s_lm;
        sob.last_credits = c_lm;

        const uint64_t tree_recv = sc_.dfly_cand_ids + 65536ull;
        const uint64_t next_prev_2d = sc_.dfly_cand_ids + 81920ull;
        const uint32_t UB2 = 2u * UB;
        DirectTpcTensor t_me2[3] = {
            t2(next_prev_2d, DType::I32, 64u, UB),
            t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
            t2(sc_.markov_emb, DType::BF16, 256, UB2),
        };
        for (int step = 0; step < kBlockSize; ++step) {
            const uint32_t b_cur = (step == 0) ? UB : UB2;
            if (step > 0) {
                sob.add_tpc(pf, k_.markov_embed, t_me2, {}, 2u * UB2);
                if (UB2 == 8u) {
                    sob.add_mme(pf, mme_markov_t8_, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"), sc_.markov_bias);
                } else if (mme_markov_t16_.signal_count > 0) {
                    sob.add_mme(pf, mme_markov_t16_, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"), sc_.markov_bias);
                } else {
                    const int s_mk = sob.next_sob++;
                    uint32_t c_mk = 0u;
                    c_mk += sob.add_mme_into(pf, mme_markov_t8_, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"),
                                             sc_.markov_bias, sob.last_sob, sob.last_credits, s_mk);
                    c_mk += sob.add_mme_into(pf, mme_markov_t8_, sc_.markov_emb + 8ull * 256ull * 2ull,
                                             shared_w_->addr("mtp2.markov.head"),
                                             sc_.markov_bias + 8ull * uint64_t(V_loc) * 4ull, -1, 0u, s_mk);
                    sob.last_sob = s_mk;
                    sob.last_credits = c_mk;
                }
            }
            DirectTpcTensor t_ma[4] = {
                t3(sc_.logits, DType::F32, V_loc, kBlockSize, UB),
                t2(sc_.markov_bias, DType::F32, V_loc, b_cur),
                t3(sc_.argmax_val, DType::F32, 64, 24, b_cur),
                t3(sc_.argmax_idx, DType::I32, 64, 24, b_cur),
            };
            const uint32_t s_ma[4] = {V_loc, uint32_t(step), dp_mk_flags | 64u, v_off};
            sob.add_tpc(pf, k_.markov_add_argmax, t_ma, s_ma, 24u * b_cur);

            DirectTpcTensor t_tr[3] = {
                t3(sc_.argmax_val, DType::F32, 64, 24, b_cur),
                t3(sc_.argmax_idx, DType::I32, 64, 24, b_cur),
                t3(tree_recv, DType::F32, 64, b_cur, 4),
            };
            const uint32_t s_tr[1] = {4u};
            sob.add_tpc(pf, k_.tree_topk_reduce, t_tr, s_tr, b_cur);

            DirectTpcTensor t_tb[4] = {
                t3(tree_recv, DType::F32, 64, b_cur, 4),
                t3(sc_.dfly_cand_ids, DType::F32, 64, 32, UB),
                t2(next_prev_2d, DType::I32, 64, UB),
                t2(sc_.draft_stoch_out, DType::F32, 64, 96),
            };
            const uint32_t s_tb[1] = {uint32_t(step)};
            sob.add_tpc(pf, k_.tree_build_batch, t_tb, s_tb, UB, /*is_final=*/(step + 1 == kBlockSize));
        }
        if (rt_.device_tick_enabled()) pf.set_prof_tag("dp_drf_tree_fused");
        pf.prepare();

        // Multi-stream KV row compaction plan for non-prefix-linear winning tree paths (1-TPC allowlisted per buffer).
        bk.tree_fixup = std::make_unique<DirectPlan>(rt_);
        auto& fx = *bk.tree_fixup;
        const uint64_t ctrl_a = sc_.dfly_cand_ids;
        const uint32_t neg_b = uint32_t(-B_local);
        auto add_rc3d = [&](uint64_t addr, uint32_t row_bytes, uint32_t cap, uint32_t ctrl_off, uint32_t mod_cap) {
            DirectTpcTensor t_rc[3] = {
                t3(addr, DType::I32, row_bytes / 4u, cap, UB),
                t2(ctrl_a, DType::I32, 64u, UB),
                t_idx_pt_legacy(ctrl_a),
            };
            const uint32_t s_rc[3] = {ctrl_off, mod_cap, neg_b};
            fx.add_tpc_grid(k_.kv_row_copy, t_rc, s_rc, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        };
        auto add_rc_paged = [&](uint64_t pool_addr, uint32_t row_bytes, int s_idx, uint32_t ctrl_off) {
            DirectTpcTensor t_buf = t3(pool_addr, DType::I32, row_bytes / 4u,
                                       uint32_t(KvGeometry::kPageRows),
                                       uint32_t(kv_.idx_pool.total_frames()));
            t_buf.strides[2] = uint32_t(KvGeometry::kFrameI32Stride);
            DirectTpcTensor t_rc[3] = {
                t_buf,
                t2(ctrl_a, DType::I32, 64u, UB),
                t_idx_pt(kv_, s_idx, ctrl_a),
            };
            const uint32_t s_rc[3] = {ctrl_off, 0u, neg_b};
            fx.add_tpc_grid(k_.kv_row_copy, t_rc, s_rc, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        };
        const uint32_t win_rb = uint32_t(kv_.win_row_bytes());
        const uint32_t win_sc_rb = uint32_t(kv_.win_sc_row_bytes());
        for (int l = 0; l < 40; ++l) {
            add_rc3d(kv_.win_addr(l, 0), win_rb, uint32_t(kWinCap), 16u, uint32_t(kWinCap));
            if (kv_.compact_win) {
                add_rc3d(kv_.win_sc_addr(l, 0), win_sc_rb, uint32_t(kWinCap), 16u, uint32_t(kWinCap));
            }
        }
        const uint32_t cmp_rb = uint32_t(kv_.cmp_row_bytes());
        const uint32_t cmp_sc_rb = uint32_t(kv_.cmp_sc_row_bytes());
        const uint32_t idx_rb = uint32_t(kv_.idx_row_bytes());
        const uint32_t idx_sc_rb = uint32_t(kv_.idx_sc_row_bytes());
        for (int s = 0; s < 4; ++s) {
            const uint32_t ctrl_off = (s < 3) ? 32u : 16u;
            const uint32_t cap = uint32_t(kv_.cmp_hbm_cap(s));
            const uint32_t icap = uint32_t(kv_.cmp_logical_cap(s));
            add_rc3d(kv_.cmp_addr(s, 0), cmp_rb, cap, ctrl_off, 0u);
            if (kv_.compact_cmp) add_rc3d(kv_.cmp_sc_addr(s, 0), cmp_sc_rb, cap, ctrl_off, 0u);
            if (kv_.paged_idx) {
                add_rc_paged(kv_.idx_pool.pool_base_addr(), idx_rb, s, ctrl_off);
                if (kv_.compact_idx) add_rc_paged(kv_.idx_pool.pool_sc_base_addr(), idx_sc_rb, s, ctrl_off);
            } else {
                add_rc3d(kv_.idx_addr(s, 0), idx_rb, icap, ctrl_off, 0u);
                if (kv_.compact_idx) add_rc3d(kv_.idx_sc_addr(s, 0), idx_sc_rb, icap, ctrl_off, 0u);
            }
        }
        fx.prepare();
    }

    bk.built = true;
    cp_lap("draft_all");
}

bool Dsv41Engine::build_tp4_big_draft_plans(int B_drf, int max_steps,
                                            std::unique_ptr<DirectPlan>& draft_embed,
                                            DpLayerPlans draft_layers[3],
                                            std::unique_ptr<DirectPlan> draft_post_attn[3],
                                            std::unique_ptr<DirectPlan>& draft_moe_gather,
                                            std::shared_ptr<DirectDynMmeSet>& dyn_moe_set,
                                            std::unique_ptr<DirectPlan>& draft_dyn_moe_exec,
                                            std::unique_ptr<DirectPlan>& draft_dyn_moe_exec_pipe,
                                            std::unique_ptr<DirectPlan>& draft_post_moe,
                                            std::unique_ptr<DirectPlan>& draft_head_base,
                                            std::unique_ptr<DirectPlan> draft_markov[5],
                                            std::unique_ptr<DirectPlan> draft_markov_reduce[5],
                                            bool& draft_use_dyn_moe,
                                            uint32_t& draft_sh13_credits,
                                            std::unique_ptr<DirectPlan>* draft_moe_gather_ovf,
                                            std::unique_ptr<DirectPlan>* draft_moe_ovf_exp,
                                            std::unique_ptr<DirectPlan>* draft_moe_ovf_red) {
    draft_use_dyn_moe = false;
    draft_sh13_credits = 0u;
    if ((B_drf != 32 && B_drf != 64) || max_steps < 1 || max_steps > kBlockSize) return false;
    if (!use_tp4_dense_ || is_dp2_tp4() || !use_hbm_bf16_dense_ || use_hbm_fp8_dense_ || dfly2_enabled_ || !dspark_enabled_) return false;
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    if (!use_t2) return false;
    if (!(use_hbm_fp8_moe_ || use_draft_fp8_moe_) || fp8_mtp_w13_addr_[0] == 0 || fp8_mtp_w2_addr_[0] == 0) {
        return false;
    }
    const int T_drf = kBlockSize * B_drf;   // 160 (B=32) or 320 (B=64)
    const int LM_rows = B_drf * max_steps;  // 64 for both (B=64,steps=1) and (B=32,steps=2)
    if (LM_rows > 80) return false;
    const int T_scratch = std::max<int>({128, cfg_.max_prefill_tokens, pf_macro_T_, cap_verify_tokens(cfg_.max_slots)});
    if (T_scratch < T_drf || cfg_.max_slots < B_drf || cap_verify_tokens(cfg_.max_slots) < 80) return false;
    const uint32_t mtp_e_loc = uint32_t(kMtpExperts / cfg_.world_size);
    if (mtp_e_loc == 0u || mtp_e_loc > 64u || rt_.sram_usable() < (45ull << 20)) return false;

    const MmeTemplate& gt_tmpl = (T_drf == 320) ? mme_mtpgate_t320_ : mme_mtpgate_t160_;
    if (gt_tmpl.signal_count == 0 || mme_att_qk_80_256_.signal_count == 0 || mme_att_pv_80_256_.signal_count == 0 ||
        mme_markov_tp4_t16_.signal_count == 0 ||
        mme_moe13_fp8_t8_.signal_count == 0 || mme_moe13_fp8_t16_.signal_count == 0 ||
        mme_moe13_fp8_t32_.signal_count == 0 || mme_moe13_fp8_t64_.signal_count == 0 ||
        mme_moe13_fp8_t128_.signal_count == 0 || mme_moe13_fp8_t256_.signal_count == 0 ||
        mme_moe2_fp8_t8_.signal_count == 0 || mme_moe2_fp8_t16_.signal_count == 0 ||
        mme_moe2_fp8_t32_.signal_count == 0 || mme_moe2_fp8_t64_.signal_count == 0 ||
        mme_moe2_fp8_t128_.signal_count == 0 || mme_moe2_fp8_t256_.signal_count == 0) {
        return false;
    }
    if (T_drf == 320) {
        if (!draft_moe_gather_ovf || !draft_moe_ovf_exp || !draft_moe_ovf_red) return false;
        if (mme_p_hcmix_256_.signal_count == 0 || mme_p_wqa_256_.signal_count == 0 || mme_p_wkv_256_.signal_count == 0 ||
            mme_p_wqb_tp4_256_.signal_count == 0 || mme_woa_s8_p256_.signal_count == 0 ||
            mme_p_wob_tp4_256_.signal_count == 0 || mme_p_sh13_tp4_256_.signal_count == 0 ||
            mme_p_sh2_tp4_256_.signal_count == 0 || mme_hcmix_t40_.signal_count == 0 ||
            mme_hcmix_t24_.signal_count == 0 || mme_wqa_t40_.signal_count == 0 || mme_wqa_t24_.signal_count == 0 ||
            mme_wkv_t40_.signal_count == 0 || mme_wkv_t24_.signal_count == 0 ||
            mme_wqb_tp4_t40_.signal_count == 0 || mme_wqb_tp4_t24_.signal_count == 0 ||
            mme_woa_s8_t40_.signal_count == 0 || mme_woa_s8_t24_.signal_count == 0 ||
            mme_wob_tp4_t40_.signal_count == 0 || mme_wob_tp4_t24_.signal_count == 0 ||
            mme_sh13_tp4_t40_.signal_count == 0 || mme_sh13_tp4_t24_.signal_count == 0 ||
            mme_sh2_tp4_t40_.signal_count == 0 || mme_sh2_tp4_t24_.signal_count == 0) {
            return false;
        }
    } else {
        if (mme_hcmix_t80_.signal_count == 0 || mme_wqa_t80_.signal_count == 0 || mme_wkv_t80_.signal_count == 0 ||
            mme_wqb_tp4_t80_.signal_count == 0 || mme_woa_s8_t80_.signal_count == 0 ||
            mme_wob_tp4_t80_.signal_count == 0 || mme_sh13_tp4_t80_.signal_count == 0 ||
            mme_sh2_tp4_t80_.signal_count == 0) {
            return false;
        }
    }
    const bool use_fp8_draft_head = draft_fp8_head_ && fp8_head_addr_ != 0 && (mme_lmhead_tp4_f8_t80_.signal_count > 0);
    if (!use_fp8_draft_head && mme_lmhead_tp4_t80_.signal_count == 0) return false;

    const uint32_t UB = uint32_t(B_drf);
    const uint32_t UTD = uint32_t(T_drf);
    const uint32_t ULM = uint32_t(LM_rows);
    const uint32_t V_loc = uint32_t(tp4_vocab());
    const uint32_t v_off = uint32_t(tp4_vocab_off());
    // Use mtp_m_cap=256 for BOTH B=32 (T=160 -> 0 overflow possible!) and B=64 (T=320 -> at most 64 overflow rows!).
    const uint32_t mtp_m_cap = 256u;
    // Use sc_.y_moe_glob (capacity TG_dp >= T >= 2048 rows, unused in TP4-Dense) so +0 B HBM scratch!
    const uint64_t y_draft_part = sc_.y_moe_glob;

    if (!dp_shared_dyn_moe_set_) {
        dp_shared_dyn_moe_set_ = std::make_shared<DirectDynMmeSet>(
            rt_, 4u, use_tp_moe() ? 512u : 128u, use_tp_moe() ? (512u << 10) : (256u << 10));
    }
    dyn_moe_set = dp_shared_dyn_moe_set_;
    DirectDynMmeSet* dset = dyn_moe_set.get();

    draft_embed = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_em[4] = {
            t1(sc_.tok_ids, DType::I32, UTD),
            t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
            t3(sc_.h, DType::BF16, kDim, 4, UTD),
            t2(sc_.pre_mix_a, DType::F32, 4, UTD),
        };
        draft_embed->add_tpc_grid(k_.embed_init, t_em, {}, {40u * UTD, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        draft_embed->prepare();
    }

    uint32_t sh13_cred = 0u;
    for (int m = 0; m < 3; ++m) {
        auto& dl = draft_layers[m];
        dl.pre_attn[0] = std::make_unique<DirectPlan>(rt_);
        emit_mtp_layer_pre(*dl.pre_attn[0], m, B_drf, /*include_c1_moe=*/false);
        dl.pre_attn[0]->prepare();

        draft_post_attn[m] = std::make_unique<DirectPlan>(rt_);
        emit_mtp_layer_post_attn(*draft_post_attn[m], m, B_drf, /*fuse_moe_prep=*/true);
        draft_post_attn[m]->prepare();

        dl.shared_up = std::make_unique<DirectPlan>(rt_);
        const uint32_t c_m = emit_mtp_layer_shared_up_gather(*dl.shared_up, m, T_drf);
        dl.shared_up->prepare();
        if (m == 0) sh13_cred = c_m;

        dl.shared_dn = std::make_unique<DirectPlan>(rt_);
        emit_mtp_layer_shared_dn(*dl.shared_dn, m, T_drf, y_draft_part);
        dl.shared_dn->prepare();
        // Leave dl.moe_glob nullptr (lazily built only on extreme > m_cap overflow -> saves ~300 KiB code pool!)
        dl.moe_glob.reset();
    }

    draft_moe_gather = std::make_unique<DirectPlan>(rt_);
    emit_moe_gather_plan(*draft_moe_gather, T_drf, mtp_m_cap, uint32_t(kMtpTopK), mtp_e_loc);
    draft_moe_gather->prepare();

    draft_dyn_moe_exec = std::make_unique<DirectPlan>(rt_);
    {
        auto& pe = *draft_dyn_moe_exec;
        pe.add_dyn_mme(dset, 0u, -1, 0);
        pe.set_next_dyn_wait(0);
        DirectTpcTensor t_sw[4] = {
            t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, mtp_m_cap, mtp_e_loc),
            t2(sc_.moe_exp_cnt, DType::I32, 64, mtp_e_loc),
            t2(sc_.moe_exp_tw, DType::F32, 256, mtp_e_loc),
            t3(sc_.moe_act_exp, DType::U8, kInterDim, mtp_m_cap, mtp_e_loc),
        };
        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
        pe.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u * mtp_e_loc, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
        pe.add_dyn_mme(dset, 1u, 1, 2);
        pe.set_next_dyn_wait(1);
        DirectTpcTensor t_rd[4] = {
            t3(sc_.moe_y_w2, DType::BF16, kDim, mtp_m_cap, mtp_e_loc),
            t2(sc_.idx_local, DType::I32, uint32_t(kMtpTopK), UTD),
            t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kMtpTopK), UTD),
            t2(y_draft_part, DType::BF16, kDim, UTD),
        };
        const uint32_t g_sh = 1u;
        const uint32_t s_rd[1] = {g_sh};
        pe.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {UTD << g_sh, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
        pe.prepare();
    }
    if (mtp_e_loc >= 16u) {
        const uint32_t e_half = mtp_e_loc / 2u;
        const uint64_t y13_stride = uint64_t(mtp_m_cap) * (2 * kInterDim) * 2ull;
        const uint64_t a_stride   = uint64_t(mtp_m_cap) * kInterDim;
        const uint32_t s_lim[1]   = {f32_bits(kSwigluLimit)};
        draft_dyn_moe_exec_pipe = std::make_unique<DirectPlan>(rt_);
        auto& pp = *draft_dyn_moe_exec_pipe;
        pp.add_dyn_mme(dset, 0u, -1, 0, 3);
        pp.add_dyn_mme(dset, 1u, -1, 1, 2);
        pp.set_next_dyn_wait(0);
        DirectTpcTensor t_swa[4] = {
            t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, mtp_m_cap, e_half),
            t2(sc_.moe_exp_cnt, DType::I32, 64, e_half),
            t2(sc_.moe_exp_tw, DType::F32, 256, e_half),
            t3(sc_.moe_act_exp, DType::U8, kInterDim, mtp_m_cap, e_half),
        };
        pp.add_tpc_grid(k_.moe_mme_swiglu, t_swa, s_lim, {3u * e_half, 1, 1, 1, 1}, 0, 24, 0, 1, 2,
                        0xa, {}, 0, {}, 3);
        pp.set_next_dyn_wait(1);
        DirectTpcTensor t_swb[4] = {
            t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_stride, DType::BF16, 2 * kInterDim, mtp_m_cap, mtp_e_loc - e_half),
            t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, mtp_e_loc - e_half),
            t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, mtp_e_loc - e_half),
            t3(sc_.moe_act_exp + uint64_t(e_half) * a_stride, DType::U8, kInterDim, mtp_m_cap, mtp_e_loc - e_half),
        };
        pp.add_tpc_grid(k_.moe_mme_swiglu, t_swb, s_lim, {3u * (mtp_e_loc - e_half), 1, 1, 1, 1}, 0, 24, 1, 1, 3,
                        0xa, {}, 0, {}, 2);
        pp.add_dyn_mme(dset, 2u, 2, 4, 3);
        pp.add_dyn_mme(dset, 3u, 3, 4, 2);
        pp.set_next_dyn_wait(2);
        DirectTpcTensor t_rd[4] = {
            t3(sc_.moe_y_w2, DType::BF16, kDim, mtp_m_cap, mtp_e_loc),
            t2(sc_.idx_local, DType::I32, uint32_t(kMtpTopK), UTD),
            t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kMtpTopK), UTD),
            t2(y_draft_part, DType::BF16, kDim, UTD),
        };
        const uint32_t g_sh = 1u;
        const uint32_t s_rd[1] = {g_sh};
        pp.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {UTD << g_sh, 1, 1, 1, 1}, 0, 24, 4, 1, -1,
                        0xa, {}, 0, {}, 3);
        pp.prepare();
    }

    // Pre-build deterministic lossless overflow plans when T_drf > mtp_m_cap (B=64: T=320, m_cap=256 -> max 64 ovf rows).
    // Eliminates in-flight dl.moe_glob->prepare() race, unchecked runtime code_pool OOM, and rank-asymmetric pool drift!
    if (T_drf > int(mtp_m_cap)) {
        const uint32_t max_per_tpc = std::max<uint32_t>(4u, (UTD + 23u) / 24u);
        uint64_t s_cnt = 0, s_hits = 0;
        uint32_t cnt_stride = 64u;
        sram_route_addrs(rt_.sram_base(), /*high_sram=*/false, s_cnt, s_hits, cnt_stride);

        *draft_moe_gather_ovf = std::make_unique<DirectPlan>(rt_);
        {
            DirectTpcTensor t_gs[8] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UTD),
                t1(sc_.top_w, DType::F32, uint32_t(kMtpTopK) * UTD),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t3(s_hits, DType::I32, max_per_tpc, mtp_e_loc, 24u),
                t3(sc_.moe_x_exp, DType::U8, kDim, mtp_m_cap, mtp_e_loc),
                t2(sc_.moe_exp_cnt, DType::I32, 64, mtp_e_loc),
                t2(sc_.moe_exp_tw, DType::F32, 256, mtp_e_loc),
                t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kMtpTopK), UTD),
            };
            const uint32_t s_gs[2] = {mtp_m_cap | ((mtp_m_cap >> 4) << 24), uint32_t(kMtpTopK)};
            (*draft_moe_gather_ovf)->add_tpc_grid(k_.moe_gather_sram, t_gs, s_gs,
                                                  {mtp_e_loc, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            (*draft_moe_gather_ovf)->prepare();
        }

        *draft_moe_ovf_exp = std::make_unique<DirectPlan>(rt_);
        {
            auto& ho = **draft_moe_ovf_exp;
            ho.add_mme(mme_moe13_fp8_t64_, sc_.moe_x_exp, fp8_mtp_w13_addr_[0], sc_.moe_y_w13,
                       0, -1, 0, 0, {0, 1, -1, -1});
            DirectTpcTensor t_sw[4] = {
                t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, mtp_m_cap, 1u),
                t2(sc_.moe_exp_cnt, DType::I32, 64, 1u),
                t2(sc_.moe_exp_tw, DType::F32, 256, 1u),
                t3(sc_.moe_act_exp, DType::U8, kInterDim, mtp_m_cap, 1u),
            };
            const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
            const int tsw_tags[4] = {-1, 2, 3, 4};
            ho.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u, 1, 1, 1, 1},
                            0, 3, 0, mme_moe13_fp8_t64_.signal_count, 1, 0xa, tsw_tags);
            ho.add_mme(mme_moe2_fp8_t64_, sc_.moe_act_exp, fp8_mtp_w2_addr_[0], sc_.moe_y_w2,
                       0, 1, 3u, -1, {4, 5, 6, -1});
            ho.prepare();
        }

        *draft_moe_ovf_red = std::make_unique<DirectPlan>(rt_);
        {
            DirectTpcTensor t_rd[4] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, mtp_m_cap, mtp_e_loc),
                t2(sc_.idx_local, DType::I32, uint32_t(kMtpTopK), UTD),
                t3(sc_.moe_tok_em, DType::I32, 64, uint32_t(kMtpTopK), UTD),
                t2(y_draft_part, DType::BF16, kDim, UTD),
            };
            const uint32_t s_rd[3] = {0u, mtp_e_loc, 1u /*accum=1*/};
            (*draft_moe_ovf_red)->add_tpc_grid(k_.moe_mme_reduce_slice, t_rd, s_rd,
                                               {UTD, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            (*draft_moe_ovf_red)->prepare();
        }
    }

    draft_post_moe = std::make_unique<DirectPlan>(rt_);
    emit_layer_post_moe(*draft_post_moe, 0, T_drf, false, false, -1,
                        /*ag_reduce=*/false, false, -1, false, /*no_aux=*/true);
    draft_post_moe->prepare();

    // Strided final_norm extracting ONLY [k = 0..max_steps-1] per slot (64 rows total instead of 320/160!),
    // fitting inside existing sc_.logits ([S>=96, V_loc]) with +0 B HBM scratch and 5x/2.5x less LM-head work!
    draft_head_base = std::make_unique<DirectPlan>(rt_);
    {
        const uint32_t s_eps[1] = {f32_bits(kNormEps)};
        for (int k = 0; k < max_steps; ++k) {
            DirectTpcTensor t_h = t3(sc_.h + uint64_t(k) * 4ull * kDim * 2ull, DType::BF16, kDim, 4u, UB);
            t_h.strides[2] = uint32_t(kBlockSize * 4 * kDim);
            DirectTpcTensor t_pm = t2(sc_.pre_mix_a + uint64_t(k) * 4ull * 4ull, DType::F32, 4u, UB);
            t_pm.strides[1] = uint32_t(kBlockSize * 4);
            DirectTpcTensor t_out = t2(sc_.h_norm + uint64_t(k) * kDim * 2ull, DType::BF16, kDim, UB);
            if (max_steps > 1) t_out.strides[1] = uint32_t(max_steps * kDim);
            DirectTpcTensor t_fn[4] = {
                t_h,
                t_pm,
                t1(shared_w_->addr("mtp2.norm"), DType::BF16, kDim),
                t_out,
            };
            draft_head_base->add_tpc_grid(k_.final_norm, t_fn, s_eps, {UB, 1, 1, 1, 1}, 0, 24, -1, 0, 0);
        }
        const uint32_t c_fn = uint32_t(max_steps) * std::min<uint32_t>(24u, UB);
        if (use_fp8_draft_head) {
            DirectTpcTensor t_q[4] = {
                t2(sc_.h_norm, DType::BF16, kDim, ULM),
                t2(sc_.h_norm, DType::BF16, kDim, ULM),
                t2(sc_.h_norm, DType::BF16, kDim, ULM),
                t2(sc_.dfly_h_corr, DType::U8, kDim, ULM),
            };
            const uint32_t s_q[3] = {0u, 2u /*mode=2*/, f32_bits(8.0f)};
            draft_head_base->add_tpc_grid(k_.dfly_add3, t_q, s_q, {ULM, 1, 1, 1, 1}, 0, 24, 0, c_fn, 1);
            draft_head_base->add_mme(mme_lmhead_tp4_f8_t80_, sc_.dfly_h_corr, fp8_head_addr_, sc_.logits, 0,
                                     1, std::min<uint32_t>(24u, ULM), -1);
        } else {
            draft_head_base->add_mme(mme_lmhead_tp4_t80_, sc_.h_norm, shared_w_->addr("head.weight"), sc_.logits, 0,
                                     0, c_fn, -1);
        }
        draft_head_base->prepare();
    }

    const uint32_t dp_mk_flags = use_fp8_draft_head ? 2u : 0u;
    const uint32_t n_mk = UB / 16u;
    for (int step = 0; step < max_steps; ++step) {
        draft_markov[step] = std::make_unique<DirectPlan>(rt_);
        auto& pm = *draft_markov[step];
        const uint32_t c_me = std::min<uint32_t>(24u, 2u * UB);
        DirectTpcTensor t_me[3] = {
            t1(sc_.markov_prev, DType::I32, UB),
            t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
            t2(sc_.markov_emb, DType::BF16, 256, UB),
        };
        pm.add_tpc_grid(k_.markov_embed, t_me, {}, {2u * UB, 1, 1, 1, 1}, 0, 24, -1, 0, 0);
        for (uint32_t i = 0; i < n_mk; ++i) {
            pm.add_mme(mme_markov_tp4_t16_,
                       sc_.markov_emb + uint64_t(i) * 16ull * 256ull * 2ull,
                       shared_w_->addr("mtp2.markov.head"),
                       sc_.markov_bias + uint64_t(i) * 16ull * V_loc * 4ull,
                       0, (i == 0) ? 0 : -1, (i == 0) ? c_me : 0u, 1);
        }
        const uint32_t wait_dp_mk = n_mk * mme_markov_tp4_t16_.signal_count;
        DirectTpcTensor t_ma[4] = {
            t3(sc_.logits, DType::F32, V_loc, uint32_t(max_steps), UB),
            t2(sc_.markov_bias, DType::F32, V_loc, UB),
            t3(sc_.argmax_val, DType::F32, 64, 24, UB),
            t3(sc_.argmax_idx, DType::I32, 64, 24, UB),
        };
        const uint32_t s_ma[4] = {V_loc, uint32_t(step), dp_mk_flags, v_off};
        pm.add_tpc_grid(k_.markov_add_argmax, t_ma, s_ma, {24u * UB, 1, 1, 1, 1}, 0, 24,
                        1, wait_dp_mk, 2);
        DirectTpcTensor t_rd[7] = {
            t2(sc_.h_norm, DType::BF16, kDim, UB),
            t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
            t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, UB),
            t3(sc_.argmax_val, DType::F32, 64, 24, UB),
            t3(sc_.argmax_idx, DType::I32, 64, 24, UB),
            t1(sc_.markov_prev, DType::I32, UB),
            t2(sc_.tp4_ag_part, DType::F32, 64, UB),
        };
        const uint32_t s_rd[2] = {0u, 3u};
        pm.add_tpc_grid(k_.dfly_cand_lmhead, t_rd, s_rd, {UB, 1, 1, 1, 1}, 0, 24, 2, 24u, -1);
        pm.prepare();

        draft_markov_reduce[step] = std::make_unique<DirectPlan>(rt_);
        DirectTpcTensor t_r4[7] = {
            t2(sc_.h_norm, DType::BF16, kDim, UB),
            t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
            t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, UB),
            t3(sc_.tp4_ag_recv, DType::F32, 64, UB, 4u),
            t3(sc_.argmax_idx, DType::I32, 64, 24, UB),
            t1(sc_.markov_prev, DType::I32, UB),
            t1(sc_.dfly_out_toks, DType::I32, kBlockSize * UB),
        };
        const uint32_t s_r4[2] = {uint32_t(step), 4u};
        draft_markov_reduce[step]->add_tpc_grid(k_.dfly_cand_lmhead, t_r4, s_r4, {UB, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        draft_markov_reduce[step]->prepare();
    }

    draft_use_dyn_moe = true;
    draft_sh13_credits = sh13_cred;
    return true;
}

bool Dsv41Engine::prepare_dspark_draft_b32() {
    if (dspark_draft_b32_.built) return true;
    if (!use_tp4_dense_ || is_dp2_tp4() || dfly2_enabled_ || !dspark_enabled_) return false;
    // Fail-soft code-pool guard with cross-rank ShmCoord AND consensus so ranks NEVER diverge (1xB32 vs 2xB16 deadlock)!
    constexpr uint64_t kB32DraftNeed = 2560ull << 10;
    const bool pre_ok = (rt_.code_pool_used_bytes() + kB32DraftNeed <= CodePoolHysteresis::kTriggerBytes);
    if (!all_ranks_agree_and(pre_ok)) return false;
    const uint64_t cp_before = rt_.code_pool_used_bytes();
    const bool built_ok = build_tp4_big_draft_plans(32, 2, dspark_draft_b32_.draft_embed, dspark_draft_b32_.draft_layers,
                                                    dspark_draft_b32_.draft_post_attn, dspark_draft_b32_.draft_moe_gather,
                                                    dspark_draft_b32_.dyn_moe_set, dspark_draft_b32_.draft_dyn_moe_exec,
                                                    dspark_draft_b32_.draft_dyn_moe_exec_pipe, dspark_draft_b32_.draft_post_moe,
                                                    dspark_draft_b32_.draft_head_base, dspark_draft_b32_.draft_markov,
                                                    dspark_draft_b32_.draft_markov_reduce, dspark_draft_b32_.draft_use_dyn_moe,
                                                    dspark_draft_b32_.draft_sh13_credits);
    const bool post_ok = built_ok && (rt_.code_pool_used_bytes() <= CodePoolHysteresis::kHardLimitB);
    if (!all_ranks_agree_and(post_ok)) {
        dspark_draft_b32_.reset();
        return false;
    }
    dspark_draft_b32_.B_local = 32;
    dspark_draft_b32_.built = true;
    dspark_draft_b32_.cur_draft_slot_base = 0;
    dspark_draft_b32_.last_used_seq = ++dp_lru_clock_;
    if (cfg_.rank == 0) {
        const uint64_t cp_after = rt_.code_pool_used_bytes();
        std::printf("[dsv41][CODE_POOL] bucket=B32_draft phase=draft_all cb=-1 delta=%+.1f KiB (total=%.2f MiB / 85.00 MiB)\n",
                    double(int64_t(cp_after) - int64_t(cp_before)) / 1024.0,
                    double(cp_after) / double(1ull << 20));
    }
    return true;
}

void Dsv41Engine::ensure_dspark_dp_l21_seam(DsparkDpBucket& bk, int T_ver) {
    if (bk.l21_seam) return;
    bk.l21_seam = std::make_unique<DirectPlan>(rt_);
    SobTracker sob;
    const uint32_t UT = uint32_t(T_ver);
    const bool need_xnorm_f8 = use_fp8_wqa_ || use_fp8_wkv_;
    const bool hilo_qkv = layer_dense_hilo(21, kDenseHiloBitWqkv,
                                           use_hbm_fp8_dense_hilo_ && !(bk.B_local == 1 && c1_dense_1pass_ >= 1));
    const uint32_t hm_qkv = hilo_qkv ? 2u : 1u;
    if (need_xnorm_f8) {
        DirectTpcTensor t_fn[6] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t1(shared_w_->addr("l21.attn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.x_ffn_f8, DType::U8, kDim, hm_qkv * UT),
            t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
        };
        const uint32_t s_fn[2] = {f32_bits(kNormEps), hilo_qkv ? 1u : 0u};
        sob.add_tpc(*bk.l21_seam, k_.final_norm_f8_hilo, t_fn, s_fn, UT, /*is_final=*/true);
    } else {
        DirectTpcTensor t_fn[4] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t1(shared_w_->addr("l21.attn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
        };
        const uint32_t s_fn[1] = {f32_bits(kNormEps)};
        sob.add_tpc(*bk.l21_seam, k_.final_norm, t_fn, s_fn, UT, /*is_final=*/true);
    }
    bk.l21_seam->prepare();
}

void Dsv41Engine::ensure_dspark_dp_stoch_draft(DsparkDpBucket& bk) {
    if (bk.draft_stoch_built) return;
    const int B_local = bk.B_local;
    const char* bad_reason = nullptr;
    if (!dsv41_validate_batch_stoch_scratch(B_local, cfg_.max_slots, use_tp4_dense_, dfly2_enabled_,
                                            sc_.dfly_cand_ids, sc_.tp4_ag_part, sc_.tp4_ag_recv,
                                            k_.markov_sample_top192, &bad_reason)) {
        throw std::logic_error(std::string("dsv41: batch stochastic draft invariant violated: ") +
                               (bad_reason ? bad_reason : "unknown"));
    }
    ensure_code_pool_headroom(64ull << 10, dp_bucket_index(B_local), nullptr, -1, /*allow_pf=*/true);

    const uint32_t UB = uint32_t(B_local);
    const uint32_t UTD = uint32_t(kBlockSize * B_local);
    const uint32_t V_loc = uint32_t(tp4_vocab());
    const uint32_t v_off = uint32_t(tp4_vocab_off());
    const uint32_t dp_mk_flags = (bk.draft_fp8_head_used ? 2u : 0u) | 4u;  // bit 2 = Top-8/part (192 cands)
    const int varlen_min_b = use_tp4_dense_ ? 2 : 4;
    const bool emit_conf_head = (((use_mtp_varlen_ || smart_dyn_k_conf_) && B_local >= varlen_min_b) || mtp_conf_debug_) &&
                                (mtp2_conf_proj_addr_ != 0) && (k_.conf_head != 0);
    const MmeTemplate& tmpl_mk = use_tp4_dense_
        ? pick_verify_b_mme_checked(B_local, mme_markov_tp4_t1_, mme_markov_tp4_t2_, mme_markov_tp4_t4_, mme_markov_tp4_t8_, mme_markov_tp4_t16_)
        : pick_verify_b_mme_checked(B_local, mme_markov_t1_,     mme_markov_t2_,     mme_markov_t4_,     mme_markov_t8_,     mme_markov_t16_);
    const Dsv41BatchStochScratchSlice sl = dsv41_batch_stoch_scratch_slice(sc_.dfly_cand_ids, B_local);

    for (int step = 0; step < kBlockSize; ++step) {
        bk.draft_markov_stoch[step] = std::make_unique<DirectPlan>(rt_);
        auto& pm = *bk.draft_markov_stoch[step];
        const uint32_t c_me = std::min<uint32_t>(24u, 2u * UB);
        DirectTpcTensor t_me[3] = {
            t1(sc_.markov_prev, DType::I32, UB),
            t2(shared_w_->addr("mtp2.markov.embed"), DType::BF16, 256, kVocab),
            t2(sc_.markov_emb, DType::BF16, 256, UB),
        };
        pm.add_tpc_grid(k_.markov_embed, t_me, {}, {2u * UB, 1, 1, 1, 1}, 0, 24, -1, 0, 0);
        pm.add_mme(tmpl_mk, sc_.markov_emb, shared_w_->addr("mtp2.markov.head"), sc_.markov_bias, 0,
                   0, c_me, 1);
        uint32_t wait_dp_mk = tmpl_mk.signal_count;
        if (emit_conf_head) {
            DirectTpcTensor t_cf[5] = {
                t3(sc_.h, DType::BF16, kDim, 4, UTD),
                t2(sc_.pre_mix_a, DType::F32, 4, UTD),
                t2(sc_.markov_emb, DType::BF16, 256, UB),
                t1(mtp2_conf_proj_addr_, DType::BF16, kDim + 256),
                t3(sc_.mtp_conf, DType::F32, 64u, kBlockSize, UB),
            };
            const uint32_t s_cf[2] = {uint32_t(step), f32_bits(1.0f / mtp_conf_temp_[size_t(step)])};
            pm.add_tpc_grid(k_.conf_head, t_cf, s_cf, {UB, 1, 1, 1, 1}, 0, 24, 0, c_me, 1);
            wait_dp_mk += std::min<uint32_t>(24u, UB);
        }
        DirectTpcTensor t_ma[4] = {
            t3(sc_.logits, DType::F32, V_loc, kBlockSize, UB),
            t2(sc_.markov_bias, DType::F32, V_loc, UB),
            t3(sc_.argmax_val, DType::F32, 64, 24, UB),
            t3(sc_.argmax_idx, DType::I32, 64, 24, UB),
        };
        const uint32_t s_ma[4] = {V_loc, uint32_t(step), dp_mk_flags, v_off};
        pm.add_tpc_grid(k_.markov_add_argmax, t_ma, s_ma, {24u * UB, 1, 1, 1, 1}, 0, 24,
                        1, wait_dp_mk, 2);

        if (use_tp4_dense_) {
            // Stage A (TP4): pack per-rank Top-48 (16-lane DG0 val + DG1 id) -> sc_.tp4_ag_part[64, 3*UB]
            DirectTpcTensor t_ms[8] = {
                t3(sc_.argmax_val, DType::F32, 64, 24, UB),
                t3(sc_.argmax_idx, DType::I32, 64, 24, UB),
                t2(sl.params_addr, DType::F32, 64, UB),
                t1(sc_.markov_prev, DType::I32, UB),
                t2(sc_.tp4_ag_part, DType::I32, 64, 3u * UB),
                t3(sl.cand_prob_addr, DType::F32, kDsv41BatchStochTopK, kBlockSize, UB),
                t3(sl.cand_id_addr, DType::I32, kDsv41BatchStochTopK, kBlockSize, UB),
                t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
            };
            const uint32_t s_ms[1] = {dsv41_pack_markov_sample_step(step, kDsv41MarkovSampleModeTp4Pack, false)};
            pm.add_tpc_grid(k_.markov_sample_top192, t_ms, s_ms, {UB, 1, 1, 1, 1}, 0, 24, 2, 24u, -1);
            pm.prepare();

            // Stage B (TP4): after 4-rank AllGather [64, 3*UB, 4], parallel Top-192 softmax+sample+q_dist
            bk.draft_markov_stoch_reduce[step] = std::make_unique<DirectPlan>(rt_);
            DirectTpcTensor t_mr[8] = {
                t3(sc_.tp4_ag_recv, DType::F32, 64, 3u * UB, 4u),
                t3(sc_.argmax_idx, DType::I32, 64, 24, UB),
                t2(sl.params_addr, DType::F32, 64, UB),
                t1(sc_.markov_prev, DType::I32, UB),
                t1(sc_.dfly_out_toks, DType::I32, kBlockSize * UB),
                t3(sl.cand_prob_addr, DType::F32, kDsv41BatchStochTopK, kBlockSize, UB),
                t3(sl.cand_id_addr, DType::I32, kDsv41BatchStochTopK, kBlockSize, UB),
                t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
            };
            const uint32_t s_mr[1] = {dsv41_pack_markov_sample_step(step, kDsv41MarkovSampleModeBatchLin, true)};
            bk.draft_markov_stoch_reduce[step]->add_tpc_grid(k_.markov_sample_top192, t_mr, s_mr,
                                                             {UB, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            bk.draft_markov_stoch_reduce[step]->prepare();
        } else {
            // Single-rank DP: parallel Top-192 softmax + top_k/top_p + per-slot RNG + q_dist output
            DirectTpcTensor t_ms[8] = {
                t3(sc_.argmax_val, DType::F32, 64, 24, UB),
                t3(sc_.argmax_idx, DType::I32, 64, 24, UB),
                t2(sl.params_addr, DType::F32, 64, UB),
                t1(sc_.markov_prev, DType::I32, UB),
                t1(sc_.dfly_out_toks, DType::I32, kBlockSize * UB),
                t3(sl.cand_prob_addr, DType::F32, kDsv41BatchStochTopK, kBlockSize, UB),
                t3(sl.cand_id_addr, DType::I32, kDsv41BatchStochTopK, kBlockSize, UB),
                t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
            };
            const uint32_t s_ms[1] = {dsv41_pack_markov_sample_step(step, kDsv41MarkovSampleModeBatchLin, false)};
            pm.add_tpc_grid(k_.markov_sample_top192, t_ms, s_ms, {UB, 1, 1, 1, 1}, 0, 24, 2, 24u, -1);
            pm.prepare();
        }
    }
    bk.draft_stoch_built = true;
}

}  // namespace g2m
