// DSpark C1 single-stream indexer, wide-tree (N=8/N=12), and T12 plan builders.
#include "dsv41_internal.hpp"

namespace g2m {
using namespace dsv41_detail;

void Dsv41Engine::ensure_t6_mme_idx_plans() {
    auto& dc = dspark_c1_;
    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    const uint32_t c1_isc_st = dsv41_c1_idx_scores_stride(use_route3b_, sc_.idx_scores_stride, sc_.idx_scores_stride_dp);
    const bool c1_r3b_pair128 = dsv41_c1_r3b_pair128(use_route3b_, use_route1c_, sc_.idx_scores_stride_dp);
    for (int l = 0; l < 40; ++l) {
        const int ii = index_source_ordinal(l);
        if (ii < 0 || dc.idx_mme_t6_4096[ii]) continue;
        // Layers 24/28/32/36 (ii=4..7) have identical kv_owner=3 and ratio=1 as L20 (ii=3): zero-patch static reuse!
        if (ii >= 4 && dc.idx_mme_t6_4096[3]) {
            dc.idx_mme_t6_4096[ii] = dc.idx_mme_t6_4096[3];
            continue;
        }
        dc.idx_mme_t6_4096[ii] = std::make_shared<DirectPlan>(rt_);
        auto& pl = *dc.idx_mme_t6_4096[ii];
        SobTracker sob;
        const uint64_t s_d = align256(rt_.sram_base());
        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
        const int ratio = Dsv41KvCache::compress_ratio(l);
        if (use_route1c_ && r1c_pool_ && k_.indexer_mme_reduce_f8_r1c != 0) {
            pl.add_mme(mme_d_idx_dot_f8_bf16_t6_4096_, sc_.iq_f8, r1c_dummy_page_, s_d, 0,
                       -1, 0u, sob.next_sob, {-1, 0, -1, -1});
            const int sm = sob.next_sob++;
            DirectTpcTensor tr[6] = {
                t3(s_d, DType::BF16, 4096u, kIdxHeads, kVerifyK),
                t2(sc_.iw_eff, DType::F32, kIdxHeads, kVerifyK),
                t1(sc_.pos_buf, DType::I32, 64u),
                t2(sc_.idx_scores, DType::F32, c1_isc_st, kVerifyK),
                t1(r1c_dummy_page_ + kR1cDataB, DType::F32, 8192u),
                t_idx_pt(kv_, kv_owner, sc_.pos_buf),
            };
            const uint32_t sr[4] = {0u, 0u, uint32_t(ratio), 0u};
            const int ttr[6] = {-1, -1, kTagPosBuf, -1, 1, kv_.paged_idx ? 2 : -1};
            const int st_r4k[4] = {-1, -1, -1, 66};
            sob.add_tpc_into(pl, k_.indexer_mme_reduce_f8_r1c, tr, sr, 32u * uint32_t(kVerifyK),
                             sm, mme_d_idx_dot_f8_bf16_t6_4096_.signal_count, -1, 24, ttr, st_r4k);
        } else {
            const uint64_t ik_mme_owner = kv_.index_mirror
                                              ? kv_.idx_mirror_slice(kv_owner)
                                              : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
            sob.add_mme(pl, mme_d_idx_dot_t6_4096_, sc_.iq, ik_mme_owner, s_d);
            DirectTpcTensor tr[5] = {
                t3(s_d, DType::F32, 4096u, kIdxHeads, kVerifyK),
                t2(sc_.iw, DType::F32, kIdxHeads, kVerifyK),
                t1(sc_.pos_buf, DType::I32, 64u),
                t2(sc_.cand_cnt, DType::I32, 64u, kVerifyK),
                t2(sc_.idx_scores, DType::F32, c1_isc_st, kVerifyK),
            };
            const uint32_t sr[5] = {0u, 0u, uint32_t(ratio), 0u, 0u};
            const int tt_tr[5] = {-1, -1, kTagPosBuf, -1, -1};
            sob.add_tpc(pl, k_.indexer_mme_reduce, tr, sr, 64u * uint32_t(kVerifyK), /*is_final=*/true, -2, 0, 24, tt_tr);
        }
        if (rt_.device_tick_enabled()) pl.set_prof_tag(use_route1c_ ? "idx_mme_4k_r1c_L" + std::to_string(l) : "idx_mme_4k_L" + std::to_string(l));
        pl.prepare();
    }
    if (!dc.idx_mme_t6_64k[0]) {
        // Double-buffered patched T=6 16x8192 (128K!) parity-isolated ZERO-BUBBLE Direct MME Indexer plans (1..16 tiles)!
        // 12.0 MiB SRAM (6.0 MiB BF16 under Route 1C), 30 SOBs (<64), 748 monitors (<=1413).
        // Route 1C tags: addr 0..15 = r1c_f8[ti], 16..31 = r1c_ksc[ti], 32 = idx_pt, srf 0..15 = k_base[ti], srf 16 = ratio, srf 66 = route3b flags.
        // MXFP4 tags:    addr 0..15 = ik_tile[0..15], srf 0..15 = k_base[0..15], srf 16 = ratio, srf 66 = route3b flags.
        for (int bi = 0; bi < 2; ++bi) {
            dc.idx_mme_t6_64k[bi] = std::make_unique<DirectPlan>(rt_);
            auto& pl = *dc.idx_mme_t6_64k[bi];
            SobTracker sob;
            const uint64_t s_d0 = align256(rt_.sram_base());
            const uint64_t d_elem = use_route1c_ ? 2ull : 4ull;
            const uint64_t s_d1 = align256(s_d0 + uint64_t(kVerifyK) * kIdxHeads * 8192ull * d_elem);
            const uint64_t s_d[2] = {s_d0, s_d1};
            int s_m[16], s_r[14];
            uint32_t c_m[16], c_r[14];
            for (int ti = 0; ti < 16; ++ti) {
                const int buf = ti & 1;
                const int f_buf = (buf == 0) ? 3 : 2;
                s_m[ti] = sob.next_sob++;
                pl.set_opt_id(ti);
                if (use_route1c_ && r1c_pool_ && k_.indexer_mme_reduce_f8_r1c != 0) {
                    pl.add_mme(mme_d_idx_dot_f8_bf16_t6_8192_, sc_.iq_f8, r1c_dummy_page_, s_d[buf], 0,
                               (ti < 2) ? -1 : s_r[ti - 2], (ti < 2) ? 0u : c_r[ti - 2], s_m[ti], {-1, ti, -1, -1}, f_buf);
                    c_m[ti] = mme_d_idx_dot_f8_bf16_t6_8192_.signal_count;

                    DirectTpcTensor tr[6] = {
                        t3(s_d[buf], DType::BF16, 8192u, kIdxHeads, kVerifyK),
                        t2(sc_.iw_eff, DType::F32, kIdxHeads, kVerifyK),
                        t1(sc_.pos_buf, DType::I32, 64u),
                        t2(sc_.idx_scores, DType::F32, c1_isc_st, kVerifyK),
                        t1(r1c_dummy_page_ + kR1cDataB, DType::F32, 8192u),
                        t_idx_pt(kv_, 3, sc_.pos_buf),
                    };
                    const uint32_t sr[4] = {0u, uint32_t(ti * 8192), 1u, 0u};
                    const int tt_tr[6] = {-1, -1, kTagPosBuf, -1, 16 + ti, kv_.paged_idx ? 32 : -1};
                    const int st[4] = {-1, ti, 16, 66};
                    if (ti < 14) {
                        s_r[ti] = sob.next_sob++;
                        pl.set_opt_id(16 + ti);
                        c_r[ti] = sob.add_tpc_into(pl, k_.indexer_mme_reduce_f8_r1c, tr, sr, 64u * uint32_t(kVerifyK),
                                                   s_m[ti], c_m[ti], s_r[ti], 24, tt_tr, st, f_buf);
                        pl.set_opt_id(32 + ti);
                        sob.add_tpc_into(pl, k_.indexer_mme_reduce_f8_r1c, tr, sr, 64u * uint32_t(kVerifyK),
                                         s_m[ti], c_m[ti], -1, 24, tt_tr, st, f_buf);
                    } else {
                        pl.set_opt_id(ti);
                        sob.add_tpc_into(pl, k_.indexer_mme_reduce_f8_r1c, tr, sr, 64u * uint32_t(kVerifyK),
                                         s_m[ti], c_m[ti], -1, 24, tt_tr, st, f_buf);
                    }
                } else {
                    const uint64_t ik_mme_3 = kv_.index_mirror
                                                  ? kv_.idx_mirror(3)
                                                  : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(3, 0));
                    pl.add_mme(mme_d_idx_dot_t6_8192_, sc_.iq, ik_mme_3, s_d[buf], 0,
                               (ti < 2) ? -1 : s_r[ti - 2], (ti < 2) ? 0u : c_r[ti - 2], s_m[ti], {-1, ti, -1, -1}, f_buf);
                    c_m[ti] = mme_d_idx_dot_t6_8192_.signal_count;

                    DirectTpcTensor tr[5] = {
                        t3(s_d[buf], DType::F32, 8192u, kIdxHeads, kVerifyK),
                        t2(sc_.iw, DType::F32, kIdxHeads, kVerifyK),
                        t1(sc_.pos_buf, DType::I32, 64u),
                        t2(sc_.cand_cnt, DType::I32, 64u, kVerifyK),
                        t2(sc_.idx_scores, DType::F32, c1_isc_st, kVerifyK),
                    };
                    const uint32_t def_r3b = c1_r3b_pair128 ? 0x400u : 0u;
                    const uint32_t sr[5] = {0u, uint32_t(ti * 8192), 1u, 0u, def_r3b};
                    const int tt_tr[5] = {-1, -1, kTagPosBuf, -1, -1};
                    const int st[5] = {-1, ti, 16, -1, 66};
                    const uint32_t red_grid = (c1_r3b_pair128 ? 64u : 128u) * uint32_t(kVerifyK);
                    if (ti < 14) {
                        s_r[ti] = sob.next_sob++;
                        pl.set_opt_id(16 + ti);
                        c_r[ti] = sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, red_grid,
                                                   s_m[ti], c_m[ti], s_r[ti], 24, tt_tr, st, f_buf);
                        pl.set_opt_id(32 + ti);
                        sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, red_grid,
                                         s_m[ti], c_m[ti], -1, 24, tt_tr, st, f_buf);
                    } else {
                        pl.set_opt_id(ti);
                        sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, red_grid,
                                         s_m[ti], c_m[ti], -1, 24, tt_tr, st, f_buf);
                    }
                }
            }
            pl.set_opt_id(-1);
            if (rt_.device_tick_enabled()) pl.set_prof_tag((use_route1c_ ? "idx_mme_64k_r1c_s" : "idx_mme_64k_s") + std::to_string(bi));
            pl.prepare();
        }
        // Double-buffered T=6 24-TPC exact tail scorer for rem <= 512 keys (tags: addr 0 = ik_cache, srf 0 = ratio, srf 2 = j_start<<2)
        for (int bi = 0; bi < 2; ++bi) {
            dc.idx_tail_t6[bi] = std::make_unique<DirectPlan>(rt_);
            auto& pl = *dc.idx_tail_t6[bi];
            const uint64_t ik_tail_def = kv_.index_mirror
                                             ? kv_.idx_mirror(3)
                                             : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(3, 0));
            DirectTpcTensor t_isc[7] = {
                t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, kVerifyK),
                t3(ik_tail_def, DType::BF16, kIdxDim, uint32_t(kv_.stream_idx_mirror ? kv_.idx_mirror_cap : kv_.max_cmp_r1), 1u),
                t2(sc_.iw, DType::F32, kIdxHeads, kVerifyK),
                t1(sc_.pos_buf, DType::I32, 64u),
                t2(sc_.cand_blocks, DType::I32, 2048u, kVerifyK),
                t2(sc_.cand_cnt, DType::I32, 64u, kVerifyK),
                t2(sc_.idx_scores, DType::F32, c1_isc_st, kVerifyK),
            };
            const uint32_t s_isc[3] = {1u, 0u, 0u};
            const int tt[7] = {-1, 0, -1, kTagPosBuf, -1, -1, -1};
            const int st[3] = {0, -1, 2};
            pl.add_tpc_grid(k_.indexer_score, t_isc, s_isc, {24u * uint32_t(kVerifyK), 1, 1, 1, 1},
                            0, 24, -1, 0, -1, 0xa, tt, 0, st);
            if (rt_.device_tick_enabled()) pl.set_prof_tag("idx_tail_s" + std::to_string(bi));
            pl.prepare();
        }
        // Shared T=6 streaming 64K-segment Top-K plans (double-buffered, ~5 KiB code_pool each; srf tag 0=ratio, 1=cand_mode|0x200|(seg<<16))
        if (use_pf_stream_idx_) {
            for (int slot = 0; slot < 2; ++slot) {
                dc.idx_topk_stream_t6[slot] = std::make_unique<DirectPlan>(rt_);
                auto& pl = *dc.idx_topk_stream_t6[slot];
                SobTracker sob;
                DirectTpcTensor t_p1[8] = {
                    t2(sc_.idx_scores, DType::F32, c1_isc_st, kVerifyK),
                    t1(sc_.pos_buf, DType::I32, 64u),
                    t2(sc_.cand_blocks, DType::I32, 2048u, kVerifyK),
                    t2(sc_.cand_cnt, DType::I32, 64u, kVerifyK),
                    t2(sc_.cand_bmax, DType::F32, sc_.cand_bmax_stride, kVerifyK),
                    t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, kVerifyK),
                    t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, kVerifyK),
                    t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, kVerifyK),
                };
                const uint32_t s_p1_0[6] = {1u, 0u, 0x200u, uint32_t(kIdxTopK), 2048u, 0u};
                const uint32_t s_p1_1[6] = {1u, 0u, 0x200u, uint32_t(kIdxTopK), 2048u, 1u};
                const int tt_p1[8] = {-1, kTagPosBuf, -1, -1, -1, -1, -1, -1};
                const int st_p1[6] = {0, -1, 1, -1, -1, -1};
                sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_0, 24u * uint32_t(kVerifyK), false, -2, 0, 24, tt_p1, st_p1);
                sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_1, 24u * uint32_t(kVerifyK), false, -2, 0, 24, tt_p1, st_p1);
                DirectTpcTensor t_p2[10] = {
                    t1(sc_.pos_buf, DType::I32, 64u),
                    t2(sc_.cand_blocks, DType::I32, 2048u, kVerifyK),
                    t2(sc_.cand_cnt, DType::I32, 64u, kVerifyK),
                    t2(sc_.cand_bmax, DType::F32, sc_.cand_bmax_stride, kVerifyK),
                    t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, kVerifyK),
                    t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, kVerifyK),
                    t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, kVerifyK),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, kVerifyK),
                    t2(sc_.stream_topk_val, DType::F32, kIdxTopK, kVerifyK),
                    t2(sc_.stream_cand_val, DType::F32, 2048u, kVerifyK),
                };
                const int tt_p2[10] = {kTagPosBuf, -1, -1, -1, -1, -1, -1, -1, -1, -1};
                sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_0, kVerifyK, false, -2, 0, 24, tt_p2, st_p1);
                sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_1, kVerifyK, true, -2, 0, 24, tt_p2, st_p1);
                if (rt_.device_tick_enabled()) pl.set_prof_tag("idx_topk_strm_s" + std::to_string(slot));
                pl.prepare();
            }
        }
        // Zero-patch T=6 pruned Direct MME Indexer (L24..36 >16K, always kv_owner=3!).
        // Route 1C FP8 branch: 18.38 MiB SRAM (2 MiB/tok FP8 K + 64 KiB/tok F32 ksc + 0.5 MiB/half BF16 D),
        // packs directly from 32-bit-AGU-safe MXFP4 idx_pool -> FP8_143 MME -> 128-wide BF16 reduce!
        dc.idx_mme_t6_pruned = std::make_unique<DirectPlan>(rt_);
        {
            auto& pl = *dc.idx_mme_t6_pruned;
            SobTracker sob;
            const bool pruned_r1c = use_route1c_ && kv_.compact_idx &&
                                    (k_.indexer_pack_cand_k_f4_f8 != 0) && (k_.iq_to_f8 != 0) &&
                                    (k_.indexer_mme_reduce_f8_bf16 != 0) &&
                                    (mme_d_idx_dot_f8_bf16_t1_8192_.signal_count > 0);
            if (pruned_r1c) {
                const uint64_t k_sz = align256(16384ull * kIdxDim);          // 2.0 MiB / tok (FP8)
                const uint64_t ksc_sz = align256(16384ull * 4ull);           // 64 KiB / tok (F32, contiguous [16384, T])
                const uint64_t d_sz = align256(32ull * 8192ull * 2ull);      // 0.5 MiB / half (BF16)
                uint64_t sp = align256(rt_.sram_base());
                uint64_t s_k[kVerifyK], s_ksc_base = 0, s_d[kVerifyK][2];
                for (int t = 0; t < kVerifyK; ++t) { s_k[t] = sp; sp += k_sz; }
                s_ksc_base = sp;
                sp += uint64_t(kVerifyK) * ksc_sz;
                for (int t = 0; t < kVerifyK; ++t) { s_d[t][0] = sp; sp += d_sz; s_d[t][1] = sp; sp += d_sz; }
                const int s_iq = sob.next_sob++;
                const IqToF8OutDims iq_out = dsv41_iq_to_f8_out_dims(uint32_t(kIdxDim), uint32_t(kIdxHeads));
                validate_iq_to_f8_out_shape(iq_out.dim0, iq_out.dim1, uint32_t(kIdxDim), uint32_t(kIdxHeads));
                DirectTpcTensor tiq[4] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, kVerifyK),
                    t2(sc_.iw, DType::F32, kIdxHeads, kVerifyK),
                    t3(sc_.iq_f8, DType::U8, iq_out.dim0, iq_out.dim1, kVerifyK),
                    t2(sc_.iw_eff, DType::F32, kIdxHeads, kVerifyK),
                };
                const uint32_t c_iq = sob.add_tpc_into(pl, k_.iq_to_f8, tiq, {}, uint32_t(kVerifyK), -1, 0u, s_iq, 24);
                const uint64_t iq_f8_tok_bytes = uint64_t(kIdxHeads) * kIdxDim;
                const uint32_t cm = mme_d_idx_dot_f8_bf16_t1_8192_.signal_count;
                const int s_m_all = sob.next_sob++;
                for (int t = 0; t < kVerifyK; ++t) {
                    const int s_pk = sob.next_sob++;
                    const uint32_t spk_v2[4] = {uint32_t(t), 1u, 2u,
                                                kv_.paged_idx ? slot_fold_const(0) : kSlotFoldLegacy};
                    DirectTpcTensor tpk[8] = {
                        t_idx_data_quad(kv_, 3, 0, 1u),
                        t_idx_sc_quad(kv_, 3, 0, 1u),
                        t2(sc_.cand_blocks, DType::I32, 2048u, kVerifyK),
                        t2(sc_.cand_cnt, DType::I32, 64u, kVerifyK),
                        t1(sc_.pos_buf, DType::I32, 64u),
                        t2(s_k[t], DType::U8, 256u, 8192u),
                        t1(s_ksc_base + uint64_t(t) * ksc_sz, DType::F32, 16384u),
                        t_idx_pt(kv_, 3, sc_.pos_buf),
                    };
                    const int tt_tpk8[8] = {-1, -1, -1, -1, kTagPosBuf, -1, -1, -1};
                    const uint32_t c_pk = sob.add_tpc_into(
                        pl, k_.indexer_pack_cand_k_f4_f8, tpk, spk_v2, 24u,
                        (t == 0) ? s_iq : -1, (t == 0) ? c_iq : 0u, s_pk, 24, tt_tpk8);
                    const uint64_t iq_t = sc_.iq_f8 + uint64_t(t) * iq_f8_tok_bytes;
                    pl.add_mme(mme_d_idx_dot_f8_bf16_t1_8192_, iq_t, s_k[t], s_d[t][0], 0, s_pk, c_pk, s_m_all);
                    pl.add_mme(mme_d_idx_dot_f8_bf16_t1_8192_, iq_t, s_k[t] + 8192ull * kIdxDim, s_d[t][1], 0, -1, 0u, s_m_all);
                }
                DirectTpcTensor tr[6] = {
                    t3(s_d[0][0], DType::BF16, 8192u, kIdxHeads, uint32_t(2 * kVerifyK)),
                    t2(sc_.iw_eff, DType::F32, kIdxHeads, kVerifyK),
                    t1(sc_.pos_buf, DType::I32, 64u),
                    t2(sc_.cand_cnt, DType::I32, 64u, kVerifyK),
                    t2(sc_.idx_scores, DType::F32, c1_isc_st, kVerifyK),
                    t2(s_ksc_base, DType::F32, 16384u, kVerifyK),
                };
                const uint32_t sr[5] = {0u, 0u, 1u, 0u, 2u | 0x100u};
                const int tt_tr[6] = {-1, -1, kTagPosBuf, -1, -1, -1};
                sob.add_tpc_into(pl, k_.indexer_mme_reduce_f8_bf16, tr, sr, 64u * uint32_t(2 * kVerifyK),
                                 s_m_all, cm * uint32_t(2 * kVerifyK), -1, 24, tt_tr);
                if (rt_.device_tick_enabled()) pl.set_prof_tag("idx_mme_pruned_r1c");
            } else {
                const uint64_t k_sz = align256(16384ull * kIdxDim * 2ull);  // 4.0 MiB / tok
                const uint64_t d_sz = align256(32ull * 8192ull * 4ull);     // 1.0 MiB / half
                uint64_t sp = align256(rt_.sram_base());
                uint64_t s_k[kVerifyK], s_d[kVerifyK][2];
                for (int t = 0; t < kVerifyK; ++t) { s_k[t] = sp; sp += k_sz; }
                for (int t = 0; t < kVerifyK; ++t) { s_d[t][0] = sp; sp += d_sz; s_d[t][1] = sp; sp += d_sz; }
                const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
                const uint32_t cm = mme_d_idx_dot_t1_8192_.signal_count;
                const int s_m_all = sob.next_sob++;
                for (int t = 0; t < kVerifyK; ++t) {
                    const int s_pk = sob.next_sob++;
                    uint32_t c_pk = 0u;
                    const uint32_t spk[3] = {uint32_t(t), 1u, 2u /*bit1=allow_unpruned_id for 16384 straddle*/};
                    const uint32_t spk_v2[4] = {uint32_t(t), 1u, 2u,
                                                kv_.paged_idx ? slot_fold_const(0) : kSlotFoldLegacy};
                    if (kv_.compact_idx) {
                        DirectTpcTensor tpk[7] = {
                            t_idx_data_quad(kv_, 3, 0, 1u),
                            t_idx_sc_quad(kv_, 3, 0, 1u),
                            t2(sc_.cand_blocks, DType::I32, 2048u, kVerifyK),
                            t2(sc_.cand_cnt, DType::I32, 64u, kVerifyK),
                            t1(sc_.pos_buf, DType::I32, 64u),
                            t2(s_k[t], DType::BF16, kIdxDim, 16384u),
                            t_idx_pt(kv_, 3, sc_.pos_buf),
                        };
                        const int tt_tpk7[7] = {-1, -1, -1, -1, kTagPosBuf, -1, -1};
                        c_pk = sob.add_tpc_into(pl, k_.indexer_pack_cand_k_f4, tpk, spk_v2, 24u, -1, 0u, s_pk, 24, tt_tpk7);
                    } else {
                        DirectTpcTensor tpk[5] = {
                            t3(kv_.idx_addr(3, 0), DType::BF16, kIdxDim, uint32_t(kv_.max_cmp_r1), 1u),
                            t2(sc_.cand_blocks, DType::I32, 2048u, kVerifyK),
                            t2(sc_.cand_cnt, DType::I32, 64u, kVerifyK),
                            t1(sc_.pos_buf, DType::I32, 64u),
                            t2(s_k[t], DType::BF16, kIdxDim, 16384u),
                        };
                        const int tt_tpk5[5] = {-1, -1, -1, kTagPosBuf, -1};
                        c_pk = sob.add_tpc_into(pl, k_.indexer_pack_cand_k, tpk, spk, 24u, -1, 0u, s_pk, 24, tt_tpk5);
                    }

                    const uint64_t iq_t = sc_.iq + uint64_t(t) * iq_tok_bytes;
                    pl.add_mme(mme_d_idx_dot_t1_8192_, iq_t, s_k[t], s_d[t][0], 0, s_pk, c_pk, s_m_all);
                    pl.add_mme(mme_d_idx_dot_t1_8192_, iq_t, s_k[t] + 8192ull * kIdxDim * 2ull, s_d[t][1], 0, -1, 0u, s_m_all);
                }
                DirectTpcTensor tr[5] = {
                    t3(s_d[0][0], DType::F32, 8192u, kIdxHeads, uint32_t(2 * kVerifyK)),
                    t2(sc_.iw, DType::F32, kIdxHeads, kVerifyK),
                    t1(sc_.pos_buf, DType::I32, 64u),
                    t2(sc_.cand_cnt, DType::I32, 64u, kVerifyK),
                    t2(sc_.idx_scores, DType::F32, c1_isc_st, kVerifyK),
                };
                const uint32_t sr[5] = {0u, 0u, 1u, 0u, 2u | 0x100u /*is_pruned=2 fused + allow_unpruned_id*/};
                const int tt_tr[5] = {-1, -1, kTagPosBuf, -1, -1};
                sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, 128u * uint32_t(2 * kVerifyK),
                                 s_m_all, cm * uint32_t(2 * kVerifyK), -1, 24, tt_tr);
                if (rt_.device_tick_enabled()) pl.set_prof_tag("idx_mme_pruned");
            }
            pl.prepare();
        }
    }
}

void Dsv41Engine::ensure_dspark_c1_ctx(int ctx_bucket) {
    auto& dc = dspark_c1_;
    if (dc.ctx_built[ctx_bucket]) return;
    if (is_dp2_tp4() && dp_rank_ == 1) {
        dc.ctx_built[ctx_bucket] = true;
        return;
    }
    const uint64_t ctx_need = (ctx_bucket == 3) ? (9216ull << 10) : (4864ull << 10);
    ensure_code_pool_headroom(ctx_need, -1, nullptr, ctx_bucket, /*allow_pf=*/true);
    const uint64_t cp_before = rt_.code_pool_used_bytes();
    const bool use_t6_mme_idx = (ctx_bucket == 3) && use_hbm_bf16_dense_ &&
                                (rt_.sram_usable() >= (45ull << 20)) && (kv_.max_cmp_r2 >= 8192) &&
                                (!kv_.compact_idx || kv_.index_mirror);
    if (use_t6_mme_idx) ensure_t6_mme_idx_plans();
    const bool inc_moe = !dc.use_sram_moe;
    const bool sram_prep = dc.use_sram_moe && !dc.use_zero_bounce;
    const bool c1_mega_seam_b = use_c1_mega_mhc_ && use_hbm_bf16_dense_ && (use_hbm_fp8_dense_ || use_tp4_dense_) &&
                                use_p4_fused_path_;
    const int c1_sram_l0 = c1_zb_sram_start();
    const bool use_solo = kv_.has_solo_region();
    // W7.0 FG3b + Wave 3A: DB-fold B1_c1 cb=3 non-idx verify_pre on BOTH 4c Track C TP4 AND DP8xEP8/DP4xEP4!
    // Reclaims ~6.2-7.0 MiB on 8c Option A (78.02 -> ~70 MiB < 72 MiB!) and ~6.0 MiB on 4c DP4xEP4!
    const bool sym_dense_varies = use_sym_dense_hilo_ && (dense_hilo_var_bits_ != 0u);
    const bool use_c1_pre_db_tp4 = (ctx_bucket == 3) && dc.use_zero_bounce && use_tp4_dense_ && kv_.host_offload &&
                                   !is_dp2_tp4() && use_hbm_bf16_dense_ && use_p4_fused_path_ &&
                                   (rt_.sram_usable() >= (45ull << 20)) && kv_.compact_cmp && (tp4_woa_grps() == 2) &&
                                   !dfly2_enabled_;
    const bool ep8_zb_hbm_all = (c1_sram_l0 >= 40) && (hbm_fp8_layers_ >= 40);
    int r2_sram_tmpl_l = -1;
    if (!ep8_zb_hbm_all) {
        for (int cand_l = std::max(3, c1_sram_l0); cand_l <= 19; ++cand_l) {
            if (verify_pre_db_layer_eligible(cand_l, Dsv41KvCache::kv_src_slot(cand_l),
                                             index_source_ordinal(cand_l) >= 0)) {
                r2_sram_tmpl_l = cand_l;
                break;
            }
        }
    }
    const bool ep8_zb_sram_tail = (r2_sram_tmpl_l >= 0);
    const bool use_c1_pre_db_ep8 = (ctx_bucket == 3) && dc.use_zero_bounce && !use_tp4_dense_ &&
                                   use_hbm_bf16_dense_ && use_hbm_fp8_dense_ && use_p4_fused_path_ &&
                                   (rt_.sram_usable() >= (45ull << 20)) && kv_.compact_cmp && (tp4_woa_grps() == 8) &&
                                   !dfly2_enabled_ && !sym_dense_varies && (ep8_zb_hbm_all || ep8_zb_sram_tail);
    const bool use_c1_pre_db = use_c1_pre_db_tp4 || use_c1_pre_db_ep8;
    const bool use_c1_idx_db = use_c1_pre_db_tp4 && use_t6_mme_idx;
    if (use_c1_pre_db) {
        const bool db_fuse_pm = dc.c1_fuse_pm_pre && c1_mega_seam_b;
        const int zb_db_mode = use_c1_pre_db_ep8 ? (ep8_zb_hbm_all ? 1 : 2) : 0;
        const int r2_tmpl_l = (use_c1_pre_db_ep8 && !ep8_zb_hbm_all) ? r2_sram_tmpl_l : 3;
        const int r1_tmpl_l = 21;
        for (int db = 0; db < 2; ++db) {
            dc.verify_pre_r2_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*dc.verify_pre_r2_db[db], /*l=*/r2_tmpl_l, /*B_local=*/1, inc_moe, ctx_bucket, 0,
                                  /*pack_fp8_ag=*/false, /*include_c1_sram_prep=*/sram_prep, zb_db_mode, c1_mega_seam_b,
                                  false, use_solo, /*pre_db_patch=*/true, 0, db_fuse_pm);
            if (rt_.device_tick_enabled()) dc.verify_pre_r2_db[db]->set_prof_tag("c1_pre_r2_db" + std::to_string(db));
            dc.verify_pre_r2_db[db]->prepare();

            dc.verify_pre_r1_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*dc.verify_pre_r1_db[db], /*l=*/r1_tmpl_l, /*B_local=*/1, inc_moe, ctx_bucket, 0,
                                  /*pack_fp8_ag=*/false, /*include_c1_sram_prep=*/sram_prep, zb_db_mode, c1_mega_seam_b,
                                  false, use_solo, /*pre_db_patch=*/true, 0, db_fuse_pm);
            if (rt_.device_tick_enabled()) dc.verify_pre_r1_db[db]->set_prof_tag("c1_pre_r1_db" + std::to_string(db));
            dc.verify_pre_r1_db[db]->prepare();
        }
    }
    if (use_c1_idx_db) {
        const bool db_fuse_pm = dc.c1_fuse_pm_pre && c1_mega_seam_b;
        for (int db = 0; db < 2; ++db) {
            dc.verify_pre_idx_a_r1_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*dc.verify_pre_idx_a_r1_db[db], /*l=*/24, /*B_local=*/1, /*include_c1_moe=*/false,
                                  ctx_bucket, /*idx_split=*/1, false, false, 0, c1_mega_seam_b, false, use_solo,
                                  /*pre_db_patch=*/true, 0, db_fuse_pm);
            if (rt_.device_tick_enabled()) dc.verify_pre_idx_a_r1_db[db]->set_prof_tag("c1_idx_a_r1_db" + std::to_string(db));
            dc.verify_pre_idx_a_r1_db[db]->prepare();

            dc.verify_pre_idx_b_r2_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*dc.verify_pre_idx_b_r2_db[db], /*l=*/2, /*B_local=*/1, inc_moe, ctx_bucket,
                                  /*idx_split=*/4, false, sram_prep, 0, false, false, use_solo,
                                  /*pre_db_patch=*/true);
            if (rt_.device_tick_enabled()) dc.verify_pre_idx_b_r2_db[db]->set_prof_tag("c1_idx_b_r2_db" + std::to_string(db));
            dc.verify_pre_idx_b_r2_db[db]->prepare();

            dc.verify_pre_idx_b_r1_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*dc.verify_pre_idx_b_r1_db[db], /*l=*/20, /*B_local=*/1, inc_moe, ctx_bucket,
                                  /*idx_split=*/4, false, sram_prep, 0, false, false, use_solo,
                                  /*pre_db_patch=*/true);
            if (rt_.device_tick_enabled()) dc.verify_pre_idx_b_r1_db[db]->set_prof_tag("c1_idx_b_r1_db" + std::to_string(db));
            dc.verify_pre_idx_b_r1_db[db]->prepare();
        }
    }
    for (int l = 0; l < 40; ++l) {
        const int zb_mode = dc.use_zero_bounce ? ((l < c1_sram_l0) ? 1 : 2) : 0;
        const bool skip_pre_norm = c1_mega_seam_b && (l > 0) && (l != 1) && (l != 14);
        const bool fuse_pm = dc.c1_fuse_pm_pre && skip_pre_norm;
        const int ii_raw = (ctx_bucket == 3) ? index_source_ordinal(l) : -1;
        const bool is_special_idx = (ii_raw >= 0) || (dfly2_enabled_ && (l == 28 || l == 32 || l == 36));
        if (ii_raw >= 0 && (use_t6_mme_idx || kv_.host_offload)) {
            if (use_t6_mme_idx && !(use_c1_idx_db && ii_raw >= 4)) {
                dc.verify_pre_idx_a[ii_raw] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_pre(*dc.verify_pre_idx_a[ii_raw], l, /*B_local=*/1, /*include_c1_moe=*/false,
                                      ctx_bucket, /*idx_split=*/1, false, false, 0, skip_pre_norm, false, use_solo,
                                      false, 0, fuse_pm);
                if (rt_.device_tick_enabled()) dc.verify_pre_idx_a[ii_raw]->set_prof_tag("c1_pre_idx_a_L" + std::to_string(l));
                dc.verify_pre_idx_a[ii_raw]->prepare();
            }
            if (kv_.host_offload) {
                const int topk_sp = use_t6_mme_idx ? 5 : 3;
                const bool share_topk = use_t6_mme_idx && !dfly2_enabled_ && (ii_raw != 0 && ii_raw != 3 && ii_raw != 4);
                if (share_topk) {
                    dc.verify_pre_idx_topk[ii_raw] = dc.verify_pre_idx_topk[(ii_raw < 3) ? 0 : 4];
                } else {
                    dc.verify_pre_idx_topk[ii_raw] = std::make_shared<DirectPlan>(rt_);
                    emit_verify_layer_pre(*dc.verify_pre_idx_topk[ii_raw], l, /*B_local=*/1, /*include_c1_moe=*/false,
                                          ctx_bucket, /*idx_split=*/topk_sp, false, false, 0, false, false, use_solo);
                    if (rt_.device_tick_enabled()) dc.verify_pre_idx_topk[ii_raw]->set_prof_tag("c1_pre_idx_topk_L" + std::to_string(l));
                    dc.verify_pre_idx_topk[ii_raw]->prepare();
                }

                if (!use_c1_idx_db) {
                    dc.verify_pre_idx_b[ii_raw] = std::make_unique<DirectPlan>(rt_);
                    emit_verify_layer_pre(*dc.verify_pre_idx_b[ii_raw], l, /*B_local=*/1, inc_moe, ctx_bucket,
                                          /*idx_split=*/4, /*pack_fp8_ag=*/false, /*include_c1_sram_prep=*/sram_prep,
                                          zb_mode, false, false, use_solo);
                    if (rt_.device_tick_enabled()) dc.verify_pre_idx_b[ii_raw]->set_prof_tag("c1_pre_idx_b_L" + std::to_string(l));
                    dc.verify_pre_idx_b[ii_raw]->prepare();
                }
            } else {
                dc.verify_pre_idx_b[ii_raw] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_pre(*dc.verify_pre_idx_b[ii_raw], l, /*B_local=*/1, inc_moe, ctx_bucket,
                                      /*idx_split=*/2, /*pack_fp8_ag=*/false, /*include_c1_sram_prep=*/sram_prep,
                                      zb_mode, false, false, use_solo);
                if (rt_.device_tick_enabled()) dc.verify_pre_idx_b[ii_raw]->set_prof_tag("c1_pre_idx_b_L" + std::to_string(l));
                dc.verify_pre_idx_b[ii_raw]->prepare();
            }
        } else if (use_c1_pre_db &&
                   verify_pre_db_layer_eligible(l, Dsv41KvCache::kv_src_slot(l), is_special_idx) &&
                   (!use_c1_pre_db_ep8 || ep8_zb_hbm_all || l >= c1_sram_l0)) {
            continue;  // Served by dc.verify_pre_r2_db[l&1] / dc.verify_pre_r1_db[l&1]
        } else {
            dc.verify_pre[l][ctx_bucket] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*dc.verify_pre[l][ctx_bucket], l, /*B_local=*/1, inc_moe, ctx_bucket, 0,
                                  /*pack_fp8_ag=*/false, /*include_c1_sram_prep=*/sram_prep, zb_mode, skip_pre_norm,
                                  false, use_solo, false, 0, fuse_pm);
            if (rt_.device_tick_enabled()) dc.verify_pre[l][ctx_bucket]->set_prof_tag("c1_pre_L" + std::to_string(l));
            dc.verify_pre[l][ctx_bucket]->prepare();
        }
    }
    dc.ctx_built[ctx_bucket] = true;
    if (cfg_.rank == 0) {
        const uint64_t cp_after = rt_.code_pool_used_bytes();
        const int64_t delta_b = int64_t(cp_after) - int64_t(cp_before);
        std::printf("[dsv41][CODE_POOL] bucket=B1_c1 phase=ctx cb=%d delta=%+.1f KiB (total=%.2f MiB / 85.00 MiB)\n",
                    ctx_bucket, double(delta_b) / 1024.0, double(cp_after) / double(1ull << 20));
    }
}

bool Dsv41Engine::c1_wide_supported(int target_n) const {
    if (!dspark_c1_.built || !use_tp4_dense_ || !dspark_c1_.use_zero_bounce || use_hcl_fp32_ || dfly2_enabled_) {
        return false;
    }
    if (use_hbm_fp8_dense_ && use_sym_dense_hilo_ && dense_hilo_var_bits_ != 0u) {
        return false;
    }
    // Validation-only 4c all40 SRAM WHT-64 mode overflows ~33% of K=8 hits past c1_sram_kcap_=8 into BF16 vmoe,
    // breaking PF/Dec symmetry on SP-TF (0.0459 vs 0.0363); keep K=6 there while enabling K=8/12 for all HBM WHT-64!
    if (any_wht64_sram()) {
        return false;
    }
    if (target_n == 8) {
        if (is_dp2_tp4() && !dspark_c1_.use_c1_zb_mme) return false;
        if (any_wht64_hbm() && mme_moe2_f8_t8_.signal_count == 0) {
            return false;
        }
        if (mme_lmhead_tp4_t8_.signal_count == 0 || mme_gate_t8_.signal_count == 0 ||
            mme_sh13_tp4_t8_.signal_count == 0 || mme_sh2_tp4_t8_.signal_count == 0 ||
            mme_wqb_tp4_t8_.signal_count == 0 || mme_wob_tp4_t8_.signal_count == 0 ||
            mme_woa_s8_t8_.signal_count == 0) {
            return false;
        }
        if (use_hbm_fp8_dense_hilo_) {
            if (f8_wqa_.t16.signal_count == 0 || f8_wkv_.t16.signal_count == 0 ||
                f8_wqb_tp4_.t16.signal_count == 0 || f8_woa_.t16.signal_count == 0 ||
                f8_wob_tp4_.t16.signal_count == 0 || f8_idxqb_.t16.signal_count == 0 ||
                f8_engwkv_.t16.signal_count == 0) {
                return false;
            }
        }
        return true;
    }
    if (target_n == 12) {
        // Wave 0 hard cap: N=12 is STRICTLY 8-card DP2xTP4xEP8 native c1_zb_mme ONLY (NEVER on 4-card!).
        if (!is_dp2_tp4() || !dspark_c1_.use_c1_zb_mme) return false;
        if (any_wht64_hbm() && mme_moe2_f8_t16_.signal_count == 0) return false;
        if (mme_moe13_f8_t32_.signal_count == 0 || mme_moe2_f8_t32_.signal_count == 0 ||
            mme_lmhead_tp4_t12_.signal_count == 0 || mme_gate_t16_.signal_count == 0) {
            return false;
        }
        return true;
    }
    return false;
}

void Dsv41Engine::ensure_c1_wide_mme_idx_plans(int wi, int K, bool need_long) {
    auto& wb = dspark_c1_.c1_wide[wi];
    const uint32_t UK = uint32_t(K);
    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    const uint32_t c1_isc_st = dsv41_c1_idx_scores_stride(use_route3b_, sc_.idx_scores_stride, sc_.idx_scores_stride_dp);
    const bool c1_r3b_pair128 = dsv41_c1_r3b_pair128(use_route3b_, use_route1c_, sc_.idx_scores_stride_dp);
    for (int l = 0; l < 40; ++l) {
        const int ii = index_source_ordinal(l);
        if (ii < 0 || wb.idx_mme_4096[ii]) continue;
        if (ii >= 4 && wb.idx_mme_4096[3]) {
            wb.idx_mme_4096[ii] = wb.idx_mme_4096[3];
            continue;
        }
        wb.idx_mme_4096[ii] = std::make_shared<DirectPlan>(rt_);
        auto& pl = *wb.idx_mme_4096[ii];
        SobTracker sob;
        const uint64_t s_d = align256(rt_.sram_base());
        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
        const int ratio = Dsv41KvCache::compress_ratio(l);
        if (use_route1c_ && r1c_pool_ && k_.indexer_mme_reduce_f8_r1c != 0) {
            pl.add_mme(mme_d_idx_dot_f8_bf16_t16_4096_, sc_.iq_f8, r1c_dummy_page_, s_d, 0,
                       -1, 0u, sob.next_sob, {-1, 0, -1, -1});
            const int sm = sob.next_sob++;
            DirectTpcTensor tr[6] = {
                t3(s_d, DType::BF16, 4096u, kIdxHeads, UK),
                t2(sc_.iw_eff, DType::F32, kIdxHeads, UK),
                t1(sc_.pos_buf, DType::I32, 64u),
                t2(sc_.idx_scores, DType::F32, c1_isc_st, UK),
                t1(r1c_dummy_page_ + kR1cDataB, DType::F32, 8192u),
                t_idx_pt(kv_, kv_owner, sc_.pos_buf),
            };
            const uint32_t sr[4] = {0u, 0u, uint32_t(ratio), 0u};
            const int ttr[6] = {-1, -1, kTagPosBuf, -1, 1, kv_.paged_idx ? 2 : -1};
            const int st_r4k[4] = {-1, -1, -1, 66};
            sob.add_tpc_into(pl, k_.indexer_mme_reduce_f8_r1c, tr, sr, 32u * UK,
                             sm, mme_d_idx_dot_f8_bf16_t16_4096_.signal_count, -1, 24, ttr, st_r4k);
        } else {
            const uint64_t ik_mme_owner = kv_.index_mirror
                                              ? kv_.idx_mirror_slice(kv_owner)
                                              : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
            sob.add_mme(pl, mme_p_idx_dot_t16_4096_, sc_.iq, ik_mme_owner, s_d);
            DirectTpcTensor tr[5] = {
                t3(s_d, DType::F32, 4096u, kIdxHeads, UK),
                t2(sc_.iw, DType::F32, kIdxHeads, UK),
                t1(sc_.pos_buf, DType::I32, 64u),
                t2(sc_.cand_cnt, DType::I32, 64u, UK),
                t2(sc_.idx_scores, DType::F32, c1_isc_st, UK),
            };
            const uint32_t sr[5] = {0u, 0u, uint32_t(ratio), 0u, 0u};
            const int tt_tr[5] = {-1, -1, kTagPosBuf, -1, -1};
            sob.add_tpc(pl, k_.indexer_mme_reduce, tr, sr, 64u * UK, /*is_final=*/true, -2, 0, 24, tt_tr);
        }
        if (rt_.device_tick_enabled()) pl.set_prof_tag((use_route1c_ ? "widx_mme_4k_r1c_L" : "widx_mme_4k_L") + std::to_string(l));
        pl.prepare();
    }
    if (need_long && !wb.idx_mme_64k[0]) {
        ensure_code_pool_headroom(2048ull << 10, -1, nullptr, 10 + wi, /*allow_pf=*/true);
        for (int bi = 0; bi < 2; ++bi) {
            wb.idx_mme_64k[bi] = std::make_unique<DirectPlan>(rt_);
            auto& pl = *wb.idx_mme_64k[bi];
            SobTracker sob;
            const uint64_t s_d0 = align256(rt_.sram_base());
            // mme_p_idx_dot_t16_8192_ outputs 16 tokens x 32 heads x 8192 F32 = 16.0 MiB/buf (8.0 MiB BF16 under Route 1C).
            const uint64_t d_elem = use_route1c_ ? 2ull : 4ull;
            const uint64_t s_d1 = align256(s_d0 + 16ull * uint64_t(kIdxHeads) * 8192ull * d_elem);
            const uint64_t s_d[2] = {s_d0, s_d1};
            int s_m[16], s_r[14];
            uint32_t c_m[16], c_r[14];
            for (int ti = 0; ti < 16; ++ti) {
                const int buf = ti & 1;
                const int f_buf = (buf == 0) ? 3 : 2;
                s_m[ti] = sob.next_sob++;
                pl.set_opt_id(ti);
                if (use_route1c_ && r1c_pool_ && k_.indexer_mme_reduce_f8_r1c != 0) {
                    pl.add_mme(mme_d_idx_dot_f8_bf16_t16_8192_, sc_.iq_f8, r1c_dummy_page_, s_d[buf], 0,
                               (ti < 2) ? -1 : s_r[ti - 2], (ti < 2) ? 0u : c_r[ti - 2], s_m[ti], {-1, ti, -1, -1}, f_buf);
                    c_m[ti] = mme_d_idx_dot_f8_bf16_t16_8192_.signal_count;

                    DirectTpcTensor tr[6] = {
                        t3(s_d[buf], DType::BF16, 8192u, kIdxHeads, UK),
                        t2(sc_.iw_eff, DType::F32, kIdxHeads, UK),
                        t1(sc_.pos_buf, DType::I32, 64u),
                        t2(sc_.idx_scores, DType::F32, c1_isc_st, UK),
                        t1(r1c_dummy_page_ + kR1cDataB, DType::F32, 8192u),
                        t_idx_pt(kv_, 3, sc_.pos_buf),
                    };
                    const uint32_t sr[4] = {0u, uint32_t(ti * 8192), 1u, 0u};
                    const int tt_tr[6] = {-1, -1, kTagPosBuf, -1, 16 + ti, kv_.paged_idx ? 32 : -1};
                    const int st[4] = {-1, ti, 16, 66};
                    if (ti < 14) {
                        s_r[ti] = sob.next_sob++;
                        pl.set_opt_id(16 + ti);
                        c_r[ti] = sob.add_tpc_into(pl, k_.indexer_mme_reduce_f8_r1c, tr, sr, 64u * UK,
                                                   s_m[ti], c_m[ti], s_r[ti], 24, tt_tr, st, f_buf);
                        pl.set_opt_id(32 + ti);
                        sob.add_tpc_into(pl, k_.indexer_mme_reduce_f8_r1c, tr, sr, 64u * UK,
                                         s_m[ti], c_m[ti], -1, 24, tt_tr, st, f_buf);
                    } else {
                        pl.set_opt_id(ti);
                        sob.add_tpc_into(pl, k_.indexer_mme_reduce_f8_r1c, tr, sr, 64u * UK,
                                         s_m[ti], c_m[ti], -1, 24, tt_tr, st, f_buf);
                    }
                } else {
                    const uint64_t ik_mme_3 = kv_.index_mirror
                                                  ? kv_.idx_mirror(3)
                                                  : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(3, 0));
                    pl.add_mme(mme_p_idx_dot_t16_8192_, sc_.iq, ik_mme_3, s_d[buf], 0,
                               (ti < 2) ? -1 : s_r[ti - 2], (ti < 2) ? 0u : c_r[ti - 2], s_m[ti], {-1, ti, -1, -1}, f_buf);
                    c_m[ti] = mme_p_idx_dot_t16_8192_.signal_count;

                    DirectTpcTensor tr[5] = {
                        t3(s_d[buf], DType::F32, 8192u, kIdxHeads, UK),
                        t2(sc_.iw, DType::F32, kIdxHeads, UK),
                        t1(sc_.pos_buf, DType::I32, 64u),
                        t2(sc_.cand_cnt, DType::I32, 64u, UK),
                        t2(sc_.idx_scores, DType::F32, c1_isc_st, UK),
                    };
                    const uint32_t def_r3b = c1_r3b_pair128 ? 0x400u : 0u;
                    const uint32_t sr[5] = {0u, uint32_t(ti * 8192), 1u, 0u, def_r3b};
                    const int tt_tr[5] = {-1, -1, kTagPosBuf, -1, -1};
                    const int st[5] = {-1, ti, 16, -1, 66};
                    const uint32_t red_grid = (c1_r3b_pair128 ? 64u : 128u) * UK;
                    if (ti < 14) {
                        s_r[ti] = sob.next_sob++;
                        pl.set_opt_id(16 + ti);
                        c_r[ti] = sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, red_grid,
                                                   s_m[ti], c_m[ti], s_r[ti], 24, tt_tr, st, f_buf);
                        pl.set_opt_id(32 + ti);
                        sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, red_grid,
                                         s_m[ti], c_m[ti], -1, 24, tt_tr, st, f_buf);
                    } else {
                        pl.set_opt_id(ti);
                        sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, red_grid,
                                         s_m[ti], c_m[ti], -1, 24, tt_tr, st, f_buf);
                    }
                }
            }
            pl.set_opt_id(-1);
            if (rt_.device_tick_enabled()) pl.set_prof_tag((use_route1c_ ? "widx_mme_64k_r1c_s" : "widx_mme_64k_s") + std::to_string(bi));
            pl.prepare();
        }
        for (int bi = 0; bi < 2; ++bi) {
            wb.idx_tail[bi] = std::make_unique<DirectPlan>(rt_);
            auto& pl = *wb.idx_tail[bi];
            const uint64_t ik_tail_def = kv_.index_mirror
                                             ? kv_.idx_mirror(3)
                                             : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(3, 0));
            DirectTpcTensor t_isc[7] = {
                t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UK),
                t3(ik_tail_def, DType::BF16, kIdxDim, uint32_t(kv_.stream_idx_mirror ? kv_.idx_mirror_cap : kv_.max_cmp_r1), 1u),
                t2(sc_.iw, DType::F32, kIdxHeads, UK),
                t1(sc_.pos_buf, DType::I32, 64u),
                t2(sc_.cand_blocks, DType::I32, 2048u, UK),
                t2(sc_.cand_cnt, DType::I32, 64u, UK),
                t2(sc_.idx_scores, DType::F32, c1_isc_st, UK),
            };
            const uint32_t s_isc[3] = {1u, 0u, 0u};
            const int tt[7] = {-1, 0, -1, kTagPosBuf, -1, -1, -1};
            const int st[3] = {0, -1, 2};
            pl.add_tpc_grid(k_.indexer_score, t_isc, s_isc, {24u * UK, 1, 1, 1, 1},
                            0, 24, -1, 0, -1, 0xa, tt, 0, st);
            if (rt_.device_tick_enabled()) pl.set_prof_tag("widx_tail_s" + std::to_string(bi));
            pl.prepare();
        }
        if (use_pf_stream_idx_) {
            for (int slot = 0; slot < 2; ++slot) {
                wb.idx_topk_stream[slot] = std::make_unique<DirectPlan>(rt_);
                auto& pl = *wb.idx_topk_stream[slot];
                SobTracker sob;
                DirectTpcTensor t_p1[8] = {
                    t2(sc_.idx_scores, DType::F32, c1_isc_st, UK),
                    t1(sc_.pos_buf, DType::I32, 64u),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UK),
                    t2(sc_.cand_cnt, DType::I32, 64u, UK),
                    t2(sc_.cand_bmax, DType::F32, sc_.cand_bmax_stride, UK),
                    t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, UK),
                    t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, UK),
                    t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UK),
                };
                const uint32_t s_p1_0[6] = {1u, 0u, 0x200u, uint32_t(kIdxTopK), 2048u, 0u};
                const uint32_t s_p1_1[6] = {1u, 0u, 0x200u, uint32_t(kIdxTopK), 2048u, 1u};
                const int tt_p1[8] = {-1, kTagPosBuf, -1, -1, -1, -1, -1, -1};
                const int st_p1[6] = {0, -1, 1, -1, -1, -1};
                sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_0, 24u * UK, false, -2, 0, 24, tt_p1, st_p1);
                sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_1, 24u * UK, false, -2, 0, 24, tt_p1, st_p1);
                DirectTpcTensor t_p2[10] = {
                    t1(sc_.pos_buf, DType::I32, 64u),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UK),
                    t2(sc_.cand_cnt, DType::I32, 64u, UK),
                    t2(sc_.cand_bmax, DType::F32, sc_.cand_bmax_stride, UK),
                    t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, UK),
                    t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, UK),
                    t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UK),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, UK),
                    t2(sc_.stream_topk_val, DType::F32, kIdxTopK, UK),
                    t2(sc_.stream_cand_val, DType::F32, 2048u, UK),
                };
                const int tt_p2[10] = {kTagPosBuf, -1, -1, -1, -1, -1, -1, -1, -1, -1};
                sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_0, UK, false, -2, 0, 24, tt_p2, st_p1);
                sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_1, UK, true, -2, 0, 24, tt_p2, st_p1);
                if (rt_.device_tick_enabled()) pl.set_prof_tag("widx_topk_strm_s" + std::to_string(slot));
                pl.prepare();
            }
        }
        // Chunked 4-buffer pruned Direct MME Indexer (L24..36 >16K, kv_owner=3) with Route 1C FP8 branch.
        wb.idx_mme_pruned = std::make_unique<DirectPlan>(rt_);
        {
            auto& pl = *wb.idx_mme_pruned;
            SobTracker sob;
            constexpr int kChunk = 4;
            const bool pruned_r1c = use_route1c_ && kv_.compact_idx &&
                                    (k_.indexer_pack_cand_k_f4_f8 != 0) && (k_.iq_to_f8 != 0) &&
                                    (k_.indexer_mme_reduce_f8_bf16 != 0) &&
                                    (mme_d_idx_dot_f8_bf16_t1_8192_.signal_count > 0);
            if (pruned_r1c) {
                const uint64_t k_sz = align256(16384ull * kIdxDim);
                const uint64_t ksc_sz = align256(16384ull * 4ull);
                const uint64_t d_sz = align256(32ull * 8192ull * 2ull);
                uint64_t sp = align256(rt_.sram_base());
                uint64_t s_k[kChunk], s_ksc_base = 0, s_d[kChunk][2];
                for (int b = 0; b < kChunk; ++b) { s_k[b] = sp; sp += k_sz; }
                s_ksc_base = sp;
                sp += uint64_t(kChunk) * ksc_sz;
                for (int b = 0; b < kChunk; ++b) { s_d[b][0] = sp; sp += d_sz; s_d[b][1] = sp; sp += d_sz; }
                const int s_iq = sob.next_sob++;
                const IqToF8OutDims iq_out = dsv41_iq_to_f8_out_dims(uint32_t(kIdxDim), uint32_t(kIdxHeads));
                validate_iq_to_f8_out_shape(iq_out.dim0, iq_out.dim1, uint32_t(kIdxDim), uint32_t(kIdxHeads));
                DirectTpcTensor tiq[4] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UK),
                    t2(sc_.iw, DType::F32, kIdxHeads, UK),
                    t3(sc_.iq_f8, DType::U8, iq_out.dim0, iq_out.dim1, UK),
                    t2(sc_.iw_eff, DType::F32, kIdxHeads, UK),
                };
                const uint32_t c_iq = sob.add_tpc_into(pl, k_.iq_to_f8, tiq, {}, UK, -1, 0u, s_iq, 24);
                const uint64_t iq_f8_tok_bytes = uint64_t(kIdxHeads) * kIdxDim;
                const uint32_t cm = mme_d_idx_dot_f8_bf16_t1_8192_.signal_count;
                int prev_red_sob = s_iq;
                uint32_t prev_red_cred = c_iq;
                for (int t0 = 0; t0 < K; t0 += kChunk) {
                    const int s_m_all = sob.next_sob++;
                    for (int b = 0; b < kChunk; ++b) {
                        const int t = t0 + b;
                        const int s_pk = sob.next_sob++;
                        const uint32_t spk_v2[4] = {uint32_t(t), 1u, 2u,
                                                    kv_.paged_idx ? slot_fold_const(0) : kSlotFoldLegacy};
                        const int pk_wsob = (b == 0) ? prev_red_sob : -1;
                        const uint32_t pk_wcred = (b == 0) ? prev_red_cred : 0u;
                        DirectTpcTensor tpk[8] = {
                            t_idx_data_quad(kv_, 3, 0, 1u),
                            t_idx_sc_quad(kv_, 3, 0, 1u),
                            t2(sc_.cand_blocks, DType::I32, 2048u, UK),
                            t2(sc_.cand_cnt, DType::I32, 64u, UK),
                            t1(sc_.pos_buf, DType::I32, 64u),
                            t2(s_k[b], DType::U8, 256u, 8192u),
                            t1(s_ksc_base + uint64_t(b) * ksc_sz, DType::F32, 16384u),
                            t_idx_pt(kv_, 3, sc_.pos_buf),
                        };
                        const int tt_tpk8[8] = {-1, -1, -1, -1, kTagPosBuf, -1, -1, -1};
                        const uint32_t c_pk = sob.add_tpc_into(
                            pl, k_.indexer_pack_cand_k_f4_f8, tpk, spk_v2, 24u,
                            pk_wsob, pk_wcred, s_pk, 24, tt_tpk8);
                        const uint64_t iq_t = sc_.iq_f8 + uint64_t(t) * iq_f8_tok_bytes;
                        pl.add_mme(mme_d_idx_dot_f8_bf16_t1_8192_, iq_t, s_k[b], s_d[b][0], 0, s_pk, c_pk, s_m_all);
                        pl.add_mme(mme_d_idx_dot_f8_bf16_t1_8192_, iq_t, s_k[b] + 8192ull * kIdxDim, s_d[b][1], 0, -1, 0u, s_m_all);
                    }
                    const bool is_last_chunk = (t0 + kChunk >= K);
                    const int s_red = is_last_chunk ? -1 : sob.next_sob++;
                    DirectTpcTensor tr[6] = {
                        t3(s_d[0][0], DType::BF16, 8192u, kIdxHeads, uint32_t(2 * kChunk)),
                        t2(sc_.iw_eff, DType::F32, kIdxHeads, UK),
                        t1(sc_.pos_buf, DType::I32, 64u),
                        t2(sc_.cand_cnt, DType::I32, 64u, UK),
                        t2(sc_.idx_scores, DType::F32, c1_isc_st, UK),
                        t2(s_ksc_base, DType::F32, 16384u, uint32_t(kChunk)),
                    };
                    const uint32_t sr[5] = {uint32_t(t0), 0u, 1u, 0u, 2u | 0x100u};
                    const int tt_tr[6] = {-1, -1, kTagPosBuf, -1, -1, -1};
                    const uint32_t cred_red = sob.add_tpc_into(
                        pl, k_.indexer_mme_reduce_f8_bf16, tr, sr, 64u * uint32_t(2 * kChunk),
                        s_m_all, cm * uint32_t(2 * kChunk), s_red, 24, tt_tr);
                    prev_red_sob = s_red;
                    prev_red_cred = cred_red;
                }
                if (rt_.device_tick_enabled()) pl.set_prof_tag("widx_mme_pruned_r1c");
            } else {
                const uint64_t k_sz = align256(16384ull * kIdxDim * 2ull);  // 4.0 MiB / tok
                const uint64_t d_sz = align256(32ull * 8192ull * 4ull);     // 1.0 MiB / half
                uint64_t sp = align256(rt_.sram_base());
                uint64_t s_k[kChunk], s_d[kChunk][2];
                for (int b = 0; b < kChunk; ++b) { s_k[b] = sp; sp += k_sz; }
                for (int b = 0; b < kChunk; ++b) { s_d[b][0] = sp; sp += d_sz; s_d[b][1] = sp; sp += d_sz; }
                const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
                const uint32_t cm = mme_d_idx_dot_t1_8192_.signal_count;
                int prev_red_sob = -1;
                uint32_t prev_red_cred = 0u;
                for (int t0 = 0; t0 < K; t0 += kChunk) {
                    const int s_m_all = sob.next_sob++;
                    for (int b = 0; b < kChunk; ++b) {
                        const int t = t0 + b;
                        const int s_pk = sob.next_sob++;
                        uint32_t c_pk = 0u;
                        const uint32_t spk[3] = {uint32_t(t), 1u, 2u /*bit1=allow_unpruned_id for 16384 straddle*/};
                        const uint32_t spk_v2[4] = {uint32_t(t), 1u, 2u,
                                                    kv_.paged_idx ? slot_fold_const(0) : kSlotFoldLegacy};
                        const int pk_wsob = (b == 0) ? prev_red_sob : -1;
                        const uint32_t pk_wcred = (b == 0) ? prev_red_cred : 0u;
                        if (kv_.compact_idx) {
                            DirectTpcTensor tpk[7] = {
                                t_idx_data_quad(kv_, 3, 0, 1u),
                                t_idx_sc_quad(kv_, 3, 0, 1u),
                                t2(sc_.cand_blocks, DType::I32, 2048u, UK),
                                t2(sc_.cand_cnt, DType::I32, 64u, UK),
                                t1(sc_.pos_buf, DType::I32, 64u),
                                t2(s_k[b], DType::BF16, kIdxDim, 16384u),
                                t_idx_pt(kv_, 3, sc_.pos_buf),
                            };
                            const int tt_tpk7[7] = {-1, -1, -1, -1, kTagPosBuf, -1, -1};
                            c_pk = sob.add_tpc_into(pl, k_.indexer_pack_cand_k_f4, tpk, spk_v2, 24u,
                                                    pk_wsob, pk_wcred, s_pk, 24, tt_tpk7);
                        } else {
                            DirectTpcTensor tpk[5] = {
                                t3(kv_.idx_addr(3, 0), DType::BF16, kIdxDim, uint32_t(kv_.max_cmp_r1), 1u),
                                t2(sc_.cand_blocks, DType::I32, 2048u, UK),
                                t2(sc_.cand_cnt, DType::I32, 64u, UK),
                                t1(sc_.pos_buf, DType::I32, 64u),
                                t2(s_k[b], DType::BF16, kIdxDim, 16384u),
                            };
                            const int tt_tpk5[5] = {-1, -1, -1, kTagPosBuf, -1};
                            c_pk = sob.add_tpc_into(pl, k_.indexer_pack_cand_k, tpk, spk, 24u,
                                                    pk_wsob, pk_wcred, s_pk, 24, tt_tpk5);
                        }
                        const uint64_t iq_t = sc_.iq + uint64_t(t) * iq_tok_bytes;
                        pl.add_mme(mme_d_idx_dot_t1_8192_, iq_t, s_k[b], s_d[b][0], 0, s_pk, c_pk, s_m_all);
                        pl.add_mme(mme_d_idx_dot_t1_8192_, iq_t, s_k[b] + 8192ull * kIdxDim * 2ull, s_d[b][1], 0, -1, 0u, s_m_all);
                    }
                    const bool is_last_chunk = (t0 + kChunk >= K);
                    const int s_red = is_last_chunk ? -1 : sob.next_sob++;
                    DirectTpcTensor tr[5] = {
                        t3(s_d[0][0], DType::F32, 8192u, kIdxHeads, uint32_t(2 * kChunk)),
                        t2(sc_.iw, DType::F32, kIdxHeads, UK),
                        t1(sc_.pos_buf, DType::I32, 64u),
                        t2(sc_.cand_cnt, DType::I32, 64u, UK),
                        t2(sc_.idx_scores, DType::F32, c1_isc_st, UK),
                    };
                    const uint32_t sr[5] = {uint32_t(t0), 0u, 1u, 0u, 2u | 0x100u /*is_pruned=2 fused + allow_unpruned_id*/};
                    const int tt_tr[5] = {-1, -1, kTagPosBuf, -1, -1};
                    const uint32_t cred_red = sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr,
                                                               128u * uint32_t(2 * kChunk),
                                                               s_m_all, cm * uint32_t(2 * kChunk), s_red, 24, tt_tr);
                    prev_red_sob = s_red;
                    prev_red_cred = cred_red;
                }
                if (rt_.device_tick_enabled()) pl.set_prof_tag("widx_mme_pruned");
            }
            pl.prepare();
        }
    }
}

void Dsv41Engine::ensure_dspark_c1_wide(int target_n) {
    if (target_n != 8 && target_n != 12) return;
    if (!c1_wide_supported(target_n)) return;
    const int wi = (target_n == 8) ? 0 : 1;
    auto& dc = dspark_c1_;
    auto& wb = dc.c1_wide[wi];
    if (wb.built) return;

    const int K = target_n;
    const uint32_t UK = uint32_t(K);
    const uint64_t est_need = c1_wide_est_code_bytes(K);
    ensure_code_pool_headroom(est_need, -1, nullptr, /*keep_ctx=*/10 + wi, /*allow_pf=*/true);
    const uint64_t cp_before = rt_.code_pool_used_bytes();

    wb.verify_embed = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_em[4] = {
            t1(sc_.tok_ids, DType::I32, UK),
            t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
            t3(sc_.h, DType::BF16, kDim, 4, UK),
            t2(sc_.pre_mix_a, DType::F32, 4, UK),
        };
        wb.verify_embed->add_tpc_grid(k_.embed_init, t_em, {}, {40u * UK, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        if (rt_.device_tick_enabled()) wb.verify_embed->set_prof_tag("c1w_embed_K" + std::to_string(K));
        wb.verify_embed->prepare();
    }

    const uint32_t e_loc_u = uint32_t(ep_local_experts());
    const uint64_t y_moe_dst = (cfg_.world_size > 1) ? sc_.y_moe_part : sc_.y_moe_sum;
    const int c1_sram_l0 = c1_zb_sram_start();
    const bool c1_defer_hc = use_tp4_dense_ && dc.use_zero_bounce && !use_fp8_shared_expert_;
    const bool c1_zb_mme = dc.use_c1_zb_mme;
    const bool c1_mega_seam_b = use_c1_mega_mhc_ && use_hbm_bf16_dense_ && (use_hbm_fp8_dense_ || use_tp4_dense_) &&
                                use_p4_fused_path_;
    const bool use_solo = kv_.has_solo_region();
    const bool g1 = is_dp2_tp4() && (dp_rank_ == 1);

    // 1. Wide c1_zb_mme_exec (8c DP2xTP4 & 4c HBM layers):
    //    K==8 reuses dc.c1_zb_dyn_set/qman/cfg/lw (+0 B HBM, kC1MCap=16u);
    //    K==12 allocates t32 dyn_set/qman/cfg inside SCAL hbm_pool (+0 B synapse_free, kC1MCap=32u).
    uint64_t c1_qbase = 0ull;
    uint64_t c1_cfg_base = 0ull;
    uint64_t c1_lw_addr = 0ull;
    uint32_t c1_qman_bytes = dc.c1_zb_qman_bytes;
    if (c1_zb_mme) {
        const uint32_t F_loc = uint32_t(moe_inter_dim());
        const uint32_t zb_eloc = use_tp_moe() ? ((K <= 8) ? 48u : 72u) : e_loc_u;
        const uint32_t e_half = (zb_eloc / 2u) & ~3u;
        const uint32_t e_b = zb_eloc - e_half;
        const uint32_t kC1MCap = (K <= 8) ? 16u : 32u;
        c1_lw_addr = dc.c1_zb_layer_w_addr;
        auto build_wide_zb_mme_variant = [&](bool wide_wht64,
                                             bool reuse_dc_wht64,
                                             std::unique_ptr<DirectDynMmeSet>& out_dset,
                                             uint64_t& out_qbase,
                                             uint64_t& out_cfg,
                                             std::unique_ptr<DirectPlan>& out_exec) {
            const uint32_t kC1MCapW2 = wide_wht64 ? (kC1MCap / 2u) : kC1MCap;
            DirectDynMmeSet* dyn_set_ptr = nullptr;
            if (K <= 8) {
                dyn_set_ptr   = reuse_dc_wht64 ? dc.c1_zb_dyn_set_wht64.get() : dc.c1_zb_dyn_set.get();
                out_qbase     = reuse_dc_wht64 ? dc.c1_zb_qman_addr_wht64     : dc.c1_zb_qman_addr;
                out_cfg       = reuse_dc_wht64 ? dc.c1_zb_cfg_addr_wht64      : dc.c1_zb_cfg_addr;
                c1_qman_bytes = dc.c1_zb_qman_bytes;
            } else {
                const uint32_t kC1ZbQmanBytes = (zb_eloc > 64u) ? 65536u : 32768u;
                c1_qman_bytes = kC1ZbQmanBytes;
                out_dset = std::make_unique<DirectDynMmeSet>(rt_, 4u, 4u, /*max_code_bytes=*/kC1ZbQmanBytes + 1024u);
                if (rt_.device_tick_enabled()) out_dset->set_prof_tag(wide_wht64 ? "c1w_zb_mme_wht64_K12" : "c1w_zb_mme_K12");
                out_dset->reset();
                dyn_set_ptr = out_dset.get();
                out_qbase   = out_dset->code_dev_addr();
                out_cfg     = out_qbase + kC1ZbQmanBytes;

                const MmeTemplate& tm2_k12 = wide_wht64 ? mme_moe2_f8_t16_ : mme_moe2_f8_t32_;
                uint32_t off_b = 0u;
                const DevMmeStageInfo s13_a = dyn_set_ptr->init_device_stage(
                    0u, mme_moe13_f8_t32_, out_qbase + off_b, e_half, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                const uint32_t base13_a_u32 = off_b / 4u;
                off_b += s13_a.total_bytes;

                const DevMmeStageInfo s13_b = dyn_set_ptr->init_device_stage(
                    1u, mme_moe13_f8_t32_, out_qbase + off_b, e_b, /*has_wait=*/false, 0u, 2u, rt_.sob_base() + 1u);
                const uint32_t base13_b_u32 = off_b / 4u;
                off_b += s13_b.total_bytes;

                const DevMmeStageInfo s2_a = dyn_set_ptr->init_device_stage(
                    2u, tm2_k12, out_qbase + off_b, e_half, /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 4u);
                const uint32_t base2_a_u32 = off_b / 4u;
                off_b += s2_a.total_bytes;

                const DevMmeStageInfo s2_b = dyn_set_ptr->init_device_stage(
                    3u, tm2_k12, out_qbase + off_b, e_b, /*has_wait=*/true, 24u, 2u, rt_.sob_base() + 4u);
                const uint32_t base2_b_u32 = off_b / 4u;
                off_b += s2_b.total_bytes;
                if (off_b > kC1ZbQmanBytes) {
                    throw std::runtime_error("dsv41: c1_wide K12 qman_buf overflow (" + std::to_string(off_b) + ")");
                }
                const uint32_t x_str_u32   = uint32_t(uint64_t(kC1MCap) * uint64_t(kDim));
                const uint32_t y13_str_u32 = uint32_t(uint64_t(kC1MCap) * uint64_t(2u * F_loc) * 2ull);
                const uint32_t act_str_u32 = uint32_t(uint64_t(kC1MCapW2) * uint64_t(F_loc));
                const uint32_t y2_str_u32  = uint32_t(uint64_t(kC1MCapW2) * uint64_t(kDim) * 2ull);
                const uint32_t w13_str_u32 = uint32_t(uint64_t(2u * F_loc) * uint64_t(kDim));
                const uint32_t w2_str_u32  = uint32_t(uint64_t(kDim) * uint64_t(F_loc));
                uint32_t cfg_h[32] = {};
                cfg_h[0]  = base13_a_u32 + s13_a.off0_u32;
                cfg_h[1]  = base13_a_u32 + s13_a.off1_u32;
                cfg_h[2]  = base13_b_u32 + s13_b.off0_u32;
                cfg_h[3]  = base13_b_u32 + s13_b.off1_u32;
                cfg_h[4]  = base2_a_u32  + s2_a.off0_u32;
                cfg_h[5]  = base2_a_u32  + s2_a.off1_u32;
                cfg_h[6]  = base2_b_u32  + s2_b.off0_u32;
                cfg_h[7]  = base2_b_u32  + s2_b.off1_u32;
                cfg_h[8]  = uint32_t(sc_.moe_x_exp);
                cfg_h[9]  = uint32_t(sc_.moe_x_exp >> 32);
                cfg_h[10] = x_str_u32;
                cfg_h[11] = uint32_t(sc_.moe_y_w13);
                cfg_h[12] = uint32_t(sc_.moe_y_w13 >> 32);
                cfg_h[13] = y13_str_u32;
                cfg_h[14] = uint32_t(sc_.moe_act_exp);
                cfg_h[15] = uint32_t(sc_.moe_act_exp >> 32);
                cfg_h[16] = act_str_u32;
                cfg_h[17] = uint32_t(sc_.moe_y_w2);
                cfg_h[18] = uint32_t(sc_.moe_y_w2 >> 32);
                cfg_h[19] = y2_str_u32;
                cfg_h[20] = w13_str_u32;
                cfg_h[21] = w2_str_u32;
                cfg_h[22] = e_half;
                cfg_h[23] = zb_eloc;
                cfg_h[24] = (zb_eloc < 96u) ? 1u : 0u;
                cfg_h[25] = use_tp_moe() ? e_loc_u : 0u;
                rt_.pdma_h2d_sync(cfg_h, out_cfg, sizeof(cfg_h));
            }

            const uint32_t y13_str_u32 = uint32_t(uint64_t(kC1MCap) * uint64_t(2u * F_loc) * 2ull);
            const uint32_t act_str_u32 = uint32_t(uint64_t(kC1MCapW2) * uint64_t(F_loc));
            const uint32_t tp_sw_flags = use_tp_w13_tb() ? 0x1800u : (use_tp_moe() ? 0x800u : 0u);  // indirect_ge | optional fixed_m_plane
            out_exec = std::make_unique<DirectPlan>(rt_);
            auto& zp = *out_exec;
            zp.add_dyn_mme(dyn_set_ptr, 0u, -1, 0, 3);
            zp.add_dyn_mme(dyn_set_ptr, 1u, -1, 1, 2);
            DirectTpcTensor t_swa[8] = {
                use_tp_w13_tb() ? t3(sc_.moe_y_w13, DType::BF16, F_loc, 2u * kC1MCap, e_half)
                                : t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, kC1MCap, e_half),
                t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_half),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_half),
                t2(sc_.moe_exp_sx, DType::F32, 256, e_half),
                t3(sc_.moe_act_exp, DType::U8, F_loc, kC1MCapW2, e_half),
                t3(sc_.moe_exp_as, DType::F32, 64, kC1MCap, e_half),
                t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 512u : 384u),
            };
            const uint32_t sw_psh = (e_half <= 24u) ? 2u : 1u;
            const uint32_t sw_w2_bits = 0x600u | (wide_wht64 ? dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) : 0x100u);
            const uint32_t s_swa[3] = {f32_bits(kSwigluLimit), 0u, tp_sw_flags | sw_w2_bits | sw_psh};
            zp.add_tpc_grid(k_.moe_mme_swiglu_f8, t_swa, s_swa, {24u, 1, 1, 1, 1}, 0, 24, 0, 2u, 2,
                            0xa, {}, 0, {}, 3);
            DirectTpcTensor t_swb[8] = {
                use_tp_w13_tb() ? t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_str_u32, DType::BF16, F_loc, 2u * kC1MCap, e_b)
                                : t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_str_u32, DType::BF16, 2u * F_loc, kC1MCap, e_b),
                t2(w13_c_scale_addr_[0], DType::BF16, 2u * F_loc, 40u * e_loc_u),
                t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, e_b),
                t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_b),
                t2(sc_.moe_exp_sx + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_b),
                t3(sc_.moe_act_exp + uint64_t(e_half) * act_str_u32, DType::U8, F_loc, kC1MCapW2, e_b),
                t3(sc_.moe_exp_as + uint64_t(e_half) * 64ull * uint64_t(kC1MCap) * 4ull, DType::F32, 64, kC1MCap, e_b),
                t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 512u : 384u),
            };
            const uint32_t s_swb[3] = {f32_bits(kSwigluLimit), e_half, tp_sw_flags | sw_w2_bits | sw_psh};
            zp.add_tpc_grid(k_.moe_mme_swiglu_f8, t_swb, s_swb, {24u, 1, 1, 1, 1}, 0, 24, 1, 2u, 3,
                            0xa, {}, 0, {}, 2);
            zp.add_dyn_mme(dyn_set_ptr, 2u, 2, 4, 3);
            zp.add_dyn_mme(dyn_set_ptr, 3u, 3, 4, 2);
            DirectTpcTensor t_rd[7] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, kC1MCapW2, zb_eloc),
                t2(w2_c_scale_addr_[0], DType::BF16, kDim, 40u * e_loc_u),
                t3(sc_.moe_exp_as, DType::F32, 64, kC1MCap, zb_eloc),
                t2(sc_.idx_local, DType::I32, kTopK, UK),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UK),
                t2(y_moe_dst, DType::BF16, kDim, UK),
                use_tp_moe() ? t1(sc_.moe_meta + 320ull * 4ull, DType::I32, 128u)
                             : t1(sc_.moe_meta, DType::I32, 384u),
            };
            const bool c1_packed_ag_init = is_dp2_tp4() && c1_use_ep8_ag();
            const uint32_t rd_acc_bit = (c1_direct_sh_owner() && !c1_packed_ag_init) ? 0x100u : 0u;
            const uint32_t rd_ind_bit = use_tp_moe() ? 0x800u : 0u;
            const uint32_t s_rd[2] = {2u | rd_acc_bit | (wide_wht64 ? 0u : 0x200u) | rd_ind_bit, uint32_t(-1)};
            zp.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {UK << 2, 1, 1, 1, 1}, 0, 24, 4, 4u, -1,
                            0xa, {}, 0, {}, 3);
            if (rt_.device_tick_enabled()) zp.set_prof_tag((wide_wht64 ? "c1w_zb_mme_wht64_K" : "c1w_zb_mme_K") + std::to_string(K));
            zp.prepare();
        };
        const bool all_hbm_w = all_hbm_wht64();
        const bool mixed_hbm_w = mixed_hbm_wht64();
        build_wide_zb_mme_variant(all_hbm_w, /*reuse_dc_wht64=*/false, wb.c1_zb_dyn_set,
                                  c1_qbase, c1_cfg_base, wb.c1_zb_mme_exec);
        wb.c1_zb_qman_addr = c1_qbase;
        wb.c1_zb_cfg_addr  = c1_cfg_base;
        if (mixed_hbm_w) {
            build_wide_zb_mme_variant(/*wide_wht64=*/true, /*reuse_dc_wht64=*/true, wb.c1_zb_dyn_set_wht64,
                                      wb.c1_zb_qman_addr_wht64, wb.c1_zb_cfg_addr_wht64, wb.c1_zb_mme_exec_wht64);
        }
    }

    // 2. Phase 8 W2.0: DB-patched verify_pre / verify_post_attn / verify_hc_ffn / verify_post_moe
    //    Reclaims ~9.5-10.5 MiB code_pool on B1_c1_wide K=8 so 4c Track C stays cleanly <= 75 MiB (ev=0)!
    const bool use_wide_mme_idx = !g1 && use_hbm_bf16_dense_ &&
                                  (rt_.sram_usable() >= (45ull << 20)) && (kv_.max_cmp_r2 >= 8192) &&
                                  (!kv_.compact_idx || kv_.index_mirror) &&
                                  (mme_p_idx_dot_t16_4096_.signal_count > 0) &&
                                  (mme_p_idx_dot_t16_8192_.signal_count > 0);
    if (use_wide_mme_idx) ensure_c1_wide_mme_idx_plans(wi, K, /*need_long=*/false);
    const bool inc_moe = !dc.use_sram_moe;
    const bool sram_prep = dc.use_sram_moe && !dc.use_zero_bounce;
    const bool use_wide_pre_db = !g1 && use_tp4_dense_ && use_hbm_bf16_dense_ && use_p4_fused_path_ &&
                                 (rt_.sram_usable() >= (45ull << 20)) && kv_.compact_cmp && (tp4_woa_grps() == 2);
    const bool use_wide_idx_db = use_wide_pre_db && use_wide_mme_idx && kv_.host_offload && !dfly2_enabled_;
    if (use_wide_pre_db) {
        for (int db = 0; db < 2; ++db) {
            wb.verify_pre_r2_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*wb.verify_pre_r2_db[db], 3, /*B_local=*/1, inc_moe, /*ctx_bucket=*/3, 0,
                                  false, sram_prep, 0, c1_mega_seam_b, false, use_solo, /*pre_db_patch=*/true, K);
            if (rt_.device_tick_enabled()) wb.verify_pre_r2_db[db]->set_prof_tag("c1w_pre_r2_db" + std::to_string(db));
            wb.verify_pre_r2_db[db]->prepare();

            wb.verify_pre_r1_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*wb.verify_pre_r1_db[db], 21, /*B_local=*/1, inc_moe, /*ctx_bucket=*/3, 0,
                                  false, sram_prep, 0, c1_mega_seam_b, false, use_solo, /*pre_db_patch=*/true, K);
            if (rt_.device_tick_enabled()) wb.verify_pre_r1_db[db]->set_prof_tag("c1w_pre_r1_db" + std::to_string(db));
            wb.verify_pre_r1_db[db]->prepare();
        }
    }
    if (use_wide_idx_db) {
        for (int db = 0; db < 2; ++db) {
            wb.verify_pre_idx_a_r1_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*wb.verify_pre_idx_a_r1_db[db], /*l=*/24, /*B_local=*/1, /*include_c1_moe=*/false,
                                  /*ctx_bucket=*/3, /*idx_split=*/1, false, false, 0, c1_mega_seam_b, false,
                                  use_solo, /*pre_db_patch=*/true, K);
            if (rt_.device_tick_enabled()) wb.verify_pre_idx_a_r1_db[db]->set_prof_tag("c1w_idx_a_r1_db" + std::to_string(db));
            wb.verify_pre_idx_a_r1_db[db]->prepare();

            wb.verify_pre_idx_b_r2_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*wb.verify_pre_idx_b_r2_db[db], /*l=*/2, /*B_local=*/1, inc_moe, /*ctx_bucket=*/3,
                                  /*idx_split=*/4, false, sram_prep, 0, false, false, use_solo,
                                  /*pre_db_patch=*/true, K);
            if (rt_.device_tick_enabled()) wb.verify_pre_idx_b_r2_db[db]->set_prof_tag("c1w_idx_b_r2_db" + std::to_string(db));
            wb.verify_pre_idx_b_r2_db[db]->prepare();

            wb.verify_pre_idx_b_r1_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*wb.verify_pre_idx_b_r1_db[db], /*l=*/20, /*B_local=*/1, inc_moe, /*ctx_bucket=*/3,
                                  /*idx_split=*/4, false, sram_prep, 0, false, false, use_solo,
                                  /*pre_db_patch=*/true, K);
            if (rt_.device_tick_enabled()) wb.verify_pre_idx_b_r1_db[db]->set_prof_tag("c1w_idx_b_r1_db" + std::to_string(db));
            wb.verify_pre_idx_b_r1_db[db]->prepare();
        }
    }
    uint64_t c1_sram_qbase = 0ull;
    uint64_t c1_sram_cfg_base = 0ull;
    uint32_t c1_sram_qman_bytes = 0u;
    if (c1_sram_l0 < 40 && use_tp4_moe_) {
        const uint32_t F_loc = uint32_t(moe_inter_dim());
        const uint32_t k_sram = (K <= 6) ? 36u : 48u;
        const uint32_t n_b13  = k_sram / 4u;
        const uint32_t n_b2   = (k_sram + 7u) / 8u;
        constexpr uint32_t kSramQmanB = 98304u;
        wb.c1_sram_tp4_dyn_set = std::make_unique<DirectDynMmeSet>(rt_, n_b13 + n_b2, n_b13 + n_b2, kSramQmanB + 1024u);
        if (rt_.device_tick_enabled()) wb.c1_sram_tp4_dyn_set->set_prof_tag("c1w_sram_tp4_K" + std::to_string(K));
        wb.c1_sram_tp4_dyn_set->reset();
        c1_sram_qbase      = wb.c1_sram_tp4_dyn_set->code_dev_addr();
        c1_sram_cfg_base   = c1_sram_qbase + kSramQmanB;
        c1_sram_qman_bytes = kSramQmanB;
        wb.c1_sram_tp4_qman_addr  = c1_sram_qbase;
        wb.c1_sram_tp4_cfg_addr   = c1_sram_cfg_base;
        wb.c1_sram_tp4_qman_bytes = kSramQmanB;

        const uint64_t sb = align4k_u(rt_.sram_base());
        const uint64_t kW13SlotB = uint64_t(2u * F_loc) * uint64_t(kDim);
        const uint64_t kW2SlotB  = uint64_t(kDim) * uint64_t(F_loc);
        const uint64_t s_w13[2]  = {sb, sb + 4ull * kW13SlotB};
        const uint64_t s_w2[2]   = {s_w13[n_b13 & 1u], s_w13[(n_b13 & 1u) ^ 1u]};

        const int s_mme13_penult = int(2u * n_b13 - 2u);
        const int s_mme13_last   = int(2u * n_b13 - 1u);
        const int s_deq2_base    = int(2u * n_b13 + 1u);
        const int s_mme2_base    = s_deq2_base + int(n_b2);
        const int s_swb          = s_mme2_base + int(n_b2 > 2u ? (n_b2 - 2u) : 0u);
        const int s_w2_tail      = s_swb + 1;

        uint32_t cfg_h[64] = {};
        uint32_t off_b = 0u;
        for (uint32_t b = 0; b < n_b13; ++b) {
            const uint32_t f_buf = ((b & 1u) == 0u) ? 3u : 2u;
            const int s_mme = (b + 2u < n_b13) ? int(n_b13 + b)
                            : ((b + 2u == n_b13) ? s_mme13_penult : s_mme13_last);
            const DevMmeStageInfo si = wb.c1_sram_tp4_dyn_set->init_device_stage(
                b, mme_moe13_f8_t8_, c1_sram_qbase + off_b, 4u, /*has_wait=*/true, 24u, f_buf,
                rt_.sob_base() + uint32_t(s_mme));
            cfg_h[b]       = off_b / 4u + si.off0_u32;
            cfg_h[12u + b] = off_b / 4u + si.off1_u32;
            off_b += si.total_bytes;
        }
        for (uint32_t p = 0; p < n_b2; ++p) {
            const uint32_t f_buf = (((n_b13 + p) & 1u) == 0u) ? 3u : 2u;
            const int s_mme = (p + 2u < n_b2) ? (s_mme2_base + int(p)) : s_w2_tail;
            const DevMmeStageInfo si = wb.c1_sram_tp4_dyn_set->init_device_stage(
                n_b13 + p, mme_moe2_f8_t8_, c1_sram_qbase + off_b, 8u, /*has_wait=*/true, 24u, f_buf,
                rt_.sob_base() + uint32_t(s_mme));
            cfg_h[24u + p] = off_b / 4u + si.off0_u32;
            cfg_h[30u + p] = off_b / 4u + si.off1_u32;
            off_b += si.total_bytes;
        }
        if (off_b > kSramQmanB) {
            throw std::runtime_error("dsv41: c1w_sram_tp4 qman overflow (" + std::to_string(off_b) + ")");
        }
        cfg_h[36] = uint32_t(sc_.moe_x_exp);
        cfg_h[37] = uint32_t(sc_.moe_x_exp >> 32);
        cfg_h[38] = uint32_t(8ull * uint64_t(kDim));
        cfg_h[39] = uint32_t(sc_.moe_y_w13);
        cfg_h[40] = uint32_t(sc_.moe_y_w13 >> 32);
        cfg_h[41] = uint32_t(8ull * uint64_t(2u * F_loc) * 2ull);
        cfg_h[42] = uint32_t(sc_.moe_act_exp);
        cfg_h[43] = uint32_t(sc_.moe_act_exp >> 32);
        cfg_h[44] = uint32_t(8ull * uint64_t(F_loc));
        cfg_h[45] = uint32_t(sc_.moe_y_w2);
        cfg_h[46] = uint32_t(sc_.moe_y_w2 >> 32);
        cfg_h[47] = uint32_t(8ull * uint64_t(kDim) * 2ull);
        cfg_h[48] = uint32_t(s_w13[0]);
        cfg_h[49] = uint32_t(s_w13[0] >> 32);
        cfg_h[50] = uint32_t(kW13SlotB);
        cfg_h[51] = uint32_t(s_w13[1]);
        cfg_h[52] = uint32_t(s_w13[1] >> 32);
        cfg_h[53] = n_b13;
        cfg_h[54] = uint32_t(s_w2[0]);
        cfg_h[55] = uint32_t(s_w2[0] >> 32);
        cfg_h[56] = uint32_t(kW2SlotB);
        cfg_h[57] = uint32_t(s_w2[1]);
        cfg_h[58] = uint32_t(s_w2[1] >> 32);
        cfg_h[59] = n_b2;
        cfg_h[60] = k_sram;
        rt_.pdma_h2d_sync(cfg_h, c1_sram_cfg_base, sizeof(cfg_h));
    }
    const bool use_wide_pa_db = c1_defer_hc && use_c1_mega_mhc_;
    if (use_wide_pa_db) {
        if (c1_zb_mme && hbm_fp8_layers_ > 0) {
            for (int db = 0; db < 2; ++db) {
                wb.verify_post_attn_mme_db[db] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_post_attn(*wb.verify_post_attn_mme_db[db], std::min(hbm_fp8_layers_ - 1, db), /*B_local=*/1,
                                            /*c1_zb_sram=*/false, false, false, 0, 0u, 0u,
                                            /*db_patch=*/true, /*for_dp=*/false, /*defer_hc_ffn=*/true,
                                            /*c1_zb_mme=*/true, c1_qbase, c1_cfg_base, K, c1_lw_addr, c1_qman_bytes);
                if (rt_.device_tick_enabled()) wb.verify_post_attn_mme_db[db]->set_prof_tag("c1w_pa_mme_db" + std::to_string(db));
                wb.verify_post_attn_mme_db[db]->prepare();
            }
        }
        if (c1_sram_l0 < 40) {
            for (int db = 0; db < 2; ++db) {
                wb.verify_post_attn_sram_db[db] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_post_attn(*wb.verify_post_attn_sram_db[db], std::min(39, c1_sram_l0 + db), /*B_local=*/1,
                                            /*c1_zb_sram=*/true, false, false, 0, 0u, 0u,
                                            /*db_patch=*/true, /*for_dp=*/false, /*defer_hc_ffn=*/true,
                                            /*c1_zb_mme=*/false,
                                            use_tp4_moe_ ? c1_sram_qbase : 0ull,
                                            use_tp4_moe_ ? c1_sram_cfg_base : 0ull,
                                            K, 0ull, use_tp4_moe_ ? c1_sram_qman_bytes : 32768u);
                if (rt_.device_tick_enabled()) wb.verify_post_attn_sram_db[db]->set_prof_tag("c1w_pa_sram_db" + std::to_string(db));
                wb.verify_post_attn_sram_db[db]->prepare();
            }
        }
    }
    if (c1_defer_hc) {
        for (int db = 0; db < 2; ++db) {
            wb.verify_hc_ffn_db[db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_hc_ffn(*wb.verify_hc_ffn_db[db], db, K, /*db_patch=*/true);
            if (rt_.device_tick_enabled()) wb.verify_hc_ffn_db[db]->set_prof_tag("c1w_hc_ffn_db" + std::to_string(db));
            wb.verify_hc_ffn_db[db]->prepare();
        }
    }
    for (int l = 0; l < 40; ++l) {
        const int zb_mode = dc.use_zero_bounce ? ((l < c1_sram_l0) ? 1 : 2) : 0;
        const bool skip_pre_norm = c1_mega_seam_b && (l > 0) && (l != 1) && (l != 14);
        if (g1) {
            wb.verify_pre_g1[l] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre_g1(*wb.verify_pre_g1[l], l, K);
            if (rt_.device_tick_enabled()) wb.verify_pre_g1[l]->set_prof_tag("c1w_pre_g1_L" + std::to_string(l));
            wb.verify_pre_g1[l]->prepare();
        } else {
            const int ii_raw = index_source_ordinal(l);
            const bool is_special_idx = (ii_raw >= 0);
            if (ii_raw >= 0 && (use_wide_mme_idx || kv_.host_offload)) {
                if (use_wide_mme_idx && !(use_wide_idx_db && ii_raw >= 4)) {
                    wb.verify_pre_idx_a[ii_raw] = std::make_unique<DirectPlan>(rt_);
                    emit_verify_layer_pre(*wb.verify_pre_idx_a[ii_raw], l, /*B_local=*/1, /*include_c1_moe=*/false,
                                          /*ctx_bucket=*/3, /*idx_split=*/1, false, false, 0, skip_pre_norm, false,
                                          use_solo, false, K);
                    if (rt_.device_tick_enabled()) wb.verify_pre_idx_a[ii_raw]->set_prof_tag("c1w_idx_a_L" + std::to_string(l));
                    wb.verify_pre_idx_a[ii_raw]->prepare();
                }
                if (kv_.host_offload) {
                    const int topk_sp = use_wide_mme_idx ? 5 : 3;
                    const bool share_topk = use_wide_mme_idx && !dfly2_enabled_ && (ii_raw != 0 && ii_raw != 3 && ii_raw != 4);
                    if (share_topk) {
                        wb.verify_pre_idx_topk[ii_raw] = wb.verify_pre_idx_topk[(ii_raw < 3) ? 0 : 4];
                    } else {
                        wb.verify_pre_idx_topk[ii_raw] = std::make_shared<DirectPlan>(rt_);
                        emit_verify_layer_pre(*wb.verify_pre_idx_topk[ii_raw], l, /*B_local=*/1, /*include_c1_moe=*/false,
                                              /*ctx_bucket=*/3, /*idx_split=*/topk_sp, false, false, 0, false, false,
                                              use_solo, false, K);
                        wb.verify_pre_idx_topk[ii_raw]->prepare();
                    }

                    if (!use_wide_idx_db) {
                        wb.verify_pre_idx_b[ii_raw] = std::make_unique<DirectPlan>(rt_);
                        emit_verify_layer_pre(*wb.verify_pre_idx_b[ii_raw], l, /*B_local=*/1, inc_moe, /*ctx_bucket=*/3,
                                              /*idx_split=*/4, false, sram_prep, zb_mode, false, false, use_solo, false, K);
                        wb.verify_pre_idx_b[ii_raw]->prepare();
                    }
                } else {
                    wb.verify_pre_idx_b[ii_raw] = std::make_unique<DirectPlan>(rt_);
                    emit_verify_layer_pre(*wb.verify_pre_idx_b[ii_raw], l, /*B_local=*/1, inc_moe, /*ctx_bucket=*/3,
                                          /*idx_split=*/2, false, sram_prep, zb_mode, false, false, use_solo, false, K);
                    if (rt_.device_tick_enabled()) wb.verify_pre_idx_b[ii_raw]->set_prof_tag("c1w_idx_b_L" + std::to_string(l));
                    wb.verify_pre_idx_b[ii_raw]->prepare();
                }
            } else if (use_wide_pre_db && verify_pre_db_layer_eligible(l, Dsv41KvCache::kv_src_slot(l), is_special_idx)) {
                // Handled by wb.verify_pre_r2_db / wb.verify_pre_r1_db!
            } else {
                wb.verify_pre[l] = std::make_unique<DirectPlan>(rt_);
                emit_verify_layer_pre(*wb.verify_pre[l], l, /*B_local=*/1, inc_moe, /*ctx_bucket=*/3, 0,
                                      false, sram_prep, zb_mode, skip_pre_norm, false, use_solo, false, K);
                if (rt_.device_tick_enabled()) wb.verify_pre[l]->set_prof_tag("c1w_pre_L" + std::to_string(l));
                wb.verify_pre[l]->prepare();
            }
        }
        const bool pa_covered_mme  = use_wide_pa_db && c1_zb_mme && (l < hbm_fp8_layers_);
        const bool pa_covered_sram = use_wide_pa_db && dc.use_zero_bounce && (l >= c1_sram_l0);
        if (!pa_covered_mme && !pa_covered_sram) {
            const bool is_sram_l = dc.use_zero_bounce && l >= c1_sram_l0;
            const bool is_mme_l  = c1_zb_mme && (l < hbm_fp8_layers_);
            const bool l_wht_mme = is_mme_l && layer_uses_wht64(l) && (wb.c1_zb_mme_exec_wht64 != nullptr);
            wb.verify_post_attn[l] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_post_attn(*wb.verify_post_attn[l], l, /*B_local=*/1,
                                        is_sram_l,
                                        false, false, 0, 0u, 0u, false, false, c1_defer_hc,
                                        is_mme_l,
                                        (is_sram_l && use_tp4_moe_) ? c1_sram_qbase
                                                                    : (l_wht_mme ? wb.c1_zb_qman_addr_wht64 : c1_qbase),
                                        (is_sram_l && use_tp4_moe_) ? c1_sram_cfg_base
                                                                    : (l_wht_mme ? wb.c1_zb_cfg_addr_wht64 : c1_cfg_base),
                                        K,
                                        (is_sram_l && use_tp4_moe_) ? 0ull : c1_lw_addr,
                                        (is_sram_l && use_tp4_moe_) ? c1_sram_qman_bytes : c1_qman_bytes);
            if (rt_.device_tick_enabled()) wb.verify_post_attn[l]->set_prof_tag("c1w_post_attn_L" + std::to_string(l));
            wb.verify_post_attn[l]->prepare();
        }
        if (!dc.direct_shared) {
            wb.verify_shared_dn[l] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_shared(*wb.verify_shared_dn[l], l, K, /*skip_sh13=*/(l < c1_sram_l0));
            wb.verify_shared_dn[l]->prepare();
        }
    }

    // 3. 4-card Zero-Bounce SRAM Ping-Pong MoE (K==8 ONLY, m_cap=8, +0 B HBM!)
    if (c1_sram_l0 < 40 && use_tp4_moe_) {
        const int l_sram = c1_sram_l0;
        const uint32_t F_loc = uint32_t(moe_inter_dim());
        const uint32_t k_sram = (K <= 6) ? 36u : 48u;
        const uint32_t n_b13  = k_sram / 4u;
        const uint32_t n_b2   = (k_sram + 7u) / 8u;
        const uint32_t m_cap = 8u;
        const uint64_t sb = align4k_u(rt_.sram_base());
        const uint64_t kW13SlotB  = uint64_t(2u * F_loc) * uint64_t(kDim);
        const uint64_t s_w13[2]   = {sb, sb + 4ull * kW13SlotB};
        const uint64_t s_w2[2]    = {s_w13[n_b13 & 1u], s_w13[(n_b13 & 1u) ^ 1u]};
        const uint64_t y13_stride = uint64_t(m_cap) * uint64_t(2u * F_loc) * 2ull;
        const uint32_t e_all      = uint32_t(40 - l_sram) * e_loc_u;
        const uint64_t w13_w = mxfp4_w13_w_addr_[l_sram];
        const uint64_t w13_s = mxfp4_w13_s_addr_[l_sram];
        const uint64_t w2_w  = mxfp4_w2_w_addr_[l_sram];
        const uint64_t w2_s  = mxfp4_w2_s_addr_[l_sram];

        const int s_mme13_penult = int(2u * n_b13 - 2u);
        const int s_mme13_last   = int(2u * n_b13 - 1u);
        const int s_swa          = int(2u * n_b13);
        const int s_deq2_base    = int(2u * n_b13 + 1u);
        const int s_mme2_base    = s_deq2_base + int(n_b2);
        const int s_swb          = s_mme2_base + int(n_b2 > 2u ? (n_b2 - 2u) : 0u);
        const int s_w2_tail      = s_swb + 1;

        wb.c1_zb_w13 = std::make_unique<DirectPlan>(rt_);
        auto& pl = *wb.c1_zb_w13;
        if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
        for (uint32_t b = 0; b < n_b13; ++b) {
            const uint32_t buf = b & 1u;
            const int f_buf = (buf == 0u) ? 3 : 2;
            const int s_deq = int(b);
            const int s_mme = (b + 2u < n_b13) ? int(n_b13 + b)
                            : ((b + 2u == n_b13) ? s_mme13_penult : s_mme13_last);
            const int w_deq = (b < 2u) ? -1 : int(n_b13 + (b - 2u));
            const uint32_t c_deq = (b < 2u) ? 0u : 2u;

            DirectTpcTensor td[5] = {
                t3(w13_w, DType::U8, 2u * F_loc, kDim / 2, e_all),
                t3(w13_s, DType::U8, 2u * F_loc, kDim / 32, e_all),
                t2(w13_c_code_addr_[l_sram], DType::U8, 2u * F_loc, e_all),
                t1(sc_.moe_meta, DType::I32, 128u),
                t3(s_w13[buf], DType::U8, 2u * F_loc, kDim, 4u),
            };
            const uint32_t sd[3] = {b * 4u, 4u, 4u};
            pl.add_tpc_grid(k_.mxfp4_deq_tp4_batched_f8_143, td, sd, {24u, 1, 1, 1, 1},
                            0, 24, w_deq, c_deq, s_deq, 0xa, {}, 0, {}, f_buf);
            pl.add_dyn_mme(wb.c1_sram_tp4_dyn_set.get(), b, s_deq, s_mme, f_buf);
        }

        const uint32_t k_swa = (n_b13 - 2u) * 4u;
        DirectTpcTensor t_swa[8] = {
            t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, m_cap, k_swa),
            t2(w13_c_scale_addr_[l_sram], DType::BF16, 2u * F_loc, e_all),
            t2(sc_.moe_exp_cnt, DType::I32, 64, k_sram),
            t2(sc_.moe_exp_tw, DType::F32, 256, k_sram),
            t2(sc_.moe_exp_sx, DType::F32, 256, k_sram),
            t2(sc_.moe_meta, DType::I32, 128u, 2u),
            t3(sc_.moe_act_exp, DType::U8, F_loc, m_cap, k_sram),
            t3(sc_.moe_exp_as, DType::F32, 64u, 256u, k_sram),
        };
        const uint32_t s_f8a[4] = {f32_bits(kSwigluLimit), 0u, k_swa, 0u};
        pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swa, s_f8a, {k_swa, 1, 1, 1, 1},
                        0, 24, -1, 0u, s_swa);

        for (uint32_t p = 0; p < n_b2; ++p) {
            const uint32_t buf = p & 1u;
            const int f_buf = (((n_b13 + p) & 1u) == 0u) ? 3 : 2;
            const int s_deq = s_deq2_base + int(p);
            const int s_mme = (p + 2u < n_b2) ? (s_mme2_base + int(p)) : s_w2_tail;
            const int w_deq = (p == 0u) ? s_mme13_penult
                            : ((p == 1u) ? s_mme13_last : (s_mme2_base + int(p - 2u)));

            DirectTpcTensor td[5] = {
                t3(w2_w, DType::U8, kDim, F_loc / 2, e_all),
                t3(w2_s, DType::U8, kDim, F_loc / 32, e_all),
                t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                t1(sc_.moe_meta, DType::I32, 128u),
                t3(s_w2[buf], DType::U8, kDim, F_loc, 8u),
            };
            const uint32_t sd[3] = {p * 8u, 8u, 2u};
            pl.add_tpc_grid(k_.mxfp4_deq_tp4_batched_f8_143, td, sd, {24u, 1, 1, 1, 1},
                            0, 24, w_deq, 2u, s_deq, 0xa, {}, 0, {}, f_buf);
            pl.add_dyn_mme(wb.c1_sram_tp4_dyn_set.get(), n_b13 + p, s_deq, s_mme, f_buf);

            if (p == 1u) {
                const uint32_t k_rem = k_sram - k_swa;
                DirectTpcTensor t_swb[8] = {
                    t3(sc_.moe_y_w13 + uint64_t(k_swa) * y13_stride, DType::BF16, 2u * F_loc, m_cap, k_rem),
                    t2(w13_c_scale_addr_[l_sram], DType::BF16, 2u * F_loc, e_all),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, k_sram),
                    t2(sc_.moe_exp_tw, DType::F32, 256, k_sram),
                    t2(sc_.moe_exp_sx, DType::F32, 256, k_sram),
                    t2(sc_.moe_meta, DType::I32, 128u, 2u),
                    t3(sc_.moe_act_exp, DType::U8, F_loc, m_cap, k_sram),
                    t3(sc_.moe_exp_as, DType::F32, 64u, 256u, k_sram),
                };
                const uint32_t s_f8b[4] = {f32_bits(kSwigluLimit), k_swa, k_rem, 1u};
                pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swb, s_f8b, {2u * k_rem, 1, 1, 1, 1},
                                0, 24, -1, 0u, s_swb);
            }
        }

        const uint32_t c1_rd_acc = dc.direct_shared ? 0x100u : 0u;
        DirectTpcTensor t_rd[7] = {
            t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap, k_sram),
            t2(w2_c_scale_addr_[l_sram], DType::BF16, kDim, e_all),
            t3(sc_.moe_exp_as, DType::F32, 64u, 256u, k_sram),
            t2(sc_.idx_local, DType::I32, kTopK, UK),
            t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UK),
            t2(y_moe_dst, DType::BF16, kDim, UK),
            t1(sc_.moe_meta, DType::I32, 128u),
        };
        const uint32_t s_rd[2] = {2u | c1_rd_acc | 0x800u /*indirect_ge=1*/, 0u};
        pl.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {UK << 2, 1, 1, 1, 1},
                        0, 24, s_w2_tail, 4u, -1, 0xa, {}, 0, {}, 3);
        if (rt_.device_tick_enabled()) pl.set_prof_tag("c1w_zb_sram_tp4_K" + std::to_string(K));
        pl.prepare();
        if (any_wht64_sram()) {
            wb.c1_zb_w13_wht64 = std::make_unique<DirectPlan>(rt_);
            auto& plw = *wb.c1_zb_w13_wht64;
            if (cfg_.dsv41_mme_merge) plw.set_mme_merge(true);
            const uint64_t kW2SlotB = uint64_t(kDim) * uint64_t(F_loc);
            const uint32_t ks_wht = dsv41_mxfp4_deq_wht_ksplits(3u, layer_wht_rot_, /*write_cscale=*/false, /*slot_idx=*/0);
            for (uint32_t b = 0; b < n_b13; ++b) {
                const uint32_t buf = b & 1u;
                const int f_buf = (buf == 0u) ? 3 : 2;
                const int s_deq = int(b);
                const int s_mme = (b + 2u < n_b13) ? int(n_b13 + b)
                                : ((b + 2u == n_b13) ? s_mme13_penult : s_mme13_last);
                const int w_deq = (b < 2u) ? -1 : int(n_b13 + (b - 2u));
                const uint32_t c_deq = (b < 2u) ? 0u : 2u;
                DirectTpcTensor td[5] = {
                    t3(w13_w, DType::U8, 2u * F_loc, kDim / 2, e_all),
                    t3(w13_s, DType::U8, 2u * F_loc, kDim / 32, e_all),
                    t2(w13_c_code_addr_[l_sram], DType::U8, 2u * F_loc, e_all),
                    t1(sc_.moe_meta, DType::I32, 128u),
                    t3(s_w13[buf], DType::U8, 2u * F_loc, kDim, 4u),
                };
                const uint32_t sd[3] = {b * 4u, 4u, 4u};
                plw.add_tpc_grid(k_.mxfp4_deq_tp4_batched_f8_143, td, sd, {24u, 1, 1, 1, 1},
                                 0, 24, w_deq, c_deq, s_deq, 0xa, {}, 0, {}, f_buf);
                plw.add_dyn_mme(wb.c1_sram_tp4_dyn_set.get(), b, s_deq, s_mme, f_buf);
            }
            const uint32_t s_f8a_w[4] = {f32_bits(kSwigluLimit), 0u, k_swa, dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_)};
            plw.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swa, s_f8a_w, {k_swa, 1, 1, 1, 1},
                             0, 24, -1, 0u, s_swa);
            for (uint32_t p = 0; p < n_b2; ++p) {
                const uint32_t buf = p & 1u;
                const int f_buf = (((n_b13 + p) & 1u) == 0u) ? 3 : 2;
                const int s_deq = s_deq2_base + int(p);
                const int s_tmp = s_w2_tail + 1 + int(p);
                const int s_mme = (p + 2u < n_b2) ? (s_mme2_base + int(p)) : s_w2_tail;
                const int w_deq = (p == 0u) ? s_mme13_penult
                                : ((p == 1u) ? s_mme13_last : (s_mme2_base + int(p - 2u)));
                for (uint32_t s = 0; s < 8u; ++s) {
                    DirectTpcTensor td[5] = {
                        t3(w2_w, DType::U8, kDim, F_loc / 2, e_all),
                        t3(w2_s, DType::U8, kDim, F_loc / 32, e_all),
                        t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                        t1(sc_.moe_meta, DType::I32, 128u),
                        t2(s_w2[buf] + uint64_t(s) * kW2SlotB, DType::U8, kDim, F_loc),
                    };
                    const uint32_t sd[3] = {0u, p * 8u + s, ks_wht};
                    const int ws = (s == 0u) ? w_deq : ((s == 7u) ? s_tmp : -1);
                    const uint32_t wc = (s == 0u) ? 2u : ((s == 7u) ? (7u * 24u) : 0u);
                    const int ss = (s == 7u) ? s_deq : s_tmp;
                    plw.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {20u * 3u, 1, 1, 1, 1},
                                     0, 24, ws, wc, ss, 0xa, {}, 0, {}, f_buf);
                }
                plw.add_dyn_mme(wb.c1_sram_tp4_dyn_set.get(), n_b13 + p, s_deq, s_mme, f_buf);
                if (p == 1u) {
                    const uint32_t k_rem = k_sram - k_swa;
                    DirectTpcTensor t_swb[8] = {
                        t3(sc_.moe_y_w13 + uint64_t(k_swa) * y13_stride, DType::BF16, 2u * F_loc, m_cap, k_rem),
                        t2(w13_c_scale_addr_[l_sram], DType::BF16, 2u * F_loc, e_all),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, k_sram),
                        t2(sc_.moe_exp_tw, DType::F32, 256, k_sram),
                        t2(sc_.moe_exp_sx, DType::F32, 256, k_sram),
                        t2(sc_.moe_meta, DType::I32, 128u, 2u),
                        t3(sc_.moe_act_exp, DType::U8, F_loc, m_cap, k_sram),
                        t3(sc_.moe_exp_as, DType::F32, 64u, 256u, k_sram),
                    };
                    const uint32_t s_f8b_w[4] = {f32_bits(kSwigluLimit), k_swa, k_rem, dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) | 1u};
                    plw.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swb, s_f8b_w, {2u * k_rem, 1, 1, 1, 1},
                                     0, 24, -1, 0u, s_swb);
                }
            }
            plw.add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {UK << 2, 1, 1, 1, 1},
                             0, 24, s_w2_tail, 4u, -1, 0xa, {}, 0, {}, 3);
            if (rt_.device_tick_enabled()) plw.set_prof_tag("c1w_zb_sram_tp4_wht64_K" + std::to_string(K));
            plw.prepare();
        }
    } else if (c1_sram_l0 < 40) {
        const int l_sram = c1_sram_l0;
        const uint32_t k_sram = uint32_t(c1_sram_kcap_);
        const uint32_t p_sram = k_sram / 2u;
        const uint32_t m_cap = 8u;
        const bool c1_w2_hilo = use_moe_w2_hilo_ && (mme_moe2_f8_t16_.signal_count > 0);
        const uint32_t m_cap_w2 = c1_w2_hilo ? 16u : 8u;
        const MmeTemplate& tm2 = c1_w2_hilo ? mme_moe2_f8_t16_ : mme_moe2_f8_t8_;
        const uint32_t sw_hilo = c1_w2_hilo ? 0x100u : 0u;
        const uint32_t rd_hilo = c1_w2_hilo ? 0x200u : 0u;
        const uint64_t sb = align4k_u(rt_.sram_base());
        constexpr uint64_t kW13Bytes = uint64_t(2 * kInterDim) * uint64_t(kDim);
        constexpr uint64_t kW2Bytes  = uint64_t(kDim) * uint64_t(kInterDim);
        const uint64_t s_w13[2]      = {sb, sb + kW13Bytes};
        const uint64_t s_w2_pair[2]  = {sb, sb + 2ull * kW2Bytes};
        const uint64_t x_stride      = uint64_t(m_cap) * uint64_t(kDim);
        const uint64_t y13_stride    = uint64_t(m_cap) * uint64_t(2 * kInterDim) * 2ull;
        const uint64_t a_stride      = uint64_t(m_cap_w2) * uint64_t(kInterDim);
        const uint64_t y2_stride     = uint64_t(m_cap_w2) * uint64_t(kDim) * 2ull;
        const uint32_t e_all         = uint32_t(40 - l_sram) * e_loc_u;
        const uint64_t w13_w = mxfp4_w13_w_addr_[l_sram];
        const uint64_t w13_s = mxfp4_w13_s_addr_[l_sram];
        const uint64_t w2_w  = mxfp4_w2_w_addr_[l_sram];
        const uint64_t w2_s  = mxfp4_w2_s_addr_[l_sram];

        const int s_mme13_penult = int(2u * k_sram - 2u);
        const int s_mme13_last   = int(2u * k_sram - 1u);
        const int s_swa          = int(2u * k_sram);
        const int s_deq2_base    = int(2u * k_sram + 1u);
        const int s_mme2_base    = s_deq2_base + int(p_sram);
        const int s_swb          = s_mme2_base + int(p_sram > 2u ? (p_sram - 2u) : 0u);
        const int s_w2_tail      = s_swb + 1;
        const int s_ovf_up       = s_swb + 2;

        wb.c1_zb_w13 = std::make_unique<DirectPlan>(rt_);
        auto& pl = *wb.c1_zb_w13;
        if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
        for (uint32_t k = 0; k < k_sram; ++k) {
            const uint32_t buf = k & 1u;
            const int s_deq = int(k);
            const int s_mme = (k + 2u < k_sram) ? int(k_sram + k)
                            : ((k + 2u == k_sram) ? s_mme13_penult : s_mme13_last);
            const int w_deq = (k < 2u) ? -1 : int(k_sram + (k - 2u));
            const uint32_t c_deq = (k < 2u) ? 0u : mme_moe13_f8_t8_.signal_count;

            DirectTpcTensor td[5] = {
                t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                t2(w13_c_code_addr_[l_sram], DType::U8, 2 * kInterDim, e_all),
                t1(sc_.moe_meta, DType::I32, e_loc_u),
                t2(s_w13[buf], DType::U8, 2 * kInterDim, kDim),
            };
            const uint32_t sd[3] = {0u, k, 4u};
            pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {18u * 4u, 1, 1, 1, 1},
                            0, 24, w_deq, c_deq, s_deq);
            pl.end_mme_stage();
            pl.add_mme(mme_moe13_f8_t8_, sc_.moe_x_exp + uint64_t(k) * x_stride,
                       s_w13[buf], sc_.moe_y_w13 + uint64_t(k) * y13_stride,
                       0, s_deq, 24u, s_mme);
        }

        const uint32_t k_swa = k_sram - 2u;
        DirectTpcTensor t_swa[8] = {
            t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, m_cap, k_swa),
            t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
            t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
            t2(sc_.moe_meta, DType::I32, 128u, 2u),
            t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap_w2, e_loc_u),
            t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
        };
        const uint32_t s_f8a[4] = {f32_bits(kSwigluLimit), 0u, k_swa, 0x400u | sw_hilo | 2u};
        pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swa, s_f8a, {24u, 1, 1, 1, 1},
                        0, 24, -1, 0u, s_swa);

        for (uint32_t p = 0; p < p_sram; ++p) {
            const uint32_t buf = p & 1u;
            const int s_deq = s_deq2_base + int(p);
            const int s_mme = (p + 2u < p_sram) ? (s_mme2_base + int(p)) : s_w2_tail;
            const int w_deq = (p == 0u) ? s_mme13_penult
                            : ((p == 1u) ? s_mme13_last : (s_mme2_base + int(p - 2u)));
            const uint32_t c_deq = (p < 2u) ? mme_moe13_f8_t8_.signal_count
                                            : (2u * tm2.signal_count);

            DirectTpcTensor td[5] = {
                t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                t1(sc_.moe_meta, DType::I32, e_loc_u),
                t3(s_w2_pair[buf], DType::U8, kDim, kInterDim, 2u),
            };
            const uint32_t sd[2] = {p * 2u, 3u};
            pl.add_tpc_grid(k_.mxfp4_deq2_f8_143, td, sd, {20u * 3u * 2u, 1, 1, 1, 1},
                            0, 24, w_deq, c_deq, s_deq);
            pl.end_mme_stage();
            const uint32_t k0 = p * 2u;
            const uint32_t k1 = p * 2u + 1u;
            pl.add_mme(tm2, sc_.moe_act_exp + uint64_t(k0) * a_stride,
                       s_w2_pair[buf], sc_.moe_y_w2 + uint64_t(k0) * y2_stride,
                       0, s_deq, 24u, s_mme);
            pl.add_mme(tm2, sc_.moe_act_exp + uint64_t(k1) * a_stride,
                       s_w2_pair[buf] + kW2Bytes, sc_.moe_y_w2 + uint64_t(k1) * y2_stride,
                       0, -1, 0u, s_mme);

            if (p == 1u) {
                DirectTpcTensor t_swb[8] = {
                    t3(sc_.moe_y_w13 + uint64_t(k_swa) * y13_stride, DType::BF16, 2 * kInterDim, m_cap, 2u),
                    t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                    t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                    t2(sc_.moe_meta, DType::I32, 128u, 2u),
                    t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap_w2, e_loc_u),
                    t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                };
                const uint32_t s_f8b[4] = {f32_bits(kSwigluLimit), k_swa, 2u, 0x400u | sw_hilo | 3u};
                pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swb, s_f8b, {24u, 1, 1, 1, 1},
                                0, 24, -1, 0u, s_swb);
            }
        }

        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
        const uint64_t ovf_act_f8 = sc_.moe_act;
        const uint64_t ovf_act_sc = align256_u(sc_.moe_act + uint64_t(kInterDim) * uint64_t(kTopK) * uint64_t(UK));
        DirectTpcTensor t_up[11] = {
            t2(sc_.x_glob_fp8, DType::U8, kDim, UK),
            t2(sc_.moe_x_scale, DType::F32, 64u, UK),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_route_cnt, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UK),
            t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
            t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
            t2(w13_c_code_addr_[l_sram], DType::U8, 2 * kInterDim, e_all),
            t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
            t3(ovf_act_f8, DType::U8, kInterDim, kTopK, UK),
            t3(ovf_act_sc, DType::F32, 32u, kTopK, UK),
        };
        pl.add_tpc_grid(k_.mxfp4_vmoe_f8_up, t_up, s_lim, {24u, 1, 1, 1, 1}, 0, 24, -1, 0u, s_ovf_up);

        DirectTpcTensor t_dn[9] = {
            t3(ovf_act_f8, DType::U8, kInterDim, kTopK, UK),
            t3(ovf_act_sc, DType::F32, 32u, kTopK, UK),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_route_cnt, DType::I32, 64),
            t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
            t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
            t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
            t2(w2_c_scale_addr_[l_sram], DType::BF16, kDim, e_all),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UK),
        };
        pl.add_tpc_grid(k_.mxfp4_vmoe_f8_dn, t_dn, {}, {24u, 1, 1, 1, 1}, 0, 24, s_ovf_up, 24u, s_w2_tail);

        const uint32_t c1_rd_acc = dc.direct_shared ? 0x100u : 0u;
        DirectTpcTensor t_rd[10] = {
            t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap_w2, e_loc_u),
            t2(w2_c_scale_addr_[l_sram], DType::BF16, kDim, e_all),
            t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
            t2(sc_.idx_local, DType::I32, kTopK, UK),
            t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UK),
            t2(y_moe_dst, DType::BF16, kDim, UK),
            t1(sc_.moe_meta, DType::I32, 384u),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UK),
            t2(sc_.idx_glob, DType::I32, kTopK, UK),
            t1(sc_.moe_route_cnt, DType::I32, 64),
        };
        const uint32_t s_rd[2] = {2u | c1_rd_acc | rd_hilo | 0x800u /*indirect_ge=1*/, 0u};
        pl.add_tpc_grid(k_.moe_mme_reduce_f8_ovf, t_rd, s_rd, {UK << 2, 1, 1, 1, 1},
                        0, 24, s_w2_tail, 4u * tm2.signal_count + 24u, -1);
        if (rt_.device_tick_enabled()) pl.set_prof_tag("c1w_zb_sram_moe_K" + std::to_string(K));
        pl.prepare();
        if (any_wht64_sram()) {
            wb.c1_zb_w13_wht64 = std::make_unique<DirectPlan>(rt_);
            auto& plw = *wb.c1_zb_w13_wht64;
            if (cfg_.dsv41_mme_merge) plw.set_mme_merge(true);
            const uint32_t m_cap_w2_w = 8u;
            const MmeTemplate& tm2_w = mme_moe2_f8_t8_;
            const uint64_t a_stride_w  = uint64_t(m_cap_w2_w) * uint64_t(kInterDim);
            const uint64_t y2_stride_w = uint64_t(m_cap_w2_w) * uint64_t(kDim) * 2ull;
            const uint32_t ks_wht = dsv41_mxfp4_deq_wht_ksplits(3u, layer_wht_rot_, /*write_cscale=*/false, /*slot_idx=*/0);
            for (uint32_t k = 0; k < k_sram; ++k) {
                const uint32_t buf = k & 1u;
                const int s_deq = int(k);
                const int s_mme = (k + 2u < k_sram) ? int(k_sram + k)
                                : ((k + 2u == k_sram) ? s_mme13_penult : s_mme13_last);
                const int w_deq = (k < 2u) ? -1 : int(k_sram + (k - 2u));
                const uint32_t c_deq = (k < 2u) ? 0u : mme_moe13_f8_t8_.signal_count;
                DirectTpcTensor td[5] = {
                    t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                    t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                    t2(w13_c_code_addr_[l_sram], DType::U8, 2 * kInterDim, e_all),
                    t1(sc_.moe_meta, DType::I32, e_loc_u),
                    t2(s_w13[buf], DType::U8, 2 * kInterDim, kDim),
                };
                const uint32_t sd[3] = {0u, k, 4u};
                plw.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {18u * 4u, 1, 1, 1, 1},
                                 0, 24, w_deq, c_deq, s_deq);
                plw.end_mme_stage();
                plw.add_mme(mme_moe13_f8_t8_, sc_.moe_x_exp + uint64_t(k) * x_stride,
                            s_w13[buf], sc_.moe_y_w13 + uint64_t(k) * y13_stride,
                            0, s_deq, 24u, s_mme);
            }
            DirectTpcTensor t_swa_w[8] = {
                t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, m_cap, k_swa),
                t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                t2(sc_.moe_meta, DType::I32, 128u, 2u),
                t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap_w2_w, e_loc_u),
                t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
            };
            const uint32_t s_f8a_w[4] = {f32_bits(kSwigluLimit), 0u, k_swa, dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) | 0x400u | 2u};
            plw.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swa_w, s_f8a_w, {24u, 1, 1, 1, 1},
                             0, 24, -1, 0u, s_swa);
            for (uint32_t p = 0; p < p_sram; ++p) {
                const uint32_t buf = p & 1u;
                const int s_deq = s_deq2_base + int(p);
                const int s_mme = (p + 2u < p_sram) ? (s_mme2_base + int(p)) : s_w2_tail;
                const int w_deq = (p == 0u) ? s_mme13_penult
                                : ((p == 1u) ? s_mme13_last : (s_mme2_base + int(p - 2u)));
                const uint32_t c_deq = (p < 2u) ? mme_moe13_f8_t8_.signal_count
                                                : (2u * tm2_w.signal_count);
                const uint32_t k0 = p * 2u;
                const uint32_t k1 = p * 2u + 1u;
                DirectTpcTensor td0[5] = {
                    t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                    t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                    t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                    t1(sc_.moe_meta, DType::I32, e_loc_u),
                    t2(s_w2_pair[buf], DType::U8, kDim, kInterDim),
                };
                const uint32_t sd0[3] = {0u, k0, ks_wht};
                plw.add_tpc_grid(k_.mxfp4_deq_f8_143, td0, sd0, {20u * 3u, 1, 1, 1, 1},
                                 0, 24, w_deq, c_deq, s_deq);
                DirectTpcTensor td1[5] = {
                    t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                    t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                    t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                    t1(sc_.moe_meta, DType::I32, e_loc_u),
                    t2(s_w2_pair[buf] + kW2Bytes, DType::U8, kDim, kInterDim),
                };
                const uint32_t sd1[3] = {0u, k1, ks_wht};
                plw.add_tpc_grid(k_.mxfp4_deq_f8_143, td1, sd1, {20u * 3u, 1, 1, 1, 1},
                                 0, 24, -1, 0u, s_deq);
                plw.end_mme_stage();
                plw.add_mme(tm2_w, sc_.moe_act_exp + uint64_t(k0) * a_stride_w,
                            s_w2_pair[buf], sc_.moe_y_w2 + uint64_t(k0) * y2_stride_w,
                            0, s_deq, 48u, s_mme);
                plw.add_mme(tm2_w, sc_.moe_act_exp + uint64_t(k1) * a_stride_w,
                            s_w2_pair[buf] + kW2Bytes, sc_.moe_y_w2 + uint64_t(k1) * y2_stride_w,
                            0, -1, 0u, s_mme);
                if (p == 1u) {
                    DirectTpcTensor t_swb_w[8] = {
                        t3(sc_.moe_y_w13 + uint64_t(k_swa) * y13_stride, DType::BF16, 2 * kInterDim, m_cap, 2u),
                        t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                        t2(sc_.moe_exp_sx, DType::F32, 256, e_loc_u),
                        t2(sc_.moe_meta, DType::I32, 128u, 2u),
                        t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap_w2_w, e_loc_u),
                        t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                    };
                    const uint32_t s_f8b_w[4] = {f32_bits(kSwigluLimit), k_swa, 2u, dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) | 0x400u | 3u};
                    plw.add_tpc_grid(k_.moe_sram_swiglu_f8, t_swb_w, s_f8b_w, {24u, 1, 1, 1, 1},
                                     0, 24, -1, 0u, s_swb);
                }
            }
            // Overflow (>k_sram experts): exact BF16 mxfp4_vmoe_up/dn (reads raw MXFP4, never rotated w2_c_code!)
            DirectTpcTensor t_up_w[7] = {
                t2(sc_.x_norm, DType::BF16, kDim, UK),
                t2(sc_.moe_grp, DType::I32, 384, 4),
                t1(sc_.moe_route_cnt, DType::I32, 64),
                t2(sc_.top_w, DType::F32, kTopK, UK),
                t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UK),
            };
            plw.add_tpc_grid(k_.mxfp4_vmoe_up, t_up_w, s_lim, {24u, 1, 1, 1, 1}, 0, 24, -1, 0u, s_ovf_up);
            DirectTpcTensor t_dn_w[6] = {
                t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UK),
                t2(sc_.moe_grp, DType::I32, 384, 4),
                t1(sc_.moe_route_cnt, DType::I32, 64),
                t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UK),
            };
            plw.add_tpc_grid(k_.mxfp4_vmoe_dn, t_dn_w, {}, {24u, 1, 1, 1, 1}, 0, 24, s_ovf_up, 24u, s_w2_tail);
            DirectTpcTensor t_rd_w[10] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap_w2_w, e_loc_u),
                t2(w2_c_scale_addr_[l_sram], DType::BF16, kDim, e_all),
                t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc_u),
                t2(sc_.idx_local, DType::I32, kTopK, UK),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UK),
                t2(y_moe_dst, DType::BF16, kDim, UK),
                t1(sc_.moe_meta, DType::I32, 384u),
                t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UK),
                t2(sc_.idx_glob, DType::I32, kTopK, UK),
                t1(sc_.moe_route_cnt, DType::I32, 64),
            };
            const uint32_t s_rd_w[2] = {2u | c1_rd_acc | 0x800u /*indirect_ge=1*/, 0u};
            plw.add_tpc_grid(k_.moe_mme_reduce_f8_ovf, t_rd_w, s_rd_w, {UK << 2, 1, 1, 1, 1},
                             0, 24, s_w2_tail, 4u * tm2_w.signal_count + 24u, -1);
            if (rt_.device_tick_enabled()) plw.set_prof_tag("c1w_zb_sram_moe_wht64_K" + std::to_string(K));
            plw.prepare();
        }
    }

    // 4. Post-MoE plans (Phase 8 W2.0: 1 nonorm + 2 DB-patched plans instead of 40 -> -1.1 MiB!)
    const bool c1_ver_ag = dc.c1_ver_ag;
    if (c1_mega_seam_b) {
        const bool c1_1p_safe = (c1_dense_1pass_ >= 1);
        const bool hilo_qkv = layer_dense_hilo(0, kDenseHiloBitWqkv, use_hbm_fp8_dense_hilo_ && !c1_1p_safe);
        const uint32_t hm_qkv = hilo_qkv ? 2u : 1u;
        const bool need_xnorm_f8 = use_fp8_wqa_ || use_fp8_wkv_;
        const uint32_t W = uint32_t(cfg_.world_size);
        const bool c1_packed_ag = is_dp2_tp4() && c1_zb_mme && c1_use_ep8_ag() && c1_ver_ag;
        const uint32_t c1_ag_stride_e = 2u * UK * uint32_t(kDim);
        const uint64_t c1_packed_aux_addr = sc_.y_moe_ag + uint64_t(UK) * uint64_t(kDim) * 2ull;

        // 4a. Shared nonorm plan (covers l == 0, 13, 39 with 0 patches!)
        wb.verify_post_moe_nonorm = std::make_unique<DirectPlan>(rt_);
        if (c1_packed_ag) {
            DirectTpcTensor t_sub_p = t3(sc_.y_moe_ag, DType::BF16, kDim, UK, W);
            t_sub_p.strides[0] = 1u; t_sub_p.strides[1] = kDim; t_sub_p.strides[2] = c1_ag_stride_e;
            DirectTpcTensor t_aux_p = t3(c1_packed_aux_addr, DType::BF16, kDim, UK, uint32_t(tp_size_));
            t_aux_p.strides[0] = 1u; t_aux_p.strides[1] = kDim; t_aux_p.strides[2] = c1_ag_stride_e;
            DirectTpcTensor t_hp[6] = {
                t_sub_p,
                t_aux_p,
                t3(sc_.h, DType::BF16, kDim, 4, UK),
                t2(sc_.hc_post, DType::F32, 4, UK),
                t2(sc_.hc_comb, DType::F32, 16, UK),
                t3(sc_.h, DType::BF16, kDim, 4, UK),
            };
            const uint32_t s_hp[1] = {1u | 4u | 32u};
            wb.verify_post_moe_nonorm->add_tpc_grid(k_.hc_post, t_hp, s_hp, {40u * UK, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        } else {
            emit_layer_post_moe(*wb.verify_post_moe_nonorm, 0, K, false, false, -1, c1_ver_ag,
                                false, -1, false, /*no_aux=*/true);
        }
        if (rt_.device_tick_enabled()) wb.verify_post_moe_nonorm->set_prof_tag("c1w_post_moe_nonorm");
        wb.verify_post_moe_nonorm->prepare();

        // 4b. Double-buffered DB-patched do_norm plans (covers all 37 norm layers via tag 0 = attn_norm!)
        const bool add_aux = c1_packed_ag;
        const uint64_t sub_addr = c1_ver_ag ? sc_.y_moe_ag : sc_.y_moe_sum;
        DirectTpcTensor t_sub = c1_ver_ag
            ? t3(sub_addr, DType::BF16, kDim, UK, W)
            : t2(sub_addr, DType::BF16, kDim, UK);
        DirectTpcTensor t_aux = c1_packed_ag
            ? t3(c1_packed_aux_addr, DType::BF16, kDim, UK, uint32_t(tp_size_))
            : t2(sc_.s_out, DType::BF16, kDim, UK);
        if (c1_packed_ag) {
            t_sub.strides[0] = 1u; t_sub.strides[1] = kDim; t_sub.strides[2] = c1_ag_stride_e;
            t_aux.strides[0] = 1u; t_aux.strides[1] = kDim; t_aux.strides[2] = c1_ag_stride_e;
        }
        const uint32_t mm_b_flags = (add_aux ? 1u : 0u)
            | (c1_ver_ag ? 16u : 0u)
            | 32u | 64u
            | (need_xnorm_f8 ? 128u : 0u)
            | ((need_xnorm_f8 && hilo_qkv) ? 256u : 0u)
            | (c1_packed_ag ? 1024u : 0u);
        const uint32_t s_mm_b[2] = {mm_b_flags, f32_bits(kNormEps)};
        const int tt_mm_b[13] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1};
        const bool use_wb_s24 = !need_xnorm_f8 && (UK <= 12u) && (k_.mega_mhc_s24 != 0);
        for (int db = 0; db < 2; ++db) {
            wb.verify_post_moe_db[db] = std::make_unique<DirectPlan>(rt_);
            if (use_wb_s24) {
                DirectTpcTensor t_s24[12] = {
                    t_sub,
                    t_aux,
                    t3(sc_.h, DType::BF16, kDim, 4, UK),
                    t2(sc_.hc_post, DType::F32, 4, UK),
                    t2(sc_.hc_comb, DType::F32, 16, UK),
                    t3(sc_.h, DType::BF16, kDim, 4, UK),
                    t2(sc_.pre_mix_a, DType::F32, 4, UK),
                    t1(shared_w_->addr("l2.attn_norm"), DType::BF16, kDim),
                    t2(sc_.x_norm, DType::BF16, kDim, UK),
                    t2(sc_.x_ffn_f8, DType::U8, kDim, hm_qkv * UK),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UK),
                    t3(sc_.sh_act_scale, DType::F32, 64, 8, UK),
                };
                const uint32_t s24_base = (add_aux ? 1u : 0u) | (c1_ver_ag ? 16u : 0u) | (c1_packed_ag ? 1024u : 0u);
                const uint32_t s_a[2] = {s24_base | (0u << 12), f32_bits(kNormEps)};
                const uint32_t s_b[2] = {s24_base | (1u << 12), f32_bits(kNormEps)};
                const int tt_b[12] = {-1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1};
                SobTracker sob_pm;
                sob_pm.add_tpc(*wb.verify_post_moe_db[db], k_.mega_mhc_s24, t_s24, s_a, 4u * UK);
                sob_pm.add_tpc(*wb.verify_post_moe_db[db], k_.mega_mhc_s24, t_s24, s_b, 4u * UK,
                               /*is_final=*/true, -2, 0, 24, tt_b);
            } else {
                DirectTpcTensor t_mm_b[13] = {
                    t_sub,
                    t_aux,
                    t3(sc_.h, DType::BF16, kDim, 4, UK),
                    t2(sc_.hc_post, DType::F32, 4, UK),
                    t2(sc_.hc_comb, DType::F32, 16, UK),
                    t3(sc_.h, DType::BF16, kDim, 4, UK),
                    t1(sc_.dense_x_scale_b, DType::F32, 64u),
                    t2(sc_.dense_x_scale_b, DType::F32, 64u, UK),
                    t2(sc_.pre_mix_a, DType::F32, 4, UK),
                    t1(shared_w_->addr("l2.attn_norm"), DType::BF16, kDim),
                    t2(sc_.x_norm, DType::BF16, kDim, UK),
                    t2(sc_.x_ffn_f8, DType::U8, kDim, hm_qkv * UK),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UK),
                };
                wb.verify_post_moe_db[db]->add_tpc_grid(k_.mega_mhc_f8, t_mm_b, s_mm_b,
                                                        {UK, 1, 1, 1, 1}, 0, 24, -1, 0, -1,
                                                        0xa, tt_mm_b);
            }
            if (rt_.device_tick_enabled()) wb.verify_post_moe_db[db]->set_prof_tag("c1w_post_moe_db" + std::to_string(db));
            wb.verify_post_moe_db[db]->prepare();
        }
    } else {
        wb.verify_post_moe = std::make_unique<DirectPlan>(rt_);
        emit_layer_post_moe(*wb.verify_post_moe, 0, K, false, false, -1, c1_ver_ag,
                            false, -1, false, /*no_aux=*/true);
        wb.verify_post_moe->prepare();
    }

    // 5. LM Head + TP4 Argmax Reduce + Commit Plan
    wb.verify_head = std::make_unique<DirectPlan>(rt_);
    wb.verify_head_is_two_stage = emit_lmhead_plan(*wb.verify_head, K,
                                                   (K == 8) ? mme_lmhead_tp4_t8_ : mme_lmhead_tp4_t12_,
                                                   (K == 8) ? &mme_lmhead_tp4_f8_t8_ : &mme_lmhead_tp4_f8_t12_);
    if (rt_.device_tick_enabled()) wb.verify_head->set_prof_tag("c1w_lmhead_K" + std::to_string(K));
    wb.verify_head->prepare();

    wb.verify_argmax_reduce = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_rd[7] = {
            t2(sc_.h_norm, DType::BF16, kDim, 1),
            t2(shared_w_->addr("head.weight"), DType::BF16, kDim, uint32_t(tp4_vocab())),
            t3(sc_.dfly_cand_ids, DType::I32, 256u, kBlockSize, 1),
            t3(sc_.tp4_ag_recv, DType::F32, 64, UK, 4u),
            t3(sc_.argmax_idx, DType::I32, 64, 24, UK),
            t1(sc_.markov_prev, DType::I32, 64u),
            t1(sc_.dfly_out_toks, DType::I32, UK),
        };
        const uint32_t s_rd[2] = {uint32_t(-1), 4u};
        wb.verify_argmax_reduce->add_tpc_grid(k_.dfly_cand_lmhead, t_rd, s_rd,
                                              {UK, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        if (rt_.device_tick_enabled()) wb.verify_argmax_reduce->set_prof_tag("c1w_argmax_K" + std::to_string(K));
        wb.verify_argmax_reduce->prepare();
    }

    if (!g1) {
        wb.commit_plan = std::make_unique<DirectPlan>(rt_);
        emit_commit_plan(*wb.commit_plan, /*B_local=*/1, /*single_slot_c1=*/true, /*k_ver_override=*/K);
        wb.commit_plan->prepare();
    }

    wb.built = true;
    if (cfg_.rank == 0) {
        const uint64_t cp_after = rt_.code_pool_used_bytes();
        const int64_t delta_b = int64_t(cp_after) - int64_t(cp_before);
        std::printf("[dsv41][CODE_POOL] bucket=B1_c1_wide K=%d delta=%+.1f KiB (total=%.2f MiB / 85.00 MiB)\n",
                    K, double(delta_b) / 1024.0, double(cp_after) / double(1ull << 20));
    }
}


void Dsv41Engine::prepare_dspark_c1_t12() {
    if (!c1_t12_supported()) throw std::runtime_error("dsv41: C1 T=12 verify not supported in this config");
    prepare_dspark_dp(/*B_local=*/2, /*allow_c1_t12=*/true);
    auto& dc = dspark_c1_;
    if (dc.t12_built) return;
    dc.commit_plan_t12 = std::make_unique<DirectPlan>(rt_);
    emit_commit_plan(*dc.commit_plan_t12, /*B_local=*/1, /*single_slot_c1=*/true, /*k_ver_override=*/12);
    dc.commit_plan_t12->prepare();
    dc.t12_built = true;
}

void Dsv41Engine::ensure_dspark_c1_t12_ctx(int ctx_bucket) {
    auto& dc = dspark_c1_;
    if (dc.t12_ctx_built[ctx_bucket]) return;
    const int bi2 = dp_bucket_index(2);
    auto& bk = dspark_dp_[bi2];
    const bool use_pre_db = bk.use_sram_moe && use_tp4_dense_ && use_hbm_bf16_dense_ && use_p4_fused_path_ &&
                            (rt_.sram_usable() >= (45ull << 20)) && kv_.compact_cmp && (tp4_woa_grps() == 2);
    const uint64_t ctx_need = use_pre_db
                                  ? ((ctx_bucket == 3) ? (3072ull << 10) : (2560ull << 10))
                                  : ((ctx_bucket == 3) ? (6656ull << 10) : (5376ull << 10));
    ensure_code_pool_headroom(ctx_need, bi2, nullptr, ctx_bucket, /*allow_pf=*/true);
    const uint64_t cp_before = rt_.code_pool_used_bytes();
    const bool pack_fp8_ag = bk.use_sram_moe && bk.use_fp8_ag;
    const bool dp_mega_seam_b = use_tp4_dense_ && use_c1_mega_mhc_ && use_hbm_bf16_dense_ &&
                                use_p4_fused_path_;
    const bool use_solo = kv_.has_solo_region();
    if (use_pre_db) {
        const bool db_skip_norm = dp_mega_seam_b;
        for (int db = 0; db < 2; ++db) {
            dc.verify_pre_t12_r2_db[ctx_bucket][db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*dc.verify_pre_t12_r2_db[ctx_bucket][db], 3, /*B_local=*/1,
                                  /*include_c1_moe=*/false, ctx_bucket, 0, pack_fp8_ag, false, 0,
                                  db_skip_norm, /*single_slot_t12=*/true, use_solo, /*pre_db_patch=*/true);
            dc.verify_pre_t12_r2_db[ctx_bucket][db]->prepare();

            dc.verify_pre_t12_r1_db[ctx_bucket][db] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*dc.verify_pre_t12_r1_db[ctx_bucket][db], 21, /*B_local=*/1,
                                  /*include_c1_moe=*/false, ctx_bucket, 0, pack_fp8_ag, false, 0,
                                  db_skip_norm, /*single_slot_t12=*/true, use_solo, /*pre_db_patch=*/true);
            dc.verify_pre_t12_r1_db[ctx_bucket][db]->prepare();
        }
    }
    for (int l = 0; l < 40; ++l) {
        const bool skip_pre_norm = dp_mega_seam_b && (l > 0) && (l != 1) && (l != 14);
        const int ii = (ctx_bucket == 3) ? index_source_ordinal(l) : -1;
        const bool is_special_idx = (ii >= 0) || (dfly2_enabled_ && (l == 28 || l == 32 || l == 36));
        if (ii >= 0 && kv_.host_offload) {
            dc.verify_pre_t12_idx_topk[ii] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*dc.verify_pre_t12_idx_topk[ii], l, /*B_local=*/1, /*include_c1_moe=*/false,
                                  ctx_bucket, /*idx_split=*/3, false, false, 0, skip_pre_norm, /*single_slot_t12=*/true,
                                  use_solo);
            dc.verify_pre_t12_idx_topk[ii]->prepare();

            dc.verify_pre_t12_idx_b[ii] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*dc.verify_pre_t12_idx_b[ii], l, /*B_local=*/1, /*include_c1_moe=*/false,
                                  ctx_bucket, /*idx_split=*/4, pack_fp8_ag, false, 0, false, /*single_slot_t12=*/true,
                                  use_solo);
            dc.verify_pre_t12_idx_b[ii]->prepare();
        } else if (use_pre_db && verify_pre_db_layer_eligible(l, Dsv41KvCache::kv_src_slot(l), is_special_idx)) {
            continue;
        } else {
            dc.verify_pre_t12[l][ctx_bucket] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre(*dc.verify_pre_t12[l][ctx_bucket], l, /*B_local=*/1, /*include_c1_moe=*/false,
                                  ctx_bucket, 0, pack_fp8_ag, false, 0, skip_pre_norm, /*single_slot_t12=*/true,
                                  use_solo);
            dc.verify_pre_t12[l][ctx_bucket]->prepare();
        }
    }
    dc.t12_ctx_built[ctx_bucket] = true;
    if (cfg_.rank == 0) {
        const uint64_t cp_after = rt_.code_pool_used_bytes();
        const int64_t delta_b = int64_t(cp_after) - int64_t(cp_before);
        std::printf("[dsv41][CODE_POOL] bucket=B1_t12 phase=ctx cb=%d delta=%+.1f KiB (total=%.2f MiB / 85.00 MiB)\n",
                    ctx_bucket, double(delta_b) / 1024.0, double(cp_after) / double(1ull << 20));
    }
}


}  // namespace g2m
