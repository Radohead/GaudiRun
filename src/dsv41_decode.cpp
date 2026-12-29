#include "dsv41_internal.hpp"

namespace g2m {
using namespace dsv41_detail;

void Dsv41Engine::build_decode_plans() {
    if (dec_plans_built_) return;
    // 1. Embed init (T=1)
    dec_embed_ = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_em[4] = {
            t1(sc_.tok_ids, DType::I32, 1),
            t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
            t3(sc_.h, DType::BF16, kDim, 4, 1),
            t2(sc_.pre_mix_a, DType::F32, 4, 1),
        };
        dec_embed_->add_tpc_grid(k_.embed_init, t_em, {}, {40u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        dec_embed_->prepare();
    }

    // 2. 40 Layers
    const bool g1 = is_dp2_tp4() && (dp_rank_ == 1);
    for (int l = 0; l < 40; ++l) {
        auto& dl = dec_layers_[l];
        const bool is_r2_src = (l == 2 || l == 8 || l == 14);
        if (g1) {
            dec_pre_g1_[l] = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_pre_g1(*dec_pre_g1_[l], l, 1);
            dec_pre_g1_[l]->prepare();
        } else {
            dl.pre_moe[0] = std::make_unique<DirectPlan>(rt_);
            emit_layer_pre_moe(*dl.pre_moe[0], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/false, 0, !use_tp4_dense_, 0,
                               /*use_mme_attn_lc=*/false, /*idx_split=*/0, /*short_ctx_mme=*/use_hbm_bf16_dense_);
            dl.pre_moe[0]->prepare();

            if (is_r2_src) {
                dl.pre_moe[1] = std::make_unique<DirectPlan>(rt_);
                emit_layer_pre_moe(*dl.pre_moe[1], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/true, 0, !use_tp4_dense_, 0,
                                   /*use_mme_attn_lc=*/false, /*idx_split=*/0, /*short_ctx_mme=*/use_hbm_bf16_dense_);
                dl.pre_moe[1]->prepare();
            }
        }

        if (use_tp4_dense_) {
            const bool dec1_ag = is_dp2_tp4() ? c1_use_ep8_ag() : tp4_use_ag(1);
            const bool tp8_wht_l = use_tp_w13_tb() && (fp8_w13_addr_[l] != 0) && use_moe_fp8_143_ && layer_uses_wht64(l);
            dl.post_attn = std::make_unique<DirectPlan>(rt_);
            emit_layer_post_attn(*dl.post_attn, l, 1, dec1_ag, /*include_moe=*/!tp8_wht_l,
                                 is_dp2_tp4() ? tp_size_ : -1);
            dl.post_attn->prepare();
        } else {
            dl.shared = std::make_unique<DirectPlan>(rt_);
            emit_layer_shared(*dl.shared, l, 1);
            dl.shared->prepare();
        }
    }
    if (use_tp4_dense_) {
        const bool dec1_ag = is_dp2_tp4() ? c1_use_ep8_ag() : tp4_use_ag(1);
        dec_post_moe_ = std::make_unique<DirectPlan>(rt_);
        emit_layer_post_moe(*dec_post_moe_, 0, 1, /*f32_moe_sum=*/false, /*fp8_sh2=*/false, -1,
                            /*ag_reduce=*/dec1_ag, /*comb_tr=*/false, -1, /*deinter_sub=*/false, /*no_aux=*/true);
        dec_post_moe_->prepare();
    } else if (use_fp8_sh2_) {
        for (int l = 0; l < 40; ++l) {
            dec_post_moe_l_[l] = std::make_unique<DirectPlan>(rt_);
            emit_layer_post_moe(*dec_post_moe_l_[l], l, 1, use_hcl_fp32_, /*fp8_sh2=*/true);
            dec_post_moe_l_[l]->prepare();
        }
    } else {
        dec_post_moe_ = std::make_unique<DirectPlan>(rt_);
        emit_layer_post_moe(*dec_post_moe_, 0, 1, use_hcl_fp32_, /*fp8_sh2=*/false, -1, use_small_t_ag_);
        dec_post_moe_->prepare();
    }

    // 3. Final Norm + Direct LM Head (TP4 sliced when use_tp4_dense_)
    dec_head_ = std::make_unique<DirectPlan>(rt_);
    if (use_tp4_dense_) {
        dec_head_is_two_stage_ = emit_lmhead_plan(*dec_head_, 1, mme_lmhead_tp4_t1_, &mme_lmhead_tp4_f8_t1_);
    } else {
        dec_head_is_two_stage_ = emit_lmhead_plan(*dec_head_, 1, mme_lmhead_t1_, &mme_lmhead_f8_t1_);
    }
    dec_head_->prepare();
    dec_plans_built_ = true;
}

void Dsv41Engine::ensure_decode_lc_plans() {
    if (dec_lc_built_) return;
    if (is_dp2_tp4() && dp_rank_ == 1) {
        dec_lc_built_ = true;
        return;
    }
    const bool use_mme_idx = use_hbm_bf16_dense_ && (rt_.sram_usable() >= (45ull << 20)) &&
                             (kv_.max_cmp_r2 >= 8192) && (!kv_.compact_idx || kv_.index_mirror);
    for (int l = 2; l < 40; ++l) {
        const bool is_r2_src = (l == 2 || l == 8 || l == 14);
        const int ii = index_source_ordinal(l);
        if (ii >= 0 && (use_mme_idx || kv_.host_offload)) {
            if (use_mme_idx) {
                dec_lc_idx_a_[ii][0] = std::make_unique<DirectPlan>(rt_);
                emit_layer_pre_moe(*dec_lc_idx_a_[ii][0], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/false,
                                   0, /*include_moe=*/!use_tp4_dense_, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/1);
                dec_lc_idx_a_[ii][0]->prepare();
                if (is_r2_src) {
                    dec_lc_idx_a_[ii][1] = std::make_unique<DirectPlan>(rt_);
                    emit_layer_pre_moe(*dec_lc_idx_a_[ii][1], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/true,
                                       0, /*include_moe=*/!use_tp4_dense_, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/1);
                    dec_lc_idx_a_[ii][1]->prepare();
                }
            }
            if (kv_.host_offload) {
                const int topk_sp = use_mme_idx ? 5 : 3;
                dec_lc_idx_topk_[ii][0] = std::make_unique<DirectPlan>(rt_);
                emit_layer_pre_moe(*dec_lc_idx_topk_[ii][0], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/false,
                                   0, /*include_moe=*/false, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/topk_sp);
                dec_lc_idx_topk_[ii][0]->prepare();
                dec_lc_idx_b_[ii][0] = std::make_unique<DirectPlan>(rt_);
                emit_layer_pre_moe(*dec_lc_idx_b_[ii][0], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/false,
                                   0, /*include_moe=*/!use_tp4_dense_, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/4);
                dec_lc_idx_b_[ii][0]->prepare();
                if (is_r2_src) {
                    dec_lc_idx_topk_[ii][1] = std::make_unique<DirectPlan>(rt_);
                    emit_layer_pre_moe(*dec_lc_idx_topk_[ii][1], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/true,
                                       0, /*include_moe=*/false, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/topk_sp);
                    dec_lc_idx_topk_[ii][1]->prepare();
                    dec_lc_idx_b_[ii][1] = std::make_unique<DirectPlan>(rt_);
                    emit_layer_pre_moe(*dec_lc_idx_b_[ii][1], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/true,
                                       0, /*include_moe=*/!use_tp4_dense_, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/4);
                    dec_lc_idx_b_[ii][1]->prepare();
                }
            } else {
                dec_lc_idx_b_[ii][0] = std::make_unique<DirectPlan>(rt_);
                emit_layer_pre_moe(*dec_lc_idx_b_[ii][0], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/false,
                                   0, /*include_moe=*/!use_tp4_dense_, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/2);
                dec_lc_idx_b_[ii][0]->prepare();
                if (is_r2_src) {
                    dec_lc_idx_b_[ii][1] = std::make_unique<DirectPlan>(rt_);
                    emit_layer_pre_moe(*dec_lc_idx_b_[ii][1], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/true,
                                       0, /*include_moe=*/!use_tp4_dense_, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/2);
                    dec_lc_idx_b_[ii][1]->prepare();
                }
            }
        } else {
            dec_layers_lc_pre_[l][0] = std::make_unique<DirectPlan>(rt_);
            emit_layer_pre_moe(*dec_layers_lc_pre_[l][0], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/false,
                               0, /*include_moe=*/!use_tp4_dense_, /*kv_slot=*/0, /*use_mme_attn_lc=*/true);
            dec_layers_lc_pre_[l][0]->prepare();
            if (is_r2_src) {
                dec_layers_lc_pre_[l][1] = std::make_unique<DirectPlan>(rt_);
                emit_layer_pre_moe(*dec_layers_lc_pre_[l][1], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/true,
                                   0, /*include_moe=*/!use_tp4_dense_, /*kv_slot=*/0, /*use_mme_attn_lc=*/true);
                dec_layers_lc_pre_[l][1]->prepare();
            }
        }
    }
    if (use_mme_idx) {
        // Double-buffered patched T=1 16x8192 (128K!) Direct MME Indexer with 16 disjoint 1 MiB SRAM buffers (16 MiB total) + dynamic opt_mask (1..16)!
        // Zero MME waits, 16 SOBs, 384 monitors, every reduce signals chain_sob (-1) directly!
        // Tags: addr 0..15 = ik_tile[0..15], srf 0..15 = k_base[0..15], srf 16 = ratio
        const uint64_t idx_mme_def = kv_.index_mirror
                                         ? kv_.idx_mirror(3)
                                         : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(3, 0));
        for (int bi = 0; bi < 2; ++bi) {
            idx_mme_t1_64k_[bi] = std::make_unique<DirectPlan>(rt_);
            auto& pl = *idx_mme_t1_64k_[bi];
            SobTracker sob;
            const uint64_t d_sz = align_up(32ull * 8192ull * 4ull);
            uint64_t sp = align_up(rt_.sram_base());
            for (int ti = 0; ti < 16; ++ti) {
                const uint64_t s_d = sp;
                sp += d_sz;
                const int s_m = sob.next_sob++;
                pl.set_opt_id(ti);
                pl.add_mme(mme_d_idx_dot_t1_8192_, sc_.iq, idx_mme_def, s_d, 0,
                           -1, 0u, s_m, {-1, ti, -1, -1});
                DirectTpcTensor tr[5] = {
                    t3(s_d, DType::F32, 8192u, kIdxHeads, 1u),
                    t2(sc_.iw, DType::F32, kIdxHeads, 1u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t2(sc_.cand_cnt, DType::I32, 64u, 1u),
                    t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride, 1u),
                };
                const uint32_t sr[5] = {0u, uint32_t(ti * 8192), 1u, 0u, 0u};
                const int st[5] = {-1, ti, 16, -1, -1};
                sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, 128u,
                                 s_m, mme_d_idx_dot_t1_8192_.signal_count, -1, 24, {}, st);
            }
            pl.set_opt_id(-1);
            pl.prepare();
        }
        // Double-buffered T=1 24-TPC exact tail scorer for rem <= 512 keys (tags: addr 0 = ik_cache, srf 0 = ratio, srf 2 = j_start<<2)
        for (int bi = 0; bi < 2; ++bi) {
            idx_tail_t1_[bi] = std::make_unique<DirectPlan>(rt_);
            auto& pl = *idx_tail_t1_[bi];
            DirectTpcTensor t_isc[7] = {
                t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, 1u),
                t2(idx_mme_def, DType::BF16, kIdxDim, uint32_t(kv_.stream_idx_mirror ? kv_.idx_mirror_cap : kv_.max_cmp_r1)),
                t2(sc_.iw, DType::F32, kIdxHeads, 1u),
                t1(sc_.pos_buf, DType::I32, 1u),
                t2(sc_.cand_blocks, DType::I32, 2048u, 1u),
                t2(sc_.cand_cnt, DType::I32, 64u, 1u),
                t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride, 1u),
            };
            const uint32_t s_isc[3] = {1u, 0u, 0u};
            const int tt[7] = {-1, 0, -1, -1, -1, -1, -1};
            const int st[3] = {0, -1, 2};
            pl.add_tpc_grid(k_.indexer_score, t_isc, s_isc, {24u, 1, 1, 1, 1},
                            0, 24, -1, 0, -1, 0xa, tt, 0, st);
            pl.prepare();
        }
        // Shared T=1 streaming 64K-segment Top-K plan (~5 KiB code_pool; srf tag 0=ratio, 1=cand_mode|0x200|(seg<<16))
        if (use_pf_stream_idx_) {
            idx_topk_stream_t1_ = std::make_unique<DirectPlan>(rt_);
            auto& pl = *idx_topk_stream_t1_;
            SobTracker sob;
            DirectTpcTensor t_p1[8] = {
                t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride, 1u),
                t1(sc_.pos_buf, DType::I32, 1u),
                t2(sc_.cand_blocks, DType::I32, 2048u, 1u),
                t2(sc_.cand_cnt, DType::I32, 64u, 1u),
                t2(sc_.cand_bmax, DType::F32, sc_.cand_bmax_stride, 1u),
                t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, 1u),
                t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, 1u),
                t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, 1u),
            };
            const uint32_t s_p1_0[6] = {1u, 0u, 0x200u, uint32_t(kIdxTopK), 2048u, 0u};
            const uint32_t s_p1_1[6] = {1u, 0u, 0x200u, uint32_t(kIdxTopK), 2048u, 1u};
            const int st_p1[6] = {0, -1, 1, -1, -1, -1};
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_0, 24u, false, -2, 0, 24, {}, st_p1);
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_1, 24u, false, -2, 0, 24, {}, st_p1);
            DirectTpcTensor t_p2[10] = {
                t1(sc_.pos_buf, DType::I32, 1u),
                t2(sc_.cand_blocks, DType::I32, 2048u, 1u),
                t2(sc_.cand_cnt, DType::I32, 64u, 1u),
                t2(sc_.cand_bmax, DType::F32, sc_.cand_bmax_stride, 1u),
                t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, 1u),
                t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, 1u),
                t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, 1u),
                t2(sc_.c_idxs, DType::I32, kIdxTopK, 1u),
                t2(sc_.stream_topk_val, DType::F32, kIdxTopK, 1u),
                t2(sc_.stream_cand_val, DType::F32, 2048u, 1u),
            };
            sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_0, 1u, false, -2, 0, 24, {}, st_p1);
            sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_1, 1u, true, -2, 0, 24, {}, st_p1);
            pl.prepare();
        }
        // Zero-patch T=1 pruned Direct MME Indexer (L24..36 >16K, always kv_owner=3!):
        // pack_cand_k -> 2x d_idx_dot_t1_8192 -> single fused balanced reduce (is_pruned=2, grid=256)!
        idx_mme_t1_pruned_ = std::make_unique<DirectPlan>(rt_);
        {
            auto& pl = *idx_mme_t1_pruned_;
            SobTracker sob;
            const uint64_t s_k  = align_up(rt_.sram_base());
            const uint64_t s_d0 = align_up(s_k + 16384ull * kIdxDim * 2ull);
            const uint64_t s_d1 = align_up(s_d0 + 32ull * 8192ull * 4ull);
            const int s_pk = sob.next_sob++;
            uint32_t c_pk = 0u;
            const uint32_t spk[3] = {0u, 1u, 0u};
            const uint32_t spk_v2[4] = {0u, 1u, 0u, kv_.paged_idx ? slot_fold_const(0) : kSlotFoldLegacy};
            if (kv_.compact_idx) {
                DirectTpcTensor tpk[7] = {
                    t_idx_data_quad(kv_, 3, 0, 1u),
                    t_idx_sc_quad(kv_, 3, 0, 1u),
                    t2(sc_.cand_blocks, DType::I32, 2048u, 1u),
                    t2(sc_.cand_cnt, DType::I32, 64u, 1u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t2(s_k, DType::BF16, kIdxDim, 16384u),
                    t_idx_pt(kv_, 3, sc_.pos_buf),
                };
                c_pk = sob.add_tpc_into(pl, k_.indexer_pack_cand_k_f4, tpk, spk_v2, 24u, -1, 0u, s_pk, 24);
            } else {
                DirectTpcTensor tpk[5] = {
                    t3(kv_.idx_addr(3, 0), DType::BF16, kIdxDim, uint32_t(kv_.max_cmp_r1), 1u),
                    t2(sc_.cand_blocks, DType::I32, 2048u, 1u),
                    t2(sc_.cand_cnt, DType::I32, 64u, 1u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t2(s_k, DType::BF16, kIdxDim, 16384u),
                };
                c_pk = sob.add_tpc_into(pl, k_.indexer_pack_cand_k, tpk, spk, 24u, -1, 0u, s_pk, 24);
            }

            const int s_m_all = sob.next_sob++;
            pl.add_mme(mme_d_idx_dot_t1_8192_, sc_.iq, s_k, s_d0, 0, s_pk, c_pk, s_m_all);
            pl.add_mme(mme_d_idx_dot_t1_8192_, sc_.iq, s_k + 8192ull * kIdxDim * 2ull, s_d1, 0, -1, 0u, s_m_all);
            const uint32_t cm = mme_d_idx_dot_t1_8192_.signal_count;
            DirectTpcTensor tr[5] = {
                t3(s_d0, DType::F32, 8192u, kIdxHeads, 2u),
                t2(sc_.iw, DType::F32, kIdxHeads, 1u),
                t1(sc_.pos_buf, DType::I32, 1u),
                t2(sc_.cand_cnt, DType::I32, 64u, 1u),
                t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride, 1u),
            };
            const uint32_t sr[5] = {0u, 0u, 1u, 0u, 2u /*is_pruned=2 fused single launch*/};
            sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, 256u, s_m_all, cm * 2u, -1);
            pl.prepare();
        }
    }
    dec_lc_built_ = true;
}

void Dsv41Engine::ensure_dp_b1_lc_plans() {
    auto& bk = dp_buckets_[0];
    if (bk.lc_built) return;
    ensure_decode_lc_plans();
    if (rt_.code_pool_used_bytes() > (110ull << 20)) {
        for (int other = 0; other < 4; ++other) {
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
            }
            for (int bi = 0; bi < kNumDsparkDpBuckets; ++bi) {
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
            }
        }
    }
    const bool use_mme_idx = (idx_mme_t1_64k_[0] != nullptr);
    for (int l = 2; l < 40; ++l) {
        const bool is_r2_src = (l == 2 || l == 8 || l == 14);
        const int ii = index_source_ordinal(l);
        if (ii >= 0 && kv_.host_offload) {
            const int topk_sp = use_mme_idx ? 5 : 3;
            bk.pre_attn_hk_a[ii][0] = std::make_unique<DirectPlan>(rt_);
            emit_layer_pre_moe(*bk.pre_attn_hk_a[ii][0], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/false,
                               0, /*include_moe=*/false, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/topk_sp);
            bk.pre_attn_hk_a[ii][0]->prepare();
            bk.pre_attn_hk_b[ii][0] = std::make_unique<DirectPlan>(rt_);
            emit_layer_pre_moe(*bk.pre_attn_hk_b[ii][0], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/false,
                               0, /*include_moe=*/false, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/4);
            bk.pre_attn_hk_b[ii][0]->prepare();
            if (is_r2_src) {
                bk.pre_attn_hk_a[ii][1] = std::make_unique<DirectPlan>(rt_);
                emit_layer_pre_moe(*bk.pre_attn_hk_a[ii][1], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/true,
                                   0, /*include_moe=*/false, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/topk_sp);
                bk.pre_attn_hk_a[ii][1]->prepare();
                bk.pre_attn_hk_b[ii][1] = std::make_unique<DirectPlan>(rt_);
                emit_layer_pre_moe(*bk.pre_attn_hk_b[ii][1], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/true,
                                   0, /*include_moe=*/false, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/4);
                bk.pre_attn_hk_b[ii][1]->prepare();
            }
        }
        if (use_mme_idx && ii >= 0) {
            bk.pre_attn_idx_a[ii][0] = std::make_unique<DirectPlan>(rt_);
            emit_layer_pre_moe(*bk.pre_attn_idx_a[ii][0], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/false,
                               0, /*include_moe=*/false, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/1);
            bk.pre_attn_idx_a[ii][0]->prepare();

            bk.pre_attn_idx_b[ii][0] = std::make_unique<DirectPlan>(rt_);
            emit_layer_pre_moe(*bk.pre_attn_idx_b[ii][0], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/false,
                               0, /*include_moe=*/false, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/2);
            bk.pre_attn_idx_b[ii][0]->prepare();

            if (is_r2_src) {
                bk.pre_attn_idx_a[ii][1] = std::make_unique<DirectPlan>(rt_);
                emit_layer_pre_moe(*bk.pre_attn_idx_a[ii][1], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/true,
                                   0, /*include_moe=*/false, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/1);
                bk.pre_attn_idx_a[ii][1]->prepare();

                bk.pre_attn_idx_b[ii][1] = std::make_unique<DirectPlan>(rt_);
                emit_layer_pre_moe(*bk.pre_attn_idx_b[ii][1], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/true,
                                   0, /*include_moe=*/false, /*kv_slot=*/0, /*use_mme_attn_lc=*/true, /*idx_split=*/2);
                bk.pre_attn_idx_b[ii][1]->prepare();
            }
        } else {
            bk.pre_attn_lc[l][0] = std::make_unique<DirectPlan>(rt_);
            emit_layer_pre_moe(*bk.pre_attn_lc[l][0], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/false,
                               0, /*include_moe=*/false, /*kv_slot=*/0, /*use_mme_attn_lc=*/true);
            bk.pre_attn_lc[l][0]->prepare();

            if (is_r2_src) {
                bk.pre_attn_lc[l][1] = std::make_unique<DirectPlan>(rt_);
                emit_layer_pre_moe(*bk.pre_attn_lc[l][1], l, 1, /*is_prefill=*/false, /*emit_r2_latent=*/true,
                                   0, /*include_moe=*/false, /*kv_slot=*/0, /*use_mme_attn_lc=*/true);
                bk.pre_attn_lc[l][1]->prepare();
            }
        }
    }
    bk.lc_built = true;
}

void Dsv41Engine::prepare_dp_bucket(int B_local) {
    if (B_local <= 0 || B_local > 16)
        throw std::invalid_argument("dsv41: decode_batch/dp_bucket supports B_local in {1,2,4,8,16}");
    if (B_local > cfg_.max_slots)
        throw std::invalid_argument("dsv41: B_local exceeds cfg.max_slots");
    const int bi = dp_bucket_index(B_local);
    auto& bk = dp_buckets_[bi];
    if (bk.built) return;
    ensure_code_pool_headroom(8ull << 20, -1, nullptr, -1, /*allow_pf=*/true);
    bk.B_local = B_local;

    const uint32_t UB = uint32_t(B_local);
    const int T_glob = dp_groups_ * B_local;
    const uint64_t x_moe_in = (dp_groups_ > 1) ? sc_.x_glob : sc_.x_norm;
    const uint64_t y_moe_out = (cfg_.world_size > 1)
                                   ? ((dp_groups_ > 1) ? sc_.y_moe_glob : sc_.y_moe_part)
                                   : sc_.y_moe_sum;
    const uint64_t dp2_elem_b = dp2_moe_f32() ? 4ull : 2ull;
    const uint64_t dp2_sh_dst = is_dp2_tp4()
        ? (sc_.y_moe_glob + uint64_t(dp_rank_) * uint64_t(B_local) * uint64_t(kDim) * dp2_elem_b)
        : 0ull;
    const uint64_t dp2_ysum = is_dp2_tp4()
        ? (sc_.y_moe_sum + uint64_t(dp_rank_) * uint64_t(B_local) * uint64_t(kDim) * dp2_elem_b)
        : 0ull;
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const uint32_t e_loc_u = uint32_t(ep_local_experts());
    const bool split_t1_shared = !use_tp4_dense_ && (B_local == 1) && use_t2;
    bk.use_dyn_moe = !use_tp4_dense_ && (B_local == 1) && use_t2 && use_hbm_fp8_moe_ && (T_glob == 8) &&
                     (int(e_loc_u) <= 64) && (rt_.sram_usable() >= (256ull << 10));

    // 1. Batched Embed Init (B_local streams)
    bk.embed = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_em[4] = {
            t1(sc_.tok_ids, DType::I32, UB),
            t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
            t3(sc_.h, DType::BF16, kDim, 4, UB),
            t2(sc_.pre_mix_a, DType::F32, 4, UB),
        };
        bk.embed->add_tpc_grid(k_.embed_init, t_em, {}, {40u * UB, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        bk.embed->prepare();
    }

    // 2. 40 Layers: pre_attn(B) + shared(B) + moe_glob/moe_prep(W*B) + post_moe(B)
    for (int l = 0; l < 40; ++l) {
        auto& dl = bk.layers[l];
        const bool is_r2_src = (l == 2 || l == 8 || l == 14);
        dl.pre_attn[0] = std::make_unique<DirectPlan>(rt_);
        emit_layer_dp_pre_attn(*dl.pre_attn[0], l, B_local, /*emit_r2_latent=*/false);
        dl.pre_attn[0]->prepare();

        if (B_local == 1 && is_r2_src) {
            dl.pre_attn[1] = std::make_unique<DirectPlan>(rt_);
            emit_layer_dp_pre_attn(*dl.pre_attn[1], l, 1, /*emit_r2_latent=*/true);
            dl.pre_attn[1]->prepare();
        }
        const int ii_hk = (B_local > 1 && kv_.host_offload) ? index_source_ordinal(l) : -1;
        if (ii_hk >= 0) {
            bk.pre_attn_hk_a[ii_hk][0] = std::make_unique<DirectPlan>(rt_);
            emit_layer_dp_pre_attn(*bk.pre_attn_hk_a[ii_hk][0], l, B_local, /*emit_r2_latent=*/false, /*idx_split=*/3);
            bk.pre_attn_hk_a[ii_hk][0]->prepare();
            bk.pre_attn_hk_b[ii_hk][0] = std::make_unique<DirectPlan>(rt_);
            emit_layer_dp_pre_attn(*bk.pre_attn_hk_b[ii_hk][0], l, B_local, /*emit_r2_latent=*/false, /*idx_split=*/4);
            bk.pre_attn_hk_b[ii_hk][0]->prepare();
        }

        if (use_tp4_dense_) {
            dl.post_attn = std::make_unique<DirectPlan>(rt_);
            emit_dp_layer_post_attn(*dl.post_attn, l, B_local);
            dl.post_attn->prepare();
        }
        if (split_t1_shared) {
            dl.shared_up = std::make_unique<DirectPlan>(rt_);
            emit_layer_shared_t1_up(*dl.shared_up, l);
            dl.shared_up->prepare();

            dl.shared_dn = std::make_unique<DirectPlan>(rt_);
            emit_layer_shared_t1_dn(*dl.shared_dn, l);
            dl.shared_dn->prepare();
        } else {
            dl.shared = std::make_unique<DirectPlan>(rt_);
            emit_layer_shared(*dl.shared, l, B_local, /*add_to_ymoe=*/use_tp4_dense_, dp2_sh_dst);
            dl.shared->prepare();
        }

        if (bk.use_dyn_moe) {
            dl.moe_prep = std::make_unique<DirectPlan>(rt_);
            emit_verify_layer_moe_prep(*dl.moe_prep, l, T_glob, x_moe_in, 8u, /*route_only=*/true);
            dl.moe_prep->prepare();
        } else if (use_tp_w13_tb() && (fp8_w13_addr_[l] != 0) && use_moe_fp8_143_ && layer_uses_wht64(l)) {
            dl.moe_glob.reset();  // Executed via run_tp8_wht_moe_dynamic (WHT-32 flat MME + SwiGLU_tp)
        } else {
            dl.moe_glob = std::make_unique<DirectPlan>(rt_);
            emit_layer_dp_moe_glob(*dl.moe_glob, l, T_glob, x_moe_in, y_moe_out);
            dl.moe_glob->prepare();
        }
    }
    if (bk.use_dyn_moe) {
        constexpr uint32_t dyn_m_cap = 8u;
        bk.moe_gather = std::make_unique<DirectPlan>(rt_);
        emit_moe_gather_plan(*bk.moe_gather, T_glob, dyn_m_cap, uint32_t(kTopK), e_loc_u);
        bk.moe_gather->prepare();

        bk.dyn_moe_set = std::make_unique<DirectDynMmeSet>(rt_, 4u, 64u, 512u << 10);
        // Fallback 2-stage plan (used when one expert half has 0 active experts)
        bk.dyn_moe_exec = std::make_unique<DirectPlan>(rt_);
        {
            auto& pe = *bk.dyn_moe_exec;
            pe.add_dyn_mme(bk.dyn_moe_set.get(), 0u, -1, 0);
            pe.set_next_dyn_wait(0);
            DirectTpcTensor t_sw[4] = {
                t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, dyn_m_cap, e_loc_u),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc_u),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_loc_u),
                t3(sc_.moe_act_exp, DType::U8, kInterDim, dyn_m_cap, e_loc_u),
            };
            const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
            pe.add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u * e_loc_u, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
            pe.add_dyn_mme(bk.dyn_moe_set.get(), 1u, 1, 2);
            pe.set_next_dyn_wait(1);
            const bool f32_moe = !use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1);
            DirectTpcTensor t_rd[4] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap, e_loc_u),
                t2(sc_.idx_local, DType::I32, kTopK, uint32_t(T_glob)),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(T_glob)),
                t2(y_moe_out, f32_moe ? DType::F32 : DType::BF16, kDim, uint32_t(T_glob)),
            };
            const uint32_t g_sh = (uint32_t(T_glob) >= 48u) ? 1u : 0u;
            const uint32_t s_rd[1] = {g_sh | (f32_moe ? 0x400u : 0u)};
            pe.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {uint32_t(T_glob) << g_sh, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
            pe.prepare();
        }
        // Primary 4-stage MME||TPC pipelined plan (overlaps swiglu behind MME w13_B and w2_A!)
        if (e_loc_u >= 16u) {
            const uint32_t e_half = e_loc_u / 2u;
            const uint64_t y13_stride = uint64_t(dyn_m_cap) * (2 * kInterDim) * 2ull;
            const uint64_t a_stride   = uint64_t(dyn_m_cap) * kInterDim;
            const uint32_t s_lim[1]   = {f32_bits(kSwigluLimit)};
            bk.dyn_moe_exec_pipe = std::make_unique<DirectPlan>(rt_);
            auto& pp = *bk.dyn_moe_exec_pipe;
            pp.add_dyn_mme(bk.dyn_moe_set.get(), 0u, -1, 0, 3);
            pp.add_dyn_mme(bk.dyn_moe_set.get(), 1u, -1, 1, 2);
            pp.set_next_dyn_wait(0);
            DirectTpcTensor t_swa[4] = {
                t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, dyn_m_cap, e_half),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_half),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_half),
                t3(sc_.moe_act_exp, DType::U8, kInterDim, dyn_m_cap, e_half),
            };
            pp.add_tpc_grid(k_.moe_mme_swiglu, t_swa, s_lim, {3u * e_half, 1, 1, 1, 1}, 0, 24, 0, 1, 2,
                            0xa, {}, 0, {}, 3);
            pp.set_next_dyn_wait(1);
            DirectTpcTensor t_swb[4] = {
                t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_stride, DType::BF16, 2 * kInterDim, dyn_m_cap, e_loc_u - e_half),
                t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, e_loc_u - e_half),
                t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, e_loc_u - e_half),
                t3(sc_.moe_act_exp + uint64_t(e_half) * a_stride, DType::U8, kInterDim, dyn_m_cap, e_loc_u - e_half),
            };
            pp.add_tpc_grid(k_.moe_mme_swiglu, t_swb, s_lim, {3u * (e_loc_u - e_half), 1, 1, 1, 1}, 0, 24, 1, 1, 3,
                            0xa, {}, 0, {}, 2);
            pp.add_dyn_mme(bk.dyn_moe_set.get(), 2u, 2, 4, 3);
            pp.add_dyn_mme(bk.dyn_moe_set.get(), 3u, 3, 4, 2);
            pp.set_next_dyn_wait(2);
            const bool f32_moe = !use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1);
            DirectTpcTensor t_rd[4] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, dyn_m_cap, e_loc_u),
                t2(sc_.idx_local, DType::I32, kTopK, uint32_t(T_glob)),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, uint32_t(T_glob)),
                t2(y_moe_out, f32_moe ? DType::F32 : DType::BF16, kDim, uint32_t(T_glob)),
            };
            const uint32_t g_sh = (uint32_t(T_glob) >= 48u) ? 1u : 0u;
            const uint32_t s_rd[1] = {g_sh | (f32_moe ? 0x400u : 0u)};
            pp.add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {uint32_t(T_glob) << g_sh, 1, 1, 1, 1}, 0, 24, 4, 1, -1,
                            0xa, {}, 0, {}, 3);
            pp.prepare();
        }
    }
    const bool dp_dec_f32 = (!use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1)) || dp2_moe_f32();
    if (use_fp8_sh2_ && !use_tp4_dense_) {
        for (int l = 0; l < 40; ++l) {
            bk.post_moe_l[l] = std::make_unique<DirectPlan>(rt_);
            emit_layer_post_moe(*bk.post_moe_l[l], l, B_local, dp_dec_f32, /*fp8_sh2=*/true);
            bk.post_moe_l[l]->prepare();
        }
    } else {
        bk.post_moe = std::make_unique<DirectPlan>(rt_);
        emit_layer_post_moe(*bk.post_moe, 0, B_local, /*f32_moe_sum=*/dp_dec_f32, /*fp8_sh2=*/false,
                            /*c_scale_tag=*/-1, /*ag_reduce=*/tp4_use_ag(B_local), /*comb_tr=*/false,
                            /*sh_hilo_override=*/-1, /*deinter_sub=*/false, /*no_aux=*/use_tp4_dense_, dp2_ysum);
        bk.post_moe->prepare();
    }

    // 3. Batched Final Norm + Direct LM Head (2-stage FP8 coarse + exact BF16 rescore, or exact BF16 fallback)
    bk.head = std::make_unique<DirectPlan>(rt_);
    {
        const MmeTemplate& tmpl = use_tp4_dense_
                                      ? ((B_local == 1) ? mme_lmhead_tp4_t1_
                                                        : ((B_local <= 4) ? mme_lmhead_tp4_t4_
                                                                          : ((B_local <= 8) ? mme_lmhead_tp4_t8_ : mme_lmhead_tp4_t16_)))
                                      : ((B_local == 1) ? mme_lmhead_t1_
                                                        : ((B_local <= 4) ? mme_lmhead_t4_
                                                                          : ((B_local <= 8) ? mme_lmhead_t8_ : mme_lmhead_t16_)));
        const MmeTemplate* f8_tmpl = use_tp4_dense_
                                         ? ((B_local == 1) ? &mme_lmhead_tp4_f8_t1_
                                                           : ((B_local <= 4) ? &mme_lmhead_tp4_f8_t4_
                                                                             : ((B_local <= 8) ? &mme_lmhead_tp4_f8_t8_ : &mme_lmhead_tp4_f8_t16_)))
                                         : ((B_local == 1) ? &mme_lmhead_f8_t1_
                                                           : ((B_local == 2) ? &mme_lmhead_f8_t2_
                                                                             : ((B_local <= 4) ? &mme_lmhead_f8_t4_
                                                                                               : ((B_local <= 8) ? &mme_lmhead_f8_t8_ : &mme_lmhead_f8_t16_))));
        bk.head_is_two_stage = emit_lmhead_plan(*bk.head, B_local, tmpl, f8_tmpl);
        bk.head->prepare();
    }
    bk.built = true;
}

void Dsv41Engine::dump_bf16_last(const std::string& key, uint64_t addr, int T, int elems, Dsv41StepDebug& dbg) {
    const uint64_t row_off = uint64_t(T - 1) * uint64_t(elems) * 2;
    std::vector<uint16_t> raw(static_cast<size_t>(elems));
    rt_.pdma_d2h_sync(addr + row_off, raw.data(), raw.size() * 2);
    auto& dst = dbg.f32_tensors[key];
    dst.resize(size_t(elems));
    for (int i = 0; i < elems; ++i) dst[size_t(i)] = from_bf16(raw[size_t(i)]);
}

void Dsv41Engine::dump_f32_last(const std::string& key, uint64_t addr, int T, int elems, Dsv41StepDebug& dbg) {
    const uint64_t row_off = uint64_t(T - 1) * uint64_t(elems) * 4;
    auto& dst = dbg.f32_tensors[key];
    dst.resize(size_t(elems));
    rt_.pdma_d2h_sync(addr + row_off, dst.data(), dst.size() * 4);
}

void Dsv41Engine::dump_i32_last(const std::string& key, uint64_t addr, int T, int elems, Dsv41StepDebug& dbg) {
    const uint64_t row_off = uint64_t(T - 1) * uint64_t(elems) * 4;
    std::vector<int32_t> raw(static_cast<size_t>(elems));
    rt_.pdma_d2h_sync(addr + row_off, raw.data(), raw.size() * 4);
    dbg.i32_tensors[key] = std::move(raw);
}

namespace {
// Exact Gaudi2 FP8_143 (E4M3, bias=7, max=240.0) round-to-nearest-even simulate for Wave 2A sensitivity probe.
float qdq_fp8_143_scalar(float v) noexcept {
    if (!std::isfinite(v) || v == 0.0f) return 0.0f;
    const float sgn = (v < 0.0f) ? -1.0f : 1.0f;
    float a = std::fabs(v);
    if (a >= 240.0f) return sgn * 240.0f;
    if (a < std::ldexp(1.0f, -6)) {
        // Subnormal grid step = 2^-9
        const float q = std::nearbyint(a * 512.0f) * (1.0f / 512.0f);
        return sgn * q;
    }
    int exp = 0;
    float frac = std::frexp(a, &exp);  // a = frac * 2^exp, frac in [0.5, 1.0)
    // mantissa in [1.0, 2.0) = frac * 2, 3 frac bits -> scale by 16 * frac in [8, 16)
    float scaled = std::nearbyint(frac * 16.0f);
    if (scaled >= 16.0f) {
        scaled = 8.0f;
        ++exp;
    }
    const float res = std::ldexp(scaled * 0.0625f, exp);
    return sgn * std::min(res, 240.0f);
}

void accumulate_act_bf16_rows(Dsv41ActOpStats& st,
                              const uint16_t* raw,
                              int n_rows,
                              int cols,
                              int row_stride,
                              const int32_t* active_mask = nullptr) {
    if (n_rows <= 0 || cols <= 0) return;
    if (int(st.chan_amax.size()) < cols) st.chan_amax.assign(size_t(cols), 0.0f);
    std::vector<float> row_vals(static_cast<size_t>(cols));
    std::vector<float> abs_vals(static_cast<size_t>(cols));
    for (int r = 0; r < n_rows; ++r) {
        if (active_mask && active_mask[r] < 0) continue;
        const uint16_t* src = raw + size_t(r) * size_t(row_stride);
        float ramax = 0.0f;
        for (int c = 0; c < cols; ++c) {
            const float x = from_bf16(src[c]);
            const float ax = std::fabs(x);
            row_vals[size_t(c)] = x;
            abs_vals[size_t(c)] = ax;
            if (ax > ramax) ramax = ax;
            if (ax > st.chan_amax[size_t(c)]) st.chan_amax[size_t(c)] = ax;
            const double dx = double(x);
            const double dx2 = dx * dx;
            st.sum_x += dx;
            st.sum_x2 += dx2;
            st.sum_x3 += dx2 * dx;
            st.sum_x4 += dx2 * dx2;
            st.sum_abs += double(ax);
        }
        if (ramax > st.global_amax) st.global_amax = ramax;
        st.n_elems += uint64_t(cols);
        st.n_rows += 1u;

        const size_t mid = size_t(cols) / 2u;
        std::nth_element(abs_vals.begin(), abs_vals.begin() + ptrdiff_t(mid), abs_vals.end());
        const float med = abs_vals[mid];
        const float ratio = (ramax > 0.0f) ? (ramax / std::max(med, 1.0e-7f)) : 0.0f;
        st.row_ratio_sum += double(ratio);
        if (ratio > st.row_ratio_max) st.row_ratio_max = ratio;

        if (ramax > 1.0e-30f) {
            const int pot = std::max(-126, int(std::ceil(std::log2(double(ramax) / 240.0))));
            const float sc = std::ldexp(1.0f, pot);
            const float inv = 1.0f / sc;
            double e2 = 0.0;
            for (int c = 0; c < cols; ++c) {
                const float x = row_vals[size_t(c)];
                const float xq = qdq_fp8_143_scalar(x * inv) * sc;
                const double d = double(x) - double(xq);
                e2 += d * d;
            }
            st.fp8_err2 += e2;
        }
    }
}
}  // namespace

void Dsv41Engine::run_tp8_wht_moe_dynamic(int l,
                                          int T_in,
                                          uint64_t x_in_addr,
                                          uint64_t y_out_addr,
                                          bool f32_moe_out,
                                          bool do_tp4_sh,
                                          int T_sh,
                                          uint64_t sh_dst) {
    if (!use_tp_w13_tb() || fp8_w13_addr_[l] == 0 || !use_moe_fp8_143_ || !layer_uses_wht64(l)) {
        throw std::logic_error("dsv41: run_tp8_wht_moe_dynamic requires TP8 trans_b HBM FP8_143 WHT layer");
    }
    ensure_flat_moe_plans();
    if (!flat_hbm_dyn_set_ || !flat_hbm_exec_2s_wht64_ || !flat_hbm_exec_4s_wht64_) {
        throw std::logic_error("dsv41: fail-closed: flat HBM WHT plans unavailable for TP8 dynamic MoE");
    }

    const uint32_t UT = uint32_t(T_in);
    const uint32_t tb4 = uint32_t((T_in + 3) / 4);
    const uint32_t e_loc = uint32_t(ep_local_experts());
    const int e_start = ep_e_start_default();
    const uint32_t F_loc = uint32_t(moe_inter_dim());
    const uint32_t flat_max_rows = sc_.moe_flat_max_rows_1p;
    const uint32_t flat_y13_rows = sc_.moe_flat_y13_rows;
    const uint64_t w13_stride = uint64_t(2u * F_loc) * uint64_t(kDim);
    const uint64_t w2_stride = uint64_t(kDim) * uint64_t(F_loc);
    const DType y_out_dt = f32_moe_out ? DType::F32 : DType::BF16;
    const uint32_t rd_f32_bit = f32_moe_out ? 0x400u : 0u;
    const uint32_t g_sh = (UT >= 256u) ? 0u : ((UT >= 48u) ? 1u : 2u);

    uint64_t s_cnt = 0ull, s_hits = 0ull;
    uint32_t cnt_stride = 384u;
    sram_route_addrs(rt_.sram_base(), /*high_sram=*/false, s_cnt, s_hits, cnt_stride, e_loc);

    // 1. Gate GEMM + route_gate + BF16->FP8_143 quant + moe_route_pack (skip_hits=1)
    {
        DirectPlan pl_prep(rt_);
        SobTracker sob;
        DirectTpcTensor t_gt[3] = {
            t2(x_in_addr, DType::BF16, kDim, UT),
            t2(laddr_[l].gate_w, DType::BF16, kDim, kNumExperts),
            t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
        };
        const uint32_t s_one[1] = {f32_bits(1.0f)};
        sob.add_tpc(pl_prep, (T_in >= 4) ? k_.bf16_gemm4 : k_.bf16_gemv_f32, t_gt, s_one,
                    (T_in >= 4) ? (uint32_t(kNumExperts) * tb4) : (uint32_t(kNumExperts) * UT));

        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), uint32_t(e_start), e_loc};
        if (dyn_chunk_has_vl_ && bias_vl_buf_) {
            if (ep4_eplb_active_) {
                DirectTpcTensor t_rg[8] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                    t1(laddr_[l].gate_bias, DType::F32, kNumExperts),
                    t1(bias_vl_addr(l), DType::F32, kNumExperts),
                    t1(vl_mask_addr(), DType::I32, UT),
                    t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t2(sc_.top_w, DType::F32, kTopK, UT),
                    t2(sc_.idx_glob, DType::I32, kTopK, UT),
                };
                sob.add_tpc(pl_prep, k_.route_gate_eplb_vl, t_rg, s_rg, UT);
            } else {
                DirectTpcTensor t_rg[7] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                    t1(laddr_[l].gate_bias, DType::F32, kNumExperts),
                    t1(bias_vl_addr(l), DType::F32, kNumExperts),
                    t1(vl_mask_addr(), DType::I32, UT),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t2(sc_.top_w, DType::F32, kTopK, UT),
                    t2(sc_.idx_glob, DType::I32, kTopK, UT),
                };
                sob.add_tpc(pl_prep, k_.route_gate_vl, t_rg, s_rg, UT);
            }
        } else if (ep4_eplb_active_) {
            DirectTpcTensor t_rg[6] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                t1(laddr_[l].gate_bias, DType::F32, kNumExperts),
                t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            sob.add_tpc(pl_prep, k_.route_gate_eplb, t_rg, s_rg, UT);
        } else {
            DirectTpcTensor t_rg[5] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                t1(laddr_[l].gate_bias, DType::F32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            sob.add_tpc(pl_prep, k_.route_gate, t_rg, s_rg, UT);
        }

        DirectTpcTensor t_cast[3] = {
            t2(x_in_addr, DType::BF16, kDim, UT),
            t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
        };
        sob.add_tpc(pl_prep, k_.bf16_to_f8_dyn, t_cast, {}, UT);

        DirectTpcTensor t_rp[5] = {
            t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UT),
            t2(s_cnt, DType::I32, cnt_stride, 24u),
            t3(s_hits, DType::I32, 4u, e_loc, 24u),
            t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
            t1(sc_.tok_active, DType::I32, 1u),
        };
        const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc | (1u << 16)};
        sob.add_tpc(pl_prep, k_.moe_route_pack, t_rp, s_rp, 24u, /*is_final=*/true);
        pl_prep.prepare();
        pl_prep.run();
    }

    // 2. Host count reduction + sub-batched flat HBM WHT MME+SwiGLU_tp execution
    std::vector<int32_t> route_cnt_host(size_t(24u) * size_t(cnt_stride), 0);
    rt_.pdma_d2h_sync(sc_.moe_route_cnt, route_cnt_host.data(), 24ull * uint64_t(cnt_stride) * 4ull);
    int32_t exp_cnt[384] = {};
    int all_act[384];
    int n_all_act = 0;
    for (uint32_t e = 0; e < e_loc; ++e) {
        int32_t c = 0;
        for (uint32_t p = 0; p < 24u; ++p) c += route_cnt_host[size_t(p) * cnt_stride + size_t(e)];
        exp_cnt[e] = c;
        if (c > 0) all_act[n_all_act++] = int(e);
    }

    auto make_red_plan = [&](bool accum) -> std::unique_ptr<DirectPlan> {
        auto pl_red = std::make_unique<DirectPlan>(rt_);
        DirectTpcTensor t_rd[7] = {
            t2(sc_.moe_y_w2, DType::BF16, kDim, flat_max_rows),
            t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc),
            t2(sc_.moe_exp_as, DType::F32, 64u, flat_max_rows),
            t2(sc_.idx_local, DType::I32, kTopK, UT),
            t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
            t2(y_out_addr, y_out_dt, kDim, UT),
            t1(sc_.moe_meta, DType::I32, 2688u),
        };
        const uint32_t s_rd[2] = {g_sh | (accum ? 0x100u : 0u) | rd_f32_bit, uint32_t(l) * e_loc};
        pl_red->add_tpc_grid(k_.moe_reduce_flat_f8, t_rd, s_rd, {UT << g_sh, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        pl_red->prepare();
        return pl_red;
    };

    if (n_all_act == 0) {
        const int32_t eb = l * int(e_loc);
        rt_.pdma_h2d_sync(&eb, sc_.moe_meta + 256ull * 4ull, 4u);
        auto pl_red = make_red_plan(/*accum=*/false);
        pl_red->run();
    } else {
        std::sort(all_act, all_act + n_all_act, [&](int a, int b) {
            return (exp_cnt[a] != exp_cnt[b]) ? (exp_cnt[a] > exp_cnt[b]) : (a < b);
        });
        const MmeTemplate* tm13_tab[6] = {
            &mme_moe13_f8_t8_, &mme_moe13_f8_t16_, &mme_moe13_f8_t32_,
            &mme_moe13_f8_t64_, &mme_moe13_f8_t128_, &mme_moe13_f8_t256_
        };
        const MmeTemplate* tm2_tab[6] = {
            &mme_moe2_f8_t8_, &mme_moe2_f8_t16_, &mme_moe2_f8_t32_,
            &mme_moe2_f8_t64_, &mme_moe2_f8_t128_, &mme_moe2_f8_t256_
        };
        auto padded_m = [](int c) -> uint32_t {
            uint32_t tot = 0u;
            int rem = c;
            while (rem > 0) {
                if (rem > 128) { tot += 256u; rem -= 256; }
                else {
                    tot += (rem <= 8) ? 8u : ((rem <= 16) ? 16u : ((rem <= 32) ? 32u : ((rem <= 64) ? 64u : 128u)));
                    rem = 0;
                }
            }
            return tot;
        };
        auto emit_w13_jobs = [&](std::vector<DirectMmeJob>& dst, uint32_t row_off, int cnt, uint64_t w_addr) {
            for (int off = 0; off < cnt; ) {
                const int rem = cnt - off;
                int tier = 5, step = 256;
                if (rem <= 8)        { tier = 0; step = 8; }
                else if (rem <= 16)  { tier = 1; step = 16; }
                else if (rem <= 32)  { tier = 2; step = 32; }
                else if (rem <= 64)  { tier = 3; step = 64; }
                else if (rem <= 128) { tier = 4; step = 128; }
                dst.push_back({tm13_tab[tier],
                               sc_.moe_x_exp + uint64_t(row_off + uint32_t(off)) * kDim,
                               w_addr,
                               sc_.moe_y_w13 + uint64_t(row_off + uint32_t(off)) * (2ull * F_loc) * 2ull,
                               0});
                off += step;
            }
        };
        auto emit_w2_jobs = [&](std::vector<DirectMmeJob>& dst, uint32_t row_off, int cnt, uint64_t w_addr) {
            for (int off = 0; off < cnt; ) {
                const int rem = cnt - off;
                int tier = 5, step = 256;
                if (rem <= 8)        { tier = 0; step = 8; }
                else if (rem <= 16)  { tier = 1; step = 16; }
                else if (rem <= 32)  { tier = 2; step = 32; }
                else if (rem <= 64)  { tier = 3; step = 64; }
                else if (rem <= 128) { tier = 4; step = 128; }
                dst.push_back({tm2_tab[tier],
                               sc_.moe_act_exp + uint64_t(row_off + uint32_t(off)) * F_loc,
                               w_addr,
                               sc_.moe_y_w2 + uint64_t(row_off + uint32_t(off)) * kDim * 2ull,
                               0});
                off += step;
            }
        };

        DirectPlan pl_gather(rt_);
        {
            const uint32_t gather_rows = std::max(sc_.moe_flat_max_rows, flat_max_rows);
            DirectTpcTensor t_gf[10] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t1(sc_.moe_meta, DType::I32, 2688u),
                t2(sc_.moe_x_exp, DType::U8, kDim, gather_rows),
                t2(sc_.moe_exp_tw, DType::F32, 64u, gather_rows),
                t2(sc_.moe_exp_sx, DType::F32, 64u, gather_rows),
                t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
            };
            const uint32_t s_gf[1] = {uint32_t(kTopK) | (4u << 8) | (e_loc << 12)};
            pl_gather.add_tpc_grid(k_.moe_gather_flat_f8, t_gf, s_gf, {24u, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
            pl_gather.prepare();
        }
        auto pl_red0 = make_red_plan(/*accum=*/false);
        std::unique_ptr<DirectPlan> pl_red_acc;

        std::vector<int32_t> meta_host(2688u, 0);
        std::vector<DirectMmeJob> j13_a, j13_b, j2_a, j2_b;
        const uint32_t kHalfHbm = (e_loc + 1u) / 2u;
        const uint32_t row_lim = std::min(flat_max_rows, flat_y13_rows);
        int idx = 0;
        int sub_batch = 0;
        while (idx < n_all_act) {
            int batch_e[384];
            int n_b = 0;
            uint32_t cur_row = 0u;
            while (idx < n_all_act) {
                const int e = all_act[idx];
                const uint32_t pm = padded_m(exp_cnt[e]);
                if (pm > row_lim) {
                    throw std::runtime_error("dsv41: TP8 dynamic MoE expert rows exceed flat scratch limit");
                }
                if (n_b > 0 && (cur_row + pm > row_lim)) break;
                batch_e[n_b++] = e;
                cur_row += pm;
                ++idx;
            }
            for (int i = 0; i < 384; ++i) {
                meta_host[384 + i]  = -1;
                meta_host[768 + i]  = -1;
                meta_host[1152 + i] = -1;
                meta_host[1536 + i] = 0;
                meta_host[1920 + i] = (i < int(e_loc)) ? exp_cnt[i] : 0;
                meta_host[2304 + i] = 0;
            }
            meta_host[256] = l * int(e_loc);
            j13_a.clear(); j13_b.clear(); j2_a.clear(); j2_b.clear();
            uint32_t r_off = 0u;
            int na = 0, nb = 0;
            for (int i = 0; i < n_b; ++i) {
                const int e = batch_e[i];
                const int c = exp_cnt[e];
                const uint32_t pm = padded_m(c);
                const bool go_b = (n_b >= 2) && ((i & 1) != 0);
                const int mk = go_b ? (int(kHalfHbm) + nb++) : (na++);
                meta_host[1152 + e] = int32_t(r_off);
                meta_host[1536 + e] = int32_t(r_off);
                meta_host[2304 + e] = int32_t(pm);
                meta_host[384 + mk] = l * int(e_loc) + e;
                meta_host[768 + mk] = e;
                emit_w13_jobs(go_b ? j13_b : j13_a, r_off, c, fp8_w13_addr_[l] + uint64_t(e) * w13_stride);
                emit_w2_jobs(go_b ? j2_b : j2_a, r_off, c, fp8_w2_addr_[l] + uint64_t(e) * w2_stride);
                r_off += pm;
            }
            rt_.pdma_h2d_sync(meta_host.data(), sc_.moe_meta, 2688u * 4u);

            auto* dset = flat_hbm_dyn_set_.get();
            dset->reset();
            DirectPlan* exec_pl = nullptr;
            if (nb > 0) {
                const uint32_t c13_a = dset->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
                const uint32_t c13_b = dset->set_stage(1u, j13_b, false, 0u, 2u, rt_.sob_base() + 1u);
                const uint32_t c2_a  = dset->set_stage(2u, j2_a,  true, 24u, 3u, rt_.chain_sob());
                const uint32_t c2_b  = dset->set_stage(3u, j2_b,  true, 24u, 2u, rt_.chain_sob());
                dset->upload();
                flat_hbm_exec_4s_wht64_->set_dyn_wait(0, c13_a);
                flat_hbm_exec_4s_wht64_->set_dyn_wait(1, c13_b);
                flat_hbm_exec_4s_wht64_->set_dyn_host_credits(c2_a + c2_b);
                exec_pl = flat_hbm_exec_4s_wht64_.get();
            } else {
                const uint32_t c13 = dset->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
                const uint32_t c2  = dset->set_stage(1u, j2_a,  true, 24u, 3u, rt_.chain_sob());
                dset->upload();
                flat_hbm_exec_2s_wht64_->set_dyn_wait(0, c13);
                flat_hbm_exec_2s_wht64_->set_dyn_host_credits(c2);
                exec_pl = flat_hbm_exec_2s_wht64_.get();
            }
            DirectPlan* red_pl = pl_red0.get();
            if (sub_batch > 0) {
                if (!pl_red_acc) pl_red_acc = make_red_plan(/*accum=*/true);
                red_pl = pl_red_acc.get();
            }
            DirectPlan* chain[3] = {&pl_gather, exec_pl, red_pl};
            rt_.run_chain(std::span<DirectPlan* const>(chain, 3u));
            ++sub_batch;
        }
    }

    // 3. Optional TP4 sharded shared expert accumulated into y_out_addr
    if (do_tp4_sh) {
        DirectPlan pl_sh(rt_);
        emit_layer_shared(pl_sh, l, (T_sh > 0) ? T_sh : T_in, /*add_to_ymoe=*/true, sh_dst);
        pl_sh.prepare();
        pl_sh.run();
    }
}

Dsv41StepResult Dsv41Engine::run_forward_dynamic(int kv_slot,
                                                 const std::vector<int32_t>& token_ids,
                                                 int start_pos,
                                                 bool is_prefill,
                                                 bool dp_mode,
                                                 bool copy_logits,
                                                 Dsv41StepDebug* dbg,
                                                 bool compute_logits,
                                                 bool seed_dspark,
                                                 const int32_t* score_targets,
                                                 int score_n,
                                                 std::vector<PromptTokenLogprob>* out_prompt_logprobs,
                                                 int max_layers,
                                                 int replay_min_pos,
                                                 int valid_len_override) {
    auto _llm_step_guard = scoped_llm_step_guard();
    if (is_prefill && valid_len_override < 0 && (!dbg || !dbg->enabled)) {
        const int e_loc = ep_local_experts();
        const bool hbm_pf_ok = !(is_dp2_tp4() && dp_mode) && use_hbm_bf16_dense_ && use_hbm_fp8_moe_ &&
                               (use_tp8_moe_ || (e_loc >= 48 && e_loc <= 64)) && rt_.sram_usable() >= (45ull << 20);
        const bool sram_pf_ok = !dp_mode && !use_hbm_fp8_moe_ && use_sram_fp8_moe_ &&
                                (use_tp4_moe_ || (e_loc >= 96 && e_loc <= 128)) &&
                                use_hbm_bf16_dense_ && rt_.sram_usable() >= kDsv41HighSramMinUsable;
        if (hbm_pf_ok || sram_pf_ok) {
            const int n_tok = int(token_ids.size());
            const bool in_st = host_kv_.enabled() && (host_kv_.slot_region(kv_slot) == KvHbmRegion::PrefillStage);
            const bool all_id = !host_kv_.enabled() || in_st ||
                                (host_kv_.identity_resident(0, kv_slot) && host_kv_.identity_resident(1, kv_slot) &&
                                 host_kv_.identity_resident(2, kv_slot) && host_kv_.identity_resident(3, kv_slot));
            const bool no_stage_guard = BorrowAndParkPolicy::should_force_dyn_no_stage_w2(
                host_kv_.enabled(), in_st, kv_.has_prefill_stage(), start_pos + n_tok, kv_.stage_max_seq,
                start_pos, n_tok, kv_.hbm_cmp_r1, kv_.hbm_cmp_r2, all_id, kIdxTopK);
            if (!no_stage_guard && n_tok == kWinCap && cfg_.max_prefill_tokens >= kWinCap) {
                return run_prefill_chunk(pf256_, kWinCap, kv_slot, token_ids, start_pos, dp_mode, copy_logits, compute_logits,
                                         seed_dspark, nullptr, score_targets, score_n, out_prompt_logprobs,
                                         max_layers, replay_min_pos);
            }
            if (!no_stage_guard && n_tok == kWinSize) {
                return run_prefill_chunk(pf128_, kWinSize, kv_slot, token_ids, start_pos, dp_mode, copy_logits, compute_logits,
                                         seed_dspark, nullptr, score_targets, score_n, out_prompt_logprobs,
                                         max_layers, replay_min_pos);
            }
        }
    }
    const double t0 = now_ms();
    drain_c1_commit();
    drain_pf_lookahead();
    if (kv_slot == 0) c1_deferred_ingest_pending_ = false;
    const int T = int(token_ids.size());
    if (T <= 0 || T > cfg_.max_prefill_tokens)
        throw std::invalid_argument("dsv41: invalid token_ids length");
    const int eff_valid = (valid_len_override >= 0 && valid_len_override <= T) ? valid_len_override : T;
    // W4.9 Landmine #2 fail-closed guard: in DP2xTP4 dp_mode, all ranks MUST agree on (T % 4) == 0 so
    // comm_->all_gather vs dp_comm_->all_gather can never diverge across DP groups!
    bool dp2_mod4_ag = ((T % 4) == 0);
    if (dp_mode && is_dp2_tp4() && comm_ && cfg_.world_size > 1) {
        const bool all_mod4 = all_ranks_agree_and(dp2_mod4_ag);
        const bool all_non_mod4 = all_ranks_agree_and(!dp2_mod4_ag);
        if (!all_mod4 && !all_non_mod4) {
            throw std::runtime_error("dsv41: DP2xTP4 dp_mode rank divergence on (T % 4) == 0 (local T=" +
                                     std::to_string(T) + ")");
        }
        dp2_mod4_ag = all_mod4;
    }
    if (kv_slot < 0 || kv_slot >= int(comp_hist_.size()))
        throw std::invalid_argument("dsv41: invalid kv_slot");
    if (kv_.paged_idx) {
        if (!dp_mode && kv_slot >= 0 && kv_slot == dummy_sink_slot_ && kv_.idx_pool.has_sink_frame()) {
            throw std::logic_error("dsv41: dummy_sink_slot forbidden in dp_mode=false dynamic forward");
        }
        if (!kv_.idx_pool.cow_ensure_writable_tokens(rt_, syn_st_, kv_slot, start_pos, start_pos + T)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted on CoW split in run_forward_dynamic");
        }
        if (!ensure_idx_mapped(kv_slot, start_pos + T)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted in run_forward_dynamic (slot=" +
                                     std::to_string(kv_slot) + ", tokens=" + std::to_string(start_pos + T) + ")");
        }
    }
    set_slot_kv_seq_len(kv_slot, std::max(slot_kv_seq_len(kv_slot), start_pos + T));
    if (host_kv_.enabled() && (!is_prefill || host_kv_.slot_region(kv_slot) == KvHbmRegion::Solo)) {
        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
    }
    const int dyn_upg_tokens =
        (cur_prefill_total_hint_ >= start_pos + T && cur_prefill_total_hint_ <= kv_.stage_max_seq)
            ? cur_prefill_total_hint_
            : (start_pos + T);
    if (is_prefill && host_kv_.enabled()) {
        bool local_in_st = (host_kv_.slot_region(kv_slot) == KvHbmRegion::PrefillStage) && kv_.prefill_stage_active();
        bool local_need_grow = false;
        if (local_in_st) {
            int need_r2 = 0, need_r1 = 0;
            KvGeometry::stage_caps_for_tokens(start_pos + T, need_r2, need_r1);
            local_need_grow = (need_r2 > kv_.stage_cmp_cap(0) || need_r1 > kv_.stage_cmp_cap(3));
        }
        if (!dp_mode && comm_ && cfg_.world_size > 1) {
            const bool all_in_st = all_ranks_agree_and(local_in_st);
            if (!all_in_st) {
                if (local_in_st) {
                    host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
                }
            } else if (!all_ranks_agree_and(!local_need_grow)) {
                const bool local_grow =
                    local_need_grow
                        ? (host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage,
                                                       dyn_upg_tokens) &&
                           kv_.prefill_stage_active())
                        : true;
                if (!all_ranks_agree_and(local_grow)) {
                    if (kv_.prefill_stage_active()) {
                        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
                    }
                }
            }
        } else if (local_need_grow) {
            (void)host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage, dyn_upg_tokens);
        }
    }
    bool dyn_in_stage = is_prefill && host_kv_.enabled() &&
                        (host_kv_.slot_region(kv_slot) == KvHbmRegion::PrefillStage) &&
                        kv_.prefill_stage_active();
    if (kv_.index_mirror) idx_mirror_slot_ = -1;

    // 1. Update host Engram history for kv_slot & lookup layers 1 and 14 embeddings on CPU
    drain_c1_engram_prelaunch();
    auto& hist = comp_hist_[size_t(kv_slot)];
    engram_->push_tokens(hist, start_pos, token_ids.data(), T);
    std::vector<int64_t> h_l1(size_t(T) * 24), h_l14(size_t(T) * 24);
    engram_->lookup_tokens_bf16(0, hist, start_pos, T, h_engram_l1_->as<uint16_t>(), h_l1.data());
    engram_->lookup_tokens_bf16(1, hist, start_pos, T, h_engram_l14_->as<uint16_t>(), h_l14.data());
    if (dbg && dbg->enabled) {
        std::vector<int64_t> both(size_t(T) * 48);
        for (int s = 0; s < T; ++s) {
            std::memcpy(both.data() + size_t(s) * 48, h_l1.data() + size_t(s) * 24, 24 * sizeof(int64_t));
            std::memcpy(both.data() + size_t(s) * 48 + 24, h_l14.data() + size_t(s) * 24, 24 * sizeof(int64_t));
        }
        dbg->i64_tensors["engram_hashes"] = std::move(both);
        std::vector<float> l1e(6144);
        const uint16_t* src = h_engram_l1_->as<uint16_t>() + size_t(T - 1) * 6144;
        for (int i = 0; i < 6144; ++i) l1e[size_t(i)] = from_bf16(src[i]);
        dbg->f32_tensors["l1_engram_emb"] = std::move(l1e);
    }

    // 2. Upload tok_ids, pos_buf, pos_tail_buf, engram embeddings via Direct PDMA
    const int32_t pos_val = start_pos;
    const int32_t tail_val = is_prefill ? (start_pos + std::max(0, T - kWinCap)) : start_pos;
    DirectRuntime::PdmaH2D h2ds[5] = {
        {token_ids.data(), sc_.tok_ids, uint32_t(T * 4)},
        {&pos_val, sc_.pos_buf, 4u},
        {&tail_val, sc_.pos_tail_buf, 4u},
        {h_engram_l1_->data(), sc_.engram_emb_l1, uint32_t(T * 6144 * 2)},
        {h_engram_l14_->data(), sc_.engram_emb_l14, uint32_t(T * 6144 * 2)},
    };
    rt_.pdma_h2d_scatter_sync(h2ds);

    // 3. Embedding init
    {
        DirectPlan pl(rt_);
        DirectTpcTensor t_em[4] = {
            t1(sc_.tok_ids, DType::I32, T),
            t2(shared_w_->addr("embed.weight"), DType::BF16, kDim, kVocab),
            t3(sc_.h, DType::BF16, kDim, 4, T),
            t2(sc_.pre_mix_a, DType::F32, 4, T),
        };
        pl.add_tpc_grid(k_.embed_init, t_em, {}, {uint32_t(40 * T), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        pl.prepare();
        pl.run();
    }
    struct ScopedDynVl {
        bool& flag;
        ScopedDynVl(bool& f, bool v) noexcept : flag(f) { flag = v; }
        ~ScopedDynVl() noexcept { flag = false; }
    };
    bool dyn_vl_on = false;
    if (is_prefill) {
        apply_vl_embed_overwrite(start_pos, T);
        dyn_vl_on = prepare_chunk_vl_mask(token_ids.data(), start_pos, T, /*global_sp4=*/false,
                                          /*dp_need_ag=*/(dp_mode && cfg_.world_size > 1));
    }
    ScopedDynVl dyn_vl_guard(dyn_chunk_has_vl_, dyn_vl_on);

    const int prefill_r2_new = is_prefill ? (T / 2) : 0;
    const bool decode_r2_emit = (!is_prefill) && (((start_pos + 1) & 1) == 0);

    auto want_dbg = [&](int l) {
        if (!dbg || !dbg->enabled) return false;
        return std::find(dbg->layers.begin(), dbg->layers.end(), l) != dbg->layers.end();
    };

    // 4. 40 Transformer layers (or max_layers=21 during YOCO skip_decoder prefill chunks)
    max_layers = std::clamp(max_layers, 1, 40);
    for (int l = 0; l < max_layers; ++l) {
        if (want_dbg(l) && cfg_.rank == 0 && (l == 0 || l == 1 || l == 2 || l == 20)) {
            const std::string lp = "l" + std::to_string(l);
            dump_bf16_last(lp + "_h_in", sc_.h, T, 4 * kDim, *dbg);
            dump_f32_last(lp + "_pre_in", sc_.pre_mix_a, T, 4, *dbg);
        }

        DirectPlan pl_sh(rt_);
        DirectPlan pl_post(rt_);
        if (!use_tp4_dense_ || (dp_mode && cfg_.world_size > 1 && comm_)) {
            emit_layer_shared(pl_sh, l, T);
            pl_sh.prepare();

            emit_layer_post_moe(pl_post, l, T, !use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1),
                                use_fp8_sh2_ && is_exact_sh_mme_t(T));
            pl_post.prepare();
        }

        const int ratio_l = Dsv41KvCache::compress_ratio(l);
        const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
        const int kv_owner_l = Dsv41KvCache::kv_owner_slot(l);
        const bool is_idx_src_l = Dsv41KvCache::is_index_source(l);
        const int clen_max_l = (ratio_l == 2) ? ((start_pos + T) >> 1) : ((ratio_l == 1) ? (start_pos + T) : 0);
        const bool stream_dyn_idx = is_idx_src_l && use_pf_stream_idx_ && (l <= 20) && (clen_max_l > 65536);
        const bool split_hk = host_kv_.enabled() && !dyn_in_stage && (ratio_l > 0) && (kv_src_l >= 0 || is_idx_src_l);
        if (stream_dyn_idx) {
            // Dynamic tail at >64K keys: stream 64K-key segments into capped sc_.idx_scores[65536, T]
            // (0 permanent code_pool, 5 SOBs/segment, 100% bit-exact Top-512 & L20 Top-2048 cand_blocks!).
            DirectPlan pl_pre_a(rt_);
            emit_layer_pre_moe(pl_pre_a, l, T, is_prefill, decode_r2_emit, prefill_r2_new,
                               /*include_moe=*/false, kv_slot, /*use_mme_attn_lc=*/false, /*idx_split=*/1,
                               /*short_ctx_mme=*/false, replay_min_pos);
            pl_pre_a.prepare();
            pl_pre_a.run();

            const uint32_t max_cmp_l = uint32_t((kv_owner_l < 3) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
            const uint32_t cand_mode_l = (l == 20) ? 1u : 0u;
            const uint32_t n_segs = (uint32_t(clen_max_l) + 65535u) >> 16;
            struct DynIdxWave {
                int t_base;
                uint32_t tw;
                const MmeTemplate* tmpl;
            };
            std::vector<DynIdxWave> dyn_waves;
            uint32_t max_tw = 1u;
            const uint32_t ik_cap_l = kv_.stream_idx_mirror ? kv_.idx_mirror_cap : max_cmp_l;
            const bool ik_src_ok = kv_.compact_idx ? (kv_.stream_idx_mirror || kv_.index_mirror) : true;
            const bool mme_tmpl_ok =
                ik_src_ok &&
                (sc_.idx_scores_stride == 65536u) &&
                (mme_p_idx_dot_t16_8192_.signal_count > 0) &&
                (mme_d_idx_dot_t6_8192_.signal_count > 0) &&
                (mme_d_idx_dot_t2_8192_.signal_count > 0) &&
                (mme_d_idx_dot_t1_8192_.signal_count > 0) &&
                (kv_.stream_idx_mirror ? (ik_cap_l >= 65536u)
                                       : (((uint32_t(clen_max_l) + 8191u) & ~8191u) <= ik_cap_l));
            if (mme_tmpl_ok) {
                dyn_waves.reserve(size_t((T + 15) / 16 + 4));
                int rem_t = T;
                int cur_t = 0;
                while (rem_t > 0) {
                    uint32_t tw = 1u;
                    const MmeTemplate* tmpl = &mme_d_idx_dot_t1_8192_;
                    if (rem_t >= 16) {
                        tw = 16u;
                        tmpl = &mme_p_idx_dot_t16_8192_;
                    } else if (rem_t >= 6) {
                        tw = 6u;
                        tmpl = &mme_d_idx_dot_t6_8192_;
                    } else if (rem_t >= 3 && mme_d_idx_dot_t3_8192_.signal_count > 0) {
                        tw = 3u;
                        tmpl = &mme_d_idx_dot_t3_8192_;
                    } else if (rem_t >= 2) {
                        tw = 2u;
                        tmpl = &mme_d_idx_dot_t2_8192_;
                    }
                    dyn_waves.push_back({cur_t, tw, tmpl});
                    if (tw > max_tw) max_tw = tw;
                    cur_t += int(tw);
                    rem_t -= int(tw);
                }
            }
            const uint64_t d_wave_bytes = align_up(uint64_t(max_tw) * kIdxHeads * 8192ull * 4ull);
            const bool mme_dyn_idx_ok = mme_tmpl_ok && !dyn_waves.empty() &&
                                        (rt_.sram_usable() >= d_wave_bytes * 2ull + 4096ull);
            if (mme_dyn_idx_ok) {
                // Issue #5 P1-1: Stack-local MME 8K-tile streaming indexer (0 permanent code_pool, +0 B HBM).
                const uint64_t iq_tok_b = uint64_t(kIdxHeads) * kIdxDim * 2ull;
                const uint64_t s_d0 = align_up(rt_.sram_base());
                const uint64_t s_d1 = align_up(s_d0 + d_wave_bytes);
                const uint64_t s_d[2] = {s_d0, s_d1};
                const uint64_t ik_mme_def = kv_.compact_idx ? kv_.idx_mirror(kv_owner_l)
                                                             : kv_.idx_addr(kv_owner_l, kv_slot);
                DirectPlan pl_mme(rt_);
                {
                    SobTracker sob_m_tr;
                    const int sob_m[2] = {0, 1};
                    const int sob_r[2] = {2, 3};
                    uint32_t acc_m[2] = {0u, 0u};
                    uint32_t acc_r[2] = {0u, 0u};
                    auto emit_mme = [&](size_t wi) {
                        const uint32_t b = uint32_t(wi & 1u);
                        const int f_buf = (b == 0u) ? 3 : 2;
                        pl_mme.add_mme(*dyn_waves[wi].tmpl,
                                       sc_.iq + uint64_t(dyn_waves[wi].t_base) * iq_tok_b,
                                       ik_mme_def, s_d[b], 0,
                                       (wi < 2u) ? -1 : sob_r[b], (wi < 2u) ? 0u : acc_r[b],
                                       sob_m[b], {-1, 0, -1, -1}, f_buf);
                        acc_m[b] += dyn_waves[wi].tmpl->signal_count;
                    };
                    auto emit_tpc = [&](size_t wi) {
                        const uint32_t b = uint32_t(wi & 1u);
                        const int f_buf = (b == 0u) ? 3 : 2;
                        const uint32_t tw = dyn_waves[wi].tw;
                        DirectTpcTensor tr[5] = {
                            t3(s_d[b], DType::F32, 8192u, kIdxHeads, tw),
                            t2(sc_.iw, DType::F32, kIdxHeads, T),
                            t1(sc_.pos_buf, DType::I32, 1u),
                            t2(sc_.cand_cnt, DType::I32, 64u, T),
                            t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride, T),
                        };
                        const uint32_t sr[5] = {uint32_t(dyn_waves[wi].t_base), 0u, uint32_t(ratio_l),
                                                uint32_t(is_prefill ? 1u : 0u), 0u};
                        const int st_r[5] = {-1, 0, -1, -1, -1};
                        const int sig = (wi + 2u < dyn_waves.size()) ? sob_r[b] : -1;
                        const uint32_t cr = sob_m_tr.add_tpc_into(pl_mme, k_.indexer_mme_reduce, tr, sr,
                                                                  128u * tw, sob_m[b], acc_m[b],
                                                                  sig, 24, {}, st_r, f_buf);
                        if (sig >= 0) acc_r[b] += cr;
                    };
                    emit_mme(0u);
                    for (size_t wi = 0u; wi < dyn_waves.size(); ++wi) {
                        if (wi + 1u < dyn_waves.size()) emit_mme(wi + 1u);
                        emit_tpc(wi);
                    }
                    pl_mme.prepare();
                }
                DirectPlan pl_topk(rt_);
                {
                    SobTracker sob_tk;
                    DirectTpcTensor t_p1[8] = {
                        t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride, T),
                        t1(sc_.pos_buf, DType::I32, 1),
                        t2(sc_.cand_blocks, DType::I32, 2048u, T),
                        t2(sc_.cand_cnt, DType::I32, 64u, T),
                        t2(sc_.cand_bmax, DType::F32, sc_.cand_bmax_stride, T),
                        t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, T),
                        t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, T),
                        t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, T),
                    };
                    const uint32_t s_p1_0[6] = {uint32_t(ratio_l), uint32_t(is_prefill ? 1 : 0),
                                                cand_mode_l | 0x200u, uint32_t(kIdxTopK), 2048u, 0u};
                    const uint32_t s_p1_1[6] = {uint32_t(ratio_l), uint32_t(is_prefill ? 1 : 0),
                                                cand_mode_l | 0x200u, uint32_t(kIdxTopK), 2048u, 1u};
                    const int st_tk[6] = {-1, -1, 0, -1, -1, -1};
                    sob_tk.add_tpc(pl_topk, k_.indexer_topk_p1, t_p1, s_p1_0, uint32_t(24 * T),
                                   false, -2, 0, 24, {}, st_tk);
                    sob_tk.add_tpc(pl_topk, k_.indexer_topk_p1, t_p1, s_p1_1, uint32_t(24 * T),
                                   false, -2, 0, 24, {}, st_tk);
                    DirectTpcTensor t_p2[10] = {
                        t1(sc_.pos_buf, DType::I32, 1),
                        t2(sc_.cand_blocks, DType::I32, 2048u, T),
                        t2(sc_.cand_cnt, DType::I32, 64u, T),
                        t2(sc_.cand_bmax, DType::F32, sc_.cand_bmax_stride, T),
                        t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, T),
                        t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, T),
                        t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, T),
                        t2(sc_.c_idxs, DType::I32, kIdxTopK, T),
                        t2(sc_.stream_topk_val, DType::F32, kIdxTopK, T),
                        t2(sc_.stream_cand_val, DType::F32, 2048u, T),
                    };
                    sob_tk.add_tpc(pl_topk, k_.indexer_topk, t_p2, s_p1_0, uint32_t(T),
                                   false, -2, 0, 24, {}, st_tk);
                    sob_tk.add_tpc(pl_topk, k_.indexer_topk, t_p2, s_p1_1, uint32_t(T),
                                   /*is_final=*/true, -2, 0, 24, {}, st_tk);
                    pl_topk.prepare();
                }
                if (kv_.compact_idx && !kv_.stream_idx_mirror && kv_.index_mirror) {
                    ensure_idx_mirror(kv_slot, start_pos + T);
                }
                for (uint32_t seg = 0u; seg < n_segs; ++seg) {
                    const uint32_t k_seg = seg << 16;
                    const uint32_t seg_len = std::min<uint32_t>(65536u, uint32_t(clen_max_l) - k_seg);
                    const uint32_t seg_tiles = (seg_len + 8191u) >> 13;
                    if (kv_.compact_idx && kv_.stream_idx_mirror) {
                        patch_idx_unpack_seg(kv_owner_l, kv_slot, int(k_seg), int(seg_len), ratio_l,
                                             /*zero_base_dst=*/true);
                        idx_unpack_seg_[0]->run();
                    }
                    const uint64_t ik_seg_base =
                        (kv_.compact_idx && kv_.stream_idx_mirror)
                            ? kv_.idx_mirror(kv_owner_l)
                            : ((kv_.compact_idx ? kv_.idx_mirror(kv_owner_l)
                                                : kv_.idx_addr(kv_owner_l, kv_slot)) +
                               uint64_t(k_seg) * kIdxDim * 2ull);
                    for (uint32_t ti = 0u; ti < seg_tiles; ++ti) {
                        pl_mme.patch_addr(0, ik_seg_base + uint64_t(ti) * 8192ull * kIdxDim * 2ull);
                        pl_mme.patch_srf(0, k_seg + ti * 8192u);
                        pl_mme.run();
                    }
                    const uint32_t nf_flag = (seg + 1u == n_segs && n_segs > 1u) ? 0x400u : 0u;
                    pl_topk.patch_srf(0, cand_mode_l | 0x200u | nf_flag | (seg << 16));
                    pl_topk.run();
                }
            } else {
                DirectPlan pl_seg(rt_);
                {
                    SobTracker sob_s;
                    const uint32_t s_isc[3] = {uint32_t(ratio_l), uint32_t(is_prefill ? 1 : 0), cand_mode_l | 0x40000000u};
                    const int st_isc[3] = {-1, -1, 0};
                    if (kv_.compact_idx) {
                        const uint32_t s_isc_v2[4] = {uint32_t(ratio_l), uint32_t(is_prefill ? 1 : 0),
                                                      cand_mode_l | 0x40000000u,
                                                      kv_.paged_idx ? slot_fold_const(kv_slot) : kSlotFoldLegacy};
                        const int st_isc_v2[4] = {-1, -1, 0, -1};
                        DirectTpcTensor t_isc[9] = {
                            t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, T),
                            t_idx_data_quad(kv_, kv_owner_l, kv_slot, 1u),
                            t_idx_sc_quad(kv_, kv_owner_l, kv_slot, 1u),
                            t2(sc_.iw, DType::F32, kIdxHeads, T),
                            t1(sc_.pos_buf, DType::I32, 1),
                            t2(sc_.cand_blocks, DType::I32, 2048u, T),
                            t2(sc_.cand_cnt, DType::I32, 64u, T),
                            t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride, T),
                            t_idx_pt(kv_, kv_owner_l, sc_.pos_buf),
                        };
                        sob_s.add_tpc(pl_seg, k_.indexer_score_f4, t_isc, s_isc_v2, uint32_t(24 * T),
                                      false, -2, 0, 24, {}, st_isc_v2);
                    } else {
                        DirectTpcTensor t_isc[7] = {
                            t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, T),
                            t2(kv_.idx_addr(kv_owner_l, kv_slot), DType::BF16, kIdxDim, max_cmp_l),
                            t2(sc_.iw, DType::F32, kIdxHeads, T),
                            t1(sc_.pos_buf, DType::I32, 1),
                            t2(sc_.cand_blocks, DType::I32, 2048u, T),
                            t2(sc_.cand_cnt, DType::I32, 64u, T),
                            t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride, T),
                        };
                        sob_s.add_tpc(pl_seg, k_.indexer_score, t_isc, s_isc, uint32_t(24 * T),
                                      false, -2, 0, 24, {}, st_isc);
                    }
                    DirectTpcTensor t_p1[8] = {
                        t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride, T),
                        t1(sc_.pos_buf, DType::I32, 1),
                        t2(sc_.cand_blocks, DType::I32, 2048u, T),
                        t2(sc_.cand_cnt, DType::I32, 64u, T),
                        t2(sc_.cand_bmax, DType::F32, sc_.cand_bmax_stride, T),
                        t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, T),
                        t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, T),
                        t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, T),
                    };
                    const uint32_t s_p1_0[6] = {uint32_t(ratio_l), uint32_t(is_prefill ? 1 : 0),
                                                cand_mode_l | 0x200u, uint32_t(kIdxTopK), 2048u, 0u};
                    const uint32_t s_p1_1[6] = {uint32_t(ratio_l), uint32_t(is_prefill ? 1 : 0),
                                                cand_mode_l | 0x200u, uint32_t(kIdxTopK), 2048u, 1u};
                    const int st_p1[6] = {-1, -1, 1, -1, -1, -1};
                    sob_s.add_tpc(pl_seg, k_.indexer_topk_p1, t_p1, s_p1_0, uint32_t(24 * T),
                                  false, -2, 0, 24, {}, st_p1);
                    sob_s.add_tpc(pl_seg, k_.indexer_topk_p1, t_p1, s_p1_1, uint32_t(24 * T),
                                  false, -2, 0, 24, {}, st_p1);
                    DirectTpcTensor t_p2[10] = {
                        t1(sc_.pos_buf, DType::I32, 1),
                        t2(sc_.cand_blocks, DType::I32, 2048u, T),
                        t2(sc_.cand_cnt, DType::I32, 64u, T),
                        t2(sc_.cand_bmax, DType::F32, sc_.cand_bmax_stride, T),
                        t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, T),
                        t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, T),
                        t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, T),
                        t2(sc_.c_idxs, DType::I32, kIdxTopK, T),
                        t2(sc_.stream_topk_val, DType::F32, kIdxTopK, T),
                        t2(sc_.stream_cand_val, DType::F32, 2048u, T),
                    };
                    sob_s.add_tpc(pl_seg, k_.indexer_topk, t_p2, s_p1_0, uint32_t(T),
                                  false, -2, 0, 24, {}, st_p1);
                    sob_s.add_tpc(pl_seg, k_.indexer_topk, t_p2, s_p1_1, uint32_t(T),
                                  /*is_final=*/true, -2, 0, 24, {}, st_p1);
                    pl_seg.prepare();
                }
                for (uint32_t seg = 0u; seg < n_segs; ++seg) {
                    const uint32_t nf_flag = (seg + 1u == n_segs && n_segs > 1u) ? 0x400u : 0u;
                    pl_seg.patch_srf(0, cand_mode_l | 0x40000000u | (seg << 16));
                    pl_seg.patch_srf(1, cand_mode_l | 0x200u | nf_flag | (seg << 16));
                    pl_seg.run();
                }
            }
            if (split_hk) {
                const int n_lat_l = (kv_src_l >= 0)
                                        ? (ratio_l == 1 ? T : (is_prefill ? prefill_r2_new : (decode_r2_emit ? 1 : 0)))
                                        : 0;
                if (n_lat_l > 0) {
                    DirectPlan pl_4c(rt_);
                    emit_layer_pre_moe(pl_4c, l, T, is_prefill, decode_r2_emit, prefill_r2_new,
                                       /*include_moe=*/false, kv_slot, /*use_mme_attn_lc=*/false, /*idx_split=*/7,
                                       /*short_ctx_mme=*/false, replay_min_pos);
                    pl_4c.prepare();
                    pl_4c.run();
                }
                if (kv_src_l >= 0) {
                    if (is_prefill) {
                        const int c_cnt = (ratio_l == 2) ? prefill_r2_new : T;
                        if (c_cnt > 0) {
                            host_kv_.ingest_contiguous(rt_, syn_st_, kv_, kv_src_l, kv_slot, start_pos / ratio_l, c_cnt);
                        }
                    } else if (ratio_l == 1 || decode_r2_emit) {
                        host_kv_.ingest_positions(rt_, kv_, kv_src_l, kv_slot, &pos_val, 1, ratio_l);
                    }
                }
                std::vector<int> sarr(size_t(T), kv_slot);
                const bool local_remapped =
                    host_kv_.try_sync_and_remap_c_idxs(rt_, syn_st_, kv_, kv_owner_l, sarr.data(), T, sc_.c_idxs, l);
                if (is_prefill && !dp_mode && comm_ && cfg_.world_size > 1) {
                    if (!all_ranks_agree_and(local_remapped)) {
                        const bool local_upg =
                            kv_.has_prefill_stage() && dyn_upg_tokens <= kv_.stage_max_seq &&
                            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage, dyn_upg_tokens) &&
                            kv_.prefill_stage_active();
                        if (all_ranks_agree_and(local_upg)) {
                            // Ranks where local_remapped==true overwrote device sc_.c_idxs with Decode physical IDs;
                            // restore logical IDs before PrefillStage linear attention reads them!
                            if (local_remapped && host_kv_.has_cached_logical_cidxs(T)) {
                                host_kv_.restore_last_logical_cidxs(rt_, sc_.c_idxs, T);
                            }
                            host_kv_.record_stage_upgrade();
                            dyn_in_stage = true;
                        } else {
                            if (local_upg && kv_.prefill_stage_active()) {
                                host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
                            }
                            if (!local_remapped) {
                                host_kv_.sync_and_remap_c_idxs(rt_, syn_st_, kv_, kv_owner_l, sarr.data(), T, sc_.c_idxs, l);
                            }
                        }
                    }
                } else if (!local_remapped) {
                    if (is_prefill && kv_.has_prefill_stage() && dyn_upg_tokens <= kv_.stage_max_seq &&
                        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage, dyn_upg_tokens) &&
                        kv_.prefill_stage_active()) {
                        host_kv_.record_stage_upgrade();
                        dyn_in_stage = true;
                    } else {
                        host_kv_.sync_and_remap_c_idxs(rt_, syn_st_, kv_, kv_owner_l, sarr.data(), T, sc_.c_idxs, l);
                    }
                }
            }
        } else if (split_hk) {
            DirectPlan pl_hk_a(rt_);
            emit_layer_pre_moe(pl_hk_a, l, T, is_prefill, decode_r2_emit, prefill_r2_new,
                               /*include_moe=*/false, kv_slot, /*use_mme_attn_lc=*/false, /*idx_split=*/3,
                               /*short_ctx_mme=*/false, replay_min_pos);
            pl_hk_a.prepare();
            pl_hk_a.run();
            if (kv_src_l >= 0) {
                if (is_prefill) {
                    const int c_cnt = (ratio_l == 2) ? prefill_r2_new : T;
                    if (c_cnt > 0) {
                        host_kv_.ingest_contiguous(rt_, syn_st_, kv_, kv_src_l, kv_slot, start_pos / ratio_l, c_cnt);
                    }
                } else if (ratio_l == 1 || decode_r2_emit) {
                    host_kv_.ingest_positions(rt_, kv_, kv_src_l, kv_slot, &pos_val, 1, ratio_l);
                }
            }
            if (is_idx_src_l) {
                std::vector<int> sarr(size_t(T), kv_slot);
                const bool local_remapped =
                    host_kv_.try_sync_and_remap_c_idxs(rt_, syn_st_, kv_, kv_owner_l, sarr.data(), T, sc_.c_idxs, l);
                if (is_prefill && !dp_mode && comm_ && cfg_.world_size > 1) {
                    if (!all_ranks_agree_and(local_remapped)) {
                        const bool local_upg =
                            kv_.has_prefill_stage() && dyn_upg_tokens <= kv_.stage_max_seq &&
                            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage, dyn_upg_tokens) &&
                            kv_.prefill_stage_active();
                        if (all_ranks_agree_and(local_upg)) {
                            // Ranks where local_remapped==true overwrote device sc_.c_idxs with Decode physical IDs;
                            // restore logical IDs before PrefillStage linear attention reads them!
                            if (local_remapped && host_kv_.has_cached_logical_cidxs(T)) {
                                host_kv_.restore_last_logical_cidxs(rt_, sc_.c_idxs, T);
                            }
                            host_kv_.record_stage_upgrade();
                            dyn_in_stage = true;
                        } else {
                            if (local_upg && kv_.prefill_stage_active()) {
                                host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::Decode);
                            }
                            if (!local_remapped) {
                                host_kv_.sync_and_remap_c_idxs(rt_, syn_st_, kv_, kv_owner_l, sarr.data(), T, sc_.c_idxs, l);
                            }
                        }
                    }
                } else if (!local_remapped) {
                    if (is_prefill && kv_.has_prefill_stage() && dyn_upg_tokens <= kv_.stage_max_seq &&
                        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, kv_slot, KvHbmRegion::PrefillStage, dyn_upg_tokens) &&
                        kv_.prefill_stage_active()) {
                        host_kv_.record_stage_upgrade();
                        dyn_in_stage = true;
                    } else {
                        host_kv_.sync_and_remap_c_idxs(rt_, syn_st_, kv_, kv_owner_l, sarr.data(), T, sc_.c_idxs, l);
                    }
                }
            }
        }
        const int pre_idx_split = split_hk ? 4 : (stream_dyn_idx ? 6 : 0);

        if (dp_mode && cfg_.world_size > 1 && comm_) {
            if (is_dp2_tp4()) {
                EpCommunicator* const tpc = tp_comm_eff();
                const int T_glob = dp_groups_ * T;
                const bool f32_dp2 = dp2_moe_f32();
                const uint64_t dp2_elem_b = f32_dp2 ? 4ull : 2ull;
                const uint64_t dp2_sh_dst = sc_.y_moe_glob + uint64_t(dp_rank_) * uint64_t(T) * uint64_t(kDim) * dp2_elem_b;
                const uint64_t dp2_ysum = sc_.y_moe_sum + uint64_t(dp_rank_) * uint64_t(T) * uint64_t(kDim) * dp2_elem_b;
                const bool ag_att = dp2_tp4_att_ag(T);

                DirectPlan pl_pre(rt_);
                emit_layer_pre_moe(pl_pre, l, T, is_prefill, decode_r2_emit, prefill_r2_new, /*include_moe=*/false, kv_slot,
                                   /*use_mme_attn_lc=*/false, pre_idx_split, /*short_ctx_mme=*/false, replay_min_pos);
                pl_pre.prepare();

                DirectPlan pl_pa(rt_);
                emit_layer_post_attn(pl_pa, l, T, /*ag_reduce=*/ag_att, /*include_moe=*/false, tp_size_);
                pl_pa.prepare();

                const bool tp8_wht_dyn = use_tp_w13_tb() && (fp8_w13_addr_[l] != 0) && use_moe_fp8_143_ && layer_uses_wht64(l);
                DirectPlan pl_moe(rt_);
                if (!tp8_wht_dyn) {
                    emit_layer_dp_moe_glob(pl_moe, l, T_glob, sc_.x_glob, sc_.y_moe_glob);
                    pl_moe.prepare();
                }

                DirectPlan pl_sh_dp2(rt_);
                emit_layer_shared(pl_sh_dp2, l, T, /*add_to_ymoe=*/true, dp2_sh_dst);
                pl_sh_dp2.prepare();

                DirectPlan pl_post_dp2(rt_);
                emit_layer_post_moe(pl_post_dp2, l, T, /*f32_moe_sum=*/f32_dp2, /*fp8_sh2=*/false, -1,
                                    /*ag_reduce=*/false, /*comb_tr=*/false, -1, /*deinter_sub=*/false,
                                    /*no_aux=*/true, dp2_ysum);
                pl_post_dp2.prepare();

                pl_pre.run();
                if (ag_att) tpc->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T) * kDim, hcclBfloat16);
                else        tpc->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T) * kDim, hcclBfloat16, hcclSum);
                tpc->synchronize();
                pl_pa.run();
                if (dp2_mod4_ag) {
                    const size_t chunk_elems = size_t(T / 4) * kDim;
                    comm_->all_gather(sc_.x_norm + uint64_t(tp_rank_) * chunk_elems * 2ull,
                                      sc_.x_glob, chunk_elems, hcclBfloat16);
                    comm_->synchronize();
                } else {
                    dp_comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T) * kDim, hcclBfloat16);
                    dp_comm_->synchronize();
                }
                if (tp8_wht_dyn) {
                    run_tp8_wht_moe_dynamic(l, T_glob, sc_.x_glob, sc_.y_moe_glob, f32_dp2, /*do_tp4_sh=*/false);
                } else {
                    pl_moe.run();
                }
                pl_sh_dp2.run();
                comm_->all_reduce(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T_glob) * kDim,
                                  f32_dp2 ? hcclFloat32 : hcclBfloat16, hcclSum);
                comm_->synchronize();
                pl_post_dp2.run();
            } else {
                // Independent per-rank DP prefill: pre_attn(T) -> (AllGather || shared) -> moe_glob(W*T) -> ReduceScatter -> post
                const int T_glob = cfg_.world_size * T;
                DirectPlan pl_pre(rt_);
                emit_layer_pre_moe(pl_pre, l, T, is_prefill, decode_r2_emit, prefill_r2_new, /*include_moe=*/false, kv_slot,
                                   /*use_mme_attn_lc=*/false, pre_idx_split, /*short_ctx_mme=*/false, replay_min_pos);
                pl_pre.prepare();

                DirectPlan pl_moe(rt_);
                emit_layer_dp_moe_glob(pl_moe, l, T_glob, sc_.x_glob, sc_.y_moe_glob);
                pl_moe.prepare();

                if (comm_->tier() == 2 && comm_->hw_chain_supported()) {
                    const uint64_t seq_ag = rt_.submit_plan_signal_hcl(pl_pre, /*also_fence63=*/true, /*also_host=*/false);
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                    comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T) * kDim, hcclBfloat16);
                    const auto ev_ag = comm_->record_long_so();

                    uint64_t seq_rs = 0;
                    rt_.submit_overlap_then_join_hcl(pl_sh, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                     pl_moe, /*signal_host=*/false, &seq_rs, /*also_fence63=*/false);
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
                    comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T) * kDim,
                                          (!use_tp4_dense_ && use_hcl_fp32_) ? hcclFloat32 : hcclBfloat16, hcclSum);
                    const auto ev_rs = comm_->record_long_so();

                    rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                              pl_post, /*signal_host=*/true, nullptr, /*also_fence63=*/false);
                    rt_.wait_host_credits(1);
                } else {
                    pl_pre.run();
                    comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(T) * kDim, hcclBfloat16);
                    pl_sh.run();
                    comm_->synchronize();
                    pl_moe.run();
                    comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T) * kDim,
                                          (!use_tp4_dense_ && use_hcl_fp32_) ? hcclFloat32 : hcclBfloat16, hcclSum);
                    comm_->synchronize();
                    pl_post.run();
                }
            }
        } else if (use_tp4_dense_) {
            EpCommunicator* const tpc = tp_comm_eff();
            DirectPlan pl_pre(rt_);
            emit_layer_pre_moe(pl_pre, l, T, is_prefill, decode_r2_emit, prefill_r2_new, /*include_moe=*/false, kv_slot,
                               /*use_mme_attn_lc=*/false, pre_idx_split, /*short_ctx_mme=*/false, replay_min_pos);
            pl_pre.prepare();

            const bool ag_attn = is_dp2_tp4() ? (use_small_t_ag_ && T <= 128) : tp4_use_ag(T);
            const bool ag_moe  = is_dp2_tp4() ? (use_small_t_ag_ && T <= tp4_ag_max_t()) : tp4_use_ag(T);
            const bool f32_moe = !ag_moe && dp2_moe_f32();
            const bool tp8_wht_dyn = use_tp_w13_tb() && (fp8_w13_addr_[l] != 0) && use_moe_fp8_143_ && layer_uses_wht64(l);
            DirectPlan pl_pa(rt_);
            emit_layer_post_attn(pl_pa, l, T, ag_attn, /*include_moe=*/!tp8_wht_dyn,
                                 is_dp2_tp4() ? tp_size_ : 0, f32_moe);
            pl_pa.prepare();

            DirectPlan pl_tp4_post(rt_);
            emit_layer_post_moe(pl_tp4_post, l, T, /*f32_moe_sum=*/f32_moe, /*fp8_sh2=*/false, -1,
                                /*ag_reduce=*/ag_moe, /*comb_tr=*/false, -1, /*deinter_sub=*/false, /*no_aux=*/true);
            pl_tp4_post.prepare();

            pl_pre.run();
            if (dbg && dbg->enabled && dbg->capture_act_stats && cfg_.rank == 0 && eff_valid > 0) {
                const std::string lp = "l" + std::to_string(l);
                auto d2h_cap = [&](const char* op, uint64_t dev_addr, int n_rows, int cols, int stride,
                                   const int32_t* mask = nullptr) {
                    const size_t total_u16 = size_t(n_rows) * size_t(stride);
                    std::vector<uint16_t> buf(total_u16);
                    constexpr size_t kChunkB = 4ull << 20;
                    const size_t nbytes = total_u16 * 2u;
                    for (size_t off = 0; off < nbytes; off += kChunkB) {
                        const size_t take = std::min(kChunkB, nbytes - off);
                        rt_.pdma_d2h_sync(dev_addr + off, reinterpret_cast<char*>(buf.data()) + off, take);
                    }
                    accumulate_act_bf16_rows(dbg->act_stats[lp + "." + op], buf.data(), n_rows, cols, stride, mask);
                };
                d2h_cap("wqkv", sc_.x_norm, eff_valid, kDim, kDim);
                d2h_cap("wq_b", sc_.qr, eff_valid, kQLora, kQLora);
                const int woa_cols = tp4_woa_grps() * 4096;
                const int wob_cols = tp4_woa_grps() * kOLora;
                d2h_cap("wo_a", sc_.o, eff_valid, woa_cols, woa_cols);
                d2h_cap("wo_b", sc_.o_proj, eff_valid, wob_cols, wob_cols);
            }
            if (ag_attn) tpc->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T) * kDim, hcclBfloat16);
            else         tpc->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T) * kDim, hcclBfloat16, hcclSum);
            tpc->synchronize();
            pl_pa.run();
            if (tp8_wht_dyn) {
                run_tp8_wht_moe_dynamic(l, T, sc_.x_norm, sc_.y_moe_part, f32_moe,
                                        /*do_tp4_sh=*/!(is_dp2_tp4() && dp_rank_ == 1),
                                        T, f32_moe ? sc_.y_moe_part : 0ull);
            }
            if (dbg && dbg->enabled && dbg->capture_act_stats && cfg_.rank == 0 && eff_valid > 0) {
                const std::string lp = "l" + std::to_string(l);
                auto d2h_cap = [&](const char* op, uint64_t dev_addr, int n_rows, int cols, int stride,
                                   const int32_t* mask = nullptr) {
                    const size_t total_u16 = size_t(n_rows) * size_t(stride);
                    std::vector<uint16_t> buf(total_u16);
                    constexpr size_t kChunkB = 4ull << 20;
                    const size_t nbytes = total_u16 * 2u;
                    for (size_t off = 0; off < nbytes; off += kChunkB) {
                        const size_t take = std::min(kChunkB, nbytes - off);
                        rt_.pdma_d2h_sync(dev_addr + off, reinterpret_cast<char*>(buf.data()) + off, take);
                    }
                    accumulate_act_bf16_rows(dbg->act_stats[lp + "." + op], buf.data(), n_rows, cols, stride, mask);
                };
                d2h_cap("sh13", sc_.x_norm, eff_valid, kDim, kDim);
                const int f_loc = moe_inter_dim();
                const int f_act = (f_loc + 127) & ~127;
                std::vector<int32_t> idxl(size_t(eff_valid * kTopK));
                rt_.pdma_d2h_sync(sc_.idx_local, idxl.data(), idxl.size() * 4u);
                d2h_cap("moe_w2", sc_.moe_act, eff_valid * kTopK, f_loc, f_act, idxl.data());
            }
            if (ag_moe) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(T) * kDim, hcclBfloat16);
            else        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T) * kDim,
                                          f32_moe ? hcclFloat32 : hcclBfloat16, hcclSum);
            comm_->synchronize();
            pl_tp4_post.run();
        } else {
            const bool cap_non_tp4 = (dbg && dbg->enabled && dbg->capture_act_stats);
            DirectPlan pl_pre(rt_);
            emit_layer_pre_moe(pl_pre, l, T, is_prefill, decode_r2_emit, prefill_r2_new,
                               /*include_moe=*/!cap_non_tp4, kv_slot,
                               /*use_mme_attn_lc=*/false, pre_idx_split, /*short_ctx_mme=*/false,
                               replay_min_pos, /*stop_after_attn=*/cap_non_tp4);
            pl_pre.prepare();

            if (cap_non_tp4) {
                DirectPlan pl_pa(rt_);
                emit_layer_post_attn(pl_pa, l, T, /*ag_reduce=*/false, /*include_moe=*/true,
                                     /*ag_w_override=*/0, /*f32_moe_out=*/(cfg_.world_size > 1 && use_hcl_fp32_));
                pl_pa.prepare();
                pl_pre.run();
                auto d2h_cap = [&](const char* op, uint64_t dev_addr, int n_rows, int cols, int stride,
                                   const int32_t* mask = nullptr) {
                    const std::string lp = "l" + std::to_string(l);
                    const size_t total_u16 = size_t(n_rows) * size_t(stride);
                    std::vector<uint16_t> buf(total_u16);
                    constexpr size_t kChunkB = 4ull << 20;
                    const size_t nbytes = total_u16 * 2u;
                    for (size_t off = 0; off < nbytes; off += kChunkB) {
                        const size_t take = std::min(kChunkB, nbytes - off);
                        rt_.pdma_d2h_sync(dev_addr + off, reinterpret_cast<char*>(buf.data()) + off, take);
                    }
                    accumulate_act_bf16_rows(dbg->act_stats[lp + "." + op], buf.data(), n_rows, cols, stride, mask);
                };
                if (cfg_.rank == 0 && eff_valid > 0) {
                    d2h_cap("wqkv", sc_.x_norm, eff_valid, kDim, kDim);
                    d2h_cap("wq_b", sc_.qr, eff_valid, kQLora, kQLora);
                    const int woa_cols = tp4_woa_grps() * 4096;
                    const int wob_cols = tp4_woa_grps() * kOLora;
                    d2h_cap("wo_a", sc_.o, eff_valid, woa_cols, woa_cols);
                    d2h_cap("wo_b", sc_.o_proj, eff_valid, wob_cols, wob_cols);
                }
                pl_pa.run();
                if (cfg_.rank == 0 && eff_valid > 0) {
                    d2h_cap("sh13", sc_.x_norm, eff_valid, kDim, kDim);
                    const int f_loc = moe_inter_dim();
                    const int f_act = (f_loc + 127) & ~127;
                    std::vector<int32_t> idxl(size_t(eff_valid * kTopK));
                    rt_.pdma_d2h_sync(sc_.idx_local, idxl.data(), idxl.size() * 4u);
                    d2h_cap("moe_w2", sc_.moe_act, eff_valid * kTopK, f_loc, f_act, idxl.data());
                }
                if (cfg_.world_size > 1 && comm_) {
                    const hcclDataType_t moe_dt = use_hcl_fp32_ ? hcclFloat32 : hcclBfloat16;
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T) * kDim, moe_dt, hcclSum);
                    pl_sh.run();
                    comm_->synchronize();
                    pl_post.run();
                } else {
                    pl_sh.run();
                    pl_post.run();
                }
            } else if (cfg_.world_size > 1 && comm_) {
                const hcclDataType_t moe_dt = use_hcl_fp32_ ? hcclFloat32 : hcclBfloat16;
                if (comm_->tier() == 2 && comm_->hw_chain_supported()) {
                    const uint64_t seq = rt_.submit_plan_signal_hcl(pl_pre, /*also_fence63=*/true, /*also_host=*/false);
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T) * kDim, moe_dt, hcclSum);
                    const auto hcl_ev = comm_->record_long_so();
                    rt_.submit_overlap_then_join_hcl(pl_sh, uint32_t(hcl_ev.long_so_index), hcl_ev.target_value,
                                                     pl_post, /*signal_host=*/true);
                    rt_.wait_host_credits(1);
                } else {
                    pl_pre.run();
                    comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T) * kDim, moe_dt, hcclSum);
                    pl_sh.run();
                    comm_->synchronize();
                    pl_post.run();
                }
            } else {
                pl_pre.run();
                pl_sh.run();
                pl_post.run();
            }
        }

        if (dyn_in_stage && !split_hk && kv_src_l >= 0) {
            const int c_cnt = (ratio_l == 2) ? prefill_r2_new : T;
            if (c_cnt > 0) {
                host_kv_.ingest_contiguous(rt_, syn_st_, kv_, kv_src_l, kv_slot, start_pos / ratio_l, c_cnt);
            }
        }
        if (want_dbg(l) && cfg_.rank == 0) {
            const std::string lp = "l" + std::to_string(l);
            dump_bf16_last(lp + "_attn_out", sc_.attn_out, T, kDim, *dbg);
            dump_bf16_last(lp + "_ffn_x", sc_.x_norm, T, kDim, *dbg);
            dump_i32_last(lp + "_top_idx", sc_.idx_glob, T, kTopK, *dbg);
            dump_f32_last(lp + "_top_w", sc_.top_w, T, kTopK, *dbg);
            if (!use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1)) {
                dump_f32_last(lp + "_y_moe", sc_.y_moe_sum, T, kDim, *dbg);
                auto& v = dbg->f32_tensors[lp + "_y_moe"];
                std::vector<float> nat(v.size());
                for (size_t blk = 0; blk + 128 <= v.size(); blk += 128) {
                    for (size_t j = 0; j < 64; ++j) {
                        nat[blk + 2 * j]     = v[blk + j];
                        nat[blk + 2 * j + 1] = v[blk + 64 + j];
                    }
                }
                v.swap(nat);
            } else {
                dump_bf16_last(lp + "_y_moe", sc_.y_moe_sum, T, kDim, *dbg);
            }
            dump_bf16_last(lp + "_s_out", sc_.s_out, T, kDim, *dbg);
            dump_bf16_last(lp + "_after_ffn", sc_.h, T, 4 * kDim, *dbg);
            dump_f32_last(lp + "_pre_mix", sc_.pre_mix_a, T, 4, *dbg);
        }
    }

    // 4b. Automatically seed DSpark MTP context KV ring after prefill (zero extra caller steps!)
    if (is_prefill && dspark_enabled_ && seed_dspark && eff_valid > 0) {
        dspark_seed_prefill_context(kv_slot, eff_valid);
    }

    if (out_prompt_logprobs && score_targets && score_n > 0) {
        compute_chunk_prompt_logprobs(T, score_targets, score_n, *out_prompt_logprobs);
    }

    if (!compute_logits || eff_valid <= 0) {
        Dsv41StepResult res;
        res.step_ms = now_ms() - t0;
        return res;
    }

    // 5. Final hc_pre + RMSNorm + Direct MME LM Head (on LAST valid token eff_valid-1!) + 24-TPC Argmax (+ DFly2 prev_h capture!)
    if (is_prefill && dfly2_enabled_ && eff_valid > 0 && eff_valid <= int(token_ids.size())) {
        dfly_last_tok_[size_t(kv_slot)] = token_ids[size_t(eff_valid - 1)];
    }
    const uint32_t V_loc = uint32_t(tp4_vocab());
    const uint32_t v_off = uint32_t(tp4_vocab_off());
    const MmeTemplate& lm_t1 = use_tp4_dense_ ? mme_lmhead_tp4_t1_ : mme_lmhead_t1_;
    {
        const uint64_t h_last = sc_.h + uint64_t(eff_valid - 1) * 4 * kDim * 2;
        const uint64_t pm_last = sc_.pre_mix_a + uint64_t(eff_valid - 1) * 4 * 4;
        DirectPlan pl_head(rt_);
        DirectTpcTensor t_fn[4] = {
            t3(h_last, DType::BF16, kDim, 4, 1),
            t2(pm_last, DType::F32, 4, 1),
            t1(shared_w_->addr("norm.weight"), DType::BF16, kDim),
            t2(sc_.h_norm, DType::BF16, kDim, 1),
        };
        const uint32_t s_eps[1] = {f32_bits(kNormEps)};
        pl_head.add_tpc_grid(k_.final_norm, t_fn, s_eps, {1u, 1, 1, 1, 1}, 0, 24, -1, 0, 0);
        pl_head.add_mme(lm_t1, sc_.h_norm, shared_w_->addr("head.weight"), sc_.logits, 0,
                        0, 1, 1);
        if (is_prefill && dfly2_enabled_) {
            const uint32_t max_sl = uint32_t(std::max(8, cfg_.max_slots));
            DirectTpcTensor t_sv[5] = {
                t2(sc_.h_norm, DType::BF16, kDim, 1),
                t2(sc_.dfly_prev_h, DType::BF16, kDim, max_sl),
                t3(sc_.dfly_tmp_cidx, DType::I32, kIdxTopK, 1, 3),
                t3(sc_.dfly_c_idxs, DType::I32, kIdxTopK, max_sl, 3),
                t1(sc_.committed_buf, DType::I32, 1),
            };
            const uint32_t s_sv[3] = {1u, 0u, uint32_t(kv_slot)};
            pl_head.add_tpc_grid(k_.dfly_save_state, t_sv, s_sv, {40u, 1, 1, 1, 1}, 0, 24, 0, 1, -1);
        }
        DirectTpcTensor t_am[3] = {
            t2(sc_.logits, DType::F32, V_loc, 1),
            t3(sc_.argmax_val, DType::F32, 64, 24, 1),
            t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
        };
        const uint32_t s_am[2] = {V_loc, v_off};
        pl_head.add_tpc_grid(k_.argmax, t_am, s_am, {24u, 1, 1, 1, 1}, 0, 24, 1, lm_t1.signal_count, use_tp4_dense_ ? 2 : -1);
        if (use_tp4_dense_) {
            DirectTpcTensor t_r3[7] = {
                t2(sc_.h_norm, DType::BF16, kDim, 1),
                t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
                t3(sc_.dfly_cand_ids, DType::I32, 64u, 24u, 1),
                t3(sc_.argmax_val, DType::F32, 64, 24, 1),
                t3(sc_.argmax_idx, DType::I32, 64, 24, 1),
                t1(sc_.tok_ids, DType::I32, 1),
                t2(sc_.tp4_ag_part, DType::F32, 64, 1),
            };
            const uint32_t s_r3[2] = {0u, 3u};
            pl_head.add_tpc_grid(k_.dfly_cand_lmhead, t_r3, s_r3, {1u, 1, 1, 1, 1}, 0, 24, 2, 24u, -1);
        }
        pl_head.prepare();
        pl_head.run();
    }

    if (dbg && dbg->enabled) {
        dump_bf16_last("hnorm", sc_.h_norm, 1, kDim, *dbg);
    }

    float best_v = -1.0e30f;
    int32_t best_i = 0;
    if (EpCommunicator* const tpc = tp_comm_eff(); use_tp4_dense_ && tpc) {
        tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, 64u, hcclFloat32);
        tpc->synchronize();
        uint32_t raw[4 * 64]{};
        rt_.pdma_d2h_sync(sc_.tp4_ag_recv, raw, sizeof(raw));
        for (int r = 0; r < 4; ++r) {
            float v = 0.0f;
            int32_t idx = 0;
            std::memcpy(&v, &raw[r * 64 + 0], 4);
            std::memcpy(&idx, &raw[r * 64 + 1], 4);
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    } else {
        // 6. Download 24-TPC argmax results (6 KiB total) and reduce on CPU
        float mv[24 * 64];
        int32_t mi[24 * 64];
        DirectRuntime::PdmaD2H d2hs[2] = {
            {sc_.argmax_val, mv, sizeof(mv)},
            {sc_.argmax_idx, mi, sizeof(mi)},
        };
        rt_.pdma_d2h_scatter_sync(d2hs);

        for (int p = 0; p < 24; ++p) {
            const float v = mv[p * 64];
            const int32_t idx = mi[p * 64];
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }

    Dsv41StepResult res;
    res.next_token = best_i;
    res.max_logit = best_v;
    res.step_ms = now_ms() - t0;
    if (copy_logits) {
        if (use_tp4_dense_) {
            gather_tp4_logits(0, 1);
            download_slot_logits(0, res.logits);
        } else {
            res.logits.resize(size_t(kVocab));
            rt_.pdma_d2h_sync(sc_.logits, res.logits.data(), size_t(kVocab) * 4);
        }
    }
    return res;
}

void Dsv41Engine::compute_chunk_prompt_logprobs(int T, const int32_t* targets, int score_n,
                                              std::vector<PromptTokenLogprob>& out) {
    if (score_n <= 0 || !targets) return;
    cov_bf16_full_lmhead_calls_.fetch_add(1, std::memory_order_relaxed);
    {
        DirectPlan pl_fn(rt_);
        DirectTpcTensor t_fn[4] = {
            t3(sc_.h, DType::BF16, kDim, 4, T),
            t2(sc_.pre_mix_a, DType::F32, 4, T),
            t1(shared_w_->addr("norm.weight"), DType::BF16, kDim),
            t2(sc_.h_norm, DType::BF16, kDim, T),
        };
        const uint32_t s_eps[1] = {f32_bits(kNormEps)};
        pl_fn.add_tpc_grid(k_.final_norm, t_fn, s_eps, {uint32_t(T), 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        pl_fn.prepare();
        pl_fn.run();
    }

    std::vector<float> lg_buf;
    const uint64_t head_addr = shared_w_->addr("head.weight");
    const MmeTemplate& tm16 = use_tp4_dense_ ? mme_lmhead_tp4_t16_ : mme_lmhead_t16_;
    const MmeTemplate& tm8  = use_tp4_dense_ ? mme_lmhead_tp4_t8_  : mme_lmhead_t8_;
    const MmeTemplate& tm4  = use_tp4_dense_ ? mme_lmhead_tp4_t4_  : mme_lmhead_t4_;
    const MmeTemplate& tm1  = use_tp4_dense_ ? mme_lmhead_tp4_t1_  : mme_lmhead_t1_;
    for (int row = 0; row < score_n;) {
        int b = 1;
        const MmeTemplate* tmpl = &tm1;
        if (score_n - row >= 16 && tm16.signal_count > 0) {
            b = 16;
            tmpl = &tm16;
        } else if (score_n - row >= 8 && tm8.signal_count > 0) {
            b = 8;
            tmpl = &tm8;
        } else if (score_n - row >= 4 && tm4.signal_count > 0) {
            b = 4;
            tmpl = &tm4;
        }
        {
            DirectPlan pl_lm(rt_);
            pl_lm.add_mme(*tmpl, sc_.h_norm + uint64_t(row) * uint64_t(kDim) * 2ull, head_addr, sc_.logits, 0,
                          -1, 0, -1);
            pl_lm.prepare();
            pl_lm.run();
        }
        if (use_tp4_dense_) {
            gather_tp4_logits(0, b);
            download_slot_logits_range(0, b, lg_buf);
        } else {
            const size_t n_floats = size_t(b) * size_t(kVocab);
            lg_buf.resize(n_floats);
            rt_.pdma_d2h_sync(sc_.logits, lg_buf.data(), n_floats * sizeof(float));
        }

        for (int r = 0; r < b; ++r) {
            const float* row_lg = lg_buf.data() + size_t(r) * size_t(kVocab);
            const int32_t tgt = targets[row + r];
            double max_v = -std::numeric_limits<double>::infinity();
            int32_t top1_id = 0;
            for (int v = 0; v < kVocab; ++v) {
                const double x = double(row_lg[v]);
                if (std::isfinite(x) && x > max_v) {
                    max_v = x;
                    top1_id = v;
                }
            }
            const double tgt_v = (tgt >= 0 && tgt < kVocab && std::isfinite(row_lg[tgt]))
                                     ? double(row_lg[tgt])
                                     : -1.0e30;
            double sum_exp = 0.0;
            int32_t rank = 1;
            for (int v = 0; v < kVocab; ++v) {
                const float xf = row_lg[v];
                if (!std::isfinite(xf)) continue;
                const double x = double(xf);
                sum_exp += std::exp(x - max_v);
                if (x > tgt_v || (x == tgt_v && v < tgt)) ++rank;
            }
            const double lse = max_v + std::log(std::max(sum_exp, 1.0e-300));
            PromptTokenLogprob entry;
            entry.token_id = tgt;
            entry.logprob = float(tgt_v - lse);
            entry.rank = rank;
            entry.top1_id = top1_id;
            entry.top1_logprob = float(max_v - lse);
            out.push_back(entry);
        }
        row += b;
    }
}


Dsv41StepResult Dsv41Engine::decode_step(int32_t token_id,
                                         int pos,
                                         bool copy_logits,
                                         Dsv41StepDebug* dbg) {
    auto _llm_step_guard = scoped_llm_step_guard();
    drain_c1_commit();
    drain_pf_lookahead();
    c1_deferred_ingest_pending_ = false;
    const bool g1 = is_dp2_tp4() && (dp_rank_ == 1);
    if (!g1 && host_kv_.enabled()) {
        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, 0, KvHbmRegion::Decode);
    }
    if (!g1 && kv_.paged_idx) {
        if (!kv_.idx_pool.cow_ensure_writable_tokens(rt_, syn_st_, 0, pos, pos + 1)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted on CoW split in decode_step");
        }
        if (!ensure_idx_mapped(0, pos + 1)) {
            throw std::runtime_error("dsv41: paged idx_k pool exhausted in decode_step (pos=" +
                                     std::to_string(pos) + ")");
        }
    }
    if (!g1) set_slot_kv_seq_len(0, std::max(slot_kv_seq_len(0), pos + 1));
    ensure_decode_plans();
    if (dbg && dbg->enabled) {
        return run_forward_dynamic(0, {token_id}, pos, /*is_prefill=*/false, /*dp_mode=*/false, copy_logits, dbg);
    }

    // ---- FAST PATH: Zero-Rebuild Pre-Built DirectPlans + Zero-Host-Wait 40-Layer Tier-2 HCL Chain! ----
    const double t0 = now_ms();

    // 1. CPU Engram lookup (< 15 us) + single scattered Direct PDMA H2D upload
    drain_c1_engram_prelaunch();
    auto& hist = g1 ? c1_g1_hist_ : comp_hist_[0];
    if (g1 && c1_g1_prev_pos_ == pos && pos > 0) {
        if (int(hist.size()) < pos) hist.resize(size_t(pos), -1);
        for (int k = 0; k < 3; ++k) {
            const int p = pos - 3 + k;
            if (p >= 0) hist[size_t(p)] = c1_g1_prev3_[k];
        }
    }
    engram_->push_tokens(hist, pos, &token_id, 1);
    engram_->lookup_tokens_bf16(0, hist, pos, 1, h_engram_l1_->as<uint16_t>());
    engram_->lookup_tokens_bf16(1, hist, pos, 1, h_engram_l14_->as<uint16_t>());

    const int32_t pos_val = pos;
    static const uint16_t kZeroAttnDec[kDim] = {};
    DirectRuntime::PdmaH2D h2ds[5] = {
        {&token_id, sc_.tok_ids, 4u},
        {&pos_val, sc_.pos_buf, 4u},
        {h_engram_l1_->data(), sc_.engram_emb_l1, uint32_t(6144 * 2)},
        {h_engram_l14_->data(), sc_.engram_emb_l14, uint32_t(6144 * 2)},
        {kZeroAttnDec, sc_.attn_out_part, uint32_t(sizeof(kZeroAttnDec))},
    };
    rt_.pdma_h2d_scatter_sync(std::span<const DirectRuntime::PdmaH2D>(h2ds, g1 ? 5u : 4u));

    const int parity = ((pos + 1) & 1) == 0 ? 1 : 0;  // 1 when ratio=2 group just completed!
    const bool use_lc_mme = !g1 && (pos > 127) && use_hbm_bf16_dense_;
    if (use_lc_mme) ensure_decode_lc_plans();
    const bool use_t1_mme_idx = !g1 && use_lc_mme && (idx_mme_t1_64k_[0] != nullptr);
    if (use_t1_mme_idx) ensure_idx_mirror(0, pos + 1);
    auto get_dec_pre = [&](int l) -> DirectPlan& {
        if (g1) return *dec_pre_g1_[l];
        if (use_lc_mme && dec_layers_lc_pre_[l][0]) {
            return (dec_layers_lc_pre_[l][1] && parity == 1) ? *dec_layers_lc_pre_[l][1] : *dec_layers_lc_pre_[l][0];
        }
        auto& dl = dec_layers_[l];
        return (dl.pre_moe[1] && parity == 1) ? *dl.pre_moe[1] : *dl.pre_moe[0];
    };
    auto patch_t1_128k = [&](int slot, uint64_t ik_base, int ratio, uint32_t base_k, uint32_t n_tiles, uint32_t max_cmp_l,
                             bool local_mir = false) {
        auto& pl = *idx_mme_t1_64k_[slot];
        pl.set_opt_mask((n_tiles >= 64u) ? ~uint64_t(0) : ((1ull << n_tiles) - 1ull));
        for (uint32_t ti = 0; ti < n_tiles; ++ti) {
            const uint32_t k_loc = ti * 8192u;
            const uint32_t ko = base_k + k_loc;
            const uint64_t ka = local_mir
                                    ? (ik_base + uint64_t(k_loc) * kIdxDim * 2ull)
                                    : ((ko + 8192u <= max_cmp_l) ? (ik_base + uint64_t(ko) * kIdxDim * 2ull) : ik_base);
            pl.patch_addr(int(ti), ka);
            pl.patch_srf(int(ti), ko);
        }
        pl.patch_srf(16, uint32_t(ratio));
    };
    auto patch_t1_tail = [&](int slot, uint64_t ik_base, int ratio, uint32_t j_start) {
        auto& pl = *idx_tail_t1_[slot];
        pl.patch_addr(0, ik_base);
        pl.patch_srf(0, uint32_t(ratio));
        pl.patch_srf(2, j_start << 2);
    };
    // Streaming 64K-segment (or 16 MiB streaming idx_mirror) T=1 MME Indexer runner: returns true if Top-K was executed!
    auto run_t1_stream_idx = [&](DirectPlan* pl_a, int l, int kv_owner, int ratio, int clen,
                                 uint64_t ik_base, uint32_t max_cmp_l) -> bool {
        const bool do_stream = use_pf_stream_idx_ && (clen > 65536);
        const uint32_t n_segs = do_stream ? ((uint32_t(clen) + 65535u) >> 16) : 1u;
        for (uint32_t seg = 0u; seg < n_segs; ++seg) {
            const uint32_t k_seg = seg << 16;
            const uint32_t seg_len = std::min<uint32_t>(65536u, uint32_t(clen) - k_seg);
            uint32_t mme_end_loc = (seg_len / 8192u) * 8192u;
            uint32_t rem_loc = seg_len - mme_end_loc;
            if (do_stream || kv_.stream_idx_mirror || rem_loc > 512u || mme_end_loc == 0u) {
                mme_end_loc = ((seg_len + 8191u) / 8192u) * 8192u;
                rem_loc = 0u;
            }
            patch_t1_128k(0, ik_base, ratio, k_seg, mme_end_loc / 8192u, max_cmp_l, kv_.stream_idx_mirror);
            DirectPlan* arr[6];
            int na = 0;
            if (seg == 0u) arr[na++] = pl_a;
            if (kv_.stream_idx_mirror) {
                patch_idx_unpack_seg(kv_owner, 0, int(k_seg), int(seg_len), ratio, /*zero_base_dst=*/true);
                arr[na++] = idx_unpack_seg_[0].get();
            }
            arr[na++] = idx_mme_t1_64k_[0].get();
            if (rem_loc > 0u) {
                patch_t1_tail(0, ik_base, ratio, k_seg + mme_end_loc);
                arr[na++] = idx_tail_t1_[0].get();
            }
            if (do_stream) {
                const uint32_t nf_flag = (seg + 1u == n_segs && n_segs > 1u) ? 0x400u : 0u;
                idx_topk_stream_t1_->patch_srf(0, uint32_t(ratio));
                idx_topk_stream_t1_->patch_srf(1, ((l == 20) ? 1u : 0u) | 0x200u | nf_flag | (seg << 16));
                arr[na++] = idx_topk_stream_t1_.get();
            }
            rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
        }
        return do_stream;
    };
    auto t1_idx_patch_masks = [&](int l, uint32_t& mme_m, uint32_t& tail_m) {
        mme_m = 0u; tail_m = 0u;
        const int ii = use_t1_mme_idx ? index_source_ordinal(l) : -1;
        if (ii < 0) return;
        const int ratio = Dsv41KvCache::compress_ratio(l);
        const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
        if (clen <= kIdxTopK) return;
        if (l > 20 && clen > 16384) return;
        if ((use_pf_stream_idx_ && clen > 65536) || kv_.stream_idx_mirror) {
            mme_m = 3u;
            tail_m = 3u;
            return;
        }
        if (l > 20) return;
        const int slot = ii & 1;  // L2/L14 -> 0, L8/L20 -> 1
        uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
        uint32_t rem = uint32_t(clen) - mme_end;
        if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
        if (mme_end <= 131072u) {
            mme_m = (1u << slot);
            if (rem > 0u) tail_m = (1u << slot);
        } else {
            mme_m = 3u;
            if (rem > 0u) tail_m = 1u;
        }
    };

    if (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported() &&
        !(use_tp_w13_tb() && layer_wht64_mask_ != 0ull)) {
        // FULL 40-LAYER ZERO-HOST-WAIT HARDWARE CHAIN (SM2 <-> SM3 LongSO)
        dec_embed_->run();

        const int kChunk = use_tp4_dense_ ? 6 : 13;
        for (int l0 = 0; l0 < 40; l0 += kChunk) {
            const int l1 = std::min(40, l0 + kChunk);
            uint64_t pending_credits = 0;
            uint32_t used_mme_m = 0u, used_tail_m = 0u;
            for (int l = l0; l < l1; ++l) {
                auto& dl = dec_layers_[l];
                const int ii_raw = use_lc_mme ? index_source_ordinal(l) : -1;
                const int ii = use_t1_mme_idx ? ii_raw : -1;
                const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
                const int ratio_l = Dsv41KvCache::compress_ratio(l);
                const bool hk_lc_sync = !g1 && host_kv_.enabled() && use_lc_mme && (ii_raw >= 0);
                const bool hk_short_ingest = !g1 && host_kv_.enabled() && !use_lc_mme && (kv_src_l >= 0) &&
                                             (ratio_l == 1 || parity == 1);

                uint64_t seq = 0;
                if (hk_lc_sync) {
                    DirectPlan* pl_topk = (dec_lc_idx_topk_[ii_raw][1] && parity == 1)
                                              ? dec_lc_idx_topk_[ii_raw][1].get()
                                              : dec_lc_idx_topk_[ii_raw][0].get();
                    DirectPlan* pl_b = (dec_lc_idx_b_[ii_raw][1] && parity == 1)
                                           ? dec_lc_idx_b_[ii_raw][1].get()
                                           : dec_lc_idx_b_[ii_raw][0].get();
                    const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
                    if (use_t1_mme_idx) {
                        DirectPlan* pl_a = (dec_lc_idx_a_[ii_raw][1] && parity == 1)
                                               ? dec_lc_idx_a_[ii_raw][1].get()
                                               : dec_lc_idx_a_[ii_raw][0].get();
                        const uint64_t ik_base = kv_.index_mirror ? kv_.idx_mirror(kv_owner) : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
                        const uint32_t max_cmp_l = uint32_t((ratio_l == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
                        const int clen = (ratio_l == 2) ? ((pos + 1) >> 1) : (pos + 1);
                        if (clen <= kIdxTopK) {
                            pl_topk->set_opt_mask(~uint64_t(0));
                            DirectPlan* arr[2] = {pl_a, pl_topk};
                            rt_.run_chain(arr);
                        } else if (l > 20 && clen > 16384) {
                            pl_topk->set_opt_mask(~uint64_t(0));
                            DirectPlan* arr[3] = {pl_a, idx_mme_t1_pruned_.get(), pl_topk};
                            rt_.run_chain(arr);
                        } else if ((use_pf_stream_idx_ && clen > 65536) || kv_.stream_idx_mirror) {
                            const bool did_topk = run_t1_stream_idx(pl_a, l, kv_owner, ratio_l, clen, ik_base, max_cmp_l);
                            const bool has_4c_l = (kv_src_l >= 0) && (ratio_l == 1 || parity == 1);
                            if (!did_topk) {
                                pl_topk->set_opt_mask(~uint64_t(0));
                                pl_topk->run();
                            } else if (has_4c_l) {
                                pl_topk->set_opt_mask(0ull);
                                pl_topk->run();
                            }
                        } else {
                            pl_topk->set_opt_mask(~uint64_t(0));
                            uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                            uint32_t rem = uint32_t(clen) - mme_end;
                            if (rem > 512u || mme_end == 0u) {
                                mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u;
                                rem = 0u;
                            }
                            bool first_pair = true;
                            for (uint32_t bk = 0u; bk < mme_end; bk += 262144u) {
                                const uint32_t nt0 = std::min<uint32_t>(16u, (mme_end - bk) / 8192u);
                                patch_t1_128k(0, ik_base, ratio_l, bk, nt0, max_cmp_l);
                                const bool has1 = (bk + 131072u < mme_end);
                                if (has1) {
                                    const uint32_t nt1 = std::min<uint32_t>(16u, (mme_end - (bk + 131072u)) / 8192u);
                                    patch_t1_128k(1, ik_base, ratio_l, bk + 131072u, nt1, max_cmp_l);
                                }
                                const bool is_last = (bk + 262144u >= mme_end);
                                DirectPlan* arr[5];
                                int na = 0;
                                if (first_pair) arr[na++] = pl_a;
                                arr[na++] = idx_mme_t1_64k_[0].get();
                                if (has1) arr[na++] = idx_mme_t1_64k_[1].get();
                                if (is_last) {
                                    if (rem > 0u) {
                                        patch_t1_tail(0, ik_base, ratio_l, mme_end);
                                        arr[na++] = idx_tail_t1_[0].get();
                                    }
                                    arr[na++] = pl_topk;
                                }
                                rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
                                first_pair = false;
                            }
                        }
                        used_mme_m = 0u; used_tail_m = 0u;
                    } else {
                        pl_topk->run();
                    }
                    if (kv_src_l >= 0 && (ratio_l == 1 || parity == 1)) {
                        host_kv_.ingest_positions(rt_, kv_, kv_src_l, 0, &pos_val, 1, ratio_l);
                    }
                    const int sl0 = 0;
                    host_kv_.sync_and_remap_c_idxs(rt_, syn_st_, kv_, kv_owner, &sl0, 1, sc_.c_idxs, l);
                    seq = rt_.submit_plan_signal_hcl(*pl_b, /*also_fence63=*/true, /*also_host=*/false);
                } else if (ii >= 0) {
                    DirectPlan* pl_a = (dec_lc_idx_a_[ii][1] && parity == 1) ? dec_lc_idx_a_[ii][1].get() : dec_lc_idx_a_[ii][0].get();
                    DirectPlan* pl_b = (dec_lc_idx_b_[ii][1] && parity == 1) ? dec_lc_idx_b_[ii][1].get() : dec_lc_idx_b_[ii][0].get();
                    const int ratio = Dsv41KvCache::compress_ratio(l);
                    const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
                    const uint64_t ik_base = kv_.index_mirror ? kv_.idx_mirror(kv_owner) : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
                    const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
                    const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                    const int slot = (l > 20) ? 1 : (ii & 1);
                    if (clen <= kIdxTopK) {
                        pl_b->set_opt_mask(~uint64_t(0));
                        DirectPlan* arr[2] = {pl_a, pl_b};
                        seq = rt_.submit_chain_signal_hcl(arr, /*also_fence63=*/true, /*also_host=*/false);
                    } else if (l > 20 && clen > 16384) {
                        pl_b->set_opt_mask(~uint64_t(0));
                        DirectPlan* arr[3] = {pl_a, idx_mme_t1_pruned_.get(), pl_b};
                        seq = rt_.submit_chain_signal_hcl(arr, /*also_fence63=*/true, /*also_host=*/false);
                    } else if ((use_pf_stream_idx_ && clen > 65536) || kv_.stream_idx_mirror) {
                        const bool did_topk = run_t1_stream_idx(pl_a, l, kv_owner, ratio, clen, ik_base, max_cmp_l);
                        pl_b->set_opt_mask(did_topk ? 0ull : ~uint64_t(0));
                        seq = rt_.submit_plan_signal_hcl(*pl_b, /*also_fence63=*/true, /*also_host=*/false);
                        used_mme_m = 0u; used_tail_m = 0u;
                    } else {
                        pl_b->set_opt_mask(~uint64_t(0));
                        uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                        uint32_t rem = uint32_t(clen) - mme_end;
                        if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
                        if (mme_end <= 131072u) {
                            if (l <= 20) {
                                patch_t1_128k(slot, ik_base, ratio, 0u, mme_end / 8192u, max_cmp_l);
                                used_mme_m |= (1u << slot);
                                if (rem > 0u) { patch_t1_tail(slot, ik_base, ratio, mme_end); used_tail_m |= (1u << slot); }
                            }
                            if (rem > 0u) {
                                DirectPlan* arr[4] = {pl_a, idx_mme_t1_64k_[slot].get(), idx_tail_t1_[slot].get(), pl_b};
                                seq = rt_.submit_chain_signal_hcl(arr, /*also_fence63=*/true, /*also_host=*/false);
                            } else {
                                DirectPlan* arr[3] = {pl_a, idx_mme_t1_64k_[slot].get(), pl_b};
                                seq = rt_.submit_chain_signal_hcl(arr, /*also_fence63=*/true, /*also_host=*/false);
                            }
                        } else {
                            bool first_pair = true;
                            for (uint32_t bk = 0u; bk < mme_end; bk += 262144u) {
                                const uint32_t nt0 = std::min<uint32_t>(16u, (mme_end - bk) / 8192u);
                                patch_t1_128k(0, ik_base, ratio, bk, nt0, max_cmp_l);
                                const bool has1 = (bk + 131072u < mme_end);
                                if (has1) {
                                    const uint32_t nt1 = std::min<uint32_t>(16u, (mme_end - (bk + 131072u)) / 8192u);
                                    patch_t1_128k(1, ik_base, ratio, bk + 131072u, nt1, max_cmp_l);
                                }
                                const bool is_last = (bk + 262144u >= mme_end);
                                DirectPlan* arr[5];
                                int na = 0;
                                if (first_pair) arr[na++] = pl_a;
                                arr[na++] = idx_mme_t1_64k_[0].get();
                                if (has1) arr[na++] = idx_mme_t1_64k_[1].get();
                                if (is_last) {
                                    if (rem > 0u) { patch_t1_tail(0, ik_base, ratio, mme_end); arr[na++] = idx_tail_t1_[0].get(); }
                                    arr[na++] = pl_b;
                                    seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
                                } else {
                                    rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
                                    used_mme_m = 0u; used_tail_m = 0u;
                                }
                                first_pair = false;
                            }
                            used_mme_m |= 3u;
                            if (rem > 0u) used_tail_m |= 1u;
                        }
                    }
                } else {
                    DirectPlan& pl_pre = get_dec_pre(l);
                    seq = rt_.submit_plan_signal_hcl(pl_pre, /*also_fence63=*/true, /*also_host=*/false);
                }

                uint32_t nm = 0u, nt = 0u;
                if (l + 1 < l1) t1_idx_patch_masks(l + 1, nm, nt);
                const bool next_conflicts = ((used_mme_m & nm) != 0u) || ((used_tail_m & nt) != 0u);
                const bool next_hk_sync = host_kv_.enabled() && use_lc_mme && (l + 1 < l1) &&
                                          (index_source_ordinal(l + 1) >= 0);
                const bool is_chunk_end = (l + 1 == l1) || next_conflicts || next_hk_sync || hk_short_ingest;

                if (use_tp4_dense_) {
                    const bool dec1_ag = is_dp2_tp4() ? c1_use_ep8_ag() : tp4_use_ag(1);
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                    if (dec1_ag) comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kDim), hcclBfloat16);
                    else         comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kDim), hcclBfloat16, hcclSum);
                    const auto ev_att = comm_->record_long_so();

                    uint64_t seq_ffn = 0;
                    rt_.submit_plan_after_hcl(uint32_t(ev_att.long_so_index), ev_att.target_value,
                                              *dl.post_attn, /*signal_host=*/false, &seq_ffn, /*also_fence63=*/false);
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                    if (dec1_ag) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kDim), hcclBfloat16);
                    else         comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kDim), hcclBfloat16, hcclSum);
                    const auto ev_ffn = comm_->record_long_so();

                    rt_.submit_plan_after_hcl(uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                              *dec_post_moe_for(l), /*signal_host=*/is_chunk_end,
                                              /*out_hcl_seq=*/nullptr, /*also_fence63=*/true);
                } else {
                    const hcclDataType_t moe_dt = use_hcl_fp32_ ? hcclFloat32 : hcclBfloat16;
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq);
                    if (use_small_t_ag_ && !use_fp8_sh2_) {
                        comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kDim), moe_dt);
                    } else {
                        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kDim), moe_dt, hcclSum);
                    }
                    const auto hcl_ev = comm_->record_long_so();

                    rt_.submit_overlap_then_join_hcl(*dl.shared,
                                                     uint32_t(hcl_ev.long_so_index),
                                                     hcl_ev.target_value,
                                                     *dec_post_moe_for(l),
                                                     /*signal_host=*/is_chunk_end,
                                                     /*out_hcl_seq=*/nullptr,
                                                     /*also_fence63=*/true);
                }
                if (is_chunk_end) {
                    rt_.wait_host_credits(1);
                    used_mme_m = 0u; used_tail_m = 0u;
                    if (hk_short_ingest) {
                        host_kv_.ingest_positions(rt_, kv_, kv_src_l, 0, &pos_val, 1, ratio_l);
                    }
                }
            }
            (void)pending_credits;
        }

        // Final Norm + Direct MME LM Head + 24-TPC Argmax (skipped on Group 1 in DP2xTP4!)
        if (!g1) {
            if (dec_head_is_two_stage_) cov_two_stage_lmhead_calls_.fetch_add(1, std::memory_order_relaxed);
            else cov_bf16_full_lmhead_calls_.fetch_add(1, std::memory_order_relaxed);
            dec_head_->run();
        }
    } else {
        // Single-card or Tier-1 fallback
        dec_embed_->run();
        for (int l = 0; l < 40; ++l) {
            auto& dl = dec_layers_[l];
            const int ii_raw = use_lc_mme ? index_source_ordinal(l) : -1;
            const int ii = use_t1_mme_idx ? ii_raw : -1;
            const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
            const int ratio_l = Dsv41KvCache::compress_ratio(l);
            if (host_kv_.enabled() && use_lc_mme && ii_raw >= 0) {
                DirectPlan* pl_topk = (dec_lc_idx_topk_[ii_raw][1] && parity == 1)
                                          ? dec_lc_idx_topk_[ii_raw][1].get()
                                          : dec_lc_idx_topk_[ii_raw][0].get();
                DirectPlan* pl_b = (dec_lc_idx_b_[ii_raw][1] && parity == 1)
                                       ? dec_lc_idx_b_[ii_raw][1].get()
                                       : dec_lc_idx_b_[ii_raw][0].get();
                const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
                if (use_t1_mme_idx) {
                    DirectPlan* pl_a = (dec_lc_idx_a_[ii_raw][1] && parity == 1)
                                           ? dec_lc_idx_a_[ii_raw][1].get()
                                           : dec_lc_idx_a_[ii_raw][0].get();
                    const uint64_t ik_base = kv_.index_mirror ? kv_.idx_mirror(kv_owner) : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
                    const uint32_t max_cmp_l = uint32_t((ratio_l == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
                    const int clen = (ratio_l == 2) ? ((pos + 1) >> 1) : (pos + 1);
                    if (l > 20 && clen > 16384) {
                        pl_a->run();
                        idx_mme_t1_pruned_->run();
                        pl_topk->set_opt_mask(~uint64_t(0));
                        pl_topk->run();
                    } else if (clen > kIdxTopK && ((use_pf_stream_idx_ && clen > 65536) || kv_.stream_idx_mirror)) {
                        const bool did_topk = run_t1_stream_idx(pl_a, l, kv_owner, ratio_l, clen, ik_base, max_cmp_l);
                        const bool has_4c_l = (kv_src_l >= 0) && (ratio_l == 1 || parity == 1);
                        if (!did_topk) {
                            pl_topk->set_opt_mask(~uint64_t(0));
                            pl_topk->run();
                        } else if (has_4c_l) {
                            pl_topk->set_opt_mask(0ull);
                            pl_topk->run();
                        }
                    } else {
                        pl_a->run();
                        if (clen > kIdxTopK) {
                            uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                            uint32_t rem = uint32_t(clen) - mme_end;
                            if (rem > 512u || mme_end == 0u) {
                                mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u;
                                rem = 0u;
                            }
                            for (uint32_t bk = 0u; bk < mme_end; bk += 131072u) {
                                patch_t1_128k(0, ik_base, ratio_l, bk, std::min<uint32_t>(16u, (mme_end - bk) / 8192u), max_cmp_l);
                                idx_mme_t1_64k_[0]->run();
                            }
                            if (rem > 0u) {
                                patch_t1_tail(0, ik_base, ratio_l, mme_end);
                                idx_tail_t1_[0]->run();
                            }
                        }
                        pl_topk->set_opt_mask(~uint64_t(0));
                        pl_topk->run();
                    }
                } else {
                    pl_topk->run();
                }
                if (kv_src_l >= 0 && (ratio_l == 1 || parity == 1)) {
                    host_kv_.ingest_positions(rt_, kv_, kv_src_l, 0, &pos_val, 1, ratio_l);
                }
                const int sl0 = 0;
                host_kv_.sync_and_remap_c_idxs(rt_, syn_st_, kv_, kv_owner, &sl0, 1, sc_.c_idxs, l);
                pl_b->run();
            } else if (ii >= 0) {
                DirectPlan* pl_a = (dec_lc_idx_a_[ii][1] && parity == 1) ? dec_lc_idx_a_[ii][1].get() : dec_lc_idx_a_[ii][0].get();
                DirectPlan* pl_b = (dec_lc_idx_b_[ii][1] && parity == 1) ? dec_lc_idx_b_[ii][1].get() : dec_lc_idx_b_[ii][0].get();
                const int ratio = Dsv41KvCache::compress_ratio(l);
                const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
                const uint64_t ik_base = kv_.index_mirror ? kv_.idx_mirror(kv_owner) : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
                const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
                const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                if (l > 20 && clen > 16384) {
                    pl_a->run();
                    idx_mme_t1_pruned_->run();
                    pl_b->set_opt_mask(~uint64_t(0));
                    pl_b->run();
                } else if (clen > kIdxTopK && ((use_pf_stream_idx_ && clen > 65536) || kv_.stream_idx_mirror)) {
                    const bool did_topk = run_t1_stream_idx(pl_a, l, kv_owner, ratio, clen, ik_base, max_cmp_l);
                    pl_b->set_opt_mask(did_topk ? 0ull : ~uint64_t(0));
                    pl_b->run();
                } else {
                    pl_a->run();
                    if (clen > kIdxTopK) {
                        uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                        uint32_t rem = uint32_t(clen) - mme_end;
                        if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
                        for (uint32_t bk = 0u; bk < mme_end; bk += 131072u) {
                            patch_t1_128k(0, ik_base, ratio, bk, std::min<uint32_t>(16u, (mme_end - bk) / 8192u), max_cmp_l);
                            idx_mme_t1_64k_[0]->run();
                        }
                        if (rem > 0u) {
                            patch_t1_tail(0, ik_base, ratio, mme_end);
                            idx_tail_t1_[0]->run();
                        }
                    }
                    pl_b->set_opt_mask(~uint64_t(0));
                    pl_b->run();
                }
            } else {
                DirectPlan& pl_pre = get_dec_pre(l);
                pl_pre.run();
                if (!g1 && host_kv_.enabled() && !use_lc_mme && kv_src_l >= 0 && (ratio_l == 1 || parity == 1)) {
                    host_kv_.ingest_positions(rt_, kv_, kv_src_l, 0, &pos_val, 1, ratio_l);
                }
            }
            if (use_tp4_dense_ && comm_) {
                const bool dec1_ag = is_dp2_tp4() ? c1_use_ep8_ag() : tp4_use_ag(1);
                if (dec1_ag) comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(kDim), hcclBfloat16);
                else         comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(kDim), hcclBfloat16, hcclSum);
                comm_->synchronize();
                dl.post_attn->run();
                if (use_tp_w13_tb() && (fp8_w13_addr_[l] != 0) && use_moe_fp8_143_ && layer_uses_wht64(l)) {
                    run_tp8_wht_moe_dynamic(l, 1, sc_.x_norm, sc_.y_moe_part, /*f32_moe_out=*/false,
                                            /*do_tp4_sh=*/!g1, 1, 0ull);
                }
                if (dec1_ag) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kDim), hcclBfloat16);
                else         comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kDim), hcclBfloat16, hcclSum);
                comm_->synchronize();
                dec_post_moe_for(l)->run();
            } else {
                if (cfg_.world_size > 1 && comm_) {
                    const hcclDataType_t moe_dt = use_hcl_fp32_ ? hcclFloat32 : hcclBfloat16;
                    if (use_small_t_ag_ && !use_fp8_sh2_) {
                        comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(kDim), moe_dt);
                    } else {
                        comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(kDim), moe_dt, hcclSum);
                    }
                    dl.shared->run();
                    comm_->synchronize();
                } else {
                    dl.shared->run();
                }
                dec_post_moe_for(l)->run();
            }
        }
        if (!g1) {
            if (dec_head_is_two_stage_) cov_two_stage_lmhead_calls_.fetch_add(1, std::memory_order_relaxed);
            else cov_bf16_full_lmhead_calls_.fetch_add(1, std::memory_order_relaxed);
            dec_head_->run();
        }
    }

    float best_v = -1.0e30f;
    int32_t best_i = 0;
    if (g1) {
        // Group 1 does not compute LM head / argmax in DP2xTP4 C1.
    } else if (EpCommunicator* const tpc = tp_comm_eff(); use_tp4_dense_ && tpc) {
        tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, 64u, hcclFloat32);
        tpc->synchronize();
        uint32_t raw[4 * 64]{};
        rt_.pdma_d2h_sync(sc_.tp4_ag_recv, raw, sizeof(raw));
        for (int r = 0; r < 4; ++r) {
            float v = 0.0f;
            int32_t idx = 0;
            std::memcpy(&v, &raw[r * 64 + 0], 4);
            std::memcpy(&idx, &raw[r * 64 + 1], 4);
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    } else {
        // Download 24-TPC argmax results (6 KiB)
        float mv[24 * 64];
        int32_t mi[24 * 64];
        DirectRuntime::PdmaD2H d2hs[2] = {
            {sc_.argmax_val, mv, sizeof(mv)},
            {sc_.argmax_idx, mi, sizeof(mi)},
        };
        rt_.pdma_d2h_scatter_sync(d2hs);

        for (int p = 0; p < 24; ++p) {
            const float v = mv[p * 64];
            const int32_t idx = mi[p * 64];
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }

    Dsv41StepResult res;
    res.next_token = best_i;
    res.max_logit = best_v;
    res.step_ms = now_ms() - t0;
    if (copy_logits && !g1) {
        if (use_tp4_dense_) {
            gather_tp4_logits(0, 1);
            download_slot_logits(0, res.logits);
        } else {
            res.logits.resize(size_t(kVocab));
            rt_.pdma_d2h_sync(sc_.logits, res.logits.data(), size_t(kVocab) * 4);
        }
    }
    return res;
}

Dsv41BatchResult Dsv41Engine::decode_batch(const int32_t* token_ids,
                                           const int32_t* positions,
                                           int B_local,
                                           bool copy_slot0_logits,
                                           std::vector<float>* out_slot0_logits) {
    auto _llm_step_guard = scoped_llm_step_guard();
    if (B_local <= 0 || B_local > 16)
        throw std::invalid_argument("dsv41: decode_batch supports B_local in {1,2,4,8,16}; use dspark FB96 for B>16");
    drain_c1_commit();
    drain_pf_lookahead();
    c1_deferred_ingest_pending_ = false;
    if (host_kv_.enabled()) {
        for (int b = 0; b < B_local; ++b) {
            if (positions[b] < 0) continue;
            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, b, KvHbmRegion::Decode);
        }
    }
    if (kv_.paged_idx) {
        for (int b = 0; b < B_local; ++b) {
            if (positions[b] < 0) continue;
            if (!kv_.idx_pool.cow_ensure_writable_tokens(rt_, syn_st_, b, positions[b], positions[b] + 1)) {
                throw std::runtime_error("dsv41: paged idx_k pool exhausted on CoW split in decode_batch");
            }
            if (!ensure_idx_mapped(b, positions[b] + 1)) {
                throw std::runtime_error("dsv41: paged idx_k pool exhausted in decode_batch (slot=" +
                                         std::to_string(b) + ", pos=" + std::to_string(positions[b]) + ")");
            }
        }
    }
    for (int b = 0; b < B_local; ++b) {
        if (positions[b] >= 0) set_slot_kv_seq_len(b, std::max(slot_kv_seq_len(b), positions[b] + 1));
    }
    prepare_dp_bucket(B_local);
    auto& bk = dp_buckets_[dp_bucket_index(B_local)];

    const double t0 = now_ms();

    // 1. Batched per-slot CPU Engram lookup: issue ALL MADV_WILLNEED across all B_local slots x both layers in ONE wave!
    drain_c1_engram_prelaunch();
    uint16_t* dst_l1 = h_engram_l1_->as<uint16_t>();
    uint16_t* dst_l14 = h_engram_l14_->as<uint16_t>();
    int64_t h_l1[Dsv41Engine::kVerifyBatchMax * 24];
    int64_t h_l14[Dsv41Engine::kVerifyBatchMax * 24];
    std::memset(h_l1, 0, size_t(B_local) * 24u * sizeof(int64_t));
    std::memset(h_l14, 0, size_t(B_local) * 24u * sizeof(int64_t));
    for (int b = 0; b < B_local; ++b) {
        if (positions[b] < 0) continue;
        auto& hist = comp_hist_[size_t(b)];
        engram_->push_tokens(hist, positions[b], &token_ids[b], 1);
        engram_->compute_hashes(0, hist, positions[b], 1, h_l1 + size_t(b) * 24);
        engram_->compute_hashes(1, hist, positions[b], 1, h_l14 + size_t(b) * 24);
    }
    engram_->prefetch_bf16(0, h_l1, B_local);
    engram_->prefetch_bf16(1, h_l14, B_local);
    engram_->gather_bf16(0, h_l1, B_local, dst_l1);
    engram_->gather_bf16(1, h_l14, B_local, dst_l14);

    // 2. Single scattered Direct PDMA H2D upload (tok_ids[B], pos_buf[B], engram_l1[B], engram_l14[B])
    DirectRuntime::PdmaH2D h2ds[4] = {
        {token_ids, sc_.tok_ids, uint32_t(B_local * 4)},
        {positions, sc_.pos_buf, uint32_t(B_local * 4)},
        {h_engram_l1_->data(), sc_.engram_emb_l1, uint32_t(B_local * 6144 * 2)},
        {h_engram_l14_->data(), sc_.engram_emb_l14, uint32_t(B_local * 6144 * 2)},
    };
    rt_.pdma_h2d_scatter_sync(h2ds);

    EpCommunicator* const tpc = tp_comm_eff();
    const int parity_b1 = (B_local == 1 && (((positions[0] + 1) & 1) == 0)) ? 1 : 0;
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    const bool use_t2_tp = (tpc && tpc->tier() == 2 && tpc->hw_chain_supported());
    const bool use_t2_dp = (dp_comm_ && dp_comm_->tier() == 2 && dp_comm_->hw_chain_supported());
    const bool use_t2_all = use_t2 && (!is_dp2_tp4() || (use_t2_tp && use_t2_dp));
    const bool use_lc_mme = (B_local == 1) && (positions[0] > 127) && use_hbm_bf16_dense_;
    if (use_lc_mme) ensure_dp_b1_lc_plans();
    const bool use_t1_mme_idx = use_lc_mme && (bk.pre_attn_idx_a[0][0] != nullptr) && (idx_mme_t1_64k_[0] != nullptr);
    const int pos0 = positions[0];
    if (B_local > 1 && kv_.index_mirror) idx_mirror_slot_ = -1;
    if (use_t1_mme_idx) ensure_idx_mirror(0, pos0 + 1);

    auto get_b1_pre = [&](int l) -> DirectPlan& {
        if (use_lc_mme && bk.pre_attn_lc[l][0]) {
            return (bk.pre_attn_lc[l][1] && parity_b1 == 1) ? *bk.pre_attn_lc[l][1] : *bk.pre_attn_lc[l][0];
        }
        auto& dl = bk.layers[l];
        return (dl.pre_attn[1] && parity_b1 == 1) ? *dl.pre_attn[1] : *dl.pre_attn[0];
    };
    auto patch_t1_128k = [&](int slot, uint64_t ik_base, int ratio, uint32_t base_k, uint32_t n_tiles, uint32_t max_cmp_l,
                             bool local_mir = false) {
        auto& pl = *idx_mme_t1_64k_[slot];
        pl.set_opt_mask((n_tiles >= 64u) ? ~uint64_t(0) : ((1ull << n_tiles) - 1ull));
        for (uint32_t ti = 0; ti < n_tiles; ++ti) {
            const uint32_t k_loc = ti * 8192u;
            const uint32_t ko = base_k + k_loc;
            const uint64_t ka = local_mir
                                    ? (ik_base + uint64_t(k_loc) * kIdxDim * 2ull)
                                    : ((ko + 8192u <= max_cmp_l) ? (ik_base + uint64_t(ko) * kIdxDim * 2ull) : ik_base);
            pl.patch_addr(int(ti), ka);
            pl.patch_srf(int(ti), ko);
        }
        pl.patch_srf(16, uint32_t(ratio));
    };
    auto patch_t1_tail = [&](int slot, uint64_t ik_base, int ratio, uint32_t j_start) {
        auto& pl = *idx_tail_t1_[slot];
        pl.patch_addr(0, ik_base);
        pl.patch_srf(0, uint32_t(ratio));
        pl.patch_srf(2, j_start << 2);
    };
    auto run_b1_stream_idx = [&](DirectPlan* pl_a, int l, int kv_owner, int ratio, int clen,
                                 uint64_t ik_base, uint32_t max_cmp_l) -> bool {
        const bool do_stream = use_pf_stream_idx_ && (clen > 65536);
        const uint32_t n_segs = do_stream ? ((uint32_t(clen) + 65535u) >> 16) : 1u;
        for (uint32_t seg = 0u; seg < n_segs; ++seg) {
            const uint32_t k_seg = seg << 16;
            const uint32_t seg_len = std::min<uint32_t>(65536u, uint32_t(clen) - k_seg);
            uint32_t mme_end_loc = (seg_len / 8192u) * 8192u;
            uint32_t rem_loc = seg_len - mme_end_loc;
            if (do_stream || kv_.stream_idx_mirror || rem_loc > 512u || mme_end_loc == 0u) {
                mme_end_loc = ((seg_len + 8191u) / 8192u) * 8192u;
                rem_loc = 0u;
            }
            patch_t1_128k(0, ik_base, ratio, k_seg, mme_end_loc / 8192u, max_cmp_l, kv_.stream_idx_mirror);
            DirectPlan* arr[6];
            int na = 0;
            if (seg == 0u) arr[na++] = pl_a;
            if (kv_.stream_idx_mirror) {
                patch_idx_unpack_seg(kv_owner, 0, int(k_seg), int(seg_len), ratio, /*zero_base_dst=*/true);
                arr[na++] = idx_unpack_seg_[0].get();
            }
            arr[na++] = idx_mme_t1_64k_[0].get();
            if (rem_loc > 0u) {
                patch_t1_tail(0, ik_base, ratio, k_seg + mme_end_loc);
                arr[na++] = idx_tail_t1_[0].get();
            }
            if (do_stream) {
                const uint32_t nf_flag = (seg + 1u == n_segs && n_segs > 1u) ? 0x400u : 0u;
                idx_topk_stream_t1_->patch_srf(0, uint32_t(ratio));
                idx_topk_stream_t1_->patch_srf(1, ((l == 20) ? 1u : 0u) | 0x200u | nf_flag | (seg << 16));
                arr[na++] = idx_topk_stream_t1_.get();
            }
            rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
        }
        return do_stream;
    };
    auto submit_b1_pre = [&](int l) -> uint64_t {
        const int ii = use_t1_mme_idx ? index_source_ordinal(l) : -1;
        if (ii >= 0) {
            DirectPlan* pl_a = (bk.pre_attn_idx_a[ii][1] && parity_b1 == 1) ? bk.pre_attn_idx_a[ii][1].get() : bk.pre_attn_idx_a[ii][0].get();
            DirectPlan* pl_b = (bk.pre_attn_idx_b[ii][1] && parity_b1 == 1) ? bk.pre_attn_idx_b[ii][1].get() : bk.pre_attn_idx_b[ii][0].get();
            const int ratio = Dsv41KvCache::compress_ratio(l);
            const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
            const uint64_t ik_base = kv_.index_mirror ? kv_.idx_mirror(kv_owner) : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
            const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
            const int clen = (ratio == 2) ? ((pos0 + 1) >> 1) : (pos0 + 1);
            const int slot = (l > 20) ? 1 : (ii & 1);
            if (clen <= kIdxTopK) {
                pl_b->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[2] = {pl_a, pl_b};
                return rt_.submit_chain_signal_hcl(arr, /*also_fence63=*/true, /*also_host=*/false);
            }
            if (l > 20 && clen > 16384) {
                pl_b->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[3] = {pl_a, idx_mme_t1_pruned_.get(), pl_b};
                return rt_.submit_chain_signal_hcl(arr, /*also_fence63=*/true, /*also_host=*/false);
            }
            if ((use_pf_stream_idx_ && clen > 65536) || kv_.stream_idx_mirror) {
                const bool did_topk = run_b1_stream_idx(pl_a, l, kv_owner, ratio, clen, ik_base, max_cmp_l);
                pl_b->set_opt_mask(did_topk ? 0ull : ~uint64_t(0));
                return rt_.submit_plan_signal_hcl(*pl_b, /*also_fence63=*/true, /*also_host=*/false);
            }
            pl_b->set_opt_mask(~uint64_t(0));
            uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
            uint32_t rem = uint32_t(clen) - mme_end;
            if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
            if (mme_end <= 131072u) {
                if (l <= 20) {
                    patch_t1_128k(slot, ik_base, ratio, 0u, mme_end / 8192u, max_cmp_l);
                    if (rem > 0u) patch_t1_tail(slot, ik_base, ratio, mme_end);
                }
                if (rem > 0u) {
                    DirectPlan* arr[4] = {pl_a, idx_mme_t1_64k_[slot].get(), idx_tail_t1_[slot].get(), pl_b};
                    return rt_.submit_chain_signal_hcl(arr, /*also_fence63=*/true, /*also_host=*/false);
                }
                DirectPlan* arr[3] = {pl_a, idx_mme_t1_64k_[slot].get(), pl_b};
                return rt_.submit_chain_signal_hcl(arr, /*also_fence63=*/true, /*also_host=*/false);
            }
            uint64_t seq = 0;
            bool first_pair = true;
            for (uint32_t bk_off = 0u; bk_off < mme_end; bk_off += 262144u) {
                const uint32_t nt0 = std::min<uint32_t>(16u, (mme_end - bk_off) / 8192u);
                patch_t1_128k(0, ik_base, ratio, bk_off, nt0, max_cmp_l);
                const bool has1 = (bk_off + 131072u < mme_end);
                if (has1) {
                    const uint32_t nt1 = std::min<uint32_t>(16u, (mme_end - (bk_off + 131072u)) / 8192u);
                    patch_t1_128k(1, ik_base, ratio, bk_off + 131072u, nt1, max_cmp_l);
                }
                const bool is_last = (bk_off + 262144u >= mme_end);
                DirectPlan* arr[5];
                int na = 0;
                if (first_pair) arr[na++] = pl_a;
                arr[na++] = idx_mme_t1_64k_[0].get();
                if (has1) arr[na++] = idx_mme_t1_64k_[1].get();
                if (is_last) {
                    if (rem > 0u) { patch_t1_tail(0, ik_base, ratio, mme_end); arr[na++] = idx_tail_t1_[0].get(); }
                    arr[na++] = pl_b;
                    seq = rt_.submit_chain_signal_hcl(std::span<DirectPlan* const>(arr, size_t(na)), /*also_fence63=*/true, /*also_host=*/false);
                } else {
                    rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
                }
                first_pair = false;
            }
            return seq;
        }
        return rt_.submit_plan_signal_hcl(get_b1_pre(l), /*also_fence63=*/true, /*also_host=*/false);
    };

    auto run_hk_pre_and_sync = [&](int l, bool signal_hcl, uint64_t* out_seq) -> DirectPlan* {
        const int ii = index_source_ordinal(l);
        const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
        const int ratio_l = Dsv41KvCache::compress_ratio(l);
        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
        DirectPlan* pl_a = (B_local == 1 && bk.pre_attn_hk_a[ii][1] && parity_b1 == 1) ? bk.pre_attn_hk_a[ii][1].get() : bk.pre_attn_hk_a[ii][0].get();
        DirectPlan* pl_b = (B_local == 1 && bk.pre_attn_hk_b[ii][1] && parity_b1 == 1) ? bk.pre_attn_hk_b[ii][1].get() : bk.pre_attn_hk_b[ii][0].get();
        if (B_local == 1 && use_t1_mme_idx) {
            DirectPlan* m_a = (bk.pre_attn_idx_a[ii][1] && parity_b1 == 1) ? bk.pre_attn_idx_a[ii][1].get() : bk.pre_attn_idx_a[ii][0].get();
            const uint64_t ik_base = kv_.index_mirror ? kv_.idx_mirror(kv_owner) : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
            const uint32_t max_cmp_l = uint32_t((ratio_l == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
            const int clen = (ratio_l == 2) ? ((pos0 + 1) >> 1) : (pos0 + 1);
            if (clen <= kIdxTopK) {
                pl_a->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[2] = {m_a, pl_a};
                rt_.run_chain(arr);
            } else if (l > 20 && clen > 16384) {
                pl_a->set_opt_mask(~uint64_t(0));
                DirectPlan* arr[3] = {m_a, idx_mme_t1_pruned_.get(), pl_a};
                rt_.run_chain(arr);
            } else if ((use_pf_stream_idx_ && clen > 65536) || kv_.stream_idx_mirror) {
                const bool did_topk = run_b1_stream_idx(m_a, l, kv_owner, ratio_l, clen, ik_base, max_cmp_l);
                const bool has_4c_l = (kv_src_l >= 0) && (ratio_l == 1 || parity_b1 == 1);
                if (!did_topk) {
                    pl_a->set_opt_mask(~uint64_t(0));
                    pl_a->run();
                } else if (has_4c_l) {
                    pl_a->set_opt_mask(0ull);
                    pl_a->run();
                }
            } else {
                pl_a->set_opt_mask(~uint64_t(0));
                uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                uint32_t rem = uint32_t(clen) - mme_end;
                if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
                bool first_pair = true;
                for (uint32_t bk_off = 0u; bk_off < mme_end; bk_off += 262144u) {
                    const uint32_t nt0 = std::min<uint32_t>(16u, (mme_end - bk_off) / 8192u);
                    patch_t1_128k(0, ik_base, ratio_l, bk_off, nt0, max_cmp_l);
                    const bool has1 = (bk_off + 131072u < mme_end);
                    if (has1) patch_t1_128k(1, ik_base, ratio_l, bk_off + 131072u, std::min<uint32_t>(16u, (mme_end - (bk_off + 131072u)) / 8192u), max_cmp_l);
                    const bool is_last = (bk_off + 262144u >= mme_end);
                    DirectPlan* arr[5];
                    int na = 0;
                    if (first_pair) arr[na++] = m_a;
                    arr[na++] = idx_mme_t1_64k_[0].get();
                    if (has1) arr[na++] = idx_mme_t1_64k_[1].get();
                    if (is_last) {
                        if (rem > 0u) { patch_t1_tail(0, ik_base, ratio_l, mme_end); arr[na++] = idx_tail_t1_[0].get(); }
                        arr[na++] = pl_a;
                    }
                    rt_.run_chain(std::span<DirectPlan* const>(arr, size_t(na)));
                    first_pair = false;
                }
            }
        } else {
            pl_a->run();
        }
        if (kv_src_l >= 0) {
            for (int b = 0; b < B_local; ++b) {
                if (positions[b] >= 0 && (ratio_l == 1 || (positions[b] & 1) == 1)) {
                    host_kv_.ingest_positions(rt_, kv_, kv_src_l, b, &positions[b], 1, ratio_l);
                }
            }
        }
        int slot_arr[Dsv41Engine::kVerifyBatchMax];
        for (int b = 0; b < B_local; ++b) slot_arr[b] = (positions[b] >= 0) ? b : -1;
        host_kv_.sync_and_remap_c_idxs(rt_, syn_st_, kv_, kv_owner, slot_arr, B_local, sc_.c_idxs, l);
        if (signal_hcl) {
            *out_seq = rt_.submit_plan_signal_hcl(*pl_b, /*also_fence63=*/true, /*also_host=*/false);
            return nullptr;
        }
        pl_b->run();
        return pl_b;
    };

    // 3. Embed + 40-Layer DPxEP Hardware Chain + Batched MME LM Head + Batched Argmax!
    bk.embed->run();

    if (use_tp4_dense_ && use_t2_all && !(use_tp_w13_tb() && layer_wht64_mask_ != 0ull)) {
        const int kChunk = 4;
        for (int l0 = 0; l0 < 40; l0 += kChunk) {
            const int l1 = std::min(40, l0 + kChunk);
            for (int l = l0; l < l1; ++l) {
                auto& dl = bk.layers[l];
                const int ii_hk = index_source_ordinal(l);
                const bool hk_split_l = host_kv_.enabled() && (ii_hk >= 0) && ((B_local > 1) || use_lc_mme);
                const bool next_is_hk = (l + 1 < l1) && host_kv_.enabled() && (index_source_ordinal(l + 1) >= 0) && ((B_local > 1) || use_lc_mme);
                const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
                const int ratio_l = Dsv41KvCache::compress_ratio(l);
                const bool hk_short_ingest = host_kv_.enabled() && (B_local == 1) && !use_lc_mme && (kv_src_l >= 0) && (ratio_l == 1 || parity_b1 == 1);
                const bool next_is_idx = use_t1_mme_idx && (l + 1 < l1) && (index_source_ordinal(l + 1) >= 0);
                const bool is_chunk_end = (l + 1 == l1) || next_is_idx || next_is_hk || hk_short_ingest;

                uint64_t seq_att = 0;
                if (hk_split_l) {
                    run_hk_pre_and_sync(l, /*signal_hcl=*/true, &seq_att);
                } else {
                    seq_att = (B_local == 1)
                                  ? submit_b1_pre(l)
                                  : rt_.submit_plan_signal_hcl(*dl.pre_attn[0], /*also_fence63=*/false, /*also_host=*/false);
                }
                if (is_dp2_tp4()) {
                    tpc->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                    if (dp2_tp4_att_ag(B_local)) tpc->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(B_local) * kDim, hcclBfloat16);
                    else                         tpc->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(B_local) * kDim, hcclBfloat16, hcclSum);
                    const auto ev_att = tpc->record_long_so();

                    uint64_t seq_ag = 0;
                    rt_.submit_plan_after_hcl(uint32_t(ev_att.long_so_index), ev_att.target_value,
                                              *dl.post_attn, /*signal_host=*/false, &seq_ag, /*also_fence63=*/true);
                    HclSyncInfo ev_ag{};
                    if ((B_local % 4) == 0) {
                        const size_t chunk_elems = size_t(B_local / 4) * kDim;
                        comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                        comm_->all_gather(sc_.x_norm + uint64_t(tp_rank_) * chunk_elems * 2ull,
                                          sc_.x_glob, chunk_elems, hcclBfloat16);
                        ev_ag = comm_->record_long_so();
                    } else {
                        dp_comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                        dp_comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(B_local) * kDim, hcclBfloat16);
                        ev_ag = dp_comm_->record_long_so();
                    }

                    DirectPlan* ffn_chain[2] = {dl.moe_glob.get(), dl.shared.get()};
                    uint64_t seq_ffn = 0;
                    rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                        ffn_chain, /*signal_host=*/false, &seq_ffn, /*also_fence63=*/false);
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                    comm_->all_reduce(sc_.y_moe_glob, sc_.y_moe_sum, size_t(dp_groups_ * B_local) * kDim,
                                      dp2_moe_f32() ? hcclFloat32 : hcclBfloat16, hcclSum);
                    const auto ev_ffn = comm_->record_long_so();

                    rt_.submit_plan_after_hcl(uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                              *bk.post_moe_for(l), /*signal_host=*/is_chunk_end,
                                              /*out_hcl_seq=*/nullptr, /*also_fence63=*/true);
                } else {
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                    // Keep Phase-0 RTR enabled on sc_.attn_out (o_ao): it lives in scratch union
                    // branch u_a2 aliasing u_a1 (Indexer buffers written/read in pre_attn before
                    // seq_att), so eliding RTR for B_local >= 4 would risk racing with a peer's
                    // live pre_attn Indexer execution.
                    if (tp4_use_ag(B_local)) comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(B_local) * kDim, hcclBfloat16);
                    else                     comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(B_local) * kDim, hcclBfloat16, hcclSum);
                    const auto ev_att = comm_->record_long_so();

                    DirectPlan* ffn_chain[3] = {dl.post_attn.get(), dl.moe_glob.get(), dl.shared.get()};
                    uint64_t seq_ffn = 0;
                    rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                        ffn_chain, /*signal_host=*/false, &seq_ffn, /*also_fence63=*/false);
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ffn);
                    {
                        CommStreamDesc ag_desc{};
                        ag_desc.allow_rtr_elision = true;
                        if (tp4_use_ag(B_local)) (void)comm_->all_gather_async(sc_.y_moe_part, sc_.y_moe_ag, size_t(B_local) * kDim, hcclBfloat16, ag_desc);
                        else                     comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(B_local) * kDim, hcclBfloat16, hcclSum);
                    }
                    const auto ev_ffn = comm_->record_long_so();

                    rt_.submit_plan_after_hcl(uint32_t(ev_ffn.long_so_index), ev_ffn.target_value,
                                              *bk.post_moe_for(l), /*signal_host=*/is_chunk_end,
                                              /*out_hcl_seq=*/nullptr, /*also_fence63=*/true);
                }
                if (is_chunk_end) rt_.wait_host_credits(1);
                if (hk_short_ingest) {
                    host_kv_.ingest_positions(rt_, kv_, kv_src_l, 0, &positions[0], 1, ratio_l);
                }
            }
        }
    } else if (bk.use_dyn_moe && use_t2) {
        // B_local == 1 (C8 Pure) Active-Only 4-Stage MME||TPC Pipelined FP8_152 t8 MoE + Split Shared + MME Attn/Indexer!
        const int e_loc = ep_local_experts();
        const int e_half = e_loc / 2;
        constexpr uint32_t m_cap = 8u;
        const uint64_t x_stride   = uint64_t(m_cap) * kDim;
        const uint64_t w13_stride = uint64_t(2 * kInterDim) * kDim;
        const uint64_t y13_stride = uint64_t(m_cap) * (2 * kInterDim) * 2ull;
        const uint64_t a_stride   = uint64_t(m_cap) * kInterDim;
        const uint64_t w2_stride  = uint64_t(kDim) * kInterDim;
        const uint64_t y2_stride  = uint64_t(m_cap) * kDim * 2ull;
        const uint32_t gather_credits = std::min<uint32_t>(24u, uint32_t(e_loc));
        int32_t exp_cnts[64];
        std::vector<DirectMmeJob> j13_a, j13_b, j2_a, j2_b;
        j13_a.reserve(size_t(e_half));
        j13_b.reserve(size_t(e_loc - e_half));
        j2_a.reserve(size_t(e_half));
        j2_b.reserve(size_t(e_loc - e_half));

        for (int l = 0; l < 40; ++l) {
            auto& dl = bk.layers[l];
            const int ii_hk = index_source_ordinal(l);
            const bool hk_split_l = host_kv_.enabled() && use_lc_mme && (ii_hk >= 0);
            const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
            const int ratio_l = Dsv41KvCache::compress_ratio(l);
            uint64_t seq_ag = 0;
            if (hk_split_l) {
                run_hk_pre_and_sync(l, /*signal_hcl=*/true, &seq_ag);
            } else {
                seq_ag = submit_b1_pre(l);
            }
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
            {
                CommStreamDesc ag_desc{};
                ag_desc.allow_rtr_elision = true;
                (void)comm_->all_gather_async(sc_.x_norm, sc_.x_glob, size_t(B_local) * kDim, hcclBfloat16, ag_desc);
            }
            const auto ev_ag = comm_->record_long_so();

            DirectPlan& sh_ag = dl.shared_up ? *dl.shared_up : *dl.shared;
            rt_.submit_overlap_then_route_rx_gather(sh_ag, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                    *dl.moe_prep, sc_.moe_route_cnt, 64u * 24u * 4u, *bk.moe_gather);
            rt_.wait_host_credits(1);
            if (!hk_split_l && host_kv_.enabled() && !use_lc_mme && kv_src_l >= 0 && (ratio_l == 1 || parity_b1 == 1)) {
                host_kv_.ingest_positions(rt_, kv_, kv_src_l, 0, &positions[0], 1, ratio_l);
            }
            const int32_t* rcnt = static_cast<const int32_t*>(rt_.pdma_rx_data());
            for (int e = 0; e < e_loc; ++e) exp_cnts[e] = 0;
            for (int p = 0; p < 24; ++p) {
                const int32_t* row = rcnt + p * 64;
                for (int e = 0; e < e_loc; ++e) exp_cnts[e] += row[e];
            }
            if (kv_trace_.enabled()) {
                kv_trace_.record_moe_counts(l, exp_cnts, e_loc, B_local, /*is_decode=*/true);
            }

            j13_a.clear(); j13_b.clear();
            j2_a.clear();  j2_b.clear();
            for (int e = 0; e < e_loc; ++e) {
                if (exp_cnts[e] <= 0) continue;
                DirectMmeJob jm13{&mme_moe13_fp8_t8_, sc_.moe_x_exp + uint64_t(e) * x_stride,
                                  fp8_w13_addr_[l] + uint64_t(e) * w13_stride,
                                  sc_.moe_y_w13 + uint64_t(e) * y13_stride, 0};
                DirectMmeJob jm2{&mme_moe2_fp8_t8_, sc_.moe_act_exp + uint64_t(e) * a_stride,
                                 fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                                 sc_.moe_y_w2 + uint64_t(e) * y2_stride, 0};
                if (e < e_half) { j13_a.push_back(jm13); j2_a.push_back(jm2); }
                else            { j13_b.push_back(jm13); j2_b.push_back(jm2); }
            }

            DirectPlan* exec_pl = nullptr;
            bk.dyn_moe_set->reset();
            if (bk.dyn_moe_exec_pipe && !j13_a.empty() && !j13_b.empty()) {
                const uint32_t c13_a = bk.dyn_moe_set->set_stage(0u, j13_a, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                const uint32_t c13_b = bk.dyn_moe_set->set_stage(1u, j13_b, /*has_wait=*/false, 0u, 2u, rt_.sob_base() + 1u);
                const uint32_t c2_a  = bk.dyn_moe_set->set_stage(2u, j2_a,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 4u);
                const uint32_t c2_b  = bk.dyn_moe_set->set_stage(3u, j2_b,  /*has_wait=*/true, 24u, 2u, rt_.sob_base() + 4u);
                bk.dyn_moe_exec_pipe->set_dyn_wait(0, c13_a);
                bk.dyn_moe_exec_pipe->set_dyn_wait(1, c13_b);
                bk.dyn_moe_exec_pipe->set_dyn_wait(2, c2_a + c2_b);
                exec_pl = bk.dyn_moe_exec_pipe.get();
            } else {
                std::vector<DirectMmeJob>& j13_all = j13_a.empty() ? j13_b : j13_a;
                std::vector<DirectMmeJob>& j2_all  = j2_a.empty()  ? j2_b  : j2_a;
                if (j13_all.empty()) {
                    j13_all.push_back({&mme_moe13_fp8_t8_, sc_.moe_x_exp, fp8_w13_addr_[l], sc_.moe_y_w13, 0});
                    j2_all.push_back({&mme_moe2_fp8_t8_, sc_.moe_act_exp, fp8_w2_addr_[l], sc_.moe_y_w2, 0});
                }
                const uint32_t c13 = bk.dyn_moe_set->set_stage(0u, j13_all, /*has_wait=*/false, 0u, 3u, rt_.sob_base() + 0u);
                const uint32_t c2  = bk.dyn_moe_set->set_stage(1u, j2_all,  /*has_wait=*/true, 24u, 3u, rt_.sob_base() + 2u);
                bk.dyn_moe_exec->set_dyn_wait(0, c13);
                bk.dyn_moe_exec->set_dyn_wait(1, c2);
                exec_pl = bk.dyn_moe_exec.get();
            }

            const bool has_sh_dn = (dl.shared_dn != nullptr);
            const uint64_t seq_rs = rt_.submit_dyn_upload_join_gather_signal_hcl(
                bk.dyn_moe_set.get(), gather_credits, *exec_pl, /*also_fence63=*/has_sh_dn, /*also_host=*/false);
            comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
            comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(B_local) * kDim,
                                  (!use_tp4_dense_ && use_hcl_fp32_) ? hcclFloat32 : hcclBfloat16, hcclSum);
            const auto ev_rs = comm_->record_long_so();

            const bool need_host = (l == 39);
            if (has_sh_dn) {
                rt_.submit_overlap_then_join_hcl(*dl.shared_dn, uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                 *bk.post_moe_for(l), /*signal_host=*/need_host, nullptr, /*also_fence63=*/true);
            } else {
                rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                          *bk.post_moe_for(l), /*signal_host=*/need_host, nullptr, /*also_fence63=*/true);
            }
            if (need_host) rt_.wait_host_credits(1);
        }
    } else if (use_t2) {
        // FULL 40-LAYER ZERO-HOST-WAIT DPxEP TIER-2 HARDWARE CHAIN:
        //   pre_attn(B) -> [HCL AllGather(x_norm->x_glob) || shared(B)] -> moe_glob(W*B) -> HCL ReduceScatter -> post_moe(B)
        const int kChunk = (B_local == 1) ? 13 : 4;
        for (int l0 = 0; l0 < 40; l0 += kChunk) {
            const int l1 = std::min(40, l0 + kChunk);
            for (int l = l0; l < l1; ++l) {
                auto& dl = bk.layers[l];
                const int ii_hk = index_source_ordinal(l);
                const bool hk_split_l = host_kv_.enabled() && (ii_hk >= 0) && ((B_local > 1) || use_lc_mme);
                const bool next_is_hk = (l + 1 < l1) && host_kv_.enabled() && (index_source_ordinal(l + 1) >= 0) && ((B_local > 1) || use_lc_mme);
                const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
                const int ratio_l = Dsv41KvCache::compress_ratio(l);
                const bool hk_short_ingest = host_kv_.enabled() && (B_local == 1) && !use_lc_mme && (kv_src_l >= 0) && (ratio_l == 1 || parity_b1 == 1);
                const bool next_is_idx = use_t1_mme_idx && (l + 1 < l1) && (index_source_ordinal(l + 1) >= 0);
                const bool is_chunk_end = (l + 1 == l1) || next_is_idx || next_is_hk || hk_short_ingest;

                // Stage A: pre_attn -> signals SM3 LongSO (for AllGather) AND fence63 (so shared starts immediately!)
                uint64_t seq_ag = 0;
                if (hk_split_l) {
                    run_hk_pre_and_sync(l, /*signal_hcl=*/true, &seq_ag);
                } else {
                    seq_ag = (B_local == 1)
                                 ? submit_b1_pre(l)
                                 : rt_.submit_plan_signal_hcl(*dl.pre_attn[0], /*also_fence63=*/true, /*also_host=*/false);
                }
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(B_local) * kDim, hcclBfloat16);
                const auto ev_ag = comm_->record_long_so();

                // Stage B: Overlap shared(B) with AllGather, join BOTH, run moe_glob(W*B), signal SM3 LongSO (for ReduceScatter)!
                uint64_t seq_rs = 0;
                if (dl.shared_up && dl.shared_dn) {
                    rt_.submit_overlap_then_join_hcl(*dl.shared_up, uint32_t(ev_ag.long_so_index), ev_ag.target_value,
                                                     *dl.moe_glob, /*signal_host=*/false, &seq_rs, /*also_fence63=*/true);
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
                    comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(B_local) * kDim,
                                          (!use_tp4_dense_ && use_hcl_fp32_) ? hcclFloat32 : hcclBfloat16, hcclSum);
                    const auto ev_rs = comm_->record_long_so();
                    rt_.submit_overlap_then_join_hcl(*dl.shared_dn, uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                     *bk.post_moe_for(l), /*signal_host=*/is_chunk_end, nullptr, /*also_fence63=*/true);
                } else {
                    rt_.submit_overlap_then_join_hcl(*dl.shared,
                                                     uint32_t(ev_ag.long_so_index),
                                                     ev_ag.target_value,
                                                     *dl.moe_glob,
                                                     /*signal_host=*/false,
                                                     &seq_rs,
                                                     /*also_fence63=*/false);
                    comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
                    comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(B_local) * kDim,
                                          (!use_tp4_dense_ && use_hcl_fp32_) ? hcclFloat32 : hcclBfloat16, hcclSum);
                    const auto ev_rs = comm_->record_long_so();
                    rt_.submit_plan_after_hcl(uint32_t(ev_rs.long_so_index),
                                              ev_rs.target_value,
                                              *bk.post_moe_for(l),
                                              /*signal_host=*/is_chunk_end,
                                              /*out_hcl_seq=*/nullptr,
                                              /*also_fence63=*/true);
                }
                if (is_chunk_end) rt_.wait_host_credits(1);
                if (hk_short_ingest) {
                    host_kv_.ingest_positions(rt_, kv_, kv_src_l, 0, &positions[0], 1, ratio_l);
                }
            }
        }
    } else {
        for (int l = 0; l < 40; ++l) {
            auto& dl = bk.layers[l];
            const int ii_hk = index_source_ordinal(l);
            const bool hk_split_l = host_kv_.enabled() && (ii_hk >= 0) && ((B_local > 1) || use_lc_mme);
            const int kv_src_l = Dsv41KvCache::kv_src_slot(l);
            const int ratio_l = Dsv41KvCache::compress_ratio(l);
            const int ii = use_t1_mme_idx ? ii_hk : -1;
            if (hk_split_l) {
                run_hk_pre_and_sync(l, /*signal_hcl=*/false, nullptr);
            } else if (ii >= 0) {
                DirectPlan* pl_a = (bk.pre_attn_idx_a[ii][1] && parity_b1 == 1) ? bk.pre_attn_idx_a[ii][1].get() : bk.pre_attn_idx_a[ii][0].get();
                DirectPlan* pl_b = (bk.pre_attn_idx_b[ii][1] && parity_b1 == 1) ? bk.pre_attn_idx_b[ii][1].get() : bk.pre_attn_idx_b[ii][0].get();
                const int ratio = Dsv41KvCache::compress_ratio(l);
                const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
                const uint64_t ik_base = kv_.index_mirror ? kv_.idx_mirror(kv_owner) : (kv_.paged_idx ? kv_.idx_pool.pool_base_addr() : kv_.idx_addr(kv_owner, 0));
                const uint32_t max_cmp_l = uint32_t((ratio == 2) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
                const int clen = (ratio == 2) ? ((pos0 + 1) >> 1) : (pos0 + 1);
                if (l > 20 && clen > 16384) {
                    pl_a->run();
                    idx_mme_t1_pruned_->run();
                    pl_b->set_opt_mask(~uint64_t(0));
                    pl_b->run();
                } else if (clen > kIdxTopK && ((use_pf_stream_idx_ && clen > 65536) || kv_.stream_idx_mirror)) {
                    const bool did_topk = run_b1_stream_idx(pl_a, l, kv_owner, ratio, clen, ik_base, max_cmp_l);
                    pl_b->set_opt_mask(did_topk ? 0ull : ~uint64_t(0));
                    pl_b->run();
                } else {
                    pl_a->run();
                    if (clen > kIdxTopK) {
                        uint32_t mme_end = (uint32_t(clen) / 8192u) * 8192u;
                        uint32_t rem = uint32_t(clen) - mme_end;
                        if (rem > 512u || mme_end == 0u) { mme_end = ((uint32_t(clen) + 8191u) / 8192u) * 8192u; rem = 0u; }
                        for (uint32_t bk_off = 0u; bk_off < mme_end; bk_off += 131072u) {
                            patch_t1_128k(0, ik_base, ratio, bk_off, std::min<uint32_t>(16u, (mme_end - bk_off) / 8192u), max_cmp_l);
                            idx_mme_t1_64k_[0]->run();
                        }
                        if (rem > 0u) {
                            patch_t1_tail(0, ik_base, ratio, mme_end);
                            idx_tail_t1_[0]->run();
                        }
                    }
                    pl_b->set_opt_mask(~uint64_t(0));
                    pl_b->run();
                }
            } else {
                DirectPlan& pl_pre = (B_local == 1) ? get_b1_pre(l) : *dl.pre_attn[0];
                pl_pre.run();
                if (host_kv_.enabled() && B_local == 1 && !use_lc_mme && kv_src_l >= 0 && (ratio_l == 1 || parity_b1 == 1)) {
                    host_kv_.ingest_positions(rt_, kv_, kv_src_l, 0, &positions[0], 1, ratio_l);
                }
            }
            if (use_tp4_dense_ && comm_) {
                if (is_dp2_tp4()) {
                    if (dp2_tp4_att_ag(B_local)) tpc->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(B_local) * kDim, hcclBfloat16);
                    else                         tpc->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(B_local) * kDim, hcclBfloat16, hcclSum);
                    tpc->synchronize();
                    dl.post_attn->run();
                    if ((B_local % 4) == 0) {
                        const size_t chunk_elems = size_t(B_local / 4) * kDim;
                        comm_->all_gather(sc_.x_norm + uint64_t(tp_rank_) * chunk_elems * 2ull,
                                          sc_.x_glob, chunk_elems, hcclBfloat16);
                        comm_->synchronize();
                    } else {
                        dp_comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(B_local) * kDim, hcclBfloat16);
                        dp_comm_->synchronize();
                    }
                    if (dl.moe_glob) {
                        dl.moe_glob->run();
                    } else {
                        run_tp8_wht_moe_dynamic(l, dp_groups_ * B_local, sc_.x_glob, sc_.y_moe_glob,
                                                dp2_moe_f32(), /*do_tp4_sh=*/false);
                    }
                    dl.shared->run();
                    comm_->all_reduce(sc_.y_moe_glob, sc_.y_moe_sum, size_t(dp_groups_ * B_local) * kDim,
                                      dp2_moe_f32() ? hcclFloat32 : hcclBfloat16, hcclSum);
                    comm_->synchronize();
                } else {
                    if (tp4_use_ag(B_local)) comm_->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(B_local) * kDim, hcclBfloat16);
                    else                     comm_->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(B_local) * kDim, hcclBfloat16, hcclSum);
                    comm_->synchronize();
                    dl.post_attn->run();
                    dl.moe_glob->run();
                    dl.shared->run();
                    if (tp4_use_ag(B_local)) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(B_local) * kDim, hcclBfloat16);
                    else                     comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(B_local) * kDim, hcclBfloat16, hcclSum);
                    comm_->synchronize();
                }
            } else if (cfg_.world_size > 1 && comm_) {
                comm_->all_gather(sc_.x_norm, sc_.x_glob, size_t(B_local) * kDim, hcclBfloat16);
                if (dl.shared) dl.shared->run();
                else { dl.shared_up->run(); dl.shared_dn->run(); }
                comm_->synchronize();
                dl.moe_glob->run();
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(B_local) * kDim,
                                      (!use_tp4_dense_ && use_hcl_fp32_) ? hcclFloat32 : hcclBfloat16, hcclSum);
                comm_->synchronize();
            } else {
                if (dl.shared) dl.shared->run();
                else { dl.shared_up->run(); dl.shared_dn->run(); }
                dl.moe_glob->run();
            }
            bk.post_moe_for(l)->run();
        }
    }

    if (bk.head_is_two_stage) cov_two_stage_lmhead_calls_.fetch_add(1, std::memory_order_relaxed);
    else cov_bf16_full_lmhead_calls_.fetch_add(1, std::memory_order_relaxed);
    bk.head->run();

    Dsv41BatchResult res;
    res.next_tokens.resize(size_t(B_local));
    res.max_logits.resize(size_t(B_local));
    if (use_tp4_dense_ && tpc) {
        tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, size_t(B_local) * 64u, hcclFloat32);
        tpc->synchronize();
        std::vector<uint32_t> raw(4u * size_t(B_local) * 64u);
        rt_.pdma_d2h_sync(sc_.tp4_ag_recv, raw.data(), raw.size() * 4u);
        for (int b = 0; b < B_local; ++b) {
            float best_v = -1.0e30f;
            int32_t best_i = 0;
            for (int r = 0; r < 4; ++r) {
                const size_t off = (size_t(r) * size_t(B_local) + size_t(b)) * 64u;
                float v = 0.0f;
                int32_t idx = 0;
                std::memcpy(&v, &raw[off + 0], 4);
                std::memcpy(&idx, &raw[off + 1], 4);
                if (v > best_v || (v == best_v && idx < best_i)) {
                    best_v = v;
                    best_i = idx;
                }
            }
            res.next_tokens[size_t(b)] = best_i;
            res.max_logits[size_t(b)] = best_v;
        }
    } else {
        // 4. Download batched 24-TPC argmax results (6 KiB * B_local) and reduce on CPU
        std::vector<float> mv(size_t(B_local) * 24 * 64);
        std::vector<int32_t> mi(size_t(B_local) * 24 * 64);
        DirectRuntime::PdmaD2H d2hs[2] = {
            {sc_.argmax_val, mv.data(), uint32_t(mv.size() * 4)},
            {sc_.argmax_idx, mi.data(), uint32_t(mi.size() * 4)},
        };
        rt_.pdma_d2h_scatter_sync(d2hs);

        for (int b = 0; b < B_local; ++b) {
            float best_v = -1.0e30f;
            int32_t best_i = 0;
            const size_t base = size_t(b) * 24 * 64;
            for (int p = 0; p < 24; ++p) {
                const float v = mv[base + size_t(p) * 64];
                const int32_t idx = mi[base + size_t(p) * 64];
                if (v > best_v || (v == best_v && idx < best_i)) {
                    best_v = v;
                    best_i = idx;
                }
            }
            res.next_tokens[size_t(b)] = best_i;
            res.max_logits[size_t(b)] = best_v;
        }
    }
    res.step_ms = now_ms() - t0;
    if (copy_slot0_logits && out_slot0_logits) {
        if (use_tp4_dense_) {
            gather_tp4_logits(0, 1);
            download_slot_logits(0, *out_slot0_logits);
        } else {
            out_slot0_logits->resize(size_t(kVocab));
            rt_.pdma_d2h_sync(sc_.logits, out_slot0_logits->data(), size_t(kVocab) * 4);
        }
    }
    return res;
}

void Dsv41Engine::gather_tp4_logits(int first_slot, int count) {
    EpCommunicator* const tpc = tp_comm_eff();
    if (!use_tp4_dense_ || !tpc || count <= 0) return;
    drain_c1_commit();
    const int cap = std::max(48, cap_verify_tokens(cfg_.max_slots));
    if (first_slot < 0 || first_slot + count > cap)
        throw std::invalid_argument("dsv41: gather_tp4_logits invalid range");
    tpc->all_gather(sc_.logits + uint64_t(first_slot) * 32320ull * 4ull,
                    sc_.tp4_logits_full, size_t(count) * 32320u, hcclFloat32);
    tpc->synchronize();
    tp4_logits_base_ = first_slot;
    tp4_logits_rows_ = count;
}

void Dsv41Engine::gather_tp4_verify_topk(int n_slots) {
    EpCommunicator* const tpc = tp_comm_eff();
    if (!use_tp4_dense_ || !tpc || n_slots <= 0) return;
    drain_c1_commit();
    if (!use_two_stage_lmhead_ || fp8_head_addr_ == 0 ||
        lmhead_k_part_ <= 0 || lmhead_k_part_ > 63 || n_slots > sc_.argmax_max_slots) {
        tp4_sparse_rows_ = 0;
        return;
    }
    const size_t n_elems = size_t(n_slots) * 24u * 64u;
    tpc->all_gather(sc_.argmax_val, sc_.tp4_ag_val, n_elems, hcclFloat32);
    tpc->all_gather(sc_.argmax_idx, sc_.tp4_ag_idx, n_elems, hcclInt32);
    tpc->synchronize();
    tp4_sparse_rows_ = n_slots;
}

void Dsv41Engine::download_slot_logits(int slot, std::vector<float>& out) {
    drain_c1_commit();
    if (slot < 0 || slot >= std::max(48, cap_verify_tokens(cfg_.max_slots)))
        throw std::invalid_argument("dsv41: download_slot_logits invalid slot");
    out.resize(size_t(kVocab));
    if (use_tp4_dense_ && comm_) {
        if (slot < tp4_logits_base_ || slot >= tp4_logits_base_ + tp4_logits_rows_)
            throw std::invalid_argument("dsv41: download_slot_logits slot not gathered by gather_tp4_logits");
        const int rel = slot - tp4_logits_base_;
        DirectRuntime::PdmaD2H d2hs[4];
        for (int r = 0; r < 4; ++r) {
            const uint64_t off = (uint64_t(r) * uint64_t(tp4_logits_rows_) + uint64_t(rel)) * 32320ull * 4ull;
            d2hs[r] = {sc_.tp4_logits_full + off, out.data() + size_t(r) * 32320u, uint32_t(32320u * 4u)};
        }
        rt_.pdma_d2h_scatter_sync(d2hs);
        return;
    }
    rt_.pdma_d2h_sync(sc_.logits + uint64_t(slot) * uint64_t(kVocab) * 4ull,
                      out.data(), size_t(kVocab) * 4ull);
}

void Dsv41Engine::download_slot_logits_range(int first_slot, int count, std::vector<float>& out) {
    drain_c1_commit();
    const int cap = std::max(48, cap_verify_tokens(cfg_.max_slots));
    if (count <= 0 || first_slot < 0 || first_slot + count > cap)
        throw std::invalid_argument("dsv41: download_slot_logits_range invalid range");
    const size_t n_floats = size_t(count) * size_t(kVocab);
    out.resize(n_floats);
    if (use_tp4_dense_ && comm_) {
        if (first_slot < tp4_logits_base_ || first_slot + count > tp4_logits_base_ + tp4_logits_rows_)
            throw std::invalid_argument("dsv41: download_slot_logits_range range not gathered by gather_tp4_logits");
        const int rel0 = first_slot - tp4_logits_base_;
        std::vector<DirectRuntime::PdmaD2H> d2hs;
        d2hs.reserve(size_t(count) * 4u);
        for (int i = 0; i < count; ++i) {
            for (int r = 0; r < 4; ++r) {
                const uint64_t off = (uint64_t(r) * uint64_t(tp4_logits_rows_) + uint64_t(rel0 + i)) * 32320ull * 4ull;
                d2hs.push_back({sc_.tp4_logits_full + off,
                                out.data() + size_t(i) * size_t(kVocab) + size_t(r) * 32320u,
                                uint32_t(32320u * 4u)});
            }
        }
        rt_.pdma_d2h_scatter_sync(d2hs);
        return;
    }
    rt_.pdma_d2h_sync(sc_.logits + uint64_t(first_slot) * uint64_t(kVocab) * 4ull,
                      out.data(), n_floats * 4ull);
}

bool Dsv41Engine::download_verify_topk_sparse_range(int first_slot, int n_slots, std::vector<float>& vals_out,
                                                    std::vector<int32_t>& idxs_out, int& k_per_part_out) {
    if (lmhead_k_part_ <= 0 || lmhead_k_part_ > 63 ||
        first_slot < 0 || n_slots <= 0) {
        return false;
    }
    drain_c1_commit();
    if (use_tp4_dense_ && comm_) {
        if (!use_two_stage_lmhead_ || fp8_head_addr_ == 0 ||
            tp4_sparse_rows_ <= 0 || first_slot + n_slots > tp4_sparse_rows_) {
            return false;
        }
        const size_t stride_elems = size_t(tp4_sparse_rows_) * 24u * 64u;
        const size_t rank_elems = size_t(n_slots) * 24u * 64u;
        const size_t total_elems = 4u * rank_elems;
        std::vector<float> tmp_v(total_elems);
        std::vector<int32_t> tmp_i(total_elems);
        if (first_slot == 0 && n_slots == tp4_sparse_rows_) {
            DirectRuntime::PdmaD2H d2hs[2] = {
                {sc_.tp4_ag_val, tmp_v.data(), uint32_t(total_elems * 4u)},
                {sc_.tp4_ag_idx, tmp_i.data(), uint32_t(total_elems * 4u)},
            };
            rt_.pdma_d2h_scatter_sync(d2hs);
        } else {
            DirectRuntime::PdmaD2H d2hs[8];
            const uint32_t chunk_bytes = uint32_t(rank_elems * 4u);
            for (int r = 0; r < 4; ++r) {
                const uint64_t elem_off = uint64_t(r) * uint64_t(stride_elems) + uint64_t(first_slot) * 24ull * 64ull;
                d2hs[2 * r]     = {sc_.tp4_ag_val + elem_off * 4ull, tmp_v.data() + size_t(r) * rank_elems, chunk_bytes};
                d2hs[2 * r + 1] = {sc_.tp4_ag_idx + elem_off * 4ull, tmp_i.data() + size_t(r) * rank_elems, chunk_bytes};
            }
            rt_.pdma_d2h_scatter_sync(d2hs);
        }
        vals_out.resize(total_elems);
        idxs_out.resize(total_elems);
        for (int k = 0; k < n_slots; ++k) {
            for (int r = 0; r < 4; ++r) {
                const size_t src_off = (size_t(r) * size_t(n_slots) + size_t(k)) * 24u * 64u;
                const size_t dst_off = (size_t(k) * 96u + size_t(r) * 24u) * 64u;
                std::memcpy(vals_out.data() + dst_off, tmp_v.data() + src_off, 24u * 64u * sizeof(float));
                std::memcpy(idxs_out.data() + dst_off, tmp_i.data() + src_off, 24u * 64u * sizeof(int32_t));
            }
        }
        k_per_part_out = lmhead_k_part_;
        return true;
    }
    if (!last_verify_has_sparse_ || (first_slot + n_slots) > sc_.argmax_max_slots) {
        return false;
    }
    const uint64_t byte_off = uint64_t(first_slot) * 24ull * 64ull * 4ull;
    const size_t n_elems = size_t(n_slots) * 24u * 64u;
    const uint32_t bytes = uint32_t(uint64_t(n_elems) * 4ull);
    vals_out.resize(n_elems);
    idxs_out.resize(n_elems);
    DirectRuntime::PdmaD2H d2hs[2] = {
        {sc_.argmax_val + byte_off, vals_out.data(), bytes},
        {sc_.argmax_idx + byte_off, idxs_out.data(), bytes},
    };
    rt_.pdma_d2h_scatter_sync(d2hs);
    k_per_part_out = lmhead_k_part_;
    return true;
}

bool Dsv41Engine::download_verify_topk_sparse(int n_slots, std::vector<float>& vals_out,
                                              std::vector<int32_t>& idxs_out, int& k_per_part_out) {
    return download_verify_topk_sparse_range(0, n_slots, vals_out, idxs_out, k_per_part_out);
}

void Dsv41Engine::resolve_bounded_lmhead_fallbacks(int n_rows, std::vector<int32_t>& target_tokens) {
    if (n_rows <= 0 || int(target_tokens.size()) < n_rows) return;
    int uncert_count = 0;
    for (int b = 0; b < n_rows; ++b) {
        if (lmhead_token_needs_bf16_fallback(target_tokens[size_t(b)])) {
            ++uncert_count;
        }
    }
    if (uncert_count == 0) {
        cov_lmhead_bounded_certified_.fetch_add(uint64_t(n_rows), std::memory_order_relaxed);
        return;
    }
    cov_lmhead_bounded_certified_.fetch_add(uint64_t(n_rows - uncert_count), std::memory_order_relaxed);

    EpCommunicator* const tpc = tp_comm_eff();
    if (!use_tp4_dense_ || !tpc) {
        for (int b = 0; b < n_rows; ++b) {
            if (lmhead_token_needs_bf16_fallback(target_tokens[size_t(b)])) {
                target_tokens[size_t(b)] = strip_lmhead_uncertified_flag(target_tokens[size_t(b)]);
            }
        }
        return;
    }

    const uint32_t V_loc = uint32_t(tp4_vocab());
    const uint32_t v_off = uint32_t(tp4_vocab_off());
    const uint32_t kp = (lmhead_k_part_ > 0 && lmhead_k_part_ <= 63) ? uint32_t(lmhead_k_part_) : 0u;
    const MmeTemplate& lm_t1 = mme_lmhead_tp4_t1_;
    if (lm_t1.signal_count == 0) {
        throw std::runtime_error("dsv41: BoundedW8A8 BF16 fallback missing mme_lmhead_tp4_t1_");
    }

    for (int b = 0; b < n_rows; ++b) {
        const int32_t raw_tok = target_tokens[size_t(b)];
        if (!lmhead_token_needs_bf16_fallback(raw_tok)) continue;
        // P1-11: fail-closed scratch bounds guard protecting both argmax and logits row buffers.
        validate_bounded_lmhead_fallback_row(b, sc_.argmax_max_slots);

        const uint64_t am_off = uint64_t(b) * 24ull * 64ull * 4ull;
        const uint64_t h_addr = sc_.h_norm + uint64_t(b) * uint64_t(kDim) * 2ull;
        const uint64_t lg_addr = sc_.logits + uint64_t(b) * uint64_t(V_loc) * 4ull;
        const uint64_t av_addr = sc_.argmax_val + am_off;
        const uint64_t ai_addr = sc_.argmax_idx + am_off;

        {
            DirectPlan pl_fb(rt_);
            pl_fb.add_mme(lm_t1, h_addr, shared_w_->addr("head.weight"), lg_addr, 0, -1, 0, 0);
            DirectTpcTensor t_am[3] = {
                t2(lg_addr, DType::F32, V_loc, 1),
                t3(av_addr, DType::F32, 64, 24, 1),
                t3(ai_addr, DType::I32, 64, 24, 1),
            };
            const uint32_t s_am[2] = {V_loc | (kp << 24), v_off};
            pl_fb.add_tpc_grid(k_.argmax, t_am, s_am, {24u, 1, 1, 1, 1}, 0, 24, 0, lm_t1.signal_count, 1);
            DirectTpcTensor t_r3[7] = {
                t2(h_addr, DType::BF16, kDim, 1),
                t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
                t3(sc_.dfly_cand_ids, DType::I32, 64u, 24u, 1),
                t3(av_addr, DType::F32, 64, 24, 1),
                t3(ai_addr, DType::I32, 64, 24, 1),
                t1(sc_.tok_ids, DType::I32, 1),
                t2(sc_.tp4_ag_part, DType::F32, 64, 1),
            };
            const uint32_t s_r3[2] = {0u /*slot_s=0: exact BF16 certified*/, 3u};
            pl_fb.add_tpc_grid(k_.dfly_cand_lmhead, t_r3, s_r3, {1u, 1, 1, 1, 1}, 0, 24, 1, 24u, -1);
            pl_fb.prepare();
            pl_fb.run();
        }

        tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, 64u, hcclFloat32);
        tpc->synchronize();
        uint32_t raw[4 * 64]{};
        rt_.pdma_d2h_sync(sc_.tp4_ag_recv, raw, sizeof(raw));

        float best_v = -1.0e30f;
        int32_t best_i = 0;
        bool bad_bf16 = false;
        for (int r = 0; r < 4; ++r) {
            float v = 0.0f;
            int32_t idx = 0;
            std::memcpy(&v, &raw[r * 64 + 0], 4);
            std::memcpy(&idx, &raw[r * 64 + 1], 4);
            if (!std::isfinite(v) || idx < 0 || idx >= kVocab) {
                bad_bf16 = true;
            } else if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        const int32_t prev_tok = strip_lmhead_uncertified_flag(raw_tok);
        if (bad_bf16) {
            best_i = (prev_tok >= 0 && prev_tok < kVocab) ? prev_tok : 0;
        }
        target_tokens[size_t(b)] = best_i;
        const uint64_t fb_n = cov_lmhead_bounded_fallbacks_.fetch_add(1, std::memory_order_relaxed) + 1;
        if (cfg_.rank == 0 && (fb_n <= 32 || (fb_n & (fb_n - 1)) == 0)) {
            std::printf("[WARN][dsv41][BoundedW8A8] BF16 lm_head fallback #%llu row=%d/%d fp8_tok=%d -> bf16_tok=%d (changed=%d bf16_bad=%d)\n",
                        static_cast<unsigned long long>(fb_n), b, n_rows, prev_tok, best_i,
                        (prev_tok != best_i) ? 1 : 0, bad_bf16 ? 1 : 0);
        }
    }
}

void Dsv41Engine::profile_c1_breakdown(int pos) {
    // Runs micro-benchmarks of every individual kernel and phase on rank 0 (plus full 40-layer breakdown).
    if (cfg_.rank != 0) return;
    ensure_decode_plans();

    const int32_t pos_val = pos;
    rt_.pdma_h2d_sync(&pos_val, sc_.pos_buf, 4);

    auto bench_prepared = [&](DirectPlan& pl, int iters = 20) -> double {
        pl.run();  // warmup
        const double t0 = now_ms();
        for (int i = 0; i < iters; ++i) pl.run();
        return (now_ms() - t0) * 1000.0 / double(iters);  // us
    };
    auto bench_plan = [&](DirectPlan& pl, int iters = 20) -> double {
        pl.prepare();
        return bench_prepared(pl, iters);
    };

    // 1. Measure Engram CPU lookup + PDMA H2D
    drain_c1_engram_prelaunch();
    double engram_us = 0.0, pdma_us = 0.0;
    {
        const int32_t tid = 11111;
        engram_->push_tokens(comp_hist_[0], pos, &tid, 1);
        const double t0 = now_ms();
        for (int i = 0; i < 20; ++i) {
            engram_->lookup_tokens_bf16(0, comp_hist_[0], pos, 1, h_engram_l1_->as<uint16_t>());
            engram_->lookup_tokens_bf16(1, comp_hist_[0], pos, 1, h_engram_l14_->as<uint16_t>());
        }
        engram_us = (now_ms() - t0) * 1000.0 / 20.0;

        DirectRuntime::PdmaH2D h2ds[4] = {
            {&tid, sc_.tok_ids, 4u},
            {&pos_val, sc_.pos_buf, 4u},
            {h_engram_l1_->data(), sc_.engram_emb_l1, uint32_t(6144 * 2)},
            {h_engram_l14_->data(), sc_.engram_emb_l14, uint32_t(6144 * 2)},
        };
        const double t1 = now_ms();
        for (int i = 0; i < 20; ++i) rt_.pdma_h2d_scatter_sync(h2ds);
        pdma_us = (now_ms() - t1) * 1000.0 / 20.0;
    }

    // 2. Measure every single kernel in Layer 2 (ratio=2, kv_src + idx_src) & Layer 1 (Engram)
    auto bench_tpc = [&](uint64_t isa, std::span<const DirectTpcTensor> ts, std::span<const uint32_t> srfs,
                         uint32_t rows) -> double {
        DirectPlan pl(rt_);
        pl.add_tpc_grid(isa, ts, srfs, {rows, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        return bench_plan(pl, 25);
    };

    const std::string lp = "l2";
    const uint32_t max_cmp = uint32_t(kv_.max_cmp_r2);
    const uint32_t s_eps[1] = {f32_bits(kNormEps)};
    const uint32_t s_one[1] = {f32_bits(1.0f)};
    const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u};
    const uint32_t s_rp[3] = {0u, 1u, 0u};
    const uint32_t s_qd[4] = {1u, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
    const uint32_t s_att[5] = {0u, 1u, uint32_t(kWinSize), uint32_t(kIdxTopK), f32_bits(kAttnScale)};
    const uint32_t s_att_v2[6] = {0u, 1u, uint32_t(kWinSize), uint32_t(kIdxTopK), f32_bits(kAttnScale), kSlotFoldLegacy};
    const uint32_t s_hp[1] = {0u};
    const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), 0u, uint32_t(ep_local_experts())};
    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    const int e_loc = ep_local_experts();

    DirectTpcTensor t_eg[4] = {t3(sc_.h, DType::BF16, kDim, 4, 1), t2(sc_.engram_kv, DType::BF16, 25600, 1), t2(shared_w_->addr("l1.engram.qk_w"), DType::F32, kDim, 4), t3(sc_.h, DType::BF16, kDim, 4, 1)};
    DirectTpcTensor t_mp[3] = {t2(sc_.h, DType::BF16, 4 * kDim, 1), t2(shared_w_->addr(lp + ".hc_attn.fn"), DType::F32, 4 * kDim, 24), t2(sc_.hc_mixes, DType::F32, 24, 1)};
    DirectTpcTensor t_sk[10] = {t3(sc_.h, DType::BF16, kDim, 4, 1), t2(sc_.pre_mix_a, DType::F32, 4, 1), t2(sc_.hc_mixes, DType::F32, 24, 1), t1(shared_w_->addr(lp + ".hc_attn.scale"), DType::F32, 3), t1(shared_w_->addr(lp + ".hc_attn.base"), DType::F32, 24), t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim), t2(sc_.x_norm, DType::BF16, kDim, 1), t2(sc_.pre_mix_b, DType::F32, 4, 1), t2(sc_.hc_post, DType::F32, 4, 1), t2(sc_.hc_comb, DType::F32, 16, 1)};
    DirectTpcTensor t_qn[3] = {t2(sc_.qr, DType::BF16, kQLora, 1), t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora), t2(sc_.qr, DType::BF16, kQLora, 1)};
    DirectTpcTensor t_qrp[4] = {t3(sc_.q, DType::BF16, kHeadDim, kNumHeads, 1), rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u), rope_tensor(rope_.sin_cmp->address(), rope_), t1(sc_.pos_buf, DType::I32, 1)};
    DirectTpcTensor t_kvn[3] = {t2(sc_.kv_cur, DType::BF16, kHeadDim, 1), t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim), t2(sc_.kv_cur, DType::BF16, kHeadDim, 1)};
    DirectTpcTensor t_kvc[3] = {t2(sc_.kv_cur, DType::BF16, kHeadDim, 1), t2(kv_.win_kv_addr[2], DType::BF16, kHeadDim, kWinCap), t1(sc_.pos_buf, DType::I32, 1)};
    DirectTpcTensor t_kvc_f8[5] = {t2(sc_.kv_cur, DType::BF16, kHeadDim, 1), t2(kv_.win_kv_addr[2], DType::U8, kHeadDim, kWinCap), t2(kv_.win_kv_sc_addr[2], DType::U8, 16u, kWinCap), t1(sc_.pos_buf, DType::I32, 1), t_idx_pt_legacy(sc_.pos_buf)};
    DirectTpcTensor t_cw[3] = {t2(sc_.x_norm, DType::BF16, kDim, 1), t2(shared_w_->addr(lp + ".comp.wkv"), DType::BF16, kDim, kHeadDim), t2(sc_.ckv_f32, DType::F32, kHeadDim, 1)};
    DirectTpcTensor t_att[9] = {t3(sc_.q, DType::BF16, kHeadDim, kNumHeads, 1), t2(kv_.win_kv_addr[2], DType::BF16, kHeadDim, kWinCap), t2(kv_.cmp_kv_addr[0], DType::BF16, kHeadDim, max_cmp), t1(shared_w_->addr(lp + ".attn.sink"), DType::F32, kNumHeads), t2(sc_.c_idxs, DType::I32, kIdxTopK, 1), rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u), rope_tensor(rope_.sin_cmp->address(), rope_), t1(sc_.pos_buf, DType::I32, 1), t3(sc_.o, DType::BF16, kHeadDim, kNumHeads, 1)};
    DirectTpcTensor t_att_f4[10] = {t3(sc_.q, DType::BF16, kHeadDim, kNumHeads, 1), t2(kv_.win_kv_addr[2], DType::BF16, kHeadDim, kWinCap), t2(kv_.cmp_kv_addr[0], DType::U8, 256u, max_cmp), t2(kv_.cmp_kv_sc_addr[0], DType::U8, 32u, max_cmp), t1(shared_w_->addr(lp + ".attn.sink"), DType::F32, kNumHeads), t2(sc_.c_idxs, DType::I32, kIdxTopK, 1), rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u), rope_tensor(rope_.sin_cmp->address(), rope_), t1(sc_.pos_buf, DType::I32, 1), t3(sc_.o, DType::BF16, kHeadDim, kNumHeads, 1)};
    DirectTpcTensor t_att_swa[11] = {t3(sc_.q, DType::BF16, kHeadDim, kNumHeads, 1), t2(kv_.win_kv_addr[2], DType::U8, kHeadDim, kWinCap), t2(kv_.win_kv_sc_addr[2], DType::U8, 16u, kWinCap), t2(kv_.cmp_kv_addr[0], DType::U8, 256u, max_cmp), t2(kv_.cmp_kv_sc_addr[0], DType::U8, 32u, max_cmp), t1(shared_w_->addr(lp + ".attn.sink"), DType::F32, kNumHeads), t2(sc_.c_idxs, DType::I32, kIdxTopK, 1), rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u), rope_tensor(rope_.sin_cmp->address(), rope_), t1(sc_.pos_buf, DType::I32, 1), t3(sc_.o, DType::BF16, kHeadDim, kNumHeads, 1)};
    DirectTpcTensor t_hp[6] = {t2(sc_.attn_out, DType::BF16, kDim, 1), t2(sc_.attn_out, DType::BF16, kDim, 1), t3(sc_.h, DType::BF16, kDim, 4, 1), t2(sc_.hc_post, DType::F32, 4, 1), t2(sc_.hc_comb, DType::F32, 16, 1), t3(sc_.h, DType::BF16, kDim, 4, 1)};
    DirectTpcTensor t_gt[3] = {t2(sc_.x_norm, DType::BF16, kDim, 1), t2(shared_w_->addr(lp + ".gate.w"), DType::BF16, kDim, kNumExperts), t2(sc_.gate_logits, DType::F32, kNumExperts, 1)};
    DirectTpcTensor t_rg[5] = {t2(sc_.gate_logits, DType::F32, kNumExperts, 1), t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts), t2(sc_.idx_local, DType::I32, kTopK, 1), t2(sc_.top_w, DType::F32, kTopK, 1), t2(sc_.idx_glob, DType::I32, kTopK, 1)};
    // Force 1 active local expert vs 2 active local experts for moe_up / moe_dn measurement
    int32_t loc1[6] = {0, -1, -1, -1, -1, -1};
    int32_t loc2[6] = {0, 1, -1, -1, -1, -1};

    std::printf("\n=== C1 Per-Kernel Microsecond Profile (pos=%d, rank 0, 25-iter avg) ===\n", pos);
    std::printf("  Host Engram lookup (L1+L14 warm): %6.1f us | PDMA H2D scatter: %6.1f us\n", engram_us, pdma_us);
    std::printf("  dec_embed:      %6.1f us | dec_head (norm+MME+argmax): %6.1f us\n",
                bench_prepared(*dec_embed_, 25), bench_prepared(*dec_head_, 25));
    if (!dedup_shared_hbm_ || use_mxfp8_engwkv_) {
        DirectTpcTensor t_ew[4] = {t3(sc_.engram_emb_l1, DType::BF16, 6144, 1, 1), t3(shared_w_->addr("l1.engram.wkv.w"), DType::U8, 25600, 6144, 1), t3(shared_w_->addr("l1.engram.wkv.s"), DType::U8, 25600, 192, 1), t3(sc_.engram_kv, DType::BF16, 25600, 1, 1)};
        std::printf("  engram.wkv:     %6.1f us (157 MB) | engram_gate:   %6.1f us\n",
                    bench_tpc(k_.mxfp8_gemv, t_ew, {}, 100), bench_tpc(k_.engram_gate, t_eg, s_eps, 4));
    } else {
        std::printf("  engram_gate:    %6.1f us (engram.wkv dedup=BF16 MME)\n", bench_tpc(k_.engram_gate, t_eg, s_eps, 4));
    }
    std::printf("  hc_mix_proj:    %6.1f us (2.0 MB) | hc_sinkhorn:   %6.1f us (1 TPC!)\n",
                bench_tpc(k_.hc_mix_proj, t_mp, s_eps, 24), bench_tpc(k_.hc_sinkhorn_pre_norm, t_sk, s_sk, 1));
    const double t_kvc_bench = kv_.compact_win ? bench_tpc(k_.kv_commit_f4, t_kvc_f8, s_qd, 1)
                                               : bench_tpc(k_.kv_commit, t_kvc, s_qd, 1);
    const double t_csa_bench = kv_.compact_win
                                   ? bench_tpc(k_.csa2_attn_swa, t_att_swa, s_att_v2, 64)
                                   : (kv_.compact_cmp ? bench_tpc(k_.csa2_attn_f4, t_att_f4, s_att_v2, 64)
                                                      : bench_tpc(k_.csa2_attn, t_att, s_att, 64));
    if (!dedup_shared_hbm_) {
        DirectTpcTensor t_qask[4] = {t2(sc_.x_norm, DType::BF16, kDim, 1), t2(shared_w_->addr(lp + ".attn.wq_a.w"), DType::U8, kQLora, kDim), t2(shared_w_->addr(lp + ".attn.wq_a.s"), DType::U8, kQLora, kDim / 32), t3(sc_.qr_part, DType::F32, kQLora, 4, 1)};
        DirectTpcTensor t_qb[4] = {t3(sc_.qr, DType::BF16, kQLora, 1, 1), t3(shared_w_->addr(lp + ".attn.wq_b.w"), DType::U8, 32768, kQLora, 1), t3(shared_w_->addr(lp + ".attn.wq_b.s"), DType::U8, 32768, kQLora / 32, 1), t3(sc_.q, DType::BF16, 32768, 1, 1)};
        DirectTpcTensor t_kvsk[4] = {t2(sc_.x_norm, DType::BF16, kDim, 1), t2(shared_w_->addr(lp + ".attn.wkv.w"), DType::U8, kHeadDim, kDim), t2(shared_w_->addr(lp + ".attn.wkv.s"), DType::U8, kHeadDim, kDim / 32), t3(sc_.kv_part, DType::F32, kHeadDim, 8, 1)};
        DirectTpcTensor t_iqb[4] = {t3(sc_.qr, DType::BF16, kQLora, 1, 1), t3(shared_w_->addr(lp + ".idx.wq_b.w"), DType::U8, 4096, kQLora, 1), t3(shared_w_->addr(lp + ".idx.wq_b.s"), DType::U8, 4096, kQLora / 32, 1), t3(sc_.iq, DType::BF16, 4096, 1, 1)};
        DirectTpcTensor t_woa[4] = {t3(sc_.o, DType::BF16, 4096, kOGroups, 1), t3(shared_w_->addr(lp + ".attn.wo_a.w"), DType::U8, kOLora, 4096, kOGroups), t3(shared_w_->addr(lp + ".attn.wo_a.s"), DType::U8, kOLora, 4096 / 32, kOGroups), t3(sc_.o_proj, DType::BF16, kOLora, kOGroups, 1)};
        DirectTpcTensor t_wob[4] = {t3(sc_.o_proj, DType::BF16, 8192, 1, 1), t3(shared_w_->addr(lp + ".attn.wo_b.w"), DType::U8, kDim, 8192, 1), t3(shared_w_->addr(lp + ".attn.wo_b.s"), DType::U8, kDim, 8192 / 32, 1), t3(sc_.attn_out, DType::BF16, kDim, 1, 1)};
        const uint32_t s_sk4[1] = {4u}, s_sk8[1] = {8u};
        std::printf("  wq_a (SK4/20T): %6.1f us (6.6 MB) | q_norm:        %6.1f us\n",
                    bench_tpc(k_.mxfp8_gemv_sk, t_qask, s_sk4, 20), bench_tpc(k_.rmsnorm, t_qn, s_eps, 1));
        std::printf("  wq_b (128 r):   %6.1f us (42 MB)  | q_rope:        %6.1f us\n",
                    bench_tpc(k_.mxfp8_gemv, t_qb, {}, 128), bench_tpc(k_.rope_64, t_qrp, s_rp, 64));
        std::printf("  wkv (SK8/16T):  %6.1f us (2.6 MB) | kv_norm:       %6.1f us | kv_commit: %6.1f us\n",
                    bench_tpc(k_.mxfp8_gemv_sk, t_kvsk, s_sk8, 16), bench_tpc(k_.rmsnorm, t_kvn, s_eps, 1),
                    t_kvc_bench);
        std::printf("  comp.wkv:       %6.1f us (5.2 MB) | idx.wq_b:      %6.1f us (5.2 MB)\n",
                    bench_tpc(k_.bf16_gemv_f32, t_cw, s_one, kHeadDim), bench_tpc(k_.mxfp8_gemv, t_iqb, {}, 16));
        std::printf("  csa2_attn:      %6.1f us          | wo_a (32 r):   %6.1f us (34 MB)\n",
                    t_csa_bench, bench_tpc(k_.mxfp8_gemv, t_woa, {}, 32));
        std::printf("  wo_b (20 r):    %6.1f us (42 MB)  | hc_post:       %6.1f us\n",
                    bench_tpc(k_.mxfp8_gemv, t_wob, {}, 20), bench_tpc(k_.hc_post, t_hp, s_hp, 40));
    } else {
        std::printf("  q_norm:         %6.1f us | q_rope:  %6.1f us | kv_norm: %6.1f us | kv_commit: %6.1f us\n",
                    bench_tpc(k_.rmsnorm, t_qn, s_eps, 1), bench_tpc(k_.rope_64, t_qrp, s_rp, 64),
                    bench_tpc(k_.rmsnorm, t_kvn, s_eps, 1), t_kvc_bench);
        std::printf("  comp.wkv:       %6.1f us | csa2_attn: %6.1f us | hc_post: %6.1f us (dense=BF16 MME)\n",
                    bench_tpc(k_.bf16_gemv_f32, t_cw, s_one, kHeadDim), t_csa_bench,
                    bench_tpc(k_.hc_post, t_hp, s_hp, 40));
    }
    std::printf("  gate.w (384 r): %6.1f us (3.9 MB) | route_gate:    %6.1f us\n",
                bench_tpc(k_.bf16_gemv_f32, t_gt, s_one, kNumExperts), bench_tpc(k_.route_gate, t_rg, s_rg, 1));
    if (hbm_fp8_layers_ > 0) {
        rt_.pdma_h2d_sync(loc1, sc_.idx_local, sizeof(loc1));
        double up1 = 0, dn1 = 0, up2 = 0, dn2 = 0;
        const uint32_t s_f0[1] = {0u};
        if (use_moe_fp8_143_) {
            DirectTpcTensor t_up[6] = {t2(sc_.x_norm, DType::BF16, kDim, 1), t2(sc_.idx_local, DType::I32, kTopK, 1), t2(sc_.top_w, DType::F32, kTopK, 1), t3(fp8_w13_addr_[0], DType::U8, 2 * kInterDim, kDim, e_loc), t2(w13_c_scale_addr_[0], DType::BF16, 2 * kInterDim, e_loc), t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, 1)};
            DirectTpcTensor t_dn[5] = {t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, 1), t2(sc_.idx_local, DType::I32, kTopK, 1), t3(fp8_w2_addr_[0], DType::U8, kDim, kInterDim, e_loc), t2(w2_c_scale_addr_[0], DType::BF16, kDim, e_loc), t2(sc_.y_moe_part, DType::BF16, kDim, 1)};
            up1 = bench_tpc(k_.f8_moe_up, t_up, s_lim, 120); dn1 = bench_tpc(k_.f8_moe_dn, t_dn, s_f0, 20);
            rt_.pdma_h2d_sync(loc2, sc_.idx_local, sizeof(loc2));
            up2 = bench_tpc(k_.f8_moe_up, t_up, s_lim, 120); dn2 = bench_tpc(k_.f8_moe_dn, t_dn, s_f0, 20);
        } else {
            DirectTpcTensor t_up[5] = {t2(sc_.x_norm, DType::BF16, kDim, 1), t2(sc_.idx_local, DType::I32, kTopK, 1), t2(sc_.top_w, DType::F32, kTopK, 1), t3(fp8_w13_addr_[0], DType::U8, 2 * kInterDim, kDim, e_loc), t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, 1)};
            DirectTpcTensor t_dn[4] = {t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, 1), t2(sc_.idx_local, DType::I32, kTopK, 1), t3(fp8_w2_addr_[0], DType::U8, kDim, kInterDim, e_loc), t2(sc_.y_moe_part, DType::BF16, kDim, 1)};
            up1 = bench_tpc(k_.h8_moe_up, t_up, s_lim, 120); dn1 = bench_tpc(k_.h8_moe_dn, t_dn, s_f0, 20);
            rt_.pdma_h2d_sync(loc2, sc_.idx_local, sizeof(loc2));
            up2 = bench_tpc(k_.h8_moe_up, t_up, s_lim, 120); dn2 = bench_tpc(k_.h8_moe_dn, t_dn, s_f0, 20);
        }
        std::printf("  moe_up (1 exp): %6.1f us | moe_dn (1 exp): %6.1f us (2 exp: up=%.1f dn=%.1f) [%s L0]\n",
                    up1, dn1, up2, dn2, use_moe_fp8_143_ ? "FP8_143_PC" : "FP8_152");
    }
    if (hbm_fp8_layers_ < 40) {
        const uint32_t s_f0[1] = {0u};
        const int l_m = std::max(2, hbm_fp8_layers_);
        const std::string lp_m = "l" + std::to_string(l_m);
        const uint64_t w13w = mxfp4_w13_w_addr_[l_m] ? mxfp4_w13_w_addr_[l_m] : expert_w_->addr(lp_m + ".moe.w13.w");
        const uint64_t w13s = mxfp4_w13_s_addr_[l_m] ? mxfp4_w13_s_addr_[l_m] : expert_w_->addr(lp_m + ".moe.w13.s");
        const uint64_t w2w  = mxfp4_w2_w_addr_[l_m]  ? mxfp4_w2_w_addr_[l_m]  : expert_w_->addr(lp_m + ".moe.w2.w");
        const uint64_t w2s  = mxfp4_w2_s_addr_[l_m]  ? mxfp4_w2_s_addr_[l_m]  : expert_w_->addr(lp_m + ".moe.w2.s");
        DirectTpcTensor t_up[6] = {t2(sc_.x_norm, DType::BF16, kDim, 1), t2(sc_.idx_local, DType::I32, kTopK, 1), t2(sc_.top_w, DType::F32, kTopK, 1), t3(w13w, DType::U8, 2 * kInterDim, kDim / 2, e_loc), t3(w13s, DType::U8, 2 * kInterDim, kDim / 32, e_loc), t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, 1)};
        DirectTpcTensor t_dn[5] = {t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, 1), t2(sc_.idx_local, DType::I32, kTopK, 1), t3(w2w, DType::U8, kDim, kInterDim / 2, e_loc), t3(w2s, DType::U8, kDim, kInterDim / 32, e_loc), t2(sc_.y_moe_part, DType::BF16, kDim, 1)};
        rt_.pdma_h2d_sync(loc1, sc_.idx_local, sizeof(loc1));
        const double up1 = bench_tpc(k_.mxfp4_moe_up, t_up, s_lim, 120), dn1 = bench_tpc(k_.mxfp4_moe_dn, t_dn, s_f0, 20);
        rt_.pdma_h2d_sync(loc2, sc_.idx_local, sizeof(loc2));
        const double up2 = bench_tpc(k_.mxfp4_moe_up, t_up, s_lim, 120), dn2 = bench_tpc(k_.mxfp4_moe_dn, t_dn, s_f0, 20);
        std::printf("  moe_up (1 exp): %6.1f us | moe_dn (1 exp): %6.1f us (2 exp: up=%.1f dn=%.1f) [MXFP4 L%d]\n", up1, dn1, up2, dn2, l_m);
    }
    if (use_tp4_dense_) {
        std::printf("  tp4 post_attn:  %6.1f us (MoE + sh13/2 TP4)\n", bench_prepared(*dec_layers_[2].post_attn, 25));
    } else if (!dedup_shared_hbm_) {
        DirectTpcTensor t_sw13[4] = {t2(sc_.x_norm, DType::BF16, kDim, 1), t2(shared_w_->addr(lp + ".shared.w13.w"), DType::U8, 2 * kInterDim, kDim), t2(shared_w_->addr(lp + ".shared.w13.s"), DType::U8, 2 * kInterDim, kDim / 32), t2(sc_.sh_act, DType::BF16, kInterDim, 1)};
        DirectTpcTensor t_sw2[4] = {t3(sc_.sh_act, DType::BF16, kInterDim, 1, 1), t3(shared_w_->addr(lp + ".shared.w2.w"), DType::U8, kDim, kInterDim, 1), t3(shared_w_->addr(lp + ".shared.w2.s"), DType::U8, kDim, kInterDim / 32, 1), t3(sc_.s_out, DType::BF16, kDim, 1, 1)};
        std::printf("  shared.w13:     %6.1f us (24 MB)  | shared.w2:     %6.1f us (12 MB) | shared plan: %6.1f us\n",
                    bench_tpc(k_.mxfp8_swiglu, t_sw13, s_lim, 18), bench_tpc(k_.mxfp8_gemv, t_sw2, {}, 20),
                    bench_prepared(*dec_layers_[2].shared, 25));
    } else {
        std::printf("  shared plan:    %6.1f us (shared=BF16)\n", bench_prepared(*dec_layers_[2].shared, 25));
    }
    std::printf("  full plan_pre_moe: L0=%6.1f us | L1(eng)=%6.1f us | L2(r2)=%6.1f us | L3=%6.1f us | L20(r1)=%6.1f us | post=%6.1f us\n",
                bench_prepared(*dec_layers_[0].pre_moe[0], 20),
                bench_prepared(*dec_layers_[1].pre_moe[0], 20),
                bench_prepared(*dec_layers_[2].pre_moe[1], 20),
                bench_prepared(*dec_layers_[3].pre_moe[0], 20),
                bench_prepared(*dec_layers_[20].pre_moe[0], 20),
                bench_prepared(*dec_post_moe_for(2), 20));
    // Measure 40-layer chained local compute ONLY (zero HCL!) to isolate HCL + straggler overhead!
    std::vector<DirectPlan*> all_plans;
    all_plans.reserve(162);
    all_plans.push_back(dec_embed_.get());
    for (int l = 0; l < 40; ++l) {
        all_plans.push_back(dec_layers_[l].pre_moe[0].get());
        if (dec_layers_[l].post_attn) all_plans.push_back(dec_layers_[l].post_attn.get());
        if (dec_layers_[l].shared) all_plans.push_back(dec_layers_[l].shared.get());
        all_plans.push_back(dec_post_moe_for(l));
    }
    all_plans.push_back(dec_head_.get());
    rt_.run_chain(all_plans);
    double sum_ms = 0.0;
    for (int i = 0; i < 10; ++i) sum_ms += rt_.run_chain(all_plans) * 1e-3;
    std::printf("  40-layer local run_chain ONLY (zero HCL, rank 0): %.2f ms (%.1f tok/s)\n",
                sum_ms / 10.0, 1000.0 / (sum_ms / 10.0));
}

void Dsv41Engine::profile_dp_breakdown() {
    if (cfg_.rank != 0) return;
    auto bench_prepared = [&](DirectPlan& pl, int iters = 15) -> double {
        pl.run();
        const double t0 = now_ms();
        for (int i = 0; i < iters; ++i) pl.run();
        return (now_ms() - t0) * 1000.0 / double(iters);
    };
    auto bench_tpc = [&](uint64_t isa, std::span<const DirectTpcTensor> ts, std::span<const uint32_t> srfs,
                         uint32_t rows, int iters = 15) -> double {
        DirectPlan pl(rt_);
        pl.add_tpc_grid(isa, ts, srfs, {rows, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        pl.prepare();
        return bench_prepared(pl, iters);
    };

    std::printf("\n=== DP%dxEP%d Per-Phase & Per-Kernel Microsecond Profile (rank 0) ===\n",
                cfg_.world_size, cfg_.world_size);
    const int buckets[4] = {1, 2, 4, 8};
    for (int B : buckets) {
        prepare_dp_bucket(B);
        auto& bk = dp_buckets_[dp_bucket_index(B)];
        const int TG = cfg_.world_size * B;
        const int e_loc = ep_local_experts();

        // Seed realistic positions & active local routing indices for TG tokens (~TG*6/W local picks)
        std::vector<int32_t> pos_v(size_t(B), 16);
        std::vector<int32_t> il(size_t(TG) * kTopK, -1);
        std::vector<float> tw(size_t(TG) * kTopK, 0.2f);
        int rng = 12345;
        for (int t = 0; t < TG; ++t) {
            for (int j = 0; j < kTopK; ++j) {
                rng = (rng * 1103515245 + 12345) & 0x7fffffff;
                const int ge = rng % kNumExperts;
                if (ge < e_loc) il[size_t(t) * kTopK + size_t(j)] = ge;
            }
        }
        rt_.pdma_h2d_sync(pos_v.data(), sc_.pos_buf, uint32_t(B * 4));
        rt_.pdma_h2d_sync(il.data(), sc_.idx_local, uint32_t(il.size() * 4));
        rt_.pdma_h2d_sync(tw.data(), sc_.top_w, uint32_t(tw.size() * 4));

        const double t_emb = bench_prepared(*bk.embed);
        const double t_pre_l0 = bench_prepared(*bk.layers[0].pre_attn[0]);
        const double t_pre_l1 = bench_prepared(*bk.layers[1].pre_attn[0]);
        const double t_pre_l2 = bench_prepared(*bk.layers[2].pre_attn[0]);
        const double t_pre_l3 = bench_prepared(*bk.layers[3].pre_attn[0]);
        const double t_sh = bk.layers[3].shared ? bench_prepared(*bk.layers[3].shared)
                                                : (bench_prepared(*bk.layers[3].shared_up) + bench_prepared(*bk.layers[3].shared_dn));
        const double t_moe = bk.layers[3].moe_glob ? bench_prepared(*bk.layers[3].moe_glob)
                                                   : bench_prepared(*bk.layers[3].moe_prep);
        const double t_post = bench_prepared(*bk.post_moe_for(3));
        const double t_hd = bench_prepared(*bk.head);

        // Sub-kernels inside moe_glob (L3) & pre_attn (L3)
        // Re-upload realistic diverse idx_local so sub-kernel profiling isn't skewed by all-zero x_glob!
        rt_.pdma_h2d_sync(il.data(), sc_.idx_local, uint32_t(il.size() * 4));
        const std::string lp = "l3";
        const uint32_t UB = uint32_t(B), UG = uint32_t(TG), tb4 = uint32_t((B + 3) / 4);
        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
        const uint32_t s_eloc[1] = {uint32_t(e_loc)};
        const uint32_t s_att[5] = {0u, 1u, uint32_t(kWinSize), uint32_t(kIdxTopK), f32_bits(kAttnScale)};
        const uint32_t s_att_v2[6] = {0u, 1u, uint32_t(kWinSize), uint32_t(kIdxTopK), f32_bits(kAttnScale), kSlotFoldLegacy};
        DirectTpcTensor t_mp[3] = {t2(sc_.idx_local, DType::I32, kTopK, UG), t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4), t1(sc_.moe_meta, DType::I32, 64)};
        DirectTpcTensor t_rd[3] = {t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UG), t2(sc_.idx_local, DType::I32, kTopK, UG), t2(sc_.y_moe_glob, DType::BF16, kDim, UG)};
        DirectTpcTensor t_att[9] = {t3(sc_.q, DType::BF16, kHeadDim, kNumHeads, UB), t3(kv_.win_kv_addr[3], DType::BF16, kHeadDim, kWinCap, UB), t3(kv_.cmp_kv_addr[0], DType::BF16, kHeadDim, uint32_t(kv_.max_cmp_r2), UB), t1(shared_w_->addr(lp + ".attn.sink"), DType::F32, kNumHeads), t2(sc_.c_idxs, DType::I32, kIdxTopK, UB), rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u), rope_tensor(rope_.sin_cmp->address(), rope_), t1(sc_.pos_buf, DType::I32, UB), t3(sc_.o, DType::BF16, kHeadDim, kNumHeads, UB)};

        const double d_mp = bench_tpc(k_.moe_plan, t_mp, s_eloc, 1);
        double d_up = 0, d_dn = 0;
        if (fp8_w13_addr_[3] != 0 && use_moe_fp8_143_) {
            DirectTpcTensor t_up[7] = {t2(sc_.x_glob, DType::BF16, kDim, UG), t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4), t1(sc_.moe_meta, DType::I32, 64), t2(sc_.top_w, DType::F32, kTopK, UG), t3(fp8_w13_addr_[3], DType::U8, 2 * kInterDim, kDim, e_loc), t2(w13_c_scale_addr_[3], DType::BF16, 2 * kInterDim, e_loc), t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG)};
            DirectTpcTensor t_dn[6] = {t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG), t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4), t1(sc_.moe_meta, DType::I32, 64), t3(fp8_w2_addr_[3], DType::U8, kDim, kInterDim, e_loc), t2(w2_c_scale_addr_[3], DType::BF16, kDim, e_loc), t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UG)};
            d_up = bench_tpc(k_.f8_vmoe_up, t_up, s_lim, 24);
            d_dn = bench_tpc(k_.f8_vmoe_dn, t_dn, {}, 24);
        } else if (fp8_w13_addr_[3] != 0) {
            DirectTpcTensor t_up[6] = {t2(sc_.x_glob, DType::BF16, kDim, UG), t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4), t1(sc_.moe_meta, DType::I32, 64), t2(sc_.top_w, DType::F32, kTopK, UG), t3(fp8_w13_addr_[3], DType::U8, 2 * kInterDim, kDim, e_loc), t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG)};
            DirectTpcTensor t_dn[5] = {t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG), t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4), t1(sc_.moe_meta, DType::I32, 64), t3(fp8_w2_addr_[3], DType::U8, kDim, kInterDim, e_loc), t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UG)};
            d_up = bench_tpc(k_.h8_vmoe_up, t_up, s_lim, 24);
            d_dn = bench_tpc(k_.h8_vmoe_dn, t_dn, {}, 24);
        } else {
            const int l_m = (hbm_fp8_layers_ < 40) ? std::max(3, hbm_fp8_layers_) : 3;
            const std::string lp_m = "l" + std::to_string(l_m);
            const uint64_t w13w = mxfp4_w13_w_addr_[l_m] ? mxfp4_w13_w_addr_[l_m] : expert_w_->addr(lp_m + ".moe.w13.w");
            const uint64_t w13s = mxfp4_w13_s_addr_[l_m] ? mxfp4_w13_s_addr_[l_m] : expert_w_->addr(lp_m + ".moe.w13.s");
            const uint64_t w2w  = mxfp4_w2_w_addr_[l_m]  ? mxfp4_w2_w_addr_[l_m]  : expert_w_->addr(lp_m + ".moe.w2.w");
            const uint64_t w2s  = mxfp4_w2_s_addr_[l_m]  ? mxfp4_w2_s_addr_[l_m]  : expert_w_->addr(lp_m + ".moe.w2.s");
            DirectTpcTensor t_up[7] = {t2(sc_.x_glob, DType::BF16, kDim, UG), t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4), t1(sc_.moe_meta, DType::I32, 64), t2(sc_.top_w, DType::F32, kTopK, UG), t3(w13w, DType::U8, 2 * kInterDim, kDim / 2, e_loc), t3(w13s, DType::U8, 2 * kInterDim, kDim / 32, e_loc), t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG)};
            DirectTpcTensor t_dn[6] = {t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG), t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4), t1(sc_.moe_meta, DType::I32, 64), t3(w2w, DType::U8, kDim, kInterDim / 2, e_loc), t3(w2s, DType::U8, kDim, kInterDim / 32, e_loc), t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UG)};
            d_up = bench_tpc(k_.mxfp4_vmoe_up, t_up, s_lim, 24);
            d_dn = bench_tpc(k_.mxfp4_vmoe_dn, t_dn, {}, 24);
        }
        const uint32_t s_rd_b[1] = {0u};
        const double d_rd = bench_tpc(k_.moe_reduce, t_rd, s_rd_b, 20u * UG);
        double d_qb = 0.0, d_wob = 0.0;
        if (!dedup_shared_hbm_) {
            DirectTpcTensor t_qb[4] = {t3(sc_.qr, DType::BF16, kQLora, 1, UB), t3(shared_w_->addr(lp + ".attn.wq_b.w"), DType::U8, 32768, kQLora, 1), t3(shared_w_->addr(lp + ".attn.wq_b.s"), DType::U8, 32768, kQLora / 32, 1), t3(sc_.q, DType::BF16, 32768, 1, UB)};
            DirectTpcTensor t_wob[4] = {t3(sc_.o_proj, DType::BF16, 8192, 1, UB), t3(shared_w_->addr(lp + ".attn.wo_b.w"), DType::U8, kDim, 8192, 1), t3(shared_w_->addr(lp + ".attn.wo_b.s"), DType::U8, kDim, 8192 / 32, 1), t3(sc_.attn_out, DType::BF16, kDim, 1, UB)};
            d_qb = bench_tpc((B >= 2) ? k_.mxfp8_gemm_b : k_.mxfp8_gemv, t_qb, {}, (B >= 2) ? (128u * tb4) : 128u);
            d_wob = bench_tpc((B >= 2) ? k_.mxfp8_gemm_b : k_.mxfp8_gemv, t_wob, {}, (B >= 2) ? (20u * tb4) : 20u);
        }
        const double d_att = kv_.compact_win
            ? [&]() {
                DirectTpcTensor t_att_swa[11] = {t3(sc_.q, DType::BF16, kHeadDim, kNumHeads, UB), t3(kv_.win_kv_addr[3], DType::U8, kHeadDim, kWinCap, UB), t3(kv_.win_kv_sc_addr[3], DType::U8, 16u, kWinCap, UB), t3(kv_.cmp_kv_addr[0], DType::U8, 256u, uint32_t(kv_.max_cmp_r2), UB), t3(kv_.cmp_kv_sc_addr[0], DType::U8, 32u, uint32_t(kv_.max_cmp_r2), UB), t1(shared_w_->addr(lp + ".attn.sink"), DType::F32, kNumHeads), t2(sc_.c_idxs, DType::I32, kIdxTopK, UB), rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u), rope_tensor(rope_.sin_cmp->address(), rope_), t1(sc_.pos_buf, DType::I32, UB), t3(sc_.o, DType::BF16, kHeadDim, kNumHeads, UB)};
                return bench_tpc(k_.csa2_attn_swa, t_att_swa, s_att_v2, uint32_t(kNumHeads) * UB);
            }()
            : (kv_.compact_cmp
            ? [&]() {
                DirectTpcTensor t_att_f4[10] = {t3(sc_.q, DType::BF16, kHeadDim, kNumHeads, UB), t3(kv_.win_kv_addr[3], DType::BF16, kHeadDim, kWinCap, UB), t3(kv_.cmp_kv_addr[0], DType::U8, 256u, uint32_t(kv_.max_cmp_r2), UB), t3(kv_.cmp_kv_sc_addr[0], DType::U8, 32u, uint32_t(kv_.max_cmp_r2), UB), t1(shared_w_->addr(lp + ".attn.sink"), DType::F32, kNumHeads), t2(sc_.c_idxs, DType::I32, kIdxTopK, UB), rope_tensor(rope_.cos_cmp->address(), rope_, 0x3f800000u), rope_tensor(rope_.sin_cmp->address(), rope_), t1(sc_.pos_buf, DType::I32, UB), t3(sc_.o, DType::BF16, kHeadDim, kNumHeads, UB)};
                return bench_tpc(k_.csa2_attn_f4, t_att_f4, s_att_v2, uint32_t(kNumHeads) * UB);
            }()
            : bench_tpc(k_.csa2_attn, t_att, s_att, uint32_t(kNumHeads) * UB));

        // 40-layer local run_chain (zero HCL!)
        std::vector<DirectPlan*> chain;
        chain.reserve(162);
        chain.push_back(bk.embed.get());
        for (int l = 0; l < 40; ++l) {
            chain.push_back(bk.layers[l].pre_attn[0].get());
            chain.push_back(bk.layers[l].shared.get());
            chain.push_back(bk.layers[l].moe_glob.get());
            chain.push_back(bk.post_moe_for(l));
        }
        chain.push_back(bk.head.get());
        rt_.run_chain(chain);
        double loc_ms = 0.0;
        for (int i = 0; i < 6; ++i) loc_ms += rt_.run_chain(chain) * 1e-3;
        loc_ms /= 6.0;

        std::printf("  [C%d B=%d TG=%d] 40L local_chain=%.2f ms | emb=%.0f head=%.0f | L0=%.0f L1=%.0f L2=%.0f L3=%.0f | sh=%.0f moe=%.0f post=%.0f us\n",
                    TG, B, TG, loc_ms, t_emb, t_hd, t_pre_l0, t_pre_l1, t_pre_l2, t_pre_l3, t_sh, t_moe, t_post);
        std::printf("     sub(L3): wq_b_tpc=%.1f csa2=%.1f wo_b_tpc=%.1f | plan=%.1f vup=%.1f vdn=%.1f red=%.1f us\n",
                    d_qb, d_att, d_wob, d_mp, d_up, d_dn, d_rd);
    }
}


}  // namespace g2m
