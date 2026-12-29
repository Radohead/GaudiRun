#include "dsv41_internal.hpp"

namespace g2m {
using namespace dsv41_detail;

void Dsv41Engine::emit_layer_pre_moe(DirectPlan& pl, int l, int T, bool is_prefill,
                                     bool emit_r2_latent, int prefill_cmp_new_r2,
                                     bool include_moe, int kv_slot, bool use_mme_attn_lc,
                                     int idx_split, bool short_ctx_mme, int replay_min_pos,
                                     bool stop_after_attn) {
    if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
    const bool stop_pre_attn = use_tp4_dense_ || stop_after_attn;
    const std::string lp = "l" + std::to_string(l);
    const int ratio = Dsv41KvCache::compress_ratio(l);
    const int kv_src = Dsv41KvCache::kv_src_slot(l);       // 0:L2, 1:L8, 2:L14, 3:L20, -1:none
    const int kv_owner = Dsv41KvCache::kv_owner_slot(l);   // 0..3 or -1
    const bool is_idx_src = Dsv41KvCache::is_index_source(l);
    const bool comp_on_mme = (!is_prefill && T == 1 && ratio > 0 && kv_src >= 0 && use_hbm_bf16_dense_);
    const uint32_t qm_win = cfg_.kv_quant_sim ? 1u : 0u;
    const uint32_t qm_cmp = cfg_.kv_quant_sim ? 2u : 0u;
    const uint32_t qm_idx = cfg_.kv_quant_sim ? 3u : 0u;
    const uint64_t cos_addr = (ratio > 0) ? rope_.cos_cmp->address() : rope_.cos_win->address();
    const uint64_t sin_addr = (ratio > 0) ? rope_.sin_cmp->address() : rope_.sin_win->address();
    const uint32_t tb4 = uint32_t((T + 3) / 4);
    const bool use_bm = (T >= 2);
    const uint64_t gemm_k = use_bm ? k_.mxfp8_gemm_b : k_.mxfp8_gemv;
    const uint32_t gemm_m = use_bm ? tb4 : uint32_t(T);
    const uint32_t H_loc = uint32_t(tp4_heads());
    const uint32_t G_loc = uint32_t(tp4_woa_grps());
    const uint32_t Wqb_N = uint32_t(use_tp4_dense_ ? 8192 : 32768);
    const uint32_t Wob_K = uint32_t(use_tp4_dense_ ? 2048 : 8192);
    const DenseF8Mmes& g_wqb = use_tp4_dense_ ? f8_wqb_tp4_ : f8_wqb_;
    const DenseF8Mmes& g_wob = use_tp4_dense_ ? f8_wob_tp4_ : f8_wob_;
    const MmeTemplate& tmpl_wqb_t4 = use_tp4_dense_ ? mme_wqb_tp4_t4_ : mme_wqb_t4_;
    const MmeTemplate& tmpl_wob_t4 = use_tp4_dense_ ? mme_wob_tp4_t4_ : mme_wob_t4_;
    const MmeTemplate& tmpl_att_qk_256 = use_tp4_dense_ ? mme_att_qk_16_256_ : mme_att_qk_64_256_;
    const MmeTemplate& tmpl_att_pv_256 = use_tp4_dense_ ? mme_att_pv_16_256_ : mme_att_pv_64_256_;
    const MmeTemplate& tmpl_att_qk_640 = use_tp4_dense_ ? mme_att_qk_16_640_ : mme_att_qk_64_640_;
    const MmeTemplate& tmpl_att_pv_640 = use_tp4_dense_ ? mme_att_pv_16_640_ : mme_att_pv_64_640_;

    SobTracker sob;

    if (idx_split != 2 && idx_split != 4 && idx_split != 5 && idx_split != 6 && idx_split != 7) {
    // 0. Optional DSpark target state capture at layers 37, 38, 39 (BEFORE attention input!)
    if (is_prefill && dspark_enabled_ && l >= 37 && l <= 39) {
        DirectTpcTensor t_hm[2] = {
            t3(sc_.h, DType::BF16, kDim, 4, T),
            t2(sc_.main_hidden, DType::BF16, 15360, T),
        };
        const uint32_t s_hm[1] = {uint32_t(l - 37)};
        sob.add_tpc(pl, k_.h_mean4, t_hm, s_hm, uint32_t(40 * T));
    }

    // 1. Optional Engram (layers 1 & 14)
    if (l == 1 || l == 14) {
        const int eng_i = (l == 1) ? 0 : 1;
        const uint64_t emb_addr = (l == 1) ? sc_.engram_emb_l1 : sc_.engram_emb_l14;
        const bool hilo_rem = layer_dense_hilo(l, kDenseHiloBitEng, use_hbm_fp8_dense_hilo_);
        const uint32_t hm_rem = hilo_rem ? 2u : 1u;
        if (use_fp8_engwkv_ && T == 1) {
            DirectTpcTensor t_eq[3] = {
                t2(emb_addr, DType::BF16, 6144, 1u),
                t2(sc_.act_f8, DType::U8, 6144, hm_rem),
                t2(sc_.dense_x_scale, DType::F32, 64, 1u),
            };
            sob.add_tpc(pl, hilo_rem ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_eq, {}, 1u);
            sob.add_mme(pl, pick_f8_dense_mme_h(f8_engwkv_, 1, hilo_rem), sc_.act_f8, bf16_engwkv_addr_[eng_i], sc_.engram_kv);
            DirectTpcTensor t_eg[6] = {
                t3(sc_.h, DType::BF16, kDim, 4, 1u),
                t2(sc_.engram_kv, DType::BF16, 25600, hm_rem),
                t2(shared_w_->addr(lp + ".engram.qk_w"), DType::F32, kDim, 4),
                t3(sc_.h, DType::BF16, kDim, 4, 1u),
                t1(f8_engwkv_scale_addr_[eng_i], DType::F32, 25600),
                t2(sc_.dense_x_scale, DType::F32, 64, 1u),
            };
            const uint32_t s_eg[2] = {f32_bits(kNormEps), hilo_rem ? 1u : 0u};
            sob.add_tpc(pl, k_.engram_gate_f8, t_eg, s_eg, 4u);
        } else {
            if (use_fp8_engwkv_) {
                const uint32_t tb4 = uint32_t((T + 3) / 4);
                const uint32_t s_inv[1] = {f32_bits(0.0625f)};
                DirectTpcTensor t_ew[4] = {
                    t3(emb_addr, DType::BF16, 6144, 1, T),
                    t3(bf16_engwkv_addr_[eng_i], DType::U8, 25600, 6144, 1),
                    t2(f8_engwkv_scale_addr_[eng_i], DType::F32, 25600, 1),
                    t3(sc_.engram_kv, DType::BF16, 25600, 1, T),
                };
                sob.add_tpc(pl, k_.f8_col_gemm, t_ew, s_inv, 100u * tb4);
            } else if (!use_mxfp8_engwkv_ && T == 1 && use_hbm_bf16_dense_ && mme_engwkv_t6_.signal_count > 0) {
                sob.add_mme(pl, mme_engwkv_t6_, emb_addr, bf16_engwkv_addr_[eng_i], sc_.engram_kv);
            } else if (!use_mxfp8_engwkv_ && dedup_shared_hbm_) {
                const uint32_t tb4 = uint32_t((T + 3) / 4);
                DirectTpcTensor t_ew[3] = {
                    t3(emb_addr, DType::BF16, 6144, 1, T),
                    t3(bf16_engwkv_addr_[eng_i], DType::BF16, 25600, 6144, 1),
                    t3(sc_.engram_kv, DType::BF16, 25600, 1, T),
                };
                sob.add_tpc(pl, k_.bf16_col_gemm, t_ew, {}, 200u * tb4);
            } else {
                DirectTpcTensor t_ew[4] = {
                    t3(emb_addr, DType::BF16, 6144, 1, T),
                    t3(shared_w_->addr(lp + ".engram.wkv.w"), DType::U8, 25600, 6144, 1),
                    t3(shared_w_->addr(lp + ".engram.wkv.s"), DType::U8, 25600, 192, 1),
                    t3(sc_.engram_kv, DType::BF16, 25600, 1, T),
                };
                sob.add_tpc(pl, gemm_k, t_ew, {}, 100u * gemm_m);
            }

            DirectTpcTensor t_eg[4] = {
                t3(sc_.h, DType::BF16, kDim, 4, T),
                t2(sc_.engram_kv, DType::BF16, 25600, T),
                t2(shared_w_->addr(lp + ".engram.qk_w"), DType::F32, kDim, 4),
                t3(sc_.h, DType::BF16, kDim, 4, T),
            };
            const uint32_t s_eg[1] = {f32_bits(kNormEps)};
            sob.add_tpc(pl, k_.engram_gate, t_eg, s_eg, uint32_t(4 * T));
        }
    }

    const bool p4_fused = !is_prefill && T == 1 && use_hbm_bf16_dense_ &&
                          (use_hbm_fp8_dense_ || use_tp4_dense_) && use_p4_fused_path_ &&
                          ((use_bf16_wqkv_ ? (mme_wqa_s1792_t6_.signal_count > 0 && mme_wkv_s1792_t6_.signal_count > 0)
                                           : (mme_wqa_t6_.signal_count > 0)) || use_fp8_wqa_);
    if (p4_fused) {
        const bool hilo_wqkv = layer_dense_hilo(l, kDenseHiloBitWqkv, use_hbm_fp8_dense_hilo_);
        const bool hilo_wqb  = layer_dense_hilo(l, kDenseHiloBitWqb,  use_hbm_fp8_dense_hilo_);
        const uint32_t hm_wqkv = hilo_wqkv ? 2u : 1u;
        const uint32_t hm_wqb  = hilo_wqb  ? 2u : 1u;
        const bool need_xnorm_f8 = use_fp8_wqa_ || use_fp8_wkv_;
        const uint32_t s_qn[1] = {f32_bits(kNormEps)};
        const uint32_t s_qrp[3] = {0u, 1u, 0u};

        // Step 1: Fused hc_pre + attn_norm -> x_norm [5120, 1] (+ optional fused x_ffn_f8 / dense_x_scale_b!)
        const bool has_h_pre = (l == 1 || l == 14);
        const int sob_h_pre = has_h_pre ? sob.last_sob : -1;
        const uint32_t cred_h_pre = has_h_pre ? sob.last_credits : 0u;
        if (need_xnorm_f8) {
            DirectTpcTensor t_fn[6] = {
                t3(sc_.h, DType::BF16, kDim, 4, 1),
                t2(sc_.pre_mix_a, DType::F32, 4, 1),
                t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, 1),
                t2(sc_.x_ffn_f8, DType::U8, kDim, hm_wqkv),
                t2(sc_.dense_x_scale_b, DType::F32, 64, 1),
            };
            const uint32_t s_fn[2] = {f32_bits(kNormEps), hilo_wqkv ? 1u : 0u};
            sob.add_tpc(pl, k_.final_norm_f8_hilo, t_fn, s_fn, 1u);
        } else {
            DirectTpcTensor t_fn[4] = {
                t3(sc_.h, DType::BF16, kDim, 4, 1),
                t2(sc_.pre_mix_a, DType::F32, 4, 1),
                t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, 1),
            };
            sob.add_tpc(pl, k_.final_norm, t_fn, s_qn, 1u);
        }
        const int sob_xnorm = sob.last_sob;
        const uint32_t cred_xnorm = sob.last_credits;

        // Wave 1 (MME || TPC): wqa + wkv + hc_mix_proj fan-in to single monotonic sob_w1!
        const int sob_w1 = sob.next_sob++;
        uint32_t cred_w1 = 0u;
        if (use_fp8_wqa_) {
            cred_w1 += sob.add_mme_into(pl, pick_f8_dense_mme_h(f8_wqa_, 1, hilo_wqkv), sc_.x_ffn_f8, bf16_wqa_addr_[l], sc_.qr,
                                        sob_xnorm, cred_xnorm, sob_w1);
        } else {
            cred_w1 += sob.add_mme_into(pl, use_bf16_wqkv_ ? mme_wqa_s1792_t6_ : mme_wqa_t6_,
                                        sc_.x_norm, bf16_wqa_addr_[l], sc_.qr,
                                        sob_xnorm, cred_xnorm, sob_w1);
        }
        if (use_fp8_wkv_) {
            cred_w1 += sob.add_mme_into(pl, pick_f8_dense_mme_h(f8_wkv_, 1, hilo_wqkv), sc_.x_ffn_f8, bf16_wkv_addr_[l], sc_.kv_cur,
                                        -1, 0u, sob_w1);
        } else {
            cred_w1 += sob.add_mme_into(pl, use_bf16_wqkv_ ? mme_wkv_s1792_t6_ : mme_wkv_t6_,
                                        sc_.x_norm, bf16_wkv_addr_[l], sc_.kv_cur,
                                        -1, 0u, sob_w1);
        }

        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, 1),
            t2(shared_w_->addr(lp + ".hc_attn.fn"), DType::F32, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 24, 1),
        };
        cred_w1 += sob.add_tpc_into(pl, k_.hc_mix_proj, t_mp, s_qn, 24u, sob_h_pre, cred_h_pre, sob_w1);

        // Wave 2 (TPC): fused (optional wqa rescale +) q_norm (+ optional bf16_to_f8_{hilo,dyn})
        const int sob_qn = sob.next_sob++;
        uint32_t cred_qn = 0u;
        if (!use_hbm_fp8_dense_) {
            DirectTpcTensor t_qn[3] = {
                t2(sc_.qr, DType::BF16, kQLora, 1),
                t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, 1),
            };
            cred_qn = sob.add_tpc_into(pl, k_.rmsnorm, t_qn, s_qn, 1u, sob_w1, cred_w1, sob_qn);
        } else if (use_fp8_wqa_) {
            DirectTpcTensor t_qnf8[7] = {
                t2(sc_.qr, DType::BF16, kQLora, hm_wqkv),
                t1(f8_wqa_scale_addr_[l], DType::F32, kQLora),
                t2(sc_.dense_x_scale_b, DType::F32, 64, 1),
                t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, 1),
                t2(sc_.act_f8, DType::U8, kQLora, hm_wqb),
                t2(sc_.dense_x_scale, DType::F32, 64, 1),
            };
            const uint32_t s_qnf8[2] = {f32_bits(kNormEps), (hilo_wqkv ? 1u : 0u) | 2u | (hilo_wqb ? 4u : 0u)};
            cred_qn = sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_qnf8, s_qnf8, 1u, sob_w1, cred_w1, sob_qn);
        } else {
            DirectTpcTensor t_qnf8[5] = {
                t2(sc_.qr, DType::BF16, kQLora, 1),
                t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, 1),
                t2(sc_.act_f8, DType::U8, kQLora, hm_wqb),
                t2(sc_.dense_x_scale, DType::F32, 64, 1),
            };
            const uint32_t s_qnf8[2] = {f32_bits(kNormEps), hilo_wqb ? 1u : 0u};
            cred_qn = sob.add_tpc_into(pl, k_.rmsnorm_f8_hilo, t_qnf8, s_qnf8, 1u, sob_w1, cred_w1, sob_qn);
        }

        // Wave 3 (MME || TPC): wqb (BF16 or FP8) overlapped on TPC with unfenced kv_norm_rope_commit(_f8) + hc_sinkhorn_only!
        const int sob_wqb = sob.next_sob++;
        const uint32_t cred_wqb = use_hbm_fp8_dense_
            ? sob.add_mme_into(pl, hilo_wqb ? g_wqb.t2 : g_wqb.t1, sc_.act_f8,
                               bf16_wqb_addr_[l], sc_.q, sob_qn, cred_qn, sob_wqb)
            : sob.add_mme_into(pl, tmpl_wqb_t4, sc_.qr,
                               bf16_wqb_addr_[l], sc_.q, sob_qn, cred_qn, sob_wqb);

        const int sob_w4 = sob.next_sob++;
        uint32_t cred_w4 = 0u;
        if (use_fp8_wkv_) {
            if (kv_.compact_win) {
                DirectTpcTensor t_kvr[9] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, hm_wqkv),
                    t1(f8_wkv_scale_addr_[l], DType::F32, kHeadDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, 1),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t3(kv_.win_addr(l, kv_slot), DType::U8, kHeadDim, kWinCap, 1),
                    t3(kv_.win_sc_addr(l, kv_slot), DType::U8, 16u, kWinCap, 1),
                };
                const uint32_t s_kvr[4] = {f32_bits(kNormEps), uint32_t(kWinCap), hilo_wqkv ? 1u : 0u, kSlotFoldLegacy};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit_f8_swa, t_kvr, s_kvr, 1u, -1, 0u, sob_w4);
            } else {
                DirectTpcTensor t_kvr[8] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, hm_wqkv),
                    t1(f8_wkv_scale_addr_[l], DType::F32, kHeadDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, 1),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t3(kv_.win_addr(l, kv_slot), DType::BF16, kHeadDim, kWinCap, 1),
                };
                const uint32_t s_kvr[5] = {f32_bits(kNormEps), qm_win, uint32_t(kWinCap), hilo_wqkv ? 1u : 0u, kSlotFoldLegacy};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit_f8, t_kvr, s_kvr, 1u, -1, 0u, sob_w4);
            }
        } else {
            if (kv_.compact_win) {
                DirectTpcTensor t_kvr[7] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, 1),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t3(kv_.win_addr(l, kv_slot), DType::U8, kHeadDim, kWinCap, 1),
                    t3(kv_.win_sc_addr(l, kv_slot), DType::U8, 16u, kWinCap, 1),
                };
                const uint32_t s_kvr[3] = {f32_bits(kNormEps), uint32_t(kWinCap), kSlotFoldLegacy};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit_swa, t_kvr, s_kvr, 1u, -1, 0u, sob_w4);
            } else {
                DirectTpcTensor t_kvr[6] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, 1),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t3(kv_.win_addr(l, kv_slot), DType::BF16, kHeadDim, kWinCap, 1),
                };
                const uint32_t s_kvr[4] = {f32_bits(kNormEps), qm_win, uint32_t(kWinCap), kSlotFoldLegacy};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit, t_kvr, s_kvr, 1u, -1, 0u, sob_w4);
            }
        }

        DirectTpcTensor t_sko[6] = {
            t2(sc_.hc_mixes, DType::F32, 24, 1),
            t1(shared_w_->addr(lp + ".hc_attn.scale"), DType::F32, 3),
            t1(shared_w_->addr(lp + ".hc_attn.base"), DType::F32, 24),
            t2(sc_.pre_mix_b, DType::F32, 4, 1),
            t2(sc_.hc_post, DType::F32, 4, 1),
            t2(sc_.hc_comb, DType::F32, 16, 1),
        };
        const uint32_t s_sko[2] = {f32_bits(kHcEps), 20u};
        cred_w4 += sob.add_tpc_into(pl, k_.hc_sinkhorn_only, t_sko, s_sko, 1u, -1, 0u, sob_w4);

        if (comp_on_mme) {
            pl.end_mme_stage();
            if (ratio == 1) {
                cred_w4 += sob.add_mme_into(pl, mme_comp_bf16_t6_, sc_.x_norm,
                                            shared_w_->addr(lp + ".comp.wkv"), sc_.latent, -1, 0u, sob_w4);
            } else if (use_comp_pair_) {
                cred_w4 += sob.add_mme_into(pl, mme_comp_pair_t4_, sc_.x_norm,
                                            shared_w_->addr(lp + ".comp.wkv"), sc_.ckv_f32, -1, 0u, sob_w4);
            } else {
                cred_w4 += sob.add_mme_into(pl, mme_comp_t4_, sc_.x_norm,
                                            shared_w_->addr(lp + ".comp.wkv"), sc_.ckv_f32, -1, 0u, sob_w4);
                cred_w4 += sob.add_mme_into(pl, mme_comp_t4_, sc_.x_norm,
                                            shared_w_->addr(lp + ".comp.wgate"), sc_.csc_f32, -1, 0u, sob_w4);
            }
            pl.end_mme_stage();
        }
        if (use_hbm_fp8_dense_) {
            const uint32_t s_qrp_f8[4] = {s_qrp[0], s_qrp[1], s_qrp[2], hilo_wqb ? 1u : 0u};
            DirectTpcTensor t_qrp[6] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, hm_wqb),
                t2(f8_wqb_scale_addr_[l], DType::F32, kHeadDim, H_loc),
                t2(sc_.dense_x_scale, DType::F32, 64, 1),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            cred_w4 += sob.add_tpc_into(pl, k_.q_rescale_rope, t_qrp, s_qrp_f8, H_loc, sob_wqb, cred_wqb, sob_w4);
        } else {
            DirectTpcTensor t_qrp[4] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, 1u),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            cred_w4 += sob.add_tpc_into(pl, k_.rope_64, t_qrp, s_qrp, H_loc, sob_wqb, cred_wqb, sob_w4);
        }
        sob.last_sob = sob_w4;
        sob.last_credits = cred_w4;
    } else {
    // 2. HC Attn mixes + Sinkhorn + hc_pre + attn_norm
    {
        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, T),
            t2(shared_w_->addr(lp + ".hc_attn.fn"), DType::F32, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 24, T),
        };
        const uint32_t s_mp[1] = {f32_bits(kNormEps)};
        sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, uint32_t(24 * ((T + 5) / 6)));

        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, T),
            t2(sc_.pre_mix_a, DType::F32, 4, T),
            t2(sc_.hc_mixes, DType::F32, 24, T),
            t1(shared_w_->addr(lp + ".hc_attn.scale"), DType::F32, 3),
            t1(shared_w_->addr(lp + ".hc_attn.base"), DType::F32, 24),
            t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, T),
            t2(sc_.pre_mix_b, DType::F32, 4, T),  // attn_pre -> pre_mix_b
            t2(sc_.hc_post, DType::F32, 4, T),
            t2(sc_.hc_comb, DType::F32, 16, T),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, uint32_t(T));
    }

    // 3. Attention Q & Window KV projections (Split-K on small T + strictly monotonic wave SOBs for zero-race overlap!)
    const bool hilo_rem = layer_dense_hilo(l, kDenseHiloBitWqkv, use_hbm_fp8_dense_hilo_);
    const uint32_t hm_rem = hilo_rem ? 2u : 1u;
    const bool wqa_f8_mme = use_fp8_wqa_ && (T == 1);
    const bool wkv_f8_mme = use_fp8_wkv_ && (T == 1);
    if (wqa_f8_mme || wkv_f8_mme) {
        DirectTpcTensor t_xf[3] = {
            t2(sc_.x_norm, DType::BF16, kDim, 1u),
            t2(sc_.x_ffn_f8, DType::U8, kDim, hm_rem),
            t2(sc_.dense_x_scale_b, DType::F32, 64, 1u),
        };
        sob.add_tpc(pl, hilo_rem ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_xf, {}, 1u);
    }
    const int sob_xnorm = sob.last_sob;
    const uint32_t cred_xnorm = sob.last_credits;
    {
        const uint32_t s_qn[1] = {f32_bits(kNormEps)};
        const uint32_t s_qrp[3] = {0u, 1u, 0u};

        // Wave 1: wq_a + wkv (+ comp.wkv/wgate + idx.wproj if applicable!) all read x_norm -> single fan-in SOB!
        const bool use_sk_qkv = (T <= 2) && !dedup_shared_hbm_ && !use_fp8_wqa_ && !use_fp8_wkv_;
        const int sob_w1 = sob.next_sob++;
        uint32_t cred_w1 = 0;
        const bool qkv_t1_mme_ok =
            use_bf16_wqkv_ ? (mme_wqa_s1792_t6_.signal_count > 0 && mme_wkv_s1792_t6_.signal_count > 0)
                           : (mme_wqa_t6_.signal_count > 0);
        const bool bf16_wqkv_mme = false;
        if (T == 1 && use_hbm_bf16_dense_ && (qkv_t1_mme_ok || wqa_f8_mme || wkv_f8_mme)) {
            if (wqa_f8_mme) {
                cred_w1 += sob.add_mme_into(pl, pick_f8_dense_mme_h(f8_wqa_, 1, hilo_rem), sc_.x_ffn_f8, bf16_wqa_addr_[l], sc_.qr,
                                            sob_xnorm, cred_xnorm, sob_w1);
            } else {
                cred_w1 += sob.add_mme_into(pl, use_bf16_wqkv_ ? mme_wqa_s1792_t6_ : mme_wqa_t6_,
                                            sc_.x_norm, bf16_wqa_addr_[l], sc_.qr,
                                            sob_xnorm, cred_xnorm, sob_w1);
            }
            if (wkv_f8_mme) {
                cred_w1 += sob.add_mme_into(pl, pick_f8_dense_mme_h(f8_wkv_, 1, hilo_rem), sc_.x_ffn_f8, bf16_wkv_addr_[l], sc_.kv_cur,
                                            -1, 0, sob_w1);
            } else {
                cred_w1 += sob.add_mme_into(pl, use_bf16_wqkv_ ? mme_wkv_s1792_t6_ : mme_wkv_t6_,
                                            sc_.x_norm, bf16_wkv_addr_[l], sc_.kv_cur,
                                            -1, 0, sob_w1);
            }
        } else if (dedup_shared_hbm_ || use_fp8_wqa_ || use_fp8_wkv_) {
            const uint32_t tb4 = uint32_t((T + 3) / 4);
            const uint32_t s_inv[1] = {f32_bits(0.0625f)};
            if (use_fp8_wqa_) {
                DirectTpcTensor t_qa[4] = {
                    t3(sc_.x_norm, DType::BF16, kDim, 1, T),
                    t3(bf16_wqa_addr_[l], DType::U8, kQLora, kDim, 1),
                    t2(f8_wqa_scale_addr_[l], DType::F32, kQLora, 1),
                    t3(sc_.qr, DType::BF16, kQLora, 1, T),
                };
                // Wave 1.5 R1-2: in-place merged FP8 wqkv [K=5120, ldb=1792]; strides are in ELEMENTS.
                if (use_fp8_wkv_) {
                    t_qa[1].strides[1] = uint32_t(kQLora + kHeadDim);
                    t_qa[1].strides[2] = uint32_t((kQLora + kHeadDim) * kDim);
                }
                cred_w1 += sob.add_tpc_into(pl, k_.f8_col_gemm, t_qa, s_inv, uint32_t(kQLora / 256) * tb4,
                                            sob_xnorm, cred_xnorm, sob_w1);
            } else {
                DirectTpcTensor t_qa[3] = {
                    t3(sc_.x_norm, DType::BF16, kDim, 1, T),
                    t3(bf16_wqa_addr_[l], DType::BF16, kQLora, kDim, 1),
                    t3(sc_.qr, DType::BF16, kQLora, 1, T),
                };
                // Phase 4A W4.8 (E8-a): weights live merged as [K=5120, ldb=1792]; strides are in ELEMENTS.
                if (use_bf16_wqkv_) {
                    t_qa[1].strides[1] = uint32_t(kQLora + kHeadDim);
                    t_qa[1].strides[2] = uint32_t((kQLora + kHeadDim) * kDim);
                }
                cred_w1 += sob.add_tpc_into(pl, k_.bf16_col_gemm, t_qa, {}, uint32_t(kQLora / 128) * tb4,
                                            sob_xnorm, cred_xnorm, sob_w1);
            }
            if (use_fp8_wkv_) {
                DirectTpcTensor t_kv[4] = {
                    t3(sc_.x_norm, DType::BF16, kDim, 1, T),
                    t3(bf16_wkv_addr_[l], DType::U8, kHeadDim, kDim, 1),
                    t2(f8_wkv_scale_addr_[l], DType::F32, kHeadDim, 1),
                    t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, T),
                };
                // Wave 1.5 R1-2: wkv sub-block of in-place merged FP8 wqkv [K=5120, ldb=1792].
                if (use_fp8_wqa_) {
                    t_kv[1].strides[1] = uint32_t(kQLora + kHeadDim);
                    t_kv[1].strides[2] = uint32_t((kQLora + kHeadDim) * kDim);
                }
                cred_w1 += sob.add_tpc_into(pl, k_.f8_col_gemm, t_kv, s_inv, uint32_t(kHeadDim / 256) * tb4,
                                            -1, 0, sob_w1);
            } else {
                DirectTpcTensor t_kv[3] = {
                    t3(sc_.x_norm, DType::BF16, kDim, 1, T),
                    t3(bf16_wkv_addr_[l], DType::BF16, kHeadDim, kDim, 1),
                    t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, T),
                };
                // Phase 4A W4.8 (E8-a): wkv sub-block of the merged [K=5120, ldb=1792] arena (strides in ELEMENTS).
                if (use_bf16_wqkv_) {
                    t_kv[1].strides[1] = uint32_t(kQLora + kHeadDim);
                    t_kv[1].strides[2] = uint32_t((kQLora + kHeadDim) * kDim);
                }
                cred_w1 += sob.add_tpc_into(pl, k_.bf16_col_gemm, t_kv, {}, uint32_t(kHeadDim / 128) * tb4,
                                            -1, 0, sob_w1);
            }
        } else if (use_sk_qkv) {
            constexpr uint32_t kSkQ = 4, kSkKv = 8;
            DirectTpcTensor t_qask[4] = {
                t2(sc_.x_norm, DType::BF16, kDim, T),
                t2(shared_w_->addr(lp + ".attn.wq_a.w"), DType::U8, kQLora, kDim),
                t2(shared_w_->addr(lp + ".attn.wq_a.s"), DType::U8, kQLora, kDim / 32),
                t3(sc_.qr_part, DType::F32, kQLora, kSkQ, T),
            };
            const uint32_t s_skq[1] = {kSkQ};
            cred_w1 += sob.add_tpc_into(pl, k_.mxfp8_gemv_sk, t_qask, s_skq, uint32_t(5 * kSkQ * T),
                                        sob_xnorm, cred_xnorm, sob_w1);

            DirectTpcTensor t_kvsk[4] = {
                t2(sc_.x_norm, DType::BF16, kDim, T),
                t2(shared_w_->addr(lp + ".attn.wkv.w"), DType::U8, kHeadDim, kDim),
                t2(shared_w_->addr(lp + ".attn.wkv.s"), DType::U8, kHeadDim, kDim / 32),
                t3(sc_.kv_part, DType::F32, kHeadDim, kSkKv, T),
            };
            const uint32_t s_skv[1] = {kSkKv};
            cred_w1 += sob.add_tpc_into(pl, k_.mxfp8_gemv_sk, t_kvsk, s_skv, uint32_t(2 * kSkKv * T),
                                        -1, 0, sob_w1);
        } else {
            DirectTpcTensor t_qa[4] = {
                t3(sc_.x_norm, DType::BF16, kDim, 1, T),
                t3(shared_w_->addr(lp + ".attn.wq_a.w"), DType::U8, kQLora, kDim, 1),
                t3(shared_w_->addr(lp + ".attn.wq_a.s"), DType::U8, kQLora, kDim / 32, 1),
                t3(sc_.qr, DType::BF16, kQLora, 1, T),
            };
            cred_w1 += sob.add_tpc_into(pl, k_.mxfp8_gemv, t_qa, {}, uint32_t(5 * T),
                                        sob_xnorm, cred_xnorm, sob_w1);

            DirectTpcTensor t_kv[4] = {
                t3(sc_.x_norm, DType::BF16, kDim, 1, T),
                t3(shared_w_->addr(lp + ".attn.wkv.w"), DType::U8, kHeadDim, kDim, 1),
                t3(shared_w_->addr(lp + ".attn.wkv.s"), DType::U8, kHeadDim, kDim / 32, 1),
                t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, T),
            };
            cred_w1 += sob.add_tpc_into(pl, k_.mxfp8_gemv, t_kv, {}, uint32_t(2 * T),
                                        -1, 0, sob_w1);
        }

        // Wave 2: q_norm + kv_norm (run back-to-back with zero barrier between them!) -> sob_w2
        const int sob_w2 = sob.next_sob++;
        uint32_t cred_w2 = 0;
        if (use_sk_qkv) {
            DirectTpcTensor t_qn[3] = {
                t3(sc_.qr_part, DType::F32, kQLora, 4, T),
                t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, T),
            };
            cred_w2 += sob.add_tpc_into(pl, k_.sk_rmsnorm, t_qn, s_qn, uint32_t(T), sob_w1, cred_w1, sob_w2);

            DirectTpcTensor t_kvn[3] = {
                t3(sc_.kv_part, DType::F32, kHeadDim, 8, T),
                t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                t2(sc_.kv_cur, DType::BF16, kHeadDim, T),
            };
            cred_w2 += sob.add_tpc_into(pl, k_.sk_rmsnorm, t_kvn, s_qn, uint32_t(T), -1, 0, sob_w2);
        } else {
            if (wqa_f8_mme) {
                DirectTpcTensor t_qn[7] = {
                    t2(sc_.qr, DType::BF16, kQLora, hm_rem),
                    t1(f8_wqa_scale_addr_[l], DType::F32, kQLora),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, 1u),
                    t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                    t2(sc_.qr, DType::BF16, kQLora, 1u),
                    t2(sc_.act_f8, DType::U8, kQLora, hm_rem),
                    t2(sc_.dense_x_scale, DType::F32, 64, 1u),
                };
                const uint32_t s_qnr[2] = {f32_bits(kNormEps), hilo_rem ? 1u : 0u};
                cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_qn, s_qnr, 1u, sob_w1, cred_w1, sob_w2);
            } else {
                DirectTpcTensor t_qn[3] = {
                    bf16_wqkv_mme ? t2(sc_.x_ffn_f8, DType::BF16, kQLora, T) : t2(sc_.qr, DType::BF16, kQLora, T),
                    t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                    t2(sc_.qr, DType::BF16, kQLora, T),
                };
                if (bf16_wqkv_mme) t_qn[0].strides[1] = uint32_t(kQLora + kHeadDim);
                cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_qn, s_qn, uint32_t(T), sob_w1, cred_w1, sob_w2);
            }

            if (wkv_f8_mme) {
                DirectTpcTensor t_kvn[7] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, hm_rem),
                    t1(f8_wkv_scale_addr_[l], DType::F32, kHeadDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, 1u),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, 1u),
                    t2(sc_.act_f8, DType::U8, kHeadDim, hm_rem),
                    t2(sc_.dense_x_scale, DType::F32, 64, 1u),
                };
                const uint32_t s_kvnr[2] = {f32_bits(kNormEps), hilo_rem ? 1u : 0u};
                cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_kvn, s_kvnr, 1u, -1, 0, sob_w2);
            } else {
                DirectTpcTensor t_kvn[3] = {
                    bf16_wqkv_mme ? t2(sc_.x_ffn_f8 + uint64_t(kQLora) * 2ull, DType::BF16, kHeadDim, T)
                                  : t2(sc_.kv_cur, DType::BF16, kHeadDim, T),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, T),
                };
                if (bf16_wqkv_mme) t_kvn[0].strides[1] = uint32_t(kQLora + kHeadDim);
                cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_kvn, s_qn, uint32_t(T), -1, 0, sob_w2);
            }
        }

        // Wave 3: wq_b + kv_rope -> sob_w3 (zero barrier between them!)
        const int sob_w3 = sob.next_sob++;
        uint32_t cred_w3 = 0;
        const bool qb_fp8_mme = use_hbm_fp8_dense_ && (T == 1);
        const bool hilo = layer_dense_hilo(l, kDenseHiloBitWqb, use_hbm_fp8_dense_hilo_);
        const bool qb_mme_dedup = !use_hbm_fp8_dense_ && dedup_shared_hbm_ && (T <= 4);
        if (qb_fp8_mme) {
            DirectTpcTensor t_qc[3] = {
                t3(sc_.qr, DType::BF16, kQLora, 1, 1),
                t3(sc_.act_f8, DType::U8, kQLora, hilo ? 2u : 1u, 1),
                t3(sc_.dense_x_scale, DType::F32, 64, 1, 1),
            };
            sob.add_tpc(pl, hilo ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_qc, {}, 1u, false, sob_w2, cred_w2);
            cred_w3 += sob.add_mme_into(pl, hilo ? g_wqb.t2 : g_wqb.t1, sc_.act_f8, bf16_wqb_addr_[l], sc_.q,
                                        sob.last_sob, sob.last_credits, sob_w3);
        } else if (qb_mme_dedup) {
            cred_w3 += sob.add_mme_into(pl, tmpl_wqb_t4, sc_.qr, bf16_wqb_addr_[l], sc_.q, sob_w2, cred_w2, sob_w3);
        } else if (use_hbm_fp8_dense_) {
            const uint32_t tb4 = uint32_t((T + 3) / 4);
            const uint32_t s_inv[1] = {f32_bits(0.0625f)};
            DirectTpcTensor t_qb[4] = {
                t3(sc_.qr, DType::BF16, kQLora, 1, T),
                t3(bf16_wqb_addr_[l], DType::U8, Wqb_N, kQLora, 1),
                t2(f8_wqb_scale_addr_[l], DType::F32, Wqb_N, 1),
                t3(sc_.q, DType::BF16, Wqb_N, 1, T),
            };
            cred_w3 += sob.add_tpc_into(pl, k_.f8_col_gemm, t_qb, s_inv, (Wqb_N / 256u) * tb4, sob_w2, cred_w2, sob_w3);
        } else if (dedup_shared_hbm_) {
            const uint32_t tb4 = uint32_t((T + 3) / 4);
            DirectTpcTensor t_qb[3] = {
                t3(sc_.qr, DType::BF16, kQLora, 1, T),
                t3(bf16_wqb_addr_[l], DType::BF16, Wqb_N, kQLora, 1),
                t3(sc_.q, DType::BF16, Wqb_N, 1, T),
            };
            cred_w3 += sob.add_tpc_into(pl, k_.bf16_col_gemm, t_qb, {}, (Wqb_N / 128u) * tb4, sob_w2, cred_w2, sob_w3);
        } else {
            DirectTpcTensor t_qb[4] = {
                t3(sc_.qr, DType::BF16, kQLora, 1, T),
                t3(shared_w_->addr(lp + ".attn.wq_b.w"), DType::U8, Wqb_N, kQLora, 1),
                t3(shared_w_->addr(lp + ".attn.wq_b.s"), DType::U8, Wqb_N, kQLora / 32, 1),
                t3(sc_.q, DType::BF16, Wqb_N, 1, T),
            };
            cred_w3 += sob.add_tpc_into(pl, k_.mxfp8_gemv, t_qb, {}, (Wqb_N / 256u) * uint32_t(T), sob_w2, cred_w2, sob_w3);
        }

        DirectTpcTensor t_kvrp[4] = {
            t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, T),
            rope_tensor(cos_addr, rope_, 0x3f800000u),
            rope_tensor(sin_addr, rope_),
            t1(sc_.pos_buf, DType::I32, 1),
        };
        cred_w3 += sob.add_tpc_into(pl, k_.rope_64, t_kvrp, s_qrp, uint32_t(T),
                                    qb_mme_dedup ? sob_w2 : -1, qb_mme_dedup ? cred_w2 : 0, sob_w3);

        // Wave 4: optional MME compressor + q_rope + window kv_commit -> sob_w4
        // (Emit comp_on_mme before TPC q_rope/kv_commit so kv_commit is the causal tail producer on sob_w4!)
        const int sob_w4 = sob.next_sob++;
        uint32_t cred_w4 = 0;
        if (!is_prefill && comp_on_mme) {
            // When qb_mme_dedup or qb_fp8_mme ran wqb on MME waiting >= sob_w2 (strictly after sob_xnorm),
            // MME FIFO is already past sob_xnorm -> must pass wait_sob=-1 to preserve monotonic MME SOB order!
            const int comp_wsob = (qb_mme_dedup || qb_fp8_mme) ? -1 : sob_xnorm;
            const uint32_t comp_wcred = (qb_mme_dedup || qb_fp8_mme) ? 0u : cred_xnorm;
            pl.end_mme_stage();
            if (ratio == 1) {
                cred_w4 += sob.add_mme_into(pl, mme_comp_bf16_t6_, sc_.x_norm,
                                            shared_w_->addr(lp + ".comp.wkv"),
                                            sc_.latent, comp_wsob, comp_wcred, sob_w4);
            } else if (use_comp_pair_) {
                cred_w4 += sob.add_mme_into(pl, mme_comp_pair_t4_, sc_.x_norm,
                                            shared_w_->addr(lp + ".comp.wkv"),
                                            sc_.ckv_f32, comp_wsob, comp_wcred, sob_w4);
            } else {
                cred_w4 += sob.add_mme_into(pl, mme_comp_t4_, sc_.x_norm,
                                            shared_w_->addr(lp + ".comp.wkv"),
                                            sc_.ckv_f32, comp_wsob, comp_wcred, sob_w4);
                cred_w4 += sob.add_mme_into(pl, mme_comp_t4_, sc_.x_norm,
                                            shared_w_->addr(lp + ".comp.wgate"),
                                            sc_.csc_f32, -1, 0, sob_w4);
            }
            pl.end_mme_stage();
        }
        if (qb_fp8_mme) {
            const uint32_t qrp_m = hilo ? 2u : 1u;
            const uint32_t s_qrp_f8[4] = {s_qrp[0], s_qrp[1], s_qrp[2], hilo ? 1u : 0u};
            DirectTpcTensor t_qrp[6] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, qrp_m),
                t2(f8_wqb_scale_addr_[l], DType::F32, kHeadDim, H_loc),
                t2(sc_.dense_x_scale, DType::F32, 64, T),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            cred_w4 += sob.add_tpc_into(pl, k_.q_rescale_rope, t_qrp, s_qrp_f8, H_loc * uint32_t(T), sob_w3, cred_w3, sob_w4);
        } else {
            DirectTpcTensor t_qrp[4] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, T),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            cred_w4 += sob.add_tpc_into(pl, k_.rope_64, t_qrp, s_qrp, H_loc * uint32_t(T), sob_w3, cred_w3, sob_w4);
        }

        if (is_prefill) {
            if (T <= kWinSize) {
                // Chunked-prefill safe direct ring commit: prior 128 window + current <=128 chunk fits in kWinCap=256 with ZERO overwrite!
                if (kv_.compact_win) {
                    DirectTpcTensor t_qd[5] = {
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, T),
                        t2(kv_.win_addr(l, kv_slot), DType::U8, kHeadDim, kWinCap),
                        t2(kv_.win_sc_addr(l, kv_slot), DType::U8, 16u, kWinCap),
                        t1(sc_.pos_buf, DType::I32, 1),
                        t_idx_pt_legacy(sc_.pos_buf),
                    };
                    const uint32_t s_qd[4] = {1u, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                    cred_w4 += sob.add_tpc_into(pl, k_.kv_commit_f4, t_qd, s_qd, uint32_t(T), -1, 0, sob_w4);
                } else {
                    DirectTpcTensor t_qd[3] = {
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, T),
                        t2(kv_.win_addr(l, kv_slot), DType::BF16, kHeadDim, kWinCap),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const uint32_t s_qd[4] = {qm_win, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                    cred_w4 += sob.add_tpc_into(pl, k_.kv_commit, t_qd, s_qd, uint32_t(T), -1, 0, sob_w4);
                }
                sob.last_sob = sob_w4;
                sob.last_credits = cred_w4;
            } else {
                DirectTpcTensor t_q1[3] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, T),
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, T),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_q1[4] = {qm_win, 0u, 2u, kSlotFoldLegacy};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_commit, t_q1, s_q1, uint32_t(T), -1, 0, sob_w4);

                sob.last_sob = sob_w4;
                sob.last_credits = cred_w4;
                const int tail = std::min(T, kWinCap);
                const int t_off = T - tail;
                if (kv_.compact_win) {
                    DirectTpcTensor t_q2[5] = {
                        t2(sc_.kv_cur + uint64_t(t_off) * kHeadDim * 2, DType::BF16, kHeadDim, tail),
                        t2(kv_.win_addr(l, kv_slot), DType::U8, kHeadDim, kWinCap),
                        t2(kv_.win_sc_addr(l, kv_slot), DType::U8, 16u, kWinCap),
                        t1(sc_.pos_tail_buf, DType::I32, 1),
                        t_idx_pt_legacy(sc_.pos_tail_buf),
                    };
                    const uint32_t s_q2[4] = {1u, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                    sob.add_tpc(pl, k_.kv_commit_f4, t_q2, s_q2, uint32_t(tail));
                } else {
                    DirectTpcTensor t_q2[3] = {
                        t2(sc_.kv_cur + uint64_t(t_off) * kHeadDim * 2, DType::BF16, kHeadDim, tail),
                        t2(kv_.win_addr(l, kv_slot), DType::BF16, kHeadDim, kWinCap),
                        t1(sc_.pos_tail_buf, DType::I32, 1),
                    };
                    const uint32_t s_q2[4] = {0u, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                    sob.add_tpc(pl, k_.kv_commit, t_q2, s_q2, uint32_t(tail));
                }
            }
        } else {
            if (kv_.compact_win) {
                DirectTpcTensor t_qd[5] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, 1),
                    t2(kv_.win_addr(l, kv_slot), DType::U8, kHeadDim, kWinCap),
                    t2(kv_.win_sc_addr(l, kv_slot), DType::U8, 16u, kWinCap),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t_idx_pt_legacy(sc_.pos_buf),
                };
                const uint32_t s_qd[4] = {1u, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_commit_f4, t_qd, s_qd, 1u, -1, 0, sob_w4);
            } else {
                DirectTpcTensor t_qd[3] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, 1),
                    t2(kv_.win_addr(l, kv_slot), DType::BF16, kHeadDim, kWinCap),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_qd[4] = {qm_win, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_commit, t_qd, s_qd, 1u, -1, 0, sob_w4);
            }
            sob.last_sob = sob_w4;
            sob.last_credits = cred_w4;
        }
    }
    } // end if (!p4_fused)

    // 4. Optional Compressor + Indexer (ratio > 0: only 8 kv_src / idx_src layers emit work; strictly sequential waves!)
    if (ratio > 0 && (kv_src >= 0 || is_idx_src)) {
        const uint32_t max_cmp = uint32_t((kv_owner < 3) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
        const int n_lat_new = (kv_src >= 0)
                                  ? (ratio == 1 ? T : (is_prefill ? prefill_cmp_new_r2 : (emit_r2_latent ? 1 : 0)))
                                  : 0;

        // 4a. Compressor (only on kv_source_layers 2, 8, 14, 20)
        if (kv_src >= 0) {
            const uint32_t s_one[1] = {f32_bits(1.0f)};
            const uint32_t s_eps[1] = {f32_bits(kNormEps)};
            if (ratio == 1) {
                // Layer 20: plain bf16 projection (overlapped on MME when comp_on_mme!) + rmsnorm
                if (!comp_on_mme) {
                    DirectTpcTensor t_cw[3] = {
                        t2(sc_.x_norm, DType::BF16, kDim, T),
                        t2(shared_w_->addr(lp + ".comp.wkv"), DType::BF16, kDim, kHeadDim),
                        t2(sc_.latent, DType::BF16, kHeadDim, T),
                    };
                    sob.add_tpc(pl, k_.bf16_gemv_bf16, t_cw, s_one, uint32_t(kHeadDim * T));
                }
                DirectTpcTensor t_cn[3] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, T),
                    t1(shared_w_->addr(lp + ".comp.norm"), DType::BF16, kHeadDim),
                    t2(sc_.latent, DType::BF16, kHeadDim, T),
                };
                sob.add_tpc(pl, k_.rmsnorm, t_cn, s_eps, uint32_t(T));
            } else {
                // Layers 2, 8, 14 (ratio=2): fp32 wkv + wgate (overlapped on MME when comp_on_mme!) + softmax pooling
                if (!comp_on_mme) {
                    DirectTpcTensor t_cw[3] = {
                        t2(sc_.x_norm, DType::BF16, kDim, T),
                        t2(shared_w_->addr(lp + ".comp.wkv"), DType::BF16, kDim, kHeadDim),
                        t2(sc_.ckv_f32, DType::F32, kHeadDim, T),
                    };
                    sob.add_tpc(pl, k_.bf16_gemv_f32, t_cw, s_one, uint32_t(kHeadDim * T));

                    DirectTpcTensor t_cg[3] = {
                        t2(sc_.x_norm, DType::BF16, kDim, T),
                        t2(shared_w_->addr(lp + ".comp.wgate"), DType::BF16, kDim, kHeadDim),
                        t2(sc_.csc_f32, DType::F32, kHeadDim, T),
                    };
                    sob.add_tpc(pl, k_.bf16_gemv_f32, t_cg, s_one, uint32_t(kHeadDim * T));
                }

                const uint32_t lat_rows = uint32_t(std::max(1, is_prefill ? prefill_cmp_new_r2 : 1));
                const bool cp_inter = comp_on_mme && use_comp_pair_;
                DirectTpcTensor t_cp[7] = {
                    t2(sc_.ckv_f32, DType::F32, kHeadDim, T),
                    t2(cp_inter ? (sc_.ckv_f32 + uint64_t(kHeadDim) * 4ull) : sc_.csc_f32, DType::F32, kHeadDim, T),
                    t2(kv_.comp_kv_addr(kv_src, kv_slot), DType::F32, kHeadDim, 2),
                    t2(kv_.comp_sc_addr(kv_src, kv_slot), DType::F32, kHeadDim, 2),
                    t1(shared_w_->addr(lp + ".comp.norm"), DType::BF16, kHeadDim),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t2(sc_.latent, DType::BF16, kHeadDim, lat_rows),
                };
                if (cp_inter) {
                    t_cp[0].strides[1] = 2u * uint32_t(kHeadDim);
                    t_cp[1].strides[1] = 2u * uint32_t(kHeadDim);
                }
                const uint32_t s_cp[3] = {f32_bits(kNormEps), uint32_t(is_prefill ? 1 : 0), kSlotFoldLegacy};
                sob.add_tpc(pl, k_.compressor, t_cp, s_cp, lat_rows);
            }
        }

        // 4b. Indexer (on index_source_layers 2, 8, 14, 20, 24, 28, 32, 36)
        if (is_idx_src) {
            const uint32_t s_one[1] = {f32_bits(1.0f)};
            const uint32_t s_eps[1] = {f32_bits(kNormEps)};
            const uint32_t lat_pos_stride = uint32_t(ratio);
            const uint32_t lat_pos_off = is_prefill ? 0u : uint32_t(1 - ratio);  // -1 for decode r=2, 0 for r=1
            const uint32_t lat_slot_mode = (ratio == 2) ? 1u : 0u;

            // Publish new indexer keys BEFORE latent gets RoPE'd for cmp_kv!
            if (kv_src >= 0 && n_lat_new > 0) {
                DirectTpcTensor t_iwk[3] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, n_lat_new),
                    t2(shared_w_->addr(lp + ".idx.wk"), DType::BF16, kHeadDim, kIdxDim),
                    t2(sc_.ik_new, DType::BF16, kIdxDim, n_lat_new),
                };
                sob.add_tpc(pl, k_.bf16_gemv_bf16, t_iwk, s_one, uint32_t(kIdxDim * n_lat_new));

                DirectTpcTensor t_ikn[3] = {
                    t2(sc_.ik_new, DType::BF16, kIdxDim, n_lat_new),
                    t1(shared_w_->addr(lp + ".idx.k_norm"), DType::BF16, kIdxDim),
                    t2(sc_.ik_new, DType::BF16, kIdxDim, n_lat_new),
                };
                sob.add_tpc(pl, k_.rmsnorm, t_ikn, s_eps, uint32_t(n_lat_new));

                DirectTpcTensor t_ikrp[4] = {
                    t3(sc_.ik_new, DType::BF16, kIdxDim, 1, n_lat_new),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_ikrp[3] = {0u, lat_pos_stride, lat_pos_off};
                sob.add_tpc(pl, k_.rope_64, t_ikrp, s_ikrp, uint32_t(n_lat_new));

                if (kv_.compact_idx) {
                    DirectTpcTensor t_ikc_f4[5] = {
                        t2(sc_.ik_new, DType::BF16, kIdxDim, n_lat_new),
                        t_idx_data_commit(kv_, kv_src, kv_slot, 1u),
                        t_idx_sc_commit(kv_, kv_src, kv_slot, 1u),
                        t1(sc_.pos_buf, DType::I32, 1),
                        t_idx_pt(kv_, kv_src, sc_.pos_buf),
                    };
                    const uint32_t s_ikc_f4[4] = {3u, 0u, lat_slot_mode,
                                                  kv_.paged_idx ? slot_fold_const(kv_slot) : kSlotFoldLegacy};
                    sob.add_tpc(pl, k_.kv_commit_f4, t_ikc_f4, s_ikc_f4, uint32_t(n_lat_new));
                    if (kv_.index_mirror && !kv_.stream_idx_mirror) {
                        DirectTpcTensor t_ikm[3] = {
                            t2(sc_.ik_new, DType::BF16, kIdxDim, n_lat_new),
                            t2(kv_.idx_mirror(kv_src), DType::BF16, kIdxDim, max_cmp),
                            t1(sc_.pos_buf, DType::I32, 1),
                        };
                        const uint32_t s_ikm[4] = {qm_idx, 0u, lat_slot_mode, kSlotFoldLegacy};
                        sob.add_tpc(pl, k_.kv_commit, t_ikm, s_ikm, uint32_t(n_lat_new));
                    }
                } else {
                    DirectTpcTensor t_ikc[3] = {
                        t2(sc_.ik_new, DType::BF16, kIdxDim, n_lat_new),
                        t2(kv_.idx_addr(kv_src, kv_slot), DType::BF16, kIdxDim, max_cmp),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const uint32_t s_ikc[4] = {qm_idx, 0u, lat_slot_mode, kSlotFoldLegacy};
                    sob.add_tpc(pl, k_.kv_commit, t_ikc, s_ikc, uint32_t(n_lat_new));
                }
            }

            // When short_ctx_mme is enabled (pos <= 127 -> clen <= 128 < 512), dense attention covers 100% of cmp_kv!
            if (!short_ctx_mme) {
                // Indexer Q: wq_b(qr) -> rope -> fp4 b32 e8m0 qdq in-place
                const bool idx_f8_mme = use_fp8_idxqb_ && (T == 1) && (bf16_idxqb_addr_[l] != 0);
                if (idx_f8_mme) {
                    const bool hilo_i = layer_dense_hilo(l, kDenseHiloBitWqb, use_hbm_fp8_dense_hilo_);
                    const uint32_t hm_i = hilo_i ? 2u : 1u;
                    sob.add_mme(pl, pick_f8_dense_mme_h(f8_idxqb_, 1, hilo_i), sc_.act_f8, bf16_idxqb_addr_[l], sc_.iq);
                    DirectTpcTensor t_iqrp[6] = {
                        t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, hm_i),
                        t2(f8_idxqb_scale_addr_[l], DType::F32, kIdxDim, kIdxHeads),
                        t2(sc_.dense_x_scale, DType::F32, 64, 1u),
                        rope_tensor(cos_addr, rope_, 0x3f800000u),
                        rope_tensor(sin_addr, rope_),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const uint32_t s_iqrp[4] = {0u, 1u, 0u, hilo_i ? 1u : 0u};
                    sob.add_tpc(pl, k_.iq_rescale_rope, t_iqrp, s_iqrp, uint32_t(kIdxHeads));
                } else {
                    if (use_fp8_idxqb_ && bf16_idxqb_addr_[l] != 0) {
                        const uint32_t tb4 = uint32_t((T + 3) / 4);
                        const uint32_t s_inv[1] = {f32_bits(0.0625f)};
                        DirectTpcTensor t_iqb[4] = {
                            t3(sc_.qr, DType::BF16, kQLora, 1, T),
                            t3(bf16_idxqb_addr_[l], DType::U8, 4096, kQLora, 1),
                            t2(f8_idxqb_scale_addr_[l], DType::F32, 4096, 1),
                            t3(sc_.iq, DType::BF16, 4096, 1, T),
                        };
                        sob.add_tpc(pl, k_.f8_col_gemm, t_iqb, s_inv, 16u * tb4);
                    } else if (T == 1 && use_hbm_bf16_dense_ && mme_idxqb_t6_.signal_count > 0 && bf16_idxqb_addr_[l] != 0) {
                        sob.add_mme(pl, mme_idxqb_t6_, sc_.qr, bf16_idxqb_addr_[l], sc_.iq);
                    } else if (dedup_shared_hbm_) {
                        const uint32_t tb4 = uint32_t((T + 3) / 4);
                        DirectTpcTensor t_iqb[3] = {
                            t3(sc_.qr, DType::BF16, kQLora, 1, T),
                            t3(bf16_idxqb_addr_[l], DType::BF16, 4096, kQLora, 1),
                            t3(sc_.iq, DType::BF16, 4096, 1, T),
                        };
                        sob.add_tpc(pl, k_.bf16_col_gemm, t_iqb, {}, 32u * tb4);
                    } else {
                        DirectTpcTensor t_iqb[4] = {
                            t3(sc_.qr, DType::BF16, kQLora, 1, T),
                            t3(shared_w_->addr(lp + ".idx.wq_b.w"), DType::U8, 4096, kQLora, 1),
                            t3(shared_w_->addr(lp + ".idx.wq_b.s"), DType::U8, 4096, kQLora / 32, 1),
                            t3(sc_.iq, DType::BF16, 4096, 1, T),
                        };
                        sob.add_tpc(pl, gemm_k, t_iqb, {}, 16u * gemm_m);
                    }

                    DirectTpcTensor t_iqrp[4] = {
                        t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, T),
                        rope_tensor(cos_addr, rope_, 0x3f800000u),
                        rope_tensor(sin_addr, rope_),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const uint32_t s_iqrp[3] = {0u, 1u, 0u};
                    sob.add_tpc(pl, k_.rope_64, t_iqrp, s_iqrp, uint32_t(kIdxHeads * T));
                }

                if (qm_idx != 0) {
                    DirectTpcTensor t_iqq[3] = {
                        t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * T),
                        t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * T),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const uint32_t s_iqq[4] = {qm_idx, 0u, 2u, kSlotFoldLegacy};
                    sob.add_tpc(pl, k_.kv_commit, t_iqq, s_iqq, uint32_t(kIdxHeads * T));
                }

                // Indexer weights_proj: [T, 5120] -> [T, 32] * (1/64)
                DirectTpcTensor t_iwp[3] = {
                    t2(sc_.x_norm, DType::BF16, kDim, T),
                    t2(shared_w_->addr(lp + ".idx.wproj"), DType::BF16, kDim, kIdxHeads),
                    t2(sc_.iw, DType::F32, kIdxHeads, T),
                };
                const uint32_t s_iwp[1] = {f32_bits(kIdxWeightScale)};
                sob.add_tpc(pl, k_.bf16_gemv_f32, t_iwp, s_iwp, uint32_t(kIdxHeads * T), /*is_final=*/(idx_split == 1));
                if (idx_split == 1) return;
            }
        }
    }
    } // end if (idx_split != 2)

    const KvHbmRegion cmp_reg = (is_prefill && host_kv_.enabled())
                                    ? host_kv_.slot_region(kv_slot)
                                    : KvHbmRegion::Decode;
    if (idx_split != 4 && ratio > 0 && (kv_src >= 0 || is_idx_src)) {
        const uint32_t max_cmp = uint32_t((kv_owner < 3) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
        const uint32_t hbm_cmp = uint32_t(kv_.region_cmp_cap(cmp_reg, kv_owner));
        const uint32_t cmp_mod = (kv_.host_offload && cmp_reg == KvHbmRegion::Decode) ? hbm_cmp : 0u;
        const bool stop_after_4 = (idx_split == 3 || idx_split == 5 || idx_split == 7);
        const int n_lat_new = (kv_src >= 0)
                                  ? (ratio == 1 ? T : (is_prefill ? prefill_cmp_new_r2 : (emit_r2_latent ? 1 : 0)))
                                  : 0;
        const bool has_4c = (kv_src >= 0 && n_lat_new > 0);
        if (is_idx_src && !short_ctx_mme && idx_split != 6 && idx_split != 7) {
            // Indexer scores + 24-TPC 2-stage SIMD Top-512 (+ Layer 20 compact candidate blocks)
            const uint32_t cand_mode = (l == 20) ? 1u : ((l > 20) ? 2u : 0u);
            if (idx_split == 0 || idx_split == 3) {
                const uint32_t s_isc[3] = {uint32_t(ratio), uint32_t(is_prefill ? 1 : 0), cand_mode};
                const uint32_t s_isc_v2[4] = {uint32_t(ratio), uint32_t(is_prefill ? 1 : 0), cand_mode,
                                              kv_.paged_idx ? slot_fold_const(kv_slot) : kSlotFoldLegacy};
                if (kv_.compact_idx) {
                    DirectTpcTensor t_isc[9] = {
                        t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, T),
                        t_idx_data_quad(kv_, kv_owner, kv_slot, 1u),
                        t_idx_sc_quad(kv_, kv_owner, kv_slot, 1u),
                        t2(sc_.iw, DType::F32, kIdxHeads, T),
                        t1(sc_.pos_buf, DType::I32, 1),
                        t2(sc_.cand_blocks, DType::I32, 2048u, T),
                        t2(sc_.cand_cnt, DType::I32, 64u, T),
                        t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride, T),
                        t_idx_pt(kv_, kv_owner, sc_.pos_buf),
                    };
                    sob.add_tpc(pl, k_.indexer_score_f4, t_isc, s_isc_v2, uint32_t(24 * T));
                } else {
                    DirectTpcTensor t_isc[7] = {
                        t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, T),
                        t2(kv_.idx_addr(kv_owner, kv_slot), DType::BF16, kIdxDim, max_cmp),
                        t2(sc_.iw, DType::F32, kIdxHeads, T),
                        t1(sc_.pos_buf, DType::I32, 1),
                        t2(sc_.cand_blocks, DType::I32, 2048u, T),
                        t2(sc_.cand_cnt, DType::I32, 64u, T),
                        t2(sc_.idx_scores, DType::F32, sc_.idx_scores_stride, T),
                    };
                    sob.add_tpc(pl, k_.indexer_score, t_isc, s_isc, uint32_t(24 * T));
                }
            }

            const bool opt_skip_topk = (idx_split == 2 || idx_split == 5);
            if (opt_skip_topk) pl.set_opt_id(0);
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
            const uint32_t s_p1_0[6] = {uint32_t(ratio), uint32_t(is_prefill ? 1 : 0), cand_mode,
                                        uint32_t(kIdxTopK), 2048u, 0u};
            const uint32_t s_p1_1[6] = {uint32_t(ratio), uint32_t(is_prefill ? 1 : 0), cand_mode,
                                        uint32_t(kIdxTopK), 2048u, 1u};
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_0, uint32_t(24 * T));
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_1, uint32_t(24 * T));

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
            const bool dfly_save_after = is_prefill && dfly2_enabled_ && (l == 28 || l == 32 || l == 36);
            sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_0, uint32_t(T));
            sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_1, uint32_t(T),
                        /*is_final=*/stop_after_4 && !has_4c && !dfly_save_after);
            if (opt_skip_topk) pl.set_opt_id(-1);

            // Phase 5 DFly2-B6: save last prompt token's top-512 c_idxs at paired target layers 28, 32, 36!
            if (dfly_save_after) {
                const uint32_t m_idx = uint32_t((l - 28) / 4);
                const uint32_t max_sl = uint32_t(std::max(8, cfg_.max_slots));
                DirectTpcTensor t_sv[5] = {
                    t2(sc_.h_norm, DType::BF16, kDim, 1),
                    t2(sc_.dfly_prev_h, DType::BF16, kDim, max_sl),
                    t3(sc_.c_idxs, DType::I32, kIdxTopK, uint32_t(T), 1),
                    t3(sc_.dfly_c_idxs, DType::I32, kIdxTopK, max_sl, 3),
                    t1(sc_.committed_buf, DType::I32, 1),
                };
                const uint32_t s_sv[3] = {3u, uint32_t(T - 1), (uint32_t(kv_slot) << 2) | m_idx};
                sob.add_tpc(pl, k_.dfly_save_state, t_sv, s_sv, 8u, /*is_final=*/stop_after_4 && !has_4c);
            }
        }

        // 4c. RoPE + FP4(b16, E4M3) commit of compressed KV latent (after indexer read pre-RoPE latent!)
        if (has_4c) {
            const uint32_t lat_pos_stride = uint32_t(ratio);
            const uint32_t lat_pos_off = is_prefill ? 0u : uint32_t(1 - ratio);
            const uint32_t lat_slot_mode = (ratio == 2) ? 1u : 0u;

            DirectTpcTensor t_lrp[4] = {
                t3(sc_.latent, DType::BF16, kHeadDim, 1, n_lat_new),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            const uint32_t s_lrp[3] = {0u, lat_pos_stride, lat_pos_off};
            sob.add_tpc(pl, k_.rope_64, t_lrp, s_lrp, uint32_t(n_lat_new));

            if (kv_.compact_cmp) {
                DirectTpcTensor t_lc[5] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, n_lat_new),
                    t2(kv_.region_cmp_addr(cmp_reg, kv_src, kv_slot), DType::U8, 256, hbm_cmp),
                    t2(kv_.region_cmp_sc_addr(cmp_reg, kv_src, kv_slot), DType::U8, 32, hbm_cmp),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t_idx_pt_legacy(sc_.pos_buf),
                };
                const uint32_t s_lc[4] = {qm_cmp, cmp_mod, lat_slot_mode, kSlotFoldLegacy};
                sob.add_tpc(pl, k_.kv_commit_f4, t_lc, s_lc, uint32_t(n_lat_new), /*is_final=*/stop_after_4);
            } else {
                DirectTpcTensor t_lc[3] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, n_lat_new),
                    t2(kv_.cmp_addr(kv_src, kv_slot), DType::BF16, kHeadDim, max_cmp),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_lc[4] = {qm_cmp, 0u, lat_slot_mode, kSlotFoldLegacy};
                sob.add_tpc(pl, k_.kv_commit, t_lc, s_lc, uint32_t(n_lat_new), /*is_final=*/stop_after_4);
            }
        }
        if (stop_after_4) return;
    }

    // 5. CSA2 Sparse Attention + Fused Inverse RoPE -> wo_a (grouped G=8) -> wo_b -> HC post (attn)
    {
        const bool use_linear_win = is_prefill && (T > kWinSize);
        const bool win_swa = kv_.compact_win && !use_linear_win;
        const uint64_t win_addr = use_linear_win ? sc_.kv_cur : kv_.win_addr(l, kv_slot);
        const uint64_t win_sc_addr = win_swa ? kv_.win_sc_addr(l, kv_slot) : 0ull;
        const uint32_t win_cap = use_linear_win ? uint32_t(T) : uint32_t(kWinCap);
        const uint64_t cmp_addr = (kv_owner >= 0) ? kv_.region_cmp_addr(cmp_reg, kv_owner, kv_slot)
                                                : (kv_.compact_cmp ? kv_.cmp_kv_addr[0] : win_addr);
        const uint64_t cmp_sc_addr = (kv_owner >= 0) ? kv_.region_cmp_sc_addr(cmp_reg, kv_owner, kv_slot) : kv_.cmp_kv_sc_addr[0];
        const uint32_t cmp_cap = (kv_owner >= 0) ? uint32_t(kv_.region_cmp_cap(cmp_reg, kv_owner))
                                                 : (kv_.compact_cmp ? uint32_t(kv_.cmp_hbm_cap(0)) : win_cap);

        bool sram_o_already_f8 = false;
        const bool hilo_woa = layer_dense_hilo(l, kDenseHiloBitWoa, use_hbm_fp8_dense_hilo_);
        const bool hilo_wob = layer_dense_hilo(l, kDenseHiloBitWob, use_hbm_fp8_dense_hilo_);
        const uint32_t hm_woa = hilo_woa ? 2u : 1u;
        const uint32_t hm_wob = hilo_wob ? 2u : 1u;
        if (short_ctx_mme && !is_prefill && T == 1 && use_hbm_bf16_dense_) {
            // Short-context (pos<=127 for ratio>0, ANY pos for L0..L1 ratio==0) T=1 SRAM MME Attention (424 KiB SRAM, ~25 us/L!)
            uint64_t sp = align_up(rt_.sram_base());
            const uint64_t s_kv = sp; sp = align_up(sp + 256ull * kHeadDim * 2ull);
            const uint64_t s_S  = sp; sp = align_up(sp + uint64_t(H_loc) * 256ull * 4ull);
            const uint64_t s_P  = sp; sp = align_up(sp + uint64_t(H_loc) * 256ull * 2ull);
            const uint64_t s_O  = sp;

            const uint32_t s_pk[4] = {uint32_t(-1), uint32_t(ratio > 0 ? 1 : 0), uint32_t(ratio), uint32_t(kWinSize)};
            const uint32_t s_pk_v2[5] = {uint32_t(-1), uint32_t(ratio > 0 ? 1 : 0), uint32_t(ratio), uint32_t(kWinSize), kSlotFoldLegacy};
            if (win_swa) {
                DirectTpcTensor t_pk[7] = {
                    t3(win_addr, DType::U8, kHeadDim, win_cap, 1u),
                    t3(win_sc_addr, DType::U8, 16u, win_cap, 1u),
                    t3(cmp_addr, DType::U8, 256u, cmp_cap, 1u),
                    t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, 1u),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, 1u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t3(s_kv, DType::BF16, kHeadDim, 256u, 1u),
                };
                sob.add_tpc(pl, k_.mme_attn_pack_kv_swa, t_pk, s_pk_v2, 256u);
            } else if (kv_.compact_cmp) {
                DirectTpcTensor t_pk[6] = {
                    t3(win_addr, DType::BF16, kHeadDim, win_cap, 1u),
                    t3(cmp_addr, DType::U8, 256u, cmp_cap, 1u),
                    t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, 1u),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, 1u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t3(s_kv, DType::BF16, kHeadDim, 256u, 1u),
                };
                sob.add_tpc(pl, k_.mme_attn_pack_kv_f4, t_pk, s_pk_v2, 256u);
            } else {
                DirectTpcTensor t_pk[5] = {
                    t3(win_addr, DType::BF16, kHeadDim, win_cap, 1u),
                    t3(cmp_addr, DType::BF16, kHeadDim, cmp_cap, 1u),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, 1u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t3(s_kv, DType::BF16, kHeadDim, 256u, 1u),
                };
                sob.add_tpc(pl, k_.mme_attn_pack_kv, t_pk, s_pk, 256u);
            }

            sob.add_mme(pl, tmpl_att_qk_256, sc_.q, s_kv, s_S);

            DirectTpcTensor t_sm[5] = {
                t3(s_S, DType::F32, 256u, H_loc, 1u),
                t1(laddr_[l].attn_sink, DType::F32, H_loc),
                t2(sc_.c_idxs, DType::I32, kIdxTopK, 1u),
                t1(sc_.pos_buf, DType::I32, 1u),
                t3(s_P, DType::BF16, 256u, H_loc, 1u),
            };
            const uint32_t s_sm[5] = {uint32_t(-1), uint32_t(ratio > 0 ? 1 : 0), uint32_t(ratio),
                                      uint32_t(kWinSize), f32_bits(kAttnScale)};
            sob.add_tpc(pl, k_.mme_attn_softmax, t_sm, s_sm, H_loc);

            sob.add_mme(pl, tmpl_att_pv_256, s_P, s_kv, s_O);

            if (use_hbm_fp8_dense_ && use_p4_fused_path_) {
                DirectTpcTensor t_irf8[6] = {
                    t3(s_O, DType::BF16, kHeadDim, H_loc, 1u),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t3(sc_.act_f8, DType::U8, 4096, hm_woa, G_loc),
                    t3(sc_.dense_x_scale, DType::F32, 64, 1u, G_loc),
                };
                const uint32_t s_irf8[3] = {1u, 0u, hilo_woa ? 1u : 0u};
                sob.add_tpc(pl, k_.o_invrope_f8_hilo, t_irf8, s_irf8, G_loc);
                sram_o_already_f8 = true;
            } else {
                DirectTpcTensor t_ir[5] = {
                    t3(s_O, DType::BF16, kHeadDim, H_loc, 1u),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t3(sc_.o, DType::BF16, 4096, 1u, G_loc),
                };
                sob.add_tpc(pl, k_.o_invrope_tr, t_ir, {}, H_loc);
            }
        } else if (use_mme_attn_lc && !is_prefill && T == 1 && ratio > 0 && use_hbm_bf16_dense_) {
            // Long-context T=1 SRAM MME Attention (0.94 MiB SRAM, ~26 us/L; 4-group 640 KiB persistent SRAM KV sharing!)
            const bool use_persist = (use_sram_fp8_moe_ ? (rt_.sram_usable() >= (47ull << 20))
                                                        : (rt_.sram_usable() >= (45ull << 20)));
            uint64_t sp = align_up(rt_.sram_base());
            const uint64_t s_kv = use_persist
                                      ? align_up(rt_.sram_base() + (use_sram_fp8_moe_ ? (46ull << 20) : (40ull << 20)))
                                      : sp;
            if (!use_persist) sp = align_up(sp + 640ull * kHeadDim * 2ull);
            const uint64_t s_S  = sp; sp = align_up(sp + uint64_t(H_loc) * 640ull * 4ull);
            const uint64_t s_P  = sp; sp = align_up(sp + uint64_t(H_loc) * 640ull * 2ull);
            const uint64_t s_O  = sp;

            const uint32_t hc_arg = (!use_persist || is_idx_src) ? 1u : 2u;
            const uint32_t pk_grid = (hc_arg == 2u) ? 128u : 640u;
            const uint32_t s_pk[4] = {2u, hc_arg, uint32_t(ratio), uint32_t(kWinSize)};
            const uint32_t s_pk_v2[5] = {2u, hc_arg, uint32_t(ratio), uint32_t(kWinSize), kSlotFoldLegacy};
            if (win_swa) {
                DirectTpcTensor t_pk[7] = {
                    t3(win_addr, DType::U8, kHeadDim, win_cap, 1u),
                    t3(win_sc_addr, DType::U8, 16u, win_cap, 1u),
                    t3(cmp_addr, DType::U8, 256u, cmp_cap, 1u),
                    t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, 1u),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, 1u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t3(s_kv, DType::BF16, kHeadDim, 640u, 1u),
                };
                sob.add_tpc(pl, k_.mme_attn_pack_kv_swa, t_pk, s_pk_v2, pk_grid);
            } else if (kv_.compact_cmp) {
                DirectTpcTensor t_pk[6] = {
                    t3(win_addr, DType::BF16, kHeadDim, win_cap, 1u),
                    t3(cmp_addr, DType::U8, 256u, cmp_cap, 1u),
                    t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, 1u),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, 1u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t3(s_kv, DType::BF16, kHeadDim, 640u, 1u),
                };
                sob.add_tpc(pl, k_.mme_attn_pack_kv_f4, t_pk, s_pk_v2, pk_grid);
            } else {
                DirectTpcTensor t_pk[5] = {
                    t3(win_addr, DType::BF16, kHeadDim, win_cap, 1u),
                    t3(cmp_addr, DType::BF16, kHeadDim, cmp_cap, 1u),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, 1u),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t3(s_kv, DType::BF16, kHeadDim, 640u, 1u),
                };
                sob.add_tpc(pl, k_.mme_attn_pack_kv, t_pk, s_pk, pk_grid);
            }

            sob.add_mme(pl, tmpl_att_qk_640, sc_.q, s_kv, s_S);

            DirectTpcTensor t_sm[5] = {
                t3(s_S, DType::F32, 640u, H_loc, 1u),
                t1(laddr_[l].attn_sink, DType::F32, H_loc),
                t2(sc_.c_idxs, DType::I32, kIdxTopK, 1u),
                t1(sc_.pos_buf, DType::I32, 1u),
                t3(s_P, DType::BF16, 640u, H_loc, 1u),
            };
            const uint32_t s_sm[5] = {2u, 1u, uint32_t(ratio), uint32_t(kWinSize), f32_bits(kAttnScale)};
            sob.add_tpc(pl, k_.mme_attn_softmax, t_sm, s_sm, H_loc);

            sob.add_mme(pl, tmpl_att_pv_640, s_P, s_kv, s_O);

            // For T=1, o_grp [4096, 1, G_loc] is layout-identical to sc_.o [4096, G_loc, 1]!
            if (use_hbm_fp8_dense_ && use_p4_fused_path_) {
                DirectTpcTensor t_irf8[6] = {
                    t3(s_O, DType::BF16, kHeadDim, H_loc, 1u),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t3(sc_.act_f8, DType::U8, 4096, hm_woa, G_loc),
                    t3(sc_.dense_x_scale, DType::F32, 64, 1u, G_loc),
                };
                const uint32_t s_irf8[3] = {1u, 0u, hilo_woa ? 1u : 0u};
                sob.add_tpc(pl, k_.o_invrope_f8_hilo, t_irf8, s_irf8, G_loc);
                sram_o_already_f8 = true;
            } else {
                DirectTpcTensor t_ir[5] = {
                    t3(s_O, DType::BF16, kHeadDim, H_loc, 1u),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, 1u),
                    t3(sc_.o, DType::BF16, 4096, 1u, G_loc),
                };
                sob.add_tpc(pl, k_.o_invrope_tr, t_ir, {}, H_loc);
            }
        } else {
            const uint32_t wmin = (l >= 21 && replay_min_pos > 0 && !use_linear_win) ? uint32_t(replay_min_pos) : 0u;
            const uint32_t s_att[5] = {uint32_t(use_linear_win ? 1 : 0), uint32_t(ratio > 0 ? 1 : 0),
                                       uint32_t(kWinSize) | (wmin << 10), uint32_t(kIdxTopK), f32_bits(kAttnScale)};
            const uint32_t s_att_v2[6] = {uint32_t(use_linear_win ? 1 : 0), uint32_t(ratio > 0 ? 1 : 0),
                                          uint32_t(kWinSize) | (wmin << 10), uint32_t(kIdxTopK), f32_bits(kAttnScale),
                                          kSlotFoldLegacy};
            if (win_swa) {
                DirectTpcTensor t_att[11] = {
                    t3(sc_.q, DType::BF16, kHeadDim, H_loc, T),
                    t2(win_addr, DType::U8, kHeadDim, win_cap),
                    t2(win_sc_addr, DType::U8, 16u, win_cap),
                    t2(cmp_addr, DType::U8, 256u, cmp_cap),
                    t2(cmp_sc_addr, DType::U8, 32u, cmp_cap),
                    t1(laddr_[l].attn_sink, DType::F32, H_loc),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, T),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t3(sc_.o, DType::BF16, kHeadDim, H_loc, T),
                };
                if (T >= 2) {
                    sob.add_tpc(pl, k_.csa2_attn_h4_swa, t_att, s_att_v2, (H_loc / 4u) * uint32_t(T));
                } else {
                    sob.add_tpc(pl, k_.csa2_attn_swa, t_att, s_att_v2, H_loc * uint32_t(T));
                }
            } else if (kv_.compact_cmp) {
                DirectTpcTensor t_att[10] = {
                    t3(sc_.q, DType::BF16, kHeadDim, H_loc, T),
                    t2(win_addr, DType::BF16, kHeadDim, win_cap),
                    t2(cmp_addr, DType::U8, 256u, cmp_cap),
                    t2(cmp_sc_addr, DType::U8, 32u, cmp_cap),
                    t1(laddr_[l].attn_sink, DType::F32, H_loc),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, T),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t3(sc_.o, DType::BF16, kHeadDim, H_loc, T),
                };
                if (T >= 2) {
                    sob.add_tpc(pl, k_.csa2_attn_h4_f4, t_att, s_att_v2, (H_loc / 4u) * uint32_t(T));
                } else {
                    sob.add_tpc(pl, k_.csa2_attn_f4, t_att, s_att_v2, H_loc * uint32_t(T));
                }
            } else {
                DirectTpcTensor t_att[9] = {
                    t3(sc_.q, DType::BF16, kHeadDim, H_loc, T),
                    t2(win_addr, DType::BF16, kHeadDim, win_cap),
                    t2(cmp_addr, DType::BF16, kHeadDim, cmp_cap),
                    t1(laddr_[l].attn_sink, DType::F32, H_loc),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, T),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, 1),
                    t3(sc_.o, DType::BF16, kHeadDim, H_loc, T),
                };
                if (T >= 2) {
                    sob.add_tpc(pl, k_.csa2_attn_h4, t_att, s_att, (H_loc / 4u) * uint32_t(T));
                } else {
                    sob.add_tpc(pl, k_.csa2_attn, t_att, s_att, H_loc * uint32_t(T));
                }
            }
        }

        // wo_a: G_loc groups (8 or 2), [T, G_loc, 4096] x [G_loc, 4096, 1024] -> [T, G_loc, 1024]
        const uint64_t wob_dst = use_tp4_dense_ ? sc_.attn_out_part : sc_.attn_out;
        if (use_hbm_fp8_dense_ && T == 1) {
            if (!sram_o_already_f8) {
                DirectTpcTensor t_o8[3] = {
                    t3(sc_.o, DType::BF16, 4096, 1, G_loc),
                    t3(sc_.act_f8, DType::U8, 4096, hm_woa, G_loc),
                    t3(sc_.dense_x_scale, DType::F32, 64, 1, G_loc),
                };
                sob.add_tpc(pl, hilo_woa ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_o8, {}, G_loc);
            }

            const int s_woa = sob.next_sob++;
            constexpr uint64_t kWoaGrpW = uint64_t(kOLora) * 4096ull;
            const MmeTemplate& tmpl_woa = hilo_woa ? f8_woa_.t2 : f8_woa_.t1;
            for (int gr = 0; gr < int(G_loc); ++gr) {
                pl.add_mme(tmpl_woa,
                           sc_.act_f8 + uint64_t(gr) * 4096ull * hm_woa,
                           bf16_woa_addr_[l] + uint64_t(gr) * kWoaGrpW,
                           sc_.o_proj_grp + uint64_t(gr) * uint64_t(kOLora) * 2ull * hm_woa,
                           0, (gr == 0) ? sob.last_sob : -1, (gr == 0) ? sob.last_credits : 0u, s_woa);
            }
            sob.last_sob = s_woa;
            sob.last_credits = tmpl_woa.signal_count * G_loc;

            DirectTpcTensor t_wq[5] = {
                t3(sc_.o_proj_grp, DType::BF16, kOLora, hm_woa, G_loc),
                t2(f8_woa_scale_addr_[l], DType::F32, kOLora, G_loc),
                t2(sc_.dense_x_scale, DType::F32, 64, G_loc),
                t2(sc_.act_f8, DType::U8, Wob_K, hm_wob),
                t2(sc_.dense_x_scale_b, DType::F32, 64, 1),
            };
            const uint32_t s_wq[1] = {4u | (hilo_woa ? 1u : 0u) | (hilo_wob ? 2u : 0u)};
            sob.add_tpc(pl, k_.woa_rescale_quant, t_wq, s_wq, 1u);

            sob.add_mme(pl, hilo_wob ? g_wob.t2 : g_wob.t1, sc_.act_f8, bf16_wob_addr_[l], sc_.attn_out);
            if (stop_pre_attn) {
                DirectTpcTensor t_wr[4] = {
                    t2(sc_.attn_out, DType::BF16, kDim, hm_wob),
                    t1(f8_wob_scale_addr_[l], DType::F32, kDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, 1),
                    t2(wob_dst, DType::BF16, kDim, 1),
                };
                const uint32_t s_wr[1] = {hilo_wob ? 1u : 0u};
                sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u, /*is_final=*/true);
                return;
            }
        } else if (use_hbm_fp8_dense_) {
            const uint32_t tb4 = uint32_t((T + 3) / 4);
            const uint32_t s_inv[1] = {f32_bits(0.0625f)};
            DirectTpcTensor t_woa[4] = {
                t3(sc_.o, DType::BF16, 4096, G_loc, T),
                t3(bf16_woa_addr_[l], DType::U8, kOLora, 4096, G_loc),
                t2(f8_woa_scale_addr_[l], DType::F32, kOLora, G_loc),
                t3(sc_.o_proj, DType::BF16, kOLora, G_loc, T),
            };
            sob.add_tpc(pl, k_.f8_col_gemm, t_woa, s_inv, uint32_t(kOLora / 256) * G_loc * tb4);

            DirectTpcTensor t_wob[4] = {
                t3(sc_.o_proj, DType::BF16, Wob_K, 1, T),
                t3(bf16_wob_addr_[l], DType::U8, kDim, Wob_K, 1),
                t2(f8_wob_scale_addr_[l], DType::F32, kDim, 1),
                t3(wob_dst, DType::BF16, kDim, 1, T),
            };
            sob.add_tpc(pl, k_.f8_col_gemm, t_wob, s_inv, uint32_t(kDim / 256) * tb4, /*is_final=*/stop_pre_attn);
            if (stop_pre_attn) return;
        } else if (dedup_shared_hbm_) {
            if (T == 1 && mme_woa_v4b_t1_.signal_count > 0) {
                sob.add_mme(pl, mme_woa_v4b_t1_, sc_.o, bf16_woa_addr_[l], sc_.o_proj);
            } else {
                const uint32_t tb4 = uint32_t((T + 3) / 4);
                DirectTpcTensor t_woa[3] = {
                    t3(sc_.o, DType::BF16, 4096, G_loc, T),
                    t3(bf16_woa_addr_[l], DType::BF16, kOLora, 4096, G_loc),
                    t3(sc_.o_proj, DType::BF16, kOLora, G_loc, T),
                };
                sob.add_tpc(pl, k_.bf16_col_gemm, t_woa, {}, uint32_t(kOLora / 128) * G_loc * tb4);
            }

            // wo_b: [T, Wob_K] x [Wob_K, 5120] -> [T, 5120]
            if (T <= 4) {
                sob.add_mme(pl, tmpl_wob_t4, sc_.o_proj, bf16_wob_addr_[l], wob_dst, /*is_final=*/stop_pre_attn);
            } else {
                DirectTpcTensor t_wob[3] = {
                    t3(sc_.o_proj, DType::BF16, Wob_K, 1, T),
                    t3(bf16_wob_addr_[l], DType::BF16, kDim, Wob_K, 1),
                    t3(wob_dst, DType::BF16, kDim, 1, T),
                };
                sob.add_tpc(pl, k_.bf16_col_gemm, t_wob, {}, uint32_t(kDim / 128) * tb4, /*is_final=*/stop_pre_attn);
            }
            if (stop_pre_attn) return;
        } else {
            DirectTpcTensor t_woa[4] = {
                t3(sc_.o, DType::BF16, 4096, G_loc, T),
                t3(shared_w_->addr(lp + ".attn.wo_a.w"), DType::U8, kOLora, 4096, G_loc),
                t3(shared_w_->addr(lp + ".attn.wo_a.s"), DType::U8, kOLora, 4096 / 32, G_loc),
                t3(sc_.o_proj, DType::BF16, kOLora, G_loc, T),
            };
            sob.add_tpc(pl, gemm_k, t_woa, {}, uint32_t(kOLora / 256) * G_loc * gemm_m);

            // wo_b: [T, Wob_K] x [Wob_K, 5120] -> [T, 5120]
            DirectTpcTensor t_wob[4] = {
                t3(sc_.o_proj, DType::BF16, Wob_K, 1, T),
                t3(shared_w_->addr(lp + ".attn.wo_b.w"), DType::U8, kDim, Wob_K, 1),
                t3(shared_w_->addr(lp + ".attn.wo_b.s"), DType::U8, kDim, Wob_K / 32, 1),
                t3(wob_dst, DType::BF16, kDim, 1, T),
            };
            sob.add_tpc(pl, gemm_k, t_wob, {}, uint32_t(kDim / 256) * gemm_m, /*is_final=*/stop_pre_attn);
            if (stop_pre_attn) return;
        }

        // HC post (attn): updates h in-place
        if (use_hbm_fp8_dense_ && T == 1) {
            DirectTpcTensor t_hp[8] = {
                t2(sc_.attn_out, DType::BF16, kDim, hm_wob),
                t2(sc_.attn_out, DType::BF16, kDim, T),
                t3(sc_.h, DType::BF16, kDim, 4, T),
                t2(sc_.hc_post, DType::F32, 4, T),
                t2(sc_.hc_comb, DType::F32, 16, T),
                t3(sc_.h, DType::BF16, kDim, 4, T),
                t1(f8_wob_scale_addr_[l], DType::F32, kDim),
                t2(sc_.dense_x_scale_b, DType::F32, 64, T),
            };
            const uint32_t s_hp[2] = {0u, hilo_wob ? 1u : 0u};
            sob.add_tpc(pl, k_.hc_post_f8, t_hp, s_hp, uint32_t(40 * T));
        } else {
            DirectTpcTensor t_hp[6] = {
                t2(sc_.attn_out, DType::BF16, kDim, T),
                t2(sc_.attn_out, DType::BF16, kDim, T),
                t3(sc_.h, DType::BF16, kDim, 4, T),
                t2(sc_.hc_post, DType::F32, 4, T),
                t2(sc_.hc_comb, DType::F32, 16, T),
                t3(sc_.h, DType::BF16, kDim, 4, T),
            };
            const uint32_t s_hp[1] = {0u};
            sob.add_tpc(pl, k_.hc_post, t_hp, s_hp, uint32_t(40 * T));
        }
    }

    // 6. HC FFN mixes + Sinkhorn + hc_pre (reads pre_mix_b, writes pre_mix_a) + ffn_norm
    const bool p4_fused_ffn = !is_prefill && T == 1 && use_hbm_fp8_dense_ && use_p4_fused_path_ &&
                              include_moe && (mme_gate_t6_.signal_count > 0);
    if (p4_fused_ffn) {
        const int sob_hp = sob.last_sob;
        const uint32_t cred_hp = sob.last_credits;
        const int e_loc = ep_local_experts();
        const int e_start = ep_e_start_default();
        const uint32_t s_eps_fn[1] = {f32_bits(kNormEps)};
        DirectTpcTensor t_fn[4] = {
            t3(sc_.h, DType::BF16, kDim, 4, 1),
            t2(sc_.pre_mix_b, DType::F32, 4, 1),
            t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, 1),
        };
        sob.add_tpc(pl, k_.final_norm, t_fn, s_eps_fn, 1u);
        const int sob_fxn = sob.last_sob;
        const uint32_t cred_fxn = sob.last_credits;

        const int sob_gw = sob.next_sob++;
        uint32_t cred_gw = 0u;
        cred_gw += sob.add_mme_into(pl, mme_gate_t6_, sc_.x_norm, shared_w_->addr(lp + ".gate.w"),
                                    sc_.gate_logits, sob_fxn, cred_fxn, sob_gw);

        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, 1),
            t2(shared_w_->addr(lp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 24, 1),
        };
        cred_gw += sob.add_tpc_into(pl, k_.hc_mix_proj, t_mp, s_eps_fn, 24u, sob_hp, cred_hp, sob_gw);

        const int sob_rg = sob.next_sob++;
        uint32_t cred_rg = 0u;
        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), uint32_t(e_start), uint32_t(e_loc)};
        if (is_prefill && dyn_chunk_has_vl_ && bias_vl_buf_) {
            if (ep4_eplb_active_) {
                DirectTpcTensor t_rg[8] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, 1),
                    t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                    t1(bias_vl_addr(l), DType::F32, kNumExperts),
                    t1(vl_mask_addr(), DType::I32, 1),
                    t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                    t2(sc_.idx_local, DType::I32, kTopK, 1),
                    t2(sc_.top_w, DType::F32, kTopK, 1),
                    t2(sc_.idx_glob, DType::I32, kTopK, 1),
                };
                cred_rg += sob.add_tpc_into(pl, k_.route_gate_eplb_vl, t_rg, s_rg, 1u, sob_gw, cred_gw, sob_rg);
            } else {
                DirectTpcTensor t_rg[7] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, 1),
                    t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                    t1(bias_vl_addr(l), DType::F32, kNumExperts),
                    t1(vl_mask_addr(), DType::I32, 1),
                    t2(sc_.idx_local, DType::I32, kTopK, 1),
                    t2(sc_.top_w, DType::F32, kTopK, 1),
                    t2(sc_.idx_glob, DType::I32, kTopK, 1),
                };
                cred_rg += sob.add_tpc_into(pl, k_.route_gate_vl, t_rg, s_rg, 1u, sob_gw, cred_gw, sob_rg);
            }
        } else if (ep4_eplb_active_) {
            DirectTpcTensor t_rg[6] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, 1),
                t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, 1),
                t2(sc_.top_w, DType::F32, kTopK, 1),
                t2(sc_.idx_glob, DType::I32, kTopK, 1),
            };
            cred_rg += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, 1u, sob_gw, cred_gw, sob_rg);
        } else {
            DirectTpcTensor t_rg[5] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, 1),
                t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, 1),
                t2(sc_.top_w, DType::F32, kTopK, 1),
                t2(sc_.idx_glob, DType::I32, kTopK, 1),
            };
            cred_rg += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, 1u, sob_gw, cred_gw, sob_rg);
        }

        DirectTpcTensor t_sko[6] = {
            t2(sc_.hc_mixes, DType::F32, 24, 1),
            t1(shared_w_->addr(lp + ".hc_ffn.scale"), DType::F32, 3),
            t1(shared_w_->addr(lp + ".hc_ffn.base"), DType::F32, 24),
            t2(sc_.pre_mix_a, DType::F32, 4, 1),
            t2(sc_.hc_post, DType::F32, 4, 1),
            t2(sc_.hc_comb, DType::F32, 16, 1),
        };
        const uint32_t s_sko[2] = {f32_bits(kHcEps), 20u};
        cred_rg += sob.add_tpc_into(pl, k_.hc_sinkhorn_only, t_sko, s_sko, 1u, -1, 0u, sob_rg);
        sob.last_sob = sob_rg;
        sob.last_credits = cred_rg;
    } else {
        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, T),
            t2(shared_w_->addr(lp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 24, T),
        };
        const uint32_t s_mp[1] = {f32_bits(kNormEps)};
        sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, uint32_t(24 * ((T + 5) / 6)));

        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, T),
            t2(sc_.pre_mix_b, DType::F32, 4, T),
            t2(sc_.hc_mixes, DType::F32, 24, T),
            t1(shared_w_->addr(lp + ".hc_ffn.scale"), DType::F32, 3),
            t1(shared_w_->addr(lp + ".hc_ffn.base"), DType::F32, 24),
            t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, T),
            t2(sc_.pre_mix_a, DType::F32, 4, T),  // ffn_pre -> pre_mix_a for next layer!
            t2(sc_.hc_post, DType::F32, 4, T),
            t2(sc_.hc_comb, DType::F32, 16, T),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, uint32_t(T), /*is_final=*/!include_moe);
    }

    if (!include_moe) return;

    // 7. MoE Router + Local EP Routed MXFP4 Experts -> y_moe_part (ready for HCL AllReduce!)
    {
        const int e_loc = ep_local_experts();
        const int e_start = ep_e_start_default();

        if (!p4_fused_ffn) {
        // gate logits: [T, 5120] x [384, 5120]^T -> f32 [T, 384] (Direct MME d_gate_t6 14us vs 24us TPC at T=1!)
        if (!is_prefill && T == 1 && mme_gate_t6_.signal_count > 0) {
            sob.add_mme(pl, mme_gate_t6_, sc_.x_norm, shared_w_->addr(lp + ".gate.w"), sc_.gate_logits);
        } else {
            DirectTpcTensor t_gt[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, T),
                t2(shared_w_->addr(lp + ".gate.w"), DType::BF16, kDim, kNumExperts),
                t2(sc_.gate_logits, DType::F32, kNumExperts, T),
            };
            const uint32_t s_one[1] = {f32_bits(1.0f)};
            sob.add_tpc(pl, k_.bf16_gemv_f32, t_gt, s_one, uint32_t(kNumExperts * T));
        }

        // route_gate: sqrt(softplus) + bias -> top-6 + EP/EPLB local filter
        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), uint32_t(e_start), uint32_t(e_loc)};
        if (is_prefill && dyn_chunk_has_vl_ && bias_vl_buf_) {
            if (ep4_eplb_active_) {
                DirectTpcTensor t_rg[8] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, T),
                    t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                    t1(bias_vl_addr(l), DType::F32, kNumExperts),
                    t1(vl_mask_addr(), DType::I32, T),
                    t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                    t2(sc_.idx_local, DType::I32, kTopK, T),
                    t2(sc_.top_w, DType::F32, kTopK, T),
                    t2(sc_.idx_glob, DType::I32, kTopK, T),
                };
                sob.add_tpc(pl, k_.route_gate_eplb_vl, t_rg, s_rg, uint32_t(T));
            } else {
                DirectTpcTensor t_rg[7] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, T),
                    t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                    t1(bias_vl_addr(l), DType::F32, kNumExperts),
                    t1(vl_mask_addr(), DType::I32, T),
                    t2(sc_.idx_local, DType::I32, kTopK, T),
                    t2(sc_.top_w, DType::F32, kTopK, T),
                    t2(sc_.idx_glob, DType::I32, kTopK, T),
                };
                sob.add_tpc(pl, k_.route_gate_vl, t_rg, s_rg, uint32_t(T));
            }
        } else if (ep4_eplb_active_) {
            DirectTpcTensor t_rg[6] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, T),
                t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, T),
                t2(sc_.top_w, DType::F32, kTopK, T),
                t2(sc_.idx_glob, DType::I32, kTopK, T),
            };
            sob.add_tpc(pl, k_.route_gate_eplb, t_rg, s_rg, uint32_t(T));
        } else {
            DirectTpcTensor t_rg[5] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, T),
                t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, T),
                t2(sc_.top_w, DType::F32, kTopK, T),
                t2(sc_.idx_glob, DType::I32, kTopK, T),
            };
            sob.add_tpc(pl, k_.route_gate, t_rg, s_rg, uint32_t(T));
        }
        }

        // Routed Gate+Up + Clamped SwiGLU * top_w & Down -> y_moe_part (lossless FP8_152 on EP8, promoted PC FP8_143 or MXFP4 on EP4!)
        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
        const uint32_t F_loc = moe_inter_dim();
        const uint32_t F_act = (F_loc + 127u) & ~127u;  // 256B-aligned stride in sc_.moe_act (0 cross-TPC cacheline race!)
        const uint32_t ng_up = (2u * F_loc + 255u) / 256u;
        const uint32_t up_grid = 24u * ((ng_up * uint32_t(kTopK) * uint32_t(T) + 23u) / 24u);
        const uint64_t y_dst = (cfg_.world_size > 1) ? sc_.y_moe_part : sc_.y_moe_sum;
        const bool f32_moe_out = use_hcl_fp32_ && (cfg_.world_size > 1);
        const DType y_dst_dt = f32_moe_out ? DType::F32 : DType::BF16;
        const uint32_t s_f32[1] = {f32_moe_out ? 1u : 0u};
        if (use_tp_w13_tb() && fp8_w13_addr_[l] != 0 && use_moe_fp8_143_) {
            if (layer_uses_wht64(l)) {
                throw std::logic_error("dsv41: fail-closed: f8_moe_up_tp does not support WHT rotation");
            }
            DirectTpcTensor t_up[6] = {
                t2(sc_.x_norm, DType::BF16, kDim, T),
                t2(sc_.idx_local, DType::I32, kTopK, T),
                t2(sc_.top_w, DType::F32, kTopK, T),
                t3(fp8_w13_addr_[l], DType::U8, kDim, 2u * F_loc, e_loc),
                t2(w13_c_scale_addr_[l], DType::BF16, 2u * F_loc, e_loc),
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, T),
            };
            sob.add_tpc(pl, k_.f8_moe_up_tp, t_up, s_lim, (F_act / 128u) * uint32_t(kTopK) * uint32_t(T));

            DirectTpcTensor t_dn[5] = {
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, T),
                t2(sc_.idx_local, DType::I32, kTopK, T),
                t3(fp8_w2_addr_[l], DType::U8, kDim, F_loc, e_loc),
                t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
                t2(y_dst, y_dst_dt, kDim, T),
            };
            sob.add_tpc(pl, k_.f8_moe_dn, t_dn, s_f32, uint32_t(20 * T), /*is_final=*/true);
        } else if (fp8_w13_addr_[l] != 0 && use_moe_fp8_143_) {
            DirectTpcTensor t_up[6] = {
                t2(sc_.x_norm, DType::BF16, kDim, T),
                t2(sc_.idx_local, DType::I32, kTopK, T),
                t2(sc_.top_w, DType::F32, kTopK, T),
                t3(fp8_w13_addr_[l], DType::U8, 2u * F_loc, kDim, e_loc),
                t2(w13_c_scale_addr_[l], DType::BF16, 2u * F_loc, e_loc),
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, T),
            };
            if (layer_wht_rot(l) == WhtRotBlockSize::Wht32) {
                throw std::logic_error("dsv41: fail-closed: f8_moe_up does not support WHT-32 (rot=2)");
            }
            const uint32_t s_lim_l[1] = {f32_bits(layer_uses_wht64(l) ? -kSwigluLimit : kSwigluLimit)};
            sob.add_tpc(pl, k_.f8_moe_up, t_up, s_lim_l, up_grid);

            DirectTpcTensor t_dn[5] = {
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, T),
                t2(sc_.idx_local, DType::I32, kTopK, T),
                t3(fp8_w2_addr_[l], DType::U8, kDim, F_loc, e_loc),
                t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
                t2(y_dst, y_dst_dt, kDim, T),
            };
            sob.add_tpc(pl, k_.f8_moe_dn, t_dn, s_f32, uint32_t(20 * T), /*is_final=*/true);
        } else if (fp8_w13_addr_[l] != 0) {
            DirectTpcTensor t_up[5] = {
                t2(sc_.x_norm, DType::BF16, kDim, T),
                t2(sc_.idx_local, DType::I32, kTopK, T),
                t2(sc_.top_w, DType::F32, kTopK, T),
                t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, e_loc),
                t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, T),
            };
            sob.add_tpc(pl, k_.h8_moe_up, t_up, s_lim, up_grid);

            DirectTpcTensor t_dn[4] = {
                t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, T),
                t2(sc_.idx_local, DType::I32, kTopK, T),
                t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, e_loc),
                t2(y_dst, y_dst_dt, kDim, T),
            };
            sob.add_tpc(pl, k_.h8_moe_dn, t_dn, s_f32, uint32_t(20 * T), /*is_final=*/true);
        } else {
            DirectTpcTensor t_up[6] = {
                t2(sc_.x_norm, DType::BF16, kDim, T),
                t2(sc_.idx_local, DType::I32, kTopK, T),
                t2(sc_.top_w, DType::F32, kTopK, T),
                t3(expert_w_->addr(lp + ".moe.w13.w"), DType::U8, 2u * F_loc, kDim / 2, e_loc),
                t3(expert_w_->addr(lp + ".moe.w13.s"), DType::U8, 2u * F_loc, kDim / 32, e_loc),
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, T),
            };
            sob.add_tpc(pl, k_.mxfp4_moe_up, t_up, s_lim, up_grid);

            DirectTpcTensor t_dn[5] = {
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, T),
                t2(sc_.idx_local, DType::I32, kTopK, T),
                t3(expert_w_->addr(lp + ".moe.w2.w"), DType::U8, kDim, F_loc / 2, e_loc),
                t3(expert_w_->addr(lp + ".moe.w2.s"), DType::U8, kDim, F_loc / 32, e_loc),
                t2(y_dst, y_dst_dt, kDim, T),
            };
            sob.add_tpc(pl, k_.mxfp4_moe_dn, t_dn, s_f32, uint32_t(20 * T), /*is_final=*/true);
        }
    }
}

void Dsv41Engine::emit_layer_post_attn(DirectPlan& pl, int l, int T, bool ag_reduce, bool include_moe,
                                       int ag_w_override, bool f32_moe_out) {
    const std::string lp = "l" + std::to_string(l);
    const uint32_t UT = uint32_t(T);
    const uint32_t tb4 = uint32_t((T + 3) / 4);
    const bool use_bm = (T >= 2);
    const uint64_t gemm_k = use_bm ? k_.mxfp8_gemm_b : k_.mxfp8_gemv;
    const uint32_t gemm_m = use_bm ? tb4 : UT;
    SobTracker sob;

    // 1. HC post (attn): sc_.attn_out ([5120, T, W] if ag_reduce else [5120, T]) -> updates sc_.h
    {
        const bool do_ag = ag_reduce && (cfg_.world_size > 1);
        const uint32_t ag_w = (ag_w_override > 0) ? uint32_t(ag_w_override) : uint32_t(cfg_.world_size);
        DirectTpcTensor t_sub = do_ag ? t3(sc_.attn_out, DType::BF16, kDim, UT, ag_w)
                                      : t2(sc_.attn_out, DType::BF16, kDim, UT);
        DirectTpcTensor t_hp[6] = {
            t_sub,
            t2(sc_.attn_out, DType::BF16, kDim, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
        };
        const uint32_t s_hp[1] = {do_ag ? 4u : 0u};
        sob.add_tpc(pl, k_.hc_post, t_hp, s_hp, 40u * UT);
    }

    // 2. HC FFN mixes + Sinkhorn + hc_pre + ffn_norm (+ fused gate/route for T=1 FP8)
    const bool p4_fused_ffn = (T == 1) && use_hbm_bf16_dense_ && (use_hbm_fp8_dense_ || use_tp4_dense_) &&
                              use_p4_fused_path_ && include_moe && (mme_gate_t6_.signal_count > 0);
    if (p4_fused_ffn) {
        const int sob_hp = sob.last_sob;
        const uint32_t cred_hp = sob.last_credits;
        const int e_loc = ep_local_experts();
        const int e_start = ep_e_start_default();
        const uint32_t s_eps_fn[1] = {f32_bits(kNormEps)};
        DirectTpcTensor t_fn[4] = {
            t3(sc_.h, DType::BF16, kDim, 4, 1),
            t2(sc_.pre_mix_b, DType::F32, 4, 1),
            t1(laddr_[l].ffn_norm, DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, 1),
        };
        sob.add_tpc(pl, k_.final_norm, t_fn, s_eps_fn, 1u);
        const int sob_fxn = sob.last_sob;
        const uint32_t cred_fxn = sob.last_credits;

        const int sob_gw = sob.next_sob++;
        uint32_t cred_gw = 0u;
        cred_gw += sob.add_mme_into(pl, mme_gate_t6_, sc_.x_norm, laddr_[l].gate_w,
                                    sc_.gate_logits, sob_fxn, cred_fxn, sob_gw);

        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, 1),
            t2(laddr_[l].hc_ffn_fn, DType::F32, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 24, 1),
        };
        cred_gw += sob.add_tpc_into(pl, k_.hc_mix_proj, t_mp, s_eps_fn, 24u, sob_hp, cred_hp, sob_gw);

        const int sob_rg = sob.next_sob++;
        uint32_t cred_rg = 0u;
        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), uint32_t(e_start), uint32_t(e_loc)};
        if (dyn_chunk_has_vl_ && bias_vl_buf_) {
            if (ep4_eplb_active_) {
                DirectTpcTensor t_rg[8] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, 1),
                    t1(laddr_[l].gate_bias, DType::F32, kNumExperts),
                    t1(bias_vl_addr(l), DType::F32, kNumExperts),
                    t1(vl_mask_addr(), DType::I32, 1),
                    t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                    t2(sc_.idx_local, DType::I32, kTopK, 1),
                    t2(sc_.top_w, DType::F32, kTopK, 1),
                    t2(sc_.idx_glob, DType::I32, kTopK, 1),
                };
                cred_rg += sob.add_tpc_into(pl, k_.route_gate_eplb_vl, t_rg, s_rg, 1u, sob_gw, cred_gw, sob_rg);
            } else {
                DirectTpcTensor t_rg[7] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, 1),
                    t1(laddr_[l].gate_bias, DType::F32, kNumExperts),
                    t1(bias_vl_addr(l), DType::F32, kNumExperts),
                    t1(vl_mask_addr(), DType::I32, 1),
                    t2(sc_.idx_local, DType::I32, kTopK, 1),
                    t2(sc_.top_w, DType::F32, kTopK, 1),
                    t2(sc_.idx_glob, DType::I32, kTopK, 1),
                };
                cred_rg += sob.add_tpc_into(pl, k_.route_gate_vl, t_rg, s_rg, 1u, sob_gw, cred_gw, sob_rg);
            }
        } else if (ep4_eplb_active_) {
            DirectTpcTensor t_rg[6] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, 1),
                t1(laddr_[l].gate_bias, DType::F32, kNumExperts),
                t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, 1),
                t2(sc_.top_w, DType::F32, kTopK, 1),
                t2(sc_.idx_glob, DType::I32, kTopK, 1),
            };
            cred_rg += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, 1u, sob_gw, cred_gw, sob_rg);
        } else {
            DirectTpcTensor t_rg[5] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, 1),
                t1(laddr_[l].gate_bias, DType::F32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, 1),
                t2(sc_.top_w, DType::F32, kTopK, 1),
                t2(sc_.idx_glob, DType::I32, kTopK, 1),
            };
            cred_rg += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, 1u, sob_gw, cred_gw, sob_rg);
        }

        DirectTpcTensor t_sko[6] = {
            t2(sc_.hc_mixes, DType::F32, 24, 1),
            t1(laddr_[l].hc_ffn_scale, DType::F32, 3),
            t1(laddr_[l].hc_ffn_base, DType::F32, 24),
            t2(sc_.pre_mix_a, DType::F32, 4, 1),
            t2(sc_.hc_post, DType::F32, 4, 1),
            t2(sc_.hc_comb, DType::F32, 16, 1),
        };
        const uint32_t s_sko[2] = {f32_bits(kHcEps), 20u};
        cred_rg += sob.add_tpc_into(pl, k_.hc_sinkhorn_only, t_sko, s_sko, 1u, -1, 0u, sob_rg);
        sob.last_sob = sob_rg;
        sob.last_credits = cred_rg;
    } else {
        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, UT),
            t2(laddr_[l].hc_ffn_fn, DType::F32, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 24, UT),
        };
        const uint32_t s_mp[1] = {f32_bits(kNormEps)};
        sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, uint32_t(24 * ((T + 5) / 6)));

        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t2(sc_.hc_mixes, DType::F32, 24, UT),
            t1(laddr_[l].hc_ffn_scale, DType::F32, 3),
            t1(laddr_[l].hc_ffn_base, DType::F32, 24),
            t1(laddr_[l].ffn_norm, DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, /*is_final=*/!include_moe);
    }

    if (!include_moe) return;

    // 3. Routed MoE -> y_moe_part (natural BF16)
    {
        const int e_loc = ep_local_experts();
        const int e_start = ep_e_start_default();
        if (!p4_fused_ffn) {
            if (T == 1 && mme_gate_t6_.signal_count > 0) {
                sob.add_mme(pl, mme_gate_t6_, sc_.x_norm, laddr_[l].gate_w, sc_.gate_logits);
            } else {
                DirectTpcTensor t_gt[3] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(laddr_[l].gate_w, DType::BF16, kDim, kNumExperts),
                    t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                };
                const uint32_t s_one[1] = {f32_bits(1.0f)};
                sob.add_tpc(pl, (T >= 4) ? k_.bf16_gemm4 : k_.bf16_gemv_f32, t_gt, s_one,
                            (T >= 4) ? (uint32_t(kNumExperts) * tb4) : (uint32_t(kNumExperts) * UT));
            }
            const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), uint32_t(e_start), uint32_t(e_loc)};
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
                    sob.add_tpc(pl, k_.route_gate_eplb_vl, t_rg, s_rg, UT);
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
                    sob.add_tpc(pl, k_.route_gate_vl, t_rg, s_rg, UT);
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
                sob.add_tpc(pl, k_.route_gate_eplb, t_rg, s_rg, UT);
            } else {
                DirectTpcTensor t_rg[5] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                    t1(laddr_[l].gate_bias, DType::F32, kNumExperts),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t2(sc_.top_w, DType::F32, kTopK, UT),
                    t2(sc_.idx_glob, DType::I32, kTopK, UT),
                };
                sob.add_tpc(pl, k_.route_gate, t_rg, s_rg, UT);
            }
        }

        const bool do_tp4_sh = !(is_dp2_tp4() && dp_rank_ == 1);
        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
        const uint32_t F_loc = moe_inter_dim();
        const uint32_t F_act = (F_loc + 127u) & ~127u;  // 256B-aligned stride in sc_.moe_act (0 cross-TPC cacheline race!)
        const uint32_t ng_up = (2u * F_loc + 255u) / 256u;
        const uint32_t up_grid = 24u * ((ng_up * uint32_t(kTopK) * UT + 23u) / 24u);
        const uint64_t y_dst = sc_.y_moe_part;
        const DType y_dst_dt = f32_moe_out ? DType::F32 : DType::BF16;
        const uint32_t s_f32[1] = {f32_moe_out ? 1u : 0u};
        if (use_tp_w13_tb() && fp8_w13_addr_[l] != 0 && use_moe_fp8_143_) {
            if (layer_uses_wht64(l)) {
                throw std::logic_error("dsv41: fail-closed: f8_moe_up_tp does not support WHT rotation");
            }
            DirectTpcTensor t_up[6] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t3(fp8_w13_addr_[l], DType::U8, kDim, 2u * F_loc, e_loc),
                t2(w13_c_scale_addr_[l], DType::BF16, 2u * F_loc, e_loc),
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, UT),
            };
            sob.add_tpc(pl, k_.f8_moe_up_tp, t_up, s_lim, (F_act / 128u) * uint32_t(kTopK) * UT);

            DirectTpcTensor t_dn[5] = {
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t3(fp8_w2_addr_[l], DType::U8, kDim, F_loc, e_loc),
                t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
                t2(y_dst, y_dst_dt, kDim, UT),
            };
            sob.add_tpc(pl, k_.f8_moe_dn, t_dn, s_f32, 20u * UT, /*is_final=*/!do_tp4_sh);
        } else if (fp8_w13_addr_[l] != 0 && use_moe_fp8_143_) {
            DirectTpcTensor t_up[6] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t3(fp8_w13_addr_[l], DType::U8, 2u * F_loc, kDim, e_loc),
                t2(w13_c_scale_addr_[l], DType::BF16, 2u * F_loc, e_loc),
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, UT),
            };
            if (layer_wht_rot(l) == WhtRotBlockSize::Wht32) {
                throw std::logic_error("dsv41: fail-closed: f8_moe_up does not support WHT-32 (rot=2)");
            }
            const uint32_t s_lim_l[1] = {f32_bits(layer_uses_wht64(l) ? -kSwigluLimit : kSwigluLimit)};
            sob.add_tpc(pl, k_.f8_moe_up, t_up, s_lim_l, up_grid);

            DirectTpcTensor t_dn[5] = {
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t3(fp8_w2_addr_[l], DType::U8, kDim, F_loc, e_loc),
                t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
                t2(y_dst, y_dst_dt, kDim, UT),
            };
            sob.add_tpc(pl, k_.f8_moe_dn, t_dn, s_f32, 20u * UT, /*is_final=*/!do_tp4_sh);
        } else if (fp8_w13_addr_[l] != 0) {
            DirectTpcTensor t_up[5] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, e_loc),
                t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
            };
            sob.add_tpc(pl, k_.h8_moe_up, t_up, s_lim, up_grid);

            DirectTpcTensor t_dn[4] = {
                t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, e_loc),
                t2(y_dst, y_dst_dt, kDim, UT),
            };
            sob.add_tpc(pl, k_.h8_moe_dn, t_dn, s_f32, 20u * UT, /*is_final=*/!do_tp4_sh);
        } else {
            DirectTpcTensor t_up[6] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t3(expert_w_->addr(lp + ".moe.w13.w"), DType::U8, 2u * F_loc, kDim / 2, e_loc),
                t3(expert_w_->addr(lp + ".moe.w13.s"), DType::U8, 2u * F_loc, kDim / 32, e_loc),
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, UT),
            };
            sob.add_tpc(pl, k_.mxfp4_moe_up, t_up, s_lim, up_grid);

            DirectTpcTensor t_dn[5] = {
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t3(expert_w_->addr(lp + ".moe.w2.w"), DType::U8, kDim, F_loc / 2, e_loc),
                t3(expert_w_->addr(lp + ".moe.w2.s"), DType::U8, kDim, F_loc / 32, e_loc),
                t2(y_dst, y_dst_dt, kDim, UT),
            };
            sob.add_tpc(pl, k_.mxfp4_moe_dn, t_dn, s_f32, 20u * UT, /*is_final=*/!do_tp4_sh);
        }
        if (!do_tp4_sh) return;
    }

    // 4. TP4 Sharded Shared Expert + Accumulate s_out into y_moe_part BEFORE FFN HCL!
    const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
    const uint32_t Sh_in  = uint32_t(tp4_sh_inter());
    const DenseF8Mmes& g_sh13 = use_tp4_dense_ ? f8_sh13_tp4_ : f8_sh13_;
    const DenseF8Mmes& g_sh2  = use_tp4_dense_ ? f8_sh2_tp4_  : f8_sh2_;
    bool raw_f8_sout = false;
    const bool hilo_sh = layer_sh_hilo(l, T);
    if (use_fp8_shared_expert_) {
        if (is_exact_sh_mme_t(T)) {
            const uint32_t hm = hilo_sh ? 2u : 1u;
            const uint32_t sw_flags = (hilo_sh ? 1u : 0u) | (use_fp8_sh2_ ? 0u : 2u);
            DirectTpcTensor t_q[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_ffn_f8, DType::U8, kDim, hm * UT),
                t2(sc_.sh_x_scale, DType::F32, 64u, UT),
            };
            sob.add_tpc(pl, hilo_sh ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_q, {}, UT);
            sob.add_mme(pl, pick_ver_f8_sh(g_sh13, T, hilo_sh), sc_.x_ffn_f8, bf16_sh13_addr_[l], sc_.sh_y);
            DirectTpcTensor t_sw[5] = {
                t2(sc_.sh_y, DType::BF16, Sh_w13, hm * UT),
                t1(f8_sh13_scale_addr_[l], DType::F32, Sh_w13),
                t2(sc_.sh_x_scale, DType::F32, 64u, UT),
                use_fp8_sh2_ ? t2(sc_.sh_act_f8, DType::U8, Sh_in, hm * UT)
                             : t2(sc_.sh_act, DType::BF16, Sh_in, UT),
                t2(sc_.sh_act_scale, DType::F32, 64u, UT),
            };
            const uint32_t s_sw[2] = {f32_bits(kSwigluLimit), sw_flags};
            sob.add_tpc(pl, k_.sh_swiglu_f8, t_sw, s_sw, UT);
            if (use_fp8_sh2_) {
                sob.add_mme(pl, pick_ver_f8_sh(g_sh2, T, hilo_sh), sc_.sh_act_f8, bf16_sh2_addr_[l], sc_.s_out);
                raw_f8_sout = true;
            } else if (const MmeTemplate* t_s2 = pick_bf16_sh2_mme(T)) {
                sob.add_mme(pl, *t_s2, sc_.sh_act, bf16_sh2_addr_[l], sc_.s_out);
            } else {
                DirectTpcTensor t_s2_tpc[3] = {
                    t3(sc_.sh_act, DType::BF16, Sh_in, 1, UT),
                    t3(bf16_sh2_addr_[l], DType::BF16, kDim, Sh_in, 1),
                    t3(sc_.s_out, DType::BF16, kDim, 1, UT),
                };
                sob.add_tpc(pl, k_.bf16_col_gemm, t_s2_tpc, {}, 40u * tb4);
            }
        } else {
            const uint32_t s_inv[1] = {f32_bits(0.0625f)};
            DirectTpcTensor t_s13[4] = {
                t3(sc_.x_norm, DType::BF16, kDim, 1, UT),
                t3(bf16_sh13_addr_[l], DType::U8, Sh_w13, kDim, 1),
                t2(f8_sh13_scale_addr_[l], DType::F32, Sh_w13, 1),
                t3(sc_.sh_y, DType::BF16, Sh_w13, 1, UT),
            };
            sob.add_tpc(pl, k_.f8_col_gemm, t_s13, s_inv, (Sh_w13 / 256u) * tb4);
            DirectTpcTensor t_sw[2] = {
                t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                t2(sc_.sh_act, DType::BF16, Sh_in, UT),
            };
            const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
            sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
            if (use_fp8_sh2_) {
                DirectTpcTensor t_s2[4] = {
                    t3(sc_.sh_act, DType::BF16, Sh_in, 1, UT),
                    t3(bf16_sh2_addr_[l], DType::U8, kDim, Sh_in, 1),
                    t2(f8_sh2_scale_addr_[l], DType::F32, kDim, 1),
                    t3(sc_.s_out, DType::BF16, kDim, 1, UT),
                };
                sob.add_tpc(pl, k_.f8_col_gemm, t_s2, s_inv, 20u * tb4);
            } else {
                DirectTpcTensor t_s2[3] = {
                    t3(sc_.sh_act, DType::BF16, Sh_in, 1, UT),
                    t3(bf16_sh2_addr_[l], DType::BF16, kDim, Sh_in, 1),
                    t3(sc_.s_out, DType::BF16, kDim, 1, UT),
                };
                sob.add_tpc(pl, k_.bf16_col_gemm, t_s2, {}, 40u * tb4);
            }
        }
    } else if (use_hbm_bf16_dense_ && (T <= 16 || dedup_shared_hbm_)) {
        const MmeTemplate* t_s13 = nullptr;
        if (use_tp4_dense_) {
            t_s13 = (T <= 4) ? &mme_sh13_tp4_t4_ : ((T <= 8) ? &mme_sh13_tp4_t8_ : ((T <= 16) ? &mme_sh13_tp4_t16_ : nullptr));
        } else {
            t_s13 = (T <= 4) ? &mme_sh13_t4_ : ((T <= 8) ? &mme_sh13_t8_ : ((T <= 16) ? &mme_sh13_t16_ : nullptr));
        }
        const MmeTemplate* t_s2 = pick_bf16_sh2_mme(T);
        if (t_s13 && t_s13->signal_count > 0 && t_s2 && t_s2->signal_count > 0) {
            sob.add_mme(pl, *t_s13, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y);
            DirectTpcTensor t_sw[2] = {
                t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                t2(sc_.sh_act, DType::BF16, Sh_in, UT),
            };
            const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
            sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
            sob.add_mme(pl, *t_s2, sc_.sh_act, bf16_sh2_addr_[l], sc_.s_out);
        } else {
            DirectTpcTensor t_s13_t[3] = {
                t3(sc_.x_norm, DType::BF16, kDim, 1, UT),
                t3(bf16_sh13_addr_[l], DType::BF16, Sh_w13, kDim, 1),
                t3(sc_.sh_y, DType::BF16, Sh_w13, 1, UT),
            };
            sob.add_tpc(pl, k_.bf16_col_gemm, t_s13_t, {}, (Sh_w13 / 128u) * tb4);
            DirectTpcTensor t_sw[2] = {
                t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                t2(sc_.sh_act, DType::BF16, Sh_in, UT),
            };
            const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
            sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
            DirectTpcTensor t_s2_t[3] = {
                t3(sc_.sh_act, DType::BF16, Sh_in, 1, UT),
                t3(bf16_sh2_addr_[l], DType::BF16, kDim, Sh_in, 1),
                t3(sc_.s_out, DType::BF16, kDim, 1, UT),
            };
            sob.add_tpc(pl, k_.bf16_col_gemm, t_s2_t, {}, 40u * tb4);
        }
    } else {
        DirectTpcTensor t_sw13[4] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(shared_w_->addr(lp + ".shared.w13.w"), DType::U8, Sh_w13, kDim),
            t2(shared_w_->addr(lp + ".shared.w13.s"), DType::U8, Sh_w13, kDim / 32),
            t2(sc_.sh_act, DType::BF16, Sh_in, UT),
        };
        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
        sob.add_tpc(pl, use_bm ? k_.mxfp8_swiglu_b : k_.mxfp8_swiglu, t_sw13, s_lim,
                    use_bm ? ((Sh_in / 128u) * tb4) : ((Sh_in / 128u) * UT));
        DirectTpcTensor t_sw2[4] = {
            t3(sc_.sh_act, DType::BF16, Sh_in, 1, UT),
            t3(shared_w_->addr(lp + ".shared.w2.w"), DType::U8, kDim, Sh_in, 1),
            t3(shared_w_->addr(lp + ".shared.w2.s"), DType::U8, kDim, Sh_in / 32, 1),
            t3(sc_.s_out, DType::BF16, kDim, 1, UT),
        };
        sob.add_tpc(pl, gemm_k, t_sw2, {}, 20u * gemm_m);
    }

    const uint32_t wr_flags = (raw_f8_sout ? (2u | (hilo_sh ? 1u : 0u)) : 4u) | (f32_moe_out ? 8u : 0u);
    const uint32_t sout_rows = (raw_f8_sout && hilo_sh) ? (2u * UT) : UT;
    DirectTpcTensor t_wr[4] = {
        t2(sc_.s_out, DType::BF16, kDim, sout_rows),
        t1(raw_f8_sout ? f8_sh2_scale_addr_[l] : laddr_[l].ffn_norm, DType::F32, kDim),
        t2(sc_.sh_act_scale, DType::F32, 64u, UT),
        t2(sc_.y_moe_part, f32_moe_out ? DType::F32 : DType::BF16, kDim, UT),
    };
    const uint32_t s_wr[1] = {wr_flags};
    sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u * UT, /*is_final=*/true);
}

void Dsv41Engine::emit_layer_dp_pre_attn(DirectPlan& pl, int l, int B, bool emit_r2_latent, int idx_split) {
    if (B == 1) {
        // B_local == 1 (C8 on 8 cards): exact C1 ultra-fast Split-K + short-ctx SRAM MME attention path, stopping right after ffn_norm!
        emit_layer_pre_moe(pl, l, 1, /*is_prefill=*/false, emit_r2_latent, 0, /*include_moe=*/false, /*kv_slot=*/0,
                           /*use_mme_attn_lc=*/false, /*idx_split=*/idx_split, /*short_ctx_mme=*/use_hbm_bf16_dense_);
        return;
    }

    // B_local >= 2 (C16/C32/C64): multi-slot KV cache [512, cap, B], per-stream pos_buf[B], BM=4 MXFP8 weight reuse!
    const std::string lp = "l" + std::to_string(l);
    const int ratio = Dsv41KvCache::compress_ratio(l);
    const int kv_src = Dsv41KvCache::kv_src_slot(l);
    const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
    const bool is_idx_src = Dsv41KvCache::is_index_source(l);
    const uint32_t qm_win = cfg_.kv_quant_sim ? 1u : 0u;
    const uint32_t qm_cmp = cfg_.kv_quant_sim ? 2u : 0u;
    const uint32_t qm_idx = cfg_.kv_quant_sim ? 3u : 0u;
    const uint64_t cos_addr = (ratio > 0) ? rope_.cos_cmp->address() : rope_.cos_win->address();
    const uint64_t sin_addr = (ratio > 0) ? rope_.sin_cmp->address() : rope_.sin_win->address();
    const uint32_t tb4 = uint32_t((B + 3) / 4);
    const uint32_t UB = uint32_t(B);
    const uint32_t H_loc = uint32_t(tp4_heads());
    const uint32_t G_loc = uint32_t(tp4_woa_grps());
    const uint32_t Wqb_N = uint32_t(use_tp4_dense_ ? 8192 : 32768);
    const uint32_t Wob_K = uint32_t(use_tp4_dense_ ? 2048 : 8192);
    const DenseF8Mmes& g_wqb = use_tp4_dense_ ? f8_wqb_tp4_ : f8_wqb_;
    const DenseF8Mmes& g_wob = use_tp4_dense_ ? f8_wob_tp4_ : f8_wob_;
    auto pick_dp_f8 = [&](const DenseF8Mmes& g, bool h) -> const MmeTemplate& {
        if (h) {
            return (B == 1) ? g.t2 : ((B == 2) ? g.t4 : ((B == 4) ? g.t8 : ((B == 8) ? g.t16 : g.t32)));
        }
        return (B == 1) ? g.t1 : ((B <= 4) ? g.t4 : ((B == 8) ? g.t8 : g.t16));
    };

    SobTracker sob;

    if (idx_split != 4) {
    // 1. Optional Engram (layers 1 & 14) with 4x weight reuse!
    if (l == 1 || l == 14) {
        const int eng_i = (l == 1) ? 0 : 1;
        const uint64_t emb_addr = (l == 1) ? sc_.engram_emb_l1 : sc_.engram_emb_l14;
        const bool hilo_rem = layer_dense_hilo(l, kDenseHiloBitEng, use_hbm_fp8_dense_hilo_);
        const uint32_t hm_rem = hilo_rem ? 2u : 1u;
        if (use_fp8_engwkv_) {
            DirectTpcTensor t_eq[3] = {
                t2(emb_addr, DType::BF16, 6144, UB),
                t2(sc_.act_f8, DType::U8, 6144, hm_rem * UB),
                t2(sc_.dense_x_scale, DType::F32, 64, UB),
            };
            sob.add_tpc(pl, hilo_rem ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_eq, {}, UB);
            sob.add_mme(pl, pick_f8_dense_mme_h(f8_engwkv_, B, hilo_rem), sc_.act_f8, bf16_engwkv_addr_[eng_i], sc_.engram_kv);
            DirectTpcTensor t_eg[6] = {
                t3(sc_.h, DType::BF16, kDim, 4, UB),
                t2(sc_.engram_kv, DType::BF16, 25600, hm_rem * UB),
                t2(shared_w_->addr(lp + ".engram.qk_w"), DType::F32, kDim, 4),
                t3(sc_.h, DType::BF16, kDim, 4, UB),
                t1(f8_engwkv_scale_addr_[eng_i], DType::F32, 25600),
                t2(sc_.dense_x_scale, DType::F32, 64, UB),
            };
            const uint32_t s_eg[2] = {f32_bits(kNormEps), hilo_rem ? 1u : 0u};
            sob.add_tpc(pl, k_.engram_gate_f8, t_eg, s_eg, 4u * UB);
        } else {
            const bool eng_bf16_mme = !use_mxfp8_engwkv_ && use_hbm_bf16_dense_ &&
                ((B <= 6 && mme_engwkv_t6_.signal_count > 0) ||
                 (B <= 12 && mme_engwkv_t12_.signal_count > 0) ||
                 (B == 16 && mme_engwkv_t16_.signal_count > 0));
            if (eng_bf16_mme) {
                const MmeTemplate& tm_ew = (B <= 6) ? mme_engwkv_t6_ : ((B <= 12) ? mme_engwkv_t12_ : mme_engwkv_t16_);
                sob.add_mme(pl, tm_ew, emb_addr, bf16_engwkv_addr_[eng_i], sc_.engram_kv);
            } else if (!use_mxfp8_engwkv_ && dedup_shared_hbm_) {
                DirectTpcTensor t_ew[3] = {
                    t3(emb_addr, DType::BF16, 6144, 1, UB),
                    t3(bf16_engwkv_addr_[eng_i], DType::BF16, 25600, 6144, 1),
                    t3(sc_.engram_kv, DType::BF16, 25600, 1, UB),
                };
                sob.add_tpc(pl, k_.bf16_col_gemm, t_ew, {}, 200u * tb4);
            } else {
                DirectTpcTensor t_ew[4] = {
                    t3(emb_addr, DType::BF16, 6144, 1, UB),
                    t3(shared_w_->addr(lp + ".engram.wkv.w"), DType::U8, 25600, 6144, 1),
                    t3(shared_w_->addr(lp + ".engram.wkv.s"), DType::U8, 25600, 192, 1),
                    t3(sc_.engram_kv, DType::BF16, 25600, 1, UB),
                };
                sob.add_tpc(pl, k_.mxfp8_gemm_b, t_ew, {}, 100u * tb4);
            }

            DirectTpcTensor t_eg[4] = {
                t3(sc_.h, DType::BF16, kDim, 4, UB),
                t2(sc_.engram_kv, DType::BF16, 25600, UB),
                t2(shared_w_->addr(lp + ".engram.qk_w"), DType::F32, kDim, 4),
                t3(sc_.h, DType::BF16, kDim, 4, UB),
            };
            const uint32_t s_eg[1] = {f32_bits(kNormEps)};
            sob.add_tpc(pl, k_.engram_gate, t_eg, s_eg, 4u * UB);
        }
    }

    const bool dp_w1_bf16_mme = use_hbm_bf16_dense_ &&
        ((B <= 6 && (use_bf16_wqkv_ ? mme_wqkv_t6_.signal_count : mme_wqa_t6_.signal_count) > 0) ||
         (B <= 12 && (use_bf16_wqkv_ ? mme_wqkv_t12_.signal_count : mme_wqa_t12_.signal_count) > 0) ||
         (B == 16 && (use_bf16_wqkv_ ? mme_wqkv_t16_.signal_count : mme_wqa_t16_.signal_count) > 0));
    const bool dp_p4_fused = use_hbm_fp8_dense_ && use_p4_fused_path_ && (dp_w1_bf16_mme || use_fp8_wqa_);
    if (dp_p4_fused) {
        const bool hilo_wqkv = layer_dense_hilo(l, kDenseHiloBitWqkv, use_hbm_fp8_dense_hilo_);
        const bool hilo_wqb  = layer_dense_hilo(l, kDenseHiloBitWqb,  use_hbm_fp8_dense_hilo_);
        const uint32_t hm_wqkv = hilo_wqkv ? 2u : 1u;
        const uint32_t hm_wqb  = hilo_wqb  ? 2u : 1u;
        const bool need_xnorm_f8 = use_fp8_wqa_ || use_fp8_wkv_;
        const uint32_t s_qn[1] = {f32_bits(kNormEps)};
        const uint32_t s_qrp[3] = {0u, 1u, 0u};
        const bool has_h_pre = (l == 1 || l == 14);
        const int sob_h_pre = has_h_pre ? sob.last_sob : -1;
        const uint32_t cred_h_pre = has_h_pre ? sob.last_credits : 0u;

        if (need_xnorm_f8) {
            DirectTpcTensor t_fn[6] = {
                t3(sc_.h, DType::BF16, kDim, 4, UB),
                t2(sc_.pre_mix_a, DType::F32, 4, UB),
                t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UB),
                t2(sc_.x_ffn_f8, DType::U8, kDim, hm_wqkv * UB),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UB),
            };
            const uint32_t s_fn[2] = {f32_bits(kNormEps), hilo_wqkv ? 1u : 0u};
            sob.add_tpc(pl, k_.final_norm_f8_hilo, t_fn, s_fn, UB);
        } else {
            DirectTpcTensor t_fn[4] = {
                t3(sc_.h, DType::BF16, kDim, 4, UB),
                t2(sc_.pre_mix_a, DType::F32, 4, UB),
                t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UB),
            };
            sob.add_tpc(pl, k_.final_norm, t_fn, s_qn, UB);
        }
        const int sob_xnorm = sob.last_sob;
        const uint32_t cred_xnorm = sob.last_credits;

        const MmeTemplate& tm_qa = (B <= 6) ? mme_wqa_t6_ : ((B <= 12) ? mme_wqa_t12_ : mme_wqa_t16_);
        const MmeTemplate& tm_kv = (B <= 6) ? mme_wkv_t6_ : ((B <= 12) ? mme_wkv_t12_ : mme_wkv_t16_);
        const int sob_w1 = sob.next_sob++;
        uint32_t cred_w1 = 0u;
        if (use_fp8_wqa_) {
            cred_w1 += sob.add_mme_into(pl, pick_f8_dense_mme_h(f8_wqa_, B, hilo_wqkv), sc_.x_ffn_f8, bf16_wqa_addr_[l], sc_.qr,
                                        sob_xnorm, cred_xnorm, sob_w1);
        } else {
            cred_w1 += sob.add_mme_into(pl, tm_qa, sc_.x_norm, bf16_wqa_addr_[l], sc_.qr,
                                        sob_xnorm, cred_xnorm, sob_w1);
        }
        if (use_fp8_wkv_) {
            cred_w1 += sob.add_mme_into(pl, pick_f8_dense_mme_h(f8_wkv_, B, hilo_wqkv), sc_.x_ffn_f8, bf16_wkv_addr_[l], sc_.kv_cur,
                                        -1, 0u, sob_w1);
        } else {
            cred_w1 += sob.add_mme_into(pl, tm_kv, sc_.x_norm, bf16_wkv_addr_[l], sc_.kv_cur,
                                        -1, 0u, sob_w1);
        }

        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, UB),
            t2(shared_w_->addr(lp + ".hc_attn.fn"), DType::F32, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 24, UB),
        };
        cred_w1 += sob.add_tpc_into(pl, k_.hc_mix_proj, t_mp, s_qn,
                                    24u * ((UB + 5u) / 6u), sob_h_pre, cred_h_pre, sob_w1);

        const int sob_qn = sob.next_sob++;
        uint32_t cred_qn = 0u;
        if (use_fp8_wqa_) {
            DirectTpcTensor t_qnf8[7] = {
                t2(sc_.qr, DType::BF16, kQLora, hm_wqkv * UB),
                t1(f8_wqa_scale_addr_[l], DType::F32, kQLora),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UB),
                t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, UB),
                t2(sc_.act_f8, DType::U8, kQLora, hm_wqb * UB),
                t2(sc_.dense_x_scale, DType::F32, 64, UB),
            };
            const uint32_t s_qnf8[2] = {f32_bits(kNormEps), (hilo_wqkv ? 1u : 0u) | 2u | (hilo_wqb ? 4u : 0u)};
            cred_qn = sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_qnf8, s_qnf8, UB,
                                       sob_w1, cred_w1, sob_qn);
        } else {
            DirectTpcTensor t_qnf8[5] = {
                t2(sc_.qr, DType::BF16, kQLora, UB),
                t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, UB),
                t2(sc_.act_f8, DType::U8, kQLora, hm_wqb * UB),
                t2(sc_.dense_x_scale, DType::F32, 64, UB),
            };
            const uint32_t s_qnf8[2] = {f32_bits(kNormEps), hilo_wqb ? 1u : 0u};
            cred_qn = sob.add_tpc_into(pl, k_.rmsnorm_f8_hilo, t_qnf8, s_qnf8, UB,
                                       sob_w1, cred_w1, sob_qn);
        }

        const int sob_wqb = sob.next_sob++;
        const uint32_t cred_wqb = sob.add_mme_into(pl, pick_dp_f8(g_wqb, hilo_wqb), sc_.act_f8, bf16_wqb_addr_[l], sc_.q,
                                                   sob_qn, cred_qn, sob_wqb);

        const int sob_w4 = sob.next_sob++;
        uint32_t cred_w4 = 0u;
        if (use_fp8_wkv_) {
            if (kv_.compact_win) {
                DirectTpcTensor t_kvr[9] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, hm_wqkv * UB),
                    t1(f8_wkv_scale_addr_[l], DType::F32, kHeadDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UB),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UB),
                    t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, UB),
                    t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, UB),
                };
                const uint32_t s_kvr[4] = {f32_bits(kNormEps), uint32_t(kWinCap), hilo_wqkv ? 1u : 0u, kSlotFoldLegacy};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit_f8_swa, t_kvr, s_kvr, UB, -1, 0u, sob_w4);
            } else {
                DirectTpcTensor t_kvr[8] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, hm_wqkv * UB),
                    t1(f8_wkv_scale_addr_[l], DType::F32, kHeadDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UB),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UB),
                    t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, UB),
                };
                const uint32_t s_kvr[5] = {f32_bits(kNormEps), qm_win, uint32_t(kWinCap), hilo_wqkv ? 1u : 0u, kSlotFoldLegacy};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit_f8, t_kvr, s_kvr, UB, -1, 0u, sob_w4);
            }
        } else {
            if (kv_.compact_win) {
                DirectTpcTensor t_kvr[7] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, UB),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UB),
                    t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, UB),
                    t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, UB),
                };
                const uint32_t s_kvr[3] = {f32_bits(kNormEps), uint32_t(kWinCap), kSlotFoldLegacy};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit_swa, t_kvr, s_kvr, UB, -1, 0u, sob_w4);
            } else {
                DirectTpcTensor t_kvr[6] = {
                    t2(sc_.kv_cur, DType::BF16, kHeadDim, UB),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UB),
                    t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, UB),
                };
                const uint32_t s_kvr[4] = {f32_bits(kNormEps), qm_win, uint32_t(kWinCap), kSlotFoldLegacy};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit, t_kvr, s_kvr, UB, -1, 0u, sob_w4);
            }
        }

        DirectTpcTensor t_sko[6] = {
            t2(sc_.hc_mixes, DType::F32, 24, UB),
            t1(shared_w_->addr(lp + ".hc_attn.scale"), DType::F32, 3),
            t1(shared_w_->addr(lp + ".hc_attn.base"), DType::F32, 24),
            t2(sc_.pre_mix_b, DType::F32, 4, UB),
            t2(sc_.hc_post, DType::F32, 4, UB),
            t2(sc_.hc_comb, DType::F32, 16, UB),
        };
        const uint32_t s_sko[2] = {f32_bits(kHcEps), 20u};
        cred_w4 += sob.add_tpc_into(pl, k_.hc_sinkhorn_only, t_sko, s_sko, UB, -1, 0u, sob_w4);

        const uint32_t s_qrp_f8[4] = {s_qrp[0], s_qrp[1], s_qrp[2], hilo_wqb ? 1u : 0u};
        DirectTpcTensor t_qrp[6] = {
            t3(sc_.q, DType::BF16, kHeadDim, H_loc, hm_wqb * UB),
            t2(f8_wqb_scale_addr_[l], DType::F32, kHeadDim, H_loc),
            t2(sc_.dense_x_scale, DType::F32, 64, UB),
            rope_tensor(cos_addr, rope_, 0x3f800000u),
            rope_tensor(sin_addr, rope_),
            t1(sc_.pos_buf, DType::I32, UB),
        };
        cred_w4 += sob.add_tpc_into(pl, k_.q_rescale_rope, t_qrp, s_qrp_f8, H_loc * UB,
                                    sob_wqb, cred_wqb, sob_w4);
        sob.last_sob = sob_w4;
        sob.last_credits = cred_w4;
    } else {
    // 2. HC Attn mixes + Sinkhorn + hc_pre + attn_norm
    {
        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, UB),
            t2(shared_w_->addr(lp + ".hc_attn.fn"), DType::F32, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 24, UB),
        };
        const uint32_t s_mp[1] = {f32_bits(kNormEps)};
        sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * ((UB + 5u) / 6u));

        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, UB),
            t2(sc_.pre_mix_a, DType::F32, 4, UB),
            t2(sc_.hc_mixes, DType::F32, 24, UB),
            t1(shared_w_->addr(lp + ".hc_attn.scale"), DType::F32, 3),
            t1(shared_w_->addr(lp + ".hc_attn.base"), DType::F32, 24),
            t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UB),
            t2(sc_.pre_mix_b, DType::F32, 4, UB),
            t2(sc_.hc_post, DType::F32, 4, UB),
            t2(sc_.hc_comb, DType::F32, 16, UB),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UB);
    }

    // 3. Attention Q & Window KV projections (BM=4 weight reuse + strictly monotonic waves!)
    const bool hilo_dp = layer_dense_hilo(l, kDenseHiloBitWqkv, use_hbm_fp8_dense_hilo_);
    const uint32_t hm_dp = hilo_dp ? 2u : 1u;
    if (use_fp8_wqa_ || use_fp8_wkv_) {
        DirectTpcTensor t_xf[3] = {
            t2(sc_.x_norm, DType::BF16, kDim, UB),
            t2(sc_.x_ffn_f8, DType::U8, kDim, hm_dp * UB),
            t2(sc_.dense_x_scale_b, DType::F32, 64, UB),
        };
        sob.add_tpc(pl, hilo_dp ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_xf, {}, UB);
    }
    const int sob_xnorm = sob.last_sob;
    const uint32_t cred_xnorm = sob.last_credits;
    {
        const uint32_t s_qn[1] = {f32_bits(kNormEps)};
        const uint32_t s_qrp[3] = {0u, 1u, 0u};

        // Wave 1: wq_a + wkv
        const int sob_w1 = sob.next_sob++;
        uint32_t cred_w1 = 0;
        const bool w1_bf16_mme = use_hbm_bf16_dense_ &&
            ((B <= 6 && (use_bf16_wqkv_ ? mme_wqkv_t6_.signal_count : mme_wqa_t6_.signal_count) > 0) ||
             (B <= 12 && (use_bf16_wqkv_ ? mme_wqkv_t12_.signal_count : mme_wqa_t12_.signal_count) > 0) ||
             (B == 16 && (use_bf16_wqkv_ ? mme_wqkv_t16_.signal_count : mme_wqa_t16_.signal_count) > 0));
        const bool bf16_wqkv_mme = use_bf16_wqkv_ && (w1_bf16_mme || use_fp8_wqa_ || use_fp8_wkv_);
        if (w1_bf16_mme || use_fp8_wqa_ || use_fp8_wkv_) {
            const MmeTemplate& tm_qa = (B <= 6) ? mme_wqa_t6_ : ((B <= 12) ? mme_wqa_t12_ : mme_wqa_t16_);
            const MmeTemplate& tm_kv = (B <= 6) ? mme_wkv_t6_ : ((B <= 12) ? mme_wkv_t12_ : mme_wkv_t16_);
            if (use_bf16_wqkv_) {
                // Phase 4A W4.8 (E8-a): single merged [K=5120, N=1792] MME -> pre_union sc_.x_ffn_f8 ([1792, UB]).
                const MmeTemplate& tm_wqkv =
                    (B <= 6) ? mme_wqkv_t6_ : ((B <= 12) ? mme_wqkv_t12_ : mme_wqkv_t16_);
                cred_w1 += sob.add_mme_into(pl, tm_wqkv, sc_.x_norm, bf16_wqa_addr_[l], sc_.x_ffn_f8,
                                            sob_xnorm, cred_xnorm, sob_w1);
            } else {
                if (use_fp8_wqa_) {
                    cred_w1 += sob.add_mme_into(pl, pick_f8_dense_mme_h(f8_wqa_, B, hilo_dp), sc_.x_ffn_f8, bf16_wqa_addr_[l], sc_.qr,
                                                sob_xnorm, cred_xnorm, sob_w1);
                } else {
                    cred_w1 += sob.add_mme_into(pl, tm_qa, sc_.x_norm, bf16_wqa_addr_[l], sc_.qr,
                                                sob_xnorm, cred_xnorm, sob_w1);
                }
                if (use_fp8_wkv_) {
                    cred_w1 += sob.add_mme_into(pl, pick_f8_dense_mme_h(f8_wkv_, B, hilo_dp), sc_.x_ffn_f8, bf16_wkv_addr_[l], sc_.kv_cur,
                                                -1, 0, sob_w1);
                } else {
                    cred_w1 += sob.add_mme_into(pl, tm_kv, sc_.x_norm, bf16_wkv_addr_[l], sc_.kv_cur,
                                                -1, 0, sob_w1);
                }
            }
        } else if (dedup_shared_hbm_) {
            DirectTpcTensor t_qa[3] = {
                t3(sc_.x_norm, DType::BF16, kDim, 1, UB),
                t3(bf16_wqa_addr_[l], DType::BF16, kQLora, kDim, 1),
                t3(sc_.qr, DType::BF16, kQLora, 1, UB),
            };
            // Phase 4A W4.8 (E8-a): weights live merged as [K=5120, ldb=1792]; strides are in ELEMENTS.
            if (use_bf16_wqkv_) {
                t_qa[1].strides[1] = uint32_t(kQLora + kHeadDim);
                t_qa[1].strides[2] = uint32_t((kQLora + kHeadDim) * kDim);
            }
            cred_w1 += sob.add_tpc_into(pl, k_.bf16_col_gemm, t_qa, {}, uint32_t(kQLora / 128) * tb4,
                                        sob_xnorm, cred_xnorm, sob_w1);
            DirectTpcTensor t_kv[3] = {
                t3(sc_.x_norm, DType::BF16, kDim, 1, UB),
                t3(bf16_wkv_addr_[l], DType::BF16, kHeadDim, kDim, 1),
                t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UB),
            };
            // Phase 4A W4.8 (E8-a): wkv sub-block of the merged [K=5120, ldb=1792] arena (strides in ELEMENTS).
            if (use_bf16_wqkv_) {
                t_kv[1].strides[1] = uint32_t(kQLora + kHeadDim);
                t_kv[1].strides[2] = uint32_t((kQLora + kHeadDim) * kDim);
            }
            cred_w1 += sob.add_tpc_into(pl, k_.bf16_col_gemm, t_kv, {}, uint32_t(kHeadDim / 128) * tb4,
                                        -1, 0, sob_w1);
        } else {
            DirectTpcTensor t_qa[4] = {
                t3(sc_.x_norm, DType::BF16, kDim, 1, UB),
                t3(shared_w_->addr(lp + ".attn.wq_a.w"), DType::U8, kQLora, kDim, 1),
                t3(shared_w_->addr(lp + ".attn.wq_a.s"), DType::U8, kQLora, kDim / 32, 1),
                t3(sc_.qr, DType::BF16, kQLora, 1, UB),
            };
            cred_w1 += sob.add_tpc_into(pl, k_.mxfp8_gemm_b, t_qa, {}, 5u * tb4, sob_xnorm, cred_xnorm, sob_w1);

            DirectTpcTensor t_kv[4] = {
                t3(sc_.x_norm, DType::BF16, kDim, 1, UB),
                t3(shared_w_->addr(lp + ".attn.wkv.w"), DType::U8, kHeadDim, kDim, 1),
                t3(shared_w_->addr(lp + ".attn.wkv.s"), DType::U8, kHeadDim, kDim / 32, 1),
                t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UB),
            };
            cred_w1 += sob.add_tpc_into(pl, k_.mxfp8_gemm_b, t_kv, {}, 2u * tb4, -1, 0, sob_w1);
        }

        // Wave 2: q_norm + kv_norm
        const int sob_w2 = sob.next_sob++;
        uint32_t cred_w2 = 0;
        if (use_fp8_wqa_) {
            DirectTpcTensor t_qn[7] = {
                t2(sc_.qr, DType::BF16, kQLora, hm_dp * UB),
                t1(f8_wqa_scale_addr_[l], DType::F32, kQLora),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UB),
                t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, UB),
                t2(sc_.act_f8, DType::U8, kQLora, hm_dp * UB),
                t2(sc_.dense_x_scale, DType::F32, 64, UB),
            };
            const uint32_t s_qnr[2] = {f32_bits(kNormEps), hilo_dp ? 1u : 0u};
            cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_qn, s_qnr, UB, sob_w1, cred_w1, sob_w2);
        } else {
            DirectTpcTensor t_qn[3] = {
                bf16_wqkv_mme ? t2(sc_.x_ffn_f8, DType::BF16, kQLora, UB) : t2(sc_.qr, DType::BF16, kQLora, UB),
                t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, UB),
            };
            if (bf16_wqkv_mme) t_qn[0].strides[1] = uint32_t(kQLora + kHeadDim);
            cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_qn, s_qn, UB, sob_w1, cred_w1, sob_w2);
        }

        if (use_fp8_wkv_) {
            DirectTpcTensor t_kvn[7] = {
                t2(sc_.kv_cur, DType::BF16, kHeadDim, hm_dp * UB),
                t1(f8_wkv_scale_addr_[l], DType::F32, kHeadDim),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UB),
                t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UB),
                t2(sc_.act_f8, DType::U8, kHeadDim, hm_dp * UB),
                t2(sc_.dense_x_scale, DType::F32, 64, UB),
            };
            const uint32_t s_kvnr[2] = {f32_bits(kNormEps), hilo_dp ? 1u : 0u};
            cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_kvn, s_kvnr, UB, -1, 0, sob_w2);
        } else {
            DirectTpcTensor t_kvn[3] = {
                bf16_wqkv_mme ? t2(sc_.x_ffn_f8 + uint64_t(kQLora) * 2ull, DType::BF16, kHeadDim, UB)
                              : t2(sc_.kv_cur, DType::BF16, kHeadDim, UB),
                t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UB),
            };
            if (bf16_wqkv_mme) t_kvn[0].strides[1] = uint32_t(kQLora + kHeadDim);
            cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_kvn, s_qn, UB, -1, 0, sob_w2);
        }

        // Wave 3: wq_b (Direct MME overlapped with kv_rope on TPC!) + kv_rope
        const int sob_w3 = sob.next_sob++;
        uint32_t cred_w3 = 0;
        const bool hilo = layer_dense_hilo(l, kDenseHiloBitWqb, use_hbm_fp8_dense_hilo_);
        const uint32_t hm = hilo ? 2u : 1u;
        const bool qb_fp8_mme = use_hbm_fp8_dense_;
        const bool qb_on_mme = !qb_fp8_mme && use_hbm_bf16_dense_ && (B == 2 || B == 4 || B == 8 || (B == 16 && mme_wqb_t16_.signal_count > 0) || (dedup_shared_hbm_ && B == 1));
        if (qb_fp8_mme) {
            DirectTpcTensor t_qc[3] = {
                t3(sc_.qr, DType::BF16, kQLora, UB, 1),
                t3(sc_.act_f8, DType::U8, kQLora, hm * UB, 1),
                t3(sc_.dense_x_scale, DType::F32, 64, UB, 1),
            };
            sob.add_tpc(pl, hilo ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_qc, {}, UB, false, sob_w2, cred_w2);
            cred_w3 += sob.add_mme_into(pl, pick_dp_f8(g_wqb, hilo), sc_.act_f8, bf16_wqb_addr_[l], sc_.q,
                                        sob.last_sob, sob.last_credits, sob_w3);
        } else if (qb_on_mme) {
            const MmeTemplate& tmpl_qb = use_tp4_dense_
                                             ? ((B <= 4) ? mme_wqb_tp4_t4_ : ((B == 8) ? mme_wqb_tp4_t8_ : mme_wqb_tp4_t16_))
                                             : ((B <= 4) ? mme_wqb_t4_ : ((B == 8) ? mme_wqb_t8_ : mme_wqb_t16_));
            cred_w3 += sob.add_mme_into(pl, tmpl_qb, sc_.qr, bf16_wqb_addr_[l], sc_.q, sob_w2, cred_w2, sob_w3);
        } else if (dedup_shared_hbm_) {
            DirectTpcTensor t_qb[3] = {
                t3(sc_.qr, DType::BF16, kQLora, 1, UB),
                t3(bf16_wqb_addr_[l], DType::BF16, Wqb_N, kQLora, 1),
                t3(sc_.q, DType::BF16, Wqb_N, 1, UB),
            };
            cred_w3 += sob.add_tpc_into(pl, k_.bf16_col_gemm, t_qb, {}, uint32_t(Wqb_N / 128u) * tb4, sob_w2, cred_w2, sob_w3);
        } else {
            DirectTpcTensor t_qb[4] = {
                t3(sc_.qr, DType::BF16, kQLora, 1, UB),
                t3(shared_w_->addr(lp + ".attn.wq_b.w"), DType::U8, Wqb_N, kQLora, 1),
                t3(shared_w_->addr(lp + ".attn.wq_b.s"), DType::U8, Wqb_N, kQLora / 32, 1),
                t3(sc_.q, DType::BF16, Wqb_N, 1, UB),
            };
            cred_w3 += sob.add_tpc_into(pl, k_.mxfp8_gemm_b, t_qb, {}, uint32_t(Wqb_N / 256u) * tb4, sob_w2, cred_w2, sob_w3);
        }

        DirectTpcTensor t_kvrp[4] = {
            t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UB),
            rope_tensor(cos_addr, rope_, 0x3f800000u),
            rope_tensor(sin_addr, rope_),
            t1(sc_.pos_buf, DType::I32, UB),
        };
        cred_w3 += sob.add_tpc_into(pl, k_.rope_64, t_kvrp, s_qrp, UB, qb_on_mme ? sob_w2 : -1, qb_on_mme ? cred_w2 : 0, sob_w3);

        // Wave 4: q_rope + multi-slot window kv_commit -> sob_w4
        const int sob_w4 = sob.next_sob++;
        uint32_t cred_w4 = 0;
        if (qb_fp8_mme) {
            const uint32_t s_qrp_f8[4] = {s_qrp[0], s_qrp[1], s_qrp[2], hilo ? 1u : 0u};
            DirectTpcTensor t_qrp[6] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, hm * UB),
                t2(f8_wqb_scale_addr_[l], DType::F32, kHeadDim, H_loc),
                t2(sc_.dense_x_scale, DType::F32, 64, UB),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, UB),
            };
            cred_w4 += sob.add_tpc_into(pl, k_.q_rescale_rope, t_qrp, s_qrp_f8, H_loc * UB, sob_w3, cred_w3, sob_w4);
        } else {
            DirectTpcTensor t_qrp[4] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, UB),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, UB),
            };
            cred_w4 += sob.add_tpc_into(pl, k_.rope_64, t_qrp, s_qrp, H_loc * UB, sob_w3, cred_w3, sob_w4);
        }

        if (kv_.compact_win) {
            DirectTpcTensor t_qd[5] = {
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UB),
                t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, UB),
                t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, UB),
                t1(sc_.pos_buf, DType::I32, UB),
                t_idx_pt_legacy(sc_.pos_buf),
            };
            const uint32_t s_qd[4] = {1u, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
            cred_w4 += sob.add_tpc_into(pl, k_.kv_commit_f4, t_qd, s_qd, UB, -1, 0, sob_w4);
        } else {
            DirectTpcTensor t_qd[3] = {
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UB),
                t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, UB),
                t1(sc_.pos_buf, DType::I32, UB),
            };
            const uint32_t s_qd[4] = {qm_win, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
            cred_w4 += sob.add_tpc_into(pl, k_.kv_commit, t_qd, s_qd, UB, -1, 0, sob_w4);
        }
        sob.last_sob = sob_w4;
        sob.last_credits = cred_w4;
    }
    } // end if (!dp_p4_fused)

    // 4. Optional Multi-Slot Compressor + Indexer (handles mixed even/odd pos across B streams dynamically!)
    if (ratio > 0 && (kv_src >= 0 || is_idx_src)) {
        const uint32_t max_cmp = uint32_t((kv_owner < 3) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);

        if (kv_src >= 0) {
            const uint32_t s_one[1] = {f32_bits(1.0f)};
            const uint32_t s_eps[1] = {f32_bits(kNormEps)};
            if (ratio == 1) {
                DirectTpcTensor t_cw[3] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UB),
                    t2(shared_w_->addr(lp + ".comp.wkv"), DType::BF16, kDim, kHeadDim),
                    t2(sc_.latent, DType::BF16, kHeadDim, UB),
                };
                sob.add_tpc(pl, k_.bf16_gemv_bf16, t_cw, s_one, uint32_t(kHeadDim) * UB);
                DirectTpcTensor t_cn[3] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, UB),
                    t1(shared_w_->addr(lp + ".comp.norm"), DType::BF16, kHeadDim),
                    t2(sc_.latent, DType::BF16, kHeadDim, UB),
                };
                sob.add_tpc(pl, k_.rmsnorm, t_cn, s_eps, UB);
            } else {
                const bool dp_cp_mme = use_hbm_bf16_dense_ && (B == 2 || B == 4 || B == 8 || (B == 16 && mme_comp_t16_.signal_count > 0));
                const bool dp_cp_pair = dp_cp_mme && use_comp_pair_;
                if (dp_cp_pair) {
                    const MmeTemplate& tmpl_cpp = (B <= 4) ? mme_comp_pair_t4_ : ((B == 8) ? mme_comp_pair_t8_ : mme_comp_pair_t16_);
                    const int s_cp_mme = sob.next_sob++;
                    pl.add_mme(tmpl_cpp, sc_.x_norm, shared_w_->addr(lp + ".comp.wkv"), sc_.ckv_f32, 0,
                               sob.last_sob, sob.last_credits, s_cp_mme);
                    sob.last_sob = s_cp_mme;
                    sob.last_credits = tmpl_cpp.signal_count;
                } else if (dp_cp_mme) {
                    const MmeTemplate& tmpl_cp = (B <= 4) ? mme_comp_t4_ : ((B == 8) ? mme_comp_t8_ : mme_comp_t16_);
                    const int s_cp_mme = sob.next_sob++;
                    pl.add_mme(tmpl_cp, sc_.x_norm, shared_w_->addr(lp + ".comp.wkv"), sc_.ckv_f32, 0,
                               sob.last_sob, sob.last_credits, s_cp_mme);
                    pl.add_mme(tmpl_cp, sc_.x_norm, shared_w_->addr(lp + ".comp.wgate"), sc_.csc_f32, 0,
                               -1, 0, s_cp_mme);
                    sob.last_sob = s_cp_mme;
                    sob.last_credits = tmpl_cp.signal_count * 2u;
                } else {
                    const uint64_t cg_k = (B >= 4) ? k_.bf16_gemm4 : k_.bf16_gemv_f32;
                    const uint32_t cg_r = (B >= 4) ? (uint32_t(kHeadDim) * tb4) : (uint32_t(kHeadDim) * UB);
                    DirectTpcTensor t_cw[3] = {
                        t2(sc_.x_norm, DType::BF16, kDim, UB),
                        t2(shared_w_->addr(lp + ".comp.wkv"), DType::BF16, kDim, kHeadDim),
                        t2(sc_.ckv_f32, DType::F32, kHeadDim, UB),
                    };
                    sob.add_tpc(pl, cg_k, t_cw, s_one, cg_r);

                    DirectTpcTensor t_cg[3] = {
                        t2(sc_.x_norm, DType::BF16, kDim, UB),
                        t2(shared_w_->addr(lp + ".comp.wgate"), DType::BF16, kDim, kHeadDim),
                        t2(sc_.csc_f32, DType::F32, kHeadDim, UB),
                    };
                    sob.add_tpc(pl, cg_k, t_cg, s_one, cg_r);
                }

                DirectTpcTensor t_cp[7] = {
                    t2(sc_.ckv_f32, DType::F32, kHeadDim, UB),
                    t2(dp_cp_pair ? (sc_.ckv_f32 + uint64_t(kHeadDim) * 4ull) : sc_.csc_f32, DType::F32, kHeadDim, UB),
                    t3(kv_.comp_kv_state_addr[kv_src], DType::F32, kHeadDim, 2, UB),
                    t3(kv_.comp_sc_state_addr[kv_src], DType::F32, kHeadDim, 2, UB),
                    t1(shared_w_->addr(lp + ".comp.norm"), DType::BF16, kHeadDim),
                    t1(sc_.pos_buf, DType::I32, UB),
                    t2(sc_.latent, DType::BF16, kHeadDim, UB),
                };
                if (dp_cp_pair) {
                    t_cp[0].strides[1] = 2u * uint32_t(kHeadDim);
                    t_cp[1].strides[1] = 2u * uint32_t(kHeadDim);
                }
                const uint32_t s_cp[3] = {f32_bits(kNormEps), 0u, kSlotFoldLegacy};
                sob.add_tpc(pl, k_.compressor, t_cp, s_cp, UB);
            }
        }

        if (is_idx_src) {
            const uint32_t s_one[1] = {f32_bits(1.0f)};
            const uint32_t s_eps[1] = {f32_bits(kNormEps)};
            const uint32_t lat_pos_off = uint32_t(1 - ratio);  // -1 for r=2, 0 for r=1
            const uint32_t lat_slot_mode = (ratio == 2) ? 1u : 0u;

            if (kv_src >= 0) {
                DirectTpcTensor t_iwk[3] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, UB),
                    t2(shared_w_->addr(lp + ".idx.wk"), DType::BF16, kHeadDim, kIdxDim),
                    t2(sc_.ik_new, DType::BF16, kIdxDim, UB),
                };
                sob.add_tpc(pl, k_.bf16_gemv_bf16, t_iwk, s_one, uint32_t(kIdxDim) * UB);

                DirectTpcTensor t_ikn[3] = {
                    t2(sc_.ik_new, DType::BF16, kIdxDim, UB),
                    t1(shared_w_->addr(lp + ".idx.k_norm"), DType::BF16, kIdxDim),
                    t2(sc_.ik_new, DType::BF16, kIdxDim, UB),
                };
                sob.add_tpc(pl, k_.rmsnorm, t_ikn, s_eps, UB);

                DirectTpcTensor t_ikrp[4] = {
                    t3(sc_.ik_new, DType::BF16, kIdxDim, 1, UB),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UB),
                };
                const uint32_t s_ikrp[3] = {0u, uint32_t(ratio), lat_pos_off};
                sob.add_tpc(pl, k_.rope_64, t_ikrp, s_ikrp, UB);

                if (kv_.compact_idx) {
                    DirectTpcTensor t_ikc[5] = {
                        t2(sc_.ik_new, DType::BF16, kIdxDim, UB),
                        t_idx_data_commit(kv_, kv_src, 0, UB),
                        t_idx_sc_commit(kv_, kv_src, 0, UB),
                        t1(sc_.pos_buf, DType::I32, UB),
                        t_idx_pt(kv_, kv_src, sc_.pos_buf),
                    };
                    const uint32_t s_ikc[4] = {3u, 0u, lat_slot_mode, kv_.paged_idx ? 1u : kSlotFoldLegacy};
                    sob.add_tpc(pl, k_.kv_commit_f4, t_ikc, s_ikc, UB);
                } else {
                    DirectTpcTensor t_ikc[3] = {
                        t2(sc_.ik_new, DType::BF16, kIdxDim, UB),
                        t3(kv_.idx_k_addr[kv_src], DType::BF16, kIdxDim, max_cmp, UB),
                        t1(sc_.pos_buf, DType::I32, UB),
                    };
                    const uint32_t s_ikc[4] = {qm_idx, 0u, lat_slot_mode, kSlotFoldLegacy};
                    sob.add_tpc(pl, k_.kv_commit, t_ikc, s_ikc, UB);
                }
            }

            if (use_fp8_idxqb_ && bf16_idxqb_addr_[l] != 0) {
                const bool hilo_i = layer_dense_hilo(l, kDenseHiloBitWqb, use_hbm_fp8_dense_hilo_);
                const uint32_t hm_i = hilo_i ? 2u : 1u;
                sob.add_mme(pl, pick_f8_dense_mme_h(f8_idxqb_, B, hilo_i), sc_.act_f8, bf16_idxqb_addr_[l], sc_.iq);
                DirectTpcTensor t_iqrp[6] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, hm_i * UB),
                    t2(f8_idxqb_scale_addr_[l], DType::F32, kIdxDim, kIdxHeads),
                    t2(sc_.dense_x_scale, DType::F32, 64, UB),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UB),
                };
                const uint32_t s_iqrp[4] = {0u, 1u, 0u, hilo_i ? 1u : 0u};
                sob.add_tpc(pl, k_.iq_rescale_rope, t_iqrp, s_iqrp, uint32_t(kIdxHeads) * UB);
            } else {
                const bool iqb_bf16_mme = use_hbm_bf16_dense_ && bf16_idxqb_addr_[l] != 0 &&
                    ((B <= 6 && mme_idxqb_t6_.signal_count > 0) ||
                     (B <= 12 && mme_idxqb_t12_.signal_count > 0) ||
                     (B == 16 && mme_idxqb_t16_.signal_count > 0));
                if (iqb_bf16_mme) {
                    const MmeTemplate& tm_iqb = (B <= 6) ? mme_idxqb_t6_ : ((B <= 12) ? mme_idxqb_t12_ : mme_idxqb_t16_);
                    sob.add_mme(pl, tm_iqb, sc_.qr, bf16_idxqb_addr_[l], sc_.iq);
                } else if (dedup_shared_hbm_) {
                    DirectTpcTensor t_iqb[3] = {
                        t3(sc_.qr, DType::BF16, kQLora, 1, UB),
                        t3(bf16_idxqb_addr_[l], DType::BF16, 4096, kQLora, 1),
                        t3(sc_.iq, DType::BF16, 4096, 1, UB),
                    };
                    sob.add_tpc(pl, k_.bf16_col_gemm, t_iqb, {}, 32u * tb4);
                } else {
                    DirectTpcTensor t_iqb[4] = {
                        t3(sc_.qr, DType::BF16, kQLora, 1, UB),
                        t3(shared_w_->addr(lp + ".idx.wq_b.w"), DType::U8, 4096, kQLora, 1),
                        t3(shared_w_->addr(lp + ".idx.wq_b.s"), DType::U8, 4096, kQLora / 32, 1),
                        t3(sc_.iq, DType::BF16, 4096, 1, UB),
                    };
                    sob.add_tpc(pl, k_.mxfp8_gemm_b, t_iqb, {}, 16u * tb4);
                }

                DirectTpcTensor t_iqrp[4] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UB),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UB),
                };
                const uint32_t s_iqrp[3] = {0u, 1u, 0u};
                sob.add_tpc(pl, k_.rope_64, t_iqrp, s_iqrp, uint32_t(kIdxHeads) * UB);
            }

            if (qm_idx != 0) {
                DirectTpcTensor t_iqq[3] = {
                    t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UB),
                    t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UB),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_iqq[4] = {qm_idx, 0u, 2u, kSlotFoldLegacy};
                sob.add_tpc(pl, k_.kv_commit, t_iqq, s_iqq, uint32_t(kIdxHeads) * UB);
            }

            DirectTpcTensor t_iwp[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UB),
                t2(shared_w_->addr(lp + ".idx.wproj"), DType::BF16, kDim, kIdxHeads),
                t2(sc_.iw, DType::F32, kIdxHeads, UB),
            };
            const uint32_t s_iwp[1] = {f32_bits(kIdxWeightScale)};
            sob.add_tpc(pl, (B >= 4) ? k_.bf16_gemm4 : k_.bf16_gemv_f32, t_iwp, s_iwp,
                        (B >= 4) ? (uint32_t(kIdxHeads) * tb4) : (uint32_t(kIdxHeads) * UB));

            const uint32_t dp_isc_st = (B == 1) ? sc_.idx_scores_stride : sc_.idx_scores_stride_dp;
            const uint32_t dp_bmax_st = (B == 1) ? sc_.cand_bmax_stride : sc_.cand_bmax_stride_dp;
            const uint32_t cand_mode = (l == 20) ? 1u : ((l > 20) ? 2u : 0u);
            const uint32_t s_isc[3] = {uint32_t(ratio), 0u, cand_mode};
            const uint32_t s_isc_v2[4] = {uint32_t(ratio), 0u, cand_mode, kv_.paged_idx ? 1u : kSlotFoldLegacy};
            if (kv_.compact_idx) {
                DirectTpcTensor t_isc[9] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UB),
                    t_idx_data_quad(kv_, kv_owner, 0, UB),
                    t_idx_sc_quad(kv_, kv_owner, 0, UB),
                    t2(sc_.iw, DType::F32, kIdxHeads, UB),
                    t1(sc_.pos_buf, DType::I32, UB),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UB),
                    t2(sc_.cand_cnt, DType::I32, 64u, UB),
                    t2(sc_.idx_scores, DType::F32, dp_isc_st, UB),
                    t_idx_pt(kv_, kv_owner, sc_.pos_buf),
                };
                sob.add_tpc(pl, k_.indexer_score_f4, t_isc, s_isc_v2, 24u * UB);
            } else {
                DirectTpcTensor t_isc[7] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UB),
                    t3(kv_.idx_k_addr[kv_owner], DType::BF16, kIdxDim, max_cmp, UB),
                    t2(sc_.iw, DType::F32, kIdxHeads, UB),
                    t1(sc_.pos_buf, DType::I32, UB),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UB),
                    t2(sc_.cand_cnt, DType::I32, 64u, UB),
                    t2(sc_.idx_scores, DType::F32, dp_isc_st, UB),
                };
                sob.add_tpc(pl, k_.indexer_score, t_isc, s_isc, 24u * UB);
            }

            DirectTpcTensor t_p1[8] = {
                t2(sc_.idx_scores, DType::F32, dp_isc_st, UB),
                t1(sc_.pos_buf, DType::I32, UB),
                t2(sc_.cand_blocks, DType::I32, 2048u, UB),
                t2(sc_.cand_cnt, DType::I32, 64u, UB),
                t2(sc_.cand_bmax, DType::F32, dp_bmax_st, UB),
                t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, UB),
                t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, UB),
                t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UB),
            };
            const uint32_t s_p1_0[6] = {uint32_t(ratio), 0u, cand_mode, uint32_t(kIdxTopK), 2048u, 0u};
            const uint32_t s_p1_1[6] = {uint32_t(ratio), 0u, cand_mode, uint32_t(kIdxTopK), 2048u, 1u};
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_0, 24u * UB);
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_1, 24u * UB);

            DirectTpcTensor t_p2[10] = {
                t1(sc_.pos_buf, DType::I32, UB),
                t2(sc_.cand_blocks, DType::I32, 2048u, UB),
                t2(sc_.cand_cnt, DType::I32, 64u, UB),
                t2(sc_.cand_bmax, DType::F32, dp_bmax_st, UB),
                t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, UB),
                t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, UB),
                t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UB),
                t2(sc_.c_idxs, DType::I32, kIdxTopK, UB),
                t2(sc_.stream_topk_val, DType::F32, kIdxTopK, UB),
                t2(sc_.stream_cand_val, DType::F32, 2048u, UB),
            };
            const bool stop_hk = (idx_split == 3);
            sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_0, UB);
            sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_1, UB, /*is_final=*/stop_hk && (kv_src < 0));
        }

        if (kv_src >= 0) {
            const uint32_t lat_pos_off = uint32_t(1 - ratio);
            const uint32_t lat_slot_mode = (ratio == 2) ? 1u : 0u;
            DirectTpcTensor t_lrp[4] = {
                t3(sc_.latent, DType::BF16, kHeadDim, 1, UB),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, UB),
            };
            const uint32_t s_lrp[3] = {0u, uint32_t(ratio), lat_pos_off};
            sob.add_tpc(pl, k_.rope_64, t_lrp, s_lrp, UB);

            const bool stop_hk = (idx_split == 3);
            if (kv_.compact_cmp) {
                const uint32_t hbm_cmp = uint32_t(kv_.cmp_hbm_cap(kv_src));
                DirectTpcTensor t_lc[5] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, UB),
                    t3(kv_.cmp_kv_addr[kv_src], DType::U8, 256u, hbm_cmp, UB),
                    t3(kv_.cmp_kv_sc_addr[kv_src], DType::U8, 32u, hbm_cmp, UB),
                    t1(sc_.pos_buf, DType::I32, UB),
                    t_idx_pt_legacy(sc_.pos_buf),
                };
                const uint32_t s_lc[4] = {qm_cmp, kv_.host_offload ? hbm_cmp : 0u, lat_slot_mode, kSlotFoldLegacy};
                sob.add_tpc(pl, k_.kv_commit_f4, t_lc, s_lc, UB, /*is_final=*/stop_hk);
            } else {
                DirectTpcTensor t_lc[3] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, UB),
                    t3(kv_.cmp_kv_addr[kv_src], DType::BF16, kHeadDim, max_cmp, UB),
                    t1(sc_.pos_buf, DType::I32, UB),
                };
                const uint32_t s_lc[4] = {qm_cmp, 0u, lat_slot_mode, kSlotFoldLegacy};
                sob.add_tpc(pl, k_.kv_commit, t_lc, s_lc, UB, /*is_final=*/stop_hk);
            }
        }
        if (idx_split == 3) return;
    }
    } // end if (idx_split != 4)

    // 5. Multi-Slot CSA2 Sparse Attention + wo_a (BM=4) + wo_b (BM=4) + HC post (attn)
    {
        const uint64_t cmp_addr = (kv_owner >= 0) ? kv_.cmp_kv_addr[kv_owner]
                                                : (kv_.compact_cmp ? kv_.cmp_kv_addr[0] : kv_.win_kv_addr[l]);
        const uint64_t cmp_sc_addr = (kv_owner >= 0) ? kv_.cmp_kv_sc_addr[kv_owner] : kv_.cmp_kv_sc_addr[0];
        const uint32_t cmp_cap = (kv_owner >= 0) ? uint32_t(kv_.cmp_hbm_cap(kv_owner))
                                                 : (kv_.compact_cmp ? uint32_t(kv_.cmp_hbm_cap(0)) : uint32_t(kWinCap));

        const uint32_t s_att[5] = {0u, uint32_t(ratio > 0 ? 1 : 0),
                                   uint32_t(kWinSize), uint32_t(kIdxTopK), f32_bits(kAttnScale)};
        const uint32_t s_att_v2[6] = {0u, uint32_t(ratio > 0 ? 1 : 0),
                                      uint32_t(kWinSize), uint32_t(kIdxTopK), f32_bits(kAttnScale), kSlotFoldLegacy};
        if (kv_.compact_win) {
            DirectTpcTensor t_att[11] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, UB),
                t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, UB),
                t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, UB),
                t3(cmp_addr, DType::U8, 256u, cmp_cap, UB),
                t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, UB),
                t1(laddr_[l].attn_sink, DType::F32, H_loc),
                t2(sc_.c_idxs, DType::I32, kIdxTopK, UB),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, UB),
                t3(sc_.o, DType::BF16, kHeadDim, H_loc, UB),
            };
            sob.add_tpc(pl, k_.csa2_attn_h4_swa, t_att, s_att_v2, (H_loc / 4u) * UB);
        } else if (kv_.compact_cmp) {
            DirectTpcTensor t_att[10] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, UB),
                t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, UB),
                t3(cmp_addr, DType::U8, 256u, cmp_cap, UB),
                t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, UB),
                t1(laddr_[l].attn_sink, DType::F32, H_loc),
                t2(sc_.c_idxs, DType::I32, kIdxTopK, UB),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, UB),
                t3(sc_.o, DType::BF16, kHeadDim, H_loc, UB),
            };
            sob.add_tpc(pl, k_.csa2_attn_h4_f4, t_att, s_att_v2, (H_loc / 4u) * UB);
        } else {
            DirectTpcTensor t_att[9] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, UB),
                t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, UB),
                t3(cmp_addr, DType::BF16, kHeadDim, cmp_cap, UB),
                t1(laddr_[l].attn_sink, DType::F32, H_loc),
                t2(sc_.c_idxs, DType::I32, kIdxTopK, UB),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, UB),
                t3(sc_.o, DType::BF16, kHeadDim, H_loc, UB),
            };
            sob.add_tpc(pl, k_.csa2_attn_h4, t_att, s_att, (H_loc / 4u) * UB);
        }

        const bool hilo_woa = layer_dense_hilo(l, kDenseHiloBitWoa, use_hbm_fp8_dense_hilo_);
        const bool hilo_wob = layer_dense_hilo(l, kDenseHiloBitWob, use_hbm_fp8_dense_hilo_);
        const uint32_t hm_woa = hilo_woa ? 2u : 1u;
        const uint32_t hm_wob = hilo_wob ? 2u : 1u;
        const uint64_t wob_dst = use_tp4_dense_ ? sc_.attn_out_part : sc_.attn_out;
        if (use_hbm_fp8_dense_ && (B == 4 || B == 8 || B == 16)) {
            DirectTpcTensor t_tr0[2] = {
                t3(sc_.o, DType::BF16, 4096, G_loc, UB),
                t3(sc_.o_grp, DType::BF16, 4096, UB, G_loc),
            };
            sob.add_tpc(pl, k_.woa_transpose, t_tr0, {}, uint32_t(4096 / 128) * G_loc * UB);

            DirectTpcTensor t_o8[3] = {
                t3(sc_.o_grp, DType::BF16, 4096, UB, G_loc),
                t3(sc_.act_f8, DType::U8, 4096, hm_woa * UB, G_loc),
                t3(sc_.dense_x_scale, DType::F32, 64, UB, G_loc),
            };
            sob.add_tpc(pl, hilo_woa ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_o8, {}, G_loc * UB);

            const MmeTemplate& tmpl_woa = pick_dp_f8(f8_woa_, hilo_woa);
            const int s_woa = sob.next_sob++;
            constexpr uint64_t kWoaGrpW = uint64_t(kOLora) * 4096ull;
            const uint64_t a_grp_bytes = uint64_t(hm_woa) * uint64_t(B) * 4096ull;
            const uint64_t c_grp_bytes = uint64_t(hm_woa) * uint64_t(B) * kOLora * 2ull;
            for (int gr = 0; gr < int(G_loc); ++gr) {
                pl.add_mme(tmpl_woa,
                           sc_.act_f8 + uint64_t(gr) * a_grp_bytes,
                           bf16_woa_addr_[l] + uint64_t(gr) * kWoaGrpW,
                           sc_.o_proj_grp + uint64_t(gr) * c_grp_bytes,
                           0,
                           (gr == 0) ? sob.last_sob : -1,
                           (gr == 0) ? sob.last_credits : 0u,
                           s_woa);
            }
            sob.last_sob = s_woa;
            sob.last_credits = tmpl_woa.signal_count * G_loc;

            DirectTpcTensor t_wq[5] = {
                t3(sc_.o_proj_grp, DType::BF16, kOLora, hm_woa * UB, G_loc),
                t2(f8_woa_scale_addr_[l], DType::F32, kOLora, G_loc),
                t2(sc_.dense_x_scale, DType::F32, 64, G_loc * UB),
                t2(sc_.act_f8, DType::U8, Wob_K, hm_wob * UB),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UB),
            };
            const uint32_t s_wq[1] = {4u | (hilo_woa ? 1u : 0u) | (hilo_wob ? 2u : 0u)};
            sob.add_tpc(pl, k_.woa_rescale_quant, t_wq, s_wq, UB);
            sob.add_mme(pl, pick_dp_f8(g_wob, hilo_wob), sc_.act_f8, bf16_wob_addr_[l], sc_.attn_out);
            if (use_tp4_dense_) {
                DirectTpcTensor t_wr[4] = {
                    t2(sc_.attn_out, DType::BF16, kDim, hm_wob * UB),
                    t1(f8_wob_scale_addr_[l], DType::F32, kDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UB),
                    t2(sc_.attn_out_part, DType::BF16, kDim, UB),
                };
                const uint32_t s_wr[1] = {hilo_wob ? 1u : 0u};
                sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u * UB, /*is_final=*/true);
                return;
            }
        } else if (use_hbm_fp8_dense_) {
            // B == 1 or B == 2: f8_col_gemm avoids woa_transpose & computes exact F32 c_scale for wo_a, then MME for wo_b!
            const uint32_t s_inv[1] = {f32_bits(0.0625f)};
            DirectTpcTensor t_woa[4] = {
                t3(sc_.o, DType::BF16, 4096, G_loc, UB),
                t3(bf16_woa_addr_[l], DType::U8, kOLora, 4096, G_loc),
                t2(f8_woa_scale_addr_[l], DType::F32, kOLora, G_loc),
                t3(sc_.o_proj, DType::BF16, kOLora, G_loc, UB),
            };
            sob.add_tpc(pl, k_.f8_col_gemm, t_woa, s_inv, uint32_t(kOLora / 256) * G_loc * tb4);
            DirectTpcTensor t_op8[3] = {
                t3(sc_.o_proj, DType::BF16, Wob_K, UB, 1),
                t3(sc_.act_f8, DType::U8, Wob_K, hm_wob * UB, 1),
                t3(sc_.dense_x_scale_b, DType::F32, 64, UB, 1),
            };
            sob.add_tpc(pl, hilo_wob ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_op8, {}, UB);
            sob.add_mme(pl, pick_dp_f8(g_wob, hilo_wob), sc_.act_f8, bf16_wob_addr_[l], sc_.attn_out);
            if (use_tp4_dense_) {
                DirectTpcTensor t_wr[4] = {
                    t2(sc_.attn_out, DType::BF16, kDim, hm_wob * UB),
                    t1(f8_wob_scale_addr_[l], DType::F32, kDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UB),
                    t2(sc_.attn_out_part, DType::BF16, kDim, UB),
                };
                const uint32_t s_wr[1] = {hilo_wob ? 1u : 0u};
                sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u * UB, /*is_final=*/true);
                return;
            }
        } else if (use_hbm_bf16_dense_ && (B == 4 || B == 8 || (B == 16 && mme_woa_v4b_t16_.signal_count > 0))) {
            // Track S S4: V4B dual row-interleaved BF16 MME eliminates woa_transpose + G_loc loop (100% lossless).
            const MmeTemplate& tmpl_woa = (B == 4) ? mme_woa_v4b_t4_ : ((B == 8) ? mme_woa_v4b_t8_ : mme_woa_v4b_t16_);
            sob.add_mme(pl, tmpl_woa, sc_.o, bf16_woa_addr_[l], sc_.o_proj);

            const MmeTemplate& tmpl_wob = use_tp4_dense_
                                              ? ((B == 4) ? mme_wob_tp4_t4_ : ((B == 8) ? mme_wob_tp4_t8_ : mme_wob_tp4_t16_))
                                              : ((B == 4) ? mme_wob_t4_ : ((B == 8) ? mme_wob_t8_ : mme_wob_t16_));
            sob.add_mme(pl, tmpl_wob, sc_.o_proj, bf16_wob_addr_[l], wob_dst, /*is_final=*/use_tp4_dense_);
            if (use_tp4_dense_) return;
        } else if (dedup_shared_hbm_) {
            DirectTpcTensor t_woa[3] = {
                t3(sc_.o, DType::BF16, 4096, G_loc, UB),
                t3(bf16_woa_addr_[l], DType::BF16, kOLora, 4096, G_loc),
                t3(sc_.o_proj, DType::BF16, kOLora, G_loc, UB),
            };
            sob.add_tpc(pl, k_.bf16_col_gemm, t_woa, {}, uint32_t(kOLora / 128) * G_loc * tb4);
            if (B <= 4) {
                sob.add_mme(pl, use_tp4_dense_ ? mme_wob_tp4_t4_ : mme_wob_t4_,
                            sc_.o_proj, bf16_wob_addr_[l], wob_dst, /*is_final=*/use_tp4_dense_);
            } else {
                DirectTpcTensor t_wob[3] = {
                    t3(sc_.o_proj, DType::BF16, Wob_K, 1, UB),
                    t3(bf16_wob_addr_[l], DType::BF16, kDim, Wob_K, 1),
                    t3(wob_dst, DType::BF16, kDim, 1, UB),
                };
                sob.add_tpc(pl, k_.bf16_col_gemm, t_wob, {}, uint32_t(kDim / 128) * tb4, /*is_final=*/use_tp4_dense_);
            }
            if (use_tp4_dense_) return;
        } else {
            DirectTpcTensor t_woa[4] = {
                t3(sc_.o, DType::BF16, 4096, G_loc, UB),
                t3(shared_w_->addr(lp + ".attn.wo_a.w"), DType::U8, kOLora, 4096, G_loc),
                t3(shared_w_->addr(lp + ".attn.wo_a.s"), DType::U8, kOLora, 4096 / 32, G_loc),
                t3(sc_.o_proj, DType::BF16, kOLora, G_loc, UB),
            };
            sob.add_tpc(pl, k_.mxfp8_gemm_b, t_woa, {}, uint32_t(kOLora / 256) * G_loc * tb4);

            if (use_hbm_bf16_dense_ && B == 2) {
                sob.add_mme(pl, use_tp4_dense_ ? mme_wob_tp4_t4_ : mme_wob_t4_,
                            sc_.o_proj, bf16_wob_addr_[l], wob_dst, /*is_final=*/use_tp4_dense_);
            } else {
                DirectTpcTensor t_wob[4] = {
                    t3(sc_.o_proj, DType::BF16, Wob_K, 1, UB),
                    t3(shared_w_->addr(lp + ".attn.wo_b.w"), DType::U8, kDim, Wob_K, 1),
                    t3(shared_w_->addr(lp + ".attn.wo_b.s"), DType::U8, kDim, Wob_K / 32, 1),
                    t3(wob_dst, DType::BF16, kDim, 1, UB),
                };
                sob.add_tpc(pl, k_.mxfp8_gemm_b, t_wob, {}, uint32_t(kDim / 256) * tb4, /*is_final=*/use_tp4_dense_);
            }
            if (use_tp4_dense_) return;
        }

        if (use_hbm_fp8_dense_) {
            DirectTpcTensor t_hp[8] = {
                t2(sc_.attn_out, DType::BF16, kDim, hm_wob * UB),
                t2(sc_.attn_out, DType::BF16, kDim, UB),
                t3(sc_.h, DType::BF16, kDim, 4, UB),
                t2(sc_.hc_post, DType::F32, 4, UB),
                t2(sc_.hc_comb, DType::F32, 16, UB),
                t3(sc_.h, DType::BF16, kDim, 4, UB),
                t1(f8_wob_scale_addr_[l], DType::F32, kDim),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UB),
            };
            const uint32_t s_hp[2] = {0u, hilo_wob ? 1u : 0u};
            sob.add_tpc(pl, k_.hc_post_f8, t_hp, s_hp, 40u * UB);
        } else {
            DirectTpcTensor t_hp[6] = {
                t2(sc_.attn_out, DType::BF16, kDim, UB),
                t2(sc_.attn_out, DType::BF16, kDim, UB),
                t3(sc_.h, DType::BF16, kDim, 4, UB),
                t2(sc_.hc_post, DType::F32, 4, UB),
                t2(sc_.hc_comb, DType::F32, 16, UB),
                t3(sc_.h, DType::BF16, kDim, 4, UB),
            };
            const uint32_t s_hp[1] = {0u};
            sob.add_tpc(pl, k_.hc_post, t_hp, s_hp, 40u * UB);
        }
    }

    // 6. HC FFN mixes + Sinkhorn + hc_pre + ffn_norm -> x_norm [5120, B] (FINAL stage before AllGather || Shared!)
    {
        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, UB),
            t2(shared_w_->addr(lp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 24, UB),
        };
        const uint32_t s_mp[1] = {f32_bits(kNormEps)};
        sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * ((UB + 5u) / 6u));

        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, UB),
            t2(sc_.pre_mix_b, DType::F32, 4, UB),
            t2(sc_.hc_mixes, DType::F32, 24, UB),
            t1(shared_w_->addr(lp + ".hc_ffn.scale"), DType::F32, 3),
            t1(shared_w_->addr(lp + ".hc_ffn.base"), DType::F32, 24),
            t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UB),
            t2(sc_.pre_mix_a, DType::F32, 4, UB),
            t2(sc_.hc_post, DType::F32, 4, UB),
            t2(sc_.hc_comb, DType::F32, 16, UB),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UB, /*is_final=*/true);
    }
}

void Dsv41Engine::emit_dp_layer_post_attn(DirectPlan& pl, int l, int B_local) {
    emit_layer_post_attn(pl, l, B_local,
                         is_dp2_tp4() ? dp2_tp4_att_ag(B_local) : tp4_use_ag(B_local),
                         /*include_moe=*/false,
                         is_dp2_tp4() ? tp_size_ : 0);
}

void Dsv41Engine::emit_layer_dp_moe_glob(DirectPlan& pl, int l, int T_glob, uint64_t x_in_addr, uint64_t y_out_addr) {
    const std::string lp = "l" + std::to_string(l);
    const int e_loc = ep_local_experts();
    const int e_start = ep_e_start_default();
    const uint32_t UG = uint32_t(T_glob);
    const uint32_t tg4 = uint32_t((T_glob + 3) / 4);
    SobTracker sob;

    const bool has_hbm_fp8 = (fp8_w13_addr_[l] != 0);
    const bool use_moe_mme = !use_moe_fp8_143_ && has_hbm_fp8 && T_glob >= moe_mme_min_tg_ && (T_glob == 32 || T_glob == 64);

    // 1. Router gate.w (MME) + optional concurrent BF16->FP8_152 pre-cast on TPC (zero critical-path cost!)
    int s_ready_gather = -1;
    uint32_t cred_ready_gather = 0;
    {
        const MmeTemplate* gt_tmpl = nullptr;
        if (T_glob == 8) gt_tmpl = &mme_gate_t8_;
        else if (T_glob == 16) gt_tmpl = &mme_gate_t16_;
        else if (T_glob == 32) gt_tmpl = &mme_gate_t32_;
        else if (T_glob == 64) gt_tmpl = &mme_gate_t64_;

        if (gt_tmpl != nullptr) {
            const int s_gate = sob.next_sob++;
            pl.add_mme(*gt_tmpl, x_in_addr, shared_w_->addr(lp + ".gate.w"), sc_.gate_logits, 0,
                       /*wait_sob=*/-1, /*wait_target=*/0, /*sig_sob=*/s_gate);
            sob.last_sob = s_gate;
            sob.last_credits = gt_tmpl->signal_count;

            if (use_moe_mme) {
                s_ready_gather = sob.next_sob++;
                DirectTpcTensor t_cast[2] = {
                    t2(x_in_addr, DType::BF16, kDim, UG),
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                };
                // Runs on TPC concurrently while MME computes d_gate (~10 us hidden behind 14.5 us MME)!
                cred_ready_gather += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UG,
                                                      -1, 0, s_ready_gather);
            }
        } else {
            DirectTpcTensor t_gt[3] = {
                t2(x_in_addr, DType::BF16, kDim, UG),
                t2(shared_w_->addr(lp + ".gate.w"), DType::BF16, kDim, kNumExperts),
                t2(sc_.gate_logits, DType::F32, kNumExperts, UG),
            };
            const uint32_t s_one[1] = {f32_bits(1.0f)};
            sob.add_tpc(pl, (T_glob >= 4) ? k_.bf16_gemm4 : k_.bf16_gemv_f32, t_gt, s_one,
                        (T_glob >= 4) ? (uint32_t(kNumExperts) * tg4) : (uint32_t(kNumExperts) * UG));
        }
    }

    // 2. route_gate -> idx_local [6, T_glob], top_w [6, T_glob]
    {
        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), eplb_route_e_start(l, T_glob, uint32_t(e_start)), uint32_t(e_loc)};
        if (dyn_chunk_has_vl_ && bias_vl_buf_) {
            if (ep4_eplb_active_) {
                DirectTpcTensor t_rg[8] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, UG),
                    t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                    t1(bias_vl_addr(l), DType::F32, kNumExperts),
                    t1(vl_mask_addr(), DType::I32, UG),
                    t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                    t2(sc_.idx_local, DType::I32, kTopK, UG),
                    t2(sc_.top_w, DType::F32, kTopK, UG),
                    t2(sc_.idx_glob, DType::I32, kTopK, UG),
                };
                if (s_ready_gather >= 0) {
                    cred_ready_gather += sob.add_tpc_into(pl, k_.route_gate_eplb_vl, t_rg, s_rg, UG,
                                                          sob.last_sob, sob.last_credits, s_ready_gather);
                    sob.last_sob = s_ready_gather;
                    sob.last_credits = cred_ready_gather;
                } else {
                    sob.add_tpc(pl, k_.route_gate_eplb_vl, t_rg, s_rg, UG);
                }
            } else {
                DirectTpcTensor t_rg[7] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, UG),
                    t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                    t1(bias_vl_addr(l), DType::F32, kNumExperts),
                    t1(vl_mask_addr(), DType::I32, UG),
                    t2(sc_.idx_local, DType::I32, kTopK, UG),
                    t2(sc_.top_w, DType::F32, kTopK, UG),
                    t2(sc_.idx_glob, DType::I32, kTopK, UG),
                };
                if (s_ready_gather >= 0) {
                    cred_ready_gather += sob.add_tpc_into(pl, k_.route_gate_vl, t_rg, s_rg, UG,
                                                          sob.last_sob, sob.last_credits, s_ready_gather);
                    sob.last_sob = s_ready_gather;
                    sob.last_credits = cred_ready_gather;
                } else {
                    sob.add_tpc(pl, k_.route_gate_vl, t_rg, s_rg, UG);
                }
            }
        } else if (ep4_eplb_active_) {
            DirectTpcTensor t_rg[6] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, UG),
                t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t2(sc_.top_w, DType::F32, kTopK, UG),
                t2(sc_.idx_glob, DType::I32, kTopK, UG),
            };
            if (s_ready_gather >= 0) {
                cred_ready_gather += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, UG,
                                                      sob.last_sob, sob.last_credits, s_ready_gather);
                sob.last_sob = s_ready_gather;
                sob.last_credits = cred_ready_gather;
            } else {
                sob.add_tpc(pl, k_.route_gate_eplb, t_rg, s_rg, UG);
            }
        } else {
            DirectTpcTensor t_rg[5] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, UG),
                t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t2(sc_.top_w, DType::F32, kTopK, UG),
                t2(sc_.idx_glob, DType::I32, kTopK, UG),
            };
            if (s_ready_gather >= 0) {
                cred_ready_gather += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UG,
                                                      sob.last_sob, sob.last_credits, s_ready_gather);
                sob.last_sob = s_ready_gather;
                sob.last_credits = cred_ready_gather;
            } else {
                sob.add_tpc(pl, k_.route_gate, t_rg, s_rg, UG);
            }
        }
    }

    // 3..6: Routed MoE Dispatch:
    //   - Path A (use_moe_mme): Zero-Dequant 865 TFLOPS Direct FP8_152 MME on all 48 experts (2.2 TB/s, ZERO skew!)
    //   - Path B (use_hbm_fp8_moe_, smaller T_glob): Zero-Spill Grouped FP8_152 TPC (h8_vmoe_up + h8_vmoe_dn)
    //   - Path C (EP4 fallback): Grouped MXFP4 TPC (mxfp4_vmoe_up + mxfp4_vmoe_dn)
    if (use_moe_mme) {
        const uint32_t m_cap = uint32_t(T_glob);  // overflow-proof even on all-identical prompts!
        const MmeTemplate& t_m13 = (T_glob == 32) ? mme_moe13_fp8_t32_ : mme_moe13_fp8_t64_;
        const MmeTemplate& t_m2  = (T_glob == 32) ? mme_moe2_fp8_t32_  : mme_moe2_fp8_t64_;

        // Gather pre-cast x_glob_fp8 -> x_exp[48, m_cap, 5120] + exp_cnt + exp_tw + tok_em (paired 2-exp/pass!)
        DirectTpcTensor t_ga[7] = {
            t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UG),
            t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
            t3(sc_.moe_x_exp, DType::U8, kDim, m_cap, uint32_t(e_loc)),
            t2(sc_.moe_exp_cnt, DType::I32, 64, uint32_t(e_loc)),
            t2(sc_.moe_exp_tw, DType::F32, 256, uint32_t(e_loc)),
            t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
        };
        const uint32_t s_mcap[1] = {m_cap};
        sob.add_tpc(pl, k_.moe_mme_gather, t_ga, s_mcap, uint32_t(e_loc));

        // 48 back-to-back Direct FP8_152 MME w13 (ONE coalesced MME stage, zero inter-expert barriers!)
        const int s_w13 = sob.next_sob++;
        const uint64_t x_stride = uint64_t(m_cap) * kDim;
        const uint64_t w13_stride = uint64_t(2 * kInterDim) * kDim;
        const uint64_t y13_stride = uint64_t(m_cap) * (2 * kInterDim) * 2;
        for (int e = 0; e < e_loc; ++e) {
            pl.add_mme(t_m13,
                       sc_.moe_x_exp + uint64_t(e) * x_stride,
                       fp8_w13_addr_[l] + uint64_t(e) * w13_stride,
                       sc_.moe_y_w13 + uint64_t(e) * y13_stride,
                       0,
                       (e == 0) ? sob.last_sob : -1,
                       (e == 0) ? sob.last_credits : 0u,
                       s_w13);
        }
        sob.last_sob = s_w13;
        sob.last_credits = t_m13.signal_count * uint32_t(e_loc);

        // 24-TPC Clamped SwiGLU * top_w + natural FP8_152 cast (3x sliced across 144 work items for anti-straggler!)
        DirectTpcTensor t_sw[4] = {
            t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, m_cap, uint32_t(e_loc)),
            t2(sc_.moe_exp_cnt, DType::I32, 64, uint32_t(e_loc)),
            t2(sc_.moe_exp_tw, DType::F32, 256, uint32_t(e_loc)),
            t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap, uint32_t(e_loc)),
        };
        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
        sob.add_tpc(pl, k_.moe_mme_swiglu, t_sw, s_lim, 3u * uint32_t(e_loc));

        // 48 back-to-back Direct FP8_152 MME w2 (ONE coalesced MME stage, zero inter-expert barriers!)
        const int s_w2 = sob.next_sob++;
        const uint64_t a_stride = uint64_t(m_cap) * kInterDim;
        const uint64_t w2_stride = uint64_t(kDim) * kInterDim;
        const uint64_t y2_stride = uint64_t(m_cap) * kDim * 2;
        for (int e = 0; e < e_loc; ++e) {
            pl.add_mme(t_m2,
                       sc_.moe_act_exp + uint64_t(e) * a_stride,
                       fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                       sc_.moe_y_w2 + uint64_t(e) * y2_stride,
                       0,
                       (e == 0) ? sob.last_sob : -1,
                       (e == 0) ? sob.last_credits : 0u,
                       s_w2);
        }
        sob.last_sob = s_w2;
        sob.last_credits = t_m2.signal_count * uint32_t(e_loc);

        // 24-TPC F32 reduce + 256-col de-interleave (grid = UG tokens -> 20x fewer scalar loads!)
        const bool f32_moe = !use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1);
        DirectTpcTensor t_rd[4] = {
            t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap, uint32_t(e_loc)),
            t2(sc_.idx_local, DType::I32, kTopK, UG),
            t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
            t2(y_out_addr, f32_moe ? DType::F32 : DType::BF16, kDim, UG),
        };
        const uint32_t g_sh = (UG >= 48u) ? 1u : 0u;
        const uint32_t s_rd[1] = {g_sh | (f32_moe ? 0x400u : 0u)};
        sob.add_tpc(pl, k_.moe_mme_reduce, t_rd, s_rd, UG << g_sh, /*is_final=*/true);
        return;
    }

    if (use_tp_moe()) {
        const uint32_t F_loc = moe_inter_dim();
        const uint32_t F_act = (F_loc + 127u) & ~127u;  // 256B-aligned stride in sc_.moe_act (0 cross-TPC cacheline race!)
        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
        const bool f32_moe = (!use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1)) || dp2_moe_f32();
        const uint32_t s_f32[1] = {f32_moe ? 1u : 0u};
        const uint32_t ng_up = (2u * F_loc + 255u) / 256u;
        const uint32_t up_grid = 24u * ((ng_up * uint32_t(kTopK) * UG + 23u) / 24u);
        if (use_tp_w13_tb() && has_hbm_fp8 && use_moe_fp8_143_) {
            if (layer_uses_wht64(l)) {
                throw std::logic_error("dsv41: fail-closed: f8_moe_up_tp does not support WHT rotation");
            }
            DirectTpcTensor t_up[6] = {
                t2(x_in_addr, DType::BF16, kDim, UG),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t2(sc_.top_w, DType::F32, kTopK, UG),
                t3(fp8_w13_addr_[l], DType::U8, kDim, 2u * F_loc, e_loc),
                t2(w13_c_scale_addr_[l], DType::BF16, 2u * F_loc, e_loc),
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, UG),
            };
            sob.add_tpc(pl, k_.f8_moe_up_tp, t_up, s_lim, (F_act / 128u) * uint32_t(kTopK) * UG);
        } else if (has_hbm_fp8 && use_moe_fp8_143_) {
            DirectTpcTensor t_up[6] = {
                t2(x_in_addr, DType::BF16, kDim, UG),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t2(sc_.top_w, DType::F32, kTopK, UG),
                t3(fp8_w13_addr_[l], DType::U8, 2u * F_loc, kDim, e_loc),
                t2(w13_c_scale_addr_[l], DType::BF16, 2u * F_loc, e_loc),
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, UG),
            };
            if (layer_wht_rot(l) == WhtRotBlockSize::Wht32) {
                throw std::logic_error("dsv41: fail-closed: f8_moe_up does not support WHT-32 (rot=2)");
            }
            const uint32_t s_lim_l[1] = {f32_bits(layer_uses_wht64(l) ? -kSwigluLimit : kSwigluLimit)};
            sob.add_tpc(pl, k_.f8_moe_up, t_up, s_lim_l, up_grid);
        } else {
            DirectTpcTensor t_up[6] = {
                t2(x_in_addr, DType::BF16, kDim, UG),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t2(sc_.top_w, DType::F32, kTopK, UG),
                t3(expert_w_->addr(lp + ".moe.w13.w"), DType::U8, 2u * F_loc, kDim / 2, e_loc),
                t3(expert_w_->addr(lp + ".moe.w13.s"), DType::U8, 2u * F_loc, kDim / 32, e_loc),
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, UG),
            };
            sob.add_tpc(pl, k_.mxfp4_moe_up, t_up, s_lim, up_grid);
        }
        if (has_hbm_fp8 && use_moe_fp8_143_) {
            DirectTpcTensor t_dn[5] = {
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, UG),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t3(fp8_w2_addr_[l], DType::U8, kDim, F_loc, e_loc),
                t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
                t2(y_out_addr, f32_moe ? DType::F32 : DType::BF16, kDim, UG),
            };
            sob.add_tpc(pl, k_.f8_moe_dn, t_dn, s_f32, 20u * UG, /*is_final=*/true);
        } else {
            DirectTpcTensor t_dn[5] = {
                t3(sc_.moe_act, DType::BF16, F_act, kTopK, UG),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t3(expert_w_->addr(lp + ".moe.w2.w"), DType::U8, kDim, F_loc / 2, e_loc),
                t3(expert_w_->addr(lp + ".moe.w2.s"), DType::U8, kDim, F_loc / 32, e_loc),
                t2(y_out_addr, f32_moe ? DType::F32 : DType::BF16, kDim, UG),
            };
            sob.add_tpc(pl, k_.mxfp4_moe_dn, t_dn, s_f32, 20u * UG, /*is_final=*/true);
        }
        return;
    }

    // 3. Grouped MoE Planner (1 TPC: deduplicates local experts into cnt=1..4 groups sorted descending!)
    validate_ep_only_vmoe_allowed(use_tp_moe(), use_tp_w13_tb(), "layer_emit:grouped_moe");
    {
        DirectTpcTensor t_mp[3] = {
            t2(sc_.idx_local, DType::I32, kTopK, UG),
            t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4),
            t1(sc_.moe_meta, DType::I32, 64),
        };
        const uint32_t s_eloc[1] = {uint32_t(e_loc)};
        sob.add_tpc(pl, k_.moe_plan, t_mp, s_eloc, 1u);
    }

    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    if (has_hbm_fp8 && use_moe_fp8_143_) {
        // 4. Zero-Spill Grouped Per-Channel FP8_143 Gate+Up+SwiGLU*top_w (24-TPC dynamic round-robin)
        DirectTpcTensor t_up[7] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UG),
            t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, e_loc),
            t2(w13_c_scale_addr_[l], DType::BF16, 2 * kInterDim, e_loc),
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG),
        };
        if (layer_wht_rot(l) == WhtRotBlockSize::Wht32) {
            throw std::logic_error("dsv41: fail-closed: f8_vmoe_up does not support WHT-32 (rot=2)");
        }
        const uint32_t s_lim_l[1] = {f32_bits(layer_uses_wht64(l) ? -kSwigluLimit : kSwigluLimit)};
        sob.add_tpc(pl, k_.f8_vmoe_up, t_up, s_lim_l, 24u);

        // 5. Zero-Spill Grouped Per-Channel FP8_143 Down -> y_moe_grp [5120, 6, T_glob]
        DirectTpcTensor t_dn[6] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG),
            t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, e_loc),
            t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UG),
        };
        sob.add_tpc(pl, k_.f8_vmoe_dn, t_dn, {}, 24u);
    } else if (has_hbm_fp8) {
        // 4. Zero-Spill Grouped FP8_152 Gate+Up+SwiGLU*top_w (24-TPC dynamic round-robin)
        DirectTpcTensor t_up[6] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UG),
            t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, e_loc),
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG),
        };
        sob.add_tpc(pl, k_.h8_vmoe_up, t_up, s_lim, 24u);

        // 5. Zero-Spill Grouped FP8_152 Down -> y_moe_grp [5120, 6, T_glob]
        DirectTpcTensor t_dn[5] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG),
            t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, e_loc),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UG),
        };
        sob.add_tpc(pl, k_.h8_vmoe_dn, t_dn, {}, 24u);
    } else {
        // 4. Grouped MXFP4 Gate+Up+SwiGLU*top_w (EP4 fallback)
        DirectTpcTensor t_up[7] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UG),
            t3(expert_w_->addr(lp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, e_loc),
            t3(expert_w_->addr(lp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, e_loc),
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_up, t_up, s_lim, 24u);

        // 5. Grouped MXFP4 Down (EP4 fallback)
        DirectTpcTensor t_dn[6] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG),
            t2(sc_.moe_grp, DType::I32, moe_grp_cap_, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(expert_w_->addr(lp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, e_loc),
            t3(expert_w_->addr(lp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, e_loc),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UG),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_dn, t_dn, {}, 24u);
    }

    // 6. Fast 24-TPC MoE local reduce -> y_out_addr [5120, T_glob] (FINAL stage signaling SM3 LongSO for ReduceScatter!)
    {
        const bool f32_moe = (!use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1)) || dp2_moe_f32();
        DirectTpcTensor t_rd[3] = {
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UG),
            t2(sc_.idx_local, DType::I32, kTopK, UG),
            t2(y_out_addr, f32_moe ? DType::F32 : DType::BF16, kDim, UG),
        };
        const uint32_t s_rd[1] = {f32_moe ? 2u : 0u};
        sob.add_tpc(pl, k_.moe_reduce, t_rd, s_rd, 20u * UG, /*is_final=*/true);
    }
}

const MmeTemplate& Dsv41Engine::pick_f8_sh_mme(const DenseF8Mmes& g, int T) const {
    const int M = use_fp8_sh_hilo_ ? (2 * T) : T;
    switch (M) {
        case 1:   return g.t1;
        case 2:   return g.t2;
        case 4:   return g.t4;
        case 6:   return g.t6;
        case 8:   return g.t8;
        case 12:  return g.t12;
        case 16:  return g.t16;
        case 24:  return g.t24;
        case 32:  return g.t32;
        case 48:  return g.t48;
        case 96:  return g.t96;
        case 128: return g.p128;
        case 192: return g.t192;
        case 256: return g.p256;
        case 512: return g.p512;
        default:
            throw std::invalid_argument("dsv41: unsupported shared FP8 M=" + std::to_string(M));
    }
}

void Dsv41Engine::emit_layer_shared(DirectPlan& pl, int l, int T, bool add_to_ymoe, uint64_t y_dst_override) {
    const std::string lp = "l" + std::to_string(l);
    const uint32_t UT = uint32_t(T);
    const uint32_t tb4 = uint32_t((T + 3) / 4);
    const bool use_bm = (T >= 2);
    const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
    const uint32_t Sh_in  = uint32_t(tp4_sh_inter());
    const DenseF8Mmes& g_sh13 = use_tp4_dense_ ? f8_sh13_tp4_ : f8_sh13_;
    const DenseF8Mmes& g_sh2  = use_tp4_dense_ ? f8_sh2_tp4_  : f8_sh2_;
    const bool do_add = add_to_ymoe && use_tp4_dense_;
    const uint64_t y_dst = y_dst_override ? y_dst_override : sc_.y_moe_part;
    SobTracker sob;

    const bool sh_hilo = layer_sh_hilo(l, T);
    auto emit_wob_add_final = [&](bool raw_f8_sout) {
        const bool dst_f32 = (y_dst_override != 0) && dp2_moe_f32();
        const uint32_t wr_flags = (raw_f8_sout ? (2u | (sh_hilo ? 1u : 0u)) : 4u) | (dst_f32 ? 8u : 0u);
        const uint32_t sout_rows = (raw_f8_sout && sh_hilo) ? (2u * UT) : UT;
        DirectTpcTensor t_wr[4] = {
            t2(sc_.s_out, DType::BF16, kDim, sout_rows),
            t1(raw_f8_sout ? f8_sh2_scale_addr_[l] : laddr_[l].ffn_norm, DType::F32, kDim),
            t2(sc_.sh_act_scale, DType::F32, 64u, UT),
            t2(y_dst, dst_f32 ? DType::F32 : DType::BF16, kDim, UT),
        };
        const uint32_t s_wr[1] = {wr_flags};
        sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u * UT, /*is_final=*/true);
    };

    if (use_fp8_shared_expert_) {
        const uint32_t sw_flags = (sh_hilo ? 1u : 0u) | (use_fp8_sh2_ ? 0u : 2u);
        if (is_exact_sh_mme_t(T)) {
            const uint32_t hm = sh_hilo ? 2u : 1u;
            const MmeTemplate& t_s13 = pick_ver_f8_sh(g_sh13, T, sh_hilo);
            DirectTpcTensor t_q[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_ffn_f8, DType::U8, kDim, hm * UT),
                t2(sc_.sh_x_scale, DType::F32, 64u, UT),
            };
            sob.add_tpc(pl, sh_hilo ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_q, {}, UT);
            sob.add_mme(pl, t_s13, sc_.x_ffn_f8, bf16_sh13_addr_[l], sc_.sh_y);
            DirectTpcTensor t_sw[5] = {
                t2(sc_.sh_y, DType::BF16, Sh_w13, hm * UT),
                t1(f8_sh13_scale_addr_[l], DType::F32, Sh_w13),
                t2(sc_.sh_x_scale, DType::F32, 64u, UT),
                use_fp8_sh2_ ? t2(sc_.sh_act_f8, DType::U8, Sh_in, hm * UT)
                             : t2(sc_.sh_act, DType::BF16, Sh_in, UT),
                t2(sc_.sh_act_scale, DType::F32, 64u, UT),
            };
            const uint32_t s_sw[2] = {f32_bits(kSwigluLimit), sw_flags};
            sob.add_tpc(pl, k_.sh_swiglu_f8, t_sw, s_sw, UT);
            if (use_fp8_sh2_) {
                sob.add_mme(pl, pick_ver_f8_sh(g_sh2, T, sh_hilo), sc_.sh_act_f8, bf16_sh2_addr_[l], sc_.s_out, /*is_final=*/!do_add);
                if (do_add) emit_wob_add_final(true);
            } else if (const MmeTemplate* t_s2 = pick_bf16_sh2_mme(T)) {
                sob.add_mme(pl, *t_s2, sc_.sh_act, bf16_sh2_addr_[l], sc_.s_out, /*is_final=*/!do_add);
                if (do_add) emit_wob_add_final(false);
            } else {
                DirectTpcTensor t_s2_tpc[3] = {
                    t3(sc_.sh_act, DType::BF16, Sh_in, 1, UT),
                    t3(bf16_sh2_addr_[l], DType::BF16, kDim, Sh_in, 1),
                    t3(sc_.s_out, DType::BF16, kDim, 1, UT),
                };
                sob.add_tpc(pl, k_.bf16_col_gemm, t_s2_tpc, {}, 40u * tb4, /*is_final=*/!do_add);
                if (do_add) emit_wob_add_final(false);
            }
            return;
        }
        const uint32_t s_inv[1] = {f32_bits(0.0625f)};
        DirectTpcTensor t_s13[4] = {
            t3(sc_.x_norm, DType::BF16, kDim, 1, UT),
            t3(bf16_sh13_addr_[l], DType::U8, Sh_w13, kDim, 1),
            t2(f8_sh13_scale_addr_[l], DType::F32, Sh_w13, 1),
            t3(sc_.sh_y, DType::BF16, Sh_w13, 1, UT),
        };
        sob.add_tpc(pl, k_.f8_col_gemm, t_s13, s_inv, (Sh_w13 / 256u) * tb4);
        DirectTpcTensor t_sw[2] = {
            t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
            t2(sc_.sh_act, DType::BF16, Sh_in, UT),
        };
        const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
        sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
        if (use_fp8_sh2_) {
            DirectTpcTensor t_s2[4] = {
                t3(sc_.sh_act, DType::BF16, Sh_in, 1, UT),
                t3(bf16_sh2_addr_[l], DType::U8, kDim, Sh_in, 1),
                t2(f8_sh2_scale_addr_[l], DType::F32, kDim, 1),
                t3(sc_.s_out, DType::BF16, kDim, 1, UT),
            };
            sob.add_tpc(pl, k_.f8_col_gemm, t_s2, s_inv, 20u * tb4, /*is_final=*/!do_add);
        } else {
            DirectTpcTensor t_s2[3] = {
                t3(sc_.sh_act, DType::BF16, Sh_in, 1, UT),
                t3(bf16_sh2_addr_[l], DType::BF16, kDim, Sh_in, 1),
                t3(sc_.s_out, DType::BF16, kDim, 1, UT),
            };
            sob.add_tpc(pl, k_.bf16_col_gemm, t_s2, {}, 40u * tb4, /*is_final=*/!do_add);
        }
        if (do_add) emit_wob_add_final(false);
        return;
    }

    if (use_hbm_bf16_dense_ && (T == 2 || T == 4 || T == 8 || (T == 16 && (use_tp4_dense_ ? mme_sh13_tp4_t16_ : mme_sh13_t16_).signal_count > 0) || (dedup_shared_hbm_ && T <= 8))) {
        const MmeTemplate& t_s13 = use_tp4_dense_
            ? ((T <= 4) ? mme_sh13_tp4_t4_ : ((T <= 8) ? mme_sh13_tp4_t8_ : mme_sh13_tp4_t16_))
            : ((T <= 4) ? mme_sh13_t4_     : ((T <= 8) ? mme_sh13_t8_     : mme_sh13_t16_));
        const MmeTemplate* t_s2 = pick_bf16_sh2_mme(T);
        sob.add_mme(pl, t_s13, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y);
        DirectTpcTensor t_sw[2] = {
            t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
            t2(sc_.sh_act, DType::BF16, Sh_in, UT),
        };
        const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
        sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
        sob.add_mme(pl, *t_s2, sc_.sh_act, bf16_sh2_addr_[l], sc_.s_out, /*is_final=*/!do_add);
        if (do_add) emit_wob_add_final(false);
        return;
    }

    if (dedup_shared_hbm_) {
        DirectTpcTensor t_s13[3] = {
            t3(sc_.x_norm, DType::BF16, kDim, 1, T),
            t3(bf16_sh13_addr_[l], DType::BF16, Sh_w13, kDim, 1),
            t3(sc_.sh_y, DType::BF16, Sh_w13, 1, T),
        };
        sob.add_tpc(pl, k_.bf16_col_gemm, t_s13, {}, (Sh_w13 / 128u) * tb4);
        DirectTpcTensor t_sw[2] = {
            t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
            t2(sc_.sh_act, DType::BF16, Sh_in, UT),
        };
        const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
        sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
        DirectTpcTensor t_s2[3] = {
            t3(sc_.sh_act, DType::BF16, Sh_in, 1, T),
            t3(bf16_sh2_addr_[l], DType::BF16, kDim, Sh_in, 1),
            t3(sc_.s_out, DType::BF16, kDim, 1, T),
        };
        sob.add_tpc(pl, k_.bf16_col_gemm, t_s2, {}, 40u * tb4, /*is_final=*/!do_add);
        if (do_add) emit_wob_add_final(false);
        return;
    }

    // Shared expert fused w13 + clamped SwiGLU (BM=4 weight reuse for T >= 2!)
    DirectTpcTensor t_sw13[4] = {
        t2(sc_.x_norm, DType::BF16, kDim, T),
        t2(shared_w_->addr(lp + ".shared.w13.w"), DType::U8, Sh_w13, kDim),
        t2(shared_w_->addr(lp + ".shared.w13.s"), DType::U8, Sh_w13, kDim / 32),
        t2(sc_.sh_act, DType::BF16, Sh_in, T),
    };
    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    sob.add_tpc(pl, use_bm ? k_.mxfp8_swiglu_b : k_.mxfp8_swiglu, t_sw13, s_lim,
                use_bm ? ((Sh_in / 128u) * tb4) : ((Sh_in / 128u) * UT));

    // Shared expert w2 -> s_out (BM=4 weight reuse for T >= 2!)
    DirectTpcTensor t_sw2[4] = {
        t3(sc_.sh_act, DType::BF16, Sh_in, 1, T),
        t3(shared_w_->addr(lp + ".shared.w2.w"), DType::U8, kDim, Sh_in, 1),
        t3(shared_w_->addr(lp + ".shared.w2.s"), DType::U8, kDim, Sh_in / 32, 1),
        t3(sc_.s_out, DType::BF16, kDim, 1, T),
    };
    sob.add_tpc(pl, use_bm ? k_.mxfp8_gemm_b : k_.mxfp8_gemv, t_sw2, {},
                use_bm ? (20u * tb4) : uint32_t(20 * T), /*is_final=*/!do_add);
    if (do_add) emit_wob_add_final(false);
}

void Dsv41Engine::emit_layer_shared_t1_up(DirectPlan& pl, int l) {
    const std::string lp = "l" + std::to_string(l);
    SobTracker sob;
    if (use_fp8_shared_expert_) {
        const bool sh_hilo = layer_sh_hilo(l, 1);
        const uint32_t hm = sh_hilo ? 2u : 1u;
        const uint32_t sw_flags = (sh_hilo ? 1u : 0u) | (use_fp8_sh2_ ? 0u : 2u);
        const MmeTemplate& t_s13 = pick_ver_f8_sh(f8_sh13_, 1, sh_hilo);
        DirectTpcTensor t_q[3] = {
            t2(sc_.x_norm, DType::BF16, kDim, 1u),
            t2(sc_.x_ffn_f8, DType::U8, kDim, hm),
            t2(sc_.sh_x_scale, DType::F32, 64u, 1u),
        };
        sob.add_tpc(pl, sh_hilo ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_q, {}, 1u);
        sob.add_mme(pl, t_s13, sc_.x_ffn_f8, bf16_sh13_addr_[l], sc_.sh_y);
        DirectTpcTensor t_sw[5] = {
            t2(sc_.sh_y, DType::BF16, 2 * kInterDim, hm),
            t1(f8_sh13_scale_addr_[l], DType::F32, 2 * kInterDim),
            t2(sc_.sh_x_scale, DType::F32, 64u, 1u),
            use_fp8_sh2_ ? t2(sc_.sh_act_f8, DType::U8, kInterDim, hm)
                         : t2(sc_.sh_act, DType::BF16, kInterDim, 1u),
            t2(sc_.sh_act_scale, DType::F32, 64u, 1u),
        };
        const uint32_t s_sw[2] = {f32_bits(kSwigluLimit), sw_flags};
        sob.add_tpc(pl, k_.sh_swiglu_f8, t_sw, s_sw, 1u, /*is_final=*/true);
        return;
    }
    if (dedup_shared_hbm_) {
        sob.add_mme(pl, mme_sh13_t4_, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y);
        DirectTpcTensor t_sw[2] = {
            t2(sc_.sh_y, DType::BF16, 2 * kInterDim, 1u),
            t2(sc_.sh_act, DType::BF16, kInterDim, 1u),
        };
        const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
        sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, 18u, /*is_final=*/true);
        return;
    }
    DirectTpcTensor t_sw13[4] = {
        t2(sc_.x_norm, DType::BF16, kDim, 1),
        t2(shared_w_->addr(lp + ".shared.w13.w"), DType::U8, 2 * kInterDim, kDim),
        t2(shared_w_->addr(lp + ".shared.w13.s"), DType::U8, 2 * kInterDim, kDim / 32),
        t2(sc_.sh_act, DType::BF16, kInterDim, 1),
    };
    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    sob.add_tpc(pl, k_.mxfp8_swiglu, t_sw13, s_lim, 18u, /*is_final=*/true);
}

void Dsv41Engine::emit_layer_shared_t1_dn(DirectPlan& pl, int l) {
    const std::string lp = "l" + std::to_string(l);
    SobTracker sob;
    if (use_fp8_sh2_) {
        sob.add_mme(pl, pick_ver_f8_sh(f8_sh2_, 1, layer_sh_hilo(l, 1)), sc_.sh_act_f8, bf16_sh2_addr_[l], sc_.s_out, /*is_final=*/true);
        return;
    }
    if (dedup_shared_hbm_) {
        sob.add_mme(pl, mme_sh2_t4_, sc_.sh_act, bf16_sh2_addr_[l], sc_.s_out, /*is_final=*/true);
        return;
    }
    DirectTpcTensor t_sw2[4] = {
        t3(sc_.sh_act, DType::BF16, kInterDim, 1, 1),
        t3(shared_w_->addr(lp + ".shared.w2.w"), DType::U8, kDim, kInterDim, 1),
        t3(shared_w_->addr(lp + ".shared.w2.s"), DType::U8, kDim, kInterDim / 32, 1),
        t3(sc_.s_out, DType::BF16, kDim, 1, 1),
    };
    sob.add_tpc(pl, k_.mxfp8_gemv, t_sw2, {}, 20u, /*is_final=*/true);
}

void Dsv41Engine::emit_layer_post_moe(DirectPlan& pl, int l, int T, bool f32_moe_sum,
                                      bool fp8_sh2, int c_scale_tag, bool ag_reduce, bool comb_tr,
                                      int sh_hilo_override, bool deinter_sub, bool no_aux,
                                      uint64_t y_sum_override, bool add_tbo_tags) {
    const uint64_t y_sum_addr = y_sum_override ? y_sum_override : sc_.y_moe_sum;
    if (fp8_sh2 && !no_aux) {
        const bool sh_hilo = (sh_hilo_override >= 0) ? (sh_hilo_override != 0) : layer_sh_hilo(l, T);
        const uint32_t hm = sh_hilo ? 2u : 1u;
        const uint32_t add_aux_bits = 5u | (f32_moe_sum ? 2u : 0u) | (comb_tr ? 8u : 0u) |
                                      (deinter_sub ? 16u : 0u);  // bit0=aux, bit1=f32_sub, bit2=scale_aux(sh2), bit3=comb_tr, bit4=1Cat deinterleave (orthogonal to f32_sub!)
        const int tt_hp[8] = {
            add_tbo_tags ? TboPatchTag::kYMoeSum : -1,
            add_tbo_tags ? TboPatchTag::kSOut : -1,
            add_tbo_tags ? TboPatchTag::kH : -1,
            add_tbo_tags ? TboPatchTag::kHcPost : -1,
            add_tbo_tags ? TboPatchTag::kHcComb : -1,
            add_tbo_tags ? TboPatchTag::kH : -1,
            c_scale_tag,
            add_tbo_tags ? TboPatchTag::kShActScale : -1,
        };
        DirectTpcTensor t_hp[8] = {
            t2(y_sum_addr, f32_moe_sum ? DType::F32 : DType::BF16, kDim, T),
            t2(sc_.s_out, DType::BF16, kDim, hm * uint32_t(T)),
            t3(sc_.h, DType::BF16, kDim, 4, T),
            t2(sc_.hc_post, DType::F32, 4, T),
            comb_tr ? t2(sc_.hc_comb, DType::F32, T, 16) : t2(sc_.hc_comb, DType::F32, 16, T),
            t3(sc_.h, DType::BF16, kDim, 4, T),
            t1(f8_sh2_scale_addr_[l], DType::F32, kDim),
            t2(sc_.sh_act_scale, DType::F32, 64u, uint32_t(T)),
        };
        const uint32_t s_hp[2] = {add_aux_bits, sh_hilo ? 1u : 0u};
        pl.add_tpc_grid(k_.hc_post_f8, t_hp, s_hp, {uint32_t(40 * T), 1, 1, 1, 1},
                        0, 24, -1, 0, -1, 0xa,
                        (c_scale_tag >= 0 || add_tbo_tags) ? std::span<const int>(tt_hp, 8) : std::span<const int>{});
        return;
    }
    const bool do_ag = ag_reduce && (cfg_.world_size > 1);
    const DType sub_dt = f32_moe_sum ? DType::F32 : DType::BF16;
    DirectTpcTensor t_sub = do_ag ? t3(sc_.y_moe_ag, sub_dt, kDim, T, cfg_.world_size)
                                  : t2(y_sum_addr, sub_dt, kDim, T);
    DirectTpcTensor t_hp[6] = {
        t_sub,
        t2(sc_.s_out, DType::BF16, kDim, T),
        t3(sc_.h, DType::BF16, kDim, 4, T),
        t2(sc_.hc_post, DType::F32, 4, T),
        comb_tr ? t2(sc_.hc_comb, DType::F32, T, 16) : t2(sc_.hc_comb, DType::F32, 16, T),
        t3(sc_.h, DType::BF16, kDim, 4, T),
    };
    const int tt_hp6[6] = {
        (add_tbo_tags && !do_ag) ? TboPatchTag::kYMoeSum : -1,
        add_tbo_tags ? TboPatchTag::kSOut : -1,
        add_tbo_tags ? TboPatchTag::kH : -1,
        add_tbo_tags ? TboPatchTag::kHcPost : -1,
        add_tbo_tags ? TboPatchTag::kHcComb : -1,
        add_tbo_tags ? TboPatchTag::kH : -1,
    };
    const uint32_t s_hp[1] = {(no_aux ? 0u : 1u) | (f32_moe_sum ? 2u : 0u) | (do_ag ? 4u : 0u) | (comb_tr ? 8u : 0u) |
                              (deinter_sub ? 16u : 0u)};
    pl.add_tpc_grid(k_.hc_post, t_hp, s_hp, {uint32_t(40 * T), 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa,
                    add_tbo_tags ? std::span<const int>(tt_hp6, 6) : std::span<const int>{});
}

bool Dsv41Engine::emit_lmhead_plan(DirectPlan& pl, int T, const MmeTemplate& bf16_tmpl, const MmeTemplate* f8_tmpl,
                                   const MmeTemplate* bf16_tmpl2, const MmeTemplate* f8_tmpl2, int t_split) {
    const uint32_t UT = uint32_t(T);
    const uint32_t V_loc = uint32_t(tp4_vocab());
    const uint32_t v_off = uint32_t(tp4_vocab_off());
    const uint32_t s_eps[1] = {f32_bits(kNormEps)};
    const bool do_split = (t_split > 0 && t_split < T);
    if (do_split && (!bf16_tmpl2 || bf16_tmpl2->signal_count == 0)) {
        throw std::invalid_argument("dsv41: emit_lmhead_plan sliced BF16 template missing for T=" + std::to_string(T));
    }
    const bool use_f8 = use_two_stage_lmhead_ && fp8_head_addr_ != 0 && f8_tmpl != nullptr && f8_tmpl->signal_count > 0 &&
                        (!do_split || (f8_tmpl2 != nullptr && f8_tmpl2->signal_count > 0));
    if (use_f8) {
        DirectTpcTensor t_fn[6] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t1(shared_w_->addr("norm.weight"), DType::BF16, kDim),
            t2(sc_.h_norm, DType::BF16, kDim, UT),
            t2(sc_.act_f8, DType::U8, kDim, UT),
            t2(sc_.dense_x_scale, DType::F32, 64, UT),
        };
        pl.add_tpc_grid(k_.final_norm_f8, t_fn, s_eps, {UT, 1, 1, 1, 1}, 0, 24, -1, 0, 0);
        const uint32_t c_fn = std::min<uint32_t>(24u, UT);
        pl.add_mme(*f8_tmpl, sc_.act_f8, fp8_head_addr_, sc_.logits, 0, 0, c_fn, 1);
        uint32_t lm_sig = f8_tmpl->signal_count;
        if (do_split) {
            const int w2 = (f8_tmpl2->engine_mask == f8_tmpl->engine_mask) ? -1 : 0;
            const uint32_t wt2 = (w2 >= 0) ? c_fn : 0u;
            pl.add_mme(*f8_tmpl2,
                       sc_.act_f8 + uint64_t(t_split) * uint64_t(kDim),
                       fp8_head_addr_,
                       sc_.logits + uint64_t(t_split) * uint64_t(V_loc) * 4ull,
                       0, w2, wt2, 1);
            lm_sig += f8_tmpl2->signal_count;
        }

        DirectTpcTensor t_tk[3] = {
            t2(sc_.logits, DType::F32, V_loc, UT),
            t2(sc_.dense_x_scale, DType::F32, 64, UT),
            t3(sc_.dfly_cand_ids, DType::I32, 64u, 24u, UT),
        };
        const uint32_t s_tk[5] = {
            V_loc,
            uint32_t(lmhead_k_part_),
            1u /*rescale_logits=1*/,
            f32_bits(cfg_.lmhead_bounded_cert ? lmhead_w_max_l2_ : 0.0f),
            f32_bits(cfg_.lmhead_bounded_cert ? lmhead_w_err_max_l2_ : 0.0f),
        };
        pl.add_tpc_grid(k_.lmhead_topk_cand, t_tk, s_tk, {24u * UT, 1, 1, 1, 1}, 0, 24,
                        1, lm_sig, 2);

        DirectTpcTensor t_rs[6] = {
            t2(sc_.h_norm, DType::BF16, kDim, UT),
            t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
            t3(sc_.dfly_cand_ids, DType::I32, 64u, 24u, UT),
            t2(sc_.logits, DType::F32, V_loc, UT),
            t3(sc_.argmax_val, DType::F32, 64, 24, UT),
            t3(sc_.argmax_idx, DType::I32, 64, 24, UT),
        };
        const uint32_t s_rs[2] = {uint32_t(lmhead_k_part_), v_off};
        pl.add_tpc_grid(k_.lmhead_rescore, t_rs, s_rs, {24u * UT, 1, 1, 1, 1}, 0, 24,
                        2, 24u, use_tp4_dense_ ? 3 : -1);
        if (use_tp4_dense_) {
            DirectTpcTensor t_r3[7] = {
                t2(sc_.h_norm, DType::BF16, kDim, UT),
                t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
                t3(sc_.dfly_cand_ids, DType::I32, 64u, 24u, UT),
                t3(sc_.argmax_val, DType::F32, 64, 24, UT),
                t3(sc_.argmax_idx, DType::I32, 64, 24, UT),
                t1(sc_.tok_ids, DType::I32, UT),
                t2(sc_.tp4_ag_part, DType::F32, 64, UT),
            };
            const uint32_t s_r3[2] = {cfg_.lmhead_bounded_cert ? 1u : 0u /*check_bounded_w8a8*/, 3u};
            pl.add_tpc_grid(k_.dfly_cand_lmhead, t_r3, s_r3, {UT, 1, 1, 1, 1}, 0, 24, 3, 24u, -1);
        }
        return true;
    }

    DirectTpcTensor t_fn[4] = {
        t3(sc_.h, DType::BF16, kDim, 4, UT),
        t2(sc_.pre_mix_a, DType::F32, 4, UT),
        t1(shared_w_->addr("norm.weight"), DType::BF16, kDim),
        t2(sc_.h_norm, DType::BF16, kDim, UT),
    };
    pl.add_tpc_grid(k_.final_norm, t_fn, s_eps, {UT, 1, 1, 1, 1}, 0, 24, -1, 0, 0);
    const uint32_t c_fn = std::min<uint32_t>(24u, UT);
    pl.add_mme(bf16_tmpl, sc_.h_norm, shared_w_->addr("head.weight"), sc_.logits, 0,
               0, c_fn, 1);
    uint32_t lm_sig = bf16_tmpl.signal_count;
    if (do_split) {
        const int w2 = (bf16_tmpl2->engine_mask == bf16_tmpl.engine_mask) ? -1 : 0;
        const uint32_t wt2 = (w2 >= 0) ? c_fn : 0u;
        pl.add_mme(*bf16_tmpl2,
                   sc_.h_norm + uint64_t(t_split) * uint64_t(kDim) * 2ull,
                   shared_w_->addr("head.weight"),
                   sc_.logits + uint64_t(t_split) * uint64_t(V_loc) * 4ull,
                   0, w2, wt2, 1);
        lm_sig += bf16_tmpl2->signal_count;
    }
    DirectTpcTensor t_am[3] = {
        t2(sc_.logits, DType::F32, V_loc, UT),
        t3(sc_.argmax_val, DType::F32, 64, 24, UT),
        t3(sc_.argmax_idx, DType::I32, 64, 24, UT),
    };
    const uint32_t s_am[2] = {V_loc, v_off};
    pl.add_tpc_grid(k_.argmax, t_am, s_am, {24u * UT, 1, 1, 1, 1}, 0, 24,
                    1, lm_sig, use_tp4_dense_ ? 2 : -1);
    if (use_tp4_dense_) {
        DirectTpcTensor t_r3[7] = {
            t2(sc_.h_norm, DType::BF16, kDim, UT),
            t2(shared_w_->addr("head.weight"), DType::BF16, kDim, V_loc),
            t3(sc_.dfly_cand_ids, DType::I32, 64u, 24u, UT),
            t3(sc_.argmax_val, DType::F32, 64, 24, UT),
            t3(sc_.argmax_idx, DType::I32, 64, 24, UT),
            t1(sc_.tok_ids, DType::I32, UT),
            t2(sc_.tp4_ag_part, DType::F32, 64, UT),
        };
        const uint32_t s_r3[2] = {0u, 3u};
        pl.add_tpc_grid(k_.dfly_cand_lmhead, t_r3, s_r3, {UT, 1, 1, 1, 1}, 0, 24, 2, 24u, -1);
    }
    return false;
}


}  // namespace g2m
