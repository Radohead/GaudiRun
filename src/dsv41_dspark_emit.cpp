#include "dsv41_internal.hpp"

namespace g2m {
using namespace dsv41_detail;

void Dsv41Engine::emit_verify_layer_post_attn(DirectPlan& pl, int l, int B_local, bool c1_zb_sram,
                                              bool dp_sram_prep, bool overlap_sh13,
                                              int dp_zb_mode, uint32_t dp_zb_kcap, uint32_t dp_zb_mcap,
                                              bool db_patch, bool for_dp, bool defer_hc_ffn,
                                              bool c1_zb_mme, uint64_t c1_zb_qman_addr, uint64_t c1_zb_cfg_addr,
                                              int k_ver_override, uint64_t c1_zb_lw_addr, uint32_t c1_zb_qman_bytes,
                                              bool dp_w13_hilo) {
    if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
    const int T = (k_ver_override > 0) ? (k_ver_override * B_local) : (k_fold_for_batch(B_local) * B_local);
    const bool use_zb_c1 = !for_dp && !dp_sram_prep && (B_local == 1) && use_c1_zero_bounce_ && use_hbm_bf16_dense_ &&
                           use_p4_fused_path_ && !use_hcl_fp32_;
    if (!use_zb_c1 && dp_sram_prep) {
        // Phase 3C Direction 1: Fused Mega-MHC Seam A + (mme_gate || hc_mix_proj) -> (route_gate || hc_sinkhorn_only) -> moe_route_pack / Zero-Bounce pack+sh2!
        const std::string lp = "l" + std::to_string(l);
        const uint32_t UT = uint32_t(T);
        const uint32_t tb6 = (UT + 5u) / 6u;
        const uint32_t e_loc = uint32_t(ep_local_experts());
        const uint32_t e_start = uint32_t(ep_e_start_default());
        const uint32_t s_eps_fn[1] = {f32_bits(kNormEps)};
        const bool ag_reduce = tp4_use_ag(T);
        const bool hilo_sh = layer_sh_hilo(l, T);
        const MmeTemplate* gt_sk2_exact = nullptr;
        if (cfg_.mme_splitk && (rt_.sram_usable() >= (512ull << 10))) {
            if (T == 6) gt_sk2_exact = &mme_gate_sk2_t6_;
            else if (T == 8) gt_sk2_exact = &mme_gate_sk2_t8_;
            else if (T == 12) gt_sk2_exact = &mme_gate_sk2_t12_;
            else if (T == 16) gt_sk2_exact = &mme_gate_sk2_t16_;
            else if (T == 24) gt_sk2_exact = &mme_gate_sk2_t24_;
            else if (T == 32) gt_sk2_exact = &mme_gate_sk2_t32_;
            else if (T == 48) gt_sk2_exact = &mme_gate_sk2_t48_;
            else if (T == 64) gt_sk2_exact = &mme_gate_sk2_t64_;
            else if (T == 96) gt_sk2_exact = &mme_gate_sk2_t96_;
            else if (T == 128) gt_sk2_exact = &mme_p_gate_sk2_128_;
        }
        const bool use_sk2_gt = (gt_sk2_exact != nullptr) && (gt_sk2_exact->signal_count > 0);
        const uint64_t gt_dst = use_sk2_gt ? align256_u(rt_.sram_base()) : sc_.gate_logits;
        const MmeTemplate* gt_tmpl = use_sk2_gt
            ? gt_sk2_exact
            : &pick_verify_mme_checked(T, mme_gate_t6_, mme_gate_t16_, mme_gate_t32_, mme_gate_t48_, mme_gate_t96_, mme_p_gate_128_);
        SobTracker sob;
        int sob_h_ready = -1;
        uint32_t cred_h_ready = 0u;
        if (use_c1_mega_mhc_) {
            DirectTpcTensor t_sub = ag_reduce
                ? t3(sc_.attn_out, DType::BF16, kDim, UT, uint32_t(cfg_.world_size))
                : t2(sc_.attn_out, DType::BF16, kDim, UT);
            DirectTpcTensor t_mm_a[13] = {
                t_sub,
                t2(sc_.attn_out, DType::BF16, kDim, UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, 16, UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t1(shared_w_->addr(lp + ".ffn_norm"), DType::F32, kDim),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_glob_fp8, DType::U8, kDim, (dp_w13_hilo ? 2u : 1u) * UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            };
            const uint32_t mm_a_flags = (ag_reduce ? 16u : 0u) | 32u /*MM_DO_NORM*/ | 64u /*MM_OUT_BF16*/ |
                                        128u /*MM_OUT_F8*/ | (dp_w13_hilo ? 256u /*MM_OUT_HILO*/ : 0u);
            const uint32_t s_mm_a[2] = {mm_a_flags, f32_bits(kNormEps)};
            const int tt_mm_a[13] = {-1, -1, -1, -1, -1, -1, 0, -1, -1, 0, -1, -1, -1};
            sob.add_tpc(pl, k_.mega_mhc_f8, t_mm_a, s_mm_a, UT, false, -2, 0, 24, tt_mm_a);
            sob_h_ready = sob.last_sob;
            cred_h_ready = sob.last_credits;
        } else {
            DirectTpcTensor t_sub = ag_reduce
                ? t3(sc_.attn_out, DType::BF16, kDim, UT, uint32_t(cfg_.world_size))
                : t2(sc_.attn_out, DType::BF16, kDim, UT);
            DirectTpcTensor t_hp[6] = {
                t_sub,
                t2(sc_.attn_out, DType::BF16, kDim, UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, 16, UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
            };
            const uint32_t s_hp[1] = {ag_reduce ? 4u : 0u};
            sob.add_tpc(pl, k_.hc_post, t_hp, s_hp, 40u * UT);
            sob_h_ready = sob.last_sob;
            cred_h_ready = sob.last_credits;
            DirectTpcTensor t_fn[6] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            };
            const int tt_fn[6] = {-1, -1, 0, -1, -1, -1};
            sob.add_tpc(pl, k_.final_norm_f8, t_fn, s_eps_fn, UT, false, -2, 0, 24, tt_fn);
        }
        const int sob_xn = sob.last_sob;
        const uint32_t cred_xn = sob.last_credits;

        const bool use_mme_hcmix_pa = use_hbm_bf16_dense_ && (T == 48 || T == 96 || T == 128);
        const bool use_sk2_hc_pa = cfg_.mme_splitk && use_mme_hcmix_pa && (mme_hcmix_sk2_t48_.signal_count > 0) &&
                                   (rt_.sram_usable() >= (512ull << 10));
        const uint32_t hc_sk_rows_pa = use_sk2_hc_pa ? dsv41_split_k2_row_stride(UT, 24u) : UT;
        const uint64_t hc_mix_dst_pa = use_sk2_hc_pa ? align256_u(rt_.sram_base() + (384ull << 10)) : sc_.hc_mixes;
        const int sob_gw = sob.next_sob++;
        uint32_t cred_gw = 0u;
        const int sob_ready = sob.next_sob++;
        uint32_t cred_ready = 0u;
        pl.add_mme(*gt_tmpl, sc_.x_norm, shared_w_->addr(lp + ".gate.w"), gt_dst,
                   0, sob_xn, cred_xn, sob_gw, {-1, 1, -1, -1});
        cred_gw += gt_tmpl->signal_count;
        int sob_hc = -1;
        uint32_t cred_hc = 0u;
        if (use_mme_hcmix_pa) {
            pl.end_mme_stage();
            sob_hc = sob.next_sob++;
            const MmeTemplate& tmpl_hc_pa = use_sk2_hc_pa
                ? pick_verify_mme_checked(T, mme_hcmix_sk2_t6_, mme_hcmix_sk2_t12_, mme_hcmix_sk2_t24_, mme_hcmix_sk2_t48_, mme_hcmix_sk2_t96_, mme_p_hcmix_sk2_128_)
                : pick_verify_mme_checked(T, mme_hcmix_t6_, mme_hcmix_t12_, mme_hcmix_t24_, mme_hcmix_t48_, mme_hcmix_t96_, mme_p_hcmix_128_);
            cred_hc = sob.add_mme_into(pl, tmpl_hc_pa, sc_.h, bf16_hc_ffn_fn_[l], hc_mix_dst_pa,
                                       -1, 0u, sob_hc, {-1, 3, -1, -1});
        }
        if (overlap_sh13) {
            const MmeTemplate& t_s13 = pick_verify_mme_checked(
                T, mme_sh13_tp4_t6_, mme_sh13_tp4_t12_, mme_sh13_tp4_t24_, mme_sh13_tp4_t48_, mme_sh13_tp4_t96_, mme_p_sh13_tp4_128_);
            pl.end_mme_stage();
            pl.add_mme(t_s13, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y, 0, -1, 0u,
                       (dp_zb_mode > 0) ? sob_ready : -1, {-1, 2, -1, -1});
            if (dp_zb_mode > 0) cred_ready += t_s13.signal_count;
        }

        if (!use_mme_hcmix_pa) {
            DirectTpcTensor t_mp[3] = {
                t2(sc_.h, DType::BF16, 4 * kDim, UT),
                t2(shared_w_->addr(lp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
                t2(sc_.hc_mixes, DType::F32, 32u, UT),
            };
            const int tt_mp[3] = {-1, 3, -1};
            cred_gw += sob.add_tpc_into(pl, k_.hc_mix_proj, t_mp, s_eps_fn, 24u * tb6, sob_h_ready, cred_h_ready, sob_gw, 24u, tt_mp);
        }

        if (use_fp8_shared_expert_) {
            const uint32_t sh_hm = hilo_sh ? 2u : 1u;
            DirectTpcTensor t_shx[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_ffn_f8, DType::U8, kDim, sh_hm * UT),
                t2(sc_.sh_x_scale, DType::F32, 64u, UT),
            };
            cred_ready += sob.add_tpc_into(pl, hilo_sh ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn,
                                           t_shx, {}, UT,
                                           use_c1_mega_mhc_ ? -1 : sob_xn,
                                           use_c1_mega_mhc_ ? 0u : cred_xn, sob_ready);
        }
        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK) | (use_sk2_gt ? 0x10000u : 0u),
                                  eplb_route_e_start(l, T, e_start), e_loc};
        const uint32_t gt_rows = use_sk2_gt ? (2u * UT) : UT;
        const int st_rg[4] = {-1, -1, 0, -1};
        if (ep4_eplb_active_) {
            DirectTpcTensor t_rg[6] = {
                t2(gt_dst, DType::F32, kNumExperts, gt_rows),
                t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            const int tt_rg[6] = {-1, 4, 5, -1, -1, -1};
            cred_ready += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, UT, sob_gw, cred_gw, sob_ready, 24u, tt_rg, st_rg);
        } else {
            DirectTpcTensor t_rg[5] = {
                t2(gt_dst, DType::F32, kNumExperts, gt_rows),
                t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            const int tt_rg[5] = {-1, 4, -1, -1, -1};
            cred_ready += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UT, sob_gw, cred_gw, sob_ready, 24u, tt_rg, st_rg);
        }

        if (use_mme_hcmix_pa) {
            DirectTpcTensor t_sk[10] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t2(hc_mix_dst_pa, DType::F32, 24, use_sk2_hc_pa ? (2u * hc_sk_rows_pa) : UT),
                t1(shared_w_->addr(lp + ".hc_ffn.scale"), DType::F32, 3),
                t1(shared_w_->addr(lp + ".hc_ffn.base"), DType::F32, 24),
                t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.pre_mix_a, DType::F32, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, 16, UT),
            };
            const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps),
                                      20u | 0x300u | (use_sk2_hc_pa ? 0x400u : 0u)};
            const int tt_sk[10] = {-1, -1, -1, 6, 7, -1, -1, -1, -1, -1};
            cred_ready += sob.add_tpc_into(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, sob_hc, cred_hc, sob_ready, 24u, tt_sk);
        } else {
            DirectTpcTensor t_sko[6] = {
                t2(sc_.hc_mixes, DType::F32, 32u, UT),
                t1(shared_w_->addr(lp + ".hc_ffn.scale"), DType::F32, 3),
                t1(shared_w_->addr(lp + ".hc_ffn.base"), DType::F32, 24),
                t2(sc_.pre_mix_a, DType::F32, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, 16, UT),
            };
            const bool sk_split = dsv41_sinkhorn_split_eligible(UT, 24u);
            const uint32_t s_sko[2] = {f32_bits(kHcEps), dsv41_sinkhorn_iters_arg(20u, sk_split)};
            const int tt_sko[6] = {-1, 6, 7, -1, -1, -1};
            cred_ready += sob.add_tpc_into(pl, k_.hc_sinkhorn_only, t_sko, s_sko,
                                           sk_split ? (2u * UT) : UT, -1, 0u, sob_ready, 24u, tt_sko);
        }
        sob.last_sob = sob_ready;
        sob.last_credits = cred_ready;

        if (dp_zb_mode == 1) {
            const MmeTemplate& t_s2 = (T == 12) ? mme_sh2_tp4_t12_ : mme_sh2_tp4_t24_;
            if (overlap_sh13) {
                const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
                const uint32_t Sh_in = uint32_t(tp4_sh_inter());
                const int sob_shsw = sob.next_sob++;
                DirectTpcTensor t_sw[2] = {
                    t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                    t2(sc_.sh_act, DType::BF16, Sh_in, UT),
                };
                const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
                const uint32_t cred_shsw = sob.add_tpc_into(
                    pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT,
                    sob_ready, cred_ready, sob_shsw);
                pl.end_mme_stage();
                pl.add_mme(t_s2, sc_.sh_act, bf16_sh2_addr_[l], sc_.y_moe_part,
                           0, sob_shsw, cred_shsw, /*sig_sob=*/-1);
                sob.last_sob = sob_shsw;
                sob.last_credits = cred_shsw;
            }
            const uint32_t l_off = uint32_t((l - hbm_fp8_layers_) * int(e_loc));
            DirectTpcTensor t_pk[14] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                t1(sc_.tok_active, DType::I32, UT),
                t3(sc_.moe_x_exp, DType::U8, kDim, dp_zb_mcap, dp_zb_kcap),
                t2(sc_.moe_exp_cnt, DType::I32, 64u, dp_zb_kcap),
                t2(sc_.moe_exp_tw, DType::F32, 256u, dp_zb_kcap),
                t2(sc_.moe_exp_sx, DType::F32, 256u, dp_zb_kcap),
                t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                t2(sc_.moe_meta, DType::I32, 128u, 2u),
                t2(sc_.moe_grp, DType::I32, 384u, 4u),
                t1(sc_.moe_route_cnt, DType::I32, 64u),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            const uint32_t s_pk[3] = {l_off, dp_zb_kcap, e_loc};
            sob.add_tpc(pl, k_.zb_moe_pack, t_pk, s_pk, UT, /*is_final=*/true);
            return;
        }
        if (dp_zb_mode == 2) {
            const MmeTemplate& t_s2 = (T == 12) ? mme_sh2_tp4_t12_ : mme_sh2_tp4_t24_;
            const int sob_vmoe_dn = sob.next_sob++;
            uint32_t cred_sh2 = 0u;
            if (overlap_sh13) {
                const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
                const uint32_t Sh_in = uint32_t(tp4_sh_inter());
                const int sob_shsw = sob.next_sob++;
                DirectTpcTensor t_sw[2] = {
                    t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                    t2(sc_.sh_act, DType::BF16, Sh_in, UT),
                };
                const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
                const uint32_t cred_shsw = sob.add_tpc_into(
                    pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT,
                    sob_ready, cred_ready, sob_shsw);
                pl.end_mme_stage();
                cred_sh2 = sob.add_mme_into(pl, t_s2, sc_.sh_act, bf16_sh2_addr_[l], sc_.y_moe_part,
                                            sob_shsw, cred_shsw, sob_vmoe_dn);
                sob.last_sob = sob_shsw;
                sob.last_credits = cred_shsw;
            }
            // k_sram = 0 packs all active (tok_active != 0) local hits into moe_grp / moe_meta / idx_glob!
            validate_ep_only_vmoe_allowed(use_tp_moe(), use_tp_w13_tb(), "dspark_emit:dp_zb_mode2");
            DirectTpcTensor t_pk[14] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                t1(sc_.tok_active, DType::I32, UT),
                t3(sc_.moe_x_exp, DType::U8, kDim, 1u, 1u),
                t2(sc_.moe_exp_cnt, DType::I32, 64u, 1u),
                t2(sc_.moe_exp_tw, DType::F32, 256u, 1u),
                t2(sc_.moe_exp_sx, DType::F32, 256u, 1u),
                t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                t2(sc_.moe_meta, DType::I32, 128u, 2u),
                t2(sc_.moe_grp, DType::I32, 384u, 4u),
                t1(sc_.moe_meta, DType::I32, 64u),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            const uint32_t s_pk[3] = {0u, 0u, e_loc};
            sob.add_tpc(pl, k_.zb_moe_pack, t_pk, s_pk, UT);

            const uint64_t act_f8_addr = sc_.moe_act;
            const uint64_t act_sc_addr = align256_u(sc_.moe_act + uint64_t(kInterDim) * uint64_t(kTopK) * uint64_t(UT));
            DirectTpcTensor t_up[9] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                t2(sc_.moe_grp, DType::I32, 384, 4),
                t1(sc_.moe_meta, DType::I32, 64),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, e_loc),
                t2(w13_c_scale_addr_[l], DType::BF16, 2 * kInterDim, e_loc),
                t3(act_f8_addr, DType::U8, kInterDim, kTopK, UT),
                t3(act_sc_addr, DType::F32, 32u, kTopK, UT),
            };
            if (layer_wht_rot(l) == WhtRotBlockSize::Wht32) {
                throw std::logic_error("dsv41: fail-closed: f8_vmoe_f8_up does not support WHT-32 (rot=2)");
            }
            const uint32_t s_lim_l[1] = {f32_bits(layer_uses_wht64(l) ? -kSwigluLimit : kSwigluLimit)};
            sob.add_tpc(pl, k_.f8_vmoe_f8_up, t_up, s_lim_l, 24u);

            DirectTpcTensor t_dn[7] = {
                t3(act_f8_addr, DType::U8, kInterDim, kTopK, UT),
                t3(act_sc_addr, DType::F32, 32u, kTopK, UT),
                t2(sc_.moe_grp, DType::I32, 384, 4),
                t1(sc_.moe_meta, DType::I32, 64),
                t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, e_loc),
                t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
                t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
            };
            const uint32_t cred_dn = sob.add_tpc_into(pl, k_.f8_vmoe_f8_dn, t_dn, {}, 24u,
                                                      sob.last_sob, sob.last_credits, sob_vmoe_dn);
            sob.last_sob = sob_vmoe_dn;
            sob.last_credits = cred_dn + cred_sh2;

            // sc_.idx_glob holds ovf_idx (-1 for remote OR padded tok_active==0 tokens!)
            DirectTpcTensor t_rd[3] = {
                t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
                t2(sc_.y_moe_part, DType::BF16, kDim, UT),
            };
            const uint32_t s_rd[1] = {overlap_sh13 ? 1u : 0u};
            sob.add_tpc(pl, k_.moe_reduce, t_rd, s_rd, 20u * UT, /*is_final=*/true);
            return;
        }

        const uint32_t max_per_tpc = std::max<uint32_t>(4u, (UT + 23u) / 24u);
        uint64_t s_cnt = 0, s_hits = 0;
        uint32_t cnt_stride = 64u;
        sram_route_addrs(rt_.sram_base(), /*high_sram=*/true, s_cnt, s_hits, cnt_stride, e_loc);
        DirectTpcTensor t_rp[5] = {
            t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UT),
            t2(s_cnt, DType::I32, cnt_stride, 24u),
            t3(s_hits, DType::I32, max_per_tpc, e_loc, 24u),
            t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
            t1(sc_.tok_active, DType::I32, UT),
        };
        const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc | (1u << 17)};
        sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u, /*is_final=*/true);
        return;
    }
    if (!use_zb_c1) {
        const bool inc_moe = !for_dp && !db_patch && (B_local == 1) && !dspark_c1_.use_sram_moe;
        if (!inc_moe) {
            const std::string lp = "l" + std::to_string(l);
            const uint32_t UT = uint32_t(T);
            const uint32_t tb6 = (UT + 5u) / 6u;
            const bool ag_reduce = is_dp2_tp4() ? dp2_tp4_att_ag(T) : tp4_use_ag(T);
            const uint32_t ag_w = is_dp2_tp4() ? uint32_t(tp_size_) : uint32_t(cfg_.world_size);
            if (defer_hc_ffn && use_c1_mega_mhc_ && !use_fp8_shared_expert_) {
                // Phase 7 W1.3: Ultra-slim 1-kernel DP2xTP4 post-attn (fused hc_post + ffn_norm -> sc_.x_norm)!
                // hc_mix_proj + hc_sinkhorn_only run 100% overlapped behind dp2_AG / ep8_AG in shared_up_g_db!
                DirectTpcTensor t_sub = ag_reduce
                    ? t3(sc_.attn_out, DType::BF16, kDim, UT, ag_w)
                    : t2(sc_.attn_out, DType::BF16, kDim, UT);
                DirectTpcTensor t_mm_a[13] = {
                    t_sub,
                    t2(sc_.attn_out, DType::BF16, kDim, UT),
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.hc_post, DType::F32, 4, UT),
                    t2(sc_.hc_comb, DType::F32, 16, UT),
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t1(sc_.dense_x_scale_b, DType::F32, 64u),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                    t2(sc_.pre_mix_b, DType::F32, 4, UT),
                    t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                    t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                };
                const uint32_t mm_a_flags = (ag_reduce ? 16u : 0u) | 32u /*MM_DO_NORM*/ | 64u /*MM_OUT_BF16*/;
                const uint32_t s_mm_a[2] = {mm_a_flags, f32_bits(kNormEps)};
                const int tt_mm_a[13] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1};
                pl.add_tpc_grid(k_.mega_mhc_f8, t_mm_a, s_mm_a, {UT, 1, 1, 1, 1}, 0, 24, -1, 0, -1,
                                0xa, db_patch ? std::span<const int>(tt_mm_a) : std::span<const int>{});
                return;
            }
            SobTracker sob_nb;
            DirectTpcTensor t_sub = ag_reduce
                ? t3(sc_.attn_out, DType::BF16, kDim, UT, ag_w)
                : t2(sc_.attn_out, DType::BF16, kDim, UT);
            DirectTpcTensor t_hp[6] = {
                t_sub,
                t2(sc_.attn_out, DType::BF16, kDim, UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, 16, UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
            };
            const uint32_t s_hp[1] = {ag_reduce ? 4u : 0u};
            sob_nb.add_tpc(pl, k_.hc_post, t_hp, s_hp, 40u * UT);
            const bool use_mme_hcmix_nb = use_hbm_bf16_dense_ && (T == 48 || T == 96 || T == 128);
            if (use_mme_hcmix_nb) {
                const MmeTemplate& tmpl_hc_nb = pick_verify_mme_checked(
                    T, mme_hcmix_t6_, mme_hcmix_t12_, mme_hcmix_t24_, mme_hcmix_t48_, mme_hcmix_t96_, mme_p_hcmix_128_);
                const std::array<int, 4> hc_tags = db_patch ? std::array<int, 4>{-1, 0, -1, -1}
                                                            : std::array<int, 4>{-1, -1, -1, -1};
                sob_nb.add_mme(pl, tmpl_hc_nb, sc_.h, bf16_hc_ffn_fn_[l], sc_.hc_mixes, false, -2, 0, hc_tags);
            } else {
                DirectTpcTensor t_mp[3] = {
                    t2(sc_.h, DType::BF16, 4 * kDim, UT),
                    t2(shared_w_->addr(lp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
                    t2(sc_.hc_mixes, DType::F32, 24, UT),
                };
                const uint32_t s_mp[1] = {f32_bits(kNormEps)};
                const int tt_mp[3] = {-1, 0, -1};
                sob_nb.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * tb6, false, -2, 0, 24,
                               db_patch ? std::span<const int>(tt_mp) : std::span<const int>{});
            }
            DirectTpcTensor t_sk[10] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t2(sc_.hc_mixes, DType::F32, 24, UT),
                t1(shared_w_->addr(lp + ".hc_ffn.scale"), DType::F32, 3),
                t1(shared_w_->addr(lp + ".hc_ffn.base"), DType::F32, 24),
                t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.pre_mix_a, DType::F32, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, 16, UT),
            };
            const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u | (use_mme_hcmix_nb ? 0x100u : 0u)};
            const int tt_sk[10] = {-1, -1, -1, 1, 2, 3, -1, -1, -1, -1};
            sob_nb.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, /*is_final=*/!use_fp8_shared_expert_,
                           -2, 0, 24, db_patch ? std::span<const int>(tt_sk) : std::span<const int>{});
            if (use_fp8_shared_expert_) {
                const bool h_sh = layer_sh_hilo(l, T);
                const uint32_t hm_sh = h_sh ? 2u : 1u;
                DirectTpcTensor t_shx[3] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.x_ffn_f8, DType::U8, kDim, hm_sh * UT),
                    t2(sc_.sh_x_scale, DType::F32, 64u, UT),
                };
                sob_nb.add_tpc(pl, h_sh ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_shx, {}, UT, /*is_final=*/true);
            }
            return;
        }
        emit_layer_post_attn(pl, l, T, is_dp2_tp4() ? dp2_tp4_att_ag(T) : tp4_use_ag(T), inc_moe,
                             is_dp2_tp4() ? tp_size_ : 0);
        return;
    }

    const std::string lp = "l" + std::to_string(l);
    const uint32_t UT = uint32_t(T);
    const uint32_t e_loc = uint32_t(ep_local_experts());
    const uint32_t e_start = uint32_t(ep_e_start_default());
    const uint32_t s_eps_fn[1] = {f32_bits(kNormEps)};
    const bool hilo_sh = layer_sh_hilo(l, T);
    const bool zb_vmoe_3 = false;
    const bool need_f8_x = c1_zb_sram || zb_vmoe_3 || c1_zb_mme;
    const bool use_ag_attn = is_dp2_tp4() ? c1_use_ep8_ag() : tp4_use_ag(T);
    const bool use_seam_a_mega = use_c1_mega_mhc_;
    SobTracker sob;
    int sob_h_ready = -1;
    uint32_t cred_h_ready = 0u;

    const uint32_t c1_att_ag_w = is_dp2_tp4() ? uint32_t(tp_size_) : uint32_t(cfg_.world_size);
    const bool direct_sh_c1 = c1_direct_sh_owner();
    const bool fast_defer_c1 = defer_hc_ffn && !use_fp8_shared_expert_;
    const bool use_s24_a = use_seam_a_mega && fast_defer_c1 && use_tp4_dense_ && (UT <= 12u) && (k_.mega_mhc_s24 != 0);
    DirectTpcTensor t_mm_s24_a[12];
    uint32_t s_mm_s24_base = 0u;
    if (use_s24_a) {
        DirectTpcTensor t_sub = use_ag_attn
            ? t3(sc_.attn_out, DType::BF16, kDim, UT, c1_att_ag_w)
            : t2(sc_.attn_out, DType::BF16, kDim, UT);
        t_mm_s24_a[0]  = t_sub;
        t_mm_s24_a[1]  = t2(sc_.attn_out, DType::BF16, kDim, UT);
        t_mm_s24_a[2]  = t3(sc_.h, DType::BF16, kDim, 4, UT);
        t_mm_s24_a[3]  = t2(sc_.hc_post, DType::F32, 4, UT);
        t_mm_s24_a[4]  = t2(sc_.hc_comb, DType::F32, 16, UT);
        t_mm_s24_a[5]  = t3(sc_.h, DType::BF16, kDim, 4, UT);
        t_mm_s24_a[6]  = t2(sc_.pre_mix_b, DType::F32, 4, UT);
        t_mm_s24_a[7]  = t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim);
        t_mm_s24_a[8]  = t2(sc_.x_norm, DType::BF16, kDim, UT);
        t_mm_s24_a[9]  = t2(sc_.x_glob_fp8, DType::U8, kDim, (c1_zb_mme ? 2u : 1u) * UT);
        t_mm_s24_a[10] = t2(sc_.moe_x_scale, DType::F32, 64u, UT);
        t_mm_s24_a[11] = t3(sc_.sh_act_scale, DType::F32, 64u, 8u, UT);
        s_mm_s24_base = (use_ag_attn ? 16u : 0u)
            | (need_f8_x ? 128u /*MM_OUT_F8*/ : 0u)
            | (c1_zb_mme ? 256u /*MM_OUT_HILO*/ : 0u);
        const uint32_t s_a[2] = {s_mm_s24_base | (0u << 12), f32_bits(kNormEps)};
        const uint32_t s_b[2] = {s_mm_s24_base | (1u << 12), f32_bits(kNormEps)};
        const int tt_b[12] = {-1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1, -1};
        sob.add_tpc(pl, k_.mega_mhc_s24, t_mm_s24_a, s_a, 4u * UT);
        sob_h_ready = sob.last_sob;
        cred_h_ready = sob.last_credits;
        sob.add_tpc(pl, k_.mega_mhc_s24, t_mm_s24_a, s_b, 4u * UT, false, -2, 0, 24,
                    db_patch ? std::span<const int>(tt_b) : std::span<const int>{});
    } else if (use_seam_a_mega) {
        DirectTpcTensor t_sub = use_ag_attn
            ? t3(sc_.attn_out, DType::BF16, kDim, UT, c1_att_ag_w)
            : t2(sc_.attn_out, DType::BF16, kDim, UT);
        DirectTpcTensor t_mm_a[13] = {
            t_sub,
            t2(sc_.attn_out, DType::BF16, kDim, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t1(shared_w_->addr(lp + ".ffn_norm"), DType::F32, kDim),
            t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.x_glob_fp8, DType::U8, kDim, (c1_zb_mme ? 2u : 1u) * UT),
            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
        };
        const uint32_t mm_a_flags = (use_ag_attn ? 16u : 0u)
            | 32u /*MM_DO_NORM*/
            | 64u /*MM_OUT_BF16*/
            | (need_f8_x ? 128u /*MM_OUT_F8*/ : 0u)
            | (c1_zb_mme ? 256u /*MM_OUT_HILO*/ : 0u);
        const uint32_t s_mm_a[2] = {mm_a_flags, f32_bits(kNormEps)};
        const int tt_mm_a[13] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 0, -1, -1, -1};
        sob.add_tpc(pl, k_.mega_mhc_f8, t_mm_a, s_mm_a, UT, false, -2, 0, 24,
                    db_patch ? std::span<const int>(tt_mm_a) : std::span<const int>{});
        sob_h_ready = sob.last_sob;
        cred_h_ready = sob.last_credits;
    } else {
        DirectTpcTensor t_sub = use_ag_attn
            ? t3(sc_.attn_out, DType::BF16, kDim, UT, c1_att_ag_w)
            : t2(sc_.attn_out, DType::BF16, kDim, UT);
        DirectTpcTensor t_hp[6] = {
            t_sub,
            t2(sc_.attn_out, DType::BF16, kDim, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
        };
        const uint32_t s_hp[1] = {use_ag_attn ? 4u : 0u};
        sob.add_tpc(pl, k_.hc_post, t_hp, s_hp, 40u * UT);
        sob_h_ready = sob.last_sob;
        cred_h_ready = sob.last_credits;
        if (need_f8_x) {
            DirectTpcTensor t_fn[6] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            };
            sob.add_tpc(pl, k_.final_norm_f8, t_fn, s_eps_fn, UT);
        } else {
            DirectTpcTensor t_fn[4] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
            };
            sob.add_tpc(pl, k_.final_norm, t_fn, s_eps_fn, UT);
        }
    }
    const int sob_xn = sob.last_sob;
    const uint32_t cred_xn = sob.last_credits;

    const int sob_gw = sob.next_sob++;
    uint32_t cred_gw = 0u;
    const MmeTemplate& tmpl_gate_c1 = pick_c1_tree_mme_checked(T, mme_gate_t6_, mme_gate_t8_, mme_gate_t16_);
    const MmeTemplate& tmpl_sh13_tp4_c1 = pick_c1_tree_mme_checked(T, mme_sh13_tp4_t6_, mme_sh13_tp4_t8_, mme_sh13_tp4_t12_);
    const MmeTemplate& tmpl_sh2_tp4_c1  = pick_c1_tree_mme_checked(T, mme_sh2_tp4_t6_,  mme_sh2_tp4_t8_,  mme_sh2_tp4_t12_);
    const std::array<int, 4> pt_gate = {-1, db_patch ? 1 : -1, -1, -1};
    pl.add_mme(tmpl_gate_c1, sc_.x_norm, shared_w_->addr(lp + ".gate.w"), sc_.gate_logits,
               0, sob_xn, cred_xn, sob_gw, pt_gate);
    cred_gw += tmpl_gate_c1.signal_count;
    const uint32_t zb_eloc = use_tp_moe() ? ((T <= 8) ? 48u : 72u) : e_loc;
    const uint32_t ts_sw_c1 = std::max(UT, c1_zb_mme ? (zb_eloc / 4u) : UT);
    const bool overlap_s2_c1 = fast_defer_c1 && use_s24_a && need_f8_x && (UT <= 8u) && (ts_sw_c1 <= 16u);
    if (use_s24_a && need_f8_x && !overlap_s2_c1) {
        const uint32_t s_c[2] = {s_mm_s24_base | (2u << 12), f32_bits(kNormEps)};
        cred_gw += sob.add_tpc_into(pl, k_.mega_mhc_s24, t_mm_s24_a, s_c, 4u * UT, sob_xn, cred_xn, sob_gw, 24u,
                                    {}, {}, /*override_fence=*/3);
    }

    const int sob_vmoe_dn = fast_defer_c1 ? sob.next_sob++ : -1;
    uint32_t cred_sh13 = 0u;
    if (fast_defer_c1) {
        // Phase 7 W1.3 + Phase 8 W2.1/W2.3: Zero-bubble TP4 C1 post-attn DAG (8c DP2xTP4 & 4c TP4xEP4):
        //   - hc_mix_proj + hc_sinkhorn_only moved to verify_hc_ffn_db overlapped behind HCL #2!
        //   - mega_mhc_s24 stage 2 (TPC ts_sw..23) overlaps 100% with d_gate + route_gate (TPC 0..UT-1)!
        //   - mme_sh13 -> bf16_swiglu -> mme_sh2 (fence 2) runs strictly IN PARALLEL with route_gate -> zb_gather/pack/vmoe (fence 3)!
        int sob_sh13 = -1;
        uint32_t cred_sh13_m = 0u;
        if (direct_sh_c1) {
            sob_sh13 = sob.next_sob++;
            pl.end_mme_stage();
            const std::array<int, 4> pt_sh13 = {-1, db_patch ? 2 : -1, -1, -1};
            pl.add_mme(tmpl_sh13_tp4_c1, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y, 0, -1, 0u, sob_sh13, pt_sh13);
            cred_sh13_m = tmpl_sh13_tp4_c1.signal_count;
        }
        const int sob_rg = sob.next_sob++;
        uint32_t cred_rg = 0u;
        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), eplb_route_e_start(l, T, e_start), e_loc};
        const int st_rg[4] = {-1, -1, 0, -1};
        const bool part_rg_sw = (UT <= 8u) && (ts_sw_c1 <= 16u);
        const uint32_t tp_rg = part_rg_sw ? UT : 24u;
        const uint32_t ts_sw = part_rg_sw ? ts_sw_c1 : 0u;
        const uint32_t tp_sw = part_rg_sw ? (24u - ts_sw_c1) : 24u;
        if (overlap_s2_c1) {
            const uint32_t s_c[2] = {s_mm_s24_base | (2u << 12), f32_bits(kNormEps)};
            cred_rg += sob.add_tpc_into(pl, k_.mega_mhc_s24, t_mm_s24_a, s_c, 4u * UT, sob_xn, cred_xn, sob_rg,
                                        tp_sw, {}, {}, /*override_fence=*/3, ts_sw);
        }
        if (ep4_eplb_active_) {
            DirectTpcTensor t_rg[6] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            const int tt_rg[6] = {-1, 3, 4, -1, -1, -1};
            cred_rg += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, UT, sob_gw, cred_gw, sob_rg, tp_rg,
                                        db_patch ? std::span<const int>(tt_rg) : std::span<const int>{},
                                        db_patch ? std::span<const int>(st_rg) : std::span<const int>{},
                                        overlap_s2_c1 ? 3 : -1, 0u);
        } else {
            DirectTpcTensor t_rg[5] = {
                t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            const int tt_rg[5] = {-1, 3, -1, -1, -1};
            cred_rg += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UT, sob_gw, cred_gw, sob_rg, tp_rg,
                                        db_patch ? std::span<const int>(tt_rg) : std::span<const int>{},
                                        db_patch ? std::span<const int>(st_rg) : std::span<const int>{},
                                        overlap_s2_c1 ? 3 : -1, 0u);
        }
        if (c1_zb_mme) {
            if (direct_sh_c1) {
                const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
                const uint32_t Sh_in = uint32_t(tp4_sh_inter());
                const int sob_shsw = sob.next_sob++;
                DirectTpcTensor t_sw[2] = {
                    t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                    t2(sc_.sh_act, DType::BF16, Sh_in, UT),
                };
                const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
                const uint32_t cred_shsw = sob.add_tpc_into(
                    pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT, sob_sh13, cred_sh13_m, sob_shsw,
                    tp_sw, {}, {}, /*override_fence=*/2, ts_sw);
                pl.end_mme_stage();
                const uint64_t c1_sh2_dst = (is_dp2_tp4() && c1_use_ep8_ag())
                    ? (sc_.y_moe_part + uint64_t(UT) * uint64_t(kDim) * 2ull)
                    : sc_.y_moe_part;
                const std::array<int, 4> pt_sh2 = {-1, db_patch ? 5 : -1, -1, -1};
                pl.add_mme(tmpl_sh2_tp4_c1, sc_.sh_act, bf16_sh2_addr_[l], c1_sh2_dst, 0,
                           sob_shsw, cred_shsw, /*sig_sob=*/-1, pt_sh2, /*override_fence=*/2);
            }
            const uint32_t c1_zb_mcap = (T <= 8) ? 16u : 32u;
            const uint64_t lw_addr = (c1_zb_lw_addr != 0ull) ? c1_zb_lw_addr : zb_layer_w_buf_->address();
            DirectTpcTensor t_gq[13] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, 2u * UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t3(sc_.moe_x_exp, DType::U8, kDim, c1_zb_mcap, zb_eloc),
                t2(sc_.moe_exp_cnt, DType::I32, 64u, zb_eloc),
                t2(sc_.moe_exp_tw, DType::F32, 256u, zb_eloc),
                t2(sc_.moe_exp_sx, DType::F32, 256u, zb_eloc),
                t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                t1(c1_zb_qman_addr, DType::I32, c1_zb_qman_bytes / 4u),
                t1(c1_zb_cfg_addr, DType::I32, 32u),
                t2(lw_addr, DType::I32, 4u, 40u),
                t1(sc_.moe_meta, DType::I32, use_tp_moe() ? 512u : 384u),
            };
            const uint32_t s_gq[1] = {uint32_t(l)};
            const int tt_gq[13] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, 8, 9, -1, -1};
            const int st_gq[1] = {1};
            const bool gq_split2 = (zb_eloc < 96u);
            const uint32_t gq_grid = gq_split2 ? (zb_eloc / 2u) : (zb_eloc / 4u);
            const uint32_t gq_tpcs = gq_split2 ? 24u : (overlap_s2_c1 ? std::min<uint32_t>(24u, zb_eloc / 4u) : 24u);
            pl.add_tpc_grid(k_.c1_zb_gather_qman, t_gq, s_gq, {gq_grid, 1, 1, 1, 1}, 0, gq_tpcs,
                            sob_rg, cred_rg, /*sig_sob=*/-1, 0xa,
                            db_patch ? std::span<const int>(tt_gq) : std::span<const int>{}, 0,
                            db_patch ? std::span<const int>(st_gq) : std::span<const int>{}, /*override_fence=*/3,
                            /*tpc_start=*/0u);
            return;
        }
        if (c1_zb_sram) {
            if (direct_sh_c1) {
                const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
                const uint32_t Sh_in = uint32_t(tp4_sh_inter());
                const int sob_shsw = sob.next_sob++;
                DirectTpcTensor t_sw[2] = {
                    t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                    t2(sc_.sh_act, DType::BF16, Sh_in, UT),
                };
                const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
                const uint32_t cred_shsw = sob.add_tpc_into(
                    pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT, sob_sh13, cred_sh13_m, sob_shsw,
                    tp_sw, {}, {}, /*override_fence=*/2, ts_sw);
                pl.end_mme_stage();
                const std::array<int, 4> pt_sh2 = {-1, db_patch ? 5 : -1, -1, -1};
                pl.add_mme(tmpl_sh2_tp4_c1, sc_.sh_act, bf16_sh2_addr_[l], sc_.y_moe_part, 0,
                           sob_shsw, cred_shsw, /*sig_sob=*/-1, pt_sh2, /*override_fence=*/2);
            }
            if (use_tp4_moe_) {
                const uint32_t k_sram = (T <= 6) ? 36u : 48u;
                const uint32_t l_off = uint32_t(std::max(0, l - c1_zb_sram_start()) * int(e_loc));
                const uint32_t s_pk[2] = {l_off, (T > 6) ? 1u : 0u};
                const int st_pk[2] = {1, -1};
                DirectTpcTensor t_pk[13] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t2(sc_.top_w, DType::F32, kTopK, UT),
                    t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                    t1(sc_.tok_active, DType::I32, UT),
                    t3(sc_.moe_x_exp, DType::U8, kDim, 8u, k_sram),
                    t2(sc_.moe_exp_cnt, DType::I32, 64u, k_sram),
                    t2(sc_.moe_exp_tw, DType::F32, 256u, k_sram),
                    t2(sc_.moe_exp_sx, DType::F32, 256u, k_sram),
                    t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                    t2(sc_.moe_meta, DType::I32, 128u, 2u),
                    t1(c1_zb_qman_addr, DType::I32, c1_zb_qman_bytes / 4u),
                    t1(c1_zb_cfg_addr, DType::I32, 64u),
                };
                pl.add_tpc_grid(k_.c1_sram_tp4_pack, t_pk, s_pk, {24u, 1, 1, 1, 1}, 0, 24u,
                                sob_rg, cred_rg, /*sig_sob=*/-1, 0xa, {}, 0,
                                db_patch ? std::span<const int>(st_pk) : std::span<const int>{}, /*override_fence=*/3,
                                /*tpc_start=*/0u);
                return;
            }
            const uint32_t k_sram = uint32_t(c1_sram_kcap_);
            const uint32_t l_off = uint32_t(std::max(0, l - c1_zb_sram_start()) * int(e_loc));
            const uint32_t s_pk[3] = {l_off, k_sram, e_loc};
            const int st_pk[3] = {1, -1, -1};
            if (T <= 6) {
                DirectTpcTensor t_pk[13] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t2(sc_.top_w, DType::F32, kTopK, UT),
                    t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                    t3(sc_.moe_x_exp, DType::U8, kDim, 8u, k_sram),
                    t2(sc_.moe_exp_cnt, DType::I32, 64u, k_sram),
                    t2(sc_.moe_exp_tw, DType::F32, 256u, k_sram),
                    t2(sc_.moe_exp_sx, DType::F32, 256u, k_sram),
                    t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                    t2(sc_.moe_meta, DType::I32, 128u, 2u),
                    t2(sc_.moe_grp, DType::I32, 384u, 4u),
                    t1(sc_.moe_route_cnt, DType::I32, 64u),
                    t2(sc_.idx_glob, DType::I32, kTopK, UT),
                };
                pl.add_tpc_grid(k_.c1_moe_pack, t_pk, s_pk, {UT, 1, 1, 1, 1}, 0, UT,
                                sob_rg, cred_rg, /*sig_sob=*/-1, 0xa, {}, 0,
                                db_patch ? std::span<const int>(st_pk) : std::span<const int>{}, /*override_fence=*/3,
                                /*tpc_start=*/0u);
            } else {
                DirectTpcTensor t_pk[14] = {
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t2(sc_.top_w, DType::F32, kTopK, UT),
                    t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                    t1(sc_.tok_active, DType::I32, UT),
                    t3(sc_.moe_x_exp, DType::U8, kDim, 8u, k_sram),
                    t2(sc_.moe_exp_cnt, DType::I32, 64u, k_sram),
                    t2(sc_.moe_exp_tw, DType::F32, 256u, k_sram),
                    t2(sc_.moe_exp_sx, DType::F32, 256u, k_sram),
                    t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                    t2(sc_.moe_meta, DType::I32, 128u, 2u),
                    t2(sc_.moe_grp, DType::I32, 384u, 4u),
                    t1(sc_.moe_route_cnt, DType::I32, 64u),
                    t2(sc_.idx_glob, DType::I32, kTopK, UT),
                };
                pl.add_tpc_grid(k_.zb_moe_pack, t_pk, s_pk, {UT, 1, 1, 1, 1}, 0, overlap_s2_c1 ? UT : 24u,
                                sob_rg, cred_rg, /*sig_sob=*/-1, 0xa, {}, 0,
                                db_patch ? std::span<const int>(st_pk) : std::span<const int>{}, /*override_fence=*/3,
                                /*tpc_start=*/0u);
            }
            return;
        }
        const int sob_mp = sob.next_sob++;
        DirectTpcTensor t_pl[3] = {
            t2(sc_.idx_local, DType::I32, kTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
        };
        const uint32_t s_eloc[1] = {e_loc};
        const uint32_t cred_mp = sob.add_tpc_into(pl, k_.moe_plan, t_pl, s_eloc, 1u, sob_rg, cred_rg, sob_mp);
        if (direct_sh_c1) {
            const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
            const uint32_t Sh_in = uint32_t(tp4_sh_inter());
            const int sob_shsw = sob.next_sob++;
            DirectTpcTensor t_sw[2] = {
                t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                t2(sc_.sh_act, DType::BF16, Sh_in, UT),
            };
            const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
            const uint32_t cred_shsw = sob.add_tpc_into(
                pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT, sob_sh13, cred_sh13_m, sob_shsw,
                24, {}, {}, /*override_fence=*/2);
            pl.end_mme_stage();
            cred_sh13 = sob.add_mme_into(pl, tmpl_sh2_tp4_c1, sc_.sh_act, bf16_sh2_addr_[l], sc_.y_moe_part,
                                         sob_shsw, cred_shsw, sob_vmoe_dn);
        }
        sob.last_sob = sob_mp;
        sob.last_credits = cred_mp;
    } else {
    const int sob_ready = sob.next_sob++;
    uint32_t cred_ready = 0u;
    if (direct_sh_c1) {
        pl.end_mme_stage();
        pl.add_mme(tmpl_sh13_tp4_c1, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y,
                   0, -1, 0u, sob_ready);
        cred_ready += tmpl_sh13_tp4_c1.signal_count;
    }

    const uint32_t tb6 = (UT + 5u) / 6u;
    DirectTpcTensor t_mp[3] = {
        t2(sc_.h, DType::BF16, 4 * kDim, UT),
        t2(shared_w_->addr(lp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
        t2(sc_.hc_mixes, DType::F32, 32u, UT),
    };
    cred_gw += sob.add_tpc_into(pl, k_.hc_mix_proj, t_mp, s_eps_fn, 24u * tb6, sob_h_ready, cred_h_ready, sob_gw);

    if (use_fp8_shared_expert_) {
        const uint32_t sh_hm = hilo_sh ? 2u : 1u;
        DirectTpcTensor t_shx[3] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.x_ffn_f8, DType::U8, kDim, sh_hm * UT),
            t2(sc_.sh_x_scale, DType::F32, 64u, UT),
        };
        cred_ready += sob.add_tpc_into(pl, hilo_sh ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn,
                                       t_shx, {}, UT,
                                       use_seam_a_mega ? -1 : sob_xn,
                                       use_seam_a_mega ? 0u : cred_xn, sob_ready);
    }
    const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), eplb_route_e_start(l, T, e_start), e_loc};
    if (ep4_eplb_active_) {
        DirectTpcTensor t_rg[6] = {
            t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
            t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
            t1(eplb_lut_addr(l), DType::I32, kNumExperts),
            t2(sc_.idx_local, DType::I32, kTopK, UT),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t2(sc_.idx_glob, DType::I32, kTopK, UT),
        };
        cred_ready += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, UT, sob_gw, cred_gw, sob_ready);
    } else {
        DirectTpcTensor t_rg[5] = {
            t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
            t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
            t2(sc_.idx_local, DType::I32, kTopK, UT),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t2(sc_.idx_glob, DType::I32, kTopK, UT),
        };
        cred_ready += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UT, sob_gw, cred_gw, sob_ready);
    }

    DirectTpcTensor t_sko[6] = {
        t2(sc_.hc_mixes, DType::F32, 32u, UT),
        t1(shared_w_->addr(lp + ".hc_ffn.scale"), DType::F32, 3),
        t1(shared_w_->addr(lp + ".hc_ffn.base"), DType::F32, 24),
        t2(sc_.pre_mix_a, DType::F32, 4, UT),
        t2(sc_.hc_post, DType::F32, 4, UT),
        t2(sc_.hc_comb, DType::F32, 16, UT),
    };
    const bool sk_split_vpa = dsv41_sinkhorn_split_eligible(UT, 24u);
    const uint32_t s_sko[2] = {f32_bits(kHcEps), dsv41_sinkhorn_iters_arg(20u, sk_split_vpa)};
    cred_ready += sob.add_tpc_into(pl, k_.hc_sinkhorn_only, t_sko, s_sko,
                                   sk_split_vpa ? (2u * UT) : UT, -1, 0u, sob_ready);
    sob.last_sob = sob_ready;
    sob.last_credits = cred_ready;

    if (c1_zb_sram) {
        if (direct_sh_c1) {
            const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
            const uint32_t Sh_in = uint32_t(tp4_sh_inter());
            const int sob_shsw = sob.next_sob++;
            DirectTpcTensor t_sw[2] = {
                t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                t2(sc_.sh_act, DType::BF16, Sh_in, UT),
            };
            const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
            const uint32_t cred_shsw = sob.add_tpc_into(
                pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT,
                sob_ready, cred_ready, sob_shsw);
            pl.end_mme_stage();
            pl.add_mme(tmpl_sh2_tp4_c1, sc_.sh_act, bf16_sh2_addr_[l], sc_.y_moe_part,
                       0, sob_shsw, cred_shsw, /*sig_sob=*/-1);
            sob.last_sob = sob_shsw;
            sob.last_credits = cred_shsw;
        }
        if (use_tp4_moe_) {
            const uint32_t k_sram = (T <= 6) ? 36u : 48u;
            const uint32_t l_off = uint32_t(std::max(0, l - c1_zb_sram_start()) * int(e_loc));
            const uint32_t s_pk[2] = {l_off, (T > 6) ? 1u : 0u};
            DirectTpcTensor t_pk[13] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                t1(sc_.tok_active, DType::I32, UT),
                t3(sc_.moe_x_exp, DType::U8, kDim, 8u, k_sram),
                t2(sc_.moe_exp_cnt, DType::I32, 64u, k_sram),
                t2(sc_.moe_exp_tw, DType::F32, 256u, k_sram),
                t2(sc_.moe_exp_sx, DType::F32, 256u, k_sram),
                t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                t2(sc_.moe_meta, DType::I32, 128u, 2u),
                t1(c1_zb_qman_addr, DType::I32, c1_zb_qman_bytes / 4u),
                t1(c1_zb_cfg_addr, DType::I32, 64u),
            };
            sob.add_tpc(pl, k_.c1_sram_tp4_pack, t_pk, s_pk, 24u, /*is_final=*/true);
            return;
        }
        const uint32_t k_sram = uint32_t(c1_sram_kcap_);
        const uint32_t l_off = uint32_t((l - c1_zb_sram_start()) * int(e_loc));
        const uint32_t s_pk[3] = {l_off, k_sram, e_loc};
        if (T <= 6) {
            DirectTpcTensor t_pk[13] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                t3(sc_.moe_x_exp, DType::U8, kDim, 8u, k_sram),
                t2(sc_.moe_exp_cnt, DType::I32, 64u, k_sram),
                t2(sc_.moe_exp_tw, DType::F32, 256u, k_sram),
                t2(sc_.moe_exp_sx, DType::F32, 256u, k_sram),
                t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                t2(sc_.moe_meta, DType::I32, 128u, 2u),
                t2(sc_.moe_grp, DType::I32, 384u, 4u),
                t1(sc_.moe_route_cnt, DType::I32, 64u),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            sob.add_tpc(pl, k_.c1_moe_pack, t_pk, s_pk, UT, /*is_final=*/true);
        } else {
            DirectTpcTensor t_pk[14] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                t1(sc_.tok_active, DType::I32, UT),
                t3(sc_.moe_x_exp, DType::U8, kDim, 8u, k_sram),
                t2(sc_.moe_exp_cnt, DType::I32, 64u, k_sram),
                t2(sc_.moe_exp_tw, DType::F32, 256u, k_sram),
                t2(sc_.moe_exp_sx, DType::F32, 256u, k_sram),
                t3(sc_.moe_tok_em, DType::I32, 64u, kTopK, UT),
                t2(sc_.moe_meta, DType::I32, 128u, 2u),
                t2(sc_.moe_grp, DType::I32, 384u, 4u),
                t1(sc_.moe_route_cnt, DType::I32, 64u),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            sob.add_tpc(pl, k_.zb_moe_pack, t_pk, s_pk, UT, /*is_final=*/true);
        }
        return;
    }

    pl.end_mme_stage();
    }
    const int sob_vmoe_dn_eff = fast_defer_c1 ? sob_vmoe_dn : sob.next_sob++;
    if (!fast_defer_c1) {
    const int sob_ready = sob.last_sob;
    const uint32_t cred_ready = sob.last_credits;
    if (direct_sh_c1) {
        const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
        const uint32_t Sh_in = uint32_t(tp4_sh_inter());
        const int sob_shsw = sob.next_sob++;
        DirectTpcTensor t_sw[2] = {
            t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
            t2(sc_.sh_act, DType::BF16, Sh_in, UT),
        };
        const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
        const uint32_t cred_shsw = sob.add_tpc_into(
            pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT,
            sob_ready, cred_ready, sob_shsw);
        cred_sh13 = sob.add_mme_into(pl, tmpl_sh2_tp4_c1, sc_.sh_act, bf16_sh2_addr_[l], sc_.y_moe_part,
                                     sob_shsw, cred_shsw, sob_vmoe_dn_eff);
        sob.last_sob = sob_shsw;
        sob.last_credits = cred_shsw;
    } else if (use_fp8_shared_expert_) {
        const DenseF8Mmes& g_sh13 = use_tp4_dense_ ? f8_sh13_tp4_ : f8_sh13_;
        const MmeTemplate& tm_s13 = pick_ver_f8_sh(g_sh13, T, hilo_sh);
        cred_sh13 = sob.add_mme_into(pl, tm_s13, sc_.x_ffn_f8, bf16_sh13_addr_[l], sc_.sh_y,
                                     sob_ready, cred_ready, sob_vmoe_dn_eff);
    } else if (!is_dp2_tp4()) {
        const MmeTemplate& tm_s13 = use_tp4_dense_
            ? tmpl_sh13_tp4_c1
            : pick_c1_tree_mme_checked(T, mme_sh13_t6_, mme_sh13_t8_, mme_sh13_t12_);
        cred_sh13 = sob.add_mme_into(pl, tm_s13, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y,
                                     sob_ready, cred_ready, sob_vmoe_dn_eff);
    }

    DirectTpcTensor t_pl[3] = {
        t2(sc_.idx_local, DType::I32, kTopK, UT),
        t2(sc_.moe_grp, DType::I32, 384, 4),
        t1(sc_.moe_meta, DType::I32, 64),
    };
    const uint32_t s_eloc[1] = {e_loc};
    sob.add_tpc(pl, k_.moe_plan, t_pl, s_eloc, 1u);
    }

    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    uint32_t cred_dn = 0u;
    validate_ep_only_vmoe_allowed(use_tp_moe(), use_tp_w13_tb(), "dspark_emit:c1_zb_vmoe");
    // Never feed startup-rotated WHT-64 w2_c_code_addr_[l] into unrotated mxfp4_vmoe_f8_dn on unpromoted SRAM layers;
    // fall through to exact BF16 mxfp4_vmoe_up/dn (raw MXFP4) when fp8_w13_addr_[l]==0 && layer_uses_wht64(l).
    if (zb_vmoe_3 && (fp8_w13_addr_[l] != 0 || !layer_uses_wht64(l))) {
        const uint64_t act_f8_addr = sc_.moe_act;
        const uint64_t act_sc_addr = align256_u(sc_.moe_act + uint64_t(kInterDim) * uint64_t(kTopK) * uint64_t(UT));
        if (fp8_w13_addr_[l] != 0) {
            DirectTpcTensor t_up[9] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                t2(sc_.moe_grp, DType::I32, 384, 4),
                t1(sc_.moe_meta, DType::I32, 64),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, e_loc),
                t2(w13_c_scale_addr_[l], DType::BF16, 2 * kInterDim, e_loc),
                t3(act_f8_addr, DType::U8, kInterDim, kTopK, UT),
                t3(act_sc_addr, DType::F32, 32u, kTopK, UT),
            };
            if (layer_wht_rot(l) == WhtRotBlockSize::Wht32) {
                throw std::logic_error("dsv41: fail-closed: f8_vmoe_f8_up does not support WHT-32 (rot=2)");
            }
            const uint32_t s_lim_l[1] = {f32_bits(layer_uses_wht64(l) ? -kSwigluLimit : kSwigluLimit)};
            sob.add_tpc(pl, k_.f8_vmoe_f8_up, t_up, s_lim_l, 24u);

            DirectTpcTensor t_dn[7] = {
                t3(act_f8_addr, DType::U8, kInterDim, kTopK, UT),
                t3(act_sc_addr, DType::F32, 32u, kTopK, UT),
                t2(sc_.moe_grp, DType::I32, 384, 4),
                t1(sc_.moe_meta, DType::I32, 64),
                t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, e_loc),
                t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
                t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
            };
            cred_dn = sob.add_tpc_into(pl, k_.f8_vmoe_f8_dn, t_dn, {}, 24u,
                                       sob.last_sob, sob.last_credits, sob_vmoe_dn_eff);
        } else {
            DirectTpcTensor t_up[11] = {
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                t2(sc_.moe_grp, DType::I32, 384, 4),
                t1(sc_.moe_meta, DType::I32, 64),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t3(expert_w_->addr(lp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, e_loc),
                t3(expert_w_->addr(lp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, e_loc),
                t2(w13_c_code_addr_[l], DType::U8, 2 * kInterDim, e_loc),
                t2(w13_c_scale_addr_[l], DType::BF16, 2 * kInterDim, e_loc),
                t3(act_f8_addr, DType::U8, kInterDim, kTopK, UT),
                t3(act_sc_addr, DType::F32, 32u, kTopK, UT),
            };
            sob.add_tpc(pl, k_.mxfp4_vmoe_f8_up, t_up, s_lim, 24u);

            DirectTpcTensor t_dn[9] = {
                t3(act_f8_addr, DType::U8, kInterDim, kTopK, UT),
                t3(act_sc_addr, DType::F32, 32u, kTopK, UT),
                t2(sc_.moe_grp, DType::I32, 384, 4),
                t1(sc_.moe_meta, DType::I32, 64),
                t3(expert_w_->addr(lp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, e_loc),
                t3(expert_w_->addr(lp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, e_loc),
                t2(w2_c_code_addr_[l], DType::U8, kDim, e_loc),
                t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
                t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
            };
            cred_dn = sob.add_tpc_into(pl, k_.mxfp4_vmoe_f8_dn, t_dn, {}, 24u,
                                       sob.last_sob, sob.last_credits, sob_vmoe_dn_eff);
        }
    } else if (fp8_w13_addr_[l] != 0 && use_moe_fp8_143_) {
        DirectTpcTensor t_up[7] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, e_loc),
            t2(w13_c_scale_addr_[l], DType::BF16, 2 * kInterDim, e_loc),
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
        };
        if (layer_wht_rot(l) == WhtRotBlockSize::Wht32) {
            throw std::logic_error("dsv41: fail-closed: f8_vmoe_up does not support WHT-32 (rot=2)");
        }
        const uint32_t s_lim_l[1] = {f32_bits(layer_uses_wht64(l) ? -kSwigluLimit : kSwigluLimit)};
        sob.add_tpc(pl, k_.f8_vmoe_up, t_up, s_lim_l, 24u);

        DirectTpcTensor t_dn[6] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, e_loc),
            t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
        };
        cred_dn = sob.add_tpc_into(pl, k_.f8_vmoe_dn, t_dn, {}, 24u,
                                   sob.last_sob, sob.last_credits, sob_vmoe_dn_eff);
    } else if (fp8_w13_addr_[l] != 0) {
        DirectTpcTensor t_up[6] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, e_loc),
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
        };
        sob.add_tpc(pl, k_.h8_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[5] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, e_loc),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
        };
        cred_dn = sob.add_tpc_into(pl, k_.h8_vmoe_dn, t_dn, {}, 24u,
                                   sob.last_sob, sob.last_credits, sob_vmoe_dn_eff);
    } else {
        DirectTpcTensor t_up[7] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t3(expert_w_->addr(lp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, e_loc),
            t3(expert_w_->addr(lp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, e_loc),
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[6] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(expert_w_->addr(lp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, e_loc),
            t3(expert_w_->addr(lp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, e_loc),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
        };
        cred_dn = sob.add_tpc_into(pl, k_.mxfp4_vmoe_dn, t_dn, {}, 24u,
                                   sob.last_sob, sob.last_credits, sob_vmoe_dn_eff);
    }
    sob.last_sob = sob_vmoe_dn_eff;
    sob.last_credits = cred_dn + cred_sh13;

    const bool f32_moe = !use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1) && !direct_sh_c1;
    DirectTpcTensor t_rd[3] = {
        t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
        t2(sc_.idx_local, DType::I32, kTopK, UT),
        t2(sc_.y_moe_part, f32_moe ? DType::F32 : DType::BF16, kDim, UT),
    };
    const uint32_t s_rd[1] = {(direct_sh_c1 ? 1u : 0u) | (f32_moe ? 2u : 0u)};
    sob.add_tpc(pl, k_.moe_reduce, t_rd, s_rd, 20u * UT, /*is_final=*/true);
}

void Dsv41Engine::emit_verify_layer_hc_ffn(DirectPlan& pl, int l, int T_loc, bool db_patch, bool with_sh13) {
    if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
    // Phase 7 W1.3 + Phase 8 W2.1d + Phase 9C-2: Deferred hc_ffn (24-TPC exact F32 hc_mix_proj + 2-NR/3-NR Sinkhorn,
    // OR on Track B DP8 with_sh13=true: overlapped (hc_mix_proj || bf16_to_f8_hilo) -> (hc_sinkhorn_only || d_sh13_f8) behind HCL AG!)
    const std::string lp = "l" + std::to_string(l);
    const uint32_t UT = uint32_t(T_loc);
    const uint32_t tb6 = (UT + 5u) / 6u;
    const uint32_t s_eps[1] = {f32_bits(kNormEps)};
    const int tt_mp[3] = {-1, 0, -1};
    const int tt_sko[6] = {-1, 1, 2, -1, -1, -1};
    const bool use_mme_hcmix_sh13 = with_sh13 && !use_tp4_dense_ && use_hbm_bf16_dense_ &&
                                    g2m::w55_mme_hcmix_sh13_t_allowed(T_loc);
    const bool use_sk2_hc_sh13 = cfg_.mme_splitk && use_mme_hcmix_sh13 && (T_loc <= 128) &&
                                 (mme_hcmix_sk2_t6_.signal_count > 0) && (rt_.sram_usable() >= (512ull << 10));
    const uint32_t hc_sk_rows_sh13 = use_sk2_hc_sh13 ? dsv41_split_k2_row_stride(UT, 24u) : UT;
    const uint64_t hc_mix_dst_sh13 = use_sk2_hc_sh13 ? align256_u(rt_.sram_base() + (384ull << 10)) : sc_.hc_mixes;
    const uint32_t hc_mix_dim0 = use_mme_hcmix_sh13 ? 24u : 32u;
    SobTracker sob;
    if (with_sh13) {
        const DenseF8Mmes& g_sh13 = use_tp4_dense_ ? f8_sh13_tp4_ : f8_sh13_;
        const std::array<int, 4> sh13_tags = db_patch ? std::array<int, 4>{-1, 3, -1, -1}
                                                      : std::array<int, 4>{-1, -1, -1, -1};
        const int sob_hc = sob.next_sob++;
        uint32_t c_hc = 0u;
        if (use_mme_hcmix_sh13) {
            const MmeTemplate& tmpl_hc = use_sk2_hc_sh13
                ? pick_verify_mme_checked(T_loc, mme_hcmix_sk2_t6_, mme_hcmix_sk2_t12_, mme_hcmix_sk2_t24_, mme_hcmix_sk2_t48_, mme_hcmix_sk2_t96_, mme_p_hcmix_sk2_128_)
                : pick_verify_mme_checked(T_loc, mme_hcmix_t6_, mme_hcmix_t12_, mme_hcmix_t24_, mme_hcmix_t48_, mme_hcmix_t96_, mme_p_hcmix_128_);
            const std::array<int, 4> hc_tags = db_patch ? std::array<int, 4>{-1, 0, -1, -1}
                                                        : std::array<int, 4>{-1, -1, -1, -1};
            c_hc = sob.add_mme_into(pl, tmpl_hc, sc_.h, bf16_hc_ffn_fn_[l], hc_mix_dst_sh13,
                                    -1, 0u, sob_hc, hc_tags);
            pl.end_mme_stage();
        } else {
            DirectTpcTensor t_mp[3] = {
                t2(sc_.h, DType::BF16, 4 * kDim, UT),
                t2(shared_w_->addr(lp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
                t2(sc_.hc_mixes, DType::F32, hc_mix_dim0, UT),
            };
            c_hc = sob.add_tpc_into(
                pl, k_.hc_mix_proj, t_mp, s_eps, 24u * tb6, -1, 0u, sob_hc, 24u,
                db_patch ? std::span<const int>(tt_mp) : std::span<const int>{});
        }

        int sob_shx = -1;
        uint32_t c_shx = 0u;
        if (use_fp8_shared_expert_) {
            const bool hilo_sh = layer_sh_hilo(l, T_loc);
            const uint32_t sh_hm = hilo_sh ? 2u : 1u;
            sob_shx = sob.next_sob++;
            DirectTpcTensor t_shx[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_ffn_f8, DType::U8, kDim, sh_hm * UT),
                t2(sc_.sh_x_scale, DType::F32, 64u, UT),
            };
            c_shx = sob.add_tpc_into(pl, hilo_sh ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn,
                                     t_shx, {}, UT, -1, 0u, sob_shx, 24u);
            pl.add_mme(pick_ver_f8_sh(g_sh13, T_loc, hilo_sh), sc_.x_ffn_f8, bf16_sh13_addr_[l], sc_.sh_y,
                       0, sob_shx, c_shx, /*sig_sob=*/-1, sh13_tags);
        } else {
            const MmeTemplate& t_s13 = use_tp4_dense_
                ? pick_verify_mme_checked(T_loc, mme_sh13_tp4_t6_, mme_sh13_tp4_t12_, mme_sh13_tp4_t24_, mme_sh13_tp4_t48_, mme_sh13_tp4_t96_, mme_p_sh13_tp4_128_)
                : pick_verify_mme_checked(T_loc, mme_sh13_t6_,     mme_sh13_t12_,     mme_sh13_t24_,     mme_sh13_t48_,     mme_sh13_t96_,     mme_p_sh13_128_);
            pl.add_mme(t_s13, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y, 0, -1, 0u, /*sig_sob=*/-1, sh13_tags);
        }

        if (use_mme_hcmix_sh13) {
            DirectTpcTensor t_sk[10] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t2(hc_mix_dst_sh13, DType::F32, 24u, use_sk2_hc_sh13 ? (2u * hc_sk_rows_sh13) : UT),
                t1(shared_w_->addr(lp + ".hc_ffn.scale"), DType::F32, 3),
                t1(shared_w_->addr(lp + ".hc_ffn.base"), DType::F32, 24),
                t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.pre_mix_a, DType::F32, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, 16, UT),
            };
            const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps),
                                      20u | 0x300u | (use_sk2_hc_sh13 ? 0x400u : 0u)};
            const int tt_sk[10] = {-1, -1, -1, 1, 2, -1, -1, -1, -1, -1};
            pl.add_tpc_grid(k_.hc_sinkhorn_pre_norm, t_sk, s_sk, {UT, 1, 1, 1, 1}, 0, 24, sob_hc, c_hc, /*sig_sob=*/-1,
                            0xa, db_patch ? std::span<const int>(tt_sk) : std::span<const int>{});
        } else {
            DirectTpcTensor t_sko[6] = {
                t2(sc_.hc_mixes, DType::F32, hc_mix_dim0, UT),
                t1(shared_w_->addr(lp + ".hc_ffn.scale"), DType::F32, 3),
                t1(shared_w_->addr(lp + ".hc_ffn.base"), DType::F32, 24),
                t2(sc_.pre_mix_a, DType::F32, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, 16, UT),
            };
            const bool sk_split_sh = dsv41_sinkhorn_split_eligible(UT, 24u);
            const uint32_t s_sko[2] = {f32_bits(kHcEps), dsv41_sinkhorn_iters_arg(20u, sk_split_sh)};
            pl.add_tpc_grid(k_.hc_sinkhorn_only, t_sko, s_sko, {sk_split_sh ? (2u * UT) : UT, 1, 1, 1, 1},
                            0, 24, sob_hc, c_hc, /*sig_sob=*/-1,
                            0xa, db_patch ? std::span<const int>(tt_sko) : std::span<const int>{});
        }
        return;
    }
    DirectTpcTensor t_mp[3] = {
        t2(sc_.h, DType::BF16, 4 * kDim, UT),
        t2(shared_w_->addr(lp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
        t2(sc_.hc_mixes, DType::F32, 32u, UT),
    };
    sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_eps, 24u * tb6, false, -2, 0, 24,
                db_patch ? std::span<const int>(tt_mp) : std::span<const int>{});

    DirectTpcTensor t_sko[6] = {
        t2(sc_.hc_mixes, DType::F32, 32u, UT),
        t1(shared_w_->addr(lp + ".hc_ffn.scale"), DType::F32, 3),
        t1(shared_w_->addr(lp + ".hc_ffn.base"), DType::F32, 24),
        t2(sc_.pre_mix_a, DType::F32, 4, UT),
        t2(sc_.hc_post, DType::F32, 4, UT),
        t2(sc_.hc_comb, DType::F32, 16, UT),
    };
    const bool sk_split_def = dsv41_sinkhorn_split_eligible(UT, 24u);
    const uint32_t s_sko[2] = {f32_bits(kHcEps), dsv41_sinkhorn_iters_arg(20u, sk_split_def)};
    sob.add_tpc(pl, k_.hc_sinkhorn_only, t_sko, s_sko, sk_split_def ? (2u * UT) : UT, /*is_final=*/true, -2, 0, 24,
                db_patch ? std::span<const int>(tt_sko) : std::span<const int>{});
}

void Dsv41Engine::emit_verify_layer_pre_g1(DirectPlan& pl, int l, int T, bool fuse_prev_post_moe,
                                           bool single_slot_t12) {
    // Phase 7 W1.3: Lightweight DP2xTP4 Group-1 C1 pre-attn (Engram on L1/L14 + hc_attn only;
    // skips KV cache & attention while Group 0 runs attention, keeping sc_.h/pre_mix_b/hc_post/hc_comb bit-exact!).
    const std::string lp = "l" + std::to_string(l);
    const uint32_t UT = uint32_t(T);
    const uint32_t tb6 = (UT + 5u) / 6u;
    const uint32_t s_eps[1] = {f32_bits(kNormEps)};
    SobTracker sob;

    if (fuse_prev_post_moe) {
        // Group 1 skips attention so it never reads sc_.x_norm; Stage 0 only needs 24-TPC hc_post to update sc_.h!
        const bool c1_ver_ag = dspark_c1_.c1_ver_ag;
        const bool c1_packed_ag = is_dp2_tp4() && dspark_c1_.use_c1_zb_mme && c1_use_ep8_ag() && c1_ver_ag;
        const uint32_t W = uint32_t(cfg_.world_size);
        const uint32_t c1_ag_stride_e = 2u * UT * uint32_t(kDim);
        const uint64_t c1_packed_aux_addr = sc_.y_moe_ag + uint64_t(UT) * uint64_t(kDim) * 2ull;
        const uint64_t sub_addr = c1_ver_ag ? sc_.y_moe_ag : sc_.y_moe_sum;
        DirectTpcTensor t_sub = c1_ver_ag
            ? t3(sub_addr, DType::BF16, kDim, UT, W)
            : t2(sub_addr, DType::BF16, kDim, UT);
        DirectTpcTensor t_aux = c1_packed_ag
            ? t3(c1_packed_aux_addr, DType::BF16, kDim, UT, uint32_t(tp_size_))
            : t2(sc_.s_out, DType::BF16, kDim, UT);
        if (c1_packed_ag) {
            t_sub.strides[0] = 1u; t_sub.strides[1] = kDim; t_sub.strides[2] = c1_ag_stride_e;
            t_aux.strides[0] = 1u; t_aux.strides[1] = kDim; t_aux.strides[2] = c1_ag_stride_e;
        }
        DirectTpcTensor t_hp[6] = {
            t_sub,
            t_aux,
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
        };
        const uint32_t s_hp[1] = {(c1_packed_ag ? (1u | 32u) : 0u) | (c1_ver_ag ? 4u : 0u)};
        sob.add_tpc(pl, k_.hc_post, t_hp, s_hp, 40u * UT);
    }

    if (l == 1 || l == 14) {
        const int eng_i = (l == 1) ? 0 : 1;
        const uint64_t emb_addr = (l == 1) ? sc_.engram_emb_l1 : sc_.engram_emb_l14;
        const uint32_t tb4 = (UT + 3u) / 4u;
        const bool c1_1p_safe = (T > 1 && !single_slot_t12) && (c1_dense_1pass_ >= 1);
        const bool hilo_qkv = layer_dense_hilo(l, kDenseHiloBitWqkv, use_hbm_fp8_dense_hilo_ && !c1_1p_safe);
        const bool hilo_eng = (T == 1)
            ? layer_dense_hilo(l, kDenseHiloBitEng, use_hbm_fp8_dense_hilo_)
            : layer_dense_hilo(l, kDenseHiloBitEng, hilo_qkv);
        const EngramWkvMode eng_mode = dsv41_resolve_engram_wkv_mode(
            use_fp8_engwkv_, hilo_eng, use_hbm_bf16_dense_, use_mxfp8_engwkv_);
        if (eng_mode == EngramWkvMode::Fp8_HiLo || eng_mode == EngramWkvMode::Fp8_1Pass) {
            const uint32_t hm_eng = (eng_mode == EngramWkvMode::Fp8_HiLo) ? 2u : 1u;
            const MmeTemplate* tmpl_f8 = nullptr;
            if (T == 1)       tmpl_f8 = hilo_eng ? &f8_engwkv_.t2  : &f8_engwkv_.t1;
            else if (T == 6)  tmpl_f8 = hilo_eng ? &f8_engwkv_.t12 : &f8_engwkv_.t6;
            else if (T == 8)  tmpl_f8 = hilo_eng ? &f8_engwkv_.t16 : &f8_engwkv_.t8;
            else if (T == 12) tmpl_f8 = hilo_eng ? &f8_engwkv_.t24 : &f8_engwkv_.t12;
            else {
                throw std::invalid_argument(
                    "dsv41: fail-closed emit_verify_layer_pre_g1 FP8 engwkv unsupported T=" + std::to_string(T));
            }
            DirectTpcTensor t_eq[3] = {
                t2(emb_addr, DType::BF16, 6144, UT),
                t2(sc_.act_f8, DType::U8, 6144, hm_eng * UT),
                t2(sc_.dense_x_scale, DType::F32, 64, UT),
            };
            sob.add_tpc(pl, hilo_eng ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_eq, {}, UT);
            sob.add_mme(pl, *tmpl_f8, sc_.act_f8, bf16_engwkv_addr_[eng_i], sc_.engram_kv);
            DirectTpcTensor t_eg[6] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.engram_kv, DType::BF16, 25600, hm_eng * UT),
                t2(shared_w_->addr(lp + ".engram.qk_w"), DType::F32, kDim, 4),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t1(f8_engwkv_scale_addr_[eng_i], DType::F32, 25600),
                t2(sc_.dense_x_scale, DType::F32, 64, UT),
            };
            const uint32_t s_eg[2] = {f32_bits(kNormEps), hilo_eng ? 1u : 0u};
            sob.add_tpc(pl, k_.engram_gate_f8, t_eg, s_eg, 4u * UT);
        } else {
            if (eng_mode == EngramWkvMode::Bf16_Mme) {
                const MmeTemplate& tmpl_ew = (T <= 6) ? mme_engwkv_t6_ : mme_engwkv_t12_;
                sob.add_mme(pl, tmpl_ew, emb_addr, bf16_engwkv_addr_[eng_i], sc_.engram_kv);
            } else {
                DirectTpcTensor t_ew[4] = {
                    t3(emb_addr, DType::BF16, 6144, 1, UT),
                    t3(shared_w_->addr(lp + ".engram.wkv.w"), DType::U8, 25600, 6144, 1),
                    t3(shared_w_->addr(lp + ".engram.wkv.s"), DType::U8, 25600, 192, 1),
                    t3(sc_.engram_kv, DType::BF16, 25600, 1, UT),
                };
                sob.add_tpc(pl, k_.mxfp8_gemm_b, t_ew, {}, 100u * tb4);
            }
            DirectTpcTensor t_eg[4] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.engram_kv, DType::BF16, 25600, UT),
                t2(shared_w_->addr(lp + ".engram.qk_w"), DType::F32, kDim, 4),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
            };
            sob.add_tpc(pl, k_.engram_gate, t_eg, s_eps, 4u * UT);
        }
    }

    DirectTpcTensor t_mp[3] = {
        t2(sc_.h, DType::BF16, 4 * kDim, UT),
        t2(shared_w_->addr(lp + ".hc_attn.fn"), DType::F32, 4 * kDim, 24),
        t2(sc_.hc_mixes, DType::F32, 32u, UT),
    };
    sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_eps, 24u * tb6);

    DirectTpcTensor t_sko[6] = {
        t2(sc_.hc_mixes, DType::F32, 32u, UT),
        t1(shared_w_->addr(lp + ".hc_attn.scale"), DType::F32, 3),
        t1(shared_w_->addr(lp + ".hc_attn.base"), DType::F32, 24),
        t2(sc_.pre_mix_b, DType::F32, 4, UT),
        t2(sc_.hc_post, DType::F32, 4, UT),
        t2(sc_.hc_comb, DType::F32, 16, UT),
    };
    const bool sk_split_g1 = dsv41_sinkhorn_split_eligible(UT, 24u);
    const uint32_t s_sko[2] = {f32_bits(kHcEps), dsv41_sinkhorn_iters_arg(20u, sk_split_g1)};
    sob.add_tpc(pl, k_.hc_sinkhorn_only, t_sko, s_sko, sk_split_g1 ? (2u * UT) : UT, /*is_final=*/true);
}

void Dsv41Engine::emit_mtp_layer_pre_g1(DirectPlan& pl, int m, int T) {
    const std::string mp = "mtp" + std::to_string(m);
    const uint32_t UT = uint32_t(T);
    const uint32_t tb6 = (UT + 5u) / 6u;
    const bool use_bf16_hcmix = use_hbm_bf16_dense_ && (T == 5) && (k_.hc_mix_proj_bf16 != 0) &&
                                (bf16_mtp_hc_attn_fn_[m] != 0);
    const bool use_mme_hcmix = !use_bf16_hcmix && use_hbm_bf16_dense_ && (T == 5) && (mme_hcmix_t5_.signal_count > 0);
    SobTracker sob;

    if (use_bf16_hcmix) {
        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, UT),
            t2(bf16_mtp_hc_attn_fn_[m], DType::BF16, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 32, UT),
        };
        const uint32_t s_mp[1] = {f32_bits(kNormEps)};
        sob.add_tpc(pl, k_.hc_mix_proj_bf16, t_mp, s_mp, 24u * tb6);

        DirectTpcTensor t_sko[6] = {
            t2(sc_.hc_mixes, DType::F32, 32, UT),
            t1(shared_w_->addr(mp + ".hc_attn.scale"), DType::F32, 3),
            t1(shared_w_->addr(mp + ".hc_attn.base"), DType::F32, 24),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const bool sk_split_mg1_bf = dsv41_sinkhorn_split_eligible(UT, 24u);
        const uint32_t s_sko[2] = {f32_bits(kHcEps), dsv41_sinkhorn_iters_arg(20u, sk_split_mg1_bf)};
        sob.add_tpc(pl, k_.hc_sinkhorn_only, t_sko, s_sko, sk_split_mg1_bf ? (2u * UT) : UT, /*is_final=*/true);
    } else if (use_mme_hcmix) {
        sob.add_mme(pl, mme_hcmix_t5_, sc_.h, bf16_mtp_hc_attn_fn_[m], sc_.hc_mixes);
        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t2(sc_.hc_mixes, DType::F32, 24, UT),
            t1(shared_w_->addr(mp + ".hc_attn.scale"), DType::F32, 3),
            t1(shared_w_->addr(mp + ".hc_attn.base"), DType::F32, 24),
            t1(shared_w_->addr(mp + ".attn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u | 0x100u};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, /*is_final=*/true);
    } else {
        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, UT),
            t2(shared_w_->addr(mp + ".hc_attn.fn"), DType::F32, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 32u, UT),
        };
        const uint32_t s_mp[1] = {f32_bits(kNormEps)};
        sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * tb6);

        DirectTpcTensor t_sko[6] = {
            t2(sc_.hc_mixes, DType::F32, 32u, UT),
            t1(shared_w_->addr(mp + ".hc_attn.scale"), DType::F32, 3),
            t1(shared_w_->addr(mp + ".hc_attn.base"), DType::F32, 24),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const bool sk_split_mg1 = dsv41_sinkhorn_split_eligible(UT, 24u);
        const uint32_t s_sko[2] = {f32_bits(kHcEps), dsv41_sinkhorn_iters_arg(20u, sk_split_mg1)};
        sob.add_tpc(pl, k_.hc_sinkhorn_only, t_sko, s_sko, sk_split_mg1 ? (2u * UT) : UT, /*is_final=*/true);
    }
}

void Dsv41Engine::emit_verify_layer_moe_glob(DirectPlan& pl, int l, int T_glob, uint64_t x_in_addr, uint64_t y_out_addr) {
    const std::string lp = "l" + std::to_string(l);
    const int e_loc = ep_local_experts();
    const int e_start = ep_e_start_default();
    const uint32_t UG = uint32_t(T_glob);
    const uint32_t tg4 = uint32_t((T_glob + 3) / 4);
    SobTracker sob;

    const int ver_mme_min = 48;
    const bool has_hbm_fp8 = (fp8_w13_addr_[l] != 0);
    const bool use_moe_mme = !use_moe_fp8_143_ && has_hbm_fp8 && (T_glob >= ver_mme_min);

    const MmeTemplate* gt_tmpl = nullptr;
    if (T_glob == 6) gt_tmpl = &mme_gate_t6_;
    else if (T_glob == 8) gt_tmpl = &mme_gate_t8_;
    else if (T_glob == 48) gt_tmpl = &mme_gate_t48_;
    else if (T_glob == 96) gt_tmpl = &mme_gate_t96_;
    else if (T_glob == 128) gt_tmpl = &mme_p_gate_128_;
    else if (T_glob == 192) gt_tmpl = &mme_gate_t192_;
    else if (T_glob == 384) gt_tmpl = &mme_gate_t384_;
    else if (T_glob == 24) gt_tmpl = &mme_gate_t32_;  // EP4 C4 fallback (safe: x_glob/gate_logits >= 384)

    int s_ready_gather = -1;
    uint32_t cred_ready_gather = 0;
    if (gt_tmpl != nullptr) {
        const int s_gate = sob.next_sob++;
        pl.add_mme(*gt_tmpl, x_in_addr, shared_w_->addr(lp + ".gate.w"), sc_.gate_logits, 0, -1, 0, s_gate);
        sob.last_sob = s_gate;
        sob.last_credits = gt_tmpl->signal_count;
        if (use_moe_mme) {
            s_ready_gather = sob.next_sob++;
            DirectTpcTensor t_cast[2] = {
                t2(x_in_addr, DType::BF16, kDim, UG),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            };
            cred_ready_gather += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UG, -1, 0, s_ready_gather);
        }
    } else {
        DirectTpcTensor t_gt[3] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(shared_w_->addr(lp + ".gate.w"), DType::BF16, kDim, kNumExperts),
            t2(sc_.gate_logits, DType::F32, kNumExperts, UG),
        };
        const uint32_t s_one[1] = {f32_bits(1.0f)};
        sob.add_tpc(pl, k_.bf16_gemm4, t_gt, s_one, uint32_t(kNumExperts) * tg4);
        if (use_moe_mme) {
            DirectTpcTensor t_cast[2] = {
                t2(x_in_addr, DType::BF16, kDim, UG),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            };
            sob.add_tpc(pl, k_.bf16_to_h8, t_cast, {}, 20u * UG);
        }
    }

    const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), eplb_route_e_start(l, T_glob, uint32_t(e_start)), uint32_t(e_loc)};
    if (ep4_eplb_active_) {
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

    if (use_moe_mme) {
        // Zero-bubble VLM-cached Gather + 1/3-2/3 MME||TPC pipeline:
        //   gather[0..15] (~18 us!) -> (w13[0..15] || gather[16..47]) -> (w13[16..47] || swiglu[0..15]) -> (w2[0..15] || swiglu[16..47]) -> w2[16..47] -> reduce!
        const uint32_t m_cap = (T_glob <= 48) ? 32u : 64u;
        const MmeTemplate& t_m13 = (m_cap == 32u) ? mme_moe13_fp8_t32_ : mme_moe13_fp8_t64_;
        const MmeTemplate& t_m2  = (m_cap == 32u) ? mme_moe2_fp8_t32_  : mme_moe2_fp8_t64_;
        const int e_half = (e_loc >= 32) ? 16 : (e_loc / 2);  // 16 + 32 split on EP8!
        const uint64_t x_stride = uint64_t(m_cap) * kDim;
        const uint64_t w13_stride = uint64_t(2 * kInterDim) * kDim;
        const uint64_t y13_stride = uint64_t(m_cap) * (2 * kInterDim) * 2;
        const uint64_t a_stride = uint64_t(m_cap) * kInterDim;
        const uint64_t w2_stride = uint64_t(kDim) * kInterDim;
        const uint64_t y2_stride = uint64_t(m_cap) * kDim * 2;
        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};

        // 1. Gather Slice A (0..e_half-1) -> sob_ga_a
        const int sob_ga_a = sob.next_sob++;
        DirectTpcTensor t_ga_a[7] = {
            t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UG),
            t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
            t3(sc_.moe_x_exp, DType::U8, kDim, m_cap, uint32_t(e_half)),
            t2(sc_.moe_exp_cnt, DType::I32, 64, uint32_t(e_half)),
            t2(sc_.moe_exp_tw, DType::F32, 256, uint32_t(e_half)),
            t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
        };
        const uint32_t s_ga_a[1] = {m_cap};
        const uint32_t cred_ga_a = sob.add_tpc_into(pl, k_.moe_mme_gather, t_ga_a, s_ga_a, uint32_t(e_half),
                                                    sob.last_sob, sob.last_credits, sob_ga_a);

        // 2a. MME w13 Slice A (0..e_half-1, waits sob_ga_a) -> sob_w13a
        const int sob_w13a = sob.next_sob++;
        for (int e = 0; e < e_half; ++e) {
            pl.add_mme(t_m13,
                       sc_.moe_x_exp + uint64_t(e) * x_stride,
                       fp8_w13_addr_[l] + uint64_t(e) * w13_stride,
                       sc_.moe_y_w13 + uint64_t(e) * y13_stride,
                       0, (e == 0) ? sob_ga_a : -1, (e == 0) ? cred_ga_a : 0u, sob_w13a);
        }
        const uint32_t cred_w13a = t_m13.signal_count * uint32_t(e_half);

        // 2b. TPC Gather Slice B (e_half..e_loc-1, runs right after Slice A on TPC while MME runs w13[A]!) -> sob_ga_b
        const int sob_ga_b = sob.next_sob++;
        DirectTpcTensor t_ga_b[7] = {
            t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UG),
            t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
            t3(sc_.moe_x_exp + uint64_t(e_half) * x_stride, DType::U8, kDim, m_cap, uint32_t(e_loc - e_half)),
            t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, uint32_t(e_loc - e_half)),
            t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, uint32_t(e_loc - e_half)),
            t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
        };
        const uint32_t s_ga_b[1] = {m_cap | (uint32_t(e_half) << 16)};
        const uint32_t cred_ga_b = sob.add_tpc_into(pl, k_.moe_mme_gather, t_ga_b, s_ga_b, uint32_t(e_loc - e_half),
                                                    -1, 0u, sob_ga_b);

        // 3a. MME w13 Slice B (waits sob_ga_b -> 0 us bubble since gather[B] finished during w13[A]!) -> sob_w13b
        const int sob_w13b = sob.next_sob++;
        for (int e = e_half; e < e_loc; ++e) {
            pl.add_mme(t_m13,
                       sc_.moe_x_exp + uint64_t(e) * x_stride,
                       fp8_w13_addr_[l] + uint64_t(e) * w13_stride,
                       sc_.moe_y_w13 + uint64_t(e) * y13_stride,
                       0, (e == e_half) ? sob_ga_b : -1, (e == e_half) ? cred_ga_b : 0u, sob_w13b);
        }
        const uint32_t cred_w13b = t_m13.signal_count * uint32_t(e_loc - e_half);

        // 3b. TPC SwiGLU Slice A (waits sob_w13a, overlapped behind MME w13 Slice B!)
        const int sob_swa = sob.next_sob++;
        DirectTpcTensor t_swa[4] = {
            t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, m_cap, uint32_t(e_half)),
            t2(sc_.moe_exp_cnt, DType::I32, 64, uint32_t(e_half)),
            t2(sc_.moe_exp_tw, DType::F32, 256, uint32_t(e_half)),
            t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap, uint32_t(e_half)),
        };
        const uint32_t cred_swa = sob.add_tpc_into(pl, k_.moe_mme_swiglu, t_swa, s_lim,
                                                   3u * uint32_t(e_half), sob_w13a, cred_w13a, sob_swa);

        // 4. TPC SwiGLU Slice B (waits sob_w13b, overlapped behind MME w2 Slice A!)
        const int sob_swb = sob.next_sob++;
        DirectTpcTensor t_swb[4] = {
            t3(sc_.moe_y_w13 + uint64_t(e_half) * y13_stride, DType::BF16, 2 * kInterDim, m_cap, uint32_t(e_loc - e_half)),
            t2(sc_.moe_exp_cnt + uint64_t(e_half) * 64ull * 4ull, DType::I32, 64, uint32_t(e_loc - e_half)),
            t2(sc_.moe_exp_tw + uint64_t(e_half) * 256ull * 4ull, DType::F32, 256, uint32_t(e_loc - e_half)),
            t3(sc_.moe_act_exp + uint64_t(e_half) * a_stride, DType::U8, kInterDim, m_cap, uint32_t(e_loc - e_half)),
        };
        const uint32_t cred_swb = sob.add_tpc_into(pl, k_.moe_mme_swiglu, t_swb, s_lim,
                                                   3u * uint32_t(e_loc - e_half), sob_w13b, cred_w13b, sob_swb);

        // 5. MME w2 Slice A (waits sob_swa) + Slice B (waits sob_swb) -> single fan-in sob_w2!
        const int sob_w2 = sob.next_sob++;
        for (int e = 0; e < e_half; ++e) {
            pl.add_mme(t_m2,
                       sc_.moe_act_exp + uint64_t(e) * a_stride,
                       fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                       sc_.moe_y_w2 + uint64_t(e) * y2_stride,
                       0, (e == 0) ? sob_swa : -1, (e == 0) ? cred_swa : 0u, sob_w2);
        }
        for (int e = e_half; e < e_loc; ++e) {
            pl.add_mme(t_m2,
                       sc_.moe_act_exp + uint64_t(e) * a_stride,
                       fp8_w2_addr_[l] + uint64_t(e) * w2_stride,
                       sc_.moe_y_w2 + uint64_t(e) * y2_stride,
                       0, (e == e_half) ? sob_swb : -1, (e == e_half) ? cred_swb : 0u, sob_w2);
        }
        sob.last_sob = sob_w2;
        sob.last_credits = t_m2.signal_count * uint32_t(e_loc);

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

    // Grouped TPC fallback (C8 TG=48 or EP4)
    validate_ep_only_vmoe_allowed(use_tp_moe(), use_tp_w13_tb(), "dspark_emit:verify_moe_glob");
    DirectTpcTensor t_mp[3] = {
        t2(sc_.idx_local, DType::I32, kTopK, UG),
        t2(sc_.moe_grp, DType::I32, 384, 4),
        t1(sc_.moe_meta, DType::I32, 64),
    };
    const uint32_t s_eloc[1] = {uint32_t(e_loc)};
    sob.add_tpc(pl, k_.moe_plan, t_mp, s_eloc, 1u);

    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    if (fp8_w13_addr_[l] != 0 && use_moe_fp8_143_) {
        DirectTpcTensor t_up[7] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UG),
            t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, uint32_t(e_loc)),
            t2(w13_c_scale_addr_[l], DType::BF16, 2 * kInterDim, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG),
        };
        if (layer_wht_rot(l) == WhtRotBlockSize::Wht32) {
            throw std::logic_error("dsv41: fail-closed: f8_vmoe_up does not support WHT-32 (rot=2)");
        }
        const uint32_t s_lim_l[1] = {f32_bits(layer_uses_wht64(l) ? -kSwigluLimit : kSwigluLimit)};
        sob.add_tpc(pl, k_.f8_vmoe_up, t_up, s_lim_l, 24u);

        DirectTpcTensor t_dn[6] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, uint32_t(e_loc)),
            t2(w2_c_scale_addr_[l], DType::BF16, kDim, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UG),
        };
        sob.add_tpc(pl, k_.f8_vmoe_dn, t_dn, {}, 24u);
    } else if (fp8_w13_addr_[l] != 0) {
        DirectTpcTensor t_up[6] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UG),
            t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG),
        };
        sob.add_tpc(pl, k_.h8_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[5] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UG),
        };
        sob.add_tpc(pl, k_.h8_vmoe_dn, t_dn, {}, 24u);
    } else {
        DirectTpcTensor t_up[7] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UG),
            t3(expert_w_->addr(lp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(lp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[6] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(expert_w_->addr(lp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(lp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UG),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_dn, t_dn, {}, 24u);
    }

    const bool f32_moe = (!use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1)) || dp2_moe_f32();
    DirectTpcTensor t_rd[3] = {
        t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UG),
        t2(sc_.idx_local, DType::I32, kTopK, UG),
        t2(y_out_addr, f32_moe ? DType::F32 : DType::BF16, kDim, UG),
    };
    const uint32_t s_rd[1] = {f32_moe ? 2u : 0u};
    sob.add_tpc(pl, k_.moe_reduce, t_rd, s_rd, 20u * UG, /*is_final=*/true);
}

void Dsv41Engine::emit_moe_gather_plan(DirectPlan& pl, int T_glob, uint32_t m_cap, uint32_t topk, uint32_t e_loc,
                                        bool high_sram, uint64_t x_addr, uint32_t x_row_stride, bool fp8_143,
                                        bool w13_hilo) {
    const uint32_t UG = uint32_t(T_glob);
    const bool use_high = high_sram || (!use_hbm_fp8_moe_ && e_loc > 64u);
    const uint32_t max_per_tpc = std::max<uint32_t>(4u, (UG + 23u) / 24u);
    uint64_t s_cnt = 0, s_hits = 0;
    uint32_t cnt_stride = 64u;
    sram_route_addrs(rt_.sram_base(), use_high, s_cnt, s_hits, cnt_stride, e_loc);
    const uint32_t w13_hm = (fp8_143 && w13_hilo) ? 2u : 1u;
    DirectTpcTensor t_xg = t2(x_addr ? x_addr : sc_.x_glob_fp8, DType::U8, kDim, w13_hm * UG);
    if (x_row_stride > 0) {
        t_xg.strides[0] = 1u;
        t_xg.strides[1] = x_row_stride;
    }
    const uint32_t s_shift = (e_loc >= 48u && e_loc <= 128u && T_glob >= 48) ? 3u : 0u;
    const uint32_t n_slices = 1u << s_shift;
    const uint32_t s_gs[2] = {m_cap, topk | (s_shift << 8) | ((fp8_143 && w13_hilo) ? (1u << 10) : 0u)};
    if (fp8_143) {
        DirectTpcTensor t_gs[10] = {
            t_xg,
            t1(sc_.top_w, DType::F32, topk * UG),
            t2(sc_.moe_x_scale, DType::F32, 64u, UG),
            t2(s_cnt, DType::I32, cnt_stride, 24u),
            t3(s_hits, DType::I32, max_per_tpc, e_loc, 24u),
            t3(sc_.moe_x_exp, DType::U8, kDim, w13_hm * m_cap, e_loc),
            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc),
            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc),
            t2(sc_.moe_exp_sx, DType::F32, 256, e_loc),
            t3(sc_.moe_tok_em, DType::I32, 64, topk, UG),
        };
        pl.add_tpc_grid(k_.moe_gather_sram_f8, t_gs, s_gs, {n_slices * e_loc, 1, 1, 1, 1}, 0, 24, -1, 0, /*sig_sob=*/-2);
    } else {
        DirectTpcTensor t_gs[8] = {
            t_xg,
            t1(sc_.top_w, DType::F32, topk * UG),
            t2(s_cnt, DType::I32, cnt_stride, 24u),
            t3(s_hits, DType::I32, max_per_tpc, e_loc, 24u),
            t3(sc_.moe_x_exp, DType::U8, kDim, m_cap, e_loc),
            t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc),
            t2(sc_.moe_exp_tw, DType::F32, 256, e_loc),
            t3(sc_.moe_tok_em, DType::I32, 64, topk, UG),
        };
        pl.add_tpc_grid(k_.moe_gather_sram, t_gs, s_gs, {n_slices * e_loc, 1, 1, 1, 1}, 0, 24, -1, 0, /*sig_sob=*/-2);
    }
}

void Dsv41Engine::emit_verify_layer_moe_prep(DirectPlan& pl, int l, int T_glob, uint64_t x_in_addr, uint32_t m_cap,
                                             bool route_only, bool fp8_143, bool db_patch, bool w13_hilo) {
    if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
    const std::string lp = "l" + std::to_string(l);
    const int e_loc = ep_local_experts();
    const int e_start = ep_e_start_default();
    const uint32_t UG = uint32_t(T_glob);
    SobTracker sob;

    const MmeTemplate* gt_tmpl = nullptr;
    const bool gate_split2 = (T_glob == 768);
    if (cfg_.mme_splitk && (rt_.sram_usable() >= (512ull << 10))) {
        if (T_glob == 6) gt_tmpl = &mme_gate_sk2_t6_;
        else if (T_glob == 8) gt_tmpl = &mme_gate_sk2_t8_;
        else if (T_glob == 12) gt_tmpl = &mme_gate_sk2_t12_;
        else if (T_glob == 16) gt_tmpl = &mme_gate_sk2_t16_;
        else if (T_glob == 24) gt_tmpl = &mme_gate_sk2_t24_;
        else if (T_glob == 32) gt_tmpl = &mme_gate_sk2_t32_;
        else if (T_glob == 48) gt_tmpl = &mme_gate_sk2_t48_;
        else if (T_glob == 64) gt_tmpl = &mme_gate_sk2_t64_;
        else if (T_glob == 96) gt_tmpl = &mme_gate_sk2_t96_;
        else if (T_glob == 128) gt_tmpl = &mme_p_gate_sk2_128_;
    }
    const bool use_sk2_gt = (gt_tmpl != nullptr) && (gt_tmpl->signal_count > 0);
    if (!use_sk2_gt) gt_tmpl = nullptr;
    const uint64_t gt_dst = use_sk2_gt ? align256_u(rt_.sram_base()) : sc_.gate_logits;
    if (!gt_tmpl) {
        if (T_glob == 6) gt_tmpl = &mme_gate_t6_;
        else if (T_glob == 8) gt_tmpl = &mme_gate_t8_;
        else if (T_glob == 12) gt_tmpl = &mme_gate_t16_;
        else if (T_glob == 16) gt_tmpl = &mme_gate_t16_;
        else if (T_glob == 24) gt_tmpl = &mme_gate_t32_;
        else if (T_glob == 32) gt_tmpl = &mme_gate_t32_;
        else if (T_glob == 48) gt_tmpl = &mme_gate_t48_;
        else if (T_glob == 64) gt_tmpl = &mme_gate_t64_;
        else if (T_glob == 96) gt_tmpl = &mme_gate_t96_;
        else if (T_glob == 128) gt_tmpl = &mme_p_gate_128_;
        else if (T_glob == 192) gt_tmpl = &mme_gate_t192_;
        else if (T_glob == 256) gt_tmpl = &mme_p_gate_256_;
        else if (T_glob == 384 || T_glob == 768) gt_tmpl = &mme_gate_t384_;
        else if (T_glob == 512 && mme_p_gate_512_.signal_count > 0) gt_tmpl = &mme_p_gate_512_;
        else if (T_glob == 1024 && mme_p_gate_1024_.signal_count > 0) gt_tmpl = &mme_p_gate_1024_;
        else if (T_glob == 2048 && mme_p_gate_2048_.signal_count > 0) gt_tmpl = &mme_p_gate_2048_;
    }

    const int s_gate = sob.next_sob++;
    uint32_t gate_sigs = gt_tmpl->signal_count;
    const std::array<int, 4> gw_tags = db_patch ? std::array<int, 4>{-1, 0, -1, -1}
                                                : std::array<int, 4>{-1, -1, -1, -1};
    if (gate_split2) {
        pl.add_mme(*gt_tmpl, x_in_addr, shared_w_->addr(lp + ".gate.w"), sc_.gate_logits, 0, -1, 0, s_gate, gw_tags);
        pl.add_mme(*gt_tmpl,
                   x_in_addr + 384ull * uint64_t(kDim) * 2ull,
                   shared_w_->addr(lp + ".gate.w"),
                   sc_.gate_logits + 384ull * uint64_t(kNumExperts) * 4ull,
                   0, -1, 0, s_gate, gw_tags);
        gate_sigs = 2u * gt_tmpl->signal_count;
    } else {
        pl.add_mme(*gt_tmpl, x_in_addr, shared_w_->addr(lp + ".gate.w"), gt_dst, 0, -1, 0, s_gate, gw_tags);
    }
    const int s_ready = sob.next_sob++;
    uint32_t cred_ready = 0;
    if (fp8_143) {
        DirectTpcTensor t_cast[3] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.x_glob_fp8, DType::U8, kDim, (w13_hilo ? 2u : 1u) * UG),
            t2(sc_.moe_x_scale, DType::F32, 64u, UG),
        };
        cred_ready += sob.add_tpc_into(pl, w13_hilo ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn,
                                       t_cast, {}, UG, -1, 0, s_ready);
    } else {
        DirectTpcTensor t_cast[2] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
        };
        cred_ready += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UG, -1, 0, s_ready);
    }

    const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK) | (use_sk2_gt ? 0x10000u : 0u),
                              eplb_route_e_start(l, T_glob, uint32_t(e_start)), uint32_t(e_loc)};
    const uint32_t gt_rows = use_sk2_gt ? (2u * UG) : UG;
    if (ep4_eplb_active_) {
        DirectTpcTensor t_rg[6] = {
            t2(gt_dst, DType::F32, kNumExperts, gt_rows),
            t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
            t1(eplb_lut_addr(l), DType::I32, kNumExperts),
            t2(sc_.idx_local, DType::I32, kTopK, UG),
            t2(sc_.top_w, DType::F32, kTopK, UG),
            t2(sc_.idx_glob, DType::I32, kTopK, UG),
        };
        const int tt_rg[6] = {-1, 1, 2, -1, -1, -1};
        const int st_rg[4] = {-1, -1, 0, -1};
        cred_ready += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, UG, s_gate, gate_sigs, s_ready, 24,
                                       db_patch ? std::span<const int>(tt_rg) : std::span<const int>{},
                                       db_patch ? std::span<const int>(st_rg) : std::span<const int>{});
    } else {
        DirectTpcTensor t_rg[5] = {
            t2(gt_dst, DType::F32, kNumExperts, gt_rows),
            t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
            t2(sc_.idx_local, DType::I32, kTopK, UG),
            t2(sc_.top_w, DType::F32, kTopK, UG),
            t2(sc_.idx_glob, DType::I32, kTopK, UG),
        };
        const int tt_rg[5] = {-1, 1, -1, -1, -1};
        cred_ready += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UG, s_gate, gate_sigs, s_ready, 24,
                                       db_patch ? std::span<const int>(tt_rg) : std::span<const int>{});
    }
    sob.last_sob = s_ready;
    sob.last_credits = cred_ready;

    const bool use_high = !use_hbm_fp8_moe_ && (e_loc > 64);
    const uint64_t min_sram = use_high ? kDsv41HighSramMinUsable : (256ull << 10);
    if ((e_loc <= 128 || use_tp_moe()) && rt_.sram_usable() >= min_sram) {
        const uint32_t max_per_tpc = std::max<uint32_t>(4u, (UG + 23u) / 24u);
        uint64_t s_cnt = 0, s_hits = 0;
        uint32_t cnt_stride = 64u;
        sram_route_addrs(rt_.sram_base(), use_high, s_cnt, s_hits, cnt_stride, uint32_t(e_loc));
        const uint64_t hits_bytes = uint64_t(max_per_tpc) * uint64_t(e_loc) * 24ull * 4ull;
        if (s_hits + hits_bytes > rt_.sram_base() + rt_.sram_usable()) {
            throw std::runtime_error("dsv41: SRAM route buffer exceeds sram_usable guard band");
        }
        DirectTpcTensor t_rp[5] = {
            t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UG),
            t2(s_cnt, DType::I32, cnt_stride, 24u),
            t3(s_hits, DType::I32, max_per_tpc, uint32_t(e_loc), 24u),
            t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
            t1(sc_.tok_active, DType::I32, 1u),
        };
        const uint32_t s_rp[2] = {uint32_t(kTopK), uint32_t(e_loc)};
        sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u, /*is_final=*/route_only);
        if (route_only) return;

        DirectTpcTensor t_gs[8] = {
            t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
            t2(s_cnt, DType::I32, cnt_stride, 24u),
            t3(s_hits, DType::I32, max_per_tpc, uint32_t(e_loc), 24u),
            t3(sc_.moe_x_exp, DType::U8, kDim, m_cap, uint32_t(e_loc)),
            t2(sc_.moe_exp_cnt, DType::I32, 64, uint32_t(e_loc)),
            t2(sc_.moe_exp_tw, DType::F32, 256, uint32_t(e_loc)),
            t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
        };
        const uint32_t s_gs[2] = {m_cap, uint32_t(kTopK)};
        sob.add_tpc(pl, k_.moe_gather_sram, t_gs, s_gs, uint32_t(e_loc), /*is_final=*/true);
        return;
    }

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
    sob.add_tpc(pl, k_.moe_mme_gather, t_ga, s_mcap, uint32_t(e_loc), /*is_final=*/true);
}

void Dsv41Engine::emit_sram_moe_chunks(int T_glob, uint32_t m_cap, uint64_t y_out_addr,
                                       DirectDynMmeSet* dyn_set,
                                       std::unique_ptr<DirectPlan> w13[4],
                                       std::unique_ptr<DirectPlan> w2[4],
                                       std::unique_ptr<DirectPlan>& reduce_pl,
                                       uint32_t k_chunk,
                                       int w2_hilo_override,
                                       bool reduce_accum,
                                       bool use_wht64) {
    const uint32_t e_loc = uint32_t(ep_local_experts());  // 96 on EP4
    const uint32_t UG = uint32_t(T_glob);
    const int l_sram = hbm_fp8_layers_;
    const bool w2_hilo = use_wht64 ? false : ((w2_hilo_override >= 0) ? (w2_hilo_override != 0) : use_moe_w2_hilo_);
    const uint32_t m_cap_w2 = w2_hilo ? (2u * m_cap) : m_cap;
    const uint32_t sw_hilo_bit = w2_hilo ? 0x100u : 0u;
    const uint32_t sw_wht64_bit = use_wht64 ? dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) : 0u;
    const uint32_t rd_hilo_bit = w2_hilo ? 0x200u : 0u;

    if (l_sram >= 40) {
        for (uint32_t c = 0; c < 4u; ++c) {
            w13[c].reset();
            w2[c].reset();
        }
    } else {
        const uint64_t sb = align4k_u(rt_.sram_base());
        constexpr uint64_t kW13Bytes = uint64_t(2 * kInterDim) * uint64_t(kDim);   // 22.50 MiB
        constexpr uint64_t kW2Bytes  = uint64_t(kDim) * uint64_t(kInterDim);       // 11.25 MiB
        const uint64_t s_w13[2]      = {sb, sb + kW13Bytes};
        const uint64_t s_w2_pair[2]  = {sb, sb + 2ull * kW2Bytes};

        const uint64_t w13_w = mxfp4_w13_w_addr_[l_sram];
        const uint64_t w13_s = mxfp4_w13_s_addr_[l_sram];
        const uint64_t w2_w  = mxfp4_w2_w_addr_[l_sram];
        const uint64_t w2_s  = mxfp4_w2_s_addr_[l_sram];
        const uint32_t e_all = uint32_t(40 - l_sram) * e_loc;  // Single static 3D tensor covering remaining SRAM layers (ZERO ECB patches!)
        const uint32_t par_shift = (UG >= 192u) ? 2u : 1u;
        const uint32_t s_lim[2] = {f32_bits(kSwigluLimit), par_shift};
        const uint32_t par_shift_f8 = (UG >= 192u) ? 4u : ((UG >= 96u) ? 3u : 2u);

        const uint32_t kChunk = k_chunk;
        const uint32_t kPairsChunk = (kChunk + 1u) / 2u;
        for (uint32_t c = 0; c < 4u; ++c) {
            const uint32_t e_beg = c * kChunk;
            const uint32_t e_cnt = (e_beg < e_loc) ? std::min<uint32_t>(kChunk, e_loc - e_beg) : 0u;
            if (e_cnt == 0) {
                w13[c].reset();
                w2[c].reset();
                continue;
            }

            // w13[c]: Zero-Patch Tiered SRAM Ping-Pong (deq4 || dyn_mme) + indirect moe_sram_swiglu!
            w13[c] = std::make_unique<DirectPlan>(rt_);
            {
                auto& pl = *w13[c];
                for (uint32_t k = 0; k < e_cnt; ++k) {
                    const uint32_t buf = k & 1u;
                    const int f_buf = (buf == 0u) ? 3 : 2;
                    const int s_deq = int(k);
                    const int s_mme = (k + 2u < e_cnt) ? int(48u + k) : 94;
                    const int w_deq = (k < 2u) ? -1 : int(48u + (k - 2u));

                    pl.set_opt_id(int(k));
                    if (k >= 2u) pl.set_next_dyn_wait(int(k - 2u));
                    if (use_moe_fp8_143_) {
                        DirectTpcTensor td[5] = {
                            t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                            t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                            t2(w13_c_code_addr_[l_sram], DType::U8, 2 * kInterDim, e_all),
                            t1(sc_.moe_meta, DType::I32, e_loc),
                            t2(s_w13[buf], DType::U8, 2 * kInterDim, kDim),
                        };
                        const uint32_t sd[3] = {0u, e_beg + k, 4u};
                        pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {18u * 4u, 1, 1, 1, 1}, 0, 24, w_deq, 2u, s_deq,
                                        0xa, {}, 0, {}, f_buf);
                    } else {
                        DirectTpcTensor td[4] = {
                            t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                            t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                            t1(sc_.moe_meta, DType::I32, e_loc),
                            t2(s_w13[buf], DType::U8, 2 * kInterDim, kDim),
                        };
                        const uint32_t sd[4] = {0u, e_beg + k, 4u, 113u};
                        pl.add_tpc_grid(k_.mxfp4_deq_fp8, td, sd, {18u * 4u, 1, 1, 1, 1}, 0, 24, w_deq, 2u, s_deq,
                                        0xa, {}, 0, {}, f_buf);
                    }
                    pl.add_dyn_mme(dyn_set, e_beg + k, s_deq, s_mme, f_buf);
                }
                pl.set_opt_id(-1);
                pl.set_next_dyn_wait(46);
                if (use_moe_fp8_143_) {
                    DirectTpcTensor t_sw[8] = {
                        t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, m_cap, e_cnt),
                        t2(w13_c_scale_addr_[l_sram], DType::BF16, 2 * kInterDim, e_all),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc),
                        t2(sc_.moe_exp_sx, DType::F32, 256, e_loc),
                        t2(sc_.moe_meta, DType::I32, 128u, 2u),
                        t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap_w2, e_loc),
                        t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc),
                    };
                    const uint32_t s_f8[4] = {f32_bits(kSwigluLimit), e_beg, e_cnt, par_shift_f8 | sw_hilo_bit | sw_wht64_bit};
                    pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_sw, s_f8, {(1u << par_shift_f8) * e_cnt, 1, 1, 1, 1},
                                    0, 24, 94, 2u, -1);
                } else {
                    DirectTpcTensor t_sw[5] = {
                        t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, m_cap, e_cnt),
                        t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc),
                        t2(sc_.moe_exp_tw, DType::F32, 256, e_loc),
                        t1(sc_.moe_meta + uint64_t(128u + e_beg) * 4ull, DType::I32, e_cnt),
                        t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap, e_loc),
                    };
                    pl.add_tpc_grid(k_.moe_sram_swiglu, t_sw, s_lim, {9u * (1u << par_shift) * e_cnt, 1, 1, 1, 1},
                                    0, 24, 94, 2u, -1);
                }
                pl.prepare();
            }

            // w2[c]: Zero-Patch 2-Expert Paired Tiered SRAM Ping-Pong (deq2 || paired dyn_mme)
            w2[c] = std::make_unique<DirectPlan>(rt_);
            {
                auto& pl = *w2[c];
                const uint32_t n_pairs = (e_cnt + 1u) / 2u;
                for (uint32_t p = 0; p < n_pairs; ++p) {
                    const uint32_t buf = p & 1u;
                    const int f_buf = (buf == 0u) ? 3 : 2;
                    const int s_deq = int(p);
                    const int s_mme = (p + 2u < n_pairs) ? int(24u + p) : 45;
                    const int w_deq = (p < 2u) ? -1 : int(24u + (p - 2u));

                    pl.set_opt_id(int(p));
                    if (p >= 2u) pl.set_next_dyn_wait(int(p - 2u));
                    if (use_moe_fp8_143_ && use_wht64) {
                        for (uint32_t j = 0; j < 2u; ++j) {
                            const int32_t slot_j = int32_t(e_beg + p * 2u + j);
                            const uint32_t ks2 = dsv41_mxfp4_deq_wht_ksplits(3u, layer_wht_rot_, false, slot_j);
                            DirectTpcTensor td[5] = {
                                t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                                t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                                t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                                t1(sc_.moe_meta, DType::I32, 128u),
                                t2(s_w2_pair[buf] + uint64_t(j) * kW2Bytes, DType::U8, kDim, kInterDim),
                            };
                            const uint32_t sd[3] = {0u, uint32_t(slot_j), ks2};
                            pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {20u * 3u, 1, 1, 1, 1}, 0, 24,
                                            (j == 0u) ? w_deq : -1, (j == 0u) ? 2u : 0u, s_deq,
                                            0xa, {}, 0, {}, (j == 0u) ? f_buf : -1);
                        }
                    } else if (use_moe_fp8_143_) {
                        DirectTpcTensor td[5] = {
                            t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                            t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                            t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                            t1(sc_.moe_meta, DType::I32, e_loc),
                            t3(s_w2_pair[buf], DType::U8, kDim, kInterDim, 2u),
                        };
                        const uint32_t sd[2] = {e_beg + p * 2u, 3u};
                        pl.add_tpc_grid(k_.mxfp4_deq2_f8_143, td, sd, {20u * 3u * 2u, 1, 1, 1, 1}, 0, 24, w_deq, 2u, s_deq,
                                        0xa, {}, 0, {}, f_buf);
                    } else {
                        DirectTpcTensor td[4] = {
                            t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                            t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                            t1(sc_.moe_meta, DType::I32, e_loc),
                            t3(s_w2_pair[buf], DType::U8, kDim, kInterDim, 2u),
                        };
                        const uint32_t sd[3] = {e_beg + p * 2u, 3u, 113u};
                        pl.add_tpc_grid(k_.mxfp4_deq2_fp8, td, sd, {20u * 3u * 2u, 1, 1, 1, 1}, 0, 24, w_deq, 2u, s_deq,
                                        0xa, {}, 0, {}, f_buf);
                    }
                    pl.add_dyn_mme(dyn_set, e_loc + c * kPairsChunk + p, s_deq, s_mme, f_buf);
                }
                pl.set_opt_id(-1);
                pl.prepare();
            }
        }
    }

    reduce_pl = std::make_unique<DirectPlan>(rt_);
    {
        const uint32_t g_sh = (UG == 6u) ? 2u : ((UG == 12u || (UG >= 48u && UG < 192u)) ? 1u : 0u);
        const DType y_out_dt = use_hcl_fp32_ ? DType::F32 : DType::BF16;
        const uint32_t rd_f32_bit = use_hcl_fp32_ ? 0x400u : 0u;
        if (use_moe_fp8_143_) {
            DirectTpcTensor t_rd[7] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap_w2, e_loc),
                t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc),
                t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                t2(y_out_addr, y_out_dt, kDim, UG),
                t1(sc_.moe_meta, DType::I32, 384u),
            };
            const uint32_t rd_acc_bit = reduce_accum ? 0x100u : 0u;
            const uint32_t s_rd[2] = {g_sh | rd_acc_bit | rd_hilo_bit | rd_f32_bit, uint32_t(-1)};
            reduce_pl->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1},
                                    0, 24, -1, 0, -1);
        } else {
            DirectTpcTensor t_rd[4] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap, e_loc),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                t2(y_out_addr, y_out_dt, kDim, UG),
            };
            const uint32_t s_rd[1] = {g_sh | rd_f32_bit};
            reduce_pl->add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        }
        reduce_pl->prepare();
    }
}

void Dsv41Engine::ensure_dp_shared_sram_moe_plans() {
    if (dp_shared_sram_built_) return;
    const uint32_t e_loc = uint32_t(ep_local_experts());
    const uint32_t F_loc = uint32_t(moe_inter_dim());
    const int l_sram = hbm_fp8_layers_;
    dp_shared_sram_dyn_set_ = std::make_unique<DirectDynMmeSet>(rt_, 160u, 256u,
                                                                use_tp4_moe_ ? (768u << 10) : (384u << 10));
    if (l_sram >= 40) {
        for (uint32_t c = 0; c < 4u; ++c) {
            dp_shared_sram_w13_core_[c].reset();
            dp_shared_sram_w2_[c].reset();
        }
        dp_shared_sram_built_ = true;
        return;
    }
    const uint64_t sb = align4k_u(rt_.sram_base());
    const uint64_t w13_w = mxfp4_w13_w_addr_[l_sram];
    const uint64_t w13_s = mxfp4_w13_s_addr_[l_sram];
    const uint64_t w2_w  = mxfp4_w2_w_addr_[l_sram];
    const uint64_t w2_s  = mxfp4_w2_s_addr_[l_sram];
    const uint32_t e_all = uint32_t(40 - l_sram) * e_loc;

    if (use_tp4_moe_) {
        const uint64_t kW13SlotB = uint64_t(2u * F_loc) * uint64_t(kDim);   // 5.625 MiB (x4 = 22.50 MiB)
        const uint64_t kW2SlotB  = uint64_t(kDim) * uint64_t(F_loc);        // 2.8125 MiB (x8 = 22.50 MiB)
        const uint64_t s_w13[2]      = {sb, sb + 4ull * kW13SlotB};
        const uint64_t s_w2_pair[2]  = {sb, sb + 8ull * kW2SlotB};
        const uint64_t exp_list_addr = sc_.moe_meta + 384ull * 4ull;
        constexpr uint32_t kChunk = 96u;

        for (uint32_t c = 0; c < 4u; ++c) {
            const uint32_t e_beg = c * kChunk;
            const uint32_t e_cnt = (e_beg < e_loc) ? std::min<uint32_t>(kChunk, e_loc - e_beg) : 0u;
            if (e_cnt == 0) {
                dp_shared_sram_w13_core_[c].reset();
                dp_shared_sram_w2_[c].reset();
                continue;
            }
            dp_shared_sram_w13_core_[c] = std::make_unique<DirectPlan>(rt_);
            {
                auto& pl = *dp_shared_sram_w13_core_[c];
                const uint32_t n_b13 = (e_cnt + 3u) / 4u;  // 24
                for (uint32_t b = 0; b < n_b13; ++b) {
                    const uint32_t buf = b & 1u;
                    const int f_buf = (buf == 0u) ? 3 : 2;
                    const int s_deq = int(b);
                    const int s_mme = (b + 2u < n_b13) ? int(24u + b) : 46;
                    const int w_deq = (b < 2u) ? -1 : int(24u + (b - 2u));

                    pl.set_opt_id(int(b));
                    if (b >= 2u) pl.set_next_dyn_wait(int(b - 2u));
                    DirectTpcTensor td[5] = {
                        t3(w13_w, DType::U8, 2u * F_loc, kDim / 2, e_all),
                        t3(w13_s, DType::U8, 2u * F_loc, kDim / 32, e_all),
                        t2(w13_c_code_addr_[l_sram], DType::U8, 2u * F_loc, e_all),
                        t1(exp_list_addr, DType::I32, e_loc),
                        t3(s_w13[buf], DType::U8, 2u * F_loc, kDim, 4u),
                    };
                    const uint32_t sd[3] = {e_beg + b * 4u, 4u, 4u};
                    pl.add_tpc_grid(k_.mxfp4_deq_tp4_batched_f8_143, td, sd, {24u, 1, 1, 1, 1}, 0, 24,
                                    w_deq, 2u, s_deq, 0xa, {}, 0, {}, f_buf);
                    pl.add_dyn_mme(dp_shared_sram_dyn_set_.get(), c * 24u + b, s_deq, s_mme, f_buf);
                }
                pl.set_opt_id(-1);
                pl.prepare();
            }
            dp_shared_sram_w2_[c] = std::make_unique<DirectPlan>(rt_);
            {
                auto& pl = *dp_shared_sram_w2_[c];
                const uint32_t n_b2 = (e_cnt + 7u) / 8u;  // 12
                for (uint32_t p = 0; p < n_b2; ++p) {
                    const uint32_t buf = p & 1u;
                    const int f_buf = (buf == 0u) ? 3 : 2;
                    const int s_deq = int(p);
                    const int s_mme = (p + 2u < n_b2) ? int(12u + p) : 22;
                    const int w_deq = (p < 2u) ? -1 : int(12u + (p - 2u));

                    pl.set_opt_id(int(p));
                    if (p >= 2u) pl.set_next_dyn_wait(int(p - 2u));
                    DirectTpcTensor td[5] = {
                        t3(w2_w, DType::U8, kDim, F_loc / 2, e_all),
                        t3(w2_s, DType::U8, kDim, F_loc / 32, e_all),
                        t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                        t1(exp_list_addr, DType::I32, e_loc),
                        t3(s_w2_pair[buf], DType::U8, kDim, F_loc, 8u),
                    };
                    const uint32_t sd[3] = {e_beg + p * 8u, 8u, 2u};
                    pl.add_tpc_grid(k_.mxfp4_deq_tp4_batched_f8_143, td, sd, {24u, 1, 1, 1, 1}, 0, 24,
                                    w_deq, 2u, s_deq, 0xa, {}, 0, {}, f_buf);
                    pl.add_dyn_mme(dp_shared_sram_dyn_set_.get(), 96u + c * 12u + p, s_deq, s_mme, f_buf);
                }
                pl.set_opt_id(-1);
                pl.prepare();
            }
            if (any_wht64_sram() && use_moe_fp8_143_) {
                dp_shared_sram_w2_wht64_[c] = std::make_unique<DirectPlan>(rt_);
                auto& pl = *dp_shared_sram_w2_wht64_[c];
                const uint32_t n_b2 = (e_cnt + 7u) / 8u;
                for (uint32_t p = 0; p < n_b2; ++p) {
                    const uint32_t buf = p & 1u;
                    const int f_buf = (buf == 0u) ? 3 : 2;
                    const int s_deq = int(p);
                    const int s_mme = (p + 2u < n_b2) ? int(12u + p) : 22;
                    const int w_deq = (p < 2u) ? -1 : int(12u + (p - 2u));
                    pl.set_opt_id(int(p));
                    if (p >= 2u) pl.set_next_dyn_wait(int(p - 2u));
                    for (uint32_t j = 0; j < 8u; ++j) {
                        const int32_t slot_j = int32_t(e_beg + p * 8u + j);
                        const uint32_t ks2 = dsv41_mxfp4_deq_wht_ksplits(3u, layer_wht_rot_, false, slot_j);
                        DirectTpcTensor td[5] = {
                            t3(w2_w, DType::U8, kDim, F_loc / 2, e_all),
                            t3(w2_s, DType::U8, kDim, F_loc / 32, e_all),
                            t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                            t1(exp_list_addr, DType::I32, e_loc),
                            t2(s_w2_pair[buf] + uint64_t(j) * kW2SlotB, DType::U8, kDim, F_loc),
                        };
                        const uint32_t sd[3] = {0u, uint32_t(slot_j), ks2};
                        pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {20u * 3u, 1, 1, 1, 1}, 0, 24,
                                        (j == 0u) ? w_deq : -1, (j == 0u) ? 2u : 0u, s_deq,
                                        0xa, {}, 0, {}, (j == 0u) ? f_buf : -1);
                    }
                    pl.add_dyn_mme(dp_shared_sram_dyn_set_.get(), 96u + c * 12u + p, s_deq, s_mme, f_buf);
                }
                pl.set_opt_id(-1);
                pl.prepare();
            } else {
                dp_shared_sram_w2_wht64_[c].reset();
            }
        }
        dp_shared_sram_built_ = true;
        return;
    }

    constexpr uint64_t kW13Bytes = uint64_t(2 * kInterDim) * uint64_t(kDim);   // 22.50 MiB
    constexpr uint64_t kW2Bytes  = uint64_t(kDim) * uint64_t(kInterDim);       // 11.25 MiB
    const uint64_t s_w13[2]      = {sb, sb + kW13Bytes};
    const uint64_t s_w2_pair[2]  = {sb, sb + 2ull * kW2Bytes};
    constexpr uint32_t kChunk = 48u;
    constexpr uint32_t kPairsChunk = (kChunk + 1u) / 2u;

    for (uint32_t c = 0; c < 4u; ++c) {
        const uint32_t e_beg = c * kChunk;
        const uint32_t e_cnt = (e_beg < e_loc) ? std::min<uint32_t>(kChunk, e_loc - e_beg) : 0u;
        if (e_cnt == 0) {
            dp_shared_sram_w13_core_[c].reset();
            dp_shared_sram_w2_[c].reset();
            continue;
        }
        // w13_core[c]: bucket-invariant deq4 || dyn_mme; last 2 experts signal chain_sob (bucket-specific swiglu follows in chain!).
        dp_shared_sram_w13_core_[c] = std::make_unique<DirectPlan>(rt_);
        {
            auto& pl = *dp_shared_sram_w13_core_[c];
            for (uint32_t k = 0; k < e_cnt; ++k) {
                const uint32_t buf = k & 1u;
                const int f_buf = (buf == 0u) ? 3 : 2;
                const int s_deq = int(k);
                const int s_mme = (k + 2u < e_cnt) ? int(48u + k) : 94;
                const int w_deq = (k < 2u) ? -1 : int(48u + (k - 2u));

                pl.set_opt_id(int(k));
                if (k >= 2u) pl.set_next_dyn_wait(int(k - 2u));
                if (use_moe_fp8_143_) {
                    DirectTpcTensor td[5] = {
                        t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                        t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                        t2(w13_c_code_addr_[l_sram], DType::U8, 2 * kInterDim, e_all),
                        t1(sc_.moe_meta, DType::I32, e_loc),
                        t2(s_w13[buf], DType::U8, 2 * kInterDim, kDim),
                    };
                    const uint32_t sd[3] = {0u, e_beg + k, 4u};
                    pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {18u * 4u, 1, 1, 1, 1}, 0, 24, w_deq, 2u, s_deq,
                                    0xa, {}, 0, {}, f_buf);
                } else {
                    DirectTpcTensor td[4] = {
                        t3(w13_w, DType::U8, 2 * kInterDim, kDim / 2, e_all),
                        t3(w13_s, DType::U8, 2 * kInterDim, kDim / 32, e_all),
                        t1(sc_.moe_meta, DType::I32, e_loc),
                        t2(s_w13[buf], DType::U8, 2 * kInterDim, kDim),
                    };
                    const uint32_t sd[4] = {0u, e_beg + k, 4u, 113u};
                    pl.add_tpc_grid(k_.mxfp4_deq_fp8, td, sd, {18u * 4u, 1, 1, 1, 1}, 0, 24, w_deq, 2u, s_deq,
                                    0xa, {}, 0, {}, f_buf);
                }
                pl.add_dyn_mme(dp_shared_sram_dyn_set_.get(), e_beg + k, s_deq, s_mme, f_buf);
            }
            pl.set_opt_id(-1);
            pl.prepare();
        }
        // w2[c]: 100% bucket-invariant 2-expert paired deq2 || dyn_mme.
        dp_shared_sram_w2_[c] = std::make_unique<DirectPlan>(rt_);
        {
            auto& pl = *dp_shared_sram_w2_[c];
            const uint32_t n_pairs = (e_cnt + 1u) / 2u;
            for (uint32_t p = 0; p < n_pairs; ++p) {
                const uint32_t buf = p & 1u;
                const int f_buf = (buf == 0u) ? 3 : 2;
                const int s_deq = int(p);
                const int s_mme = (p + 2u < n_pairs) ? int(24u + p) : 45;
                const int w_deq = (p < 2u) ? -1 : int(24u + (p - 2u));

                pl.set_opt_id(int(p));
                if (p >= 2u) pl.set_next_dyn_wait(int(p - 2u));
                if (use_moe_fp8_143_) {
                    DirectTpcTensor td[5] = {
                        t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                        t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                        t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                        t1(sc_.moe_meta, DType::I32, e_loc),
                        t3(s_w2_pair[buf], DType::U8, kDim, kInterDim, 2u),
                    };
                    const uint32_t sd[2] = {e_beg + p * 2u, 3u};
                    pl.add_tpc_grid(k_.mxfp4_deq2_f8_143, td, sd, {20u * 3u * 2u, 1, 1, 1, 1}, 0, 24, w_deq, 2u, s_deq,
                                    0xa, {}, 0, {}, f_buf);
                } else {
                    DirectTpcTensor td[4] = {
                        t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                        t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                        t1(sc_.moe_meta, DType::I32, e_loc),
                        t3(s_w2_pair[buf], DType::U8, kDim, kInterDim, 2u),
                    };
                    const uint32_t sd[3] = {e_beg + p * 2u, 3u, 113u};
                    pl.add_tpc_grid(k_.mxfp4_deq2_fp8, td, sd, {20u * 3u * 2u, 1, 1, 1, 1}, 0, 24, w_deq, 2u, s_deq,
                                    0xa, {}, 0, {}, f_buf);
                }
                pl.add_dyn_mme(dp_shared_sram_dyn_set_.get(), e_loc + c * kPairsChunk + p, s_deq, s_mme, f_buf);
            }
            pl.set_opt_id(-1);
            pl.prepare();
        }
        if (any_wht64_sram() && use_moe_fp8_143_) {
            dp_shared_sram_w2_wht64_[c] = std::make_unique<DirectPlan>(rt_);
            auto& pl = *dp_shared_sram_w2_wht64_[c];
            const uint32_t n_pairs = (e_cnt + 1u) / 2u;
            for (uint32_t p = 0; p < n_pairs; ++p) {
                const uint32_t buf = p & 1u;
                const int f_buf = (buf == 0u) ? 3 : 2;
                const int s_deq = int(p);
                const int s_mme = (p + 2u < n_pairs) ? int(24u + p) : 45;
                const int w_deq = (p < 2u) ? -1 : int(24u + (p - 2u));
                pl.set_opt_id(int(p));
                if (p >= 2u) pl.set_next_dyn_wait(int(p - 2u));
                for (uint32_t j = 0; j < 2u; ++j) {
                    const int32_t slot_j = int32_t(e_beg + p * 2u + j);
                    const uint32_t ks2 = dsv41_mxfp4_deq_wht_ksplits(3u, layer_wht_rot_, false, slot_j);
                    DirectTpcTensor td[5] = {
                        t3(w2_w, DType::U8, kDim, kInterDim / 2, e_all),
                        t3(w2_s, DType::U8, kDim, kInterDim / 32, e_all),
                        t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                        t1(sc_.moe_meta, DType::I32, 128u),
                        t2(s_w2_pair[buf] + uint64_t(j) * kW2Bytes, DType::U8, kDim, kInterDim),
                    };
                    const uint32_t sd[3] = {0u, uint32_t(slot_j), ks2};
                    pl.add_tpc_grid(k_.mxfp4_deq_f8_143, td, sd, {20u * 3u, 1, 1, 1, 1}, 0, 24,
                                    (j == 0u) ? w_deq : -1, (j == 0u) ? 2u : 0u, s_deq,
                                    0xa, {}, 0, {}, (j == 0u) ? f_buf : -1);
                }
                pl.add_dyn_mme(dp_shared_sram_dyn_set_.get(), e_loc + c * kPairsChunk + p, s_deq, s_mme, f_buf);
            }
            pl.set_opt_id(-1);
            pl.prepare();
        } else {
            dp_shared_sram_w2_wht64_[c].reset();
        }
    }
    dp_shared_sram_built_ = true;
}

void Dsv41Engine::emit_sram_moe_bucket_tails(int T_glob, uint32_t m_cap, uint64_t y_out_addr,
                                             std::unique_ptr<DirectPlan> swiglu[4],
                                             std::unique_ptr<DirectPlan>& reduce_pl,
                                             uint32_t k_chunk,
                                             int w2_hilo_override,
                                             bool reduce_accum,
                                             bool use_wht64) {
    const uint32_t e_loc = uint32_t(ep_local_experts());
    const uint32_t F_loc = uint32_t(moe_inter_dim());
    const uint32_t UG = uint32_t(T_glob);
    const int l_sram = hbm_fp8_layers_;
    const bool w2_hilo = use_wht64 ? false : ((w2_hilo_override >= 0) ? (w2_hilo_override != 0) : use_moe_w2_hilo_);
    const uint32_t m_cap_w2 = w2_hilo ? (2u * m_cap) : m_cap;
    const uint32_t sw_hilo_bit = w2_hilo ? 0x100u : 0u;
    const uint32_t sw_wht64_bit = use_wht64 ? dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) : 0u;
    const uint32_t rd_hilo_bit = w2_hilo ? 0x200u : 0u;

    if (l_sram >= 40) {
        for (uint32_t c = 0; c < 4u; ++c) swiglu[c].reset();
    } else {
        const uint32_t e_all = uint32_t(40 - l_sram) * e_loc;
        const uint32_t par_shift = (UG >= 192u) ? 2u : 1u;
        const uint32_t s_lim[2] = {f32_bits(kSwigluLimit), par_shift};
        const uint32_t par_shift_f8 = (UG >= 192u) ? 4u : ((UG >= 96u) ? 3u : 2u);
        for (uint32_t c = 0; c < 4u; ++c) {
            const uint32_t e_beg = c * k_chunk;
            const uint32_t e_cnt = (e_beg < e_loc) ? std::min<uint32_t>(k_chunk, e_loc - e_beg) : 0u;
            if (e_cnt == 0) {
                swiglu[c].reset();
                continue;
            }
            swiglu[c] = std::make_unique<DirectPlan>(rt_);
            auto& pl = *swiglu[c];
            if (use_moe_fp8_143_) {
                DirectTpcTensor t_sw[8] = {
                    t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, m_cap, e_cnt),
                    t2(w13_c_scale_addr_[l_sram], DType::BF16, 2u * F_loc, e_all),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc),
                    t2(sc_.moe_exp_sx, DType::F32, 256, e_loc),
                    use_tp4_moe_ ? t2(sc_.moe_meta + 384ull * 4ull, DType::I32, 384u, 2u)
                                 : t2(sc_.moe_meta, DType::I32, 128u, 2u),
                    t3(sc_.moe_act_exp, DType::U8, F_loc, m_cap_w2, e_loc),
                    t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc),
                };
                const uint32_t s_f8[4] = {f32_bits(kSwigluLimit), e_beg, e_cnt, par_shift_f8 | sw_hilo_bit | sw_wht64_bit};
                pl.add_tpc_grid(k_.moe_sram_swiglu_f8, t_sw, s_f8, {(1u << par_shift_f8) * e_cnt, 1, 1, 1, 1},
                                0, 24, -1, 0u, -1);
            } else {
                DirectTpcTensor t_sw[5] = {
                    t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, m_cap, e_cnt),
                    t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc),
                    t2(sc_.moe_exp_tw, DType::F32, 256, e_loc),
                    t1(sc_.moe_meta + uint64_t(128u + e_beg) * 4ull, DType::I32, e_cnt),
                    t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap, e_loc),
                };
                pl.add_tpc_grid(k_.moe_sram_swiglu, t_sw, s_lim, {9u * (1u << par_shift) * e_cnt, 1, 1, 1, 1},
                                0, 24, -1, 0u, -1);
            }
            pl.prepare();
        }
    }

    reduce_pl = std::make_unique<DirectPlan>(rt_);
    {
        const uint32_t g_sh = (UG == 6u) ? 2u : ((UG == 12u || (UG >= 48u && UG < 192u)) ? 1u : 0u);
        const DType y_out_dt = use_hcl_fp32_ ? DType::F32 : DType::BF16;
        const uint32_t rd_f32_bit = use_hcl_fp32_ ? 0x400u : 0u;
        if (use_moe_fp8_143_) {
            DirectTpcTensor t_rd[7] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap_w2, e_loc),
                t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc),
                t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                t2(y_out_addr, y_out_dt, kDim, UG),
                t1(sc_.moe_meta, DType::I32, 384u),
            };
            const uint32_t rd_acc_bit = reduce_accum ? 0x100u : 0u;
            const uint32_t s_rd[2] = {g_sh | rd_acc_bit | rd_hilo_bit | rd_f32_bit, uint32_t(-1)};
            reduce_pl->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1},
                                    0, 24, -1, 0, -1);
        } else {
            DirectTpcTensor t_rd[4] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap, e_loc),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                t2(y_out_addr, y_out_dt, kDim, UG),
            };
            const uint32_t s_rd[1] = {g_sh | rd_f32_bit};
            reduce_pl->add_tpc_grid(k_.moe_mme_reduce, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        }
        reduce_pl->prepare();
    }
}

void Dsv41Engine::emit_sram_moe_overflow_plans(int T_glob, uint32_t m_cap, uint64_t y_out_addr,
                                               std::unique_ptr<DirectPlan>& gather_ovf,
                                               std::unique_ptr<DirectPlan>& exp_ovf,
                                               std::unique_ptr<DirectPlan>& red_ovf,
                                               uint64_t x_addr, uint32_t x_row_stride,
                                               int w2_hilo_override, bool use_wht64) {
    const uint32_t e_loc = uint32_t(ep_local_experts());
    const uint32_t UG = uint32_t(T_glob);
    const bool w2_hilo = use_wht64 ? false : ((w2_hilo_override >= 0) ? (w2_hilo_override != 0) : use_moe_w2_hilo_);
    const uint32_t m_cap_w2 = w2_hilo ? (2u * m_cap) : m_cap;
    const MmeTemplate& tm13 = use_moe_fp8_143_
                                  ? ((m_cap <= 8u)   ? mme_moe13_f8_t8_
                                  : ((m_cap <= 16u)  ? mme_moe13_f8_t16_
                                  : ((m_cap <= 32u)  ? mme_moe13_f8_t32_
                                  : ((m_cap <= 64u)  ? mme_moe13_f8_t64_
                                  : ((m_cap <= 128u) ? mme_moe13_f8_t128_ : mme_moe13_f8_t256_)))))
                                  : ((m_cap <= 8u)   ? mme_moe13_fp8_t8_
                                  : ((m_cap <= 16u)  ? mme_moe13_fp8_t16_
                                  : ((m_cap <= 32u)  ? mme_moe13_fp8_t32_
                                  : ((m_cap <= 64u)  ? mme_moe13_fp8_t64_
                                  : ((m_cap <= 128u) ? mme_moe13_fp8_t128_ : mme_moe13_fp8_t256_)))));
    const MmeTemplate& tm2  = use_moe_fp8_143_
                                  ? ((m_cap_w2 <= 8u)   ? mme_moe2_f8_t8_
                                  : ((m_cap_w2 <= 16u)  ? mme_moe2_f8_t16_
                                  : ((m_cap_w2 <= 32u)  ? mme_moe2_f8_t32_
                                  : ((m_cap_w2 <= 64u)  ? mme_moe2_f8_t64_
                                  : ((m_cap_w2 <= 128u) ? mme_moe2_f8_t128_ : mme_moe2_f8_t256_)))))
                                  : ((m_cap <= 8u)   ? mme_moe2_fp8_t8_
                                  : ((m_cap <= 16u)  ? mme_moe2_fp8_t16_
                                  : ((m_cap <= 32u)  ? mme_moe2_fp8_t32_
                                  : ((m_cap <= 64u)  ? mme_moe2_fp8_t64_
                                  : ((m_cap <= 128u) ? mme_moe2_fp8_t128_ : mme_moe2_fp8_t256_)))));
    const uint64_t sb = align4k_u(rt_.sram_base());
    uint64_t s_cnt = 0, s_hits = 0;
    uint32_t cnt_stride = 128u;
    const uint32_t F_loc = uint32_t(moe_inter_dim());
    sram_route_addrs(rt_.sram_base(), /*high_sram=*/true, s_cnt, s_hits, cnt_stride, e_loc);
    const uint32_t max_per_tpc = std::max<uint32_t>(4u, (UG + 23u) / 24u);

    // 1. Patchable overflow gather reading intact high-SRAM s_cnt/s_hits (SRF tag 0 = m_cap | ((m_start>>4)<<24))
    gather_ovf = std::make_unique<DirectPlan>(rt_);
    {
        DirectTpcTensor t_xg = t2(x_addr ? x_addr : sc_.x_glob_fp8, DType::U8, kDim, UG);
        if (x_row_stride > 0) {
            t_xg.strides[0] = 1u;
            t_xg.strides[1] = x_row_stride;
        }
        const uint32_t s_gs[2] = {m_cap, uint32_t(kTopK)};
        const int st_gs[2] = {0, -1};
        if (use_moe_fp8_143_) {
            DirectTpcTensor t_gs[10] = {
                t_xg,
                t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
                t2(sc_.moe_x_scale, DType::F32, 64u, UG),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t3(s_hits, DType::I32, max_per_tpc, e_loc, 24u),
                t3(sc_.moe_x_exp, DType::U8, kDim, m_cap, e_loc),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_loc),
                t2(sc_.moe_exp_sx, DType::F32, 256, e_loc),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
            };
            gather_ovf->add_tpc_grid(k_.moe_gather_sram_f8, t_gs, s_gs, {e_loc, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa, {}, 0, st_gs);
        } else {
            DirectTpcTensor t_gs[8] = {
                t_xg,
                t1(sc_.top_w, DType::F32, uint32_t(kTopK) * UG),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t3(s_hits, DType::I32, max_per_tpc, e_loc, 24u),
                t3(sc_.moe_x_exp, DType::U8, kDim, m_cap, e_loc),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_loc),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
            };
            gather_ovf->add_tpc_grid(k_.moe_gather_sram, t_gs, s_gs, {e_loc, 1, 1, 1, 1}, 0, 24, -1, 0, -1, 0xa, {}, 0, st_gs);
        }
        gather_ovf->prepare();
    }

    // 2. Patchable 1-expert SRAM deq4->mme13->swiglu->deq4->mme2 plan (~21 us per overflowed expert!)
    if (hbm_fp8_layers_ < 40) {
        exp_ovf = std::make_unique<DirectPlan>(rt_);
        const int l_sram = hbm_fp8_layers_;
        const uint64_t def_w13w = mxfp4_w13_w_addr_[l_sram];
        const uint64_t def_w13s = mxfp4_w13_s_addr_[l_sram];
        const uint64_t def_w2w  = mxfp4_w2_w_addr_[l_sram];
        const uint64_t def_w2s  = mxfp4_w2_s_addr_[l_sram];

        if (use_moe_fp8_143_) {
            const uint32_t e_all = uint32_t(40 - l_sram) * e_loc;
            const uint32_t w13_ng = (2u * F_loc + 255u) / 256u;
            const uint32_t w13_ks = use_tp4_moe_ ? 8u : 4u;
            const uint32_t w2_ks = use_tp4_moe_ ? 3u : 6u;
            const int sd_tags[3] = {-1, 0, -1};
            DirectTpcTensor td13[5] = {
                t3(def_w13w, DType::U8, 2u * F_loc, kDim / 2, e_all),
                t3(def_w13s, DType::U8, 2u * F_loc, kDim / 32, e_all),
                t2(w13_c_code_addr_[l_sram], DType::U8, 2u * F_loc, e_all),
                t1(sc_.moe_meta, DType::I32, 64),
                t2(sb, DType::U8, 2u * F_loc, kDim),
            };
            const uint32_t sd13[3] = {0u, uint32_t(-1), w13_ks};
            exp_ovf->add_tpc_grid(k_.mxfp4_deq_f8_143, td13, sd13, {w13_ng * w13_ks, 1, 1, 1, 1},
                                  0, 24, -1, 0, 0, 0xa, {}, 0, sd_tags);

            exp_ovf->add_mme(tm13, sc_.moe_x_exp, sb, sc_.moe_y_w13, 0, 0, 24u, 1, {0, -1, -1, -1});

            DirectTpcTensor t_sw[8] = {
                t3(sc_.moe_y_w13, DType::BF16, 2u * F_loc, m_cap, 1u),
                t2(w13_c_scale_addr_[l_sram], DType::BF16, 2u * F_loc, e_all),
                t2(sc_.moe_exp_cnt, DType::I32, 64, e_loc),
                t2(sc_.moe_exp_tw, DType::F32, 256, e_loc),
                t2(sc_.moe_exp_sx, DType::F32, 256, e_loc),
                use_tp4_moe_ ? t2(sc_.moe_meta + 384ull * 4ull, DType::I32, 384u, 2u)
                             : t2(sc_.moe_meta, DType::I32, 128u, 2u),
                t3(sc_.moe_act_exp, DType::U8, F_loc, m_cap_w2, e_loc),
                t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc),
            };
            const uint32_t s_f8[4] = {f32_bits(kSwigluLimit), 0u, uint32_t(-1),
                                      4u | (w2_hilo ? 0x100u : 0u) |
                                          (use_wht64 ? dsv41_swiglu_wht_par_shift_bits(layer_wht_rot_) : 0u)};
            const int tsw_stags[4] = {-1, 1, 2, -1};
            exp_ovf->add_tpc_grid(k_.moe_sram_swiglu_f8, t_sw, s_f8, {16u, 1, 1, 1, 1},
                                  0, 16, 1, tm13.signal_count, 2, 0xa, {}, 0, tsw_stags);

            DirectTpcTensor td2[5] = {
                t3(def_w2w, DType::U8, kDim, F_loc / 2, e_all),
                t3(def_w2s, DType::U8, kDim, F_loc / 32, e_all),
                t2(w2_c_code_addr_[l_sram], DType::U8, kDim, e_all),
                t1(sc_.moe_meta, DType::I32, 64),
                t2(sb, DType::U8, kDim, F_loc),
            };
            const uint32_t sd2[3] = {
                0u, uint32_t(-1),
                dsv41_mxfp4_deq_wht_ksplits(w2_ks, use_wht64 ? layer_wht_rot_ : WhtRotBlockSize::None,
                                            /*write_cscale=*/false, /*slot_idx=*/-1)};
            exp_ovf->add_tpc_grid(k_.mxfp4_deq_f8_143, td2, sd2, {20u * w2_ks, 1, 1, 1, 1},
                                  0, 24, 2, 16u, 3, 0xa, {}, 0, sd_tags);

            exp_ovf->add_mme(tm2, sc_.moe_act_exp, sb, sc_.moe_y_w2, 0, 3, 24u, -1, {1, -1, 2, -1});
        } else {
            DirectTpcTensor td13[4] = {
                t3(def_w13w, DType::U8, 2 * kInterDim, kDim / 2, e_loc),
                t3(def_w13s, DType::U8, 2 * kInterDim, kDim / 32, e_loc),
                t1(sc_.moe_meta, DType::I32, 64),
                t2(sb, DType::U8, 2 * kInterDim, kDim),
            };
            const uint32_t sd13[4] = {0u, uint32_t(-1), 4u, 113u};
            const int td13_tags[4] = {0, 1, -1, -1};
            const int sd_tags[4]   = {-1, 0, -1, -1};
            exp_ovf->add_tpc_grid(k_.mxfp4_deq_fp8, td13, sd13, {18u * 4u, 1, 1, 1, 1}, 0, 24, -1, 0, 0, 0xa, td13_tags, 0, sd_tags);

            exp_ovf->add_mme(tm13, sc_.moe_x_exp, sb, sc_.moe_y_w13, 0, 0, 24u, 1, {4, -1, -1, -1});

            DirectTpcTensor t_sw[4] = {
                t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, m_cap, 1u),
                t2(sc_.moe_exp_cnt, DType::I32, 64, 1u),
                t2(sc_.moe_exp_tw, DType::F32, 256, 1u),
                t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap, 1u),
            };
            const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
            const int tsw_tags[4] = {-1, 5, 6, 7};
            exp_ovf->add_tpc_grid(k_.moe_mme_swiglu, t_sw, s_lim, {3u, 1, 1, 1, 1}, 0, 3, 1, tm13.signal_count, 2, 0xa, tsw_tags);

            DirectTpcTensor td2[4] = {
                t3(def_w2w, DType::U8, kDim, kInterDim / 2, e_loc),
                t3(def_w2s, DType::U8, kDim, kInterDim / 32, e_loc),
                t1(sc_.moe_meta, DType::I32, 64),
                t2(sb, DType::U8, kDim, kInterDim),
            };
            const uint32_t sd2[4] = {0u, uint32_t(-1), 6u, 113u};
            const int td2_tags[4] = {2, 3, -1, -1};
            exp_ovf->add_tpc_grid(k_.mxfp4_deq_fp8, td2, sd2, {20u * 6u, 1, 1, 1, 1}, 0, 24, 2, 3u, 3, 0xa, td2_tags, 0, sd_tags);

            exp_ovf->add_mme(tm2, sc_.moe_act_exp, sb, sc_.moe_y_w2, 0, 3, 24u, -1, {7, -1, 8, -1});
        }
        exp_ovf->prepare();
    }

    // 3. Accumulating slice reduce (accum=1 -> += onto y_out_addr)
    red_ovf = std::make_unique<DirectPlan>(rt_);
    {
        if (use_moe_fp8_143_) {
            const uint32_t g_sh = (UG >= 48u) ? 1u : 0u;
            const DType y_out_dt = use_hcl_fp32_ ? DType::F32 : DType::BF16;
            const uint32_t rd_f32_bit = use_hcl_fp32_ ? 0x400u : 0u;
            DirectTpcTensor t_rd[7] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap_w2, e_loc),
                t2(w2_c_scale_base_, DType::BF16, kDim, 40u * e_loc),
                t3(sc_.moe_exp_as, DType::F32, 64u, 256u, e_loc),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                t2(y_out_addr, y_out_dt, kDim, UG),
                t1(sc_.moe_meta, DType::I32, 384u),
            };
            const uint32_t s_rd[2] = {g_sh | 0x100u /*accum=1*/ | (w2_hilo ? 0x200u : 0u) | rd_f32_bit, 0u};
            const int srd_tags[2] = {-1, 0};
            red_ovf->add_tpc_grid(k_.moe_mme_reduce_f8, t_rd, s_rd, {UG << g_sh, 1, 1, 1, 1},
                                  0, 24, -1, 0, -1, 0xa, {}, 0, srd_tags);
        } else {
            const DType y_out_dt = use_hcl_fp32_ ? DType::F32 : DType::BF16;
            const uint32_t rd_f32_bit = use_hcl_fp32_ ? 2u : 0u;
            DirectTpcTensor t_rd[4] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap, e_loc),
                t2(sc_.idx_local, DType::I32, kTopK, UG),
                t3(sc_.moe_tok_em, DType::I32, 64, kTopK, UG),
                t2(y_out_addr, y_out_dt, kDim, UG),
            };
            const uint32_t s_rd[3] = {0u, e_loc, 1u | rd_f32_bit};
            red_ovf->add_tpc_grid(k_.moe_mme_reduce_slice, t_rd, s_rd, {UG, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        }
        red_ovf->prepare();
    }
}

void Dsv41Engine::emit_verify_layer_shared_up(DirectPlan& pl, int l, int T_loc) {
    const DenseF8Mmes& g_sh13 = use_tp4_dense_ ? f8_sh13_tp4_ : f8_sh13_;
    if (use_fp8_shared_expert_) {
        const bool hilo_sh = layer_sh_hilo(l, T_loc);
        pl.add_mme(pick_ver_f8_sh(g_sh13, T_loc, hilo_sh), sc_.x_ffn_f8, bf16_sh13_addr_[l], sc_.sh_y, 0, -1, 0, -1);
        return;
    }
    const MmeTemplate& t_s13 = use_tp4_dense_
        ? pick_verify_mme_checked(T_loc, mme_sh13_tp4_t6_, mme_sh13_tp4_t12_, mme_sh13_tp4_t24_, mme_sh13_tp4_t48_, mme_sh13_tp4_t96_, mme_p_sh13_tp4_128_)
        : pick_verify_mme_checked(T_loc, mme_sh13_t6_,     mme_sh13_t12_,     mme_sh13_t24_,     mme_sh13_t48_,     mme_sh13_t96_,     mme_p_sh13_128_);
    pl.add_mme(t_s13, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y, 0, -1, 0, -1);
}

void Dsv41Engine::emit_verify_layer_shared_up_gather(DirectPlan& pl, int l, int T_loc, bool direct_to_ymoe, bool skip_sh13, bool db_patch, bool sh_full_to_sout, uint64_t sh_dst_override) {
    if (sh_full_to_sout) {
        // Phase 7 W1.3: DP2xTP4 C2..C64 full shared expert (sh13 -> bf16_swiglu -> sh2 -> sh_dst)
        // signaling gather_sob (-2), completely hidden behind PDMA_RX + host DynMmeSet + moe_gather_sram!
        const uint32_t UT = uint32_t(T_loc);
        const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
        const uint32_t Sh_in = uint32_t(tp4_sh_inter());
        const uint64_t sh_dst = sh_dst_override ? sh_dst_override : sc_.s_out;
        const MmeTemplate& t_s13 = pick_verify_mme_checked(T_loc, mme_sh13_tp4_t6_, mme_sh13_tp4_t12_, mme_sh13_tp4_t24_, mme_sh13_tp4_t48_, mme_sh13_tp4_t96_, mme_p_sh13_tp4_128_);
        const MmeTemplate& t_s2  = pick_verify_mme_checked(T_loc, mme_sh2_tp4_t6_,  mme_sh2_tp4_t12_,  mme_sh2_tp4_t24_,  mme_sh2_tp4_t48_,  mme_sh2_tp4_t96_,  mme_p_sh2_tp4_128_);
        const std::array<int, 4> sh13_tags = db_patch ? std::array<int, 4>{-1, 0, -1, -1} : std::array<int, 4>{-1, -1, -1, -1};
        const std::array<int, 4> sh2_tags  = db_patch ? std::array<int, 4>{-1, 1, -1, -1} : std::array<int, 4>{-1, -1, -1, -1};
        SobTracker sob;
        const int s_sh13 = sob.next_sob++;
        pl.add_mme(t_s13, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y, 0, -1, 0u, s_sh13, sh13_tags);
        const int s_shsw = sob.next_sob++;
        DirectTpcTensor t_sw[2] = {
            t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
            t2(sc_.sh_act, DType::BF16, Sh_in, UT),
        };
        const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
        const uint32_t c_shsw = sob.add_tpc_into(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT,
                                                 s_sh13, t_s13.signal_count, s_shsw, 24, {}, {}, /*override_fence=*/2);
        pl.end_mme_stage();
        pl.add_mme(t_s2, sc_.sh_act, bf16_sh2_addr_[l], sh_dst, 0, s_shsw, c_shsw, /*sig_sob=*/-2, sh2_tags);
        return;
    }
    if (direct_to_ymoe) {
        const uint32_t UT = uint32_t(T_loc);
        const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
        const uint32_t Sh_in = uint32_t(tp4_sh_inter());
        const MmeTemplate& t_s13 = pick_verify_mme_checked(T_loc, mme_sh13_tp4_t6_, mme_sh13_tp4_t12_, mme_sh13_tp4_t24_, mme_sh13_tp4_t48_, mme_sh13_tp4_t96_, mme_p_sh13_tp4_128_);
        const MmeTemplate& t_s2  = pick_verify_mme_checked(T_loc, mme_sh2_tp4_t6_,  mme_sh2_tp4_t12_,  mme_sh2_tp4_t24_,  mme_sh2_tp4_t48_,  mme_sh2_tp4_t96_,  mme_p_sh2_tp4_128_);
        SobTracker sob;
        if (!skip_sh13) {
            sob.add_mme(pl, t_s13, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y, false, -2, 0, {-1, 1, -1, -1});
        }
        DirectTpcTensor t_sw[2] = {
            t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
            t2(sc_.sh_act, DType::BF16, Sh_in, UT),
        };
        const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
        sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
        pl.add_mme(t_s2, sc_.sh_act, bf16_sh2_addr_[l], sc_.y_moe_part, 0, sob.last_sob, sob.last_credits, /*sig_sob=*/-2,
                   {-1, 0, -1, -1});
        return;
    }
    const DenseF8Mmes& g_sh13 = use_tp4_dense_ ? f8_sh13_tp4_ : f8_sh13_;
    const std::array<int, 4> sh13_tags = db_patch ? std::array<int, 4>{-1, 0, -1, -1}
                                                  : std::array<int, 4>{-1, -1, -1, -1};
    if (use_fp8_shared_expert_) {
        const bool hilo_sh = layer_sh_hilo(l, T_loc);
        pl.add_mme(pick_ver_f8_sh(g_sh13, T_loc, hilo_sh), sc_.x_ffn_f8, bf16_sh13_addr_[l], sc_.sh_y, 0, -1, 0, /*sig_sob=*/-2, sh13_tags);
        return;
    }
    const MmeTemplate& t_s13 = use_tp4_dense_
        ? pick_verify_mme_checked(T_loc, mme_sh13_tp4_t6_, mme_sh13_tp4_t12_, mme_sh13_tp4_t24_, mme_sh13_tp4_t48_, mme_sh13_tp4_t96_, mme_p_sh13_tp4_128_)
        : pick_verify_mme_checked(T_loc, mme_sh13_t6_,     mme_sh13_t12_,     mme_sh13_t24_,     mme_sh13_t48_,     mme_sh13_t96_,     mme_p_sh13_128_);
    pl.add_mme(t_s13, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y, 0, -1, 0, /*sig_sob=*/-2, sh13_tags);
}

void Dsv41Engine::emit_verify_layer_shared_dn(DirectPlan& pl, int l, int T_loc, bool db_patch, uint64_t y_dst_override) {
    const std::string lp = "l" + std::to_string(l);
    const uint32_t UT = uint32_t(T_loc);
    const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
    const uint32_t Sh_in = uint32_t(tp4_sh_inter());
    const uint64_t y_dst = y_dst_override ? y_dst_override : sc_.y_moe_part;
    const DenseF8Mmes& g_sh2 = use_tp4_dense_ ? f8_sh2_tp4_ : f8_sh2_;
    SobTracker sob;
    auto emit_wob_add = [&](bool raw_f8_sout, bool h_sh) {
        const bool dst_f32 = (y_dst_override != 0) && dp2_moe_f32();
        const uint32_t wr_flags = (raw_f8_sout ? (2u | (h_sh ? 1u : 0u)) : 4u) | (dst_f32 ? 8u : 0u);
        const uint32_t sout_rows = (raw_f8_sout && h_sh) ? (2u * UT) : UT;
        DirectTpcTensor t_wr[4] = {
            t2(sc_.s_out, DType::BF16, kDim, sout_rows),
            t1(raw_f8_sout ? f8_sh2_scale_addr_[l] : shared_w_->addr(lp + ".ffn_norm"), DType::F32, kDim),
            t2(sc_.sh_act_scale, DType::F32, 64u, UT),
            t2(y_dst, dst_f32 ? DType::F32 : DType::BF16, kDim, UT),
        };
        const uint32_t s_wr[1] = {wr_flags};
        sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u * UT, /*is_final=*/true);
    };
    const std::array<int, 4> sh2_tags = db_patch ? std::array<int, 4>{-1, 1, -1, -1}
                                                 : std::array<int, 4>{-1, -1, -1, -1};
    if (use_fp8_shared_expert_) {
        const bool hilo_sh = layer_sh_hilo(l, T_loc);
        const uint32_t hm = hilo_sh ? 2u : 1u;
        const uint32_t sw_flags = (hilo_sh ? 1u : 0u) | (use_fp8_sh2_ ? 0u : 2u);
        DirectTpcTensor t_sw[5] = {
            t2(sc_.sh_y, DType::BF16, Sh_w13, hm * UT),
            t1(f8_sh13_scale_addr_[l], DType::F32, Sh_w13),
            t2(sc_.sh_x_scale, DType::F32, 64u, UT),
            use_fp8_sh2_ ? t2(sc_.sh_act_f8, DType::U8, Sh_in, hm * UT)
                         : t2(sc_.sh_act, DType::BF16, Sh_in, UT),
            t2(sc_.sh_act_scale, DType::F32, 64u, UT),
        };
        const uint32_t s_sw[2] = {f32_bits(kSwigluLimit), sw_flags};
        const int tt_sw[5] = {-1, 0, -1, -1, -1};
        sob.add_tpc(pl, k_.sh_swiglu_f8, t_sw, s_sw, UT, false, -2, 0, 24,
                    db_patch ? std::span<const int>(tt_sw) : std::span<const int>{});
        const MmeTemplate& t_s2 = use_fp8_sh2_
            ? pick_ver_f8_sh(g_sh2, T_loc, hilo_sh)
            : (use_tp4_dense_
                ? ((T_loc == 8 && mme_sh2_tp4_t8_.signal_count > 0)
                       ? mme_sh2_tp4_t8_
                       : pick_verify_mme_checked(T_loc, mme_sh2_tp4_t6_, mme_sh2_tp4_t12_, mme_sh2_tp4_t24_, mme_sh2_tp4_t48_, mme_sh2_tp4_t96_, mme_p_sh2_tp4_128_))
                : ((T_loc == 8 && mme_sh2_t8_.signal_count > 0)
                       ? mme_sh2_t8_
                       : pick_verify_mme_checked(T_loc, mme_sh2_t6_,     mme_sh2_t12_,     mme_sh2_t24_,     mme_sh2_t48_,     mme_sh2_t96_,     mme_p_sh2_128_)));
        sob.add_mme(pl, t_s2, use_fp8_sh2_ ? sc_.sh_act_f8 : sc_.sh_act, bf16_sh2_addr_[l], sc_.s_out, /*is_final=*/!use_tp4_dense_, -2, 0, sh2_tags);
        if (use_tp4_dense_) emit_wob_add(use_fp8_sh2_, hilo_sh);
        return;
    }
    const MmeTemplate& t_s2 = use_tp4_dense_
        ? ((T_loc == 8 && mme_sh2_tp4_t8_.signal_count > 0)
               ? mme_sh2_tp4_t8_
               : pick_verify_mme_checked(T_loc, mme_sh2_tp4_t6_, mme_sh2_tp4_t12_, mme_sh2_tp4_t24_, mme_sh2_tp4_t48_, mme_sh2_tp4_t96_, mme_p_sh2_tp4_128_))
        : ((T_loc == 8 && mme_sh2_t8_.signal_count > 0)
               ? mme_sh2_t8_
               : pick_verify_mme_checked(T_loc, mme_sh2_t6_,     mme_sh2_t12_,     mme_sh2_t24_,     mme_sh2_t48_,     mme_sh2_t96_,     mme_p_sh2_128_));
    DirectTpcTensor t_sw[2] = {
        t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
        t2(sc_.sh_act, DType::BF16, Sh_in, UT),
    };
    const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
    sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
    sob.add_mme(pl, t_s2, sc_.sh_act, bf16_sh2_addr_[l], sc_.s_out, /*is_final=*/!use_tp4_dense_, -2, 0, sh2_tags);
    if (use_tp4_dense_) emit_wob_add(false, false);
}

void Dsv41Engine::emit_verify_layer_shared(DirectPlan& pl, int l, int T_loc, bool skip_sh13) {
    const std::string lp = "l" + std::to_string(l);
    const uint32_t UT = uint32_t(T_loc);
    const uint32_t tb4 = uint32_t((T_loc + 3) / 4);
    const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
    const uint32_t Sh_in = uint32_t(tp4_sh_inter());
    const DenseF8Mmes& g_sh13 = use_tp4_dense_ ? f8_sh13_tp4_ : f8_sh13_;
    const DenseF8Mmes& g_sh2  = use_tp4_dense_ ? f8_sh2_tp4_  : f8_sh2_;
    SobTracker sob;
    auto emit_wob_add = [&](bool raw_f8_sout, bool h_sh) {
        const uint32_t wr_flags = raw_f8_sout ? (2u | (h_sh ? 1u : 0u)) : 4u;
        const uint32_t sout_rows = (raw_f8_sout && h_sh) ? (2u * UT) : UT;
        DirectTpcTensor t_wr[4] = {
            t2(sc_.s_out, DType::BF16, kDim, sout_rows),
            t1(raw_f8_sout ? f8_sh2_scale_addr_[l] : shared_w_->addr(lp + ".ffn_norm"), DType::F32, kDim),
            t2(sc_.sh_act_scale, DType::F32, 64u, UT),
            t2(sc_.y_moe_part, DType::BF16, kDim, UT),
        };
        const uint32_t s_wr[1] = {wr_flags};
        sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u * UT, /*is_final=*/true);
    };

    if (use_fp8_shared_expert_) {
        const bool hilo_sh = layer_sh_hilo(l, T_loc);
        const uint32_t hm = hilo_sh ? 2u : 1u;
        const uint32_t sw_flags = (hilo_sh ? 1u : 0u) | (use_fp8_sh2_ ? 0u : 2u);
        if (use_tp4_dense_ && !skip_sh13) {
            DirectTpcTensor t_q[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_ffn_f8, DType::U8, kDim, hm * UT),
                t2(sc_.sh_x_scale, DType::F32, 64u, UT),
            };
            sob.add_tpc(pl, hilo_sh ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_q, {}, UT);
        }
        if (!skip_sh13) {
            sob.add_mme(pl, pick_ver_f8_sh(g_sh13, T_loc, hilo_sh), sc_.x_ffn_f8, bf16_sh13_addr_[l], sc_.sh_y);
        }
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
        const MmeTemplate& t_s2 = use_fp8_sh2_
            ? pick_ver_f8_sh(g_sh2, T_loc, hilo_sh)
            : (use_tp4_dense_
                ? ((T_loc == 8 && mme_sh2_tp4_t8_.signal_count > 0)
                       ? mme_sh2_tp4_t8_
                       : pick_verify_mme_checked(T_loc, mme_sh2_tp4_t6_, mme_sh2_tp4_t12_, mme_sh2_tp4_t24_, mme_sh2_tp4_t48_, mme_sh2_tp4_t96_, mme_p_sh2_tp4_128_))
                : ((T_loc == 8 && mme_sh2_t8_.signal_count > 0)
                       ? mme_sh2_t8_
                       : pick_verify_mme_checked(T_loc, mme_sh2_t6_,     mme_sh2_t12_,     mme_sh2_t24_,     mme_sh2_t48_,     mme_sh2_t96_,     mme_p_sh2_128_)));
        sob.add_mme(pl, t_s2, use_fp8_sh2_ ? sc_.sh_act_f8 : sc_.sh_act, bf16_sh2_addr_[l], sc_.s_out, /*is_final=*/!use_tp4_dense_);
        if (use_tp4_dense_) emit_wob_add(use_fp8_sh2_, hilo_sh);
        return;
    }

    if (use_hbm_bf16_dense_) {
        const MmeTemplate& t_s13 = use_tp4_dense_
            ? ((T_loc == 8 && mme_sh13_tp4_t8_.signal_count > 0)
                   ? mme_sh13_tp4_t8_
                   : pick_verify_mme_checked(T_loc, mme_sh13_tp4_t6_, mme_sh13_tp4_t12_, mme_sh13_tp4_t24_, mme_sh13_tp4_t48_, mme_sh13_tp4_t96_, mme_p_sh13_tp4_128_))
            : ((T_loc == 8 && mme_sh13_t8_.signal_count > 0)
                   ? mme_sh13_t8_
                   : pick_verify_mme_checked(T_loc, mme_sh13_t6_,     mme_sh13_t12_,     mme_sh13_t24_,     mme_sh13_t48_,     mme_sh13_t96_,     mme_p_sh13_128_));
        const MmeTemplate& t_s2  = use_tp4_dense_
            ? ((T_loc == 8 && mme_sh2_tp4_t8_.signal_count > 0)
                   ? mme_sh2_tp4_t8_
                   : pick_verify_mme_checked(T_loc, mme_sh2_tp4_t6_, mme_sh2_tp4_t12_, mme_sh2_tp4_t24_, mme_sh2_tp4_t48_, mme_sh2_tp4_t96_, mme_p_sh2_tp4_128_))
            : ((T_loc == 8 && mme_sh2_t8_.signal_count > 0)
                   ? mme_sh2_t8_
                   : pick_verify_mme_checked(T_loc, mme_sh2_t6_,     mme_sh2_t12_,     mme_sh2_t24_,     mme_sh2_t48_,     mme_sh2_t96_,     mme_p_sh2_128_));
        if (!skip_sh13) {
            sob.add_mme(pl, t_s13, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y);
        }
        DirectTpcTensor t_sw[2] = {
            t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
            t2(sc_.sh_act, DType::BF16, Sh_in, UT),
        };
        const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
        sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
        sob.add_mme(pl, t_s2, sc_.sh_act, bf16_sh2_addr_[l], sc_.s_out, /*is_final=*/!use_tp4_dense_);
        if (use_tp4_dense_) emit_wob_add(false, false);
        return;
    }

    DirectTpcTensor t_sw13[4] = {
        t2(sc_.x_norm, DType::BF16, kDim, UT),
        t2(shared_w_->addr(lp + ".shared.w13.w"), DType::U8, Sh_w13, kDim),
        t2(shared_w_->addr(lp + ".shared.w13.s"), DType::U8, Sh_w13, kDim / 32),
        t2(sc_.sh_act, DType::BF16, Sh_in, UT),
    };
    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    sob.add_tpc(pl, k_.mxfp8_swiglu_b, t_sw13, s_lim, (Sh_in / 128u) * tb4);

    DirectTpcTensor t_sw2[4] = {
        t3(sc_.sh_act, DType::BF16, Sh_in, 1, UT),
        t3(shared_w_->addr(lp + ".shared.w2.w"), DType::U8, kDim, Sh_in, 1),
        t3(shared_w_->addr(lp + ".shared.w2.s"), DType::U8, kDim, Sh_in / 32, 1),
        t3(sc_.s_out, DType::BF16, kDim, 1, UT),
    };
    sob.add_tpc(pl, k_.mxfp8_gemm_b, t_sw2, {}, 20u * tb4, /*is_final=*/!use_tp4_dense_);
    if (use_tp4_dense_) emit_wob_add(false, false);
}

// =================================================================================================
// MTP 0..2 Draft Plan Emitters (B_local in {1, 2, 4, 8, 16, 32, 64} -> T_loc = 5*B_local)
// =================================================================================================

namespace {

struct TiledDraftMme {
    const MmeTemplate* tmpl;
    uint32_t rows;
};

int build_tiled_draft_mme_list(int T_loc,
                               const MmeTemplate& t5, const MmeTemplate& t12,
                               const MmeTemplate& t24, const MmeTemplate& t40,
                               const MmeTemplate& t80, const MmeTemplate* t256,
                               TiledDraftMme out[3]) {
    if (T_loc == 320) {
        if (!t256 || t256->signal_count == 0 || t40.signal_count == 0 || t24.signal_count == 0) {
            throw std::runtime_error("dsv41: missing MME template for T_loc=320 draft tiling (256+40+24)");
        }
        out[0] = {t256, 256u};
        out[1] = {&t40, 40u};
        out[2] = {&t24, 24u};
        return 3;
    }
    if (T_loc == 160) {
        if (t80.signal_count == 0) {
            throw std::runtime_error("dsv41: missing MME template for T_loc=160 draft tiling (2x80)");
        }
        out[0] = {&t80, 80u};
        out[1] = {&t80, 80u};
        return 2;
    }
    const MmeTemplate& single = pick_draft_tloc_mme_checked(T_loc, t5, t12, t24, t40, t80);
    out[0] = {&single, uint32_t(T_loc)};
    return 1;
}

uint32_t emit_tiled_draft_mme_into(SobTracker& sob, DirectPlan& pl,
                                   const TiledDraftMme* slices, int n_slices,
                                   uint64_t a_base, uint64_t b_base, uint64_t c_base,
                                   uint64_t a_row_bytes, uint64_t c_row_bytes,
                                   int wait_sob, uint32_t wait_cred, int sig_sob) {
    uint32_t creds = 0u;
    uint32_t row_off = 0u;
    for (int i = 0; i < n_slices; ++i) {
        creds += sob.add_mme_into(pl, *slices[i].tmpl,
                                  a_base + uint64_t(row_off) * a_row_bytes,
                                  b_base,
                                  c_base + uint64_t(row_off) * c_row_bytes,
                                  (i == 0) ? wait_sob : -1,
                                  (i == 0) ? wait_cred : 0u,
                                  sig_sob);
        row_off += slices[i].rows;
    }
    return creds;
}

}  // namespace

void Dsv41Engine::emit_mtp_layer_pre(DirectPlan& pl, int m, int B_local, bool include_c1_moe) {
    const std::string mp = "mtp" + std::to_string(m);
    const int T = kBlockSize * B_local;  // 5, 10, 20, 40, 80, 160, 320
    const bool big_drf = (B_local == 32 || B_local == 64);
    const int M_mme = big_drf ? T : pick_draft_m_mme_checked(B_local);
    const uint32_t UB = uint32_t(B_local);
    const uint32_t UT = uint32_t(T);
    const uint32_t UM = uint32_t(M_mme);
    const uint32_t tb4 = uint32_t((T + 3) / 4);
    const uint32_t qm_win = cfg_.kv_quant_sim ? 1u : 0u;
    const uint32_t H_loc = uint32_t(tp4_heads());
    const uint32_t G_loc = uint32_t(tp4_woa_grps());
    const uint32_t Wqb_N = H_loc * kHeadDim;
    const uint32_t Wob_K = G_loc * kOLora;
    const uint64_t draft_kv_addr = (T > 128) ? sc_.kv_cur : sc_.draft_kv;

    auto pick_drf_mme = [&](const MmeTemplate& t5, const MmeTemplate& t12,
                            const MmeTemplate& t24, const MmeTemplate& t40,
                            const MmeTemplate& t80) -> const MmeTemplate& {
        return pick_draft_mme_checked(B_local, t5, t12, t24, t40, t80);
    };

    const bool use_mme_attn = (rt_.sram_usable() >= (45ull << 20));
    const bool use_bf16_hcmix = use_hbm_bf16_dense_ && (B_local == 1) && (k_.hc_mix_proj_bf16 != 0) &&
                                (bf16_mtp_hc_attn_fn_[m] != 0);
    const bool use_mme_hcmix = !use_bf16_hcmix && use_hbm_bf16_dense_ &&
        ((B_local == 1 && mme_hcmix_t5_.signal_count > 0) || (T > 24));

    SobTracker sob;

    // 1. HC Attn mixes (24-TPC BF16 hc_mix_proj_bf16 for C1 T=5, MME for large T) + Sinkhorn + hc_pre + attn_norm
    const uint32_t tb6 = (UT + 5u) / 6u;
    {
        if (use_bf16_hcmix) {
            DirectTpcTensor t_mp[3] = {
                t2(sc_.h, DType::BF16, 4 * kDim, UT),
                t2(bf16_mtp_hc_attn_fn_[m], DType::BF16, 4 * kDim, 24),
                t2(sc_.hc_mixes, DType::F32, 32, UT),
            };
            const uint32_t s_mp[1] = {f32_bits(kNormEps)};
            sob.add_tpc(pl, k_.hc_mix_proj_bf16, t_mp, s_mp, 24u * tb6);
        } else if (use_mme_hcmix) {
            TiledDraftMme hc_s[3];
            const int n_hc = build_tiled_draft_mme_list(T, mme_hcmix_t5_, mme_hcmix_t12_, mme_hcmix_t24_,
                                                        mme_hcmix_t40_, mme_hcmix_t80_, &mme_p_hcmix_256_, hc_s);
            const int s_hc = sob.next_sob++;
            const uint32_t c_hc = emit_tiled_draft_mme_into(sob, pl, hc_s, n_hc,
                                                            sc_.h, bf16_mtp_hc_attn_fn_[m], sc_.hc_mixes,
                                                            uint64_t(4 * kDim) * 2ull, 24ull * 4ull,
                                                            sob.last_sob, sob.last_credits, s_hc);
            sob.last_sob = s_hc;
            sob.last_credits = c_hc;
        } else {
            DirectTpcTensor t_mp[3] = {
                t2(sc_.h, DType::BF16, 4 * kDim, UT),
                t2(shared_w_->addr(mp + ".hc_attn.fn"), DType::F32, 4 * kDim, 24),
                t2(sc_.hc_mixes, DType::F32, 24, UT),
            };
            const uint32_t s_mp[1] = {f32_bits(kNormEps)};
            sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * tb6);
        }

        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t2(sc_.hc_mixes, DType::F32, use_bf16_hcmix ? 32u : 24u, UT),
            t1(shared_w_->addr(mp + ".hc_attn.scale"), DType::F32, 3),
            t1(shared_w_->addr(mp + ".hc_attn.base"), DType::F32, 24),
            t1(shared_w_->addr(mp + ".attn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps),
                                  20u | ((use_mme_hcmix || use_bf16_hcmix) ? 0x100u : 0u)};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT);
    }

    // 2. Q & Draft-Block KV projections (Direct BF16 MME wq_a + wkv + wq_b + per-op SOB overlap!)
    const int sob_xnorm = sob.last_sob;
    const uint32_t cred_xnorm = sob.last_credits;
    {
        const uint32_t s_qn[1] = {f32_bits(kNormEps)};
        const uint32_t s_qrp[3] = {0u, 1u, 0u};

        if (use_hbm_bf16_dense_) {
            TiledDraftMme qa_s[3], kv_s[3], qb_s[3];
            const int n_qa = build_tiled_draft_mme_list(T, mme_wqa_t5_, mme_wqa_t12_, mme_wqa_t24_,
                                                        mme_wqa_t40_, mme_wqa_t80_, &mme_p_wqa_256_, qa_s);
            const int n_kv = build_tiled_draft_mme_list(T, mme_wkv_t5_, mme_wkv_t12_, mme_wkv_t24_,
                                                        mme_wkv_t40_, mme_wkv_t80_, &mme_p_wkv_256_, kv_s);
            const int n_qb = use_tp4_dense_
                ? build_tiled_draft_mme_list(T, mme_wqb_tp4_t5_, mme_wqb_tp4_t12_, mme_wqb_tp4_t24_,
                                             mme_wqb_tp4_t40_, mme_wqb_tp4_t80_, &mme_p_wqb_tp4_256_, qb_s)
                : build_tiled_draft_mme_list(T, mme_wqb_t5_, mme_wqb_t12_, mme_wqb_t24_,
                                             mme_wqb_t40_, mme_wqb_t80_, &mme_p_wqb_256_, qb_s);

            const int sob_w1 = sob.next_sob++;
            uint32_t cred_w1 = 0u;
            cred_w1 += emit_tiled_draft_mme_into(sob, pl, qa_s, n_qa, sc_.x_norm, bf16_mtp_wqa_addr_[m], sc_.qr,
                                                 uint64_t(kDim) * 2ull, uint64_t(kQLora) * 2ull,
                                                 sob_xnorm, cred_xnorm, sob_w1);
            cred_w1 += emit_tiled_draft_mme_into(sob, pl, kv_s, n_kv, sc_.x_norm, bf16_mtp_wkv_addr_[m], sc_.kv_cur,
                                                 uint64_t(kDim) * 2ull, uint64_t(kHeadDim) * 2ull,
                                                 -1, 0u, sob_w1);

            const bool par_drf_qkv = (B_local == 1) && (UT <= 6u);
            const uint32_t tp_drf = par_drf_qkv ? UT : 24u;
            const uint32_t ts_drf_kv = par_drf_qkv ? 6u : 0u;
            const int sob_qn = sob.next_sob++;
            DirectTpcTensor t_qn[3] = {
                t2(sc_.qr, DType::BF16, kQLora, UT),
                t1(shared_w_->addr(mp + ".attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, UT),
            };
            const uint32_t cred_qn = sob.add_tpc_into(pl, k_.rmsnorm, t_qn, s_qn, UT, sob_w1, cred_w1, sob_qn,
                                                      tp_drf, {}, {}, -1, /*tpc_start=*/0u);

            const int sob_wqb = sob.next_sob++;
            const uint32_t cred_wqb = emit_tiled_draft_mme_into(sob, pl, qb_s, n_qb, sc_.qr, bf16_mtp_wqb_addr_[m], sc_.q,
                                                                uint64_t(kQLora) * 2ull, uint64_t(Wqb_N) * 2ull,
                                                                sob_qn, cred_qn, sob_wqb);

            const int sob_w4 = sob.next_sob++;
            uint32_t cred_w4 = 0u;
            DirectTpcTensor t_kvn[3] = {
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                t1(shared_w_->addr(mp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            };
            cred_w4 += sob.add_tpc_into(pl, k_.rmsnorm, t_kvn, s_qn, UT, -1, 0u, sob_w4,
                                        tp_drf, {}, {}, -1, ts_drf_kv);

            DirectTpcTensor t_kvrp[4] = {
                t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
                rope_tensor(rope_.cos_win->address(), rope_, 0x3f800000u),
                rope_tensor(rope_.sin_win->address(), rope_),
                t1(sc_.pos_buf, DType::I32, UT),
            };
            cred_w4 += sob.add_tpc_into(pl, k_.rope_64, t_kvrp, s_qrp, UT, -1, 0u, sob_w4,
                                        tp_drf, {}, {}, -1, ts_drf_kv);

            // Quant-dequant draft KV directly into draft_kv_addr (sc_.kv_cur in-place for T>128 -> +0 B HBM,
            // sc_.draft_kv for T<=128; slot_mode=2 NEVER modifies mtp_win_kv!).
            DirectTpcTensor t_dq[3] = {
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                t2(draft_kv_addr, DType::BF16, kHeadDim, UT),
                t1(sc_.pos_buf, DType::I32, 1),
            };
            const uint32_t s_dq[4] = {qm_win, 0u, 2u, kSlotFoldLegacy};
            cred_w4 += sob.add_tpc_into(pl, k_.kv_commit, t_dq, s_dq, UT, -1, 0u, sob_w4,
                                        tp_drf, {}, {}, -1, ts_drf_kv);

            DirectTpcTensor t_qrp[4] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
                rope_tensor(rope_.cos_win->address(), rope_, 0x3f800000u),
                rope_tensor(rope_.sin_win->address(), rope_),
                t1(sc_.pos_buf, DType::I32, UT),
            };
            cred_w4 += sob.add_tpc_into(pl, k_.rope_64, t_qrp, s_qrp, H_loc * UT, sob_wqb, cred_wqb, sob_w4);
            sob.last_sob = sob_w4;
            sob.last_credits = cred_w4;
        } else {
        const int sob_w1 = sob.next_sob++;
        uint32_t cred_w1 = 0;
        if (use_hbm_bf16_dense_) {
            const MmeTemplate& tmpl_qa = pick_drf_mme(mme_wqa_t5_, mme_wqa_t12_, mme_wqa_t24_, mme_wqa_t40_, mme_wqa_t80_);
            const MmeTemplate& tmpl_kv = pick_drf_mme(mme_wkv_t5_, mme_wkv_t12_, mme_wkv_t24_, mme_wkv_t40_, mme_wkv_t80_);
            cred_w1 += sob.add_mme_into(pl, tmpl_qa, sc_.x_norm, bf16_mtp_wqa_addr_[m], sc_.qr, sob_xnorm, cred_xnorm, sob_w1);
            cred_w1 += sob.add_mme_into(pl, tmpl_kv, sc_.x_norm, bf16_mtp_wkv_addr_[m], sc_.kv_cur, -1, 0, sob_w1);
        } else {
            DirectTpcTensor t_qa[4] = {
                t3(sc_.x_norm, DType::BF16, kDim, 1, UT),
                t3(shared_w_->addr(mp + ".attn.wq_a.w"), DType::U8, kQLora, kDim, 1),
                t3(shared_w_->addr(mp + ".attn.wq_a.s"), DType::U8, kQLora, kDim / 32, 1),
                t3(sc_.qr, DType::BF16, kQLora, 1, UT),
            };
            cred_w1 += sob.add_tpc_into(pl, k_.mxfp8_gemm_b, t_qa, {}, 5u * tb4, sob_xnorm, cred_xnorm, sob_w1);

            DirectTpcTensor t_kv[4] = {
                t3(sc_.x_norm, DType::BF16, kDim, 1, UT),
                t3(shared_w_->addr(mp + ".attn.wkv.w"), DType::U8, kHeadDim, kDim, 1),
                t3(shared_w_->addr(mp + ".attn.wkv.s"), DType::U8, kHeadDim, kDim / 32, 1),
                t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
            };
            cred_w1 += sob.add_tpc_into(pl, k_.mxfp8_gemm_b, t_kv, {}, 2u * tb4, -1, 0, sob_w1);
        }

        const int sob_w2 = sob.next_sob++;
        uint32_t cred_w2 = 0;
        DirectTpcTensor t_qn[3] = {
            t2(sc_.qr, DType::BF16, kQLora, UT),
            t1(shared_w_->addr(mp + ".attn.q_norm"), DType::BF16, kQLora),
            t2(sc_.qr, DType::BF16, kQLora, UT),
        };
        cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_qn, s_qn, UT, sob_w1, cred_w1, sob_w2);

        DirectTpcTensor t_kvn[3] = {
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            t1(shared_w_->addr(mp + ".attn.kv_norm"), DType::BF16, kHeadDim),
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
        };
        cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_kvn, s_qn, UT, -1, 0, sob_w2);

        const int sob_w3 = sob.next_sob++;
        uint32_t cred_w3 = 0;
        if (use_hbm_bf16_dense_) {
            const MmeTemplate& tmpl_qb = use_tp4_dense_
                ? pick_drf_mme(mme_wqb_tp4_t5_, mme_wqb_tp4_t12_, mme_wqb_tp4_t24_, mme_wqb_tp4_t40_, mme_wqb_tp4_t80_)
                : pick_drf_mme(mme_wqb_t5_, mme_wqb_t12_, mme_wqb_t24_, mme_wqb_t40_, mme_wqb_t80_);
            cred_w3 += sob.add_mme_into(pl, tmpl_qb, sc_.qr, bf16_mtp_wqb_addr_[m], sc_.q, sob_w2, cred_w2, sob_w3);
        } else {
            DirectTpcTensor t_qb[4] = {
                t3(sc_.qr, DType::BF16, kQLora, 1, UT),
                t3(shared_w_->addr(mp + ".attn.wq_b.w"), DType::U8, Wqb_N, kQLora, 1),
                t3(shared_w_->addr(mp + ".attn.wq_b.s"), DType::U8, Wqb_N, kQLora / 32, 1),
                t3(sc_.q, DType::BF16, Wqb_N, 1, UT),
            };
            cred_w3 += sob.add_tpc_into(pl, k_.mxfp8_gemm_b, t_qb, {}, (Wqb_N / 256u) * tb4, sob_w2, cred_w2, sob_w3);
        }

        DirectTpcTensor t_kvrp[4] = {
            t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
            rope_tensor(rope_.cos_win->address(), rope_, 0x3f800000u),
            rope_tensor(rope_.sin_win->address(), rope_),
            t1(sc_.pos_buf, DType::I32, UT),
        };
        cred_w3 += sob.add_tpc_into(pl, k_.rope_64, t_kvrp, s_qrp, UT,
                                    use_hbm_bf16_dense_ ? sob_w2 : -1,
                                    use_hbm_bf16_dense_ ? cred_w2 : 0u, sob_w3);

        const int sob_w4 = sob.next_sob++;
        uint32_t cred_w4 = 0;
        DirectTpcTensor t_qrp[4] = {
            t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
            rope_tensor(rope_.cos_win->address(), rope_, 0x3f800000u),
            rope_tensor(rope_.sin_win->address(), rope_),
            t1(sc_.pos_buf, DType::I32, UT),
        };
        cred_w4 += sob.add_tpc_into(pl, k_.rope_64, t_qrp, s_qrp, H_loc * UT, sob_w3, cred_w3, sob_w4);

        // Quant-dequant draft KV directly into sc_.draft_kv (slot_mode=2 -> direct row copy, NEVER modifies mtp_win_kv!)
        DirectTpcTensor t_dq[3] = {
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            t2(sc_.draft_kv, DType::BF16, kHeadDim, UT),
            t1(sc_.pos_buf, DType::I32, 1),
        };
        const uint32_t s_dq[4] = {qm_win, 0u, 2u, kSlotFoldLegacy};
        cred_w4 += sob.add_tpc_into(pl, k_.kv_commit, t_dq, s_dq, UT, -1, 0, sob_w4);
        sob.last_sob = sob_w4;
        sob.last_credits = cred_w4;
        }
    }

    // 3. Bidirectional DSparkAttention (Direct SRAM MME!) + Direct BF16 MME wo_a/wo_b + HC post
    {
        if (use_mme_attn && use_hbm_bf16_dense_) {
            constexpr uint32_t N_kv = 256u;
            const uint32_t Q_rows = uint32_t(kBlockSize) * H_loc;  // 80 (TP4) or 320 (DP4)
            const MmeTemplate& tmpl_qk = use_tp4_dense_ ? mme_att_qk_80_256_ : mme_att_qk_320_256_;
            const MmeTemplate& tmpl_pv = use_tp4_dense_ ? mme_att_pv_80_256_ : mme_att_pv_320_256_;
            auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
            uint64_t sp = align256(rt_.sram_base());
            const uint64_t q_stride  = uint64_t(Q_rows) * kHeadDim * 2ull;
            const uint64_t kv_stride = uint64_t(N_kv) * kHeadDim * 2ull;
            const uint64_t sc_stride = uint64_t(Q_rows) * N_kv * 4ull;
            const uint64_t p_stride  = uint64_t(Q_rows) * N_kv * 2ull;
            if (UB >= 2u) {
                const uint32_t W_b = UB / 2u;
                const uint32_t W_t = W_b * kBlockSize;
                const uint64_t kv_b_sz = align256(uint64_t(W_b) * N_kv * kHeadDim * 2ull);
                const uint64_t s_b_sz  = align256(uint64_t(W_b) * Q_rows * N_kv * 4ull);
                const uint64_t p_b_sz  = align256(uint64_t(W_b) * Q_rows * N_kv * 2ull);
                const uint64_t o_b_sz  = align256(uint64_t(W_b) * Q_rows * kHeadDim * 2ull);
                uint64_t s_kv[2], s_S[2], s_P[2], s_O[2];
                for (int b = 0; b < 2; ++b) {
                    s_kv[b] = sp; sp += kv_b_sz;
                    s_S[b]  = sp; sp += s_b_sz;
                    s_P[b]  = sp; sp += p_b_sz;
                    s_O[b]  = sp; sp += o_b_sz;
                }
                const int in_sob = sob.last_sob;
                const uint32_t in_cred = sob.last_credits;
                const uint64_t win_slot_bytes = uint64_t(kWinCap) * kHeadDim * 2ull;
                int s_pk[2], s_qk[2], s_sm[2], s_pv[2];
                uint32_t c_pk[2], c_qk[2], c_sm[2], c_pv[2];
                const int s_att_done = sob.next_sob++;
                uint32_t c_att_done = 0u;

                const bool fold_draft = (B_local == 16 || B_local == 32);
                const int t_pk_tags[5] = {fold_draft ? 0 : -1, -1, -1, -1, -1};
                auto emit_pack = [&](int w, int wsob, uint32_t wcred) {
                    const uint32_t b0 = uint32_t(w) * W_b;
                    const uint32_t t0 = uint32_t(w) * W_t;
                    s_pk[w] = sob.next_sob++;
                    DirectTpcTensor t_pk[5] = {
                        t3(kv_.mtp_win_kv_addr[m] + uint64_t(b0) * win_slot_bytes, DType::BF16, kHeadDim, kWinCap, W_b),
                        t3(draft_kv_addr + uint64_t(t0) * kHeadDim * 2ull, DType::BF16, kHeadDim, W_t, 1),
                        t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W_t),
                        t1(sc_.next_pos_buf + uint64_t(b0) * 4ull, DType::I32, W_b),
                        t3(s_kv[w], DType::BF16, kHeadDim, N_kv, W_b),
                    };
                    const uint32_t s_pk_a[4] = {1u, 0u, 0u, uint32_t(kWinSize)};
                    c_pk[w] = sob.add_tpc_into(pl, k_.mme_attn_pack_kv, t_pk, s_pk_a, N_kv * W_b,
                                               wsob, wcred, s_pk[w], 24, t_pk_tags);
                };
                auto emit_qk = [&](int w) {
                    const uint32_t b0 = uint32_t(w) * W_b;
                    s_qk[w] = sob.next_sob++;
                    for (uint32_t b = 0; b < W_b; ++b) {
                        pl.add_mme(tmpl_qk,
                                   sc_.q + uint64_t(b0 + b) * q_stride,
                                   s_kv[w] + uint64_t(b) * kv_stride,
                                   s_S[w] + uint64_t(b) * sc_stride,
                                   0, (b == 0) ? s_pk[w] : -1, (b == 0) ? c_pk[w] : 0u, s_qk[w]);
                    }
                    c_qk[w] = tmpl_qk.signal_count * W_b;
                };
                auto emit_sm = [&](int w) {
                    const uint32_t b0 = uint32_t(w) * W_b;
                    const uint32_t t0 = uint32_t(w) * W_t;
                    s_sm[w] = sob.next_sob++;
                    DirectTpcTensor t_sm[5] = {
                        t3(s_S[w], DType::F32, N_kv, H_loc, W_t),
                        t1(attn_sink_addr(shared_w_->addr(mp + ".attn.sink")), DType::F32, H_loc),
                        t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W_t),
                        t1(sc_.next_pos_buf + uint64_t(b0) * 4ull, DType::I32, W_b),
                        t3(s_P[w], DType::BF16, N_kv, H_loc, W_t),
                    };
                    const uint32_t s_sm_a[5] = {1u, 0u, 0u, uint32_t(kWinSize), f32_bits(kAttnScale)};
                    c_sm[w] = sob.add_tpc_into(pl, k_.mme_attn_softmax, t_sm, s_sm_a, H_loc * W_t,
                                               s_qk[w], c_qk[w], s_sm[w]);
                };
                auto emit_pv = [&](int w) {
                    s_pv[w] = sob.next_sob++;
                    for (uint32_t b = 0; b < W_b; ++b) {
                        pl.add_mme(tmpl_pv,
                                   s_P[w] + uint64_t(b) * p_stride,
                                   s_kv[w] + uint64_t(b) * kv_stride,
                                   s_O[w] + uint64_t(b) * q_stride,
                                   0, (b == 0) ? s_sm[w] : -1, (b == 0) ? c_sm[w] : 0u, s_pv[w]);
                    }
                    c_pv[w] = tmpl_pv.signal_count * W_b;
                };
                auto emit_ir = [&](int w) {
                    const uint32_t t0 = uint32_t(w) * W_t;
                    DirectTpcTensor t_ogrp = t3(sc_.o_grp + uint64_t(t0) * 4096ull * 2ull, DType::BF16, 4096, W_t, G_loc);
                    t_ogrp.strides[0] = 1;
                    t_ogrp.strides[1] = 4096;
                    t_ogrp.strides[2] = UM * 4096u;
                    DirectTpcTensor t_ir[5] = {
                        t3(s_O[w], DType::BF16, kHeadDim, H_loc, W_t),
                        rope_tensor(rope_.cos_win->address(), rope_, 0x3f800000u),
                        rope_tensor(rope_.sin_win->address(), rope_),
                        t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W_t),
                        t_ogrp,
                    };
                    c_att_done += sob.add_tpc_into(pl, k_.o_invrope_tr, t_ir, {}, H_loc * W_t,
                                                   s_pv[w], c_pv[w], s_att_done);
                };

                emit_pack(0, in_sob, in_cred);
                emit_qk(0);
                emit_pack(1, s_pk[0], c_pk[0]);
                emit_qk(1);
                emit_sm(0);
                emit_pv(0);
                emit_sm(1);
                emit_pv(1);
                emit_ir(0);
                emit_ir(1);
                sob.last_sob = s_att_done;
                sob.last_credits = c_att_done;
            } else {
            const uint64_t s_kv = sp; sp = align256(sp + uint64_t(UB) * N_kv * kHeadDim * 2ull);
            const uint64_t s_S  = sp; sp = align256(sp + uint64_t(UB) * Q_rows * N_kv * 4ull);
            const uint64_t s_P  = sp; sp = align256(sp + uint64_t(UB) * Q_rows * N_kv * 2ull);
            const uint64_t s_O  = sp;

            DirectTpcTensor t_pk[5] = {
                t3(kv_.mtp_win_kv_addr[m], DType::BF16, kHeadDim, kWinCap, UB),
                t3(sc_.draft_kv, DType::BF16, kHeadDim, UT, 1),
                t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                t1(sc_.next_pos_buf, DType::I32, UB),
                t3(s_kv, DType::BF16, kHeadDim, N_kv, UB),
            };
            const uint32_t s_pk[4] = {1u, 0u, 0u, uint32_t(kWinSize)};
            sob.add_tpc(pl, k_.mme_attn_pack_kv, t_pk, s_pk, N_kv * UB);

            const int s_qk = sob.next_sob++;
            for (uint32_t b = 0; b < UB; ++b) {
                pl.add_mme(tmpl_qk,
                           sc_.q + uint64_t(b) * q_stride,
                           s_kv  + uint64_t(b) * kv_stride,
                           s_S   + uint64_t(b) * sc_stride,
                           0, (b == 0) ? sob.last_sob : -1, (b == 0) ? sob.last_credits : 0u, s_qk);
            }
            sob.last_sob = s_qk;
            sob.last_credits = tmpl_qk.signal_count * UB;

            DirectTpcTensor t_sm[5] = {
                t3(s_S, DType::F32, N_kv, H_loc, UT),
                t1(attn_sink_addr(shared_w_->addr(mp + ".attn.sink")), DType::F32, H_loc),
                t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                t1(sc_.next_pos_buf, DType::I32, UB),
                t3(s_P, DType::BF16, N_kv, H_loc, UT),
            };
            const uint32_t s_sm[5] = {1u, 0u, 0u, uint32_t(kWinSize), f32_bits(kAttnScale)};
            sob.add_tpc(pl, k_.mme_attn_softmax, t_sm, s_sm, H_loc * UT);

            const int s_pv = sob.next_sob++;
            for (uint32_t b = 0; b < UB; ++b) {
                pl.add_mme(tmpl_pv,
                           s_P  + uint64_t(b) * p_stride,
                           s_kv + uint64_t(b) * kv_stride,
                           s_O  + uint64_t(b) * q_stride,
                           0, (b == 0) ? sob.last_sob : -1, (b == 0) ? sob.last_credits : 0u, s_pv);
            }
            sob.last_sob = s_pv;
            sob.last_credits = tmpl_pv.signal_count * UB;

            DirectTpcTensor t_ir[5] = {
                t3(s_O, DType::BF16, kHeadDim, H_loc, UT),
                rope_tensor(rope_.cos_win->address(), rope_, 0x3f800000u),
                rope_tensor(rope_.sin_win->address(), rope_),
                t1(sc_.pos_buf, DType::I32, UT),
                t3(sc_.o_grp, DType::BF16, 4096, UM, G_loc),
            };
            sob.add_tpc(pl, k_.o_invrope_tr, t_ir, {}, H_loc * UT);
            }

            {
                TiledDraftMme woa_s[3], wob_s[3];
                const int n_woa = build_tiled_draft_mme_list(T, mme_woa_s8_t5_, mme_woa_s8_t12_, mme_woa_s8_t24_,
                                                             mme_woa_s8_t40_, mme_woa_s8_t80_, &mme_woa_s8_p256_, woa_s);
                const int s_woa = sob.next_sob++;
                uint32_t cred_woa = 0u;
                constexpr uint64_t kWoaGrpW = uint64_t(kOLora) * 4096 * 2;
                const uint64_t a_grp_bytes = uint64_t(M_mme) * 4096 * 2;
                for (int gr = 0; gr < int(G_loc); ++gr) {
                    cred_woa += emit_tiled_draft_mme_into(
                        sob, pl, woa_s, n_woa,
                        sc_.o_grp + uint64_t(gr) * a_grp_bytes,
                        bf16_mtp_woa_addr_[m] + uint64_t(gr) * kWoaGrpW,
                        sc_.o_proj + uint64_t(gr) * uint64_t(kOLora) * 2ull,
                        4096ull * 2ull, uint64_t(G_loc) * uint64_t(kOLora) * 2ull,
                        (gr == 0) ? sob.last_sob : -1,
                        (gr == 0) ? sob.last_credits : 0u,
                        s_woa);
                }
                sob.last_sob = s_woa;
                sob.last_credits = cred_woa;

                const int n_wob = use_tp4_dense_
                    ? build_tiled_draft_mme_list(T, mme_wob_tp4_t5_, mme_wob_tp4_t12_, mme_wob_tp4_t24_,
                                                 mme_wob_tp4_t40_, mme_wob_tp4_t80_, &mme_p_wob_tp4_256_, wob_s)
                    : build_tiled_draft_mme_list(T, mme_wob_t5_, mme_wob_t12_, mme_wob_t24_,
                                                 mme_wob_t40_, mme_wob_t80_, &mme_p_wob_256_, wob_s);
                const int s_wob = use_tp4_dense_ ? -1 : sob.next_sob++;
                const uint32_t c_wob = emit_tiled_draft_mme_into(
                    sob, pl, wob_s, n_wob, sc_.o_proj, bf16_mtp_wob_addr_[m],
                    use_tp4_dense_ ? sc_.attn_out_part : sc_.attn_out,
                    uint64_t(Wob_K) * 2ull, uint64_t(kDim) * 2ull,
                    sob.last_sob, sob.last_credits, s_wob);
                if (!use_tp4_dense_) {
                    sob.last_sob = s_wob;
                    sob.last_credits = c_wob;
                }
                if (use_tp4_dense_) return;
            }
        } else {
            const bool fold_draft = (B_local == 16);
            const int t_da_tags[8] = {-1, fold_draft ? 0 : -1, -1, -1, -1, -1, -1, -1};
            DirectTpcTensor t_da[8] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
                t3(kv_.mtp_win_kv_addr[m], DType::BF16, kHeadDim, kWinCap, UB),
                t2(sc_.draft_kv, DType::BF16, kHeadDim, UT),
                t1(attn_sink_addr(shared_w_->addr(mp + ".attn.sink")), DType::F32, H_loc),
                rope_tensor(rope_.cos_win->address(), rope_, 0x3f800000u),
                rope_tensor(rope_.sin_win->address(), rope_),
                t1(sc_.next_pos_buf, DType::I32, UB),
                t3(sc_.o, DType::BF16, kHeadDim, H_loc, UT),
            };
            const uint32_t s_da[3] = {uint32_t(kBlockSize), uint32_t(kWinSize), f32_bits(kAttnScale)};
            sob.add_tpc(pl, k_.dspark_attn, t_da, s_da, (H_loc / 4u) * UT, false, -2, 0, 24, t_da_tags);

            if (use_hbm_bf16_dense_) {
                // Track S S4: V4B dual row-interleaved MME eliminates woa_transpose + G_loc loop (100% lossless).
                const MmeTemplate& tmpl_woa = pick_drf_mme(
                    mme_woa_v4b_t5_, mme_woa_v4b_t12_, mme_woa_v4b_t24_, mme_woa_v4b_t40_, mme_woa_v4b_t80_);
                sob.add_mme(pl, tmpl_woa, sc_.o, bf16_mtp_woa_addr_[m], sc_.o_proj);

                const MmeTemplate& tmpl_wob = use_tp4_dense_
                    ? pick_drf_mme(mme_wob_tp4_t5_, mme_wob_tp4_t12_, mme_wob_tp4_t24_, mme_wob_tp4_t40_, mme_wob_tp4_t80_)
                    : pick_drf_mme(mme_wob_t5_, mme_wob_t12_, mme_wob_t24_, mme_wob_t40_, mme_wob_t80_);
                sob.add_mme(pl, tmpl_wob, sc_.o_proj, bf16_mtp_wob_addr_[m],
                            use_tp4_dense_ ? sc_.attn_out_part : sc_.attn_out, /*is_final=*/use_tp4_dense_);
                if (use_tp4_dense_) return;
            } else {
                DirectTpcTensor t_woa[4] = {
                    t3(sc_.o, DType::BF16, 4096, G_loc, UT),
                    t3(shared_w_->addr(mp + ".attn.wo_a.w"), DType::U8, kOLora, 4096, G_loc),
                    t3(shared_w_->addr(mp + ".attn.wo_a.s"), DType::U8, kOLora, 4096 / 32, G_loc),
                    t3(sc_.o_proj, DType::BF16, kOLora, G_loc, UT),
                };
                sob.add_tpc(pl, k_.mxfp8_gemm_b, t_woa, {}, uint32_t(kOLora / 256) * G_loc * tb4);

                DirectTpcTensor t_wob[4] = {
                    t3(sc_.o_proj, DType::BF16, Wob_K, 1, UT),
                    t3(shared_w_->addr(mp + ".attn.wo_b.w"), DType::U8, kDim, Wob_K, 1),
                    t3(shared_w_->addr(mp + ".attn.wo_b.s"), DType::U8, kDim, Wob_K / 32, 1),
                    t3(use_tp4_dense_ ? sc_.attn_out_part : sc_.attn_out, DType::BF16, kDim, 1, UT),
                };
                sob.add_tpc(pl, k_.mxfp8_gemm_b, t_wob, {}, uint32_t(kDim / 256) * tb4, /*is_final=*/use_tp4_dense_);
                if (use_tp4_dense_) return;
            }
        }

        DirectTpcTensor t_hp[6] = {
            t2(sc_.attn_out, DType::BF16, kDim, UT),
            t2(sc_.attn_out, DType::BF16, kDim, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
        };
        const uint32_t s_hp[1] = {0u};
        sob.add_tpc(pl, k_.hc_post, t_hp, s_hp, 40u * UT);
    }

    // 4. HC FFN mixes (Direct BF16 MME!) + Sinkhorn + hc_pre + ffn_norm -> x_norm [5120, T]
    {
        if (use_mme_hcmix) {
            const MmeTemplate& tmpl_hc = pick_drf_mme(mme_hcmix_t5_, mme_hcmix_t12_, mme_hcmix_t24_, mme_hcmix_t40_, mme_hcmix_t80_);
            sob.add_mme(pl, tmpl_hc, sc_.h, bf16_mtp_hc_ffn_fn_[m], sc_.hc_mixes);
        } else {
            DirectTpcTensor t_mp[3] = {
                t2(sc_.h, DType::BF16, 4 * kDim, UT),
                t2(shared_w_->addr(mp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
                t2(sc_.hc_mixes, DType::F32, 24, UT),
            };
            const uint32_t s_mp[1] = {f32_bits(kNormEps)};
            sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * tb6);
        }

        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t2(sc_.hc_mixes, DType::F32, 24, UT),
            t1(shared_w_->addr(mp + ".hc_ffn.scale"), DType::F32, 3),
            t1(shared_w_->addr(mp + ".hc_ffn.base"), DType::F32, 24),
            t1(shared_w_->addr(mp + ".ffn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u | (use_mme_hcmix ? 0x100u : 0u)};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, /*is_final=*/!include_c1_moe);
    }

    if (!include_c1_moe) {
        return;
    }

    // Wave 4A Blade 3d (non-TP4 / 8c DP8xEP8 path): 3L Draft TP8-MME MTP MoE QMAN gather -> chained draft_tp_mme_exec!
    if (use_draft_tp_moe_ && dspark_c1_.use_draft_tp_mme && (B_local == 1)) {
        const int sob_ffn = sob.last_sob;
        const uint32_t cred_ffn = sob.last_credits;
        const int s_g8 = sob.next_sob++;
        uint32_t cred_g8 = 0u;
        cred_g8 += sob.add_mme_into(pl, mme_mtpgate_t5_, sc_.x_norm, shared_w_->addr(mp + ".gate.w"),
                                    sc_.gate_logits, sob_ffn, cred_ffn, s_g8);
        if (use_hbm_bf16_dense_) {
            pl.end_mme_stage();
            pl.add_mme(mme_sh13_t5_, sc_.x_norm, bf16_mtp_sh13_addr_[m], sc_.sh_y, 0, sob_ffn, cred_ffn, -1);
        }
        DirectTpcTensor t_q8[3] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.x_glob_fp8, DType::U8, kDim, 2u * UT),
            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
        };
        cred_g8 += sob.add_tpc_into(pl, k_.bf16_to_f8_hilo, t_q8, {}, UT, sob_ffn, cred_ffn, s_g8);
        sob.last_sob = s_g8;
        sob.last_credits = cred_g8;

        DirectTpcTensor t_rg[5] = {
            t2(sc_.gate_logits, DType::F32, kMtpExperts, UT),
            t1(shared_w_->addr(mp + ".gate.bias"), DType::F32, kMtpExperts),
            t2(sc_.idx_local, DType::I32, kMtpTopK, UT),
            t2(sc_.top_w, DType::F32, kMtpTopK, UT),
            t2(sc_.idx_glob, DType::I32, kMtpTopK, UT),
        };
        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kMtpTopK), 0u, uint32_t(kMtpExperts)};
        sob.add_tpc(pl, k_.route_gate, t_rg, s_rg, UT);

        const uint32_t zb_eloc = draft_tp_moe_layout_.zb_eloc;  // 16
        DirectTpcTensor t_gq[13] = {
            t2(sc_.x_glob_fp8, DType::U8, kDim, 2u * UT),
            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            t2(sc_.idx_local, DType::I32, kMtpTopK, UT),
            t2(sc_.top_w, DType::F32, kMtpTopK, UT),
            t3(sc_.moe_x_exp, DType::U8, kDim, 16u, zb_eloc),
            t2(sc_.moe_exp_cnt, DType::I32, 64u, zb_eloc),
            t2(sc_.moe_exp_tw, DType::F32, 256u, zb_eloc),
            t2(sc_.moe_exp_sx, DType::F32, 256u, zb_eloc),
            t3(sc_.moe_tok_em, DType::I32, 64u, kMtpTopK, UT),
            t1(dspark_c1_.draft_tp_qman_addr, DType::I32, 32768u / 4u),
            t1(dspark_c1_.draft_tp_cfg_addr, DType::I32, 32u),
            t2(dspark_c1_.draft_tp_layer_w_addr, DType::I32, 4u, 3u),
            t1(sc_.moe_meta, DType::I32, 512u),
        };
        const uint32_t s_gq[1] = {uint32_t(m)};
        pl.add_tpc_grid(k_.c1_zb_gather_qman, t_gq, s_gq, {zb_eloc / 2u, 1, 1, 1, 1}, 0, 24u,
                        sob.last_sob, sob.last_credits, /*sig_sob=*/-1, 0xa, {}, 0, {}, /*override_fence=*/3);
        return;
    }

    // 5. C1 Draft (T=5, 128 experts, top_k=3, e_loc=16 on EP8): grouped FP8_152 TPC!
    const int e_loc = kMtpExperts / cfg_.world_size;
    const int e_start = cfg_.rank * e_loc;
    const uint64_t y_dst = (cfg_.world_size > 1) ? sc_.y_moe_part : sc_.y_moe_sum;

    sob.add_mme(pl, mme_mtpgate_t5_, sc_.x_norm, shared_w_->addr(mp + ".gate.w"), sc_.gate_logits);
    if (use_hbm_bf16_dense_) {
        pl.end_mme_stage();
        pl.add_mme(mme_sh13_t5_, sc_.x_norm, bf16_mtp_sh13_addr_[m], sc_.sh_y, 0, sob.last_sob, sob.last_credits, -1);
    }

    DirectTpcTensor t_rg[5] = {
        t2(sc_.gate_logits, DType::F32, kMtpExperts, UT),
        t1(shared_w_->addr(mp + ".gate.bias"), DType::F32, kMtpExperts),
        t2(sc_.idx_local, DType::I32, kMtpTopK, UT),
        t2(sc_.top_w, DType::F32, kMtpTopK, UT),
        t2(sc_.idx_glob, DType::I32, kMtpTopK, UT),
    };
    const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kMtpTopK), uint32_t(e_start), uint32_t(e_loc)};
    sob.add_tpc(pl, k_.route_gate, t_rg, s_rg, UT);

    DirectTpcTensor t_pl[3] = {
        t2(sc_.idx_local, DType::I32, kMtpTopK, UT),
        t2(sc_.moe_grp, DType::I32, 384, 4),
        t1(sc_.moe_meta, DType::I32, 64),
    };
    const uint32_t s_eloc[1] = {uint32_t(e_loc)};
    sob.add_tpc(pl, k_.moe_plan, t_pl, s_eloc, 1u);

    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    if ((use_hbm_fp8_moe_ || use_draft_fp8_moe_) && fp8_mtp_w13_addr_[m] != 0) {
        DirectTpcTensor t_up[6] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kMtpTopK, UT),
            t3(fp8_mtp_w13_addr_[m], DType::U8, 2 * kInterDim, kDim, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, kMtpTopK, UT),
        };
        sob.add_tpc(pl, k_.h8_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[5] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kMtpTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(fp8_mtp_w2_addr_[m], DType::U8, kDim, kInterDim, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kMtpTopK, UT),
        };
        sob.add_tpc(pl, k_.h8_vmoe_dn, t_dn, {}, 24u);
    } else if (use_mtp_mxfp4_f8_ && mtp_w13_c_code_addr_[m] != 0) {
        const uint64_t act_f8_addr = sc_.moe_act;
        const uint64_t act_sc_addr = align256_u(sc_.moe_act + uint64_t(kInterDim) * uint64_t(kMtpTopK) * uint64_t(UT));
        DirectTpcTensor t_q8[3] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
        };
        sob.add_tpc(pl, k_.bf16_to_f8_dyn, t_q8, {}, UT);
        DirectTpcTensor t_up[11] = {
            t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kMtpTopK, UT),
            t3(expert_w_->addr(mp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(mp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, uint32_t(e_loc)),
            t2(mtp_w13_c_code_addr_[m], DType::U8, 2 * kInterDim, uint32_t(e_loc)),
            t2(mtp_w13_c_scale_addr_[m], DType::BF16, 2 * kInterDim, uint32_t(e_loc)),
            t3(act_f8_addr, DType::U8, kInterDim, kMtpTopK, UT),
            t3(act_sc_addr, DType::F32, 32u, kMtpTopK, UT),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_f8_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[9] = {
            t3(act_f8_addr, DType::U8, kInterDim, kMtpTopK, UT),
            t3(act_sc_addr, DType::F32, 32u, kMtpTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(expert_w_->addr(mp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(mp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, uint32_t(e_loc)),
            t2(mtp_w2_c_code_addr_[m], DType::U8, kDim, uint32_t(e_loc)),
            t2(mtp_w2_c_scale_addr_[m], DType::BF16, kDim, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kMtpTopK, UT),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_f8_dn, t_dn, {}, 24u);
    } else {
        DirectTpcTensor t_up[7] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kMtpTopK, UT),
            t3(expert_w_->addr(mp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(mp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, kMtpTopK, UT),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[6] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kMtpTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(expert_w_->addr(mp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(mp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kMtpTopK, UT),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_dn, t_dn, {}, 24u);
    }

    DirectTpcTensor t_rd[3] = {
        t3(sc_.y_moe_grp, DType::BF16, kDim, kMtpTopK, UT),
        t2(sc_.idx_local, DType::I32, kMtpTopK, UT),
        t2(y_dst, DType::BF16, kDim, UT),
    };
    const uint32_t s_rd[1] = {0u};
    sob.add_tpc(pl, k_.moe_reduce, t_rd, s_rd, 20u * UT, /*is_final=*/true);
}

void Dsv41Engine::emit_mtp_layer_post_attn(DirectPlan& pl, int m, int B_local, bool fuse_moe_prep,
                                           bool include_c1_moe) {
    if (use_draft_tp_moe_ && B_local > 1) {
        throw std::logic_error("dsv41: fail-closed: --draft-tp-moe 1 currently supports C1 (B_local=1) only");
    }
    const std::string mp = "mtp" + std::to_string(m);
    const int T = kBlockSize * B_local;  // 5, 10, 20, 40, 80, 160, 320
    const uint32_t UT = uint32_t(T);
    const uint32_t tb6 = (UT + 5u) / 6u;
    const bool do_c1_moe = (B_local == 1) && include_c1_moe;
    const bool ag_reduce = !fuse_moe_prep && (is_dp2_tp4() ? (do_c1_moe ? c1_use_ep8_ag() : dp2_tp4_att_ag(T)) : tp4_use_ag(T));
    const uint32_t ag_w = is_dp2_tp4() ? uint32_t(tp_size_) : uint32_t(cfg_.world_size);
    const bool use_bf16_hcmix = use_hbm_bf16_dense_ && (B_local == 1) && (k_.hc_mix_proj_bf16 != 0) &&
                                (bf16_mtp_hc_ffn_fn_[m] != 0);
    const bool use_mme_hcmix = !use_bf16_hcmix && use_hbm_bf16_dense_ &&
        ((B_local == 1 && mme_hcmix_t5_.signal_count > 0) || (T > 24));

    SobTracker sob;
    // 1. HC Post (attn_out is already BF16 rescaled before Attn AR/AG)
    {
        DirectTpcTensor t_sub = ag_reduce
            ? t3(sc_.attn_out, DType::BF16, kDim, UT, ag_w)
            : t2(sc_.attn_out, DType::BF16, kDim, UT);
        DirectTpcTensor t_hp[6] = {
            t_sub,
            t2(sc_.attn_out, DType::BF16, kDim, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
            t3(sc_.h, DType::BF16, kDim, 4, UT),
        };
        const uint32_t s_hp[1] = {ag_reduce ? 4u : 0u};
        sob.add_tpc(pl, k_.hc_post, t_hp, s_hp, 40u * UT);
    }

    // 2. HC FFN mixes + Sinkhorn + hc_pre + ffn_norm -> x_norm [5120, T]
    {
        if (use_bf16_hcmix) {
            DirectTpcTensor t_mp[3] = {
                t2(sc_.h, DType::BF16, 4 * kDim, UT),
                t2(bf16_mtp_hc_ffn_fn_[m], DType::BF16, 4 * kDim, 24),
                t2(sc_.hc_mixes, DType::F32, 32, UT),
            };
            const uint32_t s_mp[1] = {f32_bits(kNormEps)};
            sob.add_tpc(pl, k_.hc_mix_proj_bf16, t_mp, s_mp, 24u * tb6);
        } else if (use_mme_hcmix) {
            TiledDraftMme hc_s[3];
            const int n_hc = build_tiled_draft_mme_list(T, mme_hcmix_t5_, mme_hcmix_t12_, mme_hcmix_t24_,
                                                        mme_hcmix_t40_, mme_hcmix_t80_, &mme_p_hcmix_256_, hc_s);
            const int s_hc = sob.next_sob++;
            const uint32_t c_hc = emit_tiled_draft_mme_into(sob, pl, hc_s, n_hc,
                                                            sc_.h, bf16_mtp_hc_ffn_fn_[m], sc_.hc_mixes,
                                                            uint64_t(4 * kDim) * 2ull, 24ull * 4ull,
                                                            sob.last_sob, sob.last_credits, s_hc);
            sob.last_sob = s_hc;
            sob.last_credits = c_hc;
        } else {
            DirectTpcTensor t_mp[3] = {
                t2(sc_.h, DType::BF16, 4 * kDim, UT),
                t2(shared_w_->addr(mp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
                t2(sc_.hc_mixes, DType::F32, 24, UT),
            };
            const uint32_t s_mp[1] = {f32_bits(kNormEps)};
            sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * tb6);
        }

        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t2(sc_.hc_mixes, DType::F32, use_bf16_hcmix ? 32u : 24u, UT),
            t1(shared_w_->addr(mp + ".hc_ffn.scale"), DType::F32, 3),
            t1(shared_w_->addr(mp + ".hc_ffn.base"), DType::F32, 24),
            t1(shared_w_->addr(mp + ".ffn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps),
                                  20u | ((use_mme_hcmix || use_bf16_hcmix) ? 0x100u : 0u)};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT,
                    /*is_final=*/(!do_c1_moe && !fuse_moe_prep));
    }

    if (fuse_moe_prep && !do_c1_moe) {
        // Wave 2.1: Fused TP4-Dense MTP MoE prep (mtpgate || bf16_to_h8 -> route_gate -> moe_route_pack)
        // for active-only DirectDynMmeSet routed MTP MoE overlapped with sh13!
        const int e_loc = kMtpExperts / cfg_.world_size;
        const int e_start = cfg_.rank * e_loc;
        const MmeTemplate* gt_tmpl = nullptr;
        if (T <= 40) gt_tmpl = &mme_mtpgate_t40_;
        else if (T <= 80) gt_tmpl = &mme_mtpgate_t80_;
        else if (T <= 160) gt_tmpl = &mme_mtpgate_t160_;
        else if (T == 320) gt_tmpl = &mme_mtpgate_t320_;
        if (!gt_tmpl || gt_tmpl->signal_count == 0) {
            throw std::invalid_argument("dsv41: emit_mtp_layer_post_attn fuse_moe_prep unsupported T=" + std::to_string(T));
        }
        const int sob_xn = sob.last_sob;
        const uint32_t cred_xn = sob.last_credits;
        const int s_gate = sob.next_sob++;
        pl.add_mme(*gt_tmpl, sc_.x_norm, shared_w_->addr(mp + ".gate.w"), sc_.gate_logits,
                   0, sob_xn, cred_xn, s_gate);
        const int s_ready = sob.next_sob++;
        uint32_t cred_ready = 0u;
        DirectTpcTensor t_cast[2] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
        };
        cred_ready += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UT, sob_xn, cred_xn, s_ready);
        DirectTpcTensor t_rg[5] = {
            t2(sc_.gate_logits, DType::F32, kMtpExperts, UT),
            t1(shared_w_->addr(mp + ".gate.bias"), DType::F32, kMtpExperts),
            t2(sc_.idx_local, DType::I32, kMtpTopK, UT),
            t2(sc_.top_w, DType::F32, kMtpTopK, UT),
            t2(sc_.idx_glob, DType::I32, kMtpTopK, UT),
        };
        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kMtpTopK), uint32_t(e_start), uint32_t(e_loc)};
        cred_ready += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UT, s_gate, gt_tmpl->signal_count, s_ready);
        sob.last_sob = s_ready;
        sob.last_credits = cred_ready;

        const uint32_t max_per_tpc = std::max<uint32_t>(4u, (UT + 23u) / 24u);
        uint64_t s_cnt = 0, s_hits = 0;
        uint32_t cnt_stride = 64u;
        sram_route_addrs(rt_.sram_base(), /*high_sram=*/false, s_cnt, s_hits, cnt_stride);
        DirectTpcTensor t_rp[5] = {
            t1(sc_.idx_local, DType::I32, uint32_t(kMtpTopK) * UT),
            t2(s_cnt, DType::I32, cnt_stride, 24u),
            t3(s_hits, DType::I32, max_per_tpc, uint32_t(e_loc), 24u),
            t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
            t1(sc_.tok_active, DType::I32, 1u),
        };
        const uint32_t s_rp[2] = {uint32_t(kMtpTopK), uint32_t(e_loc)};
        sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u, /*is_final=*/true);
        return;
    }

    const bool draft_direct_sh = do_c1_moe && c1_direct_sh_owner();
    // Wave 4A Blade 3d: 3L Draft TP4/TP8-MME MTP MoE (0 B extra HBM, 0% EP straggler skew)!
    // Runs mtpgate || bf16_to_f8_hilo (|| sh13) -> route_gate(0, 128) -> (sh_swiglu -> sh2) || c1_zb_gather_qman;
    // chained dc.draft_tp_mme_exec immediately follows to execute 4-stage QMAN MME w13/swiglu/w2/reduce -> y_dst!
    if (do_c1_moe && use_draft_tp_moe_ && dspark_c1_.use_draft_tp_mme) {
        const uint64_t y_dst = (cfg_.world_size > 1) ? sc_.y_moe_part : sc_.y_moe_sum;
        const int sob_ffn = sob.last_sob;
        const uint32_t cred_ffn = sob.last_credits;
        const int s_g8 = sob.next_sob++;
        uint32_t cred_g8 = 0u;
        cred_g8 += sob.add_mme_into(pl, mme_mtpgate_t5_, sc_.x_norm, shared_w_->addr(mp + ".gate.w"),
                                    sc_.gate_logits, sob_ffn, cred_ffn, s_g8);
        int sob_sh13 = -1;
        uint32_t cred_sh13 = 0u;
        if (draft_direct_sh) {
            pl.end_mme_stage();
            sob_sh13 = sob.next_sob++;
            pl.add_mme(mme_sh13_tp4_t5_, sc_.x_norm, bf16_mtp_sh13_addr_[m], sc_.sh_y,
                       0, -1, 0u, sob_sh13);
            cred_sh13 = mme_sh13_tp4_t5_.signal_count;
        }
        DirectTpcTensor t_q8[3] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.x_glob_fp8, DType::U8, kDim, 2u * UT),
            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
        };
        cred_g8 += sob.add_tpc_into(pl, k_.bf16_to_f8_hilo, t_q8, {}, UT, -1, 0u, s_g8);

        const int sob_rg = sob.next_sob++;
        DirectTpcTensor t_rg[5] = {
            t2(sc_.gate_logits, DType::F32, kMtpExperts, UT),
            t1(shared_w_->addr(mp + ".gate.bias"), DType::F32, kMtpExperts),
            t2(sc_.idx_local, DType::I32, kMtpTopK, UT),
            t2(sc_.top_w, DType::F32, kMtpTopK, UT),
            t2(sc_.idx_glob, DType::I32, kMtpTopK, UT),
        };
        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kMtpTopK), 0u, uint32_t(kMtpExperts)};
        const uint32_t cred_rg = sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UT, s_g8, cred_g8, sob_rg, 24u,
                                                  {}, {}, /*override_fence=*/3);

        if (draft_direct_sh) {
            const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
            const uint32_t Sh_in = uint32_t(tp4_sh_inter());
            const int sob_shsw = sob.next_sob++;
            DirectTpcTensor t_sw[2] = {
                t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
                t2(sc_.sh_act, DType::BF16, Sh_in, UT),
            };
            const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
            const uint32_t cred_shsw = sob.add_tpc_into(
                pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT,
                sob_sh13, cred_sh13, sob_shsw, 24u, {}, {}, /*override_fence=*/2);
            pl.end_mme_stage();
            pl.add_mme(mme_sh2_tp4_t5_, sc_.sh_act, bf16_mtp_sh2_addr_[m], y_dst,
                       0, sob_shsw, cred_shsw, /*sig_sob=*/-1, {-1, -1, -1, -1}, /*override_fence=*/2);
        }

        const uint32_t zb_eloc = draft_tp_moe_layout_.zb_eloc;  // 16
        DirectTpcTensor t_gq[13] = {
            t2(sc_.x_glob_fp8, DType::U8, kDim, 2u * UT),
            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            t2(sc_.idx_local, DType::I32, kMtpTopK, UT),
            t2(sc_.top_w, DType::F32, kMtpTopK, UT),
            t3(sc_.moe_x_exp, DType::U8, kDim, 16u, zb_eloc),
            t2(sc_.moe_exp_cnt, DType::I32, 64u, zb_eloc),
            t2(sc_.moe_exp_tw, DType::F32, 256u, zb_eloc),
            t2(sc_.moe_exp_sx, DType::F32, 256u, zb_eloc),
            t3(sc_.moe_tok_em, DType::I32, 64u, kMtpTopK, UT),
            t1(dspark_c1_.draft_tp_qman_addr, DType::I32, 32768u / 4u),
            t1(dspark_c1_.draft_tp_cfg_addr, DType::I32, 32u),
            t2(dspark_c1_.draft_tp_layer_w_addr, DType::I32, 4u, 3u),
            t1(sc_.moe_meta, DType::I32, 512u),
        };
        const uint32_t s_gq[1] = {uint32_t(m)};
        pl.add_tpc_grid(k_.c1_zb_gather_qman, t_gq, s_gq, {zb_eloc / 2u, 1, 1, 1, 1}, 0, 24u,
                        sob_rg, cred_rg, /*sig_sob=*/-1, 0xa, {}, 0, {}, /*override_fence=*/3);
        return;
    }

    const bool use_fp8_mtp = (use_hbm_fp8_moe_ || use_draft_fp8_moe_) && (fp8_mtp_w13_addr_[m] != 0);
    const bool use_mxfp4_f8_mtp = !use_fp8_mtp && use_mtp_mxfp4_f8_ && (mtp_w13_c_code_addr_[m] != 0);
    int sob_drf_ready = -1;
    uint32_t cred_drf_ready = 0u;
    if (do_c1_moe) {
        if (use_mxfp4_f8_mtp) {
            const int sob_ffn = sob.last_sob;
            const uint32_t cred_ffn = sob.last_credits;
            const int s_g8 = sob.next_sob++;
            uint32_t cred_g8 = 0u;
            cred_g8 += sob.add_mme_into(pl, mme_mtpgate_t5_, sc_.x_norm, shared_w_->addr(mp + ".gate.w"),
                                        sc_.gate_logits, sob_ffn, cred_ffn, s_g8);
            if (draft_direct_sh) {
                pl.end_mme_stage();
                sob_drf_ready = sob.next_sob++;
                pl.add_mme(mme_sh13_tp4_t5_, sc_.x_norm, bf16_mtp_sh13_addr_[m], sc_.sh_y,
                           0, -1, 0u, sob_drf_ready);
                cred_drf_ready += mme_sh13_tp4_t5_.signal_count;
            }
            DirectTpcTensor t_q8[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            };
            cred_g8 += sob.add_tpc_into(pl, k_.bf16_to_f8_dyn, t_q8, {}, UT, -1, 0u, s_g8);
            sob.last_sob = s_g8;
            sob.last_credits = cred_g8;
        } else {
            sob.add_mme(pl, mme_mtpgate_t5_, sc_.x_norm, shared_w_->addr(mp + ".gate.w"), sc_.gate_logits);
            if (draft_direct_sh) {
                pl.end_mme_stage();
                sob_drf_ready = sob.next_sob++;
                pl.add_mme(mme_sh13_tp4_t5_, sc_.x_norm, bf16_mtp_sh13_addr_[m], sc_.sh_y,
                           0, -1, 0u, sob_drf_ready);
                cred_drf_ready += mme_sh13_tp4_t5_.signal_count;
            }
        }
    }

    if (!do_c1_moe) return;

    // 3. C1 Draft routed MoE -> y_moe_part (when draft_direct_sh, sh13+swiglu+sh2 overlaps vMoE and accumulates directly!)
    const int e_loc = kMtpExperts / cfg_.world_size;
    const int e_start = cfg_.rank * e_loc;
    const uint64_t y_dst = (cfg_.world_size > 1) ? sc_.y_moe_part : sc_.y_moe_sum;

    DirectTpcTensor t_rg[5] = {
        t2(sc_.gate_logits, DType::F32, kMtpExperts, UT),
        t1(shared_w_->addr(mp + ".gate.bias"), DType::F32, kMtpExperts),
        t2(sc_.idx_local, DType::I32, kMtpTopK, UT),
        t2(sc_.top_w, DType::F32, kMtpTopK, UT),
        t2(sc_.idx_glob, DType::I32, kMtpTopK, UT),
    };
    const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kMtpTopK), uint32_t(e_start), uint32_t(e_loc)};
    sob.add_tpc(pl, k_.route_gate, t_rg, s_rg, UT);

    DirectTpcTensor t_pl[3] = {
        t2(sc_.idx_local, DType::I32, kMtpTopK, UT),
        t2(sc_.moe_grp, DType::I32, 384, 4),
        t1(sc_.moe_meta, DType::I32, 64),
    };
    const uint32_t s_eloc[1] = {uint32_t(e_loc)};
    if (draft_direct_sh) {
        cred_drf_ready += sob.add_tpc_into(pl, k_.moe_plan, t_pl, s_eloc, 1u, sob.last_sob, sob.last_credits, sob_drf_ready);
    } else {
        sob.add_tpc(pl, k_.moe_plan, t_pl, s_eloc, 1u);
    }

    const int sob_vmoe_dn = draft_direct_sh ? sob.next_sob++ : -1;
    uint32_t cred_sh2 = 0u;
    if (draft_direct_sh) {
        const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
        const uint32_t Sh_in = uint32_t(tp4_sh_inter());
        const int sob_shsw = sob.next_sob++;
        DirectTpcTensor t_sw[2] = {
            t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
            t2(sc_.sh_act, DType::BF16, Sh_in, UT),
        };
        const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
        const uint32_t cred_shsw = sob.add_tpc_into(
            pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT,
            sob_drf_ready, cred_drf_ready, sob_shsw);
        pl.end_mme_stage();
        cred_sh2 = sob.add_mme_into(pl, mme_sh2_tp4_t5_, sc_.sh_act, bf16_mtp_sh2_addr_[m], y_dst,
                                    sob_shsw, cred_shsw, sob_vmoe_dn);
        sob.last_sob = sob_shsw;
        sob.last_credits = cred_shsw;
    }

    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    uint32_t cred_dn = 0u;
    if (use_fp8_mtp) {
        DirectTpcTensor t_up[6] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kMtpTopK, UT),
            t3(fp8_mtp_w13_addr_[m], DType::U8, 2 * kInterDim, kDim, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, kMtpTopK, UT),
        };
        sob.add_tpc(pl, k_.h8_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[5] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kMtpTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(fp8_mtp_w2_addr_[m], DType::U8, kDim, kInterDim, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kMtpTopK, UT),
        };
        if (draft_direct_sh) {
            cred_dn = sob.add_tpc_into(pl, k_.h8_vmoe_dn, t_dn, {}, 24u, sob.last_sob, sob.last_credits, sob_vmoe_dn);
        } else {
            sob.add_tpc(pl, k_.h8_vmoe_dn, t_dn, {}, 24u);
        }
    } else if (use_mxfp4_f8_mtp) {
        const uint64_t act_f8_addr = sc_.moe_act;
        const uint64_t act_sc_addr = align256_u(sc_.moe_act + uint64_t(kInterDim) * uint64_t(kMtpTopK) * uint64_t(UT));
        DirectTpcTensor t_up[11] = {
            t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kMtpTopK, UT),
            t3(expert_w_->addr(mp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(mp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, uint32_t(e_loc)),
            t2(mtp_w13_c_code_addr_[m], DType::U8, 2 * kInterDim, uint32_t(e_loc)),
            t2(mtp_w13_c_scale_addr_[m], DType::BF16, 2 * kInterDim, uint32_t(e_loc)),
            t3(act_f8_addr, DType::U8, kInterDim, kMtpTopK, UT),
            t3(act_sc_addr, DType::F32, 32u, kMtpTopK, UT),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_f8_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[9] = {
            t3(act_f8_addr, DType::U8, kInterDim, kMtpTopK, UT),
            t3(act_sc_addr, DType::F32, 32u, kMtpTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(expert_w_->addr(mp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(mp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, uint32_t(e_loc)),
            t2(mtp_w2_c_code_addr_[m], DType::U8, kDim, uint32_t(e_loc)),
            t2(mtp_w2_c_scale_addr_[m], DType::BF16, kDim, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kMtpTopK, UT),
        };
        if (draft_direct_sh) {
            cred_dn = sob.add_tpc_into(pl, k_.mxfp4_vmoe_f8_dn, t_dn, {}, 24u, sob.last_sob, sob.last_credits, sob_vmoe_dn);
        } else {
            sob.add_tpc(pl, k_.mxfp4_vmoe_f8_dn, t_dn, {}, 24u);
        }
    } else {
        DirectTpcTensor t_up[7] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kMtpTopK, UT),
            t3(expert_w_->addr(mp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(mp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, kMtpTopK, UT),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[6] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kMtpTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(expert_w_->addr(mp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(mp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kMtpTopK, UT),
        };
        if (draft_direct_sh) {
            cred_dn = sob.add_tpc_into(pl, k_.mxfp4_vmoe_dn, t_dn, {}, 24u, sob.last_sob, sob.last_credits, sob_vmoe_dn);
        } else {
            sob.add_tpc(pl, k_.mxfp4_vmoe_dn, t_dn, {}, 24u);
        }
    }
    if (draft_direct_sh) {
        sob.last_sob = sob_vmoe_dn;
        sob.last_credits = cred_dn + cred_sh2;
    }

    DirectTpcTensor t_rd[3] = {
        t3(sc_.y_moe_grp, DType::BF16, kDim, kMtpTopK, UT),
        t2(sc_.idx_local, DType::I32, kMtpTopK, UT),
        t2(y_dst, DType::BF16, kDim, UT),
    };
    const uint32_t s_rd[1] = {draft_direct_sh ? 1u : 0u};
    sob.add_tpc(pl, k_.moe_reduce, t_rd, s_rd, 20u * UT, /*is_final=*/true);
}

void Dsv41Engine::emit_mtp_layer_moe_prep(DirectPlan& pl, int m, int T_glob, uint64_t x_in_addr, uint32_t m_cap, bool route_only) {
    const std::string mp = "mtp" + std::to_string(m);
    const int e_loc = kMtpExperts / cfg_.world_size;
    const int e_start = cfg_.rank * e_loc;
    const uint32_t UG = uint32_t(T_glob);
    SobTracker sob;

    const MmeTemplate* gt_tmpl = nullptr;
    const bool gate_split2 = (T_glob == 640);
    if (T_glob <= 40) gt_tmpl = &mme_mtpgate_t40_;
    else if (T_glob <= 80) gt_tmpl = &mme_mtpgate_t80_;
    else if (T_glob <= 160) gt_tmpl = &mme_mtpgate_t160_;
    else if (T_glob == 320 || T_glob == 640) gt_tmpl = &mme_mtpgate_t320_;

    const int s_gate = sob.next_sob++;
    uint32_t gate_sigs = gt_tmpl->signal_count;
    if (gate_split2) {
        pl.add_mme(*gt_tmpl, x_in_addr, shared_w_->addr(mp + ".gate.w"), sc_.gate_logits, 0, -1, 0, s_gate);
        pl.add_mme(*gt_tmpl,
                   x_in_addr + 320ull * uint64_t(kDim) * 2ull,
                   shared_w_->addr(mp + ".gate.w"),
                   sc_.gate_logits + 320ull * uint64_t(kMtpExperts) * 4ull,
                   0, -1, 0, s_gate);
        gate_sigs = 2u * gt_tmpl->signal_count;
    } else {
        pl.add_mme(*gt_tmpl, x_in_addr, shared_w_->addr(mp + ".gate.w"), sc_.gate_logits, 0, -1, 0, s_gate);
    }
    const int s_ready = sob.next_sob++;
    uint32_t cred_ready = 0;
    DirectTpcTensor t_cast[2] = {
        t2(x_in_addr, DType::BF16, kDim, UG),
        t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
    };
    cred_ready += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UG, -1, 0, s_ready);

    DirectTpcTensor t_rg[5] = {
        t2(sc_.gate_logits, DType::F32, kMtpExperts, UG),
        t1(shared_w_->addr(mp + ".gate.bias"), DType::F32, kMtpExperts),
        t2(sc_.idx_local, DType::I32, kMtpTopK, UG),
        t2(sc_.top_w, DType::F32, kMtpTopK, UG),
        t2(sc_.idx_glob, DType::I32, kMtpTopK, UG),
    };
    const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kMtpTopK), uint32_t(e_start), uint32_t(e_loc)};
    cred_ready += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UG, s_gate, gate_sigs, s_ready);
    sob.last_sob = s_ready;
    sob.last_credits = cred_ready;

    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
    const uint32_t max_per_tpc = std::max<uint32_t>(4u, (UG + 23u) / 24u);
    const uint64_t s_cnt  = align256(rt_.sram_base());
    const uint64_t s_hits = align256(s_cnt + 64ull * 24ull * 4ull);
    DirectTpcTensor t_rp[5] = {
        t1(sc_.idx_local, DType::I32, uint32_t(kMtpTopK) * UG),
        t2(s_cnt, DType::I32, 64u, 24u),
        t3(s_hits, DType::I32, max_per_tpc, uint32_t(e_loc), 24u),
        t2(sc_.moe_route_cnt, DType::I32, 64u, 24u),
        t1(sc_.tok_active, DType::I32, 1u),
    };
    const uint32_t s_rp[2] = {uint32_t(kMtpTopK), uint32_t(e_loc)};
    sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u, /*is_final=*/route_only);
    if (route_only) return;

    DirectTpcTensor t_gs[8] = {
        t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
        t1(sc_.top_w, DType::F32, uint32_t(kMtpTopK) * UG),
        t2(s_cnt, DType::I32, 64u, 24u),
        t3(s_hits, DType::I32, max_per_tpc, uint32_t(e_loc), 24u),
        t3(sc_.moe_x_exp, DType::U8, kDim, m_cap, uint32_t(e_loc)),
        t2(sc_.moe_exp_cnt, DType::I32, 64, uint32_t(e_loc)),
        t2(sc_.moe_exp_tw, DType::F32, 256, uint32_t(e_loc)),
        t3(sc_.moe_tok_em, DType::I32, 64, kMtpTopK, UG),
    };
    const uint32_t s_gs[2] = {m_cap, uint32_t(kMtpTopK)};
    sob.add_tpc(pl, k_.moe_gather_sram, t_gs, s_gs, uint32_t(e_loc), /*is_final=*/true);
}

void Dsv41Engine::emit_mtp_layer_moe_glob(DirectPlan& pl, int m, int T_glob, uint64_t x_in_addr, uint64_t y_out_addr) {
    const std::string mp = "mtp" + std::to_string(m);
    const int e_loc = kMtpExperts / cfg_.world_size;  // 16 on EP8, 32 on EP4
    const int e_start = cfg_.rank * e_loc;
    const uint32_t UG = uint32_t(T_glob);
    const uint32_t tg4 = uint32_t((T_glob + 3) / 4);
    SobTracker sob;

    const int mtp_mme_min = 40;
    const bool use_fp8_mtp = (use_hbm_fp8_moe_ || use_draft_fp8_moe_) && (fp8_mtp_w13_addr_[m] != 0);
    const bool use_moe_mme = use_fp8_mtp && (T_glob >= mtp_mme_min);
    const bool use_mxfp4_f8_mtp = !use_fp8_mtp && use_mtp_mxfp4_f8_ && (mtp_w13_c_code_addr_[m] != 0);
    const bool need_f8_dyn = use_mxfp4_f8_mtp;

    const MmeTemplate* gt_tmpl = nullptr;
    if (T_glob == 40) gt_tmpl = &mme_mtpgate_t40_;
    else if (T_glob == 80) gt_tmpl = &mme_mtpgate_t80_;
    else if (T_glob == 160) gt_tmpl = &mme_mtpgate_t160_;
    else if (T_glob == 320) gt_tmpl = &mme_mtpgate_t320_;

    int s_ready_gather = -1;
    uint32_t cred_ready_gather = 0;
    if (gt_tmpl != nullptr) {
        const int s_gate = sob.next_sob++;
        pl.add_mme(*gt_tmpl, x_in_addr, shared_w_->addr(mp + ".gate.w"), sc_.gate_logits, 0, -1, 0, s_gate);
        sob.last_sob = s_gate;
        sob.last_credits = gt_tmpl->signal_count;
        if (need_f8_dyn) {
            s_ready_gather = sob.next_sob++;
            DirectTpcTensor t_cast[3] = {
                t2(x_in_addr, DType::BF16, kDim, UG),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                t2(sc_.moe_x_scale, DType::F32, 64u, UG),
            };
            cred_ready_gather += sob.add_tpc_into(pl, k_.bf16_to_f8_dyn, t_cast, {}, UG, -1, 0, s_ready_gather);
        } else if (use_moe_mme) {
            s_ready_gather = sob.next_sob++;
            DirectTpcTensor t_cast[2] = {
                t2(x_in_addr, DType::BF16, kDim, UG),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            };
            cred_ready_gather += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UG, -1, 0, s_ready_gather);
        }
    } else {
        DirectTpcTensor t_gt[3] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(shared_w_->addr(mp + ".gate.w"), DType::BF16, kDim, kMtpExperts),
            t2(sc_.gate_logits, DType::F32, kMtpExperts, UG),
        };
        const uint32_t s_one[1] = {f32_bits(1.0f)};
        sob.add_tpc(pl, k_.bf16_gemm4, t_gt, s_one, uint32_t(kMtpExperts) * tg4);
        if (need_f8_dyn) {
            DirectTpcTensor t_cast[3] = {
                t2(x_in_addr, DType::BF16, kDim, UG),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
                t2(sc_.moe_x_scale, DType::F32, 64u, UG),
            };
            sob.add_tpc(pl, k_.bf16_to_f8_dyn, t_cast, {}, UG);
        } else if (use_moe_mme) {
            DirectTpcTensor t_cast[2] = {
                t2(x_in_addr, DType::BF16, kDim, UG),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            };
            sob.add_tpc(pl, k_.bf16_to_h8, t_cast, {}, 20u * UG);
        }
    }

    DirectTpcTensor t_rg[5] = {
        t2(sc_.gate_logits, DType::F32, kMtpExperts, UG),
        t1(shared_w_->addr(mp + ".gate.bias"), DType::F32, kMtpExperts),
        t2(sc_.idx_local, DType::I32, kMtpTopK, UG),
        t2(sc_.top_w, DType::F32, kMtpTopK, UG),
        t2(sc_.idx_glob, DType::I32, kMtpTopK, UG),
    };
    const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kMtpTopK), uint32_t(e_start), uint32_t(e_loc)};
    if (s_ready_gather >= 0) {
        cred_ready_gather += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UG,
                                              sob.last_sob, sob.last_credits, s_ready_gather);
        sob.last_sob = s_ready_gather;
        sob.last_credits = cred_ready_gather;
    } else {
        sob.add_tpc(pl, k_.route_gate, t_rg, s_rg, UG);
    }

    if (use_moe_mme) {
        // Overflow-proof chunking for MTP routed experts (16 on EP8, 32 on EP4):
        //   TG <= 256 -> 1 chunk, TG <= 512 (e.g. TG=320) -> 2 chunks of 160, TG > 512 (TG=640) -> 4 chunks of 160 (0% overflow!)
        const int n_chunks = (T_glob > 512) ? 4 : ((T_glob > 256) ? 2 : 1);
        const uint32_t chunk_tg = uint32_t(T_glob / n_chunks);
        const uint32_t m_cap = (chunk_tg <= 40u) ? 64u : ((chunk_tg <= 128u) ? 128u : 256u);
        const MmeTemplate& t_m13 = (m_cap == 64u) ? mme_moe13_fp8_t64_ : ((m_cap == 256u) ? mme_moe13_fp8_t256_ : mme_moe13_fp8_t128_);
        const MmeTemplate& t_m2  = (m_cap == 64u) ? mme_moe2_fp8_t64_ : ((m_cap == 256u) ? mme_moe2_fp8_t256_ : mme_moe2_fp8_t128_);

        const uint64_t x_stride = uint64_t(m_cap) * kDim;
        const uint64_t w13_stride = uint64_t(2 * kInterDim) * kDim;
        const uint64_t y13_stride = uint64_t(m_cap) * (2 * kInterDim) * 2;
        const uint64_t a_stride = uint64_t(m_cap) * kInterDim;
        const uint64_t w2_stride = uint64_t(kDim) * kInterDim;
        const uint64_t y2_stride = uint64_t(m_cap) * kDim * 2;
        const uint32_t s_mcap[1] = {m_cap};
        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};

        for (int ch = 0; ch < n_chunks; ++ch) {
            const uint64_t t_off = uint64_t(ch) * uint64_t(chunk_tg);
            const uint64_t x_ch  = sc_.x_glob_fp8 + t_off * uint64_t(kDim);
            const uint64_t il_ch = sc_.idx_local  + t_off * uint64_t(kMtpTopK) * 4ull;
            const uint64_t tw_ch = sc_.top_w      + t_off * uint64_t(kMtpTopK) * 4ull;
            const uint64_t y_ch  = y_out_addr     + t_off * uint64_t(kDim) * 2ull;
            const bool is_last_ch = (ch + 1 == n_chunks);

            DirectTpcTensor t_ga[7] = {
                t2(x_ch, DType::U8, kDim, chunk_tg),
                t1(il_ch, DType::I32, uint32_t(kMtpTopK) * chunk_tg),
                t1(tw_ch, DType::F32, uint32_t(kMtpTopK) * chunk_tg),
                t3(sc_.moe_x_exp, DType::U8, kDim, m_cap, uint32_t(e_loc)),
                t2(sc_.moe_exp_cnt, DType::I32, 64, uint32_t(e_loc)),
                t2(sc_.moe_exp_tw, DType::F32, 256, uint32_t(e_loc)),
                t3(sc_.moe_tok_em, DType::I32, 64, kMtpTopK, chunk_tg),
            };
            sob.add_tpc(pl, k_.moe_mme_gather, t_ga, s_mcap, uint32_t(e_loc));

            const int s_w13 = sob.next_sob++;
            for (int e = 0; e < e_loc; ++e) {
                pl.add_mme(t_m13,
                           sc_.moe_x_exp + uint64_t(e) * x_stride,
                           fp8_mtp_w13_addr_[m] + uint64_t(e) * w13_stride,
                           sc_.moe_y_w13 + uint64_t(e) * y13_stride,
                           0,
                           (e == 0) ? sob.last_sob : -1,
                           (e == 0) ? sob.last_credits : 0u,
                           s_w13);
            }
            sob.last_sob = s_w13;
            sob.last_credits = t_m13.signal_count * uint32_t(e_loc);

            DirectTpcTensor t_sw[4] = {
                t3(sc_.moe_y_w13, DType::BF16, 2 * kInterDim, m_cap, uint32_t(e_loc)),
                t2(sc_.moe_exp_cnt, DType::I32, 64, uint32_t(e_loc)),
                t2(sc_.moe_exp_tw, DType::F32, 256, uint32_t(e_loc)),
                t3(sc_.moe_act_exp, DType::U8, kInterDim, m_cap, uint32_t(e_loc)),
            };
            sob.add_tpc(pl, k_.moe_mme_swiglu, t_sw, s_lim, 3u * uint32_t(e_loc));

            const int s_w2 = sob.next_sob++;
            for (int e = 0; e < e_loc; ++e) {
                pl.add_mme(t_m2,
                           sc_.moe_act_exp + uint64_t(e) * a_stride,
                           fp8_mtp_w2_addr_[m] + uint64_t(e) * w2_stride,
                           sc_.moe_y_w2 + uint64_t(e) * y2_stride,
                           0,
                           (e == 0) ? sob.last_sob : -1,
                           (e == 0) ? sob.last_credits : 0u,
                           s_w2);
            }
            sob.last_sob = s_w2;
            sob.last_credits = t_m2.signal_count * uint32_t(e_loc);

            const uint32_t g_sh = (chunk_tg >= 48u) ? 1u : 0u;
            DirectTpcTensor t_rd[4] = {
                t3(sc_.moe_y_w2, DType::BF16, kDim, m_cap, uint32_t(e_loc)),
                t2(il_ch, DType::I32, kMtpTopK, chunk_tg),
                t3(sc_.moe_tok_em, DType::I32, 64, kMtpTopK, chunk_tg),
                t2(y_ch, DType::BF16, kDim, chunk_tg),
            };
            const uint32_t s_rd[1] = {g_sh};
            sob.add_tpc(pl, k_.moe_mme_reduce, t_rd, s_rd, chunk_tg << g_sh, /*is_final=*/is_last_ch);
        }
        return;
    }

    // Grouped TPC path (C8 TG=40 or EP4)
    DirectTpcTensor t_mp[3] = {
        t2(sc_.idx_local, DType::I32, kMtpTopK, UG),
        t2(sc_.moe_grp, DType::I32, 384, 4),
        t1(sc_.moe_meta, DType::I32, 64),
    };
    const uint32_t s_eloc[1] = {uint32_t(e_loc)};
    sob.add_tpc(pl, k_.moe_plan, t_mp, s_eloc, 1u);

    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    if (use_fp8_mtp) {
        DirectTpcTensor t_up[6] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kMtpTopK, UG),
            t3(fp8_mtp_w13_addr_[m], DType::U8, 2 * kInterDim, kDim, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, kMtpTopK, UG),
        };
        sob.add_tpc(pl, k_.h8_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[5] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kMtpTopK, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(fp8_mtp_w2_addr_[m], DType::U8, kDim, kInterDim, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kMtpTopK, UG),
        };
        sob.add_tpc(pl, k_.h8_vmoe_dn, t_dn, {}, 24u);
    } else if (use_mxfp4_f8_mtp) {
        const uint64_t act_f8_addr = sc_.moe_act;
        const uint64_t act_sc_addr = align256_u(sc_.moe_act + uint64_t(kInterDim) * uint64_t(kMtpTopK) * uint64_t(UG));
        DirectTpcTensor t_up[11] = {
            t2(sc_.x_glob_fp8, DType::U8, kDim, UG),
            t2(sc_.moe_x_scale, DType::F32, 64u, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kMtpTopK, UG),
            t3(expert_w_->addr(mp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(mp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, uint32_t(e_loc)),
            t2(mtp_w13_c_code_addr_[m], DType::U8, 2 * kInterDim, uint32_t(e_loc)),
            t2(mtp_w13_c_scale_addr_[m], DType::BF16, 2 * kInterDim, uint32_t(e_loc)),
            t3(act_f8_addr, DType::U8, kInterDim, kMtpTopK, UG),
            t3(act_sc_addr, DType::F32, 32u, kMtpTopK, UG),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_f8_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[9] = {
            t3(act_f8_addr, DType::U8, kInterDim, kMtpTopK, UG),
            t3(act_sc_addr, DType::F32, 32u, kMtpTopK, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(expert_w_->addr(mp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(mp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, uint32_t(e_loc)),
            t2(mtp_w2_c_code_addr_[m], DType::U8, kDim, uint32_t(e_loc)),
            t2(mtp_w2_c_scale_addr_[m], DType::BF16, kDim, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kMtpTopK, UG),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_f8_dn, t_dn, {}, 24u);
    } else {
        DirectTpcTensor t_up[7] = {
            t2(x_in_addr, DType::BF16, kDim, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kMtpTopK, UG),
            t3(expert_w_->addr(mp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(mp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, kMtpTopK, UG),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[6] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kMtpTopK, UG),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(expert_w_->addr(mp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(mp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kMtpTopK, UG),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_dn, t_dn, {}, 24u);
    }

    DirectTpcTensor t_rd[3] = {
        t3(sc_.y_moe_grp, DType::BF16, kDim, kMtpTopK, UG),
        t2(sc_.idx_local, DType::I32, kMtpTopK, UG),
        t2(y_out_addr, DType::BF16, kDim, UG),
    };
    const uint32_t s_rd[1] = {0u};
    sob.add_tpc(pl, k_.moe_reduce, t_rd, s_rd, 20u * UG, /*is_final=*/true);
}

void Dsv41Engine::emit_mtp_layer_shared_up(DirectPlan& pl, int m, int T_loc) {
    const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
    TiledDraftMme s13[3];
    const int n_s13 = use_tp4_dense_
        ? build_tiled_draft_mme_list(T_loc, mme_sh13_tp4_t5_, mme_sh13_tp4_t12_, mme_sh13_tp4_t24_,
                                     mme_sh13_tp4_t40_, mme_sh13_tp4_t80_, &mme_p_sh13_tp4_256_, s13)
        : build_tiled_draft_mme_list(T_loc, mme_sh13_t5_, mme_sh13_t12_, mme_sh13_t24_,
                                     mme_sh13_t40_, mme_sh13_t80_, &mme_p_sh13_256_, s13);
    SobTracker sob;
    emit_tiled_draft_mme_into(sob, pl, s13, n_s13, sc_.x_norm, bf16_mtp_sh13_addr_[m], sc_.sh_y,
                              uint64_t(kDim) * 2ull, uint64_t(Sh_w13) * 2ull, -1, 0u, -1);
}

uint32_t Dsv41Engine::emit_mtp_layer_shared_up_gather(DirectPlan& pl, int m, int T_loc) {
    const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
    TiledDraftMme s13[3];
    const int n_s13 = use_tp4_dense_
        ? build_tiled_draft_mme_list(T_loc, mme_sh13_tp4_t5_, mme_sh13_tp4_t12_, mme_sh13_tp4_t24_,
                                     mme_sh13_tp4_t40_, mme_sh13_tp4_t80_, &mme_p_sh13_tp4_256_, s13)
        : build_tiled_draft_mme_list(T_loc, mme_sh13_t5_, mme_sh13_t12_, mme_sh13_t24_,
                                     mme_sh13_t40_, mme_sh13_t80_, &mme_p_sh13_256_, s13);
    SobTracker sob;
    return emit_tiled_draft_mme_into(sob, pl, s13, n_s13, sc_.x_norm, bf16_mtp_sh13_addr_[m], sc_.sh_y,
                                     uint64_t(kDim) * 2ull, uint64_t(Sh_w13) * 2ull, -1, 0u, /*sig_sob=*/-2);
}

void Dsv41Engine::emit_mtp_layer_shared_dn(DirectPlan& pl, int m, int T_loc, uint64_t y_dst_override) {
    const std::string mp = "mtp" + std::to_string(m);
    const uint32_t UT = uint32_t(T_loc);
    const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
    const uint32_t Sh_in = uint32_t(tp4_sh_inter());
    const uint64_t y_dst = y_dst_override ? y_dst_override : sc_.y_moe_part;
    TiledDraftMme s2[3];
    const int n_s2 = use_tp4_dense_
        ? build_tiled_draft_mme_list(T_loc, mme_sh2_tp4_t5_, mme_sh2_tp4_t12_, mme_sh2_tp4_t24_,
                                     mme_sh2_tp4_t40_, mme_sh2_tp4_t80_, &mme_p_sh2_tp4_256_, s2)
        : build_tiled_draft_mme_list(T_loc, mme_sh2_t5_, mme_sh2_t12_, mme_sh2_t24_,
                                     mme_sh2_t40_, mme_sh2_t80_, &mme_p_sh2_256_, s2);
    SobTracker sob;
    auto emit_wob_add = [&]() {
        DirectTpcTensor t_wr[4] = {
            t2(sc_.s_out, DType::BF16, kDim, UT),
            t1(shared_w_->addr(mp + ".ffn_norm"), DType::F32, kDim),
            t2(sc_.sh_act_scale, DType::F32, 64u, UT),
            t2(y_dst, DType::BF16, kDim, UT),
        };
        const uint32_t s_wr[1] = {4u};
        sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u * UT, /*is_final=*/true);
    };
    DirectTpcTensor t_sw[2] = {
        t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
        t2(sc_.sh_act, DType::BF16, Sh_in, UT),
    };
    const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
    sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
    const int s_sh2 = use_tp4_dense_ ? sob.next_sob++ : -1;
    const uint32_t c_sh2 = emit_tiled_draft_mme_into(sob, pl, s2, n_s2, sc_.sh_act, bf16_mtp_sh2_addr_[m], sc_.s_out,
                                                     uint64_t(Sh_in) * 2ull, uint64_t(kDim) * 2ull,
                                                     sob.last_sob, sob.last_credits, s_sh2);
    if (use_tp4_dense_) {
        sob.last_sob = s_sh2;
        sob.last_credits = c_sh2;
        emit_wob_add();
    }
}

void Dsv41Engine::emit_mtp_layer_shared(DirectPlan& pl, int m, int T_loc, bool skip_sh13, uint64_t y_dst_override) {
    const std::string mp = "mtp" + std::to_string(m);
    const uint32_t UT = uint32_t(T_loc);
    const uint32_t tb4 = uint32_t((T_loc + 3) / 4);
    const uint32_t Sh_w13 = uint32_t(tp4_sh_w13_dim());
    const uint32_t Sh_in = uint32_t(tp4_sh_inter());
    const uint64_t y_dst = y_dst_override ? y_dst_override : sc_.y_moe_part;
    SobTracker sob;
    auto emit_wob_add = [&]() {
        DirectTpcTensor t_wr[4] = {
            t2(sc_.s_out, DType::BF16, kDim, UT),
            t1(shared_w_->addr(mp + ".ffn_norm"), DType::F32, kDim),
            t2(sc_.sh_act_scale, DType::F32, 64u, UT),
            t2(y_dst, DType::BF16, kDim, UT),
        };
        const uint32_t s_wr[1] = {4u};
        sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u * UT, /*is_final=*/true);
    };

    if (use_hbm_bf16_dense_) {
        TiledDraftMme s13[3], s2[3];
        const int n_s13 = use_tp4_dense_
            ? build_tiled_draft_mme_list(T_loc, mme_sh13_tp4_t5_, mme_sh13_tp4_t12_, mme_sh13_tp4_t24_,
                                         mme_sh13_tp4_t40_, mme_sh13_tp4_t80_, &mme_p_sh13_tp4_256_, s13)
            : build_tiled_draft_mme_list(T_loc, mme_sh13_t5_, mme_sh13_t12_, mme_sh13_t24_,
                                         mme_sh13_t40_, mme_sh13_t80_, &mme_p_sh13_256_, s13);
        const int n_s2 = use_tp4_dense_
            ? build_tiled_draft_mme_list(T_loc, mme_sh2_tp4_t5_, mme_sh2_tp4_t12_, mme_sh2_tp4_t24_,
                                         mme_sh2_tp4_t40_, mme_sh2_tp4_t80_, &mme_p_sh2_tp4_256_, s2)
            : build_tiled_draft_mme_list(T_loc, mme_sh2_t5_, mme_sh2_t12_, mme_sh2_t24_,
                                         mme_sh2_t40_, mme_sh2_t80_, &mme_p_sh2_256_, s2);
        if (!skip_sh13) {
            const int s_sh13 = sob.next_sob++;
            const uint32_t c_sh13 = emit_tiled_draft_mme_into(sob, pl, s13, n_s13, sc_.x_norm, bf16_mtp_sh13_addr_[m], sc_.sh_y,
                                                              uint64_t(kDim) * 2ull, uint64_t(Sh_w13) * 2ull,
                                                              sob.last_sob, sob.last_credits, s_sh13);
            sob.last_sob = s_sh13;
            sob.last_credits = c_sh13;
        }
        DirectTpcTensor t_sw[2] = {
            t2(sc_.sh_y, DType::BF16, Sh_w13, UT),
            t2(sc_.sh_act, DType::BF16, Sh_in, UT),
        };
        const uint32_t s_sw[2] = {0u, f32_bits(kSwigluLimit)};
        sob.add_tpc(pl, k_.bf16_swiglu, t_sw, s_sw, (Sh_in / 128u) * UT);
        const int s_sh2 = use_tp4_dense_ ? sob.next_sob++ : -1;
        const uint32_t c_sh2 = emit_tiled_draft_mme_into(sob, pl, s2, n_s2, sc_.sh_act, bf16_mtp_sh2_addr_[m], sc_.s_out,
                                                         uint64_t(Sh_in) * 2ull, uint64_t(kDim) * 2ull,
                                                         sob.last_sob, sob.last_credits, s_sh2);
        if (use_tp4_dense_) {
            sob.last_sob = s_sh2;
            sob.last_credits = c_sh2;
            emit_wob_add();
        }
        return;
    }

    DirectTpcTensor t_sw13[4] = {
        t2(sc_.x_norm, DType::BF16, kDim, UT),
        t2(shared_w_->addr(mp + ".shared.w13.w"), DType::U8, Sh_w13, kDim),
        t2(shared_w_->addr(mp + ".shared.w13.s"), DType::U8, Sh_w13, kDim / 32),
        t2(sc_.sh_act, DType::BF16, Sh_in, UT),
    };
    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    sob.add_tpc(pl, k_.mxfp8_swiglu_b, t_sw13, s_lim, (Sh_in / 128u) * tb4);

    DirectTpcTensor t_sw2[4] = {
        t3(sc_.sh_act, DType::BF16, Sh_in, 1, UT),
        t3(shared_w_->addr(mp + ".shared.w2.w"), DType::U8, kDim, Sh_in, 1),
        t3(shared_w_->addr(mp + ".shared.w2.s"), DType::U8, kDim, Sh_in / 32, 1),
        t3(sc_.s_out, DType::BF16, kDim, 1, UT),
    };
    sob.add_tpc(pl, k_.mxfp8_gemm_b, t_sw2, {}, 20u * tb4, /*is_final=*/!use_tp4_dense_);
    if (use_tp4_dense_) emit_wob_add();
}

// =================================================================================================
// Commit Plan Emitter: Ratio-2 Compressor Rollback (L2/L8/L14) || main_proj -> MTP Context KV Insert
// =================================================================================================

void Dsv41Engine::emit_commit_plan(DirectPlan& pl, int B_local, bool single_slot_c1, int k_ver_override) {
    const int k_ver = (k_ver_override > 0) ? k_ver_override : k_fold_for_batch(B_local);
    const int T = k_ver * B_local;  // 6, 12, 24, 48, 96, 128
    const uint32_t UB = uint32_t(B_local);
    const uint32_t UT = uint32_t(T);
    const uint32_t tb4 = uint32_t((T + 3) / 4);
    const uint32_t qm_win = cfg_.kv_quant_sim ? 1u : 0u;
    const uint32_t s_eps[1] = {f32_bits(kNormEps)};
    const uint32_t s_rp[3] = {0u, 1u, 0u};
    const bool use_c1_bufs = single_slot_c1 && use_c1_chain_commit_;
    const uint64_t pos_a  = use_c1_bufs ? sc_.commit_pos_buf      : sc_.pos_buf;
    const uint64_t npos_a = use_c1_bufs ? sc_.commit_next_pos_buf : sc_.next_pos_buf;
    const uint64_t comm_a = use_c1_bufs ? sc_.commit_cnt_buf      : sc_.committed_buf;

    SobTracker sob;

    // Phase 5 DFly2-B6 commit: ONLY 3x ratio-2 compressor rollback || 1x dfly_save_state (~20 us vs ~450 us DSpark!)
    if (dfly2_enabled_) {
        const uint32_t s_kv[2] = {uint32_t(k_ver), kSlotFoldLegacy};
        for (int s = 0; s < 3; ++s) {
            DirectTpcTensor t_rb[6] = {
                t2(sc_.comp_ckv_save[s], DType::F32, kHeadDim, UT),
                t2(use_comp_pair_ ? (sc_.comp_ckv_save[s] + uint64_t(kHeadDim) * 4ull) : sc_.comp_csc_save[s], DType::F32, kHeadDim, UT),
                t3(kv_.comp_kv_state_addr[s], DType::F32, kHeadDim, 2, UB),
                t3(kv_.comp_sc_state_addr[s], DType::F32, kHeadDim, 2, UB),
                t1(npos_a, DType::I32, UB),
                t1(comm_a, DType::I32, UB),
            };
            if (use_comp_pair_) {
                t_rb[0].strides[1] = 2u * uint32_t(kHeadDim);
                t_rb[1].strides[1] = 2u * uint32_t(kHeadDim);
            }
            pl.add_tpc_grid(k_.comp_rollback, t_rb, s_kv, {UB, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        }
        const uint32_t max_sl = uint32_t(std::max(8, cfg_.max_slots));
        DirectTpcTensor t_sv[5] = {
            t2(sc_.h_norm, DType::BF16, kDim, UT),
            t2(sc_.dfly_prev_h, DType::BF16, kDim, max_sl),
            t3(sc_.dfly_tmp_cidx, DType::I32, kIdxTopK, UT, 3),
            t3(sc_.dfly_c_idxs, DType::I32, kIdxTopK, max_sl, 3),
            t1(comm_a, DType::I32, UB),
        };
        const uint32_t s_sv[3] = {0u, 1u, 0u};
        pl.add_tpc_grid(k_.dfly_save_state, t_sv, s_sv, {40u * UB, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        return;
    }

    // Stage 1: 3x ratio-2 compressor rollback (TPC) || main_proj (Direct BF16 MME) -> single fan-in sob_s1!
    // Phase 4A W5a/W5b + Post-9 P10-B2 Constant-T folding: ALL B_local>=2 commit plans use KV-ABI v2 SRF tag 0.
    const bool fold_commit = !single_slot_c1 && (B_local >= 2) && !dfly2_enabled_;
    const uint32_t kv_slots = fold_commit ? uint32_t(kv_.max_slots) : UB;
    const uint32_t rb_slots = fold_commit ? std::max(kv_slots, std::min<uint32_t>(64u, UT)) : UB;
    const uint32_t fold_sf0 = fold_commit ? pack_slot_fold(k_ver, 0, 0) : kSlotFoldLegacy;
    const int st_rb[2] = {-1, fold_commit ? 0 : -1};
    const int st_kc[4] = {-1, -1, -1, fold_commit ? 0 : -1};
    const int sob_s1 = sob.next_sob++;
    uint32_t cred_s1 = 0;
    const uint32_t s_kv[2] = {uint32_t(k_ver), fold_sf0};
    for (int s = 0; s < 3; ++s) {
        DirectTpcTensor t_rb[6] = {
            t2(sc_.comp_ckv_save[s], DType::F32, kHeadDim, UT),
            t2(use_comp_pair_ ? (sc_.comp_ckv_save[s] + uint64_t(kHeadDim) * 4ull) : sc_.comp_csc_save[s], DType::F32, kHeadDim, UT),
            t3(kv_.comp_kv_state_addr[s], DType::F32, kHeadDim, 2, kv_slots),
            t3(kv_.comp_sc_state_addr[s], DType::F32, kHeadDim, 2, kv_slots),
            t1(npos_a, DType::I32, rb_slots),
            t1(comm_a, DType::I32, rb_slots),
        };
        if (use_comp_pair_) {
            t_rb[0].strides[1] = 2u * uint32_t(kHeadDim);
            t_rb[1].strides[1] = 2u * uint32_t(kHeadDim);
        }
        cred_s1 += sob.add_tpc_into(pl, k_.comp_rollback, t_rb, s_kv, fold_commit ? 24u : UB, -1, 0, sob_s1, 24, {}, st_rb);
    }

    if (use_hbm_bf16_dense_) {
        if (T == 128) {
            // Phase 4A W5b (§0 #7): zero-overlap 3-slice mainproj t96(0..95) + t24(96..119) + t12(120..131);
            // sc_.main_hidden & sc_.main_x both allocate T_nonsp4 >= 256 rows -> 0 WAW hazard, 0 extra bytes!
            cred_s1 += sob.add_mme_into(pl, mme_mainproj_t96_, sc_.main_hidden, bf16_mtp_mainproj_addr_, sc_.main_x, -1, 0, sob_s1);
            cred_s1 += sob.add_mme_into(pl, mme_mainproj_t24_,
                                        sc_.main_hidden + 96ull * 15360ull * 2ull, bf16_mtp_mainproj_addr_,
                                        sc_.main_x + 96ull * kDim * 2ull, -1, 0, sob_s1);
            cred_s1 += sob.add_mme_into(pl, mme_mainproj_t12_,
                                        sc_.main_hidden + 120ull * 15360ull * 2ull, bf16_mtp_mainproj_addr_,
                                        sc_.main_x + 120ull * kDim * 2ull, -1, 0, sob_s1);
            pl.end_mme_stage();
        } else {
            const MmeTemplate& tmpl_mp = (T == 8)
                ? mme_mainproj_t12_
                : pick_verify_mme_checked(T, mme_mainproj_t6_, mme_mainproj_t12_, mme_mainproj_t24_, mme_mainproj_t48_, mme_mainproj_t96_);
            cred_s1 += sob.add_mme_into(pl, tmpl_mp, sc_.main_hidden, bf16_mtp_mainproj_addr_, sc_.main_x, -1, 0, sob_s1);
        }
    } else {
        DirectTpcTensor t_mp[4] = {
            t3(sc_.main_hidden, DType::BF16, 15360, 1, UT),
            t3(shared_w_->addr("mtp0.main_proj.w"), DType::U8, kDim, 15360, 1),
            t3(shared_w_->addr("mtp0.main_proj.s"), DType::U8, kDim, 15360 / 32, 1),
            t3(sc_.main_x, DType::BF16, kDim, 1, UT),
        };
        cred_s1 += sob.add_tpc_into(pl, k_.mxfp8_gemm_b, t_mp, {}, uint32_t(kDim / 256) * tb4, -1, 0, sob_s1);
    }
    sob.last_sob = sob_s1;
    sob.last_credits = cred_s1;

    // Stage 2: mtp0.main_norm
    DirectTpcTensor t_mn[3] = {
        t2(sc_.main_x, DType::BF16, kDim, UT),
        t1(shared_w_->addr("mtp0.main_norm"), DType::BF16, kDim),
        t2(sc_.main_x, DType::BF16, kDim, UT),
    };
    sob.add_tpc(pl, k_.rmsnorm, t_mn, s_eps, UT);

    // Stage 3: For m = 0, 1, 2: mtp[m].wkv (Direct BF16 MME!) -> kv_norm -> rope_64 (skips pos<0!) -> kv_commit (skips pos<0!)
    // When sc_.kv_cur has room for 3*T slices (T<=42 for default 128-row sc_.kv_cur; >=128 always holds for C1 T=6 and B=2/4),
    // use 3 disjoint sc_.kv_cur slices so all 3 wkv issue back-to-back on MME overlapped with per-slot TPC chains!
    const int kv_cur_cap_t = std::max<int>({128, cfg_.max_prefill_tokens, pf_macro_T_, cap_verify_tokens(cfg_.max_slots)});
    const int kv_slice_t = (T == 8) ? 12 : T;  // mme_wkv_t12_ writes 12 rows when T==8 -> keep 3 slices disjoint!
    if (3 * kv_slice_t <= kv_cur_cap_t) {
        const uint64_t kv_slice_bytes = uint64_t(kv_slice_t) * uint64_t(kHeadDim) * 2ull;
        const int sob_main_done = sob.last_sob;
        const uint32_t cred_main_done = sob.last_credits;
        int sob_kv[3] = {-1, -1, -1};
        uint32_t cred_kv[3] = {0u, 0u, 0u};
        for (int m = 0; m < 3; ++m) {
            const std::string mp = "mtp" + std::to_string(m);
            const uint64_t kv_cur_m = sc_.kv_cur + uint64_t(m) * kv_slice_bytes;
            sob_kv[m] = sob.next_sob++;
            if (use_hbm_bf16_dense_) {
                const MmeTemplate& tmpl_kv = (T == 8)
                    ? mme_wkv_t12_
                    : pick_verify_mme_checked(T, mme_wkv_t6_, mme_wkv_t12_, mme_wkv_t24_, mme_wkv_t48_, mme_wkv_t96_, mme_p_wkv_128_);
                cred_kv[m] = sob.add_mme_into(pl, tmpl_kv, sc_.main_x, bf16_mtp_wkv_addr_[m], kv_cur_m,
                                              (m == 0) ? sob_main_done : -1, (m == 0) ? cred_main_done : 0u, sob_kv[m]);
            } else {
                DirectTpcTensor t_kv[4] = {
                    t3(sc_.main_x, DType::BF16, kDim, 1, UT),
                    t3(shared_w_->addr(mp + ".attn.wkv.w"), DType::U8, kHeadDim, kDim, 1),
                    t3(shared_w_->addr(mp + ".attn.wkv.s"), DType::U8, kHeadDim, kDim / 32, 1),
                    t3(kv_cur_m, DType::BF16, kHeadDim, 1, UT),
                };
                cred_kv[m] = sob.add_tpc_into(pl, k_.mxfp8_gemm_b, t_kv, {}, 2u * tb4,
                                              sob_main_done, cred_main_done, sob_kv[m]);
            }
        }
        if (use_hbm_bf16_dense_) pl.end_mme_stage();
        uint32_t prev_kc_cred = 0u;
        for (int m = 0; m < 3; ++m) {
            const std::string mp = "mtp" + std::to_string(m);
            const uint64_t kv_cur_m = sc_.kv_cur + uint64_t(m) * kv_slice_bytes;
            const int sob_kn = sob.next_sob++;
            DirectTpcTensor t_kn[3] = {
                t2(kv_cur_m, DType::BF16, kHeadDim, UT),
                t1(shared_w_->addr(mp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                t2(kv_cur_m, DType::BF16, kHeadDim, UT),
            };
            const uint32_t cred_kn = sob.add_tpc_into(pl, k_.rmsnorm, t_kn, s_eps, UT,
                                                      sob_kv[m], cred_kv[m] + prev_kc_cred, sob_kn);

            const int sob_rp = sob.next_sob++;
            DirectTpcTensor t_rp[4] = {
                t3(kv_cur_m, DType::BF16, kHeadDim, 1, UT),
                rope_tensor(rope_.cos_win->address(), rope_, 0x3f800000u),
                rope_tensor(rope_.sin_win->address(), rope_),
                t1(pos_a, DType::I32, UT),
            };
            const uint32_t cred_rp = sob.add_tpc_into(pl, k_.rope_64, t_rp, s_rp, UT, sob_kn, cred_kn, sob_rp);

            DirectTpcTensor t_kc[3] = {
                t2(kv_cur_m, DType::BF16, kHeadDim, UT),
                t3(kv_.mtp_win_kv_addr[m], DType::BF16, kHeadDim, kWinCap, kv_slots),
                t1(pos_a, DType::I32, UT),
            };
            const uint32_t s_kc[4] = {qm_win, uint32_t(kWinCap), 0u, fold_sf0};
            const int kc_ssob = (m + 1 < 3) ? sob_kv[m + 1] : -1;
            prev_kc_cred = sob.add_tpc_into(pl, k_.kv_commit, t_kc, s_kc, UT, sob_rp, cred_rp, kc_ssob, 24, {}, st_kc);
        }
        return;
    }

    for (int m = 0; m < 3; ++m) {
        const std::string mp = "mtp" + std::to_string(m);
        if (use_hbm_bf16_dense_) {
            const MmeTemplate& tmpl_kv = (T == 8)
                ? mme_wkv_t12_
                : pick_verify_mme_checked(T, mme_wkv_t6_, mme_wkv_t12_, mme_wkv_t24_, mme_wkv_t48_, mme_wkv_t96_, mme_p_wkv_128_);
            sob.add_mme(pl, tmpl_kv, sc_.main_x, bf16_mtp_wkv_addr_[m], sc_.kv_cur);
        } else {
            DirectTpcTensor t_kv[4] = {
                t3(sc_.main_x, DType::BF16, kDim, 1, UT),
                t3(shared_w_->addr(mp + ".attn.wkv.w"), DType::U8, kHeadDim, kDim, 1),
                t3(shared_w_->addr(mp + ".attn.wkv.s"), DType::U8, kHeadDim, kDim / 32, 1),
                t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
            };
            sob.add_tpc(pl, k_.mxfp8_gemm_b, t_kv, {}, 2u * tb4);
        }

        DirectTpcTensor t_kn[3] = {
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            t1(shared_w_->addr(mp + ".attn.kv_norm"), DType::BF16, kHeadDim),
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
        };
        sob.add_tpc(pl, k_.rmsnorm, t_kn, s_eps, UT);

        DirectTpcTensor t_rp[4] = {
            t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
            rope_tensor(rope_.cos_win->address(), rope_, 0x3f800000u),
            rope_tensor(rope_.sin_win->address(), rope_),
            t1(pos_a, DType::I32, UT),
        };
        sob.add_tpc(pl, k_.rope_64, t_rp, s_rp, UT);

        DirectTpcTensor t_kc[3] = {
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            t3(kv_.mtp_win_kv_addr[m], DType::BF16, kHeadDim, kWinCap, kv_slots),
            t1(pos_a, DType::I32, UT),
        };
        const uint32_t s_kc[4] = {qm_win, uint32_t(kWinCap), 0u, fold_sf0};
        sob.add_tpc(pl, k_.kv_commit, t_kc, s_kc, UT, /*is_final=*/(m == 2), -2, 0, 24, {}, st_kc);
    }
}

// =================================================================================================
// Plan Preparation: C1 & DPxEP Multi-Stream Buckets (B_local in {1, 2, 4, 8})
// =================================================================================================


}  // namespace g2m
