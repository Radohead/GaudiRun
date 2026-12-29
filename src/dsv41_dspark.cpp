#include "dsv41_internal.hpp"

namespace g2m {
using namespace dsv41_detail;

void Dsv41Engine::load_dspark_templates() {
    auto ld = [&](const char* name) {
        return MmeTemplate::load_dir(cfg_.mme_desc_dir + "/" + name + "/mme_debug");
    };
    auto ld_opt = [&](const char* name, MmeTemplate& dst) {
        const std::string dir = cfg_.mme_desc_dir + "/" + name + "/mme_debug";
        if (std::filesystem::exists(dir)) dst = MmeTemplate::load_dir(dir);
    };
    mme_lmhead_t5_  = ld("d_lmhead_t5");
    mme_lmhead_t6_  = ld("d_lmhead_t6");
    mme_lmhead_t12_ = ld("d_lmhead_t12");
    mme_lmhead_t24_ = ld("d_lmhead_t24");
    mme_lmhead_t40_ = ld("d_lmhead_t40");
    mme_lmhead_t48_ = ld("d_lmhead_t48");
    ld_opt("d_lmhead_t80", mme_lmhead_t80_);
    ld_opt("d_lmhead_t96", mme_lmhead_t96_);

    mme_markov_t1_ = ld("d_markov_t1");
    mme_markov_t2_ = ld("d_markov_t2");
    mme_markov_t4_ = ld("d_markov_t4");
    mme_markov_t8_ = ld("d_markov_t8");
    ld_opt("d_markov_t16", mme_markov_t16_);

    mme_gate_t6_   = ld("d_gate_t6");
    mme_gate_t48_  = ld("d_gate_t48");
    mme_gate_t96_  = ld("d_gate_t96");
    mme_gate_t192_ = ld("d_gate_t192");
    mme_gate_t384_ = ld("d_gate_t384");

    mme_mtpgate_t5_   = ld("d_mtpgate_t5");
    mme_mtpgate_t40_  = ld("d_mtpgate_t40");
    mme_mtpgate_t80_  = ld("d_mtpgate_t80");
    mme_mtpgate_t160_ = ld("d_mtpgate_t160");
    mme_mtpgate_t320_ = ld("d_mtpgate_t320");

    if (use_hbm_bf16_dense_) {
        mme_wqb_t5_  = ld("d_wqb_full_t5");
        mme_wqb_t6_  = ld("d_wqb_full_t6");
        mme_wqb_t12_ = ld("d_wqb_full_t12");
        mme_wqb_t24_ = ld("d_wqb_full_t24");
        mme_wqb_t40_ = ld("d_wqb_full_t40");
        mme_wqb_t48_ = ld("d_wqb_full_t48");
        ld_opt("d_wqb_full_t80", mme_wqb_t80_);
        ld_opt("d_wqb_full_t96", mme_wqb_t96_);

        mme_woa_t5_  = ld("d_woa_t5");
        mme_woa_t6_  = ld("d_woa_t6");
        mme_woa_t12_ = ld("d_woa_t12");
        mme_woa_t24_ = ld("d_woa_t24");
        mme_woa_t40_ = ld("d_woa_t40");
        mme_woa_t48_ = ld("d_woa_t48");
        ld_opt("d_woa_t80", mme_woa_t80_);
        ld_opt("d_woa_t96", mme_woa_t96_);
        mme_woa_s8_t5_  = mme_woa_t5_.with_cout_row_stride_mult(tp4_woa_grps());
        mme_woa_s8_t6_  = mme_woa_t6_.with_cout_row_stride_mult(tp4_woa_grps());
        mme_woa_s8_t12_ = mme_woa_t12_.with_cout_row_stride_mult(tp4_woa_grps());
        mme_woa_s8_t24_ = mme_woa_t24_.with_cout_row_stride_mult(tp4_woa_grps());
        mme_woa_s8_t40_ = mme_woa_t40_.with_cout_row_stride_mult(tp4_woa_grps());
        mme_woa_s8_t48_ = mme_woa_t48_.with_cout_row_stride_mult(tp4_woa_grps());
        if (mme_woa_t80_.signal_count > 0) mme_woa_s8_t80_ = mme_woa_t80_.with_cout_row_stride_mult(tp4_woa_grps());
        if (mme_woa_t96_.signal_count > 0) mme_woa_s8_t96_ = mme_woa_t96_.with_cout_row_stride_mult(tp4_woa_grps());

        mme_wob_t5_  = ld("d_wob_full_t5");
        mme_wob_t6_  = ld("d_wob_full_t6");
        mme_wob_t12_ = ld("d_wob_full_t12");
        mme_wob_t24_ = ld("d_wob_full_t24");
        mme_wob_t40_ = ld("d_wob_full_t40");
        mme_wob_t48_ = ld("d_wob_full_t48");
        ld_opt("d_wob_full_t80", mme_wob_t80_);
        ld_opt("d_wob_full_t96", mme_wob_t96_);

        mme_sh13_t5_  = ld("d_sh13_full_t5");
        mme_sh13_t6_  = ld("d_sh13_full_t6");
        mme_sh13_t12_ = ld("d_sh13_full_t12");
        mme_sh13_t24_ = ld("d_sh13_full_t24");
        mme_sh13_t40_ = ld("d_sh13_full_t40");
        mme_sh13_t48_ = ld("d_sh13_full_t48");
        ld_opt("d_sh13_full_t80", mme_sh13_t80_);
        ld_opt("d_sh13_full_t96", mme_sh13_t96_);

        mme_sh2_t5_  = ld("d_sh2_t5");
        mme_sh2_t6_  = ld("d_sh2_t6");
        mme_sh2_t12_ = ld("d_sh2_t12");
        mme_sh2_t24_ = ld("d_sh2_t24");
        mme_sh2_t40_ = ld("d_sh2_t40");
        mme_sh2_t48_ = ld("d_sh2_t48");
        ld_opt("d_sh2_t80", mme_sh2_t80_);
        ld_opt("d_sh2_t96", mme_sh2_t96_);

        mme_comp_t6_  = ld("d_comp_t6");
        mme_comp_t12_ = ld("d_comp_t12");
        mme_comp_t24_ = ld("d_comp_t24");
        mme_comp_t48_ = ld("d_comp_t48");
        ld_opt("d_comp_t96", mme_comp_t96_);
        mme_comp_bf16_t6_  = ld("d_comp_bf16_t6");
        mme_comp_bf16_t12_ = ld("d_comp_bf16_t12");
        mme_comp_bf16_t24_ = ld("d_comp_bf16_t24");
        mme_comp_bf16_t48_ = ld("d_comp_bf16_t48");
        ld_opt("d_comp_bf16_t96", mme_comp_bf16_t96_);

        mme_mainproj_t6_  = ld("d_mainproj_t6");
        mme_mainproj_t12_ = ld("d_mainproj_t12");
        mme_mainproj_t24_ = ld("d_mainproj_t24");
        mme_mainproj_t48_ = ld("d_mainproj_t48");
        ld_opt("d_mainproj_t96", mme_mainproj_t96_);

        mme_wqa_t5_  = ld("d_wqa_t5");
        mme_wqa_t6_  = ld("d_wqa_t6");
        mme_wqa_t12_ = ld("d_wqa_t12");
        mme_wqa_t24_ = ld("d_wqa_t24");
        mme_wqa_t40_ = ld("d_wqa_t40");
        mme_wqa_t48_ = ld("d_wqa_t48");
        ld_opt("d_wqa_t80", mme_wqa_t80_);
        ld_opt("d_wqa_t96", mme_wqa_t96_);

        mme_wkv_t5_  = ld("d_wkv_t5");
        mme_wkv_t6_  = ld("d_wkv_t6");
        mme_wkv_t12_ = ld("d_wkv_t12");
        mme_wkv_t24_ = ld("d_wkv_t24");
        mme_wkv_t40_ = ld("d_wkv_t40");
        mme_wkv_t48_ = ld("d_wkv_t48");
        ld_opt("d_wkv_t80", mme_wkv_t80_);
        ld_opt("d_wkv_t96", mme_wkv_t96_);

        mme_engwkv_t6_  = ld("d_engwkv_t6");
        mme_engwkv_t12_ = ld("d_engwkv_t12");
        mme_engwkv_t24_ = ld("d_engwkv_t24");
        mme_engwkv_t48_ = ld("d_engwkv_t48");
        ld_opt("d_engwkv_t96", mme_engwkv_t96_);

        mme_idxqb_t6_  = ld("d_idxqb_t6");
        mme_idxqb_t12_ = ld("d_idxqb_t12");
        mme_idxqb_t24_ = ld("d_idxqb_t24");
        mme_idxqb_t48_ = ld("d_idxqb_t48");
        ld_opt("d_idxqb_t96", mme_idxqb_t96_);

        mme_hcmix_t5_  = ld("d_hcmix_t5");
        mme_hcmix_t6_  = ld("d_hcmix_t6");
        mme_hcmix_t12_ = ld("d_hcmix_t12");
        mme_hcmix_t24_ = ld("d_hcmix_t24");
        mme_hcmix_t40_ = ld("d_hcmix_t40");
        mme_hcmix_t48_ = ld("d_hcmix_t48");
        ld_opt("d_hcmix_t80", mme_hcmix_t80_);
        ld_opt("d_hcmix_t96", mme_hcmix_t96_);
    }
    mme_att_qk_384_256_ = ld("d_att_qk_384_256");
    mme_att_pv_384_256_ = ld("d_att_pv_384_256");
    mme_att_qk_384_640_ = ld("d_att_qk_384_640");
    mme_att_pv_384_640_ = ld("d_att_pv_384_640");
    mme_att_qk_64_640_  = ld("d_att_qk_64_640");
    mme_att_pv_64_640_  = ld("d_att_pv_64_640");
    mme_att_qk_320_256_ = ld("d_att_qk_320_256");
    mme_att_pv_320_256_ = ld("d_att_pv_320_256");
    if (use_hbm_fp8_moe_ || use_sram_fp8_moe_ || use_draft_fp8_moe_) {
        mme_moe13_fp8_t16_  = ld("d_moe13_fp8_t16");
        mme_moe2_fp8_t16_   = ld("d_moe2_fp8_t16");
        mme_moe13_fp8_t128_ = ld("d_moe13_fp8_t128");
        mme_moe2_fp8_t128_  = ld("d_moe2_fp8_t128");
        mme_moe13_fp8_t256_ = ld("d_moe13_fp8_t256");
        mme_moe2_fp8_t256_  = ld("d_moe2_fp8_t256");
    }
    if (use_tp4_dense_) {
        ld_opt("d_wqb_tp4_t5",  mme_wqb_tp4_t5_);  ld_opt("d_wqb_tp4_t6",  mme_wqb_tp4_t6_);
        ld_opt("d_wqb_tp4_t12", mme_wqb_tp4_t12_); ld_opt("d_wqb_tp4_t24", mme_wqb_tp4_t24_);
        ld_opt("d_wqb_tp4_t40", mme_wqb_tp4_t40_); ld_opt("d_wqb_tp4_t48", mme_wqb_tp4_t48_);
        ld_opt("d_wqb_tp4_t80", mme_wqb_tp4_t80_); ld_opt("d_wqb_tp4_t96", mme_wqb_tp4_t96_);
        ld_opt("d_wob_tp4_t5",  mme_wob_tp4_t5_);  ld_opt("d_wob_tp4_t6",  mme_wob_tp4_t6_);
        ld_opt("d_wob_tp4_t12", mme_wob_tp4_t12_); ld_opt("d_wob_tp4_t24", mme_wob_tp4_t24_);
        ld_opt("d_wob_tp4_t40", mme_wob_tp4_t40_); ld_opt("d_wob_tp4_t48", mme_wob_tp4_t48_);
        ld_opt("d_wob_tp4_t80", mme_wob_tp4_t80_); ld_opt("d_wob_tp4_t96", mme_wob_tp4_t96_);
        ld_opt("d_sh13_tp4_t5",  mme_sh13_tp4_t5_);  ld_opt("d_sh13_tp4_t6",  mme_sh13_tp4_t6_);
        ld_opt("d_sh13_tp4_t12", mme_sh13_tp4_t12_); ld_opt("d_sh13_tp4_t24", mme_sh13_tp4_t24_);
        ld_opt("d_sh13_tp4_t40", mme_sh13_tp4_t40_); ld_opt("d_sh13_tp4_t48", mme_sh13_tp4_t48_);
        ld_opt("d_sh13_tp4_t80", mme_sh13_tp4_t80_); ld_opt("d_sh13_tp4_t96", mme_sh13_tp4_t96_);
        ld_opt("d_sh2_tp4_t5",  mme_sh2_tp4_t5_);  ld_opt("d_sh2_tp4_t6",  mme_sh2_tp4_t6_);
        ld_opt("d_sh2_tp4_t12", mme_sh2_tp4_t12_); ld_opt("d_sh2_tp4_t24", mme_sh2_tp4_t24_);
        ld_opt("d_sh2_tp4_t40", mme_sh2_tp4_t40_); ld_opt("d_sh2_tp4_t48", mme_sh2_tp4_t48_);
        ld_opt("d_sh2_tp4_t80", mme_sh2_tp4_t80_); ld_opt("d_sh2_tp4_t96", mme_sh2_tp4_t96_);
        ld_opt("d_lmhead_tp4_t5",  mme_lmhead_tp4_t5_);  ld_opt("d_lmhead_tp4_t6",  mme_lmhead_tp4_t6_);
        ld_opt("d_lmhead_tp4_t12", mme_lmhead_tp4_t12_); ld_opt("d_lmhead_tp4_t24", mme_lmhead_tp4_t24_);
        ld_opt("d_lmhead_tp4_t40", mme_lmhead_tp4_t40_); ld_opt("d_lmhead_tp4_t48", mme_lmhead_tp4_t48_);
        ld_opt("d_lmhead_tp4_t80", mme_lmhead_tp4_t80_); ld_opt("d_lmhead_tp4_t96", mme_lmhead_tp4_t96_);
        ld_opt("d_lmhead_tp4_f8_t6",  mme_lmhead_tp4_f8_t6_);  ld_opt("d_lmhead_tp4_f8_t12", mme_lmhead_tp4_f8_t12_);
        ld_opt("d_lmhead_tp4_f8_t24", mme_lmhead_tp4_f8_t24_); ld_opt("d_lmhead_tp4_f8_t40", mme_lmhead_tp4_f8_t40_);
        ld_opt("d_lmhead_tp4_f8_t48", mme_lmhead_tp4_f8_t48_); ld_opt("d_lmhead_tp4_f8_t80", mme_lmhead_tp4_f8_t80_);
        ld_opt("d_lmhead_tp4_f8_t96", mme_lmhead_tp4_f8_t96_);
        ld_opt("d_markov_tp4_t1", mme_markov_tp4_t1_); ld_opt("d_markov_tp4_t2", mme_markov_tp4_t2_);
        ld_opt("d_markov_tp4_t4", mme_markov_tp4_t4_); ld_opt("d_markov_tp4_t8", mme_markov_tp4_t8_);
        ld_opt("d_markov_tp4_t16", mme_markov_tp4_t16_);
        ld_opt("d_att_qk_80_256", mme_att_qk_80_256_); ld_opt("d_att_pv_80_256", mme_att_pv_80_256_);
        ld_opt("d_att_qk_96_256", mme_att_qk_96_256_); ld_opt("d_att_pv_96_256", mme_att_pv_96_256_);
        ld_opt("d_att_qk_96_640", mme_att_qk_96_640_); ld_opt("d_att_pv_96_640", mme_att_pv_96_640_);
    }
}

void Dsv41Engine::dspark_seed_prefill_context(int kv_slot, int T) {
    if (!dspark_enabled_ || T <= 0) return;
    const int tail = std::min(T, kWinCap);
    const int t_off = T - tail;
    dspark_seed_prefill_context_range(kv_slot, t_off, tail);
}

void Dsv41Engine::dspark_seed_prefill_context_range(int kv_slot, int t_off, int n_toks) {
    if (!dspark_enabled_ || n_toks <= 0) return;
    const int tail = std::min(n_toks, kWinCap);
    const int eff_off = t_off + (n_toks - tail);
    const uint32_t UT = uint32_t(tail);
    const uint32_t tb4 = uint32_t((tail + 3) / 4);
    const bool use_bm = (tail >= 2);
    const uint64_t gemm_k = use_bm ? k_.mxfp8_gemm_b : k_.mxfp8_gemv;
    const uint32_t gemm_m = use_bm ? tb4 : UT;
    const uint32_t qm_win = cfg_.kv_quant_sim ? 1u : 0u;
    const uint32_t s_eps[1] = {f32_bits(kNormEps)};
    const uint32_t s_rp[3] = {0u, 1u, 0u};

    DirectPlan pl(rt_);
    SobTracker sob;

    // 1. main_hidden[eff_off .. eff_off + tail - 1] -> main_x [5120, tail] via mtp0.main_proj + mtp0.main_norm
    const uint64_t mh_src = sc_.main_hidden + uint64_t(eff_off) * 15360ull * 2ull;
    if (dedup_shared_hbm_) {
        DirectTpcTensor t_mp[3] = {
            t3(mh_src, DType::BF16, 15360, 1, UT),
            t3(bf16_mtp_mainproj_addr_, DType::BF16, kDim, 15360, 1),
            t3(sc_.main_x, DType::BF16, kDim, 1, UT),
        };
        sob.add_tpc(pl, k_.bf16_col_gemm, t_mp, {}, uint32_t(kDim / 128) * tb4);
    } else {
        DirectTpcTensor t_mp[4] = {
            t3(mh_src, DType::BF16, 15360, 1, UT),
            t3(shared_w_->addr("mtp0.main_proj.w"), DType::U8, kDim, 15360, 1),
            t3(shared_w_->addr("mtp0.main_proj.s"), DType::U8, kDim, 15360 / 32, 1),
            t3(sc_.main_x, DType::BF16, kDim, 1, UT),
        };
        sob.add_tpc(pl, gemm_k, t_mp, {}, uint32_t(kDim / 256) * gemm_m);
    }

    DirectTpcTensor t_mn[3] = {
        t2(sc_.main_x, DType::BF16, kDim, UT),
        t1(shared_w_->addr("mtp0.main_norm"), DType::BF16, kDim),
        t2(sc_.main_x, DType::BF16, kDim, UT),
    };
    sob.add_tpc(pl, k_.rmsnorm, t_mn, s_eps, UT);

    // 2. For m = 0, 1, 2: mtp[m].wkv -> kv_norm -> rope_64 (pos_tail_buf = t_off) -> kv_commit into mtp_win_kv[m, kv_slot]
    for (int m = 0; m < 3; ++m) {
        const std::string mp = "mtp" + std::to_string(m);
        if (dedup_shared_hbm_) {
            DirectTpcTensor t_kv[3] = {
                t3(sc_.main_x, DType::BF16, kDim, 1, UT),
                t3(bf16_mtp_wkv_addr_[m], DType::BF16, kHeadDim, kDim, 1),
                t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
            };
            sob.add_tpc(pl, k_.bf16_col_gemm, t_kv, {}, uint32_t(kHeadDim / 128) * tb4);
        } else {
            DirectTpcTensor t_kv[4] = {
                t3(sc_.main_x, DType::BF16, kDim, 1, UT),
                t3(shared_w_->addr(mp + ".attn.wkv.w"), DType::U8, kHeadDim, kDim, 1),
                t3(shared_w_->addr(mp + ".attn.wkv.s"), DType::U8, kHeadDim, kDim / 32, 1),
                t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
            };
            sob.add_tpc(pl, gemm_k, t_kv, {}, 2u * gemm_m);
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
            t1(sc_.pos_tail_buf, DType::I32, 1),
        };
        sob.add_tpc(pl, k_.rope_64, t_rp, s_rp, UT);

        DirectTpcTensor t_kc[3] = {
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            t2(kv_.mtp_win_addr(m, kv_slot), DType::BF16, kHeadDim, kWinCap),
            t1(sc_.pos_tail_buf, DType::I32, 1),
        };
        const uint32_t s_kc[4] = {qm_win, uint32_t(kWinCap), 0u, kSlotFoldLegacy};
        sob.add_tpc(pl, k_.kv_commit, t_kc, s_kc, UT, /*is_final=*/(m == 2));
    }

    pl.prepare();
    pl.run();
}

// =================================================================================================
// Target Verify K=6 Plan Emitters (B_local in {1, 2, 4, 8} -> T_loc = 6*B_local in {6, 12, 24, 48})
// =================================================================================================

void Dsv41Engine::emit_verify_layer_pre(DirectPlan& pl, int l, int B_local, bool include_c1_moe, int ctx_bucket, int idx_split,
                                        bool pack_fp8_ag, bool include_c1_sram_prep, int c1_zb_mode,
                                        bool skip_pre_norm, bool single_slot_t12, bool use_solo_region,
                                        bool pre_db_patch, int k_ver_override, bool fuse_prev_post_moe,
                                        bool defer_hc_ffn) {
    if (cfg_.dsv41_mme_merge) pl.set_mme_merge(true);
    auto pt = [&](int tag) -> int { return pre_db_patch ? tag : -1; };
    const std::string lp = "l" + std::to_string(l);
    const int k_ver = (k_ver_override > 0) ? k_ver_override : (single_slot_t12 ? 12 : k_fold_for_batch(B_local));
    const int T = k_ver * B_local;  // 6, 8, 12, 24, 48, 96, 128
    const uint32_t UB = uint32_t(B_local);
    const uint32_t UT = uint32_t(T);
    const bool multi_tree_cap = !single_slot_t12 && !use_tp4_dense_ && cfg_.world_size == 8 &&
                                (B_local == 4 || B_local == 8);
    const uint32_t UPOS = (B_local == 1) ? 64u : (multi_tree_cap ? 256u : UT);
    // Phase 4A W5a/W5b + Post-9 P10-B2 Constant-T folding: cb=3 on ALL B>=2 buckets (T in {12,24,48,96,128})
    // uses KV-ABI v2 SRF tags (tag 0 = pack_slot_fold(K, sb, 0), tag w = pack_slot_fold(K, sb, w*W)) so any
    // dynamic K_phys in {1,2,3,4,6} reuses existing buckets at +0 B HBM & +0 B extra verify code_pool!
    const bool fold_bucket = !single_slot_t12 && (B_local >= 2) && (ctx_bucket >= 3);
    const uint32_t kv_slots = fold_bucket ? uint32_t(kv_.max_slots) : UB;
    const uint32_t fold_sf0 = fold_bucket ? pack_slot_fold(k_ver, 0, 0) : kSlotFoldLegacy;
    const int st_sf_pos2[3] = {-1, -1, fold_bucket ? 0 : -1};
    const int st_sf_pos3[4] = {-1, -1, -1, fold_bucket ? 0 : -1};
    const int st_sf_pos4[5] = {-1, -1, -1, -1, fold_bucket ? 0 : -1};
    const int st_sf_pos5[6] = {-1, -1, -1, -1, -1, fold_bucket ? 0 : -1};
    const bool solo_cmp = use_solo_region && kv_.has_solo_region() && (B_local == 1);
    const uint32_t tb4 = uint32_t((T + 3) / 4);
    const int ratio = Dsv41KvCache::compress_ratio(l);
    const int kv_src = Dsv41KvCache::kv_src_slot(l);
    const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
    const bool is_idx_src = Dsv41KvCache::is_index_source(l);
    const uint32_t qm_win = cfg_.kv_quant_sim ? 1u : 0u;
    const uint32_t qm_cmp = cfg_.kv_quant_sim ? 2u : 0u;
    const uint32_t qm_idx = cfg_.kv_quant_sim ? 3u : 0u;
    const uint64_t cos_addr = (ratio > 0) ? rope_.cos_cmp->address() : rope_.cos_win->address();
    const uint64_t sin_addr = (ratio > 0) ? rope_.sin_cmp->address() : rope_.sin_win->address();
    const bool use_mme_attn = (rt_.sram_usable() >= (45ull << 20));
    const bool use_mme_hcmix = use_hbm_bf16_dense_ && (T > (use_tp4_dense_ ? 128 : 24));
    // In ctx_bucket 0..2 (max_pos<=500), clen<=512 on ALL layers -> indexer_topk is trivially [0..clen-1]!
    // We STILL commit ik_new into idx_k_cache (exact state for >500 ctx!), but skip unused iq/iw/indexer_score!
    const bool run_idx_score = is_idx_src && (!use_mme_attn || ctx_bucket >= 3);

    auto pick_ver_mme = [&](const MmeTemplate& t6, const MmeTemplate& t12,
                            const MmeTemplate& t24, const MmeTemplate& t48,
                            const MmeTemplate& t96, const MmeTemplate& t128) -> const MmeTemplate& {
        if (T == 8) return t12;  // safe padded fallback for non-t8 BF16 dense ops (buffers >= 128 rows, TPC grid = 8)
        return pick_verify_mme_checked(T, t6, t12, t24, t48, t96, t128);
    };
    const int c1_1pass = (B_local == 1 && !single_slot_t12) ? c1_dense_1pass_ : 0;
    const bool c1_1p_safe = (c1_1pass >= 1);
    const bool c1_1p_all  = (c1_1pass >= 2);
    const bool hilo_qkv = layer_dense_hilo(l, kDenseHiloBitWqkv, use_hbm_fp8_dense_hilo_ && !c1_1p_safe);
    const bool hilo_eng = layer_dense_hilo(l, kDenseHiloBitEng,  hilo_qkv);
    const bool hilo_wqb = layer_dense_hilo(l, kDenseHiloBitWqb,  use_hbm_fp8_dense_hilo_ && !c1_1p_all);
    const bool hilo_woa = layer_dense_hilo(l, kDenseHiloBitWoa,  use_hbm_fp8_dense_hilo_ && !c1_1p_all);
    const bool hilo_wob = layer_dense_hilo(l, kDenseHiloBitWob,  use_hbm_fp8_dense_hilo_ && !c1_1p_all);
    const bool hilo_sh  = use_sym_dense_hilo_
                              ? (use_fp8_shared_expert_ && layer_dense_hilo(l, kDenseHiloBitSh13, (B_local == 1 && !single_slot_t12) ? c1_sh_hilo(T) : use_fp8_sh_hilo_))
                              : ((B_local == 1 && !single_slot_t12) ? c1_sh_hilo(T) : use_fp8_sh_hilo_);
    const uint32_t hm_qkv = hilo_qkv ? 2u : 1u;
    const uint32_t hm_eng = hilo_eng ? 2u : 1u;
    const uint32_t hm_wqb = hilo_wqb ? 2u : 1u;
    const uint32_t hm_woa = hilo_woa ? 2u : 1u;
    const uint32_t hm_wob = hilo_wob ? 2u : 1u;
    const uint32_t H_loc = uint32_t(tp4_heads());
    const uint32_t G_loc = uint32_t(tp4_woa_grps());
    const uint32_t Wqb_N = uint32_t(use_tp4_dense_ ? 8192 : 32768);
    const uint32_t Wob_K = uint32_t(use_tp4_dense_ ? 2048 : 8192);
    const DenseF8Mmes& g_wqb = use_tp4_dense_ ? f8_wqb_tp4_ : f8_wqb_;
    const DenseF8Mmes& g_wob = use_tp4_dense_ ? f8_wob_tp4_ : f8_wob_;
    auto pick_ver_f8_op = [&](const DenseF8Mmes& g, bool op_hilo) -> const MmeTemplate& {
        if (T == 8) {
            return op_hilo ? g.t16 : g.t8;
        }
        if (op_hilo) {
            return pick_ver_mme(g.t12, g.t24, g.t48, g.t96, g.t192, g.p256);
        }
        return pick_ver_mme(g.t6, g.t12, g.t24, g.t48, g.t96, g.p128);
    };

    SobTracker sob;
    const uint32_t tb6 = (UT + 5u) / 6u;
    const bool p4_fused_ver = use_hbm_bf16_dense_ && (use_hbm_fp8_dense_ || use_tp4_dense_) && use_p4_fused_path_;
    const bool p4_fused_allow_hcmix = p4_fused_ver && (!use_mme_hcmix || w55_ep8_hcmix_t_allowed(use_tp4_dense_, T));
    // Phase 9C-2b: On Track B non-idx-src layers (T>=12, SRAM MME attn + FP8 dense), hide exact F32
    // hc_mix_proj on 24 TPCs concurrently with d_woa_f8 (MME) and hc_sinkhorn_only concurrently with d_wob_f8 (MME)!
    // Eliminates the 34 us/L sob_w1 stall before rmsnorm_rescale_f8 + d_wqb with 0 accuracy drift.
    const bool defer_hc_behind_woa = p4_fused_allow_hcmix && use_mme_attn && use_hbm_fp8_dense_ &&
                                     !use_tp4_dense_ && (idx_split == 0) && !fuse_prev_post_moe && (UT >= 12u);
    // Wave P1.2a + W2a(G4a) + W5.5 Pillar 1: Track B T in {24, 48, 96} and 4c TP4 T in {48, 96, 128} hc_mix_proj.
    const bool use_p4_mme_hcmix = p4_fused_allow_hcmix && use_hbm_bf16_dense_ &&
                                  ((!use_tp4_dense_ && w55_mme_hcmix_sh13_t_allowed(T)) ||
                                   (use_tp4_dense_ && (T == 48 || T == 96 || T == 128)));
    const bool defer_rope_pack_ovl = (idx_split == 0) && !is_idx_src && (B_local == 1) && !single_slot_t12 &&
                                     (UT == 6u) && !use_hbm_fp8_dense_ && (kv_src < 0) && use_mme_attn &&
                                     use_hbm_bf16_dense_ && (ctx_bucket >= 3) && use_tp4_dense_ && use_p4_fused_path_;
    int ovl_sob_wqb = -1;
    uint32_t ovl_cred_wqb = 0u;

    if (idx_split != 2 && idx_split != 4 && idx_split != 5) {
    // 0. Capture DSpark target state (L37, L38, L39 attention input mean over 4 HC streams)
    if (!fuse_prev_post_moe && !dfly2_enabled_ && l >= 37 && l <= 39) {
        DirectTpcTensor t_hm[2] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.main_hidden, DType::BF16, 15360, UT),
        };
        const uint32_t s_hm[1] = {uint32_t(l - 37)};
        sob.add_tpc(pl, k_.h_mean4, t_hm, s_hm, 40u * UT);
    }

    // 1. Optional Engram (layers 1 & 14) - Direct FP8_143 or BF16 MME
    if (l == 1 || l == 14) {
        const int eng_i = (l == 1) ? 0 : 1;
        const uint64_t emb_addr = (l == 1) ? sc_.engram_emb_l1 : sc_.engram_emb_l14;
        if (use_fp8_engwkv_) {
            DirectTpcTensor t_eq[3] = {
                t2(emb_addr, DType::BF16, 6144, UT),
                t2(sc_.act_f8, DType::U8, 6144, hm_eng * UT),
                t2(sc_.dense_x_scale, DType::F32, 64, UT),
            };
            sob.add_tpc(pl, hilo_eng ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_eq, {}, UT);
            sob.add_mme(pl, pick_ver_f8_op(f8_engwkv_, hilo_eng), sc_.act_f8, bf16_engwkv_addr_[eng_i], sc_.engram_kv);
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
            if (use_hbm_bf16_dense_ && !use_mxfp8_engwkv_) {
                const MmeTemplate& tmpl_ew = pick_ver_mme(mme_engwkv_t6_, mme_engwkv_t12_, mme_engwkv_t24_, mme_engwkv_t48_, mme_engwkv_t96_, mme_p_engwkv_128_);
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
            const uint32_t s_eg[1] = {f32_bits(kNormEps)};
            sob.add_tpc(pl, k_.engram_gate, t_eg, s_eg, 4u * UT);
        }
    }

    if (p4_fused_allow_hcmix) {
        const uint32_t s_qn[1] = {f32_bits(kNormEps)};
        const uint32_t s_qrp[3] = {0u, 1u, 0u};
        const bool need_xnorm_f8 = use_fp8_wqa_ || use_fp8_wkv_;

        const bool has_h_pre = (l == 1 || l == 14);
        int sob_h_pre = has_h_pre ? sob.last_sob : -1;
        uint32_t cred_h_pre = has_h_pre ? sob.last_credits : 0u;
        int sob_xnorm = -1;
        uint32_t cred_xnorm = 0u;
        if (fuse_prev_post_moe) {
            // Phase 8 W2.1/W2.3: Fused 24-TPC Split post_moe(l-1) directly as Stage 0 of pre(l)!
            // Eliminates cross-plan fence63 gap (-9.4 us/L) AND splits 6-TPC mega_mhc -> 24-TPC (-9.0 us/L)!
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
            DirectTpcTensor t_mm_s24[12] = {
                t_sub,
                t_aux,
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, 16, UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_a, DType::F32, 4, UT),
                t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_ffn_f8, DType::U8, kDim, hm_qkv * UT),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                t3(sc_.sh_act_scale, DType::F32, 64, 8, UT),
            };
            const uint32_t mm_base = (c1_packed_ag ? (1u | 1024u) : 0u) | (c1_ver_ag ? 16u : 0u);
            const uint32_t s_a[2] = {mm_base | (0u << 12), f32_bits(kNormEps)};
            const uint32_t s_b[2] = {mm_base | (1u << 12), f32_bits(kNormEps)};
            const int tt_b[12] = {-1, -1, -1, -1, -1, -1, -1, pt(0), -1, -1, -1, -1};
            sob.add_tpc(pl, k_.mega_mhc_s24, t_mm_s24, s_a, 4u * UT);
            sob.add_tpc(pl, k_.mega_mhc_s24, t_mm_s24, s_b, 4u * UT, false, -2, 0, 24,
                        pre_db_patch ? std::span<const int>(tt_b) : std::span<const int>{});
            sob_xnorm = sob.last_sob;
            cred_xnorm = sob.last_credits;
            sob_h_pre = sob_xnorm;
            cred_h_pre = cred_xnorm;
        } else if (!skip_pre_norm) {
            if (need_xnorm_f8) {
                DirectTpcTensor t_fn[6] = {
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.pre_mix_a, DType::F32, 4, UT),
                    t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim),
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.x_ffn_f8, DType::U8, kDim, hm_qkv * UT),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                };
                const uint32_t s_fn[2] = {f32_bits(kNormEps), hilo_qkv ? 1u : 0u};
                const int tt_fn[6] = {-1, -1, pt(0), -1, -1, -1};
                sob.add_tpc(pl, k_.final_norm_f8_hilo, t_fn, s_fn, UT, false, -2, 0, 24,
                            pre_db_patch ? std::span<const int>(tt_fn) : std::span<const int>{});
            } else {
                DirectTpcTensor t_fn[4] = {
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.pre_mix_a, DType::F32, 4, UT),
                    t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim),
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                };
                const int tt_fn[4] = {-1, -1, pt(0), -1};
                sob.add_tpc(pl, k_.final_norm, t_fn, s_qn, UT, false, -2, 0, 24,
                            pre_db_patch ? std::span<const int>(tt_fn) : std::span<const int>{});
            }
            sob_xnorm = sob.last_sob;
            cred_xnorm = sob.last_credits;
        }

        // Phase 4A W4.8 (E8-a): for UT<=12 (C1/B2, Wave-1 TPC hc_mix_proj-bound), use 0-ULP strided
        // wqa (k_chunk=2560) + wkv directly into contiguous qr/kv_cur; for UT>=24 (B4/B8/B16/C64),
        // use single merged 4-tile wqkv [K=5120, N=1792] -> sc_.x_ffn_f8!
        const bool use_merged_wqkv = use_bf16_wqkv_ && (UT > 12u);
        const bool use_merged_f8_wqkv = !use_bf16_wqkv_ && use_fp8_wqa_ && use_fp8_wkv_ &&
                                        (f8_wqkv_addr_[0] != 0ull) && (f8_wqkv_.t6.signal_count > 0);
        const MmeTemplate& tmpl_qa_sel = use_bf16_wqkv_
            ? pick_ver_mme(mme_wqa_s1792_t6_, mme_wqa_s1792_t12_, mme_wqa_t24_, mme_wqa_t48_, mme_wqa_t96_, mme_p_wqa_128_)
            : pick_ver_mme(mme_wqa_t6_, mme_wqa_t12_, mme_wqa_t24_, mme_wqa_t48_, mme_wqa_t96_, mme_p_wqa_128_);
        const MmeTemplate& tmpl_kv = use_bf16_wqkv_
            ? pick_ver_mme(mme_wkv_s1792_t6_, mme_wkv_s1792_t12_, mme_wkv_t24_, mme_wkv_t48_, mme_wkv_t96_, mme_p_wkv_128_)
            : pick_ver_mme(mme_wkv_t6_, mme_wkv_t12_, mme_wkv_t24_, mme_wkv_t48_, mme_wkv_t96_, mme_p_wkv_128_);
        const MmeTemplate& tmpl_wqkv = pick_ver_mme(mme_wqkv_t6_, mme_wqkv_t12_, mme_wqkv_t24_, mme_wqkv_t48_, mme_wqkv_t96_, mme_p_wqkv_128_);
        const int sob_w1 = sob.next_sob++;
        uint32_t cred_w1 = 0u;
        const std::array<int, 4> pt_wqa = {-1, pt(1), -1, -1};
        const std::array<int, 4> pt_wkv = {-1, pt(2), -1, -1};
        if (use_merged_wqkv) {
            // Phase 4A W4.8 (E8-a): single merged [K=5120, N=1792] MME -> sc_.x_ffn_f8 ([1792, UT] BF16).
            cred_w1 += sob.add_mme_into(pl, tmpl_wqkv, sc_.x_norm, bf16_wqa_addr_[l], sc_.x_ffn_f8,
                                        sob_xnorm, cred_xnorm, sob_w1, pt_wqa);
        } else if (use_merged_f8_wqkv) {
            // Wave 1.5 R1-2: 40L in-place FP8 merged wqkv [K=5120, N=1792] -> sc_.o_proj_grp (dead & disjoint from sc_.q/qr/kv_cur/act_f8!).
            cred_w1 += sob.add_mme_into(pl, pick_ver_f8_op(f8_wqkv_, hilo_qkv), sc_.x_ffn_f8, bf16_wqa_addr_[l], sc_.o_proj_grp,
                                        sob_xnorm, cred_xnorm, sob_w1, pt_wqa);
        } else {
            cred_w1 += use_fp8_wqa_
                ? sob.add_mme_into(pl, pick_ver_f8_op(f8_wqa_, hilo_qkv), sc_.x_ffn_f8, bf16_wqa_addr_[l], sc_.qr,
                                   sob_xnorm, cred_xnorm, sob_w1, pt_wqa)
                : sob.add_mme_into(pl, tmpl_qa_sel, sc_.x_norm, bf16_wqa_addr_[l], sc_.qr,
                                   sob_xnorm, cred_xnorm, sob_w1, pt_wqa);
            cred_w1 += use_fp8_wkv_
                ? sob.add_mme_into(pl, pick_ver_f8_op(f8_wkv_, hilo_qkv), sc_.x_ffn_f8, bf16_wkv_addr_[l], sc_.kv_cur,
                                   -1, 0u, sob_w1, pt_wkv)
                : sob.add_mme_into(pl, tmpl_kv, sc_.x_norm, bf16_wkv_addr_[l], sc_.kv_cur,
                                   -1, 0u, sob_w1, pt_wkv);
        }

        if (fuse_prev_post_moe && !dfly2_enabled_ && l >= 37 && l <= 39) {
            const int sob_hm = sob.next_sob++;
            DirectTpcTensor t_hm[2] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.main_hidden, DType::BF16, 15360, UT),
            };
            const uint32_t s_hm[1] = {uint32_t(l - 37)};
            cred_h_pre = sob.add_tpc_into(pl, k_.h_mean4, t_hm, s_hm, 40u * UT, sob_h_pre, cred_h_pre, sob_hm, 24u);
            sob_h_pre = sob_hm;
        }
        const uint32_t hc_mix_dim0 = use_p4_mme_hcmix ? 24u : 32u;
        const int tt_mp[3] = {-1, pt(3), -1};
        int sob_hcm_w1 = -1;
        uint32_t cred_hcm_w1 = 0u;
        const bool use_sk2_hc_w1 = cfg_.mme_splitk && use_p4_mme_hcmix && (T <= 128) &&
                                   (mme_hcmix_sk2_t6_.signal_count > 0) && (rt_.sram_usable() >= (512ull << 10));
        const uint32_t hc_sk_rows_w1 = use_sk2_hc_w1 ? dsv41_split_k2_row_stride(UT, 24u) : UT;
        const uint64_t hc_mix_dst_w1 = use_sk2_hc_w1 ? align256_u(rt_.sram_base() + (384ull << 10)) : sc_.hc_mixes;
        if (!defer_hc_behind_woa) {
            if (use_p4_mme_hcmix) {
                pl.end_mme_stage();
                sob_hcm_w1 = sob.next_sob++;
                const MmeTemplate& tmpl_hc_w1 = use_sk2_hc_w1
                    ? ((T == 8) ? mme_hcmix_sk2_t8_ : pick_ver_mme(mme_hcmix_sk2_t6_, mme_hcmix_sk2_t12_, mme_hcmix_sk2_t24_, mme_hcmix_sk2_t48_, mme_hcmix_sk2_t96_, mme_p_hcmix_sk2_128_))
                    : pick_ver_mme(mme_hcmix_t6_, mme_hcmix_t12_, mme_hcmix_t24_, mme_hcmix_t48_, mme_hcmix_t96_, mme_p_hcmix_128_);
                const std::array<int, 4> pt_hc_w1 = {-1, pt(3), -1, -1};
                cred_hcm_w1 = sob.add_mme_into(pl, tmpl_hc_w1, sc_.h, bf16_hc_attn_fn_[l], hc_mix_dst_w1,
                                               -1, 0u, sob_hcm_w1, pt_hc_w1);
                pl.end_mme_stage();
            } else {
                DirectTpcTensor t_mp[3] = {
                    t2(sc_.h, DType::BF16, 4 * kDim, UT),
                    t2(shared_w_->addr(lp + ".hc_attn.fn"), DType::F32, 4 * kDim, 24),
                    t2(sc_.hc_mixes, DType::F32, hc_mix_dim0, UT),
                };
                cred_w1 += sob.add_tpc_into(pl, k_.hc_mix_proj, t_mp, s_qn, 24u * tb6,
                                            sob_h_pre, cred_h_pre, sob_w1, 24,
                                            pre_db_patch ? std::span<const int>(tt_mp) : std::span<const int>{});
            }
        }

        const bool part_qkv_hc = (UT <= 8u);
        const uint32_t tp_qn = part_qkv_hc ? UT : 24u;
        const uint32_t ts_kv = part_qkv_hc ? UT : 0u;
        const uint32_t ts_hc = part_qkv_hc ? (2u * UT) : 0u;

        const int sob_qrf8 = sob.next_sob++;
        uint32_t cred_qrf8 = 0u;
        if (!use_hbm_fp8_dense_) {
            DirectTpcTensor t_qn[3] = {
                use_merged_wqkv ? t2(sc_.x_ffn_f8, DType::BF16, kQLora, UT) : t2(sc_.qr, DType::BF16, kQLora, UT),
                t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, UT),
            };
            if (use_merged_wqkv) t_qn[0].strides[1] = uint32_t(kQLora + kHeadDim);
            const int tt_qn[3] = {-1, pt(5), -1};
            cred_qrf8 = sob.add_tpc_into(pl, k_.rmsnorm, t_qn, s_qn, UT,
                                         sob_w1, cred_w1, sob_qrf8, tp_qn,
                                         pre_db_patch ? std::span<const int>(tt_qn) : std::span<const int>{},
                                         {}, -1, 0u);
        } else if (use_fp8_wqa_) {
            DirectTpcTensor t_qnf8[7] = {
                t2(use_merged_f8_wqkv ? sc_.o_proj_grp : sc_.qr, DType::BF16, kQLora, hm_qkv * UT),
                t1(f8_wqa_scale_addr_[l], DType::F32, kQLora),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, UT),
                t2(sc_.act_f8, DType::U8, kQLora, hm_wqb * UT),
                t2(sc_.dense_x_scale, DType::F32, 64, UT),
            };
            if (use_merged_f8_wqkv) t_qnf8[0].strides[1] = uint32_t(kQLora + kHeadDim);
            const uint32_t s_qnf8[2] = {f32_bits(kNormEps), (hilo_qkv ? 1u : 0u) | 2u | (hilo_wqb ? 4u : 0u)};
            const int tt_qnf8[7] = {-1, pt(4), -1, pt(5), -1, -1, -1};
            cred_qrf8 = sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_qnf8, s_qnf8, UT,
                                         sob_w1, cred_w1, sob_qrf8, tp_qn,
                                         pre_db_patch ? std::span<const int>(tt_qnf8) : std::span<const int>{},
                                         {}, -1, 0u);
        } else {
            DirectTpcTensor t_qnf8[5] = {
                t2(sc_.qr, DType::BF16, kQLora, UT),
                t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, UT),
                t2(sc_.act_f8, DType::U8, kQLora, hm_wqb * UT),
                t2(sc_.dense_x_scale, DType::F32, 64, UT),
            };
            const uint32_t s_qnf8[2] = {f32_bits(kNormEps), hilo_wqb ? 1u : 0u};
            const int tt_qnf8[5] = {-1, pt(5), -1, -1, -1};
            cred_qrf8 = sob.add_tpc_into(pl, k_.rmsnorm_f8_hilo, t_qnf8, s_qnf8, UT,
                                         sob_w1, cred_w1, sob_qrf8, tp_qn,
                                         pre_db_patch ? std::span<const int>(tt_qnf8) : std::span<const int>{},
                                         {}, -1, 0u);
        }

        const int sob_wqb = sob.next_sob++;
        const MmeTemplate& tmpl_qb_ver = use_hbm_fp8_dense_
            ? pick_ver_f8_op(g_wqb, hilo_wqb)
            : (use_tp4_dense_
                   ? ((T == 8 && mme_wqb_tp4_t8_.signal_count > 0)
                          ? mme_wqb_tp4_t8_
                          : pick_ver_mme(mme_wqb_tp4_t6_, mme_wqb_tp4_t12_, mme_wqb_tp4_t24_, mme_wqb_tp4_t48_, mme_wqb_tp4_t96_, mme_p_wqb_tp4_128_))
                   : ((T == 8 && mme_wqb_t8_.signal_count > 0)
                          ? mme_wqb_t8_
                          : pick_ver_mme(mme_wqb_t6_, mme_wqb_t12_, mme_wqb_t24_, mme_wqb_t48_, mme_wqb_t96_, mme_p_wqb_128_)));
        const std::array<int, 4> pt_wqb = {-1, pt(6), -1, -1};
        const uint32_t cred_wqb = sob.add_mme_into(pl, tmpl_qb_ver,
                                                   use_hbm_fp8_dense_ ? sc_.act_f8 : sc_.qr,
                                                   bf16_wqb_addr_[l], sc_.q,
                                                   sob_qrf8, cred_qrf8, sob_wqb, pt_wqb);

        const int sob_w4 = sob.next_sob++;
        uint32_t cred_w4 = 0u;
        if (!defer_hc_behind_woa) {
            if (use_p4_mme_hcmix) {
                DirectTpcTensor t_sk[10] = {
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.pre_mix_a, DType::F32, 4, UT),
                    t2(hc_mix_dst_w1, DType::F32, 24u, use_sk2_hc_w1 ? (2u * hc_sk_rows_w1) : UT),
                    t1(shared_w_->addr(lp + ".hc_attn.scale"), DType::F32, 3),
                    t1(shared_w_->addr(lp + ".hc_attn.base"), DType::F32, 24),
                    t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim),
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.pre_mix_b, DType::F32, 4, UT),
                    t2(sc_.hc_post, DType::F32, 4, UT),
                    t2(sc_.hc_comb, DType::F32, 16, UT),
                };
                const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps),
                                          20u | 0x300u | (use_sk2_hc_w1 ? 0x400u : 0u)};
                const int tt_sk[10] = {-1, -1, -1, pt(11), pt(12), -1, -1, -1, -1, -1};
                cred_w4 += sob.add_tpc_into(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, sob_hcm_w1, cred_hcm_w1,
                                            sob_w4, tp_qn,
                                            pre_db_patch ? std::span<const int>(tt_sk) : std::span<const int>{},
                                            {}, -1, ts_hc);
            } else {
                DirectTpcTensor t_sko[6] = {
                    t2(sc_.hc_mixes, DType::F32, hc_mix_dim0, UT),
                    t1(shared_w_->addr(lp + ".hc_attn.scale"), DType::F32, 3),
                    t1(shared_w_->addr(lp + ".hc_attn.base"), DType::F32, 24),
                    t2(sc_.pre_mix_b, DType::F32, 4, UT),
                    t2(sc_.hc_post, DType::F32, 4, UT),
                    t2(sc_.hc_comb, DType::F32, 16, UT),
                };
                const bool sk_split = dsv41_sinkhorn_split_eligible(UT, 24u - ts_hc);
                const uint32_t s_sko[2] = {f32_bits(kHcEps), dsv41_sinkhorn_iters_arg(20u, sk_split)};
                const int tt_sko[6] = {-1, pt(11), pt(12), -1, -1, -1};
                cred_w4 += sob.add_tpc_into(pl, k_.hc_sinkhorn_only, t_sko, s_sko, sk_split ? (2u * UT) : UT,
                                            -1, 0u, sob_w4, sk_split ? (2u * UT) : tp_qn,
                                            pre_db_patch ? std::span<const int>(tt_sko) : std::span<const int>{},
                                            {}, -1, ts_hc);
            }
        }

        if (use_fp8_wkv_) {
            const uint64_t kv_in_f8 = use_merged_f8_wqkv ? (sc_.o_proj_grp + uint64_t(kQLora) * 2ull) : sc_.kv_cur;
            if (kv_.compact_win) {
                DirectTpcTensor t_kvr[9] = {
                    t2(kv_in_f8, DType::BF16, kHeadDim, hm_qkv * UT),
                    t1(f8_wkv_scale_addr_[l], DType::F32, kHeadDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, kv_slots),
                    t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, kv_slots),
                };
                if (use_merged_f8_wqkv) t_kvr[0].strides[1] = uint32_t(kQLora + kHeadDim);
                const uint32_t s_kvr[4] = {f32_bits(kNormEps), uint32_t(kWinCap), hilo_qkv ? 1u : 0u, fold_sf0};
                const int tt_kvr[9] = {-1, pt(7), -1, pt(8), -1, -1, kTagPosBuf, pt(9), pt(10)};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit_f8_swa, t_kvr, s_kvr, UT, -1, 0u, sob_w4, tp_qn,
                                            std::span<const int>(tt_kvr),
                                            st_sf_pos3, -1, ts_kv);
            } else {
                DirectTpcTensor t_kvr[8] = {
                    t2(kv_in_f8, DType::BF16, kHeadDim, hm_qkv * UT),
                    t1(f8_wkv_scale_addr_[l], DType::F32, kHeadDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, kv_slots),
                };
                if (use_merged_f8_wqkv) t_kvr[0].strides[1] = uint32_t(kQLora + kHeadDim);
                const uint32_t s_kvr[5] = {f32_bits(kNormEps), qm_win, uint32_t(kWinCap), hilo_qkv ? 1u : 0u, fold_sf0};
                const int tt_kvr[8] = {-1, pt(7), -1, pt(8), -1, -1, kTagPosBuf, pt(9)};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit_f8, t_kvr, s_kvr, UT, -1, 0u, sob_w4, tp_qn,
                                            std::span<const int>(tt_kvr),
                                            st_sf_pos4, -1, ts_kv);
            }
        } else {
            if (kv_.compact_win) {
                DirectTpcTensor t_kvr[7] = {
                    use_merged_wqkv ? t2(sc_.x_ffn_f8 + uint64_t(kQLora) * 2ull, DType::BF16, kHeadDim, UT)
                                    : t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, kv_slots),
                    t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, kv_slots),
                };
                if (use_merged_wqkv) t_kvr[0].strides[1] = uint32_t(kQLora + kHeadDim);
                const uint32_t s_kvr[3] = {f32_bits(kNormEps), uint32_t(kWinCap), fold_sf0};
                const int tt_kvr[7] = {-1, pt(8), -1, -1, kTagPosBuf, pt(9), pt(10)};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit_swa, t_kvr, s_kvr, UT, -1, 0u, sob_w4, tp_qn,
                                            std::span<const int>(tt_kvr),
                                            st_sf_pos2, -1, ts_kv);
            } else {
                DirectTpcTensor t_kvr[6] = {
                    use_merged_wqkv ? t2(sc_.x_ffn_f8 + uint64_t(kQLora) * 2ull, DType::BF16, kHeadDim, UT)
                                    : t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                    t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, kv_slots),
                };
                if (use_merged_wqkv) t_kvr[0].strides[1] = uint32_t(kQLora + kHeadDim);
                const uint32_t s_kvr[4] = {f32_bits(kNormEps), qm_win, uint32_t(kWinCap), fold_sf0};
                const int tt_kvr[6] = {-1, pt(8), -1, -1, kTagPosBuf, pt(9)};
                cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit, t_kvr, s_kvr, UT, -1, 0u, sob_w4, tp_qn,
                                            std::span<const int>(tt_kvr),
                                            st_sf_pos3, -1, ts_kv);
            }
        }

        if (ratio > 0 && kv_src >= 0) {
            pl.end_mme_stage();
            if (ratio == 1) {
                const MmeTemplate& tmpl_cb = pick_ver_mme(mme_comp_bf16_t6_, mme_comp_bf16_t12_,
                                                          mme_comp_bf16_t24_, mme_comp_bf16_t48_, mme_comp_bf16_t96_, mme_p_comp_bf16_128_);
                cred_w4 += sob.add_mme_into(pl, tmpl_cb, sc_.x_norm, shared_w_->addr(lp + ".comp.wkv"),
                                            sc_.latent, -1, 0u, sob_w4);
            } else if (use_comp_pair_) {
                const MmeTemplate& tmpl_cpp = (T == 8 && mme_comp_pair_t8_.signal_count > 0)
                    ? mme_comp_pair_t8_
                    : pick_ver_mme(mme_comp_pair_t6_, mme_comp_pair_t12_, mme_comp_pair_t24_, mme_comp_pair_t48_, mme_comp_pair_t96_, mme_p_comp_pair_128_);
                cred_w4 += sob.add_mme_into(pl, tmpl_cpp, sc_.x_norm, shared_w_->addr(lp + ".comp.wkv"),
                                            sc_.comp_ckv_save[kv_src], -1, 0u, sob_w4);
            } else {
                const MmeTemplate& tmpl_cp = (T == 8 && mme_comp_t8_.signal_count > 0)
                    ? mme_comp_t8_
                    : pick_ver_mme(mme_comp_t6_, mme_comp_t12_, mme_comp_t24_, mme_comp_t48_, mme_comp_t96_, mme_p_comp_128_);
                cred_w4 += sob.add_mme_into(pl, tmpl_cp, sc_.x_norm, shared_w_->addr(lp + ".comp.wkv"),
                                            sc_.comp_ckv_save[kv_src], -1, 0u, sob_w4);
                cred_w4 += sob.add_mme_into(pl, tmpl_cp, sc_.x_norm, shared_w_->addr(lp + ".comp.wgate"),
                                            sc_.comp_csc_save[kv_src], -1, 0u, sob_w4);
            }
            pl.end_mme_stage();
        }
        if (use_hbm_fp8_dense_) {
            const uint32_t s_qrp_f8[4] = {s_qrp[0], s_qrp[1], s_qrp[2], hilo_wqb ? 1u : 0u};
            DirectTpcTensor t_qrp[6] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, hm_wqb * UT),
                t2(f8_wqb_scale_addr_[l], DType::F32, kHeadDim, H_loc),
                t2(sc_.dense_x_scale, DType::F32, 64, UT),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, UPOS),
            };
            const int tt_qrp[6] = {-1, pt(13), -1, -1, -1, kTagPosBuf};
            cred_w4 += sob.add_tpc_into(pl, k_.q_rescale_rope, t_qrp, s_qrp_f8, H_loc * UT,
                                        sob_wqb, cred_wqb, sob_w4, 24,
                                        std::span<const int>(tt_qrp));
        } else if (defer_rope_pack_ovl) {
            ovl_sob_wqb = sob_wqb;
            ovl_cred_wqb = cred_wqb;
        } else {
            DirectTpcTensor t_qrp[4] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, UPOS),
            };
            const int tt_qrp4[4] = {-1, -1, -1, kTagPosBuf};
            cred_w4 += sob.add_tpc_into(pl, k_.rope_64, t_qrp, s_qrp, H_loc * UT,
                                        sob_wqb, cred_wqb, sob_w4, 24, tt_qrp4);
        }
        sob.last_sob = sob_w4;
        sob.last_credits = cred_w4;
    } else {
    // 2. HC Attn mixes (Direct BF16 MME ~6 us vs 69 us TPC!) + Sinkhorn (VLM-cached + fused h_rms) + attn_norm
    {
        if (use_mme_hcmix) {
            const MmeTemplate& tmpl_hc = pick_ver_mme(mme_hcmix_t6_, mme_hcmix_t12_, mme_hcmix_t24_, mme_hcmix_t48_, mme_hcmix_t96_, mme_p_hcmix_128_);
            const std::array<int, 4> pt_hc = {-1, pt(3), -1, -1};
            sob.add_mme(pl, tmpl_hc, sc_.h, bf16_hc_attn_fn_[l], sc_.hc_mixes, false, -2, 0, pt_hc);
        } else {
            DirectTpcTensor t_mp[3] = {
                t2(sc_.h, DType::BF16, 4 * kDim, UT),
                t2(shared_w_->addr(lp + ".hc_attn.fn"), DType::F32, 4 * kDim, 24),
                t2(sc_.hc_mixes, DType::F32, 24, UT),
            };
            const uint32_t s_mp[1] = {f32_bits(kNormEps)};
            const int tt_mp[3] = {-1, pt(3), -1};
            sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * tb6, false, -2, 0, 24,
                        pre_db_patch ? std::span<const int>(tt_mp) : std::span<const int>{});
        }

        DirectTpcTensor t_sk[10] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t2(sc_.hc_mixes, DType::F32, 24, UT),
            t1(shared_w_->addr(lp + ".hc_attn.scale"), DType::F32, 3),
            t1(shared_w_->addr(lp + ".hc_attn.base"), DType::F32, 24),
            t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u | (use_mme_hcmix ? 0x100u : 0u)};
        const int tt_sk[10] = {-1, -1, -1, pt(11), pt(12), pt(0), -1, -1, -1, -1};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, false, -2, 0, 24,
                    pre_db_patch ? std::span<const int>(tt_sk) : std::span<const int>{});
    }

    // 3. Attention Q & Window KV projections (Direct BF16 MME wq_a + wkv + wq_b || kv_rope + per-op SOB overlap!)
    const int sob_xnorm = sob.last_sob;
    const uint32_t cred_xnorm = sob.last_credits;
    {
        const uint32_t s_qn[1] = {f32_bits(kNormEps)};
        const uint32_t s_qrp[3] = {0u, 1u, 0u};

        if (use_hbm_bf16_dense_) {
            int sob_w1_wait = sob_xnorm;
            uint32_t cred_w1_wait = cred_xnorm;
            if (use_fp8_wqa_ || use_fp8_wkv_) {
                const int sob_xnf8 = sob.next_sob++;
                DirectTpcTensor t_xf[3] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.x_ffn_f8, DType::U8, kDim, hm_qkv * UT),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                };
                const uint32_t cred_xnf8 = sob.add_tpc_into(
                    pl, hilo_qkv ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_xf, {}, UT,
                    sob_xnorm, cred_xnorm, sob_xnf8);
                sob_w1_wait = sob_xnf8;
                cred_w1_wait = cred_xnf8;
            }
            const bool use_merged_wqkv = use_bf16_wqkv_ && (UT > 12u);
            const MmeTemplate& tmpl_qa_sel = use_bf16_wqkv_
                ? pick_ver_mme(mme_wqa_s1792_t6_, mme_wqa_s1792_t12_, mme_wqa_t24_, mme_wqa_t48_, mme_wqa_t96_, mme_p_wqa_128_)
                : pick_ver_mme(mme_wqa_t6_, mme_wqa_t12_, mme_wqa_t24_, mme_wqa_t48_, mme_wqa_t96_, mme_p_wqa_128_);
            const MmeTemplate& tmpl_kv = use_bf16_wqkv_
                ? pick_ver_mme(mme_wkv_s1792_t6_, mme_wkv_s1792_t12_, mme_wkv_t24_, mme_wkv_t48_, mme_wkv_t96_, mme_p_wkv_128_)
                : pick_ver_mme(mme_wkv_t6_, mme_wkv_t12_, mme_wkv_t24_, mme_wkv_t48_, mme_wkv_t96_, mme_p_wkv_128_);
            const MmeTemplate& tmpl_wqkv = pick_ver_mme(mme_wqkv_t6_, mme_wqkv_t12_, mme_wqkv_t24_, mme_wqkv_t48_, mme_wqkv_t96_, mme_p_wqkv_128_);

            const int sob_wqa = sob.next_sob++;
            const std::array<int, 4> pt_wqa = {-1, pt(1), -1, -1};
            const std::array<int, 4> pt_wkv = {-1, pt(2), -1, -1};
            const uint32_t cred_wqa = use_merged_wqkv
                ? sob.add_mme_into(pl, tmpl_wqkv, sc_.x_norm, bf16_wqa_addr_[l], sc_.x_ffn_f8, sob_w1_wait, cred_w1_wait, sob_wqa, pt_wqa)
                : (use_fp8_wqa_
                    ? sob.add_mme_into(pl, pick_ver_f8_op(f8_wqa_, hilo_qkv), sc_.x_ffn_f8, bf16_wqa_addr_[l], sc_.qr, sob_w1_wait, cred_w1_wait, sob_wqa, pt_wqa)
                    : sob.add_mme_into(pl, tmpl_qa_sel, sc_.x_norm, bf16_wqa_addr_[l], sc_.qr, sob_w1_wait, cred_w1_wait, sob_wqa, pt_wqa));
            // Phase 4A W4.8 (E8-a): the merged MME also produces wkv -> kv_norm waits on the same SOB/credits.
            const int sob_wkv = use_merged_wqkv ? sob_wqa : sob.next_sob++;
            const uint32_t cred_wkv = use_merged_wqkv ? cred_wqa
                : (use_fp8_wkv_
                    ? sob.add_mme_into(pl, pick_ver_f8_op(f8_wkv_, hilo_qkv), sc_.x_ffn_f8, bf16_wkv_addr_[l], sc_.kv_cur, -1, 0, sob_wkv, pt_wkv)
                    : sob.add_mme_into(pl, tmpl_kv, sc_.x_norm, bf16_wkv_addr_[l], sc_.kv_cur, -1, 0, sob_wkv, pt_wkv));

            const int sob_qrf8 = use_hbm_fp8_dense_ ? sob.next_sob++ : -1;
            uint32_t cred_qrf8 = 0u;
            int sob_wqb_wait = -1;
            uint32_t cred_wqb_wait = 0u;
            int sob_kv_src = -1;
            uint32_t cred_kv_src = 0u;
            if (use_hbm_fp8_dense_ && use_p4_fused_path_) {
                if (use_fp8_wqa_) {
                    DirectTpcTensor t_qnf8[7] = {
                        t2(sc_.qr, DType::BF16, kQLora, hm_qkv * UT),
                        t1(f8_wqa_scale_addr_[l], DType::F32, kQLora),
                        t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                        t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                        t2(sc_.qr, DType::BF16, kQLora, UT),
                        t2(sc_.act_f8, DType::U8, kQLora, hm_wqb * UT),
                        t2(sc_.dense_x_scale, DType::F32, 64, UT),
                    };
                    const uint32_t s_qnf8[2] = {f32_bits(kNormEps), (hilo_qkv ? 1u : 0u) | 2u | (hilo_wqb ? 4u : 0u)};
                    const int tt_qnf8[7] = {-1, pt(4), -1, pt(5), -1, -1, -1};
                    cred_qrf8 = sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_qnf8, s_qnf8, UT, sob_wqa, cred_wqa, sob_qrf8, 24,
                                                 pre_db_patch ? std::span<const int>(tt_qnf8) : std::span<const int>{});
                } else {
                    DirectTpcTensor t_qnf8[5] = {
                        t2(sc_.qr, DType::BF16, kQLora, UT),
                        t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                        t2(sc_.qr, DType::BF16, kQLora, UT),
                        t2(sc_.act_f8, DType::U8, kQLora, hm_wqb * UT),
                        t2(sc_.dense_x_scale, DType::F32, 64, UT),
                    };
                    const uint32_t s_qnf8[2] = {f32_bits(kNormEps), hilo_wqb ? 1u : 0u};
                    const int tt_qnf8[5] = {-1, pt(5), -1, -1, -1};
                    cred_qrf8 = sob.add_tpc_into(pl, k_.rmsnorm_f8_hilo, t_qnf8, s_qnf8, UT, sob_wqa, cred_wqa, sob_qrf8, 24,
                                                 pre_db_patch ? std::span<const int>(tt_qnf8) : std::span<const int>{});
                }
                sob_wqb_wait = sob_qrf8;
                cred_wqb_wait = cred_qrf8;
                sob_kv_src = sob_wkv;
                cred_kv_src = cred_wkv;
            } else {
                const int sob_qn = sob.next_sob++;
                uint32_t cred_qn = 0u;
                if (use_fp8_wqa_) {
                    DirectTpcTensor t_qn[7] = {
                        t2(sc_.qr, DType::BF16, kQLora, hm_qkv * UT),
                        t1(f8_wqa_scale_addr_[l], DType::F32, kQLora),
                        t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                        t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                        t2(sc_.qr, DType::BF16, kQLora, UT),
                        t2(sc_.act_f8, DType::U8, kQLora, hm_qkv * UT),
                        t2(sc_.dense_x_scale, DType::F32, 64, UT),
                    };
                    const uint32_t s_qnr[2] = {f32_bits(kNormEps), hilo_qkv ? 1u : 0u};
                    cred_qn = sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_qn, s_qnr, UT, sob_wqa, cred_wqa, sob_qn);
                } else {
                    DirectTpcTensor t_qn[3] = {
                        use_merged_wqkv ? t2(sc_.x_ffn_f8, DType::BF16, kQLora, UT) : t2(sc_.qr, DType::BF16, kQLora, UT),
                        t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
                        t2(sc_.qr, DType::BF16, kQLora, UT),
                    };
                    if (use_merged_wqkv) t_qn[0].strides[1] = uint32_t(kQLora + kHeadDim);
                    cred_qn = sob.add_tpc_into(pl, k_.rmsnorm, t_qn, s_qn, UT, sob_wqa, cred_wqa, sob_qn);
                }

                const int sob_kvn = sob.next_sob++;
                uint32_t cred_kvn = 0u;
                if (use_fp8_wkv_) {
                    DirectTpcTensor t_kvn[7] = {
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, hm_qkv * UT),
                        t1(f8_wkv_scale_addr_[l], DType::F32, kHeadDim),
                        t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                        t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                        t2(sc_.act_f8, DType::U8, kHeadDim, hm_qkv * UT),
                        t2(sc_.dense_x_scale, DType::F32, 64, UT),
                    };
                    const uint32_t s_kvnr[2] = {f32_bits(kNormEps), hilo_qkv ? 1u : 0u};
                    cred_kvn = sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_kvn, s_kvnr, UT, sob_wkv, cred_wkv, sob_kvn);
                } else {
                    DirectTpcTensor t_kvn[3] = {
                        use_merged_wqkv ? t2(sc_.x_ffn_f8 + uint64_t(kQLora) * 2ull, DType::BF16, kHeadDim, UT)
                                        : t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                        t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                    };
                    if (use_merged_wqkv) t_kvn[0].strides[1] = uint32_t(kQLora + kHeadDim);
                    cred_kvn = sob.add_tpc_into(pl, k_.rmsnorm, t_kvn, s_qn, UT, sob_wkv, cred_wkv, sob_kvn);
                }

                if (use_hbm_fp8_dense_) {
                    DirectTpcTensor t_qc[3] = {
                        t3(sc_.qr, DType::BF16, kQLora, UT, 1),
                        t3(sc_.act_f8, DType::U8, kQLora, hm_wqb * UT, 1),
                        t3(sc_.dense_x_scale, DType::F32, 64, UT, 1),
                    };
                    cred_qrf8 = sob.add_tpc_into(pl, hilo_wqb ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_qc, {}, UT, sob_qn, cred_qn, sob_qrf8);
                    sob_wqb_wait = sob_qrf8;
                    cred_wqb_wait = cred_qrf8;
                } else {
                    sob_wqb_wait = sob_qn;
                    cred_wqb_wait = cred_qn;
                }
                const int sob_kvr = sob.next_sob++;
                DirectTpcTensor t_kvrp[4] = {
                    t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                };
                const int tt_kvrp[4] = {-1, -1, -1, kTagPosBuf};
                const uint32_t cred_kvr = sob.add_tpc_into(pl, k_.rope_64, t_kvrp, s_qrp, UT, sob_kvn, cred_kvn, sob_kvr, 24, tt_kvrp);
                sob_kv_src = sob_kvr;
                cred_kv_src = cred_kvr;
            }

            const MmeTemplate& tmpl_qb = use_hbm_fp8_dense_
                                             ? pick_ver_f8_op(g_wqb, hilo_wqb)
                                             : (use_tp4_dense_
                                                    ? ((T == 8 && mme_wqb_tp4_t8_.signal_count > 0)
                                                           ? mme_wqb_tp4_t8_
                                                           : pick_ver_mme(mme_wqb_tp4_t6_, mme_wqb_tp4_t12_, mme_wqb_tp4_t24_, mme_wqb_tp4_t48_, mme_wqb_tp4_t96_, mme_p_wqb_tp4_128_))
                                                    : ((T == 8 && mme_wqb_t8_.signal_count > 0)
                                                           ? mme_wqb_t8_
                                                           : pick_ver_mme(mme_wqb_t6_, mme_wqb_t12_, mme_wqb_t24_, mme_wqb_t48_, mme_wqb_t96_, mme_p_wqb_128_)));
            const int sob_wqb = sob.next_sob++;
            const std::array<int, 4> pt_wqb = {-1, pt(6), -1, -1};
            const uint32_t cred_wqb = sob.add_mme_into(pl, tmpl_qb, use_hbm_fp8_dense_ ? sc_.act_f8 : sc_.qr, bf16_wqb_addr_[l], sc_.q,
                                                       sob_wqb_wait, cred_wqb_wait, sob_wqb, pt_wqb);

            const int sob_w4 = sob.next_sob++;
            uint32_t cred_w4 = 0;
            if (ratio > 0 && kv_src >= 0) {
                pl.end_mme_stage();
                if (ratio == 1) {
                    const MmeTemplate& tmpl_cb = pick_ver_mme(mme_comp_bf16_t6_, mme_comp_bf16_t12_,
                                                              mme_comp_bf16_t24_, mme_comp_bf16_t48_, mme_comp_bf16_t96_, mme_p_comp_bf16_128_);
                    cred_w4 += sob.add_mme_into(pl, tmpl_cb, sc_.x_norm, shared_w_->addr(lp + ".comp.wkv"),
                                                sc_.latent, -1, 0, sob_w4);
                } else if (use_comp_pair_) {
                    const MmeTemplate& tmpl_cpp = (T == 8 && mme_comp_pair_t8_.signal_count > 0)
                        ? mme_comp_pair_t8_
                        : pick_ver_mme(mme_comp_pair_t6_, mme_comp_pair_t12_, mme_comp_pair_t24_, mme_comp_pair_t48_, mme_comp_pair_t96_, mme_p_comp_pair_128_);
                    cred_w4 += sob.add_mme_into(pl, tmpl_cpp, sc_.x_norm, shared_w_->addr(lp + ".comp.wkv"),
                                                sc_.comp_ckv_save[kv_src], -1, 0, sob_w4);
                } else {
                    const MmeTemplate& tmpl_cp = (T == 8 && mme_comp_t8_.signal_count > 0)
                        ? mme_comp_t8_
                        : pick_ver_mme(mme_comp_t6_, mme_comp_t12_, mme_comp_t24_, mme_comp_t48_, mme_comp_t96_, mme_p_comp_128_);
                    cred_w4 += sob.add_mme_into(pl, tmpl_cp, sc_.x_norm, shared_w_->addr(lp + ".comp.wkv"),
                                                sc_.comp_ckv_save[kv_src], -1, 0, sob_w4);
                    cred_w4 += sob.add_mme_into(pl, tmpl_cp, sc_.x_norm, shared_w_->addr(lp + ".comp.wgate"),
                                                sc_.comp_csc_save[kv_src], -1, 0, sob_w4);
                }
                pl.end_mme_stage();
            }
            if (use_hbm_fp8_dense_ && use_p4_fused_path_) {
                if (use_fp8_wkv_) {
                    if (kv_.compact_win) {
                        DirectTpcTensor t_kvr[9] = {
                            t2(sc_.kv_cur, DType::BF16, kHeadDim, hm_qkv * UT),
                            t1(f8_wkv_scale_addr_[l], DType::F32, kHeadDim),
                            t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                            t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                            rope_tensor(cos_addr, rope_, 0x3f800000u),
                            rope_tensor(sin_addr, rope_),
                            t1(sc_.pos_buf, DType::I32, UPOS),
                            t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, kv_slots),
                            t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, kv_slots),
                        };
                        const uint32_t s_kvr[4] = {f32_bits(kNormEps), uint32_t(kWinCap), hilo_qkv ? 1u : 0u, fold_sf0};
                        const int tt_kvr[9] = {-1, pt(7), -1, pt(8), -1, -1, kTagPosBuf, pt(9), pt(10)};
                        cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit_f8_swa, t_kvr, s_kvr, UT, sob_kv_src, cred_kv_src, sob_w4, 24,
                                                    std::span<const int>(tt_kvr), st_sf_pos3);
                    } else {
                        DirectTpcTensor t_kvr[8] = {
                            t2(sc_.kv_cur, DType::BF16, kHeadDim, hm_qkv * UT),
                            t1(f8_wkv_scale_addr_[l], DType::F32, kHeadDim),
                            t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                            t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                            rope_tensor(cos_addr, rope_, 0x3f800000u),
                            rope_tensor(sin_addr, rope_),
                            t1(sc_.pos_buf, DType::I32, UPOS),
                            t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, kv_slots),
                        };
                        const uint32_t s_kvr[5] = {f32_bits(kNormEps), qm_win, uint32_t(kWinCap), hilo_qkv ? 1u : 0u, fold_sf0};
                        const int tt_kvr[8] = {-1, pt(7), -1, pt(8), -1, -1, kTagPosBuf, pt(9)};
                        cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit_f8, t_kvr, s_kvr, UT, sob_kv_src, cred_kv_src, sob_w4, 24,
                                                    std::span<const int>(tt_kvr), st_sf_pos4);
                    }
                } else {
                    if (kv_.compact_win) {
                        DirectTpcTensor t_kvr[7] = {
                            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                            t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                            rope_tensor(cos_addr, rope_, 0x3f800000u),
                            rope_tensor(sin_addr, rope_),
                            t1(sc_.pos_buf, DType::I32, UPOS),
                            t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, kv_slots),
                            t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, kv_slots),
                        };
                        const uint32_t s_kvr[3] = {f32_bits(kNormEps), uint32_t(kWinCap), fold_sf0};
                        const int tt_kvr[7] = {-1, pt(8), -1, -1, kTagPosBuf, pt(9), pt(10)};
                        cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit_swa, t_kvr, s_kvr, UT, sob_kv_src, cred_kv_src, sob_w4, 24,
                                                    std::span<const int>(tt_kvr), st_sf_pos2);
                    } else {
                        DirectTpcTensor t_kvr[6] = {
                            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                            t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
                            rope_tensor(cos_addr, rope_, 0x3f800000u),
                            rope_tensor(sin_addr, rope_),
                            t1(sc_.pos_buf, DType::I32, UPOS),
                            t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, kv_slots),
                        };
                        const uint32_t s_kvr[4] = {f32_bits(kNormEps), qm_win, uint32_t(kWinCap), fold_sf0};
                        const int tt_kvr[6] = {-1, pt(8), -1, -1, kTagPosBuf, pt(9)};
                        cred_w4 += sob.add_tpc_into(pl, k_.kv_norm_rope_commit, t_kvr, s_kvr, UT, sob_kv_src, cred_kv_src, sob_w4, 24,
                                                    std::span<const int>(tt_kvr), st_sf_pos3);
                    }
                }
            } else {
                if (kv_.compact_win) {
                    DirectTpcTensor t_qd[5] = {
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                        t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, kv_slots),
                        t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, kv_slots),
                        t1(sc_.pos_buf, DType::I32, UPOS),
                        t_idx_pt_legacy(sc_.pos_buf),
                    };
                    const uint32_t s_qd[4] = {1u, uint32_t(kWinCap), 0u, fold_sf0};
                    const int tt_qd5[5] = {-1, -1, -1, kTagPosBuf, -1};
                    cred_w4 += sob.add_tpc_into(pl, k_.kv_commit_f4, t_qd, s_qd, UT, sob_kv_src, cred_kv_src, sob_w4, 24, tt_qd5, st_sf_pos3);
                } else {
                    DirectTpcTensor t_qd[3] = {
                        t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                        t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, kv_slots),
                        t1(sc_.pos_buf, DType::I32, UPOS),
                    };
                    const uint32_t s_qd[4] = {qm_win, uint32_t(kWinCap), 0u, fold_sf0};
                    const int tt_qd3[3] = {-1, -1, kTagPosBuf};
                    cred_w4 += sob.add_tpc_into(pl, k_.kv_commit, t_qd, s_qd, UT, sob_kv_src, cred_kv_src, sob_w4, 24, tt_qd3, st_sf_pos3);
                }
            }

            if (use_hbm_fp8_dense_) {
                const uint32_t s_qrp_f8[4] = {s_qrp[0], s_qrp[1], s_qrp[2], hilo_wqb ? 1u : 0u};
                DirectTpcTensor t_qrp[6] = {
                    t3(sc_.q, DType::BF16, kHeadDim, H_loc, hm_wqb * UT),
                    t2(f8_wqb_scale_addr_[l], DType::F32, kHeadDim, H_loc),
                    t2(sc_.dense_x_scale, DType::F32, 64, UT),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                };
                const int tt_qrp[6] = {-1, pt(13), -1, -1, -1, kTagPosBuf};
                cred_w4 += sob.add_tpc_into(pl, k_.q_rescale_rope, t_qrp, s_qrp_f8, H_loc * UT, sob_wqb, cred_wqb, sob_w4, 24,
                                            std::span<const int>(tt_qrp));
            } else {
                DirectTpcTensor t_qrp[4] = {
                    t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                };
                const int tt_qrp4[4] = {-1, -1, -1, kTagPosBuf};
                cred_w4 += sob.add_tpc_into(pl, k_.rope_64, t_qrp, s_qrp, H_loc * UT, sob_wqb, cred_wqb, sob_w4, 24, tt_qrp4);
            }
            sob.last_sob = sob_w4;
            sob.last_credits = cred_w4;
        } else {
        const int sob_w1 = sob.next_sob++;
        uint32_t cred_w1 = 0;
        const bool use_merged_wqkv = use_bf16_wqkv_ && (UT > 12u);
        if (use_hbm_bf16_dense_) {
            const MmeTemplate& tmpl_qa = use_bf16_wqkv_
                ? pick_ver_mme(mme_wqa_s1792_t6_, mme_wqa_s1792_t12_, mme_wqa_t24_, mme_wqa_t48_, mme_wqa_t96_, mme_p_wqa_128_)
                : pick_ver_mme(mme_wqa_t6_, mme_wqa_t12_, mme_wqa_t24_, mme_wqa_t48_, mme_wqa_t96_, mme_p_wqa_128_);
            const MmeTemplate& tmpl_kv = use_bf16_wqkv_
                ? pick_ver_mme(mme_wkv_s1792_t6_, mme_wkv_s1792_t12_, mme_wkv_t24_, mme_wkv_t48_, mme_wkv_t96_, mme_p_wkv_128_)
                : pick_ver_mme(mme_wkv_t6_, mme_wkv_t12_, mme_wkv_t24_, mme_wkv_t48_, mme_wkv_t96_, mme_p_wkv_128_);
            const MmeTemplate& tmpl_wqkv = pick_ver_mme(mme_wqkv_t6_, mme_wqkv_t12_, mme_wqkv_t24_, mme_wqkv_t48_, mme_wqkv_t96_, mme_p_wqkv_128_);
            if (use_merged_wqkv) {
                cred_w1 += sob.add_mme_into(pl, tmpl_wqkv, sc_.x_norm, bf16_wqa_addr_[l], sc_.x_ffn_f8,
                                            sob_xnorm, cred_xnorm, sob_w1);
            } else {
                cred_w1 += sob.add_mme_into(pl, tmpl_qa, sc_.x_norm, bf16_wqa_addr_[l], sc_.qr, sob_xnorm, cred_xnorm, sob_w1);
                cred_w1 += sob.add_mme_into(pl, tmpl_kv, sc_.x_norm, bf16_wkv_addr_[l], sc_.kv_cur, -1, 0, sob_w1);
            }
        } else {
            DirectTpcTensor t_qa[4] = {
                t3(sc_.x_norm, DType::BF16, kDim, 1, UT),
                t3(shared_w_->addr(lp + ".attn.wq_a.w"), DType::U8, kQLora, kDim, 1),
                t3(shared_w_->addr(lp + ".attn.wq_a.s"), DType::U8, kQLora, kDim / 32, 1),
                t3(sc_.qr, DType::BF16, kQLora, 1, UT),
            };
            cred_w1 += sob.add_tpc_into(pl, k_.mxfp8_gemm_b, t_qa, {}, 5u * tb4, sob_xnorm, cred_xnorm, sob_w1);

            DirectTpcTensor t_kv[4] = {
                t3(sc_.x_norm, DType::BF16, kDim, 1, UT),
                t3(shared_w_->addr(lp + ".attn.wkv.w"), DType::U8, kHeadDim, kDim, 1),
                t3(shared_w_->addr(lp + ".attn.wkv.s"), DType::U8, kHeadDim, kDim / 32, 1),
                t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
            };
            cred_w1 += sob.add_tpc_into(pl, k_.mxfp8_gemm_b, t_kv, {}, 2u * tb4, -1, 0, sob_w1);
        }

        const int sob_w2 = sob.next_sob++;
        uint32_t cred_w2 = 0;
        DirectTpcTensor t_qn[3] = {
            use_merged_wqkv ? t2(sc_.x_ffn_f8, DType::BF16, kQLora, UT) : t2(sc_.qr, DType::BF16, kQLora, UT),
            t1(shared_w_->addr(lp + ".attn.q_norm"), DType::BF16, kQLora),
            t2(sc_.qr, DType::BF16, kQLora, UT),
        };
        if (use_merged_wqkv) t_qn[0].strides[1] = uint32_t(kQLora + kHeadDim);
        cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_qn, s_qn, UT, sob_w1, cred_w1, sob_w2);

        DirectTpcTensor t_kvn[3] = {
            use_merged_wqkv ? t2(sc_.x_ffn_f8 + uint64_t(kQLora) * 2ull, DType::BF16, kHeadDim, UT)
                            : t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            t1(shared_w_->addr(lp + ".attn.kv_norm"), DType::BF16, kHeadDim),
            t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
        };
        if (use_merged_wqkv) t_kvn[0].strides[1] = uint32_t(kQLora + kHeadDim);
        cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_kvn, s_qn, UT,
                                    use_merged_wqkv ? sob_w1 : -1, use_merged_wqkv ? cred_w1 : 0u, sob_w2);

        int sob_qrf8 = sob_w2;
        uint32_t cred_qrf8 = cred_w2;
        if (use_hbm_fp8_dense_) {
            sob_qrf8 = sob.next_sob++;
            DirectTpcTensor t_qc[2] = {t2(sc_.qr, DType::BF16, kQLora, UT), t2(sc_.act_f8, DType::U8, kQLora, UT)};
            const uint32_t s_qc[1] = {f32_bits(1.0f)};  // bias_a = 7
            cred_qrf8 = sob.add_tpc_into(pl, k_.bf16_to_f8, t_qc, s_qc, 5u * UT, sob_w2, cred_w2, sob_qrf8);
        }
        const int sob_w3 = sob.next_sob++;
        uint32_t cred_w3 = 0;
        if (use_hbm_fp8_dense_) {
            cred_w3 += sob.add_mme_into(pl, pick_ver_f8_op(g_wqb, false), sc_.act_f8, bf16_wqb_addr_[l], sc_.q,
                                        sob_qrf8, cred_qrf8, sob_w3);
        } else if (use_hbm_bf16_dense_) {
            const MmeTemplate& tmpl_qb = use_tp4_dense_
                                             ? ((T == 8 && mme_wqb_tp4_t8_.signal_count > 0)
                                                    ? mme_wqb_tp4_t8_
                                                    : pick_ver_mme(mme_wqb_tp4_t6_, mme_wqb_tp4_t12_, mme_wqb_tp4_t24_, mme_wqb_tp4_t48_, mme_wqb_tp4_t96_, mme_p_wqb_tp4_128_))
                                             : ((T == 8 && mme_wqb_t8_.signal_count > 0)
                                                    ? mme_wqb_t8_
                                                    : pick_ver_mme(mme_wqb_t6_, mme_wqb_t12_, mme_wqb_t24_, mme_wqb_t48_, mme_wqb_t96_, mme_p_wqb_128_));
            cred_w3 += sob.add_mme_into(pl, tmpl_qb, sc_.qr, bf16_wqb_addr_[l], sc_.q, sob_w2, cred_w2, sob_w3);
        } else {
            DirectTpcTensor t_qb[4] = {
                t3(sc_.qr, DType::BF16, kQLora, 1, UT),
                t3(shared_w_->addr(lp + ".attn.wq_b.w"), DType::U8, Wqb_N, kQLora, 1),
                t3(shared_w_->addr(lp + ".attn.wq_b.s"), DType::U8, Wqb_N, kQLora / 32, 1),
                t3(sc_.q, DType::BF16, Wqb_N, 1, UT),
            };
            cred_w3 += sob.add_tpc_into(pl, k_.mxfp8_gemm_b, t_qb, {}, (Wqb_N / 256u) * tb4, sob_w2, cred_w2, sob_w3);
        }

        DirectTpcTensor t_kvrp[4] = {
            t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
            rope_tensor(cos_addr, rope_, 0x3f800000u),
            rope_tensor(sin_addr, rope_),
            t1(sc_.pos_buf, DType::I32, UPOS),
        };
        const int tt_kvrp[4] = {-1, -1, -1, kTagPosBuf};
        cred_w3 += sob.add_tpc_into(pl, k_.rope_64, t_kvrp, s_qrp, UT,
                                    (use_hbm_bf16_dense_ && !use_hbm_fp8_dense_) ? sob_w2 : -1,
                                    (use_hbm_bf16_dense_ && !use_hbm_fp8_dense_) ? cred_w2 : 0u, sob_w3, 24, tt_kvrp);

        const int sob_w4 = sob.next_sob++;
        uint32_t cred_w4 = 0;
        if (use_hbm_bf16_dense_ && ratio > 0 && kv_src >= 0) {
            // Overlap compressor MME projections (reading x_norm, already ready since sob_xnorm) with Wave 4 TPC!
            pl.end_mme_stage();
            if (ratio == 1) {
                const MmeTemplate& tmpl_cb = pick_ver_mme(mme_comp_bf16_t6_, mme_comp_bf16_t12_,
                                                          mme_comp_bf16_t24_, mme_comp_bf16_t48_, mme_comp_bf16_t96_, mme_p_comp_bf16_128_);
                cred_w4 += sob.add_mme_into(pl, tmpl_cb, sc_.x_norm, shared_w_->addr(lp + ".comp.wkv"),
                                            sc_.latent, sob_w3, cred_w3, sob_w4);
            } else if (use_comp_pair_) {
                const MmeTemplate& tmpl_cpp = (T == 8 && mme_comp_pair_t8_.signal_count > 0)
                    ? mme_comp_pair_t8_
                    : pick_ver_mme(mme_comp_pair_t6_, mme_comp_pair_t12_, mme_comp_pair_t24_, mme_comp_pair_t48_, mme_comp_pair_t96_, mme_p_comp_pair_128_);
                cred_w4 += sob.add_mme_into(pl, tmpl_cpp, sc_.x_norm, shared_w_->addr(lp + ".comp.wkv"),
                                            sc_.comp_ckv_save[kv_src], sob_w3, cred_w3, sob_w4);
            } else {
                const MmeTemplate& tmpl_cp = (T == 8 && mme_comp_t8_.signal_count > 0)
                    ? mme_comp_t8_
                    : pick_ver_mme(mme_comp_t6_, mme_comp_t12_, mme_comp_t24_, mme_comp_t48_, mme_comp_t96_, mme_p_comp_128_);
                cred_w4 += sob.add_mme_into(pl, tmpl_cp, sc_.x_norm, shared_w_->addr(lp + ".comp.wkv"),
                                            sc_.comp_ckv_save[kv_src], sob_w3, cred_w3, sob_w4);
                cred_w4 += sob.add_mme_into(pl, tmpl_cp, sc_.x_norm, shared_w_->addr(lp + ".comp.wgate"),
                                            sc_.comp_csc_save[kv_src], -1, 0, sob_w4);
            }
            pl.end_mme_stage();
        }
        DirectTpcTensor t_qrp[4] = {
            t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
            rope_tensor(cos_addr, rope_, 0x3f800000u),
            rope_tensor(sin_addr, rope_),
            t1(sc_.pos_buf, DType::I32, UPOS),
        };
        const int tt_qrp4[4] = {-1, -1, -1, kTagPosBuf};
        cred_w4 += sob.add_tpc_into(pl, k_.rope_64, t_qrp, s_qrp, H_loc * UT, sob_w3, cred_w3, sob_w4, 24, tt_qrp4);

        if (kv_.compact_win) {
            DirectTpcTensor t_qd[5] = {
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, kv_slots),
                t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, kv_slots),
                t1(sc_.pos_buf, DType::I32, UPOS),
                t_idx_pt_legacy(sc_.pos_buf),
            };
            const uint32_t s_qd[4] = {1u, uint32_t(kWinCap), 0u, fold_sf0};
            const int tt_qd5[5] = {-1, -1, -1, kTagPosBuf, -1};
            cred_w4 += sob.add_tpc_into(pl, k_.kv_commit_f4, t_qd, s_qd, UT, -1, 0, sob_w4, 24, tt_qd5, st_sf_pos3);
        } else {
            DirectTpcTensor t_qd[3] = {
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, kv_slots),
                t1(sc_.pos_buf, DType::I32, UPOS),
            };
            const uint32_t s_qd[4] = {qm_win, uint32_t(kWinCap), 0u, fold_sf0};
            const int tt_qd3[3] = {-1, -1, kTagPosBuf};
            cred_w4 += sob.add_tpc_into(pl, k_.kv_commit, t_qd, s_qd, UT, -1, 0, sob_w4, 24, tt_qd3, st_sf_pos3);
        }
        sob.last_sob = sob_w4;
        sob.last_credits = cred_w4;
        }
    }
    } // end if (!(p4_fused_ver && !use_mme_hcmix))

    // 4. Multi-token K=6 Compressor (saving raw ckv/csc directly into comp_ckv_save/csc_save for zero-copy rollback!) + Indexer
    if (ratio > 0 && (kv_src >= 0 || is_idx_src)) {
        const uint32_t max_cmp = uint32_t((kv_owner < 3) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);

        // Phase 8 W2.3: Partitioned c1_pre_idx_a DAG (UT=6, 8 indexer-source layers L2,8,14,20,24,28,32,36):
        //   - MME: d_idxqb_t6 runs FIFO right after d_comp_t6 (hiding inside compressor/rmsnorm!), then p_idxwk_64!
        //   - TPC 12..23 (fence=2): rope_64(iq) -> kv_commit(iq) -> bf16_gemm4(iw) runs IN PARALLEL with
        //   - TPC 0..11  (fence=3): compressor/rmsnorm(latent) -> (rmsnorm(ik) || rope(latent)) ->
        //                           (rope(ik) || kv_commit_f4(latent)) -> (kv_commit_f4(ik) || kv_commit(mirror))!
        const bool par_idx_a = (idx_split == 1) && is_idx_src && run_idx_score && (kv_src >= 0) &&
                               (B_local == 1) && !single_slot_t12 && (UT == 6u) &&
                               use_hbm_bf16_dense_ && !use_fp8_idxqb_ && (bf16_idxqb_addr_[l] != 0) &&
                               !kv_.host_offload && !fold_bucket;
        if (par_idx_a) {
            const uint32_t s_eps[1] = {f32_bits(kNormEps)};
            const uint32_t lat_pos_off = uint32_t(1 - ratio);
            const uint32_t lat_slot_mode = (ratio == 2) ? 1u : 0u;
            const int sob_in = sob.last_sob;
            const uint32_t cred_in = sob.last_credits;

            // MME: d_idxqb_t6 immediately after d_comp (sc_.qr already ready since sob_qn!)
            const int sob_iqb = sob.next_sob++;
            const MmeTemplate& tmpl_iqb = pick_ver_mme(mme_idxqb_t6_, mme_idxqb_t12_, mme_idxqb_t24_, mme_idxqb_t48_, mme_idxqb_t96_, mme_p_idxqb_128_);
            const uint32_t cred_iqb = sob.add_mme_into(pl, tmpl_iqb, sc_.qr, bf16_idxqb_addr_[l], sc_.iq, -1, 0u, sob_iqb);
            pl.end_mme_stage();

            // TPC 0..5 (fence=3): compressor (ratio==2, TPC 0) or rmsnorm(latent) (ratio==1, TPC 0..5)
            const int sob_cp = sob.next_sob++;
            uint32_t cred_cp = 0u;
            if (ratio == 1) {
                DirectTpcTensor t_cn[3] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, UT),
                    t1(shared_w_->addr(lp + ".comp.norm"), DType::BF16, kHeadDim),
                    t2(sc_.latent, DType::BF16, kHeadDim, UT),
                };
                cred_cp = sob.add_tpc_into(pl, k_.rmsnorm, t_cn, s_eps, UT, sob_in, cred_in, sob_cp, 6u, {}, {}, /*override_fence=*/3, 0u);
            } else {
                const uint64_t ckv_dst = sc_.comp_ckv_save[kv_src];
                const uint64_t csc_dst = use_comp_pair_ ? (ckv_dst + uint64_t(kHeadDim) * 4ull) : sc_.comp_csc_save[kv_src];
                DirectTpcTensor t_cp[7] = {
                    t2(ckv_dst, DType::F32, kHeadDim, UT),
                    t2(csc_dst, DType::F32, kHeadDim, UT),
                    t3(kv_.comp_kv_state_addr[kv_src], DType::F32, kHeadDim, 2, kv_slots),
                    t3(kv_.comp_sc_state_addr[kv_src], DType::F32, kHeadDim, 2, kv_slots),
                    t1(shared_w_->addr(lp + ".comp.norm"), DType::BF16, kHeadDim),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t2(sc_.latent, DType::BF16, kHeadDim, UT),
                };
                if (use_comp_pair_) {
                    t_cp[0].strides[1] = 2u * uint32_t(kHeadDim);
                    t_cp[1].strides[1] = 2u * uint32_t(kHeadDim);
                }
                const uint32_t s_cp[3] = {f32_bits(kNormEps), 0u, fold_sf0};
                const int tt_cp[7] = {-1, -1, -1, -1, -1, kTagPosBuf, -1};
                cred_cp = sob.add_tpc_into(pl, k_.compressor, t_cp, s_cp, UB, sob_in, cred_in, sob_cp, 1u, tt_cp, st_sf_pos2, /*override_fence=*/3, 0u);
            }

            // MME: p_idxwk_64 waits sob_cp -> sob_iwk
            const int sob_iwk = sob.next_sob++;
            const uint32_t cred_iwk = sob.add_mme_into(pl, mme_p_idxwk_64_, sc_.latent, shared_w_->addr(lp + ".idx.wk"), sc_.ik_new,
                                                       sob_cp, cred_cp, sob_iwk);

            // TPC 12..23 (fence=2): iq RoPE -> iq quant -> iw proj (single wait on sob_iqb; FIFO on identical TPC 12..23!)
            DirectTpcTensor t_iqrp[4] = {
                t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, UPOS),
            };
            const uint32_t s_iqrp[3] = {0u, 1u, 0u};
            const int tt_iqrp4[4] = {-1, -1, -1, kTagPosBuf};
            pl.add_tpc_grid(k_.rope_64, t_iqrp, s_iqrp, {uint32_t(kIdxHeads) * UT, 1, 1, 1, 1}, 0, 12u,
                            sob_iqb, cred_iqb, /*sig_sob=*/-1, 0xa, tt_iqrp4, 0, {}, /*override_fence=*/2, 12u);
            if (qm_idx != 0) {
                DirectTpcTensor t_iqq[3] = {
                    t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UT),
                    t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UT),
                    t1(sc_.pos_buf, DType::I32, 1),
                };
                const uint32_t s_iqq[4] = {qm_idx, 0u, 2u, kSlotFoldLegacy};
                const int tt_iqq[3] = {-1, -1, kTagPosBuf};
                pl.add_tpc_grid(k_.kv_commit, t_iqq, s_iqq, {uint32_t(kIdxHeads) * UT, 1, 1, 1, 1}, 0, 12u,
                                -1, 0u, /*sig_sob=*/-1, 0xa, tt_iqq, 0, {}, /*override_fence=*/2, 12u);
            }
            DirectTpcTensor t_iwp[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(shared_w_->addr(lp + ".idx.wproj"), DType::BF16, kDim, kIdxHeads),
                t2(sc_.iw, DType::F32, kIdxHeads, UT),
            };
            const uint32_t s_iwp[1] = {f32_bits(kIdxWeightScale)};
            pl.add_tpc_grid(k_.bf16_gemm4, t_iwp, s_iwp, {uint32_t(kIdxHeads) * tb4, 1, 1, 1, 1}, 0, 12u,
                            -1, 0u, /*sig_sob=*/-1, 0xa, {}, 0, {}, /*override_fence=*/2, 12u);

            // TPC 0..11 (fence=3): (rmsnorm(ik) [0..5] || rope(latent) [6..11]) -> sob_la
            const int sob_la = sob.next_sob++;
            uint32_t cred_la = 0u;
            DirectTpcTensor t_ikn[3] = {
                t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                t1(shared_w_->addr(lp + ".idx.k_norm"), DType::BF16, kIdxDim),
                t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
            };
            cred_la += sob.add_tpc_into(pl, k_.rmsnorm, t_ikn, s_eps, UT, sob_iwk, cred_iwk, sob_la, 6u, {}, {}, /*override_fence=*/3, 0u);
            DirectTpcTensor t_lrp[4] = {
                t3(sc_.latent, DType::BF16, kHeadDim, 1, UT),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, UPOS),
            };
            const uint32_t s_lrp[3] = {0u, uint32_t(ratio), lat_pos_off};
            const int tt_lrp[4] = {-1, -1, -1, kTagPosBuf};
            cred_la += sob.add_tpc_into(pl, k_.rope_64, t_lrp, s_lrp, UT, -1, 0u, sob_la, 6u, tt_lrp, {}, /*override_fence=*/3, 6u);

            // TPC 0..11 (fence=3): (rope(ik) [0..5] || kv_commit(latent) [6..11]) -> sob_lb
            const int sob_lb = sob.next_sob++;
            uint32_t cred_lb = 0u;
            DirectTpcTensor t_ikrp[4] = {
                t3(sc_.ik_new, DType::BF16, kIdxDim, 1, UT),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, UPOS),
            };
            const uint32_t s_ikrp[3] = {0u, uint32_t(ratio), lat_pos_off};
            const int tt_ikrp[4] = {-1, -1, -1, kTagPosBuf};
            cred_lb += sob.add_tpc_into(pl, k_.rope_64, t_ikrp, s_ikrp, UT, sob_la, cred_la, sob_lb, 6u, tt_ikrp, {}, /*override_fence=*/3, 0u);
            if (kv_.compact_cmp) {
                const uint32_t hbm_cmp = uint32_t(solo_cmp ? kv_.solo_cmp_cap(kv_src) : kv_.cmp_hbm_cap(kv_src));
                DirectTpcTensor t_lc[5] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, UT),
                    t3(solo_cmp ? kv_.solo_cmp_addr(kv_src) : kv_.cmp_kv_addr[kv_src], DType::U8, 256u, hbm_cmp, kv_slots),
                    t3(solo_cmp ? kv_.solo_cmp_sc_addr(kv_src) : kv_.cmp_kv_sc_addr[kv_src], DType::U8, 32u, hbm_cmp, kv_slots),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t_idx_pt_legacy(sc_.pos_buf),
                };
                const uint32_t s_lc[4] = {qm_cmp, 0u, lat_slot_mode, fold_sf0};
                const int tt_lc5[5] = {-1, -1, -1, kTagPosBuf, -1};
                cred_lb += sob.add_tpc_into(pl, k_.kv_commit_f4, t_lc, s_lc, UT, -1, 0u, sob_lb, 6u, tt_lc5, st_sf_pos3, /*override_fence=*/3, 6u);
            } else {
                DirectTpcTensor t_lc[3] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, UT),
                    t3(kv_.cmp_kv_addr[kv_src], DType::BF16, kHeadDim, max_cmp, kv_slots),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                };
                const uint32_t s_lc[4] = {qm_cmp, 0u, lat_slot_mode, fold_sf0};
                const int tt_lc3[3] = {-1, -1, kTagPosBuf};
                cred_lb += sob.add_tpc_into(pl, k_.kv_commit, t_lc, s_lc, UT, -1, 0u, sob_lb, 6u, tt_lc3, st_sf_pos3, /*override_fence=*/3, 6u);
            }

            // TPC 0..11 (fence=3): (kv_commit(ik) [0..5] || kv_commit(mirror) [6..11]) -> plan completion (-1)!
            if (kv_.compact_idx) {
                DirectTpcTensor t_ikc[5] = {
                    t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                    t_idx_data_commit(kv_, kv_src, 0, kv_slots),
                    t_idx_sc_commit(kv_, kv_src, 0, kv_slots),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t_idx_pt(kv_, kv_src, sc_.pos_buf),
                };
                const uint32_t idx_sf = kv_.paged_idx ? ((k_ver > 6) ? slot_fold_const(0) : 6u) : kSlotFoldLegacy;
                const uint32_t s_ikc[4] = {3u, 0u, lat_slot_mode, idx_sf};
                const int tt_ikc5[5] = {-1, -1, -1, kTagPosBuf, -1};
                pl.add_tpc_grid(k_.kv_commit_f4, t_ikc, s_ikc, {UT, 1, 1, 1, 1}, 0, 6u,
                                sob_lb, cred_lb, /*sig_sob=*/-1, 0xa, tt_ikc5, 0, st_sf_pos3, /*override_fence=*/3, 0u);
                if (kv_.index_mirror && !kv_.stream_idx_mirror) {
                    DirectTpcTensor t_im[3] = {
                        t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                        t3(kv_.idx_mirror(kv_src), DType::BF16, kIdxDim, max_cmp, 1u),
                        t1(sc_.pos_buf, DType::I32, UPOS),
                    };
                    const uint32_t s_im[4] = {qm_idx, 0u, lat_slot_mode, kSlotFoldLegacy};
                    const int tt_im[3] = {-1, -1, kTagPosBuf};
                    pl.add_tpc_grid(k_.kv_commit, t_im, s_im, {UT, 1, 1, 1, 1}, 0, 6u,
                                    -1, 0u, /*sig_sob=*/-1, 0xa, tt_im, 0, {}, /*override_fence=*/3, 6u);
                }
            } else {
                DirectTpcTensor t_ikc[3] = {
                    t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                    t3(kv_.idx_k_addr[kv_src], DType::BF16, kIdxDim, max_cmp, kv_slots),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                };
                const uint32_t s_ikc[4] = {qm_idx, 0u, lat_slot_mode, fold_sf0};
                const int tt_ikc3[3] = {-1, -1, kTagPosBuf};
                pl.add_tpc_grid(k_.kv_commit, t_ikc, s_ikc, {UT, 1, 1, 1, 1}, 0, 6u,
                                sob_lb, cred_lb, /*sig_sob=*/-1, 0xa, tt_ikc3, 0, st_sf_pos3, /*override_fence=*/3, 0u);
            }
            return;
        }

        if (kv_src >= 0) {
            const uint32_t s_one[1] = {f32_bits(1.0f)};
            const uint32_t s_eps[1] = {f32_bits(kNormEps)};
            if (ratio == 1) {
                if (!use_hbm_bf16_dense_) {
                    DirectTpcTensor t_cw[3] = {
                        t2(sc_.x_norm, DType::BF16, kDim, UT),
                        t2(shared_w_->addr(lp + ".comp.wkv"), DType::BF16, kDim, kHeadDim),
                        t2(sc_.latent, DType::BF16, kHeadDim, UT),
                    };
                    sob.add_tpc(pl, k_.bf16_gemv_bf16, t_cw, s_one, uint32_t(kHeadDim) * UT);
                }
                DirectTpcTensor t_cn[3] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, UT),
                    t1(shared_w_->addr(lp + ".comp.norm"), DType::BF16, kHeadDim),
                    t2(sc_.latent, DType::BF16, kHeadDim, UT),
                };
                sob.add_tpc(pl, k_.rmsnorm, t_cn, s_eps, UT);
            } else {
                // Layers 2, 8, 14 (kv_src = 0, 1, 2): ckv_dst/csc_dst already computed via overlapped MME when use_hbm_bf16_dense_!
                const uint64_t ckv_dst = sc_.comp_ckv_save[kv_src];
                const uint64_t csc_dst = sc_.comp_csc_save[kv_src];
                if (!use_hbm_bf16_dense_) {
                    DirectTpcTensor t_cw[3] = {
                        t2(sc_.x_norm, DType::BF16, kDim, UT),
                        t2(shared_w_->addr(lp + ".comp.wkv"), DType::BF16, kDim, kHeadDim),
                        t2(ckv_dst, DType::F32, kHeadDim, UT),
                    };
                    sob.add_tpc(pl, k_.bf16_gemm4, t_cw, s_one, uint32_t(kHeadDim) * tb4);
                    DirectTpcTensor t_cg[3] = {
                        t2(sc_.x_norm, DType::BF16, kDim, UT),
                        t2(shared_w_->addr(lp + ".comp.wgate"), DType::BF16, kDim, kHeadDim),
                        t2(csc_dst, DType::F32, kHeadDim, UT),
                    };
                    sob.add_tpc(pl, k_.bf16_gemm4, t_cg, s_one, uint32_t(kHeadDim) * tb4);
                }

                // Multi-token K_per=6/3 sequential per-stream compressor (grid = 24u on fold_bucket to cover B=16..32!)
                const uint64_t csc_cp_in = use_comp_pair_ ? (ckv_dst + uint64_t(kHeadDim) * 4ull) : csc_dst;
                DirectTpcTensor t_cp[7] = {
                    t2(ckv_dst, DType::F32, kHeadDim, UT),
                    t2(csc_cp_in, DType::F32, kHeadDim, UT),
                    t3(kv_.comp_kv_state_addr[kv_src], DType::F32, kHeadDim, 2, kv_slots),
                    t3(kv_.comp_sc_state_addr[kv_src], DType::F32, kHeadDim, 2, kv_slots),
                    t1(shared_w_->addr(lp + ".comp.norm"), DType::BF16, kHeadDim),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t2(sc_.latent, DType::BF16, kHeadDim, UT),
                };
                if (use_comp_pair_) {
                    t_cp[0].strides[1] = 2u * uint32_t(kHeadDim);
                    t_cp[1].strides[1] = 2u * uint32_t(kHeadDim);
                }
                const uint32_t s_cp[3] = {f32_bits(kNormEps), 0u, fold_sf0};
                const int tt_cp[7] = {-1, -1, -1, -1, -1, kTagPosBuf, -1};
                sob.add_tpc(pl, k_.compressor, t_cp, s_cp, fold_bucket ? 24u : UB, false, -2, 0, 24, tt_cp, st_sf_pos2);
            }
        }

        bool latent_committed = false;
        if (is_idx_src) {
            const uint32_t s_one[1] = {f32_bits(1.0f)};
            const uint32_t s_eps[1] = {f32_bits(kNormEps)};
            const uint32_t lat_pos_off = uint32_t(1 - ratio);
            const uint32_t lat_slot_mode = (ratio == 2) ? 1u : 0u;

            if (kv_src >= 0) {
                if (use_hbm_bf16_dense_) {
                    // Direct MME idx.wk [64/128, 512] @ [128, 512]^T -> [64/128, 128] BF16 (rows 0..UT-1 bit-exact!)
                    const MmeTemplate& tmpl_iwk = (UT <= 64u) ? mme_p_idxwk_64_ : mme_p_idxwk_128_;
                    sob.add_mme(pl, tmpl_iwk, sc_.latent, shared_w_->addr(lp + ".idx.wk"), sc_.ik_new);
                } else {
                    DirectTpcTensor t_iwk[3] = {
                        t2(sc_.latent, DType::BF16, kHeadDim, UT),
                        t2(shared_w_->addr(lp + ".idx.wk"), DType::BF16, kHeadDim, kIdxDim),
                        t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                    };
                    sob.add_tpc(pl, k_.bf16_gemv_bf16, t_iwk, s_one, uint32_t(kIdxDim) * UT);
                }

                // Overlap (ik_norm, latent_rope) and (ik_rope, cmp_commit) across 24 TPCs!
                const int sob_la = sob.next_sob++;
                uint32_t cred_la = 0;
                DirectTpcTensor t_ikn[3] = {
                    t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                    t1(shared_w_->addr(lp + ".idx.k_norm"), DType::BF16, kIdxDim),
                    t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                };
                cred_la += sob.add_tpc_into(pl, k_.rmsnorm, t_ikn, s_eps, UT, sob.last_sob, sob.last_credits, sob_la);

                DirectTpcTensor t_lrp[4] = {
                    t3(sc_.latent, DType::BF16, kHeadDim, 1, UT),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                };
                const uint32_t s_lrp[3] = {0u, uint32_t(ratio), lat_pos_off};
                const int tt_lrp[4] = {-1, -1, -1, kTagPosBuf};
                cred_la += sob.add_tpc_into(pl, k_.rope_64, t_lrp, s_lrp, UT, -1, 0, sob_la, 24, tt_lrp);

                const int sob_lb = sob.next_sob++;
                uint32_t cred_lb = 0;
                DirectTpcTensor t_ikrp[4] = {
                    t3(sc_.ik_new, DType::BF16, kIdxDim, 1, UT),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                };
                const uint32_t s_ikrp[3] = {0u, uint32_t(ratio), lat_pos_off};
                const int tt_ikrp[4] = {-1, -1, -1, kTagPosBuf};
                cred_lb += sob.add_tpc_into(pl, k_.rope_64, t_ikrp, s_ikrp, UT, sob_la, cred_la, sob_lb, 24, tt_ikrp);

                if (kv_.compact_cmp) {
                    const uint32_t hbm_cmp = uint32_t(solo_cmp ? kv_.solo_cmp_cap(kv_src) : kv_.cmp_hbm_cap(kv_src));
                    const uint32_t cmp_mod = kv_.host_offload ? hbm_cmp : 0u;
                    DirectTpcTensor t_lc[5] = {
                        t2(sc_.latent, DType::BF16, kHeadDim, UT),
                        t3(solo_cmp ? kv_.solo_cmp_addr(kv_src) : kv_.cmp_kv_addr[kv_src], DType::U8, 256u, hbm_cmp, kv_slots),
                        t3(solo_cmp ? kv_.solo_cmp_sc_addr(kv_src) : kv_.cmp_kv_sc_addr[kv_src], DType::U8, 32u, hbm_cmp, kv_slots),
                        t1(sc_.pos_buf, DType::I32, UPOS),
                        t_idx_pt_legacy(sc_.pos_buf),
                    };
                    const uint32_t s_lc[4] = {qm_cmp, cmp_mod, lat_slot_mode, fold_sf0};
                    const int tt_lc5[5] = {-1, -1, -1, kTagPosBuf, -1};
                    cred_lb += sob.add_tpc_into(pl, k_.kv_commit_f4, t_lc, s_lc, UT, -1, 0, sob_lb, 24, tt_lc5, st_sf_pos3);
                } else {
                    DirectTpcTensor t_lc[3] = {
                        t2(sc_.latent, DType::BF16, kHeadDim, UT),
                        t3(kv_.cmp_kv_addr[kv_src], DType::BF16, kHeadDim, max_cmp, kv_slots),
                        t1(sc_.pos_buf, DType::I32, UPOS),
                    };
                    const uint32_t s_lc[4] = {qm_cmp, 0u, lat_slot_mode, fold_sf0};
                    const int tt_lc3[3] = {-1, -1, kTagPosBuf};
                    cred_lb += sob.add_tpc_into(pl, k_.kv_commit, t_lc, s_lc, UT, -1, 0, sob_lb, 24, tt_lc3, st_sf_pos3);
                }
                sob.last_sob = sob_lb;
                sob.last_credits = cred_lb;

                if (kv_.compact_idx) {
                    DirectTpcTensor t_ikc[5] = {
                        t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                        t_idx_data_commit(kv_, kv_src, 0, kv_slots),
                        t_idx_sc_commit(kv_, kv_src, 0, kv_slots),
                        t1(sc_.pos_buf, DType::I32, UPOS),
                        t_idx_pt(kv_, kv_src, sc_.pos_buf),
                    };
                    const uint32_t idx_sf = fold_bucket
                                                ? fold_sf0
                                                : (kv_.paged_idx
                                                       ? ((single_slot_t12 || (B_local == 1 && k_ver > 6)) ? slot_fold_const(0) : 6u)
                                                       : kSlotFoldLegacy);
                    const uint32_t s_ikc[4] = {3u, 0u, lat_slot_mode, idx_sf};
                    const int tt_ikc5[5] = {-1, -1, -1, kTagPosBuf, -1};
                    sob.add_tpc(pl, k_.kv_commit_f4, t_ikc, s_ikc, UT, false, -2, 0, 24, tt_ikc5, st_sf_pos3);
                    if (kv_.index_mirror && !kv_.stream_idx_mirror && B_local == 1) {
                        DirectTpcTensor t_im[3] = {
                            t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                            t3(kv_.idx_mirror(kv_src), DType::BF16, kIdxDim, max_cmp, 1u),
                            t1(sc_.pos_buf, DType::I32, UPOS),
                        };
                        const uint32_t s_im[4] = {qm_idx, 0u, lat_slot_mode, kSlotFoldLegacy};
                        const int tt_im[3] = {-1, -1, kTagPosBuf};
                        sob.add_tpc(pl, k_.kv_commit, t_im, s_im, UT, false, -2, 0, 24, tt_im);
                    }
                } else {
                    DirectTpcTensor t_ikc[3] = {
                        t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
                        t3(kv_.idx_k_addr[kv_src], DType::BF16, kIdxDim, max_cmp, kv_slots),
                        t1(sc_.pos_buf, DType::I32, UPOS),
                    };
                    const uint32_t s_ikc[4] = {qm_idx, 0u, lat_slot_mode, fold_sf0};
                    const int tt_ikc3[3] = {-1, -1, kTagPosBuf};
                    sob.add_tpc(pl, k_.kv_commit, t_ikc, s_ikc, UT, false, -2, 0, 24, tt_ikc3, st_sf_pos3);
                }
                latent_committed = true;
            }

            if (run_idx_score) {
                const std::array<int, 4> pt_iqb = {-1, pt(32), -1, -1};
                if (use_fp8_idxqb_ && bf16_idxqb_addr_[l] != 0) {
                    sob.add_mme(pl, pick_ver_f8_op(f8_idxqb_, hilo_wqb), sc_.act_f8, bf16_idxqb_addr_[l], sc_.iq,
                                false, -2, 0, pt_iqb);
                    DirectTpcTensor t_iqrp[6] = {
                        t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, hm_wqb * UT),
                        t2(f8_idxqb_scale_addr_[l], DType::F32, kIdxDim, kIdxHeads),
                        t2(sc_.dense_x_scale, DType::F32, 64, UT),
                        rope_tensor(cos_addr, rope_, 0x3f800000u),
                        rope_tensor(sin_addr, rope_),
                        t1(sc_.pos_buf, DType::I32, UPOS),
                    };
                    const uint32_t s_iqrp[4] = {0u, 1u, 0u, hilo_wqb ? 1u : 0u};
                    const int tt_iqrp[6] = {-1, pt(33), -1, -1, -1, kTagPosBuf};
                    sob.add_tpc(pl, k_.iq_rescale_rope, t_iqrp, s_iqrp, uint32_t(kIdxHeads) * UT, false, -2, 0, 24,
                                std::span<const int>(tt_iqrp));
                } else {
                    if (use_hbm_bf16_dense_ && bf16_idxqb_addr_[l] != 0) {
                        const MmeTemplate& tmpl_iqb = pick_ver_mme(mme_idxqb_t6_, mme_idxqb_t12_, mme_idxqb_t24_, mme_idxqb_t48_, mme_idxqb_t96_, mme_p_idxqb_128_);
                        sob.add_mme(pl, tmpl_iqb, sc_.qr, bf16_idxqb_addr_[l], sc_.iq, false, -2, 0, pt_iqb);
                    } else {
                        DirectTpcTensor t_iqb[4] = {
                            t3(sc_.qr, DType::BF16, kQLora, 1, UT),
                            t3(shared_w_->addr(lp + ".idx.wq_b.w"), DType::U8, 4096, kQLora, 1),
                            t3(shared_w_->addr(lp + ".idx.wq_b.s"), DType::U8, 4096, kQLora / 32, 1),
                            t3(sc_.iq, DType::BF16, 4096, 1, UT),
                        };
                        sob.add_tpc(pl, k_.mxfp8_gemm_b, t_iqb, {}, 16u * tb4);
                    }

                    DirectTpcTensor t_iqrp[4] = {
                        t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                        rope_tensor(cos_addr, rope_, 0x3f800000u),
                        rope_tensor(sin_addr, rope_),
                        t1(sc_.pos_buf, DType::I32, UPOS),
                    };
                    const uint32_t s_iqrp[3] = {0u, 1u, 0u};
                    const int tt_iqrp4[4] = {-1, -1, -1, kTagPosBuf};
                    sob.add_tpc(pl, k_.rope_64, t_iqrp, s_iqrp, uint32_t(kIdxHeads) * UT, false, -2, 0, 24, tt_iqrp4);
                }

                if (qm_idx != 0) {
                    DirectTpcTensor t_iqq[3] = {
                        t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UT),
                        t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UT),
                        t1(sc_.pos_buf, DType::I32, 1),
                    };
                    const uint32_t s_iqq[4] = {qm_idx, 0u, 2u, kSlotFoldLegacy};
                    const int tt_iqq[3] = {-1, -1, kTagPosBuf};
                    sob.add_tpc(pl, k_.kv_commit, t_iqq, s_iqq, uint32_t(kIdxHeads) * UT, false, -2, 0, 24, tt_iqq);
                }

                DirectTpcTensor t_iwp[3] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(shared_w_->addr(lp + ".idx.wproj"), DType::BF16, kDim, kIdxHeads),
                    t2(sc_.iw, DType::F32, kIdxHeads, UT),
                };
                const uint32_t s_iwp[1] = {f32_bits(kIdxWeightScale)};
                const int tt_iwp[3] = {-1, pt(34), -1};
                sob.add_tpc(pl, k_.bf16_gemm4, t_iwp, s_iwp, uint32_t(kIdxHeads) * tb4, /*is_final=*/(idx_split == 1),
                            -2, 0, 24, pre_db_patch ? std::span<const int>(tt_iwp) : std::span<const int>{});
                if (idx_split == 1) return;
            }
        }
        if (kv_src >= 0 && !latent_committed) {
            const uint32_t lat_pos_off = uint32_t(1 - ratio);
            const uint32_t lat_slot_mode = (ratio == 2) ? 1u : 0u;
            DirectTpcTensor t_lrp[4] = {
                t3(sc_.latent, DType::BF16, kHeadDim, 1, UT),
                rope_tensor(cos_addr, rope_, 0x3f800000u),
                rope_tensor(sin_addr, rope_),
                t1(sc_.pos_buf, DType::I32, UPOS),
            };
            const uint32_t s_lrp[3] = {0u, uint32_t(ratio), lat_pos_off};
            const int tt_lrp[4] = {-1, -1, -1, kTagPosBuf};
            sob.add_tpc(pl, k_.rope_64, t_lrp, s_lrp, UT, false, -2, 0, 24, tt_lrp);

            if (kv_.compact_cmp) {
                const uint32_t hbm_cmp = uint32_t(solo_cmp ? kv_.solo_cmp_cap(kv_src) : kv_.cmp_hbm_cap(kv_src));
                const uint32_t cmp_mod = kv_.host_offload ? hbm_cmp : 0u;
                DirectTpcTensor t_lc[5] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, UT),
                    t3(solo_cmp ? kv_.solo_cmp_addr(kv_src) : kv_.cmp_kv_addr[kv_src], DType::U8, 256u, hbm_cmp, kv_slots),
                    t3(solo_cmp ? kv_.solo_cmp_sc_addr(kv_src) : kv_.cmp_kv_sc_addr[kv_src], DType::U8, 32u, hbm_cmp, kv_slots),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t_idx_pt_legacy(sc_.pos_buf),
                };
                const uint32_t s_lc[4] = {qm_cmp, cmp_mod, lat_slot_mode, fold_sf0};
                const int tt_lc5[5] = {-1, -1, -1, kTagPosBuf, -1};
                sob.add_tpc(pl, k_.kv_commit_f4, t_lc, s_lc, UT, false, -2, 0, 24, tt_lc5, st_sf_pos3);
            } else {
                DirectTpcTensor t_lc[3] = {
                    t2(sc_.latent, DType::BF16, kHeadDim, UT),
                    t3(kv_.cmp_kv_addr[kv_src], DType::BF16, kHeadDim, max_cmp, kv_slots),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                };
                const uint32_t s_lc[4] = {qm_cmp, 0u, lat_slot_mode, fold_sf0};
                const int tt_lc3[3] = {-1, -1, kTagPosBuf};
                sob.add_tpc(pl, k_.kv_commit, t_lc, s_lc, UT, false, -2, 0, 24, tt_lc3, st_sf_pos3);
            }
        }
    }
    } // end if (idx_split != 2)

    if (idx_split != 4 && ratio > 0 && is_idx_src && run_idx_score) {
        const uint32_t max_cmp = uint32_t((kv_owner < 3) ? kv_.max_cmp_r2 : kv_.max_cmp_r1);
        const uint32_t dp_isc_st = (UB == 1u)
            ? dsv41_c1_idx_scores_stride(use_route3b_, sc_.idx_scores_stride, sc_.idx_scores_stride_dp)
            : sc_.idx_scores_stride_dp;
        const uint32_t dp_bmax_st = (UB == 1u) ? sc_.cand_bmax_stride : sc_.cand_bmax_stride_dp;
        const uint32_t cand_mode = (l == 20) ? 1u : ((l > 20) ? 2u : 0u);
        const bool stop_after_topk = (idx_split == 3 || idx_split == 5);
        if (idx_split == 0 || idx_split == 3) {
            const uint32_t s_isc[3] = {uint32_t(ratio), 0u, cand_mode};
            const uint32_t idx_sf = fold_bucket
                                        ? fold_sf0
                                        : (kv_.paged_idx
                                               ? ((single_slot_t12 || (B_local == 1 && k_ver > 6)) ? slot_fold_const(0) : 6u)
                                               : kSlotFoldLegacy);
            const uint32_t s_isc_v2[4] = {uint32_t(ratio), 0u, cand_mode, idx_sf};
            if (kv_.compact_idx) {
                DirectTpcTensor t_isc[9] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                    t_idx_data_quad(kv_, kv_owner, 0, kv_slots),
                    t_idx_sc_quad(kv_, kv_owner, 0, kv_slots),
                    t2(sc_.iw, DType::F32, kIdxHeads, UT),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                    t2(sc_.cand_cnt, DType::I32, 64u, UT),
                    t2(sc_.idx_scores, DType::F32, dp_isc_st, UT),
                    t_idx_pt(kv_, kv_owner, sc_.pos_buf),
                };
                const int tt_isc9[9] = {-1, -1, -1, -1, kTagPosBuf, -1, -1, -1, -1};
                sob.add_tpc(pl, k_.indexer_score_f4, t_isc, s_isc_v2, 24u * UT, false, -2, 0, 24, tt_isc9, st_sf_pos3);
            } else {
                DirectTpcTensor t_isc[7] = {
                    t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                    t3(kv_.idx_k_addr[kv_owner], DType::BF16, kIdxDim, max_cmp, UB),
                    t2(sc_.iw, DType::F32, kIdxHeads, UT),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t2(sc_.cand_blocks, DType::I32, 2048u, UT),
                    t2(sc_.cand_cnt, DType::I32, 64u, UT),
                    t2(sc_.idx_scores, DType::F32, dp_isc_st, UT),
                };
                const int tt_isc7[7] = {-1, -1, -1, kTagPosBuf, -1, -1, -1};
                sob.add_tpc(pl, k_.indexer_score, t_isc, s_isc, 24u * UT, false, -2, 0, 24, tt_isc7);
            }
        }

        const bool opt_skip_topk = (idx_split == 2 || idx_split == 5);
        if (opt_skip_topk) pl.set_opt_id(0);
        DirectTpcTensor t_p1[8] = {
            t2(sc_.idx_scores, DType::F32, dp_isc_st, UT),
            t1(sc_.pos_buf, DType::I32, UPOS),
            t2(sc_.cand_blocks, DType::I32, 2048u, UT),
            t2(sc_.cand_cnt, DType::I32, 64u, UT),
            t2(sc_.cand_bmax, DType::F32, dp_bmax_st, UT),
            t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, UT),
            t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, UT),
            t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UT),
        };
        const uint32_t s_p1_0[6] = {uint32_t(ratio), 0u, cand_mode, uint32_t(kIdxTopK), 2048u, 0u};
        const uint32_t s_p1_1[6] = {uint32_t(ratio), 0u, cand_mode, uint32_t(kIdxTopK), 2048u, 1u};
        const int tt_p1[8] = {-1, kTagPosBuf, -1, -1, -1, -1, -1, -1};
        // Route 3B + Wave 1.5 R1-2 + Wave 4A: opt_skip_topk (idx_split 2/5) on l<=20 follows idx_mme_dp_seg_/idx_mme_t6_64k
        // (+8256 bmax128 tail). Single SSOT guard enables Route 3B on both DP (UB>=2) and C1 (idx_split==5, UB==1).
        const bool r3b_p1 = dsv41_c1_route3b_active(use_route3b_, cfg_.route3b_l20_only, l, cand_mode,
                                                    sc_.idx_scores_stride_dp, k_.indexer_bmax128_filter != 0) &&
                            opt_skip_topk;
        if (r3b_p1) {
            DirectTpcTensor t_bf[3] = {
                t2(sc_.idx_scores, DType::F32, dp_isc_st, UT),
                t1(sc_.pos_buf, DType::I32, UPOS),
                t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UT),
            };
            const uint32_t s_bf[5] = {uint32_t(ratio), 0u, cand_mode, uint32_t(kIdxTopK), 2048u};
            const int tt_bf[3] = {-1, kTagPosBuf, -1};
            sob.add_tpc(pl, k_.indexer_bmax128_filter, t_bf, s_bf, 24u * UT, false, -2, 0, 24, tt_bf);
            const uint32_t s_p1_r3b_0[6] = {uint32_t(ratio), 0u, cand_mode | 0x800u, uint32_t(kIdxTopK), 2048u, 0u};
            const uint32_t s_p1_r3b_1[6] = {uint32_t(ratio), 0u, cand_mode | 0x800u, uint32_t(kIdxTopK), 2048u, 1u};
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_r3b_0, 24u * UT, false, -2, 0, 24, tt_p1);
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_r3b_1, 24u * UT, false, -2, 0, 24, tt_p1);
        } else {
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_0, 24u * UT, false, -2, 0, 24, tt_p1);
            sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_1, 24u * UT, false, -2, 0, 24, tt_p1);
        }

        DirectTpcTensor t_p2[10] = {
            t1(sc_.pos_buf, DType::I32, UPOS),
            t2(sc_.cand_blocks, DType::I32, 2048u, UT),
            t2(sc_.cand_cnt, DType::I32, 64u, UT),
            t2(sc_.cand_bmax, DType::F32, dp_bmax_st, UT),
            t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, UT),
            t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, UT),
            t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, UT),
            t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
            t2(sc_.stream_topk_val, DType::F32, kIdxTopK, UT),
            t2(sc_.stream_cand_val, DType::F32, 2048u, UT),
        };
        const bool dfly_save_after = dfly2_enabled_ && (l == 28 || l == 32 || l == 36);
        const int tt_p2[10] = {kTagPosBuf, -1, -1, -1, -1, -1, -1, -1, -1, -1};
        sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_0, UT, false, -2, 0, 24, tt_p2);
        sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_1, UT, /*is_final=*/stop_after_topk && !dfly_save_after, -2, 0, 24, tt_p2);
        if (opt_skip_topk) pl.set_opt_id(-1);

        // Phase 5 DFly2-B6: capture verify-step top-512 c_idxs at paired target layers 28, 32, 36!
        if (dfly_save_after) {
            const uint32_t m_idx = uint32_t((l - 28) / 4);
            const uint32_t max_sl = uint32_t(std::max(8, cfg_.max_slots));
            DirectTpcTensor t_sv[5] = {
                t2(sc_.h_norm, DType::BF16, kDim, UT),
                t2(sc_.dfly_prev_h, DType::BF16, kDim, max_sl),
                t3(sc_.c_idxs, DType::I32, kIdxTopK, UT, 1),
                t3(sc_.dfly_tmp_cidx, DType::I32, kIdxTopK, UT, 3),
                t1(sc_.committed_buf, DType::I32, UB),
            };
            const uint32_t s_sv[3] = {2u, m_idx, 0u};
            sob.add_tpc(pl, k_.dfly_save_state, t_sv, s_sv, 8u * UT, /*is_final=*/stop_after_topk);
        }
        if (stop_after_topk) return;
    }

    // 5. Strictly Causal Multi-Token CSA2 Sparse Attention (Direct SRAM MME QK+Softmax+PV+Fused InvRoPE!) + wo_a/wo_b + HC post
    uint64_t o_woa_act_addr = sc_.act_f8;
    uint64_t o_proj_grp_addr = sc_.o_proj_grp;
    uint64_t o_wob_act_addr = sc_.act_f8;
    uint64_t o_attn_out_addr = sc_.attn_out;
    uint64_t o_grp_bf16_addr = sc_.o_grp;
    uint64_t o_proj_bf16_addr = sc_.o_proj;
    {
        const uint64_t cmp_addr = (kv_owner >= 0)
                                      ? (solo_cmp ? kv_.solo_cmp_addr(kv_owner) : kv_.cmp_kv_addr[kv_owner])
                                      : (kv_.compact_cmp ? (solo_cmp ? kv_.solo_cmp_addr(0) : kv_.cmp_kv_addr[0])
                                                         : kv_.win_kv_addr[l]);
        const uint64_t cmp_sc_addr = (kv_owner >= 0)
                                         ? (solo_cmp ? kv_.solo_cmp_sc_addr(kv_owner) : kv_.cmp_kv_sc_addr[kv_owner])
                                         : (solo_cmp ? kv_.solo_cmp_sc_addr(0) : kv_.cmp_kv_sc_addr[0]);
        const uint32_t cmp_cap = (kv_owner >= 0)
                                     ? uint32_t(solo_cmp ? kv_.solo_cmp_cap(kv_owner) : kv_.cmp_hbm_cap(kv_owner))
                                     : (kv_.compact_cmp
                                            ? uint32_t(solo_cmp ? kv_.solo_cmp_cap(0) : kv_.cmp_hbm_cap(0))
                                            : uint32_t(kWinCap));

        const bool sram_o_f8 = use_mme_attn && use_hbm_bf16_dense_ && use_hbm_fp8_dense_ && use_p4_fused_path_;
        const bool use_c1_sram_op = use_c1_sram_oproj_ && sram_o_f8 && (B_local == 1) && !single_slot_t12;
        if (use_mme_attn && use_hbm_bf16_dense_) {
            const bool has_cmp = (ratio > 0);
            // P0 W5a + Phase 7 W1.1 fix + Wave 4A Blade 2A-4K:
            // Force att_mode=2u on ctx_bucket>=3 OR fold_bucket when tree-capable or has_cmp;
            // on linear (!c1_tree_enabled_) C1 L0/L1 (!has_cmp, UB==1, UT==6, H_loc in {8,16}) with --c1-attn-short-4k 1,
            // keep att_mode=0u (N_kv=256) so 1-pass VRF softmax + linear pack_kv activates cleanly at all contexts!
            const bool c1_linear_l01_short4k = dsv41_c1_linear_l01_short4k_eligible(
                cfg_.c1_attn_short_4k, k_.c1_attn_short_4k != 0, c1_tree_enabled_, fold_bucket,
                single_slot_t12, UB, UT, uint32_t(kVerifyK), has_cmp, H_loc);
            const uint32_t att_mode = (((ctx_bucket >= 3) && !c1_linear_l01_short4k) || fold_bucket) ? 2u : 0u;
            uint32_t N_kv = (!has_cmp || ctx_bucket == 0 || (ctx_bucket == 1 && ratio == 2)) ? 256u : 640u;
            const bool have_m2_256 = use_tp4_dense_
                ? (mme_att_qk_16_256_.signal_count > 0 && mme_att_pv_16_256_.signal_count > 0)
                : (mme_att_qk_64_256_.signal_count > 0 && mme_att_pv_64_256_.signal_count > 0);
            if (att_mode == 2u && N_kv == 256u && !have_m2_256) {
                N_kv = 640u;
            }
            const uint32_t G = (att_mode == 2u) ? UT : UB;
            const uint32_t Q_rows = (att_mode == 2u) ? H_loc : uint32_t(kVerifyK) * H_loc;
            const MmeTemplate& tmpl_qk = use_tp4_dense_
                ? ((att_mode == 2u) ? ((N_kv == 256u) ? mme_att_qk_16_256_ : mme_att_qk_16_640_)
                                    : ((N_kv == 256u) ? mme_att_qk_96_256_ : mme_att_qk_96_640_))
                : ((att_mode == 2u) ? ((N_kv == 256u) ? mme_att_qk_64_256_ : mme_att_qk_64_640_)
                                    : ((N_kv == 256u) ? mme_att_qk_384_256_ : mme_att_qk_384_640_));
            const MmeTemplate& tmpl_pv = use_tp4_dense_
                ? ((att_mode == 2u) ? ((N_kv == 256u) ? mme_att_pv_16_256_ : mme_att_pv_16_640_)
                                    : ((N_kv == 256u) ? mme_att_pv_96_256_ : mme_att_pv_96_640_))
                : ((att_mode == 2u) ? ((N_kv == 256u) ? mme_att_pv_64_256_ : mme_att_pv_64_640_)
                                    : ((N_kv == 256u) ? mme_att_pv_384_256_ : mme_att_pv_384_640_));

            // 48 MiB on-chip SRAM layout (max 44.75 MiB at 4-card FB128 / 44.25 MiB at 8-card B16 -> 100% in SRAM!)
            auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };
            uint64_t sp = align256(rt_.sram_base());
            const uint64_t sram_limit = rt_.sram_base() + rt_.sram_usable();
            const bool path1_eligible = (ctx_bucket == 3) && (att_mode == 2u) && has_cmp &&
                                        kv_.compact_cmp && !kv_.compact_win && !single_slot_t12 &&
                                        (sc_.p1_cmp_bf16 != 0ull) && (UT <= sc_.p1_cmp_bf16_max_t) &&
                                        (N_kv == 640u) && (l >= 2);
            auto try_stage_bf16_oproj = [&](uint64_t att_sram_end, uint64_t limit) {
                if (use_hbm_fp8_dense_) return;
                const uint64_t o_grp_b = uint64_t(G_loc) * uint64_t(T) * 4096ull * 2ull;
                const uint64_t o_proj_b = uint64_t(T) * uint64_t(Wob_K) * 2ull;
                const uint64_t s_base = align256(rt_.sram_base());
                const uint64_t cand_grp = align256(att_sram_end);
                if (cand_grp + o_grp_b <= limit) {
                    o_grp_bf16_addr = cand_grp;
                    if (s_base + o_proj_b <= cand_grp) {
                        o_proj_bf16_addr = s_base;
                    }
                } else if (s_base + o_proj_b <= limit) {
                    o_proj_bf16_addr = s_base;
                }
            };
            // P0-2 OUTER_LOOP batched Attention MME emitter:
            //   - N_kv=256 (att_mode=2, even count>=2, H_loc<=128): Odd/Even add_mme_pair (2w2h QK / 4w1h PV)
            //   - Single-tile dual-engine (N_kv=640, odd N_kv=256, att_mode=0 Q<=128): Auto OUTER_LOOP
            //   - Multi-tile fallback (att_mode=0 Q=384, zero B-stride single_slot_t12): per-item loop
            auto emit_attn_mme = [&](bool is_pv, const MmeTemplate& tmpl, uint32_t count,
                                     uint64_t a_base, uint64_t b_base, uint64_t c_base,
                                     uint64_t a_stride_b, uint64_t b_stride_b, uint64_t c_stride_b,
                                     int wait_sob, uint32_t wait_cred, int sig_sob,
                                     int override_fence = -1) -> uint32_t {
                const uint64_t ea = 2ull;
                const uint64_t eb = 2ull;
                const uint64_t ec = is_pv ? 2ull : 4ull;
                if (count == 1u) {
                    pl.add_mme(tmpl, a_base, b_base, c_base, 0, wait_sob, wait_cred, sig_sob,
                               {-1, -1, -1, -1}, override_fence);
                    return tmpl.signal_count;
                }
                if (att_mode == 2u && N_kv == 256u && b_stride_b > 0ull && (count % 2u) == 0u && H_loc <= 128u) {
                    if (!is_pv && tmpl.can_outer_loop() && tmpl.has_idle_engine1()) {
                        const MmeTemplate ol_pair = tmpl.with_outer_loop(
                            count / 2u,
                            uint32_t((2ull * a_stride_b) / ea),
                            uint32_t((2ull * b_stride_b) / eb),
                            uint32_t((2ull * c_stride_b) / ec),
                            /*engine0_only=*/true);
                        pl.add_mme_pair(ol_pair,
                                        a_base, b_base, c_base,
                                        a_base + a_stride_b, b_base + b_stride_b, c_base + c_stride_b,
                                        wait_sob, wait_cred, sig_sob,
                                        {-1, -1, -1, -1}, {-1, -1, -1, -1}, override_fence);
                        return 2u;
                    }
                    if (is_pv) {
                        const MmeTemplate pv4w = MmeTemplate::make_attn_pv_4w1h_single(H_loc, 256u, uint32_t(kHeadDim));
                        const MmeTemplate ol_pair = pv4w.with_outer_loop(
                            count / 2u,
                            uint32_t((2ull * a_stride_b) / ea),
                            uint32_t((2ull * b_stride_b) / eb),
                            uint32_t((2ull * c_stride_b) / ec),
                            /*engine0_only=*/true);
                        pl.add_mme_pair(ol_pair,
                                        a_base, b_base, c_base,
                                        a_base + a_stride_b, b_base + b_stride_b, c_base + c_stride_b,
                                        wait_sob, wait_cred, sig_sob,
                                        {-1, -1, -1, -1}, {-1, -1, -1, -1}, override_fence);
                        return 2u;
                    }
                }
                if (b_stride_b > 0ull && count <= 256u && tmpl.can_outer_loop()) {
                    const MmeTemplate ol = tmpl.with_outer_loop(
                        count,
                        uint32_t(a_stride_b / ea),
                        uint32_t(b_stride_b / eb),
                        uint32_t(c_stride_b / ec),
                        /*engine0_only=*/false);
                    pl.add_mme(ol, a_base, b_base, c_base, 0, wait_sob, wait_cred, sig_sob,
                               {-1, -1, -1, -1}, override_fence);
                    return ol.signal_count;
                }
                for (uint32_t g = 0; g < count; ++g) {
                    pl.add_mme(tmpl,
                               a_base + uint64_t(g) * a_stride_b,
                               b_base + uint64_t(g) * b_stride_b,
                               c_base + uint64_t(g) * c_stride_b,
                               0, (g == 0u) ? wait_sob : -1, (g == 0u) ? wait_cred : 0u, sig_sob,
                               {-1, -1, -1, -1}, (g == 0u) ? override_fence : -1);
                }
                return tmpl.signal_count * count;
            };
            const uint64_t m0_2w_need = (att_mode == 0u && UB >= 2u)
                ? (2ull * (align256(uint64_t(UB / 2u) * N_kv * kHeadDim * 2ull) +
                           align256(uint64_t(UB / 2u) * Q_rows * N_kv * 4ull) +
                           align256(uint64_t(UB / 2u) * Q_rows * N_kv * 2ull) +
                           align256(uint64_t(UB / 2u) * Q_rows * kHeadDim * 2ull)))
                : ~0ull;
            if (att_mode == 0u && UB >= 2u && (sp + m0_2w_need <= sram_limit)) {
                const uint32_t W_b = UB / 2u;
                const uint32_t W_t = W_b * kVerifyK;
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
                try_stage_bf16_oproj(sp, sram_limit);
                const int in_sob = sob.last_sob;
                const uint32_t in_cred = sob.last_credits;
                const uint64_t q_stride  = uint64_t(Q_rows) * kHeadDim * 2ull;
                const uint64_t kv_stride = uint64_t(N_kv) * kHeadDim * 2ull;
                const uint64_t sc_stride = uint64_t(Q_rows) * N_kv * 4ull;
                const uint64_t p_stride  = uint64_t(Q_rows) * N_kv * 2ull;
                const uint64_t win_slot_bytes = kv_.win_slot_bytes();
                const uint64_t win_sc_slot_bytes = kv_.win_sc_slot_bytes();
                const uint64_t cmp_slot_bytes = uint64_t(cmp_cap) * kv_.cmp_row_bytes();
                const uint64_t cmp_sc_slot_bytes = uint64_t(cmp_cap) * kv_.cmp_sc_row_bytes();

                int s_pk[2], s_qk[2], s_sm[2], s_pv[2];
                uint32_t c_pk[2], c_qk[2], c_sm[2], c_pv[2];
                const int s_att_done = sob.next_sob++;
                uint32_t c_att_done = 0u;

                auto emit_pack = [&](int w, int wsob, uint32_t wcred) {
                    const uint32_t b0 = uint32_t(w) * W_b;
                    const uint32_t t0 = uint32_t(w) * W_t;
                    s_pk[w] = sob.next_sob++;
                    const uint32_t s_pk_a[4] = {0u, uint32_t(has_cmp ? 1 : 0), uint32_t(ratio), uint32_t(kWinSize)};
                    // Phase 4B W1.3 (#2A / Blueprint C-5): when pre_db_patch==true, use un-offset base tensors +
                    // native sf_sb=b0 in slot_fold so patch tags {9,10,14,15} patch BOTH waves cleanly (0 TPC edits!).
                    const uint32_t sf_w = multi_tree_cap
                                              ? pack_slot_fold(kVerifyK, pre_db_patch ? int(b0) : 0, int(t0))
                                              : ((pre_db_patch && b0 > 0u) ? pack_slot_fold(kVerifyK, int(b0), 0) : kSlotFoldLegacy);
                    const uint32_t s_pk_a_v2[5] = {0u, uint32_t(has_cmp ? 1 : 0), uint32_t(ratio), uint32_t(kWinSize), sf_w};
                    const uint64_t b0_win_off = pre_db_patch ? 0ull : (uint64_t(b0) * win_slot_bytes);
                    const uint64_t b0_wsc_off = pre_db_patch ? 0ull : (uint64_t(b0) * win_sc_slot_bytes);
                    const uint64_t b0_cmp_off = pre_db_patch ? 0ull : (uint64_t(b0) * cmp_slot_bytes);
                    const uint64_t b0_csc_off = pre_db_patch ? 0ull : (uint64_t(b0) * cmp_sc_slot_bytes);
                    const uint32_t pk_dim2 = pre_db_patch ? UB : W_b;
                    const DirectTpcTensor t_pos_m0 = multi_tree_cap
                                                         ? t1(sc_.pos_buf, DType::I32, UPOS)
                                                         : t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W_t);
                    const int pos_tag_m0 = multi_tree_cap ? kTagPosBuf : pos_buf_tag_for_offset(t0);
                    if (kv_.compact_win) {
                        DirectTpcTensor t_pk[7] = {
                            t3(kv_.win_kv_addr[l] + b0_win_off, DType::U8, kHeadDim, kWinCap, pk_dim2),
                            t3(kv_.win_kv_sc_addr[l] + b0_wsc_off, DType::U8, 16u, kWinCap, pk_dim2),
                            t3(cmp_addr + b0_cmp_off, DType::U8, 256u, cmp_cap, pk_dim2),
                            t3(cmp_sc_addr + b0_csc_off, DType::U8, 32u, cmp_cap, pk_dim2),
                            t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W_t),
                            t_pos_m0,
                            t3(s_kv[w], DType::BF16, kHeadDim, N_kv, W_b),
                        };
                        const int tt_pk[7] = {pt(9), pt(10), pt(14), pt(15), -1, pos_tag_m0, -1};
                        c_pk[w] = sob.add_tpc_into(pl, k_.mme_attn_pack_kv_swa, t_pk, s_pk_a_v2, N_kv * W_b, wsob, wcred, s_pk[w],
                                                   24, std::span<const int>(tt_pk));
                    } else if (kv_.compact_cmp) {
                        DirectTpcTensor t_pk[6] = {
                            t3(kv_.win_kv_addr[l] + b0_win_off, DType::BF16, kHeadDim, kWinCap, pk_dim2),
                            t3(cmp_addr + b0_cmp_off, DType::U8, 256u, cmp_cap, pk_dim2),
                            t3(cmp_sc_addr + b0_csc_off, DType::U8, 32u, cmp_cap, pk_dim2),
                            t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W_t),
                            t_pos_m0,
                            t3(s_kv[w], DType::BF16, kHeadDim, N_kv, W_b),
                        };
                        const int tt_pk[6] = {pt(9), pt(14), pt(15), -1, pos_tag_m0, -1};
                        c_pk[w] = sob.add_tpc_into(pl, k_.mme_attn_pack_kv_f4, t_pk, s_pk_a_v2, N_kv * W_b, wsob, wcred, s_pk[w],
                                                   24, std::span<const int>(tt_pk));
                    } else {
                        DirectTpcTensor t_pk[5] = {
                            t3(kv_.win_kv_addr[l] + uint64_t(b0) * win_slot_bytes, DType::BF16, kHeadDim, kWinCap, W_b),
                            t3(cmp_addr + uint64_t(b0) * cmp_slot_bytes, DType::BF16, kHeadDim, cmp_cap, W_b),
                            t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W_t),
                            t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W_t),
                            t3(s_kv[w], DType::BF16, kHeadDim, N_kv, W_b),
                        };
                        const int tt_pk5[5] = {-1, -1, -1, pos_buf_tag_for_offset(t0), -1};
                        c_pk[w] = sob.add_tpc_into(pl, k_.mme_attn_pack_kv, t_pk, s_pk_a, N_kv * W_b, wsob, wcred, s_pk[w], 24, tt_pk5);
                    }
                };
                auto emit_qk = [&](int w) {
                    const uint32_t b0 = uint32_t(w) * W_b;
                    s_qk[w] = sob.next_sob++;
                    c_qk[w] = emit_attn_mme(/*is_pv=*/false, tmpl_qk, W_b,
                                            sc_.q + uint64_t(b0) * q_stride, s_kv[w], s_S[w],
                                            q_stride, kv_stride, sc_stride,
                                            s_pk[w], c_pk[w], s_qk[w]);
                };
                auto emit_sm = [&](int w) {
                    const uint32_t t0 = uint32_t(w) * W_t;
                    s_sm[w] = sob.next_sob++;
                    DirectTpcTensor t_sm[5] = {
                        t3(s_S[w], DType::F32, N_kv, H_loc, W_t),
                        t1(attn_sink_addr(shared_w_->addr(lp + ".attn.sink")), DType::F32, H_loc),
                        t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W_t),
                        multi_tree_cap ? t1(sc_.pos_buf, DType::I32, UPOS)
                                       : t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W_t),
                        t3(s_P[w], DType::BF16, N_kv, H_loc, W_t),
                    };
                    const uint32_t sm_m0 = (multi_tree_cap && t0 > 0u) ? (0x20000000u | (t0 << 16)) : 0u;
                    const uint32_t s_sm_a[5] = {sm_m0, uint32_t(has_cmp ? 1 : 0), uint32_t(ratio), uint32_t(kWinSize), f32_bits(kAttnScale)};
                    const int pos_tag_sm0 = multi_tree_cap ? kTagPosBuf : pos_buf_tag_for_offset(t0);
                    const int tt_sm[5] = {-1, pt(16), -1, pos_tag_sm0, -1};
                    c_sm[w] = sob.add_tpc_into(pl, k_.mme_attn_softmax, t_sm, s_sm_a, H_loc * W_t,
                                               s_qk[w], c_qk[w], s_sm[w], 24,
                                               std::span<const int>(tt_sm));
                };
                auto emit_pv = [&](int w) {
                    s_pv[w] = sob.next_sob++;
                    c_pv[w] = emit_attn_mme(/*is_pv=*/true, tmpl_pv, W_b,
                                            s_P[w], s_kv[w], s_O[w],
                                            p_stride, kv_stride, q_stride,
                                            s_sm[w], c_sm[w], s_pv[w]);
                };
                auto emit_ir = [&](int w) {
                    const uint32_t t0 = uint32_t(w) * W_t;
                    if (sram_o_f8) {
                        DirectTpcTensor t_irf8[6] = {
                            t3(s_O[w], DType::BF16, kHeadDim, H_loc, W_t),
                            rope_tensor(cos_addr, rope_, 0x3f800000u),
                            rope_tensor(sin_addr, rope_),
                            t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W_t),
                            t3(sc_.act_f8, DType::U8, 4096, hm_woa * UT, G_loc),
                            t3(sc_.dense_x_scale, DType::F32, 64, UT, G_loc),
                        };
                        const uint32_t s_irf8[3] = {UT, t0, hilo_woa ? 1u : 0u};
                        const int tt_irf8[6] = {-1, -1, -1, pos_buf_tag_for_offset(t0), -1, -1};
                        c_att_done += sob.add_tpc_into(pl, k_.o_invrope_f8_hilo, t_irf8, s_irf8, G_loc * W_t,
                                                       s_pv[w], c_pv[w], s_att_done, 24, tt_irf8);
                    } else {
                        DirectTpcTensor t_ogrp = t3(o_grp_bf16_addr + uint64_t(t0) * 4096ull * 2ull, DType::BF16, 4096, W_t, G_loc);
                        t_ogrp.strides[0] = 1;
                        t_ogrp.strides[1] = 4096;
                        t_ogrp.strides[2] = UT * 4096u;
                        DirectTpcTensor t_ir[5] = {
                            t3(s_O[w], DType::BF16, kHeadDim, H_loc, W_t),
                            rope_tensor(cos_addr, rope_, 0x3f800000u),
                            rope_tensor(sin_addr, rope_),
                            t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W_t),
                            t_ogrp,
                        };
                        const int tt_ir[5] = {-1, -1, -1, pos_buf_tag_for_offset(t0), -1};
                        c_att_done += sob.add_tpc_into(pl, k_.o_invrope_tr, t_ir, {}, H_loc * W_t,
                                                       s_pv[w], c_pv[w], s_att_done, 24, tt_ir);
                    }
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
            } else if (att_mode == 2u && B_local == 1 && (UT == 6u || UT == 8u || UT == 12u)) {
                // Double-buffered 2-wave (UT=6 W=3, UT=8 W=4) or 3-wave (UT=12 W=4) SRAM pipeline:
                // Overlaps pack_kv[wave w+1] with QK[w]+softmax[w]+PV[w], and invrope[w] with wave w+1 MME!
                const uint32_t W = (UT == 6u) ? 3u : 4u;
                const int n_waves = int(UT / W);  // 2 for UT=6/8, 3 for UT=12
                const uint64_t kv_b_sz = align256(uint64_t(W) * N_kv * kHeadDim * 2ull);
                const uint64_t s_b_sz  = align256(uint64_t(W) * Q_rows * N_kv * 4ull);
                const uint64_t p_b_sz  = align256(uint64_t(W) * Q_rows * N_kv * 2ull);
                const uint64_t o_b_sz  = align256(uint64_t(W) * Q_rows * kHeadDim * 2ull);
                const uint64_t s_kv_persist = align256(rt_.sram_base() + (40ull << 20));
                const bool use_persist = has_cmp && !use_sram_fp8_moe_ && (n_waves == 2) &&
                                         (rt_.sram_usable() >= (45ull << 20)) &&
                                         (s_kv_persist + 2ull * kv_b_sz <= sram_limit);
                uint64_t s_kv[2], s_S[2], s_P[2], s_O[2];
                for (int b = 0; b < 2; ++b) {
                    if (use_persist) {
                        s_kv[b] = s_kv_persist + uint64_t(b) * kv_b_sz;
                    } else {
                        s_kv[b] = sp; sp += kv_b_sz;
                    }
                    s_S[b]  = sp; sp += s_b_sz;
                    s_P[b]  = sp; sp += p_b_sz;
                    s_O[b]  = sp; sp += o_b_sz;
                }
                if (use_c1_sram_op) {
                    uint64_t s_op = align256(sp);
                    const uint64_t op_limit = use_persist ? s_kv_persist : sram_limit;
                    const uint64_t cand_woa_act = s_op;
                    s_op = align256(s_op + uint64_t(G_loc) * uint64_t(hm_woa) * uint64_t(UT) * 4096ull);
                    const uint64_t cand_proj_grp = s_op;
                    s_op = align256(s_op + uint64_t(G_loc) * uint64_t(hm_woa) * uint64_t(T) * uint64_t(kOLora) * 2ull);
                    const uint64_t cand_wob_act = s_op;
                    s_op = align256(s_op + uint64_t(hm_wob) * uint64_t(UT) * Wob_K);
                    const uint64_t cand_attn_out = s_op;
                    s_op = align256(s_op + uint64_t(hm_wob) * uint64_t(UT) * uint64_t(kDim) * 2ull);
                    if (s_op <= op_limit) {
                        o_woa_act_addr = cand_woa_act;
                        o_proj_grp_addr = cand_proj_grp;
                        o_wob_act_addr = cand_wob_act;
                        o_attn_out_addr = cand_attn_out;
                    }
                } else {
                    try_stage_bf16_oproj(sp, use_persist ? s_kv_persist : sram_limit);
                }
                const bool use_p1_c1 = path1_eligible && !use_persist;
                const int in_sob = sob.last_sob;
                const uint32_t in_cred = sob.last_credits;
                const uint64_t q_stride  = uint64_t(Q_rows) * kHeadDim * 2ull;
                const uint64_t kv_stride = uint64_t(N_kv) * kHeadDim * 2ull;
                const uint64_t sc_stride = uint64_t(Q_rows) * N_kv * 4ull;
                const uint64_t p_stride  = uint64_t(Q_rows) * N_kv * 2ull;

                int s_pk[3] = {-1, -1, -1}, s_qk[3] = {-1, -1, -1}, s_sm[3] = {-1, -1, -1}, s_pv[3] = {-1, -1, -1};
                uint32_t c_pk[3] = {0, 0, 0}, c_qk[3] = {0, 0, 0}, c_sm[3] = {0, 0, 0}, c_pv[3] = {0, 0, 0};
                const int s_att_done = sob.next_sob++;
                uint32_t c_att_done = 0u;

                auto emit_pack = [&](int w, int wsob, uint32_t wcred, uint32_t pk_tpcs = 24u) {
                    const int b = w & 1;
                    const uint32_t t0 = uint32_t(w) * W;
                    s_pk[w] = sob.next_sob++;
                    const uint32_t hc_arg = !has_cmp ? 0u : ((!use_persist || is_idx_src) ? 1u : 2u);
                    const uint32_t pk_grid = (hc_arg == 2u) ? (128u * W) : (N_kv * W);
                    const uint32_t sf_w = pack_slot_fold(k_ver, 0, int(t0));
                    const uint32_t s_pk_a[4] = {2u, hc_arg, uint32_t(ratio), uint32_t(kWinSize)};
                    const uint32_t s_pk_a_v2[5] = {2u, hc_arg, uint32_t(ratio), uint32_t(kWinSize), sf_w};
                    if (use_p1_c1) {
                        const uint64_t p1_w_addr = sc_.p1_cmp_bf16 + uint64_t(t0) * 512ull * kHeadDim * 2ull;
                        DirectTpcTensor t_p1[7] = {
                            t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, UB),
                            t3(cmp_addr, DType::U8, 256u, cmp_cap, UB),
                            t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, UB),
                            t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W),
                            t1(sc_.pos_buf, DType::I32, UPOS),
                            t3(s_kv[b], DType::BF16, kHeadDim, N_kv, W),
                            t3(p1_w_addr, DType::BF16, kHeadDim, 512u, W),
                        };
                        const uint32_t s_p1[3] = {is_idx_src ? 0u : 1u, uint32_t(kWinSize), sf_w};
                        const int tt_p1[7] = {pt(9), pt(14), pt(15), -1, kTagPosBuf, -1, -1};
                        c_pk[w] = sob.add_tpc_into(pl, k_.mme_attn_pack_kv_f4_p1, t_p1, s_p1, N_kv * W, wsob, wcred, s_pk[w],
                                                   pk_tpcs, std::span<const int>(tt_p1));
                    } else if (kv_.compact_win) {
                        DirectTpcTensor t_pk[7] = {
                            t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, UB),
                            t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, UB),
                            t3(cmp_addr, DType::U8, 256u, cmp_cap, UB),
                            t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, UB),
                            t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W),
                            t1(sc_.pos_buf, DType::I32, UPOS),
                            t3(s_kv[b], DType::BF16, kHeadDim, N_kv, W),
                        };
                        const int tt_pk[7] = {pt(9), pt(10), pt(14), pt(15), -1, kTagPosBuf, -1};
                        c_pk[w] = sob.add_tpc_into(pl, k_.mme_attn_pack_kv_swa, t_pk, s_pk_a_v2, pk_grid, wsob, wcred, s_pk[w],
                                                   pk_tpcs, std::span<const int>(tt_pk));
                    } else if (kv_.compact_cmp) {
                        DirectTpcTensor t_pk[6] = {
                            t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, UB),
                            t3(cmp_addr, DType::U8, 256u, cmp_cap, UB),
                            t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, UB),
                            t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W),
                            t1(sc_.pos_buf, DType::I32, UPOS),
                            t3(s_kv[b], DType::BF16, kHeadDim, N_kv, W),
                        };
                        const int tt_pk[6] = {pt(9), pt(14), pt(15), -1, kTagPosBuf, -1};
                        c_pk[w] = sob.add_tpc_into(pl, k_.mme_attn_pack_kv_f4, t_pk, s_pk_a_v2, pk_grid, wsob, wcred, s_pk[w],
                                                   pk_tpcs, std::span<const int>(tt_pk));
                    } else {
                        DirectTpcTensor t_pk[5] = {
                            t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, UB),
                            t3(cmp_addr, DType::BF16, kHeadDim, cmp_cap, UB),
                            t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W),
                            t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W),
                            t3(s_kv[b], DType::BF16, kHeadDim, N_kv, W),
                        };
                        const int tt_pk5[5] = {-1, -1, -1, pos_buf_tag_for_offset(t0), -1};
                        c_pk[w] = sob.add_tpc_into(pl, k_.mme_attn_pack_kv, t_pk, s_pk_a, pk_grid, wsob, wcred, s_pk[w], pk_tpcs, tt_pk5);
                    }
                };
                auto emit_qk = [&](int w) {
                    const int b = w & 1;
                    const uint32_t t0 = uint32_t(w) * W;
                    s_qk[w] = sob.next_sob++;
                    c_qk[w] = emit_attn_mme(/*is_pv=*/false, tmpl_qk, W,
                                            sc_.q + uint64_t(t0) * q_stride, s_kv[b], s_S[b],
                                            q_stride, kv_stride, sc_stride,
                                            s_pk[w], c_pk[w], s_qk[w]);
                };
                auto emit_sm = [&](int w) {
                    const int b = w & 1;
                    const uint32_t t0 = uint32_t(w) * W;
                    s_sm[w] = sob.next_sob++;
                    DirectTpcTensor t_sm[5] = {
                        t3(s_S[b], DType::F32, N_kv, H_loc, W),
                        t1(attn_sink_addr(shared_w_->addr(lp + ".attn.sink")), DType::F32, H_loc),
                        t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W),
                        t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W),
                        t3(s_P[b], DType::BF16, N_kv, H_loc, W),
                    };
                    const uint32_t s_sm_a[5] = {2u, uint32_t(has_cmp ? 1 : 0), uint32_t(ratio), uint32_t(kWinSize), f32_bits(kAttnScale)};
                    const int tt_sm[5] = {-1, pt(16), -1, pos_buf_tag_for_offset(t0), -1};
                    c_sm[w] = sob.add_tpc_into(pl, k_.mme_attn_softmax, t_sm, s_sm_a, H_loc * W,
                                               s_qk[w], c_qk[w], s_sm[w], 24,
                                               std::span<const int>(tt_sm));
                };
                auto emit_pv = [&](int w) {
                    const int b = w & 1;
                    s_pv[w] = sob.next_sob++;
                    c_pv[w] = emit_attn_mme(/*is_pv=*/true, tmpl_pv, W,
                                            s_P[b], s_kv[b], s_O[b],
                                            p_stride, kv_stride, q_stride,
                                            s_sm[w], c_sm[w], s_pv[w]);
                };
                auto emit_ir = [&](int w, int dst_sob, int override_fence = -1) -> uint32_t {
                    const int b = w & 1;
                    const uint32_t t0 = uint32_t(w) * W;
                    if (sram_o_f8) {
                        DirectTpcTensor t_irf8[6] = {
                            t3(s_O[b], DType::BF16, kHeadDim, H_loc, W),
                            rope_tensor(cos_addr, rope_, 0x3f800000u),
                            rope_tensor(sin_addr, rope_),
                            t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W),
                            t3(o_woa_act_addr, DType::U8, 4096, hm_woa * UT, G_loc),
                            t3(sc_.dense_x_scale, DType::F32, 64, UT, G_loc),
                        };
                        const uint32_t s_irf8[3] = {UT, t0, hilo_woa ? 1u : 0u};
                        const int tt_irf8[6] = {-1, -1, -1, pos_buf_tag_for_offset(t0), -1, -1};
                        return sob.add_tpc_into(pl, k_.o_invrope_f8_hilo, t_irf8, s_irf8, G_loc * W,
                                                s_pv[w], c_pv[w], dst_sob, 24, tt_irf8, {}, override_fence);
                    } else {
                        DirectTpcTensor t_ogrp = t3(o_grp_bf16_addr + uint64_t(t0) * 4096ull * 2ull, DType::BF16, 4096, W, G_loc);
                        t_ogrp.strides[0] = 1;
                        t_ogrp.strides[1] = 4096;
                        t_ogrp.strides[2] = UT * 4096u;
                        DirectTpcTensor t_ir[5] = {
                            t3(s_O[b], DType::BF16, kHeadDim, H_loc, W),
                            rope_tensor(cos_addr, rope_, 0x3f800000u),
                            rope_tensor(sin_addr, rope_),
                            t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W),
                            t_ogrp,
                        };
                        const int tt_ir[5] = {-1, -1, -1, pos_buf_tag_for_offset(t0), -1};
                        return sob.add_tpc_into(pl, k_.o_invrope_tr, t_ir, {}, H_loc * W,
                                                s_pv[w], c_pv[w], dst_sob, 24, tt_ir, {}, override_fence);
                    }
                };

                // True MME||TPC FIFO-ordered overlap:
                // 2-wave: pack[0] -> pack[1] (|| QK[0]) -> SM[0] (|| QK[1]) -> SM[1] (|| PV[0]) -> IR[0] (|| PV[1]) -> IR[1]
                // 3-wave: after IR[0] finishes (s_ir0), buf 0 is WAR-free for pack[2] -> QK[2] (|| IR[1] on fence=2) -> SM[2] -> PV[2] -> IR[2]
                if (ovl_sob_wqb >= 0) {
                    // Phase 8 W2.3: Overlap pack_kv_f4 (w=0, TPC 0..17, fence=3, waits kv_commit) IN PARALLEL with
                    // d_wqb + rope_64 (TPC 18..23, fence=2, waits d_wqb) -> hides 7.5 us/L across 32 layers!
                    emit_pack(0, in_sob, in_cred, 18u);
                    const uint32_t s_qrp_ovl[3] = {0u, 1u, 0u};
                    DirectTpcTensor t_qrp[4] = {
                        t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
                        rope_tensor(cos_addr, rope_, 0x3f800000u),
                        rope_tensor(sin_addr, rope_),
                        t1(sc_.pos_buf, DType::I32, UPOS),
                    };
                    const int tt_qrp_ovl[4] = {-1, -1, -1, kTagPosBuf};
                    c_pk[0] += sob.add_tpc_into(pl, k_.rope_64, t_qrp, s_qrp_ovl, H_loc * UT,
                                                ovl_sob_wqb, ovl_cred_wqb, s_pk[0], 6u, tt_qrp_ovl, {}, /*override_fence=*/2, 18u);
                    ovl_sob_wqb = -1;
                    ovl_cred_wqb = 0u;
                } else {
                    emit_pack(0, in_sob, in_cred);
                }
                emit_qk(0);
                emit_pack(1, s_pk[0], c_pk[0]);
                emit_qk(1);
                emit_sm(0);
                emit_pv(0);
                emit_sm(1);
                emit_pv(1);
                if (n_waves == 2) {
                    c_att_done += emit_ir(0, s_att_done);
                    c_att_done += emit_ir(1, s_att_done);
                } else {
                    const int s_ir0 = sob.next_sob++;
                    const uint32_t c_ir0 = emit_ir(0, s_ir0);
                    emit_pack(2, s_ir0, c_ir0);
                    emit_qk(2);
                    c_att_done += emit_ir(1, s_att_done, /*override_fence=*/2);
                    emit_sm(2);
                    emit_pv(2);
                    c_att_done += emit_ir(2, s_att_done);
                }
                sob.last_sob = s_att_done;
                sob.last_credits = c_att_done;
            } else if (att_mode == 2u && UT >= 12u && !single_slot_t12) {
                // Phase 6 W1.1 Attention Golden Triad:
                //   1) Double-buffered Ping-Pong (W=32 4-card <=44.75 MiB, W=24 8-card <=44.25 MiB) with even/odd fence=3/2
                //   2) Path 1 cross-layer sequential BF16 Cmp + layer-private SWA-128 merged into ONE single MME
                //   3) P0-2 hardware OUTER_LOOP batched Attention MME (N=640 Auto, N=256 Odd/Even 2w2h+4w1h)
                const uint32_t W = attn_pingpong_wave_w(UT, H_loc);
                if (W == 0u || (UT % W) != 0u || (UT / W) < 2u) {
                    throw std::invalid_argument("dsv41: att_mode==2 Ping-Pong UT=" + std::to_string(UT) +
                                                " incompatible with wave W=" + std::to_string(W));
                }
                const uint32_t N_waves = UT / W;
                const uint64_t kv_b_sz = align256(uint64_t(W) * N_kv * kHeadDim * 2ull);
                const uint64_t s_b_sz  = align256(uint64_t(W) * Q_rows * N_kv * 4ull);
                const uint64_t p_b_sz  = align256(uint64_t(W) * Q_rows * N_kv * 2ull);
                const uint64_t o_b_sz  = align256(uint64_t(W) * Q_rows * kHeadDim * 2ull);
                if (sp + 2ull * (kv_b_sz + s_b_sz + p_b_sz + o_b_sz) > sram_limit) {
                    throw std::runtime_error("dsv41: Ping-Pong Attention SRAM overflow (UT=" + std::to_string(UT) +
                                             ", W=" + std::to_string(W) + ", H_loc=" + std::to_string(H_loc) + ")");
                }
                uint64_t s_kv[2], s_S[2], s_P[2], s_O[2];
                for (int b = 0; b < 2; ++b) {
                    s_kv[b] = sp; sp += kv_b_sz;
                    s_S[b]  = sp; sp += s_b_sz;
                    s_P[b]  = sp; sp += p_b_sz;
                    s_O[b]  = sp; sp += o_b_sz;
                }
                try_stage_bf16_oproj(sp, sram_limit);

                const int in_sob = sob.last_sob;
                const uint32_t in_cred = sob.last_credits;
                const uint64_t q_stride  = uint64_t(Q_rows) * kHeadDim * 2ull;
                const uint64_t kv_stride = uint64_t(N_kv) * kHeadDim * 2ull;
                const uint64_t sc_stride = uint64_t(Q_rows) * N_kv * 4ull;
                const uint64_t p_stride  = uint64_t(Q_rows) * N_kv * 2ull;
                const uint64_t win_slot_bytes = kv_.win_slot_bytes();
                const uint64_t cmp_slot_bytes = uint64_t(cmp_cap) * kv_.cmp_row_bytes();

                std::vector<int> s_pk(N_waves, -1), s_qk(N_waves, -1), s_sm(N_waves, -1), s_pv(N_waves, -1), s_ir(N_waves, -1);
                std::vector<uint32_t> c_pk(N_waves, 0u), c_qk(N_waves, 0u), c_sm(N_waves, 0u), c_pv(N_waves, 0u), c_ir(N_waves, 0u);
                const int s_att_done = sob.next_sob++;
                uint32_t c_att_done = 0u;

                auto emit_pack = [&](uint32_t w, int wsob, uint32_t wcred, int fence_id) {
                    const uint32_t buf = w & 1u;
                    const uint32_t t0 = w * W;
                    s_pk[w] = sob.next_sob++;
                    const uint32_t sf_w = fold_bucket ? pack_slot_fold(k_ver, 0, int(t0))
                                                      : pack_slot_fold(k_ver, 0, int(t0));
                    const uint32_t s_pk_a[4] = {att_mode, uint32_t(has_cmp ? 1 : 0), uint32_t(ratio), uint32_t(kWinSize)};
                    const uint32_t s_pk_v2[5] = {att_mode, uint32_t(has_cmp ? 1 : 0), uint32_t(ratio), uint32_t(kWinSize), sf_w};
                    const int st_pk_v2[5] = {-1, -1, -1, -1, fold_bucket ? int(w) : -1};
                    const DirectTpcTensor t_pos_mw = multi_tree_cap
                                                         ? t1(sc_.pos_buf, DType::I32, UPOS)
                                                         : t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W);
                    const int pos_tag_mw = multi_tree_cap ? kTagPosBuf : pos_buf_tag_for_offset(t0);
                    if (path1_eligible) {
                        const uint64_t p1_w_addr = sc_.p1_cmp_bf16 + uint64_t(t0) * 512ull * kHeadDim * 2ull;
                        DirectTpcTensor t_p1[7] = {
                            t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, kv_slots),
                            t3(cmp_addr, DType::U8, 256u, cmp_cap, kv_slots),
                            t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, kv_slots),
                            t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W),
                            t_pos_mw,
                            t3(s_kv[buf], DType::BF16, kHeadDim, N_kv, W),
                            t3(p1_w_addr, DType::BF16, kHeadDim, 512u, W),
                        };
                        const uint32_t s_p1[3] = {is_idx_src ? 0u : 1u, uint32_t(kWinSize), sf_w};
                        const int tt_p1[7] = {pt(9), pt(14), pt(15), -1, pos_tag_mw, -1, -1};
                        const int st_p1[3] = {-1, -1, fold_bucket ? int(w) : -1};
                        c_pk[w] = sob.add_tpc_into(pl, k_.mme_attn_pack_kv_f4_p1, t_p1, s_p1, N_kv * W, wsob, wcred, s_pk[w], 24,
                                                   std::span<const int>(tt_p1),
                                                   fold_bucket ? std::span<const int>(st_p1) : std::span<const int>{},
                                                   fence_id);
                    } else if (kv_.compact_win) {
                        DirectTpcTensor t_pk[7] = {
                            t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, kv_slots),
                            t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, kv_slots),
                            t3(cmp_addr, DType::U8, 256u, cmp_cap, kv_slots),
                            t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, kv_slots),
                            t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W),
                            t_pos_mw,
                            t3(s_kv[buf], DType::BF16, kHeadDim, N_kv, W),
                        };
                        const int tt_pk[7] = {pt(9), pt(10), pt(14), pt(15), -1, pos_tag_mw, -1};
                        c_pk[w] = sob.add_tpc_into(pl, k_.mme_attn_pack_kv_swa, t_pk, s_pk_v2, N_kv * W, wsob, wcred, s_pk[w], 24,
                                                   std::span<const int>(tt_pk),
                                                   fold_bucket ? std::span<const int>(st_pk_v2) : std::span<const int>{},
                                                   fence_id);
                    } else if (kv_.compact_cmp) {
                        DirectTpcTensor t_pk[6] = {
                            t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, kv_slots),
                            t3(cmp_addr, DType::U8, 256u, cmp_cap, kv_slots),
                            t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, kv_slots),
                            t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W),
                            t_pos_mw,
                            t3(s_kv[buf], DType::BF16, kHeadDim, N_kv, W),
                        };
                        const int tt_pk[6] = {pt(9), pt(14), pt(15), -1, pos_tag_mw, -1};
                        c_pk[w] = sob.add_tpc_into(pl, k_.mme_attn_pack_kv_f4, t_pk, s_pk_v2, N_kv * W, wsob, wcred, s_pk[w], 24,
                                                   std::span<const int>(tt_pk),
                                                   fold_bucket ? std::span<const int>(st_pk_v2) : std::span<const int>{},
                                                   fence_id);
                    } else {
                        if ((W % uint32_t(k_ver)) != 0u) {
                            throw std::invalid_argument("dsv41: legacy BF16 pack_kv requires W divisible by k_ver");
                        }
                        const uint32_t UB_w = W / uint32_t(k_ver);
                        const uint32_t b0 = w * UB_w;
                        DirectTpcTensor t_pk[5] = {
                            t3(kv_.win_kv_addr[l] + uint64_t(b0) * win_slot_bytes, DType::BF16, kHeadDim, kWinCap, UB_w),
                            t3(cmp_addr + uint64_t(b0) * cmp_slot_bytes, DType::BF16, kHeadDim, cmp_cap, UB_w),
                            t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W),
                            t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W),
                            t3(s_kv[buf], DType::BF16, kHeadDim, N_kv, W),
                        };
                        const int tt_pk5[5] = {-1, -1, -1, pos_buf_tag_for_offset(t0), -1};
                        c_pk[w] = sob.add_tpc_into(pl, k_.mme_attn_pack_kv, t_pk, s_pk_a, N_kv * W, wsob, wcred, s_pk[w], 24,
                                                   tt_pk5, {}, fence_id);
                    }
                };
                auto emit_qk = [&](uint32_t w, int fence_id) {
                    const uint32_t buf = w & 1u;
                    const uint32_t t0 = w * W;
                    s_qk[w] = sob.next_sob++;
                    c_qk[w] = emit_attn_mme(/*is_pv=*/false, tmpl_qk, W,
                                            sc_.q + uint64_t(t0) * q_stride, s_kv[buf], s_S[buf],
                                            q_stride, kv_stride, sc_stride,
                                            s_pk[w], c_pk[w], s_qk[w], fence_id);
                };
                auto emit_sm = [&](uint32_t w, int fence_id) {
                    const uint32_t buf = w & 1u;
                    const uint32_t t0 = w * W;
                    s_sm[w] = sob.next_sob++;
                    DirectTpcTensor t_sm[5] = {
                        t3(s_S[buf], DType::F32, N_kv, H_loc, W),
                        t1(attn_sink_addr(shared_w_->addr(lp + ".attn.sink")), DType::F32, H_loc),
                        t2(sc_.c_idxs + uint64_t(t0) * kIdxTopK * 4ull, DType::I32, kIdxTopK, W),
                        t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W),
                        t3(s_P[buf], DType::BF16, N_kv, H_loc, W),
                    };
                    const uint32_t s_sm_a[5] = {att_mode, uint32_t(has_cmp ? 1 : 0), uint32_t(ratio),
                                                uint32_t(kWinSize), f32_bits(kAttnScale)};
                    const int tt_sm[5] = {-1, pt(16), -1, pos_buf_tag_for_offset(t0), -1};
                    c_sm[w] = sob.add_tpc_into(pl, k_.mme_attn_softmax, t_sm, s_sm_a, H_loc * W,
                                               s_qk[w], c_qk[w], s_sm[w], 24,
                                               std::span<const int>(tt_sm),
                                               {}, fence_id);
                };
                auto emit_pv = [&](uint32_t w, int fence_id) {
                    const uint32_t buf = w & 1u;
                    s_pv[w] = sob.next_sob++;
                    c_pv[w] = emit_attn_mme(/*is_pv=*/true, tmpl_pv, W,
                                            s_P[buf], s_kv[buf], s_O[buf],
                                            p_stride, kv_stride, q_stride,
                                            s_sm[w], c_sm[w], s_pv[w], fence_id);
                };
                auto emit_ir = [&](uint32_t w, int fence_id, bool signal_done) {
                    const uint32_t buf = w & 1u;
                    const uint32_t t0 = w * W;
                    const int sig = signal_done ? s_att_done : (s_ir[w] = sob.next_sob++);
                    uint32_t cred = 0u;
                    if (sram_o_f8) {
                        DirectTpcTensor t_irf8[6] = {
                            t3(s_O[buf], DType::BF16, kHeadDim, H_loc, W),
                            rope_tensor(cos_addr, rope_, 0x3f800000u),
                            rope_tensor(sin_addr, rope_),
                            t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W),
                            t3(sc_.act_f8, DType::U8, 4096, hm_woa * UT, G_loc),
                            t3(sc_.dense_x_scale, DType::F32, 64, UT, G_loc),
                        };
                        const uint32_t s_irf8[3] = {UT, t0, hilo_woa ? 1u : 0u};
                        const int tt_irf8[6] = {-1, -1, -1, pos_buf_tag_for_offset(t0), -1, -1};
                        cred = sob.add_tpc_into(pl, k_.o_invrope_f8_hilo, t_irf8, s_irf8, G_loc * W,
                                                s_pv[w], c_pv[w], sig, 24, tt_irf8, {}, fence_id);
                    } else {
                        DirectTpcTensor t_ogrp = t3(o_grp_bf16_addr + uint64_t(t0) * 4096ull * 2ull, DType::BF16, 4096, W, G_loc);
                        t_ogrp.strides[0] = 1;
                        t_ogrp.strides[1] = 4096;
                        t_ogrp.strides[2] = UT * 4096u;
                        DirectTpcTensor t_ir[5] = {
                            t3(s_O[buf], DType::BF16, kHeadDim, H_loc, W),
                            rope_tensor(cos_addr, rope_, 0x3f800000u),
                            rope_tensor(sin_addr, rope_),
                            t1(sc_.pos_buf + uint64_t(t0) * 4ull, DType::I32, W),
                            t_ogrp,
                        };
                        const int tt_ir[5] = {-1, -1, -1, pos_buf_tag_for_offset(t0), -1};
                        cred = sob.add_tpc_into(pl, k_.o_invrope_tr, t_ir, {}, H_loc * W,
                                                s_pv[w], c_pv[w], sig, 24, tt_ir, {}, fence_id);
                    }
                    if (signal_done) c_att_done += cred;
                    else             c_ir[w] = cred;
                };

                // Prime even wave 0 (buf 0, fence 3) and odd wave 1 (buf 1, fence 2):
                // All 24 TPCs participate in pack[0] (N_kv*W >= 1536 >> 24), so pack[1] (wsob=-1) safely FIFO-chains after pack[0]!
                emit_pack(0u, in_sob, in_cred, 3);
                emit_qk(0u, 3);
                emit_pack(1u, -1, 0u, 2);
                emit_qk(1u, 2);
                for (uint32_t base = 0u; base < N_waves; base += 2u) {
                    emit_sm(base, 3);
                    emit_pv(base, 3);
                    if (base + 1u < N_waves) {
                        emit_sm(base + 1u, 2);
                        emit_pv(base + 1u, 2);
                    }
                    const bool even_last = (base + 2u >= N_waves);
                    emit_ir(base, 3, even_last);
                    if (!even_last) {
                        emit_pack(base + 2u, s_ir[base], c_ir[base], 3);
                        emit_qk(base + 2u, 3);
                    }
                    if (base + 1u < N_waves) {
                        const bool odd_last = (base + 3u >= N_waves);
                        emit_ir(base + 1u, 2, odd_last);
                        if (!odd_last) {
                            emit_pack(base + 3u, s_ir[base + 1u], c_ir[base + 1u], 2);
                            emit_qk(base + 3u, 2);
                        }
                    }
                }
                sob.last_sob = s_att_done;
                sob.last_credits = c_att_done;
            } else {
            const uint32_t n_q_chunks = (single_slot_t12 && att_mode == 0u) ? 2u : G;
            const uint64_t s_kv = sp; sp = align256(sp + uint64_t(G) * N_kv * kHeadDim * 2ull);
            const uint64_t s_S  = sp; sp = align256(sp + uint64_t(n_q_chunks) * Q_rows * N_kv * 4ull);
            const uint64_t s_P  = sp; sp = align256(sp + uint64_t(n_q_chunks) * Q_rows * N_kv * 2ull);
            const uint64_t s_O  = sp;
            const uint64_t att_sram_end = align256(s_O + uint64_t(n_q_chunks) * Q_rows * kHeadDim * 2ull);
            if (use_c1_sram_op) {
                uint64_t s_op = att_sram_end;
                const uint64_t cand_woa_act = s_op;
                s_op = align256(s_op + uint64_t(G_loc) * uint64_t(hm_woa) * uint64_t(UT) * 4096ull);
                const uint64_t cand_proj_grp = s_op;
                s_op = align256(s_op + uint64_t(G_loc) * uint64_t(hm_woa) * uint64_t(T) * uint64_t(kOLora) * 2ull);
                const uint64_t cand_wob_act = s_op;
                s_op = align256(s_op + uint64_t(hm_wob) * uint64_t(UT) * Wob_K);
                const uint64_t cand_attn_out = s_op;
                s_op = align256(s_op + uint64_t(hm_wob) * uint64_t(UT) * uint64_t(kDim) * 2ull);
                if (s_op <= sram_limit) {
                    o_woa_act_addr = cand_woa_act;
                    o_proj_grp_addr = cand_proj_grp;
                    o_wob_act_addr = cand_wob_act;
                    o_attn_out_addr = cand_attn_out;
                }
            } else {
                try_stage_bf16_oproj(att_sram_end, sram_limit);
            }

            // 5a. Pack [win_kv, cmp_kv] into contiguous SRAM s_kv [512, N_kv, G]
            // If defer_rope_pack_ovl deferred Q RoPE (ovl_sob_wqb >= 0, e.g. Wave 4A Blade 2A-4K att_mode=0 on L0/L1),
            // overlap pack_kv (TPC 0..17, fence=3, waits kv_commit) with d_wqb + rope_64 (TPC 18..23, fence=2, waits d_wqb)
            // signaling a shared SOB so QK MME waits for BOTH s_kv and RoPE'd Q!
            const bool use_c4k = dsv41_c1_attn_short_4k_eligible(
                cfg_.c1_attn_short_4k, k_.c1_attn_short_4k != 0, att_mode, N_kv,
                UB, UT, H_loc, single_slot_t12, c1_tree_enabled_);
            const uint32_t pk_mode = single_slot_t12 ? ((att_mode == 2u) ? uint32_t(-13) : uint32_t(-12)) : att_mode;
            const uint32_t s_pk[4] = {pk_mode, uint32_t(has_cmp ? 1 : 0), uint32_t(ratio), uint32_t(kWinSize)};
            const uint32_t s_pk_v2[5] = {pk_mode, uint32_t(has_cmp ? 1 : 0), uint32_t(ratio), uint32_t(kWinSize), kSlotFoldLegacy};
            const bool has_ovl_wqb = (ovl_sob_wqb >= 0);
            const int pk_in_sob = sob.last_sob;
            const uint32_t pk_in_cred = sob.last_credits;
            const int pk_out_sob = has_ovl_wqb ? sob.next_sob++ : -1;
            uint32_t pk_out_cred = 0u;
            if (use_c4k && !kv_.compact_win && (kv_.compact_cmp || !has_cmp)) {
                DirectTpcTensor t_pk[6] = {
                    t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, UB),
                    t3(cmp_addr, DType::U8, 256u, cmp_cap, UB),
                    t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, UB),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(s_kv, DType::BF16, kHeadDim, N_kv, G),
                };
                const uint32_t s_c4k_0[5] = {0u, uint32_t(has_cmp ? 1 : 0), uint32_t(ratio),
                                             uint32_t(kWinSize) | (UT << 16), f32_bits(kAttnScale)};
                const int tt_pk[6] = {pt(9), pt(14), pt(15), -1, kTagPosBuf, -1};
                if (has_ovl_wqb) {
                    pk_out_cred += sob.add_tpc_into(pl, k_.c1_attn_short_4k, t_pk, s_c4k_0, N_kv * G,
                                                    pk_in_sob, pk_in_cred, pk_out_sob, 18u,
                                                    std::span<const int>(tt_pk), {}, /*override_fence=*/3);
                } else {
                    sob.add_tpc(pl, k_.c1_attn_short_4k, t_pk, s_c4k_0, N_kv * G, false, -2, 0, 24,
                                std::span<const int>(tt_pk));
                }
            } else if (kv_.compact_win) {
                DirectTpcTensor t_pk[7] = {
                    t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, UB),
                    t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, UB),
                    t3(cmp_addr, DType::U8, 256u, cmp_cap, UB),
                    t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, UB),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(s_kv, DType::BF16, kHeadDim, N_kv, G),
                };
                const int tt_pk[7] = {pt(9), pt(10), pt(14), pt(15), -1, kTagPosBuf, -1};
                if (has_ovl_wqb) {
                    pk_out_cred += sob.add_tpc_into(pl, k_.mme_attn_pack_kv_swa, t_pk, s_pk_v2, N_kv * G,
                                                    pk_in_sob, pk_in_cred, pk_out_sob, 18u,
                                                    std::span<const int>(tt_pk), {}, /*override_fence=*/3);
                } else {
                    sob.add_tpc(pl, k_.mme_attn_pack_kv_swa, t_pk, s_pk_v2, N_kv * G, false, -2, 0, 24,
                                std::span<const int>(tt_pk));
                }
            } else if (kv_.compact_cmp) {
                DirectTpcTensor t_pk[6] = {
                    t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, UB),
                    t3(cmp_addr, DType::U8, 256u, cmp_cap, UB),
                    t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, UB),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(s_kv, DType::BF16, kHeadDim, N_kv, G),
                };
                const int tt_pk[6] = {pt(9), pt(14), pt(15), -1, kTagPosBuf, -1};
                if (has_ovl_wqb) {
                    pk_out_cred += sob.add_tpc_into(pl, k_.mme_attn_pack_kv_f4, t_pk, s_pk_v2, N_kv * G,
                                                    pk_in_sob, pk_in_cred, pk_out_sob, 18u,
                                                    std::span<const int>(tt_pk), {}, /*override_fence=*/3);
                } else {
                    sob.add_tpc(pl, k_.mme_attn_pack_kv_f4, t_pk, s_pk_v2, N_kv * G, false, -2, 0, 24,
                                std::span<const int>(tt_pk));
                }
            } else {
                DirectTpcTensor t_pk[5] = {
                    t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, UB),
                    t3(cmp_addr, DType::BF16, kHeadDim, cmp_cap, UB),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(s_kv, DType::BF16, kHeadDim, N_kv, G),
                };
                const int tt_pk5[5] = {-1, -1, -1, kTagPosBuf, -1};
                if (has_ovl_wqb) {
                    pk_out_cred += sob.add_tpc_into(pl, k_.mme_attn_pack_kv, t_pk, s_pk, N_kv * G,
                                                    pk_in_sob, pk_in_cred, pk_out_sob, 18u,
                                                    tt_pk5, {}, /*override_fence=*/3);
                } else {
                    sob.add_tpc(pl, k_.mme_attn_pack_kv, t_pk, s_pk, N_kv * G, false, -2, 0, 24, tt_pk5);
                }
            }
            if (has_ovl_wqb) {
                const uint32_t s_qrp_ovl[3] = {0u, 1u, 0u};
                DirectTpcTensor t_qrp[4] = {
                    t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                };
                const int tt_qrp_ovl[4] = {-1, -1, -1, kTagPosBuf};
                pk_out_cred += sob.add_tpc_into(pl, k_.rope_64, t_qrp, s_qrp_ovl, H_loc * UT,
                                                ovl_sob_wqb, ovl_cred_wqb, pk_out_sob, 6u,
                                                tt_qrp_ovl, {}, /*override_fence=*/2, 18u);
                sob.last_sob = pk_out_sob;
                sob.last_credits = pk_out_cred;
                ovl_sob_wqb = -1;
                ovl_cred_wqb = 0u;
            }

            // 5b. Direct MME QK: Q[g] [Q_rows, 512] @ s_kv[kv_g]^T [512, N_kv] -> s_S[g] [Q_rows, N_kv] F32 (in SRAM!)
            const int s_qk = sob.next_sob++;
            const uint64_t q_stride  = uint64_t(Q_rows) * kHeadDim * 2ull;
            const uint64_t kv_stride = (single_slot_t12 && att_mode == 0u) ? 0ull : (uint64_t(N_kv) * kHeadDim * 2ull);
            const uint64_t sc_stride = uint64_t(Q_rows) * N_kv * 4ull;
            const uint32_t c_qk = emit_attn_mme(/*is_pv=*/false, tmpl_qk, n_q_chunks,
                                                sc_.q, s_kv, s_S,
                                                q_stride, kv_stride, sc_stride,
                                                sob.last_sob, sob.last_credits, s_qk);
            sob.last_sob = s_qk;
            sob.last_credits = c_qk;

            // 5c. 64-wide SIMD SRAM Softmax + Attention Sink -> s_P [N_kv, H_loc, UT] BF16 (in SRAM!)
            if (use_c4k) {
                DirectTpcTensor t_sm[6] = {
                    t3(s_S, DType::F32, N_kv, H_loc, UT),
                    t1(attn_sink_addr(shared_w_->addr(lp + ".attn.sink")), DType::F32, H_loc),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(s_P, DType::BF16, N_kv, H_loc, UT),
                    t3(s_P, DType::BF16, N_kv, H_loc, UT),
                };
                const uint32_t s_c4k_1[5] = {1u, uint32_t(has_cmp ? 1 : 0), uint32_t(ratio),
                                             uint32_t(kWinSize), f32_bits(kAttnScale)};
                const int tt_sm[6] = {-1, pt(16), -1, kTagPosBuf, -1, -1};
                sob.add_tpc(pl, k_.c1_attn_short_4k, t_sm, s_c4k_1, H_loc * UT, false, -2, 0, 24,
                            std::span<const int>(tt_sm));
            } else {
                DirectTpcTensor t_sm[5] = {
                    t3(s_S, DType::F32, N_kv, H_loc, UT),
                    t1(attn_sink_addr(shared_w_->addr(lp + ".attn.sink")), DType::F32, H_loc),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(s_P, DType::BF16, N_kv, H_loc, UT),
                };
                const uint32_t sm_mode = (single_slot_t12 && att_mode == 0u) ? uint32_t(-12) : att_mode;
                const uint32_t s_sm[5] = {sm_mode, uint32_t(has_cmp ? 1 : 0), uint32_t(ratio),
                                          uint32_t(kWinSize), f32_bits(kAttnScale)};
                const int tt_sm[5] = {-1, pt(16), -1, kTagPosBuf, -1};
                sob.add_tpc(pl, k_.mme_attn_softmax, t_sm, s_sm, H_loc * UT, false, -2, 0, 24,
                            std::span<const int>(tt_sm));
            }

            // 5d. Direct MME PV: s_P[g] [Q_rows, N_kv] @ s_kv[kv_g] [N_kv, 512] -> s_O[g] [Q_rows, 512] BF16 (in SRAM!)
            const int s_pv = sob.next_sob++;
            const uint64_t p_stride = uint64_t(Q_rows) * N_kv * 2ull;
            const uint32_t c_pv = emit_attn_mme(/*is_pv=*/true, tmpl_pv, n_q_chunks,
                                                s_P, s_kv, s_O,
                                                p_stride, kv_stride, q_stride,
                                                sob.last_sob, sob.last_credits, s_pv);
            sob.last_sob = s_pv;
            sob.last_credits = c_pv;

            // 5e. Fused Inverse RoPE + Transpose reading s_O from SRAM -> o_grp_bf16_addr (or direct FP8 act_f8 / SRAM)!
            if (sram_o_f8) {
                DirectTpcTensor t_irf8[6] = {
                    t3(s_O, DType::BF16, kHeadDim, H_loc, UT),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(o_woa_act_addr, DType::U8, 4096, hm_woa * UT, G_loc),
                    t3(sc_.dense_x_scale, DType::F32, 64, UT, G_loc),
                };
                const uint32_t s_irf8[3] = {UT, 0u, hilo_woa ? 1u : 0u};
                const int tt_irf8[6] = {-1, -1, -1, kTagPosBuf, -1, -1};
                sob.add_tpc(pl, k_.o_invrope_f8_hilo, t_irf8, s_irf8, G_loc * UT, false, -2, 0, 24, tt_irf8);
            } else if (use_c4k) {
                DirectTpcTensor t_ir[6] = {
                    t3(s_O, DType::BF16, kHeadDim, H_loc, UT),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(o_grp_bf16_addr, DType::BF16, 4096, UT, G_loc),
                    t3(o_grp_bf16_addr, DType::BF16, 4096, UT, G_loc),
                };
                const uint32_t s_c4k_2[5] = {2u, 0u, 0u, 0u, 0u};
                const int tt_ir[6] = {-1, -1, -1, kTagPosBuf, -1, -1};
                sob.add_tpc(pl, k_.c1_attn_short_4k, t_ir, s_c4k_2, H_loc * UT, false, -2, 0, 24, tt_ir);
            } else {
                DirectTpcTensor t_ir[5] = {
                    t3(s_O, DType::BF16, kHeadDim, H_loc, UT),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(o_grp_bf16_addr, DType::BF16, 4096, UT, G_loc),
                };
                const int tt_ir[5] = {-1, -1, -1, kTagPosBuf, -1};
                sob.add_tpc(pl, k_.o_invrope_tr, t_ir, {}, H_loc * UT, false, -2, 0, 24, tt_ir);
            }
            }
            if (ovl_sob_wqb >= 0) {
                throw std::logic_error("dsv41: unconsumed deferred ovl_sob_wqb (missing rope_64 before QK MME)");
            }

            if (use_hbm_fp8_dense_) {
                if (!sram_o_f8) {
                    DirectTpcTensor t_o8[3] = {
                        t3(sc_.o_grp, DType::BF16, 4096, UT, G_loc),
                        t3(o_woa_act_addr, DType::U8, 4096, hm_woa * UT, G_loc),
                        t3(sc_.dense_x_scale, DType::F32, 64, UT, G_loc),
                    };
                    sob.add_tpc(pl, hilo_woa ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_o8, {}, G_loc * UT);
                }
                const MmeTemplate& tmpl_woa = pick_ver_f8_op(f8_woa_, hilo_woa);
                const int s_woa_in = sob.last_sob;
                const uint32_t c_woa_in = sob.last_credits;
                const int s_woa = sob.next_sob++;
                const uint64_t kWoaGrpW = uint64_t(kOLora) * 4096ull;
                const uint64_t a_grp_bytes = uint64_t(hm_woa) * uint64_t(T) * 4096ull;
                const uint64_t c_grp_bytes = uint64_t(hm_woa) * uint64_t(T) * kOLora * 2ull;
                for (int gr = 0; gr < int(G_loc); ++gr) {
                    const int woa_tag = (gr < 2) ? (17 + gr) : (20 + gr);
                    const std::array<int, 4> pt_woa = {-1, pt(woa_tag), -1, -1};
                    pl.add_mme(tmpl_woa,
                               o_woa_act_addr + uint64_t(gr) * a_grp_bytes,
                               bf16_woa_addr_[l] + uint64_t(gr) * kWoaGrpW,
                               o_proj_grp_addr + uint64_t(gr) * c_grp_bytes,
                               0, (gr == 0) ? s_woa_in : -1, (gr == 0) ? c_woa_in : 0u, s_woa, pt_woa);
                }
                int sob_hcm = -1;
                uint32_t cred_hcm = 0u;
                const uint64_t sram_lo = rt_.sram_base();
                const uint64_t sram_hi = sram_lo + rt_.sram_usable();
                auto in_sram = [&](uint64_t a) { return a >= sram_lo && a < sram_hi; };
                const bool sram_oproj_live = in_sram(o_woa_act_addr) || in_sram(o_proj_grp_addr) ||
                                             in_sram(o_wob_act_addr) || in_sram(o_attn_out_addr);
                const bool use_sk2_hc_woa = cfg_.mme_splitk && use_p4_mme_hcmix && !sram_oproj_live && (T <= 128) &&
                                            (mme_hcmix_sk2_t6_.signal_count > 0) && (rt_.sram_usable() >= (512ull << 10));
                const uint32_t hc_sk_rows_woa = use_sk2_hc_woa ? dsv41_split_k2_row_stride(UT, 24u) : UT;
                const uint64_t hc_mix_dst_woa = use_sk2_hc_woa ? align256_u(rt_.sram_base() + (384ull << 10)) : sc_.hc_mixes;
                if (defer_hc_behind_woa) {
                    sob_hcm = sob.next_sob++;
                    if (use_p4_mme_hcmix) {
                        pl.end_mme_stage();
                        const MmeTemplate& tmpl_hc_woa = use_sk2_hc_woa
                            ? ((T == 8) ? mme_hcmix_sk2_t8_ : pick_ver_mme(mme_hcmix_sk2_t6_, mme_hcmix_sk2_t12_, mme_hcmix_sk2_t24_, mme_hcmix_sk2_t48_, mme_hcmix_sk2_t96_, mme_p_hcmix_sk2_128_))
                            : pick_ver_mme(mme_hcmix_t6_, mme_hcmix_t12_, mme_hcmix_t24_, mme_hcmix_t48_, mme_hcmix_t96_, mme_p_hcmix_128_);
                        const std::array<int, 4> pt_hc_woa = {-1, pt(3), -1, -1};
                        cred_hcm = sob.add_mme_into(pl, tmpl_hc_woa, sc_.h, bf16_hc_attn_fn_[l], hc_mix_dst_woa,
                                                    -1, 0u, sob_hcm, pt_hc_woa);
                        pl.end_mme_stage();
                    } else {
                        DirectTpcTensor t_mp[3] = {
                            t2(sc_.h, DType::BF16, 4 * kDim, UT),
                            t2(shared_w_->addr(lp + ".hc_attn.fn"), DType::F32, 4 * kDim, 24),
                            t2(sc_.hc_mixes, DType::F32, 32u, UT),
                        };
                        const uint32_t s_mp[1] = {f32_bits(kNormEps)};
                        const int tt_mp[3] = {-1, pt(3), -1};
                        cred_hcm = sob.add_tpc_into(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * tb6,
                                                    s_woa_in, c_woa_in, sob_hcm, 24u,
                                                    pre_db_patch ? std::span<const int>(tt_mp) : std::span<const int>{});
                    }
                }
                sob.last_sob = s_woa;
                sob.last_credits = tmpl_woa.signal_count * G_loc;
                DirectTpcTensor t_wq[5] = {
                    t3(o_proj_grp_addr, DType::BF16, kOLora, hm_woa * UT, G_loc),
                    t2(f8_woa_scale_addr_[l], DType::F32, kOLora, G_loc),
                    t2(sc_.dense_x_scale, DType::F32, 64, G_loc * UT),
                    t2(o_wob_act_addr, DType::U8, Wob_K, hm_wob * UT),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                };
                const uint32_t s_wq[1] = {4u | (hilo_woa ? 1u : 0u) | (hilo_wob ? 2u : 0u)};
                const int tt_wq[5] = {-1, pt(19), -1, -1, -1};
                sob.add_tpc(pl, k_.woa_rescale_quant, t_wq, s_wq, UT, false, -2, 0, 24,
                            pre_db_patch ? std::span<const int>(tt_wq) : std::span<const int>{});
                const std::array<int, 4> pt_wob = {-1, pt(20), -1, -1};
                sob.add_mme(pl, pick_ver_f8_op(g_wob, hilo_wob), o_wob_act_addr, bf16_wob_addr_[l], o_attn_out_addr,
                            false, -2, 0, pt_wob);
                if (defer_hc_behind_woa) {
                    if (use_p4_mme_hcmix) {
                        DirectTpcTensor t_sk[10] = {
                            t3(sc_.h, DType::BF16, kDim, 4, UT),
                            t2(sc_.pre_mix_a, DType::F32, 4, UT),
                            t2(hc_mix_dst_woa, DType::F32, 24u, use_sk2_hc_woa ? (2u * hc_sk_rows_woa) : UT),
                            t1(shared_w_->addr(lp + ".hc_attn.scale"), DType::F32, 3),
                            t1(shared_w_->addr(lp + ".hc_attn.base"), DType::F32, 24),
                            t1(shared_w_->addr(lp + ".attn_norm"), DType::BF16, kDim),
                            t2(sc_.x_norm, DType::BF16, kDim, UT),
                            t2(sc_.pre_mix_b, DType::F32, 4, UT),
                            t2(sc_.hc_post, DType::F32, 4, UT),
                            t2(sc_.hc_comb, DType::F32, 16, UT),
                        };
                        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps),
                                                  20u | 0x300u | (use_sk2_hc_woa ? 0x400u : 0u)};
                        const int tt_sk[10] = {-1, -1, -1, pt(11), pt(12), -1, -1, -1, -1, -1};
                        sob.last_credits += sob.add_tpc_into(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT,
                                                             sob_hcm, cred_hcm, sob.last_sob, 24u,
                                                             pre_db_patch ? std::span<const int>(tt_sk) : std::span<const int>{});
                    } else {
                        DirectTpcTensor t_sko[6] = {
                            t2(sc_.hc_mixes, DType::F32, 32u, UT),
                            t1(shared_w_->addr(lp + ".hc_attn.scale"), DType::F32, 3),
                            t1(shared_w_->addr(lp + ".hc_attn.base"), DType::F32, 24),
                            t2(sc_.pre_mix_b, DType::F32, 4, UT),
                            t2(sc_.hc_post, DType::F32, 4, UT),
                            t2(sc_.hc_comb, DType::F32, 16, UT),
                        };
                        const bool sk_split = dsv41_sinkhorn_split_eligible(UT, 24u);
                        const uint32_t s_sko[2] = {f32_bits(kHcEps), dsv41_sinkhorn_iters_arg(20u, sk_split)};
                        const int tt_sko[6] = {-1, pt(11), pt(12), -1, -1, -1};
                        sob.last_credits += sob.add_tpc_into(pl, k_.hc_sinkhorn_only, t_sko, s_sko,
                                                             sk_split ? (2u * UT) : UT,
                                                             sob_hcm, cred_hcm, sob.last_sob, 24u,
                                                             pre_db_patch ? std::span<const int>(tt_sko) : std::span<const int>{},
                                                             {}, /*override_fence=*/2);
                    }
                }
                if (use_tp4_dense_) {
                    DirectTpcTensor t_wr[4] = {
                        t2(o_attn_out_addr, DType::BF16, kDim, hm_wob * UT),
                        t1(f8_wob_scale_addr_[l], DType::F32, kDim),
                        t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                        t2(sc_.attn_out_part, DType::BF16, kDim, UT),
                    };
                    const uint32_t s_wr[1] = {hilo_wob ? 1u : 0u};
                    const int tt_wr[4] = {-1, pt(21), -1, -1};
                    sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u * UT, /*is_final=*/true, -2, 0, 24,
                                pre_db_patch ? std::span<const int>(tt_wr) : std::span<const int>{});
                    return;
                }
            } else {
                const MmeTemplate& tmpl_woa = (T == 8 && mme_woa_s8_t8_.signal_count > 0)
                    ? mme_woa_s8_t8_
                    : pick_ver_mme(mme_woa_s8_t6_, mme_woa_s8_t12_, mme_woa_s8_t24_, mme_woa_s8_t48_, mme_woa_s8_t96_, mme_woa_s8_p128_);
                const int s_woa = sob.next_sob++;
                constexpr uint64_t kWoaGrpW = uint64_t(kOLora) * 4096ull * 2ull;
                const uint64_t a_grp_bytes = uint64_t(T) * 4096ull * 2ull;
                for (int gr = 0; gr < int(G_loc); ++gr) {
                    const int woa_tag = (gr < 2) ? (17 + gr) : (20 + gr);
                    const std::array<int, 4> pt_woa = {-1, pt(woa_tag), -1, -1};
                    pl.add_mme(tmpl_woa,
                               o_grp_bf16_addr + uint64_t(gr) * a_grp_bytes,
                               bf16_woa_addr_[l] + uint64_t(gr) * kWoaGrpW,
                               o_proj_bf16_addr + uint64_t(gr) * uint64_t(kOLora) * 2ull,
                               0, (gr == 0) ? sob.last_sob : -1, (gr == 0) ? sob.last_credits : 0u, s_woa, pt_woa);
                }
                sob.last_sob = s_woa;
                sob.last_credits = tmpl_woa.signal_count * G_loc;
                const MmeTemplate& tmpl_wob = use_tp4_dense_
                    ? ((T == 8 && mme_wob_tp4_t8_.signal_count > 0)
                           ? mme_wob_tp4_t8_
                           : pick_ver_mme(mme_wob_tp4_t6_, mme_wob_tp4_t12_, mme_wob_tp4_t24_, mme_wob_tp4_t48_, mme_wob_tp4_t96_, mme_p_wob_tp4_128_))
                    : ((T == 8 && mme_wob_t8_.signal_count > 0)
                           ? mme_wob_t8_
                           : pick_ver_mme(mme_wob_t6_, mme_wob_t12_, mme_wob_t24_, mme_wob_t48_, mme_wob_t96_, mme_p_wob_128_));
                const std::array<int, 4> pt_wob = {-1, pt(20), -1, -1};
                sob.add_mme(pl, tmpl_wob, o_proj_bf16_addr, bf16_wob_addr_[l],
                            use_tp4_dense_ ? sc_.attn_out_part : sc_.attn_out, /*is_final=*/use_tp4_dense_, -2, 0, pt_wob);
                if (use_tp4_dense_) return;
            }
        } else {
            const uint32_t s_att[5] = {0u, uint32_t(ratio > 0 ? 1 : 0),
                                       uint32_t(kWinSize), uint32_t(kIdxTopK), f32_bits(kAttnScale)};
            const uint32_t s_att_v2[6] = {0u, uint32_t(ratio > 0 ? 1 : 0),
                                          uint32_t(kWinSize), uint32_t(kIdxTopK), f32_bits(kAttnScale), fold_sf0};
            if (kv_.compact_win) {
                DirectTpcTensor t_att[11] = {
                    t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
                    t3(kv_.win_kv_addr[l], DType::U8, kHeadDim, kWinCap, kv_slots),
                    t3(kv_.win_kv_sc_addr[l], DType::U8, 16u, kWinCap, kv_slots),
                    t3(cmp_addr, DType::U8, 256u, cmp_cap, kv_slots),
                    t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, kv_slots),
                    t1(attn_sink_addr(shared_w_->addr(lp + ".attn.sink")), DType::F32, H_loc),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(sc_.o, DType::BF16, kHeadDim, H_loc, UT),
                };
                const int tt_att11[11] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, kTagPosBuf, -1};
                sob.add_tpc(pl, k_.csa2_attn_h4_swa, t_att, s_att_v2, (H_loc / 4u) * UT, false, -2, 0, 24, tt_att11, st_sf_pos5);
            } else if (kv_.compact_cmp) {
                DirectTpcTensor t_att[10] = {
                    t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
                    t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, kv_slots),
                    t3(cmp_addr, DType::U8, 256u, cmp_cap, kv_slots),
                    t3(cmp_sc_addr, DType::U8, 32u, cmp_cap, kv_slots),
                    t1(attn_sink_addr(shared_w_->addr(lp + ".attn.sink")), DType::F32, H_loc),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(sc_.o, DType::BF16, kHeadDim, H_loc, UT),
                };
                const int tt_att10[10] = {-1, -1, -1, -1, -1, -1, -1, -1, kTagPosBuf, -1};
                sob.add_tpc(pl, k_.csa2_attn_h4_f4, t_att, s_att_v2, (H_loc / 4u) * UT, false, -2, 0, 24, tt_att10, st_sf_pos5);
            } else {
                DirectTpcTensor t_att[9] = {
                    t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
                    t3(kv_.win_kv_addr[l], DType::BF16, kHeadDim, kWinCap, UB),
                    t3(cmp_addr, DType::BF16, kHeadDim, cmp_cap, UB),
                    t1(attn_sink_addr(shared_w_->addr(lp + ".attn.sink")), DType::F32, H_loc),
                    t2(sc_.c_idxs, DType::I32, kIdxTopK, UT),
                    rope_tensor(cos_addr, rope_, 0x3f800000u),
                    rope_tensor(sin_addr, rope_),
                    t1(sc_.pos_buf, DType::I32, UPOS),
                    t3(sc_.o, DType::BF16, kHeadDim, H_loc, UT),
                };
                const int tt_att9[9] = {-1, -1, -1, -1, -1, -1, -1, kTagPosBuf, -1};
                sob.add_tpc(pl, k_.csa2_attn_h4, t_att, s_att, (H_loc / 4u) * UT, false, -2, 0, 24, tt_att9);
            }

            if (use_hbm_bf16_dense_) {
                if (use_hbm_fp8_dense_) {
                    DirectTpcTensor t_tr0[2] = {
                        t3(sc_.o, DType::BF16, 4096, G_loc, UT),
                        t3(sc_.o_grp, DType::BF16, 4096, UT, G_loc),
                    };
                    sob.add_tpc(pl, k_.woa_transpose, t_tr0, {}, uint32_t(4096 / 128) * G_loc * UT);
                    DirectTpcTensor t_o8[3] = {
                        t3(sc_.o_grp, DType::BF16, 4096, UT, G_loc),
                        t3(sc_.act_f8, DType::U8, 4096, hm_woa * UT, G_loc),
                        t3(sc_.dense_x_scale, DType::F32, 64, UT, G_loc),
                    };
                    sob.add_tpc(pl, hilo_woa ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_o8, {}, G_loc * UT);
                    const MmeTemplate& tmpl_woa = pick_ver_f8_op(f8_woa_, hilo_woa);
                    const int s_woa = sob.next_sob++;
                    const uint64_t kWoaGrpW = uint64_t(kOLora) * 4096ull;
                    const uint64_t a_grp_bytes = uint64_t(hm_woa) * uint64_t(T) * 4096ull;
                    const uint64_t c_grp_bytes = uint64_t(hm_woa) * uint64_t(T) * kOLora * 2ull;
                    for (int gr = 0; gr < int(G_loc); ++gr) {
                        pl.add_mme(tmpl_woa,
                                   sc_.act_f8 + uint64_t(gr) * a_grp_bytes,
                                   bf16_woa_addr_[l] + uint64_t(gr) * kWoaGrpW,
                                   sc_.o_proj_grp + uint64_t(gr) * c_grp_bytes,
                                   0, (gr == 0) ? sob.last_sob : -1, (gr == 0) ? sob.last_credits : 0u, s_woa);
                    }
                    sob.last_sob = s_woa;
                    sob.last_credits = tmpl_woa.signal_count * G_loc;
                    DirectTpcTensor t_wq[5] = {
                        t3(sc_.o_proj_grp, DType::BF16, kOLora, hm_woa * UT, G_loc),
                        t2(f8_woa_scale_addr_[l], DType::F32, kOLora, G_loc),
                        t2(sc_.dense_x_scale, DType::F32, 64, G_loc * UT),
                        t2(sc_.act_f8, DType::U8, Wob_K, hm_wob * UT),
                        t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                    };
                    const uint32_t s_wq[1] = {4u | (hilo_woa ? 1u : 0u) | (hilo_wob ? 2u : 0u)};
                    sob.add_tpc(pl, k_.woa_rescale_quant, t_wq, s_wq, UT);
                    sob.add_mme(pl, pick_ver_f8_op(g_wob, hilo_wob), sc_.act_f8, bf16_wob_addr_[l], sc_.attn_out);
                    if (use_tp4_dense_) {
                        DirectTpcTensor t_wr[4] = {
                            t2(sc_.attn_out, DType::BF16, kDim, hm_wob * UT),
                            t1(f8_wob_scale_addr_[l], DType::F32, kDim),
                            t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                            t2(sc_.attn_out_part, DType::BF16, kDim, UT),
                        };
                        const uint32_t s_wr[1] = {hilo_wob ? 1u : 0u};
                        sob.add_tpc(pl, k_.wob_rescale_bf16, t_wr, s_wr, 40u * UT, /*is_final=*/true);
                        return;
                    }
                } else {
                    // Track S S4: V4B dual row-interleaved MME eliminates woa_transpose + G_loc loop (100% lossless).
                    const MmeTemplate& tmpl_woa = (T == 8 && mme_woa_v4b_t8_.signal_count > 0)
                        ? mme_woa_v4b_t8_
                        : pick_ver_mme(mme_woa_v4b_t6_, mme_woa_v4b_t12_, mme_woa_v4b_t24_,
                                       mme_woa_v4b_t48_, mme_woa_v4b_t96_, mme_woa_v4b_p128_);
                    sob.add_mme(pl, tmpl_woa, sc_.o, bf16_woa_addr_[l], sc_.o_proj);
                    const MmeTemplate& tmpl_wob = use_tp4_dense_
                        ? ((T == 8 && mme_wob_tp4_t8_.signal_count > 0)
                               ? mme_wob_tp4_t8_
                               : pick_ver_mme(mme_wob_tp4_t6_, mme_wob_tp4_t12_, mme_wob_tp4_t24_, mme_wob_tp4_t48_, mme_wob_tp4_t96_, mme_p_wob_tp4_128_))
                        : ((T == 8 && mme_wob_t8_.signal_count > 0)
                               ? mme_wob_t8_
                               : pick_ver_mme(mme_wob_t6_, mme_wob_t12_, mme_wob_t24_, mme_wob_t48_, mme_wob_t96_, mme_p_wob_128_));
                    sob.add_mme(pl, tmpl_wob, sc_.o_proj, bf16_wob_addr_[l],
                                use_tp4_dense_ ? sc_.attn_out_part : sc_.attn_out, /*is_final=*/use_tp4_dense_);
                    if (use_tp4_dense_) return;
                }
            } else {
                DirectTpcTensor t_woa[4] = {
                    t3(sc_.o, DType::BF16, 4096, G_loc, UT),
                    t3(shared_w_->addr(lp + ".attn.wo_a.w"), DType::U8, kOLora, 4096, G_loc),
                    t3(shared_w_->addr(lp + ".attn.wo_a.s"), DType::U8, kOLora, 4096 / 32, G_loc),
                    t3(sc_.o_proj, DType::BF16, kOLora, G_loc, UT),
                };
                sob.add_tpc(pl, k_.mxfp8_gemm_b, t_woa, {}, uint32_t(kOLora / 256) * G_loc * tb4);

                DirectTpcTensor t_wob[4] = {
                    t3(sc_.o_proj, DType::BF16, Wob_K, 1, UT),
                    t3(shared_w_->addr(lp + ".attn.wo_b.w"), DType::U8, kDim, Wob_K, 1),
                    t3(shared_w_->addr(lp + ".attn.wo_b.s"), DType::U8, kDim, Wob_K / 32, 1),
                    t3(use_tp4_dense_ ? sc_.attn_out_part : sc_.attn_out, DType::BF16, kDim, 1, UT),
                };
                sob.add_tpc(pl, k_.mxfp8_gemm_b, t_wob, {}, uint32_t(kDim / 256) * tb4, /*is_final=*/use_tp4_dense_);
                if (use_tp4_dense_) return;
            }
        }

        const bool use_seam_a_mega = use_c1_mega_mhc_ && use_hbm_fp8_dense_ &&
                                     (c1_zb_mode > 0 && B_local == 1 && use_hbm_bf16_dense_ &&
                                      use_p4_fused_path_ && !use_mme_hcmix);
        const bool use_dp_seam_a_defer = defer_hc_ffn && !include_c1_moe && !pack_fp8_ag &&
                                         !include_c1_sram_prep && (c1_zb_mode == 0) &&
                                         !use_tp4_dense_ && use_hbm_fp8_dense_ && use_c1_mega_mhc_;
        if (use_dp_seam_a_defer) {
            // Phase 9C-2 Track B Seam A: fuse hc_post_f8 + ffn_norm(pre_mix_b) -> sc_.h, sc_.x_norm and return immediately!
            // HCL AllGather launches immediately; hc_ffn + bf16_to_f8_hilo + d_sh13_f8 run overlapped behind HCL AG!
            DirectTpcTensor t_mm_a[13] = {
                t2(o_attn_out_addr, DType::BF16, kDim, hm_wob * UT),
                t2(o_attn_out_addr, DType::BF16, kDim, UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, 16, UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t1(f8_wob_scale_addr_[l], DType::F32, kDim),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_ffn_f8, DType::U8, kDim, UT),
                t2(sc_.sh_x_scale, DType::F32, 64u, UT),
            };
            const uint32_t mm_a_flags = 2u /*MM_SCALE_SUB*/
                | (hilo_wob ? 8u /*MM_SUB_HILO*/ : 0u)
                | 32u /*MM_DO_NORM*/
                | 64u /*MM_OUT_BF16*/;
            const uint32_t s_mm_a[2] = {mm_a_flags, f32_bits(kNormEps)};
            const int tt_mm_a[13] = {-1, -1, -1, -1, -1, -1, pt(21), -1, -1, pt(31), -1, -1, -1};
            sob.add_tpc(pl, k_.mega_mhc_f8, t_mm_a, s_mm_a, UT, /*is_final=*/true, -2, 0, 24,
                        pre_db_patch ? std::span<const int>(tt_mm_a) : std::span<const int>{});
            return;
        }
        if (!use_seam_a_mega) {
            if (use_hbm_fp8_dense_) {
                DirectTpcTensor t_hp[8] = {
                    t2(o_attn_out_addr, DType::BF16, kDim, hm_wob * UT),
                    t2(o_attn_out_addr, DType::BF16, kDim, UT),
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t2(sc_.hc_post, DType::F32, 4, UT),
                    t2(sc_.hc_comb, DType::F32, 16, UT),
                    t3(sc_.h, DType::BF16, kDim, 4, UT),
                    t1(f8_wob_scale_addr_[l], DType::F32, kDim),
                    t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                };
                const uint32_t s_hp[2] = {0u, hilo_wob ? 1u : 0u};
                const int tt_hp[8] = {-1, -1, -1, -1, -1, -1, pt(21), -1};
                sob.add_tpc(pl, k_.hc_post_f8, t_hp, s_hp, 40u * UT, false, -2, 0, 24,
                            pre_db_patch ? std::span<const int>(tt_hp) : std::span<const int>{});
            } else {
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
        }
    }

    // 6. P9-1 C1 Zero-Bounce FFN Overlap (c1_zb_mode == 1: HBM FP8 local MoE; c1_zb_mode == 2: SRAM MXFP4 compact pack)
    if (c1_zb_mode > 0 && B_local == 1 && use_hbm_bf16_dense_ && use_p4_fused_path_ && !use_mme_hcmix) {
        const int sob_hp = sob.last_sob;
        const uint32_t cred_hp = sob.last_credits;
        const uint32_t e_loc = uint32_t(ep_local_experts());
        const uint32_t e_start = uint32_t(ep_e_start_default());
        const uint32_t s_eps_fn[1] = {f32_bits(kNormEps)};
        const uint64_t y_dst = (cfg_.world_size > 1) ? sc_.y_moe_part : sc_.y_moe_sum;
        const bool use_seam_a_mega = use_c1_mega_mhc_;

        if (use_seam_a_mega) {
            DirectTpcTensor t_mm_a[13] = {
                t2(o_attn_out_addr, DType::BF16, kDim, hm_wob * UT),
                t2(o_attn_out_addr, DType::BF16, kDim, UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, 16, UT),
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t1(f8_wob_scale_addr_[l], DType::F32, kDim),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            };
            const uint32_t mm_a_flags = 2u /*MM_SCALE_SUB*/
                | (hilo_wob ? 8u /*MM_SUB_HILO*/ : 0u)
                | 32u /*MM_DO_NORM*/
                | 64u /*MM_OUT_BF16*/
                | ((c1_zb_mode == 2 || c1_zb_mode == 3) ? 128u /*MM_OUT_F8*/ : 0u);
            const uint32_t s_mm_a[2] = {mm_a_flags, f32_bits(kNormEps)};
            const int tt_mm_a[13] = {-1, -1, -1, -1, -1, -1, pt(21), -1, -1, pt(31), -1, -1, -1};
            sob.add_tpc(pl, k_.mega_mhc_f8, t_mm_a, s_mm_a, UT, false, -2, 0, 24,
                        pre_db_patch ? std::span<const int>(tt_mm_a) : std::span<const int>{});
        } else if (c1_zb_mode == 2 || c1_zb_mode == 3) {
            DirectTpcTensor t_fn[6] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                t2(sc_.moe_x_scale, DType::F32, 64u, UT),
            };
            const int tt_fn[6] = {-1, -1, pt(31), -1, -1, -1};
            sob.add_tpc(pl, k_.final_norm_f8, t_fn, s_eps_fn, UT, false, -2, 0, 24,
                        pre_db_patch ? std::span<const int>(tt_fn) : std::span<const int>{});
        } else {
            DirectTpcTensor t_fn[4] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
            };
            const int tt_fn[4] = {-1, -1, pt(31), -1};
            sob.add_tpc(pl, k_.final_norm, t_fn, s_eps_fn, UT, false, -2, 0, 24,
                        pre_db_patch ? std::span<const int>(tt_fn) : std::span<const int>{});
        }
        const int sob_xn = sob.last_sob;
        const uint32_t cred_xn = sob.last_credits;

        const int sob_gw = sob.next_sob++;
        uint32_t cred_gw = 0u;
        const bool use_sk2_gt_zb = cfg_.mme_splitk && (T == 6 || T == 8 || T == 12) &&
                                   (mme_gate_sk2_t6_.signal_count > 0) && (rt_.sram_usable() >= (512ull << 10));
        const uint64_t gt_dst_zb = use_sk2_gt_zb ? align256_u(rt_.sram_base()) : sc_.gate_logits;
        const MmeTemplate& tmpl_gt_zb = use_sk2_gt_zb
            ? pick_c1_tree_mme_checked(T, mme_gate_sk2_t6_, mme_gate_sk2_t8_, mme_gate_sk2_t12_)
            : pick_c1_tree_mme_checked(T, mme_gate_t6_, mme_gate_t8_, mme_gate_t16_);
        const std::array<int, 4> pt_gt_zb = {-1, pt(35), -1, -1};
        pl.add_mme(tmpl_gt_zb, sc_.x_norm, shared_w_->addr(lp + ".gate.w"), gt_dst_zb,
                   0, sob_xn, cred_xn, sob_gw, pt_gt_zb);
        cred_gw += tmpl_gt_zb.signal_count;

        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, UT),
            t2(shared_w_->addr(lp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 32u, UT),
        };
        const int tt_mp_zb[3] = {-1, pt(28), -1};
        cred_gw += sob.add_tpc_into(pl, k_.hc_mix_proj, t_mp, s_eps_fn, 24u * tb6,
                                    use_seam_a_mega ? sob_xn : sob_hp,
                                    use_seam_a_mega ? cred_xn : cred_hp, sob_gw, 24u,
                                    pre_db_patch ? std::span<const int>(tt_mp_zb) : std::span<const int>{});

        const int sob_ready = sob.next_sob++;
        uint32_t cred_ready = 0u;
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
        const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK) | (use_sk2_gt_zb ? 0x10000u : 0u),
                                  eplb_route_e_start(l, T, e_start), e_loc};
        const uint32_t gt_rows_zb = use_sk2_gt_zb ? (2u * UT) : UT;
        if (ep4_eplb_active_) {
            DirectTpcTensor t_rg[6] = {
                t2(gt_dst_zb, DType::F32, kNumExperts, gt_rows_zb),
                t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                t1(eplb_lut_addr(l), DType::I32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            const int tt_rg[6] = {-1, pt(36), pt(37), -1, -1, -1};
            const int st_rg[4] = {-1, -1, pt(10), -1};
            cred_ready += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, UT, sob_gw, cred_gw, sob_ready, 24u,
                                           pre_db_patch ? std::span<const int>(tt_rg) : std::span<const int>{},
                                           pre_db_patch ? std::span<const int>(st_rg) : std::span<const int>{});
        } else {
            DirectTpcTensor t_rg[5] = {
                t2(gt_dst_zb, DType::F32, kNumExperts, gt_rows_zb),
                t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
            };
            const int tt_rg[5] = {-1, pt(36), -1, -1, -1};
            cred_ready += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UT, sob_gw, cred_gw, sob_ready, 24u,
                                           pre_db_patch ? std::span<const int>(tt_rg) : std::span<const int>{});
        }

        DirectTpcTensor t_sko[6] = {
            t2(sc_.hc_mixes, DType::F32, 32u, UT),
            t1(shared_w_->addr(lp + ".hc_ffn.scale"), DType::F32, 3),
            t1(shared_w_->addr(lp + ".hc_ffn.base"), DType::F32, 24),
            t2(sc_.pre_mix_a, DType::F32, 4, UT),
            t2(sc_.hc_post, DType::F32, 4, UT),
            t2(sc_.hc_comb, DType::F32, 16, UT),
        };
        const bool sk_split_zb = dsv41_sinkhorn_split_eligible(UT, 24u);
        const uint32_t s_sko[2] = {f32_bits(kHcEps), dsv41_sinkhorn_iters_arg(20u, sk_split_zb)};
        const int tt_sko_zb[6] = {-1, pt(29), pt(30), -1, -1, -1};
        cred_ready += sob.add_tpc_into(pl, k_.hc_sinkhorn_only, t_sko, s_sko,
                                       sk_split_zb ? (2u * UT) : UT, -1, 0u, sob_ready, 24u,
                                       pre_db_patch ? std::span<const int>(tt_sko_zb) : std::span<const int>{});

        sob.last_sob = sob_ready;
        sob.last_credits = cred_ready;

        if (c1_zb_mode == 2) {
            const uint32_t k_sram = uint32_t(c1_sram_kcap_);
            const uint32_t l_off = uint32_t((l - c1_zb_sram_start()) * int(e_loc));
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
            const uint32_t s_pk[3] = {l_off, k_sram, e_loc};
            const int st_pk[3] = {pt(11), -1, -1};
            sob.add_tpc(pl, k_.c1_moe_pack, t_pk, s_pk, UT, /*is_final=*/true, -2, 0, 24, {},
                        pre_db_patch ? std::span<const int>(st_pk) : std::span<const int>{});
            return;
        }

        // c1_zb_mode == 1: overlap shared-expert gate+up MME behind local TPC vMoE (~150 us)!
        pl.end_mme_stage();
        const std::array<int, 4> pt_sh13_zb = {-1, pt(38), -1, -1};
        if (use_fp8_shared_expert_) {
            pl.add_mme(pick_ver_f8_sh(f8_sh13_, T, hilo_sh), sc_.x_ffn_f8, bf16_sh13_addr_[l], sc_.sh_y,
                       0, sob_ready, cred_ready, -1, pt_sh13_zb);
        } else {
            pl.add_mme(mme_sh13_t6_, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y,
                       0, sob_ready, cred_ready, -1, pt_sh13_zb);
        }

        // c1_zb_mode == 1: HBM FP8 local routed MoE with exact BF16 activations (zero host bounces!)
        validate_ep_only_vmoe_allowed(use_tp_moe(), use_tp_w13_tb(), "dspark:c1_zb_mode1");
        DirectTpcTensor t_pl[3] = {
            t2(sc_.idx_local, DType::I32, kTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
        };
        const uint32_t s_eloc[1] = {e_loc};
        sob.add_tpc(pl, k_.moe_plan, t_pl, s_eloc, 1u);

        const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
        // Never feed startup-rotated WHT-64 w2_c_code_addr_[l] into unrotated mxfp4_vmoe_f8_dn on unpromoted SRAM layers.
        if (c1_zb_mode == 3 && use_moe_fp8_143_ && (fp8_w13_addr_[l] != 0 || !layer_uses_wht64(l))) {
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
                sob.add_tpc(pl, k_.f8_vmoe_f8_dn, t_dn, {}, 24u);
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
                sob.add_tpc(pl, k_.mxfp4_vmoe_f8_dn, t_dn, {}, 24u);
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
            const int tt_up[7] = {-1, -1, -1, -1, pt(39), pt(40), -1};
            const int st_up[1] = {pt(12)};
            sob.add_tpc(pl, k_.f8_vmoe_up, t_up, s_lim_l, 24u, false, -2, 0, 24,
                        pre_db_patch ? std::span<const int>(tt_up) : std::span<const int>{},
                        pre_db_patch ? std::span<const int>(st_up) : std::span<const int>{});

            DirectTpcTensor t_dn[6] = {
                t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
                t2(sc_.moe_grp, DType::I32, 384, 4),
                t1(sc_.moe_meta, DType::I32, 64),
                t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, e_loc),
                t2(w2_c_scale_addr_[l], DType::BF16, kDim, e_loc),
                t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
            };
            const int tt_dn[6] = {-1, -1, -1, pt(41), pt(42), -1};
            sob.add_tpc(pl, k_.f8_vmoe_dn, t_dn, {}, 24u, false, -2, 0, 24,
                        pre_db_patch ? std::span<const int>(tt_dn) : std::span<const int>{});
        } else if (fp8_w13_addr_[l] != 0) {
            DirectTpcTensor t_up[6] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.moe_grp, DType::I32, 384, 4),
                t1(sc_.moe_meta, DType::I32, 64),
                t2(sc_.top_w, DType::F32, kTopK, UT),
                t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, e_loc),
                t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
            };
            const int tt_up[6] = {-1, -1, -1, -1, pt(39), -1};
            sob.add_tpc(pl, k_.h8_vmoe_up, t_up, s_lim, 24u, false, -2, 0, 24,
                        pre_db_patch ? std::span<const int>(tt_up) : std::span<const int>{});

            DirectTpcTensor t_dn[5] = {
                t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
                t2(sc_.moe_grp, DType::I32, 384, 4),
                t1(sc_.moe_meta, DType::I32, 64),
                t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, e_loc),
                t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
            };
            const int tt_dn[5] = {-1, -1, -1, pt(41), -1};
            sob.add_tpc(pl, k_.h8_vmoe_dn, t_dn, {}, 24u, false, -2, 0, 24,
                        pre_db_patch ? std::span<const int>(tt_dn) : std::span<const int>{});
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
            sob.add_tpc(pl, k_.mxfp4_vmoe_dn, t_dn, {}, 24u);
        }

        const bool f32_moe = !use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1);
        DirectTpcTensor t_rd[3] = {
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
            t2(sc_.idx_local, DType::I32, kTopK, UT),
            t2(y_dst, f32_moe ? DType::F32 : DType::BF16, kDim, UT),
        };
        const uint32_t s_rd[1] = {f32_moe ? 2u : 0u};
        sob.add_tpc(pl, k_.moe_reduce, t_rd, s_rd, 20u * UT, /*is_final=*/true);
        return;
    }

    // 6. HC FFN mixes (Direct BF16 MME!) + Sinkhorn + hc_pre + ffn_norm -> x_norm [5120, T]
    if (!include_c1_moe && (pack_fp8_ag || include_c1_sram_prep) && !use_mme_hcmix &&
        use_moe_fp8_143_ && use_p4_fused_path_) {
        const uint32_t e_loc = uint32_t(ep_local_experts());
        const uint32_t e_start = uint32_t(ep_e_start_default());
        const uint32_t s_eps_fn[1] = {f32_bits(kNormEps)};
        const MmeTemplate* gt_tmpl = &pick_verify_mme_checked(
            T, mme_gate_t6_, mme_gate_t16_, mme_gate_t32_, mme_gate_t48_, mme_gate_t96_, mme_p_gate_128_);

        DirectTpcTensor t_f8_dst = t2(sc_.x_glob_fp8, DType::U8, kDim, UT);
        if (pack_fp8_ag) {
            t_f8_dst = t2(sc_.act_f8, DType::U8, kDim, UT);
            t_f8_dst.strides[0] = 1u;
            t_f8_dst.strides[1] = 5376u;
        }
        const int sob_hp = sob.last_sob;
        const uint32_t cred_hp = sob.last_credits;
        DirectTpcTensor t_fn[6] = {
            t3(sc_.h, DType::BF16, kDim, 4, UT),
            t2(sc_.pre_mix_b, DType::F32, 4, UT),
            t1(shared_w_->addr(lp + ".ffn_norm"), DType::BF16, kDim),
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t_f8_dst,
            t2(sc_.moe_x_scale, DType::F32, 64u, UT),
        };
        sob.add_tpc(pl, k_.final_norm_f8, t_fn, s_eps_fn, UT);
        const int sob_xn = sob.last_sob;
        const uint32_t cred_xn = sob.last_credits;

        const int sob_gw = sob.next_sob++;
        uint32_t cred_gw = 0u;
        pl.add_mme(*gt_tmpl, sc_.x_norm, shared_w_->addr(lp + ".gate.w"), sc_.gate_logits,
                   0, sob_xn, cred_xn, sob_gw);
        cred_gw += gt_tmpl->signal_count;

        DirectTpcTensor t_mp[3] = {
            t2(sc_.h, DType::BF16, 4 * kDim, UT),
            t2(shared_w_->addr(lp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
            t2(sc_.hc_mixes, DType::F32, 32u, UT),
        };
        cred_gw += sob.add_tpc_into(pl, k_.hc_mix_proj, t_mp, s_eps_fn, 24u * tb6, sob_hp, cred_hp, sob_gw);

        const int sob_ready = sob.next_sob++;
        uint32_t cred_ready = 0u;
        if (use_fp8_shared_expert_) {
            const uint32_t sh_hm = hilo_sh ? 2u : 1u;
            DirectTpcTensor t_shx[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_ffn_f8, DType::U8, kDim, sh_hm * UT),
                t2(sc_.sh_x_scale, DType::F32, 64u, UT),
            };
            cred_ready += sob.add_tpc_into(pl, hilo_sh ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn,
                                           t_shx, {}, UT, sob_xn, cred_xn, sob_ready);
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
        const bool sk_split_nonzb = dsv41_sinkhorn_split_eligible(UT, 24u);
        const uint32_t s_sko[2] = {f32_bits(kHcEps), dsv41_sinkhorn_iters_arg(20u, sk_split_nonzb)};
        cred_ready += sob.add_tpc_into(pl, k_.hc_sinkhorn_only, t_sko, s_sko,
                                       sk_split_nonzb ? (2u * UT) : UT, -1, 0u, sob_ready);

        sob.last_sob = sob_ready;
        sob.last_credits = cred_ready;
        if (pack_fp8_ag) {
            const uint32_t s_rpkt[4] = {0u, uint32_t(kTopK), e_start, e_loc};
            DirectTpcTensor t_rpkt[9] = {
                t2(sc_.act_f8, DType::I32, 1344u, UT),
                t2(sc_.idx_glob, DType::I32, kTopK, UT),
                t2(sc_.idx_local, DType::I32, kTopK, UT),
                t2(sc_.top_w, DType::I32, kTopK, UT),
                t2(sc_.moe_route_cnt, DType::I32, 128u, 24u),
                t3(sc_.moe_tok_em, DType::I32, 4u, e_loc, 24u),
                t2(sc_.moe_route_cnt, DType::I32, 128u, 24u),
                t2(sc_.moe_x_scale, DType::I32, 64u, UT),
                t1(sc_.tok_active, DType::I32, UT),
            };
            sob.add_tpc(pl, k_.route_pkt_f8, t_rpkt, s_rpkt, UT, /*is_final=*/true);
        } else {
            const uint32_t max_per_tpc = std::max<uint32_t>(4u, (UT + 23u) / 24u);
            uint64_t s_cnt = 0, s_hits = 0;
            uint32_t cnt_stride = 64u;
            sram_route_addrs(rt_.sram_base(), /*high_sram=*/true, s_cnt, s_hits, cnt_stride, e_loc);
            DirectTpcTensor t_rp[5] = {
                t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UT),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t3(s_hits, DType::I32, max_per_tpc, e_loc, 24u),
                t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                t1(sc_.tok_active, DType::I32, 1u),
            };
            const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc};
            sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u, /*is_final=*/true);
        }
        return;
    }

    // 6. HC FFN mixes (Direct BF16 MME!) + Sinkhorn + hc_pre + ffn_norm -> x_norm [5120, T]
    {
        if (use_mme_hcmix) {
            const MmeTemplate& tmpl_hc = pick_ver_mme(mme_hcmix_t6_, mme_hcmix_t12_, mme_hcmix_t24_, mme_hcmix_t48_, mme_hcmix_t96_, mme_p_hcmix_128_);
            const std::array<int, 4> pt_hc = {-1, pt(28), -1, -1};
            sob.add_mme(pl, tmpl_hc, sc_.h, bf16_hc_ffn_fn_[l], sc_.hc_mixes, false, -2, 0, pt_hc);
        } else {
            DirectTpcTensor t_mp[3] = {
                t2(sc_.h, DType::BF16, 4 * kDim, UT),
                t2(shared_w_->addr(lp + ".hc_ffn.fn"), DType::F32, 4 * kDim, 24),
                t2(sc_.hc_mixes, DType::F32, 24, UT),
            };
            const uint32_t s_mp[1] = {f32_bits(kNormEps)};
            const int tt_mp[3] = {-1, pt(28), -1};
            sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_mp, 24u * tb6, false, -2, 0, 24,
                        pre_db_patch ? std::span<const int>(tt_mp) : std::span<const int>{});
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
        const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u | (use_mme_hcmix ? 0x100u : 0u)};
        const int tt_sk[10] = {-1, -1, -1, pt(29), pt(30), pt(31), -1, -1, -1, -1};
        sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT,
                    /*is_final=*/!include_c1_moe && !pack_fp8_ag && !include_c1_sram_prep && !use_fp8_shared_expert_,
                    -2, 0, 24, pre_db_patch ? std::span<const int>(tt_sk) : std::span<const int>{});
    }

    if (!include_c1_moe) {
        if (pack_fp8_ag) {
            const uint32_t e_loc = uint32_t(ep_local_experts());
            const uint32_t e_start = uint32_t(ep_e_start_default());
            const MmeTemplate* gt_tmpl = &pick_verify_mme_checked(
                T, mme_gate_t6_, mme_gate_t16_, mme_gate_t32_, mme_gate_t48_, mme_gate_t96_, mme_p_gate_128_);
            const int sob_xn = sob.last_sob;
            const uint32_t cred_xn = sob.last_credits;
            const int sob_gt = sob.next_sob++;
            pl.add_mme(*gt_tmpl, sc_.x_norm, shared_w_->addr(lp + ".gate.w"), sc_.gate_logits,
                       0, sob_xn, cred_xn, sob_gt);

            DirectTpcTensor t_pkt_b = t2(sc_.act_f8, DType::U8, kDim, UT);
            t_pkt_b.strides[0] = 1u;
            t_pkt_b.strides[1] = 5376u;
            const int sob_ready = sob.next_sob++;
            uint32_t cred_ready = 0;
            if (use_moe_fp8_143_) {
                DirectTpcTensor t_cast[3] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t_pkt_b,
                    t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                };
                cred_ready += sob.add_tpc_into(pl, k_.bf16_to_f8_dyn, t_cast, {}, UT, sob_xn, cred_xn, sob_ready);
            } else {
                DirectTpcTensor t_cast[2] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t_pkt_b,
                };
                cred_ready += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UT, sob_xn, cred_xn, sob_ready);
            }
            if (use_fp8_shared_expert_) {
                const uint32_t sh_hm = hilo_sh ? 2u : 1u;
                DirectTpcTensor t_shx[3] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.x_ffn_f8, DType::U8, kDim, sh_hm * UT),
                    t2(sc_.sh_x_scale, DType::F32, 64u, UT),
                };
                cred_ready += sob.add_tpc_into(pl, hilo_sh ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn,
                                               t_shx, {}, UT, sob_xn, cred_xn, sob_ready);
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
                cred_ready += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, UT, sob_gt, gt_tmpl->signal_count, sob_ready);
            } else {
                DirectTpcTensor t_rg[5] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                    t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t2(sc_.top_w, DType::F32, kTopK, UT),
                    t2(sc_.idx_glob, DType::I32, kTopK, UT),
                };
                cred_ready += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UT, sob_gt, gt_tmpl->signal_count, sob_ready);
            }

            sob.last_sob = sob_ready;
            sob.last_credits = cred_ready;
            const uint32_t s_rpkt[4] = {0u, uint32_t(kTopK), e_start, e_loc};
            if (use_moe_fp8_143_) {
                DirectTpcTensor t_rpkt[9] = {
                    t2(sc_.act_f8, DType::I32, 1344u, UT),
                    t2(sc_.idx_glob, DType::I32, kTopK, UT),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t2(sc_.top_w, DType::I32, kTopK, UT),
                    t2(sc_.moe_route_cnt, DType::I32, 128u, 24u),
                    t3(sc_.moe_tok_em, DType::I32, 4u, e_loc, 24u),
                    t2(sc_.moe_route_cnt, DType::I32, 128u, 24u),
                    t2(sc_.moe_x_scale, DType::I32, 64u, UT),
                    t1(sc_.tok_active, DType::I32, UT),
                };
                sob.add_tpc(pl, k_.route_pkt_f8, t_rpkt, s_rpkt, UT, /*is_final=*/true);
            } else {
                DirectTpcTensor t_rpkt[8] = {
                    t2(sc_.act_f8, DType::I32, 1344u, UT),
                    t2(sc_.idx_glob, DType::I32, kTopK, UT),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t2(sc_.top_w, DType::I32, kTopK, UT),
                    t2(sc_.moe_route_cnt, DType::I32, 128u, 24u),
                    t3(sc_.moe_tok_em, DType::I32, 4u, e_loc, 24u),
                    t2(sc_.moe_route_cnt, DType::I32, 128u, 24u),
                    t1(sc_.tok_active, DType::I32, UT),
                };
                sob.add_tpc(pl, k_.route_pkt, t_rpkt, s_rpkt, UT, /*is_final=*/true);
            }
        } else if (include_c1_sram_prep) {
            const uint32_t e_loc = uint32_t(ep_local_experts());
            const uint32_t e_start = uint32_t(ep_e_start_default());
            const int sob_xn = sob.last_sob;
            const uint32_t cred_xn = sob.last_credits;
            const int sob_gt = sob.next_sob++;
            pl.add_mme(mme_gate_t6_, sc_.x_norm, shared_w_->addr(lp + ".gate.w"), sc_.gate_logits,
                       0, sob_xn, cred_xn, sob_gt);

            const int sob_ready = sob.next_sob++;
            uint32_t cred_ready = 0;
            if (use_moe_fp8_143_) {
                DirectTpcTensor t_cast[3] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                    t2(sc_.moe_x_scale, DType::F32, 64u, UT),
                };
                cred_ready += sob.add_tpc_into(pl, k_.bf16_to_f8_dyn, t_cast, {}, UT, sob_xn, cred_xn, sob_ready);
            } else {
                DirectTpcTensor t_cast[2] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.x_glob_fp8, DType::U8, kDim, UT),
                };
                cred_ready += sob.add_tpc_into(pl, k_.bf16_to_h8, t_cast, {}, 20u * UT, sob_xn, cred_xn, sob_ready);
            }
            if (use_fp8_shared_expert_) {
                const uint32_t sh_hm = hilo_sh ? 2u : 1u;
                DirectTpcTensor t_shx[3] = {
                    t2(sc_.x_norm, DType::BF16, kDim, UT),
                    t2(sc_.x_ffn_f8, DType::U8, kDim, sh_hm * UT),
                    t2(sc_.sh_x_scale, DType::F32, 64u, UT),
                };
                cred_ready += sob.add_tpc_into(pl, hilo_sh ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn,
                                               t_shx, {}, UT, sob_xn, cred_xn, sob_ready);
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
                cred_ready += sob.add_tpc_into(pl, k_.route_gate_eplb, t_rg, s_rg, UT, sob_gt, mme_gate_t6_.signal_count, sob_ready);
            } else {
                DirectTpcTensor t_rg[5] = {
                    t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
                    t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
                    t2(sc_.idx_local, DType::I32, kTopK, UT),
                    t2(sc_.top_w, DType::F32, kTopK, UT),
                    t2(sc_.idx_glob, DType::I32, kTopK, UT),
                };
                cred_ready += sob.add_tpc_into(pl, k_.route_gate, t_rg, s_rg, UT, sob_gt, mme_gate_t6_.signal_count, sob_ready);
            }

            sob.last_sob = sob_ready;
            sob.last_credits = cred_ready;
            const uint32_t max_per_tpc = std::max<uint32_t>(4u, (UT + 23u) / 24u);
            uint64_t s_cnt = 0, s_hits = 0;
            uint32_t cnt_stride = 64u;
            sram_route_addrs(rt_.sram_base(), /*high_sram=*/true, s_cnt, s_hits, cnt_stride, e_loc);
            DirectTpcTensor t_rp[5] = {
                t1(sc_.idx_local, DType::I32, uint32_t(kTopK) * UT),
                t2(s_cnt, DType::I32, cnt_stride, 24u),
                t3(s_hits, DType::I32, max_per_tpc, e_loc, 24u),
                t2(sc_.moe_route_cnt, DType::I32, cnt_stride, 24u),
                t1(sc_.tok_active, DType::I32, 1u),
            };
            const uint32_t s_rp[2] = {uint32_t(kTopK), e_loc};
            sob.add_tpc(pl, k_.moe_route_pack, t_rp, s_rp, 24u, /*is_final=*/true);
        } else if (use_fp8_shared_expert_) {
            const uint32_t sh_hm = hilo_sh ? 2u : 1u;
            DirectTpcTensor t_shx[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_ffn_f8, DType::U8, kDim, sh_hm * UT),
                t2(sc_.sh_x_scale, DType::F32, 64u, UT),
            };
            sob.add_tpc(pl, hilo_sh ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_shx, {}, UT, /*is_final=*/true);
        }
        return;
    }

    // 7. C1 Verify (T=6) local EP routed MoE using grouped zero-spill FP8_152 TPC (deduplicates shared experts across K=6!)
    const int e_loc = ep_local_experts();
    const int e_start = ep_e_start_default();
    const uint64_t y_dst = (cfg_.world_size > 1) ? sc_.y_moe_part : sc_.y_moe_sum;

    const int sob_xn_c1 = sob.last_sob;
    const uint32_t cred_xn_c1 = sob.last_credits;
    sob.add_mme(pl, mme_gate_t6_, sc_.x_norm, shared_w_->addr(lp + ".gate.w"), sc_.gate_logits);
    if (use_fp8_shared_expert_) {
        const uint32_t sh_hm = hilo_sh ? 2u : 1u;
        const int sob_shx = sob.next_sob++;
        DirectTpcTensor t_shx[3] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.x_ffn_f8, DType::U8, kDim, sh_hm * UT),
            t2(sc_.sh_x_scale, DType::F32, 64u, UT),
        };
        const uint32_t cred_shx = sob.add_tpc_into(
            pl, hilo_sh ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn,
            t_shx, {}, UT, sob_xn_c1, cred_xn_c1, sob_shx);
        pl.end_mme_stage();
        pl.add_mme(pick_ver_f8_sh(f8_sh13_, kVerifyK, hilo_sh), sc_.x_ffn_f8, bf16_sh13_addr_[l], sc_.sh_y, 0, sob_shx, cred_shx, -1);
    } else if (use_hbm_bf16_dense_) {
        pl.end_mme_stage();
        pl.add_mme(mme_sh13_t6_, sc_.x_norm, bf16_sh13_addr_[l], sc_.sh_y, 0, sob.last_sob, sob.last_credits, -1);
    }

    const uint32_t s_rg[4] = {f32_bits(kRouteScale), uint32_t(kTopK), eplb_route_e_start(l, T, uint32_t(e_start)), uint32_t(e_loc)};
    if (ep4_eplb_active_) {
        DirectTpcTensor t_rg[6] = {
            t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
            t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
            t1(eplb_lut_addr(l), DType::I32, kNumExperts),
            t2(sc_.idx_local, DType::I32, kTopK, UT),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t2(sc_.idx_glob, DType::I32, kTopK, UT),
        };
        sob.add_tpc(pl, k_.route_gate_eplb, t_rg, s_rg, UT);
    } else {
        DirectTpcTensor t_rg[5] = {
            t2(sc_.gate_logits, DType::F32, kNumExperts, UT),
            t1(shared_w_->addr(lp + ".gate.bias"), DType::F32, kNumExperts),
            t2(sc_.idx_local, DType::I32, kTopK, UT),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t2(sc_.idx_glob, DType::I32, kTopK, UT),
        };
        sob.add_tpc(pl, k_.route_gate, t_rg, s_rg, UT);
    }

    DirectTpcTensor t_pl[3] = {
        t2(sc_.idx_local, DType::I32, kTopK, UT),
        t2(sc_.moe_grp, DType::I32, 384, 4),
        t1(sc_.moe_meta, DType::I32, 64),
    };
    validate_ep_only_vmoe_allowed(use_tp_moe(), use_tp_w13_tb(), "dspark:c1_verify_grouped");
    const uint32_t s_eloc[1] = {uint32_t(e_loc)};
    sob.add_tpc(pl, k_.moe_plan, t_pl, s_eloc, 1u);

    const uint32_t s_lim[1] = {f32_bits(kSwigluLimit)};
    if (fp8_w13_addr_[l] != 0 && use_moe_fp8_143_) {
        DirectTpcTensor t_up[7] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, uint32_t(e_loc)),
            t2(w13_c_scale_addr_[l], DType::BF16, 2 * kInterDim, uint32_t(e_loc)),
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
            t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, uint32_t(e_loc)),
            t2(w2_c_scale_addr_[l], DType::BF16, kDim, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
        };
        sob.add_tpc(pl, k_.f8_vmoe_dn, t_dn, {}, 24u);
    } else if (fp8_w13_addr_[l] != 0) {
        DirectTpcTensor t_up[6] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t3(fp8_w13_addr_[l], DType::U8, 2 * kInterDim, kDim, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
        };
        sob.add_tpc(pl, k_.h8_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[5] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(fp8_w2_addr_[l], DType::U8, kDim, kInterDim, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
        };
        sob.add_tpc(pl, k_.h8_vmoe_dn, t_dn, {}, 24u);
    } else {
        DirectTpcTensor t_up[7] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t2(sc_.top_w, DType::F32, kTopK, UT),
            t3(expert_w_->addr(lp + ".moe.w13.w"), DType::U8, 2 * kInterDim, kDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(lp + ".moe.w13.s"), DType::U8, 2 * kInterDim, kDim / 32, uint32_t(e_loc)),
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_up, t_up, s_lim, 24u);

        DirectTpcTensor t_dn[6] = {
            t3(sc_.moe_act, DType::BF16, kInterDim, kTopK, UT),
            t2(sc_.moe_grp, DType::I32, 384, 4),
            t1(sc_.moe_meta, DType::I32, 64),
            t3(expert_w_->addr(lp + ".moe.w2.w"), DType::U8, kDim, kInterDim / 2, uint32_t(e_loc)),
            t3(expert_w_->addr(lp + ".moe.w2.s"), DType::U8, kDim, kInterDim / 32, uint32_t(e_loc)),
            t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
        };
        sob.add_tpc(pl, k_.mxfp4_vmoe_dn, t_dn, {}, 24u);
    }

    const bool f32_moe = !use_tp4_dense_ && use_hcl_fp32_ && (cfg_.world_size > 1);
    DirectTpcTensor t_rd[3] = {
        t3(sc_.y_moe_grp, DType::BF16, kDim, kTopK, UT),
        t2(sc_.idx_local, DType::I32, kTopK, UT),
        t2(y_dst, f32_moe ? DType::F32 : DType::BF16, kDim, UT),
    };
    const uint32_t s_rd[1] = {f32_moe ? 2u : 0u};
    sob.add_tpc(pl, k_.moe_reduce, t_rd, s_rd, 20u * UT, /*is_final=*/true);
}


}  // namespace g2m
