// SPDX-License-Identifier: Apache-2.0
// W7.1 (8c) + W7.2 (4c W7-Lite-4c) True Hybrid Batch:
// Fuses active Decode verify streams [0..N_dec_pad-1] with a right-aligned Prefill slice
// [UT - N_pf .. UT - 1] (UT in {128, 256}) into a single shared Dense + MoE pass across L0..L20,
// then shrinks natively to pure Decode dspark_dp_[B_plan] on L21..L39 when no DP rank enters the
// final 256-token YOCO tail (delta_HBM = +0 B, reuses pf128_/pf256_ Dense/MoE/Head plans).
#include "dsv41_internal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <stdexcept>
#include <vector>

namespace g2m {
using namespace dsv41_detail;

bool Dsv41Engine::supports_hybrid_step() const noexcept {
    if (!dspark_enabled_ || dfly2_enabled_ || !use_hbm_bf16_dense_) return false;
    if (!kv_.compact_idx || !kv_.compact_cmp) return false;
    if (is_dp2_tp4()) return false;  // 8c DP2xTP4 uses Escape-PF + CMD_DSPARK_DP (dp_groups=2 != world_size)
    if (use_sym_dense_hilo_ && (dense_hilo_var_bits_ != 0u)) return false;  // Fail-closed: hyb plans are uniform across layers
    if (cfg_.max_prefill_tokens < kWinSize) return false;
    if (rt_.sram_usable() < (45ull << 20)) return false;
    if (!use_hbm_fp8_moe_ && !use_sram_fp8_moe_) return false;
    if (mme_p_idx_dot_t16_8192_.signal_count == 0 || mme_d_idx_dot_t1_8192_.signal_count == 0) return false;
    if (mme_p_idxwk_128_.signal_count == 0 || mme_p_comp_128_.signal_count == 0 ||
        mme_p_comp_bf16_128_.signal_count == 0) {
        return false;
    }
    if (use_tp4_dense_) {
        if (mme_att_qk_16_256_.signal_count == 0 || mme_att_pv_16_256_.signal_count == 0 ||
            mme_att_qk_16_640_.signal_count == 0 || mme_att_pv_16_640_.signal_count == 0) {
            return false;
        }
    } else {
        if (mme_att_qk_64_256_.signal_count == 0 || mme_att_pv_64_256_.signal_count == 0 ||
            mme_att_qk_64_640_.signal_count == 0 || mme_att_pv_64_640_.signal_count == 0) {
            return false;
        }
    }
    return true;
}

uint64_t Dsv41Engine::hybrid_est_code_bytes(int t_budget) noexcept {
    return (t_budget >= kWinCap) ? (4800ull << 10) : (3600ull << 10);
}

bool Dsv41Engine::hybrid_step_code_pool_ready(int t_budget) const noexcept {
    if (!supports_hybrid_step()) return false;
    if (t_budget != kWinSize && t_budget != kWinCap) return false;
    if (t_budget == kWinCap && (use_tp4_dense_ || cfg_.max_prefill_tokens < kWinCap ||
                                mme_p_idxwk_256_.signal_count == 0 || mme_p_comp_256_.signal_count == 0 ||
                                mme_p_comp_bf16_256_.signal_count == 0)) {
        return false;
    }
    const int hi = (t_budget == kWinCap) ? 1 : 0;
    const Prefill128Plans& pf = (hi == 1) ? pf256_ : pf128_;
    const bool need_dp = !use_tp4_dense_ && comm_ != nullptr && cfg_.world_size > 1;
    if (hyb_plans_[hi].built && pf.built && (!need_dp || pf.dp_built)) return true;
    uint64_t est = hyb_plans_[hi].built ? 0ull : hybrid_est_code_bytes(t_budget);
    if (!pf.built) est += (hi == 1) ? (5200ull << 10) : (4400ull << 10);
    else if (need_dp && !pf.dp_built) est += (1024ull << 10);
    const uint64_t cap = use_tp4_dense_ ? (72ull << 20) : (82ull << 20);
    return (rt_.code_pool_used_bytes() + est) <= cap;
}

void Dsv41Engine::prepare_hybrid_plans(int t_budget, bool need_dp) {
    if (t_budget != kWinSize && t_budget != kWinCap) {
        throw std::invalid_argument("dsv41: hybrid t_budget must be 128 or 256");
    }
    const int hi = (t_budget == kWinCap) ? 1 : 0;
    Prefill128Plans& pf = (hi == 1) ? pf256_ : pf128_;
    HybridPlans& hyb = hyb_plans_[hi];

    prepare_prefill_chunk(pf, t_budget, need_dp, /*force_hilo=*/false);
    if (hyb.built && (!need_dp || hyb.dp_built)) return;
    if (hyb.built && need_dp && !hyb.dp_built) {
        hyb.dp_built = true;
        return;
    }

    ensure_code_pool_headroom(hybrid_est_code_bytes(t_budget), /*keep_bi=*/-1, &pf, /*keep_ctx=*/3, /*allow_pf=*/true);
    const uint64_t cp_before = rt_.code_pool_used_bytes();

    const bool is256 = (t_budget == kWinCap);
    const uint32_t UT = uint32_t(t_budget);
    const uint32_t tb4 = UT / 4u;
    const uint32_t pf_base_tok = UT - uint32_t(kWinSize);  // 0 for UT=128, 128 for UT=256
    const uint32_t H_loc = uint32_t(tp4_heads());
    const uint32_t G_loc = uint32_t(tp4_woa_grps());
    const uint32_t kv_slots = uint32_t(kv_.max_slots);
    const uint32_t qm_win = cfg_.kv_quant_sim ? 1u : 0u;
    const uint32_t qm_cmp = cfg_.kv_quant_sim ? 2u : 0u;
    const uint32_t qm_idx = cfg_.kv_quant_sim ? 3u : 0u;
    const uint32_t s_eps[1] = {f32_bits(kNormEps)};
    const uint32_t s_rp1[3] = {0u, 1u, 0u};
    const uint32_t s_rp2[3] = {0u, 2u, uint32_t(-1)};  // per-token multi_pos: odd pos -> pos-1 (even)
    const uint64_t cos_win = rope_.cos_win->address();
    const uint64_t sin_win = rope_.sin_win->address();
    const uint64_t cos_cmp = rope_.cos_cmp->address();
    const uint64_t sin_cmp = rope_.sin_cmp->address();
    auto align256 = [](uint64_t x) { return (x + 255ull) & ~255ull; };

    // Match prepare_prefill_chunk(pf, t_budget, ..., force_hilo=false) flags identically!
    const bool hilo = use_hbm_fp8_dense_hilo_;
    const int hm_eff = (use_pf_dense_1pass_ && use_sym_dense_hilo_)
                           ? int(layer_hilo_mask_[0] & 63u)
                           : ((is256 && use_pf_dense_1pass_) ? (pf_hilo_mask_ & 63) : 63);
    const bool pf_wqkv_hilo = hilo && ((hm_eff & 2) != 0);
    const bool pf_wqb_hilo  = hilo && ((hm_eff & 4) != 0);
    const bool pf_woa_hilo  = hilo && ((hm_eff & 8) != 0);
    const uint32_t hm_wqkv = pf_wqkv_hilo ? 2u : 1u;
    const uint32_t hm_wqb  = pf_wqb_hilo  ? 2u : 1u;
    const uint32_t hm_att  = pf_woa_hilo  ? 2u : 1u;
    const bool use_s64 = use_sinkhorn_64lane_ && ((UT % 64u) == 0u);
    const bool use_mme_hcmix = use_hbm_bf16_dense_ && (t_budget > 24);
    const bool fuse_pf_o_f8 = use_hbm_fp8_dense_;
    hyb.fuse_o_f8 = fuse_pf_o_f8;

    // +0 B HBM disjoint per-token position views inside sc_.dfly_h_corr (+16 KiB / +17 KiB, <= 18432 B <= 30720 B min).
    hyb.hyb_pos_dec = sc_.dfly_h_corr + 16384ull;
    hyb.hyb_pos_pf  = sc_.dfly_h_corr + 17408ull;
    const uint64_t pos_all = sc_.pos_buf;
    const uint64_t pos_dec = hyb.hyb_pos_dec;
    const uint64_t pos_pf  = hyb.hyb_pos_pf;
    const uint64_t pos_pf_win = pos_pf + uint64_t(pf_base_tok) * 4ull;

    struct F8TiledPick {
        const MmeTemplate* tmpl;
        uint32_t slices;
        uint32_t slice_rows;
    };
    auto pick_f8_tiled = [](const DenseF8Mmes& g, uint32_t total_rows) -> F8TiledPick {
        if (total_rows >= 512u && (total_rows % 512u) == 0u && g.p512.signal_count > 0)
            return {&g.p512, total_rows / 512u, 512u};
        if (total_rows == 256u && g.p256.signal_count > 0)
            return {&g.p256, 1u, 256u};
        return {&g.p128, total_rows / 128u, 128u};
    };
    auto emit_mme_tiled = [](SobTracker& sob_t, DirectPlan& pl, const MmeTemplate& tmpl,
                             uint64_t a_base, uint64_t b_base, uint64_t c_base,
                             uint32_t n_slices, uint64_t a_slice_bytes, uint64_t c_slice_bytes,
                             int wait_sob, uint32_t wait_cred, int dst_sob,
                             std::array<int, 4> tags = {-1, -1, -1, -1}) -> uint32_t {
        uint32_t creds = 0u;
        for (uint32_t s = 0; s < n_slices; ++s) {
            creds += sob_t.add_mme_into(pl, tmpl,
                                        a_base + uint64_t(s) * a_slice_bytes,
                                        b_base,
                                        c_base + uint64_t(s) * c_slice_bytes,
                                        (s == 0u) ? wait_sob : -1,
                                        (s == 0u) ? wait_cred : 0u,
                                        dst_sob, tags);
        }
        return creds;
    };

    const DenseF8Mmes& g_wqb = use_tp4_dense_ ? f8_wqb_tp4_ : f8_wqb_;
    const MmeTemplate& tm_hcmix   = is256 ? mme_p_hcmix_256_    : mme_p_hcmix_128_;
    const MmeTemplate& tm_wqa     = use_bf16_wqkv_
        ? (is256 ? mme_p_wqa_s1792_256_ : mme_p_wqa_s1792_128_)
        : (is256 ? mme_p_wqa_256_       : mme_p_wqa_128_);
    const MmeTemplate& tm_wkv     = use_bf16_wqkv_
        ? (is256 ? mme_p_wkv_s1792_256_ : mme_p_wkv_s1792_128_)
        : (is256 ? mme_p_wkv_256_       : mme_p_wkv_128_);
    const MmeTemplate& tm_wqb     = use_tp4_dense_
        ? (is256 ? mme_p_wqb_tp4_256_ : mme_p_wqb_tp4_128_)
        : (is256 ? mme_p_wqb_256_     : mme_p_wqb_128_);
    const MmeTemplate& tm_comp    = is256 ? mme_p_comp_256_     : mme_p_comp_128_;
    const MmeTemplate& tm_comp_bf = is256 ? mme_p_comp_bf16_256_: mme_p_comp_bf16_128_;
    const MmeTemplate& tm_idxwk   = is256 ? mme_p_idxwk_256_    : mme_p_idxwk_128_;
    const MmeTemplate& tm_idxqb   = is256 ? mme_p_idxqb_256_    : mme_p_idxqb_128_;
    const MmeTemplate& tm_swa_qk  = use_tp4_dense_ ? mme_att_qk_16_256_ : mme_att_qk_64_256_;
    const MmeTemplate& tm_swa_pv  = use_tp4_dense_ ? mme_att_pv_16_256_ : mme_att_pv_64_256_;
    const MmeTemplate& tm_sp_qk   = use_tp4_dense_ ? mme_att_qk_16_640_ : mme_att_qk_64_640_;
    const MmeTemplate& tm_sp_pv   = use_tp4_dense_ ? mme_att_pv_16_640_ : mme_att_pv_64_640_;

    const uint32_t isc_stride = sc_.idx_scores_stride;
    const uint32_t bmax_stride = sc_.cand_bmax_stride;
    const uint32_t isc_stride_dp = sc_.idx_scores_stride_dp;
    const uint32_t bmax_stride_dp = sc_.cand_bmax_stride_dp;

    // -------------------------------------------------------------------------
    // 1. hyb.qkv: per-token pos_all RoPE + dual win_kv commit (Decode [0..127] + PF [UT-128..UT-1])
    //    addr tags: 0=hc_fn, 1=hc_scale, 2=hc_base, 3=attn_norm, 4=wqa, 5=wkv, 6=q_norm, 7=kv_norm,
    //               8=wqb, 9=cos, 10=sin, 11=win_kv_base, 12=f8_wqb_sc, 13=f8_wqa_sc, 14=f8_wkv_sc, 15=win_sc_base
    //    srf tags:  0=dec_slot_fold, 1=pf_slot_fold
    // -------------------------------------------------------------------------
    hyb.qkv = std::make_unique<DirectPlan>(rt_);
    {
        SobTracker sob;
        auto& pl = *hyb.qkv;
        if (use_mme_hcmix) {
            sob.add_mme(pl, tm_hcmix, sc_.h, bf16_hc_attn_fn_[0], sc_.hc_mixes, false, -2, 0, {-1, 0, -1, -1});
        } else {
            DirectTpcTensor t_mp[3] = {
                t2(sc_.h, DType::BF16, 4 * kDim, UT),
                t2(shared_w_->addr("l0.hc_attn.fn"), DType::F32, 4 * kDim, 24),
                t2(sc_.hc_mixes, DType::F32, 24, UT),
            };
            const int tt_mp[3] = {-1, 0, -1};
            sob.add_tpc(pl, k_.hc_mix_proj, t_mp, s_eps, 24u * ((UT + 5u) / 6u), false, -2, 0, 24, tt_mp);
        }
        const bool fuse_hyb_qkv_f8 = cfg_.epilogue_f8_fuse && use_s64 && (use_fp8_wqa_ || use_fp8_wkv_) && !pf_wqkv_hilo;
        if (use_s64) {
            DirectTpcTensor t_sk[12] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_a, DType::F32, 4, UT),
                t2(sc_.hc_mixes, DType::F32, 24, UT),
                t1(shared_w_->addr("l0.hc_attn.scale"), DType::F32, 3),
                t1(shared_w_->addr("l0.hc_attn.base"), DType::F32, 24),
                t1(shared_w_->addr("l0.attn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, UT, 16),
                t2(sc_.x_ffn_f8 ? sc_.x_ffn_f8 : sc_.x_norm, DType::U8, kDim, UT),
                t2(sc_.dense_x_scale_b ? sc_.dense_x_scale_b : sc_.pre_mix_b, DType::F32, 64, UT),
            };
            const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps),
                                      (use_mme_hcmix ? 0x100u : 0u) | (fuse_hyb_qkv_f8 ? 0x400u : 0u)};
            const int tt_sk[12] = {-1, -1, -1, 1, 2, 3, -1, -1, -1, -1, -1, -1};
            sob.add_tpc(pl, k_.hc_pre_norm_s64, t_sk, s_sk, UT, false, -2, 0, 24, tt_sk);
        } else {
            DirectTpcTensor t_sk[10] = {
                t3(sc_.h, DType::BF16, kDim, 4, UT),
                t2(sc_.pre_mix_a, DType::F32, 4, UT),
                t2(sc_.hc_mixes, DType::F32, 24, UT),
                t1(shared_w_->addr("l0.hc_attn.scale"), DType::F32, 3),
                t1(shared_w_->addr("l0.hc_attn.base"), DType::F32, 24),
                t1(shared_w_->addr("l0.attn_norm"), DType::BF16, kDim),
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.pre_mix_b, DType::F32, 4, UT),
                t2(sc_.hc_post, DType::F32, 4, UT),
                t2(sc_.hc_comb, DType::F32, 16, UT),
            };
            const uint32_t s_sk[3] = {f32_bits(kNormEps), f32_bits(kHcEps), 20u | (use_mme_hcmix ? 0x100u : 0u)};
            const int tt_sk[10] = {-1, -1, -1, 1, 2, 3, -1, -1, -1, -1};
            sob.add_tpc(pl, k_.hc_sinkhorn_pre_norm, t_sk, s_sk, UT, false, -2, 0, 24, tt_sk);
        }
        if ((use_fp8_wqa_ || use_fp8_wkv_) && !fuse_hyb_qkv_f8) {
            DirectTpcTensor t_xf[3] = {
                t2(sc_.x_norm, DType::BF16, kDim, UT),
                t2(sc_.x_ffn_f8, DType::U8, kDim, hm_wqkv * UT),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
            };
            sob.add_tpc(pl, pf_wqkv_hilo ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_xf, {}, UT);
        }

        const int sob_w1 = sob.next_sob++;
        uint32_t cred_w1 = 0u;
        if (use_fp8_wqa_) {
            const F8TiledPick wqa_pick = pick_f8_tiled(f8_wqa_, hm_wqkv * UT);
            cred_w1 += emit_mme_tiled(sob, pl, *wqa_pick.tmpl, sc_.x_ffn_f8, bf16_wqa_addr_[0], sc_.qr,
                                      wqa_pick.slices, uint64_t(wqa_pick.slice_rows) * kDim,
                                      uint64_t(wqa_pick.slice_rows) * kQLora * 2ull,
                                      sob.last_sob, sob.last_credits, sob_w1, {-1, 4, -1, -1});
        } else {
            cred_w1 += sob.add_mme_into(pl, tm_wqa, sc_.x_norm, bf16_wqa_addr_[0], sc_.qr,
                                        sob.last_sob, sob.last_credits, sob_w1, {-1, 4, -1, -1});
        }
        if (use_fp8_wkv_) {
            const F8TiledPick wkv_pick = pick_f8_tiled(f8_wkv_, hm_wqkv * UT);
            cred_w1 += emit_mme_tiled(sob, pl, *wkv_pick.tmpl, sc_.x_ffn_f8, bf16_wkv_addr_[0], sc_.kv_cur,
                                      wkv_pick.slices, uint64_t(wkv_pick.slice_rows) * kDim,
                                      uint64_t(wkv_pick.slice_rows) * kHeadDim * 2ull,
                                      -1, 0u, sob_w1, {-1, 5, -1, -1});
        } else {
            cred_w1 += sob.add_mme_into(pl, tm_wkv, sc_.x_norm, bf16_wkv_addr_[0], sc_.kv_cur,
                                        -1, 0u, sob_w1, {-1, 5, -1, -1});
        }
        if (use_s64) {
            DirectTpcTensor t_sh[2] = {
                t2(sc_.hc_comb, DType::F32, UT, 16),
                t2(sc_.hc_comb, DType::F32, UT, 16),
            };
            const uint32_t s_sh[2] = {20u, f32_bits(kHcEps)};
            cred_w1 += sob.add_tpc_into(pl, k_.sinkhorn_64lane, t_sh, s_sh, UT / 64u,
                                        sob.last_sob, sob.last_credits, sob_w1, 24);
        }

        const int sob_w2 = sob.next_sob++;
        uint32_t cred_w2 = 0u;
        if (use_fp8_wqa_) {
            DirectTpcTensor t_qn[7] = {
                t2(sc_.qr, DType::BF16, kQLora, hm_wqkv * UT),
                t1(f8_wqa_scale_addr_[0], DType::F32, kQLora),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                t1(shared_w_->addr("l0.attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, UT),
                t2(sc_.act_f8, DType::U8, kQLora, hm_wqb * UT),
                t2(sc_.dense_x_scale, DType::F32, 64, UT),
            };
            const uint32_t s_qnr[2] = {f32_bits(kNormEps), (pf_wqkv_hilo ? 1u : 0u) | 2u | (pf_wqb_hilo ? 4u : 0u)};
            const int tt_qn[7] = {-1, 13, -1, 6, -1, -1, -1};
            cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_qn, s_qnr, UT, sob_w1, cred_w1, sob_w2, 24, tt_qn);
        } else {
            DirectTpcTensor t_qn[3] = {
                t2(sc_.qr, DType::BF16, kQLora, UT),
                t1(shared_w_->addr("l0.attn.q_norm"), DType::BF16, kQLora),
                t2(sc_.qr, DType::BF16, kQLora, UT),
            };
            const int tt_qn[3] = {-1, 6, -1};
            cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_qn, s_eps, UT, sob_w1, cred_w1, sob_w2, 24, tt_qn);
        }
        if (use_fp8_wkv_) {
            DirectTpcTensor t_kvn[7] = {
                t2(sc_.kv_cur, DType::BF16, kHeadDim, hm_wqkv * UT),
                t1(f8_wkv_scale_addr_[0], DType::F32, kHeadDim),
                t2(sc_.dense_x_scale_b, DType::F32, 64, UT),
                t1(shared_w_->addr("l0.attn.kv_norm"), DType::BF16, kHeadDim),
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                t2(sc_.act_f8, DType::U8, kHeadDim, hm_wqb * UT),
                t2(sc_.dense_x_scale, DType::F32, 64, UT),
            };
            const uint32_t s_kvnr[2] = {f32_bits(kNormEps), pf_wqkv_hilo ? 1u : 0u};
            const int tt_kvn[7] = {-1, 14, -1, 7, -1, -1, -1};
            cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm_rescale_f8, t_kvn, s_kvnr, UT, -1, 0u, sob_w2, 24, tt_kvn);
        } else {
            DirectTpcTensor t_kvn[3] = {
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
                t1(shared_w_->addr("l0.attn.kv_norm"), DType::BF16, kHeadDim),
                t2(sc_.kv_cur, DType::BF16, kHeadDim, UT),
            };
            const int tt_kvn[3] = {-1, 7, -1};
            cred_w2 += sob.add_tpc_into(pl, k_.rmsnorm, t_kvn, s_eps, UT, -1, 0u, sob_w2, 24, tt_kvn);
        }

        const bool ran_qrf8_tpc = use_hbm_fp8_dense_ && !use_fp8_wqa_;
        int sob_wqb_wait = sob_w2;
        uint32_t cred_wqb_wait = cred_w2;
        uint64_t qr_w3_addr = use_hbm_fp8_dense_ ? sc_.act_f8 : sc_.qr;
        if (ran_qrf8_tpc) {
            const int sob_qrf8 = sob.next_sob++;
            DirectTpcTensor t_qf8[3] = {
                t3(sc_.qr, DType::BF16, kQLora, UT, 1),
                t3(sc_.act_f8, DType::U8, kQLora, hm_wqb * UT, 1),
                t3(sc_.dense_x_scale, DType::F32, 64, UT, 1),
            };
            const uint32_t cred_qrf8 = sob.add_tpc_into(
                pl, pf_wqb_hilo ? k_.bf16_to_f8_hilo : k_.bf16_to_f8_dyn, t_qf8, {}, UT,
                sob_w2, cred_w2, sob_qrf8, 24);
            sob_wqb_wait = sob_qrf8;
            cred_wqb_wait = cred_qrf8;
        }

        const F8TiledPick wqb_pick = use_hbm_fp8_dense_
            ? pick_f8_tiled(g_wqb, hm_wqb * UT)
            : F8TiledPick{&tm_wqb, 1u, UT};
        const uint64_t wqb_a_slice = uint64_t(wqb_pick.slice_rows) * kQLora * (use_hbm_fp8_dense_ ? 1ull : 2ull);
        const uint64_t wqb_c_slice = uint64_t(wqb_pick.slice_rows) * H_loc * kHeadDim * 2ull;

        const int sob_w3 = sob.next_sob++;
        uint32_t cred_w3 = 0u;
        cred_w3 += emit_mme_tiled(sob, pl, *wqb_pick.tmpl, qr_w3_addr, bf16_wqb_addr_[0], sc_.q,
                                  wqb_pick.slices, wqb_a_slice, wqb_c_slice,
                                  sob_wqb_wait, cred_wqb_wait, sob_w3, {-1, 8, -1, -1});
        // Per-token RoPE on kv_cur[0..UT-1] using pos_all[UT]!
        DirectTpcTensor t_kvrp[4] = {
            t3(sc_.kv_cur, DType::BF16, kHeadDim, 1, UT),
            rope_tensor(cos_win, rope_, 0x3f800000u),
            rope_tensor(sin_win, rope_),
            t1(pos_all, DType::I32, UT),
        };
        const int tt_rp[4] = {-1, 9, 10, -1};
        cred_w3 += sob.add_tpc_into(pl, k_.rope_64, t_kvrp, s_rp1, UT,
                                    ran_qrf8_tpc ? -1 : sob_w2,
                                    ran_qrf8_tpc ? 0u : cred_w2,
                                    sob_w3, 24, tt_rp);
        sob.last_sob = sob_w3;
        sob.last_credits = cred_w3;

        // Per-token RoPE on q[0..UT-1] using pos_all[UT]
        if (use_hbm_fp8_dense_) {
            const uint32_t s_rp1_f8[4] = {s_rp1[0], s_rp1[1], s_rp1[2], pf_wqb_hilo ? 1u : 0u};
            DirectTpcTensor t_qrp[6] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, hm_wqb * UT),
                t2(f8_wqb_scale_addr_[0], DType::F32, kHeadDim, H_loc),
                t2(sc_.dense_x_scale, DType::F32, 64, UT),
                rope_tensor(cos_win, rope_, 0x3f800000u),
                rope_tensor(sin_win, rope_),
                t1(pos_all, DType::I32, UT),
            };
            const int tt_qrp[6] = {-1, 12, -1, 9, 10, -1};
            sob.add_tpc(pl, k_.q_rescale_rope, t_qrp, s_rp1_f8, H_loc * UT, false, -2, 0, 24, tt_qrp);
        } else {
            DirectTpcTensor t_qrp[4] = {
                t3(sc_.q, DType::BF16, kHeadDim, H_loc, UT),
                rope_tensor(cos_win, rope_, 0x3f800000u),
                rope_tensor(sin_win, rope_),
                t1(pos_all, DType::I32, UT),
            };
            sob.add_tpc(pl, k_.rope_64, t_qrp, s_rp1, H_loc * UT, false, -2, 0, 24, tt_rp);
        }

        // Dual win_kv commit: Decode [0..127] (pos_dec, srf 0) + PF [UT-128..UT-1] (pos_pf_win, srf 1)
        const uint64_t kv_cur_pf = sc_.kv_cur + uint64_t(pf_base_tok) * kHeadDim * 2ull;
        if (kv_.compact_win) {
            DirectTpcTensor t_qd_dec[5] = {
                t2(sc_.kv_cur, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                t3(kv_.win_kv_addr[0], DType::U8, kHeadDim, kWinCap, kv_slots),
                t3(kv_.win_kv_sc_addr[0], DType::U8, 16u, kWinCap, kv_slots),
                t1(pos_dec, DType::I32, uint32_t(kWinSize)),
                t_idx_pt_legacy(pos_dec),
            };
            const uint32_t s_qd_dec[4] = {1u, uint32_t(kWinCap), 0u, slot_fold_const(0)};
            const int tt_qd[5] = {-1, 11, 15, -1, -1};
            const int st_dec[4] = {-1, -1, -1, 0};
            sob.add_tpc(pl, k_.kv_commit_f4, t_qd_dec, s_qd_dec, uint32_t(kWinSize), false, -2, 0, 24, tt_qd, st_dec);

            DirectTpcTensor t_qd_pf[5] = {
                t2(kv_cur_pf, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                t3(kv_.win_kv_addr[0], DType::U8, kHeadDim, kWinCap, kv_slots),
                t3(kv_.win_kv_sc_addr[0], DType::U8, 16u, kWinCap, kv_slots),
                t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
                t_idx_pt_legacy(pos_pf_win),
            };
            const uint32_t s_qd_pf[4] = {1u, uint32_t(kWinCap), 0u, slot_fold_const(0)};
            const int st_pf[4] = {-1, -1, -1, 1};
            sob.add_tpc(pl, k_.kv_commit_f4, t_qd_pf, s_qd_pf, uint32_t(kWinSize), true, -2, 0, 24, tt_qd, st_pf);
        } else {
            DirectTpcTensor t_qd_dec[3] = {
                t2(sc_.kv_cur, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                t3(kv_.win_kv_addr[0], DType::BF16, kHeadDim, kWinCap, kv_slots),
                t1(pos_dec, DType::I32, uint32_t(kWinSize)),
            };
            const uint32_t s_qd_dec[4] = {qm_win, uint32_t(kWinCap), 0u, slot_fold_const(0)};
            const int tt_qd[3] = {-1, 11, -1};
            const int st_dec[4] = {-1, -1, -1, 0};
            sob.add_tpc(pl, k_.kv_commit, t_qd_dec, s_qd_dec, uint32_t(kWinSize), false, -2, 0, 24, tt_qd, st_dec);

            DirectTpcTensor t_qd_pf[3] = {
                t2(kv_cur_pf, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                t3(kv_.win_kv_addr[0], DType::BF16, kHeadDim, kWinCap, kv_slots),
                t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
            };
            const uint32_t s_qd_pf[4] = {qm_win, uint32_t(kWinCap), 0u, slot_fold_const(0)};
            const int st_pf[4] = {-1, -1, -1, 1};
            sob.add_tpc(pl, k_.kv_commit, t_qd_pf, s_qd_pf, uint32_t(kWinSize), true, -2, 0, 24, tt_qd, st_pf);
        }
        pl.prepare();
    }

    // -------------------------------------------------------------------------
    // 2. hyb.comp_r2 (L2, L8, L14):
    //    addr tags: 0=comp_wkv, 1=comp_wgate, 2=ckv_st_base, 3=csc_st_base, 4=comp_norm,
    //               5=idx_wk, 6=idx_k_norm, 7=idx_pt_or_k, 8=dec_cmp_kv, 9=dec_cmp_sc,
    //               10=idx_sc(unpaged), 11=comp_ckv_save, 12=comp_csc_save,
    //               13=pf_stage_cmp_kv, 14=pf_stage_cmp_sc
    //    srf tags:  0=dec_slot_fold, 1=pf_comp_sf (K=128, pf_slot), 2=pf_slot_fold_const (K=0, pf_slot)
    //    opt_id:    0 = PF cmp_kv commit to Decode region; 1 = PF cmp_kv commit to PrefillStage (when has_prefill_stage)
    // -------------------------------------------------------------------------
    hyb.comp_r2 = std::make_unique<DirectPlan>(rt_);
    {
        SobTracker sob;
        auto& pl = *hyb.comp_r2;
        const uint32_t s_save = std::min<uint32_t>(UT, uint32_t(cap_verify_tokens(cfg_.max_slots)));
        const uint32_t hbm_cmp_r2 = uint32_t(kv_.cmp_hbm_cap(0));
        const uint32_t mod_dec_r2 = kv_.host_offload ? hbm_cmp_r2 : 0u;

        const int s_cp_mme = sob.next_sob++;
        uint32_t cred_cp = 0u;
        if (use_comp_pair_) {
            const MmeTemplate& tm_cpp = (UT == 256u) ? mme_p_comp_pair_256_
                                      : ((UT == 512u) ? mme_p_comp_pair_512_ : mme_p_comp_pair_128_);
            cred_cp += sob.add_mme_into(pl, tm_cpp, sc_.x_norm, shared_w_->addr("l2.comp.wkv"), sc_.ckv_f32,
                                        -1, 0u, s_cp_mme, {-1, 0, -1, -1});
        } else {
            cred_cp += sob.add_mme_into(pl, tm_comp, sc_.x_norm, shared_w_->addr("l2.comp.wkv"), sc_.ckv_f32,
                                        -1, 0u, s_cp_mme, {-1, 0, -1, -1});
            cred_cp += sob.add_mme_into(pl, tm_comp, sc_.x_norm, shared_w_->addr("l2.comp.wgate"), sc_.csc_f32,
                                        -1, 0u, s_cp_mme, {-1, 1, -1, -1});
        }
        sob.last_sob = s_cp_mme;
        sob.last_credits = cred_cp;

        // On-SCAL zero-sync copy of Decode ckv/csc rows into comp_ckv_save/comp_csc_save for rollback commit!
        const int s_sv = sob.next_sob++;
        uint32_t cred_sv = 0u;
        const uint32_t s_raw_cp[4] = {0u, 0u, 2u, 0u};
        if (use_comp_pair_) {
            DirectTpcTensor t_svk[3] = {
                t2(sc_.ckv_f32, DType::BF16, kHeadDim, 4u * s_save),
                t2(sc_.comp_ckv_save[0], DType::BF16, kHeadDim, 4u * s_save),
                t1(pos_all, DType::I32, 1u),
            };
            const int tt_svk[3] = {-1, 11, -1};
            cred_sv += sob.add_tpc_into(pl, k_.kv_commit, t_svk, s_raw_cp, 4u * s_save, s_cp_mme, cred_cp, s_sv, 24, tt_svk);
        } else {
            DirectTpcTensor t_svk[3] = {
                t2(sc_.ckv_f32, DType::BF16, kHeadDim, 2u * s_save),
                t2(sc_.comp_ckv_save[0], DType::BF16, kHeadDim, 2u * s_save),
                t1(pos_all, DType::I32, 1u),
            };
            const int tt_svk[3] = {-1, 11, -1};
            cred_sv += sob.add_tpc_into(pl, k_.kv_commit, t_svk, s_raw_cp, 2u * s_save, s_cp_mme, cred_cp, s_sv, 24, tt_svk);

            DirectTpcTensor t_svs[3] = {
                t2(sc_.csc_f32, DType::BF16, kHeadDim, 2u * s_save),
                t2(sc_.comp_csc_save[0], DType::BF16, kHeadDim, 2u * s_save),
                t1(pos_all, DType::I32, 1u),
            };
            const int tt_svs[3] = {-1, 12, -1};
            cred_sv += sob.add_tpc_into(pl, k_.kv_commit, t_svs, s_raw_cp, 2u * s_save, -1, 0u, s_sv, 24, tt_svs);
        }

        // Dual compressor (is_prefill=0, grid=24): Decode [0..127] + PF [UT-128..UT-1] (disjoint non-neg pos!)
        const uint64_t ckv_pf = sc_.ckv_f32 + uint64_t(pf_base_tok) * (use_comp_pair_ ? 2ull : 1ull) * kHeadDim * 4ull;
        const uint64_t csc_pf = use_comp_pair_ ? (ckv_pf + uint64_t(kHeadDim) * 4ull)
                                               : (sc_.csc_f32 + uint64_t(pf_base_tok) * kHeadDim * 4ull);
        const uint64_t lat_pf = sc_.latent  + uint64_t(pf_base_tok) * kHeadDim * 2ull;
        const uint64_t ik_pf  = sc_.ik_new  + uint64_t(pf_base_tok) * kIdxDim  * 2ull;

        DirectTpcTensor t_cp_dec[7] = {
            t2(sc_.ckv_f32, DType::F32, kHeadDim, uint32_t(kWinSize)),
            t2(use_comp_pair_ ? (sc_.ckv_f32 + uint64_t(kHeadDim) * 4ull) : sc_.csc_f32, DType::F32, kHeadDim, uint32_t(kWinSize)),
            t3(kv_.comp_kv_state_addr[0], DType::F32, kHeadDim, 2, kv_slots),
            t3(kv_.comp_sc_state_addr[0], DType::F32, kHeadDim, 2, kv_slots),
            t1(shared_w_->addr("l2.comp.norm"), DType::BF16, kHeadDim),
            t1(pos_dec, DType::I32, uint32_t(kWinSize)),
            t2(sc_.latent, DType::BF16, kHeadDim, uint32_t(kWinSize)),
        };
        if (use_comp_pair_) {
            t_cp_dec[0].strides[1] = 2u * uint32_t(kHeadDim);
            t_cp_dec[1].strides[1] = 2u * uint32_t(kHeadDim);
        }
        const uint32_t s_cp_dec[3] = {f32_bits(kNormEps), 0u, pack_slot_fold(6, 0, 0)};
        const int tt_cp[7] = {-1, -1, 2, 3, 4, -1, -1};
        const int st_cp_dec[3] = {-1, -1, 0};
        sob.add_tpc(pl, k_.compressor, t_cp_dec, s_cp_dec, 24u, false, s_sv, cred_sv, 24, tt_cp, st_cp_dec);

        DirectTpcTensor t_cp_pf[7] = {
            t2(ckv_pf, DType::F32, kHeadDim, uint32_t(kWinSize)),
            t2(csc_pf, DType::F32, kHeadDim, uint32_t(kWinSize)),
            t3(kv_.comp_kv_state_addr[0], DType::F32, kHeadDim, 2, kv_slots),
            t3(kv_.comp_sc_state_addr[0], DType::F32, kHeadDim, 2, kv_slots),
            t1(shared_w_->addr("l2.comp.norm"), DType::BF16, kHeadDim),
            t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
            t2(lat_pf, DType::BF16, kHeadDim, uint32_t(kWinSize)),
        };
        if (use_comp_pair_) {
            t_cp_pf[0].strides[1] = 2u * uint32_t(kHeadDim);
            t_cp_pf[1].strides[1] = 2u * uint32_t(kHeadDim);
        }
        const uint32_t s_cp_pf[3] = {f32_bits(kNormEps), 0u, pack_slot_fold(kWinSize, 0, 0)};
        const int st_cp_pf[3] = {-1, -1, 1};
        sob.add_tpc(pl, k_.compressor, t_cp_pf, s_cp_pf, 24u, false, -2, 0, 24, tt_cp, st_cp_pf);

        // idx.wk on all UT rows of sc_.latent -> sc_.ik_new
        sob.add_mme(pl, tm_idxwk, sc_.latent, shared_w_->addr("l2.idx.wk"), sc_.ik_new, false, -2, 0, {-1, 5, -1, -1});

        // Overlap ik_norm + latent_rope(s_rp2)
        const int s_la = sob.next_sob++;
        uint32_t c_la = 0u;
        DirectTpcTensor t_ikn[3] = {
            t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
            t1(shared_w_->addr("l2.idx.k_norm"), DType::BF16, kIdxDim),
            t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
        };
        const int tt_ikn[3] = {-1, 6, -1};
        c_la += sob.add_tpc_into(pl, k_.rmsnorm, t_ikn, s_eps, UT, sob.last_sob, sob.last_credits, s_la, 24, tt_ikn);

        DirectTpcTensor t_lrp[4] = {
            t3(sc_.latent, DType::BF16, kHeadDim, 1, UT),
            rope_tensor(cos_cmp, rope_, 0x3f800000u),
            rope_tensor(sin_cmp, rope_),
            t1(pos_all, DType::I32, UT),
        };
        c_la += sob.add_tpc_into(pl, k_.rope_64, t_lrp, s_rp2, UT, -1, 0u, s_la);

        // ik_rope(s_rp2)
        DirectTpcTensor t_ikrp[4] = {
            t3(sc_.ik_new, DType::BF16, kIdxDim, 1, UT),
            rope_tensor(cos_cmp, rope_, 0x3f800000u),
            rope_tensor(sin_cmp, rope_),
            t1(pos_all, DType::I32, UT),
        };
        sob.add_tpc(pl, k_.rope_64, t_ikrp, s_rp2, UT, false, s_la, c_la);

        // Commit idx_k (Decode [0..127] + PF [UT-128..UT-1]) and cmp_kv (Decode + PF opt 0/1)
        const int st_dec3[4] = {-1, -1, -1, 0};
        const int st_pf3[4]  = {-1, -1, -1, 2};
        {
            DirectTpcTensor t_ik_dec[5] = {
                t2(sc_.ik_new, DType::BF16, kIdxDim, uint32_t(kWinSize)),
                t_idx_data_commit(kv_, 0, 0, kv_slots),
                t_idx_sc_commit(kv_, 0, 0, kv_slots),
                t1(pos_dec, DType::I32, uint32_t(kWinSize)),
                t_idx_pt(kv_, 0, pos_dec),
            };
            const int tt_ik[5] = {-1, kv_.paged_idx ? -1 : 7, kv_.paged_idx ? -1 : 10, -1, kv_.paged_idx ? 7 : -1};
            const uint32_t s_ik_dec[4] = {3u, 0u, 1u, pack_slot_fold(6, 0, 0)};
            sob.add_tpc(pl, k_.kv_commit_f4, t_ik_dec, s_ik_dec, uint32_t(kWinSize), false, -2, 0, 24, tt_ik, st_dec3);

            DirectTpcTensor t_ik_pf[5] = {
                t2(ik_pf, DType::BF16, kIdxDim, uint32_t(kWinSize)),
                t_idx_data_commit(kv_, 0, 0, kv_slots),
                t_idx_sc_commit(kv_, 0, 0, kv_slots),
                t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
                t_idx_pt(kv_, 0, pos_pf_win),
            };
            const uint32_t s_ik_pf[4] = {3u, 0u, 1u, slot_fold_const(0)};
            sob.add_tpc(pl, k_.kv_commit_f4, t_ik_pf, s_ik_pf, uint32_t(kWinSize), false, -2, 0, 24, tt_ik, st_pf3);
        }
        {
            DirectTpcTensor t_lc_dec[5] = {
                t2(sc_.latent, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                t3(kv_.cmp_kv_addr[0], DType::U8, 256u, hbm_cmp_r2, kv_slots),
                t3(kv_.cmp_kv_sc_addr[0], DType::U8, 32u, hbm_cmp_r2, kv_slots),
                t1(pos_dec, DType::I32, uint32_t(kWinSize)),
                t_idx_pt_legacy(pos_dec),
            };
            const int tt_lc_dec[5] = {-1, 8, 9, -1, -1};
            const uint32_t s_lc_dec[4] = {qm_cmp, mod_dec_r2, 1u, pack_slot_fold(6, 0, 0)};
            sob.add_tpc(pl, k_.kv_commit_f4, t_lc_dec, s_lc_dec, uint32_t(kWinSize), false, -2, 0, 24, tt_lc_dec, st_dec3);

            const int w_pf_cmp = sob.last_sob;
            const uint32_t cw_pf_cmp = sob.last_credits;
            if (kv_.has_prefill_stage()) pl.set_opt_id(0);
            DirectTpcTensor t_lc_pf_dec[5] = {
                t2(lat_pf, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                t3(kv_.cmp_kv_addr[0], DType::U8, 256u, hbm_cmp_r2, kv_slots),
                t3(kv_.cmp_kv_sc_addr[0], DType::U8, 32u, hbm_cmp_r2, kv_slots),
                t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
                t_idx_pt_legacy(pos_pf_win),
            };
            const uint32_t s_lc_pf_dec[4] = {qm_cmp, mod_dec_r2, 1u, slot_fold_const(0)};
            sob.add_tpc(pl, k_.kv_commit_f4, t_lc_pf_dec, s_lc_pf_dec, uint32_t(kWinSize), true,
                        w_pf_cmp, cw_pf_cmp, 24, tt_lc_dec, st_pf3);

            if (kv_.has_prefill_stage()) {
                pl.set_opt_id(1);
                const uint32_t stg_cap_r2 = uint32_t(kv_.stage_cmp_r2);
                DirectTpcTensor t_lc_pf_stg[5] = {
                    t2(lat_pf, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                    t3(kv_.stage_cmp_addr(0), DType::U8, 256u, stg_cap_r2, 1u),
                    t3(kv_.stage_cmp_sc_addr(0), DType::U8, 32u, stg_cap_r2, 1u),
                    t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
                    t_idx_pt_legacy(pos_pf_win),
                };
                const int tt_lc_stg[5] = {-1, 13, 14, -1, -1};
                const uint32_t s_lc_pf_stg[4] = {qm_cmp, 0u, 1u, slot_fold_const(0)};
                sob.add_tpc(pl, k_.kv_commit_f4, t_lc_pf_stg, s_lc_pf_stg, uint32_t(kWinSize), true,
                            w_pf_cmp, cw_pf_cmp, 24, tt_lc_stg);
                pl.set_opt_id(-1);
            }
        }
        pl.prepare();
        if (kv_.has_prefill_stage()) {
            if (!pl.audit_sync_manager(1ull).ok || !pl.audit_sync_manager(2ull).ok) {
                throw std::runtime_error("dsv41_hybrid: comp_r2 opt_mask audit failed");
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. hyb.comp_r1 (L20 only):
    //    addr tags: 0=pf_stage_cmp_kv, 1=pf_stage_cmp_sc
    //    srf tags:  0=dec_slot_fold, 1=pf_slot_fold_const
    //    opt_id:    0=PF Decode region, 1=PF PrefillStage (when has_prefill_stage)
    // -------------------------------------------------------------------------
    hyb.comp_r1 = std::make_unique<DirectPlan>(rt_);
    {
        SobTracker sob;
        auto& pl = *hyb.comp_r1;
        const uint32_t hbm_cmp_r1 = uint32_t(kv_.cmp_hbm_cap(3));
        const uint32_t mod_dec_r1 = kv_.host_offload ? hbm_cmp_r1 : 0u;
        const uint64_t lat_pf = sc_.latent + uint64_t(pf_base_tok) * kHeadDim * 2ull;
        const uint64_t ik_pf  = sc_.ik_new + uint64_t(pf_base_tok) * kIdxDim  * 2ull;

        sob.add_mme(pl, tm_comp_bf, sc_.x_norm, shared_w_->addr("l20.comp.wkv"), sc_.latent);
        DirectTpcTensor t_cn[3] = {
            t2(sc_.latent, DType::BF16, kHeadDim, UT),
            t1(shared_w_->addr("l20.comp.norm"), DType::BF16, kHeadDim),
            t2(sc_.latent, DType::BF16, kHeadDim, UT),
        };
        sob.add_tpc(pl, k_.rmsnorm, t_cn, s_eps, UT);
        sob.add_mme(pl, tm_idxwk, sc_.latent, shared_w_->addr("l20.idx.wk"), sc_.ik_new);

        const int s_la = sob.next_sob++;
        uint32_t c_la = 0u;
        DirectTpcTensor t_ikn[3] = {
            t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
            t1(shared_w_->addr("l20.idx.k_norm"), DType::BF16, kIdxDim),
            t2(sc_.ik_new, DType::BF16, kIdxDim, UT),
        };
        c_la += sob.add_tpc_into(pl, k_.rmsnorm, t_ikn, s_eps, UT, sob.last_sob, sob.last_credits, s_la);

        DirectTpcTensor t_lrp[4] = {
            t3(sc_.latent, DType::BF16, kHeadDim, 1, UT),
            rope_tensor(cos_cmp, rope_, 0x3f800000u),
            rope_tensor(sin_cmp, rope_),
            t1(pos_all, DType::I32, UT),
        };
        c_la += sob.add_tpc_into(pl, k_.rope_64, t_lrp, s_rp1, UT, -1, 0u, s_la);

        DirectTpcTensor t_ikrp[4] = {
            t3(sc_.ik_new, DType::BF16, kIdxDim, 1, UT),
            rope_tensor(cos_cmp, rope_, 0x3f800000u),
            rope_tensor(sin_cmp, rope_),
            t1(pos_all, DType::I32, UT),
        };
        sob.add_tpc(pl, k_.rope_64, t_ikrp, s_rp1, UT, false, s_la, c_la);

        const int st_dec3[4] = {-1, -1, -1, 0};
        const int st_pf3[4]  = {-1, -1, -1, 1};
        {
            DirectTpcTensor t_ik_dec[5] = {
                t2(sc_.ik_new, DType::BF16, kIdxDim, uint32_t(kWinSize)),
                t_idx_data_commit(kv_, 3, 0, kv_slots),
                t_idx_sc_commit(kv_, 3, 0, kv_slots),
                t1(pos_dec, DType::I32, uint32_t(kWinSize)),
                t_idx_pt(kv_, 3, pos_dec),
            };
            const uint32_t s_ik_dec[4] = {3u, 0u, 0u, pack_slot_fold(6, 0, 0)};
            sob.add_tpc(pl, k_.kv_commit_f4, t_ik_dec, s_ik_dec, uint32_t(kWinSize), false, -2, 0, 24, {}, st_dec3);

            DirectTpcTensor t_ik_pf[5] = {
                t2(ik_pf, DType::BF16, kIdxDim, uint32_t(kWinSize)),
                t_idx_data_commit(kv_, 3, 0, kv_slots),
                t_idx_sc_commit(kv_, 3, 0, kv_slots),
                t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
                t_idx_pt(kv_, 3, pos_pf_win),
            };
            const uint32_t s_ik_pf[4] = {3u, 0u, 0u, slot_fold_const(0)};
            sob.add_tpc(pl, k_.kv_commit_f4, t_ik_pf, s_ik_pf, uint32_t(kWinSize), false, -2, 0, 24, {}, st_pf3);
        }
        {
            DirectTpcTensor t_lc_dec[5] = {
                t2(sc_.latent, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                t3(kv_.cmp_kv_addr[3], DType::U8, 256u, hbm_cmp_r1, kv_slots),
                t3(kv_.cmp_kv_sc_addr[3], DType::U8, 32u, hbm_cmp_r1, kv_slots),
                t1(pos_dec, DType::I32, uint32_t(kWinSize)),
                t_idx_pt_legacy(pos_dec),
            };
            const uint32_t s_lc_dec[4] = {qm_cmp, mod_dec_r1, 0u, pack_slot_fold(6, 0, 0)};
            sob.add_tpc(pl, k_.kv_commit_f4, t_lc_dec, s_lc_dec, uint32_t(kWinSize), false, -2, 0, 24, {}, st_dec3);

            const int w_pf_cmp = sob.last_sob;
            const uint32_t cw_pf_cmp = sob.last_credits;
            if (kv_.has_prefill_stage()) pl.set_opt_id(0);
            DirectTpcTensor t_lc_pf_dec[5] = {
                t2(lat_pf, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                t3(kv_.cmp_kv_addr[3], DType::U8, 256u, hbm_cmp_r1, kv_slots),
                t3(kv_.cmp_kv_sc_addr[3], DType::U8, 32u, hbm_cmp_r1, kv_slots),
                t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
                t_idx_pt_legacy(pos_pf_win),
            };
            const uint32_t s_lc_pf_dec[4] = {qm_cmp, mod_dec_r1, 0u, slot_fold_const(0)};
            sob.add_tpc(pl, k_.kv_commit_f4, t_lc_pf_dec, s_lc_pf_dec, uint32_t(kWinSize), true,
                        w_pf_cmp, cw_pf_cmp, 24, {}, st_pf3);

            if (kv_.has_prefill_stage()) {
                pl.set_opt_id(1);
                const uint32_t stg_cap_r1 = uint32_t(kv_.stage_cmp_r1);
                DirectTpcTensor t_lc_pf_stg[5] = {
                    t2(lat_pf, DType::BF16, kHeadDim, uint32_t(kWinSize)),
                    t3(kv_.stage_cmp_addr(3), DType::U8, 256u, stg_cap_r1, 1u),
                    t3(kv_.stage_cmp_sc_addr(3), DType::U8, 32u, stg_cap_r1, 1u),
                    t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
                    t_idx_pt_legacy(pos_pf_win),
                };
                const int tt_lc_stg[5] = {-1, 0, 1, -1, -1};
                const uint32_t s_lc_pf_stg[4] = {qm_cmp, 0u, 0u, slot_fold_const(0)};
                sob.add_tpc(pl, k_.kv_commit_f4, t_lc_pf_stg, s_lc_pf_stg, uint32_t(kWinSize), true,
                            w_pf_cmp, cw_pf_cmp, 24, tt_lc_stg);
                pl.set_opt_id(-1);
            }
        }
        pl.prepare();
        if (kv_.has_prefill_stage()) {
            if (!pl.audit_sync_manager(1ull).ok || !pl.audit_sync_manager(2ull).ok) {
                throw std::runtime_error("dsv41_hybrid: comp_r1 opt_mask audit failed");
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4. hyb.idx_prep (tags: 0=idx_wqb, 1=idx_wproj, [2=f8_idxqb_scale])
    // -------------------------------------------------------------------------
    hyb.idx_prep = std::make_unique<DirectPlan>(rt_);
    {
        SobTracker sob;
        auto& pl = *hyb.idx_prep;
        const int sob_iq = sob.next_sob++;
        uint32_t cred_iq = 0u;
        const bool fp8_iqb = use_fp8_idxqb_ && bf16_idxqb_addr_[2] != 0;
        if (fp8_iqb) {
            const F8TiledPick iqb_pick = pick_f8_tiled(f8_idxqb_, hm_wqb * UT);
            cred_iq += emit_mme_tiled(sob, pl, *iqb_pick.tmpl, sc_.act_f8, bf16_idxqb_addr_[2], sc_.iq,
                                      iqb_pick.slices, uint64_t(iqb_pick.slice_rows) * kQLora,
                                      uint64_t(iqb_pick.slice_rows) * kIdxHeads * kIdxDim * 2ull,
                                      -1, 0u, sob_iq, {-1, 0, -1, -1});
        } else {
            cred_iq += sob.add_mme_into(pl, tm_idxqb, sc_.qr, bf16_idxqb_addr_[2], sc_.iq,
                                        -1, 0u, sob_iq, {-1, 0, -1, -1});
        }
        DirectTpcTensor t_iwp[3] = {
            t2(sc_.x_norm, DType::BF16, kDim, UT),
            t2(shared_w_->addr("l2.idx.wproj"), DType::BF16, kDim, kIdxHeads),
            t2(sc_.iw, DType::F32, kIdxHeads, UT),
        };
        const uint32_t s_iwp[1] = {f32_bits(kIdxWeightScale)};
        const int tt_iwp[3] = {-1, 1, -1};
        cred_iq += sob.add_tpc_into(pl, k_.bf16_gemm4, t_iwp, s_iwp, uint32_t(kIdxHeads) * tb4,
                                    -1, 0u, sob_iq, 24, tt_iwp);
        sob.last_sob = sob_iq;
        sob.last_credits = cred_iq;

        if (fp8_iqb) {
            DirectTpcTensor t_iqrp[6] = {
                t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, hm_wqb * UT),
                t2(f8_idxqb_scale_addr_[2], DType::F32, kIdxDim, kIdxHeads),
                t2(sc_.dense_x_scale, DType::F32, 64, UT),
                rope_tensor(cos_cmp, rope_, 0x3f800000u),
                rope_tensor(sin_cmp, rope_),
                t1(pos_all, DType::I32, UT),
            };
            const uint32_t s_iqrp[4] = {0u, 1u, 0u, pf_wqb_hilo ? 1u : 0u};
            const int tt_iqrp[6] = {-1, 2, -1, -1, -1, -1};
            sob.add_tpc(pl, k_.iq_rescale_rope, t_iqrp, s_iqrp, uint32_t(kIdxHeads) * UT,
                        /*is_final=*/(qm_idx == 0), -2, 0, 24, tt_iqrp);
        } else {
            DirectTpcTensor t_iqrp[4] = {
                t3(sc_.iq, DType::BF16, kIdxDim, kIdxHeads, UT),
                rope_tensor(cos_cmp, rope_, 0x3f800000u),
                rope_tensor(sin_cmp, rope_),
                t1(pos_all, DType::I32, UT),
            };
            sob.add_tpc(pl, k_.rope_64, t_iqrp, s_rp1, uint32_t(kIdxHeads) * UT, /*is_final=*/(qm_idx == 0));
        }
        if (qm_idx != 0) {
            DirectTpcTensor t_iqq[3] = {
                t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UT),
                t2(sc_.iq, DType::BF16, kIdxDim, kIdxHeads * UT),
                t1(pos_all, DType::I32, 1),
            };
            const uint32_t s_iqq[4] = {qm_idx, 0u, 2u, kSlotFoldLegacy};
            sob.add_tpc(pl, k_.kv_commit, t_iqq, s_iqq, uint32_t(kIdxHeads) * UT, true);
        }
        pl.prepare();
    }

    // -------------------------------------------------------------------------
    // 5. hyb.idx_mme_pf (TW=16, 8-tile ping-pong MME Indexer over 128-row local window;
    //    addr tags: 0..7=iq[ti], 8=idx_pt, 9=pos_buf, 19=iw, 10..17=ik_f4, 20..27=ik_sc;
    //    srf tags:  0..7=k_base[ti], 8..15=slot_tok[ti], 16=(16<<8)|ratio, 17=ratio, 18=flags)
    //    Shared across BOTH PF [UT-128..UT-1] and B_local==1 Decode [0..15]!
    // -------------------------------------------------------------------------
    {
        constexpr int kSegTiles = 8;
        constexpr uint32_t kTW = 16u;
        const uint64_t k_sz = align_up(8192ull * kIdxDim * 2ull);
        const uint64_t d_sz = align_up(uint64_t(kTW) * kIdxHeads * 8192ull * 4ull);
        const uint64_t s_k[2] = {align_up(rt_.sram_base()), align_up(align_up(rt_.sram_base()) + k_sz)};
        const uint64_t s_d[2] = {align_up(s_k[1] + k_sz), align_up(align_up(s_k[1] + k_sz) + d_sz)};
        const uint32_t cm = mme_p_idx_dot_t16_8192_.signal_count;
        const uint32_t red_grid = 128u * kTW;

        hyb.idx_mme_pf = std::make_unique<DirectPlan>(rt_);
        auto& pl = *hyb.idx_mme_pf;
        SobTracker sob;
        int s_m_in[kSegTiles], s_m_out[kSegTiles];
        for (int ti = 0; ti < kSegTiles; ++ti) {
            s_m_in[ti] = sob.next_sob++;
            s_m_out[ti] = sob.next_sob++;
        }
        auto emit_unpack = [&](int ti) {
            const int buf = ti & 1;
            pl.set_opt_id(ti);
            DirectTpcTensor tu[5] = {
                t_idx_data_quad(kv_, 3, 0, 1u),
                t_idx_sc_quad(kv_, 3, 0, 1u),
                t2(s_k[buf], DType::BF16, kIdxDim, uint32_t(8192)),
                t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
                t_idx_pt(kv_, 3, pos_pf_win),
            };
            const int ttu[5] = {
                kv_.paged_idx ? -1 : (10 + ti),
                kv_.paged_idx ? -1 : (20 + ti),
                -1,
                9,
                kv_.paged_idx ? 8 : -1,
            };
            const uint32_t su[4] = {uint32_t(ti * 8192), 0u, (kTW << 8) | 1u, 0u};
            const int stu[4] = {ti, 8 + ti, 16, -1};
            sob.add_tpc_into(pl, k_.idx_unpack_page_sram, tu, su, 24u, -1, 0u, s_m_in[ti], 24, ttu, stu);
        };
        auto emit_mme = [&](int ti) {
            const int buf = ti & 1;
            const int b_fence = (buf == 0) ? 3 : 2;
            pl.set_opt_id(ti);
            const uint32_t wt = (ti < 2) ? 24u : 48u;
            pl.add_mme(mme_p_idx_dot_t16_8192_, sc_.iq, s_k[buf], s_d[buf], 0,
                       s_m_in[ti], wt, s_m_out[ti], {ti, -1, -1, -1}, b_fence);
        };
        auto emit_reduce = [&](int ti) {
            const int buf = ti & 1;
            const int b_fence = (buf == 0) ? 3 : 2;
            DirectTpcTensor tr[5] = {
                t3(s_d[buf], DType::F32, 8192u, kIdxHeads, kTW),
                t2(sc_.iw + uint64_t(pf_base_tok) * kIdxHeads * 4ull, DType::F32, kIdxHeads, uint32_t(kWinSize)),
                t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
                t2(sc_.idx_scores, DType::F32, isc_stride, uint32_t(kWinSize)),
                t_idx_pt(kv_, 3, pos_pf_win),
            };
            const int ttr[5] = {-1, 19, 9, -1, kv_.paged_idx ? 8 : -1};
            const uint32_t sr[4] = {0u, uint32_t(ti * 8192), 1u, 0u};
            const int str[4] = {8 + ti, ti, 17, 18};
            if (ti < kSegTiles - 2) {
                pl.set_opt_id(kSegTiles + ti);
                sob.add_tpc_into(pl, k_.indexer_mme_reduce_paged, tr, sr, red_grid,
                                 s_m_out[ti], cm, s_m_in[ti + 2], 24, ttr, str, b_fence);
                pl.set_opt_id(2 * kSegTiles + ti);
                sob.add_tpc_into(pl, k_.indexer_mme_reduce_paged, tr, sr, red_grid,
                                 s_m_out[ti], cm, -1, 24, ttr, str, b_fence);
            } else {
                pl.set_opt_id(ti);
                sob.add_tpc_into(pl, k_.indexer_mme_reduce_paged, tr, sr, red_grid,
                                 s_m_out[ti], cm, -1, 24, ttr, str, b_fence);
            }
        };
        emit_unpack(0); emit_mme(0);
        emit_unpack(1); emit_mme(1);
        for (int ti = 2; ti < kSegTiles; ++ti) {
            emit_reduce(ti - 2);
            emit_unpack(ti);
            emit_mme(ti);
        }
        emit_reduce(kSegTiles - 2);
        emit_reduce(kSegTiles - 1);
        pl.set_opt_id(-1);
        pl.prepare();
    }

    // -------------------------------------------------------------------------
    // 6. hyb.idx_cand_pf (Pruned 8-token MME Indexer for L24..36 >16384;
    //    addr tags: 0..7=iq[t_off+k], 8=cand_blocks, 9=cand_cnt, 10=pos_buf, 11=iw;
    //    srf tags:  0=(t_off<<8), 1=slot_fold_const(slot))
    // -------------------------------------------------------------------------
    {
        constexpr int n_tok = 8;
        const uint64_t k_sz = align_up(16384ull * kIdxDim * 2ull);
        const uint64_t d_sz = align_up(32ull * 8192ull * 4ull);
        const uint64_t s_k[2] = {align_up(rt_.sram_base()), align_up(align_up(rt_.sram_base()) + k_sz)};
        const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
        const uint32_t cm = mme_d_idx_dot_t1_8192_.signal_count;

        hyb.idx_cand_pf = std::make_unique<DirectPlan>(rt_);
        auto& pl = *hyb.idx_cand_pf;
        SobTracker sob;
        const int s_pk[2] = {sob.next_sob++, sob.next_sob++};
        const int s_md[2] = {sob.next_sob++, sob.next_sob++};
        uint32_t acc_pk[2] = {0u, 0u};
        uint32_t acc_md[2] = {0u, 0u};
        uint64_t sp = align_up(s_k[1] + k_sz);
        uint64_t s_d[n_tok][2]{};
        for (int t = 0; t < n_tok; ++t) {
            s_d[t][0] = sp; sp += d_sz;
            s_d[t][1] = sp; sp += d_sz;
        }
        const uint64_t cb_pf = sc_.cand_blocks + uint64_t(pf_base_tok) * 2048ull * 4ull;
        const uint64_t cc_pf = sc_.cand_cnt    + uint64_t(pf_base_tok) * 64ull   * 4ull;
        const uint64_t iw_pf = sc_.iw          + uint64_t(pf_base_tok) * kIdxHeads * 4ull;
        for (int t = 0; t < n_tok; ++t) {
            const int b = t & 1;
            const int b_fence = (b == 0) ? 3 : 2;
            const int w_pk = (t < 2) ? -1 : s_md[b];
            const uint32_t wt_pk = (t < 2) ? 0u : acc_md[b];
            const uint32_t spk_v2[4] = {uint32_t(t), 1u, 0u, slot_fold_const(0)};
            const int st_pk_v2[4] = {-1, -1, 0, 1};
            DirectTpcTensor tpk[7] = {
                t_idx_data_quad(kv_, 3, 0, kv_slots),
                t_idx_sc_quad(kv_, 3, 0, kv_slots),
                t2(cb_pf, DType::I32, 2048u, uint32_t(kWinSize)),
                t2(cc_pf, DType::I32, 64u, uint32_t(kWinSize)),
                t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
                t2(s_k[b], DType::BF16, kIdxDim, 16384u),
                t_idx_pt(kv_, 3, pos_pf_win),
            };
            const int tt_pk[7] = {-1, -1, 8, 9, 10, -1, -1};
            acc_pk[b] += sob.add_tpc_into(pl, k_.indexer_pack_cand_k_f4, tpk, spk_v2, 24u, w_pk, wt_pk,
                                          s_pk[b], 24, tt_pk, st_pk_v2, (w_pk >= 0) ? b_fence : -1);

            const uint64_t iq_t = sc_.iq + uint64_t(t) * iq_tok_bytes;
            const std::array<int, 4> pt_m = {t, -1, -1, -1};
            pl.add_mme(mme_d_idx_dot_t1_8192_, iq_t, s_k[b], s_d[t][0], 0,
                       s_pk[b], acc_pk[b], s_md[b], pt_m, b_fence);
            const bool is_last = (t == n_tok - 1);
            const int w_h1 = is_last ? s_md[0] : -1;
            const uint32_t wt_h1 = is_last ? acc_md[0] : 0u;
            pl.add_mme(mme_d_idx_dot_t1_8192_, iq_t, s_k[b] + 8192ull * kIdxDim * 2ull, s_d[t][1], 0,
                       w_h1, wt_h1, s_md[b], pt_m, is_last ? 3 : -1);
            acc_md[b] += 2u * cm;
        }
        DirectTpcTensor tr[5] = {
            t3(s_d[0][0], DType::F32, 8192u, kIdxHeads, uint32_t(2 * n_tok)),
            t2(iw_pf, DType::F32, kIdxHeads, uint32_t(kWinSize)),
            t1(pos_pf_win, DType::I32, uint32_t(kWinSize)),
            t2(cc_pf, DType::I32, 64u, uint32_t(kWinSize)),
            t2(sc_.idx_scores, DType::F32, isc_stride, uint32_t(kWinSize)),
        };
        const int tt_r[5] = {-1, 11, 10, 9, -1};
        const uint32_t sr[5] = {0u, 0u, 1u, 0u, 2u};
        const int st_r[5] = {-1, -1, -1, 0, -1};
        sob.add_tpc_into(pl, k_.indexer_mme_reduce, tr, sr, 128u * uint32_t(2 * n_tok),
                         s_md[1], acc_md[1], -1, 24, tt_r, st_r, 2);
        pl.prepare();
    }

    // -------------------------------------------------------------------------
    // 7. Top-K plans (is_prefill=0, per-token pos_buf -> pos<0 emits all -1 into c_idxs!):
    //    - idx_topk_pf[0..1]:   128 rows [UT-128..UT-1], stride = isc_stride (streaming-safe!)
    //                           On T=128 (pf_base_tok == 0), split into 8 independent 16-row waves (opt_id 0..7)
    //                           so skipped Decode/pad waves NEVER overwrite Decode sc_.c_idxs[0..T_act-1]!
    //    - idx_topk_dec[0..1]:  128 rows [0..127], stride = isc_stride_dp (multi-slot Decode!)
    //    - idx_topk_dec1[0..1]: 16 rows  [0..15],  stride = isc_stride (B_local==1 Decode streaming!)
    // -------------------------------------------------------------------------
    auto build_hyb_topk = [&](int ratio, uint32_t W, uint64_t pos_addr, uint64_t tok_off,
                              uint32_t sc_st, uint32_t bm_st, bool per_wave_opt = false) -> std::unique_ptr<DirectPlan> {
        auto plp = std::make_unique<DirectPlan>(rt_);
        auto& pl = *plp;
        SobTracker sob;
        const uint32_t s_p1_0[6] = {uint32_t(ratio), 0u, 0u, uint32_t(kIdxTopK), 2048u, 0u};
        const uint32_t s_p1_1[6] = {uint32_t(ratio), 0u, 0u, uint32_t(kIdxTopK), 2048u, 1u};
        const int st_p1[6] = {-1, -1, 0, -1, -1, -1};
        if (per_wave_opt) {
            constexpr uint32_t kWaveW = 16u;
            const uint32_t n_waves = W / kWaveW;
            if ((W % kWaveW) != 0u || n_waves > 8u) {
                throw std::invalid_argument("dsv41_hybrid: per_wave_opt requires W multiple of 16 and <= 128");
            }
            for (uint32_t w = 0u; w < n_waves; ++w) {
                const uint64_t w_tok = uint64_t(w) * kWaveW;
                const uint64_t w_off = tok_off + w_tok;
                pl.set_opt_id(int(w));
                const int s0 = sob.next_sob++;
                const int s1 = sob.next_sob++;
                const int s2 = sob.next_sob++;
                DirectTpcTensor t_p1[8] = {
                    t2(sc_.idx_scores + w_tok * sc_st * 4ull, DType::F32, sc_st, kWaveW),
                    t1(pos_addr + w_tok * 4ull, DType::I32, kWaveW),
                    t2(sc_.cand_blocks + w_off * 2048ull * 4ull, DType::I32, 2048u, kWaveW),
                    t2(sc_.cand_cnt    + w_off * 64ull   * 4ull, DType::I32, 64u, kWaveW),
                    t2(sc_.cand_bmax + w_tok * bm_st * 4ull, DType::F32, bm_st, kWaveW),
                    t3(sc_.topk_tmp_val + w_tok * kIdxTopK * 24ull * 4ull, DType::F32, kIdxTopK, 24u, kWaveW),
                    t3(sc_.topk_tmp_idx + w_tok * kIdxTopK * 24ull * 4ull, DType::I32, kIdxTopK, 24u, kWaveW),
                    t3(sc_.topk_tmp_cnt + w_tok * 64ull * 24ull * 4ull, DType::I32, 64u, 24u, kWaveW),
                };
                const uint32_t c0 = sob.add_tpc_into(pl, k_.indexer_topk_p1, t_p1, s_p1_0, 24u * kWaveW,
                                                     -1, 0u, s0, 24, {}, st_p1);
                const uint32_t c1 = sob.add_tpc_into(pl, k_.indexer_topk_p1, t_p1, s_p1_1, 24u * kWaveW,
                                                     s0, c0, s1, 24, {}, st_p1);
                DirectTpcTensor t_p2[10] = {
                    t1(pos_addr + w_tok * 4ull, DType::I32, kWaveW),
                    t2(sc_.cand_blocks + w_off * 2048ull * 4ull, DType::I32, 2048u, kWaveW),
                    t2(sc_.cand_cnt    + w_off * 64ull   * 4ull, DType::I32, 64u, kWaveW),
                    t2(sc_.cand_bmax + w_tok * bm_st * 4ull, DType::F32, bm_st, kWaveW),
                    t3(sc_.topk_tmp_val + w_tok * kIdxTopK * 24ull * 4ull, DType::F32, kIdxTopK, 24u, kWaveW),
                    t3(sc_.topk_tmp_idx + w_tok * kIdxTopK * 24ull * 4ull, DType::I32, kIdxTopK, 24u, kWaveW),
                    t3(sc_.topk_tmp_cnt + w_tok * 64ull * 24ull * 4ull, DType::I32, 64u, 24u, kWaveW),
                    t2(sc_.c_idxs + w_off * kIdxTopK * 4ull, DType::I32, kIdxTopK, kWaveW),
                    t2(sc_.stream_topk_val + w_off * kIdxTopK * 4ull, DType::F32, kIdxTopK, kWaveW),
                    t2(sc_.stream_cand_val + w_off * 2048ull * 4ull, DType::F32, 2048u, kWaveW),
                };
                const uint32_t c2 = sob.add_tpc_into(pl, k_.indexer_topk, t_p2, s_p1_0, kWaveW,
                                                     s1, c1, s2, 24, {}, st_p1);
                (void)sob.add_tpc_into(pl, k_.indexer_topk, t_p2, s_p1_1, kWaveW,
                                       s2, c2, -1, 24, {}, st_p1);
            }
            pl.set_opt_id(-1);
            pl.prepare();
            return plp;
        }
        DirectTpcTensor t_p1[8] = {
            t2(sc_.idx_scores, DType::F32, sc_st, W),
            t1(pos_addr, DType::I32, W),
            t2(sc_.cand_blocks + tok_off * 2048ull * 4ull, DType::I32, 2048u, W),
            t2(sc_.cand_cnt    + tok_off * 64ull   * 4ull, DType::I32, 64u, W),
            t2(sc_.cand_bmax, DType::F32, bm_st, W),
            t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, W),
            t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, W),
            t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, W),
        };
        sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_0, 24u * W, false, -2, 0, 24, {}, st_p1);
        sob.add_tpc(pl, k_.indexer_topk_p1, t_p1, s_p1_1, 24u * W, false, -2, 0, 24, {}, st_p1);

        DirectTpcTensor t_p2[10] = {
            t1(pos_addr, DType::I32, W),
            t2(sc_.cand_blocks + tok_off * 2048ull * 4ull, DType::I32, 2048u, W),
            t2(sc_.cand_cnt    + tok_off * 64ull   * 4ull, DType::I32, 64u, W),
            t2(sc_.cand_bmax, DType::F32, bm_st, W),
            t3(sc_.topk_tmp_val, DType::F32, kIdxTopK, 24u, W),
            t3(sc_.topk_tmp_idx, DType::I32, kIdxTopK, 24u, W),
            t3(sc_.topk_tmp_cnt, DType::I32, 64u, 24u, W),
            t2(sc_.c_idxs + tok_off * kIdxTopK * 4ull, DType::I32, kIdxTopK, W),
            t2(sc_.stream_topk_val + tok_off * kIdxTopK * 4ull, DType::F32, kIdxTopK, W),
            t2(sc_.stream_cand_val + tok_off * 2048ull * 4ull, DType::F32, 2048u, W),
        };
        sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_0, W, false, -2, 0, 24, {}, st_p1);
        sob.add_tpc(pl, k_.indexer_topk, t_p2, s_p1_1, W, true, -2, 0, 24, {}, st_p1);
        pl.prepare();
        return plp;
    };
    const bool ptk_per_wave = (pf_base_tok == 0u);
    hyb.idx_topk_pf[0]   = build_hyb_topk(2, uint32_t(kWinSize), pos_pf_win, pf_base_tok, isc_stride, bmax_stride, ptk_per_wave);
    hyb.idx_topk_pf[1]   = build_hyb_topk(1, uint32_t(kWinSize), pos_pf_win, pf_base_tok, isc_stride, bmax_stride, ptk_per_wave);
    hyb.idx_topk_dec[0]  = build_hyb_topk(2, uint32_t(kWinSize), pos_dec, 0u, isc_stride_dp, bmax_stride_dp);
    hyb.idx_topk_dec[1]  = build_hyb_topk(1, uint32_t(kWinSize), pos_dec, 0u, isc_stride_dp, bmax_stride_dp);
    hyb.idx_topk_dec1[0] = build_hyb_topk(2, 16u, pos_dec, 0u, isc_stride, bmax_stride);
    hyb.idx_topk_dec1[1] = build_hyb_topk(1, 16u, pos_dec, 0u, isc_stride, bmax_stride);

    // -------------------------------------------------------------------------
    // 8. 5-SOB Parity Ping-Pong Attention (W=16, NW=8 -> 128 rows per half plan):
    //    - attn_swa[h]: L0..L1 (N_kv=256, has_cmp=0)
    //    - attn_r2[h]:  L2..L19 (N_kv=640, has_cmp=1, ratio=2, opt 0..7=Decode / 8..15=PrefillStage)
    //    - attn_r1[h]:  L20..L39 (N_kv=640, has_cmp=1, ratio=1, opt 0..7=Decode / 8..15=PrefillStage)
    //    addr tags: 0=win_kv_base, 1=dec_cmp_kv, 2=sink, 3=dec_cmp_sc, 4=win_sc_base,
    //               5=pf_win_kv(for Stage), 6=pf_win_sc(for Stage), 7=pf_stage_cmp_kv, 8=pf_stage_cmp_sc
    //    srf tags:  0..7 = slot_fold per wave w in [0..7];
    //               for ratio==1 (L20..L39): 8c T=256 h=1 uses tag 8 (shared w_min); 4c/T=128 h=0 uses tags 8..15 (per-wave w_min)
    // -------------------------------------------------------------------------
    auto build_hyb_attn = [&](int ratio, bool has_cmp, uint32_t h_off) -> std::unique_ptr<DirectPlan> {
        auto plp = std::make_unique<DirectPlan>(rt_);
        auto& pl = *plp;
        SobTracker sob;
        constexpr uint32_t W = 16u;
        constexpr uint32_t UH = 128u;
        constexpr uint32_t NW = UH / W;  // 8 waves
        const uint32_t N_kv = has_cmp ? 640u : 256u;
        const MmeTemplate& tm_qk = has_cmp ? tm_sp_qk : tm_swa_qk;
        const MmeTemplate& tm_pv = has_cmp ? tm_sp_pv : tm_swa_pv;
        const int kv_owner_tmpl = (ratio == 2) ? 0 : 3;
        const uint32_t cmp_cap_dec = uint32_t(kv_.cmp_hbm_cap(kv_owner_tmpl));
        const bool want_stage_opt = has_cmp && kv_.has_prefill_stage();
        const uint32_t cmp_cap_stg = want_stage_opt ? uint32_t((ratio == 2) ? kv_.stage_cmp_r2 : kv_.stage_cmp_r1) : 1u;

        uint64_t sp = align256(rt_.sram_base());
        uint64_t s_kv[2], s_S[2], s_P[2], s_O[2];
        for (int b = 0; b < 2; ++b) {
            s_kv[b] = sp; sp = align256(sp + uint64_t(W) * N_kv * kHeadDim * 2ull);
            s_S[b]  = sp; sp = align256(sp + uint64_t(W) * H_loc * N_kv * 4ull);
            s_P[b]  = sp; sp = align256(sp + uint64_t(W) * H_loc * N_kv * 2ull);
            s_O[b]  = sp; sp = align256(sp + uint64_t(W) * H_loc * kHeadDim * 2ull);
        }
        const uint64_t q_h = sc_.q + uint64_t(h_off) * H_loc * kHeadDim * 2ull;
        const uint64_t ci_h = sc_.c_idxs + uint64_t(h_off) * kIdxTopK * 4ull;
        const uint64_t pos_h = pos_all + uint64_t(h_off) * 4ull;

        // 13-SOB causal schedule (<< 64): dedicated s_pk[0..7] per wave so mutually-exclusive
        // opt_id=w (Decode) vs opt_id=8+w (PrefillStage) satisfy both prepare(~0ull) (48 credits)
        // and runtime compute_skip_sig (48 - 24 = 24 credits) with zero uint32 underflow!
        const int s_pk[8]    = {0, 1, 2, 3, 4, 5, 6, 7};
        const int sob_tpc[2] = {8, 9};
        const int sob_mme[2] = {10, 11};
        const int sob_ir     = 12;
        const uint32_t pk_wait_cred = want_stage_opt ? 48u : 24u;
        uint32_t acc_tpc[2] = {0u, 0u};
        uint32_t acc_mme[2] = {0u, 0u};
        uint32_t acc_ir     = 0u;

        auto emit_pk = [&](uint32_t w, int wsob, uint32_t wcred) {
            const uint32_t b = w & 1u;
            const uint32_t t_base = w * W;
            const uint64_t ci_w  = ci_h  + uint64_t(t_base) * kIdxTopK * 4ull;
            const uint64_t pos_w = pos_h + uint64_t(t_base) * 4ull;
            const uint32_t spk[5] = {2u /*mode=2 per-token*/, has_cmp ? 1u : 0u, uint32_t(ratio),
                                     uint32_t(kWinSize), slot_fold_const(0)};
            const int st_pk[5] = {-1, -1, -1, -1, int(w)};

            if (want_stage_opt) pl.set_opt_id(int(w));
            if (kv_.compact_win) {
                DirectTpcTensor t_pk[7] = {
                    t3(kv_.win_kv_addr[0], DType::U8, kHeadDim, kWinCap, kv_slots),
                    t3(kv_.win_kv_sc_addr[0], DType::U8, 16u, kWinCap, kv_slots),
                    t3(kv_.cmp_kv_addr[kv_owner_tmpl], DType::U8, 256u, cmp_cap_dec, kv_slots),
                    t3(kv_.cmp_kv_sc_addr[kv_owner_tmpl], DType::U8, 32u, cmp_cap_dec, kv_slots),
                    t2(ci_w, DType::I32, kIdxTopK, W),
                    t1(pos_w, DType::I32, W),
                    t3(s_kv[b], DType::BF16, kHeadDim, N_kv, W),
                };
                const int tt_pk[7] = {0, 4, has_cmp ? 1 : -1, has_cmp ? 3 : -1, -1, -1, -1};
                (void)sob.add_tpc_into(pl, k_.mme_attn_pack_kv_swa, t_pk, spk, N_kv * W, wsob, wcred,
                                       s_pk[w], 24, tt_pk, st_pk);
            } else {
                DirectTpcTensor t_pk[6] = {
                    t3(kv_.win_kv_addr[0], DType::BF16, kHeadDim, kWinCap, kv_slots),
                    t3(kv_.cmp_kv_addr[kv_owner_tmpl], DType::U8, 256u, cmp_cap_dec, kv_slots),
                    t3(kv_.cmp_kv_sc_addr[kv_owner_tmpl], DType::U8, 32u, cmp_cap_dec, kv_slots),
                    t2(ci_w, DType::I32, kIdxTopK, W),
                    t1(pos_w, DType::I32, W),
                    t3(s_kv[b], DType::BF16, kHeadDim, N_kv, W),
                };
                const int tt_pk[6] = {0, has_cmp ? 1 : -1, has_cmp ? 3 : -1, -1, -1, -1};
                (void)sob.add_tpc_into(pl, k_.mme_attn_pack_kv_f4, t_pk, spk, N_kv * W, wsob, wcred,
                                       s_pk[w], 24, tt_pk, st_pk);
            }
            if (want_stage_opt) {
                pl.set_opt_id(8 + int(w));
                const uint32_t spk_stg[5] = {2u, 1u, uint32_t(ratio), uint32_t(kWinSize), slot_fold_const(0)};
                if (kv_.compact_win) {
                    DirectTpcTensor t_pk[7] = {
                        t3(kv_.win_kv_addr[0], DType::U8, kHeadDim, kWinCap, 1u),
                        t3(kv_.win_kv_sc_addr[0], DType::U8, 16u, kWinCap, 1u),
                        t3(kv_.stage_cmp_addr(kv_owner_tmpl), DType::U8, 256u, cmp_cap_stg, 1u),
                        t3(kv_.stage_cmp_sc_addr(kv_owner_tmpl), DType::U8, 32u, cmp_cap_stg, 1u),
                        t2(ci_w, DType::I32, kIdxTopK, W),
                        t1(pos_w, DType::I32, W),
                        t3(s_kv[b], DType::BF16, kHeadDim, N_kv, W),
                    };
                    const int tt_pk[7] = {5, 6, 7, 8, -1, -1, -1};
                    (void)sob.add_tpc_into(pl, k_.mme_attn_pack_kv_swa, t_pk, spk_stg, N_kv * W, wsob, wcred,
                                           s_pk[w], 24, tt_pk);
                } else {
                    DirectTpcTensor t_pk[6] = {
                        t3(kv_.win_kv_addr[0], DType::BF16, kHeadDim, kWinCap, 1u),
                        t3(kv_.stage_cmp_addr(kv_owner_tmpl), DType::U8, 256u, cmp_cap_stg, 1u),
                        t3(kv_.stage_cmp_sc_addr(kv_owner_tmpl), DType::U8, 32u, cmp_cap_stg, 1u),
                        t2(ci_w, DType::I32, kIdxTopK, W),
                        t1(pos_w, DType::I32, W),
                        t3(s_kv[b], DType::BF16, kHeadDim, N_kv, W),
                    };
                    const int tt_pk[6] = {5, 7, 8, -1, -1, -1};
                    (void)sob.add_tpc_into(pl, k_.mme_attn_pack_kv_f4, t_pk, spk_stg, N_kv * W, wsob, wcred,
                                           s_pk[w], 24, tt_pk);
                }
                pl.set_opt_id(-1);
            }
        };
        auto emit_qk = [&](uint32_t w) {
            const uint32_t b = w & 1u;
            const uint32_t t_base = w * W;
            for (uint32_t g = 0; g < W; ++g) {
                pl.add_mme(tm_qk,
                           q_h + uint64_t(t_base + g) * H_loc * kHeadDim * 2ull,
                           s_kv[b] + uint64_t(g) * N_kv * kHeadDim * 2ull,
                           s_S[b]  + uint64_t(g) * H_loc * N_kv * 4ull,
                           0, (g == 0) ? s_pk[w] : -1, (g == 0) ? pk_wait_cred : 0u, sob_mme[b]);
            }
            acc_mme[b] += tm_qk.signal_count * W;
        };
        auto emit_sm = [&](uint32_t w) {
            const uint32_t b = w & 1u;
            const uint32_t t_base = w * W;
            const uint64_t ci_w  = ci_h  + uint64_t(t_base) * kIdxTopK * 4ull;
            const uint64_t pos_w = pos_h + uint64_t(t_base) * 4ull;
            const uint64_t sink_a = attn_sink_addr(shared_w_->addr("l0.attn.sink"));
            DirectTpcTensor t_sm[5] = {
                t3(s_S[b], DType::F32, N_kv, H_loc, W),
                t1(sink_a, DType::F32, H_loc),
                t2(ci_w, DType::I32, kIdxTopK, W),
                t1(pos_w, DType::I32, W),
                t3(s_P[b], DType::BF16, N_kv, H_loc, W),
            };
            const uint32_t ssm[5] = {2u /*mode=2*/, has_cmp ? 1u : 0u, uint32_t(ratio),
                                     uint32_t(kWinSize), f32_bits(kAttnScale)};
            const int tt_sm[5] = {-1, 2, -1, -1, -1};
            const bool bind_wmin_srf = (ratio == 1) && (!is256 || h_off > 0u);
            const int wmin_tag = is256 ? 8 : (8 + int(w));
            const int st_sm[5] = {-1, -1, -1, wmin_tag, -1};
            acc_tpc[b] += sob.add_tpc_into(pl, k_.mme_attn_softmax, t_sm, ssm, H_loc * W,
                                           sob_mme[b], acc_mme[b], sob_tpc[b], 24, tt_sm,
                                           bind_wmin_srf ? std::span<const int>(st_sm) : std::span<const int>{});
        };
        auto emit_pv = [&](uint32_t w) {
            const uint32_t b = w & 1u;
            for (uint32_t g = 0; g < W; ++g) {
                pl.add_mme(tm_pv,
                           s_P[b]  + uint64_t(g) * H_loc * N_kv * 2ull,
                           s_kv[b] + uint64_t(g) * N_kv * kHeadDim * 2ull,
                           s_O[b]  + uint64_t(g) * H_loc * kHeadDim * 2ull,
                           0, (g == 0) ? sob_tpc[b] : -1, (g == 0) ? acc_tpc[b] : 0u, sob_mme[b]);
            }
            acc_mme[b] += tm_pv.signal_count * W;
        };
        auto emit_ir = [&](uint32_t w, bool is_final) {
            const uint32_t b = w & 1u;
            const uint32_t t_base = w * W;
            const int ssob = is_final ? -1 : sob_ir;
            const uint64_t cos_a = has_cmp ? cos_cmp : cos_win;
            const uint64_t sin_a = has_cmp ? sin_cmp : sin_win;
            uint32_t cr = 0u;
            if (fuse_pf_o_f8) {
                DirectTpcTensor t_ir[6] = {
                    t3(s_O[b], DType::BF16, kHeadDim, H_loc, W),
                    rope_tensor(cos_a, rope_, 0x3f800000u),
                    rope_tensor(sin_a, rope_),
                    t1(pos_h + uint64_t(t_base) * 4ull, DType::I32, W),
                    t3(sc_.act_f8, DType::U8, 4096u, hm_att * UT, G_loc),
                    t3(sc_.dense_x_scale, DType::F32, 64u, UT, G_loc),
                };
                const uint32_t sir[3] = {UT, h_off + t_base, pf_woa_hilo ? 1u : 0u};
                cr = sob.add_tpc_into(pl, k_.o_invrope_f8_hilo, t_ir, sir, G_loc * W,
                                      sob_mme[b], acc_mme[b], ssob, 24);
            } else {
                DirectTpcTensor t_ogrp = t3(sc_.o_grp + uint64_t(h_off + t_base) * 4096ull * 2ull,
                                            DType::BF16, 4096, W, G_loc);
                t_ogrp.strides[0] = 1;
                t_ogrp.strides[1] = 4096;
                t_ogrp.strides[2] = UT * 4096u;
                DirectTpcTensor t_ir[5] = {
                    t3(s_O[b], DType::BF16, kHeadDim, H_loc, W),
                    rope_tensor(cos_a, rope_, 0x3f800000u),
                    rope_tensor(sin_a, rope_),
                    t1(pos_h + uint64_t(t_base) * 4ull, DType::I32, W),
                    t_ogrp,
                };
                cr = sob.add_tpc_into(pl, k_.o_invrope_tr, t_ir, {}, H_loc * W,
                                      sob_mme[b], acc_mme[b], ssob, 24);
            }
            if (!is_final) acc_ir += cr;
        };

        // Strict FIFO 13-SOB causal schedule across 8 waves (wait_sob <= 12 << 64!)
        for (uint32_t p = 0; p < NW / 2u; ++p) {
            const uint32_t w0 = 2u * p;
            const uint32_t w1 = w0 + 1u;
            const bool is_last = (p + 1u == NW / 2u);
            emit_pk(w0, (p == 0u) ? -1 : sob_ir, (p == 0u) ? 0u : acc_ir);
            emit_qk(w0);
            emit_pk(w1, s_pk[w0], pk_wait_cred);
            emit_qk(w1);
            emit_sm(w0);
            emit_pv(w0);
            emit_sm(w1);
            emit_pv(w1);
            emit_ir(w0, is_last);
            emit_ir(w1, is_last);
        }
        pl.prepare();
        return plp;
    };

    const int n_halves = is256 ? 2 : 1;
    for (int h = 0; h < n_halves; ++h) {
        const uint32_t h_off = uint32_t(h) * uint32_t(kWinSize);
        hyb.attn_swa[h] = build_hyb_attn(0, /*has_cmp=*/false, h_off);
        hyb.attn_r2[h]  = build_hyb_attn(2, /*has_cmp=*/true,  h_off);
        hyb.attn_r1[h]  = build_hyb_attn(1, /*has_cmp=*/true,  h_off);
    }

    hyb.t_budget = t_budget;
    hyb.built = true;
    hyb.dp_built = need_dp;
    if (cfg_.rank == 0) {
        const uint64_t cp_after = rt_.code_pool_used_bytes();
        std::printf("[dsv41][W7-HYBRID] built T=%d plans (dp=%d): delta=%+.1f KiB (total=%.2f MiB)\n",
                    t_budget, need_dp ? 1 : 0,
                    double(int64_t(cp_after) - int64_t(cp_before)) / 1024.0,
                    double(cp_after) / double(1ull << 20));
    }
}

Dsv41VerifyResult Dsv41Engine::dspark_hybrid_verify_prefill_step(const Dsv41HybridStepRequest& req) {
    drain_c1_commit();
    drain_pf_lookahead();
    c1_deferred_ingest_pending_ = false;
    if (!supports_hybrid_step()) {
        throw std::runtime_error("dsv41: dspark_hybrid_verify_prefill_step unsupported on current config");
    }
    const int T = req.t_budget;
    if (T != kWinSize && T != kWinCap) {
        throw std::invalid_argument("dsv41: hybrid t_budget must be 128 or 256");
    }
    const int k_ver = (req.k_ver_override > 0) ? req.k_ver_override : k_fold_for_batch(req.B_local);
    const int B_plan = select_verify_plan_batch(req.B_local, k_ver);
    const int T_act = req.B_local * k_ver;
    const int T_ver = k_fold_for_batch(B_plan) * B_plan;
    const int N_dec_pad = ((std::max(T_act, T_ver) + 15) / 16) * 16;
    const int N_dec_waves = N_dec_pad / 16;
    const int pf_n = std::max(0, req.pf_n_tokens);
    if (req.B_local <= 0 || T_ver > kMaxVerifyTokens || N_dec_pad > kWinSize ||
        pf_n > kWinSize || (N_dec_pad + pf_n) > T) {
        throw std::invalid_argument("dsv41: hybrid packing exceeds t_budget");
    }

    const bool use_dp = !use_tp4_dense_ && comm_ != nullptr && cfg_.world_size > 1;
    const int hi = (T == kWinCap) ? 1 : 0;
    prepare_hybrid_plans(T, use_dp);
    prepare_dspark_dp(B_plan);
    ensure_dspark_dp_ctx(B_plan, /*ctx_bucket=*/3, k_ver);

    Prefill128Plans& pf = (hi == 1) ? pf256_ : pf128_;
    HybridPlans& hyb = hyb_plans_[hi];
    const bool has_pf = (pf_n > 0 && req.pf_slot >= 0 && req.pf_tokens != nullptr);
    const int pf_slot = has_pf ? req.pf_slot : 0;
    if (has_pf && req.pf_reset_slot) {
        reset_slot(pf_slot);
    }

    // 1. Host-KV region setup & paged idx_k mapping for Decode slots AND PF slot
    bool pf_in_stage = false;
    if (host_kv_.enabled()) {
        if (host_kv_.solo_owner_slot() >= 0) {
            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, host_kv_.solo_owner_slot(), KvHbmRegion::Decode);
        }
        for (int b = 0; b < req.B_local; ++b) {
            if (req.dec_active_mask && !req.dec_active_mask[b]) continue;
            host_kv_.ensure_slot_region(rt_, syn_st_, kv_, req.dec_slot_base + b, KvHbmRegion::Decode);
        }
        if (has_pf) {
            if (req.pf_start_off > 0) {
                host_kv_.truncate_slot_valid_len(pf_slot, req.pf_start_off);
            }
            const bool already_stg = (host_kv_.stage_owner_slot() == pf_slot) && kv_.prefill_stage_active();
            const int dec_lin_cap = decode_linear_token_cap();
            const bool want_stg = kv_.has_prefill_stage() &&
                (already_stg || (req.pf_total_len > dec_lin_cap && req.pf_total_len <= kv_.stage_max_seq));
            if (want_stg) {
                const bool ok_loc = host_kv_.ensure_slot_region(
                    rt_, syn_st_, kv_, pf_slot, KvHbmRegion::PrefillStage, req.pf_total_len) &&
                    kv_.prefill_stage_active();
                const bool ok = use_dp ? ok_loc : all_ranks_agree_and(ok_loc);
                if (ok) {
                    pf_in_stage = true;
                } else {
                    if (ok_loc && kv_.prefill_stage_active()) {
                        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, pf_slot, KvHbmRegion::Decode);
                    }
                    pf_in_stage = false;
                }
            } else {
                if (!use_dp) (void)all_ranks_agree_and(false);
                if (host_kv_.slot_region(pf_slot) != KvHbmRegion::Decode) {
                    host_kv_.ensure_slot_region(rt_, syn_st_, kv_, pf_slot, KvHbmRegion::Decode);
                }
            }
        } else if (!use_dp) {
            (void)all_ranks_agree_and(false);
        }
    }
    if (kv_.paged_idx) {
        for (int b = 0; b < req.B_local; ++b) {
            if (req.dec_active_mask && !req.dec_active_mask[b]) continue;
            const int kv_b = req.dec_slot_base + b;
            const int end_p = req.dec_start_pos[b] + k_ver;
            if (!kv_.idx_pool.cow_ensure_writable_tokens(rt_, syn_st_, kv_b, req.dec_start_pos[b], end_p) ||
                !ensure_idx_mapped(kv_b, end_p)) {
                throw std::runtime_error("dsv41: paged idx_k pool exhausted on hybrid decode slot");
            }
        }
        if (has_pf) {
            const int pf_end = req.pf_start_off + pf_n;
            if (!kv_.idx_pool.cow_ensure_writable_tokens(rt_, syn_st_, pf_slot, req.pf_start_off, pf_end) ||
                !ensure_idx_mapped(pf_slot, pf_end)) {
                throw std::runtime_error("dsv41: paged idx_k pool exhausted on hybrid prefill slot");
            }
        }
    }
    if (kv_.index_mirror) idx_mirror_slot_ = -1;

    // 2. Pack unified [0..T-1] token/pos/tok_active arrays & launch async Engram L1!
    int32_t toks_all[256] = {};
    int32_t pos_all_h[256];
    int32_t pos_dec_h[256];
    int32_t pos_pf_h[256];
    int32_t ta_loc[256] = {};
    for (int t = 0; t < T; ++t) {
        pos_all_h[t] = -6;
        pos_dec_h[t] = -6;
        pos_pf_h[t] = -6;
    }

    int64_t h_l1[256 * 24] = {};
    int64_t h_l14[256 * 24] = {};
    for (int b = 0; b < req.B_local; ++b) {
        const int32_t act = (!req.dec_active_mask || req.dec_active_mask[b]) ? 1 : 0;
        const int32_t vlen = req.dec_verify_lens ? std::clamp(int(req.dec_verify_lens[b]), 1, k_ver) : k_ver;
        const int32_t* tb = req.dec_toks + b * k_ver;
        if (act) {
            const int kv_b = req.dec_slot_base + b;
            auto& hist = comp_hist_[size_t(kv_b)];
            engram_->push_tokens(hist, req.dec_start_pos[b], tb, vlen);
            engram_->compute_hashes(0, hist, req.dec_start_pos[b], vlen, h_l1 + size_t(b * k_ver) * 24u);
            engram_->compute_hashes(1, hist, req.dec_start_pos[b], vlen, h_l14 + size_t(b * k_ver) * 24u);
        }
        for (int k = 0; k < k_ver; ++k) {
            const int tk = b * k_ver + k;
            toks_all[tk] = (act && k < vlen) ? tb[k] : 0;
            pos_all_h[tk] = act ? (req.dec_start_pos[b] + k) : -6;
            pos_dec_h[tk] = pos_all_h[tk];
            ta_loc[tk] = (act && k < vlen) ? 1 : 0;
        }
    }
    const int pf_row0 = T - pf_n;
    if (has_pf) {
        const int32_t* pf_tok_base = req.pf_tokens_is_slice ? req.pf_tokens : (req.pf_tokens + req.pf_start_off);
        auto& p_hist = comp_hist_[size_t(pf_slot)];
        engram_->push_tokens(p_hist, req.pf_start_off, pf_tok_base, pf_n);
        engram_->compute_hashes(0, p_hist, req.pf_start_off, pf_n, h_l1 + size_t(pf_row0) * 24u);
        engram_->compute_hashes(1, p_hist, req.pf_start_off, pf_n, h_l14 + size_t(pf_row0) * 24u);
        for (int j = 0; j < pf_n; ++j) {
            const int t = pf_row0 + j;
            toks_all[t] = pf_tok_base[j];
            pos_all_h[t] = req.pf_start_off + j;
            pos_pf_h[t] = req.pf_start_off + j;
            ta_loc[t] = 1;
        }
    }

    drain_c1_engram_prelaunch();
    auto fut_l1 = std::async(std::launch::async, [&]() {
        engram_->prefetch_bf16(0, h_l1, T);
        engram_->gather_bf16(0, h_l1, T, h_engram_l1_->as<uint16_t>());
    });

    DirectRuntime::PdmaH2D h2ds[5] = {
        {toks_all,  sc_.tok_ids,           uint32_t(T * 4)},
        {pos_all_h, sc_.pos_buf,           uint32_t(T * 4)},
        {pos_dec_h, hyb.hyb_pos_dec,       uint32_t(T * 4)},
        {pos_pf_h,  hyb.hyb_pos_pf,        uint32_t(T * 4)},
        {ta_loc,    sc_.pf_tok_active_loc, uint32_t(T * 4)},
    };
    rt_.pdma_h2d_scatter_sync(h2ds);
    if (use_dp) {
        comm_->all_gather(sc_.pf_tok_active_loc, sc_.pf_tok_active_glob, size_t(T), hcclInt32);
        comm_->synchronize();
    }
    pf.embed->run();

    // 3. Setup layer-loop MoE + Indexer helpers
    const int max_layers = req.any_rank_yoco_tail ? 40 : 21;
    const int e_loc = ep_local_experts();
    const bool use_mme_hcmix = use_hbm_bf16_dense_ && (T > 24);
    const bool use_t2 = (cfg_.world_size > 1 && comm_ && comm_->tier() == 2 && comm_->hw_chain_supported());
    EpCommunicator* const tpc = tp_comm_eff();
    const bool use_t2_tp = (tpc && tpc->tier() == 2 && tpc->hw_chain_supported());
    const bool f8_143_pf = use_moe_fp8_143_;
    const bool has_f8_t512 = f8_143_pf && (mme_moe13_f8_t512_.signal_count > 0) && (mme_moe2_f8_t512_.signal_count > 0);
    const MmeTemplate* tm13_tab[7] = {
        f8_143_pf ? &mme_moe13_f8_t8_ : &mme_moe13_fp8_t8_,
        f8_143_pf ? &mme_moe13_f8_t16_ : &mme_moe13_fp8_t16_,
        f8_143_pf ? &mme_moe13_f8_t32_ : &mme_moe13_fp8_t32_,
        f8_143_pf ? &mme_moe13_f8_t64_ : &mme_moe13_fp8_t64_,
        f8_143_pf ? &mme_moe13_f8_t128_ : &mme_moe13_fp8_t128_,
        f8_143_pf ? &mme_moe13_f8_t256_ : &mme_moe13_fp8_t256_,
        f8_143_pf ? &mme_moe13_f8_t512_ : &mme_moe13_fp8_t256_,
    };
    const MmeTemplate* tm2_tab[7] = {
        f8_143_pf ? &mme_moe2_f8_t8_ : &mme_moe2_fp8_t8_,
        f8_143_pf ? &mme_moe2_f8_t16_ : &mme_moe2_fp8_t16_,
        f8_143_pf ? &mme_moe2_f8_t32_ : &mme_moe2_fp8_t32_,
        f8_143_pf ? &mme_moe2_f8_t64_ : &mme_moe2_fp8_t64_,
        f8_143_pf ? &mme_moe2_f8_t128_ : &mme_moe2_fp8_t128_,
        f8_143_pf ? &mme_moe2_f8_t256_ : &mme_moe2_fp8_t256_,
        f8_143_pf ? &mme_moe2_f8_t512_ : &mme_moe2_fp8_t256_,
    };
    const uint64_t F_loc_pf = uint64_t(moe_inter_dim());
    const uint64_t w13_stride = uint64_t(2u * F_loc_pf) * kDim;
    const uint64_t w2_stride  = uint64_t(kDim) * F_loc_pf;
    const uint64_t kWoaGrpW = uint64_t(4096) * kOLora * (use_hbm_fp8_dense_ ? 1ull : 2ull);
    const uint32_t dec_sf0 = pack_slot_fold(k_ver, req.dec_slot_base, 0);
    const uint32_t pf_comp_sf = pack_slot_fold(kWinSize, pf_slot, 0);
    const uint32_t pf_sf_const = slot_fold_const(pf_slot);
    const uint32_t pf_base_tok = uint32_t(T - kWinSize);
    const int dp_k_idx = dp_mme_idx_k_index(k_ver);
    const bool use_dp_mme_dec = (B_plan >= 2) && (dp_k_idx >= 0) &&
                                (idx_mme_dp_seg_[dp_k_idx][0] != nullptr) &&
                                (dp_idx_cand_mme_t8_[0] != nullptr);
    const int n_halves = (T == kWinCap) ? 2 : 1;

    std::vector<int32_t> route_cnt_host(24u * 384u, 0);
    std::vector<int32_t> cnt_raw(size_t(e_loc) * 64u, 0);
    std::vector<int32_t> meta_host(2688u, 0);
    std::vector<DirectMmeJob> j13_a, j13_b, j2_a, j2_b, tmp_jobs;
    std::vector<DirectPlan*> pre_chain, flush_list;
    pre_chain.reserve(16);
    flush_list.reserve(16);

    auto flush_and_run_pre = [&]() {
        if (!flush_list.empty()) {
            rt_.flush_patches(flush_list);
            flush_list.clear();
        }
        if (!pre_chain.empty()) {
            rt_.run_chain(pre_chain);
            pre_chain.clear();
        }
    };

    // Helper: run TW=16 paged MME Indexer (hyb.idx_mme_pf) over a 128-row local window
    struct HybIdxJob { int t_base; uint32_t k_base; };
    std::vector<HybIdxJob> hyb_idx_jobs;
    hyb_idx_jobs.reserve(64);
    auto run_mme_idx_tw16 = [&](int kv_owner_j, int ratio_j, int slot_j, uint32_t flags_j,
                                uint64_t pos_win_addr, uint64_t iw_win_addr, uint32_t iq_base_tok) {
        const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
        auto& pl = *hyb.idx_mme_pf;
        for (size_t off = 0; off < hyb_idx_jobs.size(); off += 8u) {
            const int n_tiles = int(std::min<size_t>(8u, hyb_idx_jobs.size() - off));
            uint64_t mask = (1ull << n_tiles) - 1ull;
            const int lim = std::min(n_tiles, 6);
            for (int ti = 0; ti < lim; ++ti) {
                if (ti + 2 < n_tiles) mask |= (1ull << (8 + ti));
                else                  mask |= (1ull << (16 + ti));
            }
            pl.set_opt_mask(mask);
            if (kv_.paged_idx) pl.patch_addr(8, kv_.idx_pool.pt_dev_addr(kv_owner_j));
            pl.patch_addr(9, pos_win_addr);
            pl.patch_addr(19, iw_win_addr);
            pl.patch_srf(16, (16u << 8) | uint32_t(ratio_j));
            pl.patch_srf(17, uint32_t(ratio_j));
            pl.patch_srf(18, flags_j);
            for (int ti = 0; ti < n_tiles; ++ti) {
                const auto& jb = hyb_idx_jobs[off + size_t(ti)];
                pl.patch_addr(ti, sc_.iq + uint64_t(iq_base_tok + uint32_t(jb.t_base)) * iq_tok_bytes);
                if (!kv_.paged_idx) {
                    pl.patch_addr(10 + ti, kv_.idx_addr(kv_owner_j, slot_j));
                    pl.patch_addr(20 + ti, kv_.idx_sc_addr(kv_owner_j, slot_j));
                }
                pl.patch_srf(ti, jb.k_base);
                pl.patch_srf(8 + ti, (uint32_t(slot_j & 0xffff) << 16) | uint32_t(jb.t_base & 0xffff));
            }
            pre_chain.push_back(&pl);
            flush_list.push_back(&pl);
            flush_and_run_pre();
        }
    };

    // Helper: build flat/dyn MoE plans reusing pf128_/pf256_ plans verbatim!
    auto build_hyb_flat_moe = [&](int layer_id, bool is_dp, DirectPlan* out_plans[14], int& n_out) {
        n_out = 0;
        const bool is_hbm = (fp8_w13_addr_[layer_id] != 0);
        const uint32_t flat_max_rows = sc_.moe_flat_max_rows;
        const uint32_t flat_y13_rows = sc_.moe_flat_y13_rows;
        const uint32_t kChunk = flat_sram_kchunk_;
        const uint32_t kPairsChunk = (kChunk + 1u) / 2u;
        const uint32_t kTailSob13 = 2u * kChunk - 2u;
        const uint32_t kTailWait13 = kChunk - 2u;
        const uint64_t sb = align4k_u(rt_.sram_base());
        const uint64_t kW13SlotB = uint64_t(2u * F_loc_pf) * kDim;
        const uint64_t kW2SlotB  = uint64_t(kDim) * F_loc_pf;
        const uint64_t s_w13[2]     = {sb, sb + (use_tp4_moe_ ? 4ull : 1ull) * kW13SlotB};
        const uint64_t s_w2_pair[2] = {sb, sb + (use_tp4_moe_ ? 8ull : 2ull) * kW2SlotB};
        const uint32_t rcnt_stride_pf = use_tp_moe() ? 384u : (pf.use_sram_moe ? 128u : 64u);
        const uint32_t meta_bytes_pf = use_tp_moe() ? (2688u * 4u) : (768u * 4u);

        rt_.pdma_d2h_sync(sc_.moe_route_cnt, route_cnt_host.data(), 24ull * uint64_t(rcnt_stride_pf) * 4ull);
        int32_t exp_cnt[384] = {};
        int all_act[384];
        int n_all_act = 0;
        for (int e = 0; e < e_loc; ++e) {
            int32_t c = 0;
            for (int p = 0; p < 24; ++p) c += route_cnt_host[size_t(p) * rcnt_stride_pf + size_t(e)];
            exp_cnt[e] = c;
            if (c > 0) all_act[n_all_act++] = e;
        }
        DirectPlan* gather_pl  = is_dp ? pf.moe_gather_flat_dp.get()     : pf.moe_gather_flat_c1.get();
        const bool layer_wht64 = f8_143_pf && layer_uses_wht64(layer_id);
        const bool layer_w2_hilo = f8_143_pf && layer_uses_w2_hilo(layer_id, /*is_prefill=*/true);
        DirectPlan* gather_pl_eff = (layer_wht64 && (is_dp ? pf.moe_gather_flat_dp_wht64 : pf.moe_gather_flat_c1_wht64))
                                        ? (is_dp ? pf.moe_gather_flat_dp_wht64.get() : pf.moe_gather_flat_c1_wht64.get())
                                        : gather_pl;
        DirectPlan* red_pl     = layer_wht64
                                     ? (is_dp ? pf.moe_reduce_flat_dp_wht64.get()     : pf.moe_reduce_flat_c1_wht64.get())
                                     : (is_dp ? pf.moe_reduce_flat_dp.get()           : pf.moe_reduce_flat_c1.get());
        DirectPlan* red_acc_pl = layer_wht64
                                     ? (is_dp ? pf.moe_reduce_flat_acc_dp_wht64.get() : pf.moe_reduce_flat_acc_c1_wht64.get())
                                     : (is_dp ? pf.moe_reduce_flat_acc_dp.get()       : pf.moe_reduce_flat_acc_c1.get());
        const uint32_t flat_max_rows_eff = layer_wht64 ? sc_.moe_flat_max_rows_1p : flat_max_rows;
        if (n_all_act == 0) {
            const int32_t eb = layer_id * e_loc;
            rt_.pdma_h2d_sync(&eb, sc_.moe_meta + 256ull * 4ull, 4u);
            out_plans[n_out++] = red_pl;
            return;
        }
        std::sort(all_act, all_act + n_all_act, [&](int a, int b) {
            return (exp_cnt[a] != exp_cnt[b]) ? (exp_cnt[a] > exp_cnt[b]) : (a < b);
        });
        auto padded_m = [&](int c) -> uint32_t {
            uint32_t tot = 0u;
            int rem = c;
            while (rem > 0) {
                if (has_f8_t512 && rem > 320) { tot += 512u; rem -= 512; }
                else if (rem > 128) { tot += 256u; rem -= 256; }
                else { tot += (rem <= 8) ? 8u : ((rem <= 16) ? 16u : ((rem <= 32) ? 32u : ((rem <= 64) ? 64u : 128u))); rem = 0; }
            }
            return tot;
        };
        auto emit_w13_jobs = [&](std::vector<DirectMmeJob>& dst, uint32_t row_off, uint32_t y13_off, int cnt, uint64_t w_addr) {
            for (int off = 0; off < cnt; ) {
                const int rem = cnt - off;
                int tier = 5, step = 256;
                if (has_f8_t512 && rem > 320) { tier = 6; step = 512; }
                else if (rem <= 8)   { tier = 0; step = 8; }
                else if (rem <= 16)  { tier = 1; step = 16; }
                else if (rem <= 32)  { tier = 2; step = 32; }
                else if (rem <= 64)  { tier = 3; step = 64; }
                else if (rem <= 128) { tier = 4; step = 128; }
                dst.push_back({tm13_tab[tier],
                               sc_.moe_x_exp + uint64_t(row_off + uint32_t(off)) * kDim,
                               w_addr,
                               sc_.moe_y_w13 + uint64_t(y13_off + uint32_t(off)) * (2ull * F_loc_pf) * 2ull, 0});
                off += step;
            }
        };
        auto emit_w2_jobs = [&](std::vector<DirectMmeJob>& dst, uint32_t row_off, int cnt, uint64_t w_addr) {
            const uint32_t base_w2 = layer_w2_hilo ? (2u * row_off) : row_off;
            const int cnt_w2 = layer_w2_hilo ? (2 * cnt) : cnt;
            for (int off = 0; off < cnt_w2; ) {
                const int rem = cnt_w2 - off;
                int tier = 5, step = 256;
                if (has_f8_t512 && rem > 320) { tier = 6; step = 512; }
                else if (rem <= 8)   { tier = 0; step = 8; }
                else if (rem <= 16)  { tier = 1; step = 16; }
                else if (rem <= 32)  { tier = 2; step = 32; }
                else if (rem <= 64)  { tier = 3; step = 64; }
                else if (rem <= 128) { tier = 4; step = 128; }
                dst.push_back({tm2_tab[tier],
                               sc_.moe_act_exp + uint64_t(base_w2 + uint32_t(off)) * F_loc_pf,
                               w_addr,
                               sc_.moe_y_w2 + uint64_t(base_w2 + uint32_t(off)) * kDim * 2ull, 0});
                off += step;
            }
        };

        const int l_sram_off = (layer_id - hbm_fp8_layers_) * e_loc;
        const int kHalfHbm = (e_loc + 1) / 2;
        int idx = 0, sub_batch = 0;
        while (idx < n_all_act) {
            int batch_e[384];
            int n_b = 0;
            uint32_t cur_row = 0u, cur_y13 = 0u;
            while (idx < n_all_act) {
                const int e = all_act[idx];
                const uint32_t pm = padded_m(exp_cnt[e]);
                if (!is_hbm && n_b > 0 && (uint32_t(n_b) % kChunk) == 0u) cur_y13 = 0u;
                const uint32_t y_lim = is_hbm ? std::min(flat_max_rows_eff, flat_y13_rows) : flat_y13_rows;
                if (n_b > 0 && (cur_row + pm > flat_max_rows_eff || cur_y13 + pm > y_lim)) break;
                batch_e[n_b++] = e;
                cur_row += pm;
                cur_y13 += pm;
                ++idx;
            }
            const bool is_last_batch = (idx >= n_all_act);
            if (use_tp_moe()) {
                for (int i = 0; i < 384; ++i) {
                    meta_host[384 + i] = -1;
                    meta_host[768 + i] = -1;
                    meta_host[1152 + i] = -1;
                    meta_host[1536 + i] = 0;
                    meta_host[1920 + i] = (i < e_loc) ? exp_cnt[i] : 0;
                    meta_host[2304 + i] = 0;
                }
            } else {
                for (int i = 0; i < 128; ++i) {
                    meta_host[i] = -1;
                    meta_host[128 + i] = -1;
                    meta_host[384 + i] = -1;
                    meta_host[512 + i] = 0;
                    meta_host[640 + i] = (i < e_loc) ? exp_cnt[i] : 0;
                }
            }
            meta_host[256] = layer_id * e_loc;
            DirectPlan* b_plans[14];
            int n_bp = 0;
            b_plans[n_bp++] = gather_pl_eff;

            if (is_hbm) {
                j13_a.clear(); j13_b.clear(); j2_a.clear(); j2_b.clear();
                uint32_t r_off = 0u;
                int na = 0, nb = 0;
                for (int i = 0; i < n_b; ++i) {
                    const int e = batch_e[i];
                    const int c = exp_cnt[e];
                    const uint32_t pm = padded_m(c);
                    const bool go_b = (n_b >= 2) && ((i & 1) != 0);
                    const int mk = go_b ? (kHalfHbm + nb++) : (na++);
                    if (use_tp_moe()) {
                        meta_host[1152 + e] = int32_t(r_off);
                        meta_host[1536 + e] = int32_t(r_off);
                        meta_host[2304 + e] = int32_t(pm);
                        meta_host[384 + mk] = layer_id * e_loc + e;
                        meta_host[768 + mk] = e;
                    } else {
                        meta_host[384 + e] = int32_t(r_off);
                        meta_host[512 + e] = int32_t(r_off);
                        meta_host[mk] = layer_id * e_loc + e;
                        meta_host[128 + mk] = e;
                    }
                    emit_w13_jobs(go_b ? j13_b : j13_a, r_off, r_off, c, fp8_w13_addr_[layer_id] + uint64_t(e) * w13_stride);
                    emit_w2_jobs(go_b ? j2_b : j2_a, r_off, c, fp8_w2_addr_[layer_id] + uint64_t(e) * w2_stride);
                    r_off += pm;
                }
                rt_.pdma_h2d_sync(meta_host.data(), sc_.moe_meta, meta_bytes_pf);
                auto* dset = flat_hbm_dyn_set_.get();
                dset->reset();
                auto* exec_4s = layer_wht64 ? flat_hbm_exec_4s_wht64_.get() : flat_hbm_exec_4s_.get();
                auto* exec_2s = layer_wht64 ? flat_hbm_exec_2s_wht64_.get() : flat_hbm_exec_2s_.get();
                if (nb > 0) {
                    const uint32_t c13_a = dset->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
                    const uint32_t c13_b = dset->set_stage(1u, j13_b, false, 0u, 2u, rt_.sob_base() + 1u);
                    const uint32_t c2_a  = dset->set_stage(2u, j2_a,  true, 24u, 3u, rt_.chain_sob());
                    const uint32_t c2_b  = dset->set_stage(3u, j2_b,  true, 24u, 2u, rt_.chain_sob());
                    dset->upload();
                    exec_4s->set_dyn_wait(0, c13_a);
                    exec_4s->set_dyn_wait(1, c13_b);
                    exec_4s->set_dyn_host_credits(c2_a + c2_b);
                    b_plans[n_bp++] = exec_4s;
                } else {
                    const uint32_t c13 = dset->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
                    const uint32_t c2  = dset->set_stage(1u, j2_a,  true, 24u, 3u, rt_.chain_sob());
                    dset->upload();
                    exec_2s->set_dyn_wait(0, c13);
                    exec_2s->set_dyn_host_credits(c2);
                    b_plans[n_bp++] = exec_2s;
                }
            } else {
                const int n_chunks = (n_b + int(kChunk) - 1) / int(kChunk);
                uint32_t r_off = 0u, y_off = 0u;
                for (int i = 0; i < n_b; ++i) {
                    if (i > 0 && (uint32_t(i) % kChunk) == 0u) y_off = 0u;
                    const int e = batch_e[i];
                    const uint32_t pm = padded_m(exp_cnt[e]);
                    if (use_tp_moe()) {
                        meta_host[384 + i]  = l_sram_off + e;
                        meta_host[768 + i]  = e;
                        meta_host[1152 + e] = int32_t(r_off);
                        meta_host[1536 + e] = int32_t(y_off);
                        meta_host[2304 + e] = int32_t(pm);
                    } else {
                        meta_host[i] = l_sram_off + e;
                        meta_host[128 + i] = e;
                        meta_host[384 + e] = int32_t(r_off);
                        meta_host[512 + e] = int32_t(y_off);
                    }
                    r_off += pm;
                    y_off += pm;
                }
                rt_.pdma_h2d_sync(meta_host.data(), sc_.moe_meta, meta_bytes_pf);
                auto* dset = flat_sram_dyn_set_.get();
                dset->reset();
                for (int c = 0; c < n_chunks; ++c) {
                    const uint32_t base = uint32_t(c) * kChunk;
                    const uint32_t n_c = uint32_t(std::min<int>(int(kChunk), n_b - c * int(kChunk)));
                    auto& p13 = *(layer_wht64 ? flat_sram_w13_wht64_[c] : flat_sram_w13_[c]);
                    auto& p2  = *(layer_wht64 ? flat_sram_w2_wht64_[c]  : flat_sram_w2_[c]);
                    const uint32_t w2_deq_wait_hyb = layer_wht64 ? (use_tp4_moe_ ? 192u : 48u) : 24u;
                    if (use_tp4_moe_) {
                        const uint32_t n_b13 = (n_c + 3u) / 4u;
                        p13.set_opt_mask((1ull << n_b13) - 1ull);
                        uint32_t tail13_sigs = 0u;
                        for (uint32_t b = 0; b < n_b13; ++b) {
                            const uint32_t buf = b & 1u;
                            const bool is_tail = (b + 2u >= n_b13);
                            tmp_jobs.clear();
                            for (uint32_t s = 0; s < 4u; ++s) {
                                const uint32_t k = b * 4u + s;
                                if (k >= n_c) break;
                                const int e = batch_e[base + k];
                                emit_w13_jobs(tmp_jobs, uint32_t(meta_host[1152 + e]), uint32_t(meta_host[1536 + e]),
                                              exp_cnt[e], s_w13[buf] + uint64_t(s) * kW13SlotB);
                            }
                            const uint32_t sob13 = is_tail ? (rt_.sob_base() + 46u) : (rt_.sob_base() + 24u + b);
                            const uint32_t sig13 = dset->set_stage(uint32_t(c) * 24u + b, tmp_jobs, true, 24u,
                                                                   buf ? 2u : 3u, sob13);
                            if (is_tail) tail13_sigs += sig13; else p13.set_dyn_wait(int(b), sig13);
                        }
                        p13.set_dyn_wait(22, tail13_sigs);
                        const uint32_t n_b2 = (n_c + 7u) / 8u;
                        p2.set_opt_mask((1ull << n_b2) - 1ull);
                        uint32_t tail2_sigs = 0u;
                        for (uint32_t p = 0; p < n_b2; ++p) {
                            const uint32_t buf = p & 1u;
                            const uint64_t sb2 = s_w2_pair[buf];
                            tmp_jobs.clear();
                            for (uint32_t s = 0; s < 8u; ++s) {
                                const uint32_t k = p * 8u + s;
                                if (k >= n_c) break;
                                const int e = batch_e[base + k];
                                emit_w2_jobs(tmp_jobs, uint32_t(meta_host[1152 + e]), exp_cnt[e],
                                             sb2 + uint64_t(s) * kW2SlotB);
                            }
                            const bool is_tail = (p + 2u >= n_b2);
                            const uint32_t sob2 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + 12u + p);
                            const uint32_t sig2 = dset->set_stage(96u + uint32_t(c) * 12u + p, tmp_jobs, true, w2_deq_wait_hyb,
                                                                  buf ? 2u : 3u, sob2);
                            if (is_tail) tail2_sigs += sig2; else p2.set_dyn_wait(int(p), sig2);
                        }
                        p2.set_dyn_host_credits(tail2_sigs);
                    } else {
                        const uint64_t opt_m13 = (n_c == 64u) ? ~0ull : ((1ull << n_c) - 1ull);
                        p13.set_opt_mask(opt_m13);
                        uint32_t tail13_sigs = 0u;
                        for (uint32_t k = 0; k < n_c; ++k) {
                            const int e = batch_e[base + k];
                            const uint32_t buf = k & 1u;
                            const bool is_tail = (k + 2u >= n_c);
                            tmp_jobs.clear();
                            emit_w13_jobs(tmp_jobs, uint32_t(meta_host[384 + e]), uint32_t(meta_host[512 + e]),
                                          exp_cnt[e], s_w13[buf]);
                            const uint32_t sob13 = is_tail ? (rt_.sob_base() + kTailSob13) : (rt_.sob_base() + kChunk + k);
                            const uint32_t sig13 = dset->set_stage(base + k, tmp_jobs, true, 24u, buf ? 2u : 3u, sob13);
                            if (is_tail) tail13_sigs += sig13; else p13.set_dyn_wait(int(k), sig13);
                        }
                        p13.set_dyn_wait(int(kTailWait13), tail13_sigs);
                        const uint32_t n_pairs = (n_c + 1u) / 2u;
                        p2.set_opt_mask((1ull << n_pairs) - 1ull);
                        uint32_t tail2_sigs = 0u;
                        for (uint32_t p = 0; p < n_pairs; ++p) {
                            const uint32_t k0 = p * 2u;
                            const int e0 = batch_e[base + k0];
                            const uint32_t buf = p & 1u;
                            const uint64_t sb_pair = s_w2_pair[buf];
                            tmp_jobs.clear();
                            emit_w2_jobs(tmp_jobs, uint32_t(meta_host[384 + e0]), exp_cnt[e0], sb_pair);
                            if (k0 + 1u < n_c) {
                                const int e1 = batch_e[base + k0 + 1u];
                                emit_w2_jobs(tmp_jobs, uint32_t(meta_host[384 + e1]), exp_cnt[e1], sb_pair + kW2SlotB);
                            }
                            const bool is_tail = (p + 2u >= n_pairs);
                            const uint32_t sob2 = is_tail ? rt_.chain_sob() : (rt_.sob_base() + kPairsChunk + p);
                            const uint32_t sig2 = dset->set_stage(uint32_t(e_loc) + uint32_t(c) * kPairsChunk + p,
                                                                  tmp_jobs, true, w2_deq_wait_hyb, buf ? 2u : 3u, sob2);
                            if (is_tail) tail2_sigs += sig2; else p2.set_dyn_wait(int(p), sig2);
                        }
                        p2.set_dyn_host_credits(tail2_sigs);
                    }
                    b_plans[n_bp++] = &p13;
                    b_plans[n_bp++] = &p2;
                }
                dset->upload();
            }
            b_plans[n_bp++] = (sub_batch == 0) ? red_pl : red_acc_pl;
            if (is_last_batch) {
                for (int bi = 0; bi < n_bp; ++bi) out_plans[n_out++] = b_plans[bi];
            } else {
                rt_.run_chain(std::span<DirectPlan* const>(b_plans, size_t(n_bp)));
            }
            ++sub_batch;
        }
    };

    auto dispatch_hyb_dyn_moe = [&](int layer_id, bool is_dp) -> DirectPlan* {
        const uint32_t m_cap = pf.sram_m_cap;
        const uint32_t m_cap_w2 = use_moe_w2_hilo_ ? (2u * m_cap) : m_cap;
        const uint64_t x_stride = uint64_t(m_cap) * kDim;
        const uint64_t y13_stride = uint64_t(m_cap) * (2u * F_loc_pf) * 2ull;
        const uint64_t a_stride = uint64_t(m_cap_w2) * F_loc_pf;
        const uint64_t y2_stride = uint64_t(m_cap_w2) * kDim * 2ull;
        const int e_half = e_loc / 2;
        rt_.pdma_d2h_sync(sc_.moe_exp_cnt, cnt_raw.data(), size_t(e_loc) * 64u * 4u);
        j13_a.clear(); j13_b.clear(); j2_a.clear(); j2_b.clear();
        for (int e = 0; e < e_loc; ++e) {
            const int cnt = std::min(cnt_raw[size_t(e) * 64u + 1u], int(m_cap));
            if (cnt <= 0) continue;
            const int t13 = (cnt <= 8) ? 0 : ((cnt <= 16) ? 1 : ((cnt <= 32) ? 2 : ((cnt <= 64) ? 3 : ((cnt <= 128) ? 4 : 5))));
            const int cw2 = use_moe_w2_hilo_ ? (2 * cnt) : cnt;
            const int t2 = (cw2 <= 8) ? 0 : ((cw2 <= 16) ? 1 : ((cw2 <= 32) ? 2 : ((cw2 <= 64) ? 3 : ((cw2 <= 128) ? 4 : 5))));
            const DirectMmeJob jm13{tm13_tab[t13], sc_.moe_x_exp + uint64_t(e) * x_stride,
                                    fp8_w13_addr_[layer_id] + uint64_t(e) * w13_stride,
                                    sc_.moe_y_w13 + uint64_t(e) * y13_stride, 0};
            const DirectMmeJob jm2{tm2_tab[t2], sc_.moe_act_exp + uint64_t(e) * a_stride,
                                   fp8_w2_addr_[layer_id] + uint64_t(e) * w2_stride,
                                   sc_.moe_y_w2 + uint64_t(e) * y2_stride, 0};
            if (e < e_half) { j13_a.push_back(jm13); j2_a.push_back(jm2); }
            else            { j13_b.push_back(jm13); j2_b.push_back(jm2); }
        }
        auto* dset = pf.dyn_moe_set.get();
        auto* exec_pl = is_dp ? pf.dyn_moe_exec_dp.get() : pf.dyn_moe_exec_c1.get();
        auto* pipe_pl = is_dp ? pf.dyn_moe_exec_pipe_dp.get() : pf.dyn_moe_exec_pipe_c1.get();
        dset->reset();
        if (pipe_pl && !j13_a.empty() && !j13_b.empty()) {
            const uint32_t c13a = dset->set_stage(0u, j13_a, false, 0u, 3u, rt_.sob_base() + 0u);
            const uint32_t c13b = dset->set_stage(1u, j13_b, false, 0u, 2u, rt_.sob_base() + 1u);
            const uint32_t c2a  = dset->set_stage(2u, j2_a,  true, 24u, 3u, rt_.sob_base() + 4u);
            const uint32_t c2b  = dset->set_stage(3u, j2_b,  true, 24u, 2u, rt_.sob_base() + 4u);
            dset->upload();
            pipe_pl->set_dyn_wait(0, c13a);
            pipe_pl->set_dyn_wait(1, c13b);
            pipe_pl->set_dyn_wait(2, c2a + c2b);
            if (f8_143_pf) {
                pipe_pl->patch_srf(0, uint32_t(layer_id * e_loc));
                DirectPlan* fl[1] = {pipe_pl};
                rt_.flush_patches(fl);
            }
            return pipe_pl;
        }
        std::vector<DirectMmeJob> all13 = j13_a;
        all13.insert(all13.end(), j13_b.begin(), j13_b.end());
        std::vector<DirectMmeJob> all2 = j2_a;
        all2.insert(all2.end(), j2_b.begin(), j2_b.end());
        const uint32_t c13 = dset->set_stage(0u, all13, false, 0u, 3u, rt_.sob_base() + 0u);
        const uint32_t c2  = dset->set_stage(1u, all2,  true, 24u, 3u, rt_.sob_base() + 2u);
        dset->upload();
        exec_pl->set_dyn_wait(0, c13);
        exec_pl->set_dyn_wait(1, c2);
        if (f8_143_pf) {
            exec_pl->patch_srf(0, uint32_t(layer_id * e_loc));
            DirectPlan* fl[1] = {exec_pl};
            rt_.flush_patches(fl);
        }
        return exec_pl;
    };

    // 4. Main fused layer loop: L0..L20 (or L0..L39 when any_rank_yoco_tail)
    std::future<void> fut_l14;
    const uint64_t cos_win_a = rope_.cos_win->address();
    const uint64_t sin_win_a = rope_.sin_win->address();
    const uint64_t cos_cmp_a = rope_.cos_cmp->address();
    const uint64_t sin_cmp_a = rope_.sin_cmp->address();
    const hcclDataType_t moe_ar_dt = ((!use_tp4_dense_ && use_hcl_fp32_) || dp2_moe_f32()) ? hcclFloat32 : hcclBfloat16;

    for (int l = 0; l < max_layers; ++l) {
        const auto& la = laddr_[l];
        const int ratio = Dsv41KvCache::compress_ratio(l);
        const int kv_src = Dsv41KvCache::kv_src_slot(l);
        const int kv_owner = Dsv41KvCache::kv_owner_slot(l);
        const bool is_idx_src = Dsv41KvCache::is_index_source(l);
        const int db = l & 1;

        pre_chain.clear();
        flush_list.clear();

        // Capture DSpark target main_hidden on L37..L39 (for BOTH Decode commit & PF seeding!)
        if (l >= 37 && l <= 39 && pf.hmean) {
            pf.hmean->patch_srf(0, uint32_t(l - 37));
            pre_chain.push_back(pf.hmean.get());
            flush_list.push_back(pf.hmean.get());
        }

        // Engram L1 / L14
        if (l == 1 || l == 14) {
            const int eng_i = (l == 1) ? 0 : 1;
            const uint64_t emb_addr = (l == 1) ? sc_.engram_emb_l1 : sc_.engram_emb_l14;
            if (l == 1) {
                fut_l1.get();
                rt_.pdma_h2d_sync(h_engram_l1_->data(), sc_.engram_emb_l1, uint32_t(T * 6144 * 2));
                fut_l14 = std::async(std::launch::async, [&]() {
                    engram_->prefetch_bf16(1, h_l14, T);
                    engram_->gather_bf16(1, h_l14, T, h_engram_l14_->as<uint16_t>());
                });
            } else {
                fut_l14.get();
                rt_.pdma_h2d_sync(h_engram_l14_->data(), sc_.engram_emb_l14, uint32_t(T * 6144 * 2));
            }
            const int eng_k = layer_dense_hilo(l, kDenseHiloBitEng, (pf_hilo_mask_ & 1) != 0) ? 1 : 0;
            DirectPlan* eng_pl = (use_fp8_engwkv_ && pf.engram_var[eng_k]) ? pf.engram_var[eng_k].get() : pf.engram.get();
            eng_pl->patch_addr(0, emb_addr);
            if (use_fp8_engwkv_) {
                eng_pl->patch_addr(1, bf16_engwkv_addr_[eng_i]);
                eng_pl->patch_addr(3, f8_engwkv_scale_addr_[eng_i]);
            } else if (use_mxfp8_engwkv_) {
                eng_pl->patch_addr(1, shared_w_->addr((l == 1) ? "l1.engram.wkv.w" : "l14.engram.wkv.w"));
                eng_pl->patch_addr(3, shared_w_->addr((l == 1) ? "l1.engram.wkv.s" : "l14.engram.wkv.s"));
            } else {
                eng_pl->patch_addr(1, bf16_engwkv_addr_[eng_i]);
            }
            eng_pl->patch_addr(2, la.engram_qk_w);
            pre_chain.push_back(eng_pl);
            flush_list.push_back(eng_pl);
        }

        // QKV + dual win_kv commit
        {
            auto& pq = *hyb.qkv;
            pq.patch_addr(0, use_mme_hcmix ? bf16_hc_attn_fn_[l] : la.hc_attn_fn);
            pq.patch_addr(1, la.hc_attn_scale);
            pq.patch_addr(2, la.hc_attn_base);
            pq.patch_addr(3, la.attn_norm);
            pq.patch_addr(4, bf16_wqa_addr_[l]);
            pq.patch_addr(5, bf16_wkv_addr_[l]);
            pq.patch_addr(6, la.q_norm);
            pq.patch_addr(7, la.kv_norm);
            pq.patch_addr(8, bf16_wqb_addr_[l]);
            pq.patch_addr(9, (ratio > 0) ? cos_cmp_a : cos_win_a);
            pq.patch_addr(10, (ratio > 0) ? sin_cmp_a : sin_win_a);
            pq.patch_addr(11, kv_.win_kv_addr[l]);
            if (use_hbm_fp8_dense_) pq.patch_addr(12, f8_wqb_scale_addr_[l]);
            if (use_fp8_wqa_) pq.patch_addr(13, f8_wqa_scale_addr_[l]);
            if (use_fp8_wkv_) pq.patch_addr(14, f8_wkv_scale_addr_[l]);
            if (kv_.compact_win) pq.patch_addr(15, kv_.win_kv_sc_addr[l]);
            pq.patch_srf(0, dec_sf0);
            pq.patch_srf(1, pf_sf_const);
            pre_chain.push_back(&pq);
            flush_list.push_back(&pq);
        }

        // Compressor + idx_k / cmp_kv commit (L2, L8, L14, L20)
        if (kv_src >= 0) {
            if (ratio == 2) {
                auto& cp = *hyb.comp_r2;
                cp.patch_addr(0, la.comp_wkv);
                cp.patch_addr(1, la.comp_wgate);
                cp.patch_addr(2, kv_.comp_kv_state_addr[kv_src]);
                cp.patch_addr(3, kv_.comp_sc_state_addr[kv_src]);
                cp.patch_addr(4, la.comp_norm);
                cp.patch_addr(5, la.idx_wk);
                cp.patch_addr(6, la.idx_k_norm);
                if (kv_.paged_idx) {
                    cp.patch_addr(7, kv_.idx_pool.pt_dev_addr(kv_src));
                } else {
                    cp.patch_addr(7, kv_.idx_k_addr[kv_src]);
                    cp.patch_addr(10, kv_.idx_k_sc_addr[kv_src]);
                }
                cp.patch_addr(8, kv_.cmp_kv_addr[kv_src]);
                cp.patch_addr(9, kv_.cmp_kv_sc_addr[kv_src]);
                cp.patch_addr(11, sc_.comp_ckv_save[kv_src]);
                cp.patch_addr(12, sc_.comp_csc_save[kv_src]);
                if (kv_.has_prefill_stage()) {
                    cp.patch_addr(13, kv_.stage_cmp_addr(kv_src));
                    cp.patch_addr(14, kv_.stage_cmp_sc_addr(kv_src));
                    cp.set_opt_mask(pf_in_stage ? 2ull : 1ull);
                }
                cp.patch_srf(0, dec_sf0);
                cp.patch_srf(1, pf_comp_sf);
                cp.patch_srf(2, pf_sf_const);
                pre_chain.push_back(&cp);
                flush_list.push_back(&cp);
            } else {
                auto& cp = *hyb.comp_r1;
                if (kv_.has_prefill_stage()) {
                    cp.patch_addr(0, kv_.stage_cmp_addr(3));
                    cp.patch_addr(1, kv_.stage_cmp_sc_addr(3));
                    cp.set_opt_mask(pf_in_stage ? 2ull : 1ull);
                }
                cp.patch_srf(0, dec_sf0);
                cp.patch_srf(1, pf_sf_const);
                pre_chain.push_back(&cp);
                flush_list.push_back(&cp);
            }
            // P0-8: Invalidate Route 1C sidecar pages overwritten by hybrid prefill compressor.
            if (has_pf && kv_.paged_idx && pf_n > 0) {
                r1c_invalidate_slot_pages(kv_src, pf_slot, req.pf_start_off / ratio,
                                          (req.pf_start_off + pf_n + ratio - 1) / ratio);
            }
        }

        // Indexer + Host-KV ingest/remap (L2, 8, 14, 20, 24, 28, 32, 36)
        if (ratio > 0 && is_idx_src) {
            hyb.idx_prep->patch_addr(0, bf16_idxqb_addr_[l]);
            hyb.idx_prep->patch_addr(1, la.idx_wproj);
            if (use_fp8_idxqb_ && bf16_idxqb_addr_[l] != 0) {
                hyb.idx_prep->patch_addr(2, f8_idxqb_scale_addr_[l]);
            }
            pre_chain.push_back(hyb.idx_prep.get());
            flush_list.push_back(hyb.idx_prep.get());
            flush_and_run_pre();

            // Host-KV ingest of newly committed cmp_kv rows (Decode + PF)
            uint32_t ing_c_dec = 0u;
            if (host_kv_.enabled() && kv_src >= 0) {
                ing_c_dec = host_kv_.ingest_positions_batch_async(
                    rt_, kv_, kv_src, req.dec_slot_base, req.dec_active_mask, pos_dec_h, req.B_local, k_ver, ratio);
                if (has_pf) {
                    const int c_beg = req.pf_start_off / ratio;
                    const int c_cnt = ((req.pf_start_off + pf_n) / ratio) - c_beg;
                    if (c_cnt > 0) {
                        if (ing_c_dec > 0u) {
                            rt_.wait_host_credits(ing_c_dec);
                            ing_c_dec = 0u;
                        }
                        host_kv_.ingest_contiguous(rt_, syn_st_, kv_, kv_src, pf_slot, c_beg, c_cnt);
                    }
                }
            }

            const uint32_t base_cm = (ratio == 1) ? ((l == 20) ? 1u : 2u) : 0u;
            const int ri = (ratio == 2) ? 0 : 1;

            // (A) Decode Indexer -> sc_.c_idxs[0..127]
            if (use_dp_mme_dec) {
                std::vector<DpIdxPageJob> djobs;
                uint32_t pruned_t8_mask = 0u;
                bool has_p4_tail = false;
                for (int b = 0; b < req.B_local; ++b) {
                    if (req.dec_active_mask && !req.dec_active_mask[b]) continue;
                    const int p_lo = req.dec_start_pos[b];
                    const int p_hi = p_lo + k_ver - 1;
                    const int clen_lo = (ratio == 2) ? ((p_lo + 1) >> 1) : (p_lo + 1);
                    const int clen_hi = (ratio == 2) ? ((p_hi + 1) >> 1) : (p_hi + 1);
                    if (clen_hi <= kIdxTopK) continue;
                    if (l <= 20) {
                        for (uint32_t kb = 0u; kb < uint32_t(clen_hi); kb += 8192u) {
                            djobs.push_back({req.dec_slot_base + b, b * k_ver, kb});
                        }
                    } else {
                        if (clen_lo <= 16384) {
                            const uint32_t lim = std::min<uint32_t>(uint32_t(clen_hi), 16384u);
                            for (uint32_t kb = 0u; kb < lim; kb += 8192u) {
                                djobs.push_back({req.dec_slot_base + b, b * k_ver, kb});
                            }
                        }
                        if (clen_hi > 16384) {
                            for (int k = 0; k < k_ver; ++k) {
                                if (p_lo + k + 1 > 16384) {
                                    const int tk = b * k_ver + k;
                                    if (T_ver == 12 && tk >= 8) has_p4_tail = true;
                                    else pruned_t8_mask |= (1u << (tk >> 3));
                                }
                            }
                        }
                    }
                }
                if (!djobs.empty()) {
                    // P0-10: Reuse unified Route 1C sidecar preparation + patch_dp_mme_seg_plan
                    // (guarantees exact addr 96 / srf 64..66 / kTagPosBuf / Route 1C alignment).
                    if (use_route1c_) {
                        const size_t nj = djobs.size();
                        std::vector<int> r1c_slots(nj);
                        std::vector<uint32_t> r1c_kb(nj);
                        std::vector<int> r1c_plo(nj);
                        std::vector<int> r1c_clens(nj);
                        std::vector<int> r1c_tail_idx;
                        for (size_t i = 0; i < nj; ++i) {
                            const auto& jb = djobs[i];
                            const int b_loc = jb.slot_b - req.dec_slot_base;
                            const int p0 = req.dec_start_pos[b_loc];
                            const int p_hi = p0 + k_ver - 1;
                            r1c_slots[i] = jb.slot_b;
                            r1c_kb[i] = jb.k_base;
                            r1c_plo[i] = (ratio == 2) ? (p0 >> 1) : p0;
                            r1c_clens[i] = (ratio == 2) ? ((p_hi + 1) >> 1) : (p_hi + 1);
                        }
                        r1c_ensure_pages(kv_owner, r1c_slots.data(), r1c_kb.data(), r1c_plo.data(),
                                         r1c_clens.data(), int(nj), r1c_tail_idx);
                        if (DirectPlan* iq_p = r1c_ensure_iq_plan(T_ver)) iq_p->run();
                        for (int ti : r1c_tail_idx) {
                            const auto& jb = djobs[size_t(ti)];
                            const int phys = kv_.idx_pool.phys_frame(kv_owner, jb.slot_b, int(jb.k_base >> 13));
                            const int n_rows = std::min(8192, std::max(0, r1c_clens[size_t(ti)] - int(jb.k_base)));
                            if (n_rows > 0 && phys >= 0) {
                                r1c_run_unpack_job(kv_owner, jb.slot_b, jb.k_base, n_rows, phys, ratio);
                                ++r1c_tail_unpacks_;
                            }
                        }
                        ++r1c_dp_calls_;
                    }
                    const int seg_cap = dp_idx_seg_flex_tiles_[dp_k_idx];
                    for (size_t off = 0; off < djobs.size(); off += size_t(seg_cap)) {
                        const int n_t = int(std::min<size_t>(size_t(seg_cap), djobs.size() - off));
                        auto& spl = *idx_mme_dp_seg_[dp_k_idx][0];
                        patch_dp_mme_seg_plan(dp_k_idx, 0, k_ver, kv_owner, ratio, hyb.hyb_pos_dec,
                                              djobs.data() + off, n_t, l);
                        DirectPlan* fl[1] = {&spl};
                        rt_.flush_patches(fl);
                        spl.run();
                    }
                }
                if (pruned_t8_mask != 0u || has_p4_tail) {
                    for (int ci = 0; ci < 16; ++ci) {
                        if (((pruned_t8_mask >> ci) & 1u) == 0u) continue;
                        const int t0_c = ci * 8;
                        auto& cpl = *dp_idx_cand_mme_t8_[0];
                        patch_dp_cand_mme_plan(cpl, k_ver, req.dec_slot_base, hyb.hyb_pos_dec, t0_c, 8, l);
                        DirectPlan* fl[1] = {&cpl};
                        rt_.flush_patches(fl);
                        cpl.run();
                    }
                    if (has_p4_tail && dp_idx_cand_mme_t4_) {
                        auto& cpl4 = *dp_idx_cand_mme_t4_;
                        patch_dp_cand_mme_plan(cpl4, k_ver, req.dec_slot_base, hyb.hyb_pos_dec, 8, 4, l);
                        DirectPlan* fl[1] = {&cpl4};
                        rt_.flush_patches(fl);
                        cpl4.run();
                    }
                }
                auto& dtk = *hyb.idx_topk_dec[ri];
                dtk.patch_srf(0, base_cm);
                DirectPlan* fl[1] = {&dtk};
                rt_.flush_patches(fl);
                dtk.run();
            } else {
                // B_local == 1 (all Decode tokens in [0..k_ver-1] belong to req.dec_slot_base):
                // reuse hyb.idx_mme_pf (TW=16) + hyb.idx_cand_pf + hyb.idx_topk_dec1[ri]!
                const int d_slot = req.dec_slot_base;
                const int d_p0 = req.dec_start_pos[0];
                const int d_clen = (ratio == 2) ? ((d_p0 + k_ver) >> 1) : (d_p0 + k_ver);
                const bool d_stream = (base_cm != 2u) &&
                    ((d_clen > 65536) || (sc_.idx_stream_cap && d_clen > int(sc_.idx_scores_stride)));
                auto& dtk1 = *hyb.idx_topk_dec1[ri];
                if (d_clen <= kIdxTopK) {
                    dtk1.patch_srf(0, base_cm);
                    DirectPlan* fl[1] = {&dtk1};
                    rt_.flush_patches(fl);
                    dtk1.run();
                } else if (base_cm == 2u) {
                    if (d_p0 + 1 <= 16384) {
                        hyb_idx_jobs.clear();
                        const uint32_t lim = std::min<uint32_t>(uint32_t(d_clen), 16384u);
                        for (uint32_t kb = 0u; kb < lim; kb += 8192u) hyb_idx_jobs.push_back({0, kb});
                        if (!hyb_idx_jobs.empty()) run_mme_idx_tw16(kv_owner, ratio, d_slot, 0u, hyb.hyb_pos_dec, sc_.iw, 0u);
                    }
                    if (d_clen > 16384) {
                        const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
                        auto& cm8 = *hyb.idx_cand_pf;
                        cm8.patch_addr(8, sc_.cand_blocks);
                        cm8.patch_addr(9, sc_.cand_cnt);
                        cm8.patch_addr(10, hyb.hyb_pos_dec);
                        cm8.patch_addr(11, sc_.iw);
                        cm8.patch_srf(0, 0u);
                        cm8.patch_srf(1, slot_fold_const(d_slot));
                        for (int k = 0; k < 8; ++k) cm8.patch_addr(k, sc_.iq + uint64_t(k) * iq_tok_bytes);
                        DirectPlan* fl[1] = {&cm8};
                        rt_.flush_patches(fl);
                        cm8.run();
                    }
                    dtk1.patch_srf(0, base_cm);
                    DirectPlan* fl[1] = {&dtk1};
                    rt_.flush_patches(fl);
                    dtk1.run();
                } else if (d_stream) {
                    const uint32_t n_segs = (uint32_t(d_clen) + 65535u) >> 16;
                    for (uint32_t seg = 0u; seg < n_segs; ++seg) {
                        const uint32_t seg_lo = seg << 16;
                        const uint32_t seg_hi = std::min<uint32_t>(uint32_t(d_clen), seg_lo + 65536u);
                        hyb_idx_jobs.clear();
                        for (uint32_t kb = seg_lo; kb < seg_hi; kb += 8192u) hyb_idx_jobs.push_back({0, kb});
                        if (!hyb_idx_jobs.empty()) run_mme_idx_tw16(kv_owner, ratio, d_slot, 0x100u, hyb.hyb_pos_dec, sc_.iw, 0u);
                        dtk1.patch_srf(0, base_cm | 0x200u | (seg << 16) | ((seg + 1u == n_segs) ? 0x400u : 0u));
                        DirectPlan* fl[1] = {&dtk1};
                        rt_.flush_patches(fl);
                        dtk1.run();
                    }
                } else {
                    hyb_idx_jobs.clear();
                    for (uint32_t kb = 0u; kb < uint32_t(d_clen); kb += 8192u) hyb_idx_jobs.push_back({0, kb});
                    if (!hyb_idx_jobs.empty()) run_mme_idx_tw16(kv_owner, ratio, d_slot, 0u, hyb.hyb_pos_dec, sc_.iw, 0u);
                    dtk1.patch_srf(0, base_cm);
                    DirectPlan* fl[1] = {&dtk1};
                    rt_.flush_patches(fl);
                    dtk1.run();
                }
            }

            // (B) PF Indexer -> sc_.c_idxs[UT-128..UT-1] (streaming 64K segments up to 1M!)
            // On T=128 (pf_base_tok == 0), ptk is 8-wave opt_masked so Decode waves 0..N_dec_waves-1 are NEVER touched!
            const bool ptk_wave_masked = (pf_base_tok == 0u);
            auto run_ptk = [&](DirectPlan& ptk, uint32_t srf0, uint64_t mask) {
                if (ptk_wave_masked && mask == 0ull) return;
                ptk.set_opt_mask(ptk_wave_masked ? mask : ~0ull);
                ptk.patch_srf(0, srf0);
                DirectPlan* fl[1] = {&ptk};
                rt_.flush_patches(fl);
                ptk.run();
            };
            if (has_pf) {
                const int pf_clen = (ratio == 2) ? ((req.pf_start_off + pf_n) >> 1) : (req.pf_start_off + pf_n);
                const bool pf_stream = (base_cm != 2u) &&
                    ((pf_clen > 65536) || (sc_.idx_stream_cap && pf_clen > int(sc_.idx_scores_stride)));
                const uint64_t pos_pf_w = hyb.hyb_pos_pf + uint64_t(pf_base_tok) * 4ull;
                const uint64_t iw_pf_w  = sc_.iw + uint64_t(pf_base_tok) * kIdxHeads * 4ull;
                const int first_pf_loc = int(kWinSize) - pf_n;
                const int first_w = first_pf_loc / 16;
                const uint64_t ptk_mask = ptk_wave_masked ? (((~0ull) << first_w) & 0xffull) : ~0ull;
                auto& ptk = *hyb.idx_topk_pf[ri];

                if (pf_clen <= kIdxTopK) {
                    run_ptk(ptk, base_cm, ptk_mask);
                } else if (base_cm == 2u) {
                    if (req.pf_start_off + 1 <= 16384) {
                        hyb_idx_jobs.clear();
                        for (int w = first_w; w < 8; ++w) {
                            const int w_lo_j = std::max(0, w * 16 - first_pf_loc);
                            const int w_hi_j = std::min(pf_n, (w + 1) * 16 - first_pf_loc);
                            if (req.pf_start_off + w_lo_j + 1 > 16384) break;
                            const uint32_t lim = std::min<uint32_t>(16384u, uint32_t(req.pf_start_off + w_hi_j));
                            for (uint32_t kb = 0u; kb < lim; kb += 8192u) hyb_idx_jobs.push_back({w * 16, kb});
                        }
                        if (!hyb_idx_jobs.empty()) run_mme_idx_tw16(kv_owner, ratio, pf_slot, 0u, pos_pf_w, iw_pf_w, pf_base_tok);
                    }
                    if (pf_clen > 16384) {
                        const uint64_t iq_tok_bytes = uint64_t(kIdxHeads) * kIdxDim * 2ull;
                        auto& cm8 = *hyb.idx_cand_pf;
                        cm8.patch_addr(8, sc_.cand_blocks + uint64_t(pf_base_tok) * 2048ull * 4ull);
                        cm8.patch_addr(9, sc_.cand_cnt + uint64_t(pf_base_tok) * 64ull * 4ull);
                        cm8.patch_addr(10, pos_pf_w);
                        cm8.patch_addr(11, iw_pf_w);
                        for (int t_off = (first_pf_loc & ~7); t_off < kWinSize; t_off += 8) {
                            const int j_end = std::min(pf_n, (t_off + 8) - first_pf_loc);
                            if (j_end <= 0 || req.pf_start_off + j_end <= 16384) continue;
                            cm8.patch_srf(0, uint32_t(t_off) << 8);
                            cm8.patch_srf(1, pf_sf_const);
                            for (int k = 0; k < 8; ++k) {
                                cm8.patch_addr(k, sc_.iq + uint64_t(pf_base_tok + uint32_t(t_off + k)) * iq_tok_bytes);
                            }
                            DirectPlan* fl[1] = {&cm8};
                            rt_.flush_patches(fl);
                            cm8.run();
                        }
                    }
                    run_ptk(ptk, base_cm, ptk_mask);
                } else if (pf_stream) {
                    const uint32_t n_segs = (uint32_t(pf_clen) + 65535u) >> 16;
                    for (uint32_t seg = 0u; seg < n_segs; ++seg) {
                        const uint32_t seg_lo = seg << 16;
                        const uint32_t seg_hi = std::min<uint32_t>(uint32_t(pf_clen), seg_lo + 65536u);
                        hyb_idx_jobs.clear();
                        for (int w = first_w; w < 8; ++w) {
                            const int w_hi_j = std::min(pf_n, (w + 1) * 16 - first_pf_loc);
                            const uint32_t w_clen = uint32_t((ratio == 2) ? ((req.pf_start_off + w_hi_j) >> 1)
                                                                          : (req.pf_start_off + w_hi_j));
                            const uint32_t w_hi = std::min(w_clen, seg_hi);
                            for (uint32_t kb = seg_lo; kb < w_hi; kb += 8192u) hyb_idx_jobs.push_back({w * 16, kb});
                        }
                        if (!hyb_idx_jobs.empty()) run_mme_idx_tw16(kv_owner, ratio, pf_slot, 0x100u, pos_pf_w, iw_pf_w, pf_base_tok);
                        run_ptk(ptk, base_cm | 0x200u | (seg << 16) | ((seg + 1u == n_segs) ? 0x400u : 0u), ptk_mask);
                    }
                } else {
                    hyb_idx_jobs.clear();
                    for (int w = first_w; w < 8; ++w) {
                        const int w_hi_j = std::min(pf_n, (w + 1) * 16 - first_pf_loc);
                        const uint32_t w_clen = uint32_t((ratio == 2) ? ((req.pf_start_off + w_hi_j) >> 1)
                                                                      : (req.pf_start_off + w_hi_j));
                        if (w_clen <= uint32_t(kIdxTopK)) continue;
                        for (uint32_t kb = 0u; kb < w_clen; kb += 8192u) hyb_idx_jobs.push_back({w * 16, kb});
                    }
                    if (!hyb_idx_jobs.empty()) run_mme_idx_tw16(kv_owner, ratio, pf_slot, 0u, pos_pf_w, iw_pf_w, pf_base_tok);
                    run_ptk(ptk, base_cm, ptk_mask);
                }
            } else if (!ptk_wave_masked) {
                // Idle PF rank on 8c T=256 (pf_base_tok==128): clear PF c_idxs rows [128..255] to -1.
                // On T=128 (pf_base_tok==0), skip completely (ptk_mask==0) so Decode c_idxs stay intact!
                run_ptk(*hyb.idx_topk_pf[ri], base_cm, ~0ull);
            }

            // (C) Host-KV remap of sc_.c_idxs for Decode slots AND (when !pf_in_stage) PF slot
            if (host_kv_.enabled()) {
                int slot_dec[kMaxVerifyTokens];
                for (int b = 0; b < req.B_local; ++b) {
                    const int sl = (req.dec_active_mask && !req.dec_active_mask[b]) ? -1 : (req.dec_slot_base + b);
                    for (int k = 0; k < k_ver; ++k) slot_dec[b * k_ver + k] = sl;
                }
                host_kv_.sync_and_remap_c_idxs_fence63(rt_, syn_st_, kv_, kv_owner, slot_dec, T_act,
                                                       sc_.c_idxs, l, ing_c_dec);
                if (has_pf && !pf_in_stage) {
                    int slot_pf_arr[kWinSize];
                    for (int j = 0; j < pf_n; ++j) slot_pf_arr[j] = pf_slot;
                    const uint64_t pf_ci_addr = sc_.c_idxs + uint64_t(pf_row0) * kIdxTopK * 4ull;
                    host_kv_.sync_and_remap_c_idxs_fence63(rt_, syn_st_, kv_, kv_owner, slot_pf_arr, pf_n,
                                                           pf_ci_addr, l, 0u);
                }
                rt_.drain_fence63_sync();
                host_kv_.mark_fence63_drained();
            }
        }

        // Attention (SWA on L0..L1, R2 on L2..L19, R1 on L20..L39; 1 or 2 halves x 8 waves)
        for (int h = 0; h < n_halves; ++h) {
            DirectPlan* att_pl = (ratio == 0) ? hyb.attn_swa[h].get()
                                              : ((ratio == 2) ? hyb.attn_r2[h].get() : hyb.attn_r1[h].get());
            att_pl->patch_addr(0, kv_.win_kv_addr[l]);
            att_pl->patch_addr(2, la.attn_sink);
            if (kv_.compact_win) att_pl->patch_addr(4, kv_.win_kv_sc_addr[l]);
            if (ratio > 0) {
                att_pl->patch_addr(1, kv_.cmp_kv_addr[kv_owner]);
                att_pl->patch_addr(3, kv_.cmp_kv_sc_addr[kv_owner]);
                if (kv_.has_prefill_stage()) {
                    att_pl->patch_addr(5, kv_.win_addr(l, pf_slot));
                    if (kv_.compact_win) att_pl->patch_addr(6, kv_.win_sc_addr(l, pf_slot));
                    att_pl->patch_addr(7, kv_.stage_cmp_addr(kv_owner));
                    att_pl->patch_addr(8, kv_.stage_cmp_sc_addr(kv_owner));
                }
            }
            uint64_t att_opt = 0ull;
            for (int w = 0; w < 8; ++w) {
                const int global_w = h * 8 + w;
                const bool is_dec_w = (global_w < N_dec_waves);
                if (is_dec_w) {
                    att_pl->patch_srf(w, pack_slot_fold(k_ver, req.dec_slot_base, global_w * 16));
                    att_opt |= (1ull << w);
                } else {
                    att_pl->patch_srf(w, pf_sf_const);
                    att_opt |= (pf_in_stage && ratio > 0) ? (1ull << (8 + w)) : (1ull << w);
                }
            }
            if (ratio > 0 && kv_.has_prefill_stage()) att_pl->set_opt_mask(att_opt);
            if (ratio == 1) {
                const uint32_t pf_w_min = (has_pf && l >= 21 && req.pf_replay_min_pos > 0)
                                              ? uint32_t(req.pf_replay_min_pos)
                                              : 0u;
                const uint32_t pf_ws_packed = uint32_t(kWinSize) | (pf_w_min << 10);
                if (T == kWinCap) {
                    if (h == 1) att_pl->patch_srf(8, pf_ws_packed);
                } else {
                    for (int w = 0; w < 8; ++w) {
                        att_pl->patch_srf(8 + w, (w < N_dec_waves) ? uint32_t(kWinSize) : pf_ws_packed);
                    }
                }
            }
            pre_chain.push_back(att_pl);
            flush_list.push_back(att_pl);
        }

        // Post-Attn (reuse pf.post_attn + [TP4 AG/AR + pf.post_attn_b])
        {
            auto& pa = *pf.post_attn;
            const int g_loc = tp4_woa_grps();
            for (int gr = 0; gr < g_loc; ++gr) pa.patch_addr(gr, bf16_woa_addr_[l] + uint64_t(gr) * kWoaGrpW);
            pa.patch_addr(8, bf16_wob_addr_[l]);
            if (!use_tp4_dense_) {
                pa.patch_addr(9, use_mme_hcmix ? bf16_hc_ffn_fn_[l] : la.hc_ffn_fn);
                pa.patch_addr(10, la.hc_ffn_scale);
                pa.patch_addr(11, la.hc_ffn_base);
                pa.patch_addr(12, la.ffn_norm);
            }
            if (use_hbm_fp8_dense_) {
                pa.patch_addr(13, f8_woa_scale_addr_[l]);
                pa.patch_addr(14, f8_wob_scale_addr_[l]);
            }
            pre_chain.push_back(&pa);
            flush_list.push_back(&pa);
        }

        DirectPlan* post_pl = pf.post_moe_for(db);
        if (use_dp) {
            pf.shared_up[db]->patch_addr(0, bf16_sh13_addr_[l]);
            if (use_fp8_shared_expert_) pf.shared_up[db]->patch_addr(1, f8_sh13_scale_addr_[l]);
            if (use_fp8_sh2_) {
                pf.post_moe_db[db]->patch_addr(0, f8_sh2_scale_addr_[l]);
                flush_list.push_back(pf.post_moe_db[db].get());
            }
            pf.shared_dn[db]->patch_addr(0, bf16_sh2_addr_[l]);
            flush_list.push_back(pf.shared_up[db].get());
            flush_list.push_back(pf.shared_dn[db].get());

            DirectPlan* route_dp_pl = nullptr;
            DirectPlan* pre_ag_pl = pf.moe_pre_ag.get();
            if (pf.use_flat_moe && pf.use_fp8_ag) {
                pre_ag_pl->patch_addr(0, la.gate_w);
                pre_ag_pl->patch_addr(1, la.gate_bias);
                flush_list.push_back(pre_ag_pl);
                pre_chain.push_back(pre_ag_pl);
                route_dp_pl = pf.moe_route_pkt_dp.get();
                if (ep4_eplb_active_) {
                    route_dp_pl->patch_addr(0, eplb_lut_addr(l));
                    flush_list.push_back(route_dp_pl);
                }
            } else {
                route_dp_pl = pf.use_flat_moe ? pf.moe_route_dp.get() : pf.moe_prep_dp.get();
                route_dp_pl->patch_addr(0, la.gate_w);
                route_dp_pl->patch_addr(1, la.gate_bias);
                if (ep4_eplb_active_) route_dp_pl->patch_addr(2, eplb_lut_addr(l));
                flush_list.push_back(route_dp_pl);
            }
            rt_.flush_patches(flush_list);
            flush_list.clear();

            auto emit_ag = [&]() {
                // Safe epoch RTR elision: every layer separates x_glob AG by an all-to-all
                // reduce_scatter after compute completion (seq_rs), proving x_glob is dead on all ranks.
                CommStreamDesc ag_desc{};
                ag_desc.allow_rtr_elision = true;
                if (pf.use_fp8_ag) {
                    (void)comm_->all_gather_async(sc_.act_f8, sc_.x_glob, size_t(T) * 2688u, hcclBfloat16, ag_desc);
                } else {
                    (void)comm_->all_gather_async(sc_.x_norm, sc_.x_glob, size_t(T) * kDim, hcclBfloat16, ag_desc);
                }
            };
            if (use_t2) {
                const uint64_t seq_ag = rt_.submit_chain_signal_hcl(pre_chain, /*also_fence63=*/true, /*also_host=*/false);
                pre_chain.clear();
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_ag);
                emit_ag();
                const auto ev_ag = comm_->record_long_so();
                DirectPlan* r_arr[1] = {route_dp_pl};
                rt_.submit_overlap_chain_after_hcl(pf.shared_up[db].get(), uint32_t(ev_ag.long_so_index),
                                                   ev_ag.target_value, r_arr, /*signal_host=*/true);
                rt_.wait_host_credits(1);
            } else {
                rt_.run_chain(pre_chain);
                pre_chain.clear();
                emit_ag();
                pf.shared_up[db]->run();
                comm_->synchronize();
                route_dp_pl->run();
            }

            DirectPlan* moe_plans[14];
            int n_moe_plans = 0;
            if (pf.use_flat_moe) build_hyb_flat_moe(l, /*is_dp=*/true, moe_plans, n_moe_plans);
            else                 moe_plans[n_moe_plans++] = dispatch_hyb_dyn_moe(l, /*is_dp=*/true);

            const bool is_last = (l == max_layers - 1);
            if (use_t2) {
                const uint64_t seq_rs = rt_.submit_chain_signal_hcl(
                    std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)),
                    /*also_fence63=*/true, /*also_host=*/false);
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_rs);
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T) * kDim, moe_ar_dt, hcclSum);
                const auto ev_rs = comm_->record_long_so();
                rt_.submit_overlap_then_join_hcl(*pf.shared_dn[db], uint32_t(ev_rs.long_so_index), ev_rs.target_value,
                                                 *post_pl, /*signal_host=*/is_last, nullptr, /*also_fence63=*/!is_last);
                if (is_last) rt_.wait_host_credits(1);
            } else {
                rt_.run_chain(std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)));
                comm_->reduce_scatter(sc_.y_moe_glob, sc_.y_moe_sum, size_t(T) * kDim, moe_ar_dt, hcclSum);
                pf.shared_dn[db]->run();
                comm_->synchronize();
                post_pl->run();
            }
        } else if (use_tp4_dense_ && comm_) {
            auto& pab = *pf.post_attn_b;
            pab.patch_addr(0, use_mme_hcmix ? bf16_hc_ffn_fn_[l] : la.hc_ffn_fn);
            pab.patch_addr(1, la.hc_ffn_scale);
            pab.patch_addr(2, la.hc_ffn_base);
            pab.patch_addr(3, la.ffn_norm);
            flush_list.push_back(&pab);

            DirectPlan* route_c1_pl = pf.use_flat_moe ? pf.moe_route_c1.get() : pf.moe_prep_c1.get();
            route_c1_pl->patch_addr(0, la.gate_w);
            route_c1_pl->patch_addr(1, la.gate_bias);
            if (ep4_eplb_active_) route_c1_pl->patch_addr(2, eplb_lut_addr(l));
            flush_list.push_back(route_c1_pl);

            pf.shared[db]->patch_addr(0, bf16_sh13_addr_[l]);
            if (use_fp8_shared_expert_) {
                pf.shared[db]->patch_addr(1, f8_sh13_scale_addr_[l]);
                pf.shared[db]->patch_addr(2, bf16_sh2_addr_[l]);
                if (use_fp8_sh2_) {
                    pf.add_sh_to_moe[db]->patch_addr(0, f8_sh2_scale_addr_[l]);
                    flush_list.push_back(pf.add_sh_to_moe[db].get());
                }
            } else {
                pf.shared[db]->patch_addr(1, bf16_sh2_addr_[l]);
            }
            flush_list.push_back(pf.shared[db].get());
            rt_.flush_patches(flush_list);
            flush_list.clear();

            const bool pf_tp4_ag = use_tp4_dense_ && !is_dp2_tp4() && tp4_use_ag(T);
            if (use_t2 && use_t2_tp) {
                const uint64_t seq_att = rt_.submit_chain_signal_hcl(pre_chain, /*also_fence63=*/false, /*also_host=*/false);
                pre_chain.clear();
                tpc->wait_long_so(rt_.hcl_out_long_so(), seq_att);
                if (pf_tp4_ag) tpc->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T) * kDim, hcclBfloat16);
                else           tpc->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T) * kDim, hcclBfloat16, hcclSum);
                const auto ev_att = tpc->record_long_so();
                DirectPlan* post_att_chain[2] = {&pab, route_c1_pl};
                rt_.submit_overlap_chain_after_hcl(nullptr, uint32_t(ev_att.long_so_index), ev_att.target_value,
                                                    post_att_chain, /*signal_host=*/true);
                rt_.wait_host_credits(1);
            } else {
                rt_.run_chain(pre_chain);
                pre_chain.clear();
                if (pf_tp4_ag) tpc->all_gather(sc_.attn_out_part, sc_.attn_out, size_t(T) * kDim, hcclBfloat16);
                else           tpc->all_reduce(sc_.attn_out_part, sc_.attn_out, size_t(T) * kDim, hcclBfloat16, hcclSum);
                tpc->synchronize();
                pab.run();
                route_c1_pl->run();
            }

            DirectPlan* moe_plans[14];
            int n_moe_plans = 0;
            if (pf.use_flat_moe) build_hyb_flat_moe(l, /*is_dp=*/false, moe_plans, n_moe_plans);
            else                 moe_plans[n_moe_plans++] = dispatch_hyb_dyn_moe(l, /*is_dp=*/false);
            moe_plans[n_moe_plans++] = pf.shared[db].get();
            moe_plans[n_moe_plans++] = pf.add_sh_to_moe[db].get();

            const bool is_last = (l == max_layers - 1);
            if (use_t2) {
                const uint64_t seq_m = rt_.submit_chain_signal_hcl(
                    std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)),
                    /*also_fence63=*/false, /*also_host=*/false);
                comm_->wait_long_so(rt_.hcl_out_long_so(), seq_m);
                if (pf_tp4_ag) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(T) * kDim, hcclBfloat16);
                else           comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T) * kDim, moe_ar_dt, hcclSum);
                const auto ev_m = comm_->record_long_so();
                rt_.submit_plan_after_hcl(uint32_t(ev_m.long_so_index), ev_m.target_value,
                                          *post_pl, /*signal_host=*/is_last, nullptr, /*also_fence63=*/!is_last);
                if (is_last) rt_.wait_host_credits(1);
            } else {
                rt_.run_chain(std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)));
                if (pf_tp4_ag) comm_->all_gather(sc_.y_moe_part, sc_.y_moe_ag, size_t(T) * kDim, hcclBfloat16);
                else           comm_->all_reduce(sc_.y_moe_part, sc_.y_moe_sum, size_t(T) * kDim, moe_ar_dt, hcclSum);
                comm_->synchronize();
                post_pl->run();
            }
        } else {
            // Single-card local fallback
            pf.shared[db]->patch_addr(0, bf16_sh13_addr_[l]);
            if (use_fp8_shared_expert_) {
                pf.shared[db]->patch_addr(1, f8_sh13_scale_addr_[l]);
                pf.shared[db]->patch_addr(2, bf16_sh2_addr_[l]);
                if (use_fp8_sh2_) {
                    pf.post_moe_db[db]->patch_addr(0, f8_sh2_scale_addr_[l]);
                    flush_list.push_back(pf.post_moe_db[db].get());
                }
            } else {
                pf.shared[db]->patch_addr(1, bf16_sh2_addr_[l]);
            }
            DirectPlan* route_c1_pl = pf.use_flat_moe ? pf.moe_route_c1.get() : pf.moe_prep_c1.get();
            route_c1_pl->patch_addr(0, la.gate_w);
            route_c1_pl->patch_addr(1, la.gate_bias);
            pre_chain.push_back(route_c1_pl);
            flush_list.push_back(pf.shared[db].get());
            flush_list.push_back(route_c1_pl);
            rt_.flush_patches(flush_list);
            flush_list.clear();
            rt_.run_chain(pre_chain);
            pre_chain.clear();

            DirectPlan* moe_plans[14];
            int n_moe_plans = 0;
            if (pf.use_flat_moe) build_hyb_flat_moe(l, /*is_dp=*/false, moe_plans, n_moe_plans);
            else                 moe_plans[n_moe_plans++] = dispatch_hyb_dyn_moe(l, /*is_dp=*/false);
            moe_plans[n_moe_plans++] = pf.shared[db].get();
            moe_plans[n_moe_plans++] = post_pl;
            rt_.run_chain(std::span<DirectPlan* const>(moe_plans, size_t(n_moe_plans)));
        }
    }

    // Update PF slot's committed kv_seq_len immediately
    if (has_pf) {
        set_slot_kv_seq_len(pf_slot, req.pf_start_off + pf_n);
    }

    // 5. Native YOCO shrink (max_layers==21 -> L21..L39 + verify_head) OR direct verify_head (max_layers==40)!
    return dspark_verify_batch_from_layer(max_layers, req.dec_toks, req.dec_start_pos, req.B_local,
                                          req.dec_active_mask, req.dec_verify_lens, req.dec_slot_base,
                                          req.gather_sparse_topk, k_ver);
}

Dsv41StepResult Dsv41Engine::dspark_hybrid_finalize_pf_head(int pf_slot, int t_budget, bool copy_logits) {
    const int hi = (t_budget == kWinCap) ? 1 : 0;
    Prefill128Plans& pf = (hi == 1) ? pf256_ : pf128_;
    if (!pf.built || !pf.head) {
        throw std::runtime_error("dsv41: dspark_hybrid_finalize_pf_head called without built pf.head");
    }
    Dsv41StepResult res;
    const double t0 = now_ms();
    if (dfly2_enabled_) {
        pf.head->patch_srf(0, uint32_t(pf_slot));
        DirectPlan* fl[1] = {pf.head.get()};
        rt_.flush_patches(fl);
    }
    // Right-aligned PF places the final PF token at row (t_budget - 1), which pf.head reads directly!
    pf.head->run();

    EpCommunicator* const tpc = tp_comm_eff();
    if (use_tp4_dense_ && tpc) {
        if (copy_logits) {
            gather_tp4_logits(0, 1);
            res.logits.resize(kVocab);
            rt_.pdma_d2h_sync(sc_.tp4_logits_full, res.logits.data(), uint32_t(size_t(kVocab) * 4u));
            int32_t best_i = 0;
            float best_v = res.logits[0];
            for (int i = 1; i < kVocab; ++i) {
                if (res.logits[size_t(i)] > best_v) {
                    best_v = res.logits[size_t(i)];
                    best_i = i;
                }
            }
            res.next_token = best_i;
        } else {
            tpc->all_gather(sc_.tp4_ag_part, sc_.tp4_ag_recv, 64u, hcclFloat32);
            tpc->synchronize();
            float ag[4 * 64];
            rt_.pdma_d2h_sync(sc_.tp4_ag_recv, ag, sizeof(ag));
            float best_v = -1.0e30f;
            int32_t best_i = 0;
            for (int r = 0; r < tp_size_; ++r) {
                const float v = ag[r * 64 + 0];
                int32_t idx = 0;
                std::memcpy(&idx, &ag[r * 64 + 1], sizeof(int32_t));
                if (v > best_v || (v == best_v && idx < best_i)) {
                    best_v = v;
                    best_i = idx;
                }
            }
            res.next_token = best_i;
        }
    } else {
        float mv[24 * 64];
        int32_t mi[24 * 64];
        DirectRuntime::PdmaD2H d2hs[2] = {
            {sc_.argmax_val, mv, uint32_t(sizeof(mv))},
            {sc_.argmax_idx, mi, uint32_t(sizeof(mi))},
        };
        rt_.pdma_d2h_scatter_sync(d2hs);
        float best_v = -1.0e30f;
        int32_t best_i = 0;
        for (int p = 0; p < 24; ++p) {
            const float v = mv[p * 64];
            const int32_t idx = mi[p * 64];
            if (v > best_v || (v == best_v && idx < best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
        res.next_token = best_i;
        if (copy_logits) {
            res.logits.resize(kVocab);
            rt_.pdma_d2h_sync(sc_.logits, res.logits.data(), uint32_t(size_t(kVocab) * 4u));
        }
    }
    res.step_ms = now_ms() - t0;
    return res;
}

void Dsv41Engine::dspark_hybrid_seed_prefill_context(int pf_slot, int t_budget, int pf_n_tokens, int pf_start_off,
                                                     bool release_stage) {
    if (!dspark_enabled_ || pf_n_tokens <= 0 || pf_slot < 0) return;
    const int tail = std::min(pf_n_tokens, kWinCap);
    const int t_off = t_budget - tail;
    const int32_t pos_tail = int32_t(pf_start_off + pf_n_tokens - tail);
    rt_.pdma_h2d_sync(&pos_tail, sc_.pos_tail_buf, 4u);
    dspark_seed_prefill_context_range(pf_slot, t_off, tail);
    // Release PrefillStage back to Decode only when final YOCO tail completes!
    if (release_stage && host_kv_.enabled() && host_kv_.stage_owner_slot() == pf_slot) {
        host_kv_.ensure_slot_region(rt_, syn_st_, kv_, pf_slot, KvHbmRegion::Decode);
    }
}

}  // namespace g2m
