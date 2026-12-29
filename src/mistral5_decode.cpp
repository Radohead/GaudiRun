// SPDX-License-Identifier: Apache-2.0
// Layer 3: Mistral 5 Nano Pure Direct-SCAL Engine.
#include "mistral5_internal.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace g2m {
using namespace m5_detail;

namespace {
uint64_t splitmix64_dec(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
}  // namespace

M5CachedDecodeChain& Mistral5Engine::ensure_decode_chain(uint32_t T) {
    const uint32_t bi = decode_bucket_idx(T);
    ScopedM5PlanPin pin(this, grp_bit_idx(kGrpDecode0 + bi));
    if (!decode_chains_[bi]) {
        decode_chains_[bi] = build_decode_chain(T, 1u);
    } else if (!decode_chains_[bi]->gdp_decode_ready) {
        populate_gdp_post_plans(*decode_chains_[bi], 1u);
    }
    return *decode_chains_[bi];
}

M5CachedDecodeChain& Mistral5Engine::ensure_verify_chain(uint32_t B, uint32_t k_steps) {
    if (k_steps != 2u && k_steps != 4u) {
        throw std::invalid_argument("mistral5: unsupported verify k_steps (expected 2 or 4)");
    }
    const uint32_t T = B * k_steps;
    auto table_ready = [k_steps](const M5CachedDecodeChain& c) {
        return (k_steps == 4u) ? c.gdp_verify_ready : c.gdp_verify_k2_ready;
    };
    if (T == 2u || T == 4u || T == 8u) {
        const uint32_t bi = decode_bucket_idx(T);
        ScopedM5PlanPin pin(this, grp_bit_idx(kGrpDecode0 + bi));
        if (!decode_chains_[bi]) {
            decode_chains_[bi] = build_decode_chain(T, k_steps);
        } else if (!table_ready(*decode_chains_[bi])) {
            populate_gdp_post_plans(*decode_chains_[bi], k_steps);
        }
        return *decode_chains_[bi];
    }
    if (T == 16u || T == 20u) {
        ScopedM5PlanPin pin(this, grp_bit(kGrpVerifyLarge));
        if (!verify_large_chain_ || verify_large_chain_->T != T) {
            verify_large_chain_.reset();
            verify_large_chain_ = build_decode_chain(T, k_steps);
        } else if (!table_ready(*verify_large_chain_)) {
            populate_gdp_post_plans(*verify_large_chain_, k_steps);
        }
        return *verify_large_chain_;
    }
    throw std::invalid_argument("mistral5: unsupported verify shape B=" + std::to_string(B) +
                                " k=" + std::to_string(k_steps));
}

void Mistral5Engine::populate_gdp_post_plans(M5CachedDecodeChain& cc, uint32_t k_steps) {
    if (k_steps != 1u && k_steps != 2u && k_steps != 4u) {
        throw std::invalid_argument("mistral5: unsupported k_steps (expected 1, 2, or 4)");
    }
    const uint32_t T = cc.T;
    if (T % k_steps != 0u) {
        throw std::invalid_argument("mistral5: T must be divisible by k_steps");
    }
    const uint32_t B_gdp = T / k_steps;
    const uint32_t num_sb = num_state_banks();
    const uint32_t H = cfg_.hidden;
    const uint32_t S3 = cfg_.streams_width();
    const uint32_t gh_loc = gdp_heads_loc();
    const uint32_t gconv_loc = gdp_conv_dim_loc();
    const uint32_t gqkvg_loc = gdp_qkvg_loc();
    const uint32_t gout_loc = gdp_out_dim_loc();
    const uint32_t mi_loc = moe_inter_loc();
    const uint32_t J = cfg_.topk;
    const uint32_t ks = (T <= 4u) ? ((tp_world_ == 1) ? 4u : 2u) : 1u;
    const bool is_tp = (tp_world_ > 1);
    const bool inplace_ag = is_tp && (T <= 8u);
    const uint32_t s_eps[1] = {f32_bits(cfg_.rms_norm_eps)};
    const uint32_t s_mf[1] = {f32_bits(cfg_.max_forget)};
    const uint32_t s_cv_params[1] = {k_steps};
    const uint32_t r_splits = (B_gdp * gh_loc <= 6u) ? 4u : ((B_gdp * gh_loc <= 12u) ? 2u : 1u);
    const uint32_t s_rc_params[2] = {k_steps, r_splits};

    auto make_plan = [&](const std::string& tag) {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        pl->set_tpc_merge(true);
        pl->set_tpc_lean(true);
        pl->set_mme_merge(true);
        if (rt_->device_tick_enabled()) pl->set_prof_tag(tag);
        return pl;
    };
    auto emit_mme_tiled = [&](PlanBuilder& pb, auto&& tmpl_for_sub, uint32_t m_tot,
                              uint32_t K, uint32_t N, uint64_t a_addr, uint64_t b_addr,
                              uint64_t c_addr, uint32_t out_elem_bytes,
                              SobHandle w_sob, SobHandle s_sob, uint32_t a_elem_bytes = 2u) {
        if (m_tot <= 8u) {
            pb.mme(require_mme(tmpl_for_sub(m_tot)), a_addr, b_addr, c_addr, w_sob, s_sob);
            return;
        }
        const std::string t32 = tmpl_for_sub(32u);
        if (m_tot <= 32u && mme_.find(t32) != mme_.end()) {
            pb.mme(require_mme(t32), a_addr, b_addr, c_addr, w_sob, s_sob);
            return;
        }
        uint32_t subs[3] = {0u, 0u, 0u};
        uint32_t n_sub = 0u;
        if (m_tot == 16u) {
            subs[0] = 8u; subs[1] = 8u; n_sub = 2u;
        } else if (m_tot == 20u) {
            subs[0] = 8u; subs[1] = 8u; subs[2] = 4u; n_sub = 3u;
        } else {
            throw std::invalid_argument("mistral5: unsupported tiled MME m_tot=" + std::to_string(m_tot));
        }
        uint32_t off = 0u;
        SobHandle cur_w = w_sob;
        for (uint32_t si = 0; si < n_sub; ++si) {
            const uint32_t sub = subs[si];
            const SobHandle cur_s = (si + 1u == n_sub) ? s_sob : pb.alloc_sob();
            pb.mme(require_mme(tmpl_for_sub(sub)),
                   a_addr + uint64_t(off) * uint64_t(K) * uint64_t(a_elem_bytes),
                   b_addr,
                   c_addr + uint64_t(off) * uint64_t(N) * uint64_t(out_elem_bytes),
                   cur_w, cur_s);
            cur_w = cur_s;
            off += sub;
        }
    };
    auto mme_sh = [&](const char* op) {
        return [this, op](uint32_t sub) { return m5_mme_sharded(tp_world_, sub, op); };
    };

    auto& dst = (k_steps == 4u) ? cc.gdp_verify_post_plans
                                : ((k_steps == 2u) ? cc.gdp_verify_k2_post_plans : cc.post_mix_plans);
    dst.resize(cfg_.blocks);
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        if (cfg_.mixer_types[b] != M5MixerKind::GDP || dst[b]) continue;
        const auto& w = bw_[b];
        const uint64_t s_in = cc.block_s_in[b];
        const uint64_t s_mid = cc.block_s_mid[b];
        const uint32_t gi = uint32_t(gdp_idx_[b]);
        const uint64_t c_pool = conv_pool_layer_addr(gi);
        const uint64_t s_pool = ssm_pool_layer_addr(gi);

        const std::string tag = (k_steps == 4u) ? "_gdp_ver_post"
                                                : ((k_steps == 2u) ? "_gdp_ver2_post" : "_gdp_post");
        auto pl = make_plan("m5_b" + std::to_string(b) + tag);
        PlanBuilder pb_g(*pl);
        const auto s_cv = pb_g.alloc_sob();
        {
            DirectTpcTensor tc[9] = {
                tpc_tensor_2d(sc_.qkvg, DType::BF16, gqkvg_loc, T),
                tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
                tpc_tensor_1d(w.gdp_wqkvg_sc, DType::BF16, gqkvg_loc),
                tpc_tensor_3d(c_pool, DType::BF16, gconv_loc, 3u, num_sb),
                tpc_tensor_2d(w.gdp_conv, DType::BF16, gconv_loc, 4u),
                tpc_tensor_1d(sc_.gdp_in_sb, DType::I32, T),
                tpc_tensor_1d(sc_.gdp_out_sb, DType::I32, T),
                tpc_tensor_2d(sc_.qkv_c, DType::BF16, gconv_loc, T),
                tpc_tensor_3d(c_pool, DType::BF16, gconv_loc, 3u, num_sb),
            };
            const uint32_t g_cv = B_gdp * (gconv_loc / 128u);
            pb_g.tpc(k_.gdp_conv_batch_f8s, tc, s_cv_params, {g_cv, 1, 1, 1, 1}, 0, std::min(g_cv, 24u), SobHandle{}, s_cv);
        }
        const auto s_rc = pb_g.alloc_sob();
        {
            DirectTpcTensor tr[9] = {
                tpc_tensor_4d(s_pool, DType::F32, 128u, 64u, gh_loc, num_sb),
                tpc_tensor_2d(sc_.qkv_c, DType::BF16, gconv_loc, T),
                tpc_tensor_2d(sc_.db, DType::BF16, 128u, T),
                tpc_tensor_1d(w.gdp_a_log, DType::F32, gh_loc),
                tpc_tensor_1d(w.gdp_dt_bias, DType::F32, gh_loc),
                tpc_tensor_1d(sc_.gdp_in_sb, DType::I32, T),
                tpc_tensor_1d(sc_.gdp_out_sb, DType::I32, T),
                tpc_tensor_4d(s_pool, DType::F32, 128u, 64u, gh_loc, num_sb),
                tpc_tensor_3d(sc_.y_gdp, DType::F32, 64u, gh_loc, T),
            };
            const uint32_t g_rc = B_gdp * gh_loc * r_splits;
            pb_g.tpc(k_.gdp_recur_multi, tr, s_rc_params, {g_rc, 1, 1, 1, 1}, 0, std::min(g_rc, 24u), s_cv, s_rc);
        }
        const auto s_on = pb_g.alloc_sob();
        {
            DirectTpcTensor to[6] = {
                tpc_tensor_3d(sc_.y_gdp, DType::F32, 64u, gh_loc, T),
                tpc_tensor_2d(sc_.qkvg, DType::BF16, gqkvg_loc, T),
                tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
                tpc_tensor_1d(w.gdp_wqkvg_sc, DType::BF16, gqkvg_loc),
                tpc_tensor_1d(w.gdp_o_norm, DType::BF16, gout_loc),
                tpc_tensor_2d(sc_.og_gdp, DType::BF16, gout_loc, T),
            };
            pb_g.tpc(k_.gdp_onorm_f8s, to, s_eps, {gout_loc / 128u, T, 1, 1, 1}, 0, std::min(gout_loc / 128u, 12u), s_rc, s_on);
        }
        const bool is_moe_post = (!is_tp) && (cfg_.ffn_types[b] == M5FfnKind::MoE);
        if (is_tp) {
            const uint64_t mix_wo_dst =
                inplace_ag ? (cc.mix_ag_buf[b] + uint64_t(tp_rank_) * uint64_t(T) * uint64_t(H) * 2ull) : sc_.upd_a;
            emit_mme_tiled(pb_g, mme_sh("gdp_wo"), T, gout_loc, H, sc_.og_gdp, w.gdp_wo, mix_wo_dst, 2u, s_on, SobHandle{});
        } else {
            const auto s_wo = pb_g.alloc_sob();
            emit_mme_tiled(pb_g, mme_sh("gdp_wo"), T, gout_loc, H, sc_.og_gdp, w.gdp_wo, sc_.upd_a, 2u, s_on, s_wo);
            if (is_moe_post) {
                if (T == 1u) {
                    DirectTpcTensor t[5] = {
                        tpc_tensor_3d(sc_.dec_moe_act, DType::BF16, mi_loc, J, T),
                        tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                        tpc_tensor_3d(w.moe_w2_wq, DType::U8, cfg_.moe_latent, mi_loc / 2u, cfg_.experts),
                        tpc_tensor_3d(w.moe_w2_bs, DType::U8, cfg_.moe_latent, mi_loc / 32u, cfg_.experts),
                        tpc_tensor_3d(sc_.dec_moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                    };
                    const uint32_t g_dn = (cfg_.moe_latent / 256u) * ks * J * T;
                    pb_g.tpc(k_.moe_dn_mxfp4, t, {}, {g_dn, 1, 1, 1, 1}, 0, std::min(g_dn, 24u), s_on, SobHandle{});
                } else {
                    DirectTpcTensor t_vd[6] = {
                        tpc_tensor_3d(sc_.dec_moe_act, DType::BF16, mi_loc, J, T),
                        tpc_tensor_2d(sc_.dec_moe_grp_i32, DType::I32, 512u, 4u),
                        tpc_tensor_1d(sc_.dec_moe_meta_i32, DType::I32, 64u),
                        tpc_tensor_3d(w.moe_w2_wq, DType::U8, cfg_.moe_latent, mi_loc / 2u, cfg_.experts),
                        tpc_tensor_3d(w.moe_w2_bs, DType::U8, cfg_.moe_latent, mi_loc / 32u, cfg_.experts),
                        tpc_tensor_3d(sc_.dec_moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                    };
                    pb_g.tpc(k_.moe_vdn_mxfp4, t_vd, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_on, SobHandle{});
                }
            }
            DirectTpcTensor tw[5] = {
                tpc_tensor_2d(s_in, DType::BF16, S3, T),
                tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                tpc_tensor_2d(s_mid, DType::BF16, S3, T),
            };
            pb_g.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_wo, SobHandle{}, 0xa, {}, {},
                     is_moe_post ? 2 : -1);
        }
        pl->prepare();
        dst[b] = std::move(pl);
    }
    if (k_steps == 4u) {
        cc.gdp_verify_ready = true;
    } else if (k_steps == 2u) {
        cc.gdp_verify_k2_ready = true;
    } else {
        cc.gdp_decode_ready = true;
    }
}

std::unique_ptr<M5CachedDecodeChain> Mistral5Engine::build_decode_chain(uint32_t T, uint32_t k_steps) {
    if (k_steps != 1u && k_steps != 2u && k_steps != 4u) {
        throw std::invalid_argument("mistral5: unsupported k_steps (expected 1, 2, or 4)");
    }
    if (T % k_steps != 0u) {
        throw std::invalid_argument("mistral5: T must be divisible by k_steps");
    }

    const uint32_t H = cfg_.hidden;
    const uint32_t S3 = cfg_.streams_width();
    const uint32_t V = cfg_.vocab;
    const uint32_t VH = V / 2;
    const uint32_t V_loc = vocab_loc();
    const uint32_t J = cfg_.topk;
    const uint32_t gqkvg_loc = gdp_qkvg_loc();
    const uint32_t di_loc = dense_inter_loc();
    const uint32_t mi_loc = moe_inter_loc();
    const uint32_t si_loc = shared_inter_loc();
    const uint32_t ar_moe_dim = cfg_.moe_latent + H;
    const bool is_tp = (tp_world_ > 1);
    const bool inplace_ag = is_tp && (T <= 8u);

    const uint32_t s_eps[1] = {f32_bits(cfg_.rms_norm_eps)};
    const uint32_t s_mf[1] = {f32_bits(cfg_.max_forget)};
    const uint32_t s_clamp[1] = {f32_bits(cfg_.clamp_scale)};
    const uint32_t s_routed[1] = {f32_bits(cfg_.routed_scale)};

    auto make_plan = [&](const std::string& tag) {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        pl->set_tpc_merge(true);
        pl->set_tpc_lean(true);
        pl->set_mme_merge(true);
        if (rt_->device_tick_enabled()) pl->set_prof_tag(tag);
        return pl;
    };

    auto emit_mme_tiled = [&](PlanBuilder& pb, auto&& tmpl_for_sub, uint32_t m_tot,
                              uint32_t K, uint32_t N, uint64_t a_addr, uint64_t b_addr,
                              uint64_t c_addr, uint32_t out_elem_bytes,
                              SobHandle w_sob, SobHandle s_sob, uint32_t a_elem_bytes = 2u,
                              int override_fence = -1) {
        if (m_tot <= 8u) {
            pb.mme(require_mme(tmpl_for_sub(m_tot)), a_addr, b_addr, c_addr, w_sob, s_sob, {}, 0u, override_fence);
            return;
        }
        // Prefer single t32 template when present (1x weight read, 128B-aligned even for idx_wkw N=132;
        // all trunk scratch buffers hold T=128 rows >= 32).
        const std::string t32 = tmpl_for_sub(32u);
        if (m_tot <= 32u && mme_.find(t32) != mme_.end()) {
            pb.mme(require_mme(t32), a_addr, b_addr, c_addr, w_sob, s_sob, {}, 0u, override_fence);
            return;
        }
        uint32_t subs[3] = {0u, 0u, 0u};
        uint32_t n_sub = 0u;
        if (m_tot == 16u) {
            subs[0] = 8u; subs[1] = 8u; n_sub = 2u;
        } else if (m_tot == 20u) {
            subs[0] = 8u; subs[1] = 8u; subs[2] = 4u; n_sub = 3u;
        } else {
            throw std::invalid_argument("mistral5: unsupported tiled MME m_tot=" + std::to_string(m_tot));
        }
        uint32_t off = 0u;
        SobHandle cur_w = w_sob;
        for (uint32_t si = 0; si < n_sub; ++si) {
            const uint32_t sub = subs[si];
            const SobHandle cur_s = (si + 1u == n_sub) ? s_sob : pb.alloc_sob();
            pb.mme(require_mme(tmpl_for_sub(sub)),
                   a_addr + uint64_t(off) * uint64_t(K) * uint64_t(a_elem_bytes),
                   b_addr,
                   c_addr + uint64_t(off) * uint64_t(N) * uint64_t(out_elem_bytes),
                   cur_w, cur_s, {}, 0u, override_fence);
            cur_w = cur_s;
            off += sub;
        }
    };
    auto mme_sh = [&](const char* op) {
        return [this, op](uint32_t sub) { return m5_mme_sharded(tp_world_, sub, op); };
    };
    auto mme_nm = [](const char* op) {
        return [op](uint32_t sub) { return m5_mme_name(sub, op); };
    };

    auto cc = std::make_unique<M5CachedDecodeChain>();
    cc->T = T;
    cc->block_s_in.resize(cfg_.blocks);
    cc->block_s_mid.resize(cfg_.blocks);
    cc->mix_ag_buf.resize(cfg_.blocks, 0ull);
    cc->ffn_ag_buf.resize(cfg_.blocks, 0ull);
    cc->pre_plans.resize(cfg_.blocks);
    cc->post_mix_plans.resize(cfg_.blocks);
    cc->gdp_verify_post_plans.resize(cfg_.blocks);
    cc->gdp_verify_k2_post_plans.resize(cfg_.blocks);
    cc->post_mix_ar_plans.resize(cfg_.blocks);
    cc->ffn_plans.resize(cfg_.blocks);
    cc->ffn_post_ar_plans.resize(cfg_.blocks);

    // 1. Embed -> streams_a [9216, T]
    {
        auto pl = make_plan("m5_embed");
        PlanBuilder pb(*pl);
        DirectTpcTensor t[3] = {
            tpc_tensor_2d(embed_w_, DType::BF16, H, V),
            tpc_tensor_1d(sc_.tok_ids, DType::I32, T),
            tpc_tensor_2d(sc_.streams_a, DType::BF16, S3, T),
        };
        pb.tpc(k_.embed_wide, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
        pl->prepare();
        cc->embed = std::move(pl);
    }

    uint64_t cur_streams = sc_.streams_a;
    uint64_t alt_streams = sc_.streams_b;
    const uint32_t ks = (T <= 4u) ? ((tp_world_ == 1) ? 4u : 2u) : 1u;

    uint32_t ag_parity = 0u;
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        const auto& w = bw_[b];
        const uint64_t s_in = cur_streams;
        const uint64_t s_mid = alt_streams;
        cc->block_s_in[b] = s_in;
        cc->block_s_mid[b] = s_mid;

        // Zero-RTR ping-pong AllGather buffers: alternating ag_buf / ag_buf_alt per collective
        // lets the next segment's AG overlap the previous segment's post-AR consumer.
        const uint64_t mix_ag = is_tp ? ((ag_parity == 0u) ? sc_.ag_buf : sc_.ag_buf_alt) : 0ull;
        if (is_tp) ag_parity ^= 1u;
        cc->mix_ag_buf[b] = mix_ag;
        const bool has_ffn = (cfg_.ffn_types[b] != M5FfnKind::None);
        const uint64_t ffn_ag = (is_tp && has_ffn) ? ((ag_parity == 0u) ? sc_.ag_buf : sc_.ag_buf_alt) : 0ull;
        if (is_tp && has_ffn) ag_parity ^= 1u;
        cc->ffn_ag_buf[b] = ffn_ag;

        // In-place (Zero-RTR) AG only for T<=8: emit_mme_tiled would use the t32 MME template
        // (32 output rows) for T=16/20 and overflow the per-rank ag_buf slice.
        const uint64_t mix_wo_dst =
            inplace_ag ? (mix_ag + uint64_t(tp_rank_) * uint64_t(T) * uint64_t(H) * 2ull) : sc_.upd_a;
        const uint64_t dense_w2_dst =
            inplace_ag ? (ffn_ag + uint64_t(tp_rank_) * uint64_t(T) * uint64_t(H) * 2ull) : sc_.upd_a;
        const uint64_t moe_pack_dst =
            inplace_ag ? (ffn_ag + uint64_t(tp_rank_) * uint64_t(T) * uint64_t(ar_moe_dim) * 2ull) : sc_.ar_send;

        // Pre-mixer plan: when is_tp and previous block had an FFN, fuse ffn_post_ar[b-1] into
        // the start of pre_plans[b] (-39 DirectPlans & -39 inter-plan barriers per chain, +0 B HBM).
        {
            auto pl = make_plan("m5_b" + std::to_string(b) +
                                (cfg_.mixer_types[b] == M5MixerKind::GDP ? "_gdp_pre" : "_mqa_pre"));
            PlanBuilder pb(*pl);
            SobHandle s_prev_ar{};
            if (is_tp && b > 0u && cfg_.ffn_types[b - 1u] != M5FfnKind::None) {
                const auto& wp = bw_[b - 1u];
                const uint64_t prev_ag = cc->ffn_ag_buf[b - 1u];
                const uint64_t prev_s_mid = cc->block_s_mid[b - 1u];
                s_prev_ar = pb.alloc_sob();
                if (cfg_.ffn_types[b - 1u] == M5FfnKind::Dense) {
                    DirectTpcTensor tw[5] = {
                        tpc_tensor_3d(prev_ag, DType::BF16, H, T, uint32_t(tp_world_)),
                        tpc_tensor_2d(prev_s_mid, DType::BF16, S3, T),
                        tpc_tensor_1d(wp.ffn_write_logit, DType::F32, 3),
                        tpc_tensor_1d(wp.ffn_ret_logit, DType::F32, 3),
                        tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    };
                    pb.tpc(k_.tp_ag_wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, s_prev_ar);
                } else {
                    const auto s_agr = pb.alloc_sob();
                    {
                        DirectTpcTensor ta[2] = {
                            tpc_tensor_3d(prev_ag, DType::BF16, ar_moe_dim, T, uint32_t(tp_world_)),
                            tpc_tensor_2d(sc_.ar_recv, DType::BF16, ar_moe_dim, T),
                        };
                        pb.tpc(k_.tp_ag_reduce, ta, {}, {ar_moe_dim / 128u, T, 1, 1, 1}, 0,
                               std::min(ar_moe_dim / 128u, 24u), SobHandle{}, s_agr);
                    }
                    const auto s_un = pb.alloc_sob();
                    {
                        DirectTpcTensor t[4] = {
                            tpc_tensor_2d(sc_.ar_recv, DType::BF16, ar_moe_dim, T),
                            tpc_tensor_1d(wp.moe_norm, DType::BF16, cfg_.moe_latent),
                            tpc_tensor_2d(sc_.moe_comb, DType::BF16, cfg_.moe_latent, T),
                            tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                        };
                        pb.tpc(k_.moe_unpack_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_agr, s_un);
                    }
                    const auto s_up = pb.alloc_sob();
                    emit_mme_tiled(pb, mme_nm("moe_up"), T, cfg_.moe_latent, H, sc_.moe_comb, wp.moe_up, sc_.upd_a, 2u, s_un, s_up);
                    const auto s_add = pb.alloc_sob();
                    {
                        DirectTpcTensor t[3] = {
                            tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                            tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                            tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                        };
                        pb.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_up, s_add);
                    }
                    DirectTpcTensor tw[5] = {
                        tpc_tensor_2d(prev_s_mid, DType::BF16, S3, T),
                        tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                        tpc_tensor_1d(wp.ffn_write_logit, DType::F32, 3),
                        tpc_tensor_1d(wp.ffn_ret_logit, DType::F32, 3),
                        tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    };
                    pb.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, s_prev_ar);
                }
            }
            SobHandle s_gd{};
            if (cfg_.ffn_types[b] == M5FfnKind::MoE) {
                const auto s_rsc = pb.alloc_sob();
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_2d(s_in, DType::BF16, S3, T),
                        tpc_tensor_1d(w.sc_read_logit, DType::F32, 3),
                        tpc_tensor_1d(w.sc_norm, DType::BF16, H),
                        tpc_tensor_2d(sc_.x_sc, DType::BF16, H, T),
                    };
                    pb.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_prev_ar, s_rsc);
                }
                s_gd = pb.alloc_sob();
                emit_mme_tiled(pb, mme_nm("moe_gate_down"), T, H, cfg_.experts + cfg_.moe_latent,
                               sc_.x_sc, w.moe_gate_bf16, sc_.dec_moe_gd_f32, 4u, s_rsc, s_gd);
            }
            const auto s_ra = pb.alloc_sob();
            const uint32_t attn_tpc_start = (cfg_.ffn_types[b] == M5FfnKind::MoE && T <= 12u) ? T : 0u;
            if (cfg_.mixer_types[b] == M5MixerKind::GDP) {
                DirectTpcTensor t[6] = {
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_1d(w.attn_read_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_attn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_attn_f8, DType::U8, H, T),
                    tpc_tensor_1d(sc_.x_attn_sc, DType::F32, T),
                };
                pb.tpc(k_.wide_read_norm_f8, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_prev_ar, s_ra,
                       0xa, {}, {}, -1, attn_tpc_start);
                const int mme_attn_fence = (cfg_.ffn_types[b] == M5FfnKind::MoE) ? 2 : -1;
                emit_mme_tiled(pb, mme_sh("gdp_qkvg_f8"), T, H, gqkvg_loc, sc_.x_attn_f8, w.gdp_wqkvg, sc_.qkvg, 2u, s_ra, SobHandle{}, 1u, mme_attn_fence);
                emit_mme_tiled(pb, mme_nm("gdp_db"), T, H, 128u, sc_.x_attn, w.gdp_wdb_pad, sc_.db, 2u, SobHandle{}, SobHandle{}, 2u, mme_attn_fence);
            } else {
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_1d(w.attn_read_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_attn, DType::BF16, H, T),
                };
                pb.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_prev_ar, s_ra,
                       0xa, {}, {}, -1, attn_tpc_start);
                const int mme_attn_fence = (cfg_.ffn_types[b] == M5FfnKind::MoE) ? 2 : -1;
                emit_mme_tiled(pb, mme_sh("mqa_qkv"), T, H, mqa_qkv_loc(), sc_.x_attn, w.mqa_wqkv, sc_.mqa_qkv, 2u, s_ra, SobHandle{}, 2u, mme_attn_fence);
                emit_mme_tiled(pb, mme_nm("idx_wkw"), T, H, 132u, sc_.x_attn, w.idx_wkw, sc_.idx_ikw, 2u, SobHandle{}, SobHandle{}, 2u, mme_attn_fence);
            }
            if (cfg_.ffn_types[b] == M5FfnKind::MoE) {
                const auto s_rt = pb.alloc_sob();
                const uint32_t gd_cols = cfg_.experts + cfg_.moe_latent;
                const uint32_t rt_tpcs = std::min(T, 24u);
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_strided(sc_.dec_moe_gd_f32, DType::F32, 2u,
                                           {cfg_.experts, T, 1u, 1u, 1u}, {1u, gd_cols, 0u, 0u, 0u}),
                        tpc_tensor_1d(w.moe_bias, DType::F32, cfg_.experts),
                        tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                        tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                    };
                    pb.tpc(k_.route512, t, s_routed, {T, 1, 1, 1, 1}, 0, rt_tpcs, s_gd, s_rt);
                }
                {
                    const uint32_t cast_start = (rt_tpcs < 24u) ? rt_tpcs : 0u;
                    const uint32_t cast_tpcs = std::min((cfg_.moe_latent / 128u) * T, 24u - cast_start);
                    DirectTpcTensor tc[2] = {
                        tpc_tensor_strided(sc_.dec_moe_gd_f32 + uint64_t(cfg_.experts) * 4ull, DType::F32, 2u,
                                           {cfg_.moe_latent, T, 1u, 1u, 1u}, {1u, gd_cols, 0u, 0u, 0u}),
                        tpc_tensor_2d(sc_.dec_moe_lat, DType::BF16, cfg_.moe_latent, T),
                    };
                    pb.tpc(k_.f32_to_bf16, tc, {}, {(cfg_.moe_latent / 128u) * T, 1, 1, 1, 1}, 0,
                           cast_tpcs, s_gd, s_rt, 0xa, {}, {}, -1, cast_start);
                }
                if (T == 1u) {
                    DirectTpcTensor t[5] = {
                        tpc_tensor_2d(sc_.dec_moe_lat, DType::BF16, cfg_.moe_latent, T),
                        tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                        tpc_tensor_3d(w.moe_w1_wq, DType::U8, mi_loc, cfg_.moe_latent / 2u, cfg_.experts),
                        tpc_tensor_3d(w.moe_w1_bs, DType::U8, mi_loc, cfg_.moe_latent / 32u, cfg_.experts),
                        tpc_tensor_3d(sc_.dec_moe_act, DType::BF16, mi_loc, J, T),
                    };
                    const uint32_t g_up = (mi_loc / 256u) * J * T;
                    pb.tpc(k_.moe_up_mxfp4, t, s_clamp, {g_up, 1, 1, 1, 1}, 0, std::min(g_up, 24u), s_rt, SobHandle{});
                } else {
                    const uint32_t s_e512[1] = {cfg_.experts};
                    const auto s_pl = pb.alloc_sob();
                    {
                        DirectTpcTensor t_pl[3] = {
                            tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                            tpc_tensor_2d(sc_.dec_moe_grp_i32, DType::I32, 512u, 4u),
                            tpc_tensor_1d(sc_.dec_moe_meta_i32, DType::I32, 64u),
                        };
                        pb.tpc(k_.moe_plan, t_pl, s_e512, {1u, 1, 1, 1, 1}, 0, 1u, s_rt, s_pl);
                    }
                    DirectTpcTensor t_vu[6] = {
                        tpc_tensor_2d(sc_.dec_moe_lat, DType::BF16, cfg_.moe_latent, T),
                        tpc_tensor_2d(sc_.dec_moe_grp_i32, DType::I32, 512u, 4u),
                        tpc_tensor_1d(sc_.dec_moe_meta_i32, DType::I32, 64u),
                        tpc_tensor_3d(w.moe_w1_wq, DType::U8, mi_loc, cfg_.moe_latent / 2u, cfg_.experts),
                        tpc_tensor_3d(w.moe_w1_bs, DType::U8, mi_loc, cfg_.moe_latent / 32u, cfg_.experts),
                        tpc_tensor_3d(sc_.dec_moe_act, DType::BF16, mi_loc, J, T),
                    };
                    pb.tpc(k_.moe_vup_mxfp4, t_vu, s_clamp, {24u, 1, 1, 1, 1}, 0, 24u, s_pl, SobHandle{});
                }
            }
            pl->prepare();
            cc->pre_plans[b] = std::move(pl);
        }

        // Post-mixer plan (and standalone post-AR fused tp_ag_wide_write only when !has_ffn;
        // when is_tp && has_ffn it is fused into the start of ffn_plans[b]).
        // GDP post_mix_plans / gdp_verify_post_plans are built lazily via populate_gdp_post_plans().
        if (cfg_.mixer_types[b] == M5MixerKind::GDP) {
            if (is_tp && !has_ffn) {
                auto pl_w = make_plan("m5_b" + std::to_string(b) + "_mix_post_ar");
                PlanBuilder pb_w(*pl_w);
                DirectTpcTensor tw[5] = {
                    tpc_tensor_3d(mix_ag, DType::BF16, H, T, uint32_t(tp_world_)),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                };
                pb_w.tpc(k_.tp_ag_wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
                pl_w->prepare();
                cc->post_mix_ar_plans[b] = std::move(pl_w);
            }
        } else {
            auto pl = make_plan("m5_b" + std::to_string(b) + "_mqa_wo");
            PlanBuilder pb_o(*pl);
            if (is_tp) {
                emit_mme_tiled(pb_o, mme_sh("mqa_wo"), T, mqa_q_loc(), H, sc_.mqa_o, w.mqa_wo, mix_wo_dst, 2u, SobHandle{}, SobHandle{});
                pl->prepare();
                cc->post_mix_plans[b] = std::move(pl);

                if (!has_ffn) {
                    auto pl_w = make_plan("m5_b" + std::to_string(b) + "_mix_post_ar");
                    PlanBuilder pb_w(*pl_w);
                    DirectTpcTensor tw[5] = {
                        tpc_tensor_3d(mix_ag, DType::BF16, H, T, uint32_t(tp_world_)),
                        tpc_tensor_2d(s_in, DType::BF16, S3, T),
                        tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                        tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                        tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    };
                    pb_w.tpc(k_.tp_ag_wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
                    pl_w->prepare();
                    cc->post_mix_ar_plans[b] = std::move(pl_w);
                }
            } else {
                const auto s_wo = pb_o.alloc_sob();
                emit_mme_tiled(pb_o, mme_sh("mqa_wo"), T, mqa_q_loc(), H, sc_.mqa_o, w.mqa_wo, sc_.upd_a, 2u, SobHandle{}, s_wo);
                if (cfg_.ffn_types[b] == M5FfnKind::MoE) {
                    if (T == 1u) {
                        DirectTpcTensor t[5] = {
                            tpc_tensor_3d(sc_.dec_moe_act, DType::BF16, mi_loc, J, T),
                            tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                            tpc_tensor_3d(w.moe_w2_wq, DType::U8, cfg_.moe_latent, mi_loc / 2u, cfg_.experts),
                            tpc_tensor_3d(w.moe_w2_bs, DType::U8, cfg_.moe_latent, mi_loc / 32u, cfg_.experts),
                            tpc_tensor_3d(sc_.dec_moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                        };
                        const uint32_t g_dn = (cfg_.moe_latent / 256u) * ks * J * T;
                        pb_o.tpc(k_.moe_dn_mxfp4, t, {}, {g_dn, 1, 1, 1, 1}, 0, std::min(g_dn, 24u), SobHandle{}, SobHandle{});
                    } else {
                        DirectTpcTensor t_vd[6] = {
                            tpc_tensor_3d(sc_.dec_moe_act, DType::BF16, mi_loc, J, T),
                            tpc_tensor_2d(sc_.dec_moe_grp_i32, DType::I32, 512u, 4u),
                            tpc_tensor_1d(sc_.dec_moe_meta_i32, DType::I32, 64u),
                            tpc_tensor_3d(w.moe_w2_wq, DType::U8, cfg_.moe_latent, mi_loc / 2u, cfg_.experts),
                            tpc_tensor_3d(w.moe_w2_bs, DType::U8, cfg_.moe_latent, mi_loc / 32u, cfg_.experts),
                            tpc_tensor_3d(sc_.dec_moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                        };
                        pb_o.tpc(k_.moe_vdn_mxfp4, t_vd, {}, {24u, 1, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
                    }
                }
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                    tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                };
                pb_o.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_wo, SobHandle{});
                pl->prepare();
                cc->post_mix_plans[b] = std::move(pl);
            }
        }

        // FFN plan (0 patches).
        if (cfg_.ffn_types[b] == M5FfnKind::None) {
            cur_streams = s_mid;
            alt_streams = s_in;
        } else if (cfg_.ffn_types[b] == M5FfnKind::Dense) {
            auto pf = make_plan("m5_b" + std::to_string(b) + "_dense");
            PlanBuilder pbf(*pf);
            SobHandle s_mix_ar{};
            if (is_tp) {
                s_mix_ar = pbf.alloc_sob();
                DirectTpcTensor tw[5] = {
                    tpc_tensor_3d(mix_ag, DType::BF16, H, T, uint32_t(tp_world_)),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                };
                pbf.tpc(k_.tp_ag_wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, s_mix_ar);
            }
            const auto s_rf = pbf.alloc_sob();
            {
                DirectTpcTensor t[6] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_1d(w.ffn_read_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn_f8, DType::U8, H, T),
                    tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                };
                pbf.tpc(k_.wide_read_norm_f8, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_mix_ar, s_rf);
            }
            const auto s_a1 = pbf.alloc_sob();
            const auto s_w1 = pbf.alloc_sob();
            emit_mme_tiled(pbf, mme_sh("dense_w1_f8"), T, H, di_loc, sc_.x_ffn_f8, w.ffn_w1, sc_.dense_h1, 2u, s_rf, s_w1, 1u);
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(sc_.dense_h1, DType::BF16, di_loc, T),
                tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                tpc_tensor_1d(w.ffn_w1_sc, DType::BF16, di_loc),
                tpc_tensor_2d(sc_.dense_a1, DType::BF16, di_loc, T),
            };
            pbf.tpc(k_.clamped_relu2_f8s, t, s_clamp, {di_loc / 128u, T, 1, 1, 1},
                    (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(di_loc / 128u, 24u), s_w1, s_a1);
            if (is_tp) {
                emit_mme_tiled(pbf, mme_sh("dense_w2"), T, di_loc, H, sc_.dense_a1, w.ffn_w2, dense_w2_dst, 2u, s_a1, SobHandle{});
                pf->prepare();
                cc->ffn_plans[b] = std::move(pf);

                if (b + 1u == cfg_.blocks) {
                    auto pf_w = make_plan("m5_b" + std::to_string(b) + "_dense_post_ar");
                    PlanBuilder pbf_w(*pf_w);
                    DirectTpcTensor tw[5] = {
                        tpc_tensor_3d(ffn_ag, DType::BF16, H, T, uint32_t(tp_world_)),
                        tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                        tpc_tensor_1d(w.ffn_write_logit, DType::F32, 3),
                        tpc_tensor_1d(w.ffn_ret_logit, DType::F32, 3),
                        tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    };
                    pbf_w.tpc(k_.tp_ag_wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, SobHandle{});
                    pf_w->prepare();
                    cc->ffn_post_ar_plans[b] = std::move(pf_w);
                }
            } else {
                const auto s_w2 = pbf.alloc_sob();
                emit_mme_tiled(pbf, mme_sh("dense_w2"), T, di_loc, H, sc_.dense_a1, w.ffn_w2, sc_.upd_a, 2u, s_a1, s_w2);
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                    tpc_tensor_1d(w.ffn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                };
                pbf.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_w2, SobHandle{});
                pf->prepare();
                cc->ffn_plans[b] = std::move(pf);
            }
            cur_streams = s_in;
            alt_streams = s_mid;
        } else {
            auto pf = make_plan("m5_b" + std::to_string(b) + "_moe");
            PlanBuilder pbf(*pf);
            SobHandle s_mix_ar{};
            if (is_tp) {
                s_mix_ar = pbf.alloc_sob();
                DirectTpcTensor tw[5] = {
                    tpc_tensor_3d(mix_ag, DType::BF16, H, T, uint32_t(tp_world_)),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                    tpc_tensor_1d(w.attn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.attn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                };
                pbf.tpc(k_.tp_ag_wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, SobHandle{}, s_mix_ar);
            }
            const auto s_rf = pbf.alloc_sob();
            {
                DirectTpcTensor t[6] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_1d(w.ffn_read_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_norm, DType::BF16, H),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn_f8, DType::U8, H, T),
                    tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                };
                pbf.tpc(k_.wide_read_norm_f8, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_mix_ar, s_rf);
            }
            // Y3: TP1 overlaps moe_dn/vdn with gdp_wo/mqa_wo in post_mix_plans[b] and overlaps
            // moe_combine_norm/clamped_relu2 with sh_w1_f8/moe_up here; TP>1 overlaps moe_dn/vdn
            // with sh_w1_f8 + sh_w2 here (larger MME window than sharded gdp_wo).
            const auto s_sh1 = pbf.alloc_sob();
            emit_mme_tiled(pbf, mme_sh("sh_w1_f8"), T, H, si_loc, sc_.x_ffn_f8, w.sh_w1, sc_.dec_sh_h1, 2u, s_rf, s_sh1, 1u);
            if (is_tp) {
                const auto s_join = pbf.alloc_sob();
                if (T == 1u) {
                    DirectTpcTensor t[5] = {
                        tpc_tensor_3d(sc_.dec_moe_act, DType::BF16, mi_loc, J, T),
                        tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                        tpc_tensor_3d(w.moe_w2_wq, DType::U8, cfg_.moe_latent, mi_loc / 2u, cfg_.experts),
                        tpc_tensor_3d(w.moe_w2_bs, DType::U8, cfg_.moe_latent, mi_loc / 32u, cfg_.experts),
                        tpc_tensor_3d(sc_.dec_moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                    };
                    const uint32_t g_dn = (cfg_.moe_latent / 256u) * ks * J * T;
                    pbf.tpc(k_.moe_dn_mxfp4, t, {}, {g_dn, 1, 1, 1, 1}, 0, std::min(g_dn, 24u), s_rf, s_join);
                } else {
                    DirectTpcTensor t_vd[6] = {
                        tpc_tensor_3d(sc_.dec_moe_act, DType::BF16, mi_loc, J, T),
                        tpc_tensor_2d(sc_.dec_moe_grp_i32, DType::I32, 512u, 4u),
                        tpc_tensor_1d(sc_.dec_moe_meta_i32, DType::I32, 64u),
                        tpc_tensor_3d(w.moe_w2_wq, DType::U8, cfg_.moe_latent, mi_loc / 2u, cfg_.experts),
                        tpc_tensor_3d(w.moe_w2_bs, DType::U8, cfg_.moe_latent, mi_loc / 32u, cfg_.experts),
                        tpc_tensor_3d(sc_.dec_moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                    };
                    pbf.tpc(k_.moe_vdn_mxfp4, t_vd, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_rf, s_join);
                }
                const auto s_sha = pbf.alloc_sob();
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_2d(sc_.dec_sh_h1, DType::BF16, si_loc, T),
                        tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                        tpc_tensor_1d(w.sh_w1_sc, DType::BF16, si_loc),
                        tpc_tensor_2d(sc_.dec_sh_a1, DType::BF16, si_loc, T),
                    };
                    pbf.tpc(k_.clamped_relu2_f8s, t, s_clamp, {si_loc / 128u, T, 1, 1, 1},
                            (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(si_loc / 128u, 24u),
                            s_sh1, s_sha, 0xa, {}, {}, /*override_fence=*/2);
                }
                emit_mme_tiled(pbf, mme_sh("sh_w2"), T, si_loc, H, sc_.dec_sh_a1, w.sh_w2, sc_.upd_b, 2u, s_sha, s_join);
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_3d(sc_.dec_moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                        tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                        tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                        tpc_tensor_2d(moe_pack_dst, DType::BF16, ar_moe_dim, T),
                    };
                    pbf.tpc(k_.moe_pack_ar, t, {}, {ar_moe_dim / 128u, T, 1, 1, 1}, 0, 24u, s_join, SobHandle{});
                }
                pf->prepare();
                cc->ffn_plans[b] = std::move(pf);
            } else {
                const auto s_cb = pbf.alloc_sob();
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_3d(sc_.dec_moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                        tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                        tpc_tensor_1d(w.moe_norm, DType::BF16, cfg_.moe_latent),
                        tpc_tensor_2d(sc_.dec_moe_comb, DType::BF16, cfg_.moe_latent, T),
                    };
                    pbf.tpc(k_.moe_combine_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_rf, s_cb);
                }
                const auto s_sha = pbf.alloc_sob();
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_2d(sc_.dec_sh_h1, DType::BF16, si_loc, T),
                        tpc_tensor_1d(sc_.x_ffn_sc, DType::F32, T),
                        tpc_tensor_1d(w.sh_w1_sc, DType::BF16, si_loc),
                        tpc_tensor_2d(sc_.dec_sh_a1, DType::BF16, si_loc, T),
                    };
                    pbf.tpc(k_.clamped_relu2_f8s, t, s_clamp, {si_loc / 128u, T, 1, 1, 1},
                            (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(si_loc / 128u, 24u),
                            s_sh1, s_sha, 0xa, {}, {}, /*override_fence=*/2);
                }
                const auto s_join = pbf.alloc_sob();
                emit_mme_tiled(pbf, mme_nm("moe_up"), T, cfg_.moe_latent, H, sc_.dec_moe_comb, w.moe_up, sc_.upd_a,
                               2u, s_cb, s_join, 2u, /*override_fence=*/2);
                emit_mme_tiled(pbf, mme_sh("sh_w2"), T, si_loc, H, sc_.dec_sh_a1, w.sh_w2, sc_.upd_b, 2u, s_sha, s_join);
                const auto s_add = pbf.alloc_sob();
                {
                    DirectTpcTensor t[3] = {
                        tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    };
                    pbf.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_join, s_add);
                }
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_1d(w.ffn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                };
                pbf.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, SobHandle{});
                pf->prepare();
                cc->ffn_plans[b] = std::move(pf);
            }
            if (is_tp && b + 1u == cfg_.blocks) {
                auto pf_p = make_plan("m5_b" + std::to_string(b) + "_moe_post_ar");
                PlanBuilder pbf_p(*pf_p);
                const auto s_agr = pbf_p.alloc_sob();
                {
                    DirectTpcTensor ta[2] = {
                        tpc_tensor_3d(ffn_ag, DType::BF16, ar_moe_dim, T, uint32_t(tp_world_)),
                        tpc_tensor_2d(sc_.ar_recv, DType::BF16, ar_moe_dim, T),
                    };
                    pbf_p.tpc(k_.tp_ag_reduce, ta, {}, {ar_moe_dim / 128u, T, 1, 1, 1}, 0, std::min(ar_moe_dim / 128u, 24u), SobHandle{}, s_agr);
                }
                const auto s_un = pbf_p.alloc_sob();
                {
                    DirectTpcTensor t[4] = {
                        tpc_tensor_2d(sc_.ar_recv, DType::BF16, ar_moe_dim, T),
                        tpc_tensor_1d(w.moe_norm, DType::BF16, cfg_.moe_latent),
                        tpc_tensor_2d(sc_.moe_comb, DType::BF16, cfg_.moe_latent, T),
                        tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                    };
                    pbf_p.tpc(k_.moe_unpack_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_agr, s_un);
                }
                const auto s_up = pbf_p.alloc_sob();
                emit_mme_tiled(pbf_p, mme_nm("moe_up"), T, cfg_.moe_latent, H, sc_.moe_comb, w.moe_up, sc_.upd_a, 2u, s_un, s_up);
                const auto s_add = pbf_p.alloc_sob();
                {
                    DirectTpcTensor t[3] = {
                        tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                        tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    };
                    pbf_p.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_up, s_add);
                }
                DirectTpcTensor tw[5] = {
                    tpc_tensor_2d(s_mid, DType::BF16, S3, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_1d(w.ffn_write_logit, DType::F32, 3),
                    tpc_tensor_1d(w.ffn_ret_logit, DType::F32, 3),
                    tpc_tensor_2d(s_in, DType::BF16, S3, T),
                };
                pbf_p.tpc(k_.wide_write, tw, s_mf, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, SobHandle{});
                pf_p->prepare();
                cc->ffn_post_ar_plans[b] = std::move(pf_p);
            }
            cur_streams = s_in;
            alt_streams = s_mid;
        }
    }

    // 3. Final Wide Readout + BF16 target LM Head + exact 1-pass streaming Top-K/Min-P certificate.
    {
        auto ph = make_plan("m5_lmhead");
        PlanBuilder pbh(*ph);
        const auto s_hn = pbh.alloc_sob();
        {
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(cur_streams, DType::BF16, S3, T),
                tpc_tensor_1d(readout_logit_, DType::F32, 3),
                tpc_tensor_1d(final_norm_w_, DType::BF16, H),
                tpc_tensor_2d(sc_.h_final, DType::BF16, H, T),
            };
            pbh.tpc(k_.wide_read_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_hn);
        }
        const uint64_t lm_hi = lm_head_w_ + uint64_t(VH) * H * 2ull;
        SobHandle s_l_done{};
        if (is_tp) {
            s_l_done = pbh.alloc_sob();
            emit_mme_tiled(pbh, [this](uint32_t sub) { return m5_mme_lmhead(tp_world_, sub); },
                           T, H, V_loc, sc_.h_final, lm_head_w_, sc_.logits_lo, 4u, s_hn, s_l_done);
        } else if (T == 1u) {
            const auto s_l0 = pbh.alloc_sob();
            s_l_done = pbh.alloc_sob();
            pbh.mme(require_mme("m5_t1_lmhead_h"), sc_.h_final, lm_head_w_, sc_.logits_full, s_hn, s_l0);
            pbh.mme(require_mme("m5_t1_lmhead_h"), sc_.h_final, lm_hi, sc_.logits_full + uint64_t(VH) * 4ull, s_l0, s_l_done);
        } else {
            const auto s_l0 = pbh.alloc_sob();
            s_l_done = pbh.alloc_sob();
            emit_mme_tiled(pbh, mme_nm("lmhead_h"), T, H, VH, sc_.h_final, lm_head_w_, sc_.logits_lo, 4u, s_hn, s_l0);
            emit_mme_tiled(pbh, mme_nm("lmhead_h"), T, H, VH, sc_.h_final, lm_hi, sc_.logits_hi, 4u, s_l0, s_l_done);
        }
        emit_logits_topk_stages(pbh, T, /*use_wsc=*/false, 0u, s_l_done, SobHandle{});
        ph->prepare();
        cc->lmhead_plans.push_back(std::move(ph));
    }

    populate_gdp_post_plans(*cc, k_steps);
    return cc;
}

M5CachedMqaTok& Mistral5Engine::ensure_mqa_tok_plan(uint32_t mi, uint32_t t, uint32_t Sb) {
    ScopedM5PlanPin pin(this, grp_bit(kGrpMqaTok));
    const uint32_t bkt = mqa_bkt_idx(Sb);
    const size_t key = (t < 4u) ? ((size_t(mi) * 4u + size_t(t)) * 4u + size_t(bkt))
                                : (size_t(9u * 4u * 4u) + size_t(mi) * size_t(kMaxVerifyTokens - 4u) + size_t(t - 4u));
    if (mqa_tok_cache_[key] && mqa_tok_cache_[key]->sb == Sb) return *mqa_tok_cache_[key];
    mqa_tok_cache_[key].reset();

    const auto& w = mqa_layer_weights(mi);
    const uint32_t D = cfg_.head_dim;
    const uint32_t NH_loc = mqa_heads_loc();
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t mqkv_loc = mqa_qkv_loc();
    const uint32_t s_idx_eps[1] = {f32_bits(cfg_.indexer_norm_eps)};
    const uint32_t s_sm_causal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 1u};
    const uint64_t p_tok_addr = sc_.pos0 + uint64_t(t) * 256ull;

    auto entry = std::make_unique<M5CachedMqaTok>();
    entry->sb = Sb;
    entry->plan = std::make_unique<DirectPlan>(*rt_);
    entry->plan->set_tpc_lean(true);
    entry->plan->set_tpc_merge(true);
    entry->plan->set_mme_merge(true);
    if (rt_->device_tick_enabled()) {
        entry->plan->set_prof_tag("m5_mqa_tok_m" + std::to_string(mi) + "_t" + std::to_string(t));
    }
    PlanBuilder pbm(*entry->plan);
    entry->h_k = pbm.alloc_addr_patch();
    entry->h_v = pbm.alloc_addr_patch();
    entry->h_ik = pbm.alloc_addr_patch();

    const uint64_t k_init = k_slice_addr(dummy_slot_, mi);
    const uint64_t v_init = v_slice_addr(dummy_slot_, mi);
    const uint64_t ik_init = ik_slice_addr(dummy_slot_, mi);

    const auto s_cm = pbm.alloc_sob();
    DirectTpcTensor t_cm[5] = {
        tpc_tensor_2d(sc_.mqa_qkv + uint64_t(t) * uint64_t(mqkv_loc) * 2ull, DType::BF16, mqkv_loc, 1u),
        tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
        tpc_tensor_2d(sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull, DType::BF16, mq_loc, 1u),
        tpc_tensor_2d(k_init, DType::BF16, D, kv_cap_),
        tpc_tensor_2d(v_init, DType::BF16, D, kv_cap_),
    };
    const AddrPatchHandle cm_h[5] = {AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}, entry->h_k, entry->h_v};
    const uint32_t s_cm_nv[1] = {0u};
    pbm.tpc(k_.mqa_qkv_commit, t_cm, s_cm_nv, {mqkv_loc / 128u, 1, 1, 1, 1}, 0, std::min(mqkv_loc / 128u, 24u), SobHandle{}, s_cm, 0xa, cm_h);

    const auto s_qk = pbm.alloc_sob();
    const std::array<AddrPatchHandle, 4> qk_h = {AddrPatchHandle{}, entry->h_k, AddrPatchHandle{}, AddrPatchHandle{}};
    pbm.mme(require_mme(m5_mme_mqa_attn(tp_world_, "qk", Sb)),
            sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull, k_init, sc_.mqa_scores_f32, s_cm, s_qk, qk_h);

    const auto s_sm = pbm.alloc_sob();
    DirectTpcTensor t_sm[3] = {
        tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, Sb, NH_loc, 1u),
        tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
        tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, Sb, NH_loc, 1u),
    };
    pbm.tpc(k_.mqa_softmax, t_sm, s_sm_causal, {NH_loc, 1, 1, 1, 1}, 0, NH_loc, s_qk, s_sm);

    // Stage 4: MME PV || TPC layernorm(ik) overlapped (disjoint engines & disjoint tensors).
    const std::array<AddrPatchHandle, 4> pv_h = {AddrPatchHandle{}, entry->h_v, AddrPatchHandle{}, AddrPatchHandle{}};
    pbm.mme(require_mme(m5_mme_mqa_attn(tp_world_, "pv", Sb)),
            sc_.mqa_probs_bf16, v_init, sc_.mqa_o + uint64_t(t) * uint64_t(mq_loc) * 2ull, s_sm, SobHandle{}, pv_h);

    DirectTpcTensor t_ik[4] = {
        tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 128u, 1u),
        tpc_tensor_1d(w.idx_k_norm_w, DType::BF16, 128u),
        tpc_tensor_1d(w.idx_k_norm_b, DType::BF16, 128u),
        tpc_tensor_2d(ik_init, DType::BF16, 128u, 1u),
    };
    const AddrPatchHandle ik_h[4] = {AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}, entry->h_ik};
    pbm.tpc(k_.layernorm, t_ik, s_idx_eps, {1u, 1, 1, 1, 1}, 0, 1u, s_sm, SobHandle{}, 0xa, ik_h);

    entry->plan->prepare();
    mqa_tok_cache_[key] = std::move(entry);
    return *mqa_tok_cache_[key];
}

M5CachedMqaTokPair& Mistral5Engine::ensure_mqa_tok_pair_plan(uint32_t mi, uint32_t pair_slot, uint32_t Sb) {
    ScopedM5PlanPin pin(this, grp_bit(kGrpMqaTok));
    if (pair_slot >= kMaxVerifyTokens / 2u) {
        throw std::invalid_argument("mistral5: mqa_tok_pair slot out of range");
    }
    const uint32_t bkt = mqa_bkt_idx(Sb);
    const size_t key = (pair_slot < 2u)
        ? ((size_t(mi) * 2u + size_t(pair_slot)) * 4u + size_t(bkt))
        : (size_t(9u * 2u * 4u) + size_t(mi) * size_t(kMaxVerifyTokens / 2u - 2u) + size_t(pair_slot - 2u));
    if (mqa_tok_pair_cache_[key] && mqa_tok_pair_cache_[key]->sb == Sb) return *mqa_tok_pair_cache_[key];
    mqa_tok_pair_cache_[key].reset();

    const auto& w = mqa_layer_weights(mi);
    const uint32_t D = cfg_.head_dim;
    const uint32_t NH_loc = mqa_heads_loc();
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t mqkv_loc = mqa_qkv_loc();
    const uint32_t s_idx_eps[1] = {f32_bits(cfg_.indexer_norm_eps)};
    const uint32_t s_sm_causal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 1u};

    auto entry = std::make_unique<M5CachedMqaTokPair>();
    entry->sb = Sb;
    entry->plan = std::make_unique<DirectPlan>(*rt_);
    entry->plan->set_tpc_lean(true);
    entry->plan->set_tpc_merge(true);
    entry->plan->set_mme_merge(true);
    if (rt_->device_tick_enabled()) {
        entry->plan->set_prof_tag("m5_mqa_pair_m" + std::to_string(mi) + "_p" + std::to_string(pair_slot));
    }
    PlanBuilder pbm(*entry->plan);
    entry->h_qkv0 = pbm.alloc_addr_patch();
    entry->h_pos0 = pbm.alloc_addr_patch();
    entry->h_q0   = pbm.alloc_addr_patch();
    entry->h_k0   = pbm.alloc_addr_patch();
    entry->h_v0   = pbm.alloc_addr_patch();
    entry->h_ikw0 = pbm.alloc_addr_patch();
    entry->h_ik0  = pbm.alloc_addr_patch();
    entry->h_o0   = pbm.alloc_addr_patch();
    entry->h_qkv1 = pbm.alloc_addr_patch();
    entry->h_pos1 = pbm.alloc_addr_patch();
    entry->h_q1   = pbm.alloc_addr_patch();
    entry->h_k1   = pbm.alloc_addr_patch();
    entry->h_v1   = pbm.alloc_addr_patch();
    entry->h_ikw1 = pbm.alloc_addr_patch();
    entry->h_ik1  = pbm.alloc_addr_patch();
    entry->h_o1   = pbm.alloc_addr_patch();

    const uint64_t qkv0_i = sc_.mqa_qkv;
    const uint64_t qkv1_i = sc_.mqa_qkv + uint64_t(mqkv_loc) * 2ull;
    const uint64_t pos0_i = sc_.pos0;
    const uint64_t pos1_i = sc_.pos0 + 256ull;
    const uint64_t q0_i   = sc_.mqa_q;
    const uint64_t q1_i   = sc_.mqa_q + uint64_t(mq_loc) * 2ull;
    const uint64_t k_i    = k_slice_addr(dummy_slot_, mi);
    const uint64_t v_i    = v_slice_addr(dummy_slot_, mi);
    const uint64_t ikw0_i = sc_.idx_ikw;
    const uint64_t ikw1_i = sc_.idx_ikw + 132ull * 2ull;
    const uint64_t ik_i   = ik_slice_addr(dummy_slot_, mi);
    const uint64_t o0_i   = sc_.mqa_o;
    const uint64_t o1_i   = sc_.mqa_o + uint64_t(mq_loc) * 2ull;

    const uint64_t scores0 = sc_.mqa_scores_f32;
    const uint64_t scores1 = sc_.mqa_scores_f32 + uint64_t(Sb) * uint64_t(NH_loc) * 4ull;
    const uint64_t probs0  = sc_.mqa_probs_bf16;
    const uint64_t probs1  = sc_.mqa_probs_bf16 + uint64_t(Sb) * uint64_t(NH_loc) * 2ull;

    // Stage 1: QKV split & KV cache commit for both tokens (parallel on TP4: 12+12=24 TPCs).
    const auto s_cm = pbm.alloc_sob();
    const uint32_t cm_grid = mqkv_loc / 128u;
    const uint32_t cm_tpcs = std::min(cm_grid, 24u);
    const uint32_t cm_tpc1_start = (cm_grid <= 12u) ? cm_grid : 0u;
    const uint32_t s_cm_nv[1] = {0u};
    {
        DirectTpcTensor t_cm0[5] = {
            tpc_tensor_2d(qkv0_i, DType::BF16, mqkv_loc, 1u),
            tpc_tensor_1d(pos0_i, DType::I32, 1u),
            tpc_tensor_2d(q0_i, DType::BF16, mq_loc, 1u),
            tpc_tensor_2d(k_i, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(v_i, DType::BF16, D, kv_cap_),
        };
        const AddrPatchHandle h0[5] = {entry->h_qkv0, entry->h_pos0, entry->h_q0, entry->h_k0, entry->h_v0};
        pbm.tpc(k_.mqa_qkv_commit, t_cm0, s_cm_nv, {cm_grid, 1, 1, 1, 1}, 0, cm_tpcs, SobHandle{}, s_cm, 0xa, h0, {}, -1, 0u);

        DirectTpcTensor t_cm1[5] = {
            tpc_tensor_2d(qkv1_i, DType::BF16, mqkv_loc, 1u),
            tpc_tensor_1d(pos1_i, DType::I32, 1u),
            tpc_tensor_2d(q1_i, DType::BF16, mq_loc, 1u),
            tpc_tensor_2d(k_i, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(v_i, DType::BF16, D, kv_cap_),
        };
        const AddrPatchHandle h1[5] = {entry->h_qkv1, entry->h_pos1, entry->h_q1, entry->h_k1, entry->h_v1};
        pbm.tpc(k_.mqa_qkv_commit, t_cm1, s_cm_nv, {cm_grid, 1, 1, 1, 1}, 0, cm_tpcs, SobHandle{}, s_cm, 0xa, h1, {}, -1, cm_tpc1_start);
    }

    // Stage 2: MME QK for both tokens — true Dual-MME mme_pair when template uses engine 0 only.
    const auto s_qk = pbm.alloc_sob();
    const auto& qk_t = require_mme(m5_mme_mqa_attn(tp_world_, "qk", Sb));
    const std::array<AddrPatchHandle, 4> qk_h0 = {entry->h_q0, entry->h_k0, AddrPatchHandle{}, AddrPatchHandle{}};
    const std::array<AddrPatchHandle, 4> qk_h1 = {entry->h_q1, entry->h_k1, AddrPatchHandle{}, AddrPatchHandle{}};
    if (qk_t.engine_mask == 1u) {
        pbm.mme_pair(qk_t, q0_i, k_i, scores0, q1_i, k_i, scores1, s_cm, s_qk, qk_h0, qk_h1);
    } else {
        pbm.mme(qk_t, q0_i, k_i, scores0, s_cm, s_qk, qk_h0);
        pbm.mme(qk_t, q1_i, k_i, scores1, SobHandle{}, s_qk, qk_h1);
    }

    // Stage 3: Causal softmax for both tokens (parallel on TP2/TP4: NH_loc <= 12).
    const auto s_sm = pbm.alloc_sob();
    const uint32_t sm_tpc1_start = (NH_loc <= 12u) ? NH_loc : 0u;
    {
        DirectTpcTensor t_sm0[3] = {
            tpc_tensor_3d(scores0, DType::F32, Sb, NH_loc, 1u),
            tpc_tensor_1d(pos0_i, DType::I32, 1u),
            tpc_tensor_3d(probs0, DType::BF16, Sb, NH_loc, 1u),
        };
        const AddrPatchHandle h0[3] = {AddrPatchHandle{}, entry->h_pos0, AddrPatchHandle{}};
        pbm.tpc(k_.mqa_softmax, t_sm0, s_sm_causal, {NH_loc, 1, 1, 1, 1}, 0, NH_loc, s_qk, s_sm, 0xa, h0, {}, -1, 0u);

        DirectTpcTensor t_sm1[3] = {
            tpc_tensor_3d(scores1, DType::F32, Sb, NH_loc, 1u),
            tpc_tensor_1d(pos1_i, DType::I32, 1u),
            tpc_tensor_3d(probs1, DType::BF16, Sb, NH_loc, 1u),
        };
        const AddrPatchHandle h1[3] = {AddrPatchHandle{}, entry->h_pos1, AddrPatchHandle{}};
        pbm.tpc(k_.mqa_softmax, t_sm1, s_sm_causal, {NH_loc, 1, 1, 1, 1}, 0, NH_loc, SobHandle{}, s_sm, 0xa, h1, {}, -1, sm_tpc1_start);
    }

    // Stage 4: Dual-MME mme_pair PV (all Sb in {256..2048}) || parallel TPC layernorm(ik0, ik1).
    const auto& pv_t = require_mme(m5_mme_mqa_attn(tp_world_, "pv", Sb));
    const std::array<AddrPatchHandle, 4> pv_h0 = {AddrPatchHandle{}, entry->h_v0, entry->h_o0, AddrPatchHandle{}};
    const std::array<AddrPatchHandle, 4> pv_h1 = {AddrPatchHandle{}, entry->h_v1, entry->h_o1, AddrPatchHandle{}};
    if (pv_t.engine_mask == 1u) {
        pbm.mme_pair(pv_t, probs0, v_i, o0_i, probs1, v_i, o1_i, s_sm, SobHandle{}, pv_h0, pv_h1);
    } else {
        pbm.mme(pv_t, probs0, v_i, o0_i, s_sm, SobHandle{}, pv_h0);
        pbm.mme(pv_t, probs1, v_i, o1_i, SobHandle{}, SobHandle{}, pv_h1);
    }
    {
        DirectTpcTensor t_ik0[4] = {
            tpc_tensor_2d(ikw0_i, DType::BF16, 128u, 1u),
            tpc_tensor_1d(w.idx_k_norm_w, DType::BF16, 128u),
            tpc_tensor_1d(w.idx_k_norm_b, DType::BF16, 128u),
            tpc_tensor_2d(ik_i, DType::BF16, 128u, 1u),
        };
        const AddrPatchHandle h0[4] = {entry->h_ikw0, AddrPatchHandle{}, AddrPatchHandle{}, entry->h_ik0};
        pbm.tpc(k_.layernorm, t_ik0, s_idx_eps, {1u, 1, 1, 1, 1}, 0, 1u, s_sm, SobHandle{}, 0xa, h0, {}, -1, 0u);

        DirectTpcTensor t_ik1[4] = {
            tpc_tensor_2d(ikw1_i, DType::BF16, 128u, 1u),
            tpc_tensor_1d(w.idx_k_norm_w, DType::BF16, 128u),
            tpc_tensor_1d(w.idx_k_norm_b, DType::BF16, 128u),
            tpc_tensor_2d(ik_i, DType::BF16, 128u, 1u),
        };
        const AddrPatchHandle h1[4] = {entry->h_ikw1, AddrPatchHandle{}, AddrPatchHandle{}, entry->h_ik1};
        pbm.tpc(k_.layernorm, t_ik1, s_idx_eps, {1u, 1, 1, 1, 1}, 0, 1u, SobHandle{}, SobHandle{}, 0xa, h1, {}, -1, 1u);
    }

    entry->plan->prepare();
    mqa_tok_pair_cache_[key] = std::move(entry);
    return *mqa_tok_pair_cache_[key];
}

void Mistral5Engine::emit_mqa_tok_range(uint32_t mi,
                                        uint32_t t_begin, uint32_t t_end,
                                        std::span<const uint32_t> slots_arr,
                                        std::span<const uint32_t> pos_arr,
                                        uint32_t& pair_slot,
                                        std::vector<DirectPlan*>& cur_seg,
                                        std::vector<TpSegment>& segs) {
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t mqkv_loc = mqa_qkv_loc();
    std::array<uint8_t, kMaxVerifyTokens> done{};
    for (uint32_t t0 = t_begin; t0 < t_end; ++t0) {
        if (done[t0]) continue;
        const uint32_t sl0 = slots_arr[t0];
        const uint32_t p0 = pos_arr[t0];
        const uint32_t avail0 = p0 + 1u;
        if (avail0 > cfg_.index_topk) {
            done[t0] = 1u;
            emit_mqa_tok_dsa(sl0, mi, t0, p0, cur_seg, segs);
            continue;
        }
        const uint32_t Sb = mqa_kv_bucket(avail0);
        uint32_t pair_t1 = t_end;
        if (sl0 != dummy_slot_ && pair_slot < kMaxVerifyTokens / 2u) {
            for (uint32_t t1 = t0 + 1u; t1 < t_end; ++t1) {
                if (done[t1]) continue;
                const uint32_t sl1 = slots_arr[t1];
                const uint32_t p1 = pos_arr[t1];
                if (sl1 == dummy_slot_) continue;
                bool blocked = false;
                for (uint32_t k = t0 + 1u; k < t1; ++k) {
                    if (!done[k] && slots_arr[k] == sl1) {
                        blocked = true;
                        break;
                    }
                }
                if (blocked) continue;
                const uint32_t avail1 = p1 + 1u;
                if (avail1 <= cfg_.index_topk && mqa_kv_bucket(avail1) == Sb &&
                    (sl0 != sl1 || p0 != p1)) {
                    pair_t1 = t1;
                    break;
                }
            }
        }
        if (pair_t1 < t_end) {
            const uint32_t t1 = pair_t1;
            const uint32_t sl1 = slots_arr[t1];
            const uint32_t p1 = pos_arr[t1];
            done[t0] = 1u;
            done[t1] = 1u;
            auto& pp = ensure_mqa_tok_pair_plan(mi, pair_slot++, Sb);
            patch_addr(*pp.plan, pp.h_qkv0, sc_.mqa_qkv + uint64_t(t0) * uint64_t(mqkv_loc) * 2ull);
            patch_addr(*pp.plan, pp.h_pos0, sc_.pos0 + uint64_t(t0) * 256ull);
            patch_addr(*pp.plan, pp.h_q0,   sc_.mqa_q + uint64_t(t0) * uint64_t(mq_loc) * 2ull);
            patch_addr(*pp.plan, pp.h_k0,   k_slice_addr(sl0, mi));
            patch_addr(*pp.plan, pp.h_v0,   v_slice_addr(sl0, mi));
            patch_addr(*pp.plan, pp.h_ikw0, sc_.idx_ikw + uint64_t(t0) * 132ull * 2ull);
            patch_addr(*pp.plan, pp.h_ik0,  ik_slice_addr(sl0, mi) + uint64_t(p0) * 128ull * 2ull);
            patch_addr(*pp.plan, pp.h_o0,   sc_.mqa_o + uint64_t(t0) * uint64_t(mq_loc) * 2ull);
            patch_addr(*pp.plan, pp.h_qkv1, sc_.mqa_qkv + uint64_t(t1) * uint64_t(mqkv_loc) * 2ull);
            patch_addr(*pp.plan, pp.h_pos1, sc_.pos0 + uint64_t(t1) * 256ull);
            patch_addr(*pp.plan, pp.h_q1,   sc_.mqa_q + uint64_t(t1) * uint64_t(mq_loc) * 2ull);
            patch_addr(*pp.plan, pp.h_k1,   k_slice_addr(sl1, mi));
            patch_addr(*pp.plan, pp.h_v1,   v_slice_addr(sl1, mi));
            patch_addr(*pp.plan, pp.h_ikw1, sc_.idx_ikw + uint64_t(t1) * 132ull * 2ull);
            patch_addr(*pp.plan, pp.h_ik1,  ik_slice_addr(sl1, mi) + uint64_t(p1) * 128ull * 2ull);
            patch_addr(*pp.plan, pp.h_o1,   sc_.mqa_o + uint64_t(t1) * uint64_t(mq_loc) * 2ull);
            cur_seg.push_back(pp.plan.get());
        } else {
            done[t0] = 1u;
            auto& mp = ensure_mqa_tok_plan(mi, t0, Sb);
            patch_addr(*mp.plan, mp.h_k, k_slice_addr(sl0, mi));
            patch_addr(*mp.plan, mp.h_v, v_slice_addr(sl0, mi));
            patch_addr(*mp.plan, mp.h_ik, ik_slice_addr(sl0, mi) + uint64_t(p0) * 128ull * 2ull);
            cur_seg.push_back(mp.plan.get());
        }
    }
}

void Mistral5Engine::emit_mqa_tok_dsa(uint32_t sl, uint32_t mi, uint32_t t, uint32_t pos,
                                      std::vector<DirectPlan*>& cur_seg, std::vector<TpSegment>& segs) {
    ScopedM5PlanPin pin(this, grp_bit(kGrpDsaTok));
    const auto& w = mqa_layer_weights(mi);
    const uint32_t H = cfg_.hidden;
    const uint32_t D = cfg_.head_dim;
    const uint32_t NH_loc = mqa_heads_loc();
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t mqkv_loc = mqa_qkv_loc();
    const uint32_t avail = pos + 1u;
    const auto chunks = idx_chunks_for(avail);
    uint32_t off_k_total = 0;
    for (uint32_t csz : chunks) off_k_total += csz;

    if (!dsa_tok_shared_) dsa_tok_shared_ = std::make_unique<M5CachedDsaTok>();
    auto& entry = *dsa_tok_shared_;
    if (entry.chunks_sig != off_k_total) {
        // Free old code_pool BEFORE allocating the new multi-plan set.
        entry.plans.clear();
        entry.h_ikw_plan.clear();
        entry.h_pos_plan.clear();
        entry.h_ik_chunks.clear();
        entry.h_ik_plan_idx.clear();
        entry.h_qkv = AddrPatchHandle{};
        entry.h_pos_0 = AddrPatchHandle{};
        entry.h_q_0 = AddrPatchHandle{};
        entry.h_k_0 = AddrPatchHandle{};
        entry.h_v_0 = AddrPatchHandle{};
        entry.h_ikw_0 = AddrPatchHandle{};
        entry.h_kn_w = AddrPatchHandle{};
        entry.h_kn_b = AddrPatchHandle{};
        entry.h_ik_0 = AddrPatchHandle{};
        entry.h_x_attn = AddrPatchHandle{};
        entry.h_qn_w = AddrPatchHandle{};
        entry.h_qn_b = AddrPatchHandle{};
        entry.h_wq = AddrPatchHandle{};
        entry.h_k_tail = AddrPatchHandle{};
        entry.h_v_tail = AddrPatchHandle{};
        entry.h_q_tail = AddrPatchHandle{};
        entry.h_pos_tail = AddrPatchHandle{};
        entry.h_o_tail = AddrPatchHandle{};
        entry.chunks_sig = off_k_total;
        entry.h_ik_chunks.reserve(chunks.size());

        const uint32_t s_idx_eps[1] = {f32_bits(cfg_.indexer_norm_eps)};
        const float idx_ws = float(1.0 / (std::sqrt(double(cfg_.index_head_dim)) * std::sqrt(double(cfg_.index_heads))));
        const uint32_t s_sm_uncausal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 0u};
        const uint64_t p_tok_addr = sc_.pos0 + uint64_t(t) * 256ull;
        const uint64_t k_base = k_slice_addr(sl, mi);
        const uint64_t v_base = v_slice_addr(sl, mi);
        const uint64_t ik_base = ik_slice_addr(sl, mi);

        auto sp = std::make_unique<DirectPlan>(*rt_);
        sp->set_tpc_merge(true);
        sp->set_tpc_lean(true);
        sp->set_mme_merge(true);
        auto pbm = std::make_unique<PlanBuilder>(*sp);
        entry.h_qkv = pbm->alloc_addr_patch();
        entry.h_pos_0 = pbm->alloc_addr_patch();
        entry.h_q_0 = pbm->alloc_addr_patch();
        entry.h_k_0 = pbm->alloc_addr_patch();
        entry.h_v_0 = pbm->alloc_addr_patch();
        entry.h_ikw_0 = pbm->alloc_addr_patch();
        entry.h_kn_w = pbm->alloc_addr_patch();
        entry.h_kn_b = pbm->alloc_addr_patch();
        entry.h_ik_0 = pbm->alloc_addr_patch();
        entry.h_x_attn = pbm->alloc_addr_patch();
        entry.h_qn_w = pbm->alloc_addr_patch();
        entry.h_qn_b = pbm->alloc_addr_patch();
        entry.h_wq = pbm->alloc_addr_patch();

        const auto s_cm = pbm->alloc_sob();
        DirectTpcTensor t_cm[5] = {
            tpc_tensor_2d(sc_.mqa_qkv + uint64_t(t) * uint64_t(mqkv_loc) * 2ull, DType::BF16, mqkv_loc, 1u),
            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
            tpc_tensor_2d(sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull, DType::BF16, mq_loc, 1u),
            tpc_tensor_2d(k_base, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(v_base, DType::BF16, D, kv_cap_),
        };
        const AddrPatchHandle cm_h[5] = {entry.h_qkv, entry.h_pos_0, entry.h_q_0, entry.h_k_0, entry.h_v_0};
        const uint32_t s_cm_nv[1] = {0u};
        pbm->tpc(k_.mqa_qkv_commit, t_cm, s_cm_nv, {mqkv_loc / 128u, 1, 1, 1, 1}, 0, std::min(mqkv_loc / 128u, 24u), SobHandle{}, s_cm, 0xa, cm_h);

        const auto s_ik = pbm->alloc_sob();
        DirectTpcTensor t_ik[4] = {
            tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 128u, 1u),
            tpc_tensor_1d(w.idx_k_norm_w, DType::BF16, 128u),
            tpc_tensor_1d(w.idx_k_norm_b, DType::BF16, 128u),
            tpc_tensor_2d(ik_base + uint64_t(pos) * 128ull * 2ull, DType::BF16, 128u, 1u),
        };
        const AddrPatchHandle ik_h[4] = {entry.h_ikw_0, entry.h_kn_w, entry.h_kn_b, entry.h_ik_0};
        pbm->tpc(k_.layernorm, t_ik, s_idx_eps, {1u, 1, 1, 1, 1}, 0, 1u, s_cm, s_ik, 0xa, ik_h);

        const auto s_qin = pbm->alloc_sob();
        DirectTpcTensor t_qin[4] = {
            tpc_tensor_2d(sc_.x_attn + uint64_t(t) * H * 2ull, DType::BF16, H, 1u),
            tpc_tensor_1d(w.idx_q_norm_w, DType::BF16, H),
            tpc_tensor_1d(w.idx_q_norm_b, DType::BF16, H),
            tpc_tensor_2d(sc_.idx_q_in, DType::BF16, H, 1u),
        };
        const AddrPatchHandle qin_h[4] = {entry.h_x_attn, entry.h_qn_w, entry.h_qn_b, AddrPatchHandle{}};
        pbm->tpc(k_.layernorm, t_qin, s_idx_eps, {1u, 1, 1, 1, 1}, 0, 1u, s_ik, s_qin, 0xa, qin_h);
        const auto s_iq = pbm->alloc_sob();
        const std::array<AddrPatchHandle, 4> wq_h = {AddrPatchHandle{}, entry.h_wq, AddrPatchHandle{}, AddrPatchHandle{}};
        pbm->mme(require_mme("m5_t1_idx_wq"), sc_.idx_q_in, w.idx_wq, sc_.idx_iq, s_qin, s_iq, wq_h);

        const auto pp_d1 = compute_m5_idx_sram_pingpong(rt_->sram_base(), rt_->sram_usable(), sc_.idx_raw_f32);
        std::vector<uint32_t> chunk_offs(chunks.size(), 0u);
        uint32_t off_k_acc = 0u;
        for (size_t ci = 0; ci < chunks.size(); ++ci) { chunk_offs[ci] = off_k_acc; off_k_acc += chunks[ci]; }
        const uint32_t kMaxD1PpChunks = 14u;
        SobHandle s_cur = s_iq;
        for (size_t c_begin = 0; c_begin < chunks.size(); c_begin += kMaxD1PpChunks) {
            const uint32_t m = uint32_t(std::min<size_t>(kMaxD1PpChunks, chunks.size() - c_begin));
            const bool is_first = (c_begin == 0u);
            const bool is_last = (c_begin + m == chunks.size());
            const SobHandle s_init = is_first ? s_cur : SobHandle{};
            if (!is_first) {
                pbm.reset();
                sp->prepare();
                entry.plans.push_back(std::move(sp));
                sp = std::make_unique<DirectPlan>(*rt_);
                sp->set_tpc_merge(true);
                sp->set_tpc_lean(true);
                sp->set_mme_merge(true);
                pbm = std::make_unique<PlanBuilder>(*sp);
            }
            const auto cur_h_ikw = pbm->alloc_addr_patch();
            const auto cur_h_pos = pbm->alloc_addr_patch();
            entry.h_ikw_plan.push_back(cur_h_ikw);
            entry.h_pos_plan.push_back(cur_h_pos);
            if (pp_d1.enabled && m >= 2u) {
                const SobHandle sob_m[2] = {pbm->alloc_sob(), pbm->alloc_sob()};
                const SobHandle sob_r[2] = {
                    (m > 2u) ? pbm->alloc_sob() : SobHandle{},
                    (m > 3u) ? pbm->alloc_sob() : SobHandle{},
                };
                const SobHandle s_done = is_last ? pbm->alloc_sob() : SobHandle{};
                auto emit_m = [&](uint32_t w_i) {
                    const uint32_t bi = w_i & 1u;
                    const int fb = (bi == 0u) ? 3 : 2;
                    const uint32_t csz = chunks[c_begin + w_i];
                    const uint32_t ok = chunk_offs[c_begin + w_i];
                    const auto h_c = pbm->alloc_addr_patch();
                    entry.h_ik_chunks.push_back(h_c);
                    entry.h_ik_plan_idx.push_back(entry.plans.size());
                    const std::array<AddrPatchHandle, 4> sc_h = {AddrPatchHandle{}, h_c, AddrPatchHandle{}, AddrPatchHandle{}};
                    pbm->mme(require_mme("m5_d1_idx_sc_" + std::to_string(csz)),
                             sc_.idx_iq, ik_base + uint64_t(ok) * 128ull * 2ull,
                             pp_d1.buf[bi], (w_i < 2u) ? s_init : sob_r[bi], sob_m[bi], sc_h, 0u, fb);
                };
                auto emit_t = [&](uint32_t w_i) {
                    const uint32_t bi = w_i & 1u;
                    const int fb = (bi == 0u) ? 3 : 2;
                    const uint32_t csz = chunks[c_begin + w_i];
                    const uint32_t ok = chunk_offs[c_begin + w_i];
                    const uint32_t s_idx_p[2] = {f32_bits(idx_ws), ok};
                    DirectTpcTensor t_is[5] = {
                        tpc_tensor_3d(pp_d1.buf[bi], DType::F32, csz, cfg_.index_heads, 1u),
                        tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 132u, 1u),
                        tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                        tpc_tensor_2d(sc_.idx_sc_u16 + uint64_t(ok) * 2ull, DType::I16, csz, 1u),
                        tpc_tensor_2d(sc_.idx_tile_max_u16 + uint64_t(ok / 128u) * 2ull, DType::I16, csz / 128u, 1u),
                    };
                    const AddrPatchHandle ish[5] = {AddrPatchHandle{}, cur_h_ikw, cur_h_pos, AddrPatchHandle{}, AddrPatchHandle{}};
                    pbm->tpc(k_.idx_score, t_is, s_idx_p, {csz / 128u, 1, 1, 1, 1}, 0, 24u,
                             sob_m[bi], (w_i + 2u < m) ? sob_r[bi] : s_done, 0xa, ish, {}, fb);
                };
                emit_m(0u);
                for (uint32_t w_i = 0u; w_i < m; ++w_i) {
                    if (w_i + 1u < m) emit_m(w_i + 1u);
                    emit_t(w_i);
                }
                s_cur = s_done;
            } else {
                SobHandle sc_l = s_init;
                for (uint32_t w_i = 0u; w_i < m; ++w_i) {
                    const uint32_t csz = chunks[c_begin + w_i];
                    const uint32_t ok = chunk_offs[c_begin + w_i];
                    const uint64_t raw_buf = pp_d1.enabled ? pp_d1.buf[0] : sc_.idx_raw_f32;
                    const auto h_c = pbm->alloc_addr_patch();
                    entry.h_ik_chunks.push_back(h_c);
                    entry.h_ik_plan_idx.push_back(entry.plans.size());
                    const auto s_raw = pbm->alloc_sob();
                    const std::array<AddrPatchHandle, 4> sc_h = {AddrPatchHandle{}, h_c, AddrPatchHandle{}, AddrPatchHandle{}};
                    pbm->mme(require_mme("m5_d1_idx_sc_" + std::to_string(csz)),
                             sc_.idx_iq, ik_base + uint64_t(ok) * 128ull * 2ull,
                             raw_buf, sc_l, s_raw, sc_h);
                    const SobHandle s_sc = (is_last || w_i + 1u < m) ? pbm->alloc_sob() : SobHandle{};
                    const uint32_t s_idx_p[2] = {f32_bits(idx_ws), ok};
                    DirectTpcTensor t_is[5] = {
                        tpc_tensor_3d(raw_buf, DType::F32, csz, cfg_.index_heads, 1u),
                        tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 132u, 1u),
                        tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                        tpc_tensor_2d(sc_.idx_sc_u16 + uint64_t(ok) * 2ull, DType::I16, csz, 1u),
                        tpc_tensor_2d(sc_.idx_tile_max_u16 + uint64_t(ok / 128u) * 2ull, DType::I16, csz / 128u, 1u),
                    };
                    const AddrPatchHandle ish[5] = {AddrPatchHandle{}, cur_h_ikw, cur_h_pos, AddrPatchHandle{}, AddrPatchHandle{}};
                    pbm->tpc(k_.idx_score, t_is, s_idx_p, {csz / 128u, 1, 1, 1, 1}, 0, 24u, s_raw, s_sc, 0xa, ish);
                    sc_l = s_sc;
                }
                s_cur = sc_l;
            }
        }

        // 24-TPC Decode Top-2048: 4x VPU radix (lo -> hist -> lo -> hist -> lo) -> bm -> emit
        SobHandle s_tk_prev = s_cur;
        for (uint32_t pass = 0; pass < 4u; ++pass) {
            const uint64_t part_in = (pass & 1u) ? sc_.idx_topk_hist : sc_.idx_topk_lo;
            const uint64_t part_out = (pass & 1u) ? sc_.idx_topk_lo : sc_.idx_topk_hist;
            const auto s_next = pbm->alloc_sob();
            DirectTpcTensor t_r[4] = {
                tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, off_k_total, 1u),
                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, off_k_total / 128u, 1u),
                tpc_tensor_3d(part_in, DType::I32, 64u, 24u, 1u),
                tpc_tensor_3d(part_out, DType::I32, 64u, 24u, 1u),
            };
            const uint32_t s_pass[1] = {pass};
            pbm->tpc(k_.idx_topk2048_dec_vpu_radix, t_r, s_pass, {24u, 1, 1, 1, 1}, 0, 24u, s_tk_prev, s_next);
            s_tk_prev = s_next;
        }
        const auto s_bm = pbm->alloc_sob();
        {
            DirectTpcTensor t_bm[4] = {
                tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, off_k_total, 1u),
                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, off_k_total / 128u, 1u),
                tpc_tensor_3d(sc_.idx_topk_lo, DType::I32, 64u, 24u, 1u),
                tpc_tensor_2d(sc_.idx_bm, DType::F32, off_k_total / 16u, 1u),
            };
            pbm->tpc(k_.idx_topk2048_dec_vpu_bm, t_bm, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_tk_prev, s_bm);
        }
        const auto s_tk = pbm->alloc_sob();
        {
            DirectTpcTensor t_em[4] = {
                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, off_k_total / 128u, 1u),
                tpc_tensor_3d(sc_.idx_topk_lo, DType::I32, 64u, 24u, 1u),
                tpc_tensor_2d(sc_.idx_bm, DType::F32, off_k_total / 16u, 1u),
                tpc_tensor_1d(sc_.idx_sel_i32, DType::I32, 2048u),
            };
            pbm->tpc(k_.idx_topk2048_dec_vpu_emit, t_em, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_bm, s_tk);
        }

        const auto s_gt = pbm->alloc_sob();
        entry.h_k_tail = pbm->alloc_addr_patch();
        entry.h_v_tail = pbm->alloc_addr_patch();
        const AddrPatchHandle gt_h[5] = {entry.h_k_tail, entry.h_v_tail, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
        DirectTpcTensor t_gt[5] = {
            tpc_tensor_2d(k_base, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(v_base, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(sc_.idx_sel_i32, DType::I32, 2048u, 1u),
            tpc_tensor_3d(sc_.mqa_k_sel, DType::BF16, D, 2048u, 1u),
            tpc_tensor_3d(sc_.mqa_v_sel, DType::BF16, D, 2048u, 1u),
        };
        pbm->tpc(k_.mqa_gather_kv, t_gt, {}, {128u, 1, 1, 1, 1}, 0, 24u, s_tk, s_gt, 0xa, gt_h);
        const auto s_qk = pbm->alloc_sob();
        entry.h_q_tail = pbm->alloc_addr_patch();
        const std::array<AddrPatchHandle, 4> qk_h = {entry.h_q_tail, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
        pbm->mme(require_mme(m5_mme_mqa_attn(tp_world_, "qk", 2048u)),
                 sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull,
                 sc_.mqa_k_sel, sc_.mqa_scores_f32, s_gt, s_qk, qk_h);
        const auto s_sm = pbm->alloc_sob();
        entry.h_pos_tail = pbm->alloc_addr_patch();
        DirectTpcTensor t_sm[3] = {
            tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, 2048u, NH_loc, 1u),
            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
            tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, 2048u, NH_loc, 1u),
        };
        const AddrPatchHandle smh[3] = {AddrPatchHandle{}, entry.h_pos_tail, AddrPatchHandle{}};
        pbm->tpc(k_.mqa_softmax, t_sm, s_sm_uncausal, {NH_loc, 1, 1, 1, 1}, 0, NH_loc, s_qk, s_sm, 0xa, smh);
        entry.h_o_tail = pbm->alloc_addr_patch();
        const std::array<AddrPatchHandle, 4> pv_h = {AddrPatchHandle{}, AddrPatchHandle{}, entry.h_o_tail, AddrPatchHandle{}};
        pbm->mme(require_mme(m5_mme_mqa_attn(tp_world_, "pv", 2048u)),
                 sc_.mqa_probs_bf16, sc_.mqa_v_sel,
                 sc_.mqa_o + uint64_t(t) * uint64_t(mq_loc) * 2ull, s_sm, SobHandle{}, pv_h);
        pbm.reset();
        sp->prepare();
        entry.plans.push_back(std::move(sp));
    }

    // Patch ALL dynamic addresses for this (sl, mi, t, pos) call.
    const uint64_t k_base = k_slice_addr(sl, mi);
    const uint64_t v_base = v_slice_addr(sl, mi);
    const uint64_t ik_base = ik_slice_addr(sl, mi);
    const uint64_t p_tok_addr = sc_.pos0 + uint64_t(t) * 256ull;

    patch_addr(*entry.plans[0], entry.h_qkv, sc_.mqa_qkv + uint64_t(t) * uint64_t(mqkv_loc) * 2ull);
    patch_addr(*entry.plans[0], entry.h_pos_0, p_tok_addr);
    patch_addr(*entry.plans[0], entry.h_q_0, sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull);
    patch_addr(*entry.plans[0], entry.h_k_0, k_base);
    patch_addr(*entry.plans[0], entry.h_v_0, v_base);
    patch_addr(*entry.plans[0], entry.h_ikw_0, sc_.idx_ikw + uint64_t(t) * 132ull * 2ull);
    patch_addr(*entry.plans[0], entry.h_kn_w, w.idx_k_norm_w);
    patch_addr(*entry.plans[0], entry.h_kn_b, w.idx_k_norm_b);
    patch_addr(*entry.plans[0], entry.h_ik_0, ik_base + uint64_t(pos) * 128ull * 2ull);
    patch_addr(*entry.plans[0], entry.h_x_attn, sc_.x_attn + uint64_t(t) * H * 2ull);
    patch_addr(*entry.plans[0], entry.h_qn_w, w.idx_q_norm_w);
    patch_addr(*entry.plans[0], entry.h_qn_b, w.idx_q_norm_b);
    patch_addr(*entry.plans[0], entry.h_wq, w.idx_wq);

    for (size_t si = 0; si < entry.plans.size(); ++si) {
        if (entry.h_ikw_plan[si].valid()) {
            patch_addr(*entry.plans[si], entry.h_ikw_plan[si], sc_.idx_ikw + uint64_t(t) * 132ull * 2ull);
            patch_addr(*entry.plans[si], entry.h_pos_plan[si], p_tok_addr);
        }
    }
    uint32_t off_k = 0;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        patch_addr(*entry.plans[entry.h_ik_plan_idx[ci]], entry.h_ik_chunks[ci],
                   ik_base + uint64_t(off_k) * 128ull * 2ull);
        off_k += chunks[ci];
    }
    patch_addr(*entry.plans.back(), entry.h_k_tail, k_base);
    patch_addr(*entry.plans.back(), entry.h_v_tail, v_base);
    patch_addr(*entry.plans.back(), entry.h_q_tail, sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull);
    patch_addr(*entry.plans.back(), entry.h_pos_tail, p_tok_addr);
    patch_addr(*entry.plans.back(), entry.h_o_tail, sc_.mqa_o + uint64_t(t) * uint64_t(mq_loc) * 2ull);

    if (rt_->device_tick_enabled()) {
        const std::string tag = "m5_mqa_dsa_m" + std::to_string(mi) + "_t" + std::to_string(t);
        for (auto& pl : entry.plans) pl->rebind_tick_slots(tag);
    }

    for (auto& pl : entry.plans) cur_seg.push_back(pl.get());
    if (tp_world_ > 1) {
        segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
        cur_seg.clear();
        run_tp_segments(segs);
        segs.clear();
    } else {
        rt_->run_chain(cur_seg);
        cur_seg.clear();
    }
}

void Mistral5Engine::emit_mqa_verify4_dsa(uint32_t sl, uint32_t mi, uint32_t t_base, uint32_t pos0,
                                          std::vector<DirectPlan*>& cur_seg, std::vector<TpSegment>& segs) {
    ScopedM5PlanPin pin(this, grp_bit(kGrpDsaVerify4));
    const auto& w = mqa_layer_weights(mi);
    const uint32_t H = cfg_.hidden;
    const uint32_t D = cfg_.head_dim;
    const uint32_t NH_loc = mqa_heads_loc();
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t mqkv_loc = mqa_qkv_loc();
    const uint32_t avail_last = pos0 + 4u;
    const auto pp_t4 = compute_m5_idx_sram_pingpong(rt_->sram_base(), rt_->sram_usable(), sc_.idx_raw_f32);
    const auto chunks = pp_t4.enabled ? m5_idx_chunks_capped(avail_last, 32768u) : idx_chunks_for(avail_last);
    uint32_t S_total = 0;
    for (uint32_t csz : chunks) S_total += csz;

    if (!dsa_verify4_shared_) dsa_verify4_shared_ = std::make_unique<M5CachedDsaVerify4>();
    auto& entry = *dsa_verify4_shared_;
    if (entry.chunks_sig != S_total) {
        // Free old code_pool BEFORE allocating the new multi-plan set.
        entry.plans.clear();
        entry.h_ikw_plan.clear();
        entry.h_pos_plan.clear();
        entry.h_ik_chunks.clear();
        entry.h_ik_plan_idx.clear();
        entry.h_qkv = AddrPatchHandle{};
        entry.h_pos_0 = AddrPatchHandle{};
        entry.h_q_0 = AddrPatchHandle{};
        entry.h_k_0 = AddrPatchHandle{};
        entry.h_v_0 = AddrPatchHandle{};
        entry.h_ikw_0 = AddrPatchHandle{};
        entry.h_kn_w = AddrPatchHandle{};
        entry.h_kn_b = AddrPatchHandle{};
        entry.h_ik_0 = AddrPatchHandle{};
        entry.h_x_attn = AddrPatchHandle{};
        entry.h_qn_w = AddrPatchHandle{};
        entry.h_qn_b = AddrPatchHandle{};
        entry.h_wq = AddrPatchHandle{};
        entry.h_k_tail = AddrPatchHandle{};
        entry.h_v_tail = AddrPatchHandle{};
        entry.h_pos_tail = AddrPatchHandle{};
        entry.h_q_tail = AddrPatchHandle{};
        entry.h_o_tail = AddrPatchHandle{};
        entry.chunks_sig = S_total;
        entry.h_ik_chunks.reserve(chunks.size());

        const uint32_t s_idx_eps[1] = {f32_bits(cfg_.indexer_norm_eps)};
        const float idx_ws = float(1.0 / (std::sqrt(double(cfg_.index_head_dim)) * std::sqrt(double(cfg_.index_heads))));
        const uint32_t s_sm_uncausal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 0u};
        const uint64_t p_tok_addr = sc_.pos0 + uint64_t(t_base) * 256ull;
        const uint64_t k_base = k_slice_addr(sl, mi);
        const uint64_t v_base = v_slice_addr(sl, mi);
        const uint64_t ik_base = ik_slice_addr(sl, mi);

        auto sp = std::make_unique<DirectPlan>(*rt_);
        sp->set_tpc_merge(true);
        sp->set_tpc_lean(true);
        sp->set_mme_merge(true);
        auto pbm = std::make_unique<PlanBuilder>(*sp);
        entry.h_qkv = pbm->alloc_addr_patch();
        entry.h_pos_0 = pbm->alloc_addr_patch();
        entry.h_q_0 = pbm->alloc_addr_patch();
        entry.h_k_0 = pbm->alloc_addr_patch();
        entry.h_v_0 = pbm->alloc_addr_patch();
        entry.h_ikw_0 = pbm->alloc_addr_patch();
        entry.h_kn_w = pbm->alloc_addr_patch();
        entry.h_kn_b = pbm->alloc_addr_patch();
        entry.h_ik_0 = pbm->alloc_addr_patch();
        entry.h_x_attn = pbm->alloc_addr_patch();
        entry.h_qn_w = pbm->alloc_addr_patch();
        entry.h_qn_b = pbm->alloc_addr_patch();
        entry.h_wq = pbm->alloc_addr_patch();

        const auto s_cm = pbm->alloc_sob();
        DirectTpcTensor t_cm[5] = {
            tpc_tensor_2d(sc_.mqa_qkv + uint64_t(t_base) * uint64_t(mqkv_loc) * 2ull, DType::BF16, mqkv_loc, 4u),
            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
            tpc_tensor_2d(sc_.mqa_q + uint64_t(t_base) * uint64_t(mq_loc) * 2ull, DType::BF16, mq_loc, 4u),
            tpc_tensor_2d(k_base, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(v_base, DType::BF16, D, kv_cap_),
        };
        const AddrPatchHandle cm_h[5] = {entry.h_qkv, entry.h_pos_0, entry.h_q_0, entry.h_k_0, entry.h_v_0};
        const uint32_t s_cm_nv[1] = {0u};
        pbm->tpc(k_.mqa_qkv_commit, t_cm, s_cm_nv, {mqkv_loc / 128u, 4u, 1, 1, 1}, 0, 24u, SobHandle{}, s_cm, 0xa, cm_h);

        const auto s_ik = pbm->alloc_sob();
        DirectTpcTensor t_ik[4] = {
            tpc_tensor_strided(sc_.idx_ikw + uint64_t(t_base) * 132ull * 2ull, DType::BF16, 2,
                               {128u, 4u, 1, 1, 1}, {1u, 132u, 0, 0, 0}),
            tpc_tensor_1d(w.idx_k_norm_w, DType::BF16, 128u),
            tpc_tensor_1d(w.idx_k_norm_b, DType::BF16, 128u),
            tpc_tensor_2d(ik_base + uint64_t(pos0) * 128ull * 2ull, DType::BF16, 128u, 4u),
        };
        const AddrPatchHandle ik_h[4] = {entry.h_ikw_0, entry.h_kn_w, entry.h_kn_b, entry.h_ik_0};
        pbm->tpc(k_.layernorm, t_ik, s_idx_eps, {4u, 1, 1, 1, 1}, 0, 4u, s_cm, s_ik, 0xa, ik_h);

        const auto s_qin = pbm->alloc_sob();
        DirectTpcTensor t_qin[4] = {
            tpc_tensor_2d(sc_.x_attn + uint64_t(t_base) * H * 2ull, DType::BF16, H, 4u),
            tpc_tensor_1d(w.idx_q_norm_w, DType::BF16, H),
            tpc_tensor_1d(w.idx_q_norm_b, DType::BF16, H),
            tpc_tensor_2d(sc_.idx_q_in, DType::BF16, H, 4u),
        };
        const AddrPatchHandle qin_h[4] = {entry.h_x_attn, entry.h_qn_w, entry.h_qn_b, AddrPatchHandle{}};
        pbm->tpc(k_.layernorm, t_qin, s_idx_eps, {4u, 1, 1, 1, 1}, 0, 4u, s_ik, s_qin, 0xa, qin_h);
        const auto s_iq = pbm->alloc_sob();
        const std::array<AddrPatchHandle, 4> wq_h = {AddrPatchHandle{}, entry.h_wq, AddrPatchHandle{}, AddrPatchHandle{}};
        pbm->mme(require_mme("m5_t4_idx_wq"), sc_.idx_q_in, w.idx_wq, sc_.idx_iq, s_qin, s_iq, wq_h);

        std::vector<uint32_t> chunk_offs(chunks.size(), 0u);
        uint32_t off_k_acc = 0u;
        for (size_t ci = 0; ci < chunks.size(); ++ci) { chunk_offs[ci] = off_k_acc; off_k_acc += chunks[ci]; }
        const uint32_t kMaxT4PpChunks = 12u;
        SobHandle s_cur = s_iq;
        for (size_t c_begin = 0; c_begin < chunks.size(); c_begin += kMaxT4PpChunks) {
            const uint32_t m = uint32_t(std::min<size_t>(kMaxT4PpChunks, chunks.size() - c_begin));
            const bool is_first = (c_begin == 0u);
            const bool is_last = (c_begin + m == chunks.size());
            const SobHandle s_init = is_first ? s_cur : SobHandle{};
            if (!is_first) {
                pbm.reset();
                sp->prepare();
                entry.plans.push_back(std::move(sp));
                sp = std::make_unique<DirectPlan>(*rt_);
                sp->set_tpc_merge(true);
                sp->set_tpc_lean(true);
                sp->set_mme_merge(true);
                pbm = std::make_unique<PlanBuilder>(*sp);
            }
            const auto cur_h_ikw = pbm->alloc_addr_patch();
            const auto cur_h_pos = pbm->alloc_addr_patch();
            entry.h_ikw_plan.push_back(cur_h_ikw);
            entry.h_pos_plan.push_back(cur_h_pos);
            if (pp_t4.enabled && m >= 2u) {
                const SobHandle sob_m[2] = {pbm->alloc_sob(), pbm->alloc_sob()};
                const SobHandle sob_r[2] = {
                    (m > 2u) ? pbm->alloc_sob() : SobHandle{},
                    (m > 3u) ? pbm->alloc_sob() : SobHandle{},
                };
                const SobHandle s_done = is_last ? pbm->alloc_sob() : SobHandle{};
                auto emit_m = [&](uint32_t w_i) {
                    const uint32_t bi = w_i & 1u;
                    const int fb = (bi == 0u) ? 3 : 2;
                    const uint32_t csz = chunks[c_begin + w_i];
                    const uint32_t ok = chunk_offs[c_begin + w_i];
                    const auto h_c = pbm->alloc_addr_patch();
                    entry.h_ik_chunks.push_back(h_c);
                    entry.h_ik_plan_idx.push_back(entry.plans.size());
                    const std::array<AddrPatchHandle, 4> sc_h = {AddrPatchHandle{}, h_c, AddrPatchHandle{}, AddrPatchHandle{}};
                    pbm->mme(require_mme("m5_t4_idx_sc_" + std::to_string(csz)),
                             sc_.idx_iq, ik_base + uint64_t(ok) * 128ull * 2ull,
                             pp_t4.buf[bi], (w_i < 2u) ? s_init : sob_r[bi], sob_m[bi], sc_h, 0u, fb);
                };
                auto emit_t = [&](uint32_t w_i) {
                    const uint32_t bi = w_i & 1u;
                    const int fb = (bi == 0u) ? 3 : 2;
                    const uint32_t csz = chunks[c_begin + w_i];
                    const uint32_t ok = chunk_offs[c_begin + w_i];
                    const uint32_t s_idx_p[2] = {f32_bits(idx_ws), ok};
                    DirectTpcTensor t_is[5] = {
                        tpc_tensor_3d(pp_t4.buf[bi], DType::F32, csz, cfg_.index_heads, 4u),
                        tpc_tensor_2d(sc_.idx_ikw + uint64_t(t_base) * 132ull * 2ull, DType::BF16, 132u, 4u),
                        tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                        tpc_tensor_strided(sc_.idx_sc_u16 + uint64_t(ok) * 2ull, DType::I16, 2,
                                           {csz, 4u, 1, 1, 1}, {1u, S_total, 0, 0, 0}),
                        tpc_tensor_strided(sc_.idx_tile_max_u16 + uint64_t(ok / 128u) * 2ull, DType::I16, 2,
                                           {csz / 128u, 4u, 1, 1, 1}, {1u, S_total / 128u, 0, 0, 0}),
                    };
                    const AddrPatchHandle ish[5] = {AddrPatchHandle{}, cur_h_ikw, cur_h_pos, AddrPatchHandle{}, AddrPatchHandle{}};
                    pbm->tpc(k_.idx_score, t_is, s_idx_p, {csz / 128u, 4u, 1, 1, 1}, 0, 24u,
                             sob_m[bi], (w_i + 2u < m) ? sob_r[bi] : s_done, 0xa, ish, {}, fb);
                };
                emit_m(0u);
                for (uint32_t w_i = 0u; w_i < m; ++w_i) {
                    if (w_i + 1u < m) emit_m(w_i + 1u);
                    emit_t(w_i);
                }
                s_cur = s_done;
            } else {
                SobHandle sc_l = s_init;
                for (uint32_t w_i = 0u; w_i < m; ++w_i) {
                    const uint32_t csz = chunks[c_begin + w_i];
                    const uint32_t ok = chunk_offs[c_begin + w_i];
                    const uint64_t raw_buf = pp_t4.enabled ? pp_t4.buf[0] : sc_.idx_raw_f32;
                    const auto h_c = pbm->alloc_addr_patch();
                    entry.h_ik_chunks.push_back(h_c);
                    entry.h_ik_plan_idx.push_back(entry.plans.size());
                    const auto s_raw = pbm->alloc_sob();
                    const std::array<AddrPatchHandle, 4> sc_h = {AddrPatchHandle{}, h_c, AddrPatchHandle{}, AddrPatchHandle{}};
                    pbm->mme(require_mme("m5_t4_idx_sc_" + std::to_string(csz)),
                             sc_.idx_iq, ik_base + uint64_t(ok) * 128ull * 2ull,
                             raw_buf, sc_l, s_raw, sc_h);
                    const SobHandle s_sc = (is_last || w_i + 1u < m) ? pbm->alloc_sob() : SobHandle{};
                    const uint32_t s_idx_p[2] = {f32_bits(idx_ws), ok};
                    DirectTpcTensor t_is[5] = {
                        tpc_tensor_3d(raw_buf, DType::F32, csz, cfg_.index_heads, 4u),
                        tpc_tensor_2d(sc_.idx_ikw + uint64_t(t_base) * 132ull * 2ull, DType::BF16, 132u, 4u),
                        tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                        tpc_tensor_strided(sc_.idx_sc_u16 + uint64_t(ok) * 2ull, DType::I16, 2,
                                           {csz, 4u, 1, 1, 1}, {1u, S_total, 0, 0, 0}),
                        tpc_tensor_strided(sc_.idx_tile_max_u16 + uint64_t(ok / 128u) * 2ull, DType::I16, 2,
                                           {csz / 128u, 4u, 1, 1, 1}, {1u, S_total / 128u, 0, 0, 0}),
                    };
                    const AddrPatchHandle ish[5] = {AddrPatchHandle{}, cur_h_ikw, cur_h_pos, AddrPatchHandle{}, AddrPatchHandle{}};
                    pbm->tpc(k_.idx_score, t_is, s_idx_p, {csz / 128u, 4u, 1, 1, 1}, 0, 24u, s_raw, s_sc, 0xa, ish);
                    sc_l = s_sc;
                }
                s_cur = sc_l;
            }
        }

        // Batched T=4, W=6 pure-VPU top-2048: 4x radix (lo -> hist -> lo -> hist -> lo) -> bm -> emit
        SobHandle s_tk_prev = s_cur;
        for (uint32_t pass = 0; pass < 4u; ++pass) {
            const uint64_t part_in = (pass & 1u) ? sc_.idx_topk_hist : sc_.idx_topk_lo;
            const uint64_t part_out = (pass & 1u) ? sc_.idx_topk_lo : sc_.idx_topk_hist;
            const auto s_next = pbm->alloc_sob();
            DirectTpcTensor t_r[4] = {
                tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, S_total, 4u),
                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, S_total / 128u, 4u),
                tpc_tensor_3d(part_in, DType::I32, 64u, 6u, 4u),
                tpc_tensor_3d(part_out, DType::I32, 64u, 6u, 4u),
            };
            const uint32_t s_pass[1] = {pass};
            pbm->tpc(k_.idx_topk2048_dec_vpu_radix, t_r, s_pass, {24u, 1, 1, 1, 1}, 0, 24u, s_tk_prev, s_next);
            s_tk_prev = s_next;
        }
        const auto s_bm = pbm->alloc_sob();
        {
            DirectTpcTensor t_bm[4] = {
                tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, S_total, 4u),
                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, S_total / 128u, 4u),
                tpc_tensor_3d(sc_.idx_topk_lo, DType::I32, 64u, 6u, 4u),
                tpc_tensor_2d(sc_.idx_bm, DType::F32, S_total / 16u, 4u),
            };
            pbm->tpc(k_.idx_topk2048_dec_vpu_bm, t_bm, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_tk_prev, s_bm);
        }
        const auto s_tk = pbm->alloc_sob();
        {
            DirectTpcTensor t_em[4] = {
                tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, S_total / 128u, 4u),
                tpc_tensor_3d(sc_.idx_topk_lo, DType::I32, 64u, 6u, 4u),
                tpc_tensor_2d(sc_.idx_bm, DType::F32, S_total / 16u, 4u),
                tpc_tensor_2d(sc_.idx_sel_i32, DType::I32, 2048u, 4u),
            };
            pbm->tpc(k_.idx_topk2048_dec_vpu_emit, t_em, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_bm, s_tk);
        }

        const auto s_gt = pbm->alloc_sob();
        entry.h_k_tail = pbm->alloc_addr_patch();
        entry.h_v_tail = pbm->alloc_addr_patch();
        const AddrPatchHandle gt_h[5] = {entry.h_k_tail, entry.h_v_tail, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
        DirectTpcTensor t_gt[5] = {
            tpc_tensor_2d(k_base, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(v_base, DType::BF16, D, kv_cap_),
            tpc_tensor_2d(sc_.idx_sel_i32, DType::I32, 2048u, 4u),
            tpc_tensor_3d(sc_.mqa_k_sel, DType::BF16, D, 2048u, 4u),
            tpc_tensor_3d(sc_.mqa_v_sel, DType::BF16, D, 2048u, 4u),
        };
        pbm->tpc(k_.mqa_gather_kv, t_gt, {}, {128u * 4u, 1, 1, 1, 1}, 0, 24u, s_tk, s_gt, 0xa, gt_h);

        // Wave V2.1b: one 3D batched QK (B=4 tokens) replaces the 4 per-token MMEs.
        entry.h_q_tail = pbm->alloc_addr_patch();
        const auto s_qk = pbm->alloc_sob();
        pbm->mme(require_mme(m5_mme_mqa_attn_batched(tp_world_, 4u, "qk", 2048u)),
                 sc_.mqa_q + uint64_t(t_base) * uint64_t(mq_loc) * 2ull,
                 sc_.mqa_k_sel, sc_.mqa_scores_f32, s_gt, s_qk,
                 {entry.h_q_tail, AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}});
        const auto s_sm = pbm->alloc_sob();
        entry.h_pos_tail = pbm->alloc_addr_patch();
        DirectTpcTensor t_sm[3] = {
            tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, 2048u, NH_loc * 4u, 1u),
            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
            tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, 2048u, NH_loc * 4u, 1u),
        };
        const AddrPatchHandle smh[3] = {AddrPatchHandle{}, entry.h_pos_tail, AddrPatchHandle{}};
        pbm->tpc(k_.mqa_softmax, t_sm, s_sm_uncausal, {NH_loc * 4u, 1, 1, 1, 1}, 0, std::min(NH_loc * 4u, 24u), s_qk, s_sm, 0xa, smh);
        // Wave V2.1b: one 3D batched PV (B=4 tokens) replaces the 4 per-token MMEs.
        entry.h_o_tail = pbm->alloc_addr_patch();
        pbm->mme(require_mme(m5_mme_mqa_attn_batched(tp_world_, 4u, "pv", 2048u)),
                 sc_.mqa_probs_bf16, sc_.mqa_v_sel,
                 sc_.mqa_o + uint64_t(t_base) * uint64_t(mq_loc) * 2ull,
                 s_sm, SobHandle{},
                 {AddrPatchHandle{}, AddrPatchHandle{}, entry.h_o_tail, AddrPatchHandle{}});
        pbm.reset();
        sp->prepare();
        entry.plans.push_back(std::move(sp));
    }

    // Patch ALL dynamic addresses for this (sl, mi, t_base, pos0) call.
    const uint64_t k_base = k_slice_addr(sl, mi);
    const uint64_t v_base = v_slice_addr(sl, mi);
    const uint64_t ik_base = ik_slice_addr(sl, mi);
    const uint64_t p_tok_addr = sc_.pos0 + uint64_t(t_base) * 256ull;

    patch_addr(*entry.plans[0], entry.h_qkv, sc_.mqa_qkv + uint64_t(t_base) * uint64_t(mqkv_loc) * 2ull);
    patch_addr(*entry.plans[0], entry.h_pos_0, p_tok_addr);
    patch_addr(*entry.plans[0], entry.h_q_0, sc_.mqa_q + uint64_t(t_base) * uint64_t(mq_loc) * 2ull);
    patch_addr(*entry.plans[0], entry.h_k_0, k_base);
    patch_addr(*entry.plans[0], entry.h_v_0, v_base);
    patch_addr(*entry.plans[0], entry.h_ikw_0, sc_.idx_ikw + uint64_t(t_base) * 132ull * 2ull);
    patch_addr(*entry.plans[0], entry.h_kn_w, w.idx_k_norm_w);
    patch_addr(*entry.plans[0], entry.h_kn_b, w.idx_k_norm_b);
    patch_addr(*entry.plans[0], entry.h_ik_0, ik_base + uint64_t(pos0) * 128ull * 2ull);
    patch_addr(*entry.plans[0], entry.h_x_attn, sc_.x_attn + uint64_t(t_base) * H * 2ull);
    patch_addr(*entry.plans[0], entry.h_qn_w, w.idx_q_norm_w);
    patch_addr(*entry.plans[0], entry.h_qn_b, w.idx_q_norm_b);
    patch_addr(*entry.plans[0], entry.h_wq, w.idx_wq);

    for (size_t si = 0; si < entry.plans.size(); ++si) {
        if (entry.h_ikw_plan[si].valid()) {
            patch_addr(*entry.plans[si], entry.h_ikw_plan[si], sc_.idx_ikw + uint64_t(t_base) * 132ull * 2ull);
            patch_addr(*entry.plans[si], entry.h_pos_plan[si], p_tok_addr);
        }
    }
    uint32_t off_k = 0;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
        patch_addr(*entry.plans[entry.h_ik_plan_idx[ci]], entry.h_ik_chunks[ci],
                   ik_base + uint64_t(off_k) * 128ull * 2ull);
        off_k += chunks[ci];
    }
    patch_addr(*entry.plans.back(), entry.h_k_tail, k_base);
    patch_addr(*entry.plans.back(), entry.h_v_tail, v_base);
    patch_addr(*entry.plans.back(), entry.h_pos_tail, p_tok_addr);
    patch_addr(*entry.plans.back(), entry.h_q_tail, sc_.mqa_q + uint64_t(t_base) * uint64_t(mq_loc) * 2ull);
    patch_addr(*entry.plans.back(), entry.h_o_tail, sc_.mqa_o + uint64_t(t_base) * uint64_t(mq_loc) * 2ull);

    if (rt_->device_tick_enabled()) {
        const std::string tag = "m5_mqa_dsa4_m" + std::to_string(mi) + "_t" + std::to_string(t_base);
        for (auto& pl : entry.plans) pl->rebind_tick_slots(tag);
    }

    for (auto& pl : entry.plans) cur_seg.push_back(pl.get());
    if (tp_world_ > 1) {
        segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
        cur_seg.clear();
        run_tp_segments(segs);
        segs.clear();
    } else {
        rt_->run_chain(cur_seg);
        cur_seg.clear();
    }
}

void Mistral5Engine::run_cached_decode(std::span<const uint32_t> slots_pad,
                                       std::span<const int32_t> tokens_pad,
                                       uint32_t n_real,
                                       std::vector<int32_t>* out_next,
                                       std::vector<float>* out_logits_batch) {
    const uint32_t T = uint32_t(tokens_pad.size());
    const uint32_t H = cfg_.hidden;
    const uint32_t V = cfg_.vocab;
    const uint32_t VH = V / 2;
    const uint32_t V_loc = vocab_loc();
    const uint32_t ar_moe_dim = cfg_.moe_latent + H;
    const bool is_tp = (tp_world_ > 1);
    const bool inplace_ag = is_tp && (T <= 8u);

    // 1. Single-call PDMA scatter upload for tokens_pad, pos_vals, and unified GDP state-bank indices.
    std::array<uint32_t, kMaxBatch> pos_vals{};
    std::array<int32_t, kMaxBatch> in_sb{};
    std::array<int32_t, kMaxBatch> out_sb{};
    std::vector<int> b_layer(max_slots_ + 1u, 0);
    for (uint32_t s = 0; s < max_slots_; ++s) b_layer[s] = slots_[s].state_bank;
    for (uint32_t t = 0; t < T; ++t) {
        pos_vals[t] = slots_[slots_pad[t]].pos;
        if (t < n_real) {
            const uint32_t sl = slots_pad[t];
            const int b_in = b_layer[sl];
            const int b_out = (b_in + 1) % M5SlotState::kStateBanks;
            in_sb[t] = int32_t(sb_index(sl, b_in));
            out_sb[t] = int32_t(sb_index(sl, b_out));
            b_layer[sl] = b_out;
        } else {
            in_sb[t] = int32_t(sb_index(dummy_slot_, 0));
            out_sb[t] = int32_t(sb_index(dummy_slot_, 1 + int(t % 4u)));
        }
    }
    std::vector<DirectRuntime::PdmaH2D> xfers;
    xfers.reserve(3u + size_t(T));
    xfers.push_back({tokens_pad.data(), sc_.tok_ids, T * 4u});
    xfers.push_back({in_sb.data(), sc_.gdp_in_sb, T * 4u});
    xfers.push_back({out_sb.data(), sc_.gdp_out_sb, T * 4u});
    for (uint32_t t = 0; t < T; ++t) {
        xfers.push_back({&pos_vals[t], sc_.pos0 + uint64_t(t) * 256ull, 4u});
    }
    rt_->pdma_h2d_scatter_sync(xfers);

    // 2. Ensure cached chain, patch dynamic MQA KV addresses, assemble chain/segments (0 GDP patches!).
    ScopedM5PlanPin dec_pin(this, grp_bit_idx(kGrpDecode0 + decode_bucket_idx(T)) | grp_bit(kGrpMqaTok) | grp_bit(kGrpDsaTok));
    auto& cc = ensure_decode_chain(T);
    std::vector<DirectPlan*> cur_seg;
    std::vector<TpSegment> segs;
    cur_seg.reserve(2u + cfg_.blocks * 3u + n_mqa_ * T);

    cur_seg.push_back(cc.embed.get());

    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        cur_seg.push_back(cc.pre_plans[b].get());
        if (cfg_.mixer_types[b] == M5MixerKind::SparseMQA) {
            const uint32_t mi = uint32_t(mqa_idx_[b]);
            uint32_t pair_slot = 0u;
            emit_mqa_tok_range(mi, 0u, T, slots_pad, std::span<const uint32_t>(pos_vals.data(), T), pair_slot, cur_seg, segs);
        }
        cur_seg.push_back(cc.post_mix_plans[b].get());
        if (is_tp) {
            const uint64_t mix_ag = cc.mix_ag_buf[b];
            const uint64_t mix_send = inplace_ag ? (mix_ag + uint64_t(tp_rank_) * size_t(T) * H * 2ull) : sc_.upd_a;
            segs.push_back(TpSegment{std::move(cur_seg), mix_send, sc_.ar_recv, size_t(T) * H, true, mix_ag});
            cur_seg.clear();
            if (cc.post_mix_ar_plans[b]) cur_seg.push_back(cc.post_mix_ar_plans[b].get());
        }
        if (cc.ffn_plans[b]) {
            cur_seg.push_back(cc.ffn_plans[b].get());
            if (is_tp) {
                const uint64_t ffn_ag = cc.ffn_ag_buf[b];
                if (cfg_.ffn_types[b] == M5FfnKind::Dense) {
                    const uint64_t dense_send = inplace_ag ? (ffn_ag + uint64_t(tp_rank_) * size_t(T) * H * 2ull) : sc_.upd_a;
                    segs.push_back(TpSegment{std::move(cur_seg), dense_send, sc_.ar_recv, size_t(T) * H, true, ffn_ag});
                } else {
                    const uint64_t moe_send = inplace_ag ? (ffn_ag + uint64_t(tp_rank_) * size_t(T) * ar_moe_dim * 2ull) : sc_.ar_send;
                    segs.push_back(TpSegment{std::move(cur_seg), moe_send, sc_.ar_recv, size_t(T) * ar_moe_dim, true, ffn_ag});
                }
                cur_seg.clear();
                if (cc.ffn_post_ar_plans[b]) cur_seg.push_back(cc.ffn_post_ar_plans[b].get());
            }
        }
    }
    for (const auto& lp : cc.lmhead_plans) cur_seg.push_back(lp.get());

    // 3. Execute entire 40-layer pass (TP=1 zero-comm chain, TP>1 Tier-2 HCL AG segments).
    if (is_tp) {
        segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
        run_tp_segments(segs);
    } else {
        rt_->run_chain(cur_seg);
    }

    // 4. Advance ONLY real slots 0..n_real-1 (never mutate dummy_slot_!).
    for (uint32_t i = 0; i < n_real; ++i) {
        const uint32_t sl = slots_pad[i];
        slots_[sl].state_bank = (slots_[sl].state_bank + 1) % M5SlotState::kStateBanks;
        slots_[sl].pos += 1u;
        slots_[sl].has_last_h = false;
    }

    // 5. Download requested outputs.
    if (is_tp) {
        if (out_logits_batch) {
            if (n_real == 1u) {
                comm_->all_gather(sc_.logits_lo, sc_.logits_full, V_loc, hcclFloat32);
                comm_->synchronize();
                out_logits_batch->resize(V);
                rt_->download_sync(sc_.logits_full, out_logits_batch->data(), size_t(V) * 4u);
            } else {
                comm_->all_gather(sc_.logits_lo, sc_.logits_gather, size_t(n_real) * V_loc, hcclFloat32);
                comm_->synchronize();
                std::vector<float> gat(size_t(tp_world_) * size_t(n_real) * V_loc);
                rt_->download_sync(sc_.logits_gather, gat.data(), gat.size() * 4u);
                out_logits_batch->resize(size_t(n_real) * V);
                for (int r = 0; r < tp_world_; ++r) {
                    for (uint32_t b = 0; b < n_real; ++b) {
                        const float* src = gat.data() + (size_t(r) * n_real + b) * V_loc;
                        std::memcpy(out_logits_batch->data() + size_t(b) * V + size_t(r) * V_loc,
                                    src, size_t(V_loc) * 4u);
                    }
                }
            }
        }
        if (out_next) {
            extract_argmax_from_topk(T, n_real, *out_next);
        }
    } else if (T == 1u) {
        if (out_logits_batch) {
            out_logits_batch->resize(V);
            rt_->download_sync(sc_.logits_full, out_logits_batch->data(), size_t(V) * 4u);
        }
        if (out_next) {
            extract_argmax_from_topk(T, n_real, *out_next);
        }
    } else if (out_logits_batch) {
        std::vector<float> lo(size_t(n_real) * VH), hi(size_t(n_real) * VH);
        rt_->download_sync(sc_.logits_lo, lo.data(), size_t(n_real) * VH * 4u);
        rt_->download_sync(sc_.logits_hi, hi.data(), size_t(n_real) * VH * 4u);
        out_logits_batch->resize(size_t(n_real) * V);
        for (uint32_t b = 0; b < n_real; ++b) {
            std::memcpy(out_logits_batch->data() + size_t(b) * V, lo.data() + size_t(b) * VH, size_t(VH) * 4u);
            std::memcpy(out_logits_batch->data() + size_t(b) * V + VH, hi.data() + size_t(b) * VH, size_t(VH) * 4u);
        }
        if (out_next) {
            out_next->resize(n_real);
            for (uint32_t b = 0; b < n_real; ++b) {
                const float* row_lo = lo.data() + size_t(b) * VH;
                const float* row_hi = hi.data() + size_t(b) * VH;
                float best_v = row_lo[0];
                int32_t best_i = 0;
                for (uint32_t v = 1; v < VH; ++v) {
                    if (row_lo[v] > best_v) { best_v = row_lo[v]; best_i = int32_t(v); }
                }
                for (uint32_t v = 0; v < VH; ++v) {
                    if (row_hi[v] > best_v) { best_v = row_hi[v]; best_i = int32_t(VH + v); }
                }
                (*out_next)[b] = best_i;
            }
        }
    } else if (out_next) {
        extract_argmax_from_topk(T, n_real, *out_next);
    }
}

void Mistral5Engine::decode_batch_sampled(std::span<const uint32_t> slots,
                                          std::span<const int32_t> tokens,
                                          std::span<const M5MtpSampleConfig> sample_cfgs,
                                          std::vector<int32_t>& out_next) {
    const uint32_t B = uint32_t(slots.size());
    if (B == 0u || B != uint32_t(tokens.size()) || B != uint32_t(sample_cfgs.size()) || B > kMaxBatch) {
        throw std::invalid_argument("mistral5: decode_batch_sampled invalid batch size");
    }
    for (uint32_t i = 0; i < B; ++i) {
        if (slots[i] >= max_slots_) throw std::out_of_range("mistral5: decode_batch_sampled slot out of range");
        if (slots_[slots[i]].pos + 1u > kv_cap_) throw std::runtime_error("mistral5: decode_batch_sampled exceeds kv_cap");
        ensure_slot_kv_cap(slots[i], slots_[slots[i]].pos + 1u);
    }
    if (tp_rank_ == 0) {
        for (uint32_t i = 0; i < B; ++i) slots_[slots[i]].history.add_gen(tokens[i]);
    }
    const uint32_t T_pad = pad_decode_batch(B);
    std::vector<uint32_t> s_pad(T_pad, dummy_slot_);
    std::vector<int32_t> t_pad(T_pad, tokens[0]);
    for (uint32_t i = 0; i < B; ++i) {
        s_pad[i] = slots[i];
        t_pad[i] = tokens[i];
    }
    run_cached_decode(std::span<const uint32_t>(s_pad.data(), T_pad),
                      std::span<const int32_t>(t_pad.data(), T_pad),
                      B, nullptr, nullptr);

    std::vector<M5TopKCert> certs;
    download_topk_certs(T_pad, B, certs);
    const bool is_tp = (tp_world_ > 1);
    const uint32_t V = cfg_.vocab;
    out_next.assign(B, 0);

    std::vector<uint8_t> need_fb(B, 0u);
    std::vector<std::vector<std::pair<float, int32_t>>> dists;
    std::vector<double> sums;
    std::vector<size_t> keeps;
    int32_t any_fb = 0;
    if (tp_rank_ == 0) {
        dists.resize(B);
        sums.assign(B, 0.0);
        keeps.assign(B, 0u);
        for (uint32_t i = 0; i < B; ++i) {
            const auto& scfg = sample_cfgs[i];
            const SamplingPenaltyParams pen = scfg.penalty_params();
            const SamplingPenaltyHistory* hist = &slots_[slots[i]].history;
            if (scfg.temperature <= 1e-4f) {
                if (!pen.has_penalties()) {
                    out_next[i] = argmax_from_cert(certs[i]);
                } else if (!argmax_from_cert_with_penalties(certs[i], pen, hist, nullptr, 0u, out_next[i])) {
                    need_fb[i] = 1u;
                    any_fb = 1;
                }
                continue;
            }
            if (!build_filtered_dist_from_cert(certs[i], size_t(V), scfg.temperature,
                                               int(scfg.top_k), scfg.top_p,
                                               dists[i], sums[i], keeps[i],
                                               scfg.min_p, pen.has_penalties() ? &pen : nullptr,
                                               hist, nullptr, 0u)) {
                need_fb[i] = 1u;
                any_fb = 1;
            }
        }
    }
    if (is_tp) {
        coord_->bcast_i32(tp_rank_, &any_fb, 1u);
    }
    if (any_fb != 0) {
        std::vector<float> fb_logits;
        download_batch_logits(T_pad, B, fb_logits);
        if (tp_rank_ == 0) {
            for (uint32_t i = 0; i < B; ++i) {
                if (!need_fb[i]) continue;
                const auto& scfg = sample_cfgs[i];
                const SamplingPenaltyParams pen = scfg.penalty_params();
                float* row = fb_logits.data() + size_t(i) * size_t(V);
                if (pen.has_penalties()) {
                    apply_penalties_to_span(row, size_t(V), pen, &slots_[slots[i]].history);
                }
                if (scfg.temperature <= 1e-4f) {
                    float bv = -std::numeric_limits<float>::infinity();
                    int32_t bi = 0;
                    for (uint32_t v = 0; v < V; ++v) {
                        if (std::isfinite(row[v]) && row[v] > bv) { bv = row[v]; bi = int32_t(v); }
                    }
                    out_next[i] = bi;
                } else {
                    build_filtered_dist_from_logits(row, size_t(V),
                                                    scfg.temperature, int(scfg.top_k), scfg.top_p,
                                                    dists[i], sums[i], keeps[i], scfg.min_p);
                }
            }
        }
    }
    if (tp_rank_ == 0) {
        for (uint32_t i = 0; i < B; ++i) {
            const auto& scfg = sample_cfgs[i];
            if (scfg.temperature <= 1e-4f) continue;
            std::mt19937_64 rng(splitmix64_dec(scfg.seed));
            out_next[i] = sample_filtered_dist(dists[i], sums[i], keeps[i], rng);
        }
    }
    if (is_tp) {
        coord_->bcast_i32(tp_rank_, out_next.data(), B);
    }
}

}  // namespace g2m
