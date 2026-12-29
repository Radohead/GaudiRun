// SPDX-License-Identifier: Apache-2.0
// Layer 3: Mistral 5 Nano Pure Direct-SCAL Engine.
#include "mistral5_internal.hpp"

#include "g2m/spec_sampling.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace g2m {
using namespace m5_detail;

namespace {

// Wave P5.4: deterministic 64-bit seed mixer for per-step Leviathan sampling streams.
uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

}  // namespace

M5CachedMtpChain& Mistral5Engine::ensure_mtp_chain(uint32_t T) {
    if (!has_mtp_) throw std::runtime_error("mistral5: MTP weights not loaded");
    const uint32_t ci = decode_bucket_idx(T);
    ScopedM5PlanPin pin(this, grp_bit_idx(kGrpMtp0 + ci));
    if (mtp_chains_[ci]) return *mtp_chains_[ci];

    const uint32_t H = cfg_.hidden;
    const uint32_t V = cfg_.vocab;
    const uint32_t J = cfg_.topk;
    const uint32_t mi_loc = moe_inter_loc();
    const uint32_t si_loc = shared_inter_loc();
    const uint32_t ar_moe_dim = cfg_.moe_latent + H;
    const bool is_tp = (tp_world_ > 1);
    const auto& w = mtp_.l0;

    const uint32_t s_eps[1] = {f32_bits(cfg_.rms_norm_eps)};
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
    auto mc = std::make_unique<M5CachedMtpChain>();
    mc->T = T;

    // 1. Pre-plan: m5_mtp_prep (patch h_in) -> linear -> attn_norm -> sc_norm -> mqa_qkv + idx_wkw
    {
        auto pl = make_plan("m5_mtp_pre");
        PlanBuilder pb(*pl);
        mc->h_h_in = pb.alloc_addr_patch();
        const auto s_eh = pb.alloc_sob();
        {
            DirectTpcTensor t[6] = {
                tpc_tensor_2d(embed_w_, DType::BF16, H, V),
                tpc_tensor_1d(sc_.mtp_tok_ids, DType::I32, T),
                tpc_tensor_2d(sc_.mtp_h_in, DType::BF16, H, T),
                tpc_tensor_1d(mtp_.norm_e, DType::BF16, H),
                tpc_tensor_1d(mtp_.norm_h, DType::BF16, H),
                tpc_tensor_2d(sc_.mtp_eh, DType::BF16, 2u * H, T),
            };
            const AddrPatchHandle th[6] = {AddrPatchHandle{}, AddrPatchHandle{}, mc->h_h_in,
                                           AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
            pb.tpc(k_.mtp_prep, t, s_eps, {2u, T, 1, 1, 1}, 0, 2u, SobHandle{}, s_eh, 0xa, th);
        }
        const auto s_lin = pb.alloc_sob();
        pb.mme(require_mme(m5_mme_sharded(2, T, "dense_w2")), sc_.mtp_eh, mtp_.linear, sc_.mtp_x_m, s_eh, s_lin);
        const auto s_sc = pb.alloc_sob();
        {
            DirectTpcTensor t[3] = {
                tpc_tensor_2d(sc_.mtp_x_m, DType::BF16, H, T),
                tpc_tensor_1d(w.sc_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_sc, DType::BF16, H, T),
            };
            pb.tpc(k_.rmsnorm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_lin, s_sc);
        }
        const auto s_gd = pb.alloc_sob();
        pb.mme(require_mme(m5_mme_name(T, "moe_gate_down")), sc_.x_sc, w.moe_gate_bf16, sc_.dec_moe_gd_f32, s_sc, s_gd);
        const auto s_an = pb.alloc_sob();
        {
            const uint32_t an_start = (T <= 12u) ? T : 0u;
            DirectTpcTensor t[3] = {
                tpc_tensor_2d(sc_.mtp_x_m, DType::BF16, H, T),
                tpc_tensor_1d(w.attn_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_attn, DType::BF16, H, T),
            };
            pb.tpc(k_.rmsnorm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_lin, s_an, 0xa, {}, {}, -1, an_start);
        }
        pb.mme(require_mme(m5_mme_sharded(tp_world_, T, "mqa_qkv")), sc_.x_attn, w.mqa_wqkv, sc_.mqa_qkv, s_an, SobHandle{}, {}, 0u, /*override_fence=*/2);
        pb.mme(require_mme(m5_mme_name(T, "idx_wkw")), sc_.x_attn, w.idx_wkw, sc_.idx_ikw, SobHandle{}, SobHandle{}, {}, 0u, /*override_fence=*/2);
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
        pl->prepare();
        mc->pre_plan = std::move(pl);
    }

    // 2. MQA wo (overlapped with moe_dn/vdn) (+ optional TP AG-reduce) + x_mid = x_m + ao + ffn_norm
    const uint32_t ks = (T <= 4u) ? ((tp_world_ == 1) ? 4u : 2u) : 1u;
    {
        auto pl_o = make_plan("m5_mtp_mqa_wo");
        PlanBuilder pb_o(*pl_o);
        const SobHandle s_wo = is_tp ? SobHandle{} : pb_o.alloc_sob();
        // Zero-RTR: with TP>1 the mqa_wo partial is written straight into this rank's ag_buf slice.
        const uint64_t mqa_wo_dst =
            is_tp ? (sc_.ag_buf + uint64_t(tp_rank_) * uint64_t(T) * uint64_t(H) * 2ull) : sc_.upd_a;
        pb_o.mme(require_mme(m5_mme_sharded(tp_world_, T, "mqa_wo")), sc_.mqa_o, w.mqa_wo, mqa_wo_dst, SobHandle{}, s_wo);
        if (!is_tp) {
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
        if (is_tp) {
            pl_o->prepare();
            mc->mqa_wo_plan = std::move(pl_o);

            auto pl_r = make_plan("m5_mtp_mqa_post_ar");
            PlanBuilder pb_r(*pl_r);
            const auto s_agr = pb_r.alloc_sob();
            {
                DirectTpcTensor ta[2] = {
                    tpc_tensor_3d(sc_.ag_buf, DType::BF16, H, T, uint32_t(tp_world_)),
                    tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
                };
                pb_r.tpc(k_.tp_ag_reduce, ta, {}, {H / 128u, T, 1, 1, 1}, 0, std::min(H / 128u, 24u), SobHandle{}, s_agr);
            }
            const auto s_xm = pb_r.alloc_sob();
            {
                DirectTpcTensor t[3] = {
                    tpc_tensor_2d(sc_.mtp_x_m, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.mtp_x_mid, DType::BF16, H, T),
                };
                pb_r.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_agr, s_xm);
            }
            DirectTpcTensor tf[3] = {
                tpc_tensor_2d(sc_.mtp_x_mid, DType::BF16, H, T),
                tpc_tensor_1d(w.ffn_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
            };
            pb_r.tpc(k_.rmsnorm, tf, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_xm, SobHandle{});
            pl_r->prepare();
            mc->mqa_post_ar_plan = std::move(pl_r);
        } else {
            const auto s_xm = pb_o.alloc_sob();
            {
                DirectTpcTensor t[3] = {
                    tpc_tensor_2d(sc_.mtp_x_m, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.mtp_x_mid, DType::BF16, H, T),
                };
                pb_o.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_wo, s_xm);
            }
            DirectTpcTensor tf[3] = {
                tpc_tensor_2d(sc_.mtp_x_mid, DType::BF16, H, T),
                tpc_tensor_1d(w.ffn_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
            };
            pb_o.tpc(k_.rmsnorm, tf, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_xm, SobHandle{});
            pl_o->prepare();
            mc->mqa_wo_plan = std::move(pl_o);
        }
    }

    // 3. Shortcut MXFP4 MoE tail (moe_dn/vdn already done in mqa_wo_plan) + Shared Expert + x_out + rmsnorm(MTP.norm)
    {
        auto pf = make_plan("m5_mtp_moe");
        PlanBuilder pbf(*pf);
        const auto s_sh1 = pbf.alloc_sob();
        pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "sh_w1")), sc_.x_ffn, w.sh_w1, sc_.dec_sh_h1, SobHandle{}, s_sh1);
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
                pbf.tpc(k_.moe_dn_mxfp4, t, {}, {g_dn, 1, 1, 1, 1}, 0, std::min(g_dn, 24u), SobHandle{}, s_join);
            } else {
                DirectTpcTensor t_vd[6] = {
                    tpc_tensor_3d(sc_.dec_moe_act, DType::BF16, mi_loc, J, T),
                    tpc_tensor_2d(sc_.dec_moe_grp_i32, DType::I32, 512u, 4u),
                    tpc_tensor_1d(sc_.dec_moe_meta_i32, DType::I32, 64u),
                    tpc_tensor_3d(w.moe_w2_wq, DType::U8, cfg_.moe_latent, mi_loc / 2u, cfg_.experts),
                    tpc_tensor_3d(w.moe_w2_bs, DType::U8, cfg_.moe_latent, mi_loc / 32u, cfg_.experts),
                    tpc_tensor_3d(sc_.dec_moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                };
                pbf.tpc(k_.moe_vdn_mxfp4, t_vd, {}, {24u, 1, 1, 1, 1}, 0, 24u, SobHandle{}, s_join);
            }
            const auto s_sha = pbf.alloc_sob();
            {
                DirectTpcTensor t[2] = {
                    tpc_tensor_2d(sc_.dec_sh_h1, DType::BF16, si_loc, T),
                    tpc_tensor_2d(sc_.dec_sh_a1, DType::BF16, si_loc, T),
                };
                pbf.tpc(k_.clamped_relu2, t, s_clamp, {si_loc / 128u, T, 1, 1, 1},
                        (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(si_loc / 128u, 24u), s_sh1, s_sha);
            }
            pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "sh_w2")), sc_.dec_sh_a1, w.sh_w2, sc_.upd_b, s_sha, s_join);
            {
                DirectTpcTensor t[4] = {
                    tpc_tensor_3d(sc_.dec_moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                    tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                    tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.ag_buf_alt + uint64_t(tp_rank_) * uint64_t(T) * uint64_t(ar_moe_dim) * 2ull,
                                  DType::BF16, ar_moe_dim, T),
                };
                pbf.tpc(k_.moe_pack_ar, t, {}, {ar_moe_dim / 128u, T, 1, 1, 1}, 0, 24u, s_join, SobHandle{});
            }
            pf->prepare();
            mc->moe_plan = std::move(pf);

            auto pf_p = make_plan("pf_mtp_moe_post_ar");
            PlanBuilder pbf_p(*pf_p);
            mc->h_mh_out = pbf_p.alloc_addr_patch();
            const auto s_agr = pbf_p.alloc_sob();
            {
                DirectTpcTensor ta[2] = {
                    tpc_tensor_3d(sc_.ag_buf_alt, DType::BF16, ar_moe_dim, T, uint32_t(tp_world_)),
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
            pbf_p.mme(require_mme(m5_mme_name(T, "moe_up")), sc_.moe_comb, w.moe_up, sc_.upd_a, s_un, s_up);
            const auto s_add = pbf_p.alloc_sob();
            {
                DirectTpcTensor t[3] = {
                    tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                };
                pbf_p.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_up, s_add);
            }
            const auto s_xo = pbf_p.alloc_sob();
            {
                DirectTpcTensor t[3] = {
                    tpc_tensor_2d(sc_.mtp_x_mid, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.mtp_x_out, DType::BF16, H, T),
                };
                pbf_p.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, s_xo);
            }
            DirectTpcTensor tn[5] = {
                tpc_tensor_2d(sc_.mtp_x_out, DType::BF16, H, T),
                tpc_tensor_1d(mtp_.norm, DType::BF16, H),
                tpc_tensor_2d(sc_.mtp_h_final, DType::BF16, H, T),
                tpc_tensor_2d(sc_.mtp_h_final_f8, DType::U8, H, T),
                tpc_tensor_1d(sc_.mtp_h_final_sc, DType::F32, T),
            };
            const AddrPatchHandle tnh[5] = {AddrPatchHandle{}, AddrPatchHandle{}, mc->h_mh_out,
                                            AddrPatchHandle{}, AddrPatchHandle{}};
            pbf_p.tpc(k_.rmsnorm_f8, tn, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_xo, SobHandle{}, 0xa, tnh);
            pf_p->prepare();
            mc->moe_post_ar_plan = std::move(pf_p);
        } else {
            mc->h_mh_out = pbf.alloc_addr_patch();
            const auto s_cb = pbf.alloc_sob();
            {
                DirectTpcTensor t[4] = {
                    tpc_tensor_3d(sc_.dec_moe_ys, DType::BF16, cfg_.moe_latent, J * ks, T),
                    tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                    tpc_tensor_1d(w.moe_norm, DType::BF16, cfg_.moe_latent),
                    tpc_tensor_2d(sc_.dec_moe_comb, DType::BF16, cfg_.moe_latent, T),
                };
                pbf.tpc(k_.moe_combine_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), SobHandle{}, s_cb);
            }
            const auto s_sha = pbf.alloc_sob();
            {
                DirectTpcTensor t[2] = {
                    tpc_tensor_2d(sc_.dec_sh_h1, DType::BF16, si_loc, T),
                    tpc_tensor_2d(sc_.dec_sh_a1, DType::BF16, si_loc, T),
                };
                pbf.tpc(k_.clamped_relu2, t, s_clamp, {si_loc / 128u, T, 1, 1, 1},
                        (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(si_loc / 128u, 24u), s_sh1, s_sha);
            }
            const auto s_join = pbf.alloc_sob();
            pbf.mme(require_mme(m5_mme_name(T, "moe_up")), sc_.dec_moe_comb, w.moe_up, sc_.upd_a,
                    s_cb, s_join, {}, 0u, /*override_fence=*/2);
            pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "sh_w2")), sc_.dec_sh_a1, w.sh_w2, sc_.upd_b, s_sha, s_join);
            const auto s_add = pbf.alloc_sob();
            {
                DirectTpcTensor t[3] = {
                    tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                };
                pbf.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_join, s_add);
            }
            const auto s_xo = pbf.alloc_sob();
            {
                DirectTpcTensor t[3] = {
                    tpc_tensor_2d(sc_.mtp_x_mid, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.mtp_x_out, DType::BF16, H, T),
                };
                pbf.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, s_xo);
            }
            DirectTpcTensor tn[5] = {
                tpc_tensor_2d(sc_.mtp_x_out, DType::BF16, H, T),
                tpc_tensor_1d(mtp_.norm, DType::BF16, H),
                tpc_tensor_2d(sc_.mtp_h_final, DType::BF16, H, T),
                tpc_tensor_2d(sc_.mtp_h_final_f8, DType::U8, H, T),
                tpc_tensor_1d(sc_.mtp_h_final_sc, DType::F32, T),
            };
            const AddrPatchHandle tnh[5] = {AddrPatchHandle{}, AddrPatchHandle{}, mc->h_mh_out,
                                            AddrPatchHandle{}, AddrPatchHandle{}};
            pbf.tpc(k_.rmsnorm_f8, tn, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_xo, SobHandle{}, 0xa, tnh);
            pf->prepare();
            mc->moe_plan = std::move(pf);
        }
    }

    // 4. Optional MTP-draft-only FP8 LM Head (optional prefix-truncated draft_vocab_) + exact 1-pass Top-K/Min-P cert.
    // Target verify and prefill lm_head remain 100% full-vocab BF16 (mathematically zero-loss for speculative decoding).
    {
        auto ph = make_plan("m5_mtp_lmhead");
        PlanBuilder pbh(*ph);
        const uint32_t Vd = draft_vocab_;
        const uint32_t VHd = Vd / 2u;
        const uint64_t lm_f8_hi = lm_head_f8_w_ + uint64_t(VHd) * H * 1ull;
        const std::string lm_f8_name =
            (Vd < cfg_.vocab) ? ("m5_draft_t" + std::to_string(T) + "_lmhead_f8")
                              : ((tp_world_ == 1) ? ("m5_t" + std::to_string(T) + "_lmhead_h_f8")
                                                  : ("m5_tp" + std::to_string(tp_world_) + "_t" + std::to_string(T) + "_lmhead_f8"));
        SobHandle s_l_done{};
        if (is_tp) {
            s_l_done = pbh.alloc_sob();
            pbh.mme(require_mme(lm_f8_name), sc_.mtp_h_final_f8, lm_head_f8_w_, sc_.logits_lo, SobHandle{}, s_l_done);
        } else if (T == 1u) {
            const auto s_l0 = pbh.alloc_sob();
            s_l_done = pbh.alloc_sob();
            pbh.mme(require_mme(lm_f8_name), sc_.mtp_h_final_f8, lm_head_f8_w_, sc_.logits_full, SobHandle{}, s_l0);
            pbh.mme(require_mme(lm_f8_name), sc_.mtp_h_final_f8, lm_f8_hi, sc_.logits_full + uint64_t(VHd) * 4ull, s_l0, s_l_done);
        } else {
            const auto s_l0 = pbh.alloc_sob();
            s_l_done = pbh.alloc_sob();
            pbh.mme(require_mme(lm_f8_name), sc_.mtp_h_final_f8, lm_head_f8_w_, sc_.logits_lo, SobHandle{}, s_l0);
            pbh.mme(require_mme(lm_f8_name), sc_.mtp_h_final_f8, lm_f8_hi, sc_.logits_hi, s_l0, s_l_done);
        }
        emit_logits_topk_stages(pbh, T, /*use_wsc=*/true, sc_.mtp_h_final_sc, s_l_done, SobHandle{}, Vd);
        ph->prepare();
        mc->lmhead_plan = std::move(ph);
    }

    mtp_chains_[ci] = std::move(mc);
    return *mtp_chains_[ci];
}

void Mistral5Engine::download_batch_logits(uint32_t T_chain, uint32_t n_real, std::vector<float>& out_logits,
                                           uint32_t vocab_override) {
    const uint32_t V = (vocab_override > 0u) ? vocab_override : cfg_.vocab;
    const uint32_t VH = V / 2u;
    const uint32_t V_loc = V / uint32_t(tp_world_);
    if (tp_world_ > 1) {
        comm_->all_gather(sc_.logits_lo, (n_real == 1u ? sc_.logits_full : sc_.logits_gather),
                          size_t(n_real) * size_t(V_loc), hcclFloat32);
        comm_->synchronize();
        if (tp_rank_ == 0) {
            out_logits.resize(size_t(n_real) * size_t(V));
            if (n_real == 1u) {
                rt_->download_sync(sc_.logits_full, out_logits.data(), size_t(V) * 4u);
            } else {
                host_logits_gat_.resize(size_t(tp_world_) * size_t(n_real) * size_t(V_loc));
                rt_->download_sync(sc_.logits_gather, host_logits_gat_.data(), host_logits_gat_.size() * 4u);
                for (int r = 0; r < tp_world_; ++r) {
                    for (uint32_t b = 0; b < n_real; ++b) {
                        const float* src = host_logits_gat_.data() + (size_t(r) * size_t(n_real) + size_t(b)) * size_t(V_loc);
                        std::memcpy(out_logits.data() + size_t(b) * size_t(V) + size_t(r) * size_t(V_loc),
                                    src, size_t(V_loc) * 4u);
                    }
                }
            }
        } else {
            out_logits.clear();
        }
        return;
    }
    if (T_chain == 1u) {
        out_logits.resize(size_t(V));
        rt_->download_sync(sc_.logits_full, out_logits.data(), size_t(V) * 4u);
        return;
    }
    host_logits_lo_.resize(size_t(n_real) * size_t(VH));
    host_logits_hi_.resize(size_t(n_real) * size_t(VH));
    rt_->download_sync(sc_.logits_lo, host_logits_lo_.data(), host_logits_lo_.size() * 4u);
    rt_->download_sync(sc_.logits_hi, host_logits_hi_.data(), host_logits_hi_.size() * 4u);
    out_logits.resize(size_t(n_real) * size_t(V));
    for (uint32_t b = 0; b < n_real; ++b) {
        std::memcpy(out_logits.data() + size_t(b) * size_t(V), host_logits_lo_.data() + size_t(b) * size_t(VH), size_t(VH) * 4u);
        std::memcpy(out_logits.data() + size_t(b) * size_t(V) + size_t(VH), host_logits_hi_.data() + size_t(b) * size_t(VH),
                    size_t(VH) * 4u);
    }
}

void Mistral5Engine::run_cached_mtp_batch(std::span<const uint32_t> slots_pad,
                                          std::span<const int32_t> tokens_pad,
                                          std::span<const uint32_t> pos_pad,
                                          uint32_t n_real,
                                          uint64_t h_in_addr,
                                          bool want_argmax,
                                          std::vector<int32_t>* out_argmax_vec,
                                          uint64_t out_mh_final_addr,
                                          std::vector<float>* out_logits_vec,
                                          std::vector<M5TopKCert>* out_certs) {
    const uint32_t T = uint32_t(tokens_pad.size());
    ScopedM5PlanPin mtp_pin(this, grp_bit_idx(kGrpMtp0 + decode_bucket_idx(T)) | grp_bit(kGrpMqaTok) | grp_bit(kGrpDsaTok));
    const uint32_t H = cfg_.hidden;
    const uint32_t ar_moe_dim = cfg_.moe_latent + H;
    const uint32_t mtp_mi = mtp_mqa_idx();
    const bool is_tp = (tp_world_ > 1);
    const bool want_head = want_argmax || (out_logits_vec != nullptr) || (out_certs != nullptr);

    std::vector<DirectRuntime::PdmaH2D> xfers;
    xfers.reserve(1u + size_t(T));
    xfers.push_back({tokens_pad.data(), sc_.mtp_tok_ids, T * 4u});
    for (uint32_t t = 0; t < T; ++t) {
        xfers.push_back({&pos_pad[t], sc_.pos0 + uint64_t(t) * 256ull, 4u});
    }
    rt_->pdma_h2d_scatter_sync(xfers);

    auto& mc = ensure_mtp_chain(T);
    patch_addr(*mc.pre_plan, mc.h_h_in, h_in_addr);
    if (is_tp) {
        patch_addr(*mc.moe_post_ar_plan, mc.h_mh_out, out_mh_final_addr);
    } else {
        patch_addr(*mc.moe_plan, mc.h_mh_out, out_mh_final_addr);
    }

    std::vector<DirectPlan*> cur_seg;
    std::vector<TpSegment> segs;
    cur_seg.push_back(mc.pre_plan.get());
    {
        uint32_t pair_slot = 0u;
        emit_mqa_tok_range(mtp_mi, 0u, T, slots_pad, pos_pad, pair_slot, cur_seg, segs);
    }
    cur_seg.push_back(mc.mqa_wo_plan.get());
    if (is_tp) {
        // Zero-RTR: mqa_wo wrote its partial directly into this rank's ag_buf slice.
        segs.push_back(TpSegment{std::move(cur_seg), sc_.ag_buf + uint64_t(tp_rank_) * size_t(T) * H * 2ull,
                                 sc_.ar_recv, size_t(T) * H, true, sc_.ag_buf});
        cur_seg.clear();
        cur_seg.push_back(mc.mqa_post_ar_plan.get());
    }
    cur_seg.push_back(mc.moe_plan.get());
    if (is_tp) {
        // Zero-RTR: moe_pack_ar wrote its partial directly into this rank's ag_buf_alt slice.
        segs.push_back(TpSegment{std::move(cur_seg),
                                 sc_.ag_buf_alt + uint64_t(tp_rank_) * size_t(T) * ar_moe_dim * 2ull,
                                 sc_.ar_recv, size_t(T) * ar_moe_dim, true, sc_.ag_buf_alt});
        cur_seg.clear();
        cur_seg.push_back(mc.moe_post_ar_plan.get());
    }
    if (want_head && mc.lmhead_plan) {
        cur_seg.push_back(mc.lmhead_plan.get());
    }

    if (is_tp) {
        segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
        run_tp_segments(segs);
    } else {
        rt_->run_chain(cur_seg);
    }

    if (out_certs != nullptr) {
        download_topk_certs(T, n_real, *out_certs);
    } else if (out_logits_vec != nullptr) {
        download_batch_logits(T, n_real, *out_logits_vec, draft_vocab_);
    }
    if (want_argmax && out_argmax_vec) {
        extract_argmax_from_topk(T, n_real, *out_argmax_vec);
    }
}

void Mistral5Engine::run_cached_mtp_step(uint32_t slot,
                                         std::span<const int32_t> tokens,
                                         uint64_t h_in_addr,
                                         uint32_t mtp_pos0,
                                         bool want_argmax,
                                         int32_t* out_argmax,
                                         uint64_t out_mh_final_addr) {
    const uint32_t T = uint32_t(tokens.size());
    std::array<uint32_t, 2> sls{};
    std::array<uint32_t, 2> pos_vals{};
    for (uint32_t t = 0; t < T; ++t) {
        sls[t] = slot;
        pos_vals[t] = mtp_pos0 + t;
    }
    std::vector<int32_t> nx;
    run_cached_mtp_batch(std::span<const uint32_t>(sls.data(), T),
                         tokens,
                         std::span<const uint32_t>(pos_vals.data(), T),
                         want_argmax ? 1u : 0u,
                         h_in_addr, want_argmax,
                         want_argmax ? &nx : nullptr,
                         out_mh_final_addr);
    if (want_argmax && out_argmax && !nx.empty()) *out_argmax = nx[0];
}

void Mistral5Engine::run_cached_verify_batch(std::span<const uint32_t> slots_ver,
                                             std::span<const int32_t> ver_toks_pad,
                                             std::span<const uint32_t> pos_ver,
                                             std::span<const int32_t> in_sb,
                                             std::span<const int32_t> out_sb,
                                             uint32_t B_ver,
                                             uint32_t n_real_toks,
                                             std::vector<int32_t>& out_targets,
                                             uint32_t k_steps,
                                             std::vector<float>* out_logits,
                                             std::vector<M5TopKCert>* out_certs) {
    const uint32_t T = uint32_t(ver_toks_pad.size());
    const uint32_t H = cfg_.hidden;
    const uint32_t ar_moe_dim = cfg_.moe_latent + H;
    const bool is_tp = (tp_world_ > 1);
    const bool inplace_ag = is_tp && (T <= 8u);

    std::vector<DirectRuntime::PdmaH2D> xfers;
    xfers.reserve(3u + size_t(T));
    xfers.push_back({ver_toks_pad.data(), sc_.tok_ids, T * 4u});
    xfers.push_back({in_sb.data(), sc_.gdp_in_sb, T * 4u});
    xfers.push_back({out_sb.data(), sc_.gdp_out_sb, T * 4u});
    for (uint32_t t = 0; t < T; ++t) {
        xfers.push_back({&pos_ver[t], sc_.pos0 + uint64_t(t) * 256ull, 4u});
    }
    rt_->pdma_h2d_scatter_sync(xfers);

    const uint32_t ver_grp_bit = (T == 16u || T == 20u) ? grp_bit(kGrpVerifyLarge) : grp_bit_idx(kGrpDecode0 + decode_bucket_idx(T));
    ScopedM5PlanPin ver_pin(this, ver_grp_bit | grp_bit(kGrpMqaTok) | grp_bit(kGrpDsaTok) | grp_bit(kGrpDsaVerify4));
    auto& cc = ensure_verify_chain(B_ver, k_steps);
    std::vector<DirectPlan*> cur_seg;
    std::vector<TpSegment> segs;
    cur_seg.reserve(2u + cfg_.blocks * 3u + n_mqa_ * T);

    cur_seg.push_back(cc.embed.get());
    for (uint32_t b = 0; b < cfg_.blocks; ++b) {
        cur_seg.push_back(cc.pre_plans[b].get());
        if (cfg_.mixer_types[b] == M5MixerKind::SparseMQA) {
            const uint32_t mi = uint32_t(mqa_idx_[b]);
            uint32_t pair_slot = 0u;
            for (uint32_t i = 0; i * 4u < T; ++i) {
                const uint32_t t0 = i * 4u;
                bool can4 = (t0 + 4u <= T) && (slots_ver[t0] != dummy_slot_) &&
                            (pos_ver[t0] >= cfg_.index_topk);
                if (can4) {
                    const uint32_t sl0 = slots_ver[t0];
                    for (uint32_t s = 1u; s < 4u; ++s) {
                        if (slots_ver[t0 + s] != sl0 || pos_ver[t0 + s] != pos_ver[t0] + s) {
                            can4 = false;
                            break;
                        }
                    }
                }
                if (can4) {
                    emit_mqa_verify4_dsa(slots_ver[t0], mi, t0, pos_ver[t0], cur_seg, segs);
                    continue;
                }
                const uint32_t t_end = (t0 + 4u <= T) ? (t0 + 4u) : T;
                emit_mqa_tok_range(mi, t0, t_end, slots_ver, pos_ver, pair_slot, cur_seg, segs);
            }
        }
        cur_seg.push_back((cfg_.mixer_types[b] == M5MixerKind::GDP)
                              ? ((k_steps == 4u) ? cc.gdp_verify_post_plans[b].get()
                                                 : ((k_steps == 2u) ? cc.gdp_verify_k2_post_plans[b].get()
                                                                    : cc.post_mix_plans[b].get()))
                              : cc.post_mix_plans[b].get());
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

    if (is_tp) {
        segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
        run_tp_segments(segs);
    } else {
        rt_->run_chain(cur_seg);
    }
    if (out_certs != nullptr) {
        out_targets.clear();
        download_topk_certs(T, n_real_toks, *out_certs);
    } else if (out_logits != nullptr) {
        out_targets.clear();
        download_batch_logits(T, n_real_toks, *out_logits);
    } else {
        extract_argmax_from_topk(T, n_real_toks, out_targets);
    }
}

void Mistral5Engine::run_cached_verify(uint32_t slot,
                                       std::span<const int32_t> ver_toks_pad,
                                       uint32_t n_ver,
                                       std::vector<int32_t>& out_targets,
                                       uint32_t k_steps,
                                       std::vector<float>* out_logits,
                                       std::vector<M5TopKCert>* out_certs) {
    const uint32_t T = uint32_t(ver_toks_pad.size());
    if ((T == 2u || T == 4u) && k_steps != T) {
        throw std::invalid_argument("mistral5: run_cached_verify k_steps must equal T for T in {2,4}");
    }
    const uint32_t pos0 = slots_[slot].pos;

    std::array<uint32_t, kMaxVerifyTokens> slots_pad{};
    std::array<uint32_t, kMaxVerifyTokens> pos_vals{};
    std::array<int32_t, kMaxVerifyTokens> in_sb{};
    std::array<int32_t, kMaxVerifyTokens> out_sb{};
    int b_cur = slots_[slot].state_bank;
    for (uint32_t t = 0; t < T; ++t) {
        if (t < n_ver) {
            slots_pad[t] = slot;
            pos_vals[t] = pos0 + t;
            const int b_out = (b_cur + 1) % M5SlotState::kStateBanks;
            in_sb[t] = int32_t(sb_index(slot, b_cur));
            out_sb[t] = int32_t(sb_index(slot, b_out));
            b_cur = b_out;
        } else {
            slots_pad[t] = dummy_slot_;
            pos_vals[t] = 0u;
            in_sb[t] = int32_t(sb_index(dummy_slot_, 0));
            out_sb[t] = int32_t(sb_index(dummy_slot_, 1 + int(t % 4u)));
        }
    }
    if (T == 2u || T == 4u) {
        run_cached_verify_batch(std::span<const uint32_t>(slots_pad.data(), T),
                                ver_toks_pad,
                                std::span<const uint32_t>(pos_vals.data(), T),
                                std::span<const int32_t>(in_sb.data(), T),
                                std::span<const int32_t>(out_sb.data(), T),
                                1u, n_ver, out_targets, k_steps, out_logits, out_certs);
        return;
    }

    const uint32_t H = cfg_.hidden;
    const uint32_t ar_moe_dim = cfg_.moe_latent + H;
    const bool is_tp = (tp_world_ > 1);
    const bool inplace_ag = is_tp && (T <= 8u);
    std::vector<DirectRuntime::PdmaH2D> xfers;
    xfers.reserve(3u + size_t(T));
    xfers.push_back({ver_toks_pad.data(), sc_.tok_ids, T * 4u});
    xfers.push_back({in_sb.data(), sc_.gdp_in_sb, T * 4u});
    xfers.push_back({out_sb.data(), sc_.gdp_out_sb, T * 4u});
    for (uint32_t t = 0; t < T; ++t) {
        xfers.push_back({&pos_vals[t], sc_.pos0 + uint64_t(t) * 256ull, 4u});
    }
    rt_->pdma_h2d_scatter_sync(xfers);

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
            emit_mqa_tok_range(mi, 0u, T, std::span<const uint32_t>(slots_pad.data(), T),
                               std::span<const uint32_t>(pos_vals.data(), T), pair_slot, cur_seg, segs);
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

    if (is_tp) {
        segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
        run_tp_segments(segs);
    } else {
        rt_->run_chain(cur_seg);
    }
    if (out_certs != nullptr) {
        out_targets.clear();
        download_topk_certs(T, n_ver, *out_certs);
    } else if (out_logits != nullptr) {
        out_targets.clear();
        download_batch_logits(T, n_ver, *out_logits);
    } else {
        extract_argmax_from_topk(T, n_ver, out_targets);
    }
}

void Mistral5Engine::run_mtp_forward_chunk(uint32_t slot,
                                           std::span<const int32_t> tokens,
                                           uint64_t h_in_addr,
                                           uint32_t mtp_pos0,
                                           bool want_logits,
                                           bool want_argmax,
                                           int32_t* out_argmax,
                                           std::vector<float>* out_logits,
                                           uint64_t out_mh_final_addr) {
    if (!has_mtp_) throw std::runtime_error("mistral5: MTP weights not loaded");
    const uint32_t T = uint32_t(tokens.size());
    if (T == 0 || T > kMaxMtpPrefillChunk) {
        throw std::invalid_argument("mistral5: run_mtp_forward_chunk invalid T");
    }
    ensure_slot_kv_cap(slot, mtp_pos0 + T);
    const uint32_t H = cfg_.hidden;
    const uint32_t V = cfg_.vocab;
    const uint32_t VH = V / 2u;
    const uint32_t V_loc = vocab_loc();
    const uint32_t J = cfg_.topk;
    const uint32_t NH_loc = mqa_heads_loc();
    const uint32_t D = cfg_.head_dim;
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t mqkv_loc = mqa_qkv_loc();
    const uint32_t mi_loc = moe_inter_loc();
    const uint32_t si_loc = shared_inter_loc();
    const uint32_t ar_moe_dim = cfg_.moe_latent + H;
    const uint32_t mtp_mi = mtp_mqa_idx();
    const bool is_tp = (tp_world_ > 1);
    const bool chunk_use_ag = (is_tp && T <= kMaxBatch);
    const auto& w = mtp_.l0;

    // Upload tokens and per-token MTP KV positions.
    std::vector<DirectRuntime::PdmaH2D> xfers;
    xfers.reserve(1u + size_t(T));
    std::vector<uint32_t> pos_vals(T);
    xfers.push_back({tokens.data(), sc_.mtp_tok_ids, T * 4u});
    for (uint32_t t = 0; t < T; ++t) {
        pos_vals[t] = mtp_pos0 + t;
        xfers.push_back({&pos_vals[t], sc_.mtp_pos0 + uint64_t(t) * 256ull, 4u});
    }
    rt_->pdma_h2d_scatter_sync(xfers);

    auto make_plan = [&](const std::string& tag) {
        auto pl = std::make_unique<DirectPlan>(*rt_);
        if (rt_->device_tick_enabled()) pl->set_prof_tag(tag);
        return pl;
    };
    std::vector<std::unique_ptr<DirectPlan>> owned_plans;
    std::vector<DirectPlan*> cur_seg;
    std::vector<TpSegment> tp_segs;
    auto push_plan = [&](std::unique_ptr<DirectPlan> pl) {
        DirectPlan* raw = pl.get();
        owned_plans.push_back(std::move(pl));
        cur_seg.push_back(raw);
    };
    auto split_ar = [&](uint64_t send_addr, uint64_t recv_addr, size_t elems) {
        if (!is_tp) return;
        tp_segs.push_back(TpSegment{std::move(cur_seg), send_addr, recv_addr, elems, chunk_use_ag, chunk_use_ag ? sc_.ag_buf : 0ull});
        cur_seg.clear();
    };
    auto flush_tp_now = [&]() {
        if (!cur_seg.empty()) {
            tp_segs.push_back(TpSegment{std::move(cur_seg), 0, 0, 0, false, 0});
            cur_seg.clear();
        }
        run_tp_segments(tp_segs);
        tp_segs.clear();
        owned_plans.clear();
    };
    constexpr size_t kMaxOwnedPlans = 64u;

    const uint32_t s_eps[1] = {f32_bits(cfg_.rms_norm_eps)};
    const uint32_t s_idx_eps[1] = {f32_bits(cfg_.indexer_norm_eps)};
    const uint32_t s_clamp[1] = {f32_bits(cfg_.clamp_scale)};
    const uint32_t s_routed[1] = {f32_bits(cfg_.routed_scale)};
    const uint32_t s_sm_causal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 1u};
    const uint32_t s_sm_uncausal[2] = {f32_bits(float(1.0 / std::sqrt(double(D)))), 0u};
    const uint32_t s_arg0[1] = {0u};
    const uint32_t s_arg1[1] = {1u};

    // 1. MTP prep: eh = concat([rms_norm(embed[tok], norm_e), rms_norm(h_in, norm_h)]) -> linear -> attn_norm + sc_norm
    {
        auto pl = make_plan("pf_mtp_pre");
        PlanBuilder pb(*pl);
        const auto s_eh = pb.alloc_sob();
        {
            DirectTpcTensor t[6] = {
                tpc_tensor_2d(embed_w_, DType::BF16, H, V),
                tpc_tensor_1d(sc_.mtp_tok_ids, DType::I32, T),
                tpc_tensor_2d(h_in_addr, DType::BF16, H, T),
                tpc_tensor_1d(mtp_.norm_e, DType::BF16, H),
                tpc_tensor_1d(mtp_.norm_h, DType::BF16, H),
                tpc_tensor_2d(sc_.mtp_eh, DType::BF16, 2u * H, T),
            };
            pb.tpc(k_.mtp_prep, t, s_eps, {2u, T, 1, 1, 1}, 0, 2u, SobHandle{}, s_eh);
        }
        // Reuse already-captured m5_tp2_t{T}_dense_w2: M=T, K=6144, N=3072, BF16->BF16, tb=true!
        const auto s_lin = pb.alloc_sob();
        pb.mme(require_mme(m5_mme_sharded(2, T, "dense_w2")), sc_.mtp_eh, mtp_.linear, sc_.mtp_x_m, s_eh, s_lin);
        const auto s_an = pb.alloc_sob();
        {
            DirectTpcTensor t[3] = {
                tpc_tensor_2d(sc_.mtp_x_m, DType::BF16, H, T),
                tpc_tensor_1d(w.attn_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_attn, DType::BF16, H, T),
            };
            pb.tpc(k_.rmsnorm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_lin, s_an);
        }
        const auto s_sc = pb.alloc_sob();
        {
            DirectTpcTensor t[3] = {
                tpc_tensor_2d(sc_.mtp_x_m, DType::BF16, H, T),
                tpc_tensor_1d(w.sc_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_sc, DType::BF16, H, T),
            };
            pb.tpc(k_.rmsnorm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_an, s_sc);
        }
        const auto s_qkv = pb.alloc_sob();
        pb.mme(require_mme(m5_mme_sharded(tp_world_, T, "mqa_qkv")), sc_.x_attn, w.mqa_wqkv, sc_.mqa_qkv, s_sc, s_qkv);
        pb.mme(require_mme(m5_mme_name(T, "idx_wkw")), sc_.x_attn, w.idx_wkw, sc_.idx_ikw, s_qkv, SobHandle{});
        pl->prepare();
        push_plan(std::move(pl));
    }

    // 2. Per-token MQA KV commit + IK norm/commit + Attention (dense <=2048 or DSA top-2048)
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t p = mtp_pos0 + t;
        const uint32_t avail = p + 1u;
        const uint64_t p_tok_addr = sc_.mtp_pos0 + uint64_t(t) * 256ull;

        auto mp = make_plan("pf_mtp_mqa_tok");
        auto pbm = std::make_unique<PlanBuilder>(*mp);

        const auto s_cm = pbm->alloc_sob();
        DirectTpcTensor t_cm[5] = {
            tpc_tensor_2d(sc_.mqa_qkv + uint64_t(t) * uint64_t(mqkv_loc) * 2ull, DType::BF16, mqkv_loc, 1u),
            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
            tpc_tensor_2d(sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull, DType::BF16, mq_loc, 1u),
            tpc_tensor_2d(k_slice_addr(slot, mtp_mi), DType::BF16, D, kv_cap_),
            tpc_tensor_2d(v_slice_addr(slot, mtp_mi), DType::BF16, D, kv_cap_),
        };
        const uint32_t s_cm_nv[1] = {0u};
        pbm->tpc(k_.mqa_qkv_commit, t_cm, s_cm_nv, {mqkv_loc / 128u, 1, 1, 1, 1}, 0, std::min(mqkv_loc / 128u, 24u), SobHandle{}, s_cm);

        const auto s_ik = pbm->alloc_sob();
        DirectTpcTensor t_ik[4] = {
            tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 128u, 1u),
            tpc_tensor_1d(w.idx_k_norm_w, DType::BF16, 128u),
            tpc_tensor_1d(w.idx_k_norm_b, DType::BF16, 128u),
            tpc_tensor_2d(ik_slice_addr(slot, mtp_mi) + uint64_t(p) * 128ull * 2ull, DType::BF16, 128u, 1u),
        };
        pbm->tpc(k_.layernorm, t_ik, s_idx_eps, {1u, 1, 1, 1, 1}, 0, 1u, s_cm, s_ik);

        if (avail <= cfg_.index_topk) {
            const uint32_t Sb = mqa_kv_bucket(avail);
            const auto s_qk = pbm->alloc_sob();
            pbm->mme(require_mme(m5_mme_mqa_attn(tp_world_, "qk", Sb)),
                     sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull,
                     k_slice_addr(slot, mtp_mi), sc_.mqa_scores_f32, s_ik, s_qk);
            const auto s_sm = pbm->alloc_sob();
            DirectTpcTensor t_sm[3] = {
                tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, Sb, NH_loc, 1u),
                tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, Sb, NH_loc, 1u),
            };
            pbm->tpc(k_.mqa_softmax, t_sm, s_sm_causal, {NH_loc, 1, 1, 1, 1}, 0, NH_loc, s_qk, s_sm);
            pbm->mme(require_mme(m5_mme_mqa_attn(tp_world_, "pv", Sb)),
                     sc_.mqa_probs_bf16, v_slice_addr(slot, mtp_mi),
                     sc_.mqa_o + uint64_t(t) * uint64_t(mq_loc) * 2ull, s_sm, SobHandle{});
        } else {
            const auto s_qin = pbm->alloc_sob();
            DirectTpcTensor t_qin[4] = {
                tpc_tensor_2d(sc_.x_attn + uint64_t(t) * H * 2ull, DType::BF16, H, 1u),
                tpc_tensor_1d(w.idx_q_norm_w, DType::BF16, H),
                tpc_tensor_1d(w.idx_q_norm_b, DType::BF16, H),
                tpc_tensor_2d(sc_.idx_q_in, DType::BF16, H, 1u),
            };
            pbm->tpc(k_.layernorm, t_qin, s_idx_eps, {1u, 1, 1, 1, 1}, 0, 1u, s_ik, s_qin);
            const auto s_iq = pbm->alloc_sob();
            pbm->mme(require_mme("m5_t1_idx_wq"), sc_.idx_q_in, w.idx_wq, sc_.idx_iq, s_qin, s_iq);
            const auto pp_d1 = compute_m5_idx_sram_pingpong(rt_->sram_base(), rt_->sram_usable(), sc_.idx_raw_f32);
            const auto chunks = idx_chunks_for(avail);
            std::vector<uint32_t> chunk_offs(chunks.size(), 0u);
            uint32_t off_k = 0;
            for (size_t ci = 0; ci < chunks.size(); ++ci) { chunk_offs[ci] = off_k; off_k += chunks[ci]; }
            const uint32_t kMaxD1PpChunks = 14u;
            SobHandle s_cur = s_iq;
            const float idx_ws_f = float(1.0 / (std::sqrt(double(cfg_.index_head_dim)) * std::sqrt(double(cfg_.index_heads))));
            for (size_t c_begin = 0; c_begin < chunks.size(); c_begin += kMaxD1PpChunks) {
                const uint32_t m = uint32_t(std::min<size_t>(kMaxD1PpChunks, chunks.size() - c_begin));
                const bool is_first = (c_begin == 0u);
                const bool is_last = (c_begin + m == chunks.size());
                const SobHandle s_init = is_first ? s_cur : SobHandle{};
                if (!is_first) {
                    pbm.reset();
                    mp->prepare();
                    push_plan(std::move(mp));
                    if (owned_plans.size() >= kMaxOwnedPlans) flush_tp_now();
                    mp = make_plan("pf_mtp_mqa_tok_dsa");
                    pbm = std::make_unique<PlanBuilder>(*mp);
                }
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
                        pbm->mme(require_mme("m5_d1_idx_sc_" + std::to_string(csz)),
                                 sc_.idx_iq, ik_slice_addr(slot, mtp_mi) + uint64_t(ok) * 128ull * 2ull,
                                 pp_d1.buf[bi], (w_i < 2u) ? s_init : sob_r[bi], sob_m[bi], {}, 0u, fb);
                    };
                    auto emit_t = [&](uint32_t w_i) {
                        const uint32_t bi = w_i & 1u;
                        const int fb = (bi == 0u) ? 3 : 2;
                        const uint32_t csz = chunks[c_begin + w_i];
                        const uint32_t ok = chunk_offs[c_begin + w_i];
                        const uint32_t s_idx_p[2] = {f32_bits(idx_ws_f), ok};
                        DirectTpcTensor t_is[5] = {
                            tpc_tensor_3d(pp_d1.buf[bi], DType::F32, csz, cfg_.index_heads, 1u),
                            tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 132u, 1u),
                            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                            tpc_tensor_2d(sc_.idx_sc_u16 + uint64_t(ok) * 2ull, DType::I16, csz, 1u),
                            tpc_tensor_2d(sc_.idx_tile_max_u16 + uint64_t(ok / 128u) * 2ull, DType::I16, csz / 128u, 1u),
                        };
                        pbm->tpc(k_.idx_score, t_is, s_idx_p, {csz / 128u, 1, 1, 1, 1}, 0, 24u,
                                 sob_m[bi], (w_i + 2u < m) ? sob_r[bi] : s_done, 0xa, {}, {}, fb);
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
                        const auto s_raw = pbm->alloc_sob();
                        pbm->mme(require_mme("m5_d1_idx_sc_" + std::to_string(csz)),
                                 sc_.idx_iq, ik_slice_addr(slot, mtp_mi) + uint64_t(ok) * 128ull * 2ull,
                                 raw_buf, sc_l, s_raw);
                        const SobHandle s_sc = (is_last || w_i + 1u < m) ? pbm->alloc_sob() : SobHandle{};
                        const uint32_t s_idx_p[2] = {f32_bits(idx_ws_f), ok};
                        DirectTpcTensor t_is[5] = {
                            tpc_tensor_3d(raw_buf, DType::F32, csz, cfg_.index_heads, 1u),
                            tpc_tensor_2d(sc_.idx_ikw + uint64_t(t) * 132ull * 2ull, DType::BF16, 132u, 1u),
                            tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                            tpc_tensor_2d(sc_.idx_sc_u16 + uint64_t(ok) * 2ull, DType::I16, csz, 1u),
                            tpc_tensor_2d(sc_.idx_tile_max_u16 + uint64_t(ok / 128u) * 2ull, DType::I16, csz / 128u, 1u),
                        };
                        pbm->tpc(k_.idx_score, t_is, s_idx_p, {csz / 128u, 1, 1, 1, 1}, 0, 24u, s_raw, s_sc);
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
                    tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, off_k, 1u),
                    tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, off_k / 128u, 1u),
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
                    tpc_tensor_2d(sc_.idx_sc_u16, DType::I16, off_k, 1u),
                    tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, off_k / 128u, 1u),
                    tpc_tensor_3d(sc_.idx_topk_lo, DType::I32, 64u, 24u, 1u),
                    tpc_tensor_2d(sc_.idx_bm, DType::F32, off_k / 16u, 1u),
                };
                pbm->tpc(k_.idx_topk2048_dec_vpu_bm, t_bm, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_tk_prev, s_bm);
            }
            const auto s_tk = pbm->alloc_sob();
            {
                DirectTpcTensor t_em[4] = {
                    tpc_tensor_2d(sc_.idx_tile_max_u16, DType::I16, off_k / 128u, 1u),
                    tpc_tensor_3d(sc_.idx_topk_lo, DType::I32, 64u, 24u, 1u),
                    tpc_tensor_2d(sc_.idx_bm, DType::F32, off_k / 16u, 1u),
                    tpc_tensor_1d(sc_.idx_sel_i32, DType::I32, 2048u),
                };
                pbm->tpc(k_.idx_topk2048_dec_vpu_emit, t_em, {}, {24u, 1, 1, 1, 1}, 0, 24u, s_bm, s_tk);
            }
            const auto s_gt = pbm->alloc_sob();
            DirectTpcTensor t_gt[5] = {
                tpc_tensor_2d(k_slice_addr(slot, mtp_mi), DType::BF16, D, kv_cap_),
                tpc_tensor_2d(v_slice_addr(slot, mtp_mi), DType::BF16, D, kv_cap_),
                tpc_tensor_2d(sc_.idx_sel_i32, DType::I32, 2048u, 1u),
                tpc_tensor_3d(sc_.mqa_k_sel, DType::BF16, D, 2048u, 1u),
                tpc_tensor_3d(sc_.mqa_v_sel, DType::BF16, D, 2048u, 1u),
            };
            pbm->tpc(k_.mqa_gather_kv, t_gt, {}, {128u, 1, 1, 1, 1}, 0, 24u, s_tk, s_gt);
            const auto s_qk = pbm->alloc_sob();
            pbm->mme(require_mme(m5_mme_mqa_attn(tp_world_, "qk", 2048u)),
                     sc_.mqa_q + uint64_t(t) * uint64_t(mq_loc) * 2ull,
                     sc_.mqa_k_sel, sc_.mqa_scores_f32, s_gt, s_qk);
            const auto s_sm = pbm->alloc_sob();
            DirectTpcTensor t_sm[3] = {
                tpc_tensor_3d(sc_.mqa_scores_f32, DType::F32, 2048u, NH_loc, 1u),
                tpc_tensor_1d(p_tok_addr, DType::I32, 1u),
                tpc_tensor_3d(sc_.mqa_probs_bf16, DType::BF16, 2048u, NH_loc, 1u),
            };
            pbm->tpc(k_.mqa_softmax, t_sm, s_sm_uncausal, {NH_loc, 1, 1, 1, 1}, 0, NH_loc, s_qk, s_sm);
            pbm->mme(require_mme(m5_mme_mqa_attn(tp_world_, "pv", 2048u)),
                     sc_.mqa_probs_bf16, sc_.mqa_v_sel,
                     sc_.mqa_o + uint64_t(t) * uint64_t(mq_loc) * 2ull, s_sm, SobHandle{});
        }
        pbm.reset();
        mp->prepare();
        push_plan(std::move(mp));
        if (owned_plans.size() >= kMaxOwnedPlans) flush_tp_now();
    }

    // 3. MQA wo (+ AG/AR if TP>1) + x_mid = x_m + ao + ffn_norm
    {
        auto pl_o = make_plan("pf_mtp_mqa_wo");
        PlanBuilder pb_o(*pl_o);
        const SobHandle s_wo = is_tp ? SobHandle{} : pb_o.alloc_sob();
        pb_o.mme(require_mme(m5_mme_sharded(tp_world_, T, "mqa_wo")), sc_.mqa_o, w.mqa_wo, sc_.upd_a, SobHandle{}, s_wo);
        if (is_tp) {
            pl_o->prepare();
            push_plan(std::move(pl_o));
            split_ar(sc_.upd_a, sc_.ar_recv, size_t(T) * H);

            auto pl_r = make_plan("pf_mtp_mqa_post_ar");
            PlanBuilder pb_r(*pl_r);
            SobHandle s_add_in{};
            if (chunk_use_ag) {
                s_add_in = pb_r.alloc_sob();
                DirectTpcTensor ta[2] = {
                    tpc_tensor_3d(sc_.ag_buf, DType::BF16, H, T, uint32_t(tp_world_)),
                    tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
                };
                pb_r.tpc(k_.tp_ag_reduce, ta, {}, {H / 128u, T, 1, 1, 1}, 0, std::min(H / 128u, 24u), SobHandle{}, s_add_in);
            }
            const auto s_xm = pb_r.alloc_sob();
            {
                DirectTpcTensor t[3] = {
                    tpc_tensor_2d(sc_.mtp_x_m, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.ar_recv, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.mtp_x_mid, DType::BF16, H, T),
                };
                pb_r.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add_in, s_xm);
            }
            DirectTpcTensor tf[3] = {
                tpc_tensor_2d(sc_.mtp_x_mid, DType::BF16, H, T),
                tpc_tensor_1d(w.ffn_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
            };
            pb_r.tpc(k_.rmsnorm, tf, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_xm, SobHandle{});
            pl_r->prepare();
            push_plan(std::move(pl_r));
        } else {
            const auto s_xm = pb_o.alloc_sob();
            {
                DirectTpcTensor t[3] = {
                    tpc_tensor_2d(sc_.mtp_x_m, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.mtp_x_mid, DType::BF16, H, T),
                };
                pb_o.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_wo, s_xm);
            }
            DirectTpcTensor tf[3] = {
                tpc_tensor_2d(sc_.mtp_x_mid, DType::BF16, H, T),
                tpc_tensor_1d(w.ffn_norm, DType::BF16, H),
                tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
            };
            pb_o.tpc(k_.rmsnorm, tf, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_xm, SobHandle{});
            pl_o->prepare();
            push_plan(std::move(pl_o));
        }
    }

    // 4. Shortcut MXFP4 MoE + Shared + x_out = x_mid + fo + mh_final = rms_norm(x_out, MTP.norm)
    {
        auto pf = make_plan("pf_mtp_moe");
        PlanBuilder pbf(*pf);
        const auto s_gt = pbf.alloc_sob();
        pbf.mme(require_mme(m5_mme_name(T, "moe_gate")), sc_.x_sc, w.moe_gate_bf16, sc_.rlogits_f32, SobHandle{}, s_gt);
        const auto s_dn = pbf.alloc_sob();
        pbf.mme(require_mme(m5_mme_name(T, "moe_down")), sc_.x_sc, w.moe_down, sc_.moe_lat, s_gt, s_dn);
        const auto s_rt = pbf.alloc_sob();
        {
            DirectTpcTensor t[4] = {
                tpc_tensor_2d(sc_.rlogits_f32, DType::F32, cfg_.experts, T),
                tpc_tensor_1d(w.moe_bias, DType::F32, cfg_.experts),
                tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
            };
            pbf.tpc(k_.route512, t, s_routed, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_dn, s_rt);
        }
        const auto s_mu = pbf.alloc_sob();
        {
            DirectTpcTensor t[5] = {
                tpc_tensor_2d(sc_.moe_lat, DType::BF16, cfg_.moe_latent, T),
                tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                tpc_tensor_3d(w.moe_w1_wq, DType::U8, mi_loc, cfg_.moe_latent / 2u, cfg_.experts),
                tpc_tensor_3d(w.moe_w1_bs, DType::U8, mi_loc, cfg_.moe_latent / 32u, cfg_.experts),
                tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, T),
            };
            const uint32_t g_up = (mi_loc / 256u) * J * T;
            pbf.tpc(k_.moe_up_mxfp4, t, s_clamp, {g_up, 1, 1, 1, 1}, 0, std::min(g_up, 24u), s_rt, s_mu);
        }
        const auto s_md = pbf.alloc_sob();
        {
            DirectTpcTensor t[5] = {
                tpc_tensor_3d(sc_.moe_act, DType::BF16, mi_loc, J, T),
                tpc_tensor_2d(sc_.top_idx_i32, DType::I32, J, T),
                tpc_tensor_3d(w.moe_w2_wq, DType::U8, cfg_.moe_latent, mi_loc / 2u, cfg_.experts),
                tpc_tensor_3d(w.moe_w2_bs, DType::U8, cfg_.moe_latent, mi_loc / 32u, cfg_.experts),
                tpc_tensor_3d(sc_.moe_ys, DType::BF16, cfg_.moe_latent, J, T),
            };
            const uint32_t g_dn = (cfg_.moe_latent / 256u) * J * T;
            pbf.tpc(k_.moe_dn_mxfp4, t, {}, {g_dn, 1, 1, 1, 1}, 0, std::min(g_dn, 24u), s_mu, s_md);
        }
        if (is_tp) {
            const auto s_sh1 = pbf.alloc_sob();
            pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "sh_w1")), sc_.x_ffn, w.sh_w1, sc_.sh_h1, s_md, s_sh1);
            const auto s_sha = pbf.alloc_sob();
            {
                DirectTpcTensor t[2] = {
                    tpc_tensor_2d(sc_.sh_h1, DType::BF16, si_loc, T),
                    tpc_tensor_2d(sc_.sh_a1, DType::BF16, si_loc, T),
                };
                pbf.tpc(k_.clamped_relu2, t, s_clamp, {si_loc / 128u, T, 1, 1, 1},
                        (T >= 24u) ? 1u : 0u, (T >= 24u) ? 24u : std::min(si_loc / 128u, 24u), s_sh1, s_sha);
            }
            const auto s_sh2 = pbf.alloc_sob();
            pbf.mme(require_mme(m5_mme_sharded(tp_world_, T, "sh_w2")), sc_.sh_a1, w.sh_w2, sc_.upd_b, s_sha, s_sh2);
            {
                DirectTpcTensor t[4] = {
                    tpc_tensor_3d(sc_.moe_ys, DType::BF16, cfg_.moe_latent, J, T),
                    tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                    tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.ar_send, DType::BF16, ar_moe_dim, T),
                };
                pbf.tpc(k_.moe_pack_ar, t, {}, {ar_moe_dim / 128u, T, 1, 1, 1}, 0, 24u, s_sh2, SobHandle{});
            }
            pf->prepare();
            push_plan(std::move(pf));
            split_ar(sc_.ar_send, sc_.ar_recv, size_t(T) * ar_moe_dim);

            auto pf_p = make_plan("pf_mtp_moe_post_ar");
            PlanBuilder pbf_p(*pf_p);
            SobHandle s_un_in{};
            if (chunk_use_ag) {
                s_un_in = pbf_p.alloc_sob();
                DirectTpcTensor ta[2] = {
                    tpc_tensor_3d(sc_.ag_buf, DType::BF16, ar_moe_dim, T, uint32_t(tp_world_)),
                    tpc_tensor_2d(sc_.ar_recv, DType::BF16, ar_moe_dim, T),
                };
                pbf_p.tpc(k_.tp_ag_reduce, ta, {}, {ar_moe_dim / 128u, T, 1, 1, 1}, 0, std::min(ar_moe_dim / 128u, 24u), SobHandle{}, s_un_in);
            }
            const auto s_un = pbf_p.alloc_sob();
            {
                DirectTpcTensor t[4] = {
                    tpc_tensor_2d(sc_.ar_recv, DType::BF16, ar_moe_dim, T),
                    tpc_tensor_1d(w.moe_norm, DType::BF16, cfg_.moe_latent),
                    tpc_tensor_2d(sc_.moe_comb, DType::BF16, cfg_.moe_latent, T),
                    tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                };
                pbf_p.tpc(k_.moe_unpack_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_un_in, s_un);
            }
            const auto s_up = pbf_p.alloc_sob();
            pbf_p.mme(require_mme(m5_mme_name(T, "moe_up")), sc_.moe_comb, w.moe_up, sc_.upd_a, s_un, s_up);
            const auto s_add = pbf_p.alloc_sob();
            {
                DirectTpcTensor t[3] = {
                    tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                };
                pbf_p.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_up, s_add);
            }
            const auto s_xo = pbf_p.alloc_sob();
            {
                DirectTpcTensor t[3] = {
                    tpc_tensor_2d(sc_.mtp_x_mid, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.mtp_x_out, DType::BF16, H, T),
                };
                pbf_p.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, s_xo);
            }
            DirectTpcTensor tn[3] = {
                tpc_tensor_2d(sc_.mtp_x_out, DType::BF16, H, T),
                tpc_tensor_1d(mtp_.norm, DType::BF16, H),
                tpc_tensor_2d(out_mh_final_addr, DType::BF16, H, T),
            };
            pbf_p.tpc(k_.rmsnorm, tn, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_xo, SobHandle{});
            pf_p->prepare();
            push_plan(std::move(pf_p));
        } else {
            const auto s_cb = pbf.alloc_sob();
            {
                DirectTpcTensor t[4] = {
                    tpc_tensor_3d(sc_.moe_ys, DType::BF16, cfg_.moe_latent, J, T),
                    tpc_tensor_2d(sc_.top_rw_f32, DType::F32, J, T),
                    tpc_tensor_1d(w.moe_norm, DType::BF16, cfg_.moe_latent),
                    tpc_tensor_2d(sc_.moe_comb, DType::BF16, cfg_.moe_latent, T),
                };
                pbf.tpc(k_.moe_combine_norm, t, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_md, s_cb);
            }
            const auto s_up = pbf.alloc_sob();
            pbf.mme(require_mme(m5_mme_name(T, "moe_up")), sc_.moe_comb, w.moe_up, sc_.upd_a, s_cb, s_up);
            const auto s_sh1 = pbf.alloc_sob();
            pbf.mme(require_mme(m5_mme_name(T, "sh_w1")), sc_.x_ffn, w.sh_w1, sc_.sh_h1, s_up, s_sh1);
            const auto s_sha = pbf.alloc_sob();
            {
                DirectTpcTensor t[2] = {
                    tpc_tensor_2d(sc_.sh_h1, DType::BF16, cfg_.shared_inter, T),
                    tpc_tensor_2d(sc_.sh_a1, DType::BF16, cfg_.shared_inter, T),
                };
                pbf.tpc(k_.clamped_relu2, t, s_clamp, {cfg_.shared_inter / 128u, T, 1, 1, 1}, 0, 24u, s_sh1, s_sha);
            }
            const auto s_sh2 = pbf.alloc_sob();
            pbf.mme(require_mme(m5_mme_name(T, "sh_w2")), sc_.sh_a1, w.sh_w2, sc_.upd_b, s_sha, s_sh2);
            const auto s_add = pbf.alloc_sob();
            {
                DirectTpcTensor t[3] = {
                    tpc_tensor_2d(sc_.upd_a, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.upd_b, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                };
                pbf.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_sh2, s_add);
            }
            const auto s_xo = pbf.alloc_sob();
            {
                DirectTpcTensor t[3] = {
                    tpc_tensor_2d(sc_.mtp_x_mid, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.x_ffn, DType::BF16, H, T),
                    tpc_tensor_2d(sc_.mtp_x_out, DType::BF16, H, T),
                };
                pbf.tpc(k_.bf16_add, t, {}, {H / 128u, T, 1, 1, 1}, 0, 24u, s_add, s_xo);
            }
            DirectTpcTensor tn[3] = {
                tpc_tensor_2d(sc_.mtp_x_out, DType::BF16, H, T),
                tpc_tensor_1d(mtp_.norm, DType::BF16, H),
                tpc_tensor_2d(out_mh_final_addr, DType::BF16, H, T),
            };
            pbf.tpc(k_.rmsnorm, tn, s_eps, {T, 1, 1, 1, 1}, 0, std::min(T, 24u), s_xo, SobHandle{});
            pf->prepare();
            push_plan(std::move(pf));
        }
    }

    // 5. Optional LM Head + Argmax on last row
    if (want_logits || want_argmax) {
        auto ph = make_plan("pf_mtp_lmhead");
        PlanBuilder pbh(*ph);
        const uint64_t h_last = out_mh_final_addr + uint64_t(T - 1u) * H * 2ull;
        const uint64_t lm_hi = lm_head_w_ + uint64_t(VH) * H * 2ull;
        if (is_tp) {
            const auto s_l0 = pbh.alloc_sob();
            pbh.mme(require_mme(m5_mme_lmhead(tp_world_, 1u)), h_last, lm_head_w_, sc_.logits_lo, SobHandle{}, s_l0);
            const auto s_a0 = pbh.alloc_sob();
            DirectTpcTensor t[4] = {
                tpc_tensor_1d(sc_.logits_lo, DType::F32, V_loc),
                tpc_tensor_1d(sc_.arg_pv, DType::F32, 24u),
                tpc_tensor_1d(sc_.arg_pi, DType::I32, 24u),
                tpc_tensor_1d(sc_.arg_out, DType::I32, 2u),
            };
            pbh.tpc(k_.argmax_f32, t, s_arg0, {24u, 1, 1, 1, 1}, 0, 24u, s_l0, s_a0);
            pbh.tpc(k_.argmax_f32, t, s_arg1, {1u, 1, 1, 1, 1}, 0, 1u, s_a0, SobHandle{});
        } else {
            const auto s_l0 = pbh.alloc_sob();
            const SobHandle s_l1 = want_argmax ? pbh.alloc_sob() : SobHandle{};
            pbh.mme(require_mme("m5_t1_lmhead_h"), h_last, lm_head_w_, sc_.logits_full, SobHandle{}, s_l0);
            pbh.mme(require_mme("m5_t1_lmhead_h"), h_last, lm_hi, sc_.logits_full + uint64_t(VH) * 4ull, s_l0, s_l1);
            if (want_argmax) {
                const auto s_a0 = pbh.alloc_sob();
                DirectTpcTensor t[4] = {
                    tpc_tensor_1d(sc_.logits_full, DType::F32, V),
                    tpc_tensor_1d(sc_.arg_pv, DType::F32, 24u),
                    tpc_tensor_1d(sc_.arg_pi, DType::I32, 24u),
                    tpc_tensor_1d(sc_.arg_out, DType::I32, 2u),
                };
                pbh.tpc(k_.argmax_f32, t, s_arg0, {24u, 1, 1, 1, 1}, 0, 24u, s_l1, s_a0);
                pbh.tpc(k_.argmax_f32, t, s_arg1, {1u, 1, 1, 1, 1}, 0, 1u, s_a0, SobHandle{});
            }
        }
        ph->prepare();
        push_plan(std::move(ph));
    }

    flush_tp_now();

    if (out_logits) {
        if (is_tp) {
            comm_->all_gather(sc_.logits_lo, sc_.logits_full, V_loc, hcclFloat32);
            comm_->synchronize();
        }
        out_logits->resize(V);
        rt_->download_sync(sc_.logits_full, out_logits->data(), size_t(V) * 4u);
    }
    if (want_argmax && out_argmax) {
        if (is_tp) {
            std::vector<int32_t> nx;
            merge_distributed_argmax(1u, nx);
            *out_argmax = nx[0];
        } else {
            rt_->download_sync(sc_.arg_out, out_argmax, 4u);
        }
    }
}

Mistral5Engine::M5CachedCommitH& Mistral5Engine::ensure_commit_h_plan(uint32_t slot_idx) {
    if (slot_idx >= kMaxMtpBatch) {
        throw std::out_of_range("mistral5: ensure_commit_h_plan slot_idx out of range");
    }
    ScopedM5PlanPin pin(this, grp_bit(kGrpMtpKvSync));
    if (commit_h_plans_[slot_idx]) return *commit_h_plans_[slot_idx];
    const uint32_t H = cfg_.hidden;
    auto ch = std::make_unique<M5CachedCommitH>();
    auto pl = std::make_unique<DirectPlan>(*rt_);
    pl->set_tpc_lean(true);
    if (rt_->device_tick_enabled()) pl->set_prof_tag("m5_commit_h");
    PlanBuilder pb(*pl);
    ch->h_src = pb.alloc_addr_patch();
    ch->h_dst = pb.alloc_addr_patch();
    DirectTpcTensor t[2] = {
        tpc_tensor_1d(sc_.h_final, DType::BF16, H),
        tpc_tensor_1d(sc_.mtp_h_in, DType::BF16, H),
    };
    const AddrPatchHandle th[2] = {ch->h_src, ch->h_dst};
    pb.tpc(k_.bf16_copy, t, {}, {H / 128u, 1u, 1u, 1u, 1u}, 0u,
           std::min<uint32_t>(H / 128u, 24u), SobHandle{}, SobHandle{}, 0xa, th);
    pl->prepare();
    ch->plan = std::move(pl);
    commit_h_plans_[slot_idx] = std::move(ch);
    return *commit_h_plans_[slot_idx];
}

Mistral5Engine::M5CachedMtpKvSync& Mistral5Engine::ensure_mtp_kvsync_plan(uint32_t csz) {
    static constexpr uint32_t kSizes[8] = {1u, 2u, 3u, 4u, 8u, 32u, 128u, 512u};
    int idx = -1;
    for (int i = 0; i < 8; ++i) {
        if (kSizes[i] == csz) { idx = i; break; }
    }
    if (idx < 0) {
        throw std::invalid_argument("mistral5: ensure_mtp_kvsync_plan unsupported csz=" + std::to_string(csz));
    }
    ScopedM5PlanPin pin(this, grp_bit(kGrpMtpKvSync));
    if (mtp_kvsync_plans_[size_t(idx)]) return *mtp_kvsync_plans_[size_t(idx)];

    const uint32_t H = cfg_.hidden;
    const uint32_t V = cfg_.vocab;
    const uint32_t D = cfg_.head_dim;
    const uint32_t mq_loc = mqa_q_loc();
    const uint32_t mqkv_loc = mqa_qkv_loc();
    const uint32_t mtp_mi = mtp_mqa_idx();
    const auto& w = mtp_.l0;
    const uint32_t s_eps[1] = {f32_bits(cfg_.rms_norm_eps)};
    const uint32_t s_idx_eps[1] = {f32_bits(cfg_.indexer_norm_eps)};
    const uint32_t tm_sub = (csz == 3u) ? 4u : ((csz == 512u) ? 128u : csz);

    auto kp = std::make_unique<M5CachedMtpKvSync>();
    kp->csz = csz;
    auto pl = std::make_unique<DirectPlan>(*rt_);
    pl->set_tpc_merge(false);
    pl->set_tpc_lean(true);
    pl->set_mme_merge(true);
    if (rt_->device_tick_enabled()) pl->set_prof_tag("m5_mtp_kvsync");
    PlanBuilder pb(*pl);

    kp->h_h_in = pb.alloc_addr_patch();
    kp->h_k = pb.alloc_addr_patch();
    kp->h_v = pb.alloc_addr_patch();
    kp->h_ik = pb.alloc_addr_patch();

    const auto s_eh = pb.alloc_sob();
    {
        DirectTpcTensor t[6] = {
            tpc_tensor_2d(embed_w_, DType::BF16, H, V),
            tpc_tensor_1d(sc_.mtp_tok_ids, DType::I32, csz),
            tpc_tensor_2d(sc_.mtp_h_in, DType::BF16, H, csz),
            tpc_tensor_1d(mtp_.norm_e, DType::BF16, H),
            tpc_tensor_1d(mtp_.norm_h, DType::BF16, H),
            tpc_tensor_2d(sc_.mtp_eh, DType::BF16, 2u * H, csz),
        };
        const AddrPatchHandle th[6] = {AddrPatchHandle{}, AddrPatchHandle{}, kp->h_h_in,
                                       AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}};
        pb.tpc(k_.mtp_prep, t, s_eps, {2u, csz, 1u, 1u, 1u}, 0u, std::min<uint32_t>(2u * csz, 24u), SobHandle{}, s_eh, 0xa, th);
    }
    auto emit_kv_mme = [&](const std::string& base_name, uint32_t K, uint32_t N,
                           uint64_t a, uint64_t b_w, uint64_t c, SobHandle ws, SobHandle ss) {
        const auto& tm = require_mme(base_name);
        if (csz <= 128u) { pb.mme(tm, a, b_w, c, ws, ss); return; }
        SobHandle cw = ws;
        for (uint32_t ti = 0; ti < csz; ti += 128u) {
            const SobHandle cs = (ti + 128u == csz) ? ss : pb.alloc_sob();
            pb.mme(tm, a + uint64_t(ti) * K * 2ull, b_w, c + uint64_t(ti) * N * 2ull, cw, cs);
            cw = cs;
        }
    };
    const auto s_lin = pb.alloc_sob();
    emit_kv_mme(m5_mme_sharded(2, tm_sub, "dense_w2"), 2u * H, H, sc_.mtp_eh, mtp_.linear, sc_.mtp_x_m, s_eh, s_lin);
    const auto s_an = pb.alloc_sob();
    {
        DirectTpcTensor t[3] = {
            tpc_tensor_2d(sc_.mtp_x_m, DType::BF16, H, csz),
            tpc_tensor_1d(w.attn_norm, DType::BF16, H),
            tpc_tensor_2d(sc_.x_attn, DType::BF16, H, csz),
        };
        pb.tpc(k_.rmsnorm, t, s_eps, {csz, 1u, 1u, 1u, 1u}, 0u, std::min<uint32_t>(csz, 24u), s_lin, s_an);
    }
    const auto s_qkv = pb.alloc_sob();
    emit_kv_mme(m5_mme_sharded(tp_world_, tm_sub, "mqa_qkv"), H, mqkv_loc, sc_.x_attn, w.mqa_wqkv, sc_.mqa_qkv, s_an, s_qkv);
    const auto s_ikw = pb.alloc_sob();
    emit_kv_mme(m5_mme_name(tm_sub, "idx_wkw"), H, 132u, sc_.x_attn, w.idx_wkw, sc_.idx_ikw, s_qkv, s_ikw);
    const auto s_cm = pb.alloc_sob();
    {
        DirectTpcTensor t_cm[5] = {
            tpc_tensor_2d(sc_.mqa_qkv, DType::BF16, mqkv_loc, csz),
            tpc_tensor_1d(sc_.mtp_pos0, DType::I32, 1u),
            tpc_tensor_2d(sc_.mqa_q, DType::BF16, mq_loc, csz),
            tpc_tensor_2d(k_slice_addr(0u, mtp_mi), DType::BF16, D, kv_cap_),
            tpc_tensor_2d(v_slice_addr(0u, mtp_mi), DType::BF16, D, kv_cap_),
        };
        const AddrPatchHandle th_cm[5] = {AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}, kp->h_k, kp->h_v};
        const uint32_t s_cm_nv[1] = {0u};
        pb.tpc(k_.mqa_qkv_commit, t_cm, s_cm_nv, {mqkv_loc / 128u, csz, 1u, 1u, 1u}, 0u, 24u, s_ikw, s_cm, 0xa, th_cm);
    }
    {
        DirectTpcTensor t_ik[4] = {
            tpc_tensor_strided(sc_.idx_ikw, DType::BF16, 2, {128u, csz, 1u, 1u, 1u}, {1u, 132u, 0u, 0u, 0u}),
            tpc_tensor_1d(w.idx_k_norm_w, DType::BF16, 128u),
            tpc_tensor_1d(w.idx_k_norm_b, DType::BF16, 128u),
            tpc_tensor_2d(ik_slice_addr(0u, mtp_mi), DType::BF16, 128u, csz),
        };
        const AddrPatchHandle th_ik[4] = {AddrPatchHandle{}, AddrPatchHandle{}, AddrPatchHandle{}, kp->h_ik};
        pb.tpc(k_.layernorm, t_ik, s_idx_eps, {csz, 1u, 1u, 1u, 1u}, 0u, std::min<uint32_t>(csz, 24u), s_cm, SobHandle{}, 0xa, th_ik);
    }
    pl->prepare();
    kp->plan = std::move(pl);
    mtp_kvsync_plans_[size_t(idx)] = std::move(kp);
    return *mtp_kvsync_plans_[size_t(idx)];
}

void Mistral5Engine::sync_mtp_kv_chunk_device(uint32_t slot,
                                              std::span<const int32_t> tokens,
                                              uint64_t h_in_dev_addr,
                                              uint32_t mtp_pos0) {
    if (!has_mtp_ || tokens.empty()) return;
    ensure_slot_kv_cap(slot, mtp_pos0 + uint32_t(tokens.size()));
    const uint32_t H = cfg_.hidden;
    const uint32_t mtp_mi = mtp_mqa_idx();
    static constexpr uint32_t kChunks[] = {512u, 128u, 32u, 8u, 4u, 3u, 2u, 1u};
    size_t off = 0;
    while (off < tokens.size()) {
        const size_t rem = tokens.size() - off;
        uint32_t csz = 1u;
        for (uint32_t c : kChunks) {
            if (rem >= c) { csz = c; break; }
        }
        const uint32_t p0 = mtp_pos0 + uint32_t(off);
        const uint64_t h_addr = h_in_dev_addr + uint64_t(off) * uint64_t(H) * 2ull;
        const std::array<DirectRuntime::PdmaH2D, 2> xfers = {{
            {tokens.data() + off, sc_.mtp_tok_ids, uint32_t(csz * 4u)},
            {&p0, sc_.mtp_pos0, 4u},
        }};
        rt_->pdma_h2d_scatter_sync(xfers);
        auto& kp = ensure_mtp_kvsync_plan(csz);
        patch_addr(*kp.plan, kp.h_h_in, h_addr);
        patch_addr(*kp.plan, kp.h_k, k_slice_addr(slot, mtp_mi));
        patch_addr(*kp.plan, kp.h_v, v_slice_addr(slot, mtp_mi));
        patch_addr(*kp.plan, kp.h_ik, ik_slice_addr(slot, mtp_mi) + uint64_t(p0) * 128ull * 2ull);
        DirectPlan* plist[1] = {kp.plan.get()};
        rt_->run_chain(plist);
        off += csz;
    }
}

void Mistral5Engine::sync_mtp_kv_rows(uint32_t slot,
                                      std::span<const int32_t> tokens,
                                      const uint16_t* h_in_bf16,
                                      uint32_t mtp_pos0) {
    if (!has_mtp_ || tokens.empty()) return;
    ensure_slot_kv_cap(slot, mtp_pos0 + uint32_t(tokens.size()));
    const uint32_t H = cfg_.hidden;
    static constexpr uint32_t kChunks[] = {512u, 128u, 32u, 8u, 4u, 3u, 2u, 1u};
    size_t off = 0;
    while (off < tokens.size()) {
        const size_t rem = tokens.size() - off;
        uint32_t csz = 1u;
        for (uint32_t c : kChunks) {
            if (rem >= c) { csz = c; break; }
        }
        rt_->pdma_h2d_sync(h_in_bf16 + off * size_t(H), sc_.mtp_h_in, size_t(csz) * size_t(H) * 2u);
        sync_mtp_kv_chunk_device(slot, tokens.subspan(off, csz), sc_.mtp_h_in, mtp_pos0 + uint32_t(off));
        off += csz;
    }
}

void Mistral5Engine::eval_mtp1_oracle(std::span<const int32_t> prompt_ids,
                                      int32_t pred0,
                                      std::vector<float>& out_mtp1_logits) {
    if (!has_mtp_) throw std::runtime_error("mistral5: MTP weights not loaded");
    if (prompt_ids.empty()) throw std::invalid_argument("mistral5: eval_mtp1_oracle empty prompt");
    reset_slot(0u);
    prefill_slot(0u, prompt_ids, nullptr, nullptr, nullptr);
    run_mtp_forward_chunk(0u,
                          std::span<const int32_t>(&pred0, 1),
                          slots_[0].last_h_final.address(),
                          uint32_t(prompt_ids.size() - 1u),
                          /*want_logits=*/true,
                          /*want_argmax=*/false,
                          nullptr,
                          &out_mtp1_logits,
                          sc_.mtp_h_final);
}

void Mistral5Engine::decode_mtp_step(uint32_t slot,
                                     int32_t last_tok,
                                     uint32_t max_new_tokens,
                                     std::vector<int32_t>& out_tokens,
                                     uint32_t* out_drafted,
                                     uint32_t* out_accepted,
                                     M5MtpTickBreakdown* out_ticks,
                                     uint32_t max_draft_depth,
                                     const M5MtpSampleConfig* sample_cfg) {
    out_tokens.clear();
    if (out_drafted) *out_drafted = 0u;
    if (out_accepted) *out_accepted = 0u;
    const bool cap_ticks = (out_ticks != nullptr && rt_->device_tick_enabled());
    if (out_ticks) *out_ticks = M5MtpTickBreakdown{};
    if (!has_mtp_) throw std::runtime_error("mistral5: MTP weights not loaded");
    if (slot >= max_slots_) throw std::out_of_range("mistral5: decode_mtp_step slot out of range");
    if (max_new_tokens == 0u) return;

    auto& sl = slots_[slot];
    if (!sl.has_last_h || sl.pos == 0u) {
        throw std::runtime_error("mistral5: decode_mtp_step requires prefilled slot with valid last_h_final");
    }
    if (sl.pos + 1u > kv_cap_) throw std::runtime_error("mistral5: decode_mtp_step exceeds kv_cap");
    const uint32_t need_mtp = std::min<uint32_t>(kv_cap_, sl.pos + std::min({cfg_.mtp_depth, 3u, max_draft_depth}) + 2u);
    ensure_slot_kv_cap(slot, need_mtp);
    const uint32_t cap = slot_kv_cap(slot);
    if (sl.pos + 1u > cap) throw std::runtime_error("mistral5: decode_mtp_step exceeds kv_cap");

    const uint32_t H = cfg_.hidden;
    const uint32_t V = cfg_.vocab;
    const bool is_tp = (tp_world_ > 1);
    if (tp_rank_ == 0) sl.history.add_gen(last_tok);
    const uint32_t eff_depth = std::min({cfg_.mtp_depth, 3u, max_draft_depth});
    const uint32_t max_k_kv = (cap > sl.pos + 2u) ? (cap - sl.pos - 2u) : 0u;
    const uint32_t k = (eff_depth == 0u) ? 0u : std::min({eff_depth, max_new_tokens - 1u, max_k_kv});
    const SamplingPenaltyParams pen = (sample_cfg != nullptr) ? sample_cfg->penalty_params() : SamplingPenaltyParams{};
    const bool has_pen = pen.has_penalties();
    const bool is_stoch = (sample_cfg != nullptr && sample_cfg->temperature > 1e-4f);
    const bool need_cert_path = is_stoch || has_pen;
    const float min_p = (sample_cfg != nullptr) ? sample_cfg->min_p : 0.0f;

    // Safe 1-token fallback if no draft room remains (or gamma == 0).
    if (k == 0u) {
        int32_t nxt = -1;
        if (!need_cert_path) {
            run_forward_chunk(std::span<const uint32_t>(&slot, 1),
                              std::span<const int32_t>(&last_tok, 1),
                              /*is_single_slot=*/true,
                              /*want_logits=*/false, /*want_argmax=*/true,
                              &nxt, nullptr, nullptr, /*want_h_final=*/true);
        } else {
            std::vector<float> lg;
            run_forward_chunk(std::span<const uint32_t>(&slot, 1),
                              std::span<const int32_t>(&last_tok, 1),
                              /*is_single_slot=*/true,
                              /*want_logits=*/true, /*want_argmax=*/false,
                              nullptr, &lg, nullptr, /*want_h_final=*/true);
            if (tp_rank_ == 0) {
                if (has_pen) apply_penalties_to_span(lg.data(), size_t(V), pen, &sl.history);
                if (!is_stoch) {
                    float bv = -std::numeric_limits<float>::infinity();
                    int32_t bi = 0;
                    for (uint32_t v = 0; v < V; ++v) {
                        if (std::isfinite(lg[v]) && lg[v] > bv) { bv = lg[v]; bi = int32_t(v); }
                    }
                    nxt = bi;
                } else {
                    std::vector<std::pair<float, int32_t>> probs;
                    double sum = 0.0;
                    size_t keep = 0;
                    build_filtered_dist_from_logits(lg.data(), size_t(V), sample_cfg->temperature,
                                                    int(sample_cfg->top_k), sample_cfg->top_p,
                                                    probs, sum, keep, min_p);
                    std::mt19937_64 rng(splitmix64(sample_cfg->seed));
                    nxt = sample_filtered_dist(probs, sum, keep, rng);
                }
            }
            if (is_tp) {
                coord_->bcast_i32(tp_rank_, &nxt, 1u);
            }
        }
        sl.has_last_h = false;
        out_tokens.push_back(nxt);
        mtp_stats_.steps += 1u;
        return;
    }

    const uint32_t stride = (eff_depth == 1u) ? 2u : 4u;

    // 1. Draft k tokens using cached single-layer MTP.L0 (0 per-step prepare()!).
    const uint32_t pos0 = sl.pos;
    const int b0 = sl.state_bank;
    std::array<int32_t, 3> drafts{};
    std::array<DraftSparseDist, 3> q_dists{};
    for (uint32_t d = 0; d < k; ++d) {
        const int32_t in_tok = (d == 0u) ? last_tok : drafts[d - 1u];
        const uint64_t h_in = (d == 0u) ? sl.last_h_final.address()
                            : (((d - 1u) & 1u) ? sc_.mtp_h_final : sc_.mtp_draft_h);
        const uint64_t h_out = (d & 1u) ? sc_.mtp_h_final : sc_.mtp_draft_h;
        int32_t dt = -1;
        std::chrono::steady_clock::time_point td0{};
        if (cap_ticks) {
            if (coord_) coord_->barrier();
            rt_->reset_device_tick_buffer();
            if (coord_) coord_->barrier();
            td0 = std::chrono::steady_clock::now();
        }
        if (!need_cert_path) {
            run_cached_mtp_step(slot,
                                std::span<const int32_t>(&in_tok, 1),
                                h_in,
                                pos0 - 1u + d,
                                /*want_argmax=*/true,
                                &dt, h_out);
        } else {
            const uint32_t d_pos = pos0 - 1u + d;
            std::vector<M5TopKCert> d_certs;
            run_cached_mtp_batch(std::span<const uint32_t>(&slot, 1),
                                 std::span<const int32_t>(&in_tok, 1),
                                 std::span<const uint32_t>(&d_pos, 1),
                                 /*n_real=*/1u, h_in, /*want_argmax=*/false, nullptr, h_out,
                                 nullptr, &d_certs);
            if (!is_stoch) {
                if (tp_rank_ == 0) {
                    if (!argmax_from_cert_with_penalties(d_certs[0], pen, &sl.history, drafts.data(), d, dt)) {
                        dt = argmax_from_cert(d_certs[0]);
                    }
                }
                if (is_tp) coord_->bcast_i32(tp_rank_, &dt, 1u);
            } else {
                bool need_fb = false;
                float row_xsc = 1.0f;
                double sum = 0.0;
                size_t keep = 0;
                const uint32_t Vd = draft_vocab_;
                if (tp_rank_ == 0) {
                    row_xsc = d_certs[0].row_xsc;
                    if (!build_filtered_dist_from_cert(d_certs[0], size_t(Vd), sample_cfg->temperature,
                                                       int(sample_cfg->top_k), sample_cfg->top_p,
                                                       host_probs_buf_, sum, keep, min_p,
                                                       has_pen ? &pen : nullptr, &sl.history, drafts.data(), d)) {
                        need_fb = true;
                    }
                }
                if (is_tp) {
                    int32_t fb_i32 = need_fb ? 1 : 0;
                    coord_->bcast_i32(tp_rank_, &fb_i32, 1u);
                    need_fb = (fb_i32 != 0);
                }
                if (need_fb) {
                    download_batch_logits(1u, 1u, host_draft_logits_, Vd);
                    std::vector<float> sc_glob;
                    if (is_tp) {
                        sc_glob.resize(size_t(tp_world_) * lm_head_f8_sc_host_.size());
                        coord_->oob_allgather(tp_rank_, lm_head_f8_sc_host_.data(), sc_glob.data(),
                                              lm_head_f8_sc_host_.size() * sizeof(float));
                    }
                    if (tp_rank_ == 0) {
                        const float* sc_ptr = is_tp ? sc_glob.data() : lm_head_f8_sc_host_.data();
                        for (uint32_t v = 0; v < Vd; ++v) host_draft_logits_[v] *= sc_ptr[v] * row_xsc;
                        if (has_pen) {
                            apply_penalties_to_span(host_draft_logits_.data(), size_t(Vd), pen, &sl.history,
                                                    drafts.data(), d);
                        }
                        build_filtered_dist_from_logits(host_draft_logits_.data(), size_t(Vd),
                                                        sample_cfg->temperature, int(sample_cfg->top_k),
                                                        sample_cfg->top_p, host_probs_buf_, sum, keep, min_p);
                    }
                }
                if (tp_rank_ == 0) {
                    q_dists[d].build_from_filtered(host_probs_buf_, sum, keep);
                    std::mt19937_64 rng(splitmix64(sample_cfg->seed + 0x9e3779b97f4a7c15ULL * uint64_t(d + 1u)));
                    dt = sample_filtered_dist(host_probs_buf_, sum, keep, rng);
                }
                if (is_tp) {
                    coord_->bcast_i32(tp_rank_, &dt, 1u);
                }
            }
        }
        if (cap_ticks) {
            const auto td1 = std::chrono::steady_clock::now();
            out_ticks->draft_host_ms.push_back(
                std::chrono::duration<double, std::milli>(td1 - td0).count());
            out_ticks->draft_events.push_back(rt_->collect_device_ticks());
            out_ticks->dropped_ticks += rt_->device_tick_dropped();
        }
        drafts[d] = dt;
    }

    // 2. Verify stride tokens on trunk using cached verify chain (0 per-step prepare()!).
    const uint32_t n_ver = 1u + k;
    std::vector<int32_t> ver_toks(stride, last_tok);
    ver_toks[0] = last_tok;
    for (uint32_t j = 0; j < k; ++j) ver_toks[1u + j] = drafts[j];

    std::vector<int32_t> targets;
    std::vector<M5TopKCert> ver_certs;
    std::chrono::steady_clock::time_point tv0{};
    if (cap_ticks) {
        if (coord_) coord_->barrier();
        rt_->reset_device_tick_buffer();
        if (coord_) coord_->barrier();
        tv0 = std::chrono::steady_clock::now();
    }
    run_cached_verify(slot, std::span<const int32_t>(ver_toks.data(), stride), n_ver, targets, stride,
                      nullptr, need_cert_path ? &ver_certs : nullptr);
    if (cap_ticks) {
        const auto tv1 = std::chrono::steady_clock::now();
        out_ticks->verify_host_ms = std::chrono::duration<double, std::milli>(tv1 - tv0).count();
        out_ticks->verify_events = rt_->collect_device_ticks();
        out_ticks->dropped_ticks += rt_->device_tick_dropped();
    }

    // 3. Acceptance: exact greedy argmax, penalized greedy, or exact lossless Leviathan verification from Top-K certificate.
    uint32_t accept = 1u;
    const int32_t stop_burst_tok = (sample_cfg != nullptr) ? sample_cfg->stop_burst_tok : -1;
    auto is_burst_stop = [stop_burst_tok](int32_t t) noexcept {
        return stop_burst_tok >= 0 && t == stop_burst_tok;
    };
    if (!need_cert_path) {
        out_tokens.push_back(targets[0]);
        for (uint32_t j = 0; j < k; ++j) {
            // `[/THINK]` sentinel: stop the burst immediately so the caller can switch guided masking
            // for the very next token without any KV/GDP desync (accept == out_tokens.size()).
            if (is_burst_stop(out_tokens.back())) break;
            if (drafts[j] == targets[j]) {
                out_tokens.push_back(targets[1u + j]);
                ++accept;
            } else {
                break;
            }
        }
    } else if (!is_stoch) {
        std::vector<uint8_t> need_fb(n_ver, 0u);
        std::vector<int32_t> ver_targets(n_ver, 0);
        int32_t any_fb = 0;
        if (tp_rank_ == 0) {
            for (uint32_t j = 0; j < n_ver; ++j) {
                if (!argmax_from_cert_with_penalties(ver_certs[j], pen, &sl.history, drafts.data(), j, ver_targets[j])) {
                    need_fb[j] = 1u;
                    any_fb = 1;
                }
            }
        }
        if (is_tp) coord_->bcast_i32(tp_rank_, &any_fb, 1u);
        if (any_fb != 0) {
            download_batch_logits(stride, n_ver, host_ver_logits_);
            if (tp_rank_ == 0) {
                for (uint32_t j = 0; j < n_ver; ++j) {
                    if (!need_fb[j]) continue;
                    float* row = host_ver_logits_.data() + size_t(j) * size_t(V);
                    apply_penalties_to_span(row, size_t(V), pen, &sl.history, drafts.data(), j);
                    float bv = -std::numeric_limits<float>::infinity();
                    int32_t bi = 0;
                    for (uint32_t v = 0; v < V; ++v) {
                        if (std::isfinite(row[v]) && row[v] > bv) { bv = row[v]; bi = int32_t(v); }
                    }
                    ver_targets[j] = bi;
                }
            }
        }
        if (tp_rank_ == 0) {
            out_tokens.clear();
            out_tokens.reserve(k + 1u);
            out_tokens.push_back(ver_targets[0]);
            for (uint32_t j = 0; j < k; ++j) {
                if (is_burst_stop(out_tokens.back())) break;
                if (drafts[j] == ver_targets[j]) {
                    out_tokens.push_back(ver_targets[1u + j]);
                } else {
                    break;
                }
            }
            accept = uint32_t(out_tokens.size());
        }
        if (is_tp) {
            std::array<int32_t, 16> pack{};
            if (tp_rank_ == 0) {
                pack[0] = int32_t(accept);
                for (uint32_t j = 0; j < accept && j < 15u; ++j) pack[1u + j] = out_tokens[j];
            }
            coord_->bcast_i32(tp_rank_, pack.data(), 1u + k + 1u);
            if (tp_rank_ != 0) {
                accept = uint32_t(pack[0]);
                out_tokens.resize(accept);
                for (uint32_t j = 0; j < accept; ++j) out_tokens[j] = pack[1u + j];
            }
        }
    } else {
        std::vector<uint8_t> need_fb(n_ver, 0u);
        std::vector<std::vector<std::pair<float, int32_t>>> v_dists;
        std::vector<double> v_sums;
        std::vector<size_t> v_keeps;
        int32_t any_fb = 0;
        if (tp_rank_ == 0) {
            v_dists.resize(n_ver);
            v_sums.assign(n_ver, 0.0);
            v_keeps.assign(n_ver, 0u);
            for (uint32_t j = 0; j < n_ver; ++j) {
                if (!build_filtered_dist_from_cert(ver_certs[j], size_t(V), sample_cfg->temperature,
                                                   int(sample_cfg->top_k), sample_cfg->top_p,
                                                   v_dists[j], v_sums[j], v_keeps[j], min_p,
                                                   has_pen ? &pen : nullptr, &sl.history, drafts.data(), j)) {
                    need_fb[j] = 1u;
                    any_fb = 1;
                }
            }
        }
        if (is_tp) {
            coord_->bcast_i32(tp_rank_, &any_fb, 1u);
        }
        if (any_fb != 0) {
            download_batch_logits(stride, n_ver, host_ver_logits_);
            if (tp_rank_ == 0) {
                for (uint32_t j = 0; j < n_ver; ++j) {
                    if (!need_fb[j]) continue;
                    float* row = host_ver_logits_.data() + size_t(j) * size_t(V);
                    if (has_pen) apply_penalties_to_span(row, size_t(V), pen, &sl.history, drafts.data(), j);
                    build_filtered_dist_from_logits(row, size_t(V),
                                                    sample_cfg->temperature, int(sample_cfg->top_k), sample_cfg->top_p,
                                                    v_dists[j], v_sums[j], v_keeps[j], min_p);
                }
            }
        }
        if (tp_rank_ == 0) {
            std::mt19937_64 rng_v(splitmix64(sample_cfg->seed ^ 0xA0761D6478BD642FULL));
            out_tokens.clear();
            out_tokens.reserve(k + 1u);
            bool all_acc = true;
            for (uint32_t j = 0; j < k; ++j) {
                if (v_keeps[j] == 0u || v_sums[j] <= 0.0) {
                    out_tokens.push_back(drafts[j]);
                    all_acc = false;
                    break;
                }
                int32_t picked = v_dists[j][0].second;
                const bool acc = leviathan_verify_step(v_dists[j], v_sums[j], v_keeps[j],
                                                       drafts[j], &q_dists[j], rng_v, picked);
                out_tokens.push_back(picked);
                if (!acc) { all_acc = false; break; }
                if (is_burst_stop(picked)) { all_acc = false; break; }
            }
            if (all_acc) {
                out_tokens.push_back(sample_filtered_dist(v_dists[k], v_sums[k], v_keeps[k], rng_v));
            }
            accept = uint32_t(out_tokens.size());
        }
        if (is_tp) {
            std::array<int32_t, 16> pack{};
            if (tp_rank_ == 0) {
                pack[0] = int32_t(accept);
                for (uint32_t j = 0; j < accept && j < 15u; ++j) pack[1u + j] = out_tokens[j];
            }
            coord_->bcast_i32(tp_rank_, pack.data(), 1u + k + 1u);
            if (tp_rank_ != 0) {
                accept = uint32_t(pack[0]);
                out_tokens.resize(accept);
                for (uint32_t j = 0; j < accept; ++j) out_tokens[j] = pack[1u + j];
            }
        }
    }
    if (tp_rank_ == 0 && accept > 1u) {
        for (uint32_t j = 0; j + 1u < accept; ++j) sl.history.add_gen(out_tokens[j]);
    }
    sl.state_bank = (b0 + int(accept)) % M5SlotState::kStateBanks;
    sl.pos = pos0 + accept;

    // 4. On-device last_h_final commit + Direct-SCAL cached KV-only MTP catch-up (zero host h_ver round-trip!).
    {
        ScopedM5PlanPin kv_pin(this, grp_bit(kGrpMtpKvSync));
        auto& ch = ensure_commit_h_plan(0u);
        patch_addr(*ch.plan, ch.h_src, sc_.h_final + uint64_t(accept - 1u) * uint64_t(H) * 2ull);
        patch_addr(*ch.plan, ch.h_dst, sl.last_h_final.address());
        sl.last_h_host.clear();
        if (accept > 1u) {
            const uint32_t csz = accept - 1u;
            const uint32_t mtp_mi = mtp_mqa_idx();
            const std::array<DirectRuntime::PdmaH2D, 2> xfers = {{
                {ver_toks.data() + 1u, sc_.mtp_tok_ids, uint32_t(csz * 4u)},
                {&pos0, sc_.mtp_pos0, 4u},
            }};
            rt_->pdma_h2d_scatter_sync(xfers);
            auto& kvp = ensure_mtp_kvsync_plan(csz);
            patch_addr(*kvp.plan, kvp.h_h_in, sc_.h_final);
            patch_addr(*kvp.plan, kvp.h_k, k_slice_addr(slot, mtp_mi));
            patch_addr(*kvp.plan, kvp.h_v, v_slice_addr(slot, mtp_mi));
            patch_addr(*kvp.plan, kvp.h_ik, ik_slice_addr(slot, mtp_mi) + uint64_t(pos0) * 128ull * 2ull);
            std::chrono::steady_clock::time_point tk0{};
            if (cap_ticks) {
                if (coord_) coord_->barrier();
                rt_->reset_device_tick_buffer();
                if (coord_) coord_->barrier();
                tk0 = std::chrono::steady_clock::now();
            }
            DirectPlan* chain[2] = {ch.plan.get(), kvp.plan.get()};
            rt_->run_chain(chain);
            if (cap_ticks) {
                const auto tk1 = std::chrono::steady_clock::now();
                out_ticks->kvsync_host_ms = std::chrono::duration<double, std::milli>(tk1 - tk0).count();
                out_ticks->kvsync_events = rt_->collect_device_ticks();
                out_ticks->dropped_ticks += rt_->device_tick_dropped();
            }
        } else {
            DirectPlan* chain[1] = {ch.plan.get()};
            rt_->run_chain(chain);
        }
    }
    if (cap_ticks) {
        out_ticks->accepted_tokens = accept;
    }

    mtp_stats_.steps += 1u;
    mtp_stats_.drafted += k;
    mtp_stats_.accepted += (accept - 1u);
    if (out_drafted) *out_drafted = k;
    if (out_accepted) *out_accepted = accept - 1u;
}

void Mistral5Engine::decode_mtp_batch(std::span<const uint32_t> slots,
                                      std::span<const int32_t> last_toks,
                                      std::span<const uint32_t> max_new_tokens,
                                      std::vector<std::vector<int32_t>>& out_tokens_batch,
                                      uint32_t* out_drafted,
                                      uint32_t* out_accepted,
                                      uint32_t max_draft_depth,
                                      std::span<const M5MtpSampleConfig> sample_cfgs) {
    const uint32_t B = uint32_t(slots.size());
    out_tokens_batch.assign(B, {});
    if (out_drafted) *out_drafted = 0u;
    if (out_accepted) *out_accepted = 0u;
    if (B == 0u) return;
    if (!sample_cfgs.empty() && sample_cfgs.size() != B) {
        throw std::invalid_argument("mistral5: decode_mtp_batch sample_cfgs size mismatch");
    }
    if (B == 1u) {
        decode_mtp_step(slots[0], last_toks[0], max_new_tokens[0], out_tokens_batch[0],
                        out_drafted, out_accepted, nullptr,
                        max_draft_depth, sample_cfgs.empty() ? nullptr : &sample_cfgs[0]);
        return;
    }
    if (!has_mtp_) throw std::runtime_error("mistral5: MTP weights not loaded");
    if (B > kMaxMtpBatch || last_toks.size() != B || max_new_tokens.size() != B) {
        throw std::invalid_argument("mistral5: decode_mtp_batch invalid batch size/spans");
    }
    if (max_draft_depth == 0u) {
        throw std::invalid_argument("mistral5: decode_mtp_batch max_draft_depth must be >= 1");
    }

    const uint32_t H = cfg_.hidden;
    const uint32_t V = cfg_.vocab;
    const bool is_tp = (tp_world_ > 1);
    const uint32_t gamma = (B > 5u) ? 1u
                          : ((max_draft_depth == 1u) ? 1u : std::min(cfg_.mtp_depth, 3u));
    const uint32_t stride = (gamma == 1u) ? 2u : 4u;
    const uint32_t B_ver = (gamma == 1u) ? ((B <= 2u) ? 2u : ((B <= 4u) ? 4u : 8u))
                                         : ((B <= 2u) ? 2u : ((B <= 4u) ? 4u : 5u));
    const uint32_t T_ver = B_ver * stride;

    std::array<uint32_t, kMaxMtpBatch> pos0{};
    std::array<int, kMaxMtpBatch> b0{};
    std::array<uint32_t, kMaxMtpBatch> k_slot{};
    for (uint32_t i = 0; i < B; ++i) {
        const uint32_t sl = slots[i];
        if (sl >= max_slots_) throw std::out_of_range("mistral5: decode_mtp_batch slot out of range");
        auto& st = slots_[sl];
        if (!st.has_last_h || st.pos == 0u) {
            throw std::runtime_error("mistral5: decode_mtp_batch requires prefilled slots with valid last_h_final");
        }
        if (st.pos + stride + 1u > kv_cap_) throw std::runtime_error("mistral5: decode_mtp_batch exceeds kv_cap headroom");
        ensure_slot_kv_cap(sl, st.pos + stride + 1u);
        const uint32_t cap = slot_kv_cap(sl);
        if (st.pos + stride + 1u > cap) throw std::runtime_error("mistral5: decode_mtp_batch exceeds kv_cap headroom");
        if (max_new_tokens[i] < 2u) throw std::invalid_argument("mistral5: decode_mtp_batch requires max_new >= 2");
        pos0[i] = st.pos;
        b0[i] = st.state_bank;
        const uint32_t max_k_kv = (cap > st.pos + 2u) ? (cap - st.pos - 2u) : 0u;
        k_slot[i] = std::min({gamma, max_new_tokens[i] - 1u, max_k_kv});
    }
    if (tp_rank_ == 0) {
        for (uint32_t i = 0; i < B; ++i) slots_[slots[i]].history.add_gen(last_toks[i]);
    }

    std::array<bool, kMaxMtpBatch> slot_is_stoch{};
    std::array<bool, kMaxMtpBatch> slot_has_pen{};
    bool any_cert_path = false;
    for (uint32_t i = 0; i < B; ++i) {
        if (!sample_cfgs.empty()) {
            if (sample_cfgs[i].temperature > 1e-4f) {
                slot_is_stoch[i] = true;
                any_cert_path = true;
            }
            if (sample_cfgs[i].has_penalties()) {
                slot_has_pen[i] = true;
                any_cert_path = true;
            }
        }
    }

    // 1. Batched Draft d = 0..2 (T_mtp in {2, 4, 8}) — on-device last_h_final pack (zero host bounce!).
    const uint32_t T_mtp = pad_decode_batch(B);
    {
        ScopedM5PlanPin cp_pin(this, grp_bit(kGrpMtpKvSync));
        std::vector<DirectPlan*> pack_chain;
        pack_chain.reserve(T_mtp);
        for (uint32_t i = 0; i < T_mtp; ++i) {
            auto& ch = ensure_commit_h_plan(i);
            const uint32_t src_slot = (i < B) ? slots[i] : slots[0];
            patch_addr(*ch.plan, ch.h_src, slots_[src_slot].last_h_final.address());
            patch_addr(*ch.plan, ch.h_dst, sc_.mtp_h_in + uint64_t(i) * uint64_t(H) * 2ull);
            pack_chain.push_back(ch.plan.get());
        }
        rt_->run_chain(pack_chain);
    }

    std::array<std::array<int32_t, 3>, kMaxMtpBatch> drafts{};
    std::array<std::array<DraftSparseDist, 3>, kMaxMtpBatch> q_dists{};
    std::array<uint32_t, kMaxBatch> d_slots{};
    std::array<int32_t, kMaxBatch> d_toks{};
    std::array<uint32_t, kMaxBatch> d_pos{};
    for (uint32_t d = 0; d < gamma; ++d) {
        for (uint32_t i = 0; i < T_mtp; ++i) {
            if (i < B) {
                d_slots[i] = slots[i];
                d_toks[i] = (d == 0u) ? last_toks[i] : drafts[i][d - 1u];
                d_pos[i] = pos0[i] - 1u + d;
            } else {
                d_slots[i] = dummy_slot_;
                d_toks[i] = last_toks[0];
                d_pos[i] = 0u;
            }
        }
        const uint64_t h_in = (d == 0u) ? sc_.mtp_h_in
                            : (((d - 1u) & 1u) ? sc_.mtp_h_final : sc_.mtp_draft_h);
        const uint64_t h_out = (d & 1u) ? sc_.mtp_h_final : sc_.mtp_draft_h;
        if (!any_cert_path) {
            std::vector<int32_t> nx;
            run_cached_mtp_batch(std::span<const uint32_t>(d_slots.data(), T_mtp),
                                 std::span<const int32_t>(d_toks.data(), T_mtp),
                                 std::span<const uint32_t>(d_pos.data(), T_mtp),
                                 B, h_in, /*want_argmax=*/true, &nx, h_out);
            for (uint32_t i = 0; i < B; ++i) drafts[i][d] = nx[i];
        } else {
            std::vector<M5TopKCert> d_certs;
            run_cached_mtp_batch(std::span<const uint32_t>(d_slots.data(), T_mtp),
                                 std::span<const int32_t>(d_toks.data(), T_mtp),
                                 std::span<const uint32_t>(d_pos.data(), T_mtp),
                                 B, h_in, /*want_argmax=*/false, nullptr, h_out,
                                 nullptr, &d_certs);
            std::vector<uint8_t> need_fb(B, 0u);
            std::vector<std::vector<std::pair<float, int32_t>>> d_dists;
            std::vector<double> d_sums;
            std::vector<size_t> d_keeps;
            int32_t any_fb = 0;
            const uint32_t Vd = draft_vocab_;
            if (tp_rank_ == 0) {
                d_dists.resize(B);
                d_sums.assign(B, 0.0);
                d_keeps.assign(B, 0u);
                for (uint32_t i = 0; i < B; ++i) {
                    const auto& scfg = sample_cfgs[i];
                    const SamplingPenaltyParams pen = scfg.penalty_params();
                    const SamplingPenaltyHistory* hist = &slots_[slots[i]].history;
                    if (!slot_is_stoch[i]) {
                        if (!slot_has_pen[i] ||
                            !argmax_from_cert_with_penalties(d_certs[i], pen, hist, drafts[i].data(), d, drafts[i][d])) {
                            drafts[i][d] = argmax_from_cert(d_certs[i]);
                        }
                        continue;
                    }
                    if (!build_filtered_dist_from_cert(d_certs[i], size_t(Vd), scfg.temperature,
                                                       int(scfg.top_k), scfg.top_p,
                                                       d_dists[i], d_sums[i], d_keeps[i], scfg.min_p,
                                                       slot_has_pen[i] ? &pen : nullptr, hist, drafts[i].data(), d)) {
                        need_fb[i] = 1u;
                        any_fb = 1;
                    }
                }
            }
            if (is_tp) {
                coord_->bcast_i32(tp_rank_, &any_fb, 1u);
            }
            if (any_fb != 0) {
                download_batch_logits(T_mtp, B, host_draft_logits_, Vd);
                std::vector<float> sc_glob;
                if (is_tp) {
                    sc_glob.resize(size_t(tp_world_) * lm_head_f8_sc_host_.size());
                    coord_->oob_allgather(tp_rank_, lm_head_f8_sc_host_.data(), sc_glob.data(),
                                          lm_head_f8_sc_host_.size() * sizeof(float));
                }
                if (tp_rank_ == 0) {
                    const float* sc_ptr = is_tp ? sc_glob.data() : lm_head_f8_sc_host_.data();
                    for (uint32_t i = 0; i < B; ++i) {
                        if (!need_fb[i]) continue;
                        const auto& scfg = sample_cfgs[i];
                        const SamplingPenaltyParams pen = scfg.penalty_params();
                        float* row = host_draft_logits_.data() + size_t(i) * size_t(Vd);
                        const float xsc = d_certs[i].row_xsc;
                        for (uint32_t v = 0; v < Vd; ++v) row[v] *= sc_ptr[v] * xsc;
                        if (slot_has_pen[i]) {
                            apply_penalties_to_span(row, size_t(Vd), pen, &slots_[slots[i]].history,
                                                    drafts[i].data(), d);
                        }
                        build_filtered_dist_from_logits(row, size_t(Vd), scfg.temperature,
                                                        int(scfg.top_k), scfg.top_p,
                                                        d_dists[i], d_sums[i], d_keeps[i], scfg.min_p);
                    }
                }
            }
            if (tp_rank_ == 0) {
                for (uint32_t i = 0; i < B; ++i) {
                    if (!slot_is_stoch[i]) continue;
                    const auto& scfg = sample_cfgs[i];
                    q_dists[i][d].build_from_filtered(d_dists[i], d_sums[i], d_keeps[i]);
                    std::mt19937_64 rng(splitmix64(scfg.seed + 0x9e3779b97f4a7c15ULL * uint64_t(d + 1u)));
                    drafts[i][d] = sample_filtered_dist(d_dists[i], d_sums[i], d_keeps[i], rng);
                }
            }
            if (is_tp) {
                std::array<int32_t, kMaxMtpBatch> dbuf{};
                if (tp_rank_ == 0) {
                    for (uint32_t i = 0; i < B; ++i) dbuf[i] = drafts[i][d];
                }
                coord_->bcast_i32(tp_rank_, dbuf.data(), B);
                if (tp_rank_ != 0) {
                    for (uint32_t i = 0; i < B; ++i) drafts[i][d] = dbuf[i];
                }
            }
        }
    }

    // 2. Batched Trunk Verify (T_ver = B_ver * stride, k_steps = stride).
    std::array<uint32_t, kMaxVerifyTokens> v_slots{};
    std::array<int32_t, kMaxVerifyTokens> v_toks{};
    std::array<uint32_t, kMaxVerifyTokens> v_pos{};
    std::array<int32_t, kMaxVerifyTokens> v_in_sb{};
    std::array<int32_t, kMaxVerifyTokens> v_out_sb{};
    for (uint32_t i = 0; i < B_ver; ++i) {
        if (i < B) {
            const uint32_t sl = slots[i];
            int b_cur = b0[i];
            for (uint32_t s = 0; s < stride; ++s) {
                const uint32_t t = i * stride + s;
                v_slots[t] = sl;
                v_toks[t] = (s == 0u) ? last_toks[i] : drafts[i][s - 1u];
                v_pos[t] = pos0[i] + s;
                const int b_out = (b_cur + 1) % M5SlotState::kStateBanks;
                v_in_sb[t] = int32_t(sb_index(sl, b_cur));
                v_out_sb[t] = int32_t(sb_index(sl, b_out));
                b_cur = b_out;
            }
        } else {
            for (uint32_t s = 0; s < stride; ++s) {
                const uint32_t t = i * stride + s;
                v_slots[t] = dummy_slot_;
                v_toks[t] = last_toks[0];
                v_pos[t] = 0u;
                v_in_sb[t] = int32_t(sb_index(dummy_slot_, 0));
                v_out_sb[t] = int32_t(sb_index(dummy_slot_, 1 + int(s % 4u)));
            }
        }
    }

    // 3. Per-slot acceptance (zero-download greedy, penalized greedy, or exact Leviathan) & O(1) GDP rollback.
    std::array<uint32_t, kMaxMtpBatch> accept{};
    uint32_t sum_drafted = 0u;
    uint32_t sum_accepted = 0u;
    if (!any_cert_path) {
        std::vector<int32_t> targets;
        run_cached_verify_batch(std::span<const uint32_t>(v_slots.data(), T_ver),
                                std::span<const int32_t>(v_toks.data(), T_ver),
                                std::span<const uint32_t>(v_pos.data(), T_ver),
                                std::span<const int32_t>(v_in_sb.data(), T_ver),
                                std::span<const int32_t>(v_out_sb.data(), T_ver),
                                B_ver, B * stride, targets, stride);
        for (uint32_t i = 0; i < B; ++i) {
            const uint32_t k = k_slot[i];
            auto& out_i = out_tokens_batch[i];
            const int32_t stop_tok = (!sample_cfgs.empty()) ? sample_cfgs[i].stop_burst_tok : -1;
            out_i.push_back(targets[i * stride]);
            uint32_t acc = 1u;
            for (uint32_t j = 0; j < k; ++j) {
                // Per-slot `[/THINK]` sentinel: stop this slot's burst immediately on the stop token.
                if (stop_tok >= 0 && out_i.back() == stop_tok) break;
                if (drafts[i][j] == targets[i * stride + j]) {
                    out_i.push_back(targets[i * stride + 1u + j]);
                    ++acc;
                } else {
                    break;
                }
            }
            accept[i] = acc;
            if (tp_rank_ == 0 && acc > 1u) {
                for (uint32_t j = 0; j + 1u < acc; ++j) slots_[slots[i]].history.add_gen(out_i[j]);
            }
            slots_[slots[i]].state_bank = (b0[i] + int(acc)) % M5SlotState::kStateBanks;
            slots_[slots[i]].pos = pos0[i] + acc;
            sum_drafted += k;
            sum_accepted += (acc - 1u);
        }
    } else {
        std::vector<int32_t> dummy_targets;
        std::vector<M5TopKCert> ver_certs;
        const uint32_t n_real_toks = B * stride;
        run_cached_verify_batch(std::span<const uint32_t>(v_slots.data(), T_ver),
                                std::span<const int32_t>(v_toks.data(), T_ver),
                                std::span<const uint32_t>(v_pos.data(), T_ver),
                                std::span<const int32_t>(v_in_sb.data(), T_ver),
                                std::span<const int32_t>(v_out_sb.data(), T_ver),
                                B_ver, n_real_toks, dummy_targets, stride, nullptr, &ver_certs);
        std::vector<uint8_t> need_fb(n_real_toks, 0u);
        std::vector<int32_t> ver_greedy_toks(n_real_toks, 0);
        std::vector<std::vector<std::pair<float, int32_t>>> v_dists;
        std::vector<double> v_sums;
        std::vector<size_t> v_keeps;
        int32_t any_fb = 0;
        if (tp_rank_ == 0) {
            v_dists.resize(n_real_toks);
            v_sums.assign(n_real_toks, 0.0);
            v_keeps.assign(n_real_toks, 0u);
            for (uint32_t i = 0; i < B; ++i) {
                const auto& scfg = sample_cfgs[i];
                const SamplingPenaltyParams pen = scfg.penalty_params();
                const SamplingPenaltyHistory* hist = &slots_[slots[i]].history;
                const uint32_t k = k_slot[i];
                if (!slot_is_stoch[i]) {
                    for (uint32_t j = 0; j <= k; ++j) {
                        const uint32_t r = i * stride + j;
                        if (!slot_has_pen[i]) {
                            ver_greedy_toks[r] = argmax_from_cert(ver_certs[r]);
                        } else if (!argmax_from_cert_with_penalties(ver_certs[r], pen, hist,
                                                                    drafts[i].data(), j, ver_greedy_toks[r])) {
                            need_fb[r] = 1u;
                            any_fb = 1;
                        }
                    }
                    continue;
                }
                for (uint32_t j = 0; j <= k; ++j) {
                    const uint32_t r = i * stride + j;
                    if (!build_filtered_dist_from_cert(ver_certs[r], size_t(V), scfg.temperature,
                                                       int(scfg.top_k), scfg.top_p,
                                                       v_dists[r], v_sums[r], v_keeps[r], scfg.min_p,
                                                       slot_has_pen[i] ? &pen : nullptr, hist,
                                                       drafts[i].data(), j)) {
                        need_fb[r] = 1u;
                        any_fb = 1;
                    }
                }
            }
        }
        if (is_tp) {
            coord_->bcast_i32(tp_rank_, &any_fb, 1u);
        }
        if (any_fb != 0) {
            download_batch_logits(T_ver, n_real_toks, host_ver_logits_);
            if (tp_rank_ == 0) {
                for (uint32_t i = 0; i < B; ++i) {
                    const auto& scfg = sample_cfgs[i];
                    const SamplingPenaltyParams pen = scfg.penalty_params();
                    const SamplingPenaltyHistory* hist = &slots_[slots[i]].history;
                    const uint32_t k = k_slot[i];
                    for (uint32_t j = 0; j <= k; ++j) {
                        const uint32_t r = i * stride + j;
                        if (!need_fb[r]) continue;
                        float* row = host_ver_logits_.data() + size_t(r) * size_t(V);
                        if (slot_has_pen[i]) {
                            apply_penalties_to_span(row, size_t(V), pen, hist, drafts[i].data(), j);
                        }
                        if (!slot_is_stoch[i]) {
                            float bv = -std::numeric_limits<float>::infinity();
                            int32_t bi = 0;
                            for (uint32_t v = 0; v < V; ++v) {
                                if (std::isfinite(row[v]) && row[v] > bv) { bv = row[v]; bi = int32_t(v); }
                            }
                            ver_greedy_toks[r] = bi;
                        } else {
                            build_filtered_dist_from_logits(row, size_t(V),
                                                            scfg.temperature, int(scfg.top_k), scfg.top_p,
                                                            v_dists[r], v_sums[r], v_keeps[r], scfg.min_p);
                        }
                    }
                }
            }
        }
        if (tp_rank_ == 0) {
            for (uint32_t i = 0; i < B; ++i) {
                const auto& scfg = sample_cfgs[i];
                const uint32_t k = k_slot[i];
                const int32_t stop_tok = scfg.stop_burst_tok;
                auto& out_i = out_tokens_batch[i];
                out_i.clear();
                out_i.reserve(k + 1u);
                if (!slot_is_stoch[i]) {
                    bool all_acc = true;
                    for (uint32_t j = 0; j < k; ++j) {
                        const int32_t tgt = ver_greedy_toks[i * stride + j];
                        out_i.push_back(tgt);
                        if (stop_tok >= 0 && tgt == stop_tok) { all_acc = false; break; }
                        if (drafts[i][j] != tgt) { all_acc = false; break; }
                    }
                    if (all_acc) out_i.push_back(ver_greedy_toks[i * stride + k]);
                } else {
                    std::mt19937_64 rng_v(splitmix64(scfg.seed ^ 0xA0761D6478BD642FULL));
                    const DraftSparseDist* qd = slot_is_stoch[i] ? q_dists[i].data() : nullptr;
                    bool all_acc = true;
                    for (uint32_t j = 0; j < k; ++j) {
                        const uint32_t r = i * stride + j;
                        if (v_keeps[r] == 0u || v_sums[r] <= 0.0) {
                            out_i.push_back(drafts[i][j]);
                            all_acc = false;
                            break;
                        }
                        int32_t picked = v_dists[r][0].second;
                        const bool acc = leviathan_verify_step(v_dists[r], v_sums[r], v_keeps[r],
                                                               drafts[i][j], qd ? &qd[j] : nullptr, rng_v, picked);
                        out_i.push_back(picked);
                        if (!acc) { all_acc = false; break; }
                        if (stop_tok >= 0 && picked == stop_tok) { all_acc = false; break; }
                    }
                    if (all_acc) {
                        const uint32_t rk = i * stride + k;
                        out_i.push_back(sample_filtered_dist(v_dists[rk], v_sums[rk], v_keeps[rk], rng_v));
                    }
                }
                accept[i] = uint32_t(out_i.size());
            }
        }
        if (is_tp) {
            const size_t total_n = size_t(B) + size_t(B) * size_t(gamma + 1u);
            std::vector<int32_t> pack(total_n, 0);
            if (tp_rank_ == 0) {
                for (uint32_t i = 0; i < B; ++i) pack[i] = int32_t(accept[i]);
                for (uint32_t i = 0; i < B; ++i) {
                    const uint32_t base = B + i * (gamma + 1u);
                    for (uint32_t j = 0; j < accept[i]; ++j) {
                        pack[base + j] = out_tokens_batch[i][j];
                    }
                }
            }
            coord_->bcast_i32(tp_rank_, pack.data(), total_n);
            if (tp_rank_ != 0) {
                for (uint32_t i = 0; i < B; ++i) accept[i] = uint32_t(pack[i]);
                for (uint32_t i = 0; i < B; ++i) {
                    const uint32_t base = B + i * (gamma + 1u);
                    out_tokens_batch[i].resize(accept[i]);
                    for (uint32_t j = 0; j < accept[i]; ++j) {
                        out_tokens_batch[i][j] = pack[base + j];
                    }
                }
            }
        }
        for (uint32_t i = 0; i < B; ++i) {
            const uint32_t k = k_slot[i];
            if (tp_rank_ == 0 && accept[i] > 1u) {
                for (uint32_t j = 0; j + 1u < accept[i]; ++j) {
                    slots_[slots[i]].history.add_gen(out_tokens_batch[i][j]);
                }
            }
            slots_[slots[i]].state_bank = (b0[i] + int(accept[i])) % M5SlotState::kStateBanks;
            slots_[slots[i]].pos = pos0[i] + accept[i];
            sum_drafted += k;
            sum_accepted += (accept[i] - 1u);
        }
    }

    // 4. On-device per-slot last_h_final commit + cached KV-only MTP catch-up (zero host bounce!).
    {
        ScopedM5PlanPin kv_pin(this, grp_bit(kGrpMtpKvSync));
        std::vector<DirectPlan*> commit_chain;
        commit_chain.reserve(B);
        for (uint32_t i = 0; i < B; ++i) {
            auto& st = slots_[slots[i]];
            auto& ch = ensure_commit_h_plan(i);
            patch_addr(*ch.plan, ch.h_src,
                       sc_.h_final + (uint64_t(i) * uint64_t(stride) + uint64_t(accept[i] - 1u)) * uint64_t(H) * 2ull);
            patch_addr(*ch.plan, ch.h_dst, st.last_h_final.address());
            st.last_h_host.clear();
            commit_chain.push_back(ch.plan.get());
        }
        rt_->run_chain(commit_chain);

        const uint32_t mtp_mi = mtp_mqa_idx();
        for (uint32_t i = 0; i < B; ++i) {
            if (accept[i] <= 1u) continue;
            const uint32_t csz = accept[i] - 1u;
            const uint32_t sl = slots[i];
            const std::array<DirectRuntime::PdmaH2D, 2> xfers = {{
                {v_toks.data() + size_t(i) * size_t(stride) + 1u, sc_.mtp_tok_ids, uint32_t(csz * 4u)},
                {&pos0[i], sc_.mtp_pos0, 4u},
            }};
            rt_->pdma_h2d_scatter_sync(xfers);
            auto& kvp = ensure_mtp_kvsync_plan(csz);
            patch_addr(*kvp.plan, kvp.h_h_in, sc_.h_final + uint64_t(i) * uint64_t(stride) * uint64_t(H) * 2ull);
            patch_addr(*kvp.plan, kvp.h_k, k_slice_addr(sl, mtp_mi));
            patch_addr(*kvp.plan, kvp.h_v, v_slice_addr(sl, mtp_mi));
            patch_addr(*kvp.plan, kvp.h_ik, ik_slice_addr(sl, mtp_mi) + uint64_t(pos0[i]) * 128ull * 2ull);
            DirectPlan* kv_chain[1] = {kvp.plan.get()};
            rt_->run_chain(kv_chain);
        }
    }

    mtp_stats_.steps += B;
    mtp_stats_.drafted += sum_drafted;
    mtp_stats_.accepted += sum_accepted;
    if (out_drafted) *out_drafted = sum_drafted;
    if (out_accepted) *out_accepted = sum_accepted;
}

void Mistral5Engine::prefill_short_batch(std::span<const uint32_t> slots,
                                         const std::vector<std::span<const int32_t>>& tokens_batch,
                                         std::span<const uint8_t> want_logits_mask,
                                         std::vector<int32_t>* out_next_batch,
                                         std::vector<std::vector<float>>* out_logits_batch) {
    const uint32_t B = uint32_t(slots.size());
    if (B < 2u || B > kMaxBatch) {
        throw std::invalid_argument("mistral5: prefill_short_batch invalid batch size");
    }
    if (tokens_batch.size() != B || want_logits_mask.size() != B) {
        throw std::invalid_argument("mistral5: prefill_short_batch span size mismatch");
    }
    std::array<bool, kMaxBatch> seen{};
    for (uint32_t i = 0; i < B; ++i) {
        const uint32_t sl = slots[i];
        if (sl >= max_slots_) throw std::out_of_range("mistral5: prefill_short_batch slot out of range");
        if (seen[sl]) throw std::invalid_argument("mistral5: prefill_short_batch duplicate slot");
        seen[sl] = true;
        const size_t len = tokens_batch[i].size();
        if (len < 1u || len > 256u) {
            throw std::invalid_argument("mistral5: prefill_short_batch prompt len must be in [1, 256]");
        }
        if (uint64_t(len) > uint64_t(kv_cap_)) {
            throw std::invalid_argument("mistral5: prefill_short_batch prompt exceeds kv_cap");
        }
    }
    for (uint32_t i = 0; i < B; ++i) {
        reset_slot(slots[i]);
        ensure_slot_kv_cap(slots[i], uint32_t(tokens_batch[i].size()));
        if (tp_rank_ == 0) {
            slots_[slots[i]].history.add_prompt_tokens(tokens_batch[i].data(), tokens_batch[i].size());
        }
    }
    if (out_next_batch) out_next_batch->assign(B, -1);
    if (out_logits_batch) out_logits_batch->assign(B, std::vector<float>{});

    const uint32_t V = cfg_.vocab;
    const uint32_t H = cfg_.hidden;
    const uint32_t k_steps = (B <= 4u) ? 4u : 2u;
    const uint32_t B_ver = (B <= 2u) ? 2u : ((B <= 4u) ? 4u : 8u);
    const uint32_t T_ver = B_ver * k_steps;

    std::array<uint32_t, kMaxBatch> off{};
    std::vector<std::vector<uint16_t>> prev_h_last;
    if (has_mtp_) prev_h_last.assign(B, std::vector<uint16_t>(size_t(H)));

    struct CatchRow {
        uint32_t slot = 0;
        int32_t tok = 0;
        uint32_t pos = 0;
        const uint16_t* h = nullptr;
    };

    for (;;) {
        bool any_left = false;
        for (uint32_t i = 0; i < B; ++i) {
            if (off[i] < uint32_t(tokens_batch[i].size())) any_left = true;
        }
        if (!any_left) break;

        std::array<uint32_t, kMaxVerifyTokens> v_slots{};
        std::array<int32_t, kMaxVerifyTokens> v_toks{};
        std::array<uint32_t, kMaxVerifyTokens> v_pos{};
        std::array<int32_t, kMaxVerifyTokens> v_in_sb{};
        std::array<int32_t, kMaxVerifyTokens> v_out_sb{};
        std::array<uint32_t, kMaxBatch> step_k{};
        std::array<int32_t, kMaxBatch> b0{};
        bool round_need_logits = false;
        for (uint32_t i = 0; i < B; ++i) {
            const uint32_t len = uint32_t(tokens_batch[i].size());
            const uint32_t rem = (off[i] < len) ? (len - off[i]) : 0u;
            step_k[i] = std::min(k_steps, rem);
            b0[i] = slots_[slots[i]].state_bank;
            if (step_k[i] > 0u && off[i] + step_k[i] == len && want_logits_mask[i] != 0u) {
                round_need_logits = true;
            }
        }
        for (uint32_t i = 0; i < B_ver; ++i) {
            for (uint32_t s = 0; s < k_steps; ++s) {
                const uint32_t t = i * k_steps + s;
                if (i < B && s < step_k[i]) {
                    const uint32_t sl = slots[i];
                    v_slots[t] = sl;
                    v_toks[t] = tokens_batch[i][off[i] + s];
                    v_pos[t] = off[i] + s;
                    const int b_in = (b0[i] + int(s)) % M5SlotState::kStateBanks;
                    const int b_out = (b_in + 1) % M5SlotState::kStateBanks;
                    v_in_sb[t] = int32_t(sb_index(sl, b_in));
                    v_out_sb[t] = int32_t(sb_index(sl, b_out));
                } else {
                    v_slots[t] = dummy_slot_;
                    v_toks[t] = tokens_batch[0][0];
                    v_pos[t] = 0u;
                    v_in_sb[t] = int32_t(sb_index(dummy_slot_, 0));
                    v_out_sb[t] = int32_t(sb_index(dummy_slot_, 1 + int(s % 4u)));
                }
            }
        }
        std::vector<int32_t> targets;
        std::vector<float> round_logits;
        run_cached_verify_batch(std::span<const uint32_t>(v_slots.data(), T_ver),
                                std::span<const int32_t>(v_toks.data(), T_ver),
                                std::span<const uint32_t>(v_pos.data(), T_ver),
                                std::span<const int32_t>(v_in_sb.data(), T_ver),
                                std::span<const int32_t>(v_out_sb.data(), T_ver),
                                B_ver, B * k_steps, targets, k_steps,
                                round_need_logits ? &round_logits : nullptr);
        for (uint32_t i = 0; i < B; ++i) {
            if (step_k[i] == 0u) continue;
            const uint32_t sl = slots[i];
            auto& st = slots_[sl];
            st.state_bank = (b0[i] + int(step_k[i])) % M5SlotState::kStateBanks;
            st.pos += step_k[i];
            const uint32_t len = uint32_t(tokens_batch[i].size());
            if (off[i] + step_k[i] == len) {
                const uint32_t r_last = i * k_steps + step_k[i] - 1u;
                if (want_logits_mask[i] != 0u) {
                    if (out_logits_batch && tp_rank_ == 0) {
                        const float* row = round_logits.data() + size_t(r_last) * size_t(V);
                        (*out_logits_batch)[i].assign(row, row + size_t(V));
                    }
                } else if (out_next_batch) {
                    if (!round_need_logits) {
                        (*out_next_batch)[i] = targets[r_last];
                    } else if (tp_rank_ == 0) {
                        const float* row = round_logits.data() + size_t(r_last) * size_t(V);
                        float bv = row[0];
                        int32_t bi = 0;
                        for (uint32_t v = 1; v < V; ++v) {
                            if (row[v] > bv) { bv = row[v]; bi = int32_t(v); }
                        }
                        (*out_next_batch)[i] = bi;
                    }
                }
            }
        }
        if (has_mtp_) {
            std::vector<uint16_t> h_all(size_t(B) * size_t(k_steps) * size_t(H));
            rt_->download_sync(sc_.h_final, h_all.data(), h_all.size() * 2u);
            std::vector<CatchRow> catch_rows;
            catch_rows.reserve(size_t(B) * size_t(k_steps));
            for (uint32_t i = 0; i < B; ++i) {
                if (step_k[i] == 0u) continue;
                const uint32_t sl = slots[i];
                if (off[i] > 0u) {
                    catch_rows.push_back(CatchRow{sl, tokens_batch[i][off[i]], off[i] - 1u, prev_h_last[i].data()});
                }
                for (uint32_t s = 0; s + 1u < step_k[i]; ++s) {
                    catch_rows.push_back(CatchRow{
                        sl,
                        tokens_batch[i][off[i] + s + 1u],
                        off[i] + s,
                        h_all.data() + (size_t(i) * size_t(k_steps) + size_t(s)) * size_t(H),
                    });
                }
            }
            size_t c_off = 0u;
            while (c_off < catch_rows.size()) {
                const uint32_t c_real = uint32_t(std::min<size_t>(catch_rows.size() - c_off, kMaxBatch));
                const uint32_t c_pad = pad_decode_batch(c_real);
                std::vector<uint16_t> ch(size_t(c_pad) * size_t(H), 0u);
                std::array<uint32_t, kMaxBatch> c_slots{};
                std::array<int32_t, kMaxBatch> c_toks{};
                std::array<uint32_t, kMaxBatch> c_pos{};
                for (uint32_t t = 0; t < c_pad; ++t) {
                    if (t < c_real) {
                        const auto& r = catch_rows[c_off + t];
                        c_slots[t] = r.slot;
                        c_toks[t] = r.tok;
                        c_pos[t] = r.pos;
                        std::memcpy(ch.data() + size_t(t) * size_t(H), r.h, size_t(H) * 2u);
                    } else {
                        c_slots[t] = dummy_slot_;
                        c_toks[t] = catch_rows[c_off].tok;
                        c_pos[t] = 0u;
                    }
                }
                rt_->pdma_h2d_sync(ch.data(), sc_.mtp_h_in, ch.size() * 2u);
                run_cached_mtp_batch(std::span<const uint32_t>(c_slots.data(), c_pad),
                                     std::span<const int32_t>(c_toks.data(), c_pad),
                                     std::span<const uint32_t>(c_pos.data(), c_pad),
                                     c_real, sc_.mtp_h_in, /*want_argmax=*/false, nullptr, sc_.mtp_h_final);
                c_off += c_real;
            }
            for (uint32_t i = 0; i < B; ++i) {
                if (step_k[i] == 0u) continue;
                const uint16_t* hl = h_all.data() + (size_t(i) * size_t(k_steps) + size_t(step_k[i] - 1u)) * size_t(H);
                std::memcpy(prev_h_last[i].data(), hl, size_t(H) * 2u);
            }
        }
        for (uint32_t i = 0; i < B; ++i) off[i] += step_k[i];
    }

    if (has_mtp_) {
        for (uint32_t i = 0; i < B; ++i) {
            auto& st = slots_[slots[i]];
            st.last_h_host.assign(prev_h_last[i].begin(), prev_h_last[i].end());
            rt_->pdma_h2d_sync(prev_h_last[i].data(), st.last_h_final.address(), size_t(H) * 2u);
            st.has_last_h = true;
        }
    }
}

bool Mistral5Engine::test_p54() {
    if (!has_mtp_) {
        if (tp_rank_ == 0) std::printf("[test_p54] SKIP: model has no MTP weights\n");
        return true;
    }
    const uint32_t V = cfg_.vocab;
    const bool is_tp = (tp_world_ > 1);
    bool all_ok = true;
    const int32_t kPool[12] = {2599, 9056, 1398, 10188, 1460, 13125, 1044, 2117, 1580, 1659, 1791, 1852};
    auto make_prompt = [&](uint32_t len, uint32_t variant) {
        std::vector<int32_t> p;
        p.reserve(len);
        for (uint32_t i = 0; i < len; ++i) {
            if (i == 0u) p.push_back(1);
            else p.push_back(kPool[(i + variant * 3u) % 12u]);
        }
        return p;
    };
    auto argmax_row = [&](const float* row) {
        float bv = row[0];
        int32_t bi = 0;
        for (uint32_t v = 1; v < V; ++v) {
            if (row[v] > bv) { bv = row[v]; bi = int32_t(v); }
        }
        return bi;
    };

    try {
        // ---- Test 1: greedy adaptive gamma(B) MTP vs decode_batch (gamma = 0) ----
        {
            const uint32_t kGen = 20u;
            const uint32_t t1_Bs[5] = {1u, 2u, 4u, 5u, 8u};
            for (uint32_t B : t1_Bs) {
                if (B > max_slots_ || B > kMaxMtpBatch) continue;
                const uint32_t exp_gamma = (B > 5u) ? 1u : std::min(cfg_.mtp_depth, 3u);
                std::vector<std::vector<int32_t>> prompts(B);
                std::vector<std::vector<int32_t>> ref(B);
                std::vector<int32_t> cur(B, -1);
                for (uint32_t i = 0; i < B; ++i) {
                    prompts[i] = make_prompt(6u, i);
                    reset_slot(i);
                    int32_t p0 = -1;
                    prefill_slot(i, prompts[i], &p0);
                    ref[i].push_back(p0);
                    cur[i] = p0;
                }
                std::vector<uint32_t> sls(B);
                for (uint32_t i = 0; i < B; ++i) sls[i] = i;
                const auto t0 = std::chrono::steady_clock::now();
                for (uint32_t s = 0; s < kGen; ++s) {
                    std::vector<int32_t> nx;
                    decode_batch(sls, cur, &nx, nullptr);
                    for (uint32_t i = 0; i < B; ++i) {
                        cur[i] = nx[i];
                        ref[i].push_back(nx[i]);
                    }
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double g0_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                const double g0_tps = (g0_ms > 0.0) ? (1000.0 * double(kGen * B) / g0_ms) : 0.0;

                std::vector<std::vector<int32_t>> got(B);
                std::vector<int32_t> cur2(B, -1);
                for (uint32_t i = 0; i < B; ++i) {
                    reset_slot(i);
                    int32_t p0 = -1;
                    prefill_slot(i, prompts[i], &p0);
                    got[i].push_back(p0);
                    cur2[i] = p0;
                }
                uint64_t steps = 0u, drafted = 0u, bonus = 0u, emitted = 0u;
                const auto tm0 = std::chrono::steady_clock::now();
                for (;;) {
                    std::vector<uint32_t> act_sl, act_idx, act_rem;
                    std::vector<int32_t> act_tok;
                    for (uint32_t i = 0; i < B; ++i) {
                        const int rem = int(kGen + 1u) - int(got[i].size());
                        if (rem <= 0) continue;
                        if (rem == 1) {
                            std::vector<int32_t> nx;
                            decode_batch(std::span<const uint32_t>(&i, 1),
                                         std::span<const int32_t>(&cur2[i], 1), &nx, nullptr);
                            got[i].push_back(nx[0]);
                            cur2[i] = nx[0];
                            continue;
                        }
                        act_sl.push_back(i);
                        act_idx.push_back(i);
                        act_tok.push_back(cur2[i]);
                        act_rem.push_back(uint32_t(rem));
                    }
                    if (act_sl.empty()) break;
                    std::vector<std::vector<int32_t>> bursts;
                    uint32_t d = 0u, a = 0u;
                    decode_mtp_batch(act_sl, act_tok, act_rem, bursts, &d, &a, exp_gamma);
                    steps += act_sl.size();
                    drafted += d;
                    bonus += a;
                    for (size_t k = 0; k < act_sl.size(); ++k) {
                        const uint32_t idx = act_idx[k];
                        for (int32_t tk : bursts[k]) {
                            if (int(got[idx].size()) < int(kGen + 1u)) got[idx].push_back(tk);
                        }
                        emitted += bursts[k].size();
                        cur2[idx] = got[idx].back();
                    }
                }
                const auto tm1 = std::chrono::steady_clock::now();
                const double mtp_ms = std::chrono::duration<double, std::milli>(tm1 - tm0).count();
                const double mean_emit = (steps > 0u) ? (double(emitted) / double(steps)) : 0.0;
                const double eff_tps = (mtp_ms > 0.0) ? (1000.0 * double(emitted) / mtp_ms) : 0.0;
                const double speedup = (g0_tps > 0.0) ? (eff_tps / g0_tps) : 0.0;

                int mismatches = 0;
                bool structural = false;
                int first_slot = -1, first_pos = -1, first_ref = 0, first_got = 0;
                for (uint32_t i = 0; i < B; ++i) {
                    if (got[i].size() != ref[i].size()) structural = true;
                    const size_t n = std::min(got[i].size(), ref[i].size());
                    for (size_t p = 0; p < n; ++p) {
                        if (got[i][p] != ref[i][p]) {
                            if (first_slot < 0) {
                                first_slot = int(i);
                                first_pos = int(p);
                                first_ref = ref[i][p];
                                first_got = got[i][p];
                            }
                            ++mismatches;
                            break;
                        }
                    }
                }
                const bool ok = (!structural && mismatches <= 1);
                if (!ok) all_ok = false;
                if (tp_rank_ == 0) {
                    std::printf("[test_p54] T1 B=%u gamma=%u g0_ms=%.1f g0_tps=%.1f mtp_ms=%.1f mean_emit=%.2f "
                                "eff_tps=%.1f speedup=%.2fx drafted=%llu bonus=%llu mismatches=%d -> %s\n",
                                B, exp_gamma, g0_ms, g0_tps, mtp_ms, mean_emit, eff_tps, speedup,
                                static_cast<unsigned long long>(drafted),
                                static_cast<unsigned long long>(bonus), mismatches, ok ? "PASS" : "FAIL");
                    if (first_slot >= 0) {
                        std::printf("[test_p54] T1 first_mismatch slot=%d pos=%d ref=%d got=%d\n",
                                    first_slot, first_pos, first_ref, first_got);
                    }
                }
                if (is_tp) coord_->barrier();
            }
        }

        // ---- Test 2: Leviathan T=0.7 top_p=0.95 MTP (B=1 gamma=3, B=4 gamma=3, B=8 gamma=1) ----
        {
            struct T2Case {
                uint32_t B;
                uint32_t gamma;
            };
            const T2Case t2_cases[3] = {{1u, 3u}, {4u, 3u}, {8u, 1u}};
            for (const auto& tc : t2_cases) {
                const uint32_t B = tc.B;
                if (B > max_slots_ || B > kMaxMtpBatch) continue;
                std::vector<std::vector<int32_t>> prompts(B);
                std::vector<uint32_t> plen(B, 0u);
                std::vector<uint32_t> sls(B);
                std::vector<int32_t> cur_tok(B, -1);
                for (uint32_t i = 0; i < B; ++i) {
                    prompts[i] = make_prompt(6u, i);
                    plen[i] = uint32_t(prompts[i].size());
                    sls[i] = i;
                    reset_slot(i);
                    int32_t p0 = -1;
                    prefill_slot(i, prompts[i], &p0);
                    cur_tok[i] = p0;
                }
                const uint32_t kSteps = 16u;
                double g0_t07_tps = 0.0;
                if (B == 1u) {
                    const auto tg0 = std::chrono::steady_clock::now();
                    for (uint32_t st = 0; st < kSteps; ++st) {
                        std::vector<float> lg;
                        decode_batch(sls, cur_tok, nullptr, &lg);
                        if (tp_rank_ == 0) {
                            double sum = 0.0;
                            size_t keep = 0;
                            build_filtered_dist_from_logits(lg.data(), size_t(V), 0.7f, 0, 0.95f,
                                                            host_probs_buf_, sum, keep);
                            std::mt19937_64 rng(splitmix64(99991ull + uint64_t(st) * 7919ull));
                            cur_tok[0] = sample_filtered_dist(host_probs_buf_, sum, keep, rng);
                        }
                        if (is_tp) {
                            coord_->bcast_i32(tp_rank_, &cur_tok[0], 1u);
                        }
                    }
                    const auto tg1 = std::chrono::steady_clock::now();
                    const double g0_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
                    g0_t07_tps = (g0_ms > 0.0) ? (1000.0 * double(kSteps) / g0_ms) : 0.0;
                    if (tp_rank_ == 0) {
                        std::printf("[test_p54] T2 B=1 T=0.7 g0 baseline: ms/step=%.2f tps=%.1f\n",
                                    g0_ms / double(kSteps), g0_t07_tps);
                    }
                    // Reset slot 0 for Leviathan run
                    reset_slot(0u);
                    int32_t p0 = -1;
                    prefill_slot(0u, prompts[0], &p0);
                    cur_tok[0] = p0;
                }
                std::vector<uint64_t> emitted_per(B, 0u);
                uint64_t emitted_tot = 0u, drafted_tot = 0u;
                bool finite_bad = false;
                bool empty_bad = false;
                const auto t0 = std::chrono::steady_clock::now();
                for (uint32_t st = 0; st < kSteps; ++st) {
                    std::vector<M5MtpSampleConfig> cfgs(B);
                    for (uint32_t i = 0; i < B; ++i) {
                        M5MtpSampleConfig c;
                        c.temperature = 0.7f;
                        c.top_k = 0;
                        c.top_p = 0.95f;
                        c.seed = 20261220ull + uint64_t(i) * 1000003ull + uint64_t(st) * 7919ull;
                        cfgs[i] = c;
                    }
                    std::vector<uint32_t> rem(B, 16u);
                    std::vector<std::vector<int32_t>> bursts;
                    uint32_t d = 0u, a = 0u;
                    decode_mtp_batch(sls, cur_tok, rem, bursts, &d, &a, tc.gamma,
                                     std::span<const M5MtpSampleConfig>(cfgs.data(), B));
                    drafted_tot += d;
                    for (uint32_t i = 0; i < B; ++i) {
                        if (bursts[i].empty()) {
                            empty_bad = true;
                            continue;
                        }
                        for (int32_t tk : bursts[i]) {
                            if (tk < 0 || tk >= int32_t(V)) finite_bad = true;
                        }
                        cur_tok[i] = bursts[i].back();
                        emitted_per[i] += bursts[i].size();
                        emitted_tot += bursts[i].size();
                    }
                }
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                bool pos_bad = false;
                for (uint32_t i = 0; i < B; ++i) {
                    if (uint64_t(slot_position(i)) != uint64_t(plen[i]) + emitted_per[i]) pos_bad = true;
                }
                const bool ok = (!finite_bad && !empty_bad && !pos_bad);
                if (!ok) all_ok = false;
                if (tp_rank_ == 0) {
                    const double mean_emit = double(emitted_tot) / double(kSteps * B);
                    const uint64_t base_toks = uint64_t(kSteps) * uint64_t(B);
                    const double accept_rate = (drafted_tot > 0u && emitted_tot > base_toks)
                                                   ? (double(emitted_tot - base_toks) / double(drafted_tot))
                                                   : 0.0;
                    const double eff_tps = (ms > 0.0) ? (1000.0 * double(emitted_tot) / ms) : 0.0;
                    const double sp_str = (g0_t07_tps > 0.0) ? (eff_tps / g0_t07_tps) : 0.0;
                    std::printf("[test_p54] T2 Leviathan T=0.7 top_p=0.95 B=%u gamma=%u steps=%u mean_emit=%.2f "
                                "accept_rate=%.3f eff_tps=%.1f (vs_g0=%.2fx) ms/step=%.2f pos_ok=%s finite_ok=%s -> %s\n",
                                B, tc.gamma, kSteps, mean_emit, accept_rate, eff_tps, sp_str, ms / double(kSteps),
                                pos_bad ? "NO" : "YES", (finite_bad || empty_bad) ? "NO" : "YES",
                                ok ? "PASS" : "FAIL");
                }
                if (is_tp) coord_->barrier();
            }
        }

        // ---- Test 3: prefill_short_batch parity & speed vs serial prefill_slot ----
        {
            struct T3Case {
                uint32_t B;
                std::array<uint32_t, 8> lens;
            };
            const T3Case t3_cases[2] = {
                {4u, {18u, 25u, 31u, 40u, 0u, 0u, 0u, 0u}},
                {8u, {16u, 19u, 22u, 25u, 28u, 31u, 34u, 36u}},
            };
            for (const auto& tc : t3_cases) {
                const uint32_t B = tc.B;
                if (B > max_slots_ || B > kMaxBatch) continue;
                std::vector<std::vector<int32_t>> prompts(B);
                for (uint32_t i = 0; i < B; ++i) prompts[i] = make_prompt(tc.lens[i], i);
                for (uint32_t variant = 0; variant < 2u; ++variant) {
                    std::vector<uint8_t> mask(B, 0u);
                    if (variant == 1u) {
                        for (uint32_t i = 0; i < B; ++i) mask[i] = uint8_t(i & 1u);
                    }
                    std::vector<int32_t> s_next(B, -1);
                    const auto ts0 = std::chrono::steady_clock::now();
                    for (uint32_t i = 0; i < B; ++i) {
                        reset_slot(i);
                        int32_t nx = -1;
                        prefill_slot(i, prompts[i], &nx, nullptr);
                        s_next[i] = nx;
                    }
                    const auto ts1 = std::chrono::steady_clock::now();
                    const double serial_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

                    const uint32_t fu = (variant == 1u && B > 1u) ? 1u : 0u;
                    std::vector<int32_t> sburst;
                    uint32_t sd = 0u, sa = 0u;
                    decode_mtp_step(fu, s_next[fu], 16u, sburst, &sd, &sa);

                    std::vector<uint32_t> slots_v(B);
                    for (uint32_t i = 0; i < B; ++i) slots_v[i] = i;
                    std::vector<std::span<const int32_t>> tok_spans(B);
                    for (uint32_t i = 0; i < B; ++i) {
                        tok_spans[i] = std::span<const int32_t>(prompts[i].data(), prompts[i].size());
                    }
                    std::vector<int32_t> b_next;
                    std::vector<std::vector<float>> b_logits;
                    const auto tb0 = std::chrono::steady_clock::now();
                    prefill_short_batch(std::span<const uint32_t>(slots_v.data(), B),
                                        tok_spans,
                                        std::span<const uint8_t>(mask.data(), B),
                                        &b_next, &b_logits);
                    const auto tb1 = std::chrono::steady_clock::now();
                    const double batch_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();

                    std::vector<int32_t> next_all(B, -1);
                    if (tp_rank_ == 0) {
                        for (uint32_t i = 0; i < B; ++i) {
                            if (mask[i] != 0u) {
                                if (i < b_logits.size() && b_logits[i].size() == size_t(V)) {
                                    next_all[i] = argmax_row(b_logits[i].data());
                                }
                            } else if (i < b_next.size()) {
                                next_all[i] = b_next[i];
                            }
                        }
                    }
                    if (is_tp) {
                        coord_->bcast_i32(tp_rank_, next_all.data(), B);
                    }
                    int mismatches = 0;
                    int hard_mismatches = 0;
                    int first_i = -1;
                    float first_gap = 0.0f;
                    bool have_gap = false;
                    for (uint32_t i = 0; i < B; ++i) {
                        if (next_all[i] != s_next[i]) {
                            float gap = 0.0f;
                            bool gok = false;
                            if (tp_rank_ == 0 && mask[i] != 0u && i < b_logits.size() &&
                                b_logits[i].size() == size_t(V)) {
                                gap = b_logits[i][size_t(next_all[i])] - b_logits[i][size_t(s_next[i])];
                                gok = true;
                            }
                            if (first_i < 0) {
                                first_i = int(i);
                                first_gap = gap;
                                have_gap = gok;
                            }
                            ++mismatches;
                            if (!gok || std::abs(gap) >= 0.15f) ++hard_mismatches;
                        }
                    }
                    std::vector<int32_t> bburst;
                    uint32_t bd = 0u, ba = 0u;
                    // Pass s_next[fu] (identical token!) to isolate MTP KV catch-up parity cleanly.
                    decode_mtp_step(fu, s_next[fu], 16u, bburst, &bd, &ba);
                    const bool follow_ok = (bburst == sburst);
                    const bool ok = (hard_mismatches == 0 && follow_ok);
                    if (!ok) all_ok = false;
                    if (tp_rank_ == 0) {
                        const double speedup = (batch_ms > 0.0) ? (serial_ms / batch_ms) : 0.0;
                        std::printf("[test_p54] T3 B=%u %s batch_ms=%.2f serial_ms=%.2f speedup=%.2fx "
                                    "argmax_mismatches=%d hard=%d followup_match=%s -> %s\n",
                                    B, variant == 0u ? "greedy_mask" : "mixed_logits", batch_ms, serial_ms,
                                    speedup, mismatches, hard_mismatches, follow_ok ? "YES" : "NO", ok ? "PASS" : "FAIL");
                        if (first_i >= 0) {
                            if (have_gap) {
                                std::printf("[test_p54] T3 first_argmax_mismatch slot=%d serial=%d batch=%d logit_gap=%.4f\n",
                                            first_i, s_next[size_t(first_i)], next_all[size_t(first_i)], first_gap);
                            } else {
                                std::printf("[test_p54] T3 first_argmax_mismatch slot=%d serial=%d batch=%d\n",
                                            first_i, s_next[size_t(first_i)], next_all[size_t(first_i)]);
                            }
                        }
                        if (!follow_ok) {
                            std::printf("[test_p54] T3 followup mismatch slot=%u serial_len=%zu batch_len=%zu\n",
                                        fu, sburst.size(), bburst.size());
                        }
                    }
                    if (is_tp) coord_->barrier();
                }
            }
        }
    } catch (const std::exception& e) {
        if (tp_rank_ == 0) std::printf("[test_p54] EXCEPTION: %s\n", e.what());
        return false;
    }

    if (tp_rank_ == 0) {
        std::printf("[test_p54] OVERALL=%s code_pool=%.2f MiB\n",
                    all_ok ? "PASS" : "FAIL",
                    double(rt_->code_pool_used_bytes()) / (1024.0 * 1024.0));
    }
    return all_ok;
}

bool Mistral5Engine::test_p02() {
    if (!has_mtp_) {
        if (tp_rank_ == 0) std::printf("[test_p02] SKIP: model has no MTP weights\n");
        return true;
    }
    bool all_ok = true;
    const uint32_t H = cfg_.hidden;
    const uint32_t V = cfg_.vocab;
    const uint32_t D = cfg_.head_dim;
    const uint32_t mtp_mi = mtp_mqa_idx();
    const bool is_tp = (tp_world_ > 1);
    const std::vector<int32_t> prompt = {1, 2247, 13413, 1397, 2786, 1395, 1384, 349, 1317, 4520, 1278, 1261};

    auto sync_ok = [&](bool local_ok) -> bool {
        if (!is_tp) return local_ok;
        int32_t ok_i32 = local_ok ? 1 : 0;
        coord_->bcast_i32(tp_rank_, &ok_i32, 1u);
        return ok_i32 != 0;
    };

    try {
        // 1. Exact Top-K / Min-P certificate parity (BF16 target & FP8 draft) + flat-logits fallback test.
        {
            reset_slot(0u);
            int32_t p0 = 0;
            std::vector<float> full_lg;
            prefill_slot(0u, prompt, &p0, &full_lg, nullptr);
            std::vector<int32_t> arg_tok;
            std::vector<float> dec_lg;
            uint32_t s0 = 0u;
            run_cached_decode(std::span<const uint32_t>(&s0, 1),
                              std::span<const int32_t>(&p0, 1),
                              1u, &arg_tok, &dec_lg);
            std::vector<M5TopKCert> certs;
            download_topk_certs(1u, 1u, certs);

            double max_prob_diff = 0.0;
            bool cert_ok = true;
            if (tp_rank_ == 0) {
                const float temps[] = {0.0f, 0.7f, 1.0f};
                const int top_ks[] = {0, 40};
                const float top_ps[] = {0.9f, 0.95f, 1.0f};
                for (float T_s : temps) {
                    for (int tk : top_ks) {
                        for (float tp_v : top_ps) {
                            std::vector<std::pair<float, int32_t>> p_ref, p_c;
                            double s_ref = 0.0, s_c = 0.0;
                            size_t k_ref = 0, k_c = 0;
                            build_filtered_dist_from_logits(dec_lg.data(), size_t(V), T_s, tk, tp_v, p_ref, s_ref, k_ref);
                            const bool exact = build_filtered_dist_from_cert(certs[0], size_t(V), T_s, tk, tp_v, p_c, s_c, k_c);
                            if (!exact || k_ref != k_c || s_ref <= 0.0 || s_c <= 0.0) {
                                if (T_s <= 1e-4f || tk > 0) {
                                    std::printf("[test_p02] BF16 cert FAIL T=%.2f k=%d p=%.2f exact=%d k_ref=%zu k_c=%zu\n",
                                                T_s, tk, tp_v, int(exact), k_ref, k_c);
                                    cert_ok = false;
                                }
                                continue;
                            }
                            for (size_t i = 0; i < k_ref; ++i) {
                                if (p_ref[i].second != p_c[i].second) {
                                    std::printf("[test_p02] BF16 cert id mismatch T=%.2f k=%d p=%.2f i=%zu %d!=%d\n",
                                                T_s, tk, tp_v, i, p_ref[i].second, p_c[i].second);
                                    cert_ok = false;
                                    break;
                                }
                                const double d = std::abs(double(p_ref[i].first) / s_ref - double(p_c[i].first) / s_c);
                                if (d > max_prob_diff) max_prob_diff = d;
                            }
                        }
                    }
                }
                // Synthetic flat-logits test: max_bound == max_logit => exactness gate MUST return false for T>0.
                M5TopKCert flat{};
                flat.n_cands = 256u;
                flat.max_bound = 1.0f;
                flat.max_logit = 1.0f;
                for (uint32_t i = 0; i < 256u; ++i) { flat.val[i] = 1.0f; flat.idx[i] = int32_t(i); }
                std::vector<std::pair<float, int32_t>> pf;
                double sf = 0.0; size_t kf = 0;
                const bool flat_ret = build_filtered_dist_from_cert(flat, size_t(V), 0.7f, 40, 0.95f, pf, sf, kf);
                if (flat_ret) {
                    std::printf("[test_p02] flat-logits fallback test FAIL (returned true)\n");
                    cert_ok = false;
                }
                if (max_prob_diff > 1e-6) cert_ok = false;
                std::printf("[test_p02] T1_BF16_CERT max_prob_diff=%.3e flat_fb_ok=%s -> %s\n",
                            max_prob_diff, flat_ret ? "NO" : "YES", cert_ok ? "PASS" : "FAIL");
            }
            if (!sync_ok(cert_ok)) all_ok = false;

            // Also verify FP8 draft certificate vs rescaled raw logits.
            const uint32_t pos_d = slots_[0].pos - 1u;
            std::vector<M5TopKCert> d_certs;
            std::vector<float> d_raw;
            run_cached_mtp_batch(std::span<const uint32_t>(&s0, 1),
                                 std::span<const int32_t>(&p0, 1),
                                 std::span<const uint32_t>(&pos_d, 1),
                                 1u, slots_[0].last_h_final.address(),
                                 /*want_argmax=*/false, nullptr, sc_.mtp_draft_h,
                                 &d_raw, nullptr);
            download_topk_certs(1u, 1u, d_certs);
            std::vector<float> sc_glob;
            if (is_tp) {
                sc_glob.resize(size_t(tp_world_) * lm_head_f8_sc_host_.size());
                coord_->oob_allgather(tp_rank_, lm_head_f8_sc_host_.data(), sc_glob.data(),
                                      lm_head_f8_sc_host_.size() * sizeof(float));
            }
            bool fp8_ok = true;
            double fp8_max_d = 0.0;
            if (tp_rank_ == 0) {
                const uint32_t Vd = draft_vocab_;
                const float* sc_ptr = is_tp ? sc_glob.data() : lm_head_f8_sc_host_.data();
                const float xsc = d_certs[0].row_xsc;
                for (uint32_t v = 0; v < Vd; ++v) d_raw[v] *= sc_ptr[v] * xsc;
                std::vector<std::pair<float, int32_t>> p_ref, p_c;
                double s_ref = 0.0, s_c = 0.0;
                size_t k_ref = 0, k_c = 0;
                build_filtered_dist_from_logits(d_raw.data(), size_t(Vd), 0.7f, 40, 0.95f, p_ref, s_ref, k_ref);
                const bool exact = build_filtered_dist_from_cert(d_certs[0], size_t(Vd), 0.7f, 40, 0.95f, p_c, s_c, k_c);
                if (!exact || k_ref != k_c) {
                    fp8_ok = false;
                } else {
                    for (size_t i = 0; i < k_ref; ++i) {
                        if (p_ref[i].second != p_c[i].second) { fp8_ok = false; break; }
                        const double d = std::abs(double(p_ref[i].first) / s_ref - double(p_c[i].first) / s_c);
                        if (d > fp8_max_d) fp8_max_d = d;
                    }
                    if (fp8_max_d > 1e-6) fp8_ok = false;
                }
                std::printf("[test_p02] T1_FP8_DRAFT_CERT max_prob_diff=%.3e xsc=%.6g -> %s\n",
                            fp8_max_d, xsc, fp8_ok ? "PASS" : "FAIL");
            }
            if (!sync_ok(fp8_ok)) all_ok = false;

            // Multi-row T=4 exact argmax check: verify extract_argmax_from_topk matches CPU argmax on all 4 rows.
            {
                std::array<int32_t, 4> vt = {p0, prompt[1], prompt[2], prompt[3]};
                std::vector<int32_t> ver_dummy, ver_tk;
                std::vector<float> ver_lg;
                run_cached_verify(0u, std::span<const int32_t>(vt.data(), 4), 4u, ver_dummy, 4u, &ver_lg, nullptr);
                extract_argmax_from_topk(4u, 4u, ver_tk);
                bool mr_ok = (ver_tk.size() == 4u);
                int mr_bad = 0;
                if (tp_rank_ == 0 && mr_ok) {
                    for (uint32_t r = 0; r < 4u; ++r) {
                        const float* row = ver_lg.data() + size_t(r) * size_t(V);
                        float bv = row[0];
                        int32_t bi = 0;
                        for (uint32_t v = 1; v < V; ++v) {
                            if (row[v] > bv) { bv = row[v]; bi = int32_t(v); }
                        }
                        if (ver_tk[r] != bi) { mr_ok = false; ++mr_bad; }
                    }
                    std::printf("[test_p02] T1_T4_MULTIROW_TOPK mismatches=%d -> %s\n",
                                mr_bad, mr_ok ? "PASS" : "FAIL");
                }
                if (!sync_ok(mr_ok)) all_ok = false;
            }
        }

        // 2. Cached KV-only ensure_mtp_kvsync_plan(csz) parity (csz in {1, 2, 3}) vs run_mtp_forward_chunk.
        {
            reset_slot(0u);
            reset_slot(1u);
            int32_t p0 = 0;
            prefill_slot(0u, prompt, &p0, nullptr, nullptr);
            prefill_slot(1u, prompt, &p0, nullptr, nullptr);
            const uint32_t mtp_pos0 = uint32_t(prompt.size() - 1u);
            bool kv_ok = true;
            for (uint32_t csz : {1u, 2u, 3u}) {
                std::vector<int32_t> toks(csz);
                for (uint32_t j = 0; j < csz; ++j) toks[j] = 100 + int32_t(j * 37);
                std::vector<uint16_t> h_src(size_t(csz) * size_t(H));
                for (size_t i = 0; i < h_src.size(); ++i) {
                    const float v = std::sin(float(i % 197) * 0.03f) * 0.5f;
                    uint32_t u = 0; std::memcpy(&u, &v, 4);
                    h_src[i] = uint16_t(u >> 16);
                }
                const uint32_t ref_csz = (csz == 3u) ? 4u : csz;
                std::vector<int32_t> ref_toks(ref_csz, 0);
                for (uint32_t j = 0; j < csz; ++j) ref_toks[j] = toks[j];
                std::vector<uint16_t> ref_h(size_t(ref_csz) * size_t(H), 0u);
                std::memcpy(ref_h.data(), h_src.data(), h_src.size() * 2u);
                rt_->pdma_h2d_sync(ref_h.data(), sc_.mtp_h_in, ref_h.size() * 2u);
                run_mtp_forward_chunk(0u, ref_toks, sc_.mtp_h_in, mtp_pos0, false, false, nullptr, nullptr, sc_.mtp_h_final);

                // Warmup + timed cached KV-only sync on slot 1 (uses real unpadded csz).
                rt_->pdma_h2d_sync(h_src.data(), sc_.mtp_h_in, h_src.size() * 2u);
                sync_mtp_kv_chunk_device(1u, toks, sc_.mtp_h_in, mtp_pos0);
                const int iters = 10;
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) {
                    sync_mtp_kv_chunk_device(1u, toks, sc_.mtp_h_in, mtp_pos0);
                }
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / double(iters);

                std::vector<uint16_t> k0(size_t(csz) * D), k1(size_t(csz) * D);
                std::vector<uint16_t> v0(size_t(csz) * D), v1(size_t(csz) * D);
                std::vector<uint16_t> ik0(size_t(csz) * 128u), ik1(size_t(csz) * 128u);
                const uint64_t off_kv = uint64_t(mtp_pos0) * uint64_t(D) * 2ull;
                const uint64_t off_ik = uint64_t(mtp_pos0) * 128ull * 2ull;
                rt_->download_sync(k_slice_addr(0u, mtp_mi) + off_kv, k0.data(), k0.size() * 2u);
                rt_->download_sync(k_slice_addr(1u, mtp_mi) + off_kv, k1.data(), k1.size() * 2u);
                rt_->download_sync(v_slice_addr(0u, mtp_mi) + off_kv, v0.data(), v0.size() * 2u);
                rt_->download_sync(v_slice_addr(1u, mtp_mi) + off_kv, v1.data(), v1.size() * 2u);
                rt_->download_sync(ik_slice_addr(0u, mtp_mi) + off_ik, ik0.data(), ik0.size() * 2u);
                rt_->download_sync(ik_slice_addr(1u, mtp_mi) + off_ik, ik1.data(), ik1.size() * 2u);
                const bool exact = (k0 == k1) && (v0 == v1) && (ik0 == ik1);
                if (!exact) kv_ok = false;
                if (tp_rank_ == 0) {
                    std::printf("[test_p02] T2_KVSYNC csz=%u exact=%s avg=%.1f us/call\n",
                                csz, exact ? "YES" : "NO", us);
                }
            }
            if (!sync_ok(kv_ok)) all_ok = false;
        }

        // 3. Greedy decode_mtp_step (FP8 draft + BF16 verify) 100% exact match vs non-MTP decode_batch.
        // Uses the canonical coherent prompt ("The capital of France is") matching --gen 16 --mtp.
        {
            const std::vector<int32_t> t3_prompt = {1, 2599, 9056, 1398, 10188, 1460};
            reset_slot(0u);
            reset_slot(1u);
            int32_t p0_ref = 0, p0_mtp = 0;
            prefill_slot(0u, t3_prompt, &p0_ref, nullptr, nullptr);
            prefill_slot(1u, t3_prompt, &p0_mtp, nullptr, nullptr);
            std::vector<int32_t> ref_toks, mtp_toks;
            int32_t cur = p0_ref;
            uint32_t s0 = 0u;
            for (int i = 0; i < 16; ++i) {
                std::vector<int32_t> nx;
                decode_batch(std::span<const uint32_t>(&s0, 1), std::span<const int32_t>(&cur, 1), &nx, nullptr);
                ref_toks.push_back(nx[0]);
                cur = nx[0];
            }
            cur = p0_mtp;
            while (mtp_toks.size() < 16u) {
                std::vector<int32_t> burst;
                uint32_t dr = 0u, ac = 0u;
                decode_mtp_step(1u, cur, uint32_t(16u - mtp_toks.size()), burst, &dr, &ac);
                for (int32_t t : burst) mtp_toks.push_back(t);
                cur = burst.back();
            }
            const bool exact = (ref_toks == mtp_toks);
            if (!sync_ok(exact)) all_ok = false;
            if (tp_rank_ == 0) {
                std::printf("[test_p02] T3_GREEDY_MTP_PARITY n=16 exact=%s -> %s\n",
                            exact ? "YES" : "NO", exact ? "PASS" : "FAIL");
            }
        }

        // 4. decode_batch_sampled (B=4, T=0.7, top_k=40, top_p=0.95) exact match vs CPU full-logits.
        {
            const uint32_t B = 4u;
            std::array<uint32_t, 4> sl_ref = {0u, 1u, 2u, 3u};
            std::array<uint32_t, 4> sl_dev = {4u, 5u, 6u, 7u};
            std::array<int32_t, 4> last_t{};
            std::array<M5MtpSampleConfig, 4> cfgs{};
            for (uint32_t i = 0; i < B; ++i) {
                reset_slot(sl_ref[i]);
                reset_slot(sl_dev[i]);
                int32_t p0 = 0;
                prefill_slot(sl_ref[i], prompt, &p0, nullptr, nullptr);
                prefill_slot(sl_dev[i], prompt, &p0, nullptr, nullptr);
                last_t[i] = p0;
                cfgs[i] = M5MtpSampleConfig{0.7f, 40, 0.95f, 0x123456789abcdef0ULL + uint64_t(i) * 997ULL};
            }
            std::vector<float> full_lg;
            decode_batch(std::span<const uint32_t>(sl_ref.data(), B),
                         std::span<const int32_t>(last_t.data(), B), nullptr, &full_lg);
            std::vector<int32_t> dev_toks;
            decode_batch_sampled(std::span<const uint32_t>(sl_dev.data(), B),
                                 std::span<const int32_t>(last_t.data(), B),
                                 std::span<const M5MtpSampleConfig>(cfgs.data(), B),
                                 dev_toks);
            bool b_ok = true;
            if (tp_rank_ == 0) {
                for (uint32_t i = 0; i < B; ++i) {
                    std::vector<std::pair<float, int32_t>> probs;
                    double sum = 0.0; size_t keep = 0;
                    build_filtered_dist_from_logits(full_lg.data() + size_t(i) * size_t(V), size_t(V),
                                                    cfgs[i].temperature, int(cfgs[i].top_k), cfgs[i].top_p,
                                                    probs, sum, keep);
                    std::mt19937_64 rng(splitmix64(cfgs[i].seed));
                    const int32_t ref_tok = sample_filtered_dist(probs, sum, keep, rng);
                    if (ref_tok != dev_toks[i]) {
                        std::printf("[test_p02] T4 mismatch slot=%u ref=%d dev=%d\n", i, ref_tok, dev_toks[i]);
                        b_ok = false;
                    }
                }
                std::printf("[test_p02] T4_DECODE_BATCH_SAMPLED B=4 T=0.7 -> %s\n", b_ok ? "PASS" : "FAIL");
            }
            if (!sync_ok(b_ok)) all_ok = false;
        }
    } catch (const std::exception& e) {
        if (tp_rank_ == 0) std::printf("[test_p02] EXCEPTION: %s\n", e.what());
        return false;
    }

    if (tp_rank_ == 0) {
        std::printf("[test_p02] OVERALL=%s code_pool=%.2f MiB\n",
                    all_ok ? "PASS" : "FAIL",
                    double(rt_->code_pool_used_bytes()) / (1024.0 * 1024.0));
    }
    return all_ok;
}

}  // namespace g2m
