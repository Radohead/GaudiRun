// DSV4.1f MoE Router with DeepInfer EPLB (+R pow2 redundant experts, 100% table-free, bit-exact top-K!).
//   s = sqrt(softplus(logits)); pick K largest s + bias (ties: lower original index 0..383);
//   w = s[pick] / (sum + 1e-20) * route_scale (1.5)
//   entry = eplb_lut[ge]:
//     -1 if ge not hosted on this rank;
//     else (le & 0xff) | (((n_rep - 1) & 3) << 8) | ((my_ord & 3) << 12), n_rep in {1, 2, 4}.
//   idx_local = (entry >= 0 && (((e_start < 0 ? (ge + (-e_start - 1)) : t) & rmask) == rord)) ? le : -1
//
// Wave W4 C1: 3-step log2-butterfly across lanes 0..7 (replaces 7-step serial broadcast: -57% butterfly ops,
// zero extra VLM spills, 100% bit-exact ascending-index tie-breaking!).
//
// Tensors (TPC dim 0 fastest):
//   logits    f32 [E, T]     (E = 384)
//   bias      f32 [E]
//   eplb_lut  i32 [E]        (rank-local packed EPLB mapping for this layer)
//   idx_local i32 [K_top, T] (local expert id 0..e_loc-1 or -1)
//   top_w     f32 [K_top, T]
//   idx_glob  i32 [K_top, T] (original global expert id 0..383)
// Index space: [T]. Params: route_scale (1.5f), k_top (6), e_start (<0: decode-coalesce onto balanced (ge + (-e_start-1)) & rmask), e_count (e_loc).
#include "g2m_math_gaudi2.h"

__local__ float64 lut_v[6];
__local__ float64 bv_loc[6];
__local__ float64 sv_loc[6];
__local__ float64 vv_loc[6];
__local__ volatile int c1_slm[1];

// 2-wide lockstep sqrt(softplus(x)) — 100% bit-exact with g2m_sqrt(g2m_softplus(x)), 2x VPU IPC.
#define SQRT_SOFTPLUS_PAIR(X0, X1, S0, S1) do { \
    const float64 xc0_ = v_f32_min_b(v_f32_max_b(-v_f32_abs_b((X0)), -87.0f), 88.0f); \
    const float64 xc1_ = v_f32_min_b(v_f32_max_b(-v_f32_abs_b((X1)), -87.0f), 88.0f); \
    const float64 te0_ = xc0_ * 1.4426950408889634f; \
    const float64 te1_ = xc1_ * 1.4426950408889634f; \
    const int64   ne0_ = v_convert_f32_to_i32_b(te0_, SW_RHNE); \
    const int64   ne1_ = v_convert_f32_to_i32_b(te1_, SW_RHNE); \
    const float64 fe0_ = te0_ - v_convert_i32_to_f32_b(ne0_, 0); \
    const float64 fe1_ = te1_ - v_convert_i32_to_f32_b(ne1_, 0); \
    float64 pe0_ = 0.0013333558f, pe1_ = 0.0013333558f; \
    pe0_ = v_f32_mac_b(pe0_, fe0_, 0.0096181291f); pe1_ = v_f32_mac_b(pe1_, fe1_, 0.0096181291f); \
    pe0_ = v_f32_mac_b(pe0_, fe0_, 0.0555041087f); pe1_ = v_f32_mac_b(pe1_, fe1_, 0.0555041087f); \
    pe0_ = v_f32_mac_b(pe0_, fe0_, 0.2402265070f); pe1_ = v_f32_mac_b(pe1_, fe1_, 0.2402265070f); \
    pe0_ = v_f32_mac_b(pe0_, fe0_, 0.6931471806f); pe1_ = v_f32_mac_b(pe1_, fe1_, 0.6931471806f); \
    pe0_ = v_f32_mac_b(pe0_, fe0_, 1.0f);          pe1_ = v_f32_mac_b(pe1_, fe1_, 1.0f); \
    const float64 u0_ = pe0_ * as_float64((ne0_ + 127) << 23); \
    const float64 u1_ = pe1_ * as_float64((ne1_ + 127) << 23); \
    const float64 d0_ = 2.0f + u0_, d1_ = 2.0f + u1_; \
    float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_)); \
    float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_)); \
    r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_); \
    r0_ = r0_ * (2.0f - d0_ * r0_); r1_ = r1_ * (2.0f - d1_ * r1_); \
    r0_ = v_f32_mac_b(r0_, v_f32_mac_b(-d0_, r0_, 1.0f), r0_); \
    r1_ = v_f32_mac_b(r1_, v_f32_mac_b(-d1_, r1_, 1.0f), r1_); \
    r0_ = v_f32_mac_b(r0_, v_f32_mac_b(-d0_, r0_, 1.0f), r0_); \
    r1_ = v_f32_mac_b(r1_, v_f32_mac_b(-d1_, r1_, 1.0f), r1_); \
    const float64 tt0_ = u0_ * r0_, tt1_ = u1_ * r1_; \
    const float64 t20_ = tt0_ * tt0_, t21_ = tt1_ * tt1_; \
    float64 ps0_ = 0.0909090909f, ps1_ = 0.0909090909f; \
    ps0_ = v_f32_mac_b(ps0_, t20_, 0.1111111111f); ps1_ = v_f32_mac_b(ps1_, t21_, 0.1111111111f); \
    ps0_ = v_f32_mac_b(ps0_, t20_, 0.1428571429f); ps1_ = v_f32_mac_b(ps1_, t21_, 0.1428571429f); \
    ps0_ = v_f32_mac_b(ps0_, t20_, 0.2000000000f); ps1_ = v_f32_mac_b(ps1_, t21_, 0.2000000000f); \
    ps0_ = v_f32_mac_b(ps0_, t20_, 0.3333333333f); ps1_ = v_f32_mac_b(ps1_, t21_, 0.3333333333f); \
    ps0_ = v_f32_mac_b(ps0_, t20_, 1.0f);          ps1_ = v_f32_mac_b(ps1_, t21_, 1.0f); \
    const float64 sp0_ = v_f32_max_b((X0), 0.0f) + (2.0f * tt0_) * ps0_; \
    const float64 sp1_ = v_f32_max_b((X1), 0.0f) + (2.0f * tt1_) * ps1_; \
    const float64 xp0_ = v_f32_max_b(sp0_, 0.0f), xp1_ = v_f32_max_b(sp1_, 0.0f); \
    const float64 v0_ = v_f32_max_b(xp0_, 1.0e-38f), v1_ = v_f32_max_b(xp1_, 1.0e-38f); \
    float64 e0_ = as_float64((int64)0x5f375a86 - (as_int64(v0_) >> 1)); \
    float64 e1_ = as_float64((int64)0x5f375a86 - (as_int64(v1_) >> 1)); \
    const float64 h0_ = v0_ * 0.5f, h1_ = v1_ * 0.5f; \
    e0_ = e0_ * (1.5f - h0_ * e0_ * e0_); e1_ = e1_ * (1.5f - h1_ * e1_ * e1_); \
    e0_ = e0_ * (1.5f - h0_ * e0_ * e0_); e1_ = e1_ * (1.5f - h1_ * e1_ * e1_); \
    e0_ = e0_ * (1.5f - h0_ * e0_ * e0_); e1_ = e1_ * (1.5f - h1_ * e1_ * e1_); \
    const float64 sq0_ = e0_ * e0_, sq1_ = e1_ * e1_; \
    const float64 se0_ = v_f32_mac_b(e0_, e0_, -sq0_), se1_ = v_f32_mac_b(e1_, e1_, -sq1_); \
    float64 c0_ = v_f32_mac_b(-v0_, sq0_, 1.0f), c1_ = v_f32_mac_b(-v1_, sq1_, 1.0f); \
    c0_ = v_f32_mac_b(-v0_, se0_, c0_); c1_ = v_f32_mac_b(-v1_, se1_, c1_); \
    e0_ = v_f32_mac_b(e0_ * 0.5f, c0_, e0_); e1_ = v_f32_mac_b(e1_ * 0.5f, c1_, e1_); \
    e0_ = v_f32_sel_eq_f32_b(v0_, as_float64((int64)0x7f800000), 0.0f, e0_); \
    e1_ = v_f32_sel_eq_f32_b(v1_, as_float64((int64)0x7f800000), 0.0f, e1_); \
    (S0) = v_f32_sel_grt_f32_b(sp0_, 0.0f, xp0_ * e0_, 0.0f); \
    (S1) = v_f32_sel_grt_f32_b(sp1_, 0.0f, xp1_ * e1_, 0.0f); \
} while (0)

void main(tensor logits, tensor bias, tensor eplb_lut, tensor idx_local, tensor top_w, tensor idx_glob,
          float route_scale, int k_top_cfg, int e_start, int e_count)
{
    c1_slm[0] = 0;
    const int split_k2 = (k_top_cfg >> 16) & 1;
    const int k_top = k_top_cfg & 0xffff;
    const int sk_off = split_k2 ? (get_dim_size(logits, 1) >> 1) : 0;
    const int identity_freeze = (e_start <= -1000000);
    const int home_base = identity_freeze ? (-1000000 - e_start) : 0;
    const int home_cnt = (e_count >= 96) ? 96 : ((e_count >= 48) ? 48 : 16);
    const int decode_coalesce = (!identity_freeze && e_start < 0);
    const int coal_bias = decode_coalesce ? (-e_start - 1) : 0;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int E = get_dim_size(logits, 0);  // 384 (6 vecs)
    const int NV = E >> 6;                  // 6

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_i = (int64)lanes_u;

    for (int v = 0; v < NV; ++v) {
        int5 bc = {v << 6, 0, 0, 0, 0};
        bv_loc[v] = v_f32_ld_tnsr_b(bc, bias);
        lut_v[v] = as_float64(v_i32_ld_tnsr_b(bc, eplb_lut));
    }

#define RGE_ARGMAX_STEP(VA, IA, SA, LA, VB, IB, SB, LB) do { \
        const bool64 wb_ = v_f32_cmp_grt_b((VB), (VA)) | (v_f32_cmp_eq_b((VB), (VA)) & v_i32_cmp_less_b((IB), (IA))); \
        (VA) = v_f32_mov_vb((VB), 0, (VA), wb_, 0); \
        (IA) = v_i32_mov_vb((IB), 0, (IA), wb_, 0); \
        (SA) = v_f32_mov_vb((SB), 0, (SA), wb_, 0); \
        (LA) = v_i32_mov_vb((LB), 0, (LA), wb_, 0); \
    } while (0)

    for (int t = start[0]; t < end[0]; ++t) {
#pragma loop_unroll(1)
        for (int v = 0; v < NV; v += 2) {
            int5 lc0 = {v << 6, t, 0, 0, 0};
            int5 lc1 = {(v + 1) << 6, t, 0, 0, 0};
            float64 l0 = v_f32_ld_tnsr_b(lc0, logits);
            float64 l1 = v_f32_ld_tnsr_b(lc1, logits);
            if (split_k2) {
                int5 lc0b = {v << 6, t + sk_off, 0, 0, 0};
                int5 lc1b = {(v + 1) << 6, t + sk_off, 0, 0, 0};
                l0 += v_f32_ld_tnsr_b(lc0b, logits);
                l1 += v_f32_ld_tnsr_b(lc1b, logits);
            }
            float64 s0, s1;
            SQRT_SOFTPLUS_PAIR(l0, l1, s0, s1);
            sv_loc[v]     = s0;
            sv_loc[v + 1] = s1;
            vv_loc[v]     = s0 + bv_loc[v];
            vv_loc[v + 1] = s1 + bv_loc[v + 1];
        }

        // Phase-barriered log2-butterfly masks (SLM barrier keeps shuf4/2/1 out of SQRT_SOFTPLUS_PAIR VRF!).
        const uint64 lz = lanes_u + (unsigned int)c1_slm[0];
        const uint64 l8 = lz & 7u;
        const uint64 g1_bit = (lz & 8u) << 2;
        const uint64 u4 = ((l8 ^ 4u) | g1_bit | 0x80u) * 0x01010101u;
        const uint64 u2 = ((l8 ^ 2u) | g1_bit | 0x80u) * 0x01010101u;
        const uint64 u1 = ((l8 ^ 1u) | g1_bit | 0x80u) * 0x01010101u;
        const uchar256 shuf4 = *((const uchar256*)&u4);
        const uchar256 shuf2 = *((const uchar256*)&u2);
        const uchar256 shuf1 = *((const uchar256*)&u1);

        int64 out_e = (int64)0, out_lut = (int64)(-1);
        float64 out_w = 0.0f;
        int64 prev_pick = (int64)(-1);
#pragma loop_unroll(1)
        for (int k = 0; k < k_top; ++k) {
            float64 mv = -3.4e38f;
            int64 mi = (int64)0;
            float64 ms = 0.0f;
            int64 ml = (int64)(-1);
#pragma loop_unroll(1)
            for (int v = 0; v < NV; ++v) {
                const int64 iv = lane_i + (v << 6);
                float64 vv = vv_loc[v];
                if (k > 0) {
                    vv = v_f32_sel_eq_i32_b(iv, prev_pick, -1.0e30f, vv);
                    vv_loc[v] = vv;
                }
                const bool64 gt = v_f32_cmp_grt_b(vv, mv);
                mv = v_f32_mov_vb(vv, 0, mv, gt, 0);
                mi = v_i32_mov_vb(iv, 0, mi, gt, 0);
                ms = v_f32_mov_vb(sv_loc[v], 0, ms, gt, 0);
                ml = v_i32_mov_vb(as_int64(lut_v[v]), 0, ml, gt, 0);
            }

            {
                const float64 vb = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                const int64   ib = v_i32_mov_dual_group_all_b(mi, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                const float64 sb = v_f32_mov_dual_group_all_b(ms, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                const int64   lb = v_i32_mov_dual_group_all_b(ml, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                RGE_ARGMAX_STEP(mv, mi, ms, ml, vb, ib, sb, lb);
            }
            {
                const float64 vb = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                const int64   ib = v_i32_mov_dual_group_all_b(mi, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                const float64 sb = v_f32_mov_dual_group_all_b(ms, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                const int64   lb = v_i32_mov_dual_group_all_b(ml, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                RGE_ARGMAX_STEP(mv, mi, ms, ml, vb, ib, sb, lb);
            }
            {
                const float64 vb = v_f32_mov_group_b(mv, 0xffffffff, 63, 0);
                const int64   ib = v_i32_mov_group_b(mi, 0xffffffff, 63, 0);
                const float64 sb = v_f32_mov_group_b(ms, 0xffffffff, 63, 0);
                const int64   lb = v_i32_mov_group_b(ml, 0xffffffff, 63, 0);
                RGE_ARGMAX_STEP(mv, mi, ms, ml, vb, ib, sb, lb);
            }
            // 3-step log2 butterfly across lanes 0..7 (12 shuffles vs 28!).
            {
                const float64 vb = v_f32_shuffle_b(mv, shuf4, 0, mv);
                const int64   ib = as_int64(v_f32_shuffle_b(as_float64(mi), shuf4, 0, as_float64(mi)));
                const float64 sb = v_f32_shuffle_b(ms, shuf4, 0, ms);
                const int64   lb = as_int64(v_f32_shuffle_b(as_float64(ml), shuf4, 0, as_float64(ml)));
                RGE_ARGMAX_STEP(mv, mi, ms, ml, vb, ib, sb, lb);
            }
            {
                const float64 vb = v_f32_shuffle_b(mv, shuf2, 0, mv);
                const int64   ib = as_int64(v_f32_shuffle_b(as_float64(mi), shuf2, 0, as_float64(mi)));
                const float64 sb = v_f32_shuffle_b(ms, shuf2, 0, ms);
                const int64   lb = as_int64(v_f32_shuffle_b(as_float64(ml), shuf2, 0, as_float64(ml)));
                RGE_ARGMAX_STEP(mv, mi, ms, ml, vb, ib, sb, lb);
            }
            {
                const float64 vb = v_f32_shuffle_b(mv, shuf1, 0, mv);
                const int64   ib = as_int64(v_f32_shuffle_b(as_float64(mi), shuf1, 0, as_float64(mi)));
                const float64 sb = v_f32_shuffle_b(ms, shuf1, 0, ms);
                const int64   lb = as_int64(v_f32_shuffle_b(as_float64(ml), shuf1, 0, as_float64(ml)));
                RGE_ARGMAX_STEP(mv, mi, ms, ml, vb, ib, sb, lb);
            }

            prev_pick = mi;
            out_e   = v_i32_sel_eq_i32_b(lane_i, k, mi, out_e);
            out_w   = v_f32_sel_eq_i32_b(lane_i, k, ms, out_w);
            out_lut = v_i32_sel_eq_i32_b(lane_i, k, ml, out_lut);
        }

        const float64 wsum = g2m_sum64(v_f32_mov_vb(out_w, 0, 0.0f, v_i32_cmp_less_b(lane_i, k_top), 0)) + 1.0e-20f;
        const float64 wn = out_w * (route_scale * g2m_recip(wsum));
        const int64 ge = out_e;

        int64 loc_final;
        if (identity_freeze) {
            const int64 rel = ge - home_base;
            const bool64 in_home = v_i32_cmp_geq_b(rel, 0) & v_i32_cmp_less_b(rel, home_cnt);
            loc_final = v_i32_mov_vb(rel, 0, -1, in_home, 0);
        } else {
            const int64 entry = out_lut;
            const int64 le    = entry & 0xff;
            const int64 rmask = (entry >> 8) & 3;
            const int64 rord  = (entry >> 12) & 3;
            const int64 t_sel = decode_coalesce ? (ge + coal_bias) : ((int64)t);
            const int64 my_t  = t_sel & rmask;
            const int64 ok_ord = v_i32_sel_eq_i32_b(my_t, rord, le, -1);
            loc_final = v_i32_sel_geq_i32_b(entry, 0, ok_ord, -1);
        }

        int5 oc = {0, t, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, idx_local, loc_final, k_top - 1, 0);
        v_f32_st_tnsr_partial(oc, top_w, wn, k_top - 1, 0);
        v_i32_st_tnsr_partial(oc, idx_glob, ge, k_top - 1, 0);
    }
#undef RGE_ARGMAX_STEP
}
