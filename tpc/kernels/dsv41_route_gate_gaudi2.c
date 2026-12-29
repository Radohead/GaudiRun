// DSV4.1f MoE Router (E=384 top-6 backbone OR E=128 top-3 MTP, table-free, exact sqrt(softplus) + bias + EP filter).
//   s = sqrt(softplus(logits)); pick K largest s + bias (ties: lower index);
//   w = s[pick] / (sum + 1e-20) * route_scale (1.5)
//   idx_local = (ge >= e_start && ge < e_start + e_count) ? (ge - e_start) : -1
//
// Tensors (TPC dim 0 fastest):
//   logits    f32 [E, T]     (E = 384 or 128)
//   bias      f32 [E]
//   idx_local i32 [K_top, T] (K_top = 6 or 3; local expert id or -1)
//   top_w     f32 [K_top, T]
//   idx_glob  i32 [K_top, T] (global expert id for verification/logging)
// Index space: [T]. Params: route_scale (1.5f), k_top (6 or 3), e_start, e_count.
#include "g2m_math_gaudi2.h"

__local__ float64 bv_loc[6];
__local__ float64 sv_loc[6];
__local__ float64 vv_loc[6];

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

void main(tensor logits, tensor bias, tensor idx_local, tensor top_w, tensor idx_glob,
          float route_scale, int k_top_cfg, int e_start, int e_count)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int E = get_dim_size(logits, 0);  // 384 (6 vecs) or 128 (2 vecs)
    const int NV = E >> 6;                  // 6 or 2
    const int split_k2 = (k_top_cfg >> 16) & 1;
    const int k_top = k_top_cfg & 0xffff;
    const int sk_off = split_k2 ? (get_dim_size(logits, 1) >> 1) : 0;

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_i = (int64)lanes_u;

    for (int v = 0; v < NV; ++v) {
        int5 bc = {v << 6, 0, 0, 0, 0};
        bv_loc[v] = v_f32_ld_tnsr_b(bc, bias);
    }

#define RG_ARGMAX_STEP(VA, IA, SA, VB, IB, SB) do { \
        const bool64 wb_ = v_f32_cmp_grt_b((VB), (VA)) | (v_f32_cmp_eq_b((VB), (VA)) & v_i32_cmp_less_b((IB), (IA))); \
        (VA) = v_f32_mov_vb((VB), 0, (VA), wb_, 0); \
        (IA) = v_i32_mov_vb((IB), 0, (IA), wb_, 0); \
        (SA) = v_f32_mov_vb((SB), 0, (SA), wb_, 0); \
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

        // Phase 8 W2.3: 1-pass fused mask + single 6-step argmax butterfly (3x fewer passes & 5.5x fewer reductions, 100% bit-exact!)
        int64 out_e = (int64)0;
        float64 out_w = 0.0f;
        int64 prev_pick = (int64)(-1);
#pragma loop_unroll(1)
        for (int k = 0; k < k_top; ++k) {
            float64 mv = -3.4e38f;
            int64 mi = (int64)0;
            float64 ms = 0.0f;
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
            }

            {
                const float64 vb = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                const int64   ib = v_i32_mov_dual_group_all_b(mi, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                const float64 sb = v_f32_mov_dual_group_all_b(ms, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                RG_ARGMAX_STEP(mv, mi, ms, vb, ib, sb);
            }
            {
                const float64 vb = v_f32_mov_dual_group_all_b(mv, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                const int64   ib = v_i32_mov_dual_group_all_b(mi, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                const float64 sb = v_f32_mov_dual_group_all_b(ms, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                RG_ARGMAX_STEP(mv, mi, ms, vb, ib, sb);
            }
            {
                const float64 vb = v_f32_mov_group_b(mv, 0xffffffff, 63, 0);
                const int64   ib = v_i32_mov_group_b(mi, 0xffffffff, 63, 0);
                const float64 sb = v_f32_mov_group_b(ms, 0xffffffff, 63, 0);
                RG_ARGMAX_STEP(mv, mi, ms, vb, ib, sb);
            }
            // Immediate broadcast reduction across lanes 0..7 (0 vector shuffle masks -> 0 VLM spills!)
            float64 rv = v_f32_shuffle_b(mv, (uchar256)0x80, 0, mv);
            int64   ri = as_int64(v_f32_shuffle_b(as_float64(mi), (uchar256)0x80, 0, as_float64(mi)));
            float64 rs = v_f32_shuffle_b(ms, (uchar256)0x80, 0, ms);
#pragma loop_unroll(7)
            for (int l = 1; l < 8; ++l) {
                const uchar256 bc = (unsigned char)(0x80 | l);
                const float64 vb = v_f32_shuffle_b(mv, bc, 0, mv);
                const int64   ib = as_int64(v_f32_shuffle_b(as_float64(mi), bc, 0, as_float64(mi)));
                const float64 sb = v_f32_shuffle_b(ms, bc, 0, ms);
                RG_ARGMAX_STEP(rv, ri, rs, vb, ib, sb);
            }

            prev_pick = ri;
            out_e = v_i32_sel_eq_i32_b(lane_i, k, ri, out_e);
            out_w = v_f32_sel_eq_i32_b(lane_i, k, rs, out_w);
        }

        const float64 wsum = g2m_sum64(v_f32_mov_vb(out_w, 0, 0.0f, v_i32_cmp_less_b(lane_i, k_top), 0)) + 1.0e-20f;
        const float64 wn = out_w * (route_scale * g2m_recip(wsum));
        const int64 ge = out_e;
        const int64 loc = ge - e_start;
        // loc >= 0 && loc < e_count -> loc, else -1
        const int64 loc_lo = v_i32_sel_geq_i32_b(loc, 0, loc, -1);
        const int64 loc_final = v_i32_sel_less_i32_b(loc, e_count, loc_lo, -1);

        int5 oc = {0, t, 0, 0, 0};
        v_i32_st_tnsr_partial(oc, idx_local, loc_final, k_top - 1, 0);
        v_f32_st_tnsr_partial(oc, top_w, wn, k_top - 1, 0);
        v_i32_st_tnsr_partial(oc, idx_glob, ge, k_top - 1, 0);
    }
#undef RG_ARGMAX_STEP
}
