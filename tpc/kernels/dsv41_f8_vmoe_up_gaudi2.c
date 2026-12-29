// DSV4.1f Zero-Spill Grouped Routed Per-Channel FP8_143 Gate+Up + Clamped SwiGLU * top_w.
// For promoted HBM FP8_143 layers when dispatched via grouped TPC fallback (zero VLM spills).
//
// Tensors (TPC dim 0 fastest):
//   x       bf16 [K, T_glob]
//   grp     i32  [G_max, 4]
//   meta    i32  [64]
//   top_w   f32  [J, T_glob]
//   w       u8   [2F, K, E_loc]   (FP8_143, 256-col interleaved)
//   c_scale bf16 [2F, E_loc]      (256-col interleaved per-channel scale from mxfp4_chan_scale)
//   act     bf16 [F, J, T_glob]
// Index space: [24]. Params: limit (10.0f).
#include "g2m_math_gaudi2.h"

static inline bfloat128 f8_swiglu_v(float128 g, float128 u, float64_pair_t cs_g, float64_pair_t cs_u, float limit, float tw_s) {
    const int use_wht64 = (limit < 0.0f) ? 1 : 0;
    const float lim = use_wht64 ? -limit : limit;
    const float64 ge = v_f32_min_b(g.v1 * cs_g.v1, lim);
    const float64 go = v_f32_min_b(g.v2 * cs_g.v2, lim);
    const float64 ue = v_f32_min_b(v_f32_max_b(u.v1 * cs_u.v1, -lim), lim);
    const float64 uo = v_f32_min_b(v_f32_max_b(u.v2 * cs_u.v2, -lim), lim);
    float64_pair_t p;
    p.v1 = ((ge * g2m_sigmoid(ge)) * ue) * tw_s;
    p.v2 = ((go * g2m_sigmoid(go)) * uo) * tw_s;
    if (use_wht64) {
        const float64_pair_t nat = g2m_eo_to_nat(p.v1, p.v2);
        return g2m_f32_pair_to_bf16_fast(g2m_wht64_f32(nat.v1), g2m_wht64_f32(nat.v2));
    }
    return v_convert_f32_to_bf16_all_b(p);
}

void main(tensor x, tensor grp, tensor meta, tensor top_w, tensor w, tensor c_scale, tensor act, float limit)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;  // 18
    const int K = get_dim_size(w, 1);        // 5120

    int5 mc = {0, 0, 0, 0, 0};
    const int nu = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    const int total = nu * NG;
    if (total <= 0) return;
    const int waves = (total + 23) / 24;

    for (int tpc_p = start[0]; tpc_p < end[0]; ++tpc_p) {
        for (int wv = 0; wv < waves; ++wv) {
            const int rev = (wv ^ (wv >> 1)) & 1;
            const int wi = wv * 24 + (rev ? (23 - tpc_p) : tpc_p);
            if (wi >= total) continue;

            const int gid = wi / NG;
            const int g = wi - gid * NG;
            const int n0 = g << 8;

            int5 gc = {gid, 0, 0, 0, 0};
            const int e   = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 1;
            const int cnt = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 2;
            const int p0  = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 3;
            const int p1  = s_i32_ld_g((__global__ int*)gen_addr(gc, grp));
            if (e < 0 || cnt <= 0) continue;

            const int c0 = p0 & 0xffff, c1 = (p0 >> 16) & 0xffff;
            const int c2 = p1 & 0xffff, c3 = (p1 >> 16) & 0xffff;
            const int t0 = c0 >> 3, j0 = c0 & 7;
            int5 wc = {n0, 0, e, 0, 0};
            int5 csc = {n0, e, 0, 0, 0};

            if (cnt == 1) {
                int5 twc = {j0, t0, 0, 0, 0};
                const float tw0 = s_f32_ld_g((__global__ float*)gen_addr(twc, top_w));
                float128 g0 = {0}, u0 = {0};
                int5 xc = {0, t0, 0, 0, 0};
                wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                xc[0] = 0; bfloat128 x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                xc[0] = 1; bfloat128 x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                xc[0] = 2; bfloat128 x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
                xc[0] = 3; bfloat128 x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
#define FV1_STEP4(KB, DL) do { \
                    const bfloat128_pair_t p0_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w0)); \
                    const bfloat128_pair_t p1_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w1)); \
                    const bfloat128_pair_t p2_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w2)); \
                    const bfloat128_pair_t p3_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w3)); \
                    if (DL) { \
                        wc[1] = (KB) + 4; w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                        wc[1] = (KB) + 5; w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                        wc[1] = (KB) + 6; w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                        wc[1] = (KB) + 7; w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                    } \
                    g0 = v_bf16_mac_acc32_b(p0_.v1, x0, g0, 0); u0 = v_bf16_mac_acc32_b(p0_.v2, x0, u0, 0); \
                    if (DL) { xc[0] = (KB) + 4; x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
                    g0 = v_bf16_mac_acc32_b(p1_.v1, x1, g0, 0); u0 = v_bf16_mac_acc32_b(p1_.v2, x1, u0, 0); \
                    if (DL) { xc[0] = (KB) + 5; x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
                    g0 = v_bf16_mac_acc32_b(p2_.v1, x2, g0, 0); u0 = v_bf16_mac_acc32_b(p2_.v2, x2, u0, 0); \
                    if (DL) { xc[0] = (KB) + 6; x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
                    g0 = v_bf16_mac_acc32_b(p3_.v1, x3, g0, 0); u0 = v_bf16_mac_acc32_b(p3_.v2, x3, u0, 0); \
                    if (DL) { xc[0] = (KB) + 7; x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
                } while (0)
#pragma loop_unroll(1)
                for (int k = 0; k < K - 4; k += 4) {
                    FV1_STEP4(k, 1);
                }
                FV1_STEP4(0, 0);
#undef FV1_STEP4
                const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale, SW_L0CS));
                csc[0] = n0 + 128;
                const float64_pair_t sb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale, SW_L0CS));
                const float64_pair_t cs_g = g2m_nat_to_eo(sa.v1, sb.v1);
                const float64_pair_t cs_u = g2m_nat_to_eo(sa.v2, sb.v2);
                int5 oc = {n0 >> 1, j0, t0, 0, 0};
                v_bf16_st_tnsr(oc, act, f8_swiglu_v(g0, u0, cs_g, cs_u, limit, tw0));
            } else if (cnt == 2) {
                const int t1 = c1 >> 3, j1 = c1 & 7;
                int5 twc0 = {j0, t0, 0, 0, 0}, twc1 = {j1, t1, 0, 0, 0};
                const float tw0 = s_f32_ld_g((__global__ float*)gen_addr(twc0, top_w));
                const float tw1 = s_f32_ld_g((__global__ float*)gen_addr(twc1, top_w));
                float128 g0 = {0}, u0 = {0}, g1 = {0}, u1 = {0};
                int5 xc0 = {0, t0, 0, 0, 0}, xc1 = {0, t1, 0, 0, 0};
                wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                xc0[0] = 0; bfloat128 a00 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x));
                xc0[0] = 1; bfloat128 a01 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x));
                xc0[0] = 2; bfloat128 a02 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x));
                xc0[0] = 3; bfloat128 a03 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x));
                xc1[0] = 0; bfloat128 a10 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x));
                xc1[0] = 1; bfloat128 a11 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x));
                xc1[0] = 2; bfloat128 a12 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x));
                xc1[0] = 3; bfloat128 a13 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x));
#define FV2_STEP2(WA, WB, XA0, XA1, XB0, XB1, KNA, KNB, DL) do { \
                    const bfloat128_pair_t pa_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WA))); \
                    const bfloat128_pair_t pb_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WB))); \
                    if (DL) { \
                        wc[1] = (KNA); (WA) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                        wc[1] = (KNB); (WB) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                    } \
                    g0 = v_bf16_mac_acc32_b(pa_.v1, (XA0), g0, 0); u0 = v_bf16_mac_acc32_b(pa_.v2, (XA0), u0, 0); \
                    if (DL) { xc0[0] = (KNA); (XA0) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)); } \
                    g1 = v_bf16_mac_acc32_b(pa_.v1, (XA1), g1, 0); u1 = v_bf16_mac_acc32_b(pa_.v2, (XA1), u1, 0); \
                    if (DL) { xc1[0] = (KNA); (XA1) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)); } \
                    g0 = v_bf16_mac_acc32_b(pb_.v1, (XB0), g0, 0); u0 = v_bf16_mac_acc32_b(pb_.v2, (XB0), u0, 0); \
                    if (DL) { xc0[0] = (KNB); (XB0) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)); } \
                    g1 = v_bf16_mac_acc32_b(pb_.v1, (XB1), g1, 0); u1 = v_bf16_mac_acc32_b(pb_.v2, (XB1), u1, 0); \
                    if (DL) { xc1[0] = (KNB); (XB1) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)); } \
                } while (0)
#pragma loop_unroll(1)
                for (int k = 0; k < K - 4; k += 4) {
                    FV2_STEP2(w0, w1, a00, a10, a01, a11, k + 4, k + 5, 1);
                    FV2_STEP2(w2, w3, a02, a12, a03, a13, k + 6, k + 7, 1);
                }
                FV2_STEP2(w0, w1, a00, a10, a01, a11, 0, 0, 0);
                FV2_STEP2(w2, w3, a02, a12, a03, a13, 0, 0, 0);
#undef FV2_STEP2
                const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale, SW_L0CS));
                csc[0] = n0 + 128;
                const float64_pair_t sb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale, SW_L0CS));
                const float64_pair_t cs_g = g2m_nat_to_eo(sa.v1, sb.v1);
                const float64_pair_t cs_u = g2m_nat_to_eo(sa.v2, sb.v2);
                int5 oc = {n0 >> 1, j0, t0, 0, 0};
                v_bf16_st_tnsr(oc, act, f8_swiglu_v(g0, u0, cs_g, cs_u, limit, tw0));
                oc[1] = j1; oc[2] = t1;
                v_bf16_st_tnsr(oc, act, f8_swiglu_v(g1, u1, cs_g, cs_u, limit, tw1));
            } else {
                const int t1 = c1 >> 3, j1 = c1 & 7;
                const int t2 = c2 >> 3, j2 = c2 & 7;
                const int t3 = (cnt >= 4) ? (c3 >> 3) : t2;
                const int j3 = (cnt >= 4) ? (c3 & 7)  : j2;
                int5 twc0 = {j0, t0, 0, 0, 0}, twc1 = {j1, t1, 0, 0, 0};
                int5 twc2 = {j2, t2, 0, 0, 0}, twc3 = {j3, t3, 0, 0, 0};
                const float tw0 = s_f32_ld_g((__global__ float*)gen_addr(twc0, top_w));
                const float tw1 = s_f32_ld_g((__global__ float*)gen_addr(twc1, top_w));
                const float tw2 = s_f32_ld_g((__global__ float*)gen_addr(twc2, top_w));
                const float tw3 = s_f32_ld_g((__global__ float*)gen_addr(twc3, top_w));
                float128 g0 = {0}, u0 = {0}, g1 = {0}, u1 = {0};
                float128 g2 = {0}, u2 = {0}, g3 = {0}, u3 = {0};
                int5 xc0 = {0, t0, 0, 0, 0}, xc1 = {0, t1, 0, 0, 0};
                int5 xc2 = {0, t2, 0, 0, 0}, xc3 = {0, t3, 0, 0, 0};
                wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                bfloat128 a0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x));
                bfloat128 a1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x));
                bfloat128 a2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, x));
                bfloat128 a3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, x));
#define FV4_STEP2(WA, WB, KX1, KX2, KWA, KWB, DLW, DLX1, DLX2) do { \
                    const bfloat128_pair_t pa_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WA))); \
                    const bfloat128_pair_t pb_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WB))); \
                    if (DLW) { \
                        wc[1] = (KWA); (WA) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                        wc[1] = (KWB); (WB) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                    } \
                    g0 = v_bf16_mac_acc32_b(pa_.v1, a0, g0, 0); u0 = v_bf16_mac_acc32_b(pa_.v2, a0, u0, 0); \
                    if (DLX1) { xc0[0] = (KX1); a0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)); } \
                    g1 = v_bf16_mac_acc32_b(pa_.v1, a1, g1, 0); u1 = v_bf16_mac_acc32_b(pa_.v2, a1, u1, 0); \
                    if (DLX1) { xc1[0] = (KX1); a1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)); } \
                    g2 = v_bf16_mac_acc32_b(pa_.v1, a2, g2, 0); u2 = v_bf16_mac_acc32_b(pa_.v2, a2, u2, 0); \
                    if (DLX1) { xc2[0] = (KX1); a2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, x)); } \
                    g3 = v_bf16_mac_acc32_b(pa_.v1, a3, g3, 0); u3 = v_bf16_mac_acc32_b(pa_.v2, a3, u3, 0); \
                    if (DLX1) { xc3[0] = (KX1); a3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, x)); } \
                    g0 = v_bf16_mac_acc32_b(pb_.v1, a0, g0, 0); u0 = v_bf16_mac_acc32_b(pb_.v2, a0, u0, 0); \
                    if (DLX2) { xc0[0] = (KX2); a0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)); } \
                    g1 = v_bf16_mac_acc32_b(pb_.v1, a1, g1, 0); u1 = v_bf16_mac_acc32_b(pb_.v2, a1, u1, 0); \
                    if (DLX2) { xc1[0] = (KX2); a1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)); } \
                    g2 = v_bf16_mac_acc32_b(pb_.v1, a2, g2, 0); u2 = v_bf16_mac_acc32_b(pb_.v2, a2, u2, 0); \
                    if (DLX2) { xc2[0] = (KX2); a2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, x)); } \
                    g3 = v_bf16_mac_acc32_b(pb_.v1, a3, g3, 0); u3 = v_bf16_mac_acc32_b(pb_.v2, a3, u3, 0); \
                    if (DLX2) { xc3[0] = (KX2); a3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, x)); } \
                } while (0)
#pragma loop_unroll(1)
                for (int k = 0; k < K - 4; k += 4) {
                    FV4_STEP2(w0, w1, k + 1, k + 2, k + 4, k + 5, 1, 1, 1);
                    FV4_STEP2(w2, w3, k + 3, k + 4, k + 6, k + 7, 1, 1, 1);
                }
                FV4_STEP2(w0, w1, K - 3, K - 2, 0, 0, 0, 1, 1);
                FV4_STEP2(w2, w3, K - 1, 0, 0, 0, 0, 1, 0);
#undef FV4_STEP2
                const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale, SW_L0CS));
                csc[0] = n0 + 128;
                const float64_pair_t sb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale, SW_L0CS));
                const float64_pair_t cs_g = g2m_nat_to_eo(sa.v1, sb.v1);
                const float64_pair_t cs_u = g2m_nat_to_eo(sa.v2, sb.v2);
                int5 oc = {n0 >> 1, j0, t0, 0, 0};
                v_bf16_st_tnsr(oc, act, f8_swiglu_v(g0, u0, cs_g, cs_u, limit, tw0));
                oc[1] = j1; oc[2] = t1;
                v_bf16_st_tnsr(oc, act, f8_swiglu_v(g1, u1, cs_g, cs_u, limit, tw1));
                oc[1] = j2; oc[2] = t2;
                v_bf16_st_tnsr(oc, act, f8_swiglu_v(g2, u2, cs_g, cs_u, limit, tw2));
                if (cnt >= 4) {
                    oc[1] = j3; oc[2] = t3;
                    v_bf16_st_tnsr(oc, act, f8_swiglu_v(g3, u3, cs_g, cs_u, limit, tw3));
                }
            }
        }
    }
}
