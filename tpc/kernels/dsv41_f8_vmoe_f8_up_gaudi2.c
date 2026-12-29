// DSV4.1f L0C-Cached Zero-Spill Grouped Routed Per-Channel FP8_143 Gate+Up -> Clamped SwiGLU * top_w -> FP8_143 (FP8 MACs!).
// Uses v_f8_ld_g (L0C vector cache broadcast, zero ld_g %S scalar stalls), 2-acc interleaved c1, and 1-pass c4 (up to 4 tokens/weight read).
//
// Tensors (TPC dim 0 fastest):
//   x_f8      u8   [K, T_glob]        (sc_.x_glob_fp8; K = 5120)
//   x_scale   f32  [64, T_glob]       (lane 0 = input activation PoT scale)
//   grp       i32  [G_max, 4]
//   meta      i32  [64]
//   top_w     f32  [J, T_glob]
//   w         u8   [2F, K, E_loc]     (FP8_143, 256-col interleaved)
//   c_scale_t bf16 [2F, E_loc]        (256-col interleaved per-channel scale from mxfp4_chan_scale)
//   act_f8    u8   [F, J, T_glob]     (natural FP8_143 output)
//   act_sc    f32  [32, J, T_glob]    (per-128-tile PoT scale)
// Index space: [24]. Params: limit (10.0f).
#include "g2m_math_gaudi2.h"

typedef struct { float256 a0; float256 a1; } up_f256_pair_t;
typedef struct { float256 a0; float256 a1; float256 a2; float256 a3; } up_f256_quad_t;

static inline void store_f8_up_tile(int g, int n0, int j, int t, int e,
                                    float256 acc, float sx, float tw, float limit,
                                    tensor c_scale_t, tensor act_f8, tensor act_sc) {
    int5 csc = {n0, e, 0, 0, 0};
    const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale_t, SW_L0CS));
    csc[0] = n0 + 128;
    const float64_pair_t sb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale_t, SW_L0CS));

    const int use_wht64 = (limit < 0.0f) ? 1 : 0;
    const float lim = use_wht64 ? -limit : limit;
    float64 s_ev, s_od;
    {
        const float64_pair_t cs_g = g2m_nat_to_eo(sa.v1, sb.v1);
        const float64 ge = v_f32_min_b((acc.v1 * sx) * cs_g.v1, lim);
        const float64 go = v_f32_min_b((acc.v3 * sx) * cs_g.v2, lim);
        s_ev = ge * g2m_sigmoid(ge);
        s_od = go * g2m_sigmoid(go);
    }
    float64 a_ev, a_od;
    {
        const float64_pair_t cs_u = g2m_nat_to_eo(sa.v2, sb.v2);
        const float64 ue = v_f32_min_b(v_f32_max_b((acc.v2 * sx) * cs_u.v1, -lim), lim);
        const float64 uo = v_f32_min_b(v_f32_max_b((acc.v4 * sx) * cs_u.v2, -lim), lim);
        a_ev = (s_ev * ue) * tw;
        a_od = (s_od * uo) * tw;
    }
    if (use_wht64) {
        const float64_pair_t nat = g2m_eo_to_nat(a_ev, a_od);
        const float64_pair_t eo = g2m_nat_to_eo(g2m_wht64_f32(nat.v1), g2m_wht64_f32(nat.v2));
        a_ev = eo.v1;
        a_od = eo.v2;
    }

    const float64 amax = g2m_max64(v_f32_max_b(v_f32_abs_b(a_ev), v_f32_abs_b(a_od)));
    const g2m_pot_scale_t ps = g2m_pot_scale_from_amax(amax);
    const float64 inv_f = v_convert_bf16_to_f32_all_b(ps.inv_bf16).v1;
    const float64 lo_c = -240.0f, hi_c = 240.0f;
    const float64 q_ev = v_f32_min_b(v_f32_max_b(a_ev * inv_f, lo_c), hi_c);
    const float64 q_od = v_f32_min_b(v_f32_max_b(a_od * inv_f, lo_c), hi_c);
    const uchar256 q128 = g2m_f32_pair_to_f8_143_lo128_sub(q_ev, q_od);

    int5 oc = {n0 >> 1, j, t, 0, 0};
    v_u8_st_tnsr_partial(oc, act_f8, q128, 127, 0);
    int5 sc_c = {g, j, t, 0, 0};
    v_f32_st_tnsr_partial(sc_c, act_sc, ps.scale, 0, 0);
}

static inline float256 run_up_f8_c1(int n0, int e, int t0, int k_dim, tensor x_f8, tensor w) {
    float256 a0 = {0}, a1 = {0};
    int5 wc = {n0, 0, e, 0, 0};
    int5 xc = {0, t0, 0, 0, 0};
    wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    xc[0] = 0; minifloat256 x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
    xc[0] = 1; minifloat256 x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
    xc[0] = 2; minifloat256 x2 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));
    xc[0] = 3; minifloat256 x3 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8));

#define F8U1_STEP4(KB, DL) do { \
        const minifloat256 m0_ = *((const minifloat256*)&w0); \
        const minifloat256 m1_ = *((const minifloat256*)&w1); \
        const minifloat256 m2_ = *((const minifloat256*)&w2); \
        const minifloat256 m3_ = *((const minifloat256*)&w3); \
        if (DL) { \
            wc[1] = (KB) + 4; w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
            wc[1] = (KB) + 5; w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
            wc[1] = (KB) + 6; w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
            wc[1] = (KB) + 7; w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
        } \
        a0 = v_f8_mac_acc32_b(m0_, x0, a0, SW_FP8_BIAS7); \
        if (DL) { xc[0] = (KB) + 4; x0 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); } \
        a1 = v_f8_mac_acc32_b(m1_, x1, a1, SW_FP8_BIAS7); \
        if (DL) { xc[0] = (KB) + 5; x1 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); } \
        a0 = v_f8_mac_acc32_b(m2_, x2, a0, SW_FP8_BIAS7); \
        if (DL) { xc[0] = (KB) + 6; x2 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); } \
        a1 = v_f8_mac_acc32_b(m3_, x3, a1, SW_FP8_BIAS7); \
        if (DL) { xc[0] = (KB) + 7; x3 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc, x_f8)); } \
    } while (0)
#pragma loop_unroll(1)
    for (int k = 0; k < k_dim - 4; k += 4) {
        F8U1_STEP4(k, 1);
    }
    F8U1_STEP4(0, 0);
#undef F8U1_STEP4
    a0.v1 += a1.v1; a0.v2 += a1.v2; a0.v3 += a1.v3; a0.v4 += a1.v4;
    return a0;
}

static inline up_f256_pair_t run_up_f8_c2(int n0, int e, int t0, int t1, int k_dim, tensor x_f8, tensor w) {
    float256 a0 = {0}, a1 = {0};
    int5 wc = {n0, 0, e, 0, 0};
    int5 xc0 = {0, t0, 0, 0, 0}, xc1 = {0, t1, 0, 0, 0};
    wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    xc0[0] = 0; minifloat256 x00 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8));
    xc1[0] = 0; minifloat256 x10 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, x_f8));
    xc0[0] = 1; minifloat256 x01 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8));
    xc1[0] = 1; minifloat256 x11 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, x_f8));

#define F8U2_STEP2(KB, DL) do { \
        const minifloat256 m0_ = *((const minifloat256*)&w0); \
        const minifloat256 m1_ = *((const minifloat256*)&w1); \
        if (DL) { \
            wc[1] = (KB) + 2; w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
            wc[1] = (KB) + 3; w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
        } \
        a0 = v_f8_mac_acc32_b(m0_, x00, a0, SW_FP8_BIAS7); \
        a1 = v_f8_mac_acc32_b(m0_, x10, a1, SW_FP8_BIAS7); \
        if (DL) { \
            xc0[0] = (KB) + 2; x00 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8)); \
            xc1[0] = (KB) + 2; x10 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, x_f8)); \
        } \
        a0 = v_f8_mac_acc32_b(m1_, x01, a0, SW_FP8_BIAS7); \
        a1 = v_f8_mac_acc32_b(m1_, x11, a1, SW_FP8_BIAS7); \
        if (DL) { \
            xc0[0] = (KB) + 3; x01 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8)); \
            xc1[0] = (KB) + 3; x11 = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, x_f8)); \
        } \
    } while (0)
#pragma loop_unroll(1)
    for (int k = 0; k < k_dim - 2; k += 2) {
        F8U2_STEP2(k, 1);
    }
    F8U2_STEP2(0, 0);
#undef F8U2_STEP2
    up_f256_pair_t res;
    res.a0 = a0;
    res.a1 = a1;
    return res;
}

static inline up_f256_quad_t run_up_f8_c4(int n0, int e, int t0, int t1, int t2, int t3,
                                          int k_dim, tensor x_f8, tensor w) {
    float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
    int5 wc = {n0, 0, e, 0, 0};
    int5 xc0 = {0, t0, 0, 0, 0}, xc1 = {0, t1, 0, 0, 0};
    int5 xc2 = {0, t2, 0, 0, 0}, xc3 = {0, t3, 0, 0, 0};
    wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

#define F8U4_MAC(WW, KC, RN, DW) do { \
        const minifloat256 m_ = *((const minifloat256*)&(WW)); \
        if (DW) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
        xc0[0] = (KC); const minifloat256 x0_ = v_f8_ld_g((__global__ minifloat*)gen_addr(xc0, x_f8)); \
        xc1[0] = (KC); const minifloat256 x1_ = v_f8_ld_g((__global__ minifloat*)gen_addr(xc1, x_f8)); \
        a0 = v_f8_mac_acc32_b(m_, x0_, a0, SW_FP8_BIAS7); \
        a1 = v_f8_mac_acc32_b(m_, x1_, a1, SW_FP8_BIAS7); \
        xc2[0] = (KC); const minifloat256 x2_ = v_f8_ld_g((__global__ minifloat*)gen_addr(xc2, x_f8)); \
        xc3[0] = (KC); const minifloat256 x3_ = v_f8_ld_g((__global__ minifloat*)gen_addr(xc3, x_f8)); \
        a2 = v_f8_mac_acc32_b(m_, x2_, a2, SW_FP8_BIAS7); \
        a3 = v_f8_mac_acc32_b(m_, x3_, a3, SW_FP8_BIAS7); \
    } while (0)
#pragma loop_unroll(1)
    for (int k = 0; k < k_dim - 2; k += 2) {
        F8U4_MAC(w0, k,     k + 2, 1);
        F8U4_MAC(w1, k + 1, k + 3, 1);
    }
    F8U4_MAC(w0, k_dim - 2, 0, 0);
    F8U4_MAC(w1, k_dim - 1, 0, 0);
#undef F8U4_MAC
    up_f256_quad_t res;
    res.a0 = a0; res.a1 = a1; res.a2 = a2; res.a3 = a3;
    return res;
}

void main(tensor x_f8, tensor x_scale, tensor grp, tensor meta, tensor top_w,
          tensor w, tensor c_scale_t, tensor act_f8, tensor act_sc, float limit)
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
            const int t0 = c0 >> 3;
            const int t1 = c1 >> 3;
            const int t2 = c2 >> 3;
            const int t3 = (cnt >= 4) ? (c3 >> 3) : t2;

            float256 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            if (cnt == 1) {
                a0 = run_up_f8_c1(n0, e, t0, K, x_f8, w);
            } else if (cnt == 2) {
                const up_f256_pair_t pr = run_up_f8_c2(n0, e, t0, t1, K, x_f8, w);
                a0 = pr.a0; a1 = pr.a1;
            } else {
                const up_f256_quad_t qd = run_up_f8_c4(n0, e, t0, t1, t2, t3, K, x_f8, w);
                a0 = qd.a0; a1 = qd.a1; a2 = qd.a2; a3 = qd.a3;
            }

            const int n_out = (cnt <= 4) ? cnt : 4;
#pragma loop_unroll(1)
            for (int tk = 0; tk < n_out; ++tk) {
                const int ck = (tk == 0) ? c0 : ((tk == 1) ? c1 : ((tk == 2) ? c2 : c3));
                const int tk_t = ck >> 3, jk = ck & 7;
                int5 twc = {jk, tk_t, 0, 0, 0};
                const float twk = s_f32_ld_g((__global__ float*)gen_addr(twc, top_w));
                int5 sxc = {0, tk_t, 0, 0, 0};
                const float sxk = s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
                const float256 ak = (tk == 0) ? a0 : ((tk == 1) ? a1 : ((tk == 2) ? a2 : a3));
                store_f8_up_tile(g, n0, jk, tk_t, e, ak, sxk, twk, limit, c_scale_t, act_f8, act_sc);
            }
        }
    }
}
