// DSV4.1f Single/Small-Batch Routed Per-Channel FP8_143 Gate+Up + Clamped SwiGLU * top_w (24-TPC Round-Robin).
// Reads promoted HBM per-channel FP8_143 expert weights + c_scale directly (for decode_step on hbm_fp8_layers_).
//
// Tensors (TPC dim 0 fastest):
//   x          bf16 [K, T]             (K = 5120)
//   idx_local  i32  [J, T]             (J = 6; local expert id 0..E_loc-1 or -1 if remote)
//   top_w      f32  [J, T]
//   w          u8   [2F, K, E_loc]     (FP8_143, 256-col interleaved)
//   c_scale    bf16 [2F, E_loc]        (256-col interleaved per-channel scale from mxfp4_chan_scale)
//   act        bf16 [F, J, T]
// Index space: [24 * ceil((18 * J * T) / 24)]. Params: limit (10.0f).
#include "g2m_math_gaudi2.h"

__local__ int act_e[64];
__local__ int act_j[64];
__local__ int act_t[64];
__local__ float act_tw[64];

static inline void run_f8_moe_up_tile(int t, int j, int e, int n0, int N_tot, int K, float tw_s, float limit,
                                      tensor x, tensor w, tensor c_scale, tensor act) {
    float128 g0 = {0}, u0 = {0};
    int5 wc = {n0, 0, e, 0, 0};
    int5 xc = {0, t, 0, 0, 0};

    wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
    xc[0] = 0; bfloat128 x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
    xc[0] = 1; bfloat128 x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
    xc[0] = 2; bfloat128 x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
    xc[0] = 3; bfloat128 x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));

#define F8_U4(KB, DO_LD) do { \
        const bfloat128_pair_t p0_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w0)); \
        const bfloat128_pair_t p1_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w1)); \
        const bfloat128_pair_t p2_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w2)); \
        const bfloat128_pair_t p3_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w3)); \
        if (DO_LD) { \
            wc[1] = (KB) + 4; w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
            wc[1] = (KB) + 5; w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
            wc[1] = (KB) + 6; w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
            wc[1] = (KB) + 7; w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
        } \
        g0 = v_bf16_mac_acc32_b(p0_.v1, x0, g0, 0); u0 = v_bf16_mac_acc32_b(p0_.v2, x0, u0, 0); \
        if (DO_LD) { xc[0] = (KB) + 4; x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
        g0 = v_bf16_mac_acc32_b(p1_.v1, x1, g0, 0); u0 = v_bf16_mac_acc32_b(p1_.v2, x1, u0, 0); \
        if (DO_LD) { xc[0] = (KB) + 5; x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
        g0 = v_bf16_mac_acc32_b(p2_.v1, x2, g0, 0); u0 = v_bf16_mac_acc32_b(p2_.v2, x2, u0, 0); \
        if (DO_LD) { xc[0] = (KB) + 6; x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
        g0 = v_bf16_mac_acc32_b(p3_.v1, x3, g0, 0); u0 = v_bf16_mac_acc32_b(p3_.v2, x3, u0, 0); \
        if (DO_LD) { xc[0] = (KB) + 7; x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
    } while (0)

#pragma loop_unroll(1)
    for (int k = 0; k < K - 4; k += 4) {
        F8_U4(k, 1);
    }
    F8_U4(0, 0);
#undef F8_U4

    int5 csc = {n0, e, 0, 0, 0};
    const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale, SW_L0CS));
    csc[0] = n0 + 128;
    const float64_pair_t sb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(csc, c_scale, SW_L0CS));
    const float64_pair_t cs_g = g2m_nat_to_eo(sa.v1, sb.v1);
    const float64_pair_t cs_u = g2m_nat_to_eo(sa.v2, sb.v2);

    const int use_wht64 = (limit < 0.0f) ? 1 : 0;
    const float lim = use_wht64 ? -limit : limit;
    const float64 ge = v_f32_min_b(g0.v1 * cs_g.v1, lim);
    const float64 go = v_f32_min_b(g0.v2 * cs_g.v2, lim);
    const float64 ue = v_f32_min_b(v_f32_max_b(u0.v1 * cs_u.v1, -lim), lim);
    const float64 uo = v_f32_min_b(v_f32_max_b(u0.v2 * cs_u.v2, -lim), lim);
    float64_pair_t out_p;
    out_p.v1 = ((ge * g2m_sigmoid(ge)) * ue) * tw_s;
    out_p.v2 = ((go * g2m_sigmoid(go)) * uo) * tw_s;

    int5 oc = {n0 >> 1, j, t, 0, 0};
    bfloat128 out_bf;
    if (use_wht64) {
        const float64_pair_t nat = g2m_eo_to_nat(out_p.v1, out_p.v2);
        out_bf = g2m_f32_pair_to_bf16_fast(g2m_wht64_f32(nat.v1), g2m_wht64_f32(nat.v2));
    } else {
        out_bf = v_convert_f32_to_bf16_all_b(out_p);
    }
    if (get_dim_size(act, 0) - (n0 >> 1) >= 128) {
        v_bf16_st_tnsr(oc, act, out_bf);
    } else {
        v_bf16_st_tnsr_partial(oc, act, out_bf, ((N_tot - n0) >> 1) - 1, 0);
    }
}

void main(tensor x, tensor idx_local, tensor top_w, tensor w, tensor c_scale, tensor act, float limit)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N_tot = get_dim_size(w, 0);
    const int NG = (N_tot + 255) >> 8;          // 18 (F=2304) or 5 (F=576)
    const int K = get_dim_size(w, 1);           // 5120
    const int JJ = get_dim_size(idx_local, 0);  // 6
    const int T = get_dim_size(idx_local, 1);
    const int stride = end[0] - start[0];
    if (stride <= 0) return;
    const int tpc_id = start[0] / stride;

    if (JJ * T <= 64) {
        int na = 0;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < JJ; ++j) {
                int5 ic = {j, t, 0, 0, 0};
                const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
                if (e >= 0) {
                    act_e[na] = e;
                    act_j[na] = j;
                    act_t[na] = t;
                    act_tw[na] = s_f32_ld_g((__global__ float*)gen_addr(ic, top_w));
                    ++na;
                }
            }
        }
        const int total = na * NG;
        const int waves = (total + 23) / 24;
        for (int wv = 0; wv < waves; ++wv) {
            const int wi = wv * 24 + tpc_id;
            if (wi >= total) continue;
            const int a = wi / NG;
            const int g = wi - a * NG;
            run_f8_moe_up_tile(act_t[a], act_j[a], act_e[a], g << 8, N_tot, K, act_tw[a], limit, x, w, c_scale, act);
        }
        return;
    }

    const int N_REAL = NG * JJ * T;
    for (int it = 0; it < stride; ++it) {
        const int wi = it * 24 + tpc_id;
        if (wi >= N_REAL) continue;

        const int tj = wi / NG;
        const int g = wi - tj * NG;
        const int t = tj / JJ;
        const int j = tj - t * JJ;

        int5 ic = {j, t, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
        if (e < 0) continue;

        const float tw_s = s_f32_ld_g((__global__ float*)gen_addr(ic, top_w));
        run_f8_moe_up_tile(t, j, e, g << 8, N_tot, K, tw_s, limit, x, w, c_scale, act);
    }
}
