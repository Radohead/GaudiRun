// DSV4.1f Shared Expert fused w13 MXFP8 GEMV + Clamped SwiGLU (silu(min(g, 10)) * clamp(u, -10, 10)).
// Exact OCP E4M3FN + E8M0 block-32, even bytes = gate (w1), odd bytes = up (w3), table-free.
//
// Tensors (TPC dim 0 fastest):
//   x    bf16 [K, T]         (K = 5120)
//   w    u8   [2F, K]        (2F = 4608, even=gate, odd=up)
//   bs   u8   [2F, K/32]     (E8M0, even=gate, odd=up)
//   act  bf16 [F, T]         (F = 2304)
// Index space: [(2F / 256) * T] = [18 * T]. Params: swiglu_limit (10.0f).
#include "g2m_math_gaudi2.h"

void main(tensor x, tensor w, tensor bs, tensor act, float limit)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;  // 4608 / 256 = 18
    const int K = get_dim_size(w, 1);
    const int NB = K >> 5;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NG;
        const int g = pp - t * NG;
        const int n0 = g << 8;

        float128 g0 = {0}, u0 = {0};
        int5 wc = {n0, 0, 0, 0, 0};
        int5 bc = {n0, 0, 0, 0, 0};
        int5 xc = {0, t, 0, 0, 0};

        wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
        xc[0] = 0; bfloat128 x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = 1; bfloat128 x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = 2; bfloat128 x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = 3; bfloat128 x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));

#define PIPE_SH(WW, XX, K_NEXT, DO_W, DO_X) do { \
            const bfloat128_pair_t p_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WW))); \
            if (DO_W) { wc[1] = (K_NEXT); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
            bg = v_bf16_mac_acc32_b(p_.v1, (XX), bg, 0); \
            bu = v_bf16_mac_acc32_b(p_.v2, (XX), bu, 0); \
            if (DO_X) { xc[0] = (K_NEXT); (XX) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
        } while (0)

#pragma loop_unroll(1)
        for (int kb = 0; kb < NB - 1; ++kb) {
            const int k0 = kb << 5;
            float128 bg = {0}, bu = {0};
            PIPE_SH(w0, x0, k0 + 4, 1, 1);  PIPE_SH(w1, x1, k0 + 5, 1, 1);
            PIPE_SH(w2, x2, k0 + 6, 1, 1);  PIPE_SH(w3, x3, k0 + 7, 1, 1);
            PIPE_SH(w0, x0, k0 + 8, 1, 1);  PIPE_SH(w1, x1, k0 + 9, 1, 1);
            PIPE_SH(w2, x2, k0 + 10, 1, 1); PIPE_SH(w3, x3, k0 + 11, 1, 1);
#pragma loop_unroll(1)
            for (int sub = 1; sub < 3; ++sub) {
                const int ks = k0 + (sub << 3);
                PIPE_SH(w0, x0, ks + 4, 1, 1);  PIPE_SH(w1, x1, ks + 5, 1, 1);
                PIPE_SH(w2, x2, ks + 6, 1, 1);  PIPE_SH(w3, x3, ks + 7, 1, 1);
                PIPE_SH(w0, x0, ks + 8, 1, 1);  PIPE_SH(w1, x1, ks + 9, 1, 1);
                PIPE_SH(w2, x2, ks + 10, 1, 1); PIPE_SH(w3, x3, ks + 11, 1, 1);
            }
            PIPE_SH(w0, x0, k0 + 28, 1, 1); PIPE_SH(w1, x1, k0 + 29, 1, 1);
            PIPE_SH(w2, x2, k0 + 30, 1, 1); PIPE_SH(w3, x3, k0 + 31, 1, 1);
            float64_pair_t p1a, p1b, p2a, p2b;
            G2M_E8M0_TO_F32_PAIR_SPLIT(bs_cur, p1a, p1b, p2a, p2b);
            bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            PIPE_SH(w0, x0, k0 + 32, 1, 1); PIPE_SH(w1, x1, k0 + 33, 1, 1);
            PIPE_SH(w2, x2, k0 + 34, 1, 1); PIPE_SH(w3, x3, k0 + 35, 1, 1);
            G2M_MAC_E8M0_SPLIT(g0, bg, p1a, p2a);
            G2M_MAC_E8M0_SPLIT(u0, bu, p1b, p2b);
        }
        {
            const int k0 = (NB - 1) << 5;
            float128 bg = {0}, bu = {0};
            PIPE_SH(w0, x0, k0 + 4, 1, 1);  PIPE_SH(w1, x1, k0 + 5, 1, 1);
            PIPE_SH(w2, x2, k0 + 6, 1, 1);  PIPE_SH(w3, x3, k0 + 7, 1, 1);
            PIPE_SH(w0, x0, k0 + 8, 1, 1);  PIPE_SH(w1, x1, k0 + 9, 1, 1);
            PIPE_SH(w2, x2, k0 + 10, 1, 1); PIPE_SH(w3, x3, k0 + 11, 1, 1);
#pragma loop_unroll(1)
            for (int sub = 1; sub < 3; ++sub) {
                const int ks = k0 + (sub << 3);
                PIPE_SH(w0, x0, ks + 4, 1, 1);  PIPE_SH(w1, x1, ks + 5, 1, 1);
                PIPE_SH(w2, x2, ks + 6, 1, 1);  PIPE_SH(w3, x3, ks + 7, 1, 1);
                PIPE_SH(w0, x0, ks + 8, 1, 1);  PIPE_SH(w1, x1, ks + 9, 1, 1);
                PIPE_SH(w2, x2, ks + 10, 1, 1); PIPE_SH(w3, x3, ks + 11, 1, 1);
            }
            PIPE_SH(w0, x0, k0 + 28, 1, 1); PIPE_SH(w1, x1, k0 + 29, 1, 1);
            PIPE_SH(w2, x2, k0 + 30, 1, 1); PIPE_SH(w3, x3, k0 + 31, 1, 1);
            float64_pair_t p1a, p1b, p2a, p2b;
            G2M_E8M0_TO_F32_PAIR_SPLIT(bs_cur, p1a, p1b, p2a, p2b);
            PIPE_SH(w0, x0, 0, 0, 0); PIPE_SH(w1, x1, 0, 0, 0);
            PIPE_SH(w2, x2, 0, 0, 0); PIPE_SH(w3, x3, 0, 0, 0);
            G2M_MAC_E8M0_SPLIT(g0, bg, p1a, p2a);
            G2M_MAC_E8M0_SPLIT(u0, bu, p1b, p2b);
        }
#undef PIPE_SH

        const float64 ge = v_f32_min_b(g0.v1, limit);
        const float64 go = v_f32_min_b(g0.v2, limit);
        const float64 ue = v_f32_min_b(v_f32_max_b(u0.v1, -limit), limit);
        const float64 uo = v_f32_min_b(v_f32_max_b(u0.v2, -limit), limit);
        float64_pair_t out_p;
        out_p.v1 = (ge * g2m_sigmoid(ge)) * ue;
        out_p.v2 = (go * g2m_sigmoid(go)) * uo;
        int5 oc = {n0 >> 1, t, 0, 0, 0};
        v_bf16_st_tnsr(oc, act, v_convert_f32_to_bf16_all_b(out_p));
    }
}
