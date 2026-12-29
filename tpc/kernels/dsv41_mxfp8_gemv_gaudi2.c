// DSV4.1f general & grouped MXFP8 GEMV (exact OCP E4M3FN + E8M0 block-32, 256-col interleaved, table-free).
// Handles ALL dense MXFP8 projections: wq_a, wq_b, wkv, wo_a (G=8), wo_b, shared.w2, idx.wq_b, engram.wkv, mtp0.main_proj.
//
// Tensors (TPC dim 0 fastest):
//   x   bf16 [K, G, T]       (for G=1, flat [K, 1, T]; for wo_a, [4096, 8, T])
//   w   u8   [N, K, G]       (OCP E4M3FN, 256-col interleaved: even=col 0..127, odd=col 128..255)
//   bs  u8   [N, K/32, G]    (OCP E8M0, 256-col interleaved)
//   y   bf16 [N, G, T]       (natural column order output)
// Index space: [(N / 256) * G * T] split along dim 0 across 24 TPCs.
#include "g2m_math_gaudi2.h"

void main(tensor x, tensor w, tensor bs, tensor y)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N = get_dim_size(w, 0);
    const int K = get_dim_size(w, 1);
    const int G = get_dim_size(w, 2);
    const int NG = N >> 8;
    const int NB = K >> 5;
    const int NGG = NG * G;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NGG;
        const int rem = pp - t * NGG;
        const int gr = rem / NG;
        const int n_blk = rem - gr * NG;
        const int n0 = n_blk << 8;

        float128 a0 = {0}, b0 = {0};
        int5 wc = {n0, 0, gr, 0, 0};
        int5 bc = {n0, 0, gr, 0, 0};
        int5 xc = {0, gr, t, 0, 0};

        wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
        xc[0] = 0; bfloat128 x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = 1; bfloat128 x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = 2; bfloat128 x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = 3; bfloat128 x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));

#define PIPE_MX8(WW, XX, K_NEXT, DO_W, DO_X) do { \
            const bfloat128_pair_t p_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WW))); \
            if (DO_W) { wc[1] = (K_NEXT); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
            ba = v_bf16_mac_acc32_b(p_.v1, (XX), ba, 0); \
            bb = v_bf16_mac_acc32_b(p_.v2, (XX), bb, 0); \
            if (DO_X) { xc[0] = (K_NEXT); (XX) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
        } while (0)

#pragma loop_unroll(1)
        for (int kb = 0; kb < NB - 1; ++kb) {
            const int k0 = kb << 5;
            float128 ba = {0}, bb = {0};
            PIPE_MX8(w0, x0, k0 + 4, 1, 1);  PIPE_MX8(w1, x1, k0 + 5, 1, 1);
            PIPE_MX8(w2, x2, k0 + 6, 1, 1);  PIPE_MX8(w3, x3, k0 + 7, 1, 1);
            PIPE_MX8(w0, x0, k0 + 8, 1, 1);  PIPE_MX8(w1, x1, k0 + 9, 1, 1);
            PIPE_MX8(w2, x2, k0 + 10, 1, 1); PIPE_MX8(w3, x3, k0 + 11, 1, 1);
#pragma loop_unroll(1)
            for (int sub = 1; sub < 3; ++sub) {
                const int ks = k0 + (sub << 3);
                PIPE_MX8(w0, x0, ks + 4, 1, 1);  PIPE_MX8(w1, x1, ks + 5, 1, 1);
                PIPE_MX8(w2, x2, ks + 6, 1, 1);  PIPE_MX8(w3, x3, ks + 7, 1, 1);
                PIPE_MX8(w0, x0, ks + 8, 1, 1);  PIPE_MX8(w1, x1, ks + 9, 1, 1);
                PIPE_MX8(w2, x2, ks + 10, 1, 1); PIPE_MX8(w3, x3, ks + 11, 1, 1);
            }
            PIPE_MX8(w0, x0, k0 + 28, 1, 1); PIPE_MX8(w1, x1, k0 + 29, 1, 1);
            PIPE_MX8(w2, x2, k0 + 30, 1, 1); PIPE_MX8(w3, x3, k0 + 31, 1, 1);
            float64_pair_t p1a, p1b, p2a, p2b;
            G2M_E8M0_TO_F32_PAIR_SPLIT(bs_cur, p1a, p1b, p2a, p2b);
            bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            PIPE_MX8(w0, x0, k0 + 32, 1, 1); PIPE_MX8(w1, x1, k0 + 33, 1, 1);
            PIPE_MX8(w2, x2, k0 + 34, 1, 1); PIPE_MX8(w3, x3, k0 + 35, 1, 1);
            G2M_MAC_E8M0_SPLIT(a0, ba, p1a, p2a);
            G2M_MAC_E8M0_SPLIT(b0, bb, p1b, p2b);
        }
        {
            const int k0 = (NB - 1) << 5;
            float128 ba = {0}, bb = {0};
            PIPE_MX8(w0, x0, k0 + 4, 1, 1);  PIPE_MX8(w1, x1, k0 + 5, 1, 1);
            PIPE_MX8(w2, x2, k0 + 6, 1, 1);  PIPE_MX8(w3, x3, k0 + 7, 1, 1);
            PIPE_MX8(w0, x0, k0 + 8, 1, 1);  PIPE_MX8(w1, x1, k0 + 9, 1, 1);
            PIPE_MX8(w2, x2, k0 + 10, 1, 1); PIPE_MX8(w3, x3, k0 + 11, 1, 1);
#pragma loop_unroll(1)
            for (int sub = 1; sub < 3; ++sub) {
                const int ks = k0 + (sub << 3);
                PIPE_MX8(w0, x0, ks + 4, 1, 1);  PIPE_MX8(w1, x1, ks + 5, 1, 1);
                PIPE_MX8(w2, x2, ks + 6, 1, 1);  PIPE_MX8(w3, x3, ks + 7, 1, 1);
                PIPE_MX8(w0, x0, ks + 8, 1, 1);  PIPE_MX8(w1, x1, ks + 9, 1, 1);
                PIPE_MX8(w2, x2, ks + 10, 1, 1); PIPE_MX8(w3, x3, ks + 11, 1, 1);
            }
            PIPE_MX8(w0, x0, k0 + 28, 1, 1); PIPE_MX8(w1, x1, k0 + 29, 1, 1);
            PIPE_MX8(w2, x2, k0 + 30, 1, 1); PIPE_MX8(w3, x3, k0 + 31, 1, 1);
            float64_pair_t p1a, p1b, p2a, p2b;
            G2M_E8M0_TO_F32_PAIR_SPLIT(bs_cur, p1a, p1b, p2a, p2b);
            PIPE_MX8(w0, x0, 0, 0, 0); PIPE_MX8(w1, x1, 0, 0, 0);
            PIPE_MX8(w2, x2, 0, 0, 0); PIPE_MX8(w3, x3, 0, 0, 0);
            G2M_MAC_E8M0_SPLIT(a0, ba, p1a, p2a);
            G2M_MAC_E8M0_SPLIT(b0, bb, p1b, p2b);
        }
#undef PIPE_MX8

        float64_pair_t ra, rb;
        ra.v1 = a0.v1; ra.v2 = a0.v2;
        rb.v1 = b0.v1; rb.v2 = b0.v2;
        int5 oc = {n0, gr, t, 0, 0};
        v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(ra));
        oc[0] = n0 + 128;
        v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(rb));
    }
}
