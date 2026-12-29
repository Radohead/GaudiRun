// DSV4.1f Split-K MXFP8 GEMV (fast exp<=14 native hardware f8->bf16, zero-shuffle F32 partial output).
// Keeps all 24 TPCs busy on small-N projections (wq_a N=1280 K_split=4 -> 20 TPCs; wkv N=512 K_split=8 -> 16 TPCs).
// Output layout in `part` f32 [N, K_split, T] stores each 256-col chunk as [a0.v1 (64), a0.v2 (64), b0.v1 (64), b0.v2 (64)]
// matching v_convert_f32_to_bf16_all_b / dsv41_sk_rmsnorm_gaudi2 with ZERO shuffles!
//
// Tensors (TPC dim 0 fastest):
//   x    bf16 [K, T]
//   w    u8   [N, K]       (exp<=14 normalized E4M3FN, 256-col interleaved)
//   bs   u8   [N, K/32]    (OCP E8M0, 256-col interleaved)
//   part f32  [N, K_split, T]
// Index space: [(N / 256) * K_split * T] split along dim 0. Params: k_split (must divide K/32).
#include "g2m_math_gaudi2.h"

void main(tensor x, tensor w, tensor bs, tensor part, int k_split)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N = get_dim_size(w, 0);
    const int K = get_dim_size(w, 1);
    const int NG = N >> 8;
    const int NB_tot = K >> 5;
    const int NB = NB_tot / k_split;
    const int NGK = NG * k_split;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / NGK;
        const int rem = pp - t * NGK;
        const int ks = rem / NG;
        const int n_blk = rem - ks * NG;
        const int n0 = n_blk << 8;
        const int kb_start = ks * NB;
        const int kb_end = kb_start + NB;
        const int k_init = kb_start << 5;

        float128 a0 = {0}, b0 = {0};
        int5 wc = {n0, k_init, 0, 0, 0};
        int5 bc = {n0, kb_start, 0, 0, 0};
        int5 xc = {k_init, t, 0, 0, 0};

        wc[1] = k_init + 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = k_init + 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = k_init + 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = k_init + 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        bc[1] = kb_start;   uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
        xc[0] = k_init + 0; bfloat128 x0 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = k_init + 1; bfloat128 x1 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = k_init + 2; bfloat128 x2 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));
        xc[0] = k_init + 3; bfloat128 x3 = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x));

#define PIPE_SK(WW, XX, K_NEXT, DO_W, DO_X) do { \
            const bfloat128_pair_t p_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WW))); \
            if (DO_W) { wc[1] = (K_NEXT); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
            ba = v_bf16_mac_acc32_b(p_.v1, (XX), ba, 0); \
            bb = v_bf16_mac_acc32_b(p_.v2, (XX), bb, 0); \
            if (DO_X) { xc[0] = (K_NEXT); (XX) = v_bf16_ld_g((__global__ bf16*)gen_addr(xc, x)); } \
        } while (0)

#pragma loop_unroll(1)
        for (int kb = kb_start; kb < kb_end - 1; ++kb) {
            const int k0 = kb << 5;
            float128 ba = {0}, bb = {0};
            PIPE_SK(w0, x0, k0 + 4, 1, 1);  PIPE_SK(w1, x1, k0 + 5, 1, 1);
            PIPE_SK(w2, x2, k0 + 6, 1, 1);  PIPE_SK(w3, x3, k0 + 7, 1, 1);
            PIPE_SK(w0, x0, k0 + 8, 1, 1);  PIPE_SK(w1, x1, k0 + 9, 1, 1);
            PIPE_SK(w2, x2, k0 + 10, 1, 1); PIPE_SK(w3, x3, k0 + 11, 1, 1);
#pragma loop_unroll(1)
            for (int sub = 1; sub < 3; ++sub) {
                const int ksub = k0 + (sub << 3);
                PIPE_SK(w0, x0, ksub + 4, 1, 1);  PIPE_SK(w1, x1, ksub + 5, 1, 1);
                PIPE_SK(w2, x2, ksub + 6, 1, 1);  PIPE_SK(w3, x3, ksub + 7, 1, 1);
                PIPE_SK(w0, x0, ksub + 8, 1, 1);  PIPE_SK(w1, x1, ksub + 9, 1, 1);
                PIPE_SK(w2, x2, ksub + 10, 1, 1); PIPE_SK(w3, x3, ksub + 11, 1, 1);
            }
            PIPE_SK(w0, x0, k0 + 28, 1, 1); PIPE_SK(w1, x1, k0 + 29, 1, 1);
            PIPE_SK(w2, x2, k0 + 30, 1, 1); PIPE_SK(w3, x3, k0 + 31, 1, 1);
            float64_pair_t p1a, p1b, p2a, p2b;
            G2M_E8M0_TO_F32_PAIR_SPLIT(bs_cur, p1a, p1b, p2a, p2b);
            bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            PIPE_SK(w0, x0, k0 + 32, 1, 1); PIPE_SK(w1, x1, k0 + 33, 1, 1);
            PIPE_SK(w2, x2, k0 + 34, 1, 1); PIPE_SK(w3, x3, k0 + 35, 1, 1);
            G2M_MAC_E8M0_SPLIT(a0, ba, p1a, p2a);
            G2M_MAC_E8M0_SPLIT(b0, bb, p1b, p2b);
        }
        {
            const int k0 = (kb_end - 1) << 5;
            float128 ba = {0}, bb = {0};
            PIPE_SK(w0, x0, k0 + 4, 1, 1);  PIPE_SK(w1, x1, k0 + 5, 1, 1);
            PIPE_SK(w2, x2, k0 + 6, 1, 1);  PIPE_SK(w3, x3, k0 + 7, 1, 1);
            PIPE_SK(w0, x0, k0 + 8, 1, 1);  PIPE_SK(w1, x1, k0 + 9, 1, 1);
            PIPE_SK(w2, x2, k0 + 10, 1, 1); PIPE_SK(w3, x3, k0 + 11, 1, 1);
#pragma loop_unroll(1)
            for (int sub = 1; sub < 3; ++sub) {
                const int ksub = k0 + (sub << 3);
                PIPE_SK(w0, x0, ksub + 4, 1, 1);  PIPE_SK(w1, x1, ksub + 5, 1, 1);
                PIPE_SK(w2, x2, ksub + 6, 1, 1);  PIPE_SK(w3, x3, ksub + 7, 1, 1);
                PIPE_SK(w0, x0, ksub + 8, 1, 1);  PIPE_SK(w1, x1, ksub + 9, 1, 1);
                PIPE_SK(w2, x2, ksub + 10, 1, 1); PIPE_SK(w3, x3, ksub + 11, 1, 1);
            }
            PIPE_SK(w0, x0, k0 + 28, 1, 1); PIPE_SK(w1, x1, k0 + 29, 1, 1);
            PIPE_SK(w2, x2, k0 + 30, 1, 1); PIPE_SK(w3, x3, k0 + 31, 1, 1);
            float64_pair_t p1a, p1b, p2a, p2b;
            G2M_E8M0_TO_F32_PAIR_SPLIT(bs_cur, p1a, p1b, p2a, p2b);
            PIPE_SK(w0, x0, 0, 0, 0); PIPE_SK(w1, x1, 0, 0, 0);
            PIPE_SK(w2, x2, 0, 0, 0); PIPE_SK(w3, x3, 0, 0, 0);
            G2M_MAC_E8M0_SPLIT(a0, ba, p1a, p2a);
            G2M_MAC_E8M0_SPLIT(b0, bb, p1b, p2b);
        }
#undef PIPE_SK

        int5 oc = {n0, ks, t, 0, 0};
        v_f32_st_tnsr(oc, part, a0.v1); oc[0] = n0 + 64;
        v_f32_st_tnsr(oc, part, a0.v2); oc[0] = n0 + 128;
        v_f32_st_tnsr(oc, part, b0.v1); oc[0] = n0 + 192;
        v_f32_st_tnsr(oc, part, b0.v2);
    }
}
