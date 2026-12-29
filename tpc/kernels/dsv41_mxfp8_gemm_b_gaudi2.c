// DSV4.1f Zero-Spill Batched & Grouped MXFP8 GEMM (BM=4 / BM=2 register-reused weight loads, exp<=14 fast HW f8->bf16).
// Keeps BM=4 outer accumulators explicitly in VLM (__local__ acc_buf[4][4]) -> ZERO inner-loop VRF spills,
// 4-deep weight prefetch, and unbranched kb < NB-1 loop!
//
// Tensors (TPC dim 0 fastest):
//   x   bf16 [K, G, T]
//   w   u8   [N, K, G]       (exp<=14 normalized E4M3FN, 256-col interleaved)
//   bs  u8   [N, K/32, G]    (OCP E8M0, 256-col interleaved)
//   y   bf16 [N, G, T]
// Index space: [(N / 256) * G * ((T + 3) / 4)] split across 24 TPCs.
#include "g2m_math_gaudi2.h"

__local__ float64 acc_buf[4][4];

#define ZERO_ACC(M) do { \
    acc_buf[M][0] = (float64)0.0f; acc_buf[M][1] = (float64)0.0f; \
    acc_buf[M][2] = (float64)0.0f; acc_buf[M][3] = (float64)0.0f; \
} while (0)

#define REDUCE_M4_SPLIT(BS, BA0, BA1, BA2, BA3, BB0, BB1, BB2, BB3) do { \
    { float64_pair_t p_; G2M_E8M0_P1_A((BS), p_); \
      (BA0).v1 *= p_.v1; (BA0).v2 *= p_.v2; (BA1).v1 *= p_.v1; (BA1).v2 *= p_.v2; \
      (BA2).v1 *= p_.v1; (BA2).v2 *= p_.v2; (BA3).v1 *= p_.v1; (BA3).v2 *= p_.v2; } \
    { float64_pair_t p_; G2M_E8M0_P2_A((BS), p_); \
      acc_buf[0][0] = v_f32_mac_b((BA0).v1, p_.v1, acc_buf[0][0]); acc_buf[0][1] = v_f32_mac_b((BA0).v2, p_.v2, acc_buf[0][1]); \
      acc_buf[1][0] = v_f32_mac_b((BA1).v1, p_.v1, acc_buf[1][0]); acc_buf[1][1] = v_f32_mac_b((BA1).v2, p_.v2, acc_buf[1][1]); \
      acc_buf[2][0] = v_f32_mac_b((BA2).v1, p_.v1, acc_buf[2][0]); acc_buf[2][1] = v_f32_mac_b((BA2).v2, p_.v2, acc_buf[2][1]); \
      acc_buf[3][0] = v_f32_mac_b((BA3).v1, p_.v1, acc_buf[3][0]); acc_buf[3][1] = v_f32_mac_b((BA3).v2, p_.v2, acc_buf[3][1]); } \
    { float64_pair_t p_; G2M_E8M0_P1_B((BS), p_); \
      (BB0).v1 *= p_.v1; (BB0).v2 *= p_.v2; (BB1).v1 *= p_.v1; (BB1).v2 *= p_.v2; \
      (BB2).v1 *= p_.v1; (BB2).v2 *= p_.v2; (BB3).v1 *= p_.v1; (BB3).v2 *= p_.v2; } \
    { float64_pair_t p_; G2M_E8M0_P2_B((BS), p_); \
      acc_buf[0][2] = v_f32_mac_b((BB0).v1, p_.v1, acc_buf[0][2]); acc_buf[0][3] = v_f32_mac_b((BB0).v2, p_.v2, acc_buf[0][3]); \
      acc_buf[1][2] = v_f32_mac_b((BB1).v1, p_.v1, acc_buf[1][2]); acc_buf[1][3] = v_f32_mac_b((BB1).v2, p_.v2, acc_buf[1][3]); \
      acc_buf[2][2] = v_f32_mac_b((BB2).v1, p_.v1, acc_buf[2][2]); acc_buf[2][3] = v_f32_mac_b((BB2).v2, p_.v2, acc_buf[2][3]); \
      acc_buf[3][2] = v_f32_mac_b((BB3).v1, p_.v1, acc_buf[3][2]); acc_buf[3][3] = v_f32_mac_b((BB3).v2, p_.v2, acc_buf[3][3]); } \
} while (0)

#define REDUCE_M2_SPLIT(BS, A0, A1, B0, B1, BA0, BA1, BB0, BB1) do { \
    { float64_pair_t p_; G2M_E8M0_P1_A((BS), p_); \
      (BA0).v1 *= p_.v1; (BA0).v2 *= p_.v2; (BA1).v1 *= p_.v1; (BA1).v2 *= p_.v2; } \
    { float64_pair_t p_; G2M_E8M0_P2_A((BS), p_); \
      (A0) = v_f32_mac_x2_b((BA0), p_.v1, p_.v2, (A0), 0); \
      (A1) = v_f32_mac_x2_b((BA1), p_.v1, p_.v2, (A1), 0); } \
    { float64_pair_t p_; G2M_E8M0_P1_B((BS), p_); \
      (BB0).v1 *= p_.v1; (BB0).v2 *= p_.v2; (BB1).v1 *= p_.v1; (BB1).v2 *= p_.v2; } \
    { float64_pair_t p_; G2M_E8M0_P2_B((BS), p_); \
      (B0) = v_f32_mac_x2_b((BB0), p_.v1, p_.v2, (B0), 0); \
      (B1) = v_f32_mac_x2_b((BB1), p_.v1, p_.v2, (B1), 0); } \
} while (0)

static inline void store_vlm(int m, int n0, int gr, int t, tensor y) {
    float64_pair_t ra, rb;
    ra.v1 = acc_buf[m][0]; ra.v2 = acc_buf[m][1];
    rb.v1 = acc_buf[m][2]; rb.v2 = acc_buf[m][3];
    int5 oc = {n0, gr, t, 0, 0};
    v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(ra));
    oc[0] = n0 + 128;
    v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(rb));
}

void main(tensor x, tensor w, tensor bs, tensor y)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N = get_dim_size(w, 0);
    const int K = get_dim_size(w, 1);
    const int G = get_dim_size(w, 2);
    const int T = get_dim_size(x, 2);
    const int NG = N >> 8;
    const int NB = K >> 5;
    const int NGG = NG * G;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int tb = pp / NGG;
        const int rem = pp - tb * NGG;
        const int gr = rem / NG;
        const int n_blk = rem - gr * NG;
        const int n0 = n_blk << 8;
        const int t0 = tb << 2;
        const int m_cnt = (T - t0 >= 4) ? 4 : (T - t0);
        if (m_cnt <= 0) continue;

        int5 wc = {n0, 0, gr, 0, 0};
        int5 bc = {n0, 0, gr, 0, 0};

        if (m_cnt >= 3) {
            const int t1 = t0 + 1;
            const int t2 = t0 + 2;
            const int t3 = (m_cnt >= 4) ? (t0 + 3) : t2;
            ZERO_ACC(0); ZERO_ACC(1); ZERO_ACC(2); ZERO_ACC(3);

            int5 xc0 = {0, gr, t0, 0, 0}, xc1 = {0, gr, t1, 0, 0};
            int5 xc2 = {0, gr, t2, 0, 0}, xc3 = {0, gr, t3, 0, 0};

            wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#define STEP_M4(WW, K_CUR, K_NEXT, DO_W) do { \
                const bfloat128_pair_t p_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WW))); \
                if (DO_W) { wc[1] = (K_NEXT); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                xc0[0] = (K_CUR); const bfloat128 xv0_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)); \
                xc1[0] = (K_CUR); const bfloat128 xv1_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)); \
                xc2[0] = (K_CUR); const bfloat128 xv2_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, x)); \
                xc3[0] = (K_CUR); const bfloat128 xv3_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, x)); \
                ba0 = v_bf16_mac_acc32_b(p_.v1, xv0_, ba0, 0); bb0 = v_bf16_mac_acc32_b(p_.v2, xv0_, bb0, 0); \
                ba1 = v_bf16_mac_acc32_b(p_.v1, xv1_, ba1, 0); bb1 = v_bf16_mac_acc32_b(p_.v2, xv1_, bb1, 0); \
                ba2 = v_bf16_mac_acc32_b(p_.v1, xv2_, ba2, 0); bb2 = v_bf16_mac_acc32_b(p_.v2, xv2_, bb2, 0); \
                ba3 = v_bf16_mac_acc32_b(p_.v1, xv3_, ba3, 0); bb3 = v_bf16_mac_acc32_b(p_.v2, xv3_, bb3, 0); \
            } while (0)

#pragma loop_unroll(1)
            for (int kb = 0; kb < NB; ++kb) {
                const int k0 = kb << 5;
                const int has_next = (kb + 1 < NB);
                float128 ba0 = {0}, bb0 = {0}, ba1 = {0}, bb1 = {0};
                float128 ba2 = {0}, bb2 = {0}, ba3 = {0}, bb3 = {0};
#pragma loop_unroll(1)
                for (int sub = 0; sub < 7; ++sub) {
                    const int ks = k0 + (sub << 2);
                    STEP_M4(w0, ks,     ks + 4, 1);
                    STEP_M4(w1, ks + 1, ks + 5, 1);
                    STEP_M4(w2, ks + 2, ks + 6, 1);
                    STEP_M4(w3, ks + 3, ks + 7, 1);
                }
                const uchar256 bs_prev = bs_cur;
                if (has_next) {
                    bc[1] = kb + 1;
                    bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                }
                STEP_M4(w0, k0 + 28, k0 + 32, has_next);
                STEP_M4(w1, k0 + 29, k0 + 33, has_next);
                STEP_M4(w2, k0 + 30, k0 + 34, has_next);
                STEP_M4(w3, k0 + 31, k0 + 35, has_next);
                REDUCE_M4_SPLIT(bs_prev, ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3);
            }
#undef STEP_M4

            store_vlm(0, n0, gr, t0, y);
            store_vlm(1, n0, gr, t1, y);
            store_vlm(2, n0, gr, t2, y);
            if (m_cnt >= 4) store_vlm(3, n0, gr, t3, y);
        } else {
            // 2-token (or 1-token tail) register-resident zero-spill loop
            const int t1 = (m_cnt >= 2) ? (t0 + 1) : t0;
            float128 a0 = {0}, b0 = {0}, a1 = {0}, b1 = {0};
            int5 xc0 = {0, gr, t0, 0, 0};
            int5 xc1 = {0, gr, t1, 0, 0};

            wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#define STEP_M2(WW, K_CUR, K_NEXT, DO_W) do { \
                const bfloat128_pair_t p_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WW))); \
                if (DO_W) { wc[1] = (K_NEXT); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                xc0[0] = (K_CUR); const bfloat128 xv0_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)); \
                xc1[0] = (K_CUR); const bfloat128 xv1_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)); \
                ba0 = v_bf16_mac_acc32_b(p_.v1, xv0_, ba0, 0); bb0 = v_bf16_mac_acc32_b(p_.v2, xv0_, bb0, 0); \
                ba1 = v_bf16_mac_acc32_b(p_.v1, xv1_, ba1, 0); bb1 = v_bf16_mac_acc32_b(p_.v2, xv1_, bb1, 0); \
            } while (0)

#pragma loop_unroll(1)
            for (int kb = 0; kb < NB; ++kb) {
                const int k0 = kb << 5;
                const int has_next = (kb + 1 < NB);
                float128 ba0 = {0}, bb0 = {0}, ba1 = {0}, bb1 = {0};
#pragma loop_unroll(1)
                for (int sub = 0; sub < 7; ++sub) {
                    const int ks = k0 + (sub << 2);
                    STEP_M2(w0, ks,     ks + 4, 1);
                    STEP_M2(w1, ks + 1, ks + 5, 1);
                    STEP_M2(w2, ks + 2, ks + 6, 1);
                    STEP_M2(w3, ks + 3, ks + 7, 1);
                }
                const uchar256 bs_prev = bs_cur;
                if (has_next) {
                    bc[1] = kb + 1;
                    bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                }
                STEP_M2(w0, k0 + 28, k0 + 32, has_next);
                STEP_M2(w1, k0 + 29, k0 + 33, has_next);
                STEP_M2(w2, k0 + 30, k0 + 34, has_next);
                STEP_M2(w3, k0 + 31, k0 + 35, has_next);
                REDUCE_M2_SPLIT(bs_prev, a0, a1, b0, b1, ba0, ba1, bb0, bb1);
            }
#undef STEP_M2

            float64_pair_t ra, rb;
            int5 oc = {n0, gr, t0, 0, 0};
            ra.v1 = a0.v1; ra.v2 = a0.v2; rb.v1 = b0.v1; rb.v2 = b0.v2;
            v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(ra)); oc[0] = n0 + 128;
            v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(rb));
            if (m_cnt >= 2) {
                oc[0] = n0; oc[2] = t1;
                ra.v1 = a1.v1; ra.v2 = a1.v2; rb.v1 = b1.v1; rb.v2 = b1.v2;
                v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(ra)); oc[0] = n0 + 128;
                v_bf16_st_tnsr(oc, y, v_convert_f32_to_bf16_all_b(rb));
            }
        }
    }
}
