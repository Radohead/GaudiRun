// DSV4.1f Zero-Spill Batched Shared Expert fused w13 MXFP8 GEMM + Clamped SwiGLU (BM=4 / BM=2).
// Keeps BM=4 outer accumulators explicitly in VLM (__local__ acc_buf[4][4]) -> ZERO inner-loop spills!
//
// Tensors (TPC dim 0 fastest):
//   x    bf16 [K, T]         (K = 5120)
//   w    u8   [2F, K]        (2F = 4608, exp<=14 normalized E4M3FN, even=gate, odd=up)
//   bs   u8   [2F, K/32]     (OCP E8M0, even=gate, odd=up)
//   act  bf16 [F, T]         (F = 2304)
// Index space: [(2F / 256) * ((T + 3) / 4)] = [18 * ((T + 3) / 4)]. Params: limit (10.0f).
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

static inline bfloat128 clamped_swiglu_v(float64 gv1, float64 gv2, float64 uv1, float64 uv2, float limit) {
    const float64 ge = v_f32_min_b(gv1, limit);
    const float64 go = v_f32_min_b(gv2, limit);
    const float64 ue = v_f32_min_b(v_f32_max_b(uv1, -limit), limit);
    const float64 uo = v_f32_min_b(v_f32_max_b(uv2, -limit), limit);
    float64_pair_t p;
    p.v1 = (ge * g2m_sigmoid(ge)) * ue;
    p.v2 = (go * g2m_sigmoid(go)) * uo;
    return v_convert_f32_to_bf16_all_b(p);
}

void main(tensor x, tensor w, tensor bs, tensor act, float limit)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;  // 18
    const int K = get_dim_size(w, 1);
    const int T = get_dim_size(x, 1);
    const int NB = K >> 5;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int tb = pp / NG;
        const int g = pp - tb * NG;
        const int n0 = g << 8;
        const int t0 = tb << 2;
        const int m_cnt = (T - t0 >= 4) ? 4 : (T - t0);
        if (m_cnt <= 0) continue;

        int5 wc = {n0, 0, 0, 0, 0};
        int5 bc = {n0, 0, 0, 0, 0};

        if (m_cnt >= 3) {
            const int t1 = t0 + 1;
            const int t2 = t0 + 2;
            const int t3 = (m_cnt >= 4) ? (t0 + 3) : t2;
            ZERO_ACC(0); ZERO_ACC(1); ZERO_ACC(2); ZERO_ACC(3);

            int5 xc0 = {0, t0, 0, 0, 0}, xc1 = {0, t1, 0, 0, 0};
            int5 xc2 = {0, t2, 0, 0, 0}, xc3 = {0, t3, 0, 0, 0};

            wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#define STEP_SH4(WW, K_CUR, K_NEXT, DO_W) do { \
                const bfloat128_pair_t p_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WW))); \
                if (DO_W) { wc[1] = (K_NEXT); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                xc0[0] = (K_CUR); const bfloat128 xv0_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)); \
                xc1[0] = (K_CUR); const bfloat128 xv1_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)); \
                xc2[0] = (K_CUR); const bfloat128 xv2_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc2, x)); \
                xc3[0] = (K_CUR); const bfloat128 xv3_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc3, x)); \
                bg0 = v_bf16_mac_acc32_b(p_.v1, xv0_, bg0, 0); bu0 = v_bf16_mac_acc32_b(p_.v2, xv0_, bu0, 0); \
                bg1 = v_bf16_mac_acc32_b(p_.v1, xv1_, bg1, 0); bu1 = v_bf16_mac_acc32_b(p_.v2, xv1_, bu1, 0); \
                bg2 = v_bf16_mac_acc32_b(p_.v1, xv2_, bg2, 0); bu2 = v_bf16_mac_acc32_b(p_.v2, xv2_, bu2, 0); \
                bg3 = v_bf16_mac_acc32_b(p_.v1, xv3_, bg3, 0); bu3 = v_bf16_mac_acc32_b(p_.v2, xv3_, bu3, 0); \
            } while (0)

#pragma loop_unroll(1)
            for (int kb = 0; kb < NB; ++kb) {
                const int k0 = kb << 5;
                const int has_next = (kb + 1 < NB);
                float128 bg0 = {0}, bu0 = {0}, bg1 = {0}, bu1 = {0};
                float128 bg2 = {0}, bu2 = {0}, bg3 = {0}, bu3 = {0};
#pragma loop_unroll(1)
                for (int sub = 0; sub < 7; ++sub) {
                    const int ks = k0 + (sub << 2);
                    STEP_SH4(w0, ks,     ks + 4, 1);
                    STEP_SH4(w1, ks + 1, ks + 5, 1);
                    STEP_SH4(w2, ks + 2, ks + 6, 1);
                    STEP_SH4(w3, ks + 3, ks + 7, 1);
                }
                const uchar256 bs_prev = bs_cur;
                if (has_next) {
                    bc[1] = kb + 1;
                    bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                }
                STEP_SH4(w0, k0 + 28, k0 + 32, has_next);
                STEP_SH4(w1, k0 + 29, k0 + 33, has_next);
                STEP_SH4(w2, k0 + 30, k0 + 34, has_next);
                STEP_SH4(w3, k0 + 31, k0 + 35, has_next);
                REDUCE_M4_SPLIT(bs_prev, bg0, bg1, bg2, bg3, bu0, bu1, bu2, bu3);
            }
#undef STEP_SH4

            int5 oc = {n0 >> 1, t0, 0, 0, 0};
            v_bf16_st_tnsr(oc, act, clamped_swiglu_v(acc_buf[0][0], acc_buf[0][1], acc_buf[0][2], acc_buf[0][3], limit));
            oc[1] = t1;
            v_bf16_st_tnsr(oc, act, clamped_swiglu_v(acc_buf[1][0], acc_buf[1][1], acc_buf[1][2], acc_buf[1][3], limit));
            oc[1] = t2;
            v_bf16_st_tnsr(oc, act, clamped_swiglu_v(acc_buf[2][0], acc_buf[2][1], acc_buf[2][2], acc_buf[2][3], limit));
            if (m_cnt >= 4) {
                oc[1] = t3;
                v_bf16_st_tnsr(oc, act, clamped_swiglu_v(acc_buf[3][0], acc_buf[3][1], acc_buf[3][2], acc_buf[3][3], limit));
            }
        } else {
            const int t1 = (m_cnt >= 2) ? (t0 + 1) : t0;
            float128 g0 = {0}, u0 = {0}, g1 = {0}, u1 = {0};
            int5 xc0 = {0, t0, 0, 0, 0}, xc1 = {0, t1, 0, 0, 0};

            wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#define STEP_SH2(WW, K_CUR, K_NEXT, DO_W) do { \
                const bfloat128_pair_t p_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&(WW))); \
                if (DO_W) { wc[1] = (K_NEXT); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                xc0[0] = (K_CUR); const bfloat128 xv0_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc0, x)); \
                xc1[0] = (K_CUR); const bfloat128 xv1_ = v_bf16_ld_g((__global__ bf16*)gen_addr(xc1, x)); \
                bg0 = v_bf16_mac_acc32_b(p_.v1, xv0_, bg0, 0); bu0 = v_bf16_mac_acc32_b(p_.v2, xv0_, bu0, 0); \
                bg1 = v_bf16_mac_acc32_b(p_.v1, xv1_, bg1, 0); bu1 = v_bf16_mac_acc32_b(p_.v2, xv1_, bu1, 0); \
            } while (0)

#pragma loop_unroll(1)
            for (int kb = 0; kb < NB; ++kb) {
                const int k0 = kb << 5;
                const int has_next = (kb + 1 < NB);
                float128 bg0 = {0}, bu0 = {0}, bg1 = {0}, bu1 = {0};
#pragma loop_unroll(1)
                for (int sub = 0; sub < 7; ++sub) {
                    const int ks = k0 + (sub << 2);
                    STEP_SH2(w0, ks,     ks + 4, 1);
                    STEP_SH2(w1, ks + 1, ks + 5, 1);
                    STEP_SH2(w2, ks + 2, ks + 6, 1);
                    STEP_SH2(w3, ks + 3, ks + 7, 1);
                }
                const uchar256 bs_prev = bs_cur;
                if (has_next) {
                    bc[1] = kb + 1;
                    bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                }
                STEP_SH2(w0, k0 + 28, k0 + 32, has_next);
                STEP_SH2(w1, k0 + 29, k0 + 33, has_next);
                STEP_SH2(w2, k0 + 30, k0 + 34, has_next);
                STEP_SH2(w3, k0 + 31, k0 + 35, has_next);
                REDUCE_M2_SPLIT(bs_prev, g0, g1, u0, u1, bg0, bg1, bu0, bu1);
            }
#undef STEP_SH2

            int5 oc = {n0 >> 1, t0, 0, 0, 0};
            v_bf16_st_tnsr(oc, act, clamped_swiglu_v(g0.v1, g0.v2, u0.v1, u0.v2, limit));
            if (m_cnt >= 2) {
                oc[1] = t1;
                v_bf16_st_tnsr(oc, act, clamped_swiglu_v(g1.v1, g1.v2, u1.v1, u1.v2, limit));
            }
        }
    }
}
