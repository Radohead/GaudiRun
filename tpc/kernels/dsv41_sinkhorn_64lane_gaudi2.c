// SPDX-License-Identifier: Apache-2.0
// Direct-engine-safe 64-lane zero-shuffle, 16-VRF-resident Sinkhorn-Knopp kernel (0 LUT, 0/0 VLM spill).
// Keeps all 16 float64 matrix entries live in VRF (m00..m33) and uses exact single-rounding FMA 4-iter NR
// reciprocal (v_f32_mac_b(x, r, 1.0f, SW_NEG), <= 0.5 ULP bit-exact to g2m_recip, zero -x VRF reg).
//
// Tensors (TPC dim 0 fastest):
//   cin  f32 [N, 16]  (matrix entry i*4 + j at dim1, N matrices along dim0; already softmaxed + hc_eps)
//   cout f32 [N, 16]  (in-place safe: all 16 entries loaded into VRF before any store)
// Index space dim 0: 64-matrix chunks (ceil(N / 64)).
// Params: iters (20), eps (1e-6f).
#include "g2m_math_gaudi2.h"

static inline float64 sk64_recip_exact(float64 x) {
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(x));
    r = r * (2.0f - x * r);
    r = r * (2.0f - x * r);
    r = v_f32_mac_b(r, v_f32_mac_b(x, r, 1.0f, SW_NEG), r);
    r = v_f32_mac_b(r, v_f32_mac_b(x, r, 1.0f, SW_NEG), r);
    return r;
}

void main(tensor cin, tensor cout, int iters, float eps)
{
    const int5 s = get_index_space_offset();
    const int5 e = s + get_index_space_size();

    for (int d = s[0]; d < e[0]; ++d) {
        const int x = d << 6;
        float64 m00 = v_f32_ld_tnsr_b((int5){x,  0, 0, 0, 0}, cin, SW_L0CS);
        float64 m01 = v_f32_ld_tnsr_b((int5){x,  1, 0, 0, 0}, cin, SW_L0CS);
        float64 m02 = v_f32_ld_tnsr_b((int5){x,  2, 0, 0, 0}, cin, SW_L0CS);
        float64 m03 = v_f32_ld_tnsr_b((int5){x,  3, 0, 0, 0}, cin, SW_L0CS);
        float64 m10 = v_f32_ld_tnsr_b((int5){x,  4, 0, 0, 0}, cin, SW_L0CS);
        float64 m11 = v_f32_ld_tnsr_b((int5){x,  5, 0, 0, 0}, cin, SW_L0CS);
        float64 m12 = v_f32_ld_tnsr_b((int5){x,  6, 0, 0, 0}, cin, SW_L0CS);
        float64 m13 = v_f32_ld_tnsr_b((int5){x,  7, 0, 0, 0}, cin, SW_L0CS);
        float64 m20 = v_f32_ld_tnsr_b((int5){x,  8, 0, 0, 0}, cin, SW_L0CS);
        float64 m21 = v_f32_ld_tnsr_b((int5){x,  9, 0, 0, 0}, cin, SW_L0CS);
        float64 m22 = v_f32_ld_tnsr_b((int5){x, 10, 0, 0, 0}, cin, SW_L0CS);
        float64 m23 = v_f32_ld_tnsr_b((int5){x, 11, 0, 0, 0}, cin, SW_L0CS);
        float64 m30 = v_f32_ld_tnsr_b((int5){x, 12, 0, 0, 0}, cin, SW_L0CS);
        float64 m31 = v_f32_ld_tnsr_b((int5){x, 13, 0, 0, 0}, cin, SW_L0CS);
        float64 m32 = v_f32_ld_tnsr_b((int5){x, 14, 0, 0, 0}, cin, SW_L0CS);
        float64 m33 = v_f32_ld_tnsr_b((int5){x, 15, 0, 0, 0}, cin, SW_L0CS);

        {
            const float64 r0 = sk64_recip_exact(((m00 + m10) + (m20 + m30)) + eps);
            m00 *= r0; m10 *= r0; m20 *= r0; m30 *= r0;
            const float64 r1 = sk64_recip_exact(((m01 + m11) + (m21 + m31)) + eps);
            m01 *= r1; m11 *= r1; m21 *= r1; m31 *= r1;
            const float64 r2 = sk64_recip_exact(((m02 + m12) + (m22 + m32)) + eps);
            m02 *= r2; m12 *= r2; m22 *= r2; m32 *= r2;
            const float64 r3 = sk64_recip_exact(((m03 + m13) + (m23 + m33)) + eps);
            m03 *= r3; m13 *= r3; m23 *= r3; m33 *= r3;
        }

        #pragma loop_unroll(1)
        for (int it = 1; it < iters; ++it) {
            {
                const float64 r0 = sk64_recip_exact(((m00 + m01) + (m02 + m03)) + eps);
                m00 *= r0; m01 *= r0; m02 *= r0; m03 *= r0;
                const float64 r1 = sk64_recip_exact(((m10 + m11) + (m12 + m13)) + eps);
                m10 *= r1; m11 *= r1; m12 *= r1; m13 *= r1;
                const float64 r2 = sk64_recip_exact(((m20 + m21) + (m22 + m23)) + eps);
                m20 *= r2; m21 *= r2; m22 *= r2; m23 *= r2;
                const float64 r3 = sk64_recip_exact(((m30 + m31) + (m32 + m33)) + eps);
                m30 *= r3; m31 *= r3; m32 *= r3; m33 *= r3;
            }
            {
                const float64 r0 = sk64_recip_exact(((m00 + m10) + (m20 + m30)) + eps);
                m00 *= r0; m10 *= r0; m20 *= r0; m30 *= r0;
                const float64 r1 = sk64_recip_exact(((m01 + m11) + (m21 + m31)) + eps);
                m01 *= r1; m11 *= r1; m21 *= r1; m31 *= r1;
                const float64 r2 = sk64_recip_exact(((m02 + m12) + (m22 + m32)) + eps);
                m02 *= r2; m12 *= r2; m22 *= r2; m32 *= r2;
                const float64 r3 = sk64_recip_exact(((m03 + m13) + (m23 + m33)) + eps);
                m03 *= r3; m13 *= r3; m23 *= r3; m33 *= r3;
            }
        }

        v_f32_st_tnsr((int5){x,  0, 0, 0, 0}, cout, m00);
        v_f32_st_tnsr((int5){x,  1, 0, 0, 0}, cout, m01);
        v_f32_st_tnsr((int5){x,  2, 0, 0, 0}, cout, m02);
        v_f32_st_tnsr((int5){x,  3, 0, 0, 0}, cout, m03);
        v_f32_st_tnsr((int5){x,  4, 0, 0, 0}, cout, m10);
        v_f32_st_tnsr((int5){x,  5, 0, 0, 0}, cout, m11);
        v_f32_st_tnsr((int5){x,  6, 0, 0, 0}, cout, m12);
        v_f32_st_tnsr((int5){x,  7, 0, 0, 0}, cout, m13);
        v_f32_st_tnsr((int5){x,  8, 0, 0, 0}, cout, m20);
        v_f32_st_tnsr((int5){x,  9, 0, 0, 0}, cout, m21);
        v_f32_st_tnsr((int5){x, 10, 0, 0, 0}, cout, m22);
        v_f32_st_tnsr((int5){x, 11, 0, 0, 0}, cout, m23);
        v_f32_st_tnsr((int5){x, 12, 0, 0, 0}, cout, m30);
        v_f32_st_tnsr((int5){x, 13, 0, 0, 0}, cout, m31);
        v_f32_st_tnsr((int5){x, 14, 0, 0, 0}, cout, m32);
        v_f32_st_tnsr((int5){x, 15, 0, 0, 0}, cout, m33);
    }
}
