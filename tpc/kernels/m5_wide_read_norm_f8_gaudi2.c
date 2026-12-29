// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Wide-Residual Read + RMSNorm + fused FP8_143 dynamic quantizer (LUT-free, 0 st_g, 0/0 VLM spill).
// 2x-unrolled multi-accumulator Pass 1 keeps streams+norm_w (24 KiB <= 32 KiB L0D) hot for Pass 2 (1.04x-1.12x).
// Writes BF16 out_bf16 (for gdp_db) AND natural FP8_143 out_f8 + per-token out_sc (for gdp_qkvg_f8 / sh_w1_f8 / dense_w1_f8).
// Tensors (dim 0 fastest):
//   streams    bf16 [3*H=9216, T]
//   read_logit f32  [3]
//   norm_w     bf16 [H=3072]
//   out_bf16   bf16 [H=3072, T]
//   out_f8     u8   [H=3072, T]
//   out_sc     f32  [T]
// Scalar param (SRF 0): eps (float).
// Index space: [T].
#include "m5_math_gaudi2.h"

__local__ volatile int m5_wrnf8_z[1];

void main(tensor streams, tensor read_logit, tensor norm_w, tensor out_bf16, tensor out_f8, tensor out_sc, float eps)
{
    m5_wrnf8_z[0] = 0;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int H = get_dim_size(out_bf16, 0);
    const int NB = H >> 7;
    const int NB2 = H >> 8;
    const int H2 = H << 1;

    int5 lc = {0, 0, 0, 0, 0};
    const float f0 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, read_logit))));
    lc[0] = 1;
    const float f1 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, read_logit))));
    lc[0] = 2;
    const float f2 = m5_s_bf16_round(m5_s_sigmoid(s_f32_ld_g((__global__ float*)gen_addr(lc, read_logit))));
    const float inv_h = ink_srecip((float)H);

    for (int t = start[0]; t < end[0]; ++t) {
        float64 sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f, sq3 = 0.0f;
        float64 amax0 = 0.0f, amax1 = 0.0f;
        int b = 0;
        #pragma loop_unroll(1)
        for (; b + 1 < NB; b += 2) {
            const int d0 = b << 7;
            const int d1 = d0 + 128;
            const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){d0,      t, 0, 0, 0}, streams);
            const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){d0 + H,  t, 0, 0, 0}, streams);
            const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){d0 + H2, t, 0, 0, 0}, streams);
            const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){d0,      0, 0, 0, 0}, norm_w);
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){d1,      t, 0, 0, 0}, streams);
            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){d1 + H,  t, 0, 0, 0}, streams);
            const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){d1 + H2, t, 0, 0, 0}, streams);
            const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){d1,      0, 0, 0, 0}, norm_w);
            {
                const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(a0);
                const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(a1);
                const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(a2);
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(w0);
                float64_pair_t mp = {
                    v_f32_mac_b(x2.v1, f2, v_f32_mac_b(x1.v1, f1, x0.v1 * f0)),
                    v_f32_mac_b(x2.v2, f2, v_f32_mac_b(x1.v2, f1, x0.v2 * f0))
                };
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(mp));
                sq0 = v_f32_mac_b(mf.v1, mf.v1, sq0);
                sq1 = v_f32_mac_b(mf.v2, mf.v2, sq1);
                amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(mf.v1 * wf.v1), v_f32_abs_b(mf.v2 * wf.v2)));
            }
            {
                const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(b1);
                const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(b2);
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(w1);
                float64_pair_t mp = {
                    v_f32_mac_b(x2.v1, f2, v_f32_mac_b(x1.v1, f1, x0.v1 * f0)),
                    v_f32_mac_b(x2.v2, f2, v_f32_mac_b(x1.v2, f1, x0.v2 * f0))
                };
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(mp));
                sq2 = v_f32_mac_b(mf.v1, mf.v1, sq2);
                sq3 = v_f32_mac_b(mf.v2, mf.v2, sq3);
                amax1 = v_f32_max_b(amax1, v_f32_max_b(v_f32_abs_b(mf.v1 * wf.v1), v_f32_abs_b(mf.v2 * wf.v2)));
            }
        }
        for (; b < NB; ++b) {
            const int d = b << 7;
            const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d,      t, 0, 0, 0}, streams));
            const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + H,  t, 0, 0, 0}, streams));
            const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d + H2, t, 0, 0, 0}, streams));
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d,      0, 0, 0, 0}, norm_w));
            float64_pair_t mp = {
                v_f32_mac_b(x2.v1, f2, v_f32_mac_b(x1.v1, f1, x0.v1 * f0)),
                v_f32_mac_b(x2.v2, f2, v_f32_mac_b(x1.v2, f1, x0.v2 * f0))
            };
            const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(mp));
            sq0 = v_f32_mac_b(mf.v1, mf.v1, sq0);
            sq1 = v_f32_mac_b(mf.v2, mf.v2, sq1);
            amax0 = v_f32_max_b(amax0, v_f32_max_b(v_f32_abs_b(mf.v1 * wf.v1), v_f32_abs_b(mf.v2 * wf.v2)));
        }
        const float64 inv_rms = m5_rsqrt64(m5_r_sum64((sq0 + sq1) + (sq2 + sq3)) * inv_h + eps);
        const float64 amax = m5_r_max64(v_f32_max_b(amax0, amax1)) * inv_rms;
        const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);
        v_f32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, out_sc, ps.scale, 0, 0);

        #pragma loop_unroll(1)
        for (int b2 = 0; b2 < NB2 + m5_wrnf8_z[0]; ++b2) {
            const int d0 = b2 << 8;
            const int d1 = d0 + 128;
            bfloat128 o0, o1;
            {
                const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){d0,      t, 0, 0, 0}, streams, SW_L0CS);
                const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){d0 + H,  t, 0, 0, 0}, streams, SW_L0CS);
                const bfloat128 a2 = v_bf16_ld_tnsr_b((int5){d0 + H2, t, 0, 0, 0}, streams, SW_L0CS);
                const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){d0,      0, 0, 0, 0}, norm_w);
                const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(a0);
                const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(a1);
                const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(a2);
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(w0);
                float64_pair_t mp = {
                    v_f32_mac_b(x2.v1, f2, v_f32_mac_b(x1.v1, f1, x0.v1 * f0)),
                    v_f32_mac_b(x2.v2, f2, v_f32_mac_b(x1.v2, f1, x0.v2 * f0))
                };
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(mp));
                o0 = v_convert_f32_to_bf16_all_b((float64_pair_t){(mf.v1 * inv_rms) * wf.v1, (mf.v2 * inv_rms) * wf.v2});
                v_bf16_st_tnsr((int5){d0, t, 0, 0, 0}, out_bf16, o0);
            }
            m5_wrnf8_z[0] = 0;
            {
                const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){d1,      t, 0, 0, 0}, streams, SW_L0CS);
                const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){d1 + H,  t, 0, 0, 0}, streams, SW_L0CS);
                const bfloat128 b2 = v_bf16_ld_tnsr_b((int5){d1 + H2, t, 0, 0, 0}, streams, SW_L0CS);
                const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){d1,      0, 0, 0, 0}, norm_w);
                const float64_pair_t x0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t x1 = v_convert_bf16_to_f32_all_b(b1);
                const float64_pair_t x2 = v_convert_bf16_to_f32_all_b(b2);
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(w1);
                float64_pair_t mp = {
                    v_f32_mac_b(x2.v1, f2, v_f32_mac_b(x1.v1, f1, x0.v1 * f0)),
                    v_f32_mac_b(x2.v2, f2, v_f32_mac_b(x1.v2, f1, x0.v2 * f0))
                };
                const float64_pair_t mf = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(mp));
                o1 = v_convert_f32_to_bf16_all_b((float64_pair_t){(mf.v1 * inv_rms) * wf.v1, (mf.v2 * inv_rms) * wf.v2});
                v_bf16_st_tnsr((int5){d1, t, 0, 0, 0}, out_bf16, o1);
            }
            v_u8_st_tnsr((int5){d0, t, 0, 0, 0}, out_f8, g2m_bf16_pair_to_f8_143_fast_sub(o0 * ps.inv_bf16, o1 * ps.inv_bf16));
        }
    }
}
