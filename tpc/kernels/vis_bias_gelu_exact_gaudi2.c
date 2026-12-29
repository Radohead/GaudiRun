// SPDX-License-Identifier: Apache-2.0
// Generic ViT fused bias-add + exact erf GELU (Abramowitz & Stegun 7.1.26, max err ~1.5e-7).
// Table-free: 0 LOOKUP, 0 CALC_FP_SPECIAL, 0 st_g, 0 VLM spill.
// Tensors (dim 0 fastest): in_x bf16 [dim, M], bias bf16 [dim], out_x bf16 [dim, M].
// Index space: [dim / 128, M], split_dim=1, tpcs=24.
#include "m5_math_gaudi2.h"

static inline float64 vis_gelu_exact_f32(float64 x)
{
    const float k_inv_sqrt2 = 0.7071067811865475f;
    const float k_p = 0.3275911f;
    const float k_a1 = 0.254829592f;
    const float k_a2 = -0.284496736f;
    const float k_a3 = 1.421413741f;
    const float k_a4 = -1.453152027f;
    const float k_a5 = 1.061405429f;

    const float64 z = v_f32_abs_b(x) * k_inv_sqrt2;
    const float64 t = g2m_recip(1.0f + k_p * z);
    float64 poly = k_a5;
    poly = v_f32_mac_b(poly, t, k_a4);
    poly = v_f32_mac_b(poly, t, k_a3);
    poly = v_f32_mac_b(poly, t, k_a2);
    poly = v_f32_mac_b(poly, t, k_a1);
    poly = poly * t;
    const float64 tail = poly * g2m_exp(-z * z);
    const float64 pos_w = 1.0f - 0.5f * tail;
    const float64 neg_w = 0.5f * tail;
    // Cancellation-free sign branch: for negative x, 0.5*erfc(|x|/sqrt(2)) stays full precision.
    return x * v_f32_sel_less_f32_b(x, 0.0f, neg_w, pos_w);
}

void main(tensor in_x, tensor bias, tensor out_x)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int t = start[1]; t < end[1]; ++t) {
        for (int blk = start[0]; blk < end[0]; ++blk) {
            const int d = blk << 7;
            int5 c = {d, t, 0, 0, 0};
            int5 bc = {d, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, in_x, SW_L0CS));
            const float64_pair_t bf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc, bias, SW_L0CS));
            float64_pair_t op;
            op.v1 = vis_gelu_exact_f32(xf.v1 + bf.v1);
            op.v2 = vis_gelu_exact_f32(xf.v2 + bf.v2);
            v_bf16_st_tnsr(c, out_x, v_convert_f32_to_bf16_all_b(op));
        }
    }
}
