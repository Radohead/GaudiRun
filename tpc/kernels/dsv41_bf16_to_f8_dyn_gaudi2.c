// DSV4.1f 24-TPC Per-Token Dynamic BF16 -> Natural FP8_143 Quantizer (single-rounding, finite_max, 0 LOOKUP, 0 VLM spills).
// Computes exact F32 scale s_t <= 239/amax per row t, stores f32 scale to x_scale[0, t],
// multiplies x_in * inv in F32 and single-rounds directly via v_convert_f32_to_f8_b with E=15 poison sanitization.
// Supports strided packet output x_out (e.g. 5376 B stride with scale tucked inside metadata tail!).
//
// Tensors (TPC dim 0 fastest):
//   x_in    bf16 [K, T, G]  (K multiple of 256, G=1 for 2D or G>1 for grouped e.g. wo_a)
//   x_out   u8   [K, T, G]  (natural FP8_143, supports custom row stride)
//   x_scale f32  [S, T, G]  (writes scalar F32 scale at lane 0 of (t, gr))
// Index space: [T * G].
#include "g2m_math_gaudi2.h"

void main(tensor x_in, tensor x_out, tensor x_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K = get_dim_size(x_in, 0);
    const int T = get_dim_size(x_in, 1);
    const int G = get_dim_size(x_in, 2);
    const int NT = K >> 7;
    const int NK = K >> 8;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int gr = (G > 1) ? (pp / T) : 0;
        const int t = (G > 1) ? (pp - gr * T) : pp;
        float64 vmax0 = 0.0f;
        float64 vmax1 = 0.0f;
        int5 c0 = {0, t, gr, 0, 0};
#pragma loop_unroll(1)
        for (int tile = 0; tile < NT; ++tile) {
            c0[0] = tile << 7;
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, x_in, SW_L0CS));
            vmax0 = g2m_finite_max_f32(vmax0, xf.v1);
            vmax1 = g2m_finite_max_f32(vmax1, xf.v2);
        }
        const float64 amax = g2m_max64(v_f32_max_b(vmax0, vmax1));
        const g2m_f32_scale_t ps = g2m_exact_scale_f32_from_amax(amax);

        int5 sc = {0, t, gr, 0, 0};
        v_f32_st_tnsr(sc, x_scale, ps.scale);

        int5 c1 = {128, t, gr, 0, 0};
#pragma loop_unroll(1)
        for (int kb = 0; kb < NK; ++kb) {
            const int k0 = kb << 8;
            c0[0] = k0;
            c1[0] = k0 + 128;
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c0, x_in, SW_L0CS));
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c1, x_in, SW_L0CS));
            v_u8_st_tnsr(c0, x_out, g2m_f32_quad_to_f8_143_sub_safe(
                f0.v1 * ps.inv, f0.v2 * ps.inv, f1.v1 * ps.inv, f1.v2 * ps.inv));
        }
    }
}
