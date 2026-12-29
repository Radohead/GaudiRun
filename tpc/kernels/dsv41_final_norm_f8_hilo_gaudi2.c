// DSV4.1f Fused hc_pre + RMSNorm + Dynamic BF16->FP8_143 Quantizer (Hi+Lo Stacked OR 1-Pass Exact PoT, 0 spills!).
// Computes exact BF16 h_norm[5120, T] (for comp.wkv/wgate, idx.wproj, etc.) PLUS natural FP8_143
// h_norm_f8[5120, hm*T] + per-token scale x_scale[64, T] directly from fn_buf[40] held in VLM!
//
// Tensors (TPC dim 0 fastest):
//   h         bf16 [5120, 4, T]
//   pre_mix   f32  [4, T]
//   norm_w    bf16 [5120]
//   h_norm    bf16 [5120, T]
//   h_norm_f8 u8   [5120, hm * T]   ([0..T-1]=hi, [T..2*T-1]=lo when hilo_mode != 0)
//   x_scale   f32  [64, T]
// Index space: [T]. Params: eps (1e-20f), hilo_mode (0=1-pass exact PoT, 1=Hi+Lo stacked).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 fn_buf[40];

void main(tensor h, tensor pre_mix, tensor norm_w, tensor h_norm, tensor h_norm_f8, tensor x_scale,
          float eps, int hilo_mode)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(h, 0);        // 5120
    const int T = get_dim_size(h_norm, 1);
    const int NT = D >> 7;                   // 40
    const int NK = D >> 8;                   // 20
    const float inv_d = g2m_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
        int5 pic = {0, t, 0, 0, 0};
        const float p0 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix)); pic[0] = 1;
        const float p1 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix)); pic[0] = 2;
        const float p2 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix)); pic[0] = 3;
        const float p3 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix));

        float64 ss0 = 0.0f, ss1 = 0.0f;
#pragma loop_unroll(1)
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 hc = {d0, 0, t, 0, 0};
            const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS)); hc[1] = 1;
            const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS)); hc[1] = 2;
            const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS)); hc[1] = 3;
            const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS));
            float64_pair_t s;
            s.v1 = v_f32_mac_b(h3.v1, p3, v_f32_mac_b(h2.v1, p2, v_f32_mac_b(h1.v1, p1, h0.v1 * p0)));
            s.v2 = v_f32_mac_b(h3.v2, p3, v_f32_mac_b(h2.v2, p2, v_f32_mac_b(h1.v2, p1, h0.v2 * p0)));
            const bfloat128 xb = v_convert_f32_to_bf16_all_b(s);
            fn_buf[tile] = xb;
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
            ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
            ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
        }
        const float64 r = g2m_rsqrt(g2m_sum64(ss0 + ss1) * inv_d + eps);

        float64 vmax0 = 0.0f, vmax1 = 0.0f;
#pragma loop_unroll(1)
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 xc = {d0, t, 0, 0, 0};
            int5 wc = {d0, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(fn_buf[tile]);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
            float64_pair_t y;
            y.v1 = (xf.v1 * r) * wf.v1;
            y.v2 = (xf.v2 * r) * wf.v2;
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(y);
            v_bf16_st_tnsr(xc, h_norm, yb);
            fn_buf[tile] = yb;
            const float64_pair_t yf = v_convert_bf16_to_f32_all_b(yb);
            vmax0 = g2m_finite_max_f32(vmax0, yf.v1);
            vmax1 = g2m_finite_max_f32(vmax1, yf.v2);
        }

        const float64 amax = g2m_max64(v_f32_max_b(vmax0, vmax1));
        if (hilo_mode) {
            const float64 scale_raw = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
            const float64 inv = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
            const float64 scale = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 1.0f, scale_raw);
            int5 sc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(sc, x_scale, scale);

            int5 oc_hi = {0, t, 0, 0, 0};
            int5 oc_lo = {0, T + t, 0, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < NK; ++kb) {
                const int k0 = kb << 8;
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(fn_buf[(kb << 1) + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(fn_buf[(kb << 1) + 1]);
                const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
                oc_hi[0] = k0;
                oc_lo[0] = k0;
                v_u8_st_tnsr(oc_hi, h_norm_f8, g2m_f8_143_sanitize_e15(hl.hi));
                v_u8_st_tnsr(oc_lo, h_norm_f8, g2m_f8_143_sanitize_e15(hl.lo));
            }
        } else {
            const g2m_f32_scale_t ps = g2m_exact_scale_f32_from_amax(amax);
            int5 sc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(sc, x_scale, ps.scale);

            int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < NK; ++kb) {
                oc[0] = kb << 8;
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(fn_buf[(kb << 1) + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(fn_buf[(kb << 1) + 1]);
                v_u8_st_tnsr(oc, h_norm_f8, g2m_f32_quad_to_f8_143_sub_safe(
                    f0.v1 * ps.inv, f0.v2 * ps.inv, f1.v1 * ps.inv, f1.v2 * ps.inv));
            }
        }
    }
}
