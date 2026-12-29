// DSV4.1f Fused Final hc_pre + RMSNorm + Single-Rounding Dynamic FP8_143 Quantizer (finite_max + E=15 safe + L2 error stats).
// Computes exact BF16 h_norm[5120, T] (for Stage 2 BF16 rescore), natural FP8_143 h_norm_f8[5120, T],
// x_scale[0, t] = scale, x_scale[1, t] = ||x_hat_t||_2, and x_scale[2, t] = ||x_t - x_hat_t||_2 (1e30f if non-finite!).
//
// Tensors (TPC dim 0 fastest):
//   h         bf16 [5120, 4, T]
//   pre_mix   f32  [4, T]
//   norm_w    bf16 [5120]
//   h_norm    bf16 [5120, T]
//   h_norm_f8 u8   [5120, T]
//   x_scale   f32  [64, T]       (lane 0 = scale, lane 1 = ||x_hat||_2, lane 2 = ||x - x_hat||_2)
// Index space: [T]. Params: eps (1e-20f).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 fn_buf[40];

void main(tensor h, tensor pre_mix, tensor norm_w, tensor h_norm, tensor h_norm_f8, tensor x_scale, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(h, 0);  // 5120
    const int NT = D >> 7;             // 40
    const int NK = D >> 8;             // 20
    const float inv_d = g2m_srecip((float)D);
    const int64 lane_id = (int64)read_lane_id_4b_b();

    for (int t = start[0]; t < end[0]; ++t) {
        int5 pic = {0, t, 0, 0, 0};
        const float p0 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix)); pic[0] = 1;
        const float p1 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix)); pic[0] = 2;
        const float p2 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix)); pic[0] = 3;
        const float p3 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_mix));

        const int NT_CH = NT >> 2;
        float64 ss_tot = 0.0f;
#pragma loop_unroll(1)
        for (int ch = 0; ch < 4; ++ch) {
            const int tile_beg = ch * NT_CH;
            const int tile_end = tile_beg + NT_CH;
            float64 ss0 = 0.0f, ss1 = 0.0f;
#pragma loop_unroll(1)
            for (int tile = tile_beg; tile < tile_end; ++tile) {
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
            ss_tot = ss_tot + (ss0 + ss1);
        }
        const float64 r = g2m_rsqrt(g2m_sum64(ss_tot) * inv_d + eps);

        float64 vmax0 = 0.0f, vmax1 = 0.0f;
        uint64 bad_bits = 0u;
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
            bad_bits |= v_u32_sel_geq_u32_b(as_uint64(yf.v1) & 0x7fffffffu, 0x7f800000u, 1u, 0u);
            bad_bits |= v_u32_sel_geq_u32_b(as_uint64(yf.v2) & 0x7fffffffu, 0x7f800000u, 1u, 0u);
            vmax0 = g2m_finite_max_f32(vmax0, yf.v1);
            vmax1 = g2m_finite_max_f32(vmax1, yf.v2);
        }

        const float64 amax = g2m_max64(v_f32_max_b(vmax0, vmax1));
        const g2m_f32_scale_t ps = g2m_exact_scale_f32_from_amax(amax);
        const int64 any_bad = g2m_sum64_i32(*((const int64*)&bad_bits));

        float64 xh_sq0 = 0.0f, xh_sq1 = 0.0f;
        float64 xe_sq0 = 0.0f, xe_sq1 = 0.0f;
        int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
        for (int kb = 0; kb < NK; ++kb) {
            oc[0] = kb << 8;
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(fn_buf[(kb << 1) + 0]);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(fn_buf[(kb << 1) + 1]);
            const float64 s0e = g2m_f32_clamp_f8_143_safe(f0.v1 * ps.inv);
            const float64 s0o = g2m_f32_clamp_f8_143_safe(f0.v2 * ps.inv);
            const float64 s1e = g2m_f32_clamp_f8_143_safe(f1.v1 * ps.inv);
            const float64 s1o = g2m_f32_clamp_f8_143_safe(f1.v2 * ps.inv);
            minifloat256 sp0 = v_convert_f32_to_f8_b(s0e, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0);
            sp0 = v_convert_f32_to_f8_b(s0o, 2, SW_RHNE | SW_CLIP_FP, sp0);
            minifloat256 sp1 = v_convert_f32_to_f8_b(s1e, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0);
            sp1 = v_convert_f32_to_f8_b(s1o, 2, SW_RHNE | SW_CLIP_FP, sp1);
            // Compute exact quantized FP8 values (even bytes of sp0/sp1, 0 shuffles) for BoundedW8A8 L2 bound.
            const float64_pair_t q0 = v_convert_bf16_to_f32_all_b(v_convert_f8_to_bf16_all_b(sp0).v1);
            const float64_pair_t q1 = v_convert_bf16_to_f32_all_b(v_convert_f8_to_bf16_all_b(sp1).v1);
            const float64 d0e = f0.v1 - q0.v1 * ps.scale;
            const float64 d0o = f0.v2 - q0.v2 * ps.scale;
            const float64 d1e = f1.v1 - q1.v1 * ps.scale;
            const float64 d1o = f1.v2 - q1.v2 * ps.scale;
            xh_sq0 = v_f32_mac_b(q0.v1, q0.v1, v_f32_mac_b(q1.v1, q1.v1, xh_sq0));
            xh_sq1 = v_f32_mac_b(q0.v2, q0.v2, v_f32_mac_b(q1.v2, q1.v2, xh_sq1));
            xe_sq0 = v_f32_mac_b(d0e, d0e, v_f32_mac_b(d1e, d1e, xe_sq0));
            xe_sq1 = v_f32_mac_b(d0o, d0o, v_f32_mac_b(d1o, d1o, xe_sq1));

            const uchar256 u0 = *((const uchar256*)&sp0);
            const uchar256 u1 = *((const uchar256*)&sp1);
            uchar256 pk0 = v_u8_pack_b(u0, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
            uchar256 pk1 = v_u8_pack_b(u1, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
            pk0 = v_u8_pack_b(u0, SW_GROUP_1 | SW_STRIDE_2, pk0);
            pk1 = v_u8_pack_b(u1, SW_GROUP_1 | SW_STRIDE_2, pk1);
            uchar256 p0 = v_u8_mov_dual_group_pack_b(pk0, SW_PACK21, (uchar256)0);
            const uchar256 p1 = v_u8_mov_dual_group_pack_b(pk1, SW_PACK21, (uchar256)0);
            p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
            p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
            v_u8_st_tnsr(oc, h_norm_f8, g2m_f8_143_sanitize_e15(p0));
        }
        const float64 x_hat_l2 = g2m_sqrt(g2m_sum64(xh_sq0 + xh_sq1)) * ps.scale;
        const float64 x_err_raw = g2m_sqrt(g2m_sum64(xe_sq0 + xe_sq1));
        const float64 x_err_l2 = v_f32_sel_neq_i32_b(any_bad, 0, 1.0e30f, x_err_raw);
        float64 sc_out = ps.scale;
        sc_out = v_f32_sel_eq_i32_b(lane_id, 1, x_hat_l2, sc_out);
        sc_out = v_f32_sel_eq_i32_b(lane_id, 2, x_err_l2, sc_out);
        int5 sc = {0, t, 0, 0, 0};
        v_f32_st_tnsr(sc, x_scale, sc_out);
    }
}
