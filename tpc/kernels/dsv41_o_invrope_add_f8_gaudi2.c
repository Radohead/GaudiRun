// DSV4.1f Fused Split-PV Sum (O_cmp + O_win) + Inverse RoPE + Grouped Transpose + Dynamic FP8_143 Quantizer (0 spills!).
// Reads both SRAM PV outputs o_cmp & o_win [512, 64, W], accumulates in F32, applies exact Inverse RoPE on [384..511]
// into 8 KiB VLM og_buf[32], tracks group amax across 8 heads (4096 dims), and writes act_f8[4096, hm*T_tot, 8] +
// x_scale[0, t_off + t, grp]. Eliminates BOTH sc_.o_grp HBM write/read (192 MiB/L!) AND standalone bf16_to_f8_dyn!
//
// Tensors (TPC dim 0 fastest):
//   o_cmp   bf16 [512, 64, W]            (SRAM sparse compressed PV output)
//   o_win   bf16 [512, 64, W]            (SRAM shared window PV output)
//   cos_tab f32  [64, max_pos]
//   sin_tab f32  [64, max_pos]
//   pos_buf i32  [W or 1]                (per-token pos for current wave)
//   act_f8  u8   [4096, hm * T_tot, 8]   (natural FP8_143 grouped by 8 heads for wo_a MME)
//   x_scale f32  [64, T_tot, 8]          (scalar F32 scale at lane 0 of (t_off + t, grp))
//   7: o_scale f32  [4, 16, W] or [1, 1, 1] (optional per-head scale for V1-1 FP8 PV; dim0 == 1 => scale 1.0)
// Index space: [8 * W]. Params: T_tot, t_off (wave token offset), hilo_mode (0=dyn, 1=Hi+Lo).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 og_buf[32];

void main(tensor o_cmp, tensor o_win, tensor cos_tab, tensor sin_tab, tensor pos_buf,
          tensor act_f8, tensor x_scale, tensor o_scale, int T_tot, int t_off, int hilo_mode)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int G = get_dim_size(act_f8, 2);
    const int multi_pos = (get_dim_size(pos_buf, 0) > 1);
    const int use_osc = (get_dim_size(o_scale, 0) >= 4);
    int5 p0c = {0, 0, 0, 0, 0};
    const int base_pos = multi_pos ? 0 : s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));

    int cached_t = -1;
    float64 c = (float64)1.0f;
    float64 s = (float64)0.0f;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = (G == 8) ? (pp >> 3) : (pp >> 1);
        const int grp = (G == 8) ? (pp & 7) : (pp & 1);

        if (t != cached_t) {
            cached_t = t;
            int pos;
            if (multi_pos) {
                int5 pc = {t, 0, 0, 0, 0};
                pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            } else {
                pos = base_pos + t;
            }
            G2M_LOAD_ROPE_CS(cos_tab, sin_tab, pos, c, s);
        }

        float64 vmax0 = 0.0f, vmax1 = 0.0f;
#pragma loop_unroll(1)
        for (int h_in = 0; h_in < 8; ++h_in) {
            const int h = (grp << 3) + h_in;
            const int b = h_in << 2;
            float rh = 1.0f;
            if (use_osc) {
                int5 osc = {h & 3, h >> 2, t, 0, 0};
                rh = s_f32_ld_g((__global__ float*)gen_addr(osc, o_scale));
            }
            int5 ic0 = {0, h, t, 0, 0}, ic1 = {128, h, t, 0, 0}, ic2 = {256, h, t, 0, 0}, ic3 = {384, h, t, 0, 0};
            {
                const bfloat128 bc0 = v_bf16_ld_tnsr_b(ic0, o_cmp, SW_L0CS);
                const bfloat128 bw0 = v_bf16_ld_tnsr_b(ic0, o_win, SW_L0CS);
                const bfloat128 bc1 = v_bf16_ld_tnsr_b(ic1, o_cmp, SW_L0CS);
                const bfloat128 bw1 = v_bf16_ld_tnsr_b(ic1, o_win, SW_L0CS);
                const float64_pair_t c0 = v_convert_bf16_to_f32_all_b(bc0);
                const float64_pair_t w0 = v_convert_bf16_to_f32_all_b(bw0);
                const float64_pair_t c1 = v_convert_bf16_to_f32_all_b(bc1);
                const float64_pair_t w1 = v_convert_bf16_to_f32_all_b(bw1);
                const float64_pair_t s0 = {(c0.v1 + w0.v1) * rh, (c0.v2 + w0.v2) * rh};
                const float64_pair_t s1 = {(c1.v1 + w1.v1) * rh, (c1.v2 + w1.v2) * rh};
                og_buf[b + 0] = v_convert_f32_to_bf16_all_b(s0);
                og_buf[b + 1] = v_convert_f32_to_bf16_all_b(s1);
                vmax0 = v_f32_max_b(vmax0, v_f32_max_b(v_f32_abs_b(s0.v1), v_f32_abs_b(s1.v1)));
                vmax1 = v_f32_max_b(vmax1, v_f32_max_b(v_f32_abs_b(s0.v2), v_f32_abs_b(s1.v2)));
            }
            {
                const bfloat128 bc2 = v_bf16_ld_tnsr_b(ic2, o_cmp, SW_L0CS);
                const bfloat128 bw2 = v_bf16_ld_tnsr_b(ic2, o_win, SW_L0CS);
                const bfloat128 bc3 = v_bf16_ld_tnsr_b(ic3, o_cmp, SW_L0CS);
                const bfloat128 bw3 = v_bf16_ld_tnsr_b(ic3, o_win, SW_L0CS);
                const float64_pair_t c2 = v_convert_bf16_to_f32_all_b(bc2);
                const float64_pair_t w2 = v_convert_bf16_to_f32_all_b(bw2);
                const float64_pair_t c3 = v_convert_bf16_to_f32_all_b(bc3);
                const float64_pair_t w3 = v_convert_bf16_to_f32_all_b(bw3);
                const float64_pair_t s2 = {(c2.v1 + w2.v1) * rh, (c2.v2 + w2.v2) * rh};
                const float64_pair_t s3 = {(c3.v1 + w3.v1) * rh, (c3.v2 + w3.v2) * rh};
                float64_pair_t rot;
                rot.v1 = v_f32_mac_b(s3.v2, s, s3.v1 * c);
                rot.v2 = v_f32_mac_b(-s3.v1, s, s3.v2 * c);
                og_buf[b + 2] = v_convert_f32_to_bf16_all_b(s2);
                og_buf[b + 3] = v_convert_f32_to_bf16_all_b(rot);
                vmax0 = v_f32_max_b(vmax0, v_f32_max_b(v_f32_abs_b(s2.v1), v_f32_abs_b(rot.v1)));
                vmax1 = v_f32_max_b(vmax1, v_f32_max_b(v_f32_abs_b(s2.v2), v_f32_abs_b(rot.v2)));
            }
        }

        const int t_dst = t_off + t;
        const float64 amax = g2m_max64(v_f32_max_b(vmax0, vmax1));
        if (hilo_mode) {
            const float64 scale_raw = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
            const float64 inv = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
            const float64 scale = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 1.0f, scale_raw);
            int5 sc = {0, t_dst, grp, 0, 0};
            v_f32_st_tnsr(sc, x_scale, scale);

            int5 oc_hi = {0, t_dst, grp, 0, 0};
            int5 oc_lo = {0, T_tot + t_dst, grp, 0, 0};
#pragma loop_unroll(2)
            for (int kb = 0; kb < 16; ++kb) {
                const int k0 = kb << 8;
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(og_buf[(kb << 1) + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(og_buf[(kb << 1) + 1]);
                const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
                oc_hi[0] = k0;
                oc_lo[0] = k0;
                v_u8_st_tnsr(oc_hi, act_f8, hl.hi);
                v_u8_st_tnsr(oc_lo, act_f8, hl.lo);
            }
        } else {
            const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);
            int5 sc = {0, t_dst, grp, 0, 0};
            v_f32_st_tnsr(sc, x_scale, ps.scale);

            int5 oc = {0, t_dst, grp, 0, 0};
#pragma loop_unroll(2)
            for (int kb = 0; kb < 16; ++kb) {
                oc[0] = kb << 8;
                const bfloat128 x0 = og_buf[(kb << 1) + 0] * ps.inv_bf16;
                const bfloat128 x1 = og_buf[(kb << 1) + 1] * ps.inv_bf16;
                v_u8_st_tnsr(oc, act_f8, g2m_bf16_pair_to_f8_143_fast_sub(x0, x1));
            }
        }
    }
}
