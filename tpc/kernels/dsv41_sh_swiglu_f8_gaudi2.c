// DSV4.1f Fused Shared Expert w13 Per-Channel + Dynamic x_scale Rescale, Clamped SwiGLU & FP8_143 Quantizer (0 spills).
// Consumes sh_y[4608, hm*T] produced by Direct FP8_143 sh13 MME, optionally recombines Hi+Lo (0.0625f),
// applies F32 c_scale * x_scale, evaluates clamped SwiGLU (limit=10.0f) in F32->BF16, then quantizes
// directly from VLM to sh_act_f8[2304, hm*T] + sh_act_scale[64, T] (Hi+Lo stacked OR 1-pass tight PoT).
//
// Tensors (TPC dim 0 fastest):
//   sh_y         bf16 [4608, hm*T]  (2 * 2304, interleaved per 256 cols: [gate 0..127 | up 128..255])
//   c_scale      f32  [4608]        (pre-interleaved [even 64, odd 64] per 128 cols from dsv41_mxfp8_deq_f8_pc)
//   x_scale      f32  [64, T]       (per-token F32 scale at lane 0 of t)
//   sh_act_f8    u8   [2304, hm*T]  (natural FP8_143: [0..T-1]=hi, and [T..2*T-1]=lo when use_hilo!=0)
//   sh_act_scale f32  [64, T]       (per-token F32 scale at lane 0 of t)
// Index space: [T]. Params: limit (10.0f), use_hilo (bit0=Hi+Lo stacked sh_y/sh_act_f8, bit1=output BF16 to sh_act_f8 skipping FP8 quantize).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 act_buf[18];  // 2304 BF16 elements = 18 * 128 (4.5 KiB)

void main(tensor sh_y, tensor c_scale, tensor x_scale, tensor sh_act_f8, tensor sh_act_scale,
          float limit, int use_hilo)
{
    const int hilo = use_hilo & 1;
    const int out_bf16 = (use_hilo >> 1) & 1;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T_dim = get_dim_size(sh_y, 1);
    const int T = hilo ? (T_dim >> 1) : T_dim;
    const int NG = get_dim_size(sh_y, 0) >> 8;  // 18 (DP4) or 6 (TP4)
    const int NK = NG >> 1;                     // 9 (DP4) or 3 (TP4)

    for (int t = start[0]; t < end[0]; ++t) {
        int5 sxc = {0, t, 0, 0, 0};
        const float64 sx = v_f32_ld_tnsr_b(sxc, x_scale, SW_L0CS);

        float64 vmax0 = 0.0f, vmax1 = 0.0f;
#pragma loop_unroll(1)
        for (int g = 0; g < NG; ++g) {
            const int n0 = g << 8;
            int5 cs0 = {n0, 0, 0, 0, 0};
            int5 cs1 = {n0 + 64, 0, 0, 0, 0};
            int5 cs2 = {n0 + 128, 0, 0, 0, 0};
            int5 cs3 = {n0 + 192, 0, 0, 0, 0};
            const float64 fc0 = v_f32_ld_tnsr_b(cs0, c_scale, SW_L0CS) * sx;
            const float64 fc1 = v_f32_ld_tnsr_b(cs1, c_scale, SW_L0CS) * sx;
            const float64 fc2 = v_f32_ld_tnsr_b(cs2, c_scale, SW_L0CS) * sx;
            const float64 fc3 = v_f32_ld_tnsr_b(cs3, c_scale, SW_L0CS) * sx;

            int5 ig = {n0, t, 0, 0, 0};
            int5 iu = {n0 + 128, t, 0, 0, 0};
            float64_pair_t gf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ig, sh_y, SW_L0CS));
            float64_pair_t uf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(iu, sh_y, SW_L0CS));
            if (hilo) {
                ig[1] = T + t;
                iu[1] = T + t;
                const float64_pair_t gl = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ig, sh_y, SW_L0CS));
                const float64_pair_t ul = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(iu, sh_y, SW_L0CS));
                gf.v1 = v_f32_mac_b(gl.v1, 0.0625f, gf.v1);
                gf.v2 = v_f32_mac_b(gl.v2, 0.0625f, gf.v2);
                uf.v1 = v_f32_mac_b(ul.v1, 0.0625f, uf.v1);
                uf.v2 = v_f32_mac_b(ul.v2, 0.0625f, uf.v2);
            }
            gf.v1 *= fc0;
            gf.v2 *= fc1;
            uf.v1 *= fc2;
            uf.v2 *= fc3;

            const float64 ge = v_f32_min_b(gf.v1, limit);
            const float64 go = v_f32_min_b(gf.v2, limit);
            const float64 ue = v_f32_min_b(v_f32_max_b(uf.v1, -limit), limit);
            const float64 uo = v_f32_min_b(v_f32_max_b(uf.v2, -limit), limit);

            float64_pair_t p;
            p.v1 = (ge * g2m_sigmoid(ge)) * ue;
            p.v2 = (go * g2m_sigmoid(go)) * uo;

            const bfloat128 pb = v_convert_f32_to_bf16_all_b(p);
            act_buf[g] = pb;
            const float64_pair_t pf = v_convert_bf16_to_f32_all_b(pb);
            vmax0 = v_f32_max_b(vmax0, v_f32_abs_b(pf.v1));
            vmax1 = v_f32_max_b(vmax1, v_f32_abs_b(pf.v2));
        }

        if (out_bf16) {
            int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
            for (int g = 0; g < NG; ++g) {
                oc[0] = g << 7;
                v_bf16_st_tnsr(oc, sh_act_f8, act_buf[g]);
            }
            continue;
        }

        const float64 amax = g2m_max64(v_f32_max_b(vmax0, vmax1));
        if (hilo) {
            const float64 scale_raw = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
            const float64 inv = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
            const float64 scale = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 1.0f, scale_raw);
            int5 sc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(sc, sh_act_scale, scale);

            int5 oc_hi = {0, t, 0, 0, 0};
            int5 oc_lo = {0, T + t, 0, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < NK; ++kb) {
                const int k0 = kb << 8;
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(act_buf[(kb << 1) + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(act_buf[(kb << 1) + 1]);
                const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
                oc_hi[0] = k0;
                oc_lo[0] = k0;
                v_u8_st_tnsr(oc_hi, sh_act_f8, hl.hi);
                v_u8_st_tnsr(oc_lo, sh_act_f8, hl.lo);
            }
        } else {
            const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);
            int5 sc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(sc, sh_act_scale, ps.scale);

            int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < NK; ++kb) {
                oc[0] = kb << 8;
                const bfloat128 x0 = act_buf[(kb << 1) + 0] * ps.inv_bf16;
                const bfloat128 x1 = act_buf[(kb << 1) + 1] * ps.inv_bf16;
                v_u8_st_tnsr(oc, sh_act_f8, g2m_bf16_pair_to_f8_143_fast_sub(x0, x1));
            }
        }
    }
}
