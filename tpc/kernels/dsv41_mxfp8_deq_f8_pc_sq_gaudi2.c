// Startup 24-TPC Exact MXFP8 (256-col interleaved normalized E4M3FN + E8M0) -> Natural [N, K] Per-Channel FP8_143
// Converter with Input-Channel SmoothQuant Folding: W_eff[n, k] = W[n, k] * sq[k] (0 B SRAM code pool, startup-only!).
// Supports both:
//   sq_mode == 0: Tight Power-of-Two per-channel c_scale (zero 3-bit MXFP8 mantissa scrambling when sq[k] = 2^p_k!)
//   sq_mode == 1: Continuous F32 per-channel c_scale = (peak / 239.0f) * 2^bias_shift (for non-PoT SmoothQuant scales)
//
// Tensors (TPC dim 0 fastest):
//   w       u8   [N, K, G]      (MXFP8 E4M3FN normalized exp<=14, 256-col interleaved)
//   bs      u8   [N, K/32, G]   (OCP E8M0, 256-col interleaved)
//   out     u8   [N, K]         (natural column order [0..N-1] IEEE FP8_143, bias 7, max <= 240.0, E=15 sanitized)
//   c_scale f32  [N]            (128-col pre-interleaved [even 64, odd 64], includes 2^bias_shift)
//   sq      f32  [K_src]        (per-input-channel SmoothQuant scale s[k] > 0)
// Index space: [N / 256].
// Params: g_idx, bias_shift, n_off_blks, kb_off, valid_n_blks, valid_kb, sq_mode (0=PoT, 1=continuous).
#include "g2m_math_gaudi2.h"

static inline int64 g2m_pot_exp_240(float64 peak) {
    const int64 bits = as_int64(peak);
    const int64 exp = (bits >> 23) & 0xff;
    const int64 man = bits & 0x7fffff;
    // 240.0f = 1.875 * 2^7 = 0x43700000 (exp=134, man=0x700000)
    int64 power = exp - 134 + v_i32_sel_grt_i32_b(man, 0x700000, 1, 0);
    return v_i32_min_b(v_i32_max_b(power, -64), 64);
}

// Broadcast element h (0..31) of float64 vector v to all 64 lanes (0 s_*_ld_g, pure VPU!).
static inline float64 sq_bcast_from_v64(float64 v, int h) {
    float64 g0 = (h >= 16) ? v_f32_mov_dual_group_b(v, 0xffffffff, 1, 0, MkWr(1, 1), v) : v;
    const unsigned int sh = 0x80u | (((unsigned int)(h & 8)) << 2) | ((unsigned int)(h & 7));
    g0 = v_f32_shuffle_b(g0, (uchar256)sh, 0, g0);
    g0 = v_f32_mov_dual_group_b(g0, 0xffffffff, 0, 1, MkWr(1, 1), g0);
    g0 = v_f32_mov_dual_group_b(g0, 0xffffffff, 0, 2, MkWr(1, 1), g0);
    return v_f32_mov_dual_group_b(g0, 0xffffffff, 0, 3, MkWr(1, 1), g0);
}

void main(tensor w, tensor bs, tensor out, tensor c_scale, tensor sq,
          int g_idx, int bias_shift, int n_off_blks, int kb_off, int valid_n_blks, int valid_kb, int sq_mode)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int KB = get_dim_size(out, 1) >> 5;
    const int KB_act = (valid_kb > 0 && valid_kb < KB) ? valid_kb : KB;
    const float64 shift_mul = (float64)as_float((127 + bias_shift) << 23);
    const float64 inv_239 = (float64)(1.0f / 239.0f);

    for (int n_blk = start[0]; n_blk < end[0]; ++n_blk) {
        const int n0 = n_blk << 8;
        if (valid_n_blks > 0 && n_blk >= valid_n_blks) {
            int5 csc = {n0, 0, 0, 0, 0};
            v_f32_st_tnsr(csc, c_scale, shift_mul); csc[0] = n0 + 64;
            v_f32_st_tnsr(csc, c_scale, shift_mul); csc[0] = n0 + 128;
            v_f32_st_tnsr(csc, c_scale, shift_mul); csc[0] = n0 + 192;
            v_f32_st_tnsr(csc, c_scale, shift_mul);
            int5 oc_z = {n0, 0, 0, 0, 0};
            const uchar256 zero_u8 = (uchar256)0;
            const int K_tot = KB << 5;
#pragma loop_unroll(1)
            for (int k = 0; k < K_tot; ++k) {
                oc_z[1] = k;
                v_u8_st_tnsr(oc_z, out, zero_u8);
            }
            continue;
        }
        const int w_n0 = (n_off_blks << 8) + n0;

        float64 peak0a = 0.0f, peak0b = 0.0f;
        float64 peak1a = 0.0f, peak1b = 0.0f;
        int5 bc = {w_n0, 0, g_idx, 0, 0};
        int5 wc = {w_n0, 0, g_idx, 0, 0};

#pragma loop_unroll(1)
        for (int kb = 0; kb < KB_act; ++kb) {
            bc[1] = kb_off + kb;
            const uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            const ushort128_pair_t bs_u = v_convert_u8_to_u16_all_b(bs_cur);
            const ushort128 s0_u = bs_u.v1 << 7;
            const ushort128 s1_u = bs_u.v2 << 7;
            const float64_pair_t fs0 = v_convert_bf16_to_f32_all_b(*((const bfloat128*)&s0_u));
            const float64_pair_t fs1 = v_convert_bf16_to_f32_all_b(*((const bfloat128*)&s1_u));
            const int kbase = (kb_off + kb) << 5;
            int5 sqc = {kbase, 0, 0, 0, 0};
            const float64 sq_v = v_f32_ld_tnsr_b(sqc, sq, SW_L0CS);

            float64 fm0a = 0.0f, fm0b = 0.0f;
            float64 fm1a = 0.0f, fm1b = 0.0f;
#pragma loop_unroll(1)
            for (int h = 0; h < 32; ++h) {
                wc[1] = kbase + h;
                const uchar256 b = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                const bfloat128_pair_t p = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&b));
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(p.v1);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(p.v2);
                const float64 sq_h = v_f32_abs_b(sq_bcast_from_v64(sq_v, h));
                fm0a = v_f32_max_b(fm0a, v_f32_abs_b(f0.v1) * sq_h);
                fm0b = v_f32_max_b(fm0b, v_f32_abs_b(f0.v2) * sq_h);
                fm1a = v_f32_max_b(fm1a, v_f32_abs_b(f1.v1) * sq_h);
                fm1b = v_f32_max_b(fm1b, v_f32_abs_b(f1.v2) * sq_h);
            }

            peak0a = v_f32_max_b(peak0a, fm0a * fs0.v1);
            peak0b = v_f32_max_b(peak0b, fm0b * fs0.v2);
            peak1a = v_f32_max_b(peak1a, fm1a * fs1.v1);
            peak1b = v_f32_max_b(peak1b, fm1b * fs1.v2);
        }

        float64 inv0a, inv0b, inv1a, inv1b;
        float64 cs0a, cs0b, cs1a, cs1b;
        if (sq_mode != 0) {
            inv0a = v_f32_sel_leq_f32_b(peak0a, 1.0e-30f, 0.0f, (float64)239.0f * g2m_recip(peak0a));
            inv0b = v_f32_sel_leq_f32_b(peak0b, 1.0e-30f, 0.0f, (float64)239.0f * g2m_recip(peak0b));
            inv1a = v_f32_sel_leq_f32_b(peak1a, 1.0e-30f, 0.0f, (float64)239.0f * g2m_recip(peak1a));
            inv1b = v_f32_sel_leq_f32_b(peak1b, 1.0e-30f, 0.0f, (float64)239.0f * g2m_recip(peak1b));
            cs0a = v_f32_sel_leq_f32_b(peak0a, 1.0e-30f, shift_mul, (peak0a * inv_239) * shift_mul);
            cs0b = v_f32_sel_leq_f32_b(peak0b, 1.0e-30f, shift_mul, (peak0b * inv_239) * shift_mul);
            cs1a = v_f32_sel_leq_f32_b(peak1a, 1.0e-30f, shift_mul, (peak1a * inv_239) * shift_mul);
            cs1b = v_f32_sel_leq_f32_b(peak1b, 1.0e-30f, shift_mul, (peak1b * inv_239) * shift_mul);
        } else {
            const int64 pow0a = g2m_pot_exp_240(peak0a);
            const int64 pow0b = g2m_pot_exp_240(peak0b);
            const int64 pow1a = g2m_pot_exp_240(peak1a);
            const int64 pow1b = g2m_pot_exp_240(peak1b);
            const int64 sh_base = 127 + bias_shift;
            inv0a = v_f32_sel_leq_f32_b(peak0a, 1.0e-30f, 0.0f, as_float64((127 - pow0a) << 23));
            inv0b = v_f32_sel_leq_f32_b(peak0b, 1.0e-30f, 0.0f, as_float64((127 - pow0b) << 23));
            inv1a = v_f32_sel_leq_f32_b(peak1a, 1.0e-30f, 0.0f, as_float64((127 - pow1a) << 23));
            inv1b = v_f32_sel_leq_f32_b(peak1b, 1.0e-30f, 0.0f, as_float64((127 - pow1b) << 23));
            cs0a = v_f32_sel_leq_f32_b(peak0a, 1.0e-30f, shift_mul, as_float64((sh_base + pow0a) << 23));
            cs0b = v_f32_sel_leq_f32_b(peak0b, 1.0e-30f, shift_mul, as_float64((sh_base + pow0b) << 23));
            cs1a = v_f32_sel_leq_f32_b(peak1a, 1.0e-30f, shift_mul, as_float64((sh_base + pow1a) << 23));
            cs1b = v_f32_sel_leq_f32_b(peak1b, 1.0e-30f, shift_mul, as_float64((sh_base + pow1b) << 23));
        }

        int5 csc = {n0, 0, 0, 0, 0};
        v_f32_st_tnsr(csc, c_scale, cs0a); csc[0] = n0 + 64;
        v_f32_st_tnsr(csc, c_scale, cs0b); csc[0] = n0 + 128;
        v_f32_st_tnsr(csc, c_scale, cs1a); csc[0] = n0 + 192;
        v_f32_st_tnsr(csc, c_scale, cs1b);

        int5 oc = {n0, 0, 0, 0, 0};
#pragma loop_unroll(1)
        for (int kb = 0; kb < KB_act; ++kb) {
            bc[1] = kb_off + kb;
            const uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            const ushort128_pair_t bs_u = v_convert_u8_to_u16_all_b(bs_cur);
            const ushort128 s0_u = bs_u.v1 << 7;
            const ushort128 s1_u = bs_u.v2 << 7;
            const float64_pair_t fs0 = v_convert_bf16_to_f32_all_b(*((const bfloat128*)&s0_u));
            const float64_pair_t fs1 = v_convert_bf16_to_f32_all_b(*((const bfloat128*)&s1_u));
            const float64 r0a = fs0.v1 * inv0a;
            const float64 r0b = fs0.v2 * inv0b;
            const float64 r1a = fs1.v1 * inv1a;
            const float64 r1b = fs1.v2 * inv1b;
            const int w_kbase = (kb_off + kb) << 5;
            const int o_kbase = kb << 5;
            int5 sqc = {w_kbase, 0, 0, 0, 0};
            const float64 sq_v = v_f32_ld_tnsr_b(sqc, sq, SW_L0CS);
#pragma loop_unroll(1)
            for (int h = 0; h < 32; ++h) {
                wc[1] = w_kbase + h;
                const uchar256 b0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                const bfloat128_pair_t p0 = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&b0));
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(p0.v1);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(p0.v2);
                const float64 sq_h = sq_bcast_from_v64(sq_v, h);
                const float64 a0 = f0.v1 * (r0a * sq_h);
                const float64 a1 = f0.v2 * (r0b * sq_h);
                const float64 a2 = f1.v1 * (r1a * sq_h);
                const float64 a3 = f1.v2 * (r1b * sq_h);
                oc[1] = o_kbase + h;
                v_u8_st_tnsr(oc, out, g2m_f32_quad_to_f8_143_sub_safe(a0, a1, a2, a3));
            }
        }
        if (KB_act < KB) {
            const uchar256 zero_u8 = (uchar256)0;
#pragma loop_unroll(1)
            for (int kb = KB_act; kb < KB; ++kb) {
                const int o_kbase = kb << 5;
#pragma loop_unroll(1)
                for (int h = 0; h < 32; ++h) {
                    oc[1] = o_kbase + h;
                    v_u8_st_tnsr(oc, out, zero_u8);
                }
            }
        }
    }
}
