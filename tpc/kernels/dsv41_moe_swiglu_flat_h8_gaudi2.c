// DSV4.1f 24-TPC Single-Pass Clamped SwiGLU * top_w + Native FP8_152 (H8) Cast for Paged Flat-Row MoE!
// Phase 9B W9B.1: Unlocks zero-overflow Paged Flat-Row HBM MoE on 8-card Track B (DP8xEP8, FP8_152).
// Single-pass over y_w13_flat (no c_scale, no sx, no amax, no HiLo, 0 VLM spills, 100% table-free!).
//
// Tensors (TPC dim 0 fastest):
//   0: y_w13_flat   bf16 [2F, Y13_ROWS]    (2F = 4608, 256-col interleaved [g, u] pairs)
//   1: exp_tw_flat  f32  [64, MAX_ROWS]    (256B cacheline-isolated per flat row r)
//   2: exp_meta     i32  [1024]            ([128+k]=e, [384+e]=row_off, [512+e]=y13_off, [640+e]=cnt)
//   3: act_exp_flat u8   [F, MAX_ROWS]     (F = 2304, natural FP8_152)
// Index space: [24] when (par_shift & 0x200), else [(1 << p_sh) * k_chunk].
// Params: limit (10.0f), k_off, k_chunk, par_shift (p_sh | (balanced24 << 9)).
#include "g2m_math_gaudi2.h"

#define SWIGLU_H8_PAIR(G0, U0, G1, U1, LIM, TW, O0, O1) do { \
        const float64 gc0_ = v_f32_min_b((G0), (LIM)); \
        const float64 gc1_ = v_f32_min_b((G1), (LIM)); \
        const float64 t0_ = v_f32_max_b(-v_f32_abs_b(gc0_), -87.0f) * 1.4426950408889634f; \
        const float64 t1_ = v_f32_max_b(-v_f32_abs_b(gc1_), -87.0f) * 1.4426950408889634f; \
        const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE); \
        const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
        const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0); \
        const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
        float64 p0_ = v_f32_mac_b((float64)0.0013333558f, f0_, 0.0096181291f); \
        float64 p1_ = v_f32_mac_b((float64)0.0013333558f, f1_, 0.0096181291f); \
        p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f); \
        p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f); \
        p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f); \
        p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f); \
        const float64 e0_ = p0_ * as_float64((n0_ + 127) << 23); \
        const float64 e1_ = p1_ * as_float64((n1_ + 127) << 23); \
        const float64 d0_ = 1.0f + e0_, d1_ = 1.0f + e1_; \
        float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_)); \
        float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_)); \
        r0_ = r0_ * v_f32_mac_b(-d0_, r0_, 2.0f); r1_ = r1_ * v_f32_mac_b(-d1_, r1_, 2.0f); \
        r0_ = r0_ * v_f32_mac_b(-d0_, r0_, 2.0f); r1_ = r1_ * v_f32_mac_b(-d1_, r1_, 2.0f); \
        r0_ = v_f32_mac_b(r0_, v_f32_mac_b(-d0_, r0_, 1.0f), r0_); \
        r1_ = v_f32_mac_b(r1_, v_f32_mac_b(-d1_, r1_, 1.0f), r1_); \
        const float64 s0_ = v_f32_sel_less_f32_b(gc0_, 0.0f, e0_ * r0_, r0_); \
        const float64 s1_ = v_f32_sel_less_f32_b(gc1_, 0.0f, e1_ * r1_, r1_); \
        const float64 nlim_ = -(LIM); \
        const float64 uct0_ = v_f32_min_b(v_f32_max_b((U0), nlim_), (LIM)) * (TW); \
        const float64 uct1_ = v_f32_min_b(v_f32_max_b((U1), nlim_), (LIM)) * (TW); \
        (O0) = (gc0_ * s0_) * uct0_; \
        (O1) = (gc1_ * s1_) * uct1_; \
    } while (0)

void main(tensor y_w13_flat, tensor exp_tw_flat, tensor exp_meta, tensor act_exp_flat,
          float limit, int k_off, int k_chunk, int par_shift)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int F = get_dim_size(act_exp_flat, 0);
    const int NB = (F + 255) >> 8;  // 9 for 2304
    const int balanced24 = (par_shift >> 9) & 1;
    const int p_sh_raw = par_shift & 0xff;
    const int p_sh = (p_sh_raw > 0) ? p_sh_raw : 0;
    const int p_step = balanced24 ? 24 : (1 << p_sh);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int par = balanced24 ? pp : (pp / k_chunk);
        const int k_beg = balanced24 ? 0 : (pp - par * k_chunk);
        const int k_end = balanced24 ? k_chunk : (k_beg + 1);
        int phase = par;

        for (int k = k_beg; k < k_end; ++k) {
            const int meta_k = k_off + k;
            int5 mc0 = {128 + meta_k, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(mc0, exp_meta));
            if (e < 0) continue;

            int5 mc2 = {640 + e, 0, 0, 0, 0};
            int5 mc3 = {384 + e, 0, 0, 0, 0};
            int5 mc4 = {512 + e, 0, 0, 0, 0};
            const int cnt = s_i32_ld_g((__global__ int*)gen_addr(mc2, exp_meta));
            const int row_base = s_i32_ld_g((__global__ int*)gen_addr(mc3, exp_meta));
            const int y13_base = s_i32_ld_g((__global__ int*)gen_addr(mc4, exp_meta));
            const int m0 = balanced24 ? phase : par;
            if (balanced24 && cnt > 0 && row_base >= 0) {
                phase -= (cnt % 24);
                if (phase < 0) phase += 24;
            }
            if (cnt <= m0 || row_base < 0) continue;

#pragma loop_unroll(1)
            for (int m = m0; m < cnt; m += p_step) {
                const int r = row_base + m;
                const int ry = y13_base + m;
                int5 rc = {0, r, 0, 0, 0};
                const float64 tw = v_f32_ld_tnsr_b(rc, exp_tw_flat, SW_L0CS);
                int5 ic = {0, ry, 0, 0, 0};
                int5 oc = {0, r, 0, 0, 0};
                bfloat128 lo_bf = (bfloat128)0;

#pragma loop_unroll(1)
                for (int b2 = 0; b2 < (NB << 1); ++b2) {
                    const int in0 = b2 << 8;
                    ic[0] = in0;       const bfloat128 y0 = v_bf16_ld_tnsr_b(ic, y_w13_flat, SW_L0CS);
                    ic[0] = in0 + 128; const bfloat128 y1 = v_bf16_ld_tnsr_b(ic, y_w13_flat, SW_L0CS);
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(y0);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(y1);
                    float64 o0, o1;
                    SWIGLU_H8_PAIR(f0.v1, f0.v2, f1.v1, f1.v2, limit, tw, o0, o1);
                    const bfloat128 cur_bf = g2m_f32_pair_to_bf16_fast(o0, o1);
                    if ((b2 & 1) == 0) {
                        lo_bf = cur_bf;
                    } else {
                        oc[0] = (b2 >> 1) << 8;
                        v_u8_st_tnsr(oc, act_exp_flat, g2m_bf16_pair_to_h8_fast(lo_bf, cur_bf));
                    }
                }
            }
        }
    }
}
