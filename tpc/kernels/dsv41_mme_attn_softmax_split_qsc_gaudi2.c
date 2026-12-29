// DSV4.1f V1-1 Phase A Zero-VLM-Spill (0,0) Q-Scaled Split SRAM Softmax (BF16 p_win / p_cmp for QK=FP8 + PV=BF16).
// 1-head-per-workitem (64*W grid -> 0 spills guaranteed, 100% L0-cached 3 KiB/head s_win+s_cmp!).
//
// Tensors (TPC dim 0 fastest):
//   0: s_win     f32  [256, 64, W]
//   1: s_cmp     f32  [512, 64, W]
//   2: attn_sink f32  [64]
//   3: c_idxs    i32  [512, 128]
//   4: pos_buf   i32  [1]
//   5: q_scale   f32  [4, 16, W]
//   6: p_win     bf16 [256, 64, W]
//   7: p_cmp     bf16 [512, 64, W]
// Index space: [64 * W] (t = pp >> 6, h = pp & 63).
// Params: t_base, win_size (ws | (w_min << 10)), scale (kAttnScale).
#include "g2m_math_gaudi2.h"

__local__ float loc_sink[64];
__local__ float loc_sink_l2[64];

static inline float64 exp2_one_z(float64 t) {
    const float64 tc = v_f32_max_b(t, -127.0f);
    const int64 n = v_convert_f32_to_i32_b(tc, SW_RHNE);
    const float64 f = tc - v_convert_i32_to_f32_b(n, 0);
    float64 p = v_f32_mac_b(f, 0.0013333558f, (float64)0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    return p * as_float64((n + 127) << 23);
}

void main(tensor s_win, tensor s_cmp, tensor attn_sink, tensor c_idxs, tensor pos_buf,
          tensor q_scale, tensor p_win, tensor p_cmp,
          int t_base, int win_size, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int ws = win_size & 1023;
    const int w_min = win_size >> 10;
    const float log2e = 1.4426950408889634f;
    const float scale_l2 = scale * log2e;
    const int n_win_c = get_dim_size(s_win, 0) >> 6;
    const int n_cmp_c = get_dim_size(s_cmp, 0) >> 6;
    const int H = get_dim_size(s_win, 1);

    int5 pc = {0, 0, 0, 0, 0};
    const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
#pragma loop_unroll(1)
    for (int h = 0; h < H; ++h) {
        int5 skc = {h, 0, 0, 0, 0};
        const float sk = s_f32_ld_g((__global__ float*)gen_addr(skc, attn_sink));
        loc_sink[h] = sk;
        loc_sink_l2[h] = sk * log2e;
    }

    const int64 lane0 = (int64)read_lane_id_4b_b();
    const bool64 is_l0 = v_i32_cmp_eq_b(lane0, 0);

    int cached_t = -1;
    int t_glob = 0;
    int all_cmp_valid = 0;
    int w_valid_lo = 0;
    int w_valid_hi = 0;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = (H == 64) ? (pp >> 6) : (pp >> 4);
        const int h = (H == 64) ? (pp & 63) : (pp & 15);

        if (t != cached_t) {
            cached_t = t;
            t_glob = t_base + t;
            const int pos = pos0 + t_glob;
            int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            if (my_w_lo < w_min) my_w_lo = w_min;
            w_valid_lo = my_w_lo - w_lo;
            w_valid_hi = pos - w_lo + 1;
            int5 cc511 = {511, t_glob, 0, 0, 0};
            all_cmp_valid = (s_i32_ld_g((__global__ int*)gen_addr(cc511, c_idxs)) >= 0);
        }

        int5 qsc = {h & 3, h >> 2, t, 0, 0};
        const float sq = s_f32_ld_g((__global__ float*)gen_addr(qsc, q_scale));
        const float eff_s = scale * sq;
        const float sl2 = scale_l2 * sq;
        const float64 neg = (float64)(-1.0e30f);

        float64 vm = neg;
#pragma loop_unroll(1)
        for (int c = 0; c < n_win_c; ++c) {
            const int k0 = c << 6;
            const bool64 mw = v_i32_cmp_less_vb(lane0, w_valid_hi - k0, 0, (bool64)0,
                                                v_i32_cmp_geq_b(lane0, w_valid_lo - k0), 0);
            int5 c0 = {k0, h, t, 0, 0};
            vm = v_f32_max_b(vm, v_f32_ld_tnsr_vb(c0, s_win, 0, neg, mw, 0));
        }
#pragma loop_unroll(1)
        for (int c = 0; c < n_cmp_c; ++c) {
            const int k0 = c << 6;
            int5 c0 = {k0, h, t, 0, 0};
            const float64 v = v_f32_ld_tnsr_b(c0, s_cmp);
            if (all_cmp_valid) {
                vm = v_f32_max_b(vm, v);
            } else {
                int5 cc = {k0, t_glob, 0, 0, 0};
                vm = v_f32_max_b(vm, v_f32_sel_geq_i32_b(v_i32_ld_tnsr_b(cc, c_idxs), 0, v, neg));
            }
        }
        vm = g2m_max64(vm);
        const float64 nm = v_f32_max_b(vm * eff_s, (float64)loc_sink[h]) * (-log2e);

        float64 vs = v_f32_mov_vb(exp2_one_z((float64)loc_sink_l2[h] + nm), 0, (float64)0.0f, is_l0, 0);
#pragma loop_unroll(1)
        for (int c = 0; c < n_win_c; ++c) {
            const int k0 = c << 6;
            const bool64 mw = v_i32_cmp_less_vb(lane0, w_valid_hi - k0, 0, (bool64)0,
                                                v_i32_cmp_geq_b(lane0, w_valid_lo - k0), 0);
            int5 c0 = {k0, h, t, 0, 0};
            const float64 tv = v_f32_mov_vb(v_f32_mac_b(v_f32_ld_tnsr_b(c0, s_win), sl2, nm), 0, (float64)(-127.0f), mw, 0);
            vs += exp2_one_z(tv);
        }
#pragma loop_unroll(1)
        for (int c = 0; c < n_cmp_c; ++c) {
            const int k0 = c << 6;
            int5 c0 = {k0, h, t, 0, 0};
            float64 tv = v_f32_mac_b(v_f32_ld_tnsr_b(c0, s_cmp), sl2, nm);
            if (!all_cmp_valid) {
                int5 cc = {k0, t_glob, 0, 0, 0};
                tv = v_f32_sel_geq_i32_b(v_i32_ld_tnsr_b(cc, c_idxs), 0, tv, (float64)(-127.0f));
            }
            vs += exp2_one_z(tv);
        }
        const float64 rh = g2m_recip(g2m_sum64(vs));

#pragma loop_unroll(1)
        for (int c = 0; c < n_win_c; c += 2) {
            const int k0 = c << 6;
            const bool64 mw0 = v_i32_cmp_less_vb(lane0, w_valid_hi - k0, 0, (bool64)0,
                                                 v_i32_cmp_geq_b(lane0, w_valid_lo - k0), 0);
            const bool64 mw1 = v_i32_cmp_less_vb(lane0, w_valid_hi - (k0 + 64), 0, (bool64)0,
                                                 v_i32_cmp_geq_b(lane0, w_valid_lo - (k0 + 64)), 0);
            int5 c0 = {k0, h, t, 0, 0}, c1 = {k0 + 64, h, t, 0, 0};
            const float64 e0 = exp2_one_z(v_f32_mov_vb(v_f32_mac_b(v_f32_ld_tnsr_b(c0, s_win), sl2, nm), 0, (float64)(-127.0f), mw0, 0));
            const float64 e1 = exp2_one_z(v_f32_mov_vb(v_f32_mac_b(v_f32_ld_tnsr_b(c1, s_win), sl2, nm), 0, (float64)(-127.0f), mw1, 0));
            v_bf16_st_tnsr(c0, p_win, g2m_f32_pair_to_bf16_fast(e0 * rh, e1 * rh));
        }
#pragma loop_unroll(1)
        for (int c = 0; c < n_cmp_c; c += 2) {
            const int k0 = c << 6;
            int5 c0 = {k0, h, t, 0, 0}, c1 = {k0 + 64, h, t, 0, 0};
            float64 t0 = v_f32_mac_b(v_f32_ld_tnsr_b(c0, s_cmp), sl2, nm);
            float64 t1 = v_f32_mac_b(v_f32_ld_tnsr_b(c1, s_cmp), sl2, nm);
            if (!all_cmp_valid) {
                int5 cc0 = {k0, t_glob, 0, 0, 0}, cc1 = {k0 + 64, t_glob, 0, 0, 0};
                t0 = v_f32_sel_geq_i32_b(v_i32_ld_tnsr_b(cc0, c_idxs), 0, t0, (float64)(-127.0f));
                t1 = v_f32_sel_geq_i32_b(v_i32_ld_tnsr_b(cc1, c_idxs), 0, t1, (float64)(-127.0f));
            }
            v_bf16_st_tnsr(c0, p_cmp, g2m_f32_pair_to_bf16_fast(exp2_one_z(t0) * rh, exp2_one_z(t1) * rh));
        }
    }
}
