// DSV4.1f 24-TPC Strided SIMD Coarse LM-Head Logit Rescaler, Top-K Selector & BoundedW8A8 Slice Certifier.
// Strided scan v = p, p+24, ... eliminates tokenizer-clustering bias across 24 TPC slices:
//   - Optional background calibration: logits[v*64 + lane, t] *= x_scale[0, t] * 0.03125f (head.weight scaled x32)
//   - Maintains per-lane sorted top-3 (m1 >= m2 >= m3) PLUS exact evicted max m_drop over ALL unselected rows
//     so per-lane top-3 overflow can never violate the BoundedW8A8 upper bound!
//   - Emits cand_ids[63, p, t] = bitcast_i32(max_unselected_fp8 + eps_row) (1.0e30f fail-closed on non-finite).
//
// Tensors (TPC dim 0 fastest):
//   logits   f32 [V, T]          (V = 129280)
//   x_scale  f32 [64, T]         (lane 0 = scale, lane 1 = ||x_hat||_2, lane 2 = ||x - x_hat||_2)
//   cand_ids i32 [64, 24, T]     (top k_per_part candidate IDs; lane 63 = BoundedW8A8 slice upper bound bits)
// Index space: [24 * T]. Params: V (129280), k_per_part (8..62, default 24), rescale_logits (0 or 1),
//                                w_max_l2, w_err_max_l2.
#include "g2m_math_gaudi2.h"

void main(tensor logits, tensor x_scale, tensor cand_ids, int V, int k_per_part, int rescale_logits,
          float w_max_l2, float w_err_max_l2)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int nvec = V >> 6;  // 2020 vectors of 64
    const int64 lane = (int64)read_lane_id_4b_b();
    const int w_ok = ((as_int(w_max_l2) & 0x7fffffff) < 0x7f800000) &&
                     ((as_int(w_err_max_l2) & 0x7fffffff) < 0x7f800000) &&
                     (w_max_l2 >= 0.0f) && (w_err_max_l2 >= 0.0f);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / 24;
        const int p = pp - t * 24;

        int5 sxc = {0, t, 0, 0, 0};
        const float x_sc = s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
        sxc[0] = 1;
        const float x_hat_l2 = s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
        sxc[0] = 2;
        const float x_err_l2 = s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
        const float64 sv = (float64)(x_sc * 0.03125f);
        const int x_ok = w_ok &&
                         ((as_int(x_sc) & 0x7fffffff) < 0x7f800000) &&
                         ((as_int(x_hat_l2) & 0x7fffffff) < 0x7f800000) &&
                         ((as_int(x_err_l2) & 0x7fffffff) < 0x7f800000) &&
                         (x_hat_l2 >= 0.0f) && (x_err_l2 >= 0.0f) && (x_err_l2 < 1.0e20f);
        const float eps_row = x_ok
            ? ((x_err_l2 * w_max_l2 + x_hat_l2 * w_err_max_l2) * 1.00001f + 1.0e-5f)
            : 1.0e30f;

        float64 m1 = (float64)(-1.0e30f);
        float64 m2 = (float64)(-1.0e30f);
        float64 m3 = (float64)(-1.0e30f);
        float64 m_drop = (float64)(-1.0e30f);
        uint64 bad_bits = 0u;
        int64 i1 = (int64)0;
        int64 i2 = (int64)0;
        int64 i3 = (int64)0;

        int5 lc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
        for (int v = p; v < nvec; v += 24) {
            const int b0 = v << 6;
            lc[0] = b0;
            float64 y = v_f32_ld_tnsr_b(lc, logits, SW_L0CS);
            if (rescale_logits) {
                y = y * sv;
                v_f32_st_tnsr(lc, logits, y);
            }
            bad_bits |= v_u32_sel_geq_u32_b(as_uint64(y) & 0x7fffffffu, 0x7f800000u, 1u, 0u);
            const int64 idx = lane + b0;
            const float64 o1 = m1, o2 = m2, o3 = m3;
            const int64 oi1 = i1, oi2 = i2, oi3 = i3;

            // Exact max over all values evicted from per-lane top-3 (protects BoundedW8A8 on top-3 overflow!).
            const float64 evicted = v_f32_sel_grt_f32_b(y, o3, o3, y);
            m_drop = v_f32_max_b(m_drop, evicted);

            const float64 m3_alt = v_f32_sel_grt_f32_b(y, o3, y, o3);
            const int64 i3_alt = v_i32_sel_grt_f32_b(y, o3, idx, oi3);
            m3 = v_f32_sel_grt_f32_b(y, o2, o2, m3_alt);
            i3 = v_i32_sel_grt_f32_b(y, o2, oi2, i3_alt);

            const float64 m2_alt = v_f32_sel_grt_f32_b(y, o2, y, o2);
            const int64 i2_alt = v_i32_sel_grt_f32_b(y, o2, idx, oi2);
            m2 = v_f32_sel_grt_f32_b(y, o1, o1, m2_alt);
            i2 = v_i32_sel_grt_f32_b(y, o1, oi1, i2_alt);

            m1 = v_f32_sel_grt_f32_b(y, o1, y, o1);
            i1 = v_i32_sel_grt_f32_b(y, o1, idx, oi1);
        }

        int64 out_v = (int64)0;
#pragma loop_unroll(1)
        for (int k = 0; k < k_per_part; ++k) {
            const float64 mx = g2m_max64(m1);
            const int64 ci = v_i32_sel_eq_f32_b(m1, mx, i1, 0x7fffffff);
            const int64 wi = g2m_min64_i32(ci);
            out_v = v_i32_sel_eq_i32_b(lane, k, wi, out_v);

            const int64 old_i1 = i1;
            m1 = as_float64(v_i32_sel_eq_i32_b(old_i1, wi, as_int64(m2), as_int64(m1)));
            i1 = v_i32_sel_eq_i32_b(old_i1, wi, i2, old_i1);
            m2 = as_float64(v_i32_sel_eq_i32_b(old_i1, wi, as_int64(m3), as_int64(m2)));
            i2 = v_i32_sel_eq_i32_b(old_i1, wi, i3, i2);
            m3 = as_float64(v_i32_sel_eq_i32_b(old_i1, wi, as_int64((float64)(-1.0e30f)), as_int64(m3)));
            i3 = v_i32_sel_eq_i32_b(old_i1, wi, 0, i3);
        }

        const float64 max_rem = v_f32_max_b(g2m_max64(m1), g2m_max64(m_drop));
        const int64 any_bad = g2m_sum64_i32(*((const int64*)&bad_bits));
        const float64 ub_raw = max_rem + (float64)eps_row;
        const float64 ub_fin = v_f32_sel_less_i32_b(as_int64(ub_raw) & (int64)0x7fffffff,
                                                    (int64)0x7f800000, ub_raw, (float64)1.0e30f);
        const float64 ub_p = v_f32_sel_neq_i32_b(any_bad, 0, (float64)1.0e30f, ub_fin);
        out_v = v_i32_sel_eq_i32_b(lane, 63, as_int64(ub_p), out_v);

        int5 oc = {0, p, t, 0, 0};
        v_i32_st_tnsr(oc, cand_ids, out_v);
    }
}
