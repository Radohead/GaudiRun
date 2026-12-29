// SPDX-License-Identifier: Apache-2.0
// Generic ViT QKV bias-add + split + 2D axial RoPE (head_dim=64, rope_dim=32, 0 LUT, 0 st_g, 0 VLM spill).
// Tensors (dim 0 fastest):
//   qkv      bf16 [3072, M]        (q: 0..1023, k: 1024..2047, v: 2048..3071)
//   qkv_bias bf16 [3072]
//   cos_t    f32  [32, M]
//   sin_t    f32  [32, M]
//   q_out    bf16 [64, N_max, 16]
//   k_out    bf16 [64, N_max, 16]
//   v_out    bf16 [64, N_max, 16]
// Scalar params: t_base (int), valid_n (int). Rows with t_base + t >= valid_n are zero-filled.
// Index space: [8, M] (2 heads per index), split_dim=1, tpcs=24.
#include "m5_math_gaudi2.h"

// Add BF16 bias in FP32 and return linear {head_even=[0..63], head_odd=[64..127]}.
static inline float64_pair_t vis_load_add_bias_linear(tensor qkv, tensor qkv_bias, int col, int t)
{
    int5 qc = {col, t, 0, 0, 0};
    int5 bc = {col, 0, 0, 0, 0};
    const float64_pair_t qe = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(qc, qkv, SW_L0CS));
    const float64_pair_t be = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc, qkv_bias, SW_L0CS));
    return g2m_eo_to_nat(qe.v1 + be.v1, qe.v2 + be.v2);
}

static inline float64 vis_rope_hd64_f32(float64 x, float64 c, float64 s)
{
    const float64 x_sw = v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    const uint64 lane_u = read_lane_id_4b_b();
    const int64 lane_id = *((const int64*)&lane_u);
    return v_f32_sel_less_i32_b(lane_id, 32, x * c - x_sw * s, x * c + x_sw * s);
}

void main(tensor qkv, tensor qkv_bias, tensor cos_t, tensor sin_t,
          tensor q_out, tensor k_out, tensor v_out, int t_base, int valid_n)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const bfloat128 zero_bf = (bfloat128)0;

    for (int t = start[1]; t < end[1]; ++t) {
        const int dst_t = t_base + t;
        if (dst_t >= valid_n) {
            #pragma loop_unroll(1)
            for (int hp = start[0]; hp < end[0]; ++hp) {
                const int h0 = hp << 1;
                int5 oc0 = {0, dst_t, h0, 0, 0};
                int5 oc1 = {0, dst_t, h0 + 1, 0, 0};
                v_bf16_st_tnsr_partial(oc0, q_out, zero_bf, 63, 0);
                v_bf16_st_tnsr_partial(oc1, q_out, zero_bf, 63, 0);
                v_bf16_st_tnsr_partial(oc0, k_out, zero_bf, 63, 0);
                v_bf16_st_tnsr_partial(oc1, k_out, zero_bf, 63, 0);
                v_bf16_st_tnsr_partial(oc0, v_out, zero_bf, 63, 0);
                v_bf16_st_tnsr_partial(oc1, v_out, zero_bf, 63, 0);
            }
        } else {
            int5 rc = {0, t, 0, 0, 0};
            const float64 c_raw = v_f32_ld_tnsr_b(rc, cos_t, SW_L0CS);
            const float64 s_raw = v_f32_ld_tnsr_b(rc, sin_t, SW_L0CS);
            const float64 c = v_f32_mov_dual_group_all_b(c_raw, 0xffffffff, 0, 1, 0, 1, MkWrA(3, 3, 3, 3), 0);
            const float64 s = v_f32_mov_dual_group_all_b(s_raw, 0xffffffff, 0, 1, 0, 1, MkWrA(3, 3, 3, 3), 0);

            // Split Q/K and V passes: halves VRF pressure (0 VLM spill) and cuts .text size.
            #pragma loop_unroll(1)
            for (int hp = start[0]; hp < end[0]; ++hp) {
                const int d = hp << 7;
                const int h0 = hp << 1;
                int5 oc0 = {0, dst_t, h0, 0, 0};
                int5 oc1 = {0, dst_t, h0 + 1, 0, 0};
                // Add in even/odd layout first so only ONE g2m_eo_to_nat() executes per Q/K/V!
                const float64_pair_t qf = vis_load_add_bias_linear(qkv, qkv_bias, d, t);
                v_bf16_st_tnsr_partial(oc0, q_out, g2m_f32_to_bf16_lo64(vis_rope_hd64_f32(qf.v1, c, s)), 63, 0);
                v_bf16_st_tnsr_partial(oc1, q_out, g2m_f32_to_bf16_lo64(vis_rope_hd64_f32(qf.v2, c, s)), 63, 0);
            }
            #pragma loop_unroll(1)
            for (int hp = start[0]; hp < end[0]; ++hp) {
                const int d = hp << 7;
                const int h0 = hp << 1;
                int5 oc0 = {0, dst_t, h0, 0, 0};
                int5 oc1 = {0, dst_t, h0 + 1, 0, 0};
                const float64_pair_t kf = vis_load_add_bias_linear(qkv, qkv_bias, 1024 + d, t);
                v_bf16_st_tnsr_partial(oc0, k_out, g2m_f32_to_bf16_lo64(vis_rope_hd64_f32(kf.v1, c, s)), 63, 0);
                v_bf16_st_tnsr_partial(oc1, k_out, g2m_f32_to_bf16_lo64(vis_rope_hd64_f32(kf.v2, c, s)), 63, 0);
            }
            #pragma loop_unroll(1)
            for (int hp = start[0]; hp < end[0]; ++hp) {
                const int d = hp << 7;
                const int h0 = hp << 1;
                int5 oc0 = {0, dst_t, h0, 0, 0};
                int5 oc1 = {0, dst_t, h0 + 1, 0, 0};
                const float64_pair_t vf = vis_load_add_bias_linear(qkv, qkv_bias, 2048 + d, t);
                v_bf16_st_tnsr_partial(oc0, v_out, g2m_f32_to_bf16_lo64(vf.v1), 63, 0);
                v_bf16_st_tnsr_partial(oc1, v_out, g2m_f32_to_bf16_lo64(vf.v2), 63, 0);
            }
        }
    }
}
