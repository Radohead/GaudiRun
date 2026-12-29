// SPDX-License-Identifier: Apache-2.0
// Generic ViT attention head output flatten [64, N_max, 16] -> [1024, M] with optional bias add (0 LUT, 0 st_g, 0 VLM spill).
// Scalar params: t_base (int), apply_bias (int: 0=flatten only, !=0=add bias[1024] in FP32).
// Index space: [8, M] (2 heads = 128 BF16 elements per index), split_dim=1, tpcs=24.
#include "m5_math_gaudi2.h"

void main(tensor o_heads, tensor bias, tensor o_flat, int t_base, int apply_bias)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int t = start[1]; t < end[1]; ++t) {
        const int src_t = t_base + t;
        for (int hp = start[0]; hp < end[0]; ++hp) {
            const int h0 = hp << 1;
            int5 sc0 = {0, src_t, h0, 0, 0};
            int5 sc1 = {0, src_t, h0 + 1, 0, 0};
            bfloat128 packed = v_bf16_ld_tnsr_b(sc0, o_heads, SW_L0CS);
            const bfloat128 hi = v_bf16_ld_tnsr_b(sc1, o_heads, SW_L0CS);
            packed = v_bf16_mov_dual_group_b(hi, 0xffffffff, 0, 2, MkWr(1, 1), packed);
            packed = v_bf16_mov_dual_group_b(hi, 0xffffffff, 1, 3, MkWr(1, 1), packed);
            if (apply_bias != 0) {
                int5 bc = {hp << 7, 0, 0, 0, 0};
                const float64_pair_t pf = v_convert_bf16_to_f32_all_b(packed);
                const float64_pair_t bf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc, bias, SW_L0CS));
                float64_pair_t sp;
                sp.v1 = pf.v1 + bf.v1;
                sp.v2 = pf.v2 + bf.v2;
                packed = v_convert_f32_to_bf16_all_b(sp);
            }
            int5 dc = {hp << 7, t, 0, 0, 0};
            v_bf16_st_tnsr(dc, o_flat, packed);
        }
    }
}
