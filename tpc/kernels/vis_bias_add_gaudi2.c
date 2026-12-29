// SPDX-License-Identifier: Apache-2.0
// Generic ViT 2D BF16 bias-add in FP32 accumulation (0 LUT, 0 st_g, 0 VLM spill).
// Tensors (dim 0 fastest): in_x bf16 [dim, M], bias bf16 [dim], out_x bf16 [dim, M].
// Index space: [dim / 128, M], split_dim=1, tpcs=24.
#include "m5_math_gaudi2.h"

void main(tensor in_x, tensor bias, tensor out_x)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    for (int t = start[1]; t < end[1]; ++t) {
        for (int blk = start[0]; blk < end[0]; ++blk) {
            const int d = blk << 7;
            int5 c = {d, t, 0, 0, 0};
            int5 bc = {d, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(c, in_x, SW_L0CS));
            const float64_pair_t bf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(bc, bias, SW_L0CS));
            float64_pair_t op;
            op.v1 = xf.v1 + bf.v1;
            op.v2 = xf.v2 + bf.v2;
            v_bf16_st_tnsr(c, out_x, v_convert_f32_to_bf16_all_b(op));
        }
    }
}
