// SPDX-License-Identifier: Apache-2.0
// Mistral 5 (Y3) strided F32 -> BF16 linear cast (0 VLM spill, 0 LUT, 0 st_g).
// Used concurrently with strided m5_route512 on disjoint TPC partitions after fused moe_gate_down.
// Tensors (dim 0 fastest):
//   src  f32  [C, T]  (C % 128 == 0, may have dim-1 stride > C e.g. 1280 for moe_gate_down slice)
//   dst  bf16 [C, T]
// Scalars: none.
// Index space: 1-D [(C / 128) * T], split_dim = 0.
#include "m5_math_gaudi2.h"

void main(tensor src, tensor dst)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int nc = get_dim_size(dst, 0) >> 7;

    #pragma loop_unroll(1)
    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int t = wi / nc;
        const int c = (wi - t * nc) << 7;
        int5 c0 = {c,      t, 0, 0, 0};
        int5 c1 = {c + 64, t, 0, 0, 0};
        const float64 lo = v_f32_ld_tnsr_b(c0, src, SW_L0CS);
        const float64 hi = v_f32_ld_tnsr_b(c1, src, SW_L0CS);
        v_bf16_st_tnsr(c0, dst, m5_f32_pair_to_bf16_linear(lo, hi));
    }
}
