// SPDX-License-Identifier: Apache-2.0
// Generic ViT 3x3 pad+unfold zero-shuffle concat (0 LUT, 0 st_g, 0 VLM spill, 0 integer div/mod).
// Paired with load-time column permutation of aligner.w1.weight [out, C, 3, 3] -> [out, 3, 3, C].
// Tensors (dim 0 fastest): x bf16 [1024, N_vit_max], out bf16 [9216, N_llm_max].
// Scalar params: n_vit_h, n_vit_w, n_llm_h, n_llm_w, n_llm_pad.
// Index space: [N_llm_max], split_dim=0, tpcs=24.
#include "m5_math_gaudi2.h"

void main(tensor x, tensor out, int n_vit_h, int n_vit_w, int n_llm_h, int n_llm_w, int n_llm_pad)
{
    if (n_llm_w <= 0 || n_vit_w <= 0) return;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int n_valid = n_llm_h * n_llm_w;
    const bfloat128 zero_bf = (bfloat128)0;

    int ih = 0;
    int rem = start[0];
    while (rem >= n_llm_w) {
        rem -= n_llm_w;
        ++ih;
    }
    int iw = rem;

    for (int idx = start[0]; idx < end[0]; ++idx) {
        if (idx >= n_llm_pad) break;
        if (idx >= n_valid) {
            #pragma loop_unroll(1)
            for (int c = 0; c < 72; ++c) {
                int5 dc = {c << 7, idx, 0, 0, 0};
                v_bf16_st_tnsr(dc, out, zero_bf);
            }
        } else {
            const int base_h = ih + ih + ih;
            const int base_w = iw + iw + iw;
            #pragma loop_unroll(1)
            for (int kh = 0; kh < 3; ++kh) {
                const int vh = base_h + kh;
                const int row_base = vh * n_vit_w;
                #pragma loop_unroll(1)
                for (int kw = 0; kw < 3; ++kw) {
                    const int vw = base_w + kw;
                    const int slot = (kh + kh + kh + kw) << 10;
                    if (vh < n_vit_h && vw < n_vit_w) {
                        const int pidx = row_base + vw;
                        #pragma loop_unroll(1)
                        for (int c = 0; c < 8; ++c) {
                            const int d = c << 7;
                            int5 sc = {d, pidx, 0, 0, 0};
                            int5 dc = {slot + d, idx, 0, 0, 0};
                            v_bf16_st_tnsr(dc, out, v_bf16_ld_tnsr_b(sc, x, SW_L0CS));
                        }
                    } else {
                        #pragma loop_unroll(1)
                        for (int c = 0; c < 8; ++c) {
                            int5 dc = {slot + (c << 7), idx, 0, 0, 0};
                            v_bf16_st_tnsr(dc, out, zero_bf);
                        }
                    }
                }
            }
        }
        if (++iw == n_llm_w) {
            iw = 0;
            ++ih;
        }
    }
}
