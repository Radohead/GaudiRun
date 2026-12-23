// SPDX-License-Identifier: Apache-2.0
// DSV4.1f general BF16 RMSNorm (D % 128 == 0, eps=1e-20, in-place safe, table-free, 0/0 VLM spill).
// Handles idx.k_norm (D=128), kv_norm (D=512), comp.norm (D=512), q_norm (D=1280), norm (D=5120).
// Uses VRF-resident single-pass HBM reads for D=128 and D=512, and 2x-unrolled L0D-cached pass for general D
// (2x unroll avoids any NT<4 tail skip path in tpc-clang 14.0.5 while staying 0/0 VLM spill and exact).
//
// Tensors (TPC dim 0 fastest):
//   x  bf16 [D, T]
//   w  bf16 [D]
//   y  bf16 [D, T]   (may alias x)
// Index space: [T]. Params: eps (1e-20f).
#include "g2m_math_gaudi2.h"

#define RN_LD_128(D, DST) do { \
    const bfloat128 _xb = v_bf16_ld_tnsr_b((int5){(D), t, 0, 0, 0}, x, SW_L0CS); \
    (DST) = _xb; \
    const float64_pair_t _xf = v_convert_bf16_to_f32_all_b(_xb); \
    ss0 = v_f32_mac_b(_xf.v1, _xf.v1, ss0); \
    ss1 = v_f32_mac_b(_xf.v2, _xf.v2, ss1); \
} while (0)

#define RN_ST_128(D, SRC) do { \
    const float64_pair_t _xf = v_convert_bf16_to_f32_all_b((SRC)); \
    const float64_pair_t _wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){(D), 0, 0, 0, 0}, w)); \
    float64_pair_t _op = {(_xf.v1 * r) * _wf.v1, (_xf.v2 * r) * _wf.v2}; \
    v_bf16_st_tnsr((int5){(D), t, 0, 0, 0}, y, v_convert_f32_to_bf16_all_b(_op)); \
} while (0)

void main(tensor x, tensor w, tensor y, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(x, 0);
    const int NT = D >> 7;
    const float inv_d = g2m_srecip((float)D);

    // D == 128 (idx.k_norm): 1 VRF reg, 1 HBM read pass, in-place safe, 0/0 VLM spill.
    if (D == 128) {
        for (int t = start[0]; t < end[0]; ++t) {
            float64 ss0 = 0.0f, ss1 = 0.0f;
            bfloat128 b0;
            RN_LD_128(0, b0);
            const float64 r = g2m_rsqrt(g2m_sum64(ss0 + ss1) * inv_d + eps);
            RN_ST_128(0, b0);
        }
        return;
    }

    // D == 512 (kv_norm, comp.norm): 4 VRF regs, 1 HBM read pass, in-place safe, 0/0 VLM spill.
    if (D == 512) {
        for (int t = start[0]; t < end[0]; ++t) {
            float64 ss0 = 0.0f, ss1 = 0.0f;
            bfloat128 b0, b1, b2, b3;
            RN_LD_128(0, b0); RN_LD_128(128, b1); RN_LD_128(256, b2); RN_LD_128(384, b3);
            const float64 r = g2m_rsqrt(g2m_sum64(ss0 + ss1) * inv_d + eps);
            RN_ST_128(0, b0); RN_ST_128(128, b1); RN_ST_128(256, b2); RN_ST_128(384, b3);
        }
        return;
    }

    // Even NT >= 2 (covers D=256, 1280, 1536, 5120 with zero tail loop -> avoids tpc-clang tail PHI bug!):
    // 2x-unrolled L0D-cached Pass 1 + L0-hit Pass 2, preserving exact (ss0, ss1) reduction order!
    if ((NT & 1) == 0) {
        const int NT2 = NT >> 1;
        for (int t = start[0]; t < end[0]; ++t) {
            float64 ss0 = 0.0f, ss1 = 0.0f;
            for (int p = 0; p < NT2; ++p) {
                const int d0 = p << 8;
                const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){d0,       t, 0, 0, 0}, x);
                const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){d0 + 128, t, 0, 0, 0}, x);
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(x0);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(x1);
                ss0 = v_f32_mac_b(f0.v1, f0.v1, ss0);
                ss1 = v_f32_mac_b(f0.v2, f0.v2, ss1);
                ss0 = v_f32_mac_b(f1.v1, f1.v1, ss0);
                ss1 = v_f32_mac_b(f1.v2, f1.v2, ss1);
            }
            const float64 r = g2m_rsqrt(g2m_sum64(ss0 + ss1) * inv_d + eps);
            for (int p = 0; p < NT2; ++p) {
                const int d0 = p << 8;
                const bfloat128 x0 = v_bf16_ld_tnsr_b((int5){d0,       t, 0, 0, 0}, x, SW_L0CS);
                const bfloat128 x1 = v_bf16_ld_tnsr_b((int5){d0 + 128, t, 0, 0, 0}, x, SW_L0CS);
                const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){d0,       0, 0, 0, 0}, w);
                const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){d0 + 128, 0, 0, 0, 0}, w);
                {
                    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(x0);
                    const float64_pair_t wf = v_convert_bf16_to_f32_all_b(w0);
                    v_bf16_st_tnsr((int5){d0, t, 0, 0, 0}, y, v_convert_f32_to_bf16_all_b((float64_pair_t){(xf.v1 * r) * wf.v1, (xf.v2 * r) * wf.v2}));
                }
                {
                    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(x1);
                    const float64_pair_t wf = v_convert_bf16_to_f32_all_b(w1);
                    v_bf16_st_tnsr((int5){d0 + 128, t, 0, 0, 0}, y, v_convert_f32_to_bf16_all_b((float64_pair_t){(xf.v1 * r) * wf.v1, (xf.v2 * r) * wf.v2}));
                }
            }
        }
        return;
    }

    // Odd NT fallback (e.g. D=384, 640): simple clean loop (0/0 VLM spill).
    for (int t = start[0]; t < end[0]; ++t) {
        float64 ss0 = 0.0f, ss1 = 0.0f;
        for (int tile = 0; tile < NT; ++tile) {
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){tile << 7, t, 0, 0, 0}, x));
            ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
            ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
        }
        const float64 r = g2m_rsqrt(g2m_sum64(ss0 + ss1) * inv_d + eps);
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d0, t, 0, 0, 0}, x, SW_L0CS));
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){d0, 0, 0, 0, 0}, w));
            v_bf16_st_tnsr((int5){d0, t, 0, 0, 0}, y, v_convert_f32_to_bf16_all_b((float64_pair_t){(xf.v1 * r) * wf.v1, (xf.v2 * r) * wf.v2}));
        }
    }
}
