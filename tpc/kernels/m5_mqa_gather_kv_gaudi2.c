// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Sparse MQA KV gather: gather top-2048 K and V rows into contiguous [256, 2048, T_g] buffers.
// Feature 3b (GaudiRT sparse_kv_gather_bf16 pattern borrow, verified on HL-225 silicon):
//   - Branchless 4-row A/B ping-pong software pipeline (16 BF16 vectors live, 0/0 VLM spill)
//   - Zero-cycle OOB zero-fill via Gaudi2 HW tensor descriptor padding_value=0 (direct_mme.hpp:171,
//     verified 0 nonzero on idx={-1, cap, INT32_MIN, INT32_MAX} with row 0 poisoned to qNaN 0x7fc0);
//     avoiding inner-loop scalar bounds branches eliminates control-flow barriers that broke VLIW overlap.
//   - Hoisted (j0 + 16 <= K_SEL) guard with exact tail loop for odd/partial K_SEL.
// Tensors (dim 0 fastest):
//   k_cache  bf16 [256, cap]  (descriptor padding_value MUST remain 0)
//   v_cache  bf16 [256, cap]  (descriptor padding_value MUST remain 0)
//   sel_idx  i32  [K_SEL=2048, T_g]
//   k_sel    bf16 [256, K_SEL=2048, T_g]
//   v_sel    bf16 [256, K_SEL=2048, T_g]
// Index space: 1D [128 * T_g] (16 rows per workitem, split across 24 TPCs). Params: none.
#include "m5_math_gaudi2.h"

#define M5_LD_KV_PAIR(S0, S1, K0A, K1A, V0A, V1A, K0B, K1B, V0B, V1B) do { \
        const int5 _sc0a = {0, (S0), 0, 0, 0}, _sc1a = {128, (S0), 0, 0, 0}; \
        const int5 _sc0b = {0, (S1), 0, 0, 0}, _sc1b = {128, (S1), 0, 0, 0}; \
        (K0A) = v_bf16_ld_tnsr_b(_sc0a, k_cache, SW_L0CS); \
        (K1A) = v_bf16_ld_tnsr_b(_sc1a, k_cache, SW_L0CS); \
        (V0A) = v_bf16_ld_tnsr_b(_sc0a, v_cache, SW_L0CS); \
        (V1A) = v_bf16_ld_tnsr_b(_sc1a, v_cache, SW_L0CS); \
        (K0B) = v_bf16_ld_tnsr_b(_sc0b, k_cache, SW_L0CS); \
        (K1B) = v_bf16_ld_tnsr_b(_sc1b, k_cache, SW_L0CS); \
        (V0B) = v_bf16_ld_tnsr_b(_sc0b, v_cache, SW_L0CS); \
        (V1B) = v_bf16_ld_tnsr_b(_sc1b, v_cache, SW_L0CS); \
    } while (0)

#define M5_ST_KV_PAIR(J, T, K0A, K1A, V0A, V1A, K0B, K1B, V0B, V1B) do { \
        const int5 _dc0a = {0, (J), (T), 0, 0}, _dc1a = {128, (J), (T), 0, 0}; \
        const int5 _dc0b = {0, (J) + 1, (T), 0, 0}, _dc1b = {128, (J) + 1, (T), 0, 0}; \
        v_bf16_st_tnsr(_dc0a, k_sel, (K0A)); \
        v_bf16_st_tnsr(_dc1a, k_sel, (K1A)); \
        v_bf16_st_tnsr(_dc0a, v_sel, (V0A)); \
        v_bf16_st_tnsr(_dc1a, v_sel, (V1A)); \
        v_bf16_st_tnsr(_dc0b, k_sel, (K0B)); \
        v_bf16_st_tnsr(_dc1b, k_sel, (K1B)); \
        v_bf16_st_tnsr(_dc0b, v_sel, (V0B)); \
        v_bf16_st_tnsr(_dc1b, v_sel, (V1B)); \
    } while (0)

void main(tensor k_cache, tensor v_cache, tensor sel_idx, tensor k_sel, tensor v_sel)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K_SEL = get_dim_size(sel_idx, 0);

    for (int wi = start[0]; wi < end[0]; ++wi) {
        const int t = wi >> 7;
        const int j0 = (wi & 127) << 4;
        int5 ic = {j0, t, 0, 0, 0};
        __global__ int* ip = (__global__ int*)gen_addr(ic, sel_idx);

        if (j0 + 16 <= K_SEL) {
            int s0 = s_i32_ld_g_inc(&ip);
            int s1 = s_i32_ld_g_inc(&ip);
            int s2 = s_i32_ld_g_inc(&ip);
            int s3 = s_i32_ld_g_inc(&ip);
            bfloat128 ak0a, ak1a, av0a, av1a, ak0b, ak1b, av0b, av1b;
            bfloat128 bk0a, bk1a, bv0a, bv1a, bk0b, bk1b, bv0b, bv1b;
            M5_LD_KV_PAIR(s0, s1, ak0a, ak1a, av0a, av1a, ak0b, ak1b, av0b, av1b);
            M5_LD_KV_PAIR(s2, s3, bk0a, bk1a, bv0a, bv1a, bk0b, bk1b, bv0b, bv1b);
            s0 = s_i32_ld_g_inc(&ip); s1 = s_i32_ld_g_inc(&ip);
            M5_ST_KV_PAIR(j0 + 0,  t, ak0a, ak1a, av0a, av1a, ak0b, ak1b, av0b, av1b);
            M5_LD_KV_PAIR(s0, s1, ak0a, ak1a, av0a, av1a, ak0b, ak1b, av0b, av1b);
            s2 = s_i32_ld_g_inc(&ip); s3 = s_i32_ld_g_inc(&ip);
            M5_ST_KV_PAIR(j0 + 2,  t, bk0a, bk1a, bv0a, bv1a, bk0b, bk1b, bv0b, bv1b);
            M5_LD_KV_PAIR(s2, s3, bk0a, bk1a, bv0a, bv1a, bk0b, bk1b, bv0b, bv1b);
            s0 = s_i32_ld_g_inc(&ip); s1 = s_i32_ld_g_inc(&ip);
            M5_ST_KV_PAIR(j0 + 4,  t, ak0a, ak1a, av0a, av1a, ak0b, ak1b, av0b, av1b);
            M5_LD_KV_PAIR(s0, s1, ak0a, ak1a, av0a, av1a, ak0b, ak1b, av0b, av1b);
            s2 = s_i32_ld_g_inc(&ip); s3 = s_i32_ld_g_inc(&ip);
            M5_ST_KV_PAIR(j0 + 6,  t, bk0a, bk1a, bv0a, bv1a, bk0b, bk1b, bv0b, bv1b);
            M5_LD_KV_PAIR(s2, s3, bk0a, bk1a, bv0a, bv1a, bk0b, bk1b, bv0b, bv1b);
            s0 = s_i32_ld_g_inc(&ip); s1 = s_i32_ld_g_inc(&ip);
            M5_ST_KV_PAIR(j0 + 8,  t, ak0a, ak1a, av0a, av1a, ak0b, ak1b, av0b, av1b);
            M5_LD_KV_PAIR(s0, s1, ak0a, ak1a, av0a, av1a, ak0b, ak1b, av0b, av1b);
            s2 = s_i32_ld_g_inc(&ip); s3 = s_i32_ld_g_inc(&ip);
            M5_ST_KV_PAIR(j0 + 10, t, bk0a, bk1a, bv0a, bv1a, bk0b, bk1b, bv0b, bv1b);
            M5_LD_KV_PAIR(s2, s3, bk0a, bk1a, bv0a, bv1a, bk0b, bk1b, bv0b, bv1b);
            M5_ST_KV_PAIR(j0 + 12, t, ak0a, ak1a, av0a, av1a, ak0b, ak1b, av0b, av1b);
            M5_ST_KV_PAIR(j0 + 14, t, bk0a, bk1a, bv0a, bv1a, bk0b, bk1b, bv0b, bv1b);
        } else {
#pragma loop_unroll(1)
            for (int off = 0; off < 16; ++off) {
                const int j = j0 + off;
                if (j >= K_SEL) break;
                const int src = s_i32_ld_g_inc(&ip);
                const int5 sc0 = {0, src, 0, 0, 0}, sc1 = {128, src, 0, 0, 0};
                const int5 dc0 = {0, j, t, 0, 0}, dc1 = {128, j, t, 0, 0};
                v_bf16_st_tnsr(dc0, k_sel, v_bf16_ld_tnsr_b(sc0, k_cache, SW_L0CS));
                v_bf16_st_tnsr(dc1, k_sel, v_bf16_ld_tnsr_b(sc1, k_cache, SW_L0CS));
                v_bf16_st_tnsr(dc0, v_sel, v_bf16_ld_tnsr_b(sc0, v_cache, SW_L0CS));
                v_bf16_st_tnsr(dc1, v_sel, v_bf16_ld_tnsr_b(sc1, v_cache, SW_L0CS));
            }
        }
    }
}
