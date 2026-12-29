// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Batched / R-Split / Fused-Multi-Step GDP F32 Recurrence (table-free, literal 0/0 VLM spill).
// Y2-c: Single unified 4-pass rolled loop for ALL k_steps in {1, 2, 4} (ONLY ONE M5_SUM64_X4 in .text!),
// vector-only L2 norms packed in lanes 0..15 (Dual Group 0) of ONE float64 register, zero s_bf16_ld_g_inc
// scalar stream loads, L0D-resident qkv (no SW_L0CS on qkv; SW_L0CS only on ssm_in), and 4-elem coalesced
// y_out stores. Uses unified layer-outermost banked SSM pool with separate ssm_in/ssm_out handles (#24A safe).
// Supports:
//   - k_steps == 1: batched decode B in [1..8], 24-TPC R-split over v_dim=64 (rows in {16,32,64}).
//   - k_steps == 2 or 4: MTP verify B slots x k_steps sequential tokens; loads SSM rows ONCE from HBM and
//                        writes all k_steps rollback banks to ssm_out (O(1) ring rollback preserved!).
// Tensors (dim 0 fastest):
//   ssm_in   f32  [128, 64, H_loc, num_sb]
//   qkv      bf16 [H_loc*704, B*k_steps]
//   db       bf16 [128, B*k_steps]         (padded stride=128; decay: 0..H_loc-1, beta: H_loc..4*H_loc-1)
//   a_log    f32  [H_loc]
//   dt_bias  f32  [H_loc]
//   in_sb    i32  [B*k_steps]
//   out_sb   i32  [B*k_steps]
//   ssm_out  f32  [128, 64, H_loc, num_sb]
//   y_out    f32  [64, H_loc, B*k_steps]
// Scalars: k_steps (1, 2, or 4), r_splits (1, 2, or 4).
// Index space: [B * H_loc * r_splits] (1D, split_dim=0, tpcs=min(grid, 24)).
#include "m5_math_gaudi2.h"

__local__ float g_dec[4];
__local__ float g_b[12];
__local__ int   g_ob[4];

static inline float64 m5_undef_f64(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    float64 x;
    return x;
#pragma clang diagnostic pop
}

// Broadcast lane `idx` (0..15, inside Dual Group 0) of x to all 64 lanes.
static inline float64 m5_bcast_dg0(float64 x, int idx) {
    const uchar256 m = (uchar256)(unsigned char)(0x80 | ((idx & 8) << 2) | (idx & 7));
    return v_f32_mov_dual_group_all_b(v_f32_shuffle_b(x, m, 0, m5_undef_f64()),
                                      0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
}

void main(tensor ssm_in, tensor qkv, tensor db, tensor a_log, tensor dt_bias,
          tensor in_sb, tensor out_sb, tensor ssm_out, tensor y_out,
          int k_steps, int r_splits)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float q_scale = 0.08838834764831845f;
    const int H_loc = get_dim_size(a_log, 0);
    const int q_dim = H_loc << 7;
    const int v_off = q_dim + H_loc * 384;
    const int rows = 64 / r_splits;

    const uint64 lu  = read_lane_id_4b_b();
    const int64 ilanes = (int64)lu;
    const uint64 l8  = lu & 7u;
    const uint64 g1b = (lu & 8u) << 2;
    const uint64 c4u = ((l8 ^ 4u) | g1b | 0x80u) * 0x01010101u;
    const uint64 c2u = ((l8 ^ 2u) | g1b | 0x80u) * 0x01010101u;
    const uint64 c1u = ((l8 ^ 1u) | g1b | 0x80u) * 0x01010101u;
    const uchar256 c4 = *((const uchar256*)&c4u);
    const uchar256 c2 = *((const uchar256*)&c2u);
    const uchar256 c1 = *((const uchar256*)&c1u);

    for (int gid = start[0]; gid < end[0]; ++gid) {
        const int rc = gid % r_splits;
        const int tmp = gid / r_splits;
        const int h = tmp % H_loc;
        const int b = tmp / H_loc;
        const int r0 = rc * rows;

        int5 pc = {h, 0, 0, 0, 0};
        const float neg_a = -m5_s_exp(s_f32_ld_g((__global__ float*)gen_addr(pc, a_log)));
        const float dtb = s_f32_ld_g((__global__ float*)gen_addr(pc, dt_bias));

        const int t0 = b * k_steps;
        int5 sbc0 = {t0, 0, 0, 0, 0};
        const int in_b0 = s_i32_ld_g((__global__ int*)gen_addr(sbc0, in_sb));

        // Compact shared prologue: computes decays, betas, output banks, and vector L2 scales
        // (warms qkv in 32 KB L0D; packs all <=16 scales in Dual Group 0 of ONE float64 reg).
        float64 ns_vec = 0.0f;
        #pragma loop_unroll(1)
        for (int s = 0; s < k_steps; ++s) {
            const int t = t0 + s;
            int5 sbc = {t, 0, 0, 0, 0};
            g_ob[s] = s_i32_ld_g((__global__ int*)gen_addr(sbc, out_sb));
            int5 dc = {h, t, 0, 0, 0};
            const float d_raw = (float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db));
            g_dec[s] = m5_s_exp(neg_a * m5_s_softplus(d_raw + dtb));
            #pragma loop_unroll(1)
            for (int j = 0; j < 3; ++j) {
                dc[0] = H_loc + h * 3 + j;
                g_b[s * 3 + j] = m5_s_sigmoid((float)s_bf16_ld_g((__global__ bf16*)gen_addr(dc, db)));
            }
            #pragma loop_unroll(1)
            for (int j = 0; j < 4; ++j) {
                int5 kc = {(j < 3) ? (q_dim + h * 384 + (j << 7)) : (h << 7), t, 0, 0, 0};
                const float extra = (j < 3) ? 1.0f : q_scale;
                const float64_pair_t v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(kc, qkv));
                const float64 sq = m5_r_sum64(v_f32_mac_b(v.v2, v.v2, v.v1 * v.v1));
                const float64 sc = m5_rsqrt64(sq + 1.0e-6f) * extra;
                ns_vec = v_f32_sel_eq_i32_b(ilanes, s * 4 + j, sc, ns_vec);
            }
        }

        // Unified recurrence loop for ALL k_steps in {1, 2, 4}: 4 SSM rows loaded ONCE from HBM,
        // updated across k_steps using L0D-resident qkv and ONE rolled j=0..3 pass.
        #pragma loop_unroll(1)
        for (int ri = 0; ri < rows; ri += 4) {
            const int rb = r0 + ri;
            int5 si = {0, rb, h, in_b0, 0};
            float64 sl0 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 64;
            float64 sh0 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 0; si[1] = rb + 1;
            float64 sl1 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 64;
            float64 sh1 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 0; si[1] = rb + 2;
            float64 sl2 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 64;
            float64 sh2 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 0; si[1] = rb + 3;
            float64 sl3 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS); si[0] = 64;
            float64 sh3 = v_f32_ld_tnsr_b(si, ssm_in, SW_L0CS);

            #pragma loop_unroll(1)
            for (int s = 0; s < k_steps; ++s) {
                const int t = t0 + s;
                const float dec = g_dec[s];
                sl0 *= dec; sh0 *= dec;
                sl1 *= dec; sh1 *= dec;
                sl2 *= dec; sh2 *= dec;
                sl3 *= dec; sh3 *= dec;

                #pragma loop_unroll(1)
                for (int j = 0; j < 4; ++j) {
                    int5 kc = {(j < 3) ? (q_dim + h * 384 + (j << 7)) : (h << 7), t, 0, 0, 0};
                    const float64_pair_t kv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(kc, qkv));
                    const float64 ksc = m5_bcast_dg0(ns_vec, s * 4 + j);
                    float64 p0 = v_f32_mac_b(sh0, kv.v2, sl0 * kv.v1);
                    float64 p1 = v_f32_mac_b(sh1, kv.v2, sl1 * kv.v1);
                    float64 p2 = v_f32_mac_b(sh2, kv.v2, sl2 * kv.v1);
                    float64 p3 = v_f32_mac_b(sh3, kv.v2, sl3 * kv.v1);
                    M5_SUM64_X4(p0, p1, p2, p3, c4, c2, c1);
                    if (j < 3) {
                        int5 vc = {v_off + h * 192 + (j << 6) + rb, t, 0, 0, 0};
                        const float64_pair_t vv = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(vc, qkv));
                        const float64 bsc = ksc * g_b[s * 3 + j];
                        { const float64 d = (m5_bcast_dg0(vv.v1, 0) - p0 * ksc) * bsc;
                          sl0 = v_f32_mac_b(kv.v1, d, sl0); sh0 = v_f32_mac_b(kv.v2, d, sh0); }
                        { const float64 d = (m5_bcast_dg0(vv.v2, 0) - p1 * ksc) * bsc;
                          sl1 = v_f32_mac_b(kv.v1, d, sl1); sh1 = v_f32_mac_b(kv.v2, d, sh1); }
                        { const float64 d = (m5_bcast_dg0(vv.v1, 1) - p2 * ksc) * bsc;
                          sl2 = v_f32_mac_b(kv.v1, d, sl2); sh2 = v_f32_mac_b(kv.v2, d, sh2); }
                        { const float64 d = (m5_bcast_dg0(vv.v2, 1) - p3 * ksc) * bsc;
                          sl3 = v_f32_mac_b(kv.v1, d, sl3); sh3 = v_f32_mac_b(kv.v2, d, sh3); }
                    } else {
                        p0 *= ksc; p1 *= ksc; p2 *= ksc; p3 *= ksc;
                        float64 y4 = v_f32_sel_eq_i32_b(ilanes, 1, p1, p0);
                        y4 = v_f32_sel_eq_i32_b(ilanes, 2, p2, y4);
                        y4 = v_f32_sel_eq_i32_b(ilanes, 3, p3, y4);
                        int5 yc = {rb, h, t, 0, 0};
                        v_f32_st_tnsr_partial(yc, y_out, y4, 3, 0);
                    }
                }

                const int ob = g_ob[s];
                int5 so = {0, rb, h, ob, 0};
                v_f32_st_tnsr(so, ssm_out, sl0); so[0] = 64;
                v_f32_st_tnsr(so, ssm_out, sh0); so[0] = 0; so[1] = rb + 1;
                v_f32_st_tnsr(so, ssm_out, sl1); so[0] = 64;
                v_f32_st_tnsr(so, ssm_out, sh1); so[0] = 0; so[1] = rb + 2;
                v_f32_st_tnsr(so, ssm_out, sl2); so[0] = 64;
                v_f32_st_tnsr(so, ssm_out, sh2); so[0] = 0; so[1] = rb + 3;
                v_f32_st_tnsr(so, ssm_out, sl3); so[0] = 64;
                v_f32_st_tnsr(so, ssm_out, sh3);
            }
        }
    }
}
