// SPDX-License-Identifier: Apache-2.0
// DSV4.1f Hyper-Connections post update (exact match to model.py:965, 0 LUT, 0/0 VLM spill):
//   h_out[d, c, t] = bf16(post[c, t] * sub_out[d, t] + sum_{r=0..3} comb[r*4 + c, t] * residual[d, r, t])
// Optionally adds a second sublayer branch (add_aux != 0 -> sub_out + aux_out, e.g. y_moe + shared_out).
// Uses Apache-2.0 1Cat-inspired L2-cached vector gate loads (v_f32_ld_tnsr_partial_b) + 4-stream lockstep
// FMA on !comb_tr to eliminate 20 contending scalar s_f32_ld_g stalls (1.13x-1.45x faster, bit-exact, 0 spills).
//
// Tensors (TPC dim 0 fastest):
//   sub_out  bf16 [5120, T]
//   aux_out  bf16 [5120, T]     (used only if add_aux != 0; pass sub_out dummy otherwise)
//   residual bf16 [5120, 4, T]  (all 4 streams loaded before any h_out store -> IN-PLACE SAFE!)
//   post     f32  [4, T]
//   comb     f32  [16, T]
//   h_out    bf16 [5120, 4, T]
// Index space: [40 * T] (40 tiles of 128 dims = 5120).
// Params: add_aux bits: bit 0 = add aux_out, bit 1 = sub_out is F32 [even64, odd64] (0 shuffles!),
//         bit 2 = AllGather rank-sum over sub_out dim 2 (sub_out is [5120, T, W] from hcclAllGather!),
//         bit 3 = comb is transposed [T, 16] (from dsv41_sinkhorn_64lane_gaudi2!),
//         bit 4 = sub_out is 256-col interleaved BF16 (delayed de-interleave after ReduceScatter!),
//         bit 5 = aux_out is AllGather rank-sum over dim 2 (aux_out is [5120, T, W_aux] from hcclAllGather!).
#include "g2m_math_gaudi2.h"

__local__ float hc_post_p_loc[4];
__local__ float hc_post_c_loc[16];

static inline float64 hc_gate(float64 values, int lane) {
    return v_f32_shuffle_b(values, (uchar256)(0x80 | (lane & 7) | ((lane & 8) << 2)), 0, values);
}

void main(tensor sub_out, tensor aux_out, tensor residual, tensor post, tensor comb, tensor h_out, int add_aux)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NT = get_dim_size(sub_out, 0) >> 7;  // 40
    const int aux = add_aux & 1;
    const int f32_sub = (add_aux >> 1) & 1;
    const int ag_reduce = (add_aux >> 2) & 1;
    const int W = ag_reduce ? get_dim_size(sub_out, 2) : 1;
    const int comb_tr = (add_aux >> 3) & 1;
    const int deinter_sub = (add_aux >> 4) & 1;
    const int aux_ag = (add_aux >> 5) & 1;
    const int W_aux = (aux && aux_ag) ? get_dim_size(aux_out, 2) : 1;
    int cached_t = -1;

    // Exact fast divide by 40 for start[0] < 65536*40 (avoids multi-cycle integer division).
    int t = (NT == 40) ? (int)(((unsigned int)start[0] * 52429u) >> 21) : (start[0] / NT);
    int tile = start[0] - t * NT;

    float64 post_v = 0.0f;
    float64 comb_v = 0.0f;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int d0 = tile << 7;

        if (t != cached_t) {
            cached_t = t;
            if (!comb_tr) {
                const float64 p4  = v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, post, 3, 0);
                const float64 c16 = v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, comb, 15, 0);
                post_v = v_f32_mov_dual_group_all_b(p4,  0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                comb_v = v_f32_mov_dual_group_all_b(c16, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            } else {
                for (int c = 0; c < 4; ++c) {
                    int5 pc = {c, t, 0, 0, 0};
                    hc_post_p_loc[c] = s_f32_ld_g((__global__ float*)gen_addr(pc, post));
                }
                for (int k = 0; k < 16; ++k) {
                    int5 cc = {t, k, 0, 0, 0};
                    hc_post_c_loc[k] = s_f32_ld_g((__global__ float*)gen_addr(cc, comb));
                }
            }
        }

        int5 sc = {d0, t, 0, 0, 0};
        float64_pair_t x;
        if (f32_sub) {
            int5 sc1 = {d0 + 64, t, 0, 0, 0};
            x.v1 = v_f32_ld_tnsr_b(sc, sub_out, SW_L0CS);
            x.v2 = v_f32_ld_tnsr_b(sc1, sub_out, SW_L0CS);
            for (int r = 1; r < W; ++r) {
                sc[2] = r;
                sc1[2] = r;
                x.v1 = x.v1 + v_f32_ld_tnsr_b(sc, sub_out, SW_L0CS);
                x.v2 = x.v2 + v_f32_ld_tnsr_b(sc1, sub_out, SW_L0CS);
            }
            if (deinter_sub) {
                // 1Cat + FP32 orthogonal path: sub_out is natural linear F32 [d0..d0+63, d0+64..d0+127].
                x = g2m_nat_to_eo(x.v1, x.v2);
            }
        } else if (deinter_sub) {
            const int base = d0 & ~255;
            int5 sc0 = {base, t, 0, 0, 0};
            int5 sc1 = {base + 128, t, 0, 0, 0};
            const float64_pair_t pa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc0, sub_out));
            const float64_pair_t pb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc1, sub_out));
            const float64 lo = (tile & 1) ? pa.v2 : pa.v1;
            const float64 hi = (tile & 1) ? pb.v2 : pb.v1;
            x = v_convert_bf16_to_f32_all_b(g2m_f32_pair_to_bf16_fast(lo, hi));
        } else {
            x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, sub_out, SW_L0CS));
            for (int r = 1; r < W; ++r) {
                sc[2] = r;
                const float64_pair_t xr = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, sub_out, SW_L0CS));
                x.v1 = x.v1 + xr.v1;
                x.v2 = x.v2 + xr.v2;
            }
            if (ag_reduce) {
                x = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(x));
            }
        }
        sc[2] = 0;
        if (aux) {
            float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, aux_out, SW_L0CS));
            for (int r = 1; r < W_aux; ++r) {
                sc[2] = r;
                const float64_pair_t ar = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, aux_out, SW_L0CS));
                a.v1 = a.v1 + ar.v1;
                a.v2 = a.v2 + ar.v2;
            }
            if (aux_ag) {
                a = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(a));
            }
            x.v1 = x.v1 + a.v1;
            x.v2 = x.v2 + a.v2;
            // Match model.py: ffn_out = (y_moe + s_out).to(bf16) before hc_post
            x = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(x));
        }

        int5 rc0 = {d0, 0, t, 0, 0};
        int5 rc1 = {d0, 1, t, 0, 0};
        int5 rc2 = {d0, 2, t, 0, 0};
        int5 rc3 = {d0, 3, t, 0, 0};

        if (!comb_tr) {
            const bfloat128 br0 = v_bf16_ld_tnsr_b(rc0, residual, SW_L0CS);
            const bfloat128 br1 = v_bf16_ld_tnsr_b(rc1, residual, SW_L0CS);
            float64 y0e = x.v1 * hc_gate(post_v, 0), y1e = x.v1 * hc_gate(post_v, 1);
            float64 y2e = x.v1 * hc_gate(post_v, 2), y3e = x.v1 * hc_gate(post_v, 3);
            float64 y0o = x.v2 * hc_gate(post_v, 0), y1o = x.v2 * hc_gate(post_v, 1);
            float64 y2o = x.v2 * hc_gate(post_v, 2), y3o = x.v2 * hc_gate(post_v, 3);
            const bfloat128 br2 = v_bf16_ld_tnsr_b(rc2, residual, SW_L0CS);
            const bfloat128 br3 = v_bf16_ld_tnsr_b(rc3, residual, SW_L0CS);
            {
                const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(br0);
                y0e = v_f32_mac_b(r0.v1, hc_gate(comb_v,  0), y0e); y0o = v_f32_mac_b(r0.v2, hc_gate(comb_v,  0), y0o);
                y1e = v_f32_mac_b(r0.v1, hc_gate(comb_v,  1), y1e); y1o = v_f32_mac_b(r0.v2, hc_gate(comb_v,  1), y1o);
                y2e = v_f32_mac_b(r0.v1, hc_gate(comb_v,  2), y2e); y2o = v_f32_mac_b(r0.v2, hc_gate(comb_v,  2), y2o);
                y3e = v_f32_mac_b(r0.v1, hc_gate(comb_v,  3), y3e); y3o = v_f32_mac_b(r0.v2, hc_gate(comb_v,  3), y3o);
            }
            {
                const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(br1);
                y0e = v_f32_mac_b(r1.v1, hc_gate(comb_v,  4), y0e); y0o = v_f32_mac_b(r1.v2, hc_gate(comb_v,  4), y0o);
                y1e = v_f32_mac_b(r1.v1, hc_gate(comb_v,  5), y1e); y1o = v_f32_mac_b(r1.v2, hc_gate(comb_v,  5), y1o);
                y2e = v_f32_mac_b(r1.v1, hc_gate(comb_v,  6), y2e); y2o = v_f32_mac_b(r1.v2, hc_gate(comb_v,  6), y2o);
                y3e = v_f32_mac_b(r1.v1, hc_gate(comb_v,  7), y3e); y3o = v_f32_mac_b(r1.v2, hc_gate(comb_v,  7), y3o);
            }
            {
                const float64_pair_t r2 = v_convert_bf16_to_f32_all_b(br2);
                y0e = v_f32_mac_b(r2.v1, hc_gate(comb_v,  8), y0e); y0o = v_f32_mac_b(r2.v2, hc_gate(comb_v,  8), y0o);
                y1e = v_f32_mac_b(r2.v1, hc_gate(comb_v,  9), y1e); y1o = v_f32_mac_b(r2.v2, hc_gate(comb_v,  9), y1o);
                y2e = v_f32_mac_b(r2.v1, hc_gate(comb_v, 10), y2e); y2o = v_f32_mac_b(r2.v2, hc_gate(comb_v, 10), y2o);
                y3e = v_f32_mac_b(r2.v1, hc_gate(comb_v, 11), y3e); y3o = v_f32_mac_b(r2.v2, hc_gate(comb_v, 11), y3o);
            }
            {
                const float64_pair_t r3 = v_convert_bf16_to_f32_all_b(br3);
                y0e = v_f32_mac_b(r3.v1, hc_gate(comb_v, 12), y0e); y0o = v_f32_mac_b(r3.v2, hc_gate(comb_v, 12), y0o);
                y1e = v_f32_mac_b(r3.v1, hc_gate(comb_v, 13), y1e); y1o = v_f32_mac_b(r3.v2, hc_gate(comb_v, 13), y1o);
                y2e = v_f32_mac_b(r3.v1, hc_gate(comb_v, 14), y2e); y2o = v_f32_mac_b(r3.v2, hc_gate(comb_v, 14), y2o);
                y3e = v_f32_mac_b(r3.v1, hc_gate(comb_v, 15), y3e); y3o = v_f32_mac_b(r3.v2, hc_gate(comb_v, 15), y3o);
            }
            v_bf16_st_tnsr(rc0, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){y0e, y0o}));
            v_bf16_st_tnsr(rc1, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){y1e, y1o}));
            v_bf16_st_tnsr(rc2, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){y2e, y2o}));
            v_bf16_st_tnsr(rc3, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){y3e, y3o}));
        } else {
            const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc0, residual, SW_L0CS));
            const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc1, residual, SW_L0CS));
            const float64_pair_t r2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc2, residual, SW_L0CS));
            const float64_pair_t r3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(rc3, residual, SW_L0CS));
            for (int c = 0; c < 4; ++c) {
                const float pst = hc_post_p_loc[c];
                const float c0 = hc_post_c_loc[c], c1 = hc_post_c_loc[4 + c];
                const float c2 = hc_post_c_loc[8 + c], c3 = hc_post_c_loc[12 + c];
                float64_pair_t y;
                y.v1 = v_f32_mac_b(r3.v1, c3, v_f32_mac_b(r2.v1, c2, v_f32_mac_b(r1.v1, c1, v_f32_mac_b(r0.v1, c0, x.v1 * pst))));
                y.v2 = v_f32_mac_b(r3.v2, c3, v_f32_mac_b(r2.v2, c2, v_f32_mac_b(r1.v2, c1, v_f32_mac_b(r0.v2, c0, x.v2 * pst))));
                int5 oc = {d0, c, t, 0, 0};
                v_bf16_st_tnsr(oc, h_out, v_convert_f32_to_bf16_all_b(y));
            }
        }

        if (++tile == NT) { tile = 0; ++t; }
    }
}
