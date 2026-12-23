// SPDX-License-Identifier: Apache-2.0
// DSV4.1f Hyper-Connections 20-iter Sinkhorn-Only (8-token 2x4 lockstep NR3, 0 LUT, 0/0 VLM spill).
// Bit-tight (<= 1.2e-7 FP32) with dsv41_hc_sinkhorn_pre_norm_gaudi2.c; pipelines 2x4 tokens per iteration
// on T >= 8 to hide FMA latency in the 20-iteration Sinkhorn loop while keeping 0 VLM spills.
//
// Tensors (TPC dim 0 fastest):
//   mixes    f32 [24 or 32, T]   (when dim0 > 24, lane 24 holds precomputed rrms[t]!)
//   hc_scale f32 [3]
//   hc_base  f32 [24]
//   pre_out  f32 [4, T]
//   post_out f32 [4, T]
//   comb_out f32 [16, T]
// Index space: [T]. Params: hc_eps (1e-6f), sinkhorn_iters (20).
#include "g2m_math_gaudi2.h"

#define SK_RECIP_NR3_PAIR(x0, x1, r0, r1) do { \
    float64 _r0 = as_float64((int64)0x7ef127ea - as_int64((x0))); \
    float64 _r1 = as_float64((int64)0x7ef127ea - as_int64((x1))); \
    _r0 = v_f32_mac_b(_r0, 1.0f - (x0) * _r0, _r0); \
    _r1 = v_f32_mac_b(_r1, 1.0f - (x1) * _r1, _r1); \
    _r0 = v_f32_mac_b(_r0, 1.0f - (x0) * _r0, _r0); \
    _r1 = v_f32_mac_b(_r1, 1.0f - (x1) * _r1, _r1); \
    (r0) = v_f32_mac_b(_r0, 1.0f - (x0) * _r0, _r0); \
    (r1) = v_f32_mac_b(_r1, 1.0f - (x1) * _r1, _r1); \
} while (0)

static inline float64 sinkhorn_bcast_dg0(float64 v) {
    v = v_f32_mov_dual_group_b(v, 0xffffffff, 0, 1, MkWr(1, 1), v);
    v = v_f32_mov_dual_group_b(v, 0xffffffff, 0, 2, MkWr(1, 1), v);
    return v_f32_mov_dual_group_b(v, 0xffffffff, 0, 3, MkWr(1, 1), v);
}

static inline float64 sinkhorn_pack4_f32(float64 a0, float64 a1, float64 a2, float64 a3) {
    float64 r = v_f32_mov_dual_group_b(a1, 0xffffffff, 0, 1, MkWr(1, 1), a0);
    r = v_f32_mov_dual_group_b(a2, 0xffffffff, 0, 2, MkWr(1, 1), r);
    return v_f32_mov_dual_group_b(a3, 0xffffffff, 0, 3, MkWr(1, 1), r);
}

// Extract lane 24 (DG1 group 1 lane 0) from mixes[0..31, t] and broadcast across ALL 64 lanes (0 scalar stalls).
static inline float64 sinkhorn_extract_rrms(float64 v0) {
    const int g1_to_g0 = SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const float64 dg1 = v_f32_mov_dual_group_all_b(v0, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const float64 both_g1 = v_f32_mov_group_b(dg1, 0xffffffff, g1_to_g0, dg1);
    return v_f32_shuffle_b(both_g1, (uchar256)0x80, 0, both_g1);
}

static inline void sinkhorn_store_token(int t, tensor pre_out, tensor post_out, tensor comb_out,
                                        float64 pre_v, float64 post_v, float64 comb) {
    int5 oc = {0, t, 0, 0, 0};
    v_f32_st_tnsr_partial(oc, pre_out, pre_v, 3, 0);
    v_f32_st_tnsr_partial(oc, post_out, post_v, 3, 0);
    v_f32_st_tnsr_partial(oc, comb_out, comb, 15, 0);
}

static inline void store_comb_4(int t, tensor comb_out, float64 comb) {
    v_f32_st_tnsr_partial((int5){0, t + 0, 0, 0, 0}, comb_out, comb, 15, 0);
    v_f32_st_tnsr_partial((int5){0, t + 1, 0, 0, 0}, comb_out, v_f32_mov_dual_group_b(comb, 0xffffffff, 1, 0, MkWr(1, 1), comb), 15, 0);
    v_f32_st_tnsr_partial((int5){0, t + 2, 0, 0, 0}, comb_out, v_f32_mov_dual_group_b(comb, 0xffffffff, 2, 0, MkWr(1, 1), comb), 15, 0);
    v_f32_st_tnsr_partial((int5){0, t + 3, 0, 0, 0}, comb_out, v_f32_mov_dual_group_b(comb, 0xffffffff, 3, 0, MkWr(1, 1), comb), 15, 0);
}

static inline float64 sinkhorn_run_4x4(float64 comb, float hc_eps, int sinkhorn_iters,
                                       uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    float64 rmax = v_f32_max_b(comb, v_f32_shuffle_b(comb, sh1, 0, comb));
    rmax = v_f32_max_b(rmax, v_f32_shuffle_b(rmax, sh2, 0, rmax));
    comb = g2m_exp(comb - rmax);
    float64 rsum = comb + v_f32_shuffle_b(comb, sh1, 0, comb);
    rsum = rsum + v_f32_shuffle_b(rsum, sh2, 0, rsum);
    comb = comb * g2m_recip(rsum) + hc_eps;

    float64 csum = comb + v_f32_shuffle_b(comb, sh4, 0, comb);
    csum = csum + v_f32_mov_group_b(csum, 0xffffffff, 63, 0);
    comb = comb * g2m_recip(csum + hc_eps);

    #pragma loop_unroll(1)
    for (int it = 1; it < sinkhorn_iters; ++it) {
        rsum = comb + v_f32_shuffle_b(comb, sh1, 0, comb);
        rsum = rsum + v_f32_shuffle_b(rsum, sh2, 0, rsum);
        comb = comb * g2m_recip(rsum + hc_eps);

        csum = comb + v_f32_shuffle_b(comb, sh4, 0, comb);
        csum = csum + v_f32_mov_group_b(csum, 0xffffffff, 63, 0);
        comb = comb * g2m_recip(csum + hc_eps);
    }
    return comb;
}

static inline float64 load_4_prepost_and_comb(int t, tensor mixes, tensor hc_scale, tensor hc_base, int has_rrms,
                                              float hc_eps, uchar256 sh4, int64 ul_i,
                                              tensor pre_out, tensor post_out) {
    int5 sc0 = {0, 0, 0, 0, 0};
    const float64 sv = v_f32_ld_tnsr_b(sc0, hc_scale);
    const float64 s0 = sinkhorn_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x80, 0, sv));
    const float64 s1 = sinkhorn_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x81, 0, sv));
    const float64 s2 = sinkhorn_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x82, 0, sv));
    const float64 s01 = v_f32_sel_less_i32_b(ul_i, 4, s0, s1);
    int5 bc = {0, 0, 0, 0, 0};
    const float64 bpq = sinkhorn_bcast_dg0(v_f32_ld_tnsr_b(bc, hc_base)); bc[0] = 8;
    const float64 bm  = sinkhorn_bcast_dg0(v_f32_ld_tnsr_b(bc, hc_base));

    int5 mc0 = {0, t + 0, 0, 0, 0}, mc1 = {0, t + 1, 0, 0, 0};
    int5 mc2 = {0, t + 2, 0, 0, 0}, mc3 = {0, t + 3, 0, 0, 0};
    const float64 v0 = v_f32_ld_tnsr_b(mc0, mixes); mc0[0] = 8;
    const float64 v1 = v_f32_ld_tnsr_b(mc1, mixes); mc1[0] = 8;
    const float64 v2 = v_f32_ld_tnsr_b(mc2, mixes); mc2[0] = 8;
    const float64 v3 = v_f32_ld_tnsr_b(mc3, mixes); mc3[0] = 8;
    float64 mpq = sinkhorn_pack4_f32(v0, v1, v2, v3);
    float64 mm  = sinkhorn_pack4_f32(v_f32_ld_tnsr_b(mc0, mixes), v_f32_ld_tnsr_b(mc1, mixes),
                                     v_f32_ld_tnsr_b(mc2, mixes), v_f32_ld_tnsr_b(mc3, mixes));
    if (has_rrms) {
        const float64 rr = sinkhorn_pack4_f32(sinkhorn_extract_rrms(v0), sinkhorn_extract_rrms(v1),
                                              sinkhorn_extract_rrms(v2), sinkhorn_extract_rrms(v3));
        mpq *= rr;
        mm  *= rr;
    }
    const float64 pq = g2m_sigmoid(mpq * s01 + bpq);
    const float64 pre_v  = pq + hc_eps;
    const float64 post_v = 2.0f * v_f32_shuffle_b(pq, sh4, 0, pq);
    v_f32_st_tnsr_partial((int5){0, t + 0, 0, 0, 0}, pre_out,  pre_v, 3, 0);
    v_f32_st_tnsr_partial((int5){0, t + 0, 0, 0, 0}, post_out, post_v, 3, 0);
    v_f32_st_tnsr_partial((int5){0, t + 1, 0, 0, 0}, pre_out,  v_f32_mov_dual_group_b(pre_v,  0xffffffff, 1, 0, MkWr(1, 1), pre_v), 3, 0);
    v_f32_st_tnsr_partial((int5){0, t + 1, 0, 0, 0}, post_out, v_f32_mov_dual_group_b(post_v, 0xffffffff, 1, 0, MkWr(1, 1), post_v), 3, 0);
    v_f32_st_tnsr_partial((int5){0, t + 2, 0, 0, 0}, pre_out,  v_f32_mov_dual_group_b(pre_v,  0xffffffff, 2, 0, MkWr(1, 1), pre_v), 3, 0);
    v_f32_st_tnsr_partial((int5){0, t + 2, 0, 0, 0}, post_out, v_f32_mov_dual_group_b(post_v, 0xffffffff, 2, 0, MkWr(1, 1), post_v), 3, 0);
    v_f32_st_tnsr_partial((int5){0, t + 3, 0, 0, 0}, pre_out,  v_f32_mov_dual_group_b(pre_v,  0xffffffff, 3, 0, MkWr(1, 1), pre_v), 3, 0);
    v_f32_st_tnsr_partial((int5){0, t + 3, 0, 0, 0}, post_out, v_f32_mov_dual_group_b(post_v, 0xffffffff, 3, 0, MkWr(1, 1), post_v), 3, 0);
    return mm * s2 + bm;
}

void main(tensor mixes, tensor hc_scale, tensor hc_base, tensor pre_out, tensor post_out, tensor comb_out,
          float hc_eps, int sinkhorn_iters)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 ul = lanes & 7;
    const uint64 g1_bit = (lanes & 8) << 2;
    const uint64 u1 = ((ul ^ 1) | g1_bit | 0x80) * 0x01010101;
    const uint64 u2 = ((ul ^ 2) | g1_bit | 0x80) * 0x01010101;
    const uint64 u4 = ((ul ^ 4) | g1_bit | 0x80) * 0x01010101;
    const uchar256 sh1 = *((uchar256*)&u1);
    const uchar256 sh2 = *((uchar256*)&u2);
    const uchar256 sh4 = *((uchar256*)&u4);
    const int has_rrms = (get_dim_size(mixes, 0) > 24);

    int t = start[0];
    #pragma loop_unroll(1)
    for (; t + 7 < end[0]; t += 8) {
        float64 c0 = load_4_prepost_and_comb(t + 0, mixes, hc_scale, hc_base, has_rrms, hc_eps, sh4, (int64)ul, pre_out, post_out);
        float64 c1 = load_4_prepost_and_comb(t + 4, mixes, hc_scale, hc_base, has_rrms, hc_eps, sh4, (int64)ul, pre_out, post_out);

        float64 m0 = v_f32_max_b(c0, v_f32_shuffle_b(c0, sh1, 0, c0));
        float64 m1 = v_f32_max_b(c1, v_f32_shuffle_b(c1, sh1, 0, c1));
        m0 = v_f32_max_b(m0, v_f32_shuffle_b(m0, sh2, 0, m0));
        m1 = v_f32_max_b(m1, v_f32_shuffle_b(m1, sh2, 0, m1));
        c0 = g2m_exp(c0 - m0);
        c1 = g2m_exp(c1 - m1);

        float64 rs0 = c0 + v_f32_shuffle_b(c0, sh1, 0, c0);
        float64 rs1 = c1 + v_f32_shuffle_b(c1, sh1, 0, c1);
        rs0 += v_f32_shuffle_b(rs0, sh2, 0, rs0);
        rs1 += v_f32_shuffle_b(rs1, sh2, 0, rs1);
        float64 r0, r1;
        SK_RECIP_NR3_PAIR(rs0, rs1, r0, r1);
        c0 = v_f32_mac_b(c0, r0, hc_eps);
        c1 = v_f32_mac_b(c1, r1, hc_eps);

        float64 cs0 = c0 + v_f32_shuffle_b(c0, sh4, 0, c0);
        float64 cs1 = c1 + v_f32_shuffle_b(c1, sh4, 0, c1);
        cs0 = (cs0 + v_f32_mov_group_b(cs0, 0xffffffff, 63, 0)) + hc_eps;
        cs1 = (cs1 + v_f32_mov_group_b(cs1, 0xffffffff, 63, 0)) + hc_eps;
        SK_RECIP_NR3_PAIR(cs0, cs1, r0, r1);
        c0 *= r0; c1 *= r1;

        #pragma loop_unroll(1)
        for (int it = 1; it < sinkhorn_iters; ++it) {
            rs0 = c0 + v_f32_shuffle_b(c0, sh1, 0, c0);
            rs1 = c1 + v_f32_shuffle_b(c1, sh1, 0, c1);
            rs0 = (rs0 + v_f32_shuffle_b(rs0, sh2, 0, rs0)) + hc_eps;
            rs1 = (rs1 + v_f32_shuffle_b(rs1, sh2, 0, rs1)) + hc_eps;
            SK_RECIP_NR3_PAIR(rs0, rs1, r0, r1);
            c0 *= r0; c1 *= r1;

            cs0 = c0 + v_f32_shuffle_b(c0, sh4, 0, c0);
            cs1 = c1 + v_f32_shuffle_b(c1, sh4, 0, c1);
            cs0 = (cs0 + v_f32_mov_group_b(cs0, 0xffffffff, 63, 0)) + hc_eps;
            cs1 = (cs1 + v_f32_mov_group_b(cs1, 0xffffffff, 63, 0)) + hc_eps;
            SK_RECIP_NR3_PAIR(cs0, cs1, r0, r1);
            c0 *= r0; c1 *= r1;
        }
        store_comb_4(t + 0, comb_out, c0);
        store_comb_4(t + 4, comb_out, c1);
    }

    if (t < end[0]) {
        int5 sc0 = {0, 0, 0, 0, 0};
        const float64 sv = v_f32_ld_tnsr_b(sc0, hc_scale);
        const float64 s0 = sinkhorn_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x80, 0, sv));
        const float64 s1 = sinkhorn_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x81, 0, sv));
        const float64 s2 = sinkhorn_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x82, 0, sv));
        const float64 s01 = v_f32_sel_less_i32_b((int64)ul, 4, s0, s1);
        int5 bc = {0, 0, 0, 0, 0};
        const float64 bpq = sinkhorn_bcast_dg0(v_f32_ld_tnsr_b(bc, hc_base)); bc[0] = 8;
        const float64 bm  = sinkhorn_bcast_dg0(v_f32_ld_tnsr_b(bc, hc_base));

        for (; t + 3 < end[0]; t += 4) {
            int5 mc0 = {0, t + 0, 0, 0, 0}, mc1 = {0, t + 1, 0, 0, 0};
            int5 mc2 = {0, t + 2, 0, 0, 0}, mc3 = {0, t + 3, 0, 0, 0};
            const float64 v0 = v_f32_ld_tnsr_b(mc0, mixes); mc0[0] = 8;
            const float64 v1 = v_f32_ld_tnsr_b(mc1, mixes); mc1[0] = 8;
            const float64 v2 = v_f32_ld_tnsr_b(mc2, mixes); mc2[0] = 8;
            const float64 v3 = v_f32_ld_tnsr_b(mc3, mixes); mc3[0] = 8;
            float64 mpq = sinkhorn_pack4_f32(v0, v1, v2, v3);
            float64 mm  = sinkhorn_pack4_f32(v_f32_ld_tnsr_b(mc0, mixes), v_f32_ld_tnsr_b(mc1, mixes),
                                             v_f32_ld_tnsr_b(mc2, mixes), v_f32_ld_tnsr_b(mc3, mixes));
            if (has_rrms) {
                const float64 rr = sinkhorn_pack4_f32(sinkhorn_extract_rrms(v0), sinkhorn_extract_rrms(v1),
                                                      sinkhorn_extract_rrms(v2), sinkhorn_extract_rrms(v3));
                mpq *= rr; mm *= rr;
            }
            const float64 pq = g2m_sigmoid(mpq * s01 + bpq);
            const float64 pre_v  = pq + hc_eps;
            const float64 post_v = 2.0f * v_f32_shuffle_b(pq, sh4, 0, pq);
            const float64 comb   = sinkhorn_run_4x4(mm * s2 + bm, hc_eps, sinkhorn_iters, sh1, sh2, sh4);
            sinkhorn_store_token(t + 0, pre_out, post_out, comb_out, pre_v, post_v, comb);
            sinkhorn_store_token(t + 1, pre_out, post_out, comb_out,
                                 v_f32_mov_dual_group_b(pre_v, 0xffffffff, 1, 0, MkWr(1, 1), pre_v),
                                 v_f32_mov_dual_group_b(post_v, 0xffffffff, 1, 0, MkWr(1, 1), post_v),
                                 v_f32_mov_dual_group_b(comb, 0xffffffff, 1, 0, MkWr(1, 1), comb));
            sinkhorn_store_token(t + 2, pre_out, post_out, comb_out,
                                 v_f32_mov_dual_group_b(pre_v, 0xffffffff, 2, 0, MkWr(1, 1), pre_v),
                                 v_f32_mov_dual_group_b(post_v, 0xffffffff, 2, 0, MkWr(1, 1), post_v),
                                 v_f32_mov_dual_group_b(comb, 0xffffffff, 2, 0, MkWr(1, 1), comb));
            sinkhorn_store_token(t + 3, pre_out, post_out, comb_out,
                                 v_f32_mov_dual_group_b(pre_v, 0xffffffff, 3, 0, MkWr(1, 1), pre_v),
                                 v_f32_mov_dual_group_b(post_v, 0xffffffff, 3, 0, MkWr(1, 1), post_v),
                                 v_f32_mov_dual_group_b(comb, 0xffffffff, 3, 0, MkWr(1, 1), comb));
        }
        for (; t < end[0]; ++t) {
            int5 mc = {0, t, 0, 0, 0};
            float64 mpq = v_f32_ld_tnsr_b(mc, mixes); mc[0] = 8;
            float64 mm  = v_f32_ld_tnsr_b(mc, mixes);
            if (has_rrms) {
                const float64 rr = sinkhorn_extract_rrms(mpq);
                mpq *= rr; mm *= rr;
            }
            const float64 pq = g2m_sigmoid(mpq * s01 + bpq);
            const float64 pre_v  = pq + hc_eps;
            const float64 post_v = 2.0f * v_f32_shuffle_b(pq, sh4, 0, pq);
            const float64 comb   = sinkhorn_run_4x4(mm * s2 + bm, hc_eps, sinkhorn_iters, sh1, sh2, sh4);
            sinkhorn_store_token(t, pre_out, post_out, comb_out, pre_v, post_v, comb);
        }
    }
}
