// DSV4.1f Multi-TPC Split + NR3 Sinkhorn-Only (Wave 4A 1B, 0 LUT, 0/0 VLM spill, <12 KiB .text).
// Exact 6-tensor + 2-scalar ABI preserved:
//   split_mode is encoded in bit 16 (0x10000) of sinkhorn_iters; actual iters = sinkhorn_iters & 0xffff.
//   - split_mode != 0 (T <= 12, grid = [2 * T]): wi = 2*t runs 4x4 Sinkhorn (comb_out),
//     wi = 2*t+1 runs pre/post sigmoid (pre_out, post_out) in parallel.
//   - split_mode == 0 (grid = [T]): 8-token 2x4 lockstep NR3 + NR3 tail.
//
// Tensors (TPC dim 0 fastest):
//   0: mixes    f32 [24 or 32, T]   (dim0 > 24 => lane 24 = rrms[t])
//   1: hc_scale f32 [3]
//   2: hc_base  f32 [24]
//   3: pre_out  f32 [4, T]
//   4: post_out f32 [4, T]
//   5: comb_out f32 [16, T]
// Params: hc_eps (1e-6f), sinkhorn_iters (iters | (split_mode << 16)).
#include "g2m_math_gaudi2.h"

#define SK2_RECIP_NR3(x, r) do { \
    float64 _r = as_float64((int64)0x7ef127ea - as_int64((x))); \
    _r = v_f32_mac_b(_r, v_f32_mac_b(-(x), _r, 1.0f), _r); \
    _r = v_f32_mac_b(_r, v_f32_mac_b(-(x), _r, 1.0f), _r); \
    (r) = v_f32_mac_b(_r, v_f32_mac_b(-(x), _r, 1.0f), _r); \
} while (0)

#define SK2_RECIP_NR3_PAIR(x0, x1, r0, r1) do { \
    float64 _r0 = as_float64((int64)0x7ef127ea - as_int64((x0))); \
    float64 _r1 = as_float64((int64)0x7ef127ea - as_int64((x1))); \
    _r0 = v_f32_mac_b(_r0, v_f32_mac_b(-(x0), _r0, 1.0f), _r0); \
    _r1 = v_f32_mac_b(_r1, v_f32_mac_b(-(x1), _r1, 1.0f), _r1); \
    _r0 = v_f32_mac_b(_r0, v_f32_mac_b(-(x0), _r0, 1.0f), _r0); \
    _r1 = v_f32_mac_b(_r1, v_f32_mac_b(-(x1), _r1, 1.0f), _r1); \
    (r0) = v_f32_mac_b(_r0, v_f32_mac_b(-(x0), _r0, 1.0f), _r0); \
    (r1) = v_f32_mac_b(_r1, v_f32_mac_b(-(x1), _r1, 1.0f), _r1); \
} while (0)

static inline float64 sk2_bcast_dg0(float64 v) {
    v = v_f32_mov_dual_group_b(v, 0xffffffff, 0, 1, MkWr(1, 1), v);
    v = v_f32_mov_dual_group_b(v, 0xffffffff, 0, 2, MkWr(1, 1), v);
    return v_f32_mov_dual_group_b(v, 0xffffffff, 0, 3, MkWr(1, 1), v);
}

static inline float64 sk2_pack4(float64 a0, float64 a1, float64 a2, float64 a3) {
    float64 r = v_f32_mov_dual_group_b(a1, 0xffffffff, 0, 1, MkWr(1, 1), a0);
    r = v_f32_mov_dual_group_b(a2, 0xffffffff, 0, 2, MkWr(1, 1), r);
    return v_f32_mov_dual_group_b(a3, 0xffffffff, 0, 3, MkWr(1, 1), r);
}

static inline float64 sk2_extract_rrms(float64 v0) {
    const int g1_to_g0 = SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const float64 dg1 = v_f32_mov_dual_group_all_b(v0, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const float64 both_g1 = v_f32_mov_group_b(dg1, 0xffffffff, g1_to_g0, dg1);
    return v_f32_shuffle_b(both_g1, (uchar256)0x80, 0, both_g1);
}

static inline float64 sk2_run_4x4_nr3(float64 comb, float hc_eps, int iters,
                                      uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    float64 rmax = v_f32_max_b(comb, v_f32_shuffle_b(comb, sh1, 0, comb));
    rmax = v_f32_max_b(rmax, v_f32_shuffle_b(rmax, sh2, 0, rmax));
    comb = g2m_exp(comb - rmax);
    const int n_it = (iters > 0) ? iters : 1;
#pragma loop_unroll(1)
    for (int it = 0; it < n_it; ++it) {
        const float add_r = (it == 0) ? 0.0f : hc_eps;
        const float add_p = (it == 0) ? hc_eps : 0.0f;
        float64 rsum = comb + v_f32_shuffle_b(comb, sh1, 0, comb);
        rsum = (rsum + v_f32_shuffle_b(rsum, sh2, 0, rsum)) + add_r;
        float64 inv;
        SK2_RECIP_NR3(rsum, inv);
        comb = v_f32_mac_b(comb, inv, add_p);

        float64 csum = comb + v_f32_shuffle_b(comb, sh4, 0, comb);
        csum = (csum + v_f32_mov_group_b(csum, 0xffffffff, 63, 0)) + hc_eps;
        SK2_RECIP_NR3(csum, inv);
        comb *= inv;
    }
    return comb;
}

void main(tensor mixes, tensor hc_scale, tensor hc_base, tensor pre_out, tensor post_out, tensor comb_out,
          float hc_eps, int sinkhorn_iters)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int split_mode = (sinkhorn_iters >> 16) & 1;
    const int iters = sinkhorn_iters & 0xffff;
    const int T_dim = get_dim_size(mixes, 1);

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

    int5 sc0 = {0, 0, 0, 0, 0};
    const float64 sv = v_f32_ld_tnsr_b(sc0, hc_scale);
    const float64 s0 = sk2_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x80, 0, sv));
    const float64 s1 = sk2_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x81, 0, sv));
    const float64 s2 = sk2_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x82, 0, sv));
    const float64 s01 = v_f32_sel_less_i32_b((int64)ul, 4, s0, s1);
    int5 bc = {0, 0, 0, 0, 0};
    const float64 bpq = sk2_bcast_dg0(v_f32_ld_tnsr_b(bc, hc_base)); bc[0] = 8;
    const float64 bm  = sk2_bcast_dg0(v_f32_ld_tnsr_b(bc, hc_base));

    // Batch mode (split_mode == 0, grid = [T]): 8-token 2x4 lockstep NR3!
    const int n_it = (iters > 0) ? iters : 1;
    int wi_cur = start[0];
    int wi_lim = end[0];
    if (split_mode == 0) {
        if (wi_lim > T_dim) wi_lim = T_dim;
#pragma loop_unroll(1)
        for (; wi_cur + 7 < wi_lim; wi_cur += 8) {
            const int t = wi_cur;
            float64 c0 = (float64)0.0f, c1 = (float64)0.0f;
#pragma loop_unroll(1)
            for (int g = 0; g < 2; ++g) {
                const int tb = t + g * 4;
                int5 m0 = {0, tb+0, 0, 0, 0}, m1 = {0, tb+1, 0, 0, 0};
                int5 m2 = {0, tb+2, 0, 0, 0}, m3 = {0, tb+3, 0, 0, 0};
                const float64 v0 = v_f32_ld_tnsr_b(m0, mixes); m0[0] = 8;
                const float64 v1 = v_f32_ld_tnsr_b(m1, mixes); m1[0] = 8;
                const float64 v2 = v_f32_ld_tnsr_b(m2, mixes); m2[0] = 8;
                const float64 v3 = v_f32_ld_tnsr_b(m3, mixes); m3[0] = 8;
                float64 mpq = sk2_pack4(v0, v1, v2, v3);
                float64 mm  = sk2_pack4(v_f32_ld_tnsr_b(m0, mixes), v_f32_ld_tnsr_b(m1, mixes),
                                        v_f32_ld_tnsr_b(m2, mixes), v_f32_ld_tnsr_b(m3, mixes));
                if (has_rrms) {
                    const float64 rr = sk2_pack4(sk2_extract_rrms(v0), sk2_extract_rrms(v1),
                                                 sk2_extract_rrms(v2), sk2_extract_rrms(v3));
                    mpq *= rr; mm *= rr;
                }
                const float64 pq = g2m_sigmoid(mpq * s01 + bpq);
                const float64 pre_v  = pq + hc_eps;
                const float64 post_v = 2.0f * v_f32_shuffle_b(pq, sh4, 0, pq);
                v_f32_st_tnsr_partial((int5){0, tb+0, 0, 0, 0}, pre_out,  pre_v, 3, 0);
                v_f32_st_tnsr_partial((int5){0, tb+0, 0, 0, 0}, post_out, post_v, 3, 0);
                v_f32_st_tnsr_partial((int5){0, tb+1, 0, 0, 0}, pre_out,  v_f32_mov_dual_group_b(pre_v,  0xffffffff, 1, 0, MkWr(1, 1), pre_v), 3, 0);
                v_f32_st_tnsr_partial((int5){0, tb+1, 0, 0, 0}, post_out, v_f32_mov_dual_group_b(post_v, 0xffffffff, 1, 0, MkWr(1, 1), post_v), 3, 0);
                v_f32_st_tnsr_partial((int5){0, tb+2, 0, 0, 0}, pre_out,  v_f32_mov_dual_group_b(pre_v,  0xffffffff, 2, 0, MkWr(1, 1), pre_v), 3, 0);
                v_f32_st_tnsr_partial((int5){0, tb+2, 0, 0, 0}, post_out, v_f32_mov_dual_group_b(post_v, 0xffffffff, 2, 0, MkWr(1, 1), post_v), 3, 0);
                v_f32_st_tnsr_partial((int5){0, tb+3, 0, 0, 0}, pre_out,  v_f32_mov_dual_group_b(pre_v,  0xffffffff, 3, 0, MkWr(1, 1), pre_v), 3, 0);
                v_f32_st_tnsr_partial((int5){0, tb+3, 0, 0, 0}, post_out, v_f32_mov_dual_group_b(post_v, 0xffffffff, 3, 0, MkWr(1, 1), post_v), 3, 0);
                if (g == 0) c0 = mm * s2 + bm;
                else        c1 = mm * s2 + bm;
            }
            float64 m0 = v_f32_max_b(c0, v_f32_shuffle_b(c0, sh1, 0, c0));
            float64 m1 = v_f32_max_b(c1, v_f32_shuffle_b(c1, sh1, 0, c1));
            m0 = v_f32_max_b(m0, v_f32_shuffle_b(m0, sh2, 0, m0));
            m1 = v_f32_max_b(m1, v_f32_shuffle_b(m1, sh2, 0, m1));
            c0 = g2m_exp(c0 - m0); c1 = g2m_exp(c1 - m1);
#pragma loop_unroll(1)
            for (int it = 0; it < n_it; ++it) {
                const float add_r = (it == 0) ? 0.0f : hc_eps;
                const float add_p = (it == 0) ? hc_eps : 0.0f;
                float64 rs0 = c0 + v_f32_shuffle_b(c0, sh1, 0, c0);
                float64 rs1 = c1 + v_f32_shuffle_b(c1, sh1, 0, c1);
                rs0 = (rs0 + v_f32_shuffle_b(rs0, sh2, 0, rs0)) + add_r;
                rs1 = (rs1 + v_f32_shuffle_b(rs1, sh2, 0, rs1)) + add_r;
                float64 r0, r1;
                SK2_RECIP_NR3_PAIR(rs0, rs1, r0, r1);
                c0 = v_f32_mac_b(c0, r0, add_p);
                c1 = v_f32_mac_b(c1, r1, add_p);
                float64 cs0 = c0 + v_f32_shuffle_b(c0, sh4, 0, c0);
                float64 cs1 = c1 + v_f32_shuffle_b(c1, sh4, 0, c1);
                cs0 = (cs0 + v_f32_mov_group_b(cs0, 0xffffffff, 63, 0)) + hc_eps;
                cs1 = (cs1 + v_f32_mov_group_b(cs1, 0xffffffff, 63, 0)) + hc_eps;
                SK2_RECIP_NR3_PAIR(cs0, cs1, r0, r1);
                c0 *= r0; c1 *= r1;
            }
            v_f32_st_tnsr_partial((int5){0, t+0, 0, 0, 0}, comb_out, c0, 15, 0);
            v_f32_st_tnsr_partial((int5){0, t+1, 0, 0, 0}, comb_out, v_f32_mov_dual_group_b(c0, 0xffffffff, 1, 0, MkWr(1, 1), c0), 15, 0);
            v_f32_st_tnsr_partial((int5){0, t+2, 0, 0, 0}, comb_out, v_f32_mov_dual_group_b(c0, 0xffffffff, 2, 0, MkWr(1, 1), c0), 15, 0);
            v_f32_st_tnsr_partial((int5){0, t+3, 0, 0, 0}, comb_out, v_f32_mov_dual_group_b(c0, 0xffffffff, 3, 0, MkWr(1, 1), c0), 15, 0);
            v_f32_st_tnsr_partial((int5){0, t+4, 0, 0, 0}, comb_out, c1, 15, 0);
            v_f32_st_tnsr_partial((int5){0, t+5, 0, 0, 0}, comb_out, v_f32_mov_dual_group_b(c1, 0xffffffff, 1, 0, MkWr(1, 1), c1), 15, 0);
            v_f32_st_tnsr_partial((int5){0, t+6, 0, 0, 0}, comb_out, v_f32_mov_dual_group_b(c1, 0xffffffff, 2, 0, MkWr(1, 1), c1), 15, 0);
            v_f32_st_tnsr_partial((int5){0, t+7, 0, 0, 0}, comb_out, v_f32_mov_dual_group_b(c1, 0xffffffff, 3, 0, MkWr(1, 1), c1), 15, 0);
        }
    }

    // Unified single-token tail (split_mode == 0) AND multi-TPC parallel split (split_mode != 0:
    // wi = 2*t runs 4x4 Sinkhorn; wi = 2*t+1 runs pre/post sigmoid). Single inlined copy of sigmoid & Sinkhorn!
#pragma loop_unroll(1)
    for (int wi = wi_cur; wi < wi_lim; ++wi) {
        const int t = split_mode ? (wi >> 1) : wi;
        if (t >= T_dim) continue;
        const int do_pq   = (!split_mode) || ((wi & 1) != 0);
        const int do_comb = (!split_mode) || ((wi & 1) == 0);
        int5 mc0 = {0, t, 0, 0, 0};
        const float64 v0 = (do_pq || has_rrms) ? v_f32_ld_tnsr_b(mc0, mixes) : (float64)0.0f;
        const float64 rr = has_rrms ? sk2_extract_rrms(v0) : (float64)1.0f;
        if (do_pq) {
            const float64 mpq = has_rrms ? (v0 * rr) : v0;
            const float64 pq = g2m_sigmoid(mpq * s01 + bpq);
            int5 oc = {0, t, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, pre_out,  pq + hc_eps, 3, 0);
            v_f32_st_tnsr_partial(oc, post_out, 2.0f * v_f32_shuffle_b(pq, sh4, 0, pq), 3, 0);
        }
        if (do_comb) {
            int5 mc8 = {8, t, 0, 0, 0};
            float64 mm = v_f32_ld_tnsr_b(mc8, mixes);
            if (has_rrms) mm *= rr;
            int5 oc = {0, t, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, comb_out, sk2_run_4x4_nr3(mm * s2 + bm, hc_eps, iters, sh1, sh2, sh4), 15, 0);
        }
    }
}
