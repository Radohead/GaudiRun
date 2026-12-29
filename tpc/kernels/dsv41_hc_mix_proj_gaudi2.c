// DSV4.1f 24-TPC Zero-Spill Software-Pipelined F32 Hyper-Connections Mix Projection (Wave 4B Blade 5).
// Backward-compatible dual mode based on mixes dim0:
//   - dim0 > 24 (32): writes raw dot to mixes[0..23, t] and rrms[t] to mixes[24, t]
//                     (eliminates 24x redundant sum(h^2); consumed natively by hc_sinkhorn_only).
//   - dim0 == 24:     legacy contract; multiplies dot * rrms in-kernel and writes mixes[0..23, t] only.
// Wave 4B Blade 5 (pure vector zero-risk improvement, eat F2a compliant — no MME swap for T<=24):
//   - Breaks 6-cycle FMA RAW stalls (split v1*w0 / v2*w1 passes across tokens), replaces straggler
//     rrms F32 convert+2xMAC with 1-op v_bf16_mac_acc32_b, removes post-loop select chain.
//   - Zero VLM spills (0, 0), zero LUT, zero ld_g, compact <=24 KiB .text, 2-tile/1-tile SW_L0CS prefetch.
//
// Tensors (TPC dim 0 fastest):
//   0: h       bf16 [20480, T]
//   1: hc_fn   f32  [20480, 24]   ([even64, odd64] pre-interleaved per 128 elements)
//   2: mixes   f32  [24 or 32, T]
// Index space: [24 * ((T + 5) / 6)]. Params: eps (1e-20f).
#include "g2m_math_gaudi2.h"

static inline float64 hcm2_sum64(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_group_b(v, 0xffffffff, 63, 0);
    v += v_f32_shuffle_b(v, sh4, 0, v);
    v += v_f32_shuffle_b(v, sh2, 0, v);
    v += v_f32_shuffle_b(v, sh1, 0, v);
    return v;
}

static inline float64 hcm2_tok_rrms(tensor h, int tok, int NT, float inv_d, float eps,
                                    uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    float128 s0 = {0}, s1 = {0};
    int5 hc0 = {0, tok, 0, 0, 0}, hc1 = {128, tok, 0, 0, 0};
#pragma loop_unroll(1)
    for (int ti = 0; ti < NT; ti += 2) {
        const bfloat128 ha = v_bf16_ld_tnsr_b(hc0, h); hc0[0] += 256;
        const bfloat128 hb = v_bf16_ld_tnsr_b(hc1, h); hc1[0] += 256;
        s0 = v_bf16_mac_acc32_b(ha, ha, s0, (e_no_negation) << 1);
        s1 = v_bf16_mac_acc32_b(hb, hb, s1, (e_no_negation) << 1);
    }
    return g2m_rsqrt(hcm2_sum64((s0.v1 + s1.v1) + (s0.v2 + s1.v2), sh1, sh2, sh4) * inv_d + eps);
}

#define HCM2_MAC3_SPLIT(X0, X1, X2, D0, D1, D2, W0, W1) do { \
    const float64_pair_t p0_ = v_convert_bf16_to_f32_all_b((X0)); \
    const float64_pair_t p1_ = v_convert_bf16_to_f32_all_b((X1)); \
    const float64_pair_t p2_ = v_convert_bf16_to_f32_all_b((X2)); \
    (D0) = v_f32_mac_b(p0_.v1, (W0), (D0)); \
    (D1) = v_f32_mac_b(p1_.v1, (W0), (D1)); \
    (D2) = v_f32_mac_b(p2_.v1, (W0), (D2)); \
    (D0) = v_f32_mac_b(p0_.v2, (W1), (D0)); \
    (D1) = v_f32_mac_b(p1_.v2, (W1), (D1)); \
    (D2) = v_f32_mac_b(p2_.v2, (W1), (D2)); \
} while (0)

void main(tensor h, tensor hc_fn, tensor mixes, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(hc_fn, 0);   // 20480
    const int T = get_dim_size(h, 1);
    const int NT = D >> 7;                  // 160 tiles of 128 elements
    const int n_tb = (T + 5) / 6;
    const int defer_rrms = (get_dim_size(mixes, 0) > 24);
    const float inv_d = g2m_srecip((float)D);

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 ul = lanes & 7;
    const uint64 g1_bit = (lanes & 8) << 2;
    const uint64 u1 = ((ul ^ 1) | g1_bit | 0x80) * 0x01010101;
    const uint64 u2 = ((ul ^ 2) | g1_bit | 0x80) * 0x01010101;
    const uint64 u4 = ((ul ^ 4) | g1_bit | 0x80) * 0x01010101;
    const uchar256 sh1 = *((uchar256*)&u1);
    const uchar256 sh2 = *((uchar256*)&u2);
    const uchar256 sh4 = *((uchar256*)&u4);

    int r = start[0] / n_tb;
    int tb = start[0] - r * n_tb;
    for (int pp = start[0]; pp < end[0]; ++pp) {
        if (r >= 24) break;
        const int t0 = tb * 6;
        const int m_cnt = (T - t0 >= 6) ? 6 : (T - t0);
        if (m_cnt <= 0) { if (++tb == n_tb) { tb = 0; ++r; } continue; }

        if (m_cnt == 1) {
            // 2-tile (256-elem = 1024B hc_fn) software-pipelined prefetch!
            float64 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float128 sq0 = {0}, sq1 = {0};
            const int do_rrms = (!defer_rrms) || (r == 0);
            int5 fc0 = {0, r, 0, 0, 0}, fc1 = {64, r, 0, 0, 0};
            int5 fc2 = {128, r, 0, 0, 0}, fc3 = {192, r, 0, 0, 0};
            int5 hc0 = {0, t0, 0, 0, 0}, hc1 = {128, t0, 0, 0, 0};
            float64 w0 = v_f32_ld_tnsr_b(fc0, hc_fn, SW_L0CS); fc0[0] += 256;
            float64 w1 = v_f32_ld_tnsr_b(fc1, hc_fn, SW_L0CS); fc1[0] += 256;
            float64 w2 = v_f32_ld_tnsr_b(fc2, hc_fn, SW_L0CS); fc2[0] += 256;
            float64 w3 = v_f32_ld_tnsr_b(fc3, hc_fn, SW_L0CS); fc3[0] += 256;
            if (!do_rrms) {
#pragma loop_unroll(1)
                for (int ti = 0; ti < NT - 2; ti += 2) {
                    const float64_pair_t ha = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc0, h)); hc0[0] += 256;
                    const float64_pair_t hb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc1, h)); hc1[0] += 256;
                    const float64 nw0 = v_f32_ld_tnsr_b(fc0, hc_fn, SW_L0CS); fc0[0] += 256;
                    const float64 nw1 = v_f32_ld_tnsr_b(fc1, hc_fn, SW_L0CS); fc1[0] += 256;
                    const float64 nw2 = v_f32_ld_tnsr_b(fc2, hc_fn, SW_L0CS); fc2[0] += 256;
                    const float64 nw3 = v_f32_ld_tnsr_b(fc3, hc_fn, SW_L0CS); fc3[0] += 256;
                    d0 = v_f32_mac_b(ha.v1, w0, d0);
                    d1 = v_f32_mac_b(ha.v2, w1, d1);
                    d2 = v_f32_mac_b(hb.v1, w2, d2);
                    d3 = v_f32_mac_b(hb.v2, w3, d3);
                    w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                }
                const float64_pair_t ha = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc0, h));
                const float64_pair_t hb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc1, h));
                d0 = v_f32_mac_b(ha.v1, w0, d0);
                d1 = v_f32_mac_b(ha.v2, w1, d1);
                d2 = v_f32_mac_b(hb.v1, w2, d2);
                d3 = v_f32_mac_b(hb.v2, w3, d3);
            } else {
#pragma loop_unroll(1)
                for (int ti = 0; ti < NT - 2; ti += 2) {
                    const bfloat128 ba = v_bf16_ld_tnsr_b(hc0, h); hc0[0] += 256;
                    const bfloat128 bb = v_bf16_ld_tnsr_b(hc1, h); hc1[0] += 256;
                    const float64 nw0 = v_f32_ld_tnsr_b(fc0, hc_fn, SW_L0CS); fc0[0] += 256;
                    const float64 nw1 = v_f32_ld_tnsr_b(fc1, hc_fn, SW_L0CS); fc1[0] += 256;
                    const float64 nw2 = v_f32_ld_tnsr_b(fc2, hc_fn, SW_L0CS); fc2[0] += 256;
                    const float64 nw3 = v_f32_ld_tnsr_b(fc3, hc_fn, SW_L0CS); fc3[0] += 256;
                    const float64_pair_t ha = v_convert_bf16_to_f32_all_b(ba);
                    const float64_pair_t hb = v_convert_bf16_to_f32_all_b(bb);
                    d0 = v_f32_mac_b(ha.v1, w0, d0);
                    d1 = v_f32_mac_b(ha.v2, w1, d1);
                    d2 = v_f32_mac_b(hb.v1, w2, d2);
                    d3 = v_f32_mac_b(hb.v2, w3, d3);
                    sq0 = v_bf16_mac_acc32_b(ba, ba, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(bb, bb, sq1, (e_no_negation) << 1);
                    w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                }
                const bfloat128 ba = v_bf16_ld_tnsr_b(hc0, h);
                const bfloat128 bb = v_bf16_ld_tnsr_b(hc1, h);
                const float64_pair_t ha = v_convert_bf16_to_f32_all_b(ba);
                const float64_pair_t hb = v_convert_bf16_to_f32_all_b(bb);
                d0 = v_f32_mac_b(ha.v1, w0, d0);
                d1 = v_f32_mac_b(ha.v2, w1, d1);
                d2 = v_f32_mac_b(hb.v1, w2, d2);
                d3 = v_f32_mac_b(hb.v2, w3, d3);
                sq0 = v_bf16_mac_acc32_b(ba, ba, sq0, (e_no_negation) << 1);
                sq1 = v_bf16_mac_acc32_b(bb, bb, sq1, (e_no_negation) << 1);
            }
            const float64 dot = hcm2_sum64((d0 + d1) + (d2 + d3), sh1, sh2, sh4);
            float64 rrms = (float64)1.0f;
            if (do_rrms) {
                rrms = g2m_rsqrt(hcm2_sum64((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2), sh1, sh2, sh4) * inv_d + eps);
            }
            int5 oc = {r, t0, 0, 0, 0};
            if (defer_rrms) {
                v_f32_st_tnsr_partial(oc, mixes, dot, 0, 0);
                if (r == 0) {
                    oc[0] = 24;
                    v_f32_st_tnsr_partial(oc, mixes, rrms, 0, 0);
                }
            } else {
                v_f32_st_tnsr_partial(oc, mixes, dot * rrms, 0, 0);
            }
        } else {
            // 2..6 tokens: 0 VLM spills, split v1*w0 / v2*w1 (0 FMA RAW stalls!), 1-op BF16->F32 rrms!
            const int t1 = (m_cnt >= 2) ? (t0 + 1) : t0;
            const int t2 = (m_cnt >= 3) ? (t0 + 2) : t1;
            const int t3 = (m_cnt >= 4) ? (t0 + 3) : t2;
            const int t4 = (m_cnt >= 5) ? (t0 + 4) : t3;
            const int t5 = (m_cnt >= 6) ? (t0 + 5) : t4;
            const int do_rrms = defer_rrms && (r < m_cnt);
            float64 d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f, d5 = 0.0f;
            float128 sq = {0};
            int5 fc0 = {0, r, 0, 0, 0}, fc1 = {64, r, 0, 0, 0};
            int5 ix0 = {0, t0, 0, 0, 0}, ix1 = {0, t1, 0, 0, 0}, ix2 = {0, t2, 0, 0, 0};
            int5 ix3 = {0, t3, 0, 0, 0}, ix4 = {0, t4, 0, 0, 0}, ix5 = {0, t5, 0, 0, 0};
            float64 w0 = v_f32_ld_tnsr_b(fc0, hc_fn, SW_L0CS); fc0[0] += 128;
            float64 w1 = v_f32_ld_tnsr_b(fc1, hc_fn, SW_L0CS); fc1[0] += 128;

            if (!do_rrms) {
#pragma loop_unroll(1)
                for (int ti = 0; ti < NT - 1; ++ti) {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 128;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 128;
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(ix2, h); ix2[0] += 128;
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, h); ix3[0] += 128;
                    const bfloat128 x4 = v_bf16_ld_tnsr_b(ix4, h); ix4[0] += 128;
                    const bfloat128 x5 = v_bf16_ld_tnsr_b(ix5, h); ix5[0] += 128;
                    const float64 nw0 = v_f32_ld_tnsr_b(fc0, hc_fn, SW_L0CS); fc0[0] += 128;
                    const float64 nw1 = v_f32_ld_tnsr_b(fc1, hc_fn, SW_L0CS); fc1[0] += 128;
                    HCM2_MAC3_SPLIT(x0, x1, x2, d0, d1, d2, w0, w1);
                    HCM2_MAC3_SPLIT(x3, x4, x5, d3, d4, d5, w0, w1);
                    w0 = nw0; w1 = nw1;
                }
                {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h), x1 = v_bf16_ld_tnsr_b(ix1, h), x2 = v_bf16_ld_tnsr_b(ix2, h);
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, h), x4 = v_bf16_ld_tnsr_b(ix4, h), x5 = v_bf16_ld_tnsr_b(ix5, h);
                    HCM2_MAC3_SPLIT(x0, x1, x2, d0, d1, d2, w0, w1);
                    HCM2_MAC3_SPLIT(x3, x4, x5, d3, d4, d5, w0, w1);
                }
            } else {
                int5 ixr = {0, t0 + r, 0, 0, 0};
#pragma loop_unroll(1)
                for (int ti = 0; ti < NT - 1; ++ti) {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 128;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 128;
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(ix2, h); ix2[0] += 128;
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, h); ix3[0] += 128;
                    const bfloat128 x4 = v_bf16_ld_tnsr_b(ix4, h); ix4[0] += 128;
                    const bfloat128 x5 = v_bf16_ld_tnsr_b(ix5, h); ix5[0] += 128;
                    const bfloat128 xr = v_bf16_ld_tnsr_b(ixr, h); ixr[0] += 128;
                    const float64 nw0 = v_f32_ld_tnsr_b(fc0, hc_fn, SW_L0CS); fc0[0] += 128;
                    const float64 nw1 = v_f32_ld_tnsr_b(fc1, hc_fn, SW_L0CS); fc1[0] += 128;
                    sq = v_bf16_mac_acc32_b(xr, xr, sq, (e_no_negation) << 1);
                    HCM2_MAC3_SPLIT(x0, x1, x2, d0, d1, d2, w0, w1);
                    HCM2_MAC3_SPLIT(x3, x4, x5, d3, d4, d5, w0, w1);
                    w0 = nw0; w1 = nw1;
                }
                {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h), x1 = v_bf16_ld_tnsr_b(ix1, h), x2 = v_bf16_ld_tnsr_b(ix2, h);
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, h), x4 = v_bf16_ld_tnsr_b(ix4, h), x5 = v_bf16_ld_tnsr_b(ix5, h);
                    const bfloat128 xr = v_bf16_ld_tnsr_b(ixr, h);
                    sq = v_bf16_mac_acc32_b(xr, xr, sq, (e_no_negation) << 1);
                    HCM2_MAC3_SPLIT(x0, x1, x2, d0, d1, d2, w0, w1);
                    HCM2_MAC3_SPLIT(x3, x4, x5, d3, d4, d5, w0, w1);
                }
            }
#pragma clang loop unroll(disable)
            for (int k = 0; k < m_cnt; ++k) {
                float64 dk = d0;
                if (k == 1) dk = d1;
                else if (k == 2) dk = d2;
                else if (k == 3) dk = d3;
                else if (k == 4) dk = d4;
                else if (k == 5) dk = d5;
                float64 val = hcm2_sum64(dk, sh1, sh2, sh4);
                if (!defer_rrms) val *= hcm2_tok_rrms(h, t0 + k, NT, inv_d, eps, sh1, sh2, sh4);
                int5 oc = {r, t0 + k, 0, 0, 0};
                v_f32_st_tnsr_partial(oc, mixes, val, 0, 0);
            }
            if (do_rrms) {
                int5 oc = {24, t0 + r, 0, 0, 0};
                v_f32_st_tnsr_partial(oc, mixes, g2m_rsqrt(hcm2_sum64(sq.v1 + sq.v2, sh1, sh2, sh4) * inv_d + eps), 0, 0);
            }
        }
        if (++tb == n_tb) { tb = 0; ++r; }
    }
}
