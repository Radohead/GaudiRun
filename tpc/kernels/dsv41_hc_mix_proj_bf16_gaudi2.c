// DSV4.1f 24-TPC 2-Tile Software-Pipelined BF16 Hyper-Connections Projection (Wave 4A 1A-BF16).
// Zero VLM spills (0, 0), zero LUT, zero inner-loop ld_g, compact .text, 2-tile/4-tile SW_L0CS prefetch.
//
// Tensors (TPC dim 0 fastest):
//   0: h      bf16 [20480, T]
//   1: hc_fn  bf16 [20480, 24]
//   2: mixes  f32  [32, T]   ([0..23, t] = raw dot, [24, t] = rrms[t])
// Index space: [24 * ((T + 5) / 6)]. Params: eps (1e-20f).
#include "g2m_math_gaudi2.h"

static inline float64 hcb2_sum64(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_group_b(v, 0xffffffff, 63, 0);
    v += v_f32_shuffle_b(v, sh4, 0, v);
    v += v_f32_shuffle_b(v, sh2, 0, v);
    v += v_f32_shuffle_b(v, sh1, 0, v);
    return v;
}

void main(tensor h, tensor hc_fn, tensor mixes, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(hc_fn, 0);   // 20480
    const int T = get_dim_size(h, 1);
    const int NT = D >> 7;                  // 160 tiles of 128 BF16
    const int n_tb = (T + 5) / 6;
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
            // 4-tile (1024 B hc_fn) software-pipelined prefetch for T=1!
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
            float128 sq0 = {0}, sq1 = {0};
            const int do_rrms = (r == 0);
            int5 iw0 = {0, r, 0, 0, 0}, iw1 = {128, r, 0, 0, 0}, iw2 = {256, r, 0, 0, 0}, iw3 = {384, r, 0, 0, 0};
            int5 ix0 = {0, t0, 0, 0, 0}, ix1 = {128, t0, 0, 0, 0}, ix2 = {256, t0, 0, 0, 0}, ix3 = {384, t0, 0, 0, 0};
            bfloat128 w0 = v_bf16_ld_tnsr_b(iw0, hc_fn, SW_L0CS); iw0[0] += 512;
            bfloat128 w1 = v_bf16_ld_tnsr_b(iw1, hc_fn, SW_L0CS); iw1[0] += 512;
            bfloat128 w2 = v_bf16_ld_tnsr_b(iw2, hc_fn, SW_L0CS); iw2[0] += 512;
            bfloat128 w3 = v_bf16_ld_tnsr_b(iw3, hc_fn, SW_L0CS); iw3[0] += 512;
            if (!do_rrms) {
#pragma loop_unroll(1)
                for (int ti = 0; ti < NT - 4; ti += 4) {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 512;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 512;
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(ix2, h); ix2[0] += 512;
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, h); ix3[0] += 512;
                    const bfloat128 nw0 = v_bf16_ld_tnsr_b(iw0, hc_fn, SW_L0CS); iw0[0] += 512;
                    const bfloat128 nw1 = v_bf16_ld_tnsr_b(iw1, hc_fn, SW_L0CS); iw1[0] += 512;
                    const bfloat128 nw2 = v_bf16_ld_tnsr_b(iw2, hc_fn, SW_L0CS); iw2[0] += 512;
                    const bfloat128 nw3 = v_bf16_ld_tnsr_b(iw3, hc_fn, SW_L0CS); iw3[0] += 512;
                    a0 = v_bf16_mac_acc32_b(x0, w0, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1, w1, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2, w2, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3, w3, a3, (e_no_negation) << 1);
                    w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                }
                a0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix0, h), w0, a0, (e_no_negation) << 1);
                a1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix1, h), w1, a1, (e_no_negation) << 1);
                a2 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix2, h), w2, a2, (e_no_negation) << 1);
                a3 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix3, h), w3, a3, (e_no_negation) << 1);
            } else {
#pragma loop_unroll(1)
                for (int ti = 0; ti < NT - 4; ti += 4) {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 512;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 512;
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(ix2, h); ix2[0] += 512;
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, h); ix3[0] += 512;
                    const bfloat128 nw0 = v_bf16_ld_tnsr_b(iw0, hc_fn, SW_L0CS); iw0[0] += 512;
                    const bfloat128 nw1 = v_bf16_ld_tnsr_b(iw1, hc_fn, SW_L0CS); iw1[0] += 512;
                    const bfloat128 nw2 = v_bf16_ld_tnsr_b(iw2, hc_fn, SW_L0CS); iw2[0] += 512;
                    const bfloat128 nw3 = v_bf16_ld_tnsr_b(iw3, hc_fn, SW_L0CS); iw3[0] += 512;
                    a0 = v_bf16_mac_acc32_b(x0, w0, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1, w1, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2, w2, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3, w3, a3, (e_no_negation) << 1);
                    sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, (e_no_negation) << 1);
                    sq0 = v_bf16_mac_acc32_b(x2, x2, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(x3, x3, sq1, (e_no_negation) << 1);
                    w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                }
                const bfloat128 x0 = v_bf16_ld_tnsr_b(ix0, h);
                const bfloat128 x1 = v_bf16_ld_tnsr_b(ix1, h);
                const bfloat128 x2 = v_bf16_ld_tnsr_b(ix2, h);
                const bfloat128 x3 = v_bf16_ld_tnsr_b(ix3, h);
                a0 = v_bf16_mac_acc32_b(x0, w0, a0, (e_no_negation) << 1);
                a1 = v_bf16_mac_acc32_b(x1, w1, a1, (e_no_negation) << 1);
                a2 = v_bf16_mac_acc32_b(x2, w2, a2, (e_no_negation) << 1);
                a3 = v_bf16_mac_acc32_b(x3, w3, a3, (e_no_negation) << 1);
                sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, (e_no_negation) << 1);
                sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, (e_no_negation) << 1);
                sq0 = v_bf16_mac_acc32_b(x2, x2, sq0, (e_no_negation) << 1);
                sq1 = v_bf16_mac_acc32_b(x3, x3, sq1, (e_no_negation) << 1);
            }
            const float64 dv = hcb2_sum64(((a0.v1 + a1.v1) + (a2.v1 + a3.v1)) + ((a0.v2 + a1.v2) + (a2.v2 + a3.v2)), sh1, sh2, sh4);
            int5 oc = {r, t0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, mixes, dv, 0, 0);
            if (do_rrms) {
                const float64 sv = hcb2_sum64((sq0.v1 + sq1.v1) + (sq0.v2 + sq1.v2), sh1, sh2, sh4);
                oc[0] = 24;
                v_f32_st_tnsr_partial(oc, mixes, g2m_rsqrt(sv * inv_d + eps), 0, 0);
            }
        } else {
            // 2..6 tokens: 2-tile (512B hc_fn) software-pipelined prefetch + zero mov_b select chain!
            const int t1 = (m_cnt >= 2) ? (t0 + 1) : t0;
            const int t2 = (m_cnt >= 3) ? (t0 + 2) : t1;
            const int t3 = (m_cnt >= 4) ? (t0 + 3) : t2;
            const int t4 = (m_cnt >= 5) ? (t0 + 4) : t3;
            const int t5 = (m_cnt >= 6) ? (t0 + 5) : t4;
            const int do_rrms = (r < m_cnt);
            float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, a4 = {0}, a5 = {0};
            float128 sq = {0};
            int5 iw0 = {0, r, 0, 0, 0}, iw1 = {128, r, 0, 0, 0};
            int5 ix0 = {0, t0, 0, 0, 0}, ix1 = {0, t1, 0, 0, 0}, ix2 = {0, t2, 0, 0, 0};
            int5 ix3 = {0, t3, 0, 0, 0}, ix4 = {0, t4, 0, 0, 0}, ix5 = {0, t5, 0, 0, 0};
            bfloat128 w0 = v_bf16_ld_tnsr_b(iw0, hc_fn, SW_L0CS); iw0[0] += 256;
            bfloat128 w1 = v_bf16_ld_tnsr_b(iw1, hc_fn, SW_L0CS); iw1[0] += 256;

            if (!do_rrms) {
#pragma loop_unroll(1)
                for (int ti = 0; ti < NT - 2; ti += 2) {
                    const bfloat128 x0a = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 128;
                    const bfloat128 x1a = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 128;
                    const bfloat128 x2a = v_bf16_ld_tnsr_b(ix2, h); ix2[0] += 128;
                    const bfloat128 x3a = v_bf16_ld_tnsr_b(ix3, h); ix3[0] += 128;
                    const bfloat128 x4a = v_bf16_ld_tnsr_b(ix4, h); ix4[0] += 128;
                    const bfloat128 x5a = v_bf16_ld_tnsr_b(ix5, h); ix5[0] += 128;
                    const bfloat128 nw0 = v_bf16_ld_tnsr_b(iw0, hc_fn, SW_L0CS); iw0[0] += 256;
                    a0 = v_bf16_mac_acc32_b(x0a, w0, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1a, w0, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2a, w0, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3a, w0, a3, (e_no_negation) << 1);
                    a4 = v_bf16_mac_acc32_b(x4a, w0, a4, (e_no_negation) << 1);
                    a5 = v_bf16_mac_acc32_b(x5a, w0, a5, (e_no_negation) << 1);
                    const bfloat128 x0b = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 128;
                    const bfloat128 x1b = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 128;
                    const bfloat128 x2b = v_bf16_ld_tnsr_b(ix2, h); ix2[0] += 128;
                    const bfloat128 x3b = v_bf16_ld_tnsr_b(ix3, h); ix3[0] += 128;
                    const bfloat128 x4b = v_bf16_ld_tnsr_b(ix4, h); ix4[0] += 128;
                    const bfloat128 x5b = v_bf16_ld_tnsr_b(ix5, h); ix5[0] += 128;
                    const bfloat128 nw1 = v_bf16_ld_tnsr_b(iw1, hc_fn, SW_L0CS); iw1[0] += 256;
                    a0 = v_bf16_mac_acc32_b(x0b, w1, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1b, w1, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2b, w1, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3b, w1, a3, (e_no_negation) << 1);
                    a4 = v_bf16_mac_acc32_b(x4b, w1, a4, (e_no_negation) << 1);
                    a5 = v_bf16_mac_acc32_b(x5b, w1, a5, (e_no_negation) << 1);
                    w0 = nw0; w1 = nw1;
                }
                {
                    a0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix0, h), w0, a0, (e_no_negation) << 1); ix0[0] += 128;
                    a1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix1, h), w0, a1, (e_no_negation) << 1); ix1[0] += 128;
                    a2 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix2, h), w0, a2, (e_no_negation) << 1); ix2[0] += 128;
                    a3 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix3, h), w0, a3, (e_no_negation) << 1); ix3[0] += 128;
                    a4 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix4, h), w0, a4, (e_no_negation) << 1); ix4[0] += 128;
                    a5 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix5, h), w0, a5, (e_no_negation) << 1); ix5[0] += 128;
                    a0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix0, h), w1, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix1, h), w1, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix2, h), w1, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix3, h), w1, a3, (e_no_negation) << 1);
                    a4 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix4, h), w1, a4, (e_no_negation) << 1);
                    a5 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix5, h), w1, a5, (e_no_negation) << 1);
                }
            } else {
                int5 ixr = {0, t0 + r, 0, 0, 0};
#pragma loop_unroll(1)
                for (int ti = 0; ti < NT - 2; ti += 2) {
                    const bfloat128 x0a = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 128;
                    const bfloat128 x1a = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 128;
                    const bfloat128 x2a = v_bf16_ld_tnsr_b(ix2, h); ix2[0] += 128;
                    const bfloat128 x3a = v_bf16_ld_tnsr_b(ix3, h); ix3[0] += 128;
                    const bfloat128 x4a = v_bf16_ld_tnsr_b(ix4, h); ix4[0] += 128;
                    const bfloat128 x5a = v_bf16_ld_tnsr_b(ix5, h); ix5[0] += 128;
                    const bfloat128 xra = v_bf16_ld_tnsr_b(ixr, h); ixr[0] += 128;
                    const bfloat128 nw0 = v_bf16_ld_tnsr_b(iw0, hc_fn, SW_L0CS); iw0[0] += 256;
                    a0 = v_bf16_mac_acc32_b(x0a, w0, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1a, w0, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2a, w0, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3a, w0, a3, (e_no_negation) << 1);
                    a4 = v_bf16_mac_acc32_b(x4a, w0, a4, (e_no_negation) << 1);
                    a5 = v_bf16_mac_acc32_b(x5a, w0, a5, (e_no_negation) << 1);
                    sq = v_bf16_mac_acc32_b(xra, xra, sq, (e_no_negation) << 1);
                    const bfloat128 x0b = v_bf16_ld_tnsr_b(ix0, h); ix0[0] += 128;
                    const bfloat128 x1b = v_bf16_ld_tnsr_b(ix1, h); ix1[0] += 128;
                    const bfloat128 x2b = v_bf16_ld_tnsr_b(ix2, h); ix2[0] += 128;
                    const bfloat128 x3b = v_bf16_ld_tnsr_b(ix3, h); ix3[0] += 128;
                    const bfloat128 x4b = v_bf16_ld_tnsr_b(ix4, h); ix4[0] += 128;
                    const bfloat128 x5b = v_bf16_ld_tnsr_b(ix5, h); ix5[0] += 128;
                    const bfloat128 xrb = v_bf16_ld_tnsr_b(ixr, h); ixr[0] += 128;
                    const bfloat128 nw1 = v_bf16_ld_tnsr_b(iw1, hc_fn, SW_L0CS); iw1[0] += 256;
                    a0 = v_bf16_mac_acc32_b(x0b, w1, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(x1b, w1, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(x2b, w1, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(x3b, w1, a3, (e_no_negation) << 1);
                    a4 = v_bf16_mac_acc32_b(x4b, w1, a4, (e_no_negation) << 1);
                    a5 = v_bf16_mac_acc32_b(x5b, w1, a5, (e_no_negation) << 1);
                    sq = v_bf16_mac_acc32_b(xrb, xrb, sq, (e_no_negation) << 1);
                    w0 = nw0; w1 = nw1;
                }
                {
                    a0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix0, h), w0, a0, (e_no_negation) << 1); ix0[0] += 128;
                    a1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix1, h), w0, a1, (e_no_negation) << 1); ix1[0] += 128;
                    a2 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix2, h), w0, a2, (e_no_negation) << 1); ix2[0] += 128;
                    a3 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix3, h), w0, a3, (e_no_negation) << 1); ix3[0] += 128;
                    a4 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix4, h), w0, a4, (e_no_negation) << 1); ix4[0] += 128;
                    a5 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix5, h), w0, a5, (e_no_negation) << 1); ix5[0] += 128;
                    const bfloat128 xra = v_bf16_ld_tnsr_b(ixr, h); ixr[0] += 128;
                    sq = v_bf16_mac_acc32_b(xra, xra, sq, (e_no_negation) << 1);
                    a0 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix0, h), w1, a0, (e_no_negation) << 1);
                    a1 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix1, h), w1, a1, (e_no_negation) << 1);
                    a2 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix2, h), w1, a2, (e_no_negation) << 1);
                    a3 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix3, h), w1, a3, (e_no_negation) << 1);
                    a4 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix4, h), w1, a4, (e_no_negation) << 1);
                    a5 = v_bf16_mac_acc32_b(v_bf16_ld_tnsr_b(ix5, h), w1, a5, (e_no_negation) << 1);
                    const bfloat128 xrb = v_bf16_ld_tnsr_b(ixr, h);
                    sq = v_bf16_mac_acc32_b(xrb, xrb, sq, (e_no_negation) << 1);
                }
            }
            int5 oc = {r, t0, 0, 0, 0};
            v_f32_st_tnsr_partial(oc, mixes, hcb2_sum64(a0.v1 + a0.v2, sh1, sh2, sh4), 0, 0);
            if (m_cnt >= 2) { oc[1] = t1; v_f32_st_tnsr_partial(oc, mixes, hcb2_sum64(a1.v1 + a1.v2, sh1, sh2, sh4), 0, 0); }
            if (m_cnt >= 3) { oc[1] = t2; v_f32_st_tnsr_partial(oc, mixes, hcb2_sum64(a2.v1 + a2.v2, sh1, sh2, sh4), 0, 0); }
            if (m_cnt >= 4) { oc[1] = t3; v_f32_st_tnsr_partial(oc, mixes, hcb2_sum64(a3.v1 + a3.v2, sh1, sh2, sh4), 0, 0); }
            if (m_cnt >= 5) { oc[1] = t4; v_f32_st_tnsr_partial(oc, mixes, hcb2_sum64(a4.v1 + a4.v2, sh1, sh2, sh4), 0, 0); }
            if (m_cnt >= 6) { oc[1] = t5; v_f32_st_tnsr_partial(oc, mixes, hcb2_sum64(a5.v1 + a5.v2, sh1, sh2, sh4), 0, 0); }
            if (do_rrms) {
                oc[0] = 24; oc[1] = t0 + r;
                v_f32_st_tnsr_partial(oc, mixes, g2m_rsqrt(hcb2_sum64(sq.v1 + sq.v2, sh1, sh2, sh4) * inv_d + eps), 0, 0);
            }
        }
        if (++tb == n_tb) { tb = 0; ++r; }
    }
}
