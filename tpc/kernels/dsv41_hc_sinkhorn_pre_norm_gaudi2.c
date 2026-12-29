// DSV4.1f Hyper-Connections 20-iter Sinkhorn + hc_pre + RMSNorm (fused, table-free, VLM-cached, MME-hcmix ready!).
// Wave 4B Blade 5 (Route B post-processor): Eliminates all 8 blocking s_f32_ld_g (0 ld_g!), upgrades
// skip_pre_norm h_flat^2 to dual-acc 2-tile BF16->F32 MAC, and upgrades 20-iter Sinkhorn to NR3!
//
// Tensors (TPC dim 0 fastest):
//   h        bf16 [5120, 4, T]
//   pre_in   f32  [4, T]
//   mixes    f32  [24 or 32, T]
//   hc_scale f32  [3]
//   hc_base  f32  [24]
//   norm_w   bf16 [5120]
//   x_norm   bf16 [5120, T]
//   pre_out  f32  [4, T]
//   post_out f32  [4, T]
//   comb_out f32  [16, T]
// Index space: [T]. Params: norm_eps (1e-20f), hc_eps (1e-6f), sinkhorn_cfg (iters | (div_h_rms ? 0x100 : 0)).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 xb_loc[40];

#define HSPN_RECIP_NR3(x, r) do { \
    float64 _r = as_float64((int64)0x7ef127ea - as_int64((x))); \
    _r = v_f32_mac_b(_r, v_f32_mac_b(-(x), _r, 1.0f), _r); \
    _r = v_f32_mac_b(_r, v_f32_mac_b(-(x), _r, 1.0f), _r); \
    (r) = v_f32_mac_b(_r, v_f32_mac_b(-(x), _r, 1.0f), _r); \
} while (0)

static inline float64 hspn_bcast_lane(float64 dg0_all, unsigned char lane_idx) {
    return v_f32_shuffle_b(dg0_all, (uchar256)(0x80u | lane_idx), 0, dg0_all);
}

void main(tensor h, tensor pre_in, tensor mixes, tensor hc_scale, tensor hc_base, tensor norm_w,
          tensor x_norm, tensor pre_out, tensor post_out, tensor comb_out,
          float norm_eps, float hc_eps, int sinkhorn_cfg)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(h, 0);  // 5120
    const int NT = D >> 7;             // 40 chunks of 128 bf16
    const float inv_d = g2m_srecip((float)D);
    const float inv_4d = g2m_srecip((float)(D << 2));
    const int sinkhorn_iters = sinkhorn_cfg & 0xff;
    const int div_h_rms = (sinkhorn_cfg >> 8) & 1;
    const int skip_pre_norm = (sinkhorn_cfg >> 9) & 1;
    const int split_k2 = (sinkhorn_cfg >> 10) & 1;
    const int sk_off = split_k2 ? (get_dim_size(mixes, 1) >> 1) : 0;
    const int has_rrms = (get_dim_size(mixes, 0) > 24);
    const int need_hs = div_h_rms && !has_rrms;

    // Shuffle masks for 4x4 Sinkhorn in lanes 0..15
    const uint64 lanes = read_lane_id_4b_b();
    const uint64 ul = lanes & 7;
    const uint64 g1_bit = (lanes & 8) << 2;
    const uint64 u1 = ((ul ^ 1) | g1_bit | 0x80) * 0x01010101;
    const uint64 u2 = ((ul ^ 2) | g1_bit | 0x80) * 0x01010101;
    const uint64 u4 = ((ul ^ 4) | g1_bit | 0x80) * 0x01010101;
    const uchar256 sh1 = *((uchar256*)&u1);
    const uchar256 sh2 = *((uchar256*)&u2);
    const uchar256 sh4 = *((uchar256*)&u4);

    // Non-blocking vector load for hc_scale[0..2] (0 s_f32_ld_g!)
    const float64 sc_raw = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, hc_scale);
    const float64 sc_dg = v_f32_mov_dual_group_all_b(sc_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const float64 s0 = hspn_bcast_lane(sc_dg, 0);
    const float64 s1 = hspn_bcast_lane(sc_dg, 1);
    const float64 s2 = hspn_bcast_lane(sc_dg, 2);

    int5 bc = {0, 0, 0, 0, 0};
    const float64 bp = v_f32_ld_tnsr_b(bc, hc_base); bc[0] = 4;
    const float64 bq = v_f32_ld_tnsr_b(bc, hc_base); bc[0] = 8;
    const float64 bm = v_f32_ld_tnsr_b(bc, hc_base);

    for (int t = start[0]; t < end[0]; ++t) {
        float64 hs0 = 0.0f, hs1 = 0.0f;
        if (!skip_pre_norm) {
        // 1. hc_pre + RMSNorm pass 1 (keeps xb_loc[40] in VLM AND accumulates h_flat^2 for FREE!)
        const float64 pi_raw = v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, pre_in);
        const float64 pi_dg = v_f32_mov_dual_group_all_b(pi_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
        const float64 p0 = hspn_bcast_lane(pi_dg, 0);
        const float64 p1 = hspn_bcast_lane(pi_dg, 1);
        const float64 p2 = hspn_bcast_lane(pi_dg, 2);
        const float64 p3 = hspn_bcast_lane(pi_dg, 3);

        const int NT_CH = NT >> 2;
        float64 ss_tot = 0.0f;
#pragma loop_unroll(1)
        for (int ch = 0; ch < 4; ++ch) {
            const int tile_beg = ch * NT_CH;
            const int tile_end = tile_beg + NT_CH;
            float64 ss0 = 0.0f, ss1 = 0.0f;
#pragma loop_unroll(1)
            for (int tile = tile_beg; tile < tile_end; ++tile) {
            const int d0 = tile << 7;
            int5 hc = {d0, 0, t, 0, 0};
            const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS)); hc[1] = 1;
            const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS)); hc[1] = 2;
            const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS)); hc[1] = 3;
            const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc, h, SW_L0CS));
            if (need_hs) {
                hs0 = v_f32_mac_b(h0.v1, h0.v1, hs0); hs1 = v_f32_mac_b(h0.v2, h0.v2, hs1);
                hs0 = v_f32_mac_b(h1.v1, h1.v1, hs0); hs1 = v_f32_mac_b(h1.v2, h1.v2, hs1);
                hs0 = v_f32_mac_b(h2.v1, h2.v1, hs0); hs1 = v_f32_mac_b(h2.v2, h2.v2, hs1);
                hs0 = v_f32_mac_b(h3.v1, h3.v1, hs0); hs1 = v_f32_mac_b(h3.v2, h3.v2, hs1);
            }
            float64_pair_t s;
            s.v1 = v_f32_mac_b(h3.v1, p3, v_f32_mac_b(h2.v1, p2, v_f32_mac_b(h1.v1, p1, h0.v1 * p0)));
            s.v2 = v_f32_mac_b(h3.v2, p3, v_f32_mac_b(h2.v2, p2, v_f32_mac_b(h1.v2, p1, h0.v2 * p0)));
            const bfloat128 xb = v_convert_f32_to_bf16_all_b(s);
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
            ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
            ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
            xb_loc[tile] = xb;
            }
            ss_tot = ss_tot + (ss0 + ss1);
        }

        // Write normalized x_norm directly from VLM (zero HBM readback!)
        const float64 r = g2m_rsqrt(g2m_sum64(ss_tot) * inv_d + norm_eps);
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 xc = {d0, t, 0, 0, 0};
            int5 wc = {d0, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb_loc[tile]);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
            float64_pair_t y;
            y.v1 = (xf.v1 * r) * wf.v1;
            y.v2 = (xf.v2 * r) * wf.v2;
            v_bf16_st_tnsr(xc, x_norm, v_convert_f32_to_bf16_all_b(y));
        }
        } else if (need_hs) {
            // Wave 4B Blade 5: skip_pre_norm=1 -> 4-way dual-acc 128-wide BF16->F32 h_flat^2 (0 FMA stalls!)
            float128 sq0 = {0}, sq1 = {0};
            for (int c = 0; c < 4; ++c) {
                int5 hc0 = {0, c, t, 0, 0}, hc1 = {128, c, t, 0, 0};
#pragma loop_unroll(1)
                for (int tile = 0; tile < NT; tile += 2) {
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS); hc0[0] += 256;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS); hc1[0] += 256;
                    sq0 = v_bf16_mac_acc32_b(x0, x0, sq0, (e_no_negation) << 1);
                    sq1 = v_bf16_mac_acc32_b(x1, x1, sq1, (e_no_negation) << 1);
                }
            }
            hs0 = sq0.v1 + sq1.v1;
            hs1 = sq0.v2 + sq1.v2;
        }

        // 2. Split & 20-iteration 4x4 Sinkhorn in 16-lane SIMD (NR3 reciprocal, 0 ld_g!)
        int5 mc = {0, t, 0, 0, 0};
        float64 mp = v_f32_ld_tnsr_b(mc, mixes); mc[0] = 4;
        float64 mq = v_f32_ld_tnsr_b(mc, mixes); mc[0] = 8;
        float64 mm = v_f32_ld_tnsr_b(mc, mixes);
        if (split_k2) {
            int5 mc1 = {0, t + sk_off, 0, 0, 0};
            mp += v_f32_ld_tnsr_b(mc1, mixes); mc1[0] = 4;
            mq += v_f32_ld_tnsr_b(mc1, mixes); mc1[0] = 8;
            mm += v_f32_ld_tnsr_b(mc1, mixes);
        }
        if (div_h_rms && has_rrms) {
            const float64 rr_raw = v_f32_ld_tnsr_partial_b((int5){24, t, 0, 0, 0}, mixes, 0, 0);
            const float64 rr_dg = v_f32_mov_dual_group_all_b(rr_raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            const float64 h_inv = hspn_bcast_lane(rr_dg, 0);
            mp *= h_inv;
            mq *= h_inv;
            mm *= h_inv;
        } else if (div_h_rms) {
            const float64 h_inv = g2m_rsqrt(g2m_sum64(hs0 + hs1) * inv_4d + norm_eps);
            mp *= h_inv;
            mq *= h_inv;
            mm *= h_inv;
        }

        const float64 pre_v = g2m_sigmoid(mp * s0 + bp) + hc_eps;
        const float64 post_v = 2.0f * g2m_sigmoid(mq * s1 + bq);
        float64 comb = mm * s2 + bm;

        float64 rmax = v_f32_max_b(comb, v_f32_shuffle_b(comb, sh1, 0, comb));
        rmax = v_f32_max_b(rmax, v_f32_shuffle_b(rmax, sh2, 0, rmax));
        comb = g2m_exp(comb - rmax);
        const int n_it = (sinkhorn_iters > 0) ? sinkhorn_iters : 1;
#pragma loop_unroll(1)
        for (int it = 0; it < n_it; ++it) {
            const float add_r = (it == 0) ? 0.0f : hc_eps;
            const float add_p = (it == 0) ? hc_eps : 0.0f;
            float64 rsum = comb + v_f32_shuffle_b(comb, sh1, 0, comb);
            rsum = (rsum + v_f32_shuffle_b(rsum, sh2, 0, rsum)) + add_r;
            float64 inv;
            HSPN_RECIP_NR3(rsum, inv);
            comb = v_f32_mac_b(comb, inv, add_p);

            float64 csum = comb + v_f32_shuffle_b(comb, sh4, 0, comb);
            csum = (csum + v_f32_mov_group_b(csum, 0xffffffff, 63, 0)) + hc_eps;
            HSPN_RECIP_NR3(csum, inv);
            comb *= inv;
        }

        int5 oc = {0, t, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, pre_out, pre_v, 3, 0);
        v_f32_st_tnsr_partial(oc, post_out, post_v, 3, 0);
        v_f32_st_tnsr_partial(oc, comb_out, comb, 15, 0);
    }
}
