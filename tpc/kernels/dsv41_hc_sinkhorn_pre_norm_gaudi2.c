// DSV4.1f Hyper-Connections 20-iter Sinkhorn + hc_pre + RMSNorm (fused, table-free, VLM-cached, MME-hcmix ready!).
// Computes in ONE SINGLE HBM pass over h [5120, 4, T] (keeping xb_loc[40] in VLM -> zero x_norm round-trip!):
//   1) x_norm[0..5119] = RMSNorm(sum_{c=0..3} pre_in[c] * h[c], norm_w, eps=1e-20)
//   2) Optional h_flat RMS normalization of MME mixes (when sinkhorn_iters has bit 8 = 0x100 set!)
//   3) pre_out[0..3], post_out[0..3], comb_out[0..15] from mixes[0..23], hc_scale[0..2], hc_base[0..23]
//
// Tensors (TPC dim 0 fastest):
//   h        bf16 [5120, 4, T]
//   pre_in   f32  [4, T]
//   mixes    f32  [24, T]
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

    int5 sc0 = {0, 0, 0, 0, 0};
    const float s0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, hc_scale)); sc0[0] = 1;
    const float s1 = s_f32_ld_g((__global__ float*)gen_addr(sc0, hc_scale)); sc0[0] = 2;
    const float s2 = s_f32_ld_g((__global__ float*)gen_addr(sc0, hc_scale));

    int5 bc = {0, 0, 0, 0, 0};
    const float64 bp = v_f32_ld_tnsr_b(bc, hc_base); bc[0] = 4;
    const float64 bq = v_f32_ld_tnsr_b(bc, hc_base); bc[0] = 8;
    const float64 bm = v_f32_ld_tnsr_b(bc, hc_base);

    for (int t = start[0]; t < end[0]; ++t) {
        float64 hs0 = 0.0f, hs1 = 0.0f;
        if (!skip_pre_norm) {
        // 1. hc_pre + RMSNorm pass 1 (keeps xb_loc[40] in VLM AND accumulates h_flat^2 for FREE!)
        int5 pic = {0, t, 0, 0, 0};
        const float p0 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_in)); pic[0] = 1;
        const float p1 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_in)); pic[0] = 2;
        const float p2 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_in)); pic[0] = 3;
        const float p3 = s_f32_ld_g((__global__ float*)gen_addr(pic, pre_in));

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
            // Wave P1.2a: skip_pre_norm=1 -> fast 128-wide v_bf16_mac_acc32_b h_flat^2 sum (0 extra spills!)
            float128 sq = {0};
            for (int c = 0; c < 4; ++c) {
                int5 hc = {0, c, t, 0, 0};
#pragma loop_unroll(1)
                for (int tile = 0; tile < NT; ++tile) {
                    const bfloat128 x = v_bf16_ld_tnsr_b(hc, h, SW_L0CS); hc[0] += 128;
                    sq = v_bf16_mac_acc32_b(x, x, sq, (e_no_negation) << 1);
                }
            }
            hs0 = sq.v1;
            hs1 = sq.v2;
        }

        // 2. Split & 20-iteration 4x4 Sinkhorn in 16-lane SIMD
        int5 mc = {0, t, 0, 0, 0};
        float64 mp = v_f32_ld_tnsr_b(mc, mixes); mc[0] = 4;
        float64 mq = v_f32_ld_tnsr_b(mc, mixes); mc[0] = 8;
        float64 mm = v_f32_ld_tnsr_b(mc, mixes);
        if (div_h_rms && has_rrms) {
            int5 rc = {24, t, 0, 0, 0};
            const float h_inv = s_f32_ld_g((__global__ float*)gen_addr(rc, mixes));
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
        float64 rsum = comb + v_f32_shuffle_b(comb, sh1, 0, comb);
        rsum = rsum + v_f32_shuffle_b(rsum, sh2, 0, rsum);
        comb = comb * g2m_recip(rsum) + hc_eps;

        float64 csum = comb + v_f32_shuffle_b(comb, sh4, 0, comb);
        csum = csum + v_f32_mov_group_b(csum, 0xffffffff, 63, 0);
        comb = comb * g2m_recip(csum + hc_eps);

        for (int it = 1; it < sinkhorn_iters; ++it) {
            rsum = comb + v_f32_shuffle_b(comb, sh1, 0, comb);
            rsum = rsum + v_f32_shuffle_b(rsum, sh2, 0, rsum);
            comb = comb * g2m_recip(rsum + hc_eps);

            csum = comb + v_f32_shuffle_b(comb, sh4, 0, comb);
            csum = csum + v_f32_mov_group_b(csum, 0xffffffff, 63, 0);
            comb = comb * g2m_recip(csum + hc_eps);
        }

        int5 oc = {0, t, 0, 0, 0};
        v_f32_st_tnsr_partial(oc, pre_out, pre_v, 3, 0);
        v_f32_st_tnsr_partial(oc, post_out, post_v, 3, 0);
        v_f32_st_tnsr_partial(oc, comb_out, comb, 15, 0);
    }
}
