// DSV4.1f Hyper-Connections Pre-Norm + Mixes Softmax Prep for 64-Lane Zero-Shuffle Sinkhorn (0 s_f32_ld_g, 0 spills!).
// Computes in ONE HBM pass over h [5120, 4, T] (keeping xb_loc[40] in VLM):
//   1) x_norm[0..5119, t] = RMSNorm(sum_{c=0..3} pre_in[c, t] * h[:, c, t], norm_w, eps=1e-20)
//   2) Optional h_flat RMS normalization of MME mixes (when cfg has bit 8 = 0x100 set)
//   3) pre_out[0..3, t], post_out[0..3, t], and row-softmaxed + hc_eps comb_t[t, 0..15] ready for dsv41_sinkhorn_64lane!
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
//   comb_t   f32  [T, 16]      (transposed [T, 16] for 100%-VPU 64-lane zero-shuffle Sinkhorn!)
//   x_f8     u8   [5120, T]    (optional 1-pass dynamic FP8_143 output when cfg & 0x400; 100% bit-exact w/ bf16_to_f8_dyn!)
//   x_scale  f32  [64, T]      (optional per-token F32 scale written at lane 0 when cfg & 0x400)
// Index space: [T]. Params: norm_eps (1e-20f), hc_eps (1e-6f),
//   cfg (0x100=div_h_rms, 0x200=split_k2, 0x400=emit_f8_epilogue, 0x800=skip_bf16_xnorm).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 xb_loc[40];

static inline float64 pre_bcast_dg0(float64 v) {
    v = v_f32_mov_dual_group_b(v, 0xffffffff, 0, 1, MkWr(1, 1), v);
    v = v_f32_mov_dual_group_b(v, 0xffffffff, 0, 2, MkWr(1, 1), v);
    return v_f32_mov_dual_group_b(v, 0xffffffff, 0, 3, MkWr(1, 1), v);
}

void main(tensor h, tensor pre_in, tensor mixes, tensor hc_scale, tensor hc_base, tensor norm_w,
          tensor x_norm, tensor pre_out, tensor post_out, tensor comb_t,
          tensor x_f8, tensor x_scale,
          float norm_eps, float hc_eps, int cfg)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(h, 0);  // 5120
    const int NT = D >> 7;             // 40 chunks of 128 bf16
    const float inv_d = g2m_srecip((float)D);
    const float inv_4d = g2m_srecip((float)(D << 2));
    const int div_h_rms = (cfg >> 8) & 1;
    const int split_k2 = (cfg >> 9) & 1;
    const int emit_f8 = (cfg >> 10) & 1;
    const int skip_bf16 = emit_f8 && ((cfg >> 11) & 1);
    const int sk_off = split_k2 ? (get_dim_size(mixes, 1) >> 1) : 0;

    for (int t = start[0]; t < end[0]; ++t) {
        // 1. Vector-load pre_in[0..3, t] (eliminates 4x s_f32_ld_g stalls per token!)
        int5 pic = {0, t, 0, 0, 0};
        const float64 pv = v_f32_ld_tnsr_b(pic, pre_in);
        const float64 p0 = pre_bcast_dg0(v_f32_shuffle_b(pv, (uchar256)0x80, 0, pv));
        const float64 p1 = pre_bcast_dg0(v_f32_shuffle_b(pv, (uchar256)0x81, 0, pv));
        const float64 p2 = pre_bcast_dg0(v_f32_shuffle_b(pv, (uchar256)0x82, 0, pv));
        const float64 p3 = pre_bcast_dg0(v_f32_shuffle_b(pv, (uchar256)0x83, 0, pv));

        const int NT_CH = NT >> 2;
        float64 ss_tot = 0.0f;
        float64 hs0 = 0.0f, hs1 = 0.0f;
#pragma loop_unroll(1)
        for (int ch = 0; ch < 4; ++ch) {
            const int tile_beg = ch * NT_CH;
            const int tile_end = tile_beg + NT_CH;
            float64 ss0 = 0.0f, ss1 = 0.0f;
#pragma loop_unroll(1)
            for (int tile = tile_beg; tile < tile_end; ++tile) {
                const int d0 = tile << 7;
                int5 hc0 = {d0, 0, t, 0, 0}, hc1 = {d0, 1, t, 0, 0}, hc2 = {d0, 2, t, 0, 0}, hc3 = {d0, 3, t, 0, 0};
                const bfloat128 bh0 = v_bf16_ld_tnsr_b(hc0, h, SW_L0CS);
                const bfloat128 bh1 = v_bf16_ld_tnsr_b(hc1, h, SW_L0CS);
                const bfloat128 bh2 = v_bf16_ld_tnsr_b(hc2, h, SW_L0CS);
                const bfloat128 bh3 = v_bf16_ld_tnsr_b(hc3, h, SW_L0CS);
                float64_pair_t s;
                {
                    const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(bh0);
                    const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(bh1);
                    if (div_h_rms) {
                        hs0 = v_f32_mac_b(h0.v1, h0.v1, hs0); hs1 = v_f32_mac_b(h0.v2, h0.v2, hs1);
                        hs0 = v_f32_mac_b(h1.v1, h1.v1, hs0); hs1 = v_f32_mac_b(h1.v2, h1.v2, hs1);
                    }
                    s.v1 = v_f32_mac_b(h1.v1, p1, h0.v1 * p0);
                    s.v2 = v_f32_mac_b(h1.v2, p1, h0.v2 * p0);
                }
                {
                    const float64_pair_t h2 = v_convert_bf16_to_f32_all_b(bh2);
                    const float64_pair_t h3 = v_convert_bf16_to_f32_all_b(bh3);
                    if (div_h_rms) {
                        hs0 = v_f32_mac_b(h2.v1, h2.v1, hs0); hs1 = v_f32_mac_b(h2.v2, h2.v2, hs1);
                        hs0 = v_f32_mac_b(h3.v1, h3.v1, hs0); hs1 = v_f32_mac_b(h3.v2, h3.v2, hs1);
                    }
                    s.v1 = v_f32_mac_b(h3.v1, p3, v_f32_mac_b(h2.v1, p2, s.v1));
                    s.v2 = v_f32_mac_b(h3.v2, p3, v_f32_mac_b(h2.v2, p2, s.v2));
                }
                const bfloat128 xb = v_convert_f32_to_bf16_all_b(s);
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
                ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
                ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
                xb_loc[tile] = xb;
            }
            ss_tot = ss_tot + (ss0 + ss1);
        }

        // Write normalized x_norm directly from VLM (2-tile pipelined L0 norm_w loads + HBM stores, st_l_v=1, ld_l_v=3, 0 compiler spills!)
        const float64 h_inv = div_h_rms ? g2m_rsqrt(g2m_sum64(hs0 + hs1) * inv_4d + norm_eps) : (float64)1.0f;
        const float64 r = g2m_rsqrt(g2m_sum64(ss_tot) * inv_d + norm_eps);
        float64 vmax0 = 0.0f, vmax1 = 0.0f;
        const int NT2 = NT & ~1;
#pragma loop_unroll(1)
        for (int tile = 0; tile < NT2; tile += 2) {
            const int d0 = tile << 7;
            int5 wc0 = {d0, 0, 0, 0, 0}, wc1 = {d0 + 128, 0, 0, 0, 0};
            const bfloat128 bw0 = v_bf16_ld_tnsr_b(wc0, norm_w);
            const bfloat128 bw1 = v_bf16_ld_tnsr_b(wc1, norm_w);
            bfloat128 yb0, yb1;
            {
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb_loc[tile + 0]);
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(bw0);
                float64_pair_t y = {(xf.v1 * r) * wf.v1, (xf.v2 * r) * wf.v2};
                yb0 = v_convert_f32_to_bf16_all_b(y);
            }
            {
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb_loc[tile + 1]);
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(bw1);
                float64_pair_t y = {(xf.v1 * r) * wf.v1, (xf.v2 * r) * wf.v2};
                yb1 = v_convert_f32_to_bf16_all_b(y);
            }
            if (!skip_bf16) {
                int5 xc = {d0, t, 0, 0, 0};
                v_bf16_st_tnsr(xc, x_norm, yb0);
                xc[0] = d0 + 128;
                v_bf16_st_tnsr(xc, x_norm, yb1);
            }
            if (emit_f8) {
                const float64_pair_t yf0 = v_convert_bf16_to_f32_all_b(yb0);
                const float64_pair_t yf1 = v_convert_bf16_to_f32_all_b(yb1);
                vmax0 = g2m_finite_max_f32(vmax0, yf0.v1);
                vmax1 = g2m_finite_max_f32(vmax1, yf0.v2);
                vmax0 = g2m_finite_max_f32(vmax0, yf1.v1);
                vmax1 = g2m_finite_max_f32(vmax1, yf1.v2);
            }
        }
        if (emit_f8) {
            const float64 amax = g2m_max64(v_f32_max_b(vmax0, vmax1));
            const g2m_f32_scale_t ps = g2m_exact_scale_f32_from_amax(amax);
            int5 fsc = {0, t, 0, 0, 0};
            v_f32_st_tnsr(fsc, x_scale, ps.scale);
            int5 fc = {0, t, 0, 0, 0};
            float64_pair_t f0 = {(float64)0.0f, (float64)0.0f};
#pragma loop_unroll(1)
            for (int k = 0; k < NT2; ++k) {
                const int d0 = k << 7;
                int5 wc = {d0, 0, 0, 0, 0};
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb_loc[k]);
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
                const float64_pair_t y = {(xf.v1 * r) * wf.v1, (xf.v2 * r) * wf.v2};
                const float64_pair_t fcur = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(y));
                if ((k & 1) == 0) {
                    f0 = fcur;
                } else {
                    fc[0] = (k - 1) << 7;
                    v_u8_st_tnsr(fc, x_f8, g2m_f32_quad_to_f8_143_sub_safe(
                        f0.v1 * ps.inv, f0.v2 * ps.inv, fcur.v1 * ps.inv, fcur.v2 * ps.inv));
                }
            }
        }

        // 2. Vector-load hc_scale[0..2] & hc_base & mixes sequentially (0 VLM spills!)
        int5 sc0 = {0, 0, 0, 0, 0};
        const float64 sv = v_f32_ld_tnsr_b(sc0, hc_scale);
        int5 oc = {0, t, 0, 0, 0};
        {
            const float64 s0 = pre_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x80, 0, sv));
            int5 bc = {0, 0, 0, 0, 0};
            int5 mc = {0, t, 0, 0, 0};
            const float64 bp = v_f32_ld_tnsr_b(bc, hc_base);
            float64 mp = v_f32_ld_tnsr_b(mc, mixes);
            if (split_k2) { int5 mc1 = {0, t + sk_off, 0, 0, 0}; mp += v_f32_ld_tnsr_b(mc1, mixes); }
            if (div_h_rms) mp *= h_inv;
            const float64 pre_v = g2m_sigmoid(mp * s0 + bp) + hc_eps;
            v_f32_st_tnsr_partial(oc, pre_out, pre_v, 3, 0);
        }
        {
            const float64 s1 = pre_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x81, 0, sv));
            int5 bc = {4, 0, 0, 0, 0};
            int5 mc = {4, t, 0, 0, 0};
            const float64 bq = v_f32_ld_tnsr_b(bc, hc_base);
            float64 mq = v_f32_ld_tnsr_b(mc, mixes);
            if (split_k2) { int5 mc1 = {4, t + sk_off, 0, 0, 0}; mq += v_f32_ld_tnsr_b(mc1, mixes); }
            if (div_h_rms) mq *= h_inv;
            const float64 post_v = 2.0f * g2m_sigmoid(mq * s1 + bq);
            v_f32_st_tnsr_partial(oc, post_out, post_v, 3, 0);
        }
        float64 comb;
        {
            const float64 s2 = pre_bcast_dg0(v_f32_shuffle_b(sv, (uchar256)0x82, 0, sv));
            int5 bc = {8, 0, 0, 0, 0};
            int5 mc = {8, t, 0, 0, 0};
            const float64 bm = v_f32_ld_tnsr_b(bc, hc_base);
            float64 mm = v_f32_ld_tnsr_b(mc, mixes);
            if (split_k2) { int5 mc1 = {8, t + sk_off, 0, 0, 0}; mm += v_f32_ld_tnsr_b(mc1, mixes); }
            if (div_h_rms) mm *= h_inv;
            comb = mm * s2 + bm;
        }

        const uint64 lanes = read_lane_id_4b_b();
        const uint64 ul = lanes & 7;
        const uint64 g1_bit = (lanes & 8) << 2;
        const uint64 u1 = ((ul ^ 1) | g1_bit | 0x80) * 0x01010101;
        const uint64 u2 = ((ul ^ 2) | g1_bit | 0x80) * 0x01010101;
        const uchar256 sh1 = *((uchar256*)&u1);
        const uchar256 sh2 = *((uchar256*)&u2);

        float64 rmax = v_f32_max_b(comb, v_f32_shuffle_b(comb, sh1, 0, comb));
        rmax = v_f32_max_b(rmax, v_f32_shuffle_b(rmax, sh2, 0, rmax));
        comb = g2m_exp(comb - rmax);
        float64 rsum = comb + v_f32_shuffle_b(comb, sh1, 0, comb);
        rsum = rsum + v_f32_shuffle_b(rsum, sh2, 0, rsum);
        comb = comb * g2m_recip(rsum) + hc_eps;

        int5 cc = {t, 0, 0, 0, 0};
        const int n_ch = get_dim_size(comb_t, 1) >> 1;  // 8 (runtime bound prevents 16-shuffle VRF spike -> 0 spills!)
#pragma loop_unroll(1)
        for (int k = 0; k < n_ch; ++k) {
            cc[1] = k;
            v_f32_st_tnsr_partial(cc, comb_t, v_f32_shuffle_b(comb, (uchar256)(0x80u | (unsigned int)k), 0, comb), 0, 0);
            cc[1] = 8 + k;
            v_f32_st_tnsr_partial(cc, comb_t, v_f32_shuffle_b(comb, (uchar256)(0xa0u | (unsigned int)k), 0, comb), 0, 0);
        }
    }
}
