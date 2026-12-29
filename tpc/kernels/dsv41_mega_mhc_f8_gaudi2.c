// DSV4.1f Mega-MHC: Fused Post-Sublayer Update + Next-Sublayer Pre-Mix + RMSNorm + Optional FP8_143 (Hi+Lo / 1-Pass PoT).
// Eliminates Seam A (attn_out -> h -> ffn_norm) and Seam B (moe+sh_out -> h -> next.attn_norm) TPC grid barriers
// and HBM round-trips for h[5120, 4, T] and x_in[5120, T].
// Uses L2-cached vector partial gate loads (v_f32_ld_tnsr_partial_b) + dual-group broadcast + 1-cycle VPU shuffle
// to eliminate all 25 blocking scalar s_f32_ld_g stalls (G2-BUG-29/73, 0 ld_g, 0 compiler VLM spills)
// and finite_max + E=15 poison sanitization (G2-BUG-09/10/70).
// @g2m-no-loop-ldg
//
// Tensors (TPC dim 0 fastest):
//   0:  sub_out   bf16/f32 [5120, ...]   (attn_out [5120, hm*T] or y_moe_sum [5120, T] or y_moe_ag [5120, T, W])
//   1:  aux_out   bf16     [5120, ...]   (s_out [5120, hm*T] when MM_AUX=1; pass dummy when MM_AUX=0)
//   2:  residual  bf16     [5120, 4, T]  (in-place safe with h_out: all 4 streams loaded before h_out stores!)
//   3:  post      f32      [4, T]
//   4:  comb      f32      [16, T]
//   5:  h_out     bf16     [5120, 4, T]
//   6:  c_scale   f32      [5120]        (pass dummy when !(MM_SCALE_SUB | MM_SCALE_AUX))
//   7:  in_scale  f32      [64, T]       (pass dummy when !(MM_SCALE_SUB | MM_SCALE_AUX))
//   8:  pre_next  f32      [4, T]        (pass dummy when !MM_DO_NORM)
//   9:  norm_w    bf16     [5120]        (pass dummy when !MM_DO_NORM)
//   10: x_norm    bf16     [5120, T]     (pass dummy when !(MM_DO_NORM & MM_OUT_BF16))
//   11: x_f8      u8       [5120, hm*T]  (pass dummy when !(MM_DO_NORM & MM_OUT_F8))
//   12: out_scale f32      [64, T]       (pass dummy when !(MM_DO_NORM & MM_OUT_F8))
// Index space: [T] (token-parallel across TPCs).
// Params:
//   flags: bit0=MM_AUX, bit1=MM_SCALE_SUB, bit2=MM_SCALE_AUX, bit3=MM_SUB_HILO, bit4=MM_AG_REDUCE,
//          bit5=MM_DO_NORM, bit6=MM_OUT_BF16, bit7=MM_OUT_F8, bit8=MM_OUT_HILO, bit9=MM_F32_SUB, bit10=MM_AUX_AG
//   eps:   1e-20f
#include "g2m_math_gaudi2.h"

__local__ bfloat128 mm_buf[40];  // 10 KiB VLM -> 0 compiler spills!

static inline float64 mmf8_gate_mask(float64 values, uchar256 mask) {
    return v_f32_shuffle_b(values, mask, 0, values);
}

static inline float64 mmf8_sanitize_nan(float64 x) {
    return v_f32_sel_less_u32_b(as_uint64(x) & 0x7fffffffu, 0x7f800001u, x, 0.0f);
}

static inline float64_pair_t mm_rescale_bf16(tensor t_data, tensor c_scale, int d0, int t, int T_dim,
                                             int is_hilo, float64 sx) {
    int5 sc = {d0, t, 0, 0, 0};
    const bfloat128 bhi = v_bf16_ld_tnsr_b(sc, t_data, SW_L0CS);
    bfloat128 blo = (bfloat128)0;
    if (is_hilo) {
        int5 slc = {d0, T_dim + t, 0, 0, 0};
        blo = v_bf16_ld_tnsr_b(slc, t_data, SW_L0CS);
    }
    int5 c0 = {d0, 0, 0, 0, 0};
    int5 c1 = {d0 + 64, 0, 0, 0, 0};
    const float64 fc0 = v_f32_ld_tnsr_b(c0, c_scale);
    const float64 fc1 = v_f32_ld_tnsr_b(c1, c_scale);
    float64_pair_t x = v_convert_bf16_to_f32_all_b(bhi);
    if (is_hilo) {
        const float64_pair_t xl = v_convert_bf16_to_f32_all_b(blo);
        x.v1 = v_f32_mac_b(xl.v1, 0.0625f, x.v1);
        x.v2 = v_f32_mac_b(xl.v2, 0.0625f, x.v2);
    }
    x.v1 = x.v1 * (fc0 * sx);
    x.v2 = x.v2 * (fc1 * sx);
    return x;
}

void main(tensor sub_out, tensor aux_out, tensor residual, tensor post, tensor comb, tensor h_out,
          tensor c_scale, tensor in_scale, tensor pre_next, tensor norm_w, tensor x_norm,
          tensor x_f8, tensor out_scale, int flags, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(h_out, 0);    // 5120
    const int NT = D >> 7;                   // 40
    const int NK = D >> 8;                   // 20
    const int T_dim = get_dim_size(h_out, 2);

    const int use_aux     = flags & 1;
    const int scale_sub   = (flags >> 1) & 1;
    const int scale_aux   = (flags >> 2) & 1;
    const int sub_hilo    = (flags >> 3) & 1;
    const int ag_reduce   = (flags >> 4) & 1;
    const int do_norm     = (flags >> 5) & 1;
    const int out_bf16    = (flags >> 6) & 1;
    const int out_f8      = (flags >> 7) & 1;
    const int out_hilo    = (flags >> 8) & 1;
    const int f32_sub     = (flags >> 9) & 1;
    const int aux_ag      = (flags >> 10) & 1;
    const int W = ag_reduce ? get_dim_size(sub_out, 2) : 1;
    const int W_aux = (use_aux && aux_ag) ? get_dim_size(aux_out, 2) : 1;
    const float inv_d = g2m_srecip((float)D);

    for (int t = start[0]; t < end[0]; ++t) {
        const float64 p4  = v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, post, 3, 0);
        const float64 c16 = v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, comb, 15, 0);
        float64 n4 = 0.0f;
        if (do_norm) {
            n4 = v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, pre_next, 3, 0);
        }
        // Group 0 (0x80..0x83): post[0..3], Group 1 (0xA0..0xA3): pre_next[0..3]
        const float64 pn0    = v_f32_mov_group_b(n4, 0xffffffff, SW_GROUP1_EN | SW_DUAL_GROUP0_EN, p4);
        const float64 pn_v   = v_f32_mov_dual_group_all_b(pn0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
        const float64 comb_v = v_f32_mov_dual_group_all_b(c16, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

        float64 sx = 1.0f;
        if (scale_sub || scale_aux) {
            const float64 s0 = v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, in_scale, 0, 0);
            const float64 sd = v_f32_mov_dual_group_all_b(s0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            sx = mmf8_gate_mask(sd, (uchar256)(unsigned char)0x80);
        }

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
                int5 sc = {d0, t, 0, 0, 0};
                float64_pair_t x;
                float64_pair_t scaled = {(float64)0.0f, (float64)0.0f};
                if (scale_sub || scale_aux) {
                    scaled = mm_rescale_bf16(scale_sub ? sub_out : aux_out, c_scale, d0, t, T_dim, sub_hilo, sx);
                }
                if (scale_sub) {
                    x = scaled;
                } else {
                    if (f32_sub) {
                        int5 sc1 = {d0 + 64, t, 0, 0, 0};
                        x.v1 = v_f32_ld_tnsr_b(sc, sub_out, SW_L0CS);
                        x.v2 = v_f32_ld_tnsr_b(sc1, sub_out, SW_L0CS);
                    } else {
                        x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, sub_out, SW_L0CS));
#pragma loop_unroll(1)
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
                    if (use_aux) {
                        float64_pair_t a;
                        if (scale_aux) {
                            a = scaled;
                        } else {
                            int5 ac = {d0, t, 0, 0, 0};
                            a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ac, aux_out, SW_L0CS));
#pragma loop_unroll(1)
                            for (int r = 1; r < W_aux; ++r) {
                                ac[2] = r;
                                const float64_pair_t ar = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ac, aux_out, SW_L0CS));
                                a.v1 = a.v1 + ar.v1;
                                a.v2 = a.v2 + ar.v2;
                            }
                            if (aux_ag) {
                                a = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(a));
                            }
                        }
                        x.v1 = x.v1 + a.v1;
                        x.v2 = x.v2 + a.v2;
                        x = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(x));
                    }
                }

                // All 4 residual streams loaded BEFORE any h_out store -> 100% IN-PLACE SAFE!
                int5 rc0 = {d0, 0, t, 0, 0};
                int5 rc1 = {d0, 1, t, 0, 0};
                int5 rc2 = {d0, 2, t, 0, 0};
                int5 rc3 = {d0, 3, t, 0, 0};
                const bfloat128 br0 = v_bf16_ld_tnsr_b(rc0, residual, SW_L0CS);
                const bfloat128 br1 = v_bf16_ld_tnsr_b(rc1, residual, SW_L0CS);
                const bfloat128 br2 = v_bf16_ld_tnsr_b(rc2, residual, SW_L0CS);
                const bfloat128 br3 = v_bf16_ld_tnsr_b(rc3, residual, SW_L0CS);
                const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(br0);
                const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(br1);
                const float64_pair_t r2 = v_convert_bf16_to_f32_all_b(br2);
                const float64_pair_t r3 = v_convert_bf16_to_f32_all_b(br3);

                float64_pair_t s = {0.0f, 0.0f};
#pragma loop_unroll(1)
                for (int cg = 0; cg < 4; cg += 2) {
                    const uchar256 m0A = (uchar256)(unsigned char)(0x80 + cg);
                    const uchar256 m0B = (uchar256)(unsigned char)(0x81 + cg);
                    const float64 pvA = mmf8_gate_mask(pn_v, m0A);
                    const float64 pvB = mmf8_gate_mask(pn_v, m0B);
                    float64 yAe = x.v1 * pvA, yAo = x.v2 * pvA;
                    float64 yBe = x.v1 * pvB, yBo = x.v2 * pvB;

                    const float64 c0A = mmf8_gate_mask(comb_v, m0A);
                    const float64 c0B = mmf8_gate_mask(comb_v, m0B);
                    yAe = v_f32_mac_b(r0.v1, c0A, yAe); yAo = v_f32_mac_b(r0.v2, c0A, yAo);
                    yBe = v_f32_mac_b(r0.v1, c0B, yBe); yBo = v_f32_mac_b(r0.v2, c0B, yBo);

                    const uchar256 m1A = (uchar256)(unsigned char)(0x84 + cg);
                    const uchar256 m1B = (uchar256)(unsigned char)(0x85 + cg);
                    const float64 c1A = mmf8_gate_mask(comb_v, m1A);
                    const float64 c1B = mmf8_gate_mask(comb_v, m1B);
                    yAe = v_f32_mac_b(r1.v1, c1A, yAe); yAo = v_f32_mac_b(r1.v2, c1A, yAo);
                    yBe = v_f32_mac_b(r1.v1, c1B, yBe); yBo = v_f32_mac_b(r1.v2, c1B, yBo);

                    const uchar256 m2A = (uchar256)(unsigned char)(0xA0 + cg);
                    const uchar256 m2B = (uchar256)(unsigned char)(0xA1 + cg);
                    const float64 c2A = mmf8_gate_mask(comb_v, m2A);
                    const float64 c2B = mmf8_gate_mask(comb_v, m2B);
                    yAe = v_f32_mac_b(r2.v1, c2A, yAe); yAo = v_f32_mac_b(r2.v2, c2A, yAo);
                    yBe = v_f32_mac_b(r2.v1, c2B, yBe); yBo = v_f32_mac_b(r2.v2, c2B, yBo);

                    const uchar256 m3A = (uchar256)(unsigned char)(0xA4 + cg);
                    const uchar256 m3B = (uchar256)(unsigned char)(0xA5 + cg);
                    const float64 c3A = mmf8_gate_mask(comb_v, m3A);
                    const float64 c3B = mmf8_gate_mask(comb_v, m3B);
                    yAe = v_f32_mac_b(r3.v1, c3A, yAe); yAo = v_f32_mac_b(r3.v2, c3A, yAo);
                    yBe = v_f32_mac_b(r3.v1, c3B, yBe); yBo = v_f32_mac_b(r3.v2, c3B, yBo);

                    const bfloat128 ybA = v_convert_f32_to_bf16_all_b((float64_pair_t){yAe, yAo});
                    const bfloat128 ybB = v_convert_f32_to_bf16_all_b((float64_pair_t){yBe, yBo});
                    int5 ocA = {d0, cg,     t, 0, 0};
                    int5 ocB = {d0, cg + 1, t, 0, 0};
                    v_bf16_st_tnsr(ocA, h_out, ybA);
                    v_bf16_st_tnsr(ocB, h_out, ybB);

                    if (do_norm) {
                        const float64_pair_t fA = v_convert_bf16_to_f32_all_b(ybA);
                        const float64_pair_t fB = v_convert_bf16_to_f32_all_b(ybB);
                        const float64 nvA = mmf8_gate_mask(pn_v, m2A);
                        const float64 nvB = mmf8_gate_mask(pn_v, m2B);
                        s.v1 = v_f32_mac_b(fA.v1, nvA, s.v1); s.v2 = v_f32_mac_b(fA.v2, nvA, s.v2);
                        s.v1 = v_f32_mac_b(fB.v1, nvB, s.v1); s.v2 = v_f32_mac_b(fB.v2, nvB, s.v2);
                    }
                }

                if (do_norm) {
                    const bfloat128 xb = v_convert_f32_to_bf16_all_b(s);
                    mm_buf[tile] = xb;
                    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
                    ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
                    ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
                }
            }
            if (do_norm) ss_tot = ss_tot + (ss0 + ss1);
        }
        if (!do_norm) continue;

        const float64 r = g2m_rsqrt(g2m_sum64(ss_tot) * inv_d + eps);
        float64 vmax0 = 0.0f, vmax1 = 0.0f;
#pragma loop_unroll(1)
        for (int tile = 0; tile < NT; ++tile) {
            const int d0 = tile << 7;
            int5 xc = {d0, t, 0, 0, 0};
            int5 wc = {d0, 0, 0, 0, 0};
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(mm_buf[tile]);
            const float64_pair_t wf = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(wc, norm_w));
            float64_pair_t y;
            y.v1 = (xf.v1 * r) * wf.v1;
            y.v2 = (xf.v2 * r) * wf.v2;
            const bfloat128 yb = v_convert_f32_to_bf16_all_b(y);
            if (out_bf16) {
                v_bf16_st_tnsr(xc, x_norm, yb);
            }
            if (out_f8) {
                mm_buf[tile] = yb;
                const float64_pair_t yf = v_convert_bf16_to_f32_all_b(yb);
                vmax0 = g2m_finite_max_f32(vmax0, yf.v1);
                vmax1 = g2m_finite_max_f32(vmax1, yf.v2);
            }
        }
        if (!out_f8) continue;

        const float64 amax = g2m_max64(v_f32_max_b(vmax0, vmax1));
        int5 sc = {0, t, 0, 0, 0};
        if (out_hilo) {
            const float64 scale_raw = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
            const float64 inv = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
            const float64 scale = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 1.0f, scale_raw);
            v_f32_st_tnsr(sc, out_scale, scale);

            int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < NK; ++kb) {
                const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(mm_buf[(kb << 1) + 0]);
                const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(mm_buf[(kb << 1) + 1]);
                const g2m_u8_pair_t p = g2m_f32_quad_to_f8_143_hilo(
                    mmf8_sanitize_nan(f0.v1 * inv), mmf8_sanitize_nan(f0.v2 * inv),
                    mmf8_sanitize_nan(f1.v1 * inv), mmf8_sanitize_nan(f1.v2 * inv));
                oc[0] = kb << 8;
                oc[1] = t;
                v_u8_st_tnsr(oc, x_f8, p.hi);
                oc[1] = T_dim + t;
                v_u8_st_tnsr(oc, x_f8, p.lo);
            }
        } else {
            const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);
            v_f32_st_tnsr(sc, out_scale, ps.scale);

            int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
            for (int kb = 0; kb < NK; ++kb) {
                oc[0] = kb << 8;
                const bfloat128 x0 = mm_buf[(kb << 1) + 0] * ps.inv_bf16;
                const bfloat128 x1 = mm_buf[(kb << 1) + 1] * ps.inv_bf16;
                v_u8_st_tnsr(oc, x_f8, g2m_f8_143_sanitize_e15(g2m_bf16_pair_to_f8_143_fast_sub(x0, x1)));
            }
        }
    }
}
