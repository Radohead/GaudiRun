// DSV4.1f 24-TPC 3-Stage Split Mega-MHC (Post-Sublayer + Pre-Mix + RMSNorm + Parallel FP8_143 Quant).
// Splits D=5120 into 4 chunks per token (grid = 4 * UT -> all 24 TPCs active at UT=6, 10 tiles/TPC instead of 40!).
// Stage 0 (mode=0): ag_reduce + aux_ag + hc_post -> h_out, pre_mix -> x_norm, partial sum-of-squares -> partial_buf[0, ch, t].
// Stage 1 (mode=1): 4-chunk ss reduction + rsqrt + RMSNorm in-place on x_norm; if MM_OUT_F8, partial amax -> partial_buf[0, 4+ch, t].
// Stage 2 (mode=2): 4-chunk amax reduction + FP8_143 (Hi+Lo or 1-Pass PoT) x_norm -> x_f8 + out_scale (runs IN PARALLEL with MME!).
// Uses L2-cached vector partial gate loads (v_f32_ld_tnsr_partial_b) + dual-group broadcast + 1-cycle VPU shuffle
// to eliminate all 24 contending blocking scalar s_f32_ld_g stalls (G2-BUG-29/73, 0 ld_g, 0/0 VLM spill, bit-exact on finite inputs)
// and finite_max + E=15 poison sanitization (G2-BUG-09/10/70).
// @g2m-no-loop-ldg
//
// Tensors (TPC dim 0 fastest):
//   0:  sub_out     bf16 [5120, UT] or [5120, UT, W]
//   1:  aux_out     bf16 [5120, UT] or [5120, UT, W_aux]
//   2:  residual    bf16 [5120, 4, UT]
//   3:  post        f32  [4, UT]
//   4:  comb        f32  [16, UT]
//   5:  h_out       bf16 [5120, 4, UT]
//   6:  pre_next    f32  [4, UT]
//   7:  norm_w      bf16 [5120]
//   8:  x_norm      bf16 [5120, UT]
//   9:  x_f8        u8   [5120, hm*UT]
//   10: out_scale   f32  [64, UT]
//   11: partial_buf f32  [64, 8, UT]
// Index space: [4 * UT].
// Params:
//   flags: bit0=MM_AUX, bit4=MM_AG_REDUCE, bit7=MM_OUT_F8, bit8=MM_OUT_HILO, bit10=MM_AUX_AG,
//          bits12..13=STAGE (0, 1, 2)
//   eps:   1e-20f
#include "g2m_math_gaudi2.h"

static inline float64 mm24_gate_mask(float64 values, uchar256 mask) {
    return v_f32_shuffle_b(values, mask, 0, values);
}

static inline float64 mm24_sanitize_nan(float64 x) {
    return v_f32_sel_less_u32_b(as_uint64(x) & 0x7fffffffu, 0x7f800001u, x, 0.0f);
}

void main(tensor sub_out, tensor aux_out, tensor residual, tensor post, tensor comb, tensor h_out,
          tensor pre_next, tensor norm_w, tensor x_norm, tensor x_f8, tensor out_scale,
          tensor partial_buf, int flags, float eps)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(x_norm, 0);    // 5120
    const int NT = D >> 7;                    // 40
    const int NT_CH = NT >> 2;                // 10
    const int NK = D >> 8;                    // 20
    const int NK_CH = NK >> 2;                // 5
    const int T_dim = get_dim_size(x_norm, 1);

    const int use_aux   = flags & 1;
    const int ag_reduce = (flags >> 4) & 1;
    const int out_f8    = (flags >> 7) & 1;
    const int out_hilo  = (flags >> 8) & 1;
    const int aux_ag    = (flags >> 10) & 1;
    const int stage     = (flags >> 12) & 3;
    const int W         = ag_reduce ? get_dim_size(sub_out, 2) : 1;
    const int W_aux     = (use_aux && aux_ag) ? get_dim_size(aux_out, 2) : 1;
    const float inv_d   = g2m_srecip((float)D);

    if (stage == 0) {
        int cached_t = -1;
        float64 pn_v   = 0.0f;  // Group 0 (0x80..0x83): post[0..3], Group 1 (0xA0..0xA3): pre_next[0..3]
        float64 comb_v = 0.0f;  // Group 0 (0x80..0x87): comb[0..7], Group 1 (0xA0..0xA7): comb[8..15]
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int t  = pp >> 2;
            const int ch = pp & 3;
            const int tile_beg = ch * NT_CH;
            const int tile_end = tile_beg + NT_CH;

            if (t != cached_t) {
                cached_t = t;
                const float64 p4  = v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, post, 3, 0);
                const float64 n4  = v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, pre_next, 3, 0);
                const float64 c16 = v_f32_ld_tnsr_partial_b((int5){0, t, 0, 0, 0}, comb, 15, 0);
                const float64 pn0 = v_f32_mov_group_b(n4, 0xffffffff, SW_GROUP1_EN | SW_DUAL_GROUP0_EN, p4);
                pn_v   = v_f32_mov_dual_group_all_b(pn0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                comb_v = v_f32_mov_dual_group_all_b(c16, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            }

            float64 ss0 = 0.0f, ss1 = 0.0f;
#pragma loop_unroll(1)
            for (int tile = tile_beg; tile < tile_end; ++tile) {
                const int d0 = tile << 7;
                int5 sc = {d0, t, 0, 0, 0};
                float64_pair_t x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, sub_out, SW_L0CS));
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
                if (use_aux) {
                    int5 ac = {d0, t, 0, 0, 0};
                    float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ac, aux_out, SW_L0CS));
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
                    x.v1 = x.v1 + a.v1;
                    x.v2 = x.v2 + a.v2;
                    x = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(x));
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
                    const float64 pvA = mm24_gate_mask(pn_v, m0A);
                    const float64 pvB = mm24_gate_mask(pn_v, m0B);
                    float64 yAe = x.v1 * pvA, yAo = x.v2 * pvA;
                    float64 yBe = x.v1 * pvB, yBo = x.v2 * pvB;

                    const float64 c0A = mm24_gate_mask(comb_v, m0A);
                    const float64 c0B = mm24_gate_mask(comb_v, m0B);
                    yAe = v_f32_mac_b(r0.v1, c0A, yAe); yAo = v_f32_mac_b(r0.v2, c0A, yAo);
                    yBe = v_f32_mac_b(r0.v1, c0B, yBe); yBo = v_f32_mac_b(r0.v2, c0B, yBo);

                    const uchar256 m1A = (uchar256)(unsigned char)(0x84 + cg);
                    const uchar256 m1B = (uchar256)(unsigned char)(0x85 + cg);
                    const float64 c1A = mm24_gate_mask(comb_v, m1A);
                    const float64 c1B = mm24_gate_mask(comb_v, m1B);
                    yAe = v_f32_mac_b(r1.v1, c1A, yAe); yAo = v_f32_mac_b(r1.v2, c1A, yAo);
                    yBe = v_f32_mac_b(r1.v1, c1B, yBe); yBo = v_f32_mac_b(r1.v2, c1B, yBo);

                    const uchar256 m2A = (uchar256)(unsigned char)(0xA0 + cg);
                    const uchar256 m2B = (uchar256)(unsigned char)(0xA1 + cg);
                    const float64 c2A = mm24_gate_mask(comb_v, m2A);
                    const float64 c2B = mm24_gate_mask(comb_v, m2B);
                    yAe = v_f32_mac_b(r2.v1, c2A, yAe); yAo = v_f32_mac_b(r2.v2, c2A, yAo);
                    yBe = v_f32_mac_b(r2.v1, c2B, yBe); yBo = v_f32_mac_b(r2.v2, c2B, yBo);

                    const uchar256 m3A = (uchar256)(unsigned char)(0xA4 + cg);
                    const uchar256 m3B = (uchar256)(unsigned char)(0xA5 + cg);
                    const float64 c3A = mm24_gate_mask(comb_v, m3A);
                    const float64 c3B = mm24_gate_mask(comb_v, m3B);
                    yAe = v_f32_mac_b(r3.v1, c3A, yAe); yAo = v_f32_mac_b(r3.v2, c3A, yAo);
                    yBe = v_f32_mac_b(r3.v1, c3B, yBe); yBo = v_f32_mac_b(r3.v2, c3B, yBo);

                    const bfloat128 ybA = v_convert_f32_to_bf16_all_b((float64_pair_t){yAe, yAo});
                    const bfloat128 ybB = v_convert_f32_to_bf16_all_b((float64_pair_t){yBe, yBo});
                    int5 ocA = {d0, cg,     t, 0, 0};
                    int5 ocB = {d0, cg + 1, t, 0, 0};
                    v_bf16_st_tnsr(ocA, h_out, ybA);
                    v_bf16_st_tnsr(ocB, h_out, ybB);

                    const float64_pair_t fA = v_convert_bf16_to_f32_all_b(ybA);
                    const float64_pair_t fB = v_convert_bf16_to_f32_all_b(ybB);
                    const float64 nvA = mm24_gate_mask(pn_v, m2A);
                    const float64 nvB = mm24_gate_mask(pn_v, m2B);
                    s.v1 = v_f32_mac_b(fA.v1, nvA, s.v1); s.v2 = v_f32_mac_b(fA.v2, nvA, s.v2);
                    s.v1 = v_f32_mac_b(fB.v1, nvB, s.v1); s.v2 = v_f32_mac_b(fB.v2, nvB, s.v2);
                }
                const bfloat128 xb = v_convert_f32_to_bf16_all_b(s);
                int5 xc = {d0, t, 0, 0, 0};
                v_bf16_st_tnsr(xc, x_norm, xb);
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
                ss0 = v_f32_mac_b(xf.v1, xf.v1, ss0);
                ss1 = v_f32_mac_b(xf.v2, xf.v2, ss1);
            }
            int5 pbc = {0, ch, t, 0, 0};
            v_f32_st_tnsr(pbc, partial_buf, ss0 + ss1);
        }
    } else if (stage == 1) {
        int cached_t = -1;
        float64 r_cached = 0.0f;
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int t  = pp >> 2;
            const int ch = pp & 3;
            const int tile_beg = ch * NT_CH;
            const int tile_end = tile_beg + NT_CH;

            if (t != cached_t) {
                cached_t = t;
                int5 pbc0 = {0, 0, t, 0, 0};
                int5 pbc1 = {0, 1, t, 0, 0};
                int5 pbc2 = {0, 2, t, 0, 0};
                int5 pbc3 = {0, 3, t, 0, 0};
                const float64 s0 = v_f32_ld_tnsr_b(pbc0, partial_buf, SW_L0CS);
                const float64 s1 = v_f32_ld_tnsr_b(pbc1, partial_buf, SW_L0CS);
                const float64 s2 = v_f32_ld_tnsr_b(pbc2, partial_buf, SW_L0CS);
                const float64 s3 = v_f32_ld_tnsr_b(pbc3, partial_buf, SW_L0CS);
                const float64 ss_tot = g2m_sum64(((s0 + s1) + s2) + s3);
                r_cached = g2m_rsqrt(ss_tot * inv_d + eps);
            }
            const float64 r = r_cached;

            float64 vmax0 = 0.0f, vmax1 = 0.0f;
            float64 vmax2 = 0.0f, vmax3 = 0.0f;
            int tile = tile_beg;
#pragma loop_unroll(1)
            for (; tile + 1 < tile_end; tile += 2) {
                const int d0 = tile << 7;
                const int d1 = (tile + 1) << 7;
                int5 xc0 = {d0, t, 0, 0, 0};
                int5 xc1 = {d1, t, 0, 0, 0};
                int5 wc0 = {d0, 0, 0, 0, 0};
                int5 wc1 = {d1, 0, 0, 0, 0};
                const bfloat128 xb0 = v_bf16_ld_tnsr_b(xc0, x_norm, SW_L0CS);
                const bfloat128 wb0 = v_bf16_ld_tnsr_b(wc0, norm_w);
                const bfloat128 xb1 = v_bf16_ld_tnsr_b(xc1, x_norm, SW_L0CS);
                const bfloat128 wb1 = v_bf16_ld_tnsr_b(wc1, norm_w);
                const float64_pair_t xf0 = v_convert_bf16_to_f32_all_b(xb0);
                const float64_pair_t wf0 = v_convert_bf16_to_f32_all_b(wb0);
                const float64_pair_t xf1 = v_convert_bf16_to_f32_all_b(xb1);
                const float64_pair_t wf1 = v_convert_bf16_to_f32_all_b(wb1);
                float64_pair_t y0, y1;
                y0.v1 = (xf0.v1 * r) * wf0.v1;
                y0.v2 = (xf0.v2 * r) * wf0.v2;
                y1.v1 = (xf1.v1 * r) * wf1.v1;
                y1.v2 = (xf1.v2 * r) * wf1.v2;
                const bfloat128 yb0 = v_convert_f32_to_bf16_all_b(y0);
                const bfloat128 yb1 = v_convert_f32_to_bf16_all_b(y1);
                v_bf16_st_tnsr(xc0, x_norm, yb0);
                v_bf16_st_tnsr(xc1, x_norm, yb1);
                if (out_f8) {
                    const float64_pair_t yf0 = v_convert_bf16_to_f32_all_b(yb0);
                    const float64_pair_t yf1 = v_convert_bf16_to_f32_all_b(yb1);
                    vmax0 = g2m_finite_max_f32(vmax0, yf0.v1);
                    vmax1 = g2m_finite_max_f32(vmax1, yf0.v2);
                    vmax2 = g2m_finite_max_f32(vmax2, yf1.v1);
                    vmax3 = g2m_finite_max_f32(vmax3, yf1.v2);
                }
            }
            if (tile < tile_end) {
                const int d0 = tile << 7;
                int5 xc = {d0, t, 0, 0, 0};
                int5 wc = {d0, 0, 0, 0, 0};
                const bfloat128 xb = v_bf16_ld_tnsr_b(xc, x_norm, SW_L0CS);
                const bfloat128 wb = v_bf16_ld_tnsr_b(wc, norm_w);
                const float64_pair_t xf = v_convert_bf16_to_f32_all_b(xb);
                const float64_pair_t wf = v_convert_bf16_to_f32_all_b(wb);
                float64_pair_t y;
                y.v1 = (xf.v1 * r) * wf.v1;
                y.v2 = (xf.v2 * r) * wf.v2;
                const bfloat128 yb = v_convert_f32_to_bf16_all_b(y);
                v_bf16_st_tnsr(xc, x_norm, yb);
                if (out_f8) {
                    const float64_pair_t yf = v_convert_bf16_to_f32_all_b(yb);
                    vmax0 = g2m_finite_max_f32(vmax0, yf.v1);
                    vmax1 = g2m_finite_max_f32(vmax1, yf.v2);
                }
            }
            if (out_f8) {
                const float64 vm = v_f32_max_b(v_f32_max_b(vmax0, vmax1), v_f32_max_b(vmax2, vmax3));
                int5 amc = {0, 4 + ch, t, 0, 0};
                v_f32_st_tnsr(amc, partial_buf, g2m_max64(vm));
            }
        }
    } else {
        int cached_t = -1;
        float64 inv_cached = 0.0f;
        float64 scale_cached = 1.0f;
        bfloat128 inv_bf16_cached = (bfloat128)0;
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int t  = pp >> 2;
            const int ch = pp & 3;
            const int kb_beg = ch * NK_CH;
            const int kb_end = kb_beg + NK_CH;

            if (t != cached_t) {
                cached_t = t;
                int5 amc0 = {0, 4, t, 0, 0};
                int5 amc1 = {0, 5, t, 0, 0};
                int5 amc2 = {0, 6, t, 0, 0};
                int5 amc3 = {0, 7, t, 0, 0};
                const float64 m0 = g2m_finite_abs_f32(v_f32_ld_tnsr_b(amc0, partial_buf, SW_L0CS));
                const float64 m1 = g2m_finite_abs_f32(v_f32_ld_tnsr_b(amc1, partial_buf, SW_L0CS));
                const float64 m2 = g2m_finite_abs_f32(v_f32_ld_tnsr_b(amc2, partial_buf, SW_L0CS));
                const float64 m3 = g2m_finite_abs_f32(v_f32_ld_tnsr_b(amc3, partial_buf, SW_L0CS));
                const float64 amax = v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3));
                if (out_hilo) {
                    const float64 scale_raw = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
                    inv_cached   = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
                    scale_cached = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 1.0f, scale_raw);
                } else {
                    const g2m_pot_scale_t ps = g2m_exact_scale_from_amax(amax);
                    scale_cached    = ps.scale;
                    inv_bf16_cached = ps.inv_bf16;
                }
            }
            int5 sc = {0, t, 0, 0, 0};
            if (ch == 0) v_f32_st_tnsr(sc, out_scale, scale_cached);
            if (out_hilo) {
                const float64 inv = inv_cached;
                int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
                for (int kb = kb_beg; kb < kb_end; ++kb) {
                    const int k0 = kb << 8;
                    int5 x0c = {k0, t, 0, 0, 0};
                    int5 x1c = {k0 + 128, t, 0, 0, 0};
                    const bfloat128 b0 = v_bf16_ld_tnsr_b(x0c, x_norm, SW_L0CS);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b(x1c, x_norm, SW_L0CS);
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(b0);
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(b1);
                    const g2m_u8_pair_t p = g2m_f32_quad_to_f8_143_hilo(
                        mm24_sanitize_nan(f0.v1 * inv), mm24_sanitize_nan(f0.v2 * inv),
                        mm24_sanitize_nan(f1.v1 * inv), mm24_sanitize_nan(f1.v2 * inv));
                    oc[0] = k0;
                    oc[1] = t;
                    v_u8_st_tnsr(oc, x_f8, p.hi);
                    oc[1] = T_dim + t;
                    v_u8_st_tnsr(oc, x_f8, p.lo);
                }
            } else {
                const bfloat128 inv_bf16 = inv_bf16_cached;
                int5 oc = {0, t, 0, 0, 0};
#pragma loop_unroll(1)
                for (int kb = kb_beg; kb < kb_end; ++kb) {
                    const int k0 = kb << 8;
                    int5 x0c = {k0, t, 0, 0, 0};
                    int5 x1c = {k0 + 128, t, 0, 0, 0};
                    const bfloat128 b0 = v_bf16_ld_tnsr_b(x0c, x_norm, SW_L0CS);
                    const bfloat128 b1 = v_bf16_ld_tnsr_b(x1c, x_norm, SW_L0CS);
                    oc[0] = k0;
                    const bfloat128 x0 = b0 * inv_bf16;
                    const bfloat128 x1 = b1 * inv_bf16;
                    v_u8_st_tnsr(oc, x_f8, g2m_f8_143_sanitize_e15(g2m_bf16_pair_to_f8_143_fast_sub(x0, x1)));
                }
            }
        }
    }
}
