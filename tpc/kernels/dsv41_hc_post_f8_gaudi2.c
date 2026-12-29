// DSV4.1f Fused wo_b / sh2 Per-Channel + Dynamic Per-Token Rescale (with optional Hi+Lo recombination) & Hyper-Connections Post Update.
// Rescales sub_out[d, t] (or aux_out[d, t] when scale_aux bit 2 is set, EXPERT_SHARED_SCALE fusion) in pure F32 before mHC 4-stream update.
//
// Tensors (TPC dim 0 fastest):
//   sub_out  bf16/f32 [5120, T_or_2T] (F32 [even64, odd64] supported when bit 1 set & scale_aux=1)
//   aux_out  bf16     [5120, T_or_2T] (used only if add_aux bit 0 != 0; pass sub_out dummy otherwise)
//   residual bf16     [5120, 4, T]
//   post     f32      [4, T]
//   comb     f32      [16, T] or [T, 16] (transposed when bit 3 is set)
//   h_out    bf16     [5120, 4, T]
//   c_scale  f32      [5120]          (pre-interleaved [even 64, odd 64] per 128 cols from dsv41_mxfp8_deq_f8_pc)
//   x_scale  f32      [64, T]         (lane 0 = per-token scale from quantizer)
// Index space: [40 * T].
// Params: add_aux bits: bit 0 = add aux_out, bit 1 = sub_out is F32 [even64, odd64],
//         bit 2 = rescale aux_out (sh2) instead of sub_out (y_moe_sum), bit 3 = comb is transposed [T, 16],
//         bit 4 = sub_out is 256-col interleaved BF16 (1Cat delayed de-interleave after ReduceScatter!).
//         use_hilo (0 or 1).
#include "g2m_math_gaudi2.h"

__local__ float hc_pf8_c_loc[16];
__local__ float64 hc_deinter_vlm[2];
__local__ float64 hc_cs_vlm[80];

void main(tensor sub_out, tensor aux_out, tensor residual, tensor post, tensor comb, tensor h_out,
          tensor c_scale, tensor x_scale, int add_aux, int use_hilo)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NT = get_dim_size(sub_out, 0) >> 7;  // 40
    const int aux = add_aux & 1;
    const int f32_sub = (add_aux >> 1) & 1;
    const int scale_aux = (add_aux >> 2) & 1;
    const int comb_tr = (add_aux >> 3) & 1;
    const int deinter_sub = (add_aux >> 4) & 1;
    const int T_dim = scale_aux ? get_dim_size(aux_out, 1) : get_dim_size(sub_out, 1);
    const int T = use_hilo ? (T_dim >> 1) : T_dim;
    const int preload_cs = ((end[0] - start[0]) >= 80) && (NT <= 40);
    if (preload_cs) {
#pragma loop_unroll(1)
        for (int ti = 0; ti < NT; ++ti) {
            int5 csc0 = {ti << 7, 0, 0, 0, 0};
            int5 csc1 = {(ti << 7) + 64, 0, 0, 0, 0};
            hc_cs_vlm[(ti << 1) + 0] = v_f32_ld_tnsr_b(csc0, c_scale);
            hc_cs_vlm[(ti << 1) + 1] = v_f32_ld_tnsr_b(csc1, c_scale);
        }
    }
    int cached_t = -1;
    int cached_deinter_key = -1;
    float cached_sx = 1.0f;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;

    int t = start[0] / NT;
    int tile = start[0] - t * NT;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int d0 = tile << 7;

        if (t != cached_t) {
            cached_t = t;
            int5 sxc = {0, t, 0, 0, 0};
            cached_sx = s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
            int5 pc0 = {0, t, 0, 0, 0}, pc1 = {1, t, 0, 0, 0}, pc2 = {2, t, 0, 0, 0}, pc3 = {3, t, 0, 0, 0};
            p0 = s_f32_ld_g((__global__ float*)gen_addr(pc0, post));
            p1 = s_f32_ld_g((__global__ float*)gen_addr(pc1, post));
            p2 = s_f32_ld_g((__global__ float*)gen_addr(pc2, post));
            p3 = s_f32_ld_g((__global__ float*)gen_addr(pc3, post));
            if (comb_tr) {
#pragma loop_unroll(4)
                for (int k = 0; k < 16; ++k) {
                    int5 cc = {t, k, 0, 0, 0};
                    hc_pf8_c_loc[k] = s_f32_ld_g((__global__ float*)gen_addr(cc, comb));
                }
            } else {
#pragma loop_unroll(4)
                for (int k = 0; k < 16; ++k) {
                    int5 cc = {k, t, 0, 0, 0};
                    hc_pf8_c_loc[k] = s_f32_ld_g((__global__ float*)gen_addr(cc, comb));
                }
            }
        }

        const float64 sx = (float64)cached_sx;
        int5 sc = {d0, t, 0, 0, 0};
        float64_pair_t x;
        if (scale_aux) {
            // Issue aux_out Hi+Lo loads upfront alongside sub_out loads!
            const bfloat128 ba_hi = v_bf16_ld_tnsr_b(sc, aux_out, SW_L0CS);
            bfloat128 ba_lo = (bfloat128)0;
            if (use_hilo) {
                int5 alc = {d0, T + t, 0, 0, 0};
                ba_lo = v_bf16_ld_tnsr_b(alc, aux_out, SW_L0CS);
            }
            if (f32_sub) {
                int5 sc1 = {d0 + 64, t, 0, 0, 0};
                x.v1 = v_f32_ld_tnsr_b(sc, sub_out, SW_L0CS);
                x.v2 = v_f32_ld_tnsr_b(sc1, sub_out, SW_L0CS);
                if (deinter_sub) {
                    x = g2m_nat_to_eo(x.v1, x.v2);
                }
            } else if (deinter_sub) {
                // Share 256-col pair across adjacent even/odd tiles via 2-vector VLM cache (2x fewer loads & converts!)
                const int pair_key = (t << 6) | (tile >> 1);
                float64 lo, hi;
                if ((tile & 1) == 0) {
                    int5 sc0 = {d0, t, 0, 0, 0};
                    int5 sc1 = {d0 + 128, t, 0, 0, 0};
                    const bfloat128 ba = v_bf16_ld_tnsr_b(sc0, sub_out, SW_L0CS);
                    const bfloat128 bb = v_bf16_ld_tnsr_b(sc1, sub_out, SW_L0CS);
                    const float64_pair_t pa = v_convert_bf16_to_f32_all_b(ba);
                    const float64_pair_t pb = v_convert_bf16_to_f32_all_b(bb);
                    lo = pa.v1;
                    hi = pb.v1;
                    hc_deinter_vlm[0] = pa.v2;
                    hc_deinter_vlm[1] = pb.v2;
                    cached_deinter_key = pair_key;
                } else if (cached_deinter_key == pair_key) {
                    lo = hc_deinter_vlm[0];
                    hi = hc_deinter_vlm[1];
                } else {
                    const int base = d0 & ~255;
                    int5 sc0 = {base, t, 0, 0, 0};
                    int5 sc1 = {base + 128, t, 0, 0, 0};
                    const bfloat128 ba = v_bf16_ld_tnsr_b(sc0, sub_out, SW_L0CS);
                    const bfloat128 bb = v_bf16_ld_tnsr_b(sc1, sub_out, SW_L0CS);
                    const float64_pair_t pa = v_convert_bf16_to_f32_all_b(ba);
                    const float64_pair_t pb = v_convert_bf16_to_f32_all_b(bb);
                    lo = pa.v2;
                    hi = pb.v2;
                }
                x = v_convert_bf16_to_f32_all_b(g2m_f32_pair_to_bf16_fast(lo, hi));
            } else {
                x = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, sub_out, SW_L0CS));
            }
            float64 fc0, fc1;
            if (preload_cs) {
                fc0 = hc_cs_vlm[(tile << 1) + 0];
                fc1 = hc_cs_vlm[(tile << 1) + 1];
            } else {
                int5 csc0 = {d0, 0, 0, 0, 0};
                int5 csc1 = {d0 + 64, 0, 0, 0, 0};
                fc0 = v_f32_ld_tnsr_b(csc0, c_scale);
                fc1 = v_f32_ld_tnsr_b(csc1, c_scale);
            }
            float64_pair_t a = v_convert_bf16_to_f32_all_b(ba_hi);
            if (use_hilo) {
                const float64_pair_t al = v_convert_bf16_to_f32_all_b(ba_lo);
                a.v1 = v_f32_mac_b(al.v1, 0.0625f, a.v1);
                a.v2 = v_f32_mac_b(al.v2, 0.0625f, a.v2);
            }
            a.v1 = a.v1 * (fc0 * sx);
            a.v2 = a.v2 * (fc1 * sx);
            x.v1 = x.v1 + a.v1;
            x.v2 = x.v2 + a.v2;
            // Match model.py: ffn_out = (y_moe + s_out).to(bf16) before hc_post
            x = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(x));
        } else {
            const bfloat128 bx_hi = v_bf16_ld_tnsr_b(sc, sub_out, SW_L0CS);
            bfloat128 bx_lo = (bfloat128)0;
            if (use_hilo) {
                int5 slc = {d0, T + t, 0, 0, 0};
                bx_lo = v_bf16_ld_tnsr_b(slc, sub_out, SW_L0CS);
            }
            float64 fc0, fc1;
            if (preload_cs) {
                fc0 = hc_cs_vlm[(tile << 1) + 0];
                fc1 = hc_cs_vlm[(tile << 1) + 1];
            } else {
                int5 csc0 = {d0, 0, 0, 0, 0};
                int5 csc1 = {d0 + 64, 0, 0, 0, 0};
                fc0 = v_f32_ld_tnsr_b(csc0, c_scale);
                fc1 = v_f32_ld_tnsr_b(csc1, c_scale);
            }
            x = v_convert_bf16_to_f32_all_b(bx_hi);
            if (use_hilo) {
                const float64_pair_t xl = v_convert_bf16_to_f32_all_b(bx_lo);
                x.v1 = v_f32_mac_b(xl.v1, 0.0625f, x.v1);
                x.v2 = v_f32_mac_b(xl.v2, 0.0625f, x.v2);
            }
            x.v1 = x.v1 * (fc0 * sx);
            x.v2 = x.v2 * (fc1 * sx);
            if (aux) {
                const float64_pair_t a = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(sc, aux_out, SW_L0CS));
                x.v1 = x.v1 + a.v1;
                x.v2 = x.v2 + a.v2;
            }
        }

        int5 rc0 = {d0, 0, t, 0, 0};
        int5 rc1 = {d0, 1, t, 0, 0};
        int5 rc2 = {d0, 2, t, 0, 0};
        int5 rc3 = {d0, 3, t, 0, 0};
        const bfloat128 br0 = v_bf16_ld_tnsr_b(rc0, residual, SW_L0CS);
        const bfloat128 br1 = v_bf16_ld_tnsr_b(rc1, residual, SW_L0CS);
        const bfloat128 br2 = v_bf16_ld_tnsr_b(rc2, residual, SW_L0CS);
        const bfloat128 br3 = v_bf16_ld_tnsr_b(rc3, residual, SW_L0CS);
        // 4-stream lockstep FMA (convert r0..r3 on demand -> 0 VLM spills, 100% bit-exact!)
        float64 y0e = x.v1 * p0, y1e = x.v1 * p1, y2e = x.v1 * p2, y3e = x.v1 * p3;
        float64 y0o = x.v2 * p0, y1o = x.v2 * p1, y2o = x.v2 * p2, y3o = x.v2 * p3;
        const float64_pair_t r0 = v_convert_bf16_to_f32_all_b(br0);
        y0e = v_f32_mac_b(r0.v1, hc_pf8_c_loc[0], y0e);  y0o = v_f32_mac_b(r0.v2, hc_pf8_c_loc[0], y0o);
        y1e = v_f32_mac_b(r0.v1, hc_pf8_c_loc[1], y1e);  y1o = v_f32_mac_b(r0.v2, hc_pf8_c_loc[1], y1o);
        y2e = v_f32_mac_b(r0.v1, hc_pf8_c_loc[2], y2e);  y2o = v_f32_mac_b(r0.v2, hc_pf8_c_loc[2], y2o);
        y3e = v_f32_mac_b(r0.v1, hc_pf8_c_loc[3], y3e);  y3o = v_f32_mac_b(r0.v2, hc_pf8_c_loc[3], y3o);
        const float64_pair_t r1 = v_convert_bf16_to_f32_all_b(br1);
        y0e = v_f32_mac_b(r1.v1, hc_pf8_c_loc[4], y0e);  y0o = v_f32_mac_b(r1.v2, hc_pf8_c_loc[4], y0o);
        y1e = v_f32_mac_b(r1.v1, hc_pf8_c_loc[5], y1e);  y1o = v_f32_mac_b(r1.v2, hc_pf8_c_loc[5], y1o);
        y2e = v_f32_mac_b(r1.v1, hc_pf8_c_loc[6], y2e);  y2o = v_f32_mac_b(r1.v2, hc_pf8_c_loc[6], y2o);
        y3e = v_f32_mac_b(r1.v1, hc_pf8_c_loc[7], y3e);  y3o = v_f32_mac_b(r1.v2, hc_pf8_c_loc[7], y3o);
        const float64_pair_t r2 = v_convert_bf16_to_f32_all_b(br2);
        y0e = v_f32_mac_b(r2.v1, hc_pf8_c_loc[8], y0e);  y0o = v_f32_mac_b(r2.v2, hc_pf8_c_loc[8], y0o);
        y1e = v_f32_mac_b(r2.v1, hc_pf8_c_loc[9], y1e);  y1o = v_f32_mac_b(r2.v2, hc_pf8_c_loc[9], y1o);
        y2e = v_f32_mac_b(r2.v1, hc_pf8_c_loc[10], y2e); y2o = v_f32_mac_b(r2.v2, hc_pf8_c_loc[10], y2o);
        y3e = v_f32_mac_b(r2.v1, hc_pf8_c_loc[11], y3e); y3o = v_f32_mac_b(r2.v2, hc_pf8_c_loc[11], y3o);
        const float64_pair_t r3 = v_convert_bf16_to_f32_all_b(br3);
        y0e = v_f32_mac_b(r3.v1, hc_pf8_c_loc[12], y0e); y0o = v_f32_mac_b(r3.v2, hc_pf8_c_loc[12], y0o);
        y1e = v_f32_mac_b(r3.v1, hc_pf8_c_loc[13], y1e); y1o = v_f32_mac_b(r3.v2, hc_pf8_c_loc[13], y1o);
        y2e = v_f32_mac_b(r3.v1, hc_pf8_c_loc[14], y2e); y2o = v_f32_mac_b(r3.v2, hc_pf8_c_loc[14], y2o);
        y3e = v_f32_mac_b(r3.v1, hc_pf8_c_loc[15], y3e); y3o = v_f32_mac_b(r3.v2, hc_pf8_c_loc[15], y3o);
        v_bf16_st_tnsr(rc0, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){y0e, y0o}));
        v_bf16_st_tnsr(rc1, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){y1e, y1o}));
        v_bf16_st_tnsr(rc2, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){y2e, y2o}));
        v_bf16_st_tnsr(rc3, h_out, v_convert_f32_to_bf16_all_b((float64_pair_t){y3e, y3o}));

        if (++tile == NT) { tile = 0; ++t; }
    }
}
