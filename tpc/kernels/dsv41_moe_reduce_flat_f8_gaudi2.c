// DSV4.1f 24-TPC Rescaled F32 Reduce + 256-Col De-Interleave for Paged Flat-Row FP8_143 MoE Down Output!
// Exact 1-pass F32 accumulation reading 2D flat y_w2_flat [H, W2_ROWS] + exp_as_flat [64, MAX_ROWS] via tok_em flat row r!
//
// Tensors (TPC dim 0 fastest):
//   y_w2_flat   bf16 [H, W2_ROWS]       (H = 5120, 256-col interleaved; row r or 2*r/2*r+1)
//   c_scale_w2  bf16 [H, E_all]         (exact matching 256-col interleave)
//   exp_as_flat f32  [64, MAX_ROWS]     (per-row PoT/HiLo scale from dsv41_moe_swiglu_flat_f8)
//   idx_local   i32  [J, TG]            (local expert id e, or -1)
//   tok_em      i32  [64, J, TG]        (lane 0 = flat row r, or -1)
//   y_out       bf16/f32 [H, TG]        (natural order [0..H-1] or 256-col interleaved when keep_inter=1)
//   exp_meta    i32  [1024]             ([256] = l * e_loc)
// Index space: [TG << g_shift]. Params: g_shift (bits 0..7=sh, bit 8=accum, bit 9=hilo, bit 10=f32_out, bit 11=keep_inter), e_base (<0 -> exp_meta[256]).
#include "g2m_math_gaudi2.h"

__local__ int e_act[6];
__local__ int r_act[6];
__local__ float as_act[6];
__local__ int tmp_je[6];
__local__ int tmp_jj[6];
__local__ int tmp_rr[6];

void main(tensor y_w2_flat, tensor c_scale_w2, tensor exp_as_flat, tensor idx_local, tensor tok_em, tensor y_out,
          tensor exp_meta, int g_shift, int e_base)
{
    int eb = e_base;
    if (eb < 0) {
        int5 ebc = {256, 0, 0, 0, 0};
        eb = s_i32_ld_g((__global__ int*)gen_addr(ebc, exp_meta));
    }
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(y_out, 0) >> 8;  // 20
    const int JJ = get_dim_size(idx_local, 0);   // 6
    const int keep_inter = (g_shift >> 11) & 1;
    const int f32_out = (g_shift >> 10) & 1;
    const int hilo = (g_shift >> 9) & 1;
    const int accum = (g_shift >> 8) & 1;
    const int gs_raw = g_shift & 0xff;
    const int g_sh = (gs_raw > 0) ? gs_raw : 0;
    const int n_gsl = 1 << g_sh;
    const int g_mask = n_gsl - 1;
    const int g_blk = (NG + n_gsl - 1) >> g_sh;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp >> g_sh;
        const int sl = pp & g_mask;
        const int g_beg = sl * g_blk;
        const int g_end_raw = g_beg + g_blk;
        const int g_end = (g_end_raw < NG) ? g_end_raw : NG;
        if (g_beg >= g_end) continue;

        int n_act = 0;

        if (JJ == 6) {
            // 3 parallel HBM latency phases (6x idx_local -> valid tok_em -> valid exp_as_flat) instead of 18 serial dependent loads!
            int5 ic0 = {0, t, 0, 0, 0}, ic1 = {1, t, 0, 0, 0}, ic2 = {2, t, 0, 0, 0};
            int5 ic3 = {3, t, 0, 0, 0}, ic4 = {4, t, 0, 0, 0}, ic5 = {5, t, 0, 0, 0};
            const int e0 = s_i32_ld_g((__global__ int*)gen_addr(ic0, idx_local));
            const int e1 = s_i32_ld_g((__global__ int*)gen_addr(ic1, idx_local));
            const int e2 = s_i32_ld_g((__global__ int*)gen_addr(ic2, idx_local));
            const int e3 = s_i32_ld_g((__global__ int*)gen_addr(ic3, idx_local));
            const int e4 = s_i32_ld_g((__global__ int*)gen_addr(ic4, idx_local));
            const int e5 = s_i32_ld_g((__global__ int*)gen_addr(ic5, idx_local));
            int nv = 0;
            if (e0 >= 0) { tmp_je[nv] = e0; tmp_jj[nv++] = 0; }
            if (e1 >= 0) { tmp_je[nv] = e1; tmp_jj[nv++] = 1; }
            if (e2 >= 0) { tmp_je[nv] = e2; tmp_jj[nv++] = 2; }
            if (e3 >= 0) { tmp_je[nv] = e3; tmp_jj[nv++] = 3; }
            if (e4 >= 0) { tmp_je[nv] = e4; tmp_jj[nv++] = 4; }
            if (e5 >= 0) { tmp_je[nv] = e5; tmp_jj[nv++] = 5; }
            if (nv > 0) { int5 c = {0, tmp_jj[0], t, 0, 0}; tmp_rr[0] = s_i32_ld_g((__global__ int*)gen_addr(c, tok_em)); }
            if (nv > 1) { int5 c = {0, tmp_jj[1], t, 0, 0}; tmp_rr[1] = s_i32_ld_g((__global__ int*)gen_addr(c, tok_em)); }
            if (nv > 2) { int5 c = {0, tmp_jj[2], t, 0, 0}; tmp_rr[2] = s_i32_ld_g((__global__ int*)gen_addr(c, tok_em)); }
            if (nv > 3) { int5 c = {0, tmp_jj[3], t, 0, 0}; tmp_rr[3] = s_i32_ld_g((__global__ int*)gen_addr(c, tok_em)); }
            if (nv > 4) { int5 c = {0, tmp_jj[4], t, 0, 0}; tmp_rr[4] = s_i32_ld_g((__global__ int*)gen_addr(c, tok_em)); }
            if (nv > 5) { int5 c = {0, tmp_jj[5], t, 0, 0}; tmp_rr[5] = s_i32_ld_g((__global__ int*)gen_addr(c, tok_em)); }
            for (int k = 0; k < nv; ++k) {
                if (tmp_rr[k] >= 0) { e_act[n_act] = tmp_je[k]; r_act[n_act++] = tmp_rr[k]; }
            }
            if (n_act > 0) { int5 c = {0, r_act[0], 0, 0, 0}; as_act[0] = s_f32_ld_g((__global__ float*)gen_addr(c, exp_as_flat)); }
            if (n_act > 1) { int5 c = {0, r_act[1], 0, 0, 0}; as_act[1] = s_f32_ld_g((__global__ float*)gen_addr(c, exp_as_flat)); }
            if (n_act > 2) { int5 c = {0, r_act[2], 0, 0, 0}; as_act[2] = s_f32_ld_g((__global__ float*)gen_addr(c, exp_as_flat)); }
            if (n_act > 3) { int5 c = {0, r_act[3], 0, 0, 0}; as_act[3] = s_f32_ld_g((__global__ float*)gen_addr(c, exp_as_flat)); }
            if (n_act > 4) { int5 c = {0, r_act[4], 0, 0, 0}; as_act[4] = s_f32_ld_g((__global__ float*)gen_addr(c, exp_as_flat)); }
            if (n_act > 5) { int5 c = {0, r_act[5], 0, 0, 0}; as_act[5] = s_f32_ld_g((__global__ float*)gen_addr(c, exp_as_flat)); }
        } else {
            for (int j = 0; j < JJ; ++j) {
                int5 ic = {j, t, 0, 0, 0};
                const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
                if (e < 0) continue;
                int5 tmc = {0, j, t, 0, 0};
                const int r = s_i32_ld_g((__global__ int*)gen_addr(tmc, tok_em));
                if (r < 0) continue;
                int5 asc = {0, r, 0, 0, 0};
                e_act[n_act] = e;
                r_act[n_act] = r;
                as_act[n_act] = s_f32_ld_g((__global__ float*)gen_addr(asc, exp_as_flat));
                ++n_act;
            }
        }

#define G2M_RED_STORE_256(SA0, SA1, SB0, SB1) do { \
        if (f32_out) { \
            float64_pair_t out0_; out0_.v1 = (SA0); out0_.v2 = (SA1); \
            float64_pair_t out1_; out1_.v1 = (SB0); out1_.v2 = (SB1); \
            if (!keep_inter) { \
                out0_ = g2m_nat_to_eo((SA0), (SA1)); \
                out1_ = g2m_nat_to_eo((SB0), (SB1)); \
            } \
            if (accum) { \
                oc[0] = n0;       out0_.v1 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
                oc[0] = n0 + 64;  out0_.v2 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
                oc[0] = n0 + 128; out1_.v1 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
                oc[0] = n0 + 192; out1_.v2 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
            } \
            oc[0] = n0;       v_f32_st_tnsr(oc, y_out, out0_.v1); \
            oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, out0_.v2); \
            oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, out1_.v1); \
            oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, out1_.v2); \
        } else if (keep_inter || accum) { \
            float64_pair_t out0_, out1_; \
            if (keep_inter) { \
                out0_.v1 = (SA0); out0_.v2 = (SB0); \
                out1_.v1 = (SA1); out1_.v2 = (SB1); \
            } else { \
                out0_ = g2m_nat_to_eo((SA0), (SA1)); \
                out1_ = g2m_nat_to_eo((SB0), (SB1)); \
            } \
            if (accum) { \
                oc[0] = n0; \
                const float64_pair_t p0_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS)); \
                oc[0] = n0 + 128; \
                const float64_pair_t p1_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS)); \
                out0_.v1 += p0_.v1; out0_.v2 += p0_.v2; \
                out1_.v1 += p1_.v1; out1_.v2 += p1_.v2; \
            } \
            oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(out0_)); \
            oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(out1_)); \
        } else { \
            oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast((SA0), (SA1))); \
            oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast((SB0), (SB1))); \
        } \
    } while (0)

        if (n_act == 0) {
            if (accum) continue;
            int5 oc = {0, t, 0, 0, 0};
            if (f32_out) {
                const float64 zf = (float64)0.0f;
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    oc[0] = n0;       v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, zf);
                    oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, zf);
                }
            } else {
                const bfloat128 z = (bfloat128)0;
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, z);
                    oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, z);
                }
            }
        } else if (hilo && keep_inter && !accum && !f32_out) {
            // Fast 1Cat Hi+Lo delayed-deinterleave path: FMA + interleaved VPU + 2-tile HBM MLP (0 VLM/SLM spills!).
            const float lo_s = 0.0625f;
            int5 oc = {0, t, 0, 0, 0};
            const int t_beg = g_beg << 1;
            const int t_end = g_end << 1;
            if (n_act == 1) {
                const int ge0 = eb + e_act[0];
                const float as0 = as_act[0];
                int5 ych = {0, r_act[0] << 1, 0, 0, 0};
                int5 ycl = {0, (r_act[0] << 1) + 1, 0, 0, 0};
                int5 cc  = {0, ge0, 0, 0, 0};
                int ti = t_beg;
#pragma loop_unroll(1)
                for (; ti + 2 <= t_end; ti += 2) {
                    const int d0 = ti << 7;
                    ych[0] = d0; ycl[0] = d0; cc[0] = d0;
                    const bfloat128 yh0 = v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS);
                    const bfloat128 yl0 = v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS);
                    const bfloat128 sc0 = v_bf16_ld_tnsr_b(cc,  c_scale_w2);
                    ych[0] = d0 + 128; ycl[0] = d0 + 128; cc[0] = d0 + 128;
                    const bfloat128 yh1 = v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS);
                    const bfloat128 yl1 = v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS);
                    const bfloat128 sc1 = v_bf16_ld_tnsr_b(cc,  c_scale_w2);
                    const float64_pair_t fh0 = v_convert_bf16_to_f32_all_b(yh0);
                    const float64_pair_t fl0 = v_convert_bf16_to_f32_all_b(yl0);
                    const float64_pair_t s0  = v_convert_bf16_to_f32_all_b(sc0);
                    const float64_pair_t fh1 = v_convert_bf16_to_f32_all_b(yh1);
                    const float64_pair_t fl1 = v_convert_bf16_to_f32_all_b(yl1);
                    const float64_pair_t s1  = v_convert_bf16_to_f32_all_b(sc1);
                    const float64 v0e = v_f32_mac_b(fl0.v1, lo_s, fh0.v1);
                    const float64 v0o = v_f32_mac_b(fl0.v2, lo_s, fh0.v2);
                    const float64 v1e = v_f32_mac_b(fl1.v1, lo_s, fh1.v1);
                    const float64 v1o = v_f32_mac_b(fl1.v2, lo_s, fh1.v2);
                    const float64 k0e = s0.v1 * as0;
                    const float64 k0o = s0.v2 * as0;
                    const float64 k1e = s1.v1 * as0;
                    const float64 k1o = s1.v2 * as0;
                    float64_pair_t o0 = {v0e * k0e, v0o * k0o};
                    float64_pair_t o1 = {v1e * k1e, v1o * k1o};
                    oc[0] = d0;       v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o0));
                    oc[0] = d0 + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o1));
                }
                for (; ti < t_end; ++ti) {
                    const int d0 = ti << 7;
                    ych[0] = d0; ycl[0] = d0; cc[0] = d0;
                    const float64_pair_t fh = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS));
                    const float64_pair_t fl = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS));
                    const float64_pair_t s  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc,  c_scale_w2));
                    float64_pair_t o = {v_f32_mac_b(fl.v1, lo_s, fh.v1) * (s.v1 * as0),
                                        v_f32_mac_b(fl.v2, lo_s, fh.v2) * (s.v2 * as0)};
                    oc[0] = d0; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o));
                }
            } else if (n_act == 2) {
                const int ge0 = eb + e_act[0], ge1 = eb + e_act[1];
                const float as0 = as_act[0], as1 = as_act[1];
                int5 ych0 = {0, r_act[0] << 1, 0, 0, 0}, ycl0 = {0, (r_act[0] << 1) + 1, 0, 0, 0}, cc0 = {0, ge0, 0, 0, 0};
                int5 ych1 = {0, r_act[1] << 1, 0, 0, 0}, ycl1 = {0, (r_act[1] << 1) + 1, 0, 0, 0}, cc1 = {0, ge1, 0, 0, 0};
                int ti = t_beg;
#pragma loop_unroll(1)
                for (; ti + 2 <= t_end; ti += 2) {
                    const int d0 = ti << 7;
                    ych0[0] = d0;       ycl0[0] = d0;       cc0[0] = d0;
                    ych1[0] = d0;       ycl1[0] = d0;       cc1[0] = d0;
                    const bfloat128 yh0a = v_bf16_ld_tnsr_b(ych0, y_w2_flat, SW_L0CS);
                    const bfloat128 yl0a = v_bf16_ld_tnsr_b(ycl0, y_w2_flat, SW_L0CS);
                    const bfloat128 sc0a = v_bf16_ld_tnsr_b(cc0,  c_scale_w2);
                    const bfloat128 yh1a = v_bf16_ld_tnsr_b(ych1, y_w2_flat, SW_L0CS);
                    const bfloat128 yl1a = v_bf16_ld_tnsr_b(ycl1, y_w2_flat, SW_L0CS);
                    const bfloat128 sc1a = v_bf16_ld_tnsr_b(cc1,  c_scale_w2);
                    ych0[0] = d0 + 128; ycl0[0] = d0 + 128; cc0[0] = d0 + 128;
                    ych1[0] = d0 + 128; ycl1[0] = d0 + 128; cc1[0] = d0 + 128;
                    const bfloat128 yh0b = v_bf16_ld_tnsr_b(ych0, y_w2_flat, SW_L0CS);
                    const bfloat128 yl0b = v_bf16_ld_tnsr_b(ycl0, y_w2_flat, SW_L0CS);
                    const bfloat128 sc0b = v_bf16_ld_tnsr_b(cc0,  c_scale_w2);
                    const bfloat128 yh1b = v_bf16_ld_tnsr_b(ych1, y_w2_flat, SW_L0CS);
                    const bfloat128 yl1b = v_bf16_ld_tnsr_b(ycl1, y_w2_flat, SW_L0CS);
                    const bfloat128 sc1b = v_bf16_ld_tnsr_b(cc1,  c_scale_w2);
                    {
                        const float64_pair_t fh0 = v_convert_bf16_to_f32_all_b(yh0a);
                        const float64_pair_t fl0 = v_convert_bf16_to_f32_all_b(yl0a);
                        const float64_pair_t s0  = v_convert_bf16_to_f32_all_b(sc0a);
                        const float64_pair_t fh1 = v_convert_bf16_to_f32_all_b(yh1a);
                        const float64_pair_t fl1 = v_convert_bf16_to_f32_all_b(yl1a);
                        const float64_pair_t s1  = v_convert_bf16_to_f32_all_b(sc1a);
                        const float64 ae0 = v_f32_mac_b(fl0.v1, lo_s, fh0.v1) * (s0.v1 * as0);
                        const float64 ao0 = v_f32_mac_b(fl0.v2, lo_s, fh0.v2) * (s0.v2 * as0);
                        float64_pair_t o = {v_f32_mac_b(v_f32_mac_b(fl1.v1, lo_s, fh1.v1), s1.v1 * as1, ae0),
                                            v_f32_mac_b(v_f32_mac_b(fl1.v2, lo_s, fh1.v2), s1.v2 * as1, ao0)};
                        oc[0] = d0; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o));
                    }
                    {
                        const float64_pair_t fh0 = v_convert_bf16_to_f32_all_b(yh0b);
                        const float64_pair_t fl0 = v_convert_bf16_to_f32_all_b(yl0b);
                        const float64_pair_t s0  = v_convert_bf16_to_f32_all_b(sc0b);
                        const float64_pair_t fh1 = v_convert_bf16_to_f32_all_b(yh1b);
                        const float64_pair_t fl1 = v_convert_bf16_to_f32_all_b(yl1b);
                        const float64_pair_t s1  = v_convert_bf16_to_f32_all_b(sc1b);
                        const float64 ae0 = v_f32_mac_b(fl0.v1, lo_s, fh0.v1) * (s0.v1 * as0);
                        const float64 ao0 = v_f32_mac_b(fl0.v2, lo_s, fh0.v2) * (s0.v2 * as0);
                        float64_pair_t o = {v_f32_mac_b(v_f32_mac_b(fl1.v1, lo_s, fh1.v1), s1.v1 * as1, ae0),
                                            v_f32_mac_b(v_f32_mac_b(fl1.v2, lo_s, fh1.v2), s1.v2 * as1, ao0)};
                        oc[0] = d0 + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o));
                    }
                }
                for (; ti < t_end; ++ti) {
                    const int d0 = ti << 7;
                    ych0[0] = d0; ycl0[0] = d0; cc0[0] = d0;
                    ych1[0] = d0; ycl1[0] = d0; cc1[0] = d0;
                    const float64_pair_t fh0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych0, y_w2_flat, SW_L0CS));
                    const float64_pair_t fl0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl0, y_w2_flat, SW_L0CS));
                    const float64_pair_t s0  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc0,  c_scale_w2));
                    const float64_pair_t fh1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych1, y_w2_flat, SW_L0CS));
                    const float64_pair_t fl1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl1, y_w2_flat, SW_L0CS));
                    const float64_pair_t s1  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc1,  c_scale_w2));
                    const float64 ae0 = v_f32_mac_b(fl0.v1, lo_s, fh0.v1) * (s0.v1 * as0);
                    const float64 ao0 = v_f32_mac_b(fl0.v2, lo_s, fh0.v2) * (s0.v2 * as0);
                    float64_pair_t o = {v_f32_mac_b(v_f32_mac_b(fl1.v1, lo_s, fh1.v1), s1.v1 * as1, ae0),
                                        v_f32_mac_b(v_f32_mac_b(fl1.v2, lo_s, fh1.v2), s1.v2 * as1, ao0)};
                    oc[0] = d0; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o));
                }
            } else {
                int ti = t_beg;
#pragma loop_unroll(1)
                for (; ti + 2 <= t_end; ti += 2) {
                    const int d0 = ti << 7;
                    float64 a0e = 0.0f, a0o = 0.0f, a1e = 0.0f, a1o = 0.0f;
                    for (int a = 0; a < n_act; ++a) {
                        const float asa = as_act[a];
                        int5 ych = {d0, r_act[a] << 1, 0, 0, 0};
                        int5 ycl = {d0, (r_act[a] << 1) + 1, 0, 0, 0};
                        int5 cc  = {d0, eb + e_act[a], 0, 0, 0};
                        const bfloat128 yh0 = v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS);
                        const bfloat128 yl0 = v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS);
                        const bfloat128 sc0 = v_bf16_ld_tnsr_b(cc,  c_scale_w2);
                        ych[0] = d0 + 128; ycl[0] = d0 + 128; cc[0] = d0 + 128;
                        const bfloat128 yh1 = v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS);
                        const bfloat128 yl1 = v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS);
                        const bfloat128 sc1 = v_bf16_ld_tnsr_b(cc,  c_scale_w2);
                        {
                            const float64_pair_t fh = v_convert_bf16_to_f32_all_b(yh0);
                            const float64_pair_t fl = v_convert_bf16_to_f32_all_b(yl0);
                            const float64_pair_t s  = v_convert_bf16_to_f32_all_b(sc0);
                            a0e = v_f32_mac_b(v_f32_mac_b(fl.v1, lo_s, fh.v1), s.v1 * asa, a0e);
                            a0o = v_f32_mac_b(v_f32_mac_b(fl.v2, lo_s, fh.v2), s.v2 * asa, a0o);
                        }
                        {
                            const float64_pair_t fh = v_convert_bf16_to_f32_all_b(yh1);
                            const float64_pair_t fl = v_convert_bf16_to_f32_all_b(yl1);
                            const float64_pair_t s  = v_convert_bf16_to_f32_all_b(sc1);
                            a1e = v_f32_mac_b(v_f32_mac_b(fl.v1, lo_s, fh.v1), s.v1 * asa, a1e);
                            a1o = v_f32_mac_b(v_f32_mac_b(fl.v2, lo_s, fh.v2), s.v2 * asa, a1o);
                        }
                    }
                    float64_pair_t o0 = {a0e, a0o}, o1 = {a1e, a1o};
                    oc[0] = d0;       v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o0));
                    oc[0] = d0 + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o1));
                }
                for (; ti < t_end; ++ti) {
                    const int d0 = ti << 7;
                    float64 ae = 0.0f, ao = 0.0f;
                    for (int a = 0; a < n_act; ++a) {
                        const float asa = as_act[a];
                        int5 ych = {d0, r_act[a] << 1, 0, 0, 0};
                        int5 ycl = {d0, (r_act[a] << 1) + 1, 0, 0, 0};
                        int5 cc  = {d0, eb + e_act[a], 0, 0, 0};
                        const float64_pair_t fh = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS));
                        const float64_pair_t fl = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS));
                        const float64_pair_t s  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc,  c_scale_w2));
                        ae = v_f32_mac_b(v_f32_mac_b(fl.v1, lo_s, fh.v1), s.v1 * asa, ae);
                        ao = v_f32_mac_b(v_f32_mac_b(fl.v2, lo_s, fh.v2), s.v2 * asa, ao);
                    }
                    float64_pair_t o = {ae, ao};
                    oc[0] = d0; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o));
                }
            }
        } else if (hilo && !keep_inter && !f32_out) {
            // Wave W4 C3: Software-pipelined 12-load HBM MLP for natural BF16 Hi+Lo reduce (0-ULP bit-exact, 0 VLM spills!).
            const float64 lo_s = 0.0625f;
            int5 oc = {0, t, 0, 0, 0};
#define C3_STORE_BF16(N0, SA0, SA1, SB0, SB1) do { \
                if (accum) { \
                    oc[0] = (N0);       const bfloat128 yp0_ = v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS); \
                    oc[0] = (N0) + 128; const bfloat128 yp1_ = v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS); \
                    float64_pair_t out0_ = g2m_nat_to_eo((SA0), (SA1)); \
                    float64_pair_t out1_ = g2m_nat_to_eo((SB0), (SB1)); \
                    const float64_pair_t p0_ = v_convert_bf16_to_f32_all_b(yp0_); \
                    const float64_pair_t p1_ = v_convert_bf16_to_f32_all_b(yp1_); \
                    out0_.v1 += p0_.v1; out0_.v2 += p0_.v2; \
                    out1_.v1 += p1_.v1; out1_.v2 += p1_.v2; \
                    oc[0] = (N0);       v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(out0_)); \
                    oc[0] = (N0) + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(out1_)); \
                } else { \
                    oc[0] = (N0);       v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast((SA0), (SA1))); \
                    oc[0] = (N0) + 128; v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast((SB0), (SB1))); \
                } \
            } while (0)

            if (n_act == 1) {
                const int ge0 = eb + e_act[0];
                const float64 as0 = (float64)as_act[0];
                int5 ych = {g_beg << 8, r_act[0] << 1, 0, 0, 0};
                int5 ycl = {g_beg << 8, (r_act[0] << 1) + 1, 0, 0, 0};
                int5 cc  = {g_beg << 8, ge0, 0, 0, 0};
                bfloat128 yh0 = v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS);
                bfloat128 yl0 = v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS);
                bfloat128 sc0 = v_bf16_ld_tnsr_b(cc,  c_scale_w2);
                ych[0] = (g_beg << 8) + 128; ycl[0] = (g_beg << 8) + 128; cc[0] = (g_beg << 8) + 128;
                bfloat128 yh1 = v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS);
                bfloat128 yl1 = v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS);
                bfloat128 sc1 = v_bf16_ld_tnsr_b(cc,  c_scale_w2);
#pragma loop_unroll(1)
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    bfloat128 nyh0 = yh0, nyl0 = yl0, nsc0 = sc0, nyh1 = yh1, nyl1 = yl1, nsc1 = sc1;
                    if (g + 1 < g_end) {
                        const int nn0 = (g + 1) << 8;
                        ych[0] = nn0;       ycl[0] = nn0;       cc[0] = nn0;
                        nyh0 = v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS);
                        nyl0 = v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS);
                        nsc0 = v_bf16_ld_tnsr_b(cc,  c_scale_w2);
                        ych[0] = nn0 + 128; ycl[0] = nn0 + 128; cc[0] = nn0 + 128;
                        nyh1 = v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS);
                        nyl1 = v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS);
                        nsc1 = v_bf16_ld_tnsr_b(cc,  c_scale_w2);
                    }
                    const float64_pair_t fha = v_convert_bf16_to_f32_all_b(yh0);
                    const float64_pair_t fla = v_convert_bf16_to_f32_all_b(yl0);
                    const float64_pair_t sa  = v_convert_bf16_to_f32_all_b(sc0);
                    const float64 sa0 = (fha.v1 + fla.v1 * lo_s) * sa.v1 * as0;
                    const float64 sb0 = (fha.v2 + fla.v2 * lo_s) * sa.v2 * as0;
                    const float64_pair_t fhb = v_convert_bf16_to_f32_all_b(yh1);
                    const float64_pair_t flb = v_convert_bf16_to_f32_all_b(yl1);
                    const float64_pair_t sb  = v_convert_bf16_to_f32_all_b(sc1);
                    const float64 sa1 = (fhb.v1 + flb.v1 * lo_s) * sb.v1 * as0;
                    const float64 sb1 = (fhb.v2 + flb.v2 * lo_s) * sb.v2 * as0;
                    C3_STORE_BF16(n0, sa0, sa1, sb0, sb1);
                    yh0 = nyh0; yl0 = nyl0; sc0 = nsc0;
                    yh1 = nyh1; yl1 = nyl1; sc1 = nsc1;
                }
            } else if (n_act == 2) {
                const int ge0 = eb + e_act[0], ge1 = eb + e_act[1];
                const float64 as0 = (float64)as_act[0], as1 = (float64)as_act[1];
                int5 ych0 = {0, r_act[0] << 1, 0, 0, 0}, ycl0 = {0, (r_act[0] << 1) + 1, 0, 0, 0}, cc0 = {0, ge0, 0, 0, 0};
                int5 ych1 = {0, r_act[1] << 1, 0, 0, 0}, ycl1 = {0, (r_act[1] << 1) + 1, 0, 0, 0}, cc1 = {0, ge1, 0, 0, 0};
#pragma loop_unroll(1)
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    ych0[0] = n0;       ycl0[0] = n0;       cc0[0] = n0;
                    ych1[0] = n0;       ycl1[0] = n0;       cc1[0] = n0;
                    const bfloat128 yh0a = v_bf16_ld_tnsr_b(ych0, y_w2_flat, SW_L0CS);
                    const bfloat128 yl0a = v_bf16_ld_tnsr_b(ycl0, y_w2_flat, SW_L0CS);
                    const bfloat128 sc0a = v_bf16_ld_tnsr_b(cc0,  c_scale_w2);
                    const bfloat128 yh1a = v_bf16_ld_tnsr_b(ych1, y_w2_flat, SW_L0CS);
                    const bfloat128 yl1a = v_bf16_ld_tnsr_b(ycl1, y_w2_flat, SW_L0CS);
                    const bfloat128 sc1a = v_bf16_ld_tnsr_b(cc1,  c_scale_w2);
                    ych0[0] = n0 + 128; ycl0[0] = n0 + 128; cc0[0] = n0 + 128;
                    ych1[0] = n0 + 128; ycl1[0] = n0 + 128; cc1[0] = n0 + 128;
                    const bfloat128 yh0b = v_bf16_ld_tnsr_b(ych0, y_w2_flat, SW_L0CS);
                    const bfloat128 yl0b = v_bf16_ld_tnsr_b(ycl0, y_w2_flat, SW_L0CS);
                    const bfloat128 sc0b = v_bf16_ld_tnsr_b(cc0,  c_scale_w2);
                    const bfloat128 yh1b = v_bf16_ld_tnsr_b(ych1, y_w2_flat, SW_L0CS);
                    const bfloat128 yl1b = v_bf16_ld_tnsr_b(ycl1, y_w2_flat, SW_L0CS);
                    const bfloat128 sc1b = v_bf16_ld_tnsr_b(cc1,  c_scale_w2);
                    float64 sa0, sb0, sa1, sb1;
                    {
                        const float64_pair_t fh0 = v_convert_bf16_to_f32_all_b(yh0a);
                        const float64_pair_t fl0 = v_convert_bf16_to_f32_all_b(yl0a);
                        const float64_pair_t s0  = v_convert_bf16_to_f32_all_b(sc0a);
                        const float64_pair_t fh1 = v_convert_bf16_to_f32_all_b(yh1a);
                        const float64_pair_t fl1 = v_convert_bf16_to_f32_all_b(yl1a);
                        const float64_pair_t s1  = v_convert_bf16_to_f32_all_b(sc1a);
                        sa0 = (fh0.v1 + fl0.v1 * lo_s) * s0.v1 * as0 + (fh1.v1 + fl1.v1 * lo_s) * s1.v1 * as1;
                        sb0 = (fh0.v2 + fl0.v2 * lo_s) * s0.v2 * as0 + (fh1.v2 + fl1.v2 * lo_s) * s1.v2 * as1;
                    }
                    {
                        const float64_pair_t fh0 = v_convert_bf16_to_f32_all_b(yh0b);
                        const float64_pair_t fl0 = v_convert_bf16_to_f32_all_b(yl0b);
                        const float64_pair_t s0  = v_convert_bf16_to_f32_all_b(sc0b);
                        const float64_pair_t fh1 = v_convert_bf16_to_f32_all_b(yh1b);
                        const float64_pair_t fl1 = v_convert_bf16_to_f32_all_b(yl1b);
                        const float64_pair_t s1  = v_convert_bf16_to_f32_all_b(sc1b);
                        sa1 = (fh0.v1 + fl0.v1 * lo_s) * s0.v1 * as0 + (fh1.v1 + fl1.v1 * lo_s) * s1.v1 * as1;
                        sb1 = (fh0.v2 + fl0.v2 * lo_s) * s0.v2 * as0 + (fh1.v2 + fl1.v2 * lo_s) * s1.v2 * as1;
                    }
                    C3_STORE_BF16(n0, sa0, sa1, sb0, sb1);
                }
            } else {
#pragma loop_unroll(1)
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    float64 sa0 = 0.0f, sb0 = 0.0f, sa1 = 0.0f, sb1 = 0.0f;
                    int5 ych = {n0, r_act[0] << 1, 0, 0, 0};
                    int5 ycl = {n0, (r_act[0] << 1) + 1, 0, 0, 0};
                    int5 cc  = {n0, eb + e_act[0], 0, 0, 0};
                    bfloat128 yh0 = v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS);
                    bfloat128 yl0 = v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS);
                    bfloat128 sc0 = v_bf16_ld_tnsr_b(cc,  c_scale_w2);
                    ych[0] = n0 + 128; ycl[0] = n0 + 128; cc[0] = n0 + 128;
                    bfloat128 yh1 = v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS);
                    bfloat128 yl1 = v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS);
                    bfloat128 sc1 = v_bf16_ld_tnsr_b(cc,  c_scale_w2);
#pragma loop_unroll(1)
                    for (int a = 0; a < n_act; ++a) {
                        const float64 asa = (float64)as_act[a];
                        bfloat128 nyh0 = yh0, nyl0 = yl0, nsc0 = sc0, nyh1 = yh1, nyl1 = yl1, nsc1 = sc1;
                        if (a + 1 < n_act) {
                            const int rn = r_act[a + 1] << 1;
                            const int en = eb + e_act[a + 1];
                            int5 nych = {n0, rn, 0, 0, 0};
                            int5 nycl = {n0, rn + 1, 0, 0, 0};
                            int5 ncc  = {n0, en, 0, 0, 0};
                            nyh0 = v_bf16_ld_tnsr_b(nych, y_w2_flat, SW_L0CS);
                            nyl0 = v_bf16_ld_tnsr_b(nycl, y_w2_flat, SW_L0CS);
                            nsc0 = v_bf16_ld_tnsr_b(ncc,  c_scale_w2);
                            nych[0] = n0 + 128; nycl[0] = n0 + 128; ncc[0] = n0 + 128;
                            nyh1 = v_bf16_ld_tnsr_b(nych, y_w2_flat, SW_L0CS);
                            nyl1 = v_bf16_ld_tnsr_b(nycl, y_w2_flat, SW_L0CS);
                            nsc1 = v_bf16_ld_tnsr_b(ncc,  c_scale_w2);
                        }
                        {
                            const float64_pair_t fh = v_convert_bf16_to_f32_all_b(yh0);
                            const float64_pair_t fl = v_convert_bf16_to_f32_all_b(yl0);
                            const float64_pair_t s  = v_convert_bf16_to_f32_all_b(sc0);
                            sa0 += (fh.v1 + fl.v1 * lo_s) * s.v1 * asa;
                            sb0 += (fh.v2 + fl.v2 * lo_s) * s.v2 * asa;
                        }
                        {
                            const float64_pair_t fh = v_convert_bf16_to_f32_all_b(yh1);
                            const float64_pair_t fl = v_convert_bf16_to_f32_all_b(yl1);
                            const float64_pair_t s  = v_convert_bf16_to_f32_all_b(sc1);
                            sa1 += (fh.v1 + fl.v1 * lo_s) * s.v1 * asa;
                            sb1 += (fh.v2 + fl.v2 * lo_s) * s.v2 * asa;
                        }
                        yh0 = nyh0; yl0 = nyl0; sc0 = nsc0;
                        yh1 = nyh1; yl1 = nyl1; sc1 = nsc1;
                    }
                    C3_STORE_BF16(n0, sa0, sa1, sb0, sb1);
                }
            }
#undef C3_STORE_BF16
        } else if (hilo) {
            const float64 lo_s = 0.0625f;
            int5 oc = {0, t, 0, 0, 0};
            if (n_act == 1) {
                const int ge0 = eb + e_act[0];
                const float64 as0 = (float64)as_act[0];
                int5 ych = {0, r_act[0] << 1, 0, 0, 0};
                int5 ycl = {0, (r_act[0] << 1) + 1, 0, 0, 0};
                int5 cc  = {0, ge0, 0, 0, 0};
#pragma loop_unroll(1)
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    ych[0] = n0; ycl[0] = n0; cc[0] = n0;
                    const float64_pair_t fha = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS));
                    const float64_pair_t fla = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS));
                    const float64_pair_t sa  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    const float64 sa0 = (fha.v1 + fla.v1 * lo_s) * sa.v1 * as0;
                    const float64 sb0 = (fha.v2 + fla.v2 * lo_s) * sa.v2 * as0;

                    ych[0] = n0 + 128; ycl[0] = n0 + 128; cc[0] = n0 + 128;
                    const float64_pair_t fhb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS));
                    const float64_pair_t flb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS));
                    const float64_pair_t sb  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    const float64 sa1 = (fhb.v1 + flb.v1 * lo_s) * sb.v1 * as0;
                    const float64 sb1 = (fhb.v2 + flb.v2 * lo_s) * sb.v2 * as0;

                    G2M_RED_STORE_256(sa0, sa1, sb0, sb1);
                }
            } else {
#pragma loop_unroll(1)
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    float64 sa0 = 0.0f, sb0 = 0.0f, sa1 = 0.0f, sb1 = 0.0f;
                    for (int a = 0; a < n_act; ++a) {
                        const float64 asa = (float64)as_act[a];
                        int5 ych = {n0, r_act[a] << 1, 0, 0, 0};
                        int5 ycl = {n0, (r_act[a] << 1) + 1, 0, 0, 0};
                        int5 cc  = {n0, eb + e_act[a], 0, 0, 0};
                        const float64_pair_t fha = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS));
                        const float64_pair_t fla = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS));
                        const float64_pair_t sa  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                        sa0 += (fha.v1 + fla.v1 * lo_s) * sa.v1 * asa;
                        sb0 += (fha.v2 + fla.v2 * lo_s) * sa.v2 * asa;

                        ych[0] = n0 + 128; ycl[0] = n0 + 128; cc[0] = n0 + 128;
                        const float64_pair_t fhb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2_flat, SW_L0CS));
                        const float64_pair_t flb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2_flat, SW_L0CS));
                        const float64_pair_t sb  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                        sa1 += (fhb.v1 + flb.v1 * lo_s) * sb.v1 * asa;
                        sb1 += (fhb.v2 + flb.v2 * lo_s) * sb.v2 * asa;
                    }
                    G2M_RED_STORE_256(sa0, sa1, sb0, sb1);
                }
            }
        } else if (keep_inter && !accum && !f32_out) {
            // Fast 1Cat delayed-deinterleave path: 128-col tiles are independent -> 4x HBM load pipelining, 0 shuffles!
            int5 oc = {0, t, 0, 0, 0};
            const int t_beg = g_beg << 1;
            const int t_end = g_end << 1;
            if (n_act == 1) {
                const int ge0 = eb + e_act[0];
                const float64 as0 = (float64)as_act[0];
                int5 yc = {0, r_act[0], 0, 0, 0};
                int5 cc = {0, ge0, 0, 0, 0};
                int ti = t_beg;
#pragma loop_unroll(1)
                for (; ti + 4 <= t_end; ti += 4) {
                    const int d0 = ti << 7;
                    yc[0] = d0;       cc[0] = d0;       const bfloat128 yb0 = v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS); const bfloat128 sb0 = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                    yc[0] = d0 + 128; cc[0] = d0 + 128; const bfloat128 yb1 = v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS); const bfloat128 sb1 = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                    yc[0] = d0 + 256; cc[0] = d0 + 256; const bfloat128 yb2 = v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS); const bfloat128 sb2 = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                    yc[0] = d0 + 384; cc[0] = d0 + 384; const bfloat128 yb3 = v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS); const bfloat128 sb3 = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                    { const float64_pair_t f = v_convert_bf16_to_f32_all_b(yb0); const float64_pair_t s = v_convert_bf16_to_f32_all_b(sb0); float64_pair_t o = {f.v1 * s.v1 * as0, f.v2 * s.v2 * as0}; oc[0] = d0;       v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o)); }
                    { const float64_pair_t f = v_convert_bf16_to_f32_all_b(yb1); const float64_pair_t s = v_convert_bf16_to_f32_all_b(sb1); float64_pair_t o = {f.v1 * s.v1 * as0, f.v2 * s.v2 * as0}; oc[0] = d0 + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o)); }
                    { const float64_pair_t f = v_convert_bf16_to_f32_all_b(yb2); const float64_pair_t s = v_convert_bf16_to_f32_all_b(sb2); float64_pair_t o = {f.v1 * s.v1 * as0, f.v2 * s.v2 * as0}; oc[0] = d0 + 256; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o)); }
                    { const float64_pair_t f = v_convert_bf16_to_f32_all_b(yb3); const float64_pair_t s = v_convert_bf16_to_f32_all_b(sb3); float64_pair_t o = {f.v1 * s.v1 * as0, f.v2 * s.v2 * as0}; oc[0] = d0 + 384; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o)); }
                }
                for (; ti < t_end; ++ti) {
                    const int d0 = ti << 7;
                    yc[0] = d0; cc[0] = d0;
                    const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS));
                    const float64_pair_t s = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    float64_pair_t o = {f.v1 * s.v1 * as0, f.v2 * s.v2 * as0};
                    oc[0] = d0; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o));
                }
            } else if (n_act == 2) {
                const int ge0 = eb + e_act[0], ge1 = eb + e_act[1];
                const float64 as0 = (float64)as_act[0], as1 = (float64)as_act[1];
                int5 yc0 = {0, r_act[0], 0, 0, 0}, yc1 = {0, r_act[1], 0, 0, 0};
                int5 cc0 = {0, ge0, 0, 0, 0},      cc1 = {0, ge1, 0, 0, 0};
                int ti = t_beg;
#pragma loop_unroll(1)
                for (; ti + 2 <= t_end; ti += 2) {
                    const int d0 = ti << 7;
                    yc0[0] = d0;       cc0[0] = d0;       const bfloat128 y0a = v_bf16_ld_tnsr_b(yc0, y_w2_flat, SW_L0CS); const bfloat128 s0a = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
                    yc1[0] = d0;       cc1[0] = d0;       const bfloat128 y1a = v_bf16_ld_tnsr_b(yc1, y_w2_flat, SW_L0CS); const bfloat128 s1a = v_bf16_ld_tnsr_b(cc1, c_scale_w2);
                    yc0[0] = d0 + 128; cc0[0] = d0 + 128; const bfloat128 y0b = v_bf16_ld_tnsr_b(yc0, y_w2_flat, SW_L0CS); const bfloat128 s0b = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
                    yc1[0] = d0 + 128; cc1[0] = d0 + 128; const bfloat128 y1b = v_bf16_ld_tnsr_b(yc1, y_w2_flat, SW_L0CS); const bfloat128 s1b = v_bf16_ld_tnsr_b(cc1, c_scale_w2);
                    {
                        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(y0a), c0 = v_convert_bf16_to_f32_all_b(s0a);
                        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(y1a), c1 = v_convert_bf16_to_f32_all_b(s1a);
                        float64_pair_t o = {v_f32_mac_b(f1.v1 * as1, c1.v1, f0.v1 * as0 * c0.v1),
                                            v_f32_mac_b(f1.v2 * as1, c1.v2, f0.v2 * as0 * c0.v2)};
                        oc[0] = d0; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o));
                    }
                    {
                        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(y0b), c0 = v_convert_bf16_to_f32_all_b(s0b);
                        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(y1b), c1 = v_convert_bf16_to_f32_all_b(s1b);
                        float64_pair_t o = {v_f32_mac_b(f1.v1 * as1, c1.v1, f0.v1 * as0 * c0.v1),
                                            v_f32_mac_b(f1.v2 * as1, c1.v2, f0.v2 * as0 * c0.v2)};
                        oc[0] = d0 + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o));
                    }
                }
                for (; ti < t_end; ++ti) {
                    const int d0 = ti << 7;
                    yc0[0] = d0; cc0[0] = d0; yc1[0] = d0; cc1[0] = d0;
                    const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc0, y_w2_flat, SW_L0CS));
                    const float64_pair_t c0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc0, c_scale_w2));
                    const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc1, y_w2_flat, SW_L0CS));
                    const float64_pair_t c1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc1, c_scale_w2));
                    float64_pair_t o = {v_f32_mac_b(f1.v1 * as1, c1.v1, f0.v1 * as0 * c0.v1),
                                        v_f32_mac_b(f1.v2 * as1, c1.v2, f0.v2 * as0 * c0.v2)};
                    oc[0] = d0; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o));
                }
            } else {
                int ti = t_beg;
#pragma loop_unroll(1)
                for (; ti + 4 <= t_end; ti += 4) {
                    const int d0 = ti << 7;
                    float64 a0e = 0.0f, a0o = 0.0f, a1e = 0.0f, a1o = 0.0f;
                    float64 a2e = 0.0f, a2o = 0.0f, a3e = 0.0f, a3o = 0.0f;
                    for (int a = 0; a < n_act; ++a) {
                        const float64 asa = (float64)as_act[a];
                        int5 yc = {d0, r_act[a], 0, 0, 0};
                        int5 cc = {d0, eb + e_act[a], 0, 0, 0};
                        const bfloat128 yb0 = v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS); const bfloat128 sb0 = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                        yc[0] = d0 + 128; cc[0] = d0 + 128; const bfloat128 yb1 = v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS); const bfloat128 sb1 = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                        yc[0] = d0 + 256; cc[0] = d0 + 256; const bfloat128 yb2 = v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS); const bfloat128 sb2 = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                        yc[0] = d0 + 384; cc[0] = d0 + 384; const bfloat128 yb3 = v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS); const bfloat128 sb3 = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                        { const float64_pair_t f = v_convert_bf16_to_f32_all_b(yb0); const float64_pair_t s = v_convert_bf16_to_f32_all_b(sb0); a0e = v_f32_mac_b(f.v1 * asa, s.v1, a0e); a0o = v_f32_mac_b(f.v2 * asa, s.v2, a0o); }
                        { const float64_pair_t f = v_convert_bf16_to_f32_all_b(yb1); const float64_pair_t s = v_convert_bf16_to_f32_all_b(sb1); a1e = v_f32_mac_b(f.v1 * asa, s.v1, a1e); a1o = v_f32_mac_b(f.v2 * asa, s.v2, a1o); }
                        { const float64_pair_t f = v_convert_bf16_to_f32_all_b(yb2); const float64_pair_t s = v_convert_bf16_to_f32_all_b(sb2); a2e = v_f32_mac_b(f.v1 * asa, s.v1, a2e); a2o = v_f32_mac_b(f.v2 * asa, s.v2, a2o); }
                        { const float64_pair_t f = v_convert_bf16_to_f32_all_b(yb3); const float64_pair_t s = v_convert_bf16_to_f32_all_b(sb3); a3e = v_f32_mac_b(f.v1 * asa, s.v1, a3e); a3o = v_f32_mac_b(f.v2 * asa, s.v2, a3o); }
                    }
                    float64_pair_t o0 = {a0e, a0o}, o1 = {a1e, a1o}, o2 = {a2e, a2o}, o3 = {a3e, a3o};
                    oc[0] = d0;       v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o0));
                    oc[0] = d0 + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o1));
                    oc[0] = d0 + 256; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o2));
                    oc[0] = d0 + 384; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o3));
                }
                for (; ti < t_end; ++ti) {
                    const int d0 = ti << 7;
                    float64 ae = 0.0f, ao = 0.0f;
                    for (int a = 0; a < n_act; ++a) {
                        const float64 asa = (float64)as_act[a];
                        int5 yc = {d0, r_act[a], 0, 0, 0};
                        int5 cc = {d0, eb + e_act[a], 0, 0, 0};
                        const float64_pair_t f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS));
                        const float64_pair_t s = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                        ae = v_f32_mac_b(f.v1 * asa, s.v1, ae);
                        ao = v_f32_mac_b(f.v2 * asa, s.v2, ao);
                    }
                    float64_pair_t o = {ae, ao};
                    oc[0] = d0; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(o));
                }
            }
        } else {
            int5 oc = {0, t, 0, 0, 0};
            if (n_act == 1) {
                const int ge0 = eb + e_act[0];
                const float64 as0 = (float64)as_act[0];
                int5 yc = {0, r_act[0], 0, 0, 0};
                int5 cc = {0, ge0, 0, 0, 0};
#pragma loop_unroll(1)
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    yc[0] = n0; cc[0] = n0;
                    const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS));
                    const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    yc[0] = n0 + 128; cc[0] = n0 + 128;
                    const float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS));
                    const float64_pair_t sb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    const float64 sa0 = fa.v1 * sa.v1 * as0;
                    const float64 sb0 = fa.v2 * sa.v2 * as0;
                    const float64 sa1 = fb.v1 * sb.v1 * as0;
                    const float64 sb1 = fb.v2 * sb.v2 * as0;
                    G2M_RED_STORE_256(sa0, sa1, sb0, sb1);
                }
            } else {
#pragma loop_unroll(1)
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    float64 sa0 = 0.0f, sb0 = 0.0f, sa1 = 0.0f, sb1 = 0.0f;
                    for (int a = 0; a < n_act; ++a) {
                        const float64 asa = (float64)as_act[a];
                        int5 yc = {n0, r_act[a], 0, 0, 0};
                        int5 cc = {n0, eb + e_act[a], 0, 0, 0};
                        const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS));
                        const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                        yc[0] = n0 + 128; cc[0] = n0 + 128;
                        const float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS));
                        const float64_pair_t sb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                        sa0 = v_f32_mac_b(fa.v1 * asa, sa.v1, sa0);
                        sb0 = v_f32_mac_b(fa.v2 * asa, sa.v2, sb0);
                        sa1 = v_f32_mac_b(fb.v1 * asa, sb.v1, sa1);
                        sb1 = v_f32_mac_b(fb.v2 * asa, sb.v2, sb1);
                    }
                    G2M_RED_STORE_256(sa0, sa1, sb0, sb1);
                }
            }
        }
#undef G2M_RED_STORE_256
    }
}
