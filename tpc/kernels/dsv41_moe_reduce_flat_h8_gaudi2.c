// DSV4.1f 24-TPC F32 Reduce + 256-Col De-Interleave for Paged Flat-Row FP8_152 (H8) MoE Down Output!
// Phase 9B W9B.1: Unlocks zero-overflow Paged Flat-Row HBM MoE on 8-card Track B (DP8xEP8, FP8_152).
// Exact 1-pass F32 accumulation reading 2D flat y_w2_flat [H, MAX_ROWS] via tok_em flat row r (0 VLM spills!).
//
// Tensors (TPC dim 0 fastest):
//   0: y_w2_flat  bf16     [H, MAX_ROWS]  (H = 5120, 256-col interleaved)
//   1: idx_local  i32      [J, TG]        (local expert id e, or -1)
//   2: tok_em     i32      [64, J, TG]    (lane 0 = flat row r, or -1)
//   3: y_out      bf16/f32 [H, TG]        (natural order or 256-col interleaved when keep_inter=1)
// Index space: [TG << g_shift]. Params: g_shift (bits 0..7=sh, bit 8=accum, bit 10=f32_out, bit 11=keep_inter).
#include "g2m_math_gaudi2.h"

__local__ int r_act[6];
__local__ int tmp_jj[6];
__local__ int tmp_rr[6];

static inline bfloat128 h8_pack_bf16_even64(bfloat128 sp) {
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, (bfloat128)0);
}

static inline bfloat128 h8_pack_bf16_pair_even(bfloat128 x0, bfloat128 x1) {
    bfloat128 p0 = h8_pack_bf16_even64(x0);
    const bfloat128 p1 = h8_pack_bf16_even64(x1);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

static inline bfloat128 h8_bf16_shift_odd_to_even(bfloat128 x) {
    const uint64 u = (*((uint64*)&x)) >> 16;
    return *((bfloat128*)&u);
}

void main(tensor y_w2_flat, tensor idx_local, tensor tok_em, tensor y_out, int g_shift)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(y_out, 0) >> 8;  // 20
    const int JJ = get_dim_size(idx_local, 0);   // 6
    const int keep_inter = (g_shift >> 11) & 1;
    const int f32_out = (g_shift >> 10) & 1;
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
            int5 ic0 = {0, t, 0, 0, 0}, ic1 = {1, t, 0, 0, 0}, ic2 = {2, t, 0, 0, 0};
            int5 ic3 = {3, t, 0, 0, 0}, ic4 = {4, t, 0, 0, 0}, ic5 = {5, t, 0, 0, 0};
            const int e0 = s_i32_ld_g((__global__ int*)gen_addr(ic0, idx_local));
            const int e1 = s_i32_ld_g((__global__ int*)gen_addr(ic1, idx_local));
            const int e2 = s_i32_ld_g((__global__ int*)gen_addr(ic2, idx_local));
            const int e3 = s_i32_ld_g((__global__ int*)gen_addr(ic3, idx_local));
            const int e4 = s_i32_ld_g((__global__ int*)gen_addr(ic4, idx_local));
            const int e5 = s_i32_ld_g((__global__ int*)gen_addr(ic5, idx_local));
            int nv = 0;
            if (e0 >= 0) tmp_jj[nv++] = 0;
            if (e1 >= 0) tmp_jj[nv++] = 1;
            if (e2 >= 0) tmp_jj[nv++] = 2;
            if (e3 >= 0) tmp_jj[nv++] = 3;
            if (e4 >= 0) tmp_jj[nv++] = 4;
            if (e5 >= 0) tmp_jj[nv++] = 5;
            if (nv > 0) { int5 c = {0, tmp_jj[0], t, 0, 0}; tmp_rr[0] = s_i32_ld_g((__global__ int*)gen_addr(c, tok_em)); }
            if (nv > 1) { int5 c = {0, tmp_jj[1], t, 0, 0}; tmp_rr[1] = s_i32_ld_g((__global__ int*)gen_addr(c, tok_em)); }
            if (nv > 2) { int5 c = {0, tmp_jj[2], t, 0, 0}; tmp_rr[2] = s_i32_ld_g((__global__ int*)gen_addr(c, tok_em)); }
            if (nv > 3) { int5 c = {0, tmp_jj[3], t, 0, 0}; tmp_rr[3] = s_i32_ld_g((__global__ int*)gen_addr(c, tok_em)); }
            if (nv > 4) { int5 c = {0, tmp_jj[4], t, 0, 0}; tmp_rr[4] = s_i32_ld_g((__global__ int*)gen_addr(c, tok_em)); }
            if (nv > 5) { int5 c = {0, tmp_jj[5], t, 0, 0}; tmp_rr[5] = s_i32_ld_g((__global__ int*)gen_addr(c, tok_em)); }
            for (int k = 0; k < nv; ++k) {
                if (tmp_rr[k] >= 0) r_act[n_act++] = tmp_rr[k];
            }
        } else {
            for (int j = 0; j < JJ; ++j) {
                int5 ic = {j, t, 0, 0, 0};
                if (s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local)) < 0) continue;
                int5 tmc = {0, j, t, 0, 0};
                const int r = s_i32_ld_g((__global__ int*)gen_addr(tmc, tok_em));
                if (r >= 0) r_act[n_act++] = r;
            }
        }

#define H8_RED_STORE_256(SA0, SA1, SB0, SB1) do { \
        if (keep_inter && f32_out) { \
            float64 s0_ = (SA0), s1_ = (SA1), s2_ = (SB0), s3_ = (SB1); \
            if (accum) { \
                oc[0] = n0;       s0_ += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
                oc[0] = n0 + 64;  s1_ += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
                oc[0] = n0 + 128; s2_ += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
                oc[0] = n0 + 192; s3_ += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
            } \
            oc[0] = n0;       v_f32_st_tnsr(oc, y_out, s0_); \
            oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, s1_); \
            oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, s2_); \
            oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, s3_); \
        } else if (keep_inter) { \
            float64_pair_t out0_; out0_.v1 = (SA0); out0_.v2 = (SB0); \
            float64_pair_t out1_; out1_.v1 = (SA1); out1_.v2 = (SB1); \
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
        } else if (f32_out) { \
            float64_pair_t out0_ = g2m_nat_to_eo((SA0), (SA1)); \
            float64_pair_t out1_ = g2m_nat_to_eo((SB0), (SB1)); \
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
        } else if (accum) { \
            float64_pair_t out0_ = g2m_nat_to_eo((SA0), (SA1)); \
            float64_pair_t out1_ = g2m_nat_to_eo((SB0), (SB1)); \
            oc[0] = n0; \
            const float64_pair_t p0_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS)); \
            oc[0] = n0 + 128; \
            const float64_pair_t p1_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS)); \
            out0_.v1 += p0_.v1; out0_.v2 += p0_.v2; \
            out1_.v1 += p1_.v1; out1_.v2 += p1_.v2; \
            oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(out0_)); \
            oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(out1_)); \
        } else { \
            oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast((SA0), (SA1))); \
            oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast((SB0), (SB1))); \
        } \
    } while (0)

        int5 oc = {0, t, 0, 0, 0};
        if (n_act == 0) {
            if (accum) continue;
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
        } else if (n_act == 1 && !accum && !f32_out) {
            int5 yc = {g_beg << 8, r_act[0], 0, 0, 0};
            bfloat128 xa = v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS);
            yc[0] = (g_beg << 8) + 128;
            bfloat128 xb = v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS);
#pragma loop_unroll(1)
            for (int g = g_beg; g < g_end; ++g) {
                bfloat128 nxa = xa, nxb = xb;
                if (g + 1 < g_end) {
                    const int n1 = (g + 1) << 8;
                    yc[0] = n1;       nxa = v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS);
                    yc[0] = n1 + 128; nxb = v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS);
                }
                const int n0 = g << 8;
                if (keep_inter) {
                    oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, xa);
                    oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, xb);
                } else {
                    oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, h8_pack_bf16_pair_even(xa, xb));
                    oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, h8_pack_bf16_pair_even(h8_bf16_shift_odd_to_even(xa), h8_bf16_shift_odd_to_even(xb)));
                }
                xa = nxa;
                xb = nxb;
            }
        } else {
            int5 yc0 = {g_beg << 8, r_act[0], 0, 0, 0};
            bfloat128 p0a = v_bf16_ld_tnsr_b(yc0, y_w2_flat, SW_L0CS);
            yc0[0] = (g_beg << 8) + 128;
            bfloat128 p0b = v_bf16_ld_tnsr_b(yc0, y_w2_flat, SW_L0CS);
#pragma loop_unroll(1)
            for (int g = g_beg; g < g_end; ++g) {
                const int n0 = g << 8;
                const float64_pair_t f0a = v_convert_bf16_to_f32_all_b(p0a);
                const float64_pair_t f0b = v_convert_bf16_to_f32_all_b(p0b);
                float64 sa0 = f0a.v1, sb0 = f0a.v2, sa1 = f0b.v1, sb1 = f0b.v2;
                for (int a = 1; a < n_act; ++a) {
                    int5 yc = {n0, r_act[a], 0, 0, 0};
                    const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS));
                    yc[0] = n0 + 128;
                    const float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2_flat, SW_L0CS));
                    sa0 += fa.v1; sb0 += fa.v2;
                    sa1 += fb.v1; sb1 += fb.v2;
                }
                if (g + 1 < g_end) {
                    const int n1 = (g + 1) << 8;
                    yc0[0] = n1;       p0a = v_bf16_ld_tnsr_b(yc0, y_w2_flat, SW_L0CS);
                    yc0[0] = n1 + 128; p0b = v_bf16_ld_tnsr_b(yc0, y_w2_flat, SW_L0CS);
                }
                H8_RED_STORE_256(sa0, sa1, sb0, sb1);
            }
        }
    }
}
