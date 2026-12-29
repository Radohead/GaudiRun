// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Zero-Spill Grouped Multi-Stream Routed MXFP4 Up GEMV + Clamped Squared-ReLU.
// Y2-b: Thue-Morse paired-snake 24-TPC dynamic mapping + 4-op v_u8_shuffle_b low-nibble E2M1->FP8 unpack
// + zero-VPU v_bf16_ld_g_inc_b input broadcast + 4-deep weight prefetch (cnt==1) + 2-deep (cnt>=2)
// + hoisted inv_scale + compact 2-half m5_clamped_relu2 epilogue (0 LUT, 0 st_g, 0/0 VLM spill).
// Tensors (TPC dim 0 fastest):
//   x    bf16 [K=768, T]
//   grp  i32  [G_max, 4]         (0=e, 1=cnt, 2=tj0|(tj1<<16), 3=tj2|(tj3<<16); tj=(t<<4)|j)
//   meta i32  [64]               (meta[0] = num_groups)
//   w    u8   [mi_loc, K/2=384, E=512]
//   bs   u8   [mi_loc, K/32=24, E=512]
//   out  bf16 [mi_loc, J=10, T]
// Scalar param (SRF 0): clamp_scale (float, 16.0f).
// Index space: [24].
#include "m5_math_gaudi2.h"

static inline uchar256 m5_undef_u256(void) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wuninitialized"
    uchar256 x;
    return x;
#pragma clang diagnostic pop
}

#define M5_FP4_UNPACK_SHUF(WW, TBL, LO, HI) do { \
        const char256 ws_ = *((const char256*)&(WW)); \
        const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
        (LO) = v_u8_shuffle_b((TBL), (WW) | (unsigned char)0x80, 0, m5_undef_u256()); \
        (HI) = *((const uchar256*)&ah_) & (uchar256)0x9c; \
    } while (0)

#define M5_LD_BF16_BCAST(XP) v_bf16_ld_g_inc_b(&(XP), 0, (bfloat128){0}, 1, 0)

#define M5_SCALE_ACC(BS_U8, BA, BB, A0, B0) do { \
        const ushort128 bu_ = *((const ushort128*)&(BS_U8)); \
        const ushort128 b0_ = (bu_ & (unsigned short)0x00ff) << 7; \
        const ushort128 b1_ = (bu_ & (unsigned short)0xff00) >> 1; \
        const float64_pair_t s0_ = v_convert_bf16_to_f32_all_b(*((const bfloat128*)&b0_)); \
        const float64_pair_t s1_ = v_convert_bf16_to_f32_all_b(*((const bfloat128*)&b1_)); \
        (A0) = v_f32_mac_x2_b((BA), s0_.v1, s0_.v2, (A0), 0); \
        (B0) = v_f32_mac_x2_b((BB), s1_.v1, s1_.v2, (B0), 0); \
    } while (0)

static inline void m5_store_up_tile(int n0, int j, int t, float128 a0, float128 b0,
                                    float clamp_scale, float inv_scale, tensor out) {
    #pragma loop_unroll(1)
    for (int hf = 0; hf < 2; ++hf) {
        float64_pair_t ov;
        ov.v1 = m5_clamped_relu2((hf == 0) ? a0.v1 : b0.v1, clamp_scale, inv_scale);
        ov.v2 = m5_clamped_relu2((hf == 0) ? a0.v2 : b0.v2, clamp_scale, inv_scale);
        int5 oc = {n0 + (hf << 7), j, t, 0, 0};
        v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(ov));
    }
}

void main(tensor x, tensor grp, tensor meta, tensor w, tensor bs, tensor out, float clamp_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(out, 0) >> 8;
    const int NB = get_dim_size(bs, 1);  // 24
    const int r_end = NB << 4;
    const float inv_scale = g2m_srecip(clamp_scale);

    int5 mc = {0, 0, 0, 0, 0};
    const int nu = s_i32_ld_g((__global__ int*)gen_addr(mc, meta));
    const int total = nu * NG;
    if (total <= 0) return;
    const int waves = (total + 23) / 24;

    const uchar256 idx_b = read_lane_id_1b_b();
    const uchar256 fp4_tbl = ((idx_b & (unsigned char)7) << 2) | ((idx_b & (unsigned char)8) << 4);

    for (int tpc_p = start[0]; tpc_p < end[0]; ++tpc_p) {
        for (int wv = 0; wv < waves; ++wv) {
            const int rev = (wv ^ (wv >> 1)) & 1;
            const int wi = wv * 24 + (rev ? (23 - tpc_p) : tpc_p);
            if (wi >= total) continue;

            const int gid = wi / NG;
            const int g = wi - gid * NG;
            const int n0 = g << 8;

            int5 gc = {gid, 0, 0, 0, 0};
            const int e   = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 1;
            const int cnt = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 2;
            const int p0  = s_i32_ld_g((__global__ int*)gen_addr(gc, grp)); gc[1] = 3;
            const int p1  = s_i32_ld_g((__global__ int*)gen_addr(gc, grp));
            if (e < 0 || cnt <= 0) continue;

            const int c0 = p0 & 0xffff, c1 = (p0 >> 16) & 0xffff;
            const int c2 = p1 & 0xffff, c3 = (p1 >> 16) & 0xffff;

            int5 wc = {n0, 0, e, 0, 0};
            int5 bc = {n0, 0, e, 0, 0};

            if (cnt == 1) {
                const int t0 = c0 >> 4, j0 = c0 & 15;
                float128 a0 = {0}, b0 = {0};
                int5 xc = {0, t0, 0, 0, 0};
                __global__ void* xp = gen_addr(xc, x);
                wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#define M5_VU1_ROW(WW, RN, DO_W) do { \
                    uchar256 lo_, hi_; \
                    M5_FP4_UNPACK_SHUF((WW), fp4_tbl, lo_, hi_); \
                    if (DO_W) { wc[1] = (RN); (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); } \
                    const bfloat128_pair_t pl_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&lo_)); \
                    const bfloat128 xe_ = M5_LD_BF16_BCAST(xp); \
                    ea = v_bf16_mac_acc32_b(pl_.v1, xe_, ea, 0); \
                    eb = v_bf16_mac_acc32_b(pl_.v2, xe_, eb, 0); \
                    const bfloat128_pair_t ph_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&hi_)); \
                    const bfloat128 xo_ = M5_LD_BF16_BCAST(xp); \
                    oa = v_bf16_mac_acc32_b(ph_.v1, xo_, oa, 0); \
                    ob = v_bf16_mac_acc32_b(ph_.v2, xo_, ob, 0); \
                } while (0)

                #pragma loop_unroll(1)
                for (int kb = 0; kb < NB; ++kb) {
                    const int r = kb << 4;
                    const int has_next = (kb + 1 < NB) ? 1 : 0;
                    float128 ea = {0}, eb = {0}, oa = {0}, ob = {0};
                    #pragma loop_unroll(1)
                    for (int sb = 0; sb < 3; ++sb) {
                        const int rs = r + (sb << 2);
                        M5_VU1_ROW(w0, rs + 4, 1);
                        M5_VU1_ROW(w1, rs + 5, 1);
                        M5_VU1_ROW(w2, rs + 6, 1);
                        M5_VU1_ROW(w3, rs + 7, 1);
                    }
                    bc[1] = has_next ? (kb + 1) : kb;
                    const uchar256 bs_next = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                    M5_VU1_ROW(w0, r + 16, has_next);
                    M5_VU1_ROW(w1, r + 17, has_next);
                    M5_VU1_ROW(w2, r + 18, has_next);
                    M5_VU1_ROW(w3, r + 19, has_next);
                    ea.v1 += oa.v1; ea.v2 += oa.v2;
                    eb.v1 += ob.v1; eb.v2 += ob.v2;
                    M5_SCALE_ACC(bs_cur, ea, eb, a0, b0);
                    bs_cur = bs_next;
                }
#undef M5_VU1_ROW
                m5_store_up_tile(n0, j0, t0, a0, b0, clamp_scale, inv_scale, out);
            } else {
                const int n_pass = (cnt >= 3) ? 2 : 1;
                #pragma loop_unroll(1)
                for (int pass = 0; pass < n_pass; ++pass) {
                    const int ca = (pass == 0) ? c0 : c2;
                    const int cb = (pass == 0) ? c1 : ((cnt >= 4) ? c3 : c2);
                    const int store_b = (pass == 0) ? 1 : ((cnt >= 4) ? 1 : 0);
                    const int ta = ca >> 4, ja = ca & 15;
                    const int tb = cb >> 4, jb = cb & 15;

                    float128 a0 = {0}, b0 = {0}, a1 = {0}, b1 = {0};
                    int5 xc0 = {0, ta, 0, 0, 0}, xc1 = {0, tb, 0, 0, 0};
                    __global__ void* xp0 = gen_addr(xc0, x);
                    __global__ void* xp1 = gen_addr(xc1, x);
                    wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    bc[1] = 0; uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#define M5_VU2_STEP(WW, RN) do { \
                        uchar256 lo_, hi_; \
                        M5_FP4_UNPACK_SHUF((WW), fp4_tbl, lo_, hi_); \
                        wc[1] = ((RN) < r_end) ? (RN) : (r_end - 1); \
                        (WW) = v_u8_ld_tnsr_b(wc, w, SW_L0CS); \
                        const bfloat128_pair_t pl_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&lo_)); \
                        { const bfloat128 x_ = M5_LD_BF16_BCAST(xp0); pa0 = v_bf16_mac_acc32_b(pl_.v1, x_, pa0, 0); pb0 = v_bf16_mac_acc32_b(pl_.v2, x_, pb0, 0); } \
                        { const bfloat128 x_ = M5_LD_BF16_BCAST(xp1); pa1 = v_bf16_mac_acc32_b(pl_.v1, x_, pa1, 0); pb1 = v_bf16_mac_acc32_b(pl_.v2, x_, pb1, 0); } \
                        const bfloat128_pair_t ph_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&hi_)); \
                        { const bfloat128 d_ = M5_LD_BF16_BCAST(xp0); pa0 = v_bf16_mac_acc32_b(ph_.v1, d_, pa0, 0); pb0 = v_bf16_mac_acc32_b(ph_.v2, d_, pb0, 0); } \
                        { const bfloat128 d_ = M5_LD_BF16_BCAST(xp1); pa1 = v_bf16_mac_acc32_b(ph_.v1, d_, pa1, 0); pb1 = v_bf16_mac_acc32_b(ph_.v2, d_, pb1, 0); } \
                    } while (0)

                    #pragma loop_unroll(1)
                    for (int kb = 0; kb < NB; ++kb) {
                        const int r = kb << 4;
                        float128 pa0 = {0}, pb0 = {0}, pa1 = {0}, pb1 = {0};
                        #pragma loop_unroll(1)
                        for (int sb = 0; sb < 8; ++sb) {
                            const int rs = r + (sb << 1);
                            M5_VU2_STEP(w0, rs + 2);
                            M5_VU2_STEP(w1, rs + 3);
                        }
                        M5_SCALE_ACC(bs_cur, pa0, pb0, a0, b0);
                        M5_SCALE_ACC(bs_cur, pa1, pb1, a1, b1);
                        if (kb + 1 < NB) { bc[1] = kb + 1; bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS); }
                    }
#undef M5_VU2_STEP
                    const int n_st = store_b ? 2 : 1;
                    #pragma loop_unroll(1)
                    for (int sl = 0; sl < n_st; ++sl) {
                        m5_store_up_tile(n0, (sl == 0) ? ja : jb, (sl == 0) ? ta : tb,
                                         (sl == 0) ? a0 : a1, (sl == 0) ? b0 : b1,
                                         clamp_scale, inv_scale, out);
                    }
                }
            }
        }
    }
}
#undef M5_FP4_UNPACK_SHUF
#undef M5_LD_BF16_BCAST
#undef M5_SCALE_ACC
