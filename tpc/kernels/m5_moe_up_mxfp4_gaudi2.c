// SPDX-License-Identifier: Apache-2.0
// Mistral 5 MXFP4 (E2M1 + UE8M0+6, 256-col interleaved) Routed Expert Up GEMV + Clamped Squared-ReLU.
// Y2-b: 4-op v_u8_shuffle_b low-nibble + ash high-nibble E2M1->FP8 unpack, zero-VPU v_bf16_ld_g_inc_b
// input broadcast, 4-deep weight prefetch (w0..w3) in rolled 4-row inner loop, row 12/16 uchar256 scale
// prefetch, hoisted inv_scale, compact 2-half m5_clamped_relu2 (0 LUT, 0 st_g, 0/0 VLM spill).
// Tensors (TPC dim 0 fastest):
//   x    bf16 [K=768, T]
//   idx  i32  [J=10, T]
//   w    u8   [N=mi_loc, K/2=384, E=512]
//   bs   u8   [N=mi_loc, K/32=24, E=512]
//   out  bf16 [N=mi_loc, J=10, T]
// Scalar param (SRF 0): clamp_scale (float, 16.0f).
// Index space: [NG * J * T] (1D, split_dim=0, tpcs=min(grid, 24)), NG = N/256.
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

void main(tensor x, tensor idx, tensor w, tensor bs, tensor out, float clamp_scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NB = get_dim_size(bs, 1);  // K / 32 = 24
    const int NG = get_dim_size(out, 0) >> 8;
    const int J = get_dim_size(idx, 0);
    const float inv_scale = g2m_srecip(clamp_scale);

    const uchar256 idx_b = read_lane_id_1b_b();
    const uchar256 fp4_tbl = ((idx_b & (unsigned char)7) << 2) | ((idx_b & (unsigned char)8) << 4);

    for (int gid = start[0]; gid < end[0]; ++gid) {
        const int ng = gid % NG;
        const int tmp = gid / NG;
        const int j = tmp % J;
        const int t = tmp / J;
        int5 ic = {j, t, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ic, idx));
        const int n0 = ng << 8;  // 256-col tile
        if (e < 0) {
            int5 oc = {n0, j, t, 0, 0};
            v_bf16_st_tnsr(oc, out, (bfloat128)0);
            oc[0] = n0 + 128;
            v_bf16_st_tnsr(oc, out, (bfloat128)0);
            continue;
        }

        float128 a0 = {0}, b0 = {0};
        int5 wc = {n0, 0, e, 0, 0};
        int5 bc = {n0, 0, e, 0, 0};
        int5 xc = {0, t, 0, 0, 0};
        __global__ void* xp = gen_addr(xc, x);
        wc[1] = 0; uchar256 w0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 1; uchar256 w1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 2; uchar256 w2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        wc[1] = 3; uchar256 w3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
        uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#define M5_UP_ROW(WW, RN, DO_W) do { \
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
                M5_UP_ROW(w0, rs + 4, 1);
                M5_UP_ROW(w1, rs + 5, 1);
                M5_UP_ROW(w2, rs + 6, 1);
                M5_UP_ROW(w3, rs + 7, 1);
            }
            bc[1] = has_next ? (kb + 1) : kb;
            const uchar256 bs_next = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            M5_UP_ROW(w0, r + 16, has_next);
            M5_UP_ROW(w1, r + 17, has_next);
            M5_UP_ROW(w2, r + 18, has_next);
            M5_UP_ROW(w3, r + 19, has_next);
            ea.v1 += oa.v1; ea.v2 += oa.v2;
            eb.v1 += ob.v1; eb.v2 += ob.v2;
            M5_SCALE_ACC(bs_cur, ea, eb, a0, b0);
            bs_cur = bs_next;
        }
#undef M5_UP_ROW

        #pragma loop_unroll(1)
        for (int hf = 0; hf < 2; ++hf) {
            float64_pair_t ov;
            ov.v1 = m5_clamped_relu2((hf == 0) ? a0.v1 : b0.v1, clamp_scale, inv_scale);
            ov.v2 = m5_clamped_relu2((hf == 0) ? a0.v2 : b0.v2, clamp_scale, inv_scale);
            int5 oc = {n0 + (hf << 7), j, t, 0, 0};
            v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(ov));
        }
    }
}
#undef M5_FP4_UNPACK_SHUF
#undef M5_LD_BF16_BCAST
#undef M5_SCALE_ACC
