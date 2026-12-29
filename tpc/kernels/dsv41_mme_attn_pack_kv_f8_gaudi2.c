// DSV4.1f V1-1 v2 24-TPC 4-Head Lockstep FP8_143 Direct Attention KV + Q Packer for Direct SRAM FP8 MME Attention!
// Zero VLM spills (0,0), zero HW LUT, zero st_g, zero extra HBM buffers (s_q_f8 + s_q_sc live in SRAM!).
//   mode == 0: Pack shared linear BF16 window KV [512, win_cap, 1] -> FP8_143 kv_out [512, 256, 1]
//   mode == 1: Part A — 4-Head Lockstep BF16 Q [512, 64, W] -> FP8_143 q_out + exact 239/amax q_scale [4, 16, W]
//                       (MAX64_X4 + RECIP_X4 + 4-way lockstep FP8 pack -> 0 NOP bubbles!)
//              Part B — Interleaved 2-row lockstep MXFP4 cmp_kv -> FP8_143 kv_out [512, 512, W] (0 shuffle stalls!)
//   mode == 2: Linear 24-TPC pre-unpack MXFP4 cmp_kv [0..clen-1] -> FP8_143 kv_out [512, cap_rows, 1]
//              (bit-exact to mode == 1 via identical UNPACK_F4_FP8_PAIR/ONE; grid = [24], p1 = clen)
//   mode == 3: Same Part A as mode == 1 + Part B fast 4-row unrolled 2-vector FP8_143 gather reading
//              pre-unpacked cmp_kv_f8 [512, cap_rows, 1] bound to unused tensor slot 0 (win_kv) -> SRAM kv_out!
//
// Tensors (TPC dim 0 fastest):
//   0: win_kv   bf16 [512, win_cap, 1] (mode 0) OR pre-unpacked cmp_kv_f8 u8 [512, cap_rows, 1] (mode 3)
//   1: cmp_kv   u8   [256, cmp_cap, 1]
//   2: cmp_sc   u8   [32,  cmp_cap, 1]
//   3: c_idxs   i32  [512, UH]
//   4: pos_buf  i32  [1]
//   5: q_in     bf16 [512, 64, W]
//   6: kv_out   u8   [512, N_kv, G]
//   7: q_out    u8   [512, 64, W]
//   8: q_scale  f32  [4, 16, W]
// Index space: [256] for mode == 0; [24] for mode == 2; [512 * W] for mode == 1 or 3.
// Params: mode (0,1,2,3), p1 (mode 0: win_size|(linear_win<<16); mode 1/3: t_base; mode 2: clen), sf_sb.
#include "g2m_math_gaudi2.h"

// 4-head lockstep 64-lane F32 max using rematerializable immediates 0x80..0x87 (ZERO hoisted VRF spills!)
#define PK_MAX64_X4(V0, V1, V2, V3) do { \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (V2) = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (V3) = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (V2) = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (V3) = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (V0) = v_f32_max_b((V0), v_f32_mov_group_b((V0), 0xffffffff, 63, 0)); \
    (V1) = v_f32_max_b((V1), v_f32_mov_group_b((V1), 0xffffffff, 63, 0)); \
    (V2) = v_f32_max_b((V2), v_f32_mov_group_b((V2), 0xffffffff, 63, 0)); \
    (V3) = v_f32_max_b((V3), v_f32_mov_group_b((V3), 0xffffffff, 63, 0)); \
    float64 a0_ = v_f32_max_b(v_f32_shuffle_b((V0), (uchar256)0x80, 0, (V0)), v_f32_shuffle_b((V0), (uchar256)0x81, 0, (V0))); \
    float64 a1_ = v_f32_max_b(v_f32_shuffle_b((V1), (uchar256)0x80, 0, (V1)), v_f32_shuffle_b((V1), (uchar256)0x81, 0, (V1))); \
    float64 a2_ = v_f32_max_b(v_f32_shuffle_b((V2), (uchar256)0x80, 0, (V2)), v_f32_shuffle_b((V2), (uchar256)0x81, 0, (V2))); \
    float64 a3_ = v_f32_max_b(v_f32_shuffle_b((V3), (uchar256)0x80, 0, (V3)), v_f32_shuffle_b((V3), (uchar256)0x81, 0, (V3))); \
    a0_ = v_f32_max_b(a0_, v_f32_max_b(v_f32_shuffle_b((V0), (uchar256)0x82, 0, (V0)), v_f32_shuffle_b((V0), (uchar256)0x83, 0, (V0)))); \
    a1_ = v_f32_max_b(a1_, v_f32_max_b(v_f32_shuffle_b((V1), (uchar256)0x82, 0, (V1)), v_f32_shuffle_b((V1), (uchar256)0x83, 0, (V1)))); \
    a2_ = v_f32_max_b(a2_, v_f32_max_b(v_f32_shuffle_b((V2), (uchar256)0x82, 0, (V2)), v_f32_shuffle_b((V2), (uchar256)0x83, 0, (V2)))); \
    a3_ = v_f32_max_b(a3_, v_f32_max_b(v_f32_shuffle_b((V3), (uchar256)0x82, 0, (V3)), v_f32_shuffle_b((V3), (uchar256)0x83, 0, (V3)))); \
    float64 b0_ = v_f32_max_b(v_f32_shuffle_b((V0), (uchar256)0x84, 0, (V0)), v_f32_shuffle_b((V0), (uchar256)0x85, 0, (V0))); \
    float64 b1_ = v_f32_max_b(v_f32_shuffle_b((V1), (uchar256)0x84, 0, (V1)), v_f32_shuffle_b((V1), (uchar256)0x85, 0, (V1))); \
    float64 b2_ = v_f32_max_b(v_f32_shuffle_b((V2), (uchar256)0x84, 0, (V2)), v_f32_shuffle_b((V2), (uchar256)0x85, 0, (V2))); \
    float64 b3_ = v_f32_max_b(v_f32_shuffle_b((V3), (uchar256)0x84, 0, (V3)), v_f32_shuffle_b((V3), (uchar256)0x85, 0, (V3))); \
    b0_ = v_f32_max_b(b0_, v_f32_max_b(v_f32_shuffle_b((V0), (uchar256)0x86, 0, (V0)), v_f32_shuffle_b((V0), (uchar256)0x87, 0, (V0)))); \
    b1_ = v_f32_max_b(b1_, v_f32_max_b(v_f32_shuffle_b((V1), (uchar256)0x86, 0, (V1)), v_f32_shuffle_b((V1), (uchar256)0x87, 0, (V1)))); \
    b2_ = v_f32_max_b(b2_, v_f32_max_b(v_f32_shuffle_b((V2), (uchar256)0x86, 0, (V2)), v_f32_shuffle_b((V2), (uchar256)0x87, 0, (V2)))); \
    b3_ = v_f32_max_b(b3_, v_f32_max_b(v_f32_shuffle_b((V3), (uchar256)0x86, 0, (V3)), v_f32_shuffle_b((V3), (uchar256)0x87, 0, (V3)))); \
    (V0) = v_f32_max_b(a0_, b0_); \
    (V1) = v_f32_max_b(a1_, b1_); \
    (V2) = v_f32_max_b(a2_, b2_); \
    (V3) = v_f32_max_b(a3_, b3_); \
} while (0)

#define PK_RECIP_X4(R0, R1, R2, R3, X0, X1, X2, X3) do { \
    float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64((X0))); \
    float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64((X1))); \
    float64 r2_ = as_float64((int64)0x7ef311c3 - as_int64((X2))); \
    float64 r3_ = as_float64((int64)0x7ef311c3 - as_int64((X3))); \
    r0_ = r0_ * v_f32_mac_b(-(X0), r0_, 2.0f); r1_ = r1_ * v_f32_mac_b(-(X1), r1_, 2.0f); \
    r2_ = r2_ * v_f32_mac_b(-(X2), r2_, 2.0f); r3_ = r3_ * v_f32_mac_b(-(X3), r3_, 2.0f); \
    r0_ = r0_ * v_f32_mac_b(-(X0), r0_, 2.0f); r1_ = r1_ * v_f32_mac_b(-(X1), r1_, 2.0f); \
    r2_ = r2_ * v_f32_mac_b(-(X2), r2_, 2.0f); r3_ = r3_ * v_f32_mac_b(-(X3), r3_, 2.0f); \
    r0_ = v_f32_mac_b(r0_, v_f32_mac_b(-(X0), r0_, 1.0f), r0_); \
    r1_ = v_f32_mac_b(r1_, v_f32_mac_b(-(X1), r1_, 1.0f), r1_); \
    r2_ = v_f32_mac_b(r2_, v_f32_mac_b(-(X2), r2_, 1.0f), r2_); \
    r3_ = v_f32_mac_b(r3_, v_f32_mac_b(-(X3), r3_, 1.0f), r3_); \
    (R0) = v_f32_mac_b(r0_, v_f32_mac_b(-(X0), r0_, 1.0f), r0_); \
    (R1) = v_f32_mac_b(r1_, v_f32_mac_b(-(X1), r1_, 1.0f), r1_); \
    (R2) = v_f32_mac_b(r2_, v_f32_mac_b(-(X2), r2_, 1.0f), r2_); \
    (R3) = v_f32_mac_b(r3_, v_f32_mac_b(-(X3), r3_, 1.0f), r3_); \
} while (0)

// 4-way lockstep BF16[128] -> FP8_143[128] in DG0..DG1 (0 pipeline bubbles!)
#define BF16_TO_F8_LO128_X4(P0, P1, P2, P3, X0, X1, X2, X3) do { \
    const minifloat256 f0_ = v_convert_bf16_to_f8_b((X0), 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    const minifloat256 f1_ = v_convert_bf16_to_f8_b((X1), 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    const minifloat256 f2_ = v_convert_bf16_to_f8_b((X2), 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    const minifloat256 f3_ = v_convert_bf16_to_f8_b((X3), 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    const uchar256 s0_ = *((const uchar256*)&f0_), s1_ = *((const uchar256*)&f1_); \
    const uchar256 s2_ = *((const uchar256*)&f2_), s3_ = *((const uchar256*)&f3_); \
    uchar256 k0_ = v_u8_pack_b(s0_, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0); \
    uchar256 k1_ = v_u8_pack_b(s1_, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0); \
    uchar256 k2_ = v_u8_pack_b(s2_, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0); \
    uchar256 k3_ = v_u8_pack_b(s3_, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0); \
    k0_ = v_u8_pack_b(s0_, SW_GROUP_1 | SW_STRIDE_2, k0_); \
    k1_ = v_u8_pack_b(s1_, SW_GROUP_1 | SW_STRIDE_2, k1_); \
    k2_ = v_u8_pack_b(s2_, SW_GROUP_1 | SW_STRIDE_2, k2_); \
    k3_ = v_u8_pack_b(s3_, SW_GROUP_1 | SW_STRIDE_2, k3_); \
    (P0) = v_u8_mov_dual_group_pack_b(k0_, SW_PACK21, (uchar256)0); \
    (P1) = v_u8_mov_dual_group_pack_b(k1_, SW_PACK21, (uchar256)0); \
    (P2) = v_u8_mov_dual_group_pack_b(k2_, SW_PACK21, (uchar256)0); \
    (P3) = v_u8_mov_dual_group_pack_b(k3_, SW_PACK21, (uchar256)0); \
} while (0)

#define UNPACK_F4_FP8_ONE(PK, SC, J_OUT, G_OUT) do { \
    const ushort128_pair_t su_ = v_convert_u8_to_u16_all_b((SC)); \
    const ushort128 n1_ = (su_.v1 << 4) + (ushort128)0x3f00; \
    const ushort128 n2_ = (su_.v2 << 4) + (ushort128)0x3f00; \
    const bfloat128 sb1_ = v_convert_i16_to_bf16_b((short128)(su_.v1 & (ushort128)7), 0) * (bf16)0.125f; \
    const bfloat128 sb2_ = v_convert_i16_to_bf16_b((short128)(su_.v2 & (ushort128)7), 0) * (bf16)0.125f; \
    const ushort128 b1_ = v_u16_sel_less_u16_b(su_.v1, (unsigned short)8, *((const ushort128*)&sb1_), n1_); \
    const ushort128 b2_ = v_u16_sel_less_u16_b(su_.v2, (unsigned short)8, *((const ushort128*)&sb2_), n2_); \
    const bfloat128 d1_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b1_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 d2_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b2_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 sc_bf_ = v_bf16_shuffle_vb(d2_, sh_sc, 0, v_bf16_shuffle_b(d1_, sh_sc, 0, d1_), ms_odd, 0); \
    const uchar256 pkv_ = (PK); \
    uchar256 lo_u8_, hi_u8_; \
    G2M_MXFP4_UNPACK_ASH(pkv_, lo_u8_, hi_u8_); \
    const bfloat128_pair_t lp_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&lo_u8_)); \
    const bfloat128_pair_t hp_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&hi_u8_)); \
    const bfloat128 a0_ = lp_.v1 * sc_bf_; \
    const bfloat128 a1_ = hp_.v1 * sc_bf_; \
    const bfloat128 a2_ = lp_.v2 * sc_bf_; \
    const bfloat128 a3_ = hp_.v2 * sc_bf_; \
    minifloat256 m01_ = v_convert_bf16_to_f8_b(a0_, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    m01_ = v_convert_bf16_to_f8_b(a1_, 1, SW_RHNE | SW_CLIP_FP, m01_); \
    minifloat256 m23_ = v_convert_bf16_to_f8_b(a2_, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    m23_ = v_convert_bf16_to_f8_b(a3_, 1, SW_RHNE | SW_CLIP_FP, m23_); \
    const ushort128 u01_ = *((const ushort128*)&m01_); \
    const ushort128 u23_ = *((const ushort128*)&m23_); \
    const ushort128 p01_ = v_u16_mov_dual_group_all_b(u01_, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0); \
    const ushort128 p23_ = v_u16_mov_dual_group_all_b(u23_, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0); \
    const ushort128 q01_ = v_u16_mov_dual_group_all_b(u01_, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0); \
    const ushort128 q23_ = v_u16_mov_dual_group_all_b(u23_, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0); \
    ushort128 o0_ = v_u16_shuffle_b(p01_, sh_z2, 0, p01_); \
    o0_ = v_u16_shuffle_vb(p23_, sh_z2, 0, o0_, m_odd16, 0); \
    ushort128 o1_ = v_u16_shuffle_b(q01_, sh_z2, 0, q01_); \
    o1_ = v_u16_shuffle_vb(q23_, sh_z2, 0, o1_, m_odd16, 0); \
    int5 oc_ = {0, (J_OUT), (G_OUT), 0, 0}; \
    v_u8_st_tnsr(oc_, kv_out, *((const uchar256*)&o0_)); oc_[0] = 256; \
    v_u8_st_tnsr(oc_, kv_out, *((const uchar256*)&o1_)); \
} while (0)

// Fully interleaved 2-row lockstep MXFP4 -> FP8_143 unpack + zip + SRAM store (0 shuffle stalls!)
#define UNPACK_F4_FP8_PAIR(PKA, SCA, JA, GA, PKB, SCB, JB, GB) do { \
    const ushort128_pair_t sua_ = v_convert_u8_to_u16_all_b((SCA)); \
    const ushort128_pair_t sub_ = v_convert_u8_to_u16_all_b((SCB)); \
    const ushort128 n1a_ = (sua_.v1 << 4) + (ushort128)0x3f00; \
    const ushort128 n2a_ = (sua_.v2 << 4) + (ushort128)0x3f00; \
    const ushort128 n1b_ = (sub_.v1 << 4) + (ushort128)0x3f00; \
    const ushort128 n2b_ = (sub_.v2 << 4) + (ushort128)0x3f00; \
    const bfloat128 sb1a_ = v_convert_i16_to_bf16_b((short128)(sua_.v1 & (ushort128)7), 0) * (bf16)0.125f; \
    const bfloat128 sb2a_ = v_convert_i16_to_bf16_b((short128)(sua_.v2 & (ushort128)7), 0) * (bf16)0.125f; \
    const bfloat128 sb1b_ = v_convert_i16_to_bf16_b((short128)(sub_.v1 & (ushort128)7), 0) * (bf16)0.125f; \
    const bfloat128 sb2b_ = v_convert_i16_to_bf16_b((short128)(sub_.v2 & (ushort128)7), 0) * (bf16)0.125f; \
    const ushort128 b1a_ = v_u16_sel_less_u16_b(sua_.v1, (unsigned short)8, *((const ushort128*)&sb1a_), n1a_); \
    const ushort128 b2a_ = v_u16_sel_less_u16_b(sua_.v2, (unsigned short)8, *((const ushort128*)&sb2a_), n2a_); \
    const ushort128 b1b_ = v_u16_sel_less_u16_b(sub_.v1, (unsigned short)8, *((const ushort128*)&sb1b_), n1b_); \
    const ushort128 b2b_ = v_u16_sel_less_u16_b(sub_.v2, (unsigned short)8, *((const ushort128*)&sb2b_), n2b_); \
    const bfloat128 d1a_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b1a_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 d2a_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b2a_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 d1b_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b1b_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 d2b_ = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&b2b_), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0); \
    const bfloat128 s1a_ = v_bf16_shuffle_b(d1a_, sh_sc, 0, d1a_); \
    const bfloat128 s1b_ = v_bf16_shuffle_b(d1b_, sh_sc, 0, d1b_); \
    const bfloat128 sca_bf_ = v_bf16_shuffle_vb(d2a_, sh_sc, 0, s1a_, ms_odd, 0); \
    const bfloat128 scb_bf_ = v_bf16_shuffle_vb(d2b_, sh_sc, 0, s1b_, ms_odd, 0); \
    uchar256 loa_, hia_, lob_, hib_; \
    G2M_MXFP4_UNPACK_ASH((PKA), loa_, hia_); \
    G2M_MXFP4_UNPACK_ASH((PKB), lob_, hib_); \
    const bfloat128_pair_t lpa_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&loa_)); \
    const bfloat128_pair_t hpa_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&hia_)); \
    const bfloat128_pair_t lpb_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&lob_)); \
    const bfloat128_pair_t hpb_ = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&hib_)); \
    const bfloat128 a0_ = lpa_.v1 * sca_bf_; \
    const bfloat128 a1_ = hpa_.v1 * sca_bf_; \
    const bfloat128 a2_ = lpa_.v2 * sca_bf_; \
    const bfloat128 a3_ = hpa_.v2 * sca_bf_; \
    const bfloat128 b0_ = lpb_.v1 * scb_bf_; \
    const bfloat128 b1_ = hpb_.v1 * scb_bf_; \
    const bfloat128 b2_ = lpb_.v2 * scb_bf_; \
    const bfloat128 b3_ = hpb_.v2 * scb_bf_; \
    minifloat256 m01a_ = v_convert_bf16_to_f8_b(a0_, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    minifloat256 m23a_ = v_convert_bf16_to_f8_b(a2_, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    minifloat256 m01b_ = v_convert_bf16_to_f8_b(b0_, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    minifloat256 m23b_ = v_convert_bf16_to_f8_b(b2_, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    m01a_ = v_convert_bf16_to_f8_b(a1_, 1, SW_RHNE | SW_CLIP_FP, m01a_); \
    m23a_ = v_convert_bf16_to_f8_b(a3_, 1, SW_RHNE | SW_CLIP_FP, m23a_); \
    m01b_ = v_convert_bf16_to_f8_b(b1_, 1, SW_RHNE | SW_CLIP_FP, m01b_); \
    m23b_ = v_convert_bf16_to_f8_b(b3_, 1, SW_RHNE | SW_CLIP_FP, m23b_); \
    const ushort128 u01a_ = *((const ushort128*)&m01a_), u23a_ = *((const ushort128*)&m23a_); \
    const ushort128 u01b_ = *((const ushort128*)&m01b_), u23b_ = *((const ushort128*)&m23b_); \
    const ushort128 p01a_ = v_u16_mov_dual_group_all_b(u01a_, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0); \
    const ushort128 p23a_ = v_u16_mov_dual_group_all_b(u23a_, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0); \
    const ushort128 p01b_ = v_u16_mov_dual_group_all_b(u01b_, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0); \
    const ushort128 p23b_ = v_u16_mov_dual_group_all_b(u23b_, 0xffffffff, 0, 0, 1, 1, MkWrA(3, 3, 3, 3), 0); \
    ushort128 o0a_ = v_u16_shuffle_b(p01a_, sh_z2, 0, p01a_); \
    ushort128 o0b_ = v_u16_shuffle_b(p01b_, sh_z2, 0, p01b_); \
    o0a_ = v_u16_shuffle_vb(p23a_, sh_z2, 0, o0a_, m_odd16, 0); \
    o0b_ = v_u16_shuffle_vb(p23b_, sh_z2, 0, o0b_, m_odd16, 0); \
    const ushort128 q01a_ = v_u16_mov_dual_group_all_b(u01a_, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0); \
    const ushort128 q23a_ = v_u16_mov_dual_group_all_b(u23a_, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0); \
    const ushort128 q01b_ = v_u16_mov_dual_group_all_b(u01b_, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0); \
    const ushort128 q23b_ = v_u16_mov_dual_group_all_b(u23b_, 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0); \
    ushort128 o1a_ = v_u16_shuffle_b(q01a_, sh_z2, 0, q01a_); \
    ushort128 o1b_ = v_u16_shuffle_b(q01b_, sh_z2, 0, q01b_); \
    o1a_ = v_u16_shuffle_vb(q23a_, sh_z2, 0, o1a_, m_odd16, 0); \
    o1b_ = v_u16_shuffle_vb(q23b_, sh_z2, 0, o1b_, m_odd16, 0); \
    int5 oca_ = {0, (JA), (GA), 0, 0}, ocb_ = {0, (JB), (GB), 0, 0}; \
    v_u8_st_tnsr(oca_, kv_out, *((const uchar256*)&o0a_)); oca_[0] = 256; \
    v_u8_st_tnsr(ocb_, kv_out, *((const uchar256*)&o0b_)); ocb_[0] = 256; \
    v_u8_st_tnsr(oca_, kv_out, *((const uchar256*)&o1a_)); \
    v_u8_st_tnsr(ocb_, kv_out, *((const uchar256*)&o1b_)); \
} while (0)

#define STORE_ZERO_F8_ROW(J_OUT, G_OUT) do { \
    const uchar256 zrow_ = (uchar256)0; \
    int5 ocz_ = {0, (J_OUT), (G_OUT), 0, 0}; \
    v_u8_st_tnsr(ocz_, kv_out, zrow_); ocz_[0] = 256; \
    v_u8_st_tnsr(ocz_, kv_out, zrow_); \
} while (0)

void main(tensor win_kv, tensor cmp_kv, tensor cmp_sc, tensor c_idxs, tensor pos_buf,
          tensor q_in, tensor kv_out, tensor q_out, tensor q_scale,
          int mode, int p1, int sf_sb)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    // mode == 0: Pack shared 256-row linear BF16 window KV -> FP8_143 kv_out [512, 256, 1] (4-way lockstep!)
    if (mode == 0) {
        const int ws = p1 & 1023;
        const int linear_win = (p1 >> 16) & 1;
        const int win_cap = get_dim_size(win_kv, 1);
        const int mask = win_cap - 1;
        const int is_pow2 = (win_cap > 0) && ((win_cap & mask) == 0);
        int5 pc = {0, 0, 0, 0, 0};
        const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
        const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
        const int n_win = (pos0 + 127) - w_lo + 1;
        for (int j = start[0]; j < end[0]; ++j) {
            if (j < n_win) {
                const int p = w_lo + j;
                const int src_slot = linear_win ? (ws + p - pos0) : (is_pow2 ? (p & mask) : (p % win_cap));
                const int src_b = linear_win ? 0 : sf_sb;
                int5 ic = {0, src_slot, src_b, 0, 0};
                const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS); ic[0] = 128;
                const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS); ic[0] = 256;
                const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS); ic[0] = 384;
                const bfloat128 v3 = v_bf16_ld_tnsr_b(ic, win_kv, SW_L0CS);
                uchar256 r0, r1, r2, r3;
                BF16_TO_F8_LO128_X4(r0, r1, r2, r3, v0, v1, v2, v3);
                r0 = v_u8_mov_dual_group_b(r1, 0xffffffff, 0, 2, MkWr(1, 1), r0);
                r2 = v_u8_mov_dual_group_b(r3, 0xffffffff, 0, 2, MkWr(1, 1), r2);
                r0 = v_u8_mov_dual_group_b(r1, 0xffffffff, 1, 3, MkWr(1, 1), r0);
                r2 = v_u8_mov_dual_group_b(r3, 0xffffffff, 1, 3, MkWr(1, 1), r2);
                int5 oc = {0, j, 0, 0, 0};
                v_u8_st_tnsr(oc, kv_out, r0); oc[0] = 256;
                v_u8_st_tnsr(oc, kv_out, r2);
            } else {
                STORE_ZERO_F8_ROW(j, 0);
            }
        }
        return;
    }

    // mode == 2: Linear 24-TPC MXFP4 -> FP8_143 pre-unpack of [0..p1-1] into kv_out [512, cap_rows, 1] (bit-exact!)
    if (mode == 2) {
        const int clen = p1;
        if (clen <= 0) return;
        const ushort128 l16 = (ushort128)read_lane_id_2b_b();
        const ushort128 s_idx = l16 >> 2;
        const ushort128 sh_sc_lo = s_idx >> 1;
        const ushort128 sh_sc_u16 = (sh_sc_lo | (sh_sc_lo << 8)) | (ushort128)0x8080;
        const uchar256 sh_sc = *((const uchar256*)&sh_sc_u16);
        const bool128 ms_odd = v_u16_cmp_eq_b(s_idx & (ushort128)1, (unsigned short)1);

        const ushort128 l32 = l16 & (ushort128)31;
        const ushort128 dg_odd = (l16 >> 5) & (ushort128)1;
        const ushort128 z2_lo = (l32 >> 1) | (dg_odd << 5);
        const ushort128 z2_u16 = (z2_lo | (z2_lo << 8)) | (ushort128)0x8080;
        const uchar256 sh_z2 = *((const uchar256*)&z2_u16);
        const bool128 m_odd16 = v_u16_cmp_eq_b(l16 & (ushort128)1, (unsigned short)1);

        const int rows_per_tpc = (clen + 23) / 24;
        for (int tp = start[0]; tp < end[0]; ++tp) {
            const int r0 = tp * rows_per_tpc;
            int r1 = r0 + rows_per_tpc;
            if (r1 > clen) r1 = clen;
            if (r0 >= r1) continue;
            int r = r0;
            const int r_vec_end = r0 + ((r1 - r0) & ~3);
#pragma loop_unroll(1)
            for (; r < r_vec_end; r += 4) {
                int5 dc0 = {0, r + 0, sf_sb, 0, 0}, dc1 = {0, r + 1, sf_sb, 0, 0};
                int5 dc2 = {0, r + 2, sf_sb, 0, 0}, dc3 = {0, r + 3, sf_sb, 0, 0};
                const uchar256 pk0 = v_u8_ld_tnsr_b(dc0, cmp_kv, SW_L0CS), sc0 = v_u8_ld_tnsr_b(dc0, cmp_sc, SW_L0CS);
                const uchar256 pk1 = v_u8_ld_tnsr_b(dc1, cmp_kv, SW_L0CS), sc1 = v_u8_ld_tnsr_b(dc1, cmp_sc, SW_L0CS);
                const uchar256 pk2 = v_u8_ld_tnsr_b(dc2, cmp_kv, SW_L0CS), sc2 = v_u8_ld_tnsr_b(dc2, cmp_sc, SW_L0CS);
                const uchar256 pk3 = v_u8_ld_tnsr_b(dc3, cmp_kv, SW_L0CS), sc3 = v_u8_ld_tnsr_b(dc3, cmp_sc, SW_L0CS);
                UNPACK_F4_FP8_PAIR(pk0, sc0, r + 0, 0, pk1, sc1, r + 1, 0);
                UNPACK_F4_FP8_PAIR(pk2, sc2, r + 2, 0, pk3, sc3, r + 3, 0);
            }
            for (; r < r1; ++r) {
                int5 dc = {0, r, sf_sb, 0, 0};
                UNPACK_F4_FP8_ONE(v_u8_ld_tnsr_b(dc, cmp_kv, SW_L0CS), v_u8_ld_tnsr_b(dc, cmp_sc, SW_L0CS), r, 0);
            }
        }
        return;
    }

    // mode == 1 or 3: Part A — 4-Head Lockstep BF16 Q -> FP8_143 q_out + q_scale [4, 16, W] with ZERO CSE VLM spills!
    // Opaque z_cse prevents LLVM from CSE-caching Pass 1 q_in loads into VLM while keeping Pass 2 100% L0-hot!
    {
        const int q4_start = start[0] >> 5;
        const int q4_end = end[0] >> 5;
        const int z_cse = (p1 == -999999) ? 1 : 0;
        const int64 ln_init = (int64)read_lane_id_4b_b();
        const bool64 is_l1 = v_i32_cmp_eq_b(ln_init, 1);
        const bool64 is_l2 = v_i32_cmp_eq_b(ln_init, 2);
        const bool64 is_l3 = v_i32_cmp_eq_b(ln_init, 3);
#pragma loop_unroll(1)
        for (int q4 = q4_start; q4 < q4_end; ++q4) {
            const int t = q4 >> 4;
            const int h4 = q4 & 15;
            const int h = h4 << 2;
            bfloat128 m0 = (bfloat128)0, m1 = (bfloat128)0, m2 = (bfloat128)0, m3 = (bfloat128)0;
#pragma loop_unroll(1)
            for (int c = 0; c < 4; ++c) {
                const int d = c << 7;
                int5 c0 = {d, h + 0, t, 0, 0}, c1 = {d, h + 1, t, 0, 0};
                int5 c2 = {d, h + 2, t, 0, 0}, c3 = {d, h + 3, t, 0, 0};
                m0 = v_bf16_max_b(m0, v_bf16_abs_b(v_bf16_ld_tnsr_b(c0, q_in)));
                m1 = v_bf16_max_b(m1, v_bf16_abs_b(v_bf16_ld_tnsr_b(c1, q_in)));
                m2 = v_bf16_max_b(m2, v_bf16_abs_b(v_bf16_ld_tnsr_b(c2, q_in)));
                m3 = v_bf16_max_b(m3, v_bf16_abs_b(v_bf16_ld_tnsr_b(c3, q_in)));
            }
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(m0);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(m1);
            const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(m2);
            const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(m3);
            float64 am0 = v_f32_max_b(f0.v1, f0.v2), am1 = v_f32_max_b(f1.v1, f1.v2);
            float64 am2 = v_f32_max_b(f2.v1, f2.v2), am3 = v_f32_max_b(f3.v1, f3.v2);
            PK_MAX64_X4(am0, am1, am2, am3);

            const bool64 z0 = v_f32_cmp_leq_b(am0, 1.0e-30f);
            const bool64 z1 = v_f32_cmp_leq_b(am1, 1.0e-30f);
            const bool64 z2 = v_f32_cmp_leq_b(am2, 1.0e-30f);
            const bool64 z3 = v_f32_cmp_leq_b(am3, 1.0e-30f);
            float64 r0, r1, r2, r3;
            PK_RECIP_X4(r0, r1, r2, r3,
                        v_f32_max_b(am0, 1.0e-30f), v_f32_max_b(am1, 1.0e-30f),
                        v_f32_max_b(am2, 1.0e-30f), v_f32_max_b(am3, 1.0e-30f));
            const float64 iv0 = v_f32_mov_vb((float64)0.0f, 0, 239.0f * r0, z0, 0);
            const float64 iv1 = v_f32_mov_vb((float64)0.0f, 0, 239.0f * r1, z1, 0);
            const float64 iv2 = v_f32_mov_vb((float64)0.0f, 0, 239.0f * r2, z2, 0);
            const float64 iv3 = v_f32_mov_vb((float64)0.0f, 0, 239.0f * r3, z3, 0);
            const bfloat128 ib0 = v_convert_f32_to_bf16_all_b((float64_pair_t){iv0, iv0});
            const bfloat128 ib1 = v_convert_f32_to_bf16_all_b((float64_pair_t){iv1, iv1});
            const bfloat128 ib2 = v_convert_f32_to_bf16_all_b((float64_pair_t){iv2, iv2});
            const bfloat128 ib3 = v_convert_f32_to_bf16_all_b((float64_pair_t){iv3, iv3});
            const float64 iq0 = v_convert_bf16_to_f32_all_b(ib0).v1;
            const float64 iq1 = v_convert_bf16_to_f32_all_b(ib1).v1;
            const float64 iq2 = v_convert_bf16_to_f32_all_b(ib2).v1;
            const float64 iq3 = v_convert_bf16_to_f32_all_b(ib3).v1;
            float64 s0, s1, s2, s3;
            PK_RECIP_X4(s0, s1, s2, s3,
                        v_f32_max_b(iq0, 1.0e-30f), v_f32_max_b(iq1, 1.0e-30f),
                        v_f32_max_b(iq2, 1.0e-30f), v_f32_max_b(iq3, 1.0e-30f));
            float64 qsc_v = v_f32_mov_vb((float64)1.0f, 0, s0, z0, 0);
            qsc_v = v_f32_mov_vb(v_f32_mov_vb((float64)1.0f, 0, s1, z1, 0), 0, qsc_v, is_l1, 0);
            qsc_v = v_f32_mov_vb(v_f32_mov_vb((float64)1.0f, 0, s2, z2, 0), 0, qsc_v, is_l2, 0);
            qsc_v = v_f32_mov_vb(v_f32_mov_vb((float64)1.0f, 0, s3, z3, 0), 0, qsc_v, is_l3, 0);
            int5 sc = {0, h4, t, 0, 0};
            v_f32_st_tnsr(sc, q_scale, qsc_v);

            // Pass 2: 2-head x 2-half = 4-wide lockstep L0-hot reload -> FP8_143 pack & store (-8 VRF -> EXACT (0,0) spills!)
#pragma loop_unroll(1)
            for (int hp = 0; hp < 2; ++hp) {
                const int d0 = (hp << 8) + z_cse;
                const int d1 = d0 + 128;
                // Heads h+0 and h+1 (lo+hi together = 4-wide lockstep!)
                {
                    int5 a0c = {d0, h + 0, t, 0, 0}, b0c = {d1, h + 0, t, 0, 0};
                    int5 a1c = {d0, h + 1, t, 0, 0}, b1c = {d1, h + 1, t, 0, 0};
                    const bfloat128 x0 = v_bf16_ld_tnsr_b(a0c, q_in) * ib0;
                    const bfloat128 y0 = v_bf16_ld_tnsr_b(b0c, q_in) * ib0;
                    const bfloat128 x1 = v_bf16_ld_tnsr_b(a1c, q_in) * ib1;
                    const bfloat128 y1 = v_bf16_ld_tnsr_b(b1c, q_in) * ib1;
                    uchar256 lo0, hi0, lo1, hi1;
                    BF16_TO_F8_LO128_X4(lo0, hi0, lo1, hi1, x0, y0, x1, y1);
                    lo0 = v_u8_mov_dual_group_b(hi0, 0xffffffff, 0, 2, MkWr(1, 1), lo0);
                    lo1 = v_u8_mov_dual_group_b(hi1, 0xffffffff, 0, 2, MkWr(1, 1), lo1);
                    lo0 = v_u8_mov_dual_group_b(hi0, 0xffffffff, 1, 3, MkWr(1, 1), lo0);
                    lo1 = v_u8_mov_dual_group_b(hi1, 0xffffffff, 1, 3, MkWr(1, 1), lo1);
                    v_u8_st_tnsr(a0c, q_out, lo0); v_u8_st_tnsr(a1c, q_out, lo1);
                }
                // Heads h+2 and h+3 (lo+hi together = 4-wide lockstep!)
                {
                    int5 a2c = {d0, h + 2, t, 0, 0}, b2c = {d1, h + 2, t, 0, 0};
                    int5 a3c = {d0, h + 3, t, 0, 0}, b3c = {d1, h + 3, t, 0, 0};
                    const bfloat128 x2 = v_bf16_ld_tnsr_b(a2c, q_in) * ib2;
                    const bfloat128 y2 = v_bf16_ld_tnsr_b(b2c, q_in) * ib2;
                    const bfloat128 x3 = v_bf16_ld_tnsr_b(a3c, q_in) * ib3;
                    const bfloat128 y3 = v_bf16_ld_tnsr_b(b3c, q_in) * ib3;
                    uchar256 lo2, hi2, lo3, hi3;
                    BF16_TO_F8_LO128_X4(lo2, hi2, lo3, hi3, x2, y2, x3, y3);
                    lo2 = v_u8_mov_dual_group_b(hi2, 0xffffffff, 0, 2, MkWr(1, 1), lo2);
                    lo3 = v_u8_mov_dual_group_b(hi3, 0xffffffff, 0, 2, MkWr(1, 1), lo3);
                    lo2 = v_u8_mov_dual_group_b(hi2, 0xffffffff, 1, 3, MkWr(1, 1), lo2);
                    lo3 = v_u8_mov_dual_group_b(hi3, 0xffffffff, 1, 3, MkWr(1, 1), lo3);
                    v_u8_st_tnsr(a2c, q_out, lo2); v_u8_st_tnsr(a3c, q_out, lo3);
                }
            }
        }
    }

    // mode == 3: Part B — Fast 4-row unrolled 2-vector FP8_143 gather from pre-unpacked cmp_kv_f8 (slot 0: win_kv)!
    if (mode == 3) {
        const int t_off = p1;
        int pp = start[0];
        const int pp_end = end[0];
        const int pp_vec_end = start[0] + ((pp_end - start[0]) & ~3);
#pragma loop_unroll(1)
        for (; pp < pp_vec_end; pp += 4) {
            const int g0 = pp >> 9,       j0 = pp & 511;
            const int g1 = (pp + 1) >> 9, j1 = (pp + 1) & 511;
            const int g2 = (pp + 2) >> 9, j2 = (pp + 2) & 511;
            const int g3 = (pp + 3) >> 9, j3 = (pp + 3) & 511;
            int5 ic0 = {j0, t_off + g0, 0, 0, 0};
            int5 ic1 = {j1, t_off + g1, 0, 0, 0};
            int5 ic2 = {j2, t_off + g2, 0, 0, 0};
            int5 ic3 = {j3, t_off + g3, 0, 0, 0};
            const int cs0 = s_i32_ld_g((__global__ int*)gen_addr(ic0, c_idxs));
            const int cs1 = s_i32_ld_g((__global__ int*)gen_addr(ic1, c_idxs));
            const int cs2 = s_i32_ld_g((__global__ int*)gen_addr(ic2, c_idxs));
            const int cs3 = s_i32_ld_g((__global__ int*)gen_addr(ic3, c_idxs));
            if ((cs0 | cs1 | cs2 | cs3) >= 0) {
                int5 d0 = {0, cs0, 0, 0, 0}, d1 = {0, cs1, 0, 0, 0};
                int5 d2 = {0, cs2, 0, 0, 0}, d3 = {0, cs3, 0, 0, 0};
                const uchar256 a0 = v_u8_ld_tnsr_b(d0, win_kv); d0[0] = 256;
                const uchar256 a1 = v_u8_ld_tnsr_b(d1, win_kv); d1[0] = 256;
                const uchar256 a2 = v_u8_ld_tnsr_b(d2, win_kv); d2[0] = 256;
                const uchar256 a3 = v_u8_ld_tnsr_b(d3, win_kv); d3[0] = 256;
                const uchar256 b0 = v_u8_ld_tnsr_b(d0, win_kv);
                const uchar256 b1 = v_u8_ld_tnsr_b(d1, win_kv);
                const uchar256 b2 = v_u8_ld_tnsr_b(d2, win_kv);
                const uchar256 b3 = v_u8_ld_tnsr_b(d3, win_kv);
                int5 o0 = {0, j0, g0, 0, 0}, o1 = {0, j1, g1, 0, 0};
                int5 o2 = {0, j2, g2, 0, 0}, o3 = {0, j3, g3, 0, 0};
                v_u8_st_tnsr(o0, kv_out, a0); o0[0] = 256;
                v_u8_st_tnsr(o1, kv_out, a1); o1[0] = 256;
                v_u8_st_tnsr(o2, kv_out, a2); o2[0] = 256;
                v_u8_st_tnsr(o3, kv_out, a3); o3[0] = 256;
                v_u8_st_tnsr(o0, kv_out, b0);
                v_u8_st_tnsr(o1, kv_out, b1);
                v_u8_st_tnsr(o2, kv_out, b2);
                v_u8_st_tnsr(o3, kv_out, b3);
            } else {
                if (cs0 >= 0) {
                    int5 dc = {0, cs0, 0, 0, 0}, oc = {0, j0, g0, 0, 0};
                    const uchar256 va = v_u8_ld_tnsr_b(dc, win_kv); dc[0] = 256;
                    const uchar256 vb = v_u8_ld_tnsr_b(dc, win_kv);
                    v_u8_st_tnsr(oc, kv_out, va); oc[0] = 256; v_u8_st_tnsr(oc, kv_out, vb);
                } else { STORE_ZERO_F8_ROW(j0, g0); }
                if (cs1 >= 0) {
                    int5 dc = {0, cs1, 0, 0, 0}, oc = {0, j1, g1, 0, 0};
                    const uchar256 va = v_u8_ld_tnsr_b(dc, win_kv); dc[0] = 256;
                    const uchar256 vb = v_u8_ld_tnsr_b(dc, win_kv);
                    v_u8_st_tnsr(oc, kv_out, va); oc[0] = 256; v_u8_st_tnsr(oc, kv_out, vb);
                } else { STORE_ZERO_F8_ROW(j1, g1); }
                if (cs2 >= 0) {
                    int5 dc = {0, cs2, 0, 0, 0}, oc = {0, j2, g2, 0, 0};
                    const uchar256 va = v_u8_ld_tnsr_b(dc, win_kv); dc[0] = 256;
                    const uchar256 vb = v_u8_ld_tnsr_b(dc, win_kv);
                    v_u8_st_tnsr(oc, kv_out, va); oc[0] = 256; v_u8_st_tnsr(oc, kv_out, vb);
                } else { STORE_ZERO_F8_ROW(j2, g2); }
                if (cs3 >= 0) {
                    int5 dc = {0, cs3, 0, 0, 0}, oc = {0, j3, g3, 0, 0};
                    const uchar256 va = v_u8_ld_tnsr_b(dc, win_kv); dc[0] = 256;
                    const uchar256 vb = v_u8_ld_tnsr_b(dc, win_kv);
                    v_u8_st_tnsr(oc, kv_out, va); oc[0] = 256; v_u8_st_tnsr(oc, kv_out, vb);
                } else { STORE_ZERO_F8_ROW(j3, g3); }
            }
        }
        for (int pt = pp_vec_end; pt < pp_end; ++pt) {
            const int g = pt >> 9, j = pt & 511;
            int5 ic = {j, t_off + g, 0, 0, 0};
            const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
            if (cs >= 0) {
                int5 dc = {0, cs, 0, 0, 0}, oc = {0, j, g, 0, 0};
                const uchar256 va = v_u8_ld_tnsr_b(dc, win_kv); dc[0] = 256;
                const uchar256 vb = v_u8_ld_tnsr_b(dc, win_kv);
                v_u8_st_tnsr(oc, kv_out, va); oc[0] = 256; v_u8_st_tnsr(oc, kv_out, vb);
            } else {
                STORE_ZERO_F8_ROW(j, g);
            }
        }
        return;
    }

    // mode == 1: Part B — Interleaved 4-row upfront MXFP4 -> FP8_143 direct unpack (8 zip ops, 2 stores, 0 spills!)
    const ushort128 l16 = (ushort128)read_lane_id_2b_b();
    const ushort128 s_idx = l16 >> 2;
    const ushort128 sh_sc_lo = s_idx >> 1;
    const ushort128 sh_sc_u16 = (sh_sc_lo | (sh_sc_lo << 8)) | (ushort128)0x8080;
    const uchar256 sh_sc = *((const uchar256*)&sh_sc_u16);
    const bool128 ms_odd = v_u16_cmp_eq_b(s_idx & (ushort128)1, (unsigned short)1);

    const ushort128 l32 = l16 & (ushort128)31;
    const ushort128 dg_odd = (l16 >> 5) & (ushort128)1;
    const ushort128 z2_lo = (l32 >> 1) | (dg_odd << 5);
    const ushort128 z2_u16 = (z2_lo | (z2_lo << 8)) | (ushort128)0x8080;
    const uchar256 sh_z2 = *((const uchar256*)&z2_u16);
    const bool128 m_odd16 = v_u16_cmp_eq_b(l16 & (ushort128)1, (unsigned short)1);

    const int t_off = p1;
    int pp = start[0];
    const int pp_end = end[0];
    const int pp_vec_end = start[0] + ((pp_end - start[0]) & ~3);
#pragma loop_unroll(1)
    for (; pp < pp_vec_end; pp += 4) {
        const int g0 = pp >> 9,       j0 = pp & 511;
        const int g1 = (pp + 1) >> 9, j1 = (pp + 1) & 511;
        const int g2 = (pp + 2) >> 9, j2 = (pp + 2) & 511;
        const int g3 = (pp + 3) >> 9, j3 = (pp + 3) & 511;
        int5 ic0 = {j0, t_off + g0, 0, 0, 0};
        int5 ic1 = {j1, t_off + g1, 0, 0, 0};
        int5 ic2 = {j2, t_off + g2, 0, 0, 0};
        int5 ic3 = {j3, t_off + g3, 0, 0, 0};
        const int cs0 = s_i32_ld_g((__global__ int*)gen_addr(ic0, c_idxs));
        const int cs1 = s_i32_ld_g((__global__ int*)gen_addr(ic1, c_idxs));
        const int cs2 = s_i32_ld_g((__global__ int*)gen_addr(ic2, c_idxs));
        const int cs3 = s_i32_ld_g((__global__ int*)gen_addr(ic3, c_idxs));
        if ((cs0 | cs1 | cs2 | cs3) >= 0) {
            int5 dc0 = {0, cs0, sf_sb, 0, 0}, dc1 = {0, cs1, sf_sb, 0, 0};
            int5 dc2 = {0, cs2, sf_sb, 0, 0}, dc3 = {0, cs3, sf_sb, 0, 0};
            const uchar256 pk0 = v_u8_ld_tnsr_b(dc0, cmp_kv), sc0 = v_u8_ld_tnsr_b(dc0, cmp_sc);
            const uchar256 pk1 = v_u8_ld_tnsr_b(dc1, cmp_kv), sc1 = v_u8_ld_tnsr_b(dc1, cmp_sc);
            const uchar256 pk2 = v_u8_ld_tnsr_b(dc2, cmp_kv), sc2 = v_u8_ld_tnsr_b(dc2, cmp_sc);
            const uchar256 pk3 = v_u8_ld_tnsr_b(dc3, cmp_kv), sc3 = v_u8_ld_tnsr_b(dc3, cmp_sc);
            UNPACK_F4_FP8_PAIR(pk0, sc0, j0, g0, pk1, sc1, j1, g1);
            UNPACK_F4_FP8_PAIR(pk2, sc2, j2, g2, pk3, sc3, j3, g3);
        } else {
            if (cs0 >= 0) {
                int5 dc = {0, cs0, sf_sb, 0, 0};
                UNPACK_F4_FP8_ONE(v_u8_ld_tnsr_b(dc, cmp_kv), v_u8_ld_tnsr_b(dc, cmp_sc), j0, g0);
            } else { STORE_ZERO_F8_ROW(j0, g0); }
            if (cs1 >= 0) {
                int5 dc = {0, cs1, sf_sb, 0, 0};
                UNPACK_F4_FP8_ONE(v_u8_ld_tnsr_b(dc, cmp_kv), v_u8_ld_tnsr_b(dc, cmp_sc), j1, g1);
            } else { STORE_ZERO_F8_ROW(j1, g1); }
            if (cs2 >= 0) {
                int5 dc = {0, cs2, sf_sb, 0, 0};
                UNPACK_F4_FP8_ONE(v_u8_ld_tnsr_b(dc, cmp_kv), v_u8_ld_tnsr_b(dc, cmp_sc), j2, g2);
            } else { STORE_ZERO_F8_ROW(j2, g2); }
            if (cs3 >= 0) {
                int5 dc = {0, cs3, sf_sb, 0, 0};
                UNPACK_F4_FP8_ONE(v_u8_ld_tnsr_b(dc, cmp_kv), v_u8_ld_tnsr_b(dc, cmp_sc), j3, g3);
            } else { STORE_ZERO_F8_ROW(j3, g3); }
        }
    }
    for (int pt = pp_vec_end; pt < pp_end; ++pt) {
        const int g = pt >> 9, j = pt & 511;
        int5 ic = {j, t_off + g, 0, 0, 0};
        const int cs = s_i32_ld_g((__global__ int*)gen_addr(ic, c_idxs));
        if (cs >= 0) {
            int5 dc = {0, cs, sf_sb, 0, 0};
            UNPACK_F4_FP8_ONE(v_u8_ld_tnsr_b(dc, cmp_kv), v_u8_ld_tnsr_b(dc, cmp_sc), j, g);
        } else {
            STORE_ZERO_F8_ROW(j, g);
        }
    }
}
