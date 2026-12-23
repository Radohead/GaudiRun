// DSV4.1f V1-1 Phase B Zero-VLM-Spill (0,0) 2-Head x 2-Chunk (= 4-Wide Lockstep!) Fused FP8_143 Split SRAM Softmax!
//   - Outer loop processes 2 heads at a time (pair=0,1 inside 4-head quad) -> only 7 live VRF (rv, nm0..1, vs0..1, o0..1)!
//   - Inner Pass 2 runs 2 heads x 2 chunks in 4-wide lockstep (EXP2_QUAD_X128 + F32_64_TO_DG0_X4) with ZERO DG rotations,
//     ZERO inner branches, ZERO VLM arrays, peak ~20 VRF -> EXACT (0, 0) VLM spills!
//   - Degree-3 minimax exp2 on [-0.5, 0.5] (max err 1.5e-4, 400x finer than FP8_143 0.0625 step!).
//
// Tensors (TPC dim 0 fastest):
//   0: s_win     f32 [256, 64, W]
//   1: s_cmp     f32 [512, 64, W]
//   2: attn_sink f32 [64]
//   3: c_idxs    i32 [512, 128]
//   4: pos_buf   i32 [1]
//   5: q_scale   f32 [4, 16, W]
//   6: p_win     u8  [256, 64, W]
//   7: p_cmp     u8  [512, 64, W]
//   8: o_scale   f32 [4, 16, W]
// Index space: [16 * W] (aligned 4-head quads: t = qq >> 4, h4 = qq & 15, h = h4 << 2).
// Params: t_base, win_size (ws | (w_min << 10)), scale (kAttnScale).
#include "g2m_math_gaudi2.h"

__local__ float loc_sink[64];
__local__ float loc_sink_l2[64];

// 4-wide lockstep 128 * 2^T for T <= 0 (-134.0f maps masked lanes to exact +0.0f; minimax deg-3 on [-0.5, 0.5]).
#define EXP2_QUAD_X128(E0, E1, E2, E3, T0, T1, T2, T3) do {                                    \
    float64 f0_ = v_f32_max_b((T0), -134.0f);                                                  \
    float64 f1_ = v_f32_max_b((T1), -134.0f);                                                  \
    float64 f2_ = v_f32_max_b((T2), -134.0f);                                                  \
    float64 f3_ = v_f32_max_b((T3), -134.0f);                                                  \
    const int64 n0_ = v_convert_f32_to_i32_b(f0_, SW_RHNE);                                    \
    const int64 n1_ = v_convert_f32_to_i32_b(f1_, SW_RHNE);                                    \
    const int64 n2_ = v_convert_f32_to_i32_b(f2_, SW_RHNE);                                    \
    const int64 n3_ = v_convert_f32_to_i32_b(f3_, SW_RHNE);                                    \
    f0_ -= v_convert_i32_to_f32_b(n0_, 0);                                                     \
    f1_ -= v_convert_i32_to_f32_b(n1_, 0);                                                     \
    f2_ -= v_convert_i32_to_f32_b(n2_, 0);                                                     \
    f3_ -= v_convert_i32_to_f32_b(n3_, 0);                                                     \
    float64 p0_ = f0_ * 0.055801108f + 0.240226507f;                                           \
    float64 p1_ = f1_ * 0.055801108f + 0.240226507f;                                           \
    float64 p2_ = f2_ * 0.055801108f + 0.240226507f;                                           \
    float64 p3_ = f3_ * 0.055801108f + 0.240226507f;                                           \
    p0_ = v_f32_mac_b(p0_, f0_, 0.693147181f); p1_ = v_f32_mac_b(p1_, f1_, 0.693147181f);      \
    p2_ = v_f32_mac_b(p2_, f2_, 0.693147181f); p3_ = v_f32_mac_b(p3_, f3_, 0.693147181f);      \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);         p1_ = v_f32_mac_b(p1_, f1_, 1.0f);              \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);         p3_ = v_f32_mac_b(p3_, f3_, 1.0f);              \
    (E0) = p0_ * as_float64((n0_ + 134) << 23);                                                \
    (E1) = p1_ * as_float64((n1_ + 134) << 23);                                                \
    (E2) = p2_ * as_float64((n2_ + 134) << 23);                                                \
    (E3) = p3_ * as_float64((n3_ + 134) << 23);                                                \
} while (0)

#define EXP2_PAIR_X128(E0, E1, T0, T1) do {                                                    \
    float64 f0_ = v_f32_max_b((T0), -134.0f);                                                  \
    float64 f1_ = v_f32_max_b((T1), -134.0f);                                                  \
    const int64 n0_ = v_convert_f32_to_i32_b(f0_, SW_RHNE);                                    \
    const int64 n1_ = v_convert_f32_to_i32_b(f1_, SW_RHNE);                                    \
    f0_ -= v_convert_i32_to_f32_b(n0_, 0);                                                     \
    f1_ -= v_convert_i32_to_f32_b(n1_, 0);                                                     \
    float64 p0_ = f0_ * 0.055801108f + 0.240226507f;                                           \
    float64 p1_ = f1_ * 0.055801108f + 0.240226507f;                                           \
    p0_ = v_f32_mac_b(p0_, f0_, 0.693147181f); p1_ = v_f32_mac_b(p1_, f1_, 0.693147181f);      \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);         p1_ = v_f32_mac_b(p1_, f1_, 1.0f);              \
    (E0) = p0_ * as_float64((n0_ + 134) << 23);                                                \
    (E1) = p1_ * as_float64((n1_ + 134) << 23);                                                \
} while (0)

// 2-head lockstep 64-lane F32 max/sum using rematerializable immediates 0x80..0x87 -> EXACT (0, 0) VLM spills!
#define MAX64_X2(V0, V1) do {                                                                  \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (V0) = v_f32_max_b((V0), v_f32_mov_group_b((V0), 0xffffffff, 63, 0));                      \
    (V1) = v_f32_max_b((V1), v_f32_mov_group_b((V1), 0xffffffff, 63, 0));                      \
    float64 a0_ = v_f32_max_b(v_f32_shuffle_b((V0), (uchar256)0x80, 0, (V0)), v_f32_shuffle_b((V0), (uchar256)0x81, 0, (V0))); \
    float64 a1_ = v_f32_max_b(v_f32_shuffle_b((V1), (uchar256)0x80, 0, (V1)), v_f32_shuffle_b((V1), (uchar256)0x81, 0, (V1))); \
    a0_ = v_f32_max_b(a0_, v_f32_max_b(v_f32_shuffle_b((V0), (uchar256)0x82, 0, (V0)), v_f32_shuffle_b((V0), (uchar256)0x83, 0, (V0)))); \
    a1_ = v_f32_max_b(a1_, v_f32_max_b(v_f32_shuffle_b((V1), (uchar256)0x82, 0, (V1)), v_f32_shuffle_b((V1), (uchar256)0x83, 0, (V1)))); \
    float64 b0_ = v_f32_max_b(v_f32_shuffle_b((V0), (uchar256)0x84, 0, (V0)), v_f32_shuffle_b((V0), (uchar256)0x85, 0, (V0))); \
    float64 b1_ = v_f32_max_b(v_f32_shuffle_b((V1), (uchar256)0x84, 0, (V1)), v_f32_shuffle_b((V1), (uchar256)0x85, 0, (V1))); \
    b0_ = v_f32_max_b(b0_, v_f32_max_b(v_f32_shuffle_b((V0), (uchar256)0x86, 0, (V0)), v_f32_shuffle_b((V0), (uchar256)0x87, 0, (V0)))); \
    b1_ = v_f32_max_b(b1_, v_f32_max_b(v_f32_shuffle_b((V1), (uchar256)0x86, 0, (V1)), v_f32_shuffle_b((V1), (uchar256)0x87, 0, (V1)))); \
    (V0) = v_f32_max_b(a0_, b0_);                                                              \
    (V1) = v_f32_max_b(a1_, b1_);                                                              \
} while (0)

#define SUM64_X2(V0, V1) do {                                                                  \
    (V0) += v_f32_mov_dual_group_all_b((V0), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);    \
    (V1) += v_f32_mov_dual_group_all_b((V1), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);    \
    (V0) += v_f32_mov_dual_group_all_b((V0), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);    \
    (V1) += v_f32_mov_dual_group_all_b((V1), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);    \
    (V0) += v_f32_mov_group_b((V0), 0xffffffff, 63, 0);                                        \
    (V1) += v_f32_mov_group_b((V1), 0xffffffff, 63, 0);                                        \
    float64 a0_ = v_f32_shuffle_b((V0), (uchar256)0x80, 0, (V0)) + v_f32_shuffle_b((V0), (uchar256)0x81, 0, (V0)); \
    float64 a1_ = v_f32_shuffle_b((V1), (uchar256)0x80, 0, (V1)) + v_f32_shuffle_b((V1), (uchar256)0x81, 0, (V1)); \
    a0_ += v_f32_shuffle_b((V0), (uchar256)0x82, 0, (V0)) + v_f32_shuffle_b((V0), (uchar256)0x83, 0, (V0)); \
    a1_ += v_f32_shuffle_b((V1), (uchar256)0x82, 0, (V1)) + v_f32_shuffle_b((V1), (uchar256)0x83, 0, (V1)); \
    float64 b0_ = v_f32_shuffle_b((V0), (uchar256)0x84, 0, (V0)) + v_f32_shuffle_b((V0), (uchar256)0x85, 0, (V0)); \
    float64 b1_ = v_f32_shuffle_b((V1), (uchar256)0x84, 0, (V1)) + v_f32_shuffle_b((V1), (uchar256)0x85, 0, (V1)); \
    b0_ += v_f32_shuffle_b((V0), (uchar256)0x86, 0, (V0)) + v_f32_shuffle_b((V0), (uchar256)0x87, 0, (V0)); \
    b1_ += v_f32_shuffle_b((V1), (uchar256)0x86, 0, (V1)) + v_f32_shuffle_b((V1), (uchar256)0x87, 0, (V1)); \
    (V0) = a0_ + b0_;                                                                          \
    (V1) = a1_ + b1_;                                                                          \
} while (0)

#define RECIP_X2(R0, R1, X0, X1) do {                                                          \
    float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64((X0)));                              \
    float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64((X1)));                              \
    r0_ = r0_ * v_f32_mac_b(-(X0), r0_, 2.0f); r1_ = r1_ * v_f32_mac_b(-(X1), r1_, 2.0f);      \
    r0_ = r0_ * v_f32_mac_b(-(X0), r0_, 2.0f); r1_ = r1_ * v_f32_mac_b(-(X1), r1_, 2.0f);      \
    r0_ = v_f32_mac_b(r0_, v_f32_mac_b(-(X0), r0_, 1.0f), r0_);                                \
    r1_ = v_f32_mac_b(r1_, v_f32_mac_b(-(X1), r1_, 1.0f), r1_);                                \
    (R0) = v_f32_mac_b(r0_, v_f32_mac_b(-(X0), r0_, 1.0f), r0_);                               \
    (R1) = v_f32_mac_b(r1_, v_f32_mac_b(-(X1), r1_, 1.0f), r1_);                               \
} while (0)

// 4-wide lockstep F32[64] -> 64 contiguous FP8_143 bytes directly in DG0 (SW_STRIDE_4 + SW_PACK41!)
#define F32_64_TO_DG0_X4(Q0, Q1, Q2, Q3, E0, E1, E2, E3) do {                                  \
    const minifloat256 s0_ = v_convert_f32_to_f8_b((E0), 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    const minifloat256 s1_ = v_convert_f32_to_f8_b((E1), 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    const minifloat256 s2_ = v_convert_f32_to_f8_b((E2), 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    const minifloat256 s3_ = v_convert_f32_to_f8_b((E3), 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0); \
    const uchar256 u0_ = *((const uchar256*)&s0_), u1_ = *((const uchar256*)&s1_);             \
    const uchar256 u2_ = *((const uchar256*)&s2_), u3_ = *((const uchar256*)&s3_);             \
    uchar256 p0_ = v_u8_pack_b(u0_, SW_GROUP_0 | SW_STRIDE_4, (uchar256)0);                    \
    uchar256 p1_ = v_u8_pack_b(u1_, SW_GROUP_0 | SW_STRIDE_4, (uchar256)0);                    \
    uchar256 p2_ = v_u8_pack_b(u2_, SW_GROUP_0 | SW_STRIDE_4, (uchar256)0);                    \
    uchar256 p3_ = v_u8_pack_b(u3_, SW_GROUP_0 | SW_STRIDE_4, (uchar256)0);                    \
    p0_ = v_u8_pack_b(u0_, SW_GROUP_1 | SW_STRIDE_4, p0_);                                     \
    p1_ = v_u8_pack_b(u1_, SW_GROUP_1 | SW_STRIDE_4, p1_);                                     \
    p2_ = v_u8_pack_b(u2_, SW_GROUP_1 | SW_STRIDE_4, p2_);                                     \
    p3_ = v_u8_pack_b(u3_, SW_GROUP_1 | SW_STRIDE_4, p3_);                                     \
    (Q0) = v_u8_mov_dual_group_pack_b(p0_, SW_PACK41, (uchar256)0);                            \
    (Q1) = v_u8_mov_dual_group_pack_b(p1_, SW_PACK41, (uchar256)0);                            \
    (Q2) = v_u8_mov_dual_group_pack_b(p2_, SW_PACK41, (uchar256)0);                            \
    (Q3) = v_u8_mov_dual_group_pack_b(p3_, SW_PACK41, (uchar256)0);                            \
} while (0)

// 2 heads (ha, hb) x 2 chunks (half=0: c0,c1 -> DG0,DG1; half=1: c2,c3 -> DG2,DG3) = 4-WIDE LOCKSTEP, ZERO SPILLS!
#define EMIT_256_WIN_2H(DST_TNSR, K_OUT) do {                                                  \
    uchar256 o0_ = (uchar256)0, o1_ = (uchar256)0;                                             \
_Pragma("loop_unroll(1)")                                                                      \
    for (int half_ = 0; half_ < 2; ++half_) {                                                  \
        const int k0_ = half_ << 7;                                                            \
        const int k1_ = k0_ + 64;                                                              \
        const bool64 m0_ = v_i32_cmp_less_vb(ln_init, w_valid_hi - k0_, 0, (bool64)0, v_i32_cmp_geq_b(ln_init, w_valid_lo - k0_), 0); \
        const bool64 m1_ = v_i32_cmp_less_vb(ln_init, w_valid_hi - k1_, 0, (bool64)0, v_i32_cmp_geq_b(ln_init, w_valid_lo - k1_), 0); \
        int5 ca0_ = {k0_, ha, t, 0, 0}, ca1_ = {k1_, ha, t, 0, 0};                             \
        int5 cb0_ = {k0_, hb, t, 0, 0}, cb1_ = {k1_, hb, t, 0, 0};                             \
        const float64 ta0_ = v_f32_mov_vb(v_f32_mac_b(v_f32_ld_tnsr_b(ca0_, s_win), sl2_a, nma), 0, (float64)(-134.0f), m0_, 0); \
        const float64 ta1_ = v_f32_mov_vb(v_f32_mac_b(v_f32_ld_tnsr_b(ca1_, s_win), sl2_a, nma), 0, (float64)(-134.0f), m1_, 0); \
        const float64 tb0_ = v_f32_mov_vb(v_f32_mac_b(v_f32_ld_tnsr_b(cb0_, s_win), sl2_b, nmb), 0, (float64)(-134.0f), m0_, 0); \
        const float64 tb1_ = v_f32_mov_vb(v_f32_mac_b(v_f32_ld_tnsr_b(cb1_, s_win), sl2_b, nmb), 0, (float64)(-134.0f), m1_, 0); \
        float64 ea0_, ea1_, eb0_, eb1_;                                                        \
        EXP2_QUAD_X128(ea0_, ea1_, eb0_, eb1_, ta0_, ta1_, tb0_, tb1_);                        \
        vsa += ea0_ + ea1_; vsb += eb0_ + eb1_;                                                \
        uchar256 qa0_, qa1_, qb0_, qb1_;                                                       \
        F32_64_TO_DG0_X4(qa0_, qa1_, qb0_, qb1_, ea0_, ea1_, eb0_, eb1_);                      \
        if (half_ == 0) {                                                                      \
            o0_ = v_u8_mov_dual_group_b(qa1_, 0xffffffff, 0, 1, MkWr(1, 1), qa0_);             \
            o1_ = v_u8_mov_dual_group_b(qb1_, 0xffffffff, 0, 1, MkWr(1, 1), qb0_);             \
        } else {                                                                               \
            o0_ = v_u8_mov_dual_group_b(qa0_, 0xffffffff, 0, 2, MkWr(1, 1), o0_);              \
            o1_ = v_u8_mov_dual_group_b(qb0_, 0xffffffff, 0, 2, MkWr(1, 1), o1_);              \
            o0_ = v_u8_mov_dual_group_b(qa1_, 0xffffffff, 0, 3, MkWr(1, 1), o0_);              \
            o1_ = v_u8_mov_dual_group_b(qb1_, 0xffffffff, 0, 3, MkWr(1, 1), o1_);              \
        }                                                                                      \
    }                                                                                          \
    int5 oca_ = {(K_OUT), ha, t, 0, 0}, ocb_ = {(K_OUT), hb, t, 0, 0};                         \
    v_u8_st_tnsr(oca_, (DST_TNSR), o0_); v_u8_st_tnsr(ocb_, (DST_TNSR), o1_);                  \
} while (0)

#define EMIT_256_CMP_VALID_2H(K_OUT) do {                                                      \
    uchar256 o0_ = (uchar256)0, o1_ = (uchar256)0;                                             \
_Pragma("loop_unroll(1)")                                                                      \
    for (int half_ = 0; half_ < 2; ++half_) {                                                  \
        const int k0_ = (K_OUT) + (half_ << 7);                                                \
        const int k1_ = k0_ + 64;                                                              \
        int5 ca0_ = {k0_, ha, t, 0, 0}, ca1_ = {k1_, ha, t, 0, 0};                             \
        int5 cb0_ = {k0_, hb, t, 0, 0}, cb1_ = {k1_, hb, t, 0, 0};                             \
        const float64 ta0_ = v_f32_mac_b(v_f32_ld_tnsr_b(ca0_, s_cmp), sl2_a, nma);            \
        const float64 ta1_ = v_f32_mac_b(v_f32_ld_tnsr_b(ca1_, s_cmp), sl2_a, nma);            \
        const float64 tb0_ = v_f32_mac_b(v_f32_ld_tnsr_b(cb0_, s_cmp), sl2_b, nmb);            \
        const float64 tb1_ = v_f32_mac_b(v_f32_ld_tnsr_b(cb1_, s_cmp), sl2_b, nmb);            \
        float64 ea0_, ea1_, eb0_, eb1_;                                                        \
        EXP2_QUAD_X128(ea0_, ea1_, eb0_, eb1_, ta0_, ta1_, tb0_, tb1_);                        \
        vsa += ea0_ + ea1_; vsb += eb0_ + eb1_;                                                \
        uchar256 qa0_, qa1_, qb0_, qb1_;                                                       \
        F32_64_TO_DG0_X4(qa0_, qa1_, qb0_, qb1_, ea0_, ea1_, eb0_, eb1_);                      \
        if (half_ == 0) {                                                                      \
            o0_ = v_u8_mov_dual_group_b(qa1_, 0xffffffff, 0, 1, MkWr(1, 1), qa0_);             \
            o1_ = v_u8_mov_dual_group_b(qb1_, 0xffffffff, 0, 1, MkWr(1, 1), qb0_);             \
        } else {                                                                               \
            o0_ = v_u8_mov_dual_group_b(qa0_, 0xffffffff, 0, 2, MkWr(1, 1), o0_);              \
            o1_ = v_u8_mov_dual_group_b(qb0_, 0xffffffff, 0, 2, MkWr(1, 1), o1_);              \
            o0_ = v_u8_mov_dual_group_b(qa1_, 0xffffffff, 0, 3, MkWr(1, 1), o0_);              \
            o1_ = v_u8_mov_dual_group_b(qb1_, 0xffffffff, 0, 3, MkWr(1, 1), o1_);              \
        }                                                                                      \
    }                                                                                          \
    int5 oca_ = {(K_OUT), ha, t, 0, 0}, ocb_ = {(K_OUT), hb, t, 0, 0};                         \
    v_u8_st_tnsr(oca_, p_cmp, o0_); v_u8_st_tnsr(ocb_, p_cmp, o1_);                            \
} while (0)

#define EMIT_256_CMP_MASKED_2H(K_OUT) do {                                                     \
    uchar256 o0_ = (uchar256)0, o1_ = (uchar256)0;                                             \
_Pragma("loop_unroll(1)")                                                                      \
    for (int half_ = 0; half_ < 2; ++half_) {                                                  \
        const int k0_ = (K_OUT) + (half_ << 7);                                                \
        const int k1_ = k0_ + 64;                                                              \
        int5 cc0_ = {k0_, t_glob, 0, 0, 0}, cc1_ = {k1_, t_glob, 0, 0, 0};                     \
        const bool64 mc0_ = v_i32_cmp_geq_b(v_i32_ld_tnsr_b(cc0_, c_idxs), 0);                 \
        const bool64 mc1_ = v_i32_cmp_geq_b(v_i32_ld_tnsr_b(cc1_, c_idxs), 0);                 \
        int5 ca0_ = {k0_, ha, t, 0, 0}, ca1_ = {k1_, ha, t, 0, 0};                             \
        int5 cb0_ = {k0_, hb, t, 0, 0}, cb1_ = {k1_, hb, t, 0, 0};                             \
        const float64 ta0_ = v_f32_mov_vb(v_f32_mac_b(v_f32_ld_tnsr_b(ca0_, s_cmp), sl2_a, nma), 0, (float64)(-134.0f), mc0_, 0); \
        const float64 ta1_ = v_f32_mov_vb(v_f32_mac_b(v_f32_ld_tnsr_b(ca1_, s_cmp), sl2_a, nma), 0, (float64)(-134.0f), mc1_, 0); \
        const float64 tb0_ = v_f32_mov_vb(v_f32_mac_b(v_f32_ld_tnsr_b(cb0_, s_cmp), sl2_b, nmb), 0, (float64)(-134.0f), mc0_, 0); \
        const float64 tb1_ = v_f32_mov_vb(v_f32_mac_b(v_f32_ld_tnsr_b(cb1_, s_cmp), sl2_b, nmb), 0, (float64)(-134.0f), mc1_, 0); \
        float64 ea0_, ea1_, eb0_, eb1_;                                                        \
        EXP2_QUAD_X128(ea0_, ea1_, eb0_, eb1_, ta0_, ta1_, tb0_, tb1_);                        \
        vsa += ea0_ + ea1_; vsb += eb0_ + eb1_;                                                \
        uchar256 qa0_, qa1_, qb0_, qb1_;                                                       \
        F32_64_TO_DG0_X4(qa0_, qa1_, qb0_, qb1_, ea0_, ea1_, eb0_, eb1_);                      \
        if (half_ == 0) {                                                                      \
            o0_ = v_u8_mov_dual_group_b(qa1_, 0xffffffff, 0, 1, MkWr(1, 1), qa0_);             \
            o1_ = v_u8_mov_dual_group_b(qb1_, 0xffffffff, 0, 1, MkWr(1, 1), qb0_);             \
        } else {                                                                               \
            o0_ = v_u8_mov_dual_group_b(qa0_, 0xffffffff, 0, 2, MkWr(1, 1), o0_);              \
            o1_ = v_u8_mov_dual_group_b(qb0_, 0xffffffff, 0, 2, MkWr(1, 1), o1_);              \
            o0_ = v_u8_mov_dual_group_b(qa1_, 0xffffffff, 0, 3, MkWr(1, 1), o0_);              \
            o1_ = v_u8_mov_dual_group_b(qb1_, 0xffffffff, 0, 3, MkWr(1, 1), o1_);              \
        }                                                                                      \
    }                                                                                          \
    int5 oca_ = {(K_OUT), ha, t, 0, 0}, ocb_ = {(K_OUT), hb, t, 0, 0};                         \
    v_u8_st_tnsr(oca_, p_cmp, o0_); v_u8_st_tnsr(ocb_, p_cmp, o1_);                            \
} while (0)

void main(tensor s_win, tensor s_cmp, tensor attn_sink, tensor c_idxs, tensor pos_buf,
          tensor q_scale, tensor p_win, tensor p_cmp, tensor o_scale,
          int t_base, int win_size, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int ws = win_size & 1023;
    const int w_min = win_size >> 10;
    const float log2e = 1.4426950408889634f;
    const float scale_l2 = scale * log2e;
    const int n_win_c = get_dim_size(s_win, 0) >> 6;  // 4
    const int n_cmp_c = get_dim_size(s_cmp, 0) >> 6;  // 8
    const int n_cmp_b = n_cmp_c >> 2;                 // 2
    const int H = get_dim_size(s_win, 1);
    const int HQ = H >> 2;

    int5 pc = {0, 0, 0, 0, 0};
    const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
#pragma loop_unroll(1)
    for (int h = 0; h < H; ++h) {
        int5 skc = {h, 0, 0, 0, 0};
        const float sk = s_f32_ld_g((__global__ float*)gen_addr(skc, attn_sink));
        loc_sink[h] = sk;
        loc_sink_l2[h] = sk * log2e;
    }

    int cached_t = -1;
    int t_glob = 0;
    int all_cmp_valid = 0;
    int w_valid_lo = 0;
    int w_valid_hi = 0;
    const int64 ln_init = (int64)read_lane_id_4b_b();
    const bool64 is_l0 = v_i32_cmp_eq_b(ln_init, 0);
    const bool64 is_l1 = v_i32_cmp_eq_b(ln_init, 1);
    const bool64 is_l2 = v_i32_cmp_eq_b(ln_init, 2);
    const bool64 is_l3 = v_i32_cmp_eq_b(ln_init, 3);

    for (int qq = start[0]; qq < end[0]; ++qq) {
        const int t = (HQ == 16) ? (qq >> 4) : (qq >> 2);
        const int h4 = (HQ == 16) ? (qq & 15) : (qq & 3);
        const int h0 = h4 << 2;

        if (t != cached_t) {
            cached_t = t;
            t_glob = t_base + t;
            const int pos = pos0 + t_glob;
            int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            if (my_w_lo < w_min) my_w_lo = w_min;
            w_valid_lo = my_w_lo - w_lo;
            w_valid_hi = pos - w_lo + 1;
            int5 cc511 = {511, t_glob, 0, 0, 0};
            all_cmp_valid = (s_i32_ld_g((__global__ int*)gen_addr(cc511, c_idxs)) >= 0);
        }

        float64 rv = (float64)0.0f;
#pragma loop_unroll(1)
        for (int pair = 0; pair < 2; ++pair) {
            const int ha = h0 + (pair << 1);
            const int hb = ha + 1;
            int5 qsc = {pair << 1, h4, t, 0, 0};
            const float sqa = s_f32_ld_g((__global__ float*)gen_addr(qsc, q_scale)); qsc[0] = (pair << 1) + 1;
            const float sqb = s_f32_ld_g((__global__ float*)gen_addr(qsc, q_scale));
            const float eff_sa = scale * sqa, eff_sb = scale * sqb;
            const float sl2_a = scale_l2 * sqa, sl2_b = scale_l2 * sqb;

            const float64 neg = (float64)(-1.0e30f);
            float64 vma = neg, vmb = neg;
            {
                const int64 ln = (int64)read_lane_id_4b_b();
#pragma loop_unroll(1)
                for (int c = 0; c < n_win_c; ++c) {
                    const int k0 = c << 6;
                    const bool64 mw = v_i32_cmp_less_vb(ln, w_valid_hi - k0, 0, (bool64)0,
                                                        v_i32_cmp_geq_b(ln, w_valid_lo - k0), 0);
                    int5 ca = {k0, ha, t, 0, 0}, cb = {k0, hb, t, 0, 0};
                    vma = v_f32_max_b(vma, v_f32_ld_tnsr_vb(ca, s_win, 0, neg, mw, 0));
                    vmb = v_f32_max_b(vmb, v_f32_ld_tnsr_vb(cb, s_win, 0, neg, mw, 0));
                }
            }
            if (all_cmp_valid) {
#pragma loop_unroll(1)
                for (int c = 0; c < n_cmp_c; ++c) {
                    const int k0 = c << 6;
                    int5 ca = {k0, ha, t, 0, 0}, cb = {k0, hb, t, 0, 0};
                    vma = v_f32_max_b(vma, v_f32_ld_tnsr_b(ca, s_cmp));
                    vmb = v_f32_max_b(vmb, v_f32_ld_tnsr_b(cb, s_cmp));
                }
            } else {
#pragma loop_unroll(1)
                for (int c = 0; c < n_cmp_c; ++c) {
                    const int k0 = c << 6;
                    int5 cc = {k0, t_glob, 0, 0, 0};
                    const bool64 mc = v_i32_cmp_geq_b(v_i32_ld_tnsr_b(cc, c_idxs), 0);
                    int5 ca = {k0, ha, t, 0, 0}, cb = {k0, hb, t, 0, 0};
                    vma = v_f32_max_b(vma, v_f32_ld_tnsr_vb(ca, s_cmp, 0, neg, mc, 0));
                    vmb = v_f32_max_b(vmb, v_f32_ld_tnsr_vb(cb, s_cmp, 0, neg, mc, 0));
                }
            }

            MAX64_X2(vma, vmb);
            const float64 nma = v_f32_max_b(vma * eff_sa, (float64)loc_sink[ha]) * (-log2e);
            const float64 nmb = v_f32_max_b(vmb * eff_sb, (float64)loc_sink[hb]) * (-log2e);

            float64 esa, esb;
            EXP2_PAIR_X128(esa, esb, (float64)loc_sink_l2[ha] + nma, (float64)loc_sink_l2[hb] + nmb);
            float64 vsa = v_f32_mov_vb(esa, 0, (float64)0.0f, is_l0, 0);
            float64 vsb = v_f32_mov_vb(esb, 0, (float64)0.0f, is_l0, 0);

            // Pass 2a: Window 256 keys (2 heads x 2 chunks = 4-wide lockstep, 0 spills!)
            EMIT_256_WIN_2H(p_win, 0);

            // Pass 2b: Compressed 512 keys (2 blocks x 256 keys, 2 heads x 2 chunks = 4-wide lockstep, 0 spills!)
            if (all_cmp_valid) {
#pragma loop_unroll(1)
                for (int blk = 0; blk < n_cmp_b; ++blk) {
                    EMIT_256_CMP_VALID_2H(blk << 8);
                }
            } else {
#pragma loop_unroll(1)
                for (int blk = 0; blk < n_cmp_b; ++blk) {
                    EMIT_256_CMP_MASKED_2H(blk << 8);
                }
            }

            SUM64_X2(vsa, vsb);
            float64 ra, rb;
            RECIP_X2(ra, rb, vsa, vsb);
            if (pair == 0) {
                rv = v_f32_mov_vb(rb, 0, ra, is_l1, 0);
            } else {
                rv = v_f32_mov_vb(ra, 0, rv, is_l2, 0);
                rv = v_f32_mov_vb(rb, 0, rv, is_l3, 0);
            }
        }
        int5 oc = {0, h4, t, 0, 0};
        v_f32_st_tnsr(oc, o_scale, rv);
    }
}
