// DSV4.1f 24-TPC Fused Rescaled Clamped SwiGLU * top_w + Dynamic Per-Row PoT/HiLo FP8_143 Quant for Paged Flat-Row MoE!
// Wave 3A (0-compiler-spill 4-wide):
//   - 4-wide lockstep SWIGLU_F32_QUAD (256 cols/iter, 9 iters/row for F=2304; eliminates 6-cyc FMA stalls!)
//   - 4-wide lockstep XOR-sign-bit WHT64_QUAD_F32 (all 6 stages via IEEE sign-bit XOR, 0 sub/mov_dg merges!)
//   - 4-wide interleaved F32->BF16 pack + 1-recip exact scale + 4-wide interleaved Pass-2 FP8_143 pack
//   - Scalar tw/sx via v_f32_mul_b + early (y,c)->(g,uct) collapse -> 0 compiler VLM spills (st_l_v <= 3, ld_l_v <= 8)!
//
// Tensors (TPC dim 0 fastest):
//   y_w13_flat   bf16 [2F, Y13_ROWS]    (2F = 4608, 256-col interleaved)
//   c_scale_w13  bf16 [2F, E_all]       (exact matching 256-col interleave)
//   exp_tw_flat  f32  [64, MAX_ROWS]    (256B cacheline-isolated broadcast scalar per flat row r)
//   exp_sx_flat  f32  [64, MAX_ROWS]    (256B cacheline-isolated broadcast scalar per flat row r)
//   exp_meta     i32  [1024 or 2688]    ([0..127]=g_e, [128..255]=e, [384+e]=row_off, [512+e]=y13_off, [640+e]=cnt)
//   act_exp_flat u8   [F, ACT_ROWS]     (row r if !hilo; 2*r & 2*r+1 if hilo)
//   exp_as_flat  f32  [64, MAX_ROWS]    (256B cacheline per flat row r)
// Index space: [24] when (par_shift & 0x200), else [(1 << p_sh) * k_chunk].
// Params: limit (10.0f), k_off, k_chunk, par_shift (p_sh | (hilo << 8) | (balanced24 << 9) | (wht64 << 13)).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 sw_buf[18];
__local__ bfloat128 cs_buf[36];

// 4-wide lockstep clamped SwiGLU * tw:
//   - Clamps gc to [-87.0f, LIM] upfront so gu = gc * uct can NEVER overflow FP32 on extreme negative BF16 gates
//     (e.g. g = -5e37f, u = 10 -> mathematically SiLU(g) = 0), and clamps |gc| <= 87.0f via min(|gc|, 87)*(-log2e)
//     so limit > 87.0f (e.g. 100.0f) also stays bit-exact with zero exp-shift underflow at zero extra op cost!
//   - Collapses (gc, uct) -> gu = gc * uct + 1-bit %VP sign predicate BEFORE exp/NR (-4 VRFs!)
//   - Uses native Gaudi2 mac.f32 SW_NEG (acc - d*r) in Newton-Raphson (-4 VRFs, -4 neg ops!)
//   -> Peak VRF drops by 8 full registers -> ZERO compiler VLM spills (st_l_v <= 3, ld_l_v <= 8)!
#define SWIGLU_F32_QUAD_PREUCT(G0, UCT0, G1, UCT1, G2, UCT2, G3, UCT3, LIM, O0, O1, O2, O3) do { \
        const float64 gc0_ = v_f32_max_b(v_f32_min_b((G0), (LIM)), -87.0f); \
        const float64 gc1_ = v_f32_max_b(v_f32_min_b((G1), (LIM)), -87.0f); \
        const float64 gc2_ = v_f32_max_b(v_f32_min_b((G2), (LIM)), -87.0f); \
        const float64 gc3_ = v_f32_max_b(v_f32_min_b((G3), (LIM)), -87.0f); \
        const bool64 ng0_ = v_f32_cmp_less_b(gc0_, 0.0f); \
        const bool64 ng1_ = v_f32_cmp_less_b(gc1_, 0.0f); \
        const bool64 ng2_ = v_f32_cmp_less_b(gc2_, 0.0f); \
        const bool64 ng3_ = v_f32_cmp_less_b(gc3_, 0.0f); \
        const float64 t0_ = v_f32_mul_b(v_f32_min_b(v_f32_abs_b(gc0_), 87.0f), -1.4426950408889634f); \
        const float64 t1_ = v_f32_mul_b(v_f32_min_b(v_f32_abs_b(gc1_), 87.0f), -1.4426950408889634f); \
        const float64 t2_ = v_f32_mul_b(v_f32_min_b(v_f32_abs_b(gc2_), 87.0f), -1.4426950408889634f); \
        const float64 t3_ = v_f32_mul_b(v_f32_min_b(v_f32_abs_b(gc3_), 87.0f), -1.4426950408889634f); \
        const float64 gu0_ = gc0_ * (UCT0); \
        const float64 gu1_ = gc1_ * (UCT1); \
        const float64 gu2_ = gc2_ * (UCT2); \
        const float64 gu3_ = gc3_ * (UCT3); \
        const int64 n0_ = v_convert_f32_to_i32_b(t0_, SW_RHNE); \
        const int64 n1_ = v_convert_f32_to_i32_b(t1_, SW_RHNE); \
        const int64 n2_ = v_convert_f32_to_i32_b(t2_, SW_RHNE); \
        const int64 n3_ = v_convert_f32_to_i32_b(t3_, SW_RHNE); \
        const float64 f0_ = t0_ - v_convert_i32_to_f32_b(n0_, 0); \
        const float64 f1_ = t1_ - v_convert_i32_to_f32_b(n1_, 0); \
        const float64 f2_ = t2_ - v_convert_i32_to_f32_b(n2_, 0); \
        const float64 f3_ = t3_ - v_convert_i32_to_f32_b(n3_, 0); \
        float64 p0_ = v_f32_add_b(v_f32_mul_b(f0_, 0.0013333558f), 0.0096181291f); \
        float64 p1_ = v_f32_add_b(v_f32_mul_b(f1_, 0.0013333558f), 0.0096181291f); \
        float64 p2_ = v_f32_add_b(v_f32_mul_b(f2_, 0.0013333558f), 0.0096181291f); \
        float64 p3_ = v_f32_add_b(v_f32_mul_b(f3_, 0.0013333558f), 0.0096181291f); \
        p0_ = v_f32_add_b(p0_ * f0_, 0.0555041087f); p1_ = v_f32_add_b(p1_ * f1_, 0.0555041087f); \
        p2_ = v_f32_add_b(p2_ * f2_, 0.0555041087f); p3_ = v_f32_add_b(p3_ * f3_, 0.0555041087f); \
        p0_ = v_f32_add_b(p0_ * f0_, 0.2402265070f); p1_ = v_f32_add_b(p1_ * f1_, 0.2402265070f); \
        p2_ = v_f32_add_b(p2_ * f2_, 0.2402265070f); p3_ = v_f32_add_b(p3_ * f3_, 0.2402265070f); \
        p0_ = v_f32_add_b(p0_ * f0_, 0.6931471806f); p1_ = v_f32_add_b(p1_ * f1_, 0.6931471806f); \
        p2_ = v_f32_add_b(p2_ * f2_, 0.6931471806f); p3_ = v_f32_add_b(p3_ * f3_, 0.6931471806f); \
        p0_ = v_f32_add_b(p0_ * f0_, 1.0f);          p1_ = v_f32_add_b(p1_ * f1_, 1.0f); \
        p2_ = v_f32_add_b(p2_ * f2_, 1.0f);          p3_ = v_f32_add_b(p3_ * f3_, 1.0f); \
        const float64 e0_ = p0_ * as_float64((n0_ + 127) << 23); \
        const float64 e1_ = p1_ * as_float64((n1_ + 127) << 23); \
        const float64 e2_ = p2_ * as_float64((n2_ + 127) << 23); \
        const float64 e3_ = p3_ * as_float64((n3_ + 127) << 23); \
        const float64 d0_ = v_f32_add_b(e0_, 1.0f), d1_ = v_f32_add_b(e1_, 1.0f); \
        const float64 d2_ = v_f32_add_b(e2_, 1.0f), d3_ = v_f32_add_b(e3_, 1.0f); \
        float64 r0_ = as_float64((int64)0x7ef311c3 - as_int64(d0_)); \
        float64 r1_ = as_float64((int64)0x7ef311c3 - as_int64(d1_)); \
        float64 r2_ = as_float64((int64)0x7ef311c3 - as_int64(d2_)); \
        float64 r3_ = as_float64((int64)0x7ef311c3 - as_int64(d3_)); \
        r0_ = r0_ * v_f32_mac_b(d0_, r0_, 2.0f, SW_NEG); r1_ = r1_ * v_f32_mac_b(d1_, r1_, 2.0f, SW_NEG); \
        r2_ = r2_ * v_f32_mac_b(d2_, r2_, 2.0f, SW_NEG); r3_ = r3_ * v_f32_mac_b(d3_, r3_, 2.0f, SW_NEG); \
        r0_ = r0_ * v_f32_mac_b(d0_, r0_, 2.0f, SW_NEG); r1_ = r1_ * v_f32_mac_b(d1_, r1_, 2.0f, SW_NEG); \
        r2_ = r2_ * v_f32_mac_b(d2_, r2_, 2.0f, SW_NEG); r3_ = r3_ * v_f32_mac_b(d3_, r3_, 2.0f, SW_NEG); \
        r0_ = v_f32_mac_b(r0_, v_f32_mac_b(d0_, r0_, 1.0f, SW_NEG), r0_); \
        r1_ = v_f32_mac_b(r1_, v_f32_mac_b(d1_, r1_, 1.0f, SW_NEG), r1_); \
        r2_ = v_f32_mac_b(r2_, v_f32_mac_b(d2_, r2_, 1.0f, SW_NEG), r2_); \
        r3_ = v_f32_mac_b(r3_, v_f32_mac_b(d3_, r3_, 1.0f, SW_NEG), r3_); \
        const float64 s0_ = v_f32_mov_vb(e0_ * r0_, 0, r0_, ng0_, 0); \
        const float64 s1_ = v_f32_mov_vb(e1_ * r1_, 0, r1_, ng1_, 0); \
        const float64 s2_ = v_f32_mov_vb(e2_ * r2_, 0, r2_, ng2_, 0); \
        const float64 s3_ = v_f32_mov_vb(e3_ * r3_, 0, r3_, ng3_, 0); \
        (O0) = gu0_ * s0_; \
        (O1) = gu1_ * s1_; \
        (O2) = gu2_ * s2_; \
        (O3) = gu3_ * s3_; \
    } while (0)

// 4-wide lockstep orthonormal WHT-64 (all 6 stages via IEEE sign-bit XOR: 0 sub.f32, 0 mov_dg merges, bit-exact!).
#define WHT64_QUAD_F32(X0, X1, X2, X3) do { \
        const uchar256 l1b_ = read_lane_id_1b_b(); \
        const uchar256 bsh_ = ((l1b_ >> (unsigned char)2) & (unsigned char)7) | \
                              (l1b_ & (unsigned char)0x20) | (unsigned char)0x80; \
        const uint64 lid_ = read_lane_id_4b_b(); \
        { \
            const uchar256 sh1_ = bsh_ ^ (unsigned char)1; \
            const uint64 sg1_ = (lid_ & 1u) << 31; \
            const float64 p0_ = v_f32_shuffle_b((X0), sh1_, 0, (X0)); \
            const float64 p1_ = v_f32_shuffle_b((X1), sh1_, 0, (X1)); \
            const float64 p2_ = v_f32_shuffle_b((X2), sh1_, 0, (X2)); \
            const float64 p3_ = v_f32_shuffle_b((X3), sh1_, 0, (X3)); \
            (X0) = p0_ + as_float64(as_uint64(X0) ^ sg1_); \
            (X1) = p1_ + as_float64(as_uint64(X1) ^ sg1_); \
            (X2) = p2_ + as_float64(as_uint64(X2) ^ sg1_); \
            (X3) = p3_ + as_float64(as_uint64(X3) ^ sg1_); \
        } \
        { \
            const uchar256 sh2_ = bsh_ ^ (unsigned char)2; \
            const uint64 sg2_ = (lid_ & 2u) << 30; \
            const float64 p0_ = v_f32_shuffle_b((X0), sh2_, 0, (X0)); \
            const float64 p1_ = v_f32_shuffle_b((X1), sh2_, 0, (X1)); \
            const float64 p2_ = v_f32_shuffle_b((X2), sh2_, 0, (X2)); \
            const float64 p3_ = v_f32_shuffle_b((X3), sh2_, 0, (X3)); \
            (X0) = p0_ + as_float64(as_uint64(X0) ^ sg2_); \
            (X1) = p1_ + as_float64(as_uint64(X1) ^ sg2_); \
            (X2) = p2_ + as_float64(as_uint64(X2) ^ sg2_); \
            (X3) = p3_ + as_float64(as_uint64(X3) ^ sg2_); \
        } \
        { \
            const uchar256 sh4_ = bsh_ ^ (unsigned char)4; \
            const uint64 sg4_ = (lid_ & 4u) << 29; \
            const float64 p0_ = v_f32_shuffle_b((X0), sh4_, 0, (X0)); \
            const float64 p1_ = v_f32_shuffle_b((X1), sh4_, 0, (X1)); \
            const float64 p2_ = v_f32_shuffle_b((X2), sh4_, 0, (X2)); \
            const float64 p3_ = v_f32_shuffle_b((X3), sh4_, 0, (X3)); \
            (X0) = p0_ + as_float64(as_uint64(X0) ^ sg4_); \
            (X1) = p1_ + as_float64(as_uint64(X1) ^ sg4_); \
            (X2) = p2_ + as_float64(as_uint64(X2) ^ sg4_); \
            (X3) = p3_ + as_float64(as_uint64(X3) ^ sg4_); \
        } \
        { \
            const uint64 sg8_ = (lid_ & 8u) << 28; \
            const float64 p0_ = v_f32_mov_group_b((X0), 0xffffffff, 63, (X0)); \
            const float64 p1_ = v_f32_mov_group_b((X1), 0xffffffff, 63, (X1)); \
            const float64 p2_ = v_f32_mov_group_b((X2), 0xffffffff, 63, (X2)); \
            const float64 p3_ = v_f32_mov_group_b((X3), 0xffffffff, 63, (X3)); \
            (X0) = p0_ + as_float64(as_uint64(X0) ^ sg8_); \
            (X1) = p1_ + as_float64(as_uint64(X1) ^ sg8_); \
            (X2) = p2_ + as_float64(as_uint64(X2) ^ sg8_); \
            (X3) = p3_ + as_float64(as_uint64(X3) ^ sg8_); \
        } \
        { \
            const uint64 sg16_ = (lid_ & 16u) << 27; \
            const float64 p0_ = v_f32_mov_dual_group_all_b((X0), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), (X0)); \
            const float64 p1_ = v_f32_mov_dual_group_all_b((X1), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), (X1)); \
            const float64 p2_ = v_f32_mov_dual_group_all_b((X2), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), (X2)); \
            const float64 p3_ = v_f32_mov_dual_group_all_b((X3), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), (X3)); \
            (X0) = p0_ + as_float64(as_uint64(X0) ^ sg16_); \
            (X1) = p1_ + as_float64(as_uint64(X1) ^ sg16_); \
            (X2) = p2_ + as_float64(as_uint64(X2) ^ sg16_); \
            (X3) = p3_ + as_float64(as_uint64(X3) ^ sg16_); \
        } \
        { \
            const uint64 sg32_ = (lid_ & 32u) << 26; \
            const float64 p0_ = v_f32_mov_dual_group_all_b((X0), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), (X0)); \
            const float64 p1_ = v_f32_mov_dual_group_all_b((X1), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), (X1)); \
            const float64 p2_ = v_f32_mov_dual_group_all_b((X2), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), (X2)); \
            const float64 p3_ = v_f32_mov_dual_group_all_b((X3), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), (X3)); \
            (X0) = v_f32_mul_b(p0_ + as_float64(as_uint64(X0) ^ sg32_), 0.125f); \
            (X1) = v_f32_mul_b(p1_ + as_float64(as_uint64(X1) ^ sg32_), 0.125f); \
            (X2) = v_f32_mul_b(p2_ + as_float64(as_uint64(X2) ^ sg32_), 0.125f); \
            (X3) = v_f32_mul_b(p3_ + as_float64(as_uint64(X3) ^ sg32_), 0.125f); \
        } \
    } while (0)

// Interleaved 4-wide F32 -> 2x BF16[128] pack (zero 4-cycle pack/convert pipeline stalls!).
static inline bfloat128_pair_t f32_quad_to_bf16_pair_fast(
    float64 o0, float64 o1, float64 o2, float64 o3)
{
    const bfloat128 z = (bfloat128)0;
    const bfloat128 s0 = v_convert_f32_to_bf16_b(o0, 0, SW_RHNE, z);
    const bfloat128 s1 = v_convert_f32_to_bf16_b(o1, 0, SW_RHNE, z);
    const bfloat128 s2 = v_convert_f32_to_bf16_b(o2, 0, SW_RHNE, z);
    const bfloat128 s3 = v_convert_f32_to_bf16_b(o3, 0, SW_RHNE, z);
    bfloat128 k0 = v_bf16_pack_b(s0, SW_GROUP_0 | SW_STRIDE_2, z);
    bfloat128 k1 = v_bf16_pack_b(s1, SW_GROUP_0 | SW_STRIDE_2, z);
    bfloat128 k2 = v_bf16_pack_b(s2, SW_GROUP_0 | SW_STRIDE_2, z);
    bfloat128 k3 = v_bf16_pack_b(s3, SW_GROUP_0 | SW_STRIDE_2, z);
    k0 = v_bf16_pack_b(s0, SW_GROUP_1 | SW_STRIDE_2, k0);
    k1 = v_bf16_pack_b(s1, SW_GROUP_1 | SW_STRIDE_2, k1);
    k2 = v_bf16_pack_b(s2, SW_GROUP_1 | SW_STRIDE_2, k2);
    k3 = v_bf16_pack_b(s3, SW_GROUP_1 | SW_STRIDE_2, k3);
    bfloat128 p0 = v_bf16_mov_dual_group_pack_b(k0, SW_PACK21, z);
    const bfloat128 p1 = v_bf16_mov_dual_group_pack_b(k1, SW_PACK21, z);
    bfloat128 p2 = v_bf16_mov_dual_group_pack_b(k2, SW_PACK21, z);
    const bfloat128 p3 = v_bf16_mov_dual_group_pack_b(k3, SW_PACK21, z);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p2 = v_bf16_mov_dual_group_b(p3, 0xffffffff, 0, 2, MkWr(1, 1), p2);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    p2 = v_bf16_mov_dual_group_b(p3, 0xffffffff, 1, 3, MkWr(1, 1), p2);
    bfloat128_pair_t res;
    res.v1 = p0;
    res.v2 = p2;
    return res;
}

// Fast 64-lane max with 0 shuffle income movs.
static inline float64 fast_max64(float64 v) {
    const uchar256 l1b = read_lane_id_1b_b();
    const uchar256 bsh = ((l1b >> (unsigned char)2) & (unsigned char)7) |
                         (l1b & (unsigned char)0x20) | (unsigned char)0x80;
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0.0f));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0.0f));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, 0.0f));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, bsh ^ (unsigned char)4, 0, 0.0f));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, bsh ^ (unsigned char)2, 0, 0.0f));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, bsh ^ (unsigned char)1, 0, 0.0f));
    return v;
}

// Single-reciprocal exact F32 dynamic scale (239/amax & amax/239; eliminates second 4-iter NR g2m_recip!).
// Caller passes clean non-negative row_max produced by fast_max64(g2m_finite_abs_f32(amax)).
static inline g2m_f32_scale_t fast_exact_scale_f32(float64 clean_a) {
    const float64 safe_a = v_f32_min_b(v_f32_max_b(clean_a, 1.0e-30f), 1.0e30f);
    const float64 inv_f = v_f32_mul_b(g2m_recip(safe_a), 239.0f);
    const float64 sc_raw = v_f32_mul_b(safe_a, 1.0f / 239.0f);
    g2m_f32_scale_t res;
    res.scale = v_f32_sel_leq_f32_b(clean_a, 1.0e-30f, 1.0f, sc_raw);
    res.inv   = v_f32_sel_leq_f32_b(clean_a, 1.0e-30f, 0.0f, inv_f);
    return res;
}

// Interleaved 4-wide F32 -> sanitized FP8_143[0..255] pack (bitwise NaN -> 0.0f, +-Inf -> +-240.0f, 0 E=15 poison!).
// Note: bitwise |bits| < 0x7f800001u avoids Gaudi2 sel_eq.f32(+Inf,+Inf) false-negative while matching g2m_f32_clamp_f8_143_safe!
static inline uchar256 fast_f32_quad_to_f8_143_sub_safe(
    float64 a_ev, float64 a_od, float64 b_ev, float64 b_od)
{
    const float64 cl_ae = v_f32_min_b(v_f32_max_b(a_ev, -240.0f), 240.0f);
    const float64 cl_ao = v_f32_min_b(v_f32_max_b(a_od, -240.0f), 240.0f);
    const float64 cl_be = v_f32_min_b(v_f32_max_b(b_ev, -240.0f), 240.0f);
    const float64 cl_bo = v_f32_min_b(v_f32_max_b(b_od, -240.0f), 240.0f);
    const float64 ca_e = v_f32_sel_less_u32_b(as_uint64(a_ev) & 0x7fffffffu, 0x7f800001u, cl_ae, 0.0f);
    const float64 ca_o = v_f32_sel_less_u32_b(as_uint64(a_od) & 0x7fffffffu, 0x7f800001u, cl_ao, 0.0f);
    const float64 cb_e = v_f32_sel_less_u32_b(as_uint64(b_ev) & 0x7fffffffu, 0x7f800001u, cl_be, 0.0f);
    const float64 cb_o = v_f32_sel_less_u32_b(as_uint64(b_od) & 0x7fffffffu, 0x7f800001u, cl_bo, 0.0f);

    minifloat256 sp0 = v_convert_f32_to_f8_b(ca_e, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0);
    minifloat256 sp1 = v_convert_f32_to_f8_b(cb_e, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0);
    sp0 = v_convert_f32_to_f8_b(ca_o, 2, SW_RHNE | SW_CLIP_FP, sp0);
    sp1 = v_convert_f32_to_f8_b(cb_o, 2, SW_RHNE | SW_CLIP_FP, sp1);

    const uchar256 u0 = *((const uchar256*)&sp0);
    const uchar256 u1 = *((const uchar256*)&sp1);
    uchar256 k0 = v_u8_pack_b(u0, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
    uchar256 k1 = v_u8_pack_b(u1, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
    k0 = v_u8_pack_b(u0, SW_GROUP_1 | SW_STRIDE_2, k0);
    k1 = v_u8_pack_b(u1, SW_GROUP_1 | SW_STRIDE_2, k1);
    uchar256 p0 = v_u8_mov_dual_group_pack_b(k0, SW_PACK21, (uchar256)0);
    const uchar256 p1 = v_u8_mov_dual_group_pack_b(k1, SW_PACK21, (uchar256)0);
    p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return g2m_f8_143_sanitize_e15(p0);
}

void main(tensor y_w13_flat, tensor c_scale_w13, tensor exp_tw_flat, tensor exp_sx_flat,
          tensor exp_meta, tensor act_exp_flat, tensor exp_as_flat,
          float limit, int k_off, int k_chunk, int par_shift)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int F = get_dim_size(act_exp_flat, 0);
    const int NB = (F + 255) >> 8;  // 9 for 2304, 3 for 576 (HW pads OOB loads with 0 & clips stores at dim0=F)
    if (NB > 9) return;
    const int wide_meta = (get_dim_size(exp_meta, 0) > 1024) ? 1 : 0;
    const int ge_off = wide_meta ? 384 : 0;
    const int e_off  = wide_meta ? 768 : 128;
    const int ro_off = wide_meta ? 1152 : 384;
    const int yo_off = wide_meta ? 1536 : 512;
    const int cn_off = wide_meta ? 1920 : 640;
    const int balanced24 = (par_shift >> 9) & 1;
    const int hilo = (par_shift >> 8) & 1;
    const int use_wht64 = (par_shift >> G2M_SWIGLU_WHT64_BIT) & 1;
    const int p_sh_raw = par_shift & 0xff;
    const int p_sh = (p_sh_raw > 0) ? p_sh_raw : 0;
    const int p_step = balanced24 ? 24 : (1 << p_sh);
    const float nlim = -limit;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int par = balanced24 ? pp : (pp / k_chunk);
        const int k_beg = balanced24 ? 0 : (pp - par * k_chunk);
        const int k_end = balanced24 ? k_chunk : (k_beg + 1);
        int phase = par;  // Exact global load-balance cursor across all k_chunk experts (+/- 1 row across all 24 TPCs!)

        for (int k = k_beg; k < k_end; ++k) {
            const int meta_k = k_off + k;
            int5 mc0 = {e_off + meta_k, 0, 0, 0, 0};
            int5 mc1 = {ge_off + meta_k, 0, 0, 0, 0};
            const int e = s_i32_ld_g((__global__ int*)gen_addr(mc0, exp_meta));
            const int g_e = s_i32_ld_g((__global__ int*)gen_addr(mc1, exp_meta));
            if (e < 0 || g_e < 0) continue;

            int5 mc2 = {cn_off + e, 0, 0, 0, 0};
            int5 mc3 = {ro_off + e, 0, 0, 0, 0};
            int5 mc4 = {yo_off + e, 0, 0, 0, 0};
            const int cnt = s_i32_ld_g((__global__ int*)gen_addr(mc2, exp_meta));
            const int row_base = s_i32_ld_g((__global__ int*)gen_addr(mc3, exp_meta));
            const int y13_base = s_i32_ld_g((__global__ int*)gen_addr(mc4, exp_meta));
            const int m0 = balanced24 ? phase : par;
            if (balanced24 && cnt > 0 && row_base >= 0) {
                phase -= (cnt % 24);
                if (phase < 0) phase += 24;
            }
            if (cnt <= m0 || row_base < 0) continue;

            // Preload c_scale_w13[0..4*NB-1] into VLM (1 st_l_v -> keeps total st_l_v <= 3 <= 5!).
            const int preload_cs = ((m0 + p_step) < cnt);
            if (preload_cs) {
                int5 csc = {0, g_e, 0, 0, 0};
                const int n_cs = NB << 2;
#pragma loop_unroll(1)
                for (int ci = 0; ci < n_cs; ++ci) {
                    csc[0] = ci << 7;
                    cs_buf[ci] = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                }
            }

#pragma loop_unroll(1)
            for (int m = m0; m < cnt; m += p_step) {
                const int r = row_base + m;
                const int ry = y13_base + m;

                int5 rc = {0, r, 0, 0, 0};
                const float64 tw = v_f32_ld_tnsr_b(rc, exp_tw_flat, SW_L0CS);
                const float64 sx = v_f32_ld_tnsr_b(rc, exp_sx_flat, SW_L0CS);

                float64 amax = 0.0f;
                int5 ic = {0, ry, 0, 0, 0};
                int5 csc = {0, g_e, 0, 0, 0};

                // 4-wide (256-col) lockstep Pass 1: immediate (y,c)->(g,uct) collapse keeps peak VRF <= 26 (0 spills!).
#pragma loop_unroll(1)
                for (int b = 0; b < NB; ++b) {
                    const int in0 = b << 9;
                    const int ci = b << 2;
                    ic[0] = in0;       const bfloat128 y0 = v_bf16_ld_tnsr_b(ic, y_w13_flat, SW_L0CS);
                    ic[0] = in0 + 128; const bfloat128 y1 = v_bf16_ld_tnsr_b(ic, y_w13_flat, SW_L0CS);
                    ic[0] = in0 + 256; const bfloat128 y2 = v_bf16_ld_tnsr_b(ic, y_w13_flat, SW_L0CS);
                    ic[0] = in0 + 384; const bfloat128 y3 = v_bf16_ld_tnsr_b(ic, y_w13_flat, SW_L0CS);
                    bfloat128 c0, c1, c2, c3;
                    if (preload_cs) {
                        c0 = cs_buf[ci + 0];
                        c1 = cs_buf[ci + 1];
                        c2 = cs_buf[ci + 2];
                        c3 = cs_buf[ci + 3];
                    } else {
                        csc[0] = in0;       c0 = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                        csc[0] = in0 + 128; c1 = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                        csc[0] = in0 + 256; c2 = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                        csc[0] = in0 + 384; c3 = v_bf16_ld_tnsr_b(csc, c_scale_w13);
                    }

                    float64 g0, uct0, g1, uct1, g2, uct2, g3, uct3;
                    {
                        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(y0);
                        const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(c0);
                        g0   = v_f32_mul_b(f0.v1 * s0.v1, sx);
                        uct0 = v_f32_mul_b(v_f32_min_b(v_f32_max_b(v_f32_mul_b(f0.v2 * s0.v2, sx), nlim), limit), tw);
                    }
                    {
                        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(y1);
                        const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(c1);
                        g1   = v_f32_mul_b(f1.v1 * s1.v1, sx);
                        uct1 = v_f32_mul_b(v_f32_min_b(v_f32_max_b(v_f32_mul_b(f1.v2 * s1.v2, sx), nlim), limit), tw);
                    }
                    {
                        const float64_pair_t f2 = v_convert_bf16_to_f32_all_b(y2);
                        const float64_pair_t s2 = v_convert_bf16_to_f32_all_b(c2);
                        g2   = v_f32_mul_b(f2.v1 * s2.v1, sx);
                        uct2 = v_f32_mul_b(v_f32_min_b(v_f32_max_b(v_f32_mul_b(f2.v2 * s2.v2, sx), nlim), limit), tw);
                    }
                    {
                        const float64_pair_t f3 = v_convert_bf16_to_f32_all_b(y3);
                        const float64_pair_t s3 = v_convert_bf16_to_f32_all_b(c3);
                        g3   = v_f32_mul_b(f3.v1 * s3.v1, sx);
                        uct3 = v_f32_mul_b(v_f32_min_b(v_f32_max_b(v_f32_mul_b(f3.v2 * s3.v2, sx), nlim), limit), tw);
                    }

                    float64 o0, o1, o2, o3;
                    SWIGLU_F32_QUAD_PREUCT(g0, uct0, g1, uct1, g2, uct2, g3, uct3, limit, o0, o1, o2, o3);
                    if (use_wht64) {
                        WHT64_QUAD_F32(o0, o1, o2, o3);
                    }
                    // Mask NaN to current non-NaN amax before v_f32_max_b (Gaudi2 max.f32(a, NaN) == NaN!) so a NaN
                    // in one block/quad can never overwrite a valid finite/+Inf magnitude in the same lane (0 extra VRFs!).
                    const float64 a0 = v_f32_abs_b(o0), a1 = v_f32_abs_b(o1);
                    const float64 a2 = v_f32_abs_b(o2), a3 = v_f32_abs_b(o3);
                    const float64 m0 = v_f32_sel_less_u32_b(as_uint64(a0), 0x7f800001u, a0, amax);
                    const float64 m1 = v_f32_sel_less_u32_b(as_uint64(a1), 0x7f800001u, a1, amax);
                    const float64 m2 = v_f32_sel_less_u32_b(as_uint64(a2), 0x7f800001u, a2, amax);
                    const float64 m3 = v_f32_sel_less_u32_b(as_uint64(a3), 0x7f800001u, a3, amax);
                    amax = v_f32_max_b(amax, v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3)));
                    const bfloat128_pair_t bp = f32_quad_to_bf16_pair_fast(o0, o1, o2, o3);
                    sw_buf[(b << 1) + 0] = bp.v1;
                    sw_buf[(b << 1) + 1] = bp.v2;
                }

                // Sanitize NaN/Inf BEFORE horizontal max so a single NaN lane cannot poison fast_max64 across all 64 lanes!
                const float64 row_max = fast_max64(g2m_finite_abs_f32(amax));
                if (hilo) {
                    const float64 safe_m = v_f32_min_b(v_f32_max_b(row_max, 1.0e-30f), 1.0e30f);
                    const float64 scale_raw = v_f32_mul_b(safe_m, 1.0f / 240.0f);
                    const float64 inv = v_f32_sel_leq_f32_b(row_max, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
                    const float64 scale = v_f32_sel_leq_f32_b(row_max, 1.0e-30f, 1.0f, scale_raw);
                    int5 asc = {0, r, 0, 0, 0};
                    v_f32_st_tnsr(asc, exp_as_flat, scale);

                    int5 oc_hi = {0, r << 1, 0, 0, 0};
                    int5 oc_lo = {0, (r << 1) + 1, 0, 0, 0};
#pragma loop_unroll(1)
                    for (int b = 0; b < NB; ++b) {
                        const int k0 = b << 8;
                        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(sw_buf[(b << 1) + 0]);
                        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(sw_buf[(b << 1) + 1]);
                        const float64 q0 = f0.v1 * inv, q1 = f0.v2 * inv;
                        const float64 q2 = f1.v1 * inv, q3 = f1.v2 * inv;
                        const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(
                            v_f32_sel_less_u32_b(as_uint64(q0) & 0x7fffffffu, 0x7f800001u, q0, 0.0f),
                            v_f32_sel_less_u32_b(as_uint64(q1) & 0x7fffffffu, 0x7f800001u, q1, 0.0f),
                            v_f32_sel_less_u32_b(as_uint64(q2) & 0x7fffffffu, 0x7f800001u, q2, 0.0f),
                            v_f32_sel_less_u32_b(as_uint64(q3) & 0x7fffffffu, 0x7f800001u, q3, 0.0f));
                        oc_hi[0] = k0;
                        oc_lo[0] = k0;
                        v_u8_st_tnsr(oc_hi, act_exp_flat, hl.hi);
                        v_u8_st_tnsr(oc_lo, act_exp_flat, hl.lo);
                    }
                } else {
                    const g2m_f32_scale_t ps = fast_exact_scale_f32(row_max);
                    int5 asc = {0, r, 0, 0, 0};
                    v_f32_st_tnsr(asc, exp_as_flat, ps.scale);

                    int5 oc = {0, r, 0, 0, 0};
#pragma loop_unroll(1)
                    for (int b = 0; b < NB; ++b) {
                        oc[0] = b << 8;
                        const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(sw_buf[(b << 1) + 0]);
                        const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(sw_buf[(b << 1) + 1]);
                        v_u8_st_tnsr(oc, act_exp_flat,
                                     fast_f32_quad_to_f8_143_sub_safe(f0.v1 * ps.inv, f0.v2 * ps.inv,
                                                                      f1.v1 * ps.inv, f1.v2 * ps.inv));
                    }
                }
            }
        }
    }
}
