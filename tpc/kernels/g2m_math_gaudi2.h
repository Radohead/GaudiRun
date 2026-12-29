// Table-free Gaudi2 TPC VPU/SPU math & MXFP8/MXFP4/E8M0 primitives (Direct-engine safe: 0 LOOKUP, 0 CALC_FP_SPECIAL).
#pragma once

// 1 / x on scalar unit without CALC_FP_SPECIAL (bit-trick + 3 Newton steps, ~1 ulp).
static inline float g2m_srecip(float x) {
    float r = as_float(0x7ef311c3 - as_int(x));
    r = r * (2.0f - x * r);
    r = r * (2.0f - x * r);
    r = r * (2.0f - x * r);
    return r;
}

// 1 / sqrt(x) for positive finite float64 (bit-trick + 4 Newton steps with FMA error recovery).
static inline float64 g2m_rsqrt(float64 value) {
    float64 estimate = as_float64((int64)0x5f375a86 - (as_int64(value) >> 1));
    const float64 half_input = value * 0.5f;
    estimate = estimate * (1.5f - half_input * estimate * estimate);
    estimate = estimate * (1.5f - half_input * estimate * estimate);
    estimate = estimate * (1.5f - half_input * estimate * estimate);
    const float64 square = estimate * estimate;
    const float64 square_error = v_f32_mac_b(estimate, estimate, -square);
    float64 correction = v_f32_mac_b(-value, square, 1.0f);
    correction = v_f32_mac_b(-value, square_error, correction);
    estimate = v_f32_mac_b(estimate * 0.5f, correction, estimate);
    return v_f32_sel_eq_f32_b(value, as_float64((int64)0x7f800000), 0.0f, estimate);
}

// sqrt(x) for x >= 0 (returns 0 for x <= 0).
static inline float64 g2m_sqrt(float64 x) {
    const float64 xp = v_f32_max_b(x, 0.0f);
    const float64 r = xp * g2m_rsqrt(v_f32_max_b(xp, 1.0e-38f));
    return v_f32_sel_grt_f32_b(x, 0.0f, r, 0.0f);
}

// 1 / x for positive finite float64 (bit-trick + FMA Newton refinement, <= 0.5 ulp).
static inline float64 g2m_recip(float64 x) {
    float64 r = as_float64((int64)0x7ef311c3 - as_int64(x));
    r = r * (2.0f - x * r);
    r = r * (2.0f - x * r);
    r = v_f32_mac_b(r, v_f32_mac_b(-x, r, 1.0f), r);
    r = v_f32_mac_b(r, v_f32_mac_b(-x, r, 1.0f), r);
    return r;
}

// e^x for x in [-87, 88] (clamped): 2^(x log2 e) = 2^n * p(f), f in [-0.5, 0.5], degree-5 polynomial (~1e-7).
static inline float64 g2m_exp(float64 x) {
    const float64 xc = v_f32_min_b(v_f32_max_b(x, -87.0f), 88.0f);
    const float64 t = xc * 1.4426950408889634f;
    const int64 n = v_convert_f32_to_i32_b(t, SW_RHNE);
    const float64 f = t - v_convert_i32_to_f32_b(n, 0);
    float64 p = 0.0013333558f;
    p = v_f32_mac_b(p, f, 0.0096181291f);
    p = v_f32_mac_b(p, f, 0.0555041087f);
    p = v_f32_mac_b(p, f, 0.2402265070f);
    p = v_f32_mac_b(p, f, 0.6931471806f);
    p = v_f32_mac_b(p, f, 1.0f);
    const int64 bits = (n + 127) << 23;
    return p * as_float64(bits);
}

// sigmoid(x) = 1 / (1 + e^-x), overflow-free.
static inline float64 g2m_sigmoid(float64 x) {
    const float64 e = g2m_exp(-v_f32_abs_b(x));
    const float64 r = g2m_recip(1.0f + e);
    return v_f32_sel_less_f32_b(x, 0.0f, e * r, r);
}

// softplus(x) = ln(1 + e^x) = max(x, 0) + ln(1 + u), u = e^-|x| in (0, 1].
// Uses ln(1 + u) = 2*t*(1 + t^2/3 + t^4/5 + t^6/7 + t^8/9 + t^10/11), t = u/(2+u) <= 1/3 (< 1e-7 error).
static inline float64 g2m_softplus(float64 x) {
    const float64 u = g2m_exp(-v_f32_abs_b(x));
    const float64 t = u * g2m_recip(2.0f + u);
    const float64 t2 = t * t;
    float64 p = 0.0909090909f;               // 1/11
    p = v_f32_mac_b(p, t2, 0.1111111111f);   // 1/9
    p = v_f32_mac_b(p, t2, 0.1428571429f);   // 1/7
    p = v_f32_mac_b(p, t2, 0.2000000000f);   // 1/5
    p = v_f32_mac_b(p, t2, 0.3333333333f);   // 1/3
    p = v_f32_mac_b(p, t2, 1.0f);
    return v_f32_max_b(x, 0.0f) + (2.0f * t) * p;
}

// 64-lane horizontal sum broadcast to all 64 lanes.
static inline float64 g2m_sum64(float64 value) {
    value += v_f32_mov_dual_group_all_b(value, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    value += v_f32_mov_dual_group_all_b(value, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    value += v_f32_mov_group_b(value, 0xffffffff, 63, 0);
    const float64 a = v_f32_shuffle_b(value, (uchar256)0x80, 0, value) +
                      v_f32_shuffle_b(value, (uchar256)0x81, 0, value);
    const float64 b = v_f32_shuffle_b(value, (uchar256)0x82, 0, value) +
                      v_f32_shuffle_b(value, (uchar256)0x83, 0, value);
    const float64 c = v_f32_shuffle_b(value, (uchar256)0x84, 0, value) +
                      v_f32_shuffle_b(value, (uchar256)0x85, 0, value);
    const float64 d = v_f32_shuffle_b(value, (uchar256)0x86, 0, value) +
                      v_f32_shuffle_b(value, (uchar256)0x87, 0, value);
    return (a + b) + (c + d);
}

// 64-lane horizontal max broadcast to all 64 lanes.
static inline float64 g2m_max64(float64 v) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, 0));
    float64 res = -1.0e30f;
#pragma loop_unroll(8)
    for (int lane = 0; lane < 8; ++lane) {
        const uchar256 bc = (unsigned char)(0x80 | lane);
        res = v_f32_max_b(res, v_f32_shuffle_b(v, bc, 0, v));
    }
    return res;
}

// 64-lane horizontal min (f32) broadcast to all 64 lanes.
static inline float64 g2m_min64(float64 v) {
    v = v_f32_min_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_min_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_min_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, 0));
    float64 res = 1.0e30f;
#pragma loop_unroll(8)
    for (int lane = 0; lane < 8; ++lane) {
        const uchar256 bc = (unsigned char)(0x80 | lane);
        res = v_f32_min_b(res, v_f32_shuffle_b(v, bc, 0, v));
    }
    return res;
}

// 64-lane horizontal min (i32) broadcast to all 64 lanes.
static inline int64 g2m_min64_i32(int64 v) {
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, 0xffffffff, 63, 0));
    int64 res = 0x7fffffff;
#pragma loop_unroll(8)
    for (int lane = 0; lane < 8; ++lane) {
        const uchar256 bc = (unsigned char)(0x80 | lane);
        res = v_i32_min_b(res, v_i32_shuffle_b(v, bc, 0, v));
    }
    return res;
}

// 64-lane horizontal max (i32) broadcast to all 64 lanes.
static inline int64 g2m_max64_i32(int64 v) {
    v = v_i32_max_b(v, v_i32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_i32_max_b(v, v_i32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_i32_max_b(v, v_i32_mov_group_b(v, 0xffffffff, 63, 0));
    int64 res = -2147483647 - 1;
#pragma loop_unroll(8)
    for (int lane = 0; lane < 8; ++lane) {
        const uchar256 bc = (unsigned char)(0x80 | lane);
        res = v_i32_max_b(res, v_i32_shuffle_b(v, bc, 0, v));
    }
    return res;
}

// 64-lane horizontal sum (i32) broadcast to all 64 lanes.
static inline int64 g2m_sum64_i32(int64 value) {
    value += v_i32_mov_dual_group_all_b(value, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    value += v_i32_mov_dual_group_all_b(value, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    value += v_i32_mov_group_b(value, 0xffffffff, 63, 0);
    const int64 a = v_i32_shuffle_b(value, (uchar256)0x80, 0, value) +
                    v_i32_shuffle_b(value, (uchar256)0x81, 0, value);
    const int64 b = v_i32_shuffle_b(value, (uchar256)0x82, 0, value) +
                    v_i32_shuffle_b(value, (uchar256)0x83, 0, value);
    const int64 c = v_i32_shuffle_b(value, (uchar256)0x84, 0, value) +
                    v_i32_shuffle_b(value, (uchar256)0x85, 0, value);
    const int64 d = v_i32_shuffle_b(value, (uchar256)0x86, 0, value) +
                    v_i32_shuffle_b(value, (uchar256)0x87, 0, value);
    return (a + b) + (c + d);
}

// Dual 32-lane horizontal bitwise OR: lanes 0..31 = OR(v[0..31]), lanes 32..63 = OR(v[32..63]).
static inline int64 g2m_or32_pair_i32(int64 value) {
    value = value | v_i32_mov_dual_group_all_b(value, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    value = value | v_i32_mov_group_b(value, 0xffffffff, 63, 0);
    const int64 a = v_i32_shuffle_b(value, (uchar256)0x80, 0, value) |
                    v_i32_shuffle_b(value, (uchar256)0x81, 0, value);
    const int64 b = v_i32_shuffle_b(value, (uchar256)0x82, 0, value) |
                    v_i32_shuffle_b(value, (uchar256)0x83, 0, value);
    const int64 c = v_i32_shuffle_b(value, (uchar256)0x84, 0, value) |
                    v_i32_shuffle_b(value, (uchar256)0x85, 0, value);
    const int64 d = v_i32_shuffle_b(value, (uchar256)0x86, 0, value) |
                    v_i32_shuffle_b(value, (uchar256)0x87, 0, value);
    return (a | b) | (c | d);
}

// Pure-SPU branchless count-trailing-zeros for nonzero 32-bit unsigned bitmask (0 tables, 0 LOOKUP).
static inline int g2m_ctz32(unsigned int x) {
    const unsigned int b = x & (0u - x);
    int r = ((b & 0xffff0000u) != 0u) ? 16 : 0;
    r += ((b & 0xff00ff00u) != 0u) ? 8 : 0;
    r += ((b & 0xf0f0f0f0u) != 0u) ? 4 : 0;
    r += ((b & 0xccccccccu) != 0u) ? 2 : 0;
    r += ((b & 0xaaaaaaaau) != 0u) ? 1 : 0;
    return r;
}

// Fast 10-op linear F32[0..63] + F32[64..127] -> BF16[0..127] pack (replaces 28-op g2m_nat_to_eo + convert!).
static inline bfloat128 g2m_f32_to_bf16_lo64(float64 x) {
    const bfloat128 sp = v_convert_f32_to_bf16_b(x, 0, SW_RHNE, (bfloat128)0);
    bfloat128 pk = v_bf16_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (bfloat128)0);
    pk = v_bf16_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_bf16_mov_dual_group_pack_b(pk, SW_PACK21, (bfloat128)0);
}

static inline bfloat128 g2m_f32_pair_to_bf16_fast(float64 lo, float64 hi) {
    bfloat128 p0 = g2m_f32_to_bf16_lo64(lo);
    const bfloat128 p1 = g2m_f32_to_bf16_lo64(hi);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_bf16_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

// Fast 12-op native linear BF16[0..127] + BF16[128..255] -> natural FP8_152[0..255] pack (0 g2m_nat_to_eo!).
static inline uchar256 g2m_bf16_to_h8_lo128(bfloat128 x) {
    const minihalf256 sp_h = v_convert_bf16_to_h8_b(x, 0, SW_RHNE, (minihalf256)0);
    const uchar256 sp = *((const uchar256*)&sp_h);
    uchar256 pk = v_u8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
    pk = v_u8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_u8_mov_dual_group_pack_b(pk, SW_PACK21, (uchar256)0);
}

static inline uchar256 g2m_bf16_pair_to_h8_fast(bfloat128 lo, bfloat128 hi) {
    uchar256 p0 = g2m_bf16_to_h8_lo128(lo);
    const uchar256 p1 = g2m_bf16_to_h8_lo128(hi);
    p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

static inline uchar256 g2m_f32_quad_to_h8_fast(float64 o0, float64 o1, float64 o2, float64 o3) {
    return g2m_bf16_pair_to_h8_fast(g2m_f32_pair_to_bf16_fast(o0, o1),
                                     g2m_f32_pair_to_bf16_fast(o2, o3));
}

// Order-preserving IEEE-754 float -> signed int32 bijection (strictly monotonic for all finite floats).
static inline int64 g2m_f32_to_ord_i32(float64 x) {
    const float64 xn = x + 0.0f;  // canonicalize -0.0f -> +0.0f
    const int64 u = as_int64(xn);
    const int64 m = (u >> 31) & (int64)0x7fffffff;
    return u ^ m;
}

static inline float64 g2m_ord_i32_to_f32(int64 ord) {
    const int64 m = (ord >> 31) & (int64)0x7fffffff;
    return as_float64(ord ^ m);
}

static inline int g2m_s_f32_to_ord_i32(float x) {
    const float xn = x + 0.0f;
    const int u = as_int(xn);
    const int m = (u >> 31) & 0x7fffffff;
    return u ^ m;
}

static inline float g2m_s_ord_i32_to_f32(int ord) {
    const int m = (ord >> 31) & 0x7fffffff;
    return as_float(ord ^ m);
}

// Order-preserving IEEE-754 float -> 16-bit unsigned key in [1..65535] (0 reserved for invalid/masked lanes).
static inline uint64 g2m_f32_to_ord_u16(float64 x) {
    const uint64 bits = as_uint64(x + 0.0f) >> 16;
    const uint64 ord = v_u32_sel_grt_u32_b(bits, 32767u, (~bits) & 65535u, bits ^ 32768u);
    return v_u32_sel_grt_u32_b(ord, 0u, ord, 1u);
}

static inline unsigned int g2m_s_f32_to_ord_u16(float x) {
    const unsigned int bits = ((unsigned int)as_int(x + 0.0f)) >> 16;
    const unsigned int ord = (bits > 32767u) ? ((~bits) & 65535u) : (bits ^ 32768u);
    return (ord > 0u) ? ord : 1u;
}

// Pack 128 predicate bits (bool128) into 4 uint32 words in lanes 0..3 (word w bit b = lane 32*w + b), 0 LOOKUP!
static inline uint64 g2m_pack128_u32(bool128 predicate, uint64 lane) {
    const uint64 nibble = v_u32_mov_i1_b(from_bool128(predicate));
    const uint64 pair = (nibble & 1u) | ((nibble >> 1) & 2u);
    uint64 bits = pair << ((lane & 15u) << 1);
    bits |= v_u32_mov_group_b(bits, 0xffffffff, 63, 0);
#pragma loop_unroll(3)
    for (int shift = 4; shift > 0; shift >>= 1) {
        const uint64 mask = (((lane & 7u) ^ (unsigned int)shift) | 0x80u) * 0x01010101u;
        bits |= v_u32_shuffle_b(bits, *((const uchar256*)&mask), 0, 0);
    }
    uint64 words = v_u32_mov_dual_group_b(bits, 0x000000f0, 1, 0, SW_WR_LOWER_GROUP, bits);
    words = v_u32_mov_dual_group_b(bits, 0x00000f00, 2, 0, SW_WR_LOWER_GROUP, words);
    return v_u32_mov_dual_group_b(bits, 0x0000f000, 3, 0, SW_WR_LOWER_GROUP, words);
}

static inline int64 g2m_sum128_i16(short128 value) {
    const int128 wide = convert_short128_to_int128(value, SW_LINEAR);
    return g2m_sum64_i32(wide.v1 + wide.v2);
}

// DAZ-immune E8M0 uchar256 -> split normal factors P1 = 2^(a-63), P2 = 2^(b-64) where a = u>>1, b = u-a.
// For all valid OCP E8M0 codes u in [0..254], both P1 (BF16 exp a+64 in [64..191]) and P2 (b+63 in [63..190])
// are strictly IEEE-754 NORMAL. Apply P1 then P2 sequentially onto the block accumulator so u==0 (2^-127)
// is never pre-flushed to 0.0 by Gaudi2 TPC VPU DAZ/FTZ (and never mis-decoded as 0<<7 == 0.0!).
#define G2M_E8M0_TO_F32_PAIR_SPLIT(BS_U8, P1_A, P1_B, P2_A, P2_B) do { \
        const uchar256 a8_ = (BS_U8) >> 1; \
        const uchar256 b8_ = (BS_U8) - a8_; \
        const ushort128_pair_t au_ = v_convert_u8_to_u16_all_b(a8_); \
        const ushort128_pair_t bu_ = v_convert_u8_to_u16_all_b(b8_); \
        const ushort128 p1au_ = (au_.v1 + (ushort128)64) << 7; \
        const ushort128 p1bu_ = (au_.v2 + (ushort128)64) << 7; \
        const ushort128 p2au_ = (bu_.v1 + (ushort128)63) << 7; \
        const ushort128 p2bu_ = (bu_.v2 + (ushort128)63) << 7; \
        (P1_A) = v_convert_bf16_to_f32_all_b(*((bfloat128*)&p1au_)); \
        (P1_B) = v_convert_bf16_to_f32_all_b(*((bfloat128*)&p1bu_)); \
        (P2_A) = v_convert_bf16_to_f32_all_b(*((bfloat128*)&p2au_)); \
        (P2_B) = v_convert_bf16_to_f32_all_b(*((bfloat128*)&p2bu_)); \
    } while (0)

#define G2M_E8M0_TO_F32_HALF_A_SPLIT(BS_U8, P1_A, P2_A) do { \
        const uchar256 a8_ = (BS_U8) >> 1; \
        const uchar256 b8_ = (BS_U8) - a8_; \
        const ushort128 p1au_ = (v_convert_u8_to_u16_all_b(a8_).v1 + (ushort128)64) << 7; \
        const ushort128 p2au_ = (v_convert_u8_to_u16_all_b(b8_).v1 + (ushort128)63) << 7; \
        (P1_A) = v_convert_bf16_to_f32_all_b(*((bfloat128*)&p1au_)); \
        (P2_A) = v_convert_bf16_to_f32_all_b(*((bfloat128*)&p2au_)); \
    } while (0)

#define G2M_E8M0_TO_F32_HALF_B_SPLIT(BS_U8, P1_B, P2_B) do { \
        const uchar256 a8_ = (BS_U8) >> 1; \
        const uchar256 b8_ = (BS_U8) - a8_; \
        const ushort128 p1bu_ = (v_convert_u8_to_u16_all_b(a8_).v2 + (ushort128)64) << 7; \
        const ushort128 p2bu_ = (v_convert_u8_to_u16_all_b(b8_).v2 + (ushort128)63) << 7; \
        (P1_B) = v_convert_bf16_to_f32_all_b(*((bfloat128*)&p1bu_)); \
        (P2_B) = v_convert_bf16_to_f32_all_b(*((bfloat128*)&p2bu_)); \
    } while (0)

// Single-factor split extractors so P1 and P2 never coexist in VRF (zero-spill BF16/MXFP8 GEMMs).
#define G2M_E8M0_P1_A(BS_U8, P1_A) do { \
        const uchar256 a8_ = (BS_U8) >> 1; \
        const ushort128 p1au_ = (v_convert_u8_to_u16_all_b(a8_).v1 + (ushort128)64) << 7; \
        (P1_A) = v_convert_bf16_to_f32_all_b(*((bfloat128*)&p1au_)); \
    } while (0)

#define G2M_E8M0_P2_A(BS_U8, P2_A) do { \
        const uchar256 b8_ = (BS_U8) - ((BS_U8) >> 1); \
        const ushort128 p2au_ = (v_convert_u8_to_u16_all_b(b8_).v1 + (ushort128)63) << 7; \
        (P2_A) = v_convert_bf16_to_f32_all_b(*((bfloat128*)&p2au_)); \
    } while (0)

#define G2M_E8M0_P1_B(BS_U8, P1_B) do { \
        const uchar256 a8_ = (BS_U8) >> 1; \
        const ushort128 p1bu_ = (v_convert_u8_to_u16_all_b(a8_).v2 + (ushort128)64) << 7; \
        (P1_B) = v_convert_bf16_to_f32_all_b(*((bfloat128*)&p1bu_)); \
    } while (0)

#define G2M_E8M0_P2_B(BS_U8, P2_B) do { \
        const uchar256 b8_ = (BS_U8) - ((BS_U8) >> 1); \
        const ushort128 p2bu_ = (v_convert_u8_to_u16_all_b(b8_).v2 + (ushort128)63) << 7; \
        (P2_B) = v_convert_bf16_to_f32_all_b(*((bfloat128*)&p2bu_)); \
    } while (0)

#define G2M_MAC_E8M0_SPLIT(ACC, BLK, P1, P2) do { \
        float128 b_sc_; \
        b_sc_.v1 = (BLK).v1 * (P1).v1; \
        b_sc_.v2 = (BLK).v2 * (P1).v2; \
        (ACC) = v_f32_mac_x2_b(b_sc_, (P2).v1, (P2).v2, (ACC), 0); \
    } while (0)

// NaN/Inf-safe absolute value (prevents Gaudi2 v_f32_max_b(NaN, y) from silently dropping NaN!).
// Matches host finite_max_guard: NaN -> 0.0f, +-Inf -> 1.0e30f, finite -> |x|.
static inline float64 g2m_finite_abs_f32(float64 x) {
    const uint64 ab = as_uint64(x) & 0x7fffffffu;
    const uint64 inf_rep = v_u32_sel_eq_u32_b(ab, 0x7f800000u, as_uint64((float64)1.0e30f), ab);
    return as_float64(v_u32_sel_grt_u32_b(ab, 0x7f800000u, 0u, inf_rep));
}

static inline float64 g2m_finite_max_f32(float64 acc, float64 x) {
    return v_f32_max_b(acc, g2m_finite_abs_f32(x));
}

// Exact table-free OCP E4M3FN uchar256 -> two bfloat128 (even bytes -> V1, odd bytes -> V2).
// Handles exp==15 finite values (256..448) without turning them into Inf/NaN under Gaudi2 fp8_143!
#define G2M_E4M3FN_TO_BF16(W_U8, V1, V2) do { \
        const uchar256 e_ = (W_U8) & (uchar256)0x78; \
        const uchar256 d8_ = v_u8_sub_b(e_, (unsigned char)0x70, SW_SAT); \
        const uchar256 wa_ = (W_U8) - d8_; \
        const uchar256 d80_ = d8_ << 4; \
        const bfloat128_pair_t p_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&wa_)); \
        const ushort128_pair_t d_ = v_convert_u8_to_u16_all_b(d80_); \
        const ushort128 r1_ = *((ushort128*)&p_.v1) + d_.v1; \
        const ushort128 r2_ = *((ushort128*)&p_.v2) + d_.v2; \
        (V1) = *((bfloat128*)&r1_); \
        (V2) = *((bfloat128*)&r2_); \
    } while (0)

// Exact table-free E2M1 packed nibble unpack (low nibble -> LO, high nibble -> HI) into Gaudi2 fp8_143 * 2^-6.
#define G2M_MXFP4_UNPACK_ASH(WW, LO, HI) do { \
        const char256 ws_ = *((char256*)&(WW)); \
        const char256 w4_ = ws_ << 4; \
        const char256 ah_ = v_i8_ash_b(ws_, (char)-2, 0); \
        const char256 al_ = v_i8_ash_b(w4_, (char)-2, 0); \
        (LO) = *((uchar256*)&al_) & (uchar256)0x9c; \
        (HI) = *((uchar256*)&ah_) & (uchar256)0x9c; \
    } while (0)

// Convert two natural-order float64 vectors (lo = [0..63], hi = [64..127]) into split even/odd order
// (v1 = [0,2,4,...,126], v2 = [1,3,5,...,127]) matching v_convert_bf16_to_f32_all_b / v_convert_f32_to_bf16_all_b!
static inline float64_pair_t g2m_nat_to_eo(float64 lo, float64 hi) {
    const uint64 lanes = read_lane_id_4b_b();
    const uint64 l8 = lanes & 7;
    const uint64 g1_bit = (lanes & 8) << 2;
    const uint64 eo_idx = v_u32_sel_less_u32_b(l8, 4, l8 << 1, ((l8 - 4) << 1) | 1);
    const uint64 shuf_eo_u = (eo_idx | g1_bit | 0x80) * 0x01010101;
    const uint64 shuf_x4_u = ((l8 ^ 4) | g1_bit | 0x80) * 0x01010101;
    const uchar256 shuf_eo = *((uchar256*)&shuf_eo_u);
    const uchar256 shuf_x4 = *((uchar256*)&shuf_x4_u);
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    const float64 a = v_f32_shuffle_b(lo, shuf_eo, 0, lo);
    const float64 a_sw4 = v_f32_shuffle_b(v_f32_mov_group_b(a, 0xffffffff, swap_g, a), shuf_x4, 0, a);
    const float64 a_ev = v_f32_sel_less_u32_b(l8, 4, a, a_sw4);
    const float64 a_od = v_f32_sel_less_u32_b(l8, 4, a_sw4, a);

    const float64 b = v_f32_shuffle_b(hi, shuf_eo, 0, hi);
    const float64 b_sw4 = v_f32_shuffle_b(v_f32_mov_group_b(b, 0xffffffff, swap_g, b), shuf_x4, 0, b);
    const float64 b_ev = v_f32_sel_less_u32_b(l8, 4, b, b_sw4);
    const float64 b_od = v_f32_sel_less_u32_b(l8, 4, b_sw4, b);

    const float64 a_ev_g1 = v_f32_mov_group_b(a_ev, 0xffffffff, swap_g, a_ev);
    const float64 b_ev_g1 = v_f32_mov_group_b(b_ev, 0xffffffff, swap_g, b_ev);
    const float64 a_od_g0 = v_f32_mov_group_b(a_od, 0xffffffff, swap_g, a_od);
    const float64 b_od_g0 = v_f32_mov_group_b(b_od, 0xffffffff, swap_g, b_od);

    float64 ev = v_f32_mov_dual_group_all_b(a_ev,    0xffffffff, 0, 2, 0, 0, SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1, 0.0f);
    ev =         v_f32_mov_dual_group_all_b(a_ev_g1, 0xffffffff, 1, 3, 0, 0, SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1, ev);
    ev =         v_f32_mov_dual_group_all_b(b_ev,    0xffffffff, 0, 0, 0, 2, SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, ev);
    ev =         v_f32_mov_dual_group_all_b(b_ev_g1, 0xffffffff, 0, 0, 1, 3, SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, ev);

    float64 od = v_f32_mov_dual_group_all_b(a_od_g0, 0xffffffff, 0, 2, 0, 0, SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP1, 0.0f);
    od =         v_f32_mov_dual_group_all_b(a_od,    0xffffffff, 1, 3, 0, 0, SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP1, od);
    od =         v_f32_mov_dual_group_all_b(b_od_g0, 0xffffffff, 0, 0, 0, 2, SW_WR_LOWER_GROUP2 | SW_WR_LOWER_GROUP3, od);
    od =         v_f32_mov_dual_group_all_b(b_od,    0xffffffff, 0, 0, 1, 3, SW_WR_UPPER_GROUP2 | SW_WR_UPPER_GROUP3, od);

    float64_pair_t res;
    res.v1 = ev;
    res.v2 = od;
    return res;
}

// Inverse of g2m_nat_to_eo: interleave split even [e0..e63] and odd [o0..o63] back to natural pairs
//   res.v1 = [e0, o0, e1, o1, ..., e31, o31]
//   res.v2 = [e32, o32, e33, o33, ..., e63, o63]
static inline float64_pair_t g2m_eo_to_nat(float64 even_in, float64 odd_in) {
    const uint64 lanes = read_lane_id_4b_b();
    const uint64 l8 = lanes & 7;
    const uint64 g1_bit = (lanes & 8) << 2;
    const uint64 shuf_lo_u = ((l8 >> 1) | g1_bit | 0x80) * 0x01010101;
    const uint64 shuf_hi_u = (((l8 >> 1) + 4) | g1_bit | 0x80) * 0x01010101;
    const uchar256 shuf_lo = *((uchar256*)&shuf_lo_u);
    const uchar256 shuf_hi = *((uchar256*)&shuf_hi_u);
    const uint64 is_od = lanes & 1;
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    const float64 e_lo = v_f32_shuffle_b(even_in, shuf_lo, 0, even_in);
    const float64 o_lo = v_f32_shuffle_b(odd_in,  shuf_lo, 0, odd_in);
    const float64 e_hi = v_f32_shuffle_b(even_in, shuf_hi, 0, even_in);
    const float64 o_hi = v_f32_shuffle_b(odd_in,  shuf_hi, 0, odd_in);

    const float64 p_lo = v_f32_sel_eq_u32_b(is_od, 0, e_lo, o_lo);
    const float64 p_hi = v_f32_sel_eq_u32_b(is_od, 0, e_hi, o_hi);
    const float64 p_lo_sw = v_f32_mov_group_b(p_lo, 0xffffffff, swap_g, p_lo);
    const float64 p_hi_sw = v_f32_mov_group_b(p_hi, 0xffffffff, swap_g, p_hi);

    float64 lo = v_f32_mov_dual_group_all_b(p_lo,    0xffffffff, 0, 0, 1, 0, SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP2, 0.0f);
    lo =         v_f32_mov_dual_group_all_b(p_lo_sw, 0xffffffff, 0, 0, 0, 1, SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP3, lo);
    lo =         v_f32_mov_dual_group_all_b(p_hi_sw, 0xffffffff, 0, 0, 1, 0, SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP2, lo);
    lo =         v_f32_mov_dual_group_all_b(p_hi,    0xffffffff, 0, 0, 0, 1, SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP3, lo);

    float64 hi = v_f32_mov_dual_group_all_b(p_lo,    0xffffffff, 2, 0, 3, 0, SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP2, 0.0f);
    hi =         v_f32_mov_dual_group_all_b(p_lo_sw, 0xffffffff, 0, 2, 0, 3, SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP3, hi);
    hi =         v_f32_mov_dual_group_all_b(p_hi_sw, 0xffffffff, 2, 0, 3, 0, SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP2, hi);
    hi =         v_f32_mov_dual_group_all_b(p_hi,    0xffffffff, 0, 2, 0, 3, SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP3, hi);

    float64_pair_t res;
    res.v1 = lo;
    res.v2 = hi;
    return res;
}

// Pack 256 natural-order BF16 elements (x0=[0..127], x1=[128..255]) scaled by `scale` -> natural FP8_143 (u8[0..255]).
// Clamps to [-240.0f, +240.0f] so 0x78..0x7F IEEE FP8 Inf/NaN encodings can never be emitted.
static inline uchar256 g2m_bf16_pair_to_f8_143(bfloat128 x0, bfloat128 x1, float scale) {
    const float64_pair_t fa = v_convert_bf16_to_f32_all_b(x0);
    const float64_pair_t fb = v_convert_bf16_to_f32_all_b(x1);
    const float64 sv = (float64)scale;
    const float64 lo = (float64)(-240.0f);
    const float64 hi = (float64)(240.0f);
    const float64 a1 = v_f32_min_b(v_f32_max_b(fa.v1 * sv, lo), hi);
    const float64 a2 = v_f32_min_b(v_f32_max_b(fa.v2 * sv, lo), hi);
    const float64 b1 = v_f32_min_b(v_f32_max_b(fb.v1 * sv, lo), hi);
    const float64 b2 = v_f32_min_b(v_f32_max_b(fb.v2 * sv, lo), hi);
    bfloat128_pair_t p;
    p.v1 = v_convert_f32_to_bf16_all_b(g2m_nat_to_eo(a1, b1));
    p.v2 = v_convert_f32_to_bf16_all_b(g2m_nat_to_eo(a2, b2));
    const minifloat256 f8 = v_convert_bf16_to_f8_all_b(p);
    return *((uchar256*)&f8);
}

typedef struct {
    float64 scale;
    bfloat128 inv_bf16;
} g2m_pot_scale_t;

// Compute tight power-of-two scale = 2^p and exact BF16 inverse = 2^-p from row max |x| for Gaudi2 FP8_143 (max=240.0).
// Returns by value (zero pointer address-space casts and zero VLM spills); amax must be non-negative broadcast scalar.
static inline g2m_pot_scale_t g2m_pot_scale_from_amax(float64 amax) {
    const int64 bits = as_int64(amax);
    const int64 exp = (bits >> 23) & 0xff;
    const int64 man = bits & 0x7fffff;
    // 240.0f = 1.875 * 2^7 = 0x43700000 (exp=134, man=0x700000)
    int64 power = exp - 134 + v_i32_sel_grt_i32_b(man, 0x700000, 1, 0);
    power = v_i32_min_b(v_i32_max_b(power, -64), 64);
    power = v_i32_sel_eq_f32_b(amax, 0.0f, 0, power);
    const float64 inv = as_float64((127 - power) << 23);
    float64_pair_t inv_p;
    inv_p.v1 = inv;
    inv_p.v2 = inv;
    g2m_pot_scale_t res;
    res.scale = as_float64((power + 127) << 23);
    res.inv_bf16 = v_convert_f32_to_bf16_all_b(inv_p);
    return res;
}

// Exact float scale (239/amax -> BF16 inv, exact reciprocal scale) for 2x tighter FP8_143 dynamic quantization.
static inline g2m_pot_scale_t g2m_exact_scale_from_amax(float64 amax) {
    const float64 safe_a = v_f32_max_b(amax, 1.0e-30f);
    const float64 inv_f = 239.0f * g2m_recip(safe_a);
    float64_pair_t inv_p;
    inv_p.v1 = inv_f;
    inv_p.v2 = inv_f;
    const bfloat128 inv_b = v_convert_f32_to_bf16_all_b(inv_p);
    const float64_pair_t inv_q = v_convert_bf16_to_f32_all_b(inv_b);
    const float64 inv_use = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 0.0f, inv_q.v1);
    const float64 sc_raw = g2m_recip(v_f32_max_b(inv_q.v1, 1.0e-30f));
    float64_pair_t ip2;
    ip2.v1 = inv_use;
    ip2.v2 = inv_use;
    g2m_pot_scale_t res;
    res.scale = v_f32_sel_leq_f32_b(amax, 1.0e-30f, 1.0f, sc_raw);
    res.inv_bf16 = v_convert_f32_to_bf16_all_b(ip2);
    return res;
}

// Fast 12-op native linear BF16[0..127] -> FP8_143[0..127] pack (RHNE + clip to +-240, subnormal flush -> 0).
static inline uchar256 g2m_bf16_to_f8_143_lo128(bfloat128 x) {
    const minifloat256 sp_f = v_convert_bf16_to_f8_b(x, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0);
    const uchar256 sp = *((const uchar256*)&sp_f);
    uchar256 pk = v_u8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
    pk = v_u8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    uchar256 raw = v_u8_mov_dual_group_pack_b(pk, SW_PACK21, (uchar256)0);
    return v_u8_sel_eq_u8_b(raw & (uchar256)0x78, (uchar256)0, (uchar256)0, raw);
}

// Fast dual-chunk linear BF16[0..127] + BF16[128..255] -> natural FP8_143[0..255] pack (0 F32 upcast, 0 g2m_nat_to_eo).
static inline uchar256 g2m_bf16_pair_to_f8_143_fast(bfloat128 lo, bfloat128 hi) {
    uchar256 p0 = g2m_bf16_to_f8_143_lo128(lo);
    const uchar256 p1 = g2m_bf16_to_f8_143_lo128(hi);
    p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

// Same as g2m_bf16_to_f8_143_lo128, but preserves IEEE FP8_143 subnormals (exp == 0) for full 8x extra dynamic range.
static inline uchar256 g2m_bf16_to_f8_143_lo128_sub(bfloat128 x) {
    const minifloat256 sp_f = v_convert_bf16_to_f8_b(x, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0);
    const uchar256 sp = *((const uchar256*)&sp_f);
    uchar256 pk = v_u8_pack_b(sp, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
    pk = v_u8_pack_b(sp, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_u8_mov_dual_group_pack_b(pk, SW_PACK21, (uchar256)0);
}

static inline uchar256 g2m_bf16_pair_to_f8_143_fast_sub(bfloat128 lo, bfloat128 hi) {
    uchar256 p0 = g2m_bf16_to_f8_143_lo128_sub(lo);
    const uchar256 p1 = g2m_bf16_to_f8_143_lo128_sub(hi);
    p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

typedef struct {
    float64 scale;
    float64 inv;
} g2m_f32_scale_t;

// Exact F32 dynamic scale (239/amax) with full FP32 reciprocal (eliminates BF16 inv truncation & double rounding).
// Sanitizes NaN/Inf via g2m_finite_abs_f32 and clamps safe_a to [1e-30, 1e30] so both inv and scale stay finite normal.
static inline g2m_f32_scale_t g2m_exact_scale_f32_from_amax(float64 amax) {
    const float64 clean_a = g2m_finite_abs_f32(amax);
    const float64 safe_a = v_f32_min_b(v_f32_max_b(clean_a, 1.0e-30f), 1.0e30f);
    const float64 inv_f = 239.0f * g2m_recip(safe_a);
    const float64 sc_raw = g2m_recip(v_f32_max_b(inv_f, 1.0e-30f));
    g2m_f32_scale_t res;
    res.scale = v_f32_sel_leq_f32_b(clean_a, 1.0e-30f, 1.0f, sc_raw);
    res.inv   = v_f32_sel_leq_f32_b(clean_a, 1.0e-30f, 0.0f, inv_f);
    return res;
}

// Sanitize all 16 IEEE FP8_143 E=15 poison codewords ([0x78..0x7F, 0xF8..0xFF]) to 0x00 before MME consumption.
static inline uchar256 g2m_f8_143_sanitize_e15(uchar256 raw) {
    return v_u8_sel_eq_u8_b(raw & (uchar256)0x78, (uchar256)0x78, (uchar256)0, raw);
}

// Single-rounding F32 -> FP8_143 clamp + sanitize helper (eliminates BF16 intermediate double rounding).
static inline float64 g2m_f32_clamp_f8_143_safe(float64 x) {
    const float64 lo_c = -240.0f, hi_c = 240.0f;
    const uint64 is_nan = v_u32_sel_grt_u32_b(as_uint64(x) & 0x7fffffffu, 0x7f800000u, 1u, 0u);
    const float64 cl = v_f32_min_b(v_f32_max_b(x, lo_c), hi_c);
    return v_f32_sel_neq_u32_b(is_nan, 0u, 0.0f, cl);
}

// Pack 128 F32 elements (even64, odd64 matching v_convert_bf16_to_f32_all_b) -> natural FP8_143[0..127] with subnormals.
static inline uchar256 g2m_f32_pair_to_f8_143_lo128_sub(float64 ev, float64 od) {
    minifloat256 sp = v_convert_f32_to_f8_b(ev, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0);
    sp = v_convert_f32_to_f8_b(od, 2, SW_RHNE | SW_CLIP_FP, sp);
    const uchar256 sp_u = *((const uchar256*)&sp);
    uchar256 pk = v_u8_pack_b(sp_u, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
    pk = v_u8_pack_b(sp_u, SW_GROUP_1 | SW_STRIDE_2, pk);
    return v_u8_mov_dual_group_pack_b(pk, SW_PACK21, (uchar256)0);
}

static inline uchar256 g2m_f32_pair_to_f8_143_lo128_sub_safe(float64 ev, float64 od) {
    return g2m_f8_143_sanitize_e15(
        g2m_f32_pair_to_f8_143_lo128_sub(g2m_f32_clamp_f8_143_safe(ev),
                                         g2m_f32_clamp_f8_143_safe(od)));
}

// Pack 256 F32 elements (a=[0..127], b=[128..255] in even64/odd64) -> natural FP8_143[0..255] with subnormals.
static inline uchar256 g2m_f32_quad_to_f8_143_sub(float64 a_ev, float64 a_od, float64 b_ev, float64 b_od) {
    uchar256 p0 = g2m_f32_pair_to_f8_143_lo128_sub(a_ev, a_od);
    const uchar256 p1 = g2m_f32_pair_to_f8_143_lo128_sub(b_ev, b_od);
    p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

static inline uchar256 g2m_f32_quad_to_f8_143_sub_safe(float64 a_ev, float64 a_od, float64 b_ev, float64 b_od) {
    uchar256 p0 = g2m_f32_pair_to_f8_143_lo128_sub_safe(a_ev, a_od);
    const uchar256 p1 = g2m_f32_pair_to_f8_143_lo128_sub_safe(b_ev, b_od);
    p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 0, 2, MkWr(1, 1), p0);
    p0 = v_u8_mov_dual_group_b(p1, 0xffffffff, 1, 3, MkWr(1, 1), p0);
    return p0;
}

typedef struct {
    uchar256 hi;
    uchar256 lo;
} g2m_u8_pair_t;

// Encode 256 normalized F32 elements (in ~[-240, 240]) -> Hi + Lo (x16 residual) natural FP8_143[0..255] with subnormals.
// 4-way lockstep pack interleaves Hi & Lo pack chains to hide 4-cycle VPU shuffle/pack stalls (100% bit-exact!).
static inline g2m_u8_pair_t g2m_f32_quad_to_f8_143_hilo(float64 a_ev, float64 a_od, float64 b_ev, float64 b_od) {
    const float64 lo_c = -240.0f, hi_c = 240.0f;
    a_ev = v_f32_min_b(v_f32_max_b(a_ev, lo_c), hi_c);
    a_od = v_f32_min_b(v_f32_max_b(a_od, lo_c), hi_c);
    b_ev = v_f32_min_b(v_f32_max_b(b_ev, lo_c), hi_c);
    b_od = v_f32_min_b(v_f32_max_b(b_od, lo_c), hi_c);

    minifloat256 sp0 = v_convert_f32_to_f8_b(a_ev, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0);
    minifloat256 sp1 = v_convert_f32_to_f8_b(b_ev, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0);
    sp0 = v_convert_f32_to_f8_b(a_od, 2, SW_RHNE | SW_CLIP_FP, sp0);
    sp1 = v_convert_f32_to_f8_b(b_od, 2, SW_RHNE | SW_CLIP_FP, sp1);

    // Even bytes of sp0/sp1 hold the exact quantized [0..127] / [128..255] values with 0 shuffles!
    const bfloat128 hb0 = v_convert_f8_to_bf16_all_b(sp0).v1;
    const bfloat128 hb1 = v_convert_f8_to_bf16_all_b(sp1).v1;
    const float64_pair_t h0 = v_convert_bf16_to_f32_all_b(hb0);
    const float64_pair_t h1 = v_convert_bf16_to_f32_all_b(hb1);
    const float64 r0e = (a_ev - h0.v1) * 16.0f;
    const float64 r1e = (b_ev - h1.v1) * 16.0f;
    const float64 r0o = (a_od - h0.v2) * 16.0f;
    const float64 r1o = (b_od - h1.v2) * 16.0f;

    minifloat256 sp2 = v_convert_f32_to_f8_b(r0e, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0);
    minifloat256 sp3 = v_convert_f32_to_f8_b(r1e, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0);
    sp2 = v_convert_f32_to_f8_b(r0o, 2, SW_RHNE | SW_CLIP_FP, sp2);
    sp3 = v_convert_f32_to_f8_b(r1o, 2, SW_RHNE | SW_CLIP_FP, sp3);

    const uchar256 sp0_u = *((const uchar256*)&sp0);
    const uchar256 sp1_u = *((const uchar256*)&sp1);
    const uchar256 sp2_u = *((const uchar256*)&sp2);
    const uchar256 sp3_u = *((const uchar256*)&sp3);
    uchar256 pk0 = v_u8_pack_b(sp0_u, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
    uchar256 pk1 = v_u8_pack_b(sp1_u, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
    uchar256 pk2 = v_u8_pack_b(sp2_u, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
    uchar256 pk3 = v_u8_pack_b(sp3_u, SW_GROUP_0 | SW_STRIDE_2, (uchar256)0);
    pk0 = v_u8_pack_b(sp0_u, SW_GROUP_1 | SW_STRIDE_2, pk0);
    pk1 = v_u8_pack_b(sp1_u, SW_GROUP_1 | SW_STRIDE_2, pk1);
    pk2 = v_u8_pack_b(sp2_u, SW_GROUP_1 | SW_STRIDE_2, pk2);
    pk3 = v_u8_pack_b(sp3_u, SW_GROUP_1 | SW_STRIDE_2, pk3);
    uchar256 hi0       = v_u8_mov_dual_group_pack_b(pk0, SW_PACK21, (uchar256)0);
    const uchar256 hi1 = v_u8_mov_dual_group_pack_b(pk1, SW_PACK21, (uchar256)0);
    uchar256 lo0       = v_u8_mov_dual_group_pack_b(pk2, SW_PACK21, (uchar256)0);
    const uchar256 lo1 = v_u8_mov_dual_group_pack_b(pk3, SW_PACK21, (uchar256)0);
    hi0 = v_u8_mov_dual_group_b(hi1, 0xffffffff, 0, 2, MkWr(1, 1), hi0);
    lo0 = v_u8_mov_dual_group_b(lo1, 0xffffffff, 0, 2, MkWr(1, 1), lo0);
    hi0 = v_u8_mov_dual_group_b(hi1, 0xffffffff, 1, 3, MkWr(1, 1), hi0);
    lo0 = v_u8_mov_dual_group_b(lo1, 0xffffffff, 1, 3, MkWr(1, 1), lo0);

    g2m_u8_pair_t res;
    res.hi = hi0;
    res.lo = lo0;
    return res;
}

// Load [cos, sin] for position `pos` into 64-lane vectors (lanes 0..31 = 1.0/0.0, lanes 32..63 = cos/sin).
// Supports BOTH 2D angle-addition decomposed [dim0, d1, 2] tables (G2M_ROPE_2D=1, ~1 MiB up to 1M+!)
// and 1D [dim0, max_pos] tables, with BOTH half-width (dim0=32) and full-width (dim0=64).
#define G2M_LOAD_ROPE_CS_FL(COS_T, SIN_T, POS, FLAGS, C_OUT, S_OUT) do { \
        const int g2m_r0_ = (get_dim_size((COS_T), 0) == 32) ? -32 : 0; \
        if (get_dim_size((COS_T), 2) == 2) { \
            const int g2m_p_ = (POS); \
            const int g2m_lo_ = (g2m_p_ < 0) ? -1 : (g2m_p_ & 1023); \
            const int g2m_hi_ = g2m_p_ >> 10; \
            int5 rc0_ = {g2m_r0_, g2m_lo_, 0, 0, 0}; \
            int5 rc1_ = {g2m_r0_, g2m_hi_, 1, 0, 0}; \
            const float64 ca_ = v_f32_ld_tnsr_b(rc0_, (COS_T), (FLAGS)); \
            const float64 sa_ = v_f32_ld_tnsr_b(rc0_, (SIN_T), (FLAGS)); \
            const float64 cb_ = v_f32_ld_tnsr_b(rc1_, (COS_T), (FLAGS)); \
            const float64 sb_ = v_f32_ld_tnsr_b(rc1_, (SIN_T), (FLAGS)); \
            (C_OUT) = ca_ * cb_ - sa_ * sb_; \
            (S_OUT) = sa_ * cb_ + ca_ * sb_; \
        } else { \
            int5 rc_ = {g2m_r0_, (POS), 0, 0, 0}; \
            (C_OUT) = v_f32_ld_tnsr_b(rc_, (COS_T), (FLAGS)); \
            (S_OUT) = v_f32_ld_tnsr_b(rc_, (SIN_T), (FLAGS)); \
        } \
    } while (0)

#define G2M_LOAD_ROPE_CS(COS_T, SIN_T, POS, C_OUT, S_OUT) \
    G2M_LOAD_ROPE_CS_FL((COS_T), (SIN_T), (POS), 0, (C_OUT), (S_OUT))

// ---------------------------------------------------------------------------------------------
// KV-ABI v2 (Phase 4A W2) scalar helpers: packed SRF slot_fold = K | (slot_base << 8) | (t0 << 16).
//   slot_fold == 0 -> legacy v1 addressing (slot derived from tensor dims, bit-identical to v1);
//   slot_fold != 0 && K == 0 -> constant-slot addressing kv_b = slot_base for any T (0 udiv; e.g. (sb << 8) | (1 << 16));
//   slot_fold != 0 && K >  0 -> folded addressing kv_b = slot_base + (t0 + t) / K.
// All K in {0, 1, 2, 3, 6} (and every legacy T / n_slots ratio actually used) resolve WITHOUT the
// udiv_4step sequence (libtpcsim_shared.so 1.24.1 Gen3 udiv.u32 defect) via exact mul-shift:
//   x * 43691 >> 17 == x / 3 and x * 43691 >> 18 == x / 6 for 0 <= x <= 65535.
// ---------------------------------------------------------------------------------------------
#define G2M_KV_PAGE_ROWS  8192   // idx_k rows (64 B + 4 B sc) per 544 KiB unified page frame
#define G2M_KV_PAGE_QUADS 2048   // 4-key quads per page frame (= G2M_KV_PAGE_ROWS / 4)

static inline int g2m_div_k_fold(int x, int K) {
    if (K <= 0) return 0;
    if (K == 1) return x;
    if (K == 2) return x >> 1;
    if (K == 3) return (int)(((unsigned int)x * 43691u) >> 17);
    if (K == 4) return x >> 2;
    if (K == 6) return (int)(((unsigned int)x * 43691u) >> 18);
    if (K == 8) return x >> 3;
    if (K == 12) return (int)(((unsigned int)x * 43691u) >> 19);
    return x / K;  // cold fallback only (never hit by legacy T/n ratios {1,2,3,4,6,8,12} or folded K)
}

// Legacy v1 k_per_slot = (T > n_slots) ? T / n_slots : 1, resolved without udiv for the used ratios.
static inline int g2m_legacy_k_per_slot(int T, int n_slots) {
    if (T <= n_slots) return 1;
    if (T == n_slots * 12) return 12;
    if (T == n_slots * 8) return 8;
    if (T == n_slots * 6) return 6;
    if (T == n_slots * 4) return 4;
    if (T == n_slots * 3) return 3;
    if (T == n_slots * 2) return 2;
    return T / n_slots;
}

static inline int g2m_resolve_kv_b(int t, int multi_kv, int k_per_slot, int slot_fold) {
    if (slot_fold != 0) {
        return ((slot_fold >> 8) & 0xff) + g2m_div_k_fold(((slot_fold >> 16) & 0xffff) + t, slot_fold & 0xff);
    }
    return multi_kv ? g2m_div_k_fold(t, k_per_slot) : 0;
}

// wpos % mod_cap for wpos >= 0 (mod_cap <= 0 -> linear); power-of-two caps use a mask (no udiv).
static inline int g2m_mod_cap(int wpos, int mod_cap) {
    if (mod_cap <= 0) return wpos;
    const int mask = mod_cap - 1;
    if ((mod_cap & mask) == 0) return wpos & mask;
    while (wpos >= mod_cap) wpos -= mod_cap;
    return wpos;
}

// ---------------------------------------------------------------------------------------------
// Phase 8 W1.2: General Tree Descriptor in pos_buf[0..63] (+0 B HBM, 0 TPC ABI changes!)
//   pos_buf[0..15]  : pos[t] = pos0 + dep[t]
//   pos_buf[16]     : G2M_GEN_TREE_MAGIC (0x54524545) when general tree active, else 0
//   pos_buf[17]     : (verify_N & 0xff) | ((n_r2 & 0xff) << 8)
//   pos_buf[18]     : pos0
//   pos_buf[21..36] : par_r2[t] = u8(par[t]) | (u8(r2_off[t]) << 8) | (u8(dep[t]) << 16) | (u8(r2_clen_delta[t]) << 24)
//   pos_buf[37..52] : vis[t]    = u16(anc_mask[t]) | (u16(r2_vis_mask[t]) << 16)
// ---------------------------------------------------------------------------------------------
#define G2M_GEN_TREE_MAGIC 0x54524545

static inline int g2m_pos_is_gen_tree(tensor pos_buf) {
    if (get_dim_size(pos_buf, 0) < 53) return 0;
    int5 c16 = {16, 0, 0, 0, 0};
    return (s_i32_ld_g((__global__ int*)gen_addr(c16, pos_buf)) == G2M_GEN_TREE_MAGIC) ? 1 : 0;
}

// Load 16-bit ancestor bitmask (bits = strictly increasing physical node IDs along root..node_idx, supports depths 0..15!).
static inline int g2m_gen_tree_anc_mask(tensor pos_buf, int node_idx) {
    int5 vc = {37 + node_idx, 0, 0, 0, 0};
    return s_i32_ld_g((__global__ int*)gen_addr(vc, pos_buf)) & 0xffff;
}

// Build 24-bit packed ancestor lookup table (legacy helper, depths 0..5 only; use g2m_gen_tree_anc_mask + nth_anc for N>=8!).
static inline int g2m_gen_tree_anc_pack(tensor pos_buf, int node_idx) {
    int cur = node_idx;
    int pk = 0;
    for (int hop = 0; hop < 6; ++hop) {
        int5 pc = {21 + cur, 0, 0, 0, 0};
        const int word = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
        const int dep = (word >> 16) & 0xff;
        const int par = (int)((signed char)(word & 0xff));
        pk |= ((cur & 0xf) << (dep << 2));
        if (par < 0 || cur == 0) break;
        cur = par;
    }
    return pk;
}

// Return physical node id (0..15) of the d-th ancestor (d = 0..15) from 16-bit anc_mask (0 VLM spills!).
static inline int g2m_gen_tree_nth_anc(int vis_mask, int d) {
    if (d < 0 || d >= 16) return 0;
    unsigned int m = (unsigned int)(vis_mask & 0xffff);
    for (int i = 0; i < d && m != 0u; ++i) {
        m &= (m - 1u);
    }
    return (m != 0u) ? s_u32_find_first(m, SW_FIND_ONE | SW_LSB) : 0;
}

// Vectorized 16-bit visibility mask check: masks lanes where j_v in [base_spec, base_spec + n_spec)
// and bit (j_v - base_spec) of vis_mask is 0 to -1.0e30f! (0 branches, 0 VLM spills!)
static inline float64 g2m_mask_gen_tree_scores(float64 acc, int64 j_v, int base_spec, int n_spec, int vis_mask) {
    const int64 rel = j_v - base_spec;
    const int64 sh = v_i32_min_b(v_i32_max_b(rel, 0), 31);
    const uint64 bit = ((uint64)1u) << (uint64)sh;
    const int64 ok_bit = *((const int64*)&bit) & vis_mask;
    const bool64 in_rng = v_i32_cmp_geq_b(rel, 0) & v_i32_cmp_less_b(rel, n_spec);
    const bool64 bad = in_rng & v_i32_cmp_eq_b(ok_bit, 0);
    return v_f32_mov_vb((float64)(-1.0e30f), 0, acc, bad, 0);
}

// ---------------------------------------------------------------------------------------------
// Phase 9C W9C-4A: Multi-Stream General Tree Descriptor in pos_buf[64..195] (+0 B HBM, 0 ABI changes!)
//   pos_buf[0..47]          : pos[t] = pos0_b + dep[kk] for t = b*6 + kk (B_local <= 8, K = 6)
//   pos_buf[64]             : G2M_MULTI_TREE_MAGIC (0x54524546) when multi-stream tree active, else 0
//   pos_buf[65]             : (B_local & 0xff) | (6 << 8)
//   Per stream b in [0..7], base_b = 68 + (b << 4):
//     pos_buf[base_b + 0]   : hdr = (is_tree_act & 1) | ((actual_N & 0x7f) << 1) | ((n_r2 & 0xff) << 8)
//     pos_buf[base_b + 1]   : pos0_b
//     pos_buf[base_b + 2+k] : par_r2[k] (k=0..5, identical bit fields to C1 pos_buf[21..36])
//     pos_buf[base_b + 8+k] : vis[k]    (k=0..5, identical bit fields to C1 pos_buf[37..52])
// ---------------------------------------------------------------------------------------------
#define G2M_MULTI_TREE_MAGIC 0x54524546

static inline int g2m_pos_is_multi_tree(tensor pos_buf) {
    if (get_dim_size(pos_buf, 0) < 196) return 0;
    int5 c64 = {64, 0, 0, 0, 0};
    return (s_i32_ld_g((__global__ int*)gen_addr(c64, pos_buf)) == G2M_MULTI_TREE_MAGIC) ? 1 : 0;
}

static inline int g2m_mtree_hdr(tensor pos_buf, int b) {
    int5 c = {68 + (b << 4), 0, 0, 0, 0};
    return s_i32_ld_g((__global__ int*)gen_addr(c, pos_buf));
}

static inline int g2m_mtree_pos0(tensor pos_buf, int b) {
    int5 c = {69 + (b << 4), 0, 0, 0, 0};
    return s_i32_ld_g((__global__ int*)gen_addr(c, pos_buf));
}

static inline int g2m_mtree_par_r2(tensor pos_buf, int b, int kk) {
    int5 c = {70 + (b << 4) + kk, 0, 0, 0, 0};
    return s_i32_ld_g((__global__ int*)gen_addr(c, pos_buf));
}

static inline int g2m_mtree_vis(tensor pos_buf, int b, int kk) {
    int5 c = {76 + (b << 4) + kk, 0, 0, 0, 0};
    return s_i32_ld_g((__global__ int*)gen_addr(c, pos_buf));
}

// Build 24-bit packed ancestor lookup table for multi-stream tree (stream b, local node kk in 0..5).
static inline int g2m_mtree_anc_pack(tensor pos_buf, int b, int kk) {
    int cur = kk;
    int pk = 0;
    const int pbase = 70 + (b << 4);
    for (int hop = 0; hop < 6; ++hop) {
        int5 pc = {pbase + cur, 0, 0, 0, 0};
        const int word = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
        const int dep = (word >> 16) & 0xff;
        const int par = (int)((signed char)(word & 0xff));
        pk |= ((cur & 0xf) << (dep << 2));
        if (par < 0 || cur == 0) break;
        cur = par;
    }
    return pk;
}

// ---------------------------------------------------------------------------------------------
// Wave 2A (R1-4): Pure-VPU 6-stage Walsh-Hadamard Transform WHT-64 (0 LUT, 0 st_g, 0 VLM spills)
//   - g2m_wht64_raw_f32(x): unnormalized H_64 * x, where H_64 = H_2^(x6), H_64^T * H_64 = 64 * I_64.
//   - g2m_wht64_f32(x):     orthonormal Q_64 * x = (H_64 * x) * 0.125f (exact 2^-3 scaling, 0 ULP).
//     Q_64^T = Q_64, Q_64^2 = I_64, ||Q_64 x||_2 == ||x||_2, dot(Q_64 x, Q_64 w) == dot(x, w).
//   - Exact divisibility: EP8 F = 2304 = 36 * 64; TP4 F_loc = 576 = 9 * 64.
//   - Unified opt-in flag bits (default 0 => 100% bit-identical to pre-Wave-2A kernels):
//       G2M_SWIGLU_WHT64_BIT = 13 (par_shift & 0x2000) for moe_mme_swiglu_f8 & moe_swiglu_flat_f8
//       G2M_DEQ_WHT64_ROT_BIT = 16 (k_splits & 0x10000) for mxfp4_deq_f8_143
//       G2M_DEQ_WHT64_CS_BIT  = 17 (k_splits & 0x20000) optional BF16 c_scale write to tensor 3 (slot_idx < 0)
// ---------------------------------------------------------------------------------------------
#define G2M_SWIGLU_WHT64_BIT  13
#define G2M_DEQ_WHT64_ROT_BIT 16
#define G2M_DEQ_WHT64_CS_BIT  17

static inline float64 g2m_wht64_raw_f32(float64 x) {
    const uchar256 l1b = read_lane_id_1b_b();
    const uchar256 base_sh = ((l1b >> (unsigned char)2) & (unsigned char)7) |
                             (l1b & (unsigned char)0x20) | (unsigned char)0x80;
    const uint64 b32 = *((const uint64*)&base_sh);
    // Stage 1 (stride 1): intra-group shuffle + IEEE sign-bit flip
    {
        const float64 p = v_f32_shuffle_b(x, base_sh ^ (unsigned char)1, 0, x);
        x = p + as_float64(as_uint64(x) ^ (b32 << 31));
    }
    // Stage 2 (stride 2): intra-group shuffle + IEEE sign-bit flip
    {
        const float64 p = v_f32_shuffle_b(x, base_sh ^ (unsigned char)2, 0, x);
        x = p + as_float64(as_uint64(x) ^ ((b32 & 2u) << 30));
    }
    // Stage 3 (stride 4): intra-group shuffle + IEEE sign-bit flip
    {
        const float64 p = v_f32_shuffle_b(x, base_sh ^ (unsigned char)4, 0, x);
        x = p + as_float64(as_uint64(x) ^ ((b32 & 4u) << 29));
    }
    // Stage 4 (stride 8): cross-group swap within each 16-lane dual-group
    {
        const float64 p = v_f32_mov_group_b(x, 0xffffffff, 63, x);
        x = v_f32_mov_dual_group_all_b(p - x, 0xffffffff, 0, 1, 2, 3, MkWrA(2, 2, 2, 2), p + x);
    }
    // Stage 5 (stride 16): cross-dual-group (DG0<->DG1, DG2<->DG3)
    {
        const float64 p = v_f32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), x);
        x = v_f32_mov_dual_group_all_b(p - x, 0xffffffff, 0, 1, 2, 3, MkWrA(0, 3, 0, 3), p + x);
    }
    // Stage 6 (stride 32): cross-dual-group (DG0<->DG2, DG1<->DG3)
    {
        const float64 p = v_f32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), x);
        x = v_f32_mov_dual_group_all_b(p - x, 0xffffffff, 0, 1, 2, 3, MkWrA(0, 0, 3, 3), p + x);
    }
    return x;
}

static inline float64 g2m_wht64_f32(float64 x) {
    return g2m_wht64_raw_f32(x) * 0.125f;
}

// Single-rounding F32[0..63] -> sanitized FP8_143 bytes in low 8 bits of each uint32 lane (0 E=15 poison).
static inline uint64 g2m_f32_to_f8_143_u32_safe(float64 x) {
    const float64 xc = g2m_f32_clamp_f8_143_safe(x);
    const minifloat256 sp = v_convert_f32_to_f8_b(xc, 0, SW_RHNE | SW_CLIP_FP, (minifloat256)0);
    const uint64 u = *((const uint64*)&sp);
    return v_u32_sel_eq_u32_b(u & 0x78u, 0x78u, 0u, u);
}
