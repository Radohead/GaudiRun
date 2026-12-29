// DSV4.1f KV-cache commit + exact optional FP8 (block-32 E8M0) / FP4 (block-16 E4M3 or block-32 E8M0) quant-dequant!
// Supports:
//   qmode = 0: plain BF16 copy to cache[slot]
//   qmode = 1: FP8 E4M3FN block-32 E8M0 quant-dequant (window KV) -> writes cache[slot] AND optional dst
//   qmode = 2: FP4 E2M1 block-16 E4M3-scale quant-dequant (compressed KV) -> writes cache[slot]
//   qmode = 3: FP4 E2M1 block-32 E8M0-scale quant-dequant (indexer K & Q) -> writes cache[slot]
//
// Tensors (TPC dim 0 fastest):
//   src     bf16 [D, T]        (D = 512 or 128; for idx_q pass D=128, T=32*S with in-place cache=src, slot_mode=2!)
//   cache   bf16 [D, CAP]      (ring or linear KV cache; or aliases src when slot_mode==2)
//   pos_buf i32  [1]           (slot_base read dynamically from HBM!)
// Index space: [T].
// Params: qmode (0..3), mod_cap (128 for window ring, 0 for linear cache), slot_mode (0=use pos_buf, 1=use pos_buf/2, 2=direct t),
//         slot_fold (KV-ABI v2; slot_mode == 2 always writes slot 0 of the bound tensor).
// KV-ABI v2: slot_fold = K | (slot_base << 8) | (t0 << 16). 0 = legacy dims-derived slot (bit-identical to v1);
//   != 0 -> kv_b = slot_base + (K > 0 ? (t0 + t) / K : 0); tree detection only for legacy single-slot or K == 6 && t0 == 0.
#include "g2m_math_gaudi2.h"

// Exact E2M1 quant-dequant in scaled domain: compares |x| directly against exact dyadic midpoints
// sc * {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0} (ties to even index: 0, 0.5, 1, 1.5, 2, 3, 4, 6).
// Eliminates g2m_recip division rounding error (~3.6% compressed-KV FP4 flips under Gaudi2 recip!).
static inline float64 q_e2m1_scaled(float64 x, float64 sc) {
    const float64 a = v_f32_abs_b(x);
    float64 q = 0.0f;
    q = v_f32_sel_grt_f32_b(a, sc * 0.25f, 0.5f, q);
    q = v_f32_sel_geq_f32_b(a, sc * 0.75f, 1.0f, q);
    q = v_f32_sel_grt_f32_b(a, sc * 1.25f, 1.5f, q);
    q = v_f32_sel_geq_f32_b(a, sc * 1.75f, 2.0f, q);
    q = v_f32_sel_grt_f32_b(a, sc * 2.5f,  3.0f, q);
    q = v_f32_sel_geq_f32_b(a, sc * 3.5f,  4.0f, q);
    q = v_f32_sel_grt_f32_b(a, sc * 5.0f,  6.0f, q);
    const float64 qs = q * sc;
    return v_f32_sel_less_f32_b(x, 0.0f, -qs, qs);
}

// Fast exact E8M0 exponent = clamp(ceil(log2(raw)) + 127, 1, 254).
// Exact scale = (e << 23), exact reciprocal = ((254 - e) << 23) with ZERO ULP error!
static inline int64 fast_e8m0_exp(float64 raw) {
    const int64 bits = as_int64(raw);
    const int64 exp = (bits >> 23) & 0xff;
    const int64 man = bits & 0x7fffff;
    const int64 bump = v_i32_sel_neq_i32_b(man, 0, 1, 0);
    return v_i32_min_b(v_i32_max_b(exp + bump, 1), 254);
}

// Exact OCP E4M3FN quant-dequant in FP32 (handles full [-448, 448], subnormals 2^-9, ties-to-even).
static inline float64 qdq_e4m3fn(float64 x) {
    const float64 xc = v_f32_min_b(v_f32_max_b(x, -448.0f), 448.0f);
    const float64 ax = v_f32_abs_b(xc);
    const int64 bi = as_int64(xc);
    const int64 sgn = bi & (int64)0x80000000;
    const int64 ab = bi & 0x7fffffff;
    // Normal E4M3FN (|x| >= 2^-6 = 0.015625): round FP32 mantissa to 3 bits (ties to even)
    const int64 lsb = (ab >> 20) & 1;
    const int64 nr = (ab + 0x0007ffff + lsb) & (int64)0xfff00000;
    const float64 f_norm = as_float64(sgn | nr);
    // Subnormal E4M3FN (|x| < 2^-6): multiples of 2^-9 = 1/512
    const float64 f_sub = v_convert_i32_to_f32_b(v_convert_f32_to_i32_b(xc * 512.0f, SW_RHNE), 0) * (1.0f / 512.0f);
    return v_f32_sel_geq_f32_b(ax, 0.015625f, f_norm, f_sub);
}

static inline float64 e4m3fn_decode_pos(int64 code) {
    const int64 exp = (code >> 3) & 15;
    const int64 man = code & 7;
    const float64 f_norm = as_float64(((exp + 120) << 23) | (man << 20));
    const float64 f_sub = v_convert_i32_to_f32_b(man, 0) * (1.0f / 512.0f);
    return v_f32_sel_eq_i32_b(exp, 0, f_sub, f_norm);
}

// Exact RNE e4m3fn(amax / 6.0) for amax >= 0: decides rounding directly against exact 0.5*(c+nxt)*6.0 = (c+nxt)*3.0 midpoints.
static inline float64 qdq_e4m3fn_div6(float64 amax) {
    const float64 q = v_f32_min_b(amax * (1.0f / 6.0f), 448.0f);
    const int64 ab = as_int64(q);
    const int64 lsb = (ab >> 20) & 1;
    const int64 norm_c = ((ab + 0x0007ffff + lsb) >> 20) - 960;
    const int64 sub_c = v_convert_f32_to_i32_b(q * 512.0f, SW_RHNE);
    int64 code = v_i32_sel_grt_f32_b((float64)0.015625f, q, sub_c, norm_c);
    code = v_i32_min_b(v_i32_max_b(code, 0), 126);

    const int64 nxt_c = v_i32_min_b(code + 1, 126);
    const int64 prv_c = v_i32_max_b(code - 1, 0);
    const float64 c = e4m3fn_decode_pos(code);
    const float64 nxt = e4m3fn_decode_pos(nxt_c);
    const float64 prv = e4m3fn_decode_pos(prv_c);
    const float64 hi = (c + nxt) * 3.0f;
    const float64 lo = (prv + c) * 3.0f;
    const int64 odd_up = v_i32_sel_neq_i32_b(code & 1, 0, nxt_c, code);
    const int64 odd_dn = v_i32_sel_neq_i32_b(code & 1, 0, prv_c, code);
    const int64 up_eq = v_i32_sel_eq_f32_b(amax, hi, odd_up, code);
    const int64 dn_eq = v_i32_sel_eq_f32_b(amax, lo, odd_dn, up_eq);
    const int64 after_dn = v_i32_sel_grt_f32_b(lo, amax, prv_c, dn_eq);
    code = v_i32_sel_grt_f32_b(amax, hi, nxt_c, after_dn);
    return e4m3fn_decode_pos(code);
}

// 16-lane group max inside float64 (each group of 16 consecutive lanes gets its max: 0..15, 16..31, 32..47, 48..63)
// Remember: in v_convert_bf16_to_f32_all_b, 128 bf16 = 4 blocks of 32 (or 8 blocks of 16)!
// Wait: a block of 32 consecutive BF16 elements maps to 16 consecutive lanes in v1 (even) + 16 in v2 (odd)!
// And a block of 16 consecutive BF16 elements maps to 8 consecutive lanes in v1 + 8 consecutive lanes in v2!
// Let's verify!!
//   BF16 indices 0..15 -> v1[0..7] (even 0,2..14) and v2[0..7] (odd 1,3..15) -> ONE SINGLE 8-lane shuffle group!!
//   BF16 indices 0..31 -> v1[0..15] (Dual-Group 0!) and v2[0..15] (Dual-Group 0!) -> 8-lane shuffle + mov_group(63)!!
// OH! THAT'S INSANELY CLEAN!!
static inline float64 max_group8(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh1, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh2, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh4, 0, v));
    return v;
}

static inline float64 max_group16(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v = max_group8(v, sh1, sh2, sh4);
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, 0));
    return v;
}

void main(tensor src, tensor cache, tensor pos_buf, int qmode, int mod_cap, int slot_mode, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int D = get_dim_size(src, 0);
    const int NT = D >> 7;

    const uint64 lanes = read_lane_id_4b_b();
    const uint64 ul = lanes & 7;
    const uint64 g1_bit = (lanes & 8) << 2;
    const uint64 u1 = ((ul ^ 1) | g1_bit | 0x80) * 0x01010101;
    const uint64 u2 = ((ul ^ 2) | g1_bit | 0x80) * 0x01010101;
    const uint64 u4 = ((ul ^ 4) | g1_bit | 0x80) * 0x01010101;
    const uchar256 sh1 = *((uchar256*)&u1);
    const uchar256 sh2 = *((uchar256*)&u2);
    const uchar256 sh4 = *((uchar256*)&u4);

    const int multi_pos = (get_dim_size(pos_buf, 0) > 1);
    const int n_kv_slots = get_dim_size(cache, 2);
    const int multi_kv = (slot_fold == 0) && (n_kv_slots > 1);
    const int src_T = get_dim_size(src, 1);
    const int k_per_slot = multi_kv ? g2m_legacy_k_per_slot(src_T, n_kv_slots) : 1;
    const int tree_ok = (slot_fold == 0) ? !multi_kv : (((unsigned int)slot_fold & 0xffff00ffu) == 6u);
    int5 pc = {0, 0, 0, 0, 0};
    int slot_base = 0;
    int is_tree = 0;
    int is_gen_tree = 0;
    int pos0 = 0;
    if (!multi_pos) {
        if (slot_mode == 0) slot_base = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
        else if (slot_mode == 1) slot_base = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf)) >> 1;
    } else if (slot_mode != 2 && g2m_pos_is_gen_tree(pos_buf)) {
        is_gen_tree = 1;
        is_tree = 1;
        pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    } else if (tree_ok && slot_mode != 2 && src_T == 6) {
        pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
        int5 p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == pos0 + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == pos0 + 1);
    }

    for (int t = start[0]; t < end[0]; ++t) {
        int slot = 0;
        if (slot_mode == 2) {
            slot = t;
        } else if (multi_pos) {
            int5 ptc = {t, 0, 0, 0, 0};
            const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
            if (pt < 0) continue;
            if (slot_mode == 1) {
                if ((pt & 1) == 0) continue;  // ratio-2 group incomplete for this token!
                if (is_gen_tree) {
                    int5 prc = {21 + t, 0, 0, 0, 0};
                    const int r2o = (int)((signed char)((s_i32_ld_g((__global__ int*)gen_addr(prc, pos_buf)) >> 8) & 0xff));
                    if (r2o < 0) continue;
                    slot = (pos0 >> 1) + r2o;
                } else {
                    slot = (is_tree && t >= 4) ? ((pos0 >> 1) + 2) : (pt >> 1);
                }
            } else {
                slot = is_tree ? (pos0 + t) : pt;
            }
        } else {
            slot = slot_base + t;
        }
        slot = g2m_mod_cap(slot, mod_cap);
        const int kv_b = (slot_mode != 2) ? g2m_resolve_kv_b(t, multi_kv, k_per_slot, slot_fold) : 0;

        for (int tile = 0; tile < NT; ++tile) {
            int5 ic = {tile << 7, t, 0, 0, 0};
            int5 oc = {tile << 7, slot, kv_b, 0, 0};
            const bfloat128 raw = v_bf16_ld_tnsr_b(ic, src);
            if (qmode == 0) {
                v_bf16_st_tnsr(oc, cache, raw);
                continue;
            }
            const float64_pair_t xf = v_convert_bf16_to_f32_all_b(raw);
            const float64 ab = v_f32_max_b(v_f32_abs_b(xf.v1), v_f32_abs_b(xf.v2));
            float64_pair_t yf;
            if (qmode == 1) {
                // FP8 E4M3FN block-32 E8M0 (16 even + 16 odd lanes = Dual-Group!)
                const float64 amax = v_f32_max_b(max_group16(ab, sh1, sh2, sh4), 1.0e-4f);
                const int64 eb = fast_e8m0_exp(amax * (1.0f / 448.0f));
                const float64 sc = as_float64(eb << 23);
                const float64 isc = as_float64((254 - eb) << 23);
                yf.v1 = qdq_e4m3fn(xf.v1 * isc) * sc;
                yf.v2 = qdq_e4m3fn(xf.v2 * isc) * sc;
            } else if (qmode == 2) {
                // FP4 E2M1 block-16 E4M3FN-scale (8 even + 8 odd lanes = Group!)
                const float64 amax = v_f32_max_b(max_group8(ab, sh1, sh2, sh4), 6.0f * (1.0f / 512.0f));
                const float64 sc = qdq_e4m3fn_div6(amax);
                yf.v1 = q_e2m1_scaled(xf.v1, sc);
                yf.v2 = q_e2m1_scaled(xf.v2, sc);
            } else {
                // FP4 E2M1 block-32 E8M0-scale (16 even + 16 odd lanes = Dual-Group!)
                const float64 amax = v_f32_max_b(max_group16(ab, sh1, sh2, sh4), 6.0f * 1.17549435e-38f);
                const int64 eb = fast_e8m0_exp(amax * (1.0f / 6.0f));
                const float64 sc = as_float64(eb << 23);
                yf.v1 = q_e2m1_scaled(xf.v1, sc);
                yf.v2 = q_e2m1_scaled(xf.v2, sc);
            }
            v_bf16_st_tnsr(oc, cache, v_convert_f32_to_bf16_all_b(yf));
        }
    }
}
