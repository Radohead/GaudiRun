// Ultra-fast 24-TPC Lossless MXFP4 (E2M1 + OCP E8M0) -> Per-Channel FP8_143 (E4M3) SRAM Dequantizer!
// Uses Gaudi2 1-cycle register shuffle.u8 (bit-7 write-enable) + saturating unsigned sub.u8 (SW_SAT):
//   - LUT[0..15] holds top-shifted FP8_143 encodings (0x00, 0x60..0x7C, 0xE0..0xFC, values * 2^6 / c_scale)
//     repeated 16x across 256 lanes; diff = sat_sub(c_code, bs_cur):
//       diff <= 12 => e_neg = diff << 3 (<= 0x60, 0 sign-bit borrow, E2M1 codes 6/7 always force diff >= 1 => <= 240.0)
//       diff >  12 => e_neg = 0xFF (SW_SAT zeroes negligible < 2^-6 tail without sign-bit borrow!).
//
// Tensors (TPC dim 0 fastest):
//   w        u8   [N_total, K/2, E_all]   (256-col interleaved packed E2M1 nibbles)
//   bs       u8   [N_total, K/32, E_all]  (OCP E8M0 block-32 scales)
//   c_code_t u8   [N_total, E_all]        (per-channel E8M0 code; updated in-place when wht64_rot && KS == 1)
//   exp_list i32  [G_max]                 (expert id or -1 if inactive; ignored if slot_idx < 0;
//                                          when wht64_rot && wht64_write_cscale && slot_idx < 0 && KS == 1,
//                                          optionally bound to bf16 c_scale [N_total, E_all] to emit exact PoT scale)
//   out      u8   [N_tile, K]             (FP8_143 bytes in SRAM/HBM)
// Index space: [(N_tile / 256) * k_splits] split across 24 TPCs.
// Params: n_off (mult of 256), slot_idx (>=0 dynamic; <0 fixed e=-(slot_idx+1)),
//         k_splits (bits[0..15]=KS, bit 16=rot_b0 [WHT-64], bit 17=write_cscale, bit 18=rot_b1 [WHT-32]; rot=3 fail-closed).
#include "g2m_math_gaudi2.h"

typedef struct {
    short128 l;
    short128 h;
    uchar256 nz;
} wht64_h32_res_t;

// Exact signed-int8/int16 H_32 even/odd row pair for output rows (2*u2, 2*u2+1) over 16 packed MXFP4 bytes
// (32 K-channels) across 128 output channels (lanes 0..127) simultaneously!
//   sum_l = sum_{b=0}^{15} (-1)^popcnt(u2 & b) * (2 * e2m1(lo(b)))   (|sum_l| <= 48/group -> int8, <= 192 total -> int16)
//   sum_h = sum_{b=0}^{15} (-1)^popcnt(u2 & b) * (2 * e2m1(hi(b)))   (|sum_h| <= 48/group -> int8, <= 192 total -> int16)
//   row(2*u2) = sum_l + sum_h, row(2*u2+1) = sum_l - sum_h (exact int16 in [-384, +384], 0 FP rounding, 0 VLM spills!).
// Also ORs all 16 packed bytes into res.nz (masked with 0x77 so -0.0 nibble 0x8 counts as zero) at zero extra loads!
static inline wht64_h32_res_t wht64_h32_pair128_i16(tensor w, int w_nh, int r_base, int e, int u2, uchar256 i8_lut) {
    short128 acc_l = (short128)0;
    short128 acc_h = (short128)0;
    uchar256 nz_u = (uchar256)0;
    int5 wc = {w_nh, r_base, e, 0, 0};
#pragma loop_unroll(1)
    for (int cg = 0; cg < 4; ++cg) {
        char256 sum_l = (char256)0;
        char256 sum_h = (char256)0;
#pragma loop_unroll(1)
        for (int bi = 0; bi < 4; ++bi) {
            const int b = (cg << 2) + bi;
            wc[1] = r_base + b;
            const uchar256 byte_v = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            if (u2 == 0) nz_u |= byte_v;
            const uchar256 li = (byte_v & (unsigned char)0x0f) | (unsigned char)0x80;
            const uchar256 hi = (byte_v >> 4) | (unsigned char)0x80;
            const uchar256 lu = v_u8_shuffle_b(i8_lut, li, 0, li);
            const uchar256 hu = v_u8_shuffle_b(i8_lut, hi, 0, hi);
            const char256 lc = *((const char256*)&lu);
            const char256 hc = *((const char256*)&hu);
            // 4-bit popcount parity table: bit m of 0x6996 == popcnt(m) & 1 for m in 0..15.
            const int neg = (0x6996 >> (u2 & b)) & 1;
            sum_l = neg ? (sum_l - lc) : (sum_l + lc);
            sum_h = neg ? (sum_h - hc) : (sum_h + hc);
        }
        acc_l = acc_l + convert_char256_to_short256(sum_l, SW_LINEAR).v1;
        acc_h = acc_h + convert_char256_to_short256(sum_h, SW_LINEAR).v1;
    }
    wht64_h32_res_t res;
    res.l = acc_l;
    res.h = acc_h;
    res.nz = nz_u & (unsigned char)0x77;
    return res;
}

static inline uchar256 pack128_u32_to_u8(uint64 u0, uint64 u1) {
    const ushort128 p16 = convert_uint128_to_ushort128((uint128){u0, u1}, SW_LINEAR);
    return convert_ushort256_to_uchar256((ushort256){p16, (ushort128)0}, SW_LINEAR);
}

static inline int64 wht64_update_cmax(int64 c_max_q, int64 bmax_q, float64 am_g) {
    // Need am_g * 2^(bmax-127) <= 240 * 2^(c_code-133) = 3.75 * 2^(c_code-127)
    // 3.75f = 1.875 * 2^1 = 0x40700000 (exp=128, man=0x700000)
    const int64 bits = as_int64(am_g);
    const int64 exp_v = (bits >> 23) & 0xff;
    const int64 man_v = bits & 0x7fffff;
    const int64 cand = bmax_q + (exp_v - 128) + v_i32_sel_grt_i32_b(man_v, 0x700000, 1, 0);
    const int64 upd = v_i32_max_b(c_max_q, cand);
    return v_i32_sel_grt_f32_b(am_g, 0.0f, upd, c_max_q);
}

void main(tensor w, tensor bs, tensor c_code_t, tensor exp_list, tensor out, int n_off, int slot_idx, int k_splits)
{
    int e = 0;
    if (slot_idx >= 0) {
        int5 ec = {slot_idx, 0, 0, 0, 0};
        e = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_list));
        if (e < 0) return;
    } else {
        e = -(slot_idx + 1);
    }

    const int rot_b0 = (k_splits >> G2M_DEQ_WHT64_ROT_BIT) & 1;
    const int rot_b1 = (k_splits >> 18) & 1;
    const int rot = rot_b0 | (rot_b1 << 1);
    const int wht_write_cs = (k_splits >> G2M_DEQ_WHT64_CS_BIT) & 1;
    const int ks_raw = k_splits & 0xffff;
    const int KS = (ks_raw > 1) ? ks_raw : 1;

    if (rot == 3) return;  // Fail-closed on reserved rot=3

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int KB = get_dim_size(bs, 1);

    if (rot != 0) {
        // Unified Orthonormal WHT-64 (rot==1: Q_64=(H_2 x H_32)*1/8, even KB) & WHT-32 (rot==2: Q_32=H_32/sqrt(32), any KB).
        // Shares single wht64_h32_pair128_i16 / c_code extraction / FP8_143 emit path -> minimal kHot[] .text delta & 0 spills!
        const int is_w32 = (rot == 2);
        if (!is_w32 && (KB & 1) != 0) return;  // Fail-closed: WHT-64 requires even KB (K multiple of 64)
        const int G = is_w32 ? KB : (KB >> 1);
        const int h_cnt = is_w32 ? 1 : 2;
        const int side_cnt = is_w32 ? 1 : 2;
        const int64 l4 = (int64)read_lane_id_4b_b() & 3;
        uint64 ilut32 = v_u32_sel_eq_i32_b(l4, 0, 0x03020100u, (uint64)0xf4f8fafcu);
        ilut32 = v_u32_sel_eq_i32_b(l4, 1, 0x0c080604u, ilut32);
        ilut32 = v_u32_sel_eq_i32_b(l4, 2, 0xfdfeff00u, ilut32);
        const uchar256 i8_lut = *((const uchar256*)&ilut32);
        const int N_tile = get_dim_size(out, 0);
        const int do_extract = (KS == 1);
        const int p_beg = do_extract ? 0 : 1;

        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int n_blk = pp / KS;
            const int ks = pp - n_blk * KS;
            const int g_beg = (G * ks) / KS;
            const int g_end = (G * (ks + 1)) / KS;
            if (g_beg >= g_end) continue;

            const int out_n0 = n_blk << 8;
            const int w_n0 = n_off + out_n0;

#pragma loop_unroll(1)
            for (int hf = 0; hf < 2; ++hf) {
                const int out_nh = out_n0 + (hf << 7);
                const int rem_h = N_tile - out_nh;
                if (rem_h <= 0) break;
                const int last_l = (rem_h >= 128) ? 127 : (rem_h - 1);
                const int w_nh = w_n0 + (hf << 7);

                int64 c_code_0 = (int64)133, c_code_1 = (int64)133;
                if (!do_extract) {
                    int5 cc = {w_nh, e, 0, 0, 0};
                    const uchar256 cu = v_u8_ld_tnsr_b(cc, c_code_t, SW_L0CS);
                    const uint128 c32 = convert_ushort128_to_uint128(
                        convert_uchar256_to_ushort256(cu, SW_LINEAR).v1, SW_LINEAR);
                    c_code_0 = (int64)c32.v1;
                    c_code_1 = (int64)c32.v2;
                }
                int64 c_max_0 = (int64)(-1000), c_max_1 = (int64)(-1000);

#pragma loop_unroll(1)
                for (int pass = p_beg; pass < 2; ++pass) {
#pragma loop_unroll(1)
                    for (int g = g_beg; g < g_end; ++g) {
                        const int kb0 = is_w32 ? g : (g << 1);
                        const int r0_base = kb0 << 4;
                        const int k_out0 = is_w32 ? (g << 5) : (g << 6);
                        int5 oc = {out_nh, 0, 0, 0, 0};

                        int64 bmax_0 = (int64)0, bmax_1 = (int64)0;
                        float64 r0_0 = 0.0f, r0_1 = 0.0f, r1_0 = 0.0f, r1_1 = 0.0f;
                        float64 scale_g0 = 0.0f, scale_g1 = 0.0f;
                        float64 am_g0 = 0.0f, am_g1 = 0.0f;

#pragma loop_unroll(1)
                        for (int u2 = 0; u2 < 16; ++u2) {
                            short128 al = (short128)0, ah = (short128)0;
                            short128 bl = (short128)0, bh = (short128)0;
                            uchar256 nz0 = (uchar256)0, nz1 = (uchar256)0;
#pragma loop_unroll(1)
                            for (int h = 0; h < h_cnt; ++h) {
                                const wht64_h32_res_t rh = wht64_h32_pair128_i16(w, w_nh, r0_base + (h << 4), e, u2, i8_lut);
                                if (h == 0) { al = rh.l; ah = rh.h; nz0 = rh.nz; }
                                else        { bl = rh.l; bh = rh.h; nz1 = rh.nz; }
                            }

                            if (u2 == 0) {
                                int5 bc = {w_nh, kb0, e, 0, 0};
                                const uchar256 bs0_u = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                                // Mask out all-zero (including -0.0 nibble 0x8) blocks via & 0x77 nz0 so dummy high bs
                                // never poisons c_code or pushes se = 133 + bmax - c_code past 254!
                                const uchar256 bs0_e = v_u8_sel_neq_u8_b(nz0, (uchar256)0, bs0_u, (uchar256)0);
                                const uint128 bs0_128 = convert_ushort128_to_uint128(
                                    convert_uchar256_to_ushort256(bs0_e, SW_LINEAR).v1, SW_LINEAR);
                                if (is_w32) {
                                    bmax_0 = (int64)bs0_128.v1;
                                    bmax_1 = (int64)bs0_128.v2;
                                    r0_0 = (float64)0.08838834764831844f; // 1 / (2 * sqrt(32))
                                    r0_1 = (float64)0.08838834764831844f;
                                    r1_0 = (float64)0.0f;
                                    r1_1 = (float64)0.0f;
                                } else {
                                    bc[1] = kb0 + 1;
                                    const uchar256 bs1_u = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                                    const uchar256 bs1_e = v_u8_sel_neq_u8_b(nz1, (uchar256)0, bs1_u, (uchar256)0);
                                    const uchar256 bmax_u = v_u8_max_b(bs0_e, bs1_e);
                                    const uint128 bs1_128 = convert_ushort128_to_uint128(
                                        convert_uchar256_to_ushort256(bs1_e, SW_LINEAR).v1, SW_LINEAR);
                                    const uint128 bmax_128 = convert_ushort128_to_uint128(
                                        convert_uchar256_to_ushort256(bmax_u, SW_LINEAR).v1, SW_LINEAR);
                                    bmax_0 = (int64)bmax_128.v1;
                                    bmax_1 = (int64)bmax_128.v2;
                                    const int64 e0_0 = 123 - (bmax_0 - (int64)bs0_128.v1);
                                    const int64 e0_1 = 123 - (bmax_1 - (int64)bs0_128.v2);
                                    const int64 e1_0 = 123 - (bmax_0 - (int64)bs1_128.v1);
                                    const int64 e1_1 = 123 - (bmax_1 - (int64)bs1_128.v2);
                                    r0_0 = v_f32_sel_geq_i32_b(e0_0, 1, as_float64(e0_0 << 23), 0.0f);
                                    r0_1 = v_f32_sel_geq_i32_b(e0_1, 1, as_float64(e0_1 << 23), 0.0f);
                                    r1_0 = v_f32_sel_geq_i32_b(e1_0, 1, as_float64(e1_0 << 23), 0.0f);
                                    r1_1 = v_f32_sel_geq_i32_b(e1_1, 1, as_float64(e1_1 << 23), 0.0f);
                                }
                                const int64 se0 = 133 + bmax_0 - c_code_0;
                                const int64 se1 = 133 + bmax_1 - c_code_1;
                                scale_g0 = v_f32_sel_geq_i32_b(se0, 1, as_float64(v_i32_min_b(se0, 254) << 23), 0.0f);
                                scale_g1 = v_f32_sel_geq_i32_b(se1, 1, as_float64(v_i32_min_b(se1, 254) << 23), 0.0f);
                            }

#pragma loop_unroll(1)
                            for (int par = 0; par < 2; ++par) {
                                const short128 a16 = (par == 0) ? (al + ah) : (al - ah);
                                const short128 b16 = (par == 0) ? (bl + bh) : (bl - bh);
                                const int128 a32 = convert_short128_to_int128(a16, SW_LINEAR);
                                const int128 b32 = convert_short128_to_int128(b16, SW_LINEAR);
                                const float64 fa0 = v_convert_i32_to_f32_b(a32.v1, 0) * r0_0;
                                const float64 fb0 = v_convert_i32_to_f32_b(b32.v1, 0) * r1_0;
                                const float64 fa1 = v_convert_i32_to_f32_b(a32.v2, 0) * r0_1;
                                const float64 fb1 = v_convert_i32_to_f32_b(b32.v2, 0) * r1_1;
                                if (pass == 0) {
                                    am_g0 = v_f32_max_b(am_g0, v_f32_max_b(v_f32_abs_b(fa0 + fb0), v_f32_abs_b(fa0 - fb0)));
                                    am_g1 = v_f32_max_b(am_g1, v_f32_max_b(v_f32_abs_b(fa1 + fb1), v_f32_abs_b(fa1 - fb1)));
                                } else {
                                    const int u = (u2 << 1) + par;
#pragma loop_unroll(1)
                                    for (int side = 0; side < side_cnt; ++side) {
                                        const float64 y0 = (side == 0) ? (fa0 + fb0) : (fa0 - fb0);
                                        const float64 y1 = (side == 0) ? (fa1 + fb1) : (fa1 - fb1);
                                        const uint64 q0 = g2m_f32_to_f8_143_u32_safe(y0 * scale_g0);
                                        const uint64 q1 = g2m_f32_to_f8_143_u32_safe(y1 * scale_g1);
                                        oc[1] = k_out0 + (side << 5) + u;
                                        v_u8_st_tnsr_partial(oc, out, pack128_u32_to_u8(q0, q1), last_l, 0);
                                    }
                                }
                            }
                        }

                        if (pass == 0) {
                            c_max_0 = wht64_update_cmax(c_max_0, bmax_0, am_g0);
                            c_max_1 = wht64_update_cmax(c_max_1, bmax_1, am_g1);
                        }
                    }

                    if (pass == 0) {
                        const int64 cl0 = v_i32_min_b(v_i32_max_b(c_max_0, 7), 254);
                        const int64 cl1 = v_i32_min_b(v_i32_max_b(c_max_1, 7), 254);
                        c_code_0 = v_i32_sel_less_i32_b(c_max_0, -500, 133, cl0);
                        c_code_1 = v_i32_sel_less_i32_b(c_max_1, -500, 133, cl1);
                        int5 cc = {w_nh, e, 0, 0, 0};
                        v_u8_st_tnsr_partial(cc, c_code_t, pack128_u32_to_u8((uint64)c_code_0, (uint64)c_code_1), last_l, 0);
                        if (wht_write_cs && slot_idx < 0) {
                            const uint64 cs0 = ((uint64)(c_code_0 - 6)) << 7;
                            const uint64 cs1 = ((uint64)(c_code_1 - 6)) << 7;
                            const ushort128 cs16 = convert_uint128_to_ushort128((uint128){cs0, cs1}, SW_LINEAR);
                            v_bf16_st_tnsr_partial(cc, exp_list, *((const bfloat128*)&cs16), last_l, 0);
                        }
                    }
                }
            }
        }
        return;
    }

    // Build 16-byte E2M1 -> FP8_143 top-shifted LUT repeated 16x across 256 lanes (4 register ops, zero tables).
    const int64 l4 = (int64)read_lane_id_4b_b() & 3;
    uint64 lut32 = v_u32_sel_eq_i32_b(l4, 0, 0x6c686000u, (uint64)0xfcf8f4f0u);
    lut32 = v_u32_sel_eq_i32_b(l4, 1, 0x7c787470u, lut32);
    lut32 = v_u32_sel_eq_i32_b(l4, 2, 0xece8e000u, lut32);
    const uchar256 lut = *((uchar256*)&lut32);

    for (int pp = start[0]; pp < end[0]; ++pp) {
        int n_blk, ks, kb_beg, kb_end;
        if (KS == 4) {
            n_blk = pp >> 2;
            ks = pp & 3;
            const int step = KB >> 2;
            kb_beg = ks * step;
            kb_end = (ks == 3) ? KB : (kb_beg + step);
        } else {
            n_blk = pp / KS;
            ks = pp - n_blk * KS;
            kb_beg = (KB * ks) / KS;
            kb_end = (KB * (ks + 1)) / KS;
        }
        if (kb_beg >= kb_end) continue;

        const int out_n0 = n_blk << 8;
        const int w_n0 = n_off + out_n0;
        const int kb_last = kb_end - 1;

        int5 cc = {w_n0, e, 0, 0, 0};
        const uchar256 c_code = v_u8_ld_tnsr_b(cc, c_code_t, SW_L0CS);

        int5 bc = {w_n0, kb_beg, e, 0, 0};
        int5 wc = {w_n0, kb_beg << 4, e, 0, 0};
        int5 oc = {out_n0, 0, 0, 0, 0};

        const uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
        const uchar256 d_cur = v_u8_sub_b(c_code, bs_cur, SW_SAT);
        uchar256 e_neg = v_u8_sel_grt_u8_b(d_cur, (uchar256)12, (uchar256)0xff, d_cur << 3);
        bc[1] = s_i32_min(kb_beg + 1, kb_last);
        uchar256 bs_nxt = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

#pragma loop_unroll(1)
        for (int kb = kb_beg; kb < kb_end; ++kb) {
            const int rbase = kb << 4;
            const int kbase = kb << 5;
            // Strata 1-tile + 8 in-flight HBM loads (2 KB/TPC) with rolling quad prefetch & immediate store interleave:
            // Keeps LOAD, VPU (shuffle+sat_sub), and STORE slots simultaneously active with 0 VLM spills!
#define DEQ4_F8_EMIT_PAIR(BA, BB, KO) do { \
                const uchar256 la_ = (BA) | (unsigned char)0x80; \
                const uchar256 lb_ = (BB) | (unsigned char)0x80; \
                const uchar256 ha_ = ((BA) >> 4) | (unsigned char)0x80; \
                const uchar256 hb_ = ((BB) >> 4) | (unsigned char)0x80; \
                const uchar256 vla_ = v_u8_shuffle_b(lut, la_, 0, la_); \
                const uchar256 vha_ = v_u8_shuffle_b(lut, ha_, 0, ha_); \
                const uchar256 vlb_ = v_u8_shuffle_b(lut, lb_, 0, lb_); \
                const uchar256 vhb_ = v_u8_shuffle_b(lut, hb_, 0, hb_); \
                oc[1] = (KO) + 0; v_u8_st_tnsr(oc, out, v_u8_sub_b(vla_, e_neg, SW_SAT)); \
                oc[1] = (KO) + 1; v_u8_st_tnsr(oc, out, v_u8_sub_b(vha_, e_neg, SW_SAT)); \
                oc[1] = (KO) + 2; v_u8_st_tnsr(oc, out, v_u8_sub_b(vlb_, e_neg, SW_SAT)); \
                oc[1] = (KO) + 3; v_u8_st_tnsr(oc, out, v_u8_sub_b(vhb_, e_neg, SW_SAT)); \
            } while (0)
            // Prime 8 in-flight loads (rbase + 0..7)
            wc[1] = rbase + 0; const uchar256 b0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 1; const uchar256 b1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 2; const uchar256 b2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 3; const uchar256 b3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 4; const uchar256 b4 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 5; const uchar256 b5 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 6; const uchar256 b6 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 7; const uchar256 b7 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

            // Emit 0..3 while issuing 8..11 (keeps 8 loads in flight!)
            DEQ4_F8_EMIT_PAIR(b0, b1, kbase + 0);
            wc[1] = rbase + 8;  const uchar256 b8  = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 9;  const uchar256 b9  = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            const uchar256 d_nxt = v_u8_sub_b(c_code, bs_nxt, SW_SAT);
            DEQ4_F8_EMIT_PAIR(b2, b3, kbase + 4);
            wc[1] = rbase + 10; const uchar256 b10 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 11; const uchar256 b11 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

            // Emit 4..7 while issuing 12..15 (keeps 8 loads in flight!)
            DEQ4_F8_EMIT_PAIR(b4, b5, kbase + 8);
            wc[1] = rbase + 12; const uchar256 b12 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 13; const uchar256 b13 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            const uchar256 e_nxt = v_u8_sel_grt_u8_b(d_nxt, (uchar256)12, (uchar256)0xff, d_nxt << 3);
            DEQ4_F8_EMIT_PAIR(b6, b7, kbase + 12);
            wc[1] = rbase + 14; const uchar256 b14 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = rbase + 15; const uchar256 b15 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

            // Emit 8..11 + prefetch bs_nxt for kb+2
            DEQ4_F8_EMIT_PAIR(b8, b9, kbase + 16);
            bc[1] = s_i32_min(kb + 2, kb_last);
            bs_nxt = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
            DEQ4_F8_EMIT_PAIR(b10, b11, kbase + 20);

            // Emit 12..15 + rotate e_neg
            DEQ4_F8_EMIT_PAIR(b12, b13, kbase + 24);
            DEQ4_F8_EMIT_PAIR(b14, b15, kbase + 28);
            e_neg = e_nxt;
#undef DEQ4_F8_EMIT_PAIR
        }
    }
}
