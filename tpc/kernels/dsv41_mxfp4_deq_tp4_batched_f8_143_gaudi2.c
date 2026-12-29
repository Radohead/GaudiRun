// DSV4.1f Phase 8 W3.2 + Wave 3A Dynamic-Batch 24-TPC MXFP4 -> FP8_143 SRAM Dequantizer for 4c TP4 / 8c DP2xTP4 MoE!
// Dequantizes up to B active experts (B=4 for W13 [1152, 5120, 4]; B=8 for W2 [5120, 576/288, 8])
// from exp_list[slot_base .. slot_base + B - 1] directly into SRAM with ZERO transpose and 0 VLM spills!
// Dynamically distributes ALL (n_valid * NG * KS) tiles across all 24 TPCs; exits in ~0.3 us when n_valid == 0.
// Wave 3A: Adds backward-compatible orthonormal WHT-64 (rot=1, k_splits bit 16, even KB) & WHT-32 (rot=2,
//          k_splits bit 18, any KB incl. odd KB=9 for TP8 F_loc=288) bit-exact vs dsv41_mxfp4_deq_f8_143_gaudi2!
//
// Tensors (TPC dim 0 fastest):
//   0: w        u8  [N_total, K/2, E_all]   (1152x2560 for W13, 5120x288 or 5120x144 for W2)
//   1: bs       u8  [N_total, K/32, E_all]  (OCP E8M0 block-32 scales)
//   2: c_code_t u8  [N_total, E_all]        (per-channel E8M0 code from chan_scale or mxfp4_deq(KS=1, rot))
//   3: exp_list i32 [E_meta]                (global expert id >= 0 or -1 if inactive)
//   4: out      u8  [N_total, K, B]         (FP8_143 batch in SRAM ping-pong half)
// Index space: [24] (1 work-item per TPC; dynamic work-sharing over n_valid * NG * KS).
// Params: slot_base, batch_B (<= 8), k_splits (bits[0..15]=KS, bit 16=rot_b0 [WHT-64], bit 18=rot_b1 [WHT-32]; rot=3 fail-closed).
#include "g2m_math_gaudi2.h"

typedef struct {
    short128 l;
    short128 h;
    uchar256 nz;
} bat_h32_res_t;

// Exact signed-int8/int16 H_32 even/odd row pair over 16 packed MXFP4 bytes (32 K-channels) x 128 N-channels.
// Masks nz with 0x77 so both +0.0 (0x0) and -0.0 (0x8) nibbles count as zero (bit-exact vs mxfp4_deq_f8_143!).
static inline bat_h32_res_t bat_h32_pair128_i16(tensor w, int nh, int r_base, int e, int u2, uchar256 i8_lut) {
    short128 acc_l = (short128)0;
    short128 acc_h = (short128)0;
    uchar256 nz_u = (uchar256)0;
    int5 wc = {nh, r_base, e, 0, 0};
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
            const int neg = (0x6996 >> (u2 & b)) & 1;
            sum_l = neg ? (sum_l - lc) : (sum_l + lc);
            sum_h = neg ? (sum_h - hc) : (sum_h + hc);
        }
        acc_l = acc_l + convert_char256_to_short256(sum_l, SW_LINEAR).v1;
        acc_h = acc_h + convert_char256_to_short256(sum_h, SW_LINEAR).v1;
    }
    bat_h32_res_t res;
    res.l = acc_l;
    res.h = acc_h;
    res.nz = nz_u & (unsigned char)0x77;
    return res;
}

static inline uchar256 bat_pack128_u32_to_u8(uint64 u0, uint64 u1) {
    const ushort128 p16 = convert_uint128_to_ushort128((uint128){u0, u1}, SW_LINEAR);
    return convert_ushort256_to_uchar256((ushort256){p16, (ushort128)0}, SW_LINEAR);
}

void main(tensor w, tensor bs, tensor c_code_t, tensor exp_list, tensor out,
          int slot_base, int batch_B, int k_splits)
{
    const int rot_b0 = (k_splits >> G2M_DEQ_WHT64_ROT_BIT) & 1;
    const int rot_b1 = (k_splits >> 18) & 1;
    const int rot = rot_b0 | (rot_b1 << 1);
    const int ks_in = k_splits & 0xffff;
    const int KB = get_dim_size(bs, 1);

    if (rot == 3) return;                    // Fail-closed on reserved rot=3
    if (rot == 1 && (KB & 1) != 0) return;   // Fail-closed: WHT-64 requires even KB

    const int meta_lim = get_dim_size(exp_list, 0);
    const int B = (batch_B > 8) ? 8 : ((batch_B < 1) ? 1 : batch_B);
    int e_tab[8];
    int s_tab[8];
    int n_valid = 0;
#pragma loop_unroll(1)
    for (int b = 0; b < B; ++b) {
        const int idx = slot_base + b;
        if (idx >= meta_lim) break;
        int5 ec = {idx, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_list));
        if (e >= 0) {
            e_tab[n_valid] = e;
            s_tab[n_valid] = b;
            ++n_valid;
        }
    }
    if (n_valid == 0) return;

    const int5 st = get_index_space_offset();
    const int5 en = st + get_index_space_size();
    const int N_tot = get_dim_size(out, 0);
    const int NG = (N_tot + 255) >> 8;

    // Dynamic exact-24-balanced k-split for TP4 W13 (NG=5, KB=160) & W2 (NG=20, KB=18 or 9):
    int KS = (ks_in > 1) ? ks_in : 1;
    if (NG == 5 && KB >= 96) {
        KS = (n_valid == 4) ? 6 : ((n_valid == 3) ? 8 : ((n_valid == 2) ? 12 : ((n_valid == 1) ? 24 : KS)));
    } else if (NG == 20 && KB <= 24) {
        KS = (n_valid >= 4) ? 1 : ((n_valid == 3) ? 2 : 3);
    }
    if (KS > 24) KS = 24;

    if (rot != 0) {
        // Unified Orthonormal WHT-64 (rot==1) & WHT-32 (rot==2) batched runtime dequantizer (0 VLM spills!).
        const int is_w32 = (rot == 2);
        const int G = is_w32 ? KB : (KB >> 1);
        const int h_cnt = is_w32 ? 1 : 2;
        const int side_cnt = is_w32 ? 1 : 2;

        const int64 l4 = (int64)read_lane_id_4b_b() & 3;
        uint64 ilut32 = v_u32_sel_eq_i32_b(l4, 0, 0x03020100u, (uint64)0xf4f8fafcu);
        ilut32 = v_u32_sel_eq_i32_b(l4, 1, 0x0c080604u, ilut32);
        ilut32 = v_u32_sel_eq_i32_b(l4, 2, 0xfdfeff00u, ilut32);
        const uchar256 i8_lut = *((const uchar256*)&ilut32);

        int g_tab[25];
        g_tab[0] = 0;
        {
            int acc = 0;
            int q = 0;
#pragma loop_unroll(1)
            for (int s = 1; s <= KS; ++s) {
                acc += G;
                while (acc >= KS) {
                    acc -= KS;
                    ++q;
                }
                g_tab[s] = q;
            }
        }

        for (int tid = st[0]; tid < en[0]; ++tid) {
            int vi = 0;
            int n_blk = 0;
            int ks = tid;
            while (ks >= KS) { ks -= KS; ++n_blk; }
            while (n_blk >= NG) { n_blk -= NG; ++vi; }

            for (; vi < n_valid; ) {
                const int g_beg = g_tab[ks];
                const int g_end = g_tab[ks + 1];
                if (g_beg < g_end) {
                    const int e = e_tab[vi];
                    const int slot_b = s_tab[vi];
                    const int n0 = n_blk << 8;

#pragma loop_unroll(1)
                    for (int hf = 0; hf < 2; ++hf) {
                        const int nh = n0 + (hf << 7);
                        const int rem_h = N_tot - nh;
                        if (rem_h <= 0) break;
                        const int last_l = (rem_h >= 128) ? 127 : (rem_h - 1);

                        int5 cc = {nh, e, 0, 0, 0};
                        const uchar256 cu = v_u8_ld_tnsr_b(cc, c_code_t, SW_L0CS);
                        const uint128 c32 = convert_ushort128_to_uint128(
                            convert_uchar256_to_ushort256(cu, SW_LINEAR).v1, SW_LINEAR);
                        const int64 c_code_0 = (int64)c32.v1;
                        const int64 c_code_1 = (int64)c32.v2;

#pragma loop_unroll(1)
                        for (int g = g_beg; g < g_end; ++g) {
                            const int kb0 = is_w32 ? g : (g << 1);
                            const int r0_base = kb0 << 4;
                            const int k_out0 = is_w32 ? (g << 5) : (g << 6);
                            int5 oc = {nh, 0, slot_b, 0, 0};

                            float64 r0_0 = 0.0f, r0_1 = 0.0f, r1_0 = 0.0f, r1_1 = 0.0f;
                            float64 scale_g0 = 0.0f, scale_g1 = 0.0f;

#pragma loop_unroll(1)
                            for (int u2 = 0; u2 < 16; ++u2) {
                                short128 al = (short128)0, ah = (short128)0;
                                short128 bl = (short128)0, bh = (short128)0;
                                uchar256 nz0 = (uchar256)0, nz1 = (uchar256)0;
#pragma loop_unroll(1)
                                for (int h = 0; h < h_cnt; ++h) {
                                    const bat_h32_res_t rh = bat_h32_pair128_i16(w, nh, r0_base + (h << 4), e, u2, i8_lut);
                                    if (h == 0) { al = rh.l; ah = rh.h; nz0 = rh.nz; }
                                    else        { bl = rh.l; bh = rh.h; nz1 = rh.nz; }
                                }

                                if (u2 == 0) {
                                    int5 bc = {nh, kb0, e, 0, 0};
                                    const uchar256 bs0_u = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                                    const uchar256 bs0_e = v_u8_sel_neq_u8_b(nz0, (uchar256)0, bs0_u, (uchar256)0);
                                    const uint128 bs0_128 = convert_ushort128_to_uint128(
                                        convert_uchar256_to_ushort256(bs0_e, SW_LINEAR).v1, SW_LINEAR);
                                    int64 bmax_0, bmax_1;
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
                                    const int u = (u2 << 1) + par;
#pragma loop_unroll(1)
                                    for (int side = 0; side < side_cnt; ++side) {
                                        const float64 y0 = (side == 0) ? (fa0 + fb0) : (fa0 - fb0);
                                        const float64 y1 = (side == 0) ? (fa1 + fb1) : (fa1 - fb1);
                                        const uint64 q0 = g2m_f32_to_f8_143_u32_safe(y0 * scale_g0);
                                        const uint64 q1 = g2m_f32_to_f8_143_u32_safe(y1 * scale_g1);
                                        oc[1] = k_out0 + (side << 5) + u;
                                        v_u8_st_tnsr_partial(oc, out, bat_pack128_u32_to_u8(q0, q1), last_l, 0);
                                    }
                                }
                            }
                        }
                    }
                }
                ks += 24;
                while (ks >= KS) { ks -= KS; ++n_blk; }
                while (n_blk >= NG) { n_blk -= NG; ++vi; }
            }
        }
        return;
    }

    const int64 l4 = (int64)read_lane_id_4b_b() & 3;
    uint64 lut32 = v_u32_sel_eq_i32_b(l4, 0, 0x6c686000u, (uint64)0xfcf8f4f0u);
    lut32 = v_u32_sel_eq_i32_b(l4, 1, 0x7c787470u, lut32);
    lut32 = v_u32_sel_eq_i32_b(l4, 2, 0xece8e000u, lut32);
    const uchar256 lut = *((uchar256*)&lut32);

    // Precompute exact KB partition table with ZERO software integer divisions!
    int kb_tab[25];
    kb_tab[0] = 0;
    {
        int acc = 0;
        int q = 0;
#pragma loop_unroll(1)
        for (int s = 1; s <= KS; ++s) {
            acc += KB;
            while (acc >= KS) {
                acc -= KS;
                ++q;
            }
            kb_tab[s] = q;
        }
    }

    for (int tid = st[0]; tid < en[0]; ++tid) {
        int vi = 0;
        int n_blk = 0;
        int ks = tid;
        while (ks >= KS) { ks -= KS; ++n_blk; }
        while (n_blk >= NG) { n_blk -= NG; ++vi; }

        for (; vi < n_valid; ) {
            const int kb_beg = kb_tab[ks];
            const int kb_end = kb_tab[ks + 1];
            if (kb_beg < kb_end) {
                const int e = e_tab[vi];
                const int side = s_tab[vi];
                const int n0 = n_blk << 8;
                const int kb_last = kb_end - 1;

                int5 cc = {n0, e, 0, 0, 0};
                const uchar256 c_code = v_u8_ld_tnsr_b(cc, c_code_t, SW_L0CS);

                int5 bc = {n0, kb_beg, e, 0, 0};
                int5 wc = {n0, kb_beg << 4, e, 0, 0};
                int5 oc = {n0, 0, side, 0, 0};

                const uchar256 bs_cur = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                const uchar256 d_cur = v_u8_sub_b(c_code, bs_cur, SW_SAT);
                uchar256 e_neg = v_u8_sel_grt_u8_b(d_cur, (uchar256)12, (uchar256)0xff, d_cur << 3);
                bc[1] = s_i32_min(kb_beg + 1, kb_last);
                uchar256 bs_nxt = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);

                // Branchless inner loop: Gaudi2 HW clips v_u8_st_tnsr at dim0=N_tot (1152 or 5120) automatically!
#pragma loop_unroll(1)
                for (int kb = kb_beg; kb < kb_end; ++kb) {
                    const int rbase = kb << 4;
                    const int kbase = kb << 5;
#define DEQ_TP4_EMIT_PAIR(BA, BB, KO) do { \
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
                    wc[1] = rbase + 0; const uchar256 b0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 1; const uchar256 b1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 2; const uchar256 b2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 3; const uchar256 b3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 4; const uchar256 b4 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 5; const uchar256 b5 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 6; const uchar256 b6 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 7; const uchar256 b7 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

                    DEQ_TP4_EMIT_PAIR(b0, b1, kbase + 0);
                    wc[1] = rbase + 8;  const uchar256 b8  = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 9;  const uchar256 b9  = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    const uchar256 d_nxt = v_u8_sub_b(c_code, bs_nxt, SW_SAT);
                    DEQ_TP4_EMIT_PAIR(b2, b3, kbase + 4);
                    wc[1] = rbase + 10; const uchar256 b10 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 11; const uchar256 b11 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

                    DEQ_TP4_EMIT_PAIR(b4, b5, kbase + 8);
                    wc[1] = rbase + 12; const uchar256 b12 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 13; const uchar256 b13 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    const uchar256 e_nxt = v_u8_sel_grt_u8_b(d_nxt, (uchar256)12, (uchar256)0xff, d_nxt << 3);
                    DEQ_TP4_EMIT_PAIR(b6, b7, kbase + 12);
                    wc[1] = rbase + 14; const uchar256 b14 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                    wc[1] = rbase + 15; const uchar256 b15 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);

                    DEQ_TP4_EMIT_PAIR(b8, b9, kbase + 16);
                    bc[1] = s_i32_min(kb + 2, kb_last);
                    bs_nxt = v_u8_ld_tnsr_b(bc, bs, SW_L0CS);
                    DEQ_TP4_EMIT_PAIR(b10, b11, kbase + 20);

                    DEQ_TP4_EMIT_PAIR(b12, b13, kbase + 24);
                    DEQ_TP4_EMIT_PAIR(b14, b15, kbase + 28);
                    e_neg = e_nxt;
#undef DEQ_TP4_EMIT_PAIR
                }
            }
            ks += 24;
            while (ks >= KS) { ks -= KS; ++n_blk; }
            while (n_blk >= NG) { n_blk -= NG; ++vi; }
        }
    }
}
