// DSV4.1f C1 Short-Context Fused Attention Helper (Wave 4A Blade 2A-4K).
// Strictly <= 16,384 B (.text via readelf -S), (0, 0) VLM spills, 0 inner-loop ld_g, 0 LUT!
// Linear contiguous mode (mode == 0, N_kv <= 256, H in {8, 16}, T in 1..6):
//   stage == 0: C1 pack_kv_f4 (mode=0, N_kv<=256, MXFP4->BF16; t4 = pos_buf)
//   stage == 1: C1 VRF-resident 1-pass softmax + attn_sink (NC=4 [256] / NC=3 [192]; t3 = pos_buf)
//   stage == 2: C1 o_invrope_tr (fused InvRoPE + 3D transpose [512, H, T] -> [4096, T, G_loc]; t3 = pos_buf)
#include "g2m_math_gaudi2.h"

#define C4K_EXP2_PAIR(T0, T1, E0, E1) do { \
    const float64 _tc0 = v_f32_min_b(v_f32_max_b((T0), -127.0f), 127.0f); \
    const float64 _tc1 = v_f32_min_b(v_f32_max_b((T1), -127.0f), 127.0f); \
    const int64 _n0 = v_convert_f32_to_i32_b(_tc0, SW_RHNE); \
    const int64 _n1 = v_convert_f32_to_i32_b(_tc1, SW_RHNE); \
    const float64 _f0 = _tc0 - v_convert_i32_to_f32_b(_n0, 0); \
    const float64 _f1 = _tc1 - v_convert_i32_to_f32_b(_n1, 0); \
    float64 _p0 = v_f32_mac_b(_f0, 0.0013333558f, 0.0096181291f, 0); \
    float64 _p1 = v_f32_mac_b(_f1, 0.0013333558f, 0.0096181291f, 0); \
    _p0 = v_f32_mac_b(_p0, _f0, 0.0555041087f); _p1 = v_f32_mac_b(_p1, _f1, 0.0555041087f); \
    _p0 = v_f32_mac_b(_p0, _f0, 0.2402265070f); _p1 = v_f32_mac_b(_p1, _f1, 0.2402265070f); \
    _p0 = v_f32_mac_b(_p0, _f0, 0.6931471806f); _p1 = v_f32_mac_b(_p1, _f1, 0.6931471806f); \
    _p0 = v_f32_mac_b(_p0, _f0, 1.0f);          _p1 = v_f32_mac_b(_p1, _f1, 1.0f); \
    (E0) = _p0 * as_float64((_n0 + 127) << 23); \
    (E1) = _p1 * as_float64((_n1 + 127) << 23); \
} while (0)

static inline float64 c4k_bcast_h16(float64 vsink, int h) {
    const int g1_to_g0 = SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    float64 d = v_f32_mov_dual_group_all_b(vsink, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    if ((h & 8) != 0) d = v_f32_mov_group_b(d, 0xffffffff, g1_to_g0, d);
    return v_f32_shuffle_b(d, (unsigned char)(0x80 | (h & 7)), 0, d);
}

static inline float64 c4k_max64(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh2, 0, v));
    return v_f32_max_b(v, v_f32_shuffle_b(v, sh1, 0, v));
}

static inline float64 c4k_sum64(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_group_b(v, 0xffffffff, 63, 0);
    v += v_f32_shuffle_b(v, sh4, 0, v);
    v += v_f32_shuffle_b(v, sh2, 0, v);
    return v + v_f32_shuffle_b(v, sh1, 0, v);
}

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5,
          int stage, int has_cmp, int ratio, int win_size, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    // =========================================================================
    // STAGE 2: Fused Inverse RoPE + 3D Transpose ([512, H, T] -> [4096, T, G_loc])
    // =========================================================================
    if (stage == 2) {
        const int H = get_dim_size(t0, 1);
        const int h_shift = (H == 16) ? 4 : 3;
        const int h_mask = H - 1;
        int prev_t = -1;
        float64 c = 0.0f, s = 0.0f;
#pragma loop_unroll(1)
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int t = pp >> h_shift;
            const int h = pp & h_mask;
            const int grp = h >> 3;
            const int d_off = (h & 7) << 9;
            if (t != prev_t) {
                const int pos = s_i32_ld_g((__global__ int*)gen_addr((int5){t, 0, 0, 0, 0}, t3));
                G2M_LOAD_ROPE_CS(t1, t2, pos, c, s);
                prev_t = t;
            }
            int5 ic = {0, h, t, 0, 0};
            const bfloat128 v0 = v_bf16_ld_tnsr_b(ic, t0, SW_L0CS); ic[0] = 128;
            const bfloat128 v1 = v_bf16_ld_tnsr_b(ic, t0, SW_L0CS); ic[0] = 256;
            const bfloat128 v2 = v_bf16_ld_tnsr_b(ic, t0, SW_L0CS); ic[0] = 384;
            const float64_pair_t v3 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ic, t0, SW_L0CS));
            float64_pair_t rot;
            rot.v1 = v_f32_mac_b(v3.v2, s, v3.v1 * c);
            rot.v2 = v_f32_mac_b(-v3.v1, s, v3.v2 * c);
            int5 oc = {d_off, t, grp, 0, 0};
            v_bf16_st_tnsr(oc, t4, v0); oc[0] = d_off + 128;
            v_bf16_st_tnsr(oc, t4, v1); oc[0] = d_off + 256;
            v_bf16_st_tnsr(oc, t4, v2); oc[0] = d_off + 384;
            v_bf16_st_tnsr(oc, t4, v_convert_f32_to_bf16_all_b(rot));
        }
        return;
    }

    // =========================================================================
    // STAGE 1: 1-Pass VRF-Resident Softmax (NC=4 [256] & NC=3 [192], 0 inner-loop ld_g)
    // =========================================================================
    if (stage == 1) {
        const int N_kv = get_dim_size(t0, 0);
        const int H = get_dim_size(t0, 1);
        const int n_t = get_dim_size(t0, 2);
        const int NC = N_kv >> 6;           // 3 or 4
        const int h_shift = (H == 16) ? 4 : 3;
        const int h_mask = H - 1;
        const int ws = win_size & 1023;
        const uint64 lanes_u = read_lane_id_4b_b();
        const int64 lane = (int64)lanes_u;
        const uint64 ul = lanes_u & 7;
        const uint64 g1_bit = (lanes_u & 8) << 2;
        const uint64 u1 = ((ul ^ 1) | g1_bit | 0x80) * 0x01010101;
        const uint64 u2 = ((ul ^ 2) | g1_bit | 0x80) * 0x01010101;
        const uint64 u4 = ((ul ^ 4) | g1_bit | 0x80) * 0x01010101;
        const uchar256 sh1 = *((const uchar256*)&u1);
        const uchar256 sh2 = *((const uchar256*)&u2);
        const uchar256 sh4 = *((const uchar256*)&u4);

        const float64 vsink = v_f32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, t1);
        const float64 nb = (float64)(-1.0e30f);
        const float log2e = 1.4426950408889634f;
        const int pos0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t3));
        const int wl = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
        const int n_win = (pos0 + n_t - 1) - wl + 1;

        int pp = start[0];
        while (pp < end[0]) {
            const int t = pp >> h_shift;
            const int h_beg = pp & h_mask;
            const int rem = end[0] - pp;
            const int h_cnt = (h_beg + rem <= H) ? rem : (H - h_beg);
            const int h_end = h_beg + h_cnt;
            pp += h_cnt;

            const int pos = pos0 + t;
            const int mwl = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            const int w_lo = mwl - wl;
            const int w_hi = pos - wl + 1;
            const int c_lo = has_cmp ? n_win : N_kv;
            int c_hi = has_cmp ? (n_win + ((ratio == 2) ? ((pos + 1) >> 1) : (pos + 1))) : N_kv;
            if (c_hi > N_kv) c_hi = N_kv;

            const bool64 cv0 = (v_i32_cmp_geq_b(lane, w_lo)       & v_i32_cmp_less_b(lane, w_hi))       | (v_i32_cmp_geq_b(lane, c_lo)       & v_i32_cmp_less_b(lane, c_hi));
            const bool64 cv1 = (v_i32_cmp_geq_b(lane, w_lo - 64)  & v_i32_cmp_less_b(lane, w_hi - 64))  | (v_i32_cmp_geq_b(lane, c_lo - 64)  & v_i32_cmp_less_b(lane, c_hi - 64));
            const bool64 cv2 = (v_i32_cmp_geq_b(lane, w_lo - 128) & v_i32_cmp_less_b(lane, w_hi - 128)) | (v_i32_cmp_geq_b(lane, c_lo - 128) & v_i32_cmp_less_b(lane, c_hi - 128));
            const bool64 cv3 = (v_i32_cmp_geq_b(lane, w_lo - 192) & v_i32_cmp_less_b(lane, w_hi - 192)) | (v_i32_cmp_geq_b(lane, c_lo - 192) & v_i32_cmp_less_b(lane, c_hi - 192));

#pragma loop_unroll(1)
            for (int h = h_beg; h < h_end; ++h) {
                int5 ca = {0, h, t, 0, 0};
                float64 a0 = v_f32_mac_b(v_f32_ld_tnsr_vb(ca, t0, SW_L0CS, nb, cv0, 0), scale, (float64)0.0f); ca[0] = 64;
                float64 a1 = v_f32_mac_b(v_f32_ld_tnsr_vb(ca, t0, SW_L0CS, nb, cv1, 0), scale, (float64)0.0f); ca[0] = 128;
                float64 a2 = v_f32_mac_b(v_f32_ld_tnsr_vb(ca, t0, SW_L0CS, nb, cv2, 0), scale, (float64)0.0f); ca[0] = 192;
                float64 a3 = (NC > 3) ? v_f32_mac_b(v_f32_ld_tnsr_vb(ca, t0, SW_L0CS, nb, cv3, 0), scale, (float64)0.0f) : nb;
                const float64 ma_raw = c4k_max64(v_f32_max_b(v_f32_max_b(a0, a1), v_f32_max_b(a2, a3)), sh1, sh2, sh4);
                const float64 sk_v = c4k_bcast_h16(vsink, h);
                const float64 ma = v_f32_max_b(ma_raw, sk_v);
                float64 esa = (float64)0.0f;
#pragma clang loop unroll(disable)
                for (int q = 0; q < 3; ++q) {
                    float64 x0 = (q == 0) ? a0 : ((q == 1) ? a2 : sk_v);
                    float64 x1 = (q == 0) ? a1 : ((q == 1) ? a3 : nb);
                    C4K_EXP2_PAIR(v_f32_mul_b(x0 - ma, log2e), v_f32_mul_b(x1 - ma, log2e), x0, x1);
                    if (q == 0)      { a0 = x0; a1 = x1; }
                    else if (q == 1) { a2 = x0; a3 = x1; }
                    else             { esa = x0; }
                }
                const float64 tot = c4k_sum64((a0 + a1) + (a2 + a3), sh1, sh2, sh4) + esa;
                float64 ia = as_float64((int64)0x7ef127ea - as_int64(tot));
#pragma loop_unroll(1)
                for (int nr = 0; nr < 3; ++nr) ia = v_f32_mac_b(ia, v_f32_mac_b(-tot, ia, 1.0f), ia);
                ca[0] = 0;
                v_bf16_st_tnsr(ca, t4, convert_float128_to_bfloat128((float128){a0 * ia, a1 * ia}, SW_LINEAR | SW_RHNE));
                ca[0] = 128;
                v_bf16_st_tnsr(ca, t4, convert_float128_to_bfloat128((float128){a2 * ia, a3 * ia}, SW_LINEAR | SW_RHNE));
            }
        }
        return;
    }

    // =========================================================================
    // STAGE 0: 4K Short-Ctx MXFP4 Pack KV (mode=0, 0 inner-loop ld_g)
    // =========================================================================
    const int win_cap = get_dim_size(t0, 1);
    const int mask = win_cap - 1;
    const int ws = win_size & 1023;
    const int n_t = (win_size >> 16) ? (win_size >> 16) : 6;
    const bfloat128 zero = (bfloat128)0;
    const int pos0 = s_i32_ld_g((__global__ int*)gen_addr((int5){0, 0, 0, 0, 0}, t4));
    const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
    const int n_win = (pos0 + n_t - 1) - w_lo + 1;
    const int clen_max = (ratio == 2) ? ((pos0 + n_t) >> 1) : (pos0 + n_t);

    const ushort128 l16 = (ushort128)read_lane_id_2b_b();
    const ushort128 s_idx = l16 >> 2;
    const ushort128 sh_zip_lo = (s_idx & (ushort128)15) | ((s_idx & (ushort128)16) << 1);
    const ushort128 sh_zip_u16 = (sh_zip_lo | (sh_zip_lo << 8)) | (ushort128)0x8080;
    const uchar256 sh_zip = *((const uchar256*)&sh_zip_u16);
    const ushort128 sh_sc_lo = s_idx >> 1;
    const ushort128 sh_sc_u16 = (sh_sc_lo | (sh_sc_lo << 8)) | (ushort128)0x8080;
    const uchar256 sh_sc = *((const uchar256*)&sh_sc_u16);
    const ushort128 rem = l16 & (ushort128)3;
    const bool128 m1 = v_u16_cmp_eq_b(rem, (unsigned short)1);
    const bool128 m2 = v_u16_cmp_eq_b(rem, (unsigned short)2);
    const bool128 m3 = v_u16_cmp_eq_b(rem, (unsigned short)3);
    const bool128 ms_odd = v_u16_cmp_eq_b(s_idx & (ushort128)1, (unsigned short)1);

#pragma loop_unroll(1)
    for (int j = start[0]; j < end[0]; ++j) {
        if (j < n_win) {
            int5 ic = {0, (w_lo + j) & mask, 0, 0, 0};
            int5 oc = {0, j, 0, 0, 0};
#pragma loop_unroll(1)
            for (int c = 0; c < 4; ++c) {
                ic[0] = c << 7; oc[0] = c << 7;
                v_bf16_st_tnsr(oc, t5, v_bf16_ld_tnsr_b(ic, t0));
            }
        } else if (has_cmp && (j - n_win) < clen_max) {
            int5 dc = {0, j - n_win, 0, 0, 0};
            const uchar256 pkv = v_u8_ld_tnsr_b(dc, t1);
            const ushort128_pair_t su = v_convert_u8_to_u16_all_b(v_u8_ld_tnsr_b(dc, t2));
            bfloat128 d1 = zero, d2 = zero;
#pragma loop_unroll(1)
            for (int hf = 0; hf < 2; ++hf) {
                const ushort128 sv = (hf == 0) ? su.v1 : su.v2;
                const ushort128 nv = (sv << 4) + (ushort128)0x3f00;
                const bfloat128 sb = v_convert_i16_to_bf16_b((short128)(sv & (ushort128)7), 0) * (bf16)0.125f;
                const ushort128 bv = v_u16_sel_less_u16_b(sv, (unsigned short)8, *((const ushort128*)&sb), nv);
                const bfloat128 dv = v_bf16_mov_dual_group_all_b(*((const bfloat128*)&bv), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                if (hf == 0) d1 = dv; else d2 = dv;
            }
            const bfloat128 sc_bf = v_bf16_shuffle_vb(d2, sh_sc, 0, v_bf16_shuffle_b(d1, sh_sc, 0, d1), ms_odd, 0);
            uchar256 lo_u8, hi_u8;
            G2M_MXFP4_UNPACK_ASH(pkv, lo_u8, hi_u8);
            const bfloat128_pair_t lp = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&lo_u8));
            const bfloat128_pair_t hp = v_convert_f8_to_bf16_all_b(*((const minifloat256*)&hi_u8));
            bfloat128 a0 = lp.v1 * sc_bf, a1 = hp.v1 * sc_bf, a2 = lp.v2 * sc_bf, a3 = hp.v2 * sc_bf;
            int5 oc = {0, j, 0, 0, 0};
#pragma loop_unroll(1)
            for (int dg = 0; dg < 4; ++dg) {
                const bfloat128 x0 = v_bf16_mov_dual_group_all_b(a0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                const bfloat128 x1 = v_bf16_mov_dual_group_all_b(a1, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                const bfloat128 x2 = v_bf16_mov_dual_group_all_b(a2, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                const bfloat128 x3 = v_bf16_mov_dual_group_all_b(a3, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                bfloat128 vo = v_bf16_shuffle_b(x0, sh_zip, 0, x0);
                vo = v_bf16_shuffle_vb(x1, sh_zip, 0, vo, m1, 0);
                vo = v_bf16_shuffle_vb(x2, sh_zip, 0, vo, m2, 0);
                vo = v_bf16_shuffle_vb(x3, sh_zip, 0, vo, m3, 0);
                oc[0] = dg << 7;
                v_bf16_st_tnsr(oc, t5, vo);
                a0 = v_bf16_mov_dual_group_all_b(a0, 0xffffffff, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0);
                a1 = v_bf16_mov_dual_group_all_b(a1, 0xffffffff, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0);
                a2 = v_bf16_mov_dual_group_all_b(a2, 0xffffffff, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0);
                a3 = v_bf16_mov_dual_group_all_b(a3, 0xffffffff, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0);
            }
        } else {
            int5 oc = {0, j, 0, 0, 0};
#pragma loop_unroll(1)
            for (int c = 0; c < 4; ++c) { oc[0] = c << 7; v_bf16_st_tnsr(oc, t5, zero); }
        }
    }
}
