// DSV4.1f C1 Zero-Bounce Vectorized QMAN/Meta Gather (Wave 4A Bonus 1C).
// Eliminates per-hit blocking s_f32_ld_g on x_scale & top_w AND all cfg_u32/layer_w_u32 ld_g inside loops!
// Supports both EP direct (tp_orig_eloc == 0) and TP indirect (tp_orig_eloc > 0, up to 384 experts including
// 128-expert 3L Draft TP-MME with e_loc = 16, e_half = 8, T = 5, J = 3).
// Exact 13-tensor + 1-scalar ABI preserved. Zero VLM spills (0, 0), zero inner-loop ld_g.
#include "g2m_math_gaudi2.h"

__local__ int gq2_idx[96];
__local__ int gq2_slot_orig[128];
__local__ int gq2_e2s[384];
__local__ int gq2_u_slot[128];
__local__ int gq2_scnt[128];
__local__ int gq2_off[8];

static inline int64 gq2_bcast_i32(int64 v, int lane_id) {
    const int dg = (lane_id >> 4) & 3;
    const int gr = (lane_id >> 3) & 1;
    const int ln = lane_id & 7;
    int64 d = (dg == 1) ? v_i32_mov_dual_group_all_b(v, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0)
            : (dg == 2) ? v_i32_mov_dual_group_all_b(v, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0)
            : (dg == 3) ? v_i32_mov_dual_group_all_b(v, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0)
                        : v_i32_mov_dual_group_all_b(v, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    if (gr != 0) {
        const int g1_to_g0 = SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
        d = v_i32_mov_group_b(d, 0xffffffff, g1_to_g0, d);
    }
    return v_i32_shuffle_b(d, (unsigned char)(0x80 | ln), 0, d);
}

static inline float64 gq2_bcast_f32(float64 v, int lane_id) {
    return as_float64(gq2_bcast_i32(as_int64(v), lane_id));
}

static inline void copy_hilo_row_v2(tensor x_fp8, tensor moe_x_exp, int H, int T, int t, int m, int idx) {
    int5 xch = {0, t, 0, 0, 0};
    int5 xcl = {0, T + t, 0, 0, 0};
    int5 och = {0, m << 1, idx, 0, 0};
    int5 ocl = {0, (m << 1) + 1, idx, 0, 0};
    int c = 0;
#pragma loop_unroll(1)
    for (; c + 512 <= H; c += 512) {
        xch[0] = c;       const uchar256 h0 = v_u8_ld_tnsr_b(xch, x_fp8);
        xcl[0] = c;       const uchar256 l0 = v_u8_ld_tnsr_b(xcl, x_fp8);
        xch[0] = c + 256; const uchar256 h1 = v_u8_ld_tnsr_b(xch, x_fp8);
        xcl[0] = c + 256; const uchar256 l1 = v_u8_ld_tnsr_b(xcl, x_fp8);
        och[0] = c;       v_u8_st_tnsr(och, moe_x_exp, h0);
        ocl[0] = c;       v_u8_st_tnsr(ocl, moe_x_exp, l0);
        och[0] = c + 256; v_u8_st_tnsr(och, moe_x_exp, h1);
        ocl[0] = c + 256; v_u8_st_tnsr(ocl, moe_x_exp, l1);
    }
    for (; c < H; c += 256) {
        xch[0] = c; xcl[0] = c;
        och[0] = c; ocl[0] = c;
        v_u8_st_tnsr(och, moe_x_exp, v_u8_ld_tnsr_b(xch, x_fp8));
        v_u8_st_tnsr(ocl, moe_x_exp, v_u8_ld_tnsr_b(xcl, x_fp8));
    }
}

void main(tensor x_fp8, tensor x_scale, tensor idx_local, tensor top_w,
          tensor moe_x_exp, tensor exp_cnt, tensor exp_tw, tensor exp_sx, tensor tok_em,
          tensor code_u32, tensor cfg_u32, tensor layer_w_u32, tensor exp_meta,
          int layer_idx)
{
    const int5 st = get_index_space_offset();
    const int5 en = st + get_index_space_size();
    if (st[0] >= en[0]) return;

    // 2 non-blocking vector loads for cfg_u32 + layer_w_u32 (0 ld_g inside wi / is_w2 loops!)
    const int64 vcfg = v_i32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, cfg_u32);
    const int64 vlw  = v_i32_ld_tnsr_b((int5){0, layer_idx, 0, 0, 0}, layer_w_u32);

    // Preload control params & all 8 QMAN stage offsets once outside all loops (1 cacheline).
    int5 cc = {0, 0, 0, 0, 0};
    gq2_off[0] = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32)); cc[0] = 1;
    gq2_off[1] = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32)); cc[0] = 2;
    gq2_off[2] = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32)); cc[0] = 3;
    gq2_off[3] = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32)); cc[0] = 4;
    gq2_off[4] = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32)); cc[0] = 5;
    gq2_off[5] = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32)); cc[0] = 6;
    gq2_off[6] = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32)); cc[0] = 7;
    gq2_off[7] = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
    cc[0] = 22; const int e_half = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
    cc[0] = 23; const int e_loc_cfg = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
    const int e_loc = (e_loc_cfg > 0) ? e_loc_cfg : (e_half << 1);
    cc[0] = 24; const int split2 = (s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32)) != 0) ? 1 : 0;
    cc[0] = 25; const int tp_orig_eloc = s_i32_ld_g((__global__ int*)gen_addr(cc, cfg_u32));
    const int n_hg = e_half >> 2;
    const int n_grp = e_loc >> 2;
    const int H = get_dim_size(x_fp8, 0);
    const int J = get_dim_size(idx_local, 0);
    const int T = get_dim_size(idx_local, 1);
    const int m_cap_half = get_dim_size(moe_x_exp, 1) >> 1;

    // Cache idx_local[J, T] (<= 96 i32 entries) into SLM once.
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < J; ++k) {
            int5 ic = {k, t, 0, 0, 0};
            gq2_idx[t * J + k] = s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local));
        }
    }

    int n_uniq = 0;
    if (tp_orig_eloc > 0) {
        const int n_tot_tp = T * J;
#pragma loop_unroll(1)
        for (int i = 0; i < n_tot_tp; ++i) {
            const int o = gq2_idx[i];
            if (o >= 0 && o < 384) gq2_e2s[o] = -1;
        }
        int ga = 0, sa = 0, gb = 0, sb = 0;
#pragma loop_unroll(1)
        for (int i = 0; i < n_tot_tp; ++i) {
            const int orig = gq2_idx[i];
            if (orig < 0 || orig >= tp_orig_eloc) { gq2_idx[i] = -1; continue; }
            int found = gq2_e2s[orig];
            if (found < 0 && n_uniq < e_loc) {
                const int u = n_uniq++;
                if ((u & 1) == 0) {
                    found = (ga << 2) + sa;
                    if (++ga == n_hg) { ga = 0; ++sa; }
                } else {
                    found = e_half + (gb << 2) + sb;
                    if (++gb == n_hg) { gb = 0; ++sb; }
                }
                gq2_e2s[orig] = found;
                gq2_u_slot[u] = found;
                gq2_slot_orig[found] = orig;
            }
            gq2_idx[i] = found;
        }
    }

    const int64 lanes = (int64)read_lane_id_4b_b();
    const int wi_lim = split2 ? (n_grp << 1) : n_grp;
    const int meta_wi_a = wi_lim - 1;
    const int meta_wi_b = (wi_lim >= 2) ? (wi_lim - 2) : 0;

    if (st[0] <= meta_wi_b && meta_wi_b < en[0]) {
        int5 mc = {256, 0, 0, 0, 0};
        const int eb_orig = (tp_orig_eloc > 0) ? (layer_idx * tp_orig_eloc) : (layer_idx * e_loc);
        v_i32_st_tnsr(mc, exp_meta, (int64)eb_orig);
        if (tp_orig_eloc > 0) {
            int64 vg0 = (int64)0, vg1 = (int64)0;
#pragma loop_unroll(1)
            for (int u = 0; u < n_uniq; ++u) {
                const int s = gq2_u_slot[u];
                const int ge = eb_orig + gq2_slot_orig[s];
                if (s < 64) vg0 = v_i32_sel_eq_i32_b(lanes, s, ge, vg0);
                else        vg1 = v_i32_sel_eq_i32_b(lanes, s - 64, ge, vg1);
            }
            mc[0] = 320; v_i32_st_tnsr(mc, exp_meta, vg0);
            if (e_loc > 64) { mc[0] = 384; v_i32_st_tnsr(mc, exp_meta, vg1); }
        }
    }

    if (st[0] <= meta_wi_a && meta_wi_a < en[0]) {
        for (int s = 0; s < e_loc; ++s) gq2_scnt[s] = 0;
        int64 va0 = (int64)(-1), va1 = (int64)(-1), vb0 = (int64)(-1), vb1 = (int64)(-1);
        int na = 0, nb = 0;
        const int n_tot = T * J;
#pragma loop_unroll(1)
        for (int i = 0; i < n_tot; ++i) {
            const int idx = gq2_idx[i];
            if (idx < 0 || idx >= e_loc) continue;
            const int m = gq2_scnt[idx]++;
            if (m >= m_cap_half) continue;
            if (idx < e_half) {
                const int val = (idx << 8) | m;
                if (na < 64) va0 = v_i32_sel_eq_i32_b(lanes, na, val, va0);
                else if (na < 128) va1 = v_i32_sel_eq_i32_b(lanes, na - 64, val, va1);
                ++na;
            } else {
                const int val = ((idx - e_half) << 8) | m;
                if (nb < 64) vb0 = v_i32_sel_eq_i32_b(lanes, nb, val, vb0);
                else if (nb < 128) vb1 = v_i32_sel_eq_i32_b(lanes, nb - 64, val, vb1);
                ++nb;
            }
        }
        int5 mc = {0, 0, 0, 0, 0};
        v_i32_st_tnsr(mc, exp_meta, va0);
        mc[0] = 64;  v_i32_st_tnsr(mc, exp_meta, va1);
        mc[0] = 128; v_i32_st_tnsr(mc, exp_meta, vb0);
        mc[0] = 192; v_i32_st_tnsr(mc, exp_meta, vb1);
    }

    const int kNopW0  = 0;
    const int kNopW1  = (int)0x8a000000u;
    const int kBulkW0 = 4;
    const int kBulkW1 = (int)0x82b00800u;
    const int kExecW0 = 0x3ff;
    const int kExecW1 = (int)0x81b00400u;
    const int64 lane_mod16 = lanes & 15;
    const int64 lane_slot  = lanes >> 4;
    const int64 v_nop = v_i32_sel_eq_i32_b(lanes & 1, 0, kNopW0, kNopW1);

    for (int wi = st[0]; wi < en[0]; ++wi) {
        if (wi >= wi_lim) continue;
        const int role = split2 ? ((wi >= n_grp) ? 1 : 0) : -1;
        const int grp  = (role == 1) ? (wi - n_grp) : wi;
        const int e0 = grp << 2;
        const int h_idx = (grp >= n_hg) ? 1 : 0;
        const int g_in_h = h_idx ? (grp - n_hg) : grp;

        int cnt0 = 0, cnt1 = 0, cnt2 = 0, cnt3 = 0;
        float64 v_tw0 = 0.0f, v_tw1 = 0.0f, v_tw2 = 0.0f, v_tw3 = 0.0f;
        float64 v_sx0 = 0.0f, v_sx1 = 0.0f, v_sx2 = 0.0f, v_sx3 = 0.0f;

        for (int t = 0; t < T; ++t) {
            float64 vsx_t = 0.0f, vtw_row = 0.0f;
            int loaded_row = 0;
            const int tb = t * J;
            for (int k = 0; k < J; ++k) {
                const int idx = gq2_idx[tb + k];
                if (idx < e0 || idx >= e0 + 4) continue;
                const int s = idx - e0;
                int m = 0;
                if (s == 0)      m = cnt0++;
                else if (s == 1) m = cnt1++;
                else if (s == 2) m = cnt2++;
                else             m = cnt3++;
                if (m >= m_cap_half) continue;

                if (role < 0 || (((s + m) & 1) == role)) {
                    copy_hilo_row_v2(x_fp8, moe_x_exp, H, T, t, m, idx);
                }
                if (role <= 0) {
                    if (!loaded_row) {
                        vsx_t   = gq2_bcast_f32(v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, x_scale), 0);
                        vtw_row = v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, top_w);
                        loaded_row = 1;
                    }
                    const float64 vtw = gq2_bcast_f32(vtw_row, k);
                    v_i32_st_tnsr((int5){0, k, t, 0, 0}, tok_em, (int64)((idx << 8) | m));
                    if (s == 0)      { v_tw0 = v_f32_sel_eq_i32_b(lanes, m, vtw, v_tw0); v_sx0 = v_f32_sel_eq_i32_b(lanes, m, vsx_t, v_sx0); }
                    else if (s == 1) { v_tw1 = v_f32_sel_eq_i32_b(lanes, m, vtw, v_tw1); v_sx1 = v_f32_sel_eq_i32_b(lanes, m, vsx_t, v_sx1); }
                    else if (s == 2) { v_tw2 = v_f32_sel_eq_i32_b(lanes, m, vtw, v_tw2); v_sx2 = v_f32_sel_eq_i32_b(lanes, m, vsx_t, v_sx2); }
                    else             { v_tw3 = v_f32_sel_eq_i32_b(lanes, m, vtw, v_tw3); v_sx3 = v_f32_sel_eq_i32_b(lanes, m, vsx_t, v_sx3); }
                }
            }
        }

        if (role <= 0) {
            int5 ec = {0, e0, 0, 0, 0};
            ec[1] = e0 + 0; v_i32_st_tnsr(ec, exp_cnt, (int64)cnt0);
            if (cnt0 > 0) { v_f32_st_tnsr(ec, exp_tw, v_tw0); v_f32_st_tnsr(ec, exp_sx, v_sx0); }
            ec[1] = e0 + 1; v_i32_st_tnsr(ec, exp_cnt, (int64)cnt1);
            if (cnt1 > 0) { v_f32_st_tnsr(ec, exp_tw, v_tw1); v_f32_st_tnsr(ec, exp_sx, v_sx1); }
            ec[1] = e0 + 2; v_i32_st_tnsr(ec, exp_cnt, (int64)cnt2);
            if (cnt2 > 0) { v_f32_st_tnsr(ec, exp_tw, v_tw2); v_f32_st_tnsr(ec, exp_sx, v_sx2); }
            ec[1] = e0 + 3; v_i32_st_tnsr(ec, exp_cnt, (int64)cnt3);
            if (cnt3 > 0) { v_f32_st_tnsr(ec, exp_tw, v_tw3); v_f32_st_tnsr(ec, exp_sx, v_sx3); }
        }

        const int grp_off = g_in_h << 6;
        const int w2_beg = (role == 1) ? 1 : 0;
        const int w2_end = (role == 0) ? 1 : 2;
        for (int is_w2 = w2_beg; is_w2 < w2_end; ++is_w2) {
            const int cfg_a = is_w2 ? 14 : 8;
            const int cfg_c = is_w2 ? 17 : 11;
            const int cfg_b_st = is_w2 ? 21 : 20;
            const int lw_off = is_w2 ? 2 : 0;
            const int off_idx = ((is_w2 << 1) | h_idx) << 1;

            const uint64 ua_lo = (uint64)gq2_bcast_i32(vcfg, cfg_a + 0);
            const uint64 ua_hi = (uint64)gq2_bcast_i32(vcfg, cfg_a + 1);
            const uint64 a_str = (uint64)gq2_bcast_i32(vcfg, cfg_a + 2);
            const uint64 uc_lo = (uint64)gq2_bcast_i32(vcfg, cfg_c + 0);
            const uint64 uc_hi = (uint64)gq2_bcast_i32(vcfg, cfg_c + 1);
            const uint64 c_str = (uint64)gq2_bcast_i32(vcfg, cfg_c + 2);
            const uint64 b_str = (uint64)gq2_bcast_i32(vcfg, cfg_b_st);
            const uint64 ub_lo = (uint64)gq2_bcast_i32(vlw, lw_off + 0);
            const uint64 ub_hi = (uint64)gq2_bcast_i32(vlw, lw_off + 1);

            const int off0 = gq2_off[off_idx + 0];
            const int off1 = gq2_off[off_idx + 1];

            int64 vout = v_nop;
            for (int s = 0; s < 4; ++s) {
                const int cnt = (s == 0) ? cnt0 : ((s == 1) ? cnt1 : ((s == 2) ? cnt2 : cnt3));
                if (cnt <= 0) continue;
                const int e = e0 + s;
                const int w_e = (tp_orig_eloc > 0) ? gq2_slot_orig[e] : e;
                const uint64 da = (uint64)(unsigned int)e * a_str;
                const uint64 db = (uint64)(unsigned int)w_e * b_str;
                const uint64 dc = (uint64)(unsigned int)e * c_str;
                const uint64 ra_lo = ua_lo + da;
                const uint64 ra_hi = ua_hi + v_u32_sel_less_u32_b(ra_lo, ua_lo, (unsigned int)1u, (unsigned int)0u);
                const uint64 rb_lo = ub_lo + db;
                const uint64 rb_hi = ub_hi + v_u32_sel_less_u32_b(rb_lo, ub_lo, (unsigned int)1u, (unsigned int)0u);
                const uint64 rc_lo = uc_lo + dc;
                const uint64 rc_hi = uc_hi + v_u32_sel_less_u32_b(rc_lo, uc_lo, (unsigned int)1u, (unsigned int)0u);

                int64 vs = v_nop;
                vs = v_i32_sel_eq_i32_b(lane_mod16, 0,  kBulkW0, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 1,  kBulkW1, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 2,  0, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 3,  0, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 4,  (int64)rc_lo, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 5,  (int64)rc_hi, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 6,  (int64)ra_lo, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 7,  (int64)ra_hi, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 8,  (int64)rb_lo, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 9,  (int64)rb_hi, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 12, kExecW0, vs);
                vs = v_i32_sel_eq_i32_b(lane_mod16, 13, kExecW1, vs);
                vout = v_i32_sel_eq_i32_b(lane_slot, s, vs, vout);
            }
            int5 qoc = {off0 + grp_off, 0, 0, 0, 0};
            v_i32_st_tnsr(qoc, code_u32, vout);
            qoc[0] = off1 + grp_off;
            v_i32_st_tnsr(qoc, code_u32, vout);
        }
    }
}
