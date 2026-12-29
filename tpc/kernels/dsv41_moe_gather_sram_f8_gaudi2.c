// DSV4.1f Stage-2 24-TPC SRAM-Bucketed FP8_143 Gather for Direct MME Routed MoE (0 VLM spills!).
// Caches per-expert sram_cnt[eg, 0..23] in 1-cycle SLM via 8-way parallel scalar loads (3 latency rounds
// instead of up to 120 serial scalar loads across slices), skips empty buckets via bitmask, and copies
// FP8 rows with 8-vector double-buffered HBM/L1 prefetch.
//
// Tensors (TPC dim 0 fastest):
//   x_glob_fp8 u8  [K, TG]              (K = 5120, natural FP8_143)
//   top_w      f32 [J * TG]             (1D flattened [J, TG])
//   x_scale    f32 [64, TG]             (lane 0 = input activation PoT scale)
//   sram_cnt   i32 [cnt_stride, 24]     (SRAM from dsv41_moe_route_pack / route_pkt_f8)
//   sram_hits  i32 [max_p, E_loc, 24]   (SRAM from dsv41_moe_route_pack / route_pkt_f8)
//   x_exp      u8  [K, M_cap, E_loc]    (output FP8_143 rows for Direct MME)
//   exp_cnt    i32 [64, E_loc]          (lane 0 = slice cnt <= m_cap, lane 1 = total raw_cnt)
//   exp_tw     f32 [256, E_loc]         (lane m = top_w for expert e slot m)
//   exp_sx     f32 [256, E_loc]         (lane m = x_scale for expert e slot m)
//   tok_em     i32 [64, J, TG]          (lane 0..63 = (e << 8) | m for slice hits, -1 otherwise)
// Index space: [n_slices * E_loc] split across 24 TPCs.
// Params: m_cap_cfg (m_cap | (e_off << 16) | ((m_start >> 4) << 24)), jj_cfg (J | (s_shift << 8)).
#include "g2m_math_gaudi2.h"

__local__ int c_cache[24];

static inline void copy_fp8_row(int t, int cnt, int e, int NK, tensor x_glob_fp8, tensor x_exp) {
    int5 xc = {0, t, 0, 0, 0};
    int5 oc = {0, cnt, e, 0, 0};
    int kb = 0;
    if (NK >= 8) {
        xc[0] = 0;   uchar256 v0 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        xc[0] = 256; uchar256 v1 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        xc[0] = 512; uchar256 v2 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
        xc[0] = 768; uchar256 v3 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
#pragma loop_unroll(1)
        for (; kb + 8 <= NK; kb += 4) {
            const int k_ld = (kb + 4) << 8;
            const int k_st = kb << 8;
            xc[0] = k_ld;       const uchar256 n0 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
            xc[0] = k_ld + 256; const uchar256 n1 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
            xc[0] = k_ld + 512; const uchar256 n2 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
            xc[0] = k_ld + 768; const uchar256 n3 = v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS);
            oc[0] = k_st;       v_u8_st_tnsr(oc, x_exp, v0);
            oc[0] = k_st + 256; v_u8_st_tnsr(oc, x_exp, v1);
            oc[0] = k_st + 512; v_u8_st_tnsr(oc, x_exp, v2);
            oc[0] = k_st + 768; v_u8_st_tnsr(oc, x_exp, v3);
            v0 = n0; v1 = n1; v2 = n2; v3 = n3;
        }
        const int k_st = kb << 8;
        oc[0] = k_st;       v_u8_st_tnsr(oc, x_exp, v0);
        oc[0] = k_st + 256; v_u8_st_tnsr(oc, x_exp, v1);
        oc[0] = k_st + 512; v_u8_st_tnsr(oc, x_exp, v2);
        oc[0] = k_st + 768; v_u8_st_tnsr(oc, x_exp, v3);
        kb += 4;
    }
    for (; kb < NK; ++kb) {
        const int k0 = kb << 8;
        xc[0] = k0;
        oc[0] = k0;
        v_u8_st_tnsr(oc, x_exp, v_u8_ld_tnsr_b(xc, x_glob_fp8, SW_L0CS));
    }
}

void main(tensor x_glob_fp8, tensor top_w, tensor x_scale, tensor sram_cnt, tensor sram_hits,
          tensor x_exp, tensor exp_cnt, tensor exp_tw, tensor exp_sx, tensor tok_em,
          int m_cap_cfg, int jj_cfg)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    if (start[0] >= end[0]) return;

    const int m_cap = m_cap_cfg & 0xffff;
    const int e_off = ((m_cap_cfg >> 16) & 0xff) | (((jj_cfg >> 11) & 0x1f) << 8);
    const int m_start = ((m_cap_cfg >> 24) & 0xff) << 4;
    const int m_end = m_start + m_cap;
    const int J = jj_cfg & 0xff;
    const int s_shift = (jj_cfg >> 8) & 3;
    const int w13_hilo = (jj_cfg >> 10) & 1;
    const int n_slices = 1 << s_shift;
    const int p_step = 24 >> s_shift;
    const int K = get_dim_size(x_glob_fp8, 0);
    const int e_loc = get_dim_size(exp_cnt, 1);
    const int TG_hilo = w13_hilo ? (get_dim_size(x_glob_fp8, 1) >> 1) : 0;
    const int NK = K >> 8;

    const int64 lanes0 = (int64)read_lane_id_4b_b();
    const int64 lanes1 = lanes0 + 64;
    const int64 lanes2 = lanes0 + 128;
    const int64 lanes3 = lanes0 + 192;

    int next_sl = 0;
    int next_e = start[0];
    if (n_slices > 1) {
        while (next_e >= e_loc) { next_e -= e_loc; ++next_sl; }
    }

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int sl = next_sl;
        const int e = next_e;
        if (n_slices > 1) {
            if (++next_e == e_loc) { next_e = 0; ++next_sl; }
        } else {
            ++next_e;
        }
        const int p_beg = sl * p_step;
        const int eg = e_off + e;
        const int p_lim = (sl == 0) ? 24 : (p_beg + p_step);

        int tot_acc = 0;
        unsigned int nz_acc = 0u;
#pragma loop_unroll(1)
        for (int pb = 0; pb < p_lim; pb += 8) {
            if (pb + 8 <= p_lim) {
                int5 s0 = {eg, pb + 0, 0, 0, 0}, s1 = {eg, pb + 1, 0, 0, 0};
                int5 s2 = {eg, pb + 2, 0, 0, 0}, s3 = {eg, pb + 3, 0, 0, 0};
                int5 s4 = {eg, pb + 4, 0, 0, 0}, s5 = {eg, pb + 5, 0, 0, 0};
                int5 s6 = {eg, pb + 6, 0, 0, 0}, s7 = {eg, pb + 7, 0, 0, 0};
                const int c0 = s_i32_ld_g((__global__ int*)gen_addr(s0, sram_cnt));
                const int c1 = s_i32_ld_g((__global__ int*)gen_addr(s1, sram_cnt));
                const int c2 = s_i32_ld_g((__global__ int*)gen_addr(s2, sram_cnt));
                const int c3 = s_i32_ld_g((__global__ int*)gen_addr(s3, sram_cnt));
                const int c4 = s_i32_ld_g((__global__ int*)gen_addr(s4, sram_cnt));
                const int c5 = s_i32_ld_g((__global__ int*)gen_addr(s5, sram_cnt));
                const int c6 = s_i32_ld_g((__global__ int*)gen_addr(s6, sram_cnt));
                const int c7 = s_i32_ld_g((__global__ int*)gen_addr(s7, sram_cnt));
                c_cache[pb + 0] = c0; c_cache[pb + 1] = c1;
                c_cache[pb + 2] = c2; c_cache[pb + 3] = c3;
                c_cache[pb + 4] = c4; c_cache[pb + 5] = c5;
                c_cache[pb + 6] = c6; c_cache[pb + 7] = c7;
                tot_acc += (c0 + c1) + (c2 + c3) + (c4 + c5) + (c6 + c7);
                if (c0 > 0) nz_acc |= (1u << (pb + 0));
                if (c1 > 0) nz_acc |= (1u << (pb + 1));
                if (c2 > 0) nz_acc |= (1u << (pb + 2));
                if (c3 > 0) nz_acc |= (1u << (pb + 3));
                if (c4 > 0) nz_acc |= (1u << (pb + 4));
                if (c5 > 0) nz_acc |= (1u << (pb + 5));
                if (c6 > 0) nz_acc |= (1u << (pb + 6));
                if (c7 > 0) nz_acc |= (1u << (pb + 7));
            } else {
                for (int p = pb; p < p_lim; ++p) {
                    int5 sc = {eg, p, 0, 0, 0};
                    const int cp = s_i32_ld_g((__global__ int*)gen_addr(sc, sram_cnt));
                    c_cache[p] = cp;
                    tot_acc += cp;
                    if (cp > 0) nz_acc |= (1u << p);
                }
            }
        }

        if (n_slices > 1 && sl == 0) {
            const int tot = tot_acc;
            const int cnt = (tot > m_start) ? ((tot < m_end) ? (tot - m_start) : m_cap) : 0;
            int5 cc = {0, e, 0, 0, 0};
            const int64 cv = v_i32_sel_eq_i32_b(lanes0, 1, tot, (int64)cnt);
            v_i32_st_tnsr(cc, exp_cnt, cv);
        }

        const unsigned int slice_mask = (n_slices == 1) ? 0xffffffu : (((1u << p_step) - 1u) << p_beg);
        unsigned int nz = nz_acc & slice_mask;

        if (n_slices == 1 && nz == 0u) {
            int5 cc = {0, e, 0, 0, 0};
            v_i32_st_tnsr(cc, exp_cnt, (int64)0);
            const float64 zf = (float64)0.0f;
            v_f32_st_tnsr(cc, exp_tw, zf);
            if (m_cap > 64)  { cc[0] = 64;  v_f32_st_tnsr(cc, exp_tw, zf); }
            if (m_cap > 128) { cc[0] = 128; v_f32_st_tnsr(cc, exp_tw, zf); cc[0] = 192; v_f32_st_tnsr(cc, exp_tw, zf); }
            continue;
        }
        if (nz == 0u) continue;

        int raw_cnt = 0;
        if (n_slices > 1 && sl > 0) {
            unsigned int pre = nz_acc & ((1u << p_beg) - 1u);
            while (pre != 0u) {
                const int p = s_u32_find_first(pre, SW_FIND_ONE | SW_LSB);
                pre &= pre - 1u;
                raw_cnt += c_cache[p];
            }
        }

        int cnt_s = 0;
        float64 twa = (float64)0.0f, twb = (float64)0.0f, twc = (float64)0.0f, twd = (float64)0.0f;

        while (nz != 0u) {
            const int p = s_u32_find_first(nz, SW_FIND_ONE | SW_LSB);
            nz &= nz - 1u;
            const int cp = c_cache[p];

#pragma loop_unroll(1)
            for (int i = 0; i < cp; ++i) {
                int5 hc = {i, eg, p, 0, 0};
                const int tj = s_i32_ld_g((__global__ int*)gen_addr(hc, sram_hits));
                const int t = tj >> 4;
                const int j = tj & 15;
                int5 tmc = {0, j, t, 0, 0};

                if (raw_cnt >= m_start && raw_cnt < m_end) {
                    const int m = raw_cnt - m_start;
                    int5 wc = {t * J + j, 0, 0, 0, 0};
                    const float tw = s_f32_ld_g((__global__ float*)gen_addr(wc, top_w));
                    int5 sxc = {0, t, 0, 0, 0};
                    const float sx = s_f32_ld_g((__global__ float*)gen_addr(sxc, x_scale));
                    int5 esxc = {m, e, 0, 0, 0};
                    v_f32_st_tnsr_partial(esxc, exp_sx, (float64)sx, 0, 0);
                    if (n_slices > 1) {
                        int5 etwc = {m, e, 0, 0, 0};
                        v_f32_st_tnsr_partial(etwc, exp_tw, (float64)tw, 0, 0);
                    } else {
                        twa = v_f32_sel_eq_i32_b(lanes0, m, tw, twa);
                        if (m_cap > 64)  twb = v_f32_sel_eq_i32_b(lanes1, m, tw, twb);
                        if (m_cap > 128) {
                            twc = v_f32_sel_eq_i32_b(lanes2, m, tw, twc);
                            twd = v_f32_sel_eq_i32_b(lanes3, m, tw, twd);
                        }
                    }
                    v_i32_st_tnsr(tmc, tok_em, (int64)((eg << 8) | m));
                    if (w13_hilo) {
                        copy_fp8_row(t, m << 1, e, NK, x_glob_fp8, x_exp);
                        copy_fp8_row(TG_hilo + t, (m << 1) + 1, e, NK, x_glob_fp8, x_exp);
                    } else {
                        copy_fp8_row(t, m, e, NK, x_glob_fp8, x_exp);
                    }
                    ++cnt_s;
                } else {
                    v_i32_st_tnsr(tmc, tok_em, (int64)(-1));
                }
                ++raw_cnt;
            }
        }

        if (n_slices == 1) {
            int5 cc = {0, e, 0, 0, 0};
            const int64 cv = v_i32_sel_eq_i32_b(lanes0, 1, raw_cnt, (int64)cnt_s);
            v_i32_st_tnsr(cc, exp_cnt, cv);
            v_f32_st_tnsr(cc, exp_tw, twa);
            if (m_cap > 64)  { cc[0] = 64;  v_f32_st_tnsr(cc, exp_tw, twb); }
            if (m_cap > 128) { cc[0] = 128; v_f32_st_tnsr(cc, exp_tw, twc); cc[0] = 192; v_f32_st_tnsr(cc, exp_tw, twd); }
        }
    }
}
