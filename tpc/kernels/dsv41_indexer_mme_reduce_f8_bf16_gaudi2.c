// DSV4.1f Direct FP8_143 MME Indexer 128-Wide BF16->F32 ReLU*iw_eff*k_scale Head Reduction.
// Reads BF16 dot-product tiles from SRAM (from iq_f8 @ ik_f8^T), accumulates ReLU * (iw * q_scale) in F32,
// de-interleaves ONCE via g2m_eo_to_nat, multiplies by per-key k_scale[j_loc], and stores F32 scores to HBM.
// Supports pr_mode in {0, 1, 2}, allow_unpruned_id (0x100), 1D [65536] or 2D [16384, T_chunk] k_scale,
// and linear / legacy-tree / gen-tree / multi-tree pos_buf encodings.
// Table-free (0 LOOKUP, 0 CALC_FP_SPECIAL), 0 VLM spills, 0 inner-loop ld_g.
//
// Tensors (TPC dim 0 fastest):
//   0: dots_bf16 bf16 [TILE_N, 32, TW]     (SRAM output of Direct FP8 MME iq_f8 @ ik_f8^T in BF16)
//   1: iw_eff    f32  [32, T_full]         (HBM: iw * q_scale)
//   2: pos_buf   i32  [1 or T_full]        (HBM)
//   3: cand_cnt  i32  [64, T_full]         (HBM; used only when pr_mode != 0)
//   4: scores    f32  [max_cmp_pad, T_full](HBM)
//   5: k_scale   f32  [65536] or [16384, T_chunk] (HBM/SRAM: per-key F32 exact scale)
// Index space: [(TILE_N / 128) * TW].
// Params: t_base, k_base, ratio (2 or 1), is_prefill (0 or 1), is_pruned (pr_mode | optional 0x100).
#include "g2m_math_gaudi2.h"

__local__ float iw_loc[32];

void main(tensor dots_bf16, tensor iw_eff, tensor pos_buf, tensor cand_cnt, tensor scores, tensor k_scale,
          int t_base, int k_base, int ratio, int is_prefill, int is_pruned)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int tile_n = get_dim_size(dots_bf16, 0);
    const int nv = tile_n >> 7;
    const int T_full = get_dim_size(iw_eff, 1);
    const int wrap_64k = (get_dim_size(scores, 0) == 65536);
    const int ksc_is_2d = (get_dim_size(k_scale, 1) > 1);

    const int is_pf = is_prefill & 0xff;
    const int t_off = is_prefill >> 8;
    const int pr_mode = is_pruned & 0xff;
    const int pr_allow_unpruned = (is_pruned & 0x100) != 0;

    const int multi = (!is_pf) && (get_dim_size(pos_buf, 0) > 1);
    int5 pc = {0, 0, 0, 0, 0};
    const int pos0_raw = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    const int start_pos = multi ? 0 : pos0_raw;
    const int end_pos = start_pos + T_full;
    const int cmp_len_base = (ratio == 2) ? (end_pos >> 1) : end_pos;
    const int is_gen_tree = (multi && g2m_pos_is_gen_tree(pos_buf)) ? 1 : 0;
    const int is_mtree = (!is_gen_tree && multi && g2m_pos_is_multi_tree(pos_buf)) ? 1 : 0;
    int gt_N = 0, gt_nr2 = 0, gt_pos0 = pos0_raw;
    if (is_gen_tree) {
        int5 c17 = {17, 0, 0, 0, 0}, c18 = {18, 0, 0, 0, 0};
        const int m17 = s_i32_ld_g((__global__ int*)gen_addr(c17, pos_buf));
        gt_N = m17 & 0xff;
        gt_nr2 = (m17 >> 8) & 0xff;
        gt_pos0 = s_i32_ld_g((__global__ int*)gen_addr(c18, pos_buf));
    }
    int is_tree = 0;
    if (!is_gen_tree && !is_mtree && multi && T_full == 6 && pr_mode == 0) {
        int5 p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == pos0_raw + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == pos0_raw + 1);
    }

    const int64 lane_id = (int64)read_lane_id_4b_b();
    int cached_t = -1;
    int cached_N_eff = 0;
    int cached_skip_lo = 0;
    int cached_skip_hi = 0;
    int cached_gt_vis = 0;
    int cached_gt_act = is_gen_tree;
    int cached_gt_p0 = gt_pos0;
    int cached_gt_N = gt_N;
    int cached_gt_nr2 = gt_nr2;
    int cached_nb = 0;
    int cached_gt_fold = 0;
    int cached_tb0 = -1, cached_tb1 = -1, cached_tb2 = -1;

    int wt = start[0] / nv;
    int v = start[0] - wt * nv;
    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int t_loc = (pr_mode == 2) ? (wt >> 1) : wt;
        const int t = t_off + t_base + t_loc;
        const int eff_k_base = (pr_mode == 2) ? (k_base + ((wt & 1) << 13)) : k_base;

        if (t != cached_t) {
            cached_t = t;
            int cmp_len = cmp_len_base;
            int cmp_act = cmp_len_base;
            int skip_lo = 0, skip_hi = 0;
            if (multi) {
                if (is_gen_tree) {
                    int5 ptc = {t, 0, 0, 0, 0};
                    const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + 1;
                    cmp_act = (ratio == 2) ? (pt >> 1) : pt;
                    int5 vc = {37 + t, 0, 0, 0, 0};
                    const int vis = s_i32_ld_g((__global__ int*)gen_addr(vc, pos_buf));
                    cached_gt_vis = (ratio == 2) ? ((vis >> 16) & 0xffff) : (vis & 0xffff);
                    if (ratio == 2) {
                        int5 prc = {21 + t, 0, 0, 0, 0};
                        const int d_r2 = (s_i32_ld_g((__global__ int*)gen_addr(prc, pos_buf)) >> 24) & 0xff;
                        cmp_len = (gt_pos0 >> 1) + d_r2;
                    } else {
                        cmp_len = gt_pos0 + t + 1;
                    }
                } else if (is_mtree) {
                    int5 ptc = {t, 0, 0, 0, 0};
                    const int raw_p = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
                    const int pt = (raw_p < 0) ? 0 : (raw_p + 1);
                    cmp_act = (ratio == 2) ? (pt >> 1) : pt;
                    const int bm = g2m_div_k_fold(t, 6);
                    const int mh = g2m_mtree_hdr(pos_buf, bm);
                    if (raw_p >= 0 && ((mh & 1) != 0)) {
                        const int kk = t - bm * 6;
                        cached_gt_act = 1;
                        cached_gt_N = (mh >> 1) & 0x7f;
                        cached_gt_nr2 = (mh >> 8) & 0xff;
                        cached_gt_p0 = g2m_mtree_pos0(pos_buf, bm);
                        const int vis = g2m_mtree_vis(pos_buf, bm, kk);
                        cached_gt_vis = (ratio == 2) ? ((vis >> 16) & 0xffff) : (vis & 0xffff);
                        if (ratio == 2) {
                            const int d_r2 = (g2m_mtree_par_r2(pos_buf, bm, kk) >> 24) & 0xff;
                            cmp_len = (cached_gt_p0 >> 1) + d_r2;
                        } else {
                            cmp_len = cached_gt_p0 + kk + 1;
                        }
                    } else {
                        cached_gt_act = 0;
                        cmp_len = cmp_act;
                    }
                } else if (is_tree && t >= 4) {
                    if (ratio == 1) {
                        cmp_len = pos0_raw + t + 1;
                        skip_lo = pos0_raw + 1;
                        skip_hi = pos0_raw + 4;
                    } else {
                        const int m = pos0_raw >> 1;
                        if ((pos0_raw & 1) == 0) {
                            cmp_len = m + 3;
                            skip_lo = m;
                            skip_hi = m + 2;
                        } else if (t == 4) {
                            cmp_len = m + 1;
                        } else {
                            cmp_len = m + 3;
                            skip_lo = m + 1;
                            skip_hi = m + 2;
                        }
                    }
                } else {
                    int5 ptc = {t, 0, 0, 0, 0};
                    const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + 1;
                    cmp_len = (ratio == 2) ? (pt >> 1) : pt;
                }
            }
            const int clen = is_pf ? ((ratio == 2) ? ((start_pos + t + 1) >> 1) : (start_pos + t + 1)) : cmp_len;
            const int clen_act = is_pf ? clen : cmp_act;
            int N_eff = clen;
            cached_gt_fold = 0;
            if (clen > 0 && pr_mode != 0) {
                int5 cc = {0, t, 0, 0, 0};
                const int nb_raw = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
                if (nb_raw < 0 && pr_allow_unpruned) {
                    const int nb_u = (clen + 7) >> 3;
                    const int nb = (nb_u > 2048) ? 2048 : nb_u;
                    N_eff = (clen > 16384) ? 16384 : clen;
                    cached_nb = nb;
                    if (cached_gt_act) {
                        cached_tb0 = (nb >= 3) ? (nb - 3) : -1;
                        cached_tb1 = (nb >= 2) ? (nb - 2) : -1;
                        cached_tb2 = (nb >= 1) ? (nb - 1) : -1;
                    }
                } else {
                    const int clen_p = (cached_gt_act && ratio == 1) ? clen_act : clen;
                    N_eff = (nb_raw > 0) ? (((nb_raw - 1) << 3) + (((clen_p - 1) & 7) + 1)) : 0;
                    cached_nb = nb_raw;
                    if (cached_gt_act && nb_raw > 0) {
                        if (ratio == 1) {
                            cached_gt_fold = 1;
                        } else {
                            cc[0] = 1; cached_tb0 = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
                            cc[0] = 2; cached_tb1 = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
                            cc[0] = 3; cached_tb2 = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
                        }
                    }
                }
            }
            cached_N_eff = N_eff;
            cached_skip_lo = skip_lo;
            cached_skip_hi = skip_hi;
            if (N_eff > 0) {
#pragma loop_unroll(8)
                for (int h = 0; h < 32; ++h) {
                    int5 wc = {h, t, 0, 0, 0};
                    iw_loc[h] = s_f32_ld_g((__global__ float*)gen_addr(wc, iw_eff));
                }
            }
        }

        const int N_eff = cached_N_eff;
        const int j0 = eff_k_base + (v << 7);
        if (j0 < N_eff) {
            const int dv = v << 7;
            float64 ae0 = (float64)0.0f, ao0 = (float64)0.0f;
            float64 ae1 = (float64)0.0f, ao1 = (float64)0.0f;
            float64 ae2 = (float64)0.0f, ao2 = (float64)0.0f;
            float64 ae3 = (float64)0.0f, ao3 = (float64)0.0f;
            const bfloat128 z_bf = (bfloat128)0;
#pragma loop_unroll(2)
            for (int h = 0; h < 32; h += 4) {
                int5 dc0 = {dv, h + 0, wt, 0, 0};
                int5 dc1 = {dv, h + 1, wt, 0, 0};
                int5 dc2 = {dv, h + 2, wt, 0, 0};
                int5 dc3 = {dv, h + 3, wt, 0, 0};
                const bfloat128 r0 = v_bf16_ld_tnsr_b(dc0, dots_bf16, SW_L0CS);
                const bfloat128 r1 = v_bf16_ld_tnsr_b(dc1, dots_bf16, SW_L0CS);
                const bfloat128 r2 = v_bf16_ld_tnsr_b(dc2, dots_bf16, SW_L0CS);
                const bfloat128 r3 = v_bf16_ld_tnsr_b(dc3, dots_bf16, SW_L0CS);
                const bfloat128 b0 = v_bf16_max_b(r0, z_bf);
                const bfloat128 b1 = v_bf16_max_b(r1, z_bf);
                const bfloat128 b2 = v_bf16_max_b(r2, z_bf);
                const bfloat128 b3 = v_bf16_max_b(r3, z_bf);
                const float64_pair_t p0 = v_convert_bf16_to_f32_all_b(b0);
                const float64_pair_t p1 = v_convert_bf16_to_f32_all_b(b1);
                const float64_pair_t p2 = v_convert_bf16_to_f32_all_b(b2);
                const float64_pair_t p3 = v_convert_bf16_to_f32_all_b(b3);
                const float w0 = iw_loc[h + 0];
                const float w1 = iw_loc[h + 1];
                const float w2 = iw_loc[h + 2];
                const float w3 = iw_loc[h + 3];
                ae0 = v_f32_mac_b(p0.v1, w0, ae0);
                ao0 = v_f32_mac_b(p0.v2, w0, ao0);
                ae1 = v_f32_mac_b(p1.v1, w1, ae1);
                ao1 = v_f32_mac_b(p1.v2, w1, ao1);
                ae2 = v_f32_mac_b(p2.v1, w2, ae2);
                ao2 = v_f32_mac_b(p2.v2, w2, ao2);
                ae3 = v_f32_mac_b(p3.v1, w3, ae3);
                ao3 = v_f32_mac_b(p3.v2, w3, ao3);
            }
            const float64 acc_e = (ae0 + ae1) + (ae2 + ae3);
            const float64 acc_o = (ao0 + ao1) + (ao2 + ao3);
            const float64_pair_t nat = g2m_eo_to_nat(acc_e, acc_o);

            const int j_seg = j0 & 65535;
            const int ksc_row = ksc_is_2d ? t_loc : 0;
            int5 ksc = {ksc_is_2d ? j0 : j_seg, ksc_row, 0, 0, 0};
            const float64 ks_lo = v_f32_ld_tnsr_b(ksc, k_scale, SW_L0CS);
            ksc[0] = (ksc_is_2d ? j0 : j_seg) + 64;
            const float64 ks_hi = v_f32_ld_tnsr_b(ksc, k_scale, SW_L0CS);

            const int64 jv_lo = lane_id + j0;
            const int64 jv_hi = lane_id + (j0 + 64);
            float64 s_lo = v_f32_sel_less_i32_b(jv_lo, N_eff, nat.v1 * ks_lo, (float64)(-1.0e30f));
            float64 s_hi = v_f32_sel_less_i32_b(jv_hi, N_eff, nat.v2 * ks_hi, (float64)(-1.0e30f));

            if (cached_gt_act) {
                const int gt_base = (ratio == 2) ? (cached_gt_p0 >> 1) : cached_gt_p0;
                const int gt_n = (ratio == 2) ? cached_gt_nr2 : cached_gt_N;
                if (pr_mode == 0) {
                    s_lo = g2m_mask_gen_tree_scores(s_lo, jv_lo, gt_base, gt_n, cached_gt_vis);
                    s_hi = g2m_mask_gen_tree_scores(s_hi, jv_hi, gt_base, gt_n, cached_gt_vis);
                } else if (!cached_gt_fold) {
                    const int tail_start = (cached_nb >= 3) ? ((cached_nb - 3) << 3) : 0;
                    if (j0 + 128 > tail_start) {
                        const int tbs[3] = {cached_tb0, cached_tb1, cached_tb2};
                        for (int tk = 0; tk < 3; ++tk) {
                            const int bi = cached_nb - 3 + tk;
                            const int bid = tbs[tk];
                            if (bi < 0 || bid < 0) continue;
                            const int p0 = bi << 3;
                            const int64 phys_lo = (bid << 3) + (jv_lo - p0);
                            const bool64 in_lo = v_i32_cmp_geq_b(jv_lo, p0) & v_i32_cmp_less_b(jv_lo, p0 + 8);
                            s_lo = v_f32_mov_vb(g2m_mask_gen_tree_scores(s_lo, phys_lo, gt_base, gt_n, cached_gt_vis), 0, s_lo, in_lo, 0);
                            const int64 phys_hi = (bid << 3) + (jv_hi - p0);
                            const bool64 in_hi = v_i32_cmp_geq_b(jv_hi, p0) & v_i32_cmp_less_b(jv_hi, p0 + 8);
                            s_hi = v_f32_mov_vb(g2m_mask_gen_tree_scores(s_hi, phys_hi, gt_base, gt_n, cached_gt_vis), 0, s_hi, in_hi, 0);
                        }
                    }
                }
            } else if (cached_skip_hi > cached_skip_lo) {
                const bool64 sk_lo = v_i32_cmp_geq_b(jv_lo, cached_skip_lo) & v_i32_cmp_less_b(jv_lo, cached_skip_hi);
                const bool64 sk_hi = v_i32_cmp_geq_b(jv_hi, cached_skip_lo) & v_i32_cmp_less_b(jv_hi, cached_skip_hi);
                s_lo = v_f32_mov_vb((float64)(-1.0e30f), 0, s_lo, sk_lo, 0);
                s_hi = v_f32_mov_vb((float64)(-1.0e30f), 0, s_hi, sk_hi, 0);
            }

            const int j_loc = wrap_64k ? j_seg : j0;
            int5 sc = {j_loc, t, 0, 0, 0};
            v_f32_st_tnsr(sc, scores, s_lo);
            sc[0] = j_loc + 64;
            v_f32_st_tnsr(sc, scores, s_hi);
        }

        if (++v == nv) {
            v = 0;
            ++wt;
        }
    }
}
