// DSV4.1f Direct MME Indexer ReLU*iw Head Reduction (24-TPC, 4-way FMA unrolled, SRAM dots_f32 -> HBM idx_scores).
// Exact F32 equivalence to dsv41_indexer_score:
//   scores[k_base + j, t_base + wt] = sum_{h=0..31} max(0, dots_f32[j, h, wt]) * iw[h, t_base + wt]
//
// Tensors (TPC dim 0 fastest):
//   dots_f32  f32 [TILE_N, 32, TW]      (SRAM output of Direct MME iq_wave @ ik_tile^T)
//   iw        f32 [32, T_full]          (HBM)
//   pos_buf   i32 [1 or T_full]         (HBM)
//   cand_cnt  i32 [64, T_full]          (HBM; used only when is_pruned != 0)
//   scores    f32 [max_cmp_pad, T_full] (HBM)
// Index space: [(TILE_N / 64) * TW].
// Params: t_base, k_base, ratio (2 or 1), is_prefill (0 or 1), is_pruned (0 or 1 or 2).
#include "g2m_math_gaudi2.h"

__local__ float iw_loc[32];

void main(tensor dots_f32, tensor iw, tensor pos_buf, tensor cand_cnt, tensor scores,
          int t_base, int k_base, int ratio, int is_prefill, int is_pruned)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int tile_n = get_dim_size(dots_f32, 0);
    const int nv = tile_n >> 6;
    const int T_full = get_dim_size(iw, 1);
    const int scores_dim0 = get_dim_size(scores, 0);

    const int is_pf = is_prefill & 0xff;
    const int t_off = is_prefill >> 8;
    const int pr_mode = is_pruned & 0xff;
    const int pr_allow_unpruned = (is_pruned & 0x100) != 0;
    const int stream_wrap = (pr_mode == 0) && ((is_pruned & 0x800) != 0);
    const int wrap_64k = stream_wrap || (scores_dim0 == 65536);
    const int emit_bmax128 = (pr_mode == 0) && ((is_pruned & 0x200) != 0) && !wrap_64k && (scores_dim0 > 8256);
    // Keep pair_128 locked to build-time red_grid = 64*K (G2-BUG-58) even when stream_wrap=1 (0x400|0x800)!
    const int pair_128 = (pr_mode == 0) && ((is_pruned & 0x600) != 0) && (scores_dim0 != 65536) && (scores_dim0 > 8256);
    const int bmax128_off_raw = (((unsigned int)is_pruned) >> 16) << 6;
    const int bmax128_off = (bmax128_off_raw > 0) ? bmax128_off_raw : (scores_dim0 - 8256);
    const int eff_nv = pair_128 ? (nv >> 1) : nv;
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

    int wt = start[0] / eff_nv;
    int v = start[0] - wt * eff_nv;
    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int t = (pr_mode == 2) ? (t_off + t_base + (wt >> 1)) : (t_off + t_base + wt);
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
                    // C1 verify straddling 16384: L20 left token t unpruned -> pack_cand_k unpacked identity [0..nb-1]!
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
                            cached_gt_fold = 1;  // pack_cand_k already folded logical [gt_pos0..clen_act) -> all N_eff valid!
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
                for (int h = 0; h < 32; ++h) {
                    int5 wc = {h, t, 0, 0, 0};
                    iw_loc[h] = s_f32_ld_g((__global__ float*)gen_addr(wc, iw));
                }
            }
        }

        const int N_eff = cached_N_eff;
        const int n_pair = pair_128 ? 2 : 1;
        const int v_base = pair_128 ? (v << 1) : v;
        float64 sb_mx = (float64)(-1.0e30f);
        for (int ph = 0; ph < n_pair; ++ph) {
            const int vv = v_base + ph;
            const int j0 = eff_k_base + (vv << 6);
            if (j0 < N_eff) {
                const int dv = vv << 6;
                float64 acc0 = (float64)0.0f;
                float64 acc1 = (float64)0.0f;
                float64 acc2 = (float64)0.0f;
                float64 acc3 = (float64)0.0f;
#pragma loop_unroll(1)
                for (int h = 0; h < 32; h += 4) {
                    int5 dc0 = {dv, h + 0, wt, 0, 0};
                    int5 dc1 = {dv, h + 1, wt, 0, 0};
                    int5 dc2 = {dv, h + 2, wt, 0, 0};
                    int5 dc3 = {dv, h + 3, wt, 0, 0};
                    const float64 d0 = v_f32_ld_tnsr_b(dc0, dots_f32, SW_L0CS);
                    const float64 d1 = v_f32_ld_tnsr_b(dc1, dots_f32, SW_L0CS);
                    const float64 d2 = v_f32_ld_tnsr_b(dc2, dots_f32, SW_L0CS);
                    const float64 d3 = v_f32_ld_tnsr_b(dc3, dots_f32, SW_L0CS);
                    acc0 = v_f32_mac_b(v_f32_max_b(d0, 0.0f), iw_loc[h + 0], acc0);
                    acc1 = v_f32_mac_b(v_f32_max_b(d1, 0.0f), iw_loc[h + 1], acc1);
                    acc2 = v_f32_mac_b(v_f32_max_b(d2, 0.0f), iw_loc[h + 2], acc2);
                    acc3 = v_f32_mac_b(v_f32_max_b(d3, 0.0f), iw_loc[h + 3], acc3);
                }
                float64 acc = (acc0 + acc1) + (acc2 + acc3);
                const int64 j_v = lane_id + j0;
                acc = v_f32_sel_less_i32_b(j_v, N_eff, acc, (float64)(-1.0e30f));
                if (cached_gt_act) {
                    const int gt_base = (ratio == 2) ? (cached_gt_p0 >> 1) : cached_gt_p0;
                    const int gt_n = (ratio == 2) ? cached_gt_nr2 : cached_gt_N;
                    if (pr_mode == 0) {
                        acc = g2m_mask_gen_tree_scores(acc, j_v, gt_base, gt_n, cached_gt_vis);
                    } else if (!cached_gt_fold) {
                        const int tail_start = (cached_nb >= 3) ? ((cached_nb - 3) << 3) : 0;
                        if (j0 + 64 > tail_start) {
                            const int tbs[3] = {cached_tb0, cached_tb1, cached_tb2};
                            for (int tk = 0; tk < 3; ++tk) {
                                const int bi = cached_nb - 3 + tk;
                                const int bid = tbs[tk];
                                if (bi < 0 || bid < 0) continue;
                                const int p0 = bi << 3;
                                const int64 phys_j = (bid << 3) + (j_v - p0);
                                const bool64 in_blk = v_i32_cmp_geq_b(j_v, p0) & v_i32_cmp_less_b(j_v, p0 + 8);
                                const float64 masked_blk = g2m_mask_gen_tree_scores(acc, phys_j, gt_base, gt_n, cached_gt_vis);
                                acc = v_f32_mov_vb(masked_blk, 0, acc, in_blk, 0);
                            }
                        }
                    }
                } else if (cached_skip_hi > cached_skip_lo) {
                    const bool64 sk = v_i32_cmp_geq_b(j_v, cached_skip_lo) & v_i32_cmp_less_b(j_v, cached_skip_hi);
                    acc = v_f32_mov_vb((float64)(-1.0e30f), 0, acc, sk, 0);
                }
                if (emit_bmax128) sb_mx = v_f32_max_b(sb_mx, acc);

                const int j_loc = wrap_64k ? (j0 & 65535) : j0;
                int5 sc = {j_loc, t, 0, 0, 0};
                v_f32_st_tnsr(sc, scores, acc);
            }
        }
        if (emit_bmax128) {
            const int j_pair = eff_k_base + (v_base << 6);
            if (j_pair < N_eff) {
                const float64 mx128 = g2m_max64(sb_mx);
                int5 bc = {bmax128_off + (j_pair >> 7), t, 0, 0, 0};
                v_f32_st_tnsr_partial(bc, scores, mx128, 0, 0);
            }
        }

        if (++v == eff_nv) {
            v = 0;
            ++wt;
        }
    }
}
