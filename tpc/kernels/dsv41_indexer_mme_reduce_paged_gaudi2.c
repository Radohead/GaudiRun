// DSV4.1f Direct MME Indexer Paged Fail-Closed ReLU*iw Head Reduction (24-TPC, 4-way FMA unrolled).
// Phase 4B W2 (#3): Stage 3 of multi-slot B>=2 SRAM-direct Direct MME Indexer.
//   - P0 C-7 Fail-Closed: single scalar page-table lookup pg_b = idx_pt[k_base >> 13, slot_b] at entry;
//     when pg_b < 0, emits -1.0e30f directly to scores without loading dots_f32 or iw (eliminates
//     s_k=0 -> score=0.0f Fail-Open TopK pollution!).
//   - 100% 24-TPC utilization: grid = {128 * TW} (256/384/768 for K=2/3/6), power-of-2 shift (0 udiv_4step!).
//   - Supports multi-slot pos_buf (skips inactive pos < 0), is_tree, stream_seg (65536 ring window),
//     and unpaged linear mode (idx_pt dims == {1, 1}).
//   - Zero VLM spills (0 st_l_v, 0 ld_l_v), zero udiv_4step, zero st_g.
//
// Tensors (TPC dim 0 fastest):
//   dots_f32  f32 [TILE_N, 32, TW]      (SRAM output of Direct MME d_idx_dot_t{6,3,2}_8192)
//   iw        f32 [32, T_full]          (HBM)
//   pos_buf   i32 [1 or T_full]         (HBM; < 0 => inactive token skipped)
//   scores    f32 [stride, T_full]      (HBM; stride == 65536 or flags&0x100 => 64K ring wrap)
//   idx_pt    i32 [129, N_phys]         (HBM page table; dims {1,1} => unpaged linear, never dereferenced)
// Index space: [(TILE_N / 64) * TW].
// Params:
//   slot_tok: (slot_b << 16) | (t_base & 0xffff)
//   k_base:   starting compressed key index (multiple of 8192 in paged mode)
//   ratio:    1 or 2
//   flags:    bit 0 = is_prefill (0/1), bit 8 (0x100) = stream_seg (64K ring window),
//             bit 9 (0x200) = emit_bmax128 (W7.5 Route 3B: writes 128-key super-block maxes to the
//             8256-float scores tail [scores_dim0-8256 .. scores_dim0-1] when !stream_seg && scores_dim0>8256),
//             bits[16..23] = t_off
#include "g2m_math_gaudi2.h"

__local__ float iw_loc[32];

void main(tensor dots_f32, tensor iw, tensor pos_buf, tensor scores, tensor idx_pt,
          int slot_tok, int k_base, int ratio, int flags)
{
    if (k_base < 0) return;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int tile_n = get_dim_size(dots_f32, 0);
    const int tw_dim = get_dim_size(dots_f32, 2);
    const int scores_dim0 = get_dim_size(scores, 0);
    const int nv_shift = (tile_n == 8192) ? 7 : ((tile_n == 4096) ? 6 : ((tile_n == 2048) ? 5 : 4));
    const int stream_seg = ((flags & 0x100) != 0);
    // W7.5 Route 3B + Wave 1.5 G2-BUG-58: bit 9 (0x200) pairs 128 keys/item AND writes the 8256-float bmax128 tail;
    // bit 10 (0x400) keeps identical 128-key pairing (preserving build-time red_grid=64*k_ver) while skipping tail writes on L2/L8/L14.
    const int emit_bmax128 = ((flags & 0x200) != 0) && !stream_seg && (scores_dim0 > 8256);
    const int pair_128 = ((flags & 0x600) != 0) && !stream_seg && (scores_dim0 > 8256);
    const int bmax128_off = scores_dim0 - 8256;
    const int eff_nv_shift = pair_128 ? (nv_shift - 1) : nv_shift;
    const int eff_nv = 1 << eff_nv_shift;
    const int eff_nv_mask = eff_nv - 1;
    const int T_full = get_dim_size(iw, 1);

    const int slot_b = (slot_tok >> 16) & 0xffff;
    const int t_base = slot_tok & 0xffff;
    const int is_pf = flags & 0xff;
    const int t_off = (flags >> 16) & 0xff;
    const int wrap_64k = stream_seg || (scores_dim0 == 65536);
    const int k_seg_end = (k_base & ~65535) + 65536;

    const int pt_pages = get_dim_size(idx_pt, 0);
    const int use_pt = (pt_pages > 1);
    int page_mapped = 1;
    if (use_pt) {
        const int pg_idx = k_base >> 13;
        if (pg_idx >= pt_pages) {
            page_mapped = 0;
        } else {
            int5 ptc = {pg_idx, slot_b, 0, 0, 0};
            const int pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
            page_mapped = (pg_b >= 0);
        }
    }

    const int multi = (!is_pf) && (get_dim_size(pos_buf, 0) > 1);
    int5 pc = {0, 0, 0, 0, 0};
    const int pos0_raw = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    const int start_pos = multi ? 0 : pos0_raw;
    const int end_pos = start_pos + T_full;
    const int cmp_len_base = (ratio == 2) ? (end_pos >> 1) : end_pos;
    const int is_gen_tree = (multi && t_base == 0 && t_off == 0 && g2m_pos_is_gen_tree(pos_buf)) ? 1 : 0;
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
    if (!is_gen_tree && !is_mtree && multi && T_full == 6 && tw_dim == 6 && t_base == 0 && t_off == 0 && pos0_raw >= 0) {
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

    int wt = start[0] >> eff_nv_shift;
    int v = start[0] & eff_nv_mask;
    for (int idx = start[0]; idx < end[0]; ++idx) {
        const int t = t_off + t_base + wt;

        if (t != cached_t) {
            cached_t = t;
            int cmp_len = cmp_len_base;
            int skip_lo = 0, skip_hi = 0;
            if (t >= T_full) {
                cmp_len = 0;
            } else if (multi) {
                if (is_gen_tree) {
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
                    const int bm = g2m_div_k_fold(t, 6);
                    const int mh = g2m_mtree_hdr(pos_buf, bm);
                    if ((mh & 1) != 0) {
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
                        int5 ptc = {t, 0, 0, 0, 0};
                        const int raw_p = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
                        if (raw_p < 0) cmp_len = 0;
                        else { const int pt = raw_p + 1; cmp_len = (ratio == 2) ? (pt >> 1) : pt; }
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
                    const int raw_p = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
                    if (raw_p < 0) {
                        cmp_len = 0;
                    } else {
                        const int pt = raw_p + 1;
                        cmp_len = (ratio == 2) ? (pt >> 1) : pt;
                    }
                }
            }
            int N_eff = (t >= T_full)
                            ? 0
                            : (is_pf ? ((ratio == 2) ? ((start_pos + t + 1) >> 1) : (start_pos + t + 1)) : cmp_len);
            if (stream_seg && N_eff > k_seg_end) N_eff = k_seg_end;
            cached_N_eff = N_eff;
            cached_skip_lo = skip_lo;
            cached_skip_hi = skip_hi;
            if (N_eff > k_base && page_mapped) {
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
        const int j0 = k_base + (vv << 6);
        if (j0 < N_eff) {
            float64 acc;
            if (!page_mapped) {
                // P0 C-7 Fail-Closed: unmapped page (pg_b < 0) always writes -1.0e30f directly.
                acc = (float64)(-1.0e30f);
            } else {
                const int dv = vv << 6;
                float64 acc0 = (float64)0.0f;
                float64 acc1 = (float64)0.0f;
                float64 acc2 = (float64)0.0f;
                float64 acc3 = (float64)0.0f;
                int5 dc0 = {dv, 0, wt, 0, 0};
                int5 dc1 = {dv, 1, wt, 0, 0};
                int5 dc2 = {dv, 2, wt, 0, 0};
                int5 dc3 = {dv, 3, wt, 0, 0};
                float64 a0 = v_f32_ld_tnsr_b(dc0, dots_f32, SW_L0CS);
                float64 a1 = v_f32_ld_tnsr_b(dc1, dots_f32, SW_L0CS);
                float64 a2 = v_f32_ld_tnsr_b(dc2, dots_f32, SW_L0CS);
                float64 a3 = v_f32_ld_tnsr_b(dc3, dots_f32, SW_L0CS);
#pragma loop_unroll(1)
                for (int h = 0; h < 24; h += 8) {
                    dc0[1] = h + 4; dc1[1] = h + 5; dc2[1] = h + 6; dc3[1] = h + 7;
                    const float64 b0 = v_f32_ld_tnsr_b(dc0, dots_f32, SW_L0CS);
                    const float64 b1 = v_f32_ld_tnsr_b(dc1, dots_f32, SW_L0CS);
                    const float64 b2 = v_f32_ld_tnsr_b(dc2, dots_f32, SW_L0CS);
                    const float64 b3 = v_f32_ld_tnsr_b(dc3, dots_f32, SW_L0CS);
                    acc0 = v_f32_mac_b(v_f32_max_b(a0, 0.0f), iw_loc[h + 0], acc0);
                    acc1 = v_f32_mac_b(v_f32_max_b(a1, 0.0f), iw_loc[h + 1], acc1);
                    acc2 = v_f32_mac_b(v_f32_max_b(a2, 0.0f), iw_loc[h + 2], acc2);
                    acc3 = v_f32_mac_b(v_f32_max_b(a3, 0.0f), iw_loc[h + 3], acc3);
                    dc0[1] = h + 8; dc1[1] = h + 9; dc2[1] = h + 10; dc3[1] = h + 11;
                    a0 = v_f32_ld_tnsr_b(dc0, dots_f32, SW_L0CS);
                    a1 = v_f32_ld_tnsr_b(dc1, dots_f32, SW_L0CS);
                    a2 = v_f32_ld_tnsr_b(dc2, dots_f32, SW_L0CS);
                    a3 = v_f32_ld_tnsr_b(dc3, dots_f32, SW_L0CS);
                    acc0 = v_f32_mac_b(v_f32_max_b(b0, 0.0f), iw_loc[h + 4], acc0);
                    acc1 = v_f32_mac_b(v_f32_max_b(b1, 0.0f), iw_loc[h + 5], acc1);
                    acc2 = v_f32_mac_b(v_f32_max_b(b2, 0.0f), iw_loc[h + 6], acc2);
                    acc3 = v_f32_mac_b(v_f32_max_b(b3, 0.0f), iw_loc[h + 7], acc3);
                }
                dc0[1] = 28; dc1[1] = 29; dc2[1] = 30; dc3[1] = 31;
                const float64 b0 = v_f32_ld_tnsr_b(dc0, dots_f32, SW_L0CS);
                const float64 b1 = v_f32_ld_tnsr_b(dc1, dots_f32, SW_L0CS);
                const float64 b2 = v_f32_ld_tnsr_b(dc2, dots_f32, SW_L0CS);
                const float64 b3 = v_f32_ld_tnsr_b(dc3, dots_f32, SW_L0CS);
                acc0 = v_f32_mac_b(v_f32_max_b(a0, 0.0f), iw_loc[24], acc0);
                acc1 = v_f32_mac_b(v_f32_max_b(a1, 0.0f), iw_loc[25], acc1);
                acc2 = v_f32_mac_b(v_f32_max_b(a2, 0.0f), iw_loc[26], acc2);
                acc3 = v_f32_mac_b(v_f32_max_b(a3, 0.0f), iw_loc[27], acc3);
                acc0 = v_f32_mac_b(v_f32_max_b(b0, 0.0f), iw_loc[28], acc0);
                acc1 = v_f32_mac_b(v_f32_max_b(b1, 0.0f), iw_loc[29], acc1);
                acc2 = v_f32_mac_b(v_f32_max_b(b2, 0.0f), iw_loc[30], acc2);
                acc3 = v_f32_mac_b(v_f32_max_b(b3, 0.0f), iw_loc[31], acc3);
                acc = (acc0 + acc1) + (acc2 + acc3);
                const int64 j_v = lane_id + j0;
                acc = v_f32_sel_less_i32_b(j_v, N_eff, acc, (float64)(-1.0e30f));
                if (cached_gt_act) {
                    const int gt_base = (ratio == 2) ? (cached_gt_p0 >> 1) : cached_gt_p0;
                    const int gt_n = (ratio == 2) ? cached_gt_nr2 : cached_gt_N;
                    acc = g2m_mask_gen_tree_scores(acc, j_v, gt_base, gt_n, cached_gt_vis);
                } else if (cached_skip_hi > cached_skip_lo) {
                    const bool64 sk = v_i32_cmp_geq_b(j_v, cached_skip_lo) & v_i32_cmp_less_b(j_v, cached_skip_hi);
                    acc = v_f32_mov_vb((float64)(-1.0e30f), 0, acc, sk, 0);
                }
            }

            if (emit_bmax128) sb_mx = v_f32_max_b(sb_mx, acc);
            const int j_loc = wrap_64k ? (j0 & 65535) : j0;
            int5 sc = {j_loc, t, 0, 0, 0};
            v_f32_st_tnsr(sc, scores, acc);
        }
        }
        if (emit_bmax128) {
            const int j_pair = k_base + (v_base << 6);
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
