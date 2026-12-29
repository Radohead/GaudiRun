// DSV4.1f W7.5 Route 1C: Direct FP8_143 MME Indexer 128-Wide BF16->F32 ReLU*iw_eff*k_scale Reduction.
// Supports persistent 132 B/row idx_k (128 B FP8_143 + 4 B F32 per-key k_scale), paged idx_pt
// fail-closed (pg_b < 0 -> -1.0e30f), SpecTree/multi-tree/legacy-tree visibility masking
// (is_gen_tree, is_mtree, is_tree for ratio=1 and ratio=2), and optional F32 bmax128 tail emission (flags & 0x200).
// Table-free (0 LOOKUP, 0 CALC_FP_SPECIAL), 0 st_g, 0 VLM spills.
//
// Tensors (TPC dim 0 fastest):
//   0: dots_bf16 bf16 [TILE_N, 32, TW]       (SRAM output of FP8_143 MME iq_f8 @ ik_f8^T -> BF16)
//   1: iw_eff    f32  [32, T_full]           (HBM: iw * q_scale)
//   2: pos_buf   i32  [1 or T_full]          (HBM; < 0 => inactive token skipped)
//   3: scores    f32  [stride, T_full]       (HBM; optional +8256 bmax128 tail when flags & 0x200)
//   4: k_scale   f32  [ksc_cap]              (HBM: persistent per-key F32 scale, or 64K ring slice)
//   5: idx_pt    i32  [129, N_phys]          (HBM page table; dims {1,1} => linear unpaged)
// Index space: [(TILE_N / 128) * TW].
// Params:
//   slot_tok: (slot_b << 16) | (t_base & 0xffff)
//   k_base:   starting compressed key index (multiple of 8192 in paged mode)
//   ratio:    1 or 2
//   flags:    bit 0 = is_prefill, bit 8 (0x100) = stream_seg (64K ring wrap),
//             bit 9 (0x200) = emit_bmax128 into scores[stride - 8256 + (j >> 7), t],
//             bits[16..23] = t_off.
#include "g2m_math_gaudi2.h"

__local__ float iw_loc[32];

void main(tensor dots_bf16, tensor iw_eff, tensor pos_buf, tensor scores, tensor k_scale, tensor idx_pt,
          int slot_tok, int k_base, int ratio, int flags)
{
    if (k_base < 0) return;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int tile_n = get_dim_size(dots_bf16, 0);
    const int tw_dim = get_dim_size(dots_bf16, 2);
    const int nv_shift = (tile_n == 8192) ? 6 : ((tile_n == 4096) ? 5 : ((tile_n == 2048) ? 4 : 3));
    const int nv = 1 << nv_shift;
    const int nv_mask = nv - 1;
    const int T_full = get_dim_size(iw_eff, 1);
    const int scores_dim0 = get_dim_size(scores, 0);
    const int ksc_dim0 = get_dim_size(k_scale, 0);

    const int slot_b = (slot_tok >> 16) & 0xffff;
    const int t_base = slot_tok & 0xffff;
    const int is_pf = flags & 0xff;
    const int stream_seg = ((flags & 0x100) != 0);
    const int emit_bmax128 = ((flags & 0x200) != 0) && !stream_seg && (scores_dim0 > 8256);
    const int bmax128_off = scores_dim0 - 8256;
    const int t_off = (flags >> 16) & 0xff;
    const int wrap_64k = stream_seg || (scores_dim0 == 65536);
    const int wrap_ksc = (ksc_dim0 == 65536);
    const int wrap_8k = (ksc_dim0 == 8192);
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

    int wt = start[0] >> nv_shift;
    int v = start[0] & nv_mask;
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
                        else {
                            const int pt = raw_p + 1;
                            cmp_len = (ratio == 2) ? (pt >> 1) : pt;
                        }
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
                    if (raw_p < 0) cmp_len = 0;
                    else {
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
#pragma loop_unroll(4)
                for (int h = 0; h < 32; ++h) {
                    int5 wc = {h, t, 0, 0, 0};
                    iw_loc[h] = s_f32_ld_g((__global__ float*)gen_addr(wc, iw_eff));
                }
            }
        }

        const int N_eff = cached_N_eff;
        const int j0 = k_base + (v << 7);
        if (j0 < N_eff) {
            float64 s_lo, s_hi;
            if (!page_mapped) {
                s_lo = (float64)(-1.0e30f);
                s_hi = (float64)(-1.0e30f);
            } else {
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
                    const bfloat128 b0 = v_bf16_max_b(v_bf16_ld_tnsr_b(dc0, dots_bf16, SW_L0CS), z_bf);
                    const bfloat128 b1 = v_bf16_max_b(v_bf16_ld_tnsr_b(dc1, dots_bf16, SW_L0CS), z_bf);
                    const bfloat128 b2 = v_bf16_max_b(v_bf16_ld_tnsr_b(dc2, dots_bf16, SW_L0CS), z_bf);
                    const bfloat128 b3 = v_bf16_max_b(v_bf16_ld_tnsr_b(dc3, dots_bf16, SW_L0CS), z_bf);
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

                const int j_ksc = wrap_8k ? (j0 & 8191) : (wrap_ksc ? (j0 & 65535) : j0);
                int5 ksc = {j_ksc, 0, 0, 0, 0};
                const float64 ks_lo = v_f32_ld_tnsr_b(ksc, k_scale, SW_L0CS);
                ksc[0] = j_ksc + 64;
                const float64 ks_hi = v_f32_ld_tnsr_b(ksc, k_scale, SW_L0CS);

                const int64 j_lo = lane_id + j0;
                const int64 j_hi = lane_id + (j0 + 64);
                s_lo = v_f32_sel_less_i32_b(j_lo, N_eff, nat.v1 * ks_lo, (float64)(-1.0e30f));
                s_hi = v_f32_sel_less_i32_b(j_hi, N_eff, nat.v2 * ks_hi, (float64)(-1.0e30f));
                if (cached_gt_act) {
                    const int gt_base = (ratio == 2) ? (cached_gt_p0 >> 1) : cached_gt_p0;
                    const int gt_n = (ratio == 2) ? cached_gt_nr2 : cached_gt_N;
                    s_lo = g2m_mask_gen_tree_scores(s_lo, j_lo, gt_base, gt_n, cached_gt_vis);
                    s_hi = g2m_mask_gen_tree_scores(s_hi, j_hi, gt_base, gt_n, cached_gt_vis);
                } else if (cached_skip_hi > cached_skip_lo) {
                    const bool64 sk_lo = v_i32_cmp_geq_b(j_lo, cached_skip_lo) & v_i32_cmp_less_b(j_lo, cached_skip_hi);
                    const bool64 sk_hi = v_i32_cmp_geq_b(j_hi, cached_skip_lo) & v_i32_cmp_less_b(j_hi, cached_skip_hi);
                    s_lo = v_f32_mov_vb((float64)(-1.0e30f), 0, s_lo, sk_lo, 0);
                    s_hi = v_f32_mov_vb((float64)(-1.0e30f), 0, s_hi, sk_hi, 0);
                }
            }

            const int j_loc = wrap_64k ? (j0 & 65535) : j0;
            int5 sc = {j_loc, t, 0, 0, 0};
            v_f32_st_tnsr(sc, scores, s_lo);
            sc[0] = j_loc + 64;
            v_f32_st_tnsr(sc, scores, s_hi);

            if (emit_bmax128) {
                const float64 mx128 = g2m_max64(v_f32_max_b(s_lo, s_hi));
                int5 bc = {bmax128_off + (j0 >> 7), t, 0, 0, 0};
                v_f32_st_tnsr_partial(bc, scores, mx128, 0, 0);
            }
        }

        if (++v == nv) {
            v = 0;
            ++wt;
        }
    }
}
