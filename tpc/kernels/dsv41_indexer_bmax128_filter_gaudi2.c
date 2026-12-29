// DSV4.1f CSA2 Indexer W7.5 Route 3B: Standalone F32 bmax128 Pigeonhole Filter (24-TPC, 0 VLM spills).
// Runs before dsv41_indexer_topk_p1_gaudi2(phase=0) across a kernel SOB (avoids G2-BUG-14 / Pitfall #23.1
// same-kernel st_tnsr -> ld_g hazard) and keeps topk_p1 well within its I-cache & spill ratchets.
//
// Reads F32 super-block maxes from scores[scores_dim0 - 8256 .. scores_dim0 - 1, t] via full-vector
// v_f32_ld_tnsr_b (0 scalar s_f32_ld_g on bmax128), computes exact 16-bit ordered threshold tau_K
// (K = cand_topk_blocks=2048 when cm==1 with pinned last_sb; K = topk=512 when cm==0), and packs
// worker p's 1-bit super-block keep masks into tmp_cnt[48..63, p, t] (up to 4 tiles = 512 super-blocks).
//
// Tensors (TPC dim 0 fastest):
//   scores   f32 [max_cmp_pad + 8256, T]
//   pos_buf  i32 [1 or T]
//   tmp_cnt  i32 [64, 24, T]
// Index space: [24 * T].
// Params: ratio (2 or 1), is_prefill (0 or 1), cand_mode (0 or 1 in low byte), topk (512), cand_topk_blocks (2048).
#include "g2m_math_gaudi2.h"

#define BMAX128_MAX_T16 66  // <= 8,256 super-blocks -> <= 129 vecs -> <= 65 ushort128 tiles (16.9 KiB VLM)
__local__ ushort128 bm_k16[BMAX128_MAX_T16];

static inline uint64 bmax_ord_u16_min256(float64 raw) {
    const uint64 u = g2m_f32_to_ord_u16(raw);
    return v_u32_sel_geq_u32_b(u, 256u, u, 256u);
}

void main(tensor scores, tensor pos_buf, tensor tmp_cnt,
          int ratio, int is_prefill, int cand_mode, int topk, int cand_topk_blocks)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(tmp_cnt, 2);
    const int scores_dim0 = get_dim_size(scores, 0);
    if (scores_dim0 <= 8256) return;
    const int bmax128_off = scores_dim0 - 8256;

    const int cm = cand_mode & 0xff;
    const int multi = (!is_prefill) && (get_dim_size(pos_buf, 0) > 1);
    int5 pc = {0, 0, 0, 0, 0};
    const int pos0_raw = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    const int start_pos = multi ? 0 : pos0_raw;
    const int end_pos = start_pos + T;
    const int cmp_len_base = (ratio == 2) ? (end_pos >> 1) : end_pos;
    const int is_gen_tree = (multi && g2m_pos_is_gen_tree(pos_buf)) ? 1 : 0;
    const int is_mtree = (!is_gen_tree && multi && g2m_pos_is_multi_tree(pos_buf)) ? 1 : 0;
    int gt_pos0_c1 = pos0_raw;
    if (is_gen_tree) {
        int5 c18 = {18, 0, 0, 0, 0};
        gt_pos0_c1 = s_i32_ld_g((__global__ int*)gen_addr(c18, pos_buf));
    }
    int is_tree = 0;
    if (!is_gen_tree && !is_mtree && multi && T == 6) {
        int5 p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == pos0_raw + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == pos0_raw + 1);
    }

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_id = (int64)lanes_u;
    int cached_t = -1;
    int cached_clen = 0;
    int cached_clen_act = 0;
    int cached_gt_act = is_gen_tree;
    int cached_sb_t16 = -1;
    int cached_need_bmax = -1;
    ushort128 cached_thr16 = (ushort128)0;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / 24;
        const int p = pp - t * 24;

        int clen, clen_act, gt_act;
        if (t == cached_t) {
            clen = cached_clen;
            clen_act = cached_clen_act;
            gt_act = cached_gt_act;
        } else {
            int cmp_len = cmp_len_base;
            int cmp_act = cmp_len_base;
            gt_act = is_gen_tree;
            int gt_pos0 = gt_pos0_c1;
            if (multi) {
                int5 ptc = {t, 0, 0, 0, 0};
                const int raw_p = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
                const int pt = (raw_p < 0) ? 0 : (raw_p + 1);
                cmp_act = (ratio == 2) ? (pt >> 1) : pt;
                if (is_gen_tree) {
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
                    if (raw_p >= 0 && ((mh & 1) != 0)) {
                        gt_act = 1;
                        gt_pos0 = g2m_mtree_pos0(pos_buf, bm);
                        const int kk = t - bm * 6;
                        if (ratio == 2) {
                            const int d_r2 = (g2m_mtree_par_r2(pos_buf, bm, kk) >> 24) & 0xff;
                            cmp_len = (gt_pos0 >> 1) + d_r2;
                        } else {
                            cmp_len = gt_pos0 + kk + 1;
                        }
                    } else {
                        cmp_len = cmp_act;
                    }
                } else if (is_tree && t >= 4) {
                    if (ratio == 1) {
                        cmp_len = pos0_raw + t + 1;
                    } else {
                        const int m = pos0_raw >> 1;
                        cmp_len = (((pos0_raw & 1) == 1) && (t == 4)) ? (m + 1) : (m + 3);
                    }
                } else {
                    cmp_len = cmp_act;
                }
            }
            clen = is_prefill ? ((ratio == 2) ? ((start_pos + t + 1) >> 1) : (start_pos + t + 1)) : cmp_len;
            clen_act = is_prefill ? clen : cmp_act;
            cached_t = t;
            cached_clen = clen;
            cached_clen_act = clen_act;
            cached_gt_act = gt_act;
            cached_sb_t16 = -1;
        }

        if (clen <= 0 || clen > 1056768) continue;
        const int nvec = (clen + 63) >> 6;
        const int max_nv = (nvec + 23) / 24;
        if (((max_nv + 1) >> 1) <= 252 || max_nv > 768) continue;  // Only use_bm2 regime (774K..1.18M)
        const int v0 = (nvec * p) / 24;
        const int v1 = (nvec * (p + 1)) / 24;
        if (v1 <= v0) continue;

        int need_bmax = 0;
        if (cm == 1) {
            const int clen_blk = (gt_act && ratio == 1) ? clen_act : clen;
            const int num_blocks = (clen_blk > 0) ? ((clen_blk + 7) >> 3) : 0;
            if (num_blocks > cand_topk_blocks) need_bmax = 1;
        }
        const int num_sb = (clen + 127) >> 7;
        const int sb0 = v0 >> 1;
        const int sb1 = ((v1 - 1) >> 1) + 1;
        const int sb_hi_lim = (sb1 > num_sb) ? num_sb : sb1;
        if (sb_hi_lim <= sb0) continue;

        const int sb_vecs = (num_sb + 63) >> 6;
        const int sb_t16 = (sb_vecs + 1) >> 1;
        if (sb_t16 > BMAX128_MAX_T16) continue;

        if (cached_sb_t16 != sb_t16 || cached_need_bmax != need_bmax) {
            const int k_gate = need_bmax ? cand_topk_blocks : topk;
#pragma loop_unroll(1)
            for (int sti = 0; sti < sb_t16; ++sti) {
                const int sv0 = sti << 1;
                uint64 b0 = (uint64)0u, b1 = (uint64)0u;
                for (int hf = 0; hf < 2; ++hf) {
                    const int sv = sv0 + hf;
                    if (sv >= sb_vecs) break;
                    const int sbase = sv << 6;
                    int5 scb = {bmax128_off + sbase, t, 0, 0, 0};
                    const float64 bmv = v_f32_ld_tnsr_b(scb, scores, SW_L0CS);
                    const bool64 bval = v_i32_cmp_less_b(lane_id + sbase, num_sb);
                    const uint64 bu = v_u32_mov_vb(
                        need_bmax ? g2m_f32_to_ord_u16(bmv) : bmax_ord_u16_min256(bmv),
                        0, (uint64)0u, bval, 0);
                    if (hf == 0) b0 = bu;
                    else         b1 = bu;
                }
                bm_k16[sti] = convert_uint128_to_ushort128((uint128){b0, b1}, SW_LINEAR);
            }
            ushort128 th = (ushort128)0;
#pragma loop_unroll(1)
            for (int bit = 15; bit >= 0; --bit) {
                const ushort128 tr = th | (ushort128)(1u << bit);
                short128 a = (short128)0;
#pragma loop_unroll(1)
                for (int sti = 0; sti < sb_t16; ++sti) {
                    a = v_i16_add_vb(a, 1, 0, a, v_u16_cmp_geq_b(bm_k16[sti], tr), 0);
                }
                const uint64 ca = as_uint64(g2m_sum128_i16(a));
                th = v_u16_sel_geq_u16_b(convert_uint128_to_ushort128((uint128){ca, ca}, SW_LINEAR),
                                         (unsigned short)k_gate, tr, th);
            }
            cached_thr16 = th;
            cached_sb_t16 = sb_t16;
            cached_need_bmax = need_bmax;
        }

        const int last_sb = ((((gt_act && ratio == 1) ? clen_act : clen) - 1) >> 3) >> 4;
        const int sti_lo = sb0 >> 7;
        const int sti_hi = (sb_hi_lim - 1) >> 7;
        for (int sti = sti_lo; sti <= sti_hi; ++sti) {
            uint64 kw_u = g2m_pack128_u32(v_u16_cmp_geq_b(bm_k16[sti], cached_thr16), lanes_u);
            if (need_bmax && (last_sb >> 7) == sti) {
                const int64 kw_i = *((const int64*)&kw_u);
                const int64 kw_p = v_i32_sel_eq_i32_b(lane_id, (last_sb & 127) >> 5,
                                                      kw_i | (int64)(1u << (last_sb & 31)), kw_i);
                kw_u = as_uint64(kw_p);
            }
            int5 kc = {48 + ((sti - sti_lo) << 2), p, t, 0, 0};
            v_i32_st_tnsr_partial(kc, tmp_cnt, *((const int64*)&kw_u), 3, 0);
        }
    }
}
