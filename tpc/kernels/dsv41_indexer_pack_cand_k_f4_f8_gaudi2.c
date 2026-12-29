// DSV4.1f 24-TPC Physical MXFP4 (68 B/row) Candidate Block Key Packer -> FP8_143 + F32 PoT k_scale
// for Route 1C Pruned Direct MME Indexer (L24/28/32/36 > 16K).
// Unpacks cand_blocks[0..nb-1, t_eff] * 8 MXFP4 keys from ik_cache/ik_sc into SRAM:
//   sram_k_f8 u8  [256, 8192]  (2 keys x 128 FP8_143 bytes/row = 2.0 MiB/tok, contiguous [128, 16384])
//   sram_ksc  f32 [16384]      (per-key F32 PoT scale = 64 KiB/tok)
//
// Tensors (TPC dim 0 fastest):
//   0: ik_cache    u8   [256, max_cmp/4, n_slots]
//   1: ik_sc       u8   [16,  max_cmp/4, n_slots]
//   2: cand_blocks i32  [2048, T_full]
//   3: cand_cnt    i32  [64, T_full]
//   4: pos_buf     i32  [1 or T_full or 64]
//   5: sram_k_f8   u8   [256, 8192]
//   6: sram_ksc    f32  [16384]
//   7: idx_pt      i32  [129, N_phys] page table; dims {1,1} => legacy unpaged (never dereferenced).
// Index space: [24]. Params: t_idx, ratio (1), is_prefill (bit0=pf, bit1=allow_unpruned, bits[8..]=t_base), slot_fold.
// Table-free (0 LOOKUP, 0 CALC_FP_SPECIAL), 0 st_g, 0 VLM spills. Unmapped (< 0) pages emit zero FP8 + 1.0f scale.
#include "g2m_math_gaudi2.h"
#include "dsv41_compact_kv_unpack_gaudi2.h"

__local__ int pkf8_blk[96];
__local__ int pkf8_pg[96];

static inline g2m_pot_scale_t pkf8_row128_scale_nospill(bfloat128 x) {
    const float64_pair_t xf = v_convert_bf16_to_f32_all_b(x);
    float64 v = v_f32_max_b(v_f32_abs_b(xf.v1), v_f32_abs_b(xf.v2));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, 0));
    float64 amax = (float64)0.0f;
#pragma loop_unroll(1)
    for (int lane = 0; lane < 8; ++lane) {
        const uchar256 bc = (unsigned char)(0x80 | lane);
        amax = v_f32_max_b(amax, v_f32_shuffle_b(v, bc, 0, v));
    }
    return g2m_pot_scale_from_amax(amax);
}

static inline bfloat128 pkf8_unpack_one_key(tensor ik_cache, tensor ik_sc,
                                            int q, int pg_b, int ln, uint64 g4_u) {
    int5 dc = {0, q, pg_b, 0, 0};
    const uchar256 pk4 = v_u8_ld_tnsr_b(dc, ik_cache, SW_L0CS);
    const uchar256 sc_raw = v_u8_ld_tnsr_b(dc, ik_sc, SW_L0CS);
    const ushort256 sc_u16 = convert_uchar256_to_ushort256(sc_raw, SW_LINEAR);
    const uint128 sc_u32 = convert_ushort128_to_uint128(sc_u16.v1, SW_LINEAR);
    const float64 sc16 = as_float64(((int64)sc_u32.v1) << 23);
    const float64 d0 = v_f32_mov_dual_group_all_b(sc16, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

    uchar256 lo_u8, hi_u8;
    G2M_MXFP4_UNPACK_ASH(pk4, lo_u8, hi_u8);
    const bfloat256 lo_bf = convert_minifloat256_to_bfloat256(*((minifloat256*)&lo_u8), SW_LINEAR);
    const bfloat256 hi_bf = convert_minifloat256_to_bfloat256(*((minifloat256*)&hi_u8), SW_LINEAR);

    const unsigned int g1 = (ln >= 2) ? 0x20u : 0u;
    const uint64 uk = (((ln & 1) ? (g4_u + 4u) : g4_u) | g1 | 0x80u) * 0x01010101u;
    const float64 sv = v_f32_shuffle_b(d0, *((const uchar256*)&uk), 0, d0);
    const bfloat128 lb = (ln >= 2) ? lo_bf.v2 : lo_bf.v1;
    const bfloat128 hb = (ln >= 2) ? hi_bf.v2 : hi_bf.v1;
    const float128 lf = convert_bfloat128_to_float128(lb, SW_LINEAR);
    const float128 hf = convert_bfloat128_to_float128(hb, SW_LINEAR);
    float64_pair_t f;
    f.v1 = (((ln & 1) ? lf.v2 : lf.v1) * 64.0f) * sv;
    f.v2 = (((ln & 1) ? hf.v2 : hf.v1) * 64.0f) * sv;
    return v_convert_f32_to_bf16_all_b(f);
}

void main(tensor ik_cache, tensor ik_sc, tensor cand_blocks, tensor cand_cnt, tensor pos_buf,
          tensor sram_k_f8, tensor sram_ksc, tensor idx_pt,
          int t_idx, int ratio, int is_prefill, int slot_fold)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T_full = get_dim_size(cand_cnt, 1);

    const int is_pf = is_prefill & 0x01;
    const int allow_unpruned = (is_prefill & 0x02) != 0;
    const int t_eff = (is_prefill >> 8) + t_idx;

    int5 cc = {0, t_eff, 0, 0, 0};
    const int nb_raw = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
    if (nb_raw == 0 || (nb_raw < 0 && !allow_unpruned)) return;

    const int multi = (!is_pf) && (get_dim_size(pos_buf, 0) > 1);
    const int is_gen_tree = (multi && g2m_pos_is_gen_tree(pos_buf)) ? 1 : 0;
    const int is_mtree = (!is_gen_tree && multi && g2m_pos_is_multi_tree(pos_buf)) ? 1 : 0;
    int gt_act = is_gen_tree;
    int clen = 0;
    int clen_act = 0;
    int gt_pos0 = 0;
    int gt_vis_p = 0;
    if (is_gen_tree) {
        int5 c18 = {18, 0, 0, 0, 0};
        const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(c18, pos_buf));
        gt_pos0 = pos0;
        int5 ptc = {t_eff, 0, 0, 0, 0};
        const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + 1;
        clen_act = (ratio == 2) ? (pt >> 1) : pt;
        if (ratio == 2) {
            int5 prc = {21 + t_eff, 0, 0, 0, 0};
            const int d_r2 = (s_i32_ld_g((__global__ int*)gen_addr(prc, pos_buf)) >> 24) & 0xff;
            clen = (pos0 >> 1) + d_r2;
        } else {
            clen = pos0 + t_eff + 1;
            int5 vc_p = {37 + t_eff, 0, 0, 0, 0};
            gt_vis_p = s_i32_ld_g((__global__ int*)gen_addr(vc_p, pos_buf)) & 0xffff;
        }
    } else if (is_mtree) {
        int5 ptc = {t_eff, 0, 0, 0, 0};
        const int raw_p = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
        const int pt = (raw_p < 0) ? 0 : (raw_p + 1);
        clen_act = (ratio == 2) ? (pt >> 1) : pt;
        const int bm = g2m_div_k_fold(t_eff, 6);
        const int mh = g2m_mtree_hdr(pos_buf, bm);
        if (raw_p >= 0 && ((mh & 1) != 0)) {
            gt_act = 1;
            const int kk = t_eff - bm * 6;
            const int pos0 = g2m_mtree_pos0(pos_buf, bm);
            gt_pos0 = pos0;
            if (ratio == 2) {
                const int d_r2 = (g2m_mtree_par_r2(pos_buf, bm, kk) >> 24) & 0xff;
                clen = (pos0 >> 1) + d_r2;
            } else {
                clen = pos0 + kk + 1;
                gt_vis_p = g2m_mtree_vis(pos_buf, bm, kk) & 0xffff;
            }
        } else {
            clen = clen_act;
        }
    } else if (multi) {
        int5 ptc = {t_eff, 0, 0, 0, 0};
        const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + 1;
        clen = (ratio == 2) ? (pt >> 1) : pt;
        clen_act = clen;
    } else {
        int5 pc = {0, 0, 0, 0, 0};
        const int start_pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
        const int ep = is_pf ? (start_pos + t_eff + 1) : (start_pos + T_full);
        clen = (ratio == 2) ? (ep >> 1) : ep;
        clen_act = clen;
    }
    if (clen <= 0) return;

    const int unpruned = (nb_raw < 0) ? 1 : 0;
    const int fold_gt = (gt_act && !unpruned && ratio == 1);
    const int clen_fast = fold_gt ? gt_pos0 : clen;
    int nb = unpruned ? ((clen + 7) >> 3) : nb_raw;
    if (nb <= 0) return;
    if (nb > 2048) nb = 2048;

    // Publish last 3 sorted candidate block IDs into cand_cnt[1..3, t_eff] for pruned gen-tree masking.
    if (gt_act && start[0] == 0) {
        int tb0 = -1, tb1 = -1, tb2 = -1;
        if (unpruned) {
            if (nb >= 3) tb0 = nb - 3;
            if (nb >= 2) tb1 = nb - 2;
            if (nb >= 1) tb2 = nb - 1;
        } else {
            if (nb >= 3) { int5 bc = {nb - 3, t_eff, 0, 0, 0}; tb0 = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks)); }
            if (nb >= 2) { int5 bc = {nb - 2, t_eff, 0, 0, 0}; tb1 = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks)); }
            if (nb >= 1) { int5 bc = {nb - 1, t_eff, 0, 0, 0}; tb2 = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks)); }
        }
        const int64 lid = (int64)read_lane_id_4b_b();
        int64 tv = (int64)tb0;
        tv = v_i32_sel_eq_i32_b(lid, 1, (int64)tb1, tv);
        tv = v_i32_sel_eq_i32_b(lid, 2, (int64)tb2, tv);
        int5 oc_tb = {1, t_eff, 0, 0, 0};
        v_i32_st_tnsr_partial(oc_tb, cand_cnt, tv, 2, 0);
    }

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_id = (int64)lanes_u;
    const uint64 g4_u = lanes_u >> 4;
    const bfloat128 zero_v = (bfloat128)0;
    const int kv_b = (slot_fold >> 8) & 0xff;
    const int use_pt = (get_dim_size(idx_pt, 0) > 1);

    for (int p = start[0]; p < end[0]; ++p) {
        const int b0 = (nb * p) / 24;
        const int b1 = (nb * (p + 1)) / 24;
        const int n_loc = b1 - b0;
        if (n_loc <= 0) continue;

        // Pass 1: 4-way MLP preload of candidate block IDs (and page frames when paged) into SLM (<=96 ints).
        const int cached = (n_loc <= 96);
        if (cached) {
            if (!unpruned) {
                int i = 0;
#pragma loop_unroll(1)
                for (; i + 4 <= n_loc; i += 4) {
                    int5 c0 = {b0 + i + 0, t_eff, 0, 0, 0};
                    int5 c1 = {b0 + i + 1, t_eff, 0, 0, 0};
                    int5 c2 = {b0 + i + 2, t_eff, 0, 0, 0};
                    int5 c3 = {b0 + i + 3, t_eff, 0, 0, 0};
                    pkf8_blk[i + 0] = s_i32_ld_g((__global__ int*)gen_addr(c0, cand_blocks));
                    pkf8_blk[i + 1] = s_i32_ld_g((__global__ int*)gen_addr(c1, cand_blocks));
                    pkf8_blk[i + 2] = s_i32_ld_g((__global__ int*)gen_addr(c2, cand_blocks));
                    pkf8_blk[i + 3] = s_i32_ld_g((__global__ int*)gen_addr(c3, cand_blocks));
                }
                for (; i < n_loc; ++i) {
                    int5 c0 = {b0 + i, t_eff, 0, 0, 0};
                    pkf8_blk[i] = s_i32_ld_g((__global__ int*)gen_addr(c0, cand_blocks));
                }
            } else {
                for (int i = 0; i < n_loc; ++i) pkf8_blk[i] = b0 + i;
            }
            if (use_pt) {
                int i = 0;
#pragma loop_unroll(1)
                for (; i + 4 <= n_loc; i += 4) {
                    int5 p0 = {pkf8_blk[i + 0] >> 10, kv_b, 0, 0, 0};
                    int5 p1 = {pkf8_blk[i + 1] >> 10, kv_b, 0, 0, 0};
                    int5 p2 = {pkf8_blk[i + 2] >> 10, kv_b, 0, 0, 0};
                    int5 p3 = {pkf8_blk[i + 3] >> 10, kv_b, 0, 0, 0};
                    pkf8_pg[i + 0] = s_i32_ld_g((__global__ int*)gen_addr(p0, idx_pt));
                    pkf8_pg[i + 1] = s_i32_ld_g((__global__ int*)gen_addr(p1, idx_pt));
                    pkf8_pg[i + 2] = s_i32_ld_g((__global__ int*)gen_addr(p2, idx_pt));
                    pkf8_pg[i + 3] = s_i32_ld_g((__global__ int*)gen_addr(p3, idx_pt));
                }
                for (; i < n_loc; ++i) {
                    int5 p0 = {pkf8_blk[i] >> 10, kv_b, 0, 0, 0};
                    pkf8_pg[i] = s_i32_ld_g((__global__ int*)gen_addr(p0, idx_pt));
                }
            }
        }

        // Pass 2: Unpack MXFP4 -> FP8_143 pairs + F32 PoT k_scale (2-sub-iter per quad -> 0 VLM spills!).
#pragma loop_unroll(1)
        for (int i = 0; i < n_loc; ++i) {
            const int bi = b0 + i;
            int blk_id = cached ? pkf8_blk[i] : bi;
            if (!cached && !unpruned) {
                int5 bc = {bi, t_eff, 0, 0, 0};
                blk_id = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks));
            }
            const int j_base = blk_id << 3;
            const int dst_base = bi << 3;
            int pg_b = kv_b, q_adj = 0;
            if (use_pt) {
                if (cached) {
                    pg_b = pkf8_pg[i];
                } else {
                    int5 ptc = {j_base >> 13, kv_b, 0, 0, 0};
                    pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
                }
                q_adj = -((j_base >> 2) & ~(G2M_KV_PAGE_QUADS - 1));
            }

            if (j_base + 7 < clen_fast && pg_b >= 0) {
                const int q0 = (j_base >> 2) + q_adj;
#pragma loop_unroll(1)
                for (int rq = 0; rq < 2; ++rq) {
                    const int dst_q = dst_base + (rq << 2);
                    int5 dc = {0, q0 + rq, pg_b, 0, 0};
                    const uchar256 pk4 = v_u8_ld_tnsr_b(dc, ik_cache, SW_L0CS);
                    const uchar256 sc_raw = v_u8_ld_tnsr_b(dc, ik_sc, SW_L0CS);
                    const ushort256 sc_u16 = convert_uchar256_to_ushort256(sc_raw, SW_LINEAR);
                    const uint128 sc_u32 = convert_ushort128_to_uint128(sc_u16.v1, SW_LINEAR);
                    const float64 sc16 = as_float64(((int64)sc_u32.v1) << 23);
                    const float64 d0 = v_f32_mov_dual_group_all_b(sc16, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

                    uchar256 lo_u8, hi_u8;
                    G2M_MXFP4_UNPACK_ASH(pk4, lo_u8, hi_u8);
                    const bfloat256 lo_bf = convert_minifloat256_to_bfloat256(*((minifloat256*)&lo_u8), SW_LINEAR);
                    const bfloat256 hi_bf = convert_minifloat256_to_bfloat256(*((minifloat256*)&hi_u8), SW_LINEAR);

                    float64 sc4 = (float64)1.0f;
#pragma loop_unroll(1)
                    for (int sub = 0; sub < 2; ++sub) {
                        const unsigned int g1 = sub ? 0x20u : 0u;
                        const uint64 uka = (g4_u | g1 | 0x80u) * 0x01010101u;
                        const uint64 ukb = ((g4_u + 4u) | g1 | 0x80u) * 0x01010101u;
                        const float64 sa = v_f32_shuffle_b(d0, *((const uchar256*)&uka), 0, d0);
                        const float64 sb = v_f32_shuffle_b(d0, *((const uchar256*)&ukb), 0, d0);
                        const bfloat128 lb = sub ? lo_bf.v2 : lo_bf.v1;
                        const bfloat128 hb = sub ? hi_bf.v2 : hi_bf.v1;
                        const float128 lf = convert_bfloat128_to_float128(lb, SW_LINEAR);
                        const float128 hf = convert_bfloat128_to_float128(hb, SW_LINEAR);
                        float64_pair_t fa = {(lf.v1 * 64.0f) * sa, (hf.v1 * 64.0f) * sa};
                        float64_pair_t fb = {(lf.v2 * 64.0f) * sb, (hf.v2 * 64.0f) * sb};
                        const bfloat128 ka = v_convert_f32_to_bf16_all_b(fa);
                        const bfloat128 kb = v_convert_f32_to_bf16_all_b(fb);
                        const g2m_pot_scale_t psa = pkf8_row128_scale_nospill(ka);
                        const g2m_pot_scale_t psb = pkf8_row128_scale_nospill(kb);
                        sc4 = v_f32_sel_eq_i32_b(lane_id, (sub << 1),     psa.scale, sc4);
                        sc4 = v_f32_sel_eq_i32_b(lane_id, (sub << 1) + 1, psb.scale, sc4);
                        int5 oc = {0, (dst_q >> 1) + sub, 0, 0, 0};
                        v_u8_st_tnsr(oc, sram_k_f8, g2m_bf16_pair_to_f8_143_fast_sub(ka * psa.inv_bf16, kb * psb.inv_bf16));
                    }
                    int5 ksc = {dst_q, 0, 0, 0, 0};
                    v_f32_st_tnsr_partial(ksc, sram_ksc, sc4, 3, 0);
                }
            } else if (fold_gt) {
#pragma loop_unroll(1)
                for (int rq = 0; rq < 2; ++rq) {
                    const int r0 = rq << 2;
                    float64 sc4 = (float64)1.0f;
#pragma loop_unroll(1)
                    for (int sub = 0; sub < 2; ++sub) {
                        const int lg0 = j_base + r0 + (sub << 1);
                        bfloat128 ka = zero_v;
                        bfloat128 kb = zero_v;
                        if (lg0 < clen_act) {
                            const int pg = (lg0 < gt_pos0)
                                               ? lg0
                                               : (gt_pos0 + g2m_gen_tree_nth_anc(gt_vis_p, lg0 - gt_pos0));
                            int p_pg_b = kv_b, p_q_adj = 0;
                            if (use_pt) {
                                int5 ptc = {pg >> 13, kv_b, 0, 0, 0};
                                p_pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
                                p_q_adj = -((pg >> 2) & ~(G2M_KV_PAGE_QUADS - 1));
                            }
                            if (p_pg_b >= 0) {
                                ka = pkf8_unpack_one_key(ik_cache, ik_sc, (pg >> 2) + p_q_adj, p_pg_b, pg & 3, g4_u);
                            }
                        }
                        const int lg1 = lg0 + 1;
                        if (lg1 < clen_act) {
                            const int pg = (lg1 < gt_pos0)
                                               ? lg1
                                               : (gt_pos0 + g2m_gen_tree_nth_anc(gt_vis_p, lg1 - gt_pos0));
                            int p_pg_b = kv_b, p_q_adj = 0;
                            if (use_pt) {
                                int5 ptc = {pg >> 13, kv_b, 0, 0, 0};
                                p_pg_b = s_i32_ld_g((__global__ int*)gen_addr(ptc, idx_pt));
                                p_q_adj = -((pg >> 2) & ~(G2M_KV_PAGE_QUADS - 1));
                            }
                            if (p_pg_b >= 0) {
                                kb = pkf8_unpack_one_key(ik_cache, ik_sc, (pg >> 2) + p_q_adj, p_pg_b, pg & 3, g4_u);
                            }
                        }
                        const g2m_pot_scale_t psa = pkf8_row128_scale_nospill(ka);
                        const g2m_pot_scale_t psb = pkf8_row128_scale_nospill(kb);
                        sc4 = v_f32_sel_eq_i32_b(lane_id, (sub << 1),     psa.scale, sc4);
                        sc4 = v_f32_sel_eq_i32_b(lane_id, (sub << 1) + 1, psb.scale, sc4);
                        int5 oc = {0, ((dst_base + r0) >> 1) + sub, 0, 0, 0};
                        v_u8_st_tnsr(oc, sram_k_f8, g2m_bf16_pair_to_f8_143_fast_sub(ka * psa.inv_bf16, kb * psb.inv_bf16));
                    }
                    int5 ksc = {dst_base + r0, 0, 0, 0, 0};
                    v_f32_st_tnsr_partial(ksc, sram_ksc, sc4, 3, 0);
                }
            } else {
#pragma loop_unroll(1)
                for (int rq = 0; rq < 2; ++rq) {
                    const int r0 = rq << 2;
                    const int j0 = j_base + r0;
                    const int dst_q = dst_base + r0;
                    if (j0 >= clen || pg_b < 0) {
                        int5 oz = {0, dst_q >> 1, 0, 0, 0};
                        v_u8_st_tnsr(oz, sram_k_f8, (uchar256)0);
                        oz[1] = (dst_q >> 1) + 1;
                        v_u8_st_tnsr(oz, sram_k_f8, (uchar256)0);
                        int5 ksz = {dst_q, 0, 0, 0, 0};
                        v_f32_st_tnsr_partial(ksz, sram_ksc, (float64)1.0f, 3, 0);
                        continue;
                    }
                    int5 dc = {0, (j0 >> 2) + q_adj, pg_b, 0, 0};
                    const uchar256 pk4 = v_u8_ld_tnsr_b(dc, ik_cache, SW_L0CS);
                    const uchar256 sc_raw = v_u8_ld_tnsr_b(dc, ik_sc, SW_L0CS);
                    const ushort256 sc_u16 = convert_uchar256_to_ushort256(sc_raw, SW_LINEAR);
                    const uint128 sc_u32 = convert_ushort128_to_uint128(sc_u16.v1, SW_LINEAR);
                    const float64 sc16 = as_float64(((int64)sc_u32.v1) << 23);
                    const float64 d0 = v_f32_mov_dual_group_all_b(sc16, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

                    uchar256 lo_u8, hi_u8;
                    G2M_MXFP4_UNPACK_ASH(pk4, lo_u8, hi_u8);
                    const bfloat256 lo_bf = convert_minifloat256_to_bfloat256(*((minifloat256*)&lo_u8), SW_LINEAR);
                    const bfloat256 hi_bf = convert_minifloat256_to_bfloat256(*((minifloat256*)&hi_u8), SW_LINEAR);

                    float64 sc4 = (float64)1.0f;
#pragma loop_unroll(1)
                    for (int sub = 0; sub < 2; ++sub) {
                        const int ja = j0 + (sub << 1);
                        bfloat128 ka = zero_v;
                        bfloat128 kb = zero_v;
                        if (ja < clen) {
                            const unsigned int g1 = sub ? 0x20u : 0u;
                            const uint64 uka = (g4_u | g1 | 0x80u) * 0x01010101u;
                            const uint64 ukb = ((g4_u + 4u) | g1 | 0x80u) * 0x01010101u;
                            const float64 sa = v_f32_shuffle_b(d0, *((const uchar256*)&uka), 0, d0);
                            const float64 sb = v_f32_shuffle_b(d0, *((const uchar256*)&ukb), 0, d0);
                            const bfloat128 lb = sub ? lo_bf.v2 : lo_bf.v1;
                            const bfloat128 hb = sub ? hi_bf.v2 : hi_bf.v1;
                            const float128 lf = convert_bfloat128_to_float128(lb, SW_LINEAR);
                            const float128 hf = convert_bfloat128_to_float128(hb, SW_LINEAR);
                            float64_pair_t fa = {(lf.v1 * 64.0f) * sa, (hf.v1 * 64.0f) * sa};
                            ka = v_convert_f32_to_bf16_all_b(fa);
                            if (ja + 1 < clen) {
                                float64_pair_t fb = {(lf.v2 * 64.0f) * sb, (hf.v2 * 64.0f) * sb};
                                kb = v_convert_f32_to_bf16_all_b(fb);
                            }
                        }
                        const g2m_pot_scale_t psa = pkf8_row128_scale_nospill(ka);
                        const g2m_pot_scale_t psb = pkf8_row128_scale_nospill(kb);
                        sc4 = v_f32_sel_eq_i32_b(lane_id, (sub << 1),     psa.scale, sc4);
                        sc4 = v_f32_sel_eq_i32_b(lane_id, (sub << 1) + 1, psb.scale, sc4);
                        int5 oc = {0, (dst_q >> 1) + sub, 0, 0, 0};
                        v_u8_st_tnsr(oc, sram_k_f8, g2m_bf16_pair_to_f8_143_fast_sub(ka * psa.inv_bf16, kb * psb.inv_bf16));
                    }
                    int5 ksc = {dst_q, 0, 0, 0, 0};
                    v_f32_st_tnsr_partial(ksc, sram_ksc, sc4, 3, 0);
                }
            }
        }
    }
}
