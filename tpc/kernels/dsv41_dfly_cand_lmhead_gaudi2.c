// DFly2-B6 / DSpark Sparse Candidate LM Head Rescoring + Pure-VPU Vectorized On-Device Reductions (Wave 4A Bonus 3C).
// Preserves exact 7-tensor + 2-scalar ABI and all 8 modes (0..7).
// Modes 1, 3, 4, 6, 7 are 100% vectorized pure-VPU butterfly reductions (0 ld_g in reduce loops, NaN-safe index masking).
// Kept in [HBM] (0 B kHot SRAM code pool).
//
// Tensors (TPC dim 0 fastest):
//   h_corr   bf16 [5120, B]
//   head_w   bf16 [5120, 129280]
//   cand_ids i32  [K_cand, 5, B]
//   part_val f32  [64, 24, B]
//   part_idx i32  [64, 24, B]
//   prev_tok i32  [B]
//   out_toks i32  [5 * B]
// Params: slot_s (0..4 or <0 for BoundedW8A8 cert), mode (0..7).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 h_loc[40];

#define RD2_DG0_F(V, LN) v_f32_shuffle_b(v_f32_mov_dual_group_all_b((V), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), (uchar256)(0x80 | (LN)), 0, (V))
#define RD2_DG0_I(V, LN) v_i32_shuffle_b(v_i32_mov_dual_group_all_b((V), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), (uchar256)(0x80 | (LN)), 0, (V))
#define RD2_DG0_G1_F(V, LN) v_f32_shuffle_b(v_f32_mov_group_b(v_f32_mov_dual_group_all_b((V), 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), 0xffffffff, SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, (V)), (uchar256)(0x80 | (LN)), 0, (V))
#define RD2_LANE63_F(V) v_f32_shuffle_b(v_f32_mov_group_b(v_f32_mov_dual_group_all_b((V), 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0), 0xffffffff, SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN, (V)), (uchar256)0x87, 0, (V))

static inline float64 rd2_max64(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh2, 0, v));
    return v_f32_max_b(v, v_f32_shuffle_b(v, sh1, 0, v));
}

static inline int64 rd2_min64_i32(int64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, 0xffffffff, 63, 0));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, sh4, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, sh2, 0, v));
    return v_i32_min_b(v, v_i32_shuffle_b(v, sh1, 0, v));
}

static inline int64 rd2_max64_i32(int64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v = v_i32_max_b(v, v_i32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_i32_max_b(v, v_i32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_i32_max_b(v, v_i32_mov_group_b(v, 0xffffffff, 63, 0));
    v = v_i32_max_b(v, v_i32_shuffle_b(v, sh4, 0, v));
    v = v_i32_max_b(v, v_i32_shuffle_b(v, sh2, 0, v));
    return v_i32_max_b(v, v_i32_shuffle_b(v, sh1, 0, v));
}

static inline float64 rd2_sum64(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_group_b(v, 0xffffffff, 63, 0);
    v += v_f32_shuffle_b(v, sh4, 0, v);
    v += v_f32_shuffle_b(v, sh2, 0, v);
    return v + v_f32_shuffle_b(v, sh1, 0, v);
}

#define RD2_ARGMAX_TIE(VV, VI, OUT_V, OUT_I) do { \
    const float64 _mx = rd2_max64((VV), sh1, sh2, sh4); \
    const int64 _cand = v_i32_sel_eq_f32_b((VV), _mx, (VI), (int64)0x7fffffff); \
    (OUT_V) = _mx; \
    (OUT_I) = rd2_min64_i32(_cand, sh1, sh2, sh4); \
} while (0)

void main(tensor h_corr, tensor head_w, tensor cand_ids, tensor part_val, tensor part_idx,
          tensor prev_tok, tensor out_toks, int slot_s, int mode)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();

    if (mode == 1 || mode == 3 || mode == 4 || mode == 6 || mode == 7) {
        const uint64 lanes_u = read_lane_id_4b_b();
        const int64 lanes = (int64)lanes_u;
        const uint64 ul = lanes_u & 7;
        const uint64 g1_bit = (lanes_u & 8) << 2;
        const uint64 u1 = ((ul ^ 1) | g1_bit | 0x80) * 0x01010101;
        const uint64 u2 = ((ul ^ 2) | g1_bit | 0x80) * 0x01010101;
        const uint64 u4 = ((ul ^ 4) | g1_bit | 0x80) * 0x01010101;
        const uchar256 sh1 = *((const uchar256*)&u1);
        const uchar256 sh2 = *((const uchar256*)&u2);
        const uchar256 sh4 = *((const uchar256*)&u4);

        if (mode == 1) {
            const bool64 m24 = v_i32_cmp_less_b(lanes, 24);
#pragma loop_unroll(1)
            for (int b = start[0]; b < end[0]; ++b) {
                float64 vv = (float64)(-1.0e30f);
                int64   vi = (int64)0x7fffffff;
#pragma loop_unroll(1)
                for (int p = 0; p < 24; ++p) {
                    int5 vc = {0, p, b, 0, 0};
                    const float64 rv = v_f32_ld_tnsr_b(vc, part_val, SW_L0CS);
                    const int64   ri = v_i32_ld_tnsr_b(vc, part_idx, SW_L0CS);
                    vv = v_f32_sel_eq_i32_b(lanes, p, RD2_DG0_F(rv, 0), vv);
                    vi = v_i32_sel_eq_i32_b(lanes, p, RD2_DG0_I(ri, 0), vi);
                }
                const int64 bad_v = v_i32_sel_geq_i32_b(as_int64(vv) & (int64)0x7fffffff, 0x7f800000, 1, 0);
                const float64 clean_v = v_f32_mov_vb(v_f32_sel_eq_i32_b(bad_v, 0, vv, (float64)(-1.0e30f)), 0, (float64)(-1.0e30f), m24, 0);
                const int64   clean_i = v_i32_sel_eq_i32_b(bad_v, 0, vi, (int64)0x7fffffff);
                float64 best_v; int64 best_i;
                RD2_ARGMAX_TIE(clean_v, clean_i, best_v, best_i);
                const int64 out_i = v_i32_sel_eq_i32_b(best_i, (int64)0x7fffffff, (int64)0, best_i);
                v_i32_st_tnsr_partial((int5){b, 0, 0, 0, 0}, prev_tok, out_i, 0, 0);
                v_i32_st_tnsr_partial((int5){b * 5 + slot_s, 0, 0, 0, 0}, out_toks, out_i, 0, 0);
            }
            return;
        }

        if (mode == 3) {
            const bool64 m24 = v_i32_cmp_less_b(lanes, 24);
#pragma loop_unroll(1)
            for (int b = start[0]; b < end[0]; ++b) {
                float64 vv = (float64)(-1.0e30f), vub = (float64)(-1.0e30f);
                int64   vi = (int64)0x7fffffff;
#pragma loop_unroll(1)
                for (int p = 0; p < 24; ++p) {
                    int5 vc = {0, p, b, 0, 0};
                    const float64 rv = v_f32_ld_tnsr_b(vc, part_val, SW_L0CS);
                    const int64   ri = v_i32_ld_tnsr_b(vc, part_idx, SW_L0CS);
                    vv = v_f32_sel_eq_i32_b(lanes, p, RD2_DG0_F(rv, 0), vv);
                    vi = v_i32_sel_eq_i32_b(lanes, p, RD2_DG0_I(ri, 0), vi);
                    if (slot_s != 0) vub = v_f32_sel_eq_i32_b(lanes, p, RD2_LANE63_F(rv), vub);
                }
                const int64 bad_v = v_i32_sel_geq_i32_b(as_int64(vv) & (int64)0x7fffffff, 0x7f800000, 1, 0);
                const int64 bad_u = (slot_s != 0) ? v_i32_sel_geq_i32_b(as_int64(vub) & (int64)0x7fffffff, 0x7f800000, 1, 0) : (int64)0;
                const int64 any_bad = rd2_max64_i32(v_i32_sel_less_i32_b(lanes, 24, bad_v | bad_u, 0), sh1, sh2, sh4);
                const float64 clean_v = v_f32_mov_vb(v_f32_sel_eq_i32_b(bad_v, 0, vv, (float64)(-1.0e30f)), 0, (float64)(-1.0e30f), m24, 0);
                const int64   clean_i = v_i32_sel_eq_i32_b(bad_v, 0, vi, (int64)0x7fffffff);
                float64 best_v; int64 best_i;
                RD2_ARGMAX_TIE(clean_v, clean_i, best_v, best_i);
                float64 max_ub = (slot_s != 0) ? rd2_max64(v_f32_sel_eq_i32_b(bad_u, 0, vub, (float64)(-1.0e30f)), sh1, sh2, sh4) : (float64)(-1.0e30f);
                max_ub = v_f32_sel_neq_i32_b(any_bad, 0, (float64)1.0e30f, max_ub);
                int64 out_v = as_int64(best_v);
                out_v = v_i32_sel_eq_i32_b(lanes, 1, best_i, out_v);
                out_v = v_i32_sel_eq_i32_b(lanes, 2, as_int64(max_ub), out_v);
                v_i32_st_tnsr_partial((int5){0, b, 0, 0, 0}, out_toks, out_v, 2, 0);
            }
            return;
        }

        if (mode == 4) {
#pragma loop_unroll(1)
            for (int b = start[0]; b < end[0]; ++b) {
                float64 vv = (float64)(-1.0e30f), vub = (float64)(-1.0e30f);
                int64   vi = (int64)0x7fffffff;
#pragma loop_unroll(1)
                for (int r = 0; r < 4; ++r) {
                    const float64 rv = v_f32_ld_tnsr_b((int5){0, b, r, 0, 0}, part_val, SW_L0CS);
                    vv = v_f32_sel_eq_i32_b(lanes, r, RD2_DG0_F(rv, 0), vv);
                    vi = v_i32_sel_eq_i32_b(lanes, r, RD2_DG0_I(as_int64(rv), 1), vi);
                    if (slot_s < 0) vub = v_f32_sel_eq_i32_b(lanes, r, RD2_DG0_F(rv, 2), vub);
                }
                const int64 bad_v = v_i32_sel_geq_i32_b(as_int64(vv) & (int64)0x7fffffff, 0x7f800000, 1, 0);
                const int64 bad_u = (slot_s < 0) ? v_i32_sel_geq_i32_b(as_int64(vub) & (int64)0x7fffffff, 0x7f800000, 1, 0) : (int64)0;
                const int64 any_bad = rd2_max64_i32(v_i32_sel_less_i32_b(lanes, 4, bad_v | bad_u, 0), sh1, sh2, sh4);
                const float64 clean_v = v_f32_sel_eq_i32_b(bad_v, 0, vv, (float64)(-1.0e30f));
                const int64   clean_i = v_i32_sel_eq_i32_b(bad_v, 0, vi, (int64)0x7fffffff);
                float64 best_v; int64 best_i;
                RD2_ARGMAX_TIE(clean_v, clean_i, best_v, best_i);
                if (slot_s >= 0) {
                    const int64 safe_i = v_i32_sel_eq_i32_b(best_i, (int64)0x7fffffff, (int64)0, best_i);
                    v_i32_st_tnsr_partial((int5){b, 0, 0, 0, 0}, prev_tok, safe_i, 0, 0);
                    v_i32_st_tnsr_partial((int5){b * 5 + slot_s, 0, 0, 0, 0}, out_toks, safe_i, 0, 0);
                } else {
                    const float64 g_ub = rd2_max64(v_f32_sel_eq_i32_b(bad_u, 0, vub, (float64)(-1.0e30f)), sh1, sh2, sh4);
                    const int64 ok_id = v_i32_sel_geq_i32_b(best_i, 0, v_i32_sel_neq_i32_b(best_i, 0x7fffffff, 1, 0), 0);
                    const int64 cert = v_i32_sel_grt_f32_b(best_v, g_ub, v_i32_sel_eq_i32_b(any_bad, 0, ok_id, 0), 0);
                    const int64 safe_i = v_i32_sel_neq_i32_b(ok_id, 0, best_i, 0);
                    const int64 out_w = v_i32_sel_neq_i32_b(cert, 0, best_i, safe_i | (int64)0x40000000);
                    v_i32_st_tnsr_partial((int5){b, 0, 0, 0, 0}, out_toks, out_w, 0, 0);
                }
            }
            return;
        }

        if (mode == 6) {
            const bool64 m24 = v_i32_cmp_less_b(lanes, 24);
            const bool64 m48 = v_i32_cmp_less_b(lanes, 48);
#pragma loop_unroll(1)
            for (int b = start[0]; b < end[0]; ++b) {
                float64 vv = (float64)(-1.0e30f), vv1 = (float64)(-1.0e30f), vlp = (float64)0.0f;
                int64   vi = (int64)0x7fffffff;
#pragma loop_unroll(1)
                for (int p = 0; p < 24; ++p) {
                    int5 vc = {0, p, b, 0, 0};
                    const float64 rv = v_f32_ld_tnsr_b(vc, part_val, SW_L0CS);
                    const int64   ri = v_i32_ld_tnsr_b(vc, part_idx, SW_L0CS);
                    const float64 v1 = RD2_DG0_F(rv, 0);
                    vv  = v_f32_sel_eq_i32_b(lanes, p,      v1, vv);
                    vv  = v_f32_sel_eq_i32_b(lanes, p + 24, RD2_DG0_F(rv, 1), vv);
                    vi  = v_i32_sel_eq_i32_b(lanes, p,      RD2_DG0_I(ri, 0), vi);
                    vi  = v_i32_sel_eq_i32_b(lanes, p + 24, RD2_DG0_I(ri, 1), vi);
                    vv1 = v_f32_sel_eq_i32_b(lanes, p,      v1, vv1);
                    vlp = v_f32_sel_eq_i32_b(lanes, p,      RD2_DG0_F(rv, 2), vlp);
                }
                float64 bv1, bv2; int64 bi1, bi2;
                RD2_ARGMAX_TIE(v_f32_mov_vb(vv, 0, (float64)(-1.0e30f), m24, 0), vi, bv1, bi1);
                RD2_ARGMAX_TIE(v_f32_mov_vb(v_f32_sel_eq_i32_b(vi, bi1, (float64)(-1.0e30f), vv), 0, (float64)(-1.0e30f), m48, 0), vi, bv2, bi2);
                const float64 z_rank = rd2_sum64(v_f32_mov_vb(vlp * g2m_exp(vv1 - bv1), 0, (float64)0.0f, m24, 0), sh1, sh2, sh4);
                int64 out_v = as_int64(bv1);
                out_v = v_i32_sel_eq_i32_b(lanes, 1, bi1, out_v);
                out_v = v_i32_sel_eq_i32_b(lanes, 2, as_int64(bv2), out_v);
                out_v = v_i32_sel_eq_i32_b(lanes, 3, bi2, out_v);
                out_v = v_i32_sel_eq_i32_b(lanes, 4, as_int64(z_rank), out_v);
                v_i32_st_tnsr_partial((int5){0, b, 0, 0, 0}, out_toks, out_v, 4, 0);
            }
            return;
        }

        // mode == 7
        {
            const int nr_raw = get_dim_size(part_val, 2);
            const int nr = (nr_raw > 4) ? 4 : nr_raw;
            const bool64 mnr = v_i32_cmp_less_b(lanes, nr);
            if (slot_s == 0) {
                float64 vv = (float64)(-1.0e30f), vv1 = (float64)(-1.0e30f), vrz = (float64)0.0f;
                int64   vi = (int64)0x7fffffff;
#pragma loop_unroll(1)
                for (int r = 0; r < nr; ++r) {
                    const float64 rv = v_f32_ld_tnsr_b((int5){0, 0, r, 0, 0}, part_val, SW_L0CS);
                    const float64 v1 = RD2_DG0_F(rv, 0);
                    vv  = v_f32_sel_eq_i32_b(lanes, r,     v1, vv);
                    vv  = v_f32_sel_eq_i32_b(lanes, r + 4, RD2_DG0_F(rv, 2), vv);
                    vi  = v_i32_sel_eq_i32_b(lanes, r,     RD2_DG0_I(as_int64(rv), 1), vi);
                    vi  = v_i32_sel_eq_i32_b(lanes, r + 4, RD2_DG0_I(as_int64(rv), 3), vi);
                    vv1 = v_f32_sel_eq_i32_b(lanes, r,     v1, vv1);
                    vrz = v_f32_sel_eq_i32_b(lanes, r,     RD2_DG0_F(rv, 4), vrz);
                }
                float64 gv1, gv2; int64 gi1, gi2;
                RD2_ARGMAX_TIE(v_f32_mov_vb(vv, 0, (float64)(-1.0e30f), mnr, 0), vi, gv1, gi1);
                RD2_ARGMAX_TIE(v_f32_mov_vb(v_f32_sel_eq_i32_b(vi, gi1, (float64)(-1.0e30f), vv), 0, (float64)(-1.0e30f), v_i32_cmp_less_b(lanes, nr + 4), 0), vi, gv2, gi2);
                const float64 z_tot = rd2_sum64(v_f32_mov_vb(vrz * g2m_exp(vv1 - gv1), 0, (float64)0.0f, mnr, 0), sh1, sh2, sh4);
                const float64 p1 = v_f32_sel_grt_f32_b(z_tot, 0.0f, g2m_recip(z_tot), (float64)1.0f);
                const float64 p2 = g2m_exp(gv2 - gv1) * p1;
                const int64 ot_cfg = v_i32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, out_toks, SW_L0CS);
                const int64 allow_tree = RD2_DG0_I(ot_cfg, 6);
                const float64 max_p1   = RD2_DG0_F(as_float64(ot_cfg), 7);
                const float64 min_p2   = RD2_DG0_G1_F(as_float64(ot_cfg), 0);
                const float64 min_rat  = RD2_DG0_G1_F(as_float64(ot_cfg), 1);
                const int64 valid_g2 = v_i32_sel_geq_i32_b(gi2, 0, v_i32_sel_neq_i32_b(gi2, gi1, v_i32_sel_neq_i32_b(gi2, 0x7fffffff, 1, 0), 0), 0);
                const int64 cond1 = v_i32_sel_less_f32_b(p1, max_p1, v_i32_sel_geq_f32_b(p2, min_p2, v_i32_sel_grt_f32_b(p2, min_rat * p1, 1, 0), 0), 0);
                const int64 tree_raw = v_i32_sel_eq_i32_b(allow_tree, 2, 1, v_i32_sel_eq_i32_b(allow_tree, 1, cond1, 0));
                const int64 is_tree = v_i32_sel_neq_i32_b(valid_g2, 0, tree_raw, 0);
                v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, prev_tok, gi1, 0, 0);
                v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, out_toks, gi1, 0, 0);
                v_i32_st_tnsr_partial((int5){3, 0, 0, 0, 0}, out_toks, gi2, 0, 0);
                v_i32_st_tnsr_partial((int5){5, 0, 0, 0, 0}, out_toks, is_tree, 0, 0);
                v_i32_st_tnsr_partial((int5){63, 0, 0, 0, 0}, part_idx, is_tree, 0, 0);
                return;
            }
            const int64 ot_cur = v_i32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, out_toks, SW_L0CS);
            const int64 is_tree = RD2_DG0_I(ot_cur, 5);
            float64 vv = (float64)(-1.0e30f);
            int64   vi = (int64)0x7fffffff;
#pragma loop_unroll(1)
            for (int r = 0; r < nr; ++r) {
                const float64 rv = v_f32_ld_tnsr_b((int5){0, 0, r, 0, 0}, part_val, SW_L0CS);
                vv = v_f32_sel_eq_i32_b(lanes, r, RD2_DG0_F(rv, 0), vv);
                vi = v_i32_sel_eq_i32_b(lanes, r, RD2_DG0_I(as_int64(rv), 1), vi);
            }
            float64 best_v; int64 best_i;
            RD2_ARGMAX_TIE(v_f32_mov_vb(vv, 0, (float64)(-1.0e30f), mnr, 0), vi, best_v, best_i);
            if (slot_s == 4) {
                v_i32_st_tnsr_partial((int5){4, 0, 0, 0, 0}, out_toks, v_i32_sel_neq_i32_b(is_tree, 0, RD2_DG0_I(ot_cur, 4), best_i), 0, 0);
                v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, prev_tok, v_i32_sel_neq_i32_b(is_tree, 0, v_i32_ld_tnsr_b((int5){0, 0, 0, 0, 0}, prev_tok, SW_L0CS), best_i), 0, 0);
                return;
            }
            if (slot_s == 3) {
                v_i32_st_tnsr_partial((int5){3, 0, 0, 0, 0}, out_toks, v_i32_sel_neq_i32_b(is_tree, 0, RD2_DG0_I(ot_cur, 3), best_i), 0, 0);
                v_i32_st_tnsr_partial((int5){4, 0, 0, 0, 0}, out_toks, v_i32_sel_neq_i32_b(is_tree, 0, best_i, RD2_DG0_I(ot_cur, 4)), 0, 0);
                v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, prev_tok, best_i, 0, 0);
                return;
            }
            v_i32_st_tnsr_partial((int5){slot_s, 0, 0, 0, 0}, out_toks, best_i, 0, 0);
            const int64 next_prev = (slot_s == 2) ? v_i32_sel_neq_i32_b(is_tree, 0, RD2_DG0_I(ot_cur, 3), best_i) : best_i;
            v_i32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, prev_tok, next_prev, 0, 0);
            if (slot_s == 2) v_i32_st_tnsr_partial((int5){63, 0, 0, 0, 0}, part_idx, is_tree, 0, 0);
            return;
        }
    }

    // TP4 Mode 5: Pure-VPU 3-register Top-48 selection from 24*8=192 candidates (preserved bit-for-bit).
    if (mode == 5) {
        const int64 pos0 = (int64)read_lane_id_4b_b();
        const int64 pos1 = pos0 + 64;
        const int64 pos2 = pos0 + 128;

        float64 v0, v1, v2;
        int64 i0, i1, i2;
#define M5_PACK8(PBASE, VOUT, IOUT) do { \
            int5 c_ = {0, (PBASE), 0, 0, 0}; \
            const float64 r0_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j0_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 1; \
            const float64 r1_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j1_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 2; \
            const float64 r2_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j2_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 3; \
            const float64 r3_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j3_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 4; \
            const float64 r4_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j4_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 5; \
            const float64 r5_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j5_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 6; \
            const float64 r6_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j6_ = v_i32_ld_tnsr_b(c_, part_idx); c_[1] = (PBASE) + 7; \
            const float64 r7_ = v_f32_ld_tnsr_b(c_, part_val); const int64 j7_ = v_i32_ld_tnsr_b(c_, part_idx); \
            const float64 vd0_ = v_f32_sel_less_i32_b(pos0, 8, r0_, v_f32_mov_group_b(r1_, 0xffffffff, 63, 0)); \
            const float64 vd1_ = v_f32_sel_less_i32_b(pos0, 8, r2_, v_f32_mov_group_b(r3_, 0xffffffff, 63, 0)); \
            const float64 vd2_ = v_f32_sel_less_i32_b(pos0, 8, r4_, v_f32_mov_group_b(r5_, 0xffffffff, 63, 0)); \
            const float64 vd3_ = v_f32_sel_less_i32_b(pos0, 8, r6_, v_f32_mov_group_b(r7_, 0xffffffff, 63, 0)); \
            float64 va_ = v_f32_mov_dual_group_b(vd1_, 0xffffffff, 0, 1, MkWr(1, 1), vd0_); \
            va_ = v_f32_mov_dual_group_b(vd2_, 0xffffffff, 0, 2, MkWr(1, 1), va_); \
            (VOUT) = v_f32_mov_dual_group_b(vd3_, 0xffffffff, 0, 3, MkWr(1, 1), va_); \
            const int64 id0_ = v_i32_sel_less_i32_b(pos0, 8, j0_, v_i32_mov_group_b(j1_, 0xffffffff, 63, 0)); \
            const int64 id1_ = v_i32_sel_less_i32_b(pos0, 8, j2_, v_i32_mov_group_b(j3_, 0xffffffff, 63, 0)); \
            const int64 id2_ = v_i32_sel_less_i32_b(pos0, 8, j4_, v_i32_mov_group_b(j5_, 0xffffffff, 63, 0)); \
            const int64 id3_ = v_i32_sel_less_i32_b(pos0, 8, j6_, v_i32_mov_group_b(j7_, 0xffffffff, 63, 0)); \
            int64 ia_ = v_i32_mov_dual_group_b(id1_, 0xffffffff, 0, 1, MkWr(1, 1), id0_); \
            ia_ = v_i32_mov_dual_group_b(id2_, 0xffffffff, 0, 2, MkWr(1, 1), ia_); \
            (IOUT) = v_i32_mov_dual_group_b(id3_, 0xffffffff, 0, 3, MkWr(1, 1), ia_); \
        } while (0)
        M5_PACK8(0,  v0, i0);
        M5_PACK8(8,  v1, i1);
        M5_PACK8(16, v2, i2);
#undef M5_PACK8

        const int64 ok0 = v_i32_sel_geq_i32_b(i0, -1, v_i32_sel_less_i32_b(i0, 0x7ffffd, 1, 0), 0);
        const int64 ok1 = v_i32_sel_geq_i32_b(i1, -1, v_i32_sel_less_i32_b(i1, 0x7ffffd, 1, 0), 0);
        const int64 ok2 = v_i32_sel_geq_i32_b(i2, -1, v_i32_sel_less_i32_b(i2, 0x7ffffd, 1, 0), 0);
        int64 k0 = v_i32_sel_neq_i32_b(ok0, 0, ((i0 + 2) << 8) | pos0, (int64)0x7fffff00 | pos0);
        int64 k1 = v_i32_sel_neq_i32_b(ok1, 0, ((i1 + 2) << 8) | pos1, (int64)0x7fffff00 | pos1);
        int64 k2 = v_i32_sel_neq_i32_b(ok2, 0, ((i2 + 2) << 8) | pos2, (int64)0x7fffff00 | pos2);
        const float64 neg_inf = as_float64((int64)0xff800000);

#pragma loop_unroll(1)
        for (int p_out = 0; p_out < 6; ++p_out) {
            float64 row_v = (float64)0.0f;
            int64 row_i = (int64)0;
#pragma loop_unroll(1)
            for (int k_out = 0; k_out < 8; ++k_out) {
                const float64 mx = g2m_max64(v_f32_max_b(v_f32_max_b(v0, v1), v2));
                const int64 e0 = v_i32_sel_eq_f32_b(v0, mx, k0, 0x7fffffff);
                const int64 e1 = v_i32_sel_eq_f32_b(v1, mx, k1, 0x7fffffff);
                const int64 e2 = v_i32_sel_eq_f32_b(v2, mx, k2, 0x7fffffff);
                const int64 bk = g2m_min64_i32(v_i32_min_b(v_i32_min_b(e0, e1), e2));
                const int64 raw_id = v_i32_sel_less_i32_b(bk, 0x7fffff00, (bk >> 8) - 2, -1);
                v0 = v_f32_sel_eq_i32_b(k0, bk, neg_inf, v0);
                v1 = v_f32_sel_eq_i32_b(k1, bk, neg_inf, v1);
                v2 = v_f32_sel_eq_i32_b(k2, bk, neg_inf, v2);
                k0 = v_i32_sel_eq_i32_b(k0, bk, 0x7fffffff, k0);
                k1 = v_i32_sel_eq_i32_b(k1, bk, 0x7fffffff, k1);
                k2 = v_i32_sel_eq_i32_b(k2, bk, 0x7fffffff, k2);
                row_v = v_f32_sel_eq_i32_b(pos0, k_out, mx, row_v);
                row_i = v_i32_sel_eq_i32_b(pos0, 32 + k_out, raw_id, row_i);
            }
            const int64 row_out = v_i32_sel_less_i32_b(pos0, 32, as_int64(row_v), row_i);
            int5 oc = {0, p_out, 0, 0, 0};
            v_i32_st_tnsr(oc, out_toks, row_out);
        }
        return;
    }

    const int K_cand = get_dim_size(cand_ids, 0);
    int loaded_b = -1;

    if (mode == 2) {
        // FP8_143 (U8, uniform positive scale=32) candidate rescoring: preserved bit-for-bit.
        for (int pp = start[0]; pp < end[0]; ++pp) {
            const int b = pp / 24;
            const int p = pp - b * 24;
            if (b != loaded_b) {
                int5 hc0 = {0, b, 0, 0, 0};
                int5 hc1 = {128, b, 0, 0, 0};
                for (int k = 0; k < 20; ++k) {
                    const int d0 = k << 8;
                    hc0[0] = d0;
                    hc1[0] = d0 + 128;
                    const float64_pair_t ha = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc0, h_corr, SW_L0CS));
                    const float64_pair_t hb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(hc1, h_corr, SW_L0CS));
                    h_loc[2 * k]     = v_convert_f32_to_bf16_all_b(g2m_nat_to_eo(ha.v1, hb.v1));
                    h_loc[2 * k + 1] = v_convert_f32_to_bf16_all_b(g2m_nat_to_eo(ha.v2, hb.v2));
                }
                loaded_b = b;
            }

            const int c_beg = (K_cand * p) / 24;
            const int c_end = (K_cand * (p + 1)) / 24;
            float64 bv = (float64)(-1.0e30f);
            int64 bi = (int64)0x7fffffff;

#pragma loop_unroll(1)
            for (int c = c_beg; c < c_end; ++c) {
                int5 cc = {c, slot_s, b, 0, 0};
                const int tid = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_ids));
                float128 a0 = {0}, a1 = {0};
                int5 wc = {0, tid, 0, 0, 0};
                wc[0] = 0;   uchar256 w0 = v_u8_ld_tnsr_b(wc, head_w, SW_L0CS);
                wc[0] = 256; uchar256 w1 = v_u8_ld_tnsr_b(wc, head_w, SW_L0CS);
#pragma loop_unroll(1)
                for (int k = 0; k < 18; k += 2) {
                    wc[0] = (k + 2) << 8; const uchar256 wn0 = v_u8_ld_tnsr_b(wc, head_w, SW_L0CS);
                    wc[0] = (k + 3) << 8; const uchar256 wn1 = v_u8_ld_tnsr_b(wc, head_w, SW_L0CS);
                    const bfloat128_pair_t p0 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w0));
                    const bfloat128_pair_t p1 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w1));
                    a0 = v_bf16_mac_acc32_b(h_loc[2 * k],     p0.v1, a0, 0);
                    a1 = v_bf16_mac_acc32_b(h_loc[2 * k + 1], p0.v2, a1, 0);
                    a0 = v_bf16_mac_acc32_b(h_loc[2 * k + 2], p1.v1, a0, 0);
                    a1 = v_bf16_mac_acc32_b(h_loc[2 * k + 3], p1.v2, a1, 0);
                    w0 = wn0;
                    w1 = wn1;
                }
                const bfloat128_pair_t p0 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w0));
                const bfloat128_pair_t p1 = v_convert_f8_to_bf16_all_b(*((minifloat256*)&w1));
                a0 = v_bf16_mac_acc32_b(h_loc[36], p0.v1, a0, 0);
                a1 = v_bf16_mac_acc32_b(h_loc[37], p0.v2, a1, 0);
                a0 = v_bf16_mac_acc32_b(h_loc[38], p1.v1, a0, 0);
                a1 = v_bf16_mac_acc32_b(h_loc[39], p1.v2, a1, 0);

                const float64 sc = g2m_sum64((a0.v1 + a1.v1) + (a0.v2 + a1.v2));
                const int64 tid_v = (int64)tid;
                const float64 ov = bv;
                bv = v_f32_sel_grt_f32_b(sc, ov, sc, ov);
                bi = v_i32_sel_grt_f32_b(sc, ov, tid_v, bi);
            }

            int5 oc = {0, p, b, 0, 0};
            v_f32_st_tnsr(oc, part_val, bv);
            v_i32_st_tnsr(oc, part_idx, bi);
        }
        return;
    }

    // mode == 0: BF16 candidate rescoring (preserved bit-for-bit).
    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int b = pp / 24;
        const int p = pp - b * 24;
        if (b != loaded_b) {
            int5 hc = {0, b, 0, 0, 0};
            for (int k = 0; k < 40; ++k) {
                hc[0] = k << 7;
                h_loc[k] = v_bf16_ld_tnsr_b(hc, h_corr, SW_L0CS);
            }
            loaded_b = b;
        }

        const int c_beg = (K_cand * p) / 24;
        const int c_end = (K_cand * (p + 1)) / 24;
        float64 bv = (float64)(-1.0e30f);
        int64 bi = (int64)0x7fffffff;

#pragma loop_unroll(1)
        for (int c = c_beg; c < c_end; ++c) {
            int5 cc = {c, slot_s, b, 0, 0};
            const int tid = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_ids));
            float128 a0 = {0}, a1 = {0};
            int5 wc = {0, tid, 0, 0, 0};
            wc[0] = 0;   bfloat128 w0 = v_bf16_ld_tnsr_b(wc, head_w, SW_L0CS);
            wc[0] = 128; bfloat128 w1 = v_bf16_ld_tnsr_b(wc, head_w, SW_L0CS);
#pragma loop_unroll(1)
            for (int k = 0; k < 38; k += 2) {
                wc[0] = (k + 2) << 7; const bfloat128 wn0 = v_bf16_ld_tnsr_b(wc, head_w, SW_L0CS);
                wc[0] = (k + 3) << 7; const bfloat128 wn1 = v_bf16_ld_tnsr_b(wc, head_w, SW_L0CS);
                a0 = v_bf16_mac_acc32_b(h_loc[k],     w0, a0, 0);
                a1 = v_bf16_mac_acc32_b(h_loc[k + 1], w1, a1, 0);
                w0 = wn0;
                w1 = wn1;
            }
            a0 = v_bf16_mac_acc32_b(h_loc[38], w0, a0, 0);
            a1 = v_bf16_mac_acc32_b(h_loc[39], w1, a1, 0);

            const float64 sc = g2m_sum64((a0.v1 + a1.v1) + (a0.v2 + a1.v2));
            const int64 tid_v = (int64)tid;
            const float64 ov = bv;
            bv = v_f32_sel_grt_f32_b(sc, ov, sc, ov);
            bi = v_i32_sel_grt_f32_b(sc, ov, tid_v, bi);
        }

        int5 oc = {0, p, b, 0, 0};
        v_f32_st_tnsr(oc, part_val, bv);
        v_i32_st_tnsr(oc, part_idx, bi);
    }
}
