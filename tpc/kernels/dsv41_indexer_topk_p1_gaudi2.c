// DSV4.1f CSA2 Indexer Top-K Stage 1 (Two-Regime Zero-Spill VLM Top-K + 24-TPC Pigeonhole Bounds + L20 Block-Max).
// Table-free (0 LOOKUP, 0 CALC_FP_SPECIAL), 100% deterministic ascending tie-break.
//
// Regime 1 (mode == 2, N_eff <= 32,896 — 100% of L24..36 @ all lengths, L2/8/14 @ <=64K, L20 @ <=32K):
//   - phase == 0: All 24 TPCs compute cand_bmax (if L20 >16K); worker p==0 loads ALL N_eff ordered u16 keys into
//     k16_buf[252] + 5 VRF tail registers (0 HBM spills up to 32,896!), runs ONE 16-pass 128-wide VPU binary search
//     for global thr16, packs [gt, eq] bitmaps into tmp_val[0..2 & 4..6], and writes per-worker eq_prefix to tmp_cnt[10,p,t].
//   - phase == 1: All 24 TPCs scan ONLY their 1/24 tile slice of bitmaps (0 scores loads!), resolve cand_blocks ONLY for
//     the ~21 final winners, and emit disjoint winner indices to tmp_idx[:, p, t] + count to tmp_cnt[0, p, t].
//   - Stage 2 (indexer_topk) skips Top-512 merge 100% and simply concatenates the 512 winners into c_idxs!
//
// Regime 2 (mode == 0, N_eff > 32,896 — L20 @ 64K..512K, L2/8/14 @ 128K..512K):
//   - phase == 0: All 24 TPCs load their 1/24 slice into k16_buf[0..nt16-1], compute 3 Pigeonhole quantiles
//     (q_22, q_64, q_512) -> tmp_cnt[10..12, p, t], pack local sel_mask, and on L20 >213K also pack 8-key block maxes
//     in VRF -> k16_buf[224..251] to compute exact 24-TPC block-max bounds (qb_86, qb_256) -> tmp_cnt[13..14, p, t]!
//   - phase == 1: All 24 TPCs compute global Pigeonhole lower bound T_lb = max(min(q_22), 8th(q_64), max(q_512)) locally
//     and filter winners by k16 >= T_lb, cutting Stage 2 merge candidates ~15x (12,288 -> ~650-900) with exact F32 merge!
//
// Tensors (TPC dim 0 fastest):
//   scores      f32 [max_cmp_pad, T]
//   pos_buf     i32 [1 or T]
//   cand_blocks i32 [2048, T]
//   cand_cnt    i32 [64, T]
//   cand_bmax   f32 [max_blocks_pad, T]
//   tmp_val     f32 [512, 24, T]
//   tmp_idx     i32 [512, 24, T]
//   tmp_cnt     i32 [64, 24, T]
// Index space: [24 * T].
// Params: ratio (2 or 1), is_prefill (0 or 1), cand_mode (0/1/2), topk (512), cand_topk_blocks (2048), phase (0 or 1).
#include "g2m_math_gaudi2.h"

#define NEG_INF_KEY (-2147483640)
#define POS_INF_KEY ( 2147483640)
#define INT_MIN_KEY (-2147483647 - 1)
#define MAX_TILES16 252  // 252 * 256 B = 64,512 B VLM (+ 5 VRF tail regs => 32,896 keys in Regime 1, 774K in Regime 2!)
#define BMAX_OFF    224  // k16_buf[224..251] = 28 tiles (3,584 blocks/TPC => 86,016 blocks = 688K ctx on L20!)
#define BMAX_SLOTS  28
#define BMAX_OFF2   208  // k16_buf[208..251] = 44 tiles in use_bm2 (5,632 blocks/TPC => 135,168 blocks = 1.08M ctx on L20!)
#define BMAX_SLOTS2 44
#define MAX_R1_KEYS 32896
#define MAX_R1_EXT_KEYS 65536  // 256 * 256-wide uchar256 hi8+lo8 VLM exact u16 Regime-1 (erases >64K Regime-2 cliff!)

static inline uint64 g2m_ord_u16_min256(float64 raw) {
    const uint64 u = g2m_f32_to_ord_u16(raw);
    return v_u32_sel_geq_u32_b(u, 256u, u, 256u);
}

__local__ ushort128 k16_buf[MAX_TILES16];
__local__ unsigned int p1_masks[1024];  // 1024 u32 = 4.0 KiB SLM (covers full 512-word gt + 512-word eq in use_bm2!)
__local__ unsigned int wnz_slm[32];     // 128 B SLM: [0..15]=wnz_gt, [16..31]=wnz_eq (avoids tpc-clang Alloca Globalizer!)
__local__ int cs_slm[8];                // 32 B SLM: 4-way HBM MLP gather index staging
__local__ volatile int topk_slm[1];     // 4 B SLM barrier: prevents LICM hoisting splat(topk) -> 0 compiler VLM spills!
__local__ uchar256 sh_vlm[5];  // sh4, sh2, sh1, sh_mod2, sh_mod4 in explicit VLM -> 0 compiler VLM spills!

#define FIND_THR16_VLM_3(BASE, NT16, K0, K1, K2, O0, O1, O2) do { \
    ushort128 th0_ = (ushort128)0, th1_ = (ushort128)0, th2_ = (ushort128)0; \
    _Pragma("loop_unroll(1)") \
    for (int bit_ = 15; bit_ >= 0; --bit_) { \
        const ushort128 tr0_ = th0_ | (ushort128)(1u << bit_); \
        const ushort128 tr1_ = th1_ | (ushort128)(1u << bit_); \
        const ushort128 tr2_ = th2_ | (ushort128)(1u << bit_); \
        short128 a0_ = 0, a1_ = 0, b0_ = 0, b1_ = 0, c0_ = 0, c1_ = 0; \
        int ti_ = 0; \
        _Pragma("loop_unroll(1)") \
        for (; ti_ + 2 <= (NT16); ti_ += 2) { \
            const ushort128 u0_ = k16_buf[(BASE) + ti_ + 0]; \
            const ushort128 u1_ = k16_buf[(BASE) + ti_ + 1]; \
            a0_ = v_i16_add_vb(a0_, 1, 0, a0_, v_u16_cmp_geq_b(u0_, tr0_), 0); \
            b0_ = v_i16_add_vb(b0_, 1, 0, b0_, v_u16_cmp_geq_b(u0_, tr1_), 0); \
            c0_ = v_i16_add_vb(c0_, 1, 0, c0_, v_u16_cmp_geq_b(u0_, tr2_), 0); \
            a1_ = v_i16_add_vb(a1_, 1, 0, a1_, v_u16_cmp_geq_b(u1_, tr0_), 0); \
            b1_ = v_i16_add_vb(b1_, 1, 0, b1_, v_u16_cmp_geq_b(u1_, tr1_), 0); \
            c1_ = v_i16_add_vb(c1_, 1, 0, c1_, v_u16_cmp_geq_b(u1_, tr2_), 0); \
        } \
        short128 a_ = a0_ + a1_, b_ = b0_ + b1_, c_ = c0_ + c1_; \
        if (ti_ < (NT16)) { \
            const ushort128 u_ = k16_buf[(BASE) + ti_]; \
            a_ = v_i16_add_vb(a_, 1, 0, a_, v_u16_cmp_geq_b(u_, tr0_), 0); \
            b_ = v_i16_add_vb(b_, 1, 0, b_, v_u16_cmp_geq_b(u_, tr1_), 0); \
            c_ = v_i16_add_vb(c_, 1, 0, c_, v_u16_cmp_geq_b(u_, tr2_), 0); \
        } \
        const uint64 ca_ = as_uint64(g2m_sum128_i16(a_)); \
        const uint64 cb_ = as_uint64(g2m_sum128_i16(b_)); \
        const uint64 cc_ = as_uint64(g2m_sum128_i16(c_)); \
        th0_ = v_u16_sel_geq_u16_b(convert_uint128_to_ushort128((uint128){ca_, ca_}, SW_LINEAR), (unsigned short)(K0), tr0_, th0_); \
        th1_ = v_u16_sel_geq_u16_b(convert_uint128_to_ushort128((uint128){cb_, cb_}, SW_LINEAR), (unsigned short)(K1), tr1_, th1_); \
        th2_ = v_u16_sel_geq_u16_b(convert_uint128_to_ushort128((uint128){cc_, cc_}, SW_LINEAR), (unsigned short)(K2), tr2_, th2_); \
    } \
    (O0) = th0_; (O1) = th1_; (O2) = th2_; \
} while (0)

#define FIND_THR16_VLM_2(BASE, NT16, K0, K1, O0, O1) do { \
    ushort128 th0_ = (ushort128)0, th1_ = (ushort128)0; \
    _Pragma("loop_unroll(1)") \
    for (int bit_ = 15; bit_ >= 0; --bit_) { \
        const ushort128 tr0_ = th0_ | (ushort128)(1u << bit_); \
        const ushort128 tr1_ = th1_ | (ushort128)(1u << bit_); \
        short128 a0_ = 0, a1_ = 0, b0_ = 0, b1_ = 0; \
        int ti_ = 0; \
        _Pragma("loop_unroll(1)") \
        for (; ti_ + 2 <= (NT16); ti_ += 2) { \
            const ushort128 u0_ = k16_buf[(BASE) + ti_ + 0]; \
            const ushort128 u1_ = k16_buf[(BASE) + ti_ + 1]; \
            a0_ = v_i16_add_vb(a0_, 1, 0, a0_, v_u16_cmp_geq_b(u0_, tr0_), 0); \
            b0_ = v_i16_add_vb(b0_, 1, 0, b0_, v_u16_cmp_geq_b(u0_, tr1_), 0); \
            a1_ = v_i16_add_vb(a1_, 1, 0, a1_, v_u16_cmp_geq_b(u1_, tr0_), 0); \
            b1_ = v_i16_add_vb(b1_, 1, 0, b1_, v_u16_cmp_geq_b(u1_, tr1_), 0); \
        } \
        short128 a_ = a0_ + a1_, b_ = b0_ + b1_; \
        if (ti_ < (NT16)) { \
            const ushort128 u_ = k16_buf[(BASE) + ti_]; \
            a_ = v_i16_add_vb(a_, 1, 0, a_, v_u16_cmp_geq_b(u_, tr0_), 0); \
            b_ = v_i16_add_vb(b_, 1, 0, b_, v_u16_cmp_geq_b(u_, tr1_), 0); \
        } \
        const uint64 ca_ = as_uint64(g2m_sum128_i16(a_)); \
        const uint64 cb_ = as_uint64(g2m_sum128_i16(b_)); \
        th0_ = v_u16_sel_geq_u16_b(convert_uint128_to_ushort128((uint128){ca_, ca_}, SW_LINEAR), (unsigned short)(K0), tr0_, th0_); \
        th1_ = v_u16_sel_geq_u16_b(convert_uint128_to_ushort128((uint128){cb_, cb_}, SW_LINEAR), (unsigned short)(K1), tr1_, th1_); \
    } \
    (O0) = th0_; (O1) = th1_; \
} while (0)

static inline int64 thr16_to_i64(ushort128 thr16) {
    const uint128 t32 = convert_ushort128_to_uint128(thr16, SW_LINEAR);
    return *((const int64*)&t32.v1);
}

static inline float64 compute_bmax8(float64 sv, uchar256 sh4, uchar256 sh2, uchar256 sh1, uchar256 sh_mod2,
                                    int64 l8_i, int swap_g) {
    float64 bm = sv;
    bm = v_f32_max_b(bm, v_f32_shuffle_b(bm, sh4, 0, bm));
    bm = v_f32_max_b(bm, v_f32_shuffle_b(bm, sh2, 0, bm));
    bm = v_f32_max_b(bm, v_f32_shuffle_b(bm, sh1, 0, bm));
    const float64 bm_sw = v_f32_mov_group_b(bm, 0xffffffff, swap_g, bm);
    const float64 t01 = v_f32_sel_eq_i32_b(l8_i, 1, bm_sw, bm);
    const float64 t01r = v_f32_shuffle_b(t01, sh_mod2, 0, t01);
    const float64 d1 = v_f32_mov_dual_group_all_b(t01r, 0xffffffff, 1, 0, 0, 0, MkWrA(1, 0, 0, 0), 0);
    const float64 d2 = v_f32_mov_dual_group_all_b(t01r, 0xffffffff, 2, 0, 0, 0, MkWrA(1, 0, 0, 0), 0);
    const float64 d3 = v_f32_mov_dual_group_all_b(t01r, 0xffffffff, 3, 0, 0, 0, MkWrA(1, 0, 0, 0), 0);
    return v_f32_sel_less_i32_b(l8_i, 2, t01r,
           v_f32_sel_less_i32_b(l8_i, 4, d1,
           v_f32_sel_less_i32_b(l8_i, 6, d2, d3)));
}

static inline float64 bcast_lane64_f32_nosw(float64 v, int swap_g, int lane64) {
    const float64 src = ((lane64 & 8) != 0) ? v_f32_mov_group_b(v, 0xffffffff, swap_g, v) : v;
    const uchar256 mask = (unsigned char)(0x80 | (lane64 & 7));
    const float64 sh = v_f32_shuffle_b(src, mask, 0, src);
    const int dg = (lane64 >> 4) & 3;
    if (dg == 0) return v_f32_mov_dual_group_all_b(sh, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    if (dg == 1) return v_f32_mov_dual_group_all_b(sh, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    if (dg == 2) return v_f32_mov_dual_group_all_b(sh, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    return              v_f32_mov_dual_group_all_b(sh, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

void main(tensor scores, tensor pos_buf, tensor cand_blocks, tensor cand_cnt, tensor cand_bmax,
          tensor tmp_val, tensor tmp_idx, tensor tmp_cnt,
          int ratio, int is_prefill, int cand_mode, int topk, int cand_topk_blocks, int phase)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(tmp_val, 2);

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
    const int64 grp_id = lane_id >> 3;
    const uint64 l8 = lanes_u & 7;
    const int64 l8_i = (int64)l8;
    const uint64 g1_bit = (lanes_u & 8) << 2;
    const uint64 u4 = ((l8 ^ 4) | g1_bit | 0x80) * 0x01010101;
    const uint64 u2 = ((l8 ^ 2) | g1_bit | 0x80) * 0x01010101;
    const uint64 u1 = ((l8 ^ 1) | g1_bit | 0x80) * 0x01010101;
    const uint64 u_mod2 = ((l8 & 1) | g1_bit | 0x80) * 0x01010101;
    const uint64 u_mod4 = ((l8 & 3) | g1_bit | 0x80) * 0x01010101;
    sh_vlm[0] = *((uchar256*)&u4);
    sh_vlm[1] = *((uchar256*)&u2);
    sh_vlm[2] = *((uchar256*)&u1);
    sh_vlm[3] = *((uchar256*)&u_mod2);
    sh_vlm[4] = *((uchar256*)&u_mod4);
    topk_slm[0] = topk;
    const int64 quad_id = lane_id >> 2;
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    int p1_cached_t = -1;
    int p1_cached_mode = 0;
    int p1_cached_gt_tot = 0;
    int p1_cached_n_blk = -1;
    int p1_cached_clen = 0;
    int p1_cached_clen_act = 0;
    int p1_cached_gt_act = is_gen_tree;
    int p1_cached_gt_pos0 = gt_pos0_c1;
    int p1_cached_tlb_t = -1;
    unsigned int p1_cached_tlb = 0u;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / 24;
        const int p = pp - t * 24;

        const int cm = cand_mode & 0xff;
        const int stream_mode = ((cand_mode & 0x200) != 0);
        // Post-9C L4-1: For streaming mode (L20 65K+ segments) at T < 24 (C1 decode), route
        // 32,896 < N_eff <= 65,536 to 24-TPC Regime 2 (use_vlm=1) instead of single-core (p==0)
        // Regime 1-EXT. Non-streaming (!stream_mode, L2/8/14) stays on Regime 1-EXT because P=1
        // keeps topk merge at ~23 us vs ~69-103 us for P=24 (50 MHz silicon Gantt proven).
        // Preserves Prefill (T >= 64) and Track B (B4/B8, T in {24, 48}) 100% unchanged.
        const int allow_r1_ext = stream_mode ? (T >= 24) : ((cand_mode & 0x100) == 0);
        const int seg_idx = stream_mode ? ((cand_mode >> 16) & 0xff) : 0;
        const int k_seg = seg_idx << 16;
        int clen;
        int clen_act;
        int gt_act = p1_cached_gt_act;
        int gt_pos0 = p1_cached_gt_pos0;
        if (t == p1_cached_t) {
            clen = p1_cached_clen;
            clen_act = p1_cached_clen_act;
        } else {
            int cmp_len = cmp_len_base;
            int cmp_act = cmp_len_base;
            gt_act = is_gen_tree;
            gt_pos0 = gt_pos0_c1;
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
            p1_cached_clen = clen;
            p1_cached_clen_act = clen_act;
            p1_cached_gt_act = gt_act;
            p1_cached_gt_pos0 = gt_pos0;
            p1_cached_t = t;
            p1_cached_n_blk = -2;
            p1_cached_mode = -1;
        }

        if (phase == 0) {
            int need_bmax = 0;
            int num_blocks = 0;
            if (cm == 1) {
                const int clen_blk = (gt_act && ratio == 1) ? clen_act : clen;
                num_blocks = (clen_blk > 0) ? ((clen_blk + 7) >> 3) : 0;
                if (num_blocks <= cand_topk_blocks) {
                    if (p == 0 && seg_idx == 0 && (!gt_act || ((clen + 7) >> 3) <= cand_topk_blocks)) {
                        int5 cc = {0, t, 0, 0, 0};
                        v_i32_st_tnsr_partial(cc, cand_cnt, (int64)(-1), 0, 0);
                    }
                } else {
                    need_bmax = 1;
                }
            }
            int N_eff = clen;
            int N_valid = clen;
            if (stream_mode) {
                const int rem_k = clen - k_seg;
                const int seg_len = (rem_k <= 0) ? 0 : ((rem_k < 65536) ? rem_k : 65536);
                if (seg_len <= 0) {
                    if (p == 0) {
                        int5 mc = {5, 0, t, 0, 0};
                        v_i32_st_tnsr_partial(mc, tmp_cnt, (int64)4, 0, 0);  // mode == 4: SEG_EMPTY
                    }
                    continue;
                }
                N_eff = seg_len;
                N_valid = seg_len;
                if (seg_len <= topk) {
                    const int nvec_t = (seg_len + 63) >> 6;
                    const int v0_t = (nvec_t * p) / 24;
                    const int v1_t = (nvec_t * (p + 1)) / 24;
                    const int nv_t = v1_t - v0_t;
                    if (need_bmax && nv_t > 0) {
                        const uchar256 sh4 = sh_vlm[0], sh2 = sh_vlm[1], sh1 = sh_vlm[2], sh_mod2 = sh_vlm[3];
                        for (int i = 0; i < nv_t; ++i) {
                            const int j_base = (v0_t + i) << 6;
                            int5 sc = {j_base, t, 0, 0, 0};
                            const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                            const float64 sv = v_f32_sel_less_i32_b(lane_id + j_base, seg_len, raw, (float64)(-1.0e30f));
                            const float64 m8 = compute_bmax8(sv, sh4, sh2, sh1, sh_mod2, l8_i, swap_g);
                            int5 bc = {(v0_t + i) << 3, t, 0, 0, 0};
                            v_f32_st_tnsr_partial(bc, cand_bmax, m8, 7, 0);
                        }
                    }
                    if (p == 0) {
                        int5 mc = {5, 0, t, 0, 0};
                        v_i32_st_tnsr_partial(mc, tmp_cnt, (int64)3, 0, 0);  // mode == 3: TAIL_ALL
                    }
                    continue;
                }
            } else {
                if (clen_act <= topk) continue;

                int n_blk_pruned = -1;
                if (cm == 2) {
                    int5 cc = {0, t, 0, 0, 0};
                    n_blk_pruned = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
                }
                const int pruned = (n_blk_pruned >= 0);
                const int clen_v = (gt_act && ratio == 1) ? clen_act : clen;
                N_eff = pruned ? (n_blk_pruned << 3) : clen;
                N_valid = (pruned && n_blk_pruned > 0)
                              ? (((n_blk_pruned - 1) << 3) + (((clen_v - 1) & 7) + 1))
                              : N_eff;
            }
            const int nvec = (N_eff + 63) >> 6;
            const int v0 = (nvec * p) / 24;
            const int v1 = (nvec * (p + 1)) / 24;
            const int nv = v1 - v0;

            // =========================================================================================
            // STREAMING FILTER (mode == 5): non-final seg_idx > 0 -> 24-slice parallel single-pass (score > T_run)!
            // 100% exact: any key in seg >= 1 with score <= min(R) loses both value & ascending tie-break.
            // Final segment (cand_mode & 0x400) uses fast Regime 1/1-EXT because causal recency can have >512 beats/slice.
            // =========================================================================================
            if (stream_mode && seg_idx > 0 && ((cand_mode & 0x400) == 0)) {
                int5 trc = {21, t, 0, 0, 0};
                const float T_run = s_f32_ld_g((__global__ float*)gen_addr(trc, cand_cnt));
                const float64 thr_v = (float64)T_run;
                const uint64 bit32_u = ((uint64)1u) << (lanes_u & 31u);
                int64 cnt_acc = (int64)0;
                int64 bm0 = (int64)0;
                int64 bm1 = (int64)0;
                uint64 vnz0 = (uint64)0u;
                uint64 vnz1 = (uint64)0u;
                const uchar256 sh4 = sh_vlm[0], sh2 = sh_vlm[1], sh1 = sh_vlm[2], sh_mod2 = sh_vlm[3];
                int i = 0;
#pragma loop_unroll(1)
                for (; i + 2 <= nv; i += 2) {
                    const int j0 = (v0 + i) << 6;
                    const int j1 = (v0 + i + 1) << 6;
                    int5 s0 = {j0, t, 0, 0, 0};
                    int5 s1 = {j1, t, 0, 0, 0};
                    const float64 r0 = v_f32_ld_tnsr_b(s0, scores, SW_L0CS);
                    const float64 r1 = v_f32_ld_tnsr_b(s1, scores, SW_L0CS);
                    const bool64 val0 = v_i32_cmp_less_b(lane_id + j0, N_valid);
                    const bool64 val1 = v_i32_cmp_less_b(lane_id + j1, N_valid);
                    if (need_bmax) {
                        const float64 sv0 = v_f32_mov_vb(r0, 0, (float64)(-1.0e30f), val0, 0);
                        const float64 sv1 = v_f32_mov_vb(r1, 0, (float64)(-1.0e30f), val1, 0);
                        int5 bc0 = {(v0 + i) << 3, t, 0, 0, 0};
                        v_f32_st_tnsr_partial(bc0, cand_bmax, compute_bmax8(sv0, sh4, sh2, sh1, sh_mod2, l8_i, swap_g), 7, 0);
                        bc0[0] = (v0 + i + 1) << 3;
                        v_f32_st_tnsr_partial(bc0, cand_bmax, compute_bmax8(sv1, sh4, sh2, sh1, sh_mod2, l8_i, swap_g), 7, 0);
                    }
                    const bool64 gt0 = val0 & v_f32_cmp_grt_b(r0, thr_v);
                    const bool64 gt1 = val1 & v_f32_cmp_grt_b(r1, thr_v);
                    cnt_acc = v_i32_add_vb(cnt_acc, 1, 0, cnt_acc, gt0, 0);
                    cnt_acc = v_i32_add_vb(cnt_acc, 1, 0, cnt_acc, gt1, 0);
                    {
                        const uint64 gb = v_u32_mov_vb(bit32_u, 0, (uint64)0u, gt0, 0);
                        const int64 mp = g2m_or32_pair_i32(*((const int64*)&gb));
                        const int64 wl = v_i32_mov_dual_group_all_b(mp, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                        const int64 wh = v_i32_mov_dual_group_all_b(mp, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                        const bool64 nz = v_i32_cmp_neq_b(wl | wh, 0);
                        if (i < 32) {
                            bm0 = v_i32_sel_eq_i32_b(lane_id, (i << 1), wl, bm0);
                            bm0 = v_i32_sel_eq_i32_b(lane_id, (i << 1) + 1, wh, bm0);
                            vnz0 = v_u32_or_vb(vnz0, 1u << i, 0, vnz0, nz, 0);
                        } else {
                            const int ii = i - 32;
                            bm1 = v_i32_sel_eq_i32_b(lane_id, (ii << 1), wl, bm1);
                            bm1 = v_i32_sel_eq_i32_b(lane_id, (ii << 1) + 1, wh, bm1);
                            vnz1 = v_u32_or_vb(vnz1, 1u << ii, 0, vnz1, nz, 0);
                        }
                    }
                    {
                        const int i1 = i + 1;
                        const uint64 gb = v_u32_mov_vb(bit32_u, 0, (uint64)0u, gt1, 0);
                        const int64 mp = g2m_or32_pair_i32(*((const int64*)&gb));
                        const int64 wl = v_i32_mov_dual_group_all_b(mp, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                        const int64 wh = v_i32_mov_dual_group_all_b(mp, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                        const bool64 nz = v_i32_cmp_neq_b(wl | wh, 0);
                        if (i1 < 32) {
                            bm0 = v_i32_sel_eq_i32_b(lane_id, (i1 << 1), wl, bm0);
                            bm0 = v_i32_sel_eq_i32_b(lane_id, (i1 << 1) + 1, wh, bm0);
                            vnz0 = v_u32_or_vb(vnz0, 1u << i1, 0, vnz0, nz, 0);
                        } else {
                            const int ii = i1 - 32;
                            bm1 = v_i32_sel_eq_i32_b(lane_id, (ii << 1), wl, bm1);
                            bm1 = v_i32_sel_eq_i32_b(lane_id, (ii << 1) + 1, wh, bm1);
                            vnz1 = v_u32_or_vb(vnz1, 1u << ii, 0, vnz1, nz, 0);
                        }
                    }
                }
                if (i < nv) {
                    const int j0 = (v0 + i) << 6;
                    int5 s0 = {j0, t, 0, 0, 0};
                    const float64 r0 = v_f32_ld_tnsr_b(s0, scores, SW_L0CS);
                    const bool64 val0 = v_i32_cmp_less_b(lane_id + j0, N_valid);
                    if (need_bmax) {
                        const float64 sv0 = v_f32_mov_vb(r0, 0, (float64)(-1.0e30f), val0, 0);
                        int5 bc0 = {(v0 + i) << 3, t, 0, 0, 0};
                        v_f32_st_tnsr_partial(bc0, cand_bmax, compute_bmax8(sv0, sh4, sh2, sh1, sh_mod2, l8_i, swap_g), 7, 0);
                    }
                    const bool64 gt0 = val0 & v_f32_cmp_grt_b(r0, thr_v);
                    cnt_acc = v_i32_add_vb(cnt_acc, 1, 0, cnt_acc, gt0, 0);
                    const uint64 gb = v_u32_mov_vb(bit32_u, 0, (uint64)0u, gt0, 0);
                    const int64 mp = g2m_or32_pair_i32(*((const int64*)&gb));
                    const int64 wl = v_i32_mov_dual_group_all_b(mp, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                    const int64 wh = v_i32_mov_dual_group_all_b(mp, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                    const bool64 nz = v_i32_cmp_neq_b(wl | wh, 0);
                    if (i < 32) {
                        bm0 = v_i32_sel_eq_i32_b(lane_id, (i << 1), wl, bm0);
                        bm0 = v_i32_sel_eq_i32_b(lane_id, (i << 1) + 1, wh, bm0);
                        vnz0 = v_u32_or_vb(vnz0, 1u << i, 0, vnz0, nz, 0);
                    } else {
                        const int ii = i - 32;
                        bm1 = v_i32_sel_eq_i32_b(lane_id, (ii << 1), wl, bm1);
                        bm1 = v_i32_sel_eq_i32_b(lane_id, (ii << 1) + 1, wh, bm1);
                        vnz1 = v_u32_or_vb(vnz1, 1u << ii, 0, vnz1, nz, 0);
                    }
                }
                const int64 cnt_tot = g2m_sum64_i32(cnt_acc);
                int5 vc = {0, p, t, 0, 0};
                v_f32_st_tnsr(vc, tmp_val, as_float64(bm0));
                vc[0] = 64;
                v_f32_st_tnsr(vc, tmp_val, as_float64(bm1));
                int64 meta = cnt_tot;
                meta = v_i32_sel_eq_i32_b(lane_id, 1, *((const int64*)&vnz0), meta);
                meta = v_i32_sel_eq_i32_b(lane_id, 2, *((const int64*)&vnz1), meta);
                meta = v_i32_sel_eq_i32_b(lane_id, 5, (int64)((p == 0) ? 5 : 0), meta);
                int5 mc = {0, p, t, 0, 0};
                v_i32_st_tnsr_partial(mc, tmp_cnt, meta, 7, 0);
                continue;
            }

            // =========================================================================================
            // REGIME 1 (mode == 2): N_eff <= 32,896 -> Single-Stage Global VLM Threshold + Direct Emit!
            // =========================================================================================
            if (N_eff <= MAX_R1_KEYS) {
                if (need_bmax && nv > 0) {
                    const uchar256 sh4 = sh_vlm[0], sh2 = sh_vlm[1], sh1 = sh_vlm[2], sh_mod2 = sh_vlm[3];
                    for (int i = 0; i < nv; ++i) {
                        const int j_base = (v0 + i) << 6;
                        int5 sc = {j_base, t, 0, 0, 0};
                        const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                        const float64 sv = v_f32_sel_less_i32_b(lane_id + j_base, N_valid, raw, (float64)(-1.0e30f));
                        const float64 m8 = compute_bmax8(sv, sh4, sh2, sh1, sh_mod2, l8_i, swap_g);
                        int5 bc = {(v0 + i) << 3, t, 0, 0, 0};
                        v_f32_st_tnsr_partial(bc, cand_bmax, m8, 7, 0);
                    }
                }
                if (p != 0) continue;

                const int nt16_all = (nvec + 1) >> 1;
                const int n_vlm = (nt16_all < MAX_TILES16) ? nt16_all : MAX_TILES16;
                ushort128 ex0 = (ushort128)0, ex1 = (ushort128)0, ex2 = (ushort128)0;
                ushort128 ex3 = (ushort128)0, ex4 = (ushort128)0;

                // 4-wide HBM MLP load (4 score vectors in flight -> cuts HBM load latency stalls!)
                int ti_l = 0;
#pragma loop_unroll(1)
                for (; ti_l + 2 <= n_vlm && ((ti_l + 2) << 1) <= nvec; ti_l += 2) {
                    const int j0 = (ti_l << 7);
                    int5 s0 = {j0,       t, 0, 0, 0};
                    int5 s1 = {j0 +  64, t, 0, 0, 0};
                    int5 s2 = {j0 + 128, t, 0, 0, 0};
                    int5 s3 = {j0 + 192, t, 0, 0, 0};
                    const float64 r0 = v_f32_ld_tnsr_b(s0, scores, SW_L0CS);
                    const float64 r1 = v_f32_ld_tnsr_b(s1, scores, SW_L0CS);
                    const float64 r2 = v_f32_ld_tnsr_b(s2, scores, SW_L0CS);
                    const float64 r3 = v_f32_ld_tnsr_b(s3, scores, SW_L0CS);
                    const uint64 k0 = v_u32_mov_vb(g2m_f32_to_ord_u16(r0), 0, (uint64)0u, v_i32_cmp_less_b(lane_id + j0,       N_valid), 0);
                    const uint64 k1 = v_u32_mov_vb(g2m_f32_to_ord_u16(r1), 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 64), N_valid), 0);
                    const uint64 k2 = v_u32_mov_vb(g2m_f32_to_ord_u16(r2), 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 128), N_valid), 0);
                    const uint64 k3 = v_u32_mov_vb(g2m_f32_to_ord_u16(r3), 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 192), N_valid), 0);
                    k16_buf[ti_l + 0] = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                    k16_buf[ti_l + 1] = convert_uint128_to_ushort128((uint128){k2, k3}, SW_LINEAR);
                }
#pragma loop_unroll(1)
                for (int ti = ti_l; ti < nt16_all; ++ti) {
                    const int i0 = ti << 1;
                    uint64 k0 = (uint64)0u, k1 = (uint64)0u;
                    {
                        const int j_base = i0 << 6;
                        int5 sc = {j_base, t, 0, 0, 0};
                        const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                        const bool64 valid = v_i32_cmp_less_b(lane_id + j_base, N_valid);
                        k0 = v_u32_mov_vb(g2m_f32_to_ord_u16(raw), 0, (uint64)0u, valid, 0);
                    }
                    if (i0 + 1 < nvec) {
                        const int j_base = (i0 + 1) << 6;
                        int5 sc = {j_base, t, 0, 0, 0};
                        const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                        const bool64 valid = v_i32_cmp_less_b(lane_id + j_base, N_valid);
                        k1 = v_u32_mov_vb(g2m_f32_to_ord_u16(raw), 0, (uint64)0u, valid, 0);
                    }
                    const ushort128 kv = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                    if (ti < MAX_TILES16) {
                        k16_buf[ti] = kv;
                    } else {
                        const int e = ti - MAX_TILES16;
                        if (e == 0) ex0 = kv;
                        else if (e == 1) ex1 = kv;
                        else if (e == 2) ex2 = kv;
                        else if (e == 3) ex3 = kv;
                        else             ex4 = kv;
                    }
                }

                // 16-pass 128-wide global VPU binary search for exact topk threshold!
                ushort128 thr16 = (ushort128)0;
#pragma loop_unroll(1)
                for (int bit = 15; bit >= 0; --bit) {
                    const ushort128 trial = thr16 | (ushort128)(1u << bit);
                    short128 c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                    int ti = 0;
#pragma loop_unroll(1)
                    for (; ti + 4 <= n_vlm; ti += 4) {
                        c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k16_buf[ti + 0], trial), 0);
                        c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k16_buf[ti + 1], trial), 0);
                        c2 = v_i16_add_vb(c2, 1, 0, c2, v_u16_cmp_geq_b(k16_buf[ti + 2], trial), 0);
                        c3 = v_i16_add_vb(c3, 1, 0, c3, v_u16_cmp_geq_b(k16_buf[ti + 3], trial), 0);
                    }
                    short128 c = (c0 + c1) + (c2 + c3);
                    for (; ti < n_vlm; ++ti) {
                        c = v_i16_add_vb(c, 1, 0, c, v_u16_cmp_geq_b(k16_buf[ti], trial), 0);
                    }
                    if (nt16_all > MAX_TILES16) {
                        c = v_i16_add_vb(c, 1, 0, c, v_u16_cmp_geq_b(ex0, trial), 0);
                        if (nt16_all > MAX_TILES16 + 1) c = v_i16_add_vb(c, 1, 0, c, v_u16_cmp_geq_b(ex1, trial), 0);
                        if (nt16_all > MAX_TILES16 + 2) c = v_i16_add_vb(c, 1, 0, c, v_u16_cmp_geq_b(ex2, trial), 0);
                        if (nt16_all > MAX_TILES16 + 3) c = v_i16_add_vb(c, 1, 0, c, v_u16_cmp_geq_b(ex3, trial), 0);
                        if (nt16_all > MAX_TILES16 + 4) c = v_i16_add_vb(c, 1, 0, c, v_u16_cmp_geq_b(ex4, trial), 0);
                    }
                    const uint64 cnt_u = as_uint64(g2m_sum128_i16(c));
                    const ushort128 cnt16 = convert_uint128_to_ushort128((uint128){cnt_u, cnt_u}, SW_LINEAR);
                    thr16 = v_u16_sel_geq_u16_b(cnt16, (unsigned short)topk, trial, thr16);
                }

                // Pack per-worker full-vector [gt, eq] bitmaps into tmp_val[0..127 / 128..255, pw, t] +
                // per-worker [eq_prefix, gt_tnz, eq_tnz] into tmp_cnt[10..12, pw, t]!
                // (10x fewer HBM stores, 10x fewer g2m_sum128_i16, and 15x fewer scalar loads in phase=1!)
                int64 gt_acc = (int64)0;
                int64 eq_acc = (int64)0;
                for (int pw = 0; pw < 24; ++pw) {
                    const int ti0 = (nt16_all * pw) / 24;
                    const int ti1 = (nt16_all * (pw + 1)) / 24;
                    const int n_loc = ti1 - ti0;
                    const int64 eq_pref_pw = eq_acc;
                    short128 gt_pw = (short128)0;
                    short128 eq_pw = (short128)0;
                    uint64 gt_tnz = (uint64)0u;
                    uint64 eq_tnz = (uint64)0u;
                    uint64 g_vec = (uint64)0u;
                    uint64 e_vec = (uint64)0u;
#pragma loop_unroll(1)
                    for (int li = 0; li < n_loc; ++li) {
                        const int ti = ti0 + li;
                        ushort128 ki;
                        if (ti < MAX_TILES16) {
                            ki = k16_buf[ti];
                        } else {
                            const int e = ti - MAX_TILES16;
                            ki = (e == 0) ? ex0 : ((e == 1) ? ex1 : ((e == 2) ? ex2 : ((e == 3) ? ex3 : ex4)));
                        }
                        const bool128 live = v_u16_cmp_grt_b(ki, (unsigned short)0);
                        const bool128 gp = live & v_u16_cmp_grt_b(ki, thr16);
                        const bool128 ep = live & v_u16_cmp_eq_b(ki, thr16);
                        const uint64 gw_u = g2m_pack128_u32(gp, lanes_u);
                        const uint64 ew_u = g2m_pack128_u32(ep, lanes_u);
                        gt_pw = v_i16_add_vb(gt_pw, 1, 0, gt_pw, gp, 0);
                        eq_pw = v_i16_add_vb(eq_pw, 1, 0, eq_pw, ep, 0);

                        uint64 g_or = gw_u | v_u32_shuffle_b(gw_u, sh_vlm[2], 0, gw_u);
                        g_or = g_or | v_u32_shuffle_b(g_or, sh_vlm[1], 0, g_or);
                        gt_tnz = v_u32_or_vb(gt_tnz, 1u << li, 0, gt_tnz, v_u32_cmp_neq_b(g_or, 0u), 0);

                        uint64 e_or = ew_u | v_u32_shuffle_b(ew_u, sh_vlm[2], 0, ew_u);
                        e_or = e_or | v_u32_shuffle_b(e_or, sh_vlm[1], 0, e_or);
                        eq_tnz = v_u32_or_vb(eq_tnz, 1u << li, 0, eq_tnz, v_u32_cmp_neq_b(e_or, 0u), 0);

                        uint64 g4 = v_u32_shuffle_b(gw_u, sh_vlm[4], 0, gw_u);
                        g4 = v_u32_sel_less_i32_b(lane_id, 8, g4, v_u32_mov_group_b(g4, 0xffffffff, swap_g, g4));
                        g4 = v_u32_mov_dual_group_all_b(g4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                        uint64 e4 = v_u32_shuffle_b(ew_u, sh_vlm[4], 0, ew_u);
                        e4 = v_u32_sel_less_i32_b(lane_id, 8, e4, v_u32_mov_group_b(e4, 0xffffffff, swap_g, e4));
                        e4 = v_u32_mov_dual_group_all_b(e4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

                        const int q = li & 15;
                        g_vec = v_u32_sel_eq_i32_b(quad_id, q, g4, g_vec);
                        e_vec = v_u32_sel_eq_i32_b(quad_id, q, e4, e_vec);
                        if (q == 15 || li + 1 == n_loc) {
                            int5 gc = {(li & ~15) << 2, pw, t, 0, 0};
                            v_f32_st_tnsr(gc, tmp_val, as_float64(g_vec));
                            gc[0] += 128;
                            v_f32_st_tnsr(gc, tmp_val, as_float64(e_vec));
                            g_vec = (uint64)0u;
                            e_vec = (uint64)0u;
                        }
                    }
                    if (n_loc > 0) {
                        gt_acc = gt_acc + g2m_sum128_i16(gt_pw);
                        eq_acc = eq_acc + g2m_sum128_i16(eq_pw);
                    }
                    const uint64 gn_u = v_u32_shuffle_b(gt_tnz, (uchar256)0x80u, 0, gt_tnz);
                    const uint64 en_u = v_u32_shuffle_b(eq_tnz, (uchar256)0x80u, 0, eq_tnz);
                    int64 pw_meta = eq_pref_pw;
                    pw_meta = v_i32_sel_eq_i32_b(lane_id, 1, *((const int64*)&gn_u), pw_meta);
                    pw_meta = v_i32_sel_eq_i32_b(lane_id, 2, *((const int64*)&en_u), pw_meta);
                    int5 epc = {10, pw, t, 0, 0};
                    v_i32_st_tnsr_partial(epc, tmp_cnt, pw_meta, 2, 0);
                }
                int64 meta = (int64)0;
                meta = v_i32_sel_eq_i32_b(lane_id, 2, gt_acc, meta);
                meta = v_i32_sel_eq_i32_b(lane_id, 5, 2, meta);  // mode == 2 (DIRECT_EMIT)
                // Only write lanes 0..7 so tmp_cnt[10..12, 0, t] stay intact!
                int5 mc = {0, 0, t, 0, 0};
                v_i32_st_tnsr_partial(mc, tmp_cnt, meta, 7, 0);
                continue;
            }

            // =========================================================================================
            // REGIME 1-EXT (mode == 2): 32,896 < N_eff <= 65,536 -> 2-Stage 256-Wide uchar256 hi8+lo8 VLM!
            // Erases the +67..78 ms Regime-2 cliff at 64K-128K (100% of r=2 layers up to 128K!) with 0 spills!
            // =========================================================================================
            if (allow_r1_ext && N_eff <= MAX_R1_EXT_KEYS) {
                if (need_bmax && nv > 0) {
                    const uchar256 sh4 = sh_vlm[0], sh2 = sh_vlm[1], sh1 = sh_vlm[2], sh_mod2 = sh_vlm[3];
                    for (int i = 0; i < nv; ++i) {
                        const int j_base = (v0 + i) << 6;
                        int5 sc = {j_base, t, 0, 0, 0};
                        const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                        const float64 sv = v_f32_sel_less_i32_b(lane_id + j_base, N_valid, raw, (float64)(-1.0e30f));
                        const float64 m8 = compute_bmax8(sv, sh4, sh2, sh1, sh_mod2, l8_i, swap_g);
                        int5 bc = {(v0 + i) << 3, t, 0, 0, 0};
                        v_f32_st_tnsr_partial(bc, cand_bmax, m8, 7, 0);
                    }
                }
                if (p != 0) continue;

                const int nt16_all = (nvec + 1) >> 1;      // <= 512
                const int nt8_all  = (nt16_all + 1) >> 1;  // <= 256
                const int n_vlm8   = (nt8_all < MAX_TILES16) ? nt8_all : MAX_TILES16;
                uchar256 ex8_0 = (uchar256)0, ex8_1 = (uchar256)0, ex8_2 = (uchar256)0, ex8_3 = (uchar256)0;

                // Pass 1: 4-wide HBM MLP Load hi8 = (ord_u16_min256 >> 8) in [1..255] into 256x uchar256 VLM+VRF
#pragma loop_unroll(1)
                for (int ti8 = 0; ti8 < nt8_all; ++ti8) {
                    const int i0 = ti8 << 2;
                    uint64 h0 = (uint64)0u, h1 = (uint64)0u, h2 = (uint64)0u, h3 = (uint64)0u;
                    if (i0 + 4 <= nvec) {
                        const int j0 = i0 << 6;
                        int5 s0 = {j0,       t, 0, 0, 0};
                        int5 s1 = {j0 +  64, t, 0, 0, 0};
                        int5 s2 = {j0 + 128, t, 0, 0, 0};
                        int5 s3 = {j0 + 192, t, 0, 0, 0};
                        const float64 r0 = v_f32_ld_tnsr_b(s0, scores, SW_L0CS);
                        const float64 r1 = v_f32_ld_tnsr_b(s1, scores, SW_L0CS);
                        const float64 r2 = v_f32_ld_tnsr_b(s2, scores, SW_L0CS);
                        const float64 r3 = v_f32_ld_tnsr_b(s3, scores, SW_L0CS);
                        h0 = v_u32_mov_vb(g2m_ord_u16_min256(r0) >> 8, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + j0,       N_valid), 0);
                        h1 = v_u32_mov_vb(g2m_ord_u16_min256(r1) >> 8, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 64), N_valid), 0);
                        h2 = v_u32_mov_vb(g2m_ord_u16_min256(r2) >> 8, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 128), N_valid), 0);
                        h3 = v_u32_mov_vb(g2m_ord_u16_min256(r3) >> 8, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 192), N_valid), 0);
                    } else {
                        for (int q = 0; q < 4; ++q) {
                            const int iv = i0 + q;
                            if (iv >= nvec) break;
                            const int j_base = iv << 6;
                            int5 sc = {j_base, t, 0, 0, 0};
                            const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                            const bool64 valid = v_i32_cmp_less_b(lane_id + j_base, N_valid);
                            const uint64 hv = v_u32_mov_vb(g2m_ord_u16_min256(raw) >> 8, 0, (uint64)0u, valid, 0);
                            if (q == 0) h0 = hv;
                            else if (q == 1) h1 = hv;
                            else if (q == 2) h2 = hv;
                            else             h3 = hv;
                        }
                    }
                    const ushort128 p01 = convert_uint128_to_ushort128((uint128){h0, h1}, SW_LINEAR);
                    const ushort128 p23 = convert_uint128_to_ushort128((uint128){h2, h3}, SW_LINEAR);
                    const uchar256 pk = convert_ushort256_to_uchar256((ushort256){p01, p23}, SW_LINEAR);
                    if (ti8 < MAX_TILES16) {
                        k16_buf[ti8] = *((const ushort128*)&pk);
                    } else {
                        const int e = ti8 - MAX_TILES16;
                        if (e == 0) ex8_0 = pk;
                        else if (e == 1) ex8_1 = pk;
                        else if (e == 2) ex8_2 = pk;
                        else             ex8_3 = pk;
                    }
                }

                // Pass 2: 8-pass 256-wide VPU binary search for exact hi8 threshold (cnt >= topk)
                ushort128 thr8_16 = (ushort128)0;
#pragma loop_unroll(1)
                for (int bit = 7; bit >= 0; --bit) {
                    const ushort128 trial16 = thr8_16 | (ushort128)(1u << bit);
                    const uchar256 trial8 = convert_ushort256_to_uchar256((ushort256){trial16, trial16}, SW_LINEAR);
                    uchar256 c0 = (uchar256)0, c1 = (uchar256)0;
                    int ti = 0;
#pragma loop_unroll(1)
                    for (; ti + 2 <= n_vlm8; ti += 2) {
                        const uchar256 u0 = *((const uchar256*)&k16_buf[ti + 0]);
                        const uchar256 u1 = *((const uchar256*)&k16_buf[ti + 1]);
                        c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(u0, trial8), 0);
                        c1 = v_u8_add_vb(c1, (unsigned char)1, 0, c1, v_u8_cmp_geq_b(u1, trial8), 0);
                    }
                    if (ti < n_vlm8) {
                        const uchar256 u0 = *((const uchar256*)&k16_buf[ti]);
                        c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(u0, trial8), 0);
                    }
                    if (nt8_all > MAX_TILES16) {
                        c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(ex8_0, trial8), 0);
                        if (nt8_all > MAX_TILES16 + 1) c1 = v_u8_add_vb(c1, (unsigned char)1, 0, c1, v_u8_cmp_geq_b(ex8_1, trial8), 0);
                        if (nt8_all > MAX_TILES16 + 2) c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(ex8_2, trial8), 0);
                        if (nt8_all > MAX_TILES16 + 3) c1 = v_u8_add_vb(c1, (unsigned char)1, 0, c1, v_u8_cmp_geq_b(ex8_3, trial8), 0);
                    }
                    const ushort128_pair_t w0 = v_convert_u8_to_u16_all_b(c0);
                    const ushort128_pair_t w1 = v_convert_u8_to_u16_all_b(c1);
                    const short128 sum16 = *((const short128*)&w0.v1) + *((const short128*)&w0.v2) +
                                           *((const short128*)&w1.v1) + *((const short128*)&w1.v2);
                    const uint64 cnt_u = as_uint64(v_i32_min_b(g2m_sum128_i16(sum16), 65535));
                    const ushort128 cnt16 = convert_uint128_to_ushort128((uint128){cnt_u, cnt_u}, SW_LINEAR);
                    thr8_16 = v_u16_sel_geq_u16_b(cnt16, (unsigned short)topk, trial16, thr8_16);
                }

                // Pass 3a: Count strictly greater hi8 keys in VLM (0 HBM reads!) -> need_lo = topk - gt8_cnt
                const uchar256 thr8_u8 = convert_ushort256_to_uchar256((ushort256){thr8_16, thr8_16}, SW_LINEAR);
                uchar256 g0 = (uchar256)0, g1 = (uchar256)0;
                {
                    int ti = 0;
#pragma loop_unroll(1)
                    for (; ti + 2 <= n_vlm8; ti += 2) {
                        const uchar256 u0 = *((const uchar256*)&k16_buf[ti + 0]);
                        const uchar256 u1 = *((const uchar256*)&k16_buf[ti + 1]);
                        g0 = v_u8_add_vb(g0, (unsigned char)1, 0, g0, v_u8_cmp_grt_b(u0, thr8_u8), 0);
                        g1 = v_u8_add_vb(g1, (unsigned char)1, 0, g1, v_u8_cmp_grt_b(u1, thr8_u8), 0);
                    }
                    if (ti < n_vlm8) {
                        const uchar256 u0 = *((const uchar256*)&k16_buf[ti]);
                        g0 = v_u8_add_vb(g0, (unsigned char)1, 0, g0, v_u8_cmp_grt_b(u0, thr8_u8), 0);
                    }
                    if (nt8_all > MAX_TILES16) {
                        g0 = v_u8_add_vb(g0, (unsigned char)1, 0, g0, v_u8_cmp_grt_b(ex8_0, thr8_u8), 0);
                        if (nt8_all > MAX_TILES16 + 1) g1 = v_u8_add_vb(g1, (unsigned char)1, 0, g1, v_u8_cmp_grt_b(ex8_1, thr8_u8), 0);
                        if (nt8_all > MAX_TILES16 + 2) g0 = v_u8_add_vb(g0, (unsigned char)1, 0, g0, v_u8_cmp_grt_b(ex8_2, thr8_u8), 0);
                        if (nt8_all > MAX_TILES16 + 3) g1 = v_u8_add_vb(g1, (unsigned char)1, 0, g1, v_u8_cmp_grt_b(ex8_3, thr8_u8), 0);
                    }
                }
                const ushort128_pair_t gw0 = v_convert_u8_to_u16_all_b(g0);
                const ushort128_pair_t gw1 = v_convert_u8_to_u16_all_b(g1);
                const short128 gsum16 = *((const short128*)&gw0.v1) + *((const short128*)&gw0.v2) +
                                        *((const short128*)&gw1.v1) + *((const short128*)&gw1.v2);
                const int64 gt8_v = g2m_sum128_i16(gsum16);
                const int tk_r1 = topk_slm[0];
                const uint64 need_lo_u = as_uint64(v_i32_max_b((int64)tk_r1 - gt8_v, (int64)1));
                const ushort128 need_lo16 = convert_uint128_to_ushort128((uint128){need_lo_u, need_lo_u}, SW_LINEAR);
                const uint64 thr8_u32 = convert_ushort128_to_uint128(thr8_16, SW_LINEAR).v1;

                // Pass 3b: 4-wide HBM MLP Populate lo8 = (ord_u16 & 0xff) masked to (hi8 == thr8) into k16_buf + ex8_0..3
#pragma loop_unroll(1)
                for (int ti8 = 0; ti8 < nt8_all; ++ti8) {
                    const int i0 = ti8 << 2;
                    uint64 l0 = (uint64)0u, l1 = (uint64)0u, l2 = (uint64)0u, l3 = (uint64)0u;
                    if (i0 + 4 <= nvec) {
                        const int j0 = i0 << 6;
                        int5 s0 = {j0,       t, 0, 0, 0};
                        int5 s1 = {j0 +  64, t, 0, 0, 0};
                        int5 s2 = {j0 + 128, t, 0, 0, 0};
                        int5 s3 = {j0 + 192, t, 0, 0, 0};
                        const float64 r0 = v_f32_ld_tnsr_b(s0, scores, SW_L0CS);
                        const float64 r1 = v_f32_ld_tnsr_b(s1, scores, SW_L0CS);
                        const float64 r2 = v_f32_ld_tnsr_b(s2, scores, SW_L0CS);
                        const float64 r3 = v_f32_ld_tnsr_b(s3, scores, SW_L0CS);
                        const uint64 u0 = g2m_ord_u16_min256(r0);
                        const uint64 u1 = g2m_ord_u16_min256(r1);
                        const uint64 u2 = g2m_ord_u16_min256(r2);
                        const uint64 u3 = g2m_ord_u16_min256(r3);
                        l0 = v_u32_mov_vb(u0 & 255u, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + j0,        N_valid) & v_u32_cmp_eq_b(u0 >> 8, thr8_u32), 0);
                        l1 = v_u32_mov_vb(u1 & 255u, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 64), N_valid) & v_u32_cmp_eq_b(u1 >> 8, thr8_u32), 0);
                        l2 = v_u32_mov_vb(u2 & 255u, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 128),N_valid) & v_u32_cmp_eq_b(u2 >> 8, thr8_u32), 0);
                        l3 = v_u32_mov_vb(u3 & 255u, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 192),N_valid) & v_u32_cmp_eq_b(u3 >> 8, thr8_u32), 0);
                    } else {
                        for (int q = 0; q < 4; ++q) {
                            const int iv = i0 + q;
                            if (iv >= nvec) break;
                            const int j_base = iv << 6;
                            int5 sc = {j_base, t, 0, 0, 0};
                            const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                            const bool64 valid = v_i32_cmp_less_b(lane_id + j_base, N_valid);
                            const uint64 u = g2m_ord_u16_min256(raw);
                            const bool64 eq8 = valid & v_u32_cmp_eq_b(u >> 8, thr8_u32);
                            const uint64 lv = v_u32_mov_vb(u & 255u, 0, (uint64)0u, eq8, 0);
                            if (q == 0) l0 = lv;
                            else if (q == 1) l1 = lv;
                            else if (q == 2) l2 = lv;
                            else             l3 = lv;
                        }
                    }
                    const ushort128 p01 = convert_uint128_to_ushort128((uint128){l0, l1}, SW_LINEAR);
                    const ushort128 p23 = convert_uint128_to_ushort128((uint128){l2, l3}, SW_LINEAR);
                    const uchar256 pk = convert_ushort256_to_uchar256((ushort256){p01, p23}, SW_LINEAR);
                    if (ti8 < MAX_TILES16) {
                        k16_buf[ti8] = *((const ushort128*)&pk);
                    } else {
                        const int e = ti8 - MAX_TILES16;
                        if (e == 0) ex8_0 = pk;
                        else if (e == 1) ex8_1 = pk;
                        else if (e == 2) ex8_2 = pk;
                        else             ex8_3 = pk;
                    }
                }

                // Pass 4: 8-pass 256-wide VPU binary search for exact lo8 threshold (every trial >= 1!)
                ushort128 thr_lo16 = (ushort128)0;
#pragma loop_unroll(1)
                for (int bit = 7; bit >= 0; --bit) {
                    const ushort128 trial16 = thr_lo16 | (ushort128)(1u << bit);
                    const uchar256 trial8 = convert_ushort256_to_uchar256((ushort256){trial16, trial16}, SW_LINEAR);
                    uchar256 c0 = (uchar256)0, c1 = (uchar256)0;
                    int ti = 0;
#pragma loop_unroll(1)
                    for (; ti + 2 <= n_vlm8; ti += 2) {
                        const uchar256 u0 = *((const uchar256*)&k16_buf[ti + 0]);
                        const uchar256 u1 = *((const uchar256*)&k16_buf[ti + 1]);
                        c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(u0, trial8), 0);
                        c1 = v_u8_add_vb(c1, (unsigned char)1, 0, c1, v_u8_cmp_geq_b(u1, trial8), 0);
                    }
                    if (ti < n_vlm8) {
                        const uchar256 u0 = *((const uchar256*)&k16_buf[ti]);
                        c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(u0, trial8), 0);
                    }
                    if (nt8_all > MAX_TILES16) {
                        c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(ex8_0, trial8), 0);
                        if (nt8_all > MAX_TILES16 + 1) c1 = v_u8_add_vb(c1, (unsigned char)1, 0, c1, v_u8_cmp_geq_b(ex8_1, trial8), 0);
                        if (nt8_all > MAX_TILES16 + 2) c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(ex8_2, trial8), 0);
                        if (nt8_all > MAX_TILES16 + 3) c1 = v_u8_add_vb(c1, (unsigned char)1, 0, c1, v_u8_cmp_geq_b(ex8_3, trial8), 0);
                    }
                    const ushort128_pair_t w0 = v_convert_u8_to_u16_all_b(c0);
                    const ushort128_pair_t w1 = v_convert_u8_to_u16_all_b(c1);
                    const short128 sum16 = *((const short128*)&w0.v1) + *((const short128*)&w0.v2) +
                                           *((const short128*)&w1.v1) + *((const short128*)&w1.v2);
                    const uint64 cnt_u = as_uint64(v_i32_min_b(g2m_sum128_i16(sum16), 65535));
                    const ushort128 cnt16 = convert_uint128_to_ushort128((uint128){cnt_u, cnt_u}, SW_LINEAR);
                    thr_lo16 = v_u16_sel_geq_u16_b(cnt16, need_lo16, trial16, thr_lo16);
                }

                // Pass 5: Exact 16-bit threshold thr16 -> pack per-worker full-vector [gt, eq] bitmaps + [eq_prefix, gt_tnz, eq_tnz]!
                const ushort128 thr16 = (thr8_16 << 8) | thr_lo16;
                int64 gt_acc = (int64)0;
                int64 eq_acc = (int64)0;
                for (int pw = 0; pw < 24; ++pw) {
                    const int ti0 = (nt16_all * pw) / 24;
                    const int ti1 = (nt16_all * (pw + 1)) / 24;
                    const int n_loc = ti1 - ti0;
                    const int64 eq_pref_pw = eq_acc;
                    short128 gt_pw = (short128)0;
                    short128 eq_pw = (short128)0;
                    uint64 gt_tnz = (uint64)0u;
                    uint64 eq_tnz = (uint64)0u;
                    uint64 g_vec = (uint64)0u;
                    uint64 e_vec = (uint64)0u;
#pragma loop_unroll(1)
                    for (int li = 0; li < n_loc; ++li) {
                        const int ti = ti0 + li;
                        const int i0 = ti << 1;
                        uint64 k0 = (uint64)0u, k1 = (uint64)0u;
                        {
                            const int j_base = i0 << 6;
                            int5 sc = {j_base, t, 0, 0, 0};
                            const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                            const bool64 valid = v_i32_cmp_less_b(lane_id + j_base, N_valid);
                            k0 = v_u32_mov_vb(g2m_ord_u16_min256(raw), 0, (uint64)0u, valid, 0);
                        }
                        if (i0 + 1 < nvec) {
                            const int j_base = (i0 + 1) << 6;
                            int5 sc = {j_base, t, 0, 0, 0};
                            const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                            const bool64 valid = v_i32_cmp_less_b(lane_id + j_base, N_valid);
                            k1 = v_u32_mov_vb(g2m_ord_u16_min256(raw), 0, (uint64)0u, valid, 0);
                        }
                        const ushort128 ki = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                        const bool128 live = v_u16_cmp_grt_b(ki, (unsigned short)0);
                        const bool128 gp = live & v_u16_cmp_grt_b(ki, thr16);
                        const bool128 ep = live & v_u16_cmp_eq_b(ki, thr16);
                        const uint64 gw_u = g2m_pack128_u32(gp, lanes_u);
                        const uint64 ew_u = g2m_pack128_u32(ep, lanes_u);
                        gt_pw = v_i16_add_vb(gt_pw, 1, 0, gt_pw, gp, 0);
                        eq_pw = v_i16_add_vb(eq_pw, 1, 0, eq_pw, ep, 0);

                        uint64 g_or = gw_u | v_u32_shuffle_b(gw_u, sh_vlm[2], 0, gw_u);
                        g_or = g_or | v_u32_shuffle_b(g_or, sh_vlm[1], 0, g_or);
                        gt_tnz = v_u32_or_vb(gt_tnz, 1u << li, 0, gt_tnz, v_u32_cmp_neq_b(g_or, 0u), 0);

                        uint64 e_or = ew_u | v_u32_shuffle_b(ew_u, sh_vlm[2], 0, ew_u);
                        e_or = e_or | v_u32_shuffle_b(e_or, sh_vlm[1], 0, e_or);
                        eq_tnz = v_u32_or_vb(eq_tnz, 1u << li, 0, eq_tnz, v_u32_cmp_neq_b(e_or, 0u), 0);

                        uint64 g4 = v_u32_shuffle_b(gw_u, sh_vlm[4], 0, gw_u);
                        g4 = v_u32_sel_less_i32_b(lane_id, 8, g4, v_u32_mov_group_b(g4, 0xffffffff, swap_g, g4));
                        g4 = v_u32_mov_dual_group_all_b(g4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                        uint64 e4 = v_u32_shuffle_b(ew_u, sh_vlm[4], 0, ew_u);
                        e4 = v_u32_sel_less_i32_b(lane_id, 8, e4, v_u32_mov_group_b(e4, 0xffffffff, swap_g, e4));
                        e4 = v_u32_mov_dual_group_all_b(e4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

                        const int q = li & 15;
                        g_vec = v_u32_sel_eq_i32_b(quad_id, q, g4, g_vec);
                        e_vec = v_u32_sel_eq_i32_b(quad_id, q, e4, e_vec);
                        if (q == 15 || li + 1 == n_loc) {
                            int5 gc = {(li & ~15) << 2, pw, t, 0, 0};
                            v_f32_st_tnsr(gc, tmp_val, as_float64(g_vec));
                            gc[0] += 128;
                            v_f32_st_tnsr(gc, tmp_val, as_float64(e_vec));
                            g_vec = (uint64)0u;
                            e_vec = (uint64)0u;
                        }
                    }
                    if (n_loc > 0) {
                        gt_acc = gt_acc + g2m_sum128_i16(gt_pw);
                        eq_acc = eq_acc + g2m_sum128_i16(eq_pw);
                    }
                    const uint64 gn_u = v_u32_shuffle_b(gt_tnz, (uchar256)0x80u, 0, gt_tnz);
                    const uint64 en_u = v_u32_shuffle_b(eq_tnz, (uchar256)0x80u, 0, eq_tnz);
                    int64 pw_meta = eq_pref_pw;
                    pw_meta = v_i32_sel_eq_i32_b(lane_id, 1, *((const int64*)&gn_u), pw_meta);
                    pw_meta = v_i32_sel_eq_i32_b(lane_id, 2, *((const int64*)&en_u), pw_meta);
                    int5 epc = {10, pw, t, 0, 0};
                    v_i32_st_tnsr_partial(epc, tmp_cnt, pw_meta, 2, 0);
                }
                int64 meta = (int64)0;
                meta = v_i32_sel_eq_i32_b(lane_id, 2, gt_acc, meta);
                meta = v_i32_sel_eq_i32_b(lane_id, 5, 2, meta);  // mode == 2 (DIRECT_EMIT)
                int5 mc = {0, 0, t, 0, 0};
                v_i32_st_tnsr_partial(mc, tmp_cnt, meta, 7, 0);
                continue;
            }

            // =========================================================================================
            // REGIME 2 (mode == 0): N_eff > 32,896 -> 24-TPC VLM + Pigeonhole T_lb + 24-TPC bmax Bounds!
            // =========================================================================================
            if (nv <= 0) {
                int64 meta = (int64)0;
                meta = v_i32_sel_eq_i32_b(lane_id, 3, 1, meta);
                int5 mc = {0, p, t, 0, 0};
                v_i32_st_tnsr_partial(mc, tmp_cnt, meta, 15, 0);
                continue;
            }

            const int j_end = ((v1 << 6) < N_valid) ? (v1 << 6) : N_valid;
            const int nt16 = (nv + 1) >> 1;
            const int nt8 = (nv + 3) >> 2;
            const int max_nv = (nvec + 23) / 24;
            const int use_vlm = (((max_nv + 1) >> 1) <= MAX_TILES16);
            const int use_bm2 = (!use_vlm) && (max_nv <= 768);  // 774K..1.18M: 2-pass VLM hi8+lo8 + g64_hi8 pruning!
            const int max_nb_t16 = ((max_nv << 3) + 127) >> 7;
            const int bmax_off = use_bm2 ? BMAX_OFF2 : BMAX_OFF;
            const int bmax_slots = use_bm2 ? BMAX_SLOTS2 : BMAX_SLOTS;
            const int do_b_bounds = (!stream_mode && need_bmax && num_blocks > 26624 &&
                                     (use_vlm ? (nt16 <= BMAX_OFF) : (use_bm2 && nt8 <= BMAX_OFF2)) &&
                                     max_nb_t16 <= bmax_slots);
            const int last_blk = (((gt_act && ratio == 1) ? clen_act : clen) - 1) >> 3;
            const int has_bmax128 = (!stream_mode && use_bm2 && ((cand_mode & 0x800) != 0) &&
                                     N_valid <= 1056768 && get_dim_size(scores, 0) > 8256);
            const int sti_lo = v0 >> 8;
            const int sb_base = sti_lo << 7;
            if (has_bmax128 && nv > 0) {
                const int n_kw = (((((v1 - 1) >> 1) >> 7) - sti_lo) + 1) << 2;
#pragma loop_unroll(1)
                for (int wi = 0; wi < n_kw; ++wi) {
                    int5 kc = {48 + wi, p, t, 0, 0};
                    p1_masks[wi] = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(kc, tmp_cnt));
                }
            }
#define R3B_KEEP(V_IDX) (((p1_masks[(((V_IDX) >> 1) - sb_base) >> 5] >> ((((V_IDX) >> 1) - sb_base) & 31)) & 1u) != 0u)

            int64 vmin = (int64)POS_INF_KEY;
            int64 vmax = (int64)NEG_INF_KEY;
            uint64 b_k0 = (uint64)0u, b_k1 = (uint64)0u, b_acc = (uint64)0u;
            ushort128 h8_p01 = (ushort128)0;
            int nb_t16 = 0;

            for (int ti = 0; ti < nt16; ++ti) {
                const int i0 = ti << 1;
                uint64 k0 = (uint64)0u;
                uint64 k1 = (uint64)0u;

                for (int hf = 0; hf < 2; ++hf) {
                    const int i = i0 + hf;
                    if (i >= nv) break;
                    const int r3b_skip = has_bmax128 && !R3B_KEEP(v0 + i);
                    const int j_base = (v0 + i) << 6;
                    const int64 idx_v = lane_id + j_base;
                    float64 raw = (float64)(-1.0e30f);
                    float64 sv = (float64)(-1.0e30f);
                    if (!r3b_skip) {
                        int5 sc = {j_base, t, 0, 0, 0};
                        raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                        sv = v_f32_sel_less_i32_b(idx_v, N_valid, raw, (float64)(-1.0e30f));
                    }

                    if (need_bmax) {
                        const float64 m8 = r3b_skip ? (float64)(-1.0e30f)
                                                    : compute_bmax8(sv, sh_vlm[0], sh_vlm[1], sh_vlm[2], sh_vlm[3], l8_i, swap_g);
                        int5 bc = {(v0 + i) << 3, t, 0, 0, 0};
                        v_f32_st_tnsr_partial(bc, cand_bmax, m8, 7, 0);

                        if (do_b_bounds) {
                            uint64 bm_bc = (uint64)0u;
                            if (!r3b_skip) {
                                uint64 bmu = g2m_f32_to_ord_u16(m8);
                                const uint64 bmu_g1 = v_u32_mov_group_b(bmu, 0xffffffff, swap_g, bmu);
                                bmu = v_u32_sel_less_i32_b(grp_id & 1, 1, bmu, bmu_g1);
                                bm_bc = v_u32_mov_dual_group_all_b(bmu, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                            }
                            const int g_slot = i & 7;
                            b_acc = v_u32_sel_eq_i32_b(grp_id, g_slot, bm_bc, b_acc);
                            if (g_slot == 7 || i + 1 == nv) {
                                const int b_base = (v0 + (i & ~7)) << 3;
                                const int64 b_idx = lane_id + b_base;
                                const int b_lim = ((v0 + i + 1) << 3 < num_blocks) ? ((v0 + i + 1) << 3) : num_blocks;
                                const bool64 b_val = v_i32_cmp_less_b(b_idx, b_lim) & v_i32_cmp_neq_b(b_idx, last_blk);
                                const uint64 b_clean = v_u32_mov_vb(b_acc, 0, (uint64)0u, b_val, 0);
                                if (((i >> 3) & 1) == 0) {
                                    b_k0 = b_clean;
                                    b_k1 = (uint64)0u;
                                } else {
                                    b_k1 = b_clean;
                                }
                                if (((i >> 3) & 1) != 0 || i + 1 == nv) {
                                    k16_buf[bmax_off + nb_t16++] = convert_uint128_to_ushort128((uint128){b_k0, b_k1}, SW_LINEAR);
                                }
                                b_acc = (uint64)0u;
                            }
                        }
                    }

                    if (r3b_skip) continue;
                    if (use_vlm) {
                        const bool64 valid = v_i32_cmp_less_b(idx_v, j_end);
                        const uint64 ku = v_u32_mov_vb(g2m_f32_to_ord_u16(raw), 0, (uint64)0u, valid, 0);
                        if (hf == 0) k0 = ku;
                        else         k1 = ku;
                    } else if (use_bm2) {
                        const bool64 valid = v_i32_cmp_less_b(idx_v, j_end);
                        const uint64 ku = v_u32_mov_vb(g2m_ord_u16_min256(raw) >> 8, 0, (uint64)0u, valid, 0);
                        if (hf == 0) k0 = ku;
                        else         k1 = ku;
                    } else {
                        const int64 kv_raw = g2m_f32_to_ord_i32(sv);
                        const int64 kv_lo = v_i32_sel_less_i32_b(idx_v, j_end, kv_raw, (int64)POS_INF_KEY);
                        const int64 kv_hi = v_i32_sel_less_i32_b(idx_v, j_end, kv_raw, (int64)NEG_INF_KEY);
                        vmin = v_i32_min_b(vmin, kv_lo);
                        vmax = v_i32_max_b(vmax, kv_hi);
                    }
                }
                if (use_vlm || use_bm2) {
                    const ushort128 p_cur = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                    int do_st = 1;
                    int st_idx = ti;
                    ushort128 st_val = p_cur;
                    if (use_bm2) {
                        st_idx = ti >> 1;
                        if ((ti & 1) == 0) {
                            h8_p01 = p_cur;
                            do_st = (ti + 1 == nt16);
                            if (do_st) {
                                const uchar256 pk = convert_ushort256_to_uchar256((ushort256){h8_p01, (ushort128)0}, SW_LINEAR);
                                st_val = *((const ushort128*)&pk);
                            }
                        } else {
                            const uchar256 pk = convert_ushort256_to_uchar256((ushort256){h8_p01, p_cur}, SW_LINEAR);
                            st_val = *((const ushort128*)&pk);
                        }
                    }
                    if (do_st) k16_buf[st_idx] = st_val;
                }
            }

            const int use_bm_flag = use_vlm ? 1 : (use_bm2 ? 2 : 0);
            int64 meta = (int64)0;
            meta = v_i32_sel_eq_i32_b(lane_id, 4, use_bm_flag, meta);
            meta = v_i32_sel_eq_i32_b(lane_id, 6, do_b_bounds, meta);

            if (use_vlm) {
                ushort128 thr16, t_q22, t_q64;
                FIND_THR16_VLM_3(0, nt16, topk, 22, 64, thr16, t_q22, t_q64);
                const int64 lo_v = thr16_to_i64(thr16);
                meta = v_i32_sel_eq_i32_b(lane_id, 1, lo_v, meta);
                meta = v_i32_sel_eq_i32_b(lane_id, 10, thr16_to_i64(t_q22), meta);
                meta = v_i32_sel_eq_i32_b(lane_id, 11, thr16_to_i64(t_q64), meta);
                meta = v_i32_sel_eq_i32_b(lane_id, 12, lo_v, meta);

                short128 g = 0, e = 0;
#pragma loop_unroll(1)
                for (int ti = 0; ti < nt16; ++ti) {
                    const ushort128 u0 = k16_buf[ti];
                    g = v_i16_add_vb(g, 1, 0, g, v_u16_cmp_grt_b(u0, thr16), 0);
                    e = v_i16_add_vb(e, 1, 0, e, v_u16_cmp_eq_b(u0, thr16), 0);
                }
                const int64 gt_cnt_v = g2m_sum128_i16(g);
                const int64 eq_tot_v = g2m_sum128_i16(e);
                const int tk_r2 = topk_slm[0];
                meta = v_i32_sel_eq_i32_b(lane_id, 2, gt_cnt_v, meta);
                meta = v_i32_sel_eq_i32_b(lane_id, 7, v_i32_sel_leq_i32_b(gt_cnt_v + eq_tot_v, (int64)tk_r2, (int64)1, (int64)0), meta);
                // g64_mode: 1 = exact 1-bit g64 in tmp_val[0..511] (nt16<=128); 0 = use unified 100% vector sw_tnz + ti_cut!
                const int g64_mode = (nt16 <= 128 && tk_r2 >= 64) ? 1 : 0;
                meta = v_i32_sel_eq_i32_b(lane_id, 9, (int64)g64_mode, meta);

                uint64 sw_tnz_acc = (uint64)0u;
                uint64 g64_tnz_acc = (uint64)0u;

                int64 ties_rem = v_i32_max_b((int64)tk_r2 - gt_cnt_v, (int64)0);
                int64 cut_pk_v = (int64)255;  // low 8b = ti_cut (255=none), upper bits = r_cut
#pragma loop_unroll(1)
                for (int ti = 0; ti < nt16; ++ti) {
                    const ushort128 ki = k16_buf[ti];
                    const bool128 gp = v_u16_cmp_grt_b(ki, thr16);
                    const bool128 ep = v_u16_cmp_eq_b(ki, thr16);
                    const uint64 gw_u = g2m_pack128_u32(gp, lanes_u);
                    const uint64 ew_u = g2m_pack128_u32(ep, lanes_u);
                    const int64 sw_i = v_i32_sel_grt_i32_b(ties_rem, 0, *((const int64*)&gw_u) | *((const int64*)&ew_u),
                                                           *((const int64*)&gw_u));
                    const short128 ec = v_i16_mov_vb((short128)1, 0, (short128)0, ep, 0);
                    const int64 new_ties = ties_rem - g2m_sum128_i16(ec);
                    const bool64 is_cut = v_i32_cmp_grt_b(ties_rem, 0) & v_i32_cmp_less_b(new_ties, 0);
                    cut_pk_v = v_i32_mov_vb((ties_rem << 8) | (int64)ti, 0, cut_pk_v, is_cut, 0);
                    ties_rem = new_ties;

                    // 1-bit-per-tile non-zero summary of sw_i in meta[48..55]
                    const uint64 sw_u = *((const uint64*)&sw_i);
                    const uchar256 sh1_u = sh_vlm[2];
                    const uchar256 sh2_u = sh_vlm[1];
                    uint64 s_or = sw_u | v_u32_shuffle_b(sw_u, sh1_u, 0, sw_u);
                    s_or = s_or | v_u32_shuffle_b(s_or, sh2_u, 0, s_or);
                    sw_tnz_acc = v_u32_or_vb(sw_tnz_acc, 1u << (ti & 31), 0, sw_tnz_acc, v_u32_cmp_neq_b(s_or, 0u), 0);
                    if ((ti & 31) == 31 || ti + 1 == nt16) {
                        const uint64 s0 = v_u32_shuffle_b(sw_tnz_acc, (uchar256)0x80u, 0, sw_tnz_acc);
                        const uint64 sb = v_u32_mov_dual_group_all_b(s0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                        meta = v_i32_sel_eq_i32_b(lane_id, 48 + (ti >> 5), *((const int64*)&sb), meta);
                        sw_tnz_acc = (uint64)0u;
                    }

                    if (ti < 128) {
                        int5 oc = {ti << 2, p, t, 0, 0};
                        v_i32_st_tnsr_partial(oc, tmp_idx, sw_i, 3, 0);
                        if (g64_mode == 1) {
                            const uint64 g64_u = g2m_pack128_u32(v_u16_cmp_grt_b(ki, t_q64), lanes_u);
                            uint64 g_or = g64_u | v_u32_shuffle_b(g64_u, sh1_u, 0, g64_u);
                            g_or = g_or | v_u32_shuffle_b(g_or, sh2_u, 0, g_or);
                            g64_tnz_acc = v_u32_or_vb(g64_tnz_acc, 1u << (ti & 31), 0, g64_tnz_acc, v_u32_cmp_neq_b(g_or, 0u), 0);
                            if ((ti & 31) == 31 || ti + 1 == nt16) {
                                const uint64 g0 = v_u32_shuffle_b(g64_tnz_acc, (uchar256)0x80u, 0, g64_tnz_acc);
                                const uint64 gb = v_u32_mov_dual_group_all_b(g0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                                meta = v_i32_sel_eq_i32_b(lane_id, 16 + (ti >> 5), *((const int64*)&gb), meta);
                                g64_tnz_acc = (uint64)0u;
                            }
                            v_f32_st_tnsr_partial(oc, tmp_val, as_float64(g64_u), 3, 0);
                        }
                    } else {
                        int5 oc = {(ti - 128) << 2, p, t, 0, 0};
                        v_f32_st_tnsr_partial(oc, tmp_val, as_float64(sw_i), 3, 0);
                    }
                }
                meta = v_i32_sel_eq_i32_b(lane_id, 8, cut_pk_v, meta);
            } else if (use_bm2) {
                // Phase 9C-1 (774K..1.18M, ZERO VLM spills!):
                //   2-stage 256-wide uchar256 hi8+lo8 VLM exact u16 threshold + VLM g64_hi8 pruning bitmap!
                ushort128 thr8_16 = (ushort128)0;
                ushort128 q22_8 = (ushort128)0;
                ushort128 q64_8 = (ushort128)0;
                const int tk_b2 = topk_slm[0];
#pragma loop_unroll(1)
                for (int bit = 7; bit >= 0; --bit) {
                    const ushort128 trk_16  = thr8_16 | (ushort128)(1u << bit);
                    const ushort128 tr22_16 = q22_8   | (ushort128)(1u << bit);
                    const ushort128 tr64_16 = q64_8   | (ushort128)(1u << bit);
                    const uchar256 trk  = convert_ushort256_to_uchar256((ushort256){trk_16, trk_16}, SW_LINEAR);
                    const uchar256 tr22 = convert_ushort256_to_uchar256((ushort256){tr22_16, tr22_16}, SW_LINEAR);
                    const uchar256 tr64 = convert_ushort256_to_uchar256((ushort256){tr64_16, tr64_16}, SW_LINEAR);
                    uchar256 ck = (uchar256)0, a0 = (uchar256)0, b0 = (uchar256)0;
#pragma loop_unroll(1)
                    for (int ti = 0; ti < nt8; ++ti) {
                        const uchar256 u0 = *((const uchar256*)&k16_buf[ti]);
                        ck = v_u8_add_vb(ck, (unsigned char)1, 0, ck, v_u8_cmp_geq_b(u0, trk), 0);
                        a0 = v_u8_add_vb(a0, (unsigned char)1, 0, a0, v_u8_cmp_geq_b(u0, tr22), 0);
                        b0 = v_u8_add_vb(b0, (unsigned char)1, 0, b0, v_u8_cmp_geq_b(u0, tr64), 0);
                    }
                    const ushort128_pair_t wk = v_convert_u8_to_u16_all_b(ck);
                    const ushort128_pair_t wa = v_convert_u8_to_u16_all_b(a0);
                    const ushort128_pair_t wb = v_convert_u8_to_u16_all_b(b0);
                    const uint64 cku = as_uint64(v_i32_min_b(g2m_sum128_i16(*((const short128*)&wk.v1) + *((const short128*)&wk.v2)), 65535));
                    const uint64 ca  = as_uint64(v_i32_min_b(g2m_sum128_i16(*((const short128*)&wa.v1) + *((const short128*)&wa.v2)), 65535));
                    const uint64 cb  = as_uint64(v_i32_min_b(g2m_sum128_i16(*((const short128*)&wb.v1) + *((const short128*)&wb.v2)), 65535));
                    thr8_16 = v_u16_sel_geq_u16_b(convert_uint128_to_ushort128((uint128){cku, cku}, SW_LINEAR), (unsigned short)tk_b2, trk_16, thr8_16);
                    q22_8   = v_u16_sel_geq_u16_b(convert_uint128_to_ushort128((uint128){ca, ca}, SW_LINEAR),   (unsigned short)22,    tr22_16, q22_8);
                    q64_8   = v_u16_sel_geq_u16_b(convert_uint128_to_ushort128((uint128){cb, cb}, SW_LINEAR),   (unsigned short)64,    tr64_16, q64_8);
                }
                // Count hi8 > thr8, q64_8, q22_8 from VLM (0 HBM reads!) — compute q64_v & q22_v exact 16-bit via single-acc passes (0 VLM spills!)
                const uchar256 thr8_u8 = convert_ushort256_to_uchar256((ushort256){thr8_16, thr8_16}, SW_LINEAR);
                const uint64 bit32_u = ((uint64)1u) << (lanes_u & 31u);
                const int n_s8 = (nt8 + 31) >> 5;  // <= 6
                uchar256 g8_acc = (uchar256)0;
#pragma loop_unroll(1)
                for (int ti8 = 0; ti8 < nt8; ++ti8) {
                    const uchar256 u0 = *((const uchar256*)&k16_buf[ti8]);
                    g8_acc = v_u8_add_vb(g8_acc, (unsigned char)1, 0, g8_acc, v_u8_cmp_grt_b(u0, thr8_u8), 0);
                }
                const ushort128_pair_t gw8 = v_convert_u8_to_u16_all_b(g8_acc);
                const int64 gt8_v = g2m_sum128_i16(*((const short128*)&gw8.v1) + *((const short128*)&gw8.v2));
                const uint64 need_lo_u = as_uint64(v_i32_max_b((int64)tk_b2 - gt8_v, (int64)1));
                const ushort128 need_lo16 = convert_uint128_to_ushort128((uint128){need_lo_u, need_lo_u}, SW_LINEAR);
                const uint64 thr8_u32 = convert_ushort128_to_uint128(thr8_16, SW_LINEAR).v1;

                // HBM Pass 1 (4-wide MLP): Populate lo8 = (ord_u16_min256 & 255) masked to (hi8 == thr8) into k16_buf[0..nt8-1]
#pragma loop_unroll(1)
                for (int ti8 = 0; ti8 < nt8; ++ti8) {
                    const int i0 = ti8 << 2;
                    uint64 l0 = (uint64)0u, l1 = (uint64)0u, l2 = (uint64)0u, l3 = (uint64)0u;
                    if (!has_bmax128 && i0 + 4 <= nv) {
                        const int j0 = (v0 + i0) << 6;
                        int5 s0 = {j0,       t, 0, 0, 0};
                        int5 s1 = {j0 +  64, t, 0, 0, 0};
                        int5 s2 = {j0 + 128, t, 0, 0, 0};
                        int5 s3 = {j0 + 192, t, 0, 0, 0};
                        const uint64 u0 = g2m_ord_u16_min256(v_f32_ld_tnsr_b(s0, scores, SW_L0CS));
                        const uint64 u1 = g2m_ord_u16_min256(v_f32_ld_tnsr_b(s1, scores, SW_L0CS));
                        const uint64 u2 = g2m_ord_u16_min256(v_f32_ld_tnsr_b(s2, scores, SW_L0CS));
                        const uint64 u3 = g2m_ord_u16_min256(v_f32_ld_tnsr_b(s3, scores, SW_L0CS));
                        l0 = v_u32_mov_vb(u0 & 255u, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + j0,         j_end) & v_u32_cmp_eq_b(u0 >> 8, thr8_u32), 0);
                        l1 = v_u32_mov_vb(u1 & 255u, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 64),  j_end) & v_u32_cmp_eq_b(u1 >> 8, thr8_u32), 0);
                        l2 = v_u32_mov_vb(u2 & 255u, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 128), j_end) & v_u32_cmp_eq_b(u2 >> 8, thr8_u32), 0);
                        l3 = v_u32_mov_vb(u3 & 255u, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 192), j_end) & v_u32_cmp_eq_b(u3 >> 8, thr8_u32), 0);
                    } else {
#pragma loop_unroll(1)
                        for (int q = 0; q < 4; ++q) {
                            const int iv = i0 + q;
                            if (iv >= nv) break;
                            if (has_bmax128 && !R3B_KEEP(v0 + iv)) continue;
                            const int j_base = (v0 + iv) << 6;
                            int5 sc = {j_base, t, 0, 0, 0};
                            const uint64 u = g2m_ord_u16_min256(v_f32_ld_tnsr_b(sc, scores, SW_L0CS));
                            const uint64 lv = v_u32_mov_vb(u & 255u, 0, (uint64)0u,
                                                           v_i32_cmp_less_b(lane_id + j_base, j_end) & v_u32_cmp_eq_b(u >> 8, thr8_u32), 0);
                            if (q == 0) l0 = lv;
                            else if (q == 1) l1 = lv;
                            else if (q == 2) l2 = lv;
                            else             l3 = lv;
                        }
                    }
                    const ushort128 p01 = convert_uint128_to_ushort128((uint128){l0, l1}, SW_LINEAR);
                    const ushort128 p23 = convert_uint128_to_ushort128((uint128){l2, l3}, SW_LINEAR);
                    const uchar256 pk = convert_ushort256_to_uchar256((ushort256){p01, p23}, SW_LINEAR);
                    k16_buf[ti8] = *((const ushort128*)&pk);
                }

                // 8-pass 256-wide VLM search for exact (thr_lo8, q64_lo8) in ONE loop -> 1 fewer ld_l_v!
                ushort128 thr_lo16 = (ushort128)0, q64_lo16 = (ushort128)0;
                const int64 thr8_i = thr16_to_i64(thr8_16);
                const int64 q64_8i = thr16_to_i64(q64_8);
                const int64 q22_8i = thr16_to_i64(q22_8);
                const uint64 need_64_u = as_uint64(v_i32_max_b((int64)64 - gt8_v, (int64)1));
                const ushort128 need_6416 = convert_uint128_to_ushort128((uint128){need_64_u, need_64_u}, SW_LINEAR);
#pragma loop_unroll(1)
                for (int bit = 7; bit >= 0; --bit) {
                    const ushort128 trk16  = thr_lo16 | (ushort128)(1u << bit);
                    const ushort128 tr6416 = q64_lo16 | (ushort128)(1u << bit);
                    const uchar256 trk8  = convert_ushort256_to_uchar256((ushort256){trk16,  trk16},  SW_LINEAR);
                    const uchar256 tr648 = convert_ushort256_to_uchar256((ushort256){tr6416, tr6416}, SW_LINEAR);
                    uchar256 c0 = (uchar256)0, c64 = (uchar256)0;
#pragma loop_unroll(1)
                    for (int ti = 0; ti < nt8; ++ti) {
                        const uchar256 u0 = *((const uchar256*)&k16_buf[ti]);
                        c0  = v_u8_add_vb(c0,  (unsigned char)1, 0, c0,  v_u8_cmp_geq_b(u0, trk8),  0);
                        c64 = v_u8_add_vb(c64, (unsigned char)1, 0, c64, v_u8_cmp_geq_b(u0, tr648), 0);
                    }
                    const ushort128_pair_t w0  = v_convert_u8_to_u16_all_b(c0);
                    const ushort128_pair_t w64 = v_convert_u8_to_u16_all_b(c64);
                    const uint64 cnt_u  = as_uint64(v_i32_min_b(g2m_sum128_i16(*((const short128*)&w0.v1)  + *((const short128*)&w0.v2)),  65535));
                    const uint64 cnt_64 = as_uint64(v_i32_min_b(g2m_sum128_i16(*((const short128*)&w64.v1) + *((const short128*)&w64.v2)), 65535));
                    thr_lo16 = v_u16_sel_geq_u16_b(convert_uint128_to_ushort128((uint128){cnt_u,  cnt_u},  SW_LINEAR), need_lo16, trk16,  thr_lo16);
                    q64_lo16 = v_u16_sel_geq_u16_b(convert_uint128_to_ushort128((uint128){cnt_64, cnt_64}, SW_LINEAR), need_6416, tr6416, q64_lo16);
                }
                const uchar256 thr_lo_u8 = convert_ushort256_to_uchar256((ushort256){thr_lo16, thr_lo16}, SW_LINEAR);
                uchar256 gl_acc = (uchar256)0;
#pragma loop_unroll(1)
                for (int ti = 0; ti < nt8; ++ti) {
                    const uchar256 u0 = *((const uchar256*)&k16_buf[ti]);
                    gl_acc = v_u8_add_vb(gl_acc, (unsigned char)1, 0, gl_acc, v_u8_cmp_grt_b(u0, thr_lo_u8), 0);
                }
                const ushort128_pair_t gwl = v_convert_u8_to_u16_all_b(gl_acc);
                const int64 gt_cnt_v = gt8_v + g2m_sum128_i16(*((const short128*)&gwl.v1) + *((const short128*)&gwl.v2));
                const int64 lo_v  = (thr8_i << 8) | thr16_to_i64(thr_lo16);
                const int64 q64_v = (q64_8i << 8) | v_i32_sel_eq_i32_b(q64_8i, thr8_i, thr16_to_i64(q64_lo16), 0);
                const int64 q64_ub = (q64_8i << 8) | v_i32_sel_eq_i32_b(q64_8i, thr8_i, thr16_to_i64(q64_lo16), 255);
                const int64 q22_v = (q22_8i << 8) | v_i32_sel_eq_i32_b(q22_8i, thr8_i, thr16_to_i64(q64_lo16), 0);
                meta = v_i32_sel_eq_i32_b(lane_id, 1, lo_v, meta);
                meta = v_i32_sel_eq_i32_b(lane_id, 2, gt_cnt_v, meta);
                if (tk_b2 == 512) {
                    meta = v_i32_sel_eq_i32_b(lane_id, 9,  q64_ub, meta);
                    meta = v_i32_sel_eq_i32_b(lane_id, 10, q22_v,  meta);
                    meta = v_i32_sel_eq_i32_b(lane_id, 11, q64_v,  meta);
                } else {
                    meta = v_i32_sel_eq_i32_b(lane_id, 9, (int64)65535, meta);
                }
                meta = v_i32_sel_eq_i32_b(lane_id, 12, lo_v, meta);

                // HBM Pass 2 (4-wide MLP): Pack g64_mask (kv > q64_ub -> <=63 bits guaranteed!) & sw_mask!
                int64 ties_rem = v_i32_max_b((int64)tk_b2 - gt_cnt_v, (int64)0);
#pragma loop_unroll(1)
                for (int s = 0; s < n_s8; ++s) {
                    const int ti_beg = s << 5;
                    const int ti_end = ((ti_beg + 32) < nt8) ? (ti_beg + 32) : nt8;
                    int64 g512 = (int64)0;
                    int64 q512 = (int64)0;
#pragma loop_unroll(1)
                    for (int ti8 = ti_beg; ti8 < ti_end; ++ti8) {
                        const int i0 = ti8 << 2;
                        uint64 m0 = (uint64)0u, m1 = (uint64)0u, m2 = (uint64)0u, m3 = (uint64)0u;
                        int64 eq_tile = (int64)0;
                        const bool64 want_eq = v_i32_cmp_grt_b(ties_rem, 0);
#pragma loop_unroll(1)
                        for (int q = 0; q < 4; ++q) {
                            const int iv = i0 + q;
                            if (iv >= nv) break;
                            if (has_bmax128 && !R3B_KEEP(v0 + iv)) continue;
                            const int j_base = (v0 + iv) << 6;
                            int5 sc = {j_base, t, 0, 0, 0};
                            const uint64 u = v_u32_mov_vb(g2m_ord_u16_min256(v_f32_ld_tnsr_b(sc, scores, SW_L0CS)), 0, (uint64)0u,
                                                          v_i32_cmp_less_b(lane_id + j_base, j_end), 0);
                            const int64 kv = *((const int64*)&u);
                            const bool64 ep = v_i32_cmp_eq_b(kv, lo_v);
                            const bool64 take_p = v_i32_cmp_grt_b(kv, lo_v) | (want_eq & ep);
                            eq_tile = v_i32_add_vb(eq_tile, 1, 0, eq_tile, ep, 0);
                            uint64 mv = v_u32_mov_vb((uint64)1u, 0, (uint64)0u, take_p, 0);
                            mv = v_u32_or_vb(mv, 2u, 0, mv, v_i32_cmp_grt_b(kv, q64_ub), 0);
                            if (q == 0) m0 = mv;
                            else if (q == 1) m1 = mv;
                            else if (q == 2) m2 = mv;
                            else             m3 = mv;
                        }
                        ties_rem = ties_rem - g2m_sum64_i32(eq_tile);
                        const ushort128 p01 = convert_uint128_to_ushort128((uint128){m0, m1}, SW_LINEAR);
                        const ushort128 p23 = convert_uint128_to_ushort128((uint128){m2, m3}, SW_LINEAR);
                        const uchar256 pk = convert_ushort256_to_uchar256((ushort256){p01, p23}, SW_LINEAR);
                        const int64 pki = *((const int64*)&pk);
                        const int li2 = (ti8 - ti_beg) << 1;
                        {
                            const uint64 gb = v_u32_mov_vb(bit32_u, 0, (uint64)0u, v_i32_cmp_neq_b(pki & (int64)0x01010101, 0), 0);
                            const int64 mp = g2m_or32_pair_i32(*((const int64*)&gb));
                            g512 = v_i32_sel_eq_i32_b(lane_id, li2,     v_i32_mov_dual_group_all_b(mp, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), g512);
                            g512 = v_i32_sel_eq_i32_b(lane_id, li2 + 1, v_i32_mov_dual_group_all_b(mp, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), g512);
                        }
                        {
                            const uint64 qgb = v_u32_mov_vb(bit32_u, 0, (uint64)0u, v_i32_cmp_neq_b(pki & (int64)0x02020202, 0), 0);
                            const int64 qmp = g2m_or32_pair_i32(*((const int64*)&qgb));
                            q512 = v_i32_sel_eq_i32_b(lane_id, li2,     v_i32_mov_dual_group_all_b(qmp, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), q512);
                            q512 = v_i32_sel_eq_i32_b(lane_id, li2 + 1, v_i32_mov_dual_group_all_b(qmp, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), q512);
                        }
                    }
                    int5 oc = {s << 6, p, t, 0, 0};
                    v_f32_st_tnsr(oc, tmp_val, as_float64(q512));
                    v_i32_st_tnsr(oc, tmp_idx, g512);
                    const uint64 qwb = v_u32_mov_vb(bit32_u, 0, (uint64)0u, v_i32_cmp_neq_b(q512, 0), 0);
                    const int64 qwmp = g2m_or32_pair_i32(*((const int64*)&qwb));
                    meta = v_i32_sel_eq_i32_b(lane_id, 16 + (s << 1),     v_i32_mov_dual_group_all_b(qwmp, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), meta);
                    meta = v_i32_sel_eq_i32_b(lane_id, 16 + (s << 1) + 1, v_i32_mov_dual_group_all_b(qwmp, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), meta);
                    const uint64 wgb = v_u32_mov_vb(bit32_u, 0, (uint64)0u, v_i32_cmp_neq_b(g512, 0), 0);
                    const int64 wmp = g2m_or32_pair_i32(*((const int64*)&wgb));
                    meta = v_i32_sel_eq_i32_b(lane_id, 28 + (s << 1),     v_i32_mov_dual_group_all_b(wmp,  0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0), meta);
                    meta = v_i32_sel_eq_i32_b(lane_id, 28 + (s << 1) + 1, v_i32_mov_dual_group_all_b(wmp,  0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0), meta);
                }
            } else {
                // Fallback (>1.18M keys): exact 32-bit HBM binary search
                int64 lo_v = g2m_min64_i32(vmin);
                int64 hi_v = g2m_max64_i32(vmax);
#pragma loop_unroll(1)
                for (int it = 0; it < 32; ++it) {
                    const int64 mid_v = (lo_v >> 1) + (hi_v >> 1) + ((lo_v | hi_v) & (int64)1);
                    int64 c0 = (int64)0;
                    for (int i = 0; i < nv; ++i) {
                        const int j_base = (v0 + i) << 6;
                        int5 sc = {j_base, t, 0, 0, 0};
                        const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                        const int64 idx_v = lane_id + j_base;
                        const int64 kv = v_i32_sel_less_i32_b(idx_v, j_end, g2m_f32_to_ord_i32(raw), (int64)NEG_INF_KEY);
                        c0 = c0 + v_i32_sel_geq_i32_b(kv, mid_v, 1, 0);
                    }
                    const int64 cnt_v = g2m_sum64_i32(c0);
                    lo_v = v_i32_sel_geq_i32_b(cnt_v, topk, mid_v, lo_v);
                    hi_v = v_i32_sel_geq_i32_b(cnt_v, topk, hi_v, mid_v - 1);
                }
                int64 gt0 = (int64)0;
                for (int i = 0; i < nv; ++i) {
                    const int j_base = (v0 + i) << 6;
                    int5 sc = {j_base, t, 0, 0, 0};
                    const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                    const int64 idx_v = lane_id + j_base;
                    const int64 kv = v_i32_sel_less_i32_b(idx_v, j_end, g2m_f32_to_ord_i32(raw), (int64)NEG_INF_KEY);
                    gt0 = gt0 + v_i32_sel_less_i32_b(idx_v, j_end, v_i32_sel_grt_i32_b(kv, lo_v, 1, 0), 0);
                }
                meta = v_i32_sel_eq_i32_b(lane_id, 1, lo_v, meta);
                meta = v_i32_sel_eq_i32_b(lane_id, 2, g2m_sum64_i32(gt0), meta);
                meta = v_i32_sel_eq_i32_b(lane_id, 12, lo_v, meta);
            }
#undef R3B_KEEP
            if (do_b_bounds) {
                ushort128 t_b86, t_b256;
                FIND_THR16_VLM_2(bmax_off, nb_t16, 86, 256, t_b86, t_b256);
                meta = v_i32_sel_eq_i32_b(lane_id, 13, thr16_to_i64(t_b86), meta);
                meta = v_i32_sel_eq_i32_b(lane_id, 14, thr16_to_i64(t_b256), meta);
            }
            int5 mc = {0, p, t, 0, 0};
            v_i32_st_tnsr(mc, tmp_cnt, meta);
        } else {
            // =========================================================================================
            // PHASE 1: Direct Emit (mode == 2, 0 scores loads!) OR Pigeonhole T_lb Filtered Collect (mode == 0)!
            // =========================================================================================
            if (!stream_mode && clen_act <= topk) continue;

            // Phase 8 W3: Logical-Slot Folding for pruned general trees (ratio == 1, cm == 1):
            // Recompute cand_bmax[b_start .. b_lo - 1] over exact logical ancestor keys so L20 keeps
            // exact 2047 historical blocks + 1 pinned last_blk = b_lo (0 pigeonhole eviction vs T=1 ref!).
            if (p == 0 && cm == 1 && gt_act && ratio == 1) {
                const int num_blocks_blk = (clen_act > 0) ? ((clen_act + 7) >> 3) : 0;
                if (num_blocks_blk > cand_topk_blocks) {
                    const int b_seg = stream_mode ? (seg_idx << 13) : 0;
                    const int rem_k_b = clen_act - k_seg;
                    const int seg_len_b = (rem_k_b <= 0) ? 0 : ((rem_k_b < 65536) ? rem_k_b : 65536);
                    const int nb_seg = stream_mode ? ((seg_len_b + 7) >> 3) : num_blocks_blk;
                    const int b_start = gt_pos0 >> 3;
                    const int b_lo = (clen_act > 0) ? ((clen_act - 1) >> 3) : 0;
                    if (b_start < b_lo) {
                        int vis_p = 0;
                        if (is_mtree) {
                            const int bm = g2m_div_k_fold(t, 6);
                            vis_p = g2m_mtree_vis(pos_buf, bm, t - bm * 6) & 0xffff;
                        } else {
                            int5 vc_p = {37 + t, 0, 0, 0, 0};
                            vis_p = s_i32_ld_g((__global__ int*)gen_addr(vc_p, pos_buf)) & 0xffff;
                        }
                        const int rem_k_s = clen - k_seg;
                        const int sc_lim = stream_mode ? ((rem_k_s < 65536) ? rem_k_s : 65536) : clen;
                        for (int b = b_start; b < b_lo; ++b) {
                            const int b_loc = b - b_seg;
                            if (b_loc < 0 || b_loc >= nb_seg) continue;
                            float bmax = -1.0e30f;
                            int straddle = 0;
                            for (int r = 0; r < 8; ++r) {
                                const int lg = (b << 3) + r;
                                const int pg = (lg < gt_pos0)
                                                   ? lg
                                                   : (gt_pos0 + g2m_gen_tree_nth_anc(vis_p, lg - gt_pos0));
                                const int pg_loc = stream_mode ? (pg - k_seg) : pg;
                                if (pg_loc >= 0 && pg_loc < sc_lim) {
                                    int5 sc_p = {pg_loc, t, 0, 0, 0};
                                    const float sv = s_f32_ld_g((__global__ float*)gen_addr(sc_p, scores));
                                    if (sv > bmax) bmax = sv;
                                } else if (stream_mode) {
                                    straddle = 1;
                                }
                            }
                            if (straddle) bmax = 1.0e30f;
                            int5 bc = {b_loc, t, 0, 0, 0};
                            v_f32_st_tnsr_partial(bc, cand_bmax, (float64)bmax, 0, 0);
                        }
                    }
                }
            }

            int mode = p1_cached_mode;
            int gt_total_cached = p1_cached_gt_tot;
            int n_blk_pruned = p1_cached_n_blk;
            if (mode < 0) {
                int5 mc0 = {5, 0, t, 0, 0};
                mode = s_i32_ld_g((__global__ int*)gen_addr(mc0, tmp_cnt));
                p1_cached_mode = mode;
                if (mode == 2) {
                    mc0[0] = 2;
                    gt_total_cached = s_i32_ld_g((__global__ int*)gen_addr(mc0, tmp_cnt));
                    p1_cached_gt_tot = gt_total_cached;
                }
            }
            int sg_out_k = -1;
            if (stream_mode) {
                if (mode == 4) continue;  // SEG_EMPTY
                if (mode == 3) {          // TAIL_ALL (0 < seg_len <= topk)
                    if (p != 0) {
                        int5 mc = {0, p, t, 0, 0};
                        v_i32_st_tnsr_partial(mc, tmp_cnt, (int64)0, 0, 0);
                        continue;
                    }
                    const int rem_k = clen - k_seg;
                    const int seg_len = (rem_k < 65536) ? rem_k : 65536;
                    const int nv_t = (seg_len + 63) >> 6;
                    for (int v = 0; v < nv_t; ++v) {
                        const int j_base = v << 6;
                        int5 sc = {j_base, t, 0, 0, 0};
                        const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                        const bool64 valid = v_i32_cmp_less_b(lane_id + j_base, seg_len);
                        const float64 ov = v_f32_mov_vb(raw, 0, (float64)(-1.0e30f), valid, 0);
                        const int64 oi = v_i32_mov_vb(lane_id + (k_seg + j_base), 0, (int64)(-1), valid, 0);
                        int5 oc = {j_base, 0, t, 0, 0};
                        v_f32_st_tnsr(oc, tmp_val, ov);
                        v_i32_st_tnsr(oc, tmp_idx, oi);
                    }
                    int5 mc = {0, 0, t, 0, 0};
                    v_i32_st_tnsr_partial(mc, tmp_cnt, (int64)seg_len, 0, 0);
                    continue;
                }
                if (mode == 5) {          // STREAM_FILTER (seg_idx > 0, score > T_run)
                    int5 mc = {0, p, t, 0, 0};
                    const int cnt_p = s_i32_ld_g((__global__ int*)gen_addr(mc, tmp_cnt));
                    if (cnt_p <= 0) continue;

                    const int rem_k_f = clen - k_seg;
                    const int seg_len_f = (rem_k_f < 65536) ? rem_k_f : 65536;
                    const int nvec_f = (seg_len_f + 63) >> 6;
                    const int v0_f = (nvec_f * p) / 24;
                    const int v1_f = (nvec_f * (p + 1)) / 24;

                    if (cnt_p <= topk) {
                        mc[0] = 1;
                        unsigned int vnz0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, tmp_cnt));
                        mc[0] = 2;
                        unsigned int vnz1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, tmp_cnt));

                        int out_k = 0;
                        int64 oi = (int64)(-1);
                        for (int grp = 0; grp < 2 && out_k < topk; ++grp) {
                            unsigned int vm = (grp == 0) ? vnz0 : vnz1;
                            const int i_off = grp << 5;
                            while (vm != 0u && out_k < topk) {
                                const int vb = s_u32_find_first(vm, SW_FIND_ONE | SW_LSB);
                                vm &= (vm - 1u);
                                const int i = i_off + vb;
                                const int w_off = i << 1;
                                int5 bc = {w_off, p, t, 0, 0};
                                const unsigned int w_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, tmp_val));
                                bc[0] = w_off + 1;
                                const unsigned int w_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, tmp_val));
                                const int j_base = (v0_f + i) << 6;
                                for (int hf = 0; hf < 2 && out_k < topk; ++hf) {
                                    unsigned int active = (hf == 0) ? w_lo : w_hi;
                                    const int h_base = j_base + (hf << 5);
                                    while (active != 0u && out_k < topk) {
                                        const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                        active &= (active - 1u);
                                        const int s = h_base + bit;
                                        p1_masks[out_k] = (unsigned int)s;
                                        const int slot = out_k & 63;
                                        oi = v_i32_sel_eq_i32_b(lane_id, slot, k_seg + s, oi);
                                        ++out_k;
                                        if ((out_k & 63) == 0) {
                                            int5 oc = {out_k - 64, p, t, 0, 0};
                                            v_i32_st_tnsr(oc, tmp_idx, oi);
                                            oi = (int64)(-1);
                                        }
                                    }
                                }
                            }
                        }
                        if ((out_k & 63) != 0) {
                            int5 oc = {out_k & ~63, p, t, 0, 0};
                            v_i32_st_tnsr(oc, tmp_idx, oi);
                        }
                        sg_out_k = out_k;
                    } else {
                        // Ultra-rare adversarial overflow guard (cnt_p > 512 in a single <=2752-key slice):
                        // Exact 32-bit F32 scalar binary search emitting exact slice Top-512 (guaranteed superset!).
                        const int s_lo = v0_f << 6;
                        const int s_hi = ((v1_f << 6) < seg_len_f) ? (v1_f << 6) : seg_len_f;
                        int lo_k = NEG_INF_KEY;
                        int hi_k = POS_INF_KEY;
#pragma loop_unroll(1)
                        for (int it = 0; it < 32; ++it) {
                            const int mid_k = (lo_k >> 1) + (hi_k >> 1) + ((lo_k | hi_k) & 1);
                            int cnt_m = 0;
                            for (int s = s_lo; s < s_hi; ++s) {
                                int5 sc = {s, t, 0, 0, 0};
                                const float sv = s_f32_ld_g((__global__ float*)gen_addr(sc, scores));
                                if (g2m_s_f32_to_ord_i32(sv) >= mid_k) ++cnt_m;
                            }
                            if (cnt_m >= topk) lo_k = mid_k;
                            else               hi_k = mid_k - 1;
                        }
                        int gt_cnt_s = 0;
                        for (int s = s_lo; s < s_hi; ++s) {
                            int5 sc = {s, t, 0, 0, 0};
                            const float sv = s_f32_ld_g((__global__ float*)gen_addr(sc, scores));
                            if (g2m_s_f32_to_ord_i32(sv) > lo_k) ++gt_cnt_s;
                        }
                        int ties_s = (gt_cnt_s < topk) ? (topk - gt_cnt_s) : 0;
                        int out_k = 0;
                        float64 ov = (float64)(-1.0e30f);
                        int64 oi = (int64)(-1);
                        for (int s = s_lo; s < s_hi && out_k < topk; ++s) {
                            int5 sc = {s, t, 0, 0, 0};
                            const float sv = s_f32_ld_g((__global__ float*)gen_addr(sc, scores));
                            const int kv = g2m_s_f32_to_ord_i32(sv);
                            if (kv < lo_k) continue;
                            if (kv == lo_k) {
                                if (ties_s <= 0) continue;
                                --ties_s;
                            }
                            const int sl = out_k & 63;
                            ov = v_f32_sel_eq_i32_b(lane_id, sl, sv, ov);
                            oi = v_i32_sel_eq_i32_b(lane_id, sl, k_seg + s, oi);
                            ++out_k;
                            if ((out_k & 63) == 0) {
                                int5 oc = {out_k - 64, p, t, 0, 0};
                                v_f32_st_tnsr(oc, tmp_val, ov);
                                v_i32_st_tnsr(oc, tmp_idx, oi);
                                ov = (float64)(-1.0e30f);
                                oi = (int64)(-1);
                            }
                        }
                        if ((out_k & 63) != 0) {
                            int5 oc = {out_k & ~63, p, t, 0, 0};
                            v_f32_st_tnsr(oc, tmp_val, ov);
                            v_i32_st_tnsr(oc, tmp_idx, oi);
                        }
                        mc[0] = 0;
                        v_i32_st_tnsr_partial(mc, tmp_cnt, (int64)out_k, 0, 0);
                        continue;
                    }
                    if (sg_out_k < 0) continue;
                }
            }
            int N_eff = 0, N_valid = 0, nvec = 0;
            int pruned = 0, fold_gt = 0, gt_vis_p = 0;
            if (sg_out_k < 0) {
            if (n_blk_pruned == -2) {
                n_blk_pruned = -1;
                if (!stream_mode && cm == 2) {
                    int5 cc = {0, t, 0, 0, 0};
                    n_blk_pruned = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
                }
                p1_cached_n_blk = n_blk_pruned;
            }
            pruned = (!stream_mode) && (n_blk_pruned >= 0);
            fold_gt = pruned && gt_act && (ratio == 1);
            if (fold_gt) {
                if (is_mtree) {
                    const int bm = g2m_div_k_fold(t, 6);
                    gt_vis_p = g2m_mtree_vis(pos_buf, bm, t - bm * 6) & 0xffff;
                } else {
                    int5 vc_p = {37 + t, 0, 0, 0, 0};
                    gt_vis_p = s_i32_ld_g((__global__ int*)gen_addr(vc_p, pos_buf)) & 0xffff;
                }
            }
            const int rem_k_p1 = clen - k_seg;
            const int seg_len_p1 = (rem_k_p1 <= 0) ? 0 : ((rem_k_p1 < 65536) ? rem_k_p1 : 65536);
            const int clen_v_p1 = fold_gt ? clen_act : clen;
            N_eff = stream_mode ? seg_len_p1 : (pruned ? (n_blk_pruned << 3) : clen);
            N_valid = (pruned && n_blk_pruned > 0)
                                    ? (((n_blk_pruned - 1) << 3) + (((clen_v_p1 - 1) & 7) + 1))
                                    : N_eff;
            nvec = (N_eff + 63) >> 6;

            if (mode == 2) {
                // Regime 1 Direct Emit with tile-nonzero bitmask skip + cached token metadata (ZERO zero-tile HBM loads!)
                const int nt16_all = (nvec + 1) >> 1;
                const int ti0 = (nt16_all * p) / 24;
                const int gt_total = gt_total_cached;
                int5 epc = {10, p, t, 0, 0};
                const int eq_prefix = s_i32_ld_g((__global__ int*)gen_addr(epc, tmp_cnt));
                epc[0] = 11;
                const unsigned int gt_tnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(epc, tmp_cnt));
                epc[0] = 12;
                const unsigned int eq_tnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(epc, tmp_cnt));
                const int ties_budget = (gt_total < topk) ? (topk - gt_total) : 0;
                int my_ties = (eq_prefix < ties_budget) ? (ties_budget - eq_prefix) : 0;
                unsigned int active_tiles = gt_tnz | ((my_ties > 0) ? eq_tnz : 0u);
                if (active_tiles == 0u) {
                    int5 mc = {0, p, t, 0, 0};
                    v_i32_st_tnsr_partial(mc, tmp_cnt, (int64)0, 0, 0);
                    continue;
                }

                int out_k = 0;
                int64 oi = (int64)(-1);
                int cached_bi = -1;
                int cached_blk = 0;
                while (active_tiles != 0u && out_k < topk) {
                    const int li = s_u32_find_first(active_tiles, SW_FIND_ONE | SW_LSB);
                    const unsigned int tbit = 1u << li;
                    active_tiles ^= tbit;
                    const int has_gt = ((gt_tnz & tbit) != 0u);
                    const int has_eq = (my_ties > 0) && ((eq_tnz & tbit) != 0u);
                    if (!has_gt && !has_eq) continue;
                    const int ti = ti0 + li;
                    const int off_g = li << 2;
                    const int t_base = ti << 7;
                    for (int w = 0; w < 4 && out_k < topk; ++w) {
                        unsigned int gt_w = 0u;
                        if (has_gt) {
                            int5 gc = {off_g + w, p, t, 0, 0};
                            gt_w = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, tmp_val));
                        }
                        unsigned int eq_w = 0u;
                        if (has_eq && my_ties > 0) {
                            int5 gc = {128 + off_g + w, p, t, 0, 0};
                            eq_w = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, tmp_val));
                        }
                        unsigned int active = gt_w | eq_w;
                        if (active == 0u) continue;
                        const int w_base = t_base + (w << 5);
                        while (active != 0u && out_k < topk) {
                            const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                            const unsigned int bm = 1u << bit;
                            active ^= bm;
                            if ((gt_w & bm) == 0u) {
                                if (my_ties <= 0) { active &= gt_w; continue; }
                                --my_ties;
                                if (my_ties == 0) { active &= gt_w; active_tiles &= gt_tnz; }
                            }
                            const int s = w_base + bit;
                            int orig_j = stream_mode ? (k_seg + s) : s;
                            if (pruned) {
                                const int bi = s >> 3;
                                if (bi != cached_bi) {
                                    int5 bc = {bi, t, 0, 0, 0};
                                    cached_blk = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks));
                                    cached_bi = bi;
                                }
                                orig_j = (cached_blk << 3) + (s & 7);
                                if (fold_gt && orig_j >= gt_pos0) {
                                    orig_j = gt_pos0 + g2m_gen_tree_nth_anc(gt_vis_p, orig_j - gt_pos0);
                                }
                            }
                            if (stream_mode) {
                                p1_masks[out_k] = (unsigned int)s;
                            }
                            const int slot = out_k & 63;
                            oi = v_i32_sel_eq_i32_b(lane_id, slot, orig_j, oi);
                            ++out_k;
                            if ((out_k & 63) == 0) {
                                int5 oc = {out_k - 64, p, t, 0, 0};
                                v_i32_st_tnsr(oc, tmp_idx, oi);
                                oi = (int64)(-1);
                            }
                        }
                    }
                }
                if ((out_k & 63) != 0) {
                    int5 oc = {out_k & ~63, p, t, 0, 0};
                    v_i32_st_tnsr(oc, tmp_idx, oi);
                }
                sg_out_k = out_k;
            }
            }
            if (sg_out_k >= 0) {
                if (stream_mode && sg_out_k > 0) {
                    float64 ov = (float64)(-1.0e30f);
                    int c = 0;
#pragma loop_unroll(1)
                    for (; c + 8 <= sg_out_k; c += 8) {
                        int5 sc0 = {(int)p1_masks[c + 0], t, 0, 0, 0};
                        int5 sc1 = {(int)p1_masks[c + 1], t, 0, 0, 0};
                        int5 sc2 = {(int)p1_masks[c + 2], t, 0, 0, 0};
                        int5 sc3 = {(int)p1_masks[c + 3], t, 0, 0, 0};
                        int5 sc4 = {(int)p1_masks[c + 4], t, 0, 0, 0};
                        int5 sc5 = {(int)p1_masks[c + 5], t, 0, 0, 0};
                        int5 sc6 = {(int)p1_masks[c + 6], t, 0, 0, 0};
                        int5 sc7 = {(int)p1_masks[c + 7], t, 0, 0, 0};
                        const float sv0 = s_f32_ld_g((__global__ float*)gen_addr(sc0, scores));
                        const float sv1 = s_f32_ld_g((__global__ float*)gen_addr(sc1, scores));
                        const float sv2 = s_f32_ld_g((__global__ float*)gen_addr(sc2, scores));
                        const float sv3 = s_f32_ld_g((__global__ float*)gen_addr(sc3, scores));
                        const float sv4 = s_f32_ld_g((__global__ float*)gen_addr(sc4, scores));
                        const float sv5 = s_f32_ld_g((__global__ float*)gen_addr(sc5, scores));
                        const float sv6 = s_f32_ld_g((__global__ float*)gen_addr(sc6, scores));
                        const float sv7 = s_f32_ld_g((__global__ float*)gen_addr(sc7, scores));
                        const int sl = c & 63;
                        ov = v_f32_sel_eq_i32_b(lane_id, sl + 0, sv0, ov);
                        ov = v_f32_sel_eq_i32_b(lane_id, sl + 1, sv1, ov);
                        ov = v_f32_sel_eq_i32_b(lane_id, sl + 2, sv2, ov);
                        ov = v_f32_sel_eq_i32_b(lane_id, sl + 3, sv3, ov);
                        ov = v_f32_sel_eq_i32_b(lane_id, sl + 4, sv4, ov);
                        ov = v_f32_sel_eq_i32_b(lane_id, sl + 5, sv5, ov);
                        ov = v_f32_sel_eq_i32_b(lane_id, sl + 6, sv6, ov);
                        ov = v_f32_sel_eq_i32_b(lane_id, sl + 7, sv7, ov);
                        if (sl == 56) {
                            int5 oc = {c - 56, p, t, 0, 0};
                            v_f32_st_tnsr(oc, tmp_val, ov);
                            ov = (float64)(-1.0e30f);
                        }
                    }
                    for (; c < sg_out_k; ++c) {
                        int5 sc = {(int)p1_masks[c], t, 0, 0, 0};
                        const float sv = s_f32_ld_g((__global__ float*)gen_addr(sc, scores));
                        const int sl = c & 63;
                        ov = v_f32_sel_eq_i32_b(lane_id, sl, sv, ov);
                        if (sl == 63) {
                            int5 oc = {c - 63, p, t, 0, 0};
                            v_f32_st_tnsr(oc, tmp_val, ov);
                            ov = (float64)(-1.0e30f);
                        }
                    }
                    if ((sg_out_k & 63) != 0) {
                        int5 oc = {sg_out_k & ~63, p, t, 0, 0};
                        v_f32_st_tnsr(oc, tmp_val, ov);
                    }
                }
                int5 mc = {0, p, t, 0, 0};
                v_i32_st_tnsr_partial(mc, tmp_cnt, (int64)sg_out_k, 0, 0);
                continue;
            }

            // Regime 2 (mode == 0): Pigeonhole T_lb filtered collect!
            int5 mc = {3, p, t, 0, 0};
            const int done = s_i32_ld_g((__global__ int*)gen_addr(mc, tmp_cnt));
            if (done != 0) continue;

            mc[0] = 1; const int lo_s = s_i32_ld_g((__global__ int*)gen_addr(mc, tmp_cnt));
            mc[0] = 2; const int gt_cnt = s_i32_ld_g((__global__ int*)gen_addr(mc, tmp_cnt));
            mc[0] = 4; const int use_bm = s_i32_ld_g((__global__ int*)gen_addr(mc, tmp_cnt));

            const int v0 = (nvec * p) / 24;
            const int v1 = (nvec * (p + 1)) / 24;
            const int nv = v1 - v0;
            const int j_end = ((v1 << 6) < N_valid) ? (v1 << 6) : N_valid;

            int out_k = 0;
            float64 ov = (float64)(-1.0e30f);
            int64 oi = (int64)(-1);

            if (use_bm != 0) {
                // Compute global Pigeonhole lower bound T_lb = max(min(q_22), 8th-largest(q_64), max(q_512)) ONCE per token t!
                unsigned int T_lb;
                if (t == p1_cached_tlb_t) {
                    T_lb = p1_cached_tlb;
                } else {
                    unsigned int min_q22 = 65535u;
                    unsigned int max_q512 = 0u;
                    unsigned int t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u, t4 = 0u, t5 = 0u, t6 = 0u, t7 = 0u;
#pragma loop_unroll(1)
                    for (int q = 0; q < 24; ++q) {
                        int5 qc = {10, q, t, 0, 0};
                        const unsigned int v22 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(qc, tmp_cnt));
                        qc[0] = 11;
                        const unsigned int v64 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(qc, tmp_cnt));
                        qc[0] = 12;
                        const unsigned int v512 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(qc, tmp_cnt));
                        if (v22 < min_q22) min_q22 = v22;
                        if (v512 > max_q512) max_q512 = v512;
                        if (v64 > t7) {
                            t7 = v64;
                            if (t7 > t6) { unsigned int x = t6; t6 = t7; t7 = x; }
                            if (t6 > t5) { unsigned int x = t5; t5 = t6; t6 = x; }
                            if (t5 > t4) { unsigned int x = t4; t4 = t5; t5 = x; }
                            if (t4 > t3) { unsigned int x = t3; t3 = t4; t4 = x; }
                            if (t3 > t2) { unsigned int x = t2; t2 = t3; t3 = x; }
                            if (t2 > t1) { unsigned int x = t1; t1 = t2; t2 = x; }
                            if (t1 > t0) { unsigned int x = t0; t0 = t1; t1 = x; }
                        }
                    }
                    T_lb = (min_q22 > t7) ? min_q22 : t7;
                    if (max_q512 > T_lb) T_lb = max_q512;
                    p1_cached_tlb = T_lb;
                    p1_cached_tlb_t = t;
                }

                const unsigned int thr16_s = (unsigned int)lo_s;
                const unsigned int eff_thr = (T_lb > thr16_s) ? T_lb : thr16_s;
                int ties_left = (eff_thr > thr16_s) ? topk : ((gt_cnt < topk) ? (topk - gt_cnt) : 0);

                int5 q64c = {11, p, t, 0, 0};
                const unsigned int my_q64 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(q64c, tmp_cnt));
                q64c[0] = 9;
                const unsigned int meta9 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(q64c, tmp_cnt));
                const int nt16 = (nv + 1) >> 1;
                const int use_gt64 = (T_lb > my_q64);

                int cached_bi = -1;
                int cached_blk = 0;
                if (use_bm == 2) {
                    // Phase 9C-4B (774K..1.18M): 100% Vector-Load g64_mask fast bypass (eff_thr > q64_ub -> <=63 bits = <=252 keys, 0 scalar score loads!)
                    const int nt8 = (nv + 3) >> 2;
                    const int n_words8 = nt8 << 1;
                    const int n_wnz8 = (n_words8 + 31) >> 5;  // <= 12
                    const int use_g64_vec = (eff_thr > meta9) && (topk >= 256);
                    const int wnz_off = use_g64_vec ? 16 : 28;
#pragma loop_unroll(1)
                    for (int m = 0; m < n_wnz8; ++m) {
                        int5 wc = {wnz_off + m, p, t, 0, 0};
                        unsigned int wm = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(wc, tmp_cnt));
                        wnz_slm[m] = wm;
                        while (wm != 0u) {
                            const int wb = s_u32_find_first(wm, SW_FIND_ONE | SW_LSB);
                            wm &= (wm - 1u);
                            const int w = (m << 5) + wb;
                            int5 bc = {w, p, t, 0, 0};
                            p1_masks[w] = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, use_g64_vec ? tmp_val : tmp_idx));
                        }
                    }
                    if (use_g64_vec) {
#pragma loop_unroll(1)
                        for (int m = 0; m < n_wnz8 && out_k < topk; ++m) {
                            unsigned int wm = wnz_slm[m];
                            while (wm != 0u && out_k < topk) {
                                const int wb = s_u32_find_first(wm, SW_FIND_ONE | SW_LSB);
                                wm &= (wm - 1u);
                                const int w = (m << 5) + wb;
                                const unsigned int active = p1_masks[w];
                                const int w_base = (v0 << 6) + (w << 7);
                                for (int hf = 0; hf < 2 && out_k < topk; ++hf) {
                                    unsigned int half_m = (hf == 0) ? (active & 0xffffu) : (active >> 16);
                                    if (half_m == 0u) continue;
                                    const int j_base = w_base + (hf << 6);
                                    int5 sc = {j_base, t, 0, 0, 0};
                                    const float64 sv_v = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                                    while (half_m != 0u && out_k < topk) {
                                        const int bit = s_u32_find_first(half_m, SW_FIND_ONE | SW_LSB);
                                        half_m &= (half_m - 1u);
                                        const int l0 = bit << 2;
#pragma loop_unroll(1)
                                        for (int r = 0; r < 4 && out_k < topk; ++r) {
                                            const int s = j_base + l0 + r;
                                            if (s >= j_end) break;
                                            const int slot = out_k & 63;
                                            ov = v_f32_sel_eq_i32_b(lane_id, slot, bcast_lane64_f32_nosw(sv_v, swap_g, l0 + r), ov);
                                            oi = v_i32_sel_eq_i32_b(lane_id, slot, stream_mode ? (k_seg + s) : s, oi);
                                            ++out_k;
                                            if ((out_k & 63) == 0) {
                                                int5 oc = {out_k - 64, p, t, 0, 0};
                                                v_f32_st_tnsr(oc, tmp_val, ov);
                                                v_i32_st_tnsr(oc, tmp_idx, oi);
                                                ov = (float64)(-1.0e30f);
                                                oi = (int64)(-1);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // Single-flush 2-group HBM MLP across sparse bitmasks (zero duplicate emit loops).
                        int m = 0, w_base = 0, n_g = 0, done_scan = 0;
                        unsigned int wm = 0u, active = 0u;
                        while (!done_scan && out_k < topk) {
                            while (active == 0u && !done_scan) {
                                while (wm == 0u && m < n_wnz8) wm = wnz_slm[m++];
                                if (wm == 0u) { done_scan = 1; break; }
                                const int wb = s_u32_find_first(wm, SW_FIND_ONE | SW_LSB);
                                wm &= (wm - 1u);
                                const int w = ((m - 1) << 5) + wb;
                                active = p1_masks[w];
                                w_base = (v0 << 6) + (w << 7);
                            }
                            if (!done_scan) {
                                const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                active &= (active - 1u);
                                const int g_base = w_base + (bit << 2);
                                if (g_base >= j_end) done_scan = 1;
                                else cs_slm[n_g++] = g_base;
                            }
                            if (n_g == 0) continue;
                            if (n_g < 2 && !done_scan && cs_slm[n_g - 1] + 4 <= j_end) continue;
#pragma loop_unroll(1)
                            for (int gi = 0; gi < n_g && out_k < topk; ++gi) {
                                const int g0 = cs_slm[gi];
                                const int ng = ((g0 + 4) <= j_end) ? 4 : (j_end - g0);
                                int5 a0 = {g0, t, 0, 0, 0};
                                float svs[4];
#pragma loop_unroll(1)
                                for (int r = 0; r < ng; ++r) {
                                    a0[0] = g0 + r;
                                    svs[r] = s_f32_ld_g((__global__ float*)gen_addr(a0, scores));
                                }
#pragma loop_unroll(1)
                                for (int r = 0; r < ng && out_k < topk; ++r) {
                                    const float sv = svs[r];
                                    unsigned int k16 = g2m_s_f32_to_ord_u16(sv);
                                    if (k16 < 256u) k16 = 256u;
                                    if (k16 < eff_thr) continue;
                                    if (k16 == eff_thr) {
                                        if (ties_left <= 0) continue;
                                        --ties_left;
                                    }
                                    const int slot = out_k & 63;
                                    ov = v_f32_sel_eq_i32_b(lane_id, slot, sv, ov);
                                    oi = v_i32_sel_eq_i32_b(lane_id, slot, stream_mode ? (k_seg + g0 + r) : (g0 + r), oi);
                                    ++out_k;
                                    if ((out_k & 63) == 0) {
                                        int5 oc = {out_k - 64, p, t, 0, 0};
                                        v_f32_st_tnsr(oc, tmp_val, ov);
                                        v_i32_st_tnsr(oc, tmp_idx, oi);
                                        ov = (float64)(-1.0e30f);
                                        oi = (int64)(-1);
                                    }
                                }
                            }
                            n_g = 0;
                        }
                    }
                } else {
                    // Phase 9C-4B: Unified 100% Vector-Load g64/sw_tnz collect (ALL non-boundary tiles use
                    // v_f32_ld_tnsr_b; g64 sets ti_cut = -1, sw_tnz reads cut_pk so at most 1 boundary tile checks r_cut).
                    const int is_g64 = (use_gt64 && meta9 == 1u);
                    const int n_tnz = (nt16 + 31) >> 5;  // <= 4 (g64) or <= 8 (sw_tnz)
                    const int wnz_off = is_g64 ? 16 : 48;
                    int ti_cut = -1;
                    int r_cut = 0;
                    if (!is_g64) {
                        int5 efc = {8, p, t, 0, 0};
                        const int cut_pk = s_i32_ld_g((__global__ int*)gen_addr(efc, tmp_cnt));
                        ti_cut = cut_pk & 255;
                        r_cut = cut_pk >> 8;
                    }
#pragma loop_unroll(1)
                    for (int m = 0; m < n_tnz; ++m) {
                        int5 wc = {wnz_off + m, p, t, 0, 0};
                        unsigned int tm = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(wc, tmp_cnt));
                        wnz_slm[m] = tm;
                        while (tm != 0u) {
                            const int tb = s_u32_find_first(tm, SW_FIND_ONE | SW_LSB);
                            tm &= (tm - 1u);
                            const int ti = (m << 5) + tb;
                            const int w0 = ti << 2;
                            if (!is_g64 && ti < 128) {
                                int5 tc0 = {w0 + 0, p, t, 0, 0}, tc1 = {w0 + 1, p, t, 0, 0};
                                int5 tc2 = {w0 + 2, p, t, 0, 0}, tc3 = {w0 + 3, p, t, 0, 0};
                                p1_masks[w0 + 0] = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc0, tmp_idx));
                                p1_masks[w0 + 1] = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc1, tmp_idx));
                                p1_masks[w0 + 2] = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc2, tmp_idx));
                                p1_masks[w0 + 3] = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(tc3, tmp_idx));
                            } else {
                                const int vw0 = is_g64 ? w0 : ((ti - 128) << 2);
                                int5 vc0 = {vw0 + 0, p, t, 0, 0}, vc1 = {vw0 + 1, p, t, 0, 0};
                                int5 vc2 = {vw0 + 2, p, t, 0, 0}, vc3 = {vw0 + 3, p, t, 0, 0};
                                p1_masks[w0 + 0] = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(vc0, tmp_val));
                                p1_masks[w0 + 1] = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(vc1, tmp_val));
                                p1_masks[w0 + 2] = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(vc2, tmp_val));
                                p1_masks[w0 + 3] = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(vc3, tmp_val));
                            }
                        }
                    }
#pragma loop_unroll(1)
                    for (int m = 0; m < n_tnz && out_k < topk; ++m) {
                        unsigned int tm = wnz_slm[m];
                        while (tm != 0u && out_k < topk) {
                            const int tb = s_u32_find_first(tm, SW_FIND_ONE | SW_LSB);
                            tm &= (tm - 1u);
                            const int ti = (m << 5) + tb;
                            const int w0 = ti << 2;
                            if (ti != ti_cut) {
                                for (int v2 = 0; v2 < 2 && out_k < topk; ++v2) {
                                    const unsigned int wl = p1_masks[w0 + (v2 << 1)];
                                    const unsigned int wh = p1_masks[w0 + (v2 << 1) + 1];
                                    if ((wl | wh) == 0u) continue;
                                    const int j_base = (v0 + (ti << 1) + v2) << 6;
                                    int5 sc = {j_base, t, 0, 0, 0};
                                    const float64 sv_v = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                                    for (int hf = 0; hf < 2 && out_k < topk; ++hf) {
                                        unsigned int active = (hf == 0) ? wl : wh;
                                        const int l_off = hf << 5;
                                        while (active != 0u && out_k < topk) {
                                            const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                            active &= (active - 1u);
                                            const int s = j_base + l_off + bit;
                                            if (s >= j_end) break;
                                            int orig_j = stream_mode ? (k_seg + s) : s;
                                            if (pruned) {
                                                const int bi = s >> 3;
                                                if (bi != cached_bi) {
                                                    int5 bc = {bi, t, 0, 0, 0};
                                                    cached_blk = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks));
                                                    cached_bi = bi;
                                                }
                                                orig_j = (cached_blk << 3) + (s & 7);
                                                if (fold_gt && orig_j >= gt_pos0) {
                                                    orig_j = gt_pos0 + g2m_gen_tree_nth_anc(gt_vis_p, orig_j - gt_pos0);
                                                }
                                            }
                                            const int slot = out_k & 63;
                                            ov = v_f32_sel_eq_i32_b(lane_id, slot, bcast_lane64_f32_nosw(sv_v, swap_g, l_off + bit), ov);
                                            oi = v_i32_sel_eq_i32_b(lane_id, slot, orig_j, oi);
                                            ++out_k;
                                            if ((out_k & 63) == 0) {
                                                int5 oc = {out_k - 64, p, t, 0, 0};
                                                v_f32_st_tnsr(oc, tmp_val, ov);
                                                v_i32_st_tnsr(oc, tmp_idx, oi);
                                                ov = (float64)(-1.0e30f);
                                                oi = (int64)(-1);
                                            }
                                        }
                                    }
                                }
                            } else {
                                // Single boundary tile (<=128 keys): emit all k16 > thr16_s + first r_cut ties!
                                for (int ww = 0; ww < 4 && out_k < topk; ++ww) {
                                    unsigned int active = p1_masks[w0 + ww];
                                    if (active == 0u) continue;
                                    const int w_base = (v0 << 6) + ((w0 + ww) << 5);
                                    while (active != 0u && out_k < topk) {
                                        const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                        active &= (active - 1u);
                                        const int s = w_base + bit;
                                        if (s >= j_end) break;
                                        int5 sc = {s, t, 0, 0, 0};
                                        const float sv = s_f32_ld_g((__global__ float*)gen_addr(sc, scores));
                                        const unsigned int k16 = g2m_s_f32_to_ord_u16(sv);
                                        if (k16 < thr16_s) continue;
                                        if (k16 == thr16_s) {
                                            if (r_cut <= 0) continue;
                                            --r_cut;
                                        }
                                        int orig_j = stream_mode ? (k_seg + s) : s;
                                        if (pruned) {
                                            const int bi = s >> 3;
                                            if (bi != cached_bi) {
                                                int5 bc = {bi, t, 0, 0, 0};
                                                cached_blk = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks));
                                                cached_bi = bi;
                                            }
                                            orig_j = (cached_blk << 3) + (s & 7);
                                            if (fold_gt && orig_j >= gt_pos0) {
                                                orig_j = gt_pos0 + g2m_gen_tree_nth_anc(gt_vis_p, orig_j - gt_pos0);
                                            }
                                        }
                                        const int slot = out_k & 63;
                                        ov = v_f32_sel_eq_i32_b(lane_id, slot, sv, ov);
                                        oi = v_i32_sel_eq_i32_b(lane_id, slot, orig_j, oi);
                                        ++out_k;
                                        if ((out_k & 63) == 0) {
                                            int5 oc = {out_k - 64, p, t, 0, 0};
                                            v_f32_st_tnsr(oc, tmp_val, ov);
                                            v_i32_st_tnsr(oc, tmp_idx, oi);
                                            ov = (float64)(-1.0e30f);
                                            oi = (int64)(-1);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else {
                // Fallback (>774K keys)
                int ties_left = (gt_cnt < topk) ? (topk - gt_cnt) : 0;
                for (int i = 0; i < nv && out_k < topk; ++i) {
                    const int j0 = (v0 + i) << 6;
                    const int j1 = ((j0 + 64) < j_end) ? (j0 + 64) : j_end;
#pragma loop_unroll(1)
                    for (int j = j0; j < j1 && out_k < topk; ++j) {
                        int5 sc = {j, t, 0, 0, 0};
                        const float sv = s_f32_ld_g((__global__ float*)gen_addr(sc, scores));
                        const int kv = g2m_s_f32_to_ord_i32(sv);
                        int take = 0;
                        if (kv > lo_s) {
                            take = 1;
                        } else if (kv == lo_s && ties_left > 0) {
                            --ties_left;
                            take = 1;
                        }
                        if (take) {
                            const int slot = out_k & 63;
                            ov = v_f32_sel_eq_i32_b(lane_id, slot, sv, ov);
                            oi = v_i32_sel_eq_i32_b(lane_id, slot, stream_mode ? (k_seg + j) : j, oi);
                            ++out_k;
                            if ((out_k & 63) == 0) {
                                int5 oc = {out_k - 64, p, t, 0, 0};
                                v_f32_st_tnsr(oc, tmp_val, ov);
                                v_i32_st_tnsr(oc, tmp_idx, oi);
                                ov = (float64)(-1.0e30f);
                                oi = (int64)(-1);
                            }
                        }
                    }
                }
            }

            if ((out_k & 63) != 0) {
                int5 oc = {out_k & ~63, p, t, 0, 0};
                v_f32_st_tnsr(oc, tmp_val, ov);
                v_i32_st_tnsr(oc, tmp_idx, oi);
            }
            mc[0] = 0;
            v_i32_st_tnsr_partial(mc, tmp_cnt, (int64)out_k, 0, 0);
        }
    }
}
