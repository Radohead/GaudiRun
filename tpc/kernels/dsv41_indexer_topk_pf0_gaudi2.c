// DSV4.1f Prefill 1-Token-Per-Workitem Indexer Top-K Phase 0 (Threshold + Contiguous Bitmap Packing).
// Split from Phase 1 into its own kernel for 0 VLM spills, 0 SLM spills, and tight VLIW inner loops.
// Table-free (0 LOOKUP, 0 CALC_FP_SPECIAL), 100% deterministic ascending tie-break.
//
// Tensors (TPC dim 0 fastest):
//   0: scores          f32 [isc_stride, T]
//   1: pos_buf         i32 [1]
//   2: cand_blocks     i32 [2048, T]
//   3: cand_cnt        i32 [64, T]     ([0]=L20 nb, [21]=T_run f32 running 512th threshold)
//   4: cand_bmax       f32 [bmax_stride, T]
//   5: bm_buf          f32 [12288, T]  (aliases topk_tmp_val; mode 2: [0..2047]=gt_bm, [2048..4095]=eq_bm; mode 6: p0/S_gt/S_eq)
//   6: meta_buf        i32 [64, T]     (aliases topk_tmp_cnt; [0..15]=gt_tnz, [16..31]=eq_tnz, [32]=mode, [33]=gt_cnt/cnt_s, [34]=b_use_bm, [35]=gt_b, [36..37]=b_tnz)
//   7: c_idxs          i32 [512, T]
//   8: stream_topk_val f32 [512, T]
//   9: stream_cand_val f32 [2048, T]
// Index space: [T].
// Params: ratio (2 or 1), is_prefill (1), cand_mode (bits[0..7]=0/1/2, 0x200=stream, 0x400=no_filter, bits[16..23]=seg_idx),
//         topk (512), cand_topk_blocks (2048), phase (0).
#include "g2m_math_gaudi2.h"

#define MAX_TILES16     252
#define MAX_R1_KEYS     32896

__local__ ushort128 k16_buf[MAX_TILES16];  // 64,512 B VLM
__local__ uchar256  sh_vlm[5];             //  1,280 B VLM (total VLM = 65,792 B < 80 KiB -> 0 spills!)

static inline uint64 ord_u16_min256_fast(float64 raw) {
    const uint64 bits = as_uint64(raw + 0.0f) >> 16;
    const uint64 ord = v_u32_sel_grt_u32_b(bits, 32767u, (~bits) & 65535u, bits ^ 32768u);
    return v_u32_max_b(ord, 256u);
}

// Fast 0-multiply 128-bit predicate pack reusing precomputed sh4/sh2/sh1!
static inline uint64 pack128_fast(bool128 predicate, uint64 lane, uchar256 sh4, uchar256 sh2, uchar256 sh1) {
    const uint64 nibble = v_u32_mov_i1_b(from_bool128(predicate));
    const uint64 pair = (nibble & 1u) | ((nibble >> 1) & 2u);
    uint64 bits = pair << ((lane & 15u) << 1);
    bits |= v_u32_mov_group_b(bits, 0xffffffff, 63, 0);
    bits |= v_u32_shuffle_b(bits, sh4, 0, 0);
    bits |= v_u32_shuffle_b(bits, sh2, 0, 0);
    bits |= v_u32_shuffle_b(bits, sh1, 0, 0);
    uint64 words = v_u32_mov_dual_group_b(bits, 0x000000f0, 1, 0, SW_WR_LOWER_GROUP, bits);
    words = v_u32_mov_dual_group_b(bits, 0x00000f00, 2, 0, SW_WR_LOWER_GROUP, words);
    return v_u32_mov_dual_group_b(bits, 0x0000f000, 3, 0, SW_WR_LOWER_GROUP, words);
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

static inline uint64 bcast_lane0_u32(uint64 v) {
    const uint64 g0 = v_u32_shuffle_b(v, (uchar256)0x80u, 0, v);
    return v_u32_mov_dual_group_all_b(g0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
}

void main(tensor scores, tensor pos_buf, tensor cand_blocks, tensor cand_cnt, tensor cand_bmax,
          tensor bm_buf, tensor meta_buf, tensor c_idxs, tensor stream_topk_val, tensor stream_cand_val,
          int ratio, int is_prefill, int cand_mode, int topk, int cand_topk_blocks, int phase)
{
    (void)cand_blocks;
    (void)stream_topk_val;
    (void)phase;
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int T = get_dim_size(c_idxs, 1);

    int5 pc = {0, 0, 0, 0, 0};
    const int start_pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    const int end_pos = start_pos + T;
    const int cmp_len_base = (ratio == 2) ? (end_pos >> 1) : end_pos;

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_id = (int64)lanes_u;
    const uint64 l8 = lanes_u & 7u;
    const int64 l8_i = (int64)l8;
    const uint64 g1_bit = (lanes_u & 8u) << 2;
    const uint64 u4 = ((l8 ^ 4u) | g1_bit | 0x80u) * 0x01010101u;
    const uint64 u2 = ((l8 ^ 2u) | g1_bit | 0x80u) * 0x01010101u;
    const uint64 u1 = ((l8 ^ 1u) | g1_bit | 0x80u) * 0x01010101u;
    const uint64 u_mod2 = ((l8 & 1u) | g1_bit | 0x80u) * 0x01010101u;
    const uint64 u_mod4 = ((l8 & 3u) | g1_bit | 0x80u) * 0x01010101u;
    sh_vlm[0] = *((uchar256*)&u4);
    sh_vlm[1] = *((uchar256*)&u2);
    sh_vlm[2] = *((uchar256*)&u1);
    sh_vlm[3] = *((uchar256*)&u_mod2);
    sh_vlm[4] = *((uchar256*)&u_mod4);
    const int64 quad_id = lane_id >> 2;
    const uint64 bit32_u = ((uint64)1u) << (lanes_u & 31u);
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    const int cm = cand_mode & 0xff;
    const int stream_mode = ((cand_mode & 0x200) != 0);
    const int no_filter = ((cand_mode & 0x400) != 0);
    const int rev_mode = ((cand_mode & 0x800) != 0);
    const int rev_first = ((cand_mode & 0x1000) != 0);
    const int vpu_radix = ((cand_mode & 0x2000) != 0);
    const int fused_reduce = ((cand_mode & 0x4000) != 0) && (cm == 0);
    const int seg_idx = stream_mode ? ((cand_mode >> 16) & 0xff) : 0;
    const int k_seg = seg_idx << 16;
    const int b_seg = seg_idx << 13;

    for (int t = start[0]; t < end[0]; ++t) {
        const int clen = is_prefill ? ((ratio == 2) ? ((start_pos + t + 1) >> 1) : (start_pos + t + 1)) : cmp_len_base;
        const int num_blocks = (clen > 0) ? ((clen + 7) >> 3) : 0;

        if (!stream_mode && clen <= topk) {
            if (cm == 1) {
                int5 cc = {0, t, 0, 0, 0};
                v_i32_st_tnsr_partial(cc, cand_cnt, (int64)(-1), 0, 0);
            }
            int5 mc = {32, t, 0, 0, 0};
            v_i32_st_tnsr_partial(mc, meta_buf, (int64)1, 0, 0);  // mode == 1: DIRECT_ALL
            continue;
        }

        int N_eff = clen;
        int N_valid = clen;
        if (stream_mode) {
            const int rem_k = clen - k_seg;
            const int seg_len = (rem_k <= 0) ? 0 : ((rem_k < 65536) ? rem_k : 65536);
            if (seg_len <= 0) {
                int5 mc = {32, t, 0, 0, 0};
                v_i32_st_tnsr_partial(mc, meta_buf, (int64)4, 0, 0);  // mode == 4: SEG_EMPTY
                continue;
            }
            N_eff = seg_len;
            N_valid = seg_len;
        } else {
            int n_blk_pruned = -1;
            if (cm == 2) {
                int5 cc = {0, t, 0, 0, 0};
                n_blk_pruned = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
            }
            const int pruned = (n_blk_pruned >= 0);
            N_eff = pruned ? (n_blk_pruned << 3) : clen;
            N_valid = (pruned && n_blk_pruned > 0)
                          ? (((n_blk_pruned - 1) << 3) + (((clen - 1) & 7) + 1))
                          : N_eff;
        }

        const int nvec = (N_eff + 63) >> 6;
        const int nt16_all = (nvec + 1) >> 1;  // <= 512

        // 1. Optional L20 Candidate Block-Max + Exact VLM Top-2048 Block Search
        int b_use_bm = 0;
        int64 gt_b = (int64)0;
        uint64 b_tnz0 = (uint64)0u;
        uint64 b_tnz1 = (uint64)0u;
        if (cm == 1) {
            if (num_blocks <= cand_topk_blocks) {
                if (seg_idx == 0) {
                    int5 cc = {0, t, 0, 0, 0};
                    v_i32_st_tnsr_partial(cc, cand_cnt, (int64)(-1), 0, 0);
                }
            } else {
                const uchar256 sh4 = sh_vlm[0], sh2 = sh_vlm[1], sh1 = sh_vlm[2], sh_mod2 = sh_vlm[3];
#pragma loop_unroll(1)
                for (int i = 0; i < nvec; ++i) {
                    const int j_base = i << 6;
                    int5 sc = {j_base, t, 0, 0, 0};
                    const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                    const float64 sv = v_f32_sel_less_i32_b(lane_id + j_base, N_valid, raw, (float64)(-1.0e30f));
                    const float64 m8 = compute_bmax8(sv, sh4, sh2, sh1, sh_mod2, l8_i, swap_g);
                    int5 bc = {i << 3, t, 0, 0, 0};
                    v_f32_st_tnsr_partial(bc, cand_bmax, m8, 7, 0);
                }

                const int nb_seg = (N_eff + 7) >> 3;  // <= 8192
                const int last_blk = (clen - 1) >> 3;
                const int has_last = (last_blk >= b_seg) && (last_blk < b_seg + nb_seg);
                const int loc_last = has_last ? (last_blk - b_seg) : -1;
                int prev_b = 0;
                if (stream_mode && seg_idx > 0) {
                    int5 cc0 = {0, t, 0, 0, 0};
                    prev_b = s_i32_ld_g((__global__ int*)gen_addr(cc0, cand_cnt));
                    if (prev_b < 0) prev_b = 0;
                    if (prev_b > cand_topk_blocks) prev_b = cand_topk_blocks;
                }
                const int need_b = has_last ? (cand_topk_blocks - 1) : cand_topk_blocks;
                if (prev_b + nb_seg <= cand_topk_blocks) {
                    b_use_bm = 3;  // COPY_ALL
                } else {
                    b_use_bm = 2;
                    const int nb_vec_r = (prev_b + 63) >> 6;
                    const int nt16_r = (nb_vec_r + 1) >> 1;  // <= 16
                    const int nb_vec_s = (nb_seg + 63) >> 6;
                    const int nt16_s = (nb_vec_s + 1) >> 1;  // <= 64
                    for (int ti = 0; ti < nt16_r; ++ti) {
                        const int v0 = ti << 1;
                        uint64 k0 = (uint64)0u, k1 = (uint64)0u;
                        for (int hf = 0; hf < 2; ++hf) {
                            const int v = v0 + hf;
                            if (v >= nb_vec_r) break;
                            const int b_base = v << 6;
                            int5 bc = {b_base, t, 0, 0, 0};
                            const float64 bv = v_f32_ld_tnsr_b(bc, stream_cand_val, SW_L0CS);
                            const bool64 valid = v_i32_cmp_less_b(lane_id + b_base, prev_b);
                            const uint64 ku = v_u32_mov_vb(g2m_f32_to_ord_u16(bv), 0, (uint64)0u, valid, 0);
                            if (hf == 0) k0 = ku; else k1 = ku;
                        }
                        k16_buf[ti] = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                    }
                    for (int ti = 0; ti < nt16_s; ++ti) {
                        const int v0 = ti << 1;
                        uint64 k0 = (uint64)0u, k1 = (uint64)0u;
                        for (int hf = 0; hf < 2; ++hf) {
                            const int v = v0 + hf;
                            if (v >= nb_vec_s) break;
                            const int b_base = v << 6;
                            int5 bc = {b_base, t, 0, 0, 0};
                            const float64 bv = v_f32_ld_tnsr_b(bc, cand_bmax, SW_L0CS);
                            bool64 valid = v_i32_cmp_less_b(lane_id + b_base, nb_seg);
                            if (has_last) valid = valid & v_i32_cmp_neq_b(lane_id + b_base, loc_last);
                            const uint64 ku = v_u32_mov_vb(g2m_f32_to_ord_u16(bv), 0, (uint64)0u, valid, 0);
                            if (hf == 0) k0 = ku; else k1 = ku;
                        }
                        k16_buf[16 + ti] = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                    }
                    ushort128 thr_b16 = (ushort128)0;
#pragma loop_unroll(1)
                    for (int bit = 15; bit >= 0; --bit) {
                        const ushort128 trial = thr_b16 | (ushort128)(1u << bit);
                        short128 c0 = (short128)0, c1 = (short128)0;
                        for (int ti = 0; ti < nt16_r; ++ti)
                            c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k16_buf[ti], trial), 0);
                        int ti = 0;
#pragma loop_unroll(1)
                        for (; ti + 2 <= nt16_s; ti += 2) {
                            c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k16_buf[16 + ti + 0], trial), 0);
                            c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k16_buf[16 + ti + 1], trial), 0);
                        }
                        if (ti < nt16_s)
                            c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k16_buf[16 + ti], trial), 0);
                        const uint64 cnt_u = as_uint64(g2m_sum128_i16(c0 + c1));
                        const ushort128 cnt16 = convert_uint128_to_ushort128((uint128){cnt_u, cnt_u}, SW_LINEAR);
                        thr_b16 = v_u16_sel_geq_u16_b(cnt16, (unsigned short)need_b, trial, thr_b16);
                    }
                    short128 gt_s16 = (short128)0;
                    const uchar256 sh_mod4 = sh_vlm[4];
                    for (int ti = 0; ti < nt16_r; ++ti) {
                        const ushort128 kv = k16_buf[ti];
                        const bool128 live = v_u16_cmp_grt_b(kv, (unsigned short)0);
                        const bool128 gp = live & v_u16_cmp_grt_b(kv, thr_b16);
                        const bool128 ep = live & v_u16_cmp_eq_b(kv, thr_b16);
                        gt_s16 = v_i16_add_vb(gt_s16, 1, 0, gt_s16, gp, 0);
                        const uint64 gw = pack128_fast(gp, lanes_u, sh4, sh2, sh1);
                        const uint64 ew = pack128_fast(ep, lanes_u, sh4, sh2, sh1);
                        const uint64 ew_s = v_u32_shuffle_b(ew, sh_mod4, 0, ew);
                        const uint64 p8 = v_u32_sel_less_i32_b(lane_id, 4, gw, ew_s);
                        int5 bc = {8768 + (ti << 3), t, 0, 0, 0};
                        v_f32_st_tnsr_partial(bc, cand_bmax, as_float64(p8), 7, 0);
                    }
                    const int s_bm_base = stream_mode ? 8192 : 0;
#pragma loop_unroll(1)
                    for (int ti = 0; ti < nt16_s; ++ti) {
                        const ushort128 kv = k16_buf[16 + ti];
                        const bool128 live = v_u16_cmp_grt_b(kv, (unsigned short)0);
                        const bool128 gp = live & v_u16_cmp_grt_b(kv, thr_b16);
                        const bool128 ep = live & v_u16_cmp_eq_b(kv, thr_b16);
                        gt_s16 = v_i16_add_vb(gt_s16, 1, 0, gt_s16, gp, 0);
                        const uint64 gw = pack128_fast(gp, lanes_u, sh4, sh2, sh1);
                        const uint64 ew = pack128_fast(ep, lanes_u, sh4, sh2, sh1);
                        uint64 m_or = gw | ew;
                        m_or = m_or | v_u32_shuffle_b(m_or, sh2, 0, m_or);
                        m_or = m_or | v_u32_shuffle_b(m_or, sh1, 0, m_or);
                        const bool64 nz = v_u32_cmp_neq_b(m_or, 0u);
                        if (ti < 32) b_tnz0 = v_u32_or_vb(b_tnz0, 1u << ti, 0, b_tnz0, nz, 0);
                        else         b_tnz1 = v_u32_or_vb(b_tnz1, 1u << (ti - 32), 0, b_tnz1, nz, 0);
                        const uint64 ew_s = v_u32_shuffle_b(ew, sh_mod4, 0, ew);
                        const uint64 p8 = v_u32_sel_less_i32_b(lane_id, 4, gw, ew_s);
                        int5 bc = {s_bm_base + (ti << 3), t, 0, 0, 0};
                        v_f32_st_tnsr_partial(bc, cand_bmax, as_float64(p8), 7, 0);
                    }
                    gt_b = g2m_sum128_i16(gt_s16);
                    b_tnz0 = bcast_lane0_u32(b_tnz0);
                    b_tnz1 = bcast_lane0_u32(b_tnz1);
                }
            }
        }

        // 2. Top-512 Threshold & Contiguous Bitmap Packing -> bm_buf + meta_buf
        if (stream_mode && N_eff <= topk) {
            int64 mv = (int64)0;
            mv = v_i32_sel_eq_i32_b(lane_id, 32, (int64)3, mv);  // mode == 3: TAIL_ALL
            mv = v_i32_sel_eq_i32_b(lane_id, 34, (int64)b_use_bm, mv);
            mv = v_i32_sel_eq_i32_b(lane_id, 35, gt_b, mv);
            mv = v_i32_sel_eq_i32_b(lane_id, 36, *((const int64*)&b_tnz0), mv);
            mv = v_i32_sel_eq_i32_b(lane_id, 37, *((const int64*)&b_tnz1), mv);
            int5 mc = {0, t, 0, 0, 0};
            v_i32_st_tnsr(mc, meta_buf, mv);
            continue;
        }

        int try_filter = 0;
        float T_run = -1.0e30f;
        if (stream_mode && !no_filter) {
            if (rev_mode) {
                if (!rev_first && (vpu_radix || (clen - ((seg_idx + 1) << 16)) >= 32768)) {
                    int5 trc = {21, t, 0, 0, 0};
                    T_run = s_f32_ld_g((__global__ float*)gen_addr(trc, cand_cnt));
                    if (T_run > -0.5e30f) try_filter = 1;
                }
            } else if (seg_idx > 0) {
                int5 trc = {21, t, 0, 0, 0};
                T_run = s_f32_ld_g((__global__ float*)gen_addr(trc, cand_cnt));
                if (T_run > -0.5e30f) try_filter = 1;
            }
        }

        if (try_filter) {
            // MODE 6 (24-Chunk SQZ_FILTER): reduce_bf16 ALREADY squeezed 24 chunks (2816/2688/2688 keys per 8K tile)
            // into scores[sc_base(ci)..+cnt-1], local key_ids into cand_bmax[ci*1024..+cnt-1] (complete for cnt_ci<=512),
            // raw p0_a/p0_b into bm_buf[ci*128], and 24 chunk_cnts into cand_bmax[24576..24599]! Read ONE SINGLE vector!
            if (fused_reduce) {
                const int full8 = N_eff >> 13;
                const int rem8 = N_eff & 8191;
                const int n_chunks = full8 * 3 + ((rem8 > 5504) ? 3 : ((rem8 > 2816) ? 2 : ((rem8 > 0) ? 1 : 0)));
                int5 bxc = {24576, t, 0, 0, 0};
                const int64 raw_c = as_int64(v_f32_ld_tnsr_b(bxc, cand_bmax, SW_L0CS));
                const bool64 valid_c = v_i32_cmp_less_b(lane_id, n_chunks);
                const int64 cc = v_i32_mov_vb(raw_c, 0, (int64)0, valid_c, 0);
                const int64 cnt_s = g2m_sum64_i32(cc);
                const int64 max_c = g2m_max64_i32(cc);
                const uint64 bz = v_u32_mov_vb(bit32_u, 0, (uint64)0u, v_i32_cmp_grt_b(cc, (int64)0), 0);
                const int64 mz = g2m_or32_pair_i32(*((const int64*)&bz));
                const int64 nz0 = v_i32_mov_dual_group_all_b(mz, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

                int64 mv = (int64)0;
                mv = v_i32_sel_eq_i32_b(lane_id, 0,  nz0, mv);         // [0]  = 24-bit active chunk mask (0..23)
                mv = v_i32_sel_eq_i32_b(lane_id, 1,  max_c, mv);       // [1]  = max chunk_cnt across 24 chunks
                mv = v_i32_sel_eq_i32_b(lane_id, 32, (int64)6, mv);    // [32] = mode == 6: 24-Chunk SQZ_FILTER!
                mv = v_i32_sel_eq_i32_b(lane_id, 33, cnt_s, mv);       // [33] = total cnt_s
                mv = v_i32_sel_eq_i32_b(lane_id, 34, (int64)b_use_bm, mv);
                mv = v_i32_sel_eq_i32_b(lane_id, 35, gt_b, mv);
                mv = v_i32_sel_eq_i32_b(lane_id, 36, *((const int64*)&b_tnz0), mv);
                mv = v_i32_sel_eq_i32_b(lane_id, 37, *((const int64*)&b_tnz1), mv);
                int5 mc = {0, t, 0, 0, 0};
                v_i32_st_tnsr(mc, meta_buf, mv);
                continue;
            }
            // Fallback (G2M_PF_IDX_REDUCE_FUSE=0): single-pass exact F32 (score >= T_run if rev_mode else score > T_run), 1x HBM read!
            const float64 thr_v = (float64)T_run;
            const bool64 rev_mask = v_i32_cmp_neq_b((int64)rev_mode, (int64)0);
            const uchar256 sh4 = sh_vlm[0], sh2 = sh_vlm[1], sh1 = sh_vlm[2];
            const uint64 u_mod4_g0 = ((l8 & 3u) | 0x80u) * 0x01010101u;
            const uchar256 sh_mod4_g0 = *((const uchar256*)&u_mod4_g0);
            int64 cnt_acc = (int64)0;
            uint64 meta_u = (uint64)0u;
            const int n_grp = (nt16_all + 31) >> 5;
#pragma loop_unroll(1)
            for (int g = 0; g < n_grp; ++g) {
                const int ti_g0 = g << 5;
                const int ti_g1 = ((ti_g0 + 32) < nt16_all) ? (ti_g0 + 32) : nt16_all;
                uint64 g_tnz = (uint64)0u;
                uint64 g_vec = (uint64)0u;
#pragma loop_unroll(1)
                for (int ti = ti_g0; ti < ti_g1; ++ti) {
                    const int i0 = ti << 1;
                    const int j0 = i0 << 6;
                    int5 s0 = {j0, t, 0, 0, 0};
                    const float64 r0 = v_f32_ld_tnsr_b(s0, scores, SW_L0CS);
                    const bool64 cmp0 = v_f32_cmp_grt_b(r0, thr_v) | (rev_mask & v_f32_cmp_eq_b(r0, thr_v));
                    const bool64 gt0 = v_i32_cmp_less_b(lane_id + j0, N_valid) & cmp0;
                    bool64 gt1 = (bool64)0;
                    if (i0 + 1 < nvec) {
                        const int j1 = (i0 + 1) << 6;
                        int5 s1 = {j1, t, 0, 0, 0};
                        const float64 r1 = v_f32_ld_tnsr_b(s1, scores, SW_L0CS);
                        const bool64 cmp1 = v_f32_cmp_grt_b(r1, thr_v) | (rev_mask & v_f32_cmp_eq_b(r1, thr_v));
                        gt1 = v_i32_cmp_less_b(lane_id + j1, N_valid) & cmp1;
                    }
                    cnt_acc = v_i32_add_vb(cnt_acc, 1, 0, cnt_acc, gt0, 0);
                    cnt_acc = v_i32_add_vb(cnt_acc, 1, 0, cnt_acc, gt1, 0);
                    const uint64 b0 = v_u32_mov_vb(bit32_u, 0, (uint64)0u, gt0, 0);
                    const uint64 b1 = v_u32_mov_vb(bit32_u, 0, (uint64)0u, gt1, 0);
                    const uint64 b0p = b0 | v_u32_mov_dual_group_all_b(b0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                    const uint64 b1p = b1 | v_u32_mov_dual_group_all_b(b1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
                    uint64 m = v_u32_mov_dual_group_b(b0p, 0xffffffff, 2, 1, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, b0p);
                    m = v_u32_mov_dual_group_b(b1p, 0xffffffff, 0, 2, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, m);
                    m = v_u32_mov_dual_group_b(b1p, 0xffffffff, 2, 3, SW_WR_LOWER_GROUP | SW_WR_UPPER_GROUP, m);
                    m |= v_u32_mov_group_b(m, 0xffffffff, 63, 0);
                    m |= v_u32_shuffle_b(m, sh4, 0, 0);
                    m |= v_u32_shuffle_b(m, sh2, 0, 0);
                    m |= v_u32_shuffle_b(m, sh1, 0, 0);
                    uint64 g4 = v_u32_mov_dual_group_b(m, 0x000000f0, 1, 0, SW_WR_LOWER_GROUP, m);
                    g4 = v_u32_mov_dual_group_b(m, 0x00000f00, 2, 0, SW_WR_LOWER_GROUP, g4);
                    g4 = v_u32_mov_dual_group_b(m, 0x0000f000, 3, 0, SW_WR_LOWER_GROUP, g4);
                    const uint64 g4_dg0 = v_u32_shuffle_b(g4, sh_mod4_g0, 0, g4);
                    uint64 m_or = g4_dg0 | v_u32_shuffle_b(g4_dg0, sh2, 0, g4_dg0);
                    m_or |= v_u32_shuffle_b(m_or, sh1, 0, m_or);
                    const bool64 nz = v_u32_cmp_neq_b(m_or, 0u);
                    g_tnz = v_u32_or_vb(g_tnz, 1u << (ti - ti_g0), 0, g_tnz, nz, 0);
                    const uint64 g4_all = v_u32_mov_dual_group_all_b(g4_dg0, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                    const int q = ti & 15;
                    g_vec = v_u32_sel_eq_i32_b(quad_id, q, g4_all, g_vec);
                    if (q == 15 || ti + 1 == ti_g1) {
                        int5 bc = {(ti & ~15) << 2, t, 0, 0, 0};
                        v_f32_st_tnsr(bc, bm_buf, as_float64(g_vec));
                        g_vec = (uint64)0u;
                    }
                }
                meta_u = v_u32_sel_eq_i32_b(lane_id, g, g_tnz, meta_u);
            }
            const int64 cnt_s = g2m_sum64_i32(cnt_acc);
            int64 mv = *((const int64*)&meta_u);
            mv = v_i32_sel_eq_i32_b(lane_id, 32, (int64)5, mv);  // mode == 5: STREAM_FILTER
            mv = v_i32_sel_eq_i32_b(lane_id, 33, cnt_s, mv);
            mv = v_i32_sel_eq_i32_b(lane_id, 34, (int64)b_use_bm, mv);
            mv = v_i32_sel_eq_i32_b(lane_id, 35, gt_b, mv);
            mv = v_i32_sel_eq_i32_b(lane_id, 36, *((const int64*)&b_tnz0), mv);
            mv = v_i32_sel_eq_i32_b(lane_id, 37, *((const int64*)&b_tnz1), mv);
            int5 mc = {0, t, 0, 0, 0};
            v_i32_st_tnsr(mc, meta_buf, mv);
            continue;
        }

        // MODE 2: Regime 1 (<=32,896) OR Regime 1-EXT (<=65,536) -> exact thr16 + fast 0-mul bitmap pack!
        ushort128 thr16 = (ushort128)0;
        ushort128 ex0 = (ushort128)0, ex1 = (ushort128)0, ex2 = (ushort128)0;
        ushort128 ex3 = (ushort128)0, ex4 = (ushort128)0;
        const int use_r1 = (N_eff <= MAX_R1_KEYS);

        if (use_r1) {
            const int n_vlm = (nt16_all < MAX_TILES16) ? nt16_all : MAX_TILES16;
            int ti_l = 0;
#pragma loop_unroll(1)
            for (; ti_l + 2 <= n_vlm && ((ti_l + 2) << 1) <= nvec; ti_l += 2) {
                const int j0 = ti_l << 7;
                int5 s0 = {j0,       t, 0, 0, 0};
                int5 s1 = {j0 +  64, t, 0, 0, 0};
                int5 s2 = {j0 + 128, t, 0, 0, 0};
                int5 s3 = {j0 + 192, t, 0, 0, 0};
                const float64 r0 = v_f32_ld_tnsr_b(s0, scores, SW_L0CS);
                const float64 r1 = v_f32_ld_tnsr_b(s1, scores, SW_L0CS);
                const float64 r2 = v_f32_ld_tnsr_b(s2, scores, SW_L0CS);
                const float64 r3 = v_f32_ld_tnsr_b(s3, scores, SW_L0CS);
                const uint64 k0 = v_u32_mov_vb(g2m_f32_to_ord_u16(r0), 0, (uint64)0u, v_i32_cmp_less_b(lane_id + j0,        N_valid), 0);
                const uint64 k1 = v_u32_mov_vb(g2m_f32_to_ord_u16(r1), 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 +  64), N_valid), 0);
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
                    k0 = v_u32_mov_vb(g2m_f32_to_ord_u16(raw), 0, (uint64)0u, v_i32_cmp_less_b(lane_id + j_base, N_valid), 0);
                }
                if (i0 + 1 < nvec) {
                    const int j_base = (i0 + 1) << 6;
                    int5 sc = {j_base, t, 0, 0, 0};
                    const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                    k1 = v_u32_mov_vb(g2m_f32_to_ord_u16(raw), 0, (uint64)0u, v_i32_cmp_less_b(lane_id + j_base, N_valid), 0);
                }
                const ushort128 kv = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                if (ti < MAX_TILES16) k16_buf[ti] = kv;
                else {
                    const int e = ti - MAX_TILES16;
                    if (e == 0) ex0 = kv; else if (e == 1) ex1 = kv; else if (e == 2) ex2 = kv;
                    else if (e == 3) ex3 = kv; else ex4 = kv;
                }
            }
#pragma loop_unroll(1)
            for (int bit = 15; bit >= 0; --bit) {
                const ushort128 trial = thr16 | (ushort128)(1u << bit);
                short128 c0 = (short128)0, c1 = (short128)0;
                int ti = 0;
#pragma loop_unroll(1)
                for (; ti + 2 <= n_vlm; ti += 2) {
                    c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k16_buf[ti + 0], trial), 0);
                    c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(k16_buf[ti + 1], trial), 0);
                }
                if (ti < n_vlm) c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(k16_buf[ti], trial), 0);
                if (nt16_all > MAX_TILES16) {
                    c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(ex0, trial), 0);
                    if (nt16_all > MAX_TILES16 + 1) c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(ex1, trial), 0);
                    if (nt16_all > MAX_TILES16 + 2) c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(ex2, trial), 0);
                    if (nt16_all > MAX_TILES16 + 3) c1 = v_i16_add_vb(c1, 1, 0, c1, v_u16_cmp_geq_b(ex3, trial), 0);
                    if (nt16_all > MAX_TILES16 + 4) c0 = v_i16_add_vb(c0, 1, 0, c0, v_u16_cmp_geq_b(ex4, trial), 0);
                }
                const uint64 cnt_u = as_uint64(g2m_sum128_i16(c0 + c1));
                const ushort128 cnt16 = convert_uint128_to_ushort128((uint128){cnt_u, cnt_u}, SW_LINEAR);
                thr16 = v_u16_sel_geq_u16_b(cnt16, (unsigned short)topk, trial, thr16);
            }
        } else {
            // REGIME 1-EXT: 32,896 < N_eff <= 65,536 -> 2-stage 256-wide hi8+lo8 VLM (W2b V1-3d 0-SW_LINEAR + branch-free full tiles)!
            const int nt8_all = (nt16_all + 1) >> 1;  // <= 256
            const int n_vlm8 = (nt8_all < MAX_TILES16) ? nt8_all : MAX_TILES16;
            uchar256 ex8_0 = (uchar256)0, ex8_1 = (uchar256)0, ex8_2 = (uchar256)0, ex8_3 = (uchar256)0;
#pragma loop_unroll(1)
            for (int ti8 = 0; ti8 < nt8_all; ++ti8) {
                const int i0 = ti8 << 2;
                const int j0 = i0 << 6;
                uint64 h0 = (uint64)0u, h1 = (uint64)0u, h2 = (uint64)0u, h3 = (uint64)0u;
                if (j0 + 256 <= N_valid) {
                    int5 s0 = {j0,       t, 0, 0, 0};
                    int5 s1 = {j0 +  64, t, 0, 0, 0};
                    int5 s2 = {j0 + 128, t, 0, 0, 0};
                    int5 s3 = {j0 + 192, t, 0, 0, 0};
                    const float64 r0 = v_f32_ld_tnsr_b(s0, scores, SW_L0CS);
                    const float64 r1 = v_f32_ld_tnsr_b(s1, scores, SW_L0CS);
                    const float64 r2 = v_f32_ld_tnsr_b(s2, scores, SW_L0CS);
                    const float64 r3 = v_f32_ld_tnsr_b(s3, scores, SW_L0CS);
                    h0 = ord_u16_min256_fast(r0) >> 8;
                    h1 = ord_u16_min256_fast(r1) >> 8;
                    h2 = ord_u16_min256_fast(r2) >> 8;
                    h3 = ord_u16_min256_fast(r3) >> 8;
                } else {
                    for (int q = 0; q < 4; ++q) {
                        const int iv = i0 + q;
                        if (iv >= nvec) break;
                        const int j_base = iv << 6;
                        int5 sc = {j_base, t, 0, 0, 0};
                        const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                        const uint64 hv = v_u32_mov_vb(ord_u16_min256_fast(raw) >> 8, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + j_base, N_valid), 0);
                        if (q == 0) h0 = hv; else if (q == 1) h1 = hv; else if (q == 2) h2 = hv; else h3 = hv;
                    }
                }
                const ushort128 p01 = convert_uint128_to_ushort128((uint128){h0, h1}, 0);
                const ushort128 p23 = convert_uint128_to_ushort128((uint128){h2, h3}, 0);
                const uchar256 pk = convert_ushort256_to_uchar256((ushort256){p01, p23}, 0);
                if (ti8 < MAX_TILES16) ((__local__ uchar256*)k16_buf)[ti8] = pk;
                else {
                    const int e = ti8 - MAX_TILES16;
                    if (e == 0) ex8_0 = pk; else if (e == 1) ex8_1 = pk; else if (e == 2) ex8_2 = pk; else ex8_3 = pk;
                }
            }
            ushort128 thr8_16 = (ushort128)0;
#pragma loop_unroll(1)
            for (int bit = 7; bit >= 0; --bit) {
                const ushort128 trial16 = thr8_16 | (ushort128)(1u << bit);
                const uchar256 trial8 = convert_ushort256_to_uchar256((ushort256){trial16, trial16}, SW_LINEAR);
                uchar256 c0 = (uchar256)0, c1 = (uchar256)0;
                int ti = 0;
#pragma loop_unroll(1)
                for (; ti + 2 <= n_vlm8; ti += 2) {
                    c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(((__local__ uchar256*)k16_buf)[ti + 0], trial8), 0);
                    c1 = v_u8_add_vb(c1, (unsigned char)1, 0, c1, v_u8_cmp_geq_b(((__local__ uchar256*)k16_buf)[ti + 1], trial8), 0);
                }
                if (ti < n_vlm8) c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(((__local__ uchar256*)k16_buf)[ti], trial8), 0);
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
            const uchar256 thr8_u8 = convert_ushort256_to_uchar256((ushort256){thr8_16, thr8_16}, SW_LINEAR);
            uchar256 g0 = (uchar256)0, g1 = (uchar256)0;
            {
                int ti = 0;
#pragma loop_unroll(1)
                for (; ti + 2 <= n_vlm8; ti += 2) {
                    g0 = v_u8_add_vb(g0, (unsigned char)1, 0, g0, v_u8_cmp_grt_b(((__local__ uchar256*)k16_buf)[ti + 0], thr8_u8), 0);
                    g1 = v_u8_add_vb(g1, (unsigned char)1, 0, g1, v_u8_cmp_grt_b(((__local__ uchar256*)k16_buf)[ti + 1], thr8_u8), 0);
                }
                if (ti < n_vlm8) g0 = v_u8_add_vb(g0, (unsigned char)1, 0, g0, v_u8_cmp_grt_b(((__local__ uchar256*)k16_buf)[ti], thr8_u8), 0);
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
            const uint64 need_lo_u = as_uint64(v_i32_max_b((int64)topk - gt8_v, (int64)1));
            const ushort128 need_lo16 = convert_uint128_to_ushort128((uint128){need_lo_u, need_lo_u}, SW_LINEAR);
            const uint64 thr8_u32 = convert_ushort128_to_uint128(thr8_16, SW_LINEAR).v1;
#pragma loop_unroll(1)
            for (int ti8 = 0; ti8 < nt8_all; ++ti8) {
                const int i0 = ti8 << 2;
                const int j0 = i0 << 6;
                uint64 l0 = (uint64)0u, l1 = (uint64)0u, l2 = (uint64)0u, l3 = (uint64)0u;
                if (j0 + 256 <= N_valid) {
                    int5 s0 = {j0,       t, 0, 0, 0};
                    int5 s1 = {j0 +  64, t, 0, 0, 0};
                    int5 s2 = {j0 + 128, t, 0, 0, 0};
                    int5 s3 = {j0 + 192, t, 0, 0, 0};
                    const float64 r0 = v_f32_ld_tnsr_b(s0, scores, SW_L0CS);
                    const float64 r1 = v_f32_ld_tnsr_b(s1, scores, SW_L0CS);
                    const float64 r2 = v_f32_ld_tnsr_b(s2, scores, SW_L0CS);
                    const float64 r3 = v_f32_ld_tnsr_b(s3, scores, SW_L0CS);
                    const uint64 u0 = ord_u16_min256_fast(r0), u1 = ord_u16_min256_fast(r1);
                    const uint64 u2 = ord_u16_min256_fast(r2), u3 = ord_u16_min256_fast(r3);
                    l0 = v_u32_mov_vb(u0 & 255u, 0, (uint64)0u, v_u32_cmp_eq_b(u0 >> 8, thr8_u32), 0);
                    l1 = v_u32_mov_vb(u1 & 255u, 0, (uint64)0u, v_u32_cmp_eq_b(u1 >> 8, thr8_u32), 0);
                    l2 = v_u32_mov_vb(u2 & 255u, 0, (uint64)0u, v_u32_cmp_eq_b(u2 >> 8, thr8_u32), 0);
                    l3 = v_u32_mov_vb(u3 & 255u, 0, (uint64)0u, v_u32_cmp_eq_b(u3 >> 8, thr8_u32), 0);
                } else {
                    for (int q = 0; q < 4; ++q) {
                        const int iv = i0 + q;
                        if (iv >= nvec) break;
                        const int j_base = iv << 6;
                        int5 sc = {j_base, t, 0, 0, 0};
                        const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                        const uint64 u = ord_u16_min256_fast(raw);
                        const uint64 lv = v_u32_mov_vb(u & 255u, 0, (uint64)0u, v_i32_cmp_less_b(lane_id + j_base, N_valid) & v_u32_cmp_eq_b(u >> 8, thr8_u32), 0);
                        if (q == 0) l0 = lv; else if (q == 1) l1 = lv; else if (q == 2) l2 = lv; else l3 = lv;
                    }
                }
                const ushort128 p01 = convert_uint128_to_ushort128((uint128){l0, l1}, 0);
                const ushort128 p23 = convert_uint128_to_ushort128((uint128){l2, l3}, 0);
                const uchar256 pk = convert_ushort256_to_uchar256((ushort256){p01, p23}, 0);
                if (ti8 < MAX_TILES16) ((__local__ uchar256*)k16_buf)[ti8] = pk;
                else {
                    const int e = ti8 - MAX_TILES16;
                    if (e == 0) ex8_0 = pk; else if (e == 1) ex8_1 = pk; else if (e == 2) ex8_2 = pk; else ex8_3 = pk;
                }
            }
            ushort128 thr_lo16 = (ushort128)0;
#pragma loop_unroll(1)
            for (int bit = 7; bit >= 0; --bit) {
                const ushort128 trial16 = thr_lo16 | (ushort128)(1u << bit);
                const uchar256 trial8 = convert_ushort256_to_uchar256((ushort256){trial16, trial16}, SW_LINEAR);
                uchar256 c0 = (uchar256)0, c1 = (uchar256)0;
                int ti = 0;
#pragma loop_unroll(1)
                for (; ti + 2 <= n_vlm8; ti += 2) {
                    c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(((__local__ uchar256*)k16_buf)[ti + 0], trial8), 0);
                    c1 = v_u8_add_vb(c1, (unsigned char)1, 0, c1, v_u8_cmp_geq_b(((__local__ uchar256*)k16_buf)[ti + 1], trial8), 0);
                }
                if (ti < n_vlm8) c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(((__local__ uchar256*)k16_buf)[ti], trial8), 0);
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
            thr16 = (thr8_16 << 8) | thr_lo16;
        }

        // Pack contiguous [gt_bm, eq_bm] into bm_buf + 16-word [gt_tnz, eq_tnz] into meta_buf (0 multiplies!)
        // Hoist use_r1 outside the inner ti loop so tpc-clang eliminates inner branches and schedules cleanly.
        const uchar256 sh4 = sh_vlm[0], sh2 = sh_vlm[1], sh1 = sh_vlm[2], sh_mod4 = sh_vlm[4];
        int64 gt_acc = (int64)0;
        uint64 meta_u = (uint64)0u;
        const int n_grp = (nt16_all + 31) >> 5;
        if (use_r1) {
#pragma loop_unroll(1)
            for (int g = 0; g < n_grp; ++g) {
                const int ti_g0 = g << 5;
                const int ti_g1 = ((ti_g0 + 32) < nt16_all) ? (ti_g0 + 32) : nt16_all;
                short128 gt_g = (short128)0;
                uint64 gt_tnz = (uint64)0u;
                uint64 eq_tnz = (uint64)0u;
                uint64 g_vec = (uint64)0u;
                uint64 e_vec = (uint64)0u;
#pragma loop_unroll(1)
                for (int ti = ti_g0; ti < ti_g1; ++ti) {
                    ushort128 ki;
                    if (ti < MAX_TILES16) ki = k16_buf[ti];
                    else {
                        const int e = ti - MAX_TILES16;
                        ki = (e == 0) ? ex0 : ((e == 1) ? ex1 : ((e == 2) ? ex2 : ((e == 3) ? ex3 : ex4)));
                    }
                    const bool128 live = v_u16_cmp_grt_b(ki, (unsigned short)0);
                    const bool128 gp = live & v_u16_cmp_grt_b(ki, thr16);
                    const bool128 ep = live & v_u16_cmp_eq_b(ki, thr16);
                    const uint64 gw_u = pack128_fast(gp, lanes_u, sh4, sh2, sh1);
                    const uint64 ew_u = pack128_fast(ep, lanes_u, sh4, sh2, sh1);
                    gt_g = v_i16_add_vb(gt_g, 1, 0, gt_g, gp, 0);

                    uint64 g_or = gw_u | v_u32_shuffle_b(gw_u, sh2, 0, gw_u);
                    g_or = g_or | v_u32_shuffle_b(g_or, sh1, 0, g_or);
                    gt_tnz = v_u32_or_vb(gt_tnz, 1u << (ti - ti_g0), 0, gt_tnz, v_u32_cmp_neq_b(g_or, 0u), 0);

                    uint64 e_or = ew_u | v_u32_shuffle_b(ew_u, sh2, 0, ew_u);
                    e_or = e_or | v_u32_shuffle_b(e_or, sh1, 0, e_or);
                    eq_tnz = v_u32_or_vb(eq_tnz, 1u << (ti - ti_g0), 0, eq_tnz, v_u32_cmp_neq_b(e_or, 0u), 0);

                    uint64 g4 = v_u32_shuffle_b(gw_u, sh_mod4, 0, gw_u);
                    g4 = v_u32_sel_less_i32_b(lane_id, 8, g4, v_u32_mov_group_b(g4, 0xffffffff, swap_g, g4));
                    g4 = v_u32_mov_dual_group_all_b(g4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                    uint64 e4 = v_u32_shuffle_b(ew_u, sh_mod4, 0, ew_u);
                    e4 = v_u32_sel_less_i32_b(lane_id, 8, e4, v_u32_mov_group_b(e4, 0xffffffff, swap_g, e4));
                    e4 = v_u32_mov_dual_group_all_b(e4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

                    const int q = ti & 15;
                    g_vec = v_u32_sel_eq_i32_b(quad_id, q, g4, g_vec);
                    e_vec = v_u32_sel_eq_i32_b(quad_id, q, e4, e_vec);
                    if (q == 15 || ti + 1 == ti_g1) {
                        int5 gc = {(ti & ~15) << 2, t, 0, 0, 0};
                        v_f32_st_tnsr(gc, bm_buf, as_float64(g_vec));
                        gc[0] += 2048;
                        v_f32_st_tnsr(gc, bm_buf, as_float64(e_vec));
                        g_vec = (uint64)0u;
                        e_vec = (uint64)0u;
                    }
                }
                gt_acc = gt_acc + g2m_sum128_i16(gt_g);
                meta_u = v_u32_sel_eq_i32_b(lane_id, g,      bcast_lane0_u32(gt_tnz), meta_u);
                meta_u = v_u32_sel_eq_i32_b(lane_id, 16 + g, bcast_lane0_u32(eq_tnz), meta_u);
            }
        } else {
#pragma loop_unroll(1)
            for (int g = 0; g < n_grp; ++g) {
                const int ti_g0 = g << 5;
                const int ti_g1 = ((ti_g0 + 32) < nt16_all) ? (ti_g0 + 32) : nt16_all;
                short128 gt_g = (short128)0;
                uint64 gt_tnz = (uint64)0u;
                uint64 eq_tnz = (uint64)0u;
                uint64 g_vec = (uint64)0u;
                uint64 e_vec = (uint64)0u;
#pragma loop_unroll(1)
                for (int ti = ti_g0; ti < ti_g1; ++ti) {
                    const int j0 = ti << 7;
                    uint64 k0 = (uint64)0u, k1 = (uint64)0u;
                    if (j0 + 128 <= N_valid) {
                        int5 s0 = {j0,      t, 0, 0, 0};
                        int5 s1 = {j0 + 64, t, 0, 0, 0};
                        const float64 r0 = v_f32_ld_tnsr_b(s0, scores, SW_L0CS);
                        const float64 r1 = v_f32_ld_tnsr_b(s1, scores, SW_L0CS);
                        k0 = ord_u16_min256_fast(r0);
                        k1 = ord_u16_min256_fast(r1);
                    } else {
                        int5 s0 = {j0, t, 0, 0, 0};
                        const float64 r0 = v_f32_ld_tnsr_b(s0, scores, SW_L0CS);
                        k0 = v_u32_mov_vb(ord_u16_min256_fast(r0), 0, (uint64)0u, v_i32_cmp_less_b(lane_id + j0, N_valid), 0);
                        if ((ti << 1) + 1 < nvec) {
                            int5 s1 = {j0 + 64, t, 0, 0, 0};
                            const float64 r1 = v_f32_ld_tnsr_b(s1, scores, SW_L0CS);
                            k1 = v_u32_mov_vb(ord_u16_min256_fast(r1), 0, (uint64)0u, v_i32_cmp_less_b(lane_id + (j0 + 64), N_valid), 0);
                        }
                    }
                    const ushort128 ki = convert_uint128_to_ushort128((uint128){k0, k1}, SW_LINEAR);
                    const bool128 live = v_u16_cmp_grt_b(ki, (unsigned short)0);
                    const bool128 gp = live & v_u16_cmp_grt_b(ki, thr16);
                    const bool128 ep = live & v_u16_cmp_eq_b(ki, thr16);
                    const uint64 gw_u = pack128_fast(gp, lanes_u, sh4, sh2, sh1);
                    const uint64 ew_u = pack128_fast(ep, lanes_u, sh4, sh2, sh1);
                    gt_g = v_i16_add_vb(gt_g, 1, 0, gt_g, gp, 0);

                    uint64 g_or = gw_u | v_u32_shuffle_b(gw_u, sh2, 0, gw_u);
                    g_or = g_or | v_u32_shuffle_b(g_or, sh1, 0, g_or);
                    gt_tnz = v_u32_or_vb(gt_tnz, 1u << (ti - ti_g0), 0, gt_tnz, v_u32_cmp_neq_b(g_or, 0u), 0);

                    uint64 e_or = ew_u | v_u32_shuffle_b(ew_u, sh2, 0, ew_u);
                    e_or = e_or | v_u32_shuffle_b(e_or, sh1, 0, e_or);
                    eq_tnz = v_u32_or_vb(eq_tnz, 1u << (ti - ti_g0), 0, eq_tnz, v_u32_cmp_neq_b(e_or, 0u), 0);

                    uint64 g4 = v_u32_shuffle_b(gw_u, sh_mod4, 0, gw_u);
                    g4 = v_u32_sel_less_i32_b(lane_id, 8, g4, v_u32_mov_group_b(g4, 0xffffffff, swap_g, g4));
                    g4 = v_u32_mov_dual_group_all_b(g4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                    uint64 e4 = v_u32_shuffle_b(ew_u, sh_mod4, 0, ew_u);
                    e4 = v_u32_sel_less_i32_b(lane_id, 8, e4, v_u32_mov_group_b(e4, 0xffffffff, swap_g, e4));
                    e4 = v_u32_mov_dual_group_all_b(e4, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);

                    const int q = ti & 15;
                    g_vec = v_u32_sel_eq_i32_b(quad_id, q, g4, g_vec);
                    e_vec = v_u32_sel_eq_i32_b(quad_id, q, e4, e_vec);
                    if (q == 15 || ti + 1 == ti_g1) {
                        int5 gc = {(ti & ~15) << 2, t, 0, 0, 0};
                        v_f32_st_tnsr(gc, bm_buf, as_float64(g_vec));
                        gc[0] += 2048;
                        v_f32_st_tnsr(gc, bm_buf, as_float64(e_vec));
                        g_vec = (uint64)0u;
                        e_vec = (uint64)0u;
                    }
                }
                gt_acc = gt_acc + g2m_sum128_i16(gt_g);
                meta_u = v_u32_sel_eq_i32_b(lane_id, g,      bcast_lane0_u32(gt_tnz), meta_u);
                meta_u = v_u32_sel_eq_i32_b(lane_id, 16 + g, bcast_lane0_u32(eq_tnz), meta_u);
            }
        }
        int64 mv = *((const int64*)&meta_u);
        mv = v_i32_sel_eq_i32_b(lane_id, 32, (int64)2, mv);  // mode == 2: R1 / R1_EXT
        mv = v_i32_sel_eq_i32_b(lane_id, 33, gt_acc, mv);
        mv = v_i32_sel_eq_i32_b(lane_id, 34, (int64)b_use_bm, mv);
        mv = v_i32_sel_eq_i32_b(lane_id, 35, gt_b, mv);
        mv = v_i32_sel_eq_i32_b(lane_id, 36, *((const int64*)&b_tnz0), mv);
        mv = v_i32_sel_eq_i32_b(lane_id, 37, *((const int64*)&b_tnz1), mv);
        int5 mc = {0, t, 0, 0, 0};
        v_i32_st_tnsr(mc, meta_buf, mv);
    }
}
