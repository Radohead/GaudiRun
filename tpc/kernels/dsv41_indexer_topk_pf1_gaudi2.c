// DSV4.1f Prefill 1-Token-Per-Workitem Indexer Top-K Phase 1 (Direct Emit + Deduplicated 24-Chunk Dual-SQZ VPU Radix).
// Split into pf0 -> pf1 -> pf2 for 0 VLM spills, compact .text (<< 256 KiB), and 100% hardware-coherent VPU->SPU handoff!
// Table-free (0 LOOKUP, 0 CALC_FP_SPECIAL), 100% deterministic ascending tie-break.
//
// Tensors (TPC dim 0 fastest):
//   0: scores          f32 [isc_stride, T]
//   1: pos_buf         i32 [1]
//   2: cand_blocks     i32 [2048, T]
//   3: cand_cnt        i32 [64, T]     ([0]=L20 nb, [21]=T_run f32, [22]=gt_tot, [23]=n_sw for pf2: -3 24-chunk mode6, -2 compact4k, -1 radix, >0 small S)
//   4: cand_bmax       f32 [bmax_stride, T]
//   5: bm_buf          f32 [12288, T]  (in: phase0 gt/eq bm or mode-6 p0[0..3071]; out: mode6 S_gt[3072..6143]/S_eq[6144..9215]/vnz[9216..9343], compact4k[2048..10495], small S[0..1023])
//   6: meta_buf        i32 [64, T]     (in: phase0 meta; out on seg>0: [0..15]=R_gt, [16..31]=R_eq, [32..47]=S_gt/cnz/vnz/tnz, [48..63]=S_eq/cnz/vnz/tnz)
//   7: c_idxs          i32 [512, T]
//   8: stream_topk_val f32 [512, T]
//   9: stream_cand_val f32 [2048, T]
// Index space: [T].
// Params: ratio (2 or 1), is_prefill (1), cand_mode, topk (512), cand_topk_blocks (2048), phase (1).
#include "g2m_math_gaudi2.h"

__local__ uchar256 work_vlm[256];  // 65,536 B VLM (reused for b_vlm_f/i in sec 1/3, mode 6 u32_vlm[0..255], and 4-byte radix!)
__local__ uint64   vlm_ru[8];      //  2,048 B VLM (R 512 ordered u32 keys)
__local__ uint64   vlm_su[8];      //  2,048 B VLM (ru_b_vlm in 4-byte radix; total VLM = 68 KiB < 80 KiB -> 0 spills!)

#define b_vlm_f ((__local__ float64*)work_vlm)
#define b_vlm_i (((__local__ int64*)work_vlm) + 32)
#define u32_vlm ((__local__ uint64*)work_vlm)

__local__ int s_val_slm[512];   // 2,048 B SLM (legacy heap fallback OR mode 6 chunk_cnt)
__local__ int s_idx_slm[512];   // 2,048 B SLM (active ti8 / chunk_ci; total SLM = 4 KiB << 16 KiB!)

static inline int chunk24_sc_base(int ci) {
    const int t8 = (ci * 43) >> 7;  // exact floor(ci / 3) for ci in 0..23
    const int sb = ci - t8 * 3;
    return (t8 << 13) + ((sb == 0) ? 0 : ((sb == 1) ? 2816 : 5504));
}

static inline uint64 f32_to_ord_u32_v(float64 x) {
    const uint64 u = as_uint64(x + 0.0f);
    return v_u32_sel_geq_u32_b(u, (uint64)0x80000000u, ~u, u ^ (uint64)0x80000000u);
}

static inline float64 ord_u32_to_f32_v(uint64 u) {
    return as_float64(v_u32_sel_geq_u32_b(u, (uint64)0x80000000u, u ^ (uint64)0x80000000u, ~u));
}

static inline float64 bcast_lane64_f32(float64 v, float64 v_sw, int lane64) {
    const float64 src = ((lane64 & 8) != 0) ? v_sw : v;
    const uchar256 mask = (unsigned char)(0x80 | (lane64 & 7));
    const float64 sh = v_f32_shuffle_b(src, mask, 0, src);
    const int dg = (lane64 >> 4) & 3;
    if (dg == 0) return v_f32_mov_dual_group_all_b(sh, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    if (dg == 1) return v_f32_mov_dual_group_all_b(sh, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    if (dg == 2) return v_f32_mov_dual_group_all_b(sh, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    return              v_f32_mov_dual_group_all_b(sh, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline uint64 load_surv_ord_u32(tensor scores, int j, int t, int seg_len,
                                       int64 lane_id, float T_run_s, int rev_mode) {
    if (j >= seg_len) return (uint64)0u;
    int5 sc = {j, t, 0, 0, 0};
    const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
    if (rev_mode) {
        const bool64 valid = v_i32_cmp_less_b(lane_id + j, seg_len) & v_f32_cmp_geq_b(raw, T_run_s);
        return v_u32_mov_vb(f32_to_ord_u32_v(raw), 0, (uint64)0u, valid, 0);
    }
    const bool64 valid = v_i32_cmp_less_b(lane_id + j, seg_len) & v_f32_cmp_grt_b(raw, T_run_s);
    return v_u32_mov_vb(f32_to_ord_u32_v(raw), 0, (uint64)0u, valid, 0);
}

static inline uint64 load_sqz_ord_u32(tensor scores, int off, int t, int rem, int64 lane_id) {
    int5 sc = {off, t, 0, 0, 0};
    const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
    const bool64 valid = v_i32_cmp_less_b(lane_id, rem);
    return v_u32_mov_vb(f32_to_ord_u32_v(raw), 0, (uint64)0u, valid, 0);
}

static inline uchar256 pack4_u32_to_u8(uint64 h0, uint64 h1, uint64 h2, uint64 h3) {
    const ushort128 p01 = convert_uint128_to_ushort128((uint128){h0, h1}, SW_LINEAR);
    const ushort128 p23 = convert_uint128_to_ushort128((uint128){h2, h3}, SW_LINEAR);
    return convert_ushort256_to_uchar256((ushort256){p01, p23}, SW_LINEAR);
}

static inline int heap_worse(int va, int ia, int vb, int ib) {
    return (va < vb) || (va == vb && ia > ib);
}

static inline void heap_sift_down(int pos, int n) {
    const int kv = s_val_slm[pos];
    const int ki = s_idx_slm[pos];
    while (1) {
        const int lc = (pos << 1) + 1;
        if (lc >= n) break;
        int best = lc;
        const int rc = lc + 1;
        if (rc < n && heap_worse(s_val_slm[rc], s_idx_slm[rc], s_val_slm[lc], s_idx_slm[lc])) {
            best = rc;
        }
        if (!heap_worse(s_val_slm[best], s_idx_slm[best], kv, ki)) break;
        s_val_slm[pos] = s_val_slm[best];
        s_idx_slm[pos] = s_idx_slm[best];
        pos = best;
    }
    s_val_slm[pos] = kv;
    s_idx_slm[pos] = ki;
}

void main(tensor scores, tensor pos_buf, tensor cand_blocks, tensor cand_cnt, tensor cand_bmax,
          tensor bm_buf, tensor meta_buf, tensor c_idxs, tensor stream_topk_val, tensor stream_cand_val,
          int ratio, int is_prefill, int cand_mode, int topk, int cand_topk_blocks, int phase)
{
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
    const uint64 bit32_u = ((uint64)1u) << (lanes_u & 31u);
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const int bm_dim0 = get_dim_size(bm_buf, 0);

    const int cm = cand_mode & 0xff;
    const int stream_mode = ((cand_mode & 0x200) != 0);
    const int rev_mode = ((cand_mode & 0x800) != 0);
    const int rev_first = ((cand_mode & 0x1000) != 0);
    const int vpu_radix = ((cand_mode & 0x2000) != 0);
    const int zero_surv_en = ((cand_mode & 0x8000) == 0);
    const int is_first_seg = stream_mode && (rev_mode ? rev_first : (((cand_mode >> 16) & 0xff) == 0));
    const int seg_idx = stream_mode ? ((cand_mode >> 16) & 0xff) : 0;
    const int k_seg = seg_idx << 16;
    const int b_seg = seg_idx << 13;

    for (int t = start[0]; t < end[0]; ++t) {
        const int clen = is_prefill ? ((ratio == 2) ? ((start_pos + t + 1) >> 1) : (start_pos + t + 1)) : cmp_len_base;
        const int num_blocks = (clen > 0) ? ((clen + 7) >> 3) : 0;

        int5 mc = {32, t, 0, 0, 0};
        const int mode = s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
        if (mode == 4 || mode == 7) {
            if (mode == 4 && stream_mode && is_first_seg) {
                for (int j_base = 0; j_base < topk; j_base += 64) {
                    int5 oc = {j_base, t, 0, 0, 0};
                    v_f32_st_tnsr(oc, stream_topk_val, (float64)(-1.0e30f));
                    v_i32_st_tnsr(oc, c_idxs, (int64)(-1));
                }
                int5 trc = {21, t, 0, 0, 0};
                v_f32_st_tnsr_partial(trc, cand_cnt, (float64)(-1.0e30f), 0, 0);
            }
            int5 nswc = {23, t, 0, 0, 0};
            v_i32_st_tnsr_partial(nswc, cand_cnt, (int64)0, 0, 0);
            continue;
        }

        if (mode == 1) {
            const int n_out_v = (topk + 63) >> 6;
            for (int v = 0; v < n_out_v; ++v) {
                const int j_base = v << 6;
                const int64 idx_v = lane_id + j_base;
                const int64 out_v = v_i32_sel_less_i32_b(idx_v, clen, idx_v, (int64)(-1));
                int5 oc = {j_base, t, 0, 0, 0};
                v_i32_st_tnsr(oc, c_idxs, out_v);
            }
            int5 nswc = {23, t, 0, 0, 0};
            v_i32_st_tnsr_partial(nswc, cand_cnt, (int64)0, 0, 0);
            continue;
        }

        const int rem_k = clen - k_seg;
        const int seg_len = (rem_k <= 0) ? 0 : ((rem_k < 65536) ? rem_k : 65536);

        // 1. Optional L20 Candidate Blocks Emission
        if (cm == 1 && num_blocks > cand_topk_blocks) {
            mc[0] = 34;
            const int b_use_bm = s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
            mc[0] = 35;
            const int gt_b = s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
            const int nb_seg = (seg_len + 7) >> 3;
            const int last_blk = (clen - 1) >> 3;
            const int has_last = (last_blk >= b_seg) && (last_blk < b_seg + nb_seg);
            int prev_b = 0;
            if (stream_mode && seg_idx > 0) {
                int5 cc0 = {0, t, 0, 0, 0};
                prev_b = s_i32_ld_g((__global__ int*)gen_addr(cc0, cand_cnt));
                if (prev_b < 0) prev_b = 0;
                if (prev_b > cand_topk_blocks) prev_b = cand_topk_blocks;
            }
            const int need_b = has_last ? (cand_topk_blocks - 1) : cand_topk_blocks;
            int ties_b = (gt_b < need_b) ? (need_b - gt_b) : 0;

            int out_b = 0;
            float64 ob_v = (float64)(-1.0e30f);
            int64 ob_i = (int64)(-1);
            if (b_use_bm == 3) {
                for (int r = 0; r < prev_b && out_b < cand_topk_blocks; ++r) {
                    int5 rc = {r, t, 0, 0, 0};
                    const float bv = s_f32_ld_g((__global__ float*)gen_addr(rc, stream_cand_val));
                    const int bid = s_i32_ld_g((__global__ int*)gen_addr(rc, cand_blocks));
                    const int sl = out_b & 63;
                    ob_v = v_f32_sel_eq_i32_b(lane_id, sl, bv, ob_v);
                    ob_i = v_i32_sel_eq_i32_b(lane_id, sl, bid, ob_i);
                    ++out_b;
                    if ((out_b & 63) == 0) {
                        const int oi_v = (out_b >> 6) - 1;
                        b_vlm_f[oi_v] = ob_v;
                        b_vlm_i[oi_v] = ob_i;
                        ob_v = (float64)(-1.0e30f);
                        ob_i = (int64)(-1);
                    }
                }
                for (int b_loc = 0; b_loc < nb_seg && out_b < cand_topk_blocks; ++b_loc) {
                    const float bv = stream_mode ? s_f32_ld_g((__global__ float*)gen_addr((int5){b_loc, t, 0, 0, 0}, cand_bmax)) : 0.0f;
                    const int bid = b_seg + b_loc;
                    const int sl = out_b & 63;
                    ob_v = v_f32_sel_eq_i32_b(lane_id, sl, bv, ob_v);
                    ob_i = v_i32_sel_eq_i32_b(lane_id, sl, bid, ob_i);
                    ++out_b;
                    if ((out_b & 63) == 0) {
                        const int oi_v = (out_b >> 6) - 1;
                        b_vlm_f[oi_v] = ob_v;
                        b_vlm_i[oi_v] = ob_i;
                        ob_v = (float64)(-1.0e30f);
                        ob_i = (int64)(-1);
                    }
                }
            } else if (b_use_bm == 2) {
                if (stream_mode && prev_b > 0) {
                    const int nb_vec_r = (prev_b + 63) >> 6;
                    const int nt16_r = (nb_vec_r + 1) >> 1;
#pragma loop_unroll(1)
                    for (int ti = 0; ti < nt16_r && out_b < need_b; ++ti) {
                        const int t_base = ti << 7;
                        const int w_off = 8768 + (ti << 3);
#pragma loop_unroll(1)
                        for (int w = 0; w < 4 && out_b < need_b; ++w) {
                            int5 bc = {w_off + w, t, 0, 0, 0};
                            const unsigned int gt_w = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                            unsigned int eq_w = 0u;
                            if (ties_b > 0) {
                                bc[0] = w_off + 4 + w;
                                eq_w = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                            }
                            unsigned int active = gt_w | eq_w;
                            if (active == 0u) continue;
                            const int r_base = t_base + (w << 5);
                            while (active != 0u && out_b < need_b) {
                                const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                const unsigned int bm = 1u << bit;
                                active ^= bm;
                                if ((gt_w & bm) == 0u) {
                                    if (ties_b <= 0) { active &= gt_w; continue; }
                                    --ties_b;
                                    if (ties_b == 0) active &= gt_w;
                                }
                                const int r = r_base + bit;
                                int5 rc = {r, t, 0, 0, 0};
                                const float bv = s_f32_ld_g((__global__ float*)gen_addr(rc, stream_cand_val));
                                const int bid = s_i32_ld_g((__global__ int*)gen_addr(rc, cand_blocks));
                                const int sl = out_b & 63;
                                ob_v = v_f32_sel_eq_i32_b(lane_id, sl, bv, ob_v);
                                ob_i = v_i32_sel_eq_i32_b(lane_id, sl, bid, ob_i);
                                ++out_b;
                                if ((out_b & 63) == 0) {
                                    const int oi_v = (out_b >> 6) - 1;
                                    b_vlm_f[oi_v] = ob_v;
                                    b_vlm_i[oi_v] = ob_i;
                                    ob_v = (float64)(-1.0e30f);
                                    ob_i = (int64)(-1);
                                }
                            }
                        }
                    }
                }
                const int s_bm_base = stream_mode ? 8192 : 0;
#pragma loop_unroll(1)
                for (int m = 0; m < 2 && out_b < need_b; ++m) {
                    mc[0] = 36 + m;
                    unsigned int tmask = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    while (tmask != 0u && out_b < need_b) {
                        const int tb = s_u32_find_first(tmask, SW_FIND_ONE | SW_LSB);
                        tmask &= (tmask - 1u);
                        const int ti = (m << 5) + tb;
                        const int t_base = ti << 7;
                        const int w_off = s_bm_base + (ti << 3);
#pragma loop_unroll(1)
                        for (int w = 0; w < 4 && out_b < need_b; ++w) {
                            int5 bc = {w_off + w, t, 0, 0, 0};
                            const unsigned int gt_w = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                            unsigned int eq_w = 0u;
                            if (ties_b > 0) {
                                bc[0] = w_off + 4 + w;
                                eq_w = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(bc, cand_bmax));
                            }
                            unsigned int active = gt_w | eq_w;
                            if (active == 0u) continue;
                            const int b_base = t_base + (w << 5);
                            while (active != 0u && out_b < need_b) {
                                const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                const unsigned int bm = 1u << bit;
                                active ^= bm;
                                if ((gt_w & bm) == 0u) {
                                    if (ties_b <= 0) { active &= gt_w; continue; }
                                    --ties_b;
                                    if (ties_b == 0) active &= gt_w;
                                }
                                const int b_loc = b_base + bit;
                                const float bv = stream_mode ? s_f32_ld_g((__global__ float*)gen_addr((int5){b_loc, t, 0, 0, 0}, cand_bmax)) : 0.0f;
                                const int bid = b_seg + b_loc;
                                const int sl = out_b & 63;
                                ob_v = v_f32_sel_eq_i32_b(lane_id, sl, bv, ob_v);
                                ob_i = v_i32_sel_eq_i32_b(lane_id, sl, bid, ob_i);
                                ++out_b;
                                if ((out_b & 63) == 0) {
                                    const int oi_v = (out_b >> 6) - 1;
                                    b_vlm_f[oi_v] = ob_v;
                                    b_vlm_i[oi_v] = ob_i;
                                    ob_v = (float64)(-1.0e30f);
                                    ob_i = (int64)(-1);
                                }
                            }
                        }
                    }
                }
                if (has_last && out_b < cand_topk_blocks) {
                    const int loc_last = last_blk - b_seg;
                    const float bv = stream_mode ? s_f32_ld_g((__global__ float*)gen_addr((int5){loc_last, t, 0, 0, 0}, cand_bmax)) : 0.0f;
                    const int sl = out_b & 63;
                    ob_v = v_f32_sel_eq_i32_b(lane_id, sl, bv, ob_v);
                    ob_i = v_i32_sel_eq_i32_b(lane_id, sl, last_blk, ob_i);
                    ++out_b;
                    if ((out_b & 63) == 0) {
                        const int oi_v = (out_b >> 6) - 1;
                        b_vlm_f[oi_v] = ob_v;
                        b_vlm_i[oi_v] = ob_i;
                        ob_v = (float64)(-1.0e30f);
                        ob_i = (int64)(-1);
                    }
                }
            }
            if ((out_b & 63) != 0) {
                const int oi_v = out_b >> 6;
                b_vlm_f[oi_v] = ob_v;
                b_vlm_i[oi_v] = ob_i;
            }
            const int n_out_bv = (out_b + 63) >> 6;
            for (int oi_v = 0; oi_v < n_out_bv; ++oi_v) {
                int5 oc = {oi_v << 6, t, 0, 0, 0};
                if (stream_mode) v_f32_st_tnsr(oc, stream_cand_val, b_vlm_f[oi_v]);
                v_i32_st_tnsr(oc, cand_blocks, b_vlm_i[oi_v]);
            }
            int5 cc0 = {0, t, 0, 0, 0};
            v_i32_st_tnsr_partial(cc0, cand_cnt, (int64)out_b, 0, 0);
        }

        // Lossless Zero-Survivor early exit with L20 cand_blocks already updated above (mode == 8).
        if (mode == 8) {
            int5 nswc = {23, t, 0, 0, 0};
            v_i32_st_tnsr_partial(nswc, cand_cnt, (int64)0, 0, 0);
            continue;
        }

        // 2. Top-512 Direct Emit (!stream_mode OR is_first_seg)
        if (!stream_mode || is_first_seg) {
            int n_blk_pruned = -1;
            if (!stream_mode && cm == 2) {
                int5 cc = {0, t, 0, 0, 0};
                n_blk_pruned = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
            }
            const int pruned = (!stream_mode) && (n_blk_pruned >= 0);
            const int N_eff_p1 = stream_mode ? seg_len : (pruned ? (n_blk_pruned << 3) : clen);
            const int nt16_p1 = (((N_eff_p1 + 63) >> 6) + 1) >> 1;
            const int n_grp_p1 = (nt16_p1 + 31) >> 5;

            if (stream_mode && mode == 3) {
                const int nv_t = (seg_len + 63) >> 6;
                float64 min_r = (float64)(1.0e30f);
                for (int v = 0; v < nv_t; ++v) {
                    const int j_base = v << 6;
                    int5 sc = {j_base, t, 0, 0, 0};
                    const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                    const bool64 valid = v_i32_cmp_less_b(lane_id + j_base, seg_len);
                    min_r = v_f32_min_b(min_r, v_f32_mov_vb(raw, 0, (float64)(1.0e30f), valid, 0));
                    int5 oc = {j_base, t, 0, 0, 0};
                    v_f32_st_tnsr(oc, stream_topk_val, v_f32_mov_vb(raw, 0, (float64)(-1.0e30f), valid, 0));
                    v_i32_st_tnsr(oc, c_idxs, v_i32_mov_vb(lane_id + (k_seg + j_base), 0, (int64)(-1), valid, 0));
                }
                for (int j_base = nv_t << 6; j_base < topk; j_base += 64) {
                    int5 oc = {j_base, t, 0, 0, 0};
                    v_f32_st_tnsr(oc, stream_topk_val, (float64)(-1.0e30f));
                    v_i32_st_tnsr(oc, c_idxs, (int64)(-1));
                }
                const float64 trun_v = (seg_len >= topk) ? g2m_min64(min_r) : (float64)(-1.0e30f);
                int64 tc = (int64)0;
                tc = v_i32_sel_eq_i32_b(lane_id, 0, as_int64(trun_v), tc);
                int5 trc = {21, t, 0, 0, 0};
                v_i32_st_tnsr_partial(trc, cand_cnt, tc, 2, 0);  // [21]=T_run, [22]=0, [23]=0!
                continue;
            }

            mc[0] = 33;
            const int gt_cnt = s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
            int ties = (gt_cnt < topk) ? (topk - gt_cnt) : 0;

            int out_k = 0;
            int64 oi = (int64)(-1);
            float64 ov = (float64)(-1.0e30f);
            float64 min_r = (float64)(1.0e30f);
            int cached_bi = -1;
            int cached_blk = 0;

#pragma loop_unroll(1)
            for (int g = 0; g < n_grp_p1 && out_k < topk; ++g) {
                mc[0] = g;
                const unsigned int gt_tnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                unsigned int eq_tnz = 0u;
                if (ties > 0) {
                    mc[0] = 16 + g;
                    eq_tnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                }
                unsigned int active_tiles = gt_tnz | eq_tnz;
                if (active_tiles == 0u) continue;
                const int ti_g0 = g << 5;
                while (active_tiles != 0u && out_k < topk) {
                    const int b = s_u32_find_first(active_tiles, SW_FIND_ONE | SW_LSB);
                    const unsigned int tbit = 1u << b;
                    active_tiles ^= tbit;
                    const int has_gt = ((gt_tnz & tbit) != 0u);
                    const int has_eq = (ties > 0) && ((eq_tnz & tbit) != 0u);
                    if (!has_gt && !has_eq) continue;
                    const int ti = ti_g0 + b;
                    const int off_g = ti << 2;
                    const int t_base = ti << 7;
#pragma loop_unroll(1)
                    for (int vh = 0; vh < 2 && out_k < topk; ++vh) {
                        const int off_h = off_g + (vh << 1);
                        unsigned int gt_w0 = 0u, gt_w1 = 0u;
                        if (has_gt) {
                            int5 gc = {off_h, t, 0, 0, 0};
                            gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            gc[0] = off_h + 1;
                            gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                        }
                        unsigned int eq_w0 = 0u, eq_w1 = 0u;
                        if (has_eq && ties > 0) {
                            int5 gc = {2048 + off_h, t, 0, 0, 0};
                            eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            gc[0] = 2048 + off_h + 1;
                            eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                        }
                        if (((gt_w0 | eq_w0) | (gt_w1 | eq_w1)) == 0u) continue;
                        const int j_base = t_base + (vh << 6);
                        float64 raw = (float64)0.0f;
                        float64 raw_sw = (float64)0.0f;
                        if (stream_mode) {
                            int5 sc_v = {j_base, t, 0, 0, 0};
                            raw = v_f32_ld_tnsr_b(sc_v, scores, SW_L0CS);
                            raw_sw = v_f32_mov_group_b(raw, 0xffffffff, swap_g, raw);
                        }
#pragma loop_unroll(1)
                        for (int hw = 0; hw < 2 && out_k < topk; ++hw) {
                            const unsigned int gt_w = (hw == 0) ? gt_w0 : gt_w1;
                            const unsigned int eq_w = (ties > 0) ? ((hw == 0) ? eq_w0 : eq_w1) : 0u;
                            unsigned int active = gt_w | eq_w;
                            if (active == 0u) continue;
                            const int l_off = hw << 5;
                            while (active != 0u && out_k < topk) {
                                const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                const unsigned int bm = 1u << bit;
                                active ^= bm;
                                if ((gt_w & bm) == 0u) {
                                    if (ties <= 0) { active &= gt_w; continue; }
                                    --ties;
                                    if (ties == 0) { active &= gt_w; active_tiles &= gt_tnz; }
                                }
                                const int lane64 = l_off + bit;
                                const int s = j_base + lane64;
                                int orig_j = stream_mode ? (k_seg + s) : s;
                                if (pruned) {
                                    const int bi = s >> 3;
                                    if (bi != cached_bi) {
                                        int5 bc = {bi, t, 0, 0, 0};
                                        cached_blk = s_i32_ld_g((__global__ int*)gen_addr(bc, cand_blocks));
                                        cached_bi = bi;
                                    }
                                    orig_j = (cached_blk << 3) + (s & 7);
                                }
                                const int sl = out_k & 63;
                                oi = v_i32_sel_eq_i32_b(lane_id, sl, orig_j, oi);
                                if (stream_mode) {
                                    ov = v_f32_sel_eq_i32_b(lane_id, sl, bcast_lane64_f32(raw, raw_sw, lane64), ov);
                                }
                                ++out_k;
                                if ((out_k & 63) == 0) {
                                    int5 oc = {out_k - 64, t, 0, 0, 0};
                                    v_i32_st_tnsr(oc, c_idxs, oi);
                                    oi = (int64)(-1);
                                    if (stream_mode) {
                                        v_f32_st_tnsr(oc, stream_topk_val, ov);
                                        min_r = v_f32_min_b(min_r, ov);
                                        ov = (float64)(-1.0e30f);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            const int valid_k = out_k;
            if ((out_k & 63) != 0) {
                int5 oc = {out_k & ~63, t, 0, 0, 0};
                v_i32_st_tnsr(oc, c_idxs, oi);
                if (stream_mode) v_f32_st_tnsr(oc, stream_topk_val, ov);
                out_k = (out_k + 63) & ~63;
            }
            for (; out_k < topk; out_k += 64) {
                int5 oc = {out_k, t, 0, 0, 0};
                v_i32_st_tnsr(oc, c_idxs, (int64)(-1));
                if (stream_mode) v_f32_st_tnsr(oc, stream_topk_val, (float64)(-1.0e30f));
            }
            if (stream_mode) {
                const float64 trun_v = (valid_k >= topk) ? g2m_min64(min_r) : (float64)(-1.0e30f);
                int5 trc = {21, t, 0, 0, 0};
                v_i32_st_tnsr_partial(trc, cand_cnt, as_int64(trun_v), 0, 0);
            }
            int5 nswc = {23, t, 0, 0, 0};
            v_i32_st_tnsr_partial(nswc, cand_cnt, (int64)0, 0, 0);
            continue;
        }

        // =========================================================================
        // 3. UNIFIED STREAMING MERGE (seg_idx > 0): Deduplicated R-load, 128-Wide hi16+lo16 / 64-Wide / 256-Wide Search & R-pack!
        // =========================================================================
        const int nt16_s1 = (((seg_len + 63) >> 6) + 1) >> 1;
        const int n_grp_s1 = (nt16_s1 + 31) >> 5;
        int emit_kind = 0;  // 0=small S (<=512), 1=compact4k (513..4096), 2=mode5 radix, 3=mode6 24-chunk SQZ
        int n_u32_s = 0;    // number of 64-elem ord_u32 vectors in u32_vlm (when !use_byte_radix)
        int use_byte_radix = 0;
        int n_act_list = 0; // mode 6: n_act_c (<=24), mode 5 radix: n_act (<=256)
        int n_sv_small = 0;
        float T_run_s = -1.0e30f;

        if (mode == 6) {
            // Phase 1B.2 24-Chunk Zero-Imbalance Dual-SQZ (ci = 0..23):
            //   scores[chunk24_sc_base(ci)..+cnt-1]: squeezed F32 scores
            //   cand_bmax[ci*1024..+cnt-1]: squeezed local j_loc (complete for cnt_ci<=512 -> read ONLY by pf2 for winners!)
            //   cand_bmax[24576+ci]: chunk_cnt[ci]
            mc[0] = 33;
            const int cnt_s = s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
            if (cnt_s <= 0) {
                int5 nswc = {23, t, 0, 0, 0};
                v_i32_st_tnsr_partial(nswc, cand_cnt, (int64)0, 0, 0);
                continue;
            }
            mc[0] = 0;
            unsigned int nz_mask = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
            int n_vecs_tot = 0;
            while (nz_mask != 0u) {
                const int ci = s_u32_find_first(nz_mask, SW_FIND_ONE | SW_LSB);
                nz_mask &= (nz_mask - 1u);
                int5 cc_c = {24576 + ci, t, 0, 0, 0};
                const int cnt_ci = s_i32_ld_g((__global__ int*)gen_addr(cc_c, cand_bmax));
                if (cnt_ci <= 0) continue;
                s_idx_slm[n_act_list] = ci;
                s_val_slm[n_act_list] = cnt_ci;
                n_vecs_tot += (cnt_ci + 63) >> 6;
                ++n_act_list;
            }
            if (n_act_list <= 0) {
                int5 nswc = {23, t, 0, 0, 0};
                v_i32_st_tnsr_partial(nswc, cand_cnt, (int64)0, 0, 0);
                continue;
            }
            emit_kind = 3;
            if (n_vecs_tot <= 192) {
                int flat_v = 0;
#pragma loop_unroll(1)
                for (int ac = 0; ac < n_act_list; ++ac) {
                    const int sc_b = chunk24_sc_base(s_idx_slm[ac]);
                    const int cnt_ci = s_val_slm[ac];
                    const int nv_c = (cnt_ci + 63) >> 6;
#pragma loop_unroll(1)
                    for (int v = 0; v < nv_c; ++v) {
                        u32_vlm[flat_v++] = load_sqz_ord_u32(scores, sc_b + (v << 6), t, cnt_ci - (v << 6), lane_id);
                    }
                }
                n_u32_s = n_vecs_tot;
            } else {
                use_byte_radix = 1;
            }
        } else if (mode == 3) {
            const int n_s = seg_len;
            n_sv_small = (n_s + 63) >> 6;
#pragma loop_unroll(1)
            for (int v = 0; v < n_sv_small; ++v) {
                const int j_base = v << 6;
                int5 sc = {j_base, t, 0, 0, 0};
                const float64 raw = v_f32_ld_tnsr_b(sc, scores, SW_L0CS);
                const bool64 valid = v_i32_cmp_less_b(lane_id + j_base, n_s);
                u32_vlm[v] = v_u32_mov_vb(f32_to_ord_u32_v(raw), 0, (uint64)0u, valid, 0);
                int5 bc = {j_base, t, 0, 0, 0};
                v_f32_st_tnsr(bc, bm_buf, raw);
                bc[0] += 512;
                v_f32_st_tnsr(bc, bm_buf, as_float64(lane_id + (k_seg + j_base)));
            }
            emit_kind = 0;
            n_u32_s = n_sv_small;
        } else if (mode == 2 || mode == 5) {
            int cnt_s = topk;
            int ties_m2 = 0;
            if (mode == 5) {
                mc[0] = 33;
                cnt_s = s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                if (cnt_s <= 0) {
                    int5 nswc = {23, t, 0, 0, 0};
                    v_i32_st_tnsr_partial(nswc, cand_cnt, (int64)0, 0, 0);
                    continue;
                }
            } else {
                mc[0] = 33;
                const int gt_cnt = s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                ties_m2 = (gt_cnt < topk) ? (topk - gt_cnt) : 0;
            }
            if (mode == 2 || cnt_s <= topk || (vpu_radix && cnt_s <= 4096 && bm_dim0 >= 10496)) {
                const int is_m2 = (mode == 2);
                const int is_c4k = (!is_m2) && (cnt_s > topk);
                const int lim_n = is_c4k ? 4096 : topk;
                const int bm_f_base = is_c4k ? 2048 : 0;
                const int bm_i_base = is_c4k ? 6144 : 512;
                int n_g = 0;
                float64 sv_vec = (float64)0.0f;
                int64   si_vec = (int64)(-1);
#pragma loop_unroll(1)
                for (int g = 0; g < n_grp_s1 && n_g < lim_n; ++g) {
                    mc[0] = g;
                    const unsigned int gt_tnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    unsigned int eq_tnz = 0u;
                    if (is_m2 && ties_m2 > 0) {
                        mc[0] = 16 + g;
                        eq_tnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    }
                    unsigned int active_tiles = gt_tnz | eq_tnz;
                    if (active_tiles == 0u) continue;
                    const int ti_g0 = g << 5;
                    while (active_tiles != 0u && n_g < lim_n) {
                        const int b = s_u32_find_first(active_tiles, SW_FIND_ONE | SW_LSB);
                        const unsigned int tbit = 1u << b;
                        active_tiles ^= tbit;
                        const int has_gt = ((gt_tnz & tbit) != 0u);
                        const int has_eq = is_m2 && (ties_m2 > 0) && ((eq_tnz & tbit) != 0u);
                        if (!has_gt && !has_eq) continue;
                        const int ti = ti_g0 + b;
                        const int off_g = ti << 2;
                        const int t_base = ti << 7;
#pragma loop_unroll(1)
                        for (int vh = 0; vh < 2 && n_g < lim_n; ++vh) {
                            const int off_h = off_g + (vh << 1);
                            unsigned int gt_w0 = 0u, gt_w1 = 0u;
                            if (has_gt) {
                                int5 gc = {off_h, t, 0, 0, 0};
                                gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                gc[0] = off_h + 1;
                                gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            }
                            unsigned int eq_w0 = 0u, eq_w1 = 0u;
                            if (has_eq && ties_m2 > 0) {
                                int5 gc = {2048 + off_h, t, 0, 0, 0};
                                eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                gc[0] = 2048 + off_h + 1;
                                eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            }
                            if (((gt_w0 | eq_w0) | (gt_w1 | eq_w1)) == 0u) continue;
                            const int j_base = t_base + (vh << 6);
                            int5 sc_v = {j_base, t, 0, 0, 0};
                            const float64 raw = v_f32_ld_tnsr_b(sc_v, scores, SW_L0CS);
                            const float64 raw_sw = v_f32_mov_group_b(raw, 0xffffffff, swap_g, raw);
#pragma loop_unroll(1)
                            for (int hw = 0; hw < 2 && n_g < lim_n; ++hw) {
                                const unsigned int gt_w = (hw == 0) ? gt_w0 : gt_w1;
                                const unsigned int eq_w = (is_m2 && ties_m2 > 0) ? ((hw == 0) ? eq_w0 : eq_w1) : 0u;
                                unsigned int active = gt_w | eq_w;
                                if (active == 0u) continue;
                                const int l_off = hw << 5;
                                while (active != 0u && n_g < lim_n) {
                                    const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                    const unsigned int bm = 1u << bit;
                                    active ^= bm;
                                    if (is_m2 && ((gt_w & bm) == 0u)) {
                                        if (ties_m2 <= 0) { active &= gt_w; continue; }
                                        --ties_m2;
                                        if (ties_m2 == 0) { active &= gt_w; active_tiles &= gt_tnz; }
                                    }
                                    const int lane64 = l_off + bit;
                                    const int sl = n_g & 63;
                                    sv_vec = v_f32_sel_eq_i32_b(lane_id, sl, bcast_lane64_f32(raw, raw_sw, lane64), sv_vec);
                                    si_vec = v_i32_sel_eq_i32_b(lane_id, sl, k_seg + j_base + lane64, si_vec);
                                    ++n_g;
                                    if ((n_g & 63) == 0) {
                                        const int vi = (n_g >> 6) - 1;
                                        u32_vlm[vi] = f32_to_ord_u32_v(sv_vec);
                                        if (is_c4k) {
                                            int5 bmc = {bm_f_base + (vi << 6), t, 0, 0, 0};
                                            v_f32_st_tnsr(bmc, bm_buf, sv_vec);
                                            bmc[0] = bm_i_base + (vi << 6);
                                            v_f32_st_tnsr(bmc, bm_buf, as_float64(si_vec));
                                        } else {
                                            b_vlm_f[16 + vi] = sv_vec;
                                            b_vlm_i[24 + vi] = si_vec;
                                        }
                                        sv_vec = (float64)0.0f;
                                        si_vec = (int64)(-1);
                                    }
                                }
                            }
                        }
                    }
                }
                if ((n_g & 63) != 0) {
                    const int vi = n_g >> 6;
                    const bool64 valid = v_i32_cmp_less_b(lane_id, n_g & 63);
                    u32_vlm[vi] = v_u32_mov_vb(f32_to_ord_u32_v(sv_vec), 0, (uint64)0u, valid, 0);
                    if (is_c4k) {
                        int5 bmc = {bm_f_base + (vi << 6), t, 0, 0, 0};
                        v_f32_st_tnsr(bmc, bm_buf, sv_vec);
                        bmc[0] = bm_i_base + (vi << 6);
                        v_f32_st_tnsr(bmc, bm_buf, as_float64(si_vec));
                    } else {
                        b_vlm_f[16 + vi] = sv_vec;
                        b_vlm_i[24 + vi] = si_vec;
                    }
                }
                if (n_g <= 0) {
                    int5 nswc = {23, t, 0, 0, 0};
                    v_i32_st_tnsr_partial(nswc, cand_cnt, (int64)0, 0, 0);
                    continue;
                }
                n_u32_s = (n_g + 63) >> 6;
                if (is_c4k) {
                    emit_kind = 1;
                } else {
                    emit_kind = 0;
                    n_sv_small = n_u32_s;
#pragma loop_unroll(1)
                    for (int v = 0; v < n_sv_small; ++v) {
                        int5 bc = {v << 6, t, 0, 0, 0};
                        v_f32_st_tnsr(bc, bm_buf, b_vlm_f[16 + v]);
                        bc[0] += 512;
                        v_f32_st_tnsr(bc, bm_buf, as_float64(b_vlm_i[24 + v]));
                    }
                }
            } else if (vpu_radix) {
                // Phase 1B.1 fallback (G2M_PF_IDX_REDUCE_FUSE=0, cnt_s > 4096): 100% VPU 32-bit exact radix!
#pragma loop_unroll(1)
                for (int g = 0; g < n_grp_s1; ++g) {
                    mc[0] = g;
                    const unsigned int m = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    if (m == 0u) continue;
                    unsigned int pairs = (m | (m >> 1)) & 0x55555555u;
                    const int ti8_g0 = g << 4;
                    while (pairs != 0u) {
                        const int b2 = s_u32_find_first(pairs, SW_FIND_ONE | SW_LSB);
                        pairs &= (pairs - 1u);
                        s_idx_slm[n_act_list++] = ti8_g0 + (b2 >> 1);
                    }
                }
                if (n_act_list <= 0) {
                    int5 nswc = {23, t, 0, 0, 0};
                    v_i32_st_tnsr_partial(nswc, cand_cnt, (int64)0, 0, 0);
                    continue;
                }
                int5 trc_in = {21, t, 0, 0, 0};
                T_run_s = s_f32_ld_g((__global__ float*)gen_addr(trc_in, cand_cnt));
                emit_kind = 2;
                if (n_act_list <= 48) {
#pragma loop_unroll(1)
                    for (int idx = 0; idx < n_act_list; ++idx) {
                        const int j0 = s_idx_slm[idx] << 8;
                        const int base_v = idx << 2;
#pragma loop_unroll(1)
                        for (int q = 0; q < 4; ++q) {
                            u32_vlm[base_v + q] = load_surv_ord_u32(scores, j0 + (q << 6), t, seg_len, lane_id, T_run_s, rev_mode);
                        }
                    }
                    n_u32_s = n_act_list << 2;
                } else {
                    use_byte_radix = 1;
                }
            } else {
                // Rollback toggle (G2M_PF_TOPK_VPU_RADIX=0): legacy scalar SLM binary heap + Shell sort!
                int n_s = 0;
                int heap_ready = 0;
#pragma loop_unroll(1)
                for (int g = 0; g < n_grp_s1; ++g) {
                    mc[0] = g;
                    unsigned int active_tiles = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    if (active_tiles == 0u) continue;
                    const int ti_g0 = g << 5;
                    while (active_tiles != 0u) {
                        const int b = s_u32_find_first(active_tiles, SW_FIND_ONE | SW_LSB);
                        active_tiles &= (active_tiles - 1u);
                        const int ti = ti_g0 + b;
                        const int off_g = ti << 2;
                        const int t_base = ti << 7;
#pragma loop_unroll(1)
                        for (int w = 0; w < 4; ++w) {
                            int5 gc = {off_g + w, t, 0, 0, 0};
                            unsigned int active = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            if (active == 0u) continue;
                            const int w_base = t_base + (w << 5);
                            while (active != 0u) {
                                const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                active &= (active - 1u);
                                const int s = w_base + bit;
                                const float sv = s_f32_ld_g((__global__ float*)gen_addr((int5){s, t, 0, 0, 0}, scores));
                                const int kv = g2m_s_f32_to_ord_i32(sv);
                                const int gi = k_seg + s;
                                if (n_s < topk) {
                                    s_val_slm[n_s] = kv;
                                    s_idx_slm[n_s] = gi;
                                    ++n_s;
                                    if (n_s == topk) {
#pragma loop_unroll(1)
                                        for (int h = (topk >> 1) - 1; h >= 0; --h) heap_sift_down(h, topk);
                                        heap_ready = 1;
                                    }
                                } else if (kv > s_val_slm[0]) {
                                    s_val_slm[0] = kv;
                                    s_idx_slm[0] = gi;
                                    heap_sift_down(0, topk);
                                }
                            }
                        }
                    }
                }
                if (heap_ready) {
#pragma loop_unroll(1)
                    for (int gap = n_s >> 1; gap > 0; gap >>= 1) {
#pragma loop_unroll(1)
                        for (int i = gap; i < n_s; ++i) {
                            const int ti_s = s_idx_slm[i];
                            const int tv_s = s_val_slm[i];
                            int j = i;
                            while (j >= gap && s_idx_slm[j - gap] > ti_s) {
                                s_idx_slm[j] = s_idx_slm[j - gap];
                                s_val_slm[j] = s_val_slm[j - gap];
                                j -= gap;
                            }
                            s_idx_slm[j] = ti_s;
                            s_val_slm[j] = tv_s;
                        }
                    }
                }
                if (n_s <= 0) {
                    int5 nswc = {23, t, 0, 0, 0};
                    v_i32_st_tnsr_partial(nswc, cand_cnt, (int64)0, 0, 0);
                    continue;
                }
                uint64  su_vec = (uint64)0u;
                float64 sv_vec = (float64)0.0f;
                int64   si_vec = (int64)(-1);
#pragma loop_unroll(1)
                for (int c = 0; c < n_s; ++c) {
                    const int oi_c = s_val_slm[c];
                    const unsigned int ou_c = ((unsigned int)oi_c) ^ 0x80000000u;
                    const float fv_c = g2m_s_ord_i32_to_f32(oi_c);
                    const int sl = c & 63;
                    su_vec = v_u32_sel_eq_i32_b(lane_id, sl, ou_c, su_vec);
                    sv_vec = v_f32_sel_eq_i32_b(lane_id, sl, fv_c, sv_vec);
                    si_vec = v_i32_sel_eq_i32_b(lane_id, sl, s_idx_slm[c], si_vec);
                    if (sl == 63) {
                        const int vi = c >> 6;
                        u32_vlm[vi] = su_vec;
                        int5 bc = {vi << 6, t, 0, 0, 0};
                        v_f32_st_tnsr(bc, bm_buf, sv_vec);
                        bc[0] += 512;
                        v_f32_st_tnsr(bc, bm_buf, as_float64(si_vec));
                        su_vec = (uint64)0u;
                        sv_vec = (float64)0.0f;
                        si_vec = (int64)(-1);
                    }
                }
                if ((n_s & 63) != 0) {
                    const int vi = n_s >> 6;
                    u32_vlm[vi] = su_vec;
                    int5 bc = {vi << 6, t, 0, 0, 0};
                    v_f32_st_tnsr(bc, bm_buf, sv_vec);
                    bc[0] += 512;
                    v_f32_st_tnsr(bc, bm_buf, as_float64(si_vec));
                }
                emit_kind = 0;
                n_sv_small = (n_s + 63) >> 6;
                n_u32_s = n_sv_small;
            }
        }

        // SINGLE deduplicated R load -> vlm_ru[0..7]!
#pragma loop_unroll(1)
        for (int v = 0; v < 8; ++v) {
            int5 rc = {v << 6, t, 0, 0, 0};
            const float64 rv = v_f32_ld_tnsr_b(rc, stream_topk_val, SW_L0CS);
            const int64   ri = v_i32_ld_tnsr_b(rc, c_idxs, SW_L0CS);
            const bool64 valid_r = v_i32_cmp_geq_b(ri, (int64)0);
            vlm_ru[v] = v_u32_mov_vb(f32_to_ord_u32_v(rv), 0, (uint64)0u, valid_r, 0);
        }

        // UNIFIED Exact 32-bit F32 Threshold Search on R U S:
        //   - !use_byte_radix && n_u32_s <= 32: 4-way 64-wide 32-bit VLM search (0 conversion, 0 extra HBM, 0 spills!)
        //   - !use_byte_radix && 32 < n_u32_s <= 192: In-VLM 256-wide 4-byte uchar256 radix (work_vlm[192..239], 0 extra HBM!)
        //   -  use_byte_radix (n_vecs > 192): streaming HBM 256-wide 4-byte uchar256 radix (up to all 65,536 keys, 0 spills!)
        uint64 thr_u = (uint64)0u;
        const int do_byte_radix = use_byte_radix || (n_u32_s > 32);
        if (!do_byte_radix) {
#pragma loop_unroll(1)
            for (int bit = 31; bit >= 0; --bit) {
                const uint64 trial = thr_u | (uint64)(1u << bit);
                int64 c0 = (int64)0, c1 = (int64)0, c2 = (int64)0, c3 = (int64)0;
#pragma loop_unroll(1)
                for (int v = 0; v < 8; v += 4) {
                    c0 = v_i32_add_vb(c0, 1, 0, c0, v_u32_cmp_geq_b(vlm_ru[v + 0], trial), 0);
                    c1 = v_i32_add_vb(c1, 1, 0, c1, v_u32_cmp_geq_b(vlm_ru[v + 1], trial), 0);
                    c2 = v_i32_add_vb(c2, 1, 0, c2, v_u32_cmp_geq_b(vlm_ru[v + 2], trial), 0);
                    c3 = v_i32_add_vb(c3, 1, 0, c3, v_u32_cmp_geq_b(vlm_ru[v + 3], trial), 0);
                }
                int v = 0;
#pragma loop_unroll(1)
                for (; v + 4 <= n_u32_s; v += 4) {
                    c0 = v_i32_add_vb(c0, 1, 0, c0, v_u32_cmp_geq_b(u32_vlm[v + 0], trial), 0);
                    c1 = v_i32_add_vb(c1, 1, 0, c1, v_u32_cmp_geq_b(u32_vlm[v + 1], trial), 0);
                    c2 = v_i32_add_vb(c2, 1, 0, c2, v_u32_cmp_geq_b(u32_vlm[v + 2], trial), 0);
                    c3 = v_i32_add_vb(c3, 1, 0, c3, v_u32_cmp_geq_b(u32_vlm[v + 3], trial), 0);
                }
                for (; v < n_u32_s; ++v)
                    c0 = v_i32_add_vb(c0, 1, 0, c0, v_u32_cmp_geq_b(u32_vlm[v], trial), 0);
                const int64 cnt_i = g2m_sum64_i32((c0 + c1) + (c2 + c3));
                thr_u = v_u32_mov_vb(trial, 0, thr_u, v_i32_cmp_geq_b(cnt_i, topk), 0);
            }
        } else {
            // SINGLE deduplicated 4-byte 256-wide uchar256 exact radix (in-VLM work_vlm[192..239] OR streaming work_vlm[0..255])!
            const int in_vlm_radix = !use_byte_radix;
            __local__ uchar256* b_vlm = in_vlm_radix ? (work_vlm + 192) : work_vlm;
            int64 gt_used = (int64)0;
            __local__ uchar256* ru_b_vlm = (__local__ uchar256*)vlm_su;
#pragma loop_unroll(1)
            for (int bp = 3; bp >= 0; --bp) {
                const int sh = bp << 3;
                const unsigned int pmask_s = (bp == 3) ? 0u : (0xffffffffu << (sh + 8));
#pragma loop_unroll(1)
                for (int hf = 0; hf < 2; ++hf) {
                    const int vb = hf << 2;
                    uint64 b0 = (uint64)0u, b1 = (uint64)0u, b2 = (uint64)0u, b3 = (uint64)0u;
#pragma loop_unroll(1)
                    for (int q = 0; q < 4; ++q) {
                        const uint64 rv = vlm_ru[vb + q];
                        const uint64 bq = v_u32_mov_vb((rv >> sh) & 255u, 0, (uint64)0u,
                                                       v_u32_cmp_grt_b(rv, (uint64)0u) & v_u32_cmp_eq_b(rv & pmask_s, thr_u), 0);
                        if (q == 0) b0 = bq; else if (q == 1) b1 = bq; else if (q == 2) b2 = bq; else b3 = bq;
                    }
                    ru_b_vlm[hf] = pack4_u32_to_u8(b0, b1, b2, b3);
                }
                int w_idx = 0;
                if (in_vlm_radix) {
#pragma loop_unroll(1)
                    for (int v = 0; v < n_u32_s; v += 4) {
                        uint64 h0 = (uint64)0u, h1 = (uint64)0u, h2 = (uint64)0u, h3 = (uint64)0u;
#pragma loop_unroll(1)
                        for (int q = 0; q < 4 && v + q < n_u32_s; ++q) {
                            const uint64 o = u32_vlm[v + q];
                            const uint64 hq = v_u32_mov_vb((o >> sh) & 255u, 0, (uint64)0u,
                                                           v_u32_cmp_grt_b(o, (uint64)0u) & v_u32_cmp_eq_b(o & pmask_s, thr_u), 0);
                            if (q == 0) h0 = hq; else if (q == 1) h1 = hq; else if (q == 2) h2 = hq; else h3 = hq;
                        }
                        b_vlm[w_idx++] = pack4_u32_to_u8(h0, h1, h2, h3);
                    }
                } else if (emit_kind == 3) {
                    uint64 h0 = (uint64)0u, h1 = (uint64)0u, h2 = (uint64)0u, h3 = (uint64)0u;
                    int slot = 0;
#pragma loop_unroll(1)
                    for (int ac = 0; ac < n_act_list; ++ac) {
                        const int sc_b = chunk24_sc_base(s_idx_slm[ac]);
                        const int cnt_ci = s_val_slm[ac];
                        const int nv_c = (cnt_ci + 63) >> 6;
#pragma loop_unroll(1)
                        for (int v = 0; v < nv_c; ++v) {
                            const uint64 o = load_sqz_ord_u32(scores, sc_b + (v << 6), t, cnt_ci - (v << 6), lane_id);
                            const uint64 hv = v_u32_mov_vb((o >> sh) & 255u, 0, (uint64)0u,
                                                           v_u32_cmp_grt_b(o, (uint64)0u) & v_u32_cmp_eq_b(o & pmask_s, thr_u), 0);
                            if (slot == 0) h0 = hv;
                            else if (slot == 1) h1 = hv;
                            else if (slot == 2) h2 = hv;
                            else h3 = hv;
                            if (++slot == 4) {
                                b_vlm[w_idx++] = pack4_u32_to_u8(h0, h1, h2, h3);
                                h0 = (uint64)0u; h1 = (uint64)0u; h2 = (uint64)0u; h3 = (uint64)0u;
                                slot = 0;
                            }
                        }
                    }
                    if (slot > 0) b_vlm[w_idx++] = pack4_u32_to_u8(h0, h1, h2, h3);
                } else {
#pragma loop_unroll(1)
                    for (int idx = 0; idx < n_act_list; ++idx) {
                        const int j0 = s_idx_slm[idx] << 8;
                        uint64 h0 = (uint64)0u, h1 = (uint64)0u, h2 = (uint64)0u, h3 = (uint64)0u;
#pragma loop_unroll(1)
                        for (int q = 0; q < 4; ++q) {
                            const uint64 oq = load_surv_ord_u32(scores, j0 + (q << 6), t, seg_len, lane_id, T_run_s, rev_mode);
                            const uint64 hq = v_u32_mov_vb((oq >> sh) & 255u, 0, (uint64)0u,
                                                           v_u32_cmp_grt_b(oq, (uint64)0u) & v_u32_cmp_eq_b(oq & pmask_s, thr_u), 0);
                            if (q == 0) h0 = hq; else if (q == 1) h1 = hq; else if (q == 2) h2 = hq; else h3 = hq;
                        }
                        b_vlm[w_idx++] = pack4_u32_to_u8(h0, h1, h2, h3);
                    }
                }
                uint64 thr_b = (uint64)0u;
                const int bit_end = (bp > 0) ? -1 : 0;
#pragma loop_unroll(1)
                for (int bit = 7; bit >= bit_end; --bit) {
                    const uint64 trial = (bit >= 0) ? (thr_b | (uint64)(1u << bit)) : ((thr_b + 1u) & 255u);
                    const ushort128 t16 = convert_uint128_to_ushort128((uint128){trial, trial}, SW_LINEAR);
                    const uchar256  t8  = convert_ushort256_to_uchar256((ushort256){t16, t16}, SW_LINEAR);
                    uchar256 c0 = v_u8_add_vb((uchar256)0, (unsigned char)1, 0, (uchar256)0, v_u8_cmp_geq_b(ru_b_vlm[0], t8), 0);
                    uchar256 c1 = v_u8_add_vb((uchar256)0, (unsigned char)1, 0, (uchar256)0, v_u8_cmp_geq_b(ru_b_vlm[1], t8), 0);
                    int ti = 0;
#pragma loop_unroll(1)
                    for (; ti + 2 <= w_idx; ti += 2) {
                        c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(b_vlm[ti + 0], t8), 0);
                        c1 = v_u8_add_vb(c1, (unsigned char)1, 0, c1, v_u8_cmp_geq_b(b_vlm[ti + 1], t8), 0);
                    }
                    if (ti < w_idx) c0 = v_u8_add_vb(c0, (unsigned char)1, 0, c0, v_u8_cmp_geq_b(b_vlm[ti], t8), 0);
                    const ushort128_pair_t w0 = v_convert_u8_to_u16_all_b(c0);
                    const ushort128_pair_t w1 = v_convert_u8_to_u16_all_b(c1);
                    const short128 sum16 = *((const short128*)&w0.v1) + *((const short128*)&w0.v2) +
                                           *((const short128*)&w1.v1) + *((const short128*)&w1.v2);
                    const int64 sum_cur = g2m_sum128_i16(sum16);
                    if (bit >= 0) {
                        thr_b = v_u32_mov_vb(trial, 0, thr_b, v_i32_cmp_geq_b(sum_cur + gt_used, topk), 0);
                    } else {
                        gt_used = gt_used + v_i32_sel_less_i32_b((int64)thr_b, 255, sum_cur, (int64)0);
                    }
                }
                thr_u = thr_u | (thr_b << sh);
            }
        }

        // SINGLE deduplicated R_gt[0..15]/R_eq[16..31] (+ small-S S_gt[32..47]/S_eq[48..63] when emit_kind==0) pack!
        uint64 mvec_u = (uint64)0u;
        int64 gt_acc = (int64)0;
        int64 r_keep_acc = (int64)0;
        const int n_rs = (emit_kind == 0) ? 2 : 1;
#pragma loop_unroll(1)
        for (int rs = 0; rs < n_rs; ++rs) {
            const int nv_rs = (rs == 0) ? 8 : n_sv_small;
            const int g_base = (rs == 0) ? 0 : 32;
            const int e_base = (rs == 0) ? 16 : 48;
#pragma loop_unroll(1)
            for (int v = 0; v < nv_rs; ++v) {
                const uint64 kv = (rs == 0) ? vlm_ru[v] : u32_vlm[v];
                const bool64 live = v_u32_cmp_grt_b(kv, (uint64)0u);
                const bool64 gp = live & v_u32_cmp_grt_b(kv, thr_u);
                const bool64 ep = live & v_u32_cmp_eq_b(kv, thr_u);
                gt_acc = v_i32_add_vb(gt_acc, 1, 0, gt_acc, gp, 0);
                if (rs == 0) r_keep_acc = v_i32_add_vb(r_keep_acc, 1, 0, r_keep_acc, gp | ep, 0);
                const uint64 bg = v_u32_mov_vb(bit32_u, 0, (uint64)0u, gp, 0);
                const uint64 be = v_u32_mov_vb(bit32_u, 0, (uint64)0u, ep, 0);
                const int64 mg = g2m_or32_pair_i32(*((const int64*)&bg));
                const int64 me = g2m_or32_pair_i32(*((const int64*)&be));
                const uint64 wg0 = as_uint64(v_i32_mov_dual_group_all_b(mg, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0));
                const uint64 wg1 = as_uint64(v_i32_mov_dual_group_all_b(mg, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0));
                const uint64 we0 = as_uint64(v_i32_mov_dual_group_all_b(me, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0));
                const uint64 we1 = as_uint64(v_i32_mov_dual_group_all_b(me, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0));
                mvec_u = v_u32_sel_eq_i32_b(lane_id, g_base + (v << 1) + 0, wg0, mvec_u);
                mvec_u = v_u32_sel_eq_i32_b(lane_id, g_base + (v << 1) + 1, wg1, mvec_u);
                mvec_u = v_u32_sel_eq_i32_b(lane_id, e_base + (v << 1) + 0, we0, mvec_u);
                mvec_u = v_u32_sel_eq_i32_b(lane_id, e_base + (v << 1) + 1, we1, mvec_u);
            }
        }

        // Pack S bitmaps into mvec_u[32..63] (+ bm_buf) according to emit_kind!
        int n_sw_out = 0;
        if (emit_kind == 3) {
            // 24-Chunk Dual-SQZ: S_gt[3072+ci*128], S_eq[6144+ci*128], vnz[9216/9280], cnz in mvec_u[32/48]!
            uint64 gt_vnz_all = (uint64)0u;
            uint64 eq_vnz_all = (uint64)0u;
            int flat_v = 0;
#pragma loop_unroll(1)
            for (int ac = 0; ac < n_act_list; ++ac) {
                const int ci = s_idx_slm[ac];
                const int sc_b = chunk24_sc_base(ci);
                const int cnt_ci = s_val_slm[ac];
                const int nv_c = (cnt_ci + 63) >> 6;  // 1..44 -> 1..2 blocks of 32 vectors
                const int n_blk = (nv_c + 31) >> 5;   // 1..2
                uint64 c_any_g = (uint64)0u;
                uint64 c_any_e = (uint64)0u;
#pragma loop_unroll(1)
                for (int blk = 0; blk < n_blk; ++blk) {
                    const int v0 = blk << 5;
                    const int v1 = ((v0 + 32) < nv_c) ? (v0 + 32) : nv_c;
                    uint64 g_vec = (uint64)0u;
                    uint64 e_vec = (uint64)0u;
                    uint64 g_vnz = (uint64)0u;
                    uint64 e_vnz = (uint64)0u;
#pragma loop_unroll(1)
                    for (int v = v0; v < v1; ++v) {
                        const uint64 kv = (!use_byte_radix)
                                              ? u32_vlm[flat_v++]
                                              : load_sqz_ord_u32(scores, sc_b + (v << 6), t, cnt_ci - (v << 6), lane_id);
                        const bool64 live = v_u32_cmp_grt_b(kv, (uint64)0u);
                        const bool64 gp = live & v_u32_cmp_grt_b(kv, thr_u);
                        const bool64 ep = live & v_u32_cmp_eq_b(kv, thr_u);
                        gt_acc = v_i32_add_vb(gt_acc, 1, 0, gt_acc, gp, 0);
                        const uint64 bg = v_u32_mov_vb(bit32_u, 0, (uint64)0u, gp, 0);
                        const uint64 be = v_u32_mov_vb(bit32_u, 0, (uint64)0u, ep, 0);
                        const int64 mg = g2m_or32_pair_i32(*((const int64*)&bg));
                        const int64 me = g2m_or32_pair_i32(*((const int64*)&be));
                        const uint64 wg0 = as_uint64(v_i32_mov_dual_group_all_b(mg, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0));
                        const uint64 wg1 = as_uint64(v_i32_mov_dual_group_all_b(mg, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0));
                        const uint64 we0 = as_uint64(v_i32_mov_dual_group_all_b(me, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0));
                        const uint64 we1 = as_uint64(v_i32_mov_dual_group_all_b(me, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0));
                        const int vl = v - v0;
                        g_vec = v_u32_sel_eq_i32_b(lane_id, (vl << 1) + 0, wg0, g_vec);
                        g_vec = v_u32_sel_eq_i32_b(lane_id, (vl << 1) + 1, wg1, g_vec);
                        e_vec = v_u32_sel_eq_i32_b(lane_id, (vl << 1) + 0, we0, e_vec);
                        e_vec = v_u32_sel_eq_i32_b(lane_id, (vl << 1) + 1, we1, e_vec);
                        const unsigned int vbit = 1u << vl;
                        g_vnz = v_u32_or_vb(g_vnz, vbit, 0, g_vnz, v_u32_cmp_neq_b(wg0 | wg1, (uint64)0u), 0);
                        e_vnz = v_u32_or_vb(e_vnz, vbit, 0, e_vnz, v_u32_cmp_neq_b(we0 | we1, (uint64)0u), 0);
                    }
                    int5 bc = {3072 + (ci << 7) + (blk << 6), t, 0, 0, 0};
                    v_f32_st_tnsr(bc, bm_buf, as_float64(g_vec));
                    bc[0] = 6144 + (ci << 7) + (blk << 6);
                    v_f32_st_tnsr(bc, bm_buf, as_float64(e_vec));
                    gt_vnz_all = v_u32_sel_eq_i32_b(lane_id, (ci << 1) + blk, g_vnz, gt_vnz_all);
                    eq_vnz_all = v_u32_sel_eq_i32_b(lane_id, (ci << 1) + blk, e_vnz, eq_vnz_all);
                    c_any_g |= g_vnz;
                    c_any_e |= e_vnz;
                }
                const unsigned int cbit = 1u << ci;
                mvec_u = v_u32_or_vb(mvec_u, cbit, 0, mvec_u, v_i32_cmp_eq_b(lane_id, 32) & v_u32_cmp_neq_b(c_any_g, (uint64)0u), 0);
                mvec_u = v_u32_or_vb(mvec_u, cbit, 0, mvec_u, v_i32_cmp_eq_b(lane_id, 48) & v_u32_cmp_neq_b(c_any_e, (uint64)0u), 0);
            }
            int5 vnc = {9216, t, 0, 0, 0};
            v_f32_st_tnsr(vnc, bm_buf, as_float64(gt_vnz_all));
            vnc[0] = 9280;
            v_f32_st_tnsr(vnc, bm_buf, as_float64(eq_vnz_all));
            n_sw_out = -3;
        } else if (emit_kind == 2) {
            // mode == 5 vpu_radix: S_gt[0..2047], S_eq[2048..4095], S_gt_tnz[32..47], S_eq_tnz[48..63]!
#pragma loop_unroll(1)
            for (int idx = 0; idx < n_act_list; ++idx) {
                const int ti8 = s_idx_slm[idx];
                const int base_v = idx << 2;
                const int j0 = ti8 << 8;
                int64 g_w8 = (int64)0, e_w8 = (int64)0;
                int64 g_or0 = (int64)0, g_or1 = (int64)0;
                int64 e_or0 = (int64)0, e_or1 = (int64)0;
#pragma loop_unroll(1)
                for (int q = 0; q < 4; ++q) {
                    const uint64 o = (!use_byte_radix)
                                         ? u32_vlm[base_v + q]
                                         : load_surv_ord_u32(scores, j0 + (q << 6), t, seg_len, lane_id, T_run_s, rev_mode);
                    const bool64 lv = v_u32_cmp_grt_b(o, (uint64)0u);
                    const bool64 gp = lv & v_u32_cmp_grt_b(o, thr_u);
                    const bool64 ep = lv & v_u32_cmp_eq_b(o, thr_u);
                    gt_acc = v_i32_add_vb(gt_acc, 1, 0, gt_acc, gp, 0);
                    const uint64 bg = v_u32_mov_vb(bit32_u, 0, (uint64)0u, gp, 0);
                    const uint64 be = v_u32_mov_vb(bit32_u, 0, (uint64)0u, ep, 0);
                    const int64 mg = g2m_or32_pair_i32(*((const int64*)&bg));
                    const int64 me = g2m_or32_pair_i32(*((const int64*)&be));
                    const int64 wg0 = v_i32_mov_dual_group_all_b(mg, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                    const int64 wg1 = v_i32_mov_dual_group_all_b(mg, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                    const int64 we0 = v_i32_mov_dual_group_all_b(me, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
                    const int64 we1 = v_i32_mov_dual_group_all_b(me, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
                    g_w8 = v_i32_sel_eq_i32_b(lane_id, (q << 1) + 0, wg0, g_w8);
                    g_w8 = v_i32_sel_eq_i32_b(lane_id, (q << 1) + 1, wg1, g_w8);
                    e_w8 = v_i32_sel_eq_i32_b(lane_id, (q << 1) + 0, we0, e_w8);
                    e_w8 = v_i32_sel_eq_i32_b(lane_id, (q << 1) + 1, we1, e_w8);
                    if (q < 2) { g_or0 |= (wg0 | wg1); e_or0 |= (we0 | we1); }
                    else       { g_or1 |= (wg0 | wg1); e_or1 |= (we0 | we1); }
                }
                int5 bc = {ti8 << 3, t, 0, 0, 0};
                v_f32_st_tnsr_partial(bc, bm_buf, as_float64(g_w8), 7, 0);
                bc[0] += 2048;
                v_f32_st_tnsr_partial(bc, bm_buf, as_float64(e_w8), 7, 0);
                const int grp = ti8 >> 4;
                const unsigned int bit0 = 1u << ((ti8 & 15) << 1);
                const unsigned int bit1 = bit0 << 1;
                const bool64 is_g = v_i32_cmp_eq_b(lane_id, 32 + grp);
                const bool64 is_e = v_i32_cmp_eq_b(lane_id, 48 + grp);
                mvec_u = v_u32_or_vb(mvec_u, bit0, 0, mvec_u, is_g & v_i32_cmp_neq_b(g_or0, (int64)0), 0);
                mvec_u = v_u32_or_vb(mvec_u, bit1, 0, mvec_u, is_g & v_i32_cmp_neq_b(g_or1, (int64)0), 0);
                mvec_u = v_u32_or_vb(mvec_u, bit0, 0, mvec_u, is_e & v_i32_cmp_neq_b(e_or0, (int64)0), 0);
                mvec_u = v_u32_or_vb(mvec_u, bit1, 0, mvec_u, is_e & v_i32_cmp_neq_b(e_or1, (int64)0), 0);
            }
            n_sw_out = -1;
        } else if (emit_kind == 1) {
            // compact-4K: S_gt[10240..10367], S_eq[10368..10495], S_gt_vnz[32..33], S_eq_vnz[48..49]!
            const int n_blk = (n_u32_s + 31) >> 5;
#pragma loop_unroll(1)
            for (int blk = 0; blk < n_blk; ++blk) {
                const int v0 = blk << 5;
                const int v1 = ((v0 + 32) < n_u32_s) ? (v0 + 32) : n_u32_s;
                uint64 g_vec = (uint64)0u;
                uint64 e_vec = (uint64)0u;
                const bool64 is_g = v_i32_cmp_eq_b(lane_id, 32 + blk);
                const bool64 is_e = v_i32_cmp_eq_b(lane_id, 48 + blk);
#pragma loop_unroll(1)
                for (int v = v0; v < v1; ++v) {
                    const uint64 kv = u32_vlm[v];
                    const bool64 live = v_u32_cmp_grt_b(kv, (uint64)0u);
                    const bool64 gp = live & v_u32_cmp_grt_b(kv, thr_u);
                    const bool64 ep = live & v_u32_cmp_eq_b(kv, thr_u);
                    gt_acc = v_i32_add_vb(gt_acc, 1, 0, gt_acc, gp, 0);
                    const uint64 bg = v_u32_mov_vb(bit32_u, 0, (uint64)0u, gp, 0);
                    const uint64 be = v_u32_mov_vb(bit32_u, 0, (uint64)0u, ep, 0);
                    const int64 mg = g2m_or32_pair_i32(*((const int64*)&bg));
                    const int64 me = g2m_or32_pair_i32(*((const int64*)&be));
                    const uint64 wg0 = as_uint64(v_i32_mov_dual_group_all_b(mg, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0));
                    const uint64 wg1 = as_uint64(v_i32_mov_dual_group_all_b(mg, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0));
                    const uint64 we0 = as_uint64(v_i32_mov_dual_group_all_b(me, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0));
                    const uint64 we1 = as_uint64(v_i32_mov_dual_group_all_b(me, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0));
                    const int lv = v - v0;
                    g_vec = v_u32_sel_eq_i32_b(lane_id, (lv << 1) + 0, wg0, g_vec);
                    g_vec = v_u32_sel_eq_i32_b(lane_id, (lv << 1) + 1, wg1, g_vec);
                    e_vec = v_u32_sel_eq_i32_b(lane_id, (lv << 1) + 0, we0, e_vec);
                    e_vec = v_u32_sel_eq_i32_b(lane_id, (lv << 1) + 1, we1, e_vec);
                    const unsigned int vbit = 1u << lv;
                    mvec_u = v_u32_or_vb(mvec_u, vbit, 0, mvec_u, is_g & v_u32_cmp_neq_b(wg0 | wg1, (uint64)0u), 0);
                    mvec_u = v_u32_or_vb(mvec_u, vbit, 0, mvec_u, is_e & v_u32_cmp_neq_b(we0 | we1, (uint64)0u), 0);
                }
                int5 bc = {10240 + (blk << 6), t, 0, 0, 0};
                v_f32_st_tnsr(bc, bm_buf, as_float64(g_vec));
                bc[0] = 10368 + (blk << 6);
                v_f32_st_tnsr(bc, bm_buf, as_float64(e_vec));
            }
            n_sw_out = -2;
        } else {
            // small S (<=512) already packed into mvec_u[32..63] during the unified R+S pass above!
            n_sw_out = n_sv_small << 1;
        }

        // SINGLE deduplicated meta_buf + cand_cnt[21..23] handoff to pf2, with universal lossless Zero-Survivor gate!
        int5 m0c = {0, t, 0, 0, 0};
        v_i32_st_tnsr(m0c, meta_buf, *((const int64*)&mvec_u));

        const int64 gt_tot_v = g2m_sum64_i32(gt_acc);
        int64 n_sw_v = (int64)n_sw_out;
        if (zero_surv_en) {
            const int64 s_dups = v_i32_mov_dual_group_all_b(*((const int64*)&mvec_u), 0xffffffff, 2, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
            const int64 s_or = g2m_or32_pair_i32(s_dups);
            const int64 s_gt_or = v_i32_mov_dual_group_all_b(s_or, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
            const int64 s_eq_or = v_i32_mov_dual_group_all_b(s_or, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
            const int64 no_gt = v_i32_sel_eq_i32_b(s_gt_or, (int64)0, (int64)1, (int64)0);
            const int64 no_eq = v_i32_sel_eq_i32_b(s_eq_or, (int64)0, (int64)1, (int64)0);
            const int64 r_full = v_i32_sel_geq_i32_b(g2m_sum64_i32(r_keep_acc), (int64)topk, (int64)1, (int64)0);
            const int64 gt_full = v_i32_sel_geq_i32_b(gt_tot_v, (int64)topk, (int64)1, (int64)0);
            const int64 ok_cond = rev_mode ? ((no_eq & r_full) | gt_full) : r_full;
            n_sw_v = v_i32_sel_neq_i32_b(no_gt & ok_cond, (int64)0, (int64)0, n_sw_v);
        }
        const float64 thr_f = ord_u32_to_f32_v(thr_u);
        int64 tc = (int64)0;
        tc = v_i32_sel_eq_i32_b(lane_id, 0, as_int64(thr_f), tc);
        tc = v_i32_sel_eq_i32_b(lane_id, 1, gt_tot_v, tc);
        tc = v_i32_sel_eq_i32_b(lane_id, 2, n_sw_v, tc);
        int5 trc = {21, t, 0, 0, 0};
        v_i32_st_tnsr_partial(trc, cand_cnt, tc, 2, 0);
    }
}
