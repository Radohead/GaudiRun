// DSV4.1f W7.5-PF: Direct FP8_152 (E5M2, bias_out=15, HW relu=true) 256-Wide Indexer Reduction
// WITH 24-Chunk Zero-Imbalance Dual-SQZ Filter (retains Dual-SQZ to avoid F20 +67.4 ms regression!).
//
// MME computes iq_f8 (FP8_143, bias_a=11) @ ik_f8^T (FP8_143, bias_b=11) -> dots_h8 (FP8_152, bias_out=15, relu=true).
// Because bias_a/bias_b are shifted by +4 each (+8 total = 1/256), worst-case dot 128*240^2/256 = 28,800 <= 57,344
// (strictly 0 E5M2 overflow!). This kernel multiplies iw_eff by exact power-of-2 256.0f (zero precision loss),
// unpacks 256 FP8_152 dots via v_convert_h8_to_bf16_all_b, accumulates 32 heads in F32 (skipping TPC ReLU max!),
// applies per-key k_scale[j_seg], and preserves the exact Dual-SQZ bm_buf/scores/cand_bmax contract of topk_pf0/1/2.
//
// Tensors (TPC dim 0 fastest):
//   0: dots_h8   u8  [TILE_N, 32, TW]       (SRAM output of FP8_143 -> FP8_152 relu MME; TILE_N=8192 or 4096)
//   1: iw_eff    f32 [32, T_full]           (HBM: iw * q_scale)
//   2: pos_buf   i32 [1 or T_full]          (HBM)
//   3: cand_cnt  i32 [64, T_full]           (HBM; [0]=nb if is_pruned, [21]=T_run f32 if fuse_mode==1)
//   4: scores    f32 [max_cmp_pad, T_full]  (HBM; full or Dual-SQZ squeezed)
//   5: bm_buf    f32 [12288, T_full]        (HBM; [ci*128..+127]=raw p0_a/p0_b mask when fuse==1)
//   6: cand_bmax f32 [bmax_stride, T_full]  (HBM; [ci*1024..+cnt-1]=squeezed j_loc, [24576+ci]=chunk_cnt)
//   7: k_scale   f32 [65536]                (HBM: per-key F32 exact scale for active 64K segment)
// Index space: [3 * TW] (TILE_N==8192 or 4096) or [(TILE_N / 128) * TW].
// Params: t_base, k_base, ratio_flags (bits[0..7]=ratio, bits[8..15]=fuse_mode), is_prefill, is_pruned.
#include "g2m_math_gaudi2.h"

__local__ unsigned int iw_pack[16];

static inline unsigned int f32_to_bf16_bits(float x) {
    const unsigned int u = *(const unsigned int*)&x;
    const unsigned int rnd = 0x7fffu + ((u >> 16) & 1u);
    return (u + rnd) >> 16;
}

static inline bf16 u32_to_bf16(unsigned int bits) {
    const unsigned short s = (unsigned short)bits;
    return *(const bf16*)&s;
}

typedef struct {
    float64 v0;
    float64 v1;
    float64 v2;
    float64 v3;
} g2m_f64_x4_t;

// 256-wide FP8_152 (E5M2) -> 4 x 64-lane natural F32 via v_convert_h8_to_bf16_all_b + g2m_eo_to_nat.
// MME already applied relu=true in hardware, so 0 TPC v_bf16_max_b instructions are needed!
// dv256 must be 256-byte aligned.
static inline g2m_f64_x4_t reduce_32h_h8_256(tensor dots_h8, int dv256, int wt) {
    float128 ae0 = {0}, ae1 = {0}, ae2 = {0}, ae3 = {0};
    float128 ao0 = {0}, ao1 = {0}, ao2 = {0}, ao3 = {0};
    int5 dc0 = {dv256, 0, wt, 0, 0};
    int5 dc1 = {dv256, 1, wt, 0, 0};
    int5 dc2 = {dv256, 2, wt, 0, 0};
    int5 dc3 = {dv256, 3, wt, 0, 0};
#pragma loop_unroll(1)
    for (int h = 0; h < 32; h += 4) {
        dc0[1] = h + 0; dc1[1] = h + 1; dc2[1] = h + 2; dc3[1] = h + 3;
        const uchar256 u0 = v_u8_ld_tnsr_b(dc0, dots_h8, SW_L0CS);
        const uchar256 u1 = v_u8_ld_tnsr_b(dc1, dots_h8, SW_L0CS);
        const uchar256 u2 = v_u8_ld_tnsr_b(dc2, dots_h8, SW_L0CS);
        const uchar256 u3 = v_u8_ld_tnsr_b(dc3, dots_h8, SW_L0CS);
        const bfloat128_pair_t p0 = v_convert_h8_to_bf16_all_b(*((const minihalf256*)&u0));
        const bfloat128_pair_t p1 = v_convert_h8_to_bf16_all_b(*((const minihalf256*)&u1));
        const bfloat128_pair_t p2 = v_convert_h8_to_bf16_all_b(*((const minihalf256*)&u2));
        const bfloat128_pair_t p3 = v_convert_h8_to_bf16_all_b(*((const minihalf256*)&u3));
        const unsigned int wp0 = iw_pack[(h >> 1) + 0];
        const unsigned int wp1 = iw_pack[(h >> 1) + 1];
        const bfloat128 w0 = (bfloat128)u32_to_bf16(wp0 & 0xffffu);
        const bfloat128 w1 = (bfloat128)u32_to_bf16(wp0 >> 16);
        const bfloat128 w2 = (bfloat128)u32_to_bf16(wp1 & 0xffffu);
        const bfloat128 w3 = (bfloat128)u32_to_bf16(wp1 >> 16);
        ae0 = v_bf16_mac_acc32_b(p0.v1, w0, ae0, 0);
        ao0 = v_bf16_mac_acc32_b(p0.v2, w0, ao0, 0);
        ae1 = v_bf16_mac_acc32_b(p1.v1, w1, ae1, 0);
        ao1 = v_bf16_mac_acc32_b(p1.v2, w1, ao1, 0);
        ae2 = v_bf16_mac_acc32_b(p2.v1, w2, ae2, 0);
        ao2 = v_bf16_mac_acc32_b(p2.v2, w2, ao2, 0);
        ae3 = v_bf16_mac_acc32_b(p3.v1, w3, ae3, 0);
        ao3 = v_bf16_mac_acc32_b(p3.v2, w3, ao3, 0);
    }
    const float64 e_lo = (ae0.v1 + ae1.v1) + (ae2.v1 + ae3.v1);
    const float64 e_hi = (ae0.v2 + ae1.v2) + (ae2.v2 + ae3.v2);
    const float64 o_lo = (ao0.v1 + ao1.v1) + (ao2.v1 + ao3.v1);
    const float64 o_hi = (ao0.v2 + ao1.v2) + (ao2.v2 + ao3.v2);
    // Double-level EO inverse: v_convert_h8_to_bf16_all_b splits even/odd bytes, then
    // v_bf16_mac_acc32_b splits even/odd again -> e_lo=[0,4..252], e_hi=[2,6..254], o_lo=[1,5..253], o_hi=[3,7..255].
    const float64_pair_t ev = g2m_eo_to_nat(e_lo, e_hi);
    const float64_pair_t od = g2m_eo_to_nat(o_lo, o_hi);
    const float64_pair_t n01 = g2m_eo_to_nat(ev.v1, od.v1);
    const float64_pair_t n23 = g2m_eo_to_nat(ev.v2, od.v2);
    g2m_f64_x4_t res;
    res.v0 = n01.v1;
    res.v1 = n01.v2;
    res.v2 = n23.v1;
    res.v3 = n23.v2;
    return res;
}

static inline void emit_sqz_pair(int wi, int5 sqz_sc, tensor scores, int5 sqz_id, tensor cand_bmax,
                                 float64 v1, float64 v2, float64 id1, float64 id2,
                                 bool64 gt1, bool64 gt2, bool64 gid1, bool64 gid2) {
    if (wi == 0) {
        v_f32_st_tnsr_sqz(sqz_sc, scores,    0, v1,  0, from_bool64(gt1),  0);
        v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 1, id1, 0, from_bool64(gid1), 0);
        v_f32_st_tnsr_sqz(sqz_sc, scores,    0, v2,  0, from_bool64(gt2),  0);
        v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 1, id2, 0, from_bool64(gid2), 0);
    } else if (wi == 1) {
        v_f32_st_tnsr_sqz(sqz_sc, scores,    2, v1,  0, from_bool64(gt1),  0);
        v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 3, id1, 0, from_bool64(gid1), 0);
        v_f32_st_tnsr_sqz(sqz_sc, scores,    2, v2,  0, from_bool64(gt2),  0);
        v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 3, id2, 0, from_bool64(gid2), 0);
    } else if (wi == 2) {
        v_f32_st_tnsr_sqz(sqz_sc, scores,    4, v1,  0, from_bool64(gt1),  0);
        v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 5, id1, 0, from_bool64(gid1), 0);
        v_f32_st_tnsr_sqz(sqz_sc, scores,    4, v2,  0, from_bool64(gt2),  0);
        v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 5, id2, 0, from_bool64(gid2), 0);
    } else {
        v_f32_st_tnsr_sqz(sqz_sc, scores,    6, v1,  0, from_bool64(gt1),  0);
        v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 7, id1, 0, from_bool64(gid1), 0);
        v_f32_st_tnsr_sqz(sqz_sc, scores,    6, v2,  0, from_bool64(gt2),  0);
        v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 7, id2, 0, from_bool64(gid2), 0);
    }
}

void main(tensor dots_h8, tensor iw_eff, tensor pos_buf, tensor cand_cnt, tensor scores,
          tensor bm_buf, tensor cand_bmax, tensor k_scale,
          int t_base, int k_base, int ratio_flags, int is_prefill, int is_pruned)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int tile_n = get_dim_size(dots_h8, 0);
    const int is_8k = (tile_n == 8192);
    const int is_4k = (tile_n == 4096);
    const int n_chunks = (is_8k || is_4k) ? 3 : (tile_n >> 7);
    const int T_full = get_dim_size(iw_eff, 1);
    const int wrap_64k = (get_dim_size(scores, 0) == 65536);
    const int bmax_ok = (get_dim_size(cand_bmax, 0) >= 24640);
    const int ratio = ratio_flags & 0xff;
    const int fuse_mode = (ratio_flags >> 8) & 0xff;
    const int can_fuse = (fuse_mode == 1) && is_8k && wrap_64k && bmax_ok && (is_pruned == 0);

    const int multi = (!is_prefill) && (get_dim_size(pos_buf, 0) > 1);
    int5 pc = {0, 0, 0, 0, 0};
    const int start_pos = multi ? 0 : s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
    const int end_pos = start_pos + T_full;
    const int cmp_len_base = (ratio == 2) ? (end_pos >> 1) : end_pos;

    const int64 lane_id = (int64)read_lane_id_4b_b();

    if (can_fuse) {
        reset_sqz_cntr(0, 0, 1, 0);
        reset_sqz_cntr(1, 0, 1, 0);
        reset_sqz_cntr(2, 0, 1, 0);
        reset_sqz_cntr(3, 0, 1, 0);
        reset_sqz_cntr(4, 0, 1, 0);
        reset_sqz_cntr(5, 0, 1, 0);
        reset_sqz_cntr(6, 0, 1, 0);
        reset_sqz_cntr(7, 0, 1, 0);
    }

    int cached_t = -1;
    int cached_N_eff = 0;
    int cached_filt = 0;
    float cached_trun = -1.0e30f;

    int wt = start[0] / n_chunks;
    int ck = start[0] - wt * n_chunks;
    int wi = 0;
    for (int idx = start[0]; idx < end[0]; ++idx, ++wi) {
        const int t = (is_pruned == 2) ? (t_base + (wt >> 1)) : (t_base + wt);
        const int eff_k_base = (is_pruned == 2) ? (k_base + ((wt & 1) << 13)) : k_base;

        if (t != cached_t) {
            cached_t = t;
            int cmp_len = cmp_len_base;
            if (multi) {
                int5 ptc = {t, 0, 0, 0, 0};
                const int pt = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf)) + 1;
                cmp_len = (ratio == 2) ? (pt >> 1) : pt;
            }
            const int clen = is_prefill ? ((ratio == 2) ? ((start_pos + t + 1) >> 1) : (start_pos + t + 1)) : cmp_len;
            int N_eff = clen;
            if (clen > 0 && is_pruned != 0) {
                int5 cc = {0, t, 0, 0, 0};
                const int nb = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
                N_eff = (nb > 0) ? (((nb - 1) << 3) + (((clen - 1) & 7) + 1)) : 0;
            }
            cached_N_eff = N_eff;
            cached_filt = 0;
            cached_trun = -1.0e30f;
            if (N_eff > 0) {
                if (can_fuse && (N_eff - (k_base & ~65535)) > 512) {
                    int5 trc = {21, t, 0, 0, 0};
                    const float tr = s_f32_ld_g((__global__ float*)gen_addr(trc, cand_cnt));
                    if (tr > -0.5e30f) {
                        cached_trun = tr;
                        cached_filt = 1;
                    }
                }
#pragma loop_unroll(4)
                for (int hp = 0; hp < 16; ++hp) {
                    int5 wc0 = {(hp << 1) + 0, t, 0, 0, 0};
                    int5 wc1 = {(hp << 1) + 1, t, 0, 0, 0};
                    // Compensate exact bias_a(+4) + bias_b(+4) = +8 (1/256) scaling with 0 precision loss!
                    const float f0 = s_f32_ld_g((__global__ float*)gen_addr(wc0, iw_eff)) * 256.0f;
                    const float f1 = s_f32_ld_g((__global__ float*)gen_addr(wc1, iw_eff)) * 256.0f;
                    iw_pack[hp] = f32_to_bf16_bits(f0) | (f32_to_bf16_bits(f1) << 16);
                }
            }
        }

        const int N_eff = cached_N_eff;
        const int k_off_t = is_8k ? ((ck == 0) ? 0 : ((ck == 1) ? 22 : 43))
                                  : (is_4k ? ((ck == 0) ? 0 : ((ck == 1) ? 11 : 22)) : ck);
        const int n_k = is_8k ? ((ck == 0) ? 22 : 21)
                              : (is_4k ? ((ck == 2) ? 10 : 11) : 1);
        const int dv_chunk = k_off_t << 7;
        const int j_chunk = eff_k_base + dv_chunk;
        if (j_chunk < N_eff) {
            const int j_loc_chunk = wrap_64k ? (j_chunk & 65535) : j_chunk;
            const int do_filt = cached_filt;
            const int tile8k = (eff_k_base & 65535) >> 13;
            const int ci = tile8k * 3 + ck;
            const float tr_s = cached_trun;
            int64 tc_acc = (int64)0;
            int64 run_cnt = (int64)0;
            uint64 p0_0 = (uint64)0u, p0_1 = (uint64)0u;
            int5 sqz_sc = {j_loc_chunk, t, 0, 0, 0};
            int5 sqz_id = {ci << 10, t, 0, 0, 0};

            // Cache one 256-key load across adjacent even/odd 128-key logical k indices (exact 256B aligned dv256).
            int loaded_dv256 = -1;
            float64 c0 = (float64)0.0f, c1 = (float64)0.0f, c2 = (float64)0.0f, c3 = (float64)0.0f;

#pragma loop_unroll(1)
            for (int k = 0; k < n_k; ++k) {
                const int j0 = j_chunk + (k << 7);
                if (j0 >= N_eff) break;
                const int dv = dv_chunk + (k << 7);
                const int dv256 = dv & ~255;
                if (dv256 != loaded_dv256) {
                    const g2m_f64_x4_t r256 = reduce_32h_h8_256(dots_h8, dv256, wt);
                    c0 = r256.v0; c1 = r256.v1; c2 = r256.v2; c3 = r256.v3;
                    loaded_dv256 = dv256;
                }
                const int is_hi_half = (dv & 128) != 0;
                const float64 r_lo = is_hi_half ? c2 : c0;
                const float64 r_hi = is_hi_half ? c3 : c1;
                const int j_loc = j_loc_chunk + (k << 7);
                int5 ksc = {j_loc & 65535, 0, 0, 0, 0};
                const float64 ks_lo = v_f32_ld_tnsr_b(ksc, k_scale, SW_L0CS);
                ksc[0] = (j_loc + 64) & 65535;
                const float64 ks_hi = v_f32_ld_tnsr_b(ksc, k_scale, SW_L0CS);
                const float64 v_lo_s = r_lo * ks_lo;
                const float64 v_hi_s = r_hi * ks_hi;
                const bool64 val_lo = v_i32_cmp_less_b(lane_id + j0,        N_eff);
                const bool64 val_hi = v_i32_cmp_less_b(lane_id + (j0 + 64), N_eff);

                if (do_filt == 0) {
                    const float64 s_lo = v_f32_mov_vb(v_lo_s, 0, (float64)(-1.0e30f), val_lo, 0);
                    const float64 s_hi = v_f32_mov_vb(v_hi_s, 0, (float64)(-1.0e30f), val_hi, 0);
                    int5 sc = {j_loc, t, 0, 0, 0};
                    v_f32_st_tnsr(sc, scores, s_lo);
                    sc[0] = j_loc + 64;
                    v_f32_st_tnsr(sc, scores, s_hi);
                } else {
                    if ((k & 3) == 0 && k >= 4 && k <= 16) {
                        run_cnt = g2m_sum64_i32(tc_acc);
                    }
                    const bool64 safe_idx = v_i32_cmp_leq_b(run_cnt, (int64)512);
                    const bool64 gt0 = val_lo & v_f32_cmp_geq_b(v_lo_s, tr_s);
                    const bool64 gt1 = val_hi & v_f32_cmp_geq_b(v_hi_s, tr_s);
                    const bool64 gid0 = gt0 & safe_idx;
                    const bool64 gid1 = gt1 & safe_idx;
                    const float64 id0 = as_float64(lane_id + j_loc);
                    const float64 id1 = as_float64(lane_id + (j_loc + 64));
                    emit_sqz_pair(wi, sqz_sc, scores, sqz_id, cand_bmax,
                                  v_lo_s, v_hi_s, id0, id1, gt0, gt1, gid0, gid1);
                    tc_acc = v_i32_add_vb(tc_acc, 1, 0, tc_acc, gt0, 0);
                    tc_acc = v_i32_add_vb(tc_acc, 1, 0, tc_acc, gt1, 0);
                    const int k_sub = k & 15;
                    if (k < 16) {
                        p0_0 = v_u32_or_vb(p0_0, 1u << k_sub,        0, p0_0, gt0, 0);
                        p0_0 = v_u32_or_vb(p0_0, 1u << (16 + k_sub), 0, p0_0, gt1, 0);
                    } else {
                        p0_1 = v_u32_or_vb(p0_1, 1u << k_sub,        0, p0_1, gt0, 0);
                        p0_1 = v_u32_or_vb(p0_1, 1u << (16 + k_sub), 0, p0_1, gt1, 0);
                    }
                }
            }
            if (do_filt != 0) {
                run_cnt = g2m_sum64_i32(tc_acc);
                int5 bmc = {ci << 7, t, 0, 0, 0};
                v_f32_st_tnsr(bmc, bm_buf, as_float64(p0_0));
                bmc[0] = (ci << 7) + 64;
                v_f32_st_tnsr(bmc, bm_buf, as_float64(p0_1));
                int5 bxc = {24576 + ci, t, 0, 0, 0};
                v_f32_st_tnsr_partial(bxc, cand_bmax, as_float64(run_cnt), 0, 0);
            }
        }

        if (++ck == n_chunks) {
            ck = 0;
            ++wt;
        }
    }
}
