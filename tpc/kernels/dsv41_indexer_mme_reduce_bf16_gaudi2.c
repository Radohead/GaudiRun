// DSV4.1f Direct MME Indexer 128-Wide BF16->F32 ReLU*iw Head Reduction + W2b V1-3 24-Chunk Zero-Imbalance Dual-SQZ Filter.
// Splits each 8192-key tile into 3 chunks (22+21+21 x 128-key tiles = 2816+2688+2688 keys; 24 chunks per 64K segment).
// With TW=32 -> red_grid = 3 * 32 = 96 = 4.000 workitems/TPC across 24 TPCs (0.0% load imbalance!), using all 8
// dedicated reset-once Gaudi2 hardware SQZ counters (2*wi for F32 scores, 2*wi+1 for i32 j_loc; 0 in-loop resets!):
//   - scores[sc_base(ci)..+cnt-1, t]: squeezed F32 scores (exact partition of [0..65535], 0 overflow ever!)
//   - cand_bmax[ci*1024..+cnt-1, t]:  squeezed local j_loc (VRF-guarded <=512 before 512-key quads -> <=1024, complete for cnt_ci<=512!)
//   - bm_buf[ci*128..+127, t]:        raw p0_a/p0_b bitmask (hp=0: k=0..15, hp=1: k=16..n_k-1; only read when cnt_ci > 512!)
//   - cand_bmax[24576+ci, t]:         chunk_cnt[ci] (ci=0..23)
// W2b V1-3a: Deduplicated single-copy SQZ path (I-cache resident ~19 KiB vs 34.8 KiB), packed iw_pack[16] (halves SLM ld_l),
// 8-head ping-pong software-pipelined h=0..31 reduction (exact 4-acc bit-exact order, hits 11.1 us MME floor on do_filt=0!),
// flattened single k-loop, counter-interleaved st_tnsr_sqz. Zero VLM spills (0, 0), 100% table-free, 100% bit-exact!
//
// Tensors (TPC dim 0 fastest):
//   0: dots_bf16 bf16 [TILE_N, 32, TW]      (SRAM output of Direct MME iq_wave @ ik_tile^T in BF16; TILE_N=8192 or 4096)
//   1: iw        f32  [32, T_full]          (HBM)
//   2: pos_buf   i32  [1 or T_full]         (HBM)
//   3: cand_cnt  i32  [64, T_full]          (HBM; [0]=nb if is_pruned, [21]=T_run f32 if fuse_mode==1)
//   4: scores    f32  [max_cmp_pad, T_full] (HBM; full scores when fuse==0; squeezed scores[sc_base(ci)..+cnt-1] when fuse==1)
//   5: bm_buf    f32  [12288, T_full]       (HBM; [ci*128..ci*128+127]=raw p0_a/p0_b mask when fuse==1)
//   6: cand_bmax f32  [bmax_stride, T_full] (HBM; [ci*1024..+cnt-1]=squeezed j_loc, [24576+ci]=chunk_cnt when fuse==1)
// Index space: [3 * TW] (when TILE_N==8192 or 4096) or [(TILE_N / 128) * TW].
// Params: t_base, k_base, ratio_flags (bits[0..7]=ratio 2/1, bits[8..15]=fuse_mode 0/1), is_prefill (0/1), is_pruned (0/1/2).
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

// Software-pipelined 32-head BF16 ReLU*iw reduction (8-head ping-pong: 0 register copies, exact 4-acc order).
static inline float64_pair_t reduce_32h_nat(tensor dots_bf16, int dv, int wt) {
    float128 a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0};
    const bfloat128 z_bf = (bfloat128)0;
    int5 dc0 = {dv, 0, wt, 0, 0};
    int5 dc1 = {dv, 1, wt, 0, 0};
    int5 dc2 = {dv, 2, wt, 0, 0};
    int5 dc3 = {dv, 3, wt, 0, 0};
    bfloat128 r0 = v_bf16_ld_tnsr_b(dc0, dots_bf16, SW_L0CS);
    bfloat128 r1 = v_bf16_ld_tnsr_b(dc1, dots_bf16, SW_L0CS);
    bfloat128 r2 = v_bf16_ld_tnsr_b(dc2, dots_bf16, SW_L0CS);
    bfloat128 r3 = v_bf16_ld_tnsr_b(dc3, dots_bf16, SW_L0CS);
    unsigned int wp0 = iw_pack[0];
    unsigned int wp1 = iw_pack[1];
#pragma loop_unroll(1)
    for (int h = 4; h < 28; h += 8) {
        dc0[1] = h + 0; dc1[1] = h + 1; dc2[1] = h + 2; dc3[1] = h + 3;
        const bfloat128 n0 = v_bf16_ld_tnsr_b(dc0, dots_bf16, SW_L0CS);
        const bfloat128 b0 = v_bf16_max_b(r0, z_bf);
        const bfloat128 n1 = v_bf16_ld_tnsr_b(dc1, dots_bf16, SW_L0CS);
        const bfloat128 b1 = v_bf16_max_b(r1, z_bf);
        const bfloat128 n2 = v_bf16_ld_tnsr_b(dc2, dots_bf16, SW_L0CS);
        const bfloat128 b2 = v_bf16_max_b(r2, z_bf);
        const bfloat128 n3 = v_bf16_ld_tnsr_b(dc3, dots_bf16, SW_L0CS);
        const bfloat128 b3 = v_bf16_max_b(r3, z_bf);
        const unsigned int np0 = iw_pack[(h >> 1) + 0];
        const unsigned int np1 = iw_pack[(h >> 1) + 1];
        a0 = v_bf16_mac_acc32_b(b0, (bfloat128)u32_to_bf16(wp0 & 0xffffu), a0, 0);
        a1 = v_bf16_mac_acc32_b(b1, (bfloat128)u32_to_bf16(wp0 >> 16),     a1, 0);
        a2 = v_bf16_mac_acc32_b(b2, (bfloat128)u32_to_bf16(wp1 & 0xffffu), a2, 0);
        a3 = v_bf16_mac_acc32_b(b3, (bfloat128)u32_to_bf16(wp1 >> 16),     a3, 0);

        dc0[1] = h + 4; dc1[1] = h + 5; dc2[1] = h + 6; dc3[1] = h + 7;
        r0 = v_bf16_ld_tnsr_b(dc0, dots_bf16, SW_L0CS);
        const bfloat128 c0 = v_bf16_max_b(n0, z_bf);
        r1 = v_bf16_ld_tnsr_b(dc1, dots_bf16, SW_L0CS);
        const bfloat128 c1 = v_bf16_max_b(n1, z_bf);
        r2 = v_bf16_ld_tnsr_b(dc2, dots_bf16, SW_L0CS);
        const bfloat128 c2 = v_bf16_max_b(n2, z_bf);
        r3 = v_bf16_ld_tnsr_b(dc3, dots_bf16, SW_L0CS);
        const bfloat128 c3 = v_bf16_max_b(n3, z_bf);
        wp0 = iw_pack[(h >> 1) + 2];
        wp1 = iw_pack[(h >> 1) + 3];
        a0 = v_bf16_mac_acc32_b(c0, (bfloat128)u32_to_bf16(np0 & 0xffffu), a0, 0);
        a1 = v_bf16_mac_acc32_b(c1, (bfloat128)u32_to_bf16(np0 >> 16),     a1, 0);
        a2 = v_bf16_mac_acc32_b(c2, (bfloat128)u32_to_bf16(np1 & 0xffffu), a2, 0);
        a3 = v_bf16_mac_acc32_b(c3, (bfloat128)u32_to_bf16(np1 >> 16),     a3, 0);
    }
    dc0[1] = 28; dc1[1] = 29; dc2[1] = 30; dc3[1] = 31;
    const bfloat128 n0 = v_bf16_ld_tnsr_b(dc0, dots_bf16, SW_L0CS);
    const bfloat128 b0 = v_bf16_max_b(r0, z_bf);
    const bfloat128 n1 = v_bf16_ld_tnsr_b(dc1, dots_bf16, SW_L0CS);
    const bfloat128 b1 = v_bf16_max_b(r1, z_bf);
    const bfloat128 n2 = v_bf16_ld_tnsr_b(dc2, dots_bf16, SW_L0CS);
    const bfloat128 b2 = v_bf16_max_b(r2, z_bf);
    const bfloat128 n3 = v_bf16_ld_tnsr_b(dc3, dots_bf16, SW_L0CS);
    const bfloat128 b3 = v_bf16_max_b(r3, z_bf);
    const unsigned int np0 = iw_pack[14];
    const unsigned int np1 = iw_pack[15];
    a0 = v_bf16_mac_acc32_b(b0, (bfloat128)u32_to_bf16(wp0 & 0xffffu), a0, 0);
    a1 = v_bf16_mac_acc32_b(b1, (bfloat128)u32_to_bf16(wp0 >> 16),     a1, 0);
    a2 = v_bf16_mac_acc32_b(b2, (bfloat128)u32_to_bf16(wp1 & 0xffffu), a2, 0);
    a3 = v_bf16_mac_acc32_b(b3, (bfloat128)u32_to_bf16(wp1 >> 16),     a3, 0);
    a0 = v_bf16_mac_acc32_b(v_bf16_max_b(n0, z_bf), (bfloat128)u32_to_bf16(np0 & 0xffffu), a0, 0);
    a1 = v_bf16_mac_acc32_b(v_bf16_max_b(n1, z_bf), (bfloat128)u32_to_bf16(np0 >> 16),     a1, 0);
    a2 = v_bf16_mac_acc32_b(v_bf16_max_b(n2, z_bf), (bfloat128)u32_to_bf16(np1 & 0xffffu), a2, 0);
    a3 = v_bf16_mac_acc32_b(v_bf16_max_b(n3, z_bf), (bfloat128)u32_to_bf16(np1 >> 16),     a3, 0);
    const float64 acc_e = (a0.v1 + a1.v1) + (a2.v1 + a3.v1);
    const float64 acc_o = (a0.v2 + a1.v2) + (a2.v2 + a3.v2);
    return g2m_eo_to_nat(acc_e, acc_o);
}

void main(tensor dots_bf16, tensor iw, tensor pos_buf, tensor cand_cnt, tensor scores,
          tensor bm_buf, tensor cand_bmax,
          int t_base, int k_base, int ratio_flags, int is_prefill, int is_pruned)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int tile_n = get_dim_size(dots_bf16, 0);
    const int is_8k = (tile_n == 8192);
    const int is_4k = (tile_n == 4096);
    const int n_chunks = (is_8k || is_4k) ? 3 : (tile_n >> 7);
    const int T_full = get_dim_size(iw, 1);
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

    // Gaudi2 hardware rule: reset each SQZ counter ONCE at kernel entry (never mid-loop while stores are in flight!).
    // With TW=32 & n_chunks=3 -> red_grid=96 -> EXACTLY 4 workitems/TPC -> wi=0..3 gets dedicated (2*wi, 2*wi+1).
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
                    const unsigned int b0 = f32_to_bf16_bits(s_f32_ld_g((__global__ float*)gen_addr(wc0, iw)));
                    const unsigned int b1 = f32_to_bf16_bits(s_f32_ld_g((__global__ float*)gen_addr(wc1, iw)));
                    iw_pack[hp] = b0 | (b1 << 16);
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

            if (do_filt == 0) {
#pragma loop_unroll(1)
                for (int k = 0; k < n_k; ++k) {
                    const int j0 = j_chunk + (k << 7);
                    if (j0 >= N_eff) break;
                    const int dv = dv_chunk + (k << 7);
                    const float64_pair_t nat = reduce_32h_nat(dots_bf16, dv, wt);
                    const bool64 v_lo = v_i32_cmp_less_b(lane_id + j0,        N_eff);
                    const bool64 v_hi = v_i32_cmp_less_b(lane_id + (j0 + 64), N_eff);
                    const float64 s_lo = v_f32_mov_vb(nat.v1, 0, (float64)(-1.0e30f), v_lo, 0);
                    const float64 s_hi = v_f32_mov_vb(nat.v2, 0, (float64)(-1.0e30f), v_hi, 0);
                    const int j_loc = j_loc_chunk + (k << 7);
                    int5 sc = {j_loc, t, 0, 0, 0};
                    v_f32_st_tnsr(sc, scores, s_lo);
                    sc[0] = j_loc + 64;
                    v_f32_st_tnsr(sc, scores, s_hi);
                }
            } else {
                const int tile8k = (eff_k_base & 65535) >> 13;
                const int ci = tile8k * 3 + ck;  // 0..23 within 64K segment!
                const float tr_s = cached_trun;
                int64 tc_acc = (int64)0;
                int64 run_cnt = (int64)0;
                int5 sqz_sc = {j_loc_chunk, t, 0, 0, 0};
                int5 sqz_id = {ci << 10, t, 0, 0, 0};  // ci * 1024

#pragma loop_unroll(1)
                for (int hp = 0; hp < 2; ++hp) {
                    uint64 p0_cur = (uint64)0u;
                    const int n_kp = (hp == 0) ? 4 : 2;
#pragma loop_unroll(1)
                    for (int kp_h = 0; kp_h < n_kp; ++kp_h) {
                        const bool64 safe_idx = v_i32_cmp_leq_b(run_cnt, (int64)512);
#pragma loop_unroll(1)
                        for (int sub = 0; sub < 4; ++sub) {
                            const int k_sub = (kp_h << 2) + sub;
                            const int k = (hp << 4) + k_sub;
                            if (k >= n_k) break;
                            const int j0 = j_chunk + (k << 7);
                            if (j0 >= N_eff) break;
                            const int dv = dv_chunk + (k << 7);
                            const float64_pair_t nat = reduce_32h_nat(dots_bf16, dv, wt);
                            const bool64 v_lo = v_i32_cmp_less_b(lane_id + j0,        N_eff);
                            const bool64 v_hi = v_i32_cmp_less_b(lane_id + (j0 + 64), N_eff);
                            const bool64 gt0 = v_lo & v_f32_cmp_geq_b(nat.v1, tr_s);
                            const bool64 gt1 = v_hi & v_f32_cmp_geq_b(nat.v2, tr_s);
                            const bool64 gid0 = gt0 & safe_idx;
                            const bool64 gid1 = gt1 & safe_idx;
                            const int j_loc = j_loc_chunk + (k << 7);
                            const float64 id0 = as_float64(lane_id + j_loc);
                            const float64 id1 = as_float64(lane_id + (j_loc + 64));
                            if (wi == 0) {
                                v_f32_st_tnsr_sqz(sqz_sc, scores,    0, nat.v1, 0, from_bool64(gt0),  0);
                                v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 1, id0,    0, from_bool64(gid0), 0);
                                v_f32_st_tnsr_sqz(sqz_sc, scores,    0, nat.v2, 0, from_bool64(gt1),  0);
                                v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 1, id1,    0, from_bool64(gid1), 0);
                            } else if (wi == 1) {
                                v_f32_st_tnsr_sqz(sqz_sc, scores,    2, nat.v1, 0, from_bool64(gt0),  0);
                                v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 3, id0,    0, from_bool64(gid0), 0);
                                v_f32_st_tnsr_sqz(sqz_sc, scores,    2, nat.v2, 0, from_bool64(gt1),  0);
                                v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 3, id1,    0, from_bool64(gid1), 0);
                            } else if (wi == 2) {
                                v_f32_st_tnsr_sqz(sqz_sc, scores,    4, nat.v1, 0, from_bool64(gt0),  0);
                                v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 5, id0,    0, from_bool64(gid0), 0);
                                v_f32_st_tnsr_sqz(sqz_sc, scores,    4, nat.v2, 0, from_bool64(gt1),  0);
                                v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 5, id1,    0, from_bool64(gid1), 0);
                            } else {
                                v_f32_st_tnsr_sqz(sqz_sc, scores,    6, nat.v1, 0, from_bool64(gt0),  0);
                                v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 7, id0,    0, from_bool64(gid0), 0);
                                v_f32_st_tnsr_sqz(sqz_sc, scores,    6, nat.v2, 0, from_bool64(gt1),  0);
                                v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 7, id1,    0, from_bool64(gid1), 0);
                            }
                            tc_acc = v_i32_add_vb(tc_acc, 1, 0, tc_acc, gt0, 0);
                            tc_acc = v_i32_add_vb(tc_acc, 1, 0, tc_acc, gt1, 0);
                            p0_cur = v_u32_or_vb(p0_cur, 1u << k_sub,        0, p0_cur, gt0, 0);
                            p0_cur = v_u32_or_vb(p0_cur, 1u << (16 + k_sub), 0, p0_cur, gt1, 0);
                        }
                        if (hp != 0 || kp_h != 0) run_cnt = g2m_sum64_i32(tc_acc);
                    }
                    int5 bmc = {(ci << 7) + (hp << 6), t, 0, 0, 0};
                    v_f32_st_tnsr(bmc, bm_buf, as_float64(p0_cur));
                }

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
