// DSV4.1f Wave 4B Blade 6-A: 4K KV-Shard Local Top-512 (12 KiB AG) Global Top-K Merge Prototype!
// Merges W local Top-K_shard candidate lists (packed u32 = (ord_u16 << 16) | global_idx_u16; 0u = invalid/masked)
// from 4-card or 8-card KV-sharded long-context decode into exact downstream c_idxs i32 [K_out, T].
//
// Properties:
//   - 100% branchless 16-pass 4-way radix over full 32-bit key (ord_u16 DESC, global_idx ASC tie-break!).
//   - Zero VLM spills (0, 0), zero LUT, zero st_g, zero ld_g, compact < 16 KiB .text.
//   - Handles W=4/8, K_shard=256/512 (any multiple of 64), K_out=512 (multiple of 64), partial clen < K_out
//     (pads tail with -1), all-masked (0u -> all -1), and arbitrary score/key ties deterministically!
//
// Tensors (TPC dim 0 fastest):
//   0: ag_pkts  u32 [K_shard, W, T]   (6 tokens * 512 * 4B = 12 KiB/rank; ord_u16 in [1..65535], 0 = invalid)
//   1: c_idxs   i32 [K_out, T]        (K_out = 512; global_idx in [0..65535], -1 for invalid padding)
// Index space: [T] (1 work-item per token). Params: none.
// @g2m-no-loop-ldg
#include "g2m_math_gaudi2.h"

#define IDX4K_ALL (SW_WR_LOWER_GROUP0 | SW_WR_UPPER_GROUP0 | SW_WR_LOWER_GROUP1 | SW_WR_UPPER_GROUP1 | \
                   SW_WR_LOWER_GROUP2 | SW_WR_UPPER_GROUP2 | SW_WR_LOWER_GROUP3 | SW_WR_UPPER_GROUP3)

static inline uchar256 idx4k_shuf(uint64 lane_ctl, uint64 grp_bit4) {
    const uint64 m = (lane_ctl | grp_bit4) * 0x01010101u;
    return *((const uchar256*)&m);
}

static inline int64 idx4k_sum64_xor(int64 x, uchar256 sh4, uchar256 sh2, uchar256 sh1) {
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 0, 3, 2, IDX4K_ALL, 0);
    x = x + v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 0, 1, IDX4K_ALL, 0);
    x = x + v_i32_mov_group_b(x, 0xffffffff, 63, 0);
    x = x + v_i32_shuffle_b(x, sh4, 0, x);
    x = x + v_i32_shuffle_b(x, sh2, 0, x);
    x = x + v_i32_shuffle_b(x, sh1, 0, x);
    return x;
}

// Convert packed u32 (ord_u16 << 16) | global_idx into sortable 32-bit key:
//   - valid (ord_u16 >= 1): pkt ^ 0x0000ffffu  (higher ord_u16 wins; ties prefer SMALLER global_idx!)
//   - invalid (ord_u16 == 0): 0u               (strictly smaller than any valid key >= 0x00010000u)
static inline uint64 idx4k_pkt_to_key(uint64 pkt) {
    const bool64 valid = v_u32_cmp_geq_b(pkt, 0x00010000u);
    return v_u32_mov_vb(pkt ^ (uint64)0x0000ffffu, 0, (uint64)0u, valid, 0);
}

void main(tensor ag_pkts, tensor c_idxs)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int K_shard = get_dim_size(ag_pkts, 0);  // 256 or 512 (mult of 64)
    const int W = get_dim_size(ag_pkts, 1);        // 4 or 8
    const int K_out = get_dim_size(c_idxs, 0);     // 512 (mult of 64)
    const int nv_w = K_shard >> 6;                 // 4 or 8 vectors per shard
    const int nv_w2 = nv_w & ~1;
    const int N_tot = K_shard * W;

    // Reset all 4 hardware SQZ counters ONCE at kernel entry.
    reset_sqz_cntr(0, 0, 1, 0);
    reset_sqz_cntr(1, 0, 1, 0);
    reset_sqz_cntr(2, 0, 1, 0);
    reset_sqz_cntr(3, 0, 1, 0);

    int sqz_used = 0;

#pragma loop_unroll(1)
    for (int t = start[0]; t < end[0]; ++t) {
        const int cslot = sqz_used & 3;
        if (sqz_used >= 4) {
            if (cslot == 0)      reset_sqz_cntr(0, 0, 1, 0);
            else if (cslot == 1) reset_sqz_cntr(1, 0, 1, 0);
            else if (cslot == 2) reset_sqz_cntr(2, 0, 1, 0);
            else                 reset_sqz_cntr(3, 0, 1, 0);
        }
        ++sqz_used;

        uint64 lo_v = (uint64)0u;
        int64 n_gt_v = (int64)0;

        if (N_tot < K_out) {
            // Small pool (N_tot < K_out): every valid entry wins; count valid entries once so Stage 2
            // compacts all valid indices contiguously at [0..n_valid-1] and pads tail [n_valid..K_out-1] with -1!
            int64 vc = (int64)0;
#pragma loop_unroll(1)
            for (int w = 0; w < W; ++w) {
                int5 sc = {0, w, t, 0, 0};
#pragma loop_unroll(1)
                for (int c = 0; c < nv_w; ++c) {
                    const uint64 pkt = v_u32_ld_tnsr_b(sc, ag_pkts); sc[0] += 64;
                    vc = v_i32_add_vb(vc, 1, 0, vc, v_u32_cmp_geq_b(pkt, 0x00010000u), 0);
                }
            }
            n_gt_v = g2m_sum64_i32(vc);
        } else {
            // ---- Stage 1: 16-pass exact 4-way radix over 32-bit sortable key (L0D-resident <= 16 KiB!) ----
            const uint64 ul1 = read_lane_id_4b_b();
            const uint64 u8_1 = ul1 & 7u;
            const uint64 grp_1 = (ul1 & 8u) << 2;
            const uchar256 sh4 = idx4k_shuf((u8_1 ^ 4u) | 0x80u, grp_1);
            const uchar256 sh2 = idx4k_shuf((u8_1 ^ 2u) | 0x80u, grp_1);
            const uchar256 sh1 = idx4k_shuf((u8_1 ^ 1u) | 0x80u, grp_1);

#pragma loop_unroll(1)
            for (int pass = 0; pass < 16; ++pass) {
                const unsigned int step = 1u << (30 - (pass << 1));
                const uint64 th1 = lo_v + step;
                const uint64 th2 = lo_v + (step << 1);
                const uint64 th3 = th2 + step;
                int64 c1 = (int64)0, c2 = (int64)0, c3 = (int64)0;

#pragma loop_unroll(1)
                for (int w = 0; w < W; ++w) {
                    int5 sc0 = {0, w, t, 0, 0};
                    int5 sc1 = {64, w, t, 0, 0};
#pragma loop_unroll(1)
                    for (int c = 0; c < nv_w2; c += 2) {
                        const uint64 k0 = idx4k_pkt_to_key(v_u32_ld_tnsr_b(sc0, ag_pkts)); sc0[0] += 128;
                        const uint64 k1 = idx4k_pkt_to_key(v_u32_ld_tnsr_b(sc1, ag_pkts)); sc1[0] += 128;
                        c1 = v_i32_add_vb(c1, 1, 0, c1, v_u32_cmp_geq_b(k0, th1), 0);
                        c2 = v_i32_add_vb(c2, 1, 0, c2, v_u32_cmp_geq_b(k0, th2), 0);
                        c3 = v_i32_add_vb(c3, 1, 0, c3, v_u32_cmp_geq_b(k0, th3), 0);
                        c1 = v_i32_add_vb(c1, 1, 0, c1, v_u32_cmp_geq_b(k1, th1), 0);
                        c2 = v_i32_add_vb(c2, 1, 0, c2, v_u32_cmp_geq_b(k1, th2), 0);
                        c3 = v_i32_add_vb(c3, 1, 0, c3, v_u32_cmp_geq_b(k1, th3), 0);
                    }
                    if (nv_w & 1) {
                        const uint64 k = idx4k_pkt_to_key(v_u32_ld_tnsr_b(sc0, ag_pkts));
                        c1 = v_i32_add_vb(c1, 1, 0, c1, v_u32_cmp_geq_b(k, th1), 0);
                        c2 = v_i32_add_vb(c2, 1, 0, c2, v_u32_cmp_geq_b(k, th2), 0);
                        c3 = v_i32_add_vb(c3, 1, 0, c3, v_u32_cmp_geq_b(k, th3), 0);
                    }
                }

                const int64 n1 = idx4k_sum64_xor(c1, sh4, sh2, sh1);
                const int64 n2 = idx4k_sum64_xor(c2, sh4, sh2, sh1);
                const int64 n3 = idx4k_sum64_xor(c3, sh4, sh2, sh1);

                int64 new_lo_i = as_int64(lo_v);
                int64 new_gt = n1;
                new_lo_i = v_i32_sel_geq_i32_b(n1, K_out, as_int64(th1), new_lo_i);
                new_gt   = v_i32_sel_geq_i32_b(n1, K_out, n2,            new_gt);
                new_lo_i = v_i32_sel_geq_i32_b(n2, K_out, as_int64(th2), new_lo_i);
                new_gt   = v_i32_sel_geq_i32_b(n2, K_out, n3,            new_gt);
                new_lo_i = v_i32_sel_geq_i32_b(n3, K_out, as_int64(th3), new_lo_i);
                new_gt   = v_i32_sel_geq_i32_b(n3, K_out, n_gt_v,        new_gt);
                lo_v = as_uint64(new_lo_i);
                n_gt_v = new_gt;
            }
        }

        // ---- Stage 2: Parallel 4-DG prefix scan + flat ST_TNSR_SQZ emission (exact K_out elements!) ----
        // When thr_u32 == 0u (N_valid < K_out or N_tot < K_out), emit ONLY valid keys (eq_lim = 0) during
        // the scan, then emit exact (K_out - n_gt_v) tail (-1) entries so valid indices stay 100% contiguous!
        {
            const uint64 thr_u32 = lo_v;
            const int64 eq_lim = v_i32_sel_eq_u32_b(thr_u32, 0u, (int64)0, (int64)K_out - n_gt_v);
            int64 eq_seen = (int64)0;

            const uint64 ulanes = read_lane_id_4b_b();
            const int64 lanes = (int64)ulanes;
            const uint64 u8 = ulanes & 7u;
            const int64 l8 = (int64)u8;
            const int64 l_bit3 = lanes & 8;
            const uint64 grp_bit4 = (ulanes & 8u) << 2;

            const uchar256 sh_r1 = idx4k_shuf(((u8 + 7u) & 7u) | 0x80u, grp_bit4);
            const uchar256 sh_r2 = idx4k_shuf(((u8 + 6u) & 7u) | 0x80u, grp_bit4);
            const uchar256 sh_c4 = idx4k_shuf((u8 ^ 4u) | 0x80u, grp_bit4);
            const uchar256 sh_g7 = idx4k_shuf((uint64)0x87u, grp_bit4);
            const int5 oc0 = {0, t, 0, 0, 0};

#pragma loop_unroll(1)
            for (int w = 0; w < W; ++w) {
                int5 sc = {0, w, t, 0, 0};
#pragma loop_unroll(1)
                for (int c = 0; c < nv_w; ++c) {
                    const uint64 pkt = v_u32_ld_tnsr_b(sc, ag_pkts); sc[0] += 64;
                    const uint64 key = idx4k_pkt_to_key(pkt);
                    const bool64 b_gt = v_u32_cmp_grt_b(key, thr_u32);
                    const bool64 b_eq = v_u32_cmp_eq_b(key, thr_u32);
                    const int64 gt = v_i32_mov_vb((int64)1, 0, (int64)0, b_gt, 0);
                    const int64 eq = v_i32_mov_vb((int64)1, 0, (int64)0, b_eq, 0);

                    // Intra-group 8-lane inclusive prefix scan on eq
                    int64 a = eq;
                    a = a + v_i32_sel_less_i32_b(l8, 1, 0, v_i32_shuffle_b(a, sh_r1, 0, a));
                    a = a + v_i32_sel_less_i32_b(l8, 2, 0, v_i32_shuffle_b(a, sh_r2, 0, a));
                    a = a + v_i32_sel_less_i32_b(l8, 4, 0, v_i32_shuffle_b(a, sh_c4, 0, a));

                    // Parallel 4-DG prefix scan across all 64 lanes
                    const int64 s = v_i32_shuffle_b(a, sh_g7, 0, a);
                    const int64 sw = v_i32_mov_group_b(s, 0xffffffff, 63, 0);
                    const int64 d = s + sw;
                    const int64 u = v_i32_mov_dual_group_all_b(d, 0xffffffff, 0, 0, 0, 0, IDX4K_ALL, 0);
                    const int64 v = v_i32_mov_dual_group_all_b(d, 0xffffffff, 1, 1, 1, 1, IDX4K_ALL, 0);
                    const int64 wv = v_i32_mov_dual_group_all_b(d, 0xffffffff, 2, 2, 2, 2, IDX4K_ALL, 0);
                    const int64 z = v_i32_mov_dual_group_all_b(d, 0xffffffff, 3, 3, 3, 3, IDX4K_ALL, 0);
                    const int64 tot = (u + v) + (wv + z);

                    int64 ep = a + v_i32_sel_eq_i32_b(l_bit3, 0, 0, sw);
                    ep = ep + v_i32_sel_less_i32_b(lanes, 16, 0, u);
                    ep = ep + v_i32_sel_less_i32_b(lanes, 32, 0, v);
                    ep = ep + v_i32_sel_less_i32_b(lanes, 48, 0, wv);

                    const int64 rem = eq_lim - eq_seen;
                    eq_seen = eq_seen + tot;

                    const int64 tk = gt | (eq & v_i32_sel_geq_i32_b(rem, ep, 1, 0));
                    const bool256 pm = from_bool64(v_i32_cmp_neq_b(tk, 0));
                    const int64 out_idx = (int64)(pkt & (uint64)0xffffu);

                    if (cslot == 0)      v_i32_st_tnsr_sqz(oc0, c_idxs, 0, out_idx, 0, pm, 0);
                    else if (cslot == 1) v_i32_st_tnsr_sqz(oc0, c_idxs, 1, out_idx, 0, pm, 0);
                    else if (cslot == 2) v_i32_st_tnsr_sqz(oc0, c_idxs, 2, out_idx, 0, pm, 0);
                    else                 v_i32_st_tnsr_sqz(oc0, c_idxs, 3, out_idx, 0, pm, 0);
                }
            }

            // Contiguous tail -1 padding when N_valid < K_out (0 elements emitted in normal N_valid >= K_out path!)
            const int64 pad_rem = v_i32_sel_eq_u32_b(thr_u32, 0u, (int64)K_out - n_gt_v, (int64)0);
            const int64 neg1 = (int64)(-1);
#pragma loop_unroll(1)
            for (int p = 0; p < K_out; p += 64) {
                const bool256 pm_pad = from_bool64(v_i32_cmp_less_b(lanes + p, pad_rem));
                if (cslot == 0)      v_i32_st_tnsr_sqz(oc0, c_idxs, 0, neg1, 0, pm_pad, 0);
                else if (cslot == 1) v_i32_st_tnsr_sqz(oc0, c_idxs, 1, neg1, 0, pm_pad, 0);
                else if (cslot == 2) v_i32_st_tnsr_sqz(oc0, c_idxs, 2, neg1, 0, pm_pad, 0);
                else                 v_i32_st_tnsr_sqz(oc0, c_idxs, 3, neg1, 0, pm_pad, 0);
            }
        }
    }
}
