// DSV4.1f Prefill 1-Token-Per-Workitem Indexer Top-K Phase 2 (100% Vector-Gather Streaming seg>0 Emit!).
// W2b V1-3b: 64-lane SIMD Butterfly Left-Pack + arbitrary-offset shift-append (COMPACT64_PAIR + APPEND_COMPACTED_OUTVLM)
// eliminates the 511-iter scalar bcast_lane64 bottleneck whenever rev_mode S emits >=1 winner (out_k % 64 != 0)!
// 100% hardware-coherent handoff from pf1, 0 same-kernel st_tnsr -> ld_g, 0 VLM spill regression, 100% bit-exact!
//
// Tensors (identical binding to pf0/pf1):
//   0: scores          f32 [isc_stride, T]   (read via 64-lane vector load for n_sw == -3/-1)
//   1: pos_buf         (unused)
//   2: cand_blocks     (unused)
//   3: cand_cnt        i32 [64, T]           ([21]=T_run f32, [22]=gt_tot, [23]=n_sw: 0=Zero-Survivor skip, -3=24-chunk mode6, -2=compact4k, -1=radix, >0=small S)
//   4: cand_bmax       f32 [bmax_stride, T]  (when n_sw == -3 & cnt_ci<=512: [ci*1024..+cnt-1]=local j_loc, [24576+ci]=chunk_cnt)
//   5: bm_buf          f32 [12288, T]        (n_sw==-3: p0[0..3071]/S_gt[3072..6143]/S_eq[6144..9215]/vnz[9216..9343]; n_sw==-2: [2048..10495])
//   6: meta_buf        i32 [64, T]           ([0..15]=R_gt, [16..31]=R_eq, [32..47]=S_gt/cnz/vnz/tnz, [48..63]=S_eq/cnz/vnz/tnz)
//   7: c_idxs          i32 [512, T]
//   8: stream_topk_val f32 [512, T]
//   9: stream_cand_val (unused)
// Index space: [T].
// Params: ratio, is_prefill, cand_mode (0x8000=no_zero_surv, bit 24 reserved for Wave 2A deferred_merge), topk (512), cand_topk_blocks, phase (2).
#include "g2m_math_gaudi2.h"

__local__ float64 out_vlm_f[8];  // 2,048 B VLM
__local__ int64   out_vlm_i[8];  // 2,048 B VLM (total VLM = 4 KiB << 80 KiB!)
__local__ unsigned int p0_slm[64]; // 256 B SLM (mode-6 n_sw==-3 >512 overflow chunk exact p0 fallback)

static inline int chunk24_sc_base(int ci) {
    const int t8 = (ci * 43) >> 7;  // exact floor(ci / 3) for ci in 0..23
    const int sb = ci - t8 * 3;
    return (t8 << 13) + ((sb == 0) ? 0 : ((sb == 1) ? 2816 : 5504));
}

static inline int g2m_popcnt32(unsigned int x) {
    x = x - ((x >> 1) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    x = (x + (x >> 4)) & 0x0f0f0f0fu;
    x = x + (x >> 8);
    x = x + (x >> 16);
    return (int)(x & 0x3fu);
}

// 0-multiply, 0-%D-register 64-lane intra-group rotation shuffle mask using 1-byte lane ID!
static inline uchar256 g2m_shuf8_rot_u8(uchar256 l1b, unsigned char add8) {
    return ((((l1b >> (unsigned char)2) + add8) & (unsigned char)7) | (l1b & (unsigned char)0x20) | (unsigned char)0x80);
}

static inline int64 pull_plus_16_raw(int64 x) {
    return v_i32_mov_dual_group_all_b(x, 0xffffffff, 1, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

static inline int64 pull_minus_16_raw(int64 x) {
    return v_i32_mov_dual_group_all_b(x, 0xffffffff, 0, 0, 1, 2, MkWrA(3, 3, 3, 3), 0);
}

static inline int64 pull_plus_8_raw(int64 x, int64 l16_i, int swap_g) {
    const int64 sw = v_i32_mov_group_b(x, 0xffffffff, swap_g, x);
    const int64 sw_n = v_i32_mov_dual_group_all_b(sw, 0xffffffff, 1, 2, 3, 3, MkWrA(3, 3, 3, 3), 0);
    return v_i32_sel_less_i32_b(l16_i, 8, sw, sw_n);
}

static inline int64 pull_minus_8_raw(int64 x, int64 l16_i, int swap_g) {
    const int64 sw = v_i32_mov_group_b(x, 0xffffffff, swap_g, x);
    const int64 sw_p = v_i32_mov_dual_group_all_b(sw, 0xffffffff, 0, 0, 1, 2, MkWrA(3, 3, 3, 3), 0);
    return v_i32_sel_geq_i32_b(l16_i, 8, sw, sw_p);
}

static inline int64 pull_plus_small_raw(int64 x, uchar256 sh_p, int64 l16_i, int64 l8_i, int swap_g, int lim8) {
    const int64 x8 = pull_plus_8_raw(x, l16_i, swap_g);
    const int64 a = v_i32_shuffle_b(x, sh_p, 0, x);
    const int64 b = v_i32_shuffle_b(x8, sh_p, 0, x8);
    return v_i32_sel_less_i32_b(l8_i, lim8, a, b);
}

static inline int64 pull_minus_small_raw(int64 x, uchar256 sh_m, int64 l16_i, int64 l8_i, int swap_g, int d) {
    const int64 x8 = pull_minus_8_raw(x, l16_i, swap_g);
    const int64 a = v_i32_shuffle_b(x, sh_m, 0, x);
    const int64 b = v_i32_shuffle_b(x8, sh_m, 0, x8);
    return v_i32_sel_geq_i32_b(l8_i, d, a, b);
}

static inline int64 shift_right_k64(int64 x, int k, int64 lane_id, uchar256 l1b, int64 l16_i, int64 l8_i, int swap_g) {
    if (k & 1)  x = v_i32_sel_geq_i32_b(lane_id, 1,  pull_minus_small_raw(x, g2m_shuf8_rot_u8(l1b, 7), l16_i, l8_i, swap_g, 1), 0);
    if (k & 2)  x = v_i32_sel_geq_i32_b(lane_id, 2,  pull_minus_small_raw(x, g2m_shuf8_rot_u8(l1b, 6), l16_i, l8_i, swap_g, 2), 0);
    if (k & 4)  x = v_i32_sel_geq_i32_b(lane_id, 4,  pull_minus_small_raw(x, g2m_shuf8_rot_u8(l1b, 4), l16_i, l8_i, swap_g, 4), 0);
    if (k & 8)  x = v_i32_sel_geq_i32_b(lane_id, 8,  pull_minus_8_raw(x, l16_i, swap_g), 0);
    if (k & 16) x = v_i32_sel_geq_i32_b(lane_id, 16, pull_minus_16_raw(x), 0);
    if (k & 32) x = v_i32_sel_geq_i32_b(lane_id, 32, v_i32_mov_dual_group_all_b(x, 0xffffffff, 0, 0, 0, 1, MkWrA(3, 3, 3, 3), 0), 0);
    return x;
}

static inline int64 shift_left_k64(int64 x, int k, int64 lane_id, uchar256 l1b, int64 l16_i, int64 l8_i, int swap_g) {
    if (k & 1)  x = v_i32_sel_less_i32_b(lane_id, 63, pull_plus_small_raw(x, g2m_shuf8_rot_u8(l1b, 1), l16_i, l8_i, swap_g, 7), 0);
    if (k & 2)  x = v_i32_sel_less_i32_b(lane_id, 62, pull_plus_small_raw(x, g2m_shuf8_rot_u8(l1b, 2), l16_i, l8_i, swap_g, 6), 0);
    if (k & 4)  x = v_i32_sel_less_i32_b(lane_id, 60, pull_plus_small_raw(x, g2m_shuf8_rot_u8(l1b, 4), l16_i, l8_i, swap_g, 4), 0);
    if (k & 8)  x = v_i32_sel_less_i32_b(lane_id, 56, pull_plus_8_raw(x, l16_i, swap_g), 0);
    if (k & 16) x = v_i32_sel_less_i32_b(lane_id, 48, pull_plus_16_raw(x), 0);
    if (k & 32) x = v_i32_sel_less_i32_b(lane_id, 32, v_i32_mov_dual_group_all_b(x, 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0), 0);
    return x;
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

static inline int64 bcast_lane64_i32(int64 v, int64 v_sw, int lane64) {
    return as_int64(bcast_lane64_f32(as_float64(v), as_float64(v_sw), lane64));
}

#define SELECT_TIES_MASK64(GT0, GT1, EQ0, EQ1, TIES, M0, M1) do { \
    unsigned int te0_ = 0u, te1_ = 0u; \
    if ((TIES) > 0 && ((EQ0) | (EQ1)) != 0u) { \
        if ((EQ0) != 0u) { \
            const int c0_ = g2m_popcnt32((EQ0)); \
            if ((TIES) >= c0_) { te0_ = (EQ0); (TIES) -= c0_; } \
            else { \
                unsigned int e_ = (EQ0); \
                while ((TIES) > 0 && e_ != 0u) { \
                    const unsigned int b_ = e_ & (0u - e_); \
                    te0_ |= b_; e_ ^= b_; --(TIES); \
                } \
            } \
        } \
        if ((TIES) > 0 && (EQ1) != 0u) { \
            const int c1_ = g2m_popcnt32((EQ1)); \
            if ((TIES) >= c1_) { te1_ = (EQ1); (TIES) -= c1_; } \
            else { \
                unsigned int e_ = (EQ1); \
                while ((TIES) > 0 && e_ != 0u) { \
                    const unsigned int b_ = e_ & (0u - e_); \
                    te1_ |= b_; e_ ^= b_; --(TIES); \
                } \
            } \
        } \
    } \
    (M0) = (GT0) | te0_; \
    (M1) = (GT1) | te1_; \
} while (0)

#define COMPACT64_PAIR(M0, M1, V_IO, I_IO) do { \
    if (!((M0) == 0xffffffffu && (M1) == 0xffffffffu)) { \
        const uint64 wm_ = v_u32_sel_less_i32_b(lane_id, 32, (uint64)(M0), (uint64)(M1)); \
        const bool64 act_ = v_u32_cmp_neq_b(wm_ & bit32_u, 0u); \
        int64 pz_ = v_i32_mov_vb((int64)0, 0, (int64)1, act_, 0); \
        pz_ += v_i32_sel_geq_i32_b(lane_id, 1,  pull_minus_small_raw(pz_, g2m_shuf8_rot_u8(l1b, 7), l16_i, l8_i, swap_g, 1), 0); \
        pz_ += v_i32_sel_geq_i32_b(lane_id, 2,  pull_minus_small_raw(pz_, g2m_shuf8_rot_u8(l1b, 6), l16_i, l8_i, swap_g, 2), 0); \
        pz_ += v_i32_sel_geq_i32_b(lane_id, 4,  pull_minus_small_raw(pz_, g2m_shuf8_rot_u8(l1b, 4), l16_i, l8_i, swap_g, 4), 0); \
        pz_ += v_i32_sel_geq_i32_b(lane_id, 8,  pull_minus_8_raw(pz_, l16_i, swap_g), 0); \
        pz_ += v_i32_sel_geq_i32_b(lane_id, 16, pull_minus_16_raw(pz_), 0); \
        pz_ += v_i32_sel_geq_i32_b(lane_id, 32, v_i32_mov_dual_group_all_b(pz_, 0xffffffff, 0, 0, 0, 1, MkWrA(3, 3, 3, 3), 0), 0); \
        int64 sh_ = v_i32_mov_vb(pz_, 0, (int64)0, act_, 0); \
        { \
            const uchar256 sp_ = g2m_shuf8_rot_u8(l1b, 1); \
            const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 63, pull_plus_small_raw(sh_, sp_, l16_i, l8_i, swap_g, 7), 0); \
            const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 1, 0); \
            sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 1, 0, sh_, 0), mv_, 0); \
            (V_IO) = v_f32_mov_vb(as_float64(pull_plus_small_raw(as_int64((V_IO)), sp_, l16_i, l8_i, swap_g, 7)), 0, (V_IO), mv_, 0); \
            (I_IO) = v_i32_mov_vb(pull_plus_small_raw((I_IO), sp_, l16_i, l8_i, swap_g, 7), 0, (I_IO), mv_, 0); \
        } \
        { \
            const uchar256 sp_ = g2m_shuf8_rot_u8(l1b, 2); \
            const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 62, pull_plus_small_raw(sh_, sp_, l16_i, l8_i, swap_g, 6), 0); \
            const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 2, 0); \
            sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 2, 0, sh_, 0), mv_, 0); \
            (V_IO) = v_f32_mov_vb(as_float64(pull_plus_small_raw(as_int64((V_IO)), sp_, l16_i, l8_i, swap_g, 6)), 0, (V_IO), mv_, 0); \
            (I_IO) = v_i32_mov_vb(pull_plus_small_raw((I_IO), sp_, l16_i, l8_i, swap_g, 6), 0, (I_IO), mv_, 0); \
        } \
        { \
            const uchar256 sp_ = g2m_shuf8_rot_u8(l1b, 4); \
            const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 60, pull_plus_small_raw(sh_, sp_, l16_i, l8_i, swap_g, 4), 0); \
            const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 4, 0); \
            sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 4, 0, sh_, 0), mv_, 0); \
            (V_IO) = v_f32_mov_vb(as_float64(pull_plus_small_raw(as_int64((V_IO)), sp_, l16_i, l8_i, swap_g, 4)), 0, (V_IO), mv_, 0); \
            (I_IO) = v_i32_mov_vb(pull_plus_small_raw((I_IO), sp_, l16_i, l8_i, swap_g, 4), 0, (I_IO), mv_, 0); \
        } \
        { \
            const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 56, pull_plus_8_raw(sh_, l16_i, swap_g), 0); \
            const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 8, 0); \
            sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 8, 0, sh_, 0), mv_, 0); \
            (V_IO) = v_f32_mov_vb(as_float64(pull_plus_8_raw(as_int64((V_IO)), l16_i, swap_g)), 0, (V_IO), mv_, 0); \
            (I_IO) = v_i32_mov_vb(pull_plus_8_raw((I_IO), l16_i, swap_g), 0, (I_IO), mv_, 0); \
        } \
        { \
            const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 48, pull_plus_16_raw(sh_), 0); \
            const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 16, 0); \
            sh_ = v_i32_mov_vb(sr_, 0, v_i32_sel_eq_i32_b(sh_ & 16, 0, sh_, 0), mv_, 0); \
            (V_IO) = v_f32_mov_vb(as_float64(pull_plus_16_raw(as_int64((V_IO)))), 0, (V_IO), mv_, 0); \
            (I_IO) = v_i32_mov_vb(pull_plus_16_raw((I_IO)), 0, (I_IO), mv_, 0); \
        } \
        { \
            const int64 sr_ = v_i32_sel_less_i32_b(lane_id, 32, v_i32_mov_dual_group_all_b(sh_, 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0), 0); \
            const bool64 mv_ = v_i32_cmp_neq_b(sr_ & 32, 0); \
            (V_IO) = v_f32_mov_vb(as_float64(v_i32_mov_dual_group_all_b(as_int64((V_IO)), 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0)), 0, (V_IO), mv_, 0); \
            (I_IO) = v_i32_mov_vb(v_i32_mov_dual_group_all_b((I_IO), 0xffffffff, 2, 3, 2, 3, MkWrA(3, 3, 3, 3), 0), 0, (I_IO), mv_, 0); \
        } \
    } \
} while (0)

#define APPEND_COMPACTED_OUTVLM(CV, CI, RAW_CNT, LIM, OUT_N, OB_V, OB_I) do { \
    int cnt_ = (RAW_CNT); \
    const int rem_lim_ = (LIM) - (OUT_N); \
    if (cnt_ > rem_lim_) cnt_ = rem_lim_; \
    if (cnt_ > 0) { \
        const int sl_ = (OUT_N) & 63; \
        const int rem_s_ = 64 - sl_; \
        const int tk1_ = (cnt_ < rem_s_) ? cnt_ : rem_s_; \
        const float64 rvs_ = (sl_ > 0) ? as_float64(shift_right_k64(as_int64((CV)), sl_, lane_id, l1b, l16_i, l8_i, swap_g)) : (CV); \
        const int64   ris_ = (sl_ > 0) ? shift_right_k64((CI), sl_, lane_id, l1b, l16_i, l8_i, swap_g) : (CI); \
        const bool64 m1_ = v_i32_cmp_geq_b(lane_id, sl_) & v_i32_cmp_less_b(lane_id, sl_ + tk1_); \
        (OB_V) = v_f32_mov_vb(rvs_, 0, (OB_V), m1_, 0); \
        (OB_I) = v_i32_mov_vb(ris_, 0, (OB_I), m1_, 0); \
        if (sl_ + tk1_ == 64) { \
            const int ovi_ = (OUT_N) >> 6; \
            out_vlm_f[ovi_] = (OB_V); \
            out_vlm_i[ovi_] = (OB_I); \
            const int sp_ = cnt_ - rem_s_; \
            if (sp_ > 0) { \
                const float64 lvs_ = as_float64(shift_left_k64(as_int64((CV)), rem_s_, lane_id, l1b, l16_i, l8_i, swap_g)); \
                const int64   lis_ = shift_left_k64((CI), rem_s_, lane_id, l1b, l16_i, l8_i, swap_g); \
                const bool64 m2_ = v_i32_cmp_less_b(lane_id, sp_); \
                (OB_V) = v_f32_mov_vb(lvs_, 0, (float64)(-1.0e30f), m2_, 0); \
                (OB_I) = v_i32_mov_vb(lis_, 0, (int64)(-1), m2_, 0); \
            } else { \
                (OB_V) = (float64)(-1.0e30f); \
                (OB_I) = (int64)(-1); \
            } \
        } \
        (OUT_N) += cnt_; \
    } \
} while (0)

// Emit selected lanes of (V_IN, I_IN) into out_vlm_f/i:
//   - cnt >= 4 (incl. cnt == 64 0-compaction fast shift!): SIMD COMPACT64_PAIR + APPEND_COMPACTED_OUTVLM
//   - 1 <= cnt <= 3: ultra-fast 1-3 iter scalar bcast_lane64 (beats butterfly on sparse vectors!)
#define EMIT_MASKED64_OUTVLM(V_IN, I_IN, M0, M1, LIM, OUT_N, OB_V, OB_I) do { \
    const int cnt64_ = g2m_popcnt32((M0)) + g2m_popcnt32((M1)); \
    if (cnt64_ >= 4) { \
        float64 cv_ = (V_IN); \
        int64   ci_ = (I_IN); \
        COMPACT64_PAIR((M0), (M1), cv_, ci_); \
        APPEND_COMPACTED_OUTVLM(cv_, ci_, cnt64_, (LIM), (OUT_N), (OB_V), (OB_I)); \
    } else if (cnt64_ > 0) { \
        const float64 vs_ = v_f32_mov_group_b((V_IN), 0xffffffff, swap_g, (V_IN)); \
        const int64   is_ = v_i32_mov_group_b((I_IN), 0xffffffff, swap_g, (I_IN)); \
        for (int hw_ = 0; hw_ < 2 && (OUT_N) < (LIM); ++hw_) { \
            unsigned int act_ = (hw_ == 0) ? (M0) : (M1); \
            const int loff_ = hw_ << 5; \
            while (act_ != 0u && (OUT_N) < (LIM)) { \
                const int b_ = s_u32_find_first(act_, SW_FIND_ONE | SW_LSB); \
                act_ &= (act_ - 1u); \
                const int l64_ = loff_ + b_; \
                const int sl_ = (OUT_N) & 63; \
                (OB_V) = v_f32_sel_eq_i32_b(lane_id, sl_, bcast_lane64_f32((V_IN), vs_, l64_), (OB_V)); \
                (OB_I) = v_i32_sel_eq_i32_b(lane_id, sl_, bcast_lane64_i32((I_IN), is_, l64_), (OB_I)); \
                ++(OUT_N); \
                if (((OUT_N) & 63) == 0) { \
                    const int ovi_ = ((OUT_N) >> 6) - 1; \
                    out_vlm_f[ovi_] = (OB_V); \
                    out_vlm_i[ovi_] = (OB_I); \
                    (OB_V) = (float64)(-1.0e30f); \
                    (OB_I) = (int64)(-1); \
                } \
            } \
        } \
    } \
} while (0)

void main(tensor scores, tensor pos_buf, tensor cand_blocks, tensor cand_cnt, tensor cand_bmax,
          tensor bm_buf, tensor meta_buf, tensor c_idxs, tensor stream_topk_val, tensor stream_cand_val,
          int ratio, int is_prefill, int cand_mode, int topk, int cand_topk_blocks, int phase)
{
    (void)pos_buf; (void)cand_blocks;
    (void)stream_cand_val; (void)ratio; (void)is_prefill; (void)cand_topk_blocks; (void)phase;

    const int stream_mode = ((cand_mode & 0x200) != 0);
    const int rev_mode = ((cand_mode & 0x800) != 0);
    const int rev_first = ((cand_mode & 0x1000) != 0);
    const int seg_idx = stream_mode ? ((cand_mode >> 16) & 0xff) : 0;
    const int k_seg = seg_idx << 16;
    const int is_first_seg = rev_mode ? rev_first : (seg_idx == 0);
    if (!stream_mode || is_first_seg) return;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_id = (int64)lanes_u;
    const uchar256 l1b = read_lane_id_1b_b();
    const int64 l16_i = lane_id & 15;
    const int64 l8_i = lane_id & 7;
    const uint64 bit32_u = ((uint64)1u) << (lanes_u & 31u);
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;

    for (int t = start[0]; t < end[0]; ++t) {
        int5 cc = {23, t, 0, 0, 0};
        const int n_sw = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
        if (n_sw == 0) continue;

        cc[0] = 22;
        const int gt_tot = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_cnt));
        int ties_k = (gt_tot < topk) ? (topk - gt_tot) : 0;

        int out_k = 0;
        float64 ov_f = (float64)(-1.0e30f);
        int64   ov_i = (int64)(-1);
        int5 mc = {0, t, 0, 0, 0};

        // Pass 0..1: emit smaller-index set FIRST (R then S if forward; S then R if reverse) -> 100% ascending order & tie-break!
        for (int pass = 0; pass < 2 && out_k < topk; ++pass) {
            const int do_s = rev_mode ? (pass == 0) : (pass == 1);
            if (!do_s) {
#pragma loop_unroll(1)
                for (int v = 0; v < 8 && out_k < topk; ++v) {
                    const int w0_i = v << 1;
                    mc[0] = w0_i;
                    const unsigned int gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    mc[0] = w0_i + 1;
                    const unsigned int gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    unsigned int eq_w0 = 0u, eq_w1 = 0u;
                    if (ties_k > 0) {
                        mc[0] = 16 + w0_i;
                        eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                        mc[0] = 16 + w0_i + 1;
                        eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    }
                    unsigned int m0 = 0u, m1 = 0u;
                    SELECT_TIES_MASK64(gt_w0, gt_w1, eq_w0, eq_w1, ties_k, m0, m1);
                    if ((m0 | m1) == 0u) continue;
                    int5 rc = {v << 6, t, 0, 0, 0};
                    const float64 rv = v_f32_ld_tnsr_b(rc, stream_topk_val, SW_L0CS);
                    const int64   ri = v_i32_ld_tnsr_b(rc, c_idxs, SW_L0CS);
                    EMIT_MASKED64_OUTVLM(rv, ri, m0, m1, topk, out_k, ov_f, ov_i);
                }
            } else if (n_sw == -3) {
                // Phase 1B.2 24-Chunk Zero-Imbalance Dual-SQZ bitmap-S emit (mode == 6):
                //   cnt_ci <= 512: direct squeezed scores[sc_base(ci)] + cand_bmax[ci*1024] (0 p0_slm!)
                //   cnt_ci >  512: 2 blocks (blk=0..1) + monotonic lazy p0_a/p0_b cursor from bm_buf[ci*128..+127]!
                mc[0] = 32;
                const unsigned int gt_cnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                unsigned int eq_cnz = 0u;
                if (ties_k > 0) {
                    mc[0] = 48;
                    eq_cnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                }
                unsigned int active_c = gt_cnz | eq_cnz;
                while (active_c != 0u && out_k < topk) {
                    const int ci = s_u32_find_first(active_c, SW_FIND_ONE | SW_LSB);
                    const unsigned int cbit = 1u << ci;
                    active_c ^= cbit;
                    const int c_has_gt = ((gt_cnz & cbit) != 0u);
                    const int c_has_eq = (ties_k > 0) && ((eq_cnz & cbit) != 0u);
                    if (!c_has_gt && !c_has_eq) continue;
                    int5 cc_c = {24576 + ci, t, 0, 0, 0};
                    const int cnt_ci = s_i32_ld_g((__global__ int*)gen_addr(cc_c, cand_bmax));
                    if (cnt_ci <= 0) continue;
                    const int sc_b = chunk24_sc_base(ci);
                    if (cnt_ci <= 512) {
                        unsigned int gt_vnz = 0u, eq_vnz = 0u;
                        if (c_has_gt) {
                            int5 vc = {9216 + (ci << 1), t, 0, 0, 0};
                            gt_vnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(vc, bm_buf));
                        }
                        if (c_has_eq && ties_k > 0) {
                            int5 vc = {9280 + (ci << 1), t, 0, 0, 0};
                            eq_vnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(vc, bm_buf));
                        }
                        unsigned int active_vecs = gt_vnz | eq_vnz;
                        const int id_b = ci << 10;  // ci * 1024
                        while (active_vecs != 0u && out_k < topk) {
                            const int v = s_u32_find_first(active_vecs, SW_FIND_ONE | SW_LSB);
                            const unsigned int vbit = 1u << v;
                            active_vecs ^= vbit;
                            const int has_gt = ((gt_vnz & vbit) != 0u);
                            const int has_eq = (ties_k > 0) && ((eq_vnz & vbit) != 0u);
                            if (!has_gt && !has_eq) continue;
                            const int w0_i = (ci << 7) + (v << 1);
                            unsigned int gt_w0 = 0u, gt_w1 = 0u;
                            if (has_gt) {
                                int5 gc = {3072 + w0_i, t, 0, 0, 0};
                                gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                gc[0] = 3072 + w0_i + 1;
                                gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            }
                            unsigned int eq_w0 = 0u, eq_w1 = 0u;
                            if (has_eq && ties_k > 0) {
                                int5 gc = {6144 + w0_i, t, 0, 0, 0};
                                eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                gc[0] = 6144 + w0_i + 1;
                                eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            }
                            unsigned int m0 = 0u, m1 = 0u;
                            SELECT_TIES_MASK64(gt_w0, gt_w1, eq_w0, eq_w1, ties_k, m0, m1);
                            if (ties_k == 0) { active_vecs &= gt_vnz; active_c &= gt_cnz; }
                            if ((m0 | m1) == 0u) continue;
                            int5 sc_v = {sc_b + (v << 6), t, 0, 0, 0};
                            const float64 sv = v_f32_ld_tnsr_b(sc_v, scores, SW_L0CS);
                            int5 id_v = {id_b + (v << 6), t, 0, 0, 0};
                            const int64   si = as_int64(v_f32_ld_tnsr_b(id_v, cand_bmax, SW_L0CS)) + k_seg;
                            EMIT_MASKED64_OUTVLM(sv, si, m0, m1, topk, out_k, ov_f, ov_i);
                        }
                    } else {
                        const int t8 = (ci * 43) >> 7;
                        const int sb = ci - t8 * 3;
                        const int n_k = (sb == 0) ? 22 : 21;
                        int loaded_half = -1;
                        unsigned int any_p0 = 0u;
                        int cur_k = 0, cur_h = 0, cur_l = 0, cur_pos = 0;
#pragma loop_unroll(1)
                        for (int blk = 0; blk < 2 && out_k < topk; ++blk) {
                            unsigned int gt_vnz = 0u, eq_vnz = 0u;
                            if (c_has_gt) {
                                int5 vc = {9216 + (ci << 1) + blk, t, 0, 0, 0};
                                gt_vnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(vc, bm_buf));
                            }
                            if (c_has_eq && ties_k > 0) {
                                int5 vc = {9280 + (ci << 1) + blk, t, 0, 0, 0};
                                eq_vnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(vc, bm_buf));
                            }
                            unsigned int active_vecs = gt_vnz | eq_vnz;
                            if (active_vecs == 0u) continue;
                            while (active_vecs != 0u && out_k < topk) {
                                const int b = s_u32_find_first(active_vecs, SW_FIND_ONE | SW_LSB);
                                const unsigned int vbit = 1u << b;
                                active_vecs ^= vbit;
                                const int has_gt = ((gt_vnz & vbit) != 0u);
                                const int has_eq = (ties_k > 0) && ((eq_vnz & vbit) != 0u);
                                if (!has_gt && !has_eq) continue;
                                const int v = (blk << 5) + b;
                                const int w0_i = (ci << 7) + (v << 1);
                                unsigned int gt_w0 = 0u, gt_w1 = 0u;
                                if (has_gt) {
                                    int5 gc = {3072 + w0_i, t, 0, 0, 0};
                                    gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                    gc[0] = 3072 + w0_i + 1;
                                    gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                }
                                unsigned int eq_w0 = 0u, eq_w1 = 0u;
                                if (has_eq && ties_k > 0) {
                                    int5 gc = {6144 + w0_i, t, 0, 0, 0};
                                    eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                    gc[0] = 6144 + w0_i + 1;
                                    eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                }
                                if (((gt_w0 | eq_w0) | (gt_w1 | eq_w1)) == 0u) continue;
                                int5 sc_v = {sc_b + (v << 6), t, 0, 0, 0};
                                const float64 sv = v_f32_ld_tnsr_b(sc_v, scores, SW_L0CS);
                                const float64 sv_sw = v_f32_mov_group_b(sv, 0xffffffff, swap_g, sv);
                                for (int hw = 0; hw < 2 && out_k < topk; ++hw) {
                                    const unsigned int gt_w = (hw == 0) ? gt_w0 : gt_w1;
                                    const unsigned int eq_w = (ties_k > 0) ? ((hw == 0) ? eq_w0 : eq_w1) : 0u;
                                    unsigned int active = gt_w | eq_w;
                                    if (active == 0u) continue;
                                    const int l_off = hw << 5;
                                    while (active != 0u && out_k < topk) {
                                        const int bit = s_u32_find_first(active, SW_FIND_ONE | SW_LSB);
                                        const unsigned int bm = 1u << bit;
                                        active ^= bm;
                                        if ((gt_w & bm) == 0u) {
                                            if (ties_k <= 0) { active &= gt_w; continue; }
                                            --ties_k;
                                            if (ties_k == 0) { active &= gt_w; active_vecs &= gt_vnz; active_c &= gt_cnz; }
                                        }
                                        const int lane64 = l_off + bit;
                                        const int target_pos = (v << 6) + lane64;
                                        int found_jloc = 0;
                                        int found = 0;
                                        while (!found && cur_k < n_k) {
                                            const int need_half = cur_k >> 4;
                                            if (need_half != loaded_half) {
                                                any_p0 = 0u;
                                                const int p0_base = (ci << 7) + (need_half << 6);
#pragma loop_unroll(1)
                                                for (int l = 0; l < 64; ++l) {
                                                    int5 pc0 = {p0_base + l, t, 0, 0, 0};
                                                    const unsigned int pw = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(pc0, bm_buf));
                                                    p0_slm[l] = pw;
                                                    any_p0 |= pw;
                                                }
                                                loaded_half = need_half;
                                                if (any_p0 == 0u) {
                                                    cur_k = (need_half + 1) << 4;
                                                    cur_h = 0;
                                                    cur_l = 0;
                                                    continue;
                                                }
                                            }
                                            const unsigned int bmask = 1u << ((cur_h << 4) + (cur_k & 15));
                                            if ((any_p0 & bmask) == 0u) {
                                                cur_l = 0;
                                                if (++cur_h == 2) { cur_h = 0; ++cur_k; }
                                                continue;
                                            }
                                            for (; cur_l < 64; ++cur_l) {
                                                if ((p0_slm[cur_l] & bmask) != 0u) {
                                                    if (cur_pos == target_pos) {
                                                        found_jloc = sc_b + (cur_k << 7) + (cur_h << 6) + cur_l;
                                                        ++cur_pos;
                                                        ++cur_l;
                                                        found = 1;
                                                        break;
                                                    }
                                                    ++cur_pos;
                                                }
                                            }
                                            if (!found) {
                                                cur_l = 0;
                                                if (++cur_h == 2) { cur_h = 0; ++cur_k; }
                                            }
                                        }
                                        const int sl = out_k & 63;
                                        ov_f = v_f32_sel_eq_i32_b(lane_id, sl, bcast_lane64_f32(sv, sv_sw, lane64), ov_f);
                                        ov_i = v_i32_sel_eq_i32_b(lane_id, sl, k_seg + found_jloc, ov_i);
                                        ++out_k;
                                        if ((out_k & 63) == 0) {
                                            const int oi_v = (out_k >> 6) - 1;
                                            out_vlm_f[oi_v] = ov_f;
                                            out_vlm_i[oi_v] = ov_i;
                                            ov_f = (float64)(-1.0e30f);
                                            ov_i = (int64)(-1);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            } else if (n_sw == -2) {
                // Phase 1B.1/1B.2 Compact-4K L2-hot bm_buf[2048..10495] S emit (512 < cnt_s <= 4096): 0 scores reads!
#pragma loop_unroll(1)
                for (int m = 0; m < 2 && out_k < topk; ++m) {
                    mc[0] = 32 + m;
                    const unsigned int gt_vnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    unsigned int eq_vnz = 0u;
                    if (ties_k > 0) {
                        mc[0] = 48 + m;
                        eq_vnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    }
                    unsigned int active_vecs = gt_vnz | eq_vnz;
                    if (active_vecs == 0u) continue;
                    const int v_m0 = m << 5;
                    while (active_vecs != 0u && out_k < topk) {
                        const int b = s_u32_find_first(active_vecs, SW_FIND_ONE | SW_LSB);
                        const unsigned int vbit = 1u << b;
                        active_vecs ^= vbit;
                        const int has_gt = ((gt_vnz & vbit) != 0u);
                        const int has_eq = (ties_k > 0) && ((eq_vnz & vbit) != 0u);
                        if (!has_gt && !has_eq) continue;
                        const int v = v_m0 + b;
                        const int w0_i = v << 1;
                        unsigned int gt_w0 = 0u, gt_w1 = 0u;
                        if (has_gt) {
                            int5 gc = {10240 + w0_i, t, 0, 0, 0};
                            gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            gc[0] = 10240 + w0_i + 1;
                            gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                        }
                        unsigned int eq_w0 = 0u, eq_w1 = 0u;
                        if (has_eq && ties_k > 0) {
                            int5 gc = {10368 + w0_i, t, 0, 0, 0};
                            eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            gc[0] = 10368 + w0_i + 1;
                            eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                        }
                        unsigned int m0 = 0u, m1 = 0u;
                        SELECT_TIES_MASK64(gt_w0, gt_w1, eq_w0, eq_w1, ties_k, m0, m1);
                        if (ties_k == 0) active_vecs &= gt_vnz;
                        if ((m0 | m1) == 0u) continue;
                        int5 bmc = {2048 + (v << 6), t, 0, 0, 0};
                        const float64 sv = v_f32_ld_tnsr_b(bmc, bm_buf, SW_L0CS);
                        bmc[0] = 6144 + (v << 6);
                        const int64   si = as_int64(v_f32_ld_tnsr_b(bmc, bm_buf, SW_L0CS));
                        EMIT_MASKED64_OUTVLM(sv, si, m0, m1, topk, out_k, ov_f, ov_i);
                    }
                }
            } else if (n_sw < 0) {
                // Phase 1B.1 VPU Radix exact bitmap-S emit (cnt_s > 4096): 64-lane vector load of active scores vectors!
#pragma loop_unroll(1)
                for (int g = 0; g < 16 && out_k < topk; ++g) {
                    mc[0] = 32 + g;
                    const unsigned int gt_tnz = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    unsigned int eq_tnz = 0u;
                    if (ties_k > 0) {
                        mc[0] = 48 + g;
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
                        const int has_eq = (ties_k > 0) && ((eq_tnz & tbit) != 0u);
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
                            if (has_eq && ties_k > 0) {
                                int5 gc = {2048 + off_h, t, 0, 0, 0};
                                eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                                gc[0] = 2048 + off_h + 1;
                                eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(gc, bm_buf));
                            }
                            unsigned int m0 = 0u, m1 = 0u;
                            SELECT_TIES_MASK64(gt_w0, gt_w1, eq_w0, eq_w1, ties_k, m0, m1);
                            if (ties_k == 0) active_tiles &= gt_tnz;
                            if ((m0 | m1) == 0u) continue;
                            const int j_base = t_base + (vh << 6);
                            int5 sc_v = {j_base, t, 0, 0, 0};
                            const float64 raw = v_f32_ld_tnsr_b(sc_v, scores, SW_L0CS);
                            const int64   ri  = lane_id + (k_seg + j_base);
                            EMIT_MASKED64_OUTVLM(raw, ri, m0, m1, topk, out_k, ov_f, ov_i);
                        }
                    }
                }
            } else {
                // n_sw > 0 (cnt_s <= 512): L2-hot bm_buf[0..511 / 512..1023] vectorized S emit!
                const int n_sv = n_sw >> 1;
#pragma loop_unroll(1)
                for (int v = 0; v < n_sv && out_k < topk; ++v) {
                    const int w0_i = v << 1;
                    mc[0] = 32 + w0_i;
                    const unsigned int gt_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    mc[0] = 32 + w0_i + 1;
                    const unsigned int gt_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    unsigned int eq_w0 = 0u, eq_w1 = 0u;
                    if (ties_k > 0) {
                        mc[0] = 48 + w0_i;
                        eq_w0 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                        mc[0] = 48 + w0_i + 1;
                        eq_w1 = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(mc, meta_buf));
                    }
                    unsigned int m0 = 0u, m1 = 0u;
                    SELECT_TIES_MASK64(gt_w0, gt_w1, eq_w0, eq_w1, ties_k, m0, m1);
                    if ((m0 | m1) == 0u) continue;
                    int5 sc = {v << 6, t, 0, 0, 0};
                    const float64 sv = v_f32_ld_tnsr_b(sc, bm_buf, SW_L0CS);
                    sc[0] = 512 + (v << 6);
                    const int64   si = as_int64(v_f32_ld_tnsr_b(sc, bm_buf, SW_L0CS));
                    EMIT_MASKED64_OUTVLM(sv, si, m0, m1, topk, out_k, ov_f, ov_i);
                }
            }
        }

        const int valid_out = out_k;
        if ((out_k & 63) != 0) {
            const int oi_v = out_k >> 6;
            out_vlm_f[oi_v] = ov_f;
            out_vlm_i[oi_v] = ov_i;
            out_k = (out_k + 63) & ~63;
        }
        const int n_out_v = out_k >> 6;
        for (int oi_v = 0; oi_v < n_out_v; ++oi_v) {
            int5 oc = {oi_v << 6, t, 0, 0, 0};
            v_f32_st_tnsr(oc, stream_topk_val, out_vlm_f[oi_v]);
            v_i32_st_tnsr(oc, c_idxs, out_vlm_i[oi_v]);
        }
        for (int j_base = out_k; j_base < topk; j_base += 64) {
            int5 oc = {j_base, t, 0, 0, 0};
            v_f32_st_tnsr(oc, stream_topk_val, (float64)(-1.0e30f));
            v_i32_st_tnsr(oc, c_idxs, (int64)(-1));
        }
        if (valid_out < topk) {
            cc[0] = 21;
            v_f32_st_tnsr_partial(cc, cand_cnt, (float64)(-1.0e30f), 0, 0);
        }
    }
}
