// DSV4.1f Direct MME Indexer 256-Wide (2x128 Paired) BF16->F32 ReLU*iw Head Reduction + 24-Chunk Dual-SQZ Filter.
// Splits each 8192-key tile into 3 chunks (22+21+21 x 128-key tiles = 2816+2688+2688 keys; 24 chunks per 64K segment).
// With TW=32 -> red_grid = 3 * 32 = 96 = 4.000 workitems/TPC across 24 TPCs (0.0% load imbalance!), using all 8
// dedicated reset-once Gaudi2 hardware SQZ counters (2*wi for F32 scores, 2*wi+1 for i32 j_loc; 0 in-loop resets!):
//   - scores[sc_base(ci)..+cnt-1, t]: squeezed F32 scores (exact partition of [0..65535], 0 overflow ever!)
//   - cand_bmax[ci*1024..+cnt-1, t]:  squeezed local j_loc (VRF-guarded <=512 before <=512-key quads -> <=1024!)
//   - bm_buf[ci*128..+127, t]:        raw p0_a/p0_b bitmask (hp=0: k=0..15, hp=1: k=16..n_k-1; read when cnt_ci > 512!)
//   - cand_bmax[24576+ci, t]:         chunk_cnt[ci] (ci=0..23)
// Wave 3A: 2x128 (256-key) paired 32-head reduction (halves iw_pack SLM ld_l & shr, eliminates 10 zero-init movs via
// v_bf16_mul_acc32_b, 8-acc zero-stall MAC pipeline in exact 4-acc bit-exact order, interleaved 2-wide EO->Nat with
// hoisted shuffle masks, branch-free pre-clamped hardware k-loop, butterfly sum64_i32). 0 VLM spills, compact .text!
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

typedef struct {
    float64 a0, a1;
    float64 b0, b1;
} red_pair_nat_t;

// Fast 2-way lockstep 64-lane i32 sum (reduces tc0 + tc1 in parallel; 0 false shuffle income deps -> 0 movs!).
static inline int64 sum64_i32_pair_fast(int64 v0, int64 v1) {
    const uchar256 l1b = read_lane_id_1b_b();
    const uchar256 base_sh = ((l1b >> (unsigned char)2) & (unsigned char)7) |
                             (l1b & (unsigned char)0x20) | (unsigned char)0x80;
    v0 += v_i32_mov_dual_group_all_b(v0, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    v1 += v_i32_mov_dual_group_all_b(v1, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    v0 += v_i32_mov_dual_group_all_b(v0, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    v1 += v_i32_mov_dual_group_all_b(v1, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    int64 v = v0 + v1;
    v += v_i32_mov_group_b(v, 0xffffffff, 63, 0);
    v += v_i32_shuffle_b(v, base_sh ^ (unsigned char)4, 0, (int64)0);
    v += v_i32_shuffle_b(v, base_sh ^ (unsigned char)2, 0, (int64)0);
    v += v_i32_shuffle_b(v, base_sh ^ (unsigned char)1, 0, (int64)0);
    return v;
}

// Interleaved 2-wide EO->Nat de-interleave (derives shuf_hi from shuf_lo+4 -> saves 1 live VRF across 32h loop!).
static inline red_pair_nat_t eo_to_nat_pair(
    float64 ae, float64 ao, float64 be, float64 bo,
    uchar256 shuf_lo, uint64 is_od)
{
    const int swap_g = SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                       SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN;
    const uchar256 shuf_hi = shuf_lo + (unsigned char)4;

    const float64 ae_lo = v_f32_shuffle_b(ae, shuf_lo, 0, ae);
    const float64 be_lo = v_f32_shuffle_b(be, shuf_lo, 0, be);
    const float64 ao_lo = v_f32_shuffle_b(ao, shuf_lo, 0, ao);
    const float64 bo_lo = v_f32_shuffle_b(bo, shuf_lo, 0, bo);
    const float64 ae_hi = v_f32_shuffle_b(ae, shuf_hi, 0, ae);
    const float64 be_hi = v_f32_shuffle_b(be, shuf_hi, 0, be);
    const float64 ao_hi = v_f32_shuffle_b(ao, shuf_hi, 0, ao);
    const float64 bo_hi = v_f32_shuffle_b(bo, shuf_hi, 0, bo);

    const float64 ap_lo = v_f32_sel_eq_u32_b(is_od, 0, ae_lo, ao_lo);
    const float64 bp_lo = v_f32_sel_eq_u32_b(is_od, 0, be_lo, bo_lo);
    const float64 ap_hi = v_f32_sel_eq_u32_b(is_od, 0, ae_hi, ao_hi);
    const float64 bp_hi = v_f32_sel_eq_u32_b(is_od, 0, be_hi, bo_hi);

    const float64 ap_lo_sw = v_f32_mov_group_b(ap_lo, 0xffffffff, swap_g, ap_lo);
    const float64 bp_lo_sw = v_f32_mov_group_b(bp_lo, 0xffffffff, swap_g, bp_lo);
    const float64 ap_hi_sw = v_f32_mov_group_b(ap_hi, 0xffffffff, swap_g, ap_hi);
    const float64 bp_hi_sw = v_f32_mov_group_b(bp_hi, 0xffffffff, swap_g, bp_hi);

    float64 a0 = v_f32_mov_dual_group_all_b(ap_lo,    0xffffffff, 0, 0, 1, 0, SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP2, ap_lo);
    float64 b0 = v_f32_mov_dual_group_all_b(bp_lo,    0xffffffff, 0, 0, 1, 0, SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP2, bp_lo);
    float64 a1 = v_f32_mov_dual_group_all_b(ap_lo,    0xffffffff, 2, 0, 3, 0, SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP2, ap_lo);
    float64 b1 = v_f32_mov_dual_group_all_b(bp_lo,    0xffffffff, 2, 0, 3, 0, SW_WR_LOWER_GROUP0 | SW_WR_LOWER_GROUP2, bp_lo);

    a0 = v_f32_mov_dual_group_all_b(ap_lo_sw, 0xffffffff, 0, 0, 0, 1, SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP3, a0);
    b0 = v_f32_mov_dual_group_all_b(bp_lo_sw, 0xffffffff, 0, 0, 0, 1, SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP3, b0);
    a1 = v_f32_mov_dual_group_all_b(ap_lo_sw, 0xffffffff, 0, 2, 0, 3, SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP3, a1);
    b1 = v_f32_mov_dual_group_all_b(bp_lo_sw, 0xffffffff, 0, 2, 0, 3, SW_WR_LOWER_GROUP1 | SW_WR_LOWER_GROUP3, b1);

    a0 = v_f32_mov_dual_group_all_b(ap_hi_sw, 0xffffffff, 0, 0, 1, 0, SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP2, a0);
    b0 = v_f32_mov_dual_group_all_b(bp_hi_sw, 0xffffffff, 0, 0, 1, 0, SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP2, b0);
    a1 = v_f32_mov_dual_group_all_b(ap_hi_sw, 0xffffffff, 2, 0, 3, 0, SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP2, a1);
    b1 = v_f32_mov_dual_group_all_b(bp_hi_sw, 0xffffffff, 2, 0, 3, 0, SW_WR_UPPER_GROUP0 | SW_WR_UPPER_GROUP2, b1);

    a0 = v_f32_mov_dual_group_all_b(ap_hi,    0xffffffff, 0, 0, 0, 1, SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP3, a0);
    b0 = v_f32_mov_dual_group_all_b(bp_hi,    0xffffffff, 0, 0, 0, 1, SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP3, b0);
    a1 = v_f32_mov_dual_group_all_b(ap_hi,    0xffffffff, 0, 2, 0, 3, SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP3, a1);
    b1 = v_f32_mov_dual_group_all_b(bp_hi,    0xffffffff, 0, 2, 0, 3, SW_WR_UPPER_GROUP1 | SW_WR_UPPER_GROUP3, b1);

    red_pair_nat_t res;
    res.a0 = a0; res.a1 = a1;
    res.b0 = b0; res.b1 = b1;
    return res;
}

// Software-pipelined 256-key (2x128 paired) 32-head BF16 ReLU*iw reduction (0 VLM spills, single copy!):
//   - Direct IRF step (+2 per half-step) eliminates scalar h+k + set_indx SPU bottleneck
//   - Prefetches h+4..h+7 while running max+mac on h..h+3 with 8 rotating accs (exact 4-acc order)
//   - Hardware OOB-zero padding on dots_bf16 safely handles odd n_k_eff tails with zero code duplication!
static inline red_pair_nat_t reduce_32h_pair_nat(
    tensor dots_bf16, int dv, int wt, uchar256 shuf_lo, uint64 is_od)
{
    const bfloat128 z_bf = (bfloat128)0;
    int5 dA0 = {dv,       0, wt, 0, 0};
    int5 dB0 = {dv + 128, 0, wt, 0, 0};
    int5 dA1 = {dv,       1, wt, 0, 0};
    int5 dB1 = {dv + 128, 1, wt, 0, 0};

    bfloat128 ra0 = v_bf16_ld_tnsr_b(dA0, dots_bf16, SW_L0CS);
    bfloat128 rb0 = v_bf16_ld_tnsr_b(dB0, dots_bf16, SW_L0CS);
    bfloat128 ra1 = v_bf16_ld_tnsr_b(dA1, dots_bf16, SW_L0CS);
    bfloat128 rb1 = v_bf16_ld_tnsr_b(dB1, dots_bf16, SW_L0CS);
    unsigned int wp0 = iw_pack[0];

    dA0[1] += 2; dB0[1] += 2; dA1[1] += 2; dB1[1] += 2;
    bfloat128 ra2 = v_bf16_ld_tnsr_b(dA0, dots_bf16, SW_L0CS);
    ra0 = v_bf16_max_b(ra0, z_bf);
    bfloat128 rb2 = v_bf16_ld_tnsr_b(dB0, dots_bf16, SW_L0CS);
    rb0 = v_bf16_max_b(rb0, z_bf);
    bfloat128 ra3 = v_bf16_ld_tnsr_b(dA1, dots_bf16, SW_L0CS);
    ra1 = v_bf16_max_b(ra1, z_bf);
    bfloat128 rb3 = v_bf16_ld_tnsr_b(dB1, dots_bf16, SW_L0CS);
    rb1 = v_bf16_max_b(rb1, z_bf);
    unsigned int wp1 = iw_pack[1];

    dA0[1] += 2; dB0[1] += 2; dA1[1] += 2; dB1[1] += 2;
    float128 a0 = v_bf16_mul_acc32_b(ra0, u32_to_bf16(wp0 & 0xffffu), 0);
    ra0 = v_bf16_ld_tnsr_b(dA0, dots_bf16, SW_L0CS);
    float128 b0 = v_bf16_mul_acc32_b(rb0, u32_to_bf16(wp0 & 0xffffu), 0);
    rb0 = v_bf16_ld_tnsr_b(dB0, dots_bf16, SW_L0CS);
    float128 a1 = v_bf16_mul_acc32_b(ra1, u32_to_bf16(wp0 >> 16),     0);
    ra1 = v_bf16_ld_tnsr_b(dA1, dots_bf16, SW_L0CS);
    float128 b1 = v_bf16_mul_acc32_b(rb1, u32_to_bf16(wp0 >> 16),     0);
    rb1 = v_bf16_ld_tnsr_b(dB1, dots_bf16, SW_L0CS);
    wp0 = iw_pack[2];

    ra2 = v_bf16_max_b(ra2, z_bf);
    rb2 = v_bf16_max_b(rb2, z_bf);
    ra3 = v_bf16_max_b(ra3, z_bf);
    rb3 = v_bf16_max_b(rb3, z_bf);
    dA0[1] += 2; dB0[1] += 2; dA1[1] += 2; dB1[1] += 2;
    float128 a2 = v_bf16_mul_acc32_b(ra2, u32_to_bf16(wp1 & 0xffffu), 0);
    ra2 = v_bf16_ld_tnsr_b(dA0, dots_bf16, SW_L0CS);
    float128 b2 = v_bf16_mul_acc32_b(rb2, u32_to_bf16(wp1 & 0xffffu), 0);
    rb2 = v_bf16_ld_tnsr_b(dB0, dots_bf16, SW_L0CS);
    float128 a3 = v_bf16_mul_acc32_b(ra3, u32_to_bf16(wp1 >> 16),     0);
    ra3 = v_bf16_ld_tnsr_b(dA1, dots_bf16, SW_L0CS);
    float128 b3 = v_bf16_mul_acc32_b(rb3, u32_to_bf16(wp1 >> 16),     0);
    rb3 = v_bf16_ld_tnsr_b(dB1, dots_bf16, SW_L0CS);
    wp1 = iw_pack[3];

    // Software-pipelined 4-head loop: h=4..24 (6 iterations) — zero extra temps, direct IRF += 2!
#pragma loop_unroll(1)
    for (int hi = 2; hi < 14; hi += 2) {
        ra0 = v_bf16_max_b(ra0, z_bf);
        rb0 = v_bf16_max_b(rb0, z_bf);
        ra1 = v_bf16_max_b(ra1, z_bf);
        rb1 = v_bf16_max_b(rb1, z_bf);
        const bf16 w0 = u32_to_bf16(wp0 & 0xffffu);
        const bf16 w1 = u32_to_bf16(wp0 >> 16);
        dA0[1] += 2; dB0[1] += 2; dA1[1] += 2; dB1[1] += 2;
        a0 = v_bf16_mac_acc32_b(ra0, w0, a0, 0);
        ra0 = v_bf16_ld_tnsr_b(dA0, dots_bf16, SW_L0CS);
        b0 = v_bf16_mac_acc32_b(rb0, w0, b0, 0);
        rb0 = v_bf16_ld_tnsr_b(dB0, dots_bf16, SW_L0CS);
        a1 = v_bf16_mac_acc32_b(ra1, w1, a1, 0);
        ra1 = v_bf16_ld_tnsr_b(dA1, dots_bf16, SW_L0CS);
        b1 = v_bf16_mac_acc32_b(rb1, w1, b1, 0);
        rb1 = v_bf16_ld_tnsr_b(dB1, dots_bf16, SW_L0CS);
        wp0 = iw_pack[hi + 2];

        ra2 = v_bf16_max_b(ra2, z_bf);
        rb2 = v_bf16_max_b(rb2, z_bf);
        ra3 = v_bf16_max_b(ra3, z_bf);
        rb3 = v_bf16_max_b(rb3, z_bf);
        const bf16 w2 = u32_to_bf16(wp1 & 0xffffu);
        const bf16 w3 = u32_to_bf16(wp1 >> 16);
        dA0[1] += 2; dB0[1] += 2; dA1[1] += 2; dB1[1] += 2;
        a2 = v_bf16_mac_acc32_b(ra2, w2, a2, 0);
        ra2 = v_bf16_ld_tnsr_b(dA0, dots_bf16, SW_L0CS);
        b2 = v_bf16_mac_acc32_b(rb2, w2, b2, 0);
        rb2 = v_bf16_ld_tnsr_b(dB0, dots_bf16, SW_L0CS);
        a3 = v_bf16_mac_acc32_b(ra3, w3, a3, 0);
        ra3 = v_bf16_ld_tnsr_b(dA1, dots_bf16, SW_L0CS);
        b3 = v_bf16_mac_acc32_b(rb3, w3, b3, 0);
        rb3 = v_bf16_ld_tnsr_b(dB1, dots_bf16, SW_L0CS);
        wp1 = iw_pack[hi + 3];
    }

    // Drain h=28..31
    {
        const bf16 w0 = u32_to_bf16(wp0 & 0xffffu);
        const bf16 w1 = u32_to_bf16(wp0 >> 16);
        const bf16 w2 = u32_to_bf16(wp1 & 0xffffu);
        const bf16 w3 = u32_to_bf16(wp1 >> 16);
        a0 = v_bf16_mac_acc32_b(v_bf16_max_b(ra0, z_bf), w0, a0, 0);
        b0 = v_bf16_mac_acc32_b(v_bf16_max_b(rb0, z_bf), w0, b0, 0);
        a1 = v_bf16_mac_acc32_b(v_bf16_max_b(ra1, z_bf), w1, a1, 0);
        b1 = v_bf16_mac_acc32_b(v_bf16_max_b(rb1, z_bf), w1, b1, 0);
        a2 = v_bf16_mac_acc32_b(v_bf16_max_b(ra2, z_bf), w2, a2, 0);
        b2 = v_bf16_mac_acc32_b(v_bf16_max_b(rb2, z_bf), w2, b2, 0);
        a3 = v_bf16_mac_acc32_b(v_bf16_max_b(ra3, z_bf), w3, a3, 0);
        b3 = v_bf16_mac_acc32_b(v_bf16_max_b(rb3, z_bf), w3, b3, 0);
    }

    const float64 ae01 = a0.v1 + a1.v1, ae23 = a2.v1 + a3.v1;
    const float64 ao01 = a0.v2 + a1.v2, ao23 = a2.v2 + a3.v2;
    const float64 be01 = b0.v1 + b1.v1, be23 = b2.v1 + b3.v1;
    const float64 bo01 = b0.v2 + b1.v2, bo23 = b2.v2 + b3.v2;
    return eo_to_nat_pair(ae01 + ae23, ao01 + ao23, be01 + be23, bo01 + bo23, shuf_lo, is_od);
}

static inline void emit_sqz_quad(
    int wi, int5 sqz_sc, tensor scores, int5 sqz_id, tensor cand_bmax,
    float64 v0, float64 v1, float64 v2, float64 v3,
    float64 id0, float64 id1, float64 id2, float64 id3,
    bool64 gt0, bool64 gt1, bool64 gt2, bool64 gt3,
    bool64 gid0, bool64 gid1, bool64 gid2, bool64 gid3)
{
    if (wi < 2) {
        if (wi == 0) {
            v_f32_st_tnsr_sqz(sqz_sc, scores,    0, v0,  0, from_bool64(gt0),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 1, id0, 0, from_bool64(gid0), 0);
            v_f32_st_tnsr_sqz(sqz_sc, scores,    0, v1,  0, from_bool64(gt1),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 1, id1, 0, from_bool64(gid1), 0);
            v_f32_st_tnsr_sqz(sqz_sc, scores,    0, v2,  0, from_bool64(gt2),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 1, id2, 0, from_bool64(gid2), 0);
            v_f32_st_tnsr_sqz(sqz_sc, scores,    0, v3,  0, from_bool64(gt3),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 1, id3, 0, from_bool64(gid3), 0);
        } else {
            v_f32_st_tnsr_sqz(sqz_sc, scores,    2, v0,  0, from_bool64(gt0),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 3, id0, 0, from_bool64(gid0), 0);
            v_f32_st_tnsr_sqz(sqz_sc, scores,    2, v1,  0, from_bool64(gt1),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 3, id1, 0, from_bool64(gid1), 0);
            v_f32_st_tnsr_sqz(sqz_sc, scores,    2, v2,  0, from_bool64(gt2),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 3, id2, 0, from_bool64(gid2), 0);
            v_f32_st_tnsr_sqz(sqz_sc, scores,    2, v3,  0, from_bool64(gt3),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 3, id3, 0, from_bool64(gid3), 0);
        }
    } else {
        if (wi == 2) {
            v_f32_st_tnsr_sqz(sqz_sc, scores,    4, v0,  0, from_bool64(gt0),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 5, id0, 0, from_bool64(gid0), 0);
            v_f32_st_tnsr_sqz(sqz_sc, scores,    4, v1,  0, from_bool64(gt1),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 5, id1, 0, from_bool64(gid1), 0);
            v_f32_st_tnsr_sqz(sqz_sc, scores,    4, v2,  0, from_bool64(gt2),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 5, id2, 0, from_bool64(gid2), 0);
            v_f32_st_tnsr_sqz(sqz_sc, scores,    4, v3,  0, from_bool64(gt3),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 5, id3, 0, from_bool64(gid3), 0);
        } else {
            v_f32_st_tnsr_sqz(sqz_sc, scores,    6, v0,  0, from_bool64(gt0),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 7, id0, 0, from_bool64(gid0), 0);
            v_f32_st_tnsr_sqz(sqz_sc, scores,    6, v1,  0, from_bool64(gt1),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 7, id1, 0, from_bool64(gid1), 0);
            v_f32_st_tnsr_sqz(sqz_sc, scores,    6, v2,  0, from_bool64(gt2),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 7, id2, 0, from_bool64(gid2), 0);
            v_f32_st_tnsr_sqz(sqz_sc, scores,    6, v3,  0, from_bool64(gt3),  0);
            v_f32_st_tnsr_sqz(sqz_id, cand_bmax, 7, id3, 0, from_bool64(gid3), 0);
        }
    }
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

    const uint64 lanes_u = read_lane_id_4b_b();
    const int64 lane_id = (int64)lanes_u;
    const uint64 l8 = lanes_u & 7u;
    const uint64 g1_bit = (lanes_u & 8u) << 2;
    const uint64 shuf_lo_u = ((l8 >> 1) | g1_bit | 0x80u) * 0x01010101u;
    const uchar256 shuf_lo = *((const uchar256*)&shuf_lo_u);
    const uint64 is_od = lanes_u & 1u;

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
            const int rem_k = (N_eff - j_chunk + 127) >> 7;
            const int n_k_eff = (rem_k < n_k) ? rem_k : n_k;
            const int n_pairs = (n_k_eff + 1) >> 1;  // Covers both even & odd n_k_eff in ONE loop!
            const int do_filt = cached_filt;
            const int tile8k = (eff_k_base & 65535) >> 13;
            const int ci = tile8k * 3 + ck;
            const float tr_s = cached_trun;

            int64 tc_acc0 = (int64)0, tc_acc1 = (int64)0;
            uint64 p0_lo = (uint64)0u, p0_hi = (uint64)0u;
            unsigned int bit_mask = 1u;
            bool64 safe_idx = v_i32_cmp_leq_b((int64)0, (int64)512);
            int5 sc = {0, t, 0, 0, 0};
            int5 sqz_sc = {j_loc_chunk, t, 0, 0, 0};
            int5 sqz_id = {ci << 10, t, 0, 0, 0};
            int wrote_p0_0 = 0;

            // Single unified 256-key pair loop (handles do_filt==0/1 and even/odd n_k_eff -> tiny .text & 0 spills!)
#pragma loop_unroll(1)
            for (int p = 0; p < n_pairs; ++p) {
                if (do_filt != 0) {
                    if (p == 8) {
                        int5 bmc0 = {ci << 7, t, 0, 0, 0};
                        v_f32_st_tnsr(bmc0, bm_buf, as_float64(p0_lo | (p0_hi << 16)));
                        wrote_p0_0 = 1;
                        p0_lo = (uint64)0u;
                        p0_hi = (uint64)0u;
                        bit_mask = 1u;
                    }
                    if (p >= 4 && ((p & 1) == 0)) {
                        safe_idx = v_i32_cmp_leq_b(sum64_i32_pair_fast(tc_acc0, tc_acc1), (int64)512);
                    }
                }
                const int k_a = p << 1;
                const int valid_b = ((k_a + 1) < n_k_eff);
                const int off = p << 8;
                const int j0 = j_chunk + off;
                const int dv = dv_chunk + off;
                const red_pair_nat_t pn = reduce_32h_pair_nat(dots_bf16, dv, wt, shuf_lo, is_od);

                const int r0 = N_eff - j0;
                const int r2 = valid_b ? (r0 - 128) : 0;
                const int r3 = valid_b ? (r0 - 192) : 0;
                const bool64 v0 = v_i32_cmp_less_b(lane_id, r0);
                const bool64 v1 = v_i32_cmp_less_b(lane_id, r0 - 64);
                const bool64 v2 = v_i32_cmp_less_b(lane_id, r2);
                const bool64 v3 = v_i32_cmp_less_b(lane_id, r3);
                const int j_loc = j_loc_chunk + off;

                if (do_filt == 0) {
                    sc[0] = j_loc;      v_f32_st_tnsr(sc, scores, v_f32_mov_vb(pn.a0, 0, (float64)(-1.0e30f), v0, 0));
                    sc[0] = j_loc + 64; v_f32_st_tnsr(sc, scores, v_f32_mov_vb(pn.a1, 0, (float64)(-1.0e30f), v1, 0));
                    if (valid_b) {
                        sc[0] = j_loc + 128; v_f32_st_tnsr(sc, scores, v_f32_mov_vb(pn.b0, 0, (float64)(-1.0e30f), v2, 0));
                        sc[0] = j_loc + 192; v_f32_st_tnsr(sc, scores, v_f32_mov_vb(pn.b1, 0, (float64)(-1.0e30f), v3, 0));
                    }
                } else {
                    const bool64 gt0 = v0 & v_f32_cmp_geq_b(pn.a0, tr_s);
                    const bool64 gt1 = v1 & v_f32_cmp_geq_b(pn.a1, tr_s);
                    const bool64 gt2 = v2 & v_f32_cmp_geq_b(pn.b0, tr_s);
                    const bool64 gt3 = v3 & v_f32_cmp_geq_b(pn.b1, tr_s);
                    const bool64 gid0 = gt0 & safe_idx;
                    const bool64 gid1 = gt1 & safe_idx;
                    const bool64 gid2 = gt2 & safe_idx;
                    const bool64 gid3 = gt3 & safe_idx;

                    const float64 id0 = as_float64(lane_id + j_loc);
                    const float64 id1 = as_float64(lane_id + (j_loc + 64));
                    const float64 id2 = as_float64(lane_id + (j_loc + 128));
                    const float64 id3 = as_float64(lane_id + (j_loc + 192));

                    const unsigned int bm0 = bit_mask;
                    const unsigned int bm2 = bm0 << 1;
                    bit_mask = bm0 << 2;
                    tc_acc0 = v_i32_add_vb(tc_acc0, 1, 0, tc_acc0, gt0, 0);
                    tc_acc1 = v_i32_add_vb(tc_acc1, 1, 0, tc_acc1, gt1, 0);
                    p0_lo   = v_u32_or_vb(p0_lo, bm0, 0, p0_lo, gt0, 0);
                    p0_hi   = v_u32_or_vb(p0_hi, bm0, 0, p0_hi, gt1, 0);
                    tc_acc0 = v_i32_add_vb(tc_acc0, 1, 0, tc_acc0, gt2, 0);
                    tc_acc1 = v_i32_add_vb(tc_acc1, 1, 0, tc_acc1, gt3, 0);
                    p0_lo   = v_u32_or_vb(p0_lo, bm2, 0, p0_lo, gt2, 0);
                    p0_hi   = v_u32_or_vb(p0_hi, bm2, 0, p0_hi, gt3, 0);

                    emit_sqz_quad(wi, sqz_sc, scores, sqz_id, cand_bmax,
                                  pn.a0, pn.a1, pn.b0, pn.b1,
                                  id0, id1, id2, id3,
                                  gt0, gt1, gt2, gt3,
                                  gid0, gid1, gid2, gid3);
                }
            }

            if (do_filt != 0) {
                const uint64 cur_p0 = p0_lo | (p0_hi << 16);
                const int64 run_cnt = sum64_i32_pair_fast(tc_acc0, tc_acc1);
                int5 bmc = {ci << 7, t, 0, 0, 0};
                if (!wrote_p0_0) {
                    v_f32_st_tnsr(bmc, bm_buf, as_float64(cur_p0));
                    bmc[0] = (ci << 7) + 64;
                    v_f32_st_tnsr(bmc, bm_buf, (float64)0.0f);
                } else {
                    bmc[0] = (ci << 7) + 64;
                    v_f32_st_tnsr(bmc, bm_buf, as_float64(cur_p0));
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
