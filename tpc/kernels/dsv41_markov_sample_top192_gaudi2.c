// DSV4.1f Issue #10: Batched & Single-Stream Stochastic Markov Sampler
// Pure-VPU Vectorized Top-192 Softmax + Top-K/Top-P + Sampling — supporting BOTH legacy B=1 C1
// (0 ABI drift, 0-ULP bit-exact, adaptive tree preserved) AND parallel B<=16 batched linear
// stochastic/greedy drafting (grid = B, per-slot temperature/top_k/top_p/seed/greedy_flag) +
// TP4 per-rank Top-48 16-lane packer (0 VLM spills, 0 st_g, 0 LUT, 0 Pitfall #23.1/#24A/B/C/#25!).
//
// Tensors (TPC dim 0 fastest, exact 8-tensor + 1-scalar ABI preserved):
//   0: part_val      f32 [64, 24, B]      (unpacked: lanes 0..7 per part=0..23)
//                    OR  [64, 3*B, 4]     (mode=1 packed_tp4=1: DG0[0..15]=val, DG1[16..31]=i32 id)
//   1: part_idx      i32 [64, 24, B]      (token IDs for unpacked mode; unused when packed_tp4=1)
//   2: params        f32 [64] (mode 0) OR [64, B] (mode 1):
//                    [0]=inv_temp, [1]=top_k(i32), [2]=top_p, [3]=cut_n(20.0f), [4..8]=u5[0..4],
//                    mode 0: [10]=allow_tree, [11]=max_p1, [12]=min_p2, [13]=min_rat
//                    mode 1: [9]=flags (bit0=greedy_flag, bit1=use_seed_rng), [10]=seed_lo, [11]=seed_hi
//   3: prev_tok      i32 [64] (mode 0: writes [0]) OR [B] (mode 1: writes [b])
//   4: out_toks      i32 [64] (mode 0: writes [dst_step], [3]=rb, [5]=is_tree)
//                    OR  i32 [5*B] (mode 1: writes [b*5 + step])
//                    OR  i32 [64, 3*B] (mode 2: writes packed Top-48 rows [0, b*3 + 0..2])
//   5: out_cand_prob f32 [192, 5] (mode 0) OR [192, 5, B] (mode 1)
//   6: out_cand_id   i32 [192, 5] (mode 0) OR [192, 5, B] (mode 1)
//   7: tree_flag_out i32 [64, 24, 1] (mode 0 only: writes [63,0,0] = is_tree)
//
// Scalar param `step_idx` bitfield (backward-compatible with legacy step_idx in 0..4):
//   bits [2:0]  : step (0..4)
//   bits [9:8]  : mode (0 = legacy C1 B=1; 1 = batched linear B<=16; 2 = TP4 rank Top-48 pack B<=16)
//   bit  [10]   : packed_tp4 (mode 1 only: 1 = read 4-rank packed [64, 3*B, 4] from part_val)
// Index space: [1] (mode 0) or [B] (mode 1/2, 1 <= B <= 16).
#include "g2m_math_gaudi2.h"

// 4 B SLM anti-LICM barrier: prevents LLVM LICM from hoisting per-phase
// lane masks/scalar splats across the outer slot loop or inner peel loop -> 0 VLM spills!
__local__ volatile int ms_z_slm[1];

static inline float64 ms_max64_bf(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, 0));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh4, 0, v));
    v = v_f32_max_b(v, v_f32_shuffle_b(v, sh2, 0, v));
    return v_f32_max_b(v, v_f32_shuffle_b(v, sh1, 0, v));
}

static inline int64 ms_min64_i32_bf(int64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_i32_min_b(v, v_i32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_i32_min_b(v, v_i32_mov_group_b(v, 0xffffffff, 63, 0));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, sh4, 0, v));
    v = v_i32_min_b(v, v_i32_shuffle_b(v, sh2, 0, v));
    return v_i32_min_b(v, v_i32_shuffle_b(v, sh1, 0, v));
}

static inline int64 ms_sum64_i32_bf(int64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v += v_i32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    v += v_i32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    v += v_i32_mov_group_b(v, 0xffffffff, 63, 0);
    v += v_i32_shuffle_b(v, sh4, 0, v);
    v += v_i32_shuffle_b(v, sh2, 0, v);
    return v + v_i32_shuffle_b(v, sh1, 0, v);
}

static inline float64 ms_sum64_f32_bf(float64 v, uchar256 sh1, uchar256 sh2, uchar256 sh4) {
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    v += v_f32_mov_group_b(v, 0xffffffff, 63, 0);
    v += v_f32_shuffle_b(v, sh4, 0, v);
    v += v_f32_shuffle_b(v, sh2, 0, v);
    return v + v_f32_shuffle_b(v, sh1, 0, v);
}

static inline float64 g2m_prefix_sum64(float64 x, int64 pos0, int64 gl, int64 g16,
                                       uchar256 sh_m1, uchar256 sh_m2, uchar256 sh_m4) {
    // 1. Inclusive prefix within each 8-lane group (sh_m1/m2/m4 carry g1_bit=(pos0&8)<<2 for Group 1!)
    const float64 s1 = v_f32_shuffle_b(x, sh_m1, 0, x);
    x = v_f32_sel_geq_i32_b(gl, 1, x + s1, x);
    const float64 s2 = v_f32_shuffle_b(x, sh_m2, 0, x);
    x = v_f32_sel_geq_i32_b(gl, 2, x + s2, x);
    const float64 s4 = v_f32_shuffle_b(x, sh_m4, 0, x);
    x = v_f32_sel_geq_i32_b(gl, 4, x + s4, x);

    // 2. Propagate Group 0 lane 7 (0x87) -> Group 1 lanes [0..7] inside every dual-group
    const float64 g0_7 = v_f32_shuffle_b(x, (uchar256)0x87, 0, x);
    x = v_f32_sel_geq_i32_b(g16, 8, x + g0_7, x);

    // 3. Propagate dual-group totals DG0[15], DG1[15], DG2[15] (Group 1 lane 7 = 0xa7!) across dual-groups
    const float64 dg_tot = v_f32_shuffle_b(x, (uchar256)0xa7, 0, x);
    const float64 d0 = v_f32_mov_dual_group_all_b(dg_tot, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const float64 d1 = v_f32_mov_dual_group_all_b(dg_tot, 0xffffffff, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const float64 d2 = v_f32_mov_dual_group_all_b(dg_tot, 0xffffffff, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    const float64 d01 = d0 + d1;
    const float64 add_dg = v_f32_sel_geq_i32_b(pos0, 48, d01 + d2,
                           v_f32_sel_geq_i32_b(pos0, 32, d01,
                           v_f32_sel_geq_i32_b(pos0, 16, d0, 0.0f)));
    return x + add_dg;
}

static inline float64 g2m_bcast_lane63(float64 cum) {
    // Group 1 lane 7 (0xa7) inside dual-group 3 is lane 63
    const float64 dg15 = v_f32_shuffle_b(cum, (uchar256)0xa7, 0, cum);
    return v_f32_mov_dual_group_all_b(dg15, 0xffffffff, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);
}

// Pure-SPU 32-bit Murmur3 fmix32 + bijective 2-word cross-mixer -> exact 23-bit IEEE-754 U[0, 1).
// Guarantees independent streams per (seed_lo, seed_hi, slot_b, step) and zero correlation with host mt19937_64.
static inline unsigned int ms_fmix32(unsigned int x) {
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x;
}

static inline float ms_slot_rng_u01(unsigned int seed_lo, unsigned int seed_hi,
                                    unsigned int slot_b, unsigned int step) {
    unsigned int h0 = seed_lo ^ ((slot_b + 1u) * 0x9e3779b9u) ^ ((step + 1u) * 0x85ebca6bu);
    unsigned int h1 = seed_hi ^ ((step + 1u) * 0xc2b2ae35u) ^ ((slot_b + 1u) * 0x27d4eb2du);
    h0 = ms_fmix32(h0 ^ ms_fmix32(h1));
    h1 = ms_fmix32(h1 ^ h0);
    const unsigned int m23 = (h0 ^ h1) >> 9;  // uniform in [0, 2^23 - 1]
    return as_float(0x3f800000u | m23) - 1.0f;
}

void main(tensor part_val, tensor part_idx, tensor params, tensor prev_tok, tensor out_toks,
          tensor out_cand_prob, tensor out_cand_id, tensor tree_flag_out, int step_idx)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int step = step_idx & 7;
    const int mode = (step_idx >> 8) & 3;
    const int packed_tp4 = (step_idx >> 10) & 1;

    // Hoist ALL scalar global loads of out_toks strictly BEFORE any st_tnsr and OUTSIDE the slot loop
    // (strict Pitfall #23.1 compliance: mode 1/2 NEVER read out_toks!).
    int prev_is_tree = 0;
    int saved_rb = 0;
    int dst_step = step;
    int allow_tree = 0;
    float max_p1 = 0.0f, min_p2 = 0.0f, min_rat = 0.0f;
    if (mode == 0) {
        int5 oc5 = {5, 0, 0, 0, 0};
        prev_is_tree = (step > 0) ? s_i32_ld_g((__global__ int*)gen_addr(oc5, out_toks)) : 0;
        if (step == 4 && prev_is_tree != 0) return;
        int5 oc3_r = {3, 0, 0, 0, 0};
        saved_rb = (step == 2 && prev_is_tree != 0) ? s_i32_ld_g((__global__ int*)gen_addr(oc3_r, out_toks)) : 0;
        dst_step = (step == 3 && prev_is_tree != 0) ? 4 : step;
        if (step == 0) {
            int5 p10 = {10, 0, 0, 0, 0}, p11 = {11, 0, 0, 0, 0}, p12 = {12, 0, 0, 0, 0}, p13 = {13, 0, 0, 0, 0};
            allow_tree = s_i32_ld_g((__global__ int*)gen_addr(p10, params));
            max_p1     = s_f32_ld_g((__global__ float*)gen_addr(p11, params));
            min_p2     = s_f32_ld_g((__global__ float*)gen_addr(p12, params));
            min_rat    = s_f32_ld_g((__global__ float*)gen_addr(p13, params));
        }
    }

    ms_z_slm[0] = 0;

    const int b_beg = (mode == 0) ? 0 : start[0];
    const int b_end = (mode == 0) ? 1 : end[0];

#pragma loop_unroll(1)
    for (int b = b_beg; b < b_end; ++b) {
        const int zb = ms_z_slm[0];
        const int b_tnsr = (mode == 0) ? 0 : b;
        const float64 neg_inf = as_float64((int64)((int)0xff800000 | zb));
        const uint64 lanes_u = read_lane_id_4b_b() | (uint64)zb;
        const int64 pos0 = (int64)lanes_u;

        // 1. Pack 192 candidates into 3 float64 + 3 int64 VRF registers (0 VLM spills!)
        float64 p0 = neg_inf, p1 = neg_inf, p2 = neg_inf;
        int64 k0 = (int64)(-1), k1 = (int64)(-1), k2 = (int64)(-1);
        const int pack_n = 3 + ms_z_slm[0];
        if (mode == 1 && packed_tp4 != 0) {
#pragma loop_unroll(1)
            for (int ch = 0; ch < pack_n; ++ch) {
                int5 c_ = {0, b * 3 + ch, 0, 0, 0};
                float64 r_ = v_f32_ld_tnsr_b(c_, part_val);
                float64 va_ = r_;
                int64 ia_ = v_i32_mov_dual_group_b(as_int64(r_), 0xffffffff, 1, 0, MkWr(1, 1), (int64)(-1));
                c_[2] = 1; r_ = v_f32_ld_tnsr_b(c_, part_val);
                va_ = v_f32_mov_dual_group_b(r_, 0xffffffff, 0, 1, MkWr(1, 1), va_);
                ia_ = v_i32_mov_dual_group_b(as_int64(r_), 0xffffffff, 1, 1, MkWr(1, 1), ia_);
                c_[2] = 2; r_ = v_f32_ld_tnsr_b(c_, part_val);
                va_ = v_f32_mov_dual_group_b(r_, 0xffffffff, 0, 2, MkWr(1, 1), va_);
                ia_ = v_i32_mov_dual_group_b(as_int64(r_), 0xffffffff, 1, 2, MkWr(1, 1), ia_);
                c_[2] = 3; r_ = v_f32_ld_tnsr_b(c_, part_val);
                va_ = v_f32_mov_dual_group_b(r_, 0xffffffff, 0, 3, MkWr(1, 1), va_);
                ia_ = v_i32_mov_dual_group_b(as_int64(r_), 0xffffffff, 1, 3, MkWr(1, 1), ia_);
                if (ch == 0) { p0 = va_; k0 = ia_; }
                else if (ch == 1) { p1 = va_; k1 = ia_; }
                else { p2 = va_; k2 = ia_; }
            }
        } else {
#pragma loop_unroll(1)
            for (int ch = 0; ch < pack_n; ++ch) {
                const int pbase = ch * 8;
                int5 c_ = {0, pbase, b_tnsr, 0, 0};
                float64 a_ = v_f32_ld_tnsr_b(c_, part_val); c_[1] = pbase + 1;
                float64 b_ = v_f32_ld_tnsr_b(c_, part_val);
                float64 va_ = v_f32_sel_less_i32_b(pos0, 8, a_, v_f32_mov_group_b(b_, 0xffffffff, 63, 0));
                c_[1] = pbase + 2; a_ = v_f32_ld_tnsr_b(c_, part_val);
                c_[1] = pbase + 3; b_ = v_f32_ld_tnsr_b(c_, part_val);
                va_ = v_f32_mov_dual_group_b(v_f32_sel_less_i32_b(pos0, 8, a_, v_f32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 1, MkWr(1, 1), va_);
                c_[1] = pbase + 4; a_ = v_f32_ld_tnsr_b(c_, part_val);
                c_[1] = pbase + 5; b_ = v_f32_ld_tnsr_b(c_, part_val);
                va_ = v_f32_mov_dual_group_b(v_f32_sel_less_i32_b(pos0, 8, a_, v_f32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 2, MkWr(1, 1), va_);
                c_[1] = pbase + 6; a_ = v_f32_ld_tnsr_b(c_, part_val);
                c_[1] = pbase + 7; b_ = v_f32_ld_tnsr_b(c_, part_val);
                va_ = v_f32_mov_dual_group_b(v_f32_sel_less_i32_b(pos0, 8, a_, v_f32_mov_group_b(b_, 0xffffffff, 63, 0)), 0xffffffff, 0, 3, MkWr(1, 1), va_);

                int5 ci_ = {0, pbase, b_tnsr, 0, 0};
                int64 ai_ = v_i32_ld_tnsr_b(ci_, part_idx); ci_[1] = pbase + 1;
                int64 bi_ = v_i32_ld_tnsr_b(ci_, part_idx);
                int64 ia_ = v_i32_sel_less_i32_b(pos0, 8, ai_, v_i32_mov_group_b(bi_, 0xffffffff, 63, 0));
                ci_[1] = pbase + 2; ai_ = v_i32_ld_tnsr_b(ci_, part_idx);
                ci_[1] = pbase + 3; bi_ = v_i32_ld_tnsr_b(ci_, part_idx);
                ia_ = v_i32_mov_dual_group_b(v_i32_sel_less_i32_b(pos0, 8, ai_, v_i32_mov_group_b(bi_, 0xffffffff, 63, 0)), 0xffffffff, 0, 1, MkWr(1, 1), ia_);
                ci_[1] = pbase + 4; ai_ = v_i32_ld_tnsr_b(ci_, part_idx);
                ci_[1] = pbase + 5; bi_ = v_i32_ld_tnsr_b(ci_, part_idx);
                ia_ = v_i32_mov_dual_group_b(v_i32_sel_less_i32_b(pos0, 8, ai_, v_i32_mov_group_b(bi_, 0xffffffff, 63, 0)), 0xffffffff, 0, 2, MkWr(1, 1), ia_);
                ci_[1] = pbase + 6; ai_ = v_i32_ld_tnsr_b(ci_, part_idx);
                ci_[1] = pbase + 7; bi_ = v_i32_ld_tnsr_b(ci_, part_idx);
                ia_ = v_i32_mov_dual_group_b(v_i32_sel_less_i32_b(pos0, 8, ai_, v_i32_mov_group_b(bi_, 0xffffffff, 63, 0)), 0xffffffff, 0, 3, MkWr(1, 1), ia_);

                if (ch == 0) { p0 = va_; k0 = ia_; }
                else if (ch == 1) { p1 = va_; k1 = ia_; }
                else { p2 = va_; k2 = ia_; }
            }
        }

        // Sanitize NaN/Inf logits and invalid token IDs (< 0 or >= 0x7fffff), then build unique positive tie-break keys!
        {
            const int64 pos_s = pos0 | (int64)ms_z_slm[0];
            const int64 fin0 = v_i32_sel_less_i32_b(as_int64(p0) & (int64)0x7fffffff, 0x7f800000, 1, 0);
            const int64 fin1 = v_i32_sel_less_i32_b(as_int64(p1) & (int64)0x7fffffff, 0x7f800000, 1, 0);
            const int64 fin2 = v_i32_sel_less_i32_b(as_int64(p2) & (int64)0x7fffffff, 0x7f800000, 1, 0);
            k0 = v_i32_sel_neq_i32_b(fin0, 0, v_i32_sel_less_i32_b(k0, 0x7fffff, k0, -1), -1);
            k1 = v_i32_sel_neq_i32_b(fin1, 0, v_i32_sel_less_i32_b(k1, 0x7fffff, k1, -1), -1);
            k2 = v_i32_sel_neq_i32_b(fin2, 0, v_i32_sel_less_i32_b(k2, 0x7fffff, k2, -1), -1);
            p0 = v_f32_sel_geq_i32_b(k0, 0, p0, neg_inf);
            p1 = v_f32_sel_geq_i32_b(k1, 0, p1, neg_inf);
            p2 = v_f32_sel_geq_i32_b(k2, 0, p2, neg_inf);
            k0 = v_i32_sel_geq_i32_b(k0, 0, (k0 << 8) | pos_s,        (int64)0x7fffff00 | pos_s);
            k1 = v_i32_sel_geq_i32_b(k1, 0, ((k1 << 8) | 64) | pos_s, (int64)0x7fffff40 | pos_s);
            k2 = v_i32_sel_geq_i32_b(k2, 0, ((k2 << 8) | 128) | pos_s,(int64)0x7fffff80 | pos_s);
        }

        // Mode 2: TP4 Per-Rank Top-48 Packer -> out_toks[64, 3*B] (DG0[0..15]=f32 val, DG1[16..31]=i32 id)
        if (mode == 2) {
            const uint64 z2 = (uint64)ms_z_slm[0];
            const uint64 l2 = read_lane_id_4b_b() | z2;
            const uint64 ul2 = l2 & 7u;
            const uint64 g1_2 = (l2 & 8u) << 2;
            const uint64 u1_2 = ((ul2 ^ 1u) | g1_2 | 0x80u) * 0x01010101u;
            const uint64 u2_2 = ((ul2 ^ 2u) | g1_2 | 0x80u) * 0x01010101u;
            const uint64 u4_2 = ((ul2 ^ 4u) | g1_2 | 0x80u) * 0x01010101u;
            const uchar256 sh1_2 = *((const uchar256*)&u1_2);
            const uchar256 sh2_2 = *((const uchar256*)&u2_2);
            const uchar256 sh4_2 = *((const uchar256*)&u4_2);
            const int64 pos2 = (int64)l2;
            const int64 is_id_lane = v_i32_sel_geq_i32_b(pos2, 16, v_i32_sel_less_i32_b(pos2, 32, 1, 0), 0);
#pragma loop_unroll(1)
            for (int ch = 0; ch < 3; ++ch) {
                float64 row_v = neg_inf;
                int64   row_i = (int64)(-1);
#pragma loop_unroll(1)
                for (int l = 0; l < 16; ++l) {
                    const float64 mx = ms_max64_bf(v_f32_max_b(v_f32_max_b(p0, p1), p2), sh1_2, sh2_2, sh4_2);
                    const int64 e0 = v_i32_sel_eq_f32_b(p0, mx, k0, 0x7fffffff);
                    const int64 e1 = v_i32_sel_eq_f32_b(p1, mx, k1, 0x7fffffff);
                    const int64 e2 = v_i32_sel_eq_f32_b(p2, mx, k2, 0x7fffffff);
                    const int64 bk = ms_min64_i32_bf(v_i32_min_b(v_i32_min_b(e0, e1), e2), sh1_2, sh2_2, sh4_2);
                    const int64 valid_w = v_i32_sel_less_i32_b(bk, 0x7fffff00, 1, 0);
                    const int64 raw_id = v_i32_sel_neq_i32_b(valid_w, 0, bk >> 8, -1);
                    const float64 w_mx = v_f32_sel_neq_i32_b(valid_w, 0, mx, neg_inf);
                    p0 = v_f32_sel_eq_i32_b(k0, bk, neg_inf, p0);
                    p1 = v_f32_sel_eq_i32_b(k1, bk, neg_inf, p1);
                    p2 = v_f32_sel_eq_i32_b(k2, bk, neg_inf, p2);
                    k0 = v_i32_sel_eq_i32_b(k0, bk, 0x7fffffff, k0);
                    k1 = v_i32_sel_eq_i32_b(k1, bk, 0x7fffffff, k1);
                    k2 = v_i32_sel_eq_i32_b(k2, bk, 0x7fffffff, k2);
                    row_v = v_f32_sel_eq_i32_b(pos2, l, w_mx, row_v);
                    row_i = v_i32_sel_eq_i32_b(pos2, 16 + l, raw_id, row_i);
                }
                const int64 row_out = v_i32_sel_neq_i32_b(is_id_lane, 0, row_i, as_int64(row_v));
                int5 oc = {0, b * 3 + ch, 0, 0, 0};
                v_i32_st_tnsr(oc, out_toks, row_out);
            }
            continue;
        }

        // Load per-slot sampling parameters (mode 0 uses row 0; mode 1 uses row b)
        int5 pc = {0, b_tnsr, 0, 0, 0};
        float inv_temp = s_f32_ld_g((__global__ float*)gen_addr(pc, params));
        pc[0] = 1;
        const int top_k_raw = s_i32_ld_g((__global__ int*)gen_addr(pc, params));
        pc[0] = 2;
        const float top_p = s_f32_ld_g((__global__ float*)gen_addr(pc, params));
        pc[0] = 3;
        float cut_n = s_f32_ld_g((__global__ float*)gen_addr(pc, params));
        float u_k = 0.0f;
        int greedy_flag = 0;
        if (mode == 0) {
            pc[0] = 4 + step;
            u_k = s_f32_ld_g((__global__ float*)gen_addr(pc, params));
        } else {
            pc[0] = 9;
            const unsigned int pflags = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(pc, params));
            greedy_flag = (int)(pflags & 1u);
            if ((pflags & 2u) != 0u) {
                pc[0] = 10;
                const unsigned int seed_lo = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(pc, params));
                pc[0] = 11;
                const unsigned int seed_hi = (unsigned int)s_i32_ld_g((__global__ int*)gen_addr(pc, params));
                u_k = ms_slot_rng_u01(seed_lo, seed_hi, (unsigned int)b, (unsigned int)step);
            } else {
                pc[0] = 4 + step;
                u_k = s_f32_ld_g((__global__ float*)gen_addr(pc, params));
            }
            if (!(cut_n > 0.0f)) cut_n = 20.0f;
            if (!(inv_temp > 0.0f) || inv_temp > 1.0e20f) greedy_flag = 1;
            if (!(u_k >= 0.0f)) u_k = 0.0f;
            if (u_k >= 1.0f) u_k = as_float(0x3f7fffff);
        }

        // 2. Global max logit across valid finite lanes + in-place shifted softmax numerators (or exact argmax indicator)
        {
            const uint64 l_m = read_lane_id_4b_b() | (uint64)ms_z_slm[0];
            const uint64 ul_m = l_m & 7u;
            const uint64 g1_m = (l_m & 8u) << 2;
            const uint64 u1_m = ((ul_m ^ 1u) | g1_m | 0x80u) * 0x01010101u;
            const uint64 u2_m = ((ul_m ^ 2u) | g1_m | 0x80u) * 0x01010101u;
            const uint64 u4_m = ((ul_m ^ 4u) | g1_m | 0x80u) * 0x01010101u;
            const float64 raw_mx = ms_max64_bf(
                v_f32_max_b(v_f32_max_b(p0, p1), p2),
                *((const uchar256*)&u1_m), *((const uchar256*)&u2_m), *((const uchar256*)&u4_m));
            if (greedy_flag != 0) {
                p0 = v_f32_sel_less_i32_b(k0, 0x7fffff00, v_f32_sel_eq_f32_b(p0, raw_mx, 1.0f, 0.0f), 0.0f);
                p1 = v_f32_sel_less_i32_b(k1, 0x7fffff00, v_f32_sel_eq_f32_b(p1, raw_mx, 1.0f, 0.0f), 0.0f);
                p2 = v_f32_sel_less_i32_b(k2, 0x7fffff00, v_f32_sel_eq_f32_b(p2, raw_mx, 1.0f, 0.0f), 0.0f);
            } else {
                const float64 neg_cut = (float64)(-cut_n);
                const float64 inv_t_v = (float64)inv_temp;
                const int exp_n = 3 + ms_z_slm[0];
#pragma loop_unroll(1)
                for (int t = 0; t < exp_n; ++t) {
                    const float64 pt = (t == 0) ? p0 : ((t == 1) ? p1 : p2);
                    const int64   kt = (t == 0) ? k0 : ((t == 1) ? k1 : k2);
                    const float64 dt = (pt - raw_mx) * inv_t_v;
                    const float64 et = v_f32_sel_less_i32_b(kt, 0x7fffff00,
                        v_f32_sel_geq_f32_b(dt, neg_cut, v_f32_max_b(g2m_exp(dt), 0.0f), 0.0f), 0.0f);
                    if (t == 0) p0 = et;
                    else if (t == 1) p1 = et;
                    else p2 = et;
                }
            }
        }

        // 3. Single unified branch-free VPU Max-Peel loop (largest prob, smallest token ID tie-break; 0 VLM spills!)
        const uint64 l_s3 = read_lane_id_4b_b() | (uint64)ms_z_slm[0];
        const int64 pos3 = (int64)l_s3;
        const uint64 ul3 = l_s3 & 7u;
        const uint64 g1_3 = (l_s3 & 8u) << 2;
        const uint64 u1_3 = ((ul3 ^ 1u) | g1_3 | 0x80u) * 0x01010101u;
        const uint64 u2_3 = ((ul3 ^ 2u) | g1_3 | 0x80u) * 0x01010101u;
        const uint64 u4_3 = ((ul3 ^ 4u) | g1_3 | 0x80u) * 0x01010101u;
        const uchar256 sh1 = *((const uchar256*)&u1_3);
        const uchar256 sh2 = *((const uchar256*)&u2_3);
        const uchar256 sh4 = *((const uchar256*)&u4_3);

        const int max_rk = (greedy_flag != 0) ? 1 : ((top_k_raw > 0 && top_k_raw < 192) ? top_k_raw : 192);
        float64 ov0 = (float64)0.0f, ov1 = (float64)0.0f, ov2 = (float64)0.0f;
        int64   oi0 = (int64)(-1),   oi1 = (int64)(-1),   oi2 = (int64)(-1);
#pragma loop_unroll(1)
        for (int rk = 0; rk < max_rk; ++rk) {
            const float64 mx = ms_max64_bf(v_f32_max_b(v_f32_max_b(p0, p1), p2), sh1, sh2, sh4);
            const int64 e0 = v_i32_sel_eq_f32_b(p0, mx, k0, 0x7fffffff);
            const int64 e1 = v_i32_sel_eq_f32_b(p1, mx, k1, 0x7fffffff);
            const int64 e2 = v_i32_sel_eq_f32_b(p2, mx, k2, 0x7fffffff);
            const int64 bk = ms_min64_i32_bf(v_i32_min_b(v_i32_min_b(e0, e1), e2), sh1, sh2, sh4);
            const int64 raw_id = v_i32_sel_grt_f32_b(mx, 0.0f, bk >> 8, -1);
            const float64 w_mx = v_f32_sel_grt_f32_b(mx, 0.0f, mx, 0.0f);
            p0 = v_f32_sel_eq_i32_b(k0, bk, 0.0f, p0);
            p1 = v_f32_sel_eq_i32_b(k1, bk, 0.0f, p1);
            p2 = v_f32_sel_eq_i32_b(k2, bk, 0.0f, p2);
            ov0 = v_f32_sel_eq_i32_b(pos3, rk,       w_mx,   ov0);
            oi0 = v_i32_sel_eq_i32_b(pos3, rk,       raw_id, oi0);
            ov1 = v_f32_sel_eq_i32_b(pos3, rk - 64,  w_mx,   ov1);
            oi1 = v_i32_sel_eq_i32_b(pos3, rk - 64,  raw_id, oi1);
            ov2 = v_f32_sel_eq_i32_b(pos3, rk - 128, w_mx,   ov2);
            oi2 = v_i32_sel_eq_i32_b(pos3, rk - 128, raw_id, oi2);
        }

        // 4. Compute lim_v & inclusive 192-lane prefix sum (anchored to fresh ms_z_slm read -> 0 hoisting!)
        const uint64 l_s4 = read_lane_id_4b_b() | (uint64)ms_z_slm[0];
        const int64 pos4 = (int64)l_s4;
        const int64 lim_v = ms_sum64_i32_bf(
            v_i32_sel_grt_f32_b(ov0, 0.0f, 1, 0) +
            v_i32_sel_grt_f32_b(ov1, 0.0f, 1, 0) +
            v_i32_sel_grt_f32_b(ov2, 0.0f, 1, 0), sh1, sh2, sh4);
        float64 sum_k;
        {
            const int64 gl = pos4 & 7;
            const int64 g16 = pos4 & 15;
            const uint64 g1_4 = (l_s4 & 8u) << 2;
            const uint64 s1_u = ((uint64)v_i32_sel_geq_i32_b(gl, 1, gl - 1, 0) | g1_4 | 0x80u) * 0x01010101u;
            const uint64 s2_u = ((uint64)v_i32_sel_geq_i32_b(gl, 2, gl - 2, 0) | g1_4 | 0x80u) * 0x01010101u;
            const uint64 s4_u = ((uint64)v_i32_sel_geq_i32_b(gl, 4, gl - 4, 0) | g1_4 | 0x80u) * 0x01010101u;
            const uchar256 sh_m1 = *((const uchar256*)&s1_u);
            const uchar256 sh_m2 = *((const uchar256*)&s2_u);
            const uchar256 sh_m4 = *((const uchar256*)&s4_u);
            p0 = g2m_prefix_sum64(ov0, pos4, gl, g16, sh_m1, sh_m2, sh_m4);
            const float64 tot0 = g2m_bcast_lane63(p0);
            p1 = g2m_prefix_sum64(ov1, pos4, gl, g16, sh_m1, sh_m2, sh_m4) + tot0;
            const float64 tot1 = g2m_bcast_lane63(p1);
            p2 = g2m_prefix_sum64(ov2, pos4, gl, g16, sh_m1, sh_m2, sh_m4) + tot1;
            sum_k = g2m_bcast_lane63(p2);
        }

        // 5. Exact Top-P nucleus cutoff
        int64 keep_v = lim_v;
        float64 final_sum = sum_k;
        if (greedy_flag == 0 && top_p > 0.0f && top_p < 1.0f) {
            const float64 thr = (float64)top_p * sum_k;
            const int64 c0 = v_i32_sel_less_i32_b(pos4, lim_v,       v_i32_sel_geq_f32_b(p0, thr, pos4,       192), 192);
            const int64 c1 = v_i32_sel_less_i32_b(pos4, lim_v - 64,  v_i32_sel_geq_f32_b(p1, thr, pos4 | 64,  192), 192);
            const int64 c2 = v_i32_sel_less_i32_b(pos4, lim_v - 128, v_i32_sel_geq_f32_b(p2, thr, pos4 | 128, 192), 192);
            const int64 min_cut = ms_min64_i32_bf(v_i32_min_b(v_i32_min_b(c0, c1), c2), sh1, sh2, sh4);
            const int64 cut_idx = v_i32_sel_less_i32_b(min_cut, lim_v, min_cut, lim_v - 1);
            const float64 cut_sum = ms_sum64_f32_bf(
                v_f32_sel_eq_i32_b(pos4, cut_idx,       p0, 0.0f) +
                v_f32_sel_eq_i32_b(pos4, cut_idx - 64,  p1, 0.0f) +
                v_f32_sel_eq_i32_b(pos4, cut_idx - 128, p2, 0.0f), sh1, sh2, sh4);
            const int64 use_p = v_i32_sel_grt_i32_b(lim_v, 1, v_i32_sel_grt_f32_b(sum_k, 0.0f, 1, 0), 0);
            keep_v    = v_i32_sel_neq_i32_b(use_p, 0, cut_idx + 1, lim_v);
            final_sum = v_f32_sel_eq_i32_b(use_p, 0, sum_k, cut_sum);
        }

        const int64 valid_dist = v_i32_sel_grt_i32_b(keep_v, 0, v_i32_sel_grt_f32_b(final_sum, 0.0f, 1, 0), 0);
        keep_v = v_i32_sel_neq_i32_b(valid_dist, 0, keep_v, 0);

        // 6. Exact inverse-CDF sampling using u_k * final_sum
        const float64 target = (float64)u_k * final_sum;
        const int64 pk0 = v_i32_sel_less_i32_b(pos4, keep_v,       v_i32_sel_geq_f32_b(p0, target, pos4,       192), 192);
        const int64 pk1 = v_i32_sel_less_i32_b(pos4, keep_v - 64,  v_i32_sel_geq_f32_b(p1, target, pos4 | 64,  192), 192);
        const int64 pk2 = v_i32_sel_less_i32_b(pos4, keep_v - 128, v_i32_sel_geq_f32_b(p2, target, pos4 | 128, 192), 192);
        const int64 min_pk = ms_min64_i32_bf(v_i32_min_b(v_i32_min_b(pk0, pk1), pk2), sh1, sh2, sh4);
        const int64 pick_idx = v_i32_sel_less_i32_b(min_pk, keep_v, min_pk, v_i32_max_b(keep_v - 1, 0));
        const int64 picked_id = ms_sum64_i32_bf(
            v_i32_sel_eq_i32_b(pos4, pick_idx,       oi0, 0) +
            v_i32_sel_eq_i32_b(pos4, pick_idx - 64,  oi1, 0) +
            v_i32_sel_eq_i32_b(pos4, pick_idx - 128, oi2, 0), sh1, sh2, sh4);
        const int64 dk_v = v_i32_sel_neq_i32_b(valid_dist, 0, picked_id, 0);

        // 7. Normalize in-place + store out_cand_prob & out_cand_id (6 full 64-lane vector stores per slot!)
        const float64 inv_sum = g2m_recip(v_f32_max_b(final_sum, 1.0e-38f));
        ov0 = v_f32_sel_less_i32_b(pos4, keep_v,       ov0 * inv_sum, 0.0f);
        ov1 = v_f32_sel_less_i32_b(pos4, keep_v - 64,  ov1 * inv_sum, 0.0f);
        ov2 = v_f32_sel_less_i32_b(pos4, keep_v - 128, ov2 * inv_sum, 0.0f);
        oi0 = v_i32_sel_less_i32_b(pos4, keep_v,       oi0, -1);
        oi1 = v_i32_sel_less_i32_b(pos4, keep_v - 64,  oi1, -1);
        oi2 = v_i32_sel_less_i32_b(pos4, keep_v - 128, oi2, -1);

        int5 sc0 = {0,   dst_step, b_tnsr, 0, 0};
        int5 sc1 = {64,  dst_step, b_tnsr, 0, 0};
        int5 sc2 = {128, dst_step, b_tnsr, 0, 0};
        v_f32_st_tnsr(sc0, out_cand_prob, ov0);
        v_f32_st_tnsr(sc1, out_cand_prob, ov1);
        v_f32_st_tnsr(sc2, out_cand_prob, ov2);
        v_i32_st_tnsr(sc0, out_cand_id,   oi0);
        v_i32_st_tnsr(sc1, out_cand_id,   oi1);
        v_i32_st_tnsr(sc2, out_cand_id,   oi2);

        // 8. Emit sampled token (and legacy C1 Adaptive Tree Root-B / Branch-B metadata when mode == 0)
        if (mode == 0) {
            const int z8 = ms_z_slm[0];
            int64 next_prev_v = dk_v;
            if (step == 0) {
                const float64 q_ra = ms_sum64_f32_bf(
                    v_f32_sel_eq_i32_b(pos4, pick_idx,       ov0, 0.0f) +
                    v_f32_sel_eq_i32_b(pos4, pick_idx - 64,  ov1, 0.0f) +
                    v_f32_sel_eq_i32_b(pos4, pick_idx - 128, ov2, 0.0f), sh1, sh2, sh4);
                const int64 si0 = ms_sum64_i32_bf(v_i32_sel_eq_i32_b(pos4, 0, oi0, 0), sh1, sh2, sh4);
                const int64 si1 = ms_sum64_i32_bf(v_i32_sel_eq_i32_b(pos4, 1, oi0, 0), sh1, sh2, sh4);
                const float64 p0_top = ms_sum64_f32_bf(v_f32_sel_eq_i32_b(pos4, 0, ov0, 0.0f), sh1, sh2, sh4);
                const float64 p1_top = ms_sum64_f32_bf(v_f32_sel_eq_i32_b(pos4, 1, ov0, 0.0f), sh1, sh2, sh4);
                const int64 rb_v = v_i32_sel_neq_i32_b(si0, dk_v, si0, si1);
                const float64 q_rb = v_f32_sel_eq_i32_b(si0, dk_v, p1_top, p0_top);
                const int64 base_ok =
                    v_i32_sel_geq_i32_b(keep_v, 2,
                    v_i32_sel_grt_f32_b(final_sum, 0.0f,
                    v_i32_sel_geq_i32_b(rb_v, 0,
                    v_i32_sel_neq_i32_b(rb_v, dk_v, 1, 0), 0), 0), 0);
                int64 is_tree_v = (int64)0;
                if (allow_tree == 2) {
                    is_tree_v = base_ok;
                } else if (allow_tree == 1) {
                    const float z8f = (float)z8;
                    const int64 p_ok =
                        v_i32_sel_less_f32_b(q_ra, (float64)(max_p1 + z8f),
                        v_i32_sel_geq_f32_b(q_rb, (float64)(min_p2 + z8f),
                        v_i32_sel_grt_f32_b(q_rb, (float64)(min_rat + z8f) * q_ra, 1, 0), 0), 0);
                    is_tree_v = base_ok & p_ok;
                }
                const int64 rb_out = v_i32_sel_neq_i32_b(is_tree_v, 0, rb_v, 0);
                int5 oc3 = {3, 0, 0, 0, 0};
                int5 oc5 = {5, 0, 0, 0, 0};
                int5 fc = {63, 0, 0, 0, 0};
                v_i32_st_tnsr_partial(oc3, out_toks, rb_out, 0, 0);
                v_i32_st_tnsr_partial(oc5, out_toks, is_tree_v, 0, 0);
                v_i32_st_tnsr_partial(fc, tree_flag_out, is_tree_v, 0, 0);
            } else if (step == 2) {
                if (prev_is_tree != 0) {
                    next_prev_v = (int64)(saved_rb | z8);
                }
                int5 fc = {63, 0, 0, 0, 0};
                v_i32_st_tnsr_partial(fc, tree_flag_out, (int64)(prev_is_tree | z8), 0, 0);
            }
            int5 pc0 = {0, 0, 0, 0, 0};
            v_i32_st_tnsr_partial(pc0, prev_tok, next_prev_v, 0, 0);
            int5 otc = {dst_step, 0, 0, 0, 0};
            v_i32_st_tnsr_partial(otc, out_toks, dk_v, 0, 0);
        } else {
            int5 pcb = {b, 0, 0, 0, 0};
            v_i32_st_tnsr_partial(pcb, prev_tok, dk_v, 0, 0);
            int5 otc = {b * 5 + step, 0, 0, 0, 0};
            v_i32_st_tnsr_partial(otc, out_toks, dk_v, 0, 0);
        }
    }
}
