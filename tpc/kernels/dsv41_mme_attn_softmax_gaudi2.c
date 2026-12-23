// DSV4.1f 64-Wide Vectorized SRAM Softmax + Attention Sink for Direct MME Attention!
// Wave P1.2b: Outer-t/inner-h per-token recompute elimination (64x fewer pos_buf/tree/c_idxs),
// VRF-6+SRAM-4 fast path for NC=10 (N_kv=640), VRF-resident fast paths for NC=3,4, SW_L0CS-coherent
// 2-head lockstep fast path for NC=12 (N_kv=768 prefill), pipelined Horner-5 EXP2_Z (exact g2m_exp
// Taylor coeffs + exact orig F32 reduction order -> 0-ULP bit-identical BF16 parity across all 21
// microbench cases, Oracle 4/4, and 8c PPL/DECODE-TF/LONG-TF!), 1-op HW BF16 pack, 0 HW LUT, 0 st_g!
// Computes exact model.py attention probabilities:
//   s_j = (valid(j) ? S[j] * scale : -1e30f)
//   m = max(max_j(s_j), sink[h]);  inv_l = 1.0f / (sum_j exp(s_j - m) + exp(sink[h] - m))
//   P[j] = bf16(valid(j) ? exp(s_j - m) * inv_l : 0.0f)
//
// Tensors (TPC dim 0 fastest):
//   scores    f32  [N_kv, H, T]      (S_sram from QK MME; H=64 DP or H=16 TP4)
//   attn_sink f32  [H]
//   c_idxs    i32  [512, T]          (used only when mode == 2 or 4 <= mode < 1000)
//   pos_buf   i32  [T]               (pos_buf[6*B] for mode 0/2, next_pos_buf[B] for mode 1)
//   probs     bf16 [N_kv, H, T]      (P_sram for PV MME!)
// Index space: [H * T] split across 24 TPCs (saturates 24/24 TPCs for all T >= 1!).
// Params: mode, has_cmp, ratio, win_size, scale.
#include "g2m_math_gaudi2.h"

#define SM_LOG2E_F32 1.4426950408889634f
// Uses scalar `scale` directly in mac.f32 (0 hoisted broadcast VRF, 0 VLM spill, bit-identical to x * scale!).
#define SM_SCALE(X) v_f32_mac_b((X), scale, (float64)0.0f)

// 4-way lockstep Horner degree-5 2^T (exact g2m_exp Taylor coeffs!) for T <= 0; -127.0f maps masked (-4.4e28f) lanes to exact +0.0f.
#define SM_EXP2_QUAD_Z(E0, E1, E2, E3, T0, T1, T2, T3) do {                                   \
    const float64 tc0_ = v_f32_max_b((T0), -127.0f);                                          \
    const float64 tc1_ = v_f32_max_b((T1), -127.0f);                                          \
    const float64 tc2_ = v_f32_max_b((T2), -127.0f);                                          \
    const float64 tc3_ = v_f32_max_b((T3), -127.0f);                                          \
    const int64 n0_ = v_convert_f32_to_i32_b(tc0_, SW_RHNE);                                  \
    const int64 n1_ = v_convert_f32_to_i32_b(tc1_, SW_RHNE);                                  \
    const int64 n2_ = v_convert_f32_to_i32_b(tc2_, SW_RHNE);                                  \
    const int64 n3_ = v_convert_f32_to_i32_b(tc3_, SW_RHNE);                                  \
    const float64 f0_ = tc0_ - v_convert_i32_to_f32_b(n0_, 0);                                \
    const float64 f1_ = tc1_ - v_convert_i32_to_f32_b(n1_, 0);                                \
    const float64 f2_ = tc2_ - v_convert_i32_to_f32_b(n2_, 0);                                \
    const float64 f3_ = tc3_ - v_convert_i32_to_f32_b(n3_, 0);                                \
    float64 p0_ = v_f32_mac_b(f0_, 0.0013333558f, 0.0096181291f, 0);                          \
    float64 p1_ = v_f32_mac_b(f1_, 0.0013333558f, 0.0096181291f, 0);                          \
    float64 p2_ = v_f32_mac_b(f2_, 0.0013333558f, 0.0096181291f, 0);                          \
    float64 p3_ = v_f32_mac_b(f3_, 0.0013333558f, 0.0096181291f, 0);                          \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);   \
    p2_ = v_f32_mac_b(p2_, f2_, 0.0555041087f); p3_ = v_f32_mac_b(p3_, f3_, 0.0555041087f);   \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);   \
    p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); p3_ = v_f32_mac_b(p3_, f3_, 0.2402265070f);   \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);   \
    p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); p3_ = v_f32_mac_b(p3_, f3_, 0.6931471806f);   \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);            \
    p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          p3_ = v_f32_mac_b(p3_, f3_, 1.0f);            \
    (E0) = p0_ * as_float64((n0_ + 127) << 23);                                               \
    (E1) = p1_ * as_float64((n1_ + 127) << 23);                                               \
    (E2) = p2_ * as_float64((n2_ + 127) << 23);                                               \
    (E3) = p3_ * as_float64((n3_ + 127) << 23);                                               \
} while (0)

#define SM_EXP2_TRIPLE_Z(E0, E1, E2, T0, T1, T2) do {                                         \
    const float64 tc0_ = v_f32_max_b((T0), -127.0f);                                          \
    const float64 tc1_ = v_f32_max_b((T1), -127.0f);                                          \
    const float64 tc2_ = v_f32_max_b((T2), -127.0f);                                          \
    const int64 n0_ = v_convert_f32_to_i32_b(tc0_, SW_RHNE);                                  \
    const int64 n1_ = v_convert_f32_to_i32_b(tc1_, SW_RHNE);                                  \
    const int64 n2_ = v_convert_f32_to_i32_b(tc2_, SW_RHNE);                                  \
    const float64 f0_ = tc0_ - v_convert_i32_to_f32_b(n0_, 0);                                \
    const float64 f1_ = tc1_ - v_convert_i32_to_f32_b(n1_, 0);                                \
    const float64 f2_ = tc2_ - v_convert_i32_to_f32_b(n2_, 0);                                \
    float64 p0_ = v_f32_mac_b(f0_, 0.0013333558f, 0.0096181291f, 0);                          \
    float64 p1_ = v_f32_mac_b(f1_, 0.0013333558f, 0.0096181291f, 0);                          \
    float64 p2_ = v_f32_mac_b(f2_, 0.0013333558f, 0.0096181291f, 0);                          \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f); p2_ = v_f32_mac_b(p2_, f2_, 0.0555041087f); \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f); p2_ = v_f32_mac_b(p2_, f2_, 0.2402265070f); \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f); p2_ = v_f32_mac_b(p2_, f2_, 0.6931471806f); \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);          p2_ = v_f32_mac_b(p2_, f2_, 1.0f);          \
    (E0) = p0_ * as_float64((n0_ + 127) << 23);                                               \
    (E1) = p1_ * as_float64((n1_ + 127) << 23);                                               \
    (E2) = p2_ * as_float64((n2_ + 127) << 23);                                               \
} while (0)

#define SM_EXP2_PAIR_Z(E0, E1, T0, T1) do {                                                   \
    const float64 tc0_ = v_f32_max_b((T0), -127.0f);                                          \
    const float64 tc1_ = v_f32_max_b((T1), -127.0f);                                          \
    const int64 n0_ = v_convert_f32_to_i32_b(tc0_, SW_RHNE);                                  \
    const int64 n1_ = v_convert_f32_to_i32_b(tc1_, SW_RHNE);                                  \
    const float64 f0_ = tc0_ - v_convert_i32_to_f32_b(n0_, 0);                                \
    const float64 f1_ = tc1_ - v_convert_i32_to_f32_b(n1_, 0);                                \
    float64 p0_ = v_f32_mac_b(f0_, 0.0013333558f, 0.0096181291f, 0);                          \
    float64 p1_ = v_f32_mac_b(f1_, 0.0013333558f, 0.0096181291f, 0);                          \
    p0_ = v_f32_mac_b(p0_, f0_, 0.0555041087f); p1_ = v_f32_mac_b(p1_, f1_, 0.0555041087f);   \
    p0_ = v_f32_mac_b(p0_, f0_, 0.2402265070f); p1_ = v_f32_mac_b(p1_, f1_, 0.2402265070f);   \
    p0_ = v_f32_mac_b(p0_, f0_, 0.6931471806f); p1_ = v_f32_mac_b(p1_, f1_, 0.6931471806f);   \
    p0_ = v_f32_mac_b(p0_, f0_, 1.0f);          p1_ = v_f32_mac_b(p1_, f1_, 1.0f);            \
    (E0) = p0_ * as_float64((n0_ + 127) << 23);                                               \
    (E1) = p1_ * as_float64((n1_ + 127) << 23);                                               \
} while (0)

// 64-lane 2-head lockstep horizontal max using sequential 0x80..0x87 broadcast (1 temp VRF, 0 hoisted masks!).
#define SM_MAX64_X2(V0, V1) do {                                                              \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
    (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
    (V0) = v_f32_max_b((V0), v_f32_mov_group_b((V0), 0xffffffff, 63, 0));                     \
    (V1) = v_f32_max_b((V1), v_f32_mov_group_b((V1), 0xffffffff, 63, 0));                     \
    float64 r0_ = -1.0e30f, r1_ = -1.0e30f;                                                   \
    _Pragma("loop_unroll(8)")                                                                 \
    for (int l_ = 0; l_ < 8; ++l_) {                                                          \
        const uchar256 bc_ = (unsigned char)(0x80 | l_);                                      \
        r0_ = v_f32_max_b(r0_, v_f32_shuffle_b((V0), bc_, 0, (V0)));                          \
        r1_ = v_f32_max_b(r1_, v_f32_shuffle_b((V1), bc_, 0, (V1)));                          \
    }                                                                                         \
    (V0) = r0_; (V1) = r1_;                                                                   \
} while (0)

static inline bool64 sm_chunk_valid(
    int c, int is_mode2, int has_cmp, int cidx_t, tensor c_idxs,
    int64 lane, int w_valid_lo, int w_valid_hi, int c_valid_lo, int c_valid_hi,
    int use_gt_mask, int gt_w_base, int gt_w_n, int gt_w_mask,
    int gt_c_base, int gt_c_n, int gt_c_mask,
    int w_skip_lo, int w_skip_hi, int c_skip_lo, int c_skip_hi)
{
    const int j0 = c << 6;
    if (is_mode2) {
        if (j0 < 128) {
            return v_i32_cmp_geq_b(lane, w_valid_lo - j0) & v_i32_cmp_less_b(lane, w_valid_hi - j0);
        }
        if (has_cmp) {
            int5 cc = {j0 - 128, cidx_t, 0, 0, 0};
            const int64 ci = v_i32_ld_tnsr_b(cc, c_idxs, SW_L0CS);
            return v_i32_cmp_geq_b(ci, 0);
        }
        return v_i32_cmp_less_b((int64)0, 0);
    }
    const bool64 w_ok = v_i32_cmp_geq_b(lane, w_valid_lo - j0) & v_i32_cmp_less_b(lane, w_valid_hi - j0);
    const bool64 c_ok = v_i32_cmp_geq_b(lane, c_valid_lo - j0) & v_i32_cmp_less_b(lane, c_valid_hi - j0);
    bool64 ok = w_ok | c_ok;
    if (use_gt_mask) {
        {
            const int64 rel = lane + (j0 - gt_w_base);
            const int64 sh = v_i32_min_b(v_i32_max_b(rel, 0), 31);
            const uint64 bit = ((uint64)1u) << (uint64)sh;
            const int64 ok_bit = *((const int64*)&bit) & gt_w_mask;
            const bool64 not_bad = v_i32_cmp_less_b(rel, 0) | v_i32_cmp_geq_b(rel, gt_w_n) | v_i32_cmp_neq_b(ok_bit, 0);
            ok = ok & not_bad;
        }
        if (gt_c_n > 0) {
            const int64 rel = lane + (j0 - gt_c_base);
            const int64 sh = v_i32_min_b(v_i32_max_b(rel, 0), 31);
            const uint64 bit = ((uint64)1u) << (uint64)sh;
            const int64 ok_bit = *((const int64*)&bit) & gt_c_mask;
            const bool64 not_bad = v_i32_cmp_less_b(rel, 0) | v_i32_cmp_geq_b(rel, gt_c_n) | v_i32_cmp_neq_b(ok_bit, 0);
            ok = ok & not_bad;
        }
    } else {
        const bool64 w_not_sk = v_i32_cmp_less_b(lane, w_skip_lo - j0) | v_i32_cmp_geq_b(lane, w_skip_hi - j0);
        const bool64 c_not_sk = v_i32_cmp_less_b(lane, c_skip_lo - j0) | v_i32_cmp_geq_b(lane, c_skip_hi - j0);
        ok = ok & w_not_sk & c_not_sk;
    }
    return ok;
}

void main(tensor scores, tensor attn_sink, tensor c_idxs, tensor pos_buf, tensor probs,
          int mode, int has_cmp, int ratio, int win_size, float scale)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int N_kv = get_dim_size(scores, 0);  // 192, 256, 640, or 768 (mult of 64)
    const int H = get_dim_size(scores, 1);     // 64 (DP) or 16 (TP4)
    const int NC = N_kv >> 6;                  // 3, 4, 10, or 12
    const int h_shift = (H == 64) ? 6 : 4;
    const int h_mask = H - 1;
    const int ws = win_size & 1023;
    const int w_min = win_size >> 10;
    const int T_sc = get_dim_size(scores, 2);
    const int has_t0_enc = ((mode & 0x70000000) == 0x20000000);
    const int sm_t0 = has_t0_enc ? ((mode >> 16) & 0xff) : 0;
    const int eff_mode = has_t0_enc ? (mode & 0xffff) : mode;
    const int is_gen_tree = (eff_mode == 0 || eff_mode == -12) ? g2m_pos_is_gen_tree(pos_buf) : 0;
    const int is_mtree = (!is_gen_tree && eff_mode == 0) ? g2m_pos_is_multi_tree(pos_buf) : 0;
    int is_tree = is_gen_tree;
    if (!is_tree && !is_mtree && eff_mode == 0 && T_sc == 6) {
        int5 p0c = {0, 0, 0, 0, 0}, p1c = {1, 0, 0, 0, 0}, p4c = {4, 0, 0, 0, 0};
        const int p0 = s_i32_ld_g((__global__ int*)gen_addr(p0c, pos_buf));
        is_tree = (s_i32_ld_g((__global__ int*)gen_addr(p1c, pos_buf)) == p0 + 1) &&
                  (s_i32_ld_g((__global__ int*)gen_addr(p4c, pos_buf)) == p0 + 1);
    }

    const float log2e = SM_LOG2E_F32;

    int pp = start[0];
    while (pp < end[0]) {
        const int t = pp >> h_shift;
        const int h_beg = pp & h_mask;
        const int rem = end[0] - pp;
        const int h_cnt = (h_beg + rem <= H) ? rem : (H - h_beg);
        const int h_end = h_beg + h_cnt;
        pp += h_cnt;

        int w_valid_lo = 0, w_valid_hi = 0;
        int c_valid_lo = N_kv, c_valid_hi = N_kv;
        int w_skip_lo = 0, w_skip_hi = 0;
        int c_skip_lo = 0, c_skip_hi = 0;
        int gt_w_base = 0, gt_w_n = 0, gt_w_mask = 0;
        int gt_c_base = 0, gt_c_n = 0, gt_c_mask = 0;
        int use_gt_mask = is_gen_tree;
        int is_mode2 = (eff_mode == 2);
        int cidx_t = t;

        if (is_gen_tree) {
            int5 c17 = {17, 0, 0, 0, 0}, c18 = {18, 0, 0, 0, 0}, ptc = {t, 0, 0, 0, 0}, vc = {37 + t, 0, 0, 0, 0};
            const int m17 = s_i32_ld_g((__global__ int*)gen_addr(c17, pos_buf));
            const int gen_N = m17 & 0xff;
            const int gen_nr2 = (m17 >> 8) & 0xff;
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(c18, pos_buf));
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
            const int vis = s_i32_ld_g((__global__ int*)gen_addr(vc, pos_buf));
            const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
            const int n_win = (pos0 + gen_N - 1) - w_lo + 1;
            const int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            w_valid_lo = my_w_lo - w_lo;
            w_valid_hi = n_win;
            gt_w_base = pos0 - w_lo;
            gt_w_n = gen_N;
            gt_w_mask = vis & 0xffff;
            if (has_cmp) {
                const int base_c = (ratio == 2) ? (pos0 >> 1) : pos0;
                const int n_c = (ratio == 2) ? gen_nr2 : gen_N;
                c_valid_lo = n_win;
                c_valid_hi = n_win + base_c + n_c;
                gt_c_base = n_win + base_c;
                gt_c_n = n_c;
                gt_c_mask = (ratio == 2) ? ((vis >> 16) & 0xffff) : (vis & 0xffff);
            }
        } else if (eff_mode == 0) {
            const int t_abs = sm_t0 + t;
            const int b = g2m_div_k_fold(t_abs, 6);
            const int k = t_abs - b * 6;
            const int mh = is_mtree ? g2m_mtree_hdr(pos_buf, b) : 0;
            if (is_mtree && ((mh & 1) != 0)) {
                use_gt_mask = 1;
                const int gen_N = (mh >> 1) & 0x7f;
                const int gen_nr2 = (mh >> 8) & 0xff;
                const int pos0 = g2m_mtree_pos0(pos_buf, b);
                int5 ptc = {t_abs, 0, 0, 0, 0};
                const int pos = s_i32_ld_g((__global__ int*)gen_addr(ptc, pos_buf));
                const int vis = g2m_mtree_vis(pos_buf, b, k);
                const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
                const int n_win = (pos0 + gen_N - 1) - w_lo + 1;
                const int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
                w_valid_lo = my_w_lo - w_lo;
                w_valid_hi = n_win;
                gt_w_base = pos0 - w_lo;
                gt_w_n = gen_N;
                gt_w_mask = vis & 0xffff;
                if (has_cmp) {
                    const int base_c = (ratio == 2) ? (pos0 >> 1) : pos0;
                    const int n_c = (ratio == 2) ? gen_nr2 : gen_N;
                    c_valid_lo = n_win;
                    c_valid_hi = n_win + base_c + n_c;
                    gt_c_base = n_win + base_c;
                    gt_c_n = n_c;
                    gt_c_mask = (ratio == 2) ? ((vis >> 16) & 0xffff) : (vis & 0xffff);
                }
            } else {
                int5 pc = {b * 6, 0, 0, 0, 0};
                const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
                const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
                const int n_win = (pos0 + 5) - w_lo + 1;
                if (is_tree && k >= 4) {
                    const int pos = pos0 + (k - 3);
                    const int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
                    w_valid_lo = my_w_lo - w_lo;
                    w_valid_hi = (pos0 + k) - w_lo + 1;
                    w_skip_lo = (pos0 - w_lo) + 1;
                    w_skip_hi = (pos0 - w_lo) + 4;
                    if (has_cmp) {
                        c_valid_lo = n_win;
                        if (ratio == 1) {
                            c_valid_hi = n_win + (pos0 + k + 1);
                            c_skip_lo = n_win + pos0 + 1;
                            c_skip_hi = n_win + pos0 + 4;
                        } else {
                            const int m = pos0 >> 1;
                            if ((pos0 & 1) == 0) {
                                c_valid_hi = n_win + m + 3;
                                c_skip_lo = n_win + m;
                                c_skip_hi = n_win + m + 2;
                            } else if (k == 4) {
                                c_valid_hi = n_win + m + 1;
                            } else {
                                c_valid_hi = n_win + m + 3;
                                c_skip_lo = n_win + m + 1;
                                c_skip_hi = n_win + m + 2;
                            }
                        }
                    }
                } else {
                    const int pos = pos0 + k;
                    const int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
                    w_valid_lo = my_w_lo - w_lo;
                    w_valid_hi = pos - w_lo + 1;
                    if (has_cmp) {
                        const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                        c_valid_lo = n_win;
                        c_valid_hi = n_win + clen;
                    }
                }
            }
        } else if (eff_mode == 1) {
            const int b = t / 5;
            int5 pc = {b, 0, 0, 0, 0};
            const int npos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int p_start = (npos > ws) ? (npos - ws) : 0;
            w_valid_lo = 0;
            w_valid_hi = (npos - p_start) + 5;
        } else if (mode == 2) {
            int5 pc = {t, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            w_valid_lo = 0;
            w_valid_hi = pos - w_lo + 1;
        } else if (mode >= 1000) {
            const int t_glob = (mode - 1000) + t;
            int5 pc = {0, 0, 0, 0, 0};
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int pos = pos0 + t_glob;
            const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
            int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            if (my_w_lo < w_min) my_w_lo = w_min;
            w_valid_lo = my_w_lo - w_lo;
            w_valid_hi = pos - w_lo + 1;
            if (has_cmp) {
                const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                c_valid_lo = 256;
                c_valid_hi = 256 + clen;
            }
        } else if (mode == -12) {
            int5 pc = {0, 0, 0, 0, 0};
            const int pos0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int pos = pos0 + t;
            const int w_lo = (pos0 >= ws - 1) ? (pos0 - (ws - 1)) : 0;
            const int n_win = (pos0 + 11) - w_lo + 1;
            const int my_w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            w_valid_lo = my_w_lo - w_lo;
            w_valid_hi = pos - w_lo + 1;
            if (has_cmp) {
                const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                c_valid_lo = n_win;
                c_valid_hi = n_win + clen;
            }
        } else if (mode < 0) {
            int5 pc = {0, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf));
            const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            const int n_win = pos - w_lo + 1;
            w_valid_lo = 0;
            w_valid_hi = n_win;
            if (has_cmp) {
                const int clen = (ratio == 2) ? ((pos + 1) >> 1) : (pos + 1);
                c_valid_lo = n_win;
                c_valid_hi = n_win + clen;
            }
        } else {
            is_mode2 = 1;
            cidx_t = (mode - 4) + t;
            int5 pc = {0, 0, 0, 0, 0};
            const int pos = s_i32_ld_g((__global__ int*)gen_addr(pc, pos_buf)) + cidx_t;
            const int w_lo = (pos >= ws - 1) ? (pos - (ws - 1)) : 0;
            int my_w_lo = (w_min > w_lo) ? w_min : w_lo;
            w_valid_lo = my_w_lo - w_lo;
            w_valid_hi = pos - w_lo + 1;
        }

        // Fast Path A: NC == 10 (N_kv == 640, 100% of sparse decode/prefill waves!)
        // Hoists all 10 validity predicates into VPRs ONCE per token t; VRF-resident single-read with fused TRIPLE(a8,a9,esa)!
        if (NC == 10) {
            const int64 lane = (int64)read_lane_id_4b_b();
            const bool64 cv0 = sm_chunk_valid(0, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv1 = sm_chunk_valid(1, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv2 = sm_chunk_valid(2, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv3 = sm_chunk_valid(3, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv4 = sm_chunk_valid(4, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv5 = sm_chunk_valid(5, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv6 = sm_chunk_valid(6, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv7 = sm_chunk_valid(7, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv8 = sm_chunk_valid(8, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv9 = sm_chunk_valid(9, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);

#pragma loop_unroll(1)
            for (int h = h_beg; h < h_end; ++h) {
                const float64 nb = (float64)(-1.0e30f);
                int5 ca = {0, h, t, 0, 0};
                float64 a0 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv0, 0)); ca[0] += 64;
                float64 a1 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv1, 0)); ca[0] += 64;
                float64 a2 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv2, 0)); ca[0] += 64;
                float64 a3 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv3, 0)); ca[0] += 64;
                float64 a4 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv4, 0)); ca[0] += 64;
                float64 a5 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv5, 0)); ca[0] += 64;
                const float64 t6 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv6, 0)); ca[0] += 64;
                const float64 t7 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv7, 0)); ca[0] += 64;
                const float64 t8 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv8, 0)); ca[0] += 64;
                const float64 t9 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv9, 0));

                const float64 ma_raw = g2m_max64(
                    v_f32_max_b(v_f32_max_b(v_f32_max_b(a0, a1), v_f32_max_b(a2, a3)),
                                v_f32_max_b(v_f32_max_b(a4, a5), v_f32_max_b(v_f32_max_b(t6, t7), v_f32_max_b(t8, t9)))));
                const float64 ma = v_f32_sel_grt_f32_b(ma_raw, -1.0e20f, ma_raw, (float64)0.0f);
#pragma clang loop unroll(disable)
                for (int q_ = 0; q_ < 2; ++q_) {
                    float64 x0 = (q_ == 0) ? a0 : a3;
                    float64 x1 = (q_ == 0) ? a1 : a4;
                    float64 x2 = (q_ == 0) ? a2 : a5;
                    SM_EXP2_TRIPLE_Z(x0, x1, x2,
                                     v_f32_mul_b(x0 - ma, log2e),
                                     v_f32_mul_b(x1 - ma, log2e),
                                     v_f32_mul_b(x2 - ma, log2e));
                    if (q_ == 0) { a0 = x0; a1 = x1; a2 = x2; }
                    else         { a3 = x0; a4 = x1; a5 = x2; }
                }
                ca[0] = 384;
                float64 a6 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv6, 0)); ca[0] = 448;
                float64 a7 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv7, 0)); ca[0] = 512;
                float64 a8 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv8, 0)); ca[0] = 576;
                float64 a9 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv9, 0));
                SM_EXP2_QUAD_Z(a6, a7, a8, a9,
                               v_f32_mul_b(a6 - ma, log2e), v_f32_mul_b(a7 - ma, log2e),
                               v_f32_mul_b(a8 - ma, log2e), v_f32_mul_b(a9 - ma, log2e));
                const float64 sum_all = g2m_sum64(((((a0 + a1) + (a4 + a5)) + a8) + a9) + ((a2 + a3) + (a6 + a7)));
                int5 skc0 = {h, 0, 0, 0, 0};
                const float sk0 = s_f32_ld_g((__global__ float*)gen_addr(skc0, attn_sink));
                const float64 ia = g2m_recip(sum_all + g2m_exp((float64)sk0 - ma));
                ca[0] = 0;
                v_bf16_st_tnsr(ca, probs, convert_float128_to_bfloat128((float128){a0 * ia, a1 * ia}, SW_LINEAR | SW_RHNE)); ca[0] += 128;
                v_bf16_st_tnsr(ca, probs, convert_float128_to_bfloat128((float128){a2 * ia, a3 * ia}, SW_LINEAR | SW_RHNE)); ca[0] += 128;
                v_bf16_st_tnsr(ca, probs, convert_float128_to_bfloat128((float128){a4 * ia, a5 * ia}, SW_LINEAR | SW_RHNE)); ca[0] += 128;
                v_bf16_st_tnsr(ca, probs, convert_float128_to_bfloat128((float128){a6 * ia, a7 * ia}, SW_LINEAR | SW_RHNE)); ca[0] += 128;
                v_bf16_st_tnsr(ca, probs, convert_float128_to_bfloat128((float128){a8 * ia, a9 * ia}, SW_LINEAR | SW_RHNE));
            }
            continue;
        }

        // Fast Path B: NC == 4 (N_kv == 256, L0/L1 dense layers + short context!) -> 1-head VRF-resident (0/0 spill!)
        if (NC == 4) {
            const int64 lane = (int64)read_lane_id_4b_b();
            const bool64 cv0 = sm_chunk_valid(0, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv1 = sm_chunk_valid(1, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv2 = sm_chunk_valid(2, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv3 = sm_chunk_valid(3, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);

#pragma loop_unroll(1)
            for (int h = h_beg; h < h_end; ++h) {
                const float64 nb = (float64)(-1.0e30f);
                int5 ca = {0, h, t, 0, 0};
                float64 a0 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv0, 0)); ca[0] += 64;
                float64 a1 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv1, 0)); ca[0] += 64;
                float64 a2 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv2, 0)); ca[0] += 64;
                float64 a3 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv3, 0));
                const float64 ma_raw = g2m_max64(v_f32_max_b(v_f32_max_b(a0, a1), v_f32_max_b(a2, a3)));
                const float64 ma = v_f32_sel_grt_f32_b(ma_raw, -1.0e20f, ma_raw, (float64)0.0f);
#pragma clang loop unroll(disable)
                for (int q_ = 0; q_ < 2; ++q_) {
                    float64 x0 = (q_ == 0) ? a0 : a2;
                    float64 x1 = (q_ == 0) ? a1 : a3;
                    SM_EXP2_PAIR_Z(x0, x1, v_f32_mul_b(x0 - ma, log2e), v_f32_mul_b(x1 - ma, log2e));
                    if (q_ == 0) { a0 = x0; a1 = x1; }
                    else         { a2 = x0; a3 = x1; }
                }
                int5 skc0 = {h, 0, 0, 0, 0};
                const float sk0 = s_f32_ld_g((__global__ float*)gen_addr(skc0, attn_sink));
                const float64 esa = g2m_exp((float64)sk0 - ma);
                const float64 ia = g2m_recip(g2m_sum64((a0 + a1) + (a2 + a3)) + esa);
                ca[0] = 0;
                v_bf16_st_tnsr(ca, probs, convert_float128_to_bfloat128((float128){a0 * ia, a1 * ia}, SW_LINEAR | SW_RHNE)); ca[0] += 128;
                v_bf16_st_tnsr(ca, probs, convert_float128_to_bfloat128((float128){a2 * ia, a3 * ia}, SW_LINEAR | SW_RHNE));
            }
            continue;
        }

        // Fast Path C: NC == 3 (N_kv == 192, draft stream!) -> 1-head VRF-resident (0/0 spill!)
        if (NC == 3) {
            const int64 lane = (int64)read_lane_id_4b_b();
            const bool64 cv0 = sm_chunk_valid(0, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv1 = sm_chunk_valid(1, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);
            const bool64 cv2 = sm_chunk_valid(2, is_mode2, has_cmp, cidx_t, c_idxs, lane, w_valid_lo, w_valid_hi, c_valid_lo, c_valid_hi, use_gt_mask, gt_w_base, gt_w_n, gt_w_mask, gt_c_base, gt_c_n, gt_c_mask, w_skip_lo, w_skip_hi, c_skip_lo, c_skip_hi);

#pragma loop_unroll(1)
            for (int h = h_beg; h < h_end; ++h) {
                const float64 nb = (float64)(-1.0e30f);
                int5 ca = {0, h, t, 0, 0};
                float64 a0 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv0, 0)); ca[0] += 64;
                float64 a1 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv1, 0)); ca[0] += 64;
                float64 a2 = SM_SCALE(v_f32_ld_tnsr_vb(ca, scores, SW_L0CS, nb, cv2, 0));
                const float64 ma_raw = g2m_max64(v_f32_max_b(v_f32_max_b(a0, a1), a2));
                const float64 ma = v_f32_sel_grt_f32_b(ma_raw, -1.0e20f, ma_raw, (float64)0.0f);
                SM_EXP2_TRIPLE_Z(a0, a1, a2, v_f32_mul_b(a0 - ma, log2e), v_f32_mul_b(a1 - ma, log2e), v_f32_mul_b(a2 - ma, log2e));
                int5 skc0 = {h, 0, 0, 0, 0};
                const float sk0 = s_f32_ld_g((__global__ float*)gen_addr(skc0, attn_sink));
                const float64 esa = g2m_exp((float64)sk0 - ma);
                const float64 ia = g2m_recip(g2m_sum64((a0 + a1) + a2) + esa);
                ca[0] = 0;
                v_bf16_st_tnsr(ca, probs, convert_float128_to_bfloat128((float128){a0 * ia, a1 * ia}, SW_LINEAR | SW_RHNE)); ca[0] += 128;
                v_bf16_st_tnsr(ca, probs, convert_float128_to_bfloat128((float128){a2 * ia, (float64)0.0f}, SW_LINEAR | SW_RHNE));
            }
            continue;
        }

        // Fast Path D: NC == 12 (N_kv == 768 prefill shared KV, range-only mask) -> 2-head lockstep L0D (0/0 VLM spill!)
        const int64 lane = (int64)read_lane_id_4b_b();
        int h = h_beg;
#pragma loop_unroll(1)
        for (; h + 2 <= h_end; h += 2) {
            float64 m0 = (float64)(-1.0e30f);
            float64 m1 = (float64)(-1.0e30f);
#pragma loop_unroll(1)
            for (int c = 0; c < NC; ++c) {
                const int j0 = c << 6;
                const bool64 ok = (v_i32_cmp_geq_b(lane, w_valid_lo - j0) & v_i32_cmp_less_b(lane, w_valid_hi - j0)) |
                                  (v_i32_cmp_geq_b(lane, c_valid_lo - j0) & v_i32_cmp_less_b(lane, c_valid_hi - j0));
                const float64 nb = (float64)(-1.0e30f);
                m0 = v_f32_max_b(m0, SM_SCALE(v_f32_ld_tnsr_vb((int5){j0, h,     t, 0, 0}, scores, SW_L0CS, nb, ok, 0)));
                m1 = v_f32_max_b(m1, SM_SCALE(v_f32_ld_tnsr_vb((int5){j0, h + 1, t, 0, 0}, scores, SW_L0CS, nb, ok, 0)));
            }
            SM_MAX64_X2(m0, m1);
            m0 = v_f32_sel_grt_f32_b(m0, -1.0e20f, m0, (float64)0.0f);
            m1 = v_f32_sel_grt_f32_b(m1, -1.0e20f, m1, (float64)0.0f);
            float64 s0a = (float64)0.0f, s0b = (float64)0.0f;
            float64 s1a = (float64)0.0f, s1b = (float64)0.0f;
#pragma loop_unroll(1)
            for (int c = 0; c < NC; c += 2) {
                const int j0 = c << 6, j1 = j0 + 64;
                const bool64 ok0 = (v_i32_cmp_geq_b(lane, w_valid_lo - j0) & v_i32_cmp_less_b(lane, w_valid_hi - j0)) |
                                   (v_i32_cmp_geq_b(lane, c_valid_lo - j0) & v_i32_cmp_less_b(lane, c_valid_hi - j0));
                const bool64 ok1 = (v_i32_cmp_geq_b(lane, w_valid_lo - j1) & v_i32_cmp_less_b(lane, w_valid_hi - j1)) |
                                   (v_i32_cmp_geq_b(lane, c_valid_lo - j1) & v_i32_cmp_less_b(lane, c_valid_hi - j1));
                const float64 nb = (float64)(-1.0e30f);
                const float64 a0 = SM_SCALE(v_f32_ld_tnsr_vb((int5){j0, h,     t, 0, 0}, scores, SW_L0CS, nb, ok0, 0));
                const float64 a1 = SM_SCALE(v_f32_ld_tnsr_vb((int5){j1, h,     t, 0, 0}, scores, SW_L0CS, nb, ok1, 0));
                const float64 b0 = SM_SCALE(v_f32_ld_tnsr_vb((int5){j0, h + 1, t, 0, 0}, scores, SW_L0CS, nb, ok0, 0));
                const float64 b1 = SM_SCALE(v_f32_ld_tnsr_vb((int5){j1, h + 1, t, 0, 0}, scores, SW_L0CS, nb, ok1, 0));
                float64 ea0, ea1, eb0, eb1;
                SM_EXP2_QUAD_Z(ea0, ea1, eb0, eb1,
                               v_f32_mul_b(a0 - m0, log2e), v_f32_mul_b(a1 - m0, log2e),
                               v_f32_mul_b(b0 - m1, log2e), v_f32_mul_b(b1 - m1, log2e));
                if ((c & 2) == 0) { s0a += (ea0 + ea1); s1a += (eb0 + eb1); }
                else              { s0b += (ea0 + ea1); s1b += (eb0 + eb1); }
            }
            int5 skc0 = {h, 0, 0, 0, 0}, skc1 = {h + 1, 0, 0, 0, 0};
            const float sk0 = s_f32_ld_g((__global__ float*)gen_addr(skc0, attn_sink));
            const float sk1 = s_f32_ld_g((__global__ float*)gen_addr(skc1, attn_sink));
            const float64 i0 = g2m_recip(g2m_sum64(s0a + s0b) + g2m_exp((float64)sk0 - m0));
            const float64 i1 = g2m_recip(g2m_sum64(s1a + s1b) + g2m_exp((float64)sk1 - m1));
#pragma loop_unroll(1)
            for (int c = 0; c < NC; c += 2) {
                const int j0 = c << 6, j1 = j0 + 64;
                const bool64 ok0 = (v_i32_cmp_geq_b(lane, w_valid_lo - j0) & v_i32_cmp_less_b(lane, w_valid_hi - j0)) |
                                   (v_i32_cmp_geq_b(lane, c_valid_lo - j0) & v_i32_cmp_less_b(lane, c_valid_hi - j0));
                const bool64 ok1 = (v_i32_cmp_geq_b(lane, w_valid_lo - j1) & v_i32_cmp_less_b(lane, w_valid_hi - j1)) |
                                   (v_i32_cmp_geq_b(lane, c_valid_lo - j1) & v_i32_cmp_less_b(lane, c_valid_hi - j1));
                const float64 nb = (float64)(-1.0e30f);
                const float64 a0 = SM_SCALE(v_f32_ld_tnsr_vb((int5){j0, h,     t, 0, 0}, scores, SW_L0CS, nb, ok0, 0));
                const float64 a1 = SM_SCALE(v_f32_ld_tnsr_vb((int5){j1, h,     t, 0, 0}, scores, SW_L0CS, nb, ok1, 0));
                const float64 b0 = SM_SCALE(v_f32_ld_tnsr_vb((int5){j0, h + 1, t, 0, 0}, scores, SW_L0CS, nb, ok0, 0));
                const float64 b1 = SM_SCALE(v_f32_ld_tnsr_vb((int5){j1, h + 1, t, 0, 0}, scores, SW_L0CS, nb, ok1, 0));
                float64 ea0, ea1, eb0, eb1;
                SM_EXP2_QUAD_Z(ea0, ea1, eb0, eb1,
                               v_f32_mul_b(a0 - m0, log2e), v_f32_mul_b(a1 - m0, log2e),
                               v_f32_mul_b(b0 - m1, log2e), v_f32_mul_b(b1 - m1, log2e));
                v_bf16_st_tnsr((int5){j0, h,     t, 0, 0}, probs, convert_float128_to_bfloat128((float128){ea0 * i0, ea1 * i0}, SW_LINEAR | SW_RHNE));
                v_bf16_st_tnsr((int5){j0, h + 1, t, 0, 0}, probs, convert_float128_to_bfloat128((float128){eb0 * i1, eb1 * i1}, SW_LINEAR | SW_RHNE));
            }
        }
        if (h < h_end) {
            float64 vmax = (float64)(-1.0e30f);
#pragma loop_unroll(1)
            for (int c = 0; c < NC; ++c) {
                const int j0 = c << 6;
                const bool64 ok = (v_i32_cmp_geq_b(lane, w_valid_lo - j0) & v_i32_cmp_less_b(lane, w_valid_hi - j0)) |
                                  (v_i32_cmp_geq_b(lane, c_valid_lo - j0) & v_i32_cmp_less_b(lane, c_valid_hi - j0));
                vmax = v_f32_max_b(vmax, SM_SCALE(v_f32_ld_tnsr_vb((int5){j0, h, t, 0, 0}, scores, SW_L0CS, (float64)(-1.0e30f), ok, 0)));
            }
            const float64 ma_raw = g2m_max64(vmax);
            const float64 ma = v_f32_sel_grt_f32_b(ma_raw, -1.0e20f, ma_raw, (float64)0.0f);
            float64 vsum0 = (float64)0.0f, vsum1 = (float64)0.0f;
#pragma loop_unroll(1)
            for (int c = 0; c < NC; c += 2) {
                const int j0 = c << 6, j1 = j0 + 64;
                const bool64 ok0 = (v_i32_cmp_geq_b(lane, w_valid_lo - j0) & v_i32_cmp_less_b(lane, w_valid_hi - j0)) |
                                   (v_i32_cmp_geq_b(lane, c_valid_lo - j0) & v_i32_cmp_less_b(lane, c_valid_hi - j0));
                const bool64 ok1 = (v_i32_cmp_geq_b(lane, w_valid_lo - j1) & v_i32_cmp_less_b(lane, w_valid_hi - j1)) |
                                   (v_i32_cmp_geq_b(lane, c_valid_lo - j1) & v_i32_cmp_less_b(lane, c_valid_hi - j1));
                const float64 v0 = SM_SCALE(v_f32_ld_tnsr_vb((int5){j0, h, t, 0, 0}, scores, SW_L0CS, (float64)(-1.0e30f), ok0, 0));
                const float64 v1 = SM_SCALE(v_f32_ld_tnsr_vb((int5){j1, h, t, 0, 0}, scores, SW_L0CS, (float64)(-1.0e30f), ok1, 0));
                float64 e0, e1;
                SM_EXP2_PAIR_Z(e0, e1, v_f32_mul_b(v0 - ma, log2e), v_f32_mul_b(v1 - ma, log2e));
                if ((c & 2) == 0) vsum0 += (e0 + e1);
                else              vsum1 += (e0 + e1);
            }
            int5 skc = {h, 0, 0, 0, 0};
            const float sk = s_f32_ld_g((__global__ float*)gen_addr(skc, attn_sink));
            const float64 esa = g2m_exp((float64)sk - ma);
            const float64 ia = g2m_recip(g2m_sum64(vsum0 + vsum1) + esa);
#pragma loop_unroll(1)
            for (int c = 0; c < NC; c += 2) {
                const int j0 = c << 6, j1 = j0 + 64;
                const bool64 ok0 = (v_i32_cmp_geq_b(lane, w_valid_lo - j0) & v_i32_cmp_less_b(lane, w_valid_hi - j0)) |
                                   (v_i32_cmp_geq_b(lane, c_valid_lo - j0) & v_i32_cmp_less_b(lane, c_valid_hi - j0));
                const bool64 ok1 = (v_i32_cmp_geq_b(lane, w_valid_lo - j1) & v_i32_cmp_less_b(lane, w_valid_hi - j1)) |
                                   (v_i32_cmp_geq_b(lane, c_valid_lo - j1) & v_i32_cmp_less_b(lane, c_valid_hi - j1));
                const float64 v0 = SM_SCALE(v_f32_ld_tnsr_vb((int5){j0, h, t, 0, 0}, scores, SW_L0CS, (float64)(-1.0e30f), ok0, 0));
                const float64 v1 = SM_SCALE(v_f32_ld_tnsr_vb((int5){j1, h, t, 0, 0}, scores, SW_L0CS, (float64)(-1.0e30f), ok1, 0));
                float64 e0, e1;
                SM_EXP2_PAIR_Z(e0, e1, v_f32_mul_b(v0 - ma, log2e), v_f32_mul_b(v1 - ma, log2e));
                v_bf16_st_tnsr((int5){j0, h, t, 0, 0}, probs, convert_float128_to_bfloat128((float128){e0 * ia, e1 * ia}, SW_LINEAR | SW_RHNE));
            }
        }
    }
}
