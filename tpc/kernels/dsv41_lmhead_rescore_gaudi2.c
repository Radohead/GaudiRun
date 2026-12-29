// DSV4.1f 24-TPC Exact BF16 Sparse Candidate LM Head Rescorer + Background-Safe Logit Scatter (table-free!).
// Evaluates exact BF16 dot product over k_per_part candidates per TPC slice against head_w[5120, 129280],
// writes exact refined F32 logits back into logits[tid, t] (disjoint strided candidates -> zero races!),
// and emits per-slice (max_val, max_idx) matching dsv41_argmax_gaudi2 format for zero-change host argmax reduce!
//
// Tensors (TPC dim 0 fastest):
//   h_norm   bf16 [5120, T]
//   head_w   bf16 [5120, 129280]
//   cand_ids i32  [64, 24, T]
//   logits   f32  [129280, T]
//   max_val  f32  [64, 24, T]
//   max_idx  i32  [64, 24, T]
// Index space: [24 * T]. Params: k_per_part (default 24).
#include "g2m_math_gaudi2.h"

__local__ bfloat128 h_loc[40];

void main(tensor h_norm, tensor head_w, tensor cand_ids, tensor logits, tensor max_val, tensor max_idx,
          int k_per_part, int vocab_offset)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int loaded_t = -1;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp / 24;
        const int p = pp - t * 24;
        if (t != loaded_t) {
            int5 hc = {0, t, 0, 0, 0};
            for (int k = 0; k < 40; ++k) {
                hc[0] = k << 7;
                h_loc[k] = v_bf16_ld_tnsr_b(hc, h_norm, SW_L0CS);
            }
            loaded_t = t;
        }

        float64 bv = (float64)(-1.0e30f);
        int64 bi = (int64)0x7fffffff;
        float64 rv = (float64)(-1.0e30f);
        int64 ri = (int64)(-1);
        const int64 lane_id = (int64)read_lane_id_4b_b();

#pragma loop_unroll(1)
        for (int c = 0; c < k_per_part; ++c) {
            int5 cc = {c, p, t, 0, 0};
            const int tid = s_i32_ld_g((__global__ int*)gen_addr(cc, cand_ids));
            float128 a0 = {0}, a1 = {0};
            int5 wc = {0, tid, 0, 0, 0};
            wc[0] = 0;   bfloat128 w0 = v_bf16_ld_tnsr_b(wc, head_w, SW_L0CS);
            wc[0] = 128; bfloat128 w1 = v_bf16_ld_tnsr_b(wc, head_w, SW_L0CS);
#pragma loop_unroll(1)
            for (int k = 0; k < 38; k += 2) {
                wc[0] = (k + 2) << 7; const bfloat128 wn0 = v_bf16_ld_tnsr_b(wc, head_w, SW_L0CS);
                wc[0] = (k + 3) << 7; const bfloat128 wn1 = v_bf16_ld_tnsr_b(wc, head_w, SW_L0CS);
                a0 = v_bf16_mac_acc32_b(h_loc[k],     w0, a0, 0);
                a1 = v_bf16_mac_acc32_b(h_loc[k + 1], w1, a1, 0);
                w0 = wn0;
                w1 = wn1;
            }
            a0 = v_bf16_mac_acc32_b(h_loc[38], w0, a0, 0);
            a1 = v_bf16_mac_acc32_b(h_loc[39], w1, a1, 0);

            const float64 sc = g2m_sum64((a0.v1 + a1.v1) + (a0.v2 + a1.v2));
            int5 lc = {tid, t, 0, 0, 0};
            v_f32_st_tnsr_partial(lc, logits, sc, 0, 0);

            const int64 tid_v = (int64)(tid + vocab_offset);
            if (c < 63) {
                const int64 slot_lane = (int64)(c + 1);
                rv = v_f32_sel_eq_i32_b(lane_id, slot_lane, sc, rv);
                ri = v_i32_sel_eq_i32_b(lane_id, slot_lane, tid_v, ri);
            }
            const float64 ov = bv;
            const int64 oi = bi;
            const int64 ti_eq = v_i32_sel_less_i32_b(tid_v, oi, tid_v, oi);
            const int64 bi_eq = v_i32_sel_eq_f32_b(sc, ov, ti_eq, oi);
            bv = v_f32_sel_grt_f32_b(sc, ov, sc, ov);
            bi = v_i32_sel_grt_f32_b(sc, ov, tid_v, bi_eq);
        }

        int5 ubc = {63, p, t, 0, 0};
        const float ub_p = as_float(s_i32_ld_g((__global__ int*)gen_addr(ubc, cand_ids)));
        rv = v_f32_sel_eq_i32_b(lane_id, 0, bv, rv);
        rv = v_f32_sel_eq_i32_b(lane_id, 63, (float64)ub_p, rv);
        ri = v_i32_sel_eq_i32_b(lane_id, 0, bi, ri);
        int5 oc = {0, p, t, 0, 0};
        v_f32_st_tnsr(oc, max_val, rv);
        v_i32_st_tnsr(oc, max_idx, ri);
    }
}
