// SPDX-License-Identifier: Apache-2.0
// Mistral 5 Rolling-SRAM MXFP4 -> BF16 weight dequantizer (LUT-free 5-op ASH -> FP8_143 + UE8M0+6).
// Because pack_mistral5_g2w.py stores weights with interleave256_cols, v_convert_f8_to_bf16_all_b yields
// linear [n0..n0+127] (.v1) and [n0+128..n0+255] (.v2) with ZERO shuffle and ZERO transpose -> MME tb=false!
// 4-row lookahead + cross-block prefetch over 24 TPCs (supports wave_cnt up to 12 for TP1/TP2/TP4).
// Tensors (dim 0 fastest):
//   w         u8   [N, K/2, L*E]   (28 trunk MoE layers packed contiguously; MTP.L0 kept separate)
//   bs        u8   [N, K/32, L*E]
//   exp_ids   i32  [528]
//   sram_out  bf16 [N, K, W_cap]
//   cur_layer i32  [1]             (4 B HBM scalar selecting trunk MoE layer in [0..L-1])
// Scalar params:
//   SRF 0: int wave_base
//   SRF 1: int wave_cnt
//   SRF 2: int experts_per_layer   (512 -> cur_e = layer * 512 + e <= 14,335)
// Index space: [24] (1D across 24 TPCs).
#include "m5_math_gaudi2.h"

#define M5_DEQ_EMIT_PAIR(B0, B1, K0) do { \
        const char256 ws0_ = *((char256*)&(B0)); \
        const char256 ws1_ = *((char256*)&(B1)); \
        const char256 ah0_ = v_i8_ash_b(ws0_, (char)-2, 0); \
        const char256 al0_ = v_i8_ash_b(ws0_ << 4, (char)-2, 0); \
        const char256 ah1_ = v_i8_ash_b(ws1_, (char)-2, 0); \
        const char256 al1_ = v_i8_ash_b(ws1_ << 4, (char)-2, 0); \
        const uchar256 lo0_ = *((uchar256*)&al0_) & (uchar256)0x9c; \
        const uchar256 hi0_ = *((uchar256*)&ah0_) & (uchar256)0x9c; \
        const uchar256 lo1_ = *((uchar256*)&al1_) & (uchar256)0x9c; \
        const uchar256 hi1_ = *((uchar256*)&ah1_) & (uchar256)0x9c; \
        const bfloat128_pair_t pl0_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo0_)); \
        const bfloat128_pair_t ph0_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi0_)); \
        const bfloat128_pair_t pl1_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&lo1_)); \
        const bfloat128_pair_t ph1_ = v_convert_f8_to_bf16_all_b(*((minifloat256*)&hi1_)); \
        o0[1] = (K0);     o1[1] = (K0);     v_bf16_st_tnsr(o0, sram_out, pl0_.v1 * s0); v_bf16_st_tnsr(o1, sram_out, pl0_.v2 * s1); \
        o0[1] = (K0) + 1; o1[1] = (K0) + 1; v_bf16_st_tnsr(o0, sram_out, ph0_.v1 * s0); v_bf16_st_tnsr(o1, sram_out, ph0_.v2 * s1); \
        o0[1] = (K0) + 2; o1[1] = (K0) + 2; v_bf16_st_tnsr(o0, sram_out, pl1_.v1 * s0); v_bf16_st_tnsr(o1, sram_out, pl1_.v2 * s1); \
        o0[1] = (K0) + 3; o1[1] = (K0) + 3; v_bf16_st_tnsr(o0, sram_out, ph1_.v1 * s0); v_bf16_st_tnsr(o1, sram_out, ph1_.v2 * s1); \
    } while (0)

void main(tensor w, tensor bs, tensor exp_ids, tensor sram_out, tensor cur_layer,
          int wave_base, int wave_cnt, int experts_per_layer)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(w, 0) >> 8;
    const int KB = get_dim_size(bs, 1);  // K / 32
    const int NG_KB = NG * KB;
    const int B = (wave_cnt > 12) ? 12 : wave_cnt;
    if (B <= 0 || NG_KB <= 0) return;

    const int5 lc = {0, 0, 0, 0, 0};
    const int layer = s_i32_ld_g((__global__ int*)gen_addr(lc, cur_layer));
    const int layer_e_off = layer * experts_per_layer;

    int e_arr[12];
    int b_arr[12];
    int valid_B = 0;
    for (int b = 0; b < B; ++b) {
        int5 ec = {wave_base + b, 0, 0, 0, 0};
        const int e = s_i32_ld_g((__global__ int*)gen_addr(ec, exp_ids));
        if (e >= 0) {
            e_arr[valid_B] = layer_e_off + e;
            b_arr[valid_B] = b;
            ++valid_B;
        }
    }
    if (valid_B == 0) return;

    const int n_tpc = 24;
    const int total = valid_B * NG_KB;
    const int per = (total + n_tpc - 1) / n_tpc;

    for (int tid = start[0]; tid < end[0]; ++tid) {
        const int wi0 = tid * per;
        int wi1 = wi0 + per;
        if (wi1 > total) wi1 = total;
        if (wi0 >= wi1) continue;

        int bi = wi0 / NG_KB;
        const int rem = wi0 - bi * NG_KB;
        int g = rem / KB;
        int kb = rem - g * KB;

        int cur_e = e_arr[bi];
        int cur_b = b_arr[bi];
        int cur_n0 = g << 8;
        int cur_rbase = kb << 4;

        // Prime cross-block pipeline: issue bs + first 4 weight rows together
        int5 bc0 = {cur_n0, kb, cur_e, 0, 0};
        uchar256 bs_cur = v_u8_ld_tnsr_b(bc0, bs, SW_L0CS);
        int5 wc0 = {cur_n0, cur_rbase, cur_e, 0, 0};
        uchar256 b0 = v_u8_ld_tnsr_b(wc0, w, SW_L0CS);
        wc0[1] = cur_rbase + 1; uchar256 b1 = v_u8_ld_tnsr_b(wc0, w, SW_L0CS);
        wc0[1] = cur_rbase + 2; uchar256 b2 = v_u8_ld_tnsr_b(wc0, w, SW_L0CS);
        wc0[1] = cur_rbase + 3; uchar256 b3 = v_u8_ld_tnsr_b(wc0, w, SW_L0CS);

        #pragma loop_unroll(1)
        for (int wi = wi0; wi < wi1; ++wi) {
            const ushort128 bu = *((ushort128*)&bs_cur);
            const ushort128 s0_bits = (bu & (unsigned short)0x00ff) << 7;
            const ushort128 s1_bits = (bu & (unsigned short)0xff00) >> 1;
            const bfloat128 s0 = *((bfloat128*)&s0_bits);
            const bfloat128 s1 = *((bfloat128*)&s1_bits);

            int5 wc = {cur_n0, 0, cur_e, 0, 0};
            int5 o0 = {cur_n0, 0, cur_b, 0, 0};
            int5 o1 = {cur_n0 + 128, 0, cur_b, 0, 0};

            // Rows 0..7 (4-row lookahead, loop_unroll(1) -> zero VLM spills)
            #pragma loop_unroll(1)
            for (int s = 0; s < 8; s += 4) {
                wc[1] = cur_rbase + s + 4; const uchar256 t0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = cur_rbase + s + 5; const uchar256 t1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                M5_DEQ_EMIT_PAIR(b0, b1, (cur_rbase + s) << 1);
                b0 = t0; b1 = t1;
                wc[1] = cur_rbase + s + 6; const uchar256 t2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                wc[1] = cur_rbase + s + 7; const uchar256 t3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
                M5_DEQ_EMIT_PAIR(b2, b3, (cur_rbase + s + 2) << 1);
                b2 = t2; b3 = t3;
            }

            // Advance (bi, g, kb) for next block (clamp on final iter -> branchless cross-block prefetch)
            if (wi + 1 < wi1) {
                if (++kb == KB) {
                    kb = 0;
                    if (++g == NG) {
                        g = 0;
                        ++bi;
                    }
                }
            }
            const int next_e = e_arr[bi];
            const int next_b = b_arr[bi];
            const int next_n0 = g << 8;
            const int next_rbase = kb << 4;

            // Rows 8..15 overlapped with prefetching next block's bs + rows 0..3
            wc[1] = cur_rbase + 12; const uchar256 t0 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = cur_rbase + 13; const uchar256 t1 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            int5 nbc = {next_n0, kb, next_e, 0, 0};
            const uchar256 bs_next = v_u8_ld_tnsr_b(nbc, bs, SW_L0CS);
            M5_DEQ_EMIT_PAIR(b0, b1, (cur_rbase + 8) << 1);

            wc[1] = cur_rbase + 14; const uchar256 t2 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            wc[1] = cur_rbase + 15; const uchar256 t3 = v_u8_ld_tnsr_b(wc, w, SW_L0CS);
            int5 nwc = {next_n0, next_rbase, next_e, 0, 0};
            const uchar256 nb0 = v_u8_ld_tnsr_b(nwc, w, SW_L0CS);
            nwc[1] = next_rbase + 1; const uchar256 nb1 = v_u8_ld_tnsr_b(nwc, w, SW_L0CS);
            M5_DEQ_EMIT_PAIR(b2, b3, (cur_rbase + 10) << 1);

            nwc[1] = next_rbase + 2; const uchar256 nb2 = v_u8_ld_tnsr_b(nwc, w, SW_L0CS);
            nwc[1] = next_rbase + 3; const uchar256 nb3 = v_u8_ld_tnsr_b(nwc, w, SW_L0CS);
            M5_DEQ_EMIT_PAIR(t0, t1, (cur_rbase + 12) << 1);
            M5_DEQ_EMIT_PAIR(t2, t3, (cur_rbase + 14) << 1);

            bs_cur = bs_next;
            b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
            cur_e = next_e; cur_b = next_b; cur_n0 = next_n0; cur_rbase = next_rbase;
        }
    }
}
#undef M5_DEQ_EMIT_PAIR
