// SPDX-License-Identifier: Apache-2.0
// Mistral 5 MQA scaled causal/unmasked softmax (F32 scores -> BF16 probs, table-free, 0/0 VLM spill).
// Uses Apache-2.0 GaudiRT-inspired 4-way Estrin exp2 (M5_EXP2_NEG_F32_QUAD), L0D cache reuse,
// single-pass VRF/L0D fast paths for S=256/512 unmasked, 3-iter NR reciprocal, and causal tail skip.
// Tensors (dim 0 fastest):
//   scores_f32  f32  [S, NH=16, T]   (S % 128 == 0; mqa_kv_bucket in {256, 512, 1024, 2048})
//   pos0        i32  [1]
//   probs_bf16  bf16 [S, NH=16, T]
// Scalar params: scale (float, 1/sqrt(256)=0.0625f > 0), causal (int: 0=unmasked topk, 1=j <= pos0+t).
// Index space: [NH=16, T].
#include "m5_math_gaudi2.h"

#define M5_LOG2E_F32 1.4426950408889634f

// 4-way parallel Estrin degree-5 polynomial for 2^x (x <= 0, clamped at -126.0f), 0 LUT.
#define M5_EXP2_NEG_F32_QUAD(x0, x1, x2, x3, out0, out1, out2, out3) do { \
    float64 _t0 = v_f32_max_b((x0), -126.0f), _t1 = v_f32_max_b((x1), -126.0f); \
    float64 _t2 = v_f32_max_b((x2), -126.0f), _t3 = v_f32_max_b((x3), -126.0f); \
    int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
    int64 _n2 = v_convert_f32_to_i32_b(_t2, SW_RHNE), _n3 = v_convert_f32_to_i32_b(_t3, SW_RHNE); \
    float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, SW_RHNE); \
    float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, SW_RHNE); \
    float64 _f2 = _t2 - v_convert_i32_to_f32_b(_n2, SW_RHNE); \
    float64 _f3 = _t3 - v_convert_i32_to_f32_b(_n3, SW_RHNE); \
    _n0 = v_i32_shl_b(_n0, 23); _n1 = v_i32_shl_b(_n1, 23); \
    _n2 = v_i32_shl_b(_n2, 23); _n3 = v_i32_shl_b(_n3, 23); \
    float64 _s0 = _f0 * _f0, _s1 = _f1 * _f1, _s2 = _f2 * _f2, _s3 = _f3 * _f3; \
    float64 _a0 = v_f32_mac_b(_f0, 1.321867248e-03f, 9.671697938e-03f, 0); \
    float64 _a1 = v_f32_mac_b(_f1, 1.321867248e-03f, 9.671697938e-03f, 0); \
    float64 _a2 = v_f32_mac_b(_f2, 1.321867248e-03f, 9.671697938e-03f, 0); \
    float64 _a3 = v_f32_mac_b(_f3, 1.321867248e-03f, 9.671697938e-03f, 0); \
    float64 _b0 = v_f32_mac_b(_f0, 5.550892952e-02f, 2.402223800e-01f, 0); \
    float64 _b1 = v_f32_mac_b(_f1, 5.550892952e-02f, 2.402223800e-01f, 0); \
    float64 _b2 = v_f32_mac_b(_f2, 5.550892952e-02f, 2.402223800e-01f, 0); \
    float64 _b3 = v_f32_mac_b(_f3, 5.550892952e-02f, 2.402223800e-01f, 0); \
    float64 _p0 = v_f32_mac_b(_f0, 6.931468559e-01f, 1.0f, 0); \
    float64 _p1 = v_f32_mac_b(_f1, 6.931468559e-01f, 1.0f, 0); \
    float64 _p2 = v_f32_mac_b(_f2, 6.931468559e-01f, 1.0f, 0); \
    float64 _p3 = v_f32_mac_b(_f3, 6.931468559e-01f, 1.0f, 0); \
    _b0 = v_f32_mac_b(_s0, _a0, _b0, 0); _b1 = v_f32_mac_b(_s1, _a1, _b1, 0); \
    _b2 = v_f32_mac_b(_s2, _a2, _b2, 0); _b3 = v_f32_mac_b(_s3, _a3, _b3, 0); \
    _p0 = v_f32_mac_b(_s0, _b0, _p0, 0); _p1 = v_f32_mac_b(_s1, _b1, _p1, 0); \
    _p2 = v_f32_mac_b(_s2, _b2, _p2, 0); _p3 = v_f32_mac_b(_s3, _b3, _p3, 0); \
    (out0) = (float64)v_i32_add_b((int64)_p0, _n0); \
    (out1) = (float64)v_i32_add_b((int64)_p1, _n1); \
    (out2) = (float64)v_i32_add_b((int64)_p2, _n2); \
    (out3) = (float64)v_i32_add_b((int64)_p3, _n3); \
} while (0)

#define M5_EXP2_NEG_F32_PAIR(x0, x1, out0, out1) do { \
    float64 _t0 = v_f32_max_b((x0), -126.0f), _t1 = v_f32_max_b((x1), -126.0f); \
    int64 _n0 = v_convert_f32_to_i32_b(_t0, SW_RHNE), _n1 = v_convert_f32_to_i32_b(_t1, SW_RHNE); \
    float64 _f0 = _t0 - v_convert_i32_to_f32_b(_n0, SW_RHNE); \
    float64 _f1 = _t1 - v_convert_i32_to_f32_b(_n1, SW_RHNE); \
    _n0 = v_i32_shl_b(_n0, 23); _n1 = v_i32_shl_b(_n1, 23); \
    float64 _s0 = _f0 * _f0, _s1 = _f1 * _f1; \
    float64 _a0 = v_f32_mac_b(_f0, 1.321867248e-03f, 9.671697938e-03f, 0); \
    float64 _a1 = v_f32_mac_b(_f1, 1.321867248e-03f, 9.671697938e-03f, 0); \
    float64 _b0 = v_f32_mac_b(_f0, 5.550892952e-02f, 2.402223800e-01f, 0); \
    float64 _b1 = v_f32_mac_b(_f1, 5.550892952e-02f, 2.402223800e-01f, 0); \
    float64 _p0 = v_f32_mac_b(_f0, 6.931468559e-01f, 1.0f, 0); \
    float64 _p1 = v_f32_mac_b(_f1, 6.931468559e-01f, 1.0f, 0); \
    _b0 = v_f32_mac_b(_s0, _a0, _b0, 0); _b1 = v_f32_mac_b(_s1, _a1, _b1, 0); \
    _p0 = v_f32_mac_b(_s0, _b0, _p0, 0); _p1 = v_f32_mac_b(_s1, _b1, _p1, 0); \
    (out0) = (float64)v_i32_add_b((int64)_p0, _n0); \
    (out1) = (float64)v_i32_add_b((int64)_p1, _n1); \
} while (0)

static inline float64 m5_recip_nr3(float64 x) {
    float64 r = as_float64((int64)0x7ef127ea - as_int64(x));
    r = v_f32_mac_b(r, 1.0f - x * r, r);
    r = v_f32_mac_b(r, 1.0f - x * r, r);
    r = v_f32_mac_b(r, 1.0f - x * r, r);
    return r;
}

static inline float64 m5_max64_tree(float64 v) {
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
    v = v_f32_max_b(v, v_f32_mov_group_b(v, 0xffffffff, 63, 0));
    const float64 a = v_f32_max_b(v_f32_shuffle_b(v, (uchar256)0x80, 0, v), v_f32_shuffle_b(v, (uchar256)0x81, 0, v));
    const float64 b = v_f32_max_b(v_f32_shuffle_b(v, (uchar256)0x82, 0, v), v_f32_shuffle_b(v, (uchar256)0x83, 0, v));
    const float64 c = v_f32_max_b(v_f32_shuffle_b(v, (uchar256)0x84, 0, v), v_f32_shuffle_b(v, (uchar256)0x85, 0, v));
    const float64 d = v_f32_max_b(v_f32_shuffle_b(v, (uchar256)0x86, 0, v), v_f32_shuffle_b(v, (uchar256)0x87, 0, v));
    return v_f32_max_b(v_f32_max_b(a, b), v_f32_max_b(c, d));
}

void main(tensor scores_f32, tensor pos0, tensor probs_bf16, float scale, int causal)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int S = get_dim_size(scores_f32, 0);

    int5 pc = {0, 0, 0, 0, 0};
    const int p0 = s_i32_ld_g((__global__ int*)gen_addr(pc, pos0));
    const float scale_l2 = scale * M5_LOG2E_F32;
    const float neg_scale_l2 = -scale_l2;
    const float neg_big = -1.0e30f;

    // Fast path: S == 256 unmasked -> 4 VRF regs + QUAD Estrin (1 HBM read, 1 exp pass, 0/0 spill).
    if (S == 256 && !causal) {
        for (int t = start[1]; t < end[1]; ++t) {
            for (int h = start[0]; h < end[0]; ++h) {
                float64 v0 = v_f32_ld_tnsr_b((int5){0,   h, t, 0, 0}, scores_f32, SW_L0CS);
                float64 v1 = v_f32_ld_tnsr_b((int5){64,  h, t, 0, 0}, scores_f32, SW_L0CS);
                float64 v2 = v_f32_ld_tnsr_b((int5){128, h, t, 0, 0}, scores_f32, SW_L0CS);
                float64 v3 = v_f32_ld_tnsr_b((int5){192, h, t, 0, 0}, scores_f32, SW_L0CS);
                const float64 nrm = v_f32_mul_b(m5_max64_tree(v_f32_max_b(v_f32_max_b(v0, v1), v_f32_max_b(v2, v3))), neg_scale_l2);
                M5_EXP2_NEG_F32_QUAD(v_f32_mac_b(v0, scale_l2, nrm, 0), v_f32_mac_b(v1, scale_l2, nrm, 0),
                                     v_f32_mac_b(v2, scale_l2, nrm, 0), v_f32_mac_b(v3, scale_l2, nrm, 0),
                                     v0, v1, v2, v3);
                const float64 tot = g2m_sum64((v0 + v1) + (v2 + v3));
                const float64 inv_sum = v_f32_sel_grt_f32_b(tot, 0.0f, m5_recip_nr3(tot), 0.0f);
                v_bf16_st_tnsr((int5){0,   h, t, 0, 0}, probs_bf16, convert_float128_to_bfloat128((float128){v0 * inv_sum, v1 * inv_sum}, SW_LINEAR | SW_RHNE));
                v_bf16_st_tnsr((int5){128, h, t, 0, 0}, probs_bf16, convert_float128_to_bfloat128((float128){v2 * inv_sum, v3 * inv_sum}, SW_LINEAR | SW_RHNE));
            }
        }
        return;
    }

    // General / S=1024,2048 / causal path: L0D-cached 4-vec QUAD Estrin + NR3 recip + causal tail skip (0/0 spill).
    const int64 ilanes = (int64)read_lane_id_4b_b();
    for (int t = start[1]; t < end[1]; ++t) {
        const int lim = causal ? s_i32_min(S, s_i32_max(0, p0 + t + 1)) : S;
        const int is_masked = (causal != 0) && (lim < S);
        const int c_hi256 = is_masked ? s_i32_min(S, ((lim + 255) >> 8) << 8) : S;
        const int full_end = is_masked ? ((lim >> 8) << 8) : (S & ~255);
        for (int h = start[0]; h < end[0]; ++h) {
            if (is_masked && lim <= 0) {
                for (int c = 0; c < S; c += 128) v_bf16_st_tnsr((int5){c, h, t, 0, 0}, probs_bf16, (bfloat128)0);
                continue;
            }
            float64 m0 = -1.0e38f, m1 = -1.0e38f;
            float64 m2 = -1.0e38f, m3 = -1.0e38f;
            int c = 0;
            for (; c < full_end; c += 256) {
                m0 = v_f32_max_b(m0, v_f32_ld_tnsr_b((int5){c,       h, t, 0, 0}, scores_f32));
                m1 = v_f32_max_b(m1, v_f32_ld_tnsr_b((int5){c + 64,  h, t, 0, 0}, scores_f32));
                m2 = v_f32_max_b(m2, v_f32_ld_tnsr_b((int5){c + 128, h, t, 0, 0}, scores_f32));
                m3 = v_f32_max_b(m3, v_f32_ld_tnsr_b((int5){c + 192, h, t, 0, 0}, scores_f32));
            }
            for (; c < c_hi256; c += 64) {
                float64 v = v_f32_ld_tnsr_b((int5){c, h, t, 0, 0}, scores_f32);
                if (is_masked) v = v_f32_sel_less_i32_b(ilanes + c, lim, v, neg_big);
                m0 = v_f32_max_b(m0, v);
            }
            const float64 nrm = v_f32_mul_b(m5_max64_tree(v_f32_max_b(v_f32_max_b(m0, m1), v_f32_max_b(m2, m3))), neg_scale_l2);

            float64 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            c = 0;
            for (; c < full_end; c += 256) {
                float64 v0 = v_f32_ld_tnsr_b((int5){c,       h, t, 0, 0}, scores_f32);
                float64 v1 = v_f32_ld_tnsr_b((int5){c + 64,  h, t, 0, 0}, scores_f32);
                float64 v2 = v_f32_ld_tnsr_b((int5){c + 128, h, t, 0, 0}, scores_f32);
                float64 v3 = v_f32_ld_tnsr_b((int5){c + 192, h, t, 0, 0}, scores_f32);
                float64 e0, e1, e2, e3;
                M5_EXP2_NEG_F32_QUAD(v_f32_mac_b(v0, scale_l2, nrm, 0), v_f32_mac_b(v1, scale_l2, nrm, 0),
                                     v_f32_mac_b(v2, scale_l2, nrm, 0), v_f32_mac_b(v3, scale_l2, nrm, 0),
                                     e0, e1, e2, e3);
                s0 += e0; s1 += e1; s2 += e2; s3 += e3;
            }
            for (; c < c_hi256; c += 128) {
                float64 v0 = v_f32_ld_tnsr_b((int5){c,      h, t, 0, 0}, scores_f32);
                float64 v1 = v_f32_ld_tnsr_b((int5){c + 64, h, t, 0, 0}, scores_f32);
                float64 e0, e1;
                M5_EXP2_NEG_F32_PAIR(v_f32_mac_b(v0, scale_l2, nrm, 0), v_f32_mac_b(v1, scale_l2, nrm, 0), e0, e1);
                if (is_masked) {
                    e0 = v_f32_sel_less_i32_b(ilanes + c,      lim, e0, 0.0f);
                    e1 = v_f32_sel_less_i32_b(ilanes + c + 64, lim, e1, 0.0f);
                }
                s0 += e0; s1 += e1;
            }
            const float64 tot = g2m_sum64((s0 + s1) + (s2 + s3));
            const float64 inv_sum = v_f32_sel_grt_f32_b(tot, 0.0f, m5_recip_nr3(tot), 0.0f);

            c = 0;
            for (; c < full_end; c += 256) {
                float64 v0 = v_f32_ld_tnsr_b((int5){c,       h, t, 0, 0}, scores_f32, SW_L0CS);
                float64 v1 = v_f32_ld_tnsr_b((int5){c + 64,  h, t, 0, 0}, scores_f32, SW_L0CS);
                float64 v2 = v_f32_ld_tnsr_b((int5){c + 128, h, t, 0, 0}, scores_f32, SW_L0CS);
                float64 v3 = v_f32_ld_tnsr_b((int5){c + 192, h, t, 0, 0}, scores_f32, SW_L0CS);
                float64 e0, e1, e2, e3;
                M5_EXP2_NEG_F32_QUAD(v_f32_mac_b(v0, scale_l2, nrm, 0), v_f32_mac_b(v1, scale_l2, nrm, 0),
                                     v_f32_mac_b(v2, scale_l2, nrm, 0), v_f32_mac_b(v3, scale_l2, nrm, 0),
                                     e0, e1, e2, e3);
                v_bf16_st_tnsr((int5){c,       h, t, 0, 0}, probs_bf16, convert_float128_to_bfloat128((float128){e0 * inv_sum, e1 * inv_sum}, SW_LINEAR | SW_RHNE));
                v_bf16_st_tnsr((int5){c + 128, h, t, 0, 0}, probs_bf16, convert_float128_to_bfloat128((float128){e2 * inv_sum, e3 * inv_sum}, SW_LINEAR | SW_RHNE));
            }
            for (; c < c_hi256; c += 128) {
                float64 v0 = v_f32_ld_tnsr_b((int5){c,      h, t, 0, 0}, scores_f32, SW_L0CS);
                float64 v1 = v_f32_ld_tnsr_b((int5){c + 64, h, t, 0, 0}, scores_f32, SW_L0CS);
                float64 e0, e1;
                M5_EXP2_NEG_F32_PAIR(v_f32_mac_b(v0, scale_l2, nrm, 0), v_f32_mac_b(v1, scale_l2, nrm, 0), e0, e1);
                e0 *= inv_sum; e1 *= inv_sum;
                if (is_masked) {
                    e0 = v_f32_sel_less_i32_b(ilanes + c,      lim, e0, 0.0f);
                    e1 = v_f32_sel_less_i32_b(ilanes + c + 64, lim, e1, 0.0f);
                }
                v_bf16_st_tnsr((int5){c, h, t, 0, 0}, probs_bf16, convert_float128_to_bfloat128((float128){e0, e1}, SW_LINEAR | SW_RHNE));
            }
            for (; c < S; c += 128) v_bf16_st_tnsr((int5){c, h, t, 0, 0}, probs_bf16, (bfloat128)0);
        }
    }
}
