// DSV4.1f 24-TPC Fused Rescaled Clamped SwiGLU * top_w + Dynamic Per-Row PoT FP8_143 Quant for Promoted HBM MoE!
// Direct local-expert variant of dsv41_moe_sram_swiglu_f8 (y_w13 indexed by local e rather than exp_meta).
// Reads e_base = exp_meta[192] so dyn_moe_exec / dyn_moe_exec_pipe remain 100% zero host-patching!
//
// Tensors (TPC dim 0 fastest):
//   y_w13       bf16 [2F, M_cap, E_slice]  (2F = 4608, 256-col interleaved)
//   c_scale_w13 bf16 [2F, E_all]           (exact matching 256-col interleave from dsv41_mxfp4_chan_scale)
//   exp_cnt     i32  [64, E_slice]
//   exp_tw      f32  [256, E_slice]
//   exp_sx      f32  [256, E_slice]
//   act_exp     u8   [F, M_cap, E_slice]   (F = 2304, natural FP8_143 for MME w2)
//   exp_as      f32  [64, 256, E_slice]    (per-row PoT scale for moe_mme_reduce_f8; 256B cacheline per m!)
//   exp_meta    i32  [384]                 (idx 256 = e_base = l * E_loc)
// Index space: [p_step * E_slice].
// Params: limit (10.0f), e_sub_off (0 or e_half), par_shift.
#include "g2m_math_gaudi2.h"

__local__ bfloat128 sw_buf[18];

static inline float64 swiglu64(float64 g, float64 u, float limit, float tw) {
    const float64 gc = v_f32_min_b(g, limit);
    const float64 uct = v_f32_min_b(v_f32_max_b(u, -limit), limit) * tw;
    return (gc * g2m_sigmoid(gc)) * uct;
}

static inline void run_mme_swiglu_row(int e, int g_e, int m, int NB, int has_tail64, int w13_hilo, int hilo, int use_wht64, float limit,
                                      tensor y_w13, tensor c_scale_w13, tensor exp_tw, tensor exp_sx,
                                      tensor act_exp, tensor exp_as) {
    int5 twc = {m, e, 0, 0, 0};
    const float tw = s_f32_ld_g((__global__ float*)gen_addr(twc, exp_tw));
    const float sx = s_f32_ld_g((__global__ float*)gen_addr(twc, exp_sx));

    float64 amax = 0.0f;
    int5 ich = {0, w13_hilo ? (m << 1) : m, e, 0, 0};
    int5 icl = {0, (m << 1) + 1, e, 0, 0};
    int5 csc = {0, g_e, 0, 0, 0};
    const float64 lo_s = 0.0625f;

    const int n_sb = (NB << 1) + has_tail64;
#pragma loop_unroll(1)
    for (int sb = 0; sb < n_sb; ++sb) {
        const int is_tail = (sb == (NB << 1));
        const int in0 = sb << 8;
        int5 ich0 = ich; ich0[0] = in0;
        int5 csc0 = csc; csc0[0] = in0;
        const bfloat128 yh0 = v_bf16_ld_tnsr_b(ich0, y_w13, SW_L0CS);
        const bfloat128 cs0 = v_bf16_ld_tnsr_b(csc0, c_scale_w13);
        bfloat128 yh1 = (bfloat128)0, cs1 = (bfloat128)0;
        if (!is_tail) {
            int5 ich1 = ich; ich1[0] = in0 + 128;
            int5 csc1 = csc; csc1[0] = in0 + 128;
            yh1 = v_bf16_ld_tnsr_b(ich1, y_w13, SW_L0CS);
            cs1 = v_bf16_ld_tnsr_b(csc1, c_scale_w13);
        }
        bfloat128 yl0 = (bfloat128)0, yl1 = (bfloat128)0;
        if (w13_hilo) {
            int5 icl0 = icl; icl0[0] = in0;
            yl0 = v_bf16_ld_tnsr_b(icl0, y_w13, SW_L0CS);
            if (!is_tail) {
                int5 icl1 = icl; icl1[0] = in0 + 128;
                yl1 = v_bf16_ld_tnsr_b(icl1, y_w13, SW_L0CS);
            }
        }
        float64_pair_t f0 = v_convert_bf16_to_f32_all_b(yh0);
        if (w13_hilo) {
            const float64_pair_t fl0 = v_convert_bf16_to_f32_all_b(yl0);
            f0.v1 = v_f32_mac_b(fl0.v1, lo_s, f0.v1);
            f0.v2 = v_f32_mac_b(fl0.v2, lo_s, f0.v2);
        }
        const float64_pair_t s0 = v_convert_bf16_to_f32_all_b(cs0);
        float64 o0 = swiglu64(f0.v1 * s0.v1 * sx, f0.v2 * s0.v2 * sx, limit, tw);
        if (use_wht64) o0 = g2m_wht64_f32(o0);
        amax = v_f32_max_b(amax, v_f32_abs_b(o0));

        float64 o1 = (float64)0.0f;
        if (!is_tail) {
            float64_pair_t f1 = v_convert_bf16_to_f32_all_b(yh1);
            if (w13_hilo) {
                const float64_pair_t fl1 = v_convert_bf16_to_f32_all_b(yl1);
                f1.v1 = v_f32_mac_b(fl1.v1, lo_s, f1.v1);
                f1.v2 = v_f32_mac_b(fl1.v2, lo_s, f1.v2);
            }
            const float64_pair_t s1 = v_convert_bf16_to_f32_all_b(cs1);
            o1 = swiglu64(f1.v1 * s1.v1 * sx, f1.v2 * s1.v2 * sx, limit, tw);
            if (use_wht64) o1 = g2m_wht64_f32(o1);
            amax = v_f32_max_b(amax, v_f32_abs_b(o1));
        }
        sw_buf[sb] = g2m_f32_pair_to_bf16_fast(o0, o1);
    }

    if (hilo) {
        const float64 row_max = g2m_max64(amax);
        const float64 scale_raw = v_f32_max_b(row_max, 1.0e-30f) * (1.0f / 240.0f);
        const float64 inv = v_f32_sel_leq_f32_b(row_max, 1.0e-30f, 0.0f, g2m_recip(scale_raw));
        const float64 scale = v_f32_sel_leq_f32_b(row_max, 1.0e-30f, 1.0f, scale_raw);
        int5 asc = {0, m, e, 0, 0};
        v_f32_st_tnsr(asc, exp_as, scale);

        int5 oc_hi = {0, m << 1, e, 0, 0};
        int5 oc_lo = {0, (m << 1) + 1, e, 0, 0};
#pragma loop_unroll(1)
        for (int b = 0; b < NB; ++b) {
            const int k0 = b << 8;
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(sw_buf[(b << 1) + 0]);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(sw_buf[(b << 1) + 1]);
            const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv, f1.v1 * inv, f1.v2 * inv);
            oc_hi[0] = k0;
            oc_lo[0] = k0;
            v_u8_st_tnsr(oc_hi, act_exp, hl.hi);
            v_u8_st_tnsr(oc_lo, act_exp, hl.lo);
        }
        if (has_tail64) {
            const int k0 = NB << 8;
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(sw_buf[NB << 1]);
            const g2m_u8_pair_t hl = g2m_f32_quad_to_f8_143_hilo(f0.v1 * inv, f0.v2 * inv, (float64)0.0f, (float64)0.0f);
            oc_hi[0] = k0; oc_lo[0] = k0;
            v_u8_st_tnsr_partial(oc_hi, act_exp, hl.hi, 63, 0);
            v_u8_st_tnsr_partial(oc_lo, act_exp, hl.lo, 63, 0);
        }
    } else {
        const g2m_f32_scale_t ps = g2m_exact_scale_f32_from_amax(g2m_max64(amax));
        int5 asc = {0, m, e, 0, 0};
        v_f32_st_tnsr(asc, exp_as, ps.scale);

        int5 oc = {0, m, e, 0, 0};
#pragma loop_unroll(1)
        for (int b = 0; b < NB; ++b) {
            oc[0] = b << 8;
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(sw_buf[(b << 1) + 0]);
            const float64_pair_t f1 = v_convert_bf16_to_f32_all_b(sw_buf[(b << 1) + 1]);
            v_u8_st_tnsr(oc, act_exp,
                         g2m_f32_quad_to_f8_143_sub_safe(f0.v1 * ps.inv, f0.v2 * ps.inv,
                                                         f1.v1 * ps.inv, f1.v2 * ps.inv));
        }
        if (has_tail64) {
            oc[0] = NB << 8;
            const float64_pair_t f0 = v_convert_bf16_to_f32_all_b(sw_buf[NB << 1]);
            v_u8_st_tnsr_partial(oc, act_exp,
                                 g2m_f32_pair_to_f8_143_lo128_sub_safe(f0.v1 * ps.inv, f0.v2 * ps.inv), 63, 0);
        }
    }
}

void main(tensor y_w13, tensor c_scale_w13, tensor exp_cnt, tensor exp_tw, tensor exp_sx,
          tensor act_exp, tensor exp_as, tensor exp_meta,
          float limit, int e_sub_off, int par_shift)
{
    int5 ebc = {256, 0, 0, 0, 0};
    const int e_base = s_i32_ld_g((__global__ int*)gen_addr(ebc, exp_meta)) + e_sub_off;

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int F = get_dim_size(act_exp, 0);
    const int E_slice = get_dim_size(act_exp, 2);
    const int NB = F >> 8;
    const int has_tail64 = ((F & 255) == 64) ? 1 : 0;
    if (NB > 9 || (NB == 9 && has_tail64)) return;
    const int hilo = (par_shift >> 8) & 1;
    const int w13_hilo = (par_shift >> 9) & 1;
    const int flat_mode = (par_shift >> 10) & 1;
    const int indirect_ge = (par_shift >> 11) & 1;
    const int use_wht64 = (par_shift >> G2M_SWIGLU_WHT64_BIT) & 1;
    const int p_sh_raw = par_shift & 0xff;
    const int p_sh = (p_sh_raw > 0) ? p_sh_raw : 0;
    const int p_step = 1 << p_sh;

    const int meta_base = (e_sub_off > 0) ? 128 : 0;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        int row = pp;
        int e = 0, g_e = 0, cnt = 0, m = 0;
        if (!flat_mode) {
            // Bijective (par, e) scatter across all 24 TPCs to eliminate hot-expert stragglers.
            const int par = pp & (p_step - 1);
            const int e_idx = pp >> p_sh;
            e = (E_slice <= 1) ? 0 : ((e_idx + par * 19) % E_slice);
            if (indirect_ge) {
                int5 gmc = {320 + e_sub_off + e, 0, 0, 0, 0};
                g_e = s_i32_ld_g((__global__ int*)gen_addr(gmc, exp_meta));
            } else {
                g_e = e_base + e;
            }
            int5 cc = {0, e, 0, 0, 0};
            cnt = s_i32_ld_g((__global__ int*)gen_addr(cc, exp_cnt));
            m = par;
        }
        for (;;) {
            if (flat_mode) {
                // Phase 8 W2.2: ONE L1-cached scalar load from compact exp_meta worklist (0 exp_cnt scanning)!
                if (row >= 128) break;
                int5 mc_f = {meta_base + row, 0, 0, 0, 0};
                const int em = s_i32_ld_g((__global__ int*)gen_addr(mc_f, exp_meta));
                if (em < 0) break;
                e = em >> 8;
                if (indirect_ge) {
                    int5 gmc = {320 + e_sub_off + e, 0, 0, 0, 0};
                    g_e = s_i32_ld_g((__global__ int*)gen_addr(gmc, exp_meta));
                } else {
                    g_e = e_base + e;
                }
                m = em & 0xff;
            } else {
                if (m >= cnt) break;
            }
            run_mme_swiglu_row(e, g_e, m, NB, has_tail64, w13_hilo, hilo, use_wht64, limit,
                               y_w13, c_scale_w13, exp_tw, exp_sx, act_exp, exp_as);
            if (flat_mode) row += 24;
            else m += p_step;
        }
    }
}
