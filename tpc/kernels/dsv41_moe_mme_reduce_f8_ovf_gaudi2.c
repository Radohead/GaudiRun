// DSV4.1f Fused 24-TPC Rescaled F32 Reduce + Conditional Overflow Accumulate for C1 Zero-Bounce BF16 MoE Down!
// Combines dsv41_moe_mme_reduce_f8 (f32_out=0, accum=0) + dsv41_moe_reduce_ovf into one TPC grid (~18 us saved).
// Wave 4B Blade 5-1: Eliminates all blocking scalar s_f32_ld_g on exp_as (non-blocking L2-cached
// v_f32_ld_tnsr_partial_b + single-VRF as_pack broadcast), caches per-token metadata across g-slices
// (t != cached_t), and batches parallel idx_local/ovf_idx loads with active-only tok_em/exp_meta loads
// (compact loop tuned for C1 Zero-Bounce SRAM-MoE; 0/0 VLM spills, 0 s_f32_ld_g, 0 leaf-loop ld_g, 0-ULP bit-exact).
//
// Tensors (TPC dim 0 fastest):
//   0: y_w2       bf16 [H, M_cap, E_loc]   (H = 5120, 256-col interleaved)
//   1: c_scale_w2 bf16 [H, E_all]          (exact matching 256-col interleave from dsv41_mxfp4_chan_scale)
//   2: exp_as     f32  [64, 256, E_loc]    (per-row PoT scale from dsv41_moe_sram_swiglu_f8)
//   3: idx_local  i32  [J, TG]
//   4: tok_em     i32  [64, J, TG]         (lane 0 = (e << 8) | m)
//   5: y_out      bf16/f32 [H, TG]        (natural order BF16, or F32 [even64, odd64] when f32_out=1)
//   6: exp_meta   i32  [384]               (exp_meta[e] when indirect_ge=1; idx 256 = fallback e_base)
//   7: y_grp      bf16 [H, J, TG]          (overflow expert outputs from mxfp4_vmoe[_f8]_dn)
//   8: ovf_idx    i32  [J, TG]             (>= 0 if overflow expert active, -1 otherwise)
//   9: ovf_meta   i32  [64]                (lane 0 = num_ovf_groups)
// Index space: [TG << g_shift]. Params: g_shift (bits 0..7=g_sh, 8=accum, 9=hilo, 10=f32_out, 11=indirect_ge), e_base.
#include "g2m_math_gaudi2.h"

static inline float64 mmro_bcast_lane0(float64 raw) {
    const float64 dg = v_f32_mov_dual_group_all_b(raw, 0xffffffff, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    return v_f32_shuffle_b(dg, (uchar256)0x80, 0, dg);
}

static inline float64 mmro_ld_exp_as_bcast(tensor exp_as, int m, int e) {
    int5 asc = {0, m, e, 0, 0};
    return mmro_bcast_lane0(v_f32_ld_tnsr_partial_b(asc, exp_as, 0, 0));
}

void main(tensor y_w2, tensor c_scale_w2, tensor exp_as, tensor idx_local, tensor tok_em, tensor y_out,
          tensor exp_meta, tensor y_grp, tensor ovf_idx, tensor ovf_meta, int g_shift, int e_base)
{
    const int indirect_ge = (g_shift >> 11) & 1;
    int eb = e_base;
    if (!indirect_ge && eb < 0) {
        int5 ebc = {256, 0, 0, 0, 0};
        eb = s_i32_ld_g((__global__ int*)gen_addr(ebc, exp_meta));
    }
    int5 omc = {0, 0, 0, 0, 0};
    const int has_ovf = (s_i32_ld_g((__global__ int*)gen_addr(omc, ovf_meta)) > 0);

    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const int NG = get_dim_size(y_out, 0) >> 8;  // 20
    const int JJ = get_dim_size(idx_local, 0);   // 6
    const int f32_out = (g_shift >> 10) & 1;
    const int hilo = (g_shift >> 9) & 1;
    const int accum = (g_shift >> 8) & 1;
    const int g_sh = ((g_shift & 0xff) > 0) ? (g_shift & 0xff) : 0;
    const int n_gsl = 1 << g_sh;
    const int g_mask = n_gsl - 1;
    const int g_blk = (NG + n_gsl - 1) >> g_sh;
    const int64 lane_g0 = (int64)read_lane_id_4b_b() & 7;

    int cached_t = -1;
    int e_act[6];
    int ge_act[6];
    int m_act[6];
    int n_act = 0;
    int j_ovf[6];
    int n_ovf = 0;
    float64 as_pack = (float64)0.0f;

    for (int pp = start[0]; pp < end[0]; ++pp) {
        const int t = pp >> g_sh;
        const int sl = pp & g_mask;
        const int g_beg = sl * g_blk;
        const int g_end_raw = g_beg + g_blk;
        const int g_end = (g_end_raw < NG) ? g_end_raw : NG;
        if (g_beg >= g_end) continue;

        if (t != cached_t) {
            cached_t = t;
            n_act = 0;
            n_ovf = 0;
            if (JJ == 6) {
                // Batch the 6 contiguous idx_local[0..5, t] loads (single 24B cacheline!), then load
                // tok_em[0, j, t] ONLY for active slots il >= 0 (avoids up to 6 wasted 256B cacheline
                // misses per inactive slot on EP4/EP8!).
                int5 ic0 = {0, t, 0, 0, 0}, ic1 = {1, t, 0, 0, 0}, ic2 = {2, t, 0, 0, 0};
                int5 ic3 = {3, t, 0, 0, 0}, ic4 = {4, t, 0, 0, 0}, ic5 = {5, t, 0, 0, 0};
                int il_v[6];
                il_v[0] = s_i32_ld_g((__global__ int*)gen_addr(ic0, idx_local));
                il_v[1] = s_i32_ld_g((__global__ int*)gen_addr(ic1, idx_local));
                il_v[2] = s_i32_ld_g((__global__ int*)gen_addr(ic2, idx_local));
                il_v[3] = s_i32_ld_g((__global__ int*)gen_addr(ic3, idx_local));
                il_v[4] = s_i32_ld_g((__global__ int*)gen_addr(ic4, idx_local));
                il_v[5] = s_i32_ld_g((__global__ int*)gen_addr(ic5, idx_local));
#pragma clang loop unroll(disable)
                for (int j = 0; j < 6; ++j) {
                    if (il_v[j] < 0) continue;
                    int5 tmc = {0, j, t, 0, 0};
                    const int em = s_i32_ld_g((__global__ int*)gen_addr(tmc, tok_em));
                    if (em < 0) continue;
                    e_act[n_act] = em >> 8;
                    m_act[n_act] = em & 0xff;
                    ++n_act;
                }
                if (has_ovf) {
                    int ov_a[6];
                    ov_a[0] = s_i32_ld_g((__global__ int*)gen_addr(ic0, ovf_idx));
                    ov_a[1] = s_i32_ld_g((__global__ int*)gen_addr(ic1, ovf_idx));
                    ov_a[2] = s_i32_ld_g((__global__ int*)gen_addr(ic2, ovf_idx));
                    ov_a[3] = s_i32_ld_g((__global__ int*)gen_addr(ic3, ovf_idx));
                    ov_a[4] = s_i32_ld_g((__global__ int*)gen_addr(ic4, ovf_idx));
                    ov_a[5] = s_i32_ld_g((__global__ int*)gen_addr(ic5, ovf_idx));
#pragma clang loop unroll(disable)
                    for (int j = 0; j < 6; ++j) {
                        if (ov_a[j] >= 0) j_ovf[n_ovf++] = j;
                    }
                }
            } else {
#pragma loop_unroll(1)
                for (int j = 0; j < JJ; ++j) {
                    int5 ic = {j, t, 0, 0, 0};
                    if (s_i32_ld_g((__global__ int*)gen_addr(ic, idx_local)) < 0) continue;
                    int5 tmc = {0, j, t, 0, 0};
                    const int em = s_i32_ld_g((__global__ int*)gen_addr(tmc, tok_em));
                    if (em < 0) continue;
                    if (n_act < 6) {
                        e_act[n_act] = em >> 8;
                        m_act[n_act] = em & 0xff;
                        ++n_act;
                    }
                }
                if (has_ovf) {
#pragma loop_unroll(1)
                    for (int j = 0; j < JJ; ++j) {
                        int5 ovc = {j, t, 0, 0, 0};
                        if (s_i32_ld_g((__global__ int*)gen_addr(ovc, ovf_idx)) >= 0) {
                            if (n_ovf < 6) j_ovf[n_ovf++] = j;
                        }
                    }
                }
            }

            // Phase 2a: Resolve global expert index ge_act[a] (pure scalar, separated from vector loads).
            if (indirect_ge) {
#pragma loop_unroll(1)
                for (int a = 0; a < n_act; ++a) {
                    int5 mc = {e_act[a], 0, 0, 0, 0};
                    ge_act[a] = s_i32_ld_g((__global__ int*)gen_addr(mc, exp_meta));
                }
            } else {
#pragma loop_unroll(1)
                for (int a = 0; a < n_act; ++a) {
                    ge_act[a] = eb + e_act[a];
                }
            }
            // Phase 2b: Non-blocking L2-cached vector exp_as loads packed into single VRF as_pack (0 ld_g!).
            as_pack = (float64)0.0f;
#pragma loop_unroll(1)
            for (int a = 0; a < n_act; ++a) {
                const float64 as_v = mmro_ld_exp_as_bcast(exp_as, m_act[a], e_act[a]);
                as_pack = v_f32_sel_eq_i32_b(lane_g0, a, as_v, as_pack);
            }
        }

#define G2M_RED_STORE_BF16_OVF(SA0, SA1, SB0, SB1) do { \
        if (f32_out) { \
            float64_pair_t out0_ = g2m_nat_to_eo((SA0), (SA1)); \
            float64_pair_t out1_ = g2m_nat_to_eo((SB0), (SB1)); \
            if (n_ovf > 0) { \
                for (int ovk_ = 0; ovk_ < n_ovf; ++ovk_) { \
                    int5 ygc_ = {n0, j_ovf[ovk_], t, 0, 0}; \
                    const float64_pair_t f0_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ygc_, y_grp, SW_L0CS)); \
                    ygc_[0] = n0 + 128; \
                    const float64_pair_t f1_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ygc_, y_grp, SW_L0CS)); \
                    out0_.v1 += f0_.v1; out0_.v2 += f0_.v2; \
                    out1_.v1 += f1_.v1; out1_.v2 += f1_.v2; \
                } \
            } \
            if (accum) { \
                oc[0] = n0;       out0_.v1 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
                oc[0] = n0 + 64;  out0_.v2 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
                oc[0] = n0 + 128; out1_.v1 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
                oc[0] = n0 + 192; out1_.v2 += v_f32_ld_tnsr_b(oc, y_out, SW_L0CS); \
            } \
            oc[0] = n0;       v_f32_st_tnsr(oc, y_out, out0_.v1); \
            oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, out0_.v2); \
            oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, out1_.v1); \
            oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, out1_.v2); \
        } else if (n_ovf == 0 && !accum) { \
            oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast((SA0), (SA1))); \
            oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, g2m_f32_pair_to_bf16_fast((SB0), (SB1))); \
        } else { \
            float64_pair_t out0_ = v_convert_bf16_to_f32_all_b(g2m_f32_pair_to_bf16_fast((SA0), (SA1))); \
            float64_pair_t out1_ = v_convert_bf16_to_f32_all_b(g2m_f32_pair_to_bf16_fast((SB0), (SB1))); \
            if (n_ovf > 0) { \
                for (int ovk_ = 0; ovk_ < n_ovf; ++ovk_) { \
                    int5 ygc_ = {n0, j_ovf[ovk_], t, 0, 0}; \
                    const float64_pair_t f0_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ygc_, y_grp, SW_L0CS)); \
                    ygc_[0] = n0 + 128; \
                    const float64_pair_t f1_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ygc_, y_grp, SW_L0CS)); \
                    out0_.v1 += f0_.v1; out0_.v2 += f0_.v2; \
                    out1_.v1 += f1_.v1; out1_.v2 += f1_.v2; \
                } \
                if (accum) { \
                    out0_ = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(out0_)); \
                    out1_ = v_convert_bf16_to_f32_all_b(v_convert_f32_to_bf16_all_b(out1_)); \
                } \
            } \
            if (accum) { \
                oc[0] = n0; \
                const float64_pair_t p0_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS)); \
                oc[0] = n0 + 128; \
                const float64_pair_t p1_ = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(oc, y_out, SW_L0CS)); \
                out0_.v1 += p0_.v1; out0_.v2 += p0_.v2; \
                out1_.v1 += p1_.v1; out1_.v2 += p1_.v2; \
            } \
            oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(out0_)); \
            oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, v_convert_f32_to_bf16_all_b(out1_)); \
        } \
    } while (0)

        if (n_act == 0) {
            int5 oc = {0, t, 0, 0, 0};
            if (n_ovf > 0) {
                const float64 zf = (float64)0.0f;
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    G2M_RED_STORE_BF16_OVF(zf, zf, zf, zf);
                }
            } else if (!accum) {
                if (f32_out) {
                    const float64 zf = (float64)0.0f;
                    for (int g = g_beg; g < g_end; ++g) {
                        const int n0 = g << 8;
                        oc[0] = n0;       v_f32_st_tnsr(oc, y_out, zf);
                        oc[0] = n0 + 64;  v_f32_st_tnsr(oc, y_out, zf);
                        oc[0] = n0 + 128; v_f32_st_tnsr(oc, y_out, zf);
                        oc[0] = n0 + 192; v_f32_st_tnsr(oc, y_out, zf);
                    }
                } else {
                    const bfloat128 z = (bfloat128)0;
                    for (int g = g_beg; g < g_end; ++g) {
                        const int n0 = g << 8;
                        oc[0] = n0;       v_bf16_st_tnsr(oc, y_out, z);
                        oc[0] = n0 + 128; v_bf16_st_tnsr(oc, y_out, z);
                    }
                }
            }
        } else if (hilo) {
            const float64 lo_s = 0.0625f;
            int5 oc = {0, t, 0, 0, 0};
            if (n_act == 1) {
                const int ge0 = ge_act[0];
                const float64 as0 = v_f32_shuffle_b(as_pack, (uchar256)0x80, 0, as_pack);
                int5 ych = {0, m_act[0] << 1, e_act[0], 0, 0};
                int5 ycl = {0, (m_act[0] << 1) + 1, e_act[0], 0, 0};
                int5 cc  = {0, ge0, 0, 0, 0};
#pragma loop_unroll(1)
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    ych[0] = n0; ycl[0] = n0; cc[0] = n0;
                    const float64_pair_t fha = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2, SW_L0CS));
                    const float64_pair_t fla = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2, SW_L0CS));
                    const float64_pair_t sa  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    const float64 sa0 = (fha.v1 + fla.v1 * lo_s) * sa.v1 * as0;
                    const float64 sb0 = (fha.v2 + fla.v2 * lo_s) * sa.v2 * as0;

                    ych[0] = n0 + 128; ycl[0] = n0 + 128; cc[0] = n0 + 128;
                    const float64_pair_t fhb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2, SW_L0CS));
                    const float64_pair_t flb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2, SW_L0CS));
                    const float64_pair_t sb  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    const float64 sa1 = (fhb.v1 + flb.v1 * lo_s) * sb.v1 * as0;
                    const float64 sb1 = (fhb.v2 + flb.v2 * lo_s) * sb.v2 * as0;

                    G2M_RED_STORE_BF16_OVF(sa0, sa1, sb0, sb1);
                }
            } else {
                // Keep compact loop structure matching b03fcb7 (avoids +5.9 KiB .text bloat & +19% cycle regression
                // on C1 Zero-Bounce SRAM-MoE where y_w2 is tiny/L2-resident and g_end-g_beg == 5!).
#pragma loop_unroll(1)
                for (int g = g_beg; g < g_end; ++g) {
                    const int n0 = g << 8;
                    float64 sa0 = 0.0f, sb0 = 0.0f, sa1 = 0.0f, sb1 = 0.0f;
#pragma loop_unroll(1)
                    for (int a = 0; a < n_act; ++a) {
                        const uchar256 am = (uchar256)(unsigned char)(0x80 + a);
                        const float64 asa = v_f32_shuffle_b(as_pack, am, 0, as_pack);
                        int5 ych = {n0, m_act[a] << 1, e_act[a], 0, 0};
                        int5 ycl = {n0, (m_act[a] << 1) + 1, e_act[a], 0, 0};
                        int5 cc  = {n0, ge_act[a], 0, 0, 0};
                        const float64_pair_t fha = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2, SW_L0CS));
                        const float64_pair_t fla = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2, SW_L0CS));
                        const float64_pair_t sa  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                        sa0 += (fha.v1 + fla.v1 * lo_s) * sa.v1 * asa;
                        sb0 += (fha.v2 + fla.v2 * lo_s) * sa.v2 * asa;

                        ych[0] = n0 + 128; ycl[0] = n0 + 128; cc[0] = n0 + 128;
                        const float64_pair_t fhb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ych, y_w2, SW_L0CS));
                        const float64_pair_t flb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(ycl, y_w2, SW_L0CS));
                        const float64_pair_t sb  = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                        sa1 += (fhb.v1 + flb.v1 * lo_s) * sb.v1 * asa;
                        sb1 += (fhb.v2 + flb.v2 * lo_s) * sb.v2 * asa;
                    }
                    G2M_RED_STORE_BF16_OVF(sa0, sa1, sb0, sb1);
                }
            }
        } else if (n_act == 1) {
            const int ge0 = ge_act[0];
            const float64 as0 = v_f32_shuffle_b(as_pack, (uchar256)0x80, 0, as_pack);
            int5 yc = {g_beg << 8, m_act[0], e_act[0], 0, 0};
            int5 cc = {g_beg << 8, ge0, 0, 0, 0};
            int5 oc = {0, t, 0, 0, 0};
            bfloat128 xa = v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS);
            bfloat128 ca = v_bf16_ld_tnsr_b(cc, c_scale_w2);
            yc[0] = (g_beg << 8) + 128;
            cc[0] = (g_beg << 8) + 128;
            bfloat128 xb = v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS);
            bfloat128 cb = v_bf16_ld_tnsr_b(cc, c_scale_w2);
#pragma loop_unroll(1)
            for (int g = g_beg; g < g_end; ++g) {
                bfloat128 nxa = xa, nxb = xb, nca = ca, ncb = cb;
                if (g + 1 < g_end) {
                    const int n1 = (g + 1) << 8;
                    yc[0] = n1;       nxa = v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS);
                    cc[0] = n1;       nca = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                    yc[0] = n1 + 128; nxb = v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS);
                    cc[0] = n1 + 128; ncb = v_bf16_ld_tnsr_b(cc, c_scale_w2);
                }
                const float64_pair_t fa = v_convert_bf16_to_f32_all_b(xa);
                const float64_pair_t sa = v_convert_bf16_to_f32_all_b(ca);
                const float64_pair_t fb = v_convert_bf16_to_f32_all_b(xb);
                const float64_pair_t sb = v_convert_bf16_to_f32_all_b(cb);
                const int n0 = g << 8;
                const float64 sa0 = fa.v1 * (sa.v1 * as0);
                const float64 sb0 = fa.v2 * (sa.v2 * as0);
                const float64 sa1 = fb.v1 * (sb.v1 * as0);
                const float64 sb1 = fb.v2 * (sb.v2 * as0);
                G2M_RED_STORE_BF16_OVF(sa0, sa1, sb0, sb1);
                xa = nxa; xb = nxb;
                ca = nca; cb = ncb;
            }
        } else if (n_act == 2) {
            const float64 as0 = v_f32_shuffle_b(as_pack, (uchar256)0x80, 0, as_pack);
            const float64 as1 = v_f32_shuffle_b(as_pack, (uchar256)0x81, 0, as_pack);
            const int g0 = g_beg << 8;
            int5 oc  = {0, t, 0, 0, 0};
            int5 yc0 = {g0, m_act[0], e_act[0], 0, 0};
            int5 cc0 = {g0, ge_act[0], 0, 0, 0};
            int5 yc1 = {g0, m_act[1], e_act[1], 0, 0};
            int5 cc1 = {g0, ge_act[1], 0, 0, 0};
            bfloat128 p0a = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
            bfloat128 c0a = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
            bfloat128 p1a = v_bf16_ld_tnsr_b(yc1, y_w2, SW_L0CS);
            bfloat128 c1a = v_bf16_ld_tnsr_b(cc1, c_scale_w2);
            yc0[0] = g0 + 128; cc0[0] = g0 + 128;
            yc1[0] = g0 + 128; cc1[0] = g0 + 128;
            bfloat128 p0b = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
            bfloat128 c0b = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
            bfloat128 p1b = v_bf16_ld_tnsr_b(yc1, y_w2, SW_L0CS);
            bfloat128 c1b = v_bf16_ld_tnsr_b(cc1, c_scale_w2);
#pragma loop_unroll(1)
            for (int g = g_beg; g < g_end; ++g) {
                const int n0 = g << 8;
                const float64_pair_t f0a = v_convert_bf16_to_f32_all_b(p0a);
                const float64_pair_t s0a = v_convert_bf16_to_f32_all_b(c0a);
                const float64_pair_t f0b = v_convert_bf16_to_f32_all_b(p0b);
                const float64_pair_t s0b = v_convert_bf16_to_f32_all_b(c0b);
                if (g + 1 < g_end) {
                    const int n1 = (g + 1) << 8;
                    yc0[0] = n1;       p0a = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
                    cc0[0] = n1;       c0a = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
                    yc0[0] = n1 + 128; p0b = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
                    cc0[0] = n1 + 128; c0b = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
                }
                float64 sa0 = f0a.v1 * (s0a.v1 * as0);
                float64 sb0 = f0a.v2 * (s0a.v2 * as0);
                float64 sa1 = f0b.v1 * (s0b.v1 * as0);
                float64 sb1 = f0b.v2 * (s0b.v2 * as0);

                const float64_pair_t f1a = v_convert_bf16_to_f32_all_b(p1a);
                const float64_pair_t s1a = v_convert_bf16_to_f32_all_b(c1a);
                const float64_pair_t f1b = v_convert_bf16_to_f32_all_b(p1b);
                const float64_pair_t s1b = v_convert_bf16_to_f32_all_b(c1b);
                if (g + 1 < g_end) {
                    const int n1 = (g + 1) << 8;
                    yc1[0] = n1;       p1a = v_bf16_ld_tnsr_b(yc1, y_w2, SW_L0CS);
                    cc1[0] = n1;       c1a = v_bf16_ld_tnsr_b(cc1, c_scale_w2);
                    yc1[0] = n1 + 128; p1b = v_bf16_ld_tnsr_b(yc1, y_w2, SW_L0CS);
                    cc1[0] = n1 + 128; c1b = v_bf16_ld_tnsr_b(cc1, c_scale_w2);
                }
                sa0 = v_f32_mac_b(f1a.v1, s1a.v1 * as1, sa0);
                sb0 = v_f32_mac_b(f1a.v2, s1a.v2 * as1, sb0);
                sa1 = v_f32_mac_b(f1b.v1, s1b.v1 * as1, sa1);
                sb1 = v_f32_mac_b(f1b.v2, s1b.v2 * as1, sb1);
                G2M_RED_STORE_BF16_OVF(sa0, sa1, sb0, sb1);
            }
        } else {
            int5 oc = {0, t, 0, 0, 0};
            const int g0 = g_beg << 8;
            int5 yc0 = {g0, m_act[0], e_act[0], 0, 0};
            int5 cc0 = {g0, ge_act[0], 0, 0, 0};
            bfloat128 p0a = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
            bfloat128 c0a = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
            yc0[0] = g0 + 128; cc0[0] = g0 + 128;
            bfloat128 p0b = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
            bfloat128 c0b = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
            const float64 as0 = v_f32_shuffle_b(as_pack, (uchar256)0x80, 0, as_pack);
#pragma loop_unroll(1)
            for (int g = g_beg; g < g_end; ++g) {
                const int n0 = g << 8;
                const float64_pair_t f0a = v_convert_bf16_to_f32_all_b(p0a);
                const float64_pair_t s0a = v_convert_bf16_to_f32_all_b(c0a);
                const float64_pair_t f0b = v_convert_bf16_to_f32_all_b(p0b);
                const float64_pair_t s0b = v_convert_bf16_to_f32_all_b(c0b);
                float64 sa0 = f0a.v1 * (s0a.v1 * as0);
                float64 sb0 = f0a.v2 * (s0a.v2 * as0);
                float64 sa1 = f0b.v1 * (s0b.v1 * as0);
                float64 sb1 = f0b.v2 * (s0b.v2 * as0);

#pragma loop_unroll(1)
                for (int a = 1; a < n_act; ++a) {
                    const uchar256 am = (uchar256)(unsigned char)(0x80 + a);
                    const float64 asa = v_f32_shuffle_b(as_pack, am, 0, as_pack);
                    int5 yc = {n0, m_act[a], e_act[a], 0, 0};
                    int5 cc = {n0, ge_act[a], 0, 0, 0};
                    const float64_pair_t fa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS));
                    const float64_pair_t sa = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    yc[0] = n0 + 128; cc[0] = n0 + 128;
                    const float64_pair_t fb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(yc, y_w2, SW_L0CS));
                    const float64_pair_t sb = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(cc, c_scale_w2));
                    sa0 = v_f32_mac_b(fa.v1, sa.v1 * asa, sa0);
                    sb0 = v_f32_mac_b(fa.v2, sa.v2 * asa, sb0);
                    sa1 = v_f32_mac_b(fb.v1, sb.v1 * asa, sa1);
                    sb1 = v_f32_mac_b(fb.v2, sb.v2 * asa, sb1);
                }
                if (g + 1 < g_end) {
                    const int n1 = (g + 1) << 8;
                    yc0[0] = n1;       p0a = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
                    cc0[0] = n1;       c0a = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
                    yc0[0] = n1 + 128; p0b = v_bf16_ld_tnsr_b(yc0, y_w2, SW_L0CS);
                    cc0[0] = n1 + 128; c0b = v_bf16_ld_tnsr_b(cc0, c_scale_w2);
                }
                G2M_RED_STORE_BF16_OVF(sa0, sa1, sb0, sb1);
            }
        }
#undef G2M_RED_STORE_BF16_OVF
    }
}
