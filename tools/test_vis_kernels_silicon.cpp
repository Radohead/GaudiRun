// SPDX-License-Identifier: Apache-2.0
// Stage 1 L1 Silicon Unit Test:
//   - CPU FP32 reference parity for all 5 generic 0-spill vision TPC kernels:
//       1) vis_qkv_bias_rope_hd64_gaudi2  (valid + non-divisible valid_n + NaN tail zero-fill)
//       2) vis_attn_out_bias_hd64_gaudi2  (apply_bias=0 and apply_bias=1, non-zero t_base)
//       3) vis_patch_unfold_3x3_gaudi2    (non-divisible n_vit_h/w % 3 != 0 + NaN pad-row zero-fill)
//       4) vis_bias_gelu_exact_gaudi2     (wide negative/zero/positive erf GELU sweep)
//       5) vis_bias_add_gaudi2            (dim=1024 and dim=5120)
//   - Plus dynamic S_b=8960 m5_vis_softmax_gaudi2, vliw bf16_rmsnorm(1024, 1e-6), bf16_silu_mul(2816)
//   - Plus 24.512 MiB (25,702,400 B) continuous DevVA H2D PDMA bandwidth & 2 MiB THP (0x1ffe1) check.
#include "g2m/direct_mme.hpp"
#include "g2m/graph.hpp"
#include "g2m/ops/kernel_cache.hpp"
#include "g2m/ops/standard_specs.hpp"
#include "g2m/plan_builder.hpp"
#include "g2m/pmmu_guards.hpp"
#include "g2m/runtime.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace g2m;

namespace {

inline uint16_t f32_to_bf16(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct ErrStats {
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    size_t non_finite = 0;
};

ErrStats compare_bf16_vs_f32(const std::vector<uint16_t>& got_bf16,
                             const std::vector<float>& ref_f32) {
    ErrStats st{};
    double num = 0.0, den = 0.0;
    const size_t n = std::min(got_bf16.size(), ref_f32.size());
    for (size_t i = 0; i < n; ++i) {
        const float g = bf16_to_f32(got_bf16[i]);
        const float r = ref_f32[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++st.non_finite;
            continue;
        }
        const double d = double(g) - double(r);
        num += d * d;
        den += double(r) * double(r);
        st.max_abs = std::max(st.max_abs, std::fabs(d));
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return st;
}

void run_single_tpc(DirectRuntime& rt, uint64_t isa,
                    std::span<const DirectTpcTensor> ts,
                    std::span<const uint32_t> srfs,
                    std::array<uint32_t, 5> grid, uint32_t split_dim, uint32_t tpcs,
                    const char* tag) {
    DirectPlan pl(rt);
    pl.set_prof_tag(tag);
    PlanBuilder pb(pl);
    pb.tpc(isa, ts, srfs, grid, split_dim, tpcs, SobHandle{}, SobHandle{}, 0xa);
    pl.prepare();
    DirectPlan* arr[1] = {&pl};
    rt.flush_patches(arr);
    rt.run_chain(arr);
}

bool check_pass(const char* name, const ErrStats& st, double max_rel_l2, double max_abs_lim) {
    const bool ok = (st.non_finite == 0) && (st.rel_l2 <= max_rel_l2) && (st.max_abs <= max_abs_lim);
    std::printf("  [%s] %-36s rel_l2=%.6f (<=%.4f) max_abs=%.6f (<=%.4f) non_finite=%zu\n",
                ok ? "PASS" : "FAIL", name, st.rel_l2, max_rel_l2, st.max_abs, max_abs_lim, st.non_finite);
    return ok;
}

bool test_vis_qkv_bias_rope_hd64(const Device& dev, DirectRuntime& rt, uint64_t isa, std::mt19937& rng) {
    std::printf("[test 1] vis_qkv_bias_rope_hd64_gaudi2 (valid + boundary + NaN tail zero)\n");
    constexpr uint32_t M = 256, N_max = 512, H = 16, HD = 64, R = 32;
    constexpr uint32_t t_base = 128, valid_n = 300;
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> ang_dist(-3.14159f, 3.14159f);

    std::vector<uint16_t> qkv(size_t(3072) * M), bias(3072);
    std::vector<float> cos_t(size_t(R) * M), sin_t(size_t(R) * M);
    for (auto& v : qkv) v = f32_to_bf16(dist(rng));
    for (auto& v : bias) v = f32_to_bf16(dist(rng) * 0.5f);
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t r = 0; r < R; ++r) {
            const float a = ang_dist(rng);
            cos_t[size_t(t) * R + r] = std::cos(a);
            sin_t[size_t(t) * R + r] = std::sin(a);
        }
    }

    const size_t qkv_b = qkv.size() * 2u;
    const size_t bias_b = bias.size() * 2u;
    const size_t cs_b = cos_t.size() * 4u;
    const size_t out_elems = size_t(H) * N_max * HD;
    const size_t out_b = out_elems * 2u;

    DeviceBuffer d_qkv(dev, qkv_b);
    DeviceBuffer d_bias(dev, bias_b);
    DeviceBuffer d_cos(dev, cs_b);
    DeviceBuffer d_sin(dev, cs_b);
    DeviceBuffer d_q(dev, out_b);
    DeviceBuffer d_k(dev, out_b);
    DeviceBuffer d_v(dev, out_b);

    // Pre-seed outputs with qNaN (0x7fc0) to prove kernel zeros tail rows [valid_n..t_base+M-1] cleanly.
    std::vector<uint16_t> nan_init(out_elems, 0x7fc0u);
    rt.pdma_h2d_sync(qkv.data(), d_qkv.address(), qkv_b);
    rt.pdma_h2d_sync(bias.data(), d_bias.address(), bias_b);
    rt.pdma_h2d_sync(cos_t.data(), d_cos.address(), cs_b);
    rt.pdma_h2d_sync(sin_t.data(), d_sin.address(), cs_b);
    rt.pdma_h2d_sync(nan_init.data(), d_q.address(), out_b);
    rt.pdma_h2d_sync(nan_init.data(), d_k.address(), out_b);
    rt.pdma_h2d_sync(nan_init.data(), d_v.address(), out_b);

    const DirectTpcTensor ts[7] = {
        tpc_tensor_2d(d_qkv.address(), DType::BF16, 3072u, M),
        tpc_tensor_1d(d_bias.address(), DType::BF16, 3072u),
        tpc_tensor_2d(d_cos.address(), DType::F32, R, M),
        tpc_tensor_2d(d_sin.address(), DType::F32, R, M),
        tpc_tensor_3d(d_q.address(), DType::BF16, HD, N_max, H),
        tpc_tensor_3d(d_k.address(), DType::BF16, HD, N_max, H),
        tpc_tensor_3d(d_v.address(), DType::BF16, HD, N_max, H),
    };
    const uint32_t srfs[2] = {t_base, valid_n};
    run_single_tpc(rt, isa, ts, srfs, {8u, M, 1u, 1u, 1u}, 1u, 24u, "test_vis_qkv_rope");

    std::vector<uint16_t> got_q(out_elems), got_k(out_elems), got_v(out_elems);
    rt.pdma_d2h_sync(d_q.address(), got_q.data(), out_b);
    rt.pdma_d2h_sync(d_k.address(), got_k.data(), out_b);
    rt.pdma_d2h_sync(d_v.address(), got_v.data(), out_b);

    std::vector<float> ref_q, ref_k, ref_v;
    std::vector<uint16_t> slice_q, slice_k, slice_v;
    size_t tail_nonzero = 0;
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t t = 0; t < M; ++t) {
            const uint32_t dst_t = t_base + t;
            for (uint32_t d = 0; d < HD; ++d) {
                const size_t oi = (size_t(h) * N_max + dst_t) * HD + d;
                if (dst_t >= valid_n) {
                    if (got_q[oi] != 0u || got_k[oi] != 0u || got_v[oi] != 0u) ++tail_nonzero;
                    continue;
                }
                const float c = cos_t[size_t(t) * R + (d % R)];
                const float s = sin_t[size_t(t) * R + (d % R)];
                const uint32_t d_sw = (d < R) ? (d + R) : (d - R);
                const float sgn = (d < R) ? -1.0f : 1.0f;

                auto get_lin = [&](uint32_t sec, uint32_t dd) {
                    const uint32_t col = sec * 1024u + h * HD + dd;
                    return bf16_to_f32(qkv[size_t(t) * 3072u + col]) + bf16_to_f32(bias[col]);
                };
                ref_q.push_back(get_lin(0, d) * c + sgn * get_lin(0, d_sw) * s);
                ref_k.push_back(get_lin(1, d) * c + sgn * get_lin(1, d_sw) * s);
                ref_v.push_back(get_lin(2, d));
                slice_q.push_back(got_q[oi]);
                slice_k.push_back(got_k[oi]);
                slice_v.push_back(got_v[oi]);
            }
        }
    }
    bool ok = true;
    ok &= check_pass("qkv_rope Q (valid rows)", compare_bf16_vs_f32(slice_q, ref_q), 1e-2, 5e-2);
    ok &= check_pass("qkv_rope K (valid rows)", compare_bf16_vs_f32(slice_k, ref_k), 1e-2, 5e-2);
    ok &= check_pass("qkv_rope V (valid rows)", compare_bf16_vs_f32(slice_v, ref_v), 1e-2, 5e-2);
    // Also test pure tail-zero pass (valid_n=300, t_base=300, M=128) over fresh qNaNs.
    std::vector<uint16_t> qkv_zero_check(out_elems, 0x7fc0u);
    rt.pdma_h2d_sync(qkv_zero_check.data(), d_q.address(), out_b);
    rt.pdma_h2d_sync(qkv_zero_check.data(), d_k.address(), out_b);
    rt.pdma_h2d_sync(qkv_zero_check.data(), d_v.address(), out_b);
    const DirectTpcTensor ts_tail[7] = {
        tpc_tensor_2d(d_qkv.address(), DType::BF16, 3072u, 128u),
        tpc_tensor_1d(d_bias.address(), DType::BF16, 3072u),
        tpc_tensor_2d(d_cos.address(), DType::F32, R, 128u),
        tpc_tensor_2d(d_sin.address(), DType::F32, R, 128u),
        tpc_tensor_3d(d_q.address(), DType::BF16, HD, N_max, H),
        tpc_tensor_3d(d_k.address(), DType::BF16, HD, N_max, H),
        tpc_tensor_3d(d_v.address(), DType::BF16, HD, N_max, H),
    };
    const uint32_t srfs_tail[2] = {300u, 300u};
    run_single_tpc(rt, isa, ts_tail, srfs_tail, {8u, 128u, 1u, 1u, 1u}, 1u, 24u, "test_vis_qkv_tail_zero");
    rt.pdma_d2h_sync(d_v.address(), got_v.data(), out_b);
    size_t tail_pass_nz = 0;
    for (uint32_t h = 0; h < H; ++h) {
        for (uint32_t t = 300u; t < 428u; ++t) {
            for (uint32_t d = 0; d < HD; ++d) {
                if (got_v[(size_t(h) * N_max + t) * HD + d] != 0u) ++tail_pass_nz;
            }
        }
    }
    const bool t_ok = (tail_nonzero == 0 && tail_pass_nz == 0);
    std::printf("  [%s] qkv_rope NaN tail zero-fill       in_tile_nz=%zu pure_tail_nz=%zu\n",
                t_ok ? "PASS" : "FAIL", tail_nonzero, tail_pass_nz);
    return ok && t_ok;
}

bool test_vis_attn_out_bias_hd64(const Device& dev, DirectRuntime& rt, uint64_t isa, std::mt19937& rng) {
    std::printf("[test 2] vis_attn_out_bias_hd64_gaudi2 (apply_bias=0 and 1, non-zero t_base)\n");
    constexpr uint32_t M = 128, N_max = 512, H = 16, HD = 64, t_base = 73;
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    std::vector<uint16_t> o_heads(size_t(H) * N_max * HD), bias(1024);
    for (auto& v : o_heads) v = f32_to_bf16(dist(rng));
    for (auto& v : bias) v = f32_to_bf16(dist(rng));

    DeviceBuffer d_oh(dev, o_heads.size() * 2u);
    DeviceBuffer d_b(dev, bias.size() * 2u);
    DeviceBuffer d_out(dev, size_t(1024) * M * 2u);
    rt.pdma_h2d_sync(o_heads.data(), d_oh.address(), o_heads.size() * 2u);
    rt.pdma_h2d_sync(bias.data(), d_b.address(), bias.size() * 2u);

    bool ok = true;
    for (int apply_bias : {0, 1}) {
        const DirectTpcTensor ts[3] = {
            tpc_tensor_3d(d_oh.address(), DType::BF16, HD, N_max, H),
            tpc_tensor_1d(d_b.address(), DType::BF16, 1024u),
            tpc_tensor_2d(d_out.address(), DType::BF16, 1024u, M),
        };
        const uint32_t srfs[2] = {t_base, uint32_t(apply_bias)};
        run_single_tpc(rt, isa, ts, srfs, {8u, M, 1u, 1u, 1u}, 1u, 24u, "test_vis_attn_out");
        std::vector<uint16_t> got(size_t(1024) * M);
        rt.pdma_d2h_sync(d_out.address(), got.data(), got.size() * 2u);
        std::vector<float> ref(got.size());
        for (uint32_t t = 0; t < M; ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                for (uint32_t d = 0; d < HD; ++d) {
                    const uint32_t col = h * HD + d;
                    float v = bf16_to_f32(o_heads[(size_t(h) * N_max + (t_base + t)) * HD + d]);
                    if (apply_bias) v += bf16_to_f32(bias[col]);
                    ref[size_t(t) * 1024u + col] = v;
                }
            }
        }
        const char* label = apply_bias ? "attn_out apply_bias=1" : "attn_out apply_bias=0";
        ok &= check_pass(label, compare_bf16_vs_f32(got, ref), apply_bias ? 1e-2 : 0.0, apply_bias ? 5e-2 : 0.0);
    }
    return ok;
}

bool test_vis_patch_unfold_3x3(const Device& dev, DirectRuntime& rt, uint64_t isa, std::mt19937& rng) {
    std::printf("[test 3] vis_patch_unfold_3x3_gaudi2 (non-divisible 3x3 + NaN pad zero)\n");
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    bool ok = true;
    struct Case { uint32_t vh, vw, lh, lw, lpad, n_vit_max, n_llm_max; const char* name; };
    const Case cases[2] = {
        {17, 23, 6, 8, 64, 512, 64, "unfold_3x3 17x23 (mod 3=2,2)"},
        {19, 16, 7, 6, 64, 512, 64, "unfold_3x3 19x16 (mod 3=1,1)"},
    };
    for (const auto& c : cases) {
        const uint32_t n_vit = c.vh * c.vw;
        std::vector<uint16_t> x(size_t(c.n_vit_max) * 1024u, 0x7fc0u);
        for (uint32_t i = 0; i < n_vit * 1024u; ++i) x[i] = f32_to_bf16(dist(rng));
        std::vector<uint16_t> nan_out(size_t(c.n_llm_max) * 9216u, 0x7fc0u);

        DeviceBuffer d_x(dev, x.size() * 2u);
        DeviceBuffer d_o(dev, nan_out.size() * 2u);
        rt.pdma_h2d_sync(x.data(), d_x.address(), x.size() * 2u);
        rt.pdma_h2d_sync(nan_out.data(), d_o.address(), nan_out.size() * 2u);

        const DirectTpcTensor ts[2] = {
            tpc_tensor_2d(d_x.address(), DType::BF16, 1024u, c.n_vit_max),
            tpc_tensor_2d(d_o.address(), DType::BF16, 9216u, c.n_llm_max),
        };
        const uint32_t srfs[5] = {c.vh, c.vw, c.lh, c.lw, c.lpad};
        run_single_tpc(rt, isa, ts, srfs, {c.n_llm_max, 1u, 1u, 1u, 1u}, 0u, 24u, "test_vis_unfold");

        std::vector<uint16_t> got(nan_out.size());
        rt.pdma_d2h_sync(d_o.address(), got.data(), got.size() * 2u);
        size_t mismatch = 0, non_finite = 0;
        const uint32_t n_valid = c.lh * c.lw;
        for (uint32_t idx = 0; idx < c.lpad; ++idx) {
            for (uint32_t kh = 0; kh < 3; ++kh) {
                for (uint32_t kw = 0; kw < 3; ++kw) {
                    const uint32_t slot = (kh * 3u + kw) * 1024u;
                    for (uint32_t d = 0; d < 1024u; ++d) {
                        uint16_t exp = 0u;
                        if (idx < n_valid) {
                            const uint32_t ih = idx / c.lw;
                            const uint32_t iw = idx % c.lw;
                            const uint32_t vh = ih * 3u + kh;
                            const uint32_t vw = iw * 3u + kw;
                            if (vh < c.vh && vw < c.vw) {
                                exp = x[size_t(vh * c.vw + vw) * 1024u + d];
                            }
                        }
                        const uint16_t g = got[size_t(idx) * 9216u + slot + d];
                        if (!std::isfinite(bf16_to_f32(g))) ++non_finite;
                        if (g != exp) ++mismatch;
                    }
                }
            }
        }
        const bool pass = (mismatch == 0 && non_finite == 0);
        std::printf("  [%s] %-36s bit_exact_mismatch=%zu non_finite=%zu\n",
                    pass ? "PASS" : "FAIL", c.name, mismatch, non_finite);
        ok &= pass;
    }
    return ok;
}

bool test_vis_bias_gelu_exact(const Device& dev, DirectRuntime& rt, uint64_t isa, std::mt19937& rng) {
    std::printf("[test 4] vis_bias_gelu_exact_gaudi2 (wide negative/zero/positive erf sweep)\n");
    constexpr uint32_t D = 5120, M = 64;
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    std::vector<uint16_t> x(size_t(D) * M), bias(D);
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t d = 0; d < D; ++d) {
            const float lin = -8.0f + 16.0f * (float(t * D + d) / float(M * D - 1));
            x[size_t(t) * D + d] = f32_to_bf16(lin);
        }
    }
    for (auto& v : bias) v = f32_to_bf16(dist(rng));

    DeviceBuffer d_x(dev, x.size() * 2u);
    DeviceBuffer d_b(dev, bias.size() * 2u);
    DeviceBuffer d_o(dev, x.size() * 2u);
    rt.pdma_h2d_sync(x.data(), d_x.address(), x.size() * 2u);
    rt.pdma_h2d_sync(bias.data(), d_b.address(), bias.size() * 2u);

    const DirectTpcTensor ts[3] = {
        tpc_tensor_2d(d_x.address(), DType::BF16, D, M),
        tpc_tensor_1d(d_b.address(), DType::BF16, D),
        tpc_tensor_2d(d_o.address(), DType::BF16, D, M),
    };
    run_single_tpc(rt, isa, ts, {}, {D / 128u, M, 1u, 1u, 1u}, 1u, 24u, "test_vis_gelu_exact");
    std::vector<uint16_t> got(x.size());
    rt.pdma_d2h_sync(d_o.address(), got.data(), got.size() * 2u);

    std::vector<float> ref(x.size());
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t d = 0; d < D; ++d) {
            const double v = double(bf16_to_f32(x[size_t(t) * D + d])) + double(bf16_to_f32(bias[d]));
            ref[size_t(t) * D + d] = float(0.5 * v * (1.0 + std::erf(v * kInvSqrt2)));
        }
    }
    return check_pass("vis_bias_gelu_exact [-8,+8]", compare_bf16_vs_f32(got, ref), 1e-2, 1e-1);
}

bool test_vis_bias_add(const Device& dev, DirectRuntime& rt, uint64_t isa, std::mt19937& rng) {
    std::printf("[test 5] vis_bias_add_gaudi2 (dim=1024 and dim=5120)\n");
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
    bool ok = true;
    for (uint32_t D : {1024u, 5120u}) {
        const uint32_t M = (D == 1024u) ? 256u : 64u;
        std::vector<uint16_t> x(size_t(D) * M), bias(D);
        for (auto& v : x) v = f32_to_bf16(dist(rng));
        for (auto& v : bias) v = f32_to_bf16(dist(rng));
        DeviceBuffer d_x(dev, x.size() * 2u);
        DeviceBuffer d_b(dev, bias.size() * 2u);
        DeviceBuffer d_o(dev, x.size() * 2u);
        rt.pdma_h2d_sync(x.data(), d_x.address(), x.size() * 2u);
        rt.pdma_h2d_sync(bias.data(), d_b.address(), bias.size() * 2u);
        const DirectTpcTensor ts[3] = {
            tpc_tensor_2d(d_x.address(), DType::BF16, D, M),
            tpc_tensor_1d(d_b.address(), DType::BF16, D),
            tpc_tensor_2d(d_o.address(), DType::BF16, D, M),
        };
        run_single_tpc(rt, isa, ts, {}, {D / 128u, M, 1u, 1u, 1u}, 1u, 24u, "test_vis_bias_add");
        std::vector<uint16_t> got(x.size());
        rt.pdma_d2h_sync(d_o.address(), got.data(), got.size() * 2u);
        std::vector<float> ref(x.size());
        for (uint32_t t = 0; t < M; ++t) {
            for (uint32_t d = 0; d < D; ++d) {
                ref[size_t(t) * D + d] = bf16_to_f32(x[size_t(t) * D + d]) + bf16_to_f32(bias[d]);
            }
        }
        const std::string lbl = "vis_bias_add dim=" + std::to_string(D);
        ok &= check_pass(lbl.c_str(), compare_bf16_vs_f32(got, ref), 1e-2, 1e-1);
    }
    return ok;
}

bool test_softmax_8960_and_vliw(const Device& dev, DirectRuntime& rt, uint64_t sm_isa,
                                uint64_t rms_isa, uint64_t silu_isa, std::mt19937& rng) {
    std::printf("[test 6] m5_vis_softmax(S_b=8960) + vliw rmsnorm(1024,1e-6) + vliw silu_mul(2816)\n");
    bool ok = true;
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // 6a: softmax S_b=8960, M_q=16 (fast check), HB=8, valid_N=8123, scale=0.125
    {
        constexpr uint32_t S_b = 8960u, M_q = 16u, HB = 8u, valid_N = 8123u;
        constexpr float scale = 0.125f;
        const size_t n = size_t(HB) * M_q * S_b;
        std::vector<float> sc(n);
        for (auto& v : sc) v = dist(rng);
        // Inject extreme values in masked region [valid_N..S_b-1] to verify masking.
        for (uint32_t h = 0; h < HB; ++h) {
            for (uint32_t q = 0; q < M_q; ++q) {
                for (uint32_t j = valid_N; j < S_b; ++j) {
                    sc[(size_t(h) * M_q + q) * S_b + j] = 1e4f;
                }
            }
        }
        DeviceBuffer d_sc(dev, n * 4u);
        DeviceBuffer d_pr(dev, n * 2u);
        rt.pdma_h2d_sync(sc.data(), d_sc.address(), n * 4u);
        const DirectTpcTensor ts[2] = {
            tpc_tensor_3d(d_sc.address(), DType::F32, S_b, M_q, HB),
            tpc_tensor_3d(d_pr.address(), DType::BF16, S_b, M_q, HB),
        };
        uint32_t scale_u = 0;
        std::memcpy(&scale_u, &scale, 4);
        const uint32_t srfs[2] = {scale_u, valid_N};
        run_single_tpc(rt, sm_isa, ts, srfs, {M_q, HB, 1u, 1u, 1u}, 0u, 24u, "test_sm_8960");
        std::vector<uint16_t> got(n);
        rt.pdma_d2h_sync(d_pr.address(), got.data(), n * 2u);

        std::vector<float> ref(n, 0.0f);
        size_t masked_nz = 0;
        for (uint32_t h = 0; h < HB; ++h) {
            for (uint32_t q = 0; q < M_q; ++q) {
                const size_t base = (size_t(h) * M_q + q) * S_b;
                double mx = -1e300;
                for (uint32_t j = 0; j < valid_N; ++j) mx = std::max(mx, double(sc[base + j]) * scale);
                double sum = 0.0;
                for (uint32_t j = 0; j < valid_N; ++j) sum += std::exp(double(sc[base + j]) * scale - mx);
                for (uint32_t j = 0; j < valid_N; ++j) ref[base + j] = float(std::exp(double(sc[base + j]) * scale - mx) / sum);
                for (uint32_t j = valid_N; j < S_b; ++j) {
                    if (got[base + j] != 0u) ++masked_nz;
                }
            }
        }
        ok &= check_pass("m5_vis_softmax S_b=8960 valid_N=8123", compare_bf16_vs_f32(got, ref), 1e-2, 1e-3);
        if (masked_nz != 0) {
            std::printf("  [FAIL] m5_vis_softmax masked_nz=%zu\n", masked_nz);
            ok = false;
        }
    }

    // 6b: vliw bf16_rmsnorm (dim=1024, M=256, eps=1e-6)
    {
        constexpr uint32_t D = 1024u, M = 256u;
        constexpr float eps = 1e-6f;
        std::vector<uint16_t> x(size_t(D) * M), w(D);
        for (auto& v : x) v = f32_to_bf16(dist(rng));
        for (auto& v : w) v = f32_to_bf16(0.5f + std::fabs(dist(rng)));
        DeviceBuffer d_x(dev, x.size() * 2u), d_w(dev, w.size() * 2u), d_o(dev, x.size() * 2u);
        rt.pdma_h2d_sync(x.data(), d_x.address(), x.size() * 2u);
        rt.pdma_h2d_sync(w.data(), d_w.address(), w.size() * 2u);
        const DirectTpcTensor ts[3] = {
            tpc_tensor_2d(d_x.address(), DType::BF16, D, M),
            tpc_tensor_1d(d_w.address(), DType::BF16, D),
            tpc_tensor_2d(d_o.address(), DType::BF16, D, M),
        };
        uint32_t eps_u = 0;
        std::memcpy(&eps_u, &eps, 4);
        run_single_tpc(rt, rms_isa, ts, std::span<const uint32_t>(&eps_u, 1), {M, 1u, 1u, 1u, 1u}, 0u, 24u, "test_vliw_rms");
        std::vector<uint16_t> got(x.size());
        rt.pdma_d2h_sync(d_o.address(), got.data(), got.size() * 2u);
        std::vector<float> ref(x.size());
        for (uint32_t t = 0; t < M; ++t) {
            double ss = 0.0;
            for (uint32_t d = 0; d < D; ++d) {
                const double v = bf16_to_f32(x[size_t(t) * D + d]);
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / double(D) + double(eps));
            for (uint32_t d = 0; d < D; ++d) {
                ref[size_t(t) * D + d] = float(double(bf16_to_f32(x[size_t(t) * D + d])) * inv * double(bf16_to_f32(w[d])));
            }
        }
        ok &= check_pass("vliw bf16_rmsnorm dim=1024 eps=1e-6", compare_bf16_vs_f32(got, ref), 1e-2, 5e-2);
    }

    // 6c: vliw bf16_silu_mul (inter=2816, M=256)
    {
        constexpr uint32_t I = 2816u, M = 256u;
        std::vector<uint16_t> gu(size_t(2u * I) * M);
        for (auto& v : gu) v = f32_to_bf16(dist(rng));
        DeviceBuffer d_gu(dev, gu.size() * 2u), d_o(dev, size_t(I) * M * 2u);
        rt.pdma_h2d_sync(gu.data(), d_gu.address(), gu.size() * 2u);
        const DirectTpcTensor ts[2] = {
            tpc_tensor_2d(d_gu.address(), DType::BF16, 2u * I, M),
            tpc_tensor_2d(d_o.address(), DType::BF16, I, M),
        };
        run_single_tpc(rt, silu_isa, ts, {}, {I / 128u, M, 1u, 1u, 1u}, 0u, 24u, "test_vliw_silu_mul");
        std::vector<uint16_t> got(size_t(I) * M);
        rt.pdma_d2h_sync(d_o.address(), got.data(), got.size() * 2u);
        std::vector<float> ref(got.size());
        for (uint32_t t = 0; t < M; ++t) {
            for (uint32_t d = 0; d < I; ++d) {
                const double g = bf16_to_f32(gu[size_t(t) * (2u * I) + d]);
                const double u = bf16_to_f32(gu[size_t(t) * (2u * I) + I + d]);
                ref[size_t(t) * I + d] = float((g / (1.0 + std::exp(-g))) * u);
            }
        }
        ok &= check_pass("vliw bf16_silu_mul inter=2816", compare_bf16_vs_f32(got, ref), 1e-2, 5e-2);
    }
    return ok;
}

bool test_thp_pdma_24mib(const Device& dev, DirectRuntime& rt) {
    std::printf("[test 7] 24.512 MiB (25,702,400 B) continuous DevVA H2D PDMA + 2 MiB THP check\n");
    constexpr size_t kLayerBytes = 25702400u;
    constexpr size_t kMapBytes = (kLayerBytes + kGaudi2HugePageBytes - 1u) & ~(kGaudi2HugePageBytes - 1u);
    void* raw = ::mmap(nullptr, kMapBytes + kGaudi2HugePageBytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (raw == MAP_FAILED) {
        std::printf("  [FAIL] mmap failed\n");
        return false;
    }
    const uintptr_t base_u = reinterpret_cast<uintptr_t>(raw);
    const uintptr_t aligned_u = (base_u + kGaudi2HugePageBytes - 1u) & ~(kGaudi2HugePageBytes - 1u);
    void* aligned_ptr = reinterpret_cast<void*>(aligned_u);
    (void)::madvise(aligned_ptr, kMapBytes, MADV_HUGEPAGE);
    uint8_t* bytes = static_cast<uint8_t*>(aligned_ptr);
    for (size_t i = 0; i < kMapBytes; i += 4096u) bytes[i] = uint8_t((i >> 12) & 0xffu);
    for (size_t i = 0; i < kLayerBytes; i += 1u) bytes[i] = uint8_t((i * 131u + 17u) & 0xffu);

    const uint64_t dev_va = rt.map_host_pcie(aligned_ptr, kMapBytes);
    const bool is_2m = is_hugepage_mapped(dev_va);
    const HostPcieMapStats st = rt.host_pcie_map_stats();

    DeviceBuffer dst(dev, kLayerBytes);
    // Warmup
    const DirectRuntime::PdmaDevVaXfer xfer{dev_va, dst.address(), uint32_t(kLayerBytes)};
    const uint32_t wc = rt.submit_pdma_h2d_devva_scatter(std::span<const DirectRuntime::PdmaDevVaXfer>(&xfer, 1));
    rt.wait_host_credits(wc);

    constexpr int kIters = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        const uint32_t c = rt.submit_pdma_h2d_devva_scatter(std::span<const DirectRuntime::PdmaDevVaXfer>(&xfer, 1));
        rt.wait_host_credits(c);
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double gb_s = (double(kLayerBytes) * double(kIters) / 1e9) / sec;
    const double avg_ms = (sec * 1e3) / double(kIters);

    std::vector<uint8_t> rb(kLayerBytes);
    rt.pdma_d2h_sync(dst.address(), rb.data(), kLayerBytes);
    const bool byte_ok = (std::memcmp(rb.data(), bytes, kLayerBytes) == 0);

    rt.unmap_host_pcie(dev_va);
    ::munmap(raw, kMapBytes + kGaudi2HugePageBytes);

    const bool ok = is_2m && st.fallbacks_4k == 0 && byte_ok;
    std::printf("  [%s] dev_va=0x%llx tag=0x%llx is_2m=%d fallbacks_4k=%llu byte_exact=%d avg_ms=%.3f bw=%.2f GB/s\n",
                ok ? "PASS" : "FAIL",
                static_cast<unsigned long long>(dev_va),
                static_cast<unsigned long long>(dev_va >> 47),
                int(is_2m),
                static_cast<unsigned long long>(st.fallbacks_4k),
                int(byte_ok),
                avg_ms, gb_s);
    return ok;
}

}  // namespace

int main() {
    DirectRuntime::ensure_scal_config();
    Device dev(0);
    Stream syn_st(dev);
    // G2-BUG-44: always run Synapse compute anchor before DirectRuntime.
    run_direct_anchor(dev, syn_st);
    DirectRuntime rt(dev);
    ops::VliwKernelCache vliw(rt);

    const std::string tdir = resolve_tpc_obj_dir("", "vis_qkv_bias_rope_hd64_gaudi2.o");
    const uint64_t isa_qkv = rt.load_tpc_elf(tdir + "/vis_qkv_bias_rope_hd64_gaudi2.o");
    const uint64_t isa_ao = rt.load_tpc_elf(tdir + "/vis_attn_out_bias_hd64_gaudi2.o");
    const uint64_t isa_unfold = rt.load_tpc_elf(tdir + "/vis_patch_unfold_3x3_gaudi2.o");
    const uint64_t isa_gelu = rt.load_tpc_elf(tdir + "/vis_bias_gelu_exact_gaudi2.o");
    const uint64_t isa_add = rt.load_tpc_elf(tdir + "/vis_bias_add_gaudi2.o");
    const uint64_t isa_sm = rt.load_tpc_elf(tdir + "/m5_vis_softmax_gaudi2.o");
    const uint64_t isa_rms = vliw.compile_or_get(ops::make_bf16_rmsnorm_spec());
    const uint64_t isa_silu = vliw.compile_or_get(ops::make_bf16_silu_mul_spec());

    std::mt19937 rng(20261226u);
    bool ok = true;
    ok &= test_vis_qkv_bias_rope_hd64(dev, rt, isa_qkv, rng);
    ok &= test_vis_attn_out_bias_hd64(dev, rt, isa_ao, rng);
    ok &= test_vis_patch_unfold_3x3(dev, rt, isa_unfold, rng);
    ok &= test_vis_bias_gelu_exact(dev, rt, isa_gelu, rng);
    ok &= test_vis_bias_add(dev, rt, isa_add, rng);
    ok &= test_softmax_8960_and_vliw(dev, rt, isa_sm, isa_rms, isa_silu, rng);
    ok &= test_thp_pdma_24mib(dev, rt);

    std::printf("[test_vis_kernels_silicon] OVERALL: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
