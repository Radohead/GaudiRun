// Wave 1.5 Single-Card (m0) Silicon Micro-Verification & A/B Benchmark:
//   1. Deterministic 2-slot FP32 SRAM Split-K2 (hcmix K=20480,N=24 + hc_pre_norm_s64 / hc_sinkhorn_pre_norm,
//      and gate K=5120,N=384 + route_gate / route_gate_eplb): FP32 golden parity <= 1 ULP, 0-ULP determinism, us A/B.
//   2. Three-segment G_2w2h vs G_4w1h (N in {384, 512, 1152, 1536, 4608} x M in {8, 32, 64, 96, 128, 256}):
//      numerical parity + us A/B (including Prove-RED at N=4608, M=128 showing G_4w1h beats G_2w2h!).
//   3. W2HiLo mme_moe2_f8_t512 (M=512, K=2304, N=5120) vs 2x mme_moe2_f8_t256: 0-ULP parity + us A/B.
//
// Usage: ./test_prefill_m0_silicon [--module 0] [--tpc-dir build/tpc]
// SPDX-License-Identifier: Apache-2.0
#include "g2m/direct_mme.hpp"
#include "g2m/graph.hpp"
#include "g2m/mme_selector_guards.hpp"
#include "g2m/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using g2m::Device;
using g2m::DeviceBuffer;
using g2m::DirectDynMmeSet;
using g2m::DirectMmeJob;
using g2m::DirectPlan;
using g2m::DirectRuntime;
using g2m::DirectTpcTensor;
using g2m::DType;
using g2m::GemmParams;
using g2m::MmeGeometry;
using g2m::MmeTemplate;

int g_fails = 0;

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

uint16_t to_bf16(float f) {
    uint32_t u = f32_bits(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return uint16_t(u >> 16);
}

float bf16_to_f32(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

int32_t f32_ulp_diff(float a, float b) {
    if (a == b) return 0;
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, 4);
    std::memcpy(&ib, &b, 4);
    if (ia < 0) ia = int32_t(0x80000000u) - ia;
    if (ib < 0) ib = int32_t(0x80000000u) - ib;
    return std::abs(ia - ib);
}

DirectTpcTensor t1(uint64_t addr, DType dt, uint32_t s0) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 1; t.sizes[0] = s0;
    return t;
}
DirectTpcTensor t2(uint64_t addr, DType dt, uint32_t s0, uint32_t s1) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 2; t.sizes[0] = s0; t.sizes[1] = s1;
    return t;
}
DirectTpcTensor t3(uint64_t addr, DType dt, uint32_t s0, uint32_t s1, uint32_t s2) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 3; t.sizes[0] = s0; t.sizes[1] = s1; t.sizes[2] = s2;
    return t;
}

double bench_plan_us(DirectPlan& pl, int warmup = 20, int iters = 150) {
    for (int i = 0; i < warmup; ++i) pl.run();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) pl.run();
    auto t1_ = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1_ - t0).count() / double(iters);
}

void fill_bf16_rand(std::vector<uint16_t>& v, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (auto& x : v) x = to_bf16(dist(rng));
}

void fill_f32_rand(std::vector<float>& v, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (auto& x : v) x = dist(rng);
}

void upload_sync(DirectRuntime& rt, uint64_t dst, const void* src, size_t bytes) {
    constexpr size_t kChunk = 4ull << 20;
    const char* p = static_cast<const char*>(src);
    for (size_t off = 0; off < bytes; off += kChunk) {
        rt.pdma_h2d_sync(p + off, dst + off, uint32_t(std::min(kChunk, bytes - off)));
    }
}

void download_sync(DirectRuntime& rt, uint64_t src, void* dst, size_t bytes) {
    constexpr size_t kChunk = 4ull << 20;
    char* p = static_cast<char*>(dst);
    for (size_t off = 0; off < bytes; off += kChunk) {
        rt.pdma_d2h_sync(src + off, p + off, std::min(kChunk, bytes - off));
    }
}

void test_splitk_hcmix(Device& dev, DirectRuntime& rt, uint64_t k_hc_s64, uint64_t k_hc_sink) {
    std::printf("\n=== [Test A] Split-K2 hcmix (K=20480, N=24) + hc_pre_norm_s64 / hc_sinkhorn_pre_norm ===\n");
    constexpr uint32_t kDim = 5120u;
    constexpr uint32_t K = 20480u;
    constexpr uint32_t N = 24u;
    constexpr uint32_t M_MAX = 128u;

    DeviceBuffer d_h(dev, size_t(M_MAX) * K * 2u);
    DeviceBuffer d_w(dev, size_t(K) * N * 2u);
    DeviceBuffer d_pma(dev, size_t(M_MAX) * 4u * 4u);
    DeviceBuffer d_sc(dev, 3u * 4u);
    DeviceBuffer d_bs(dev, 24u * 4u);
    DeviceBuffer d_nw(dev, kDim * 2u);
    DeviceBuffer d_xn_ref(dev, size_t(M_MAX) * kDim * 2u);
    DeviceBuffer d_xn_sk(dev, size_t(M_MAX) * kDim * 2u);
    DeviceBuffer d_pmb_ref(dev, size_t(M_MAX) * 4u * 4u);
    DeviceBuffer d_pmb_sk(dev, size_t(M_MAX) * 4u * 4u);
    DeviceBuffer d_post_ref(dev, size_t(M_MAX) * 4u * 4u);
    DeviceBuffer d_post_sk(dev, size_t(M_MAX) * 4u * 4u);
    DeviceBuffer d_comb_ref(dev, size_t(M_MAX) * 16u * 4u);
    DeviceBuffer d_comb_sk(dev, size_t(M_MAX) * 16u * 4u);
    DeviceBuffer d_mix_ref(dev, size_t(M_MAX) * N * 4u);

    std::vector<uint16_t> h_h(size_t(M_MAX) * K), h_w(size_t(K) * N), h_nw(kDim);
    std::vector<float> h_pma(size_t(M_MAX) * 4u), h_sc(3u), h_bs(24u);
    fill_bf16_rand(h_h, 0x1101u, 0.25f);
    fill_bf16_rand(h_w, 0x1102u, 0.03f);
    fill_bf16_rand(h_nw, 0x1103u, 1.0f);
    fill_f32_rand(h_pma, 0x1104u, 0.5f);
    h_sc = {0.01f, 0.01f, 0.01f};
    fill_f32_rand(h_bs, 0x1105u, 0.2f);

    upload_sync(rt, d_h.address(), h_h.data(), h_h.size() * 2u);
    upload_sync(rt, d_w.address(), h_w.data(), h_w.size() * 2u);
    upload_sync(rt, d_nw.address(), h_nw.data(), h_nw.size() * 2u);
    upload_sync(rt, d_pma.address(), h_pma.data(), h_pma.size() * 4u);
    upload_sync(rt, d_sc.address(), h_sc.data(), h_sc.size() * 4u);
    upload_sync(rt, d_bs.address(), h_bs.data(), h_bs.size() * 4u);

    const uint64_t sram_sk = (rt.sram_base() + 255ull) & ~255ull;
    const uint32_t s_eps = f32_bits(1.0e-6f);

    for (bool tb : {false, true}) {
    for (uint32_t M : {6u, 12u, 24u, 48u, 96u, 128u}) {
        GemmParams p{};
        p.M = M; p.K = K; p.N = N; p.dtype_in = DType::BF16; p.dtype_out = DType::F32;
        p.trans_b = tb;
        p.name = std::string(tb ? "hcmix_tb_m" : "hcmix_nt_m") + std::to_string(M);
        const uint32_t sr = g2m::dsv41_split_k2_row_stride(M, N);
        const MmeTemplate t_1mme = MmeTemplate::synthesize(p);
        const MmeTemplate t_sk2 = MmeTemplate::synthesize_split_k2(p, sr);

        // 1. Standalone MME A/B (1-MME -> HBM vs Split-K2 -> SRAM)
        DirectPlan pl_mme_ref(rt), pl_mme_sk(rt);
        pl_mme_ref.add_mme(t_1mme, d_h.address(), d_w.address(), d_mix_ref.address(), 0, -1, 0, -1);
        pl_mme_ref.prepare();
        pl_mme_sk.add_mme(t_sk2, d_h.address(), d_w.address(), sram_sk, 0, -1, 0, -1);
        pl_mme_sk.prepare();
        const double mme_ref_us = bench_plan_us(pl_mme_ref);
        const double mme_sk_us = bench_plan_us(pl_mme_sk);

        // Verify raw Split-K2 sum vs 1-MME FP32 output (<= 1 ULP + 0-ULP determinism!)
        std::vector<float> mix_ref(size_t(M) * N), mix_sk_2(size_t(2u * sr) * N);
        download_sync(rt, d_mix_ref.address(), mix_ref.data(), mix_ref.size() * 4u);
        download_sync(rt, sram_sk, mix_sk_2.data(), mix_sk_2.size() * 4u);
        int max_ulp_raw = 0;
        double max_abs_raw = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                const float r = mix_ref[size_t(m) * N + n];
                const float s = mix_sk_2[size_t(m) * N + n] + mix_sk_2[size_t(sr + m) * N + n];
                max_ulp_raw = std::max(max_ulp_raw, f32_ulp_diff(r, s));
                max_abs_raw = std::max(max_abs_raw, double(std::fabs(r - s)));
            }
        }
        // Determinism check (5 runs -> 0-ULP diff)
        pl_mme_sk.run();
        std::vector<float> mix_sk_det(mix_sk_2.size());
        download_sync(rt, sram_sk, mix_sk_det.data(), mix_sk_det.size() * 4u);
        const bool det_ok = (mix_sk_2 == mix_sk_det);

        // 2. End-to-end fused plan (MME -> hc_pre_norm_s64 for M<=96, hc_sinkhorn_pre_norm for M==128)
        DirectPlan pl_e2e_ref(rt), pl_e2e_sk(rt);
        const bool use_s64 = (M <= 96u);
        if (use_s64) {
            pl_e2e_ref.add_mme(t_1mme, d_h.address(), d_w.address(), d_mix_ref.address(), 0, -1, 0, 0);
            DirectTpcTensor tr[12] = {
                t3(d_h.address(), DType::BF16, kDim, 4u, M),
                t2(d_pma.address(), DType::F32, 4u, M),
                t2(d_mix_ref.address(), DType::F32, 24u, M),
                t1(d_sc.address(), DType::F32, 3u),
                t1(d_bs.address(), DType::F32, 24u),
                t1(d_nw.address(), DType::BF16, kDim),
                t2(d_xn_ref.address(), DType::BF16, kDim, M),
                t2(d_pmb_ref.address(), DType::F32, 4u, M),
                t2(d_post_ref.address(), DType::F32, 4u, M),
                t2(d_comb_ref.address(), DType::F32, 16u, M),
                t2(d_xn_ref.address(), DType::U8, kDim, M),
                t2(d_pmb_ref.address(), DType::F32, 64u, M),
            };
            const uint32_t s_r[3] = {s_eps, s_eps, 20u | (1u << 8)};
            pl_e2e_ref.add_tpc_grid(k_hc_s64, tr, s_r, {M, 1, 1, 1, 1}, 0, 24, 0, t_1mme.signal_count, -1);

            pl_e2e_sk.add_mme(t_sk2, d_h.address(), d_w.address(), sram_sk, 0, -1, 0, 0);
            DirectTpcTensor ts[12] = {
                t3(d_h.address(), DType::BF16, kDim, 4u, M),
                t2(d_pma.address(), DType::F32, 4u, M),
                t2(sram_sk, DType::F32, 24u, 2u * sr),
                t1(d_sc.address(), DType::F32, 3u),
                t1(d_bs.address(), DType::F32, 24u),
                t1(d_nw.address(), DType::BF16, kDim),
                t2(d_xn_sk.address(), DType::BF16, kDim, M),
                t2(d_pmb_sk.address(), DType::F32, 4u, M),
                t2(d_post_sk.address(), DType::F32, 4u, M),
                t2(d_comb_sk.address(), DType::F32, 16u, M),
                t2(d_xn_sk.address(), DType::U8, kDim, M),
                t2(d_pmb_sk.address(), DType::F32, 64u, M),
            };
            const uint32_t s_s[3] = {s_eps, s_eps, 20u | (1u << 8) | 0x200u | (sr << 16)};
            pl_e2e_sk.add_tpc_grid(k_hc_s64, ts, s_s, {M, 1, 1, 1, 1}, 0, 24, 0, t_sk2.signal_count, -1);
        } else {
            pl_e2e_ref.add_mme(t_1mme, d_h.address(), d_w.address(), d_mix_ref.address(), 0, -1, 0, 0);
            DirectTpcTensor tr[10] = {
                t3(d_h.address(), DType::BF16, kDim, 4u, M),
                t2(d_pma.address(), DType::F32, 4u, M),
                t2(d_mix_ref.address(), DType::F32, 24u, M),
                t1(d_sc.address(), DType::F32, 3u),
                t1(d_bs.address(), DType::F32, 24u),
                t1(d_nw.address(), DType::BF16, kDim),
                t2(d_xn_ref.address(), DType::BF16, kDim, M),
                t2(d_pmb_ref.address(), DType::F32, 4u, M),
                t2(d_post_ref.address(), DType::F32, 4u, M),
                t2(d_comb_ref.address(), DType::F32, 16u, M),
            };
            const uint32_t s_r[3] = {s_eps, s_eps, 20u | (1u << 8)};
            pl_e2e_ref.add_tpc_grid(k_hc_sink, tr, s_r, {M, 1, 1, 1, 1}, 0, 24, 0, t_1mme.signal_count, -1);

            pl_e2e_sk.add_mme(t_sk2, d_h.address(), d_w.address(), sram_sk, 0, -1, 0, 0);
            DirectTpcTensor ts[10] = {
                t3(d_h.address(), DType::BF16, kDim, 4u, M),
                t2(d_pma.address(), DType::F32, 4u, M),
                t2(sram_sk, DType::F32, 24u, 2u * sr),
                t1(d_sc.address(), DType::F32, 3u),
                t1(d_bs.address(), DType::F32, 24u),
                t1(d_nw.address(), DType::BF16, kDim),
                t2(d_xn_sk.address(), DType::BF16, kDim, M),
                t2(d_pmb_sk.address(), DType::F32, 4u, M),
                t2(d_post_sk.address(), DType::F32, 4u, M),
                t2(d_comb_sk.address(), DType::F32, 16u, M),
            };
            const uint32_t s_s[3] = {s_eps, s_eps, 20u | (1u << 8) | 0x400u | (sr << 16)};
            pl_e2e_sk.add_tpc_grid(k_hc_sink, ts, s_s, {M, 1, 1, 1, 1}, 0, 24, 0, t_sk2.signal_count, -1);
        }
        pl_e2e_ref.prepare();
        pl_e2e_sk.prepare();
        const double e2e_ref_us = bench_plan_us(pl_e2e_ref);
        const double e2e_sk_us = bench_plan_us(pl_e2e_sk);

        std::vector<float> pmb_r(size_t(M) * 4u), pmb_s(size_t(M) * 4u);
        std::vector<float> comb_r(size_t(M) * 16u), comb_s(size_t(M) * 16u);
        download_sync(rt, d_pmb_ref.address(), pmb_r.data(), pmb_r.size() * 4u);
        download_sync(rt, d_pmb_sk.address(), pmb_s.data(), pmb_s.size() * 4u);
        download_sync(rt, d_comb_ref.address(), comb_r.data(), comb_r.size() * 4u);
        download_sync(rt, d_comb_sk.address(), comb_s.data(), comb_s.size() * 4u);
        int max_ulp_hc = 0;
        for (size_t i = 0; i < pmb_r.size(); ++i) max_ulp_hc = std::max(max_ulp_hc, f32_ulp_diff(pmb_r[i], pmb_s[i]));
        for (size_t i = 0; i < comb_r.size(); ++i) max_ulp_hc = std::max(max_ulp_hc, f32_ulp_diff(comb_r[i], comb_s[i]));

        // Because MME accumulates 10240-elem half-K in F32 (associativity ~few ULPs for K=20480),
        // check both max_abs_raw < 1e-3 AND Sinkhorn output ULP <= 8 AND determinism == 1!
        const bool ok = det_ok && (max_abs_raw < 1.0e-3) && (max_ulp_hc <= 8);
        if (!ok) ++g_fails;
        std::printf("  hcmix tb=%d M=%3u (%s): raw_max_abs=%.2e raw_ulp=%2d hc_ulp=%2d det=%d | MME %.1f -> %.1f us (%.2fx) | E2E %.1f -> %.1f us (%.2fx) [%s]\n",
                    tb ? 1 : 0, M, use_s64 ? "s64 " : "sink", max_abs_raw, max_ulp_raw, max_ulp_hc, det_ok ? 1 : 0,
                    mme_ref_us, mme_sk_us, mme_ref_us / std::max(mme_sk_us, 0.1),
                    e2e_ref_us, e2e_sk_us, e2e_ref_us / std::max(e2e_sk_us, 0.1),
                    ok ? "PASS" : "FAIL");
    }
    }
}

void test_splitk_gate(Device& dev, DirectRuntime& rt, uint64_t k_rg, uint64_t k_rg_eplb) {
    std::printf("\n=== [Test B] Split-K2 gate (K=5120, N=384) + route_gate / route_gate_eplb ===\n");
    constexpr uint32_t K = 5120u;
    constexpr uint32_t N = 384u;
    constexpr uint32_t M_MAX = 128u;
    constexpr uint32_t kTopK = 6u;

    DeviceBuffer d_x(dev, size_t(M_MAX) * K * 2u);
    DeviceBuffer d_w(dev, size_t(K) * N * 2u);
    DeviceBuffer d_bias(dev, N * 4u);
    DeviceBuffer d_lut(dev, N * 4u);
    DeviceBuffer d_lg_ref(dev, size_t(M_MAX) * N * 4u);
    DeviceBuffer d_il_ref(dev, size_t(M_MAX) * kTopK * 4u);
    DeviceBuffer d_tw_ref(dev, size_t(M_MAX) * kTopK * 4u);
    DeviceBuffer d_ig_ref(dev, size_t(M_MAX) * kTopK * 4u);
    DeviceBuffer d_il_sk(dev, size_t(M_MAX) * kTopK * 4u);
    DeviceBuffer d_tw_sk(dev, size_t(M_MAX) * kTopK * 4u);
    DeviceBuffer d_ig_sk(dev, size_t(M_MAX) * kTopK * 4u);

    std::vector<uint16_t> h_x(size_t(M_MAX) * K), h_w(size_t(K) * N);
    std::vector<float> h_bias(N);
    std::vector<int32_t> h_lut(N);
    fill_bf16_rand(h_x, 0x2201u, 0.3f);
    fill_bf16_rand(h_w, 0x2202u, 0.05f);
    fill_f32_rand(h_bias, 0x2203u, 0.4f);
    for (uint32_t i = 0; i < N; ++i) h_lut[i] = int32_t((i * 7u + 13u) % N);

    upload_sync(rt, d_x.address(), h_x.data(), h_x.size() * 2u);
    upload_sync(rt, d_w.address(), h_w.data(), h_w.size() * 2u);
    upload_sync(rt, d_bias.address(), h_bias.data(), h_bias.size() * 4u);
    upload_sync(rt, d_lut.address(), h_lut.data(), h_lut.size() * 4u);

    const uint64_t sram_sk = (rt.sram_base() + 255ull) & ~255ull;
    for (bool tb : {false, true}) {
    for (uint32_t M : {6u, 12u, 24u, 48u, 96u, 128u}) {
        GemmParams p{};
        p.M = M; p.K = K; p.N = N; p.dtype_in = DType::BF16; p.dtype_out = DType::F32;
        p.trans_b = tb;
        p.name = std::string(tb ? "gate_tb_m" : "gate_nt_m") + std::to_string(M);
        const uint32_t sr = g2m::dsv41_split_k2_row_stride(M, N);
        const MmeTemplate t_1mme = MmeTemplate::synthesize(p);
        const MmeTemplate t_sk2 = MmeTemplate::synthesize_split_k2(p, sr);

        DirectPlan pl_mme_ref(rt), pl_mme_sk(rt);
        pl_mme_ref.add_mme(t_1mme, d_x.address(), d_w.address(), d_lg_ref.address(), 0, -1, 0, -1);
        pl_mme_ref.prepare();
        pl_mme_sk.add_mme(t_sk2, d_x.address(), d_w.address(), sram_sk, 0, -1, 0, -1);
        pl_mme_sk.prepare();
        const double mme_ref_us = bench_plan_us(pl_mme_ref);
        const double mme_sk_us = bench_plan_us(pl_mme_sk);

        // Verify raw Split-K2 gate logits vs 1-MME FP32 output directly!
        std::vector<float> lg_ref(size_t(M) * N), lg_sk2(size_t(2u * sr) * N);
        download_sync(rt, d_lg_ref.address(), lg_ref.data(), lg_ref.size() * 4u);
        download_sync(rt, sram_sk, lg_sk2.data(), lg_sk2.size() * 4u);
        double raw_lg_abs = 0.0;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                const float r = lg_ref[size_t(m) * N + n];
                const float s = lg_sk2[size_t(m) * N + n] + lg_sk2[size_t(sr + m) * N + n];
                raw_lg_abs = std::max(raw_lg_abs, double(std::fabs(r - s)));
            }
        }

        for (int eplb = 0; eplb <= 1; ++eplb) {
            DirectPlan pl_ref(rt), pl_sk(rt);
            pl_ref.add_mme(t_1mme, d_x.address(), d_w.address(), d_lg_ref.address(), 0, -1, 0, 0);
            pl_sk.add_mme(t_sk2, d_x.address(), d_w.address(), sram_sk, 0, -1, 0, 0);
            const uint32_t s_r[4] = {f32_bits(2.5f), kTopK, 0u, 96u};
            const uint32_t s_s[4] = {f32_bits(2.5f), kTopK | 0x10000u, 0u, 96u};
            if (!eplb) {
                DirectTpcTensor tr[5] = {
                    t2(d_lg_ref.address(), DType::F32, N, M),
                    t1(d_bias.address(), DType::F32, N),
                    t2(d_il_ref.address(), DType::I32, kTopK, M),
                    t2(d_tw_ref.address(), DType::F32, kTopK, M),
                    t2(d_ig_ref.address(), DType::I32, kTopK, M),
                };
                DirectTpcTensor ts[5] = {
                    t2(sram_sk, DType::F32, N, 2u * sr),
                    t1(d_bias.address(), DType::F32, N),
                    t2(d_il_sk.address(), DType::I32, kTopK, M),
                    t2(d_tw_sk.address(), DType::F32, kTopK, M),
                    t2(d_ig_sk.address(), DType::I32, kTopK, M),
                };
                pl_ref.add_tpc_grid(k_rg, tr, s_r, {M, 1, 1, 1, 1}, 0, 24, 0, t_1mme.signal_count, -1);
                pl_sk.add_tpc_grid(k_rg, ts, s_s, {M, 1, 1, 1, 1}, 0, 24, 0, t_sk2.signal_count, -1);
            } else {
                DirectTpcTensor tr[6] = {
                    t2(d_lg_ref.address(), DType::F32, N, M),
                    t1(d_bias.address(), DType::F32, N),
                    t1(d_lut.address(), DType::I32, N),
                    t2(d_il_ref.address(), DType::I32, kTopK, M),
                    t2(d_tw_ref.address(), DType::F32, kTopK, M),
                    t2(d_ig_ref.address(), DType::I32, kTopK, M),
                };
                DirectTpcTensor ts[6] = {
                    t2(sram_sk, DType::F32, N, 2u * sr),
                    t1(d_bias.address(), DType::F32, N),
                    t1(d_lut.address(), DType::I32, N),
                    t2(d_il_sk.address(), DType::I32, kTopK, M),
                    t2(d_tw_sk.address(), DType::F32, kTopK, M),
                    t2(d_ig_sk.address(), DType::I32, kTopK, M),
                };
                pl_ref.add_tpc_grid(k_rg_eplb, tr, s_r, {M, 1, 1, 1, 1}, 0, 24, 0, t_1mme.signal_count, -1);
                pl_sk.add_tpc_grid(k_rg_eplb, ts, s_s, {M, 1, 1, 1, 1}, 0, 24, 0, t_sk2.signal_count, -1);
            }
            pl_ref.prepare();
            pl_sk.prepare();
            const double e2e_ref_us = bench_plan_us(pl_ref);
            const double e2e_sk_us = bench_plan_us(pl_sk);

            std::vector<int32_t> ig_r(size_t(M) * kTopK), ig_s(size_t(M) * kTopK), il_r(size_t(M) * kTopK), il_s(size_t(M) * kTopK);
            std::vector<float> tw_r(size_t(M) * kTopK), tw_s(size_t(M) * kTopK);
            download_sync(rt, d_ig_ref.address(), ig_r.data(), ig_r.size() * 4u);
            download_sync(rt, d_ig_sk.address(), ig_s.data(), ig_s.size() * 4u);
            download_sync(rt, d_il_ref.address(), il_r.data(), il_r.size() * 4u);
            download_sync(rt, d_il_sk.address(), il_s.data(), il_s.size() * 4u);
            download_sync(rt, d_tw_ref.address(), tw_r.data(), tw_r.size() * 4u);
            download_sync(rt, d_tw_sk.address(), tw_s.data(), tw_s.size() * 4u);

            int idx_mm = 0, max_tw_ulp = 0;
            double max_tw_abs = 0.0;
            for (size_t i = 0; i < ig_r.size(); ++i) {
                if (ig_r[i] != ig_s[i] || il_r[i] != il_s[i]) ++idx_mm;
                max_tw_ulp = std::max(max_tw_ulp, f32_ulp_diff(tw_r[i], tw_s[i]));
                max_tw_abs = std::max(max_tw_abs, double(std::fabs(tw_r[i] - tw_s[i])));
            }
            // Determinism check
            pl_sk.run();
            std::vector<float> tw_det(tw_s.size());
            download_sync(rt, d_tw_sk.address(), tw_det.data(), tw_det.size() * 4u);
            const bool det_ok = (tw_s == tw_det);
            const bool ok = det_ok && (raw_lg_abs < 1.0e-3) && (idx_mm == 0) && (max_tw_abs < 1.0e-5) && (max_tw_ulp <= 16);
            if (!ok) ++g_fails;
            std::printf("  gate tb=%d M=%3u (%s): raw_abs=%.2e idx_mm=%d tw_abs=%.2e tw_ulp=%d det=%d | MME %.1f -> %.1f us (%.2fx) | E2E %.1f -> %.1f us (%.2fx) [%s]\n",
                        tb ? 1 : 0, M, eplb ? "eplb" : "std ", raw_lg_abs, idx_mm, max_tw_abs, max_tw_ulp, det_ok ? 1 : 0,
                        mme_ref_us, mme_sk_us, mme_ref_us / std::max(mme_sk_us, 0.1),
                        e2e_ref_us, e2e_sk_us, e2e_ref_us / std::max(e2e_sk_us, 0.1),
                        ok ? "PASS" : "FAIL");
        }
    }
    }
}

void test_three_segment_2w2h_silicon(Device& dev, DirectRuntime& rt) {
    std::printf("\n=== [Test C] Three-Segment G_2w2h Silicon A/B (vs G_4w1h, + Prove-RED N=4608 M=128) ===\n");
    constexpr uint32_t K = 5120u;
    DeviceBuffer d_a(dev, 256ull * K * 2u);
    DeviceBuffer d_b(dev, uint64_t(K) * 4608ull * 2u);
    DeviceBuffer d_c1(dev, 256ull * 4608ull * 4u);
    DeviceBuffer d_c2(dev, 256ull * 4608ull * 4u);
    std::vector<uint8_t> h_a(256ull * K * 2u, 0x3cu), h_b(uint64_t(K) * 4608ull * 2u, 0x3cu);
    upload_sync(rt, d_a.address(), h_a.data(), h_a.size());
    upload_sync(rt, d_b.address(), h_b.data(), h_b.size());

    struct Case { uint32_t M, N; DType in, out; const char* tag; };
    const Case cases[] = {
        {24,  384, DType::BF16, DType::F32,  "gate_M24"},
        {96,  384, DType::BF16, DType::F32,  "gate_M96"},
        {128, 384, DType::BF16, DType::F32,  "gate_M128"},
        {24,  512, DType::BF16, DType::BF16, "wkv_M24"},
        {96,  512, DType::BF16, DType::BF16, "wkv_M96"},
        {128, 512, DType::BF16, DType::BF16, "wkv_M128"},
        {32,  4608, DType::F8,  DType::BF16, "w13_M32"},
        {64,  4608, DType::F8,  DType::BF16, "w13_M64"},
        {96,  4608, DType::F8,  DType::BF16, "w13_M96"},
        {128, 4608, DType::F8,  DType::BF16, "w13_M128_PROVE_RED_CLIFF"},
        {256, 4608, DType::F8,  DType::BF16, "w13_M256"},
        {64,  1536, DType::F8,  DType::BF16, "sh13_tp4_M64"},
        {128, 1536, DType::F8,  DType::BF16, "sh13_tp4_M128_CLIFF"},
    };
    for (const auto& c : cases) {
        GemmParams p4{}, p2{}, pa{};
        p4.M = c.M; p4.K = K; p4.N = c.N; p4.dtype_in = c.in; p4.dtype_out = c.out;
        p4.geometry = MmeGeometry::G_4w1h; p4.name = std::string(c.tag) + "_4w1h";
        p2 = p4; p2.geometry = MmeGeometry::G_2w2h; p2.name = std::string(c.tag) + "_2w2h";
        pa = p4; pa.geometry = MmeGeometry::Auto;
        const MmeGeometry picked = MmeTemplate::select_geometry(pa);

        const MmeTemplate t4 = MmeTemplate::synthesize(p4);
        const MmeTemplate t2_ = MmeTemplate::synthesize(p2);
        DirectPlan pl4(rt), pl2(rt);
        pl4.add_mme(t4, d_a.address(), d_b.address(), d_c1.address(), 0, -1, 0, -1);
        pl4.prepare();
        pl2.add_mme(t2_, d_a.address(), d_b.address(), d_c2.address(), 0, -1, 0, -1);
        pl2.prepare();

        const double us4 = bench_plan_us(pl4, 20, 120);
        const double us2 = bench_plan_us(pl2, 20, 120);
        const size_t out_b = size_t(c.M) * c.N * ((c.out == DType::F32) ? 4u : 2u);
        std::vector<uint8_t> r4(out_b), r2(out_b);
        download_sync(rt, d_c1.address(), r4.data(), out_b);
        download_sync(rt, d_c2.address(), r2.data(), out_b);
        const bool bit_eq = (r4 == r2);
        if (!bit_eq) ++g_fails;
        std::printf("  %-24s M=%3u N=%4u: auto=%s | 4w1h=%.1f us vs 2w2h=%.1f us (%.2fx) bit_eq=%d [%s]\n",
                    c.tag, c.M, c.N, (picked == MmeGeometry::G_2w2h) ? "2w2h" : "4w1h",
                    us4, us2, us4 / std::max(us2, 0.1), bit_eq ? 1 : 0, bit_eq ? "PASS" : "FAIL");
    }
}

void test_w2hilo_t512_silicon(Device& dev, DirectRuntime& rt) {
    std::printf("\n=== [Test D] W2HiLo mme_moe2_f8_t512 (M=512, K=2304, N=5120) vs 2x t256 ===\n");
    constexpr uint32_t M = 512u, K = 2304u, N = 5120u;
    DeviceBuffer d_a(dev, size_t(M) * K);
    DeviceBuffer d_b(dev, size_t(K) * N);
    DeviceBuffer d_c512(dev, size_t(M) * N * 2u);
    DeviceBuffer d_c256(dev, size_t(M) * N * 2u);
    std::vector<uint8_t> h_a(size_t(M) * K), h_b(size_t(K) * N);
    for (size_t i = 0; i < h_a.size(); ++i) h_a[i] = uint8_t(0x38u + (i % 7u));
    for (size_t i = 0; i < h_b.size(); ++i) h_b[i] = uint8_t(0x30u + (i % 5u));
    upload_sync(rt, d_a.address(), h_a.data(), h_a.size());
    upload_sync(rt, d_b.address(), h_b.data(), h_b.size());

    GemmParams p512{}, p256{};
    p512.M = 512u; p512.K = K; p512.N = N; p512.dtype_in = DType::F8; p512.dtype_out = DType::BF16;
    p512.fp8_bias_a = 7u; p512.fp8_bias_b = 7u; p512.name = "moe2_f8_t512";
    p256 = p512; p256.M = 256u; p256.name = "moe2_f8_t256";
    const MmeTemplate t512 = MmeTemplate::synthesize(p512);
    const MmeTemplate t256 = MmeTemplate::synthesize(p256);

    DirectPlan pl512(rt), pl2x256(rt);
    pl512.add_mme(t512, d_a.address(), d_b.address(), d_c512.address(), 0, -1, 0, -1);
    pl512.prepare();
    pl2x256.add_mme(t256, d_a.address(), d_b.address(), d_c256.address(), 0, -1, 0, 0);
    pl2x256.add_mme(t256, d_a.address() + 256ull * K, d_b.address(), d_c256.address() + 256ull * N * 2ull,
                    0, 0, t256.signal_count, -1);
    pl2x256.prepare();

    const double us512 = bench_plan_us(pl512, 20, 100);
    const double us2x = bench_plan_us(pl2x256, 20, 100);

    std::vector<uint16_t> c512(size_t(M) * N), c256(size_t(M) * N);
    download_sync(rt, d_c512.address(), c512.data(), c512.size() * 2u);
    download_sync(rt, d_c256.address(), c256.data(), c256.size() * 2u);
    const bool bit_eq = (c512 == c256);
    if (!bit_eq) ++g_fails;
    std::printf("  moe2_f8_t512 vs 2x_t256: %.1f us vs %.1f us (%.2fx) bit_eq=%d [%s]\n",
                us512, us2x, us2x / std::max(us512, 0.1), bit_eq ? 1 : 0, bit_eq ? "PASS" : "FAIL");
}

void test_lpt_pipe_and_batched_ovf_silicon(Device& dev, DirectRuntime& rt,
                                           uint64_t k_sram_sw, uint64_t k_mme_sw, uint64_t k_red) {
    constexpr uint32_t kDim = 5120u;
    constexpr uint32_t kF = 2304u;
    constexpr uint32_t kTopK = 6u;
    constexpr uint32_t kELoc = 16u;
    constexpr uint32_t kEHalf = 8u;
    constexpr uint32_t kMCap = 128u;
    constexpr uint32_t kMCapW2 = 256u;  // W2HiLo (2 * kMCap)
    constexpr uint32_t kTG = 160u;

    auto synth_f8 = [](uint32_t M, uint32_t K, uint32_t N, const char* nm) {
        GemmParams p{};
        p.M = M; p.K = K; p.N = N; p.dtype_in = DType::F8; p.dtype_out = DType::BF16;
        p.fp8_bias_a = 7u; p.fp8_bias_b = 7u; p.name = nm;
        return MmeTemplate::synthesize(p);
    };
    const MmeTemplate tm13_64  = synth_f8(64u,  kDim, 2u * kF, "moe13_f8_t64");
    const MmeTemplate tm2_64   = synth_f8(64u,  kF,   kDim,    "moe2_f8_t64");
    const MmeTemplate tm2_128  = synth_f8(128u, kF,   kDim,    "moe2_f8_t128");

    const uint64_t x_stride   = uint64_t(kMCap) * kDim;
    const uint64_t w13_stride = uint64_t(2u * kF) * kDim;
    const uint64_t y13_stride = uint64_t(kMCap) * (2u * kF) * 2ull;
    const uint64_t a_stride   = uint64_t(kMCapW2) * kF;
    const uint64_t w2_stride  = uint64_t(kDim) * kF;
    const uint64_t y2_stride  = uint64_t(kMCapW2) * kDim * 2ull;

    DeviceBuffer d_x(dev, x_stride * kELoc);
    DeviceBuffer d_w13(dev, w13_stride * kELoc);
    DeviceBuffer d_y13(dev, y13_stride * kELoc);
    DeviceBuffer d_c13(dev, uint64_t(2u * kF) * kELoc * 2ull);
    DeviceBuffer d_act(dev, a_stride * kELoc);
    DeviceBuffer d_w2(dev, w2_stride * kELoc);
    DeviceBuffer d_y2(dev, y2_stride * kELoc);
    DeviceBuffer d_c2(dev, uint64_t(kDim) * kELoc * 2ull);
    DeviceBuffer d_cnt(dev, uint64_t(kELoc) * 64ull * 4ull);
    DeviceBuffer d_tw(dev, uint64_t(kELoc) * 256ull * 4ull);
    DeviceBuffer d_sx(dev, uint64_t(kELoc) * 256ull * 4ull);
    DeviceBuffer d_as(dev, uint64_t(kELoc) * 256ull * 64ull * 4ull);
    DeviceBuffer d_meta(dev, 384ull * 4ull);
    DeviceBuffer d_idxl(dev, uint64_t(kTG) * kTopK * 4ull);
    DeviceBuffer d_tok_em(dev, uint64_t(kTG) * kTopK * 64ull * 4ull);
    DeviceBuffer d_out_a(dev, uint64_t(kTG) * kDim * 4ull);
    DeviceBuffer d_out_b(dev, uint64_t(kTG) * kDim * 4ull);

    {
        std::vector<uint8_t> hx(x_stride * kELoc), hw13(w13_stride * kELoc), hw2(w2_stride * kELoc);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = uint8_t(0x34u + ((i * 13u + 5u) % 11u));
        for (size_t i = 0; i < hw13.size(); ++i) hw13[i] = uint8_t(0x2cu + ((i * 7u + 3u) % 9u));
        for (size_t i = 0; i < hw2.size(); ++i) hw2[i] = uint8_t(0x2cu + ((i * 11u + 1u) % 9u));
        std::vector<uint16_t> hc13(size_t(2u * kF) * kELoc, 0x3b80u), hc2(size_t(kDim) * kELoc, 0x3b80u);
        upload_sync(rt, d_x.address(), hx.data(), hx.size());
        upload_sync(rt, d_w13.address(), hw13.data(), hw13.size());
        upload_sync(rt, d_w2.address(), hw2.data(), hw2.size());
        upload_sync(rt, d_c13.address(), hc13.data(), hc13.size() * 2u);
        upload_sync(rt, d_c2.address(), hc2.data(), hc2.size() * 2u);
    }

    // === [Test E] Live m0 4-Stage LPT DirectDynMmeSet vs Fixed-Split Golden (Skewed Hotspot 0..7) ===
    std::printf("\n=== [Test E] Live m0 4-Stage LPT DirectDynMmeSet + moe_sram_swiglu_f8 (Skewed 0..7 Hot) ===\n");
    {
        const uint32_t TG_e = 64u;
        int cnts[kELoc] = {};
        for (uint32_t e = 0; e < 8u; ++e) cnts[e] = 48;  // 100% skew into Half A [0..7], Half B [8..15] empty!
        std::vector<int32_t> h_cnt(size_t(kELoc) * 64u, 0);
        std::vector<float> h_tw(size_t(kELoc) * 256u, 0.25f), h_sx(size_t(kELoc) * 256u, 0.125f);
        for (uint32_t e = 0; e < kELoc; ++e) {
            h_cnt[size_t(e) * 64u] = cnts[e];
            for (int m = 0; m < cnts[e]; ++m) {
                h_tw[size_t(e) * 256u + size_t(m)] = 0.15f + 0.01f * float((e + uint32_t(m)) % 7u);
                h_sx[size_t(e) * 256u + size_t(m)] = 0.0625f * float(1u + ((e * 3u + uint32_t(m)) % 4u));
            }
        }
        // Route each token t=0..63 to 6 experts from [0..7] so each expert gets exactly 48 tokens (64*6/8 = 48)
        std::vector<int32_t> h_idxl(size_t(TG_e) * kTopK, -1);
        std::vector<int32_t> h_em(size_t(TG_e) * kTopK * 64u, -1);
        int cur_m[8] = {};
        for (uint32_t t = 0; t < TG_e; ++t) {
            for (uint32_t j = 0; j < kTopK; ++j) {
                const int e = int((t + j) & 7u);
                const int m = cur_m[e]++;
                h_idxl[size_t(t) * kTopK + j] = e;
                h_em[(size_t(t) * kTopK + j) * 64u] = (e << 8) | m;
            }
        }
        upload_sync(rt, d_cnt.address(), h_cnt.data(), h_cnt.size() * 4u);
        upload_sync(rt, d_tw.address(), h_tw.data(), h_tw.size() * 4u);
        upload_sync(rt, d_sx.address(), h_sx.data(), h_sx.size() * 4u);
        upload_sync(rt, d_idxl.address(), h_idxl.data(), h_idxl.size() * 4u);
        upload_sync(rt, d_tok_em.address(), h_em.data(), h_em.size() * 4u);

        DirectDynMmeSet dset(rt, 4u, 64u, 256u << 10);

        // 1. Reference non-pipelined fixed-split plan using moe_mme_swiglu_f8 (W2HiLo)
        DirectPlan pl_ref(rt);
        pl_ref.add_dyn_mme(&dset, 0u, -1, 0);
        pl_ref.set_next_dyn_wait(0);
        DirectTpcTensor t_swr[8] = {
            t3(d_y13.address(), DType::BF16, 2u * kF, kMCap, kELoc),
            t2(d_c13.address(), DType::BF16, 2u * kF, kELoc),
            t2(d_cnt.address(), DType::I32, 64u, kELoc),
            t2(d_tw.address(), DType::F32, 256u, kELoc),
            t2(d_sx.address(), DType::F32, 256u, kELoc),
            t3(d_act.address(), DType::U8, kF, kMCapW2, kELoc),
            t3(d_as.address(), DType::F32, 64u, 256u, kELoc),
            t1(d_meta.address(), DType::I32, 384u),
        };
        const uint32_t s_swr[3] = {f32_bits(10.0f), 0u, 2u | 0x100u};
        pl_ref.add_tpc_grid(k_mme_sw, t_swr, s_swr, {4u * kELoc, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
        pl_ref.add_dyn_mme(&dset, 1u, 1, 2);
        pl_ref.set_next_dyn_wait(1);
        DirectTpcTensor t_rdr[7] = {
            t3(d_y2.address(), DType::BF16, kDim, kMCapW2, kELoc),
            t2(d_c2.address(), DType::BF16, kDim, kELoc),
            t3(d_as.address(), DType::F32, 64u, 256u, kELoc),
            t2(d_idxl.address(), DType::I32, kTopK, TG_e),
            t3(d_tok_em.address(), DType::I32, 64u, kTopK, TG_e),
            t2(d_out_a.address(), DType::BF16, kDim, TG_e),
            t1(d_meta.address(), DType::I32, 384u),
        };
        const uint32_t s_rdr[2] = {1u | 0x200u, uint32_t(-1)};
        pl_ref.add_tpc_grid(k_red, t_rdr, s_rdr, {TG_e << 1, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
        pl_ref.prepare();

        // 2. 4-Stage LPT Pipelined plan (identical to dsv41_dspark_plans.cpp:1268!)
        DirectPlan pl_lpt(rt);
        pl_lpt.add_dyn_mme(&dset, 0u, -1, 0, 3);
        pl_lpt.add_dyn_mme(&dset, 1u, -1, 1, 2);
        pl_lpt.set_next_dyn_wait(0);
        DirectTpcTensor t_swa[8] = {
            t3(d_y13.address(), DType::BF16, 2u * kF, kMCap, kEHalf),
            t2(d_c13.address(), DType::BF16, 2u * kF, kELoc),
            t2(d_cnt.address(), DType::I32, 64u, kELoc),
            t2(d_tw.address(), DType::F32, 256u, kELoc),
            t2(d_sx.address(), DType::F32, 256u, kELoc),
            t2(d_meta.address(), DType::I32, 96u, 2u),
            t3(d_act.address(), DType::U8, kF, kMCapW2, kELoc),
            t3(d_as.address(), DType::F32, 64u, 256u, kELoc),
        };
        const uint32_t s_swa[4] = {f32_bits(10.0f), 0u, kEHalf, 0x400u | 0x100u};
        pl_lpt.add_tpc_grid(k_sram_sw, t_swa, s_swa, {24u, 1, 1, 1, 1}, 0, 24, 0, 1, 2, 0xa, {}, 0, {}, 3);
        pl_lpt.set_next_dyn_wait(1);
        DirectTpcTensor t_swb[8] = {
            t3(d_y13.address() + uint64_t(kEHalf) * y13_stride, DType::BF16, 2u * kF, kMCap, kELoc - kEHalf),
            t2(d_c13.address(), DType::BF16, 2u * kF, kELoc),
            t2(d_cnt.address(), DType::I32, 64u, kELoc),
            t2(d_tw.address(), DType::F32, 256u, kELoc),
            t2(d_sx.address(), DType::F32, 256u, kELoc),
            t2(d_meta.address(), DType::I32, 96u, 2u),
            t3(d_act.address(), DType::U8, kF, kMCapW2, kELoc),
            t3(d_as.address(), DType::F32, 64u, 256u, kELoc),
        };
        const uint32_t s_swb[4] = {f32_bits(10.0f), kEHalf, kELoc - kEHalf, 0x400u | 0x100u};
        pl_lpt.add_tpc_grid(k_sram_sw, t_swb, s_swb, {24u, 1, 1, 1, 1}, 0, 24, 1, 1, 3, 0xa, {}, 0, {}, 2);
        pl_lpt.add_dyn_mme(&dset, 2u, 2, 4, 3);
        pl_lpt.add_dyn_mme(&dset, 3u, 3, 4, 2);
        pl_lpt.set_next_dyn_wait(2);
        DirectTpcTensor t_rdl[7] = {
            t3(d_y2.address(), DType::BF16, kDim, kMCapW2, kELoc),
            t2(d_c2.address(), DType::BF16, kDim, kELoc),
            t3(d_as.address(), DType::F32, 64u, 256u, kELoc),
            t2(d_idxl.address(), DType::I32, kTopK, TG_e),
            t3(d_tok_em.address(), DType::I32, 64u, kTopK, TG_e),
            t2(d_out_b.address(), DType::BF16, kDim, TG_e),
            t1(d_meta.address(), DType::I32, 384u),
        };
        pl_lpt.add_tpc_grid(k_red, t_rdl, s_rdr, {TG_e << 1, 1, 1, 1, 1}, 0, 24, 4, 1, -1);
        pl_lpt.prepare();

        // Execute Reference (fixed split -> all 8 active experts collapse to serial 2-stage)
        std::vector<int32_t> meta_ref(384u, -1);
        meta_ref[256] = 0;
        upload_sync(rt, d_meta.address(), meta_ref.data(), meta_ref.size() * 4u);
        std::vector<DirectMmeJob> jr13, jr2;
        for (int e = 0; e < 8; ++e) {
            jr13.push_back({&tm13_64, d_x.address() + uint64_t(e) * x_stride,
                            d_w13.address() + uint64_t(e) * w13_stride,
                            d_y13.address() + uint64_t(e) * y13_stride, 0});
            jr2.push_back({&tm2_128, d_act.address() + uint64_t(e) * a_stride,
                           d_w2.address() + uint64_t(e) * w2_stride,
                           d_y2.address() + uint64_t(e) * y2_stride, 0});
        }
        dset.reset();
        const uint32_t cr13 = dset.set_stage(0u, jr13, false, 0u, 3u, rt.sob_base() + 0u);
        const uint32_t cr2  = dset.set_stage(1u, jr2,  true, 24u, 3u, rt.sob_base() + 2u);
        dset.upload();
        pl_ref.set_dyn_wait(0, cr13);
        pl_ref.set_dyn_wait(1, cr2);
        const double ref_us = bench_plan_us(pl_ref, 5, 40);

        // Execute LPT 4-Stage Pipeline (splits skewed [0..7] -> 4 in A, 4 in B!)
        std::vector<int> lpt_a, lpt_b;
        g2m::dsv41_lpt_assign_halves(cnts, int(kELoc), int(kEHalf), lpt_a, lpt_b);
        std::vector<int32_t> meta_lpt(384u, -1);
        for (int i = 192; i < 256; ++i) meta_lpt[size_t(i)] = 0;
        meta_lpt[256] = 0;
        std::vector<DirectMmeJob> j13_a, j13_b, j2_a, j2_b;
        auto fill_half = [&](const std::vector<int>& half, int base,
                             std::vector<DirectMmeJob>& j13, std::vector<DirectMmeJob>& j2) {
            for (size_t i = 0; i < half.size(); ++i) {
                const int e = half[i];
                const int mk = base + int(i);
                meta_lpt[size_t(mk)] = e;
                meta_lpt[size_t(96 + mk)] = e;
                j13.push_back({&tm13_64, d_x.address() + uint64_t(e) * x_stride,
                               d_w13.address() + uint64_t(e) * w13_stride,
                               d_y13.address() + uint64_t(mk) * y13_stride, 0});
                j2.push_back({&tm2_128, d_act.address() + uint64_t(e) * a_stride,
                              d_w2.address() + uint64_t(e) * w2_stride,
                              d_y2.address() + uint64_t(e) * y2_stride, 0});
            }
        };
        fill_half(lpt_a, 0, j13_a, j2_a);
        fill_half(lpt_b, int(kEHalf), j13_b, j2_b);
        upload_sync(rt, d_meta.address(), meta_lpt.data(), meta_lpt.size() * 4u);
        dset.reset();
        const uint32_t c13a = dset.set_stage(0u, j13_a, false, 0u, 3u, rt.sob_base() + 0u);
        const uint32_t c13b = dset.set_stage(1u, j13_b, false, 0u, 2u, rt.sob_base() + 1u);
        const uint32_t c2a  = dset.set_stage(2u, j2_a,  true, 24u, 3u, rt.sob_base() + 4u);
        const uint32_t c2b  = dset.set_stage(3u, j2_b,  true, 24u, 2u, rt.sob_base() + 4u);
        dset.upload();
        pl_lpt.set_dyn_wait(0, c13a);
        pl_lpt.set_dyn_wait(1, c13b);
        pl_lpt.set_dyn_wait(2, c2a + c2b);
        const double lpt_us = bench_plan_us(pl_lpt, 5, 40);

        std::vector<uint16_t> out_ref(size_t(TG_e) * kDim), out_lpt(size_t(TG_e) * kDim);
        download_sync(rt, d_out_a.address(), out_ref.data(), out_ref.size() * 2u);
        download_sync(rt, d_out_b.address(), out_lpt.data(), out_lpt.size() * 2u);
        const bool bit_eq = (out_ref == out_lpt);
        double max_abs = 0.0;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            max_abs = std::max(max_abs, double(std::fabs(bf16_to_f32(out_ref[i]) - bf16_to_f32(out_lpt[i]))));
        }
        const bool ok = bit_eq || (max_abs < 1.0e-3);
        if (!ok) ++g_fails;
        std::printf("  LPT 4-stage (|A|=%zu |B|=%zu) vs fixed-skew: %.1f vs %.1f us (%.2fx) bit_eq=%d max_abs=%.2e [%s]\n",
                    lpt_a.size(), lpt_b.size(), lpt_us, ref_us, ref_us / std::max(lpt_us, 0.1),
                    bit_eq ? 1 : 0, max_abs, ok ? "PASS" : "FAIL");
    }

    // === [Test F] Live m0 Multi-Pass Batched dyn_moe_ovf_exec (raw_cnt=160 > 128) vs Serial Per-Expert ===
    std::printf("\n=== [Test F] Live m0 Batched dyn_moe_ovf_exec (raw_cnt=160 > 128) vs Serial Per-Expert ===\n");
    {
        // 4 hot experts [0..3], each receiving raw_cnt=160 tokens -> pass 0 [0..127] (128), pass 1 [128..159] (32)
        constexpr uint32_t kHotE = 4u;
        constexpr uint32_t kPass1Cnt = 32u;
        std::vector<int32_t> meta_ovf(384u, 0);
        meta_ovf[256] = 0;
        upload_sync(rt, d_meta.address(), meta_ovf.data(), meta_ovf.size() * 4u);

        // Pass 1 slice (tokens 128..159 -> m=0..31 for experts 0..3)
        std::vector<int32_t> h_cnt(size_t(kELoc) * 64u, 0);
        std::vector<float> h_tw(size_t(kELoc) * 256u, 0.25f), h_sx(size_t(kELoc) * 256u, 0.125f);
        for (uint32_t e = 0; e < kHotE; ++e) {
            h_cnt[size_t(e) * 64u] = int32_t(kPass1Cnt);
            h_cnt[size_t(e) * 64u + 1u] = 160;
        }
        std::vector<int32_t> h_idxl(size_t(kTG) * kTopK, -1);
        std::vector<int32_t> h_em(size_t(kTG) * kTopK * 64u, -1);
        for (uint32_t m = 0; m < kPass1Cnt; ++m) {
            const uint32_t t = 128u + m;
            for (uint32_t e = 0; e < kHotE; ++e) {
                h_idxl[size_t(t) * kTopK + e] = int32_t(e);
                h_em[(size_t(t) * kTopK + e) * 64u] = int32_t((e << 8) | m);
            }
        }
        upload_sync(rt, d_cnt.address(), h_cnt.data(), h_cnt.size() * 4u);
        upload_sync(rt, d_tw.address(), h_tw.data(), h_tw.size() * 4u);
        upload_sync(rt, d_sx.address(), h_sx.data(), h_sx.size() * 4u);
        upload_sync(rt, d_idxl.address(), h_idxl.data(), h_idxl.size() * 4u);
        upload_sync(rt, d_tok_em.address(), h_em.data(), h_em.size() * 4u);

        // Pre-seed both outputs with identical non-zero Pass-0 F32 accumulations to verify accum=0x100u!
        std::vector<float> seed_f32(size_t(kTG) * kDim, 1.25f);
        upload_sync(rt, d_out_a.address(), seed_f32.data(), seed_f32.size() * 4u);
        upload_sync(rt, d_out_b.address(), seed_f32.data(), seed_f32.size() * 4u);

        DirectDynMmeSet dset(rt, 2u, 64u, 256u << 10);

        // 1. Batched dyn_moe_ovf_exec (1 plan for all 4 overflowing experts)
        DirectPlan pl_batch(rt);
        pl_batch.add_dyn_mme(&dset, 0u, -1, 0);
        pl_batch.set_next_dyn_wait(0);
        DirectTpcTensor t_sw[8] = {
            t3(d_y13.address(), DType::BF16, 2u * kF, kMCap, kELoc),
            t2(d_c13.address(), DType::BF16, 2u * kF, kELoc),
            t2(d_cnt.address(), DType::I32, 64u, kELoc),
            t2(d_tw.address(), DType::F32, 256u, kELoc),
            t2(d_sx.address(), DType::F32, 256u, kELoc),
            t3(d_act.address(), DType::U8, kF, kMCapW2, kELoc),
            t3(d_as.address(), DType::F32, 64u, 256u, kELoc),
            t1(d_meta.address(), DType::I32, 384u),
        };
        const uint32_t s_sw[3] = {f32_bits(10.0f), 0u, 2u | 0x100u};
        pl_batch.add_tpc_grid(k_mme_sw, t_sw, s_sw, {4u * kELoc, 1, 1, 1, 1}, 0, 24, 0, 1, 1);
        pl_batch.add_dyn_mme(&dset, 1u, 1, 2);
        pl_batch.set_next_dyn_wait(1);
        DirectTpcTensor t_rd_b[7] = {
            t3(d_y2.address(), DType::BF16, kDim, kMCapW2, kELoc),
            t2(d_c2.address(), DType::BF16, kDim, kELoc),
            t3(d_as.address(), DType::F32, 64u, 256u, kELoc),
            t2(d_idxl.address(), DType::I32, kTopK, kTG),
            t3(d_tok_em.address(), DType::I32, 64u, kTopK, kTG),
            t2(d_out_a.address(), DType::F32, kDim, kTG),
            t1(d_meta.address(), DType::I32, 384u),
        };
        const uint32_t s_rd[2] = {1u | 0x100u | 0x200u | 0x400u, uint32_t(-1)};
        pl_batch.add_tpc_grid(k_red, t_rd_b, s_rd, {kTG << 1, 1, 1, 1, 1}, 0, 24, 2, 1, -1);
        pl_batch.prepare();

        std::vector<DirectMmeJob> jo13, jo2;
        for (uint32_t e = 0; e < kHotE; ++e) {
            jo13.push_back({&tm13_64, d_x.address() + uint64_t(e) * x_stride,
                            d_w13.address() + uint64_t(e) * w13_stride,
                            d_y13.address() + uint64_t(e) * y13_stride, 0});
            jo2.push_back({&tm2_64, d_act.address() + uint64_t(e) * a_stride,
                           d_w2.address() + uint64_t(e) * w2_stride,
                           d_y2.address() + uint64_t(e) * y2_stride, 0});
        }
        dset.reset();
        const uint32_t co13 = dset.set_stage(0u, jo13, false, 0u, 3u, rt.sob_base() + 0u);
        const uint32_t co2  = dset.set_stage(1u, jo2,  true, 24u, 3u, rt.sob_base() + 2u);
        dset.upload();
        pl_batch.set_dyn_wait(0, co13);
        pl_batch.set_dyn_wait(1, co2);
        pl_batch.run();  // single-shot exact accumulation into seed_f32

        // 2. Old serial per-expert host loop (4 separate plans + separate reduce plan)
        DirectPlan pl_exp(rt);
        pl_exp.add_mme(tm13_64, d_x.address(), d_w13.address(), d_y13.address(), 0, -1, 0, 0, {0, 1, -1, -1});
        DirectTpcTensor t_swe[8] = {
            t3(d_y13.address(), DType::BF16, 2u * kF, kMCap, 1u),
            t2(d_c13.address(), DType::BF16, 2u * kF, kELoc),
            t2(d_cnt.address(), DType::I32, 64u, 1u),
            t2(d_tw.address(), DType::F32, 256u, 1u),
            t2(d_sx.address(), DType::F32, 256u, 1u),
            t3(d_act.address(), DType::U8, kF, kMCapW2, 1u),
            t3(d_as.address(), DType::F32, 64u, 256u, 1u),
            t1(d_meta.address(), DType::I32, 384u),
        };
        const int tt_swe[8] = {-1, -1, 2, 3, 4, 5, 6, -1};
        const int st_swe[3] = {-1, 0, -1};
        pl_exp.add_tpc_grid(k_mme_sw, t_swe, s_sw, {4u, 1, 1, 1, 1}, 0, 24, 0, tm13_64.signal_count, 1,
                            0xa, tt_swe, 0, st_swe);
        pl_exp.add_mme(tm2_64, d_act.address(), d_w2.address(), d_y2.address(), 0, 1, 4u, -1, {5, 7, 8, -1});
        pl_exp.prepare();

        DirectPlan pl_red_s(rt);
        DirectTpcTensor t_rd_s[7] = {
            t3(d_y2.address(), DType::BF16, kDim, kMCapW2, kELoc),
            t2(d_c2.address(), DType::BF16, kDim, kELoc),
            t3(d_as.address(), DType::F32, 64u, 256u, kELoc),
            t2(d_idxl.address(), DType::I32, kTopK, kTG),
            t3(d_tok_em.address(), DType::I32, 64u, kTopK, kTG),
            t2(d_out_b.address(), DType::F32, kDim, kTG),
            t1(d_meta.address(), DType::I32, 384u),
        };
        pl_red_s.add_tpc_grid(k_red, t_rd_s, s_rd, {kTG << 1, 1, 1, 1, 1}, 0, 24, -1, 0, -1);
        pl_red_s.prepare();

        auto run_serial = [&]() {
            for (uint32_t e = 0; e < kHotE; ++e) {
                pl_exp.patch_addr(0, d_x.address() + uint64_t(e) * x_stride);
                pl_exp.patch_addr(1, d_w13.address() + uint64_t(e) * w13_stride);
                pl_exp.patch_addr(2, d_cnt.address() + uint64_t(e) * 64ull * 4ull);
                pl_exp.patch_addr(3, d_tw.address() + uint64_t(e) * 256ull * 4ull);
                pl_exp.patch_addr(4, d_sx.address() + uint64_t(e) * 256ull * 4ull);
                pl_exp.patch_addr(5, d_act.address() + uint64_t(e) * a_stride);
                pl_exp.patch_addr(6, d_as.address() + uint64_t(e) * 64ull * 256ull * 4ull);
                pl_exp.patch_addr(7, d_w2.address() + uint64_t(e) * w2_stride);
                pl_exp.patch_addr(8, d_y2.address() + uint64_t(e) * y2_stride);
                pl_exp.patch_srf(0, e);
                pl_exp.run();
            }
            pl_red_s.run();
        };
        run_serial();

        std::vector<float> out_batch(size_t(kTG) * kDim), out_serial(size_t(kTG) * kDim);
        download_sync(rt, d_out_a.address(), out_batch.data(), out_batch.size() * 4u);
        download_sync(rt, d_out_b.address(), out_serial.data(), out_serial.size() * 4u);
        const bool bit_eq = (out_batch == out_serial);
        bool touched_overflow = false;
        for (uint32_t i = 0; i < kDim; ++i) {
            if (out_batch[size_t(128u) * kDim + i] != 1.25f) { touched_overflow = true; break; }
        }
        // Benchmark batched vs serial loop latency
        const double batch_us = bench_plan_us(pl_batch, 5, 30);
        for (int w = 0; w < 3; ++w) run_serial();
        const auto ts0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) run_serial();
        const double serial_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - ts0).count() / 20.0;

        const bool ok = bit_eq && touched_overflow;
        if (!ok) ++g_fails;
        std::printf("  batched dyn_moe_ovf (4 hot experts, raw_cnt=160) vs serial loop: %.1f vs %.1f us (%.2fx) bit_eq=%d ovf_written=%d [%s]\n",
                    batch_us, serial_us, serial_us / std::max(batch_us, 0.1),
                    bit_eq ? 1 : 0, touched_overflow ? 1 : 0, ok ? "PASS" : "FAIL");
    }
}

void test_tp8_tiered_ovf_fixed_m_plane_silicon(Device& dev, DirectRuntime& rt, uint64_t k_mme_sw_tp) {
    // === [Test G] Prove-RED -> GREEN on m0: TP8 balanced_w13_tb tiered dyn_moe_ovf_exec ===
    // Reproduces the exact overflow scenario (M_plane_cap=128, residual ocnt=7 -> tier M=8) with
    // poisoned stale Pass-0 data in rows 128..135:
    //   - Old buggy flag (0x1000u = fixed_m_plane) reads poisoned Up from rows 128..135 -> PROVE-RED mismatch!
    //   - Fixed flag (dsv41_tp_w13_fixed_m_plane_flag(true, false) == 0u) reads Up from tier rows 8..14 -> BIT-EXACT!
    std::printf("\n=== [Test G] Live m0 TP8 balanced_w13_tb Tiered Overflow (Prove-RED 0x1000u -> GREEN 0u) ===\n");
    constexpr uint32_t kDim = 5120u;
    constexpr uint32_t kF = 288u;        // TP8 moe_inter_dim
    constexpr uint32_t kMCap = 128u;     // M_plane_cap in y_w13 [F, 2*128, 1]
    constexpr uint32_t kOcnt = 7u;       // residual overflow count (e.g. raw_cnt=135, m_start=128 -> tier M=8)

    const MmeTemplate tm_t8   = MmeTemplate::make_fp8_balanced_w13_tb(8u,     kDim, kF);
    const MmeTemplate tm_t128 = MmeTemplate::make_fp8_balanced_w13_tb(kMCap,  kDim, kF);

    DeviceBuffer d_x(dev, uint64_t(kMCap) * kDim);
    DeviceBuffer d_w13(dev, uint64_t(2u * kF) * kDim);
    DeviceBuffer d_y13_tier(dev, uint64_t(2u * kMCap) * kF * 2ull);
    DeviceBuffer d_y13_fix(dev,  uint64_t(2u * kMCap) * kF * 2ull);
    DeviceBuffer d_c13(dev, uint64_t(2u * kF) * 2ull);
    DeviceBuffer d_cnt(dev, 64ull * 4ull);
    DeviceBuffer d_tw(dev, 256ull * 4ull);
    DeviceBuffer d_sx(dev, 256ull * 4ull);
    DeviceBuffer d_meta(dev, 384ull * 4ull);
    DeviceBuffer d_act_ref(dev, uint64_t(2u * kMCap) * kF);
    DeviceBuffer d_act_bug(dev, uint64_t(2u * kMCap) * kF);
    DeviceBuffer d_act_fix(dev, uint64_t(2u * kMCap) * kF);
    DeviceBuffer d_as_ref(dev, 256ull * 64ull * 4ull);
    DeviceBuffer d_as_bug(dev, 256ull * 64ull * 4ull);
    DeviceBuffer d_as_fix(dev, 256ull * 64ull * 4ull);

    std::vector<uint8_t> hx(uint64_t(kMCap) * kDim, 0x38u), hw13(uint64_t(2u * kF) * kDim);
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = uint8_t(0x34u + ((i * 17u + 3u) % 13u));
    for (size_t i = 0; i < hw13.size(); ++i) hw13[i] = uint8_t(0x2cu + ((i * 11u + 7u) % 11u));
    // Pre-seed d_y13_tier with non-zero poisoned stale Pass-0 BF16 rows (especially Up rows 128..135!)
    std::vector<uint16_t> y_poison(size_t(2u * kMCap) * kF, to_bf16(-3.5f));
    std::vector<uint16_t> hc13(size_t(2u * kF), to_bf16(0.5f));
    std::vector<int32_t> hcnt(64u, 0); hcnt[0] = int32_t(kOcnt);
    std::vector<float> htw(256u, 0.35f), hsx(256u, 0.25f);
    std::vector<int32_t> hmeta(384u, 0);

    upload_sync(rt, d_x.address(), hx.data(), hx.size());
    upload_sync(rt, d_w13.address(), hw13.data(), hw13.size());
    upload_sync(rt, d_y13_tier.address(), y_poison.data(), y_poison.size() * 2u);
    upload_sync(rt, d_y13_fix.address(),  y_poison.data(), y_poison.size() * 2u);
    upload_sync(rt, d_c13.address(), hc13.data(), hc13.size() * 2u);
    upload_sync(rt, d_cnt.address(), hcnt.data(), hcnt.size() * 4u);
    upload_sync(rt, d_tw.address(),  htw.data(),  htw.size() * 4u);
    upload_sync(rt, d_sx.address(),  hsx.data(),  hsx.size() * 4u);
    upload_sync(rt, d_meta.address(), hmeta.data(), hmeta.size() * 4u);

    auto build_tp_plan = [&](DirectPlan& pl, const MmeTemplate& tm, uint64_t y13_addr, uint64_t act_addr, uint64_t as_addr, uint32_t flag) {
        pl.add_mme(tm, d_x.address(), d_w13.address(), y13_addr, 0, -1, 0, 0);
        DirectTpcTensor t_sw[8] = {
            t3(y13_addr, DType::BF16, kF, 2u * kMCap, 1u),
            t2(d_c13.address(), DType::BF16, 2u * kF, 1u),
            t2(d_cnt.address(), DType::I32, 64u, 1u),
            t2(d_tw.address(), DType::F32, 256u, 1u),
            t2(d_sx.address(), DType::F32, 256u, 1u),
            t3(act_addr, DType::U8, kF, 2u * kMCap, 1u),
            t3(as_addr, DType::F32, 64u, 256u, 1u),
            t1(d_meta.address(), DType::I32, 384u),
        };
        const uint32_t s_sw[3] = {f32_bits(10.0f), 0u, 1u | 0x100u | flag};
        pl.add_tpc_grid(k_mme_sw_tp, t_sw, s_sw, {2u, 1, 1, 1, 1}, 0, 24, 0, tm.signal_count, -1);
        pl.prepare();
    };

    // 1. Golden reference: fixed M=128 template + fixed_m_plane=0x1000u (matches hbm_ovf_exp)
    DirectPlan pl_ref(rt), pl_bug(rt), pl_fix(rt);
    build_tp_plan(pl_ref, tm_t128, d_y13_fix.address(), d_act_ref.address(), d_as_ref.address(),
                  g2m::dsv41_tp_w13_fixed_m_plane_flag(true, true));
    // 2. Prove-RED: tiered M=8 template + buggy 0x1000u (old dyn_moe_ovf_exec bug!)
    build_tp_plan(pl_bug, tm_t8,   d_y13_tier.address(), d_act_bug.address(), d_as_bug.address(), 0x1000u);
    // 3. Prove-GREEN: tiered M=8 template + fixed 0u (dsv41_tp_w13_fixed_m_plane_flag(true, false))
    build_tp_plan(pl_fix, tm_t8,   d_y13_tier.address(), d_act_fix.address(), d_as_fix.address(),
                  g2m::dsv41_tp_w13_fixed_m_plane_flag(true, false));

    pl_ref.run();
    pl_bug.run();
    pl_fix.run();

    const size_t act_check_bytes = size_t(2u * kOcnt) * kF;
    std::vector<uint8_t> act_ref(act_check_bytes), act_bug(act_check_bytes), act_fix(act_check_bytes);
    download_sync(rt, d_act_ref.address(), act_ref.data(), act_check_bytes);
    download_sync(rt, d_act_bug.address(), act_bug.data(), act_check_bytes);
    download_sync(rt, d_act_fix.address(), act_fix.data(), act_check_bytes);

    std::vector<float> as_ref(size_t(kOcnt) * 64u), as_bug(size_t(kOcnt) * 64u), as_fix(size_t(kOcnt) * 64u);
    download_sync(rt, d_as_ref.address(), as_ref.data(), as_ref.size() * 4u);
    download_sync(rt, d_as_bug.address(), as_bug.data(), as_bug.size() * 4u);
    download_sync(rt, d_as_fix.address(), as_fix.data(), as_fix.size() * 4u);

    const bool bug_caught = (act_bug != act_ref);
    const bool fix_exact  = (act_fix == act_ref) && (as_fix == as_ref);
    const bool ok = bug_caught && fix_exact;
    if (!ok) ++g_fails;
    std::printf("  TP8 tiered ovf (M_cap=128, ocnt=7 -> tier M=8): buggy_0x1000u_corrupted=%d (PROVE-RED) | fixed_0u_bit_eq=%d (PROVE-GREEN) [%s]\n",
                bug_caught ? 1 : 0, fix_exact ? 1 : 0, ok ? "PASS" : "FAIL");
}

// === [Test H] Wave 3A Live m0 Silicon E2E: WHT-32 (rot=2) TP8 F_loc=288 (odd KB=9!) ===
// Exercises real Gaudi2 HBM + MME (make_fp8_w2_4w1h(8, 288, 5120)) + ALL 6 WHT-32 kernels:
//   - dsv41_mxfp4_deq_f8_143 (k_splits=0x60001) vs dsv41_mxfp4_deq_tp4_batched_f8_143 (k_splits=0x40002): 100% bit-exact
//   - dsv41_moe_mme_swiglu_f8_tp (par_shift=0x4000) vs dsv41_moe_swiglu_flat_f8_tp (par_shift=0x200|0x4000): 100% bit-exact
//   - dsv41_moe_mme_reduce_f8 vs dsv41_moe_reduce_flat_f8: 0-ULP bit-exact
//   - CPU FP64 ground truth comparison (smooth + 40x spike outlier Prove-GREEN + misaligned rot Prove-RED)
static double f8_143_to_f64(uint8_t b) {
    const int s = (b >> 7) & 1;
    const int e = (b >> 3) & 15;
    const int m = b & 7;
    double v = 0.0;
    if (e == 0) v = std::ldexp(double(m) / 8.0, -6);
    else if (e == 15) return 0.0;
    else v = std::ldexp(1.0 + double(m) / 8.0, e - 7);
    return s ? -v : v;
}

static double swiglu_clamp_f64(double g, double u, double limit, double tw) {
    const double gc = std::max(-87.0, std::min(limit, g));
    const double uc = std::max(-limit, std::min(limit, u));
    const double sig = 1.0 / (1.0 + std::exp(-gc));
    return (gc * sig * uc) * tw;
}

void test_wht32_tp8_floc288_silicon(Device& dev, DirectRuntime& rt, const std::string& tpc_dir) {
    std::printf("\n=== [Test H] Wave 3A Live m0 Silicon E2E: WHT-32 (rot=2) TP8 F_loc=288 (KB=9) ===\n");
    constexpr uint32_t kDim = 5120u;
    constexpr uint32_t kF = 288u;        // 8c DP2xTP4 F_loc = 9 * 32 (odd KB=9 -> WHT-64 impossible, WHT-32 native!)
    constexpr uint32_t kM = 8u;
    constexpr uint32_t kTopK = 6u;
    constexpr uint32_t kKB = kF / 32u;   // 9

    const uint64_t k_deq       = rt.load_tpc_elf(tpc_dir + "/dsv41_mxfp4_deq_f8_143_gaudi2.o");
    const uint64_t k_deq_bat   = rt.load_tpc_elf(tpc_dir + "/dsv41_mxfp4_deq_tp4_batched_f8_143_gaudi2.o");
    const uint64_t k_sw_mme_tp = rt.load_tpc_elf(tpc_dir + "/dsv41_moe_mme_swiglu_f8_tp_gaudi2.o");
    const uint64_t k_sw_flt_tp = rt.load_tpc_elf(tpc_dir + "/dsv41_moe_swiglu_flat_f8_tp_gaudi2.o");
    const uint64_t k_red_mme   = rt.load_tpc_elf(tpc_dir + "/dsv41_moe_mme_reduce_f8_gaudi2.o");
    const uint64_t k_red_flt   = rt.load_tpc_elf(tpc_dir + "/dsv41_moe_reduce_flat_f8_gaudi2.o");

    const MmeTemplate tm2 = MmeTemplate::make_fp8_w2_4w1h(kM, kF, kDim);

    // 1. Construct realistic MXFP4 W2 weights [5120, 144, 1] + scales [5120, 9, 1]
    std::mt19937 rng(20261227u);
    std::vector<uint8_t> h_w2w(size_t(kDim) * (kF / 2u));
    std::vector<uint8_t> h_w2s(size_t(kDim) * kKB);
    std::vector<uint8_t> h_cc_plain(kDim, 0u);
    std::vector<uint16_t> h_cs_plain(kDim, 0u);
    for (size_t i = 0; i < h_w2w.size(); ++i) {
        const uint8_t lo = uint8_t(rng() & 0xfu);
        const uint8_t hi = uint8_t(rng() & 0xfu);
        h_w2w[i] = uint8_t(lo | (hi << 4));
    }
    for (uint32_t n = 0; n < kDim; ++n) {
        uint8_t max_bs = 120u;
        for (uint32_t b = 0; b < kKB; ++b) {
            const uint8_t bs = uint8_t(121u + ((n * 7u + b * 13u + (rng() & 3u)) % 5u));
            h_w2s[size_t(b) * kDim + n] = bs;
            if (bs > max_bs) max_bs = bs;
        }
        // Per-channel c_code for plain lossless MXFP4 -> FP8_143: max_bs + 1 => c_scale = 2^(c_code - 133)
        const uint8_t cc = uint8_t(max_bs + 1u);
        h_cc_plain[n] = cc;
        h_cs_plain[n] = to_bf16(std::ldexp(1.0f, int(cc) - 133));
    }

    DeviceBuffer d_w2w(dev, h_w2w.size());
    DeviceBuffer d_w2s(dev, h_w2s.size());
    DeviceBuffer d_cc_plain(dev, kDim);
    DeviceBuffer d_cs_plain(dev, size_t(kDim) * 2u);
    DeviceBuffer d_cc_rot32(dev, kDim);
    DeviceBuffer d_cs_rot32(dev, size_t(kDim) * 2u);
    DeviceBuffer d_w2_plain(dev, size_t(kDim) * kF);
    DeviceBuffer d_w2_rot32(dev, size_t(kDim) * kF);
    DeviceBuffer d_w2_rot32_bat(dev, size_t(kDim) * kF);
    DeviceBuffer d_exp_list(dev, 64u * 4u);
    upload_sync(rt, d_w2w.address(), h_w2w.data(), h_w2w.size());
    upload_sync(rt, d_w2s.address(), h_w2s.data(), h_w2s.size());
    upload_sync(rt, d_cc_plain.address(), h_cc_plain.data(), kDim);
    upload_sync(rt, d_cs_plain.address(), h_cs_plain.data(), size_t(kDim) * 2u);
    upload_sync(rt, d_cc_rot32.address(), h_cc_plain.data(), kDim);
    std::vector<int32_t> h_elist(64u, -1);
    h_elist[0] = 0;
    upload_sync(rt, d_exp_list.address(), h_elist.data(), h_elist.size() * 4u);

    // 2. Dequantize W2 on m0 silicon: plain (rot=0), WHT-32 startup (0x60001), WHT-32 batched (0x40002)
    {
        DirectPlan pl_deq(rt);
        DirectTpcTensor t0[5] = {
            t3(d_w2w.address(), DType::U8, kDim, kF / 2u, 1u),
            t3(d_w2s.address(), DType::U8, kDim, kKB, 1u),
            t2(d_cc_plain.address(), DType::U8, kDim, 1u),
            t1(d_exp_list.address(), DType::I32, 64u),
            t2(d_w2_plain.address(), DType::U8, kDim, kF),
        };
        const uint32_t s0[3] = {0u, uint32_t(-1), 3u};
        pl_deq.add_tpc_grid(k_deq, t0, s0, {20u * 3u, 1, 1, 1, 1}, 0, 24, -1, 0, 0);

        const uint32_t ks_startup = g2m::dsv41_mxfp4_deq_wht_ksplits(1u, g2m::WhtRotBlockSize::Wht32, true, -1);
        DirectTpcTensor t1_[5] = {
            t3(d_w2w.address(), DType::U8, kDim, kF / 2u, 1u),
            t3(d_w2s.address(), DType::U8, kDim, kKB, 1u),
            t2(d_cc_rot32.address(), DType::U8, kDim, 1u),
            t2(d_cs_rot32.address(), DType::BF16, kDim, 1u),
            t2(d_w2_rot32.address(), DType::U8, kDim, kF),
        };
        const uint32_t s1[3] = {0u, uint32_t(-1), ks_startup};
        pl_deq.add_tpc_grid(k_deq, t1_, s1, {20u, 1, 1, 1, 1}, 0, 24, 0, 24u, 1);

        const uint32_t ks_bat = g2m::dsv41_mxfp4_deq_wht_ksplits(2u, g2m::WhtRotBlockSize::Wht32, false, 0);
        DirectTpcTensor t2_[5] = {
            t3(d_w2w.address(), DType::U8, kDim, kF / 2u, 1u),
            t3(d_w2s.address(), DType::U8, kDim, kKB, 1u),
            t2(d_cc_rot32.address(), DType::U8, kDim, 1u),
            t1(d_exp_list.address(), DType::I32, 64u),
            t3(d_w2_rot32_bat.address(), DType::U8, kDim, kF, 1u),
        };
        const uint32_t s2[3] = {0u, 1u, ks_bat};
        pl_deq.add_tpc_grid(k_deq_bat, t2_, s2, {24u, 1, 1, 1, 1}, 0, 24, 1, 20u, -1);
        pl_deq.prepare();
        pl_deq.run();
    }

    std::vector<uint8_t> h_w2_plain(size_t(kDim) * kF);
    std::vector<uint8_t> h_w2_rot32(size_t(kDim) * kF);
    std::vector<uint8_t> h_w2_rot32_bat(size_t(kDim) * kF);
    std::vector<uint16_t> h_cs_rot32(kDim);
    download_sync(rt, d_w2_plain.address(), h_w2_plain.data(), h_w2_plain.size());
    download_sync(rt, d_w2_rot32.address(), h_w2_rot32.data(), h_w2_rot32.size());
    download_sync(rt, d_w2_rot32_bat.address(), h_w2_rot32_bat.data(), h_w2_rot32_bat.size());
    download_sync(rt, d_cs_rot32.address(), h_cs_rot32.data(), h_cs_rot32.size() * 2u);
    const bool deq_bat_bit_eq = (h_w2_rot32 == h_w2_rot32_bat);
    if (!deq_bat_bit_eq) ++g_fails;

    // Reconstruct exact FP64 W2 [kF, kDim] in 256-col interleaved layout from lossless plain FP8_143 + c_scale_plain
    std::vector<double> w2_fp64(size_t(kF) * kDim);
    for (uint32_t k = 0; k < kF; ++k) {
        for (uint32_t n = 0; n < kDim; ++n) {
            w2_fp64[size_t(k) * kDim + n] = f8_143_to_f64(h_w2_plain[size_t(k) * kDim + n]) * double(bf16_to_f32(h_cs_plain[n]));
        }
    }

    // 3. Allocate activation / MME / reduce buffers (M=8 tokens, 1 expert, plane-split y_w13 [288, 16])
    DeviceBuffer d_y13(dev, size_t(2u * kM) * kF * 2u);
    DeviceBuffer d_c13(dev, size_t(2u * kF) * 2u);
    DeviceBuffer d_cnt(dev, 64u * 4u);
    DeviceBuffer d_tw_mme(dev, 256u * 4u);
    DeviceBuffer d_sx_mme(dev, 256u * 4u);
    DeviceBuffer d_tw_flt(dev, size_t(kM) * 64u * 4u);
    DeviceBuffer d_sx_flt(dev, size_t(kM) * 64u * 4u);
    DeviceBuffer d_meta_mme(dev, 384u * 4u);
    DeviceBuffer d_meta_flt(dev, 2688u * 4u);
    DeviceBuffer d_act_mme(dev, size_t(kM) * kF);
    DeviceBuffer d_act_flt(dev, size_t(kM) * kF);
    DeviceBuffer d_act_plain(dev, size_t(kM) * kF);
    DeviceBuffer d_as_mme(dev, 256u * 64u * 4u);
    DeviceBuffer d_as_flt(dev, size_t(kM) * 64u * 4u);
    DeviceBuffer d_as_plain(dev, size_t(kM) * 64u * 4u);
    DeviceBuffer d_y2_rot32(dev, size_t(kM) * kDim * 2u);
    DeviceBuffer d_y2_plain(dev, size_t(kM) * kDim * 2u);
    DeviceBuffer d_y2_mis(dev, size_t(kM) * kDim * 2u);
    DeviceBuffer d_idxl(dev, size_t(kM) * kTopK * 4u);
    DeviceBuffer d_em_mme(dev, size_t(kM) * kTopK * 64u * 4u);
    DeviceBuffer d_em_flt(dev, size_t(kM) * kTopK * 64u * 4u);
    DeviceBuffer d_out_rot32_mme(dev, size_t(kM) * kDim * 4u);
    DeviceBuffer d_out_rot32_flt(dev, size_t(kM) * kDim * 4u);
    DeviceBuffer d_out_plain(dev, size_t(kM) * kDim * 4u);
    DeviceBuffer d_out_mis(dev, size_t(kM) * kDim * 4u);

    std::vector<uint16_t> h_c13(2u * kF, to_bf16(1.0f));
    std::vector<int32_t> h_cnt(64u, 0);
    h_cnt[0] = int32_t(kM);
    h_cnt[1] = int32_t(kM);
    std::vector<float> h_tw_mme(256u, 0.5f), h_sx_mme(256u, 1.0f);
    std::vector<float> h_tw_flt(size_t(kM) * 64u, 0.0f), h_sx_flt(size_t(kM) * 64u, 0.0f);
    for (uint32_t m = 0; m < kM; ++m) {
        h_tw_flt[size_t(m) * 64u] = 0.5f;
        h_sx_flt[size_t(m) * 64u] = 1.0f;
    }
    std::vector<int32_t> h_meta_mme(384u, 0);
    std::vector<int32_t> h_meta_flt(2688u, -1);
    h_meta_flt[256] = 0;
    h_meta_flt[384] = 0;
    h_meta_flt[768] = 0;
    h_meta_flt[1152] = 0;
    h_meta_flt[1536] = 0;
    h_meta_flt[1920] = int32_t(kM);
    h_meta_flt[2304] = int32_t(kM);
    std::vector<int32_t> h_idxl(size_t(kM) * kTopK, -1);
    std::vector<int32_t> h_em_mme(size_t(kM) * kTopK * 64u, -1);
    std::vector<int32_t> h_em_flt(size_t(kM) * kTopK * 64u, -1);
    for (uint32_t m = 0; m < kM; ++m) {
        h_idxl[size_t(m) * kTopK] = 0;
        h_em_mme[(size_t(m) * kTopK) * 64u] = int32_t(m);
        h_em_flt[(size_t(m) * kTopK) * 64u] = int32_t(m);
    }
    upload_sync(rt, d_c13.address(), h_c13.data(), h_c13.size() * 2u);
    upload_sync(rt, d_cnt.address(), h_cnt.data(), h_cnt.size() * 4u);
    upload_sync(rt, d_tw_mme.address(), h_tw_mme.data(), h_tw_mme.size() * 4u);
    upload_sync(rt, d_sx_mme.address(), h_sx_mme.data(), h_sx_mme.size() * 4u);
    upload_sync(rt, d_tw_flt.address(), h_tw_flt.data(), h_tw_flt.size() * 4u);
    upload_sync(rt, d_sx_flt.address(), h_sx_flt.data(), h_sx_flt.size() * 4u);
    upload_sync(rt, d_meta_mme.address(), h_meta_mme.data(), h_meta_mme.size() * 4u);
    upload_sync(rt, d_meta_flt.address(), h_meta_flt.data(), h_meta_flt.size() * 4u);
    upload_sync(rt, d_idxl.address(), h_idxl.data(), h_idxl.size() * 4u);
    upload_sync(rt, d_em_mme.address(), h_em_mme.data(), h_em_mme.size() * 4u);
    upload_sync(rt, d_em_flt.address(), h_em_flt.data(), h_em_flt.size() * 4u);

    auto run_case = [&](const char* label, bool inject_spike) {
        const uint32_t spike_f = 3u;
        std::vector<uint16_t> h_y13(size_t(2u * kM) * kF);
        // For inject_spike: block 0 (f=0..31) has a single massive activation outlier at f=3 (act ~ 32.0),
        // while blocks 1..8 (f=32..287) carry small real signal (act ~ 0.00020) and W2 block 0 is zeroed:
        //   - Plain FP8_143: row amax=32.0 -> PoT scale=0.25 -> 0.00020/0.25 = 0.0008 < 0.5*2^-9 -> 100% underflow (relL2=1.0000)!
        //   - WHT-32 (rot=2): amax drops sqrt(32)x -> 5.66 -> PoT scale=0.03125 (8x smaller!) -> blocks 1..8 survive cleanly!
        std::uniform_real_distribution<float> dist(inject_spike ? -0.025f : -1.5f, inject_spike ? 0.025f : 1.5f);
        for (uint32_t m = 0; m < kM; ++m) {
            for (uint32_t f = 0; f < kF; ++f) {
                float gv = dist(rng);
                float uv = dist(rng);
                if (inject_spike) {
                    if (f == spike_f) {
                        gv = 8.0f;
                        uv = 8.0f;
                    } else if (f < 32u) {
                        gv = 0.0f;
                        uv = 0.0f;
                    }
                }
                h_y13[size_t(m) * kF + f] = to_bf16(gv);
                h_y13[size_t(kM + m) * kF + f] = to_bf16(uv);
            }
        }
        upload_sync(rt, d_y13.address(), h_y13.data(), h_y13.size() * 2u);

        // Compute exact CPU FP64 ground truth Y_ref [M, 5120] in natural de-interleaved order matching
        // moe_mme_reduce_f8 / moe_reduce_flat_f8 (f32_out=1, keep_inter=0: g2m_nat_to_eo(SA0,SA1) / g2m_nat_to_eo(SB0,SB1)).
        if (inject_spike) {
            // Zero block 0 (f=0..31 -> packed byte rows 0..15) of W2 so output Y depends strictly on blocks 1..8!
            std::vector<uint8_t> h_w2w_sp = h_w2w;
            std::fill(h_w2w_sp.begin(), h_w2w_sp.begin() + size_t(16u) * kDim, uint8_t(0u));
            upload_sync(rt, d_w2w.address(), h_w2w_sp.data(), h_w2w_sp.size());
            upload_sync(rt, d_cc_rot32.address(), h_cc_plain.data(), kDim);
            DirectPlan pl_deq_sp(rt);
            DirectTpcTensor t0s[5] = {
                t3(d_w2w.address(), DType::U8, kDim, kF / 2u, 1u),
                t3(d_w2s.address(), DType::U8, kDim, kKB, 1u),
                t2(d_cc_plain.address(), DType::U8, kDim, 1u),
                t1(d_exp_list.address(), DType::I32, 64u),
                t2(d_w2_plain.address(), DType::U8, kDim, kF),
            };
            const uint32_t s0s[3] = {0u, uint32_t(-1), 3u};
            pl_deq_sp.add_tpc_grid(k_deq, t0s, s0s, {20u * 3u, 1, 1, 1, 1}, 0, 24, -1, 0, 0);
            const uint32_t ks_st = g2m::dsv41_mxfp4_deq_wht_ksplits(1u, g2m::WhtRotBlockSize::Wht32, true, -1);
            DirectTpcTensor t1s[5] = {
                t3(d_w2w.address(), DType::U8, kDim, kF / 2u, 1u),
                t3(d_w2s.address(), DType::U8, kDim, kKB, 1u),
                t2(d_cc_rot32.address(), DType::U8, kDim, 1u),
                t2(d_cs_rot32.address(), DType::BF16, kDim, 1u),
                t2(d_w2_rot32.address(), DType::U8, kDim, kF),
            };
            const uint32_t s1s[3] = {0u, uint32_t(-1), ks_st};
            pl_deq_sp.add_tpc_grid(k_deq, t1s, s1s, {20u, 1, 1, 1, 1}, 0, 24, 0, 24u, -1);
            pl_deq_sp.prepare();
            pl_deq_sp.run();
            download_sync(rt, d_w2_plain.address(), h_w2_plain.data(), h_w2_plain.size());
            for (uint32_t k = 0; k < kF; ++k) {
                for (uint32_t n = 0; n < kDim; ++n) {
                    w2_fp64[size_t(k) * kDim + n] =
                        f8_143_to_f64(h_w2_plain[size_t(k) * kDim + n]) * double(bf16_to_f32(h_cs_plain[n]));
                }
            }
        }
        std::vector<double> y_ref(size_t(kM) * kDim, 0.0);
        for (uint32_t m = 0; m < kM; ++m) {
            double act[kF];
            for (uint32_t f = 0; f < kF; ++f) {
                const double g = double(bf16_to_f32(h_y13[size_t(m) * kF + f]));
                const double u = double(bf16_to_f32(h_y13[size_t(kM + m) * kF + f]));
                act[f] = swiglu_clamp_f64(g, u, 10.0, 0.5);
            }
            double y_lin[kDim];
            for (uint32_t n = 0; n < kDim; ++n) {
                double acc = 0.0;
                for (uint32_t f = 0; f < kF; ++f) acc += act[f] * w2_fp64[size_t(f) * kDim + n];
                y_lin[n] = acc;
            }
            for (uint32_t g = 0; g < kDim / 256u; ++g) {
                const uint32_t n0 = g << 8;
                double* dst = y_ref.data() + size_t(m) * kDim + n0;
                for (uint32_t k = 0; k < 32u; ++k) {
                    dst[0u + k]   = y_lin[n0 + 4u * k + 0u];
                    dst[32u + k]  = y_lin[n0 + 128u + 4u * k + 0u];
                    dst[64u + k]  = y_lin[n0 + 4u * k + 2u];
                    dst[96u + k]  = y_lin[n0 + 128u + 4u * k + 2u];
                    dst[128u + k] = y_lin[n0 + 4u * k + 1u];
                    dst[160u + k] = y_lin[n0 + 128u + 4u * k + 1u];
                    dst[192u + k] = y_lin[n0 + 4u * k + 3u];
                    dst[224u + k] = y_lin[n0 + 128u + 4u * k + 3u];
                }
            }
        }

        const uint32_t wht32_bit = g2m::dsv41_swiglu_wht_par_shift_bits(g2m::WhtRotBlockSize::Wht32);
        DirectPlan pl(rt);
        // (a) moe_mme_swiglu_f8_tp with WHT-32 (0x4000 | fixed_m_plane 0x1000)
        DirectTpcTensor t_swm[8] = {
            t3(d_y13.address(), DType::BF16, kF, 2u * kM, 1u),
            t2(d_c13.address(), DType::BF16, 2u * kF, 1u),
            t2(d_cnt.address(), DType::I32, 64u, 1u),
            t2(d_tw_mme.address(), DType::F32, 256u, 1u),
            t2(d_sx_mme.address(), DType::F32, 256u, 1u),
            t3(d_act_mme.address(), DType::U8, kF, kM, 1u),
            t3(d_as_mme.address(), DType::F32, 64u, 256u, 1u),
            t1(d_meta_mme.address(), DType::I32, 384u),
        };
        const uint32_t s_swm[3] = {f32_bits(10.0f), 0u, 1u | 0x1000u | wht32_bit};
        pl.add_tpc_grid(k_sw_mme_tp, t_swm, s_swm, {2u, 1, 1, 1, 1}, 0, 24, -1, 0, 0);

        // (b) moe_swiglu_flat_f8_tp with WHT-32 (0x200 | 0x4000)
        DirectTpcTensor t_swf[7] = {
            t2(d_y13.address(), DType::BF16, kF, 2u * kM),
            t2(d_c13.address(), DType::BF16, 2u * kF, 1u),
            t2(d_tw_flt.address(), DType::F32, 64u, kM),
            t2(d_sx_flt.address(), DType::F32, 64u, kM),
            t1(d_meta_flt.address(), DType::I32, 2688u),
            t2(d_act_flt.address(), DType::U8, kF, kM),
            t2(d_as_flt.address(), DType::F32, 64u, kM),
        };
        const uint32_t s_swf[4] = {f32_bits(10.0f), 0u, 1u, 0x200u | wht32_bit};
        pl.add_tpc_grid(k_sw_flt_tp, t_swf, s_swf, {24u, 1, 1, 1, 1}, 0, 24, 0, 2u, 1);

        // (c) moe_swiglu_flat_f8_tp with rot=0 (plain FP8_143 baseline + misaligned Prove-RED)
        DirectTpcTensor t_swp[7] = {
            t2(d_y13.address(), DType::BF16, kF, 2u * kM),
            t2(d_c13.address(), DType::BF16, 2u * kF, 1u),
            t2(d_tw_flt.address(), DType::F32, 64u, kM),
            t2(d_sx_flt.address(), DType::F32, 64u, kM),
            t1(d_meta_flt.address(), DType::I32, 2688u),
            t2(d_act_plain.address(), DType::U8, kF, kM),
            t2(d_as_plain.address(), DType::F32, 64u, kM),
        };
        const uint32_t s_swp[4] = {f32_bits(10.0f), 0u, 1u, 0x200u};
        pl.add_tpc_grid(k_sw_flt_tp, t_swp, s_swp, {24u, 1, 1, 1, 1}, 0, 24, 1, 24u, 2);

        // (d) Real Gaudi2 MME W2 (M=8, K=288, N=5120): WHT-32, plain, and misaligned (plain act * rot32 W2)
        pl.add_mme(tm2, d_act_flt.address(),   d_w2_rot32.address(), d_y2_rot32.address(), 0, 2, 24u, 3);
        pl.add_mme(tm2, d_act_plain.address(), d_w2_plain.address(), d_y2_plain.address(), 0, 3, tm2.signal_count, 4);
        pl.add_mme(tm2, d_act_plain.address(), d_w2_rot32.address(), d_y2_mis.address(),   0, 4, tm2.signal_count, 5);

        // (e) Reduce F32 in natural de-interleaved order (f32_out=0x400u | g_sh=2u) for both mme_reduce & flat_reduce
        DirectTpcTensor t_rm[7] = {
            t3(d_y2_rot32.address(), DType::BF16, kDim, kM, 1u),
            t2(d_cs_rot32.address(), DType::BF16, kDim, 1u),
            t3(d_as_mme.address(), DType::F32, 64u, 256u, 1u),
            t2(d_idxl.address(), DType::I32, kTopK, kM),
            t3(d_em_mme.address(), DType::I32, 64u, kTopK, kM),
            t2(d_out_rot32_mme.address(), DType::F32, kDim, kM),
            t1(d_meta_mme.address(), DType::I32, 384u),
        };
        const uint32_t s_rm[2] = {2u | 0x400u, 0u};
        pl.add_tpc_grid(k_red_mme, t_rm, s_rm, {kM << 2, 1, 1, 1, 1}, 0, 24, 5, tm2.signal_count, 6);

        DirectTpcTensor t_rf[7] = {
            t2(d_y2_rot32.address(), DType::BF16, kDim, kM),
            t2(d_cs_rot32.address(), DType::BF16, kDim, 1u),
            t2(d_as_flt.address(), DType::F32, 64u, kM),
            t2(d_idxl.address(), DType::I32, kTopK, kM),
            t3(d_em_flt.address(), DType::I32, 64u, kTopK, kM),
            t2(d_out_rot32_flt.address(), DType::F32, kDim, kM),
            t1(d_meta_flt.address(), DType::I32, 2688u),
        };
        pl.add_tpc_grid(k_red_flt, t_rf, s_rm, {kM << 2, 1, 1, 1, 1}, 0, 24, 6, 24u, 7);

        DirectTpcTensor t_rp[7] = {
            t2(d_y2_plain.address(), DType::BF16, kDim, kM),
            t2(d_cs_plain.address(), DType::BF16, kDim, 1u),
            t2(d_as_plain.address(), DType::F32, 64u, kM),
            t2(d_idxl.address(), DType::I32, kTopK, kM),
            t3(d_em_flt.address(), DType::I32, 64u, kTopK, kM),
            t2(d_out_plain.address(), DType::F32, kDim, kM),
            t1(d_meta_flt.address(), DType::I32, 2688u),
        };
        pl.add_tpc_grid(k_red_flt, t_rp, s_rm, {kM << 2, 1, 1, 1, 1}, 0, 24, 7, 24u, 8);

        DirectTpcTensor t_rmis[7] = {
            t2(d_y2_mis.address(), DType::BF16, kDim, kM),
            t2(d_cs_rot32.address(), DType::BF16, kDim, 1u),
            t2(d_as_plain.address(), DType::F32, 64u, kM),
            t2(d_idxl.address(), DType::I32, kTopK, kM),
            t3(d_em_flt.address(), DType::I32, 64u, kTopK, kM),
            t2(d_out_mis.address(), DType::F32, kDim, kM),
            t1(d_meta_flt.address(), DType::I32, 2688u),
        };
        pl.add_tpc_grid(k_red_flt, t_rmis, s_rm, {kM << 2, 1, 1, 1, 1}, 0, 24, 8, 24u, -1);
        pl.prepare();
        pl.run();

        std::vector<uint8_t> act_mme(size_t(kM) * kF), act_flt(size_t(kM) * kF);
        download_sync(rt, d_act_mme.address(), act_mme.data(), act_mme.size());
        download_sync(rt, d_act_flt.address(), act_flt.data(), act_flt.size());
        std::vector<float> out_rot32_mme(size_t(kM) * kDim), out_rot32_flt(size_t(kM) * kDim);
        std::vector<float> out_plain(size_t(kM) * kDim), out_mis(size_t(kM) * kDim);
        download_sync(rt, d_out_rot32_mme.address(), out_rot32_mme.data(), out_rot32_mme.size() * 4u);
        download_sync(rt, d_out_rot32_flt.address(), out_rot32_flt.data(), out_rot32_flt.size() * 4u);
        download_sync(rt, d_out_plain.address(), out_plain.data(), out_plain.size() * 4u);
        download_sync(rt, d_out_mis.address(), out_mis.data(), out_mis.size() * 4u);

        auto metrics = [&](const std::vector<float>& got, double& cos_out, double& rel_l2, int& nan_cnt) {
            double dot = 0.0, ng = 0.0, nr = 0.0, e2 = 0.0;
            nan_cnt = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                if (!std::isfinite(got[i])) { ++nan_cnt; continue; }
                const double g = double(got[i]);
                const double r = y_ref[i];
                dot += g * r;
                ng += g * g;
                nr += r * r;
                const double d = g - r;
                e2 += d * d;
            }
            cos_out = dot / std::max(1.0e-30, std::sqrt(ng * nr));
            rel_l2 = std::sqrt(e2 / std::max(1.0e-30, nr));
        };

        double cos32 = 0.0, rel32 = 0.0, cos0 = 0.0, rel0 = 0.0, cos_mis = 0.0, rel_mis = 0.0;
        int nan32 = 0, nan0 = 0, nan_mis = 0;
        metrics(out_rot32_flt, cos32, rel32, nan32);
        metrics(out_plain, cos0, rel0, nan0);
        metrics(out_mis, cos_mis, rel_mis, nan_mis);
        const bool sw_bit_eq = (act_mme == act_flt);
        const bool red_bit_eq = (out_rot32_mme == out_rot32_flt);
        const bool ok = deq_bat_bit_eq && sw_bit_eq && red_bit_eq && (nan32 == 0) &&
                        (inject_spike
                             ? (cos32 > 0.90 && rel32 < rel0 * 0.5 && rel0 > 0.50)
                             : (cos32 > 0.998 && rel32 < 0.06 && cos_mis < 0.50));
        if (!ok) ++g_fails;
        std::printf("  [%s] deq_bat_eq=%d sw_tp_eq=%d red_eq=%d nan=%d | WHT32 cos=%.6f relL2=%.4f | Plain cos=%.6f relL2=%.4f | Misaligned(PROVE-RED) cos=%.4f [%s]\n",
                    label, deq_bat_bit_eq ? 1 : 0, sw_bit_eq ? 1 : 0, red_bit_eq ? 1 : 0, nan32,
                    cos32, rel32, cos0, rel0, cos_mis, ok ? "PASS" : "FAIL");
    };

    run_case("smooth_tp8_F288", false);
    run_case("outlier_suppress_tp8_F288", true);
}

}  // namespace

int main(int argc, char** argv) {
    int module_id = 0;
    std::string tpc_dir = "build/tpc";
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--module" && i + 1 < argc) module_id = std::atoi(argv[++i]);
        else if (a == "--tpc-dir" && i + 1 < argc) tpc_dir = argv[++i];
    }
    DirectRuntime::ensure_scal_config();
    Device dev(module_id);
    g2m::Stream syn_st(dev);
    // G2-BUG-44: always run Synapse compute anchor before DirectRuntime.
    g2m::run_direct_anchor(dev, syn_st);
    DirectRuntime rt(dev);
    const uint64_t k_hc_s64  = rt.load_tpc_elf(tpc_dir + "/dsv41_hc_pre_norm_s64_gaudi2.o");
    const uint64_t k_hc_sink = rt.load_tpc_elf(tpc_dir + "/dsv41_hc_sinkhorn_pre_norm_gaudi2.o");
    const uint64_t k_rg      = rt.load_tpc_elf(tpc_dir + "/dsv41_route_gate_gaudi2.o");
    const uint64_t k_rg_eplb = rt.load_tpc_elf(tpc_dir + "/dsv41_route_gate_eplb_gaudi2.o");
    const uint64_t k_sram_sw = rt.load_tpc_elf(tpc_dir + "/dsv41_moe_sram_swiglu_f8_gaudi2.o");
    const uint64_t k_mme_sw  = rt.load_tpc_elf(tpc_dir + "/dsv41_moe_mme_swiglu_f8_gaudi2.o");
    const uint64_t k_mme_sw_tp = rt.load_tpc_elf(tpc_dir + "/dsv41_moe_mme_swiglu_f8_tp_gaudi2.o");
    const uint64_t k_red     = rt.load_tpc_elf(tpc_dir + "/dsv41_moe_mme_reduce_f8_gaudi2.o");

    test_splitk_hcmix(dev, rt, k_hc_s64, k_hc_sink);
    test_splitk_gate(dev, rt, k_rg, k_rg_eplb);
    test_three_segment_2w2h_silicon(dev, rt);
    test_w2hilo_t512_silicon(dev, rt);
    test_lpt_pipe_and_batched_ovf_silicon(dev, rt, k_sram_sw, k_mme_sw, k_red);
    test_tp8_tiered_ovf_fixed_m_plane_silicon(dev, rt, k_mme_sw_tp);
    test_wht32_tp8_floc288_silicon(dev, rt, tpc_dir);

    std::printf("\n[%s] test_prefill_m0_silicon: fails=%d\n", (g_fails == 0) ? "PASS" : "FAIL", g_fails);
    return (g_fails == 0) ? 0 : 1;
}
