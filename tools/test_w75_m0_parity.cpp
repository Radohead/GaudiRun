// W7.5 Route 1C / Route 3B / W7.5-PF (FP8_152 Dual-SQZ) L1 single-module silicon parity & microbench.
// Exercises on one Gaudi2 module (default --module 0):
//   1) Route 3B: dsv41_indexer_mme_reduce_paged_gaudi2 (flags=0 vs flags=0x200 emit_bmax128 + unmapped fail-closed)
//   2) Route 1C: idx_unpack_f4_f8 -> iq_to_f8 -> MME(F8xF8->BF16, bias=7/7) -> reduce_f8_r1c (0x200 + unmapped)
//   3) W7.5-PF : idx_unpack_f4_f8 -> iq_to_f8 -> MME(F8xF8->F8_152, bias=11/11/15, relu=true) ->
//                (a) raw dots_h8 check incl. adversarial max-range + negative ReLU clamp
//                (b) reduce_f8_152_sqz fuse_mode=0 (verifies v_convert_h8_to_bf16_all_b lane order + *256 exactness)
//                (c) reduce_f8_152_sqz fuse_mode=1 Dual-SQZ (bm_buf + cand_bmax counts/ids + squeezed scores)
//   4) Microbench: 64K (8x8192, T=6) Route 1C vs MXFP4; T=32, 8192 W7.5-PF FP8_152 vs FP8->BF16 vs BF16->BF16.
//
// Usage: ./build/test_w75_m0_parity --module 0 [--obj-dir=DIR]
#include "g2m/direct_mme.hpp"
#include "g2m/graph.hpp"
#include "g2m/runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using g2m::DirectPlan;
using g2m::DirectRuntime;
using g2m::DirectTpcTensor;
using g2m::DType;
using g2m::GemmParams;
using g2m::MmeTemplate;

uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = f32_bits(x);
    if ((u & 0x7f800000u) == 0x7f800000u) return uint16_t((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    uint32_t rnd = 0x7fffu + ((u >> 16) & 1u);
    return uint16_t((u + rnd) >> 16);
}

// Gaudi2 FP8_143 (E4M3, bias=7) exact decode (matches hardware default bias=7, exp=15 treated as 0/NaN).
float f8_143_to_f32(uint8_t b, int bias = 7) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0f;
    const int man = b & 0x07;
    if (exp == 0) {
        if (man == 0) return sign * 0.0f;
        return sign * std::ldexp(float(man), 1 - bias - 3);
    }
    if (exp == 15 && man == 7) return std::numeric_limits<float>::quiet_NaN();
    return sign * std::ldexp(1.0f + float(man) * 0.125f, exp - bias);
}

// Gaudi2 FP8_152 (E5M2, bias=15) exact decode.
float f8_152_to_f32(uint8_t b, int bias = 15) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 2) & 0x1f;
    const int man = b & 0x03;
    if (exp == 0) {
        if (man == 0) return sign * 0.0f;
        return sign * std::ldexp(float(man), 1 - bias - 2);
    }
    if (exp == 31) {
        return (man == 0) ? (sign * std::numeric_limits<float>::infinity())
                          : std::numeric_limits<float>::quiet_NaN();
    }
    return sign * std::ldexp(1.0f + float(man) * 0.25f, exp - bias);
}

uint8_t f32_to_f8_152_rne(float x, int bias = 15) {
    if (std::isnan(x)) return 0x7fu;
    const uint8_t s = std::signbit(x) ? 0x80u : 0x00u;
    const float ax = std::fabs(x);
    if (ax == 0.0f) return s;
    const float max_val = std::ldexp(1.75f, 30 - bias);  // 57344 for bias=15
    if (ax > max_val) return s | 0x7bu;  // clamp finite max if in normal range; let Inf check handle raw HW
    int e = 0;
    float m = std::frexp(ax, &e);  // ax = m * 2^e, m in [0.5, 1)
    int exp = (e - 1) + bias;
    if (exp <= 0) {
        const float scaled = std::ldexp(ax, bias - 1 + 2);
        const int man = int(std::nearbyint(scaled));
        if (man <= 0) return s;
        if (man >= 4) return s | 0x04u;
        return s | uint8_t(man);
    }
    const float frac = (m * 2.0f - 1.0f) * 4.0f;
    int man = int(std::nearbyint(frac));
    if (man >= 4) { man = 0; ++exp; }
    if (exp >= 31) return s | 0x7bu;
    return s | uint8_t((exp << 2) | man);
}

DirectTpcTensor t1(uint64_t addr, DType dt, uint32_t d0) {
    DirectTpcTensor t;
    t.addr = addr; t.dtype = dt; t.dims = 1; t.sizes[0] = d0;
    return t;
}
DirectTpcTensor t2(uint64_t addr, DType dt, uint32_t d0, uint32_t d1) {
    DirectTpcTensor t;
    t.addr = addr; t.dtype = dt; t.dims = 2; t.sizes[0] = d0; t.sizes[1] = d1;
    return t;
}
DirectTpcTensor t3(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t;
    t.addr = addr; t.dtype = dt; t.dims = 3; t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2;
    return t;
}

uint32_t mxfp4_encode(float v, uint8_t e8m0) {
    static constexpr float kLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float sc = std::ldexp(1.0f, int(e8m0) - 127);
    const float q = v / sc;
    const uint32_t sign = (q < 0.0f) ? 8u : 0u;
    const float aq = std::fabs(q);
    uint32_t best = 0u;
    float best_d = std::fabs(aq - kLut[0]);
    for (uint32_t i = 1; i < 8; ++i) {
        const float d = std::fabs(aq - kLut[i]);
        if (d < best_d) { best_d = d; best = i; }
    }
    return sign | best;
}

void fill_mxfp4_page(std::mt19937& rng, uint32_t n_keys,
                     std::vector<uint8_t>& ik_f4, std::vector<uint8_t>& ik_sc,
                     size_t page_f4_off, size_t page_sc_off) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const uint32_t n_quads = n_keys / 4u;
    std::array<float, 128> row{};
    for (uint32_t q = 0; q < n_quads; ++q) {
        uint8_t* p_f4 = ik_f4.data() + page_f4_off + size_t(q) * 256u;
        uint8_t* p_sc = ik_sc.data() + page_sc_off + size_t(q) * 16u;
        for (uint32_t r = 0; r < 4u; ++r) {
            for (uint32_t d = 0; d < 128u; ++d) row[d] = nd(rng);
            for (uint32_t g = 0; g < 4u; ++g) {
                float amax = 0.0f;
                for (uint32_t i = 0; i < 32u; ++i) amax = std::max(amax, std::fabs(row[g * 32u + i]));
                int e = (amax > 0.0f) ? int(std::floor(std::log2(amax / 6.0f))) : -127;
                e = std::clamp(e + 127, 1, 254);
                p_sc[r * 4u + g] = uint8_t(e);
                for (uint32_t i = 0; i < 16u; ++i) {
                    const uint32_t lo = mxfp4_encode(row[g * 32u + i], uint8_t(e));
                    const uint32_t hi = mxfp4_encode(row[g * 32u + i + 16u], uint8_t(e));
                    p_f4[r * 64u + g * 16u + i] = uint8_t(lo | (hi << 4));
                }
            }
        }
    }
}

double bench_plan(DirectRuntime& rt, DirectPlan& pl, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) pl.run();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) pl.run();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(t1 - t0).count() / double(iters);
}

bool check_route3b_paged(DirectRuntime& rt, const g2m::Device& dev, const std::string& obj_dir) {
    std::printf("\n=== [1] Route 3B: dsv41_indexer_mme_reduce_paged (flags=0 vs 0x200 + unmapped) ===\n");
    constexpr uint32_t TW = 6u, H = 32u, N = 8192u, N_PAGES = 2u;
    constexpr uint32_t SC_STRIDE = 65536u + 8256u;
    const uint64_t k_red = rt.load_tpc_elf(obj_dir + "/dsv41_indexer_mme_reduce_paged_gaudi2.o");

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    std::vector<float> dots(size_t(TW) * H * N), iw(size_t(TW) * H);
    for (auto& v : dots) v = nd(rng);
    for (auto& v : iw) v = nd(rng) * 0.25f;
    std::vector<int32_t> pos(TW, 16383);  // N_eff = 16384 (2 full pages) across all TW tokens
    std::vector<int32_t> pt = {0, -1};   // page 0 mapped, page 1 unmapped (fail-closed!)
    for (int i = 2; i < 129; ++i) pt.push_back(-1);

    g2m::DeviceBuffer b_dots(dev, dots.size() * 4ull);
    g2m::DeviceBuffer b_iw(dev, iw.size() * 4ull);
    g2m::DeviceBuffer b_pos(dev, 4096ull);
    g2m::DeviceBuffer b_pt(dev, pt.size() * 4ull);
    g2m::DeviceBuffer b_sc0(dev, uint64_t(SC_STRIDE) * TW * 4ull);
    g2m::DeviceBuffer b_sc1(dev, uint64_t(SC_STRIDE) * TW * 4ull);
    rt.pdma_h2d_sync(dots.data(), b_dots.address(), dots.size() * 4ull);
    rt.pdma_h2d_sync(iw.data(), b_iw.address(), iw.size() * 4ull);
    rt.pdma_h2d_sync(pos.data(), b_pos.address(), pos.size() * 4ull);
    rt.pdma_h2d_sync(pt.data(), b_pt.address(), pt.size() * 4ull);

    std::vector<float> zeros(size_t(SC_STRIDE) * TW, -999.0f);
    rt.pdma_h2d_sync(zeros.data(), b_sc0.address(), zeros.size() * 4ull);
    rt.pdma_h2d_sync(zeros.data(), b_sc1.address(), zeros.size() * 4ull);

    for (uint32_t pg = 0; pg < N_PAGES; ++pg) {
        const uint32_t k_base = pg * N;
        {
            DirectPlan pl(rt);
            DirectTpcTensor ts[5] = {
                t3(b_dots.address(), DType::F32, N, H, TW),
                t2(b_iw.address(), DType::F32, H, TW),
                t1(b_pos.address(), DType::I32, 64u),
                t2(b_sc0.address(), DType::F32, SC_STRIDE, TW),
                t2(b_pt.address(), DType::I32, 129u, 1u),
            };
            const uint32_t sr[4] = {0u, k_base, 1u, 0u};
            pl.add_tpc_grid(k_red, ts, sr, {128u * TW, 1u, 1u, 1u, 1u}, 0u, 24u);
            pl.prepare(); pl.run();
        }
        {
            DirectPlan pl(rt);
            DirectTpcTensor ts[5] = {
                t3(b_dots.address(), DType::F32, N, H, TW),
                t2(b_iw.address(), DType::F32, H, TW),
                t1(b_pos.address(), DType::I32, 64u),
                t2(b_sc1.address(), DType::F32, SC_STRIDE, TW),
                t2(b_pt.address(), DType::I32, 129u, 1u),
            };
            const uint32_t sr[4] = {0u, k_base, 1u, 0x200u};
            pl.add_tpc_grid(k_red, ts, sr, {64u * TW, 1u, 1u, 1u, 1u}, 0u, 24u);
            pl.prepare(); pl.run();
        }
    }
    std::vector<float> sc0(size_t(SC_STRIDE) * TW), sc1(size_t(SC_STRIDE) * TW);
    rt.pdma_d2h_sync(b_sc0.address(), sc0.data(), sc0.size() * 4ull);
    rt.pdma_d2h_sync(b_sc1.address(), sc1.data(), sc1.size() * 4ull);

    uint64_t sc_diff = 0, bm_err = 0, unmap_err = 0;
    const uint32_t bm_off = SC_STRIDE - 8256u;
    for (uint32_t t = 0; t < TW; ++t) {
        for (uint32_t j = 0; j < 16384u; ++j) {
            const float v0 = sc0[size_t(t) * SC_STRIDE + j];
            const float v1 = sc1[size_t(t) * SC_STRIDE + j];
            if (f32_bits(v0) != f32_bits(v1)) ++sc_diff;
            if (j >= 8192u && v1 != -1.0e30f) ++unmap_err;
        }
        for (uint32_t sb = 0; sb < 128u; ++sb) {
            float ref_mx = -1.0e30f;
            for (uint32_t k = 0; k < 128u; ++k) ref_mx = std::max(ref_mx, sc0[size_t(t) * SC_STRIDE + sb * 128u + k]);
            const float got_mx = sc1[size_t(t) * SC_STRIDE + bm_off + sb];
            if (f32_bits(got_mx) != f32_bits(ref_mx)) ++bm_err;
        }
    }
    const bool ok = (sc_diff == 0 && bm_err == 0 && unmap_err == 0);
    std::printf("  scores_bit_diff=%llu bmax128_bit_err=%llu unmapped_fail_closed_err=%llu -> %s\n",
                (unsigned long long)sc_diff, (unsigned long long)bm_err,
                (unsigned long long)unmap_err, ok ? "PASS" : "FAIL");
    return ok;
}

bool check_route1c(DirectRuntime& rt, const g2m::Device& dev, const std::string& obj_dir) {
    std::printf("\n=== [2] Route 1C: FP8_143 + F32 k_scale (132 B/row) parity & 64K microbench ===\n");
    constexpr uint32_t TW = 6u, H = 32u, D = 128u, N = 8192u, N_PAGES = 8u;
    constexpr uint32_t K_TOT = N_PAGES * N;  // 65536
    constexpr uint32_t SC_STRIDE = 65536u + 8256u;
    const uint64_t k_unp_f8 = rt.load_tpc_elf(obj_dir + "/dsv41_idx_unpack_f4_f8_gaudi2.o");
    const uint64_t k_unp_bf = rt.load_tpc_elf(obj_dir + "/dsv41_idx_unpack_page_sram_gaudi2.o");
    const uint64_t k_iq_f8  = rt.load_tpc_elf(obj_dir + "/dsv41_iq_to_f8_gaudi2.o");
    const uint64_t k_red_1c = rt.load_tpc_elf(obj_dir + "/dsv41_indexer_mme_reduce_f8_r1c_gaudi2.o");
    const uint64_t k_red_pg = rt.load_tpc_elf(obj_dir + "/dsv41_indexer_mme_reduce_paged_gaudi2.o");

    GemmParams gp_f8{};
    gp_f8.M = TW * H; gp_f8.K = D; gp_f8.N = N;
    gp_f8.dtype_in = DType::F8; gp_f8.dtype_out = DType::BF16;
    gp_f8.trans_b = true; gp_f8.fp8_bias_a = 7u; gp_f8.fp8_bias_b = 7u;
    gp_f8.name = "r1c_t6_8192";
    const MmeTemplate tm_f8 = MmeTemplate::synthesize(gp_f8);

    GemmParams gp_bf{};
    gp_bf.M = TW * H; gp_bf.K = D; gp_bf.N = N;
    gp_bf.dtype_in = DType::BF16; gp_bf.dtype_out = DType::F32;
    gp_bf.trans_b = true;
    gp_bf.name = "mxfp4_t6_8192";
    const MmeTemplate tm_bf = MmeTemplate::synthesize(gp_bf);

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<uint8_t> ik_f4(size_t(N_PAGES) * (N / 4u) * 256u);
    std::vector<uint8_t> ik_sc(size_t(N_PAGES) * (N / 4u) * 16u);
    for (uint32_t p = 0; p < N_PAGES; ++p) {
        fill_mxfp4_page(rng, N, ik_f4, ik_sc, size_t(p) * (N / 4u) * 256u, size_t(p) * (N / 4u) * 16u);
    }
    std::vector<uint16_t> iq_bf(size_t(TW) * H * D);
    std::vector<float> iw(size_t(TW) * H);
    for (auto& v : iq_bf) v = f32_to_bf16_rne(nd(rng));
    for (auto& v : iw) v = nd(rng) * 0.25f;
    std::vector<int32_t> pos(TW, int32_t(K_TOT - 1u));
    std::vector<int32_t> pt(129, -1);
    for (uint32_t p = 0; p < N_PAGES; ++p) pt[p] = int32_t(p);
    pt[N_PAGES - 1u] = -1;  // last page unmapped for fail-closed check!

    g2m::DeviceBuffer b_f4(dev, ik_f4.size());
    g2m::DeviceBuffer b_sc(dev, ik_sc.size());
    g2m::DeviceBuffer b_ik_f8(dev, uint64_t(K_TOT) * D);
    g2m::DeviceBuffer b_ksc(dev, uint64_t(K_TOT) * 4ull);
    g2m::DeviceBuffer b_iq_bf(dev, iq_bf.size() * 2ull);
    g2m::DeviceBuffer b_iq_f8(dev, uint64_t(TW) * H * D);
    g2m::DeviceBuffer b_iw(dev, iw.size() * 4ull);
    g2m::DeviceBuffer b_iw_eff(dev, iw.size() * 4ull);
    g2m::DeviceBuffer b_pos(dev, 4096ull);
    g2m::DeviceBuffer b_pt(dev, pt.size() * 4ull);
    g2m::DeviceBuffer b_scores_1c(dev, uint64_t(SC_STRIDE) * TW * 4ull);
    g2m::DeviceBuffer b_scores_bf(dev, uint64_t(SC_STRIDE) * TW * 4ull);
    const uint64_t s0 = align256(rt.sram_base());
    const uint64_t s_dots_f8 = align256(s0);                                     // 192*8192*2 = 3 MiB
    const uint64_t s_k_bf = align256(s_dots_f8 + uint64_t(TW) * H * N * 2ull);   // 8192*128*2 = 2 MiB
    const uint64_t s_dots_bf = align256(s_k_bf + uint64_t(N) * D * 2ull);        // 192*8192*4 = 6 MiB

    rt.pdma_h2d_sync(ik_f4.data(), b_f4.address(), ik_f4.size());
    rt.pdma_h2d_sync(ik_sc.data(), b_sc.address(), ik_sc.size());
    rt.pdma_h2d_sync(iq_bf.data(), b_iq_bf.address(), iq_bf.size() * 2ull);
    rt.pdma_h2d_sync(iw.data(), b_iw.address(), iw.size() * 4ull);
    rt.pdma_h2d_sync(pos.data(), b_pos.address(), pos.size() * 4ull);
    rt.pdma_h2d_sync(pt.data(), b_pt.address(), pt.size() * 4ull);

    // Unpack all 8 pages -> persistent FP8_143 + F32 k_scale (132 B/row) + quantize iq.
    {
        DirectPlan pl(rt);
        for (uint32_t p = 0; p < N_PAGES; ++p) {
            DirectTpcTensor tu[6] = {
                t3(b_f4.address(), DType::U8, 256u, N / 4u, N_PAGES),
                t3(b_sc.address(), DType::U8, 16u, N / 4u, N_PAGES),
                t2(b_ik_f8.address() + uint64_t(p) * N * D, DType::U8, 256u, N / 2u),
                t1(b_ksc.address() + uint64_t(p) * N * 4ull, DType::F32, N),
                t1(b_pos.address(), DType::I32, 1u),
                t2(b_pt.address(), DType::I32, 129u, 1u),
            };
            const uint32_t su[4] = {p * (N / 4u), N, 0x301u, 0u};  // balanced 24-TPC + zero_base_dst
            pl.add_tpc_grid(k_unp_f8, tu, su, {24u, 1u, 1u, 1u, 1u}, 0u, 24u, -1, 0, -1);
        }
        DirectTpcTensor tq[4] = {
            t3(b_iq_bf.address(), DType::BF16, D, H, TW),
            t2(b_iw.address(), DType::F32, H, TW),
            t3(b_iq_f8.address(), DType::U8, 256u, H / 2u, TW),
            t2(b_iw_eff.address(), DType::F32, H, TW),
        };
        pl.add_tpc_grid(k_iq_f8, tq, {}, {TW, 1u, 1u, 1u, 1u}, 0u, 24u);
        pl.prepare(); pl.run();
    }

    // Run Route 1C MME+Reduce for all 8 pages (parity check against CPU reference).
    DirectPlan pl_r1c_dots(rt);
    pl_r1c_dots.add_mme(tm_f8, b_iq_f8.address(), b_ik_f8.address(), s_dots_f8, 0, -1, 0, -1);
    pl_r1c_dots.prepare(); pl_r1c_dots.run();

    DirectPlan pl_r1c_64k(rt);
    {
        int sob_m = 0;
        for (uint32_t p = 0; p < N_PAGES; ++p) {
            const int sm = sob_m++;
            const uint64_t ik_p = b_ik_f8.address() + uint64_t(p) * N * D;
            pl_r1c_64k.add_mme(tm_f8, b_iq_f8.address(), ik_p, s_dots_f8, 0, (p == 0 ? -1 : sm - 1), (p == 0 ? 0 : 24), sm);
            DirectTpcTensor tr[6] = {
                t3(s_dots_f8, DType::BF16, N, H, TW),
                t2(b_iw_eff.address(), DType::F32, H, TW),
                t1(b_pos.address(), DType::I32, 64u),
                t2(b_scores_1c.address(), DType::F32, SC_STRIDE, TW),
                t1(b_ksc.address(), DType::F32, K_TOT),
                t2(b_pt.address(), DType::I32, 129u, 1u),
            };
            const uint32_t sr[4] = {0u, p * N, 1u, 0x200u};
            pl_r1c_64k.add_tpc_grid(k_red_1c, tr, sr, {(N / 128u) * TW, 1u, 1u, 1u, 1u}, 0u, 24u,
                                    sm, tm_f8.signal_count, (p + 1u < N_PAGES) ? sm : -1);
        }
        pl_r1c_64k.prepare(); pl_r1c_64k.run();
    }

    // Download quantized inputs + page-0 raw dots (re-run pl_r1c_dots AFTER pl_r1c_64k!) + final scores.
    std::vector<uint8_t> h_iq_f8(size_t(TW) * H * D), h_ik_f8(size_t(N) * D);
    std::vector<uint16_t> h_dots_p0(size_t(TW) * H * N);
    std::vector<float> h_iw_eff(size_t(TW) * H), h_ksc(N), h_scores_1c(size_t(SC_STRIDE) * TW);
    pl_r1c_dots.run();
    rt.pdma_d2h_sync(b_iq_f8.address(), h_iq_f8.data(), h_iq_f8.size());
    rt.pdma_d2h_sync(b_ik_f8.address(), h_ik_f8.data(), h_ik_f8.size());
    rt.pdma_d2h_sync(s_dots_f8, h_dots_p0.data(), h_dots_p0.size() * 2ull);
    rt.pdma_d2h_sync(b_iw_eff.address(), h_iw_eff.data(), h_iw_eff.size() * 4ull);
    rt.pdma_d2h_sync(b_ksc.address(), h_ksc.data(), h_ksc.size() * 4ull);
    rt.pdma_d2h_sync(b_scores_1c.address(), h_scores_1c.data(), h_scores_1c.size() * 4ull);

    // Check raw BF16 MME dot product on first 256 keys x all (t, h) to confirm layout & bias=7.
    double max_dot_err = 0.0;
    uint32_t dot_bad = 0u;
    for (uint32_t t = 0; t < TW; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t j = 0; j < 256u; ++j) {
                float ref = 0.0f;
                for (uint32_t d = 0; d < D; ++d) {
                    ref += f8_143_to_f32(h_iq_f8[(size_t(t) * H + h) * D + d]) *
                           f8_143_to_f32(h_ik_f8[size_t(j) * D + d]);
                }
                const float ref_bf = bf16_to_f32(f32_to_bf16_rne(ref));
                const float got = bf16_to_f32(h_dots_p0[(size_t(t) * H + h) * N + j]);
                const double err = std::fabs(double(got) - double(ref_bf));
                max_dot_err = std::max(max_dot_err, err);
                const float tol = std::max(1e-3f, std::fabs(ref_bf) * 0.02f);
                if (!std::isfinite(got) || err > tol) {
                    if (dot_bad < 4u) std::printf("  [DOT DIAG] t=%u h=%u j=%u got=%.3f ref=%.3f\n", t, h, j, got, ref_bf);
                    ++dot_bad;
                }
            }
        }
    }

    // Check full page-0 reduced scores (0 ULP anomaly!) + bmax128 + unmapped page 7 (-1.0e30f).
    double max_sc_rel = 0.0;
    uint32_t sc_bad = 0u, bm_bad = 0u, unmap_bad = 0u;
    const uint32_t bm_off = SC_STRIDE - 8256u;
    for (uint32_t t = 0; t < TW; ++t) {
        for (uint32_t j = 0; j < N; ++j) {
            float ref = 0.0f;
            for (uint32_t h = 0; h < H; ++h) {
                const float dv = std::max(0.0f, bf16_to_f32(h_dots_p0[(size_t(t) * H + h) * N + j]));
                ref += dv * h_iw_eff[size_t(t) * H + h];
            }
            ref *= h_ksc[j];
            const float got = h_scores_1c[size_t(t) * SC_STRIDE + j];
            const double abs_e = std::fabs(double(got) - double(ref));
            const double rel_e = abs_e / std::max(1.0, std::fabs(double(ref)));
            max_sc_rel = std::max(max_sc_rel, rel_e);
            if (!std::isfinite(got) || rel_e > 2e-5) ++sc_bad;
        }
        for (uint32_t sb = 0; sb < N / 128u; ++sb) {
            float ref_mx = -1.0e30f;
            for (uint32_t k = 0; k < 128u; ++k) ref_mx = std::max(ref_mx, h_scores_1c[size_t(t) * SC_STRIDE + sb * 128u + k]);
            if (f32_bits(h_scores_1c[size_t(t) * SC_STRIDE + bm_off + sb]) != f32_bits(ref_mx)) ++bm_bad;
        }
        for (uint32_t j = (N_PAGES - 1u) * N; j < K_TOT; ++j) {
            if (h_scores_1c[size_t(t) * SC_STRIDE + j] != -1.0e30f) ++unmap_bad;
        }
    }

    // Build 64K MXFP4 baseline plan (unpack_page_sram + MME BF16->F32 + reduce_paged 0x200).
    DirectPlan pl_mxfp4_64k(rt);
    {
        int sob = 0;
        for (uint32_t p = 0; p < N_PAGES; ++p) {
            const int s_u = sob++, s_m = sob++;
            DirectTpcTensor tu[5] = {
                t3(b_f4.address(), DType::U8, 256u, N / 4u, N_PAGES),
                t3(b_sc.address(), DType::U8, 16u, N / 4u, N_PAGES),
                t2(s_k_bf, DType::BF16, D, N),
                t1(b_pos.address(), DType::I32, 64u),
                t2(b_pt.address(), DType::I32, 129u, 1u),
            };
            const uint32_t su[4] = {p * N, 0u, (TW << 8) | 1u, 0u};
            pl_mxfp4_64k.add_tpc_grid(k_unp_bf, tu, su, {24u, 1u, 1u, 1u, 1u}, 0u, 24u,
                                      (p == 0 ? -1 : s_m - 2), (p == 0 ? 0 : 24), s_u);
            pl_mxfp4_64k.add_mme(tm_bf, b_iq_bf.address(), s_k_bf, s_dots_bf, 0, s_u, 24, s_m);
            DirectTpcTensor tr[5] = {
                t3(s_dots_bf, DType::F32, N, H, TW),
                t2(b_iw.address(), DType::F32, H, TW),
                t1(b_pos.address(), DType::I32, 64u),
                t2(b_scores_bf.address(), DType::F32, SC_STRIDE, TW),
                t2(b_pt.address(), DType::I32, 129u, 1u),
            };
            const uint32_t sr[4] = {0u, p * N, 1u, 0x200u};
            pl_mxfp4_64k.add_tpc_grid(k_red_pg, tr, sr, {64u * TW, 1u, 1u, 1u, 1u}, 0u, 24u,
                                      s_m, tm_bf.signal_count, (p + 1u < N_PAGES) ? s_m : -1);
        }
        pl_mxfp4_64k.prepare();
    }
    const double us_r1c = bench_plan(rt, pl_r1c_64k, 5, 25);
    const double us_mxfp4 = bench_plan(rt, pl_mxfp4_64k, 5, 25);

    // Note: dot_bad uses 2% tol against exact FP8 dot; compare page-0 score cosine vs MXFP4 baseline too.
    std::vector<float> h_scores_bf(size_t(SC_STRIDE) * TW);
    rt.pdma_d2h_sync(b_scores_bf.address(), h_scores_bf.data(), h_scores_bf.size() * 4ull);
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (uint32_t t = 0; t < TW; ++t) {
        for (uint32_t j = 0; j < (N_PAGES - 1u) * N; ++j) {
            const double r = h_scores_bf[size_t(t) * SC_STRIDE + j];
            const double g = h_scores_1c[size_t(t) * SC_STRIDE + j];
            dot += r * g; nr += r * r; ng += g * g;
        }
    }
    const double cos_vs_mxfp4 = (nr > 0 && ng > 0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0;
    if (cos_vs_mxfp4 < 0.999) {
        for (uint32_t j = 0; j < 6; ++j) {
            std::printf("  [COS DIAG] j=%u mxfp4=%.4f r1c=%.4f p1_mxfp4=%.4f p1_r1c=%.4f\n",
                        j, h_scores_bf[j], h_scores_1c[j], h_scores_bf[8192 + j], h_scores_1c[8192 + j]);
        }
    }
    const bool ok = (dot_bad == 0u && sc_bad == 0u && bm_bad == 0u && unmap_bad == 0u && cos_vs_mxfp4 >= 0.999);
    std::printf("  raw_dot_bad=%u (max_err=%.5f) reduce_sc_bad=%u (max_rel=%.2e) bmax128_bad=%u unmap_bad=%u cos_vs_mxfp4=%.6f\n",
                dot_bad, max_dot_err, sc_bad, max_sc_rel, bm_bad, unmap_bad, cos_vs_mxfp4);
    std::printf("  [64K T=6 BENCH] MXFP4(unpack+BF16->F32+red)=%.1f us | Route1C(persistent FP8_143->BF16+red)=%.1f us (%.2fx)\n",
                us_mxfp4, us_r1c, (us_r1c > 0.0 ? us_mxfp4 / us_r1c : 0.0));
    std::printf("  -> %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

bool check_w75_pf(DirectRuntime& rt, const g2m::Device& dev, const std::string& obj_dir) {
    std::printf("\n=== [3] W7.5-PF: FP8_152 (bias=11/11/15, relu=true) + Dual-SQZ parity & T=32 8K microbench ===\n");
    constexpr uint32_t TW = 32u, H = 32u, D = 128u, N = 8192u;
    const uint64_t k_unp_f8 = rt.load_tpc_elf(obj_dir + "/dsv41_idx_unpack_f4_f8_gaudi2.o");
    const uint64_t k_iq_f8  = rt.load_tpc_elf(obj_dir + "/dsv41_iq_to_f8_gaudi2.o");
    const uint64_t k_red_h8 = rt.load_tpc_elf(obj_dir + "/dsv41_indexer_mme_reduce_f8_152_sqz_gaudi2.o");
    const uint64_t k_red_f8bf = rt.load_tpc_elf(obj_dir + "/dsv41_indexer_mme_reduce_f8_bf16_gaudi2.o");

    GemmParams gp_h8{};
    gp_h8.M = TW * H; gp_h8.K = D; gp_h8.N = N;
    gp_h8.dtype_in = DType::F8; gp_h8.dtype_out = DType::F8_152;
    gp_h8.trans_b = true; gp_h8.relu = true;
    gp_h8.fp8_bias_a = 11u; gp_h8.fp8_bias_b = 11u; gp_h8.fp8_bias_out = 15u;
    gp_h8.name = "pf_f8_152_t32_8192";
    const MmeTemplate tm_h8 = MmeTemplate::synthesize(gp_h8);

    GemmParams gp_bf{};
    gp_bf.M = TW * H; gp_bf.K = D; gp_bf.N = N;
    gp_bf.dtype_in = DType::F8; gp_bf.dtype_out = DType::BF16;
    gp_bf.trans_b = true; gp_bf.fp8_bias_a = 7u; gp_bf.fp8_bias_b = 7u;
    gp_bf.name = "pf_f8_bf16_t32_8192";
    const MmeTemplate tm_f8bf = MmeTemplate::synthesize(gp_bf);

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<uint8_t> ik_f4((N / 4u) * 256u), ik_sc((N / 4u) * 16u);
    fill_mxfp4_page(rng, N, ik_f4, ik_sc, 0, 0);
    std::vector<uint16_t> iq_bf(size_t(TW) * H * D);
    std::vector<float> iw(size_t(TW) * H);
    for (auto& v : iq_bf) v = f32_to_bf16_rne(nd(rng));
    for (auto& v : iw) v = std::fabs(nd(rng)) * 0.25f + 0.05f;
    std::vector<int32_t> pos = {int32_t(N - 1u)};
    std::vector<int32_t> pt_dummy = {0};

    g2m::DeviceBuffer b_f4(dev, ik_f4.size()), b_sc(dev, ik_sc.size());
    g2m::DeviceBuffer b_ik_f8(dev, uint64_t(N) * D), b_ksc(dev, 65536ull * 4ull);
    g2m::DeviceBuffer b_iq_bf(dev, iq_bf.size() * 2ull), b_iq_f8(dev, uint64_t(TW) * H * D);
    g2m::DeviceBuffer b_iw(dev, iw.size() * 4ull), b_iw_eff(dev, iw.size() * 4ull);
    g2m::DeviceBuffer b_pos(dev, 4096ull), b_pt(dev, 64ull);
    g2m::DeviceBuffer b_ccnt(dev, uint64_t(64u) * TW * 4ull);
    g2m::DeviceBuffer b_sc_h8(dev, uint64_t(65536u) * TW * 4ull);
    g2m::DeviceBuffer b_sc_sqz(dev, uint64_t(65536u) * TW * 4ull);
    g2m::DeviceBuffer b_sc_bf(dev, uint64_t(65536u) * TW * 4ull);
    g2m::DeviceBuffer b_bm(dev, uint64_t(12288u) * TW * 4ull);
    g2m::DeviceBuffer b_cbm(dev, uint64_t(24640u) * TW * 4ull);
    const uint64_t s_h8 = align256(rt.sram_base());                                // 32*32*8192*1 = 8 MiB
    const uint64_t s_bf = align256(s_h8 + uint64_t(TW) * H * N);                   // 32*32*8192*2 = 16 MiB

    rt.pdma_h2d_sync(ik_f4.data(), b_f4.address(), ik_f4.size());
    rt.pdma_h2d_sync(ik_sc.data(), b_sc.address(), ik_sc.size());
    rt.pdma_h2d_sync(iq_bf.data(), b_iq_bf.address(), iq_bf.size() * 2ull);
    rt.pdma_h2d_sync(iw.data(), b_iw.address(), iw.size() * 4ull);
    rt.pdma_h2d_sync(pos.data(), b_pos.address(), 4ull);
    rt.pdma_h2d_sync(pt_dummy.data(), b_pt.address(), 4ull);

    // Prepare inputs.
    {
        DirectPlan pl(rt);
        DirectTpcTensor tu[6] = {
            t3(b_f4.address(), DType::U8, 256u, N / 4u, 1u),
            t3(b_sc.address(), DType::U8, 16u, N / 4u, 1u),
            t2(b_ik_f8.address(), DType::U8, 256u, N / 2u),
            t1(b_ksc.address(), DType::F32, 65536u),
            t1(b_pos.address(), DType::I32, 1u),
            t2(b_pt.address(), DType::I32, 1u, 1u),
        };
        const uint32_t su[4] = {0u, N, 0x301u, 0u};
        pl.add_tpc_grid(k_unp_f8, tu, su, {24u, 1u, 1u, 1u, 1u}, 0u, 24u, -1, 0, -1);
        DirectTpcTensor tq[4] = {
            t3(b_iq_bf.address(), DType::BF16, D, H, TW),
            t2(b_iw.address(), DType::F32, H, TW),
            t3(b_iq_f8.address(), DType::U8, 256u, H / 2u, TW),
            t2(b_iw_eff.address(), DType::F32, H, TW),
        };
        pl.add_tpc_grid(k_iq_f8, tq, {}, {TW, 1u, 1u, 1u, 1u}, 0u, 24u);
        pl.prepare(); pl.run();
    }

    // (a) Adversarial max-range & negative ReLU test on FP8_152 MME (all +240 -> 28,800 <= 57,344, 0 Inf!).
    uint32_t adv_inf = 0u, adv_neg_nonzero = 0u, adv_val_bad = 0u;
    {
        // FP8_143 (bias=7): 240.0 = 0x76 (sign=0, exp=14, man=6 -> 2^(14-7)*(1+6/8)=128*1.75=224; 0x76=224, 0x77=240!).
        // Check exact: exp=14, man=7 -> 128*1.875=240.0 -> 0x77; -240.0 -> 0xF7.
        std::vector<uint8_t> adv_q(size_t(TW) * H * D, 0x77u);
        std::vector<uint8_t> adv_k(size_t(N) * D, 0x77u);
        // Set key 1 to all -240.0 -> dot = -7,372,800 -> ReLU MUST clamp to +0.0!
        for (uint32_t d = 0; d < D; ++d) adv_k[1u * D + d] = 0xF7u;
        g2m::DeviceBuffer b_aq(dev, adv_q.size()), b_ak(dev, adv_k.size());
        rt.pdma_h2d_sync(adv_q.data(), b_aq.address(), adv_q.size());
        rt.pdma_h2d_sync(adv_k.data(), b_ak.address(), adv_k.size());
        DirectPlan pl(rt);
        pl.add_mme(tm_h8, b_aq.address(), b_ak.address(), s_h8, 0, -1, 0, -1);
        pl.prepare(); pl.run();
        std::vector<uint8_t> h_adv(size_t(TW) * H * N);
        rt.pdma_d2h_sync(s_h8, h_adv.data(), h_adv.size());
        const float expected_pos = (128.0f * 240.0f * 240.0f) / 256.0f;  // 28800.0
        for (uint32_t t = 0; t < TW; ++t) {
            for (uint32_t h = 0; h < H; ++h) {
                const uint8_t b0 = h_adv[(size_t(t) * H + h) * N + 0];
                const uint8_t b1 = h_adv[(size_t(t) * H + h) * N + 1];
                const float v0 = f8_152_to_f32(b0, 15);
                const float v1 = f8_152_to_f32(b1, 15);
                if (!std::isfinite(v0) || !std::isfinite(v1)) ++adv_inf;
                if (v1 != 0.0f || (b1 & 0x80u) != 0) ++adv_neg_nonzero;
                if (std::fabs(v0 - expected_pos) > expected_pos * 0.05f) ++adv_val_bad;
            }
        }
        if (adv_val_bad > 0 || adv_inf > 0) {
            std::printf("  [ADV DIAG] key0 byte=0x%02x (%.3f, exp=%.1f) key1 byte=0x%02x (%.3f)\n",
                        h_adv[0], f8_152_to_f32(h_adv[0], 15), expected_pos,
                        h_adv[1], f8_152_to_f32(h_adv[1], 15));
        }
    }

    // (b) Run normal random W7.5-PF MME + reduce (fuse_mode=0) & baseline F8->BF16.
    DirectPlan pl_h8_mme(rt);
    pl_h8_mme.add_mme(tm_h8, b_iq_f8.address(), b_ik_f8.address(), s_h8, 0, -1, 0, -1);
    pl_h8_mme.prepare(); pl_h8_mme.run();

    DirectPlan pl_h8_f0(rt);
    {
        pl_h8_f0.add_mme(tm_h8, b_iq_f8.address(), b_ik_f8.address(), s_h8, 0, -1, 0, 0);
        DirectTpcTensor tr[8] = {
            t3(s_h8, DType::U8, N, H, TW),
            t2(b_iw_eff.address(), DType::F32, H, TW),
            t1(b_pos.address(), DType::I32, 1u),
            t2(b_ccnt.address(), DType::I32, 64u, TW),
            t2(b_sc_h8.address(), DType::F32, 65536u, TW),
            t2(b_bm.address(), DType::F32, 12288u, TW),
            t2(b_cbm.address(), DType::F32, 24640u, TW),
            t1(b_ksc.address(), DType::F32, 65536u),
        };
        const uint32_t sr[5] = {0u, 0u, 1u /*ratio=1, fuse=0*/, 0u /*is_prefill=0*/, 0u};
        pl_h8_f0.add_tpc_grid(k_red_h8, tr, sr, {3u * TW, 1u, 1u, 1u, 1u}, 0u, 24u, 0, tm_h8.signal_count, -1);
        pl_h8_f0.prepare(); pl_h8_f0.run();
    }

    // Also run baseline FP8_143 -> BF16 for accuracy & latency comparison.
    DirectPlan pl_f8bf(rt);
    {
        pl_f8bf.add_mme(tm_f8bf, b_iq_f8.address(), b_ik_f8.address(), s_bf, 0, -1, 0, 0);
        DirectTpcTensor tr[6] = {
            t3(s_bf, DType::BF16, N, H, TW),
            t2(b_iw_eff.address(), DType::F32, H, TW),
            t1(b_pos.address(), DType::I32, 1u),
            t2(b_ccnt.address(), DType::I32, 64u, TW),
            t2(b_sc_bf.address(), DType::F32, 65536u, TW),
            t1(b_ksc.address(), DType::F32, 65536u),
        };
        const uint32_t sr[5] = {0u, 0u, 1u, 0u, 0u};
        pl_f8bf.add_tpc_grid(k_red_f8bf, tr, sr, {(N / 128u) * TW, 1u, 1u, 1u, 1u}, 0u, 24u, 0, tm_f8bf.signal_count, -1);
        pl_f8bf.prepare(); pl_f8bf.run();
    }

    // Download raw dots_h8 + scores + iq/ik/iw_eff/ksc and verify exact lane order!
    std::vector<uint8_t> h_dots_h8(size_t(TW) * H * N);
    std::vector<float> h_iw_eff(size_t(TW) * H), h_ksc(N);
    std::vector<float> h_sc_h8(size_t(65536u) * TW), h_sc_bf(size_t(65536u) * TW);
    rt.pdma_d2h_sync(s_h8, h_dots_h8.data(), h_dots_h8.size());
    rt.pdma_d2h_sync(b_iw_eff.address(), h_iw_eff.data(), h_iw_eff.size() * 4ull);
    rt.pdma_d2h_sync(b_ksc.address(), h_ksc.data(), h_ksc.size() * 4ull);
    rt.pdma_d2h_sync(b_sc_h8.address(), h_sc_h8.data(), h_sc_h8.size() * 4ull);
    rt.pdma_d2h_sync(b_sc_bf.address(), h_sc_bf.data(), h_sc_bf.size() * 4ull);

    double dot = 0.0, nr = 0.0, ng = 0.0, max_rel = 0.0;
    uint32_t lane_bad = 0u;
    for (uint32_t t = 0; t < TW; ++t) {
        for (uint32_t j = 0; j < N; ++j) {
            float ref = 0.0f;
            for (uint32_t h = 0; h < H; ++h) {
                const float d = f8_152_to_f32(h_dots_h8[(size_t(t) * H + h) * N + j], 15);
                const float w_bf = bf16_to_f32(f32_to_bf16_rne(h_iw_eff[size_t(t) * H + h] * 256.0f));
                ref += d * w_bf;
            }
            ref *= h_ksc[j];
            const float got = h_sc_h8[size_t(t) * 65536u + j];
            const double rel = std::fabs(double(got) - double(ref)) / std::max(1e-3, std::fabs(double(ref)));
            max_rel = std::max(max_rel, rel);
            if (!std::isfinite(got) || rel > 1e-2) {
                if (lane_bad < 4u) {
                    std::printf("  [LANE MISMATCH] t=%u j=%u got=%.5f ref=%.5f\n", t, j, got, ref);
                }
                ++lane_bad;
            }
            const double r_bf = h_sc_bf[size_t(t) * 65536u + j];
            dot += r_bf * got; nr += r_bf * r_bf; ng += double(got) * double(got);
        }
    }
    const double cos_vs_f8bf = (nr > 0 && ng > 0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 0.0;

    // (c) Dual-SQZ test (fuse_mode=1): pick T_run per token at ~95th percentile so ~400 keys pass (>0, <=512).
    std::vector<int32_t> ccnt(size_t(64u) * TW, 0);
    std::vector<float> trun_vec(TW, 0.0f);
    std::vector<float> sorted(N);
    for (uint32_t t = 0; t < TW; ++t) {
        std::copy_n(h_sc_h8.data() + size_t(t) * 65536u, N, sorted.begin());
        std::sort(sorted.begin(), sorted.end());
        trun_vec[t] = sorted[N - 400u];
        ccnt[size_t(t) * 64u + 21u] = int32_t(f32_bits(trun_vec[t]));
    }
    rt.pdma_h2d_sync(ccnt.data(), b_ccnt.address(), ccnt.size() * 4ull);
    std::vector<uint32_t> z_bm(size_t(12288u) * TW, 0u);
    std::vector<float> z_cbm(size_t(24640u) * TW, -1.0f);
    std::vector<float> z_sc(size_t(65536u) * TW, -777.0f);
    rt.pdma_h2d_sync(z_bm.data(), b_bm.address(), z_bm.size() * 4ull);
    rt.pdma_h2d_sync(z_cbm.data(), b_cbm.address(), z_cbm.size() * 4ull);
    rt.pdma_h2d_sync(z_sc.data(), b_sc_sqz.address(), z_sc.size() * 4ull);

    DirectPlan pl_h8_f1(rt);
    {
        pl_h8_f1.add_mme(tm_h8, b_iq_f8.address(), b_ik_f8.address(), s_h8, 0, -1, 0, 0);
        DirectTpcTensor tr[8] = {
            t3(s_h8, DType::U8, N, H, TW),
            t2(b_iw_eff.address(), DType::F32, H, TW),
            t1(b_pos.address(), DType::I32, 1u),
            t2(b_ccnt.address(), DType::I32, 64u, TW),
            t2(b_sc_sqz.address(), DType::F32, 65536u, TW),
            t2(b_bm.address(), DType::F32, 12288u, TW),
            t2(b_cbm.address(), DType::F32, 24640u, TW),
            t1(b_ksc.address(), DType::F32, 65536u),
        };
        const uint32_t sr[5] = {0u, 0u, 0x101u /*ratio=1, fuse_mode=1*/, 0u, 0u};
        pl_h8_f1.add_tpc_grid(k_red_h8, tr, sr, {3u * TW, 1u, 1u, 1u, 1u}, 0u, 24u, 0, tm_h8.signal_count, -1);
        pl_h8_f1.prepare(); pl_h8_f1.run();
    }
    std::vector<float> h_sc_sqz(size_t(65536u) * TW), h_cbm(size_t(24640u) * TW);
    std::vector<uint32_t> h_bm(size_t(12288u) * TW);
    rt.pdma_d2h_sync(b_sc_sqz.address(), h_sc_sqz.data(), h_sc_sqz.size() * 4ull);
    rt.pdma_d2h_sync(b_cbm.address(), h_cbm.data(), h_cbm.size() * 4ull);
    rt.pdma_d2h_sync(b_bm.address(), h_bm.data(), h_bm.size() * 4ull);

    uint32_t sqz_cnt_bad = 0u, sqz_val_bad = 0u, sqz_bm_bad = 0u;
    for (uint32_t t = 0; t < TW; ++t) {
        const float tr = trun_vec[t];
        for (int ck = 0; ck < 3; ++ck) {
            const int k_off = (ck == 0) ? 0 : ((ck == 1) ? 22 : 43);
            const int n_k = (ck == 0) ? 22 : 21;
            const int j_base = k_off * 128;
            uint32_t ref_cnt = 0u;
            std::vector<uint32_t> ref_ids;
            std::vector<float> ref_vals;
            for (int k = 0; k < n_k; ++k) {
                for (int l = 0; l < 128; ++l) {
                    const uint32_t j = uint32_t(j_base + k * 128 + l);
                    const float v = h_sc_h8[size_t(t) * 65536u + j];
                    if (v >= tr) {
                        ++ref_cnt;
                        ref_ids.push_back(j);
                        ref_vals.push_back(v);
                    }
                }
            }
            const float got_cnt_f = h_cbm[size_t(t) * 24640u + 24576u + ck];
            uint32_t got_cnt = 0u;
            std::memcpy(&got_cnt, &got_cnt_f, 4);
            if (got_cnt != ref_cnt) ++sqz_cnt_bad;
            const uint32_t check_n = std::min(got_cnt, 512u);
            std::vector<std::pair<uint32_t, float>> got_p, ref_p;
            for (uint32_t i = 0; i < check_n; ++i) {
                const float id_f = h_cbm[size_t(t) * 24640u + size_t(ck) * 1024u + i];
                uint32_t id = 0u;
                std::memcpy(&id, &id_f, 4);
                got_p.push_back({id, h_sc_sqz[size_t(t) * 65536u + size_t(j_base) + i]});
            }
            for (uint32_t i = 0; i < ref_ids.size(); ++i) ref_p.push_back({ref_ids[i], ref_vals[i]});
            std::sort(got_p.begin(), got_p.end());
            std::sort(ref_p.begin(), ref_p.end());
            if (got_p.size() != ref_p.size()) {
                ++sqz_val_bad;
            } else {
                for (size_t i = 0; i < got_p.size(); ++i) {
                    if (got_p[i].first != ref_p[i].first || f32_bits(got_p[i].second) != f32_bits(ref_p[i].second)) {
                        ++sqz_val_bad;
                    }
                }
            }
            // Verify bm_buf exact raw mask (p0_0 & p0_1).
            for (int k = 0; k < n_k; ++k) {
                const int word_base = (k < 16) ? 0 : 64;
                const uint32_t bit = 1u << ((k & 15));
                for (int l = 0; l < 64; ++l) {
                    const uint32_t j0 = uint32_t(j_base + k * 128 + l);
                    const uint32_t j1 = j0 + 64u;
                    const bool g0 = (h_bm[size_t(t) * 12288u + size_t(ck) * 128u + word_base + l] & bit) != 0;
                    const bool g1 = (h_bm[size_t(t) * 12288u + size_t(ck) * 128u + word_base + l] & (bit << 16)) != 0;
                    const bool r0 = (h_sc_h8[size_t(t) * 65536u + j0] >= tr);
                    const bool r1 = (h_sc_h8[size_t(t) * 65536u + j1] >= tr);
                    if (g0 != r0 || g1 != r1) ++sqz_bm_bad;
                }
            }
        }
    }

    const double us_f8bf = bench_plan(rt, pl_f8bf, 5, 30);
    const double us_h8_f0 = bench_plan(rt, pl_h8_f0, 5, 30);
    const double us_h8_f1 = bench_plan(rt, pl_h8_f1, 5, 30);
    const bool ok = (adv_inf == 0u && adv_neg_nonzero == 0u && adv_val_bad == 0u &&
                     lane_bad == 0u && cos_vs_f8bf >= 0.995 &&
                     sqz_cnt_bad == 0u && sqz_val_bad == 0u && sqz_bm_bad == 0u);
    std::printf("  adv(inf=%u neg_nz=%u val_bad=%u) lane_bad=%u max_rel=%.4f cos_vs_f8bf=%.6f\n",
                adv_inf, adv_neg_nonzero, adv_val_bad, lane_bad, max_rel, cos_vs_f8bf);
    std::printf("  dual_sqz(cnt_bad=%u val_bad=%u bm_bad=%u)\n", sqz_cnt_bad, sqz_val_bad, sqz_bm_bad);
    std::printf("  [T=32 8K BENCH] FP8->BF16=%.1f us | FP8_152(f0)=%.1f us (%.2fx) | FP8_152(Dual-SQZ)=%.1f us (%.2fx)\n",
                us_f8bf, us_h8_f0, (us_h8_f0 > 0 ? us_f8bf / us_h8_f0 : 0.0),
                us_h8_f1, (us_h8_f1 > 0 ? us_f8bf / us_h8_f1 : 0.0));
    std::printf("  -> %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    int module = 0;
    std::string obj_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--module" && i + 1 < argc) module = std::atoi(argv[++i]);
        else if (a.rfind("--module=", 0) == 0) module = std::atoi(a.c_str() + 9);
        else if (a.rfind("--obj-dir=", 0) == 0) obj_dir = a.substr(10);
        else if (a == "--obj-dir" && i + 1 < argc) obj_dir = argv[++i];
        else if (a == "--help" || a == "-h") {
            std::printf("Usage: %s --module N [--obj-dir=DIR]\n", argv[0]);
            return 0;
        }
    }
    if (!DirectRuntime::ensure_scal_config()) {
        std::fprintf(stderr, "ERROR: SCAL config not found\n");
        return 1;
    }
    obj_dir = g2m::resolve_tpc_obj_dir(obj_dir, "dsv41_indexer_mme_reduce_f8_r1c_gaudi2.o");
    g2m::Device dev(module);
    g2m::Stream syn_st(dev);
    g2m::run_direct_anchor(dev, syn_st);
    DirectRuntime rt(dev);
    std::printf("[test_w75_m0_parity] module=%d obj_dir=%s sram=%.1f MiB\n",
                module, obj_dir.c_str(), double(rt.sram_usable()) / (1024.0 * 1024.0));
    bool all_ok = true;
    all_ok &= check_route3b_paged(rt, dev, obj_dir);
    all_ok &= check_route1c(rt, dev, obj_dir);
    all_ok &= check_w75_pf(rt, dev, obj_dir);
    std::printf("\n[test_w75_m0_parity] OVERALL=%s\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
