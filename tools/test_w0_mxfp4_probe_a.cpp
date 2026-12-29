// SPDX-License-Identifier: Apache-2.0
// Wave 0 Probe A: Single-card m0 50 MHz Roofline & Breakeven Gate for 8c Native MXFP4 HBM
// + Rolling-SRAM FP8 Ping-Pong MoE (Wave 1B 50M+ KV admission gate).
//
// Measures on real HL-225 silicon (`HABANA_VISIBLE_MODULES=0`, zero RoCE QP, dropped == 0):
//   1. Exact DSV4.1 EP8 local expert shape: E_loc = 48, H (kDim) = 5120, I (kInterDim) = 2304
//      (W13 = [4608, 5120], W2 = [5120, 2304]; 40 MoE layers -> 63.28 GiB FP8_143 vs 33.62 GiB MXFP4).
//   2. Lossless CPU-parity verification on expert 0 of mxfp4_deq_f8_143 (real chan_scale + E2M1/E8M0).
//   3. Pure MXFP4 -> SRAM dequantization (mxfp4_deq_f8_143 W13/W2 + mxfp4_deq2_f8_143 paired W2)
//      swept over n_active in {8, 16, 24, 32, 48}, reporting 50 MHz us/L, 40L ms, HBM read GB/s,
//      and SRAM write GB/s.
//   4. Direct HBM FP8_143 (and FP8_152) MME weight-read baseline across n_active & m_cap in {8,16,32,64,128}.
//   5. Overlapped Rolling-SRAM FP8 Ping-Pong (deq || MME-from-SRAM, matching production emit)
//      across n_active in {8, 16, 24, 32, 48} and m_cap in {8, 16, 32, 64, 128}, plus exact
//      uniform-routing C_breakeven table (C = 1..512, K_ver = 1 and 6) and GO/CONDITIONAL-GO/NO-GO verdict.
//
// Safety: strictly single card module_id=0, init_hccl=false, standalone non-G2M_CPU_ONLY target.

#include "direct_mme_internal.hpp"
#include "g2m/direct_mme.hpp"
#include "g2m/graph.hpp"
#include "g2m/runtime.hpp"

#include <hlthunk.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace g2m;

constexpr uint32_t kDim = 5120u;        // DSV4.1 hidden_size
constexpr uint32_t kInter = 2304u;      // DSV4.1 moe_intermediate_size
constexpr uint32_t kW13N = 2u * kInter; // 4608 (18 * 256)
constexpr uint32_t kW2N = kDim;         // 5120 (20 * 256)
constexpr uint32_t kELoc = 48u;         // 384 / 8 on EP8
constexpr uint32_t kEGlob = 384u;
constexpr uint32_t kTopK = 8u;
constexpr uint32_t kLayers = 40u;

constexpr uint64_t kW13Mxfp4NibBytes = uint64_t(kW13N) * (kDim / 2u);    // 11,796,480
constexpr uint64_t kW13Mxfp4ScBytes  = uint64_t(kW13N) * (kDim / 32u);   //    737,280
constexpr uint64_t kW2Mxfp4NibBytes  = uint64_t(kW2N) * (kInter / 2u);   //  5,898,240
constexpr uint64_t kW2Mxfp4ScBytes   = uint64_t(kW2N) * (kInter / 32u);  //    368,640
constexpr uint64_t kW13Fp8Bytes      = uint64_t(kW13N) * kDim;           // 23,592,960 (22.5 MiB)
constexpr uint64_t kW2Fp8Bytes       = uint64_t(kW2N) * kInter;          // 11,796,480 (11.25 MiB)
constexpr uint64_t kPerExpMxfp4Bytes = kW13Mxfp4NibBytes + kW13Mxfp4ScBytes + kW2Mxfp4NibBytes + kW2Mxfp4ScBytes; // 18,800,640
constexpr uint64_t kPerExpFp8Bytes   = kW13Fp8Bytes + kW2Fp8Bytes;       // 35,389,440

uint64_t align256(uint64_t x) { return (x + 255ull) & ~255ull; }

struct ProbeCfg {
    std::string scal_cfg;
    std::string tpc_obj_dir;
    uint64_t sram_code_pool_kb = 2560ull;
    int warmup = 3;
    int iters = 10;
};

DirectTpcTensor t1(uint64_t addr, DType dt, uint32_t d0) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 1; t.sizes[0] = d0;
    return t;
}
DirectTpcTensor t2(uint64_t addr, DType dt, uint32_t d0, uint32_t d1) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 2; t.sizes[0] = d0; t.sizes[1] = d1;
    return t;
}
DirectTpcTensor t3(uint64_t addr, DType dt, uint32_t d0, uint32_t d1, uint32_t d2) {
    DirectTpcTensor t{};
    t.addr = addr; t.dtype = dt; t.dims = 3; t.sizes[0] = d0; t.sizes[1] = d1; t.sizes[2] = d2;
    return t;
}

int read_module_id_for_pci_bus(const std::string& pci_bus) {
    const std::filesystem::path accel_dir("/sys/class/accel");
    std::error_code ec;
    if (!std::filesystem::is_directory(accel_dir, ec)) return -1;
    for (const auto& ent : std::filesystem::directory_iterator(accel_dir, ec)) {
        const auto dev_link = ent.path() / "device";
        std::error_code ec2;
        const auto resolved = std::filesystem::read_symlink(dev_link, ec2);
        if (ec2) continue;
        if (resolved.filename().string() != pci_bus) continue;
        std::ifstream mid(dev_link / "module_id");
        int m = -1;
        if (mid >> m) return m;
    }
    return -1;
}

void verify_single_card_m0_guard(DirectRuntime& rt) {
    const char* vis = std::getenv("HABANA_VISIBLE_MODULES");
    if (!vis || std::string(vis) != "0") {
        throw std::runtime_error(
            std::string("safety guard: HABANA_VISIBLE_MODULES must be '0', got '") +
            (vis ? vis : "<unset>") + "'");
    }
    char bus_id[64] = {};
    if (hlthunk_get_pci_bus_id_from_fd(rt.impl().fd, bus_id, sizeof(bus_id)) != 0) {
        throw std::runtime_error("hlthunk_get_pci_bus_id_from_fd failed");
    }
    const int phys_mod = read_module_id_for_pci_bus(bus_id);
    std::printf("[guard] HABANA_VISIBLE_MODULES=%s pci_bus=%s phys_module_id=%d sob_count=%u\n",
                vis, bus_id, phys_mod, rt.impl().sob_count);
    if (phys_mod != 0) {
        throw std::runtime_error("safety guard: resolved physical module_id != 0");
    }
    if (rt.impl().sob_count <= 96u) {
        throw std::runtime_error("DirectRuntime sob_count <= 96");
    }
}

// Compute exact non-overlapping union duration in 50 MHz ticks relative to base tick t0.
double union_us(std::vector<std::pair<uint64_t, uint64_t>> intervals, double mhz) {
    if (intervals.empty()) return 0.0;
    std::sort(intervals.begin(), intervals.end());
    uint64_t tot = 0, cur_s = intervals[0].first, cur_e = intervals[0].second;
    for (size_t i = 1; i < intervals.size(); ++i) {
        if (intervals[i].first <= cur_e) {
            cur_e = std::max(cur_e, intervals[i].second);
        } else {
            tot += cur_e - cur_s;
            cur_s = intervals[i].first;
            cur_e = intervals[i].second;
        }
    }
    tot += cur_e - cur_s;
    return double(tot) / mhz;
}

struct TickStats {
    double span_med_us = 0.0;
    double span_mean_us = 0.0;
    double span_p95_us = 0.0;
    double tpc_union_med_us = 0.0;
    double mme_union_med_us = 0.0;
    double wall_med_us = 0.0;
    uint32_t max_dropped = 0;
    size_t event_count = 0;
    size_t mme_ev_count = 0;
    size_t mme_has_end_count = 0;
};

double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double idx = p * double(v.size() - 1u);
    const size_t lo = size_t(std::floor(idx));
    const size_t hi = std::min(v.size() - 1u, lo + 1u);
    const double frac = idx - double(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

TickStats measure_plan_50mhz(DirectRuntime& rt, DirectPlan& pl, int warmup, int iters, const char* label) {
    for (int i = 0; i < warmup; ++i) pl.run();
    const double mhz = rt.device_tick_mhz();
    std::vector<double> spans, tpcs, mmes, walls;
    spans.reserve(size_t(iters));
    tpcs.reserve(size_t(iters));
    mmes.reserve(size_t(iters));
    walls.reserve(size_t(iters));
    TickStats out{};
    for (int i = 0; i < iters; ++i) {
        rt.reset_device_tick_buffer();
        const auto w0 = std::chrono::steady_clock::now();
        pl.run();
        const auto w1 = std::chrono::steady_clock::now();
        const uint32_t dropped = rt.device_tick_dropped();
        out.max_dropped = std::max(out.max_dropped, dropped);
        if (dropped != 0u) {
            throw std::runtime_error(std::string(label) + ": 50 MHz tick profiler dropped=" + std::to_string(dropped));
        }
        const auto evs = rt.collect_device_ticks();
        out.event_count = evs.size();
        out.mme_ev_count = 0;
        out.mme_has_end_count = 0;
        uint32_t ref_t = 0u;
        bool have_ref = false;
        std::vector<std::pair<uint64_t, uint64_t>> all_iv, tpc_iv, mme_iv;
        for (const auto& ev : evs) {
            if (!ev.valid) continue;
            if (ev.is_mme) {
                ++out.mme_ev_count;
                if (ev.has_end) ++out.mme_has_end_count;
            }
            if (!ev.has_end) continue;
            if (!have_ref) { ref_t = ev.t_start_min; have_ref = true; }
            const uint64_t ts = uint64_t(uint32_t(ev.t_start_min - ref_t));
            const uint64_t te = uint64_t(uint32_t(ev.t_end_max - ref_t));
            if (te < ts) continue;
            all_iv.push_back({ts, te});
            if (ev.is_mme) mme_iv.push_back({ts, te});
            else tpc_iv.push_back({ts, te});
        }
        if (all_iv.empty()) {
            throw std::runtime_error(std::string(label) + ": 0 valid 50 MHz tick events collected");
        }
        uint64_t mn = all_iv[0].first, mx = all_iv[0].second;
        for (const auto& iv : all_iv) {
            mn = std::min(mn, iv.first);
            mx = std::max(mx, iv.second);
        }
        spans.push_back(double(mx - mn) / mhz);
        tpcs.push_back(union_us(std::move(tpc_iv), mhz));
        mmes.push_back(union_us(std::move(mme_iv), mhz));
        walls.push_back(std::chrono::duration<double, std::micro>(w1 - w0).count());
    }
    out.span_med_us = percentile(spans, 0.50);
    out.span_mean_us = std::accumulate(spans.begin(), spans.end(), 0.0) / double(spans.size());
    out.span_p95_us = percentile(spans, 0.95);
    out.tpc_union_med_us = percentile(tpcs, 0.50);
    out.mme_union_med_us = percentile(mmes, 0.50);
    out.wall_med_us = percentile(walls, 0.50);
    return out;
}

// Exact CPU reference for MXFP4 -> FP8_143 per-channel lossless dequant (matches dsv41_mxfp4_deq_f8_143).
uint8_t cpu_deq_nibble(uint8_t nib, uint8_t bs_code, uint8_t c_code) {
    static constexpr uint8_t kLut[16] = {
        0x00, 0x60, 0x68, 0x6c, 0x70, 0x74, 0x78, 0x7c,
        0x00, 0xe0, 0xe8, 0xec, 0xf0, 0xf4, 0xf8, 0xfc
    };
    const int d = (c_code > bs_code) ? int(c_code - bs_code) : 0;
    const uint8_t e_neg = (d > 12) ? 0xFFu : uint8_t(d << 3);
    const uint8_t v = kLut[nib & 0xFu];
    return (v > e_neg) ? uint8_t(v - e_neg) : 0u;
}

int run_probe(const ProbeCfg& cfg) {
    DirectRuntime::ensure_scal_config(cfg.scal_cfg);
    Device dev(0, /*init_hccl=*/false);
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);
    DirectRuntime rt(dev, cfg.sram_code_pool_kb << 10);
    verify_single_card_m0_guard(rt);

    rt.enable_device_tick_profiler(65536u);
    const double mhz = rt.device_tick_mhz();
    const uint64_t usable = rt.sram_usable();
    const uint64_t s0 = align256(rt.sram_base());
    const uint64_t s_w13[2] = {s0, align256(s0 + kW13Fp8Bytes)};
    const uint64_t s_w2_pair[2] = {s0, align256(s0 + 2ull * kW2Fp8Bytes)};
    const uint64_t s_end = s_w13[1] + kW13Fp8Bytes;

    std::printf("\n=== Wave 0 Probe A: DSV4.1 EP8 E_loc=%u (H=%u, I=%u) MXFP4->SRAM vs HBM FP8 ===\n",
                kELoc, kDim, kInter);
    std::printf("[env] tick_mhz=%.5f raw_sram=%llu B data_sram_usable=%llu B (%.4f MiB) code_pool_kb=%llu\n",
                mhz,
                static_cast<unsigned long long>(rt.sram_size()),
                static_cast<unsigned long long>(usable),
                double(usable) / 1048576.0,
                static_cast<unsigned long long>(cfg.sram_code_pool_kb));
    std::printf("[sram] 2x W13_FP8 (2x22.50 MiB) = %llu B (%.4f MiB), headroom=%lld B (%.2f KiB)\n",
                static_cast<unsigned long long>(s_end - s0),
                double(s_end - s0) / 1048576.0,
                static_cast<long long>(usable) - static_cast<long long>(s_end - s0),
                double(int64_t(usable) - int64_t(s_end - s0)) / 1024.0);
    if (s_end - s0 > usable) {
        throw std::runtime_error("2x22.5 MiB ping-pong does not fit inside data_sram_usable");
    }

    // Exact HBM footprint math (40 MoE layers, EP8 = 48 local experts/card).
    const double mxfp4_40l_gib = double(kPerExpMxfp4Bytes * kELoc * kLayers) / double(1ull << 30);
    const double fp8_40l_gib = double(kPerExpFp8Bytes * kELoc * kLayers) / double(1ull << 30);
    const double cmeta_40l_gib = double(uint64_t(kW13N + kW2N) * 3ull * kELoc * kLayers) / double(1ull << 30);
    const double saved_card_gib = (fp8_40l_gib - mxfp4_40l_gib);
    std::printf("[hbm] 40L x 48e/card: MXFP4=%.3f GiB | FP8_143=%.3f GiB (+c_code/c_scale=%.3f GiB) | saved=%.3f GiB/card (8c=%.2f GiB)\n",
                mxfp4_40l_gib, fp8_40l_gib, cmeta_40l_gib, saved_card_gib, saved_card_gib * 8.0);
    std::printf("[hbm] NOTE: Analytical H=5120, I=1536 (ratio 1536/2304=0.6667x): MXFP4=%.3f GiB | FP8_143=%.3f GiB | saved=%.3f GiB/card\n",
                mxfp4_40l_gib * (1536.0 / 2304.0), fp8_40l_gib * (1536.0 / 2304.0), saved_card_gib * (1536.0 / 2304.0));
    std::printf("[io]  Per-layer 48e traffic: MXFP4_read=%.2f MB (%.2f MiB) | FP8_write/read=%.2f MB (%.2f MiB) | amp=%.3fx\n",
                double(kPerExpMxfp4Bytes * kELoc) / 1e6,
                double(kPerExpMxfp4Bytes * kELoc) / 1048576.0,
                double(kPerExpFp8Bytes * kELoc) / 1e6,
                double(kPerExpFp8Bytes * kELoc) / 1048576.0,
                double(kPerExpFp8Bytes) / double(kPerExpMxfp4Bytes));

    // Load TPC kernels.
    const std::string obj_dir = resolve_tpc_obj_dir(cfg.tpc_obj_dir, "dsv41_mxfp4_deq_f8_143_gaudi2.o");
    const uint64_t k_cs   = rt.load_tpc_elf(obj_dir + "/dsv41_mxfp4_chan_scale_gaudi2.o", /*pin_in_sram=*/false);
    const uint64_t k_deq  = rt.load_tpc_elf(obj_dir + "/dsv41_mxfp4_deq_f8_143_gaudi2.o", /*pin_in_sram=*/false);
    const uint64_t k_deq2 = rt.load_tpc_elf(obj_dir + "/dsv41_mxfp4_deq2_f8_143_gaudi2.o", /*pin_in_sram=*/false);
    std::printf("[kern] obj_dir=%s loaded chan_scale/deq/deq2\n", obj_dir.c_str());

    // Allocate 48 experts (realistic full-layer streaming footprint: 860 MiB MXFP4 + 1,620 MiB FP8).
    DeviceBuffer b_w13_w(dev, kW13Mxfp4NibBytes * kELoc);
    DeviceBuffer b_w13_s(dev, kW13Mxfp4ScBytes * kELoc);
    DeviceBuffer b_w2_w(dev, kW2Mxfp4NibBytes * kELoc);
    DeviceBuffer b_w2_s(dev, kW2Mxfp4ScBytes * kELoc);
    DeviceBuffer b_w13_cc(dev, uint64_t(kW13N) * kELoc);
    DeviceBuffer b_w13_cs(dev, uint64_t(kW13N) * 2ull * kELoc);
    DeviceBuffer b_w2_cc(dev, uint64_t(kW2N) * kELoc);
    DeviceBuffer b_w2_cs(dev, uint64_t(kW2N) * 2ull * kELoc);
    DeviceBuffer b_w13_fp8(dev, kW13Fp8Bytes * kELoc);
    DeviceBuffer b_w2_fp8(dev, kW2Fp8Bytes * kELoc);
    DeviceBuffer b_exp_list(dev, align256(uint64_t(kELoc) * 4ull));

    // Activation buffers (sized for max M=256 per expert; 2-buffered outputs avoid cross-MME WAR hazard).
    constexpr uint32_t kMaxM = 256u;
    DeviceBuffer b_x13(dev, uint64_t(kMaxM) * kDim);
    DeviceBuffer b_y13(dev, 2ull * uint64_t(kMaxM) * kW13N * 2ull);
    DeviceBuffer b_x2(dev, uint64_t(kMaxM) * kInter);
    DeviceBuffer b_y2(dev, 2ull * uint64_t(kMaxM) * kW2N * 2ull);

    // Populate randomized realistic MXFP4 weights (upload one 1-expert pattern repeated with deterministic variation).
    std::mt19937 rng(20261226u);
    std::vector<uint8_t> h_w13_nib(kW13Mxfp4NibBytes);
    std::vector<uint8_t> h_w13_sc(kW13Mxfp4ScBytes);
    std::vector<uint8_t> h_w2_nib(kW2Mxfp4NibBytes);
    std::vector<uint8_t> h_w2_sc(kW2Mxfp4ScBytes);
    std::uniform_int_distribution<int> d_byte(0, 255);
    std::uniform_int_distribution<int> d_exp(115, 127);  // realistic DSV4.1 E8M0 spread <= 12
    for (auto& v : h_w13_nib) v = uint8_t(d_byte(rng));
    for (auto& v : h_w13_sc) v = uint8_t(d_exp(rng));
    for (auto& v : h_w2_nib) v = uint8_t(d_byte(rng));
    for (auto& v : h_w2_sc) v = uint8_t(d_exp(rng));

    // Replicate across all 48 experts (distinct physical HBM addresses across 860 MiB!).
    for (uint32_t e = 0; e < kELoc; ++e) {
        h_w13_sc[e % h_w13_sc.size()] = uint8_t(120 + (e & 7));
        h_w2_sc[e % h_w2_sc.size()] = uint8_t(118 + (e & 7));
        rt.pdma_h2d_sync(h_w13_nib.data(), b_w13_w.address() + uint64_t(e) * kW13Mxfp4NibBytes, kW13Mxfp4NibBytes);
        rt.pdma_h2d_sync(h_w13_sc.data(),  b_w13_s.address() + uint64_t(e) * kW13Mxfp4ScBytes,  kW13Mxfp4ScBytes);
        rt.pdma_h2d_sync(h_w2_nib.data(),  b_w2_w.address()  + uint64_t(e) * kW2Mxfp4NibBytes,  kW2Mxfp4NibBytes);
        rt.pdma_h2d_sync(h_w2_sc.data(),   b_w2_s.address()  + uint64_t(e) * kW2Mxfp4ScBytes,   kW2Mxfp4ScBytes);
    }
    std::vector<int32_t> h_exp_list(kELoc);
    std::iota(h_exp_list.begin(), h_exp_list.end(), 0);
    rt.pdma_h2d_sync(h_exp_list.data(), b_exp_list.address(), uint64_t(kELoc) * 4ull);

    std::vector<uint8_t> h_x13(uint64_t(kMaxM) * kDim, 0x38u);  // FP8_143 = 1.0
    std::vector<uint8_t> h_x2(uint64_t(kMaxM) * kInter, 0x38u);
    rt.pdma_h2d_sync(h_x13.data(), b_x13.address(), h_x13.size());
    rt.pdma_h2d_sync(h_x2.data(),  b_x2.address(),  h_x2.size());

    // Step 1: Compute authentic per-channel c_code / c_scale on all 48 experts.
    {
        DirectPlan pl(rt);
        DirectTpcTensor t13[4] = {
            t3(b_w13_w.address(), DType::U8, kW13N, kDim / 2u, kELoc),
            t3(b_w13_s.address(), DType::U8, kW13N, kDim / 32u, kELoc),
            t2(b_w13_cc.address(), DType::U8, kW13N, kELoc),
            t2(b_w13_cs.address(), DType::BF16, kW13N, kELoc),
        };
        DirectTpcTensor t2_[4] = {
            t3(b_w2_w.address(), DType::U8, kW2N, kInter / 2u, kELoc),
            t3(b_w2_s.address(), DType::U8, kW2N, kInter / 32u, kELoc),
            t2(b_w2_cc.address(), DType::U8, kW2N, kELoc),
            t2(b_w2_cs.address(), DType::BF16, kW2N, kELoc),
        };
        pl.add_tpc_grid(k_cs, t13, {}, {18u * kELoc, 1, 1, 1, 1}, 0, 24);
        pl.add_tpc_grid(k_cs, t2_, {}, {20u * kELoc, 1, 1, 1, 1}, 0, 24);
        pl.prepare();
        pl.run();
    }

    // Step 2: Materialize HBM FP8_143 weights for all 48 experts & verify expert 0 parity vs CPU.
    for (uint32_t e0 = 0; e0 < kELoc; e0 += 8u) {
        const uint32_t e1 = std::min(kELoc, e0 + 8u);
        DirectPlan pl(rt);
        for (uint32_t e = e0; e < e1; ++e) {
            DirectTpcTensor t13[5] = {
                t3(b_w13_w.address(), DType::U8, kW13N, kDim / 2u, kELoc),
                t3(b_w13_s.address(), DType::U8, kW13N, kDim / 32u, kELoc),
                t2(b_w13_cc.address(), DType::U8, kW13N, kELoc),
                t1(b_exp_list.address(), DType::I32, kELoc),
                t2(b_w13_fp8.address() + uint64_t(e) * kW13Fp8Bytes, DType::U8, kW13N, kDim),
            };
            const uint32_t sd13[3] = {0u, e, 4u};
            pl.add_tpc_grid(k_deq, t13, sd13, {18u * 4u, 1, 1, 1, 1}, 0, 24);

            DirectTpcTensor t2_[5] = {
                t3(b_w2_w.address(), DType::U8, kW2N, kInter / 2u, kELoc),
                t3(b_w2_s.address(), DType::U8, kW2N, kInter / 32u, kELoc),
                t2(b_w2_cc.address(), DType::U8, kW2N, kELoc),
                t1(b_exp_list.address(), DType::I32, kELoc),
                t2(b_w2_fp8.address() + uint64_t(e) * kW2Fp8Bytes, DType::U8, kW2N, kInter),
            };
            const uint32_t sd2[3] = {0u, e, 3u};
            pl.add_tpc_grid(k_deq, t2_, sd2, {20u * 3u, 1, 1, 1, 1}, 0, 24);
        }
        pl.prepare();
        pl.run();
    }
    // Verify expert 0 exactness against CPU reference (re-read expert 0's c_code and first 64 K cols).
    {
        std::vector<uint8_t> h_cc0(kW13N);
        std::vector<uint8_t> h_w0_nib(uint64_t(kW13N) * 32u);
        std::vector<uint8_t> h_w0_sc(uint64_t(kW13N) * 2u);
        std::vector<uint8_t> h_out0(uint64_t(kW13N) * 64u);
        rt.pdma_d2h_sync(b_w13_cc.address(), h_cc0.data(), h_cc0.size());
        rt.pdma_d2h_sync(b_w13_w.address(), h_w0_nib.data(), h_w0_nib.size());
        rt.pdma_d2h_sync(b_w13_s.address(), h_w0_sc.data(), h_w0_sc.size());
        rt.pdma_d2h_sync(b_w13_fp8.address(), h_out0.data(), h_out0.size());
        uint64_t bad = 0;
        for (uint32_t kb = 0; kb < 2u; ++kb) {
            for (uint32_t r = 0; r < 16u; ++r) {
                const uint32_t kk = kb * 32u + r * 2u;
                for (uint32_t n = 0; n < kW13N; ++n) {
                    const uint8_t nib = h_w0_nib[size_t(kb * 16u + r) * kW13N + n];
                    const uint8_t bs_c = h_w0_sc[size_t(kb) * kW13N + n];
                    const uint8_t cc = h_cc0[n];
                    if (h_out0[size_t(kk) * kW13N + n] != cpu_deq_nibble(nib & 0xFu, bs_c, cc)) ++bad;
                    if (h_out0[size_t(kk + 1u) * kW13N + n] != cpu_deq_nibble(nib >> 4, bs_c, cc)) ++bad;
                }
            }
        }
        std::printf("[parity] mxfp4_deq_f8_143 expert 0 (294,912 weights): bad=%llu -> %s\n",
                    static_cast<unsigned long long>(bad), bad == 0 ? "PASS" : "FAIL");
        if (bad != 0) throw std::runtime_error("mxfp4_deq_f8_143 CPU parity failed");
    }

    // Step 3: Pure MXFP4 -> SRAM dequantization sweeps (n_active in {8, 16, 24, 32, 48}).
    std::printf("\n=== [A1-A3] Pure MXFP4 -> SRAM Dequant (50 MHz, dropped=0) ===\n");
    std::printf("%6s | %9s | %9s | %9s | %9s | %8s | %9s | %9s\n",
                "n_act", "W13_us", "W2_1e_us", "W2_2e_us", "Tot_us/L", "40L_ms", "HBM_GB/s", "SRAM_GB/s");
    std::vector<uint32_t> n_acts = {8u, 16u, 24u, 32u, 48u};
    double deq48_tot_us = 0.0, deq48_w13_us = 0.0, deq48_w2_2e_us = 0.0, deq48_w2_1e_us = 0.0;
    for (uint32_t na : n_acts) {
        // W13 single-expert rolling into s_w13[k&1] (2x22.5 MiB).
        DirectPlan pl_w13(rt);
        pl_w13.set_prof_tag("deq_w13");
        for (uint32_t k = 0; k < na; ++k) {
            const uint32_t buf = k & 1u;
            const int s_deq = (k + 1u == na) ? -1 : int(k);
            const int w_prev = (k == 0u) ? -1 : int(k - 1u);
            DirectTpcTensor td[5] = {
                t3(b_w13_w.address(), DType::U8, kW13N, kDim / 2u, kELoc),
                t3(b_w13_s.address(), DType::U8, kW13N, kDim / 32u, kELoc),
                t2(b_w13_cc.address(), DType::U8, kW13N, kELoc),
                t1(b_exp_list.address(), DType::I32, kELoc),
                t2(s_w13[buf], DType::U8, kW13N, kDim),
            };
            const uint32_t sd[3] = {0u, k, 4u};
            pl_w13.add_tpc_grid(k_deq, td, sd, {18u * 4u, 1, 1, 1, 1}, 0, 24, w_prev, w_prev < 0 ? 0u : 24u, s_deq);
        }
        pl_w13.prepare();
        const auto st_w13 = measure_plan_50mhz(rt, pl_w13, cfg.warmup, cfg.iters, "deq_w13");

        // W2 single-expert deq (ks=3).
        DirectPlan pl_w2_1e(rt);
        pl_w2_1e.set_prof_tag("deq_w2_1e");
        for (uint32_t k = 0; k < na; ++k) {
            const uint32_t buf = k & 1u;
            const int s_deq = (k + 1u == na) ? -1 : int(k);
            const int w_prev = (k == 0u) ? -1 : int(k - 1u);
            DirectTpcTensor td[5] = {
                t3(b_w2_w.address(), DType::U8, kW2N, kInter / 2u, kELoc),
                t3(b_w2_s.address(), DType::U8, kW2N, kInter / 32u, kELoc),
                t2(b_w2_cc.address(), DType::U8, kW2N, kELoc),
                t1(b_exp_list.address(), DType::I32, kELoc),
                t2(s_w2_pair[buf], DType::U8, kW2N, kInter),
            };
            const uint32_t sd[3] = {0u, k, 3u};
            pl_w2_1e.add_tpc_grid(k_deq, td, sd, {20u * 3u, 1, 1, 1, 1}, 0, 24, w_prev, w_prev < 0 ? 0u : 24u, s_deq);
        }
        pl_w2_1e.prepare();
        const auto st_w2_1e = measure_plan_50mhz(rt, pl_w2_1e, cfg.warmup, cfg.iters, "deq_w2_1e");

        // W2 paired-expert deq2 (ks=3, matching production dsv41_dspark_emit).
        const uint32_t np = (na + 1u) / 2u;
        DirectPlan pl_w2_2e(rt);
        pl_w2_2e.set_prof_tag("deq_w2_2e");
        for (uint32_t p = 0; p < np; ++p) {
            const uint32_t buf = p & 1u;
            const int s_deq = (p + 1u == np) ? -1 : int(p);
            const int w_prev = (p == 0u) ? -1 : int(p - 1u);
            DirectTpcTensor td[5] = {
                t3(b_w2_w.address(), DType::U8, kW2N, kInter / 2u, kELoc),
                t3(b_w2_s.address(), DType::U8, kW2N, kInter / 32u, kELoc),
                t2(b_w2_cc.address(), DType::U8, kW2N, kELoc),
                t1(b_exp_list.address(), DType::I32, kELoc),
                t3(s_w2_pair[buf], DType::U8, kW2N, kInter, 2u),
            };
            const uint32_t sd[2] = {p * 2u, 3u};
            pl_w2_2e.add_tpc_grid(k_deq2, td, sd, {20u * 3u * 2u, 1, 1, 1, 1}, 0, 24, w_prev, w_prev < 0 ? 0u : 24u, s_deq);
        }
        pl_w2_2e.prepare();
        const auto st_w2_2e = measure_plan_50mhz(rt, pl_w2_2e, cfg.warmup, cfg.iters, "deq_w2_2e");

        const double tot_us = st_w13.span_med_us + st_w2_2e.span_med_us;
        const double hbm_gbps = (double(kPerExpMxfp4Bytes) * double(na) / 1e9) / (tot_us / 1e6);
        const double sram_gbps = (double(kPerExpFp8Bytes) * double(na) / 1e9) / (tot_us / 1e6);
        std::printf("%6u | %9.2f | %9.2f | %9.2f | %9.2f | %8.2f | %9.1f | %9.1f\n",
                    na, st_w13.span_med_us, st_w2_1e.span_med_us, st_w2_2e.span_med_us,
                    tot_us, tot_us * double(kLayers) / 1e3, hbm_gbps, sram_gbps);
        if (na == 48u) {
            deq48_w13_us = st_w13.span_med_us;
            deq48_w2_1e_us = st_w2_1e.span_med_us;
            deq48_w2_2e_us = st_w2_2e.span_med_us;
            deq48_tot_us = tot_us;
        }
    }

    // Step 4: Direct HBM FP8_143 MME vs Overlapped Rolling-SRAM FP8 Ping-Pong (deq || MME).
    std::printf("\n=== [A4 & A6] Direct HBM FP8_143 MME vs Overlapped Rolling-SRAM PP (50 MHz, dropped=0) ===\n");
    std::printf("%5s %5s | %9s %9s %9s %8s | %9s %9s %9s %9s %8s | %7s\n",
                "n_act", "m_cap",
                "HBM_W13", "HBM_W2", "HBM_Tot", "HBM_GB/s",
                "PP_W13", "PP_W2", "PP_Tot", "PP_TPCu", "PP_MMEu",
                "PP/HBM");

    auto bench_hbm_and_pp = [&](uint32_t na, uint32_t M) -> std::pair<double, double> {
        const MmeTemplate tm13 = MmeTemplate::make_fp8_w2_4w1h(M, kDim, kW13N);
        const MmeTemplate tm2  = MmeTemplate::make_fp8_w2_4w1h(M, kInter, kW2N);
        const uint64_t y13_sz = uint64_t(M) * kW13N * 2ull;
        const uint64_t y2_sz  = uint64_t(M) * kW2N * 2ull;

        // HBM FP8_143 W13 (na experts sequential, dual-MME inside each expert, double-buffered output).
        DirectPlan pl_hw13(rt);
        pl_hw13.set_prof_tag("hbm_w13");
        for (uint32_t k = 0; k < na; ++k) {
            const uint32_t buf = k & 1u;
            const int s_m = (k + 2u >= na) ? -1 : int(k);
            const int w_m = (k < 2u) ? -1 : int(k - 2u);
            pl_hw13.add_mme(tm13, b_x13.address(), b_w13_fp8.address() + uint64_t(k) * kW13Fp8Bytes,
                            b_y13.address() + uint64_t(buf) * y13_sz, 0,
                            w_m, w_m < 0 ? 0u : tm13.signal_count, s_m, {-1, -1, -1, -1}, buf == 0u ? 3 : 2);
        }
        pl_hw13.prepare();
        const auto st_hw13 = measure_plan_50mhz(rt, pl_hw13, cfg.warmup, cfg.iters, "hbm_w13");

        // HBM FP8_143 W2 (na experts).
        DirectPlan pl_hw2(rt);
        pl_hw2.set_prof_tag("hbm_w2");
        for (uint32_t k = 0; k < na; ++k) {
            const uint32_t buf = k & 1u;
            const int s_m = (k + 2u >= na) ? -1 : int(k);
            const int w_m = (k < 2u) ? -1 : int(k - 2u);
            pl_hw2.add_mme(tm2, b_x2.address(), b_w2_fp8.address() + uint64_t(k) * kW2Fp8Bytes,
                           b_y2.address() + uint64_t(buf) * y2_sz, 0,
                           w_m, w_m < 0 ? 0u : tm2.signal_count, s_m, {-1, -1, -1, -1}, buf == 0u ? 3 : 2);
        }
        pl_hw2.prepare();
        const auto st_hw2 = measure_plan_50mhz(rt, pl_hw2, cfg.warmup, cfg.iters, "hbm_w2");

        // Overlapped Rolling-SRAM FP8 Ping-Pong W13 (deq(k) || MME(k-1) on s_w13[k&1]).
        DirectPlan pl_pw13(rt);
        pl_pw13.set_prof_tag("pp_w13");
        for (uint32_t k = 0; k < na; ++k) {
            const uint32_t buf = k & 1u;
            const int f_buf = (buf == 0u) ? 3 : 2;
            const int s_deq = int(k);
            const int s_mme = (k + 2u >= na) ? -1 : int(kELoc + k);
            const int w_deq = (k < 2u) ? -1 : int(kELoc + k - 2u);
            DirectTpcTensor td[5] = {
                t3(b_w13_w.address(), DType::U8, kW13N, kDim / 2u, kELoc),
                t3(b_w13_s.address(), DType::U8, kW13N, kDim / 32u, kELoc),
                t2(b_w13_cc.address(), DType::U8, kW13N, kELoc),
                t1(b_exp_list.address(), DType::I32, kELoc),
                t2(s_w13[buf], DType::U8, kW13N, kDim),
            };
            const uint32_t sd[3] = {0u, k, 4u};
            pl_pw13.add_tpc_grid(k_deq, td, sd, {18u * 4u, 1, 1, 1, 1}, 0, 24,
                                 w_deq, w_deq < 0 ? 0u : tm13.signal_count, s_deq,
                                 0xa, {}, 0, {}, f_buf);
            pl_pw13.add_mme(tm13, b_x13.address(), s_w13[buf],
                            b_y13.address() + uint64_t(buf) * y13_sz, 0,
                            s_deq, 24u, s_mme, {-1, -1, -1, -1}, f_buf);
        }
        pl_pw13.prepare();
        const auto st_pw13 = measure_plan_50mhz(rt, pl_pw13, cfg.warmup, cfg.iters, "pp_w13");

        // Overlapped Rolling-SRAM FP8 Ping-Pong W2 (deq2(p) || 2x MME on s_w2_pair[p&1]).
        const uint32_t np = (na + 1u) / 2u;
        DirectPlan pl_pw2(rt);
        pl_pw2.set_prof_tag("pp_w2");
        for (uint32_t p = 0; p < np; ++p) {
            const uint32_t buf = p & 1u;
            const int f_buf = (buf == 0u) ? 3 : 2;
            const int s_deq = int(p);
            const int s_mme = (p + 2u >= np) ? -1 : int(kELoc + p);
            const int w_deq = (p < 2u) ? -1 : int(kELoc + p - 2u);
            const uint32_t pair_m = (p * 2u + 1u < na) ? 2u : 1u;
            const uint32_t prev_m = (p >= 2u) ? 2u : 0u;
            DirectTpcTensor td[5] = {
                t3(b_w2_w.address(), DType::U8, kW2N, kInter / 2u, kELoc),
                t3(b_w2_s.address(), DType::U8, kW2N, kInter / 32u, kELoc),
                t2(b_w2_cc.address(), DType::U8, kW2N, kELoc),
                t1(b_exp_list.address(), DType::I32, kELoc),
                t3(s_w2_pair[buf], DType::U8, kW2N, kInter, 2u),
            };
            const uint32_t sd[2] = {p * 2u, 3u};
            pl_pw2.add_tpc_grid(k_deq2, td, sd, {20u * 3u * 2u, 1, 1, 1, 1}, 0, 24,
                                w_deq, prev_m * tm2.signal_count, s_deq,
                                0xa, {}, 0, {}, f_buf);
            pl_pw2.add_mme(tm2, b_x2.address(), s_w2_pair[buf],
                           b_y2.address() + 0ull, 0,
                           s_deq, 24u, s_mme, {-1, -1, -1, -1}, f_buf);
            if (pair_m == 2u) {
                pl_pw2.add_mme(tm2, b_x2.address(), s_w2_pair[buf] + kW2Fp8Bytes,
                               b_y2.address() + y2_sz, 0,
                               -1, 0u, s_mme, {-1, -1, -1, -1}, f_buf);
            }
        }
        pl_pw2.prepare();
        const auto st_pw2 = measure_plan_50mhz(rt, pl_pw2, cfg.warmup, cfg.iters, "pp_w2");

        const double hbm_tot = st_hw13.span_med_us + st_hw2.span_med_us;
        const double pp_tot  = st_pw13.span_med_us + st_pw2.span_med_us;
        const double hbm_gbps = (double(kPerExpFp8Bytes) * double(na) / 1e9) / (hbm_tot / 1e6);
        const double ratio = pp_tot / std::max(hbm_tot, 1e-6);
        std::printf("%5u %5u | %9.2f %9.2f %9.2f %8.1f | %9.2f %9.2f %9.2f %9.2f %8.2f | %6.3fx\n",
                    na, M,
                    st_hw13.span_med_us, st_hw2.span_med_us, hbm_tot, hbm_gbps,
                    st_pw13.span_med_us, st_pw2.span_med_us, pp_tot,
                    st_pw13.tpc_union_med_us + st_pw2.tpc_union_med_us,
                    st_pw13.mme_union_med_us + st_pw2.mme_union_med_us,
                    ratio);
        return {hbm_tot, pp_tot};
    };

    // Full 48-expert active sweep across m_cap = 8, 16, 32, 64, 128, 256.
    double hbm48_m8 = 0.0, pp48_m8 = 0.0;
    double hbm48_m16 = 0.0, pp48_m16 = 0.0;
    double hbm48_m32 = 0.0, pp48_m32 = 0.0;
    double hbm48_m64 = 0.0, pp48_m64 = 0.0;
    double hbm48_m128 = 0.0, pp48_m128 = 0.0;
    double hbm48_m256 = 0.0, pp48_m256 = 0.0;
    for (uint32_t M : {8u, 16u, 32u, 64u, 128u, 256u}) {
        const auto [ht, pt] = bench_hbm_and_pp(48u, M);
        if (M == 8u) { hbm48_m8 = ht; pp48_m8 = pt; }
        else if (M == 16u) { hbm48_m16 = ht; pp48_m16 = pt; }
        else if (M == 32u) { hbm48_m32 = ht; pp48_m32 = pt; }
        else if (M == 64u) { hbm48_m64 = ht; pp48_m64 = pt; }
        else if (M == 128u) { hbm48_m128 = ht; pp48_m128 = pt; }
        else if (M == 256u) { hbm48_m256 = ht; pp48_m256 = pt; }
    }
    // Lower active expert counts matching low/mid concurrency regimes.
    (void)bench_hbm_and_pp(8u, 8u);
    (void)bench_hbm_and_pp(16u, 8u);
    (void)bench_hbm_and_pp(24u, 16u);
    (void)bench_hbm_and_pp(32u, 32u);

    // Step 4b: Roofline Isolation — W13 48e k_splits sweep + deq->SRAM vs deq->HBM + wall-clock cross-check.
    std::printf("\n=== [A7] Roofline Isolation: W13 48e k_splits & dst={SRAM, HBM} + MME Tick Diag ===\n");
    for (uint32_t ks : {2u, 4u, 6u, 8u}) {
        DirectPlan pl(rt);
        pl.set_prof_tag("deq_ks");
        for (uint32_t k = 0; k < 48u; ++k) {
            const uint32_t buf = k & 1u;
            const int s_deq = (k + 1u == 48u) ? -1 : int(k);
            const int w_prev = (k == 0u) ? -1 : int(k - 1u);
            DirectTpcTensor td[5] = {
                t3(b_w13_w.address(), DType::U8, kW13N, kDim / 2u, kELoc),
                t3(b_w13_s.address(), DType::U8, kW13N, kDim / 32u, kELoc),
                t2(b_w13_cc.address(), DType::U8, kW13N, kELoc),
                t1(b_exp_list.address(), DType::I32, kELoc),
                t2(s_w13[buf], DType::U8, kW13N, kDim),
            };
            const uint32_t sd[3] = {0u, k, ks};
            pl.add_tpc_grid(k_deq, td, sd, {18u * ks, 1, 1, 1, 1}, 0, 24, w_prev, w_prev < 0 ? 0u : 24u, s_deq);
        }
        pl.prepare();
        const auto st = measure_plan_50mhz(rt, pl, 2, 6, "deq_ks");
        const double sram_gbps = (double(kW13Fp8Bytes) * 48.0 / 1e9) / (st.span_med_us / 1e6);
        const double hbm_gbps = (double(kW13Mxfp4NibBytes + kW13Mxfp4ScBytes) * 48.0 / 1e9) / (st.span_med_us / 1e6);
        std::printf("  W13 48e -> SRAM ks=%u (grid=%3u): span=%.2f us wall=%.2f us | HBM_rd=%.1f GB/s SRAM_wr=%.1f GB/s\n",
                    ks, 18u * ks, st.span_med_us, st.wall_med_us, hbm_gbps, sram_gbps);
    }
    {
        // Write 48e W13 directly into HBM (b_w13_fp8) to separate TPC-VPU/HBM-rd vs SRAM-wr ceiling.
        DirectPlan pl(rt);
        pl.set_prof_tag("deq_hbm_w13");
        for (uint32_t k = 0; k < 48u; ++k) {
            const int s_deq = (k + 1u == 48u) ? -1 : int(k);
            const int w_prev = (k == 0u) ? -1 : int(k - 1u);
            DirectTpcTensor td[5] = {
                t3(b_w13_w.address(), DType::U8, kW13N, kDim / 2u, kELoc),
                t3(b_w13_s.address(), DType::U8, kW13N, kDim / 32u, kELoc),
                t2(b_w13_cc.address(), DType::U8, kW13N, kELoc),
                t1(b_exp_list.address(), DType::I32, kELoc),
                t2(b_w13_fp8.address() + uint64_t(k) * kW13Fp8Bytes, DType::U8, kW13N, kDim),
            };
            const uint32_t sd[3] = {0u, k, 4u};
            pl.add_tpc_grid(k_deq, td, sd, {18u * 4u, 1, 1, 1, 1}, 0, 24, w_prev, w_prev < 0 ? 0u : 24u, s_deq);
        }
        pl.prepare();
        const auto st = measure_plan_50mhz(rt, pl, 2, 6, "deq_hbm_w13");
        const double tot_gbps = (double(kW13Mxfp4NibBytes + kW13Mxfp4ScBytes + kW13Fp8Bytes) * 48.0 / 1e9) / (st.span_med_us / 1e6);
        std::printf("  W13 48e -> HBM  ks=4 (grid= 72): span=%.2f us wall=%.2f us | HBM_rd+wr=%.1f GB/s\n",
                    st.span_med_us, st.wall_med_us, tot_gbps);
    }
    // Cross-check steady_clock wall time + MME event flags on 48e M=8, M=64, M=128, M=256 (W13 PP vs HBM).
    for (uint32_t M : {8u, 64u, 128u, 256u}) {
        const MmeTemplate tm13 = MmeTemplate::make_fp8_w2_4w1h(M, kDim, kW13N);
        const uint64_t y13_sz = uint64_t(M) * kW13N * 2ull;
        DirectPlan pl_h(rt), pl_p(rt);
        pl_h.set_prof_tag("chk_hbm");
        pl_p.set_prof_tag("chk_pp");
        for (uint32_t k = 0; k < 48u; ++k) {
            const uint32_t buf = k & 1u;
            const int f_buf = (buf == 0u) ? 3 : 2;
            const int s_m = (k + 2u >= 48u) ? -1 : int(k);
            const int w_m = (k < 2u) ? -1 : int(k - 2u);
            pl_h.add_mme(tm13, b_x13.address(), b_w13_fp8.address() + uint64_t(k) * kW13Fp8Bytes,
                         b_y13.address() + uint64_t(buf) * y13_sz, 0,
                         w_m, w_m < 0 ? 0u : tm13.signal_count, s_m, {-1, -1, -1, -1}, f_buf);
            const int s_deq = int(k);
            const int s_mme = (k + 2u >= 48u) ? -1 : int(kELoc + k);
            const int w_deq = (k < 2u) ? -1 : int(kELoc + k - 2u);
            DirectTpcTensor td[5] = {
                t3(b_w13_w.address(), DType::U8, kW13N, kDim / 2u, kELoc),
                t3(b_w13_s.address(), DType::U8, kW13N, kDim / 32u, kELoc),
                t2(b_w13_cc.address(), DType::U8, kW13N, kELoc),
                t1(b_exp_list.address(), DType::I32, kELoc),
                t2(s_w13[buf], DType::U8, kW13N, kDim),
            };
            const uint32_t sd[3] = {0u, k, 4u};
            pl_p.add_tpc_grid(k_deq, td, sd, {18u * 4u, 1, 1, 1, 1}, 0, 24,
                              w_deq, w_deq < 0 ? 0u : tm13.signal_count, s_deq,
                              0xa, {}, 0, {}, f_buf);
            pl_p.add_mme(tm13, b_x13.address(), s_w13[buf],
                         b_y13.address() + uint64_t(buf) * y13_sz, 0,
                         s_deq, 24u, s_mme, {-1, -1, -1, -1}, f_buf);
        }
        pl_h.prepare();
        pl_p.prepare();
        const auto sh = measure_plan_50mhz(rt, pl_h, 2, 6, "chk_hbm");
        const auto sp = measure_plan_50mhz(rt, pl_p, 2, 6, "chk_pp");
        std::printf("  [WALL-CHK] W13 48e M=%3u | HBM span=%.2f wall=%.2f mme_u=%.2f (ev=%zu/%zu) | PP span=%.2f wall=%.2f tpc_u=%.2f mme_u=%.2f (ev=%zu/%zu)\n",
                    M, sh.span_med_us, sh.wall_med_us, sh.mme_union_med_us, sh.mme_has_end_count, sh.mme_ev_count,
                    sp.span_med_us, sp.wall_med_us, sp.tpc_union_med_us, sp.mme_union_med_us, sp.mme_has_end_count, sp.mme_ev_count);
    }

    // Step 5: Verify FP8_152 HBM weight-read equals FP8_143 (same 1 B/weight).
    std::printf("\n=== [A5] Direct HBM FP8_152 vs FP8_143 Sanity (48e) ===\n");
    for (uint32_t M : {8u, 32u}) {
        GemmParams gp13{};
        gp13.M = M; gp13.K = kDim; gp13.N = kW13N;
        gp13.dtype_in = DType::F8_152; gp13.dtype_out = DType::BF16;
        gp13.trans_b = false; gp13.fp8_bias_a = 15u; gp13.fp8_bias_b = 15u;
        gp13.name = "probe_f8_152_w13";
        const MmeTemplate tm13 = MmeTemplate::synthesize(gp13);
        DirectPlan pl(rt);
        pl.set_prof_tag("hbm_152_w13");
        for (uint32_t k = 0; k < 48u; ++k) {
            const uint32_t buf = k & 1u;
            const int s_m = (k + 2u >= 48u) ? -1 : int(k);
            const int w_m = (k < 2u) ? -1 : int(k - 2u);
            pl.add_mme(tm13, b_x13.address(), b_w13_fp8.address() + uint64_t(k) * kW13Fp8Bytes,
                       b_y13.address() + uint64_t(buf) * uint64_t(M) * kW13N * 2ull, 0,
                       w_m, w_m < 0 ? 0u : tm13.signal_count, s_m, {-1, -1, -1, -1}, buf == 0u ? 3 : 2);
        }
        pl.prepare();
        const auto st = measure_plan_50mhz(rt, pl, cfg.warmup, cfg.iters, "hbm_152_w13");
        const double gbps = (double(kW13Fp8Bytes) * 48.0 / 1e9) / (st.span_med_us / 1e6);
        std::printf("  FP8_152 HBM W13 48e M=%u: %.2f us/L (%.1f GB/s)\n", M, st.span_med_us, gbps);
    }

    // Step 6: Uniform-routing C_breakeven summary & verdict.
    std::printf("\n=== [SUMMARY] 48e Pure Metrics & Uniform-Routing Breakeven ===\n");
    const double hbm48_bw = (double(kPerExpFp8Bytes) * 48.0 / 1e9) / (hbm48_m8 / 1e6);
    const double deq48_hbm_bw = (double(kPerExpMxfp4Bytes) * 48.0 / 1e9) / (deq48_tot_us / 1e6);
    const double deq48_sram_bw = (double(kPerExpFp8Bytes) * 48.0 / 1e9) / (deq48_tot_us / 1e6);
    std::printf("  [48e Pure Deq -> SRAM] W13=%.2f us | W2_1e=%.2f us | W2_2e=%.2f us | Tot=%.2f us/L (%.2f ms/40L) | HBM_rd=%.1f GB/s | SRAM_wr=%.1f GB/s\n",
                deq48_w13_us, deq48_w2_1e_us, deq48_w2_2e_us, deq48_tot_us,
                deq48_tot_us * double(kLayers) / 1e3, deq48_hbm_bw, deq48_sram_bw);
    std::printf("  [48e HBM FP8 M=8]      Tot=%.2f us/L (%.2f ms/40L) | HBM_rd=%.1f GB/s\n",
                hbm48_m8, hbm48_m8 * double(kLayers) / 1e3, hbm48_bw);
    std::printf("  [48e PP/HBM Ratio]     M=8:%.3fx | M=16:%.3fx | M=32:%.3fx | M=64:%.3fx | M=128:%.3fx | M=256:%.3fx\n",
                pp48_m8 / hbm48_m8, pp48_m16 / hbm48_m16, pp48_m32 / hbm48_m32,
                pp48_m64 / hbm48_m64, pp48_m128 / hbm48_m128, pp48_m256 / hbm48_m256);
    std::printf("  [48e Sequential Ratio] PureDeq/HBM_M8 = %.3fx\n", deq48_tot_us / hbm48_m8);
    std::printf("\n  Uniform Top-%u/%u routing (48 local experts/EP8 rank):\n", kTopK, kEGlob);
    for (int C : {1, 8, 16, 32, 64, 128, 256, 512}) {
        const double p_miss_k1 = std::pow(1.0 - double(kTopK) / double(kEGlob), double(C));
        const double e_act_k1 = double(kELoc) * (1.0 - p_miss_k1);
        const double m_avg_k1 = (double(C) * double(kTopK) / double(kEGlob)) / std::max(1e-9, 1.0 - p_miss_k1);
        const double p_miss_k6 = std::pow(1.0 - double(kTopK) / double(kEGlob), double(C) * 6.0);
        const double e_act_k6 = double(kELoc) * (1.0 - p_miss_k6);
        const double m_avg_k6 = (double(C) * 6.0 * double(kTopK) / double(kEGlob)) / std::max(1e-9, 1.0 - p_miss_k6);
        std::printf("    C=%3d | K=1: E[act]=%4.1f M_avg=%5.1f | K=6(DSpark): E[act]=%4.1f M_avg=%5.1f\n",
                    C, e_act_k1, m_avg_k1, e_act_k6, m_avg_k6);
    }

    const bool pp_wins_m8 = (pp48_m8 <= hbm48_m8 * 1.05);
    const bool pp_wins_m32 = (pp48_m32 <= hbm48_m32 * 1.05);
    const bool pp_wins_m128 = (pp48_m128 <= hbm48_m128 * 1.05);
    const bool pp_wins_m256 = (pp48_m256 <= hbm48_m256 * 1.05);
    const char* verdict = (pp_wins_m8 && pp_wins_m32) ? "GO"
                        : ((pp_wins_m32 || pp_wins_m128 || pp_wins_m256) ? "CONDITIONAL-GO" : "NO-GO");
    std::printf("\n[VERDICT:PROBE_A] %s (48e PP/HBM: M8=%.3fx, M16=%.3fx, M32=%.3fx, M64=%.3fx, M128=%.3fx, M256=%.3fx | max_dropped=%u)\n",
                verdict,
                pp48_m8 / hbm48_m8, pp48_m16 / hbm48_m16, pp48_m32 / hbm48_m32,
                pp48_m64 / hbm48_m64, pp48_m128 / hbm48_m128, pp48_m256 / hbm48_m256,
                rt.device_tick_dropped());
    std::printf("[PASS] test_w0_mxfp4_probe_a completed (dropped=0)\n");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    ProbeCfg cfg{};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--scal-cfg" && i + 1 < argc) cfg.scal_cfg = argv[++i];
        else if (a == "--tpc-obj-dir" && i + 1 < argc) cfg.tpc_obj_dir = argv[++i];
        else if (a == "--sram-code-pool-kb" && i + 1 < argc) cfg.sram_code_pool_kb = uint64_t(std::strtoull(argv[++i], nullptr, 10));
        else if (a == "--warmup" && i + 1 < argc) cfg.warmup = std::max(0, std::atoi(argv[++i]));
        else if (a == "--iters" && i + 1 < argc) cfg.iters = std::max(1, std::atoi(argv[++i]));
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }
    try {
        return run_probe(cfg);
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "[FAIL] probe_a exception: %s\n", exc.what());
        return 1;
    }
}
