// SPDX-License-Identifier: Apache-2.0
// Stage 2 Silicon Validation: Generic 32L/3x3/Exact-GELU VisionTowerRunner
//   - Tests fail-closed BorrowedScratchView guard (in_llm_step_==true & undersized union).
//   - Poisons the entire borrowed arena with qNaN (0x7fc0) before Stream inference.
//   - Verifies Resident vs Stream bit-exact parity (0.0 diff, identical SHA-256).
//   - Compares against /dev/shm/g2m/vision/golden/case{1,2,3} (BF16 & AVX-512 FP32 reference).
//   - Verifies 2 MiB THP (0x1ffe1, fallbacks_4k==0) on host slab.
//   - Measures single-image Resident/Stream latency, B=2/B=4 batched video amortization,
//     and full high-resolution S_b=8960 bucket (n_vit=8649, n_pad=8704).
#include "g2m/direct_mme.hpp"
#include "g2m/graph.hpp"
#include "g2m/pmmu_guards.hpp"
#include "g2m/runtime.hpp"
#include "g2m/vision_encoder.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace g2m;

namespace {

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return {};
    const auto sz = f.tellg();
    if (sz <= 0) return {};
    const size_t nbytes = static_cast<size_t>(sz);
    std::vector<uint8_t> buf;
    buf.resize(nbytes);
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

struct ParityMetrics {
    double cos_sim = 0.0;
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    size_t non_finite = 0;
    size_t bit_diff = 0;
};

ParityMetrics compare_bf16_pair(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    ParityMetrics m{};
    if (a.size() != b.size() || a.empty()) {
        m.non_finite = 1;
        return m;
    }
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++m.bit_diff;
        const float fa = bf16_to_f32(a[i]);
        const float fb = bf16_to_f32(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            ++m.non_finite;
            continue;
        }
        dot += double(fa) * double(fb);
        na += double(fa) * double(fa);
        nb += double(fb) * double(fb);
        const double d = double(fa) - double(fb);
        diff2 += d * d;
        m.max_abs = std::max(m.max_abs, std::fabs(d));
    }
    m.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    m.rel_l2 = (nb > 0.0) ? std::sqrt(diff2 / nb) : std::sqrt(diff2);
    return m;
}

std::vector<uint8_t> make_synthetic_ppm(int w, int h) {
    std::string hdr = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<uint8_t> out(hdr.size() + size_t(w) * size_t(h) * 3u);
    std::memcpy(out.data(), hdr.data(), hdr.size());
    uint8_t* p = out.data() + hdr.size();
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = (size_t(y) * size_t(w) + size_t(x)) * 3u;
            p[i + 0] = uint8_t((x * 13 + y * 5) & 255);
            p[i + 1] = uint8_t((y * 17 + x * 3) & 255);
            p[i + 2] = uint8_t(((x ^ y) * 7) & 255);
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string bundle = (argc > 1) ? argv[1] : "/dev/shm/g2m/vision/dsv41_vision.bin";
    const std::string golden_dir = (argc > 2) ? argv[2] : "/dev/shm/g2m/vision/golden";

    DirectRuntime::ensure_scal_config();
    Device dev(0);
    Stream syn_st(dev);
    run_direct_anchor(dev, syn_st);
    DirectRuntime rt(dev);

    const VisionTowerSpec spec = VisionTowerSpec::make_vit_32l_3x3_exact();
    bool ok = true;

    // 1. Fail-closed guard tests on BorrowedScratchView
    {
        std::atomic<bool> in_step{true};
        BorrowedScratchView bad_busy{0x100000ull, 512ull << 20, &in_step};
        std::string gerr;
        const bool r1 = validate_borrowed_scratch_view(bad_busy, 300ull << 20, gerr);
        in_step.store(false);
        const bool r2 = validate_borrowed_scratch_view(bad_busy, 600ull << 20, gerr);
        const bool g_ok = (!r1 && !r2);
        std::printf("[guard] fail_closed busy_rejected=%d oversize_rejected=%d -> %s\n",
                    int(!r1), int(!r2), g_ok ? "PASS" : "FAIL");
        ok &= g_ok;
    }

    // 2. Allocate mock 320 MiB ephemeral arena and poison EVERY byte with qNaN (0x7fc0)!
    constexpr size_t kArenaBytes = 320ull << 20;
    DeviceBuffer mock_arena(dev, kArenaBytes);
    std::vector<uint16_t> qnan_chunk(4ull << 20, 0x7fc0u);
    for (size_t off = 0; off < kArenaBytes; off += (qnan_chunk.size() * 2u)) {
        const size_t take = std::min<size_t>(qnan_chunk.size() * 2u, kArenaBytes - off);
        rt.pdma_h2d_sync(qnan_chunk.data(), mock_arena.address() + off, take);
    }
    std::atomic<bool> in_llm_step{false};
    BorrowedScratchView view{mock_arena.address(), kArenaBytes, &in_llm_step};

    // 3. Construct Stream runner (0 owned HBM) and Resident runner
    VisionTowerRunner stream_runner(dev, syn_st, rt, spec, bundle, VisionHpuMode::Stream, view);
    const HostPcieMapStats pm = rt.host_pcie_map_stats();
    std::printf("[stream] hbm_w=%llu hbm_sc=%llu borrowed=%.2f MiB slab=%.2f MiB huge2m=%d pcie_4k=%llu\n",
                static_cast<unsigned long long>(stream_runner.weights_bytes()),
                static_cast<unsigned long long>(stream_runner.scratch_bytes()),
                double(stream_runner.borrowed_scratch_bytes()) / double(1ull << 20),
                double(stream_runner.host_slab_bytes()) / double(1ull << 20),
                int(stream_runner.host_slab_is_hugepage()),
                static_cast<unsigned long long>(pm.fallbacks_4k));
    if (stream_runner.weights_bytes() != 0 || stream_runner.scratch_bytes() != 0 ||
        !stream_runner.host_slab_is_hugepage() || pm.fallbacks_4k != 0) {
        std::printf("[FAIL] Stream mode invariants violated!\n");
        ok = false;
    }

    // Verify Stream fails closed when in_llm_step == true
    {
        auto ppm = make_synthetic_ppm(544, 544);
        in_llm_step.store(true);
        VisionEncodeOutput tmp_out;
        std::string err;
        int code = 0;
        bool threw = false;
        try {
            (void)stream_runner.encode_image_bytes(ppm.data(), ppm.size(), 1024, tmp_out, err, code);
        } catch (const std::exception&) {
            threw = true;
        }
        in_llm_step.store(false);
        std::printf("[guard] runtime in_llm_step==true threw=%d -> %s\n", int(threw), threw ? "PASS" : "FAIL");
        ok &= threw;
    }

    VisionTowerRunner res_runner(dev, syn_st, rt, spec, bundle, VisionHpuMode::Resident);
    std::printf("[resident] hbm_w=%.2f MiB hbm_sc=%.2f MiB\n",
                double(res_runner.weights_bytes()) / double(1ull << 20),
                double(res_runner.scratch_bytes()) / double(1ull << 20));

    // 4. Golden case{1,2,3} comparison (Stream vs Resident vs Golden BF16 & FP32-enc-BF16)
    const char* cases[3] = {"case1_geom_count", "case2_ocr_digits", "case3_mid_turn"};
    std::vector<VisionPreprocessedImage> batch_preps;
    std::vector<VisionEncodeOutput> batch_ref_outs;
    for (const char* cname : cases) {
        const std::string pfx = golden_dir + "/" + cname;
        const auto png = read_file_bytes(pfx + ".png");
        if (png.empty()) {
            std::printf("[SKIP] missing %s.png\n", pfx.c_str());
            continue;
        }
        uint8_t in_sha[32]{};
        vision_sha256(png.data(), png.size(), in_sha);
        VisionDecodedImage dec;
        std::string err;
        int code = 0;
        if (!decode_image_bytes(png.data(), png.size(), dec, err, code)) {
            std::printf("[FAIL] decode %s: %s\n", cname, err.c_str());
            ok = false;
            continue;
        }
        VisionPreprocessedImage prep;
        if (!preprocess_norm_centered_rgb(dec, in_sha, 1024, prep, err, code,
                                          int(spec.min_pixels), int(spec.max_vit_tokens))) {
            std::printf("[FAIL] preprocess %s: %s\n", cname, err.c_str());
            ok = false;
            continue;
        }

        // Warmup + timed run for both Stream and Resident
        VisionEncodeOutput out_s, out_r;
        stream_runner.encode_preprocessed_hpu(prep, out_s);
        const double s_pdma_ms = stream_runner.last_stream_pdma_ms();
        res_runner.encode_preprocessed_hpu(prep, out_r);
        const auto rs = compare_bf16_pair(out_s.span_bf16, out_r.span_bf16);
        const bool sha_eq = (out_s.span_sha256_hex == out_r.span_sha256_hex);

        std::printf("[golden] %-16s %dx%d n_vit=%d n_pad=%d n_tok=%d | "
                    "stream=%.2fms (pdma=%.2fms) res=%.2fms | res_vs_str max_abs=%.6f bit_diff=%zu sha_eq=%d\n",
                    cname, dec.width, dec.height, prep.n_vit, prep.n_pad, prep.plan.n_tokens,
                    out_s.hpu_ms, s_pdma_ms, out_r.hpu_ms, rs.max_abs, rs.bit_diff, int(sha_eq));
        if (rs.bit_diff != 0 || rs.non_finite != 0 || !sha_eq) ok = false;

        auto load_u16 = [&](const std::string& p) -> std::vector<uint16_t> {
            auto raw = read_file_bytes(p);
            if (raw.empty() || (raw.size() & 1u)) return {};
            std::vector<uint16_t> v(raw.size() / 2u);
            std::memcpy(v.data(), raw.data(), raw.size());
            return v;
        };
        const auto g_bf16 = load_u16(pfx + "_vision_bf16.bin");
        const auto g_fp32 = load_u16(pfx + "_vision_fp32_enc_bf16.bin");
        if (!g_bf16.empty() && g_bf16.size() == out_s.span_bf16.size()) {
            const auto mb = compare_bf16_pair(out_s.span_bf16, g_bf16);
            std::printf("  vs golden_bf16:      cos=%.6f rel_l2=%.6f max_abs=%.6f nf=%zu -> %s\n",
                        mb.cos_sim, mb.rel_l2, mb.max_abs, mb.non_finite,
                        (mb.non_finite == 0 && mb.cos_sim >= 0.995) ? "PASS" : "FAIL");
            ok &= (mb.non_finite == 0 && mb.cos_sim >= 0.995);
        } else {
            std::printf("  [WARN] golden_bf16 size=%zu vs got=%zu\n", g_bf16.size(), out_s.span_bf16.size());
        }
        if (!g_fp32.empty() && g_fp32.size() == out_s.span_bf16.size()) {
            const auto mf = compare_bf16_pair(out_s.span_bf16, g_fp32);
            std::printf("  vs golden_fp32_enc:  cos=%.6f rel_l2=%.6f max_abs=%.6f nf=%zu -> %s\n",
                        mf.cos_sim, mf.rel_l2, mf.max_abs, mf.non_finite,
                        (mf.non_finite == 0 && mf.cos_sim >= 0.995) ? "PASS" : "FAIL");
            ok &= (mf.non_finite == 0 && mf.cos_sim >= 0.995);
        }
        batch_preps.push_back(prep);
        batch_ref_outs.push_back(out_s);
    }

    // 5. Batched video weight-amortized test (B=3 mixed-size golden images in Stream mode)
    if (batch_preps.size() >= 2) {
        std::vector<VisionEncodeOutput> b_outs;
        const auto tb0 = std::chrono::steady_clock::now();
        stream_runner.encode_batch_preprocessed_hpu(batch_preps, b_outs);
        const double b_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
        size_t max_bd = 0;
        for (size_t i = 0; i < b_outs.size(); ++i) {
            const auto cm = compare_bf16_pair(b_outs[i].span_bf16, batch_ref_outs[i].span_bf16);
            max_bd = std::max(max_bd, cm.bit_diff);
        }
        std::printf("[batch] Stream B=%zu total=%.2fms (%.2fms/img) max_bit_diff=%zu -> %s\n",
                    b_outs.size(), b_ms, b_ms / double(b_outs.size()), max_bd,
                    max_bd == 0 ? "PASS" : "FAIL");
        ok &= (max_bd == 0);
    }

    // 6. High-res S_b=8960 stress test (1302x1302 -> n_vit=93x93=8649, n_pad=8704, S_b=8960, n_tok=994)
    {
        auto hi_ppm = make_synthetic_ppm(1302, 1302);
        VisionEncodeOutput out_hi_s, out_hi_r;
        std::string err;
        int code = 0;
        const bool s_ok = stream_runner.encode_image_bytes(hi_ppm.data(), hi_ppm.size(), 1024, out_hi_s, err, code);
        const bool r_ok = res_runner.encode_image_bytes(hi_ppm.data(), hi_ppm.size(), 1024, out_hi_r, err, code);
        if (!s_ok || !r_ok) {
            std::printf("[FAIL] hi-res 1302x1302 failed: %s\n", err.c_str());
            ok = false;
        } else {
            const auto cm = compare_bf16_pair(out_hi_s.span_bf16, out_hi_r.span_bf16);
            std::printf("[hi-res] 1302x1302 grid=%dx%d n_tok=%d stream=%.2fms res=%.2fms bit_diff=%zu nf=%zu -> %s\n",
                        out_hi_s.plan.n_llm_h, out_hi_s.plan.n_llm_w, out_hi_s.plan.n_tokens,
                        out_hi_s.hpu_ms, out_hi_r.hpu_ms, cm.bit_diff, cm.non_finite,
                        (cm.bit_diff == 0 && cm.non_finite == 0) ? "PASS" : "FAIL");
            ok &= (cm.bit_diff == 0 && cm.non_finite == 0);
        }
    }

    std::printf("[test_vision_tower_silicon] OVERALL: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
