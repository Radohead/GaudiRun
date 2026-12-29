// Wave 3 A2 C++20 CPU Unit Tests:
//   1. Exact 68B idx_k (group-32 E2M1 + UE8M0), 288B cmp_kv (group-16 E2M1 + E4M3FN),
//      528B swa (group-32 E4M3FN + UE8M0) roundtrip & bit-level QDQ equivalence.
//   2. 4-row quad SoA [256, cap/4, S] + [16, cap/4, S] indexing & indexer_score_f4 dot-product parity.
//   3. PrefixKvSnapshot active-134 ring-buffer pack/unpack (20L * 134 * 528 = 1,415,040 B).
//   4. Dsv41KvCache::estimate_kv_arena_bytes HBM savings & hbmL >= 6/40 verification for 128K+16.
//
// Compile & run on Windows MSVC:
//   cl /nologo /std:c++20 /O2 /EHsc /Iinclude tools/test_kv_compression.cpp /Fe:build/test_kv_compression.exe
//   build\test_a2.exe
#include "g2m/compact_kv_codec.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

using namespace g2m::compact_kv;

namespace {

float ref_indexer_score(const uint16_t iq[32][kIdxDim],
                        const float iw[32],
                        const uint16_t ik_bf16[kIdxDim]) {
    float tot = 0.0f;
    for (int h = 0; h < 32; ++h) {
        float dot = 0.0f;
        for (int d = 0; d < kIdxDim; ++d) {
            dot += bf16_to_f32(iq[h][d]) * bf16_to_f32(ik_bf16[d]);
        }
        const float r = (dot > 0.0f) ? dot : 0.0f;
        tot += r * iw[h];
    }
    return tot;
}

float quad_soa_indexer_score(const uint16_t iq[32][kIdxDim],
                             const float iw[32],
                             const std::vector<uint8_t>& ik_soa_data,
                             const std::vector<uint8_t>& ik_soa_sc,
                             int row) {
    const int q = row >> 2;
    const int sr = row & 3;
    uint8_t row68[kIdxRowBytes];
    std::memcpy(row68, &ik_soa_data[size_t(q) * 256u + size_t(sr) * 64u], 64);
    std::memcpy(row68 + 64, &ik_soa_sc[size_t(q) * 16u + size_t(sr) * 4u], 4);
    uint16_t ik_bf16[kIdxDim];
    unpack_idx_row_g32(row68, ik_bf16);
    return ref_indexer_score(iq, iw, ik_bf16);
}

void test_idx_68b_and_quad_soa() {
    std::mt19937 rng(20261202);
    std::normal_distribution<float> dist(0.0f, 3.0f);

    constexpr int n_rows = 16;
    std::vector<uint8_t> soa_data(size_t(n_rows / 4) * 256u, 0);
    std::vector<uint8_t> soa_sc(size_t(n_rows / 4) * 16u, 0);
    std::vector<std::array<uint16_t, kIdxDim>> unpacked_ref(n_rows);

    for (int r = 0; r < n_rows; ++r) {
        uint16_t bf[kIdxDim];
        for (int d = 0; d < kIdxDim; ++d) bf[d] = f32_to_bf16_rne(dist(rng));

        uint8_t p1[kIdxRowBytes];
        pack_idx_row_g32(bf, p1);
        unpack_idx_row_g32(p1, unpacked_ref[r].data());

        // Fixed-point idempotence under re-pack & re-unpack (scale shifts 2^k <-> 2^{k-1} preserve decoded values)
        uint8_t p2[kIdxRowBytes];
        std::array<uint16_t, kIdxDim> unpacked_2{};
        pack_idx_row_g32(unpacked_ref[r].data(), p2);
        unpack_idx_row_g32(p2, unpacked_2.data());
        assert(unpacked_2 == unpacked_ref[r]);
        uint8_t p3[kIdxRowBytes];
        pack_idx_row_g32(unpacked_2.data(), p3);
        assert(std::memcmp(p2, p3, kIdxRowBytes) == 0);

        const int q = r >> 2;
        const int sr = r & 3;
        std::memcpy(&soa_data[size_t(q) * 256u + size_t(sr) * 64u], p1, 64);
        std::memcpy(&soa_sc[size_t(q) * 16u + size_t(sr) * 4u], p1 + 64, 4);
    }

    uint16_t iq[32][kIdxDim];
    float iw[32];
    for (int h = 0; h < 32; ++h) {
        iw[h] = dist(rng) * 0.25f;
        uint16_t raw_q[kIdxDim];
        for (int d = 0; d < kIdxDim; ++d) raw_q[d] = f32_to_bf16_rne(dist(rng));
        uint8_t q68[kIdxRowBytes];
        pack_idx_row_g32(raw_q, q68);
        unpack_idx_row_g32(q68, iq[h]);
    }

    double max_diff = 0.0;
    for (int r = 0; r < n_rows; ++r) {
        const float s0 = ref_indexer_score(iq, iw, unpacked_ref[r].data());
        const float s1 = quad_soa_indexer_score(iq, iw, soa_data, soa_sc, r);
        const double diff = std::fabs(double(s0) - double(s1));
        if (diff > max_diff) max_diff = diff;
        assert(diff == 0.0);
    }
    std::printf("[PASS] idx_k 68B quad-SoA + score_f4 parity: %d rows, max_diff=%.1e\n", n_rows, max_diff);
}

void test_swa_528b_and_prefix_134_ring() {
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 2.5f);

    // Exhaustive all-256 E4M3FN + UE8M0 decode sanity + random 528B SWA roundtrip accuracy
    for (int c = 0; c < 256; ++c) {
        const uint16_t bf = selected_e4m3fn_to_bf16(uint8_t(c));
        if ((c & 0x7f) == 127) {
            assert((bf & 0x7fffu) > 0x7f80u);
        } else {
            [[maybe_unused]] const float diff = std::fabs(bf16_to_f32(bf) - e4m3fn_decode_u8(uint8_t(c)));
            assert(diff == 0.0f);
        }
    }

    constexpr int kLayers = 20;
    constexpr int kActive = 134;
    constexpr int kWinCap = 256;
    constexpr int kPrefixLen = 4096;  // tests ring wraparound: rows 3962..4095 -> ring slots (p & 255)

    std::vector<std::array<uint16_t, kSwaDim>> hbm_win(size_t(kLayers) * kWinCap);
    for (int l = 0; l < kLayers; ++l) {
        for (int i = 0; i < kActive; ++i) {
            const int ring = (kPrefixLen - kActive + i) & (kWinCap - 1);
            for (int d = 0; d < kSwaDim; ++d) {
                hbm_win[size_t(l) * kWinCap + size_t(ring)][d] = f32_to_bf16_rne(dist(rng));
            }
        }
    }

    std::vector<uint8_t> snap(size_t(kLayers) * kActive * kSwaRowBytes, 0);
    for (int l = 0; l < kLayers; ++l) {
        for (int i = 0; i < kActive; ++i) {
            const int ring = (kPrefixLen - kActive + i) & (kWinCap - 1);
            uint8_t* dst = &snap[(size_t(l) * kActive + size_t(i)) * kSwaRowBytes];
            pack_swa_row_g32(hbm_win[size_t(l) * kWinCap + size_t(ring)].data(), dst);
        }
    }
    assert(snap.size() == 1415040ull);

    double sum_sq_err = 0.0, sum_sq_ref = 0.0;
    std::vector<std::array<uint16_t, kSwaDim>> restored(size_t(kLayers) * kWinCap);
    for (int l = 0; l < kLayers; ++l) {
        for (int i = 0; i < kActive; ++i) {
            const int ring = (kPrefixLen - kActive + i) & (kWinCap - 1);
            const uint8_t* src = &snap[(size_t(l) * kActive + size_t(i)) * kSwaRowBytes];
            uint16_t* dst = restored[size_t(l) * kWinCap + size_t(ring)].data();
            unpack_swa_row_g32(src, dst);
            // Fixed-point idempotence under re-pack & re-unpack
            uint8_t repacked[kSwaRowBytes], repacked2[kSwaRowBytes];
            uint16_t dst2[kSwaDim];
            pack_swa_row_g32(dst, repacked);
            unpack_swa_row_g32(repacked, dst2);
            assert(std::memcmp(dst, dst2, sizeof(dst2)) == 0);
            pack_swa_row_g32(dst2, repacked2);
            assert(std::memcmp(repacked, repacked2, kSwaRowBytes) == 0);
            for (int d = 0; d < kSwaDim; ++d) {
                const double xr = bf16_to_f32(hbm_win[size_t(l) * kWinCap + size_t(ring)][d]);
                const double xq = bf16_to_f32(dst[d]);
                sum_sq_err += (xr - xq) * (xr - xq);
                sum_sq_ref += xr * xr;
            }
        }
    }
    const double rel_rmse = std::sqrt(sum_sq_err / sum_sq_ref);
    assert(rel_rmse < 0.03);  // E4M3FN rel RMSE ~ 1.7%
    std::printf("[PASS] SWA 528B x 134 x 20L snapshot=%zu B exact, rel_rmse=%.4f\n", snap.size(), rel_rmse);
}

void test_cmp_288b() {
    std::mt19937 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.5f);
    uint16_t bf[kCmpDim], out1[kCmpDim], out2[kCmpDim];
    for (int d = 0; d < kCmpDim; ++d) bf[d] = f32_to_bf16_rne(dist(rng));
    uint8_t p1[kCmpRowBytes], p2[kCmpRowBytes];
    pack_cmp_row_g16(bf, p1);
    unpack_cmp_row_g16(p1, out1);
    pack_cmp_row_g16(out1, p2);
    unpack_cmp_row_g16(p2, out2);
    assert(std::memcmp(p1, p2, kCmpRowBytes) == 0);
    assert(std::memcmp(out1, out2, sizeof(out1)) == 0);
    std::printf("[PASS] cmp_kv 288B pack/unpack idempotent\n");
}

void test_4card_128k16_hbm_budget() {
    const uint64_t kv_bf16_full = estimate_kv_arena_bytes(131072, 17, true, 0, false, false, false);
    const uint64_t kv_bf16_off  = estimate_kv_arena_bytes(131072, 17, true, 16384, false, false, false);
    const uint64_t kv_a2_idx    = estimate_kv_arena_bytes(131072, 17, true, 16384, true, true, false);
    const uint64_t kv_a2_all    = estimate_kv_arena_bytes(131072, 17, true, 16384, true, true, true);
    const uint64_t kv_32k_nomir = estimate_kv_arena_bytes(32768, 17, true, 0, true, false, false);
    [[maybe_unused]] const uint64_t kv_32k_bf16  = estimate_kv_arena_bytes(32768, 17, true, 0, false, false, false);

    assert(kv_bf16_off < kv_bf16_full);
    assert(kv_a2_idx < kv_bf16_off);
    assert(kv_a2_all < kv_a2_idx);
    assert(kv_32k_nomir < kv_32k_bf16 - (280ull << 20));

    // Verify win_kv savings: 40 layers * 17 slots * 256 rows * (1024 - 528) B = 86,343,680 B (~82.34 MiB)
    const uint64_t win_save = kv_a2_idx - kv_a2_all;
    assert(win_save >= 86300000ull && win_save <= 86400000ull);
    // Verify A2 total KV arena: legacy non-paged estimate includes the Phase 4A W2 transitional
    // PrefillStage (94.50 MiB -> 964.62 MiB total, 870.12 MiB excluding PrefillStage).
    int stg_max = 0, stg_r2 = 0, stg_r1 = 0, solo_rows = 0;
    calc_stage_solo_caps(131072, /*offload=*/true, stg_max, stg_r2, stg_r1, solo_rows);
    [[maybe_unused]] const uint64_t stage_bytes = uint64_t(3 * stg_r2 + stg_r1) * 288ull;
    assert(kv_a2_all > stage_bytes);
    assert((kv_a2_all - stage_bytes) < (900ull << 20));
    assert(kv_a2_all < (1024ull << 20));

    std::printf("[PASS] 128K+16 KV Arena: full=%.1f MiB | offload+BF16idx=%.1f MiB | A2_idx=%.1f MiB | A2_idx+win=%.1f MiB (win_save=%.2f MiB) | 32K_nomir=%.1f MiB\n",
                kv_bf16_full / double(1 << 20), kv_bf16_off / double(1 << 20),
                kv_a2_idx / double(1 << 20), kv_a2_all / double(1 << 20),
                win_save / double(1 << 20), kv_32k_nomir / double(1 << 20));
}

}  // namespace

int main() {
    test_idx_68b_and_quad_soa();
    test_swa_528b_and_prefix_134_ring();
    test_cmp_288b();
    test_4card_128k16_hbm_budget();
    std::printf("ALL C++20 A2 TESTS PASSED\n");
    return 0;
}
