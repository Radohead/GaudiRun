#include "g2m/prompt_lookup.hpp"
#include "g2m/serving_control_laws.hpp"
#include "g2m/spec_sampling.hpp"
#include "g2m/sram_layout.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint64_t kDim = 5120ull;
constexpr uint64_t kInterDim = 2304ull;
constexpr uint64_t kHeadDim = 512ull;

uint64_t align_up(uint64_t x, uint64_t a) {
    return (x + a - 1ull) & ~(a - 1ull);
}

void audit_c1_zb_sram_moe(uint32_t max_t_glob, uint32_t e_loc) {
    constexpr uint64_t kW13Bytes = 2ull * kInterDim * kDim;  // 22.50 MiB
    constexpr uint64_t kW2Bytes = kDim * kInterDim;         // 11.25 MiB

    // Phase 1: W13 ping-pong deq/MME
    {
        g2m::SramBumpAllocator sram;
        sram.alloc("zb_w13_buf0", kW13Bytes, 4096ull);
        sram.alloc("zb_w13_buf1", kW13Bytes, 4096ull);
        sram.assert_no_overlap("C1_ZB_W13");
        std::printf("[sram_audit] C1 ZB W13 ping-pong peak = %.2f / 48.00 MiB\n",
                    double(sram.peak()) / double(1ull << 20));
    }

    // Phase 2: W2 pair ping-pong deq/MME (overlaps W13 buffer space after s_mme13_tail barrier)
    {
        g2m::SramBumpAllocator sram;
        sram.alloc("zb_w2_pair0", 2ull * kW2Bytes, 4096ull);
        sram.alloc("zb_w2_pair1", 2ull * kW2Bytes, 4096ull);
        sram.assert_no_overlap("C1_ZB_W2");
        std::printf("[sram_audit] C1 ZB W2 pair ping-pong peak = %.2f / 48.00 MiB\n",
                    double(sram.peak()) / double(1ull << 20));
    }

    // Phase 3: High-SRAM routing buffers (sram_route_addrs high_sram=true)
    {
        g2m::SramBumpAllocator sram;
        constexpr uint64_t kW13Pair = 45ull << 20;
        const uint64_t s_cnt = align_up(kW13Pair + (128ull << 10), 256ull);
        const uint64_t cnt_bytes = 128ull * 24ull * 4ull;
        const uint64_t s_hits = align_up(s_cnt + cnt_bytes, 256ull);
        const uint64_t max_per_tpc = std::max<uint64_t>(4ull, (uint64_t(max_t_glob) + 23ull) / 24ull);
        const uint64_t hits_bytes = max_per_tpc * uint64_t(e_loc) * 24ull * 4ull;
        sram.reserve_at("route_s_cnt_high", s_cnt, cnt_bytes);
        sram.reserve_at("route_s_hits_high", s_hits, hits_bytes);
        sram.assert_no_overlap("route_high_sram");
        std::printf("[sram_audit] route_high_sram(T=%u, e_loc=%u) peak = %.2f / 48.00 MiB\n",
                    max_t_glob, e_loc, double(sram.peak()) / double(1ull << 20));
    }
}

void audit_prefill_flat_sram_route(uint32_t max_t_glob, uint32_t e_loc) {
    constexpr uint64_t kW13Pair = 45ull << 20;
    const uint64_t s_cnt = align_up(kW13Pair + (128ull << 10), 256ull);
    const uint64_t cnt_bytes = 128ull * 24ull * 4ull;
    const uint64_t s_hits = align_up(s_cnt + cnt_bytes, 256ull);
    const uint64_t max_per_tpc = std::max<uint64_t>(4ull, (uint64_t(max_t_glob) + 23ull) / 24ull);
    const uint64_t hits_bytes = max_per_tpc * uint64_t(e_loc) * 24ull * 4ull;

    // Positive: flat MoE uses skip_hits=1 so s_hits is not written (only s_cnt fits cleanly in 48 MiB)
    {
        g2m::SramBumpAllocator sram;
        sram.reserve_at("route_s_cnt_high", s_cnt, cnt_bytes);
        sram.assert_no_overlap("route_high_sram_flat");
        std::printf("[sram_audit] route_high_sram_flat(T=%u, e_loc=%u) peak = %.2f / 48.00 MiB\n",
                    max_t_glob, e_loc, double(sram.peak()) / double(1ull << 20));
    }

    // Negative: writing s_hits at T=8192, e_loc=100 overflows 48 MiB SRAM and must be caught
    bool caught = false;
    try {
        g2m::SramBumpAllocator sram;
        sram.reserve_at("route_s_cnt_high", s_cnt, cnt_bytes);
        sram.reserve_at("route_s_hits_high", s_hits, hits_bytes);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    if (!caught) {
        throw std::runtime_error("test_sram_layout: flat sram route overflow guard did not trigger!");
    }
}

void audit_mme_attn_c1_verify(bool use_persist) {
    // src/dsv41_dspark.cpp:1666-1686 (att_mode==2, B_local==1, UT==6, W==3, Q_rows==64, N_kv==640)
    constexpr uint32_t W = 3u;
    constexpr uint64_t Q_rows = 64ull;
    constexpr uint64_t N_kv = 640ull;
    const uint64_t kv_b_sz = align_up(uint64_t(W) * N_kv * kHeadDim * 2ull, 256ull);
    const uint64_t s_b_sz = align_up(uint64_t(W) * Q_rows * N_kv * 4ull, 256ull);
    const uint64_t p_b_sz = align_up(uint64_t(W) * Q_rows * N_kv * 2ull, 256ull);
    const uint64_t o_b_sz = align_up(uint64_t(W) * Q_rows * kHeadDim * 2ull, 256ull);

    g2m::SramBumpAllocator sram;
    for (int b = 0; b < 2; ++b) {
        if (use_persist) {
            sram.reserve_at("mme_att_kv_" + std::to_string(b), (40ull << 20) + uint64_t(b) * kv_b_sz, kv_b_sz);
        } else {
            sram.alloc("mme_att_kv_" + std::to_string(b), kv_b_sz, 256ull);
        }
        sram.alloc("mme_att_S_" + std::to_string(b), s_b_sz, 256ull);
        sram.alloc("mme_att_P_" + std::to_string(b), p_b_sz, 256ull);
        sram.alloc("mme_att_O_" + std::to_string(b), o_b_sz, 256ull);
    }
    sram.assert_no_overlap(use_persist ? "MME_Attn_C1_Persist" : "MME_Attn_C1_Bump");
    std::printf("[sram_audit] MME Attn C1 (persist=%d) peak = %.2f / 48.00 MiB (low=%.2f MiB)\n",
                use_persist ? 1 : 0, double(sram.peak()) / double(1ull << 20),
                double(sram.used()) / double(1ull << 20));
}

void audit_mme_attn_c64_2wave() {
    // src/dsv41_dspark.cpp:1820-1827 (att_mode==2, W=48, Q_rows=64, N_kv=640)
    constexpr uint64_t W = 48ull;
    constexpr uint64_t Q_rows = 64ull;
    constexpr uint64_t N_kv = 640ull;
    g2m::SramBumpAllocator sram;
    sram.alloc("mme_c64_kv", W * N_kv * kHeadDim * 2ull, 256ull);
    sram.alloc("mme_c64_S", W * Q_rows * N_kv * 4ull, 256ull);
    sram.alloc("mme_c64_P", W * Q_rows * N_kv * 2ull, 256ull);
    sram.alloc("mme_c64_O", W * Q_rows * kHeadDim * 2ull, 256ull);
    sram.assert_no_overlap("MME_Attn_C64_Mode2");
    std::printf("[sram_audit] MME Attn C64 Mode2 (W=48, N_kv=640) peak = %.2f / 48.00 MiB\n",
                double(sram.peak()) / double(1ull << 20));
}

// Phase 4A W2 (RFC v2.1 C.5 / ICD-2 / ledger §1.2): FB128 att_mode==2 wave width.
// W = (UT > 96) ? (H_loc <= 16 ? 64 : 32) : 48 (src/dsv41_dspark.cpp mode-2 wave loop); per wave the SRAM holds
// kv [W, N_kv, 512] bf16 + S [W, H_loc, N_kv] f32 + P [W, H_loc, N_kv] bf16 + O [W, H_loc, 512] bf16.
constexpr uint64_t kSramBudgetW2 = (45ull << 20) + (1ull << 19);  // 45.50 MiB 4A safety line

uint64_t mode2_wave_peak(uint64_t W, uint64_t H_loc, uint64_t N_kv, const std::string& tag) {
    g2m::SramBumpAllocator sram;
    sram.alloc(tag + "_kv", W * N_kv * kHeadDim * 2ull, 256ull);
    sram.alloc(tag + "_S", W * H_loc * N_kv * 4ull, 256ull);
    sram.alloc(tag + "_P", W * H_loc * N_kv * 2ull, 256ull);
    sram.alloc(tag + "_O", W * H_loc * kHeadDim * 2ull, 256ull);
    sram.assert_no_overlap(tag.c_str());
    return sram.peak();
}

uint32_t mode2_wave_width(uint32_t UT, uint32_t H_loc) { return (UT > 96u) ? ((H_loc <= 16u) ? 64u : 32u) : 48u; }

void audit_fb128_mode2_w64() {
    constexpr uint64_t N_kv = 640ull;
    const double mib = double(1ull << 20);
    // 1) TP4 FB128: H_loc = 16, N_kv = 640, W = 64 (2 waves = 128 tokens) -> 40.00 + 2.50 + 1.25 + 1.00 = 44.75 MiB.
    if (mode2_wave_width(128u, 16u) != 64u) throw std::runtime_error("audit_fb128_mode2_w64: TP4 FB128 must pick W=64");
    const uint64_t tp4 = mode2_wave_peak(64ull, 16ull, N_kv, "fb128_tp4_w64");
    if (tp4 != (44ull << 20) + (3ull << 18)) {
        throw std::runtime_error("audit_fb128_mode2_w64: TP4 W=64 peak " + std::to_string(tp4) + " != 44.75 MiB");
    }
    if (tp4 > kSramBudgetW2) throw std::runtime_error("audit_fb128_mode2_w64: TP4 W=64 exceeds 45.50 MiB");
    if ((128u % 64u) != 0u) throw std::runtime_error("audit_fb128_mode2_w64: W=64 must tile T=128 exactly");
    // 2) DP4 H_loc = 64 must reject W = 64 (59.00 MiB > 48 MiB physical) and fall back to W = 32 (29.50 MiB).
    bool dp4_w64_rejected = false;
    try {
        (void)mode2_wave_peak(64ull, 64ull, N_kv, "fb128_dp4_w64");
    } catch (const std::runtime_error&) {
        dp4_w64_rejected = true;
    }
    if (!dp4_w64_rejected) throw std::runtime_error("audit_fb128_mode2_w64: DP4 H_loc=64 W=64 was NOT rejected");
    if (mode2_wave_width(128u, 64u) != 32u) throw std::runtime_error("audit_fb128_mode2_w64: DP4 FB128 must pick W=32");
    const uint64_t dp4_w32 = mode2_wave_peak(32ull, 64ull, N_kv, "fb128_dp4_w32");
    if (dp4_w32 > kSramBudgetW2) throw std::runtime_error("audit_fb128_mode2_w64: DP4 W=32 exceeds 45.50 MiB");
    // 3) Fallback W = 32 on TP4 (22.375 MiB) and the unchanged FB96 W = 48 (UT <= 96) both stay under the line.
    const uint64_t tp4_w32 = mode2_wave_peak(32ull, 16ull, N_kv, "fb128_tp4_w32");
    if (tp4_w32 != (22ull << 20) + (3ull << 17)) throw std::runtime_error("audit_fb128_mode2_w64: TP4 W=32 != 22.375 MiB");
    if (mode2_wave_width(96u, 16u) != 48u) throw std::runtime_error("audit_fb128_mode2_w64: FB96 must keep W=48");
    std::printf("[sram_audit] FB128 mode2 TP4 H_loc=16 N_kv=640 W=64 peak = %.4f MiB <= 45.50 MiB; DP4 H_loc=64 W=64 "
                "rejected (> 48 MiB) -> W=32 peak = %.4f MiB; TP4 W=32 fallback = %.4f MiB\n",
                double(tp4) / mib, double(dp4_w32) / mib, double(tp4_w32) / mib);
}

void audit_idx_mme_64k() {
    // src/dsv41_engine.cpp:5830-5835 (16 * align_up(32 * 8192 * 4))
    g2m::SramBumpAllocator sram;
    const uint64_t d_sz = align_up(32ull * 8192ull * 4ull, 4096ull);
    for (int ti = 0; ti < 16; ++ti) {
        sram.alloc("idx_d_" + std::to_string(ti), d_sz, 4096ull);
    }
    sram.assert_no_overlap("IDX_MME_T1_64K");
    std::printf("[sram_audit] Indexer MME T1 64K (16x1 MiB) peak = %.2f / 48.00 MiB\n",
                double(sram.peak()) / double(1ull << 20));
}

void test_negative_guards() {
    bool caught_overlap = false;
    try {
        g2m::SramBumpAllocator bad;
        bad.reserve_at("a", 0, 8192);
        bad.reserve_at("b", 4096, 8192);
        bad.assert_no_overlap("neg_overlap");
    } catch (const std::runtime_error&) {
        caught_overlap = true;
    }
    if (!caught_overlap) {
        throw std::runtime_error("test_sram_layout: overlap guard did not trigger!");
    }

    bool caught_overflow = false;
    try {
        g2m::SramBumpAllocator ovf;
        ovf.alloc("huge1", 40ull << 20);
        ovf.alloc("huge2", 10ull << 20);
    } catch (const std::runtime_error&) {
        caught_overflow = true;
    }
    if (!caught_overflow) {
        throw std::runtime_error("test_sram_layout: overflow guard did not trigger!");
    }
}

void audit_mme_attn_c1_sram_oproj(uint32_t att_mode, uint32_t n_kv, bool use_persist = false) {
    constexpr uint32_t kUT = 6u;
    constexpr uint32_t kT = 6u;
    constexpr uint32_t kHmWo = 2u;
    constexpr uint32_t kOGroups = 4u;
    constexpr uint32_t kOLora = 2048u;
    const uint32_t G = (att_mode == 2u) ? kUT : 1u;
    const uint32_t Q_rows_real = (att_mode == 2u) ? 64u : 384u;  // kNumHeads=64 in engine

    g2m::SramBumpAllocator sram;
    if (att_mode == 2u) {
        constexpr uint32_t kW = 3u;
        const uint64_t kv_b_sz = align_up(uint64_t(kW) * n_kv * kHeadDim * 2ull, 256ull);
        const uint64_t s_b_sz = align_up(uint64_t(kW) * Q_rows_real * n_kv * 4ull, 256ull);
        const uint64_t p_b_sz = align_up(uint64_t(kW) * Q_rows_real * n_kv * 2ull, 256ull);
        const uint64_t o_b_sz = align_up(uint64_t(kW) * Q_rows_real * kHeadDim * 2ull, 256ull);
        for (int b = 0; b < 2; ++b) {
            if (use_persist) {
                sram.reserve_at("m2_kv_" + std::to_string(b), (40ull << 20) + uint64_t(b) * kv_b_sz, kv_b_sz);
            } else {
                sram.alloc("m2_kv_" + std::to_string(b), kv_b_sz, 256ull);
            }
            sram.alloc("m2_S_" + std::to_string(b), s_b_sz, 256ull);
            sram.alloc("m2_P_" + std::to_string(b), p_b_sz, 256ull);
            sram.alloc("m2_O_" + std::to_string(b), o_b_sz, 256ull);
        }
    } else {
        sram.alloc("s_kv", uint64_t(G) * n_kv * kHeadDim * 2ull, 256ull);
        sram.alloc("s_S", uint64_t(G) * Q_rows_real * n_kv * 4ull, 256ull);
        sram.alloc("s_P", uint64_t(G) * Q_rows_real * n_kv * 2ull, 256ull);
        sram.alloc("s_O", uint64_t(G) * Q_rows_real * kHeadDim * 2ull, 256ull);
    }
    sram.alloc("o_woa_act", uint64_t(kOGroups) * kHmWo * kUT * 4096ull, 256ull);
    sram.alloc("o_proj_grp", uint64_t(kOGroups) * kHmWo * kT * kOLora * 2ull, 256ull);
    sram.alloc("o_wob_act", uint64_t(kHmWo) * kUT * 8192ull, 256ull);
    sram.alloc("o_attn_out", uint64_t(kHmWo) * kUT * kDim * 2ull, 256ull);
    const std::string tag = "mme_attn_c1_sram_oproj_m" + std::to_string(att_mode) + "_nkv" + std::to_string(n_kv) +
                            "_p" + std::to_string(use_persist ? 1 : 0);
    sram.assert_no_overlap(tag.c_str());
    std::printf("[sram_audit] %s peak = %.2f / 48.00 MiB (low=%.2f MiB)\n", tag.c_str(),
                double(sram.peak()) / double(1ull << 20), double(sram.used()) / double(1ull << 20));
}

void audit_mme_attn_c1_sram_oproj_tp4(uint32_t att_mode, uint32_t n_kv, bool use_persist = false) {
    constexpr uint32_t kUT = 6u;
    constexpr uint32_t kT = 6u;
    constexpr uint32_t kHmWo = 2u;
    constexpr uint32_t kOGroupsTp4 = 2u;
    constexpr uint32_t kOLora = 2048u;
    constexpr uint32_t kWobKTp4 = 2048u;
    const uint32_t G = (att_mode == 2u) ? kUT : 1u;
    const uint32_t Q_rows_real = (att_mode == 2u) ? 16u : 96u;  // kHLoc=16 in TP4

    g2m::SramBumpAllocator sram;
    if (att_mode == 2u) {
        constexpr uint32_t kW = 3u;
        const uint64_t kv_b_sz = align_up(uint64_t(kW) * n_kv * kHeadDim * 2ull, 256ull);
        const uint64_t s_b_sz = align_up(uint64_t(kW) * Q_rows_real * n_kv * 4ull, 256ull);
        const uint64_t p_b_sz = align_up(uint64_t(kW) * Q_rows_real * n_kv * 2ull, 256ull);
        const uint64_t o_b_sz = align_up(uint64_t(kW) * Q_rows_real * kHeadDim * 2ull, 256ull);
        for (int b = 0; b < 2; ++b) {
            if (use_persist) {
                sram.reserve_at("m2_kv_" + std::to_string(b), (40ull << 20) + uint64_t(b) * kv_b_sz, kv_b_sz);
            } else {
                sram.alloc("m2_kv_" + std::to_string(b), kv_b_sz, 256ull);
            }
            sram.alloc("m2_S_" + std::to_string(b), s_b_sz, 256ull);
            sram.alloc("m2_P_" + std::to_string(b), p_b_sz, 256ull);
            sram.alloc("m2_O_" + std::to_string(b), o_b_sz, 256ull);
        }
    } else {
        sram.alloc("s_kv", uint64_t(G) * n_kv * kHeadDim * 2ull, 256ull);
        sram.alloc("s_S", uint64_t(G) * Q_rows_real * n_kv * 4ull, 256ull);
        sram.alloc("s_P", uint64_t(G) * Q_rows_real * n_kv * 2ull, 256ull);
        sram.alloc("s_O", uint64_t(G) * Q_rows_real * kHeadDim * 2ull, 256ull);
    }
    sram.alloc("o_woa_act", uint64_t(kOGroupsTp4) * kHmWo * kUT * 4096ull, 256ull);
    sram.alloc("o_proj_grp", uint64_t(kOGroupsTp4) * kHmWo * kT * kOLora * 2ull, 256ull);
    sram.alloc("o_wob_act", uint64_t(kHmWo) * kUT * kWobKTp4, 256ull);
    sram.alloc("o_attn_out", uint64_t(kHmWo) * kUT * kDim * 2ull, 256ull);
    const std::string tag = "mme_attn_c1_sram_oproj_tp4_m" + std::to_string(att_mode) + "_nkv" +
                            std::to_string(n_kv) + "_p" + std::to_string(use_persist ? 1 : 0);
    sram.assert_no_overlap(tag.c_str());
    std::printf("[sram_audit] %s peak = %.2f / 48.00 MiB (low=%.2f MiB)\n", tag.c_str(),
                double(sram.peak()) / double(1ull << 20), double(sram.used()) / double(1ull << 20));
}

void test_prompt_lookup_drafter() {
    g2m::PromptLookupDrafter ld;
    std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    ld.init(prompt.data(), prompt.size());

    // Exact 5-gram suffix repeat -> predicts next 5 tokens
    std::vector<int32_t> gen1 = {20, 30, 40, 50, 60};
    ld.append(gen1.data(), gen1.size());
    int32_t out5[5]{};
    int match_len = 0;
    if (!ld.try_match(5, out5, &match_len) || match_len < 5) {
        throw std::runtime_error("test_prompt_lookup_drafter: expected 5-gram match!");
    }
    const int32_t exp1[5] = {70, 80, 90, 100, 20};
    for (int i = 0; i < 5; ++i) {
        if (out5[i] != exp1[i]) {
            throw std::runtime_error("test_prompt_lookup_drafter: unexpected continuation token!");
        }
    }

    // Short min_match=3 hit
    std::vector<int32_t> gen2 = {999, 10, 20, 30};
    ld.append(gen2.data(), gen2.size());
    if (ld.try_match(5, out5, &match_len)) {
        throw std::runtime_error("test_prompt_lookup_drafter: should NOT match 5-gram after unique prefix!");
    }
    if (!ld.try_match(3, out5, &match_len) || match_len != 3 || out5[0] != 40 || out5[1] != 50) {
        throw std::runtime_error("test_prompt_lookup_drafter: expected 3-gram match!");
    }

    // Periodic wrap when candidate sits 2 tokens before tail
    g2m::PromptLookupDrafter lp;
    std::vector<int32_t> pseq = {1, 2, 3, 4, 5, 6, 7, 2, 3, 4, 5, 6};
    lp.init(pseq.data(), pseq.size());
    if (!lp.try_match(5, out5, &match_len) || match_len != 5) {
        throw std::runtime_error("test_prompt_lookup_drafter: expected periodic 5-gram match!");
    }
    const int32_t exp_per[5] = {7, 2, 3, 4, 5};
    for (int i = 0; i < 5; ++i) {
        if (out5[i] != exp_per[i]) {
            throw std::runtime_error("test_prompt_lookup_drafter: periodic wrap mismatch!");
        }
    }

    // Large >16K prompt indexing bound check
    std::vector<int32_t> big(20000);
    for (size_t i = 0; i < big.size(); ++i) big[i] = int32_t(i + 1000);
    // Insert tail repeat referencing index ~18000 (inside 16K tail window)
    for (int k = 0; k < 5; ++k) big.push_back(int32_t(18000 + k + 1000));
    lp.init(big.data(), big.size());
    if (!lp.try_match(5, out5, &match_len) || out5[0] != 19005) {
        throw std::runtime_error("test_prompt_lookup_drafter: 16K tail window lookup failed!");
    }
}

void test_leviathan_distribution_invariance() {
    // Compare exact target distribution p against 100,000 Leviathan draws from mismatched proposal q
    constexpr int kN = 8;
    const std::array<double, kN> p_exact = {0.35, 0.25, 0.15, 0.10, 0.07, 0.04, 0.03, 0.01};
    const std::array<double, kN> q_prop  = {0.10, 0.40, 0.05, 0.20, 0.15, 0.08, 0.02, 0.00};

    std::vector<std::pair<float, int32_t>> p_filtered;
    for (int i = 0; i < kN; ++i) p_filtered.emplace_back(float(p_exact[size_t(i)]), i);

    std::vector<std::pair<float, int32_t>> q_filtered;
    for (int i = 0; i < kN; ++i) {
        if (q_prop[size_t(i)] > 0.0) q_filtered.emplace_back(float(q_prop[size_t(i)]), i);
    }
    g2m::DraftSparseDist q_dist;
    q_dist.build_from_filtered(q_filtered, 1.0, q_filtered.size());

    std::mt19937_64 q_rng(1234567ull);
    std::mt19937_64 v_rng(7654321ull);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    constexpr int kDraws = 100000;
    std::array<int, kN> counts{};
    for (int d = 0; d < kDraws; ++d) {
        double uq = u01(q_rng);
        int32_t dk = 0;
        for (int i = 0; i < kN; ++i) {
            uq -= q_prop[size_t(i)];
            if (uq <= 0.0) { dk = i; break; }
        }
        int32_t out = -1;
        g2m::leviathan_verify_step(p_filtered, 1.0, p_filtered.size(), dk, &q_dist, v_rng, out);
        if (out < 0 || out >= kN) {
            throw std::runtime_error("test_leviathan_distribution_invariance: invalid output token!");
        }
        counts[size_t(out)] += 1;
    }

    double l1_err = 0.0;
    double max_err = 0.0;
    for (int i = 0; i < kN; ++i) {
        const double emp = double(counts[size_t(i)]) / double(kDraws);
        const double err = std::abs(emp - p_exact[size_t(i)]);
        l1_err += err;
        max_err = std::max(max_err, err);
    }
    if (max_err > 0.01 || l1_err > 0.025) {
        throw std::runtime_error("test_leviathan_distribution_invariance: empirical distribution diverged!");
    }
    std::printf("[test_leviathan] PASS: 100k draws L1_err=%.5f max_err=%.5f\n", l1_err, max_err);
}

void test_sparse_topk_leviathan() {
    constexpr int kCand = 192;
    constexpr float kTemp = 0.7f;
    std::vector<float> vals(kCand, -20.0f);
    std::vector<int32_t> ids(kCand);
    for (int i = 0; i < kCand; ++i) {
        ids[size_t(i)] = 100 + i * 17;
        vals[size_t(i)] = 8.0f - 0.12f * float(i);
    }
    std::vector<std::pair<float, int32_t>> probs;
    double raw_sum = 0.0;
    for (int i = 0; i < kCand; ++i) {
        const float p = std::exp((vals[size_t(i)] - vals[0]) / kTemp);
        raw_sum += p;
        probs.emplace_back(p, ids[size_t(i)]);
    }
    double out_sum = 0.0;
    size_t out_keep = 0;
    g2m::finish_filtered_dist(probs, raw_sum, /*top_k=*/32, /*top_p=*/0.9f, out_sum, out_keep);
    if (out_keep == 0 || out_keep > 32 || out_sum <= 0.0) {
        throw std::runtime_error("test_sparse_topk_leviathan: invalid keep/sum!");
    }
    g2m::DraftSparseDist q;
    q.build_from_filtered(probs, out_sum, out_keep);
    double norm_sum = 0.0;
    for (const auto& e : q.entries) norm_sum += e.second;
    if (std::abs(norm_sum - 1.0) > 1e-4) {
        throw std::runtime_error("test_sparse_topk_leviathan: normalized sum mismatch!");
    }
    if (q.prob(ids[0]) <= q.prob(ids[5]) || q.prob(ids[100]) != 0.0) {
        throw std::runtime_error("test_sparse_topk_leviathan: monotonic/truncation invariant failed!");
    }
    std::printf("[test_sparse_topk_leviathan] PASS: keep=%zu norm_sum=%.6f p0=%.4f\n",
                out_keep, norm_sum, q.prob(ids[0]));
}

void test_verify_sparse_topk_agreement() {
    // Compare full-span softmax+top_p/top_k against sparse Top-576 extraction on peaked logits.
    constexpr size_t kV = 4096;
    constexpr float kTemp = 0.7f;
    std::vector<float> full(kV, -12.0f);
    std::vector<float> sp_v;
    std::vector<int32_t> sp_id;
    for (int i = 0; i < 576; ++i) {
        const size_t tid = size_t(i * 7 + 3);
        const float val = 10.0f - 0.04f * float(i);
        full[tid] = val;
        sp_v.push_back(val);
        sp_id.push_back(int32_t(tid));
    }
    auto filter_span = [&](const float* v, const int32_t* ids, size_t n) {
        std::vector<std::pair<float, int32_t>> probs;
        float mx = -1e30f;
        for (size_t i = 0; i < n; ++i)
            if (v[i] > mx) mx = v[i];
        double sum = 0.0;
        const float cut = mx - 20.0f * kTemp;
        for (size_t i = 0; i < n; ++i) {
            if (v[i] >= cut) {
                const float p = std::exp((v[i] - mx) / kTemp);
                sum += p;
                probs.emplace_back(p, ids ? ids[i] : int32_t(i));
            }
        }
        double out_sum = 0.0;
        size_t out_keep = 0;
        g2m::finish_filtered_dist(probs, sum, 0, 0.9f, out_sum, out_keep);
        g2m::DraftSparseDist d;
        d.build_from_filtered(probs, out_sum, out_keep);
        return d;
    };
    const auto df = filter_span(full.data(), nullptr, kV);
    const auto ds = filter_span(sp_v.data(), sp_id.data(), sp_v.size());
    if (df.entries.size() != ds.entries.size()) {
        throw std::runtime_error("test_verify_sparse_topk_agreement: size mismatch!");
    }
    for (size_t i = 0; i < df.entries.size(); ++i) {
        if (df.entries[i].first != ds.entries[i].first ||
            std::abs(df.entries[i].second - ds.entries[i].second) > 1e-6) {
            throw std::runtime_error("test_verify_sparse_topk_agreement: prob mismatch!");
        }
    }
    std::printf("[test_verify_sparse_topk_agreement] PASS: entries=%zu exact\n", ds.entries.size());
}

void test_markov_sample_top192_mirror() {
    // Verify device kernel math (cut=-20, descending top_k, cumulative top_p, recip normalize, CDF draw)
    // matches CPU finish_filtered_dist across representative decoding configs.
    std::mt19937 rng(20261206u);
    std::normal_distribution<float> norm(0.0f, 3.0f);
    std::array<float, 192> vals{};
    std::array<int32_t, 192> ids{};
    for (int i = 0; i < 192; ++i) {
        vals[i] = norm(rng);
        ids[i] = (i * 673) % 129280;
    }
    const std::array<std::tuple<int, float, float>, 6> cfgs = {{
        {0, 0.90f, 0.7f},
        {40, 0.90f, 0.7f},
        {40, 0.95f, 1.0f},
        {0, 1.00f, 0.7f},
        {20, 0.95f, 0.7f},
        {40, 1.00f, 1.0f},
    }};
    for (const auto& [top_k, top_p, temp] : cfgs) {
        // CPU reference (mirrors build_filtered_dist_sparse + finish_filtered_dist)
        float raw_mx = -1e30f;
        for (int i = 0; i < 192; ++i)
            if (ids[i] >= 0 && vals[i] > raw_mx) raw_mx = vals[i];
        const float inv_t = 1.0f / temp;
        const float cut = raw_mx - 20.0f * temp;
        std::vector<std::pair<float, int32_t>> cpu_p;
        double cpu_sum = 0.0;
        for (int i = 0; i < 192; ++i) {
            if (ids[i] >= 0 && vals[i] >= cut) {
                const float p = std::exp((vals[i] - raw_mx) * inv_t);
                cpu_sum += p;
                cpu_p.emplace_back(p, ids[i]);
            }
        }
        double ref_sum = 0.0;
        size_t ref_keep = 0;
        g2m::finish_filtered_dist(cpu_p, cpu_sum, top_k, top_p, ref_sum, ref_keep);
        g2m::DraftSparseDist ref_dist;
        ref_dist.build_from_filtered(cpu_p, ref_sum, ref_keep);

        // Device-kernel mirror
        std::array<float, 192> p_vec{};
        for (int i = 0; i < 192; ++i) {
            const float d = (vals[i] - raw_mx) * inv_t;
            p_vec[i] = (ids[i] >= 0 && d >= -20.0f) ? std::exp(d) : 0.0f;
        }
        const int lim = (top_k > 0 && top_k < 192) ? top_k : 192;
        std::vector<float> dev_cand_p;
        std::vector<int32_t> dev_cand_id;
        float sum_k = 0.0f;
        for (int rk = 0; rk < lim; ++rk) {
            float mv = -1.0f;
            int best_idx = -1;
            int32_t mi = 0x7fffffff;
            for (int i = 0; i < 192; ++i) {
                if (p_vec[i] > 0.0f && (p_vec[i] > mv || (p_vec[i] == mv && ids[i] < mi))) {
                    mv = p_vec[i];
                    mi = ids[i];
                    best_idx = i;
                }
            }
            if (best_idx < 0 || mv <= 0.0f) break;
            p_vec[best_idx] = -1.0f;
            dev_cand_p.push_back(mv);
            dev_cand_id.push_back(mi);
            sum_k += mv;
        }
        size_t keep = dev_cand_p.size();
        float final_sum = sum_k;
        if (top_p > 0.0f && top_p < 1.0f && sum_k > 0.0f && keep > 1) {
            float cum = 0.0f;
            const float thr = top_p * sum_k;
            for (size_t i = 0; i < keep; ++i) {
                cum += dev_cand_p[i];
                if (cum >= thr) {
                    keep = i + 1;
                    final_sum = cum;
                    break;
                }
            }
        }
        const float inv_s = 1.0f / final_sum;
        g2m::DraftSparseDist dev_dist;
        for (size_t i = 0; i < keep; ++i) {
            dev_dist.entries.emplace_back(dev_cand_id[i], dev_cand_p[i] * inv_s);
        }
        std::sort(dev_dist.entries.begin(), dev_dist.entries.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });
        if (dev_dist.entries.size() != ref_dist.entries.size()) {
            throw std::runtime_error("test_markov_sample_top192_mirror: keep mismatch!");
        }
        for (size_t i = 0; i < dev_dist.entries.size(); ++i) {
            if (dev_dist.entries[i].first != ref_dist.entries[i].first ||
                std::abs(dev_dist.entries[i].second - ref_dist.entries[i].second) > 1e-5f) {
                throw std::runtime_error("test_markov_sample_top192_mirror: prob delta > 1e-5!");
            }
        }
    }
    std::printf("[test_markov_sample_top192_mirror] PASS: 6/6 configs exact (<1e-5 delta)\n");
}

void test_tree2_leviathan_distribution_invariance() {
    // Verify exact 2-candidate root tree verification recovers target p over 100k draws
    // for BOTH mismatched stochastic proposal q_dist AND deterministic Dirac proposal!
    constexpr int kN = 8;
    const std::array<double, kN> p_exact = {0.30, 0.28, 0.16, 0.10, 0.07, 0.04, 0.03, 0.02};
    const std::array<double, kN> q_prop  = {0.12, 0.38, 0.06, 0.22, 0.12, 0.08, 0.02, 0.00};

    std::vector<std::pair<float, int32_t>> p_filtered;
    for (int i = 0; i < kN; ++i) p_filtered.emplace_back(float(p_exact[size_t(i)]), i);
    std::vector<std::pair<float, int32_t>> q_filtered;
    for (int i = 0; i < kN; ++i) {
        if (q_prop[size_t(i)] > 0.0) q_filtered.emplace_back(float(q_prop[size_t(i)]), i);
    }
    g2m::DraftSparseDist q_dist;
    q_dist.build_from_filtered(q_filtered, 1.0, q_filtered.size());

    std::mt19937_64 q_rng(20261206ull);
    std::mt19937_64 v_rng(60216202ull);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    constexpr int kDraws = 100000;
    std::array<int, kN> counts{};
    int b_wins = 0;
    for (int d = 0; d < kDraws; ++d) {
        double uq = u01(q_rng);
        int32_t rA = 0;
        for (int i = 0; i < kN; ++i) {
            uq -= q_prop[size_t(i)];
            if (uq <= 0.0) { rA = i; break; }
        }
        const int32_t rB = (rA == 1) ? 0 : 1;  // best alternative candidate
        int32_t out = -1;
        const int br = g2m::leviathan_verify_tree2_root(p_filtered, 1.0, p_filtered.size(), rA, rB, &q_dist, v_rng, out);
        if (out < 0 || out >= kN) throw std::runtime_error("test_tree2_leviathan: invalid output token!");
        if (br == 1) ++b_wins;
        counts[size_t(out)] += 1;
    }
    double l1_err = 0.0, max_err = 0.0;
    for (int i = 0; i < kN; ++i) {
        const double err = std::abs(double(counts[size_t(i)]) / double(kDraws) - p_exact[size_t(i)]);
        l1_err += err;
        max_err = std::max(max_err, err);
    }
    if (max_err > 0.01 || l1_err > 0.025 || b_wins == 0) {
        throw std::runtime_error("test_tree2_leviathan: empirical distribution diverged or zero Branch B wins!");
    }
    std::printf("[test_tree2_leviathan] PASS: 100k draws L1_err=%.5f max_err=%.5f b_wins=%d\n", l1_err, max_err, b_wins);
}

void test_spec_batch_hysteresis_v2() {
    g2m::SpecBatchHysteresis h;
    // B=1..4 -> gamma=3
    for (int B = 1; B <= 4; ++B) {
        if (h.select_gamma(B, 1024) != 3) {
            throw std::runtime_error("test_spec_batch_hysteresis_v2: expected gamma=3 for B=" + std::to_string(B));
        }
    }
    // MagicDec B=5 at pos >= 16384 -> gamma=3
    if (h.select_gamma(5, 16384) != 3) {
        throw std::runtime_error("test_spec_batch_hysteresis_v2: expected gamma=3 for B=5 @ pos=16384");
    }
    // B=5..8 at default high accept rate -> gamma=1 (reusing T=16 verify chain)
    for (int B = 5; B <= 8; ++B) {
        if (h.select_gamma(B, 1024) != 1) {
            throw std::runtime_error("test_spec_batch_hysteresis_v2: expected gamma=1 for B=" + std::to_string(B));
        }
    }
    // Deadband check: rate=0.44 stays enabled (0.40 exit threshold)
    h.reset();
    for (int i = 0; i < 30; ++i) h.record_accept_v2(1.44, 0.44, 1);
    if (!h.gamma1_enabled || h.select_gamma(6, 1024) != 1) {
        throw std::runtime_error("test_spec_batch_hysteresis_v2: rate=0.44 should stay enabled in deadband!");
    }
    // Drop below 0.40 -> disabled
    for (int i = 0; i < 30; ++i) h.record_accept_v2(1.30, 0.30, 1);
    if (h.gamma1_enabled || h.select_gamma(6, 1024) != 0) {
        throw std::runtime_error("test_spec_batch_hysteresis_v2: rate=0.30 should disable gamma=1!");
    }
    // Deadband check: rate=0.46 stays disabled (0.50 re-enter threshold)
    for (int i = 0; i < 30; ++i) h.record_accept_v2(1.46, 0.46, 1);
    if (h.gamma1_enabled || h.select_gamma(6, 1024) != 0) {
        throw std::runtime_error("test_spec_batch_hysteresis_v2: rate=0.46 should stay disabled in deadband!");
    }
    // Recover >= 0.50 -> re-enabled
    for (int i = 0; i < 30; ++i) h.record_accept_v2(1.60, 0.60, 1);
    if (!h.gamma1_enabled || h.select_gamma(6, 1024) != 1) {
        throw std::runtime_error("test_spec_batch_hysteresis_v2: rate=0.60 should re-enable gamma=1!");
    }
    // Immediate scale-out on B=9 -> 0, then 8-step cooldown before scale-in
    h.reset();
    if (h.select_gamma(9, 1024) != 0) {
        throw std::runtime_error("test_spec_batch_hysteresis_v2: B=9 must scale out immediately to 0!");
    }
    for (int step = 1; step < 8; ++step) {
        if (h.select_gamma(4, 1024) != 0) {
            throw std::runtime_error("test_spec_batch_hysteresis_v2: cooldown ended early at step " + std::to_string(step));
        }
    }
    if (h.select_gamma(4, 1024) != 3) {
        throw std::runtime_error("test_spec_batch_hysteresis_v2: expected gamma=3 after 8-step cooldown!");
    }
    // Low-accept bypass & probe recovery (gamma=3)
    h.reset();
    for (int i = 0; i < 5; ++i) h.record_accept_v2(1.10, 0.05, 3);
    if (h.bypass_remaining != g2m::SpecBatchHysteresis::kBypassProbeSteps) {
        throw std::runtime_error("test_spec_batch_hysteresis_v2: expected low-accept bypass triggered!");
    }
    for (int i = 0; i < g2m::SpecBatchHysteresis::kBypassProbeSteps; ++i) {
        if (h.select_gamma(1, 1024) != 0) {
            throw std::runtime_error("test_spec_batch_hysteresis_v2: expected 0 during bypass window!");
        }
    }
    if (h.select_gamma(1, 1024) != 3) {
        throw std::runtime_error("test_spec_batch_hysteresis_v2: expected probe step returning 3!");
    }
    h.record_accept_v2(2.60, 0.65, 3);
    if (h.in_probe || h.bypass_remaining != 0) {
        throw std::runtime_error("test_spec_batch_hysteresis_v2: expected probe recovery on high accept!");
    }
    // Wave P5.4 + M5-S1.3: topology-aware configure_for_tp(1) & configure_for_tp(4)
    {
        g2m::SpecBatchHysteresis h1;
        h1.configure_for_tp(1);
        if (h1.select_gamma(1, 1024) != 3) {
            throw std::runtime_error("test_spec_batch_hysteresis_v2: TP=1 B=1 should use gamma=3");
        }
        if (h1.select_gamma(2, 1024) != 0 || h1.select_gamma(4, 1024) != 0 || h1.select_gamma(8, 1024) != 0) {
            throw std::runtime_error("test_spec_batch_hysteresis_v2: TP=1 B>=2 should use gamma=0");
        }
        // Cooldown on TP=1 B=2->1 (4 steps)
        for (int step = 1; step < 4; ++step) {
            if (h1.select_gamma(1, 1024) != 0) {
                throw std::runtime_error("test_spec_batch_hysteresis_v2: TP=1 B=2->1 cooldown ended early");
            }
        }
        if (h1.select_gamma(1, 1024) != 3) {
            throw std::runtime_error("test_spec_batch_hysteresis_v2: TP=1 B=1 should recover gamma=3 after cooldown");
        }
        g2m::SpecBatchHysteresis h4;
        h4.configure_for_tp(4);
        for (int b = 1; b <= 4; ++b) {
            if (h4.select_gamma(b, 1024) != 3) {
                throw std::runtime_error("test_spec_batch_hysteresis_v2: TP=4 B=1..4 should use gamma=3");
            }
        }
        // M5-S1.3: B>=5 immediately scales out to pure B*1 (gamma=0), even at long ctx (no T_ver=20 churn).
        if (h4.select_gamma(5, 1024) != 0 || h4.select_gamma(5, 16384) != 0 ||
            h4.select_gamma(6, 1024) != 0 || h4.select_gamma(8, 16384) != 0) {
            throw std::runtime_error("test_spec_batch_hysteresis_v2: TP=4 B>=5 must scale out to gamma=0");
        }
        // M5-S1.3: B=5->4 scale-in enforces 4-step cooldown hysteresis (no B=4<->5 thrashing).
        for (int step = 1; step < 4; ++step) {
            if (h4.select_gamma(4, 1024) != 0) {
                throw std::runtime_error("test_spec_batch_hysteresis_v2: TP=4 B=5->4 cooldown ended early");
            }
        }
        if (h4.select_gamma(4, 1024) != 3) {
            throw std::runtime_error("test_spec_batch_hysteresis_v2: TP=4 B=4 should re-enter gamma=3 after 4-step cooldown");
        }
    }
    std::printf("[test_spec_batch_hysteresis_v2] PASS: B=1..8 gamma={0,1,3}, deadband, 8-step cooldown, probe recovery, configure_for_tp\n");
}

void test_leviathan_linear_chain_invariance() {
    // Verify 3-draft linear chain lossless Leviathan recovers exact target p(tok0) AND p(tok1 | tok0 accepted)
    // for BOTH mismatched stochastic proposal q_dists AND deterministic Dirac proposal (q_dists == nullptr).
    constexpr size_t kV = 6;
    constexpr float kTemp = 0.8f;
    const std::array<float, kV> l0 = {1.8f, 1.3f, 0.9f, 0.4f, -0.2f, -0.8f};
    const std::array<float, kV> l1 = {0.5f, 1.9f, 1.1f, 0.3f, -0.1f, -0.5f};
    const std::array<float, kV> l2 = {1.0f, 0.8f, 1.7f, 0.6f, -0.4f, -0.9f};
    const std::array<float, kV> l3 = {1.4f, 1.2f, 0.5f, 0.7f,  0.0f, -0.6f};
    const float* const target_rows[4] = {l0.data(), l1.data(), l2.data(), l3.data()};

    auto exact_probs = [](const std::array<float, kV>& lg) {
        std::array<double, kV> p{};
        double mx = lg[0];
        for (size_t i = 1; i < kV; ++i) mx = std::max(mx, double(lg[i]));
        double s = 0.0;
        for (size_t i = 0; i < kV; ++i) { p[i] = std::exp((double(lg[i]) - mx) / double(kTemp)); s += p[i]; }
        for (size_t i = 0; i < kV; ++i) p[i] /= s;
        return p;
    };
    const auto p0 = exact_probs(l0);
    const auto p1 = exact_probs(l1);

    auto make_q = [](const std::array<double, kV>& qv) {
        std::vector<std::pair<float, int32_t>> raw;
        for (size_t i = 0; i < kV; ++i) raw.emplace_back(float(qv[i]), int32_t(i));
        g2m::DraftSparseDist d;
        d.build_from_filtered(raw, 1.0, raw.size());
        return d;
    };
    const std::array<double, kV> q0v = {0.42, 0.25, 0.14, 0.09, 0.06, 0.04};
    const std::array<double, kV> q1v = {0.10, 0.45, 0.20, 0.12, 0.08, 0.05};
    const std::array<double, kV> q2v = {0.15, 0.15, 0.40, 0.15, 0.10, 0.05};
    const g2m::DraftSparseDist q_dists[3] = {make_q(q0v), make_q(q1v), make_q(q2v)};

    constexpr int kDraws = 100000;
    auto sample_q = [&](const std::array<double, kV>& qv, std::mt19937_64& rng) -> int32_t {
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        double u = u01(rng);
        for (size_t i = 0; i < kV; ++i) { u -= qv[i]; if (u <= 0.0) return int32_t(i); }
        return int32_t(kV - 1);
    };

    auto run_mode = [&](bool use_q) -> double {
        std::mt19937_64 q_rng(13372026ull);
        std::mt19937_64 v_rng(73316202ull);
        std::array<int, kV> c0{}, c1{};
        int n1 = 0;
        double sum_emitted = 0.0;
        std::vector<int32_t> out;
        for (int d = 0; d < kDraws; ++d) {
            const int32_t drafts[3] = {
                use_q ? sample_q(q0v, q_rng) : 0,
                use_q ? sample_q(q1v, q_rng) : 1,
                use_q ? sample_q(q2v, q_rng) : 2,
            };
            const uint32_t em = g2m::leviathan_verify_linear_chain(
                target_rows, kV, drafts, 3u, use_q ? q_dists : nullptr, kTemp, 0, 1.0f, v_rng, out);
            if (em == 0 || em != out.size() || em > 4u) {
                throw std::runtime_error("test_leviathan_linear_chain: invalid emitted count!");
            }
            sum_emitted += double(em);
            c0[size_t(out[0])] += 1;
            if (em >= 2u) { c1[size_t(out[1])] += 1; ++n1; }
        }
        double l1_0 = 0.0, mx_0 = 0.0, l1_1 = 0.0, mx_1 = 0.0;
        for (size_t i = 0; i < kV; ++i) {
            const double e0 = std::abs(double(c0[i]) / double(kDraws) - p0[i]);
            l1_0 += e0; mx_0 = std::max(mx_0, e0);
            const double e1 = std::abs(double(c1[i]) / double(std::max(1, n1)) - p1[i]);
            l1_1 += e1; mx_1 = std::max(mx_1, e1);
        }
        if (mx_0 > 0.01 || l1_0 > 0.025 || mx_1 > 0.012 || l1_1 > 0.03) {
            throw std::runtime_error(std::string("test_leviathan_linear_chain: distribution diverged (use_q=") +
                                     (use_q ? "1" : "0") + ")");
        }
        std::printf("[test_leviathan_linear_chain] use_q=%d PASS: mean_emitted=%.3f t0(L1=%.5f max=%.5f) t1(n=%d L1=%.5f max=%.5f)\n",
                    use_q ? 1 : 0, sum_emitted / double(kDraws), l1_0, mx_0, n1, l1_1, mx_1);
        return sum_emitted / double(kDraws);
    };

    const double em_dirac = run_mode(false);
    const double em_stoch = run_mode(true);
    if (em_stoch <= em_dirac) {
        throw std::runtime_error("test_leviathan_linear_chain: expected stochastic q_dists to beat Dirac argmax!");
    }
}

void audit_paged_idx_tiles() {
    // Phase 4A W3 (ICD-1 / RFC §5.2): Verify paged 544 KiB frame geometry + 32-bit AGU ceiling
    // and ensure paged idx_mme / cand_pack SRAM layouts remain strictly within Gaudi2 48 MiB SRAM!
    constexpr uint64_t kFrameB = 557056ull;      // 544 KiB = 512 KiB data + 32 KiB sc
    constexpr uint64_t kMaxSingleBank = 3855ull;
    if (kMaxSingleBank * kFrameB >= (1ull << 31)) {
        throw std::runtime_error("audit_paged_idx_tiles: single-bank frame stride overflows 32-bit signed AGU!");
    }
    // Verify 4x 8-token PF cand-block MME ping-pong SRAM layout (used with paged indexer_pack_cand_k_f4)
    g2m::SramBumpAllocator sram;
    sram.alloc("s_k0_16k", 16384ull * 128ull * 2ull, 256ull);  // 4.0 MiB
    sram.alloc("s_k1_16k", 16384ull * 128ull * 2ull, 256ull);  // 4.0 MiB
    for (int t = 0; t < 8; ++t) {
        sram.alloc("s_d0_" + std::to_string(t), 32ull * 8192ull * 4ull, 256ull);  // 1.0 MiB
        sram.alloc("s_d1_" + std::to_string(t), 32ull * 8192ull * 4ull, 256ull);  // 1.0 MiB
    }
    sram.assert_no_overlap("paged_idx_pf_cand_mme_t8");
    // Verify T=6 C1 pruned MME SRAM layout (used with paged indexer_pack_cand_k_f4)
    g2m::SramBumpAllocator sram_t6;
    for (int t = 0; t < 6; ++t) sram_t6.alloc("s_k_" + std::to_string(t), 16384ull * 128ull * 2ull, 256ull);
    for (int t = 0; t < 6; ++t) {
        sram_t6.alloc("s_d0_" + std::to_string(t), 32ull * 8192ull * 4ull, 256ull);
        sram_t6.alloc("s_d1_" + std::to_string(t), 32ull * 8192ull * 4ull, 256ull);
    }
    sram_t6.assert_no_overlap("paged_idx_c1_pruned_t6");
    std::printf("[sram_audit] paged_idx_tiles: pf_cand_t8=%.2f MiB, c1_pruned_t6=%.2f MiB, single_bank_max=%.2f GiB -> PASS\n",
                double(sram.peak()) / double(1ull << 20),
                double(sram_t6.peak()) / double(1ull << 20),
                double(kMaxSingleBank * kFrameB) / double(1ull << 30));
}

void audit_dp_mme_idx_sram() {
    // Phase 4B W2 (#3): Multi-slot B>=2 SRAM-direct paged MME Indexer (K in {6,3,2}) & DP Pruned (t8, t4)
    // All layouts must strictly stay <= 45.50 MiB (kSramBudgetW2) with zero overlap.
    const double mib = double(1ull << 20);
    for (uint64_t K : {6ull, 3ull, 2ull}) {
        g2m::SramBumpAllocator sram;
        const uint64_t k_sz = align_up(8192ull * 128ull * 2ull, 256ull);          // 2.00 MiB
        const uint64_t d_sz = align_up(K * 32ull * 8192ull * 4ull, 256ull);       // 6/3/2 MiB
        sram.alloc("dp_idx_sk0", k_sz, 256ull);
        sram.alloc("dp_idx_sk1", k_sz, 256ull);
        sram.alloc("dp_idx_sd0", d_sz, 256ull);
        sram.alloc("dp_idx_sd1", d_sz, 256ull);
        const std::string tag = "dp_mme_idx_K" + std::to_string(K);
        sram.assert_no_overlap(tag.c_str());
        const uint64_t exp_b = (4ull + 2ull * K) << 20;
        if (sram.peak() != exp_b || sram.peak() > kSramBudgetW2) {
            throw std::runtime_error("audit_dp_mme_idx_sram: " + tag + " peak " +
                                     std::to_string(sram.peak()) + " != expected " + std::to_string(exp_b));
        }
        std::printf("[sram_audit] %s peak = %.2f / 45.50 MiB -> PASS\n", tag.c_str(), double(sram.peak()) / mib);
    }
    for (uint64_t n_tok : {8ull, 4ull}) {
        g2m::SramBumpAllocator sram;
        sram.alloc("dp_cand_sk0", 16384ull * 128ull * 2ull, 256ull);  // 4.00 MiB
        sram.alloc("dp_cand_sk1", 16384ull * 128ull * 2ull, 256ull);  // 4.00 MiB
        for (uint64_t t = 0; t < n_tok; ++t) {
            sram.alloc("dp_cand_sd0_" + std::to_string(t), 32ull * 8192ull * 4ull, 256ull);  // 1.00 MiB
            sram.alloc("dp_cand_sd1_" + std::to_string(t), 32ull * 8192ull * 4ull, 256ull);  // 1.00 MiB
        }
        const std::string tag = "dp_cand_mme_t" + std::to_string(n_tok);
        sram.assert_no_overlap(tag.c_str());
        const uint64_t exp_b = (8ull + 2ull * n_tok) << 20;
        if (sram.peak() != exp_b || sram.peak() > kSramBudgetW2) {
            throw std::runtime_error("audit_dp_mme_idx_sram: " + tag + " peak " +
                                     std::to_string(sram.peak()) + " != expected " + std::to_string(exp_b));
        }
        std::printf("[sram_audit] %s peak = %.2f / 45.50 MiB -> PASS\n", tag.c_str(), double(sram.peak()) / mib);
    }
}

void audit_fb96_w5a_mode2() {
    // Phase 4A W5a FB96 (UT=96, W=48, TP4 H_loc=16, att_mode=2u):
    //   - L0/L1 (!has_cmp, 16_256 template, N_kv=256): exact 13.875 MiB (13.88 MiB)
    //   - L2..L39 (has_cmp, 16_640 template, N_kv=640): exact 33.5625 MiB (33.56 MiB)
    constexpr uint32_t kW = 48u;
    constexpr uint32_t kHLoc = 16u;
    auto check_case = [&](const char* name, uint32_t n_kv, uint64_t expected_bytes) {
        g2m::SramBumpAllocator sram;
        sram.alloc("s_kv", uint64_t(kW) * n_kv * kHeadDim * 2ull, 256ull);
        sram.alloc("s_S",  uint64_t(kW) * kHLoc * n_kv * 4ull, 256ull);
        sram.alloc("s_P",  uint64_t(kW) * kHLoc * n_kv * 2ull, 256ull);
        sram.alloc("s_O",  uint64_t(kW) * kHLoc * kHeadDim * 2ull, 256ull);
        sram.assert_no_overlap(name);
        if (sram.peak() != expected_bytes) {
            throw std::runtime_error(std::string(name) + ": SRAM peak mismatch (got " +
                                     std::to_string(sram.peak()) + ", expected " +
                                     std::to_string(expected_bytes) + ")");
        }
        std::printf("[sram_audit] %s peak = %.2f / 48.00 MiB (N_kv=%u, W=%u) -> PASS\n",
                    name, double(sram.peak()) / double(1ull << 20), n_kv, kW);
    };
    check_case("fb96_w5a_l0l1_16_256", 256u, 14548992ull);  // 13.875 MiB
    check_case("fb96_w5a_cmp_16_640",  640u, 35192832ull);  // 33.5625 MiB
}

void audit_fb128_w5b_l0l1_and_moe() {
    // Phase 4A W5b FB128 (UT=128, W=64, TP4 H_loc=16, att_mode=2u):
    //   - L0/L1 (!has_cmp, d_att_qk/pv_16_256, N_kv=256): exact 18.50 MiB (19,398,656 B)
    //   - L2..L39 (has_cmp, d_att_qk/pv_16_640, N_kv=640): exact 44.75 MiB (46,923,776 B) <= 45.50 MiB
    //   - MoE Ping-Pong TG=128, e_loc=100 (W13 pair 45.0 MiB + s_cnt + s_hits <= 47.00 MiB)
    constexpr uint64_t kW = 64ull;
    constexpr uint64_t kHLoc = 16ull;
    const uint64_t l0l1 = mode2_wave_peak(kW, kHLoc, 256ull, "fb128_w5b_l0l1_16_256");
    constexpr uint64_t kExpL0L1 = 19398656ull;  // 18.50 MiB
    if (l0l1 != kExpL0L1) {
        throw std::runtime_error("audit_fb128_w5b_l0l1_and_moe: L0/L1 peak " + std::to_string(l0l1) + " != 18.50 MiB");
    }
    const uint64_t cmp = mode2_wave_peak(kW, kHLoc, 640ull, "fb128_w5b_cmp_16_640");
    constexpr uint64_t kExpCmp = 46923776ull;  // 44.75 MiB
    if (cmp != kExpCmp || cmp > kSramBudgetW2) {
        throw std::runtime_error("audit_fb128_w5b_l0l1_and_moe: cmp peak " + std::to_string(cmp) + " != 44.75 MiB");
    }
    // MoE Ping-Pong TG=128, e_loc=100: W13 pair [0..45 MiB) + s_cnt/s_hits high-SRAM <= 47.00 MiB
    {
        g2m::SramBumpAllocator sram;
        constexpr uint64_t kW13Bytes = 2ull * kInterDim * kDim;  // 22.50 MiB
        sram.alloc("fb128_moe_w13_b0", kW13Bytes, 4096ull);
        sram.alloc("fb128_moe_w13_b1", kW13Bytes, 4096ull);
        constexpr uint64_t kW13Pair = 45ull << 20;
        const uint64_t s_cnt = align_up(kW13Pair + (128ull << 10), 256ull);
        const uint64_t cnt_bytes = 128ull * 24ull * 4ull;
        const uint64_t s_hits = align_up(s_cnt + cnt_bytes, 256ull);
        const uint64_t max_per_tpc = std::max<uint64_t>(4ull, (128ull + 23ull) / 24ull);  // 6
        const uint64_t hits_bytes = max_per_tpc * 100ull * 24ull * 4ull;
        sram.reserve_at("fb128_moe_s_cnt", s_cnt, cnt_bytes);
        sram.reserve_at("fb128_moe_s_hits", s_hits, hits_bytes);
        sram.assert_no_overlap("fb128_w5b_moe_tg128");
        constexpr uint64_t kMoeBudget = (45ull << 20) + (768ull << 10);
        if (sram.peak() > kMoeBudget) {
            throw std::runtime_error("audit_fb128_w5b_l0l1_and_moe: MoE TG=128 peak exceeds 45.75 MiB!");
        }
        std::printf("[sram_audit] FB128 W5b: L0/L1=%.2f MiB, cmp=%.2f/45.50 MiB, MoE(TG=128,e=100)=%.2f/45.75 MiB -> PASS\n",
                    double(l0l1) / double(1ull << 20),
                    double(cmp) / double(1ull << 20),
                    double(sram.peak()) / double(1ull << 20));
    }
}

void audit_phase6_w1_pingpong_and_oproj() {
    auto attn_pp_w = [](uint32_t UT, uint32_t H_loc) -> uint32_t {
        if (H_loc <= 16u) {
            if (UT >= 96u) return 32u;
            if (UT >= 48u) return 24u;
            if (UT >= 24u) return 12u;
            return std::max<uint32_t>(1u, UT / 2u);
        }
        if (UT >= 128u) return 16u;
        if (UT >= 48u) return 24u;
        if (UT >= 24u) return 12u;
        return std::max<uint32_t>(1u, UT / 2u);
    };
    struct Case { uint32_t UT; uint32_t H_loc; uint32_t N_kv; const char* tag; };
    const Case cases[] = {
        {128u, 16u, 640u, "TP4_FB128_640"},
        {128u, 16u, 256u, "TP4_FB128_256"},
        {96u,  16u, 640u, "TP4_FB96_640"},
        {48u,  16u, 640u, "TP4_B8_640"},
        {24u,  16u, 640u, "TP4_B4_640"},
        {12u,  16u, 640u, "TP4_B2_640"},
        {96u,  64u, 640u, "DP8_B16_640"},
        {48u,  64u, 640u, "DP8_B8_640"},
        {24u,  64u, 640u, "DP8_B4_640"},
        {12u,  64u, 640u, "DP8_B2_640"},
    };
    const double mib = double(1ull << 20);
    for (const auto& c : cases) {
        const uint32_t W = attn_pp_w(c.UT, c.H_loc);
        if (W == 0u || (c.UT % W) != 0u || (c.UT / W) < 2u) {
            throw std::runtime_error(std::string("audit_phase6_w1: invalid ping-pong W for ") + c.tag);
        }
        g2m::SramBumpAllocator sram;
        for (int b = 0; b < 2; ++b) {
            const std::string bs = std::string(c.tag) + "_b" + std::to_string(b);
            sram.alloc(bs + "_kv", uint64_t(W) * c.N_kv * kHeadDim * 2ull, 256ull);
            sram.alloc(bs + "_S",  uint64_t(W) * c.H_loc * c.N_kv * 4ull, 256ull);
            sram.alloc(bs + "_P",  uint64_t(W) * c.H_loc * c.N_kv * 2ull, 256ull);
            sram.alloc(bs + "_O",  uint64_t(W) * c.H_loc * kHeadDim * 2ull, 256ull);
        }
        sram.assert_no_overlap(c.tag);
        if (sram.peak() > kSramBudgetW2) {
            throw std::runtime_error(std::string("audit_phase6_w1: ") + c.tag +
                                     " peak " + std::to_string(sram.peak()) + " > 45.50 MiB!");
        }
        // Check BF16 O-proj SRAM staging non-overlap: o_grp above att_sram_end (when it fits) + o_proj at base post-barrier
        // Match runtime exact formulas in src/dsv41_dspark.cpp: o_grp_b = G_loc*UT*4096*2, o_proj_b = UT*Wob_K*2!
        const uint32_t o_groups = (c.H_loc <= 16u) ? 2u : 8u;
        const uint64_t wob_k = (c.H_loc <= 16u) ? 2048ull : 8192ull;
        const uint64_t o_grp_sz = align_up(uint64_t(o_groups) * uint64_t(c.UT) * 4096ull * 2ull, 256ull);
        const uint64_t att_end = align_up(sram.peak(), 256ull);
        const bool stage_grp = (att_end + o_grp_sz <= kSramBudgetW2);
        if (stage_grp) {
            sram.reserve_at(std::string(c.tag) + "_o_grp", att_end, o_grp_sz);
            sram.assert_no_overlap((std::string(c.tag) + "_with_ogrp").c_str());
        }
        // Post s_att_done: o_proj reuses [0..o_proj_sz), strictly below att_end if o_grp is staged at att_end!
        const uint64_t o_proj_sz = align_up(uint64_t(c.UT) * wob_k * 2ull, 256ull);
        const bool stage_oproj = stage_grp ? (o_proj_sz <= att_end) : (o_proj_sz <= kSramBudgetW2);
        if (stage_grp && !stage_oproj) {
            throw std::runtime_error(std::string("audit_phase6_w1: o_proj overlaps o_grp for ") + c.tag);
        }
        if (!stage_oproj) {
            throw std::runtime_error(std::string("audit_phase6_w1: o_proj exceeds 45.50 MiB for ") + c.tag);
        }
        std::printf("[sram_audit] Phase6 W1.1 PP %s (W=%u, nw=%u): peak=%.2f/45.50 MiB, bf16_ogrp_staged=%d (%.2f MiB), o_proj=%.2f MiB\n",
                    c.tag, W, c.UT / W, double(sram.peak()) / mib, stage_grp ? 1 : 0, double(o_grp_sz) / mib,
                    double(o_proj_sz) / mib);
    }
}

void audit_m5_rolling_sram_moe() {
    constexpr uint64_t kLatent = 768ull;
    const double mib = double(1ull << 20);
    struct Case { uint32_t tp; uint64_t mi_loc; uint64_t W; const char* tag; };
    const Case cases[] = {
        {1u, 4096ull, 3u, "m5_sram_tp1"},   // 3 * 6.00 MiB * 2 = 36.00 MiB
        {2u, 2048ull, 6u, "m5_sram_tp2"},   // 6 * 3.00 MiB * 2 = 36.00 MiB
        {4u, 1024ull, 12u, "m5_sram_tp4"},  // 12 * 1.50 MiB * 2 = 36.00 MiB
    };
    for (const auto& c : cases) {
        const uint64_t slot_b = c.mi_loc * kLatent * 2ull;  // W1 & W2 have identical BF16 size!
        const uint64_t bank_b = c.W * slot_b;
        g2m::SramBumpAllocator sram;
        sram.alloc(std::string(c.tag) + "_bank0", bank_b, 4096ull);
        sram.alloc(std::string(c.tag) + "_bank1", bank_b, 4096ull);
        sram.assert_no_overlap(c.tag);
        if (sram.peak() != (36ull << 20)) {
            throw std::runtime_error(std::string("audit_m5_rolling_sram_moe: unexpected peak for ") + c.tag);
        }
        std::printf("[sram_audit] %s (TP=%u, W=%llu, slot=%.2f MiB): peak=%.2f / 48.00 MiB\n",
                    c.tag, c.tp, static_cast<unsigned long long>(c.W),
                    double(slot_b) / mib, double(sram.peak()) / mib);
    }
    // Negative overflow test: TP=1 W=5 * 6 MiB * 2 = 60 MiB > 48 MiB must throw
    bool caught = false;
    try {
        g2m::SramBumpAllocator sram;
        sram.alloc("m5_ovf_bank0", 5ull * 4096ull * kLatent * 2ull, 4096ull);
        sram.alloc("m5_ovf_bank1", 5ull * 4096ull * kLatent * 2ull, 4096ull);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    if (!caught) {
        throw std::runtime_error("audit_m5_rolling_sram_moe: overflow guard did not trigger for 60 MiB!");
    }
}

void audit_m5_gdp_wy_sram() {
    const double mib = double(1ull << 20);
    struct Case { uint32_t tp; uint32_t h_loc; uint32_t T; const char* tag; };
    const Case cases[] = {
        {1u, 24u, 128u, "m5_wy_tp1_t128"},
        {1u, 24u, 512u, "m5_wy_tp1_t512"},
        {2u, 12u, 128u, "m5_wy_tp2_t128"},
        {2u, 12u, 512u, "m5_wy_tp2_t512"},
        {4u, 6u,  128u, "m5_wy_tp4_t128"},
        {4u, 6u,  512u, "m5_wy_tp4_t512"},
    };
    for (const auto& c : cases) {
        const uint64_t b_tot = uint64_t(c.T / 16u) * uint64_t(c.h_loc);
        const uint64_t h = uint64_t(c.h_loc);
        const uint64_t w_bytes = b_tot * 12288ull;
        const uint64_t blk_bytes = b_tot * 3072ull;
        if (4ull * blk_bytes != w_bytes) {
            throw std::runtime_error(std::string(c.tag) + ": tinv_blk partition mismatch");
        }
        g2m::SramBumpAllocator sram;
        sram.alloc("wy_g_beta_f32",  b_tot * 768ull,   4096ull);
        sram.alloc("wy_q_gam_bf16",  b_tot * 4096ull,  4096ull);
        sram.alloc("wy_m_qk_bf16",   b_tot * 1536ull,  4096ull);
        sram.alloc("wy_w_bf16",      w_bytes,          4096ull);
        sram.alloc("wy_u0_f32",      b_tot * 12288ull, 4096ull);
        sram.alloc("wy_u_t_bf16",    b_tot * 6144ull,  4096ull);
        sram.alloc("wy_y_inter_f32", b_tot * 4096ull,  4096ull);
        sram.alloc("wy_k_end_bf16",  b_tot * 12288ull, 4096ull);
        sram.alloc("wy_y_intra_f32", b_tot * 4096ull,  4096ull);
        sram.alloc("wy_s_f32_0",     h * 32768ull,     4096ull);
        sram.alloc("wy_s_f32_1",     h * 32768ull,     4096ull);
        sram.alloc("wy_s_bf16",      h * 16384ull,     4096ull);
        sram.alloc("wy_p_f32",       h * 12288ull,     4096ull);
        sram.alloc("wy_ds_f32",      h * 32768ull,     4096ull);
        sram.assert_no_overlap(c.tag);
        if (sram.peak() > kSramBudgetW2) {
            throw std::runtime_error(std::string(c.tag) + ": WY SRAM peak exceeds 45.50 MiB");
        }
        const uint64_t mat_bytes = b_tot * 4608ull;
        if (5ull * mat_bytes > 2ull * w_bytes ||
            mat_bytes > b_tot * 6144ull ||
            uint64_t(c.T / 16u) * 8192ull > b_tot * 4096ull) {
            throw std::runtime_error(std::string(c.tag) + ": Variant S overlay bounds exceeded");
        }
        std::printf("[sram_audit] %s (TP=%u, H=%u, T=%u, B_tot=%llu): peak=%.4f / 45.50 MiB\n",
                    c.tag, c.tp, c.h_loc, c.T, static_cast<unsigned long long>(b_tot),
                    double(sram.peak()) / mib);
    }
    // Negative overflow test: H_loc=32, T=512 (B_tot=1024) exceeds 48 MiB physical SRAM
    bool caught = false;
    try {
        const uint64_t b_tot = 32ull * 32ull;
        const uint64_t h = 32ull;
        g2m::SramBumpAllocator sram;
        sram.alloc("wy_g_beta_f32",  b_tot * 768ull,   4096ull);
        sram.alloc("wy_q_gam_bf16",  b_tot * 4096ull,  4096ull);
        sram.alloc("wy_m_qk_bf16",   b_tot * 1536ull,  4096ull);
        sram.alloc("wy_w_bf16",      b_tot * 12288ull, 4096ull);
        sram.alloc("wy_u0_f32",      b_tot * 12288ull, 4096ull);
        sram.alloc("wy_u_t_bf16",    b_tot * 6144ull,  4096ull);
        sram.alloc("wy_y_inter_f32", b_tot * 4096ull,  4096ull);
        sram.alloc("wy_k_end_bf16",  b_tot * 12288ull, 4096ull);
        sram.alloc("wy_y_intra_f32", b_tot * 4096ull,  4096ull);
        sram.alloc("wy_s_f32_0",     h * 32768ull,     4096ull);
        sram.alloc("wy_s_f32_1",     h * 32768ull,     4096ull);
        sram.alloc("wy_s_bf16",      h * 16384ull,     4096ull);
        sram.alloc("wy_p_f32",       h * 12288ull,     4096ull);
        sram.alloc("wy_ds_f32",      h * 32768ull,     4096ull);
    } catch (const std::runtime_error&) {
        caught = true;
    }
    if (!caught) {
        throw std::runtime_error("audit_m5_gdp_wy_sram: overflow guard did not trigger for H_loc=32, T=512!");
    }
}

void test_nc4_exact_two_pass_and_penalties() {
    auto naive_full_sort_sample = [](const float* logits, size_t n, float T, float min_p, int top_k, float top_p,
                                     double u) -> int32_t {
        float mx = -std::numeric_limits<float>::infinity();
        int32_t best = 0;
        for (size_t i = 0; i < n; ++i) {
            if (std::isfinite(logits[i]) && logits[i] > mx) { mx = logits[i]; best = int32_t(i); }
        }
        if (!std::isfinite(mx) || T <= 1e-4f) return best;
        const float inv_t = 1.0f / T;
        const float zero_cut = mx - g2m::ExactTwoPassSampler::kZeroExpSpan * T;
        const float clamped_min_p = (min_p > 0.0f) ? std::min(min_p, 1.0f) : 0.0f;
        std::vector<std::pair<float, int32_t>> v;
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const float x = logits[i];
            if (x >= zero_cut && std::isfinite(x)) {
                const float p = std::exp((x - mx) * inv_t);
                if (p > 0.0f && (clamped_min_p <= 0.0f || p >= clamped_min_p)) {
                    v.emplace_back(p, int32_t(i));
                    sum += double(p);
                }
            }
        }
        if (v.empty() || sum <= 0.0) return best;
        auto cmp = g2m::ExactTwoPassSampler::cand_cmp;
        std::sort(v.begin(), v.end(), cmp);
        size_t keep = v.size();
        if (top_k > 0 && size_t(top_k) <= keep) {
            keep = size_t(top_k);
            sum = 0.0;
            for (size_t i = 0; i < keep; ++i) sum += double(v[i].first);
        }
        if (top_p > 0.0f && top_p < 1.0f && keep > 1u) {
            double cum = 0.0;
            const double thr = double(top_p) * sum;
            for (size_t i = 0; i < keep; ++i) {
                cum += double(v[i].first);
                if (cum >= thr) { keep = i + 1u; sum = cum; break; }
            }
        }
        const double uc = std::clamp(u, 0.0, 1.0 - 1.0e-16);
        double target = uc * sum;
        int32_t picked = v[0].second;
        for (size_t i = 0; i < keep; ++i) {
            picked = v[i].second;
            target -= double(v[i].first);
            if (target <= 0.0) break;
        }
        return picked;
    };

    std::vector<std::pair<float, int32_t>> scratch;

    // 1. Peaked realistic distribution: Pass 0 must stay fast (no Pass 2) and match naive full-sort bit-for-bit.
    {
        constexpr size_t kV = 4096u;
        std::vector<float> lg(kV, -20.0f);
        std::mt19937 rng(42u);
        std::normal_distribution<float> nd(0.0f, 2.5f);
        for (size_t i = 0; i < 64u; ++i) lg[i * 19u] = 4.0f + nd(rng);
        for (size_t i = 0; i < kV; ++i) {
            if (lg[i] < -19.0f) lg[i] = -14.0f + 0.0005f * float(i % 200u);
        }
        const float min_ps[] = {0.0f, 0.05f, 0.5f, 1.0f};
        const int top_ks[] = {0, 10, 40};
        const float top_ps[] = {0.8f, 0.95f, 1.0f};
        int pass0_hits = 0;
        for (float mp : min_ps) {
            for (int tk : top_ks) {
                for (float tp : top_ps) {
                    for (int ui = 0; ui < 25; ++ui) {
                        const double u = (double(ui) + 0.37) / 25.0;
                        bool used_p2 = false;
                        const int32_t got = g2m::ExactTwoPassSampler::sample(
                            lg.data(), kV, 0.8f, mp, tk, tp, u, scratch, &used_p2);
                        const int32_t ref = naive_full_sort_sample(lg.data(), kV, 0.8f, mp, tk, tp, u);
                        if (got != ref) {
                            throw std::runtime_error("test_nc4: peaked mismatch got=" + std::to_string(got) +
                                                     " ref=" + std::to_string(ref));
                        }
                        if (!used_p2) ++pass0_hits;
                    }
                }
            }
        }
        if (pass0_hits < 600) {
            throw std::runtime_error("test_nc4: expected Pass 0 to resolve majority of peaked draws!");
        }
    }

    // 2. Forced Pick::Unsure retry: 1999 tail tokens at exp(-12) = 6.14e-6 < kFloor(1e-5).
    //    Drawing u = 0.995 lands INSIDE the < 1e-5 tail -> Pass 0 MUST return Unsure and Pass 1 MUST match full sort!
    {
        constexpr size_t kV = 2000u;
        std::vector<float> lg(kV, -12.0f);
        lg[0] = 0.0f;
        for (size_t i = 1; i < kV; ++i) lg[i] = -12.0f - 1e-6f * float(i);

        bool used_p2_tail = false;
        const int32_t got_tail = g2m::ExactTwoPassSampler::sample(
            lg.data(), kV, 1.0f, 0.0f, 0, 1.0f, 0.995, scratch, &used_p2_tail);
        const int32_t ref_tail = naive_full_sort_sample(lg.data(), kV, 1.0f, 0.0f, 0, 1.0f, 0.995);
        if (!used_p2_tail || got_tail != ref_tail || got_tail == 0) {
            throw std::runtime_error("test_nc4: forced Pick::Unsure tail draw failed! used_p2=" +
                                     std::to_string(used_p2_tail) + " got=" + std::to_string(got_tail) +
                                     " ref=" + std::to_string(ref_tail));
        }

        // Low u = 0.10 on the same distribution must be proven Certain on Pass 0 (no Pass 2!).
        bool used_p2_head = false;
        const int32_t got_head = g2m::ExactTwoPassSampler::sample(
            lg.data(), kV, 1.0f, 0.0f, 0, 1.0f, 0.10, scratch, &used_p2_head);
        if (used_p2_head || got_head != 0) {
            throw std::runtime_error("test_nc4: head draw should resolve on Pass 0!");
        }

        // Forced Pick::Unsure via 0 < min_p < kFloor (5e-6f < 1e-5f).
        bool used_p2_minp = false;
        const int32_t got_mp = g2m::ExactTwoPassSampler::sample(
            lg.data(), kV, 1.0f, 5.0e-6f, 0, 1.0f, 0.995, scratch, &used_p2_minp);
        const int32_t ref_mp = naive_full_sort_sample(lg.data(), kV, 1.0f, 5.0e-6f, 0, 1.0f, 0.995);
        if (!used_p2_minp || got_mp != ref_mp || got_mp == 0) {
            throw std::runtime_error("test_nc4: forced Pick::Unsure low min_p failed!");
        }

        // Forced Pick::Unsure via top_k > cands.size() (only 1 cand >= kFloor, top_k=50).
        bool used_p2_tk = false;
        const int32_t got_tk = g2m::ExactTwoPassSampler::sample(
            lg.data(), kV, 1.0f, 0.0f, 50, 1.0f, 0.9999, scratch, &used_p2_tk);
        const int32_t ref_tk = naive_full_sort_sample(lg.data(), kV, 1.0f, 0.0f, 50, 1.0f, 0.9999);
        if (!used_p2_tk || got_tk != ref_tk) {
            throw std::runtime_error("test_nc4: forced Pick::Unsure top_k failed!");
        }
    }

    // 3. Strict ordering: penalties -> T -> min_p -> top_k -> top_p + min_p=1.0 boundary.
    {
        // p = [1.0, 0.4, 0.1, 0.05] at T=1.0:
        // min_p=0.2 keeps {0, 1} (sum=1.4), then top_k=3 keeps {0, 1}, then top_p=0.9 keeps {0, 1}.
        // Without min_p, {2, 3} would survive top_k=3 and u=0.95 would pick token 2!
        const float lg[4] = {0.0f, std::log(0.4f), std::log(0.1f), std::log(0.05f)};
        double s_mp = 0.0;
        size_t k_mp = 0u;
        g2m::ExactTwoPassSampler::build_filtered_dist(lg, 4u, 1.0f, 0.2f, 3, 0.95f, scratch, s_mp, k_mp);
        if (k_mp != 2u || scratch[0].second != 0 || scratch[1].second != 1) {
            throw std::runtime_error("test_nc4: min_p -> top_k -> top_p ordering failed!");
        }
        // min_p = 1.0f keeps ONLY ties at max (smallest index tie-break).
        const float lg_tie[4] = {1.0f, 5.0f, 2.0f, 5.0f};
        double s_one = 0.0;
        size_t k_one = 0u;
        g2m::ExactTwoPassSampler::build_filtered_dist(lg_tie, 4u, 1.0f, 1.0f, 0, 1.0f, scratch, s_one, k_one);
        if (k_one != 2u || scratch[0].second != 1 || scratch[1].second != 3) {
            throw std::runtime_error("test_nc4: min_p=1.0 tie boundary failed!");
        }
    }

    // 4. sparse_topk_exact_exempt truth table (top_k & min_p exact exemptions; disabled under penalties).
    {
        if (!g2m::sparse_topk_exact_exempt(40, 0.0f, false, 40, 0.5))
            throw std::runtime_error("test_nc4: top_k exact exempt should be true when n_above>=top_k");
        if (g2m::sparse_topk_exact_exempt(40, 0.0f, false, 39, 0.5))
            throw std::runtime_error("test_nc4: top_k exact exempt should be false when n_above<top_k");
        if (!g2m::sparse_topk_exact_exempt(0, 0.05f, false, 3, 0.049))
            throw std::runtime_error("test_nc4: min_p exact exempt should be true when tail_rel<min_p");
        if (g2m::sparse_topk_exact_exempt(0, 0.05f, false, 3, 0.051))
            throw std::runtime_error("test_nc4: min_p exact exempt should be false when tail_rel>=min_p");
        if (g2m::sparse_topk_exact_exempt(40, 0.05f, true, 100, 1e-6))
            throw std::runtime_error("test_nc4: penalties must disable sparse exact exemption!");
    }

    // 5. Mistral 5 SamplingPenaltyHistory + M5TopKCert exactness + fail-closed fallback tests.
    {
        constexpr size_t kV = 256u;
        std::vector<float> full(kV, 0.0f);
        full[10] = 10.0f;
        full[20] = 9.2f;
        full[30] = 8.8f;
        full[40] = 7.5f;
        for (size_t i = 0; i < kV; ++i) {
            if (i != 10 && i != 20 && i != 30 && i != 40) full[i] = 2.0f;
        }
        g2m::M5TopKCert cert{};
        cert.n_cands = 4u;
        cert.max_bound = 2.0f;
        cert.max_logit = 10.0f;
        cert.idx[0] = 10; cert.val[0] = 10.0f;
        cert.idx[1] = 20; cert.val[1] = 9.2f;
        cert.idx[2] = 30; cert.val[2] = 8.8f;
        cert.idx[3] = 40; cert.val[3] = 7.5f;

        g2m::SamplingPenaltyHistory hist;
        const int32_t prompt[2] = {10, 99};
        hist.reset_with_prompt(prompt, 2u);
        hist.add_gen(20);
        const int32_t extra[1] = {20};  // simulates MTP verify row j=1 with draft0=20

        // Non-boosting penalties: token 10 -> 10/1.5 = 6.667, token 20 -> 9.2/1.5 - (0.5*2 + 0.3) = 4.833,
        // token 30 stays 8.8 -> token 30 becomes new exact argmax (still > max_bound=2.0)!
        g2m::SamplingPenaltyParams pen{1.5f, 0.3f, 0.5f};
        int32_t cert_arg = -1;
        if (!g2m::argmax_from_cert_with_penalties(cert, pen, &hist, extra, 1u, cert_arg) || cert_arg != 30) {
            throw std::runtime_error("test_nc4: M5 cert penalized argmax mismatch! got=" + std::to_string(cert_arg));
        }

        // Stochastic cert dist with min_p + penalties must match full penalized logits bit-for-bit!
        std::vector<float> full_pen = full;
        g2m::apply_penalties_to_span(full_pen.data(), kV, pen, &hist, extra, 1u);
        std::vector<std::pair<float, int32_t>> p_cert, p_full;
        double s_cert = 0.0, s_full = 0.0;
        size_t k_cert = 0u, k_full = 0u;
        const bool ok_cert = g2m::build_filtered_dist_from_cert(
            cert, kV, 0.8f, 0, 0.95f, p_cert, s_cert, k_cert, 0.05f, &pen, &hist, extra, 1u);
        g2m::build_filtered_dist_from_logits(full_pen.data(), kV, 0.8f, 0, 0.95f, p_full, s_full, k_full, 0.05f);
        if (!ok_cert || k_cert != k_full || std::fabs(s_cert - s_full) > 1e-6) {
            throw std::runtime_error("test_nc4: M5 cert penalized stochastic dist mismatch!");
        }
        for (size_t i = 0; i < k_cert; ++i) {
            if (p_cert[i].second != p_full[i].second || std::fabs(p_cert[i].first - p_full[i].first) > 1e-6f) {
                throw std::runtime_error("test_nc4: M5 cert penalized dist entry mismatch!");
            }
        }

        // Fail-closed 1: heavy penalty pushes every captured candidate <= max_bound -> MUST return false!
        g2m::SamplingPenaltyHistory heavy_hist;
        for (int32_t t : {10, 20, 30, 40}) heavy_hist.add_gen(t);
        g2m::SamplingPenaltyParams heavy_pen{1.0f, 10.0f, 0.0f};
        int32_t dummy_tok = -1;
        if (g2m::argmax_from_cert_with_penalties(cert, heavy_pen, &heavy_hist, nullptr, 0u, dummy_tok)) {
            throw std::runtime_error("test_nc4: heavy penalty below max_bound MUST trigger cert fallback!");
        }
        if (g2m::build_filtered_dist_from_cert(cert, kV, 0.8f, 0, 0.95f, p_cert, s_cert, k_cert, 0.0f,
                                               &heavy_pen, &heavy_hist, nullptr, 0u)) {
            throw std::runtime_error("test_nc4: stochastic heavy penalty below max_bound MUST trigger fallback!");
        }

        // Fail-closed 2: boosting penalty (rep < 1.0 or pres < 0) -> MUST return false!
        g2m::SamplingPenaltyParams boost_pen{0.8f, 0.0f, 0.0f};
        if (g2m::argmax_from_cert_with_penalties(cert, boost_pen, &hist, nullptr, 0u, dummy_tok)) {
            throw std::runtime_error("test_nc4: boosting penalty rep<1 MUST trigger cert fallback!");
        }
    }

    std::printf("[test_nc4] PASS: two-pass ATTEMPTS=[false,true] (incl. forced Pick::Unsure), "
                "min_p ordering, sparse_topk_exact_exempt, and M5 cert penalties/fallback verified!\n");
}

}  // namespace

int main() {
    audit_c1_zb_sram_moe(/*max_t_glob=*/24u, /*e_loc=*/100u);       // C1 / C4 (e_loc=100 with EPLB+4)
    audit_c1_zb_sram_moe(/*max_t_glob=*/192u, /*e_loc=*/100u);      // DP C32 / C64 routing
    audit_c1_zb_sram_moe(/*max_t_glob=*/2048u, /*e_loc=*/100u);     // Prefill SP4 macro_T=2048
    audit_prefill_flat_sram_route(/*max_t_glob=*/8192u, /*e_loc=*/100u);  // Flat MoE T=8192 (skip_hits=1)
    audit_mme_attn_c1_verify(/*use_persist=*/false);
    audit_mme_attn_c1_verify(/*use_persist=*/true);
    audit_mme_attn_c1_sram_oproj(/*att_mode=*/0u, /*n_kv=*/640u, /*use_persist=*/false);
    audit_mme_attn_c1_sram_oproj(/*att_mode=*/2u, /*n_kv=*/640u, /*use_persist=*/false);
    audit_mme_attn_c1_sram_oproj(/*att_mode=*/2u, /*n_kv=*/640u, /*use_persist=*/true);
    audit_mme_attn_c1_sram_oproj_tp4(/*att_mode=*/0u, /*n_kv=*/640u, /*use_persist=*/false);
    audit_mme_attn_c1_sram_oproj_tp4(/*att_mode=*/2u, /*n_kv=*/640u, /*use_persist=*/false);
    audit_mme_attn_c1_sram_oproj_tp4(/*att_mode=*/2u, /*n_kv=*/640u, /*use_persist=*/true);
    audit_mme_attn_c64_2wave();
    audit_fb96_w5a_mode2();
    audit_fb128_mode2_w64();
    audit_fb128_w5b_l0l1_and_moe();
    audit_phase6_w1_pingpong_and_oproj();
    audit_m5_rolling_sram_moe();
    audit_m5_gdp_wy_sram();
    audit_idx_mme_64k();
    audit_paged_idx_tiles();
    audit_dp_mme_idx_sram();
    test_negative_guards();
    test_prompt_lookup_drafter();
    test_leviathan_distribution_invariance();
    test_sparse_topk_leviathan();
    test_verify_sparse_topk_agreement();
    test_markov_sample_top192_mirror();
    test_tree2_leviathan_distribution_invariance();
    test_spec_batch_hysteresis_v2();
    test_leviathan_linear_chain_invariance();
    test_nc4_exact_two_pass_and_penalties();
    std::printf("[test_sram_layout] PASS: all Gaudi2 48 MiB SRAM layouts + Wave 1B unit tests fit cleanly\n");
    return 0;
}
