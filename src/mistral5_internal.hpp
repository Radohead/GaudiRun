// SPDX-License-Identifier: Apache-2.0
// Internal shared helpers for Mistral 5 Nano engine translation units.
// ZERO dependencies on g2m_dsv41 or g2m_tpc_dsv41.
#pragma once

#include "g2m/mistral5_engine.hpp"
#include "g2m/plan_builder.hpp"
#include "g2m/sram_layout.hpp"

#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace g2m::m5_detail {

inline uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline std::string m5_mme_name(uint32_t T, const char* op) {
    return "m5_t" + std::to_string(T) + "_" + op;
}

inline std::string m5_mme_sharded(int tp_world, uint32_t T, const char* op) {
    if (tp_world == 1) return "m5_t" + std::to_string(T) + "_" + op;
    return "m5_tp" + std::to_string(tp_world) + "_t" + std::to_string(T) + "_" + op;
}

inline std::string m5_mme_mqa_attn(int tp_world, const char* kind, uint32_t Sb) {
    if (tp_world == 1) return std::string("m5_d1_mqa_") + kind + "_" + std::to_string(Sb);
    return "m5_tp" + std::to_string(tp_world) + "_d1_mqa_" + kind + "_" + std::to_string(Sb);
}

// Wave V2.1b: 3D batched MQA QK/PV template names (B tokens in one MME activation).
inline std::string m5_mme_mqa_attn_batched(int tp_world, uint32_t B, const char* kind, uint32_t Sb) {
    if (tp_world == 1) return "m5_d" + std::to_string(B) + "_mqa_" + kind + "_" + std::to_string(Sb);
    return "m5_tp" + std::to_string(tp_world) + "_d" + std::to_string(B) + "_mqa_" + kind + "_" + std::to_string(Sb);
}

inline std::string m5_mme_mqa_pf_attn(int tp_world, const char* kind, uint32_t Sb) {
    if (tp_world == 1) return std::string("m5_t32_mqa_") + kind + "_" + std::to_string(Sb);
    return "m5_tp" + std::to_string(tp_world) + "_t32_mqa_" + kind + "_" + std::to_string(Sb);
}

inline std::string m5_mme_wy(uint32_t B, const char* op) {
    return "m5_wy_b" + std::to_string(B) + "_" + op;
}

struct M5GdpWySramLayout {
    uint64_t g_beta_f32 = 0;
    uint64_t q_gam_bf16 = 0;
    uint64_t m_qk_bf16 = 0;
    uint64_t w_bf16 = 0;
    uint64_t u0_f32 = 0;
    uint64_t u_t_bf16 = 0;
    uint64_t y_inter_f32 = 0;
    uint64_t k_end_bf16 = 0;
    uint64_t y_intra_f32 = 0;
    std::array<uint64_t, 2> s_f32{};
    uint64_t s_bf16 = 0;
    uint64_t p_f32 = 0;
    uint64_t ds_f32 = 0;
    // Wave P5.2b Variant S overlays (strictly lifetime-disjoint, +0 B SRAM).
    uint64_t db_act_f32 = 0;
    uint64_t wy_t_a = 0;
    uint64_t wy_t_b = 0;
    uint64_t wy_mat_a = 0;
    uint64_t wy_mat_o = 0;
    uint64_t wy_mat_z = 0;
    uint64_t wy_mat_r = 0;
    uint64_t peak_bytes = 0;
};

inline M5GdpWySramLayout compute_m5_gdp_wy_sram(uint32_t H_loc, uint32_t T,
                                                uint64_t sram_base, uint64_t sram_limit) {
    if (T == 0u || (T % 16u) != 0u) {
        throw std::invalid_argument("m5_gdp_wy: T must be a positive multiple of 16");
    }
    const uint64_t N_c = uint64_t(T / 16u);
    const uint64_t H = uint64_t(H_loc);
    const uint64_t B_tot = N_c * H;
    SramBumpAllocator sram(sram_limit);
    M5GdpWySramLayout l{};
    l.g_beta_f32  = sram.alloc("wy_g_beta_f32",  B_tot * 768ull,   4096ull);
    l.q_gam_bf16  = sram.alloc("wy_q_gam_bf16",  B_tot * 4096ull,  4096ull);
    l.m_qk_bf16   = sram.alloc("wy_m_qk_bf16",   B_tot * 1536ull,  4096ull);
    l.w_bf16      = sram.alloc("wy_w_bf16",      B_tot * 12288ull, 4096ull);
    l.u0_f32      = sram.alloc("wy_u0_f32",      B_tot * 12288ull, 4096ull);
    l.u_t_bf16    = sram.alloc("wy_u_t_bf16",    B_tot * 6144ull,  4096ull);
    l.y_inter_f32 = sram.alloc("wy_y_inter_f32", B_tot * 4096ull,  4096ull);
    l.k_end_bf16  = sram.alloc("wy_k_end_bf16",  B_tot * 12288ull, 4096ull);
    l.y_intra_f32 = sram.alloc("wy_y_intra_f32", B_tot * 4096ull,  4096ull);
    l.s_f32[0]    = sram.alloc("wy_s_f32_0",     H * 32768ull,     4096ull);
    l.s_f32[1]    = sram.alloc("wy_s_f32_1",     H * 32768ull,     4096ull);
    l.s_bf16      = sram.alloc("wy_s_bf16",      H * 16384ull,     4096ull);
    l.p_f32       = sram.alloc("wy_p_f32",       H * 12288ull,     4096ull);
    l.ds_f32      = sram.alloc("wy_ds_f32",      H * 32768ull,     4096ull);
    sram.assert_no_overlap("m5_gdp_wy");
    l.peak_bytes = sram.peak();

    const uint64_t mat_bytes = B_tot * 4608ull;  // [48, 48, B_tot] BF16
    if (l.u0_f32 != l.w_bf16 + B_tot * 12288ull ||
        5ull * mat_bytes > 2ull * B_tot * 12288ull ||
        mat_bytes > B_tot * 6144ull ||
        N_c * 8192ull > B_tot * 4096ull) {
        throw std::logic_error("m5_gdp_wy: Variant S overlay bounds mismatch");
    }
    l.db_act_f32  = sram_base + l.y_inter_f32;
    l.wy_t_a      = sram_base + l.u_t_bf16;
    l.wy_t_b      = sram_base + l.w_bf16 + 0ull * mat_bytes;
    l.wy_mat_a    = sram_base + l.w_bf16 + 1ull * mat_bytes;
    l.wy_mat_o    = sram_base + l.w_bf16 + 2ull * mat_bytes;
    l.wy_mat_z    = sram_base + l.w_bf16 + 3ull * mat_bytes;
    l.wy_mat_r    = sram_base + l.w_bf16 + 4ull * mat_bytes;
    l.g_beta_f32  += sram_base;
    l.q_gam_bf16  += sram_base;
    l.m_qk_bf16   += sram_base;
    l.w_bf16      += sram_base;
    l.u0_f32      += sram_base;
    l.u_t_bf16    += sram_base;
    l.y_inter_f32 += sram_base;
    l.k_end_bf16  += sram_base;
    l.y_intra_f32 += sram_base;
    l.s_f32[0]    += sram_base;
    l.s_f32[1]    += sram_base;
    l.s_bf16      += sram_base;
    l.p_f32       += sram_base;
    l.ds_f32      += sram_base;
    return l;
}

inline uint32_t idx_tnz_stride(uint32_t S_cap) noexcept {
    const uint32_t tw = (S_cap + 4095u) >> 12;
    return tw < 64u ? 64u : ((tw + 63u) & ~63u);
}

// M5-P1.3: 4 MiB on-chip SRAM ping-pong double buffer for idx_sc -> idx_score.
// Each half is 2 MiB (exact fit for PF32 csz=4096 [4096*4*32*4B], T=4 csz<=32768, T=1 csz<=65536).
// Strictly lifetime-disjoint from GDP WY SRAM (GDP blocks only) and Rolling-SRAM MoE (MoE blocks only).
struct M5IdxSramPingPong {
    bool enabled = false;
    uint32_t max_pf32_chunk = 16384u;
    std::array<uint64_t, 2> buf{};
};

inline M5IdxSramPingPong compute_m5_idx_sram_pingpong(uint64_t sram_base, uint64_t sram_usable,
                                                      uint64_t fallback_hbm,
                                                      uint32_t pref_max_chunk = 4096u) noexcept {
    const uint64_t s0 = (sram_base + 4095ull) & ~4095ull;
    if (pref_max_chunk >= 16384u) {
        constexpr uint64_t kHalf16 = 8ull << 20;  // 8 MiB/half -> 16 MiB total (PF32 csz=16384)
        const uint64_t s1 = s0 + kHalf16;
        if (sram_base != 0ull && sram_usable >= (s1 - sram_base) + kHalf16) {
            return M5IdxSramPingPong{true, 16384u, {s0, s1}};
        }
    }
    if (pref_max_chunk >= 8192u) {
        constexpr uint64_t kHalf8 = 4ull << 20;  // 4 MiB/half -> 8 MiB total (PF32 csz=8192)
        const uint64_t s1 = s0 + kHalf8;
        if (sram_base != 0ull && sram_usable >= (s1 - sram_base) + kHalf8) {
            return M5IdxSramPingPong{true, 8192u, {s0, s1}};
        }
    }
    constexpr uint64_t kHalf4 = 2ull << 20;  // 2 MiB/half -> 4 MiB total (PF32 csz=4096)
    const uint64_t s1 = s0 + kHalf4;
    if (sram_base != 0ull && sram_usable >= (s1 - sram_base) + kHalf4) {
        return M5IdxSramPingPong{true, 4096u, {s0, s1}};
    }
    return M5IdxSramPingPong{false, 16384u, {fallback_hbm, fallback_hbm}};
}

// G6-B: On-chip SRAM layout for hoisted MQA indexer Q-norm + Dual-MME OUTER_LOOP idx_wq.
// Placed strictly above M5-P1.3's [0..16 MiB) ping-pong region:
//   iq_all    : [16..20 MiB) = 4 MiB (BF16 [512, T] for T <= 4096)
//   qin_pp[0] : [20..23 MiB) = 3 MiB (512-tok strip BF16 [3072, 512])
//   qin_pp[1] : [23..26 MiB) = 3 MiB (512-tok strip BF16 [3072, 512] ping-pong)
// Peak = 26 MiB << 44 MiB usable SRAM; strictly lifetime-disjoint from GDP WY & Rolling-SRAM MoE.
struct M5IdxIqSramLayout {
    bool enabled = false;
    uint64_t iq_all = 0;
    std::array<uint64_t, 2> qin_pp{};
};

inline M5IdxIqSramLayout compute_m5_idx_iq_sram(uint64_t sram_base, uint64_t sram_usable) noexcept {
    const uint64_t s0 = (sram_base + 4095ull) & ~4095ull;
    constexpr uint64_t kPpReserved = 16ull << 20;
    constexpr uint64_t kIqBytes    =  4ull << 20;
    constexpr uint64_t kQinStrip   =  3ull << 20;
    const uint64_t iq = s0 + kPpReserved;
    const uint64_t q0 = iq + kIqBytes;
    const uint64_t q1 = q0 + kQinStrip;
    if (sram_base != 0ull && sram_usable >= (q1 - sram_base) + kQinStrip) {
        return M5IdxIqSramLayout{true, iq, {q0, q1}};
    }
    return M5IdxIqSramLayout{false, 0ull, {0ull, 0ull}};
}

inline std::vector<uint32_t> m5_idx_chunks_capped(uint32_t avail, uint32_t max_chunk) {
    std::vector<uint32_t> cs;
    uint32_t rem = avail;
    while (rem > max_chunk) {
        cs.push_back(max_chunk);
        rem -= max_chunk;
    }
    if (rem <= 4096u || max_chunk <= 4096u) cs.push_back(4096u);
    else if (rem <= 8192u || max_chunk <= 8192u) cs.push_back(8192u);
    else if (rem <= 16384u || max_chunk <= 16384u) cs.push_back(16384u);
    else if (rem <= 32768u || max_chunk <= 32768u) cs.push_back(32768u);
    else cs.push_back(65536u);
    return cs;
}

inline std::string m5_mme_lmhead(int tp_world, uint32_t T) {
    if (tp_world <= 2) return "m5_t" + std::to_string(T) + "_lmhead_h";
    return "m5_tp4_t" + std::to_string(T) + "_lmhead";
}

inline uint32_t pad_decode_batch(uint32_t B) {
    if (B <= 1u) return 1u;
    if (B <= 2u) return 2u;
    if (B <= 4u) return 4u;
    return 8u;
}

inline uint32_t decode_bucket_idx(uint32_t T) {
    switch (T) {
        case 1u: return 0u;
        case 2u: return 1u;
        case 4u: return 2u;
        case 8u: return 3u;
        default: throw std::invalid_argument("mistral5: unsupported decode T (expected 1/2/4/8)");
    }
}

inline uint32_t mqa_bkt_idx(uint32_t Sb) {
    switch (Sb) {
        case 256u: return 0u;
        case 512u: return 1u;
        case 1024u: return 2u;
        case 2048u: return 3u;
        default: throw std::invalid_argument("mistral5: unsupported MQA bucket");
    }
}

}  // namespace g2m::m5_detail
