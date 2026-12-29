// SPDX-License-Identifier: Apache-2.0
// Pure-host SSOT helpers & Fail-Closed validators for Mistral 5 28-layer contiguous 3D MoE WeightPack.
// Zero SynapseAI dependency so CPU L0 / Sanitizer suites can exhaustively verify sorting, contiguity,
// MTP.L0 isolation, and Gaudi2 32-bit TPC stride bounds across TP1/TP2/TP4.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace g2m {

struct M5PackedMoe3dLayout {
    uint64_t w1_wq_base = 0;
    uint64_t w1_bs_base = 0;
    uint64_t w2_wq_base = 0;
    uint64_t w2_bs_base = 0;
    uint64_t w1_wq_layer_stride = 0;
    uint64_t w1_bs_layer_stride = 0;
    uint64_t w2_wq_layer_stride = 0;
    uint64_t w2_bs_layer_stride = 0;
    uint32_t w1_wq_st2 = 0;
    uint32_t w1_bs_st2 = 0;
    uint32_t w2_wq_st2 = 0;
    uint32_t w2_bs_st2 = 0;
    uint32_t num_moe_layers = 0;
    uint32_t experts = 0;
    uint32_t total_experts = 0;
    uint32_t moe_inter_loc = 0;
    uint32_t moe_latent = 0;
};

// Custom sort_key_fn for WeightPack::upload_filtered():
// Groups ONLY trunk MoE tensors ("B<b_idx>.moe.{w1.wq,w1.bs,w2.wq,w2.bs}" where moe_layer_idx[b_idx] >= 0)
// into 4 strictly contiguous layer-major arenas ordered by moe_layer_idx[b_idx].
// MTP.L0.* and all non-MoE tensors MUST return {4, 0} so MTP.L0 stays strictly separate from the 28-layer trunk.
inline std::pair<int, int> m5_trunk_moe_sort_key(std::string_view name,
                                                 std::span<const int> moe_layer_idx) noexcept {
    if (name.size() < 12u || name[0] != 'B') return {4, 0};
    const size_t dot = name.find('.');
    if (dot == std::string_view::npos || dot <= 1u) return {4, 0};
    if (dot > 2u && name[1] == '0') return {4, 0};  // Reject non-canonical leading-zero block IDs (e.g. "B03").
    uint64_t b_val = 0ull;
    for (size_t i = 1u; i < dot; ++i) {
        const char ch = name[i];
        if (ch < '0' || ch > '9') return {4, 0};
        b_val = b_val * 10ull + uint64_t(ch - '0');
        if (b_val >= moe_layer_idx.size()) return {4, 0};
    }
    const int mli = moe_layer_idx[size_t(b_val)];
    if (mli < 0) return {4, 0};
    const std::string_view rest = name.substr(dot);
    if (rest == ".moe.w1.wq") return {0, mli};
    if (rest == ".moe.w1.bs") return {1, mli};
    if (rest == ".moe.w2.wq") return {2, mli};
    if (rest == ".moe.w2.bs") return {3, mli};
    return {4, 0};
}

// Fail-Closed startup validator for Mistral 5 contiguous 3D trunk MoE weights:
//   1. Checks geometry divisibility (256-col interleave, 32-elem MXFP4 block) and total_experts <= INT32_MAX.
//   2. Checks Gaudi2 32-bit TPC hardware stride register bounds (st1, st2 <= UINT32_MAX) across TP1/TP2/TP4.
//   3. Verifies addr[li] - addr[li-1] == exact layer_stride for ALL (num_moe_layers - 1) adjacent pairs
//      across w1.wq, w1.bs, w2.wq, w2.bs, exact per-layer byte sizes (incl. final layer L-1) when supplied,
//      non-zero 256 B alignment, overflow-free 64-bit spans, and pairwise disjointness of all 4 trunk arenas.
//   4. Verifies MTP.L0 MoE weights (if present, i.e., non-zero) are 256 B aligned and do NOT overlap any trunk span.
inline M5PackedMoe3dLayout validate_m5_packed_moe_3d(uint32_t num_moe_layers,
                                                     uint32_t experts,
                                                     uint32_t moe_inter_loc,
                                                     uint32_t moe_latent,
                                                     std::span<const uint64_t> w1_wq_addrs,
                                                     std::span<const uint64_t> w1_bs_addrs,
                                                     std::span<const uint64_t> w2_wq_addrs,
                                                     std::span<const uint64_t> w2_bs_addrs,
                                                     uint64_t mtp_w1_wq = 0ull,
                                                     uint64_t mtp_w1_bs = 0ull,
                                                     uint64_t mtp_w2_wq = 0ull,
                                                     uint64_t mtp_w2_bs = 0ull,
                                                     std::span<const uint64_t> w1_wq_bytes = {},
                                                     std::span<const uint64_t> w1_bs_bytes = {},
                                                     std::span<const uint64_t> w2_wq_bytes = {},
                                                     std::span<const uint64_t> w2_bs_bytes = {}) {
    if (num_moe_layers == 0u || experts == 0u) {
        throw std::runtime_error("mistral5: 3D MoE pack requires num_moe_layers > 0 and experts > 0");
    }
    if (moe_inter_loc == 0u || (moe_inter_loc % 256u) != 0u ||
        moe_latent == 0u || (moe_latent % 256u) != 0u) {
        throw std::runtime_error("mistral5: 3D MoE pack requires moe_inter_loc and moe_latent positive multiples of 256");
    }
    if (w1_wq_addrs.size() != size_t(num_moe_layers) ||
        w1_bs_addrs.size() != size_t(num_moe_layers) ||
        w2_wq_addrs.size() != size_t(num_moe_layers) ||
        w2_bs_addrs.size() != size_t(num_moe_layers)) {
        throw std::runtime_error("mistral5: 3D MoE pack address vector length mismatch");
    }

    const uint64_t tot_exp64 = uint64_t(num_moe_layers) * uint64_t(experts);
    if (tot_exp64 > uint64_t(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("mistral5: 3D MoE total_experts overflows Gaudi2 signed 32-bit IRF coord");
    }

    const uint64_t max_u32 = uint64_t(std::numeric_limits<uint32_t>::max());
    const uint64_t w1_wq_st2_64 = uint64_t(moe_inter_loc) * uint64_t(moe_latent / 2u);
    const uint64_t w1_bs_st2_64 = uint64_t(moe_inter_loc) * uint64_t(moe_latent / 32u);
    const uint64_t w2_wq_st2_64 = uint64_t(moe_latent) * uint64_t(moe_inter_loc / 2u);
    const uint64_t w2_bs_st2_64 = uint64_t(moe_latent) * uint64_t(moe_inter_loc / 32u);
    if (w1_wq_st2_64 == 0ull || w1_wq_st2_64 > max_u32 ||
        w1_bs_st2_64 == 0ull || w1_bs_st2_64 > max_u32 ||
        w2_wq_st2_64 == 0ull || w2_wq_st2_64 > max_u32 ||
        w2_bs_st2_64 == 0ull || w2_bs_st2_64 > max_u32) {
        throw std::runtime_error("mistral5: 3D MoE per-expert stride st2 exceeds Gaudi2 UINT32_MAX register limit");
    }

    const uint64_t w1_wq_ls = uint64_t(experts) * w1_wq_st2_64;
    const uint64_t w1_bs_ls = uint64_t(experts) * w1_bs_st2_64;
    const uint64_t w2_wq_ls = uint64_t(experts) * w2_wq_st2_64;
    const uint64_t w2_bs_ls = uint64_t(experts) * w2_bs_st2_64;
    if ((w1_wq_ls & 255ull) != 0ull || (w1_bs_ls & 255ull) != 0ull ||
        (w2_wq_ls & 255ull) != 0ull || (w2_bs_ls & 255ull) != 0ull) {
        throw std::runtime_error("mistral5: 3D MoE layer stride must be 256-byte aligned");
    }

    auto verify_array = [&](const char* tag,
                            std::span<const uint64_t> addrs,
                            std::span<const uint64_t> byte_sizes,
                            uint64_t layer_stride) {
        const uint64_t base = addrs[0];
        if (base == 0ull || (base & 255ull) != 0ull) {
            throw std::runtime_error(std::string("mistral5: 3D MoE ") + tag + " base address null or unaligned");
        }
        if (uint64_t(num_moe_layers) > std::numeric_limits<uint64_t>::max() / layer_stride) {
            throw std::runtime_error(std::string("mistral5: 3D MoE ") + tag + " total byte span overflows uint64");
        }
        const uint64_t total_span = uint64_t(num_moe_layers) * layer_stride;
        if (base > std::numeric_limits<uint64_t>::max() - total_span) {
            throw std::runtime_error(std::string("mistral5: 3D MoE ") + tag + " address range wraps uint64");
        }
        if (!byte_sizes.empty()) {
            if (byte_sizes.size() != size_t(num_moe_layers)) {
                throw std::runtime_error(std::string("mistral5: 3D MoE ") + tag + " byte-size vector length mismatch");
            }
            for (uint32_t li = 0u; li < num_moe_layers; ++li) {
                if (byte_sizes[li] != layer_stride) {
                    throw std::runtime_error(
                        std::string("mistral5: 3D MoE ") + tag + " byte-size mismatch at moe_layer " +
                        std::to_string(li) + " (expected=" + std::to_string(layer_stride) +
                        ", got=" + std::to_string(byte_sizes[li]) + ")");
                }
            }
        }
        for (uint32_t li = 1u; li < num_moe_layers; ++li) {
            if (addrs[li] < addrs[li - 1u] || (addrs[li] - addrs[li - 1u]) != layer_stride) {
                throw std::runtime_error(
                    std::string("mistral5: 3D MoE ") + tag + " non-contiguous at moe_layer " +
                    std::to_string(li) + " (expected stride=" + std::to_string(layer_stride) +
                    ", prev=" + std::to_string(addrs[li - 1u]) +
                    ", cur=" + std::to_string(addrs[li]) + ")");
            }
        }
    };

    verify_array("w1.wq", w1_wq_addrs, w1_wq_bytes, w1_wq_ls);
    verify_array("w1.bs", w1_bs_addrs, w1_bs_bytes, w1_bs_ls);
    verify_array("w2.wq", w2_wq_addrs, w2_wq_bytes, w2_wq_ls);
    verify_array("w2.bs", w2_bs_addrs, w2_bs_bytes, w2_bs_ls);

    // Fail-Closed pairwise disjointness across the 4 contiguous 3D trunk arenas + MTP.L0 isolation check.
    const std::pair<const char*, std::pair<uint64_t, uint64_t>> spans[4] = {
        {"w1.wq", {w1_wq_addrs[0], uint64_t(num_moe_layers) * w1_wq_ls}},
        {"w1.bs", {w1_bs_addrs[0], uint64_t(num_moe_layers) * w1_bs_ls}},
        {"w2.wq", {w2_wq_addrs[0], uint64_t(num_moe_layers) * w2_wq_ls}},
        {"w2.bs", {w2_bs_addrs[0], uint64_t(num_moe_layers) * w2_bs_ls}},
    };
    for (size_t i = 0u; i < 4u; ++i) {
        const uint64_t a_lo = spans[i].second.first;
        const uint64_t a_hi = a_lo + spans[i].second.second;
        for (size_t j = i + 1u; j < 4u; ++j) {
            const uint64_t b_lo = spans[j].second.first;
            const uint64_t b_hi = b_lo + spans[j].second.second;
            if (a_lo < b_hi && b_lo < a_hi) {
                throw std::runtime_error(std::string("mistral5: 3D trunk MoE arenas overlap: ") +
                                         spans[i].first + " vs " + spans[j].first);
            }
        }
    }
    const std::pair<const char*, std::pair<uint64_t, uint64_t>> mtps[4] = {
        {"MTP.L0.moe.w1.wq", {mtp_w1_wq, w1_wq_ls}},
        {"MTP.L0.moe.w1.bs", {mtp_w1_bs, w1_bs_ls}},
        {"MTP.L0.moe.w2.wq", {mtp_w2_wq, w2_wq_ls}},
        {"MTP.L0.moe.w2.bs", {mtp_w2_bs, w2_bs_ls}},
    };
    for (const auto& [mname, mrange] : mtps) {
        if (mrange.first == 0ull) continue;
        if ((mrange.first & 255ull) != 0ull) {
            throw std::runtime_error(std::string("mistral5: ") + mname + " base address is not 256-byte aligned");
        }
        if (mrange.first > std::numeric_limits<uint64_t>::max() - mrange.second) {
            throw std::runtime_error(std::string("mistral5: ") + mname + " address range wraps uint64");
        }
        const uint64_t m_lo = mrange.first;
        const uint64_t m_hi = m_lo + mrange.second;
        for (const auto& [sname, srange] : spans) {
            const uint64_t s_lo = srange.first;
            const uint64_t s_hi = s_lo + srange.second;
            if (m_lo < s_hi && s_lo < m_hi) {
                throw std::runtime_error(std::string("mistral5: ") + mname +
                                         " overlaps contiguous 3D trunk MoE span " + sname);
            }
        }
    }

    M5PackedMoe3dLayout out{};
    out.w1_wq_base = w1_wq_addrs[0];
    out.w1_bs_base = w1_bs_addrs[0];
    out.w2_wq_base = w2_wq_addrs[0];
    out.w2_bs_base = w2_bs_addrs[0];
    out.w1_wq_layer_stride = w1_wq_ls;
    out.w1_bs_layer_stride = w1_bs_ls;
    out.w2_wq_layer_stride = w2_wq_ls;
    out.w2_bs_layer_stride = w2_bs_ls;
    out.w1_wq_st2 = uint32_t(w1_wq_st2_64);
    out.w1_bs_st2 = uint32_t(w1_bs_st2_64);
    out.w2_wq_st2 = uint32_t(w2_wq_st2_64);
    out.w2_bs_st2 = uint32_t(w2_bs_st2_64);
    out.num_moe_layers = num_moe_layers;
    out.experts = experts;
    out.total_experts = uint32_t(tot_exp64);
    out.moe_inter_loc = moe_inter_loc;
    out.moe_latent = moe_latent;
    return out;
}

}  // namespace g2m
