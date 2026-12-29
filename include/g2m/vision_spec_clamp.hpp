// SPDX-License-Identifier: Apache-2.0
// Layer 2: Single-source-of-truth (SSOT) vision token budget clamping & HBM arena bounds validation.
// Model-agnostic pure header (zero SynapseAI / model-specific dependencies).
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>

namespace g2m {

inline constexpr int kVisionMinMaxTokens = 64;
inline constexpr uint32_t kVisionDefaultMaxLlmTokens = 1024u;

// Single pure-function SSOT clamping requested image max_n_token into [64, tower_max_llm_tokens].
// Uses int64_t so large JSON integers never truncate/wrap on 32-bit int conversion.
// Non-positive requests default to tower_max_llm_tokens (at least kVisionMinMaxTokens).
[[nodiscard]] constexpr int clamp_vision_max_tokens(
    int64_t requested,
    uint32_t tower_max_llm_tokens = kVisionDefaultMaxLlmTokens) noexcept {
    const int64_t hi = (tower_max_llm_tokens >= uint32_t(kVisionMinMaxTokens) &&
                        tower_max_llm_tokens <= uint32_t(std::numeric_limits<int>::max()))
                           ? int64_t(tower_max_llm_tokens)
                           : int64_t(kVisionDefaultMaxLlmTokens);
    if (requested <= 0) return int(hi);
    return int(std::clamp<int64_t>(requested, int64_t(kVisionMinMaxTokens), hi));
}

// Unsigned 64-bit companion for JSON unsigned integers > INT64_MAX (avoids signed wraparound).
[[nodiscard]] constexpr int clamp_vision_max_tokens_u64(
    uint64_t requested,
    uint32_t tower_max_llm_tokens = kVisionDefaultMaxLlmTokens) noexcept {
    const uint64_t hi = (tower_max_llm_tokens >= uint32_t(kVisionMinMaxTokens) &&
                         tower_max_llm_tokens <= uint32_t(std::numeric_limits<int>::max()))
                            ? uint64_t(tower_max_llm_tokens)
                            : uint64_t(kVisionDefaultMaxLlmTokens);
    if (requested == 0ull) return int(hi);
    return int(std::clamp<uint64_t>(requested, uint64_t(kVisionMinMaxTokens), hi));
}

// Computes aligner padded token count (64 if n_llm <= 64, else ceil(n_llm / 256) * 256).
[[nodiscard]] constexpr uint32_t compute_vision_llm_pad(uint32_t n_llm) noexcept {
    if (n_llm == 0u) return 0u;
    const uint32_t m_llm = (n_llm <= 64u) ? 64u : 256u;
    return ((n_llm + m_llm - 1u) / m_llm) * m_llm;
}

// Fail-closed HBM arena bounds check shared by VisionTowerRunner::Impl::encode_chunk_hpu and CPU L0 tests.
// Rejects any frame whose ViT patch count or aligner padded LLM token count exceeds the tower arena spec.
[[nodiscard]] inline bool validate_vision_tower_frame_bounds(
    uint32_t n_vit,
    uint32_t n_pad,
    uint32_t n_llm_h,
    uint32_t n_llm_w,
    uint32_t max_vit_tokens,
    uint32_t max_llm_tokens,
    std::string& err) {
    if (n_vit == 0u || n_vit > max_vit_tokens || n_pad == 0u || n_pad > max_vit_tokens ||
        n_pad < n_vit || (n_pad != 128u && (n_pad % 256u) != 0u)) {
        err = "frame ViT token count out of arena bounds (n_vit=" + std::to_string(n_vit) +
              ", n_pad=" + std::to_string(n_pad) + ", max_vit_tokens=" + std::to_string(max_vit_tokens) + ")";
        return false;
    }
    const uint64_t n_llm64 = uint64_t(n_llm_h) * uint64_t(n_llm_w);
    if (n_llm64 == 0ull || n_llm64 > uint64_t(max_llm_tokens)) {
        err = "frame LLM grid exceeds tower ceiling (n_llm=" + std::to_string(n_llm64) +
              ", max_llm_tokens=" + std::to_string(max_llm_tokens) + ")";
        return false;
    }
    const uint32_t n_llm_pad = compute_vision_llm_pad(uint32_t(n_llm64));
    if (n_llm_pad > max_llm_tokens) {
        err = "frame aligner n_llm_pad exceeds HBM arena bound (n_llm=" + std::to_string(n_llm64) +
              ", n_llm_pad=" + std::to_string(n_llm_pad) +
              ", max_llm_tokens=" + std::to_string(max_llm_tokens) + ")";
        return false;
    }
    err.clear();
    return true;
}

}  // namespace g2m
