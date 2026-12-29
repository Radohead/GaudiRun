// SPDX-License-Identifier: Apache-2.0
// Pure-host Cauchy-Schwarz error-bound certification helpers for two-stage FP8/BF16 lm_head (BoundedW8A8).
// Guarantee: for y_j = <x, w_j> approximated by y_hat_j = <x_hat, w_hat_j>,
//   |y_j - y_hat_j| <= ||x - x_hat||_2 * ||w_j||_2 + ||x_hat||_2 * ||w_j - w_hat_j||_2 <= eps_row.
// If max_exact > max_unselected_fp8 + eps_row (all finite), NO unrescored vocabulary row can beat
// the rescored BF16 winner, proving exact argmax equivalence to full BF16 lm_head.
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace g2m {

// Bit flag OR'd into dfly_out_toks[b] by dsv41_dfly_cand_lmhead mode 4 when a row fails BoundedW8A8 certification.
// Valid vocab IDs are in [0, 129279] << 0x40000000, so this bit is strictly disjoint from all token IDs.
inline constexpr int32_t kLmHeadUncertifiedFlag = 0x40000000;
inline constexpr float kBoundedW8A8FailClosedErr = 1.0e30f;

struct BoundedW8A8WeightStats {
    float w_max_l2 = 0.0f;
    float w_err_max_l2 = 0.0f;
    bool valid = false;
};

[[nodiscard]] inline float compute_bounded_w8a8_row_error(
    float x_err_l2, float x_hat_l2, float w_max_l2, float w_err_max_l2) noexcept {
    if (!std::isfinite(x_err_l2) || !std::isfinite(x_hat_l2) ||
        !std::isfinite(w_max_l2) || !std::isfinite(w_err_max_l2) ||
        x_err_l2 < 0.0f || x_hat_l2 < 0.0f ||
        w_max_l2 < 0.0f || w_err_max_l2 < 0.0f) {
        return kBoundedW8A8FailClosedErr;
    }
    const double bound = (double(x_err_l2) * double(w_max_l2) +
                          double(x_hat_l2) * double(w_err_max_l2)) *
                             1.00001 +
                         1.0e-5;
    if (!std::isfinite(bound) || bound >= double(kBoundedW8A8FailClosedErr)) {
        return kBoundedW8A8FailClosedErr;
    }
    return static_cast<float>(bound);
}

[[nodiscard]] inline bool is_bounded_w8a8_row_certified(
    float best_exact_logit, float max_unselected_fp8_logit, float row_error_bound) noexcept {
    if (!std::isfinite(best_exact_logit) ||
        !std::isfinite(max_unselected_fp8_logit) ||
        !std::isfinite(row_error_bound) ||
        row_error_bound < 0.0f ||
        row_error_bound >= kBoundedW8A8FailClosedErr * 0.5f) {
        return false;
    }
    return double(best_exact_logit) > double(max_unselected_fp8_logit) + double(row_error_bound);
}

// Returns true iff raw_tok carries kLmHeadUncertifiedFlag or is an invalid negative/sentinel value.
[[nodiscard]] inline bool lmhead_token_needs_bf16_fallback(int32_t raw_tok) noexcept {
    if (raw_tok < 0) return true;
    return (raw_tok & kLmHeadUncertifiedFlag) != 0;
}

[[nodiscard]] inline int32_t strip_lmhead_uncertified_flag(int32_t raw_tok) noexcept {
    return (raw_tok >= 0) ? (raw_tok & ~kLmHeadUncertifiedFlag) : raw_tok;
}

// P1-11: fail-closed scratch row bounds guard protecting both argmax and logits row buffers
// in BoundedW8A8 BF16 fallback (single pure SSOT shared by Dsv41Engine and CPU L0 tests).
inline void validate_bounded_lmhead_fallback_row(int row_idx, int argmax_max_slots) {
    if (argmax_max_slots <= 0 || row_idx < 0 || row_idx >= argmax_max_slots) {
        throw std::runtime_error(
            "dsv41: BoundedW8A8 BF16 fallback row index out of bounds (b=" +
            std::to_string(row_idx) + ", argmax_max_slots=" +
            std::to_string(argmax_max_slots) + ")");
    }
}

}  // namespace g2m