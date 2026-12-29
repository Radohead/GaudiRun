// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "g2m/dtype.hpp"

namespace g2m::ops {

inline constexpr uint32_t kDeltaWyChunkSize = 64u;

enum class DeltaDecayMode : uint8_t {
  Scalar = 0,  // GDN: log_decay [num_tokens, num_v_heads] FP32 (uniform decay across K)
  PerKey = 1,  // KDA: log_decay [num_tokens, num_v_heads, head_k_dim] FP32 (per-K decay)
};

struct DeltaRuleConfig {
  uint32_t num_k_heads = 0;         // H_k (>= 1; requires num_v_heads % num_k_heads == 0)
  uint32_t num_v_heads = 0;         // H_v (>= 1)
  uint32_t head_k_dim = 128;        // K in [1, 128] (WY prefill requires K >= 8 && K % 8 == 0)
  uint32_t head_v_dim = 128;        // V (>= 1)
  uint32_t num_slots = 0;           // Total slots in ssm_state pool
  DeltaDecayMode decay_mode = DeltaDecayMode::Scalar;
  DType state_dtype = DType::F32;  // FP32 or BF16
  bool l2_norm_qk = true;           // L2-normalize q and k with eps = 1e-6
  std::optional<float> q_scale{};   // Unset => 1 / sqrt(head_k_dim); explicit 0.0f scales by 0
  int32_t pad_slot_id = -1;         // Sentinel slot ID skipped cleanly (state untouched, out=0)
};

// Lifetime-reused 256B-aligned SRAM scratch layout for Scalar WY Chunked Prefill (C = 64):
//   Persistent (MME-scan mode only, across all chunk stripes):
//     s_f32 [H_v, V, K] FP32, s_bf16 [H_v, V, K] BF16 (zero HBM state roundtrips across chunks!)
//   Region P (Stages 1..5) : q_gamma (in-place -> q_eff_f32), k_tilde, gate_meta
//   Region Q (Stages 1..4a): v_bf16, k_bf16, seq_meta, l_beta, l_beta_g
//            (Stages 4b..5): o_intra_f32 (overlays Region Q after GEMMs #3/#4 finish)
//   Region R (Stages 1..3) : q_bf16, kkt_f32, qkt_f32
//            (Stages 4a..5): w_bf16, u_bf16 (overlays Region R after solve64 finishes)
//   Region S (Stages 3..4b): a_causal, neg_a_causal
//            (Stage 5 MME) : q_eff_bf16, kt_bf16, ws_f32, d_t_bf16 (overlays Region S!)
struct DeltaWySramLayout {
  // Persistent SRAM state (use_mme_scan == true only)
  size_t s_f32_off = 0;        // [hv_cnt, V, K] FP32
  size_t s_bf16_off = 0;       // [hv_cnt, V, K] BF16

  // Region P
  size_t q_gamma_off = 0;      // [B_hv, 64, K] FP32 (updated in-place by GEMM #6 -> q_eff_f32)
  size_t k_tilde_off = 0;      // [B_hv, 64, K] FP32
  size_t gate_meta_off = 0;    // [B_hv, 4, 64] FP32

  // Region Q (overlay)
  size_t v_bf16_off = 0;       // [B_hv, 64, V] BF16
  size_t k_bf16_off = 0;       // [B_hk, 64, K] BF16
  size_t seq_meta_off = 0;     // [C_s, 64] INT32
  size_t l_beta_off = 0;       // [B_hv, 64, 64] BF16
  size_t l_beta_g_off = 0;     // [B_hv, 64, 64] BF16
  size_t o_intra_off = 0;      // [B_hv, 64, V] FP32 (reuses Region Q starting at v_bf16_off)

  // Region R (overlay)
  size_t q_bf16_off = 0;       // [B_hk, 64, K] BF16
  size_t kkt_off = 0;          // [B_hk, 64, 64] FP32
  size_t qkt_off = 0;          // [B_hk, 64, 64] FP32
  size_t w_bf16_off = 0;       // [B_hv, 64, K] BF16 (reuses Region R starting at q_bf16_off)
  size_t u_bf16_off = 0;       // [B_hv, 64, V] BF16

  // Region S (overlay in MME-scan mode)
  size_t a_causal_off = 0;     // [B_hv, 64, 64] BF16
  size_t neg_a_causal_off = 0; // [B_hv, 64, 64] BF16
  size_t q_eff_bf16_off = 0;   // [hv_cnt, 64, K] BF16 (reuses Region S in Stage 5 MME-scan)
  size_t kt_bf16_off = 0;      // [hv_cnt, 64, K] BF16
  size_t ws_f32_off = 0;       // [hv_cnt, 64, V] FP32
  size_t d_t_bf16_off = 0;     // [hv_cnt, V, 64] BF16

  size_t total_bytes = 0;
};

// Pure-host planner for 48 MiB SRAM + 2xMME Scalar WY Chunked Prefill (C = 64).
// Selects MME-accelerated inter-chunk scan with SRAM-resident FP32 state (`use_mme_scan = true`)
// for single-sequence prefill (`batch_size == 1`) whenever all heads + state fit in SRAM and
// graph op budgets (0 intermediate HBM state roundtrips even at T=4096/16384), and falls back
// cleanly to VRF-resident varlen TPC scan (`use_mme_scan = false`) for multi-sequence packed
// varlen (`batch_size > 1`) or tight SRAM budgets.
struct DeltaRulePlan {
  DeltaRuleConfig cfg{};
  uint32_t num_tokens = 0;
  uint32_t batch_size = 0;
  uint32_t gqa_ratio = 1;
  uint32_t num_chunks = 0;
  bool use_mme_scan = false;

  uint32_t stripe_k_heads = 0;
  uint32_t stripe_v_heads = 0;
  uint32_t stripe_chunks = 0;
  uint32_t num_head_stripes = 0;
  uint32_t num_chunk_stripes = 0;
  uint32_t total_stripes = 0;

  size_t sram_workspace_bytes = 0;
  size_t total_tpc_ops = 0;
  size_t total_mme_ops = 0;
  bool fits_graph_budget = false;

  DeltaWySramLayout layout{};

  [[nodiscard]] static DeltaRulePlan plan(const DeltaRuleConfig& cfg,
                            uint32_t num_tokens,
                            uint32_t batch_size,
                            size_t sram_capacity_bytes = 48ull * 1024ull * 1024ull);
};

}  // namespace g2m::ops
