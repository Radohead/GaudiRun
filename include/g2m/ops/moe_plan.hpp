// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <cstdint>

#include "g2m/dtype.hpp"

namespace g2m::ops {

enum class MoeQuantMode : uint8_t {
  BF16 = 0,          // Canonical {2*I, H, E_local} & {H, I, E_local} BF16 weights
  // Canonical FP8_143 weights + 128x128 FP32 block scales:
  //   - VpuStreaming (decode): W8A32 FP32 accumulation on 24xTPC (independent per-128x128 scales)
  //   - HybridMme (prefill)  : Zero-BF16 W8A8_E4M3 on native FP8_143 2xMME + 24-core Virtual-Tile
  //                            with single-column FP32 col_scale = max_kb |w_scale| (overflow/DAZ-
  //                            immune split-exponent rescaling across full normal FP32 scales,
  //                            single-rounding E4M3 activation quantization; K-blocks with
  //                            |s| / col_scale below IEEE-143 subnormal 2^-9 quantize to 0).
  BlockFP8_128 = 1,
  // Canonical OCP MXFP4 {N/2, K, E_local} u8 + {N, K/32, E_local} u8 E8M0 scales.
  // Zero-BF16 W4A8_E4M3 execution (FP8_143 MME + 256-lane FP8 VPU + FP32 accumulation) with
  // single-rounding IEEE-143 activation quantization and overflow/DAZ-immune split scaling:
  //   - VpuStreaming (decode / overflow): full 254-octave per-32-K group E8M0 dynamic range
  //     (u in [0..254] + u==255 NaN) accumulated independently per K-group in FP32.
  //   - HybridMme (prefill): per-column FP32 col_scale = 2^(max(smax-5, 1) - 127) with exact
  //     IEEE-143 normal + RHNE subnormal weights across all u in [0..254] (+ u==255 NaN); within
  //     a column, groups with s >= smax - 17 are preserved (exact normal for s >= smax - 10,
  //     exact RHNE subnormal for smax - 17 <= s <= smax - 11), while groups with s < smax - 17
  //     underflow below IEEE-143 subnormal 2^-9 and flush to 0 relative to col_scale.
  MXFP4 = 2,
};

enum class MoeScoringMode : uint8_t {
  Softmax = 0,
  Sigmoid = 1,
  SqrtSoftplus = 2,
};

enum class MoeActMode : uint8_t {
  SiLU = 0,       // silu(gate) * up (Qwen / DeepSeek / Mixtral)
  SiLU_OAI = 1,   // (gate * sigmoid(1.702 * gate)) * (up + 1.0) with optional clamp_limit
  GeLU_Tanh = 2,  // gelu_tanh(gate) * up
};

enum class MoeExecMode : uint8_t {
  Auto = 0,          // VpuStreaming for decode/small batch, HybridMme for medium/large batch
  VpuStreaming = 1,  // 24xTPC VPU streaming (reads ONLY active experts; optimal for decode)
  HybridMme = 2,     // 2xMME grouped GEMM (+ 2-slot SRAM FP8 dequant ping-pong) + zero-drop VPU overflow
};

struct MoeConfig {
  uint32_t num_tokens = 0;
  uint32_t hidden_dim = 0;
  uint32_t inter_dim = 0;
  uint32_t num_experts = 0;
  uint32_t top_k = 0;

  // Expert Parallelism (EP) shard [local_begin, local_begin + local_experts).
  // local_experts == 0 defaults to num_experts (full single-card MoE).
  uint32_t local_begin = 0;
  uint32_t local_experts = 0;

  MoeQuantMode quant_mode = MoeQuantMode::BF16;
  MoeScoringMode scoring_mode = MoeScoringMode::Softmax;
  MoeActMode act_mode = MoeActMode::SiLU;
  MoeExecMode exec_mode = MoeExecMode::Auto;
  uint32_t mme_capacity = 0;      // 0 = auto-choose per-tile MME row height (HybridMme only); >0 sets tile_m directly
  bool renormalize = true;
  float routed_scale = 1.0f;
  float clamp_limit = 0.0f;       // > 0 clamps gate <= limit, up in [-limit, limit]
  DType out_dtype = DType::BF16;  // DType::BF16 or DType::F32
};

// Single source of truth for MoE intermediate workspace byte offsets (256B aligned).
// Reuses non-overlapping phase lifetimes so both VpuStreaming and HybridMme fit up to
// T=512 (Qwen3-30B-A3B) 100% inside 48 MiB on-chip SRAM with zero HBM scratch.
struct MoeWorkspaceLayout {
  // Region A: persistent routing & grouping metadata
  // (group_meta_off & pair_map_off are 0 / unallocated when HybridMme proves mme_zero_overflow;
  //  in split-SRAM mode all Region A metadata & scales live in hot_base, while mme_x_fp8 lives in cold_base)
  size_t group_meta_off = 0;
  size_t pair_map_off = 0;
  size_t topk_weights_off = 0;
  size_t topk_ids_off = 0;
  size_t mme_tok_off = 0;
  size_t mme_pair_slot_off = 0;
  size_t mme_tile_exp_off = 0;
  size_t mme_mx4_flags13_off = 0;  // {align_up(ceil(2*I/256),64), E_local} INT32 (MXFP4 fast/exact tile flags)
  size_t mme_mx4_flags2_off = 0;   // {align_up(ceil(H/256),64),   E_local} INT32 (MXFP4 fast/exact tile flags)
  size_t mme_x_fp8_off = 0;    // Pre-quantized FP8_143 x (cold_base in split-SRAM mode; shared with x_buf_off on MXFP4)

  // Shared-phase buffers (VPU streaming & HybridMme Phase 0/1/3;
  // inter_act/inter_scale/pair_out and BlockFP8 x_buf are 0 / unallocated when mme_zero_overflow;
  // in split-SRAM mode logits & group_scratch live in hot_base, while Phase 3 streaming buffers live in cold_base)
  size_t inter_act_off = 0;    // FP32 for BF16/BlockFP8, FP8_143 for MXFP4
  size_t inter_scale_off = 0;  // {1, ceil(I/256), max_pairs} FP32 (MXFP4 VPU/ovf only)
  size_t x_buf_off = 0;        // x_f32 for BF16/BlockFP8 VPU/ovf, x_fp8 for MXFP4 (cold_base in split-SRAM)
  size_t x_scale_off = 0;      // {1, T} FP32 (hot_base in split-SRAM)
  size_t logits_off = 0;       // Router logits [E, T] FP32 (hot_base in split-SRAM)
  size_t group_scratch_off = 0;// Phase 1 radix routing scratch (hot_base in split-SRAM)
  size_t pair_out_off = 0;     // Phase 3 VPU overflow pair outputs (cold_base in split-SRAM)

  // HybridMme Phase 2 buffers (lifetime-disjoint from Phase 0/1 & Phase 3 overflow):
  // In split-SRAM mode: 2-slot FP8 weights & per-chunk scales/col_scales live in hot_base (48 MiB SRAM)
  // to eliminate concurrent HBM contention and scalar/scale reloads without shrinking chunk size B,
  // while large linear-streaming tensors (out_acc, chunk_x, chunk_gu, chunk_dn, chunk_act) live in cold_base!
  size_t mme_out_acc_off = 0;
  size_t mme_w_slot0_off = 0;
  size_t mme_w_slot1_off = 0;
  size_t mme_chunk_act_off = 0;
  size_t mme_chunk_act_scale_off = 0;
  size_t mme_chunk_x_off = 0;
  size_t mme_chunk_x_scale_off = 0;
  size_t mme_chunk_gu_off = 0;
  size_t mme_chunk_dn_off = 0;
  size_t mme_chunk_ce13_off = 0;
  size_t mme_chunk_ce2_off = 0;

  size_t sram_bytes = 0;   // Hot SRAM bytes when uses_split_sram (== total_bytes if fits_in_sram, 0 if pure-HBM)
  size_t total_bytes = 0;  // Cold HBM bytes when uses_split_sram (else unified single-domain total bytes)
};

// Pure-host MoE execution plan (zero Device / SCAL dependencies).
struct MoePlan {
  MoeConfig cfg{};
  MoeExecMode resolved_mode = MoeExecMode::VpuStreaming;
  uint32_t local_experts = 0;
  uint32_t max_pairs = 0;
  uint32_t max_groups = 0;
  uint32_t i_pad = 0;         // inter_dim rounded up to multiple of 64
  uint32_t h_pad = 0;         // hidden_dim rounded up to multiple of 64
  uint32_t scratch_elems = 0; // INT32 elements for grouping/routing scratch
  bool uses_slm_grouping = false;

  // HybridMme schedule parameters (0 in VpuStreaming mode)
  uint32_t mme_cap = 0;           // Per-tile MME row height tile_m (overflow runs on 24xTPC VPU if !mme_zero_overflow)
  uint32_t mme_num_tiles = 0;     // Total virtual MME tiles V_max (decoupled from local_experts on FP8/MXFP4)
  bool mme_zero_overflow = false; // True when proven zero-overflow (prunes Phase 3 overflow layout & ops)
  uint32_t mme_tok_stride = 0;    // 256B-aligned row stride of mme_tok for cache-line disjointness
  uint32_t mme_pair_stride = 0;   // align_up(top_k, 64) = 64 for 256B cache-line disjointness
  uint32_t mme_chunk_experts = 0; // Virtual tiles processed per chunk (amortizes TPC gather/act/scatter)
  uint32_t mme_deq_w13_grp = 0;   // Tiles per SRAM dequant ping-pong slot for w13 (BlockFP8/MXFP4)
  uint32_t mme_deq_w2_grp = 0;    // Tiles per SRAM dequant ping-pong slot for w2  (BlockFP8/MXFP4)

  MoeWorkspaceLayout layout{};
  size_t workspace_bytes = 0;       // Caller HBM workspace bytes when !fits_in_sram (or unified SRAM bytes when fits_in_sram)
  size_t sram_workspace_bytes = 0;  // On-chip SRAM bytes required (== workspace_bytes if fits_in_sram; hot chunk bytes if uses_split_sram; 0 if pure-HBM)
  bool fits_in_sram = false;        // True when complete workspace fits in SRAM (0 HBM workspace needed)
  bool uses_split_sram = false;     // True when !fits_in_sram and Phase 2 hot buffers reside in SRAM while cold T-scaling buffers use hbm_workspace

  [[nodiscard]] static MoePlan plan(const MoeConfig& cfg,
                      size_t sram_capacity_bytes = 48ull * 1024ull * 1024ull);
};

}  // namespace g2m::ops
