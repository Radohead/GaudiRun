// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "g2m/expected.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace g2m::ops {

// Tensor layout for Attention Q / K / V / Out:
//   HND : [num_heads, seq_len, head_dim]  (TPC FCD-first {D, S, H})
//   NHD : [seq_len, num_heads, head_dim]  (TPC FCD-first {D, H, S}, FlashInfer/vLLM native)
enum class KvLayout : uint8_t {
  HND = 0,
  NHD = 1,
};

struct AttentionConfig {
  uint32_t num_q_heads = 0;
  uint32_t num_kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t q_len = 0;
  uint32_t kv_len = 0;

  // Tile sizes for 48 MiB SRAM FlashAttention (tile_k must be a multiple of 128).
  uint32_t tile_q = 256;
  uint32_t tile_k = 256;

  float scale = 0.0f;            // Used directly when use_custom_scale==true (incl. 0.0f); else <=0 => 1/sqrt(D)
  bool use_custom_scale = false; // Distinguishes explicit scale (e.g. 0.0f) from auto 1/sqrt(head_dim)
  float softcap = 0.0f;          // <= 0 => disabled (softcap * tanh(s / softcap))
  bool causal = true;
  int32_t window_size = 0;  // <= 0 => disabled; > 0 => attends [q - window + 1 .. q] (intersected with causal)
  uint32_t q_start_offset = 0;  // Global token index of query[0] (e.g. kv_len - q_len in decode)
  // When true, `kv_len` specifies the static graph capacity bucket (`kv_bucket_len`) while
  // per-request effective KV lengths are read from device `seq_lens` at runtime (no static KV-tile culling).
  bool dynamic_kv_len = false;

  KvLayout q_layout = KvLayout::HND;
  KvLayout kv_layout = KvLayout::HND;
  KvLayout out_layout = KvLayout::HND;
};

struct AttentionTileRange {
  uint32_t start = 0;
  uint32_t len = 0;
};

struct AttentionKvTileWindow {
  uint32_t first = 0;
  uint32_t end = 0;  // exclusive
  constexpr uint32_t count() const { return end - first; }
};

// Exact Gaudi2 hardware Virtual SOB op budget for a single Attention work unit
// (one head-group pass x one Q-tile), computed via L1 MmeTemplate::count_activations().
struct AttentionUnitBudget {
  size_t tpc_ops = 0;
  size_t mme_acts = 0;
};

// Single source of truth for 48 MiB SRAM workspace offsets inside AttentionPlan.
// Both AttentionPlan::plan() and run_sram_attention_core() consume these exact offsets.
struct AttentionSramLayout {
  size_t q_off = 0;
  size_t k_off = 0;
  size_t v_off = 0;
  size_t scores_off = 0;
  size_t probs_off = 0;
  size_t tile_pv_off = 0;
  size_t tile_max_off = 0;
  size_t tile_sum_off = 0;
  size_t run_acc_off = 0;
  size_t run_max_off = 0;
  size_t run_sum_off = 0;
  bool has_running_state = false;
  size_t total_bytes = 0;
};

// Pure-host FlashInfer-aligned SRAM Attention execution plan.
// Computes exact Q/KV tiles, causal + sliding-window skip bounds, KV head-group batching,
// exact 48 MiB SRAM offset layout, op counts, and flat paged KV gather index buffers.
struct AttentionPlan {
  AttentionConfig cfg{};
  uint32_t gqa_group_size = 1;
  uint32_t head_groups_per_pass = 1;  // KV head groups resident simultaneously in SRAM
  uint32_t tile_q = 0;
  uint32_t tile_k = 0;
  float effective_scale = 0.0f;

  std::vector<AttentionTileRange> q_tiles;
  std::vector<AttentionTileRange> kv_tiles;
  AttentionSramLayout sram_layout{};
  size_t sram_bytes_required = 0;
  uint32_t estimated_mme_ops = 0;
  uint32_t estimated_tpc_ops = 0;

  // Compute an SRAM-safe execution plan; fails fast if even 1 KV head group exceeds SRAM.
  static AttentionPlan plan(const AttentionConfig& cfg,
                            size_t sram_capacity_bytes = 48ull * 1024ull * 1024ull);

  // Auto-select optimal (tile_q, tile_k) fitting `sram_capacity_bytes` and per-GraphExec
  // unit SOB limits (respecting non-zero cfg.tile_q / cfg.tile_k as explicit overrides).
  static AttentionPlan plan_auto(const AttentionConfig& cfg,
                                 size_t sram_capacity_bytes = 48ull * 1024ull * 1024ull);

  // Active KV tile range [first, end) for Q-tile `qt` after causal + sliding-window early skip.
  AttentionKvTileWindow active_kv_tile_range(uint32_t qt) const;

  // Convenience count of active KV tiles for Q-tile `qt`.
  uint32_t active_kv_tiles_for_q_tile(uint32_t qt) const {
    return active_kv_tile_range(qt).count();
  }

  // Single source of truth for Gaudi2 GraphExec work-unit budgeting (TPC + exact MME activations).
  uint32_t total_work_units() const;
  AttentionUnitBudget work_unit_budget(uint32_t unit_idx) const;
  // True iff every individual work unit fits within Gaudi2 per-GraphExec Virtual SOB limits
  // (kMaxGraphTpcOps and kMaxGraphMmeOps), i.e., compilable by CompiledAttention into >=1 segments.
  [[nodiscard]] bool fits_graph_unit_budget() const;

  // Total int32 elements in the paged KV gather index buffer:
  //   [num_kv_tiles, num_kv_heads, tile_k]
  [[nodiscard]] size_t paged_gather_index_count() const;

  // Build flat paged KV gather indices according to `cfg.kv_layout`:
  //   NHD: [num_pages, page_size, num_kv_heads, head_dim] (equiv. [max_slots, num_kv_heads, head_dim])
  //   HND: [num_pages, num_kv_heads, page_size, head_dim] (requires max_slots % page_size == 0)
  // `page_table` maps logical page `p` -> physical page id (slot = page * page_size + off).
  // Padding slots beyond `kv_len` safely alias logical slot 0 (masked out in softmax).
  [[nodiscard]] Expected<std::vector<int32_t>, Error> try_build_paged_gather_indices(
      const std::vector<int32_t>& page_table,
      uint32_t page_size,
      uint32_t max_slots) const;
  [[nodiscard]] std::vector<int32_t> build_paged_gather_indices(
      const std::vector<int32_t>& page_table,
      uint32_t page_size,
      uint32_t max_slots) const;
};

// FlashInfer-aligned heterogeneous ragged-batch request descriptor (NHD packed Q/Out).
// Token offsets in the packed Q/Out buffer are computed automatically as exact prefix sums
// of `q_len` in request order (making overlapping output slices unrepresentable).
// `q_start_offset` is the request's logical sequence position (independent of packed offset).
struct BatchAttentionRequest {
  uint32_t q_len = 0;
  uint32_t kv_len = 0;
  uint32_t q_start_offset = 0;  // Global token position of request's query[0]
  std::vector<int32_t> page_table;
};

struct BatchAttentionPlan {
  AttentionConfig shared_cfg{};
  std::vector<AttentionPlan> requests;
  std::vector<uint32_t> q_token_offsets;
  std::vector<size_t> gather_index_offsets;  // Element offset per request in flat_gather_indices
  std::vector<int32_t> flat_gather_indices;  // Single packed H2D gather index buffer
  size_t max_sram_bytes_required = 0;
  uint32_t total_q_tokens = 0;
  uint32_t total_estimated_mme_ops = 0;
  uint32_t total_estimated_tpc_ops = 0;

  static BatchAttentionPlan plan(
      const AttentionConfig& shared_cfg,
      const std::vector<BatchAttentionRequest>& reqs,
      uint32_t page_size,
      uint32_t max_slots,
      size_t sram_capacity_bytes = 48ull * 1024ull * 1024ull);
};

// Exact device workspace size in bytes required by ops::argmax(rows, cols).
struct ArgmaxPlan {
  uint32_t parts = 1;
  uint32_t blocks_per_part = 1;
  size_t maxima_offset = 0;
  size_t indices_offset = 0;
  size_t nan_indices_offset = 0;
  size_t total_bytes = 0;
};

ArgmaxPlan plan_argmax(uint32_t rows, uint32_t cols);
size_t argmax_workspace_bytes(uint32_t rows, uint32_t cols);

}  // namespace g2m::ops
