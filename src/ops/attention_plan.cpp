// SPDX-License-Identifier: Apache-2.0
#include "g2m/ops/attention_plan.hpp"

#include "g2m/direct_mme.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace g2m::ops {

namespace {

constexpr size_t kMaxGraphTpcOps = 1023u;
constexpr size_t kMaxGraphMmeOps = 8191u;

constexpr size_t kSramAlign = 256u;

size_t align_up(size_t n, size_t align) {
  return (n + align - 1u) & ~(align - 1u);
}

uint32_t div_ceil_u32(uint32_t a, uint32_t b) {
  return (a == 0u) ? 0u : (1u + (a - 1u) / b);
}

AttentionSramLayout build_sram_layout(uint32_t kv_groups, uint32_t gqa_group_size,
                                      uint32_t head_dim, uint32_t tile_q, uint32_t tile_k,
                                      bool need_running_state) {
  const size_t q_heads = static_cast<size_t>(kv_groups) * gqa_group_size;
  const size_t tq = tile_q;
  const size_t tk = tile_k;
  const size_t d = head_dim;

  AttentionSramLayout lay{};
  lay.has_running_state = need_running_state;
  size_t cur = 0;
  auto place = [&](size_t bytes) -> size_t {
    cur = align_up(cur, kSramAlign);
    const size_t off = cur;
    cur += bytes;
    return off;
  };

  lay.q_off        = place(q_heads * tq * d * 2u);
  lay.k_off        = place(static_cast<size_t>(kv_groups) * tk * d * 2u);
  lay.v_off        = place(static_cast<size_t>(kv_groups) * tk * d * 2u);
  lay.scores_off   = place(q_heads * tq * tk * 4u);
  lay.probs_off    = place(q_heads * tq * tk * 2u);
  lay.tile_pv_off  = place(q_heads * tq * d * 4u);
  lay.tile_max_off = place(q_heads * tq * 4u);
  lay.tile_sum_off = place(q_heads * tq * 4u);
  if (need_running_state) {
    lay.run_acc_off = place(q_heads * tq * d * 4u);
    lay.run_max_off = place(q_heads * tq * 4u);
    lay.run_sum_off = place(q_heads * tq * 4u);
  }
  lay.total_bytes = align_up(cur, kSramAlign);
  return lay;
}

}  // namespace

AttentionPlan AttentionPlan::plan(const AttentionConfig& cfg,
                                  size_t sram_capacity_bytes) {
  constexpr uint32_t kMaxI32 = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  if (cfg.num_q_heads == 0 || cfg.num_kv_heads == 0 ||
      cfg.num_q_heads > kMaxI32 || cfg.num_kv_heads > kMaxI32) {
    throw std::invalid_argument("AttentionPlan: num_q_heads and num_kv_heads must be in [1, INT32_MAX]");
  }
  if (cfg.num_q_heads % cfg.num_kv_heads != 0) {
    throw std::invalid_argument("AttentionPlan: num_q_heads must be divisible by num_kv_heads");
  }
  if (cfg.head_dim == 0 || (cfg.head_dim % 64u) != 0 || cfg.head_dim > kMaxI32) {
    throw std::invalid_argument("AttentionPlan: head_dim must be a positive multiple of 64");
  }
  if (cfg.q_len == 0 || cfg.kv_len == 0 || cfg.q_len > kMaxI32 || cfg.kv_len > kMaxI32) {
    throw std::invalid_argument("AttentionPlan: q_len and kv_len must be in [1, INT32_MAX]");
  }
  if (static_cast<uint64_t>(cfg.q_start_offset) + cfg.q_len > static_cast<uint64_t>(kMaxI32)) {
    throw std::invalid_argument("AttentionPlan: q_start_offset + q_len exceeds INT32_MAX");
  }
  if (cfg.tile_q == 0 || cfg.tile_q > kMaxI32) {
    throw std::invalid_argument("AttentionPlan: tile_q must be in [1, INT32_MAX]");
  }
  if (cfg.tile_k == 0 || (cfg.tile_k % 128u) != 0 || cfg.tile_k > kMaxI32) {
    throw std::invalid_argument("AttentionPlan: tile_k must be a positive multiple of 128");
  }
  if (!std::isfinite(cfg.scale) || !std::isfinite(cfg.softcap)) {
    throw std::invalid_argument("AttentionPlan: scale and softcap must be finite");
  }
  if (cfg.use_custom_scale && cfg.scale < 0.0f) {
    throw std::invalid_argument("AttentionPlan: explicit custom scale must be >= 0.0");
  }
  if (sram_capacity_bytes < 64ull * 1024ull) {
    throw std::invalid_argument("AttentionPlan: sram_capacity_bytes too small");
  }

  AttentionPlan p{};
  p.cfg = cfg;
  p.gqa_group_size = cfg.num_q_heads / cfg.num_kv_heads;
  p.tile_q = std::min(cfg.tile_q, cfg.q_len);
  p.tile_k = cfg.tile_k;
  if (cfg.use_custom_scale) {
    p.effective_scale = cfg.scale;
  } else {
    p.effective_scale =
        (cfg.scale > 0.0f) ? cfg.scale
                           : (1.0f / std::sqrt(static_cast<float>(cfg.head_dim)));
  }

  for (uint32_t qs = 0; qs < cfg.q_len; qs += p.tile_q) {
    p.q_tiles.push_back(AttentionTileRange{qs, std::min(p.tile_q, cfg.q_len - qs)});
  }
  for (uint32_t ks = 0; ks < cfg.kv_len; ks += p.tile_k) {
    p.kv_tiles.push_back(AttentionTileRange{ks, std::min(p.tile_k, cfg.kv_len - ks)});
  }

  uint32_t max_active_kv = 1u;
  for (uint32_t qt = 0; qt < p.q_tiles.size(); ++qt) {
    max_active_kv = std::max(max_active_kv, p.active_kv_tile_range(qt).count());
  }
  const bool need_running_state = (max_active_kv > 1u);

  uint32_t chosen_groups = 0;
  AttentionSramLayout chosen_layout{};
  for (uint32_t g = cfg.num_kv_heads; g >= 1u; --g) {
    const auto lay = build_sram_layout(
        g, p.gqa_group_size, cfg.head_dim, p.tile_q, p.tile_k, need_running_state);
    if (lay.total_bytes <= sram_capacity_bytes) {
      chosen_groups = g;
      chosen_layout = lay;
      break;
    }
  }
  if (chosen_groups == 0) {
    const auto min_lay = build_sram_layout(
        1u, p.gqa_group_size, cfg.head_dim, p.tile_q, p.tile_k, need_running_state);
    std::ostringstream oss;
    oss << "AttentionPlan: even 1 KV head group (G=" << p.gqa_group_size
        << ", tile_q=" << p.tile_q << ", tile_k=" << p.tile_k
        << ", D=" << cfg.head_dim << ") requires " << min_lay.total_bytes
        << " bytes > SRAM capacity " << sram_capacity_bytes
        << " bytes; reduce tile_q or tile_k";
    throw std::invalid_argument(oss.str());
  }

  p.head_groups_per_pass = chosen_groups;
  p.sram_layout = chosen_layout;
  p.sram_bytes_required = chosen_layout.total_bytes;

  // Compute exact MME and TPC op counts for single-GraphExec SOB budgeting.
  // GQA folds (G, cur_q) into M = G * cur_q with batch = cur_kv_heads so each Q@K^T
  // and P@V is a single 3D BMM regardless of G.
  uint32_t total_mme = 0u;
  uint32_t total_tpc = 0u;
  for (uint32_t hk = 0u; hk < cfg.num_kv_heads; hk += chosen_groups) {
    for (uint32_t qt = 0u; qt < p.q_tiles.size(); ++qt) {
      const uint32_t n_kt = p.active_kv_tile_range(qt).count();
      total_tpc += 2u;  // pack Q + finalize O
      total_tpc += n_kt * (2u + 1u + (n_kt > 1u ? 1u : 0u));  // pack/gather K,V + softmax + merge
      total_mme += n_kt * 2u;  // 1 folded Q@K^T + 1 folded P@V
    }
  }
  p.estimated_mme_ops = total_mme;
  p.estimated_tpc_ops = total_tpc;
  return p;
}

AttentionPlan AttentionPlan::plan_auto(const AttentionConfig& base_cfg,
                                       size_t sram_capacity_bytes) {
  if (base_cfg.q_len == 0u || base_cfg.kv_len == 0u) {
    throw std::invalid_argument("AttentionPlan::plan_auto: q_len and kv_len must be > 0");
  }
  const uint32_t req_tq = base_cfg.tile_q;
  const uint32_t req_tk = base_cfg.tile_k;
  if (req_tq > 0u && req_tk > 0u) {
    return AttentionPlan::plan(base_cfg, sram_capacity_bytes);
  }
  std::vector<std::pair<uint32_t, uint32_t>> cands;
  auto add = [&](uint32_t tq, uint32_t tk) {
    tq = std::max(1u, std::min(tq, base_cfg.q_len));
    for (const auto& p : cands) {
      if (p.first == tq && p.second == tk) return;
    }
    cands.emplace_back(tq, tk);
  };
  if (req_tq > 0u) {
    for (uint32_t tk : {1024u, 512u, 256u, 128u}) add(req_tq, tk);
  } else if (req_tk > 0u) {
    for (uint32_t tq : {512u, 256u, 128u, 64u, 32u, 16u, 1u}) add(tq, req_tk);
  } else if (base_cfg.q_len == 1u) {
    uint32_t cap_tk = 1024u;
    if (base_cfg.kv_len <= 128u) cap_tk = 128u;
    else if (base_cfg.kv_len <= 256u) cap_tk = 256u;
    else if (base_cfg.kv_len <= 512u) cap_tk = 512u;
    for (uint32_t tk : {1024u, 512u, 256u, 128u}) {
      if (tk <= cap_tk) add(1u, tk);
    }
    add(1u, 1024u);
  } else {
    if (base_cfg.q_len >= 512u && base_cfg.kv_len >= 512u) {
      for (auto [tq, tk] : std::initializer_list<std::pair<uint32_t, uint32_t>>{
               {512u, 512u}, {256u, 512u}, {256u, 256u}, {128u, 256u},
               {128u, 128u}, {64u, 128u}, {32u, 128u}}) add(tq, tk);
    } else if (base_cfg.kv_len >= 512u) {
      for (auto [tq, tk] : std::initializer_list<std::pair<uint32_t, uint32_t>>{
               {256u, 512u}, {256u, 256u}, {128u, 512u}, {128u, 256u},
               {128u, 128u}, {64u, 128u}, {32u, 128u}}) add(tq, tk);
    } else if (base_cfg.kv_len <= 128u) {
      for (uint32_t tq : {256u, 128u, 64u, 32u, 16u}) add(tq, 128u);
    } else {
      for (auto [tq, tk] : std::initializer_list<std::pair<uint32_t, uint32_t>>{
               {256u, 256u}, {128u, 256u}, {128u, 128u}, {64u, 128u},
               {32u, 128u}, {16u, 128u}}) add(tq, tk);
    }
    add(64u, 1024u);
    add(16u, 1024u);
    add(1u, 1024u);
  }
  for (const auto& [tq, tk] : cands) {
    AttentionConfig probe = base_cfg;
    probe.tile_q = tq;
    probe.tile_k = tk;
    try {
      auto ap = AttentionPlan::plan(probe, sram_capacity_bytes);
      if (ap.fits_graph_unit_budget()) return ap;
    } catch (const std::invalid_argument&) {
    }
  }
  throw std::invalid_argument(
      "AttentionPlan::plan_auto: no (tile_q, tile_k) fits remaining SRAM and GraphExec unit budget");
}

AttentionKvTileWindow AttentionPlan::active_kv_tile_range(uint32_t qt) const {
  if (qt >= q_tiles.size()) {
    throw std::out_of_range("AttentionPlan::active_kv_tile_range: invalid q_tile index");
  }
  const uint32_t n_kv = static_cast<uint32_t>(kv_tiles.size());
  if (cfg.dynamic_kv_len) {
    // Device-dynamic seq_len can take any value in [0, cfg.kv_len] at runtime: keep every KV
    // tile in the compiled bucket and let runtime gather/softmax skip empty/masked tiles.
    return AttentionKvTileWindow{0u, n_kv};
  }
  uint32_t first = 0u;
  uint32_t end = n_kv;

  const uint64_t min_q_pos = static_cast<uint64_t>(cfg.q_start_offset) + q_tiles[qt].start;
  const uint64_t max_q_pos = min_q_pos + q_tiles[qt].len - 1ull;

  if (cfg.causal || cfg.window_size > 0) {
    end = 0u;
    for (uint32_t kt = 0u; kt < n_kv; ++kt) {
      if (static_cast<uint64_t>(kv_tiles[kt].start) <= max_q_pos) {
        end = kt + 1u;
      }
    }
  }

  if (cfg.window_size > 0) {
    const uint64_t w = static_cast<uint64_t>(cfg.window_size);
    const uint64_t win_lo = (min_q_pos + 1ull > w) ? (min_q_pos + 1ull - w) : 0ull;
    first = end;
    for (uint32_t kt = 0u; kt < end; ++kt) {
      const uint64_t kt_last = static_cast<uint64_t>(kv_tiles[kt].start) + kv_tiles[kt].len - 1ull;
      if (kt_last >= win_lo) {
        first = kt;
        break;
      }
    }
  }

  // Always visit at least 1 KV tile so fully masked rows emit finite zeros cleanly.
  if (first >= end) {
    return AttentionKvTileWindow{0u, 1u};
  }
  return AttentionKvTileWindow{first, end};
}

uint32_t AttentionPlan::total_work_units() const {
  if (head_groups_per_pass == 0u || q_tiles.empty()) return 0u;
  const uint32_t head_passes = div_ceil_u32(cfg.num_kv_heads, head_groups_per_pass);
  return head_passes * static_cast<uint32_t>(q_tiles.size());
}

AttentionUnitBudget AttentionPlan::work_unit_budget(uint32_t unit_idx) const {
  const uint32_t total = total_work_units();
  if (unit_idx >= total) {
    throw std::out_of_range("AttentionPlan::work_unit_budget: invalid unit index");
  }
  const uint32_t num_q = static_cast<uint32_t>(q_tiles.size());
  const uint32_t hk_base = (unit_idx / num_q) * head_groups_per_pass;
  const uint32_t qt = unit_idx % num_q;

  const uint32_t d = cfg.head_dim;
  const uint32_t tk = tile_k;
  const uint32_t G = gqa_group_size;
  const uint32_t cur_kv_heads = std::min(head_groups_per_pass, cfg.num_kv_heads - hk_base);
  const uint32_t cur_q = q_tiles[qt].len;
  const uint32_t folded_m = G * cur_q;
  const uint32_t n_kt = active_kv_tile_range(qt).count();
  const bool multi_kv_tile = (n_kt > 1u);

  AttentionUnitBudget b{};
  b.tpc_ops = 2u + static_cast<size_t>(n_kt) * (3u + (multi_kv_tile ? 1u : 0u));

  // 256B-aligned dummy addresses matching SRAM tile alignment for exact MME activation counts.
  GemmParams qk{};
  qk.M = folded_m; qk.N = tk; qk.K = d;
  qk.dtype_in = DType::BF16; qk.dtype_out = DType::F32;
  qk.trans_b = true;
  qk.batch = cur_kv_heads;
  qk.stride_a = static_cast<int64_t>(folded_m) * d;
  qk.stride_b = static_cast<int64_t>(tk) * d;
  qk.stride_c = static_cast<int64_t>(folded_m) * tk;

  GemmParams pv{};
  pv.M = folded_m; pv.N = d; pv.K = tk;
  pv.dtype_in = DType::BF16; pv.dtype_out = DType::F32;
  pv.trans_b = false;
  pv.batch = cur_kv_heads;
  pv.stride_a = static_cast<int64_t>(folded_m) * tk;
  pv.stride_b = static_cast<int64_t>(tk) * d;
  pv.stride_c = static_cast<int64_t>(folded_m) * d;

  const size_t acts_per_kv = MmeTemplate::count_activations(qk) + MmeTemplate::count_activations(pv);
  b.mme_acts = static_cast<size_t>(n_kt) * acts_per_kv;
  return b;
}

bool AttentionPlan::fits_graph_unit_budget() const {
  const uint32_t total = total_work_units();
  for (uint32_t u = 0u; u < total; ++u) {
    const auto ub = work_unit_budget(u);
    if (ub.tpc_ops > kMaxGraphTpcOps || ub.mme_acts > kMaxGraphMmeOps) {
      return false;
    }
  }
  return true;
}

size_t AttentionPlan::paged_gather_index_count() const {
  return kv_tiles.size() * static_cast<size_t>(cfg.num_kv_heads) * tile_k;
}

Expected<std::vector<int32_t>, Error> AttentionPlan::try_build_paged_gather_indices(
    const std::vector<int32_t>& page_table,
    uint32_t page_size,
    uint32_t max_slots) const {
  if (page_size == 0) {
    return Unexpected(make_error(ErrCode::InvalidArg,
                                 "build_paged_gather_indices: page_size must be > 0"));
  }
  const bool kv_is_hnd = (cfg.kv_layout == KvLayout::HND);
  if (kv_is_hnd && (max_slots % page_size) != 0u) {
    return Unexpected(make_error(
        ErrCode::InvalidArg,
        "build_paged_gather_indices: HND layout requires max_slots to be a multiple of page_size"));
  }
  const uint32_t needed_pages = div_ceil_u32(cfg.kv_len, page_size);
  if (page_table.size() < needed_pages) {
    return Unexpected(make_error(ErrCode::InvalidArg,
                                 "build_paged_gather_indices: page_table too short for kv_len"));
  }
  if (page_table[0] < 0 ||
      static_cast<uint64_t>(page_table[0]) * page_size >= max_slots) {
    return Unexpected(make_error(ErrCode::OutOfBounds,
                                 "build_paged_gather_indices: page_table[0] out of range"));
  }
  const uint32_t safe_page0 = static_cast<uint32_t>(page_table[0]);

  std::vector<int32_t> out(paged_gather_index_count(), 0);
  const uint32_t n_kv_heads = cfg.num_kv_heads;
  for (size_t kt = 0; kt < kv_tiles.size(); ++kt) {
    const auto& tr = kv_tiles[kt];
    const size_t tile_base = kt * n_kv_heads * tile_k;
    for (uint32_t j = 0; j < tile_k; ++j) {
      uint32_t page = safe_page0;
      uint32_t off = 0u;
      if (j < tr.len) {
        const uint32_t k_pos = tr.start + j;
        const int32_t page_i32 = page_table[k_pos / page_size];
        if (page_i32 < 0) {
          return Unexpected(make_error(ErrCode::InvalidArg,
                                       "build_paged_gather_indices: negative physical page id"));
        }
        page = static_cast<uint32_t>(page_i32);
        off = k_pos % page_size;
        const uint64_t s64 = static_cast<uint64_t>(page) * page_size + off;
        if (s64 >= max_slots) {
          return Unexpected(make_error(ErrCode::OutOfBounds,
                                       "build_paged_gather_indices: resolved slot >= max_slots"));
        }
      }
      const uint64_t slot = static_cast<uint64_t>(page) * page_size + off;
      for (uint32_t h = 0; h < n_kv_heads; ++h) {
        const uint64_t flat = kv_is_hnd
            ? ((static_cast<uint64_t>(page) * n_kv_heads + h) * page_size + off)
            : (slot * n_kv_heads + h);
        if (flat > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
          return Unexpected(make_error(ErrCode::Overflow,
                                       "build_paged_gather_indices: flat index exceeds INT32_MAX"));
        }
        out[tile_base + static_cast<size_t>(h) * tile_k + j] = static_cast<int32_t>(flat);
      }
    }
  }
  return out;
}

std::vector<int32_t> AttentionPlan::build_paged_gather_indices(
    const std::vector<int32_t>& page_table,
    uint32_t page_size,
    uint32_t max_slots) const {
  auto res = try_build_paged_gather_indices(page_table, page_size, max_slots);
  if (!res) {
    throw std::invalid_argument(res.error().ctx ? res.error().ctx : "build_paged_gather_indices failed");
  }
  return std::move(*res);
}

BatchAttentionPlan BatchAttentionPlan::plan(
    const AttentionConfig& shared_cfg,
    const std::vector<BatchAttentionRequest>& reqs,
    uint32_t page_size,
    uint32_t max_slots,
    size_t sram_capacity_bytes) {
  if (reqs.empty()) {
    throw std::invalid_argument("BatchAttentionPlan::plan: reqs must not be empty");
  }
  if (shared_cfg.q_layout != KvLayout::NHD || shared_cfg.out_layout != KvLayout::NHD) {
    throw std::invalid_argument(
        "BatchAttentionPlan::plan: ragged packed batch requires NHD q_layout and out_layout");
  }

  BatchAttentionPlan bp{};
  bp.shared_cfg = shared_cfg;
  bp.requests.reserve(reqs.size());
  bp.q_token_offsets.reserve(reqs.size());
  bp.gather_index_offsets.reserve(reqs.size());

  constexpr uint64_t kMaxI32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
  uint64_t prefix_q = 0u;
  for (const auto& r : reqs) {
    if (r.q_len == 0u || r.kv_len == 0u) {
      throw std::invalid_argument("BatchAttentionPlan::plan: q_len and kv_len must be > 0");
    }
    if (static_cast<uint64_t>(r.q_start_offset) + r.q_len > kMaxI32) {
      throw std::invalid_argument(
          "BatchAttentionPlan::plan: request q_start_offset + q_len exceeds INT32_MAX");
    }
    if (prefix_q > kMaxI32 - r.q_len) {
      throw std::invalid_argument("BatchAttentionPlan: total_q_tokens exceeds INT32_MAX");
    }

    AttentionConfig rcfg = shared_cfg;
    rcfg.q_len = r.q_len;
    rcfg.kv_len = r.kv_len;
    rcfg.q_start_offset = r.q_start_offset;
    rcfg.q_layout = KvLayout::NHD;
    rcfg.kv_layout = shared_cfg.kv_layout;
    rcfg.out_layout = KvLayout::NHD;

    AttentionPlan rp = AttentionPlan::plan(rcfg, sram_capacity_bytes);
    const auto gidx = rp.build_paged_gather_indices(r.page_table, page_size, max_slots);

    bp.gather_index_offsets.push_back(bp.flat_gather_indices.size());
    bp.flat_gather_indices.insert(bp.flat_gather_indices.end(), gidx.begin(), gidx.end());
    bp.q_token_offsets.push_back(static_cast<uint32_t>(prefix_q));
    bp.max_sram_bytes_required = std::max(bp.max_sram_bytes_required, rp.sram_bytes_required);
    bp.total_estimated_mme_ops += rp.estimated_mme_ops;
    bp.total_estimated_tpc_ops += rp.estimated_tpc_ops;
    prefix_q += r.q_len;
    bp.requests.push_back(std::move(rp));
  }
  const uint64_t q_tok_elems =
      static_cast<uint64_t>(shared_cfg.num_q_heads) * shared_cfg.head_dim;
  if (q_tok_elems > 0u &&
      prefix_q > (std::numeric_limits<size_t>::max() / 2u) / q_tok_elems) {
    throw std::invalid_argument("BatchAttentionPlan: packed Q/Out byte size overflows size_t");
  }
  bp.total_q_tokens = static_cast<uint32_t>(prefix_q);
  return bp;
}

ArgmaxPlan plan_argmax(uint32_t rows, uint32_t cols) {
  // Device argmax_parts.h uses signed 32-bit int width and reserves INT32_MAX (2147483647)
  // as its sentinel for "no valid index / no NaN".
  constexpr uint32_t kMaxRows = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  constexpr uint32_t kMaxCols = kMaxRows - 1u;  // Strictly < INT32_MAX sentinel
  if (rows == 0 || cols == 0) {
    throw std::invalid_argument("plan_argmax: rows and cols must be > 0");
  }
  if (rows > kMaxRows) {
    throw std::invalid_argument("plan_argmax: rows exceeds TPC signed int32 limit");
  }
  if (cols > kMaxCols) {
    throw std::invalid_argument(
        "plan_argmax: cols must be < INT32_MAX (reserved sentinel in argmax kernel)");
  }

  const uint32_t num_blocks = div_ceil_u32(cols, 128u);
  uint32_t parts = 1u;
  if (rows < 24u) {
    parts = std::min(num_blocks, std::max(1u, div_ceil_u32(24u, rows)));
  }
  const uint32_t blocks_per_part = div_ceil_u32(num_blocks, parts);
  const size_t array_bytes =
      align_up(static_cast<size_t>(rows) * parts * sizeof(uint32_t), 256u);

  ArgmaxPlan p{};
  p.parts = parts;
  p.blocks_per_part = blocks_per_part;
  p.maxima_offset = 0u;
  p.indices_offset = array_bytes;
  p.nan_indices_offset = array_bytes * 2u;
  p.total_bytes = array_bytes * 3u;
  return p;
}

size_t argmax_workspace_bytes(uint32_t rows, uint32_t cols) {
  return plan_argmax(rows, cols).total_bytes;
}

}  // namespace g2m::ops
