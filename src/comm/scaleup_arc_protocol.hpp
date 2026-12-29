// SPDX-License-Identifier: Apache-2.0
// Pure host-side protocol, geometry, and resource-partition helpers for the
// Gaudi2 eng_nic_scale_up Hardware-RDV collective backend.
//
// Zero SCAL, Synapse, or RDMA header dependencies so every invariant can be
// exhaustively truth-table verified in pure-CPU L0 tests.
#pragma once

#include "comm_protocol.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace g2m::comm_detail {

inline constexpr uint32_t kScaleUpMaxCommsPerDevice = 8u;
// Tail 8 SM3 LongSOs [1912..1919] of `long_sos` [1472..1920) are permanently reserved for
// DirectRuntime's Lane 1 SM2->SM3 bridge (`hcl_out_long_so[1] = 1912`, Fence 59).
inline constexpr uint32_t kScaleUpReservedTailLongSos = kDirectLane1ReservedTailLongSos;
inline constexpr uint32_t kScaleUpSobRingCount = 64u;
inline constexpr uint32_t kScaleUpHelperSobsPerComm = 8u;
inline constexpr uint32_t kScaleUpHelperMonsPerComm = 8u;
inline constexpr uint32_t kScaleUpMaxPortWqs = 24u;  // 1 reserved RAW + 8*2 RDV QPs + headroom
inline constexpr uint32_t kScaleUpSendWqSize = 512u;
inline constexpr uint32_t kScaleUpRecvWqSize = 128u;  // SW-61290: recv_wq * 4 <= send_wq
inline constexpr uint32_t kScaleUpNicDescCount = 11u;
inline constexpr uint32_t kScaleUpCacheLineElems = 64u;
inline constexpr uint32_t kScaleUpShortMaxClCount = 8191u;
inline constexpr uint32_t kScaleUpLongMaxClCount = 0x7FFFFFu;  // 23-bit cache_line_count

// Hardware NIC reduction_opcode DW0 values with reduction_ind=0 (from gaudi2_nic.h):
//   0x00 -> 1B (INT8/UINT8), 0x1A -> 2B (BF16/FP16), 0x0E -> 4B (FP32/INT32).
inline constexpr uint32_t kScaleUpDw0Int8 = 0x00u;
inline constexpr uint32_t kScaleUpDw0Bf16 = 0x1Au;
inline constexpr uint32_t kScaleUpDw0Fp32 = 0x0Eu;

// Comm descriptor table slots inside each eng_nic_scale_up coll_ctxt (0..10):
//   0: all 3-link peers, rri = peer_rank (AG, RS/AR-P1 send, AR-P2, SIBO recv, Bcast root)
//   1: all 3-link peers, rri = peer_slot_for(rank, p) (compact [0..W-2] inbox/stage recv)
//   2..8: single peer `p` at index `2 + peer_slot_for(rank, p)`, rri = 0
//         (Broadcast non-root, Reduce non-root, P2P, degraded-link single-peer sub-step)
inline constexpr uint32_t kScaleUpDescAllRank = 0u;
inline constexpr uint32_t kScaleUpDescAllCompact = 1u;
inline constexpr uint32_t kScaleUpDescSinglePeerBase = 2u;

// Per-NIC QM ARC AUX SCRATCHPAD_7 LBU offset required in hbldv_set_port_ex::qp_wq_bp_offs[0]
// so kernel configures NIC TX/RX backpressure and disables WQE.wqe_index checker (G2-BUG-46).
inline constexpr uint32_t qp_wq_bp_scratchpad7_lbu(uint32_t hw_port) noexcept {
  return 0x5400000u + (hw_port / 2u) * 0x80000u + ((hw_port & 1u) ? 0x3831Cu : 0x1831Cu);
}

inline constexpr bool is_power_of_two_u32(uint32_t v) noexcept {
  return v != 0u && (v & (v - 1u)) == 0u;
}

// SW-61290 RDV WQ size invariant: both powers of 2, recv_wq >= 32, send_wq >= 4 * recv_wq.
inline constexpr bool validate_rdv_wq_sizes(uint32_t recv_wq, uint32_t send_wq) noexcept {
  return is_power_of_two_u32(recv_wq) && is_power_of_two_u32(send_wq) &&
         recv_wq >= 32u && send_wq >= recv_wq * 4u;
}

// Selects the coarsest uniform DW0 element size for raw byte transfers:
//   even bytes -> DW0=0x1A (2B/elem, 128B cache line; avoids DW0 reloads between BF16 & FP32)
//   odd bytes  -> DW0=0x00 (1B/elem, 64B cache line; exact odd-byte INT8/UINT8)
inline constexpr uint32_t dw0_for_transfer_bytes(size_t bytes, uint32_t& out_elem_bytes) noexcept {
  if ((bytes & 1u) == 0u) {
    out_elem_bytes = 2u;
    return kScaleUpDw0Bf16;
  }
  out_elem_bytes = 1u;
  return kScaleUpDw0Int8;
}

// Encodes DW1 sync_object_address_0 (nic_sob_t) for eng_nic_scale_up coll_ctxt:
//   bits [26:0]  = LBU address of SM1 SOB
//   bits [28:27] = so_data = 1 (+1 increment)
//   bit  [29]    = is_recv (1 for RECV_RDV, 0 for SEND_RDV)
//   bits [31:30] = completion_type = 1 (NIC_COMP_ONLY_SOB)
inline constexpr uint32_t encode_nic_sob_dw1(uint64_t sm1_base, uint32_t sob_idx,
                                             bool is_recv) noexcept {
  const uint32_t lbu = to_lbu_addr(sm1_base + static_cast<uint64_t>(sob_idx) * 4ULL) & 0x7FFFFFFu;
  return (1u << 30) | ((is_recv ? 1u : 0u) << 29) | (1u << 27) | lbu;
}

struct CollOpsGeometry {
  uint32_t total_cls = 0u;
  uint32_t cl_cnt = 0u;
  uint32_t cl_rem = 0u;
  uint32_t el_rem = 0u;
  bool use_short_cmd = false;
};

// Computes eng_nic_scale_up COLL_OPS cache-line geometry and short_t vs long_t gate.
// Invariant: ((cl_cnt * ports_per_rank) - cl_rem) * 64 - el_rem == elems for all elems >= 1.
// G2-BUG-46: short_t shifts addr >> 4 (28-bit 16B-aligned LSB), so non-16B-aligned addresses
// OR cl_cnt > 8191 MUST use long_t.
inline CollOpsGeometry encode_coll_ops_geometry(size_t elems, uint32_t ports_per_rank,
                                                uint64_t addr) {
  if (elems == 0u) {
    throw std::invalid_argument("scaleup_arc: COLL_OPS element count must be > 0");
  }
  if (ports_per_rank < 1u || ports_per_rank > 3u) {
    throw std::invalid_argument("scaleup_arc: ports_per_rank must be in [1..3]");
  }
  const uint64_t total_cls_64 =
      (static_cast<uint64_t>(elems) + kScaleUpCacheLineElems - 1u) / kScaleUpCacheLineElems;
  const uint64_t cl_cnt_64 = (total_cls_64 + ports_per_rank - 1u) / ports_per_rank;
  if (cl_cnt_64 == 0u || cl_cnt_64 > kScaleUpLongMaxClCount) {
    throw std::invalid_argument("scaleup_arc: COLL_OPS cache_line_count overflows 23-bit long_t");
  }
  const uint32_t rem_cls = static_cast<uint32_t>(total_cls_64 % ports_per_rank);
  const uint32_t rem_el = static_cast<uint32_t>(elems % kScaleUpCacheLineElems);

  CollOpsGeometry g{};
  g.total_cls = static_cast<uint32_t>(total_cls_64);
  g.cl_cnt = static_cast<uint32_t>(cl_cnt_64);
  g.cl_rem = (rem_cls == 0u) ? 0u : (ports_per_rank - rem_cls);
  g.el_rem = (rem_el == 0u) ? 0u : (kScaleUpCacheLineElems - rem_el);
  g.use_short_cmd = (g.cl_cnt <= kScaleUpShortMaxClCount) && ((addr & 0xFULL) == 0ULL);
  return g;
}

// Reconstructs exact element count from CollOpsGeometry (for self-check / L0 verification).
inline constexpr uint64_t decode_coll_ops_elems(const CollOpsGeometry& g,
                                                uint32_t ports_per_rank) noexcept {
  return (static_cast<uint64_t>(g.cl_cnt) * ports_per_rank - g.cl_rem) *
             kScaleUpCacheLineElems -
         g.el_rem;
}

// Encodes DW6 (8 x 4-bit nibbles indexed by remote module_id in [0..7]):
//   bit 3 = connection_enabled (ce), bits [2:0] = remote_rank_index (rri).
// When `only_full_3link == true`, peers with `peer_links[p] < 3` are left disabled (ce=0)
// so healthy 3-link pairs run in one broadcast while degraded pairs run in Sub-step B.
inline uint32_t encode_dw6_all_peers(uint32_t my_rank, uint32_t world_size,
                                     const uint32_t* peer_mods, const int* peer_links,
                                     bool compact_slot, bool only_full_3link) noexcept {
  uint32_t dw6 = 0u;
  for (uint32_t p = 0u; p < world_size; ++p) {
    if (p == my_rank) continue;
    if (peer_links[p] <= 0) continue;
    if (only_full_3link && peer_links[p] < 3) continue;
    const uint32_t mod = peer_mods[p];
    if (mod >= 8u) continue;
    const uint32_t rri = compact_slot ? peer_slot_for(my_rank, p) : p;
    dw6 |= ((0x8u | (rri & 0x7u)) << (mod * 4u));
  }
  return dw6;
}

inline constexpr uint32_t encode_dw6_single_peer(uint32_t peer_mod, uint32_t rri = 0u) noexcept {
  return (peer_mod < 8u) ? ((0x8u | (rri & 0x7u)) << (peer_mod * 4u)) : 0u;
}

// Disjoint per-communicator SM1/SM3/ARC resource partition for comm_idx in [0..7].
struct ScaleUpArcResourcePlan {
  uint32_t comm_idx = 0u;
  uint32_t recv_ctxt_id = 0u;       // 0..7
  uint32_t send_ctxt_id = 8u;       // 8..15
  uint32_t sob_pool_index = 0u;     // 0..7 in nic_glbl_ctxt_v2_t::sob_pool[32]
  uint32_t sob_ring_base = 0u;      // 64 contiguous SM1 SOBs
  uint32_t sob_ring_count = 64u;
  uint32_t helper_sob_base = 0u;    // 8 contiguous SM1 helper SOBs (edma_done/step/init_ack)
  uint32_t sibo_done_rel_idx = 0u;  // relative to network_gp_sos_1 base
  uint32_t mon_ring_base = 0u;      // 128 contiguous SM1 monitors (64 dual-write pairs)
  uint32_t mon_helper_base = 0u;    // 8 contiguous SM1 helper monitors
  uint32_t sm3_long_so_idx = 0u;    // 8-aligned SM3 LongSO
  uint32_t long_mon_send = 0u;      // 4-aligned SM3 LongMonitor for scaleup_send
  uint32_t long_mon_recv = 0u;      // 4-aligned SM3 LongMonitor for scaleup_receive
  uint32_t fence_dep = 64u;         // 7-bit scheduler fence [64..127] (disjoint on each ARC)
  uint32_t fence_rdv = 65u;
  uint32_t fence_edma = 66u;
  uint32_t fence_aux = 67u;
};

struct ScaleUpPoolGeometry {
  uint32_t sm1_helper_sos_base = 512u;   // network_gp_sos_1 (size 256)
  uint32_t sm1_helper_sos_size = 256u;
  uint32_t sm1_ring_sos_lo_base = 896u;  // network_gp_sos_2 (size 256, comm_idx 0..3)
  uint32_t sm1_ring_sos_lo_size = 256u;
  uint32_t sm1_ring_sos_hi_base = 1280u; // network_gp_sos_3 (size 256, comm_idx 4..7)
  uint32_t sm1_ring_sos_hi_size = 256u;
  uint32_t sm1_mon_base = 512u;          // network_gp_monitors_0..2 contiguous (size 1152)
  uint32_t sm1_mon_total = 1152u;
  uint32_t sm3_lso_usable_base = 1600u;  // long_sos base + reserved prefix (8-aligned)
  uint32_t sm3_lso_end = 1920u;          // long_sos base + size
  uint32_t sm3_lmon_base = 1432u;        // network_long_monitors_3 (size 128, 4-aligned)
  uint32_t sm3_lmon_size = 128u;
};

inline ScaleUpArcResourcePlan plan_scaleup_arc_resources(
    uint32_t comm_idx, const ScaleUpPoolGeometry& g = ScaleUpPoolGeometry{}) {
  if (comm_idx >= kScaleUpMaxCommsPerDevice) {
    throw std::invalid_argument("scaleup_arc: comm_idx out of [0..7]");
  }
  const uint32_t need_ring_mons = kScaleUpMaxCommsPerDevice * kScaleUpSobRingCount * 2u;  // 1024
  const uint32_t need_helper_mons = kScaleUpMaxCommsPerDevice * kScaleUpHelperMonsPerComm;  // 64
  if (g.sm1_mon_total < need_ring_mons + need_helper_mons) {
    throw std::runtime_error("scaleup_arc: SM1 GP monitor pool too small for 8 comms");
  }
  if (g.sm1_helper_sos_size < kScaleUpMaxCommsPerDevice * kScaleUpHelperSobsPerComm) {
    throw std::runtime_error("scaleup_arc: SM1 helper SOB pool too small");
  }
  const bool use_lo = (comm_idx < 4u);
  const uint32_t ring_pool_base = use_lo ? g.sm1_ring_sos_lo_base : g.sm1_ring_sos_hi_base;
  const uint32_t ring_pool_size = use_lo ? g.sm1_ring_sos_lo_size : g.sm1_ring_sos_hi_size;
  const uint32_t ring_off = (comm_idx & 3u) * kScaleUpSobRingCount;
  if (ring_off + kScaleUpSobRingCount > ring_pool_size) {
    throw std::runtime_error("scaleup_arc: SM1 ring SOB pool too small");
  }
  const uint32_t lso_idx = g.sm3_lso_usable_base + comm_idx * 8u;
  if (g.sm3_lso_end < kScaleUpReservedTailLongSos ||
      lso_idx + 8u > g.sm3_lso_end - kScaleUpReservedTailLongSos) {
    throw std::runtime_error(
        "scaleup_arc: SM3 long_sos pool exhausted (tail 8 SOs reserved for DirectRuntime Lane 1)");
  }
  const uint32_t lmon_off = comm_idx * 8u;
  if (lmon_off + 8u > g.sm3_lmon_size) {
    throw std::runtime_error("scaleup_arc: SM3 network_long_monitors pool exhausted");
  }

  ScaleUpArcResourcePlan p{};
  p.comm_idx = comm_idx;
  p.recv_ctxt_id = comm_idx;
  p.send_ctxt_id = 8u + comm_idx;
  p.sob_pool_index = comm_idx;
  p.sob_ring_base = ring_pool_base + ring_off;
  p.sob_ring_count = kScaleUpSobRingCount;
  p.helper_sob_base = g.sm1_helper_sos_base + comm_idx * kScaleUpHelperSobsPerComm;
  p.sibo_done_rel_idx = comm_idx * kScaleUpHelperSobsPerComm;
  p.mon_ring_base = g.sm1_mon_base + comm_idx * (kScaleUpSobRingCount * 2u);
  p.mon_helper_base = g.sm1_mon_base + need_ring_mons + comm_idx * kScaleUpHelperMonsPerComm;
  p.sm3_long_so_idx = lso_idx;
  p.long_mon_send = g.sm3_lmon_base + lmon_off;
  p.long_mon_recv = g.sm3_lmon_base + lmon_off + 4u;
  comm_fence_ids(comm_idx, p.fence_dep, p.fence_rdv, p.fence_edma, p.fence_aux);
  return p;
}

struct DualLaneResourcePlan {
  ScaleUpArcResourcePlan lane0{};
  ScaleUpArcResourcePlan lane1{};
};

// Verifies 100% hardware disjointness between two concurrent ScaleUpArc lanes (Lane 0 & Lane 1)
// and proves neither collides with DirectRuntime's Lane 1 SM3 LongSO tail (`1912..1919`).
inline bool validate_scaleup_dual_lane_disjoint(
    const ScaleUpArcResourcePlan& a, const ScaleUpArcResourcePlan& b,
    uint32_t direct_lane1_long_so = 1912u) noexcept {
  auto spans_disjoint = [](uint32_t b0, uint32_t n0, uint32_t b1, uint32_t n1) noexcept -> bool {
    return (b0 + n0 <= b1) || (b1 + n1 <= b0);
  };
  if (a.comm_idx == b.comm_idx) return false;
  if (a.recv_ctxt_id == b.recv_ctxt_id || a.send_ctxt_id == b.send_ctxt_id ||
      a.recv_ctxt_id == b.send_ctxt_id || a.send_ctxt_id == b.recv_ctxt_id) {
    return false;
  }
  if (a.sob_pool_index == b.sob_pool_index) return false;
  if (!spans_disjoint(a.sob_ring_base, a.sob_ring_count, b.sob_ring_base, b.sob_ring_count)) {
    return false;
  }
  if (!spans_disjoint(a.helper_sob_base, kScaleUpHelperSobsPerComm,
                      b.helper_sob_base, kScaleUpHelperSobsPerComm)) {
    return false;
  }
  if (!spans_disjoint(a.mon_ring_base, a.sob_ring_count * 2u,
                      b.mon_ring_base, b.sob_ring_count * 2u)) {
    return false;
  }
  if (!spans_disjoint(a.mon_helper_base, kScaleUpHelperMonsPerComm,
                      b.mon_helper_base, kScaleUpHelperMonsPerComm)) {
    return false;
  }
  if (!spans_disjoint(a.sm3_long_so_idx, 8u, b.sm3_long_so_idx, 8u)) return false;
  if (!spans_disjoint(a.sm3_long_so_idx, 8u, direct_lane1_long_so, 8u)) return false;
  if (!spans_disjoint(b.sm3_long_so_idx, 8u, direct_lane1_long_so, 8u)) return false;
  // DirectRuntime Lane 0 (1920..1927) & comm_tpc (1928..1935)
  if (!spans_disjoint(a.sm3_long_so_idx, 8u, 1920u, 16u)) return false;
  if (!spans_disjoint(b.sm3_long_so_idx, 8u, 1920u, 16u)) return false;
  // All 4 SM3 LongMonitors (4-aligned, 4 monitors each) must be pairwise disjoint.
  const uint32_t lm[4] = {a.long_mon_send, a.long_mon_recv, b.long_mon_send, b.long_mon_recv};
  for (size_t i = 0u; i < 4u; ++i) {
    if ((lm[i] % 4u) != 0u) return false;
    for (size_t j = i + 1u; j < 4u; ++j) {
      if (!spans_disjoint(lm[i], 4u, lm[j], 4u)) return false;
    }
  }
  // All 8 scaleup ARC scheduler fence IDs must be disjoint and inside [64..127].
  const uint32_t fs[8] = {a.fence_dep, a.fence_rdv, a.fence_edma, a.fence_aux,
                          b.fence_dep, b.fence_rdv, b.fence_edma, b.fence_aux};
  for (size_t i = 0u; i < 8u; ++i) {
    if (fs[i] < 64u || fs[i] >= 128u) return false;
    for (size_t j = i + 1u; j < 8u; ++j) {
      if (fs[i] == fs[j]) return false;
    }
  }
  return true;
}

inline DualLaneResourcePlan plan_scaleup_dual_lane_resources(
    uint32_t lane0_comm_idx, uint32_t lane1_comm_idx,
    const ScaleUpPoolGeometry& g = ScaleUpPoolGeometry{}) {
  if (lane0_comm_idx == lane1_comm_idx) {
    throw std::invalid_argument(
        "scaleup_arc: dual-lane comm_idx must be distinct (lane0 == lane1 == " +
        std::to_string(lane0_comm_idx) + ")");
  }
  DualLaneResourcePlan dp{};
  dp.lane0 = plan_scaleup_arc_resources(lane0_comm_idx, g);
  dp.lane1 = plan_scaleup_arc_resources(lane1_comm_idx, g);
  const uint32_t direct_lane1_lso = g.sm3_lso_end - kScaleUpReservedTailLongSos;
  if (!validate_scaleup_dual_lane_disjoint(dp.lane0, dp.lane1, direct_lane1_lso)) {
    throw std::runtime_error("scaleup_arc: dual-lane hardware resource partition overlap");
  }
  return dp;
}

// Decomposes an arbitrary AllReduce element count into:
//   - a uniform prefix of `common_elems = (count / world_size) * world_size`
//     (every rank gets identical `per_rank_elems = count / world_size`), and
//   - an optional tail `tail_elems = count % world_size` (< world_size, <= 28 B)
//     handled via the 1-RTT small-inbox path so COLL_OPS never needs asymmetric sizes.
struct ArUniformSplit {
  size_t per_rank_elems = 0u;
  size_t common_elems = 0u;
  size_t common_bytes = 0u;
  size_t tail_elems = 0u;
  size_t tail_bytes = 0u;
};

inline constexpr ArUniformSplit split_ar_uniform_and_tail(size_t count, size_t elem_bytes,
                                                          uint32_t world_size) noexcept {
  ArUniformSplit s{};
  if (world_size == 0u) return s;
  s.per_rank_elems = count / world_size;
  s.common_elems = s.per_rank_elems * world_size;
  s.common_bytes = s.common_elems * elem_bytes;
  s.tail_elems = count - s.common_elems;
  s.tail_bytes = s.tail_elems * elem_bytes;
  return s;
}

// Chooses slice size for uniform >128 KiB AllReduce pipelining on eng_nic_scale_up.
inline size_t choose_scaleup_ar_slice_bytes(size_t chunk_bytes, size_t max_stage_chunk,
                                            size_t elem_bytes, uint32_t world_size,
                                            bool can_sibo_half, bool can_tpc,
                                            bool allow_slice) noexcept {
  if (chunk_bytes == 0u) return 0u;
  if (!allow_slice) return std::min(chunk_bytes, max_stage_chunk);
  size_t slice = choose_edma_reduce_slice_bytes(chunk_bytes, max_stage_chunk, elem_bytes);
  // 4c 1M FP32 SIBO (chunk=256K): 2x128K slices overlap P1(1) || SIBO(0) || P2(0) on scaleup_send.
  if (chunk_bytes > 131072u && chunk_bytes <= 262144u && can_sibo_half) {
    const size_t align = std::max<size_t>(256u, elem_bytes);
    const size_t half = (((chunk_bytes + 1u) / 2u + align - 1u) / align) * align;
    if (half < chunk_bytes && (half % elem_bytes) == 0u) slice = half;
  }
  // 8c: 4M BF16 AR (chunk=512K) runs 1x512K (single mme_attention1 hop);
  // 16M AR (chunk=2M) runs 2x1M to halve TPC hops while saturating 21 RDV NICs.
  if (world_size > 4u) {
    if (chunk_bytes > 262144u && chunk_bytes <= 524288u && chunk_bytes <= max_stage_chunk &&
        can_tpc && !can_sibo_half) {
      slice = chunk_bytes;
    } else if (chunk_bytes > 1048576u && chunk_bytes <= 2u * max_stage_chunk) {
      const size_t align = std::max<size_t>(256u, elem_bytes);
      const size_t half = (((chunk_bytes + 1u) / 2u + align - 1u) / align) * align;
      if (half <= max_stage_chunk && (half % elem_bytes) == 0u) slice = half;
    }
  }
  return slice;
}

// Sub-communicators (!sibo_ready) lazily allocate inbox_buf and red_stage_buf using
// K=2 banks (saving 10 MiB permanently on AG-only dp_2 and 8..16 MiB on tp_4),
// keeping DP2xTP4xEP8 net HBM dividend >= 233 MiB/card (and 245 MiB/card at startup).
inline constexpr uint32_t scaleup_red_stage_banks(bool sibo_ready) noexcept {
  return sibo_ready ? 4u : 2u;
}

struct DegradedRankPair {
  uint32_t a = 0u;
  uint32_t b = 0u;
  int num_links = 0;
};

// Enumerates all unordered rank pairs (a < b) whose healthy HLS2 link count is in [1, 2]
// in canonical ascending (a, b) order so every rank schedules degraded P2P pairs lockstep
// without bidirectional or ring deadlocks.
inline size_t collect_degraded_peer_pairs(uint32_t world_size, const uint32_t* rank_mods,
                                          const uint32_t* rank_health_masks,
                                          DegradedRankPair* out_pairs,
                                          size_t max_pairs) noexcept {
  if (!rank_mods || !rank_health_masks || !out_pairs || world_size < 2u || world_size > 8u) {
    return 0u;
  }
  size_t n = 0u;
  for (uint32_t a = 0u; a < world_size; ++a) {
    for (uint32_t b = a + 1u; b < world_size; ++b) {
      uint32_t lp[3]{}, rp[3]{};
      const int nl = filter_healthy_hls2_links(rank_mods[a], rank_mods[b],
                                               rank_health_masks[a], rank_health_masks[b],
                                               lp, rp);
      if (nl > 0 && nl < 3) {
        if (n < max_pairs) {
          out_pairs[n] = DegradedRankPair{a, b, nl};
        }
        ++n;
      }
    }
  }
  return std::min(n, max_pairs);
}

// P0-3 defense-in-depth: Deterministically partitions a global send_recv_batch graph into
// matched rounds so that EVERY rank has BOTH <= max_sob_per_round sends AND <= max_sob_per_round
// recvs in each round (default 64 == kScaleUpSobRingCount), keeping every (src->dst) send and
// its matching recv in the EXACT same round (zero cross-round deadlock, zero 64-SOB ring wrap).
inline uint32_t plan_scaleup_p2p_sob_rounds(
    uint32_t world_size,
    const uint32_t* recv_counts,
    const uint32_t (*recv_from)[kMaxP2pRecvs],
    uint32_t (*out_round)[kMaxP2pRecvs],
    uint32_t max_sob_per_round = kScaleUpSobRingCount) {
  if (!recv_counts || !recv_from || !out_round || world_size < 1u || world_size > 8u ||
      max_sob_per_round == 0u) {
    throw std::invalid_argument("scaleup_arc: invalid args to plan_scaleup_p2p_sob_rounds");
  }
  uint32_t round_sends[8]{};
  uint32_t round_recvs[8]{};
  uint32_t cur_round = 0u;
  bool any_transfer = false;
  for (uint32_t dst = 0u; dst < world_size; ++dst) {
    const uint32_t cnt = recv_counts[dst];
    if (cnt > kMaxP2pRecvs) {
      throw std::invalid_argument("scaleup_arc: recv_counts[dst] exceeds kMaxP2pRecvs");
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
      const uint32_t src = recv_from[dst][i];
      if (src >= world_size || src == dst) {
        throw std::invalid_argument("scaleup_arc: invalid src rank in plan_scaleup_p2p_sob_rounds");
      }
      if (round_sends[src] + 1u > max_sob_per_round ||
          round_recvs[dst] + 1u > max_sob_per_round) {
        ++cur_round;
        for (uint32_t r = 0u; r < 8u; ++r) {
          round_sends[r] = 0u;
          round_recvs[r] = 0u;
        }
      }
      out_round[dst][i] = cur_round;
      ++round_sends[src];
      ++round_recvs[dst];
      any_transfer = true;
    }
  }
  return any_transfer ? (cur_round + 1u) : 0u;
}

// -----------------------------------------------------------------------------
// P1-5 #1: Host-side 512 KiB CCB ring `completed_pi` backpressure tracker
// -----------------------------------------------------------------------------
// Tracks `(lso_target, submitted_pi)` checkpoints so host `push_cmd()` NEVER
// overwrites unconsumed ARC commands in the circular CCB buffer even under
// bursts of asynchronous collective submissions. Handles 32-bit `pi` wraparound
// cleanly via unsigned modular arithmetic.
class CcbBackpressureRing {
 public:
  static constexpr size_t kMaxCheckpoints = 128u;

  struct Checkpoint {
    uint64_t lso_target = 0u;
    uint32_t pi_end = 0u;
  };

  void reset(uint32_t ring_bytes, uint32_t cmd_align_bytes, uint32_t sub_align_bytes,
             uint32_t init_pi) noexcept {
    ring_size_ = ring_bytes;
    cmd_align_ = std::max<uint32_t>(4u, cmd_align_bytes);
    sub_align_ = std::max<uint32_t>(4u, sub_align_bytes);
    completed_pi_ = init_pi;
    head_ = 0u;
    count_ = 0u;
  }

  uint32_t completed_pi() const noexcept { return completed_pi_; }
  uint32_t ring_size() const noexcept { return ring_size_; }
  size_t pending_checkpoints() const noexcept { return count_; }

  // Worst-case CCB bytes needed for writing `cmd_bytes` plus alignment NOP padding
  // and trailing submission padding, plus one alignment guard quantum.
  uint32_t worst_case_need(uint32_t cmd_bytes) const noexcept {
    const uint32_t align = std::max(cmd_align_, sub_align_);
    return cmd_bytes + cmd_align_ + align;
  }

  uint32_t unretired_bytes(uint32_t cur_pi) const noexcept {
    return static_cast<uint32_t>(cur_pi - completed_pi_);
  }

  bool needs_reclaim(uint32_t cur_pi, uint32_t cmd_bytes) const noexcept {
    if (ring_size_ == 0u) return false;
    const uint64_t used = static_cast<uint64_t>(unretired_bytes(cur_pi));
    const uint64_t need = static_cast<uint64_t>(worst_case_need(cmd_bytes));
    return (used + need) >= static_cast<uint64_t>(ring_size_);
  }

  void record_submit(uint64_t lso_target, uint32_t submitted_pi) noexcept {
    if (lso_target == 0u) return;
    if (count_ > 0u) {
      const size_t last = (head_ + count_ - 1u) % kMaxCheckpoints;
      if (ckpts_[last].lso_target == lso_target) {
        ckpts_[last].pi_end = submitted_pi;
        return;
      }
    }
    if (count_ == kMaxCheckpoints) {
      // Coalesce the two oldest checkpoints conservatively (retiring the newer target
      // guarantees both old ranges are retired; preserves monotonic safety).
      head_ = (head_ + 1u) % kMaxCheckpoints;
      --count_;
    }
    const size_t pos = (head_ + count_) % kMaxCheckpoints;
    ckpts_[pos] = Checkpoint{lso_target, submitted_pi};
    ++count_;
  }

  void retire_up_to(uint64_t completed_lso) noexcept {
    while (count_ > 0u && ckpts_[head_].lso_target <= completed_lso) {
      completed_pi_ = ckpts_[head_].pi_end;
      head_ = (head_ + 1u) % kMaxCheckpoints;
      --count_;
    }
  }

  // Returns the oldest submitted LSO target whose completion frees enough CCB space
  // for `cmd_bytes` at `cur_pi`, or 0 if even draining every submitted checkpoint
  // cannot fit (e.g., a single unsubmitted batch itself exceeds the ring).
  uint64_t target_lso_to_free(uint32_t cur_pi, uint32_t cmd_bytes) const noexcept {
    if (!needs_reclaim(cur_pi, cmd_bytes)) return 0u;
    const uint64_t need = static_cast<uint64_t>(worst_case_need(cmd_bytes));
    for (size_t i = 0u; i < count_; ++i) {
      const Checkpoint& c = ckpts_[(head_ + i) % kMaxCheckpoints];
      const uint64_t rem = static_cast<uint64_t>(static_cast<uint32_t>(cur_pi - c.pi_end));
      if (rem + need < static_cast<uint64_t>(ring_size_)) {
        return c.lso_target;
      }
    }
    // Even draining all submitted checkpoints doesn't free enough room; still return
    // the newest submitted checkpoint if any so caller can drain submitted work before
    // failing closed on an oversized single batch.
    if (count_ > 0u) {
      const size_t last = (head_ + count_ - 1u) % kMaxCheckpoints;
      return ckpts_[last].lso_target;
    }
    return 0u;
  }

 private:
  uint32_t ring_size_ = 0u;
  uint32_t cmd_align_ = 256u;
  uint32_t sub_align_ = 256u;
  uint32_t completed_pi_ = 0u;
  std::array<Checkpoint, kMaxCheckpoints> ckpts_{};
  size_t head_ = 0u;
  size_t count_ = 0u;
};

// -----------------------------------------------------------------------------
// P1-5 #2: Bidirectional strict per-(src, dst) FIFO validation for send_recv_batch
// -----------------------------------------------------------------------------
// Hardware RDV SEND/RECV queues match strictly FIFO per ordered (src, dst) pair.
// Validates BOTH:
//   1. Exact per-peer count equality (rejects missing recvs AND orphan recvs with 0 tolerance).
//   2. Exact per-peer element-by-element byte-size equality in FIFO submission order
//      (rejects out-of-order swaps such as [4096, 8192] vs [8192, 4096]).
struct P2pSendDesc {
  uint32_t peer = 0u;
  uint64_t bytes = 0u;
};

inline bool validate_scaleup_p2p_fifo(
    uint32_t rank,
    uint32_t world_size,
    const std::vector<P2pSendDesc>& sends,
    const uint32_t* all_recv_counts,
    const uint32_t (*all_recv_from)[kMaxP2pRecvs],
    const uint64_t (*all_recv_bytes)[kMaxP2pRecvs],
    std::vector<uint32_t>& out_send_match_idx,
    std::string& out_error) {
  out_send_match_idx.assign(sends.size(), 0u);
  out_error.clear();
  if (world_size < 1u || world_size > 8u || rank >= world_size ||
      !all_recv_counts || !all_recv_from || !all_recv_bytes) {
    out_error = "scaleup_arc::send_recv_batch: invalid FIFO validator arguments";
    return false;
  }

  for (uint32_t p = 0u; p < world_size; ++p) {
    if (p == rank) continue;
    const uint32_t p_rcnt = all_recv_counts[p];
    if (p_rcnt > kMaxP2pRecvs) {
      out_error = "scaleup_arc::send_recv_batch: peer " + std::to_string(p) +
                  " recv count exceeds kMaxP2pRecvs";
      return false;
    }

    // Collect ordered sends from `rank -> p` and ordered recvs on `p` expecting `rank`.
    std::vector<size_t> send_idxs;
    for (size_t si = 0u; si < sends.size(); ++si) {
      if (sends[si].peer == p) send_idxs.push_back(si);
    }
    std::vector<uint32_t> recv_idxs;
    for (uint32_t ri = 0u; ri < p_rcnt; ++ri) {
      if (all_recv_from[p][ri] == rank) recv_idxs.push_back(ri);
    }

    if (send_idxs.size() != recv_idxs.size()) {
      if (send_idxs.size() < recv_idxs.size()) {
        out_error = "scaleup_arc::send_recv_batch: orphan recv detected on peer " +
                    std::to_string(p) + " from rank " + std::to_string(rank) +
                    " (sends=" + std::to_string(send_idxs.size()) +
                    ", recvs=" + std::to_string(recv_idxs.size()) + ")";
      } else {
        out_error = "scaleup_arc::send_recv_batch: unmatched send to peer " +
                    std::to_string(p) + " from rank " + std::to_string(rank) +
                    " (sends=" + std::to_string(send_idxs.size()) +
                    ", recvs=" + std::to_string(recv_idxs.size()) + ")";
      }
      return false;
    }

    for (size_t k = 0u; k < send_idxs.size(); ++k) {
      const size_t si = send_idxs[k];
      const uint32_t ri = recv_idxs[k];
      if (sends[si].bytes != all_recv_bytes[p][ri]) {
        out_error = "scaleup_arc::send_recv_batch: FIFO byte mismatch on (" +
                    std::to_string(rank) + "->" + std::to_string(p) + ") seq#" +
                    std::to_string(k) + " (send_bytes=" + std::to_string(sends[si].bytes) +
                    ", recv_bytes=" + std::to_string(all_recv_bytes[p][ri]) + ")";
        return false;
      }
      out_send_match_idx[si] = ri;
    }
  }
  return true;
}

struct ScaleUpP2pRecvPkt {
  uint32_t count = 0u;
  uint32_t from[kMaxP2pRecvs]{};
  uint64_t addr[kMaxP2pRecvs]{};
  uint64_t bytes[kMaxP2pRecvs]{};
};
static_assert(sizeof(ScaleUpP2pRecvPkt) <= 1024u, "ScaleUpP2pRecvPkt fits OOB chunk");

// Collective lockstep P2P pre-validation + bidirectional FIFO consensus gate.
// Guarantees EVERY rank enters BOTH `allgather_fn` rounds unconditionally even when a single
// rank encounters a local error (OOB registered-buffer overrun, null addr, peer out-of-range,
// or >32 local recvs), eliminating ShmCoord barrier desync / deadlock on asymmetric failures.
template <typename OpT, typename AllGatherFn>
inline void prepare_and_validate_scaleup_p2p_collective(
    uint32_t rank,
    uint32_t world_size,
    const std::vector<OpT>& ops,
    const RegisteredBufferTable& reg_table,
    uint64_t& va_reg_cache_hits,
    AllGatherFn&& allgather_fn,
    std::vector<OpT>& out_sends,
    std::vector<OpT>& out_recvs,
    uint32_t (&out_recv_counts)[8],
    uint32_t (&out_recv_from)[8][kMaxP2pRecvs],
    std::vector<uint32_t>& out_send_match_idx) {
  out_sends.clear();
  out_recvs.clear();
  out_sends.reserve(ops.size());
  out_recvs.reserve(ops.size());
  for (uint32_t p = 0u; p < 8u; ++p) out_recv_counts[p] = 0u;

  ScaleUpP2pRecvPkt mine{};
  std::string local_pre_err;
  bool local_pre_is_oob = false;
  uint64_t local_reg_hits = 0u;

  for (const auto& op : ops) {
    if (op.bytes == 0u) continue;
    if (op.peer < 0 || static_cast<uint32_t>(op.peer) >= world_size ||
        static_cast<uint32_t>(op.peer) == rank) {
      local_pre_err = "scaleup_arc::send_recv_batch: peer rank out of range";
      break;
    }
    if (op.addr == 0u) {
      local_pre_err = "scaleup_arc::send_recv_batch: null device address";
      break;
    }
    const auto reg_st = reg_table.check_local_bounds(op.addr, op.bytes);
    if (reg_st == RegisteredBufferTable::LookupStatus::OutOfBoundsOverflow) {
      local_pre_err =
          "scaleup_arc::send_recv_batch: transfer range overruns registered buffer bounds";
      local_pre_is_oob = true;
      break;
    }
    if (reg_st == RegisteredBufferTable::LookupStatus::Hit) {
      ++local_reg_hits;
    }
    if (op.is_send) {
      out_sends.push_back(op);
    } else {
      if (mine.count >= kMaxP2pRecvs) {
        local_pre_err =
            "scaleup_arc::send_recv_batch: at most 32 recv ops per rank are supported";
        break;
      }
      mine.from[mine.count] = static_cast<uint32_t>(op.peer);
      mine.addr[mine.count] = op.addr;
      mine.bytes[mine.count] = static_cast<uint64_t>(op.bytes);
      ++mine.count;
      out_recvs.push_back(op);
    }
  }
  if (!local_pre_err.empty()) {
    mine = ScaleUpP2pRecvPkt{};
    out_sends.clear();
    out_recvs.clear();
  }

  std::array<ScaleUpP2pRecvPkt, 8> all{};
  allgather_fn(&mine, all.data(), sizeof(ScaleUpP2pRecvPkt));

  uint64_t recv_bytes[8][kMaxP2pRecvs]{};
  for (uint32_t p = 0u; p < world_size; ++p) {
    out_recv_counts[p] = all[p].count;
    for (uint32_t i = 0u; i < all[p].count && i < kMaxP2pRecvs; ++i) {
      out_recv_from[p][i] = all[p].from[i];
      recv_bytes[p][i] = all[p].bytes[i];
    }
  }

  std::vector<P2pSendDesc> send_descs;
  send_descs.reserve(out_sends.size());
  for (const auto& op : out_sends) {
    send_descs.push_back(P2pSendDesc{
        static_cast<uint32_t>(op.peer), static_cast<uint64_t>(op.bytes)});
  }
  std::string fifo_err;
  const bool local_valid =
      local_pre_err.empty() &&
      validate_scaleup_p2p_fifo(rank, world_size, send_descs, out_recv_counts, out_recv_from,
                                recv_bytes, out_send_match_idx, fifo_err);

  uint8_t my_valid = local_valid ? 1u : 0u;
  std::array<uint8_t, 8> all_valid{};
  allgather_fn(&my_valid, all_valid.data(), sizeof(uint8_t));

  if (!local_pre_err.empty()) {
    if (local_pre_is_oob) throw std::out_of_range(local_pre_err);
    throw std::invalid_argument(local_pre_err);
  }
  if (!local_valid) {
    throw std::invalid_argument(fifo_err);
  }
  for (uint32_t p = 0u; p < world_size; ++p) {
    if (all_valid[p] == 0u) {
      throw std::invalid_argument(
          "scaleup_arc::send_recv_batch: peer " + std::to_string(p) +
          " rejected mismatched, out-of-order, or orphan P2P batch");
    }
  }
  va_reg_cache_hits += local_reg_hits;
}

}  // namespace g2m::comm_detail
