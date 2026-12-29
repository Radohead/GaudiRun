// SPDX-License-Identifier: Apache-2.0
// Pure-host Gaudi2 RDMA WQE encoders, HLS2 scale-up wiring, 3-link striping,
// Split-Half sizing, collective RegisteredBufferTable, Sync-Manager register
// encoders, GP SOB pool budget, and the Double Hardware Mask Guard
// (zero RDMA/SCAL headers; unit-tested directly on host under Release + UBSan).
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace g2m::comm_detail {

// Tail 8 SM3 LongSOs [1912..1919] of SM3 `long_sos` [1472..1920) are permanently reserved
// across ALL native comm backends (ScaleUpArc & HostWqe) for DirectRuntime's Lane 1
// SM2->SM3 hardware bridge (`hcl_out_long_so[1] = 1912`, Fence 59).
inline constexpr uint32_t kDirectLane1ReservedTailLongSos = 8u;
inline constexpr uint32_t kSm3TotalLongSos = 8192u;

// Pure-host SSOT predicate for external SM3 LongSO indices (non-zero, 4-aligned,
// 4-word 60-bit LongSO [idx..idx+3] strictly within SM3's 8192-SOB address space).
inline constexpr bool is_valid_sm3_wait_long_so_idx(uint32_t sm3_long_so_idx) noexcept {
  return sm3_long_so_idx != 0u && (sm3_long_so_idx % 4u) == 0u &&
         sm3_long_so_idx <= kSm3TotalLongSos - 4u;
}

// Fail-Closed validator for external SM3 LongSO wait targets across ScaleUpArc & HostWqe.
inline void validate_sm3_wait_long_so_idx(uint32_t sm3_long_so_idx,
                                          const char* site = "Comm::wait_long_so") {
  if (!is_valid_sm3_wait_long_so_idx(sm3_long_so_idx)) {
    throw std::invalid_argument(
        std::string(site ? site : "Comm::wait_long_so") +
        ": SM3 Long SO index must be non-zero, 4-aligned, and <= 8188 (got " +
        std::to_string(sm3_long_so_idx) + ")");
  }
}

// Exception-safe RAII snapshot/rollback guard for pending SM3 wait queues.
// Restores `vec` to its pre-call state unless `commit()` is invoked after the collective succeeds.
template <typename VecT>
class ScopedVectorRollback {
 public:
  explicit ScopedVectorRollback(VecT& vec) : vec_(vec), saved_(vec) {}
  ScopedVectorRollback(const ScopedVectorRollback&) = delete;
  ScopedVectorRollback& operator=(const ScopedVectorRollback&) = delete;
  ~ScopedVectorRollback() noexcept {
    if (!committed_) {
      vec_ = std::move(saved_);
    }
  }
  void commit() noexcept { committed_ = true; }

 private:
  VecT& vec_;
  VecT saved_;
  bool committed_ = false;
};

// -----------------------------------------------------------------------------
// HLS2 8-Card Scale-Up Physical Wiring (/opt/habanalabs/qual/gaudi2/bin/hls2.json)
// Every pair (mod_a, mod_b) has 3 direct 100GbE links (37.5 GB/s uni / 75 GB/s bi).
// External scale-out ports {8, 22, 23} have peer == -1.
// -----------------------------------------------------------------------------
inline constexpr int kHls2Peer[8][24] = {
    {3, 3, 7, 3, 7, 7, 4, 4, -1, 4, 2, 2, 2, 1, 1, 1, 6, 6, 6, 5, 5, 5, -1, -1},
    {2, 2, 6, 2, 6, 6, 5, 5, -1, 5, 7, 7, 7, 0, 0, 0, 3, 3, 3, 4, 4, 4, -1, -1},
    {1, 1, 5, 1, 5, 5, 6, 6, -1, 6, 3, 3, 3, 4, 4, 4, 0, 0, 0, 7, 7, 7, -1, -1},
    {0, 0, 4, 0, 4, 4, 7, 7, -1, 7, 2, 2, 2, 5, 5, 5, 1, 1, 1, 6, 6, 6, -1, -1},
    {7, 7, 3, 7, 3, 3, 0, 0, -1, 0, 5, 5, 5, 2, 2, 2, 6, 6, 6, 1, 1, 1, -1, -1},
    {6, 6, 2, 6, 2, 2, 1, 1, -1, 1, 4, 4, 4, 3, 3, 3, 7, 7, 7, 0, 0, 0, -1, -1},
    {5, 5, 1, 5, 1, 1, 2, 2, -1, 2, 4, 4, 4, 7, 7, 7, 0, 0, 0, 3, 3, 3, -1, -1},
    {4, 4, 0, 4, 0, 0, 3, 3, -1, 3, 1, 1, 1, 6, 6, 6, 5, 5, 5, 2, 2, 2, -1, -1},
};

inline constexpr int kHls2DestPort[8][24] = {
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 16, 17, 18, 13, 14, 15, 16, 17, 18, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15, 10, 11, 12, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15, 10, 11, 12, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 16, 17, 18, 13, 14, 15, 16, 17, 18, 19, 20, 21, -1, -1},
    {0, 1, 2, 3, 4, 5, 6, 7, -1, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, -1, -1},
};

// Returns the number of direct HLS2 scale-up links (3 for distinct module IDs in [0..7]),
// ordered consistently by canonical pair order so rank 0 link[k] connects directly to
// rank 1 link[k]!
inline int find_hls2_scaleup_links(uint32_t local_mod, uint32_t peer_mod,
                                   uint32_t local_hw_ports[3],
                                   uint32_t peer_hw_ports[3]) noexcept {
  if (local_mod >= 8u || peer_mod >= 8u || local_mod == peer_mod) return 0;
  // Sort links by the smaller module_id's port index so both endpoints pair link[k] <-> link[k].
  struct Pair { uint32_t loc; uint32_t rem; uint32_t sort_key; };
  Pair pairs[3]{};
  int n = 0;
  for (uint32_t p = 0; p < 24u && n < 3; ++p) {
    if (kHls2Peer[local_mod][p] == static_cast<int>(peer_mod)) {
      const uint32_t dst_p = static_cast<uint32_t>(kHls2DestPort[local_mod][p]);
      const uint32_t key = (local_mod < peer_mod) ? p : dst_p;
      pairs[n++] = Pair{p, dst_p, key};
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      if (pairs[j].sort_key < pairs[i].sort_key) {
        std::swap(pairs[i], pairs[j]);
      }
    }
  }
  for (int i = 0; i < n; ++i) {
    local_hw_ports[i] = pairs[i].loc;
    peer_hw_ports[i] = pairs[i].rem;
  }
  return n;
}

// Returns 0..3 symmetrically ordered active HLS2 scale-up links after filtering out
// any port whose health bit is 0 on EITHER local or peer end (e.g. masking
// (mod 6, hw_port 5) <-> (mod 1, hw_port 5) degrades symmetrically to {2, 4}).
inline int filter_healthy_hls2_links(uint32_t local_mod, uint32_t peer_mod,
                                     uint32_t local_healthy_mask,
                                     uint32_t peer_healthy_mask,
                                     uint32_t local_hw_ports[3],
                                     uint32_t peer_hw_ports[3]) noexcept {
  local_hw_ports[0] = local_hw_ports[1] = local_hw_ports[2] = 0u;
  peer_hw_ports[0] = peer_hw_ports[1] = peer_hw_ports[2] = 0u;
  uint32_t all_loc[3]{}, all_rem[3]{};
  const int total = find_hls2_scaleup_links(local_mod, peer_mod, all_loc, all_rem);
  int out = 0;
  for (int i = 0; i < total; ++i) {
    const uint32_t lp = all_loc[i];
    const uint32_t rp = all_rem[i];
    const bool loc_ok = (lp < 24u) && ((local_healthy_mask & (1u << lp)) != 0u);
    const bool rem_ok = (rp < 24u) && ((peer_healthy_mask & (1u << rp)) != 0u);
    if (loc_ok && rem_ok) {
      local_hw_ports[out] = lp;
      peer_hw_ports[out] = rp;
      ++out;
    }
  }
  return out;
}

// Builds the kernel driver's exact dense 0-based HW port -> 1-based IB port mapping
// (drivers/infiniband/hw/hbl/hbl_main.c: hdev->hbl_to_ib_port_map).
// Note: when external scale-out ports {8, 22, 23} are disabled in hw_ports_mask
// (e.g. 0x3FFEFF = 21 active scale-up ports), IB ports are numbered densely 1..21,
// so hw_port 9..21 map to ib_port 9..21 (NOT hw_port + 1!). Disabled ports map to 0.
inline uint32_t build_hw_to_ib_port_map(uint64_t hw_ports_mask,
                                       uint32_t hw_to_ib[24]) noexcept {
  uint32_t ib_port = 0u;
  for (uint32_t hw = 0u; hw < 24u; ++hw) {
    if ((hw_ports_mask & (1ULL << hw)) != 0ULL) {
      hw_to_ib[hw] = ++ib_port;
    } else {
      hw_to_ib[hw] = 0u;
    }
  }
  return ib_port;
}

// Compact peer-array slot for `src_rank` inside a rank-local array that omits the
// destination rank itself (world_size - 1 slots, densely packed in rank order).
inline constexpr uint32_t peer_slot_for(uint32_t dst_rank, uint32_t src_rank) noexcept {
  return (src_rank < dst_rank) ? src_rank : (src_rank - 1u);
}

// -----------------------------------------------------------------------------
// Gaudi2 NIC Doorbell LBU & 32B SWQ / 16B RWQ Hardware Descriptors
// -----------------------------------------------------------------------------
inline constexpr uint64_t kNic0Umr0DbBase = 0x1000007FFD400000ULL;
inline constexpr uint64_t kWqeOpcodeLinear = 2ULL;
inline constexpr uint64_t kWqeCompSob      = 1ULL;  // completion_type = 1 (SOB)
inline constexpr uint32_t kRedBf16Add      = 1u | (0x6u << 1) | (0x0u << 5);  // 0x0D
inline constexpr uint32_t kRedFp32Add      = 1u | (0x7u << 1) | (0x0u << 5);  // 0x0F
static_assert(kRedFp32Add == 0x0Fu, "kRedFp32Add must equal 0x0F");
inline constexpr uint32_t kMaxP2pRecvs     = 32u;
inline constexpr uint32_t kSuMaxWqeBytes   = 8u * 1024u * 1024u;  // 8 MiB max single WQE

struct alignas(32) Gaudi2SqWqe {
  uint64_t data[4];
};
struct alignas(16) Gaudi2RqWqe {
  uint64_t data[2];
};
static_assert(sizeof(Gaudi2SqWqe) == 32u, "Gaudi2SqWqe must be 32 bytes");
static_assert(sizeof(Gaudi2RqWqe) == 16u, "Gaudi2RqWqe must be 16 bytes");

inline constexpr uint64_t nic_db_lbu(uint32_t hw_port, uint32_t uf_num,
                                     uint32_t regs_off) noexcept {
  const uint32_t db_hw = (uf_num > 0u) ? (uf_num - 1u) : 0u;
  return kNic0Umr0DbBase +
         static_cast<uint64_t>(hw_port / 2u) * 0x80000ULL +
         static_cast<uint64_t>(hw_port % 2u) * 0x20000ULL +
         static_cast<uint64_t>(db_hw / 2u) * 0x1000ULL +
         static_cast<uint64_t>(regs_off & 0xFFFu);
}

inline constexpr Gaudi2SqWqe encode_sq_wqe_sob(uint32_t idx, uint64_t lva, uint64_t rva,
                                               uint32_t bytes, uint64_t rsob_addr,
                                               uint32_t sob_val, uint32_t red_cfg) noexcept {
  Gaudi2SqWqe w{};
  w.data[0] = kWqeOpcodeLinear |
              (static_cast<uint64_t>(idx & 0xFFu) << 8) |
              (static_cast<uint64_t>(red_cfg & 0x1FFFu) << 16) |
              (1ULL << 31) |  // ackreq = 1
              (static_cast<uint64_t>(bytes) << 32);
  w.data[1] = lva;
  w.data[2] = rva;
  w.data[3] = static_cast<uint64_t>(sob_val) |
              ((rsob_addr & 0x7FFFFFFULL) << 32) |
              (kWqeCompSob << 62);
  return w;
}

inline constexpr Gaudi2SqWqe encode_sq_wqe_no_comp(uint32_t idx, uint64_t lva, uint64_t rva,
                                                   uint32_t bytes, uint32_t red_cfg) noexcept {
  Gaudi2SqWqe w{};
  w.data[0] = kWqeOpcodeLinear |
              (static_cast<uint64_t>(idx & 0xFFu) << 8) |
              (static_cast<uint64_t>(red_cfg & 0x1FFFu) << 16) |
              (static_cast<uint64_t>(bytes) << 32);
  w.data[1] = lva;
  w.data[2] = rva;
  w.data[3] = 0ULL;  // completion_type = 0 (no SOB), ackreq = 0
  return w;
}

inline constexpr Gaudi2RqWqe encode_rq_wqe_noop(uint32_t idx, uint32_t bytes) noexcept {
  Gaudi2RqWqe w{};
  w.data[0] = kWqeOpcodeLinear | (static_cast<uint64_t>(idx & 0xFFu) << 8);
  w.data[1] = static_cast<uint64_t>(bytes);
  return w;
}

// Local sender-side ACK completion SOB write (completion_type=1, sob_command=SOB_ADD(1),
// local_sync_object_data=1). Fires on the sender card when the peer RoCE ACK arrives,
// proving the sender NIC has finished reading local HBM and retired this WQE!
inline constexpr Gaudi2RqWqe encode_rq_wqe_local_sob(uint32_t idx, uint32_t bytes,
                                                     uint64_t lsob_addr) noexcept {
  Gaudi2RqWqe w{};
  w.data[0] = kWqeOpcodeLinear |
              (static_cast<uint64_t>(idx & 0xFFu) << 8) |
              (1ULL << 31) |                           // sob_command = SOB_ADD (1)
              ((lsob_addr & 0x7FFFFFFULL) << 32) |     // local_sync_object[26:0]
              (1ULL << 59) |                           // local_sync_object_data = 1
              (kWqeCompSob << 62);                     // completion_type = 1 (SOB)
  w.data[1] = static_cast<uint64_t>(bytes);
  return w;
}

// -----------------------------------------------------------------------------
// 1..3-Link 128B-Aligned Striping & BF16 Split-Half Geometry
// -----------------------------------------------------------------------------
inline int stripe_bytes(size_t total_bytes, int max_links,
                        size_t off[3], size_t len[3]) noexcept {
  off[0] = off[1] = off[2] = 0;
  len[0] = len[1] = len[2] = 0;
  if (total_bytes == 0u) return 0;
  const int nl = std::max(1, std::min(3, max_links));
  if (nl == 1 || total_bytes <= 32768u) {
    len[0] = total_bytes;
    return 1;
  }
  if (nl == 2) {
    const size_t c0 = (total_bytes / 2u) & ~size_t(127u);
    if (c0 == 0u) {
      len[0] = total_bytes;
      return 1;
    }
    len[0] = c0;
    off[1] = c0;
    len[1] = total_bytes - c0;
    return 2;
  }
  const size_t c0 = (total_bytes / 3u) & ~size_t(127u);
  if (c0 == 0u) {
    len[0] = total_bytes;
    return 1;
  }
  len[0] = c0;
  off[1] = c0;
  len[1] = c0;
  off[2] = c0 * 2u;
  len[2] = total_bytes - off[2];
  return 3;
}

inline uint32_t count_striped_wqes(size_t total_bytes, int max_links,
                                   uint32_t max_wqe_bytes = kSuMaxWqeBytes) noexcept {
  size_t off[3]{}, len[3]{};
  const int n = stripe_bytes(total_bytes, max_links, off, len);
  uint32_t total = 0;
  for (int i = 0; i < n; ++i) {
    total += static_cast<uint32_t>((len[i] + max_wqe_bytes - 1u) / max_wqe_bytes);
  }
  return total;
}

// Number of active link stripes (0..3) for tail-WQE single-SOB completion counting.
inline uint32_t count_striped_links(size_t total_bytes, int max_links) noexcept {
  size_t off[3]{}, len[3]{};
  return static_cast<uint32_t>(stripe_bytes(total_bytes, max_links, off, len));
}

// -----------------------------------------------------------------------------
// Dual-QP Per Physical Port Striping (breaks Gaudi2 QPC_REQ_BURST_SIZE=16 TXS
// re-arbitration bubble: raises per-link goodput from ~11.2 to ~12.15 GB/s).
// -----------------------------------------------------------------------------
inline constexpr size_t kDualQpMinStripeBytes = 128u * 1024u;
inline constexpr size_t kDualQpMinStripeBytes8c = 256u * 1024u;

// Per-world-size minimum per-link stripe length before splitting across 2 QPs/port.
// On W<=4 (<=9 ports), >=128 KiB amortizes +9 extra DBs/SOBs. On W>4 (e.g. 8c=21 ports),
// 170.6 KiB/link (8c 4M AG/RS) pays +21 extra PCIe WQE fetches/DBs/SOBs (~2.5 us) to hide
// only 1 TXS burst (~0.87 us); raising the W>4 threshold to 256 KiB keeps 1 QP/port on
// 8c 4M (21 DBs) while preserving Dual-QP on 8c 16M/32M AR (341 KiB) & AG/RS (682K/1.36M).
inline constexpr size_t dual_qp_min_stripe_bytes(uint32_t world_size) noexcept {
  return (world_size > 4u) ? kDualQpMinStripeBytes8c : kDualQpMinStripeBytes;
}

// Splits one physical link's byte stripe [stripe_off, stripe_off + stripe_len)
// across 1 or 2 QPs on the same physical port (128B-aligned boundary).
// `min_stripe_bytes` is intentionally required (no default) so TX and RX callers on
// W>4 can never silently diverge to 128 KiB and deadlock on SOB counts.
inline int split_link_dual_qp(size_t stripe_off, size_t stripe_len, bool dual_qp_enabled,
                              size_t q_off[2], size_t q_len[2],
                              size_t min_stripe_bytes) noexcept {
  q_off[0] = stripe_off;
  q_len[0] = 0u;
  q_off[1] = stripe_off;
  q_len[1] = 0u;
  if (stripe_len == 0u) return 0;
  if (!dual_qp_enabled || stripe_len < min_stripe_bytes) {
    q_len[0] = stripe_len;
    return 1;
  }
  const size_t half = (stripe_len / 2u) & ~size_t(127u);
  if (half == 0u || half >= stripe_len) {
    q_len[0] = stripe_len;
    return 1;
  }
  q_off[0] = stripe_off;
  q_len[0] = half;
  q_off[1] = stripe_off + half;
  q_len[1] = stripe_len - half;
  return 2;
}

// Returns the exact number of tail-WQE completion SOBs across all active (link, qp)
// streams for a transfer of `total_bytes` over `max_links` physical ports.
// `min_stripe_bytes` is required so TX/RX SOB accounting stays symmetric across all world sizes.
inline uint32_t count_striped_qps(size_t total_bytes, int max_links,
                                  bool dual_qp_enabled,
                                  size_t min_stripe_bytes) noexcept {
  if (total_bytes == 0u) return 0u;
  size_t off[3]{}, len[3]{};
  const int nl = stripe_bytes(total_bytes, max_links, off, len);
  uint32_t n = 0u;
  for (int l = 0; l < nl; ++l) {
    size_t qoff[2]{}, qlen[2]{};
    n += static_cast<uint32_t>(
        split_link_dual_qp(off[l], len[l], dual_qp_enabled, qoff, qlen, min_stripe_bytes));
  }
  return n;
}

// Partition `count` elements of `elem_bytes` (supports BF16=2B, FP32=4B, or any
// divisor of 128B) across `world_size` in [2, 8] into non-empty byte slices
// [off[r], off[r] + len[r]). Aligns the first (world_size - 1) boundaries to 128B
// when total_bytes >= 128 * world_size; otherwise splits evenly by element count.
inline void split_chunks_bytes(size_t count, size_t elem_bytes, uint32_t world_size,
                               size_t off[8], size_t len[8]) {
  for (uint32_t r = 0u; r < 8u; ++r) {
    off[r] = 0u;
    len[r] = 0u;
  }
  if (elem_bytes == 0u || elem_bytes > 128u || (128u % elem_bytes) != 0u) {
    throw std::invalid_argument(
        "Comm: elem_bytes must divide 128 (got " + std::to_string(elem_bytes) + ")");
  }
  if (world_size < 2u || world_size > 8u) {
    throw std::invalid_argument(
        "Comm: world_size must be in [2, 8] (got " + std::to_string(world_size) + ")");
  }
  if (count < world_size) {
    throw std::invalid_argument(
        "Comm::all_reduce: count must be >= world_size (" +
        std::to_string(world_size) + ", got " + std::to_string(count) + ")");
  }
  if (count > std::numeric_limits<size_t>::max() / elem_bytes) {
    throw std::invalid_argument("Comm::all_reduce: count overflows byte size");
  }
  const size_t total_bytes = count * elem_bytes;
  if (total_bytes >= 128u * static_cast<size_t>(world_size)) {
    size_t chunk = (total_bytes / world_size) & ~size_t(127u);
    if (chunk == 0u) chunk = 128u;
    size_t cur = 0u;
    for (uint32_t r = 0u; r + 1u < world_size; ++r) {
      off[r] = cur;
      len[r] = chunk;
      cur += chunk;
    }
    off[world_size - 1u] = cur;
    len[world_size - 1u] = total_bytes - cur;
  } else {
    const size_t q = count / world_size;
    const size_t rem = count % world_size;
    size_t cur = 0u;
    for (uint32_t r = 0u; r < world_size; ++r) {
      const size_t elems = q + (r < rem ? 1u : 0u);
      off[r] = cur;
      len[r] = elems * elem_bytes;
      cur += len[r];
    }
  }
}

// Partition `count` BF16 elements (count >= world_size, world_size in [2, 8]) into
// `world_size` non-empty byte slices [off[r], off[r] + len[r]).
inline void split_chunks_bf16(size_t count, uint32_t world_size,
                              size_t off[8], size_t len[8]) {
  split_chunks_bytes(count, 2u, world_size, off, len);
}

// Split `count` BF16 elements (count >= 2, even) into two non-empty halves [0, h0) and [h0, N).
// Aligns the split point to 128B when total bytes >= 256B for optimal HBM/NIC burst alignment.
inline void split_half_bf16(size_t count, size_t& half0_bytes, size_t& half1_bytes) {
  if (count < 2u || (count % 2u) != 0u) {
    throw std::invalid_argument(
        "Comm::all_reduce(BF16): count must be an even integer >= 2 (got " +
        std::to_string(count) + ")");
  }
  size_t off[8]{}, len[8]{};
  split_chunks_bf16(count, 2u, off, len);
  half0_bytes = len[0];
  half1_bytes = len[1];
}

// Disjoint 7-bit hardware scheduler ARC fence block per Comm stream index [0..7].
// Keeps [0..31] for SCAL internal, [32..63] for Compute/PDMA, [64..127] for 8 Comm streams.
inline void comm_fence_ids(uint32_t comm_stream_idx,
                           uint32_t& dep, uint32_t& rtr,
                           uint32_t& p1, uint32_t& p2) noexcept {
  const uint32_t base = 64u + (comm_stream_idx & 7u) * 8u;
  dep = base + 0u;
  rtr = base + 1u;
  p1  = base + 2u;
  p2  = base + 3u;
}

// Static, allocation-free per-link QP depth & 15-bit GP SOB capacity validator
// shared by Eager and Capture pre-flight checks BEFORE any device or graph mutation.
// `chunk_len[r]` gives rank r's shard byte length (AllReduce: split_chunks_bf16;
// RS/AG/A2A: uniform chunk_bytes for all r in [0, world_size)).
inline void validate_static_collective_wqe_budget(
    const char* op_name,
    bool is_two_phase,
    uint32_t rank,
    uint32_t world_size,
    const size_t chunk_len[8],
    const int peer_num_links[8],
    const uint32_t peer_wq_size[8],
    uint32_t max_wqe_bytes = kSuMaxWqeBytes,
    bool dual_qp_enabled = false) {
  auto ceil_div_u64 = [](uint64_t num, uint64_t den) noexcept -> uint64_t {
    return (num / den) + ((num % den) != 0ull ? 1ull : 0ull);
  };
  const size_t min_dual_stripe = dual_qp_min_stripe_bytes(world_size);
  auto striped_wqe_count_u64 = [&](size_t bytes, int max_links) noexcept -> uint64_t {
    size_t off[3]{}, len[3]{};
    const int nl = stripe_bytes(bytes, max_links, off, len);
    uint64_t total = 0ull;
    for (int l = 0; l < nl; ++l) {
      size_t qoff[2]{}, qlen[2]{};
      const int nq = split_link_dual_qp(off[l], len[l], dual_qp_enabled, qoff, qlen, min_dual_stripe);
      for (int q = 0; q < nq; ++q) {
        total += ceil_div_u64(static_cast<uint64_t>(qlen[q]), max_wqe_bytes);
      }
    }
    return total;
  };

  uint64_t p1_tx = 0ull, p1_rx = 0ull;
  uint64_t p2_tx = 0ull, p2_rx = 0ull;
  const int max_qps = dual_qp_enabled ? 2 : 1;
  for (uint32_t p = 0u; p < world_size; ++p) {
    if (p == rank) continue;
    const int nlinks = peer_num_links[p];
    const uint32_t wq_cap = peer_wq_size[p];
    uint64_t qp_wqes[6] = {1ull, 0ull, 0ull, 0ull, 0ull, 0ull};  // Phase 0 RTR = 1 WQE on link 0

    // Phase 1 TX (send chunk_len[p] to peer p) & RX (receive chunk_len[rank] from peer p)
    {
      size_t off[3]{}, len[3]{};
      const int nl = stripe_bytes(chunk_len[p], nlinks, off, len);
      for (int l = 0; l < nl; ++l) {
        size_t qoff[2]{}, qlen[2]{};
        const int nq = split_link_dual_qp(off[l], len[l], dual_qp_enabled, qoff, qlen, min_dual_stripe);
        for (int q = 0; q < nq; ++q) {
          const uint64_t nw = ceil_div_u64(static_cast<uint64_t>(qlen[q]), max_wqe_bytes);
          qp_wqes[q * 3 + l] += nw;
          p1_tx += nw;
        }
      }
      p1_rx += striped_wqe_count_u64(chunk_len[rank], nlinks);
    }

    // Optional Phase 2 (AllReduce AllGather): TX chunk_len[rank] -> peer p, RX chunk_len[p]
    if (is_two_phase) {
      size_t off[3]{}, len[3]{};
      const int nl = stripe_bytes(chunk_len[rank], nlinks, off, len);
      for (int l = 0; l < nl; ++l) {
        size_t qoff[2]{}, qlen[2]{};
        const int nq = split_link_dual_qp(off[l], len[l], dual_qp_enabled, qoff, qlen, min_dual_stripe);
        for (int q = 0; q < nq; ++q) {
          const uint64_t nw = ceil_div_u64(static_cast<uint64_t>(qlen[q]), max_wqe_bytes);
          qp_wqes[q * 3 + l] += nw;
          p2_tx += nw;
        }
      }
      p2_rx += striped_wqe_count_u64(chunk_len[p], nlinks);
    }

    for (int q = 0; q < max_qps; ++q) {
      for (int l = 0; l < nlinks; ++l) {
        const uint64_t used = qp_wqes[q * 3 + l];
        if (wq_cap <= 4u || used >= static_cast<uint64_t>(wq_cap - 4u)) {
          throw std::invalid_argument(
              std::string(op_name) + ": single collective requires more WQEs (" +
              std::to_string(used) + ") than QP depth (" +
              std::to_string(wq_cap) + ")");
        }
      }
    }
  }

  const uint64_t exp_p1 = p1_rx + p1_tx;
  const uint64_t exp_p2 = p2_rx + p2_tx;
  if (exp_p1 == 0ull || exp_p1 > 0x7FFFull || exp_p2 > 0x7FFFull) {
    throw std::invalid_argument(
        std::string(op_name) + ": message exceeds 15-bit GP SOB WQE count");
  }
}

// Static, allocation-free QP depth & 15-bit GP SOB validator for Broadcast(root).
inline void validate_static_broadcast_wqe_budget(
    uint32_t rank,
    uint32_t world_size,
    uint32_t root,
    size_t bytes,
    const int peer_num_links[8],
    const uint32_t peer_wq_size[8],
    uint32_t max_wqe_bytes = kSuMaxWqeBytes,
    bool dual_qp_enabled = false) {
  auto ceil_div_u64 = [](uint64_t num, uint64_t den) noexcept -> uint64_t {
    return (num / den) + ((num % den) != 0ull ? 1ull : 0ull);
  };
  const size_t min_dual_stripe = dual_qp_min_stripe_bytes(world_size);
  if (rank == root) {
    uint64_t p1_tx = 0ull;
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      const int nlinks = peer_num_links[p];
      const uint32_t wq_cap = peer_wq_size[p];
      size_t off[3]{}, len[3]{};
      const int nl = stripe_bytes(bytes, nlinks, off, len);
      for (int l = 0; l < nl; ++l) {
        size_t qoff[2]{}, qlen[2]{};
        const int nq = split_link_dual_qp(off[l], len[l], dual_qp_enabled, qoff, qlen, min_dual_stripe);
        for (int q = 0; q < nq; ++q) {
          const uint64_t nw = ceil_div_u64(static_cast<uint64_t>(qlen[q]), max_wqe_bytes);
          if (wq_cap <= 4u || nw >= static_cast<uint64_t>(wq_cap - 4u)) {
            throw std::invalid_argument(
                "Comm::broadcast: message requires more WQEs (" + std::to_string(nw) +
                ") than QP depth (" + std::to_string(wq_cap) + ")");
          }
          p1_tx += nw;
        }
      }
    }
    if (p1_tx == 0ull || p1_tx > 0x7FFFull) {
      throw std::invalid_argument(
          "Comm::broadcast: message exceeds 15-bit GP SOB WQE count");
    }
  } else {
    const int nlinks = peer_num_links[root];
    const uint32_t wq_cap = peer_wq_size[root];
    if (wq_cap <= 4u) {
      throw std::invalid_argument("Comm::broadcast: invalid QP depth");
    }
    size_t off[3]{}, len[3]{};
    const int nl = stripe_bytes(bytes, nlinks, off, len);
    uint64_t p1_rx = 0ull;
    for (int l = 0; l < nl; ++l) {
      size_t qoff[2]{}, qlen[2]{};
      const int nq = split_link_dual_qp(off[l], len[l], dual_qp_enabled, qoff, qlen, min_dual_stripe);
      for (int q = 0; q < nq; ++q) {
        p1_rx += ceil_div_u64(static_cast<uint64_t>(qlen[q]), max_wqe_bytes);
      }
    }
    if (p1_rx == 0ull || p1_rx > 0x7FFFull) {
      throw std::invalid_argument(
          "Comm::broadcast: message exceeds 15-bit GP SOB WQE count");
    }
  }
}

// -----------------------------------------------------------------------------
// Pure-host Doorbell Coalescing & Atomic LBW_BURST_WRITE Packing
// -----------------------------------------------------------------------------
struct PendingDbEntry {
  uint64_t db_lbu = 0;
  uint32_t sq_pi = 0;
  uint32_t qpn = 0;
};

inline constexpr uint32_t kLbwBurstWriteOpcode = 2u;
// 15 doorbells = 30 {addr, data} LBW writes -> 4 + 30*8 = 244 B <= 256 B CCB chunk.
inline constexpr size_t kMaxLbwBurstDoorbells = 15u;
inline constexpr size_t kMaxLbwBurstWrites = kMaxLbwBurstDoorbells * 2u;

// Coalesces multiple WQE posts targeting the same (db_lbu, qpn) into one doorbell
// carrying the final sq_pi while preserving first-seen deterministic order.
inline size_t coalesce_pending_doorbells(const PendingDbEntry* in, size_t count,
                                         PendingDbEntry* out) noexcept {
  if (in == nullptr || out == nullptr || count == 0u) return 0u;
  size_t n = 0u;
  for (size_t i = 0u; i < count; ++i) {
    bool merged = false;
    for (size_t j = 0u; j < n; ++j) {
      if (out[j].db_lbu == in[i].db_lbu && out[j].qpn == in[i].qpn) {
        out[j].sq_pi = in[i].sq_pi;
        merged = true;
        break;
      }
    }
    if (!merged) {
      out[n++] = in[i];
    }
  }
  return n;
}

inline void coalesce_pending_doorbells(const std::vector<PendingDbEntry>& in,
                                       std::vector<PendingDbEntry>& out) {
  out.resize(in.size());
  const size_t n = coalesce_pending_doorbells(in.data(), in.size(), out.data());
  out.resize(n);
}

// Encodes 1..15 doorbell entries as one SCHED_SCALEOUT_SEND_ARC_CMD_LBW_BURST_WRITE
// command (DW0 = 2 | ((2*count) << 5), followed by {lbu_addr, data} pairs).
// Returns total command byte length (<= 244 B <= 256 B CCB chunk), or 0 on error.
inline size_t encode_lbw_burst_doorbells(const PendingDbEntry* dbs, size_t count,
                                         uint32_t* out_dw, size_t max_dw) noexcept {
  if (dbs == nullptr || out_dw == nullptr || count == 0u ||
      count > kMaxLbwBurstDoorbells) {
    return 0u;
  }
  const uint32_t num_writes = static_cast<uint32_t>(count * 2u);
  const size_t need_dw = 1u + static_cast<size_t>(num_writes) * 2u;
  if (max_dw < need_dw) return 0u;
  out_dw[0] = kLbwBurstWriteOpcode | ((num_writes & 0x1Fu) << 5);
  size_t w = 1u;
  for (size_t i = 0u; i < count; ++i) {
    out_dw[w++] = static_cast<uint32_t>(dbs[i].db_lbu & 0xFFFFFFFFULL);
    out_dw[w++] = dbs[i].sq_pi;
    out_dw[w++] = static_cast<uint32_t>((dbs[i].db_lbu + 4u) & 0xFFFFFFFFULL);
    out_dw[w++] = dbs[i].qpn;
  }
  return need_dw * sizeof(uint32_t);
}

// Static QP depth & 15-bit GP SOB capacity validator for K-slice pipelined AllReduce.
inline void validate_sliced_allreduce_wqe_budget(
    uint32_t rank,
    uint32_t world_size,
    uint32_t num_slices,
    const size_t chunk_len[8],
    const int peer_num_links[8],
    const uint32_t peer_wq_size[8],
    uint32_t max_wqe_bytes = kSuMaxWqeBytes) {
  if (world_size < 2u || world_size > 8u || rank >= world_size) {
    throw std::invalid_argument("Comm::all_reduce(sliced): invalid rank or world_size");
  }
  if (num_slices == 0u || num_slices > 8u) {
    throw std::invalid_argument(
        "Comm::all_reduce(sliced): num_slices must be in [1, 8] (got " +
        std::to_string(num_slices) + ")");
  }
  auto ceil_div_u64 = [](uint64_t num, uint64_t den) noexcept -> uint64_t {
    return (num / den) + ((num % den) != 0ull ? 1ull : 0ull);
  };
  uint64_t link_wqes[8][3]{};
  uint64_t total_p1_tx = 0ull, total_p1_rx = 0ull;
  uint64_t total_p2_tx = 0ull, total_p2_rx = 0ull;
  for (uint32_t p = 0u; p < world_size; ++p) {
    if (p != rank) link_wqes[p][0] = 1ull;  // Phase 0 RTR = 1 WQE on link 0
  }
  for (uint32_t s = 0u; s < num_slices; ++s) {
    const size_t s_rank_bytes =
        static_cast<size_t>(ceil_div_u64(static_cast<uint64_t>(chunk_len[rank]), num_slices));
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      const int nlinks = peer_num_links[p];
      const size_t s_peer_bytes =
          static_cast<size_t>(ceil_div_u64(static_cast<uint64_t>(chunk_len[p]), num_slices));
      {
        size_t off[3]{}, len[3]{};
        const int nl = stripe_bytes(s_peer_bytes, nlinks, off, len);
        for (int l = 0; l < nl; ++l) {
          const uint64_t nw = ceil_div_u64(static_cast<uint64_t>(len[l]), max_wqe_bytes);
          link_wqes[p][l] += nw;
          total_p1_tx += nw;
        }
        total_p1_rx += count_striped_wqes(s_rank_bytes, nlinks, max_wqe_bytes);
      }
      {
        size_t off[3]{}, len[3]{};
        const int nl = stripe_bytes(s_rank_bytes, nlinks, off, len);
        for (int l = 0; l < nl; ++l) {
          const uint64_t nw = ceil_div_u64(static_cast<uint64_t>(len[l]), max_wqe_bytes);
          link_wqes[p][l] += nw;
          total_p2_tx += nw;
        }
        total_p2_rx += count_striped_wqes(s_peer_bytes, nlinks, max_wqe_bytes);
      }
    }
  }
  for (uint32_t p = 0u; p < world_size; ++p) {
    if (p == rank) continue;
    const uint32_t wq_cap = peer_wq_size[p];
    for (int l = 0; l < peer_num_links[p]; ++l) {
      if (wq_cap <= 4u || link_wqes[p][l] >= static_cast<uint64_t>(wq_cap - 4u)) {
        throw std::invalid_argument(
            "Comm::all_reduce(sliced): K=" + std::to_string(num_slices) +
            " sliced collective requires more WQEs (" + std::to_string(link_wqes[p][l]) +
            ") than QP depth (" + std::to_string(wq_cap) + ")");
      }
    }
  }
  const uint64_t exp_p1 = total_p1_rx + total_p1_tx;
  const uint64_t exp_p2 = total_p2_rx + total_p2_tx;
  if (exp_p1 == 0ull || exp_p1 > 0x7FFFull || exp_p2 > 0x7FFFull) {
    throw std::invalid_argument(
        "Comm::all_reduce(sliced): message exceeds 15-bit GP SOB WQE count");
  }
}

// Pure-host dynamic slice-size selector for K=2 double-buffered EDMA reduction pipelining.
// Balances pipeline overlap (RDMA slice k || EDMA slice k-1) against tail latency and SOB count.
inline size_t choose_edma_reduce_slice_bytes(size_t max_chunk_bytes,
                                             size_t max_stage_chunk_bytes,
                                             size_t elem_bytes) noexcept {
  if (max_chunk_bytes == 0u || max_stage_chunk_bytes == 0u || elem_bytes == 0u) return 0u;
  const size_t align = std::max<size_t>(256u, elem_bytes);
  const size_t cap = std::max<size_t>(elem_bytes, (max_stage_chunk_bytes / elem_bytes) * elem_bytes);
  auto align_slice = [&](size_t target) noexcept -> size_t {
    size_t s = ((target + align - 1u) / align) * align;
    if (s > cap) s = cap;
    s = (s / elem_bytes) * elem_bytes;
    if (s == 0u) s = elem_bytes;
    return s;
  };
  if (max_chunk_bytes <= 256u * 1024u) {
    return std::min(max_chunk_bytes, cap);
  }
  if (max_chunk_bytes <= 1024u * 1024u) {
    return align_slice((max_chunk_bytes + 1u) / 2u);  // 2 balanced slices (256 KiB .. 512 KiB)
  }
  if (max_chunk_bytes <= 8u * 1024u * 1024u) {
    const size_t q = (max_chunk_bytes + 3u) / 4u;
    return align_slice(std::min<size_t>(q, std::min<size_t>(cap, 2u * 1024u * 1024u)));
  }
  // > 8 MiB per rank: 2 MiB slices give 8..16 slices with continuous zero-bubble streaming & tiny tail.
  return align_slice(std::min<size_t>(cap, 2u * 1024u * 1024u));
}

// Pure-host 8-entry LRU Epoch tracker for safe >128 KiB direct-write AllGather RTR elision.
// Elides Phase-0 RTR ONLY when:
//   1. Caller explicitly opted into async ping-pong RTR elision (allow_rtr_elision == true),
//   2. The target range [recv_addr, recv_addr + total_bytes) does NOT overlap the immediately
//      preceding collective's direct-write range (prevents same-buffer A->A WAR), AND
//   3. The exact target range was previously established on an earlier all-to-all epoch strictly
//      before the immediately preceding all-to-all epoch (proves every peer passed an intervening
//      all-to-all barrier after the prior write of this buffer, e.g. A -> B -> A or 4c SP4
//      multi-buffer rotations across x_glob, kv, woa, wob).
class DirectAgEpochTracker {
 public:
  static constexpr size_t kHistoryCapacity = 8u;

  struct Range {
    uint64_t addr = 0u;
    size_t bytes = 0u;
    uint64_t epoch = 0u;
  };

  static bool overlaps(uint64_t a0, size_t alen, uint64_t b0, size_t blen) noexcept {
    if (alen == 0u || blen == 0u) return false;
    return (a0 <= b0) ? ((b0 - a0) < alen) : ((a0 - b0) < blen);
  }

  // Returns true iff Phase-0 RTR can be safely elided for [recv_addr, recv_addr + bytes)
  // at the upcoming all-to-all epoch `cur_epoch`.
  bool can_elide_rtr(bool allow_rtr_elision, uint64_t recv_addr, size_t bytes,
                     uint64_t cur_epoch) const noexcept {
    if (!allow_rtr_elision || recv_addr == 0u || bytes == 0u) return false;
    // Must have an immediately preceding all-to-all round and must not overlap its recv range.
    if (last_alltoall_epoch_ == 0u || cur_epoch != last_alltoall_epoch_ + 1u) return false;
    if (overlaps(recv_addr, bytes, last_recv_.addr, last_recv_.bytes)) return false;
    // Must match a buffer established on an earlier epoch strictly before last_alltoall_epoch_.
    for (const auto& r : history_) {
      if (r.addr == recv_addr && r.bytes == bytes && r.epoch > 0u &&
          r.epoch < last_alltoall_epoch_) {
        return true;
      }
    }
    return false;
  }

  void note_direct_ag(uint64_t recv_addr, size_t bytes, uint64_t epoch) noexcept {
    last_alltoall_epoch_ = epoch;
    last_recv_ = Range{recv_addr, bytes, epoch};
    for (auto& r : history_) {
      if (r.addr == recv_addr && r.bytes == bytes) {
        r.epoch = epoch;
        return;
      }
    }
    // Replace oldest (or empty, epoch == 0) slot in 8-entry LRU history.
    size_t victim = 0u;
    for (size_t i = 1u; i < kHistoryCapacity; ++i) {
      if (history_[i].epoch < history_[victim].epoch) {
        victim = i;
      }
    }
    history_[victim] = Range{recv_addr, bytes, epoch};
  }

  void note_other_alltoall(uint64_t epoch) noexcept {
    last_alltoall_epoch_ = epoch;
    last_recv_ = Range{};
  }

  void reset() noexcept {
    last_alltoall_epoch_ = 0u;
    last_recv_ = Range{};
    for (auto& r : history_) r = Range{};
  }

 private:
  uint64_t last_alltoall_epoch_ = 0u;
  Range last_recv_{};
  Range history_[kHistoryCapacity]{};
};

// -----------------------------------------------------------------------------
// Collective Registered Buffer Table (Zero Silent Staging — Fail-Fast Lookup)
// -----------------------------------------------------------------------------
class RegisteredBufferTable {
 public:
  struct Entry {
    uint64_t local_va = 0;
    size_t bytes = 0;
    std::vector<uint64_t> peer_vas;  // indexed by rank [0 .. world_size - 1]
  };

  void register_entry(uint64_t local_va, size_t bytes, std::vector<uint64_t> peer_vas) {
    if (local_va == 0u || bytes == 0u) {
      throw std::invalid_argument(
          "Comm::register_buffer: dev_addr and bytes must be non-zero");
    }
    if (bytes > std::numeric_limits<uint64_t>::max() - local_va) {
      throw std::invalid_argument(
          "Comm::register_buffer: address range [dev_addr, dev_addr + bytes) overflows uint64");
    }
    const uint64_t end = local_va + bytes;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_) {
      const uint64_t e_end = e.local_va + e.bytes;
      if (local_va < e_end && e.local_va < end) {
        throw std::invalid_argument(
            "Comm::register_buffer: range overlaps an already registered buffer");
      }
    }
    entries_.push_back(Entry{local_va, bytes, std::move(peer_vas)});
  }

  void unregister_entry(uint64_t local_va) {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (it->local_va == local_va) {
        entries_.erase(it);
        return;
      }
    }
    throw std::invalid_argument(
        "Comm::unregister_buffer: address is not registered");
  }

  bool is_registered(uint64_t local_va, size_t bytes) const noexcept {
    if (local_va == 0u || bytes == 0u) return false;
    if (bytes > std::numeric_limits<uint64_t>::max() - local_va) return false;
    const uint64_t end = local_va + bytes;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_) {
      if (local_va >= e.local_va && end <= e.local_va + e.bytes) {
        return true;
      }
    }
    return false;
  }

  // Lookup result for `[local_va, local_va + bytes)` in the collective registration table.
  enum class LookupStatus : uint8_t {
    NotRegistered = 0,       // Completely disjoint from all registered entries
    Hit = 1,                 // Fully covered by one registered entry -> out_peer_vas populated
    OutOfBoundsOverflow = 2, // Partially overlaps a registered entry (sub-slice OOB!)
  };

  // Bounds-only check for hardware-RDV backends (e.g. ScaleUpArc) that need no remote VAs
  // but still enforce Fail-Closed sub-slice containment and truthful va_reg_cache_hits accounting.
  LookupStatus check_local_bounds(uint64_t local_va, size_t bytes) const noexcept {
    if (local_va == 0u || bytes == 0u) return LookupStatus::NotRegistered;
    if (bytes > std::numeric_limits<uint64_t>::max() - local_va) {
      return LookupStatus::OutOfBoundsOverflow;
    }
    const uint64_t end = local_va + bytes;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_) {
      const uint64_t e_end = e.local_va + e.bytes;
      if (local_va < e_end && e.local_va < end) {
        return (local_va >= e.local_va && end <= e_end) ? LookupStatus::Hit
                                                        : LookupStatus::OutOfBoundsOverflow;
      }
    }
    return LookupStatus::NotRegistered;
  }

  LookupStatus try_resolve_all_peer_vas(uint64_t local_va, size_t bytes,
                                        uint32_t world_size,
                                        uint64_t* out_peer_vas) const noexcept {
    if (local_va == 0u || bytes == 0u) return LookupStatus::NotRegistered;
    if (bytes > std::numeric_limits<uint64_t>::max() - local_va) {
      return LookupStatus::OutOfBoundsOverflow;
    }
    const uint64_t end = local_va + bytes;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_) {
      const uint64_t e_end = e.local_va + e.bytes;
      if (local_va < e_end && e.local_va < end) {
        if (local_va >= e.local_va && end <= e_end && e.peer_vas.size() >= world_size) {
          const uint64_t off = local_va - e.local_va;
          for (uint32_t r = 0u; r < world_size; ++r) {
            out_peer_vas[r] = e.peer_vas[r] + off;
          }
          return LookupStatus::Hit;
        }
        return LookupStatus::OutOfBoundsOverflow;
      }
    }
    return LookupStatus::NotRegistered;
  }

  // Resolves `[local_va, local_va + bytes)` to the peer rank's corresponding device VA.
  // Fails fast with std::invalid_argument if unregistered or out-of-bounds.
  uint64_t resolve_peer_va(uint64_t local_va, size_t bytes, uint32_t peer_rank,
                           const char* role = "buffer") const {
    if (local_va == 0u || bytes == 0u) {
      throw std::invalid_argument(
          std::string("Comm: null or empty ") + role + " address");
    }
    if (bytes > std::numeric_limits<uint64_t>::max() - local_va) {
      throw std::invalid_argument(
          std::string("Comm: ") + role + " address range overflows uint64");
    }
    const uint64_t end = local_va + bytes;
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto& e : entries_) {
      if (local_va >= e.local_va && end <= e.local_va + e.bytes) {
        if (peer_rank >= e.peer_vas.size() || e.peer_vas[peer_rank] == 0u) {
          throw std::runtime_error(
              std::string("Comm: missing peer VA for registered ") + role);
        }
        const uint64_t rel_off = local_va - e.local_va;
        return e.peer_vas[peer_rank] + rel_off;
      }
    }
    throw std::invalid_argument(
        std::string("Comm: ") + role +
        " range is not covered by any buffer registered via Comm::register_buffer() "
        "(g2m never inserts hidden staging copies on the hot path)");
  }

  size_t size() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
  }

 private:
  mutable std::mutex mu_;
  std::vector<Entry> entries_;
};

// -----------------------------------------------------------------------------
// Gaudi2 Sync Manager OBJS handles & register encodings (specs/gaudi2/asic_reg)
// -----------------------------------------------------------------------------
struct SobRef {
  uint64_t sm_base = 0;
  uint32_t sm_idx = 0;
  uint32_t so_idx = 0;
  uint32_t domain = 0;

  constexpr bool valid() const noexcept { return sm_base != 0; }
  constexpr uint64_t mmio_addr(uint32_t offset = 0) const noexcept {
    return sm_base + static_cast<uint64_t>(so_idx + offset) * 4ULL;
  }
};

struct MonRef {
  uint64_t sm_base = 0;
  uint32_t sm_idx = 0;
  uint32_t mon_idx = 0;
  uint32_t count = 0;
  uint32_t domain = 0;

  constexpr bool valid() const noexcept { return sm_base != 0 && count > 0; }
};

struct LongSoRef {
  uint64_t sm_base = 0;
  uint32_t sm_idx = 0;
  uint32_t so_idx = 0;
  uint64_t target = 0;

  constexpr bool valid() const noexcept { return sm_base != 0 && target > 0; }
};

// Gaudi2 Sync Manager OBJS MMIO bases & register offsets (specs/gaudi2/asic_reg).
inline constexpr uint64_t kDcoreSmBases[4] = {
    0x1000007FFC100000ULL,  // DCORE0_SYNC_MNGR_OBJS
    0x1000007FFC300000ULL,  // DCORE1_SYNC_MNGR_OBJS
    0x1000007FFC500000ULL,  // DCORE2_SYNC_MNGR_OBJS
    0x1000007FFC700000ULL,  // DCORE3_SYNC_MNGR_OBJS
};
inline constexpr uint32_t kSw67146WaSob    = 8184u;
inline constexpr uint64_t kMonPayAddrLOff  = 0x08000ULL;
inline constexpr uint64_t kMonPayAddrHOff  = 0x0A000ULL;
inline constexpr uint64_t kMonPayDataOff   = 0x0C000ULL;
inline constexpr uint64_t kMonArmOff       = 0x0E000ULL;
inline constexpr uint64_t kMonConfigOff    = 0x10000ULL;

inline constexpr uint32_t to_lbu_addr(uint64_t mmio_addr) noexcept {
  return static_cast<uint32_t>(mmio_addr & 0xFFFFFFFFULL);
}

inline constexpr uint64_t sm_mon_addrl(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonPayAddrLOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}
inline constexpr uint64_t sm_mon_addrh(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonPayAddrHOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}
inline constexpr uint64_t sm_mon_data(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonPayDataOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}
inline constexpr uint64_t sm_mon_arm(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonArmOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}
inline constexpr uint64_t sm_mon_cfg(uint64_t sm_base, uint32_t mon_idx) noexcept {
  return sm_base + kMonConfigOff + static_cast<uint64_t>(mon_idx) * 4ULL;
}

// Pure constexpr Gaudi2 SM register encodings (unit-tested on host).
inline constexpr uint32_t encode_sob_set(uint16_t val, bool is_long = false) noexcept {
  return (static_cast<uint32_t>(val) & 0x7FFFu) | (is_long ? (1u << 24) : 0u);
}

inline constexpr uint32_t encode_sob_add(int16_t delta, bool is_long = false) noexcept {
  // Gaudi2 SOB_OBJ[15:0] is signed 16-bit two's complement when bit 31 (inc) is set.
  return (static_cast<uint32_t>(static_cast<uint16_t>(delta)) & 0xFFFFu) |
         (is_long ? (1u << 24) : 0u) | (1u << 31);
}

inline constexpr uint32_t encode_mon_config(uint32_t so_idx, uint32_t wr_num_m1,
                                            bool is_long) noexcept {
  const uint32_t long_high_group = (is_long && ((so_idx & 4u) != 0u)) ? (1u << 31) : 0u;
  return (is_long ? 1u : 0u) |
         ((wr_num_m1 & 3u) << 5) |
         (((so_idx >> 11) & 0xFu) << 16) |
         long_high_group;
}

inline constexpr uint32_t encode_mon_arm_ge(uint32_t so_idx, uint16_t sod) noexcept {
  // sid[7:0] | mask[15:8] (0 = active bit) | sop[16] (0 = >=) | sod[31:17]
  const uint32_t mask = (~(1u << (so_idx & 7u))) & 0xFFu;
  return ((so_idx >> 3) & 0xFFu) | (mask << 8) |
         ((static_cast<uint32_t>(sod) & 0x7FFFu) << 17);
}

inline constexpr uint32_t encode_mon_arm_long_hi(uint16_t hi15) noexcept {
  return (static_cast<uint32_t>(hi15) & 0x7FFFu) << 17;
}

inline constexpr uint32_t encode_fence_update_payload(uint32_t fence_id) noexcept {
  // opcode[1:0] = MON_EXP_FENCE_UPDATE (0) | fence_id[8:2] (6-bit Compute, 7-bit Scaleout)
  return (fence_id & 0x7Fu) << 2;
}

inline constexpr uint32_t encode_fence_wait_cmd(uint32_t fence_id, uint32_t target) noexcept {
  // opcode[4:0] = FENCE_WAIT (0) | fence_id[11:5] | target[17:12]
  return ((fence_id & 0x7Fu) << 5) | ((target & 0x3Fu) << 12);
}

// -----------------------------------------------------------------------------
// GP SOB Pool Budget (SM1 network_gp_sos_3 has 256 entries)
// -----------------------------------------------------------------------------
inline constexpr uint32_t kNumSyncSlots = 8u;
inline constexpr uint32_t kSobsPerSlot = 3u;
inline constexpr uint32_t kExtraD2dSobs = 1u;
inline constexpr uint32_t kSobsPerComm = kNumSyncSlots * kSobsPerSlot + kExtraD2dSobs;  // 25
inline constexpr uint32_t kMaxCommsPerDevice = 8u;
inline constexpr uint32_t kMaxNetworkGpSobPool = 256u;
static_assert(kSobsPerComm == 25u, "Expected 25 GP SOBs per Comm");
static_assert(kMaxCommsPerDevice * kSobsPerComm <= kMaxNetworkGpSobPool,
              "8 concurrent Comms must fit inside SM1 256-entry network_gp_sos_3 pool");

// -----------------------------------------------------------------------------
// Double Hardware Mask Guard (pure host, fail-fast before any device access)
// -----------------------------------------------------------------------------
namespace comm_mask_detail {

// Allocation-free 0x-prefixed lowercase hex formatter for error messages.
inline std::string hex32(uint32_t value) {
  static const char kDigits[] = "0123456789abcdef";
  std::string out = "0x";
  bool started = false;
  for (int shift = 28; shift >= 0; shift -= 4) {
    const uint32_t nibble = (value >> shift) & 0xFu;
    if (nibble != 0u || started || shift == 0) {
      out.push_back(kDigits[nibble]);
      started = true;
    }
  }
  return out;
}

}  // namespace comm_mask_detail

// Rejects any allowed_card_mask that is empty, names modules outside the 8-card
// HLS2 scale-up domain [0..7], or (without the explicit opt-in) reaches modules [4..7].
inline void validate_allowed_card_mask(uint32_t allowed_card_mask,
                                       bool allow_all_modules = false) {
  if (allowed_card_mask == 0u) {
    throw std::invalid_argument(
        "Comm: allowed_card_mask must be non-zero (at least one hardware module "
        "must be permitted)");
  }
  if ((allowed_card_mask & ~0xFFu) != 0u) {
    throw std::invalid_argument(
        "Comm: allowed_card_mask " + comm_mask_detail::hex32(allowed_card_mask) +
        " sets bits outside the 8-module HLS2 scale-up domain [0..7]");
  }
  if (!allow_all_modules && (allowed_card_mask & ~0x0Fu) != 0u) {
    throw std::invalid_argument(
        "Comm: allowed_card_mask " + comm_mask_detail::hex32(allowed_card_mask) +
        " permits hardware modules [4..7]; pass allow_all_modules=true to opt in");
  }
}

// Rejects any collective topology whose local or peer module IDs are out of the
// HLS2 domain, outside allowed_card_mask, or duplicated.
inline void validate_comm_topology_mask(uint32_t local_mod, const uint32_t* mods,
                                        uint32_t world_size, uint32_t allowed_card_mask,
                                        bool allow_all_modules = false) {
  validate_allowed_card_mask(allowed_card_mask, allow_all_modules);
  if (world_size < 2u || world_size > 8u) {
    throw std::invalid_argument(
        "Comm: world_size must be in [2, 8] (got " + std::to_string(world_size) + ")");
  }
  if (mods == nullptr) {
    throw std::invalid_argument("Comm: module ID array must not be null");
  }
  if (local_mod >= 8u) {
    throw std::invalid_argument(
        "Comm: local module ID " + std::to_string(local_mod) +
        " is outside the 8-module HLS2 scale-up domain [0..7]");
  }
  if ((allowed_card_mask & (1u << local_mod)) == 0u) {
    throw std::invalid_argument(
        "Comm: local module ID " + std::to_string(local_mod) +
        " is not permitted by allowed_card_mask " +
        comm_mask_detail::hex32(allowed_card_mask));
  }
  for (uint32_t r = 0u; r < world_size; ++r) {
    const uint32_t mod = mods[r];
    if (mod >= 8u) {
      throw std::invalid_argument(
          "Comm: rank " + std::to_string(r) + " module ID " + std::to_string(mod) +
          " is outside the 8-module HLS2 scale-up domain [0..7]");
    }
    if ((allowed_card_mask & (1u << mod)) == 0u) {
      throw std::invalid_argument(
          "Comm: rank " + std::to_string(r) + " module ID " + std::to_string(mod) +
          " is not permitted by allowed_card_mask " +
          comm_mask_detail::hex32(allowed_card_mask));
    }
    for (uint32_t prev = 0u; prev < r; ++prev) {
      if (mods[prev] == mod) {
        throw std::invalid_argument(
            "Comm: ranks " + std::to_string(prev) + " and " + std::to_string(r) +
            " both map to module ID " + std::to_string(mod) +
            " (duplicate module IDs are not a valid HLS2 topology)");
      }
    }
  }
}

// Rejects any HLS2 physical port that is out of range, is an external scale-out port
// with no in-cart peer, or reaches a module outside allowed_card_mask.
inline void validate_hls2_port_allowed(uint32_t local_mod, uint32_t hw_port,
                                       uint32_t allowed_card_mask) {
  if (local_mod >= 8u || hw_port >= 24u) {
    throw std::invalid_argument(
        "Comm: HLS2 port guard: local_mod=" + std::to_string(local_mod) +
        ", hw_port=" + std::to_string(hw_port) + " is out of range ([0..7], [0..23])");
  }
  const int peer_mod = kHls2Peer[local_mod][hw_port];
  if (peer_mod < 0) {
    throw std::invalid_argument(
        "Comm: HLS2 port guard: hw_port " + std::to_string(hw_port) + " on module " +
        std::to_string(local_mod) + " is an external scale-out port with no in-cart peer");
  }
  const uint32_t peer = static_cast<uint32_t>(peer_mod);
  if ((allowed_card_mask & (1u << peer)) == 0u) {
    throw std::invalid_argument(
        "Comm: HLS2 port guard: hw_port " + std::to_string(hw_port) + " on module " +
        std::to_string(local_mod) + " reaches module " + std::to_string(peer) +
        " which is not permitted by allowed_card_mask " +
        comm_mask_detail::hex32(allowed_card_mask));
  }
}

// -----------------------------------------------------------------------------
// Gaudi2 NIC EDMA Address-Space Invariant Guard (LIN_OPS_V3 / SIBO_OPS_V3).
//   1. `src_addr_hi` is 24 bits ([55:32]); bits [63:56] come from `dst_addr_hi[31:24]`.
//   2. Host PMMU mapped VAs (>= 0xFFF0000000000000ULL) are unsupported by NIC EDMA (G2-BUG-06).
// -----------------------------------------------------------------------------
inline constexpr uint64_t kGaudi2HostPmmuVaBase = 0xFFF0000000000000ULL;

inline bool can_edma_access_va_pair(uint64_t src, uint64_t dst) noexcept {
  if (src == 0u || dst == 0u) return false;
  if (src >= kGaudi2HostPmmuVaBase || dst >= kGaudi2HostPmmuVaBase) return false;
  return (src >> 56u) == (dst >> 56u);
}

inline bool can_edma_access_va_span(uint64_t src, uint64_t dst, size_t bytes) noexcept {
  if (!can_edma_access_va_pair(src, dst)) return false;
  if (bytes == 0u) return true;
  const uint64_t last_off = static_cast<uint64_t>(bytes - 1u);
  if (last_off > std::numeric_limits<uint64_t>::max() - src ||
      last_off > std::numeric_limits<uint64_t>::max() - dst) {
    return false;
  }
  const uint64_t src_end = src + last_off;
  const uint64_t dst_end = dst + last_off;
  if (src_end >= kGaudi2HostPmmuVaBase || dst_end >= kGaudi2HostPmmuVaBase) return false;
  return (src_end >> 56u) == (src >> 56u) && (dst_end >> 56u) == (dst >> 56u);
}

inline bool intervals_overlap_u64(uint64_t a0, size_t a_len,
                                  uint64_t b0, size_t b_len) noexcept {
  if (a_len == 0u || b_len == 0u) return false;
  const uint64_t a1 = (a_len > std::numeric_limits<uint64_t>::max() - a0)
                          ? std::numeric_limits<uint64_t>::max()
                          : (a0 + static_cast<uint64_t>(a_len));
  const uint64_t b1 = (b_len > std::numeric_limits<uint64_t>::max() - b0)
                          ? std::numeric_limits<uint64_t>::max()
                          : (b0 + static_cast<uint64_t>(b_len));
  return a0 < b1 && b0 < a1;
}

// -----------------------------------------------------------------------------
// Multi-Lane Asynchronous TPC Reduction Hazard Tracker
// Tracks in-flight async TPC reductions across BOTH `mme_attention1` (SM3 LongSO +8)
// and `mme_attention0` (SM3 LongSO +0) lanes, across all 8 inbox slots + the K=4
// staging buffer (`stage_entry`), preventing cross-lane clobbering and RAW/WAW/WAR races.
// -----------------------------------------------------------------------------
struct PendingTpcRef {
  uint64_t sm_base = 0u;
  uint32_t sm_idx = 0u;
  uint32_t so_idx = 0u;
  uint64_t target = 0u;

  bool valid() const noexcept { return target > 0u && sm_base != 0u; }
};

struct PendingTpcEntry {
  PendingTpcRef ref{};
  uint64_t read_lo = 0u;
  size_t read_bytes = 0u;
  uint64_t write_lo = 0u;
  size_t write_bytes = 0u;

  bool valid() const noexcept { return ref.valid(); }
  void clear() noexcept { *this = PendingTpcEntry{}; }
};

struct PendingTpcTracker {
  static constexpr size_t kMaxEntries = kNumSyncSlots + 1u;  // 8 inbox slots + 1 stage entry
  std::array<PendingTpcEntry, kNumSyncSlots> inbox_entries{};
  PendingTpcEntry stage_entry{};
  PendingTpcRef last_done{};
  bool last_op_completed_on_tpc = false;

  void clear_all() noexcept {
    for (auto& e : inbox_entries) e.clear();
    stage_entry.clear();
    last_done = {};
    last_op_completed_on_tpc = false;
  }

  void mark_non_tpc_op() noexcept { last_op_completed_on_tpc = false; }

  void record_inbox(size_t slot, const PendingTpcRef& ref,
                    uint64_t read_lo, size_t read_bytes,
                    uint64_t write_lo, size_t write_bytes) noexcept {
    if (slot < kNumSyncSlots) {
      inbox_entries[slot] = PendingTpcEntry{ref, read_lo, read_bytes, write_lo, write_bytes};
    }
    last_done = ref;
    last_op_completed_on_tpc = ref.valid();
  }

  void record_stage(const PendingTpcRef& ref,
                    uint64_t read_lo, size_t read_bytes,
                    uint64_t write_lo, size_t write_bytes) noexcept {
    stage_entry = PendingTpcEntry{ref, read_lo, read_bytes, write_lo, write_bytes};
    last_done = ref;
    last_op_completed_on_tpc = ref.valid();
  }

  static void merge_ref(const PendingTpcRef& ref, PendingTpcRef* out, size_t& count) noexcept {
    if (!ref.valid()) return;
    for (size_t i = 0u; i < count; ++i) {
      if (out[i].sm_idx == ref.sm_idx && out[i].so_idx == ref.so_idx) {
        if (ref.target > out[i].target) out[i].target = ref.target;
        return;
      }
    }
    if (count < kMaxEntries) out[count++] = ref;
  }

  void prune_dominated(const PendingTpcRef* waited, size_t count) noexcept {
    auto is_dom = [&](const PendingTpcRef& r) noexcept -> bool {
      if (!r.valid()) return false;
      for (size_t i = 0u; i < count; ++i) {
        if (waited[i].sm_idx == r.sm_idx && waited[i].so_idx == r.so_idx &&
            r.target <= waited[i].target) {
          return true;
        }
      }
      return false;
    };
    for (auto& e : inbox_entries) {
      if (is_dom(e.ref)) e.clear();
    }
    if (is_dom(stage_entry.ref)) stage_entry.clear();
    if (is_dom(last_done)) {
      last_done = {};
      last_op_completed_on_tpc = false;
    }
  }

  // Collects deduplicated waits for all tracked async TPC ops that hazard with an incoming op
  // reading [next_read_lo, +next_read_bytes) and writing [next_write_lo, +next_write_bytes),
  // plus optional slot/stage reuse. `same_write_lane_so_idx` is the SM3 LongSO index of the
  // TPC lane performing `next_write` (0 if written by RDMA/EDMA/PDMA/SIBO).
  size_t collect_hazards_and_prune(uint64_t next_read_lo, size_t next_read_bytes,
                                   uint64_t next_write_lo, size_t next_write_bytes,
                                   uint32_t same_write_lane_so_idx,
                                   size_t reuse_inbox_slot, bool reuse_stage,
                                   PendingTpcRef* out) noexcept {
    size_t n = 0u;
    auto check_entry = [&](const PendingTpcEntry& e, bool force_reuse) noexcept {
      if (!e.valid()) return;
      bool hazard = force_reuse;
      if (!hazard && intervals_overlap_u64(next_read_lo, next_read_bytes,
                                           e.write_lo, e.write_bytes)) {
        hazard = true;
      }
      const bool same_fifo_lane =
          (same_write_lane_so_idx != 0u && same_write_lane_so_idx == e.ref.so_idx);
      if (!hazard && !same_fifo_lane) {
        if (intervals_overlap_u64(next_write_lo, next_write_bytes,
                                  e.write_lo, e.write_bytes) ||
            intervals_overlap_u64(next_write_lo, next_write_bytes,
                                  e.read_lo, e.read_bytes)) {
          hazard = true;
        }
      }
      if (hazard) merge_ref(e.ref, out, n);
    };

    for (size_t s = 0u; s < kNumSyncSlots; ++s) {
      check_entry(inbox_entries[s], s == reuse_inbox_slot);
    }
    check_entry(stage_entry, reuse_stage);
    if (n > 0u) prune_dominated(out, n);
    return n;
  }

  size_t collect_stage_and_prune(PendingTpcRef* out) noexcept {
    size_t n = 0u;
    if (stage_entry.valid()) {
      merge_ref(stage_entry.ref, out, n);
      prune_dominated(out, n);
    }
    return n;
  }

  size_t collect_all_and_clear(PendingTpcRef* out) noexcept {
    size_t n = 0u;
    for (const auto& e : inbox_entries) merge_ref(e.ref, out, n);
    merge_ref(stage_entry.ref, out, n);
    merge_ref(last_done, out, n);
    clear_all();
    return n;
  }

  // Read-only buffer hazard inspection for a sibling hardware lane (e.g. Lane 0 <-> Lane 1
  // on ScaleUpArc). Checks user-buffer RAW/WAR/WAW overlap ONLY (never sibling inbox/stage
  // slot reuse, which are physically disjoint) and NEVER mutates or prunes the sibling tracker
  // because waiting on the caller's stream does not establish happens-before on the sibling.
  size_t collect_buffer_hazards_readonly(uint64_t next_read_lo, size_t next_read_bytes,
                                         uint64_t next_write_lo, size_t next_write_bytes,
                                         uint32_t same_write_lane_so_idx,
                                         PendingTpcRef* out, size_t count = 0u) const noexcept {
    auto check_entry = [&](const PendingTpcEntry& e) noexcept {
      if (!e.valid()) return;
      bool hazard = false;
      if (intervals_overlap_u64(next_read_lo, next_read_bytes, e.write_lo, e.write_bytes)) {
        hazard = true;
      }
      const bool same_fifo_lane =
          (same_write_lane_so_idx != 0u && same_write_lane_so_idx == e.ref.so_idx);
      if (!hazard && !same_fifo_lane) {
        if (intervals_overlap_u64(next_write_lo, next_write_bytes, e.write_lo, e.write_bytes) ||
            intervals_overlap_u64(next_write_lo, next_write_bytes, e.read_lo, e.read_bytes)) {
          hazard = true;
        }
      }
      if (hazard) merge_ref(e.ref, out, count);
    };

    for (const auto& e : inbox_entries) check_entry(e);
    check_entry(stage_entry);
    return count;
  }
};

// Combines own-lane TPC hazard collection (with pruning) + sibling-lane read-only user-buffer
// RAW/WAR/WAW inspection (G2-BUG-43 cross-lane invariant). Disjoint MB0/MB1 user buffers
// produce 0 sibling waits while aliased user buffers catch cross-lane hazards automatically.
inline size_t collect_cross_lane_tpc_hazards(PendingTpcTracker& self,
                                             const PendingTpcTracker* sibling,
                                             uint64_t next_read_lo, size_t next_read_bytes,
                                             uint64_t next_write_lo, size_t next_write_bytes,
                                             uint32_t same_write_lane_so_idx,
                                             size_t reuse_inbox_slot, bool reuse_stage,
                                             PendingTpcRef* out) noexcept {
  size_t n = self.collect_hazards_and_prune(next_read_lo, next_read_bytes, next_write_lo,
                                            next_write_bytes, same_write_lane_so_idx,
                                            reuse_inbox_slot, reuse_stage, out);
  if (sibling != nullptr) {
    n = sibling->collect_buffer_hazards_readonly(next_read_lo, next_read_bytes, next_write_lo,
                                                 next_write_bytes, same_write_lane_so_idx,
                                                 out, n);
  }
  return n;
}

// -----------------------------------------------------------------------------
// Pure-host Sync-Manager Monitor Register Caches (Gaudi2 SM1 GP & SM3 LongSO).
// Hardware MON_CONFIG / MON_PAY_ADDRH / MON_PAY_ADDRL / MON_PAY_DATA and upper
// 15-bit LongMonitor ARM slices persist across triggers; caching cuts LBW writes
// per wait from 5 -> 1..2 (GP SOB) and 11 -> 1..2 (SM3 LongSO).
// -----------------------------------------------------------------------------
struct GpMonWriteMask {
  bool write_cfg = false;
  bool write_addr = false;
  bool write_data = false;
};

struct GpMonRegCache {
  bool initialized = false;
  uint64_t pay_addr = 0u;
  uint32_t fence_id = UINT32_MAX;
  uint32_t sob_group = UINT32_MAX;

  void invalidate() noexcept {
    initialized = false;
    pay_addr = 0u;
    fence_id = UINT32_MAX;
    sob_group = UINT32_MAX;
  }

  GpMonWriteMask plan_and_update(uint64_t next_pay_addr, uint32_t next_fence_id,
                                 uint32_t next_so_idx) noexcept {
    const uint32_t next_group = next_so_idx >> 3;
    GpMonWriteMask mask{};
    if (!initialized) {
      mask.write_cfg = true;
      mask.write_addr = true;
      mask.write_data = true;
      initialized = true;
      pay_addr = next_pay_addr;
      fence_id = next_fence_id;
      sob_group = next_group;
      return mask;
    }
    if (pay_addr != next_pay_addr) {
      mask.write_addr = true;
      pay_addr = next_pay_addr;
    }
    if (fence_id != next_fence_id) {
      mask.write_data = true;
      fence_id = next_fence_id;
    }
    if (sob_group != next_group) {
      mask.write_cfg = true;
      sob_group = next_group;
    }
    return mask;
  }
};

struct LongMonWriteMask {
  bool write_cfg = false;
  bool write_pay0_addr = false;
  bool write_pay0_data = false;
  bool write_pay1_wa = false;
  bool write_hi_arm[3] = {false, false, false};  // k = 1, 2, 3 -> index k - 1
};

struct LongMonRegCache {
  bool initialized = false;
  uint64_t pay0_addr = 0u;
  uint64_t wa_addr = 0u;
  uint32_t fence_id = UINT32_MAX;
  uint32_t so_idx = UINT32_MAX;
  uint16_t hi_arm[3] = {0xFFFFu, 0xFFFFu, 0xFFFFu};

  void invalidate() noexcept {
    initialized = false;
    pay0_addr = 0u;
    wa_addr = 0u;
    fence_id = UINT32_MAX;
    so_idx = UINT32_MAX;
    hi_arm[0] = hi_arm[1] = hi_arm[2] = 0xFFFFu;
  }

  LongMonWriteMask plan_and_update(uint64_t next_pay0_addr, uint64_t next_wa_addr,
                                   uint32_t next_fence_id, uint32_t next_so_idx,
                                   uint64_t next_target) noexcept {
    LongMonWriteMask mask{};
    const uint16_t h1 = static_cast<uint16_t>((next_target >> 15u) & 0x7FFFu);
    const uint16_t h2 = static_cast<uint16_t>((next_target >> 30u) & 0x7FFFu);
    const uint16_t h3 = static_cast<uint16_t>((next_target >> 45u) & 0x7FFFu);
    const uint16_t cur[3] = {h1, h2, h3};
    if (!initialized) {
      mask.write_cfg = true;
      mask.write_pay0_addr = true;
      mask.write_pay0_data = true;
      mask.write_pay1_wa = true;
      mask.write_hi_arm[0] = mask.write_hi_arm[1] = mask.write_hi_arm[2] = true;
      initialized = true;
      pay0_addr = next_pay0_addr;
      wa_addr = next_wa_addr;
      fence_id = next_fence_id;
      so_idx = next_so_idx;
      hi_arm[0] = h1;
      hi_arm[1] = h2;
      hi_arm[2] = h3;
      return mask;
    }
    if (so_idx != next_so_idx) {
      mask.write_cfg = true;
      so_idx = next_so_idx;
    }
    if (pay0_addr != next_pay0_addr) {
      mask.write_pay0_addr = true;
      pay0_addr = next_pay0_addr;
    }
    if (fence_id != next_fence_id) {
      mask.write_pay0_data = true;
      fence_id = next_fence_id;
    }
    if (wa_addr != next_wa_addr) {
      mask.write_pay1_wa = true;
      wa_addr = next_wa_addr;
    }
    for (int i = 0; i < 3; ++i) {
      if (hi_arm[i] != cur[i]) {
        mask.write_hi_arm[i] = true;
        hi_arm[i] = cur[i];
      }
    }
    return mask;
  }
};

}  // namespace g2m::comm_detail
