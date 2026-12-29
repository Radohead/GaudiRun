// SPDX-License-Identifier: Apache-2.0
// Bare-metal Gaudi2 collective backend (CommBackend::Native).
//
// Architecture
//   * Per-peer HLS2 scale-up QPs (3 x 100GbE links, 32B SQ / 16B RQ WQEs) are
//     driven directly from host memory; each data WQE carries both a remote
//     completion SOB (proves remote arrival into the peer's recv buffer) and a
//     local RoCE-ACK SOB (proves local NIC retirement of the send read).
//   * All synchronisation is emitted into a private `scaleout_send` SCAL ARC
//     command ring (1 MiB host_shared CCB): LBW doorbell writes, GP SOB
//     monitors (SM1), chained SM3 Long SO monitors (60-bit, 4 x 15-bit), and
//     scheduler FENCE_WAITs. One SCAL submit drives a whole collective.
//   * The comm stream persists a monotonic 60-bit SM3 Long SO; every collective
//     bumps it once (`+1`), which is what `record_long_so()` publishes so a
//     DirectPlan can chain after the collective with zero host waits.
//   * Out-of-place local self-copies (own shard -> own recv slot) are issued as
//     PDMA DEV2DEV batches on the `scaleout_send` ARC `PDMA_0` queue 1 so
//     they overlap the RDMA push. For collectives where a peer's accumulation
//     lands on our recv buffer (all_reduce / reduce_scatter / reduce root) the
//     self-copy is drained *before* the RTR barrier is rung.
//   * Small BF16 all-reduce (<= 64 KiB) uses a 1-RTT Direct-Inbox push into the
//     peer inbox ring followed by a cached DirectPlan TPC reduction kernel.

#include "native_comm_backend.hpp"
#include "scaleup_arc_comm_backend.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <deque>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "comm_protocol.hpp"
#include "hbl_transport.hpp"

#include "gaudi2_direct/hcl/gaudi2_arc_sched_packets.h"
#include "gaudi2_direct/hcl/scal.h"

#include "g2m/direct_mme.hpp"

namespace g2m {

namespace {

using comm_detail::Gaudi2RqWqe;
using comm_detail::Gaudi2SqWqe;
using comm_detail::HblTransport;
using comm_detail::LongSoRef;
using comm_detail::MonRef;
using comm_detail::QpLink;
using comm_detail::SobRef;

constexpr uint32_t kMaxWorldSize = 8u;
constexpr uint32_t kQpWqSize = 2048u;
constexpr uint32_t kMaxRoundCcbBytes = 8192u;
constexpr uint32_t kRtrMsgBytes = 16u;
constexpr size_t kInboxRowBytes = 131072u;   // 128 KiB/row: covers DSpark N=8/12 (64/96 KiB) & T=16 (128 KiB)
constexpr uint32_t kInboxRowElems = 65536u;  // 65,536 BF16 elements = 128 KiB
constexpr size_t kSmallArMaxBytes = 131072u;
constexpr uint32_t kSmallArSingleLinkBytes = 16384u;
constexpr uint32_t kInboxRtrInterval = 7u;   // 7 zero-RTR rounds across 8 slots (>=1 slot margin)
constexpr uint32_t kRedStageBanks = 4u;      // K=4 ring buffer for zero-bubble overlapped RDMA || TPC/SIBO
constexpr size_t kMaxPipeSlicesPerBatch = 32u;
constexpr size_t kTpcReduceCacheCap = 64u;   // <= 384 KiB code_pool cap across cached 24-TPC plans
constexpr uint32_t kCommCcbBytes = 1024u * 1024u;
constexpr uint32_t kEdmaCcbBytes = 512u * 1024u;
constexpr uint32_t kD2dBatchMax = 4u;
constexpr uint32_t kLongSoPrefixFloor = 128u;
constexpr uint32_t kLongSoAlign = 8u;
constexpr uint32_t kLongMonAlign = 4u;
constexpr uint32_t kLongMonPerStream = 4u;
constexpr uint32_t kSm3LongSoCount = 8192u;
constexpr uint64_t kWaitTimeoutUs = 10'000'000ULL;

inline void host_wqe_sfence() noexcept {
  std::atomic_thread_fence(std::memory_order_release);
#if defined(__x86_64__) || defined(__i386__)
  _mm_sfence();
#endif
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(__i386__)
  _mm_pause();
#endif
}

inline uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
  if (a <= 1u) return v;
  return ((v + a - 1u) / a) * a;
}

inline bool intervals_overlap_u64(uint64_t a0, size_t a_len, uint64_t b0, size_t b_len) noexcept {
  if (a_len == 0u || b_len == 0u) return false;
  return (a0 <= b0) ? ((b0 - a0) < a_len) : ((a0 - b0) < b_len);
}

inline size_t checked_mul(size_t a, size_t b, const char* op) {
  if (a != 0u && b > std::numeric_limits<size_t>::max() / a) {
    throw std::invalid_argument(std::string(op) + ": byte size overflows size_t");
  }
  return a * b;
}

// Element sizes for the HCCL data types the native backend can carry verbatim.
inline size_t hccl_dtype_bytes(hcclDataType_t dtype) noexcept {
  switch (dtype) {
    case hcclInt8:
    case hcclUint8:
      return 1u;
    case hcclFloat16:
    case hcclBfloat16:
      return 2u;
    case hcclInt32:
    case hcclUint32:
    case hcclFloat32:
      return 4u;
    case hcclInt64:
    case hcclUint64:
    case hcclFloat64:
      return 8u;
    default:
      return 0u;
  }
}

inline size_t dtype_bytes_checked(hcclDataType_t dtype, const char* op) {
  const size_t eb = hccl_dtype_bytes(dtype);
  if (eb == 0u) {
    throw std::invalid_argument(std::string(op) +
                                ": unsupported hcclDataType_t for the native backend");
  }
  return eb;
}

// -----------------------------------------------------------------------------
// Private SCAL ARC command-ring writer (one physical stream + its host CCB)
// -----------------------------------------------------------------------------
struct ArcCcb {
  scal_stream_handle_t stream = nullptr;
  scal_buffer_handle_t buf = nullptr;
  uint8_t* host = nullptr;
  uint32_t size = 0u;
  uint32_t pi = 0u;
  uint32_t submitted_pi = 0u;
  uint32_t cmd_align = 256u;
  uint32_t sub_align = 2u;
  uint8_t nop_opcode = 0u;
  uint64_t dccm_msg_q_addr = 0u;
  bool pad_to_cmd_align = false;
  std::string name;

  void open(scal_handle_t scal, const char* stream_name, uint32_t ccb_bytes, uint8_t nop,
            scal_pool_handle_t host_pool, bool pad_cmd_align, bool high_priority) {
    name = stream_name;
    nop_opcode = nop;
    pad_to_cmd_align = pad_cmd_align;
    if (scal_get_stream_handle_by_name(scal, stream_name, &stream) != SCAL_SUCCESS || !stream) {
      throw std::runtime_error(std::string("native_comm: SCAL stream '") + stream_name +
                               "' not found (SCAL_CONFIG_FILE_PATH must select the g2m config)");
    }
    if (scal_allocate_aligned_buffer(host_pool, uint64_t(ccb_bytes), 4096u, &buf) != SCAL_SUCCESS ||
        !buf) {
      throw std::runtime_error(std::string("native_comm: host_shared CCB allocation failed for '") +
                               stream_name + "' (" + std::to_string(ccb_bytes) + " bytes)");
    }
    scal_buffer_info_t bi{};
    if (scal_buffer_get_info(buf, &bi) != SCAL_SUCCESS || !bi.host_address) {
      (void)scal_free_buffer(buf);
      buf = nullptr;
      throw std::runtime_error(std::string("native_comm: CCB buffer info unavailable for '") +
                               stream_name + "'");
    }
    host = static_cast<uint8_t*>(bi.host_address);
    size = ccb_bytes;
    std::memset(host, 0, size);
    if (scal_stream_set_commands_buffer(stream, buf) != SCAL_SUCCESS) {
      throw std::runtime_error(std::string("native_comm: scal_stream_set_commands_buffer('") +
                               stream_name + "') failed");
    }
    if (high_priority &&
        scal_stream_set_priority(stream, SCAL_HIGH_PRIORITY_STREAM) != SCAL_SUCCESS) {
      throw std::runtime_error(std::string("native_comm: scal_stream_set_priority('") +
                               stream_name + "') failed");
    }
    struct {
      scal_stream_info_t info;
      unsigned char pad[512];
    } st{};
    if (scal_stream_get_info(stream, &st.info) != SCAL_SUCCESS) {
      throw std::runtime_error(std::string("native_comm: scal_stream_get_info('") + stream_name +
                               "') failed");
    }
    cmd_align = st.info.command_alignment ? st.info.command_alignment : 256u;
    sub_align = st.info.submission_alignment ? st.info.submission_alignment : 2u;
    pi = st.info.current_pi;
    submitted_pi = pi;
    if (st.info.scheduler_handle) {
      struct {
        scal_control_core_infoV2_t info;
        unsigned char pad[128];
      } c2{};
      if (scal_control_core_get_infoV2(st.info.scheduler_handle, &c2.info) == SCAL_SUCCESS) {
        dccm_msg_q_addr = c2.info.dccm_message_queue_address;
      } else {
        struct {
          scal_control_core_info_t info;
          unsigned char pad[128];
        } c1{};
        if (scal_control_core_get_info(st.info.scheduler_handle, &c1.info) == SCAL_SUCCESS) {
          dccm_msg_q_addr = c1.info.dccm_message_queue_address;
        }
      }
    }
  }

  void close() noexcept {
    if (buf) {
      (void)scal_free_buffer(buf);
      buf = nullptr;
    }
    host = nullptr;
    stream = nullptr;
    pi = 0u;
    submitted_pi = 0u;
  }

  void write_nop_padding(uint32_t pad_bytes) {
    if (pad_bytes == 0u) return;
    if ((pad_bytes % 4u) != 0u) {
      throw std::runtime_error("native_comm: CCB NOP padding must be 4-byte aligned");
    }
    const uint32_t off = pi & (size - 1u);
    sched_arc_cmd_nop_t nop{};
    nop.opcode = nop_opcode;
    nop.padding_count = (pad_bytes / 4u) - 1u;
    std::memcpy(host + off, &nop, sizeof(nop));
    if (pad_bytes > sizeof(nop)) {
      std::memset(host + off + sizeof(nop), 0, pad_bytes - sizeof(nop));
    }
    pi += pad_bytes;
  }

  void push_cmd(const void* cmd, uint32_t bytes) {
    if (bytes == 0u || (bytes % 4u) != 0u || bytes > cmd_align) {
      throw std::invalid_argument("native_comm: invalid ARC CCB command size");
    }
    const uint32_t in_chunk = pi & (cmd_align - 1u);
    if (in_chunk != 0u && in_chunk + bytes > cmd_align) {
      write_nop_padding(cmd_align - in_chunk);
    }
    const uint32_t off = pi & (size - 1u);
    std::memcpy(host + off, cmd, bytes);
    pi += bytes;
  }

  void lbw(uint64_t mmio_addr, uint32_t data) {
    sched_arc_cmd_lbw_write_t cmd{};
    cmd.opcode = SCHED_COMPUTE_ARC_CMD_LBW_WRITE;  // == 1 on Compute, PDMA and Scaleout ARCs
    cmd.dst_addr = comm_detail::to_lbu_addr(mmio_addr);
    cmd.src_data = data;
    push_cmd(&cmd, sizeof(cmd));
  }

  void lbw_burst(const comm_detail::PendingDbEntry* dbs, size_t count) {
    size_t pos = 0u;
    uint32_t words[1u + comm_detail::kMaxLbwBurstWrites * 2u]{};
    while (pos < count) {
      const size_t chunk = std::min(comm_detail::kMaxLbwBurstDoorbells, count - pos);
      const size_t nbytes = comm_detail::encode_lbw_burst_doorbells(
          dbs + pos, chunk, words, sizeof(words) / sizeof(words[0]));
      if (nbytes == 0u) {
        throw std::invalid_argument("native_comm: encode_lbw_burst_doorbells failed");
      }
      push_cmd(words, static_cast<uint32_t>(nbytes));
      pos += chunk;
    }
  }

  void fence_wait(uint32_t fence_id, uint32_t target) {
    if (target == 0u || target > 63u) {
      throw std::invalid_argument("native_comm: scheduler FENCE_WAIT target out of [1..63]");
    }
    const uint32_t raw = comm_detail::encode_fence_wait_cmd(fence_id, target);
    push_cmd(&raw, sizeof(raw));
  }

  void submit() {
    if (pi == submitted_pi) return;
    const uint32_t align = pad_to_cmd_align ? std::max(cmd_align, sub_align) : sub_align;
    if (align > 1u) {
      const uint32_t rem = pi % align;
      if (rem != 0u) write_nop_padding(align - rem);
    }
    std::atomic_thread_fence(std::memory_order_release);
    const int rc = scal_stream_submit(stream, pi, sub_align);
    if (rc != SCAL_SUCCESS) {
      throw std::runtime_error("native_comm: scal_stream_submit('" + name + "') failed rc=" +
                               std::to_string(rc));
    }
    submitted_pi = pi;
  }
};

// -----------------------------------------------------------------------------
// Same-node 4 KiB unlinked /dev/shm page for sub-microsecond peer recv VA
// exchange on unregistered buffers.
// -----------------------------------------------------------------------------
struct ShmVaSlot {
  alignas(64) uint64_t addr[kMaxWorldSize];
  uint64_t bytes[kMaxWorldSize];
  std::atomic<uint64_t> epoch[kMaxWorldSize];
};

struct ShmVaPage {
  static constexpr size_t kSlots = 4u;
  ShmVaSlot slots[kSlots];
};
static_assert(sizeof(ShmVaPage) <= 4096u, "ShmVaPage must fit in one 4 KiB page");

struct TopoHealthPkt {
  uint32_t module_id = 0;
  uint32_t healthy_hw_ports_mask = 0;
};
static_assert(sizeof(TopoHealthPkt) <= 1024u, "TopoHealthPkt must fit in one OOB chunk");

struct HandshakePacket {
  uint32_t rank = 0;
  uint32_t module_id = 0;
  uint32_t healthy_hw_ports_mask = 0;
  // qpn[peer_rank][link] = primary local QP number this rank created towards `peer_rank` on `link`.
  uint32_t qpn[kMaxWorldSize][3]{};
  // qpn_b[peer_rank][link] = secondary local QP on the same physical port (breaks QPC_REQ_BURST_SIZE=16 bubble).
  uint32_t qpn_b[kMaxWorldSize][3]{};
  uint32_t ctrl_qpn[kMaxWorldSize]{};
  uint64_t rtr_dummy_va = 0;
  uint64_t inbox_va = 0;
  uint64_t red_stage_va = 0;
  uint64_t rtr_sob_addr[comm_detail::kNumSyncSlots]{};
  uint64_t p1_sob_addr[comm_detail::kNumSyncSlots]{};
  uint64_t p2_sob_addr[comm_detail::kNumSyncSlots]{};
  char shm_path[64]{};
};
static_assert(sizeof(HandshakePacket) <= 1024u,
              "HandshakePacket must fit in one OOB allgather chunk (1024 B/rank)");

struct RegBufExchange {
  uint64_t dev_addr = 0;
  uint64_t bytes = 0;
};

struct P2pRecvPkt {
  uint32_t count = 0;
  uint32_t from[comm_detail::kMaxP2pRecvs]{};
  uint64_t addr[comm_detail::kMaxP2pRecvs]{};
  uint64_t bytes[comm_detail::kMaxP2pRecvs]{};
};
static_assert(sizeof(P2pRecvPkt) <= 1024u, "P2pRecvPkt must fit in one OOB allgather chunk");

// Per-device (keyed by hlthunk core_fd) Comm slot registry: kMaxCommsPerDevice
// disjoint 25-GP-SOB budget partitions inside SM1 network_gp_sos_3
// (8 * 25 = 200 <= 256 entries). Keying by core_fd allows single-process
// multi-card tests (e.g. 4 cards x 3 comms = 12 live Comms) to each use up to
// 8 independent scaleout_send streams per card.
std::mutex& comm_slot_mu() {
  static std::mutex mu;
  return mu;
}

std::unordered_map<int, uint32_t>& comm_slot_bits_map() {
  static std::unordered_map<int, uint32_t> bits;
  return bits;
}

uint32_t acquire_comm_slot(int core_fd) {
  std::lock_guard<std::mutex> lk(comm_slot_mu());
  uint32_t& bits = comm_slot_bits_map()[core_fd];
  for (uint32_t i = 0u; i < comm_detail::kMaxCommsPerDevice; ++i) {
    if ((bits & (1u << i)) == 0u) {
      bits |= (1u << i);
      return i;
    }
  }
  throw std::runtime_error(
      "native_comm: all " + std::to_string(comm_detail::kMaxCommsPerDevice) +
      " per-device scaleout_send streams are already in use");
}

void release_comm_slot(int core_fd, uint32_t idx) noexcept {
  std::lock_guard<std::mutex> lk(comm_slot_mu());
  if (idx >= comm_detail::kMaxCommsPerDevice) return;
  auto& map = comm_slot_bits_map();
  auto it = map.find(core_fd);
  if (it == map.end()) return;
  it->second &= ~(1u << idx);
  if (it->second == 0u) map.erase(it);
}

// Per-device exclusive owner for device-global `network_edma_0` SIBO global context.
// Prevents concurrent sub-communicators on the same card from overwriting each other's
// `sib_base_addr` / `sibo_rank_stride` registers.
std::unordered_map<int, const void*>& sibo_owner_map() {
  static std::unordered_map<int, const void*> owners;
  return owners;
}

bool try_acquire_sibo_owner(int core_fd, const void* owner) {
  std::lock_guard<std::mutex> lk(comm_slot_mu());
  auto& map = sibo_owner_map();
  auto it = map.find(core_fd);
  if (it != map.end() && it->second != owner) return false;
  map[core_fd] = owner;
  return true;
}

void release_sibo_owner(int core_fd, const void* owner) noexcept {
  std::lock_guard<std::mutex> lk(comm_slot_mu());
  auto& map = sibo_owner_map();
  auto it = map.find(core_fd);
  if (it != map.end() && it->second == owner) map.erase(it);
}

// Queries an SOB pool; returns false when the pool does not exist or is unreadable.
bool query_so_pool(scal_handle_t scal, const char* name, scal_so_pool_info& out) {
  scal_so_pool_handle_t h = nullptr;
  if (scal_get_so_pool_handle_by_name(scal, name, &h) != SCAL_SUCCESS || !h) return false;
  struct {
    scal_so_pool_info info;
    char pad[256];
  } buf{};
  if (scal_so_pool_get_info(h, &buf.info) != SCAL_SUCCESS) return false;
  out = buf.info;
  return true;
}

bool query_mon_pool(scal_handle_t scal, const char* name, scal_monitor_pool_info& out) {
  scal_monitor_pool_handle_t h = nullptr;
  if (scal_get_so_monitor_handle_by_name(scal, name, &h) != SCAL_SUCCESS || !h) return false;
  struct {
    scal_monitor_pool_info info;
    char pad[256];
  } buf{};
  if (scal_monitor_pool_get_info(h, &buf.info) != SCAL_SUCCESS) return false;
  out = buf.info;
  return true;
}

// Long SO entries owned by SCAL completion groups that must never be reclaimed.
uint32_t long_so_reserved_prefix(scal_handle_t scal, const scal_so_pool_info& lso) {
  static constexpr const char* kKnownCgs[] = {
      "compute_completion_queue0",
      "compute_completion_queue1",
      "compute_completion_queue2",
      "pdma_rx_completion_queue0",
      "pdma_rx_completion_queue1",
      "pdma_rx_completion_queue2",
      "pdma_tx_completion_queue0",
      "pdma_tx_completion_queue1",
      "pdma_tx_completion_queue2",
      "pdma_tx_commands_completion_queue0",
      "pdma_tx_commands_completion_queue1",
      "pdma_tx_commands_completion_queue2",
      "pdma_device2device_completion_queue0",
      "pdma_device2device_completion_queue1",
      "pdma_device2device_completion_queue2",
      "network_scaleup_init_completion_queue0",
  };
  uint32_t reserved_end = lso.baseIdx;
  for (const char* cg_name : kKnownCgs) {
    scal_comp_group_handle_t cg = nullptr;
    if (scal_get_completion_group_handle_by_name(scal, cg_name, &cg) != SCAL_SUCCESS || !cg) {
      continue;
    }
    struct {
      scal_completion_group_infoV3_t info;
      char pad[256];
    } cgi{};
    if (scal_completion_group_get_infoV3(cg, &cgi.info) != SCAL_SUCCESS) continue;
    if (cgi.info.long_so_sm == lso.smIndex && cgi.info.long_so_index >= lso.baseIdx &&
        cgi.info.long_so_index < lso.baseIdx + lso.size) {
      reserved_end = std::max(reserved_end, cgi.info.long_so_index + 8u);
    }
  }
  uint32_t prefix = reserved_end - lso.baseIdx;
  if (prefix < kLongSoPrefixFloor && lso.size > 192u) prefix = kLongSoPrefixFloor;
  prefix = align_up_u32(prefix, kLongSoAlign);
  return std::min(prefix, lso.size);
}

}  // namespace

// =============================================================================
// GaudiRtCommBackend::Impl
// =============================================================================
struct GaudiRtCommBackend::Impl {
  struct PeerConn {
    uint32_t module_id = 0;
    int num_links = 0;
    std::array<QpLink, 3> links{};
    std::array<QpLink, 3> links_b{};  // Second QP per physical port for >=128 KiB stripes (TXS burst pipelining)
    QpLink ctrl_link{};               // Dedicated control QP for 16B RTR (eliminates HoL blocking behind P1/P2 data WQEs)
    uint64_t rtr_dummy_va = 0;
    uint64_t inbox_va = 0;
    uint64_t red_stage_va = 0;
    std::array<uint64_t, comm_detail::kNumSyncSlots> rtr_sob_addr{};
    std::array<uint64_t, comm_detail::kNumSyncSlots> p1_sob_addr{};
    std::array<uint64_t, comm_detail::kNumSyncSlots> p2_sob_addr{};
  };

  struct RoundRecord {
    uint64_t target = 0;
    uint32_t ccb_pi_start = 0;
    uint32_t edma_pi_start = 0;
    std::array<std::array<uint64_t, 6>, kMaxWorldSize> posted_end{};
  };

  struct D2dCopySpec {
    uint64_t src = 0u;
    uint64_t dst = 0u;
    size_t bytes = 0u;
    bool valid() const noexcept { return bytes > 0u && src != dst; }
  };

  struct PeerXfer {
    uint32_t peer = 0;
    uint64_t lva = 0;
    uint64_t rva = 0;
    size_t bytes = 0;
    uint32_t red_cfg = 0;
  };

  using PendingDb = comm_detail::PendingDbEntry;

  struct InboxPlanKey {
    bool valid = false;
    const DirectRuntime* rt = nullptr;
    uint64_t send = 0;
    uint64_t recv = 0;
    size_t count = 0;
    uint32_t last_submit_so = 0;
    uint64_t last_submit_seq = 0;
  };

  struct TpcReducePlanKey {
    bool is_bf16 = true;
    bool is_inbox = true;
    uint64_t local_src = 0u;
    uint64_t dst = 0u;
    uint32_t n_elems = 0u;
    uint32_t slot_base = 0u;
    bool operator==(const TpcReducePlanKey& o) const noexcept {
      return is_bf16 == o.is_bf16 && is_inbox == o.is_inbox &&
             local_src == o.local_src && dst == o.dst &&
             n_elems == o.n_elems && slot_base == o.slot_base;
    }
  };

  struct TpcReduceCacheEntry {
    TpcReducePlanKey key{};
    std::unique_ptr<DirectPlan> plan;
    uint64_t lru_tick = 0u;
    uint64_t last_submit_seq = 0u;
  };

  // ---- immutable configuration -------------------------------------------
  const Device* dev = nullptr;
  ShmCoord* coord = nullptr;
  int group_id = -1;
  uint32_t rank = 0;
  uint32_t world_size = 2;
  int tier = 1;
  bool hw_chain_supported = false;
  uint32_t my_mod = 0;
  uint32_t allowed_mask = 0;
  bool allow_all = false;
  bool use_db_coalesce = true;
  bool use_lbw_burst_db = true;
  bool use_dual_qp = true;
  bool enable_fp32_hw_rmw = true;
  int core_fd = -1;
  scal_handle_t scal = nullptr;
  scal_pool_handle_t host_pool = nullptr;
  uint32_t comm_idx = 0;
  bool has_comm_slot = false;
  HblTransport* transport = nullptr;
  bool transport_acquired = false;
  std::array<comm_detail::UsrFifoHandle, 24> port_usr_fifos{};
  // mutable: QP WQE ring writes and `sq_pi` advance on every const collective.
  mutable std::array<PeerConn, kMaxWorldSize> peers{};

  // ---- hardware sync resources -------------------------------------------
  SobRef sob_base{};          // SM1, 25 contiguous GP SOBs: 8*3 slot SOBs + d2d SOB
  SobRef d2d_sob{};           // SM1, GP SOB #24 of this comm's partition
  MonRef gp_mon{};            // SM1, one GP monitor shared by all slot/d2d waits
  uint32_t comm_long_so_idx = 0u;
  uint32_t long_mon_comm = 0u;  // SM3, 4 chained monitors for the comm stream
  uint64_t wa_sob_addr = 0u;    // DCORE0 SW-67146 workaround SOB
  volatile uint32_t* sm3_objs = nullptr;

  uint32_t fence_dep = 64u;
  uint32_t fence_rtr = 65u;
  uint32_t fence_p1 = 66u;
  uint32_t fence_p2 = 67u;

  // ---- streams ------------------------------------------------------------
  mutable ArcCcb comm;
  mutable ArcCcb edma;
  bool comm_on_scaleup = false;  // true when `comm` is `scaleup_send{4+idx}` (direct network_edma_0 ownership)
  bool sibo_owned = false;       // true when this Comm holds the per-device SIBO global context lock
  bool sibo_ready = false;       // true when ALL ranks unanimously initialized SIBO_OPS_V3 on `scaleup_send`
  uint32_t sibo_done_sob_rel_idx = 0u;
  SobRef edma_go_sob{};
  SobRef edma_done_sob{};
  SobRef edma_step_sob{};
  MonRef edma_mon{};
  uint32_t edma_fence = 32u;
  uint32_t edma_signals_per_cmd = 1u;
  bool use_rmw_stagger = true;
  bool use_edma_self_copy = true;
  bool edma_ready = false;
  mutable bool last_d2d_used_edma = false;

  // SM1 GP & SM3 LongMonitor register caches (cut steady-state waits from 5/11 LBWs -> 1..2 LBWs).
  mutable comm_detail::GpMonRegCache gp_mon_cache{};
  mutable comm_detail::GpMonRegCache edma_mon_cache{};
  mutable comm_detail::LongMonRegCache long_mon_comm_cache{};

  enum class AsyncTailOwner : uint8_t { None = 0, Pdma = 1, Edma = 2 };
  mutable AsyncTailOwner async_tail_owner = AsyncTailOwner::None;
  mutable uint32_t pending_async_tail = 0u;
  mutable uint16_t inline_edma_pending_sigs = 0u;  // Live SM1 edma_step_sob count (cleared ONLY via auto_dec)
  mutable bool edma_lso_mon_configured = false;    // SM1 edma_mon -> SM3 comm_long_so(+1) persistent config
  mutable uint32_t inbox_rounds_since_rtr = 0u;    // Lockstep across all ranks (never cleared by local sync)
  mutable uint32_t ar_pp_streak = 0u;              // Lockstep <=2-bank AllReduce ping-pong Zero-RTR streak
  mutable uint64_t last_async_recv_lo = 0u;
  mutable size_t last_async_recv_bytes = 0u;
  mutable uint64_t last_async_hole_lo = 0u;  // Untouched self-shard inside in-place AG recv
  mutable size_t last_async_hole_bytes = 0u;

  size_t red_stage_chunk_bytes = 1u * 1024u * 1024u;
  mutable DeviceBuffer rtr_dummy_buf;
  mutable DeviceBuffer inbox_buf;      // 8 slots x W x 128 KiB (pool 0 for SIBO & BF16/FP32 TPC)
  mutable DeviceBuffer red_stage_buf;  // K=4 banks x W x 1 MiB (pool 1 for SIBO & BF16/FP32 TPC)
  mutable DeviceBuffer red_fp32_buf;   // 2 * red_stage_chunk_bytes (FP32 accumulator)
  mutable DeviceBuffer red_zero_buf;   // persistent zero source (Gaudi2 EDMA 16->32 widen requires red_ind=1)
  mutable DeviceBuffer red_sirb_buf;   // 3 EDMAs x red_stage_chunk_bytes (3 MiB SIRB scratch, primary comm only)

  // ---- mutable runtime state ---------------------------------------------
  mutable std::array<std::array<uint64_t, 6>, kMaxWorldSize> posted_wqes{};
  mutable std::array<std::array<uint64_t, 6>, kMaxWorldSize> retired_wqes{};
  mutable std::deque<RoundRecord> inflight_rounds;
  mutable uint64_t long_so_target = 0u;
  mutable int32_t last_used_slot = -1;
  mutable uint64_t seq = 0u;

  mutable std::vector<LongSoRef> pending_waits;
  mutable std::vector<PendingDb> dbs_p0;
  mutable std::vector<PendingDb> dbs_p1;
  mutable std::vector<PendingDb> dbs_p2;
  mutable std::vector<PendingDb> dbs_coalesced;

  mutable comm_detail::RegisteredBufferTable reg_table;

  // ---- /dev/shm VA exchange page ------------------------------------------
  mutable ShmVaPage* shm_page = nullptr;
  mutable uint64_t shm_epoch = 0u;

  // ---- cached Direct-Inbox BF16 reduce plans & attached DirectRuntime ------
  mutable DirectRuntime* attached_rt = nullptr;
  mutable uint64_t tpc_bf16_isa = 0u;
  mutable uint64_t tpc_f32_isa = 0u;
  mutable std::vector<TpcReduceCacheEntry> tpc_plan_cache;
  mutable uint64_t tpc_cache_tick = 0u;
  mutable comm_detail::PendingTpcTracker tpc_tracker{};

  mutable std::array<std::unique_ptr<DirectPlan>, comm_detail::kNumSyncSlots> inbox_plans{};
  mutable std::array<InboxPlanKey, comm_detail::kNumSyncSlots> inbox_keys{};

  // ---- double-buffer Epoch tracker & paired fast/slow telemetry ------------
  mutable comm_detail::DirectAgEpochTracker ag_epoch{};
  mutable CommStats stats{};

  bool quarantined = false;

  Impl(const Device& a_dev, ShmCoord& a_coord, int a_rank, int a_world_size, int a_tier,
       int group_id, const CommOptions& opts);
  ~Impl();

  // ---- small helpers ------------------------------------------------------
  SobRef slot_sob(size_t slot, uint32_t which) const noexcept {
    return SobRef{sob_base.sm_base, sob_base.sm_idx,
                  sob_base.so_idx + static_cast<uint32_t>(slot) * comm_detail::kSobsPerSlot + which,
                  sob_base.domain};
  }

  uint64_t long_so_addr() const noexcept {
    return comm_detail::kDcoreSmBases[3] + static_cast<uint64_t>(comm_long_so_idx) * 4ULL;
  }

  size_t next_slot() const noexcept {
    return static_cast<size_t>((last_used_slot + 1) % static_cast<int32_t>(comm_detail::kNumSyncSlots));
  }

  uint64_t read_sm3_long_so(uint32_t so) const noexcept {
    if (!sm3_objs) return 0u;
    for (;;) {
      const uint64_t h1a = scal_read_mapped_reg(&sm3_objs[so + 1u]) & 0x7FFFu;
      const uint64_t h2 = scal_read_mapped_reg(&sm3_objs[so + 2u]) & 0x7FFFu;
      const uint64_t h3 = scal_read_mapped_reg(&sm3_objs[so + 3u]) & 0x7FFFu;
      const uint64_t l0 = scal_read_mapped_reg(&sm3_objs[so + 0u]) & 0x7FFFu;
      const uint64_t h1b = scal_read_mapped_reg(&sm3_objs[so + 1u]) & 0x7FFFu;
      if (h1a == h1b) {
        return l0 | (h1a << 15) | (h2 << 30) | (h3 << 45);
      }
    }
  }

  void oob_allgather_impl(const void* send_buf, void* recv_buf, size_t bytes) const {
    if (group_id >= 0) {
      coord->oob_allgather_group(group_id, static_cast<int>(rank), static_cast<int>(world_size),
                                 send_buf, recv_buf, bytes);
    } else {
      coord->oob_allgather(static_cast<int>(rank), send_buf, recv_buf, bytes);
    }
  }

  void barrier_impl(uint64_t timeout_ms = 60000) const {
    if (group_id >= 0) {
      coord->barrier_group(group_id, static_cast<int>(world_size), timeout_ms);
    } else {
      coord->barrier(timeout_ms);
    }
  }

  uint64_t read_long_so() const noexcept { return read_sm3_long_so_fast(comm_long_so_idx, long_so_target); }

  // Tiered fast SM3 LongSO reader: 1 MMIO read when known ceiling < 32767,
  // 2-3 reads when < 2^30, full 5-read atomic snapshot above 2^30.
  uint64_t read_sm3_long_so_fast(uint32_t so, uint64_t known_max) const noexcept {
    if (!sm3_objs) return 0u;
    if (known_max > 0u && known_max < 0x7FFFu) {
      return scal_read_mapped_reg(&sm3_objs[so]) & 0x7FFFu;
    }
    if (known_max > 0u && known_max < (1ULL << 30)) {
      for (;;) {
        const uint64_t h1a = scal_read_mapped_reg(&sm3_objs[so + 1u]) & 0x7FFFu;
        const uint64_t l0 = scal_read_mapped_reg(&sm3_objs[so + 0u]) & 0x7FFFu;
        const uint64_t h1b = scal_read_mapped_reg(&sm3_objs[so + 1u]) & 0x7FFFu;
        if (h1a == h1b) return l0 | (h1a << 15);
      }
    }
    return read_sm3_long_so(so);
  }

  uint64_t known_sm3_ceiling(uint32_t so, uint64_t target_hint) const noexcept {
    if (so == comm_long_so_idx) return std::max(long_so_target, target_hint);
    if (attached_rt && so == attached_rt->comm_tpc_long_so()) {
      return std::max(attached_rt->comm_tpc_seq(), target_hint);
    }
    if (attached_rt && so == attached_rt->hcl_out_long_so(0u)) {
      return std::max(attached_rt->hcl_out_seq(0u), target_hint);
    }
    if (attached_rt && attached_rt->hcl_bridge_lanes() >= 2u &&
        so == attached_rt->hcl_out_long_so(1u)) {
      return std::max(attached_rt->hcl_out_seq(1u), target_hint);
    }
    return 0u;  // Unknown external SM3 LongSO -> fall back to full 5-read snapshot
  }

  uint64_t read_long_so_fast(uint64_t expected_max) const noexcept {
    return read_sm3_long_so_fast(comm_long_so_idx, std::max(long_so_target, expected_max));
  }

  void wait_comm_target(uint64_t target, uint64_t timeout_us = kWaitTimeoutUs) const {
    if (target == 0u) return;
    if (comm.pi != comm.submitted_pi) {
      comm.submit();
    } else if (read_long_so_fast(target) >= target) {
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0u;
    for (;;) {
      const uint64_t cur = read_long_so_fast(target);
      if (cur >= target) return;
      if (++spins < 1024u) {
        cpu_relax();
      } else {
        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() -
                                                                 t0)
                .count());
        if (us >= timeout_us) {
          char diag[768]{};
          const uint32_t slot = (last_used_slot >= 0) ? static_cast<uint32_t>(last_used_slot) : 0u;
          int32_t rtr_v = -1, p1_v = -1, p2_v = -1, d2d_v = -1;
          scal_sm_info_t sm1{};
          if (scal && scal_get_sm_info(scal, 1u, &sm1) == SCAL_SUCCESS && sm1.objs) {
            rtr_v = static_cast<int32_t>(
                scal_read_mapped_reg(&sm1.objs[sob_base.so_idx + slot * 3u + 0u]) & 0x7FFFu);
            p1_v = static_cast<int32_t>(
                scal_read_mapped_reg(&sm1.objs[sob_base.so_idx + slot * 3u + 1u]) & 0x7FFFu);
            p2_v = static_cast<int32_t>(
                scal_read_mapped_reg(&sm1.objs[sob_base.so_idx + slot * 3u + 2u]) & 0x7FFFu);
            d2d_v = static_cast<int32_t>(
                scal_read_mapped_reg(&sm1.objs[d2d_sob.so_idx]) & 0x7FFFu);
          }
          const uint32_t p0 = (rank == 0u) ? 1u : 0u;
          std::snprintf(
              diag, sizeof(diag),
              " slot=%u seq=%llu sob=[rtr=%d p1=%d p2=%d d2d=%d] base=%u d2d_so=%u gp_mon=%u "
              "comm=[dccm=0x%llx pi=%u cal=%u sal=%u] "
              "p0=[mod=%u hw=%u ib=%u qpn=%u db=0x%llx]",
              slot, static_cast<unsigned long long>(seq), rtr_v, p1_v, p2_v, d2d_v,
              sob_base.so_idx, d2d_sob.so_idx, gp_mon.mon_idx,
              static_cast<unsigned long long>(comm.dccm_msg_q_addr),
              comm.pi, comm.cmd_align, comm.sub_align,
              peers[p0].module_id, peers[p0].links[0].hw_port, peers[p0].links[0].ib_port,
              peers[p0].links[0].local_qpn,
              static_cast<unsigned long long>(peers[p0].links[0].db_lbu));
          throw std::runtime_error(std::string("native_comm: comm stream timed out waiting for SM3 Long SO ") +
                                   std::to_string(comm_long_so_idx) + " >= " +
                                   std::to_string(target) + " (current=" + std::to_string(cur) +
                                   ")" + diag);
        }
        std::this_thread::yield();
      }
    }
  }

  void wait_sm3_long_so_ref(const LongSoRef& ref, uint64_t timeout_us = kWaitTimeoutUs) const {
    if (!ref.valid()) return;
    if (ref.so_idx == comm_long_so_idx) {
      wait_comm_target(ref.target, timeout_us);
      return;
    }
    const uint64_t ceil_val = known_sm3_ceiling(ref.so_idx, ref.target);
    if (read_sm3_long_so_fast(ref.so_idx, ceil_val) >= ref.target) return;
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0u;
    for (;;) {
      const uint64_t cur = read_sm3_long_so_fast(ref.so_idx, ceil_val);
      if (cur >= ref.target) return;
      if (++spins < 1024u) {
        cpu_relax();
      } else {
        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0)
                .count());
        if (us >= timeout_us) {
          throw std::runtime_error(
              "native_comm: timed out waiting for SM3 Long SO " + std::to_string(ref.so_idx) +
              " >= " + std::to_string(ref.target) + " (current=" + std::to_string(cur) + ")");
        }
        std::this_thread::yield();
      }
    }
  }

  bool can_use_tpc_reduce() const noexcept {
    return attached_rt != nullptr && attached_rt->hcl_bridge_enabled();
  }

  bool can_use_sibo_fp32(hcclDataType_t dtype, size_t slice_bytes) const noexcept {
    if (!(comm_on_scaleup && sibo_ready && dtype == hcclFloat32 &&
          slice_bytes >= 256u && (slice_bytes % 128u) == 0u)) {
      return false;
    }
    // On 8c (rank_count=7), 3-EDMA SIBO_OPS_V3 saturates at ~46 us/MiB (> 28 us/MiB
    // 250 GB/s RoCE wire), whereas 24-TPC FP32 on mme_attention1 runs asynchronously
    // at ~10 us/MiB. Keep SIBO_OPS_V3 for <=256 KiB slices (beats HCL 1.08-1.45x
    // without cross-ARC hops) and route >256 KiB 8c slices to 24-TPC when available.
    if (world_size > 4u && can_use_tpc_reduce() && slice_bytes > 256u * 1024u) {
      return false;
    }
    return true;
  }

  uint32_t tpc_reduce_out_long_so(const DirectRuntime& rt) const noexcept {
    return rt.comm_tpc_long_so();
  }

  static comm_detail::PendingTpcRef to_tpc_ref(const LongSoRef& r) noexcept {
    return comm_detail::PendingTpcRef{r.sm_base, r.sm_idx, r.so_idx, r.target};
  }

  static LongSoRef from_tpc_ref(const comm_detail::PendingTpcRef& r) noexcept {
    return LongSoRef{r.sm_base, r.sm_idx, r.so_idx, r.target};
  }

  void merge_tpc_hazards(uint64_t read_lo, size_t read_bytes,
                         uint64_t write_lo, size_t write_bytes,
                         uint32_t same_write_lane_so_idx,
                         size_t reuse_inbox_slot, bool reuse_stage) const {
    std::array<comm_detail::PendingTpcRef, comm_detail::PendingTpcTracker::kMaxEntries> waits{};
    const size_t n = tpc_tracker.collect_hazards_and_prune(
        read_lo, read_bytes, write_lo, write_bytes, same_write_lane_so_idx,
        reuse_inbox_slot, reuse_stage, waits.data());
    for (size_t i = 0u; i < n; ++i) {
      merge_pending_wait(from_tpc_ref(waits[i]));
    }
  }

  void emit_stage_tpc_waits_on_comm() const {
    std::array<comm_detail::PendingTpcRef, comm_detail::PendingTpcTracker::kMaxEntries> waits{};
    const size_t n = tpc_tracker.collect_stage_and_prune(waits.data());
    for (size_t i = 0u; i < n; ++i) {
      emit_wait_long_so(comm, from_tpc_ref(waits[i]), long_mon_comm, fence_dep);
    }
  }

  void merge_and_clear_last_tpc() const {
    std::array<comm_detail::PendingTpcRef, comm_detail::PendingTpcTracker::kMaxEntries> waits{};
    const size_t n = tpc_tracker.collect_all_and_clear(waits.data());
    for (size_t i = 0u; i < n; ++i) {
      merge_pending_wait(from_tpc_ref(waits[i]));
    }
  }

  TpcReduceCacheEntry& get_or_build_tpc_reduce_plan(DirectRuntime& rt, bool is_bf16, bool is_inbox,
                                                    uint64_t local_src, uint64_t dst,
                                                    uint32_t n_elems, uint32_t slot_base) const {
    const TpcReducePlanKey key{is_bf16, is_inbox, local_src, dst, n_elems, slot_base};
    for (auto& e : tpc_plan_cache) {
      if (e.key == key && e.plan) {
        e.lru_tick = ++tpc_cache_tick;
        return e;
      }
    }
    size_t dst_idx = tpc_plan_cache.size();
    if (tpc_plan_cache.size() >= kTpcReduceCacheCap) {
      size_t victim = 0u;
      for (size_t i = 1u; i < tpc_plan_cache.size(); ++i) {
        if (tpc_plan_cache[i].lru_tick < tpc_plan_cache[victim].lru_tick) victim = i;
      }
      if (tpc_plan_cache[victim].last_submit_seq > 0u) {
        wait_sm3_long_so_ref(LongSoRef{comm_detail::kDcoreSmBases[3], 3u,
                                       tpc_reduce_out_long_so(rt),
                                       tpc_plan_cache[victim].last_submit_seq});
      }
      tpc_plan_cache[victim].plan.reset();
      dst_idx = victim;
    } else {
      tpc_plan_cache.emplace_back();
    }

    uint64_t isa = 0u;
    if (is_bf16) {
      if (tpc_bf16_isa == 0u) {
        tpc_bf16_isa = rt.load_tpc_elf(
            g2m::resolve_tpc_obj_dir({}, "g2m_comm_inbox_reduce_bf16_gaudi2.o") +
            "/g2m_comm_inbox_reduce_bf16_gaudi2.o");
      }
      isa = tpc_bf16_isa;
    } else {
      if (tpc_f32_isa == 0u) {
        tpc_f32_isa = rt.load_tpc_elf(
            g2m::resolve_tpc_obj_dir({}, "g2m_comm_reduce_f32_gaudi2.o") +
            "/g2m_comm_reduce_f32_gaudi2.o");
      }
      isa = tpc_f32_isa;
    }

    auto plan = std::make_unique<DirectPlan>(rt);
    const bool use_c2 = rt.comm_tpc_lane_enabled();
    if (use_c2) plan->use_comm_tpc_lane();
    const DType dt = is_bf16 ? DType::BF16 : DType::F32;
    const uint32_t elem_b = is_bf16 ? 2u : 4u;
    const uint64_t stage_addr = is_inbox ? inbox_buf.address() : red_stage_buf.address();
    const uint32_t stage_stride_elems =
        static_cast<uint32_t>((is_inbox ? kInboxRowBytes : red_stage_chunk_bytes) / elem_b);
    const uint32_t stage_rows =
        (is_inbox ? static_cast<uint32_t>(comm_detail::kNumSyncSlots) : kRedStageBanks) *
        world_size;
    DirectTpcTensor tensors[3] = {
        DirectTpcTensor{local_src, dt, 2u, {n_elems, 1u, 1u, 1u, 1u}, {0u, 0u, 0u, 0u, 0u}, 0u},
        DirectTpcTensor{stage_addr, dt, 2u, {stage_stride_elems, stage_rows, 1u, 1u, 1u},
                        {0u, 0u, 0u, 0u, 0u}, 0u},
        DirectTpcTensor{dst, dt, 2u, {n_elems, 1u, 1u, 1u, 1u}, {0u, 0u, 0u, 0u, 0u}, 0u},
    };
    const uint32_t srfs[3] = {world_size, rank, slot_base};
    const uint32_t tile_elems = is_bf16 ? 128u : 64u;
    const uint32_t n_tiles = (n_elems + tile_elems - 1u) / tile_elems;
    plan->add_tpc_grid(isa, tensors, srfs, {n_tiles, 1u, 1u, 1u, 1u}, /*split_dim=*/0u,
                       /*tpcs=*/24u, /*wait_sob=*/-1, /*wait_target=*/0u,
                       /*sig_sob=*/use_c2 ? -3 : -1);
    plan->prepare();

    TpcReduceCacheEntry& e = tpc_plan_cache[dst_idx];
    e.key = key;
    e.plan = std::move(plan);
    e.lru_tick = ++tpc_cache_tick;
    e.last_submit_seq = 0u;
    return e;
  }

  uint64_t launch_tpc_reduce(DirectRuntime& rt, uint64_t wait_comm_target_val, bool is_bf16,
                             bool is_inbox, uint64_t local_src, uint64_t dst, size_t slice_bytes,
                             uint32_t slot_base) const {
    const uint32_t elem_b = is_bf16 ? 2u : 4u;
    const uint32_t n_elems = static_cast<uint32_t>(slice_bytes / elem_b);
    TpcReduceCacheEntry& entry =
        get_or_build_tpc_reduce_plan(rt, is_bf16, is_inbox, local_src, dst, n_elems, slot_base);
    uint64_t tpc_done_seq = 0u;
    if (rt.comm_tpc_lane_enabled()) {
      tpc_done_seq = rt.submit_comm_tpc_after_hcl(comm_long_so_idx, wait_comm_target_val, *entry.plan);
    } else {
      rt.submit_plan_after_hcl(comm_long_so_idx, wait_comm_target_val, *entry.plan,
                               /*signal_host=*/false, &tpc_done_seq, /*also_fence63=*/true);
    }
    entry.last_submit_seq = tpc_done_seq;
    return tpc_done_seq;
  }

  void attach_direct_runtime(DirectRuntime* rt) {
    if (attached_rt == rt) return;
    synchronize();
    tpc_plan_cache.clear();
    tpc_cache_tick = 0u;
    tpc_bf16_isa = 0u;
    tpc_f32_isa = 0u;
    for (auto& p : inbox_plans) p.reset();
    inbox_keys.fill(InboxPlanKey{});
    tpc_tracker.clear_all();
    attached_rt = rt;
  }

  // ---- CCB emitters -------------------------------------------------------
  void emit_wait_gp_sob(ArcCcb& s, const SobRef& sob, const MonRef& mon, uint16_t target,
                        uint32_t fence_id, bool auto_dec) const {
    if (!sob.valid() || !mon.valid() || sob.sm_idx != mon.sm_idx) {
      throw std::invalid_argument("native_comm: invalid or mismatched SOB/monitor reference");
    }
    if (target == 0u || target > 0x7FFFu) {
      throw std::invalid_argument("native_comm: GP SOB target out of 15-bit range");
    }
    if (s.dccm_msg_q_addr == 0u) {
      throw std::runtime_error("native_comm: missing scheduler DCCM message queue address for '" +
                               s.name + "'");
    }
    const uint64_t sm = mon.sm_base;
    const uint32_t m = mon.mon_idx;
    comm_detail::GpMonRegCache* cache = nullptr;
    if (&s == &comm && mon.mon_idx == gp_mon.mon_idx) cache = &gp_mon_cache;
    else if (&s == &edma && mon.mon_idx == edma_mon.mon_idx) cache = &edma_mon_cache;

    comm_detail::GpMonWriteMask wm{true, true, true};
    if (cache) wm = cache->plan_and_update(s.dccm_msg_q_addr, fence_id, sob.so_idx);

    if (wm.write_cfg) {
      s.lbw(comm_detail::sm_mon_cfg(sm, m),
            comm_detail::encode_mon_config(sob.so_idx, /*wr_num_m1=*/0u, /*is_long=*/false));
    }
    if (wm.write_addr) {
      s.lbw(comm_detail::sm_mon_addrh(sm, m), static_cast<uint32_t>(s.dccm_msg_q_addr >> 32));
      s.lbw(comm_detail::sm_mon_addrl(sm, m),
            static_cast<uint32_t>(s.dccm_msg_q_addr & 0xFFFFFFFFULL));
    }
    if (wm.write_data) {
      s.lbw(comm_detail::sm_mon_data(sm, m), comm_detail::encode_fence_update_payload(fence_id));
    }
    s.lbw(comm_detail::sm_mon_arm(sm, m), comm_detail::encode_mon_arm_ge(sob.so_idx, target));
    s.fence_wait(fence_id, 1u);
    if (auto_dec) {
      const int16_t neg = static_cast<int16_t>(-static_cast<int32_t>(target));
      s.lbw(sob.mmio_addr(), comm_detail::encode_sob_add(neg, /*is_long=*/false));
    }
  }

  // 60-bit SM3 Long SO LongMonitor (with the Gaudi2 SW-67146 dual-write workaround + register cache).
  void emit_wait_long_so(ArcCcb& s, const LongSoRef& ref, uint32_t mon_idx,
                         uint32_t fence_id) const {
    if (!ref.valid()) return;
    if (s.dccm_msg_q_addr == 0u) {
      throw std::runtime_error("native_comm: missing scheduler DCCM message queue address for '" +
                               s.name + "'");
    }
    const uint64_t sm = ref.sm_base;
    const uint32_t m = mon_idx;
    const uint32_t so = ref.so_idx;
    const uint64_t tgt = ref.target;
    comm_detail::LongMonRegCache* cache =
        (&s == &comm && mon_idx == long_mon_comm) ? &long_mon_comm_cache : nullptr;

    comm_detail::LongMonWriteMask wm{true, true, true, true, {true, true, true}};
    if (cache) wm = cache->plan_and_update(s.dccm_msg_q_addr, wa_sob_addr, fence_id, so, tgt);

    if (wm.write_cfg) {
      s.lbw(comm_detail::sm_mon_cfg(sm, m),
            comm_detail::encode_mon_config(so, /*wr_num_m1=*/1u, /*is_long=*/true));
    }
    if (wm.write_pay0_addr) {
      s.lbw(comm_detail::sm_mon_addrh(sm, m), static_cast<uint32_t>(s.dccm_msg_q_addr >> 32));
      s.lbw(comm_detail::sm_mon_addrl(sm, m),
            static_cast<uint32_t>(s.dccm_msg_q_addr & 0xFFFFFFFFULL));
    }
    if (wm.write_pay0_data) {
      s.lbw(comm_detail::sm_mon_data(sm, m), comm_detail::encode_fence_update_payload(fence_id));
    }
    if (wm.write_pay1_wa) {
      // Payload 1: SW-67146 dummy write of 0 into the DCORE0 workaround SOB.
      s.lbw(comm_detail::sm_mon_addrh(sm, m + 1u), static_cast<uint32_t>(wa_sob_addr >> 32));
      s.lbw(comm_detail::sm_mon_addrl(sm, m + 1u),
            static_cast<uint32_t>(wa_sob_addr & 0xFFFFFFFFULL));
      s.lbw(comm_detail::sm_mon_data(sm, m + 1u), 0u);
    }
    for (uint32_t k = 3u; k >= 1u; --k) {
      if (wm.write_hi_arm[k - 1u]) {
        const uint16_t hi15 = static_cast<uint16_t>((tgt >> (15u * k)) & 0x7FFFu);
        s.lbw(comm_detail::sm_mon_arm(sm, m + k), comm_detail::encode_mon_arm_long_hi(hi15));
      }
    }
    s.lbw(comm_detail::sm_mon_arm(sm, m),
          comm_detail::encode_mon_arm_ge(so, static_cast<uint16_t>(tgt & 0x7FFFu)));
    s.fence_wait(fence_id, 1u);
  }

  void merge_pending_wait(const LongSoRef& ref) const {
    if (!ref.valid()) return;
    for (auto& e : pending_waits) {
      if (e.sm_idx == ref.sm_idx && e.so_idx == ref.so_idx) {
        if (ref.target > e.target) e.target = ref.target;
        return;
      }
    }
    pending_waits.push_back(ref);
  }

  void emit_frontier(ArcCcb& s, uint32_t mon_idx, uint32_t fence_id) const {
    const LongSoRef self{comm_detail::kDcoreSmBases[3], 3u, comm_long_so_idx, long_so_target};
    for (const auto& w : pending_waits) {
      if (!w.valid()) continue;
      // The comm stream is already FIFO-ordered after its own Long SO.
      if (&s == &comm && w.sm_idx == self.sm_idx && w.so_idx == self.so_idx) continue;
      emit_wait_long_so(s, w, mon_idx, fence_id);
    }
  }

  void consume_pending_waits() const { pending_waits.clear(); }

  void ring_dbs(ArcCcb& s, const std::vector<PendingDb>& dbs) const {
    if (dbs.empty()) return;
    const PendingDb* src = dbs.data();
    size_t n = dbs.size();
    if (use_db_coalesce) {
      dbs_coalesced.resize(n);
      n = comm_detail::coalesce_pending_doorbells(dbs.data(), n, dbs_coalesced.data());
      src = dbs_coalesced.data();
    }
    if (use_lbw_burst_db) {
      s.lbw_burst(src, n);
    } else {
      for (size_t i = 0u; i < n; ++i) {
        s.lbw(src[i].db_lbu, src[i].sq_pi);
        s.lbw(src[i].db_lbu + 4u, src[i].qpn);
      }
    }
  }

  void write_wqe(QpLink& ql, uint64_t lva, uint64_t rva, uint32_t bytes, uint64_t rsob_addr,
                 uint32_t red_cfg, uint64_t local_ack_sob_addr, std::vector<PendingDb>& dbs) const {
    const uint32_t idx = ql.sq_pi & ql.wq_mask;
    const Gaudi2SqWqe sq =
        comm_detail::encode_sq_wqe_sob(idx, lva, rva, bytes, rsob_addr,
                                       comm_detail::encode_sob_add(static_cast<int16_t>(1), false),
                                       red_cfg);
    ql.swq[idx].data[0] = sq.data[0];
    ql.swq[idx].data[1] = sq.data[1];
    ql.swq[idx].data[2] = sq.data[2];
    ql.swq[idx].data[3] = sq.data[3];
    if (ql.rwq) {
      const Gaudi2RqWqe rq = (local_ack_sob_addr != 0u)
                                 ? comm_detail::encode_rq_wqe_local_sob(idx, bytes, local_ack_sob_addr)
                                 : comm_detail::encode_rq_wqe_noop(idx, bytes);
      ql.rwq[idx].data[0] = rq.data[0];
      ql.rwq[idx].data[1] = rq.data[1];
    }
    ql.sq_pi = (ql.sq_pi + 1u) & ql.wq_mask;
    dbs.push_back(PendingDb{ql.db_lbu, ql.sq_pi, ql.local_qpn});
  }

  void write_wqe_nosob(QpLink& ql, uint64_t lva, uint64_t rva, uint32_t bytes,
                       uint32_t red_cfg, std::vector<PendingDb>& dbs) const {
    const uint32_t idx = ql.sq_pi & ql.wq_mask;
    const Gaudi2SqWqe sq =
        comm_detail::encode_sq_wqe_no_comp(idx, lva, rva, bytes, red_cfg);
    ql.swq[idx].data[0] = sq.data[0];
    ql.swq[idx].data[1] = sq.data[1];
    ql.swq[idx].data[2] = sq.data[2];
    ql.swq[idx].data[3] = sq.data[3];
    if (ql.rwq) {
      const Gaudi2RqWqe rq = comm_detail::encode_rq_wqe_noop(idx, bytes);
      ql.rwq[idx].data[0] = rq.data[0];
      ql.rwq[idx].data[1] = rq.data[1];
    }
    ql.sq_pi = (ql.sq_pi + 1u) & ql.wq_mask;
    dbs.push_back(PendingDb{ql.db_lbu, ql.sq_pi, ql.local_qpn});
  }

  size_t dual_qp_min_stripe() const noexcept {
    return comm_detail::dual_qp_min_stripe_bytes(world_size);
  }

  void add_xfer_wqe_need(uint32_t peer, size_t bytes,
                         std::array<std::array<uint32_t, 6>, kMaxWorldSize>& need,
                         uint32_t* out_tx_sobs = nullptr) const noexcept {
    if (bytes == 0u) return;
    size_t off[3]{}, len[3]{};
    const int nl = comm_detail::stripe_bytes(bytes, peers[peer].num_links, off, len);
    const size_t min_stripe = dual_qp_min_stripe();
    for (int l = 0; l < nl; ++l) {
      size_t qoff[2]{}, qlen[2]{};
      const int nq =
          comm_detail::split_link_dual_qp(off[l], len[l], use_dual_qp, qoff, qlen, min_stripe);
      for (int q = 0; q < nq; ++q) {
        const uint32_t nw = static_cast<uint32_t>(
            (qlen[q] + comm_detail::kSuMaxWqeBytes - 1u) / comm_detail::kSuMaxWqeBytes);
        need[peer][static_cast<size_t>(q * 3 + l)] += nw;
        if (out_tx_sobs) *out_tx_sobs += 1u;
      }
    }
  }

  // Emits striped transfers in stripe-major order across peers, applying cyclic
  // RMW link stagger on destination-side reductions, dual-QP TXS burst pipelining
  // on >=128 KiB link stripes, and tail-WQE single-SOB completion on every active
  // (peer, link, qp) stream.
  void emit_xfers_wqes(const std::vector<PeerXfer>& xfers,
                       const std::array<uint64_t, comm_detail::kNumSyncSlots> PeerConn::*rsob_arr,
                       size_t slot, uint64_t local_ack_sob_addr,
                       std::vector<PendingDb>& dbs,
                       uint32_t& out_tx_sobs) const {
    struct Prepared {
      size_t off[3]{};
      size_t len[3]{};
      int nl = 0;
      uint32_t stagger = 0;
    };
    std::array<Prepared, kMaxWorldSize * 4u> prep_stack{};
    std::vector<Prepared> prep_heap;
    Prepared* prep = prep_stack.data();
    if (xfers.size() > prep_stack.size()) {
      prep_heap.resize(xfers.size());
      prep = prep_heap.data();
    }
    int max_nl = 0;
    for (size_t xi = 0u; xi < xfers.size(); ++xi) {
      const PeerXfer& xf = xfers[xi];
      prep[xi].nl = comm_detail::stripe_bytes(xf.bytes, peers[xf.peer].num_links,
                                              prep[xi].off, prep[xi].len);
      if (xf.red_cfg != 0u && use_rmw_stagger && prep[xi].nl > 1) {
        const uint32_t step = (xf.peer + world_size - rank) % world_size;
        prep[xi].stagger = step % static_cast<uint32_t>(prep[xi].nl);
      }
      if (prep[xi].nl > max_nl) max_nl = prep[xi].nl;
    }
    for (int i = 0; i < max_nl; ++i) {
      for (size_t xi = 0u; xi < xfers.size(); ++xi) {
        const PeerXfer& xf = xfers[xi];
        if (i >= prep[xi].nl) continue;
        const int li = (i + static_cast<int>(prep[xi].stagger)) % prep[xi].nl;
        const size_t stripe_off = prep[xi].off[li];
        const size_t stripe_len = prep[xi].len[li];
        if (stripe_len == 0u) continue;
        size_t qoff[2]{}, qlen[2]{};
        const int nq = comm_detail::split_link_dual_qp(stripe_off, stripe_len, use_dual_qp, qoff,
                                                       qlen, dual_qp_min_stripe());
        const uint64_t rsob = (peers[xf.peer].*rsob_arr)[slot];
        for (int q = 0; q < nq; ++q) {
          size_t cur = qoff[q];
          size_t left = qlen[q];
          QpLink& ql = (q == 0) ? peers[xf.peer].links[static_cast<size_t>(li)]
                                : peers[xf.peer].links_b[static_cast<size_t>(li)];
          while (left > 0u) {
            const uint32_t chunk =
                static_cast<uint32_t>(std::min<size_t>(left, comm_detail::kSuMaxWqeBytes));
            const bool is_tail = (chunk == left);
            if (is_tail) {
              write_wqe(ql, xf.lva + cur, xf.rva + cur, chunk, rsob, xf.red_cfg,
                        local_ack_sob_addr, dbs);
            } else {
              write_wqe_nosob(ql, xf.lva + cur, xf.rva + cur, chunk, xf.red_cfg, dbs);
            }
            cur += chunk;
            left -= chunk;
          }
          ++out_tx_sobs;
        }
      }
    }
  }

  void bump_comm_long_so() const {
    comm.lbw(long_so_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), true));
    ++long_so_target;
  }

  // ---- completion tracking / capacity ------------------------------------
  void reap_completed_rounds() const {
    if (inflight_rounds.empty()) return;
    const uint64_t cur = read_long_so();
    while (!inflight_rounds.empty() && cur >= inflight_rounds.front().target) {
      retired_wqes = inflight_rounds.front().posted_end;
      inflight_rounds.pop_front();
    }
  }

  void ensure_capacity(const std::array<std::array<uint32_t, 6>, kMaxWorldSize>& need,
                       uint32_t est_comm_bytes = kMaxRoundCcbBytes,
                       uint32_t est_edma_bytes = 16384u) const {
    bool reaped = false;
    for (;;) {
      bool wqe_full = false;
      for (uint32_t p = 0u; p < world_size && !wqe_full; ++p) {
        if (p == rank) continue;
        for (int l = 0; l < peers[p].num_links; ++l) {
          const size_t li = static_cast<size_t>(l);
          const uint64_t qcap = peers[p].links[li].wq_size;
          const uint64_t inflight0 = posted_wqes[p][li] + need[p][li] - retired_wqes[p][li];
          if (qcap <= 4u || inflight0 >= qcap - 4u) {
            wqe_full = true;
            break;
          }
          if (use_dual_qp) {
            const size_t li_b = li + 3u;
            const uint64_t qcap_b = peers[p].links_b[li].wq_size;
            const uint64_t inflight1 =
                posted_wqes[p][li_b] + need[p][li_b] - retired_wqes[p][li_b];
            if (qcap_b <= 4u || inflight1 >= qcap_b - 4u) {
              wqe_full = true;
              break;
            }
          }
        }
      }
      const bool ccb_full =
          !inflight_rounds.empty() &&
          (static_cast<uint32_t>(comm.pi - inflight_rounds.front().ccb_pi_start) +
               est_comm_bytes >=
           comm.size);
      const bool edma_ccb_full =
          !comm_on_scaleup && edma_ready && edma.size > 0u && !inflight_rounds.empty() &&
          (static_cast<uint32_t>(edma.pi - inflight_rounds.front().edma_pi_start) +
               est_edma_bytes >=
           edma.size);
      if (!wqe_full && !ccb_full && !edma_ccb_full) return;
      if (!reaped) {
        reap_completed_rounds();
        reaped = true;
        continue;
      }
      if (inflight_rounds.empty()) {
        throw std::runtime_error(
            "native_comm: single collective requires more WQEs than QP depth (" +
            std::to_string(kQpWqSize) + ")");
      }
      comm.submit();
      wait_comm_target(inflight_rounds.front().target);
      retired_wqes = inflight_rounds.front().posted_end;
      inflight_rounds.pop_front();
      reap_completed_rounds();
    }
  }

  void record_round(uint64_t target, uint32_t ccb_pi_start,
                    const std::array<std::array<uint32_t, 6>, kMaxWorldSize>& need,
                    uint32_t edma_pi_start_override = UINT32_MAX) const {
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      for (int l = 0; l < peers[p].num_links; ++l) {
        const size_t li = static_cast<size_t>(l);
        posted_wqes[p][li] += need[p][li];
        posted_wqes[p][li + 3u] += need[p][li + 3u];
      }
    }
    RoundRecord rec;
    rec.target = target;
    rec.ccb_pi_start = ccb_pi_start;
    rec.edma_pi_start = (edma_pi_start_override != UINT32_MAX) ? edma_pi_start_override : edma.pi;
    rec.posted_end = posted_wqes;
    inflight_rounds.push_back(rec);
  }

  // ---- peer recv VA resolution -------------------------------------------
  void exchange_peer_recv_vas(uint64_t my_va, size_t my_bytes, uint64_t* out_peer_vas) const {
    if (shm_page) {
      const uint64_t ep = ++shm_epoch;
      ShmVaSlot& slot = shm_page->slots[ep & (ShmVaPage::kSlots - 1u)];
      slot.addr[rank] = my_va;
      slot.bytes[rank] = static_cast<uint64_t>(my_bytes);
      slot.epoch[rank].store(ep, std::memory_order_release);
      const auto t0 = std::chrono::steady_clock::now();
      uint32_t spins = 0u;
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) {
          out_peer_vas[p] = my_va;
          continue;
        }
        while (slot.epoch[p].load(std::memory_order_acquire) < ep) {
          if (++spins < 4096u) {
            cpu_relax();
          } else {
            const uint64_t us = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(
                    std::chrono::steady_clock::now() - t0)
                    .count());
            if (us >= kWaitTimeoutUs) {
              throw std::runtime_error(
                  "native_comm: peer recv VA exchange timed out (collectives must be invoked in "
                  "lockstep on all ranks)");
            }
            std::this_thread::yield();
          }
        }
        if (slot.bytes[p] != static_cast<uint64_t>(my_bytes)) {
          throw std::invalid_argument(
              "native_comm: mismatched collective buffer byte size across ranks (" +
              std::to_string(my_bytes) + " vs " + std::to_string(slot.bytes[p]) + ")");
        }
        if (slot.addr[p] == 0u) {
          throw std::invalid_argument("native_comm: peer passed a null device address");
        }
        out_peer_vas[p] = slot.addr[p];
      }
      return;
    }
    RegBufExchange mine{};
    mine.dev_addr = my_va;
    mine.bytes = static_cast<uint64_t>(my_bytes);
    std::array<RegBufExchange, kMaxWorldSize> all{};
    oob_allgather_impl(&mine, all.data(), sizeof(RegBufExchange));
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (all[p].bytes != static_cast<uint64_t>(my_bytes)) {
        throw std::invalid_argument(
            "native_comm: mismatched collective buffer byte size across ranks (" +
            std::to_string(my_bytes) + " vs " + std::to_string(all[p].bytes) + ")");
      }
      if (all[p].dev_addr == 0u) {
        throw std::invalid_argument("native_comm: peer passed a null device address");
      }
      out_peer_vas[p] = all[p].dev_addr;
    }
  }

  // Returns true on a registered-buffer hit (no OOB/SHM exchange), false after
  // falling back to the dynamic peer recv VA exchange.
  bool resolve_peer_recv_vas(uint64_t recv_addr, size_t recv_bytes,
                             uint64_t* out_peer_vas) const {
    using Lookup = comm_detail::RegisteredBufferTable::LookupStatus;
    const Lookup st =
        reg_table.try_resolve_all_peer_vas(recv_addr, recv_bytes, world_size, out_peer_vas);
    if (st == Lookup::Hit) {
      ++stats.va_reg_cache_hits;
      return true;
    }
    if (st == Lookup::OutOfBoundsOverflow) {
      throw std::invalid_argument(
          "native_comm: recv address range overflows a registered collective buffer");
    }
    ++stats.va_oob_fallback_calls;
    exchange_peer_recv_vas(recv_addr, recv_bytes, out_peer_vas);
    return false;
  }

  void clear_local_async_tail() const noexcept {
    pending_async_tail = 0u;
    async_tail_owner = AsyncTailOwner::None;
    last_async_recv_lo = 0u;
    last_async_recv_bytes = 0u;
    last_async_hole_lo = 0u;
    last_async_hole_bytes = 0u;
  }

  bool async_tail_raw_hazard(uint64_t read_lo, size_t read_bytes) const noexcept {
    if (pending_async_tail == 0u || last_async_recv_bytes == 0u || read_bytes == 0u) return false;
    if (!intervals_overlap_u64(read_lo, read_bytes, last_async_recv_lo, last_async_recv_bytes)) {
      return false;
    }
    // If read range lies completely inside the untouched self-shard hole of an in-place AG,
    // the previous async drain never wrote to [read_lo, read_lo + read_bytes) -> zero RAW hazard!
    if (last_async_hole_bytes > 0u && read_lo >= last_async_hole_lo &&
        (read_lo - last_async_hole_lo) + read_bytes <= last_async_hole_bytes) {
      return false;
    }
    return true;
  }

  void reset_stage_rtr_streaks() const noexcept { ar_pp_streak = 0u; }

  // Arms SM1 edma_mon (1 LBW write after 1st config) to watch `edma_step_sob >= sig_target`
  // and directly increment SM3 `comm_long_so` (+1) without stalling `scaleup_send`.
  void emit_arm_edma_step_to_long_so(uint16_t sig_target) const {
    const uint64_t sm = edma_mon.sm_base;
    const uint32_t m = edma_mon.mon_idx;
    if (!edma_lso_mon_configured) {
      const uint64_t lso = long_so_addr();
      comm.lbw(comm_detail::sm_mon_cfg(sm, m),
               comm_detail::encode_mon_config(edma_step_sob.so_idx, /*wr_num_m1=*/0u,
                                              /*is_long=*/false));
      comm.lbw(comm_detail::sm_mon_addrh(sm, m), static_cast<uint32_t>(lso >> 32));
      comm.lbw(comm_detail::sm_mon_addrl(sm, m), static_cast<uint32_t>(lso & 0xFFFFFFFFULL));
      comm.lbw(comm_detail::sm_mon_data(sm, m),
               comm_detail::encode_sob_add(static_cast<int16_t>(1), /*is_long=*/true));
      edma_lso_mon_configured = true;
    }
    comm.lbw(comm_detail::sm_mon_arm(sm, m),
             comm_detail::encode_mon_arm_ge(edma_step_sob.so_idx, sig_target));
    inline_edma_pending_sigs = sig_target;
  }

  void drain_inline_edma_step() const {
    if (inline_edma_pending_sigs == 0u) return;
    emit_wait_gp_sob(comm, edma_step_sob, gp_mon, inline_edma_pending_sigs, fence_dep,
                     /*auto_dec=*/true);
    inline_edma_pending_sigs = 0u;
  }

  void flush_async_tail() const {
    if (inline_edma_pending_sigs > 0u) {
      drain_inline_edma_step();
      clear_local_async_tail();
      return;
    }
    if (pending_async_tail == 0u) return;
    const LongSoRef self{comm_detail::kDcoreSmBases[3], 3u, comm_long_so_idx, long_so_target};
    emit_wait_long_so(comm, self, long_mon_comm, fence_dep);
    clear_local_async_tail();
    ++stats.pdma_inbox_flushes;
  }

  uint64_t peer_red_stage_bank_base(uint32_t peer, uint32_t bank) const noexcept {
    return peers[peer].red_stage_va +
           static_cast<uint64_t>(bank * world_size) * red_stage_chunk_bytes;
  }

  uint64_t local_red_stage_bank_base(uint32_t bank) const noexcept {
    return red_stage_buf.address() +
           static_cast<uint64_t>(bank * world_size) * red_stage_chunk_bytes;
  }

  // ---- D2D self-copy: 3x network_edma_0 (with automatic PDMA_0 fallback) --
  void emit_d2d_batch_on_comm(const D2dCopySpec* ops, size_t n_ops, bool signal_sob,
                              uint64_t custom_pay_addr = 0u, uint32_t custom_pay_data = 0u) const {
    if (n_ops == 0u) return;
    struct __attribute__((aligned(4), packed)) D2dCmd {
      sched_arc_cmd_pdma_batch_transfer_t hdr;
      sched_arc_pdma_commands_params_t params[kD2dBatchMax];
    };
    constexpr size_t kMaxXfer = 4u * 1024u * 1024u;
    struct Seg { uint64_t src; uint64_t dst; uint32_t bytes; };
    std::vector<Seg> segs;
    segs.reserve(n_ops * 2u);
    for (size_t oi = 0u; oi < n_ops; ++oi) {
      if (!ops[oi].valid()) continue;
      if (ops[oi].bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::invalid_argument("native_comm: D2D self-copy exceeds 32-bit PDMA transfer size");
      }
      size_t done = 0u;
      while (done < ops[oi].bytes) {
        const size_t chunk = std::min(kMaxXfer, ops[oi].bytes - done);
        segs.push_back(Seg{ops[oi].src + done, ops[oi].dst + done, static_cast<uint32_t>(chunk)});
        done += chunk;
      }
    }
    if (segs.empty()) return;
    const bool has_custom = (custom_pay_addr != 0u);
    for (size_t pos = 0u; pos < segs.size(); pos += kD2dBatchMax) {
      const size_t n = std::min(static_cast<size_t>(kD2dBatchMax), segs.size() - pos);
      const bool is_last = (pos + n == segs.size());
      const bool emit_pay = is_last && (signal_sob || has_custom);
      D2dCmd cmd{};
      cmd.hdr.opcode = SCHED_SCALEOUT_SEND_ARC_CMD_PDMA_BATCH_TRANSFER;
      cmd.hdr.engine_group_type = SCAL_PDMA_NETWORK_SCALE_OUT_SEND_GROUP;
      cmd.hdr.watch_dog_sig_value = 0u;
      cmd.hdr.signal_to_cg = 0u;
      cmd.hdr.workload_type = ENG_PDMA_ARC_CMD_RX_NETWORK_MEMOPS;
      cmd.hdr.stream_ctxt_id = static_cast<uint32_t>(PDMA_DIR_DEV2DEV) & 0x3u;
      cmd.hdr.api_id = 0u;
      cmd.hdr.has_payload = emit_pay ? 1u : 0u;
      cmd.hdr.batch_count = static_cast<uint32_t>(n);
      cmd.hdr.memset = 0u;
      if (emit_pay) {
        if (has_custom) {
          cmd.hdr.pay_data = custom_pay_data;
          cmd.hdr.pay_addr = comm_detail::to_lbu_addr(custom_pay_addr);
        } else {
          cmd.hdr.pay_data = comm_detail::encode_sob_add(static_cast<int16_t>(1), false);
          cmd.hdr.pay_addr = comm_detail::to_lbu_addr(d2d_sob.mmio_addr());
        }
      }
      for (size_t i = 0u; i < n; ++i) {
        cmd.params[i].transfer_size = segs[pos + i].bytes;
        cmd.params[i].src_addr = segs[pos + i].src;
        cmd.params[i].dst_addr = segs[pos + i].dst;
      }
      comm.push_cmd(&cmd, static_cast<uint32_t>(16u + 20u * n));
    }
  }

  void emit_edma_lin_op(uint64_t src, uint64_t dst, uint32_t input_bytes,
                        uint32_t in_ds, uint32_t out_ds, uint32_t dtype,
                        uint32_t red_ind, uint32_t red_op,
                        uint64_t signal_sob_mmio) const {
    const size_t dst_span =
        (in_ds == NIC_EDMA_16BITS && out_ds == NIC_EDMA_32BITS)
            ? static_cast<size_t>(input_bytes) * 2u
            : ((in_ds == NIC_EDMA_32BITS && out_ds == NIC_EDMA_16BITS)
                   ? static_cast<size_t>(input_bytes) / 2u
                   : static_cast<size_t>(input_bytes));
    if (!comm_detail::can_edma_access_va_span(src, dst, std::max<size_t>(input_bytes, dst_span))) {
      throw std::invalid_argument(
          "native_comm: EDMA LIN_OPS_V3 requires HBM device VAs (< 0xFFF0000000000000) "
          "with matching upper 8 bits [63:56]");
    }
    struct __attribute__((aligned(4), packed)) EdmaLinCmd {
      sched_arc_cmd_nic_edma_ops_t hdr;
      arc_cmd_nic_edma_lin_ops_v3_t op;
    };
    static_assert(sizeof(sched_arc_cmd_nic_edma_ops_t) == 4u,
                  "sched_arc_cmd_nic_edma_ops_t must be 4 bytes");
    static_assert(sizeof(arc_cmd_nic_edma_lin_ops_v3_t) == 28u,
                  "arc_cmd_nic_edma_lin_ops_v3_t must be 28 bytes");
    EdmaLinCmd cmd{};
    cmd.hdr.opcode = comm_on_scaleup
                         ? static_cast<uint32_t>(SCHED_SCALEUP_SEND_ARC_CMD_NIC_EDMA_OPS)
                         : static_cast<uint32_t>(SCHED_GC_REDUCTION_ARC_CMD_NIC_EDMA_OPS);
    cmd.hdr.engine_group_type =
        comm_on_scaleup ? static_cast<uint32_t>(SCAL_EDMA_NETWORK_SCALE_UP_SEND_GROUP0)
                        : static_cast<uint32_t>(SCAL_EDMA_NETWORK_GC_REDUCTION_GROUP0);
    cmd.hdr.cmd_size = static_cast<uint32_t>(sizeof(EdmaLinCmd));
    cmd.op.opcode = NIC_EDMA_CMD_LIN_OPS_V3;
    cmd.op.sob_address = comm_detail::to_lbu_addr(signal_sob_mmio) & 0x7FFFFFFu;
    cmd.op.input_datasize = in_ds;
    cmd.op.output_datasize = out_ds;
    cmd.op.dtype = dtype;
    cmd.op.transfer_size = input_bytes;
    cmd.op.dst_addr_lo = static_cast<uint32_t>(dst & 0xFFFFFFFFULL);
    cmd.op.dst_addr_hi = static_cast<uint32_t>(dst >> 32);
    cmd.op.src_addr_lo = static_cast<uint32_t>(src & 0xFFFFFFFFULL);
    cmd.op.src_addr_hi = static_cast<uint32_t>((src >> 32) & 0xFFFFFFu);
    cmd.op.reduction_ind = red_ind;
    cmd.op.reduction_op = red_op;
    ArcCcb& s = comm_on_scaleup ? comm : edma;
    s.push_cmd(&cmd, static_cast<uint32_t>(sizeof(EdmaLinCmd)));
  }

  void emit_edma_lin_copy(uint64_t src, uint64_t dst, uint32_t bytes,
                          uint64_t signal_sob_mmio = 0u) const {
    const uint64_t sig = (signal_sob_mmio != 0u) ? signal_sob_mmio : edma_done_sob.mmio_addr();
    emit_edma_lin_op(src, dst, bytes, NIC_EDMA_8BITS, NIC_EDMA_8BITS, NIC_EDMA_UNSIGNED,
                     0u, 0u, sig);
  }

  // Single-command 3-EDMA canonical-order FP32 SIBO reduction directly on `scaleup_send`:
  // computes dst = (((src_row0 + sibo[sibo_index + 1]) + ...) + sibo[sibo_index + W - 1])
  // bit-exactly (0-ULP vs left-fold FP32 across all ranks) and signals `edma_done_sob`.
  void emit_edma_sibo_fp32(uint32_t pool_id, uint32_t sibo_index, uint64_t src_row0_va,
                           uint64_t dst_va, uint32_t bytes) const {
    if (!comm_detail::can_edma_access_va_span(src_row0_va, dst_va, bytes)) {
      throw std::invalid_argument(
          "native_comm: EDMA SIBO_OPS_V3 requires HBM device VAs (< 0xFFF0000000000000) "
          "with matching upper 8 bits [63:56]");
    }
    struct __attribute__((aligned(4), packed)) EdmaSiboCmd {
      sched_arc_cmd_nic_edma_ops_t hdr;
      arc_cmd_nic_edma_sibo_ops_v3_t op;
    };
    static_assert(sizeof(arc_cmd_nic_edma_sibo_ops_v3_t) == 28u,
                  "arc_cmd_nic_edma_sibo_ops_v3_t must be 28 bytes");
    EdmaSiboCmd cmd{};
    cmd.hdr.opcode = SCHED_SCALEUP_SEND_ARC_CMD_NIC_EDMA_OPS;
    cmd.hdr.engine_group_type = SCAL_EDMA_NETWORK_SCALE_UP_SEND_GROUP0;
    cmd.hdr.cmd_size = static_cast<uint32_t>(sizeof(EdmaSiboCmd));
    cmd.op.opcode = NIC_EDMA_CMD_SIBO_OPS_V3;
    cmd.op.sob_base = 0u;
    cmd.op.sob_index = sibo_done_sob_rel_idx;
    cmd.op.signal_second = 0u;
    cmd.op.pool_id = pool_id & 1u;
    cmd.op.sibo_index = sibo_index;
    cmd.op.rank_offset_in_sibo = 1u;
    cmd.op.rank_count = world_size - 1u;
    cmd.op.local_datasize = NIC_EDMA_32BITS;
    cmd.op.sibo_datasize = NIC_EDMA_32BITS;
    cmd.op.output_datasize = NIC_EDMA_32BITS;
    cmd.op.transfer_size = bytes;
    cmd.op.dst_addr_lo = static_cast<uint32_t>(dst_va & 0xFFFFFFFFULL);
    cmd.op.dst_addr_hi = static_cast<uint32_t>(dst_va >> 32);
    cmd.op.src_addr_lo = static_cast<uint32_t>(src_row0_va & 0xFFFFFFFFULL);
    cmd.op.src_addr_hi = static_cast<uint32_t>((src_row0_va >> 32) & 0xFFFFFFu);
    cmd.op.reduction_ind = 1u;
    cmd.op.wide_accumulation = 0u;
    cmd.op.reduction_op = 0u;  // ADD
    cmd.op.dtype = NIC_EDMA_FP;
    comm.push_cmd(&cmd, static_cast<uint32_t>(sizeof(EdmaSiboCmd)));
  }

  // Deterministic canonical-order (rank 0..W-1) FP32-accumulated EDMA reduction for both
  // BF16 and FP32, driven directly on `scaleup_send` (zero cross-ARC hop) or legacy `edma`.
  void emit_edma_reduce_launch(uint64_t local_src, uint64_t dst,
                               size_t slice_bytes, hcclDataType_t dtype,
                               uint64_t peer_stage_base, size_t peer_stage_stride,
                               bool signal_comm_long_so, bool pre_zeroed = false,
                               bool final_to_step_sob = false) const {
    if (slice_bytes == 0u) return;
    if (!edma_ready || !edma_done_sob.valid() || !edma_step_sob.valid() ||
        (!comm_on_scaleup && (edma.stream == nullptr || !edma_go_sob.valid() || !edma_mon.valid()))) {
      throw std::runtime_error(
          "native_comm: EDMA reduction unavailable on network_edma_0 for hcclSum");
    }
    const bool is_bf16 = (dtype == hcclBfloat16);
    const size_t align = is_bf16 ? 2u : 4u;
    if (slice_bytes > red_stage_chunk_bytes || (slice_bytes % align) != 0u) {
      throw std::invalid_argument(
          std::string("native_comm: invalid ") + (is_bf16 ? "BF16" : "FP32") +
          " EDMA reduction slice size (" + std::to_string(slice_bytes) + ")");
    }
    const uint16_t sigs = static_cast<uint16_t>(edma_signals_per_cmd);
    const uint64_t acc_va = red_fp32_buf.address();
    const uint64_t step_mmio = edma_step_sob.mmio_addr();
    const uint64_t final_sig_mmio =
        (signal_comm_long_so || final_to_step_sob) ? step_mmio : edma_done_sob.mmio_addr();
    ArcCcb& es = comm_on_scaleup ? comm : edma;
    const MonRef& emon = comm_on_scaleup ? gp_mon : edma_mon;
    const uint32_t efence = comm_on_scaleup ? fence_dep : edma_fence;
    auto rank_src_va = [&](uint32_t r) noexcept -> uint64_t {
      if (r == rank) return local_src;
      return peer_stage_base +
             static_cast<uint64_t>(comm_detail::peer_slot_for(rank, r)) * peer_stage_stride;
    };

    if (!comm_on_scaleup) {
      emit_wait_gp_sob(es, edma_go_sob, emon, /*target=*/1u, efence, /*auto_dec=*/true);
    }
    if (is_bf16) {
      const uint32_t bf16_bytes = static_cast<uint32_t>(slice_bytes);
      const uint32_t fp32_bytes = bf16_bytes * 2u;
      if (!pre_zeroed) {
        emit_edma_lin_copy(red_zero_buf.address(), acc_va, fp32_bytes, step_mmio);
      }
      for (uint32_t r = 0u; r < world_size; ++r) {
        emit_wait_gp_sob(es, edma_step_sob, emon, sigs, efence, /*auto_dec=*/true);
        emit_edma_lin_op(rank_src_va(r), acc_va, bf16_bytes,
                         NIC_EDMA_16BITS, NIC_EDMA_32BITS, NIC_EDMA_BF,
                         /*red_ind=*/1u, /*red_op=*/0u, step_mmio);
      }
      emit_wait_gp_sob(es, edma_step_sob, emon, sigs, efence, /*auto_dec=*/true);
      emit_edma_lin_op(acc_va, dst, fp32_bytes,
                       NIC_EDMA_32BITS, NIC_EDMA_16BITS, NIC_EDMA_BF,
                       /*red_ind=*/0u, /*red_op=*/0u, final_sig_mmio);
    } else {
      const uint32_t fp32_bytes = static_cast<uint32_t>(slice_bytes);
      emit_edma_lin_copy(rank_src_va(0u), acc_va, fp32_bytes, step_mmio);
      for (uint32_t r = 1u; r < world_size; ++r) {
        emit_wait_gp_sob(es, edma_step_sob, emon, sigs, efence, /*auto_dec=*/true);
        emit_edma_lin_op(rank_src_va(r), acc_va, fp32_bytes,
                         NIC_EDMA_32BITS, NIC_EDMA_32BITS, NIC_EDMA_FP,
                         /*red_ind=*/1u, /*red_op=*/0u, step_mmio);
      }
      emit_wait_gp_sob(es, edma_step_sob, emon, sigs, efence, /*auto_dec=*/true);
      emit_edma_lin_copy(acc_va, dst, fp32_bytes, final_sig_mmio);
    }
    if (signal_comm_long_so) {
      emit_wait_gp_sob(es, edma_step_sob, emon, sigs, efence, /*auto_dec=*/true);
      es.lbw(long_so_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), true));
    }
    if (!comm_on_scaleup) {
      edma.submit();
      comm.lbw(edma_go_sob.mmio_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), false));
    }
  }

  void emit_wait_edma_done_on_comm() const {
    emit_wait_gp_sob(comm, edma_done_sob, gp_mon,
                     static_cast<uint16_t>(edma_signals_per_cmd), fence_dep,
                     /*auto_dec=*/true);
  }

  void emit_edma_reduce_on_comm(uint64_t local_src, uint64_t dst,
                                size_t slice_bytes, hcclDataType_t dtype,
                                uint32_t bank = 0u) const {
    emit_edma_reduce_launch(local_src, dst, slice_bytes, dtype,
                            local_red_stage_bank_base(bank), red_stage_chunk_bytes,
                            /*signal_comm_long_so=*/false);
    emit_wait_edma_done_on_comm();
  }

  bool can_use_edma_self_copy(const D2dCopySpec& cp) const noexcept {
    if (!edma_ready || !edma_done_sob.valid() || !cp.valid()) return false;
    if (cp.bytes > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) return false;
    if (!comm_detail::can_edma_access_va_span(cp.src, cp.dst, cp.bytes)) return false;
    if (comm_on_scaleup) return true;
    return use_edma_self_copy && edma.stream != nullptr && cp.bytes > kSmallArMaxBytes;
  }

  // Pre-flight fail-closed EDMA VA validator run BEFORE any slot/seq/QP mutation
  // so invalid VAs (e.g. Host PMMU >= 0xFFF0... or [63:56] mismatch) never poison sq_pi.
  void precheck_edma_va_pair(const char* op_name, uint64_t src, uint64_t dst,
                             size_t bytes) const {
    if (bytes == 0u) return;
    if (!comm_detail::can_edma_access_va_span(src, dst, bytes)) {
      throw std::invalid_argument(
          std::string(op_name) +
          ": EDMA requires HBM device VAs (< 0xFFF0000000000000) with matching upper 8 bits [63:56]");
    }
  }

  void emit_d2d_copy_on_comm(const D2dCopySpec& cp) const {
    if (!cp.valid()) return;
    if (can_use_edma_self_copy(cp)) {
      if (comm_on_scaleup) {
        emit_edma_lin_copy(cp.src, cp.dst, static_cast<uint32_t>(cp.bytes),
                           edma_done_sob.mmio_addr());
      } else {
        emit_wait_gp_sob(edma, edma_go_sob, edma_mon, /*target=*/1u, edma_fence, /*auto_dec=*/true);
        emit_edma_lin_copy(cp.src, cp.dst, static_cast<uint32_t>(cp.bytes));
        edma.submit();
        comm.lbw(edma_go_sob.mmio_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), false));
      }
      last_d2d_used_edma = true;
      return;
    }
    if (comm_on_scaleup) {
      throw std::runtime_error("native_comm: D2D self-copy unsupported on scaleup_send without EDMA");
    }
    last_d2d_used_edma = false;
    emit_d2d_batch_on_comm(&cp, 1u, /*signal_sob=*/true);
  }

  void emit_drain_d2d_on_comm() const {
    if (last_d2d_used_edma) {
      emit_wait_gp_sob(comm, edma_done_sob, gp_mon,
                       static_cast<uint16_t>(edma_signals_per_cmd), fence_dep,
                       /*auto_dec=*/true);
      last_d2d_used_edma = false;
    } else {
      emit_wait_gp_sob(comm, d2d_sob, gp_mon, /*target=*/1u, fence_dep, /*auto_dec=*/true);
    }
  }

  // ---- collective engines -------------------------------------------------
  void validate_peer_wqe_budget(const char* op_name, bool is_two_phase,
                                const size_t chunk_len[8]) const {
    int nlinks[kMaxWorldSize]{};
    uint32_t wq[kMaxWorldSize]{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      nlinks[p] = peers[p].num_links;
      uint32_t min_wq = kQpWqSize;
      for (int l = 0; l < peers[p].num_links; ++l) {
        const size_t li = static_cast<size_t>(l);
        if (peers[p].links[li].wq_size > 0u) {
          min_wq = std::min(min_wq, peers[p].links[li].wq_size);
        }
        if (use_dual_qp && peers[p].links_b[li].wq_size > 0u) {
          min_wq = std::min(min_wq, peers[p].links_b[li].wq_size);
        }
      }
      wq[p] = min_wq;
    }
    comm_detail::validate_static_collective_wqe_budget(op_name, is_two_phase, rank, world_size,
                                                       chunk_len, nlinks, wq,
                                                       comm_detail::kSuMaxWqeBytes, use_dual_qp);
  }

  void validate_broadcast_wqe_budget(uint32_t root, size_t bytes) const {
    int nlinks[kMaxWorldSize]{};
    uint32_t wq[kMaxWorldSize]{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      nlinks[p] = peers[p].num_links;
      uint32_t min_wq = kQpWqSize;
      for (int l = 0; l < peers[p].num_links; ++l) {
        const size_t li = static_cast<size_t>(l);
        if (peers[p].links[li].wq_size > 0u) {
          min_wq = std::min(min_wq, peers[p].links[li].wq_size);
        }
        if (use_dual_qp && peers[p].links_b[li].wq_size > 0u) {
          min_wq = std::min(min_wq, peers[p].links_b[li].wq_size);
        }
      }
      wq[p] = min_wq;
    }
    comm_detail::validate_static_broadcast_wqe_budget(rank, world_size, root, bytes, nlinks, wq,
                                                      comm_detail::kSuMaxWqeBytes, use_dual_qp);
  }

  // Emits Phase 0 RTR + Phase 1 (+ optional Phase 2) into the comm stream with ONE submit.
  // Uses cyclic RMW stagger, stripe-major interleaving, and tail-WQE single-SOB completion.
  void enqueue_phases(const char* op_name, const std::vector<PeerXfer>& p1, uint32_t p1_rx_sobs,
                      const std::vector<PeerXfer>& p2, uint32_t p2_rx_sobs,
                      const D2dCopySpec& self_copy, bool d2d_wait_before_rdma,
                      bool skip_rtr = false) const {
    std::array<std::array<uint32_t, 6>, kMaxWorldSize> need{};
    if (!skip_rtr) {
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p != rank) need[p][0] += 1u;  // Phase 0 RTR
      }
    }
    uint32_t p1_tx_sobs_est = 0u;
    for (const auto& xf : p1) {
      add_xfer_wqe_need(xf.peer, xf.bytes, need, &p1_tx_sobs_est);
    }
    uint32_t p2_tx_sobs_est = 0u;
    for (const auto& xf : p2) {
      add_xfer_wqe_need(xf.peer, xf.bytes, need, &p2_tx_sobs_est);
    }

    const uint32_t exp_rtr = world_size - 1u;
    const uint32_t exp_p1 = p1_rx_sobs + p1_tx_sobs_est;
    const uint32_t exp_p2 = p2_rx_sobs + p2_tx_sobs_est;
    if (exp_p1 == 0u || exp_p1 > 0x7FFFu || exp_p2 > 0x7FFFu) {
      throw std::invalid_argument(std::string(op_name) +
                                  ": message exceeds the 15-bit GP SOB WQE count");
    }
    if (self_copy.valid() && comm_on_scaleup && !can_use_edma_self_copy(self_copy)) {
      throw std::invalid_argument(
          std::string(op_name) +
          ": D2D self-copy on scaleup_send requires EDMA-accessible HBM VAs (< 0xFFF0000000000000, matching [63:56])");
    }

    ensure_capacity(need);
    const uint32_t round_pi_start = comm.pi;
    const size_t slot = next_slot();
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;

    const SobRef loc_rtr = slot_sob(slot, 0u);
    const SobRef loc_p1 = slot_sob(slot, 1u);
    const SobRef loc_p2 = slot_sob(slot, 2u);

    dbs_p0.clear();
    dbs_p1.clear();
    dbs_p2.clear();

    // Phase 0: 16B RTR to every peer in cyclic order -> peer rtr_sob[slot] += 1.
    if (!skip_rtr) {
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        write_wqe(peers[p].ctrl_link, rtr_dummy_buf.address(), peers[p].rtr_dummy_va, kRtrMsgBytes,
                  peers[p].rtr_sob_addr[slot], /*red_cfg=*/0u, /*local_ack_sob=*/0u, dbs_p0);
      }
    }
    uint32_t p1_tx_sobs = 0u;
    emit_xfers_wqes(p1, &PeerConn::p1_sob_addr, slot, loc_p1.mmio_addr(), dbs_p1, p1_tx_sobs);
    uint32_t p2_tx_sobs = 0u;
    emit_xfers_wqes(p2, &PeerConn::p2_sob_addr, slot, loc_p2.mmio_addr(), dbs_p2, p2_tx_sobs);
    host_wqe_sfence();

    merge_and_clear_last_tpc();
    emit_frontier(comm, long_mon_comm, fence_dep);
    consume_pending_waits();
    flush_async_tail();
    reset_stage_rtr_streaks();
    if (!skip_rtr) {
      inbox_rounds_since_rtr = 0u;
    } else {
      ++inbox_rounds_since_rtr;
    }
    if (self_copy.valid()) {
      emit_d2d_copy_on_comm(self_copy);
      if (d2d_wait_before_rdma) emit_drain_d2d_on_comm();
    }

    if (!skip_rtr) {
      ring_dbs(comm, dbs_p0);
      emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(exp_rtr), fence_rtr,
                       /*auto_dec=*/true);
    }
    ring_dbs(comm, dbs_p1);
    emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
                     /*auto_dec=*/true);
    if (exp_p2 > 0u) {
      ring_dbs(comm, dbs_p2);
      emit_wait_gp_sob(comm, loc_p2, gp_mon, static_cast<uint16_t>(exp_p2), fence_p2,
                       /*auto_dec=*/true);
    }
    if (self_copy.valid() && !d2d_wait_before_rdma) emit_drain_d2d_on_comm();

    bump_comm_long_so();
    comm.submit();
    record_round(long_so_target, round_pi_start, need);
  }

  // P1: 1-RTT Zero-RTR Direct-Inbox small AllGather (<= 128 KiB/rank).
  // Completely race-free on same-buffer back-to-back or 40L async pipelines
  // because peers write only into our disjoint 8-slot inbox ring and we drain
  // into recv_addr locally directly via 3-engine network_edma_0 on `scaleup_send`
  // (zero cross-ARC hop, zero pdma_inbox_flushes!).
  void all_gather_small_inbox(uint64_t send_addr, uint64_t recv_addr, size_t chunk_bytes,
                              bool need_d2d) const {
    const size_t total_bytes = chunk_bytes * world_size;
    const bool edma_recv_ok =
        comm_detail::can_edma_access_va_span(inbox_buf.address(), recv_addr, total_bytes) &&
        (!need_d2d ||
         comm_detail::can_edma_access_va_span(
             send_addr, recv_addr + static_cast<uint64_t>(rank) * chunk_bytes, chunk_bytes));
    const bool inline_edma = comm_on_scaleup && edma_ready && edma_mon.valid();
    if (inline_edma && !edma_recv_ok) {
      throw std::invalid_argument(
          "native_comm::all_gather: scaleup_send inline EDMA drain requires HBM device VAs "
          "(< 0xFFF0000000000000) with matching upper 8 bits [63:56]");
    }
    const bool use_edma_drain =
        !inline_edma && edma_ready && edma_recv_ok &&
        (chunk_bytes * static_cast<size_t>(world_size - 1u) >= 32768u);
    const AsyncTailOwner want_owner =
        (inline_edma || use_edma_drain) ? AsyncTailOwner::Edma : AsyncTailOwner::Pdma;
    // Lockstep across all ranks (depends ONLY on collective call sequence, never local sync).
    const bool need_rtr = (inbox_rounds_since_rtr >= kInboxRtrInterval);

    std::array<std::array<uint32_t, 6>, kMaxWorldSize> need{};
    uint32_t tx_sobs = 0u, rx_sobs = 0u;
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      if (need_rtr) need[p][0] += 1u;
      size_t o[3]{}, l[3]{};
      const int nl = comm_detail::stripe_bytes(chunk_bytes, peers[p].num_links, o, l);
      for (int li = 0; li < nl; ++li) {
        need[p][static_cast<size_t>(li)] += 1u;
        ++tx_sobs;
        ++rx_sobs;
      }
    }
    ensure_capacity(need);
    const size_t slot = next_slot();
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;
    ag_epoch.note_other_alltoall(seq);
    reset_stage_rtr_streaks();
    const uint32_t round_pi_start = comm.pi;
    const uint32_t round_edma_pi_start = edma.pi;
    const SobRef loc_rtr = slot_sob(slot, 0u);
    const SobRef loc_p1 = slot_sob(slot, 1u);

    dbs_p0.clear();
    dbs_p1.clear();
    if (need_rtr) {
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        write_wqe(peers[p].ctrl_link, rtr_dummy_buf.address(), peers[p].rtr_dummy_va, kRtrMsgBytes,
                  peers[p].rtr_sob_addr[slot], 0u, 0u, dbs_p0);
      }
    }
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      const uint32_t dst_row =
          static_cast<uint32_t>(slot * world_size) + comm_detail::peer_slot_for(p, rank);
      const uint64_t rva_base = peers[p].inbox_va + static_cast<uint64_t>(dst_row) * kInboxRowBytes;
      size_t o[3]{}, l[3]{};
      const int nl = comm_detail::stripe_bytes(chunk_bytes, peers[p].num_links, o, l);
      for (int li = 0; li < nl; ++li) {
        write_wqe(peers[p].links[static_cast<size_t>(li)], send_addr + o[li], rva_base + o[li],
                  static_cast<uint32_t>(l[li]), peers[p].p1_sob_addr[slot], 0u,
                  loc_p1.mmio_addr(), dbs_p1);
      }
    }
    host_wqe_sfence();

    if (need_rtr) {
      merge_and_clear_last_tpc();
    } else {
      merge_tpc_hazards(send_addr, chunk_bytes, recv_addr, total_bytes,
                        /*same_write_lane_so_idx=*/0u, slot, /*reuse_stage=*/false);
      tpc_tracker.mark_non_tpc_op();
    }
    emit_frontier(comm, long_mon_comm, fence_dep);
    consume_pending_waits();
    const bool raw_hazard = async_tail_raw_hazard(send_addr, chunk_bytes);
    if (need_rtr || raw_hazard ||
        (inline_edma && need_d2d && inline_edma_pending_sigs > 0u) ||
        (!inline_edma && pending_async_tail > 0u && async_tail_owner != want_owner)) {
      flush_async_tail();
    }
    const bool overlapped_self_d2d = need_d2d && inline_edma && (inline_edma_pending_sigs == 0u);
    if (overlapped_self_d2d) {
      // Overlap local self-copy on 3-engine network_edma_0 with RDMA P1!
      emit_edma_lin_copy(send_addr, recv_addr + static_cast<uint64_t>(rank) * chunk_bytes,
                         static_cast<uint32_t>(chunk_bytes), edma_step_sob.mmio_addr());
    } else if (need_d2d && !inline_edma && !use_edma_drain) {
      const D2dCopySpec self_op{send_addr, recv_addr + static_cast<uint64_t>(rank) * chunk_bytes,
                                chunk_bytes};
      emit_d2d_batch_on_comm(&self_op, 1u, /*signal_sob=*/false);
    }
    if (need_rtr) {
      ring_dbs(comm, dbs_p0);
      emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(world_size - 1u), fence_rtr,
                       /*auto_dec=*/true);
      inbox_rounds_since_rtr = 0u;
    }
    ring_dbs(comm, dbs_p1);
    emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(rx_sobs + tx_sobs), fence_p1,
                     /*auto_dec=*/true);

    if (inline_edma) {
      // Previous layer's async EDMA drain already finished in the shadow of P1(k);
      // auto-dec its SM1 SOB count in ~0 us BEFORE launching this layer's async EDMA drain!
      if (inline_edma_pending_sigs > 0u) {
        drain_inline_edma_step();
        clear_local_async_tail();
      }
      const uint64_t step_mmio = edma_step_sob.mmio_addr();
      const uint16_t sigs = static_cast<uint16_t>(edma_signals_per_cmd);
      uint32_t n_copies = overlapped_self_d2d ? 1u : 0u;
      if (need_d2d && !overlapped_self_d2d) {
        emit_edma_lin_copy(send_addr, recv_addr + static_cast<uint64_t>(rank) * chunk_bytes,
                           static_cast<uint32_t>(chunk_bytes), step_mmio);
        ++n_copies;
      }
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) continue;
        const uint32_t src_row =
            static_cast<uint32_t>(slot * world_size) + comm_detail::peer_slot_for(rank, p);
        emit_edma_lin_copy(inbox_buf.address() + static_cast<uint64_t>(src_row) * kInboxRowBytes,
                           recv_addr + static_cast<uint64_t>(p) * chunk_bytes,
                           static_cast<uint32_t>(chunk_bytes), step_mmio);
        ++n_copies;
      }
      // Hardware SM1 edma_mon increments SM3 comm_long_so (+1) directly on completion,
      // letting `scaleup_send` immediately pipeline P1(k+1) with EDMA(k) at 0 flush cost!
      emit_arm_edma_step_to_long_so(static_cast<uint16_t>(n_copies * sigs));
      ++long_so_target;
      async_tail_owner = AsyncTailOwner::Edma;
      ++pending_async_tail;
      ++inbox_rounds_since_rtr;
      last_async_recv_lo = recv_addr;
      last_async_recv_bytes = chunk_bytes * world_size;
      if (!need_d2d) {
        last_async_hole_lo = recv_addr + static_cast<uint64_t>(rank) * chunk_bytes;
        last_async_hole_bytes = chunk_bytes;
      } else {
        last_async_hole_lo = 0u;
        last_async_hole_bytes = 0u;
      }
      ++stats.ag_inbox_fast_calls;
      comm.submit();
      record_round(long_so_target, round_pi_start, need, round_edma_pi_start);
      return;
    }

    if (use_edma_drain) {
      const uint64_t step_mmio = edma_step_sob.mmio_addr();
      const uint16_t sigs = static_cast<uint16_t>(edma_signals_per_cmd);
      uint32_t n_copies = 0u;
      emit_wait_gp_sob(edma, edma_go_sob, edma_mon, /*target=*/1u, edma_fence, /*auto_dec=*/true);
      if (need_d2d) {
        emit_edma_lin_copy(send_addr, recv_addr + static_cast<uint64_t>(rank) * chunk_bytes,
                           static_cast<uint32_t>(chunk_bytes), step_mmio);
        ++n_copies;
      }
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) continue;
        const uint32_t src_row =
            static_cast<uint32_t>(slot * world_size) + comm_detail::peer_slot_for(rank, p);
        emit_edma_lin_copy(inbox_buf.address() + static_cast<uint64_t>(src_row) * kInboxRowBytes,
                           recv_addr + static_cast<uint64_t>(p) * chunk_bytes,
                           static_cast<uint32_t>(chunk_bytes), step_mmio);
        ++n_copies;
      }
      emit_wait_gp_sob(edma, edma_step_sob, edma_mon,
                       static_cast<uint16_t>(n_copies * sigs), edma_fence, /*auto_dec=*/true);
      edma.lbw(long_so_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), true));
      edma.submit();
      comm.lbw(edma_go_sob.mmio_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), false));
    } else {
      std::array<D2dCopySpec, kMaxWorldSize> peer_ops{};
      size_t n_peer_ops = 0u;
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) continue;
        const uint32_t src_row =
            static_cast<uint32_t>(slot * world_size) + comm_detail::peer_slot_for(rank, p);
        peer_ops[n_peer_ops++] =
            D2dCopySpec{inbox_buf.address() + static_cast<uint64_t>(src_row) * kInboxRowBytes,
                        recv_addr + static_cast<uint64_t>(p) * chunk_bytes, chunk_bytes};
      }
      emit_d2d_batch_on_comm(peer_ops.data(), n_peer_ops, /*signal_sob=*/false,
                             long_so_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), true));
    }
    ++long_so_target;
    async_tail_owner = want_owner;
    ++pending_async_tail;
    ++inbox_rounds_since_rtr;
    last_async_recv_lo = recv_addr;
    last_async_recv_bytes = chunk_bytes * world_size;
    if (!need_d2d) {
      last_async_hole_lo = recv_addr + static_cast<uint64_t>(rank) * chunk_bytes;
      last_async_hole_bytes = chunk_bytes;
    } else {
      last_async_hole_lo = 0u;
      last_async_hole_bytes = 0u;
    }
    ++stats.ag_inbox_fast_calls;
    comm.submit();
    record_round(long_so_target, round_pi_start, need, round_edma_pi_start);
  }

  // P1/P1b: 1-RTT Zero-RTR Direct-Inbox small ReduceScatter / AllReduce (<= 128 KiB, BF16 & FP32).
  //   - FP32 (>=256B, 128B-aligned): single-command 3-EDMA SIBO_OPS_V3 directly on `scaleup_send`
  //     (zero `compute` stream touch, zero cross-ARC hop, 0-ULP canonical ascending 0..W-1 order).
  //   - BF16 (or unaligned FP32): 24-TPC VRF FP32 reduction on dedicated `compute2` lane
  //     (zero `mme_attention0` blocking so `shared_dn || RS` overlaps 100%, 0-ULP canonical order).
  void reduce_or_allreduce_small_inbox(uint64_t send_addr, uint64_t recv_addr, size_t payload_bytes,
                                       hcclDataType_t dtype, bool is_all_reduce) const {
    const bool use_sibo = can_use_sibo_fp32(dtype, payload_bytes);
    const bool use_tpc = !use_sibo && can_use_tpc_reduce();
    const uint64_t local_src_chk =
        is_all_reduce ? send_addr : (send_addr + static_cast<uint64_t>(rank) * payload_bytes);
    if (use_sibo) {
      precheck_edma_va_pair("native_comm::small_inbox", local_src_chk, inbox_buf.address(),
                            payload_bytes);
      precheck_edma_va_pair("native_comm::small_inbox", inbox_buf.address(), recv_addr,
                            payload_bytes);
    } else if (!use_tpc) {
      precheck_edma_va_pair("native_comm::small_inbox", local_src_chk, red_fp32_buf.address(),
                            payload_bytes);
      precheck_edma_va_pair("native_comm::small_inbox", red_fp32_buf.address(), recv_addr,
                            payload_bytes);
    }
    const bool need_rtr = (inbox_rounds_since_rtr >= kInboxRtrInterval);

    std::array<std::array<uint32_t, 6>, kMaxWorldSize> need{};
    uint32_t tx_sobs = 0u, rx_sobs = 0u;
    const int max_l = (payload_bytes <= kSmallArSingleLinkBytes) ? 1 : 3;
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      if (need_rtr) need[p][0] += 1u;
      size_t o[3]{}, l[3]{};
      const int nl = comm_detail::stripe_bytes(payload_bytes, std::min(peers[p].num_links, max_l), o, l);
      for (int li = 0; li < nl; ++li) {
        need[p][static_cast<size_t>(li)] += 1u;
        ++tx_sobs;
        ++rx_sobs;
      }
    }
    ensure_capacity(need);
    const size_t slot = next_slot();
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;
    ag_epoch.note_other_alltoall(seq);
    reset_stage_rtr_streaks();
    const uint32_t round_pi_start = comm.pi;
    const uint32_t round_edma_pi_start = edma.pi;
    const SobRef loc_rtr = slot_sob(slot, 0u);
    const SobRef loc_p1 = slot_sob(slot, 1u);

    dbs_p0.clear();
    dbs_p1.clear();
    if (need_rtr) {
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        write_wqe(peers[p].ctrl_link, rtr_dummy_buf.address(), peers[p].rtr_dummy_va, kRtrMsgBytes,
                  peers[p].rtr_sob_addr[slot], 0u, 0u, dbs_p0);
      }
    }
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      const uint32_t dst_row =
          static_cast<uint32_t>(slot * world_size) +
          (use_sibo ? rank : comm_detail::peer_slot_for(p, rank));
      const uint64_t rva_base = peers[p].inbox_va + static_cast<uint64_t>(dst_row) * kInboxRowBytes;
      const uint64_t src_base = is_all_reduce
                                    ? send_addr
                                    : (send_addr + static_cast<uint64_t>(p) * payload_bytes);
      size_t o[3]{}, l[3]{};
      const int nl = comm_detail::stripe_bytes(payload_bytes, std::min(peers[p].num_links, max_l), o, l);
      for (int li = 0; li < nl; ++li) {
        write_wqe(peers[p].links[static_cast<size_t>(li)], src_base + o[li], rva_base + o[li],
                  static_cast<uint32_t>(l[li]), peers[p].p1_sob_addr[slot], 0u,
                  loc_p1.mmio_addr(), dbs_p1);
      }
    }
    host_wqe_sfence();

    const size_t send_span = is_all_reduce ? payload_bytes : (payload_bytes * world_size);
    if (need_rtr) {
      merge_and_clear_last_tpc();
    } else {
      const uint32_t same_lane =
          (use_tpc && attached_rt != nullptr) ? tpc_reduce_out_long_so(*attached_rt) : 0u;
      merge_tpc_hazards(send_addr, send_span, recv_addr, payload_bytes, same_lane, slot,
                        /*reuse_stage=*/false);
    }
    emit_frontier(comm, long_mon_comm, fence_dep);
    consume_pending_waits();
    const bool raw_hazard = async_tail_raw_hazard(send_addr, send_span);
    if (need_rtr || raw_hazard || inline_edma_pending_sigs > 0u ||
        (pending_async_tail > 0u &&
         (use_sibo || use_tpc || comm_on_scaleup || async_tail_owner != AsyncTailOwner::Edma))) {
      flush_async_tail();
    }
    if (need_rtr) {
      ring_dbs(comm, dbs_p0);
      emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(world_size - 1u), fence_rtr,
                       /*auto_dec=*/true);
      inbox_rounds_since_rtr = 0u;
    }
    const uint64_t local_src =
        is_all_reduce ? send_addr : (send_addr + static_cast<uint64_t>(rank) * payload_bytes);
    const uint32_t slot_base = static_cast<uint32_t>(slot * world_size);
    if (use_sibo) {
      // Stage local rank's data into inbox[slot_base + rank] in parallel with RDMA P1!
      const uint64_t my_row_va =
          inbox_buf.address() + static_cast<uint64_t>(slot_base + rank) * kInboxRowBytes;
      emit_edma_lin_copy(local_src, my_row_va, static_cast<uint32_t>(payload_bytes),
                         edma_step_sob.mmio_addr());
    }
    ring_dbs(comm, dbs_p1);
    emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(rx_sobs + tx_sobs), fence_p1,
                     /*auto_dec=*/true);

    if (use_sibo) {
      emit_wait_gp_sob(comm, edma_step_sob, gp_mon,
                       static_cast<uint16_t>(edma_signals_per_cmd), fence_dep, /*auto_dec=*/true);
      const uint64_t row0_va =
          inbox_buf.address() + static_cast<uint64_t>(slot_base) * kInboxRowBytes;
      emit_edma_sibo_fp32(/*pool_id=*/0u, slot_base, row0_va, recv_addr,
                          static_cast<uint32_t>(payload_bytes));
      emit_wait_edma_done_on_comm();
      bump_comm_long_so();
      tpc_tracker.mark_non_tpc_op();
      ++inbox_rounds_since_rtr;
      if (is_all_reduce) ++stats.ar_sibo_fp32_calls;
      else ++stats.rs_sibo_fp32_calls;
      comm.submit();
      record_round(long_so_target, round_pi_start, need, round_edma_pi_start);
      return;
    }

    if (use_tpc) {
      bump_comm_long_so();
      comm.submit();
      const uint64_t t_p1 = long_so_target;
      record_round(t_p1, round_pi_start, need, round_edma_pi_start);
      const uint64_t tpc_seq =
          launch_tpc_reduce(*attached_rt, t_p1, dtype == hcclBfloat16, /*is_inbox=*/true,
                            local_src, recv_addr, payload_bytes, slot_base);
      const LongSoRef tpc_ref{comm_detail::kDcoreSmBases[3], 3u,
                              tpc_reduce_out_long_so(*attached_rt), tpc_seq};
      tpc_tracker.record_inbox(slot, to_tpc_ref(tpc_ref), local_src, payload_bytes, recv_addr,
                               payload_bytes);
      ++inbox_rounds_since_rtr;
      if (is_all_reduce) ++stats.ar_inbox_tpc_fast_calls;
      else ++stats.rs_inbox_tpc_fast_calls;
      reap_completed_rounds();
      return;
    }

    const uint64_t slot_inbox_base =
        inbox_buf.address() + static_cast<uint64_t>(slot_base) * kInboxRowBytes;
    emit_edma_reduce_launch(local_src, recv_addr, payload_bytes, dtype,
                            slot_inbox_base, kInboxRowBytes, /*signal_comm_long_so=*/true);

    ++long_so_target;
    tpc_tracker.mark_non_tpc_op();
    if (!comm_on_scaleup) {
      async_tail_owner = AsyncTailOwner::Edma;
      ++pending_async_tail;
      last_async_recv_lo = recv_addr;
      last_async_recv_bytes = payload_bytes;
      last_async_hole_lo = 0u;
      last_async_hole_bytes = 0u;
    }
    ++inbox_rounds_since_rtr;
    if (is_all_reduce) ++stats.ar_inbox_edma_fast_calls;
    else ++stats.rs_inbox_edma_fast_calls;
    comm.submit();
    record_round(long_so_target, round_pi_start, need, round_edma_pi_start);
  }

  // Broadcast(root): non-root sends 16B RTR, root pushes its buffer straight into every peer.
  void enqueue_broadcast(uint64_t send_addr, uint64_t recv_addr, size_t bytes, uint32_t root,
                         const D2dCopySpec& self_copy) const {
    uint64_t peer_recv_vas[kMaxWorldSize]{};
    resolve_peer_recv_vas((recv_addr != 0u) ? recv_addr : send_addr, bytes, peer_recv_vas);
    const uint64_t src_base = (send_addr != 0u) ? send_addr : recv_addr;

    std::array<std::array<uint32_t, 6>, kMaxWorldSize> need{};
    uint32_t root_tx_sobs = 0u;
    uint32_t rx_sobs = 0u;
    if (rank == root) {
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        add_xfer_wqe_need(p, bytes, need, &root_tx_sobs);
      }
    } else {
      need[root][0] += 1u;  // 16B RTR -> root
      rx_sobs = comm_detail::count_striped_qps(bytes, peers[root].num_links, use_dual_qp,
                                               dual_qp_min_stripe());
    }
    const uint32_t exp_rtr = world_size - 1u;
    const uint32_t exp_p1 = (rank == root) ? root_tx_sobs : rx_sobs;
    if (exp_p1 == 0u || exp_p1 > 0x7FFFu) {
      throw std::invalid_argument("native_comm::broadcast: message exceeds the 15-bit GP SOB WQE count");
    }
    if (self_copy.valid() && comm_on_scaleup && !can_use_edma_self_copy(self_copy)) {
      throw std::invalid_argument(
          "native_comm::broadcast: D2D self-copy on scaleup_send requires EDMA-accessible HBM VAs "
          "(< 0xFFF0000000000000, matching [63:56])");
    }

    ensure_capacity(need);
    const uint32_t round_pi_start = comm.pi;
    const size_t slot = next_slot();
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;

    const SobRef loc_rtr = slot_sob(slot, 0u);
    const SobRef loc_p1 = slot_sob(slot, 1u);

    dbs_p0.clear();
    dbs_p1.clear();

    if (rank == root) {
      std::vector<PeerXfer> p1;
      p1.reserve(world_size - 1u);
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        p1.push_back(PeerXfer{p, src_base, peer_recv_vas[p], bytes, /*red_cfg=*/0u});
      }
      uint32_t actual_tx = 0u;
      emit_xfers_wqes(p1, &PeerConn::p1_sob_addr, slot, loc_p1.mmio_addr(), dbs_p1, actual_tx);
    } else {
      write_wqe(peers[root].ctrl_link, rtr_dummy_buf.address(), peers[root].rtr_dummy_va, kRtrMsgBytes,
                peers[root].rtr_sob_addr[slot], /*red_cfg=*/0u, /*local_ack_sob=*/0u, dbs_p0);
    }
    host_wqe_sfence();

    merge_and_clear_last_tpc();
    emit_frontier(comm, long_mon_comm, fence_dep);
    consume_pending_waits();
    flush_async_tail();
    reset_stage_rtr_streaks();
    inbox_rounds_since_rtr = 0u;
    ag_epoch.note_other_alltoall(seq);
    if (self_copy.valid()) emit_d2d_copy_on_comm(self_copy);
    if (rank == root) {
      emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(exp_rtr), fence_rtr,
                       /*auto_dec=*/true);
      ring_dbs(comm, dbs_p1);
      emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
                       /*auto_dec=*/true);
    } else {
      ring_dbs(comm, dbs_p0);
      emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
                       /*auto_dec=*/true);
    }
    // Root's local self-copy (when send != recv) overlaps the RDMA push and is
    // drained before the collective's Long SO completion signal.
    if (self_copy.valid()) emit_drain_d2d_on_comm();

    bump_comm_long_so();
    comm.submit();
    record_round(long_so_target, round_pi_start, need);
  }

  size_t check_reduce_args(const char* op_name, hcclDataType_t dtype, hcclRedOp_t op) const {
    if (op != hcclSum) {
      throw std::invalid_argument(std::string(op_name) + ": native backend supports hcclSum only");
    }
    if (dtype == hcclBfloat16) {
      return 2u;
    }
    if (dtype == hcclFloat32) {
      if (!enable_fp32_hw_rmw) {
        throw std::invalid_argument(
            std::string(op_name) +
            ": hcclFloat32 reduction is disabled (enable_fp32_hw_rmw=false)");
      }
      return 4u;
    }
    throw std::invalid_argument(std::string(op_name) +
                                ": native backend supports hcclBfloat16/hcclFloat32 only");
  }

  // ---- collectives --------------------------------------------------------
  void all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count,
                  hcclDataType_t dtype, bool allow_rtr_elision = false) const {
    const size_t eb = dtype_bytes_checked(dtype, "native_comm::all_gather");
    if (send_count == 0u) return;
    const size_t chunk_bytes = checked_mul(send_count, eb, "native_comm::all_gather");
    const size_t total_bytes =
        checked_mul(chunk_bytes, world_size, "native_comm::all_gather");
    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument("native_comm::all_gather: null device address");
    }
    // Fast 1-RTT Zero-RTR Direct-Inbox path for <= 128 KiB/rank AllGather
    // (always WAR-safe because peers write only into our comm-owned 8-slot inbox_buf).
    const uint64_t self_dst = recv_addr + static_cast<uint64_t>(rank) * chunk_bytes;
    const bool inplace = (send_addr == self_dst);
    if (!inplace && intervals_overlap_u64(send_addr, chunk_bytes, recv_addr, total_bytes)) {
      throw std::invalid_argument(
          "native_comm::all_gather: send and recv must use the canonical in-place layout or be "
          "completely disjoint");
    }
    if (chunk_bytes <= kInboxRowBytes) {
      all_gather_small_inbox(send_addr, recv_addr, chunk_bytes, !inplace);
      return;
    }

    uint64_t peer_vas[kMaxWorldSize]{};
    (void)resolve_peer_recv_vas(recv_addr, total_bytes, peer_vas);

    size_t chunk_len[8]{};
    for (uint32_t r = 0u; r < world_size; ++r) chunk_len[r] = chunk_bytes;
    validate_peer_wqe_budget("native_comm::all_gather", /*is_two_phase=*/false, chunk_len);

    std::vector<PeerXfer> p1;
    p1.reserve(world_size - 1u);
    uint32_t p1_rx_sobs = 0u;
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      p1.push_back(PeerXfer{p, send_addr, peer_vas[p] + static_cast<uint64_t>(rank) * chunk_bytes,
                            chunk_bytes, /*red_cfg=*/0u});
      p1_rx_sobs += comm_detail::count_striped_qps(chunk_bytes, peers[p].num_links, use_dual_qp,
                                                   dual_qp_min_stripe());
    }

    // Out-of-place: copy our own chunk into recv[rank] (overlaps RDMA).
    const bool need_d2d = !inplace && (send_addr != self_dst);
    const D2dCopySpec self_copy = need_d2d ? D2dCopySpec{send_addr, self_dst, chunk_bytes} : D2dCopySpec{};

    // P1: Safe ping-pong double-buffer Epoch RTR elision for >128 KiB direct-write AG.
    // Plain all_gather() passes allow_rtr_elision=false (100% safe even if caller holds a
    // read across an intervening round, e.g. AG_WAR_RTR). all_gather_async(..., allow_rtr_elision=true)
    // elides Phase-0 RTR ONLY when [recv_addr, recv_addr+total_bytes) is a previously-established
    // ping-pong buffer strictly disjoint from the immediately preceding collective's recv range.
    const bool skip_rtr = ag_epoch.can_elide_rtr(allow_rtr_elision, recv_addr, total_bytes, seq + 1u);
    std::vector<PeerXfer> no_p2;
    enqueue_phases("native_comm::all_gather", p1, p1_rx_sobs, no_p2, /*p2_rx_sobs=*/0u,
                   self_copy, /*d2d_wait_before_rdma=*/false, skip_rtr);
    ag_epoch.note_direct_ag(recv_addr, total_bytes, seq);
    if (skip_rtr) ++stats.ag_direct_rtr_elided;
    else ++stats.ag_direct_rtr_calls;
  }

  void require_edma_for_reduce(const char* op_name, hcclDataType_t dtype) const {
    if (can_use_tpc_reduce()) return;
    if (!edma_ready || !edma_done_sob.valid() || !edma_step_sob.valid() ||
        (!comm_on_scaleup && (edma.stream == nullptr || !edma_go_sob.valid() || !edma_mon.valid()))) {
      throw std::runtime_error(std::string(op_name) +
                               ": EDMA reduction unavailable on network_edma_0 for " +
                               (dtype == hcclBfloat16 ? "BF16" : "FP32") +
                               " (refusing silent fallback to non-deterministic NIC HW RMW)");
    }
  }

  // Single-slice deterministic BF16/FP32 hcclSum engine (used when S == 1 or reduce root).
  void emit_edma_reduce_slice(const char* op_name,
                              const std::vector<PeerXfer>& p1, uint32_t p1_rx_sobs,
                              bool run_local_edma, uint64_t local_src, uint64_t local_dst,
                              size_t local_bytes, hcclDataType_t dtype,
                              const std::vector<PeerXfer>& p2, uint32_t p2_rx_sobs,
                              bool is_first_slice, uint32_t bank = 0u,
                              bool use_sibo_local = false, bool skip_rtr = false,
                              uint64_t send_span_lo = 0u, size_t send_span_bytes = 0u,
                              uint64_t recv_span_lo = 0u, size_t recv_span_bytes = 0u) const {
    const bool use_tpc = !use_sibo_local && can_use_tpc_reduce();
    std::array<std::array<uint32_t, 6>, kMaxWorldSize> need{};
    if (!skip_rtr) {
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p != rank) need[p][0] += 1u;  // Phase 0 RTR guards red_stage_buf reuse
      }
    }
    uint32_t p1_tx_est = 0u;
    for (const auto& xf : p1) {
      add_xfer_wqe_need(xf.peer, xf.bytes, need, &p1_tx_est);
    }
    uint32_t p2_tx_est = 0u;
    for (const auto& xf : p2) {
      add_xfer_wqe_need(xf.peer, xf.bytes, need, &p2_tx_est);
    }
    const uint32_t exp_rtr = world_size - 1u;
    const uint32_t exp_p1 = p1_rx_sobs + p1_tx_est;
    const uint32_t exp_p2 = p2_rx_sobs + p2_tx_est;
    if (exp_p1 == 0u || exp_p1 > 0x7FFFu || exp_p2 > 0x7FFFu) {
      throw std::invalid_argument(std::string(op_name) +
                                  ": EDMA reduce slice exceeds 15-bit GP SOB count");
    }
    if (run_local_edma && local_bytes > 0u) {
      if (use_sibo_local) {
        precheck_edma_va_pair(op_name, local_src, red_stage_buf.address(), local_bytes);
        precheck_edma_va_pair(op_name, red_stage_buf.address(), local_dst, local_bytes);
      } else if (!use_tpc) {
        precheck_edma_va_pair(op_name, local_src, red_fp32_buf.address(), local_bytes);
        precheck_edma_va_pair(op_name, red_fp32_buf.address(), local_dst, local_bytes);
      }
    }

    ensure_capacity(need);
    const uint32_t round_pi_start = comm.pi;
    const uint32_t round_edma_pi_start = edma.pi;
    const size_t slot = next_slot();
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;
    ag_epoch.note_other_alltoall(seq);

    const SobRef loc_rtr = slot_sob(slot, 0u);
    const SobRef loc_p1 = slot_sob(slot, 1u);
    const SobRef loc_p2 = slot_sob(slot, 2u);

    dbs_p0.clear();
    dbs_p1.clear();
    dbs_p2.clear();
    if (!skip_rtr) {
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        write_wqe(peers[p].ctrl_link, rtr_dummy_buf.address(), peers[p].rtr_dummy_va, kRtrMsgBytes,
                  peers[p].rtr_sob_addr[slot], /*red_cfg=*/0u, /*local_ack_sob=*/0u, dbs_p0);
      }
    }
    uint32_t p1_tx_sobs = 0u;
    emit_xfers_wqes(p1, &PeerConn::p1_sob_addr, slot, loc_p1.mmio_addr(), dbs_p1, p1_tx_sobs);
    uint32_t p2_tx_sobs = 0u;
    emit_xfers_wqes(p2, &PeerConn::p2_sob_addr, slot, loc_p2.mmio_addr(), dbs_p2, p2_tx_sobs);
    host_wqe_sfence();

    if (is_first_slice) {
      if (!skip_rtr) {
        merge_and_clear_last_tpc();
      } else {
        const uint64_t s_lo = (send_span_lo != 0u) ? send_span_lo : local_src;
        const size_t s_len = (send_span_bytes != 0u) ? send_span_bytes : local_bytes;
        const uint64_t r_lo = (recv_span_lo != 0u) ? recv_span_lo : local_dst;
        const size_t r_len = (recv_span_bytes != 0u) ? recv_span_bytes : local_bytes;
        const uint32_t same_lane =
            (use_tpc && exp_p2 == 0u && attached_rt != nullptr)
                ? tpc_reduce_out_long_so(*attached_rt)
                : 0u;
        merge_tpc_hazards(s_lo, s_len, r_lo, r_len, same_lane, comm_detail::kNumSyncSlots,
                          /*reuse_stage=*/false);
      }
      emit_frontier(comm, long_mon_comm, fence_dep);
      consume_pending_waits();
      flush_async_tail();
      if (!skip_rtr) {
        inbox_rounds_since_rtr = 0u;
      }
    } else {
      emit_stage_tpc_waits_on_comm();
    }
    if (!skip_rtr) {
      ring_dbs(comm, dbs_p0);
      emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(exp_rtr), fence_rtr,
                       /*auto_dec=*/true);
    }
    if (run_local_edma && local_bytes > 0u && use_sibo_local) {
      const uint64_t my_row_va =
          local_red_stage_bank_base(bank) + static_cast<uint64_t>(rank) * red_stage_chunk_bytes;
      emit_edma_lin_copy(local_src, my_row_va, static_cast<uint32_t>(local_bytes),
                         edma_step_sob.mmio_addr());
    }
    if (!dbs_p1.empty()) {
      ring_dbs(comm, dbs_p1);
    }
    emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
                     /*auto_dec=*/true);
    if (run_local_edma && local_bytes > 0u) {
      if (use_sibo_local) {
        emit_wait_gp_sob(comm, edma_step_sob, gp_mon,
                         static_cast<uint16_t>(edma_signals_per_cmd), fence_dep, /*auto_dec=*/true);
        const uint32_t bank_base = bank * world_size;
        emit_edma_sibo_fp32(/*pool_id=*/1u, bank_base, local_red_stage_bank_base(bank),
                            local_dst, static_cast<uint32_t>(local_bytes));
        emit_wait_edma_done_on_comm();
      } else if (use_tpc) {
        bump_comm_long_so();
        comm.submit();
        const uint64_t t_p1 = long_so_target;
        const uint32_t slot_base = bank * world_size;
        const uint64_t tpc_seq =
            launch_tpc_reduce(*attached_rt, t_p1, dtype == hcclBfloat16, /*is_inbox=*/false,
                              local_src, local_dst, local_bytes, slot_base);
        const LongSoRef tpc_ref{comm_detail::kDcoreSmBases[3], 3u,
                                tpc_reduce_out_long_so(*attached_rt), tpc_seq};
        if (exp_p2 == 0u) {
          record_round(t_p1, round_pi_start, need, round_edma_pi_start);
          tpc_tracker.record_stage(to_tpc_ref(tpc_ref), local_src, local_bytes, local_dst,
                                   local_bytes);
          return;
        }
        emit_wait_long_so(comm, tpc_ref, long_mon_comm, fence_dep);
      } else {
        emit_edma_reduce_on_comm(local_src, local_dst, local_bytes, dtype, bank);
      }
    }
    if (exp_p2 > 0u) {
      if (!dbs_p2.empty()) {
        ring_dbs(comm, dbs_p2);
      }
      emit_wait_gp_sob(comm, loc_p2, gp_mon, static_cast<uint16_t>(exp_p2), fence_p2,
                       /*auto_dec=*/true);
    }
    tpc_tracker.mark_non_tpc_op();
    bump_comm_long_so();
    comm.submit();
    record_round(long_so_target, round_pi_start, need, round_edma_pi_start);
  }

  // P1/P1b: K=4 Ring-Buffered Zero-Bubble Sliced Pipelining for ReduceScatter (>128 KiB).
  // Pre-posts up to 4 banks back-to-back with Dual-QP/port TXS pipelining; overlaps RDMA P1
  // with canonical FP32 SIBO_OPS_V3 (on `scaleup_send`, 1 submit/batch!) or 24-TPC on `mme_attention1`.
  void reduce_scatter_edma(uint64_t send_addr, uint64_t recv_addr, size_t chunk_bytes,
                           hcclDataType_t dtype, size_t elem_bytes) const {
    require_edma_for_reduce("native_comm::reduce_scatter", dtype);
    const bool use_tpc_base = can_use_tpc_reduce();
    const size_t slice_bytes =
        comm_detail::choose_edma_reduce_slice_bytes(chunk_bytes, red_stage_chunk_bytes, elem_bytes);
    const size_t total_slices = (chunk_bytes + slice_bytes - 1u) / slice_bytes;
    if (total_slices <= 1u) {
      reset_stage_rtr_streaks();
      const bool use_sibo = can_use_sibo_fp32(dtype, chunk_bytes);
      std::vector<PeerXfer> p1, no_p2;
      p1.reserve(world_size - 1u);
      uint32_t p1_rx = 0u;
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        const uint32_t row_off = use_sibo ? rank : comm_detail::peer_slot_for(p, rank);
        const uint64_t dst_stage =
            peer_red_stage_bank_base(p, 0u) +
            static_cast<uint64_t>(row_off) * red_stage_chunk_bytes;
        p1.push_back(PeerXfer{p, send_addr + static_cast<uint64_t>(p) * chunk_bytes,
                              dst_stage, chunk_bytes, /*red_cfg=*/0u});
        p1_rx += comm_detail::count_striped_qps(chunk_bytes, peers[p].num_links, use_dual_qp,
                                                dual_qp_min_stripe());
      }
      emit_edma_reduce_slice("native_comm::reduce_scatter", p1, p1_rx,
                             /*run_local_edma=*/true,
                             send_addr + static_cast<uint64_t>(rank) * chunk_bytes,
                             recv_addr, chunk_bytes, dtype,
                             no_p2, /*p2_rx_sobs=*/0u, /*is_first_slice=*/true, /*bank=*/0u,
                             use_sibo);
      if (use_sibo) ++stats.rs_sibo_fp32_calls;
      else if (use_tpc_base) ++stats.rs_tpc_pipelined_calls;
      else ++stats.rs_edma_single_slice_calls;
      return;
    }

    const bool any_sibo = can_use_sibo_fp32(dtype, slice_bytes);
    if (any_sibo) {
      precheck_edma_va_pair("native_comm::reduce_scatter",
                            send_addr + static_cast<uint64_t>(rank) * chunk_bytes,
                            red_stage_buf.address(), chunk_bytes);
      precheck_edma_va_pair("native_comm::reduce_scatter", red_stage_buf.address(), recv_addr,
                            chunk_bytes);
    }
    if (!use_tpc_base) {
      precheck_edma_va_pair("native_comm::reduce_scatter",
                            send_addr + static_cast<uint64_t>(rank) * chunk_bytes,
                            red_fp32_buf.address(), chunk_bytes);
      precheck_edma_va_pair("native_comm::reduce_scatter", red_fp32_buf.address(), recv_addr,
                            chunk_bytes);
    }
    reset_stage_rtr_streaks();
    bool used_sibo = false;
    bool used_tpc = false;
    bool used_legacy_edma = false;
    const uint32_t exp_rtr = world_size - 1u;
    std::vector<PeerXfer> p1;
    p1.reserve(world_size - 1u);
    bool first_batch = true;

    for (size_t k0 = 0u; k0 < total_slices; k0 += kMaxPipeSlicesPerBatch) {
      const size_t n_batch = std::min(kMaxPipeSlicesPerBatch, total_slices - k0);
      std::array<std::array<uint32_t, 6>, kMaxWorldSize> total_need{};
      for (size_t i = 0u; i < n_batch; ++i) {
        const size_t s_off = (k0 + i) * slice_bytes;
        const size_t cur = std::min(slice_bytes, chunk_bytes - s_off);
        const bool slice_has_rtr = (i == 0u) || (i >= kRedStageBanks);
        for (uint32_t p = 0u; p < world_size; ++p) {
          if (p == rank) continue;
          if (slice_has_rtr) total_need[p][0] += 1u;
          add_xfer_wqe_need(p, cur, total_need);
        }
      }
      ensure_capacity(total_need,
                      static_cast<uint32_t>(n_batch * 2048u + 4096u),
                      static_cast<uint32_t>(n_batch * 1600u + 2048u));
      const uint32_t round_pi_start = comm.pi;
      const uint32_t round_edma_pi_start = edma.pi;

      std::array<size_t, kMaxPipeSlicesPerBatch> sl{};
      for (size_t i = 0u; i < n_batch; ++i) {
        sl[i] = next_slot();
        last_used_slot = static_cast<int32_t>(sl[i]);
        ++seq;
      }
      ag_epoch.note_other_alltoall(seq);

      if (first_batch) {
        merge_and_clear_last_tpc();
        emit_frontier(comm, long_mon_comm, fence_dep);
        consume_pending_waits();
        flush_async_tail();
        inbox_rounds_since_rtr = 0u;
        first_batch = false;
      } else {
        emit_stage_tpc_waits_on_comm();
      }

      auto encode_rs_p1 = [&](size_t idx, std::vector<PendingDb>& out_dbs, uint32_t& out_exp_p1) {
        const size_t s_off = (k0 + idx) * slice_bytes;
        const size_t cur = std::min(slice_bytes, chunk_bytes - s_off);
        const uint32_t bank = static_cast<uint32_t>(idx & (kRedStageBanks - 1u));
        const bool slice_sibo = any_sibo && can_use_sibo_fp32(dtype, cur);
        p1.clear();
        uint32_t p1_rx = 0u;
        for (uint32_t step = 1u; step < world_size; ++step) {
          const uint32_t p = (rank + step) % world_size;
          const uint32_t row_off = slice_sibo ? rank : comm_detail::peer_slot_for(p, rank);
          const uint64_t dst_stage =
              peer_red_stage_bank_base(p, bank) +
              static_cast<uint64_t>(row_off) * red_stage_chunk_bytes;
          p1.push_back(PeerXfer{p, send_addr + static_cast<uint64_t>(p) * chunk_bytes + s_off,
                                dst_stage, cur, /*red_cfg=*/0u});
          p1_rx += comm_detail::count_striped_qps(cur, peers[p].num_links, use_dual_qp,
                                                  dual_qp_min_stripe());
        }
        out_dbs.clear();
        uint32_t p1_tx = 0u;
        emit_xfers_wqes(p1, &PeerConn::p1_sob_addr, sl[idx], slot_sob(sl[idx], 1u).mmio_addr(),
                        out_dbs, p1_tx);
        out_exp_p1 = p1_rx + p1_tx;
      };

      std::array<uint32_t, kMaxPipeSlicesPerBatch> rs_exp_p1{};
      const size_t pre_cnt = std::min<size_t>(kRedStageBanks, n_batch);
      std::array<std::vector<PendingDb>, kRedStageBanks> pre_dbs{};
      dbs_p0.clear();
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        write_wqe(peers[p].ctrl_link, rtr_dummy_buf.address(), peers[p].rtr_dummy_va, kRtrMsgBytes,
                  peers[p].rtr_sob_addr[sl[0]], /*red_cfg=*/0u, /*local_ack_sob=*/0u, dbs_p0);
      }
      for (size_t j = 0u; j < pre_cnt; ++j) {
        encode_rs_p1(j, pre_dbs[j], rs_exp_p1[j]);
      }
      host_wqe_sfence();
      ring_dbs(comm, dbs_p0);
      emit_wait_gp_sob(comm, slot_sob(sl[0], 0u), gp_mon, static_cast<uint16_t>(exp_rtr),
                       fence_rtr, /*auto_dec=*/true);
      // Launch P1(0..pre_cnt-1) into disjoint banks 0..3 back-to-back with ZERO wire bubble!
      for (size_t j = 0u; j < pre_cnt; ++j) {
        ring_dbs(comm, pre_dbs[j]);
      }

      std::array<LongSoRef, kRedStageBanks> tpc_bank_ref{};
      bool inflight_edma = false;
      bool ended_on_tpc = false;
      LongSoRef last_batch_tpc{};
      for (size_t i = 0u; i < n_batch; ++i) {
        const size_t s_off = (k0 + i) * slice_bytes;
        const size_t cur = std::min(slice_bytes, chunk_bytes - s_off);
        const uint32_t bank = static_cast<uint32_t>(i & (kRedStageBanks - 1u));
        const bool slice_sibo = any_sibo && can_use_sibo_fp32(dtype, cur);
        const bool slice_tpc = !slice_sibo && use_tpc_base;
        const uint64_t loc_src_i = send_addr + static_cast<uint64_t>(rank) * chunk_bytes + s_off;

        if (slice_sibo) {
          // Overlap local_src(i) -> stage[bank, rank] copy with P1(i) arrival!
          const uint64_t my_row_va =
              local_red_stage_bank_base(bank) + static_cast<uint64_t>(rank) * red_stage_chunk_bytes;
          emit_edma_lin_copy(loc_src_i, my_row_va, static_cast<uint32_t>(cur),
                             edma_step_sob.mmio_addr());
        }

        // 1. Wait for P1(i) arrival into bank (i&3) while P1(i+1..i+3) are ALREADY flying!
        emit_wait_gp_sob(comm, slot_sob(sl[i], 1u), gp_mon, static_cast<uint16_t>(rs_exp_p1[i]),
                         fence_p1, /*auto_dec=*/true);

        // 2. Drain prior EDMA/SIBO reduction (which overlapped P1(i)) before launching Red(i)
        //    so edma_done_sob never double-accumulates and bank ((i-1)&3) is free for RTR(i+3).
        if (inflight_edma) {
          emit_wait_edma_done_on_comm();
          inflight_edma = false;
        }

        // 3. Reduce bank (i&3) asynchronously in parallel with P1(i+1..i+3) on the RoCE links!
        if (slice_sibo) {
          used_sibo = true;
          emit_wait_gp_sob(comm, edma_step_sob, gp_mon,
                           static_cast<uint16_t>(edma_signals_per_cmd), fence_dep,
                           /*auto_dec=*/true);
          emit_edma_sibo_fp32(/*pool_id=*/1u, bank * world_size, local_red_stage_bank_base(bank),
                              recv_addr + s_off, static_cast<uint32_t>(cur));
          inflight_edma = true;
          ended_on_tpc = false;
        } else if (slice_tpc) {
          used_tpc = true;
          bump_comm_long_so();
          comm.submit();
          const uint64_t t_i = long_so_target;
          const uint64_t tpc_seq = launch_tpc_reduce(
              *attached_rt, t_i, dtype == hcclBfloat16, /*is_inbox=*/false,
              loc_src_i, recv_addr + s_off, cur, bank * world_size);
          last_batch_tpc = LongSoRef{comm_detail::kDcoreSmBases[3], 3u,
                                     tpc_reduce_out_long_so(*attached_rt), tpc_seq};
          tpc_bank_ref[bank] = last_batch_tpc;
          ended_on_tpc = true;
        } else {
          used_legacy_edma = true;
          emit_edma_reduce_launch(loc_src_i, recv_addr + s_off, cur, dtype,
                                  local_red_stage_bank_base(bank), red_stage_chunk_bytes,
                                  /*signal_comm_long_so=*/false);
          inflight_edma = true;
          ended_on_tpc = false;
        }

        // 4. Two-stage deferred K=4 bank refill (0 ns TPC wait, 0 ns RTR RTT, 0 ns wire bubble):
        //    Stage A (i >= 1, fut_rtr = i+3 < n_batch): bank ((i-1)&3) finished Red(i-1) during
        //      P1(i) -> drain TPC(i-1) (~0 ns) and ring non-blocking RTR(i+3) on ctrl_link.
        //    Stage B (i >= 2, fut_p1  = i+2 < n_batch): RTR(i+2) was rung 1 full slice ago ->
        //      wait RTR(i+2) (~0 ns) and ring P1(i+2) 2 full slices before it is waited on.
        bool emitted_refill = false;
        if (i >= 1u && i + (kRedStageBanks - 1u) < n_batch) {
          const size_t prev_bank = (i - 1u) & (kRedStageBanks - 1u);
          if (tpc_bank_ref[prev_bank].valid()) {
            emit_wait_long_so(comm, tpc_bank_ref[prev_bank], long_mon_comm, fence_dep);
            tpc_bank_ref[prev_bank] = LongSoRef{};
          }
          const size_t fut_rtr = i + (kRedStageBanks - 1u);
          dbs_p0.clear();
          for (uint32_t step = 1u; step < world_size; ++step) {
            const uint32_t p = (rank + step) % world_size;
            write_wqe(peers[p].ctrl_link, rtr_dummy_buf.address(), peers[p].rtr_dummy_va,
                      kRtrMsgBytes, peers[p].rtr_sob_addr[sl[fut_rtr]], /*red_cfg=*/0u,
                      /*local_ack_sob=*/0u, dbs_p0);
          }
          host_wqe_sfence();
          ring_dbs(comm, dbs_p0);
          emitted_refill = true;
        }
        if (i >= 2u && i + (kRedStageBanks - 2u) < n_batch) {
          const size_t fut_p1 = i + (kRedStageBanks - 2u);
          encode_rs_p1(fut_p1, dbs_p1, rs_exp_p1[fut_p1]);
          host_wqe_sfence();
          emit_wait_gp_sob(comm, slot_sob(sl[fut_p1], 0u), gp_mon,
                           static_cast<uint16_t>(exp_rtr), fence_rtr, /*auto_dec=*/true);
          ring_dbs(comm, dbs_p1);
          emitted_refill = true;
        }
        if (emitted_refill && slice_tpc) {
          comm.submit();
        }
      }
      if (inflight_edma) {
        emit_wait_edma_done_on_comm();
        inflight_edma = false;
      }
      if (ended_on_tpc) {
        record_round(long_so_target, round_pi_start, total_need, round_edma_pi_start);
        tpc_tracker.record_stage(to_tpc_ref(last_batch_tpc),
                                 send_addr + static_cast<uint64_t>(rank) * chunk_bytes, chunk_bytes,
                                 recv_addr, chunk_bytes);
      } else {
        if (last_batch_tpc.valid()) {
          emit_wait_long_so(comm, last_batch_tpc, long_mon_comm, fence_dep);
        }
        tpc_tracker.mark_non_tpc_op();
        bump_comm_long_so();
        comm.submit();
        record_round(long_so_target, round_pi_start, total_need, round_edma_pi_start);
      }
    }
    if (used_sibo) ++stats.rs_sibo_fp32_calls;
    if (used_tpc && !used_sibo) ++stats.rs_tpc_pipelined_calls;
    if (used_legacy_edma) ++stats.rs_edma_pipelined_calls;
  }

  // P1/P1b: K=4 Ring-Buffered Zero-Bubble Sliced Pipelining for AllReduce (>128 KiB).
  // Eliminates wire drain gap between P2(i-1) and P1(i+1) by deferring wait(P2(i-2)) two
  // slices behind, and eliminates Phase-0 RTR on consecutive <=2-slice AllReduces via
  // ping-pong bank halves ({0,1} vs {2,3}) since P1 itself is a causal all-to-all barrier for P2!
  void all_reduce_edma(uint64_t send_addr, uint64_t recv_addr,
                       const uint64_t peer_recv_vas[kMaxWorldSize],
                       const size_t off[8], const size_t len[8],
                       hcclDataType_t dtype, size_t elem_bytes, bool allow_slice) const {
    require_edma_for_reduce("native_comm::all_reduce", dtype);
    const bool use_tpc_base = can_use_tpc_reduce();
    size_t max_len = 0u;
    for (uint32_t r = 0u; r < world_size; ++r) max_len = std::max(max_len, len[r]);
    size_t slice_bytes = allow_slice
        ? comm_detail::choose_edma_reduce_slice_bytes(max_len, red_stage_chunk_bytes, elem_bytes)
        : std::min(max_len, red_stage_chunk_bytes);
    // For FP32 SIBO_OPS_V3 (zero cross-ARC hop!) with 128 KiB < max_len <= 256 KiB (4c 1M AR_F32),
    // 2 balanced slices overlap P1(1) || SIBO(0) || P2(0) inside one 2-bank half (ping-pong Zero-RTR!).
    // BF16 stays 1-slice at <=256 KiB so it pays only 1 mme_attention1 hop + ping-pong Zero-RTR.
    if (allow_slice && max_len > kInboxRowBytes && max_len <= 256u * 1024u) {
      const size_t align = std::max<size_t>(256u, elem_bytes);
      const size_t half = (((max_len + 1u) / 2u + align - 1u) / align) * align;
      if (half < max_len && (half % elem_bytes) == 0u && can_use_sibo_fp32(dtype, half)) {
        slice_bytes = half;
      }
    }
    // On 8c (world_size > 4):
    //   - 4M BF16 AR (max_len=512 KiB): 1 x 512 KiB avoids doubling mme_attention1 hops when
    //     TPC (~12 us) > 256 KiB wire (7 us), while retaining ping-pong Zero-RTR.
    //   - 16M AR (max_len=2 MiB): 2 x 1 MiB keeps 341 KiB/link Dual-QP saturation (>=22 pkts/QP
    //     > QPC_REQ_BURST_SIZE=16), halves mme_attention1 hops (2 vs 4), and activates ping-pong
    //     Zero-RTR (total_slices <= 2).
    if (allow_slice && world_size > 4u) {
      if (max_len > 256u * 1024u && max_len <= 512u * 1024u && max_len <= red_stage_chunk_bytes &&
          use_tpc_base && !can_use_sibo_fp32(dtype, 256u * 1024u)) {
        slice_bytes = max_len;
      } else if (max_len > 1024u * 1024u && max_len <= 2u * red_stage_chunk_bytes) {
        const size_t align = std::max<size_t>(256u, elem_bytes);
        const size_t half = (((max_len + 1u) / 2u + align - 1u) / align) * align;
        if (half <= red_stage_chunk_bytes && (half % elem_bytes) == 0u) {
          slice_bytes = half;
        }
      }
    }
    const size_t total_slices = (max_len + slice_bytes - 1u) / slice_bytes;

    const bool can_pp_zero_rtr = (total_slices <= 2u);
    const bool skip_init_rtr = can_pp_zero_rtr && (ar_pp_streak > 0u);
    const uint32_t bank_base = can_pp_zero_rtr ? ((ar_pp_streak == 1u) ? 2u : 0u) : 0u;
    const uint8_t next_ar_pp_streak = can_pp_zero_rtr ? ((ar_pp_streak == 1u) ? 2u : 1u) : 0u;
    const size_t total_ar_bytes = off[world_size - 1u] + len[world_size - 1u];

    if (total_slices <= 1u) {
      const bool sibo_local = (len[rank] > 0u) && can_use_sibo_fp32(dtype, len[rank]);
      std::vector<PeerXfer> p1, p2;
      p1.reserve(world_size - 1u);
      p2.reserve(world_size - 1u);
      uint32_t p1_rx = 0u, p2_rx = 0u;
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        if (len[p] > 0u) {
          const bool sibo_p = can_use_sibo_fp32(dtype, len[p]);
          const uint32_t row_off = sibo_p ? rank : comm_detail::peer_slot_for(p, rank);
          const uint64_t dst_stage =
              peer_red_stage_bank_base(p, bank_base) +
              static_cast<uint64_t>(row_off) * red_stage_chunk_bytes;
          p1.push_back(PeerXfer{p, send_addr + off[p], dst_stage, len[p], /*red_cfg=*/0u});
          p2_rx += comm_detail::count_striped_qps(len[p], peers[p].num_links, use_dual_qp,
                                                  dual_qp_min_stripe());
        }
        if (len[rank] > 0u) {
          p1_rx += comm_detail::count_striped_qps(len[rank], peers[p].num_links, use_dual_qp,
                                                  dual_qp_min_stripe());
          p2.push_back(PeerXfer{p, recv_addr + off[rank], peer_recv_vas[p] + off[rank],
                                len[rank], /*red_cfg=*/0u});
        }
      }
      emit_edma_reduce_slice("native_comm::all_reduce", p1, p1_rx,
                             /*run_local_edma=*/len[rank] > 0u,
                             send_addr + off[rank], recv_addr + off[rank], len[rank], dtype,
                             p2, p2_rx, /*is_first_slice=*/true, bank_base, sibo_local,
                             skip_init_rtr, send_addr, total_ar_bytes, recv_addr, total_ar_bytes);
      ar_pp_streak = next_ar_pp_streak;
      if (sibo_local) ++stats.ar_sibo_fp32_calls;
      else if (use_tpc_base) ++stats.ar_tpc_pipelined_calls;
      else ++stats.ar_edma_single_slice_calls;
      return;
    }

    const bool any_sibo = can_use_sibo_fp32(dtype, slice_bytes);
    if (len[rank] > 0u) {
      if (any_sibo) {
        precheck_edma_va_pair("native_comm::all_reduce", send_addr + off[rank],
                              red_stage_buf.address(), len[rank]);
        precheck_edma_va_pair("native_comm::all_reduce", red_stage_buf.address(),
                              recv_addr + off[rank], len[rank]);
      }
      if (!use_tpc_base) {
        precheck_edma_va_pair("native_comm::all_reduce", send_addr + off[rank],
                              red_fp32_buf.address(), len[rank]);
        precheck_edma_va_pair("native_comm::all_reduce", red_fp32_buf.address(),
                              recv_addr + off[rank], len[rank]);
      }
    }
    bool used_sibo = false;
    bool used_tpc = false;
    bool used_legacy_edma = false;
    const uint32_t exp_rtr = world_size - 1u;
    std::vector<PeerXfer> p1, p2;
    p1.reserve(world_size - 1u);
    p2.reserve(world_size - 1u);
    bool first_batch = true;

    for (size_t k0 = 0u; k0 < total_slices; k0 += kMaxPipeSlicesPerBatch) {
      const size_t n_batch = std::min(kMaxPipeSlicesPerBatch, total_slices - k0);
      const bool batch_skip_rtr = first_batch && skip_init_rtr;
      std::array<std::array<uint32_t, 6>, kMaxWorldSize> total_need{};
      for (size_t i = 0u; i < n_batch; ++i) {
        const size_t s_off = (k0 + i) * slice_bytes;
        const bool slice_has_rtr = ((i == 0u) && !batch_skip_rtr) || (i >= kRedStageBanks);
        const size_t cur_rank = (s_off < len[rank]) ? std::min(slice_bytes, len[rank] - s_off) : 0u;
        for (uint32_t p = 0u; p < world_size; ++p) {
          if (p == rank) continue;
          if (slice_has_rtr) total_need[p][0] += 1u;
          const size_t cur_p = (s_off < len[p]) ? std::min(slice_bytes, len[p] - s_off) : 0u;
          add_xfer_wqe_need(p, cur_p, total_need);
          add_xfer_wqe_need(p, cur_rank, total_need);
        }
      }
      ensure_capacity(total_need,
                      static_cast<uint32_t>(n_batch * 3072u + 4096u),
                      static_cast<uint32_t>(n_batch * 1600u + 2048u));
      const uint32_t round_pi_start = comm.pi;
      const uint32_t round_edma_pi_start = edma.pi;

      std::array<size_t, kMaxPipeSlicesPerBatch> sl{};
      for (size_t i = 0u; i < n_batch; ++i) {
        sl[i] = next_slot();
        last_used_slot = static_cast<int32_t>(sl[i]);
        ++seq;
      }
      ag_epoch.note_other_alltoall(seq);

      if (first_batch) {
        ar_pp_streak = next_ar_pp_streak;
        merge_and_clear_last_tpc();
        emit_frontier(comm, long_mon_comm, fence_dep);
        consume_pending_waits();
        flush_async_tail();
        if (!batch_skip_rtr) {
          inbox_rounds_since_rtr = 0u;
        }
        first_batch = false;
      }

      auto encode_p1_for_slice = [&](size_t idx, std::vector<PendingDb>& out_dbs,
                                     uint32_t& out_exp_p1) {
        const size_t s_off = (k0 + idx) * slice_bytes;
        const size_t cur_rank = (s_off < len[rank]) ? std::min(slice_bytes, len[rank] - s_off) : 0u;
        const uint32_t bank =
            static_cast<uint32_t>((bank_base + idx) & (kRedStageBanks - 1u));
        p1.clear();
        uint32_t p1_rx = 0u;
        for (uint32_t step = 1u; step < world_size; ++step) {
          const uint32_t p = (rank + step) % world_size;
          const size_t cur_p = (s_off < len[p]) ? std::min(slice_bytes, len[p] - s_off) : 0u;
          if (cur_p > 0u) {
            const bool sibo_p = any_sibo && can_use_sibo_fp32(dtype, cur_p);
            const uint32_t row_off = sibo_p ? rank : comm_detail::peer_slot_for(p, rank);
            const uint64_t dst_stage =
                peer_red_stage_bank_base(p, bank) +
                static_cast<uint64_t>(row_off) * red_stage_chunk_bytes;
            p1.push_back(PeerXfer{p, send_addr + off[p] + s_off, dst_stage, cur_p, /*red_cfg=*/0u});
          }
          if (cur_rank > 0u) {
            p1_rx += comm_detail::count_striped_qps(cur_rank, peers[p].num_links, use_dual_qp,
                                                    dual_qp_min_stripe());
          }
        }
        out_dbs.clear();
        uint32_t p1_tx = 0u;
        emit_xfers_wqes(p1, &PeerConn::p1_sob_addr, sl[idx], slot_sob(sl[idx], 1u).mmio_addr(),
                        out_dbs, p1_tx);
        out_exp_p1 = p1_rx + p1_tx;
      };

      auto encode_p2_for_slice = [&](size_t idx, std::vector<PendingDb>& out_dbs,
                                     uint32_t& out_exp_p2) {
        const size_t s_off = (k0 + idx) * slice_bytes;
        const size_t cur_rank = (s_off < len[rank]) ? std::min(slice_bytes, len[rank] - s_off) : 0u;
        p2.clear();
        uint32_t p2_rx = 0u;
        for (uint32_t step = 1u; step < world_size; ++step) {
          const uint32_t p = (rank + step) % world_size;
          const size_t cur_p = (s_off < len[p]) ? std::min(slice_bytes, len[p] - s_off) : 0u;
          if (cur_p > 0u) {
            p2_rx += comm_detail::count_striped_qps(cur_p, peers[p].num_links, use_dual_qp,
                                                    dual_qp_min_stripe());
          }
          if (cur_rank > 0u) {
            p2.push_back(PeerXfer{p, recv_addr + off[rank] + s_off,
                                  peer_recv_vas[p] + off[rank] + s_off, cur_rank, /*red_cfg=*/0u});
          }
        }
        out_dbs.clear();
        uint32_t p2_tx = 0u;
        emit_xfers_wqes(p2, &PeerConn::p2_sob_addr, sl[idx], slot_sob(sl[idx], 2u).mmio_addr(),
                        out_dbs, p2_tx);
        out_exp_p2 = p2_rx + p2_tx;
      };

      std::array<uint32_t, kMaxPipeSlicesPerBatch> ar_exp_p1{};
      std::array<uint32_t, kMaxPipeSlicesPerBatch> ar_exp_p2{};

      // Initial RTR(0) (elided on consecutive <=2-slice ping-pong ARs!) + immediate P1(0)!
      dbs_p0.clear();
      if (!batch_skip_rtr) {
        for (uint32_t step = 1u; step < world_size; ++step) {
          const uint32_t p = (rank + step) % world_size;
          write_wqe(peers[p].ctrl_link, rtr_dummy_buf.address(), peers[p].rtr_dummy_va,
                    kRtrMsgBytes, peers[p].rtr_sob_addr[sl[0]], /*red_cfg=*/0u,
                    /*local_ack_sob=*/0u, dbs_p0);
        }
      }
      encode_p1_for_slice(0u, dbs_p1, ar_exp_p1[0]);
      host_wqe_sfence();
      if (!batch_skip_rtr) {
        ring_dbs(comm, dbs_p0);
        emit_wait_gp_sob(comm, slot_sob(sl[0], 0u), gp_mon, static_cast<uint16_t>(exp_rtr),
                         fence_rtr, /*auto_dec=*/true);
      }
      if (!dbs_p1.empty()) ring_dbs(comm, dbs_p1);

      enum class ArRedKind : uint8_t { None = 0, Sibo = 1, Tpc = 2, LegacyEdma = 3 };
      ArRedKind inflight_red = ArRedKind::None;
      LongSoRef tpc_inflight_ref{};

      for (size_t i = 0u; i < n_batch; ++i) {
        const size_t s_off = (k0 + i) * slice_bytes;
        const size_t cur_rank = (s_off < len[rank]) ? std::min(slice_bytes, len[rank] - s_off) : 0u;
        const uint32_t bank =
            static_cast<uint32_t>((bank_base + i) & (kRedStageBanks - 1u));
        const bool slice_sibo = any_sibo && (cur_rank > 0u) && can_use_sibo_fp32(dtype, cur_rank);
        const bool slice_tpc = (cur_rank > 0u) && !slice_sibo && use_tpc_base;

        // 1. Pre-post P1(i+1) immediately (WITHOUT waiting for P2(i-1) to drain!) -> 0 wire bubble!
        if (i + 1u < n_batch) {
          if (i + 1u >= kRedStageBanks) {
            // Bank ((i+1)&3) was freed by Red(i-3) and RTR(i+1) was rung 2 slices earlier -> ~0 us wait.
            emit_wait_gp_sob(comm, slot_sob(sl[i + 1u], 0u), gp_mon,
                             static_cast<uint16_t>(exp_rtr), fence_rtr, /*auto_dec=*/true);
          }
          encode_p1_for_slice(i + 1u, dbs_p1, ar_exp_p1[i + 1u]);
          host_wqe_sfence();
          if (!dbs_p1.empty()) ring_dbs(comm, dbs_p1);
        }

        // 2. Drain Red(i-1) while P1(i) & P1(i+1) fly -> free bank ((i-1)&3), ring RTR(i+3) & P2(i-1)!
        if (i >= 1u) {
          if (inflight_red == ArRedKind::Tpc) {
            emit_wait_long_so(comm, tpc_inflight_ref, long_mon_comm, fence_dep);
          } else if (inflight_red == ArRedKind::Sibo || inflight_red == ArRedKind::LegacyEdma) {
            emit_wait_edma_done_on_comm();
          }
          inflight_red = ArRedKind::None;

          const bool ring_future_rtr = (i + (kRedStageBanks - 1u) < n_batch);
          dbs_p0.clear();
          if (ring_future_rtr) {
            const size_t fut = i + (kRedStageBanks - 1u);
            for (uint32_t step = 1u; step < world_size; ++step) {
              const uint32_t p = (rank + step) % world_size;
              write_wqe(peers[p].ctrl_link, rtr_dummy_buf.address(), peers[p].rtr_dummy_va,
                        kRtrMsgBytes, peers[p].rtr_sob_addr[sl[fut]], /*red_cfg=*/0u,
                        /*local_ack_sob=*/0u, dbs_p0);
            }
          }
          encode_p2_for_slice(i - 1u, dbs_p2, ar_exp_p2[i - 1u]);
          host_wqe_sfence();
          if (ring_future_rtr) ring_dbs(comm, dbs_p0);
          if (ar_exp_p2[i - 1u] > 0u && !dbs_p2.empty()) ring_dbs(comm, dbs_p2);
        }

        // 3. Stage local_src(i) -> stage[bank, rank] in parallel with P1(i) when using SIBO FP32!
        if (slice_sibo) {
          const uint64_t my_row_va =
              local_red_stage_bank_base(bank) + static_cast<uint64_t>(rank) * red_stage_chunk_bytes;
          emit_edma_lin_copy(send_addr + off[rank] + s_off, my_row_va,
                             static_cast<uint32_t>(cur_rank), edma_step_sob.mmio_addr());
        }

        // 4. Wait for P1(i) arrival while P1(i+1) & P2(i-1) are ALREADY flying on the wire!
        if (ar_exp_p1[i] > 0u) {
          emit_wait_gp_sob(comm, slot_sob(sl[i], 1u), gp_mon,
                           static_cast<uint16_t>(ar_exp_p1[i]), fence_p1, /*auto_dec=*/true);
        }

        // 5. Launch Red(i) asynchronously on bank (i&3) — overlaps P1(i+1) & P2(i-1)!
        if (cur_rank > 0u) {
          if (slice_sibo) {
            used_sibo = true;
            emit_wait_gp_sob(comm, edma_step_sob, gp_mon,
                             static_cast<uint16_t>(edma_signals_per_cmd), fence_dep,
                             /*auto_dec=*/true);
            emit_edma_sibo_fp32(/*pool_id=*/1u, bank * world_size, local_red_stage_bank_base(bank),
                                recv_addr + off[rank] + s_off, static_cast<uint32_t>(cur_rank));
            inflight_red = ArRedKind::Sibo;
          } else if (slice_tpc) {
            used_tpc = true;
            bump_comm_long_so();
            comm.submit();
            const uint64_t t_i = long_so_target;
            const uint64_t tpc_seq = launch_tpc_reduce(
                *attached_rt, t_i, dtype == hcclBfloat16, /*is_inbox=*/false,
                send_addr + off[rank] + s_off, recv_addr + off[rank] + s_off, cur_rank,
                bank * world_size);
            tpc_inflight_ref = LongSoRef{comm_detail::kDcoreSmBases[3], 3u,
                                         tpc_reduce_out_long_so(*attached_rt), tpc_seq};
            inflight_red = ArRedKind::Tpc;
          } else {
            used_legacy_edma = true;
            emit_edma_reduce_launch(send_addr + off[rank] + s_off, recv_addr + off[rank] + s_off,
                                    cur_rank, dtype, local_red_stage_bank_base(bank),
                                    red_stage_chunk_bytes, /*signal_comm_long_so=*/false);
            inflight_red = ArRedKind::LegacyEdma;
          }
        }

        // 6. Reap P2(i-2) (already finished ~1-2 slices ago -> 0 us wait; keeps 8-slot ring clean!).
        if (i >= 2u && ar_exp_p2[i - 2u] > 0u) {
          emit_wait_gp_sob(comm, slot_sob(sl[i - 2u], 2u), gp_mon,
                           static_cast<uint16_t>(ar_exp_p2[i - 2u]), fence_p2, /*auto_dec=*/true);
        }
      }

      // Epilogue: drain final slice's Red(n_batch - 1), broadcast P2(n_batch - 1), reap P2 tails.
      if (inflight_red == ArRedKind::Tpc) {
        emit_wait_long_so(comm, tpc_inflight_ref, long_mon_comm, fence_dep);
      } else if (inflight_red == ArRedKind::Sibo || inflight_red == ArRedKind::LegacyEdma) {
        emit_wait_edma_done_on_comm();
      }
      encode_p2_for_slice(n_batch - 1u, dbs_p2, ar_exp_p2[n_batch - 1u]);
      host_wqe_sfence();
      if (ar_exp_p2[n_batch - 1u] > 0u && !dbs_p2.empty()) {
        ring_dbs(comm, dbs_p2);
      }
      if (n_batch >= 2u && ar_exp_p2[n_batch - 2u] > 0u) {
        emit_wait_gp_sob(comm, slot_sob(sl[n_batch - 2u], 2u), gp_mon,
                         static_cast<uint16_t>(ar_exp_p2[n_batch - 2u]), fence_p2,
                         /*auto_dec=*/true);
      }
      if (ar_exp_p2[n_batch - 1u] > 0u) {
        emit_wait_gp_sob(comm, slot_sob(sl[n_batch - 1u], 2u), gp_mon,
                         static_cast<uint16_t>(ar_exp_p2[n_batch - 1u]), fence_p2,
                         /*auto_dec=*/true);
      }
      tpc_tracker.mark_non_tpc_op();
      bump_comm_long_so();
      comm.submit();
      record_round(long_so_target, round_pi_start, total_need, round_edma_pi_start);
    }
    if (used_sibo) ++stats.ar_sibo_fp32_calls;
    if (used_tpc && !used_sibo) ++stats.ar_tpc_pipelined_calls;
    if (used_legacy_edma) ++stats.ar_edma_pipelined_calls;
    else if (!used_sibo && !used_tpc) {
      if (use_tpc_base) ++stats.ar_tpc_pipelined_calls;
      else ++stats.ar_edma_pipelined_calls;
    }
  }

  void reduce_edma(uint64_t send_addr, uint64_t recv_addr, size_t bytes, uint32_t root,
                   hcclDataType_t dtype) const {
    require_edma_for_reduce("native_comm::reduce", dtype);
    reset_stage_rtr_streaks();
    std::vector<PeerXfer> p1, no_p2;
    p1.reserve(1u);
    bool first = true;
    for (size_t s_off = 0u; s_off < bytes; s_off += red_stage_chunk_bytes) {
      const size_t cur = std::min(red_stage_chunk_bytes, bytes - s_off);
      const bool use_sibo = can_use_sibo_fp32(dtype, cur);
      p1.clear();
      uint32_t p1_rx = 0u;
      if (rank == root) {
        for (uint32_t step = 1u; step < world_size; ++step) {
          const uint32_t p = (rank + step) % world_size;
          p1_rx += comm_detail::count_striped_qps(cur, peers[p].num_links, use_dual_qp,
                                                  dual_qp_min_stripe());
        }
      } else {
        const uint32_t row_off = use_sibo ? rank : comm_detail::peer_slot_for(root, rank);
        const uint64_t dst_stage =
            peer_red_stage_bank_base(root, 0u) +
            static_cast<uint64_t>(row_off) * red_stage_chunk_bytes;
        p1.push_back(PeerXfer{root, send_addr + s_off, dst_stage, cur, /*red_cfg=*/0u});
      }
      emit_edma_reduce_slice("native_comm::reduce", p1, p1_rx,
                             /*run_local_edma=*/(rank == root),
                             send_addr + s_off, (rank == root) ? (recv_addr + s_off) : 0u, cur,
                             dtype, no_p2, /*p2_rx_sobs=*/0u, first, /*bank=*/0u, use_sibo);
      first = false;
    }
  }

  void reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                      hcclDataType_t dtype, hcclRedOp_t op) const {
    const size_t eb = check_reduce_args("native_comm::reduce_scatter", dtype, op);
    if (recv_count == 0u) return;
    const size_t chunk_bytes = checked_mul(recv_count, eb, "native_comm::reduce_scatter");
    const size_t total_bytes =
        checked_mul(chunk_bytes, world_size, "native_comm::reduce_scatter");
    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument("native_comm::reduce_scatter: null device address");
    }
    const uint64_t inplace_recv = send_addr + static_cast<uint64_t>(rank) * chunk_bytes;
    const bool inplace = (recv_addr == inplace_recv);
    if (!inplace && intervals_overlap_u64(send_addr, total_bytes, recv_addr, chunk_bytes)) {
      throw std::invalid_argument(
          "native_comm::reduce_scatter: send and recv must use the canonical in-place layout or "
          "be completely disjoint");
    }
    if (chunk_bytes <= kInboxRowBytes && (can_use_tpc_reduce() || edma_ready)) {
      reduce_or_allreduce_small_inbox(send_addr, recv_addr, chunk_bytes, dtype,
                                      /*is_all_reduce=*/false);
      return;
    }
    reduce_scatter_edma(send_addr, recv_addr, chunk_bytes, dtype, eb);
  }

  void all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype,
                  hcclRedOp_t op, bool allow_slice = true) const {
    const size_t eb = check_reduce_args("native_comm::all_reduce", dtype, op);
    if (count == 0u) return;
    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument("native_comm::all_reduce: null device address");
    }
    const size_t total_bytes = checked_mul(count, eb, "native_comm::all_reduce");
    const bool inplace = (send_addr == recv_addr);
    if (!inplace && intervals_overlap_u64(send_addr, total_bytes, recv_addr, total_bytes)) {
      throw std::invalid_argument(
          "native_comm::all_reduce: send and recv must be identical (in-place) or completely "
          "disjoint");
    }
    if (total_bytes <= kInboxRowBytes && (can_use_tpc_reduce() || edma_ready)) {
      reduce_or_allreduce_small_inbox(send_addr, recv_addr, total_bytes, dtype,
                                      /*is_all_reduce=*/true);
      return;
    }
    size_t off[8]{}, len[8]{};
    comm_detail::split_chunks_bytes(count, eb, world_size, off, len);

    uint64_t peer_recv_vas[kMaxWorldSize]{};
    resolve_peer_recv_vas(recv_addr, total_bytes, peer_recv_vas);

    all_reduce_edma(send_addr, recv_addr, peer_recv_vas, off, len, dtype, eb, allow_slice);
  }

  void reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, int root,
              hcclRedOp_t op) const {
    const size_t eb = check_reduce_args("native_comm::reduce", dtype, op);
    if (root < 0 || static_cast<uint32_t>(root) >= world_size) {
      throw std::invalid_argument("native_comm::reduce: root rank out of [0, world_size)");
    }
    if (count == 0u) return;
    const uint32_t r = static_cast<uint32_t>(root);
    const size_t bytes = checked_mul(count, eb, "native_comm::reduce");
    if (send_addr == 0u) {
      throw std::invalid_argument("native_comm::reduce: null send device address");
    }
    if (rank == r && recv_addr == 0u) {
      throw std::invalid_argument("native_comm::reduce: null root recv device address");
    }
    const bool inplace = (rank == r) && (send_addr == recv_addr);
    if (rank == r && !inplace && intervals_overlap_u64(send_addr, bytes, recv_addr, bytes)) {
      throw std::invalid_argument(
          "native_comm::reduce: root send and recv must be identical (in-place) or completely "
          "disjoint");
    }
    reduce_edma(send_addr, recv_addr, bytes, r, dtype);
  }

  void broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype,
                 int root) const {
    const size_t eb = dtype_bytes_checked(dtype, "native_comm::broadcast");
    if (root < 0 || static_cast<uint32_t>(root) >= world_size) {
      throw std::invalid_argument("native_comm::broadcast: root rank out of [0, world_size)");
    }
    if (count == 0u) return;
    const size_t bytes = checked_mul(count, eb, "native_comm::broadcast");
    const uint32_t r = static_cast<uint32_t>(root);
    if (rank != r && recv_addr == 0u) {
      throw std::invalid_argument("native_comm::broadcast: null recv device address");
    }
    if (rank == r && send_addr == 0u && recv_addr == 0u) {
      throw std::invalid_argument("native_comm::broadcast: null root buffer address");
    }
    const uint64_t eff_send = (send_addr != 0u) ? send_addr : recv_addr;
    const bool need_d2d = (rank == r) && (eff_send != recv_addr);
    if (need_d2d && intervals_overlap_u64(eff_send, bytes, recv_addr, bytes)) {
      throw std::invalid_argument(
          "native_comm::broadcast: root send and recv must be identical or completely disjoint");
    }
    validate_broadcast_wqe_budget(r, bytes);
    const D2dCopySpec self_copy = need_d2d ? D2dCopySpec{eff_send, recv_addr, bytes} : D2dCopySpec{};
    enqueue_broadcast(eff_send, recv_addr, bytes, r, self_copy);
  }

  // ---- P2P batch ----------------------------------------------------------
  void send_recv_batch(const std::vector<P2pOp>& ops) const {
    // Collective entry: every rank joins the OOB allgather below even when it carries no
    // local P2P ops (zeroed packet). Partial-rank batches (e.g. only ranks 0<->1 swap an
    // expert while ranks 2..N-1 pass empty ops) would otherwise deadlock in oob_allgather.
    P2pRecvPkt mine{};
    for (const auto& op : ops) {
      if (op.is_send) continue;
      if (op.bytes == 0u) continue;
      if (op.peer < 0 || static_cast<uint32_t>(op.peer) >= world_size) {
        throw std::invalid_argument("native_comm::send_recv_batch: peer rank out of range");
      }
      if (op.addr == 0u) {
        throw std::invalid_argument("native_comm::send_recv_batch: null recv device address");
      }
      if (mine.count >= comm_detail::kMaxP2pRecvs) {
        throw std::invalid_argument(
            "native_comm::send_recv_batch: at most 32 recv ops per rank are supported");
      }
      mine.from[mine.count] = static_cast<uint32_t>(op.peer);
      mine.addr[mine.count] = op.addr;
      mine.bytes[mine.count] = static_cast<uint64_t>(op.bytes);
      ++mine.count;
    }
    std::array<P2pRecvPkt, kMaxWorldSize> all{};
    oob_allgather_impl(&mine, all.data(), sizeof(P2pRecvPkt));

    // Pair every send op with the peer's matching recv descriptor (1-to-1 for duplicate sizes).
    struct SendXfer {
      uint32_t peer = 0;
      uint64_t lva = 0;
      uint64_t rva = 0;
      size_t bytes = 0;
    };
    std::vector<SendXfer> sends;
    sends.reserve(ops.size());
    std::array<std::array<bool, comm_detail::kMaxP2pRecvs>, kMaxWorldSize> used{};
    for (const auto& op : ops) {
      if (!op.is_send || op.bytes == 0u) continue;
      if (op.peer < 0 || static_cast<uint32_t>(op.peer) >= world_size) {
        throw std::invalid_argument("native_comm::send_recv_batch: peer rank out of range");
      }
      if (op.addr == 0u) {
        throw std::invalid_argument("native_comm::send_recv_batch: null send device address");
      }
      const uint32_t p = static_cast<uint32_t>(op.peer);
      uint64_t rva = 0u;
      bool matched = false;
      for (uint32_t i = 0u; i < all[p].count && i < comm_detail::kMaxP2pRecvs; ++i) {
        if (!used[p][i] && all[p].from[i] == rank &&
            all[p].bytes[i] == static_cast<uint64_t>(op.bytes)) {
          used[p][i] = true;
          rva = all[p].addr[i];
          matched = true;
          break;
        }
      }
      if (!matched) {
        throw std::invalid_argument(
            "native_comm::send_recv_batch: peer " + std::to_string(p) +
            " has no matching recv op of " + std::to_string(op.bytes) + " bytes");
      }
      sends.push_back(SendXfer{p, op.addr, rva, op.bytes});
    }

    // Global recv census across every rank's published recv descriptors. A rank with no
    // local ops still participates in the RTR barrier and Long SO bump below, but skips
    // the P1 phase (exp_p1 == 0). Only a globally empty batch is a hardware no-op.
    uint32_t global_recvs = 0u;
    for (uint32_t p = 0u; p < world_size; ++p) {
      global_recvs += all[p].count;
    }
    if (global_recvs == 0u && sends.empty()) return;

    // Inbound SOBs: one tail-WQE SOB per active (link, qp) stream of every recv op.
    uint32_t rx_sobs = 0u;
    for (uint32_t i = 0u; i < mine.count && i < comm_detail::kMaxP2pRecvs; ++i) {
      const uint32_t src_peer = mine.from[i];
      rx_sobs += comm_detail::count_striped_qps(static_cast<size_t>(mine.bytes[i]),
                                                peers[src_peer].num_links, use_dual_qp,
                                                dual_qp_min_stripe());
    }

    std::array<std::array<uint32_t, 6>, kMaxWorldSize> need{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p != rank) need[p][0] += 1u;
    }
    uint32_t tx_sobs = 0u;
    std::vector<PeerXfer> p1_xfers;
    p1_xfers.reserve(sends.size());
    for (const auto& xf : sends) {
      add_xfer_wqe_need(xf.peer, xf.bytes, need, &tx_sobs);
      p1_xfers.push_back(PeerXfer{xf.peer, xf.lva, xf.rva, xf.bytes, /*red_cfg=*/0u});
    }
    const uint32_t exp_p1 = rx_sobs + tx_sobs;
    if (exp_p1 > 0x7FFFu) {
      throw std::invalid_argument(
          "native_comm::send_recv_batch: message exceeds the 15-bit GP SOB WQE count");
    }

    ensure_capacity(need);
    const uint32_t round_pi_start = comm.pi;
    const size_t slot = next_slot();
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;
    const SobRef loc_rtr = slot_sob(slot, 0u);
    const SobRef loc_p1 = slot_sob(slot, 1u);

    dbs_p0.clear();
    dbs_p1.clear();
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      write_wqe(peers[p].ctrl_link, rtr_dummy_buf.address(), peers[p].rtr_dummy_va, kRtrMsgBytes,
                peers[p].rtr_sob_addr[slot], /*red_cfg=*/0u, /*local_ack_sob=*/0u, dbs_p0);
    }
    uint32_t actual_tx = 0u;
    emit_xfers_wqes(p1_xfers, &PeerConn::p1_sob_addr, slot, loc_p1.mmio_addr(), dbs_p1, actual_tx);
    host_wqe_sfence();

    merge_and_clear_last_tpc();
    emit_frontier(comm, long_mon_comm, fence_dep);
    consume_pending_waits();
    flush_async_tail();
    reset_stage_rtr_streaks();
    inbox_rounds_since_rtr = 0u;
    ag_epoch.note_other_alltoall(seq);
    ring_dbs(comm, dbs_p0);
    emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(world_size - 1u), fence_rtr,
                     /*auto_dec=*/true);
    if (!dbs_p1.empty()) {
      ring_dbs(comm, dbs_p1);
    }
    if (exp_p1 > 0u) {
      emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
                       /*auto_dec=*/true);
    }
    bump_comm_long_so();
    comm.submit();
    record_round(long_so_target, round_pi_start, need);
    // Point-to-point batch is synchronous (matches the host-visible contract of the HCL backend).
    wait_comm_target(long_so_target);
    reap_completed_rounds();
  }

  // ---- Tier-2 SM3 Long SO hooks ------------------------------------------
  void wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const {
    if (target_value == 0u) return;
    comm_detail::validate_sm3_wait_long_so_idx(sm3_long_so_idx, "native_comm::wait_long_so");
    merge_pending_wait(LongSoRef{comm_detail::kDcoreSmBases[3], 3u, sm3_long_so_idx, target_value});
  }

  HclSyncInfo record_long_so() const {
    HclSyncInfo info{};
    if (tpc_tracker.last_op_completed_on_tpc && tpc_tracker.last_done.valid()) {
      info.long_so_index = static_cast<uint64_t>(tpc_tracker.last_done.so_idx);
      info.target_value = tpc_tracker.last_done.target;
      info.cp_handle = nullptr;
      return info;
    }
    info.long_so_index = static_cast<uint64_t>(comm_long_so_idx);
    info.target_value = long_so_target;
    info.cp_handle = nullptr;
    return info;
  }

  void synchronize(uint64_t timeout_us = kWaitTimeoutUs) const {
    if (comm.pi != comm.submitted_pi) comm.submit();
    const bool skip_comm_wait =
        tpc_tracker.last_op_completed_on_tpc && tpc_tracker.last_done.valid();
    std::array<comm_detail::PendingTpcRef, comm_detail::PendingTpcTracker::kMaxEntries> rem{};
    const size_t n_rem = tpc_tracker.collect_all_and_clear(rem.data());
    if (!skip_comm_wait) {
      wait_comm_target(long_so_target, timeout_us);
    }
    for (size_t i = 0u; i < n_rem; ++i) {
      wait_sm3_long_so_ref(from_tpc_ref(rem[i]), timeout_us);
    }
    clear_local_async_tail();
    reap_completed_rounds();
  }

  bool poll_token(const CommToken& tok) const noexcept {
    if (!tok.valid()) return true;
    if (!comm_detail::is_valid_sm3_wait_long_so_idx(tok.sm3_long_so_idx)) return false;
    const uint64_t ceil_val = known_sm3_ceiling(tok.sm3_long_so_idx, tok.target_value);
    return read_sm3_long_so_fast(tok.sm3_long_so_idx, ceil_val) >= tok.target_value;
  }

  void wait_token_host(const CommToken& tok, uint64_t timeout_us) const {
    if (!tok.valid()) return;
    comm_detail::validate_sm3_wait_long_so_idx(tok.sm3_long_so_idx,
                                               "native_comm::wait_token_host");
    if (tok.sm3_long_so_idx == comm_long_so_idx) {
      wait_comm_target(tok.target_value, timeout_us);
      if (tok.target_value >= long_so_target) clear_local_async_tail();
      return;
    }
    const uint64_t ceil_val = known_sm3_ceiling(tok.sm3_long_so_idx, tok.target_value);
    if (read_sm3_long_so_fast(tok.sm3_long_so_idx, ceil_val) >= tok.target_value) return;
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0u;
    for (;;) {
      const uint64_t cur = read_sm3_long_so_fast(tok.sm3_long_so_idx, ceil_val);
      if (cur >= tok.target_value) return;
      if (++spins < 1024u) {
        cpu_relax();
      } else {
        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0)
                .count());
        if (us >= timeout_us) {
          throw std::runtime_error(
              "native_comm::wait_token_host: timed out waiting for SM3 Long SO " +
              std::to_string(tok.sm3_long_so_idx) + " >= " + std::to_string(tok.target_value) +
              " (current=" + std::to_string(cur) + ")");
        }
        std::this_thread::yield();
      }
    }
  }

  // ---- P1: 1-RTT Tier-2 Async Direct-Inbox + TPC VPU BF16 all-reduce (<= 128 KiB) ----
  bool try_all_reduce_inbox_bf16(DirectRuntime& rt, uint64_t send_addr, uint64_t recv_addr,
                                 size_t count, uint64_t wait_sm3_target,
                                 bool async_chain = true,
                                 uint64_t* out_tpc_done_seq = nullptr) const {
    if (!rt.hcl_bridge_enabled()) return false;
    if (count == 0u) return false;
    if (count > kSmallArMaxBytes / 2u) return false;
    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument("native_comm::try_all_reduce_inbox_bf16: null device address");
    }
    const size_t bytes = count * 2u;

    // The producer of `send_addr` is the Direct runtime's own SM3 Long SO.
    if (wait_sm3_target > 0u) {
      merge_pending_wait(LongSoRef{comm_detail::kDcoreSmBases[3], 3u, rt.hcl_out_long_so(),
                                   wait_sm3_target});
    }

    const int max_l = (bytes <= kSmallArSingleLinkBytes) ? 1 : 3;
    size_t off[3]{}, len[3]{};
    const int nl = comm_detail::stripe_bytes(bytes, max_l, off, len);
    const uint32_t wqes_per_peer = static_cast<uint32_t>(nl);

    const size_t slot = next_slot();
    last_used_slot = static_cast<int32_t>(slot);
    ++seq;
    ag_epoch.note_other_alltoall(seq);
    reset_stage_rtr_streaks();

    // Lockstep RTR once every 7 rounds across 8 slots (proving every peer's prior TPC
    // reductions finished before any inbox slot wraps around; 0 host stalls, 0 WAR races!).
    const bool need_rtr = (inbox_rounds_since_rtr >= kInboxRtrInterval);

    std::array<std::array<uint32_t, 6>, kMaxWorldSize> need{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      if (need_rtr) need[p][0] += 1u;
      for (int l = 0; l < nl; ++l) need[p][static_cast<size_t>(l)] += 1u;
    }
    ensure_capacity(need);
    const uint32_t round_pi_start = comm.pi;
    const uint32_t round_edma_pi_start = edma.pi;

    const SobRef loc_rtr = slot_sob(slot, 0u);
    const SobRef loc_p1 = slot_sob(slot, 1u);
    const uint32_t exp_rtr = world_size - 1u;
    const uint32_t exp_p1 = 2u * (world_size - 1u) * wqes_per_peer;

    dbs_p0.clear();
    dbs_p1.clear();
    if (need_rtr) {
      for (uint32_t step = 1u; step < world_size; ++step) {
        const uint32_t p = (rank + step) % world_size;
        write_wqe(peers[p].ctrl_link, rtr_dummy_buf.address(), peers[p].rtr_dummy_va, kRtrMsgBytes,
                  peers[p].rtr_sob_addr[slot], /*red_cfg=*/0u, /*local_ack_sob=*/0u, dbs_p0);
      }
    }
    for (uint32_t step = 1u; step < world_size; ++step) {
      const uint32_t p = (rank + step) % world_size;
      const uint32_t dst_row =
          static_cast<uint32_t>(slot * world_size) + comm_detail::peer_slot_for(p, rank);
      const uint64_t rva_base = peers[p].inbox_va + static_cast<uint64_t>(dst_row) * kInboxRowBytes;
      for (int l = 0; l < nl; ++l) {
        write_wqe(peers[p].links[static_cast<size_t>(l)], send_addr + off[l], rva_base + off[l],
                  static_cast<uint32_t>(len[l]), peers[p].p1_sob_addr[slot], /*red_cfg=*/0u,
                  loc_p1.mmio_addr(), dbs_p1);
      }
    }
    host_wqe_sfence();

    if (need_rtr) {
      merge_and_clear_last_tpc();
    } else {
      merge_tpc_hazards(send_addr, bytes, recv_addr, bytes, rt.hcl_out_long_so(), slot,
                        /*reuse_stage=*/false);
    }
    emit_frontier(comm, long_mon_comm, fence_dep);
    consume_pending_waits();
    flush_async_tail();
    if (need_rtr) {
      ring_dbs(comm, dbs_p0);
      emit_wait_gp_sob(comm, loc_rtr, gp_mon, static_cast<uint16_t>(exp_rtr), fence_rtr,
                       /*auto_dec=*/true);
      inbox_rounds_since_rtr = 0u;
    }
    ring_dbs(comm, dbs_p1);
    emit_wait_gp_sob(comm, loc_p1, gp_mon, static_cast<uint16_t>(exp_p1), fence_p1,
                     /*auto_dec=*/true);
    bump_comm_long_so();
    comm.submit();
    record_round(long_so_target, round_pi_start, need, round_edma_pi_start);
    const uint64_t target = long_so_target;

    // Cached in-card TPC reduction plan (one per sync slot; rebuilt when the
    // buffer pair, DirectRuntime, or element count changes). Host-wait any
    // previously submitted async plan in this slot before freeing its hbm_shared
    // code/meta buffers to prevent live ECB UAF on busy mme_attention0.
    const uint32_t slot_base = static_cast<uint32_t>(slot * world_size);
    InboxPlanKey& key = inbox_keys[slot];
    if (!key.valid || key.rt != &rt || key.send != send_addr || key.recv != recv_addr ||
        key.count != count || !inbox_plans[slot]) {
      if (inbox_plans[slot] && key.last_submit_seq > 0u) {
        wait_sm3_long_so_ref(
            LongSoRef{comm_detail::kDcoreSmBases[3], 3u, key.last_submit_so, key.last_submit_seq});
      }
      inbox_plans[slot].reset();
      key.last_submit_seq = 0u;
      const uint64_t isa = rt.load_tpc_elf(
          g2m::resolve_tpc_obj_dir({}, "g2m_comm_inbox_reduce_bf16_gaudi2.o") +
          "/g2m_comm_inbox_reduce_bf16_gaudi2.o");
      auto plan = std::make_unique<DirectPlan>(rt);
      const uint32_t cols = static_cast<uint32_t>(count);
      const uint32_t inbox_rows = 8u * world_size;
      DirectTpcTensor tensors[3] = {
          DirectTpcTensor{send_addr, DType::BF16, 2u, {cols, 1u, 1u, 1u, 1u}, {0u, 0u, 0u, 0u, 0u},
                          0u},
          DirectTpcTensor{inbox_buf.address(), DType::BF16, 2u,
                          {kInboxRowElems, inbox_rows, 1u, 1u, 1u}, {0u, 0u, 0u, 0u, 0u}, 0u},
          DirectTpcTensor{recv_addr, DType::BF16, 2u, {cols, 1u, 1u, 1u, 1u}, {0u, 0u, 0u, 0u, 0u},
                          0u},
      };
      const uint32_t srfs[3] = {world_size, rank, slot_base};
      const uint32_t n_tiles = (cols + 127u) / 128u;
      plan->add_tpc_grid(isa, tensors, srfs, {n_tiles, 1u, 1u, 1u, 1u}, /*split_dim=*/0u,
                         /*tpcs=*/24u, /*wait_sob=*/-1, /*wait_target=*/0u, /*sig_sob=*/-1);
      plan->prepare();
      inbox_plans[slot] = std::move(plan);
      key.valid = true;
      key.rt = &rt;
      key.send = send_addr;
      key.recv = recv_addr;
      key.count = count;
    }

    ++stats.ar_inbox_tpc_fast_calls;
    ++inbox_rounds_since_rtr;
    if (async_chain) {
      uint64_t tpc_done_seq = 0u;
      rt.submit_plan_after_hcl(comm_long_so_idx, target, *inbox_plans[slot],
                               /*signal_host=*/false, &tpc_done_seq, /*also_fence63=*/true);
      key.last_submit_so = rt.hcl_out_long_so();
      key.last_submit_seq = tpc_done_seq;
      const LongSoRef tpc_ref{comm_detail::kDcoreSmBases[3], 3u, rt.hcl_out_long_so(), tpc_done_seq};
      tpc_tracker.record_inbox(slot, to_tpc_ref(tpc_ref), send_addr, bytes, recv_addr, bytes);
      if (out_tpc_done_seq) *out_tpc_done_seq = tpc_done_seq;
      reap_completed_rounds();
      return true;
    }
    rt.submit_plan_after_hcl(comm_long_so_idx, target, *inbox_plans[slot], /*signal_host=*/true);
    rt.wait_host_credits(1);
    key.last_submit_seq = 0u;
    ++stats.host_credit_stalls;
    tpc_tracker.mark_non_tpc_op();
    reap_completed_rounds();
    return true;
  }

  // ---- buffer registration -------------------------------------------------
  void register_buffer(uint64_t dev_addr, size_t bytes) {
    if (dev_addr == 0u || bytes == 0u) {
      throw std::invalid_argument(
          "native_comm::register_buffer: dev_addr and bytes must be non-zero");
    }
    RegBufExchange mine{};
    mine.dev_addr = dev_addr;
    mine.bytes = static_cast<uint64_t>(bytes);
    std::array<RegBufExchange, kMaxWorldSize> all{};
    oob_allgather_impl(&mine, all.data(), sizeof(RegBufExchange));
    std::vector<uint64_t> peer_vas(static_cast<size_t>(world_size), 0u);
    for (uint32_t r = 0u; r < world_size; ++r) {
      if (all[r].bytes != static_cast<uint64_t>(bytes)) {
        throw std::invalid_argument(
            "native_comm::register_buffer: mismatched buffer sizes across ranks (" +
            std::to_string(bytes) + " vs " + std::to_string(all[r].bytes) + ")");
      }
      if (all[r].dev_addr == 0u) {
        throw std::invalid_argument("native_comm::register_buffer: peer passed a null device address");
      }
      peer_vas[r] = all[r].dev_addr;
    }
    reg_table.register_entry(dev_addr, bytes, std::move(peer_vas));
  }

  void unregister_buffer(uint64_t dev_addr) {
    synchronize();
    reg_table.unregister_entry(dev_addr);
  }
};

// =============================================================================
// Impl construction / destruction
// =============================================================================
GaudiRtCommBackend::Impl::Impl(const Device& a_dev, ShmCoord& a_coord, int a_rank,
                               int a_world_size, int a_tier, int a_group_id, const CommOptions& opts)
    : dev(&a_dev), coord(&a_coord), group_id(a_group_id) {
  // ---- 1. Pure host-side fail-closed validation (no OOB / IB / SCAL yet) ----
  if (a_world_size < 2 || a_world_size > static_cast<int>(kMaxWorldSize)) {
    throw std::invalid_argument(
        "native_comm: world_size must be in [2, 8] for same-node HLS2 scale-up (got " +
        std::to_string(a_world_size) + ")");
  }
  if (a_rank < 0 || a_rank >= a_world_size) {
    throw std::invalid_argument("native_comm: rank out of [0, world_size)");
  }
  rank = static_cast<uint32_t>(a_rank);
  world_size = static_cast<uint32_t>(a_world_size);
  // 1 MiB/bank x K=4 ring x W rows: 16 MiB on 4c, 32 MiB on 8c (well within ~273 MiB HBM savings).
  red_stage_chunk_bytes = 1u * 1024u * 1024u;
  allowed_mask = opts.allowed_card_mask;
  allow_all = opts.allow_all_modules;
  use_db_coalesce = !opts.disable_db_coalesce;
  use_lbw_burst_db = !opts.disable_lbw_burst_db;
  use_dual_qp = true;
  use_rmw_stagger = !opts.disable_rmw_stagger;
  use_edma_self_copy = !opts.disable_edma_self_copy;
  enable_fp32_hw_rmw = opts.enable_fp32_hw_rmw;
  tier = std::min(std::max(a_tier, 1), 2);

  comm_detail::validate_allowed_card_mask(opts.allowed_card_mask, opts.allow_all_modules);

  my_mod = dev->info().module_id;
  if (my_mod >= kMaxWorldSize) {
    throw std::invalid_argument("native_comm: local module_id " + std::to_string(my_mod) +
                                " is outside the 8-module HLS2 scale-up domain [0..7]");
  }
  if ((opts.allowed_card_mask & (1u << my_mod)) == 0u) {
    throw std::invalid_argument("native_comm: local module_id " + std::to_string(my_mod) +
                                " is not permitted by allowed_card_mask");
  }

  // ---- 2. SCAL handle from the device fd ----------------------------------
  synDeviceInfoV2 dinfo{};
  check(synDeviceGetInfoV2(dev->id(), &dinfo), "native_comm synDeviceGetInfoV2");
  core_fd = static_cast<int>(dinfo.fd);
  if (scal_get_handle_from_fd(core_fd, &scal) != SCAL_SUCCESS || !scal) {
    throw std::runtime_error("native_comm: scal_get_handle_from_fd failed (fd=" +
                             std::to_string(core_fd) + ")");
  }
  if (scal_get_pool_handle_by_name(scal, "host_shared", &host_pool) != SCAL_SUCCESS || !host_pool) {
    throw std::runtime_error("native_comm: SCAL pool 'host_shared' not found");
  }

  // ---- 3. Acquire refcounted HblTransport (H2b subset mask reuse + S1) ----
  transport = &comm_detail::acquire_process_hbl_transport(core_fd, my_mod,
                                                          opts.allowed_card_mask,
                                                          opts.allow_all_modules);
  transport_acquired = true;

  try {
    // ---- 4. Module-ID + link health negotiation BEFORE creating QPs (H5) --
    const uint32_t my_healthy_mask =
        transport->query_active_hw_ports_mask() &
        ~static_cast<uint32_t>(opts.disabled_hw_ports_mask & 0xFFFFFFULL);
    TopoHealthPkt my_topo{};
    my_topo.module_id = my_mod;
    my_topo.healthy_hw_ports_mask = my_healthy_mask;
    std::array<TopoHealthPkt, kMaxWorldSize> all_topo{};
    oob_allgather_impl(&my_topo, all_topo.data(), sizeof(TopoHealthPkt));

    std::array<uint32_t, kMaxWorldSize> mods{};
    std::array<uint32_t, kMaxWorldSize> health_masks{};
    for (uint32_t r = 0u; r < world_size; ++r) {
      mods[r] = all_topo[r].module_id;
      health_masks[r] = all_topo[r].healthy_hw_ports_mask;
    }
    comm_detail::validate_comm_topology_mask(my_mod, mods.data(), world_size,
                                             opts.allowed_card_mask, opts.allow_all_modules);

    // ---- 5. Per-device comm slot + private scaleup_send (fallback scaleout_send) ARC stream --
    comm_idx = acquire_comm_slot(core_fd);
    has_comm_slot = true;
    const std::string su_name = "scaleup_send" + std::to_string(4u + comm_idx);
    try {
      comm.open(scal, su_name.c_str(), kCommCcbBytes,
                static_cast<uint8_t>(SCHED_SCALEUP_SEND_ARC_CMD_NOP), host_pool,
                /*pad_cmd_align=*/true, /*high_priority=*/false);
      comm_on_scaleup = true;
    } catch (const std::exception&) {
      comm.close();
      const std::string so_name = "scaleout_send" + std::to_string(4u + comm_idx);
      comm.open(scal, so_name.c_str(), kCommCcbBytes,
                static_cast<uint8_t>(SCHED_SCALEOUT_SEND_ARC_CMD_NOP), host_pool,
                /*pad_cmd_align=*/true, /*high_priority=*/false);
      comm_on_scaleup = false;
    }

    comm_detail::comm_fence_ids(comm_idx, fence_dep, fence_rtr, fence_p1, fence_p2);

    // ---- 6. Disjoint SM1 GP SOB / GP monitor / SM3 Long SO partitions -----
    scal_so_pool_info gp_sos{};
    if (!query_so_pool(scal, "network_gp_sos_3", gp_sos) || gp_sos.smIndex != 1u) {
      throw std::runtime_error("native_comm: SM1 SOB pool 'network_gp_sos_3' unavailable");
    }
    const uint32_t sob_off = comm_idx * comm_detail::kSobsPerComm;
    if (sob_off + comm_detail::kSobsPerComm > gp_sos.size) {
      throw std::runtime_error("native_comm: SM1 network_gp_sos_3 has insufficient room for " +
                               std::to_string(comm_detail::kSobsPerComm) + " SOBs");
    }
    const uint64_t sm1_base =
        (gp_sos.smBaseAddr != 0u) ? gp_sos.smBaseAddr : comm_detail::kDcoreSmBases[1];
    sob_base = SobRef{sm1_base, 1u, gp_sos.baseIdx + sob_off, 1u};
    d2d_sob = SobRef{sm1_base, 1u,
                     gp_sos.baseIdx + sob_off + comm_detail::kNumSyncSlots * comm_detail::kSobsPerSlot,
                     1u};

    scal_monitor_pool_info gp_mon_info{};
    bool have_gp_mon = query_mon_pool(scal, "network_gp_monitors_2", gp_mon_info);
    if (!have_gp_mon || gp_mon_info.smIndex != 1u) {
      have_gp_mon = query_mon_pool(scal, "network_gp_monitors_0", gp_mon_info);
    }
    if (!have_gp_mon || gp_mon_info.smIndex != 1u) {
      throw std::runtime_error("native_comm: SM1 GP monitor pool unavailable");
    }
    const uint32_t mon_off = (gp_mon_info.size >= 384u) ? 256u : 0u;
    const uint32_t mon_idx = gp_mon_info.baseIdx + mon_off + comm_idx;
    if (mon_idx + 1u > gp_mon_info.baseIdx + gp_mon_info.size) {
      throw std::runtime_error("native_comm: SM1 GP monitor pool exhausted");
    }
    const uint64_t sm1_mon_base =
        (gp_mon_info.smBaseAddr != 0u) ? gp_mon_info.smBaseAddr : comm_detail::kDcoreSmBases[1];
    gp_mon = MonRef{sm1_mon_base, 1u, mon_idx, 1u, 1u};

    scal_so_pool_info lso{};
    if (!query_so_pool(scal, "long_sos", lso) || lso.smIndex != 3u) {
      throw std::runtime_error("native_comm: SM3 Long SO pool 'long_sos' unavailable");
    }
    const uint32_t prefix = long_so_reserved_prefix(scal, lso);
    const uint32_t lso_base = align_up_u32(lso.baseIdx + prefix, kLongSoAlign);
    comm_long_so_idx = lso_base + comm_idx * kLongSoAlign;
    if (lso.size < comm_detail::kDirectLane1ReservedTailLongSos ||
        comm_long_so_idx + kLongSoAlign >
            lso.baseIdx + lso.size - comm_detail::kDirectLane1ReservedTailLongSos) {
      throw std::runtime_error("native_comm: SM3 'long_sos' has insufficient room for an 8-entry "
                               "comm Long SO partition (tail 8 SOs reserved for DirectRuntime Lane 1)");
    }
    scal_sm_info_t smi{};
    if (scal_get_sm_info(scal, 3u, &smi) != SCAL_SUCCESS || !smi.objs) {
      throw std::runtime_error("native_comm: SCAL SM3 objs are not mapped to user space");
    }
    sm3_objs = smi.objs;
    for (uint32_t k = 1u; k < 4u; ++k) {
      scal_write_mapped_reg(&sm3_objs[comm_long_so_idx + k],
                            comm_detail::encode_sob_set(0u, /*is_long=*/false));
    }
    scal_write_mapped_reg(&sm3_objs[comm_long_so_idx + 0u],
                          comm_detail::encode_sob_set(0u, /*is_long=*/true));

    scal_monitor_pool_info lmon_info{};
    bool have_lmon = false;
    static constexpr const char* kLongMonNames[4] = {"network_long_monitors_3",
                                                     "network_long_monitors_2",
                                                     "network_long_monitors_1",
                                                     "network_long_monitors_0"};
    for (const char* nm : kLongMonNames) {
      if (query_mon_pool(scal, nm, lmon_info) && lmon_info.smIndex == 3u) {
        have_lmon = true;
        break;
      }
    }
    if (!have_lmon) {
      throw std::runtime_error("native_comm: SM3 Long monitor pool unavailable");
    }
    long_mon_comm = align_up_u32(lmon_info.baseIdx, kLongMonAlign) +
                    comm_idx * kLongMonPerStream;
    if (long_mon_comm + kLongMonPerStream > lmon_info.baseIdx + lmon_info.size) {
      throw std::runtime_error("native_comm: SM3 Long monitor pool exhausted");
    }

    scal_so_pool_info wa_info{};
    if (query_so_pool(scal, "sos_pool_long_monitor_wa", wa_info)) {
      const uint64_t wa_base =
          (wa_info.smBaseAddr != 0u) ? wa_info.smBaseAddr : comm_detail::kDcoreSmBases[0];
      wa_sob_addr = wa_base + static_cast<uint64_t>(wa_info.baseIdx) * 4ULL;
    } else {
      wa_sob_addr = comm_detail::kDcoreSmBases[0] + static_cast<uint64_t>(comm_detail::kSw67146WaSob) * 4ULL;
    }

    // ---- 7. HLS2 QPs: 1..3 healthy scale-up links per peer + H3 usr_fifo --
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      PeerConn& pc = peers[p];
      pc.module_id = mods[p];
      uint32_t loc_ports[3]{}, peer_ports[3]{};
      pc.num_links = comm_detail::filter_healthy_hls2_links(
          my_mod, mods[p], my_healthy_mask, health_masks[p], loc_ports, peer_ports);
      if (pc.num_links <= 0) {
        throw std::runtime_error(
            "native_comm: zero healthy HLS2 scale-up links between module " +
            std::to_string(my_mod) + " and module " + std::to_string(mods[p]));
      }
      for (int l = 0; l < pc.num_links; ++l) {
        const uint32_t hw_port = loc_ports[l];
        comm_detail::validate_hls2_port_allowed(my_mod, hw_port, opts.allowed_card_mask);
        if (port_usr_fifos[hw_port].db_lbu == 0u) {
          port_usr_fifos[hw_port] = transport->alloc_port_usr_fifo(
              hw_port, !opts.disable_per_comm_usr_fifo, kQpWqSize);
        }
        transport->create_init_qp(pc.links[static_cast<size_t>(l)], hw_port, kQpWqSize,
                                  port_usr_fifos[hw_port].db_lbu);
        transport->create_init_qp(pc.links_b[static_cast<size_t>(l)], hw_port, kQpWqSize,
                                  port_usr_fifos[hw_port].db_lbu);
      }
      // Dedicated control QP on healthy port 0 for 16B RTR (avoids HoL blocking behind bulk P1/P2 data).
      transport->create_init_qp(pc.ctrl_link, loc_ports[0], kQpWqSize,
                                port_usr_fifos[loc_ports[0]].db_lbu);
    }

    // ---- 8. RTR dummy + 128 KiB inbox ring (8xW) + K=4 staging ring (4xWx1M) + SIRB --
    rtr_dummy_buf = DeviceBuffer(*dev, 256u);
    const uint64_t inbox_bytes =
        static_cast<uint64_t>(kInboxRowBytes) * static_cast<uint64_t>(world_size) *
        static_cast<uint64_t>(comm_detail::kNumSyncSlots);
    inbox_buf = DeviceBuffer(*dev, inbox_bytes);
    const uint64_t red_stage_bytes =
        static_cast<uint64_t>(kRedStageBanks) * static_cast<uint64_t>(red_stage_chunk_bytes) *
        static_cast<uint64_t>(world_size);
    red_stage_buf = DeviceBuffer(*dev, red_stage_bytes);
    red_fp32_buf = DeviceBuffer(*dev, static_cast<uint64_t>(red_stage_chunk_bytes) * 2u);
    red_zero_buf = DeviceBuffer(*dev, static_cast<uint64_t>(red_stage_chunk_bytes) * 2u);
    {
      Stream zero_stream(*dev);
      zero_stream.zero(rtr_dummy_buf, 0u, rtr_dummy_buf.size());
      zero_stream.zero(inbox_buf, 0u, inbox_buf.size());
      zero_stream.zero(red_stage_buf, 0u, red_stage_buf.size());
      zero_stream.zero(red_fp32_buf, 0u, red_fp32_buf.size());
      zero_stream.zero(red_zero_buf, 0u, red_zero_buf.size());
      zero_stream.synchronize();
    }

    // ---- 9. Reset all 25 GP SOBs + EDMA SOBs & probe network_edma_0 (+ SIBO_OPS_V3) --
    for (uint32_t i = 0u; i < comm_detail::kSobsPerComm; ++i) {
      comm.lbw(sob_base.mmio_addr(i), comm_detail::encode_sob_set(0u, /*is_long=*/false));
    }
    if ((216u + comm_idx < gp_sos.size) && (mon_off + 8u + comm_idx < gp_mon_info.size)) {
      edma_go_sob = SobRef{sm1_base, 1u, gp_sos.baseIdx + 200u + comm_idx, 1u};
      edma_done_sob = SobRef{sm1_base, 1u, gp_sos.baseIdx + 208u + comm_idx, 1u};
      edma_step_sob = SobRef{sm1_base, 1u, gp_sos.baseIdx + 216u + comm_idx, 1u};
      edma_mon = MonRef{sm1_mon_base, 1u, gp_mon_info.baseIdx + mon_off + 8u + comm_idx, 1u, 1u};
      edma_fence = 32u + comm_idx;
      comm.lbw(edma_go_sob.mmio_addr(), comm_detail::encode_sob_set(0u, /*is_long=*/false));
      comm.lbw(edma_done_sob.mmio_addr(), comm_detail::encode_sob_set(0u, /*is_long=*/false));
      comm.lbw(edma_step_sob.mmio_addr(), comm_detail::encode_sob_set(0u, /*is_long=*/false));
    }
    bump_comm_long_so();  // long_so_target = 1
    comm.submit();
    wait_comm_target(long_so_target);

    auto probe_edma_signals = [&]() -> uint32_t {
      scal_sm_info_t sm1{};
      if (scal_get_sm_info(scal, 1u, &sm1) != SCAL_SUCCESS || !sm1.objs) return 0u;
      const auto t0 = std::chrono::steady_clock::now();
      for (;;) {
        const uint32_t v = scal_read_mapped_reg(&sm1.objs[edma_done_sob.so_idx]) & 0x7FFFu;
        if (v >= 1u) {
          const auto settle_t0 = std::chrono::steady_clock::now();
          while (std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - settle_t0)
                     .count() < 500) {
            cpu_relax();
          }
          const uint32_t sigs = scal_read_mapped_reg(&sm1.objs[edma_done_sob.so_idx]) & 0x7FFFu;
          scal_write_mapped_reg(&sm1.objs[edma_done_sob.so_idx],
                                comm_detail::encode_sob_set(0u, /*is_long=*/false));
          return sigs;
        }
        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0)
                .count());
        if (us >= 50'000ULL) return 0u;
        cpu_relax();
      }
    };

    bool local_sibo_ok = false;
    if (comm_on_scaleup && edma_done_sob.valid() && edma_step_sob.valid()) {
      emit_edma_lin_copy(rtr_dummy_buf.address(), rtr_dummy_buf.address() + 128u, 128u);
      comm.submit();
      const uint32_t signals = probe_edma_signals();
      if (signals >= 1u) {
        edma_signals_per_cmd = signals;
        edma_ready = true;
        // Claim per-device SIBO global context (primary Comm only; sub-comms stay 0 B SIRB).
        sibo_owned = try_acquire_sibo_owner(core_fd, this);
        if (sibo_owned) {
          // FP32 SIBO_OPS_V3 uses wide_accumulation=0 (no 16->32 widening): 3 EDMAs x 1 MiB = 3 MiB.
          red_sirb_buf = DeviceBuffer(*dev, 3u * static_cast<uint64_t>(red_stage_chunk_bytes));
          {
            Stream sirb_zero(*dev);
            sirb_zero.zero(red_sirb_buf, 0u, red_sirb_buf.size());
            sirb_zero.synchronize();
          }
          struct __attribute__((aligned(4), packed)) UpdSiboCmd {
            sched_arc_cmd_nic_edma_ops_t hdr;
            arc_cmd_update_edma_nic_ctxt_v3_t upd;
            uint32_t data[18];
          };
          edma_nic_glbl_ctxt_v3_t ctxt{};
          ctxt.sib_base_addr[0] = inbox_buf.address();
          ctxt.sib_base_addr[1] = red_stage_buf.address();
          ctxt.sibo_rank_stride[0] = static_cast<uint32_t>(kInboxRowBytes);
          ctxt.sibo_rank_stride[1] = static_cast<uint32_t>(red_stage_chunk_bytes);
          ctxt.sirb_base_addr = red_sirb_buf.address();
          ctxt.sirb_size = static_cast<uint32_t>(red_stage_chunk_bytes);
          const uint64_t gp_pool_base_mmio =
              sm1_base + static_cast<uint64_t>(gp_sos.baseIdx) * 4ULL;
          const uint32_t comp_base =
              0xF8000000u | (comm_detail::to_lbu_addr(gp_pool_base_mmio) & 0x7FFFFFFu);
          for (uint32_t ci = 0u; ci < EDMA_NIC_COMP_CFG_MAX; ++ci) {
            ctxt.comp_cfg[ci] = comp_base;
          }
          UpdSiboCmd ucmd{};
          ucmd.hdr.opcode = SCHED_SCALEUP_SEND_ARC_CMD_NIC_EDMA_OPS;
          ucmd.hdr.engine_group_type = SCAL_EDMA_NETWORK_SCALE_UP_SEND_GROUP0;
          ucmd.hdr.cmd_size = static_cast<uint32_t>(sizeof(UpdSiboCmd));
          ucmd.upd.opcode = NIC_EDMA_CMD_UPDATE_GLBL_CTXT_V3;
          ucmd.upd.update_bitmap = (1u << 18) - 1u;
          ucmd.upd.num_dwords = 18u;
          ucmd.upd.sob_address =
              comm_detail::to_lbu_addr(edma_done_sob.mmio_addr()) & 0x7FFFFFFu;
          std::memcpy(ucmd.data, ctxt.raw_dwords,
                      static_cast<size_t>(EDMA_NIC_MAX_DWORDS_IN_CTXT_V3) * sizeof(uint32_t));
          ucmd.data[17] = 1u;  // no_of_fragments = 1
          comm.push_cmd(&ucmd, static_cast<uint32_t>(sizeof(UpdSiboCmd)));
          comm.submit();
          const uint32_t usigs = probe_edma_signals();
          if (usigs >= 1u) {
            sibo_done_sob_rel_idx = 208u + comm_idx;
            local_sibo_ok = true;
          } else {
            release_sibo_owner(core_fd, this);
            sibo_owned = false;
            red_sirb_buf = DeviceBuffer{};
          }
        }
        if (rank == 0u) {
          std::fprintf(stderr,
                       "[native_comm] info: scaleup_send direct network_edma_0 ok "
                       "(comm_idx=%u signals=%u sibo=%d dual_qp=1)\n",
                       comm_idx, edma_signals_per_cmd, local_sibo_ok ? 1 : 0);
        }
      } else {
        // Fail-closed: if scaleup_send cannot reach network_edma_0, switch back to scaleout_send.
        comm.close();
        gp_mon_cache.invalidate();
        long_mon_comm_cache.invalidate();
        const std::string so_name = "scaleout_send" + std::to_string(4u + comm_idx);
        comm.open(scal, so_name.c_str(), kCommCcbBytes,
                  static_cast<uint8_t>(SCHED_SCALEOUT_SEND_ARC_CMD_NOP), host_pool,
                  /*pad_cmd_align=*/true, /*high_priority=*/false);
        comm_on_scaleup = false;
      }
    }

    if (!comm_on_scaleup && edma_go_sob.valid() && edma_done_sob.valid() && edma_mon.valid()) {
      try {
        const std::string edma_name =
            "network_garbage_collector_and_reduction" + std::to_string(4u + comm_idx);
        edma.open(scal, edma_name.c_str(), kEdmaCcbBytes,
                  static_cast<uint8_t>(SCHED_GC_REDUCTION_ARC_CMD_NOP), host_pool,
                  /*pad_cmd_align=*/true, /*high_priority=*/false);
        emit_edma_lin_copy(rtr_dummy_buf.address(), rtr_dummy_buf.address() + 128u, 128u);
        edma.submit();
        const uint32_t signals = probe_edma_signals();
        if (signals >= 1u) {
          edma_signals_per_cmd = signals;
          edma_ready = true;
          if (rank == 0u) {
            std::fprintf(stderr,
                         "[native_comm] info: network_edma_0 probe ok (comm_idx=%u signals=%u)\n",
                         comm_idx, edma_signals_per_cmd);
          }
        } else {
          if (rank == 0u) {
            std::fprintf(stderr,
                         "[native_comm] info: network_edma_0 probe timed out (comm_idx=%u); "
                         "falling back to PDMA_0\n",
                         comm_idx);
          }
          edma.close();
        }
      } catch (const std::exception& ex) {
        if (rank == 0u) {
          std::fprintf(stderr,
                       "[native_comm] info: network_edma_0 unavailable (comm_idx=%u, %s); "
                       "falling back to PDMA_0\n",
                       comm_idx, ex.what());
        }
        edma.close();
      }
    }

    // ---- 10. Handshake: QP numbers, dummy/inbox VAs, SOB addresses --------
    HandshakePacket my_hs{};
    my_hs.rank = rank;
    my_hs.module_id = my_mod;
    my_hs.healthy_hw_ports_mask = my_healthy_mask;
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      for (int l = 0; l < peers[p].num_links; ++l) {
        my_hs.qpn[p][l] = peers[p].links[static_cast<size_t>(l)].local_qpn;
        my_hs.qpn_b[p][l] = peers[p].links_b[static_cast<size_t>(l)].local_qpn;
      }
      my_hs.ctrl_qpn[p] = peers[p].ctrl_link.local_qpn;
    }
    my_hs.rtr_dummy_va = rtr_dummy_buf.address();
    my_hs.inbox_va = inbox_buf.address();
    my_hs.red_stage_va = red_stage_buf.address();
    for (size_t s = 0; s < comm_detail::kNumSyncSlots; ++s) {
      my_hs.rtr_sob_addr[s] = slot_sob(s, 0u).mmio_addr();
      my_hs.p1_sob_addr[s] = slot_sob(s, 1u).mmio_addr();
      my_hs.p2_sob_addr[s] = slot_sob(s, 2u).mmio_addr();
    }

    std::string created_shm_path;
    if (rank == 0u) {
      static std::atomic<uint64_t> g_shm_seq{1};
      const uint64_t seq_id = g_shm_seq.fetch_add(1u, std::memory_order_relaxed);
      const uint64_t ts = static_cast<uint64_t>(
          std::chrono::steady_clock::now().time_since_epoch().count());
      char path[64]{};
      std::snprintf(path, sizeof(path), "/dev/shm/g2m_nva_%d_%llu_%llu", static_cast<int>(::getpid()),
                    static_cast<unsigned long long>(seq_id),
                    static_cast<unsigned long long>(ts & 0xFFFFFull));
      const int sfd = ::open(path, O_CREAT | O_EXCL | O_RDWR, 0600);
      if (sfd >= 0) {
        if (::ftruncate(sfd, 4096) == 0) {
          void* p = ::mmap(nullptr, 4096u, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
          if (p != MAP_FAILED) {
            std::memset(p, 0, 4096u);
            shm_page = static_cast<ShmVaPage*>(p);
            const size_t plen = std::min(std::strlen(path), sizeof(my_hs.shm_path) - 1u);
            std::memcpy(my_hs.shm_path, path, plen);
            my_hs.shm_path[plen] = '\0';
            created_shm_path = path;
          }
        }
        ::close(sfd);
        if (!shm_page) ::unlink(path);
      }
    }

    std::array<HandshakePacket, kMaxWorldSize> all_hs{};
    oob_allgather_impl(&my_hs, all_hs.data(), sizeof(HandshakePacket));

    if (rank != 0u && all_hs[0].shm_path[0] != '\0') {
      char peer_path[65]{};
      std::memcpy(peer_path, all_hs[0].shm_path, 64u);
      peer_path[64] = '\0';
      const int sfd = ::open(peer_path, O_RDWR);
      if (sfd >= 0) {
        void* p = ::mmap(nullptr, 4096u, PROT_READ | PROT_WRITE, MAP_SHARED, sfd, 0);
        if (p != MAP_FAILED) shm_page = static_cast<ShmVaPage*>(p);
        ::close(sfd);
      }
    }
    uint8_t my_flags = ((shm_page != nullptr) ? 1u : 0u) | (local_sibo_ok ? 2u : 0u);
    std::array<uint8_t, kMaxWorldSize> all_flags{};
    oob_allgather_impl(&my_flags, all_flags.data(), sizeof(uint8_t));
    if (rank == 0u && !created_shm_path.empty()) {
      ::unlink(created_shm_path.c_str());
      created_shm_path.clear();
    }
    bool all_have_shm = true;
    bool all_have_sibo = true;
    for (uint32_t p = 0u; p < world_size; ++p) {
      if ((all_flags[p] & 1u) == 0u) all_have_shm = false;
      if ((all_flags[p] & 2u) == 0u) all_have_sibo = false;
    }
    if (!all_have_shm) {
      // Rank 0 could not create the page (or any peer could not map it): all ranks
      // unanimously fall back to OOB VA exchange so collective sync paths never diverge.
      if (shm_page) {
        ::munmap(shm_page, 4096u);
        shm_page = nullptr;
      }
      shm_epoch = 0u;
    }
    sibo_ready = all_have_sibo;
    if (!sibo_ready) {
      if (sibo_owned) {
        release_sibo_owner(core_fd, this);
        sibo_owned = false;
      }
      red_sirb_buf = DeviceBuffer{};
    }

    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      PeerConn& pc = peers[p];
      const HandshakePacket& peer_hs = all_hs[p];
      pc.rtr_dummy_va = peer_hs.rtr_dummy_va;
      pc.inbox_va = peer_hs.inbox_va;
      pc.red_stage_va = peer_hs.red_stage_va;
      for (size_t s = 0; s < comm_detail::kNumSyncSlots; ++s) {
        pc.rtr_sob_addr[s] = peer_hs.rtr_sob_addr[s];
        pc.p1_sob_addr[s] = peer_hs.p1_sob_addr[s];
        pc.p2_sob_addr[s] = peer_hs.p2_sob_addr[s];
      }
      for (int l = 0; l < pc.num_links; ++l) {
        transport->connect_qp_scaleup(pc.links[static_cast<size_t>(l)], peer_hs.qpn[rank][l]);
        transport->connect_qp_scaleup(pc.links_b[static_cast<size_t>(l)], peer_hs.qpn_b[rank][l]);
      }
      transport->connect_qp_scaleup(pc.ctrl_link, peer_hs.ctrl_qpn[rank]);
    }

    // ---- 11. H1 Post-RTS barrier before exposing communicator -------------
    uint8_t ready_byte = 1u;
    std::array<uint8_t, kMaxWorldSize> all_ready{};
    oob_allgather_impl(&ready_byte, all_ready.data(), sizeof(uint8_t));

    hw_chain_supported = true;
  } catch (...) {
    // Best-effort unwind of everything acquired so far; no work is in flight yet.
    if (transport) {
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) continue;
        for (int l = 0; l < peers[p].num_links; ++l) {
          if (peers[p].links[static_cast<size_t>(l)].local_qpn != 0u) {
            transport->destroy_qp(peers[p].links[static_cast<size_t>(l)]);
          }
          if (peers[p].links_b[static_cast<size_t>(l)].local_qpn != 0u) {
            transport->destroy_qp(peers[p].links_b[static_cast<size_t>(l)]);
          }
        }
        if (peers[p].ctrl_link.local_qpn != 0u) {
          transport->destroy_qp(peers[p].ctrl_link);
        }
      }
      for (auto& uf : port_usr_fifos) {
        transport->release_port_usr_fifo(uf);
      }
    }
    if (transport_acquired) {
      comm_detail::release_process_hbl_transport(core_fd, /*quarantined=*/false);
      transport_acquired = false;
      transport = nullptr;
    }
    if (comm.stream) comm.close();
    if (edma.stream) edma.close();
    if (shm_page) {
      ::munmap(shm_page, 4096u);
      shm_page = nullptr;
    }
    if (sibo_owned) {
      release_sibo_owner(core_fd, this);
      sibo_owned = false;
    }
    if (has_comm_slot) {
      release_comm_slot(core_fd, comm_idx);
      has_comm_slot = false;
    }
    throw;
  }
}

GaudiRtCommBackend::Impl::~Impl() {
  const uint64_t drain_timeout_us =
      (coord && coord->has_error()) ? 200'000ULL : kWaitTimeoutUs;
  bool clean = true;
  try {
    synchronize(drain_timeout_us);
  } catch (...) {
    clean = false;
  }
  if (!clean) {
    // Drain failed (e.g. a peer timed out): never destroy QPs, usr_fifos, CCB rings
    // or the SMEM page that in-flight hardware may still reference. Quarantine them
    // for the lifetime of the process; the comm slot stays reserved.
    quarantined = true;
    if (transport_acquired) {
      comm_detail::release_process_hbl_transport(core_fd, /*quarantined=*/true);
      transport_acquired = false;
      transport = nullptr;
    }
    return;
  }
  if (clean) {
    tpc_plan_cache.clear();
    for (auto& p : inbox_plans) p.reset();
  }
  if (transport) {
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      for (int l = 0; l < peers[p].num_links; ++l) {
        transport->destroy_qp(peers[p].links[static_cast<size_t>(l)]);
        transport->destroy_qp(peers[p].links_b[static_cast<size_t>(l)]);
      }
      transport->destroy_qp(peers[p].ctrl_link);
    }
    for (auto& uf : port_usr_fifos) {
      transport->release_port_usr_fifo(uf);
    }
  }
  if (transport_acquired) {
    comm_detail::release_process_hbl_transport(core_fd, /*quarantined=*/false);
    transport_acquired = false;
    transport = nullptr;
  }
  if (comm.stream) comm.close();
  if (edma.stream) edma.close();
  if (shm_page) {
    ::munmap(shm_page, 4096u);
    shm_page = nullptr;
  }
  if (sibo_owned) {
    release_sibo_owner(core_fd, this);
    sibo_owned = false;
  }
  if (has_comm_slot) {
    release_comm_slot(core_fd, comm_idx);
    has_comm_slot = false;
  }
}

// =============================================================================
// GaudiRtCommBackend public surface
// =============================================================================
GaudiRtCommBackend::GaudiRtCommBackend(const Device& dev, ShmCoord& coord, int rank, int world_size,
                                       int requested_tier, int group_id, const CommOptions& opts)
    : impl_(std::make_unique<Impl>(dev, coord, rank, world_size, requested_tier, group_id, opts)) {}

GaudiRtCommBackend::~GaudiRtCommBackend() = default;

CommBackendKind GaudiRtCommBackend::kind() const noexcept { return CommBackendKind::Native; }
int GaudiRtCommBackend::rank() const noexcept { return static_cast<int>(impl_->rank); }
int GaudiRtCommBackend::world_size() const noexcept { return static_cast<int>(impl_->world_size); }
int GaudiRtCommBackend::tier() const noexcept { return impl_->tier; }
bool GaudiRtCommBackend::hw_chain_supported() const noexcept { return impl_->hw_chain_supported; }

void GaudiRtCommBackend::all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count,
                                    hcclDataType_t dtype) const {
  impl_->all_gather(send_addr, recv_addr, send_count, dtype, /*allow_rtr_elision=*/false);
}

void GaudiRtCommBackend::reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                                        hcclDataType_t dtype, hcclRedOp_t op) const {
  impl_->reduce_scatter(send_addr, recv_addr, recv_count, dtype, op);
}

void GaudiRtCommBackend::broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                   hcclDataType_t dtype, int root) const {
  impl_->broadcast(send_addr, recv_addr, count, dtype, root);
}

void GaudiRtCommBackend::reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                hcclDataType_t dtype, int root, hcclRedOp_t op) const {
  impl_->reduce(send_addr, recv_addr, count, dtype, root, op);
}

void GaudiRtCommBackend::all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                    hcclDataType_t dtype, hcclRedOp_t op) const {
  impl_->all_reduce(send_addr, recv_addr, count, dtype, op);
}

void GaudiRtCommBackend::send_recv_batch(const std::vector<P2pOp>& ops) const {
  impl_->send_recv_batch(ops);
}

void GaudiRtCommBackend::wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const {
  impl_->wait_long_so(sm3_long_so_idx, target_value);
}

HclSyncInfo GaudiRtCommBackend::record_long_so() const { return impl_->record_long_so(); }

void GaudiRtCommBackend::synchronize() const { impl_->synchronize(); }

// Host-WQE backend owns one scaleout_send ARC stream; Lane 1 is safely FIFO-multiplexed
// onto this stream while honestly reporting true hardware concurrency as 1.
uint32_t GaudiRtCommBackend::max_concurrent_lanes() const noexcept { return 1u; }

CommToken GaudiRtCommBackend::all_gather_async(uint64_t send_addr, uint64_t recv_addr,
                                               size_t send_count, hcclDataType_t dtype,
                                               const CommStreamDesc& desc) const {
  validate_comm_lane(desc.lane, "GaudiRtCommBackend::all_gather_async");
  if (desc.dep_target != 0u) {
    comm_detail::validate_sm3_wait_long_so_idx(desc.dep_sm3_long_so_idx,
                                               "GaudiRtCommBackend::all_gather_async");
  }
  if (send_count == 0u) {
    (void)dtype_bytes_checked(dtype, "native_comm::all_gather");
    return CommToken{0u, 0u, desc.lane};
  }
  comm_detail::ScopedVectorRollback rb(impl_->pending_waits);
  if (desc.dep_target != 0u) {
    impl_->wait_long_so(desc.dep_sm3_long_so_idx, desc.dep_target);
  }
  impl_->all_gather(send_addr, recv_addr, send_count, dtype, desc.allow_rtr_elision);
  rb.commit();
  return CommToken{impl_->comm_long_so_idx, impl_->long_so_target, desc.lane};
}

CommToken GaudiRtCommBackend::reduce_scatter_async(uint64_t send_addr, uint64_t recv_addr,
                                                   size_t recv_count, hcclDataType_t dtype,
                                                   hcclRedOp_t op,
                                                   const CommStreamDesc& desc) const {
  validate_comm_lane(desc.lane, "GaudiRtCommBackend::reduce_scatter_async");
  if (desc.dep_target != 0u) {
    comm_detail::validate_sm3_wait_long_so_idx(desc.dep_sm3_long_so_idx,
                                               "GaudiRtCommBackend::reduce_scatter_async");
  }
  if (recv_count == 0u) {
    (void)impl_->check_reduce_args("native_comm::reduce_scatter", dtype, op);
    return CommToken{0u, 0u, desc.lane};
  }
  comm_detail::ScopedVectorRollback rb(impl_->pending_waits);
  if (desc.dep_target != 0u) {
    impl_->wait_long_so(desc.dep_sm3_long_so_idx, desc.dep_target);
  }
  impl_->reduce_scatter(send_addr, recv_addr, recv_count, dtype, op);
  rb.commit();
  const HclSyncInfo info = impl_->record_long_so();
  return CommToken{static_cast<uint32_t>(info.long_so_index), info.target_value, desc.lane};
}

CommToken GaudiRtCommBackend::all_reduce_async(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                               hcclDataType_t dtype, hcclRedOp_t op,
                                               const CommStreamDesc& desc) const {
  validate_comm_lane(desc.lane, "GaudiRtCommBackend::all_reduce_async");
  if (desc.dep_target != 0u) {
    comm_detail::validate_sm3_wait_long_so_idx(desc.dep_sm3_long_so_idx,
                                               "GaudiRtCommBackend::all_reduce_async");
  }
  if (count == 0u) {
    (void)impl_->check_reduce_args("native_comm::all_reduce", dtype, op);
    return CommToken{0u, 0u, desc.lane};
  }
  comm_detail::ScopedVectorRollback rb(impl_->pending_waits);
  if (desc.dep_target != 0u) {
    impl_->wait_long_so(desc.dep_sm3_long_so_idx, desc.dep_target);
  }
  impl_->all_reduce(send_addr, recv_addr, count, dtype, op, desc.enable_slice_pipeline);
  rb.commit();
  const HclSyncInfo info = impl_->record_long_so();
  return CommToken{static_cast<uint32_t>(info.long_so_index), info.target_value, desc.lane};
}

bool GaudiRtCommBackend::poll_token(const CommToken& tok) const noexcept {
  if (tok.lane >= kMaxCommLanes) return false;
  return impl_->poll_token(tok);
}

void GaudiRtCommBackend::wait_token_host(const CommToken& tok, uint64_t timeout_us) const {
  validate_comm_lane(tok.lane, "GaudiRtCommBackend::wait_token_host");
  impl_->wait_token_host(tok, timeout_us);
}

void GaudiRtCommBackend::register_buffer(uint64_t dev_addr, size_t bytes) {
  impl_->register_buffer(dev_addr, bytes);
}

void GaudiRtCommBackend::unregister_buffer(uint64_t dev_addr) {
  impl_->unregister_buffer(dev_addr);
}

void GaudiRtCommBackend::attach_direct_runtime(DirectRuntime* rt) {
  impl_->attach_direct_runtime(rt);
}

CommStats GaudiRtCommBackend::comm_stats() const noexcept { return impl_->stats; }

bool GaudiRtCommBackend::try_all_reduce_inbox_bf16(DirectRuntime& rt, uint64_t send_addr,
                                                   uint64_t recv_addr, size_t count,
                                                   uint64_t wait_sm3_target,
                                                   bool async_chain,
                                                   uint64_t* out_tpc_done_seq) const {
  return impl_->try_all_reduce_inbox_bf16(rt, send_addr, recv_addr, count, wait_sm3_target,
                                          async_chain, out_tpc_done_seq);
}

std::unique_ptr<CommBackend> create_native_comm_backend(const Device& dev, ShmCoord& coord,
                                                        int rank, int world_size,
                                                        int requested_tier, int group_id,
                                                        const CommOptions& opts) {
  if (opts.native_transport == NativeTransportKind::HostWqe) {
    return std::make_unique<GaudiRtCommBackend>(dev, coord, rank, world_size, requested_tier,
                                                group_id, opts);
  }
  return std::make_unique<ScaleUpArcCommBackend>(dev, coord, rank, world_size, requested_tier,
                                                 group_id, opts);
}

}  // namespace g2m
