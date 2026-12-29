// SPDX-License-Identifier: Apache-2.0
// Bare-metal Gaudi2 collective backend over eng_nic_scale_up Hardware RDV
// (CommBackendKind::Native, NativeTransportKind::ScaleUpArc).
//
// Architecture
//   * Per-device refcounted ScaleUpArcDevice opens hbl_ib once per core_fd,
//     configures allowed HLS2 scale-up ports with HBLDV_MEM_DEVICE (kernel
//     pre-boot carveout -> 0.000 MiB user global_hbm delta) + SCRATCHPAD_7 BP
//     offset (G2-BUG-46), pre-allocates 8 slot-aligned (RECV_RDV, SEND_RDV)
//     QP pairs via deterministic xa_alloc IDs, and programs eng_nic_scale_up
//     glbl_ctxt v1/v2 (8 disjoint 64-SOB pools in SM1 network_gp_sos_{2,3}).
//   * Each communicator owns a disjoint comm_idx in [0..7]:
//       - private `scaleup_send{4+idx}` & `scaleup_receive{4+idx}` ARC streams
//       - private coll_ctxt RECV=idx / SEND=8+idx & sob_pool_index=idx
//       - 64-SOB SM1 ring + 64 pre-configured dual-write SM1 GP monitors
//         (payload 0: SM3 comm_long_so += 1; payload 1: SM1 SOB = 0)
//       - independent SM3 LongMonitors for send/recv + PendingTpcTracker
//   * Hardware RDV eliminates software Phase-0 RTR barriers and CPU WQE loops:
//       - AllGather (2B..32M): single hardware RDV broadcast straight into
//         recv_addr (+ parallel network_edma_0 self-copy on the same SM1 SOB
//         for out-of-place).
//       - ReduceScatter / AllReduce (<=128K inbox, >128K K=4 ring-buffered):
//         canonical ascending 0..W-1 FP32 reduction via 3-EDMA SIBO_OPS_V3
//         (eligible FP32) or 24-TPC mme_attention1 (BF16 + large/unaligned
//         FP32), with lazy LIN_OPS_V3 fallback when detached from DirectRuntime.

#include "scaleup_arc_comm_backend.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hlthunk.h>
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-enum-enum-conversion"
#endif
#include <infiniband/hbldv.h>
#include <infiniband/verbs.h>
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

#include "comm_protocol.hpp"
#include "scaleup_arc_protocol.hpp"

#include "gaudi2_direct/hcl/gaudi2_arc_sched_packets.h"
#include "gaudi2_direct/hcl/scal.h"

#include "g2m/direct_mme.hpp"

#ifndef HBL_IB_MTU_8192
#define HBL_IB_MTU_8192 6
#endif

namespace g2m {

namespace {

using comm_detail::LongSoRef;
using comm_detail::MonRef;
using comm_detail::ScaleUpArcResourcePlan;
using comm_detail::ScaleUpPoolGeometry;
using comm_detail::SobRef;

constexpr uint32_t kMaxWorldSize = 8u;
constexpr uint32_t kNumInboxSlots = comm_detail::kNumSyncSlots;  // 8
constexpr size_t kInboxRowBytes = 131072u;                       // 128 KiB/row
constexpr uint32_t kInboxRowElems = 65536u;                      // 65,536 BF16 elements
constexpr size_t kSmallArMaxBytes = 131072u;
constexpr uint32_t kRedStageBanks = 4u;
constexpr size_t kRedStageChunkBytes = 1u * 1024u * 1024u;
constexpr size_t kTpcReduceCacheCap = 64u;
constexpr uint32_t kSuCcbBytes = 512u * 1024u;
constexpr uint32_t kLongSoPrefixFloor = 128u;
constexpr uint32_t kLongSoAlign = 8u;
constexpr uint32_t kLongMonAlign = 4u;
constexpr uint32_t kSm3LongSoCount = 8192u;
constexpr uint64_t kWaitTimeoutUs = 10'000'000ULL;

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
                                ": unsupported hcclDataType_t for scaleup_arc backend");
  }
  return eb;
}

// -----------------------------------------------------------------------------
// Private SCAL ARC command-ring writer (scaleup_send / scaleup_receive)
// -----------------------------------------------------------------------------
struct SuArcCcb {
  scal_stream_handle_t stream = nullptr;
  scal_buffer_handle_t buf = nullptr;
  uint8_t* host = nullptr;
  uint32_t size = 0u;
  uint32_t pi = 0u;
  uint32_t submitted_pi = 0u;
  uint32_t cmd_align = 256u;
  uint32_t sub_align = 256u;
  uint8_t nop_opcode = 4u;
  uint8_t lbw_opcode = 1u;
  uint8_t fwait_opcode = 0u;
  uint64_t dccm_msg_q_addr = 0u;
  std::string name;
  // P1-5 #1: Host-side completed_pi backpressure guard preventing ring overwrite.
  comm_detail::CcbBackpressureRing bp{};
  const void* reclaim_ctx = nullptr;
  uint64_t (*poll_lso_fn)(const void*) = nullptr;
  void (*wait_submitted_lso_fn)(const void*, uint64_t) = nullptr;

  void set_reclaim_hooks(const void* ctx, uint64_t (*poll_fn)(const void*),
                         void (*wait_fn)(const void*, uint64_t)) noexcept {
    reclaim_ctx = ctx;
    poll_lso_fn = poll_fn;
    wait_submitted_lso_fn = wait_fn;
  }

  void note_submitted_lso(uint64_t lso_target) noexcept {
    bp.record_submit(lso_target, submitted_pi);
  }

  void retire_lso(uint64_t completed_lso) noexcept {
    bp.retire_up_to(completed_lso);
  }

  void ensure_room(uint32_t cmd_bytes) {
    if (!bp.needs_reclaim(pi, cmd_bytes)) return;
    if (poll_lso_fn && reclaim_ctx) {
      bp.retire_up_to(poll_lso_fn(reclaim_ctx));
    }
    if (!bp.needs_reclaim(pi, cmd_bytes)) return;
    const uint64_t target = bp.target_lso_to_free(pi, cmd_bytes);
    if (target > 0u && wait_submitted_lso_fn && reclaim_ctx) {
      wait_submitted_lso_fn(reclaim_ctx, target);
      if (poll_lso_fn) bp.retire_up_to(poll_lso_fn(reclaim_ctx));
      bp.retire_up_to(target);
    }
    if (bp.needs_reclaim(pi, cmd_bytes)) {
      throw std::runtime_error("scaleup_arc: CCB '" + name + "' (" + std::to_string(size) +
                               " B) backpressure exhausted (unretired=" +
                               std::to_string(bp.unretired_bytes(pi)) + " B, need=" +
                               std::to_string(bp.worst_case_need(cmd_bytes)) + " B)");
    }
  }

  void open(scal_handle_t scal, const char* stream_name, uint32_t ccb_bytes,
            uint8_t nop_op, uint8_t lbw_op, uint8_t fwait_op,
            scal_pool_handle_t host_pool, bool high_priority) {
    // P2-4: RAII rollback guarantees scal_free_buffer(buf) and clean reset on EVERY error exit.
    struct OpenRollback {
      SuArcCcb* self = nullptr;
      bool committed = false;
      ~OpenRollback() {
        if (!committed && self) self->close();
      }
    } rollback{this, false};

    close();
    name = stream_name;
    nop_opcode = nop_op;
    lbw_opcode = lbw_op;
    fwait_opcode = fwait_op;
    if (scal_get_stream_handle_by_name(scal, stream_name, &stream) != SCAL_SUCCESS || !stream) {
      throw std::runtime_error(std::string("scaleup_arc: SCAL stream '") + stream_name +
                               "' not found");
    }
    if (scal_allocate_aligned_buffer(host_pool, uint64_t(ccb_bytes), 4096u, &buf) != SCAL_SUCCESS ||
        !buf) {
      throw std::runtime_error(std::string("scaleup_arc: CCB allocation failed for '") +
                               stream_name + "'");
    }
    scal_buffer_info_t bi{};
    if (scal_buffer_get_info(buf, &bi) != SCAL_SUCCESS || !bi.host_address) {
      throw std::runtime_error(std::string("scaleup_arc: CCB info unavailable for '") +
                               stream_name + "'");
    }
    host = static_cast<uint8_t*>(bi.host_address);
    size = ccb_bytes;
    std::memset(host, 0, size);
    if (scal_stream_set_commands_buffer(stream, buf) != SCAL_SUCCESS) {
      throw std::runtime_error(std::string("scaleup_arc: set_commands_buffer failed for '") +
                               stream_name + "'");
    }
    if (high_priority) {
      (void)scal_stream_set_priority(stream, SCAL_HIGH_PRIORITY_STREAM);
    }
    struct {
      scal_stream_info_t info;
      unsigned char pad[512];
    } st{};
    if (scal_stream_get_info(stream, &st.info) != SCAL_SUCCESS) {
      throw std::runtime_error(std::string("scaleup_arc: get_info failed for '") + stream_name +
                               "'");
    }
    cmd_align = st.info.command_alignment ? st.info.command_alignment : 256u;
    sub_align = st.info.submission_alignment ? st.info.submission_alignment : 256u;
    pi = st.info.current_pi;
    submitted_pi = pi;
    bp.reset(size, cmd_align, sub_align, pi);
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
    rollback.committed = true;
  }

  void close() noexcept {
    if (buf) {
      (void)scal_free_buffer(buf);
      buf = nullptr;
    }
    host = nullptr;
    stream = nullptr;
    size = 0u;
    pi = 0u;
    submitted_pi = 0u;
    dccm_msg_q_addr = 0u;
    bp.reset(0u, 256u, 256u, 0u);
    reclaim_ctx = nullptr;
    poll_lso_fn = nullptr;
    wait_submitted_lso_fn = nullptr;
  }

  void write_nop_padding(uint32_t pad_bytes) {
    if (pad_bytes == 0u) return;
    if ((pad_bytes % 4u) != 0u) {
      throw std::runtime_error("scaleup_arc: CCB NOP padding must be 4-byte aligned");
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
      throw std::invalid_argument("scaleup_arc: invalid ARC CCB command size");
    }
    ensure_room(bytes);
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
    cmd.opcode = lbw_opcode;
    cmd.dst_addr = comm_detail::to_lbu_addr(mmio_addr);
    cmd.src_data = data;
    push_cmd(&cmd, sizeof(cmd));
  }

  void fence_wait(uint32_t fence_id, uint32_t target) {
    if (target == 0u || target > 63u) {
      throw std::invalid_argument("scaleup_arc: FENCE_WAIT target out of [1..63]");
    }
    sched_arc_cmd_fence_wait_t cmd{};
    cmd.opcode = fwait_opcode;
    cmd.fence_id = fence_id;
    cmd.target = target;
    push_cmd(&cmd, sizeof(cmd));
  }

  void submit() {
    if (pi == submitted_pi) return;
    const uint32_t align = std::max(cmd_align, sub_align);
    if (align > 1u) {
      const uint32_t rem = pi % align;
      if (rem != 0u) write_nop_padding(align - rem);
    }
    std::atomic_thread_fence(std::memory_order_release);
    const int rc = scal_stream_submit(stream, pi, sub_align);
    if (rc != SCAL_SUCCESS) {
      throw std::runtime_error("scaleup_arc: scal_stream_submit('" + name + "') failed rc=" +
                               std::to_string(rc));
    }
    submitted_pi = pi;
  }
};

// -----------------------------------------------------------------------------
// dlopen-only libibverbshl / libhbl wrapper (zero link dependencies)
// -----------------------------------------------------------------------------
struct HblRdvFns {
  struct ibv_device** (*get_list)(int*) = nullptr;
  void (*free_list)(struct ibv_device**) = nullptr;
  const char* (*dev_name)(struct ibv_device*) = nullptr;
  int (*close_dev)(struct ibv_context*) = nullptr;
  struct ibv_pd* (*alloc_pd)(struct ibv_context*) = nullptr;
  int (*dealloc_pd)(struct ibv_pd*) = nullptr;
  struct ibv_qp* (*create_qp)(struct ibv_pd*, struct ibv_qp_init_attr*) = nullptr;
  int (*destroy_qp)(struct ibv_qp*) = nullptr;
  int (*destroy_cq)(struct ibv_cq*) = nullptr;
  int (*query_port)(struct ibv_context*, uint8_t, struct ibv_port_attr*) = nullptr;
  struct ibv_context* (*dv_open)(struct ibv_device*, struct hbldv_ucontext_attr*) = nullptr;
  int (*dv_qdev)(struct ibv_context*, struct hbldv_device_attr*) = nullptr;
  int (*dv_port_ex)(struct ibv_context*, struct hbldv_port_ex_attr*) = nullptr;
  struct ibv_cq* (*dv_cq)(struct ibv_context*, int, struct ibv_comp_channel*, int,
                          struct hbldv_cq_attr*) = nullptr;
  int (*dv_mod_qp)(struct ibv_qp*, struct ibv_qp_attr*, int, struct hbldv_qp_attr*) = nullptr;
  int (*dv_qqp)(struct ibv_qp*, struct hbldv_query_qp_attr*) = nullptr;
  bool loaded = false;

  void ensure_loaded() {
    if (loaded) return;
    void* hi = ::dlopen("/opt/habanalabs/rdma-core/lib/libibverbshl.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!hi) hi = ::dlopen("libibverbshl.so.1", RTLD_NOW | RTLD_GLOBAL);
    void* hh = ::dlopen("/opt/habanalabs/rdma-core/lib/libhbl.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!hh) hh = ::dlopen("libhbl.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!hi || !hh) {
      throw std::runtime_error("scaleup_arc: dlopen libibverbshl.so.1 / libhbl.so.1 failed");
    }
    auto sym = [](void* h, const char* n) {
      void* p = ::dlsym(h, n);
      if (!p) throw std::runtime_error(std::string("scaleup_arc: missing RDMA symbol: ") + n);
      return p;
    };
    get_list = reinterpret_cast<decltype(get_list)>(sym(hi, "hlibv_get_device_list"));
    free_list = reinterpret_cast<decltype(free_list)>(sym(hi, "hlibv_free_device_list"));
    dev_name = reinterpret_cast<decltype(dev_name)>(sym(hi, "hlibv_get_device_name"));
    close_dev = reinterpret_cast<decltype(close_dev)>(sym(hi, "hlibv_close_device"));
    alloc_pd = reinterpret_cast<decltype(alloc_pd)>(sym(hi, "hlibv_alloc_pd"));
    dealloc_pd = reinterpret_cast<decltype(dealloc_pd)>(sym(hi, "hlibv_dealloc_pd"));
    create_qp = reinterpret_cast<decltype(create_qp)>(sym(hi, "hlibv_create_qp"));
    destroy_qp = reinterpret_cast<decltype(destroy_qp)>(sym(hi, "hlibv_destroy_qp"));
    destroy_cq = reinterpret_cast<decltype(destroy_cq)>(sym(hi, "hlibv_destroy_cq"));
    query_port = reinterpret_cast<decltype(query_port)>(sym(hi, "hlibv_query_port"));
    dv_open = reinterpret_cast<decltype(dv_open)>(sym(hh, "hbldv_open_device"));
    dv_qdev = reinterpret_cast<decltype(dv_qdev)>(sym(hh, "hbldv_query_device"));
    dv_port_ex = reinterpret_cast<decltype(dv_port_ex)>(sym(hh, "hbldv_set_port_ex"));
    dv_cq = reinterpret_cast<decltype(dv_cq)>(sym(hh, "hbldv_create_cq"));
    dv_mod_qp = reinterpret_cast<decltype(dv_mod_qp)>(sym(hh, "hbldv_modify_qp"));
    dv_qqp = reinterpret_cast<decltype(dv_qqp)>(sym(hh, "hbldv_query_qp"));
    loaded = true;
  }
};

std::string resolve_ib_dev_name(int core_fd) {
  char pci[64]{};
  if (hlthunk_get_pci_bus_id_from_fd(core_fd, pci, sizeof(pci)) != 0) {
    throw std::runtime_error("scaleup_arc: hlthunk_get_pci_bus_id_from_fd failed");
  }
  const std::string dir = std::string("/sys/bus/pci/devices/") + pci + "/infiniband";
  DIR* d = ::opendir(dir.c_str());
  if (!d) {
    throw std::runtime_error("scaleup_arc: cannot open " + dir);
  }
  std::string out;
  while (auto* e = ::readdir(d)) {
    if (e->d_name[0] != '.') {
      out = e->d_name;
      break;
    }
  }
  ::closedir(d);
  if (out.empty()) {
    throw std::runtime_error("scaleup_arc: no hbl IB device found in " + dir);
  }
  return out;
}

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

ScaleUpPoolGeometry query_scaleup_pool_geometry(scal_handle_t scal, uint64_t& out_sm1_base,
                                                uint64_t& out_sm3_base, uint64_t& out_wa_sob_addr) {
  scal_so_pool_info sos1{}, sos2{}, sos3{}, lso{};
  if (!query_so_pool(scal, "network_gp_sos_1", sos1) || sos1.smIndex != 1u ||
      !query_so_pool(scal, "network_gp_sos_2", sos2) || sos2.smIndex != 1u ||
      !query_so_pool(scal, "network_gp_sos_3", sos3) || sos3.smIndex != 1u) {
    throw std::runtime_error(
        "scaleup_arc: SM1 network_gp_sos_{1,2,3} pools unavailable");
  }
  scal_monitor_pool_info mon0{}, mon1{}, mon2{};
  if (!query_mon_pool(scal, "network_gp_monitors_0", mon0) || mon0.smIndex != 1u ||
      !query_mon_pool(scal, "network_gp_monitors_1", mon1) || mon1.smIndex != 1u ||
      !query_mon_pool(scal, "network_gp_monitors_2", mon2) || mon2.smIndex != 1u) {
    throw std::runtime_error(
        "scaleup_arc: SM1 network_gp_monitors_{0,1,2} pools unavailable");
  }
  if (mon0.baseIdx + mon0.size != mon1.baseIdx || mon1.baseIdx + mon1.size != mon2.baseIdx) {
    throw std::runtime_error(
        "scaleup_arc: SM1 network_gp_monitors_{0,1,2} pools must be contiguous");
  }
  if (!query_so_pool(scal, "long_sos", lso) || lso.smIndex != 3u) {
    throw std::runtime_error("scaleup_arc: SM3 long_sos pool unavailable");
  }
  scal_monitor_pool_info lmon{};
  bool have_lmon = false;
  static constexpr const char* kLongMonNames[4] = {"network_long_monitors_3",
                                                   "network_long_monitors_2",
                                                   "network_long_monitors_1",
                                                   "network_long_monitors_0"};
  for (const char* nm : kLongMonNames) {
    if (query_mon_pool(scal, nm, lmon) && lmon.smIndex == 3u && lmon.size >= 64u) {
      have_lmon = true;
      break;
    }
  }
  if (!have_lmon) {
    throw std::runtime_error("scaleup_arc: SM3 network_long_monitors pool unavailable");
  }
  out_sm1_base = sos1.smBaseAddr ? sos1.smBaseAddr : comm_detail::kDcoreSmBases[1];
  out_sm3_base = lso.smBaseAddr ? lso.smBaseAddr : comm_detail::kDcoreSmBases[3];
  scal_so_pool_info wa_info{};
  if (query_so_pool(scal, "sos_pool_long_monitor_wa", wa_info)) {
    const uint64_t wa_base =
        wa_info.smBaseAddr ? wa_info.smBaseAddr : comm_detail::kDcoreSmBases[0];
    out_wa_sob_addr = wa_base + static_cast<uint64_t>(wa_info.baseIdx) * 4ULL;
  } else {
    out_wa_sob_addr =
        comm_detail::kDcoreSmBases[0] + static_cast<uint64_t>(comm_detail::kSw67146WaSob) * 4ULL;
  }

  const uint32_t prefix = long_so_reserved_prefix(scal, lso);
  const uint32_t lso_usable = align_up_u32(lso.baseIdx + prefix, kLongSoAlign);
  const uint32_t lmon_base = align_up_u32(lmon.baseIdx, kLongMonAlign);
  const uint32_t lmon_end = lmon.baseIdx + lmon.size;

  ScaleUpPoolGeometry g{};
  g.sm1_helper_sos_base = sos1.baseIdx;
  g.sm1_helper_sos_size = sos1.size;
  g.sm1_ring_sos_lo_base = sos2.baseIdx;
  g.sm1_ring_sos_lo_size = sos2.size;
  g.sm1_ring_sos_hi_base = sos3.baseIdx;
  g.sm1_ring_sos_hi_size = sos3.size;
  g.sm1_mon_base = mon0.baseIdx;
  g.sm1_mon_total = mon0.size + mon1.size + mon2.size;
  g.sm3_lso_usable_base = lso_usable;
  g.sm3_lso_end = lso.baseIdx + lso.size;
  g.sm3_lmon_base = lmon_base;
  g.sm3_lmon_size = (lmon_end > lmon_base) ? (lmon_end - lmon_base) : 0u;
  return g;
}

// -----------------------------------------------------------------------------
// Per-device (keyed by core_fd) refcounted ScaleUpArcDevice singleton
// Owns: ibv_context, ibv_pd, configured scale-up ports (HBLDV_MEM_DEVICE),
// 8 uniform slot-aligned (RECV_RDV, SEND_RDV) QP pairs per port, and one-time
// eng_nic_scale_up glbl_ctxt v1/v2 initialization.
// -----------------------------------------------------------------------------
struct ScaleUpArcDevice {
  std::mutex mu;
  int core_fd = -1;
  uint32_t my_mod = 0u;
  uint32_t allowed_mask = 0u;
  bool allow_all = false;
  uint32_t refcount = 0u;
  bool quarantined = false;
  uint32_t slot_bits = 0u;
  const void* sibo_owner = nullptr;

  HblRdvFns fn{};
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  uint32_t hw_ports_mask = 0u;
  std::array<uint32_t, 24> hw2ib{};
  std::array<bool, 24> port_configured{};
  std::array<ibv_cq*, 24> port_cqs{};
  std::array<std::array<ibv_qp*, comm_detail::kScaleUpMaxCommsPerDevice>, 24> slot_rqp{};
  std::array<std::array<ibv_qp*, comm_detail::kScaleUpMaxCommsPerDevice>, 24> slot_sqp{};
  std::array<std::array<uint32_t, comm_detail::kScaleUpMaxCommsPerDevice>, 24> slot_rqpn{};
  std::array<std::array<uint32_t, comm_detail::kScaleUpMaxCommsPerDevice>, 24> slot_sqpn{};
  std::array<std::array<bool, comm_detail::kScaleUpMaxCommsPerDevice>, 24> slot_connected{};
  std::array<std::array<uint32_t, comm_detail::kScaleUpMaxCommsPerDevice>, 24> slot_peer_sqpn{};
  std::array<std::array<uint32_t, comm_detail::kScaleUpMaxCommsPerDevice>, 24> slot_peer_rqpn{};

  bool glbl_initialized = false;
  SuArcCcb init_q{};
  ScaleUpPoolGeometry pool_geom{};
  uint64_t sm1_base = 0u;
  uint64_t sm3_base = 0u;
  uint64_t wa_sob_addr = 0u;

  void init_device(int fd, uint32_t mod, uint32_t mask, bool all_mods, scal_handle_t scal,
                   scal_pool_handle_t host_pool) {
    core_fd = fd;
    my_mod = mod;
    allowed_mask = mask;
    allow_all = all_mods;
    if (!comm_detail::validate_rdv_wq_sizes(comm_detail::kScaleUpRecvWqSize,
                                            comm_detail::kScaleUpSendWqSize)) {
      throw std::logic_error("scaleup_arc: RDV WQ sizes violate SW-61290");
    }
    fn.ensure_loaded();

    const std::string ib_name = resolve_ib_dev_name(core_fd);
    int nd = 0;
    ibv_device** list = fn.get_list(&nd);
    if (!list || nd <= 0) {
      throw std::runtime_error("scaleup_arc: hlibv_get_device_list returned no devices");
    }
    ibv_device* target = nullptr;
    for (int i = 0; i < nd; ++i) {
      if (ib_name == fn.dev_name(list[i])) {
        target = list[i];
        break;
      }
    }
    if (!target) {
      fn.free_list(list);
      throw std::runtime_error("scaleup_arc: IB device '" + ib_name + "' not found");
    }
    hbldv_ucontext_attr uattr{};
    uattr.ports_mask = 0ULL;
    uattr.core_fd = core_fd;
    ctx = fn.dv_open(target, &uattr);
    fn.free_list(list);
    if (!ctx) {
      throw std::runtime_error("scaleup_arc: hbldv_open_device failed for " + ib_name);
    }

    try {
      hbldv_device_attr dattr{};
      if (fn.dv_qdev(ctx, &dattr) != 0) {
        throw std::runtime_error("scaleup_arc: hbldv_query_device failed");
      }
      hw_ports_mask = static_cast<uint32_t>(dattr.hw_ports_mask & 0xFFFFFFULL);
      comm_detail::build_hw_to_ib_port_map(dattr.hw_ports_mask, hw2ib.data());
      pd = fn.alloc_pd(ctx);
      if (!pd) {
        throw std::runtime_error("scaleup_arc: hlibv_alloc_pd failed");
      }

      // Configure every allowed HLS2 scale-up port in ascending hw_port order and
      // pre-allocate 8 (RECV_RDV, SEND_RDV) QP pairs in INIT state on each port so
      // xa_alloc assigns exact uniform QPNs across all NICs on every card.
      for (uint32_t peer_mod = 0u; peer_mod < 8u; ++peer_mod) {
        if (peer_mod == my_mod) continue;
        if ((allowed_mask & (1u << peer_mod)) == 0u) continue;
        uint32_t lp[3]{}, rp[3]{};
        const int nl = comm_detail::find_hls2_scaleup_links(my_mod, peer_mod, lp, rp);
        for (int l = 0; l < nl; ++l) {
          const uint32_t hw = lp[l];
          comm_detail::validate_hls2_port_allowed(my_mod, hw, allowed_mask);
          if (hw2ib[hw] == 0u || port_configured[hw]) continue;
          configure_port_locked(hw);
        }
      }

      // Query SM1/SM3 pools and program eng_nic_scale_up glbl_ctxt v1 + v2 once.
      pool_geom = query_scaleup_pool_geometry(scal, sm1_base, sm3_base, wa_sob_addr);
      init_nic_glbl_ctxt_locked(scal, host_pool);
    } catch (...) {
      teardown_locked();
      throw;
    }
  }

  ibv_qp* create_init_rdv_qp_locked(uint32_t hw, hbldv_qp_wq_types wqt, uint32_t wrs,
                                    uint32_t& out_qpn) {
    ibv_qp_init_attr qia{};
    qia.send_cq = port_cqs[hw];
    qia.recv_cq = port_cqs[hw];
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = wrs;
    qia.cap.max_recv_wr = 16u;
    qia.cap.max_send_sge = 1u;
    qia.cap.max_recv_sge = 1u;
    ibv_qp* qp = fn.create_qp(pd, &qia);
    if (!qp) {
      throw std::runtime_error("scaleup_arc: hlibv_create_qp failed on hw_port " +
                               std::to_string(hw));
    }
    ibv_qp_attr qa{};
    hbldv_qp_attr hqa{};
    qa.qp_state = IBV_QPS_INIT;
    qa.port_num = static_cast<uint8_t>(hw2ib[hw]);
    qa.qp_access_flags = int(IBV_ACCESS_LOCAL_WRITE) | int(IBV_ACCESS_REMOTE_WRITE) |
                         int(IBV_ACCESS_REMOTE_READ);
    hqa.wq_type = wqt;
    hqa.wq_granularity = HBLDV_SWQE_GRAN_32B;
    const int mask = int(IBV_QP_STATE) | int(IBV_QP_PKEY_INDEX) | int(IBV_QP_PORT) |
                     int(IBV_QP_ACCESS_FLAGS);
    if (fn.dv_mod_qp(qp, &qa, mask, &hqa) != 0) {
      (void)fn.destroy_qp(qp);
      throw std::runtime_error("scaleup_arc: hbldv_modify_qp(INIT) failed on hw_port " +
                               std::to_string(hw));
    }
    hbldv_query_qp_attr qqa{};
    if (fn.dv_qqp(qp, &qqa) != 0) {
      (void)fn.destroy_qp(qp);
      throw std::runtime_error("scaleup_arc: hbldv_query_qp(INIT) failed on hw_port " +
                               std::to_string(hw));
    }
    out_qpn = qqa.qp_num;
    return qp;
  }

  void configure_port_locked(uint32_t hw) {
    const uint32_t ibp = hw2ib[hw];
    hbldv_port_ex_attr pa{};
    pa.port_num = ibp;
    pa.caps = HBLDV_PORT_CAP_ADVANCED;
    pa.wq_arr_attr[HBLDV_WQ_ARRAY_TYPE_GENERIC].max_num_of_wqs = comm_detail::kScaleUpMaxPortWqs;
    pa.wq_arr_attr[HBLDV_WQ_ARRAY_TYPE_GENERIC].max_num_of_wqes_in_wq =
        comm_detail::kScaleUpSendWqSize;
    pa.wq_arr_attr[HBLDV_WQ_ARRAY_TYPE_GENERIC].mem_id = HBLDV_MEM_DEVICE;
    pa.wq_arr_attr[HBLDV_WQ_ARRAY_TYPE_GENERIC].swq_granularity = HBLDV_SWQE_GRAN_32B;
    pa.qp_wq_bp_offs[0] = comm_detail::qp_wq_bp_scratchpad7_lbu(hw);
    if (fn.dv_port_ex(ctx, &pa) != 0) {
      throw std::runtime_error("scaleup_arc: hbldv_set_port_ex failed on hw_port " +
                               std::to_string(hw));
    }
    hbldv_cq_attr ca{};
    ca.port_num = static_cast<uint8_t>(ibp);
    ca.cq_type = HBLDV_CQ_TYPE_QP;
    port_cqs[hw] = fn.dv_cq(ctx, 64, nullptr, 0, &ca);
    if (!port_cqs[hw]) {
      throw std::runtime_error("scaleup_arc: hbldv_create_cq failed on hw_port " +
                               std::to_string(hw));
    }
    for (uint32_t s = 0u; s < comm_detail::kScaleUpMaxCommsPerDevice; ++s) {
      slot_rqp[hw][s] = create_init_rdv_qp_locked(
          hw, HBLDV_WQ_RECV_RDV, comm_detail::kScaleUpRecvWqSize, slot_rqpn[hw][s]);
      slot_sqp[hw][s] = create_init_rdv_qp_locked(
          hw, HBLDV_WQ_SEND_RDV, comm_detail::kScaleUpSendWqSize, slot_sqpn[hw][s]);
      slot_connected[hw][s] = false;
    }
    port_configured[hw] = true;
  }

  void connect_slot_port_locked(uint32_t hw, uint32_t slot, uint32_t peer_sqpn,
                                uint32_t peer_rqpn) {
    if (!port_configured[hw] || !slot_rqp[hw][slot] || !slot_sqp[hw][slot]) {
      throw std::runtime_error("scaleup_arc: port/slot QP missing on hw_port " +
                               std::to_string(hw));
    }
    if (slot_connected[hw][slot]) {
      if (slot_peer_sqpn[hw][slot] == peer_sqpn && slot_peer_rqpn[hw][slot] == peer_rqpn) {
        return;  // Already RTS to the exact same physical peer QPN pair (CI==PI, synced PSN).
      }
      throw std::runtime_error(
          "scaleup_arc: slot QP peer QPN mismatch on reuse (hw=" + std::to_string(hw) +
          " slot=" + std::to_string(slot) + ")");
    }
    const uint8_t ibp = static_cast<uint8_t>(hw2ib[hw]);
    auto connect_one = [&](ibv_qp* qp, uint32_t dst_qpn, uint32_t dest_wq_sz) {
      ibv_qp_attr qa{};
      hbldv_qp_attr hqa{};
      qa.qp_state = IBV_QPS_RTR;
      qa.path_mtu = static_cast<enum ibv_mtu>(HBL_IB_MTU_8192);
      qa.dest_qp_num = dst_qpn;
      qa.max_dest_rd_atomic = 1;
      qa.min_rnr_timer = 12;
      qa.ah_attr.port_num = ibp;
      hqa.priority = 2;
      const int rtr_m = int(IBV_QP_STATE) | int(IBV_QP_AV) | int(IBV_QP_PATH_MTU) |
                        int(IBV_QP_DEST_QPN) | int(IBV_QP_RQ_PSN) |
                        int(IBV_QP_MAX_DEST_RD_ATOMIC) | int(IBV_QP_MIN_RNR_TIMER);
      if (fn.dv_mod_qp(qp, &qa, rtr_m, &hqa) != 0) {
        throw std::runtime_error("scaleup_arc: hbldv_modify_qp(RTR) failed on hw_port " +
                                 std::to_string(hw));
      }
      std::memset(&qa, 0, sizeof(qa));
      std::memset(&hqa, 0, sizeof(hqa));
      qa.qp_state = IBV_QPS_RTS;
      qa.timeout = 14;
      qa.retry_cnt = 7;
      qa.rnr_retry = 7;
      qa.max_rd_atomic = 1;
      hqa.priority = 3;
      hqa.dest_wq_size = dest_wq_sz;
      const int rts_m = int(IBV_QP_STATE) | int(IBV_QP_TIMEOUT) | int(IBV_QP_RETRY_CNT) |
                        int(IBV_QP_RNR_RETRY) | int(IBV_QP_SQ_PSN) |
                        int(IBV_QP_MAX_QP_RD_ATOMIC);
      if (fn.dv_mod_qp(qp, &qa, rts_m, &hqa) != 0) {
        throw std::runtime_error("scaleup_arc: hbldv_modify_qp(RTS) failed on hw_port " +
                                 std::to_string(hw));
      }
    };
    connect_one(slot_rqp[hw][slot], peer_sqpn, comm_detail::kScaleUpSendWqSize);
    connect_one(slot_sqp[hw][slot], peer_rqpn, 0u);
    slot_connected[hw][slot] = true;
    slot_peer_sqpn[hw][slot] = peer_sqpn;
    slot_peer_rqpn[hw][slot] = peer_rqpn;
  }

  void release_slot_locked(uint32_t slot) noexcept {
    if (slot >= comm_detail::kScaleUpMaxCommsPerDevice) return;
    slot_bits &= ~(1u << slot);
  }

  uint32_t query_active_hw_ports_mask() {
    std::lock_guard<std::mutex> lk(mu);
    uint32_t active = 0u;
    for (uint32_t hw = 0u; hw < 24u; ++hw) {
      const uint32_t ibp = hw2ib[hw];
      if (ibp == 0u) continue;
      ibv_port_attr pattr{};
      if (fn.query_port(ctx, static_cast<uint8_t>(ibp), &pattr) == 0 &&
          pattr.state == IBV_PORT_ACTIVE) {
        active |= (1u << hw);
      }
    }
    return active;
  }

  void init_nic_glbl_ctxt_locked(scal_handle_t scal, scal_pool_handle_t host_pool) {
    if (glbl_initialized) return;
    scal_sm_info_t sm1{};
    if (scal_get_sm_info(scal, 1u, &sm1) != SCAL_SUCCESS || !sm1.objs) {
      throw std::runtime_error("scaleup_arc: SM1 objs not mapped to userspace");
    }
    // Open scaleup_receive3 once for the lifetime of ScaleUpArcDevice so its
    // bound CCB handle is never freed and aliased onto scaleup_send4 (G2-BUG-05).
    const uint32_t init_sob = pool_geom.sm1_helper_sos_base + pool_geom.sm1_helper_sos_size - 1u;
    scal_write_mapped_reg(&sm1.objs[init_sob], comm_detail::encode_sob_set(0u, false));

    init_q.open(scal, "scaleup_receive3", 64u * 1024u,
                static_cast<uint8_t>(SCHED_SCALEUP_RECV_ARC_CMD_NOP),
                static_cast<uint8_t>(SCHED_SCALEUP_RECV_ARC_CMD_LBW_WRITE),
                static_cast<uint8_t>(SCHED_SCALEUP_RECV_ARC_CMD_FENCE_WAIT),
                host_pool, /*high_priority=*/true);
    try {
      auto wait_init_sob = [&](uint32_t target, const char* tag) -> uint32_t {
        const auto t0 = std::chrono::steady_clock::now();
        for (;;) {
          const uint32_t v = scal_read_mapped_reg(&sm1.objs[init_sob]) & 0x7FFFu;
          if (v >= target) return v;
          if (std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::steady_clock::now() - t0)
                  .count() > 2000) {
            throw std::runtime_error(std::string("scaleup_arc: glbl_ctxt timeout in ") + tag +
                                     " got=" + std::to_string(v) + " want=" +
                                     std::to_string(target));
          }
          cpu_relax();
        }
      };

      struct __attribute__((aligned(4), packed)) GlblV1Cmd {
        sched_arc_cmd_update_nic_glbl_ctxt_t hdr;
        nic_glbl_ctxt_t g[24];
      } g1{};
      g1.hdr.opcode = SCHED_SCALEUP_RECV_ARC_CMD_UPDATE_NIC_GLBL_CTXT;
      g1.hdr.engine_group_type = SCAL_NIC_RECEIVE_SCALE_UP_GROUP;
      g1.hdr.cmd_size = static_cast<uint32_t>(sizeof(g1));
      g1.hdr.cmd_update_glbl_ctxt.nic_opcode = NIC_CMD_UPDATE_GLBL_CTXT;
      g1.hdr.cmd_update_glbl_ctxt.num_dwords = 24u;
      g1.hdr.so_lbw_address =
          comm_detail::to_lbu_addr(sm1_base + static_cast<uint64_t>(init_sob) * 4ULL);
      for (uint32_t peer = 0u; peer < 8u; ++peer) {
        if (peer == my_mod) continue;
        uint32_t lp[3]{}, rp[3]{};
        const int nl = comm_detail::find_hls2_scaleup_links(my_mod, peer, lp, rp);
        for (int s = 0; s < nl; ++s) {
          g1.g[lp[s]].total_nic_count = 21u;
          g1.g[lp[s]].is_valid = 1u;
          g1.g[lp[s]].remote_dev_idx = peer;
          g1.g[lp[s]].sub_nic_idx = static_cast<uint32_t>(s);
          g1.g[lp[s]].ports_per_rank = 3u;
        }
      }
      init_q.push_cmd(&g1, static_cast<uint32_t>(sizeof(g1)));
      init_q.submit();
      const uint32_t ack1 = wait_init_sob(21u, "glbl_ctxt_v1");

      struct __attribute__((aligned(4), packed)) GlblV2Cmd {
        sched_arc_cmd_update_nic_glbl_ctxt_t hdr;
        nic_glbl_ctxt_v2_t v2;
      } g2{};
      g2.hdr.opcode = SCHED_SCALEUP_RECV_ARC_CMD_UPDATE_NIC_GLBL_CTXT;
      g2.hdr.engine_group_type = SCAL_NIC_RECEIVE_SCALE_UP_GROUP;
      g2.hdr.cmd_size = static_cast<uint32_t>(sizeof(g2));
      g2.hdr.cmd_update_glbl_ctxt.nic_opcode = NIC_CMD_UPDATE_GLBL_CTXT;
      g2.hdr.cmd_update_glbl_ctxt.update_glbl_ctxt_v2 = 1u;
      g2.hdr.cmd_update_glbl_ctxt.num_dwords = NIC_MAX_DWORDS_IN_CTXT;
      g2.hdr.so_lbw_address =
          comm_detail::to_lbu_addr(sm1_base + static_cast<uint64_t>(init_sob) * 4ULL);
      for (uint32_t c = 0u; c < comm_detail::kScaleUpMaxCommsPerDevice; ++c) {
        const ScaleUpArcResourcePlan plan = comm_detail::plan_scaleup_arc_resources(c, pool_geom);
        g2.v2.sob_pool[c].sob_base_index = plan.sob_ring_base;
        g2.v2.sob_pool[c].dcore_id = 1u;
        g2.v2.sob_pool[c].sob_count = plan.sob_ring_count;
      }
      init_q.push_cmd(&g2, static_cast<uint32_t>(sizeof(g2)));
      init_q.submit();
      (void)wait_init_sob(ack1 + 21u, "glbl_ctxt_v2");
      scal_write_mapped_reg(&sm1.objs[init_sob], comm_detail::encode_sob_set(0u, false));
      glbl_initialized = true;
    } catch (...) {
      init_q.close();
      throw;
    }
  }

  void teardown_locked() noexcept {
    if (quarantined) return;
    init_q.close();
    for (uint32_t hw = 0u; hw < 24u; ++hw) {
      for (uint32_t s = 0u; s < comm_detail::kScaleUpMaxCommsPerDevice; ++s) {
        if (slot_sqp[hw][s]) {
          (void)fn.destroy_qp(slot_sqp[hw][s]);
          slot_sqp[hw][s] = nullptr;
        }
        if (slot_rqp[hw][s]) {
          (void)fn.destroy_qp(slot_rqp[hw][s]);
          slot_rqp[hw][s] = nullptr;
        }
        slot_connected[hw][s] = false;
      }
      if (port_cqs[hw]) {
        (void)fn.destroy_cq(port_cqs[hw]);
        port_cqs[hw] = nullptr;
      }
      port_configured[hw] = false;
    }
    if (pd) {
      (void)fn.dealloc_pd(pd);
      pd = nullptr;
    }
    if (ctx) {
      (void)fn.close_dev(ctx);
      ctx = nullptr;
    }
  }
};

std::mutex& su_dev_map_mu() {
  static std::mutex mu;
  return mu;
}

std::unordered_map<int, std::unique_ptr<ScaleUpArcDevice>>& su_dev_map() {
  static std::unordered_map<int, std::unique_ptr<ScaleUpArcDevice>> m;
  return m;
}

ScaleUpArcDevice* acquire_su_device(int core_fd, uint32_t my_mod, uint32_t allowed_mask,
                                    bool allow_all, scal_handle_t scal,
                                    scal_pool_handle_t host_pool) {
  std::lock_guard<std::mutex> lk(su_dev_map_mu());
  auto& m = su_dev_map();
  auto it = m.find(core_fd);
  if (it != m.end()) {
    ScaleUpArcDevice* d = it->second.get();
    std::lock_guard<std::mutex> dlk(d->mu);
    if ((allowed_mask & ~d->allowed_mask) != 0u) {
      // Configure any newly requested allowed ports (rare: subset -> superset mask).
      for (uint32_t peer_mod = 0u; peer_mod < 8u; ++peer_mod) {
        if (peer_mod == my_mod) continue;
        if ((allowed_mask & (1u << peer_mod)) == 0u) continue;
        uint32_t lp[3]{}, rp[3]{};
        const int nl = comm_detail::find_hls2_scaleup_links(my_mod, peer_mod, lp, rp);
        for (int l = 0; l < nl; ++l) {
          const uint32_t hw = lp[l];
          comm_detail::validate_hls2_port_allowed(my_mod, hw, allowed_mask);
          if (d->hw2ib[hw] == 0u || d->port_configured[hw]) continue;
          d->configure_port_locked(hw);
        }
      }
      d->allowed_mask |= allowed_mask;
      d->allow_all = d->allow_all || allow_all;
    }
    ++d->refcount;
    return d;
  }
  auto d = std::make_unique<ScaleUpArcDevice>();
  d->init_device(core_fd, my_mod, allowed_mask, allow_all, scal, host_pool);
  d->refcount = 1u;
  ScaleUpArcDevice* raw = d.get();
  m.emplace(core_fd, std::move(d));
  return raw;
}

void release_su_device(int core_fd, bool quarantined) noexcept {
  std::lock_guard<std::mutex> lk(su_dev_map_mu());
  auto& m = su_dev_map();
  auto it = m.find(core_fd);
  if (it == m.end()) return;
  ScaleUpArcDevice* d = it->second.get();
  bool erase = false;
  {
    std::lock_guard<std::mutex> dlk(d->mu);
    if (quarantined) d->quarantined = true;
    if (d->refcount > 0u) --d->refcount;
    if (d->refcount == 0u && !d->quarantined) {
      d->teardown_locked();
      erase = true;
    }
  }
  if (erase) m.erase(it);
}

// -----------------------------------------------------------------------------
// Handshake / OOB packets
// -----------------------------------------------------------------------------
struct SuTopoPkt {
  uint32_t module_id = 0u;
  uint32_t healthy_hw_ports_mask = 0u;
};
static_assert(sizeof(SuTopoPkt) <= 1024u, "SuTopoPkt fits OOB chunk");

struct SuHandshakePkt {
  uint32_t rank = 0u;
  uint32_t module_id = 0u;
  uint32_t recv_qpn[kMaxWorldSize][3]{};
  uint32_t send_qpn[kMaxWorldSize][3]{};
};
static_assert(sizeof(SuHandshakePkt) <= 1024u, "SuHandshakePkt fits OOB chunk");

struct SuRegBufPkt {
  uint64_t dev_addr = 0u;
  uint64_t bytes = 0u;
};

}  // namespace

// =============================================================================
// ScaleUpArcCommBackend::Impl
// =============================================================================
struct ScaleUpArcCommBackend::Impl {
  struct PeerInfo {
    uint32_t module_id = 0u;
    int num_links = 0;
    std::array<uint32_t, 3> hw_ports{};
    std::array<uint32_t, 3> peer_hw_ports{};
  };

  struct InboxPlanKey {
    bool valid = false;
    const DirectRuntime* rt = nullptr;
    uint64_t send = 0u;
    uint64_t recv = 0u;
    size_t count = 0u;
    uint32_t last_submit_so = 0u;
    uint64_t last_submit_seq = 0u;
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

  // ---- immutable configuration ---------------------------------------------
  const Device* dev = nullptr;
  ShmCoord* coord = nullptr;
  int group_id = -1;
  uint32_t lane_id = 0u;
  uint32_t rank = 0u;
  uint32_t world_size = 2u;
  int tier = 2;
  bool hw_chain_supported = false;
  uint32_t my_mod = 0u;
  uint32_t allowed_mask = 0u;
  bool allow_all = false;
  bool enable_fp32_hw_rmw = true;
  int core_fd = -1;
  scal_handle_t scal = nullptr;
  scal_pool_handle_t host_pool = nullptr;

  ScaleUpArcDevice* su_dev = nullptr;
  bool su_dev_acquired = false;
  uint32_t comm_idx = 0u;
  bool has_slot = false;
  ScaleUpArcResourcePlan res{};
  std::array<PeerInfo, kMaxWorldSize> peers{};
  std::array<uint32_t, kMaxWorldSize> all_mods{};
  std::array<uint32_t, kMaxWorldSize> all_health_masks{};
  uint32_t num_3link_peers = 0u;
  std::vector<uint32_t> degraded_peers;  // peers with 1..2 healthy links on THIS rank
  bool any_degraded_pair = false;        // true if ANY pair in the comm has < 3 links
  uint32_t my_recv_qpn = 0u;
  uint32_t my_send_qpn = 0u;
  uint32_t red_stage_banks = kRedStageBanks;

  // ---- hardware sync resources ---------------------------------------------
  uint64_t sm1_base = 0u;
  uint64_t sm3_base = 0u;
  uint64_t wa_sob_addr = 0u;
  volatile uint32_t* sm1_objs = nullptr;
  volatile uint32_t* sm3_objs = nullptr;

  SobRef edma_done_sob{};
  SobRef edma_step_sob{};
  SobRef init_ack_sob{};
  SobRef bank_free_sob{};
  MonRef send_fence_mon{};
  MonRef recv_fence_mon{};
  MonRef edma_lso_mon{};  // dual-write pair [idx, idx+1]: SM3 comm_long_so+=1 + edma_done=0

  // ---- streams -------------------------------------------------------------
  mutable SuArcCcb su_send;
  mutable SuArcCcb su_recv;

  // ---- EDMA / SIBO state ---------------------------------------------------
  bool edma_ready = false;
  uint32_t edma_signals_per_cmd = 3u;
  bool sibo_owned = false;
  bool sibo_ready = false;
  mutable uint64_t edma_lso_pending_target = 0u;

  // ---- HBM buffers (declared AFTER su_dev so destroyed BEFORE su_dev!) -----
  mutable DeviceBuffer rtr_dummy_buf;
  mutable DeviceBuffer inbox_buf;      // 8 slots x W x 128 KiB
  mutable DeviceBuffer red_stage_buf;  // K=4 banks x W x 1 MiB
  mutable DeviceBuffer red_sirb_buf;   // 3 MiB (primary comm only when SIBO ready)
  // Lazy-allocated ONLY when a reduction runs with attached_rt == nullptr (0 B in live server!).
  mutable DeviceBuffer red_fp32_buf;
  mutable DeviceBuffer red_zero_buf;

  // ---- mutable hot-path state ----------------------------------------------
  mutable uint64_t long_so_target = 0u;
  mutable std::atomic<uint64_t> long_so_target_atomic{0u};
  mutable uint64_t submitted_lso_target = 0u;
  mutable uint64_t completed_lso_cache = 0u;
  mutable uint64_t last_tpc_comm_lso = 0u;
  mutable uint64_t sob_cursor = 0u;
  mutable uint32_t send_sob_pos = 0u;  // Next SM1 ring index in SEND coll_ctxt DW1 (64 = needs reload)
  mutable uint32_t recv_sob_pos = 0u;  // Next SM1 ring index in RECV coll_ctxt DW1 (64 = needs reload)
  mutable std::array<uint64_t, comm_detail::kScaleUpSobRingCount> slot_lso_target{};

  mutable uint32_t cur_send_dw0 = comm_detail::kScaleUpDw0Bf16;
  mutable uint32_t cur_recv_dw0 = comm_detail::kScaleUpDw0Bf16;
  mutable uint32_t cur_send_msb = ~0u;
  mutable uint32_t cur_recv_msb = ~0u;
  mutable uint32_t cur_send_stride = ~0u;
  mutable uint32_t cur_recv_stride = ~0u;

  mutable size_t inbox_slot_cursor = 0u;
  mutable comm_detail::GpMonRegCache send_mon_cache{};
  mutable comm_detail::GpMonRegCache recv_mon_cache{};
  mutable comm_detail::LongMonRegCache send_lmon_cache{};
  mutable comm_detail::LongMonRegCache recv_lmon_cache{};
  mutable std::vector<LongSoRef> pending_waits;

  mutable std::shared_ptr<comm_detail::RegisteredBufferTable> reg_table;
  std::shared_ptr<std::mutex> rt_mu;
  mutable std::atomic<DirectRuntime*> attached_rt{nullptr};
  std::atomic<const Impl*> sibling_lane{nullptr};
  mutable uint64_t tpc_bf16_isa = 0u;
  mutable uint64_t tpc_f32_isa = 0u;
  mutable std::vector<TpcReduceCacheEntry> tpc_plan_cache;
  mutable uint64_t tpc_cache_tick = 0u;
  mutable std::mutex tpc_mu;
  mutable comm_detail::PendingTpcTracker tpc_tracker{};
  mutable std::array<std::unique_ptr<DirectPlan>, kNumInboxSlots> inbox_plans{};
  mutable std::array<InboxPlanKey, kNumInboxSlots> inbox_keys{};

  mutable comm_detail::DirectAgEpochTracker ag_epoch{};
  mutable uint64_t ag_seq = 0u;
  struct AtomicCommStats {
    std::atomic<uint64_t> ag_inbox_fast_calls{0};
    std::atomic<uint64_t> ag_direct_rtr_elided{0};
    std::atomic<uint64_t> ag_direct_rtr_calls{0};
    std::atomic<uint64_t> ar_inbox_tpc_fast_calls{0};
    std::atomic<uint64_t> ar_inbox_edma_fast_calls{0};
    std::atomic<uint64_t> ar_sibo_fp32_calls{0};
    std::atomic<uint64_t> ar_tpc_pipelined_calls{0};
    std::atomic<uint64_t> ar_edma_pipelined_calls{0};
    std::atomic<uint64_t> ar_edma_single_slice_calls{0};
    std::atomic<uint64_t> rs_inbox_tpc_fast_calls{0};
    std::atomic<uint64_t> rs_inbox_edma_fast_calls{0};
    std::atomic<uint64_t> rs_sibo_fp32_calls{0};
    std::atomic<uint64_t> rs_tpc_pipelined_calls{0};
    std::atomic<uint64_t> rs_edma_pipelined_calls{0};
    std::atomic<uint64_t> rs_edma_single_slice_calls{0};
    std::atomic<uint64_t> va_reg_cache_hits{0};
    std::atomic<uint64_t> va_oob_fallback_calls{0};
    std::atomic<uint64_t> host_credit_stalls{0};
    std::atomic<uint64_t> pdma_inbox_flushes{0};

    CommStats snapshot() const noexcept {
      CommStats s{};
      s.ag_inbox_fast_calls = ag_inbox_fast_calls.load(std::memory_order_relaxed);
      s.ag_direct_rtr_elided = ag_direct_rtr_elided.load(std::memory_order_relaxed);
      s.ag_direct_rtr_calls = ag_direct_rtr_calls.load(std::memory_order_relaxed);
      s.ar_inbox_tpc_fast_calls = ar_inbox_tpc_fast_calls.load(std::memory_order_relaxed);
      s.ar_inbox_edma_fast_calls = ar_inbox_edma_fast_calls.load(std::memory_order_relaxed);
      s.ar_sibo_fp32_calls = ar_sibo_fp32_calls.load(std::memory_order_relaxed);
      s.ar_tpc_pipelined_calls = ar_tpc_pipelined_calls.load(std::memory_order_relaxed);
      s.ar_edma_pipelined_calls = ar_edma_pipelined_calls.load(std::memory_order_relaxed);
      s.ar_edma_single_slice_calls = ar_edma_single_slice_calls.load(std::memory_order_relaxed);
      s.rs_inbox_tpc_fast_calls = rs_inbox_tpc_fast_calls.load(std::memory_order_relaxed);
      s.rs_inbox_edma_fast_calls = rs_inbox_edma_fast_calls.load(std::memory_order_relaxed);
      s.rs_sibo_fp32_calls = rs_sibo_fp32_calls.load(std::memory_order_relaxed);
      s.rs_tpc_pipelined_calls = rs_tpc_pipelined_calls.load(std::memory_order_relaxed);
      s.rs_edma_pipelined_calls = rs_edma_pipelined_calls.load(std::memory_order_relaxed);
      s.rs_edma_single_slice_calls = rs_edma_single_slice_calls.load(std::memory_order_relaxed);
      s.va_reg_cache_hits = va_reg_cache_hits.load(std::memory_order_relaxed);
      s.va_oob_fallback_calls = va_oob_fallback_calls.load(std::memory_order_relaxed);
      s.host_credit_stalls = host_credit_stalls.load(std::memory_order_relaxed);
      s.pdma_inbox_flushes = pdma_inbox_flushes.load(std::memory_order_relaxed);
      return s;
    }
  };
  mutable AtomicCommStats stats{};

  Impl(const Device& a_dev, ShmCoord& a_coord, int a_rank, int a_world_size, int a_tier,
       int a_group_id, const CommOptions& opts,
       std::shared_ptr<comm_detail::RegisteredBufferTable> shared_reg_table,
       std::shared_ptr<std::mutex> shared_rt_mu,
       bool allow_sibo_claim = true, uint32_t a_lane_id = 0u);
  ~Impl();

  uint64_t next_long_so_target() const noexcept {
    ++long_so_target;
    long_so_target_atomic.store(long_so_target, std::memory_order_release);
    return long_so_target;
  }

  bool has_spare_device_slot() const noexcept {
    if (!su_dev) return false;
    std::lock_guard<std::mutex> dlk(su_dev->mu);
    for (uint32_t i = 0u; i < comm_detail::kScaleUpMaxCommsPerDevice; ++i) {
      if ((su_dev->slot_bits & (1u << i)) == 0u) return true;
    }
    return false;
  }

  void check_registered_bounds(const char* op, uint64_t addr, size_t bytes) const {
    if (!reg_table || bytes == 0u) return;
    const auto st = reg_table->check_local_bounds(addr, bytes);
    if (st == comm_detail::RegisteredBufferTable::LookupStatus::OutOfBoundsOverflow) {
      throw std::invalid_argument(
          std::string(op) + ": buffer range partially overflows a registered buffer");
    }
    if (st == comm_detail::RegisteredBufferTable::LookupStatus::Hit) {
      stats.va_reg_cache_hits.fetch_add(1u, std::memory_order_relaxed);
    }
  }

  // ---- OOB helpers ---------------------------------------------------------
  void oob_allgather_impl(const void* send_buf, void* recv_buf, size_t bytes) const {
    if (group_id >= 0) {
      coord->oob_allgather_group(group_id, static_cast<int>(rank), static_cast<int>(world_size),
                                 send_buf, recv_buf, bytes);
    } else {
      coord->oob_allgather(static_cast<int>(rank), send_buf, recv_buf, bytes);
    }
  }

  uint64_t long_so_addr() const noexcept {
    return sm3_base + static_cast<uint64_t>(res.sm3_long_so_idx) * 4ULL;
  }

  uint64_t read_sm3_long_so(uint32_t so) const noexcept {
    if (!sm3_objs) return 0u;
    for (;;) {
      const uint64_t h1a = scal_read_mapped_reg(&sm3_objs[so + 1u]) & 0x7FFFu;
      const uint64_t h2 = scal_read_mapped_reg(&sm3_objs[so + 2u]) & 0x7FFFu;
      const uint64_t h3 = scal_read_mapped_reg(&sm3_objs[so + 3u]) & 0x7FFFu;
      const uint64_t l0 = scal_read_mapped_reg(&sm3_objs[so + 0u]) & 0x7FFFu;
      const uint64_t h1b = scal_read_mapped_reg(&sm3_objs[so + 1u]) & 0x7FFFu;
      if (h1a == h1b) return l0 | (h1a << 15) | (h2 << 30) | (h3 << 45);
    }
  }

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
    if (so == res.sm3_long_so_idx) return std::max(long_so_target, target_hint);
    if (const Impl* sib = sibling_lane.load(std::memory_order_acquire);
        sib && so == sib->res.sm3_long_so_idx) {
      return std::max(sib->long_so_target_atomic.load(std::memory_order_acquire), target_hint);
    }
    DirectRuntime* rt = attached_rt.load(std::memory_order_acquire);
    if (rt && so == rt->comm_tpc_long_so()) {
      return std::max(rt->comm_tpc_seq(), target_hint);
    }
    if (rt && so == rt->hcl_out_long_so(0u)) {
      return std::max(rt->hcl_out_seq(0u), target_hint);
    }
    if (rt && rt->hcl_bridge_lanes() >= 2u &&
        so == rt->hcl_out_long_so(1u)) {
      return std::max(rt->hcl_out_seq(1u), target_hint);
    }
    return 0u;
  }

  uint64_t read_long_so_fast(uint64_t expected_max) const noexcept {
    const uint64_t cur =
        read_sm3_long_so_fast(res.sm3_long_so_idx, std::max(long_so_target, expected_max));
    if (cur > completed_lso_cache) {
      completed_lso_cache = cur;
      su_recv.retire_lso(cur);
      su_send.retire_lso(cur);
    }
    return cur;
  }

  // Zero-MMIO check for monotonic SM3 comm_long_so:
  //   - tgt <= completed_lso_cache  -> already proven completed (0 PCIe reads)
  //   - tgt > submitted_lso_target  -> not yet submitted to ARC (0 PCIe reads, definitely not done)
  //   - otherwise                   -> 1 MMIO read (updates completed_lso_cache)
  bool lso_is_done(uint64_t tgt) const noexcept {
    if (tgt == 0u || tgt <= completed_lso_cache) return true;
    if (tgt > submitted_lso_target) return false;
    return read_long_so_fast(tgt) >= tgt;
  }

  void submit_both() const {
    // Submit scaleup_receive before scaleup_send so RECV_RDV initiates the RDV handshake first.
    su_recv.submit();
    su_send.submit();
    if (long_so_target > submitted_lso_target) submitted_lso_target = long_so_target;
    if (long_so_target > 0u) {
      su_recv.note_submitted_lso(long_so_target);
      su_send.note_submitted_lso(long_so_target);
    }
  }

  static uint64_t poll_lso_cb(const void* ctx) noexcept {
    const auto* self = static_cast<const Impl*>(ctx);
    return self->read_long_so_fast(self->submitted_lso_target);
  }

  static void wait_submitted_lso_cb(const void* ctx, uint64_t target) {
    const auto* self = static_cast<const Impl*>(ctx);
    self->wait_submitted_comm_target(target, kWaitTimeoutUs);
  }

  // Waits strictly for an ALREADY-SUBMITTED `target <= submitted_lso_target` WITHOUT calling
  // submit_both(), safe for CCB backpressure reclamation mid-collective.
  void wait_submitted_comm_target(uint64_t target, uint64_t timeout_us = kWaitTimeoutUs) const {
    if (target == 0u) return;
    if (read_long_so_fast(target) >= target) return;
    const auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0u;
    for (;;) {
      const uint64_t cur = read_long_so_fast(target);
      if (cur >= target) return;
      if (++spins < 1024u) {
        cpu_relax();
      } else {
        const uint64_t us = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0)
                .count());
        if (us >= timeout_us) {
          const uint32_t last_slot =
              static_cast<uint32_t>((sob_cursor > 0u ? sob_cursor - 1u : 0u) %
                                    comm_detail::kScaleUpSobRingCount);
          const uint32_t sob_v =
              sm1_objs ? (scal_read_mapped_reg(&sm1_objs[res.sob_ring_base + last_slot]) & 0x7FFFu)
                       : 0u;
          const uint32_t edma_v =
              sm1_objs ? (scal_read_mapped_reg(&sm1_objs[edma_done_sob.so_idx]) & 0x7FFFu) : 0u;
          char diag[384]{};
          std::snprintf(
              diag, sizeof(diag),
              " comm_idx=%u rank=%u/%u mod=%u lso=%u cur=%llu want=%llu last_slot=%u sob=%u "
              "edma_done=%u send_pos=%u recv_pos=%u pi=(%u,%u)",
              comm_idx, rank, world_size, my_mod, res.sm3_long_so_idx,
              static_cast<unsigned long long>(cur), static_cast<unsigned long long>(target),
              last_slot, sob_v, edma_v, send_sob_pos, recv_sob_pos, su_send.pi, su_recv.pi);
          throw std::runtime_error(std::string("scaleup_arc: comm timeout:") + diag);
        }
        std::this_thread::yield();
      }
    }
  }

  void wait_comm_target(uint64_t target, uint64_t timeout_us = kWaitTimeoutUs) const {
    if (target == 0u) return;
    submit_both();
    wait_submitted_comm_target(target, timeout_us);
  }

  void wait_sm3_long_so_ref(const LongSoRef& ref, uint64_t timeout_us = kWaitTimeoutUs) const {
    if (!ref.valid()) return;
    if (ref.so_idx == res.sm3_long_so_idx) {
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
              "scaleup_arc: timed out waiting for SM3 Long SO " + std::to_string(ref.so_idx) +
              " >= " + std::to_string(ref.target) + " (current=" + std::to_string(cur) + ")");
        }
        std::this_thread::yield();
      }
    }
  }

  // ---- SM1 GP monitor / SM3 LongMonitor CCB emitters -----------------------
  void emit_wait_gp_sob(SuArcCcb& s, const SobRef& sob, const MonRef& mon,
                        comm_detail::GpMonRegCache& cache, uint16_t target, uint32_t fence_id,
                        bool auto_dec) const {
    if (target == 0u || target > 0x7FFFu) {
      throw std::invalid_argument("scaleup_arc: GP SOB target out of 15-bit range");
    }
    const uint64_t sm = mon.sm_base;
    const uint32_t m = mon.mon_idx;
    const auto wm = cache.plan_and_update(s.dccm_msg_q_addr, fence_id, sob.so_idx);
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

  void emit_wait_long_so(SuArcCcb& s, const LongSoRef& ref, uint32_t mon_idx,
                         comm_detail::LongMonRegCache& cache, uint32_t fence_id) const {
    if (!ref.valid()) return;
    const uint64_t sm = ref.sm_base;
    const uint32_t m = mon_idx;
    const uint32_t so = ref.so_idx;
    const uint64_t tgt = ref.target;
    const auto wm = cache.plan_and_update(s.dccm_msg_q_addr, wa_sob_addr, fence_id, so, tgt);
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

  void emit_wait_self_lso(uint64_t tgt, bool is_send) const {
    if (lso_is_done(tgt)) return;
    const LongSoRef ref{sm3_base, 3u, res.sm3_long_so_idx, tgt};
    if (is_send) {
      emit_wait_long_so(su_send, ref, res.long_mon_send, send_lmon_cache, res.fence_dep);
    } else {
      emit_wait_long_so(su_recv, ref, res.long_mon_recv, recv_lmon_cache, res.fence_dep);
    }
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

  void emit_pending_waits_on_both() const {
    for (const auto& w : pending_waits) {
      if (!w.valid()) continue;
      if (w.so_idx == res.sm3_long_so_idx && lso_is_done(w.target)) continue;
      emit_wait_long_so(su_send, w, res.long_mon_send, send_lmon_cache, res.fence_dep);
      emit_wait_long_so(su_recv, w, res.long_mon_recv, recv_lmon_cache, res.fence_dep);
    }
    pending_waits.clear();
  }

  void drain_edma_lso_if_pending(bool both_streams = false) const {
    if (edma_lso_pending_target == 0u) return;
    if (!lso_is_done(edma_lso_pending_target)) {
      emit_wait_self_lso(edma_lso_pending_target, /*is_send=*/true);
      if (both_streams) {
        emit_wait_self_lso(edma_lso_pending_target, /*is_send=*/false);
      }
    }
    edma_lso_pending_target = 0u;
  }

  // Ensures the next 64-SOB ring slot is retired before re-arming its dual-write monitor.
  uint32_t alloc_sob_slot() const {
    const uint32_t slot = static_cast<uint32_t>(sob_cursor % comm_detail::kScaleUpSobRingCount);
    const uint64_t prev_tgt = slot_lso_target[slot];
    if (prev_tgt > 0u && !lso_is_done(prev_tgt)) {
      emit_wait_self_lso(prev_tgt, /*is_send=*/true);
      emit_wait_self_lso(prev_tgt, /*is_send=*/false);
    }
    ++sob_cursor;
    return slot;
  }

  // Arms the pre-configured dual-write SM1 GP monitor for `slot`:
  //   SM1 SOB[slot] >= sigs -> SM3 comm_long_so += 1 AND SM1 SOB[slot] = 0.
  uint64_t arm_slot_monitor(uint32_t slot, uint16_t sigs) const {
    if (sigs == 0u || sigs > 0x7FFFu) {
      throw std::invalid_argument("scaleup_arc: arm_slot_monitor sigs out of range");
    }
    const uint32_t sidx = res.sob_ring_base + slot;
    const uint32_t midx = res.mon_ring_base + slot * 2u;
    su_send.lbw(comm_detail::sm_mon_arm(sm1_base, midx),
                comm_detail::encode_mon_arm_ge(sidx, sigs));
    const uint64_t tgt = next_long_so_target();
    slot_lso_target[slot] = tgt;
    return tgt;
  }

  // ---- eng_nic_scale_up COLL_CTXT & COLL_OPS emitters ----------------------
  void push_update_coll_desc(SuArcCcb& q, bool is_recv, uint32_t desc_idx, uint32_t qpn,
                             uint32_t dw6, bool also_dw0_dw1, uint32_t dw0 = 0u,
                             uint32_t dw1 = 0u) const {
    struct __attribute__((aligned(4), packed)) {
      sched_arc_cmd_update_nic_coll_ctxt_t hdr;
      uint32_t dw[5];
    } u{};
    u.hdr.opcode = is_recv ? static_cast<uint32_t>(SCHED_SCALEUP_RECV_ARC_CMD_UPDATE_NIC_COLL_CTXT)
                           : static_cast<uint32_t>(SCHED_SCALEUP_SEND_ARC_CMD_UPDATE_NIC_COLL_CTXT);
    u.hdr.engine_group_type =
        is_recv ? static_cast<uint32_t>(SCAL_NIC_RECEIVE_SCALE_UP_GROUP)
                : static_cast<uint32_t>(SCAL_NIC_SEND_SCALE_UP_GROUP);
    u.hdr.cmd_update_coll_ctxt.nic_opcode = NIC_CMD_UPDATE_COLL_CTXT;
    u.hdr.cmd_update_coll_ctxt.ctxt_id = is_recv ? res.recv_ctxt_id : res.send_ctxt_id;
    u.hdr.cmd_update_coll_ctxt.comm_desc_index = desc_idx;
    u.hdr.cmd_update_coll_ctxt.update_qpn = 1u;
    u.hdr.cmd_update_coll_ctxt.update_rri_ce = 1u;
    u.hdr.cmd_update_coll_ctxt.update_sob_pool_index = 1u;
    uint32_t k = 0u;
    if (also_dw0_dw1) {
      u.hdr.cmd_update_coll_ctxt.update_bitmap = 0x03u;
      u.dw[k++] = dw0;
      u.dw[k++] = dw1;
    }
    u.dw[k++] = qpn;
    u.dw[k++] = dw6;
    u.dw[k++] = res.sob_pool_index;
    u.hdr.cmd_update_coll_ctxt.num_dwords = k;
    q.push_cmd(&u, static_cast<uint32_t>(sizeof(u.hdr) + k * 4u));
  }

  void maybe_update_ctxt_hot(bool is_recv, uint32_t want_dw0, uint32_t want_slot,
                             uint32_t want_msb, uint32_t want_stride) const {
    SuArcCcb& q = is_recv ? su_recv : su_send;
    uint32_t& c_dw0 = is_recv ? cur_recv_dw0 : cur_send_dw0;
    uint32_t& c_pos = is_recv ? recv_sob_pos : send_sob_pos;
    uint32_t& c_msb = is_recv ? cur_recv_msb : cur_send_msb;
    uint32_t& c_str = is_recv ? cur_recv_stride : cur_send_stride;

    const uint32_t bm = ((c_dw0 != want_dw0) ? 0x01u : 0u) |
                        ((c_pos != want_slot) ? 0x02u : 0u) |
                        ((c_msb != want_msb) ? 0x08u : 0u) |
                        ((c_str != want_stride) ? 0x10u : 0u);
    if (bm == 0u) return;

    struct __attribute__((aligned(4), packed)) {
      sched_arc_cmd_update_nic_coll_ctxt_t hdr;
      uint32_t dw[4];
    } u{};
    u.hdr.opcode = is_recv ? static_cast<uint32_t>(SCHED_SCALEUP_RECV_ARC_CMD_UPDATE_NIC_COLL_CTXT)
                           : static_cast<uint32_t>(SCHED_SCALEUP_SEND_ARC_CMD_UPDATE_NIC_COLL_CTXT);
    u.hdr.engine_group_type =
        is_recv ? static_cast<uint32_t>(SCAL_NIC_RECEIVE_SCALE_UP_GROUP)
                : static_cast<uint32_t>(SCAL_NIC_SEND_SCALE_UP_GROUP);
    u.hdr.cmd_update_coll_ctxt.nic_opcode = NIC_CMD_UPDATE_COLL_CTXT;
    u.hdr.cmd_update_coll_ctxt.ctxt_id = is_recv ? res.recv_ctxt_id : res.send_ctxt_id;
    u.hdr.cmd_update_coll_ctxt.update_bitmap = bm;
    uint32_t k = 0u;
    if (bm & 0x01u) {
      u.dw[k++] = want_dw0;
      c_dw0 = want_dw0;
    }
    if (bm & 0x02u) {
      u.dw[k++] =
          comm_detail::encode_nic_sob_dw1(sm1_base, res.sob_ring_base + want_slot, is_recv);
      c_pos = want_slot;
    }
    if (bm & 0x08u) {
      u.dw[k++] = want_msb;
      c_msb = want_msb;
    }
    if (bm & 0x10u) {
      u.dw[k++] = want_stride;
      c_str = want_stride;
    }
    u.hdr.cmd_update_coll_ctxt.num_dwords = k;
    q.push_cmd(&u, static_cast<uint32_t>(sizeof(u.hdr) + k * 4u));
  }

  void push_coll_op_side(bool is_recv, uint32_t desc_idx, uint32_t slot, uint64_t addr,
                         size_t elems, uint32_t stride_elems, uint32_t dw0, bool force_rro0,
                         uint32_t ppr = 3u) const {
    const uint32_t msb = static_cast<uint32_t>(addr >> 32);
    maybe_update_ctxt_hot(is_recv, dw0, slot, msb, stride_elems);
    const auto geom = comm_detail::encode_coll_ops_geometry(elems, ppr, addr);
    SuArcCcb& q = is_recv ? su_recv : su_send;
    const uint32_t op = is_recv ? static_cast<uint32_t>(SCHED_SCALEUP_RECV_ARC_CMD_NIC_COLL_OPS)
                                : static_cast<uint32_t>(SCHED_SCALEUP_SEND_ARC_CMD_NIC_COLL_OPS);
    const uint32_t grp =
        is_recv ? static_cast<uint32_t>(SCAL_NIC_RECEIVE_SCALE_UP_GROUP)
                : static_cast<uint32_t>(SCAL_NIC_SEND_SCALE_UP_GROUP);
    const uint32_t cid = is_recv ? res.recv_ctxt_id : res.send_ctxt_id;

    if (geom.use_short_cmd) {
      struct __attribute__((aligned(4), packed)) {
        sched_arc_cmd_nic_coll_ops_t hdr;
        arc_cmd_coll_ops_short_t body;
      } c{};
      c.hdr.opcode = op;
      c.hdr.engine_group_type = grp;
      c.hdr.cmd_size = static_cast<uint32_t>(sizeof(c));
      c.body.cache_line_count = geom.cl_cnt;
      c.body.cache_line_remainder = geom.cl_rem;
      c.body.element_remainder = geom.el_rem;
      c.body.force_remote_rank_offset = force_rro0 ? 1u : 0u;
      c.body.coll_ctxt_id = cid;
      c.body.nic_opcode = 1u;
      c.body.comm_desc_index = desc_idx;
      c.body.buffer_addr_lsb = static_cast<uint32_t>((addr >> 4) & 0x0FFFFFFFu);
      q.push_cmd(&c, static_cast<uint32_t>(sizeof(c)));
    } else {
      struct __attribute__((aligned(4), packed)) {
        sched_arc_cmd_nic_coll_ops_t hdr;
        arc_cmd_coll_ops_long_t body;
      } c{};
      c.hdr.opcode = op;
      c.hdr.engine_group_type = grp;
      c.hdr.cmd_size = static_cast<uint32_t>(sizeof(c));
      c.body.addr_msb = static_cast<uint32_t>((addr >> 32) & 0x1FFFu);
      c.body.comm_desc_index = desc_idx;
      c.body.cache_line_remainder = geom.cl_rem;
      c.body.force_remote_rank_offset = force_rro0 ? 1u : 0u;
      c.body.coll_ctxt_id = cid;
      c.body.nic_opcode = NIC_CMD_COLL_OPS_LONG;
      c.body.buffer_addr_lsb = static_cast<uint32_t>(addr & 0xFFFFFFFFu);
      c.body.element_remainder = geom.el_rem;
      c.body.cache_line_count = geom.cl_cnt;
      q.push_cmd(&c, static_cast<uint32_t>(sizeof(c)));
    }
    // All 21 NICs advance DW1 by +1 on every COLL_OPS (silicon-proven [INV3]);
    // setting pos = slot + 1 leaves 64 at ring wrap so next slot=0 reloads DW1.
    if (is_recv) {
      recv_sob_pos = slot + 1u;
    } else {
      send_sob_pos = slot + 1u;
    }
  }

  // Updates eng_nic_scale_up glbl_ctxt_v1 on su_recv (for degraded 1..2 link peers)
  // and synchronizes su_send via init_ack_sob (21 NIC acks).
  void push_degraded_glbl_v1(uint32_t deg_peer, bool enable_degraded) const {
    struct __attribute__((aligned(4), packed)) GlblV1Cmd {
      sched_arc_cmd_update_nic_glbl_ctxt_t hdr;
      nic_glbl_ctxt_t g[24];
    } g1{};
    g1.hdr.opcode = SCHED_SCALEUP_RECV_ARC_CMD_UPDATE_NIC_GLBL_CTXT;
    g1.hdr.engine_group_type = SCAL_NIC_RECEIVE_SCALE_UP_GROUP;
    g1.hdr.cmd_size = static_cast<uint32_t>(sizeof(g1));
    g1.hdr.cmd_update_glbl_ctxt.nic_opcode = NIC_CMD_UPDATE_GLBL_CTXT;
    g1.hdr.cmd_update_glbl_ctxt.num_dwords = 24u;
    g1.hdr.so_lbw_address = comm_detail::to_lbu_addr(init_ack_sob.mmio_addr());
    for (uint32_t pm = 0u; pm < 8u; ++pm) {
      if (pm == my_mod) continue;
      uint32_t lp[3]{}, rp[3]{};
      const int nl = comm_detail::find_hls2_scaleup_links(my_mod, pm, lp, rp);
      for (int s = 0; s < nl; ++s) {
        g1.g[lp[s]].total_nic_count = 21u;
        g1.g[lp[s]].is_valid = 1u;
        g1.g[lp[s]].remote_dev_idx = pm;
        g1.g[lp[s]].sub_nic_idx = static_cast<uint32_t>(s);
        g1.g[lp[s]].ports_per_rank = 3u;
      }
    }
    if (enable_degraded) {
      const PeerInfo& pi = peers[deg_peer];
      const uint32_t pm = pi.module_id;
      uint32_t all_lp[3]{}, all_rp[3]{};
      const int all_nl = comm_detail::find_hls2_scaleup_links(my_mod, pm, all_lp, all_rp);
      for (int s = 0; s < all_nl; ++s) {
        // eng_nic_scale_up ignores NIC_CMD_UPDATE_GLBL_CTXT entries with is_valid=0 (retaining
        // the prior glbl_ctxt!), and COLL_OPS gates on dw6[remote_dev_idx].ce. Setting is_valid=1
        // with remote_dev_idx=my_mod forces the NIC to overwrite its glbl_ctxt and silence itself
        // (my_mod ALWAYS has ce=0 in every DW6!).
        g1.g[all_lp[s]] = nic_glbl_ctxt_t{};
        g1.g[all_lp[s]].total_nic_count = 21u;
        g1.g[all_lp[s]].is_valid = 1u;
        g1.g[all_lp[s]].remote_dev_idx = my_mod;
        g1.g[all_lp[s]].sub_nic_idx = 0u;
        g1.g[all_lp[s]].ports_per_rank = 3u;
      }
      for (int s = 0; s < pi.num_links; ++s) {
        const uint32_t hw = pi.hw_ports[static_cast<size_t>(s)];
        g1.g[hw].total_nic_count = 21u;
        g1.g[hw].is_valid = 1u;
        g1.g[hw].remote_dev_idx = pm;
        g1.g[hw].sub_nic_idx = static_cast<uint32_t>(s);
        g1.g[hw].ports_per_rank = static_cast<uint32_t>(pi.num_links);
      }
    }
    su_recv.push_cmd(&g1, static_cast<uint32_t>(sizeof(g1)));
    emit_wait_gp_sob(su_send, init_ack_sob, send_fence_mon, send_mon_cache, 21u, res.fence_aux,
                     /*auto_dec=*/true);
    if (!enable_degraded) {
      su_send.lbw(long_so_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), true));
      (void)next_long_so_target();
    }
  }

  // Issues a collective exchange across all peers, handling both the zero-overhead
  // healthy 3-link broadcast path AND any E5e degraded 1..2-link peer pairs cleanly.
  // Returns the SM3 comm_long_so target proving completion of ALL peers (+ optional EDMA).
  uint64_t emit_all_peer_rdv(uint64_t send_base, uint32_t send_desc, bool send_rro0,
                             size_t send_stride_bytes, uint64_t recv_base, uint32_t recv_desc,
                             bool recv_rro0, size_t recv_stride_bytes, size_t payload_bytes,
                             bool compact_recv_for_deg, bool also_edma_copy = false,
                             uint64_t edma_src = 0u, uint64_t edma_dst = 0u,
                             uint32_t edma_bytes = 0u) const {
    uint32_t eb = 2u;
    const uint32_t dw0 = comm_detail::dw0_for_transfer_bytes(payload_bytes, eb);
    const size_t elems = payload_bytes / eb;
    const uint32_t s_stride_el = static_cast<uint32_t>(send_stride_bytes / eb);
    const uint32_t r_stride_el = static_cast<uint32_t>(recv_stride_bytes / eb);

    uint64_t last_t = long_so_target;
    if (num_3link_peers > 0u || also_edma_copy) {
      const uint32_t slot = alloc_sob_slot();
      uint16_t exp_sigs = 0u;
      if (also_edma_copy && edma_bytes > 0u) {
        const uint64_t slot_mmio =
            sm1_base + static_cast<uint64_t>(res.sob_ring_base + slot) * 4ULL;
        emit_edma_lin_copy(edma_src, edma_dst, edma_bytes, slot_mmio);
        exp_sigs += static_cast<uint16_t>(edma_signals_per_cmd);
      }
      if (num_3link_peers > 0u) {
        push_coll_op_side(/*is_recv=*/false, send_desc, slot, send_base, elems, s_stride_el, dw0,
                          send_rro0, 3u);
        push_coll_op_side(/*is_recv=*/true, recv_desc, slot, recv_base, elems, r_stride_el, dw0,
                          recv_rro0, 3u);
        exp_sigs += static_cast<uint16_t>(6u * num_3link_peers);
      }
      last_t = arm_slot_monitor(slot, exp_sigs);
    }

    // Sub-step B (only when degraded 1..2-link peers exist, e.g. E5e):
    for (uint32_t p : degraded_peers) {
      const uint32_t k = static_cast<uint32_t>(peers[p].num_links);
      const uint32_t d_idx =
          comm_detail::kScaleUpDescSinglePeerBase + comm_detail::peer_slot_for(rank, p);
      if (last_t > 0u) {
        emit_wait_self_lso(last_t, /*is_send=*/true);
        emit_wait_self_lso(last_t, /*is_send=*/false);
      }
      push_degraded_glbl_v1(p, /*enable_degraded=*/true);
      const uint32_t slot_d = alloc_sob_slot();
      const uint64_t p_send_va =
          send_rro0 ? send_base : (send_base + static_cast<uint64_t>(p) * send_stride_bytes);
      const uint32_t recv_idx =
          compact_recv_for_deg ? comm_detail::peer_slot_for(rank, p) : p;
      const uint64_t p_recv_va =
          recv_rro0 ? recv_base : (recv_base + static_cast<uint64_t>(recv_idx) * recv_stride_bytes);
      push_coll_op_side(/*is_recv=*/false, d_idx, slot_d, p_send_va, elems, s_stride_el, dw0,
                        /*force_rro0=*/true, k);
      push_coll_op_side(/*is_recv=*/true, d_idx, slot_d, p_recv_va, elems, r_stride_el, dw0,
                        /*force_rro0=*/true, k);
      const uint64_t t_d = arm_slot_monitor(slot_d, static_cast<uint16_t>(2u * k));
      emit_wait_self_lso(t_d, /*is_send=*/false);
      push_degraded_glbl_v1(p, /*enable_degraded=*/false);
      last_t = long_so_target;
    }
    return last_t;
  }

  // ---- network_edma_0 LIN_OPS_V3 & SIBO_OPS_V3 emitters --------------------
  void precheck_edma_va_pair(const char* op_name, uint64_t src, uint64_t dst, size_t bytes) const {
    if (bytes == 0u) return;
    if (!comm_detail::can_edma_access_va_span(src, dst, bytes)) {
      throw std::invalid_argument(
          std::string(op_name) +
          ": EDMA requires HBM device VAs (< 0xFFF0000000000000) with matching [63:56]");
    }
  }

  void emit_edma_lin_op(uint64_t src, uint64_t dst, uint32_t input_bytes, uint32_t in_ds,
                        uint32_t out_ds, uint32_t dtype, uint32_t red_ind, uint32_t red_op,
                        uint64_t signal_sob_mmio) const {
    const size_t dst_span =
        (in_ds == NIC_EDMA_16BITS && out_ds == NIC_EDMA_32BITS)
            ? static_cast<size_t>(input_bytes) * 2u
            : ((in_ds == NIC_EDMA_32BITS && out_ds == NIC_EDMA_16BITS)
                   ? static_cast<size_t>(input_bytes) / 2u
                   : static_cast<size_t>(input_bytes));
    precheck_edma_va_pair("scaleup_arc::edma_lin", src, dst,
                          std::max<size_t>(input_bytes, dst_span));
    struct __attribute__((aligned(4), packed)) EdmaLinCmd {
      sched_arc_cmd_nic_edma_ops_t hdr;
      arc_cmd_nic_edma_lin_ops_v3_t op;
    } cmd{};
    cmd.hdr.opcode = SCHED_SCALEUP_SEND_ARC_CMD_NIC_EDMA_OPS;
    cmd.hdr.engine_group_type = SCAL_EDMA_NETWORK_SCALE_UP_SEND_GROUP0;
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
    su_send.push_cmd(&cmd, static_cast<uint32_t>(sizeof(EdmaLinCmd)));
  }

  void emit_edma_lin_copy(uint64_t src, uint64_t dst, uint32_t bytes,
                          uint64_t signal_sob_mmio) const {
    emit_edma_lin_op(src, dst, bytes, NIC_EDMA_8BITS, NIC_EDMA_8BITS, NIC_EDMA_UNSIGNED, 0u, 0u,
                     signal_sob_mmio);
  }

  void emit_edma_sibo_fp32(uint32_t pool_id, uint32_t sibo_index, uint64_t src_row0_va,
                           uint64_t dst_va, uint32_t bytes) const {
    precheck_edma_va_pair("scaleup_arc::sibo_fp32", src_row0_va, dst_va, bytes);
    struct __attribute__((aligned(4), packed)) EdmaSiboCmd {
      sched_arc_cmd_nic_edma_ops_t hdr;
      arc_cmd_nic_edma_sibo_ops_v3_t op;
    } cmd{};
    cmd.hdr.opcode = SCHED_SCALEUP_SEND_ARC_CMD_NIC_EDMA_OPS;
    cmd.hdr.engine_group_type = SCAL_EDMA_NETWORK_SCALE_UP_SEND_GROUP0;
    cmd.hdr.cmd_size = static_cast<uint32_t>(sizeof(EdmaSiboCmd));
    cmd.op.opcode = NIC_EDMA_CMD_SIBO_OPS_V3;
    cmd.op.sob_base = 0u;
    cmd.op.sob_index = res.sibo_done_rel_idx;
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
    su_send.push_cmd(&cmd, static_cast<uint32_t>(sizeof(EdmaSiboCmd)));
  }

  uint64_t arm_edma_done_to_long_so() const {
    const uint16_t sigs = static_cast<uint16_t>(edma_signals_per_cmd);
    su_send.lbw(comm_detail::sm_mon_arm(sm1_base, edma_lso_mon.mon_idx),
                comm_detail::encode_mon_arm_ge(edma_done_sob.so_idx, sigs));
    const uint64_t tgt = next_long_so_target();
    edma_lso_pending_target = tgt;
    return tgt;
  }

  void ensure_inbox_buf() const {
    if (inbox_buf.size() > 0u) return;
    inbox_buf = DeviceBuffer(*dev, static_cast<uint64_t>(kInboxRowBytes) * world_size *
                                       kNumInboxSlots);
    Stream zs(*dev);
    zs.zero(inbox_buf, 0u, inbox_buf.size());
    zs.synchronize();
  }

  void ensure_red_stage_buf() const {
    if (red_stage_buf.size() > 0u) return;
    red_stage_buf = DeviceBuffer(*dev, static_cast<uint64_t>(kRedStageChunkBytes) * world_size *
                                           red_stage_banks);
    Stream zs(*dev);
    zs.zero(red_stage_buf, 0u, red_stage_buf.size());
    zs.synchronize();
  }

  void ensure_legacy_edma_bufs() const {
    if (red_fp32_buf.size() > 0u && red_zero_buf.size() > 0u) return;
    red_fp32_buf = DeviceBuffer(*dev, static_cast<uint64_t>(kRedStageChunkBytes) * 2u);
    red_zero_buf = DeviceBuffer(*dev, static_cast<uint64_t>(kRedStageChunkBytes) * 2u);
    Stream zs(*dev);
    zs.zero(red_fp32_buf, 0u, red_fp32_buf.size());
    zs.zero(red_zero_buf, 0u, red_zero_buf.size());
    zs.synchronize();
  }

  // Canonical ascending 0..W-1 FP32-accumulated LIN_OPS_V3 reduction on scaleup_send.
  // Used ONLY when attached_rt == nullptr (detached mode, e.g. --test-subdomains or
  // detached tail crossover test). Signals edma_done_sob on completion.
  void emit_legacy_edma_reduce(uint64_t local_src, uint64_t dst, size_t slice_bytes,
                               hcclDataType_t dtype, uint64_t peer_stage_base,
                               size_t peer_stage_stride) const {
    if (slice_bytes == 0u) return;
    if (!edma_ready) {
      throw std::runtime_error("scaleup_arc: network_edma_0 unavailable for detached reduction");
    }
    ensure_legacy_edma_bufs();
    const bool is_bf16 = (dtype == hcclBfloat16);
    const uint16_t sigs = static_cast<uint16_t>(edma_signals_per_cmd);
    const uint64_t acc_va = red_fp32_buf.address();
    const uint64_t step_mmio = edma_step_sob.mmio_addr();
    const uint64_t done_mmio = edma_done_sob.mmio_addr();
    auto rank_src_va = [&](uint32_t r) noexcept -> uint64_t {
      if (r == rank) return local_src;
      return peer_stage_base +
             static_cast<uint64_t>(comm_detail::peer_slot_for(rank, r)) * peer_stage_stride;
    };

    if (is_bf16) {
      const uint32_t bf16_bytes = static_cast<uint32_t>(slice_bytes);
      const uint32_t fp32_bytes = bf16_bytes * 2u;
      emit_edma_lin_copy(red_zero_buf.address(), acc_va, fp32_bytes, step_mmio);
      for (uint32_t r = 0u; r < world_size; ++r) {
        emit_wait_gp_sob(su_send, edma_step_sob, send_fence_mon, send_mon_cache, sigs,
                         res.fence_edma, /*auto_dec=*/true);
        emit_edma_lin_op(rank_src_va(r), acc_va, bf16_bytes, NIC_EDMA_16BITS, NIC_EDMA_32BITS,
                         NIC_EDMA_BF, /*red_ind=*/1u, /*red_op=*/0u, step_mmio);
      }
      emit_wait_gp_sob(su_send, edma_step_sob, send_fence_mon, send_mon_cache, sigs,
                       res.fence_edma, /*auto_dec=*/true);
      emit_edma_lin_op(acc_va, dst, fp32_bytes, NIC_EDMA_32BITS, NIC_EDMA_16BITS, NIC_EDMA_BF,
                       /*red_ind=*/0u, /*red_op=*/0u, done_mmio);
    } else {
      const uint32_t fp32_bytes = static_cast<uint32_t>(slice_bytes);
      emit_edma_lin_copy(rank_src_va(0u), acc_va, fp32_bytes, step_mmio);
      for (uint32_t r = 1u; r < world_size; ++r) {
        emit_wait_gp_sob(su_send, edma_step_sob, send_fence_mon, send_mon_cache, sigs,
                         res.fence_edma, /*auto_dec=*/true);
        emit_edma_lin_op(rank_src_va(r), acc_va, fp32_bytes, NIC_EDMA_32BITS, NIC_EDMA_32BITS,
                         NIC_EDMA_FP, /*red_ind=*/1u, /*red_op=*/0u, step_mmio);
      }
      emit_wait_gp_sob(su_send, edma_step_sob, send_fence_mon, send_mon_cache, sigs,
                       res.fence_edma, /*auto_dec=*/true);
      emit_edma_lin_copy(acc_va, dst, fp32_bytes, done_mmio);
    }
  }

  // ---- 24-TPC mme_attention1 reduction & PendingTpcTracker helpers ---------
  bool can_use_tpc_reduce() const noexcept {
    DirectRuntime* rt = attached_rt.load(std::memory_order_acquire);
    return rt != nullptr && rt->hcl_bridge_enabled();
  }

  bool can_use_sibo_fp32(hcclDataType_t dtype, size_t slice_bytes) const noexcept {
    if (!(sibo_ready && dtype == hcclFloat32 && slice_bytes >= 256u &&
          (slice_bytes % 128u) == 0u)) {
      return false;
    }
    if (world_size > 4u && can_use_tpc_reduce() && slice_bytes > 256u * 1024u) {
      return false;
    }
    return true;
  }

  uint32_t tpc_reduce_out_long_so(const DirectRuntime& rt) const noexcept {
    if (rt.comm_tpc_lane_enabled()) return rt.comm_tpc_long_so();
    const uint32_t bridge_lane = (lane_id < rt.hcl_bridge_lanes()) ? lane_id : 0u;
    return rt.hcl_out_long_so(bridge_lane);
  }

  static comm_detail::PendingTpcRef to_tpc_ref(const LongSoRef& r) noexcept {
    return comm_detail::PendingTpcRef{r.sm_base, r.sm_idx, r.so_idx, r.target};
  }

  static LongSoRef from_tpc_ref(const comm_detail::PendingTpcRef& r) noexcept {
    return LongSoRef{r.sm_base, r.sm_idx, r.so_idx, r.target};
  }

  void merge_sibling_tpc_hazards(uint64_t read_lo, size_t read_bytes, uint64_t write_lo,
                                 size_t write_bytes, uint32_t same_write_lane_so_idx) const {
    const Impl* sib = sibling_lane.load(std::memory_order_acquire);
    if (!sib) return;
    std::array<comm_detail::PendingTpcRef, comm_detail::PendingTpcTracker::kMaxEntries> waits{};
    size_t n = 0u;
    {
      std::lock_guard<std::mutex> slk(sib->tpc_mu);
      n = sib->tpc_tracker.collect_buffer_hazards_readonly(
          read_lo, read_bytes, write_lo, write_bytes, same_write_lane_so_idx, waits.data(), 0u);
    }
    for (size_t i = 0u; i < n; ++i) {
      merge_pending_wait(from_tpc_ref(waits[i]));
    }
  }

  void merge_tpc_hazards(uint64_t read_lo, size_t read_bytes, uint64_t write_lo,
                         size_t write_bytes, uint32_t same_write_lane_so_idx,
                         size_t reuse_inbox_slot, bool reuse_stage) const {
    std::array<comm_detail::PendingTpcRef, comm_detail::PendingTpcTracker::kMaxEntries> waits{};
    size_t n = 0u;
    {
      std::lock_guard<std::mutex> lk(tpc_mu);
      n = tpc_tracker.collect_hazards_and_prune(
          read_lo, read_bytes, write_lo, write_bytes, same_write_lane_so_idx, reuse_inbox_slot,
          reuse_stage, waits.data());
    }
    for (size_t i = 0u; i < n; ++i) {
      merge_pending_wait(from_tpc_ref(waits[i]));
    }
    merge_sibling_tpc_hazards(read_lo, read_bytes, write_lo, write_bytes, same_write_lane_so_idx);
  }

  void merge_and_clear_last_tpc() const {
    std::array<comm_detail::PendingTpcRef, comm_detail::PendingTpcTracker::kMaxEntries> waits{};
    size_t n = 0u;
    {
      std::lock_guard<std::mutex> lk(tpc_mu);
      n = tpc_tracker.collect_all_and_clear(waits.data());
    }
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
        wait_sm3_long_so_ref(LongSoRef{sm3_base, 3u, tpc_reduce_out_long_so(rt),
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
            "/g2m_comm_inbox_reduce_bf16_gaudi2.o",
            rt.sram_code_pool_stats().enabled);
      }
      isa = tpc_bf16_isa;
    } else {
      if (tpc_f32_isa == 0u) {
        tpc_f32_isa = rt.load_tpc_elf(
            g2m::resolve_tpc_obj_dir({}, "g2m_comm_reduce_f32_gaudi2.o") +
            "/g2m_comm_reduce_f32_gaudi2.o",
            rt.sram_code_pool_stats().enabled);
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
        static_cast<uint32_t>((is_inbox ? kInboxRowBytes : kRedStageChunkBytes) / elem_b);
    const uint32_t stage_rows = (is_inbox ? kNumInboxSlots : red_stage_banks) * world_size;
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
    // Serialize shared DirectRuntime plan preparation & submission across Lane 0 and Lane 1
    // host threads (DirectPlan::prepare touches mme_attention0 & submit_comm_tpc_after_hcl
    // shares mme_attention1).
    std::unique_lock<std::mutex> rlk;
    if (rt_mu) rlk = std::unique_lock<std::mutex>(*rt_mu);
    const uint32_t elem_b = is_bf16 ? 2u : 4u;
    const uint32_t n_elems = static_cast<uint32_t>(slice_bytes / elem_b);
    TpcReduceCacheEntry& entry =
        get_or_build_tpc_reduce_plan(rt, is_bf16, is_inbox, local_src, dst, n_elems, slot_base);
    uint64_t tpc_done_seq = 0u;
    if (rt.comm_tpc_lane_enabled()) {
      tpc_done_seq =
          rt.submit_comm_tpc_after_hcl(res.sm3_long_so_idx, wait_comm_target_val, *entry.plan);
    } else {
      const uint32_t bridge_lane = (lane_id < rt.hcl_bridge_lanes()) ? lane_id : 0u;
      rt.submit_plan_after_hcl(res.sm3_long_so_idx, wait_comm_target_val, *entry.plan,
                               /*signal_host=*/false, &tpc_done_seq, /*also_fence63=*/true,
                               /*next_flush=*/{}, /*wait_lane=*/bridge_lane,
                               /*out_lane=*/bridge_lane);
    }
    if (wait_comm_target_val > last_tpc_comm_lso) last_tpc_comm_lso = wait_comm_target_val;
    entry.last_submit_seq = tpc_done_seq;
    return tpc_done_seq;
  }

  void attach_direct_runtime(DirectRuntime* rt) {
    if (attached_rt.load(std::memory_order_acquire) == rt) return;
    synchronize();
    std::unique_lock<std::mutex> rlk;
    if (rt_mu) rlk = std::unique_lock<std::mutex>(*rt_mu);
    tpc_plan_cache.clear();
    tpc_cache_tick = 0u;
    tpc_bf16_isa = 0u;
    tpc_f32_isa = 0u;
    for (auto& p : inbox_plans) p.reset();
    inbox_keys.fill(InboxPlanKey{});
    {
      std::lock_guard<std::mutex> lk(tpc_mu);
      tpc_tracker.clear_all();
    }
    attached_rt.store(rt, std::memory_order_release);
  }

  uint64_t local_red_stage_bank_base(uint32_t bank) const noexcept {
    return red_stage_buf.address() +
           static_cast<uint64_t>(bank * world_size) * kRedStageChunkBytes;
  }

  size_t check_reduce_args(const char* op_name, hcclDataType_t dtype, hcclRedOp_t op) const {
    if (op != hcclSum) {
      throw std::invalid_argument(std::string(op_name) + ": scaleup_arc supports hcclSum only");
    }
    if (dtype == hcclBfloat16) return 2u;
    if (dtype == hcclFloat32) {
      if (!enable_fp32_hw_rmw) {
        throw std::invalid_argument(std::string(op_name) +
                                    ": hcclFloat32 reduction disabled (enable_fp32_hw_rmw=false)");
      }
      return 4u;
    }
    throw std::invalid_argument(std::string(op_name) +
                                ": scaleup_arc supports hcclBfloat16/hcclFloat32 only");
  }

  // ---- AllGather (Direct Hardware RDV, ALL sizes 2B..32M, zero RTR) --------
  void all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count, hcclDataType_t dtype,
                  bool allow_rtr_elision) const {
    const size_t eb = dtype_bytes_checked(dtype, "scaleup_arc::all_gather");
    if (send_count == 0u) return;
    const size_t chunk_bytes = checked_mul(send_count, eb, "scaleup_arc::all_gather");
    const size_t total_bytes = checked_mul(chunk_bytes, world_size, "scaleup_arc::all_gather");
    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument("scaleup_arc::all_gather: null device address");
    }
    check_registered_bounds("scaleup_arc::all_gather(send)", send_addr, chunk_bytes);
    check_registered_bounds("scaleup_arc::all_gather(recv)", recv_addr, total_bytes);
    const uint64_t self_dst = recv_addr + static_cast<uint64_t>(rank) * chunk_bytes;
    const bool inplace = (send_addr == self_dst);
    if (!inplace && intervals_overlap_u64(send_addr, chunk_bytes, recv_addr, total_bytes)) {
      throw std::invalid_argument(
          "scaleup_arc::all_gather: send and recv must be canonical in-place or disjoint");
    }
    if (!inplace) {
      if (!edma_ready) {
        throw std::runtime_error("scaleup_arc::all_gather: OOP self-copy requires network_edma_0");
      }
      precheck_edma_va_pair("scaleup_arc::all_gather", send_addr, self_dst, chunk_bytes);
    }

    // Track hazards against any pending async TPC reductions on mme_attention1/0 (both lanes).
    drain_edma_lso_if_pending(/*both_streams=*/true);
    merge_tpc_hazards(send_addr, chunk_bytes, recv_addr, total_bytes, /*same_write_lane=*/0u,
                      kNumInboxSlots, /*reuse_stage=*/false);
    {
      std::lock_guard<std::mutex> lk(tpc_mu);
      tpc_tracker.mark_non_tpc_op();
    }
    emit_pending_waits_on_both();

    (void)emit_all_peer_rdv(send_addr, comm_detail::kScaleUpDescAllRank, /*send_rro0=*/true,
                            chunk_bytes, recv_addr, comm_detail::kScaleUpDescAllRank,
                            /*recv_rro0=*/false, chunk_bytes, chunk_bytes,
                            /*compact_recv_for_deg=*/false,
                            /*also_edma_copy=*/!inplace, send_addr, self_dst,
                            static_cast<uint32_t>(chunk_bytes));
    submit_both();

    ++ag_seq;
    if (chunk_bytes <= kInboxRowBytes) {
      stats.ag_inbox_fast_calls.fetch_add(1u, std::memory_order_relaxed);
      ag_epoch.note_other_alltoall(ag_seq);
    } else {
      const bool elided =
          allow_rtr_elision && ag_epoch.can_elide_rtr(true, recv_addr, total_bytes, ag_seq);
      ag_epoch.note_direct_ag(recv_addr, total_bytes, ag_seq);
      if (elided) stats.ag_direct_rtr_elided.fetch_add(1u, std::memory_order_relaxed);
      else stats.ag_direct_rtr_calls.fetch_add(1u, std::memory_order_relaxed);
    }
  }

  // ---- Small <=128 KiB ReduceScatter / AllReduce (Direct-Inbox RDV) --------
  void reduce_or_allreduce_small_inbox(uint64_t send_addr, uint64_t recv_addr, size_t payload_bytes,
                                       hcclDataType_t dtype, bool is_all_reduce) const {
    ensure_inbox_buf();
    const bool use_sibo = can_use_sibo_fp32(dtype, payload_bytes);
    const bool use_tpc = !use_sibo && can_use_tpc_reduce();
    const uint64_t local_src =
        is_all_reduce ? send_addr : (send_addr + static_cast<uint64_t>(rank) * payload_bytes);
    const size_t send_span = is_all_reduce ? payload_bytes : (payload_bytes * world_size);

    if (use_sibo) {
      precheck_edma_va_pair("scaleup_arc::small_inbox", local_src, inbox_buf.address(),
                            payload_bytes);
      precheck_edma_va_pair("scaleup_arc::small_inbox", inbox_buf.address(), recv_addr,
                            payload_bytes);
    } else if (!use_tpc) {
      ensure_legacy_edma_bufs();
      precheck_edma_va_pair("scaleup_arc::small_inbox", local_src, red_fp32_buf.address(),
                            payload_bytes);
      precheck_edma_va_pair("scaleup_arc::small_inbox", red_fp32_buf.address(), recv_addr,
                            payload_bytes);
    }

    const size_t islot = inbox_slot_cursor;
    inbox_slot_cursor = (inbox_slot_cursor + 1u) % kNumInboxSlots;
    const uint32_t slot_base = static_cast<uint32_t>(islot * world_size);
    const uint64_t slot_inbox_base =
        inbox_buf.address() + static_cast<uint64_t>(slot_base) * kInboxRowBytes;

    DirectRuntime* rt_snap = attached_rt.load(std::memory_order_acquire);
    const uint32_t same_lane =
        (use_tpc && rt_snap != nullptr) ? tpc_reduce_out_long_so(*rt_snap) : 0u;
    drain_edma_lso_if_pending(/*both_streams=*/true);
    // Split external waits vs local TPC hazards for small_inbox:
    //   - External waits (wait_long_so from user compute): wait on BOTH su_send & su_recv.
    //   - Pending TPC writing send_addr (RAW) or reading recv_addr (WAR): only su_send
    //     reads send_addr (and SIBO/EDMA writes recv_addr); su_recv writes ONLY into the
    //     disjoint inbox_buf[islot] and only needs to wait if a prior TPC is still reading
    //     that exact `islot`! Keeping su_recv unfenced lets RECV_RDV(l+1) arm in NIC SRAM
    //     in parallel with TPC(l) (cuts ~4-5 us/layer on 16K AR40L_IP).
    emit_pending_waits_on_both();
    if (use_tpc) {
      // Check inbox slot wraparound FIRST (if pruned here, emit on both su_recv & su_send).
      std::array<comm_detail::PendingTpcRef, comm_detail::PendingTpcTracker::kMaxEntries> rw{};
      size_t n_rw = 0u;
      std::array<comm_detail::PendingTpcRef, comm_detail::PendingTpcTracker::kMaxEntries> sw{};
      size_t n_sw = 0u;
      {
        std::lock_guard<std::mutex> lk(tpc_mu);
        n_rw = tpc_tracker.collect_hazards_and_prune(
            /*read_lo=*/0u, 0u, /*write_lo=*/0u, 0u, /*same_write_lane=*/0u, islot,
            /*reuse_stage=*/false, rw.data());
        n_sw = tpc_tracker.collect_hazards_and_prune(
            send_addr, send_span, recv_addr, payload_bytes, same_lane, kNumInboxSlots,
            /*reuse_stage=*/false, sw.data());
      }
      if (const Impl* sib = sibling_lane.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> slk(sib->tpc_mu);
        n_sw = sib->tpc_tracker.collect_buffer_hazards_readonly(
            send_addr, send_span, recv_addr, payload_bytes, same_lane, sw.data(), n_sw);
      }
      for (size_t i = 0u; i < n_rw; ++i) {
        const LongSoRef ref = from_tpc_ref(rw[i]);
        emit_wait_long_so(su_recv, ref, res.long_mon_recv, recv_lmon_cache, res.fence_dep);
        emit_wait_long_so(su_send, ref, res.long_mon_send, send_lmon_cache, res.fence_dep);
      }
      // Check send/recv buffer RAW/WAR/WAW hazards (only su_send reads send_addr; su_recv
      // writes into disjoint inbox_buf[islot] and stays unfenced to arm RECV_RDV early!).
      for (size_t i = 0u; i < n_sw; ++i) {
        emit_wait_long_so(su_send, from_tpc_ref(sw[i]), res.long_mon_send, send_lmon_cache,
                          res.fence_dep);
      }
    } else {
      merge_tpc_hazards(send_addr, send_span, recv_addr, payload_bytes, /*same_write_lane=*/0u,
                        islot, /*reuse_stage=*/false);
      emit_pending_waits_on_both();
    }

    const uint32_t recv_desc =
        use_sibo ? comm_detail::kScaleUpDescAllRank : comm_detail::kScaleUpDescAllCompact;
    const uint64_t my_sibo_row =
        slot_inbox_base + static_cast<uint64_t>(rank) * kInboxRowBytes;

    // For SIBO, overlap local_src -> inbox[slot_base + rank] EDMA copy with RDV P1 on the SAME SOB!
    const uint64_t t_p1 = emit_all_peer_rdv(
        send_addr, comm_detail::kScaleUpDescAllRank, /*send_rro0=*/is_all_reduce, payload_bytes,
        slot_inbox_base, recv_desc, /*recv_rro0=*/false, kInboxRowBytes, payload_bytes,
        /*compact_recv_for_deg=*/!use_sibo,
        /*also_edma_copy=*/use_sibo, local_src, my_sibo_row, static_cast<uint32_t>(payload_bytes));

    ++ag_seq;
    ag_epoch.note_other_alltoall(ag_seq);

    if (use_sibo) {
      drain_edma_lso_if_pending();
      emit_wait_self_lso(t_p1, /*is_send=*/true);
      emit_edma_sibo_fp32(/*pool_id=*/0u, slot_base, slot_inbox_base, recv_addr,
                          static_cast<uint32_t>(payload_bytes));
      (void)arm_edma_done_to_long_so();
      {
        std::lock_guard<std::mutex> lk(tpc_mu);
        tpc_tracker.mark_non_tpc_op();
      }
      submit_both();
      if (is_all_reduce) stats.ar_sibo_fp32_calls.fetch_add(1u, std::memory_order_relaxed);
      else stats.rs_sibo_fp32_calls.fetch_add(1u, std::memory_order_relaxed);
      return;
    }

    if (use_tpc && rt_snap != nullptr) {
      submit_both();
      const uint64_t tpc_seq = launch_tpc_reduce(*rt_snap, t_p1, dtype == hcclBfloat16,
                                                 /*is_inbox=*/true, local_src, recv_addr,
                                                 payload_bytes, slot_base);
      const LongSoRef tpc_ref{sm3_base, 3u, tpc_reduce_out_long_so(*rt_snap), tpc_seq};
      {
        std::lock_guard<std::mutex> lk(tpc_mu);
        tpc_tracker.record_inbox(islot, to_tpc_ref(tpc_ref), local_src, payload_bytes, recv_addr,
                                 payload_bytes);
      }
      if (is_all_reduce) stats.ar_inbox_tpc_fast_calls.fetch_add(1u, std::memory_order_relaxed);
      else stats.rs_inbox_tpc_fast_calls.fetch_add(1u, std::memory_order_relaxed);
      return;
    }

    // Detached fallback: canonical LIN_OPS_V3 FP32 reduction on scaleup_send.
    drain_edma_lso_if_pending();
    emit_wait_self_lso(t_p1, /*is_send=*/true);
    emit_legacy_edma_reduce(local_src, recv_addr, payload_bytes, dtype, slot_inbox_base,
                            kInboxRowBytes);
    (void)arm_edma_done_to_long_so();
    {
      std::lock_guard<std::mutex> lk(tpc_mu);
      tpc_tracker.mark_non_tpc_op();
    }
    submit_both();
    if (is_all_reduce) stats.ar_inbox_edma_fast_calls.fetch_add(1u, std::memory_order_relaxed);
    else stats.rs_inbox_edma_fast_calls.fetch_add(1u, std::memory_order_relaxed);
  }

  // ---- Large >128 KiB ReduceScatter (K=4/K=2 Zero-Bubble Pipelined RDV) ----
  void reduce_scatter_pipelined(uint64_t send_addr, uint64_t recv_addr, size_t chunk_bytes,
                                hcclDataType_t dtype, size_t elem_bytes) const {
    ensure_red_stage_buf();
    const bool use_tpc_base = can_use_tpc_reduce();
    if (!use_tpc_base && !edma_ready) {
      throw std::runtime_error("scaleup_arc::reduce_scatter: no reduction engine available");
    }
    const size_t slice_bytes =
        comm_detail::choose_edma_reduce_slice_bytes(chunk_bytes, kRedStageChunkBytes, elem_bytes);
    const size_t total_slices = (chunk_bytes + slice_bytes - 1u) / slice_bytes;
    const uint64_t my_src_base = send_addr + static_cast<uint64_t>(rank) * chunk_bytes;

    if (can_use_sibo_fp32(dtype, slice_bytes)) {
      precheck_edma_va_pair("scaleup_arc::reduce_scatter", my_src_base, red_stage_buf.address(),
                            chunk_bytes);
      precheck_edma_va_pair("scaleup_arc::reduce_scatter", red_stage_buf.address(), recv_addr,
                            chunk_bytes);
    }
    if (!use_tpc_base) {
      ensure_legacy_edma_bufs();
      precheck_edma_va_pair("scaleup_arc::reduce_scatter", my_src_base, red_fp32_buf.address(),
                            chunk_bytes);
      precheck_edma_va_pair("scaleup_arc::reduce_scatter", red_fp32_buf.address(), recv_addr,
                            chunk_bytes);
    }

    // Drain any previous pending TPC/EDMA ops before starting K-bank RS (+ sibling user-buffer hazards).
    drain_edma_lso_if_pending(/*both_streams=*/true);
    merge_and_clear_last_tpc();
    merge_sibling_tpc_hazards(send_addr, chunk_bytes * world_size, recv_addr, chunk_bytes, 0u);
    emit_pending_waits_on_both();
    ++ag_seq;
    ag_epoch.note_other_alltoall(ag_seq);

    bool used_sibo = false;
    bool used_tpc = false;
    bool used_legacy_edma = false;
    std::array<LongSoRef, kRedStageBanks> tpc_bank_ref{};
    bool inflight_edma = false;
    bool ended_on_tpc = false;
    LongSoRef last_tpc_ref{};
    const uint32_t banks = red_stage_banks;

    // Pure TPC fast-path: pre-post up to K RDV slices ahead with ZERO wire bubbles!
    const bool pure_tpc = use_tpc_base && !can_use_sibo_fp32(dtype, slice_bytes);
    if (pure_tpc && !any_degraded_pair) {
      std::vector<uint64_t> p1_targets(total_slices, 0u);
      auto post_p1 = [&](size_t idx) {
        const size_t s_off = idx * slice_bytes;
        const size_t cur = std::min(slice_bytes, chunk_bytes - s_off);
        const uint32_t bank = static_cast<uint32_t>(idx & (banks - 1u));
        if (tpc_bank_ref[bank].valid()) {
          emit_wait_long_so(su_recv, tpc_bank_ref[bank], res.long_mon_recv, recv_lmon_cache,
                            res.fence_dep);
          tpc_bank_ref[bank] = LongSoRef{};
        }
        p1_targets[idx] = emit_all_peer_rdv(
            send_addr + s_off, comm_detail::kScaleUpDescAllRank, /*send_rro0=*/false, chunk_bytes,
            local_red_stage_bank_base(bank), comm_detail::kScaleUpDescAllCompact,
            /*recv_rro0=*/false, kRedStageChunkBytes, cur, /*compact_recv_for_deg=*/true);
      };
      const size_t pre = std::min<size_t>(banks, total_slices);
      for (size_t j = 0u; j < pre; ++j) post_p1(j);
      submit_both();

      for (size_t i = 0u; i < total_slices; ++i) {
        const size_t s_off = i * slice_bytes;
        const size_t cur = std::min(slice_bytes, chunk_bytes - s_off);
        const uint32_t bank = static_cast<uint32_t>(i & (banks - 1u));
        DirectRuntime* rt_snap = attached_rt.load(std::memory_order_acquire);
        const uint64_t tpc_seq = launch_tpc_reduce(
            *rt_snap, p1_targets[i], dtype == hcclBfloat16, /*is_inbox=*/false,
            my_src_base + s_off, recv_addr + s_off, cur, bank * world_size);
        last_tpc_ref = LongSoRef{sm3_base, 3u, tpc_reduce_out_long_so(*rt_snap), tpc_seq};
        tpc_bank_ref[bank] = last_tpc_ref;
        if (i + banks < total_slices) {
          post_p1(i + banks);
          submit_both();
        }
      }
      {
        std::lock_guard<std::mutex> lk(tpc_mu);
        tpc_tracker.record_stage(to_tpc_ref(last_tpc_ref), my_src_base, chunk_bytes, recv_addr,
                                 chunk_bytes);
      }
      stats.rs_tpc_pipelined_calls.fetch_add(1u, std::memory_order_relaxed);
      return;
    }

    // Mixed SIBO / TPC-tail / Detached-EDMA / Degraded K-bank loop:
    // Pre-posts up to K RDV slices ahead; bank reuse after EDMA/SIBO synchronizes
    // via private SM1 bank_free_sob (never racing comm_long_so with concurrent RDVs!).
    std::vector<uint64_t> p1_targets(total_slices, 0u);
    auto post_p1_gen = [&](size_t idx, bool wait_bank_free_sob) {
      const size_t s_off = idx * slice_bytes;
      const size_t cur = std::min(slice_bytes, chunk_bytes - s_off);
      const uint32_t bank = static_cast<uint32_t>(idx & (banks - 1u));
      if (tpc_bank_ref[bank].valid()) {
        emit_wait_long_so(su_recv, tpc_bank_ref[bank], res.long_mon_recv, recv_lmon_cache,
                          res.fence_dep);
        tpc_bank_ref[bank] = LongSoRef{};
      }
      if (wait_bank_free_sob) {
        emit_wait_gp_sob(su_recv, bank_free_sob, recv_fence_mon, recv_mon_cache, 1u,
                         res.fence_aux, /*auto_dec=*/true);
      }
      const bool slice_sibo = can_use_sibo_fp32(dtype, cur);
      const uint32_t rdesc =
          slice_sibo ? comm_detail::kScaleUpDescAllRank : comm_detail::kScaleUpDescAllCompact;
      p1_targets[idx] = emit_all_peer_rdv(
          send_addr + s_off, comm_detail::kScaleUpDescAllRank, /*send_rro0=*/false, chunk_bytes,
          local_red_stage_bank_base(bank), rdesc, /*recv_rro0=*/false, kRedStageChunkBytes, cur,
          /*compact_recv_for_deg=*/!slice_sibo);
    };

    const size_t pre = std::min<size_t>(banks, total_slices);
    for (size_t j = 0u; j < pre; ++j) post_p1_gen(j, /*wait_bank_free_sob=*/false);
    submit_both();

    for (size_t i = 0u; i < total_slices; ++i) {
      const size_t s_off = i * slice_bytes;
      const size_t cur = std::min(slice_bytes, chunk_bytes - s_off);
      const uint32_t bank = static_cast<uint32_t>(i & (banks - 1u));
      const bool slice_sibo = can_use_sibo_fp32(dtype, cur);
      const bool slice_tpc = !slice_sibo && use_tpc_base;

      // Drain prior EDMA/SIBO (i-1), freeing bank ((i-1) & (banks-1)) so we can immediately
      // pre-post P1(i - 1 + K) ahead of its reduction!
      bool drained_edma_this_iter = false;
      if (inflight_edma) {
        emit_wait_gp_sob(su_send, edma_done_sob, send_fence_mon, send_mon_cache,
                         static_cast<uint16_t>(edma_signals_per_cmd), res.fence_edma,
                         /*auto_dec=*/true);
        inflight_edma = false;
        drained_edma_this_iter = true;
        if (i >= 1u && (i - 1u) + banks < total_slices) {
          su_send.lbw(bank_free_sob.mmio_addr(),
                      comm_detail::encode_sob_add(static_cast<int16_t>(1), false));
          post_p1_gen((i - 1u) + banks, /*wait_bank_free_sob=*/true);
          submit_both();
        }
      }

      if (slice_sibo) {
        used_sibo = true;
        const uint64_t my_row_va =
            local_red_stage_bank_base(bank) + static_cast<uint64_t>(rank) * kRedStageChunkBytes;
        emit_edma_lin_copy(my_src_base + s_off, my_row_va, static_cast<uint32_t>(cur),
                           edma_step_sob.mmio_addr());
        emit_wait_self_lso(p1_targets[i], /*is_send=*/true);
        emit_wait_gp_sob(su_send, edma_step_sob, send_fence_mon, send_mon_cache,
                         static_cast<uint16_t>(edma_signals_per_cmd), res.fence_edma,
                         /*auto_dec=*/true);
        emit_edma_sibo_fp32(/*pool_id=*/1u, bank * world_size, local_red_stage_bank_base(bank),
                            recv_addr + s_off, static_cast<uint32_t>(cur));
        inflight_edma = true;
        ended_on_tpc = false;
      } else if (slice_tpc) {
        used_tpc = true;
        // When transitioning from prior SIBO/EDMA to a TPC slice (e.g. 4c non-128B tail),
        // chain su_send (which just drained edma_done_sob) + p1_targets[i] onto a fresh
        // SM3 comm_long_so bump so TPC(i) causally proves ALL prior EDMA/SIBO slices finished!
        uint64_t tpc_wait_lso = p1_targets[i];
        if (drained_edma_this_iter) {
          emit_wait_self_lso(p1_targets[i], /*is_send=*/true);
          su_send.lbw(long_so_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), true));
          tpc_wait_lso = next_long_so_target();
        }
        submit_both();
        DirectRuntime* rt_snap = attached_rt.load(std::memory_order_acquire);
        const uint64_t tpc_seq = launch_tpc_reduce(
            *rt_snap, tpc_wait_lso, dtype == hcclBfloat16, /*is_inbox=*/false,
            my_src_base + s_off, recv_addr + s_off, cur, bank * world_size);
        last_tpc_ref = LongSoRef{sm3_base, 3u, tpc_reduce_out_long_so(*rt_snap), tpc_seq};
        tpc_bank_ref[bank] = last_tpc_ref;
        ended_on_tpc = true;
        if (i + banks < total_slices) {
          post_p1_gen(i + banks, /*wait_bank_free_sob=*/false);
          submit_both();
        }
      } else {
        used_legacy_edma = true;
        emit_wait_self_lso(p1_targets[i], /*is_send=*/true);
        emit_legacy_edma_reduce(my_src_base + s_off, recv_addr + s_off, cur, dtype,
                                local_red_stage_bank_base(bank), kRedStageChunkBytes);
        inflight_edma = true;
        ended_on_tpc = false;
      }
    }

    if (ended_on_tpc) {
      submit_both();
      {
        std::lock_guard<std::mutex> lk(tpc_mu);
        tpc_tracker.record_stage(to_tpc_ref(last_tpc_ref), my_src_base, chunk_bytes, recv_addr,
                                 chunk_bytes);
      }
    } else {
      if (last_tpc_ref.valid()) {
        // When both TPC (earlier slice) and EDMA/SIBO (tail slice) ran (e.g. 8c 1M+64K FP32),
        // drain edma_done_sob directly on su_send before waiting last_tpc_ref and issuing ONE
        // SM3 comm_long_so bump so edma_lso_pending_target can never race with TPC completion!
        if (inflight_edma) {
          emit_wait_gp_sob(su_send, edma_done_sob, send_fence_mon, send_mon_cache,
                           static_cast<uint16_t>(edma_signals_per_cmd), res.fence_edma,
                           /*auto_dec=*/true);
          inflight_edma = false;
        }
        emit_wait_long_so(su_send, last_tpc_ref, res.long_mon_send, send_lmon_cache, res.fence_dep);
        su_send.lbw(long_so_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), true));
        (void)next_long_so_target();
      } else if (inflight_edma) {
        (void)arm_edma_done_to_long_so();
        inflight_edma = false;
      }
      {
        std::lock_guard<std::mutex> lk(tpc_mu);
        tpc_tracker.mark_non_tpc_op();
      }
      submit_both();
    }

    if (used_sibo) stats.rs_sibo_fp32_calls.fetch_add(1u, std::memory_order_relaxed);
    if (used_tpc && !used_sibo) stats.rs_tpc_pipelined_calls.fetch_add(1u, std::memory_order_relaxed);
    if (used_legacy_edma) {
      if (total_slices <= 1u) stats.rs_edma_single_slice_calls.fetch_add(1u, std::memory_order_relaxed);
      else stats.rs_edma_pipelined_calls.fetch_add(1u, std::memory_order_relaxed);
    }
  }

  // ---- Large >128 KiB Uniform AllReduce (K=4/K=2 Zero-Bubble Pipelined RDV) -
  void all_reduce_uniform_pipelined(uint64_t send_addr, uint64_t recv_addr, size_t chunk_bytes,
                                    hcclDataType_t dtype, size_t elem_bytes,
                                    bool allow_slice) const {
    ensure_red_stage_buf();
    const bool use_tpc_base = can_use_tpc_reduce();
    if (!use_tpc_base && !edma_ready) {
      throw std::runtime_error("scaleup_arc::all_reduce: no reduction engine available");
    }
    const bool inplace = (send_addr == recv_addr);
    const size_t half_probe =
        (((chunk_bytes + 1u) / 2u + std::max<size_t>(256u, elem_bytes) - 1u) /
         std::max<size_t>(256u, elem_bytes)) *
        std::max<size_t>(256u, elem_bytes);
    const bool can_sibo_half = can_use_sibo_fp32(dtype, half_probe);
    const size_t slice_bytes = comm_detail::choose_scaleup_ar_slice_bytes(
        chunk_bytes, kRedStageChunkBytes, elem_bytes, world_size, can_sibo_half, use_tpc_base,
        allow_slice);
    const size_t total_slices = (chunk_bytes + slice_bytes - 1u) / slice_bytes;
    const uint64_t my_src_base = send_addr + static_cast<uint64_t>(rank) * chunk_bytes;
    const uint64_t my_dst_base = recv_addr + static_cast<uint64_t>(rank) * chunk_bytes;

    if (can_use_sibo_fp32(dtype, slice_bytes)) {
      precheck_edma_va_pair("scaleup_arc::all_reduce", my_src_base, red_stage_buf.address(),
                            chunk_bytes);
      precheck_edma_va_pair("scaleup_arc::all_reduce", red_stage_buf.address(), my_dst_base,
                            chunk_bytes);
    }
    if (!use_tpc_base) {
      ensure_legacy_edma_bufs();
      precheck_edma_va_pair("scaleup_arc::all_reduce", my_src_base, red_fp32_buf.address(),
                            chunk_bytes);
      precheck_edma_va_pair("scaleup_arc::all_reduce", red_fp32_buf.address(), my_dst_base,
                            chunk_bytes);
    }

    drain_edma_lso_if_pending(/*both_streams=*/true);
    merge_and_clear_last_tpc();
    merge_sibling_tpc_hazards(send_addr, chunk_bytes * world_size, recv_addr,
                              chunk_bytes * world_size, 0u);
    emit_pending_waits_on_both();
    ++ag_seq;
    ag_epoch.note_other_alltoall(ag_seq);

    bool used_sibo = false;
    bool used_tpc = false;
    bool used_legacy_edma = false;
    const uint32_t banks = red_stage_banks;

    std::vector<uint64_t> p1_t(total_slices, 0u);
    std::vector<uint64_t> p2_t(total_slices, 0u);
    auto post_p1 = [&](size_t idx) {
      const size_t s_off = idx * slice_bytes;
      const size_t cur = std::min(slice_bytes, chunk_bytes - s_off);
      const uint32_t bank = static_cast<uint32_t>(idx & (banks - 1u));
      const bool slice_sibo = can_use_sibo_fp32(dtype, cur);
      const uint32_t rdesc =
          slice_sibo ? comm_detail::kScaleUpDescAllRank : comm_detail::kScaleUpDescAllCompact;
      p1_t[idx] = emit_all_peer_rdv(
          send_addr + s_off, comm_detail::kScaleUpDescAllRank, /*send_rro0=*/false, chunk_bytes,
          local_red_stage_bank_base(bank), rdesc, /*recv_rro0=*/false, kRedStageChunkBytes, cur,
          /*compact_recv_for_deg=*/!slice_sibo);
    };

    auto post_p2 = [&](size_t idx) {
      const size_t s_off = idx * slice_bytes;
      const size_t cur = std::min(slice_bytes, chunk_bytes - s_off);
      p2_t[idx] = emit_all_peer_rdv(my_dst_base + s_off, comm_detail::kScaleUpDescAllRank,
                                    /*send_rro0=*/true, chunk_bytes, recv_addr + s_off,
                                    comm_detail::kScaleUpDescAllRank, /*recv_rro0=*/false,
                                    chunk_bytes, cur, /*compact_recv_for_deg=*/false);
    };

    // Strict lockstep order across ALL ranks on BOTH su_send and su_recv:
    //   K=4: P1(0), [P1(1), P2(0)], [P1(2), P2(1)], ..., P2(N-1)
    //   K=2: P1(0), P1(1), [P2(0), P1(2)], [P2(1), P1(3)], ..., P2(N-1)
    //        (draining Red(i-1) + bank_free_sob before posting P1(i+1) onto bank (i-1)&1!)
    post_p1(0u);
    submit_both();

    enum class RedKind : uint8_t { None = 0, Sibo = 1, Tpc = 2, LegacyEdma = 3 };
    RedKind inflight_red = RedKind::None;
    LongSoRef tpc_inflight_ref{};
    std::array<LongSoRef, kRedStageBanks> tpc_bank_ref{};

    for (size_t i = 0u; i < total_slices; ++i) {
      const size_t s_off = i * slice_bytes;
      const size_t cur = std::min(slice_bytes, chunk_bytes - s_off);
      const uint32_t bank = static_cast<uint32_t>(i & (banks - 1u));
      const bool slice_sibo = can_use_sibo_fp32(dtype, cur);
      const bool slice_tpc = !slice_sibo && use_tpc_base;

      if (banks >= 3u) {
        // 1. Pre-post P1(i+1) BEFORE waiting Red(i-1) so RoCE links stay 100% saturated!
        if (i + 1u < total_slices) {
          const uint32_t next_bank = static_cast<uint32_t>((i + 1u) & (banks - 1u));
          if (i + 1u >= banks) {
            if (tpc_bank_ref[next_bank].valid()) {
              emit_wait_long_so(su_recv, tpc_bank_ref[next_bank], res.long_mon_recv,
                                recv_lmon_cache, res.fence_dep);
              tpc_bank_ref[next_bank] = LongSoRef{};
            } else if (p2_t[(i + 1u) - banks] > 0u) {
              emit_wait_self_lso(p2_t[(i + 1u) - banks], /*is_send=*/false);
            }
          }
          post_p1(i + 1u);
        }

        // 2. Drain Red(i-1) (which overlapped P1(i)) and post P2(i-1)!
        if (i >= 1u) {
          if (inflight_red == RedKind::Tpc) {
            emit_wait_long_so(su_send, tpc_inflight_ref, res.long_mon_send, send_lmon_cache,
                              res.fence_dep);
          } else if (inflight_red == RedKind::Sibo || inflight_red == RedKind::LegacyEdma) {
            emit_wait_gp_sob(su_send, edma_done_sob, send_fence_mon, send_mon_cache,
                             static_cast<uint16_t>(edma_signals_per_cmd), res.fence_edma,
                             /*auto_dec=*/true);
          }
          inflight_red = RedKind::None;
          if (inplace) {
            emit_wait_self_lso(p1_t[i - 1u], /*is_send=*/false);
          }
          post_p2(i - 1u);
        }
      } else {
        // K=2 sub-comm lockstep: drain Red(i-1) & post P2(i-1) FIRST when i >= 1 so
        // bank ((i+1) & 1) == ((i-1) & 1) is provably free before su_recv posts P1(i+1)!
        bool freed_via_sob = false;
        if (i >= 1u) {
          if (inflight_red == RedKind::Tpc) {
            emit_wait_long_so(su_send, tpc_inflight_ref, res.long_mon_send, send_lmon_cache,
                              res.fence_dep);
          } else if (inflight_red == RedKind::Sibo || inflight_red == RedKind::LegacyEdma) {
            emit_wait_gp_sob(su_send, edma_done_sob, send_fence_mon, send_mon_cache,
                             static_cast<uint16_t>(edma_signals_per_cmd), res.fence_edma,
                             /*auto_dec=*/true);
            if (i + 1u < total_slices) {
              su_send.lbw(bank_free_sob.mmio_addr(),
                          comm_detail::encode_sob_add(static_cast<int16_t>(1), false));
              freed_via_sob = true;
            }
          }
          inflight_red = RedKind::None;
          if (inplace) {
            emit_wait_self_lso(p1_t[i - 1u], /*is_send=*/false);
          }
          post_p2(i - 1u);
        }
        if (i + 1u < total_slices) {
          const uint32_t next_bank = static_cast<uint32_t>((i + 1u) & (banks - 1u));
          if (i + 1u >= banks) {
            if (tpc_bank_ref[next_bank].valid()) {
              emit_wait_long_so(su_recv, tpc_bank_ref[next_bank], res.long_mon_recv,
                                recv_lmon_cache, res.fence_dep);
              tpc_bank_ref[next_bank] = LongSoRef{};
            } else if (freed_via_sob) {
              emit_wait_gp_sob(su_recv, bank_free_sob, recv_fence_mon, recv_mon_cache, 1u,
                               res.fence_aux, /*auto_dec=*/true);
            }
          }
          post_p1(i + 1u);
        }
      }

      // 3. Launch Red(i) asynchronously (overlaps P1(i+1) & P2(i-1))!
      if (slice_sibo) {
        used_sibo = true;
        const uint64_t my_row_va =
            local_red_stage_bank_base(bank) + static_cast<uint64_t>(rank) * kRedStageChunkBytes;
        emit_edma_lin_copy(my_src_base + s_off, my_row_va, static_cast<uint32_t>(cur),
                           edma_step_sob.mmio_addr());
        emit_wait_self_lso(p1_t[i], /*is_send=*/true);
        emit_wait_gp_sob(su_send, edma_step_sob, send_fence_mon, send_mon_cache,
                         static_cast<uint16_t>(edma_signals_per_cmd), res.fence_edma,
                         /*auto_dec=*/true);
        emit_edma_sibo_fp32(/*pool_id=*/1u, bank * world_size, local_red_stage_bank_base(bank),
                            my_dst_base + s_off, static_cast<uint32_t>(cur));
        inflight_red = RedKind::Sibo;
      } else if (slice_tpc) {
        used_tpc = true;
        submit_both();
        DirectRuntime* rt_snap = attached_rt.load(std::memory_order_acquire);
        const uint64_t tpc_seq = launch_tpc_reduce(
            *rt_snap, p1_t[i], dtype == hcclBfloat16, /*is_inbox=*/false,
            my_src_base + s_off, my_dst_base + s_off, cur, bank * world_size);
        tpc_inflight_ref = LongSoRef{sm3_base, 3u, tpc_reduce_out_long_so(*rt_snap), tpc_seq};
        tpc_bank_ref[bank] = tpc_inflight_ref;
        inflight_red = RedKind::Tpc;
      } else {
        used_legacy_edma = true;
        emit_wait_self_lso(p1_t[i], /*is_send=*/true);
        emit_legacy_edma_reduce(my_src_base + s_off, my_dst_base + s_off, cur, dtype,
                                local_red_stage_bank_base(bank), kRedStageChunkBytes);
        inflight_red = RedKind::LegacyEdma;
      }
    }

    // Epilogue: wait final Red(N-1) and broadcast P2(N-1)!
    if (inflight_red == RedKind::Tpc) {
      emit_wait_long_so(su_send, tpc_inflight_ref, res.long_mon_send, send_lmon_cache,
                        res.fence_dep);
    } else if (inflight_red == RedKind::Sibo || inflight_red == RedKind::LegacyEdma) {
      emit_wait_gp_sob(su_send, edma_done_sob, send_fence_mon, send_mon_cache,
                       static_cast<uint16_t>(edma_signals_per_cmd), res.fence_edma,
                       /*auto_dec=*/true);
    }
    if (inplace) {
      emit_wait_self_lso(p1_t[total_slices - 1u], /*is_send=*/false);
    }
    post_p2(total_slices - 1u);
    {
      std::lock_guard<std::mutex> lk(tpc_mu);
      tpc_tracker.mark_non_tpc_op();
    }
    submit_both();

    if (used_sibo) stats.ar_sibo_fp32_calls.fetch_add(1u, std::memory_order_relaxed);
    if (used_tpc && !used_sibo) stats.ar_tpc_pipelined_calls.fetch_add(1u, std::memory_order_relaxed);
    if (used_legacy_edma) {
      if (total_slices <= 1u) stats.ar_edma_single_slice_calls.fetch_add(1u, std::memory_order_relaxed);
      else stats.ar_edma_pipelined_calls.fetch_add(1u, std::memory_order_relaxed);
    }
  }

  // ---- ReduceScatter entry -------------------------------------------------
  void reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                      hcclDataType_t dtype, hcclRedOp_t op) const {
    const size_t eb = check_reduce_args("scaleup_arc::reduce_scatter", dtype, op);
    if (recv_count == 0u) return;
    const size_t chunk_bytes = checked_mul(recv_count, eb, "scaleup_arc::reduce_scatter");
    const size_t total_bytes =
        checked_mul(chunk_bytes, world_size, "scaleup_arc::reduce_scatter");
    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument("scaleup_arc::reduce_scatter: null device address");
    }
    check_registered_bounds("scaleup_arc::reduce_scatter(send)", send_addr, total_bytes);
    check_registered_bounds("scaleup_arc::reduce_scatter(recv)", recv_addr, chunk_bytes);
    const uint64_t inplace_recv = send_addr + static_cast<uint64_t>(rank) * chunk_bytes;
    const bool inplace = (recv_addr == inplace_recv);
    if (!inplace && intervals_overlap_u64(send_addr, total_bytes, recv_addr, chunk_bytes)) {
      throw std::invalid_argument(
          "scaleup_arc::reduce_scatter: send and recv must be canonical in-place or disjoint");
    }
    if (chunk_bytes <= kInboxRowBytes) {
      reduce_or_allreduce_small_inbox(send_addr, recv_addr, chunk_bytes, dtype,
                                      /*is_all_reduce=*/false);
      return;
    }
    reduce_scatter_pipelined(send_addr, recv_addr, chunk_bytes, dtype, eb);
  }

  // ---- AllReduce entry -----------------------------------------------------
  void all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype,
                  hcclRedOp_t op, bool allow_slice = true) const {
    const size_t eb = check_reduce_args("scaleup_arc::all_reduce", dtype, op);
    if (count == 0u) return;
    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument("scaleup_arc::all_reduce: null device address");
    }
    const size_t total_bytes = checked_mul(count, eb, "scaleup_arc::all_reduce");
    check_registered_bounds("scaleup_arc::all_reduce(send)", send_addr, total_bytes);
    check_registered_bounds("scaleup_arc::all_reduce(recv)", recv_addr, total_bytes);
    const bool inplace = (send_addr == recv_addr);
    if (!inplace && intervals_overlap_u64(send_addr, total_bytes, recv_addr, total_bytes)) {
      throw std::invalid_argument(
          "scaleup_arc::all_reduce: send and recv must be identical or disjoint");
    }
    if (total_bytes <= kInboxRowBytes) {
      reduce_or_allreduce_small_inbox(send_addr, recv_addr, total_bytes, dtype,
                                      /*is_all_reduce=*/true);
      return;
    }
    const auto sp = comm_detail::split_ar_uniform_and_tail(count, eb, world_size);
    all_reduce_uniform_pipelined(send_addr, recv_addr, sp.per_rank_elems * eb, dtype, eb,
                                 allow_slice);
    if (sp.tail_bytes > 0u) {
      reduce_or_allreduce_small_inbox(send_addr + sp.common_bytes, recv_addr + sp.common_bytes,
                                      sp.tail_bytes, dtype, /*is_all_reduce=*/true);
    }
  }

  // ---- Reduce(root) --------------------------------------------------------
  void reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, int root,
              hcclRedOp_t op) const {
    const size_t eb = check_reduce_args("scaleup_arc::reduce", dtype, op);
    if (root < 0 || static_cast<uint32_t>(root) >= world_size) {
      throw std::invalid_argument("scaleup_arc::reduce: root out of [0, world_size)");
    }
    if (count == 0u) return;
    const uint32_t r = static_cast<uint32_t>(root);
    const size_t bytes = checked_mul(count, eb, "scaleup_arc::reduce");
    if (send_addr == 0u) {
      throw std::invalid_argument("scaleup_arc::reduce: null send address");
    }
    if (rank == r && recv_addr == 0u) {
      throw std::invalid_argument("scaleup_arc::reduce: null root recv address");
    }
    const bool inplace = (rank == r) && (send_addr == recv_addr);
    if (rank == r && !inplace && intervals_overlap_u64(send_addr, bytes, recv_addr, bytes)) {
      throw std::invalid_argument(
          "scaleup_arc::reduce: root send and recv must be identical or disjoint");
    }

    const bool use_tpc = can_use_tpc_reduce();
    if (rank == r) {
      if (!use_tpc && !edma_ready) {
        throw std::runtime_error("scaleup_arc::reduce: no reduction engine available on root");
      }
      ensure_red_stage_buf();
      // Pre-flight EDMA VA validation BEFORE any stream mutation or RDV posting.
      bool any_sibo_slice = false;
      bool any_legacy_slice = false;
      for (size_t off = 0u; off < bytes; off += kRedStageChunkBytes) {
        const size_t cur = std::min(kRedStageChunkBytes, bytes - off);
        if (can_use_sibo_fp32(dtype, cur)) any_sibo_slice = true;
        else if (!use_tpc) any_legacy_slice = true;
      }
      if (any_sibo_slice) {
        precheck_edma_va_pair("scaleup_arc::reduce", send_addr, red_stage_buf.address(), bytes);
        precheck_edma_va_pair("scaleup_arc::reduce", red_stage_buf.address(), recv_addr, bytes);
      }
      if (any_legacy_slice) {
        ensure_legacy_edma_bufs();
        precheck_edma_va_pair("scaleup_arc::reduce", send_addr, red_fp32_buf.address(), bytes);
        precheck_edma_va_pair("scaleup_arc::reduce", red_fp32_buf.address(), recv_addr, bytes);
      }
    }
    drain_edma_lso_if_pending(/*both_streams=*/true);
    merge_and_clear_last_tpc();
    merge_sibling_tpc_hazards(send_addr, bytes, (rank == r) ? recv_addr : 0u,
                              (rank == r) ? bytes : 0u, 0u);
    emit_pending_waits_on_both();
    ++ag_seq;
    ag_epoch.note_other_alltoall(ag_seq);

    uint32_t dw_eb = 2u;
    std::array<LongSoRef, kRedStageBanks> tpc_bank_ref{};
    std::array<uint64_t, kRedStageBanks> edma_bank_lso{};
    size_t slice_idx = 0u;
    LongSoRef last_tpc_ref{};
    bool ended_on_tpc = false;
    const uint32_t banks = red_stage_banks;

    for (size_t s_off = 0u; s_off < bytes; s_off += kRedStageChunkBytes, ++slice_idx) {
      const size_t cur = std::min(kRedStageChunkBytes, bytes - s_off);
      const uint32_t dw0 = comm_detail::dw0_for_transfer_bytes(cur, dw_eb);
      const size_t elems = cur / dw_eb;
      const uint32_t stage_stride_el = static_cast<uint32_t>(kRedStageChunkBytes / dw_eb);
      const uint32_t bank = static_cast<uint32_t>(slice_idx & (banks - 1u));

      if (rank != r) {
        const uint32_t k = static_cast<uint32_t>(peers[r].num_links);
        const uint32_t d_idx =
            comm_detail::kScaleUpDescSinglePeerBase + comm_detail::peer_slot_for(rank, r);
        if (k < 3u) {
          emit_wait_self_lso(long_so_target, /*is_send=*/true);
          emit_wait_self_lso(long_so_target, /*is_send=*/false);
          push_degraded_glbl_v1(r, /*enable_degraded=*/true);
        }
        const uint32_t slot = alloc_sob_slot();
        push_coll_op_side(/*is_recv=*/false, d_idx, slot, send_addr + s_off, elems,
                          static_cast<uint32_t>(elems), dw0, /*force_rro0=*/true, k);
        const uint64_t t_s = arm_slot_monitor(slot, static_cast<uint16_t>(k));
        if (k < 3u) {
          emit_wait_self_lso(t_s, /*is_send=*/false);
          push_degraded_glbl_v1(r, /*enable_degraded=*/false);
        }
      } else {
        const bool slice_sibo = can_use_sibo_fp32(dtype, cur);
        const bool slice_tpc = !slice_sibo && use_tpc;
        if (tpc_bank_ref[bank].valid()) {
          emit_wait_long_so(su_recv, tpc_bank_ref[bank], res.long_mon_recv, recv_lmon_cache,
                            res.fence_dep);
          tpc_bank_ref[bank] = LongSoRef{};
        }
        if (edma_bank_lso[bank] > 0u) {
          emit_wait_self_lso(edma_bank_lso[bank], /*is_send=*/false);
          edma_bank_lso[bank] = 0u;
        }
        const uint64_t bank_base = local_red_stage_bank_base(bank);
        const uint32_t rdesc =
            slice_sibo ? comm_detail::kScaleUpDescAllRank : comm_detail::kScaleUpDescAllCompact;

        uint64_t t_rx = long_so_target;
        if (num_3link_peers > 0u || slice_sibo) {
          const uint32_t slot = alloc_sob_slot();
          uint16_t sigs = 0u;
          if (slice_sibo) {
            const uint64_t my_row = bank_base + static_cast<uint64_t>(rank) * kRedStageChunkBytes;
            const uint64_t smmio =
                sm1_base + static_cast<uint64_t>(res.sob_ring_base + slot) * 4ULL;
            emit_edma_lin_copy(send_addr + s_off, my_row, static_cast<uint32_t>(cur), smmio);
            sigs += static_cast<uint16_t>(edma_signals_per_cmd);
          }
          if (num_3link_peers > 0u) {
            push_coll_op_side(/*is_recv=*/true, rdesc, slot, bank_base, elems, stage_stride_el,
                              dw0, /*force_rro0=*/false, 3u);
            sigs += static_cast<uint16_t>(3u * num_3link_peers);
          }
          t_rx = arm_slot_monitor(slot, sigs);
        }
        for (uint32_t p : degraded_peers) {
          const uint32_t k = static_cast<uint32_t>(peers[p].num_links);
          const uint32_t d_idx =
              comm_detail::kScaleUpDescSinglePeerBase + comm_detail::peer_slot_for(rank, p);
          emit_wait_self_lso(t_rx, /*is_send=*/true);
          emit_wait_self_lso(t_rx, /*is_send=*/false);
          push_degraded_glbl_v1(p, /*enable_degraded=*/true);
          const uint32_t slot_d = alloc_sob_slot();
          const uint32_t row_i = slice_sibo ? p : comm_detail::peer_slot_for(rank, p);
          push_coll_op_side(/*is_recv=*/true, d_idx, slot_d,
                            bank_base + static_cast<uint64_t>(row_i) * kRedStageChunkBytes, elems,
                            stage_stride_el, dw0, /*force_rro0=*/true, k);
          t_rx = arm_slot_monitor(slot_d, static_cast<uint16_t>(k));
          emit_wait_self_lso(t_rx, /*is_send=*/false);
          push_degraded_glbl_v1(p, /*enable_degraded=*/false);
          t_rx = long_so_target;
        }

        if (slice_sibo) {
          emit_wait_self_lso(t_rx, /*is_send=*/true);
          emit_edma_sibo_fp32(/*pool_id=*/1u, bank * world_size, bank_base, recv_addr + s_off,
                              static_cast<uint32_t>(cur));
          emit_wait_gp_sob(su_send, edma_done_sob, send_fence_mon, send_mon_cache,
                           static_cast<uint16_t>(edma_signals_per_cmd), res.fence_edma,
                           /*auto_dec=*/true);
          su_send.lbw(long_so_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), true));
          edma_bank_lso[bank] = next_long_so_target();
          ended_on_tpc = false;
        } else if (slice_tpc) {
          submit_both();
          DirectRuntime* rt_snap = attached_rt.load(std::memory_order_acquire);
          const uint64_t tpc_seq = launch_tpc_reduce(
              *rt_snap, t_rx, dtype == hcclBfloat16, /*is_inbox=*/false, send_addr + s_off,
              recv_addr + s_off, cur, bank * world_size);
          last_tpc_ref = LongSoRef{sm3_base, 3u, tpc_reduce_out_long_so(*rt_snap), tpc_seq};
          tpc_bank_ref[bank] = last_tpc_ref;
          ended_on_tpc = true;
        } else {
          emit_wait_self_lso(t_rx, /*is_send=*/true);
          emit_legacy_edma_reduce(send_addr + s_off, recv_addr + s_off, cur, dtype, bank_base,
                                  kRedStageChunkBytes);
          emit_wait_gp_sob(su_send, edma_done_sob, send_fence_mon, send_mon_cache,
                           static_cast<uint16_t>(edma_signals_per_cmd), res.fence_edma,
                           /*auto_dec=*/true);
          su_send.lbw(long_so_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), true));
          edma_bank_lso[bank] = next_long_so_target();
          ended_on_tpc = false;
        }
      }
    }

    if (rank == r && ended_on_tpc) {
      std::lock_guard<std::mutex> lk(tpc_mu);
      tpc_tracker.record_stage(to_tpc_ref(last_tpc_ref), send_addr, bytes, recv_addr, bytes);
    } else {
      if (rank == r && last_tpc_ref.valid()) {
        // Earlier slice(s) ran on mme_attention1 TPC while the tail slice ran on SIBO/EDMA
        // (e.g. 8c 1M+64K FP32): chain su_send behind last_tpc_ref so comm_long_so proves both!
        emit_wait_long_so(su_send, last_tpc_ref, res.long_mon_send, send_lmon_cache, res.fence_dep);
        su_send.lbw(long_so_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), true));
        (void)next_long_so_target();
      }
      std::lock_guard<std::mutex> lk(tpc_mu);
      tpc_tracker.mark_non_tpc_op();
    }
    submit_both();
  }

  // ---- Broadcast(root) -----------------------------------------------------
  void broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype,
                 int root) const {
    const size_t eb = dtype_bytes_checked(dtype, "scaleup_arc::broadcast");
    if (root < 0 || static_cast<uint32_t>(root) >= world_size) {
      throw std::invalid_argument("scaleup_arc::broadcast: root out of [0, world_size)");
    }
    if (count == 0u) return;
    const size_t bytes = checked_mul(count, eb, "scaleup_arc::broadcast");
    const uint32_t r = static_cast<uint32_t>(root);
    if (rank != r && recv_addr == 0u) {
      throw std::invalid_argument("scaleup_arc::broadcast: null recv device address");
    }
    if (rank == r && send_addr == 0u && recv_addr == 0u) {
      throw std::invalid_argument("scaleup_arc::broadcast: null root buffer address");
    }
    const uint64_t eff_send = (send_addr != 0u) ? send_addr : recv_addr;
    const bool need_d2d = (rank == r) && (eff_send != recv_addr);
    if (need_d2d && intervals_overlap_u64(eff_send, bytes, recv_addr, bytes)) {
      throw std::invalid_argument(
          "scaleup_arc::broadcast: root send and recv must be identical or disjoint");
    }
    if (need_d2d) {
      if (!edma_ready) {
        throw std::runtime_error("scaleup_arc::broadcast: OOP self-copy requires network_edma_0");
      }
      precheck_edma_va_pair("scaleup_arc::broadcast", eff_send, recv_addr, bytes);
    }

    drain_edma_lso_if_pending(/*both_streams=*/true);
    merge_and_clear_last_tpc();
    merge_sibling_tpc_hazards((rank == r) ? eff_send : 0u, (rank == r) ? bytes : 0u,
                              recv_addr, bytes, 0u);
    emit_pending_waits_on_both();
    ++ag_seq;
    ag_epoch.note_other_alltoall(ag_seq);

    uint32_t dw_eb = 2u;
    const uint32_t dw0 = comm_detail::dw0_for_transfer_bytes(bytes, dw_eb);
    const size_t elems = bytes / dw_eb;

    if (rank == r) {
      uint64_t last_t = long_so_target;
      if (num_3link_peers > 0u || need_d2d) {
        const uint32_t slot = alloc_sob_slot();
        uint16_t sigs = 0u;
        if (need_d2d) {
          const uint64_t smmio =
              sm1_base + static_cast<uint64_t>(res.sob_ring_base + slot) * 4ULL;
          emit_edma_lin_copy(eff_send, recv_addr, static_cast<uint32_t>(bytes), smmio);
          sigs += static_cast<uint16_t>(edma_signals_per_cmd);
        }
        if (num_3link_peers > 0u) {
          push_coll_op_side(/*is_recv=*/false, comm_detail::kScaleUpDescAllRank, slot, eff_send,
                            elems, static_cast<uint32_t>(elems), dw0, /*force_rro0=*/true, 3u);
          sigs += static_cast<uint16_t>(3u * num_3link_peers);
        }
        last_t = arm_slot_monitor(slot, sigs);
      }
      for (uint32_t p : degraded_peers) {
        const uint32_t k = static_cast<uint32_t>(peers[p].num_links);
        const uint32_t d_idx =
            comm_detail::kScaleUpDescSinglePeerBase + comm_detail::peer_slot_for(rank, p);
        emit_wait_self_lso(last_t, /*is_send=*/true);
        emit_wait_self_lso(last_t, /*is_send=*/false);
        push_degraded_glbl_v1(p, /*enable_degraded=*/true);
        const uint32_t slot_d = alloc_sob_slot();
        push_coll_op_side(/*is_recv=*/false, d_idx, slot_d, eff_send, elems,
                          static_cast<uint32_t>(elems), dw0, /*force_rro0=*/true, k);
        last_t = arm_slot_monitor(slot_d, static_cast<uint16_t>(k));
        emit_wait_self_lso(last_t, /*is_send=*/false);
        push_degraded_glbl_v1(p, /*enable_degraded=*/false);
        last_t = long_so_target;
      }
    } else {
      const uint32_t k = static_cast<uint32_t>(peers[r].num_links);
      const uint32_t d_idx =
          comm_detail::kScaleUpDescSinglePeerBase + comm_detail::peer_slot_for(rank, r);
      if (k < 3u) {
        emit_wait_self_lso(long_so_target, /*is_send=*/true);
        emit_wait_self_lso(long_so_target, /*is_send=*/false);
        push_degraded_glbl_v1(r, /*enable_degraded=*/true);
      }
      const uint32_t slot = alloc_sob_slot();
      push_coll_op_side(/*is_recv=*/true, d_idx, slot, recv_addr, elems,
                        static_cast<uint32_t>(elems), dw0, /*force_rro0=*/true, k);
      const uint64_t t_r = arm_slot_monitor(slot, static_cast<uint16_t>(k));
      if (k < 3u) {
        emit_wait_self_lso(t_r, /*is_send=*/false);
        push_degraded_glbl_v1(r, /*enable_degraded=*/false);
      }
    }
    {
      std::lock_guard<std::mutex> lk(tpc_mu);
      tpc_tracker.mark_non_tpc_op();
    }
    submit_both();
  }

  // ---- P2P send_recv_batch (exact 1-to-1 FIFO RDV, partial-rank safe) ------
  void send_recv_batch(const std::vector<P2pOp>& ops) const {
    std::vector<P2pOp> sends;
    std::vector<P2pOp> recvs;
    uint32_t recv_counts[kMaxWorldSize]{};
    uint32_t recv_from[kMaxWorldSize][comm_detail::kMaxP2pRecvs]{};
    std::vector<uint32_t> send_match_idx;

    // P1-5 #2 & #4: Collective lockstep pre-validation (RegisteredBufferTable bounds check,
    // truthful va_reg_cache_hits, peer/addr/count guards) + bidirectional strict per-(src, dst)
    // FIFO + orphan-recv validation synchronized across ALL ranks via two unconditional
    // oob_allgather_impl rounds so asymmetric local errors never desync ShmCoord barriers.
    uint64_t p2p_reg_hits = 0u;
    comm_detail::prepare_and_validate_scaleup_p2p_collective(
        rank, world_size, ops, *reg_table, p2p_reg_hits,
        [&](const void* send_buf, void* recv_buf, size_t bytes) {
          oob_allgather_impl(send_buf, recv_buf, bytes);
        },
        sends, recvs, recv_counts, recv_from, send_match_idx);
    if (p2p_reg_hits > 0u) {
      stats.va_reg_cache_hits.fetch_add(p2p_reg_hits, std::memory_order_relaxed);
    }

    uint32_t global_recvs = 0u;
    for (uint32_t p = 0u; p < world_size; ++p) global_recvs += recv_counts[p];
    if (global_recvs == 0u && sends.empty()) return;

    // P0-3 + P1-5 #3 defense-in-depth: partition global transfers into matched FIFO-preserving
    // rounds capped symmetrically at send_cnt <= 32 AND recv_cnt <= 32 (kMaxP2pRecvs == 32 <= 64/2)
    // per rank, draining via submit_both() + wait_comm_target() between rounds so the 64-slot
    // SM1 SOB ring never wraps mid-batch.
    uint32_t round_of[kMaxWorldSize][comm_detail::kMaxP2pRecvs]{};
    const uint32_t n_rounds = comm_detail::plan_scaleup_p2p_sob_rounds(
        world_size, recv_counts, recv_from, round_of, comm_detail::kMaxP2pRecvs);
    if (n_rounds == 0u) return;

    drain_edma_lso_if_pending(/*both_streams=*/true);
    merge_and_clear_last_tpc();
    if (sibling_lane.load(std::memory_order_acquire) != nullptr) {
      for (const auto& s : sends) merge_sibling_tpc_hazards(s.addr, s.bytes, 0u, 0u, 0u);
      for (const auto& r : recvs) merge_sibling_tpc_hazards(0u, 0u, r.addr, r.bytes, 0u);
    }
    emit_pending_waits_on_both();
    // Ensure 0 prior in-flight SOBs before Round 0 so a full 64-op round cannot wrap
    // alloc_sob_slot() onto an unretired prior collective slot under out-of-order completion.
    if (!lso_is_done(long_so_target)) {
      {
        std::lock_guard<std::mutex> lk(tpc_mu);
        tpc_tracker.mark_non_tpc_op();
      }
      submit_both();
      wait_comm_target(long_so_target);
    }
    ++ag_seq;
    ag_epoch.note_other_alltoall(ag_seq);

    std::vector<P2pOp> healthy_sends;
    std::vector<P2pOp> healthy_recvs;
    std::array<std::vector<P2pOp>, kMaxWorldSize> deg_sends{};
    std::array<std::vector<P2pOp>, kMaxWorldSize> deg_recvs{};
    healthy_sends.reserve(sends.size());
    healthy_recvs.reserve(recvs.size());

    std::array<comm_detail::DegradedRankPair, 28> deg_pairs{};
    const size_t n_deg_pairs = any_degraded_pair
        ? comm_detail::collect_degraded_peer_pairs(
              world_size, all_mods.data(), all_health_masks.data(), deg_pairs.data(), deg_pairs.size())
        : 0u;

    for (uint32_t rnd = 0u; rnd < n_rounds; ++rnd) {
      healthy_sends.clear();
      healthy_recvs.clear();
      bool has_deg_in_round = false;
      if (any_degraded_pair) {
        for (uint32_t p = 0u; p < world_size; ++p) {
          deg_sends[p].clear();
          deg_recvs[p].clear();
        }
      }
      for (size_t si = 0u; si < sends.size(); ++si) {
        const auto& op = sends[si];
        const uint32_t p = static_cast<uint32_t>(op.peer);
        if (round_of[p][send_match_idx[si]] != rnd) continue;
        if (peers[p].num_links == 3) healthy_sends.push_back(op);
        else {
          deg_sends[p].push_back(op);
          has_deg_in_round = true;
        }
      }
      for (size_t ri = 0u; ri < recvs.size(); ++ri) {
        const auto& op = recvs[ri];
        if (round_of[rank][ri] != rnd) continue;
        const uint32_t p = static_cast<uint32_t>(op.peer);
        if (peers[p].num_links == 3) healthy_recvs.push_back(op);
        else {
          deg_recvs[p].push_back(op);
          has_deg_in_round = true;
        }
      }

      // Phase A: Execute all healthy 3-link sends & recvs in this round (<= 64 SOB slots).
      const size_t n_healthy = std::max(healthy_sends.size(), healthy_recvs.size());
      for (size_t k = 0u; k < n_healthy; ++k) {
        const bool has_s = (k < healthy_sends.size());
        const bool has_r = (k < healthy_recvs.size());
        const uint32_t slot = alloc_sob_slot();
        uint16_t sigs = 0u;
        if (has_s) {
          const uint32_t p = static_cast<uint32_t>(healthy_sends[k].peer);
          uint32_t eb = 2u;
          const uint32_t dw0 = comm_detail::dw0_for_transfer_bytes(healthy_sends[k].bytes, eb);
          const size_t elems = healthy_sends[k].bytes / eb;
          const uint32_t d_idx =
              comm_detail::kScaleUpDescSinglePeerBase + comm_detail::peer_slot_for(rank, p);
          push_coll_op_side(/*is_recv=*/false, d_idx, slot, healthy_sends[k].addr, elems,
                            static_cast<uint32_t>(elems), dw0, /*force_rro0=*/true, 3u);
          sigs += 3u;
        }
        if (has_r) {
          const uint32_t p = static_cast<uint32_t>(healthy_recvs[k].peer);
          uint32_t eb = 2u;
          const uint32_t dw0 = comm_detail::dw0_for_transfer_bytes(healthy_recvs[k].bytes, eb);
          const size_t elems = healthy_recvs[k].bytes / eb;
          const uint32_t d_idx =
              comm_detail::kScaleUpDescSinglePeerBase + comm_detail::peer_slot_for(rank, p);
          push_coll_op_side(/*is_recv=*/true, d_idx, slot, healthy_recvs[k].addr, elems,
                            static_cast<uint32_t>(elems), dw0, /*force_rro0=*/true, 3u);
          sigs += 3u;
        }
        (void)arm_slot_monitor(slot, sigs);
      }

      // Phase B: Execute degraded (< 3-link) pairs in global canonical (a < b) order.
      // Drain Phase A first if both Phase A and Phase B are active in this round so combined
      // in-flight SOB slots never exceed kScaleUpSobRingCount (64).
      if (any_degraded_pair && has_deg_in_round) {
        if (n_healthy > 0u) {
          {
            std::lock_guard<std::mutex> lk(tpc_mu);
            tpc_tracker.mark_non_tpc_op();
          }
          submit_both();
          wait_comm_target(long_so_target);
        }
        size_t deg_slots_used = 0u;
        for (size_t di = 0u; di < n_deg_pairs; ++di) {
          const auto& dp = deg_pairs[di];
          if (rank != dp.a && rank != dp.b) continue;
          const uint32_t p = (rank == dp.a) ? dp.b : dp.a;
          const auto& ps = deg_sends[p];
          const auto& pr = deg_recvs[p];
          const size_t np = std::max(ps.size(), pr.size());
          if (np == 0u) continue;
          if (deg_slots_used > 0u && deg_slots_used + np > comm_detail::kScaleUpSobRingCount) {
            {
              std::lock_guard<std::mutex> lk(tpc_mu);
              tpc_tracker.mark_non_tpc_op();
            }
            submit_both();
            wait_comm_target(long_so_target);
            deg_slots_used = 0u;
          }
          const uint32_t nl = static_cast<uint32_t>(peers[p].num_links);
          const uint32_t d_idx =
              comm_detail::kScaleUpDescSinglePeerBase + comm_detail::peer_slot_for(rank, p);
          emit_wait_self_lso(long_so_target, /*is_send=*/true);
          emit_wait_self_lso(long_so_target, /*is_send=*/false);
          push_degraded_glbl_v1(p, /*enable_degraded=*/true);
          uint64_t last_t = long_so_target;
          for (size_t j = 0u; j < np; ++j) {
            const uint32_t slot = alloc_sob_slot();
            uint16_t sigs = 0u;
            if (j < ps.size()) {
              uint32_t eb = 2u;
              const uint32_t dw0 = comm_detail::dw0_for_transfer_bytes(ps[j].bytes, eb);
              const size_t elems = ps[j].bytes / eb;
              push_coll_op_side(/*is_recv=*/false, d_idx, slot, ps[j].addr, elems,
                                static_cast<uint32_t>(elems), dw0, /*force_rro0=*/true, nl);
              sigs += static_cast<uint16_t>(nl);
            }
            if (j < pr.size()) {
              uint32_t eb = 2u;
              const uint32_t dw0 = comm_detail::dw0_for_transfer_bytes(pr[j].bytes, eb);
              const size_t elems = pr[j].bytes / eb;
              push_coll_op_side(/*is_recv=*/true, d_idx, slot, pr[j].addr, elems,
                                static_cast<uint32_t>(elems), dw0, /*force_rro0=*/true, nl);
              sigs += static_cast<uint16_t>(nl);
            }
            last_t = arm_slot_monitor(slot, sigs);
          }
          emit_wait_self_lso(last_t, /*is_send=*/false);
          push_degraded_glbl_v1(p, /*enable_degraded=*/false);
          deg_slots_used += np;
        }
      }

      {
        std::lock_guard<std::mutex> lk(tpc_mu);
        tpc_tracker.mark_non_tpc_op();
      }
      submit_both();
      wait_comm_target(long_so_target);
    }
  }

  // ---- Tier-2 SM3 LongSO hooks ---------------------------------------------
  void wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const {
    if (target_value == 0u) return;
    comm_detail::validate_sm3_wait_long_so_idx(sm3_long_so_idx, "scaleup_arc::wait_long_so");
    merge_pending_wait(LongSoRef{sm3_base, 3u, sm3_long_so_idx, target_value});
  }

  HclSyncInfo record_long_so() const {
    HclSyncInfo info{};
    {
      std::lock_guard<std::mutex> lk(tpc_mu);
      if (tpc_tracker.last_op_completed_on_tpc && tpc_tracker.last_done.valid()) {
        info.long_so_index = static_cast<uint64_t>(tpc_tracker.last_done.so_idx);
        info.target_value = tpc_tracker.last_done.target;
        info.cp_handle = nullptr;
        return info;
      }
    }
    info.long_so_index = static_cast<uint64_t>(res.sm3_long_so_idx);
    info.target_value = long_so_target;
    info.cp_handle = nullptr;
    return info;
  }

  void synchronize(uint64_t timeout_us = kWaitTimeoutUs) const {
    submit_both();
    bool skip_comm_wait = false;
    std::array<comm_detail::PendingTpcRef, comm_detail::PendingTpcTracker::kMaxEntries> rem{};
    size_t n_rem = 0u;
    {
      std::lock_guard<std::mutex> lk(tpc_mu);
      skip_comm_wait = tpc_tracker.last_op_completed_on_tpc && tpc_tracker.last_done.valid();
      n_rem = tpc_tracker.collect_all_and_clear(rem.data());
    }
    if (!skip_comm_wait) {
      wait_comm_target(long_so_target, timeout_us);
    }
    for (size_t i = 0u; i < n_rem; ++i) {
      wait_sm3_long_so_ref(from_tpc_ref(rem[i]), timeout_us);
    }
    if (n_rem > 0u && last_tpc_comm_lso > completed_lso_cache) {
      completed_lso_cache = last_tpc_comm_lso;
    }
    edma_lso_pending_target = 0u;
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
                                               "scaleup_arc::wait_token_host");
    if (tok.sm3_long_so_idx == res.sm3_long_so_idx) {
      wait_comm_target(tok.target_value, timeout_us);
      return;
    }
    wait_sm3_long_so_ref(LongSoRef{sm3_base, 3u, tok.sm3_long_so_idx, tok.target_value},
                         timeout_us);
  }

  // ---- 1-RTT Tier-2 Async Direct-Inbox + 24-TPC BF16 AllReduce (<=128 KiB) -
  bool try_all_reduce_inbox_bf16(DirectRuntime& rt, uint64_t send_addr, uint64_t recv_addr,
                                 size_t count, uint64_t wait_sm3_target, bool async_chain,
                                 uint64_t* out_tpc_done_seq) const {
    if (!rt.hcl_bridge_enabled()) return false;
    if (count == 0u || count > kSmallArMaxBytes / 2u) return false;
    if (send_addr == 0u || recv_addr == 0u) {
      throw std::invalid_argument("scaleup_arc::try_all_reduce_inbox_bf16: null device address");
    }
    const size_t bytes = count * 2u;
    ensure_inbox_buf();

    if (wait_sm3_target > 0u) {
      merge_pending_wait(LongSoRef{sm3_base, 3u, rt.hcl_out_long_so(), wait_sm3_target});
    }

    const size_t islot = inbox_slot_cursor;
    inbox_slot_cursor = (inbox_slot_cursor + 1u) % kNumInboxSlots;
    const uint32_t slot_base = static_cast<uint32_t>(islot * world_size);
    const uint64_t slot_inbox_base =
        inbox_buf.address() + static_cast<uint64_t>(slot_base) * kInboxRowBytes;

    // Hardware RDV needs ZERO periodic RTR barriers: tpc_tracker locally fences su_recv
    // on slot wraparound so remote peers cannot write inbox[islot] until our TPC finished!
    drain_edma_lso_if_pending(/*both_streams=*/true);
    merge_tpc_hazards(send_addr, bytes, recv_addr, bytes, rt.hcl_out_long_so(), islot,
                      /*reuse_stage=*/false);
    emit_pending_waits_on_both();

    const uint64_t t_p1 = emit_all_peer_rdv(
        send_addr, comm_detail::kScaleUpDescAllRank, /*send_rro0=*/true, bytes,
        slot_inbox_base, comm_detail::kScaleUpDescAllCompact, /*recv_rro0=*/false, kInboxRowBytes,
        bytes, /*compact_recv_for_deg=*/true);
    submit_both();

    ++ag_seq;
    ag_epoch.note_other_alltoall(ag_seq);

    InboxPlanKey& key = inbox_keys[islot];
    if (!key.valid || key.rt != &rt || key.send != send_addr || key.recv != recv_addr ||
        key.count != count || !inbox_plans[islot]) {
      if (inbox_plans[islot] && key.last_submit_seq > 0u) {
        wait_sm3_long_so_ref(LongSoRef{sm3_base, 3u, key.last_submit_so, key.last_submit_seq});
      }
      inbox_plans[islot].reset();
      key.last_submit_seq = 0u;
      const uint64_t isa = rt.load_tpc_elf(
          g2m::resolve_tpc_obj_dir({}, "g2m_comm_inbox_reduce_bf16_gaudi2.o") +
          "/g2m_comm_inbox_reduce_bf16_gaudi2.o");
      auto plan = std::make_unique<DirectPlan>(rt);
      const uint32_t cols = static_cast<uint32_t>(count);
      const uint32_t inbox_rows = kNumInboxSlots * world_size;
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
      inbox_plans[islot] = std::move(plan);
      key.valid = true;
      key.rt = &rt;
      key.send = send_addr;
      key.recv = recv_addr;
      key.count = count;
    }

    stats.ar_inbox_tpc_fast_calls.fetch_add(1u, std::memory_order_relaxed);
    if (async_chain) {
      uint64_t tpc_done_seq = 0u;
      rt.submit_plan_after_hcl(res.sm3_long_so_idx, t_p1, *inbox_plans[islot],
                               /*signal_host=*/false, &tpc_done_seq, /*also_fence63=*/true);
      key.last_submit_so = rt.hcl_out_long_so();
      key.last_submit_seq = tpc_done_seq;
      if (t_p1 > last_tpc_comm_lso) last_tpc_comm_lso = t_p1;
      const LongSoRef tpc_ref{sm3_base, 3u, rt.hcl_out_long_so(), tpc_done_seq};
      {
        std::lock_guard<std::mutex> lk(tpc_mu);
        tpc_tracker.record_inbox(islot, to_tpc_ref(tpc_ref), send_addr, bytes, recv_addr, bytes);
      }
      if (out_tpc_done_seq) *out_tpc_done_seq = tpc_done_seq;
      return true;
    }
    rt.submit_plan_after_hcl(res.sm3_long_so_idx, t_p1, *inbox_plans[islot], /*signal_host=*/true);
    rt.wait_host_credits(1);
    key.last_submit_seq = 0u;
    if (t_p1 > completed_lso_cache) completed_lso_cache = t_p1;
    stats.host_credit_stalls.fetch_add(1u, std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lk(tpc_mu);
      tpc_tracker.mark_non_tpc_op();
    }
    return true;
  }

  // ---- Buffer registration (validates matching sizes; RDV needs 0 OOB VAs) -
  void register_buffer(uint64_t dev_addr, size_t bytes) {
    if (dev_addr == 0u || bytes == 0u) {
      throw std::invalid_argument(
          "scaleup_arc::register_buffer: dev_addr and bytes must be non-zero");
    }
    SuRegBufPkt mine{dev_addr, static_cast<uint64_t>(bytes)};
    std::array<SuRegBufPkt, kMaxWorldSize> all{};
    oob_allgather_impl(&mine, all.data(), sizeof(SuRegBufPkt));
    std::vector<uint64_t> peer_vas(static_cast<size_t>(world_size), 0u);
    for (uint32_t r = 0u; r < world_size; ++r) {
      if (all[r].bytes != static_cast<uint64_t>(bytes)) {
        throw std::invalid_argument("scaleup_arc::register_buffer: mismatched buffer size");
      }
      if (all[r].dev_addr == 0u) {
        throw std::invalid_argument("scaleup_arc::register_buffer: peer passed null address");
      }
      peer_vas[r] = all[r].dev_addr;
    }
    reg_table->register_entry(dev_addr, bytes, std::move(peer_vas));
  }

  void unregister_buffer(uint64_t dev_addr) {
    synchronize();
    reg_table->unregister_entry(dev_addr);
  }
};

// =============================================================================
// ScaleUpArcCommBackend::Impl construction / destruction
// =============================================================================
ScaleUpArcCommBackend::Impl::Impl(const Device& a_dev, ShmCoord& a_coord, int a_rank,
                                  int a_world_size, int a_tier, int a_group_id,
                                  const CommOptions& opts,
                                  std::shared_ptr<comm_detail::RegisteredBufferTable> shared_reg_table,
                                  std::shared_ptr<std::mutex> shared_rt_mu,
                                  bool allow_sibo_claim, uint32_t a_lane_id)
    : dev(&a_dev),
      coord(&a_coord),
      group_id(a_group_id),
      lane_id(a_lane_id),
      reg_table(shared_reg_table ? std::move(shared_reg_table)
                                 : std::make_shared<comm_detail::RegisteredBufferTable>()),
      rt_mu(shared_rt_mu ? std::move(shared_rt_mu) : std::make_shared<std::mutex>()) {
  if (a_world_size < 2 || a_world_size > static_cast<int>(kMaxWorldSize)) {
    throw std::invalid_argument("scaleup_arc: world_size must be in [2, 8] (got " +
                                std::to_string(a_world_size) + ")");
  }
  if (a_rank < 0 || a_rank >= a_world_size) {
    throw std::invalid_argument("scaleup_arc: rank out of [0, world_size)");
  }
  rank = static_cast<uint32_t>(a_rank);
  world_size = static_cast<uint32_t>(a_world_size);
  allowed_mask = opts.allowed_card_mask;
  allow_all = opts.allow_all_modules;
  enable_fp32_hw_rmw = opts.enable_fp32_hw_rmw;
  tier = std::min(std::max(a_tier, 1), 2);

  comm_detail::validate_allowed_card_mask(opts.allowed_card_mask, opts.allow_all_modules);
  my_mod = dev->info().module_id;
  if (my_mod >= kMaxWorldSize) {
    throw std::invalid_argument("scaleup_arc: module_id outside [0..7]");
  }
  if ((opts.allowed_card_mask & (1u << my_mod)) == 0u) {
    throw std::invalid_argument("scaleup_arc: local module_id not permitted by allowed_card_mask");
  }

  synDeviceInfoV2 dinfo{};
  check(synDeviceGetInfoV2(dev->id(), &dinfo), "scaleup_arc synDeviceGetInfoV2");
  core_fd = static_cast<int>(dinfo.fd);
  if (scal_get_handle_from_fd(core_fd, &scal) != SCAL_SUCCESS || !scal) {
    throw std::runtime_error("scaleup_arc: scal_get_handle_from_fd failed");
  }
  if (scal_get_pool_handle_by_name(scal, "host_shared", &host_pool) != SCAL_SUCCESS || !host_pool) {
    throw std::runtime_error("scaleup_arc: SCAL pool 'host_shared' not found");
  }

  su_dev = acquire_su_device(core_fd, my_mod, opts.allowed_card_mask, opts.allow_all_modules, scal,
                             host_pool);
  su_dev_acquired = true;

  try {
    // 1. Exchange topology & active port health mask BEFORE connecting QPs.
    const uint32_t my_healthy_mask =
        su_dev->query_active_hw_ports_mask() &
        ~static_cast<uint32_t>(opts.disabled_hw_ports_mask & 0xFFFFFFULL);
    SuTopoPkt my_topo{my_mod, my_healthy_mask};
    std::array<SuTopoPkt, kMaxWorldSize> all_topo{};
    oob_allgather_impl(&my_topo, all_topo.data(), sizeof(SuTopoPkt));

    std::array<uint32_t, kMaxWorldSize> mods{};
    std::array<uint32_t, kMaxWorldSize> health_masks{};
    for (uint32_t r = 0u; r < world_size; ++r) {
      mods[r] = all_topo[r].module_id;
      health_masks[r] = all_topo[r].healthy_hw_ports_mask;
      all_mods[r] = mods[r];
      all_health_masks[r] = health_masks[r];
    }
    comm_detail::validate_comm_topology_mask(my_mod, mods.data(), world_size,
                                             opts.allowed_card_mask, opts.allow_all_modules);

    // Compute per-peer healthy links and check whether ANY pair in this comm is degraded.
    uint8_t local_deg = 0u;
    std::array<int, kMaxWorldSize> peer_links_arr{};
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      PeerInfo& pi = peers[p];
      pi.module_id = mods[p];
      pi.num_links = comm_detail::filter_healthy_hls2_links(
          my_mod, mods[p], my_healthy_mask, health_masks[p], pi.hw_ports.data(),
          pi.peer_hw_ports.data());
      if (pi.num_links <= 0) {
        throw std::runtime_error("scaleup_arc: zero healthy HLS2 links between mod " +
                                 std::to_string(my_mod) + " and mod " + std::to_string(mods[p]));
      }
      peer_links_arr[p] = pi.num_links;
      if (pi.num_links == 3) {
        ++num_3link_peers;
      } else {
        degraded_peers.push_back(p);
        local_deg = 1u;
      }
    }
    std::array<uint8_t, kMaxWorldSize> all_deg{};
    oob_allgather_impl(&local_deg, all_deg.data(), sizeof(uint8_t));
    for (uint32_t r = 0u; r < world_size; ++r) {
      if (all_deg[r] != 0u) any_degraded_pair = true;
    }

    // 2. Claim a disjoint comm slot [0..7] on ScaleUpArcDevice.
    {
      std::lock_guard<std::mutex> dlk(su_dev->mu);
      bool found = false;
      for (uint32_t i = 0u; i < comm_detail::kScaleUpMaxCommsPerDevice; ++i) {
        if ((su_dev->slot_bits & (1u << i)) == 0u) {
          su_dev->slot_bits |= (1u << i);
          comm_idx = i;
          has_slot = true;
          found = true;
          break;
        }
      }
      if (!found) {
        throw std::runtime_error("scaleup_arc: all 8 per-device communicator slots are in use");
      }
      sm1_base = su_dev->sm1_base;
      sm3_base = su_dev->sm3_base;
      wa_sob_addr = su_dev->wa_sob_addr;
      res = comm_detail::plan_scaleup_arc_resources(comm_idx, su_dev->pool_geom);
    }

    // 3. Exchange uniform slot QPNs and connect (RECV_RDV <-> peer SEND_RDV) to RTS.
    SuHandshakePkt my_hs{};
    my_hs.rank = rank;
    my_hs.module_id = my_mod;
    {
      std::lock_guard<std::mutex> dlk(su_dev->mu);
      bool first_qpn = true;
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) continue;
        for (int l = 0; l < peers[p].num_links; ++l) {
          const uint32_t hw = peers[p].hw_ports[static_cast<size_t>(l)];
          if (!su_dev->port_configured[hw]) {
            throw std::runtime_error("scaleup_arc: unconfigured hw_port " + std::to_string(hw));
          }
          const uint32_t rq = su_dev->slot_rqpn[hw][comm_idx];
          const uint32_t sq = su_dev->slot_sqpn[hw][comm_idx];
          if (first_qpn) {
            my_recv_qpn = rq;
            my_send_qpn = sq;
            first_qpn = false;
          } else if (rq != my_recv_qpn || sq != my_send_qpn) {
            throw std::runtime_error("scaleup_arc: non-uniform slot QPN across ports (hw=" +
                                     std::to_string(hw) + ")");
          }
          my_hs.recv_qpn[p][l] = rq;
          my_hs.send_qpn[p][l] = sq;
        }
      }
    }
    std::array<SuHandshakePkt, kMaxWorldSize> all_hs{};
    oob_allgather_impl(&my_hs, all_hs.data(), sizeof(SuHandshakePkt));

    {
      std::lock_guard<std::mutex> dlk(su_dev->mu);
      for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == rank) continue;
        for (int l = 0; l < peers[p].num_links; ++l) {
          const uint32_t hw = peers[p].hw_ports[static_cast<size_t>(l)];
          su_dev->connect_slot_port_locked(hw, comm_idx, all_hs[p].send_qpn[rank][l],
                                           all_hs[p].recv_qpn[rank][l]);
        }
      }
    }

    // 4. Open private scaleup_send{4+idx} & scaleup_receive{4+idx} streams + SM1/SM3 maps.
    const std::string s_name = "scaleup_send" + std::to_string(4u + comm_idx);
    const std::string r_name = "scaleup_receive" + std::to_string(4u + comm_idx);
    su_send.open(scal, s_name.c_str(), kSuCcbBytes,
                 static_cast<uint8_t>(SCHED_SCALEUP_SEND_ARC_CMD_NOP),
                 static_cast<uint8_t>(SCHED_SCALEUP_SEND_ARC_CMD_LBW_WRITE),
                 static_cast<uint8_t>(SCHED_SCALEUP_SEND_ARC_CMD_FENCE_WAIT),
                 host_pool, /*high_priority=*/true);
    su_recv.open(scal, r_name.c_str(), kSuCcbBytes,
                 static_cast<uint8_t>(SCHED_SCALEUP_RECV_ARC_CMD_NOP),
                 static_cast<uint8_t>(SCHED_SCALEUP_RECV_ARC_CMD_LBW_WRITE),
                 static_cast<uint8_t>(SCHED_SCALEUP_RECV_ARC_CMD_FENCE_WAIT),
                 host_pool, /*high_priority=*/true);
    su_send.set_reclaim_hooks(this, &Impl::poll_lso_cb, &Impl::wait_submitted_lso_cb);
    su_recv.set_reclaim_hooks(this, &Impl::poll_lso_cb, &Impl::wait_submitted_lso_cb);

    scal_sm_info_t sm1{}, sm3{};
    if (scal_get_sm_info(scal, 1u, &sm1) != SCAL_SUCCESS || !sm1.objs ||
        scal_get_sm_info(scal, 3u, &sm3) != SCAL_SUCCESS || !sm3.objs) {
      throw std::runtime_error("scaleup_arc: SM1/SM3 objs not mapped to userspace");
    }
    sm1_objs = sm1.objs;
    sm3_objs = sm3.objs;

    edma_done_sob = SobRef{sm1_base, 1u, res.helper_sob_base + 0u, 1u};
    edma_step_sob = SobRef{sm1_base, 1u, res.helper_sob_base + 1u, 1u};
    init_ack_sob = SobRef{sm1_base, 1u, res.helper_sob_base + 2u, 1u};
    bank_free_sob = SobRef{sm1_base, 1u, res.helper_sob_base + 3u, 1u};
    send_fence_mon = MonRef{sm1_base, 1u, res.mon_helper_base + 0u, 1u, 1u};
    recv_fence_mon = MonRef{sm1_base, 1u, res.mon_helper_base + 1u, 1u, 1u};
    edma_lso_mon = MonRef{sm1_base, 1u, res.mon_helper_base + 2u, 1u, 2u};

    // Reset all 64 SM1 ring SOBs + 8 helper SOBs + SM3 LongSO.
    for (uint32_t s = 0u; s < res.sob_ring_count; ++s) {
      scal_write_mapped_reg(&sm1_objs[res.sob_ring_base + s],
                            comm_detail::encode_sob_set(0u, false));
    }
    for (uint32_t h = 0u; h < comm_detail::kScaleUpHelperSobsPerComm; ++h) {
      scal_write_mapped_reg(&sm1_objs[res.helper_sob_base + h],
                            comm_detail::encode_sob_set(0u, false));
    }
    for (uint32_t k = 1u; k < 4u; ++k) {
      scal_write_mapped_reg(&sm3_objs[res.sm3_long_so_idx + k],
                            comm_detail::encode_sob_set(0u, false));
    }
    scal_write_mapped_reg(&sm3_objs[res.sm3_long_so_idx + 0u],
                          comm_detail::encode_sob_set(0u, /*is_long=*/true));

    // Pre-configure all 64 dual-write SM1 GP monitors + edma_lso_mon once:
    //   Payload 0: SM3 comm_long_so += 1
    //   Payload 1: SM1 SOB = 0 (hardware auto-reset, zero CPU MMIO resets)
    const uint64_t lso_addr = long_so_addr();
    auto cfg_dual_mon = [&](uint32_t mon_idx, uint32_t sob_idx) {
      const uint64_t saddr = sm1_base + static_cast<uint64_t>(sob_idx) * 4ULL;
      su_send.lbw(comm_detail::sm_mon_cfg(sm1_base, mon_idx),
                  comm_detail::encode_mon_config(sob_idx, /*wr_num_m1=*/1u, /*is_long=*/false));
      su_send.lbw(comm_detail::sm_mon_addrh(sm1_base, mon_idx),
                  static_cast<uint32_t>(lso_addr >> 32));
      su_send.lbw(comm_detail::sm_mon_addrl(sm1_base, mon_idx),
                  static_cast<uint32_t>(lso_addr & 0xFFFFFFFFULL));
      su_send.lbw(comm_detail::sm_mon_data(sm1_base, mon_idx),
                  comm_detail::encode_sob_add(static_cast<int16_t>(1), /*is_long=*/true));
      su_send.lbw(comm_detail::sm_mon_addrh(sm1_base, mon_idx + 1u),
                  static_cast<uint32_t>(saddr >> 32));
      su_send.lbw(comm_detail::sm_mon_addrl(sm1_base, mon_idx + 1u),
                  static_cast<uint32_t>(saddr & 0xFFFFFFFFULL));
      su_send.lbw(comm_detail::sm_mon_data(sm1_base, mon_idx + 1u),
                  comm_detail::encode_sob_set(0u, /*is_long=*/false));
    };
    for (uint32_t s = 0u; s < res.sob_ring_count; ++s) {
      cfg_dual_mon(res.mon_ring_base + s * 2u, res.sob_ring_base + s);
    }
    cfg_dual_mon(edma_lso_mon.mon_idx, edma_done_sob.so_idx);

    // 5. Program SEND & RECV coll_ctxt descriptor tables (desc 0, desc 1, desc 2..2+(W-2)).
    const uint32_t dw6_all_rank = comm_detail::encode_dw6_all_peers(
        rank, world_size, mods.data(), peer_links_arr.data(), /*compact_slot=*/false,
        /*only_full_3link=*/true);
    const uint32_t dw6_all_compact = comm_detail::encode_dw6_all_peers(
        rank, world_size, mods.data(), peer_links_arr.data(), /*compact_slot=*/true,
        /*only_full_3link=*/true);
    const uint32_t dw1_send =
        comm_detail::encode_nic_sob_dw1(sm1_base, res.sob_ring_base, /*is_recv=*/false);
    const uint32_t dw1_recv =
        comm_detail::encode_nic_sob_dw1(sm1_base, res.sob_ring_base, /*is_recv=*/true);

    push_update_coll_desc(su_send, /*is_recv=*/false, comm_detail::kScaleUpDescAllRank,
                          my_send_qpn, dw6_all_rank, /*also_dw0_dw1=*/true,
                          comm_detail::kScaleUpDw0Bf16, dw1_send);
    push_update_coll_desc(su_recv, /*is_recv=*/true, comm_detail::kScaleUpDescAllRank,
                          my_recv_qpn, dw6_all_rank, /*also_dw0_dw1=*/true,
                          comm_detail::kScaleUpDw0Bf16, dw1_recv);
    push_update_coll_desc(su_send, /*is_recv=*/false, comm_detail::kScaleUpDescAllCompact,
                          my_send_qpn, dw6_all_compact, /*also_dw0_dw1=*/false);
    push_update_coll_desc(su_recv, /*is_recv=*/true, comm_detail::kScaleUpDescAllCompact,
                          my_recv_qpn, dw6_all_compact, /*also_dw0_dw1=*/false);
    for (uint32_t p = 0u; p < world_size; ++p) {
      if (p == rank) continue;
      const uint32_t d_idx =
          comm_detail::kScaleUpDescSinglePeerBase + comm_detail::peer_slot_for(rank, p);
      const uint32_t dw6_p = comm_detail::encode_dw6_single_peer(peers[p].module_id, 0u);
      push_update_coll_desc(su_send, /*is_recv=*/false, d_idx, my_send_qpn, dw6_p, false);
      push_update_coll_desc(su_recv, /*is_recv=*/true, d_idx, my_recv_qpn, dw6_p, false);
    }
    send_sob_pos = 0u;
    recv_sob_pos = 0u;

    // 6. Allocate 256B EDMA probe scratch; primary SIBO owner allocates inbox/stage/SIRB
    //    eagerly for UPDATE_GLBL_CTXT_V3, while !sibo_owned sub-comms lazily allocate
    //    inbox_buf and K=2 red_stage_buf on first reduction (0 B on AG-only dp_2 ->
    //    >= 233..245 MiB/card HBM dividend on DP2xTP4xEP8!).
    rtr_dummy_buf = DeviceBuffer(*dev, 256u);
    {
      Stream zs(*dev);
      zs.zero(rtr_dummy_buf, 0u, rtr_dummy_buf.size());
      zs.synchronize();
    }

    // Flush monitor configs & coll_ctxt updates via SM3 LongSO bump #1.
    su_send.lbw(long_so_addr(), comm_detail::encode_sob_add(static_cast<int16_t>(1), true));
    const uint64_t init_tgt = next_long_so_target();
    submit_both();
    wait_comm_target(init_tgt);

    // 7. Probe network_edma_0 directly on scaleup_send + claim SIBO_OPS_V3 on primary comm.
    auto probe_edma_signals = [&]() -> uint32_t {
      const auto t0 = std::chrono::steady_clock::now();
      for (;;) {
        const uint32_t v = scal_read_mapped_reg(&sm1_objs[edma_done_sob.so_idx]) & 0x7FFFu;
        if (v >= 1u) {
          const auto st0 = std::chrono::steady_clock::now();
          while (std::chrono::duration_cast<std::chrono::microseconds>(
                     std::chrono::steady_clock::now() - st0)
                     .count() < 500) {
            cpu_relax();
          }
          const uint32_t sigs = scal_read_mapped_reg(&sm1_objs[edma_done_sob.so_idx]) & 0x7FFFu;
          scal_write_mapped_reg(&sm1_objs[edma_done_sob.so_idx],
                                comm_detail::encode_sob_set(0u, false));
          return sigs;
        }
        if (static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count()) >= 50'000ULL) {
          return 0u;
        }
        cpu_relax();
      }
    };

    bool local_sibo_ok = false;
    emit_edma_lin_copy(rtr_dummy_buf.address(), rtr_dummy_buf.address() + 128u, 128u,
                       edma_done_sob.mmio_addr());
    su_send.submit();
    const uint32_t esigs = probe_edma_signals();
    if (esigs >= 1u) {
      edma_signals_per_cmd = esigs;
      edma_ready = true;
      if (allow_sibo_claim) {
        std::lock_guard<std::mutex> dlk(su_dev->mu);
        if (su_dev->sibo_owner == nullptr) {
          su_dev->sibo_owner = this;
          sibo_owned = true;
        }
      }
      if (sibo_owned) {
        red_stage_banks = kRedStageBanks;
        inbox_buf = DeviceBuffer(*dev, static_cast<uint64_t>(kInboxRowBytes) * world_size *
                                           kNumInboxSlots);
        red_stage_buf = DeviceBuffer(*dev, static_cast<uint64_t>(kRedStageChunkBytes) * world_size *
                                               red_stage_banks);
        red_sirb_buf = DeviceBuffer(*dev, 3u * static_cast<uint64_t>(kRedStageChunkBytes));
        {
          Stream zs(*dev);
          zs.zero(inbox_buf, 0u, inbox_buf.size());
          zs.zero(red_stage_buf, 0u, red_stage_buf.size());
          zs.zero(red_sirb_buf, 0u, red_sirb_buf.size());
          zs.synchronize();
        }
        struct __attribute__((aligned(4), packed)) UpdSiboCmd {
          sched_arc_cmd_nic_edma_ops_t hdr;
          arc_cmd_update_edma_nic_ctxt_v3_t upd;
          uint32_t data[18];
        } ucmd{};
        edma_nic_glbl_ctxt_v3_t ctxt{};
        ctxt.sib_base_addr[0] = inbox_buf.address();
        ctxt.sib_base_addr[1] = red_stage_buf.address();
        ctxt.sibo_rank_stride[0] = static_cast<uint32_t>(kInboxRowBytes);
        ctxt.sibo_rank_stride[1] = static_cast<uint32_t>(kRedStageChunkBytes);
        ctxt.sirb_base_addr = red_sirb_buf.address();
        ctxt.sirb_size = static_cast<uint32_t>(kRedStageChunkBytes);
        const uint64_t helper_pool_mmio =
            sm1_base + static_cast<uint64_t>(su_dev->pool_geom.sm1_helper_sos_base) * 4ULL;
        const uint32_t comp_base =
            0xF8000000u | (comm_detail::to_lbu_addr(helper_pool_mmio) & 0x7FFFFFFu);
        for (uint32_t ci = 0u; ci < EDMA_NIC_COMP_CFG_MAX; ++ci) ctxt.comp_cfg[ci] = comp_base;
        ucmd.hdr.opcode = SCHED_SCALEUP_SEND_ARC_CMD_NIC_EDMA_OPS;
        ucmd.hdr.engine_group_type = SCAL_EDMA_NETWORK_SCALE_UP_SEND_GROUP0;
        ucmd.hdr.cmd_size = static_cast<uint32_t>(sizeof(ucmd));
        ucmd.upd.opcode = NIC_EDMA_CMD_UPDATE_GLBL_CTXT_V3;
        ucmd.upd.update_bitmap = (1u << 18) - 1u;
        ucmd.upd.num_dwords = 18u;
        ucmd.upd.sob_address = comm_detail::to_lbu_addr(edma_done_sob.mmio_addr()) & 0x7FFFFFFu;
        std::memcpy(ucmd.data, ctxt.raw_dwords,
                    static_cast<size_t>(EDMA_NIC_MAX_DWORDS_IN_CTXT_V3) * sizeof(uint32_t));
        ucmd.data[17] = 1u;  // no_of_fragments = 1
        su_send.push_cmd(&ucmd, static_cast<uint32_t>(sizeof(ucmd)));
        su_send.submit();
        if (probe_edma_signals() >= 1u) {
          local_sibo_ok = true;
        } else {
          std::lock_guard<std::mutex> dlk(su_dev->mu);
          if (su_dev->sibo_owner == this) su_dev->sibo_owner = nullptr;
          sibo_owned = false;
          red_sirb_buf = DeviceBuffer{};
          red_stage_buf = DeviceBuffer{};
          inbox_buf = DeviceBuffer{};
        }
      }
    }

    uint8_t my_sibo = local_sibo_ok ? 1u : 0u;
    std::array<uint8_t, kMaxWorldSize> all_sibo{};
    oob_allgather_impl(&my_sibo, all_sibo.data(), sizeof(uint8_t));
    sibo_ready = true;
    for (uint32_t r = 0u; r < world_size; ++r) {
      if (all_sibo[r] == 0u) sibo_ready = false;
    }
    if (!sibo_ready && sibo_owned) {
      std::lock_guard<std::mutex> dlk(su_dev->mu);
      if (su_dev->sibo_owner == this) su_dev->sibo_owner = nullptr;
      sibo_owned = false;
      red_sirb_buf = DeviceBuffer{};
      red_stage_buf = DeviceBuffer{};
      inbox_buf = DeviceBuffer{};
    }
    red_stage_banks = comm_detail::scaleup_red_stage_banks(sibo_ready);

    // 8. Final post-RTS & post-coll_ctxt barrier before returning communicator.
    uint8_t ready = 1u;
    std::array<uint8_t, kMaxWorldSize> all_ready{};
    oob_allgather_impl(&ready, all_ready.data(), sizeof(uint8_t));

    hw_chain_supported = true;
    if (rank == 0u) {
      std::fprintf(stderr,
                   "[scaleup_arc] init OK: comm_idx=%u world=%u qpn=(r:%u,s:%u) "
                   "edma=%d(sigs=%u) sibo=%d deg=%d sm3_lso=%u\n",
                   comm_idx, world_size, my_recv_qpn, my_send_qpn, edma_ready ? 1 : 0,
                   edma_signals_per_cmd, sibo_ready ? 1 : 0, any_degraded_pair ? 1 : 0,
                   res.sm3_long_so_idx);
    }
  } catch (...) {
    if (sibo_owned && su_dev) {
      std::lock_guard<std::mutex> dlk(su_dev->mu);
      if (su_dev->sibo_owner == this) su_dev->sibo_owner = nullptr;
      sibo_owned = false;
    }
    if (has_slot && su_dev) {
      std::lock_guard<std::mutex> dlk(su_dev->mu);
      su_dev->release_slot_locked(comm_idx);
      has_slot = false;
    }
    if (su_send.stream) su_send.close();
    if (su_recv.stream) su_recv.close();
    if (su_dev_acquired) {
      release_su_device(core_fd, /*quarantined=*/false);
      su_dev_acquired = false;
      su_dev = nullptr;
    }
    throw;
  }
}

ScaleUpArcCommBackend::Impl::~Impl() {
  const uint64_t drain_timeout_us =
      (coord && coord->has_error()) ? 200'000ULL : kWaitTimeoutUs;
  bool clean = true;
  try {
    synchronize(drain_timeout_us);
  } catch (...) {
    clean = false;
  }
  if (!clean) {
    if (su_dev_acquired) {
      release_su_device(core_fd, /*quarantined=*/true);
      su_dev_acquired = false;
      su_dev = nullptr;
    }
    return;
  }
  tpc_plan_cache.clear();
  for (auto& p : inbox_plans) p.reset();
  red_zero_buf = DeviceBuffer{};
  red_fp32_buf = DeviceBuffer{};
  red_sirb_buf = DeviceBuffer{};
  red_stage_buf = DeviceBuffer{};
  inbox_buf = DeviceBuffer{};
  rtr_dummy_buf = DeviceBuffer{};

  if (su_send.stream) su_send.close();
  if (su_recv.stream) su_recv.close();

  if (su_dev) {
    std::lock_guard<std::mutex> dlk(su_dev->mu);
    if (sibo_owned && su_dev->sibo_owner == this) {
      su_dev->sibo_owner = nullptr;
      sibo_owned = false;
    }
    if (has_slot) {
      su_dev->release_slot_locked(comm_idx);
      has_slot = false;
    }
  }
  if (su_dev_acquired) {
    release_su_device(core_fd, /*quarantined=*/false);
    su_dev_acquired = false;
    su_dev = nullptr;
  }
}

// =============================================================================
// ScaleUpArcCommBackend public surface
// =============================================================================
ScaleUpArcCommBackend::ScaleUpArcCommBackend(const Device& dev, ShmCoord& coord, int rank,
                                             int world_size, int requested_tier, int group_id,
                                             const CommOptions& opts)
    : opts_(opts),
      rt_mu_(std::make_shared<std::mutex>()),
      impl_(std::make_unique<Impl>(dev, coord, rank, world_size, requested_tier, group_id, opts,
                                   std::make_shared<comm_detail::RegisteredBufferTable>(),
                                   rt_mu_,
                                   /*allow_sibo_claim=*/true, /*a_lane_id=*/0u)) {}

ScaleUpArcCommBackend::~ScaleUpArcCommBackend() {
  if (impl_) impl_->sibling_lane.store(nullptr, std::memory_order_release);
  if (lane1_) {
    lane1_->sibling_lane.store(nullptr, std::memory_order_release);
    lane1_.reset();
  }
  impl_.reset();
}

bool ScaleUpArcCommBackend::ensure_lane1_initialized() const {
  std::lock_guard<std::mutex> lk(lane1_mu_);
  if (lane1_) return true;
  if (lane1_init_attempted_) return false;
  lane1_init_attempted_ = true;
  // Degraded (<3-link) topologies mutate device-global NIC glbl_ctxt_v1 per pair and must
  // stay single-lane serialized; healthy 3-link HLS2 full-mesh keeps glbl_ctxt_v1 immutable.
  if (!impl_ || !impl_->hw_chain_supported || impl_->world_size <= 1u ||
      impl_->any_degraded_pair) {
    return false;
  }
  // Collective SPMD consensus across all ranks so either every rank materializes a true
  // second hardware slot or every rank safely FIFO-multiplexes onto Lane 0.
  uint8_t local_spare = impl_->has_spare_device_slot() ? 1u : 0u;
  std::array<uint8_t, kMaxWorldSize> all_spare{};
  impl_->oob_allgather_impl(&local_spare, all_spare.data(), sizeof(uint8_t));
  for (uint32_t r = 0u; r < impl_->world_size; ++r) {
    if (all_spare[r] == 0u) return false;
  }
  auto l1 = std::make_unique<Impl>(*impl_->dev, *impl_->coord, static_cast<int>(impl_->rank),
                                   static_cast<int>(impl_->world_size), impl_->tier,
                                   impl_->group_id, opts_, impl_->reg_table, rt_mu_,
                                   /*allow_sibo_claim=*/false, /*a_lane_id=*/1u);
  const uint32_t direct_lane1_lso =
      impl_->su_dev->pool_geom.sm3_lso_end - comm_detail::kScaleUpReservedTailLongSos;
  if (!comm_detail::validate_scaleup_dual_lane_disjoint(impl_->res, l1->res, direct_lane1_lso)) {
    throw std::runtime_error(
        "scaleup_arc: Lane 1 hardware resource partition overlaps Lane 0 or DirectRuntime");
  }
  if (attached_rt_ != nullptr) {
    l1->attach_direct_runtime(attached_rt_);
  }
  l1->sibling_lane.store(impl_.get(), std::memory_order_release);
  impl_->sibling_lane.store(l1.get(), std::memory_order_release);
  lane1_ = std::move(l1);
  return true;
}

ScaleUpArcCommBackend::Impl& ScaleUpArcCommBackend::select_lane_impl(uint8_t lane) const {
  validate_comm_lane(lane, "ScaleUpArcCommBackend");
  if (lane == 0u) return *impl_;
  if (ensure_lane1_initialized()) return *lane1_;
  return *impl_;
}

CommBackendKind ScaleUpArcCommBackend::kind() const noexcept { return CommBackendKind::Native; }
int ScaleUpArcCommBackend::rank() const noexcept { return static_cast<int>(impl_->rank); }
int ScaleUpArcCommBackend::world_size() const noexcept {
  return static_cast<int>(impl_->world_size);
}
int ScaleUpArcCommBackend::tier() const noexcept { return impl_->tier; }
bool ScaleUpArcCommBackend::hw_chain_supported() const noexcept {
  return impl_->hw_chain_supported;
}

void ScaleUpArcCommBackend::all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count,
                                       hcclDataType_t dtype) const {
  impl_->all_gather(send_addr, recv_addr, send_count, dtype, /*allow_rtr_elision=*/false);
}

void ScaleUpArcCommBackend::reduce_scatter(uint64_t send_addr, uint64_t recv_addr,
                                           size_t recv_count, hcclDataType_t dtype,
                                           hcclRedOp_t op) const {
  impl_->reduce_scatter(send_addr, recv_addr, recv_count, dtype, op);
}

void ScaleUpArcCommBackend::broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                      hcclDataType_t dtype, int root) const {
  impl_->broadcast(send_addr, recv_addr, count, dtype, root);
}

void ScaleUpArcCommBackend::reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                   hcclDataType_t dtype, int root, hcclRedOp_t op) const {
  impl_->reduce(send_addr, recv_addr, count, dtype, root, op);
}

void ScaleUpArcCommBackend::all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                       hcclDataType_t dtype, hcclRedOp_t op) const {
  impl_->all_reduce(send_addr, recv_addr, count, dtype, op);
}

void ScaleUpArcCommBackend::send_recv_batch(const std::vector<P2pOp>& ops) const {
  impl_->send_recv_batch(ops);
}

void ScaleUpArcCommBackend::wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const {
  impl_->wait_long_so(sm3_long_so_idx, target_value);
}

HclSyncInfo ScaleUpArcCommBackend::record_long_so() const { return impl_->record_long_so(); }

void ScaleUpArcCommBackend::synchronize() const {
  impl_->synchronize();
  Impl* l1 = nullptr;
  {
    std::lock_guard<std::mutex> lk(lane1_mu_);
    l1 = lane1_.get();
  }
  if (l1) l1->synchronize();
}

uint32_t ScaleUpArcCommBackend::max_concurrent_lanes() const noexcept {
  if (!impl_ || !impl_->hw_chain_supported || impl_->world_size <= 1u ||
      impl_->any_degraded_pair) {
    return 1u;
  }
  std::lock_guard<std::mutex> lk(lane1_mu_);
  if (lane1_) return 2u;
  if (lane1_init_attempted_) return 1u;
  return impl_->has_spare_device_slot() ? 2u : 1u;
}

CommToken ScaleUpArcCommBackend::all_gather_async(uint64_t send_addr, uint64_t recv_addr,
                                                  size_t send_count, hcclDataType_t dtype,
                                                  const CommStreamDesc& desc) const {
  validate_comm_lane(desc.lane, "ScaleUpArcCommBackend::all_gather_async");
  if (desc.dep_target != 0u) {
    comm_detail::validate_sm3_wait_long_so_idx(desc.dep_sm3_long_so_idx,
                                               "ScaleUpArcCommBackend::all_gather_async");
  }
  if (send_count == 0u) {
    (void)dtype_bytes_checked(dtype, "scaleup_arc::all_gather");
    return CommToken{0u, 0u, desc.lane};
  }
  Impl& lane_impl = select_lane_impl(desc.lane);
  comm_detail::ScopedVectorRollback rb(lane_impl.pending_waits);
  if (desc.dep_target != 0u) {
    lane_impl.wait_long_so(desc.dep_sm3_long_so_idx, desc.dep_target);
  }
  lane_impl.all_gather(send_addr, recv_addr, send_count, dtype, desc.allow_rtr_elision);
  rb.commit();
  return CommToken{lane_impl.res.sm3_long_so_idx, lane_impl.long_so_target, desc.lane};
}

CommToken ScaleUpArcCommBackend::reduce_scatter_async(uint64_t send_addr, uint64_t recv_addr,
                                                      size_t recv_count, hcclDataType_t dtype,
                                                      hcclRedOp_t op,
                                                      const CommStreamDesc& desc) const {
  validate_comm_lane(desc.lane, "ScaleUpArcCommBackend::reduce_scatter_async");
  if (desc.dep_target != 0u) {
    comm_detail::validate_sm3_wait_long_so_idx(desc.dep_sm3_long_so_idx,
                                               "ScaleUpArcCommBackend::reduce_scatter_async");
  }
  if (recv_count == 0u) {
    (void)impl_->check_reduce_args("scaleup_arc::reduce_scatter", dtype, op);
    return CommToken{0u, 0u, desc.lane};
  }
  Impl& lane_impl = select_lane_impl(desc.lane);
  comm_detail::ScopedVectorRollback rb(lane_impl.pending_waits);
  if (desc.dep_target != 0u) {
    lane_impl.wait_long_so(desc.dep_sm3_long_so_idx, desc.dep_target);
  }
  lane_impl.reduce_scatter(send_addr, recv_addr, recv_count, dtype, op);
  rb.commit();
  const HclSyncInfo info = lane_impl.record_long_so();
  return CommToken{static_cast<uint32_t>(info.long_so_index), info.target_value, desc.lane};
}

CommToken ScaleUpArcCommBackend::all_reduce_async(uint64_t send_addr, uint64_t recv_addr,
                                                  size_t count, hcclDataType_t dtype,
                                                  hcclRedOp_t op,
                                                  const CommStreamDesc& desc) const {
  validate_comm_lane(desc.lane, "ScaleUpArcCommBackend::all_reduce_async");
  if (desc.dep_target != 0u) {
    comm_detail::validate_sm3_wait_long_so_idx(desc.dep_sm3_long_so_idx,
                                               "ScaleUpArcCommBackend::all_reduce_async");
  }
  if (count == 0u) {
    (void)impl_->check_reduce_args("scaleup_arc::all_reduce", dtype, op);
    return CommToken{0u, 0u, desc.lane};
  }
  Impl& lane_impl = select_lane_impl(desc.lane);
  comm_detail::ScopedVectorRollback rb(lane_impl.pending_waits);
  if (desc.dep_target != 0u) {
    lane_impl.wait_long_so(desc.dep_sm3_long_so_idx, desc.dep_target);
  }
  lane_impl.all_reduce(send_addr, recv_addr, count, dtype, op, desc.enable_slice_pipeline);
  rb.commit();
  const HclSyncInfo info = lane_impl.record_long_so();
  return CommToken{static_cast<uint32_t>(info.long_so_index), info.target_value, desc.lane};
}

bool ScaleUpArcCommBackend::poll_token(const CommToken& tok) const noexcept {
  if (tok.lane >= kMaxCommLanes) return false;
  if (tok.lane == 1u) {
    Impl* l1 = nullptr;
    {
      std::lock_guard<std::mutex> lk(lane1_mu_);
      l1 = lane1_.get();
    }
    if (l1) return l1->poll_token(tok);
  }
  return impl_->poll_token(tok);
}

void ScaleUpArcCommBackend::wait_token_host(const CommToken& tok, uint64_t timeout_us) const {
  validate_comm_lane(tok.lane, "ScaleUpArcCommBackend::wait_token_host");
  if (tok.lane == 1u) {
    Impl* l1 = nullptr;
    {
      std::lock_guard<std::mutex> lk(lane1_mu_);
      l1 = lane1_.get();
    }
    if (l1) {
      l1->wait_token_host(tok, timeout_us);
      return;
    }
  }
  impl_->wait_token_host(tok, timeout_us);
}

void ScaleUpArcCommBackend::register_buffer(uint64_t dev_addr, size_t bytes) {
  impl_->register_buffer(dev_addr, bytes);
}

void ScaleUpArcCommBackend::unregister_buffer(uint64_t dev_addr) {
  synchronize();
  impl_->reg_table->unregister_entry(dev_addr);
}

void ScaleUpArcCommBackend::attach_direct_runtime(DirectRuntime* rt) {
  std::lock_guard<std::mutex> lk(lane1_mu_);
  attached_rt_ = rt;
  impl_->attach_direct_runtime(rt);
  if (lane1_) lane1_->attach_direct_runtime(rt);
}

CommStats ScaleUpArcCommBackend::comm_stats() const noexcept {
  CommStats out = impl_->stats.snapshot();
  std::lock_guard<std::mutex> lk(lane1_mu_);
  if (lane1_) out += lane1_->stats.snapshot();
  return out;
}

bool ScaleUpArcCommBackend::try_all_reduce_inbox_bf16(DirectRuntime& rt, uint64_t send_addr,
                                                      uint64_t recv_addr, size_t count,
                                                      uint64_t wait_sm3_target, bool async_chain,
                                                      uint64_t* out_tpc_done_seq) const {
  return impl_->try_all_reduce_inbox_bf16(rt, send_addr, recv_addr, count, wait_sm3_target,
                                          async_chain, out_tpc_done_seq);
}

}  // namespace g2m
