// SPDX-License-Identifier: Apache-2.0
// Standalone bare-metal 2-card (m0, m1) silicon PoC probe for Gaudi2 on-NIC
// `eng_nic_scale_up` Engine-ARC + hardware RDV (`HBLDV_MEM_DEVICE` +
// `HBLDV_WQ_SEND_RDV/RECV_RDV`), with ZERO libhcl.so and ZERO libSynapse.so
// linkage/loading, dual-write SM1->SM3 LongSO completion chaining (hardware SOB
// auto-reset), staggered sender/receiver WAR verification, and honest
// max-of-ranks / 40-submit apples-to-apples benchmarks.
#include "comm/comm_protocol.hpp"
#include "gaudi2_direct/hcl/gaudi2_arc_sched_packets.h"
#include "gaudi2_direct/hcl/scal.h"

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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#ifndef HBL_IB_MTU_8192
#define HBL_IB_MTU_8192 6
#endif

namespace {

using namespace g2m::comm_detail;

constexpr uint32_t kSendWqSize = 512u;  // SW-61290: send_wq_size >= 4 * recv_wq_size
constexpr uint32_t kRecvWqSize = 128u;  // >= 32 (BP min) & BP upper_th = 104 > 40L pipeline
constexpr uint32_t kMaxWqsPerPort = 8u;
constexpr uint32_t kCcbBytes = 128u * 1024u;
constexpr uint32_t kSobRingCount = 64u;
constexpr uint32_t kDw0Bf16NoRed = 0x1Au;  // reduction_ind=0, dtype=0xD (BF16 2B/elem)
constexpr uint32_t kSendCtxtId = 8u;       // 8..15 = SEND contexts
constexpr uint32_t kRecvCtxtId = 0u;       // 0..7  = RECV contexts

struct ShmSync {
  std::atomic<uint32_t> bar_cnt{0};
  std::atomic<uint32_t> bar_gen{0};
  std::atomic<uint32_t> aborted{0};
  uint32_t recv_qpn[2][3]{};
  uint32_t send_qpn[2][3]{};
  double rank_med_us[2]{};

  void signal_abort() noexcept {
    aborted.store(1u, std::memory_order_release);
    bar_gen.fetch_add(1u, std::memory_order_acq_rel);
  }

  void barrier() {
    if (aborted.load(std::memory_order_acquire))
      throw std::runtime_error("peer aborted before barrier");
    const uint32_t g = bar_gen.load(std::memory_order_acquire);
    if (bar_cnt.fetch_add(1u, std::memory_order_acq_rel) == 1u) {
      bar_cnt.store(0u, std::memory_order_relaxed);
      bar_gen.store(g + 1u, std::memory_order_release);
    } else {
      const auto t0 = std::chrono::steady_clock::now();
      while (bar_gen.load(std::memory_order_acquire) == g) {
        if (aborted.load(std::memory_order_acquire))
          throw std::runtime_error("peer aborted at barrier");
        if (std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::steady_clock::now() - t0).count() > 15) {
          signal_abort();
          throw std::runtime_error("barrier timeout (15s)");
        }
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
      }
      if (aborted.load(std::memory_order_acquire))
        throw std::runtime_error("peer aborted");
    }
  }
};

struct ArcQ {
  scal_stream_handle_t st = nullptr;
  scal_buffer_handle_t buf = nullptr;
  uint8_t* host = nullptr;
  uint64_t dccm_q_addr = 0;
  uint32_t pi = 0, sub_pi = 0, cmd_align = 256u, sub_align = 256u;
  uint8_t nop_op = 4u, lbw_op = 1u, fwait_op = 0u;

  void open(scal_handle_t scal, scal_pool_handle_t pool, const char* name,
            uint8_t nop, uint8_t lbw, uint8_t fwait) {
    nop_op = nop; lbw_op = lbw; fwait_op = fwait;
    if (scal_get_stream_handle_by_name(scal, name, &st) != SCAL_SUCCESS || !st)
      throw std::runtime_error(std::string("scal stream missing: ") + name);
    if (scal_allocate_buffer(pool, kCcbBytes, &buf) != SCAL_SUCCESS)
      throw std::runtime_error("scal_allocate_buffer failed");
    scal_buffer_info_t bi{};
    if (scal_buffer_get_info(buf, &bi) != SCAL_SUCCESS || !bi.host_address)
      throw std::runtime_error("scal_buffer_get_info failed");
    host = static_cast<uint8_t*>(bi.host_address);
    std::memset(host, 0, kCcbBytes);
    if (scal_stream_set_commands_buffer(st, buf) != SCAL_SUCCESS)
      throw std::runtime_error(std::string("set_commands_buffer failed: ") + name);
    (void)scal_stream_set_priority(st, SCAL_HIGH_PRIORITY_STREAM);
    struct { scal_stream_info_t info; uint8_t pad[256]; } si{};
    if (scal_stream_get_info(st, &si.info) == SCAL_SUCCESS) {
      pi = sub_pi = si.info.current_pi;
      if (si.info.command_alignment) cmd_align = si.info.command_alignment;
      if (si.info.submission_alignment) sub_align = si.info.submission_alignment;
      if (si.info.scheduler_handle) {
        struct { scal_control_core_infoV2_t info; uint8_t pad[128]; } c2{};
        if (scal_control_core_get_infoV2(si.info.scheduler_handle, &c2.info) == SCAL_SUCCESS) {
          dccm_q_addr = c2.info.dccm_message_queue_address;
        } else {
          struct { scal_control_core_info_t info; uint8_t pad[128]; } c1{};
          if (scal_control_core_get_info(si.info.scheduler_handle, &c1.info) == SCAL_SUCCESS)
            dccm_q_addr = c1.info.dccm_message_queue_address;
        }
      }
    }
  }
  void pad_nop(uint32_t n) {
    sched_arc_cmd_nop_t nop{};
    nop.opcode = nop_op;
    nop.padding_count = (n / 4u) - 1u;
    const uint32_t off = pi & (kCcbBytes - 1u);
    std::memcpy(host + off, &nop, 4u);
    if (n > 4u) std::memset(host + off + 4u, 0, n - 4u);
    pi += n;
  }
  void push(const void* cmd, uint32_t n) {
    const uint32_t in_c = pi & (cmd_align - 1u);
    if (in_c && in_c + n > cmd_align) pad_nop(cmd_align - in_c);
    std::memcpy(host + (pi & (kCcbBytes - 1u)), cmd, n);
    pi += n;
  }
  void lbw(uint64_t addr, uint32_t val) {
    sched_arc_cmd_lbw_write_t c{};
    c.opcode = lbw_op;
    c.dst_addr = to_lbu_addr(addr);
    c.src_data = val;
    push(&c, sizeof(c));
  }
  void fence_wait(uint32_t fid, uint32_t target) {
    sched_arc_cmd_fence_wait_t c{};
    c.opcode = fwait_op;
    c.fence_id = fid;
    c.target = target;
    push(&c, sizeof(c));
  }
  void submit() {
    if (pi == sub_pi) return;
    const uint32_t a = std::max(cmd_align, sub_align);
    if (uint32_t rem = pi % a) pad_nop(a - rem);
    std::atomic_thread_fence(std::memory_order_release);
    if (scal_stream_submit(st, pi, sub_align) != SCAL_SUCCESS)
      throw std::runtime_error("scal_stream_submit failed");
    sub_pi = pi;
  }
};

struct HblFn {
  struct ibv_device** (*get_list)(int*) = nullptr;
  void (*free_list)(struct ibv_device**) = nullptr;
  const char* (*dev_name)(struct ibv_device*) = nullptr;
  int (*close_dev)(struct ibv_context*) = nullptr;
  struct ibv_pd* (*alloc_pd)(struct ibv_context*) = nullptr;
  int (*dealloc_pd)(struct ibv_pd*) = nullptr;
  struct ibv_qp* (*create_qp)(struct ibv_pd*, struct ibv_qp_init_attr*) = nullptr;
  int (*destroy_qp)(struct ibv_qp*) = nullptr;
  int (*destroy_cq)(struct ibv_cq*) = nullptr;
  struct ibv_context* (*dv_open)(struct ibv_device*, struct hbldv_ucontext_attr*) = nullptr;
  int (*dv_qdev)(struct ibv_context*, struct hbldv_device_attr*) = nullptr;
  int (*dv_port_ex)(struct ibv_context*, struct hbldv_port_ex_attr*) = nullptr;
  struct ibv_cq* (*dv_cq)(struct ibv_context*, int, struct ibv_comp_channel*, int,
                          struct hbldv_cq_attr*) = nullptr;
  int (*dv_mod_qp)(struct ibv_qp*, struct ibv_qp_attr*, int, struct hbldv_qp_attr*) = nullptr;
  int (*dv_qqp)(struct ibv_qp*, struct hbldv_query_qp_attr*) = nullptr;

  void load() {
    void* hi = ::dlopen("/opt/habanalabs/rdma-core/lib/libibverbshl.so.1", RTLD_NOW | RTLD_GLOBAL);
    if (!hi) hi = ::dlopen("libibverbshl.so.1", RTLD_NOW | RTLD_GLOBAL);
    void* hh = ::dlopen("/opt/habanalabs/rdma-core/lib/libhbl.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!hh) hh = ::dlopen("libhbl.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!hi || !hh) throw std::runtime_error("dlopen libibverbshl/libhbl failed");
    auto s = [](void* h, const char* n) {
      void* p = ::dlsym(h, n);
      if (!p) throw std::runtime_error(std::string("missing sym: ") + n);
      return p;
    };
    get_list   = reinterpret_cast<decltype(get_list)>(s(hi, "hlibv_get_device_list"));
    free_list  = reinterpret_cast<decltype(free_list)>(s(hi, "hlibv_free_device_list"));
    dev_name   = reinterpret_cast<decltype(dev_name)>(s(hi, "hlibv_get_device_name"));
    close_dev  = reinterpret_cast<decltype(close_dev)>(s(hi, "hlibv_close_device"));
    alloc_pd   = reinterpret_cast<decltype(alloc_pd)>(s(hi, "hlibv_alloc_pd"));
    dealloc_pd = reinterpret_cast<decltype(dealloc_pd)>(s(hi, "hlibv_dealloc_pd"));
    create_qp  = reinterpret_cast<decltype(create_qp)>(s(hi, "hlibv_create_qp"));
    destroy_qp = reinterpret_cast<decltype(destroy_qp)>(s(hi, "hlibv_destroy_qp"));
    destroy_cq = reinterpret_cast<decltype(destroy_cq)>(s(hi, "hlibv_destroy_cq"));
    dv_open    = reinterpret_cast<decltype(dv_open)>(s(hh, "hbldv_open_device"));
    dv_qdev    = reinterpret_cast<decltype(dv_qdev)>(s(hh, "hbldv_query_device"));
    dv_port_ex = reinterpret_cast<decltype(dv_port_ex)>(s(hh, "hbldv_set_port_ex"));
    dv_cq      = reinterpret_cast<decltype(dv_cq)>(s(hh, "hbldv_create_cq"));
    dv_mod_qp  = reinterpret_cast<decltype(dv_mod_qp)>(s(hh, "hbldv_modify_qp"));
    dv_qqp     = reinterpret_cast<decltype(dv_qqp)>(s(hh, "hbldv_query_qp"));
  }
};

std::string resolve_ib_dev(int fd) {
  char pci[64]{};
  if (hlthunk_get_pci_bus_id_from_fd(fd, pci, sizeof(pci)) != 0)
    throw std::runtime_error("hlthunk_get_pci_bus_id_from_fd failed");
  DIR* d = ::opendir((std::string("/sys/bus/pci/devices/") + pci + "/infiniband").c_str());
  if (!d) throw std::runtime_error("cannot open pci infiniband dir");
  std::string out;
  while (auto* e = ::readdir(d)) {
    if (e->d_name[0] != '.') { out = e->d_name; break; }
  }
  ::closedir(d);
  if (out.empty()) throw std::runtime_error("no hbl IB device found");
  return out;
}

bool check_zero_libhcl_or_synapse_loaded() {
  std::ifstream ifs("/proc/self/maps");
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.find("libhcl.so") != std::string::npos ||
        line.find("libSynapse.so") != std::string::npos) {
      return false;
    }
  }
  return true;
}

struct DevMem {
  scal_buffer_handle_t buf = nullptr;
  uint64_t va = 0, bytes = 0;
  DevMem() = default;
  DevMem(const DevMem&) = delete;
  DevMem& operator=(const DevMem&) = delete;
  void alloc(scal_pool_handle_t pool, uint64_t n) {
    free_mem();
    bytes = n;
    if (scal_allocate_aligned_buffer(pool, n, 4096u, &buf) != SCAL_SUCCESS || !buf)
      throw std::runtime_error("scal_allocate_aligned_buffer(global_hbm) failed");
    scal_buffer_info_t bi{};
    if (scal_buffer_get_info(buf, &bi) != SCAL_SUCCESS || !bi.device_address)
      throw std::runtime_error("scal_buffer_get_info(global_hbm) failed");
    va = bi.device_address;
  }
  void free_mem() noexcept {
    if (buf) { (void)scal_free_buffer(buf); buf = nullptr; va = 0; bytes = 0; }
  }
  ~DevMem() { free_mem(); }
};

struct HostMem {
  int fd = -1;
  void* ptr = nullptr;
  uint64_t va = 0, bytes = 0;
  HostMem() = default;
  HostMem(const HostMem&) = delete;
  HostMem& operator=(const HostMem&) = delete;
  void alloc(int f, uint64_t n) {
    free_mem();
    fd = f; bytes = (n + (2u << 20) - 1u) & ~uint64_t((2u << 20) - 1u);
    if (::posix_memalign(&ptr, 2u << 20, bytes) != 0 || !ptr)
      throw std::runtime_error("posix_memalign failed");
    (void)::madvise(ptr, bytes, MADV_HUGEPAGE);
    std::memset(ptr, 0, bytes);
    va = hlthunk_host_memory_map(fd, ptr, 0, bytes);
    if (!va) throw std::runtime_error("hlthunk_host_memory_map failed");
  }
  void free_mem() noexcept {
    if (va) { (void)hlthunk_memory_unmap(fd, va); va = 0; }
    if (ptr) { std::free(ptr); ptr = nullptr; }
    bytes = 0;
  }
  ~HostMem() { free_mem(); }
};

struct ScaleUpRdvLink {
  HblFn fn{};
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* cq[3]{};
  ibv_qp* recv_qp[3]{};
  ibv_qp* send_qp[3]{};
  uint32_t hw_ports[3]{}, ib_ports[3]{};
  uint32_t recv_qpn = 0, send_qpn = 0;
  ArcQ su_send{}, su_recv{}, pdma_tx{}, pdma_rx{};
  volatile uint32_t* sm1_objs = nullptr;
  volatile uint32_t* sm3_objs = nullptr;
  uint64_t sm1_base = 0, sm3_base = 0;
  uint32_t sob_base = 0, init_sob = 0, pdma_sob = 0, edma_sob = 0, sob_cursor = 0;
  uint32_t mon1_base = 0, mon_fence = 0;
  uint32_t sm3_lso_idx = 0;
  uint64_t sm3_lso_target = 0;
  uint32_t my_mod = 0, peer_mod = 0, rank = 0;
  uint32_t cur_send_msb = ~0u, cur_recv_msb = ~0u;
  uint32_t cur_send_stride = ~0u, cur_recv_stride = ~0u;

  ScaleUpRdvLink() = default;
  ScaleUpRdvLink(const ScaleUpRdvLink&) = delete;
  ScaleUpRdvLink& operator=(const ScaleUpRdvLink&) = delete;
  ~ScaleUpRdvLink() { teardown(); }

  uint32_t wait_sob(uint32_t idx, uint32_t target, const char* tag) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
      const uint32_t v = scal_read_mapped_reg(&sm1_objs[idx]) & 0x7FFFu;
      if (v >= target) return v;
      if (std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - t0).count() > 2000) {
        throw std::runtime_error(std::string("SOB timeout in ") + tag + " idx=" +
                                 std::to_string(idx) + " got=" + std::to_string(v) +
                                 " want=" + std::to_string(target));
      }
#if defined(__x86_64__)
      __builtin_ia32_pause();
#endif
    }
  }

  uint64_t read_sm3_long_so_fast(uint64_t target) const {
    if (target < 0x8000ull) {
      return scal_read_mapped_reg(&sm3_objs[sm3_lso_idx]) & 0x7FFFu;
    }
    for (;;) {
      const uint64_t h1a = scal_read_mapped_reg(&sm3_objs[sm3_lso_idx + 1u]) & 0x7FFFu;
      const uint64_t lo  = scal_read_mapped_reg(&sm3_objs[sm3_lso_idx]) & 0x7FFFu;
      const uint64_t h1b = scal_read_mapped_reg(&sm3_objs[sm3_lso_idx + 1u]) & 0x7FFFu;
      if (h1a == h1b) return (h1a << 15) | lo;
    }
  }

  void wait_sm3_lso(uint64_t target, const char* tag) {
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
      const uint64_t v = read_sm3_long_so_fast(target);
      if (v >= target) return;
      if (std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::steady_clock::now() - t0).count() > 2000) {
        throw std::runtime_error(std::string("SM3 LSO timeout in ") + tag + " got=" +
                                 std::to_string(v) + " want=" + std::to_string(target));
      }
#if defined(__x86_64__)
      __builtin_ia32_pause();
#endif
    }
  }

  void pdma_copy_sync(uint64_t src, uint64_t dst, uint32_t bytes, bool h2d) {
    struct __attribute__((aligned(4), packed)) {
      sched_arc_cmd_pdma_batch_transfer_t hdr;
      sched_arc_pdma_commands_params_t p;
    } cmd{};
    cmd.hdr.opcode = SCHED_COMPUTE_ARC_CMD_PDMA_BATCH_TRANSFER;
    cmd.hdr.engine_group_type = h2d ? SCAL_PDMA_TX_DATA_GROUP : SCAL_PDMA_RX_GROUP;
    cmd.hdr.workload_type = ENG_PDMA_ARC_CMD_BATCH_NO_FRAGMENTATION;
    cmd.hdr.stream_ctxt_id = h2d ? 0u : 1u;  // 0=HOST2DEV, 1=DEV2HOST
    cmd.hdr.has_payload = 1u;
    cmd.hdr.batch_count = 1u;
    cmd.hdr.pay_data = 0x80000001u;
    cmd.hdr.pay_addr = to_lbu_addr(sm1_base + uint64_t(pdma_sob) * 4ull);
    cmd.p = sched_arc_pdma_commands_params_t{bytes, src, dst};
    ArcQ& q = h2d ? pdma_tx : pdma_rx;
    q.push(&cmd, sizeof(cmd));
    q.submit();
    (void)wait_sob(pdma_sob, 1u, h2d ? "pdma_h2d" : "pdma_d2h");
    scal_write_mapped_reg(&sm1_objs[pdma_sob], encode_sob_set(0u, false));
  }

  void push_edma_copy(uint64_t src, uint64_t dst, uint32_t bytes, uint32_t sig_sob) {
    struct __attribute__((aligned(4), packed)) {
      sched_arc_cmd_nic_edma_ops_t hdr;
      arc_cmd_nic_edma_lin_ops_v3_t op;
    } ec{};
    ec.hdr.opcode = SCHED_SCALEUP_SEND_ARC_CMD_NIC_EDMA_OPS;
    ec.hdr.engine_group_type = SCAL_EDMA_NETWORK_SCALE_UP_SEND_GROUP0;
    ec.hdr.cmd_size = sizeof(ec);
    ec.op.opcode = NIC_EDMA_CMD_LIN_OPS_V3;
    ec.op.sob_address = to_lbu_addr(sm1_base + uint64_t(sig_sob) * 4ull) & 0x7FFFFFFu;
    ec.op.transfer_size = bytes;
    ec.op.src_addr_lo = static_cast<uint32_t>(src & 0xFFFFFFFFu);
    ec.op.src_addr_hi = static_cast<uint32_t>((src >> 32) & 0xFFFFFFu);
    ec.op.dst_addr_lo = static_cast<uint32_t>(dst & 0xFFFFFFFFu);
    ec.op.dst_addr_hi = static_cast<uint32_t>(dst >> 32);
    ec.op.input_datasize = NIC_EDMA_16BITS;
    ec.op.output_datasize = NIC_EDMA_16BITS;
    ec.op.dtype = NIC_EDMA_BF;
    su_send.push(&ec, sizeof(ec));
  }

  void emit_q_wait_sob(ArcQ& q, uint32_t sob_idx, uint16_t tgt, uint32_t fid) {
    if (!q.dccm_q_addr) throw std::runtime_error("missing scheduler dccm_q_addr");
    q.lbw(sm_mon_cfg(sm1_base, mon_fence), encode_mon_config(sob_idx, 0u, false));
    q.lbw(sm_mon_addrh(sm1_base, mon_fence), static_cast<uint32_t>(q.dccm_q_addr >> 32));
    q.lbw(sm_mon_addrl(sm1_base, mon_fence), static_cast<uint32_t>(q.dccm_q_addr & 0xFFFFFFFFull));
    q.lbw(sm_mon_data(sm1_base, mon_fence), encode_fence_update_payload(fid));
    q.lbw(sm_mon_arm(sm1_base, mon_fence), encode_mon_arm_ge(sob_idx, tgt));
    q.fence_wait(fid, 1u);
  }

  uint32_t encode_sob(bool is_recv) const {
    nic_sob_t s{};
    s.sob_addr = to_lbu_addr(sm1_base + uint64_t(sob_base) * 4ull) & 0x7FFFFFFu;
    s.so_data = 1u;
    s.is_recv = is_recv ? 1u : 0u;
    s.completion_type = NIC_COMP_ONLY_SOB;
    return s.sob_raw;
  }

  void init(int core_fd, scal_handle_t scal, uint32_t r, uint32_t m_me, uint32_t m_peer,
            ShmSync* shm) {
    rank = r; my_mod = m_me; peer_mod = m_peer;
    validate_allowed_card_mask(0x3u, /*allow_all_modules=*/false);
    uint32_t peer_hw[3]{};
    if (find_hls2_scaleup_links(my_mod, peer_mod, hw_ports, peer_hw) != 3)
      throw std::runtime_error("expected 3 HLS2 links between m0 and m1");
    for (int l = 0; l < 3; ++l) validate_hls2_port_allowed(my_mod, hw_ports[l], 0x3u);

    // 1. Open hbl_ib & map dense IB ports (handles nic_ports_mask=0x3FFEFF safely).
    fn.load();
    const std::string ib_name = resolve_ib_dev(core_fd);
    int nd = 0;
    ibv_device** list = fn.get_list(&nd);
    ibv_device* target = nullptr;
    for (int i = 0; i < nd; ++i)
      if (ib_name == fn.dev_name(list[i])) { target = list[i]; break; }
    if (!target) { fn.free_list(list); throw std::runtime_error("IB dev not found"); }
    hbldv_ucontext_attr uattr{};
    uattr.ports_mask = 0ULL;
    uattr.core_fd = core_fd;
    ctx = fn.dv_open(target, &uattr);
    fn.free_list(list);
    if (!ctx) throw std::runtime_error("hbldv_open_device failed");
    hbldv_device_attr dattr{};
    if (fn.dv_qdev(ctx, &dattr) != 0) throw std::runtime_error("hbldv_query_device failed");
    uint32_t hw2ib[24]{};
    build_hw_to_ib_port_map(dattr.hw_ports_mask, hw2ib);
    pd = fn.alloc_pd(ctx);
    if (!pd) throw std::runtime_error("alloc_pd failed");

    // 2. Configure 3 scale-up ports with HBLDV_MEM_DEVICE (allocated from kernel pre-boot
    //    nic_drv_size wq_arrays_pool: 0.562 MiB 2c / 3.938 MiB 8c, 0.000 MiB user global_hbm)
    //    and create paired RECV_RDV (128) + SEND_RDV (512) QPs per port.
    for (int l = 0; l < 3; ++l) {
      ib_ports[l] = hw2ib[hw_ports[l]];
      if (ib_ports[l] == 0u) throw std::runtime_error("scale-up hw_port disabled");
      hbldv_port_ex_attr pa{};
      pa.port_num = ib_ports[l];
      pa.caps = HBLDV_PORT_CAP_ADVANCED;
      pa.wq_arr_attr[HBLDV_WQ_ARRAY_TYPE_GENERIC].max_num_of_wqs = kMaxWqsPerPort;
      pa.wq_arr_attr[HBLDV_WQ_ARRAY_TYPE_GENERIC].max_num_of_wqes_in_wq = kSendWqSize;
      pa.wq_arr_attr[HBLDV_WQ_ARRAY_TYPE_GENERIC].mem_id = HBLDV_MEM_DEVICE;
      pa.wq_arr_attr[HBLDV_WQ_ARRAY_TYPE_GENERIC].swq_granularity = HBLDV_SWQE_GRAN_32B;
      // NICx_QM_ARC_AUXy_SCRATCHPAD_7 LBU offset: enables hardware WQ backpressure to the
      // on-NIC ARC and causes gaudi2_user_set_app_params() + hbl_cn.c to disable the TX/RX
      // WQE.wqe_index checker (eng_nic_scale_up FW leaves WQE.wqe_index == 0 on all WQEs).
      const uint32_t hw = hw_ports[l];
      pa.qp_wq_bp_offs[0] = 0x5400000u + (hw / 2u) * 0x80000u + ((hw & 1u) ? 0x3831Cu : 0x1831Cu);
      if (fn.dv_port_ex(ctx, &pa) != 0) throw std::runtime_error("hbldv_set_port_ex failed");

      hbldv_cq_attr ca{};
      ca.port_num = static_cast<uint8_t>(ib_ports[l]);
      ca.cq_type = HBLDV_CQ_TYPE_QP;
      cq[l] = fn.dv_cq(ctx, 512, nullptr, 0, &ca);
      if (!cq[l]) throw std::runtime_error("hbldv_create_cq failed");

      auto make_rdv_qp = [&](hbldv_qp_wq_types wqt, uint32_t wrs, uint32_t& out_qpn) {
        ibv_qp_init_attr qia{};
        qia.send_cq = qia.recv_cq = cq[l];
        qia.qp_type = IBV_QPT_RC;
        qia.cap.max_send_wr = wrs;
        qia.cap.max_recv_wr = 16u;
        qia.cap.max_send_sge = qia.cap.max_recv_sge = 1u;
        ibv_qp* qp = fn.create_qp(pd, &qia);
        if (!qp) throw std::runtime_error("create_qp failed");
        ibv_qp_attr qa{}; hbldv_qp_attr hqa{};
        qa.qp_state = IBV_QPS_INIT;
        qa.port_num = static_cast<uint8_t>(ib_ports[l]);
        qa.qp_access_flags = int(IBV_ACCESS_LOCAL_WRITE) | int(IBV_ACCESS_REMOTE_WRITE) |
                             int(IBV_ACCESS_REMOTE_READ);
        hqa.wq_type = wqt;
        hqa.wq_granularity = HBLDV_SWQE_GRAN_32B;
        const int m = int(IBV_QP_STATE) | int(IBV_QP_PKEY_INDEX) | int(IBV_QP_PORT) |
                      int(IBV_QP_ACCESS_FLAGS);
        if (fn.dv_mod_qp(qp, &qa, m, &hqa) != 0) throw std::runtime_error("modify_qp(INIT) failed");
        hbldv_query_qp_attr qqa{};
        if (fn.dv_qqp(qp, &qqa) != 0) throw std::runtime_error("query_qp(INIT) failed");
        out_qpn = qqa.qp_num;
        return qp;
      };
      recv_qp[l] = make_rdv_qp(HBLDV_WQ_RECV_RDV, kRecvWqSize, shm->recv_qpn[rank][l]);
      send_qp[l] = make_rdv_qp(HBLDV_WQ_SEND_RDV, kSendWqSize, shm->send_qpn[rank][l]);
    }
    shm->barrier();

    for (int l = 0; l < 3; ++l) {
      if (shm->recv_qpn[rank][l] != shm->recv_qpn[rank][0] ||
          shm->send_qpn[rank][l] != shm->send_qpn[rank][0])
        throw std::runtime_error("sub-NIC QPNs must match across all 3 ports");
      auto connect = [&](ibv_qp* qp, uint32_t dst_qpn, uint32_t dest_wq_sz) {
        ibv_qp_attr qa{}; hbldv_qp_attr hqa{};
        qa.qp_state = IBV_QPS_RTR;
        qa.path_mtu = static_cast<enum ibv_mtu>(HBL_IB_MTU_8192);
        qa.dest_qp_num = dst_qpn;
        qa.max_dest_rd_atomic = 1;
        qa.min_rnr_timer = 12;
        qa.ah_attr.port_num = static_cast<uint8_t>(ib_ports[l]);
        hqa.priority = 2;
        const int rtr_m = int(IBV_QP_STATE) | int(IBV_QP_AV) | int(IBV_QP_PATH_MTU) |
                          int(IBV_QP_DEST_QPN) | int(IBV_QP_RQ_PSN) |
                          int(IBV_QP_MAX_DEST_RD_ATOMIC) | int(IBV_QP_MIN_RNR_TIMER);
        if (fn.dv_mod_qp(qp, &qa, rtr_m, &hqa) != 0) throw std::runtime_error("modify_qp(RTR) failed");
        std::memset(&qa, 0, sizeof(qa)); std::memset(&hqa, 0, sizeof(hqa));
        qa.qp_state = IBV_QPS_RTS;
        qa.timeout = 14; qa.retry_cnt = 7; qa.rnr_retry = 7; qa.max_rd_atomic = 1;
        hqa.priority = 3;
        hqa.dest_wq_size = dest_wq_sz;
        const int rts_m = int(IBV_QP_STATE) | int(IBV_QP_TIMEOUT) | int(IBV_QP_RETRY_CNT) |
                          int(IBV_QP_RNR_RETRY) | int(IBV_QP_SQ_PSN) | int(IBV_QP_MAX_QP_RD_ATOMIC);
        if (fn.dv_mod_qp(qp, &qa, rts_m, &hqa) != 0) throw std::runtime_error("modify_qp(RTS) failed");
      };
      connect(recv_qp[l], shm->send_qpn[1u - rank][l], kSendWqSize);
      connect(send_qp[l], shm->recv_qpn[1u - rank][l], 0u);
    }
    recv_qpn = shm->recv_qpn[rank][0];
    send_qpn = shm->send_qpn[rank][0];

    // 3. Open SCAL scaleup_send0 + scaleup_receive0 + pdma_tx0 + pdma_rx0 + SM1/SM3 pools.
    scal_pool_handle_t hpool = nullptr;
    if (scal_get_pool_handle_by_name(scal, "host_shared", &hpool) != SCAL_SUCCESS)
      throw std::runtime_error("host_shared pool missing");
    su_send.open(scal, hpool, "scaleup_send0", SCHED_SCALEUP_SEND_ARC_CMD_NOP,
                 SCHED_SCALEUP_SEND_ARC_CMD_LBW_WRITE, SCHED_SCALEUP_SEND_ARC_CMD_FENCE_WAIT);
    su_recv.open(scal, hpool, "scaleup_receive0", SCHED_SCALEUP_RECV_ARC_CMD_NOP,
                 SCHED_SCALEUP_RECV_ARC_CMD_LBW_WRITE, SCHED_SCALEUP_RECV_ARC_CMD_FENCE_WAIT);
    pdma_tx.open(scal, hpool, "pdma_tx0", SCHED_COMPUTE_ARC_CMD_NOP,
                 SCHED_COMPUTE_ARC_CMD_LBW_WRITE, SCHED_COMPUTE_ARC_CMD_FENCE_WAIT);
    pdma_rx.open(scal, hpool, "pdma_rx0", SCHED_COMPUTE_ARC_CMD_NOP,
                 SCHED_COMPUTE_ARC_CMD_LBW_WRITE, SCHED_COMPUTE_ARC_CMD_FENCE_WAIT);

    scal_so_pool_handle_t sop = nullptr;
    scal_so_pool_info soi{};
    if (scal_get_so_pool_handle_by_name(scal, "network_gp_sos_3", &sop) != SCAL_SUCCESS ||
        scal_so_pool_get_info(sop, &soi) != SCAL_SUCCESS || soi.smIndex != 1u || soi.size < 243u)
      throw std::runtime_error("SM1 network_gp_sos_3 unavailable or too small");
    scal_sm_info_t sm1{};
    if (scal_get_sm_info(scal, 1u, &sm1) != SCAL_SUCCESS || !sm1.objs)
      throw std::runtime_error("SM1 objs not mapped");
    sm1_objs = sm1.objs;
    sm1_base = soi.smBaseAddr ? soi.smBaseAddr : kDcoreSmBases[1];
    sob_base = soi.baseIdx;
    init_sob = soi.baseIdx + 240u;
    pdma_sob = soi.baseIdx + 241u;
    edma_sob = soi.baseIdx + 242u;
    for (uint32_t i = 0; i < kSobRingCount; ++i)
      scal_write_mapped_reg(&sm1_objs[sob_base + i], encode_sob_set(0u, false));
    scal_write_mapped_reg(&sm1_objs[init_sob], encode_sob_set(0u, false));
    scal_write_mapped_reg(&sm1_objs[pdma_sob], encode_sob_set(0u, false));
    scal_write_mapped_reg(&sm1_objs[edma_sob], encode_sob_set(0u, false));

    scal_monitor_pool_handle_t mp = nullptr;
    scal_monitor_pool_info mpi{};
    if (scal_get_so_monitor_handle_by_name(scal, "network_gp_monitors_2", &mp) != SCAL_SUCCESS ||
        scal_monitor_pool_get_info(mp, &mpi) != SCAL_SUCCESS || mpi.size < kSobRingCount * 2u + 1u)
      throw std::runtime_error("SM1 network_gp_monitors_2 unavailable or too small");
    mon1_base = mpi.baseIdx;
    mon_fence = mpi.baseIdx + kSobRingCount * 2u;

    scal_so_pool_handle_t lso_p = nullptr;
    scal_so_pool_info lsoi{};
    if (scal_get_so_pool_handle_by_name(scal, "long_sos_network_completion_queue_external_3", &lso_p) != SCAL_SUCCESS ||
        scal_so_pool_get_info(lso_p, &lsoi) != SCAL_SUCCESS || lsoi.smIndex != 3u)
      throw std::runtime_error("SM3 long_sos_network_completion_queue_external_3 unavailable");
    scal_sm_info_t sm3{};
    if (scal_get_sm_info(scal, 3u, &sm3) != SCAL_SUCCESS || !sm3.objs)
      throw std::runtime_error("SM3 objs not mapped");
    sm3_objs = sm3.objs;
    sm3_base = lsoi.smBaseAddr ? lsoi.smBaseAddr : kDcoreSmBases[3];
    sm3_lso_idx = lsoi.baseIdx;
    for (uint32_t k = 0; k < 4u; ++k)
      scal_write_mapped_reg(&sm3_objs[sm3_lso_idx + k], encode_sob_set(0u, (k == 0u)));

    // Pre-configure all 64 persistent dual-write SM1 GP monitors once:
    //   Payload 0: SM3 LongSO += 1 (CommToken / DirectRuntime completion)
    //   Payload 1: SM1 SOB[slot] = 0 (hardware auto-reset, zero CPU MMIO resets)
    const uint64_t lso_addr = sm3_base + uint64_t(sm3_lso_idx) * 4ull;
    for (uint32_t slot = 0; slot < kSobRingCount; ++slot) {
      const uint32_t m = mon1_base + slot * 2u;
      const uint32_t sidx = sob_base + slot;
      const uint64_t saddr = sm1_base + uint64_t(sidx) * 4ull;
      su_send.lbw(sm_mon_cfg(sm1_base, m), encode_mon_config(sidx, /*wr_num_m1=*/1u, false));
      su_send.lbw(sm_mon_addrh(sm1_base, m), static_cast<uint32_t>(lso_addr >> 32));
      su_send.lbw(sm_mon_addrl(sm1_base, m), static_cast<uint32_t>(lso_addr & 0xFFFFFFFFull));
      su_send.lbw(sm_mon_data(sm1_base, m), encode_sob_add(static_cast<int16_t>(1), /*is_long=*/true));
      su_send.lbw(sm_mon_addrh(sm1_base, m + 1u), static_cast<uint32_t>(saddr >> 32));
      su_send.lbw(sm_mon_addrl(sm1_base, m + 1u), static_cast<uint32_t>(saddr & 0xFFFFFFFFull));
      su_send.lbw(sm_mon_data(sm1_base, m + 1u), encode_sob_set(0u, false));
    }

    // 4. Push eng_nic_scale_up global context v1 (24 NIC entries) + v2 (sob_pool[0]).
    struct __attribute__((aligned(4), packed)) GlblV1Cmd {
      sched_arc_cmd_update_nic_glbl_ctxt_t hdr;
      nic_glbl_ctxt_t g[24];
    } g1{};
    g1.hdr.opcode = SCHED_SCALEUP_RECV_ARC_CMD_UPDATE_NIC_GLBL_CTXT;
    g1.hdr.engine_group_type = SCAL_NIC_RECEIVE_SCALE_UP_GROUP;
    g1.hdr.cmd_size = sizeof(g1);
    g1.hdr.cmd_update_glbl_ctxt.nic_opcode = NIC_CMD_UPDATE_GLBL_CTXT;
    g1.hdr.cmd_update_glbl_ctxt.num_dwords = 24u;
    g1.hdr.so_lbw_address = to_lbu_addr(sm1_base + uint64_t(init_sob) * 4ull);
    for (uint32_t peer = 0; peer < 8u; ++peer) {
      if (peer == my_mod) continue;
      uint32_t lp[3]{}, rp[3]{};
      const int nl = find_hls2_scaleup_links(my_mod, peer, lp, rp);
      for (int s = 0; s < nl; ++s) {
        g1.g[lp[s]].total_nic_count = 21u;
        g1.g[lp[s]].is_valid = 1u;
        g1.g[lp[s]].remote_dev_idx = peer;
        g1.g[lp[s]].sub_nic_idx = static_cast<uint32_t>(s);
        g1.g[lp[s]].ports_per_rank = 3u;
      }
    }
    su_recv.push(&g1, sizeof(g1));
    su_recv.submit();
    const uint32_t ack1 = wait_sob(init_sob, 21u, "glbl_ctxt_v1");

    struct __attribute__((aligned(4), packed)) GlblV2Cmd {
      sched_arc_cmd_update_nic_glbl_ctxt_t hdr;
      nic_glbl_ctxt_v2_t v2;
    } g2{};
    g2.hdr.opcode = SCHED_SCALEUP_RECV_ARC_CMD_UPDATE_NIC_GLBL_CTXT;
    g2.hdr.engine_group_type = SCAL_NIC_RECEIVE_SCALE_UP_GROUP;
    g2.hdr.cmd_size = sizeof(g2);
    g2.hdr.cmd_update_glbl_ctxt.nic_opcode = NIC_CMD_UPDATE_GLBL_CTXT;
    g2.hdr.cmd_update_glbl_ctxt.update_glbl_ctxt_v2 = 1u;
    g2.hdr.cmd_update_glbl_ctxt.num_dwords = NIC_MAX_DWORDS_IN_CTXT;
    g2.hdr.so_lbw_address = to_lbu_addr(sm1_base + uint64_t(init_sob) * 4ull);
    g2.v2.sob_pool[0].sob_base_index = sob_base;
    g2.v2.sob_pool[0].dcore_id = 1u;
    g2.v2.sob_pool[0].sob_count = kSobRingCount;
    su_recv.push(&g2, sizeof(g2));
    su_recv.submit();
    const uint32_t ack2 = wait_sob(init_sob, ack1 + 21u, "glbl_ctxt_v2");
    if (rank == 0u) {
      std::printf("[probe_rdv] eng_nic_scale_up init OK: qpn(recv=%u,send=%u) ports={%u,%u,%u}->ib{%u,%u,%u} glbl_acks=%u/%u sm3_lso=%u\n",
                  recv_qpn, send_qpn, hw_ports[0], hw_ports[1], hw_ports[2],
                  ib_ports[0], ib_ports[1], ib_ports[2], ack1, ack2, sm3_lso_idx);
    }

    // 5. Program SEND (ctxt 8) & RECV (ctxt 0) collective contexts once (QPN, RRI, SOB base).
    auto push_init_coll = [&](ArcQ& q, uint32_t op, uint32_t grp, uint32_t ctxt_id, bool is_recv,
                              uint32_t qpn, uint32_t peer_rri) {
      struct __attribute__((aligned(4), packed)) {
        sched_arc_cmd_update_nic_coll_ctxt_t hdr;
        uint32_t dw[4];
      } cmd{};
      cmd.hdr.opcode = op;
      cmd.hdr.engine_group_type = grp;
      cmd.hdr.cmd_update_coll_ctxt.nic_opcode = NIC_CMD_UPDATE_COLL_CTXT;
      cmd.hdr.cmd_update_coll_ctxt.ctxt_id = ctxt_id;
      cmd.hdr.cmd_update_coll_ctxt.comm_desc_index = 0u;
      cmd.hdr.cmd_update_coll_ctxt.update_bitmap = 0x03u;  // DW0 (dtype), DW1 (sob_base)
      cmd.hdr.cmd_update_coll_ctxt.update_qpn = 1u;
      cmd.hdr.cmd_update_coll_ctxt.update_rri_ce = 1u;
      cmd.hdr.cmd_update_coll_ctxt.num_dwords = 4u;
      cmd.dw[0] = kDw0Bf16NoRed;
      cmd.dw[1] = encode_sob(is_recv);
      cmd.dw[2] = qpn;
      cmd.dw[3] = ((0x8u | (peer_rri & 0x7u)) << (peer_mod * 4u));
      q.push(&cmd, sizeof(cmd));
    };
    push_init_coll(su_send, SCHED_SCALEUP_SEND_ARC_CMD_UPDATE_NIC_COLL_CTXT,
                   SCAL_NIC_SEND_SCALE_UP_GROUP, kSendCtxtId, false, send_qpn, 0u);
    push_init_coll(su_recv, SCHED_SCALEUP_RECV_ARC_CMD_UPDATE_NIC_COLL_CTXT,
                   SCAL_NIC_RECEIVE_SCALE_UP_GROUP, kRecvCtxtId, true, recv_qpn, 1u - rank);
    su_send.submit();
    su_recv.submit();
  }

  uint32_t enqueue_ag(uint64_t send_addr, uint64_t recv_base, uint32_t chunk_elems,
                      bool notify_ack, bool wait_acks, bool also_edma_copy, uint64_t edma_dst,
                      bool chain_sm3) {
    const uint32_t s_msb = static_cast<uint32_t>(send_addr >> 32);
    const uint32_t r_msb = static_cast<uint32_t>(recv_base >> 32);
    const bool wrap_sob = (sob_cursor > 0u) && ((sob_cursor % kSobRingCount) == 0u);
    auto maybe_upd = [&](ArcQ& q, uint32_t op, uint32_t grp, uint32_t cid, bool is_recv,
                         uint32_t& c_msb, uint32_t n_msb, uint32_t& c_st, uint32_t n_st) {
      const uint32_t bm = (wrap_sob ? 0x02u : 0u) |
                          ((c_msb != n_msb) ? 0x08u : 0u) |
                          ((c_st != n_st) ? 0x10u : 0u);
      if (!bm) return;
      struct __attribute__((aligned(4), packed)) {
        sched_arc_cmd_update_nic_coll_ctxt_t hdr;
        uint32_t dw[3];
      } u{};
      u.hdr.opcode = op;
      u.hdr.engine_group_type = grp;
      u.hdr.cmd_update_coll_ctxt.nic_opcode = NIC_CMD_UPDATE_COLL_CTXT;
      u.hdr.cmd_update_coll_ctxt.ctxt_id = cid;
      uint32_t k = 0;
      if (bm & 0x02u) { u.dw[k++] = encode_sob(is_recv); }
      if (bm & 0x08u) { u.dw[k++] = n_msb; c_msb = n_msb; }
      if (bm & 0x10u) { u.dw[k++] = n_st;  c_st  = n_st; }
      u.hdr.cmd_update_coll_ctxt.update_bitmap = bm;
      u.hdr.cmd_update_coll_ctxt.num_dwords = k;
      q.push(&u, static_cast<uint32_t>(sizeof(u.hdr) + k * 4u));
    };
    maybe_upd(su_send, SCHED_SCALEUP_SEND_ARC_CMD_UPDATE_NIC_COLL_CTXT,
              SCAL_NIC_SEND_SCALE_UP_GROUP, kSendCtxtId, false, cur_send_msb, s_msb, cur_send_stride, chunk_elems);
    maybe_upd(su_recv, SCHED_SCALEUP_RECV_ARC_CMD_UPDATE_NIC_COLL_CTXT,
              SCAL_NIC_RECEIVE_SCALE_UP_GROUP, kRecvCtxtId, true, cur_recv_msb, r_msb, cur_recv_stride, chunk_elems);

    const uint32_t slot = sob_cursor % kSobRingCount;
    const uint32_t slot_sob = sob_base + slot;
    if (also_edma_copy) {
      push_edma_copy(send_addr, edma_dst, chunk_elems * 2u, slot_sob);
    }

    const uint32_t total_cls = (chunk_elems + 63u) / 64u;
    const uint32_t cl_cnt = (total_cls + 2u) / 3u;
    const uint32_t cl_rem = (total_cls % 3u == 0u) ? 0u : (3u - (total_cls % 3u));
    const uint32_t el_rem = (chunk_elems % 64u == 0u) ? 0u : (64u - (chunk_elems % 64u));

    auto push_op = [&](ArcQ& q, uint32_t op, uint32_t grp, uint32_t cid, uint64_t addr,
                       bool n_ack, bool w_acks) {
      // short_t shifts addr >> 4 (28-bit 16B-aligned LSB); non-16B-aligned addresses MUST
      // fall back to long_t (unshifted 32-bit LSB) to avoid silent low-nibble truncation.
      if (cl_cnt <= 8191u && ((addr & 0xFull) == 0ull)) {
        struct __attribute__((aligned(4), packed)) {
          sched_arc_cmd_nic_coll_ops_t hdr;
          arc_cmd_coll_ops_short_t body;
        } c{};
        c.hdr.opcode = op;
        c.hdr.engine_group_type = grp;
        c.hdr.cmd_size = sizeof(c);
        c.body.cache_line_count = cl_cnt;
        c.body.cache_line_remainder = cl_rem;
        c.body.element_remainder = el_rem;
        c.body.notify_rndv_ack = n_ack ? 1u : 0u;
        c.body.wait_for_rndv_acks = w_acks ? 1u : 0u;
        c.body.coll_ctxt_id = cid;
        c.body.nic_opcode = 1u;
        c.body.buffer_addr_lsb = static_cast<uint32_t>((addr >> 4) & 0x0FFFFFFFu);
        q.push(&c, sizeof(c));
      } else {
        struct __attribute__((aligned(4), packed)) {
          sched_arc_cmd_nic_coll_ops_t hdr;
          arc_cmd_coll_ops_long_t body;
        } c{};
        c.hdr.opcode = op;
        c.hdr.engine_group_type = grp;
        c.hdr.cmd_size = sizeof(c);
        c.body.addr_msb = static_cast<uint32_t>((addr >> 32) & 0x1FFFu);
        c.body.cache_line_remainder = cl_rem;
        c.body.coll_ctxt_id = cid;
        c.body.nic_opcode = NIC_CMD_COLL_OPS_LONG;
        c.body.buffer_addr_lsb = static_cast<uint32_t>(addr & 0xFFFFFFFFu);
        c.body.element_remainder = el_rem;
        c.body.notify_rndv_ack = n_ack ? 1u : 0u;
        c.body.wait_for_rndv_acks = w_acks ? 1u : 0u;
        c.body.cache_line_count = cl_cnt;
        q.push(&c, sizeof(c));
      }
    };
    push_op(su_send, SCHED_SCALEUP_SEND_ARC_CMD_NIC_COLL_OPS, SCAL_NIC_SEND_SCALE_UP_GROUP,
            kSendCtxtId, send_addr, false, false);
    push_op(su_recv, SCHED_SCALEUP_RECV_ARC_CMD_NIC_COLL_OPS, SCAL_NIC_RECEIVE_SCALE_UP_GROUP,
            kRecvCtxtId, recv_base, notify_ack, wait_acks);
    if (chain_sm3) {
      const uint16_t sigs = static_cast<uint16_t>(also_edma_copy ? 9u : 6u);
      su_send.lbw(sm_mon_arm(sm1_base, mon1_base + slot * 2u), encode_mon_arm_ge(slot_sob, sigs));
      ++sm3_lso_target;
    }
    ++sob_cursor;
    return slot_sob;
  }

  void run_and_wait_only(uint32_t n_ops, uint32_t sigs_per_op, const char* tag) {
    if (n_ops == 0u || n_ops > kSobRingCount)
      throw std::invalid_argument("n_ops out of SOB ring range");
    su_send.submit();
    su_recv.submit();
    const uint32_t start = sob_cursor - n_ops;
    for (uint32_t i = 0; i < n_ops; ++i) {
      const uint32_t idx = sob_base + ((start + i) % kSobRingCount);
      (void)wait_sob(idx, sigs_per_op, tag);
    }
  }

  void reset_last(uint32_t n_ops) {
    const uint32_t start = sob_cursor - n_ops;
    for (uint32_t i = 0; i < n_ops; ++i) {
      const uint32_t idx = sob_base + ((start + i) % kSobRingCount);
      scal_write_mapped_reg(&sm1_objs[idx], encode_sob_set(0u, false));
    }
  }

  void run_and_wait(uint32_t n_ops, uint32_t sigs_per_op, const char* tag) {
    run_and_wait_only(n_ops, sigs_per_op, tag);
    reset_last(n_ops);
  }

  void teardown() noexcept {
    for (int l = 0; l < 3; ++l) {
      if (send_qp[l]) { fn.destroy_qp(send_qp[l]); send_qp[l] = nullptr; }
      if (recv_qp[l]) { fn.destroy_qp(recv_qp[l]); recv_qp[l] = nullptr; }
      if (cq[l]) { fn.destroy_cq(cq[l]); cq[l] = nullptr; }
    }
    if (pd) { fn.dealloc_pd(pd); pd = nullptr; }
    if (ctx) { fn.close_dev(ctx); ctx = nullptr; }
  }
};

int run_worker(uint32_t rank, ShmSync* shm, const char* scal_cfg) {
  const uint32_t my_mod = rank;
  const uint32_t peer_mod = 1u - rank;
  if (!check_zero_libhcl_or_synapse_loaded()) {
    std::fprintf(stderr, "[probe_rdv] FAIL: libhcl.so or libSynapse.so loaded in /proc/self/maps!\n");
    return 10;
  }
  const int core_fd = hlthunk_open_by_module_id(my_mod);
  if (core_fd < 0) throw std::runtime_error("hlthunk_open_by_module_id failed");
  struct FdGuard { int fd; ~FdGuard() { if (fd >= 0) hlthunk_close(fd); } } fd_guard{core_fd};

  struct { uint32_t w[16]; } fw_cfg{};
  fw_cfg.w[0] = 1u;  // sync_scheme_mode = ARC_FW_GAUDI2_SYNC_SCHEME (G2-BUG-01)
  scal_handle_t scal = nullptr;
  if (scal_init(core_fd, scal_cfg, &scal, reinterpret_cast<scal_arc_fw_config_handle_t>(&fw_cfg)) !=
          SCAL_SUCCESS || !scal) {
    throw std::runtime_error("scal_init failed");
  }
  struct ScalGuard { scal_handle_t s; ~ScalGuard() { if (s) scal_destroy(s); } } scal_guard{scal};

  scal_pool_handle_t hbm_pool = nullptr;
  if (scal_get_pool_handle_by_name(scal, "global_hbm", &hbm_pool) != SCAL_SUCCESS || !hbm_pool)
    throw std::runtime_error("SCAL global_hbm pool missing");

  hlthunk_dram_usage_info mem0{}, mem1{};
  hlthunk_get_dram_usage(core_fd, &mem0);
  scal_memory_pool_info pi0{}, pi1{};
  (void)scal_pool_get_info(hbm_pool, &pi0);

  ScaleUpRdvLink rdv{};
  rdv.init(core_fd, scal, rank, my_mod, peer_mod, shm);

  hlthunk_get_dram_usage(core_fd, &mem1);
  (void)scal_pool_get_info(hbm_pool, &pi1);
  const double rdv_dram_delta_mib =
      (mem0.dram_free_mem >= mem1.dram_free_mem)
          ? double(mem0.dram_free_mem - mem1.dram_free_mem) / 1048576.0
          : 0.0;
  const double rdv_ctx_delta_mib =
      (mem1.ctx_dram_mem >= mem0.ctx_dram_mem)
          ? double(mem1.ctx_dram_mem - mem0.ctx_dram_mem) / 1048576.0
          : 0.0;
  // HBLDV_MEM_DEVICE allocates from kernel pre-boot nic_drv_size wq_arrays_pool (0 user HBM).
  const double wq_theory_mib = double(3u * kMaxWqsPerPort * kSendWqSize * (32u + 16u)) / 1048576.0;
  const double wq_8c_proj_mib = double(21u * kMaxWqsPerPort * kSendWqSize * (32u + 16u)) / 1048576.0;
  if (rank == 0u) {
    std::printf("[probe_rdv] ZERO_LIBHCL_ZERO_SYNAPSE=PASS | USER_HBM_DELTA=%.3f MiB | "
                "CTX_DELTA=%.3f MiB | KERNEL_WQ_POOL=%.3f MiB (2c 3-port) / %.3f MiB (8c 21-port) | "
                "global_hbm_avail=%.2f GiB (limit <= 32.0 MiB)\n",
                rdv_dram_delta_mib, rdv_ctx_delta_mib, wq_theory_mib, wq_8c_proj_mib,
                double(pi1.totalSize) / double(1ull << 30));
  }
  if (rdv_dram_delta_mib > 32.0 || rdv_ctx_delta_mib > 32.0 || wq_8c_proj_mib > 32.0)
    throw std::runtime_error("RDV HBM footprint exceeded 32 MiB/card");

  constexpr size_t kMaxBytes = 32u * 1024u * 1024u;
  DevMem d_send{}, d_send2{}, d_recv{}, d_recv2{};
  d_send.alloc(hbm_pool, kMaxBytes);
  d_send2.alloc(hbm_pool, 4u << 20);
  d_recv.alloc(hbm_pool, kMaxBytes * 2u);
  d_recv2.alloc(hbm_pool, 4u << 20);
  HostMem h_tx{}, h_rx{};
  h_tx.alloc(core_fd, kMaxBytes * 2u);
  h_rx.alloc(core_fd, kMaxBytes * 2u);

  auto verify_size = [&](size_t chunk_bytes, bool oop, const char* label, uint64_t base_r) {
    const size_t elems = chunk_bytes / 2u;
    auto* tx = static_cast<uint16_t*>(h_tx.ptr);
    auto* rx = static_cast<uint16_t*>(h_rx.ptr);
    for (size_t i = 0; i < elems; ++i)
      tx[i] = static_cast<uint16_t>(((rank + 1u) << 12) ^ (i * 131u + 7u));
    std::memset(rx, 0x5A, chunk_bytes * 2u);
    if (oop) {
      rdv.pdma_copy_sync(h_tx.va, d_send.va, static_cast<uint32_t>(chunk_bytes), true);
      rdv.pdma_copy_sync(h_rx.va, base_r, static_cast<uint32_t>(chunk_bytes * 2u), true);
    } else {
      rdv.pdma_copy_sync(h_rx.va, base_r, static_cast<uint32_t>(chunk_bytes * 2u), true);
      rdv.pdma_copy_sync(h_tx.va, base_r + rank * chunk_bytes,
                         static_cast<uint32_t>(chunk_bytes), true);
    }
    shm->barrier();
    const uint64_t s_va = oop ? d_send.va : (base_r + rank * chunk_bytes);
    (void)rdv.enqueue_ag(s_va, base_r, static_cast<uint32_t>(elems), false, false,
                         oop, base_r + rank * chunk_bytes, /*chain_sm3=*/false);
    rdv.run_and_wait(1u, oop ? 9u : 6u, label);
    shm->barrier();
    rdv.pdma_copy_sync(base_r, h_rx.va, static_cast<uint32_t>(chunk_bytes * 2u), false);
    for (uint32_t src = 0; src < 2u; ++src) {
      const uint16_t* seg = rx + src * elems;
      for (size_t i = 0; i < elems; ++i) {
        const uint16_t exp = static_cast<uint16_t>(((src + 1u) << 12) ^ (i * 131u + 7u));
        if (seg[i] != exp) {
          throw std::runtime_error(std::string("VERIFY FAIL ") + label + " sz=" +
                                   std::to_string(chunk_bytes) + " src=" + std::to_string(src) +
                                   " idx=" + std::to_string(i) + " got=" + std::to_string(seg[i]) +
                                   " exp=" + std::to_string(exp));
        }
      }
    }
  };

  // Correctness matrix: sub-CL (64B), non-16B-aligned (200B -> long_t fallback), cl_cnt<=3 -> >=4
  // crossover (128B..1408B), odd el_rem (192B/6000B), 6K, short_t max (cl_cnt=8191=3145344B),
  // long_t min (cl_cnt=8192=3145728B), long_t el_rem (3145792B), and 4M..32M, both IP & OOP.
  const size_t sizes[] = {64u, 128u, 192u, 200u, 256u, 384u, 512u, 768u, 1024u, 1152u, 1280u,
                          1408u, 2048u, 6000u, 6144u, 16384u, 65536u, 131072u, 1048576u,
                          3145344u, 3145728u, 3145792u, 4194304u, 16777216u, 33554432u};
  for (size_t sz : sizes) {
    verify_size(sz, false, "AG_IP", d_recv.va);
    verify_size(sz, true,  "AG_OOP", d_recv.va);
  }

  // True 4 GiB bit-32 MSB crossing (both short_t and long_t), freed immediately after.
  {
    DevMem d_4g{};
    d_4g.alloc(hbm_pool, (4ull << 30) + 16ull * 1024ull * 1024ull);
    const uint64_t hi_va = d_4g.va + (4ull << 30);
    if ((d_4g.va >> 32) == (hi_va >> 32))
      throw std::runtime_error("4 GiB span did not cross bit-32 boundary");
    verify_size(4096u,    false, "AG_4G_SHORT_LO", d_4g.va);
    verify_size(4096u,    false, "AG_4G_SHORT_HI", hi_va);
    verify_size(4194304u, false, "AG_4G_LONG_LO",  d_4g.va);
    verify_size(4194304u, false, "AG_4G_LONG_HI",  hi_va);
  }

  // Staggered Receiver-side Same-Buffer WAR proof: Rank 0 submits op0(A->d_recv) + op1(B->d_recv)
  // immediately; Rank 1 completes op0, sleeps 2ms, verifies d_recv==A (hardware RDV blocks early
  // overwrite), then runs op1 and verifies d_recv==B.
  {
    constexpr size_t kSz = 16384u, kEl = kSz / 2u;
    auto* tx = static_cast<uint16_t*>(h_tx.ptr);
    auto* rx = static_cast<uint16_t*>(h_rx.ptr);
    for (size_t i = 0; i < kEl; ++i) tx[i] = static_cast<uint16_t>(0xA000u | (rank << 11) | (i & 0x7FFu));
    rdv.pdma_copy_sync(h_tx.va, d_send.va, kSz, true);
    for (size_t i = 0; i < kEl; ++i) tx[i] = static_cast<uint16_t>(0xB000u | (rank << 11) | (i & 0x7FFu));
    rdv.pdma_copy_sync(h_tx.va, d_send2.va, kSz, true);
    std::memset(rx, 0, kSz * 2u);
    rdv.pdma_copy_sync(h_rx.va, d_recv.va, kSz * 2u, true);
    shm->barrier();
    if (rank == 0u) {
      (void)rdv.enqueue_ag(d_send.va,  d_recv.va, kEl, true,  false, true, d_recv.va, false);
      (void)rdv.enqueue_ag(d_send2.va, d_recv.va, kEl, false, true,  true, d_recv.va, false);
      rdv.run_and_wait(2u, 9u, "STAGGERED_RECV_WAR_R0");
    } else {
      (void)rdv.enqueue_ag(d_send.va, d_recv.va, kEl, true, false, true, d_recv.va + kSz, false);
      rdv.run_and_wait(1u, 9u, "STAGGERED_RECV_WAR_R1_OP0");
      ::usleep(2000);
      rdv.pdma_copy_sync(d_recv.va, h_rx.va, kSz * 2u, false);
      for (uint32_t s = 0; s < 2u; ++s)
        for (size_t i = 0; i < kEl; ++i)
          if (rx[s * kEl + i] != static_cast<uint16_t>(0xA000u | (s << 11) | (i & 0x7FFu)))
            throw std::runtime_error("STAGGERED_RECV_WAR op0 clobbered during 2ms stall");
      (void)rdv.enqueue_ag(d_send2.va, d_recv.va, kEl, false, true, true, d_recv.va + kSz, false);
      rdv.run_and_wait(1u, 9u, "STAGGERED_RECV_WAR_R1_OP1");
      rdv.pdma_copy_sync(d_recv.va, h_rx.va, kSz * 2u, false);
      for (uint32_t s = 0; s < 2u; ++s)
        for (size_t i = 0; i < kEl; ++i)
          if (rx[s * kEl + i] != static_cast<uint16_t>(0xB000u | (s << 11) | (i & 0x7FFu)))
            throw std::runtime_error("STAGGERED_RECV_WAR op1 mismatch");
    }
    shm->barrier();
  }

  // Staggered Sender-side WAR proof: Rank 0 submits op0(d_send[A]) -> SM1 SOB fence on su_send ->
  // EDMA(B -> d_send) -> SM1 SOB fence -> op1(d_send[B]) while Rank 1 sleeps 2ms before posting.
  {
    constexpr size_t kSz = 16384u, kEl = kSz / 2u;
    auto* tx = static_cast<uint16_t*>(h_tx.ptr);
    auto* rx = static_cast<uint16_t*>(h_rx.ptr);
    for (size_t i = 0; i < kEl; ++i) tx[i] = static_cast<uint16_t>(0xA500u | rank);
    rdv.pdma_copy_sync(h_tx.va, d_send.va, kSz, true);
    for (size_t i = 0; i < kEl; ++i) tx[i] = static_cast<uint16_t>(0xB600u | rank);
    rdv.pdma_copy_sync(h_tx.va, d_send2.va, kSz, true);
    std::memset(rx, 0, kSz * 2u);
    rdv.pdma_copy_sync(h_rx.va, d_recv.va, kSz * 2u, true);
    rdv.pdma_copy_sync(h_rx.va, d_recv2.va, kSz * 2u, true);
    shm->barrier();
    if (rank == 0u) {
      const uint32_t s0 = rdv.enqueue_ag(d_send.va, d_recv.va, kEl, false, false, false, 0u, false);
      rdv.emit_q_wait_sob(rdv.su_send, s0, 6u, 64u);
      rdv.push_edma_copy(d_send2.va, d_send.va, kSz, rdv.edma_sob);
      rdv.emit_q_wait_sob(rdv.su_send, rdv.edma_sob, 3u, 65u);
      const uint32_t s1 = rdv.enqueue_ag(d_send.va, d_recv2.va, kEl, false, false, false, 0u, false);
      rdv.su_send.submit();
      rdv.su_recv.submit();
      (void)rdv.wait_sob(s0, 6u, "SEND_WAR_S0");
      (void)rdv.wait_sob(rdv.edma_sob, 3u, "SEND_WAR_EDMA");
      (void)rdv.wait_sob(s1, 6u, "SEND_WAR_S1");
      scal_write_mapped_reg(&rdv.sm1_objs[s0], encode_sob_set(0u, false));
      scal_write_mapped_reg(&rdv.sm1_objs[rdv.edma_sob], encode_sob_set(0u, false));
      scal_write_mapped_reg(&rdv.sm1_objs[s1], encode_sob_set(0u, false));
    } else {
      ::usleep(2000);
      (void)rdv.enqueue_ag(d_send.va,  d_recv.va,  kEl, false, false, false, 0u, false);
      (void)rdv.enqueue_ag(d_send2.va, d_recv2.va, kEl, false, false, false, 0u, false);
      rdv.run_and_wait(2u, 6u, "SEND_WAR_R1");
      rdv.pdma_copy_sync(d_recv.va, h_rx.va, kSz, false);
      for (size_t i = 0; i < kEl; ++i)
        if (rx[i] != 0xA500u) throw std::runtime_error("STAGGERED_SEND_WAR op0 corrupted");
      rdv.pdma_copy_sync(d_recv2.va, h_rx.va, kSz, false);
      for (size_t i = 0; i < kEl; ++i)
        if (rx[i] != 0xB600u) throw std::runtime_error("STAGGERED_SEND_WAR op1 corrupted");
    }
    shm->barrier();
  }

  // Cross-NIC size-change WAW (4 MiB -> 16 KiB same buffer) + 200x RDV fence stress +
  // 60-op mid-pipeline SOB-ring wraparound chained via dual-write SM1->SM3 LongSO auto-reset.
  {
    auto* tx = static_cast<uint16_t*>(h_tx.ptr);
    auto* rx = static_cast<uint16_t*>(h_rx.ptr);
    for (size_t i = 0; i < (4u << 20) / 2u; ++i) tx[i] = static_cast<uint16_t>(0x1111u + rank);
    rdv.pdma_copy_sync(h_tx.va, d_send.va, 4u << 20, true);
    for (size_t i = 0; i < 16384u / 2u; ++i) tx[i] = static_cast<uint16_t>(0x2222u + rank);
    rdv.pdma_copy_sync(h_tx.va, d_send2.va, 16384u, true);
    for (int rep = 0; rep < 10; ++rep) {
      std::memset(rx, 0, 32768u);
      rdv.pdma_copy_sync(h_rx.va, d_recv.va, 32768u, true);
      shm->barrier();
      (void)rdv.enqueue_ag(d_send.va,  d_recv.va, (4u << 20) / 2u, true, false, false, 0u, false);
      (void)rdv.enqueue_ag(d_send2.va, d_recv.va, 16384u / 2u,     false, true, false, 0u, false);
      rdv.run_and_wait(2u, 6u, "CROSS_NIC_WAW_4M_16K");
      shm->barrier();
      rdv.pdma_copy_sync(d_recv.va + (1u - rank) * 16384u, h_rx.va, 16384u, false);
      const uint16_t exp = static_cast<uint16_t>(0x2222u + (1u - rank));
      for (size_t i = 0; i < 16384u / 2u; ++i)
        if (rx[i] != exp) throw std::runtime_error("CROSS_NIC_WAW_4M_16K mismatch");
    }

    for (int it = 0; it < 200; ++it) {
      (void)rdv.enqueue_ag(d_recv.va + rank * 16384u, d_recv.va, 8192u,
                           /*notify_ack=*/(it < 199), /*wait_acks=*/(it > 0), false, 0u, true);
      rdv.su_send.submit();
      rdv.su_recv.submit();
      rdv.wait_sm3_lso(rdv.sm3_lso_target, "RDV_FENCE_200X_SM3");
    }

    // 60-op pipelined per-layer submit crossing kSobRingCount=64 boundary with data + auto-reset verify.
    for (size_t i = 0; i < 8192u; ++i) tx[i] = static_cast<uint16_t>(0xC000u | (rank << 11) | (i & 0x7FFu));
    rdv.pdma_copy_sync(h_tx.va, d_send.va, 16384u, true);
    std::memset(rx, 0, 32768u);
    rdv.pdma_copy_sync(h_rx.va, d_recv.va, 32768u, true);
    shm->barrier();
    const uint32_t c0 = rdv.sob_cursor;
    for (int k = 0; k < 60; ++k) {
      (void)rdv.enqueue_ag(d_send.va, d_recv.va, 8192u, /*notify_ack=*/(k < 59),
                           /*wait_acks=*/(k > 0), true, d_recv.va + rank * 16384u, /*chain_sm3=*/true);
      rdv.su_send.submit();
      rdv.su_recv.submit();
    }
    rdv.wait_sm3_lso(rdv.sm3_lso_target, "PIPE60_SM3_WRAP");
    shm->barrier();
    if ((c0 / kSobRingCount) == ((rdv.sob_cursor - 1u) / kSobRingCount))
      throw std::runtime_error("PIPE60_SM3_WRAP did not wrap across kSobRingCount=64");
    rdv.pdma_copy_sync(d_recv.va, h_rx.va, 32768u, false);
    for (uint32_t s = 0; s < 2u; ++s)
      for (size_t i = 0; i < 8192u; ++i)
        if (rx[s * 8192u + i] != static_cast<uint16_t>(0xC000u | (s << 11) | (i & 0x7FFu)))
          throw std::runtime_error("PIPE60_SM3_WRAP data mismatch");
    for (uint32_t i = 0; i < kSobRingCount; ++i) {
      if ((scal_read_mapped_reg(&rdv.sm1_objs[rdv.sob_base + i]) & 0x7FFFu) != 0u)
        throw std::runtime_error("SM1 dual-write monitor failed to auto-reset SOB");
    }
  }
  shm->barrier();
  if (rank == 0u) {
    std::printf("[probe_rdv] CORRECTNESS ALL PASS: 64B..32M(25sz IP+OOP, incl 200B unaligned->long_t, "
                "cl_cnt 3<->4 & 8191<->8192), 4GiB MSB(short+long), staggered recv+send WAR, "
                "4M->16K WAW, 200x+60x SM3-LongSO auto-reset wrap 0-bit exact\n");
    std::printf("\n| Size   | Op              | RDV_SM3(us) | RDV_SM1(us) | BusBW_SM3(GB/s) |\n");
    std::printf("| :----- | :-------------- | ----------: | ----------: | --------------: |\n");
  }

  const struct { const char* name; size_t chunk_bytes; } bench_sz[] = {
      {"256B", 256u}, {"2K", 2048u}, {"6K", 6144u}, {"16K", 16384u}, {"64K", 65536u},
      {"128K", 131072u}, {"1M", 1048576u}, {"4M", 4194304u}, {"16M", 16777216u}, {"32M", 33554432u},
  };
  auto bench_1op_mode = [&](size_t chunk_bytes, bool oop, bool use_sm3) -> double {
    const uint32_t elems = static_cast<uint32_t>(chunk_bytes / 2u);
    const uint64_t s_va = oop ? d_send.va : (d_recv.va + rank * chunk_bytes);
    const uint32_t sigs = oop ? 9u : 6u;
    auto run1 = [&](const char* tag) {
      const uint32_t sob = rdv.enqueue_ag(s_va, d_recv.va, elems, false, false,
                                          oop, d_recv.va + rank * chunk_bytes, use_sm3);
      rdv.su_send.submit();
      rdv.su_recv.submit();
      if (use_sm3) rdv.wait_sm3_lso(rdv.sm3_lso_target, tag);
      else (void)rdv.wait_sob(sob, sigs, tag);
      return sob;
    };
    for (int w = 0; w < 5; ++w) {
      shm->barrier();
      const uint32_t sob = run1("warmup");
      if (!use_sm3) scal_write_mapped_reg(&rdv.sm1_objs[sob], encode_sob_set(0u, false));
    }
    std::vector<double> us;
    us.reserve(25);
    for (int it = 0; it < 25; ++it) {
      shm->barrier();
      const auto t0 = std::chrono::steady_clock::now();
      const uint32_t sob = run1("bench");
      const auto t1 = std::chrono::steady_clock::now();
      if (!use_sm3) scal_write_mapped_reg(&rdv.sm1_objs[sob], encode_sob_set(0u, false));
      us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(us.begin(), us.end());
    shm->rank_med_us[rank] = us[us.size() / 2u];
    shm->barrier();
    return std::max(shm->rank_med_us[0], shm->rank_med_us[1]);
  };
  for (const auto& b : bench_sz) {
    for (bool oop : {false, true}) {
      const double med_sm3 = bench_1op_mode(b.chunk_bytes, oop, true);
      const double med_sm1 = bench_1op_mode(b.chunk_bytes, oop, false);
      const double busbw = (double(b.chunk_bytes)) / (med_sm3 * 1e-6) / 1e9;
      if (rank == 0u) {
        std::printf("| %-6s | %-15s | %11.2f | %11.2f | %15.2f |\n",
                    b.name, oop ? "AG_OOP" : "AG_IP", med_sm3, med_sm1, busbw);
      }
    }
  }

  auto bench_40l_mode = [&](size_t chunk_bytes, bool fenced, bool per_layer_submit, bool use_sm3) -> double {
    const uint32_t elems = static_cast<uint32_t>(chunk_bytes / 2u);
    auto run40 = [&](const char* tag) {
      for (int l = 0; l < 40; ++l) {
        const uint64_t base = fenced ? d_recv.va : ((l & 1) ? (d_recv.va + chunk_bytes * 2u) : d_recv.va);
        (void)rdv.enqueue_ag(base + rank * chunk_bytes, base, elems,
                             /*notify_ack=*/(fenced && l < 39),
                             /*wait_acks=*/(fenced && l > 0), false, 0u, use_sm3);
        if (per_layer_submit) {
          rdv.su_send.submit();
          rdv.su_recv.submit();
        }
      }
      if (!per_layer_submit) {
        rdv.su_send.submit();
        rdv.su_recv.submit();
      }
      if (use_sm3) rdv.wait_sm3_lso(rdv.sm3_lso_target, tag);
      else {
        const uint32_t start = rdv.sob_cursor - 40u;
        for (uint32_t i = 0; i < 40u; ++i)
          (void)rdv.wait_sob(rdv.sob_base + ((start + i) % kSobRingCount), 6u, tag);
      }
    };
    for (int w = 0; w < 3; ++w) {
      shm->barrier();
      run40("w40");
      if (!use_sm3) rdv.reset_last(40u);
    }
    std::vector<double> us;
    for (int it = 0; it < 15; ++it) {
      shm->barrier();
      const auto t0 = std::chrono::steady_clock::now();
      run40("b40");
      const auto t1 = std::chrono::steady_clock::now();
      if (!use_sm3) rdv.reset_last(40u);
      us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(us.begin(), us.end());
    shm->rank_med_us[rank] = us[us.size() / 2u];
    shm->barrier();
    return std::max(shm->rank_med_us[0], shm->rank_med_us[1]);
  };
  auto print_40l = [&](const char* sz_name, const char* op_name, size_t sz, bool fenced, bool per_layer_submit) {
    const double med_sm3 = bench_40l_mode(sz, fenced, per_layer_submit, true);
    const double med_sm1 = bench_40l_mode(sz, fenced, per_layer_submit, false);
    const double busbw = (40.0 * double(sz)) / (med_sm3 * 1e-6) / 1e9;
    if (rank == 0u) {
      std::printf("| %-6s | %-15s | %11.2f | %11.2f | %15.2f |\n",
                  sz_name, op_name, med_sm3, med_sm1, busbw);
    }
  };
  // Honest 40-submit (matches per-layer LLM / test_native_comm) + 1-submit diagnostic
  print_40l("16K", "AG40L_PP_40S",   16384u,   false, true);
  print_40l("16K", "AG40L_FENC_40S", 16384u,   true,  true);
  print_40l("16K", "AG40L_PP_1S",    16384u,   false, false);
  print_40l("1M",  "AG40L_PP_40S",   1048576u, false, true);
  print_40l("1M",  "AG40L_FENC_40S", 1048576u, true,  true);

  shm->barrier();
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const char* cfg = (argc > 1) ? argv[1] : std::getenv("SCAL_CONFIG_FILE_PATH");
  if (!cfg || !cfg[0]) cfg = "tools/scal-g2m.json";
  auto* shm = static_cast<ShmSync*>(
      ::mmap(nullptr, sizeof(ShmSync), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
  if (shm == MAP_FAILED) return 1;
  new (shm) ShmSync();
  const pid_t pid = ::fork();
  if (pid < 0) return 2;
  int rc = 0;
  try {
    rc = run_worker(pid == 0 ? 1u : 0u, shm, cfg);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[probe_rdv][rank %u] FATAL: %s\n", pid == 0 ? 1u : 0u, e.what());
    shm->signal_abort();
    rc = 1;
  }
  if (pid == 0) _exit(rc);
  int st = 0;
  ::waitpid(pid, &st, 0);
  const int child_rc = WIFEXITED(st) ? WEXITSTATUS(st) : 99;
  ::munmap(shm, sizeof(ShmSync));
  return (rc == 0 && child_rc == 0) ? 0 : 1;
}
