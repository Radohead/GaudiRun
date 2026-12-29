// SPDX-License-Identifier: Apache-2.0
// Private bare-metal Gaudi2 RDMA transport over dlopen(libibverbshl.so.1, libhbl.so.1).
// The include root may expose `src/` (canonical `comm/...` form) or only this
// translation unit's own directory on the quote search path.
#if defined(__has_include)
#if __has_include("comm/hbl_transport.hpp")
#include "comm/hbl_transport.hpp"
#else
#include "hbl_transport.hpp"
#endif
#else
#include "comm/hbl_transport.hpp"
#endif

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>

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

#ifndef HBL_IB_MTU_8192
#define HBL_IB_MTU_8192 6
#endif

namespace g2m::comm_detail {

namespace {

struct HblApi {
  struct ibv_device** (*get_device_list)(int*) = nullptr;
  void (*free_device_list)(struct ibv_device**) = nullptr;
  const char* (*get_device_name)(struct ibv_device*) = nullptr;
  int (*close_device)(struct ibv_context*) = nullptr;
  struct ibv_pd* (*alloc_pd)(struct ibv_context*) = nullptr;
  int (*dealloc_pd)(struct ibv_pd*) = nullptr;
  int (*query_port)(struct ibv_context*, uint8_t, struct ibv_port_attr*) = nullptr;
  struct ibv_qp* (*create_qp)(struct ibv_pd*, struct ibv_qp_init_attr*) = nullptr;
  int (*destroy_qp)(struct ibv_qp*) = nullptr;
  int (*destroy_cq)(struct ibv_cq*) = nullptr;

  struct ibv_context* (*dv_open_device)(struct ibv_device*, struct hbldv_ucontext_attr*) = nullptr;
  int (*dv_query_device)(struct ibv_context*, struct hbldv_device_attr*) = nullptr;
  int (*dv_set_port_ex)(struct ibv_context*, struct hbldv_port_ex_attr*) = nullptr;
  struct ibv_cq* (*dv_create_cq)(struct ibv_context*, int, struct ibv_comp_channel*, int,
                                 struct hbldv_cq_attr*) = nullptr;
  struct hbldv_usr_fifo* (*dv_create_usr_fifo)(struct ibv_context*,
                                               struct hbldv_usr_fifo_attr*) = nullptr;
  int (*dv_destroy_usr_fifo)(struct hbldv_usr_fifo*) = nullptr;
  int (*dv_modify_qp)(struct ibv_qp*, struct ibv_qp_attr*, int, struct hbldv_qp_attr*) = nullptr;
  int (*dv_query_qp)(struct ibv_qp*, struct hbldv_query_qp_attr*) = nullptr;

  std::mutex mu;
  bool loaded = false;
  void* ibv_handle = nullptr;
  void* hbl_handle = nullptr;

  void ensure_loaded() {
    std::lock_guard<std::mutex> lk(mu);
    if (loaded) return;
    if (!ibv_handle) {
      ibv_handle = ::dlopen("/opt/habanalabs/rdma-core/lib/libibverbshl.so.1",
                            RTLD_NOW | RTLD_GLOBAL);
      if (!ibv_handle) ibv_handle = ::dlopen("libibverbshl.so.1", RTLD_NOW | RTLD_GLOBAL);
    }
    if (!hbl_handle) {
      hbl_handle = ::dlopen("/opt/habanalabs/rdma-core/lib/libhbl.so.1",
                            RTLD_NOW | RTLD_LOCAL);
      if (!hbl_handle) hbl_handle = ::dlopen("libhbl.so.1", RTLD_NOW | RTLD_LOCAL);
    }
    if (!ibv_handle || !hbl_handle) {
      throw std::runtime_error(
          "g2m Comm: failed to dlopen libibverbshl.so.1 / libhbl.so.1");
    }

    auto sym_ibv = [&](const char* name) -> void* {
      void* p = ::dlsym(ibv_handle, name);
      if (!p) throw std::runtime_error(std::string("g2m Comm: missing symbol ") + name);
      return p;
    };
    auto sym_hbl = [&](const char* name) -> void* {
      void* p = ::dlsym(hbl_handle, name);
      if (!p) throw std::runtime_error(std::string("g2m Comm: missing symbol ") + name);
      return p;
    };

    get_device_list     = reinterpret_cast<decltype(get_device_list)>(sym_ibv("hlibv_get_device_list"));
    free_device_list    = reinterpret_cast<decltype(free_device_list)>(sym_ibv("hlibv_free_device_list"));
    get_device_name     = reinterpret_cast<decltype(get_device_name)>(sym_ibv("hlibv_get_device_name"));
    close_device        = reinterpret_cast<decltype(close_device)>(sym_ibv("hlibv_close_device"));
    alloc_pd            = reinterpret_cast<decltype(alloc_pd)>(sym_ibv("hlibv_alloc_pd"));
    dealloc_pd          = reinterpret_cast<decltype(dealloc_pd)>(sym_ibv("hlibv_dealloc_pd"));
    create_qp           = reinterpret_cast<decltype(create_qp)>(sym_ibv("hlibv_create_qp"));
    destroy_qp          = reinterpret_cast<decltype(destroy_qp)>(sym_ibv("hlibv_destroy_qp"));
    destroy_cq          = reinterpret_cast<decltype(destroy_cq)>(sym_ibv("hlibv_destroy_cq"));
    // Optional symbol: gracefully falls back to hw_ports_mask_ if absent.
    query_port          = reinterpret_cast<decltype(query_port)>(::dlsym(ibv_handle, "hlibv_query_port"));

    dv_open_device      = reinterpret_cast<decltype(dv_open_device)>(sym_hbl("hbldv_open_device"));
    dv_query_device     = reinterpret_cast<decltype(dv_query_device)>(sym_hbl("hbldv_query_device"));
    dv_set_port_ex      = reinterpret_cast<decltype(dv_set_port_ex)>(sym_hbl("hbldv_set_port_ex"));
    dv_create_cq        = reinterpret_cast<decltype(dv_create_cq)>(sym_hbl("hbldv_create_cq"));
    dv_create_usr_fifo  = reinterpret_cast<decltype(dv_create_usr_fifo)>(sym_hbl("hbldv_create_usr_fifo"));
    dv_destroy_usr_fifo = reinterpret_cast<decltype(dv_destroy_usr_fifo)>(sym_hbl("hbldv_destroy_usr_fifo"));
    dv_modify_qp        = reinterpret_cast<decltype(dv_modify_qp)>(sym_hbl("hbldv_modify_qp"));
    dv_query_qp         = reinterpret_cast<decltype(dv_query_qp)>(sym_hbl("hbldv_query_qp"));

    loaded = true;
  }
};

HblApi& hbl_api() {
  static HblApi api;
  return api;
}

// Both process-wide singletons are intentionally immortal (heap-allocated, never
// destroyed at exit) so process transport teardown can never run after the
// dlopen'ed RDMA symbols and the HblApi singleton are already torn down.
std::mutex& process_transport_mu() {
  static std::mutex* mu = new std::mutex();
  return *mu;
}

struct ProcessTransportSlot {
  std::unique_ptr<HblTransport> transport;
  uint32_t active_comms = 0u;
  uint32_t quarantined_comms = 0u;
};

std::unordered_map<int, ProcessTransportSlot>& process_transports() {
  static auto* transports = new std::unordered_map<int, ProcessTransportSlot>();
  return *transports;
}

}  // namespace

std::string HblTransport::resolve_ib_dev_name(int hlthunk_fd) {
  char pci_bus_id[64]{};
  if (hlthunk_get_pci_bus_id_from_fd(hlthunk_fd, pci_bus_id, sizeof(pci_bus_id)) != 0 ||
      pci_bus_id[0] == '\0') {
    throw std::runtime_error("HblTransport: hlthunk_get_pci_bus_id_from_fd failed");
  }
  const std::string dir_path = std::string("/sys/bus/pci/devices/") + pci_bus_id + "/infiniband";
  DIR* dir = ::opendir(dir_path.c_str());
  if (!dir) {
    throw std::runtime_error("HblTransport: cannot open " + dir_path +
                             " (is Gaudi2 RDMA driver loaded?)");
  }
  std::string found;
  while (struct dirent* ent = ::readdir(dir)) {
    if (ent->d_name[0] == '.') continue;
    found = ent->d_name;
    break;
  }
  ::closedir(dir);
  if (found.empty()) {
    throw std::runtime_error("HblTransport: no InfiniBand device under " + dir_path);
  }
  return found;
}

void HblTransport::open(const std::string& ib_dev_name, int core_fd,
                        uint32_t local_module_id, uint32_t allowed_card_mask,
                        bool allow_all_modules) {
  // Double Hardware Mask Guard: reject disallowed masks/modules BEFORE any dlopen
  // or hbldv_open_device so a bad topology can never touch device hardware.
  validate_allowed_card_mask(allowed_card_mask, allow_all_modules);
  if (local_module_id >= 8u) {
    throw std::invalid_argument(
        "HblTransport: local_module_id " + std::to_string(local_module_id) +
        " is outside the 8-module HLS2 scale-up domain [0..7]");
  }
  if ((allowed_card_mask & (1u << local_module_id)) == 0u) {
    throw std::invalid_argument(
        "HblTransport: local_module_id " + std::to_string(local_module_id) +
        " is not permitted by allowed_card_mask " +
        comm_mask_detail::hex32(allowed_card_mask));
  }

  std::lock_guard<std::mutex> lk(mu_);
  close_locked();
  HblApi& api = hbl_api();
  api.ensure_loaded();

  int num_devs = 0;
  struct ibv_device** list = api.get_device_list(&num_devs);
  if (!list || num_devs <= 0) {
    throw std::runtime_error("HblTransport: hlibv_get_device_list returned no devices");
  }
  struct ibv_device* target = nullptr;
  for (int i = 0; i < num_devs; ++i) {
    const char* name = api.get_device_name(list[i]);
    if (name && ib_dev_name == name) {
      target = list[i];
      break;
    }
  }
  if (!target) {
    api.free_device_list(list);
    throw std::runtime_error("HblTransport: InfiniBand device '" + ib_dev_name + "' not found");
  }

  // Pass ports_mask = 0ULL in DV mode: kernel permits all enabled ports without
  // pre-initializing any port (ports are initialized lazily by hbldv_set_port_ex),
  // and returns the authoritative 0-based hw_ports_mask via hbldv_query_device.
  struct hbldv_ucontext_attr uattr{};
  uattr.ports_mask = 0ULL;
  uattr.core_fd = core_fd;
  struct ibv_context* ctx = api.dv_open_device(target, &uattr);
  api.free_device_list(list);
  if (!ctx) {
    throw std::runtime_error("HblTransport: hbldv_open_device('" + ib_dev_name +
                             "') failed (errno=" + std::to_string(errno) + ")");
  }

  struct hbldv_device_attr dattr{};
  const int qrc = api.dv_query_device(ctx, &dattr);
  if (qrc != 0 || dattr.hw_ports_mask == 0ULL) {
    (void)api.close_device(ctx);
    throw std::runtime_error("HblTransport: hbldv_query_device('" + ib_dev_name +
                             "') failed (rc=" + std::to_string(qrc) + ")");
  }
  uint32_t map[24]{};
  const uint32_t mapped_ports = build_hw_to_ib_port_map(dattr.hw_ports_mask, map);
  if (mapped_ports == 0u || mapped_ports != dattr.num_ports) {
    (void)api.close_device(ctx);
    throw std::runtime_error("HblTransport: hw_ports_mask port count (" +
                             std::to_string(mapped_ports) + ") does not match num_ports (" +
                             std::to_string(dattr.num_ports) + ")");
  }

  struct ibv_pd* pd = api.alloc_pd(ctx);
  if (!pd) {
    (void)api.close_device(ctx);
    throw std::runtime_error("HblTransport: hlibv_alloc_pd failed");
  }

  ib_dev_name_ = ib_dev_name;
  ctx_ = ctx;
  pd_ = pd;
  hw_ports_mask_ = dattr.hw_ports_mask;
  for (uint32_t i = 0; i < 24u; ++i) {
    hw_to_ib_port_[i] = map[i];
  }
  local_module_id_ = local_module_id;
  allowed_card_mask_ = allowed_card_mask;
}

void HblTransport::close() noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  close_locked();
}

void HblTransport::close_locked() noexcept {
  if (ctx_ || pd_) {
    HblApi& api = hbl_api();
    for (int p = 0; p < 24; ++p) {
      if (port_uf_[p]) {
        if (api.dv_destroy_usr_fifo) {
          (void)api.dv_destroy_usr_fifo(static_cast<struct hbldv_usr_fifo*>(port_uf_[p]));
        }
        port_uf_[p] = nullptr;
      }
      if (port_cq_[p]) {
        if (api.destroy_cq) {
          (void)api.destroy_cq(static_cast<struct ibv_cq*>(port_cq_[p]));
        }
        port_cq_[p] = nullptr;
      }
      port_db_lbu_[p] = 0;
      port_wq_size_[p] = 0;
      hw_to_ib_port_[p] = 0;
    }
    if (pd_) {
      if (api.dealloc_pd) (void)api.dealloc_pd(static_cast<struct ibv_pd*>(pd_));
      pd_ = nullptr;
    }
    if (ctx_) {
      if (api.close_device) (void)api.close_device(static_cast<struct ibv_context*>(ctx_));
      ctx_ = nullptr;
    }
    hw_ports_mask_ = 0;
    ib_dev_name_.clear();
  }
  configured_hw_ports_mask_ = 0;
  local_module_id_ = 0;
  allowed_card_mask_ = 0;
}

bool HblTransport::is_open() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return ctx_ != nullptr;
}

uint32_t HblTransport::local_module_id() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return local_module_id_;
}

uint32_t HblTransport::allowed_card_mask() const noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  return allowed_card_mask_;
}

uint32_t HblTransport::hw_to_ib_port(uint32_t hw_port) const {
  std::lock_guard<std::mutex> lk(mu_);
  return hw_to_ib_port_locked(hw_port);
}

uint32_t HblTransport::query_active_hw_ports_mask() const {
  std::lock_guard<std::mutex> lk(mu_);
  if (!ctx_ || local_module_id_ >= 8u) return 0u;
  uint32_t fallback = 0u;
  for (uint32_t hw = 0u; hw < 24u; ++hw) {
    if ((hw_ports_mask_ & (1ULL << hw)) != 0ULL && kHls2Peer[local_module_id_][hw] >= 0) {
      fallback |= (1u << hw);
    }
  }
  HblApi& api = hbl_api();
  if (!api.query_port) return fallback;
  auto* ctx = static_cast<struct ibv_context*>(ctx_);
  uint32_t active = 0u;
  bool any_ok = false;
  for (uint32_t hw = 0u; hw < 24u; ++hw) {
    if ((fallback & (1u << hw)) == 0u || hw_to_ib_port_[hw] == 0u) continue;
    struct ibv_port_attr pa{};
    if (api.query_port(ctx, static_cast<uint8_t>(hw_to_ib_port_[hw]), &pa) == 0) {
      any_ok = true;
      if (pa.state == IBV_PORT_ACTIVE) {
        active |= (1u << hw);
      }
    }
  }
  return any_ok ? active : fallback;
}

UsrFifoHandle HblTransport::alloc_port_usr_fifo(uint32_t hw_port, bool prefer_dedicated,
                                                uint32_t wq_size) {
  if (wq_size == 0u || (wq_size & (wq_size - 1u)) != 0u) {
    throw std::invalid_argument("HblTransport: wq_size must be a power of 2");
  }
  std::lock_guard<std::mutex> lk(mu_);
  if (!ctx_) throw std::logic_error("HblTransport: not open");
  validate_hls2_port_allowed(local_module_id_, hw_port, allowed_card_mask_);
  ensure_port_ready_locked(hw_port, wq_size);
  const uint32_t ib_port = hw_to_ib_port_locked(hw_port);
  if (prefer_dedicated) {
    HblApi& api = hbl_api();
    if (api.dv_create_usr_fifo) {
      struct hbldv_usr_fifo_attr fa{};
      fa.port_num = ib_port;
      fa.usr_fifo_type = HBLDV_USR_FIFO_TYPE_DB;
      struct hbldv_usr_fifo* uf =
          api.dv_create_usr_fifo(static_cast<struct ibv_context*>(ctx_), &fa);
      if (uf != nullptr) {
        return UsrFifoHandle{uf, hw_port,
                             nic_db_lbu(hw_port, uf->usr_fifo_num, uf->regs_offset), true};
      }
      // Graceful fallback on kernel limit (ENOSPC / EBUSY / null).
    }
  }
  return UsrFifoHandle{nullptr, hw_port, port_db_lbu_[hw_port], false};
}

void HblTransport::release_port_usr_fifo(UsrFifoHandle& handle) noexcept {
  if (handle.owned && handle.uf != nullptr) {
    std::lock_guard<std::mutex> lk(mu_);
    if (ctx_) {
      HblApi& api = hbl_api();
      if (api.dv_destroy_usr_fifo) {
        (void)api.dv_destroy_usr_fifo(static_cast<struct hbldv_usr_fifo*>(handle.uf));
      }
    }
  }
  handle = UsrFifoHandle{};
}

uint32_t HblTransport::hw_to_ib_port_locked(uint32_t hw_port) const {
  if (hw_port >= 24u || hw_to_ib_port_[hw_port] == 0u) {
    throw std::invalid_argument(
        "HblTransport: physical NIC hw_port " + std::to_string(hw_port) +
        " is out of range or disabled on device '" + ib_dev_name_ + "'");
  }
  return hw_to_ib_port_[hw_port];
}

void HblTransport::ensure_port_ready_locked(uint32_t hw_port, uint32_t wq_size) {
  if (!ctx_) throw std::logic_error("HblTransport: not open");
  const uint32_t ib_port = hw_to_ib_port_locked(hw_port);
  if ((configured_hw_ports_mask_ & (1ULL << hw_port)) != 0ULL) {
    if (wq_size > port_wq_size_[hw_port]) {
      throw std::invalid_argument(
          "HblTransport: requested wq_size exceeds initialized port WQ depth");
    }
    return;
  }

  HblApi& api = hbl_api();
  auto* ctx = static_cast<struct ibv_context*>(ctx_);

  struct hbldv_port_ex_attr pa{};
  pa.port_num = ib_port;
  pa.caps = HBLDV_PORT_CAP_ADVANCED;
  // Support up to 32 concurrent QPs per physical NIC port for overlapping sub-communicators
  // + dual-QP per-port striping (32 * 2048 * 32B = 2 MiB <= 4 MiB DMA_COHERENT_MAX_SIZE -> MMU bypass ON).
  pa.wq_arr_attr[HBLDV_WQ_ARRAY_TYPE_GENERIC].max_num_of_wqs = 32u;
  pa.wq_arr_attr[HBLDV_WQ_ARRAY_TYPE_GENERIC].max_num_of_wqes_in_wq = wq_size;
  pa.wq_arr_attr[HBLDV_WQ_ARRAY_TYPE_GENERIC].mem_id = HBLDV_MEM_HOST;
  pa.wq_arr_attr[HBLDV_WQ_ARRAY_TYPE_GENERIC].swq_granularity = HBLDV_SWQE_GRAN_32B;

  const int rc = api.dv_set_port_ex(ctx, &pa);
  if (rc != 0) {
    throw std::runtime_error("HblTransport: hbldv_set_port_ex(hw_port=" +
                             std::to_string(hw_port) + ", ib_port=" + std::to_string(ib_port) +
                             ") failed (rc=" + std::to_string(rc) + ")");
  }

  struct hbldv_cq_attr ca{};
  ca.port_num = ib_port;
  ca.cq_type = HBLDV_CQ_TYPE_QP;
  struct ibv_cq* cq = api.dv_create_cq(
      ctx, static_cast<int>(wq_size > 512u ? wq_size : 512u), nullptr, 0, &ca);
  if (!cq) {
    throw std::runtime_error("HblTransport: hbldv_create_cq(hw_port=" +
                             std::to_string(hw_port) + ", ib_port=" + std::to_string(ib_port) +
                             ") failed (errno=" + std::to_string(errno) + ")");
  }

  struct hbldv_usr_fifo_attr fa{};
  fa.port_num = ib_port;
  fa.usr_fifo_type = HBLDV_USR_FIFO_TYPE_DB;
  struct hbldv_usr_fifo* uf = api.dv_create_usr_fifo(ctx, &fa);
  if (!uf) {
    (void)api.destroy_cq(cq);
    throw std::runtime_error("HblTransport: hbldv_create_usr_fifo(hw_port=" +
                             std::to_string(hw_port) + ", ib_port=" + std::to_string(ib_port) +
                             ") failed (errno=" + std::to_string(errno) + ")");
  }

  port_cq_[hw_port] = cq;
  port_uf_[hw_port] = uf;
  port_db_lbu_[hw_port] = nic_db_lbu(hw_port, uf->usr_fifo_num, uf->regs_offset);
  port_wq_size_[hw_port] = wq_size;
  configured_hw_ports_mask_ |= (1ULL << hw_port);
}

void HblTransport::create_init_qp(QpLink& out_qp, uint32_t hw_port, uint32_t wq_size,
                                  uint64_t override_db_lbu) {
  if (wq_size == 0u || (wq_size & (wq_size - 1u)) != 0u) {
    throw std::invalid_argument("HblTransport: wq_size must be a power of 2");
  }
  std::lock_guard<std::mutex> lk(mu_);
  if (!ctx_) throw std::logic_error("HblTransport: not open");
  // Double Hardware Mask Guard: reject any HLS2 port that leads to a module outside
  // allowed_card_mask (or to an external scale-out port) before DV port setup.
  validate_hls2_port_allowed(local_module_id_, hw_port, allowed_card_mask_);
  ensure_port_ready_locked(hw_port, wq_size);
  const uint32_t ib_port = hw_to_ib_port_locked(hw_port);

  HblApi& api = hbl_api();
  out_qp = QpLink{};
  out_qp.hw_port = hw_port;
  out_qp.ib_port = ib_port;
  out_qp.wq_size = port_wq_size_[hw_port];
  out_qp.wq_mask = out_qp.wq_size - 1u;
  out_qp.sq_pi = 0;
  out_qp.db_lbu = (override_db_lbu != 0u) ? override_db_lbu : port_db_lbu_[hw_port];

  struct ibv_qp_init_attr qia{};
  qia.send_cq = static_cast<struct ibv_cq*>(port_cq_[hw_port]);
  qia.recv_cq = static_cast<struct ibv_cq*>(port_cq_[hw_port]);
  qia.qp_type = IBV_QPT_RC;
  qia.cap.max_send_wr = out_qp.wq_size;
  qia.cap.max_recv_wr = 16;
  qia.cap.max_send_sge = 1;
  qia.cap.max_recv_sge = 1;

  struct ibv_qp* qp = api.create_qp(static_cast<struct ibv_pd*>(pd_), &qia);
  if (!qp) {
    throw std::runtime_error("HblTransport: hlibv_create_qp(hw_port=" +
                             std::to_string(hw_port) + ", ib_port=" + std::to_string(ib_port) +
                             ") failed (errno=" + std::to_string(errno) + ")");
  }
  out_qp.qp = qp;

  struct ibv_qp_attr qa{};
  struct hbldv_qp_attr hqa{};
  qa.qp_state = IBV_QPS_INIT;
  qa.pkey_index = 0;
  qa.port_num = static_cast<uint8_t>(ib_port);
  qa.qp_access_flags = int(IBV_ACCESS_LOCAL_WRITE) | int(IBV_ACCESS_REMOTE_WRITE) |
                       int(IBV_ACCESS_REMOTE_READ);
  hqa.wq_type = HBLDV_WQ_WRITE;
  hqa.wq_granularity = HBLDV_SWQE_GRAN_32B;

  int rc = api.dv_modify_qp(
      qp, &qa,
      int(IBV_QP_STATE) | int(IBV_QP_PKEY_INDEX) | int(IBV_QP_PORT) | int(IBV_QP_ACCESS_FLAGS),
      &hqa);
  if (rc != 0) {
    (void)api.destroy_qp(qp);
    out_qp = QpLink{};
    throw std::runtime_error("HblTransport: modify_qp(INIT, hw_port=" +
                             std::to_string(hw_port) + ", ib_port=" + std::to_string(ib_port) +
                             ") failed (rc=" + std::to_string(rc) + ")");
  }

  struct hbldv_query_qp_attr qqa{};
  rc = api.dv_query_qp(qp, &qqa);
  if (rc != 0) {
    (void)api.destroy_qp(qp);
    out_qp = QpLink{};
    throw std::runtime_error("HblTransport: query_qp(INIT, hw_port=" +
                             std::to_string(hw_port) + ", ib_port=" + std::to_string(ib_port) +
                             ") failed (rc=" + std::to_string(rc) + ")");
  }
  out_qp.local_qpn = qqa.qp_num;
}

void HblTransport::connect_qp_scaleup(QpLink& ql, uint32_t remote_qpn) {
  std::lock_guard<std::mutex> lk(mu_);
  if (!ql.qp) throw std::logic_error("HblTransport::connect_qp_scaleup: null QP");
  HblApi& api = hbl_api();
  auto* qp = static_cast<struct ibv_qp*>(ql.qp);
  const uint32_t ib_port = ql.ib_port;

  struct ibv_qp_attr qa{};
  struct hbldv_qp_attr hqa{};
  qa.qp_state = IBV_QPS_RTR;
  qa.path_mtu = static_cast<enum ibv_mtu>(HBL_IB_MTU_8192);
  qa.dest_qp_num = remote_qpn;
  qa.rq_psn = 0;
  qa.max_dest_rd_atomic = 1;
  qa.min_rnr_timer = 12;
  qa.ah_attr.is_global = 0;  // Direct intra-node scale-up link
  qa.ah_attr.port_num = static_cast<uint8_t>(ib_port);
  hqa.local_key = 0;
  hqa.priority = 2;

  const int rtr_mask =
      int(IBV_QP_STATE) | int(IBV_QP_AV) | int(IBV_QP_PATH_MTU) | int(IBV_QP_DEST_QPN) |
      int(IBV_QP_RQ_PSN) | int(IBV_QP_MAX_DEST_RD_ATOMIC) | int(IBV_QP_MIN_RNR_TIMER);
  int rc = 0;
  for (int attempt = 0; attempt < 8; ++attempt) {
    rc = api.dv_modify_qp(qp, &qa, rtr_mask, &hqa);
    if (rc == 0 || (rc != ETIMEDOUT && rc != EAGAIN && rc != EHOSTUNREACH && rc != ENETUNREACH)) {
      break;
    }
    ::usleep(50000);
  }
  if (rc == EINVAL) {
    std::fprintf(stderr,
                 "[HblTransport] warning: modify_qp(RTR, port=%u) rejected HBL_IB_MTU_8192 "
                 "with EINVAL; retrying once with IBV_MTU_4096\n",
                 ib_port);
    qa.path_mtu = IBV_MTU_4096;
    rc = api.dv_modify_qp(qp, &qa, rtr_mask, &hqa);
  }
  if (rc != 0) {
    throw std::runtime_error("HblTransport: modify_qp(RTR, port=" +
                             std::to_string(ib_port) + ") failed (rc=" + std::to_string(rc) + ")");
  }

  std::memset(&qa, 0, sizeof(qa));
  std::memset(&hqa, 0, sizeof(hqa));
  qa.qp_state = IBV_QPS_RTS;
  qa.sq_psn = 0;
  qa.timeout = 14;
  qa.retry_cnt = 7;
  qa.rnr_retry = 7;
  qa.max_rd_atomic = 1;
  hqa.remote_key = 0;
  hqa.priority = 3;

  rc = api.dv_modify_qp(
      qp, &qa,
      int(IBV_QP_STATE) | int(IBV_QP_TIMEOUT) | int(IBV_QP_RETRY_CNT) | int(IBV_QP_RNR_RETRY) |
          int(IBV_QP_SQ_PSN) | int(IBV_QP_MAX_QP_RD_ATOMIC),
      &hqa);
  if (rc != 0) {
    throw std::runtime_error("HblTransport: modify_qp(RTS, port=" +
                             std::to_string(ib_port) + ") failed (rc=" + std::to_string(rc) + ")");
  }

  // hbldv maps swq_cpu_addr/rwq_cpu_addr ONLY after transitioning to RTS!
  struct hbldv_query_qp_attr qqa{};
  rc = api.dv_query_qp(qp, &qqa);
  if (rc != 0 || !qqa.swq_cpu_addr) {
    throw std::runtime_error("HblTransport: query_qp(RTS, port=" +
                             std::to_string(ib_port) + ") returned null swq_cpu_addr");
  }
  ql.swq = static_cast<volatile Gaudi2SqWqe*>(qqa.swq_cpu_addr);
  ql.rwq = static_cast<volatile Gaudi2RqWqe*>(qqa.rwq_cpu_addr);
  if (ql.rwq) {
    for (uint32_t i = 0; i < ql.wq_size; ++i) {
      const Gaudi2RqWqe rq = encode_rq_wqe_noop(i, 0u);
      ql.rwq[i].data[0] = rq.data[0];
      ql.rwq[i].data[1] = rq.data[1];
    }
  }
}

void HblTransport::destroy_qp(QpLink& ql) noexcept {
  std::lock_guard<std::mutex> lk(mu_);
  if (ql.qp) {
    HblApi& api = hbl_api();
    if (api.destroy_qp) {
      (void)api.destroy_qp(static_cast<struct ibv_qp*>(ql.qp));
    }
    ql.qp = nullptr;
  }
  ql.swq = nullptr;
  ql.rwq = nullptr;
  ql.local_qpn = 0;
  ql.sq_pi = 0;
}

HblTransport& get_process_hbl_transport(int core_fd, uint32_t local_module_id,
                                        uint32_t allowed_card_mask,
                                        bool allow_all_modules) {
  // Double Hardware Mask Guard: validate before touching any cached transport.
  validate_allowed_card_mask(allowed_card_mask, allow_all_modules);
  if (local_module_id >= 8u) {
    throw std::invalid_argument(
        "g2m Comm: local_module_id " + std::to_string(local_module_id) +
        " is outside the 8-module HLS2 scale-up domain [0..7]");
  }
  if ((allowed_card_mask & (1u << local_module_id)) == 0u) {
    throw std::invalid_argument(
        "g2m Comm: local_module_id " + std::to_string(local_module_id) +
        " is not permitted by allowed_card_mask " +
        comm_mask_detail::hex32(allowed_card_mask));
  }

  std::lock_guard<std::mutex> lk(process_transport_mu());
  auto& transports = process_transports();
  auto it = transports.find(core_fd);
  if (it != transports.end() && it->second.transport && it->second.transport->is_open()) {
    HblTransport& existing = *it->second.transport;
    if (existing.local_module_id() != local_module_id ||
        existing.allowed_card_mask() != allowed_card_mask) {
      throw std::invalid_argument(
          "g2m Comm: process HblTransport for core_fd " + std::to_string(core_fd) +
          " is already open with local_module_id=" +
          std::to_string(existing.local_module_id()) + " and allowed_card_mask=" +
          comm_mask_detail::hex32(existing.allowed_card_mask()) +
          " which is incompatible with the requested local_module_id=" +
          std::to_string(local_module_id) + " and allowed_card_mask=" +
          comm_mask_detail::hex32(allowed_card_mask));
    }
    return existing;
  }

  if (it != transports.end() && it->second.transport) {
    // Present but closed: reopen the same instance so existing references stay valid.
    HblTransport& t = *it->second.transport;
    t.open(HblTransport::resolve_ib_dev_name(core_fd), core_fd, local_module_id,
           allowed_card_mask, allow_all_modules);
    return t;
  }

  ProcessTransportSlot slot;
  slot.transport = std::make_unique<HblTransport>();
  slot.transport->open(HblTransport::resolve_ib_dev_name(core_fd), core_fd, local_module_id,
                       allowed_card_mask, allow_all_modules);
  HblTransport& ref = *slot.transport;
  transports.emplace(core_fd, std::move(slot));
  return ref;
}

HblTransport& acquire_process_hbl_transport(int core_fd, uint32_t local_module_id,
                                            uint32_t allowed_card_mask,
                                            bool allow_all_modules) {
  validate_allowed_card_mask(allowed_card_mask, allow_all_modules);
  if (local_module_id >= 8u) {
    throw std::invalid_argument(
        "g2m Comm: local_module_id " + std::to_string(local_module_id) +
        " is outside the 8-module HLS2 scale-up domain [0..7]");
  }
  if ((allowed_card_mask & (1u << local_module_id)) == 0u) {
    throw std::invalid_argument(
        "g2m Comm: local_module_id " + std::to_string(local_module_id) +
        " is not permitted by allowed_card_mask " +
        comm_mask_detail::hex32(allowed_card_mask));
  }

  std::lock_guard<std::mutex> lk(process_transport_mu());
  auto& transports = process_transports();
  auto it = transports.find(core_fd);
  if (it != transports.end() && it->second.transport && it->second.transport->is_open()) {
    HblTransport& existing = *it->second.transport;
    if (existing.local_module_id() != local_module_id ||
        (allowed_card_mask & ~existing.allowed_card_mask()) != 0u) {
      throw std::invalid_argument(
          "g2m Comm: process HblTransport for core_fd " + std::to_string(core_fd) +
          " is already open with local_module_id=" +
          std::to_string(existing.local_module_id()) + " and allowed_card_mask=" +
          comm_mask_detail::hex32(existing.allowed_card_mask()) +
          " which does not cover requested local_module_id=" +
          std::to_string(local_module_id) + " and allowed_card_mask=" +
          comm_mask_detail::hex32(allowed_card_mask));
    }
    ++it->second.active_comms;
    return existing;
  }

  if (it != transports.end() && it->second.transport) {
    HblTransport& t = *it->second.transport;
    t.open(HblTransport::resolve_ib_dev_name(core_fd), core_fd, local_module_id,
           allowed_card_mask, allow_all_modules);
    ++it->second.active_comms;
    return t;
  }

  ProcessTransportSlot slot;
  slot.transport = std::make_unique<HblTransport>();
  slot.transport->open(HblTransport::resolve_ib_dev_name(core_fd), core_fd, local_module_id,
                       allowed_card_mask, allow_all_modules);
  slot.active_comms = 1u;
  HblTransport& ref = *slot.transport;
  transports.emplace(core_fd, std::move(slot));
  return ref;
}

void release_process_hbl_transport(int core_fd, bool quarantined) noexcept {
  std::lock_guard<std::mutex> lk(process_transport_mu());
  auto& transports = process_transports();
  auto it = transports.find(core_fd);
  if (it == transports.end()) return;
  if (it->second.active_comms > 0u) --it->second.active_comms;
  if (quarantined) ++it->second.quarantined_comms;
  if (it->second.active_comms == 0u && it->second.quarantined_comms == 0u) {
    if (it->second.transport) it->second.transport->close();
    transports.erase(it);
  }
}

}  // namespace g2m::comm_detail
