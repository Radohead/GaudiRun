// SPDX-License-Identifier: Apache-2.0
// Private bare-metal Gaudi2 RDMA transport using runtime dlopen of libibverbshl.so.1
// and libhbl.so.1 (ZERO DT_NEEDED, ZERO public header exposure).
#pragma once

#include <cstdint>
#include <mutex>
#include <string>

// The include root may expose `src/` (canonical `comm/...` form) or only the
// translation unit's own directory on the quote search path.
#if defined(__has_include)
#if __has_include("comm/comm_protocol.hpp")
#include "comm/comm_protocol.hpp"
#else
#include "comm_protocol.hpp"
#endif
#else
#include "comm/comm_protocol.hpp"
#endif

namespace g2m::comm_detail {

struct QpLink {
  void* qp = nullptr;
  volatile Gaudi2SqWqe* swq = nullptr;
  volatile Gaudi2RqWqe* rwq = nullptr;
  uint32_t hw_port = 0;    // 0-based physical Gaudi2 NIC port [0..23]
  uint32_t ib_port = 0;    // 1-based dense IB port mapped from hw_port via hw_ports_mask
  uint32_t local_qpn = 0;
  uint32_t wq_size = 0;
  uint32_t wq_mask = 0;
  uint32_t sq_pi = 0;
  uint64_t db_lbu = 0;
};

struct UsrFifoHandle {
  void* uf = nullptr;
  uint32_t hw_port = 0;
  uint64_t db_lbu = 0;
  bool owned = false;
};

// Device-shared thread-safe bare-metal Gaudi2 RDMA transport.
// Lazily owned by the runtime so arbitrary overlapping Comm instances on the
// same card share ONE ibv_context/ibv_pd/per-port CQ+USR_FIFO while each Comm
// creates independent QPs on the physical ports connecting its peers.
// Control-plane calls lock mu_; hot-path WQE/doorbell ops touch only QpLink (lock-free).
// Every open() carries a Double Hardware Mask Guard (allowed_card_mask) that is
// re-validated on each QP creation before any DV port setup.
class HblTransport {
 public:
  HblTransport() = default;
  ~HblTransport() { close(); }

  HblTransport(const HblTransport&) = delete;
  HblTransport& operator=(const HblTransport&) = delete;

  // Resolves the Gaudi2 InfiniBand device name (e.g. "hbl_0") from an open hlthunk fd.
  static std::string resolve_ib_dev_name(int hlthunk_fd);

  // Double Hardware Mask Guard: validates allowed_card_mask and local_module_id
  // BEFORE any dlopen / hbldv_open_device. Throws std::invalid_argument on violation.
  void open(const std::string& ib_dev_name, int core_fd, uint32_t local_module_id,
            uint32_t allowed_card_mask, bool allow_all_modules = false);
  void close() noexcept;

  bool is_open() const noexcept;
  uint32_t local_module_id() const noexcept;
  uint32_t allowed_card_mask() const noexcept;

  uint32_t hw_to_ib_port(uint32_t hw_port) const;
  // Returns 24-bit bitmask of IBV_PORT_ACTIVE scale-up ports (falls back to hw_ports_mask_).
  uint32_t query_active_hw_ports_mask() const;

  // Per-Comm dedicated doorbell usr_fifo allocation (gracefully falls back to shared
  // port_db_lbu_[hw_port] with owned=false if disabled or kernel returns null/ENOSPC/EBUSY).
  UsrFifoHandle alloc_port_usr_fifo(uint32_t hw_port, bool prefer_dedicated,
                                    uint32_t wq_size = 2048u);
  void release_port_usr_fifo(UsrFifoHandle& handle) noexcept;

  void create_init_qp(QpLink& out_qp, uint32_t hw_port, uint32_t wq_size = 512u,
                      uint64_t override_db_lbu = 0u);
  void connect_qp_scaleup(QpLink& ql, uint32_t remote_qpn);
  void destroy_qp(QpLink& ql) noexcept;

 private:
  // Caller must hold mu_.
  void close_locked() noexcept;
  uint32_t hw_to_ib_port_locked(uint32_t hw_port) const;
  void ensure_port_ready_locked(uint32_t hw_port, uint32_t wq_size);

  mutable std::mutex mu_;
  std::string ib_dev_name_;
  void* ctx_ = nullptr;
  void* pd_ = nullptr;
  uint64_t hw_ports_mask_ = 0;
  uint32_t hw_to_ib_port_[24]{};
  void* port_cq_[24]{};
  void* port_uf_[24]{};
  uint64_t port_db_lbu_[24]{};
  uint32_t port_wq_size_[24]{};
  uint64_t configured_hw_ports_mask_ = 0;
  uint32_t local_module_id_ = 0;
  uint32_t allowed_card_mask_ = 0;
};

// Process-wide, mutex-protected HblTransport cache keyed by hlthunk core_fd so that
// overlapping Comm instances on the same device share one RDMA context. Reuses an
// already open transport only when its Double Hardware Mask Guard state matches
// exactly; otherwise throws std::invalid_argument instead of silently widening access.
HblTransport& get_process_hbl_transport(int core_fd, uint32_t local_module_id,
                                        uint32_t allowed_card_mask,
                                        bool allow_all_modules = false);

// Refcounted process-wide transport acquisition with subset mask reuse: reuses an
// already open transport when local_module_id matches and
// (allowed_card_mask & ~existing.allowed_card_mask()) == 0u; throws
// std::invalid_argument on widening or module mismatch.
HblTransport& acquire_process_hbl_transport(int core_fd, uint32_t local_module_id,
                                            uint32_t allowed_card_mask,
                                            bool allow_all_modules = false);

// Decrements active_comms (and increments quarantined_comms if quarantined). When
// active_comms == 0 && quarantined_comms == 0, closes and erases the transport so
// RDMA resources are torn down strictly before synDeviceRelease().
void release_process_hbl_transport(int core_fd, bool quarantined) noexcept;

}  // namespace g2m::comm_detail
