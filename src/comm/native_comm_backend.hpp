// SPDX-License-Identifier: Apache-2.0
// Bare-metal Gaudi2 collective backend (CommBackend::Native).
//
// Zero libhcl.so dependency: every collective is encoded as hardware WQEs into
// per-peer HLS2 scale-up QPs (libibverbshl / libhbl via dlopen) and driven by a
// private SCAL scaleout_send ARC command stream that arms GP SOB monitors and
// SM3 Long SO monitors. Out-of-place local self-copies run on a private
// pdma_device2device ARC stream so they overlap the RDMA push.
//
// All hardware state (SCAL handles, CCB rings, QP links, GP SOB / monitor /
// SM3 Long SO partitions, cached DirectPlan for the 1-RTT Direct-Inbox BF16
// all-reduce) is hidden behind a PIMPL so this header stays free of SCAL and
// RDMA headers.
#pragma once

#include "g2m/ep_comm.hpp"
#include "g2m/runtime.hpp"
#include "g2m/shm_coord.hpp"

#include <memory>

namespace g2m {

// Native direct-RDMA collective backend for same-node 2..8 card HLS2 scale-up.
// `register_buffer` / `unregister_buffer` are collective operations: they
// exchange peer device VAs through ShmCoord::oob_allgather, so every rank must
// call them in lockstep.
class GaudiRtCommBackend final : public CommBackend {
 public:
  GaudiRtCommBackend(const Device& dev, ShmCoord& coord, int rank, int world_size,
                     int requested_tier, int group_id, const CommOptions& opts);
  ~GaudiRtCommBackend() override;

  GaudiRtCommBackend(const GaudiRtCommBackend&) = delete;
  GaudiRtCommBackend& operator=(const GaudiRtCommBackend&) = delete;

  CommBackendKind kind() const noexcept override;
  int rank() const noexcept override;
  int world_size() const noexcept override;
  int tier() const noexcept override;
  bool hw_chain_supported() const noexcept override;

  void all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count,
                  hcclDataType_t dtype) const override;
  void reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                      hcclDataType_t dtype, hcclRedOp_t op) const override;
  void broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype,
                 int root) const override;
  void reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype,
              int root, hcclRedOp_t op) const override;
  void all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype,
                  hcclRedOp_t op) const override;
  void send_recv_batch(const std::vector<P2pOp>& ops) const override;
  void wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const override;
  HclSyncInfo record_long_so() const override;
  void synchronize() const override;
  uint32_t max_concurrent_lanes() const noexcept override;
  CommToken all_gather_async(uint64_t send_addr, uint64_t recv_addr, size_t send_count,
                             hcclDataType_t dtype, const CommStreamDesc& desc) const override;
  CommToken reduce_scatter_async(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                                 hcclDataType_t dtype, hcclRedOp_t op,
                                 const CommStreamDesc& desc) const override;
  CommToken all_reduce_async(uint64_t send_addr, uint64_t recv_addr, size_t count,
                             hcclDataType_t dtype, hcclRedOp_t op,
                             const CommStreamDesc& desc) const override;
  bool poll_token(const CommToken& tok) const noexcept override;
  void wait_token_host(const CommToken& tok, uint64_t timeout_us = 10'000'000ULL) const override;
  void register_buffer(uint64_t dev_addr, size_t bytes) override;
  void unregister_buffer(uint64_t dev_addr) override;
  void attach_direct_runtime(DirectRuntime* rt) override;
  CommStats comm_stats() const noexcept override;
  bool try_all_reduce_inbox_bf16(DirectRuntime& rt, uint64_t send_addr, uint64_t recv_addr,
                                 size_t count, uint64_t wait_sm3_target,
                                 bool async_chain = true,
                                 uint64_t* out_tpc_done_seq = nullptr) const override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace g2m
