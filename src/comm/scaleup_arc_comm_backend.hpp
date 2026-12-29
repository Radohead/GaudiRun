// SPDX-License-Identifier: Apache-2.0
// Bare-metal Gaudi2 collective backend over eng_nic_scale_up Hardware RDV
// (CommBackendKind::Native, NativeTransportKind::ScaleUpArc).
//
// Zero libhcl.so dependency and zero CPU WQE construction on the hot path:
//   * Uses HBLDV_MEM_DEVICE kernel-carveout WQs (0.000 MiB user global_hbm delta)
//     and uniform slot-aligned (RECV_RDV, SEND_RDV) QP pairs across all HLS2
//     scale-up ports.
//   * Every collective is emitted directly to private per-communicator SCAL
//     `scaleup_send{4+idx}` and `scaleup_receive{4+idx}` ARC streams driving all
//     21 scale-up NIC engine ARCs (`eng_nic_scale_up`) in hardware RDV mode.
//   * Reductions preserve 5x 0-ULP FP32 canonical ascending 0..W-1 determinism
//     via 3-engine `network_edma_0` SIBO_OPS_V3 (eligible FP32) and 24-TPC
//     `mme_attention1` kernels (BF16 + large/unaligned FP32), with lazy
//     LIN_OPS_V3 fallback when no DirectRuntime is attached.
#pragma once

#include "g2m/ep_comm.hpp"
#include "g2m/runtime.hpp"
#include "g2m/shm_coord.hpp"

#include <memory>
#include <mutex>

namespace g2m {

class ScaleUpArcCommBackend final : public CommBackend {
 public:
  ScaleUpArcCommBackend(const Device& dev, ShmCoord& coord, int rank, int world_size,
                        int requested_tier, int group_id, const CommOptions& opts);
  ~ScaleUpArcCommBackend() override;

  ScaleUpArcCommBackend(const ScaleUpArcCommBackend&) = delete;
  ScaleUpArcCommBackend& operator=(const ScaleUpArcCommBackend&) = delete;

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
  Impl& select_lane_impl(uint8_t lane) const;
  bool ensure_lane1_initialized() const;

  CommOptions opts_{};
  std::shared_ptr<std::mutex> rt_mu_;
  std::unique_ptr<Impl> impl_;
  mutable std::mutex lane1_mu_;
  mutable std::unique_ptr<Impl> lane1_;
  mutable bool lane1_init_attempted_ = false;
  DirectRuntime* attached_rt_ = nullptr;
};

}  // namespace g2m
