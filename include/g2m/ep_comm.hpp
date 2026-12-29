// Multi-card EP/DP collective communicator over stock SynapseAI 1.24.1 libhcl.so (HCCL)
// supporting Tier-1 (low-latency spin sync with enable_isr:false) and Tier-2 (hardware SM2 <-> SM3 LongSO chaining).
#pragma once

#include "g2m/runtime.hpp"
#include "g2m/shm_coord.hpp"
#include "g2m/sync_audit.hpp"

#include <hccl.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace g2m {

// Exact ABI match to hcl::syncInfo in libhcl.so (verified against SynapseAI 1.24.1).
struct HclSyncInfo {
    uint64_t long_so_index = 0;
    uint64_t target_value = 0;
    void* cp_handle = nullptr;
};
static_assert(sizeof(HclSyncInfo) == 24, "HclSyncInfo must match 24-byte hcl::syncInfo ABI");

class DirectRuntime;

enum class CommBackendKind : uint8_t { Hcl = 0, Native = 1 };
enum class NativeTransportKind : uint8_t { ScaleUpArc = 0, HostWqe = 1 };
inline constexpr uint32_t kDefaultAllowedCardMask = 0x0Fu;

// Explicit-native token set shared with the Gate #1 `--comm-backend` auto/explicit SSOT in
// include/g2m/serving_frontend.hpp (kept separate because this runtime header requires SynapseAI
// `<hccl.h>`/`<synapse_api.h>` and pure-CPU L0 targets must not include it).
inline bool is_explicit_native_comm_backend(std::string_view comm_backend) noexcept {
    return comm_backend == "native" || comm_backend == "native-arc" ||
           comm_backend == "native-host";
}

inline NativeTransportKind resolve_native_transport_kind(std::string_view comm_backend) noexcept {
    if (comm_backend == "native-host") return NativeTransportKind::HostWqe;
    return NativeTransportKind::ScaleUpArc;
}

struct CommOptions {
    CommBackendKind backend = CommBackendKind::Hcl;
    NativeTransportKind native_transport = NativeTransportKind::ScaleUpArc;
    uint32_t allowed_card_mask = kDefaultAllowedCardMask;
    bool allow_all_modules = false;
    uint64_t disabled_hw_ports_mask = 0ULL;
    bool disable_per_comm_usr_fifo = false;
    bool disable_lbw_burst_db = false;
    bool disable_db_coalesce = false;
    bool disable_rmw_stagger = false;
    bool disable_slice_pipeline = false;
    bool disable_edma_self_copy = false;
    bool enable_fp32_hw_rmw = true;
};

inline constexpr uint32_t kMaxCommLanes = kMaxHclBridgeLanes;

inline void validate_comm_lane(uint8_t lane, const char* site = "Comm") {
    validate_hcl_bridge_lane(static_cast<uint32_t>(lane), site);
}

struct CommToken {
    uint32_t sm3_long_so_idx = 0;   // Producer Comm stream's SM3 60-bit LongSO index
    uint64_t target_value = 0;      // Monotonic completion target for DirectRuntime::submit_*_after_hcl
    uint8_t  lane = 0;              // 0 = Batch A (default), 1 = Batch B (TBO second micro-batch)
    bool valid() const noexcept { return target_value != 0; }
};

struct CommStreamDesc {
    uint8_t  lane = 0;                  // Selects disjoint lane when >0
    uint32_t dep_sm3_long_so_idx = 0;   // Optional compute->comm SM3 LongSO wait (0 = none)
    uint64_t dep_target = 0;            // Target value on dep_sm3_long_so_idx
    bool allow_rtr_elision = true;      // Enables dual-buffer ping-pong Zero-RTR
    bool enable_slice_pipeline = true;  // Enables K=2/4 RS||AG overlap for >=4 MiB AR
};

// Paired fast/slow-path collective telemetry counters (zero hot-path overhead).
struct CommStats {
    uint64_t ag_inbox_fast_calls = 0;        // <=128 KiB 1-RTT Direct-Inbox AG
    uint64_t ag_direct_rtr_elided = 0;       // >128 KiB AG with ping-pong Epoch RTR elision
    uint64_t ag_direct_rtr_calls = 0;        // >128 KiB AG with Phase-0 RTR
    uint64_t ar_inbox_tpc_fast_calls = 0;    // <=128 KiB Tier-2 async Direct-Inbox + TPC VPU AR
    uint64_t ar_inbox_edma_fast_calls = 0;   // <=128 KiB 1-RTT Direct-Inbox + legacy EDMA AR
    uint64_t ar_sibo_fp32_calls = 0;         // 1-cmd 3-EDMA SIBO_OPS_V3 canonical FP32 AR
    uint64_t ar_tpc_pipelined_calls = 0;     // >128 KiB K=4 ring-buffered pipelined TPC VPU AR
    uint64_t ar_edma_pipelined_calls = 0;    // >128 KiB legacy pipelined EDMA AR fallback
    uint64_t ar_edma_single_slice_calls = 0; // legacy single-slice EDMA AR fallback
    uint64_t rs_inbox_tpc_fast_calls = 0;    // <=128 KiB Tier-2 async Direct-Inbox + TPC VPU RS
    uint64_t rs_inbox_edma_fast_calls = 0;   // <=128 KiB 1-RTT Direct-Inbox + legacy EDMA RS
    uint64_t rs_sibo_fp32_calls = 0;         // 1-cmd 3-EDMA SIBO_OPS_V3 canonical FP32 RS
    uint64_t rs_tpc_pipelined_calls = 0;     // >128 KiB K=4 ring-buffered pipelined TPC VPU RS
    uint64_t rs_edma_pipelined_calls = 0;    // >128 KiB legacy pipelined EDMA RS fallback
    uint64_t rs_edma_single_slice_calls = 0; // legacy single-slice EDMA RS fallback
    uint64_t va_reg_cache_hits = 0;          // RegisteredBufferTable fast hits
    uint64_t va_oob_fallback_calls = 0;      // Slow-path OOB/SHM VA exchange fallbacks
    uint64_t host_credit_stalls = 0;         // Slow-path synchronous host waits inside comm fast path
    uint64_t pdma_inbox_flushes = 0;         // Async inbox tail flushes

    CommStats& operator+=(const CommStats& o) noexcept {
        ag_inbox_fast_calls += o.ag_inbox_fast_calls;
        ag_direct_rtr_elided += o.ag_direct_rtr_elided;
        ag_direct_rtr_calls += o.ag_direct_rtr_calls;
        ar_inbox_tpc_fast_calls += o.ar_inbox_tpc_fast_calls;
        ar_inbox_edma_fast_calls += o.ar_inbox_edma_fast_calls;
        ar_sibo_fp32_calls += o.ar_sibo_fp32_calls;
        ar_tpc_pipelined_calls += o.ar_tpc_pipelined_calls;
        ar_edma_pipelined_calls += o.ar_edma_pipelined_calls;
        ar_edma_single_slice_calls += o.ar_edma_single_slice_calls;
        rs_inbox_tpc_fast_calls += o.rs_inbox_tpc_fast_calls;
        rs_inbox_edma_fast_calls += o.rs_inbox_edma_fast_calls;
        rs_sibo_fp32_calls += o.rs_sibo_fp32_calls;
        rs_tpc_pipelined_calls += o.rs_tpc_pipelined_calls;
        rs_edma_pipelined_calls += o.rs_edma_pipelined_calls;
        rs_edma_single_slice_calls += o.rs_edma_single_slice_calls;
        va_reg_cache_hits += o.va_reg_cache_hits;
        va_oob_fallback_calls += o.va_oob_fallback_calls;
        host_credit_stalls += o.host_credit_stalls;
        pdma_inbox_flushes += o.pdma_inbox_flushes;
        return *this;
    }

    uint64_t total_fast_calls() const noexcept {
        return ag_inbox_fast_calls + ag_direct_rtr_elided + ar_inbox_tpc_fast_calls +
               ar_inbox_edma_fast_calls + ar_sibo_fp32_calls + ar_tpc_pipelined_calls +
               ar_edma_pipelined_calls + rs_inbox_tpc_fast_calls + rs_inbox_edma_fast_calls +
               rs_sibo_fp32_calls + rs_tpc_pipelined_calls + rs_edma_pipelined_calls;
    }
};

inline CommOptions make_comm_options(
    CommBackendKind kind, const std::vector<int>& modules,
    NativeTransportKind transport = NativeTransportKind::ScaleUpArc) noexcept {
    CommOptions o{};
    o.backend = kind;
    o.native_transport = transport;
    uint32_t mask = 0u;
    for (int m : modules) {
        if (m >= 0 && m < 32) mask |= (1u << uint32_t(m));
    }
    if (mask != 0u) {
        o.allowed_card_mask = mask;
        o.allow_all_modules = ((mask & ~kDefaultAllowedCardMask) != 0u);
    }
    return o;
}

// Abstract collective transport behind EpCommunicator (HCL/HCCL or direct native RDMA).
class CommBackend {
public:
    struct P2pOp {
        bool is_send = false;
        int peer = 0;
        uint64_t addr = 0;
        size_t bytes = 0;
    };
    virtual ~CommBackend() = default;
    virtual CommBackendKind kind() const noexcept = 0;
    virtual int rank() const noexcept = 0;
    virtual int world_size() const noexcept = 0;
    virtual int tier() const noexcept = 0;
    virtual bool hw_chain_supported() const noexcept = 0;
    virtual void all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count, hcclDataType_t dtype) const = 0;
    virtual void reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count, hcclDataType_t dtype, hcclRedOp_t op) const = 0;
    virtual void broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, int root) const = 0;
    virtual void reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, int root, hcclRedOp_t op) const = 0;
    virtual void all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, hcclRedOp_t op) const = 0;
    virtual void send_recv_batch(const std::vector<P2pOp>& ops) const = 0;
    virtual void wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const = 0;
    virtual HclSyncInfo record_long_so() const = 0;
    virtual void synchronize() const = 0;
    virtual uint32_t max_concurrent_lanes() const noexcept { return 1u; }
    virtual CommToken all_gather_async(uint64_t send_addr, uint64_t recv_addr, size_t send_count,
                                       hcclDataType_t dtype, const CommStreamDesc& desc) const;
    virtual CommToken reduce_scatter_async(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                                           hcclDataType_t dtype, hcclRedOp_t op,
                                           const CommStreamDesc& desc) const;
    virtual CommToken all_reduce_async(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                       hcclDataType_t dtype, hcclRedOp_t op,
                                       const CommStreamDesc& desc) const;
    virtual bool poll_token(const CommToken& tok) const noexcept {
        if (tok.lane >= kMaxCommLanes) return false;
        return !tok.valid();
    }
    virtual void wait_token_host(const CommToken& tok, uint64_t timeout_us = 10'000'000ULL) const {
        (void)timeout_us;
        validate_comm_lane(tok.lane, "CommBackend::wait_token_host");
        if (tok.valid()) synchronize();
    }
    virtual void register_buffer(uint64_t dev_addr, size_t bytes) { (void)dev_addr; (void)bytes; }
    virtual void unregister_buffer(uint64_t dev_addr) { (void)dev_addr; }
    virtual void attach_direct_runtime(DirectRuntime* rt) { (void)rt; }
    virtual synStreamHandle syn_stream() const noexcept { return nullptr; }
    virtual CommStats comm_stats() const noexcept { return {}; }
    virtual bool try_all_reduce_inbox_bf16(DirectRuntime& rt, uint64_t send_addr, uint64_t recv_addr,
                                           size_t count, uint64_t wait_sm3_target,
                                           bool async_chain = true,
                                           uint64_t* out_tpc_done_seq = nullptr) const {
        (void)rt; (void)send_addr; (void)recv_addr; (void)count; (void)wait_sm3_target;
        (void)async_chain; (void)out_tpc_done_seq;
        return false;
    }
};

// Factory implemented in src/comm/native_comm_backend.cpp (dlopen-only, zero link dependencies).
std::unique_ptr<CommBackend> create_native_comm_backend(
    const Device& dev, ShmCoord& coord, int rank, int world_size,
    int requested_tier, int group_id, const CommOptions& opts);

class EpCommunicator {
public:
    using P2pOp = CommBackend::P2pOp;

    // tier: 1 = host spin sync; 2 = hardware SM2<->SM3 LongSO chaining (overridable via G2M_COMM_TIER).
    // group_id < 0: global world communicator; group_id >= 0: subgroup communicator (ranks sharing group_id).
    EpCommunicator(const Device& dev, ShmCoord& coord, int rank, int world_size,
                   int requested_tier = 2, int group_id = -1, CommOptions opts = {});
    ~EpCommunicator();
    EpCommunicator(const EpCommunicator&) = delete;
    EpCommunicator& operator=(const EpCommunicator&) = delete;

    CommBackendKind backend_kind() const noexcept { return backend_->kind(); }
    int rank() const { return backend_->rank(); }
    int world_size() const { return backend_->world_size(); }
    int tier() const { return backend_->tier(); }
    bool hw_chain_supported() const { return backend_->hw_chain_supported(); }

    // Collective operations taking 64-bit HBM device addresses.
    void all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count, hcclDataType_t dtype) const;
    void reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count, hcclDataType_t dtype,
                        hcclRedOp_t op = hcclSum) const;
    void broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, int root) const;
    void reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype, int root,
                hcclRedOp_t op = hcclSum) const;
    void all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count, hcclDataType_t dtype,
                    hcclRedOp_t op = hcclSum) const;
    void send_recv_batch(const std::vector<P2pOp>& ops) const;
    ShmCoord* coord() const { return coord_; }

    // Tier-2 hardware sync hooks into HCL's SM3 LongSO engine (zero host wait, zero LD_PRELOAD).
    void wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const;
    HclSyncInfo record_long_so() const;

    // Host synchronize collective stream (pure userspace spin when scal-g2m.json sets enable_isr:false).
    void synchronize() const;

    // TBO-ready async token & lane API (default backward-compatible delegation).
    uint32_t max_concurrent_lanes() const noexcept;
    CommToken all_gather_async(uint64_t send_addr, uint64_t recv_addr, size_t send_count,
                               hcclDataType_t dtype, const CommStreamDesc& desc = {}) const;
    CommToken reduce_scatter_async(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                                   hcclDataType_t dtype, hcclRedOp_t op = hcclSum,
                                   const CommStreamDesc& desc = {}) const;
    CommToken all_reduce_async(uint64_t send_addr, uint64_t recv_addr, size_t count,
                               hcclDataType_t dtype, hcclRedOp_t op = hcclSum,
                               const CommStreamDesc& desc = {}) const;
    bool poll_token(const CommToken& tok) const noexcept;
    void wait_token_host(const CommToken& tok, uint64_t timeout_us = 10'000'000ULL) const;

    synStreamHandle syn_stream() const { return backend_->syn_stream(); }
    CommStats comm_stats() const noexcept { return backend_->comm_stats(); }
    void register_buffer(uint64_t dev_addr, size_t bytes) { backend_->register_buffer(dev_addr, bytes); }
    void unregister_buffer(uint64_t dev_addr) { backend_->unregister_buffer(dev_addr); }
    void attach_direct_runtime(DirectRuntime* rt) { backend_->attach_direct_runtime(rt); }
    bool try_all_reduce_inbox_bf16(DirectRuntime& rt, uint64_t send_addr, uint64_t recv_addr,
                                   size_t count, uint64_t wait_sm3_target,
                                   bool async_chain = true,
                                   uint64_t* out_tpc_done_seq = nullptr) const {
        return backend_->try_all_reduce_inbox_bf16(rt, send_addr, recv_addr, count,
                                                   wait_sm3_target, async_chain, out_tpc_done_seq);
    }

private:
    ShmCoord* coord_ = nullptr;
    std::unique_ptr<CommBackend> backend_;
};

}  // namespace g2m
