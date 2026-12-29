#include "g2m/ep_comm.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace g2m {

static_assert(sizeof(OpaqueHcclUid) == sizeof(hcclUniqueId),
              "OpaqueHcclUid size must match hcclUniqueId");
static_assert(std::is_trivially_copyable_v<hcclUniqueId>,
              "hcclUniqueId must be trivially copyable for OpaqueHcclUid memcpy conversion");

namespace {
void hccl_check(hcclResult_t rc, const char* op) {
    if (rc == hcclSuccess) return;
    const char* err = hcclGetErrorString(rc);
    const char* detail = hcclGetLastErrorMessage();
    std::string msg = std::string("HCCL ") + op + " failed: " + (err ? err : "unknown") +
                      " (rc=" + std::to_string(int(rc)) + ")";
    if (detail && *detail) msg += std::string(" [") + detail + "]";
    throw std::runtime_error(msg);
}
}  // namespace

// Stock SynapseAI libhcl.so (HCCL) backend with optional Tier-2 SM2<->SM3 LongSO chaining.
class HclCommBackend final : public CommBackend {
public:
    HclCommBackend(const Device& dev, ShmCoord& coord, int rank, int world_size,
                   int requested_tier, int group_id)
        : rank_(rank), world_size_(world_size), tier_(requested_tier), stream_(dev) {
        if (tier_ < 1) tier_ = 1;
        if (tier_ > 2) tier_ = 2;

        if (world_size_ > 1) {
            hcclUniqueId uid{};
            OpaqueHcclUid opaque_uid{};
            if (rank_ == 0) {
                hccl_check(hcclGetUniqueId(&uid), "hcclGetUniqueId");
                std::memcpy(&opaque_uid, &uid, sizeof(opaque_uid));
            }
            if (group_id >= 0) {
                coord.broadcast_hccl_uid_group(group_id, rank_, opaque_uid);
            } else {
                coord.broadcast_hccl_uid(rank_, opaque_uid);
            }
            if (rank_ != 0) {
                std::memcpy(&uid, &opaque_uid, sizeof(uid));
            }
            hccl_check(hcclCommInitRank(&comm_, world_size_, uid, rank_), "hcclCommInitRank");

            // Warmup collective on stream_ so Synapse materializes the underlying HCL stream handle
            // and pre-initializes all scale-up QPs before timing or LongSO chaining.
            DeviceBuffer warm(dev, 4096);
            stream_.zero(warm, 0, warm.size());
            stream_.synchronize();
            hccl_check(hcclAllReduce(reinterpret_cast<const void*>(warm.address()),
                                     reinterpret_cast<void*>(warm.address()),
                                     16, hcclBfloat16, hcclSum, comm_, stream_.handle()),
                       "warmup hcclAllReduce");
            stream_.synchronize();
        }

        // Resolve direct HCL LongSO symbols already loaded by libSynapse.so / libhcl.so (zero LD_PRELOAD).
        fn_get_hcl_stream_ = reinterpret_cast<FnGetHclStream>(
            dlsym(RTLD_DEFAULT, "_Z27synStreamGetHclStreamHandleP20InternalStreamHandle"));
        fn_stream_wait_event_ = reinterpret_cast<FnStreamWaitEvent>(
            dlsym(RTLD_DEFAULT, "_ZN3hcl16HclPublicStreams15streamWaitEventEPNS_23InternalHclStreamHandleENS_8syncInfoE"));
        fn_event_record_ = reinterpret_cast<FnEventRecord>(
            dlsym(RTLD_DEFAULT, "_ZN3hcl16HclPublicStreams11eventRecordEPNS_23InternalHclStreamHandleEbmj"));

        if (fn_get_hcl_stream_ && fn_stream_wait_event_ && fn_event_record_ && world_size_ > 1) {
            hcl_stream_ = fn_get_hcl_stream_(stream_.handle());
            if (hcl_stream_ != nullptr) {
                // Sanity-probe eventRecord once (must return an 8-aligned SM3 LongSO index in quarter 0).
                const HclSyncInfo probe = fn_event_record_(nullptr, hcl_stream_, false, 0, 0);
                if ((probe.long_so_index % 8) == 0 && probe.long_so_index >= 1408 && probe.long_so_index < 2048) {
                    hw_chain_supported_ = true;
                } else if (rank_ == 0) {
                    std::fprintf(stderr,
                                 "[g2m] warning: unexpected HCL probe long_so_index=%llu target=%llu; Tier-2 disabled\n",
                                 (unsigned long long)probe.long_so_index, (unsigned long long)probe.target_value);
                }
            }
        }

        if (tier_ == 2 && !hw_chain_supported_ && world_size_ > 1) {
            if (rank_ == 0) {
                std::fprintf(stderr, "[g2m] warning: Tier-2 HCL LongSO hook unavailable, falling back to Tier-1\n");
            }
            tier_ = 1;
        }
    }

    ~HclCommBackend() override {
        if (comm_) {
            (void)synStreamSynchronize(stream_.handle());
            (void)hcclCommFinalize(comm_);
            (void)hcclCommDestroy(comm_);
            comm_ = nullptr;
        }
    }

    CommBackendKind kind() const noexcept override { return CommBackendKind::Hcl; }
    int rank() const noexcept override { return rank_; }
    int world_size() const noexcept override { return world_size_; }
    int tier() const noexcept override { return tier_; }
    bool hw_chain_supported() const noexcept override { return hw_chain_supported_; }

    void all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count, hcclDataType_t dtype) const override {
        if (world_size_ <= 1) return;
        hccl_check(hcclAllGather(reinterpret_cast<const void*>(send_addr),
                                 reinterpret_cast<void*>(recv_addr),
                                 send_count, dtype, comm_, stream_.handle()),
                   "hcclAllGather");
    }

    void reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                        hcclDataType_t dtype, hcclRedOp_t op) const override {
        if (world_size_ <= 1) return;
        hccl_check(hcclReduceScatter(reinterpret_cast<const void*>(send_addr),
                                     reinterpret_cast<void*>(recv_addr),
                                     recv_count, dtype, op, comm_, stream_.handle()),
                   "hcclReduceScatter");
    }

    void broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count,
                   hcclDataType_t dtype, int root) const override {
        if (world_size_ <= 1) return;
        hccl_check(hcclBroadcast(reinterpret_cast<const void*>(send_addr),
                                 reinterpret_cast<void*>(recv_addr),
                                 count, dtype, root, comm_, stream_.handle()),
                   "hcclBroadcast");
    }

    void reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                hcclDataType_t dtype, int root, hcclRedOp_t op) const override {
        if (world_size_ <= 1) return;
        hccl_check(hcclReduce(reinterpret_cast<const void*>(send_addr),
                              reinterpret_cast<void*>(recv_addr),
                              count, dtype, op, root, comm_, stream_.handle()),
                   "hcclReduce");
    }

    void all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                    hcclDataType_t dtype, hcclRedOp_t op) const override {
        if (world_size_ <= 1) return;
        hccl_check(hcclAllReduce(reinterpret_cast<const void*>(send_addr),
                                 reinterpret_cast<void*>(recv_addr),
                                 count, dtype, op, comm_, stream_.handle()),
                   "hcclAllReduce");
    }

    void send_recv_batch(const std::vector<P2pOp>& ops) const override {
        if (world_size_ <= 1 || ops.empty()) return;
        hccl_check(hcclGroupStart(), "hcclGroupStart");
        for (const auto& op : ops) {
            if (op.bytes == 0) continue;
            if ((op.bytes & 1u) != 0) throw std::invalid_argument("EpCommunicator::send_recv_batch: odd byte count");
            const size_t cnt = op.bytes / 2u;
            if (op.is_send) {
                hccl_check(hcclSend(reinterpret_cast<const void*>(op.addr), cnt, hcclBfloat16,
                                    op.peer, comm_, stream_.handle()),
                           "hcclSend");
            } else {
                hccl_check(hcclRecv(reinterpret_cast<void*>(op.addr), cnt, hcclBfloat16,
                                    op.peer, comm_, stream_.handle()),
                           "hcclRecv");
            }
        }
        hccl_check(hcclGroupEnd(), "hcclGroupEnd");
        stream_.synchronize();
    }

    void wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const override {
        if (!hw_chain_supported_) throw std::logic_error("EpCommunicator::wait_long_so: Tier-2 not available");
        HclSyncInfo info{};
        info.long_so_index = sm3_long_so_idx;
        info.target_value = target_value;
        info.cp_handle = nullptr;
        fn_stream_wait_event_(nullptr, hcl_stream_, info);
    }

    HclSyncInfo record_long_so() const override {
        if (!hw_chain_supported_) throw std::logic_error("EpCommunicator::record_long_so: Tier-2 not available");
        return fn_event_record_(nullptr, hcl_stream_, false, 0, 0);
    }

    void synchronize() const override {
        stream_.synchronize();
    }

    // Stock HCCL exposes one Synapse/HCL stream per communicator; Lane 1 is safely
    // FIFO-multiplexed onto this stream while reporting true concurrency honestly as 1.
    uint32_t max_concurrent_lanes() const noexcept override { return 1u; }

    synStreamHandle syn_stream() const noexcept override { return stream_.handle(); }

private:
    int rank_ = 0;
    int world_size_ = 1;
    int tier_ = 1;
    bool hw_chain_supported_ = false;
    Stream stream_;
    hcclComm_t comm_ = nullptr;
    void* hcl_stream_ = nullptr;

    using FnGetHclStream = void* (*)(synStreamHandle);
    using FnStreamWaitEvent = void (*)(void* fake_this, void* hcl_stream, HclSyncInfo params);
    using FnEventRecord = HclSyncInfo (*)(void* fake_this, void* hcl_stream, bool is_collect_time,
                                          uint64_t ts_handle, uint32_t ts_offset);
    FnGetHclStream fn_get_hcl_stream_ = nullptr;
    FnStreamWaitEvent fn_stream_wait_event_ = nullptr;
    FnEventRecord fn_event_record_ = nullptr;
};

EpCommunicator::EpCommunicator(const Device& dev, ShmCoord& coord, int rank, int world_size,
                               int requested_tier, int group_id, CommOptions opts)
    : coord_(&coord) {
    int tier = requested_tier;
    if (const char* env = std::getenv("G2M_COMM_TIER"); env && *env) {
        tier = std::atoi(env);
    }
    if (tier < 1) tier = 1;
    if (tier > 2) tier = 2;

    if (opts.backend == CommBackendKind::Native && world_size > 1) {
        backend_ = create_native_comm_backend(dev, coord, rank, world_size, tier, group_id, opts);
    } else {
        backend_ = std::make_unique<HclCommBackend>(dev, coord, rank, world_size, tier, group_id);
    }
}

EpCommunicator::~EpCommunicator() = default;

void EpCommunicator::all_gather(uint64_t send_addr, uint64_t recv_addr, size_t send_count, hcclDataType_t dtype) const {
    backend_->all_gather(send_addr, recv_addr, send_count, dtype);
}

void EpCommunicator::reduce_scatter(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                                    hcclDataType_t dtype, hcclRedOp_t op) const {
    backend_->reduce_scatter(send_addr, recv_addr, recv_count, dtype, op);
}

void EpCommunicator::broadcast(uint64_t send_addr, uint64_t recv_addr, size_t count,
                               hcclDataType_t dtype, int root) const {
    backend_->broadcast(send_addr, recv_addr, count, dtype, root);
}

void EpCommunicator::reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                            hcclDataType_t dtype, int root, hcclRedOp_t op) const {
    backend_->reduce(send_addr, recv_addr, count, dtype, root, op);
}

void EpCommunicator::all_reduce(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                hcclDataType_t dtype, hcclRedOp_t op) const {
    backend_->all_reduce(send_addr, recv_addr, count, dtype, op);
}

void EpCommunicator::send_recv_batch(const std::vector<P2pOp>& ops) const {
    backend_->send_recv_batch(ops);
}

void EpCommunicator::wait_long_so(uint32_t sm3_long_so_idx, uint64_t target_value) const {
    backend_->wait_long_so(sm3_long_so_idx, target_value);
}

HclSyncInfo EpCommunicator::record_long_so() const {
    return backend_->record_long_so();
}

CommToken CommBackend::all_gather_async(uint64_t send_addr, uint64_t recv_addr, size_t send_count,
                                        hcclDataType_t dtype, const CommStreamDesc& desc) const {
    validate_comm_lane(desc.lane, "CommBackend::all_gather_async");
    if (send_count == 0u) return CommToken{0u, 0u, desc.lane};
    if (desc.dep_target != 0u) wait_long_so(desc.dep_sm3_long_so_idx, desc.dep_target);
    all_gather(send_addr, recv_addr, send_count, dtype);
    if (hw_chain_supported()) {
        const HclSyncInfo info = record_long_so();
        return CommToken{static_cast<uint32_t>(info.long_so_index), info.target_value, desc.lane};
    }
    synchronize();
    return CommToken{0u, 0u, desc.lane};
}

CommToken CommBackend::reduce_scatter_async(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                                            hcclDataType_t dtype, hcclRedOp_t op,
                                            const CommStreamDesc& desc) const {
    validate_comm_lane(desc.lane, "CommBackend::reduce_scatter_async");
    if (recv_count == 0u) return CommToken{0u, 0u, desc.lane};
    if (desc.dep_target != 0u) wait_long_so(desc.dep_sm3_long_so_idx, desc.dep_target);
    reduce_scatter(send_addr, recv_addr, recv_count, dtype, op);
    if (hw_chain_supported()) {
        const HclSyncInfo info = record_long_so();
        return CommToken{static_cast<uint32_t>(info.long_so_index), info.target_value, desc.lane};
    }
    synchronize();
    return CommToken{0u, 0u, desc.lane};
}

CommToken CommBackend::all_reduce_async(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                        hcclDataType_t dtype, hcclRedOp_t op,
                                        const CommStreamDesc& desc) const {
    validate_comm_lane(desc.lane, "CommBackend::all_reduce_async");
    if (count == 0u) return CommToken{0u, 0u, desc.lane};
    if (desc.dep_target != 0u) wait_long_so(desc.dep_sm3_long_so_idx, desc.dep_target);
    all_reduce(send_addr, recv_addr, count, dtype, op);
    if (hw_chain_supported()) {
        const HclSyncInfo info = record_long_so();
        return CommToken{static_cast<uint32_t>(info.long_so_index), info.target_value, desc.lane};
    }
    synchronize();
    return CommToken{0u, 0u, desc.lane};
}

void EpCommunicator::synchronize() const {
    backend_->synchronize();
}

uint32_t EpCommunicator::max_concurrent_lanes() const noexcept {
    return backend_->max_concurrent_lanes();
}

CommToken EpCommunicator::all_gather_async(uint64_t send_addr, uint64_t recv_addr, size_t send_count,
                                           hcclDataType_t dtype, const CommStreamDesc& desc) const {
    return backend_->all_gather_async(send_addr, recv_addr, send_count, dtype, desc);
}

CommToken EpCommunicator::reduce_scatter_async(uint64_t send_addr, uint64_t recv_addr, size_t recv_count,
                                               hcclDataType_t dtype, hcclRedOp_t op,
                                               const CommStreamDesc& desc) const {
    return backend_->reduce_scatter_async(send_addr, recv_addr, recv_count, dtype, op, desc);
}

CommToken EpCommunicator::all_reduce_async(uint64_t send_addr, uint64_t recv_addr, size_t count,
                                           hcclDataType_t dtype, hcclRedOp_t op,
                                           const CommStreamDesc& desc) const {
    return backend_->all_reduce_async(send_addr, recv_addr, count, dtype, op, desc);
}

bool EpCommunicator::poll_token(const CommToken& tok) const noexcept {
    return backend_->poll_token(tok);
}

void EpCommunicator::wait_token_host(const CommToken& tok, uint64_t timeout_us) const {
    backend_->wait_token_host(tok, timeout_us);
}

}  // namespace g2m
