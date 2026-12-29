// Lock-free POSIX /dev/shm coordinator for multi-process Gaudi2 ranks (1 process per card).
// Handles HCCL UniqueId exchange (no MPI/Gloo needed), spin-barriers, and multi-rank worker spawning.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace g2m {

inline constexpr int kMaxRanks = 8;
inline constexpr int kMaxSubgroupSlots = 32;

// Opaque HCCL UniqueId storage so shm_coord.hpp has zero SynapseAI/HCCL header dependency.
// Matches Habana hcclUniqueId layout: uint8_t internal[1024] + size_t length (1032 B on LP64).
// Verified against hcclUniqueId via static_assert + memcpy in src/ep_comm.cpp.
struct alignas(alignof(std::size_t)) OpaqueHcclUid {
    uint8_t bytes[1024 + sizeof(std::size_t)];
};
static_assert(sizeof(OpaqueHcclUid) == 1024 + sizeof(std::size_t),
              "OpaqueHcclUid must match hcclUniqueId size");

// Deterministic subgroup slot mapping to keep concurrent domains disjoint:
//   - group_id >= 8             -> group_id (8..31)
//   - group_id < 8, size == 4   -> group_id (0..7)
//   - group_id < 8, size == 2   -> 8 + group_id (8..15)
//   - group_id < 8, other sizes -> 16 + group_id (16..23)
inline int resolve_subgroup_slot(int group_id, int group_size) {
    if (group_id < 0 || group_id >= kMaxSubgroupSlots) {
        throw std::invalid_argument("resolve_subgroup_slot: group_id out of range 0..31");
    }
    if (group_size < 1 || group_size > kMaxRanks) {
        throw std::invalid_argument("resolve_subgroup_slot: group_size out of range 1..8");
    }
    if (group_id >= 8) return group_id;
    if (group_size == 4) return group_id;
    if (group_size == 2) return 8 + group_id;
    return 16 + group_id;
}

// Per-subgroup lock-free synchronization & OOB channel.
// bool_votes is double-buffered and indexed by (barrier_epoch & 1u) so back-to-back
// all_ranks_and_group() calls require only a single barrier with zero overwrite race.
struct alignas(64) SubgroupChannel {
    std::atomic<uint32_t> barrier_arrived;
    std::atomic<uint32_t> barrier_epoch;
    alignas(64) uint32_t bool_votes[2][kMaxRanks];
    alignas(64) uint8_t oob_slots[kMaxRanks][1024];
};

struct alignas(64) ShmBoard {
    uint32_t magic;
    uint32_t world_size;
    std::atomic<uint32_t> ready_count;
    std::atomic<uint32_t> error_flag;
    std::atomic<uint32_t> hccl_id_ready;
    OpaqueHcclUid hccl_uid;
    OpaqueHcclUid hccl_uids[kMaxRanks];

    alignas(64) std::atomic<uint32_t> barrier_arrived;
    alignas(64) std::atomic<uint32_t> barrier_sense;

    // Lightweight per-rank scalar scratchpad (for timing aggregation / reduction in benchmarks).
    alignas(64) double rank_metrics[kMaxRanks][8];
    alignas(64) uint64_t rank_checksums[kMaxRanks];
    alignas(64) int32_t bcast_i32[32];
    alignas(64) int32_t bcast_i32_banks[2][128];

    // Per-rank MTPVarlen discrete-bucket scheduling sync scratchpad.
    alignas(64) int32_t mtp_best_q[kMaxRanks];
    alignas(64) int32_t mtp_min_q[kMaxRanks];
    alignas(64) double mtp_expected[kMaxRanks][16];
    alignas(64) double mtp_times[kMaxRanks][16];

    // Model-owned opaque per-rank scratch area (80 KiB total, e.g. online replica hit histograms).
    alignas(64) uint8_t model_scratch[kMaxRanks][40 * 64 * sizeof(uint32_t)];

    // Out-of-band allgather staging slots (1 KiB per rank per chunked oob_allgather round).
    alignas(64) uint8_t oob_slots[kMaxRanks][1024];

    // Stateless monotonic-epoch global host boolean AND consensus (double-buffered by epoch & 1u,
    // independent of barrier_sense/local_sense_ so it is safe across both processes and threads).
    alignas(64) std::atomic<uint32_t> global_bool_arrived;
    std::atomic<uint32_t> global_bool_epoch;
    alignas(64) uint32_t global_bool_votes[2][kMaxRanks];

    // Disjoint per-subgroup channels for concurrent barrier_group / oob_allgather_group / all_ranks_and_group.
    SubgroupChannel subgroups[kMaxSubgroupSlots];
};

class ShmCoord {
public:
    struct OrphanCleanupResult {
        uint32_t unlinked_files = 0;
        uint64_t freed_bytes = 0;
        uint64_t logical_bytes = 0;
    };

    // Sweep same-UID dead-PID /dev/shm coordinator orphans (defaults to g2m_srv_* and g2m_m5_srv_*).
    static OrphanCleanupResult cleanup_dead_shm_orphans(const std::string& prefix = "",
                                                        const std::string& skip_shm_name = "") noexcept;

    // Create (owner=true) or attach (owner=false) a /dev/shm/<name> board.
    ShmCoord(const std::string& name, int world_size, bool owner);
    ~ShmCoord();
    ShmCoord(const ShmCoord&) = delete;
    ShmCoord& operator=(const ShmCoord&) = delete;

    ShmBoard& board() { return *board_; }
    const ShmBoard& board() const { return *board_; }
    int world_size() const { return world_size_; }

    // Sense-reversing lock-free spin barrier across all `world_size` processes.
    // Throws if any rank sets error_flag or timeout_ms expires.
    void barrier(uint64_t timeout_ms = 60000);

    // Rank 0 publishes an opaque 128-byte HCCL UniqueId; all ranks receive a copy.
    void broadcast_hccl_uid(int rank, OpaqueHcclUid& uid);
    // Subgroup broadcast: local_rank==0 of each group_id in [0..kMaxRanks-1] publishes its uid; all peers in group_id receive it.
    void broadcast_hccl_uid_group(int group_id, int local_rank, OpaqueHcclUid& uid);

    // Out-of-band allgather of `bytes` per rank through the SHM board (chunked <= 1024 B per rank per round).
    // `recv_buf` must hold `world_size * bytes`; rank r's slice lands at recv_buf + r * bytes.
    void oob_allgather(int rank, const void* send_buf, void* recv_buf, size_t bytes);

    // Stateless monotonic-epoch spin barrier within a subgroup slot resolved by resolve_subgroup_slot().
    // Safe across destroy+recreate cycles (including after odd barrier counts) and concurrent subgroups.
    void barrier_group(int group_id, int group_size, uint64_t timeout_ms = 60000);

    // Subgroup out-of-band allgather (chunked <= 1024 B per rank per round via SubgroupChannel::oob_slots).
    // `recv_buf` must hold `group_size * bytes`; local_rank r's slice lands at recv_buf + r * bytes.
    void oob_allgather_group(int group_id, int local_rank, int group_size,
                             const void* send_buf, void* recv_buf, size_t bytes);

    // Zero-race back-to-back host boolean AND consensus across the global world or a subgroup.
    // Global variant uses its own monotonic epoch + double-buffered votes (thread- and process-safe).
    // Subgroup variant double-buffers bool_votes by (ch.barrier_epoch & 1u) with a single barrier.
    bool all_ranks_and(int rank, bool local_val, uint64_t timeout_ms = 60000);
    bool all_ranks_and_group(int group_id, int local_rank, int group_size,
                             bool local_val, uint64_t timeout_ms = 60000);

    // Double-buffered (sense-indexed ping-pong) rank-0 broadcast of `count <= 128` int32 values.
    // Safe for arbitrary back-to-back calls with only a single barrier per broadcast (zero overwrite race).
    void bcast_i32(int rank, int32_t* data, size_t count);

    void signal_error() noexcept;
    bool has_error() const noexcept;

private:
    std::string name_;
    int world_size_ = 1;
    bool owner_ = false;
    int fd_ = -1;
    ShmBoard* board_ = nullptr;
    uint32_t local_sense_ = 0;
};

// Spawn `modules.size()` child processes (one per Gaudi2 module_id), invoke `worker_fn(rank, module_id, shm_name)`,
// wait for all children, and return 0 iff all children exit with status 0.
int run_multi_rank(const std::vector<int>& modules,
                   const std::string& shm_name,
                   const std::function<int(int rank, int world_size, int module_id, const std::string& shm_name)>& worker_fn);

}  // namespace g2m
