// Layer 2 model-agnostic sharded TinyLFU + bounded Clock compact row cache.
//
// Design (adapted from Gaudium qwen4_ple_cache.rs + FastLLM dedup):
//   - Fixed 64 shards (splitmix64(rid) & 63) for minimal lock contention.
//   - Per shard: 4-lane 4-bit Count-Min Sketch (halving decay) + full-tag 2-bit Witness
//     (hash collisions can only forget repeats, never invent them!) + bounded Clock eviction
//     (max 128 probes, strict candidate_freq > victim_freq).
//   - Flat layout supports BOTH private heap AND MAP_SHARED | MAP_ANONYMOUS cross-process
//     sharing across forked worker processes (pthread_mutex_t with PTHREAD_PROCESS_SHARED).
//   - Two-phase shard-batched API: ZERO I/O is ever performed while holding a shard lock.
//   - ZERO model-specific symbols, ZERO MADV_HUGEPAGE, ZERO env vars.
#pragma once

#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace g2m {

struct TinyLfuReq {
    uint32_t rid = 0;      // global row index within this table (< UINT32_MAX)
    uint32_t out_idx = 0;  // caller slot index in out_hits_buf / fetched mapping
    uint32_t count = 1;    // batch deduplication multiplicity
};

struct TinyLfuMiss {
    uint32_t rid = 0;
    uint32_t out_idx = 0;
    uint8_t repeats = 0;
    uint8_t freq = 0;
    uint16_t sf_shard = 0;
    uint32_t sf_slot = UINT32_MAX;
    uint32_t sf_gen = 0;
};

struct TinyLfuWait {
    uint32_t rid = 0;
    uint32_t out_idx = 0;
    uint16_t sf_shard = 0;
    uint32_t sf_slot = UINT32_MAX;
    uint32_t sf_gen = 0;
};

struct TinyLfuStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t cold_skips = 0;
    uint64_t admissions = 0;
    uint64_t evictions = 0;
    uint64_t rejections = 0;
    uint64_t sketch_halvings = 0;
    uint64_t used_slots = 0;
    uint64_t sf_coalesced = 0;
    uint64_t sf_timeouts = 0;
};

class TinyLfuRowCache {
   public:
    static constexpr size_t kNumShards = 64;
    static constexpr uint8_t kMinRepeats = 2;
    static constexpr uint8_t kMinFreq = 2;
    static constexpr size_t kMaxClockProbes = 128;
    static constexpr uint32_t kInvalidSfSlot = UINT32_MAX;

    TinyLfuRowCache() = default;
    ~TinyLfuRowCache() noexcept;
    TinyLfuRowCache(const TinyLfuRowCache&) = delete;
    TinyLfuRowCache& operator=(const TinyLfuRowCache&) = delete;

    // Allocates flat backing (MAP_SHARED|MAP_ANONYMOUS when process_shared=true, so call BEFORE fork()).
    // budget_bytes is the total byte budget for this single table (metadata + row payloads).
    // When fill_empty_slots=true, 1-shot cold rows may occupy unused slots with meta=0 (evictable by warm rows),
    // while full shards enforce strict TinyLFU admission & Clock eviction.
    bool init(uint64_t budget_bytes, uint32_t row_bytes, bool process_shared, bool fill_empty_slots = true);
    void destroy() noexcept;

    bool ready() const noexcept { return base_ != nullptr && cap_per_shard_ > 0; }
    uint32_t row_bytes() const noexcept { return row_bytes_; }
    uint64_t total_slots() const noexcept { return uint64_t(cap_per_shard_) * kNumShards; }
    uint64_t total_bytes() const noexcept { return total_bytes_; }
    bool process_shared() const noexcept { return process_shared_; }
    bool fill_empty_slots() const noexcept { return fill_empty_slots_; }

    // Phase 1: Batch lookup (zero I/O under lock!).
    // On hit: copies row_bytes() into out_hits_buf + size_t(req.out_idx) * row_bytes().
    // On miss: appends TinyLfuMiss to out_misses (caller populates rows externally).
    void lookup_batch(const TinyLfuReq* reqs, size_t n, uint8_t* out_hits_buf,
                      std::vector<TinyLfuMiss>& out_misses);

    // Cross-process singleflight 3-phase API (zero I/O and zero blocking under shard lock).
    // Requires unique rids within a single batch (caller deduplicates within-batch first).
    void lookup_and_claim_batch(const TinyLfuReq* reqs, size_t n, uint8_t* out_hits_buf,
                                std::vector<TinyLfuMiss>& out_claims,
                                std::vector<TinyLfuWait>& out_waits);
    void publish_singleflight_batch(const TinyLfuMiss* claims, size_t n, const uint8_t* fetched_buf,
                                    bool packed_fetched, const uint8_t* ok_flags = nullptr);
    void wait_singleflight_batch(const TinyLfuWait* waits, size_t n, uint8_t* out_hits_buf,
                                 std::vector<TinyLfuMiss>& out_fallbacks,
                                 uint32_t timeout_ms = 500);

    // Phase 3: Batch admission after external I/O (zero I/O under lock!).
    // fetched_buf contains rows laid out at fetched_buf + size_t(miss_idx) * row_bytes() when
    // packed_fetched==true, or fetched_buf + size_t(misses[miss_idx].out_idx) * row_bytes() when false.
    void admit_batch(const TinyLfuMiss* misses, size_t n, const uint8_t* fetched_buf,
                     bool packed_fetched);

    TinyLfuStats stats() const noexcept;
    void reset_stats() noexcept;

    // Test hook: saturate every sketch counter to 15 (used to verify Witness anti-collision).
    void debug_saturate_sketch();

   private:
    struct ShardLayout;
    struct SharedHeader;

    void* base_ = nullptr;
    uint64_t total_bytes_ = 0;
    uint32_t row_bytes_ = 0;
    uint32_t cap_per_shard_ = 0;
    uint32_t sketch_width_ = 0;    // counters per lane (power of 2)
    uint32_t witness_cap_ = 0;     // u64 slots (power of 2)
    uint32_t bucket_cap_ = 0;      // u32 buckets (power of 2)
    uint32_t sf_cap_ = 0;          // InflightSlot count per shard (0 when private)
    uint64_t shard_stride_ = 0;    // bytes between shard bases
    uint64_t shard_hdr_off_ = 0;
    uint64_t sketch_off_ = 0;
    uint64_t witness_off_ = 0;
    uint64_t buckets_off_ = 0;
    uint64_t sf_slots_off_ = 0;
    uint64_t sf_data_off_ = 0;
    uint64_t slots_off_ = 0;
    uint64_t data_off_ = 0;
    bool process_shared_ = false;
    bool fill_empty_slots_ = true;
    bool is_mmap_ = false;
    pid_t creator_pid_ = 0;

    SharedHeader* header() const noexcept;
    uint8_t* shard_ptr(size_t s) const noexcept;
    void init_shard(size_t s);
    void lock_shard(size_t s) noexcept;
    void unlock_shard(size_t s) noexcept;
};

}  // namespace g2m
