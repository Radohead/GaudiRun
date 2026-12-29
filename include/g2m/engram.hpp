// Host-mmap / pread / io_uring Engram table reader + exact n-gram hashing (layers 1 & 14 of DeepSeek-V4.1-Flash).
// Supports:
//   - Raw safetensors (model-00047/00048) and compact single-file G2EP0001 (P1 dense264 & P2 block4k).
//   - Scenario A (cache_gb == 0): lock-free-hint 32 MiB/shard BF16 cache + batch dedup + runtime AVX-512 dequant.
//   - Scenario B (cache_gb > 0): 64-shard TinyLFU+Clock 264B compact cache (optional MAP_SHARED cross-rank)
//     + zero-dependency Linux io_uring high-QD batch reader + auto O_DIRECT (prevents double RAM caching).
#pragma once

#include "g2m/engram_pack_format.hpp"
#include "g2m/numeric.hpp"
#include "g2m/tinylfu_row_cache.hpp"
#include "g2m/uring_batch_reader.hpp"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace g2m {

struct EngramMeta {
    uint32_t vocab_size = 0;
    uint32_t compressed_vocab_size = 0;
    uint32_t pad_id = 0;
    uint32_t n_layers = 0;
    uint32_t max_ngram_size = 0;
    uint32_t n_heads = 0;
    uint32_t layer_ids[2] = {1, 14};
    uint64_t num_embeddings[2] = {0, 0};
    std::vector<int32_t> token_map;          // [vocab_size]
    int64_t primes[2][3][8]{};               // [2][max_ngram-1][8]
    int64_t offsets[2][24]{};                // [2][24]
    int64_t multipliers[2][4]{};             // [2][max_ngram]
};

struct EngramConfig {
    std::string pack_path;                                   // optional G2EP0001 path (empty = raw safetensors)
    double cache_gb = 0.0;                                   // total host cache budget in GiB (0 = Scenario A fast path)
    bool cache_share = true;                                 // share MAP_SHARED TinyLfuRowCache across ranks
    std::string io_engine = "auto";                          // auto | uring | pread
    std::string direct_io = "auto";                          // auto | on | off
    int io_qd = 0;                                           // per-worker io_uring queue depth (0 = auto align to 256)
    int io_world_size = 1;                                   // co-running rank count for auto-QD scaling
    bool fill_empty_slots = true;                            // admit 1-shot rows with meta=0 while cache has free slots
    bool whole_table_promote = true;                         // promote whole shard into host mmap when budget allows (P0-3)
    bool residency_locked[2] = {false, false};               // parent HostTableResidency locked shard in RAM (zero-syscall mmap)
    bool async_admit = true;                                 // defer TinyLFU admission off the critical path (P0-2)
    TinyLfuRowCache* shared_caches[2] = {nullptr, nullptr};  // optional non-owning parent-owned caches (pre-fork)
};

// Single source of truth for Scenario B tier planning: either promote a whole shard into
// host-resident mmap (MADV_RANDOM, zero cache/IO) or split the byte budget across TinyLFU caches.
struct EngramTierPlan {
    bool promote[2] = {false, false};
    uint64_t shard_bytes[2] = {0, 0};
    uint64_t cache_budget[2] = {0, 0};
};
EngramTierPlan plan_engram_tiers(uint64_t budget_bytes, uint64_t l1_bytes, uint64_t l14_bytes,
                                 bool allow_promote = true) noexcept;

struct EngramRuntimeStats {
    bool packed_format = false;
    uint32_t layout_kind = 0;
    bool using_tinylfu = false;
    bool cache_shared = false;
    uint64_t cache_slots = 0;
    uint64_t cache_bytes = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t cache_cold_skips = 0;
    uint64_t cache_admissions = 0;
    uint64_t cache_evictions = 0;
    uint64_t cache_rejections = 0;
    uint64_t sf_coalesced = 0;
    uint64_t sf_timeouts = 0;
    uint64_t async_admit_batches = 0;
    bool shard_resident[2] = {false, false};
    uint64_t promoted_bytes = 0;
    uint64_t dedup_saved_rows = 0;
    uint64_t io_reads = 0;
    uint64_t io_bytes = 0;
    uint64_t io_errors = 0;
    bool using_uring = false;
    bool using_fixed_buffers = false;
    bool using_fixed_files = false;
    uint64_t io_coalesced_reqs = 0;
    bool direct_io = false;
    uint32_t direct_align = 0;
    int effective_io_qd = 0;
    int effective_io_threads = 0;
    bool using_avx512 = false;
    double gather_p50_us = 0.0;
    double gather_p99_us = 0.0;
};

class EngramTable {
public:
    EngramTable(const std::string& meta_bin_path, const std::string& ckpt_dir);
    EngramTable(const std::string& meta_bin_path, const std::string& ckpt_dir, const EngramConfig& cfg);
    ~EngramTable();
    EngramTable(const EngramTable&) = delete;
    EngramTable& operator=(const EngramTable&) = delete;

    static constexpr int32_t kImageTokenId = 129264;
    static constexpr int32_t kDeadToken = -1;

    static bool cpu_supports_avx512_dequant() noexcept;

    const EngramMeta& meta() const { return meta_; }
    const EngramConfig& config() const { return cfg_; }
    EngramRuntimeStats runtime_stats() const noexcept;

    // Bit-exact dequant helpers (256 E4M3FN bytes + 8 E8M0 scale bytes -> 256 BF16 values).
    void dequant_row_scalar(const uint8_t* w256, const uint8_t* s8, uint16_t* dst256) const noexcept;
    void dequant_row_avx512(const uint8_t* w256, const uint8_t* s8, uint16_t* dst256) const noexcept;
    void dequant_row_best(const uint8_t* w256, const uint8_t* s8, uint16_t* dst256) const noexcept;

    // Compress a single raw token id; image spans (129264) map to DEAD (-1) per official engram.py.
    int32_t compress_token(int32_t tid) const {
        if (tid == kImageTokenId) return kDeadToken;
        return (tid >= 0 && uint32_t(tid) < meta_.vocab_size)
                   ? meta_.token_map[size_t(tid)]
                   : int32_t(meta_.pad_id);
    }

    // Compute exact 24 n-gram hash IDs for each layer_idx (0=layer 1, 1=layer 14) given full sequence compressed
    // token history `comp_hist` (length >= start_pos + seqlen) and output `hashes_out` of size seqlen * 24.
    void compute_hashes(int layer_idx,
                        const std::vector<int32_t>& comp_hist,
                        int start_pos,
                        int seqlen,
                        int64_t* hashes_out) const;

    // Append raw token_ids to compressed history starting at start_pos (resizing if needed).
    void push_tokens(std::vector<int32_t>& comp_hist, int start_pos, const int32_t* token_ids, int seqlen) const;

    // Block until all queued P0-2 async TinyLFU admission jobs have completed (no-op when disabled).
    void flush_pending_admits() const;

    // Issue async NVMe readahead (kept as no-op when use_madvise_ == false to avoid fadvise storms).
    void prefetch_bf16(int layer_idx, const int64_t* hashes, int seqlen) const;

    // Dequantize (seqlen * 24) rows of 256 dims -> BF16 [seqlen, 6144].
    void gather_bf16(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const;

    // Gather & dequantize (seqlen * 24) rows of 256 dims -> BF16 [seqlen, 6144] directly into dst_bf16.
    void lookup_bf16(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const;

    // Convenience: compute_hashes + lookup_bf16 in one call.
    void lookup_tokens_bf16(int layer_idx,
                            const std::vector<int32_t>& comp_hist,
                            int start_pos,
                            int seqlen,
                            uint16_t* dst_bf16,
                            int64_t* optional_hashes_out = nullptr) const;

    // Persistent zero-spawn async L1+L14 gather for C1 decode (eliminates per-step pthread_create!).
    void start_async_pair(const int64_t* h_l1, uint16_t* dst_l1,
                          const int64_t* h_l14, uint16_t* dst_l14, int seqlen) const;
    // Non-blocking TSan-safe probe: returns true iff L1 gather has completed without exception
    // (establishes happens-before from async_worker_ writes to dst_l1).
    bool is_async_l1_ready() const noexcept;
    void wait_async_l1() const;
    void wait_async_l14() const;

private:
    struct MmapShard {
        int fd = -1;
        int direct_fd = -1;
        uint32_t direct_align = 1;
        bool is_direct = false;
        void* map = nullptr;
        size_t size = 0;
        size_t promote_bytes = 0;        // exact table extent length matching parent HostTableExtent (unified Scenario B planning)
        uint64_t w_off = 0;              // file byte offset of embed.weight (raw) OR shard_offset (G2EP)
        uint64_t s_off = 0;              // file byte offset of embed.scale (raw)
        const uint8_t* w_ptr = nullptr;  // [num_embeddings, 256] E4M3FN
        const uint8_t* s_ptr = nullptr;  // [num_embeddings, 8]   E8M0
        bool is_packed = false;
        uint32_t layout_kind = 0;
        std::string path;                // backing file path (direct_fd is opened lazily for non-resident shards only)
    };

    static constexpr size_t kCacheEntries = 65536;  // 32 MiB host RAM per shard (Scenario A fast path)
    static constexpr size_t kCacheMask = kCacheEntries - 1;
    static constexpr size_t kLockStripes = 1024;
    struct RowCacheEntry {
        uint64_t rid = ~uint64_t(0);
        uint16_t bf16[256]{};
    };

    EngramMeta meta_;
    EngramConfig cfg_;
    MmapShard shards_[2];
    alignas(64) float e4m3_lut_[256]{};
    alignas(64) float e8m0_lut_[256]{};
    bool use_madvise_ = false;
    bool use_pread_ = true;
    bool use_avx512_ = false;
    bool packed_mode_ = false;
    uint32_t pack_layout_kind_ = 0;
    bool using_tinylfu_ = false;
    bool cache_shared_ = false;
    bool using_direct_io_ = false;
    int effective_io_qd_ = 0;
    int effective_io_threads_ = 0;

    // Scenario A fast path (32 MiB/shard BF16 cache)
    mutable std::vector<RowCacheEntry> cache_[2];
    mutable std::unique_ptr<std::atomic<uint64_t>[]> cache_hint_[2];
    mutable std::array<std::atomic_flag, kLockStripes> cache_locks_[2];

    // Scenario B tiered cache + io_uring batch reader
    std::unique_ptr<TinyLfuRowCache> owned_caches_[2];
    mutable TinyLfuRowCache* active_caches_[2] = {nullptr, nullptr};
    mutable UringBatchReader io_reader_;
    bool shard_resident_[2] = {false, false};
    uint64_t promoted_bytes_ = 0;

    // P0-2: bounded async admission queue (post-signal, off the gather critical path)
    struct PendingAdmitJob {
        int layer_idx = 0;
        std::vector<TinyLfuMiss> claims;
        std::vector<uint8_t> compact_rows;
    };
    mutable std::mutex admit_mu_;
    mutable std::condition_variable admit_cv_;
    mutable std::condition_variable admit_done_cv_;
    std::thread admit_worker_;
    mutable std::deque<PendingAdmitJob> admit_queue_;
    mutable bool admit_in_flight_ = false;
    bool admit_stop_ = false;
    mutable std::atomic<uint64_t> async_admit_batches_{0};

    // Telemetry
    mutable std::atomic<uint64_t> dedup_saved_rows_{0};
    mutable std::atomic<uint64_t> legacy_hits_{0};
    mutable std::atomic<uint64_t> legacy_misses_{0};
    mutable std::atomic<uint64_t> legacy_io_reads_{0};
    mutable std::atomic<uint64_t> legacy_io_bytes_{0};
    mutable std::mutex lat_mu_;
    mutable std::array<double, 1024> lat_ring_{};
    mutable size_t lat_pos_ = 0;
    mutable size_t lat_count_ = 0;

    static size_t cache_slot(uint64_t rid) {
        return size_t((rid * 11400714819323198485ull) >> 48) & kCacheMask;
    }

    // Persistent lightweight 8-thread pool
    mutable std::mutex pool_call_mu_;
    mutable std::mutex pool_mu_;
    mutable std::condition_variable pool_cv_;
    mutable std::condition_variable pool_done_cv_;
    std::vector<std::thread> pool_workers_;
    mutable std::function<void(int, int)> pool_fn_;
    mutable std::exception_ptr pool_ex_;
    mutable int pool_gen_ = 0;
    mutable int pool_active_ = 0;
    bool pool_stop_ = false;

    // Persistent 1-thread async dispatcher for overlapped C1 L1->L14 Engram gathers
    mutable std::mutex async_mu_;
    mutable std::condition_variable async_cv_;
    mutable std::condition_variable async_done_cv_;
    std::thread async_worker_;
    mutable const int64_t* async_h_l1_ = nullptr;
    mutable uint16_t* async_dst_l1_ = nullptr;
    mutable const int64_t* async_h_l14_ = nullptr;
    mutable uint16_t* async_dst_l14_ = nullptr;
    mutable int async_seqlen_ = 0;
    mutable uint64_t async_gen_ = 0;
    mutable uint64_t async_l1_done_gen_ = 0;
    mutable uint64_t async_l14_done_gen_ = 0;
    mutable uint64_t async_l1_err_gen_ = 0;
    mutable std::exception_ptr async_l1_ex_;
    mutable std::exception_ptr async_l14_ex_;
    bool async_stop_ = false;

    void open_shard(int idx, const std::string& path, int layer_id);
    void open_packed(const std::string& pack_path);
    void gather_legacy_dedup(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const;
    void gather_resident_dedup(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const;
    void gather_tinylfu_uring(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const;
    void record_gather_us(double us) const noexcept;
    void run_parallel(int n_tasks, const std::function<void(int, int)>& fn) const;
};

// Wave 4A Blade 3c: Member-owned state machine for C1 Draft->Verify Engram L1 pre-launch.
// Owns hash buffers (never stack pointers) so async_worker_ never dereferences dangling memory,
// and deterministically validates exact (g1, start_pos, K, is_tree, toks, par, dep) identity.
struct C1EngramPrelaunchKey {
    bool g1 = false;
    int start_pos = -1;
    int K = 0;
    bool is_tree = false;
    int n_nodes = 0;
    std::array<int32_t, 3> hist_prev3{-1, -1, -1};
    std::array<int32_t, 12> toks{};
    std::array<int8_t, 12> par{};
    std::array<int8_t, 12> dep{};

    bool operator==(const C1EngramPrelaunchKey& o) const noexcept {
        if (g1 != o.g1 || start_pos != o.start_pos || K != o.K ||
            is_tree != o.is_tree || n_nodes != o.n_nodes ||
            hist_prev3 != o.hist_prev3) {
            return false;
        }
        const int n = (K > 0 && K <= 12) ? K : 0;
        for (int i = 0; i < n; ++i) {
            if (toks[size_t(i)] != o.toks[size_t(i)]) return false;
            if (is_tree && (par[size_t(i)] != o.par[size_t(i)] || dep[size_t(i)] != o.dep[size_t(i)])) {
                return false;
            }
        }
        return true;
    }
    bool operator!=(const C1EngramPrelaunchKey& o) const noexcept { return !(*this == o); }
};

class C1EngramPrelaunchController {
public:
    static constexpr size_t kMaxHashElems = 12 * 24;

    bool active() const noexcept { return active_; }
    const C1EngramPrelaunchKey& key() const noexcept { return key_; }
    int64_t* h_l1_buf() noexcept { return h_l1_.data(); }
    int64_t* h_l14_buf() noexcept { return h_l14_.data(); }
    const int64_t* h_l1_buf() const noexcept { return h_l1_.data(); }
    const int64_t* h_l14_buf() const noexcept { return h_l14_.data(); }

    void mark_launched(const C1EngramPrelaunchKey& key) noexcept {
        key_ = key;
        active_ = true;
    }

    bool try_consume_match(const C1EngramPrelaunchKey& req) noexcept {
        if (!active_) return false;
        if (key_ == req) {
            active_ = false;
            ++hits_;
            return true;
        }
        ++misses_;
        return false;
    }

    void mark_drained() noexcept { active_ = false; }

    template <typename DrainFn>
    void reset_and_drain(DrainFn&& drain_fn) {
        if (active_) {
            try {
                drain_fn();
            } catch (...) {
                active_ = false;
                ++cancels_;
                throw;
            }
            active_ = false;
            ++cancels_;
        }
    }

    uint64_t hits() const noexcept { return hits_; }
    uint64_t misses() const noexcept { return misses_; }
    uint64_t cancels() const noexcept { return cancels_; }

private:
    bool active_ = false;
    C1EngramPrelaunchKey key_{};
    std::array<int64_t, kMaxHashElems> h_l1_{};
    std::array<int64_t, kMaxHashElems> h_l14_{};
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t cancels_ = 0;
};

}  // namespace g2m
