// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic Unified Radix Prefix Cache + PCIe DevVA THP Slab Pool + Optional NVMe L2.
// Zero SynapseAI dependency, zero model-specific symbols.
#pragma once

#include "g2m/prefix_radix_cache.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace g2m {

struct PrefixDevVaSlot {
    uint8_t* host_ptr = nullptr;
    uint64_t dev_va = 0ull;
    uint32_t slab_idx = 0u;
    uint32_t slot_idx = 0u;
};

// Reusable 2 MiB-aligned THP host slab pool with optional PCIe DevVA mapping (hlthunk_host_memory_map).
// Strictly anonymous MAP_PRIVATE memory (never pins sparse /dev/shm mappings).
class PrefixDevVaSlabPool {
public:
    struct Config {
        uint64_t block_bytes = 0ull;
        uint64_t ram_budget_bytes = 0ull;
        uint32_t max_slots_per_slab = 32u;
        std::function<uint64_t(void*, size_t)> map_host_pcie;
        std::function<void(uint64_t)> unmap_host_pcie;
    };

    PrefixDevVaSlabPool() = default;
    ~PrefixDevVaSlabPool();

    PrefixDevVaSlabPool(const PrefixDevVaSlabPool&) = delete;
    PrefixDevVaSlabPool& operator=(const PrefixDevVaSlabPool&) = delete;

    void init(const Config& cfg);
    bool initialized() const noexcept;

    PrefixDevVaSlot acquire_slot();
    PrefixDevVaSlot acquire_fixed_slab(uint64_t bytes);
    void release_slot(const PrefixDevVaSlot& s);
    void release_all() noexcept;

    uint64_t block_stride() const noexcept { return block_stride_; }
    size_t slab_count() const noexcept;
    size_t mapped_slab_count() const noexcept;
    uint64_t total_mapped_bytes() const noexcept;
    uint64_t dev_va_of(uint32_t slab_idx, uint32_t slot_idx) const noexcept;
    uint8_t* ptr_of(uint32_t slab_idx, uint32_t slot_idx) const noexcept;

private:
    struct Slab {
        void* base = nullptr;
        size_t bytes = 0u;
        uint64_t dev_va = 0ull;
        uint32_t cap = 0u;
        uint64_t stride = 0u;
    };
    struct SlotId {
        uint32_t slab_idx = 0u;
        uint32_t slot_idx = 0u;
    };

    void release_all_locked() noexcept;

    mutable std::mutex mu_;
    Config cfg_{};
    uint64_t block_stride_ = 0u;
    bool initialized_ = false;
    std::vector<Slab> slabs_;
    std::vector<SlotId> free_slots_;
};

// Model-agnostic block & disk-header layout descriptor.
struct PrefixBlockLayout {
    uint32_t block_tokens = 256u;
    uint64_t block_bytes = 0ull;
    uint64_t layout_hash = 0ull;
    uint32_t tp_rank = 0u;
    uint32_t tp_world = 1u;
    uint64_t block_magic = 0x3130303042324750ull;  // "PG2B0001"
    uint64_t ckpt_magic = 0x3130303043324750ull;   // "PG2C0001"
    uint32_t disk_version = 1u;
    uint32_t block_flags = 0u;
    std::string block_ext = ".g2b";
    std::string ckpt_ext = ".g2c";
};

// Optional validation codec for opaque serialized boundary state payloads.
struct BoundarySnapshotCodec {
    std::function<bool(uint32_t prefix_len, const std::vector<uint8_t>& payload)> validate;
};

struct UnifiedPrefixKeys {
    uint32_t prefix_len = 0u;
    std::vector<PrefixHash128> block_keys;
    PrefixHash128 anchor_key{};
    PrefixHash128 full_key{};
};

struct UnifiedPrefixMatch {
    uint32_t prefix_len = 0u;
    PrefixHash128 full_key{};
    std::vector<PrefixHash128> block_keys;
};

struct UnifiedRestoreBundle {
    std::vector<const uint8_t*> block_ptrs;
    std::vector<uint64_t> block_dev_vas;
    const std::vector<uint8_t>* boundary_payload = nullptr;
    uint32_t prefix_len = 0u;
};

struct UnifiedPrefixCacheConfig {
    uint64_t ram_budget_bytes = 2048ull << 20;
    std::string disk_dir;
    uint64_t disk_max_bytes = 16384ull << 20;
    PrefixHash128 model_fp{};
    PrefixHash128 block_fp{};
    bool write_shared_blocks_to_disk = true;
    uint32_t max_slots_per_slab = 32u;
    std::function<uint64_t(void*, size_t)> map_host_pcie;
    std::function<void(uint64_t)> unmap_host_pcie;
    std::function<void(PrefixHash128)> on_checkpoint_evicted;
};

struct UnifiedPrefixCacheStats {
    uint64_t budget_bytes = 0u;
    uint64_t used_bytes = 0u;
    uint64_t num_blocks = 0u;
    uint64_t num_ckpts = 0u;
    uint64_t hits = 0u;
    uint64_t misses = 0u;
    uint64_t cached_tokens_total = 0u;
    uint64_t disk_hits = 0u;
    uint64_t disk_writes = 0u;
    uint64_t disk_corrupt_rejects = 0u;
};

PrefixHash128 compute_unified_model_fingerprint(const std::string& weights_path,
                                                uint64_t layout_hash,
                                                uint32_t tp_rank,
                                                uint32_t tp_world,
                                                const std::string& salt,
                                                bool include_rank) noexcept;

UnifiedPrefixKeys compute_unified_prefix_keys(const int32_t* tokens,
                                              size_t prefix_len,
                                              uint32_t block_tokens,
                                              const std::vector<VlPrefixSpan>* vl_spans = nullptr) noexcept;

// Thread-safe Layer-2 content-hashed prefix cache backed by PrefixDevVaSlabPool + optional NVMe L2.
class UnifiedRadixPrefixCache {
public:
    UnifiedRadixPrefixCache(const PrefixBlockLayout& layout,
                            const UnifiedPrefixCacheConfig& cfg,
                            BoundarySnapshotCodec codec = {});
    ~UnifiedRadixPrefixCache();

    UnifiedRadixPrefixCache(const UnifiedRadixPrefixCache&) = delete;
    UnifiedRadixPrefixCache& operator=(const UnifiedRadixPrefixCache&) = delete;

    const PrefixBlockLayout& layout() const noexcept { return layout_; }
    const UnifiedPrefixCacheConfig& config() const noexcept { return cfg_; }

    [[nodiscard]] bool match_longest(const int32_t* tokens,
                       size_t max_len,
                       const std::vector<VlPrefixSpan>* vl_spans,
                       UnifiedPrefixMatch& out) const;

    bool has_checkpoint(PrefixHash128 full_key) const;
    std::vector<uint32_t> missing_block_indices(const UnifiedPrefixKeys& keys) const;
    bool prepare_restore(const UnifiedPrefixKeys& keys, UnifiedRestoreBundle& out);

    std::vector<PrefixDevVaSlot> acquire_missing_blocks(const UnifiedPrefixKeys& keys,
                                                        std::vector<uint32_t>& out_missing_indices);
    void release_uncommitted_blocks(const std::vector<PrefixDevVaSlot>& bufs);
    void commit_checkpoint(const UnifiedPrefixKeys& keys,
                           const std::vector<uint32_t>& new_blk_indices,
                           std::vector<PrefixDevVaSlot>&& new_blks,
                           std::vector<uint8_t>&& boundary_payload);
    void insert_checkpoint(const UnifiedPrefixKeys& keys,
                           const std::vector<uint32_t>& new_blk_indices,
                           std::vector<std::vector<uint8_t>>&& new_blk_data,
                           std::vector<uint8_t>&& boundary_payload);

    void record_hit(uint32_t cached_tokens) noexcept;
    void record_miss() noexcept;
    UnifiedPrefixCacheStats stats() const noexcept;

    size_t slab_count() const noexcept { return slab_pool_.slab_count(); }
    size_t mapped_slab_count() const noexcept { return slab_pool_.mapped_slab_count(); }

private:
    struct HashKey {
        uint64_t h1 = 0u;
        uint64_t h2 = 0u;
        bool operator==(const HashKey& o) const noexcept { return h1 == o.h1 && h2 == o.h2; }
    };
    struct HashKeyHasher {
        size_t operator()(const HashKey& k) const noexcept {
            uint64_t x = k.h1 ^ (k.h2 * 0x9e3779b97f4a7c15ull);
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ull;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebull;
            x ^= x >> 31;
            return size_t(x);
        }
    };
    struct BlockEntry {
        PrefixDevVaSlot slot{};
        uint64_t bytes = 0u;
        uint64_t ref_count = 0u;
        uint64_t last_use = 0u;
    };
    struct CkptEntry {
        uint32_t prefix_len = 0u;
        HashKey anchor_key{};
        std::vector<HashKey> block_keys;
        std::vector<uint8_t> payload;
        uint64_t bytes = 0u;
        uint64_t last_use = 0u;
    };
    struct AnchorMeta {
        uint32_t prefix_len = 0u;
        HashKey full_key{};
    };
    struct DiskCkptMeta {
        uint32_t prefix_len = 0u;
        HashKey anchor_key{};
        uint32_t num_blocks = 0u;
        std::string path;
    };

    static HashKey to_key(PrefixHash128 h) noexcept { return HashKey{h.h1, h.h2}; }
    static PrefixHash128 from_key(HashKey k) noexcept { return PrefixHash128{k.h1, k.h2}; }

    std::string block_path(HashKey k) const;
    std::string ckpt_path(HashKey k) const;
    void register_anchor_locked(HashKey anchor, uint32_t prefix_len, HashKey full_key);
    void unregister_anchor_locked(HashKey anchor, HashKey full_key);
    void update_gauges_locked() noexcept;
    void scan_disk_dir_locked();
    void evict_ram_locked(const std::vector<HashKey>& pin_blocks, const HashKey* pin_ckpt);
    bool load_block_from_disk_locked(HashKey blk_key, bool is_block0, uint8_t* dst, size_t dst_bytes);
    bool load_ckpt_from_disk_locked(HashKey full_key, const UnifiedPrefixKeys& keys, CkptEntry& out);
    bool write_block_to_disk_locked(HashKey blk_key, bool is_block0, const uint8_t* data, size_t bytes);
    bool write_ckpt_to_disk_locked(HashKey full_key, const UnifiedPrefixKeys& keys,
                                   const std::vector<uint8_t>& payload);
    void enforce_disk_budget_locked(const std::string& protected_ckpt_path = {},
                                    const std::vector<HashKey>& protected_blks = {});

    PrefixBlockLayout layout_;
    UnifiedPrefixCacheConfig cfg_;
    BoundarySnapshotCodec codec_;
    PrefixDevVaSlabPool slab_pool_;

    mutable std::mutex mu_;
    uint64_t used_bytes_ = 0u;
    uint64_t lru_clock_ = 0u;
    std::unordered_map<HashKey, BlockEntry, HashKeyHasher> blocks_;
    std::unordered_map<HashKey, CkptEntry, HashKeyHasher> ckpts_;
    std::unordered_map<HashKey, std::vector<AnchorMeta>, HashKeyHasher> anchor_index_;
    std::unordered_map<HashKey, DiskCkptMeta, HashKeyHasher> disk_ckpts_;

    std::atomic<uint64_t> used_bytes_atomic_{0u};
    std::atomic<uint64_t> num_blocks_atomic_{0u};
    std::atomic<uint64_t> num_ckpts_atomic_{0u};
    std::atomic<uint64_t> hits_{0u};
    std::atomic<uint64_t> misses_{0u};
    std::atomic<uint64_t> cached_tokens_total_{0u};
    std::atomic<uint64_t> disk_hits_{0u};
    std::atomic<uint64_t> disk_writes_{0u};
    std::atomic<uint64_t> disk_corrupt_rejects_{0u};
};

}  // namespace g2m
