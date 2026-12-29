// SPDX-License-Identifier: Apache-2.0
// Layer 3b: Mistral 5 Nano Content-Hashed Prefix Cache — thin adapter over Layer-2 UnifiedRadixPrefixCache.
// Synapse-free header: preserves 100% existing public API.
#pragma once

#include "g2m/prefix_radix_cache.hpp"
#include "g2m/unified_prefix_cache.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace g2m {

struct M5VlSpanRange {
    int32_t start_pos = 0;
    int32_t n_tokens = 0;
};

struct M5JunctionVlSplit {
    uint32_t aligned_jpos = 0u;  // 0 => cannot split safely (clear pending junction, run unsplit)
    bool retreated = false;
    std::vector<size_t> head_indices;
    std::vector<size_t> tail_indices;
};

// Pure helper (Y4 P2-1): retreat `jpos` to `s0` whenever any VL span crosses `jpos` (s0 < jpos < s1)
// until fixed point, then partition all spans into head (s1 <= aligned_jpos) vs tail (s0 >= aligned_jpos)
// with 100% span conservation (head.size() + tail.size() == n_spans, zero silent image drops).
// Returns aligned_jpos == 0 if retreat drops jpos <= cur_pos (caller clears pending junction & runs unsplit).
inline M5JunctionVlSplit plan_m5_junction_vl_split(uint32_t jpos,
                                                   uint32_t cur_pos,
                                                   const M5VlSpanRange* spans,
                                                   size_t n_spans) {
    M5JunctionVlSplit out{};
    if (jpos <= cur_pos) return out;
    auto span_bounds = [](const M5VlSpanRange& sp) noexcept -> std::pair<uint64_t, uint64_t> {
        const int64_t raw_s0 = int64_t(sp.start_pos);
        const int64_t raw_n = std::max<int64_t>(0, int64_t(sp.n_tokens));
        const int64_t clamped_s0 = std::max<int64_t>(0, raw_s0);
        const int64_t clamped_s1 = std::max<int64_t>(clamped_s0, raw_s0 + raw_n);
        return {uint64_t(clamped_s0), uint64_t(clamped_s1)};
    };
    uint32_t adj = jpos;
    if (spans && n_spans > 0u) {
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t i = 0u; i < n_spans; ++i) {
                if (spans[i].n_tokens <= 0) continue;
                const auto [s0, s1] = span_bounds(spans[i]);
                if (s0 < uint64_t(adj) && s1 > uint64_t(adj)) {
                    adj = uint32_t(s0);
                    out.retreated = true;
                    changed = true;
                }
            }
        }
    }
    if (adj <= cur_pos) {
        out.aligned_jpos = 0u;
        return out;
    }
    out.aligned_jpos = adj;
    if (spans && n_spans > 0u) {
        out.head_indices.reserve(n_spans);
        out.tail_indices.reserve(n_spans);
        for (size_t i = 0u; i < n_spans; ++i) {
            const auto [s0, s1] = span_bounds(spans[i]);
            (void)s0;
            if (s1 <= uint64_t(adj)) {
                out.head_indices.push_back(i);
            } else {
                out.tail_indices.push_back(i);
            }
        }
    }
    return out;
}

struct M5PrefixLayout {
    static constexpr uint32_t kBlockTokens = 256u;
    // Y4 64-token grid Junction Snapshot policy constants (0 B extra HBM).
    static constexpr uint32_t kJunctionGridTokens = 64u;
    static constexpr uint32_t kJunctionMinGainTokens = 1024u;
    static constexpr uint32_t kSnapshotSpacingTokens = 32768u;
    static constexpr uint32_t kRecentSnapshotsKeep = 4u;
    static constexpr size_t kMaxJunctionGridEntries = 16384u;

    static constexpr bool is_junction_aligned(uint32_t pos) noexcept {
        return pos > 0u && (pos % kJunctionGridTokens) == 0u;
    }

    uint32_t n_mqa = 8u;
    uint32_t has_mtp = 0u;
    uint32_t n_gdp = 32u;
    uint32_t head_dim = 256u;
    uint32_t index_head_dim = 128u;
    uint32_t hidden = 3072u;
    uint32_t gdp_conv_layer_bytes = 0u;  // (conv_k - 1) * gdp_conv_dim_loc * 2
    uint32_t gdp_ssm_layer_bytes = 0u;   // gdp_heads_loc * 64 * 128 * 4
    uint32_t tp_rank = 0u;
    uint32_t tp_world = 1u;

    uint32_t n_mqa_tot() const noexcept { return n_mqa + (has_mtp ? 1u : 0u); }
    uint64_t row_bytes_per_mqa() const noexcept {
        return uint64_t(head_dim) * 2ull + uint64_t(head_dim) * 2ull + uint64_t(index_head_dim) * 2ull;
    }
    uint64_t layer_block_bytes() const noexcept { return uint64_t(kBlockTokens) * row_bytes_per_mqa(); }
    uint64_t block_bytes() const noexcept { return uint64_t(n_mqa_tot()) * layer_block_bytes(); }
    uint32_t tail_mtp_rows(uint32_t prefix_len) const noexcept {
        const uint32_t nb = prefix_len / kBlockTokens;
        const uint32_t tail = prefix_len % kBlockTokens;
        if (!has_mtp || tail == 0u) return 0u;
        return (nb == 0u) ? (tail > 0u ? tail - 1u : 0u) : tail;
    }
    uint64_t tail_kv_bytes(uint32_t prefix_len) const noexcept {
        const uint32_t tail = prefix_len % kBlockTokens;
        if (tail == 0u) return 0ull;
        const uint64_t main_b = uint64_t(n_mqa) * uint64_t(tail) * row_bytes_per_mqa();
        const uint64_t mtp_b = uint64_t(tail_mtp_rows(prefix_len)) * row_bytes_per_mqa();
        return main_b + mtp_b;
    }
    uint64_t gdp_conv_bytes() const noexcept { return uint64_t(n_gdp) * uint64_t(gdp_conv_layer_bytes); }
    uint64_t gdp_ssm_bytes() const noexcept { return uint64_t(n_gdp) * uint64_t(gdp_ssm_layer_bytes); }
    uint64_t last_h_bytes() const noexcept { return has_mtp ? uint64_t(hidden) * 2ull : 0ull; }
    uint64_t layout_hash() const noexcept;
};

struct M5BoundarySnapshot {
    uint32_t prefix_len = 0u;
    std::vector<uint8_t> tail_kv;
    std::vector<uint8_t> gdp_conv;
    std::vector<uint8_t> gdp_ssm;
    std::vector<uint16_t> last_h;
    uint64_t byte_size() const noexcept {
        return tail_kv.size() + gdp_conv.size() + gdp_ssm.size() + last_h.size() * sizeof(uint16_t);
    }
};

struct M5PrefixKeys {
    uint32_t prefix_len = 0u;
    std::vector<PrefixHash128> block_keys;
    PrefixHash128 anchor_key{};
    PrefixHash128 full_key{};
};

PrefixHash128 compute_m5_model_fingerprint(const std::string& g2w_path,
                                           const M5PrefixLayout& layout,
                                           const std::string& salt,
                                           bool include_rank) noexcept;

M5PrefixKeys compute_m5_prefix_keys(const int32_t* tokens,
                                    size_t prefix_len,
                                    const std::vector<VlPrefixSpan>* vl_spans = nullptr) noexcept;

struct M5PrefixCacheConfig {
    uint64_t ram_budget_bytes = 2048ull << 20;
    std::string disk_dir;
    uint64_t disk_max_bytes = 16384ull << 20;
    PrefixHash128 model_fp{};
    PrefixHash128 block_fp{};
    bool write_shared_blocks_to_disk = true;
    std::function<uint64_t(void*, size_t)> map_host_pcie;
    std::function<void(uint64_t)> unmap_host_pcie;
};

struct M5BlockSlotBuf {
    uint8_t* host_ptr = nullptr;
    uint64_t dev_va = 0u;
    uint32_t slab_idx = 0u;
    uint32_t slot_idx = 0u;
};

struct M5PrefixMatch {
    uint32_t prefix_len = 0u;
    PrefixHash128 full_key{};
    std::vector<PrefixHash128> block_keys;
};

struct M5RestoreBundle {
    std::vector<const uint8_t*> block_ptrs;
    std::vector<uint64_t> block_dev_vas;
    std::shared_ptr<const M5BoundarySnapshot> snap;
};

struct M5PrefixCacheStats {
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
    // M5-Serve P2: single-copy host RAM verification (always 0 once decoded_snaps_ is removed) + Y4 stats.
    uint64_t decoded_resident_bytes = 0u;
    uint64_t junction_ckpts = 0u;
    uint64_t junction_grid_entries = 0u;
};

class Mistral5PrefixCache {
public:
    Mistral5PrefixCache(const M5PrefixLayout& layout, const M5PrefixCacheConfig& cfg);
    ~Mistral5PrefixCache();

    Mistral5PrefixCache(const Mistral5PrefixCache&) = delete;
    Mistral5PrefixCache& operator=(const Mistral5PrefixCache&) = delete;

    const M5PrefixLayout& layout() const noexcept { return layout_; }
    const M5PrefixCacheConfig& config() const noexcept { return cfg_; }
    UnifiedRadixPrefixCache& unified_cache() noexcept { return *core_; }

    bool match_longest(const int32_t* tokens,
                       size_t max_len,
                       const std::vector<VlPrefixSpan>* vl_spans,
                       M5PrefixMatch& out) const;

    bool has_checkpoint(PrefixHash128 full_key) const;
    std::vector<uint32_t> missing_block_indices(const M5PrefixKeys& keys) const;
    bool prepare_restore(const M5PrefixKeys& keys, M5RestoreBundle& out);

    // Zero-copy slab staging API for PCIe DevVA PDMA scatter.
    std::vector<M5BlockSlotBuf> acquire_missing_blocks(const M5PrefixKeys& keys,
                                                       std::vector<uint32_t>& out_missing_indices);
    void release_uncommitted_blocks(const std::vector<M5BlockSlotBuf>& bufs);
    void commit_checkpoint(const M5PrefixKeys& keys,
                           const std::vector<uint32_t>& new_blk_indices,
                           std::vector<M5BlockSlotBuf>&& new_blks,
                           M5BoundarySnapshot&& snap,
                           bool is_junction = false);

    // Host-vector convenience wrapper (delegates through UnifiedRadixPrefixCache slab pool).
    void insert_checkpoint(const M5PrefixKeys& keys,
                           const std::vector<uint32_t>& new_blk_indices,
                           std::vector<std::vector<uint8_t>>&& new_blk_data,
                           M5BoundarySnapshot&& snap,
                           bool is_junction = false);

    // Y4: 64-token grid Junction Snapshot discovery & retention policy (zero duplicate RAM).
    void record_prompt_grid(const int32_t* tokens,
                            size_t len,
                            const std::vector<VlPrefixSpan>* vl_spans = nullptr);
    uint32_t suggest_junction(const int32_t* tokens,
                              size_t max_len,
                              const std::vector<VlPrefixSpan>* vl_spans = nullptr,
                              uint32_t restored_len = 0u,
                              uint32_t min_gain_tokens = M5PrefixLayout::kJunctionMinGainTokens) const;
    void mark_junction(PrefixHash128 full_key);
    bool is_junction(PrefixHash128 full_key) const noexcept;
    static std::vector<uint32_t> plan_retained_snapshots(const std::vector<uint32_t>& positions,
                                                           uint32_t total_len,
                                                           const std::vector<uint32_t>& junctions) noexcept;

    void record_hit(uint32_t cached_tokens) noexcept;
    void record_miss() noexcept;
    M5PrefixCacheStats stats() const noexcept;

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

    // Strict lock order: core_op_mu_ -> core_->mu_ -> jkey_mu_ (leaf lock; never hold jkey_mu_ when calling core_).
    M5PrefixLayout layout_{};
    M5PrefixCacheConfig cfg_{};
    std::unique_ptr<UnifiedRadixPrefixCache> core_;
    mutable std::mutex core_op_mu_;
    mutable std::mutex jkey_mu_;
    std::unordered_set<HashKey, HashKeyHasher> junction_keys_;
    std::unordered_set<HashKey, HashKeyHasher> junction_grid_;
    std::deque<HashKey> junction_grid_fifo_;
};

}  // namespace g2m
