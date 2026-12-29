// SPDX-License-Identifier: Apache-2.0
// Layer 2: Model-agnostic VisionMetaCache & two-stage on-demand materialization planner (Issue #9).
// Stores only compact metadata (~128 B/image) isolated by (backend_id, bundle_sha256_prefix, compute_dtype) epoch,
// with concurrent same-image singleflight deduplication and bounded 128 MiB deferred raw-byte protection.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace g2m {

constexpr int kVisionMaterializeMaxRetries = 2;
constexpr size_t kVisionMaxDeferredRawBytes = 128ull << 20;  // 128 MiB hard cap

struct VisionMetaEpoch {
    std::string backend_id;
    std::array<uint8_t, 16> bundle_sha256_prefix{};
    std::string compute_dtype;
    uint64_t generation = 0;

    bool same_namespace(const VisionMetaEpoch& o) const noexcept {
        return backend_id == o.backend_id &&
               bundle_sha256_prefix == o.bundle_sha256_prefix &&
               compute_dtype == o.compute_dtype;
    }
};

struct VisionMetaKey {
    std::array<uint8_t, 32> raw_sha256{};
    // Image: max_n_token; Video: (max_frames << 16) | (target_total_tokens_bucket & 0xffff).
    int32_t max_n_token = 1024;
    uint8_t media_kind = 0;  // 0 = image, 1 = video
    uint64_t epoch_gen = 0;

    bool operator==(const VisionMetaKey& o) const noexcept {
        return epoch_gen == o.epoch_gen &&
               media_kind == o.media_kind &&
               max_n_token == o.max_n_token &&
               raw_sha256 == o.raw_sha256;
    }
};

struct VisionMetaKeyHash {
    size_t operator()(const VisionMetaKey& k) const noexcept;
};

struct VideoFrameMeta {
    int32_t index = 0;
    double timestamp_sec = 0.0;
    std::string label;
    bool is_scene_cut = false;
    int32_t n_tokens = 0;
    std::array<uint8_t, 32> span_sha256{};
};

struct VisionMetaEntry {
    int32_t n_tokens = 0;
    int32_t n_llm_h = 0;
    int32_t n_llm_w = 0;
    std::array<uint8_t, 32> span_sha256{};
    uint64_t epoch_gen = 0;
    // Empty for images (keeps image footprint ~128 B/entry).
    std::vector<VideoFrameMeta> frames;
};

struct VisionMetaEncodeResult {
    bool ok = false;
    bool cache_hit = false;
    bool singleflight_joined = false;
    VisionMetaEntry entry{};
    std::string err;
    int http_status = 500;
};

inline int32_t make_video_meta_bucket(int32_t max_frames, int32_t target_total_tokens) noexcept {
    const uint32_t mf = uint32_t(max_frames > 0 ? max_frames : 0) & 0x7fffu;
    const uint32_t tt = uint32_t(target_total_tokens > 0 ? target_total_tokens : 0) & 0xffffu;
    return int32_t((mf << 16) | tt);
}

inline size_t estimate_vision_meta_entry_bytes(const VisionMetaEntry& e) noexcept {
    // Fixed ~128 B accounting for image metadata (node + key + payload); plus per-frame vector bytes for video.
    size_t bytes = 128u;
    for (const auto& f : e.frames) {
        bytes += sizeof(VideoFrameMeta) + f.label.size();
    }
    return bytes;
}

class VisionMetaCache {
public:
    explicit VisionMetaCache(size_t max_bytes = 16ull << 20);
    ~VisionMetaCache() = default;
    VisionMetaCache(const VisionMetaCache&) = delete;
    VisionMetaCache& operator=(const VisionMetaCache&) = delete;

    // Updates epoch namespace. If (backend_id, bundle_sha256_prefix, compute_dtype) differs from current,
    // increments generation and clears all cached entries (fail-closed against cross-backend collisions).
    // Returns true if generation rotated.
    bool set_epoch(const std::string& backend_id,
                   const std::array<uint8_t, 16>& bundle_sha256_prefix,
                   const std::string& compute_dtype);

    VisionMetaEpoch current_epoch() const;
    size_t max_bytes() const noexcept { return max_bytes_; }
    void set_max_bytes(size_t max_bytes);

    // Builds a key stamped with the current epoch generation.
    VisionMetaKey make_key(const uint8_t raw_sha256[32], int32_t max_n_token, uint8_t media_kind = 0) const;

    bool lookup(const VisionMetaKey& key, VisionMetaEntry& out);
    void insert(const VisionMetaKey& key, const VisionMetaEntry& entry);

    // Concurrent same-key singleflight: invokes encode_fn() outside mutex at most once across racing callers.
    // Waiters receive the shared result. Failed or stale-epoch results are never inserted into the LRU.
    using EncodeFn = std::function<bool(VisionMetaEntry& out, std::string& err, int& out_http_status)>;
    VisionMetaEncodeResult get_or_encode(const VisionMetaKey& key, const EncodeFn& encode_fn);

    // Checks actual_span_sha256 against cached metadata. On mismatch, evicts the entry and increments
    // salt_mismatches (returns false). Returns true when matching or not present.
    bool verify_or_invalidate_salt(const VisionMetaKey& key, const std::array<uint8_t, 32>& actual_span_sha256);

    bool invalidate(const VisionMetaKey& key);
    void clear();

    uint64_t hits() const noexcept { return hits_.load(std::memory_order_relaxed); }
    uint64_t misses() const noexcept { return misses_.load(std::memory_order_relaxed); }
    uint64_t singleflight_joins() const noexcept { return sf_joins_.load(std::memory_order_relaxed); }
    uint64_t encode_calls() const noexcept { return encode_calls_.load(std::memory_order_relaxed); }
    uint64_t evictions() const noexcept { return evictions_.load(std::memory_order_relaxed); }
    uint64_t salt_mismatches() const noexcept { return salt_mismatches_.load(std::memory_order_relaxed); }
    uint64_t epoch_rotations() const noexcept { return epoch_rotations_.load(std::memory_order_relaxed); }
    size_t entry_count() const;
    size_t approx_bytes() const;

private:
    struct InFlightSlot {
        std::promise<VisionMetaEncodeResult> prom;
        std::shared_future<VisionMetaEncodeResult> fut;
        InFlightSlot() : fut(prom.get_future().share()) {}
    };

    void evict_for_locked(size_t need_bytes);

    mutable std::mutex mu_;
    size_t max_bytes_ = 16ull << 20;
    size_t cur_bytes_ = 0;
    VisionMetaEpoch epoch_{};

    std::list<std::pair<VisionMetaKey, VisionMetaEntry>> lru_;
    std::unordered_map<VisionMetaKey,
                       std::list<std::pair<VisionMetaKey, VisionMetaEntry>>::iterator,
                       VisionMetaKeyHash> map_;
    std::unordered_map<VisionMetaKey, std::shared_ptr<InFlightSlot>, VisionMetaKeyHash> in_flight_;

    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
    std::atomic<uint64_t> sf_joins_{0};
    std::atomic<uint64_t> encode_calls_{0};
    std::atomic<uint64_t> evictions_{0};
    std::atomic<uint64_t> salt_mismatches_{0};
    std::atomic<uint64_t> epoch_rotations_{0};
};

// ---------------------------------------------------------------------------
// Issue #9 Pure Control-Plane Decision Functions
// ---------------------------------------------------------------------------

struct VisionSpanRange {
    int32_t start_pos = 0;
    int32_t n_tokens = 0;
    bool materialized = false;
    bool raw_available = false;
    size_t raw_bytes = 0;
    std::array<uint8_t, 32> span_sha256{};
};

enum class VisionMaterializeAction : uint8_t {
    SkipAllCached = 0,
    MaterializeTail = 1,
    RebuildFullSaltMismatch = 2,
    SyncEagerDeferredCapExceeded = 3,
    FailClosedRetryExhausted = 4,
};

struct VisionMaterializePlan {
    VisionMaterializeAction action = VisionMaterializeAction::SkipAllCached;
    int32_t need_lo = 0;
    bool need_eviction_rematerialize = false;
    bool release_deferred_raw = false;
    std::vector<size_t> materialize_indices;
    // Indices of spans overlapping [need_lo, +inf) that must be passed to worker RPC
    // (keeps historical prefix-hit spans out of the per-request worker RPC limit).
    std::vector<size_t> rpc_span_indices;
};

// Required materialization lower bound accounting for interior replay checkpoints.
inline int32_t vision_need_lo(int32_t eff_hit_pos, int32_t replay_min_pos) noexcept {
    return (eff_hit_pos < replay_min_pos) ? eff_hit_pos : replay_min_pos;
}

VisionMaterializePlan plan_vision_materialization(
    const std::vector<VisionSpanRange>& spans,
    int32_t eff_hit_pos,
    int32_t replay_min_pos,
    size_t inflight_deferred_raw_bytes,
    size_t req_raw_bytes,
    int retry_count,
    bool salt_mismatch,
    size_t max_deferred_raw_bytes = kVisionMaxDeferredRawBytes,
    int max_retries = kVisionMaterializeMaxRetries);

// Thread-safe byte budget guarding deferred raw image/video bytes (default 128 MiB cap).
class VisionDeferredRawBudget {
public:
    explicit VisionDeferredRawBudget(size_t max_bytes = kVisionMaxDeferredRawBytes) noexcept
        : max_bytes_(max_bytes) {}

    bool try_acquire(size_t bytes) noexcept {
        if (bytes == 0) return true;
        size_t cur = used_.load(std::memory_order_relaxed);
        for (;;) {
            if (bytes > max_bytes_ || cur > max_bytes_ - bytes) return false;
            if (used_.compare_exchange_weak(cur, cur + bytes,
                                            std::memory_order_acq_rel,
                                            std::memory_order_relaxed)) {
                return true;
            }
        }
    }

    void release(size_t bytes) noexcept {
        if (bytes == 0) return;
        size_t cur = used_.load(std::memory_order_relaxed);
        for (;;) {
            const size_t next = (bytes >= cur) ? 0u : (cur - bytes);
            if (used_.compare_exchange_weak(cur, next,
                                            std::memory_order_acq_rel,
                                            std::memory_order_relaxed)) {
                return;
            }
        }
    }

    size_t used_bytes() const noexcept { return used_.load(std::memory_order_relaxed); }
    size_t max_bytes() const noexcept { return max_bytes_; }

private:
    const size_t max_bytes_;
    std::atomic<size_t> used_{0};
};

}  // namespace g2m
