// Phase 4A Wave 3: Unified Elastic 544 KiB Page Pool Geometry & Lowest-Bit Bitset Allocator (ICD-1).
// Pure C++20 core (zero SynapseAI dependency) so L0 CPU tests exercise the exact production allocator.
#pragma once

#include "g2m/expected.hpp"

#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace g2m {

struct KvGeometry {
    static constexpr int kNumSrcs = 4;
    static constexpr int kPageRows = 8192;
    static constexpr int kPageShift = 13;
    static constexpr int32_t kUnmappedPage = -1;
    static constexpr int kPageQuads = 2048;           // kPageRows / 4
    static constexpr int kMaxPages = 129;             // 129 * 8192 = 1,056,768 rows (covers 1M + 4096)
    static constexpr uint32_t kPageDataB = 524288u;   // 8192 * 64 B = 512 KiB
    static constexpr uint32_t kPageScB = 32768u;      // 8192 * 4 B  =  32 KiB
    static constexpr uint32_t kFrameB = 557056u;      // 544 KiB unified frame (256B aligned)
    static constexpr uint32_t kFrameI32Stride = kFrameB / 4u;  // 139,264 i32 elements
    // Gaudi2 TPC irf_32bit_compatibility=1 single-tensor byte ceiling (< 2^31 B = 2,147,483,648 B).
    static constexpr int kMaxSingleBankFrames = 3855; // 3855 * 557056 = 2,147,450,880 B < 2 GiB
    static constexpr int kMaxBitsetWords = 96;        // 96 * 64 = 6144 frames capacity
    static constexpr int kMaxBitsetFrames = kMaxBitsetWords * 64;
    static constexpr int kSoloRowsDefault = 16384;    // 4 * 16384 * 288 = 18,874,368 B -> 34 frames
    static constexpr int kSoloFramesDefault = 34;
    static constexpr int kSoloFrames = kSoloFramesDefault;
    static constexpr int kLookaheadRows = 512;        // proactive page lookahead before hitting boundary
    static constexpr uint64_t kSoloExpandCooldownMs = 500ull;  // CL-3 anti-thrashing cooldown (>16K Solo)

    static constexpr int ratio_of(int src) noexcept { return (src < 3) ? 2 : 1; }

    static constexpr int pages_for_rows(int rows) noexcept {
        if (rows <= 0) return 0;
        const int p = (rows + kPageRows - 1) / kPageRows;
        return (p > kMaxPages) ? kMaxPages : p;
    }

    // Total idx_k pages across all 4 sources (3x ratio-2 + 1x ratio-1) with +4 speculative/alignment margin.
    static constexpr int pages_for_tokens(int tokens) noexcept {
        if (tokens <= 0) return 0;
        const int r2 = (tokens + 1) / 2 + 4;
        const int r1 = tokens + 4;
        return 3 * pages_for_rows(r2) + pages_for_rows(r1);
    }

    static constexpr int align4k_rows(int rows) noexcept {
        const int r = (rows + 4095) & ~4095;
        return (r < 4096) ? 4096 : r;
    }

    static constexpr void stage_caps_for_tokens(int total_tokens, int& out_r2, int& out_r1) noexcept {
        if (total_tokens <= 0) {
            out_r2 = 0;
            out_r1 = 0;
            return;
        }
        out_r2 = align4k_rows((total_tokens + 1) / 2 + 4);
        out_r1 = align4k_rows(total_tokens + 4);
    }

    static constexpr uint64_t stage_bytes_for_tokens(int total_tokens) noexcept {
        int r2 = 0, r1 = 0;
        stage_caps_for_tokens(total_tokens, r2, r1);
        return (3ull * uint64_t(r2) + uint64_t(r1)) * 288ull;
    }

    static constexpr int stage_frames_for_tokens(int total_tokens) noexcept {
        const uint64_t bytes = stage_bytes_for_tokens(total_tokens);
        if (bytes == 0ull) return 0;
        return int((bytes + uint64_t(kFrameB) - 1ull) / uint64_t(kFrameB));
    }
    static constexpr int stage_frames_for(int total_tokens) noexcept {
        return stage_frames_for_tokens(total_tokens);
    }

    static constexpr int solo_frames_for_rows(int solo_rows) noexcept {
        if (solo_rows <= 0) return 0;
        const uint64_t bytes = 4ull * uint64_t(solo_rows) * 288ull;
        return int((bytes + uint64_t(kFrameB) - 1ull) / uint64_t(kFrameB));
    }

    // Maximum total prefill tokens whose full PrefillStage + idx_k pages fit inside `pool_frames`.
    static constexpr int max_stage_seq_for_frames(int pool_frames, int max_seq_cap) noexcept {
        if (pool_frames <= 0 || max_seq_cap <= 16384) return 0;
        if (stage_frames_for_tokens(max_seq_cap) + pages_for_tokens(max_seq_cap) <= pool_frames) {
            return max_seq_cap;
        }
        // Binary search on 4096-token granularity
        int lo = 0;
        int hi = max_seq_cap / 4096;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            const int tok = mid * 4096;
            if (stage_frames_for_tokens(tok) + pages_for_tokens(tok) <= pool_frames) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        const int best = lo * 4096;
        return (best > 16384) ? best : 0;
    }
};

// ICD-V2-3: Model-agnostic paged KV pool geometry configuration (zero SynapseAI dependency).
struct PagedKvPoolConfig {
    uint64_t frame_bytes = KvGeometry::kFrameB;
    uint32_t page_tokens = KvGeometry::kPageRows;
    uint32_t max_single_bank_frames = KvGeometry::kMaxSingleBankFrames;  // 0 = unbounded / multi-slice
    uint32_t num_srcs = KvGeometry::kNumSrcs;
    std::array<uint32_t, 16> ratio_per_src = {2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    uint32_t max_pages_per_slot = KvGeometry::kMaxPages;

    static constexpr PagedKvPoolConfig compressed_default() noexcept {
        return PagedKvPoolConfig{};
    }

    static constexpr PagedKvPoolConfig block_256(uint32_t num_layers,
                                                 uint64_t bytes_per_token_per_layer,
                                                 uint32_t max_seq_len) noexcept {
        PagedKvPoolConfig c{};
        c.page_tokens = 256u;
        c.frame_bytes = 256ull * bytes_per_token_per_layer * uint64_t(num_layers);
        c.max_single_bank_frames = 0u;
        c.num_srcs = num_layers;
        for (auto& r : c.ratio_per_src) r = 1u;
        c.max_pages_per_slot = (max_seq_len + 255u) / 256u;
        return c;
    }

    static constexpr PagedKvPoolConfig block_256(uint32_t num_layers,
                                                 uint32_t head_dim,
                                                 uint32_t index_head_dim,
                                                 uint32_t max_seq_len) noexcept {
        const uint64_t bpt = uint64_t(head_dim) * 2ull + uint64_t(head_dim) * 2ull + uint64_t(index_head_dim) * 2ull;
        return block_256(num_layers, bpt, max_seq_len);
    }
};

enum class FrameKind : uint8_t {
    Free = 0,
    IdxPage = 1,
    Solo = 2,
    PrefillStage = 3,
};

struct FrameOwner {
    FrameKind kind = FrameKind::Free;
    int8_t src = -1;
    int16_t slot = -1;
    int16_t page_idx = -1;
};

struct FrameEvacMove {
    int src_frame = -1;
    int dst_frame = -1;
    int8_t src = -1;
    int16_t slot = -1;
    int16_t page_idx = -1;
};

struct SharedIdxPageKey {
    uint64_t hash_hi = 0;
    uint64_t hash_lo = 0;
    int8_t src = -1;
    int16_t page_idx = -1;
    bool valid() const noexcept { return src >= 0 && page_idx >= 0 && (hash_hi != 0 || hash_lo != 0); }
    bool operator==(const SharedIdxPageKey& o) const noexcept {
        return hash_hi == o.hash_hi && hash_lo == o.hash_lo && src == o.src && page_idx == o.page_idx;
    }
};

struct SharedIdxPageKeyHash {
    size_t operator()(const SharedIdxPageKey& k) const noexcept {
        uint64_t h = k.hash_hi ^ (k.hash_lo * 0x9e3779b97f4a7c15ull);
        h ^= (uint64_t(uint8_t(k.src)) << 56) ^ (uint64_t(uint16_t(k.page_idx)) << 40);
        h ^= (h >> 33);
        h *= 0xff51afd7ed558ccdull;
        h ^= (h >> 33);
        return size_t(h);
    }
};

enum class CowSplitStatus : uint8_t {
    ExclusiveNoOp = 0,
    UnregisteredNoCopy = 1,
    SplitCopied = 2,
    OutOfFrames = 3,
};

struct PagePoolStats {
    int total_frames = 0;
    int free_frames = 0;
    int used_idx_frames = 0;
    int solo_frames = 0;
    int stage_frames = 0;
    int reserved_pages = 0;
    int low_watermark = 0;
    int shared_page_refs = 0;
    uint64_t total_allocs = 0;
    uint64_t total_frees = 0;
    uint64_t total_evac_moves = 0;
    uint64_t solo_borrows = 0;
    uint64_t stage_borrows = 0;
    uint64_t stage_borrow_denials = 0;
    uint64_t solo_cooldown_denials = 0;
    uint64_t cow_shares = 0;
    uint64_t cow_splits = 0;
};

// Pure-CPU lowest-bit bitset frame allocator + 2D page-table manager + elastic high-end tail borrower.
// Enforces:
//   - Single-bank 32-bit AGU ceiling (`num_frames <= 3855` unless multi-bank opted in, hard cap 6144).
//   - Poison sentinel `-1` for all unmapped page-table entries.
//   - Lowest-bit `std::countr_zero` packing so high-end contiguous tail stays collision-free (~0 evac moves).
//   - CL-3 anti-thrashing: SoloRegion > 16K cooldown (500 ms) & timeout-remap concurrency cap (<= 1).
class IdxPageAllocator {
public:
    IdxPageAllocator() = default;

    void init(int n_phys_slots, int num_frames, uint64_t pool_base_addr = 0ull,
              bool enforce_single_bank = true, int32_t sink_frame = -1);
    void reset();

    static constexpr PagedKvPoolConfig config() noexcept { return PagedKvPoolConfig::compressed_default(); }
    bool initialized() const noexcept { return num_frames_ > 0 && n_phys_slots_ > 0; }
    int n_phys_slots() const noexcept { return n_phys_slots_; }
    int num_frames() const noexcept { return num_frames_; }
    int32_t sink_frame() const noexcept { return sink_frame_; }
    bool has_sink_frame() const noexcept { return initialized() && sink_frame_ >= num_frames_; }
    bool is_sink_frame(int32_t phys_pg) const noexcept { return has_sink_frame() && phys_pg == sink_frame_; }
    bool slot_has_sink_pages(int slot) const noexcept;
    uint64_t pool_base_addr() const noexcept { return pool_base_addr_; }
    uint64_t pool_bytes() const noexcept { return uint64_t(num_frames_) * uint64_t(KvGeometry::kFrameB); }

    uint64_t frame_data_off(int phys_pg) const noexcept {
        return uint64_t(phys_pg) * uint64_t(KvGeometry::kFrameB);
    }
    uint64_t frame_sc_off(int phys_pg) const noexcept {
        return frame_data_off(phys_pg) + uint64_t(KvGeometry::kPageDataB);
    }
    uint64_t frame_data_addr(int phys_pg) const noexcept {
        return pool_base_addr_ + frame_data_off(phys_pg);
    }
    uint64_t frame_sc_addr(int phys_pg) const noexcept {
        return pool_base_addr_ + frame_sc_off(phys_pg);
    }

    // Page-table lookup & host array views (layout per src: [n_phys_slots, 129] row-major i32, dim0=129 fastest).
    [[nodiscard]] int32_t page_of(int src, int slot, int logical_pg) const noexcept;
    const int32_t* pt_host_src(int src) const noexcept {
        return pt_host_.data() + size_t(src) * size_t(n_phys_slots_) * size_t(KvGeometry::kMaxPages);
    }
    const int32_t* pt_host_slot(int src, int slot) const noexcept {
        return pt_host_src(src) + size_t(slot) * size_t(KvGeometry::kMaxPages);
    }
    size_t pt_src_bytes() const noexcept {
        return size_t(n_phys_slots_) * size_t(KvGeometry::kMaxPages) * sizeof(int32_t);
    }

    // 4b admission page reservation (accounts for logical commitment before all pages are faulted in).
    [[nodiscard]] bool can_reserve(int pages) const noexcept;
    [[nodiscard]] bool reserve_slot(int slot, int total_tokens) noexcept;
    [[nodiscard]] bool reserve(int slot, int total_tokens) noexcept { return reserve_slot(slot, total_tokens); }
    [[nodiscard]] bool reserve_pages(int slot, int pages) noexcept;
    void release_reservation(int slot) noexcept;
    int reserved_pages_of(int slot) const noexcept;
    int total_reserved_pages() const noexcept { return total_reserved_pages_; }
    // Free frames available for NEW admission (accounts for unmapped reserved pages of active requests).
    int admission_free_pages() const noexcept;
    // Unmapped reserved idx_k pages across all slots (optionally excluding `exclude_slot`).
    int unmapped_reserved_pages(int exclude_slot = -1) const noexcept;
    // Exact increase in `admission_free_pages()` if `slot` were released right now
    // (accounts for both unmapped reservation and exclusive refcnt==1 vs shared CoW refcnt>1 frames).
    int freed_admission_pages_on_release(int slot) const noexcept;

    // Fault in lowest-bit physical frames for (src, slot) covering logical rows [0 .. rows_hi).
    // Returns true on success; appends any newly allocated physical frame IDs to `out_new_frames`
    // and marks dirty (src, slot) pairs so device page tables can be uploaded in one scatter DMA.
    [[nodiscard]] bool ensure_mapped_src(int src, int slot, int rows_hi,
                           std::vector<int>* out_new_frames = nullptr,
                           std::vector<std::pair<int, int>>* out_dirty_slots = nullptr);
    [[nodiscard]] bool ensure_mapped_for_tokens(int slot, int tokens,
                                  std::vector<int>* out_new_frames = nullptr,
                                  std::vector<std::pair<int, int>>* out_dirty_slots = nullptr);
    // Map unmapped page-table entries for a discardable multi-DP dummy slot to the dedicated
    // hidden sink frame (0 user frames allocated, safe even at 100% user pool utilization).
    bool map_slot_to_sink_for_tokens(int slot, int tokens,
                                     std::vector<std::pair<int, int>>* out_dirty_slots = nullptr);

    // Release all mapped idx_k frames + reservation for `slot`, poisoning its page-table rows to -1.
    // Appends freed physical frame IDs to `out_freed_frames`.
    void release_slot(int slot,
                      std::vector<int>* out_freed_frames = nullptr,
                      std::vector<std::pair<int, int>>* out_dirty_slots = nullptr);

    // O(1) slot swap: exchanges page-table rows, reverse owners, and reservations for `a` and `b`.
    void swap_slots(int a, int b, std::vector<std::pair<int, int>>* out_dirty_slots = nullptr);

    // Phase 6 W2.1 (Topic 2A): Full-page (8192-key) read-only CoW reference counting & content-key sharing.
    uint16_t refcnt_of(int phys_pg) const noexcept {
        return (phys_pg >= 0 && phys_pg < num_frames_) ? page_refcnt_[size_t(phys_pg)] : 0u;
    }
    bool is_page_shared(int src, int slot, int logical_pg) const noexcept {
        const int32_t p = page_of(src, slot, logical_pg);
        return (p >= 0 && p < num_frames_) ? (page_refcnt_[size_t(p)] > 1u) : false;
    }
    bool needs_cow_on_write(int src, int slot, int logical_pg) const noexcept {
        const int32_t p = page_of(src, slot, logical_pg);
        if (p < 0 || p >= num_frames_) return false;
        return page_refcnt_[size_t(p)] > 1u || frame_shared_key_[size_t(p)].valid();
    }
    int shared_page_refs() const noexcept { return shared_page_refs_; }
    size_t shared_key_count() const noexcept { return shared_key_map_.size(); }

    // Register an already-mapped full frozen page under content key `key` so subsequent Radix restores share it.
    bool register_shared_page(int src, int slot, int logical_pg, const SharedIdxPageKey& key);
    // Attach `dst_slot`'s (src, logical_pg) to an existing resident frame matching `key` (0 alloc, 0 copy).
    bool try_attach_shared_page(int src, int dst_slot, int logical_pg, const SharedIdxPageKey& key,
                                std::vector<std::pair<int, int>>* out_dirty_slots = nullptr);
    // Share `src_slot`'s already-mapped full frozen page directly with `dst_slot` (0 alloc, 0 copy).
    bool share_page_from(int src, int src_slot, int dst_slot, int logical_pg,
                         std::vector<std::pair<int, int>>* out_dirty_slots = nullptr);
    // CoW before write: if refcnt > 1, allocates a fresh private frame `out_dst_phys` (caller performs 544 KiB D2D copy
    // from `out_src_phys` -> `out_dst_phys`); if refcnt == 1 and registered as frozen shared key, unregisters with 0 copy.
    CowSplitStatus cow_split_page(int src, int slot, int logical_pg,
                                  int& out_src_phys, int& out_dst_phys,
                                  std::vector<std::pair<int, int>>* out_dirty_slots = nullptr);

    // High-end contiguous borrowing (SoloRegion anchored at [P - solo_frames .. P),
    // PrefillStage anchored immediately below Solo or at [P - stage_frames .. P)).
    // On collision with low idx_k pages, plans D2D evacuations into lowest free frames below `out_start_frame`
    // and populates `out_moves` + `out_dirty_slots` (atomic: fails cleanly with zero mutation if insufficient space).
    bool borrow_solo(int solo_frames, uint64_t now_ms, int active_slots,
                     int& out_start_frame,
                     std::vector<FrameEvacMove>& out_moves,
                     std::vector<std::pair<int, int>>& out_dirty_slots);
    void release_solo(uint64_t now_ms);

    bool borrow_stage(int stage_frames,
                      int& out_start_frame,
                      std::vector<FrameEvacMove>& out_moves,
                      std::vector<std::pair<int, int>>& out_dirty_slots,
                      int reserve_headroom_frames = 0);
    void release_stage();

    bool solo_leased() const noexcept { return solo_leased_; }
    bool can_borrow_solo_now(int solo_frames, uint64_t now_ms, int active_slots) const noexcept {
        if (solo_leased_) return true;
        if (!initialized() || solo_frames <= 0 || solo_frames > num_frames_) return false;
        if (active_slots > 1 || stage_leased_) return false;
        // ICD-3 CL-3: 500 ms idle cooldown applies to SoloRegion expansion (> 16K = kSoloFramesDefault),
        // NOT base 16K SoloRegion (so back-to-back C=1 requests never thrash onto B1 non-ZB fallback).
        if (solo_frames > KvGeometry::kSoloFramesDefault && has_solo_release_ts_ &&
            now_ms >= last_solo_release_ms_ &&
            (now_ms - last_solo_release_ms_) < KvGeometry::kSoloExpandCooldownMs) {
            return false;
        }
        return free_frames_ >= solo_frames;
    }
    int solo_start_frame() const noexcept { return solo_start_frame_; }
    int solo_frames() const noexcept { return solo_frames_; }
    bool stage_leased() const noexcept { return stage_leased_; }
    int stage_start_frame() const noexcept { return stage_start_frame_; }
    int stage_frames() const noexcept { return stage_frames_; }

    // Frame dirty-scale tracking (marks frames touched by Solo/PrefillStage/released idx_k so scale slice is zeroed before reuse).
    bool is_frame_sc_dirty(int phys_pg) const noexcept {
        return (phys_pg >= 0 && phys_pg < num_frames_) ? (frame_sc_dirty_[size_t(phys_pg)] != 0u) : false;
    }
    void clear_frame_sc_dirty(int phys_pg) noexcept {
        if (phys_pg >= 0 && phys_pg < num_frames_) frame_sc_dirty_[size_t(phys_pg)] = 0u;
    }

    // CL-3 timeout-remap concurrency cap (<= 1 inflight globally per rank).
    bool try_begin_timeout_remap() noexcept;
    void end_timeout_remap() noexcept;
    int timeout_remap_inflight() const noexcept { return timeout_remap_inflight_; }

    // Verify all internal invariants (for unit tests & debug audits).
    bool check_invariants() const noexcept;
    PagePoolStats stats() const noexcept;
    int mapped_pages_of(int slot) const noexcept;
    int free_frames() const noexcept { return free_frames_; }
    int low_watermark() const noexcept { return low_watermark_; }
    uint32_t frame_gen(int phys_pg) const noexcept {
        return (phys_pg >= 0 && phys_pg < num_frames_) ? frame_gen_[size_t(phys_pg)] : 0u;
    }
    // Single write-barrier hook (P0-8): bump frame_gen on all exclusive mapped frames overlapping
    // token range [tok_lo, tok_hi) across all 4 idx_k sources so downstream sidecar caches
    // (e.g. Route 1C unpacked FP8 pages) automatically invalidate on any in-place overwrite
    // while leaving earlier immutable full pages untouched (100% cache hit on append-only decode).
    void bump_frame_gen_for_tokens(int slot, int tok_lo, int tok_hi) noexcept;
    const FrameOwner& owner_of(int phys_pg) const noexcept { return owners_[size_t(phys_pg)]; }

private:
    bool is_bit_free(int p) const noexcept {
        return ((free_bits_[size_t(p >> 6)] >> (p & 63)) & 1ull) != 0ull;
    }
    void set_bit_free(int p) noexcept {
        free_bits_[size_t(p >> 6)] |= (1ull << (p & 63));
    }
    void clear_bit_free(int p) noexcept {
        free_bits_[size_t(p >> 6)] &= ~(1ull << (p & 63));
    }
    int alloc_lowest_below(int limit) noexcept;
    int count_free_below(int limit) const noexcept;
    void recompute_low_watermark() noexcept;
    void mark_dirty_unique(std::vector<std::pair<int, int>>* out_dirty, int src, int slot) const;
    int find_any_slot_for_frame(int src, int logical_pg, int phys_pg, int exclude_slot) const noexcept;
    void unregister_frame_key(int phys_pg) noexcept;
    void unmap_single_page_ref(int src, int slot, int logical_pg,
                               std::vector<int>* out_freed_frames,
                               bool& wm_dirty);
    bool borrow_high_range(FrameKind kind, int f_beg, int f_end,
                           std::vector<FrameEvacMove>& out_moves,
                           std::vector<std::pair<int, int>>& out_dirty_slots);
    void release_high_range(FrameKind kind, int f_beg, int f_end);

    int32_t& pt_ref(int src, int slot, int pg) noexcept {
        return pt_host_[(size_t(src) * size_t(n_phys_slots_) + size_t(slot)) * size_t(KvGeometry::kMaxPages) +
                        size_t(pg)];
    }
    int32_t pt_val(int src, int slot, int pg) const noexcept {
        return pt_host_[(size_t(src) * size_t(n_phys_slots_) + size_t(slot)) * size_t(KvGeometry::kMaxPages) +
                        size_t(pg)];
    }

    int n_phys_slots_ = 0;
    int num_frames_ = 0;
    int32_t sink_frame_ = -1;
    int n_words_ = 0;
    uint64_t pool_base_addr_ = 0;
    std::array<uint64_t, KvGeometry::kMaxBitsetWords> free_bits_{};
    std::vector<FrameOwner> owners_;
    std::vector<uint16_t> page_refcnt_;
    std::vector<SharedIdxPageKey> frame_shared_key_;
    std::unordered_map<SharedIdxPageKey, int, SharedIdxPageKeyHash> shared_key_map_;
    std::vector<uint8_t> frame_sc_dirty_;
    std::vector<uint32_t> frame_gen_;
    std::vector<int32_t> pt_host_;
    std::vector<int> mapped_per_slot_;
    std::vector<int> reserved_per_slot_;

    int free_frames_ = 0;
    int used_idx_frames_ = 0;
    int total_reserved_pages_ = 0;
    int low_watermark_ = 0;
    int shared_page_refs_ = 0;

    bool solo_leased_ = false;
    int solo_start_frame_ = 0;
    int solo_frames_ = 0;
    uint64_t last_solo_release_ms_ = 0;
    bool has_solo_release_ts_ = false;

    bool stage_leased_ = false;
    int stage_start_frame_ = 0;
    int stage_frames_ = 0;

    int timeout_remap_inflight_ = 0;

    uint64_t total_allocs_ = 0;
    uint64_t total_frees_ = 0;
    uint64_t total_evac_moves_ = 0;
    uint64_t solo_borrows_ = 0;
    uint64_t stage_borrows_ = 0;
    uint64_t stage_borrow_denials_ = 0;
    uint64_t solo_cooldown_denials_ = 0;
    uint64_t cow_shares_ = 0;
    uint64_t cow_splits_ = 0;
};

// Pure-CPU dynamic contiguous block-extent allocator (zero SynapseAI dependency).
// Manages [0 .. total_blocks) fixed-size `page_tokens` frames shared across `num_slots` sequences
// with best-fit placement, in-place right expansion, and mathematically overlap-free zero-scratch
// compaction up to 100% pool utilization.
class PagedKvBlockPool {
public:
    struct BlockMove {
        uint32_t slot = 0;
        uint32_t old_start_block = 0;
        uint32_t new_start_block = 0;
        uint32_t num_blocks = 0;
    };

    struct SlotExtent {
        uint32_t start_block = 0;
        uint32_t num_blocks = 0;
        uint32_t reserved_blocks = 0;
    };

    struct GrowPlan {
        bool ok = false;
        bool moved = false;
        bool in_place = false;
        uint32_t old_start = 0;
        uint32_t old_blocks = 0;
        uint32_t new_start = 0;
        uint32_t new_blocks = 0;
        std::vector<BlockMove> compact_moves;
    };

    PagedKvBlockPool() = default;

    void init(const PagedKvPoolConfig& cfg, uint32_t num_slots, uint32_t total_blocks, uint64_t pool_base_addr = 0ull);
    void reset();

    bool initialized() const noexcept { return total_blocks_ > 0u && num_slots_ > 0u && cfg_.page_tokens > 0u; }
    const PagedKvPoolConfig& config() const noexcept { return cfg_; }
    uint32_t num_slots() const noexcept { return num_slots_; }
    uint32_t total_blocks() const noexcept { return total_blocks_; }
    uint32_t used_blocks() const noexcept { return used_blocks_; }
    uint32_t free_blocks() const noexcept { return free_blocks_; }
    uint32_t reserved_blocks() const noexcept { return reserved_blocks_; }
    uint32_t admission_free_blocks() const noexcept;
    uint64_t pool_base_addr() const noexcept { return pool_base_addr_; }
    uint64_t pool_bytes() const noexcept { return uint64_t(total_blocks_) * cfg_.frame_bytes; }

    SlotExtent slot_extent(uint32_t slot) const noexcept;
    uint32_t slot_capacity_tokens(uint32_t slot) const noexcept;
    uint64_t slot_base_addr(uint32_t slot) const noexcept;
    uint32_t blocks_for_tokens(uint32_t tokens) const noexcept;

    [[nodiscard]] bool plan_ensure_slot(uint32_t slot, uint32_t min_tokens, uint32_t granularity_blocks, GrowPlan& out_plan) const;
    [[nodiscard]] Expected<GrowPlan, Error> try_plan_ensure_slot(
        uint32_t slot, uint32_t min_tokens, uint32_t granularity_blocks = 1u) const {
        if (!initialized()) {
            return Unexpected(make_error(ErrCode::KvState, "PagedKvBlockPool not initialized"));
        }
        if (slot >= num_slots_) {
            return Unexpected(make_error(ErrCode::OutOfBounds, "PagedKvBlockPool slot out of range"));
        }
        if (cfg_.max_pages_per_slot > 0u && blocks_for_tokens(min_tokens) > cfg_.max_pages_per_slot) {
            return Unexpected(make_error(ErrCode::InvalidArg, "PagedKvBlockPool min_tokens exceeds max_pages_per_slot"));
        }
        GrowPlan plan{};
        if (!plan_ensure_slot(slot, min_tokens, granularity_blocks, plan)) {
            return Unexpected(make_error(ErrCode::KvExhausted, "PagedKvBlockPool insufficient blocks"));
        }
        return plan;
    }
    void commit_grow(uint32_t slot, const GrowPlan& plan);
    void release_slot(uint32_t slot);

    [[nodiscard]] bool can_reserve(uint32_t slot, uint32_t total_tokens) const noexcept;
    [[nodiscard]] bool reserve_slot(uint32_t slot, uint32_t total_tokens) noexcept;
    void release_reservation(uint32_t slot) noexcept;

    bool check_invariants() const noexcept;

private:
    struct FreeExtent {
        uint32_t start = 0;
        uint32_t len = 0;
    };

    void rebuild_free_list() noexcept;

    PagedKvPoolConfig cfg_{};
    uint32_t num_slots_ = 0u;
    uint32_t total_blocks_ = 0u;
    uint64_t pool_base_addr_ = 0ull;
    std::vector<SlotExtent> slots_;
    std::vector<FreeExtent> free_list_;
    uint32_t used_blocks_ = 0u;
    uint32_t free_blocks_ = 0u;
    uint32_t reserved_blocks_ = 0u;
};

}  // namespace g2m
