// DeepSeek-V4.1-Flash Phase P9-2 / Phase 4A W2-W3: 512K-1M ShadowKV Host RAM Offload Store.
// Keeps win_kv + paged idx_k + bounded HBM hot-row cache resident in HBM, while storing compact MXFP4 cmp_kv
// (256 B E2M1 nibbles + 32 B E4M3FN scales = 288 B/row) in:
//   - Non-pinned read-only /dev/shm PrefixShmPool block views (4e zero-copy, NEVER map_host_pcie'd)
//   - On-demand 8192-row (2.25 MiB THP) chunked private tail buffers (capped at 24 GiB/rank)
// with O(1) clock-LRU eviction, O(1) decoupled host_slot_id swap, coalesced zero-copy PDMA H2D miss-fetch,
// dynamic high-end PrefillStage/SoloRegion tail borrowing, and bit-exact c_idxs remapping.
#pragma once

#include "g2m/direct_mme.hpp"
#include "g2m/host_kv_storage.hpp"
#include "g2m/kv_cache.hpp"
#include "g2m/numa_thread_pool.hpp"
#include "g2m/runtime.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <thread>
#include <vector>

namespace g2m {

struct HostKvStats {
    uint64_t total_lookups = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    uint64_t h2d_bytes = 0;
    uint64_t d2h_bytes = 0;
    uint64_t remap_calls = 0;
    uint64_t ingest_rows = 0;
};

// Phase 4A W0.2: per-(src 0..3 x layer_group 0..7) unique-row stats + 5-stage microsecond breakdown.
// Layer groups: 0=L2(s0), 1=L8(s1), 2=L14(s2), 3=L20(s3), 4=L24(s3), 5=L28(s3), 6=L32(s3), 7=L36(s3).
struct HostKvLayerGroupStats {
    uint64_t remap_calls = 0;
    uint64_t unique_hits = 0;
    uint64_t unique_misses = 0;
    uint64_t raw_lookups = 0;
    uint64_t raw_hits = 0;
    uint64_t h2d_kv_bytes = 0;

    double unique_hit_rate() const {
        const uint64_t tot = unique_hits + unique_misses;
        return (tot > 0) ? (double(unique_hits) / double(tot)) : 1.0;
    }
};

struct HostKvStatsV2 {
    static constexpr int kNumSrcs = 4;
    static constexpr int kNumLayerGroups = 8;
    static constexpr int kLayerIds[kNumLayerGroups] = {2, 8, 14, 20, 24, 28, 32, 36};
    static constexpr int kLayerSrcs[kNumLayerGroups] = {0, 1, 2, 3, 3, 3, 3, 3};

    std::array<HostKvLayerGroupStats, kNumSrcs> by_src{};
    std::array<HostKvLayerGroupStats, kNumLayerGroups> by_layer{};

    // 5-stage remap timing breakdown (microseconds) + ingest D2H timing
    uint64_t d2h_cidx_us = 0;
    uint64_t cpu_lookup_evict_us = 0;
    uint64_t cpu_gather_us = 0;
    uint64_t pdma_h2d_kv_us = 0;
    uint64_t h2d_cidx_remap_us = 0;
    uint64_t ingest_d2h_us = 0;
    uint64_t subbatch_overflow_count = 0;
    uint64_t stage_upgrades = 0;
    uint64_t stage_upload_us = 0;
    uint64_t stage_borrows = 0;
    uint64_t async_ingest_fallbacks = 0;
    uint64_t pcie_map_calls = 0;
    uint64_t pcie_map_2m_hits = 0;
    uint64_t pcie_map_4k_fallbacks = 0;
    uint64_t pcie_map_us = 0;

    uint64_t total_remap_5stage_us() const {
        return d2h_cidx_us + cpu_lookup_evict_us + cpu_gather_us + pdma_h2d_kv_us + h2d_cidx_remap_us;
    }
};

class HostKvOffloadStore {
public:
    HostKvOffloadStore();
    ~HostKvOffloadStore();

    HostKvOffloadStore(const HostKvOffloadStore&) = delete;
    HostKvOffloadStore& operator=(const HostKvOffloadStore&) = delete;

    void init(const Device& dev, DirectRuntime& rt, const CompressedKvCache& kv);
    bool enabled() const { return enabled_; }
    bool zero_copy_pdma_enabled() const { return stage_dev_va_ != 0ull; }
    bool zero_copy_cidx_enabled() const { return cidx_stage_dev_va_ != 0ull; }
    bool hugepage_prealloc_active() const { return prealloc_planned_bytes_ > 0; }
    size_t prealloc_planned_bytes() const { return prealloc_planned_bytes_; }
    uint64_t host_private_bytes() const { return host_private_bytes_; }
    uint64_t host_private_budget_bytes() const { return host_private_budget_bytes_; }
    void set_private_budget_bytes(uint64_t budget_bytes) noexcept {
        host_private_budget_bytes_ = budget_bytes;
    }
    size_t active_host_slabs() const { return slab_arena_.active_slabs(); }
    size_t mapped_host_slabs() const { return slab_arena_.mapped_slabs(); }
    int worker_thread_count() const;

    void reset(CompressedKvCache* kv = nullptr);
    void reset_slot(int slot, CompressedKvCache* kv = nullptr);
    // Phase 4A W4: Truncate valid_len & invalidate HBM row mappings >= valid_tokens (for ResumeParked rewind).
    void truncate_slot_valid_len(int slot, int valid_tokens);

    // Phase 4A Wave 3 (ICD-1 §4): O(1) decoupled host_slot_id swap (0 host RAM bytes copied).
    void swap_slots(int a, int b);

    // Phase 4A Wave 3 (4e): Attach/detach non-pinned read-only /dev/shm PrefixShmPool block views.
    void attach_shared_blocks(int src, int slot, std::vector<HostKvChunkStorage::SharedBlockView> views);
    void detach_shared_blocks(int slot);
    int shared_rows(int src, int slot) const;

    // Phase 4A W2/W3: Three-region HBM residency state machine (Decode / Solo / PrefillStage).
    // Returns true iff `slot` is now resident in `target` (may fall back to Decode if elastic tail borrow is full).
    bool ensure_slot_region(DirectRuntime& rt, const Stream& st, CompressedKvCache& kv,
                            int slot, KvHbmRegion target, int total_tokens_hint = 0, int active_slots = 1);
    KvHbmRegion slot_region(int slot) const;
    int stage_owner_slot() const { return stage_owner_slot_; }
    int solo_owner_slot() const { return solo_owner_slot_; }
    bool identity_resident(int src, int slot) const;
    // True when `slot` can execute linearly in SoloRegion through `end_pos` (0 wrap, 0 per-layer remap).
    bool solo_identity_resident_for(const CompressedKvCache& kv, int slot, int end_pos) const;

    // Mirror newly committed compact MXFP4 rows [logical_start .. logical_start + count) from HBM ring -> Host RAM.
    void ingest_contiguous(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                           int src, int slot, int logical_start, int count);

    // Returns true iff `submit_ingest_stage_async` can execute purely asynchronously via PCIe-mapped host VAs
    // without falling back to synchronous `ingest_contiguous` (which waits on `s.host_sob`).
    bool can_ingest_stage_async(DirectRuntime& rt, const CompressedKvCache& kv,
                                int src, int slot, int logical_start, int count);

    // Phase 4A W2/W3: Race-free async zero-copy D2H ingest directly from PrefillStage -> PCIe-mapped private chunks.
    // Returns host_sob credit count to drain via rt.wait_host_credits(...) (0 if synchronous fallback was used).
    uint32_t submit_ingest_stage_async(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                       int src, int slot, int logical_start, int count);

    // Phase 4B W1.2 (#2B): Coalesced single-shot async zero-copy D2H ingest for all 4 KV sources (s=0..3)
    // of C1 deferred commit. Returns host_sob credit count to drain via wait_host_credits(...) (0 if sync fallback).
    uint32_t submit_ingest_solo_async_all4(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                           int slot, int start_pos, int committed);

    // Mirror discrete newly committed positions (decode_step / dspark_commit) from HBM ring -> Host RAM.
    void ingest_positions(DirectRuntime& rt, const CompressedKvCache& kv,
                          int src, int slot, const int32_t* pos_arr, int count, int ratio);

    // Post-9C L5: Mirror explicit logical rows written at physical (lrow % hbm_cap) -> Host RAM (for C1 tree verify).
    void ingest_logical_rows(DirectRuntime& rt, const CompressedKvCache& kv,
                             int src, int slot, const int* lrows, int n_rows);

    // Post-9C L5: Hazard-free Host-RAM row relocation for C1 tree commit under host_offload=1 (0 PCIe, <1 us).
    // Snapshots all src_lrows[0..n_pairs-1], writes dst_lrows[0..n_pairs-1], invalidates modified & stale
    // HBM cache mappings, sets wrapped=true when n_pairs > 0, and sets valid_len = new_valid_len (if >= 0).
    void relocate_committed_rows(int src, int slot,
                                 const int* src_lrows, const int* dst_lrows,
                                 int n_pairs, int new_valid_len);

    // Ensure all top-512 selected logical rows in sc_.c_idxs [512, T] are resident in HBM hot-row cache,
    // fetch any misses from Host RAM via coalesced H2D DMA, and rewrite c_idxs with physical HBM row IDs.
    void sync_and_remap_c_idxs(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                               int src, const int* tok_slots, int T, uint64_t c_idxs_dev_addr,
                               int layer_id = -1);

    // Phase 4A W4.8 (E5-P0): 4c >64K batch async ingest + dual-buffer fence63 c_idxs remap.
    // Bookkeeping-only notification that an observed host/chain wait completed the last fence63 batch.
    void mark_fence63_drained() noexcept { fence63_state_.mark_drained(); }
    // Drain any still-in-flight fence63 H2D batch before reusing staging buffers via a synchronous path.
    void drain_pending_fence63(DirectRuntime& rt) {
        if (fence63_state_.any_in_flight()) {
            rt.drain_fence63_sync();
            fence63_state_.mark_drained();
        }
    }
    uint64_t fence63_sync_drains() const noexcept { return fence63_state_.sync_drains; }
    // Batched async zero-copy D2H ingest of newly committed decode/verify positions for all active slots.
    // pos_flat layout: pos_flat[b * k_ver + k] for b in [0, B_local), k in [0, k_ver).
    // Returns host_sob credits to drain via rt.wait_host_credits(...) (0 if fully synchronous fallback).
    uint32_t ingest_positions_batch_async(DirectRuntime& rt, const CompressedKvCache& kv, int src, int slot_base,
                                          const uint8_t* active_mask, const int32_t* pos_flat, int B_local,
                                          int k_ver, int ratio);
    // One-round-trip fence63 variant: waits batch-ingest D2H credits + c_idxs D2H credits in a single
    // wait_host_credits() and submits miss H2D + c_idxs remap H2D as ONE dual-buffer fence63 batch.
    void sync_and_remap_c_idxs_fence63(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                       int src, const int* tok_slots, int T, uint64_t c_idxs_dev_addr,
                                       int layer_id = -1, uint32_t prior_ingest_d2h_credits = 0u);

    // Non-throwing variant for large prefill batches (e.g. T=2048 SP4): caches logical c_idxs in Host RAM,
    // returns false WITHOUT mutating HBM cache tables if unique rows exceed hbm_cap (caller then invokes
    // remap_cached_subrange per attention sub-plan!).
    bool try_sync_and_remap_c_idxs(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                   int src, const int* tok_slots, int T, uint64_t c_idxs_dev_addr,
                                   int layer_id = -1);

    // Remap and fetch misses for tokens [tok_start .. tok_start + tok_count) from the cached logical c_idxs
    // populated by try_sync_and_remap_c_idxs, uploading physical IDs to c_idxs_dev_addr + tok_start * 512 * 4.
    void remap_cached_subrange(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                               int src, int kv_slot, int tok_start, int tok_count, uint64_t c_idxs_dev_addr,
                               int layer_id = -1);
    bool try_remap_cached_subrange(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                                   int src, int kv_slot, int tok_start, int tok_count, uint64_t c_idxs_dev_addr,
                                   int layer_id = -1, bool throw_on_overflow = false);

    // Ensure logical rows [0 .. count-1] are linearly resident at physical [0 .. count-1] (for non-sparse clen <= 512).
    void ensure_linear_prefix(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                              int src, int slot, int count);

    // Copy, snapshot, restore, and long-context bench seeding in Host RAM.
    void copy_slot(DirectRuntime& rt, const Stream& st, CompressedKvCache& kv,
                   int src_slot, int dst_slot, int seq_len);
    void snapshot_slot(int slot, int prefix_len, std::vector<uint8_t>& out) const;
    void restore_slot(DirectRuntime& rt, const Stream& st, CompressedKvCache& kv,
                      int slot, int prefix_len, const uint8_t* data, size_t bytes);
    // Block-level Radix prefix cache helpers (zero PCIe D2H/H2D for host-offloaded cmp_kv!).
    void read_rows(int s, int slot, int row_start, int row_count, uint8_t* dst_data, uint8_t* dst_sc) const;
    void write_rows(int s, int slot, int row_start, int row_count, const uint8_t* src_data, const uint8_t* src_sc);
    void finish_restore(DirectRuntime& rt, const Stream& st, CompressedKvCache& kv, int slot, int prefix_len);
    void seed_long_ctx(DirectRuntime& rt, const Stream& st, CompressedKvCache& kv,
                       int slot, int prefix_len, int target_pos);

    HostKvStats stats() const { return stats_; }
    HostKvStatsV2 stats_v2() const { return stats_v2_; }
    void record_stage_upgrade() { ++stats_v2_.stage_upgrades; }
    void reset_stats() { stats_ = {}; stats_v2_ = {}; }
    static constexpr size_t kIdxTopK = 512u;

    std::span<const int32_t> last_logical_cidxs() const {
        return {last_cidx_logical_ptr_, last_cidx_logical_elems_};
    }
    bool has_cached_logical_cidxs(int T) const noexcept {
        return last_cidx_logical_ptr_ != nullptr &&
               T > 0 &&
               last_cidx_logical_elems_ >= size_t(T) * kIdxTopK;
    }
    // Restore the cached logical c_idxs [T, 512] back to HBM using zero-copy cidx_stage_dev_va_ (0 SCAL host_pool alloc).
    void restore_last_logical_cidxs(DirectRuntime& rt, uint64_t c_idxs_dev_addr, int T) const;

private:
    struct SlotTable : HostKvSlotMeta {
        KvHbmRegion region = KvHbmRegion::Decode;
    };

    bool remap_range_impl(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                          int src, const int* tok_slots, int tok_start, int tok_count,
                          uint64_t c_idxs_dev_addr, bool throw_on_overflow, int layer_id,
                          bool use_fence63 = false);
    void release_stage_buffers();
    void reset_slot_to_decode_empty(int slot, CompressedKvCache* kv, bool keep_host_storage = false);
    void upload_linear_rows(DirectRuntime& rt, const Stream& st, const CompressedKvCache& kv,
                            int src, int slot, int count);
    void free_table_host(SlotTable& tbl);
    uint64_t map_pcie_tracked(DirectRuntime& rt, void* ptr, size_t bytes);

    int hid_of(int slot) const noexcept { return slot_to_hid_[size_t(slot)]; }
    SlotTable& table(int src, int slot) { return tables_[size_t(src) * size_t(max_slots_) + size_t(hid_of(slot))]; }
    const SlotTable& table(int src, int slot) const {
        return tables_[size_t(src) * size_t(max_slots_) + size_t(hid_of(slot))];
    }

    bool enabled_ = false;
    int max_slots_ = 0;
    int decode_hbm_cap_[4] = {0, 0, 0, 0};
    int stage_owner_slot_ = -1;
    int solo_owner_slot_ = -1;
    DirectRuntime* rt_ = nullptr;
    // Phase 6 W1.3 (P0-3): Must be declared BEFORE tables_ so slab_arena_ outlives all HostKvChunkStorage members!
    HostKvSlabArena slab_arena_;
    std::vector<int> slot_to_hid_;
    std::vector<SlotTable> tables_;
    uint64_t host_private_bytes_ = 0;
    uint64_t host_private_budget_bytes_ = HostKvChunkStorage::kDefaultPrivateBudgetBytes;
    // Phase 4A W1.2: 16 MiB pinned zero-copy PDMA KV staging buffer + 8 MiB pinned c_idxs dual buffer
    uint8_t* stage_raw_ = nullptr;
    size_t stage_raw_bytes_ = 0;
    bool stage_raw_mmap_ = false;
    uint64_t stage_dev_va_ = 0;
    uint8_t* cidx_stage_raw_ = nullptr;
    size_t cidx_stage_bytes_ = 0;
    bool cidx_stage_mmap_ = false;
    uint64_t cidx_stage_dev_va_ = 0;
    std::unique_ptr<HostBuffer> stage_buf_;  // fallback only if map_host_pcie returns 0
    std::unique_ptr<NumaThreadPool> pool_;
    std::atomic<bool> stop_prealloc_{false};
    std::thread prealloc_thr_;
    size_t prealloc_planned_bytes_ = 0;
    std::vector<int32_t> cidx_logical_;
    std::vector<int32_t> cidx_host_;
    using MissItem = HostKvMissItem;
    struct RunJob { int sl; int p0; size_t miss_beg; size_t run_n; size_t d_off; size_t s_off; };
    HostKvRemapScratch remap_scratch_;
    std::vector<MissItem> scratch_misses_;
    std::vector<RunJob> scratch_runs_;
    std::vector<DirectRuntime::PdmaDevVaXfer> scratch_zc_xfers_;
    std::vector<DirectRuntime::PdmaH2D> scratch_pdma_xfers_;
    HostKvFence63RingState fence63_state_{};  // Phase 4A W4.8 (E5-P0): dual-buffer fence63 state
    const int32_t* last_cidx_logical_ptr_ = nullptr;
    size_t last_cidx_logical_elems_ = 0;
    HostKvStats stats_{};
    HostKvStatsV2 stats_v2_{};
};

}  // namespace g2m
