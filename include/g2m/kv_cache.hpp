// DeepSeek-V4.1-Flash CSA2 RoPE tables and per-stream KV / Compressor / Indexer HBM cache arena.
#pragma once

#include "g2m/compact_kv_codec.hpp"
#include "g2m/expected.hpp"
#include "g2m/kv_pages.hpp"
#include "g2m/runtime.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace g2m {

class DirectRuntime;
class DirectPlan;
class StageLease;
class SoloLease;

// Phase 4A W2/W3: Three-region compressed-KV HBM residency modes.
// In Wave 3 paged mode, Solo and PrefillStage are dynamically tail-borrowed from IdxPagePool (0 static HBM).
enum class KvHbmRegion : uint8_t {
    Decode = 0,        // Per-slot compact decode pool (default R_dec=4096 rows/slot)
    Solo = 1,          // Single-slot 16384-row C1 linear/tree region (18.00 MiB, 34 high frames in W3)
    PrefillStage = 2,  // Single-slot full-resident prefill staging pool (up to 1M in W3 via tail borrow)
};

// Precomputed zero-shuffle RoPE tables on device:
//   When half_width=true (G2M_ROPE_HALF=1, default):
//     cos_win, sin_win: f32 [max_pos, 32] (active 32 RoPE complex pairs; saves 512 MiB @ 1M!)
//     cos_cmp, sin_cmp: f32 [max_pos, 32] (theta=160000, YaRN orig=65536 factor=16 beta_fast=32 beta_slow=1)
//   When half_width=false (G2M_ROPE_HALF=0):
//     f32 [max_pos, 64] (lanes 0..31 = 1.0/0.0, lanes 32..63 = cos/sin)
//   When use_2d=true (G2M_ROPE_2D=1, default when max_seq_len > 2048):
//     2D angle-addition decomposition f32 [dim0, d1, 2] (~1 MiB total up to 1M+ ctx, saving 255-511 MiB!).
struct RopeTables {
    int max_pos = 0;
    uint32_t dim0 = 64;
    uint32_t dim1 = 0;
    uint32_t dim2 = 1;
    bool decomposed_2d = false;
    std::unique_ptr<DeviceBuffer> cos_win;
    std::unique_ptr<DeviceBuffer> sin_win;
    std::unique_ptr<DeviceBuffer> cos_cmp;
    std::unique_ptr<DeviceBuffer> sin_cmp;

    void init(const Device& dev, const Stream& st, int max_seq_len, bool half_width = true, bool use_2d = false);
};
using Dsv41RopeTables = RopeTables;

// Phase 4A Wave 3: Device-backed unified 544 KiB elastic page pool (ICD-1).
// Owns its own DeviceBuffer pair (pool_arena_ for frames, pt_arena_ for 4x [129, N_phys] page tables),
// allocated post-EP-upload so live HBM free floor >= 1.50 GiB (D2) is guaranteed by construction.
class IdxPagePool {
public:
    IdxPagePool();
    ~IdxPagePool();

    void init(const Device& dev, const Stream& st, int n_phys_slots, int num_frames,
              bool reserve_dummy_sink = false);
    void reset(const Stream& st, DirectRuntime* rt = nullptr, uint64_t zero_u8_kern = 0ull);

    bool active() const noexcept { return pool_arena_ != nullptr && alloc_.initialized(); }
    int num_frames() const noexcept { return alloc_.num_frames(); }
    int total_frames() const noexcept { return num_frames(); }
    bool has_sink_frame() const noexcept { return active() && alloc_.has_sink_frame(); }
    int n_phys_slots() const noexcept { return alloc_.n_phys_slots(); }
    uint64_t base_addr() const noexcept { return pool_arena_ ? pool_arena_->address() : 0ull; }
    uint64_t pool_base_addr() const noexcept { return base_addr(); }
    uint64_t sc_base_addr() const noexcept { return base_addr() + uint64_t(KvGeometry::kPageDataB); }
    uint64_t pool_sc_base_addr() const noexcept { return sc_base_addr(); }
    uint64_t pt_dev_addr(int s) const noexcept { return (s >= 0 && s < 4) ? pt_dev_addrs_[size_t(s)] : 0ull; }
    const DeviceBuffer& buffer() const { return *pool_arena_; }
    const DeviceBuffer& pt_buffer() const { return *pt_arena_; }
    uint64_t pool_bytes() const noexcept { return pool_arena_ ? pool_arena_->size() : 0ull; }
    uint64_t pt_bytes() const noexcept { return pt_arena_ ? pt_arena_->size() : 0ull; }
    uint64_t total_device_bytes() const noexcept { return pool_bytes() + pt_bytes(); }

    [[nodiscard]] int32_t page_of(int s, int slot, int pg) const noexcept { return alloc_.page_of(s, slot, pg); }
    [[nodiscard]] int32_t phys_frame(int s, int slot, int pg) const noexcept { return page_of(s, slot, pg); }
    [[nodiscard]] bool reserve(int slot, int total_tokens) noexcept { return alloc_.reserve_slot(slot, total_tokens); }
    int admission_free_pages() const noexcept { return alloc_.admission_free_pages(); }
    uint64_t frame_data_off(int phys_pg) const noexcept { return alloc_.frame_data_off(phys_pg); }
    uint64_t frame_sc_off(int phys_pg) const noexcept { return alloc_.frame_sc_off(phys_pg); }
    uint64_t frame_data_addr(int phys_pg) const noexcept { return alloc_.frame_data_addr(phys_pg); }
    uint64_t frame_sc_addr(int phys_pg) const noexcept { return alloc_.frame_sc_addr(phys_pg); }

    const IdxPageAllocator& allocator() const noexcept { return alloc_; }
    IdxPageAllocator& allocator_mut() noexcept { return alloc_; }
    PagePoolStats stats() const noexcept { return alloc_.stats(); }

    [[nodiscard]] bool try_ensure_mapped_for_tokens(DirectRuntime& rt, const Stream& st, int slot, int tokens);
    [[nodiscard]] bool ensure_mapped_for_tokens(DirectRuntime& rt, const Stream& st, int slot, int tokens);
    bool map_slot_to_sink_for_tokens(DirectRuntime& rt, int slot, int tokens);
    [[nodiscard]] bool try_ensure_mapped_src(DirectRuntime& rt, const Stream& st, int src, int slot, int rows_hi);
    void ensure_mapped_src(DirectRuntime& rt, const Stream& st, int src, int slot, int rows_hi);

    void release_slot(DirectRuntime* rt, const Stream& st, int slot);
    void release(DirectRuntime& rt, const Stream& st, int slot) { release_slot(&rt, st, slot); }
    void swap_slots(DirectRuntime& rt, int a, int b);
    bool copy_slot_pages(DirectRuntime& rt, const Stream& st, int src_slot, int dst_slot, int seq_len);

    // Phase 6 W2.1 (Topic 2A): Full-page (8192-key) CoW shared prefix helpers.
    bool register_shared_page(int src, int slot, int logical_pg, const SharedIdxPageKey& key) {
        return active() ? alloc_.register_shared_page(src, slot, logical_pg, key) : false;
    }
    bool try_attach_shared_page(DirectRuntime& rt, int src, int dst_slot, int logical_pg,
                                const SharedIdxPageKey& key,
                                std::vector<std::pair<int, int>>* batch_dirty = nullptr);
    void flush_dirty_pt(DirectRuntime& rt, const std::vector<std::pair<int, int>>& dirty) {
        sync_dirty_pt(rt, dirty);
    }
    [[nodiscard]] bool cow_ensure_writable_tokens(DirectRuntime& rt, const Stream& st, int slot, int tok_lo, int tok_hi);

    [[nodiscard]] bool borrow_solo(DirectRuntime& rt, const Stream& st, int solo_frames, int active_slots, uint64_t& out_base_addr);
    void release_solo();
    [[nodiscard]] bool borrow_stage(DirectRuntime& rt, const Stream& st, int stage_frames, uint64_t& out_base_addr,
                      int reserve_headroom_frames = 0);
    void release_stage();

    void sync_all_pt(const Stream& st);
    bool can_borrow_solo_now(int solo_frames, int active_slots = 1) const noexcept {
        const uint64_t now_ms = uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
        return alloc_.can_borrow_solo_now(solo_frames, now_ms, active_slots);
    }

private:
    void zero_dirty_frames_and_sync_pt(DirectRuntime& rt, const Stream& st,
                                       const std::vector<int>& new_frames,
                                       const std::vector<std::pair<int, int>>& dirty);
    void sync_dirty_pt(DirectRuntime& rt, const std::vector<std::pair<int, int>>& dirty);
    void execute_evac_and_sync_pt(DirectRuntime& rt, const Stream& st,
                                  const std::vector<FrameEvacMove>& moves,
                                  const std::vector<std::pair<int, int>>& dirty);

    const Device* dev_ = nullptr;
    IdxPageAllocator alloc_;
    std::unique_ptr<DeviceBuffer> pool_arena_;
    std::unique_ptr<DeviceBuffer> pt_arena_;
    uint64_t pt_dev_addrs_[4]{};
    uint64_t pt_src_stride_bytes_ = 0;
    std::unique_ptr<DirectPlan> reset_pool_plan_;
};

// Multi-slot CSA2 KV state in HBM (supports up to max_slots concurrent local sequences per card):
//   - 40 layers of sliding-window KV ring [max_slots, 256, 512] BF16 (or compact SWA)
//   - 4 compressed KV caches (kv_source_layers 2, 8, 14, 20): [max_slots, hbm_cmp, 512] BF16 or compact MXFP4
//   - 4 indexer K caches (kv_source_layers 2, 8, 14, 20): static [max_slots, max_cmp, 128] OR Wave 3 IdxPagePool
//   - 3 ratio-2 compressor rolling states (layers 2, 8, 14): kv_state [max_slots, 2, 512] F32 + sc_state [max_slots, 2, 512] F32
struct CompressedKvCache {
    static constexpr int kNumLayers = 40;
    static constexpr int kNumMtpLayers = 3;
    static constexpr int kWinSize = 128;   // logical sliding-window attention span
    static constexpr int kWinCap = 256;    // physical ring capacity (256 = rollback-safe for K=6 DSpark!)
    static constexpr int kHeadDim = 512;
    static constexpr int kIdxDim = 128;
    static constexpr int kKvSrcLayers[4] = {2, 8, 14, 20};

    int max_seq_len = 0;
    int max_slots = 1;
    int max_cmp_r2 = 0;  // logical max_seq_len / 2
    int max_cmp_r1 = 0;  // logical max_seq_len
    int hbm_cmp_r2 = 0;  // physical HBM hot-row cap (== max_cmp_r2 unless host_offload)
    int hbm_cmp_r1 = 0;  // physical HBM hot-row cap (== max_cmp_r1 unless host_offload)
    int stage_max_seq = 0;    // Capability max seq for PrefillStage (<=128K in W2 static, up to 1M in W3 paged)
    int stage_cmp_r2 = 0;     // Max PrefillStage ratio-2 rows (tensor dim1 bound for pf plans)
    int stage_cmp_r1 = 0;     // Max PrefillStage ratio-1 rows (tensor dim1 bound for pf plans)
    int stage_active_r2 = 0;  // Currently borrowed PrefillStage ratio-2 rows (== stage_cmp_r2 in W2 static)
    int stage_active_r1 = 0;  // Currently borrowed PrefillStage ratio-1 rows (== stage_cmp_r1 in W2 static)
    int solo_cmp_rows = 0;    // SoloRegion rows per source (16384 when offload && max_seq>16384, else 0)
    bool compact_cmp = false;
    bool compact_idx = false;
    bool compact_win = false;
    bool index_mirror = false;
    bool stream_idx_mirror = false;
    int idx_mirror_cap = 0;
    bool host_offload = false;
    bool paged_idx = false;   // Phase 4A Wave 3: unified 544 KiB elastic page pool active

    std::unique_ptr<DeviceBuffer> arena;
    IdxPagePool idx_pool;
    uint64_t win_kv_addr[kNumLayers]{};        // [max_slots, 256, 512] bf16 (or u8 when compact_win)
    uint64_t win_kv_sc_addr[kNumLayers]{};     // compact UE8M0 scales [max_slots, 256, 16] when compact_win
    uint64_t mtp_win_kv_addr[kNumMtpLayers]{}; // [max_slots, 256, 512] bf16 (DSpark context KV ring!)
    uint64_t cmp_kv_addr[4]{};                 // 0:L2(r2), 1:L8(r2), 2:L14(r2), 3:L20(r1)
    uint64_t cmp_kv_sc_addr[4]{};              // compact E4M3FN scales when compact_cmp==true
    uint64_t stage_cmp_kv_addr[4]{};           // 1-slot PrefillStage compressed KV data (dynamic in W3)
    uint64_t stage_cmp_kv_sc_addr[4]{};        // 1-slot PrefillStage compressed KV scales (dynamic in W3)
    uint64_t solo_cmp_kv_addr[4]{};            // 1-slot SoloRegion compressed KV data (fixed top-of-pool in W3)
    uint64_t solo_cmp_kv_sc_addr[4]{};         // 1-slot SoloRegion compressed KV scales (fixed top-of-pool in W3)
    uint64_t idx_k_addr[4]{};                  // Legacy unpaged 0:L2(r2), 1:L8(r2), 2:L14(r2), 3:L20(r1)
    uint64_t idx_k_sc_addr[4]{};               // Legacy unpaged UE8M0 scales [max_slots, max_cmp, 4]
    uint64_t idx_mirror_addr[4]{};             // 1-slot BF16 mirror [idx_mirror_cap, 128] when index_mirror==true
    uint64_t comp_kv_state_addr[3]{};          // 0:L2, 1:L8, 2:L14 [max_slots, 2, 512] f32
    uint64_t comp_sc_state_addr[3]{};          // 0:L2, 1:L8, 2:L14 [max_slots, 2, 512] f32

    int cmp_logical_cap(int s) const { return (s < 3) ? max_cmp_r2 : max_cmp_r1; }
    int cmp_hbm_cap(int s) const { return (s < 3) ? hbm_cmp_r2 : hbm_cmp_r1; }
    bool has_prefill_stage() const { return stage_max_seq > 0; }
    bool prefill_stage_active() const {
        return paged_idx ? (idx_pool.allocator().stage_leased() && stage_cmp_kv_addr[0] != 0ull)
                         : (stage_cmp_r1 > 0);
    }
    bool has_solo_region() const { return solo_cmp_rows > 0; }
    bool solo_region_active() const {
        return paged_idx ? idx_pool.allocator().solo_leased() : (solo_cmp_rows > 0);
    }
    // Phase 5 Wave 1.2 Fix #1: Unified C1 single-slot linear compressed-KV region capability.
    // Active when EITHER dedicated SoloRegion=16384 is configured (R_dec < 16384), OR Decode slot 0
    // directly provides >= 16384 linear rows (R_dec >= 16384, 0 SoloRegion frames leased, no 32K->16K shrink!),
    // OR !host_offload. Preserves defer_c1_ingest, C1 Zero-Bounce, and C1 Tree fixup cleanly.
    bool has_c1_linear_region() const {
        if (has_solo_region() || !host_offload) return true;
        if (max_cmp_r1 <= 0 || max_cmp_r2 <= 0) return false;
        const int req_r1 = std::min(max_cmp_r1, KvGeometry::kSoloRowsDefault);
        const int req_r2 = std::min(max_cmp_r2, KvGeometry::kSoloRowsDefault >> 1);
        return hbm_cmp_r1 >= req_r1 && hbm_cmp_r2 >= req_r2;
    }
    bool c1_linear_region_active() const {
        return has_solo_region() ? solo_region_active() : has_c1_linear_region();
    }
    int c1_linear_cap(int s) const {
        return has_solo_region() ? solo_cmp_cap(s) : cmp_hbm_cap(s);
    }
    uint64_t c1_linear_kv_addr(int s) const {
        return has_solo_region() ? solo_cmp_addr(s) : cmp_addr(s, 0);
    }
    uint64_t c1_linear_kv_sc_addr(int s) const {
        return has_solo_region() ? solo_cmp_sc_addr(s) : cmp_sc_addr(s, 0);
    }
    int stage_cmp_cap(int s) const {
        if (paged_idx && stage_active_r1 > 0) return (s < 3) ? stage_active_r2 : stage_active_r1;
        return (s < 3) ? stage_cmp_r2 : stage_cmp_r1;
    }
    int solo_cmp_cap(int /*s*/) const { return solo_cmp_rows; }
    int pf_cmp_cap(int s) const {
        return has_prefill_stage() ? ((s < 3) ? stage_cmp_r2 : stage_cmp_r1) : cmp_hbm_cap(s);
    }
    int max_cmp_kv_rows_all() const {
        return std::max({pf_cmp_cap(0), pf_cmp_cap(3), cmp_hbm_cap(0), cmp_hbm_cap(3), solo_cmp_cap(0)});
    }
    uint64_t cmp_row_bytes() const { return compact_cmp ? 256ull : uint64_t(kHeadDim) * 2ull; }
    uint64_t cmp_sc_row_bytes() const { return compact_cmp ? 32ull : 0ull; }
    uint64_t win_row_bytes() const { return compact_win ? 512ull : uint64_t(kHeadDim) * 2ull; }
    uint64_t win_sc_row_bytes() const { return compact_win ? 16ull : 0ull; }
    uint64_t win_slot_bytes() const { return uint64_t(kWinCap) * win_row_bytes(); }
    uint64_t win_sc_slot_bytes() const { return uint64_t(kWinCap) * win_sc_row_bytes(); }
    uint64_t mtp_win_slot_bytes() const { return uint64_t(kWinCap) * kHeadDim * 2; }
    uint64_t cmp_slot_bytes(int s) const { return uint64_t(cmp_hbm_cap(s)) * cmp_row_bytes(); }
    uint64_t cmp_sc_slot_bytes(int s) const { return uint64_t(cmp_hbm_cap(s)) * cmp_sc_row_bytes(); }
    uint64_t idx_row_bytes() const { return compact_idx ? 64ull : uint64_t(kIdxDim) * 2ull; }
    uint64_t idx_sc_row_bytes() const { return compact_idx ? 4ull : 0ull; }
    uint64_t idx_slot_bytes(int s) const { return uint64_t(cmp_logical_cap(s)) * idx_row_bytes(); }
    uint64_t idx_sc_slot_bytes(int s) const { return uint64_t(cmp_logical_cap(s)) * idx_sc_row_bytes(); }
    uint64_t idx_mirror_bytes(int s) const { return index_mirror ? uint64_t(cmp_logical_cap(s)) * kIdxDim * 2ull : 0ull; }
    uint64_t comp_state_slot_bytes() const { return 2ull * kHeadDim * 4; }

    uint64_t win_addr(int l, int slot = 0) const { return win_kv_addr[l] + uint64_t(slot) * win_slot_bytes(); }
    uint64_t win_sc_addr(int l, int slot = 0) const { return compact_win ? (win_kv_sc_addr[l] + uint64_t(slot) * win_sc_slot_bytes()) : 0ull; }
    uint64_t mtp_win_addr(int m, int slot = 0) const { return mtp_win_kv_addr[m] + uint64_t(slot) * mtp_win_slot_bytes(); }
    uint64_t cmp_addr(int s, int slot = 0) const { return cmp_kv_addr[s] + uint64_t(slot) * cmp_slot_bytes(s); }
    uint64_t cmp_sc_addr(int s, int slot = 0) const { return compact_cmp ? (cmp_kv_sc_addr[s] + uint64_t(slot) * cmp_sc_slot_bytes(s)) : 0ull; }
    uint64_t stage_cmp_addr(int s) const { return stage_cmp_kv_addr[s]; }
    uint64_t stage_cmp_sc_addr(int s) const { return stage_cmp_kv_sc_addr[s]; }
    uint64_t solo_cmp_addr(int s) const { return solo_cmp_kv_addr[s]; }
    uint64_t solo_cmp_sc_addr(int s) const { return solo_cmp_kv_sc_addr[s]; }
    uint64_t region_cmp_addr(KvHbmRegion reg, int s, int slot = 0) const {
        if (reg == KvHbmRegion::PrefillStage && prefill_stage_active()) return stage_cmp_kv_addr[s];
        if (reg == KvHbmRegion::Solo && has_solo_region()) return solo_cmp_kv_addr[s];
        return cmp_addr(s, slot);
    }
    uint64_t region_cmp_sc_addr(KvHbmRegion reg, int s, int slot = 0) const {
        if (reg == KvHbmRegion::PrefillStage && prefill_stage_active()) return stage_cmp_kv_sc_addr[s];
        if (reg == KvHbmRegion::Solo && has_solo_region()) return solo_cmp_kv_sc_addr[s];
        return cmp_sc_addr(s, slot);
    }
    int region_cmp_cap(KvHbmRegion reg, int s) const {
        if (reg == KvHbmRegion::PrefillStage && prefill_stage_active()) return stage_cmp_cap(s);
        if (reg == KvHbmRegion::Solo && has_solo_region()) return solo_cmp_cap(s);
        return cmp_hbm_cap(s);
    }
    const DeviceBuffer& region_cmp_buffer(KvHbmRegion reg) const {
        if (paged_idx && (reg == KvHbmRegion::PrefillStage || reg == KvHbmRegion::Solo)) {
            return idx_pool.buffer();
        }
        return *arena;
    }
    uint64_t idx_addr(int s, int slot = 0) const {
        if (paged_idx) {
            throw std::logic_error("CompressedKvCache::idx_addr called while paged_idx==true (unmigrated consumer)");
        }
        return idx_k_addr[s] + uint64_t(slot) * idx_slot_bytes(s);
    }
    uint64_t idx_sc_addr(int s, int slot = 0) const {
        if (paged_idx) {
            throw std::logic_error("CompressedKvCache::idx_sc_addr called while paged_idx==true (unmigrated consumer)");
        }
        return compact_idx ? (idx_k_sc_addr[s] + uint64_t(slot) * idx_sc_slot_bytes(s)) : 0ull;
    }
    static constexpr int kStreamMirSliceRows = compact_kv::kStreamMirSliceRows;
    uint64_t idx_mirror(int s) const { return (index_mirror && s >= 0 && s < 4) ? idx_mirror_addr[s] : 0ull; }
    uint64_t idx_mirror_slice(int s) const {
        return compact_kv::idx_mirror_slice_addr(index_mirror, stream_idx_mirror, idx_mirror_addr, s);
    }
    uint64_t comp_kv_addr(int s, int slot = 0) const { return comp_kv_state_addr[s] + uint64_t(slot) * comp_state_slot_bytes(); }
    uint64_t comp_sc_addr(int s, int slot = 0) const { return comp_sc_state_addr[s] + uint64_t(slot) * comp_state_slot_bytes(); }

    uint64_t total_device_bytes() const noexcept {
        return (arena ? arena->size() : 0ull) + (paged_idx ? idx_pool.total_device_bytes() : 0ull);
    }

    static int kv_src_slot(int layer_id) {
        if (layer_id == 2) return 0;
        if (layer_id == 8) return 1;
        if (layer_id == 14) return 2;
        if (layer_id == 20) return 3;
        return -1;
    }
    static int kv_owner_slot(int layer_id) {
        if (layer_id < 2) return -1;
        if (layer_id < 8) return 0;
        if (layer_id < 14) return 1;
        if (layer_id < 20) return 2;
        return 3;
    }
    static int compress_ratio(int layer_id) {
        if (layer_id < 2) return 0;
        if (layer_id < 20) return 2;
        return 1;
    }
    static bool is_index_source(int layer_id) {
        return layer_id == 2 || layer_id == 8 || layer_id == 14 || layer_id == 20 ||
               layer_id == 24 || layer_id == 28 || layer_id == 32 || layer_id == 36;
    }

    void init(const Device& dev, const Stream& st, int max_seq, int slots = 8, bool compact_cmp_en = false,
              int host_offload_hbm_rows = 0, bool compact_idx_en = false, bool index_mirror_en = false,
              bool compact_win_en = false, bool stream_idx_mirror_en = false, bool paged_idx_en = false);
    // Phase 4A Wave 3: Allocate IdxPagePool AFTER EP weights upload so D2 free >= 1.50 GiB is exact.
    void init_paged_pool(const Device& dev, const Stream& st, int num_frames, bool reserve_dummy_sink = false);

    [[nodiscard]] bool borrow_prefill_stage(DirectRuntime& rt, const Stream& st, int total_tokens, int slot = -1);
    void release_prefill_stage();
    [[nodiscard]] bool borrow_solo_region(DirectRuntime& rt, const Stream& st, int active_slots = 1);
    void release_solo_region();

    // Move-only zero-overhead RAII leases (do not mix with manual release_* calls on the same borrow).
    [[nodiscard]] Expected<StageLease, Error> try_borrow_prefill_stage_lease(
        DirectRuntime& rt, const Stream& st, int total_tokens, int slot = -1);
    [[nodiscard]] Expected<SoloLease, Error> try_borrow_solo_region_lease(
        DirectRuntime& rt, const Stream& st, int active_slots = 1);

    void reset(const Device& dev, const Stream& st, DirectRuntime* rt = nullptr);
    void reset_slot(const Device& dev, const Stream& st, int slot, DirectRuntime* rt = nullptr);
    void set_zero_kernel(uint64_t isa);

    CompressedKvCache();
    ~CompressedKvCache();
    CompressedKvCache(const CompressedKvCache&) = delete;
    CompressedKvCache& operator=(const CompressedKvCache&) = delete;

    uint64_t zero_u8_kern_ = 0;
    std::unique_ptr<DirectPlan> reset_arena_plan_;
    std::unique_ptr<DirectPlan> reset_slot_plan_;

    static uint64_t estimate_arena_bytes(int max_seq, int slots, bool compact_cmp_en, int host_offload_hbm_rows,
                                         bool compact_idx_en, bool index_mirror_en, bool compact_win_en,
                                         bool stream_idx_mirror_en = false, bool paged_idx_en = false,
                                         int pool_frames = 0) {
        return compact_kv::estimate_kv_arena_bytes_v2(max_seq, slots, compact_cmp_en, host_offload_hbm_rows,
                                                      compact_idx_en, index_mirror_en, compact_win_en,
                                                      stream_idx_mirror_en, paged_idx_en, pool_frames);
    }
};
using Dsv41KvCache = CompressedKvCache;

// Zero-overhead move-only RAII lease for CompressedKvCache::PrefillStage (8 B, zero heap alloc, zero virtual).
class [[nodiscard]] StageLease {
public:
    StageLease() noexcept = default;
    StageLease(const StageLease&) = delete;
    StageLease& operator=(const StageLease&) = delete;
    StageLease(StageLease&& o) noexcept : cache_(std::exchange(o.cache_, nullptr)) {}
    StageLease& operator=(StageLease&& o) noexcept {
        if (this != &o) {
            reset();
            cache_ = std::exchange(o.cache_, nullptr);
        }
        return *this;
    }
    ~StageLease() noexcept { reset(); }

    void reset() noexcept {
        if (cache_) {
            CompressedKvCache* c = std::exchange(cache_, nullptr);
            c->release_prefill_stage();
        }
    }
    void release() noexcept { reset(); }
    [[nodiscard]] bool active() const noexcept { return cache_ != nullptr; }
    explicit operator bool() const noexcept { return cache_ != nullptr; }

private:
    friend class CompressedKvCache;
    explicit StageLease(CompressedKvCache* cache) noexcept : cache_(cache) {}
    CompressedKvCache* cache_ = nullptr;
};

// Zero-overhead move-only RAII lease for CompressedKvCache::SoloRegion (8 B, zero heap alloc, zero virtual).
class [[nodiscard]] SoloLease {
public:
    SoloLease() noexcept = default;
    SoloLease(const SoloLease&) = delete;
    SoloLease& operator=(const SoloLease&) = delete;
    SoloLease(SoloLease&& o) noexcept : cache_(std::exchange(o.cache_, nullptr)) {}
    SoloLease& operator=(SoloLease&& o) noexcept {
        if (this != &o) {
            reset();
            cache_ = std::exchange(o.cache_, nullptr);
        }
        return *this;
    }
    ~SoloLease() noexcept { reset(); }

    void reset() noexcept {
        if (cache_) {
            CompressedKvCache* c = std::exchange(cache_, nullptr);
            c->release_solo_region();
        }
    }
    void release() noexcept { reset(); }
    [[nodiscard]] bool active() const noexcept { return cache_ != nullptr; }
    explicit operator bool() const noexcept { return cache_ != nullptr; }

private:
    friend class CompressedKvCache;
    explicit SoloLease(CompressedKvCache* cache) noexcept : cache_(cache) {}
    CompressedKvCache* cache_ = nullptr;
};

inline Expected<StageLease, Error> CompressedKvCache::try_borrow_prefill_stage_lease(
    DirectRuntime& rt, const Stream& st, int total_tokens, int slot) {
    if (!has_prefill_stage()) {
        return Unexpected(make_error(ErrCode::InvalidState, "CompressedKvCache: PrefillStage unavailable"));
    }
    if (total_tokens <= 0 || total_tokens > stage_max_seq) {
        return Unexpected(make_error(ErrCode::InvalidArg, "CompressedKvCache: total_tokens out of stage bounds"));
    }
    if (!borrow_prefill_stage(rt, st, total_tokens, slot)) {
        return Unexpected(make_error(ErrCode::KvExhausted, "CompressedKvCache: PrefillStage borrow denied"));
    }
    return StageLease(this);
}

inline Expected<SoloLease, Error> CompressedKvCache::try_borrow_solo_region_lease(
    DirectRuntime& rt, const Stream& st, int active_slots) {
    if (!has_solo_region()) {
        return Unexpected(make_error(ErrCode::InvalidState, "CompressedKvCache: SoloRegion unavailable"));
    }
    if (!borrow_solo_region(rt, st, active_slots)) {
        return Unexpected(make_error(ErrCode::KvExhausted, "CompressedKvCache: SoloRegion borrow denied"));
    }
    return SoloLease(this);
}

}  // namespace g2m
