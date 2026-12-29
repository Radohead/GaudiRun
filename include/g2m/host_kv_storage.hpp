// Phase 4A Wave 3 (4e): Pure-CPU Chunked Private Tail + Non-Pinned /dev/shm Read-Only Block Views
// + O(1) Decoupled Slot Swap + 24 GiB/rank Host Private Budget Accounting.
// Zero SynapseAI dependency so both HostKvOffloadStore (production) and test_safety_guards (L0 CPU)
// execute the exact same storage, CoW, residency, and fallback logic.
#pragma once

#include "g2m/expected.hpp"
#include "g2m/numa_thread_pool.hpp"
#include "g2m/pmmu_guards.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace g2m {

// Strongly typed non-zero host PCIe DMA virtual address handle.
struct HostPcieMap {
    uint64_t raw = 0;
    constexpr explicit operator bool() const noexcept { return raw != 0; }
    constexpr bool operator==(const HostPcieMap&) const noexcept = default;
};

// Phase 6 W1.3 (P0-3): 2 MiB-aligned 18 MiB (= 8 x 2.25 MiB = 9 x 2 MiB) Host KV Slab Arena.
// Guarantees 100% 0x1ffe1 (2 MiB PMMU pool) hits and 0 0x1ffe0 (4 KiB fallback) on Gaudi2 while keeping
// MADV_HUGEPAGE completely untouched and preserving immediate unmap+munmap (0-leak) when a slab drains to 0.
struct HostKvSlabArena {
    static constexpr size_t k2M = 2ull << 20;
    static constexpr size_t kChunkTotalBytes = size_t(8192) * (256u + 32u);  // 2.25 MiB (matches HostKvChunkStorage)
    static constexpr int kSlotsPerSlab = 8;
    static constexpr size_t kSlabBytes = size_t(kSlotsPerSlab) * kChunkTotalBytes;  // exact 18 MiB = 9 x 2 MiB
    static_assert((kSlabBytes % k2M) == 0, "HostKvSlabArena: slab size must be an exact multiple of 2 MiB");

    using UnmapFn = std::function<void(uint64_t)>;
    using MapFn = std::function<uint64_t(void*, size_t)>;

    struct Slab {
        uint8_t* base = nullptr;
        size_t alloc_bytes = 0;
        bool is_mmap = false;
        uint64_t pcie_va = 0;
        bool pcie_tried = false;
        uint8_t used_mask = 0;
        uint8_t dirty_mask = 0;
        int owner_slot = -1;
    };

    HostKvSlabArena() = default;
    ~HostKvSlabArena() noexcept { release_all({}); }
    HostKvSlabArena(const HostKvSlabArena&) = delete;
    HostKvSlabArena& operator=(const HostKvSlabArena&) = delete;

    void set_default_unmap(UnmapFn fn) { default_unmap_ = std::move(fn); }

    static uint8_t* alloc_2m_aligned(size_t bytes, size_t& out_alloc_bytes, bool& out_mmap, bool fault_2m) {
        out_alloc_bytes = 0;
        out_mmap = false;
        if (bytes == 0) return nullptr;
        const size_t msz = (bytes + k2M - 1u) & ~(k2M - 1u);
#if !defined(_WIN32)
        // Up to 2 attempts to secure a 100% 2 MiB THP-backed VMA before exposing the pointer
        // (eliminates silent thp_fault_fallback -> 0x1ffe0 4 KiB PMMU degradation; G2-BUG-31).
        constexpr int kMaxThpAttempts = 2;
        for (int attempt = 0; attempt < kMaxThpAttempts; ++attempt) {
            const size_t req = msz + k2M;
            void* raw = ::mmap(nullptr, req, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw == MAP_FAILED) break;
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
            const uintptr_t aligned_addr = (raw_addr + k2M - 1u) & ~(k2M - 1u);
            const size_t head = size_t(aligned_addr - raw_addr);
            const size_t tail = req - head - msz;
            if (head > 0) ::munmap(raw, head);
            if (tail > 0) ::munmap(reinterpret_cast<void*>(aligned_addr + msz), tail);
            void* ptr = reinterpret_cast<void*>(aligned_addr);
#ifdef MADV_HUGEPAGE
            if (msz >= (2ull << 20)) (void)::madvise(ptr, msz, MADV_HUGEPAGE);
#endif
            if (fault_2m) {
                auto* p = static_cast<volatile uint8_t*>(ptr);
                for (size_t off = 0; off < msz; off += k2M) p[off] = 0;
                const auto pres = promote_host_thp_2m(ptr, msz, /*max_attempts=*/2);
                if (pres.attempted && !pres.succeeded && attempt + 1 < kMaxThpAttempts &&
                    (pres.last_errno == EAGAIN || pres.last_errno == ENOMEM || pres.last_errno == EBUSY)) {
                    ::munmap(ptr, msz);
                    continue;
                }
            }
            out_alloc_bytes = msz;
            out_mmap = true;
            return static_cast<uint8_t*>(ptr);
        }
#endif
        void* ptr = nullptr;
#if defined(_WIN32)
        ptr = _aligned_malloc(msz, k2M);
#else
        if (::posix_memalign(&ptr, k2M, msz) != 0) ptr = nullptr;
#endif
        if (!ptr) throw std::bad_alloc();
        std::memset(ptr, 0, msz);
        if (fault_2m) {
            (void)promote_host_thp_2m(ptr, msz, /*max_attempts=*/1);
        }
        out_alloc_bytes = msz;
        out_mmap = false;
        return static_cast<uint8_t*>(ptr);
    }

    static void free_block(void* ptr, size_t alloc_bytes, bool mmap_backed) noexcept {
        if (!ptr) return;
#if !defined(_WIN32)
        if (mmap_backed) {
            ::munmap(ptr, alloc_bytes);
            return;
        }
        std::free(ptr);
#else
        (void)alloc_bytes;
        (void)mmap_backed;
        _aligned_free(ptr);
#endif
    }

    uint8_t* alloc_slot(int& out_slab_id, int& out_slot_idx, int owner_slot = -1) {
        // M1 P1-2: Strict owner_slot affinity prevents cross-slot chunk mixing inside an 18 MiB slab
        // (eliminates 8x slab pinning when 7/8 interleaved conversation slots finish and release).
        for (size_t i = 0; i < slabs_.size(); ++i) {
            auto& sl = slabs_[i];
            if (sl.base && sl.used_mask != 0xffu && sl.owner_slot == owner_slot) {
                int slot = 0;
                while (slot < kSlotsPerSlab && ((sl.used_mask >> slot) & 1u)) ++slot;
                const uint8_t bit = uint8_t(1u << slot);
                sl.used_mask |= bit;
                uint8_t* p = sl.base + size_t(slot) * kChunkTotalBytes;
                if (sl.dirty_mask & bit) {
                    std::memset(p, 0, kChunkTotalBytes);
                    sl.dirty_mask &= uint8_t(~bit);
                }
                out_slab_id = int(i);
                out_slot_idx = slot;
                return p;
            }
        }
        // Allocate backing 2 MiB-aligned memory BEFORE mutating free_slab_ids_ / slabs_ (strong exception safety!)
        size_t new_alloc_bytes = 0;
        bool new_is_mmap = false;
        uint8_t* new_base = alloc_2m_aligned(kSlabBytes, new_alloc_bytes, new_is_mmap, /*fault_2m=*/true);
        int sid = -1;
        if (!free_slab_ids_.empty()) {
            sid = free_slab_ids_.back();
            free_slab_ids_.pop_back();
        } else {
            try {
                free_slab_ids_.reserve(slabs_.size() + 1u);
                slabs_.emplace_back();
            } catch (...) {
                free_block(new_base, new_alloc_bytes, new_is_mmap);
                throw;
            }
            sid = int(slabs_.size()) - 1;
        }
        auto& sl = slabs_[size_t(sid)];
        sl = Slab{};
        sl.base = new_base;
        sl.alloc_bytes = new_alloc_bytes;
        sl.is_mmap = new_is_mmap;
        sl.used_mask = 1u;
        sl.dirty_mask = 0u;
        sl.owner_slot = owner_slot;
        ++active_slabs_;
        out_slab_id = sid;
        out_slot_idx = 0;
        return sl.base;
    }

    uint64_t ensure_slab_pcie_mapped(int slab_id, const MapFn& map_fn) {
        if (slab_id < 0 || size_t(slab_id) >= slabs_.size()) return 0ull;
        auto& sl = slabs_[size_t(slab_id)];
        if (!sl.pcie_tried && sl.base && map_fn) {
            sl.pcie_tried = true;
            sl.pcie_va = map_fn(sl.base, sl.alloc_bytes);
            if (sl.pcie_va != 0ull) ++mapped_slabs_;
        }
        return sl.pcie_va;
    }

    void free_slot(int slab_id, int slot_idx, const UnmapFn& unmap_fn = {}) noexcept {
        if (slab_id < 0 || size_t(slab_id) >= slabs_.size() || slot_idx < 0 || slot_idx >= kSlotsPerSlab) return;
        auto& sl = slabs_[size_t(slab_id)];
        const uint8_t bit = uint8_t(1u << slot_idx);
        if ((sl.used_mask & bit) == 0u) return;
        sl.used_mask &= uint8_t(~bit);
        sl.dirty_mask |= bit;
        if (sl.used_mask == 0u) {
            if (sl.pcie_va != 0ull) {
                if (unmap_fn) unmap_fn(sl.pcie_va);
                else if (default_unmap_) default_unmap_(sl.pcie_va);
                sl.pcie_va = 0ull;
                if (mapped_slabs_ > 0) --mapped_slabs_;
            }
            if (sl.base) {
                free_block(sl.base, sl.alloc_bytes, sl.is_mmap);
                sl.base = nullptr;
                if (active_slabs_ > 0) --active_slabs_;
            }
            sl = Slab{};
            free_slab_ids_.push_back(slab_id);
        }
    }

    void release_all(const UnmapFn& unmap_fn = {}) noexcept {
        for (auto& sl : slabs_) {
            if (sl.pcie_va != 0ull) {
                if (unmap_fn) unmap_fn(sl.pcie_va);
                else if (default_unmap_) default_unmap_(sl.pcie_va);
                sl.pcie_va = 0ull;
            }
            if (sl.base) {
                free_block(sl.base, sl.alloc_bytes, sl.is_mmap);
                sl.base = nullptr;
            }
            sl = Slab{};
        }
        slabs_.clear();
        free_slab_ids_.clear();
        active_slabs_ = 0;
        mapped_slabs_ = 0;
    }

    size_t active_slabs() const noexcept { return active_slabs_; }
    size_t mapped_slabs() const noexcept { return mapped_slabs_; }
    size_t total_slab_bytes() const noexcept { return active_slabs_ * kSlabBytes; }

private:
    std::vector<Slab> slabs_;
    std::vector<int> free_slab_ids_;
    UnmapFn default_unmap_;
    size_t active_slabs_ = 0;
    size_t mapped_slabs_ = 0;
};

struct HostKvChunkStorage {
    static constexpr size_t kCmpDataBytes = 256;
    static constexpr size_t kCmpScBytes = 32;
    static constexpr size_t kCmpRowBytes = kCmpDataBytes + kCmpScBytes;   // 288 B
    static constexpr int kChunkRows = 8192;                               // matches 8192-row page & 2 MiB THP
    static constexpr size_t kChunkDataBytes = size_t(kChunkRows) * kCmpDataBytes;  // exact 2.00 MiB
    static constexpr size_t kChunkScBytes = size_t(kChunkRows) * kCmpScBytes;      // 256 KiB
    static constexpr size_t kChunkTotalBytes = kChunkDataBytes + kChunkScBytes;    // 2.25 MiB (4 KiB aligned)
    static constexpr uint64_t kDefaultPrivateBudgetBytes = 24ull << 30;   // 24 GiB/rank (RFC v2.1 §4b/§4e)

    struct SharedBlockView {
        const uint8_t* data = nullptr;  // points directly into non-pinned /dev/shm PrefixShmPool
        const uint8_t* sc = nullptr;
    };

    struct TailChunk {
        uint8_t* buf = nullptr;  // [0..2 MiB) data, [2 MiB..2.25 MiB) sc
        size_t alloc_bytes = 0;
        bool is_mmap = false;
        int slab_id = -1;        // >= 0 when sub-allocated from HostKvSlabArena (2 MiB aligned)
        int slab_slot = -1;      // 0..7 slot within the 18 MiB slab
        uint64_t pcie_va = 0;    // lazily mapped via rt.map_host_pcie ONLY for private tail chunks (NEVER /dev/shm!)
        bool pcie_tried = false;

        uint8_t* data_ptr() noexcept { return buf; }
        const uint8_t* data_ptr() const noexcept { return buf; }
        uint8_t* sc_ptr() noexcept { return buf ? (buf + kChunkDataBytes) : nullptr; }
        const uint8_t* sc_ptr() const noexcept { return buf ? (buf + kChunkDataBytes) : nullptr; }
        uint64_t data_va() const noexcept { return pcie_va; }
        uint64_t sc_va() const noexcept { return pcie_va ? (pcie_va + kChunkDataBytes) : 0ull; }
    };

    using UnmapFn = std::function<void(uint64_t)>;
    using MapFn = std::function<uint64_t(void*, size_t)>;

    int logical_cap = 0;
    int shared_blk_rows = 256;  // 128 for ratio-2, 256 for ratio-1
    int shared_rows = 0;
    std::vector<SharedBlockView> shared_blocks;
    std::vector<TailChunk> chunks;
    size_t private_bytes = 0;
    HostKvSlabArena* arena = nullptr;
    int owner_slot = -1;

    HostKvChunkStorage() = default;
    ~HostKvChunkStorage() noexcept { release_all({}); }
    HostKvChunkStorage(const HostKvChunkStorage&) = delete;
    HostKvChunkStorage& operator=(const HostKvChunkStorage&) = delete;
    HostKvChunkStorage(HostKvChunkStorage&& o) noexcept
        : logical_cap(o.logical_cap),
          shared_blk_rows(o.shared_blk_rows),
          shared_rows(o.shared_rows),
          shared_blocks(std::move(o.shared_blocks)),
          chunks(std::move(o.chunks)),
          private_bytes(o.private_bytes),
          arena(o.arena),
          owner_slot(o.owner_slot) {
        o.logical_cap = 0;
        o.shared_rows = 0;
        o.private_bytes = 0;
        o.arena = nullptr;
        o.owner_slot = -1;
        o.chunks.clear();
    }
    HostKvChunkStorage& operator=(HostKvChunkStorage&& o) noexcept {
        if (this != &o) {
            release_all({});
            logical_cap = o.logical_cap;
            shared_blk_rows = o.shared_blk_rows;
            shared_rows = o.shared_rows;
            shared_blocks = std::move(o.shared_blocks);
            chunks = std::move(o.chunks);
            private_bytes = o.private_bytes;
            arena = o.arena;
            owner_slot = o.owner_slot;
            o.logical_cap = 0;
            o.shared_rows = 0;
            o.private_bytes = 0;
            o.arena = nullptr;
            o.owner_slot = -1;
            o.chunks.clear();
        }
        return *this;
    }

    static uint8_t* alloc_aligned(size_t bytes, size_t& out_alloc_bytes, bool& out_mmap, bool fault_zero) {
        out_alloc_bytes = 0;
        out_mmap = false;
        if (bytes == 0) return nullptr;
#if !defined(_WIN32)
        {
            const size_t msz = (bytes + 4095u) & ~size_t(4095u);
            void* mptr = ::mmap(nullptr, msz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (mptr != MAP_FAILED) {
#ifdef MADV_HUGEPAGE
                if (msz >= (2ull << 20)) (void)::madvise(mptr, msz, MADV_HUGEPAGE);
#endif
                if (fault_zero) std::memset(mptr, 0, msz);
                out_alloc_bytes = msz;
                out_mmap = true;
                return static_cast<uint8_t*>(mptr);
            }
        }
#endif
        const size_t sz = (bytes + 4095u) & ~size_t(4095u);
        void* ptr = nullptr;
#if defined(_WIN32)
        ptr = _aligned_malloc(sz, 4096);
#else
        if (::posix_memalign(&ptr, 4096, sz) != 0) ptr = nullptr;
#endif
        if (!ptr) throw std::bad_alloc();
        std::memset(ptr, 0, sz);
        out_alloc_bytes = sz;
        out_mmap = false;
        return static_cast<uint8_t*>(ptr);
    }

    static void free_aligned(void* ptr, size_t alloc_bytes, bool mmap_backed) noexcept {
        if (!ptr) return;
#if !defined(_WIN32)
        if (mmap_backed) {
            ::munmap(ptr, alloc_bytes);
            return;
        }
        std::free(ptr);
#else
        (void)alloc_bytes;
        (void)mmap_backed;
        _aligned_free(ptr);
#endif
    }

    void configure(int lcap, int blk_rows, const UnmapFn& unmap_fn = {},
                   HostKvSlabArena* slab_arena = nullptr, int slot_affinity = -1) {
        release_all(unmap_fn);
        arena = slab_arena;
        owner_slot = slot_affinity;
        logical_cap = std::max(0, lcap);
        shared_blk_rows = std::max(1, blk_rows);
        shared_blocks.clear();
        shared_rows = 0;
        const size_t n_chunks = (logical_cap > 0) ? size_t((logical_cap + kChunkRows - 1) / kChunkRows) : 0u;
        chunks.assign(n_chunks, TailChunk{});
        private_bytes = 0;
    }

    void detach_shared() noexcept {
        shared_blocks.clear();
        shared_rows = 0;
    }

    // Attach read-only non-pinned /dev/shm block views covering rows [0 .. views.size() * shared_blk_rows).
    void attach_shared(std::vector<SharedBlockView> views) {
        shared_blocks = std::move(views);
        const int raw_rows = int(shared_blocks.size()) * shared_blk_rows;
        shared_rows = std::min(raw_rows, logical_cap);
    }

    size_t ensure_chunk_alloc(int ci) {
        if (ci < 0 || size_t(ci) >= chunks.size()) {
            throw std::out_of_range("HostKvChunkStorage: chunk index out of range");
        }
        auto& c = chunks[size_t(ci)];
        if (c.buf) return 0;
        if (arena) {
            c.buf = arena->alloc_slot(c.slab_id, c.slab_slot, owner_slot);
            c.alloc_bytes = kChunkTotalBytes;
            c.is_mmap = false;
        } else {
            c.buf = alloc_aligned(kChunkTotalBytes, c.alloc_bytes, c.is_mmap, /*fault_zero=*/false);
            c.slab_id = -1;
            c.slab_slot = -1;
        }
        private_bytes += c.alloc_bytes;
        return c.alloc_bytes;
    }

    [[nodiscard]] uint64_t ensure_chunk_pcie_mapped(int ci, const MapFn& map_fn, size_t* out_added_bytes = nullptr) {
        const size_t added = ensure_chunk_alloc(ci);
        if (out_added_bytes) *out_added_bytes += added;
        auto& c = chunks[size_t(ci)];
        if (arena && c.slab_id >= 0) {
            const uint64_t slab_va = arena->ensure_slab_pcie_mapped(c.slab_id, map_fn);
            c.pcie_tried = true;
            c.pcie_va = slab_va ? (slab_va + uint64_t(c.slab_slot) * kChunkTotalBytes) : 0ull;
            return c.pcie_va;
        }
        if (!c.pcie_tried && c.buf && map_fn) {
            c.pcie_tried = true;
            c.pcie_va = map_fn(c.buf, c.alloc_bytes);
        }
        return c.pcie_va;
    }

    // Non-throwing Expected wrapper eliminating raw 0-VA sentinel overload.
    [[nodiscard]] Expected<HostPcieMap, Error> try_ensure_chunk_pcie_mapped(
        int ci, const MapFn& map_fn, size_t* out_added_bytes = nullptr) {
        if (ci < 0 || size_t(ci) >= chunks.size()) {
            return Unexpected(make_error(ErrCode::OutOfBounds, "HostKvChunkStorage: chunk index out of range"));
        }
        const uint64_t va = ensure_chunk_pcie_mapped(ci, map_fn, out_added_bytes);
        if (va == 0ull) {
            return Unexpected(make_error(ErrCode::Io, "HostKvChunkStorage: PCIe map returned 0"));
        }
        return HostPcieMap{va};
    }

    // Ensure rows [start_row .. start_row + count) are backed by writable private TailChunks.
    // If start_row < shared_rows (e.g., replay overwriting the tail of a restored prefix), copies affected
    // shared blocks [cut_blk .. shared_blocks.size()) into private chunks and shrinks shared_rows cleanly.
    size_t ensure_writable_range(int start_row, int count) {
        if (count <= 0 || start_row < 0 || start_row >= logical_cap) return 0;
        const int end_row = std::min(logical_cap, start_row + count);
        size_t added = 0;
        if (start_row < shared_rows) {
            const int cut_blk = start_row / shared_blk_rows;
            const int old_nblk = int(shared_blocks.size());
            for (int b = cut_blk; b < old_nblk; ++b) {
                const int r0 = b * shared_blk_rows;
                const int r1 = std::min(logical_cap, r0 + shared_blk_rows);
                const auto& sv = shared_blocks[size_t(b)];
                int r = r0;
                while (r < r1) {
                    const int ci = r >> 13;
                    const int in_c = r & (kChunkRows - 1);
                    const int take = std::min(r1 - r, kChunkRows - in_c);
                    added += ensure_chunk_alloc(ci);
                    auto& c = chunks[size_t(ci)];
                    const size_t src_off = size_t(r - r0);
                    if (sv.data) {
                        std::memcpy(c.data_ptr() + size_t(in_c) * kCmpDataBytes,
                                    sv.data + src_off * kCmpDataBytes,
                                    size_t(take) * kCmpDataBytes);
                    }
                    if (sv.sc) {
                        std::memcpy(c.sc_ptr() + size_t(in_c) * kCmpScBytes,
                                    sv.sc + src_off * kCmpScBytes,
                                    size_t(take) * kCmpScBytes);
                    }
                    r += take;
                }
            }
            shared_blocks.resize(size_t(cut_blk));
            shared_rows = cut_blk * shared_blk_rows;
        }
        const int c0 = start_row >> 13;
        const int c1 = (end_row - 1) >> 13;
        for (int ci = c0; ci <= c1; ++ci) {
            added += ensure_chunk_alloc(ci);
        }
        return added;
    }

    // Fast read-only pointer resolution for a single logical row `lrow`.
    // Returns false if the row is unallocated (implicitly zero).
    [[nodiscard]] bool get_read_row(int lrow, const uint8_t*& out_data, const uint8_t*& out_sc) const noexcept {
        if (lrow < 0 || lrow >= logical_cap) {
            out_data = nullptr;
            out_sc = nullptr;
            return false;
        }
        if (lrow < shared_rows) {
            const int b = lrow / shared_blk_rows;
            const int off = lrow - b * shared_blk_rows;
            const auto& sv = shared_blocks[size_t(b)];
            out_data = sv.data ? (sv.data + size_t(off) * kCmpDataBytes) : nullptr;
            out_sc = sv.sc ? (sv.sc + size_t(off) * kCmpScBytes) : nullptr;
            return (out_data != nullptr);
        }
        const int ci = lrow >> 13;
        const auto& c = chunks[size_t(ci)];
        if (!c.buf) {
            out_data = nullptr;
            out_sc = nullptr;
            return false;
        }
        const int off = lrow & (kChunkRows - 1);
        out_data = c.data_ptr() + size_t(off) * kCmpDataBytes;
        out_sc = c.sc_ptr() + size_t(off) * kCmpScBytes;
        return true;
    }

    // Write contiguous rows [row_start .. row_start + count) into private chunks (handles CoW automatically).
    size_t write_contiguous(int row_start, int count, const uint8_t* src_data, const uint8_t* src_sc) {
        if (count <= 0 || row_start < 0 || row_start >= logical_cap) return 0;
        const int copy_n = std::min(count, logical_cap - row_start);
        const size_t added = ensure_writable_range(row_start, copy_n);
        int done = 0;
        while (done < copy_n) {
            const int r = row_start + done;
            const int ci = r >> 13;
            const int in_c = r & (kChunkRows - 1);
            const int take = std::min(copy_n - done, kChunkRows - in_c);
            auto& c = chunks[size_t(ci)];
            if (src_data) {
                std::memcpy(c.data_ptr() + size_t(in_c) * kCmpDataBytes,
                            src_data + size_t(done) * kCmpDataBytes,
                            size_t(take) * kCmpDataBytes);
            }
            if (src_sc) {
                std::memcpy(c.sc_ptr() + size_t(in_c) * kCmpScBytes,
                            src_sc + size_t(done) * kCmpScBytes,
                            size_t(take) * kCmpScBytes);
            }
            done += take;
        }
        return added;
    }

    // Read contiguous rows [row_start .. row_start + count) spanning shared blocks & private chunks.
    void read_contiguous(int row_start, int count, uint8_t* dst_data, uint8_t* dst_sc) const {
        if (count <= 0) return;
        const size_t d_all = size_t(count) * kCmpDataBytes;
        const size_t s_all = size_t(count) * kCmpScBytes;
        if (row_start < 0 || row_start >= logical_cap) {
            if (dst_data) std::memset(dst_data, 0, d_all);
            if (dst_sc) std::memset(dst_sc, 0, s_all);
            return;
        }
        const int avail = std::min(count, logical_cap - row_start);
        int done = 0;
        while (done < avail) {
            const int r = row_start + done;
            if (r < shared_rows) {
                const int b = r / shared_blk_rows;
                const int in_b = r - b * shared_blk_rows;
                const int take = std::min({avail - done, shared_blk_rows - in_b, shared_rows - r});
                const auto& sv = shared_blocks[size_t(b)];
                if (dst_data) {
                    if (sv.data) {
                        std::memcpy(dst_data + size_t(done) * kCmpDataBytes,
                                    sv.data + size_t(in_b) * kCmpDataBytes,
                                    size_t(take) * kCmpDataBytes);
                    } else {
                        std::memset(dst_data + size_t(done) * kCmpDataBytes, 0, size_t(take) * kCmpDataBytes);
                    }
                }
                if (dst_sc) {
                    if (sv.sc) {
                        std::memcpy(dst_sc + size_t(done) * kCmpScBytes,
                                    sv.sc + size_t(in_b) * kCmpScBytes,
                                    size_t(take) * kCmpScBytes);
                    } else {
                        std::memset(dst_sc + size_t(done) * kCmpScBytes, 0, size_t(take) * kCmpScBytes);
                    }
                }
                done += take;
            } else {
                const int ci = r >> 13;
                const int in_c = r & (kChunkRows - 1);
                const int take = std::min(avail - done, kChunkRows - in_c);
                const auto& c = chunks[size_t(ci)];
                if (dst_data) {
                    if (c.buf) {
                        std::memcpy(dst_data + size_t(done) * kCmpDataBytes,
                                    c.data_ptr() + size_t(in_c) * kCmpDataBytes,
                                    size_t(take) * kCmpDataBytes);
                    } else {
                        std::memset(dst_data + size_t(done) * kCmpDataBytes, 0, size_t(take) * kCmpDataBytes);
                    }
                }
                if (dst_sc) {
                    if (c.buf) {
                        std::memcpy(dst_sc + size_t(done) * kCmpScBytes,
                                    c.sc_ptr() + size_t(in_c) * kCmpScBytes,
                                    size_t(take) * kCmpScBytes);
                    } else {
                        std::memset(dst_sc + size_t(done) * kCmpScBytes, 0, size_t(take) * kCmpScBytes);
                    }
                }
                done += take;
            }
        }
        if (avail < count) {
            if (dst_data) std::memset(dst_data + size_t(avail) * kCmpDataBytes, 0, size_t(count - avail) * kCmpDataBytes);
            if (dst_sc) std::memset(dst_sc + size_t(avail) * kCmpScBytes, 0, size_t(count - avail) * kCmpScBytes);
        }
    }

    size_t free_private_chunks(const UnmapFn& unmap_fn = {}) noexcept {
        const size_t freed = private_bytes;
        for (auto& c : chunks) {
            if (arena && c.slab_id >= 0) {
                arena->free_slot(c.slab_id, c.slab_slot, unmap_fn);
                c.slab_id = -1;
                c.slab_slot = -1;
                c.pcie_va = 0ull;
                c.pcie_tried = false;
                c.buf = nullptr;
                c.alloc_bytes = 0;
                c.is_mmap = false;
                continue;
            }
            if (c.pcie_va != 0ull && unmap_fn) {
                unmap_fn(c.pcie_va);
                c.pcie_va = 0ull;
            }
            c.pcie_tried = false;
            if (c.buf) {
                free_aligned(c.buf, c.alloc_bytes, c.is_mmap);
                c.buf = nullptr;
                c.alloc_bytes = 0;
                c.is_mmap = false;
            }
        }
        private_bytes = 0;
        return freed;
    }

    size_t release_all(const UnmapFn& unmap_fn = {}) noexcept {
        detach_shared();
        return free_private_chunks(unmap_fn);
    }

    // Check whether [logical_start .. logical_start + count) is eligible for zero-copy async D2H into
    // PCIe-mapped private TailChunks (max 4 chunk spans, strictly >= shared_rows, every chunk PCIe-mapped).
    bool prepare_async_d2h_spans(int logical_start, int count, const MapFn& map_fn,
                                 size_t* out_added_bytes,
                                 int& out_n_spans,
                                 uint64_t out_dst_data_va[4],
                                 uint64_t out_dst_sc_va[4],
                                 int out_span_rows[4]) {
        out_n_spans = 0;
        if (count <= 0 || logical_start < 0 || logical_start + count > logical_cap) return false;
        if (logical_start < shared_rows) return false;  // requires CoW via sync fallback
        const int c0 = logical_start >> 13;
        const int c1 = (logical_start + count - 1) >> 13;
        if (c1 - c0 + 1 > 4) return false;
        int cur = logical_start;
        int rem = count;
        while (rem > 0) {
            const int ci = cur >> 13;
            const int in_c = cur & (kChunkRows - 1);
            const int take = std::min(rem, kChunkRows - in_c);
            const uint64_t va = ensure_chunk_pcie_mapped(ci, map_fn, out_added_bytes);
            if (va == 0ull) {
                out_n_spans = 0;
                return false;
            }
            out_dst_data_va[out_n_spans] = va + uint64_t(in_c) * kCmpDataBytes;
            out_dst_sc_va[out_n_spans] = va + kChunkDataBytes + uint64_t(in_c) * kCmpScBytes;
            out_span_rows[out_n_spans] = take;
            ++out_n_spans;
            cur += take;
            rem -= take;
        }
        return out_n_spans > 0;
    }
};

// Phase 6 W3.1: Pure-CPU Host KV Offload Remap Core (Identity-Resident O(1) Fast-Path + Lock-Free Per-Slot
// Parallel Lookup/Clock-LRU/Remap + Compact Metadata). Shared identically by HostKvOffloadStore (production)
// and test_safety_guards (L0 CPU unit tests) for zero-mock bit-exact parity verification.
struct HostKvMissItem {
    int slot = 0;
    int lrow = 0;
    int prow = -1;
};

// Phase 4A W4.8 (E5-P0): Pure-CPU dual-buffer fence63 ring state machine (0 device dependency).
// Slot 0/1 alternate; if the slot about to be reused is still in flight on the chain fence63, the caller
// must drain_fence63_sync() before writing, guaranteeing zero cross-layer staging overwrite.
struct HostKvFence63RingState {
    bool in_flight[2] = {false, false};
    uint8_t next_buf = 0;
    uint64_t sync_drains = 0;  // telemetry counter (L0 tests assert 0 in steady state)

    uint8_t acquire_slot(bool& out_need_drain) noexcept {
        const uint8_t buf = uint8_t(next_buf & 1u);
        if (in_flight[buf]) {
            out_need_drain = true;
            in_flight[0] = false;
            in_flight[1] = false;
            ++sync_drains;
        } else {
            out_need_drain = false;
        }
        return buf;
    }
    void commit_slot(uint8_t buf) noexcept {
        in_flight[buf & 1u] = true;
        next_buf = uint8_t((buf ^ 1u) & 1u);
    }
    void mark_drained() noexcept {
        in_flight[0] = false;
        in_flight[1] = false;
    }
    bool any_in_flight() const noexcept { return in_flight[0] || in_flight[1]; }
    void reset() noexcept {
        in_flight[0] = false;
        in_flight[1] = false;
        next_buf = 0;
        sync_drains = 0;
    }
};

struct HostKvSlotMeta {
    // Phase 4A W4.8 (E5-P0): Physical Block Clock-LRU geometry (B = 16 rows per physical block).
    static constexpr int kPhysBlkShift = 4;
    static constexpr int kPhysBlkRows = 16;

    bool wrapped = false;
    int logical_cap = 0;
    int hbm_cap = 0;
    int valid_len = 0;
    int linear_filled = 0;       // strictly contiguous identity prefix [0 .. linear_filled)
    uint32_t alloc_cursor = 0;
    uint32_t blk_cursor = 0;     // Physical Block Clock-LRU scan cursor (in blocks)
    int32_t frontier_blk = -1;   // open contiguous-allocation frontier block (-1 = closed)
    uint8_t frontier_off = 0;    // next free row offset inside frontier_blk
    uint16_t cur_pin_epoch = 1;  // 16-bit epoch -> pin_epoch is 64 KiB @ R_dec=32768 (half L2 footprint!)
    uint32_t cur_miss_gen = 1;   // encoded as -int32_t(cur_miss_gen) inside logical_to_hbm (eliminates miss_epoch!)
    HostKvChunkStorage storage;
    std::vector<int32_t> logical_to_hbm;  // >= 0: resident physical row; < 0: absent (== -cur_miss_gen if missed this call)
    std::vector<int32_t> hbm_to_logical;  // size = hbm_cap
    std::vector<uint16_t> pin_epoch;      // size = hbm_cap
    std::vector<uint16_t> blk_pin_epoch;  // size = hbm_cap >> kPhysBlkShift (per-block pin epoch)
    std::vector<uint8_t> blk_ref;         // size = hbm_cap >> kPhysBlkShift (clock second-chance bit)

    void configure_meta(int lcap, int hcap, int blk_rows,
                        const HostKvChunkStorage::UnmapFn& unmap_fn = {},
                        HostKvSlabArena* slab_arena = nullptr,
                        int slot_affinity = -1) {
        wrapped = false;
        logical_cap = std::max(0, lcap);
        hbm_cap = std::max(0, hcap);
        valid_len = 0;
        linear_filled = 0;
        alloc_cursor = 0u;
        blk_cursor = 0u;
        frontier_blk = -1;
        frontier_off = 0u;
        cur_pin_epoch = 1u;
        cur_miss_gen = 1u;
        storage.configure(logical_cap, blk_rows, unmap_fn, slab_arena, slot_affinity);
        logical_to_hbm.assign(size_t(logical_cap), -1);
        hbm_to_logical.assign(size_t(hbm_cap), -1);
        pin_epoch.assign(size_t(hbm_cap), uint16_t(0));
        const size_t nblk = size_t(hbm_cap >> kPhysBlkShift);
        blk_pin_epoch.assign(nblk, uint16_t(0));
        blk_ref.assign(nblk, uint8_t(0));
    }

    void clear_mappings() {
        for (int32_t lrow : hbm_to_logical) {
            if (lrow >= 0 && size_t(lrow) < logical_to_hbm.size()) {
                logical_to_hbm[size_t(lrow)] = -1;
            }
        }
        std::fill(hbm_to_logical.begin(), hbm_to_logical.end(), -1);
        std::fill(pin_epoch.begin(), pin_epoch.end(), uint16_t(0));
        const size_t nblk = size_t(hbm_cap >> kPhysBlkShift);
        blk_pin_epoch.assign(nblk, uint16_t(0));
        blk_ref.assign(nblk, uint8_t(0));
        cur_pin_epoch = 1u;
        advance_miss_gen();
        valid_len = 0;
        linear_filled = 0;
        wrapped = false;
        alloc_cursor = 0u;
        blk_cursor = 0u;
        frontier_blk = -1;
        frontier_off = 0u;
    }

    void resize_hbm_cap(int new_hcap) {
        for (int32_t lrow : hbm_to_logical) {
            if (lrow >= 0 && size_t(lrow) < logical_to_hbm.size()) {
                logical_to_hbm[size_t(lrow)] = -1;
            }
        }
        hbm_cap = std::max(0, new_hcap);
        hbm_to_logical.assign(size_t(hbm_cap), -1);
        pin_epoch.assign(size_t(hbm_cap), uint16_t(0));
        const size_t nblk = size_t(hbm_cap >> kPhysBlkShift);
        blk_pin_epoch.assign(nblk, uint16_t(0));
        blk_ref.assign(nblk, uint8_t(0));
        cur_pin_epoch = 1u;
        advance_miss_gen();
        alloc_cursor = 0u;
        blk_cursor = 0u;
        frontier_blk = -1;
        frontier_off = 0u;
        linear_filled = 0;
    }

    void advance_pin_epoch() {
        if (++cur_pin_epoch == 0u) {
            std::fill(pin_epoch.begin(), pin_epoch.end(), uint16_t(0));
            std::fill(blk_pin_epoch.begin(), blk_pin_epoch.end(), uint16_t(0));
            cur_pin_epoch = 1u;
        }
    }

    // Phase 4A W4.8: record an out-of-band direct write into physical row `prow` (decode ingest):
    // marks the containing physical block referenced (clock second chance) and closes an open frontier
    // so Tier-1 contiguous allocation never overwrites a freshly written row.
    void note_direct_prow_write(int prow) noexcept {
        if (prow < 0) return;
        const int blk = prow >> kPhysBlkShift;
        if (size_t(blk) < blk_ref.size()) blk_ref[size_t(blk)] = 1u;
        if (frontier_blk == blk) {
            frontier_blk = -1;
            frontier_off = 0u;
        }
    }

    void advance_miss_gen() {
        // Reserve -1 exclusively as the absent sentinel in logical_to_hbm[]; valid m_tag = -int32_t(cur_miss_gen)
        // must stay strictly in [-0x7FFFFFFD, -2] so absent entries (-1) never collide with m_tag after wraparound!
        if (++cur_miss_gen >= 0x7FFFFFFEu) {
            for (int32_t& v : logical_to_hbm) {
                if (v < 0) v = -1;
            }
            cur_miss_gen = 2u;
        }
    }

    // Post-9C L5: Hazard-free Host-RAM row relocation for C1 tree commit under host_offload=1 (0 PCIe, <1 us).
    // Snapshots all src_lrows[0..n_pairs-1], writes dst_lrows[0..n_pairs-1], invalidates modified & stale
    // HBM cache mappings, sets wrapped=true when n_pairs > 0, and truncates valid_len = new_valid_len (if >= 0).
    // Returns newly allocated private Host RAM bytes.
    size_t relocate_committed_rows(const int* src_lrows, const int* dst_lrows,
                                   int n_pairs, int new_valid_len) {
        constexpr int kMaxPairs = 16;
        if (n_pairs < 0 || n_pairs > kMaxPairs) {
            throw std::out_of_range("host_kv_offload: relocate_committed_rows n_pairs out of range");
        }
        size_t added = 0;
        if (n_pairs > 0) {
            if (!src_lrows || !dst_lrows) {
                throw std::invalid_argument("host_kv_offload: relocate_committed_rows null pair pointers");
            }
            alignas(64) uint8_t tmp_d[kMaxPairs * HostKvChunkStorage::kCmpDataBytes];
            alignas(64) uint8_t tmp_s[kMaxPairs * HostKvChunkStorage::kCmpScBytes];
            for (int i = 0; i < n_pairs; ++i) {
                const int sr = src_lrows[i];
                const int dr = dst_lrows[i];
                if (sr < 0 || sr >= logical_cap || dr < 0 || dr >= logical_cap) {
                    throw std::out_of_range("host_kv_offload: relocate_committed_rows row out of logical bounds");
                }
                storage.read_contiguous(sr, 1,
                                        tmp_d + size_t(i) * HostKvChunkStorage::kCmpDataBytes,
                                        tmp_s + size_t(i) * HostKvChunkStorage::kCmpScBytes);
            }
            for (int i = 0; i < n_pairs; ++i) {
                const int dr = dst_lrows[i];
                added += storage.write_contiguous(dr, 1,
                                                  tmp_d + size_t(i) * HostKvChunkStorage::kCmpDataBytes,
                                                  tmp_s + size_t(i) * HostKvChunkStorage::kCmpScBytes);
                const int prow = logical_to_hbm[size_t(dr)];
                if (prow >= 0 && prow < int(hbm_to_logical.size()) && hbm_to_logical[size_t(prow)] == dr) {
                    hbm_to_logical[size_t(prow)] = -1;
                }
                logical_to_hbm[size_t(dr)] = -1;
            }
            // HBM was not patched in-place -> mark table wrapped so identity_resident fast-path stays safe.
            wrapped = true;
            linear_filled = 0;
        }
        if (new_valid_len >= 0) {
            const int clamped = std::min(new_valid_len, logical_cap);
            if (clamped < valid_len) {
                const int hi = std::min(valid_len, int(logical_to_hbm.size()));
                for (int lrow = clamped; lrow < hi; ++lrow) {
                    const int prow = logical_to_hbm[size_t(lrow)];
                    if (prow >= 0 && prow < int(hbm_to_logical.size()) && hbm_to_logical[size_t(prow)] == lrow) {
                        hbm_to_logical[size_t(prow)] = -1;
                    }
                    logical_to_hbm[size_t(lrow)] = -1;
                }
            }
            valid_len = clamped;
            linear_filled = std::min(linear_filled, clamped);
        }
        return added;
    }

    bool is_identity_resident() const noexcept {
        return !wrapped && valid_len <= hbm_cap && linear_filled == valid_len;
    }
};

struct HostKvRemapScratch {
    static constexpr int kMaxTrackedSlots = 128;
    struct SlotStat {
        int pinned = 0;
        int misses = 0;
        uint64_t raw_lookups = 0;
        uint64_t raw_hits = 0;
        bool overflow = false;
    };
    std::vector<int16_t> slot_to_ui;
    int uniq_slots[kMaxTrackedSlots]{};
    int slot_tok_cnt[kMaxTrackedSlots]{};
    int slot_tok_off[kMaxTrackedSlots + 1]{};
    std::vector<int> slot_tok_list;
    int id_uis[kMaxTrackedSlots]{};
    int act_uis[kMaxTrackedSlots]{};
    int act_order[kMaxTrackedSlots]{};
    SlotStat act_stats[kMaxTrackedSlots]{};
    std::vector<HostKvMissItem> per_slot_misses[kMaxTrackedSlots];
};

struct HostKvRemapOutcome {
    bool ok = true;
    int overflow_need = 0;
    int overflow_cap = 0;
    uint64_t raw_lookups = 0;
    uint64_t raw_hits = 0;
    uint64_t unique_hits = 0;
    uint64_t unique_misses = 0;
    int identity_slots_skipped = 0;
    int active_slots_processed = 0;
};

// Lock-free per-slot parallel remap core:
//   - Identity-resident slots (!wrapped && valid_len <= hbm_cap && linear_filled == valid_len):
//     O(1) fast-path (0 lookups, 0 Clock-LRU work, direct 2 KiB memcpy to remap_dst).
//   - Non-resident slots (>= 2 active slots -> parallelized across NumaThreadPool with strictly disjoint
//     per-slot metadata, per-slot miss lists, and per-slot remap_dst token slices; 0 locks, deterministic order).
//   - Overflow-safe: when any active slot could exceed hbm_cap (toks_for_slot * kTopK > hbm_cap), runs a
//     2-phase check across all slots BEFORE mutating any resident mapping (>= 0), guaranteeing atomic rollback.
template <typename TableGetter>
inline HostKvRemapOutcome host_kv_remap_batch(TableGetter&& get_table,
                                              int max_slots,
                                              const int* tok_slots,
                                              int tok_count,
                                              const int32_t* src_logical,
                                              int32_t* remap_dst,
                                              std::vector<HostKvMissItem>& out_misses,
                                              HostKvRemapScratch& sc,
                                              NumaThreadPool* pool,
                                              bool throw_on_overflow,
                                              size_t topk = 512u) {
    HostKvRemapOutcome out{};
    out_misses.clear();
    if (tok_count <= 0) return out;

    if (int(sc.slot_to_ui.size()) < max_slots) {
        sc.slot_to_ui.assign(size_t(std::max(1, max_slots)), int16_t(-1));
    }

    // Stage 0: O(tok_count) slot grouping & CSR token list construction (zero linear slot scans!)
    int n_uslots = 0;
    for (int t = 0; t < tok_count; ++t) {
        const int sl = tok_slots ? tok_slots[t] : 0;
        if (sl < 0 || sl >= max_slots) {
            if (remap_dst && src_logical) {
                std::memcpy(remap_dst + size_t(t) * topk, src_logical + size_t(t) * topk, topk * sizeof(int32_t));
            }
            continue;
        }
        int ui = sc.slot_to_ui[size_t(sl)];
        if (ui < 0) {
            if (n_uslots >= HostKvRemapScratch::kMaxTrackedSlots) {
                for (int i = 0; i < n_uslots; ++i) sc.slot_to_ui[size_t(sc.uniq_slots[i])] = int16_t(-1);
                throw std::runtime_error("host_kv_offload: unique slots in batch exceed kMaxTrackedSlots (128)");
            }
            ui = n_uslots++;
            sc.slot_to_ui[size_t(sl)] = int16_t(ui);
            sc.uniq_slots[ui] = sl;
            sc.slot_tok_cnt[ui] = 0;
        }
        ++sc.slot_tok_cnt[ui];
    }

    int off = 0;
    for (int ui = 0; ui < n_uslots; ++ui) {
        sc.slot_tok_off[ui] = off;
        off += sc.slot_tok_cnt[ui];
        sc.slot_tok_cnt[ui] = 0;
    }
    sc.slot_tok_off[n_uslots] = off;
    if (int(sc.slot_tok_list.size()) < off) sc.slot_tok_list.resize(size_t(off));
    for (int t = 0; t < tok_count; ++t) {
        const int sl = tok_slots ? tok_slots[t] : 0;
        if (sl < 0 || sl >= max_slots) continue;
        const int ui = sc.slot_to_ui[size_t(sl)];
        sc.slot_tok_list[size_t(sc.slot_tok_off[ui] + sc.slot_tok_cnt[ui]++)] = t;
    }
    // Reset only touched entries of slot_to_ui (O(n_uslots))
    for (int ui = 0; ui < n_uslots; ++ui) {
        sc.slot_to_ui[size_t(sc.uniq_slots[ui])] = int16_t(-1);
    }

    // Partition into Identity-Resident (O(1) fast-path) vs Non-Resident Active slots
    int n_id = 0;
    int n_act = 0;
    bool can_overflow = false;
    for (int ui = 0; ui < n_uslots; ++ui) {
        const auto& tbl = get_table(sc.uniq_slots[ui]);
        if (tbl.is_identity_resident()) {
            sc.id_uis[n_id++] = ui;
        } else {
            sc.act_uis[n_act++] = ui;
            if (size_t(sc.slot_tok_cnt[ui]) * topk > size_t(tbl.hbm_cap)) {
                can_overflow = true;
            }
        }
    }
    out.identity_slots_skipped = n_id;
    out.active_slots_processed = n_act;

    auto copy_id_slot = [&](int ii) {
        if (!remap_dst || !src_logical) return;
        const int ui = sc.id_uis[ii];
        const int beg = sc.slot_tok_off[ui];
        const int end = sc.slot_tok_off[ui + 1];
        for (int p = beg; p < end; ++p) {
            const int t = sc.slot_tok_list[size_t(p)];
            std::memcpy(remap_dst + size_t(t) * topk, src_logical + size_t(t) * topk, topk * sizeof(int32_t));
        }
    };

    auto lookup_slot = [&](int ai) {
        const int ui = sc.act_uis[ai];
        const int sl = sc.uniq_slots[ui];
        auto& tbl = get_table(sl);
        tbl.advance_pin_epoch();
        tbl.advance_miss_gen();
        const uint16_t p_ep = tbl.cur_pin_epoch;
        const int32_t m_tag = -int32_t(tbl.cur_miss_gen);
        int32_t* __restrict l2h = tbl.logical_to_hbm.data();
        uint16_t* __restrict pep = tbl.pin_epoch.data();
        const size_t nblk_u = size_t(tbl.hbm_cap >> HostKvSlotMeta::kPhysBlkShift);
        uint16_t* __restrict bpep = nblk_u ? tbl.blk_pin_epoch.data() : nullptr;
        uint8_t* __restrict bref = nblk_u ? tbl.blk_ref.data() : nullptr;
        const uint32_t lcap_u = uint32_t(tbl.logical_cap);
        auto& sm = sc.per_slot_misses[ai];
        sm.clear();

        int pinned = 0;
        uint64_t lookups = 0;
        uint64_t hits = 0;
        const int beg = sc.slot_tok_off[ui];
        const int end = sc.slot_tok_off[ui + 1];
        for (int p = beg; p < end; ++p) {
            const int t = sc.slot_tok_list[size_t(p)];
            const int32_t* __restrict row = src_logical + size_t(t) * topk;
            for (size_t j = 0; j < topk; ++j) {
#if defined(__GNUC__) || defined(__clang__)
                if (j + 8u < topk) {
                    const uint32_t pf = uint32_t(row[j + 8u]);
                    if (pf < lcap_u) __builtin_prefetch(&l2h[pf], 0, 1);
                }
#endif
                const int lrow = row[j];
                if (uint32_t(lrow) >= lcap_u) continue;
                ++lookups;
                const int32_t val = l2h[size_t(lrow)];
                if (val >= 0) {
                    if (pep[size_t(val)] != p_ep) {
                        pep[size_t(val)] = p_ep;
                        ++pinned;
                    }
                    if (nblk_u > 0u) {
                        const uint32_t vb = uint32_t(val) >> HostKvSlotMeta::kPhysBlkShift;
                        if (size_t(vb) < nblk_u) {
                            bpep[vb] = p_ep;
                            bref[vb] = 1u;
                        }
                    }
                    ++hits;
                } else if (val != m_tag) {
                    l2h[size_t(lrow)] = m_tag;
                    sm.push_back({sl, lrow, -1});
                }
            }
        }
        auto& st = sc.act_stats[ai];
        st.pinned = pinned;
        st.misses = int(sm.size());
        st.raw_lookups = lookups;
        st.raw_hits = hits;
        st.overflow = (pinned + int(sm.size()) > tbl.hbm_cap);
    };

    auto evict_sort_remap_slot = [&](int ai) {
        const int ui = sc.act_uis[ai];
        const int sl = sc.uniq_slots[ui];
        auto& tbl = get_table(sl);
        const int hcap = tbl.hbm_cap;
        const uint32_t hcap_u = uint32_t(hcap);
        const uint16_t p_ep = tbl.cur_pin_epoch;
        int32_t* __restrict l2h = tbl.logical_to_hbm.data();
        int32_t* __restrict h2l = tbl.hbm_to_logical.data();
        uint16_t* __restrict pep = tbl.pin_epoch.data();
        uint32_t cursor = tbl.alloc_cursor;
        auto& sm = sc.per_slot_misses[ai];
        const size_t nblk_u = size_t(hcap >> HostKvSlotMeta::kPhysBlkShift);
        uint16_t* __restrict bpep = nblk_u ? tbl.blk_pin_epoch.data() : nullptr;
        uint8_t* __restrict bref = nblk_u ? tbl.blk_ref.data() : nullptr;
        uint32_t blk_cursor = tbl.blk_cursor;
        int32_t frontier_blk = tbl.frontier_blk;
        uint8_t frontier_off = tbl.frontier_off;

        if (!sm.empty()) {
            // Phase 4A W4.8 (E5-P0): Physical Block Clock-LRU (Tier-1) + single-row Clock-LRU fallback (Tier-2).
            if (nblk_u > 0u) {
                if (frontier_blk >= 0 && size_t(frontier_blk) < nblk_u &&
                    frontier_off < uint8_t(HostKvSlotMeta::kPhysBlkRows)) {
                    if (bpep[size_t(frontier_blk)] != p_ep) {
                        // Fresh this step: pin the block now so rows [frontier_off .. 16) are allocatable.
                        bpep[size_t(frontier_blk)] = p_ep;
                        bref[size_t(frontier_blk)] = 1u;
                    } else {
                        // A row in this block was hit this step -> close so no pinned row is overwritten.
                        frontier_blk = -1;
                        frontier_off = 0u;
                    }
                } else {
                    frontier_blk = -1;
                    frontier_off = 0u;
                }
            } else {
                frontier_blk = -1;
                frontier_off = 0u;
            }
            auto pick_cold_block = [&]() -> int32_t {
                if (nblk_u == 0u) return -1;
                const uint32_t nb = uint32_t(nblk_u);
                uint32_t bcur = blk_cursor;
                // Pass 0: Clock second-chance — first unpinned block whose reference bit is already 0.
                for (uint32_t i = 0; i < nb; ++i) {
                    const uint32_t b = bcur;
                    if (++bcur == nb) bcur = 0u;
                    if (bpep[b] == p_ep) continue;
                    if (bref[b] == 0u) {
                        blk_cursor = bcur;
                        return int32_t(b);
                    }
                    bref[b] = 0u;  // consume second chance on skipped unpinned blocks
                }
                // Pass 1: any unpinned block.
                for (uint32_t i = 0; i < nb; ++i) {
                    const uint32_t b = bcur;
                    if (++bcur == nb) bcur = 0u;
                    if (bpep[b] != p_ep) {
                        blk_cursor = bcur;
                        return int32_t(b);
                    }
                }
                return -1;
            };
            for (auto& m : sm) {
                int prow = -1;
                if (nblk_u > 0u) {
                    if (frontier_blk < 0 || frontier_off >= uint8_t(HostKvSlotMeta::kPhysBlkRows)) {
                        const int32_t nb = pick_cold_block();
                        if (nb >= 0) {
                            bpep[size_t(nb)] = p_ep;
                            bref[size_t(nb)] = 1u;
                            frontier_blk = nb;
                            frontier_off = 0u;
                        }
                    }
                    if (frontier_blk >= 0 && frontier_off < uint8_t(HostKvSlotMeta::kPhysBlkRows)) {
                        prow = (frontier_blk << HostKvSlotMeta::kPhysBlkShift) + int(frontier_off);
                        frontier_off = uint8_t(frontier_off + 1u);
                        if (frontier_off >= uint8_t(HostKvSlotMeta::kPhysBlkRows)) {
                            frontier_blk = -1;
                            frontier_off = 0u;
                        }
                    }
                }
                if (prow < 0) {
                    // Tier-2 single-row Clock-LRU fallback (every block has >= 1 pinned row, or nblk == 0).
                    for (int probe = 0; probe < hcap; ++probe) {
                        const int cand = int(cursor);
                        if (++cursor == hcap_u) cursor = 0u;
                        if (pep[size_t(cand)] != p_ep) {
                            prow = cand;
                            break;
                        }
                    }
                    if (prow < 0) {
                        throw std::runtime_error("host_kv_offload: internal clock-LRU allocation invariant violated");
                    }
                    const int pblk = prow >> HostKvSlotMeta::kPhysBlkShift;
                    if (size_t(pblk) < nblk_u) {
                        bpep[size_t(pblk)] = p_ep;
                        bref[size_t(pblk)] = 1u;
                    }
                    if (frontier_blk == pblk) {
                        frontier_blk = -1;
                        frontier_off = 0u;
                    }
                }
                const int old_l = h2l[size_t(prow)];
                if (old_l >= 0 && l2h[size_t(old_l)] == prow) {
                    l2h[size_t(old_l)] = -1;
                }
                if (prow != m.lrow || (old_l >= 0 && old_l != m.lrow)) {
                    tbl.wrapped = true;
                    tbl.linear_filled = 0;
                }
                h2l[size_t(prow)] = m.lrow;
                l2h[size_t(m.lrow)] = prow;
                pep[size_t(prow)] = p_ep;
                m.prow = prow;
            }
        }
        tbl.alloc_cursor = cursor;
        tbl.blk_cursor = blk_cursor;
        tbl.frontier_blk = frontier_blk;
        tbl.frontier_off = frontier_off;

        if (sm.size() > 1u) {
            std::sort(sm.begin(), sm.end(), [](const HostKvMissItem& a, const HostKvMissItem& b) {
                return a.prow < b.prow;
            });
        }

        if (remap_dst && src_logical) {
            const uint32_t lcap_u = uint32_t(tbl.logical_cap);
            const int beg = sc.slot_tok_off[ui];
            const int end = sc.slot_tok_off[ui + 1];
            for (int p = beg; p < end; ++p) {
                const int t = sc.slot_tok_list[size_t(p)];
                const int32_t* __restrict srow = src_logical + size_t(t) * topk;
                int32_t* __restrict drow = remap_dst + size_t(t) * topk;
                for (size_t j = 0; j < topk; ++j) {
#if defined(__GNUC__) || defined(__clang__)
                    if (j + 8u < topk) {
                        const uint32_t pf = uint32_t(srow[j + 8u]);
                        if (pf < lcap_u) __builtin_prefetch(&l2h[pf], 0, 1);
                    }
#endif
                    const int lrow = srow[j];
                    drow[j] = (uint32_t(lrow) < lcap_u) ? l2h[size_t(lrow)] : lrow;
                }
            }
        }
    };

    if (!can_overflow) {
        // Fast single-pass parallel path (100% of production decode: max unique rows <= K*512 <= R_dec!)
        if (pool && pool->num_threads() > 1 && n_act >= 2) {
            std::atomic<int> next_ai{0};
            pool->run([&](int tid, int nt) {
                for (;;) {
                    const int ai = next_ai.fetch_add(1, std::memory_order_relaxed);
                    if (ai >= n_act) break;
                    lookup_slot(ai);
                    evict_sort_remap_slot(ai);
                }
                if (n_id > 0) {
                    const int i0 = (n_id * tid) / nt;
                    const int i1 = (n_id * (tid + 1)) / nt;
                    for (int ii = i0; ii < i1; ++ii) copy_id_slot(ii);
                }
            });
        } else {
            for (int ai = 0; ai < n_act; ++ai) {
                lookup_slot(ai);
                evict_sort_remap_slot(ai);
            }
            for (int ii = 0; ii < n_id; ++ii) copy_id_slot(ii);
        }
    } else {
        // Overflow-possible two-phase path: check all active slots BEFORE mutating any resident mapping!
        if (pool && pool->num_threads() > 1 && n_act >= 2) {
            std::atomic<int> next_ai{0};
            pool->run([&](int, int) {
                for (;;) {
                    const int ai = next_ai.fetch_add(1, std::memory_order_relaxed);
                    if (ai >= n_act) break;
                    lookup_slot(ai);
                }
            });
        } else {
            for (int ai = 0; ai < n_act; ++ai) lookup_slot(ai);
        }
        for (int ai = 0; ai < n_act; ++ai) {
            if (sc.act_stats[ai].overflow) {
                const auto& tbl = get_table(sc.uniq_slots[sc.act_uis[ai]]);
                out.ok = false;
                out.overflow_need = sc.act_stats[ai].pinned + sc.act_stats[ai].misses;
                out.overflow_cap = tbl.hbm_cap;
                if (throw_on_overflow) {
                    throw std::runtime_error("host_kv_offload: HBM hot-row cache capacity exhausted by single batch (" +
                                             std::to_string(out.overflow_need) + " > " +
                                             std::to_string(out.overflow_cap) + ")");
                }
                return out;
            }
        }
        if (pool && pool->num_threads() > 1 && n_act >= 2) {
            std::atomic<int> next_ai{0};
            pool->run([&](int tid, int nt) {
                for (;;) {
                    const int ai = next_ai.fetch_add(1, std::memory_order_relaxed);
                    if (ai >= n_act) break;
                    evict_sort_remap_slot(ai);
                }
                if (n_id > 0) {
                    const int i0 = (n_id * tid) / nt;
                    const int i1 = (n_id * (tid + 1)) / nt;
                    for (int ii = i0; ii < i1; ++ii) copy_id_slot(ii);
                }
            });
        } else {
            for (int ai = 0; ai < n_act; ++ai) evict_sort_remap_slot(ai);
            for (int ii = 0; ii < n_id; ++ii) copy_id_slot(ii);
        }
    }

    // Deterministic (slot ASC, prow ASC) miss list merge (each per_slot_misses[ai] is already sorted by prow ASC!)
    size_t total_misses = 0;
    for (int ai = 0; ai < n_act; ++ai) {
        sc.act_order[ai] = ai;
        const auto& st = sc.act_stats[ai];
        out.raw_lookups += st.raw_lookups;
        out.raw_hits += st.raw_hits;
        out.unique_hits += uint64_t(st.pinned);
        out.unique_misses += uint64_t(st.misses);
        total_misses += sc.per_slot_misses[ai].size();
    }
    if (total_misses > 0) {
        if (n_act > 1) {
            std::sort(sc.act_order, sc.act_order + n_act, [&](int a, int b) {
                return sc.uniq_slots[sc.act_uis[a]] < sc.uniq_slots[sc.act_uis[b]];
            });
        }
        if (out_misses.capacity() < total_misses) out_misses.reserve(total_misses);
        for (int k = 0; k < n_act; ++k) {
            const auto& sm = sc.per_slot_misses[sc.act_order[k]];
            out_misses.insert(out_misses.end(), sm.begin(), sm.end());
        }
    }
    return out;
}

}  // namespace g2m
