// SPDX-License-Identifier: Apache-2.0
// Pure-host Gaudi2 Host PMMU (THP 2 MiB vs 4 KiB pool), Compute EDMA PCIe access
// fail-fast guards (G2-BUG-06 / G2-BUG-31), and >1 GiB PDMA chunking helper.
// Zero SynapseAI / hlthunk / SCAL dependencies; unit-tested directly on CPU L0.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif

namespace g2m {

// Gaudi2 Host PMMU device VAs live inside [0xfff0_0000_0000_0000, 0xfff0_ffff_ffff_ffff].
//   - (dev_va >> 47) == 0x1ffe1 -> 2 MiB THP hugepage PMMU pool (fast path)
//   - (dev_va >> 47) == 0x1ffe0 -> 4 KiB PMMU fallback pool (G2-BUG-31 stall risk)
// TPC and MME can read/write Host PMMU directly over PCIe, whereas Compute EDMA
// is hardware-blocked from PCIe access and faults with EIO / soft reset (G2-BUG-06).
inline constexpr uint64_t kGaudi2HostPmmuLo = 0xfff0000000000000ull;
inline constexpr uint64_t kGaudi2HostPmmuHi = 0xfff0ffffffffffffull;
inline constexpr uint64_t kGaudi2HostPmmu2mTag = 0x1ffe1ull;
inline constexpr uint64_t kGaudi2HostPmmu4kTag = 0x1ffe0ull;
inline constexpr size_t kGaudi2HugePageBytes = 2ull << 20;
inline constexpr size_t kPdmaMaxSingleChunkBytes = 1ull << 30;  // 1 GiB hardware-safe single PDMA bound

[[nodiscard]] inline constexpr bool is_gaudi2_host_pmmu_addr(uint64_t addr) noexcept {
    return (addr >> 48) == 0xfff0ull;
}

[[nodiscard]] inline constexpr bool is_hugepage_mapped(uint64_t dev_va) noexcept {
    return (dev_va >> 47) == kGaudi2HostPmmu2mTag;
}

[[nodiscard]] inline constexpr bool is_4k_pmmu_mapped(uint64_t dev_va) noexcept {
    return (dev_va >> 47) == kGaudi2HostPmmu4kTag;
}

// Fail-closed range intersection check for [addr, addr + bytes) against the Gaudi2
// Host PMMU aperture [0xfff0_0000_0000_0000, 0xfff0_ffff_ffff_ffff].
// Returns false for zero-length ranges and true on uint64_t wraparound overflow.
[[nodiscard]] inline constexpr bool range_touches_host_pmmu(uint64_t addr, uint64_t bytes) noexcept {
    if (bytes == 0ull) return false;
    const uint64_t last_off = bytes - 1ull;
    if (last_off > std::numeric_limits<uint64_t>::max() - addr) return true;
    const uint64_t hi_addr = addr + last_off;
    return addr <= kGaudi2HostPmmuHi && hi_addr >= kGaudi2HostPmmuLo;
}

inline void require_edma_non_host_pmmu(uint64_t src_addr, uint64_t dst_addr, uint64_t bytes,
                                       const char* context) {
    const char* ctx = context ? context : "edma";
    if (bytes > 0ull) {
        const uint64_t last_off = bytes - 1ull;
        if (last_off > std::numeric_limits<uint64_t>::max() - src_addr ||
            last_off > std::numeric_limits<uint64_t>::max() - dst_addr) {
            throw std::invalid_argument(
                std::string(ctx) + ": Compute EDMA address range overflows 64-bit VA space");
        }
    }
    if (is_gaudi2_host_pmmu_addr(src_addr) || is_gaudi2_host_pmmu_addr(dst_addr) ||
        range_touches_host_pmmu(src_addr, bytes) || range_touches_host_pmmu(dst_addr, bytes)) {
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "%s: Gaudi2 Compute EDMA cannot access Host PMMU PCIe range (0xfff0_...; G2-BUG-06) "
            "[src=0x%llx dst=0x%llx bytes=%llu]",
            ctx,
            static_cast<unsigned long long>(src_addr),
            static_cast<unsigned long long>(dst_addr),
            static_cast<unsigned long long>(bytes));
        throw std::invalid_argument(buf);
    }
}

struct HostPcieMapStats {
    uint64_t calls = 0;
    uint64_t hits_2m = 0;
    uint64_t fallbacks_4k = 0;
    uint64_t fallbacks_4k_large = 0;  // >= 2 MiB requests that degraded off 0x1ffe1
    uint64_t other_va = 0;
    uint64_t map_failures = 0;
    uint64_t bytes_2m = 0;
    uint64_t bytes_4k = 0;
    uint64_t bytes_4k_large = 0;
    uint64_t thp_collapse_retries = 0;
    uint64_t thp_collapse_recovered = 0;
};

struct HostPcieMapAtomicCounters {
    std::atomic<uint64_t> calls{0};
    std::atomic<uint64_t> hits_2m{0};
    std::atomic<uint64_t> fallbacks_4k{0};
    std::atomic<uint64_t> fallbacks_4k_large{0};
    std::atomic<uint64_t> other_va{0};
    std::atomic<uint64_t> map_failures{0};
    std::atomic<uint64_t> bytes_2m{0};
    std::atomic<uint64_t> bytes_4k{0};
    std::atomic<uint64_t> bytes_4k_large{0};
    std::atomic<uint64_t> thp_collapse_retries{0};
    std::atomic<uint64_t> thp_collapse_recovered{0};

    // Classifies one map_host_pcie result; returns true when caller should emit a degradation warning.
    bool record(uint64_t dev_va, size_t bytes) noexcept {
        calls.fetch_add(1u, std::memory_order_relaxed);
        if (dev_va == 0ull) {
            map_failures.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        if (is_hugepage_mapped(dev_va)) {
            hits_2m.fetch_add(1u, std::memory_order_relaxed);
            bytes_2m.fetch_add(uint64_t(bytes), std::memory_order_relaxed);
            return false;
        }
        if (is_4k_pmmu_mapped(dev_va)) {
            fallbacks_4k.fetch_add(1u, std::memory_order_relaxed);
            bytes_4k.fetch_add(uint64_t(bytes), std::memory_order_relaxed);
            if (bytes >= kGaudi2HugePageBytes) {
                fallbacks_4k_large.fetch_add(1u, std::memory_order_relaxed);
                bytes_4k_large.fetch_add(uint64_t(bytes), std::memory_order_relaxed);
                return true;
            }
            return false;
        }
        other_va.fetch_add(1u, std::memory_order_relaxed);
        return bytes >= kGaudi2HugePageBytes;
    }

    HostPcieMapStats snapshot() const noexcept {
        HostPcieMapStats out;
        out.calls = calls.load(std::memory_order_relaxed);
        out.hits_2m = hits_2m.load(std::memory_order_relaxed);
        out.fallbacks_4k = fallbacks_4k.load(std::memory_order_relaxed);
        out.fallbacks_4k_large = fallbacks_4k_large.load(std::memory_order_relaxed);
        out.other_va = other_va.load(std::memory_order_relaxed);
        out.map_failures = map_failures.load(std::memory_order_relaxed);
        out.bytes_2m = bytes_2m.load(std::memory_order_relaxed);
        out.bytes_4k = bytes_4k.load(std::memory_order_relaxed);
        out.bytes_4k_large = bytes_4k_large.load(std::memory_order_relaxed);
        out.thp_collapse_retries = thp_collapse_retries.load(std::memory_order_relaxed);
        out.thp_collapse_recovered = thp_collapse_recovered.load(std::memory_order_relaxed);
        return out;
    }
};

// Pure eligibility check for 2 MiB THP Host PMMU promotion (G2-BUG-31).
// The kernel driver requires every scatterlist segment to be 2 MiB-aligned and a multiple of 2 MiB;
// therefore both the host VA and byte length must be >= 2 MiB and exact multiples of 2 MiB.
[[nodiscard]] inline bool is_host_thp_2m_eligible(const void* host_ptr, size_t bytes) noexcept {
    if (!host_ptr || bytes < kGaudi2HugePageBytes) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(host_ptr);
    return ((addr & (kGaudi2HugePageBytes - 1u)) == 0u) &&
           ((bytes & (kGaudi2HugePageBytes - 1u)) == 0u);
}

struct HostThpPromoteResult {
    bool attempted = false;
    bool succeeded = false;
    int last_errno = 0;
    int attempts = 0;
};

// Synchronously promotes a faulted, 2 MiB-aligned anonymous host range into 2 MiB THP backing
// via MADV_HUGEPAGE + MADV_COLLAPSE (Linux 6.1+). Never mutates user payload bytes and preserves
// the exact virtual address (safe for in-place recovery on live buffers after unpinning).
inline HostThpPromoteResult promote_host_thp_2m(void* host_ptr, size_t bytes, int max_attempts = 2) noexcept {
    HostThpPromoteResult res{};
    if (!is_host_thp_2m_eligible(host_ptr, bytes) || max_attempts <= 0) {
        res.last_errno = EINVAL;
        return res;
    }
#if defined(__linux__)
#ifdef MADV_HUGEPAGE
    (void)::madvise(host_ptr, bytes, MADV_HUGEPAGE);
#endif
#ifdef MADV_COLLAPSE
    res.attempted = true;
    for (int a = 1; a <= max_attempts; ++a) {
        res.attempts = a;
        errno = 0;
        if (::madvise(host_ptr, bytes, MADV_COLLAPSE) == 0) {
            res.succeeded = true;
            res.last_errno = 0;
            return res;
        }
        res.last_errno = errno;
        if (res.last_errno != EAGAIN && res.last_errno != ENOMEM && res.last_errno != EBUSY) {
            break;
        }
    }
#else
    res.last_errno = ENOSYS;
#endif
#else
    (void)host_ptr;
    (void)bytes;
    (void)max_attempts;
    res.last_errno = ENOSYS;
#endif
    return res;
}

// Verifies via /proc/self/maps that the entire [host_ptr, host_ptr + bytes) range is covered
// contiguously ONLY by private anonymous VMAs (perms[3] == 'p' and empty pathname).
// Rejects MAP_SHARED (/dev/shm, memfd) and file-backed mappings so in-place MADV_COLLAPSE
// recovery can never disturb shared folios mapped by peer ranks (G2-BUG-31).
[[nodiscard]] inline bool is_host_private_anon_vma(const void* host_ptr, size_t bytes) noexcept {
#if defined(__linux__)
    if (!host_ptr || bytes == 0u) return false;
    const uint64_t target_lo = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host_ptr));
    const uint64_t target_hi = target_lo + uint64_t(bytes);
    if (target_hi <= target_lo) return false;
    std::FILE* fp = std::fopen("/proc/self/maps", "r");
    if (!fp) return false;
    char line[512];
    uint64_t cursor = target_lo;
    bool ok = true;
    while (cursor < target_hi && std::fgets(line, sizeof(line), fp) != nullptr) {
        unsigned long long lo = 0, hi = 0;
        char perms[8]{};
        unsigned long long offset = 0;
        char dev[32]{};
        unsigned long long inode = 0;
        int nread = 0;
        const int parsed = std::sscanf(line, "%llx-%llx %7s %llx %31s %llu%n",
                                       &lo, &hi, perms, &offset, dev, &inode, &nread);
        if (parsed < 6) continue;
        if (uint64_t(hi) <= cursor) continue;
        if (uint64_t(lo) > cursor) {
            ok = false;  // unmapped hole inside target range
            break;
        }
        // Check private flag ('p', NOT 's') and anonymous backing (inode == 0 and no pathname).
        const bool is_priv = (std::strlen(perms) >= 4u && perms[3] == 'p');
        const char* p = line + nread;
        while (*p == ' ' || *p == '\t') ++p;
        const bool is_anon_path = (*p == '\0' || *p == '\n' || *p == '\r');
        if (!is_priv || inode != 0ull || !is_anon_path) {
            ok = false;
            break;
        }
        cursor = std::min<uint64_t>(uint64_t(hi), target_hi);
    }
    std::fclose(fp);
    return ok && (cursor == target_hi);
#else
    (void)host_ptr;
    (void)bytes;
    return false;
#endif
}

struct HostThpSmapsStatus {
    bool checked = false;
    bool fully_huge = false;
    uint64_t vma_size_kb = 0;
    uint64_t anon_huge_kb = 0;
};

// Permissionless Linux /proc/self/smaps verification of 2 MiB AnonHugePages backing for [host_ptr, host_ptr + bytes).
// Handles ranges split across multiple adjacent VMAs by verifying contiguous coverage of the entire
// target interval and requiring every overlapping VMA to be 100% AnonHugePages-backed.
inline HostThpSmapsStatus verify_host_thp_2m_smaps(const void* host_ptr, size_t bytes) noexcept {
    HostThpSmapsStatus st{};
#if defined(__linux__)
    if (!host_ptr || bytes == 0u) return st;
    std::FILE* fp = std::fopen("/proc/self/smaps", "r");
    if (!fp) return st;
    const uint64_t target_lo = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(host_ptr));
    const uint64_t target_hi = target_lo + uint64_t(bytes);
    if (target_hi <= target_lo) {
        std::fclose(fp);
        return st;
    }
    char line[512];
    bool in_overlap = false;
    uint64_t cursor = target_lo;
    bool coverage_ok = true;
    bool all_overlapping_huge = true;
    uint64_t cur_sz_kb = 0, cur_ahp_kb = 0;
    uint64_t tot_sz_kb = 0, tot_ahp_kb = 0;
    int overlap_vmas = 0;

    auto finish_vma = [&]() {
        if (!in_overlap) return;
        tot_sz_kb += cur_sz_kb;
        tot_ahp_kb += cur_ahp_kb;
        if (cur_sz_kb == 0u || cur_ahp_kb < cur_sz_kb) {
            all_overlapping_huge = false;
        }
        in_overlap = false;
    };

    while (std::fgets(line, sizeof(line), fp) != nullptr) {
        unsigned long long lo = 0, hi = 0;
        char perms[8]{};
        if (std::sscanf(line, "%llx-%llx %7s", &lo, &hi, perms) == 3) {
            finish_vma();
            if (uint64_t(lo) >= target_hi) break;
            if (uint64_t(hi) <= target_lo) continue;
            if (uint64_t(lo) > cursor) {
                coverage_ok = false;
                break;
            }
            in_overlap = true;
            ++overlap_vmas;
            cur_sz_kb = 0;
            cur_ahp_kb = 0;
            cursor = std::min<uint64_t>(uint64_t(hi), target_hi);
            continue;
        }
        if (!in_overlap) continue;
        unsigned long long val = 0;
        if (std::sscanf(line, "Size: %llu kB", &val) == 1) {
            cur_sz_kb = uint64_t(val);
        } else if (std::sscanf(line, "AnonHugePages: %llu kB", &val) == 1) {
            cur_ahp_kb = uint64_t(val);
        }
    }
    finish_vma();
    std::fclose(fp);
    if (overlap_vmas > 0 && coverage_ok && cursor == target_hi) {
        st.checked = true;
        st.vma_size_kb = tot_sz_kb;
        st.anon_huge_kb = tot_ahp_kb;
        const uint64_t need_kb = uint64_t(bytes >> 10);
        st.fully_huge = all_overlapping_huge && (tot_sz_kb >= need_kb) && (tot_ahp_kb >= need_kb);
    }
#else
    (void)host_ptr;
    (void)bytes;
#endif
    return st;
}

struct HostPcieMapOutcome {
    uint64_t dev_va = 0;
    bool should_warn = false;
    bool thp_retry_attempted = false;
    bool thp_retry_recovered = false;
    bool thp_unmap_failed = false;
    bool thp_skipped_non_private_anon = false;
    bool thp_remap_failed = false;
    HostThpPromoteResult promote{};
};

// Pure, hardware-agnostic PCIe host-mapping wrapper with 1-shot unmap -> MADV_COLLAPSE -> remap recovery
// when a 2 MiB-aligned >= 2 MiB private anonymous buffer silently falls back into the 4 KiB PMMU pool
// (0x1ffe0; G2-BUG-31).
// - Unmapping BEFORE promote_fn is mandatory because pinned userptr pages cannot be collapsed in-kernel.
// - `unmap_fn(va)` MUST return either `void` or `bool` (true == unmap succeeded). `int`-returning callbacks
//   are rejected at compile time to prevent silently inverting C/POSIX 0==success semantics.
// - If `can_promote_fn(host_ptr, bytes)` returns false (e.g. MAP_SHARED /dev/shm or file-backed VMA),
//   recovery is skipped without touching the live mapping.
// - If `unmap_fn` returns false, recovery aborts preserving the original valid 4 KiB VA (zero aliasing/leak)
//   and does NOT increment `thp_collapse_retries`.
// - If the post-collapse remap transiently returns 0, one additional remap attempt is made before failing.
template <typename MapFn, typename UnmapFn, typename PromoteFn, typename CanPromoteFn>
uint64_t map_host_pcie_with_thp_recovery(void* host_ptr, size_t bytes,
                                         MapFn&& map_fn, UnmapFn&& unmap_fn, PromoteFn&& promote_fn,
                                         CanPromoteFn&& can_promote_fn,
                                         HostPcieMapAtomicCounters& counters,
                                         HostPcieMapOutcome* out = nullptr) {
    using UnmapRet = std::remove_cvref_t<decltype(unmap_fn(uint64_t{0}))>;
    static_assert(std::is_void_v<UnmapRet> || std::is_same_v<UnmapRet, bool>,
                  "map_host_pcie_with_thp_recovery: unmap_fn must return void or bool (true==success), "
                  "never int (to prevent 0==success inversion)");

    HostPcieMapOutcome res{};
    if (!host_ptr || bytes == 0u) {
        if (out) *out = res;
        return 0ull;
    }
    uint64_t va = map_fn(host_ptr, bytes);
    if (va != 0ull && is_4k_pmmu_mapped(va) && is_host_thp_2m_eligible(host_ptr, bytes)) {
        if (!can_promote_fn(host_ptr, bytes)) {
            res.thp_skipped_non_private_anon = true;
        } else {
            res.thp_retry_attempted = true;
            bool unmap_ok = true;
            if constexpr (std::is_same_v<UnmapRet, bool>) {
                unmap_ok = unmap_fn(va);
            } else {
                unmap_fn(va);
            }
            if (!unmap_ok) {
                res.thp_unmap_failed = true;
            } else {
                counters.thp_collapse_retries.fetch_add(1u, std::memory_order_relaxed);
                res.promote = promote_fn(host_ptr, bytes);
                va = map_fn(host_ptr, bytes);
                if (va == 0ull) {
                    // One transient remap retry so compaction pressure does not immediately destroy a mapping.
                    va = map_fn(host_ptr, bytes);
                }
                if (va == 0ull) {
                    res.thp_remap_failed = true;
                } else if (is_hugepage_mapped(va)) {
                    res.thp_retry_recovered = true;
                    counters.thp_collapse_recovered.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        }
    }
    res.dev_va = va;
    res.should_warn = counters.record(va, bytes);
    if (out) *out = res;
    return va;
}

template <typename MapFn, typename UnmapFn, typename PromoteFn>
uint64_t map_host_pcie_with_thp_recovery(void* host_ptr, size_t bytes,
                                         MapFn&& map_fn, UnmapFn&& unmap_fn, PromoteFn&& promote_fn,
                                         HostPcieMapAtomicCounters& counters,
                                         HostPcieMapOutcome* out = nullptr) {
    return map_host_pcie_with_thp_recovery(
        host_ptr, bytes,
        std::forward<MapFn>(map_fn),
        std::forward<UnmapFn>(unmap_fn),
        std::forward<PromoteFn>(promote_fn),
        [](const void*, size_t) noexcept -> bool { return true; },
        counters, out);
}

// Splits transfers larger than `max_chunk_bytes` (default 1 GiB) into sequential chunks
// with zero extra copy and full overflow checking. Any exception thrown by `copy_chunk`
// propagates immediately so partial transfers are never silently ignored.
template <typename CopyChunkFn>
void pdma_copy_chunked(uint64_t src, uint64_t dst, size_t bytes, CopyChunkFn&& copy_chunk,
                       size_t max_chunk_bytes = kPdmaMaxSingleChunkBytes) {
    if (max_chunk_bytes == 0u) {
        throw std::invalid_argument("pdma_copy_chunked: max_chunk_bytes must be > 0");
    }
    if (bytes == 0u) return;
    const uint64_t last_off = uint64_t(bytes - 1u);
    if (last_off > std::numeric_limits<uint64_t>::max() - src ||
        last_off > std::numeric_limits<uint64_t>::max() - dst) {
        throw std::invalid_argument("pdma_copy_chunked: address range overflows 64-bit space");
    }
    size_t off = 0u;
    while (off < bytes) {
        const size_t take = std::min(bytes - off, max_chunk_bytes);
        copy_chunk(src + uint64_t(off), dst + uint64_t(off), take);
        off += take;
    }
}

}  // namespace g2m
