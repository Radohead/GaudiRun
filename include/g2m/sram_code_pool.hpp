// SPDX-License-Identifier: Apache-2.0
// Pure-host Gaudi2 2 MiB on-chip SRAM TPC kernel code pool planner & bump allocator.
// Design invariants aligned to HL-225 Pitfall #41 (256 B align, <=25% SRAM cap,
// single 4 GiB VA window, FNV-1a + exact-byte dedup, zero eviction).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace g2m {

inline constexpr size_t kSramCodePoolAlign = 256u;
inline constexpr uint64_t kDefaultSramCodePoolBytes = 2ull << 20;  // 2 MiB

inline constexpr bool same_4g_va_window(uint64_t addr, size_t bytes) noexcept {
    if (bytes == 0u) return true;
    if (bytes > (1ull << 32)) return false;
    const uint64_t last_off = uint64_t(bytes - 1u);
    if (addr > std::numeric_limits<uint64_t>::max() - last_off) return false;
    return (addr >> 32) == ((addr + last_off) >> 32);
}

struct SramCodePoolPlan {
    uint64_t data_sram_bytes = 0ull;
    uint64_t code_base = 0ull;
    uint64_t code_bytes = 0ull;
};

[[nodiscard]] inline SramCodePoolPlan compute_sram_code_pool_plan(
    uint64_t raw_sram_base, uint64_t raw_sram_bytes,
    uint64_t target_code_bytes = kDefaultSramCodePoolBytes) noexcept {
    SramCodePoolPlan plan{};
    plan.data_sram_bytes = raw_sram_bytes;
    if (raw_sram_base == 0ull || raw_sram_bytes < uint64_t(kSramCodePoolAlign * 4u) ||
        target_code_bytes == 0ull) {
        return plan;
    }
    if (raw_sram_base > std::numeric_limits<uint64_t>::max() - raw_sram_bytes) {
        return plan;
    }
    constexpr uint64_t kMask = uint64_t(kSramCodePoolAlign - 1u);
    const uint64_t raw_aligned = raw_sram_bytes & ~kMask;
    const uint64_t max_code = (raw_aligned / 4ull) & ~kMask;
    const uint64_t code_bytes = std::min<uint64_t>(target_code_bytes & ~kMask, max_code);
    if (code_bytes == 0ull || code_bytes >= raw_aligned) return plan;
    const uint64_t data_bytes = raw_aligned - code_bytes;
    const uint64_t code_base = raw_sram_base + data_bytes;
    if ((code_base & kMask) != 0ull || !same_4g_va_window(code_base, size_t(code_bytes))) {
        return plan;
    }
    plan.data_sram_bytes = data_bytes;
    plan.code_base = code_base;
    plan.code_bytes = code_bytes;
    return plan;
}

struct SramCodePoolStats {
    bool enabled = false;
    uint64_t code_base = 0ull;
    uint64_t capacity_bytes = 0ull;
    uint64_t used_bytes = 0ull;
    uint64_t data_sram_usable_bytes = 0ull;
    uint64_t sram_kernels = 0ull;
    uint64_t dedup_hits = 0ull;
    uint64_t hbm_spill_count = 0ull;
    uint64_t hbm_spill_bytes = 0ull;
    uint64_t evictions = 0ull;
};

inline uint64_t fnv1a_tpc_bytes(const uint8_t* data, size_t n) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= uint64_t(data[i]);
        h *= 1099511628211ull;
    }
    return h;
}

class SramCodeBumpPool {
public:
    SramCodeBumpPool(uint64_t base, uint64_t cap, uint64_t data_sram_usable)
        : base_(base), cap_(cap), data_sram_usable_(data_sram_usable) {}

    bool enabled() const noexcept { return base_ != 0ull && cap_ > 0ull; }
    uint64_t base() const noexcept { return base_; }
    uint64_t capacity() const noexcept { return cap_; }

    uint64_t find_dedup(const uint8_t* data, size_t size) noexcept {
        if (!data || size == 0u) return 0ull;
        const uint64_t h = fnv1a_tpc_bytes(data, size);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = by_hash_.find(h);
        if (it == by_hash_.end()) return 0ull;
        for (const Entry& e : it->second) {
            if (e.bytes.size() == size && std::memcmp(e.bytes.data(), data, size) == 0) {
                ++dedup_hits_;
                return e.dev_addr;
            }
        }
        return 0ull;
    }

    uint64_t try_alloc(size_t padded_bytes) noexcept {
        if (!enabled() || padded_bytes == 0u) return 0ull;
        const uint64_t aligned = (uint64_t(padded_bytes) + kSramCodePoolAlign - 1ull) &
                                 ~uint64_t(kSramCodePoolAlign - 1ull);
        std::lock_guard<std::mutex> lk(mu_);
        if (aligned > cap_ - used_) return 0ull;
        const uint64_t addr = base_ + used_;
        used_ += aligned;
        ++sram_kernels_;
        return addr;
    }

    void record_dedup(const uint8_t* data, size_t size, uint64_t dev_addr) {
        if (!data || size == 0u || dev_addr == 0ull) return;
        const uint64_t h = fnv1a_tpc_bytes(data, size);
        std::lock_guard<std::mutex> lk(mu_);
        by_hash_[h].push_back(Entry{std::vector<uint8_t>(data, data + size), dev_addr});
    }

    void record_hbm_spill(size_t padded_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        ++hbm_spill_count_;
        hbm_spill_bytes_ += uint64_t(padded_bytes);
    }

    SramCodePoolStats stats() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        SramCodePoolStats s;
        s.enabled = enabled();
        s.code_base = base_;
        s.capacity_bytes = cap_;
        s.used_bytes = used_;
        s.data_sram_usable_bytes = data_sram_usable_;
        s.sram_kernels = sram_kernels_;
        s.dedup_hits = dedup_hits_;
        s.hbm_spill_count = hbm_spill_count_;
        s.hbm_spill_bytes = hbm_spill_bytes_;
        s.evictions = 0ull;
        return s;
    }

private:
    struct Entry {
        std::vector<uint8_t> bytes;
        uint64_t dev_addr = 0ull;
    };

    uint64_t base_ = 0ull;
    uint64_t cap_ = 0ull;
    uint64_t data_sram_usable_ = 0ull;
    mutable std::mutex mu_;
    uint64_t used_ = 0ull;
    uint64_t sram_kernels_ = 0ull;
    uint64_t dedup_hits_ = 0ull;
    uint64_t hbm_spill_count_ = 0ull;
    uint64_t hbm_spill_bytes_ = 0ull;
    std::unordered_map<uint64_t, std::vector<Entry>> by_hash_;
};

}  // namespace g2m
