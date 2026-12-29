// SPDX-License-Identifier: Apache-2.0
// Pure-host Layer-1 SCAL code_pool watermark allocator implementation.
// Zero Synapse/SCAL/HW dependencies.
#include "g2m/direct_plan_cache.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <thread>

namespace g2m {

namespace {
std::mutex g_wm_write_mu;
std::atomic<uint64_t> g_wm_seq{0};

void validate_watermarks(const CodePoolWatermarks& wm) {
    if (wm.hard_bytes == 0u || wm.soft_bytes > wm.hard_bytes || wm.target_bytes > wm.soft_bytes) {
        throw std::invalid_argument(
            "DirectCodePoolAllocator: require 0 < hard_bytes and target_bytes <= soft_bytes <= hard_bytes");
    }
}

// Seqlock-protected coherent snapshot of (soft, hard, target) without adding a mutex to the fast path.
CodePoolWatermarks load_watermarks_consistent(const std::atomic<uint64_t>& soft_a,
                                              const std::atomic<uint64_t>& hard_a,
                                              const std::atomic<uint64_t>& target_a) noexcept {
    CodePoolWatermarks wm{};
    uint32_t spins = 0u;
    for (;;) {
        const uint64_t s1 = g_wm_seq.load(std::memory_order_acquire);
        if ((s1 & 1ull) != 0ull) {
            if ((++spins & 63u) == 0u) std::this_thread::yield();
            continue;
        }
        wm.soft_bytes = soft_a.load(std::memory_order_acquire);
        wm.hard_bytes = hard_a.load(std::memory_order_acquire);
        wm.target_bytes = target_a.load(std::memory_order_acquire);
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s2 = g_wm_seq.load(std::memory_order_relaxed);
        if (s1 == s2) return wm;
        if ((++spins & 63u) == 0u) std::this_thread::yield();
    }
}

#if defined(__has_feature)
#define G2M_LOCAL_HAS_ASAN __has_feature(address_sanitizer)
#else
#define G2M_LOCAL_HAS_ASAN 0
#endif

void check_accounting_invariant(bool cond, const char* msg) noexcept {
#if !defined(NDEBUG) || defined(__SANITIZE_ADDRESS__) || G2M_LOCAL_HAS_ASAN
    if (!cond) {
        std::fprintf(stderr, "[FATAL] %s\n", msg);
        std::abort();
    }
#else
    (void)cond;
    (void)msg;
#endif
}
#undef G2M_LOCAL_HAS_ASAN
}  // namespace

DirectCodePoolAllocator::DirectCodePoolAllocator(CodePoolWatermarks wm) {
    set_watermarks(wm);
}

void DirectCodePoolAllocator::set_watermarks(CodePoolWatermarks wm) {
    validate_watermarks(wm);
    std::lock_guard<std::mutex> lk(g_wm_write_mu);
    const uint64_t s = g_wm_seq.load(std::memory_order_relaxed);
    g_wm_seq.store(s + 1ull, std::memory_order_release);
    std::atomic_thread_fence(std::memory_order_release);
    soft_bytes_.store(wm.soft_bytes, std::memory_order_release);
    hard_bytes_.store(wm.hard_bytes, std::memory_order_release);
    target_bytes_.store(wm.target_bytes, std::memory_order_release);
    g_wm_seq.store(s + 2ull, std::memory_order_release);
}

CodePoolWatermarks DirectCodePoolAllocator::watermarks() const noexcept {
    return load_watermarks_consistent(soft_bytes_, hard_bytes_, target_bytes_);
}

uint64_t DirectCodePoolAllocator::register_reclaimer(std::string name, ReclaimFn fn) {
    if (!fn) return 0ull;
    std::lock_guard<std::mutex> lk(mu_);
    const uint64_t id = next_id_++;
    reclaimers_.push_back(ReclaimerEntry{id, std::move(name), std::move(fn)});
    return id;
}

DirectCodePoolAllocator::ReclaimerGuard DirectCodePoolAllocator::register_reclaimer_guard(
    std::string name, ReclaimFn fn) {
    const uint64_t id = register_reclaimer(std::move(name), std::move(fn));
    if (id == 0ull) return {};
    return ReclaimerGuard(weak_from_this(), id);
}

void DirectCodePoolAllocator::unregister_reclaimer(uint64_t id) noexcept {
    if (id == 0ull) return;
    std::lock_guard<std::mutex> lk(mu_);
    reclaimers_.erase(
        std::remove_if(reclaimers_.begin(), reclaimers_.end(),
                       [id](const ReclaimerEntry& e) { return e.id == id; }),
        reclaimers_.end());
}

bool DirectCodePoolAllocator::ensure_headroom(uint64_t incoming_bytes) {
    const CodePoolWatermarks wm = load_watermarks_consistent(soft_bytes_, hard_bytes_, target_bytes_);
    const uint64_t soft = wm.soft_bytes;
    const uint64_t hard = wm.hard_bytes;
    const uint64_t target = wm.target_bytes;
    uint64_t cur = used_bytes_.load(std::memory_order_acquire);

    // Lock-free zero-overhead fast path when comfortably under soft watermark.
    if (cur <= soft && incoming_bytes <= (soft - cur)) {
        return true;
    }

    // Re-entrancy guard prevents recursive reclamation when a reclaimer frees/allocates internally.
    thread_local bool in_reclaim = false;
    if (in_reclaim) {
        return (cur <= hard) && (incoming_bytes <= (hard - cur));
    }

    struct ScopedFlag {
        bool& f;
        explicit ScopedFlag(bool& flag) : f(flag) { f = true; }
        ~ScopedFlag() { f = false; }
    } guard(in_reclaim);

    const bool is_hard = (cur > hard) || (incoming_bytes > (hard - cur));
    if (is_hard) {
        hard_triggers_.fetch_add(1u, std::memory_order_relaxed);
    } else {
        soft_triggers_.fetch_add(1u, std::memory_order_relaxed);
    }

    // Snapshot registered reclaimers and release `mu_` BEFORE invoking any callback.
    std::vector<ReclaimFn> fns;
    {
        std::lock_guard<std::mutex> lk(mu_);
        fns.reserve(reclaimers_.size());
        for (const auto& e : reclaimers_) {
            if (e.fn) fns.push_back(e.fn);
        }
    }
    if (fns.empty()) {
        cur = used_bytes_.load(std::memory_order_acquire);
        return (cur <= hard) && (incoming_bytes <= (hard - cur));
    }

    uint64_t goal = is_hard ? target : soft;
    if (is_hard) {
        const uint64_t hard_fit = (hard > incoming_bytes) ? (hard - incoming_bytes) : 0ull;
        goal = std::min(goal, hard_fit);
    } else {
        const uint64_t soft_fit = (soft > incoming_bytes) ? (soft - incoming_bytes) : 0ull;
        goal = std::min(goal, soft_fit);
    }

    for (int pass = 0; pass < 4; ++pass) {
        cur = used_bytes_.load(std::memory_order_acquire);
        if (cur <= goal) break;
        const uint64_t need = cur - goal;
        uint64_t pass_freed = 0ull;
        uint64_t pass_evicted = 0ull;

        for (const auto& fn : fns) {
            cur = used_bytes_.load(std::memory_order_acquire);
            if (cur <= goal) break;
            const uint64_t rem = cur - goal;
            uint64_t ev_one = 0ull;
            const uint64_t before = cur;
            const uint64_t reported = fn(rem, is_hard, &ev_one);
            const uint64_t after = used_bytes_.load(std::memory_order_acquire);
            const uint64_t actual = (before > after) ? (before - after) : reported;
            pass_freed += std::max(reported, actual);
            pass_evicted += ev_one;
        }

        if (pass_evicted > 0ull) {
            total_evictions_.fetch_add(pass_evicted, std::memory_order_relaxed);
        }
        if (pass_freed > 0ull) {
            evicted_bytes_.fetch_add(pass_freed, std::memory_order_relaxed);
        }
        if (pass_freed == 0ull || pass_freed >= need) {
            // Stop immediately if nothing could be reclaimed (e.g. all entries pinned).
            if (pass_freed == 0ull) break;
        }
    }

    cur = used_bytes_.load(std::memory_order_acquire);
    return (cur <= hard) && (incoming_bytes <= (hard - cur));
}

void DirectCodePoolAllocator::on_alloc(uint64_t bytes, bool is_plan) noexcept {
    if (bytes > 0ull) {
        const uint64_t after = used_bytes_.fetch_add(bytes, std::memory_order_acq_rel) + bytes;
        uint64_t prev = peak_bytes_.load(std::memory_order_relaxed);
        while (after > prev &&
               !peak_bytes_.compare_exchange_weak(prev, after, std::memory_order_relaxed, std::memory_order_relaxed)) {
        }
        total_allocs_.fetch_add(1u, std::memory_order_relaxed);
    }
    if (is_plan) {
        live_plans_.fetch_add(1u, std::memory_order_relaxed);
    }
}

void DirectCodePoolAllocator::on_free(uint64_t bytes, bool is_plan) noexcept {
    if (bytes > 0ull) {
        uint64_t prev = used_bytes_.load(std::memory_order_acquire);
        while (true) {
            const bool underflow = (prev < bytes);
            const uint64_t next = underflow ? 0ull : (prev - bytes);
            if (used_bytes_.compare_exchange_weak(prev, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                check_accounting_invariant(
                    !underflow, "DirectCodePoolAllocator::on_free: used_bytes underflow (accounting imbalance)");
                break;
            }
        }
        total_frees_.fetch_add(1u, std::memory_order_relaxed);
    }
    if (is_plan) {
        uint64_t prev = live_plans_.load(std::memory_order_acquire);
        while (true) {
            if (prev == 0ull) {
                check_accounting_invariant(
                    false, "DirectCodePoolAllocator::on_free: live_plans underflow (accounting imbalance)");
                break;
            }
            if (live_plans_.compare_exchange_weak(prev, prev - 1u, std::memory_order_relaxed, std::memory_order_relaxed)) {
                break;
            }
        }
    }
}

CodePoolStats DirectCodePoolAllocator::stats() const noexcept {
    const CodePoolWatermarks wm = load_watermarks_consistent(soft_bytes_, hard_bytes_, target_bytes_);
    CodePoolStats st{};
    st.used_bytes = used_bytes_.load(std::memory_order_acquire);
    st.peak_bytes = peak_bytes_.load(std::memory_order_acquire);
    st.soft_bytes = wm.soft_bytes;
    st.hard_bytes = wm.hard_bytes;
    st.target_bytes = wm.target_bytes;
    st.total_allocs = total_allocs_.load(std::memory_order_relaxed);
    st.total_frees = total_frees_.load(std::memory_order_relaxed);
    st.soft_triggers = soft_triggers_.load(std::memory_order_relaxed);
    st.hard_triggers = hard_triggers_.load(std::memory_order_relaxed);
    st.total_evictions = total_evictions_.load(std::memory_order_relaxed);
    st.evicted_bytes = evicted_bytes_.load(std::memory_order_relaxed);
    st.live_plans = live_plans_.load(std::memory_order_relaxed);
    return st;
}

}  // namespace g2m
