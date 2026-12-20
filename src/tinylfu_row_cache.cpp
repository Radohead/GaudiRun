// Layer 2 model-agnostic sharded TinyLFU + bounded Clock compact row cache implementation.
#include "g2m/tinylfu_row_cache.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstring>
#include <ctime>
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#endif

namespace g2m {
namespace {

inline uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t align_up(uint64_t x, uint64_t a) noexcept {
    return (x + a - 1ull) & ~(a - 1ull);
}

inline uint32_t next_pow2_u32(uint64_t x) noexcept {
    uint64_t p = 1;
    while (p < x && p < (1ull << 30)) p <<= 1;
    return uint32_t(p);
}

inline uint32_t clamp_pow2_u32(uint64_t x, uint32_t lo, uint32_t hi) noexcept {
    if (x <= lo) return lo;
    if (x >= hi) return hi;
    return next_pow2_u32(x);
}

inline size_t shard_of(uint32_t rid) noexcept {
    return size_t(splitmix64(uint64_t(rid)) & (TinyLfuRowCache::kNumShards - 1));
}

inline uint32_t hash_bucket(uint32_t rid, uint32_t bucket_cap) noexcept {
    return uint32_t(splitmix64(uint64_t(rid) ^ 0xd6e8feb86659fd93ULL) & (bucket_cap - 1));
}

// 12-byte slot descriptor: bit 31 of meta is Clock `referenced` bit.
struct ClockSlot {
    uint32_t rid;
    uint32_t next;  // 1-based slot index (0 = end of chain)
    uint32_t meta;  // bit 31 = referenced
};
static_assert(sizeof(ClockSlot) == 12, "ClockSlot must be 12 bytes");

constexpr uint32_t kRefBit = 0x80000000u;

constexpr uint32_t kSfFree = 0u;
constexpr uint32_t kSfPending = 1u;
constexpr uint32_t kSfDone = 2u;
constexpr uint32_t kSfFailed = 3u;

struct alignas(8) InflightSlot {
    std::atomic<uint32_t> state;
    uint32_t rid;
    uint32_t gen;
    uint32_t waiters;
    int32_t owner_pid;
    uint32_t pad;
    uint64_t claim_ns;
};
static_assert(sizeof(std::atomic<uint32_t>) == 4, "atomic<uint32_t> must be 4 bytes");
static_assert(sizeof(InflightSlot) == 32, "InflightSlot must be 32 bytes");

inline uint64_t now_monotonic_ns() noexcept {
    struct timespec ts{};
    ::clock_gettime(CLOCK_MONOTONIC, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

inline void futex_wake_shared(std::atomic<uint32_t>* addr) noexcept {
#if defined(__linux__)
    (void)::syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
#else
    (void)addr;
#endif
}

inline void futex_wait_shared(std::atomic<uint32_t>* addr, uint32_t expected, uint64_t timeout_ns) noexcept {
#if defined(__linux__)
    struct timespec ts{};
    ts.tv_sec = time_t(timeout_ns / 1000000000ULL);
    ts.tv_nsec = long(timeout_ns % 1000000000ULL);
    (void)::syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT, expected, &ts, nullptr, 0);
#else
    (void)addr;
    (void)expected;
    (void)timeout_ns;
#endif
}

struct ShardHeader {
    pthread_mutex_t mu;
    uint32_t used_slots;
    uint32_t hand;
    uint64_t accesses;
    uint64_t window;
    uint64_t halvings;
};

struct alignas(64) GlobalHeader {
    std::atomic<uint64_t> hits;
    std::atomic<uint64_t> misses;
    std::atomic<uint64_t> cold_skips;
    std::atomic<uint64_t> admissions;
    std::atomic<uint64_t> evictions;
    std::atomic<uint64_t> rejections;
    std::atomic<uint64_t> sketch_halvings;
    std::atomic<uint64_t> sf_coalesced;
    std::atomic<uint64_t> sf_timeouts;
};

inline uint8_t sketch_estimate(const uint64_t* words, uint32_t width, uint32_t rid) noexcept {
    const uint32_t mask = width - 1;
    uint8_t mn = 15;
    for (uint64_t lane = 0; lane < 4; ++lane) {
        const uint64_t h = splitmix64(uint64_t(rid) ^ (lane * 0x9e3779b97f4a7c15ULL));
        const uint64_t c = lane * uint64_t(width) + (h & mask);
        const uint64_t w = words[c >> 4];
        const uint8_t v = uint8_t((w >> ((c & 15u) * 4u)) & 0x0fu);
        if (v < mn) mn = v;
    }
    return mn;
}

inline uint8_t sketch_record(ShardHeader* sh, uint64_t* words, uint32_t width, uint32_t rid, uint32_t count) noexcept {
    const uint32_t reps = std::min<uint32_t>(count, 3u);
    uint8_t est = 0;
    const size_t n_words = size_t(width) >> 2;
    const uint32_t mask = width - 1;
    for (uint32_t r = 0; r < reps; ++r) {
        if (sh->accesses >= sh->window) {
            for (size_t i = 0; i < n_words; ++i) {
                words[i] = (words[i] >> 1) & 0x7777777777777777ULL;
            }
            sh->halvings += 1;
            sh->accesses = 0;
        }
        sh->accesses += 1;
        uint8_t mn = 15;
        for (uint64_t lane = 0; lane < 4; ++lane) {
            const uint64_t h = splitmix64(uint64_t(rid) ^ (lane * 0x9e3779b97f4a7c15ULL));
            const uint64_t c = lane * uint64_t(width) + (h & mask);
            const size_t wi = size_t(c >> 4);
            const uint32_t shift = uint32_t((c & 15u) * 4u);
            const uint64_t cur = (words[wi] >> shift) & 0x0full;
            const uint64_t nxt = (cur < 15ull) ? (cur + 1ull) : 15ull;
            words[wi] = (words[wi] & ~(0x0full << shift)) | (nxt << shift);
            if (uint8_t(nxt) < mn) mn = uint8_t(nxt);
        }
        est = mn;
    }
    return est;
}

// Direct-mapped full-tag 2-bit saturating repeat counter: collisions forget repeats, never invent them!
inline uint8_t witness_record(uint64_t* witness, uint32_t witness_cap, uint32_t rid, uint32_t count) noexcept {
    const uint32_t reps = std::min<uint32_t>(count, 3u);
    const size_t idx = size_t(splitmix64(uint64_t(rid) ^ 0xa0761d6478bd642fULL) & (witness_cap - 1));
    const uint64_t tag = (uint64_t(rid) + 1ull) << 2;
    const uint64_t old = witness[idx];
    uint64_t n = 0;
    if ((old & ~3ull) == tag) {
        n = std::min<uint64_t>(3ull, (old & 3ull) + reps);
    } else {
        n = std::min<uint64_t>(3ull, reps);
    }
    witness[idx] = tag | n;
    return uint8_t(n);
}

inline uint32_t clock_find(const uint32_t* buckets, uint32_t bucket_cap,
                           const ClockSlot* slots, uint32_t rid) noexcept {
    uint32_t idx1 = buckets[hash_bucket(rid, bucket_cap)];
    while (idx1 != 0) {
        const uint32_t i = idx1 - 1;
        if (slots[i].rid == rid) return idx1;
        idx1 = slots[i].next;
    }
    return 0;
}

inline void clock_unlink(uint32_t* buckets, uint32_t bucket_cap, ClockSlot* slots, uint32_t rid) noexcept {
    const uint32_t b = hash_bucket(rid, bucket_cap);
    uint32_t* prev = &buckets[b];
    uint32_t idx1 = *prev;
    while (idx1 != 0) {
        const uint32_t i = idx1 - 1;
        if (slots[i].rid == rid) {
            *prev = slots[i].next;
            slots[i].next = 0;
            return;
        }
        prev = &slots[i].next;
        idx1 = *prev;
    }
}

}  // namespace

struct TinyLfuRowCache::SharedHeader : public GlobalHeader {};

TinyLfuRowCache::~TinyLfuRowCache() noexcept { destroy(); }

TinyLfuRowCache::SharedHeader* TinyLfuRowCache::header() const noexcept {
    return static_cast<SharedHeader*>(base_);
}

uint8_t* TinyLfuRowCache::shard_ptr(size_t s) const noexcept {
    return static_cast<uint8_t*>(base_) + shard_hdr_off_ + s * shard_stride_;
}

void TinyLfuRowCache::lock_shard(size_t s) noexcept {
    auto* sh = reinterpret_cast<ShardHeader*>(shard_ptr(s));
    int rc = ::pthread_mutex_lock(&sh->mu);
#if defined(EOWNERDEAD)
    if (rc == EOWNERDEAD) {
        (void)::pthread_mutex_consistent(&sh->mu);
    }
#else
    (void)rc;
#endif
}

void TinyLfuRowCache::unlock_shard(size_t s) noexcept {
    auto* sh = reinterpret_cast<ShardHeader*>(shard_ptr(s));
    (void)::pthread_mutex_unlock(&sh->mu);
}

void TinyLfuRowCache::init_shard(size_t s) {
    uint8_t* p = shard_ptr(s);
    auto* sh = reinterpret_cast<ShardHeader*>(p);
    pthread_mutexattr_t attr;
    ::pthread_mutexattr_init(&attr);
    if (process_shared_) {
        ::pthread_mutexattr_setpshared(&attr, PTHREAD_PROCESS_SHARED);
#if defined(PTHREAD_MUTEX_ROBUST)
        ::pthread_mutexattr_setrobust(&attr, PTHREAD_MUTEX_ROBUST);
#endif
    }
    ::pthread_mutex_init(&sh->mu, &attr);
    ::pthread_mutexattr_destroy(&attr);
    sh->used_slots = 0;
    sh->hand = 0;
    sh->accesses = 0;
    sh->window = 8ull * std::max<uint64_t>(cap_per_shard_, 4096ull);
    sh->halvings = 0;
}

bool TinyLfuRowCache::init(uint64_t budget_bytes, uint32_t row_bytes, bool process_shared,
                           bool fill_empty_slots) {
    destroy();
    if (budget_bytes == 0 || row_bytes == 0) return false;
    row_bytes_ = row_bytes;
    process_shared_ = process_shared;
    fill_empty_slots_ = fill_empty_slots;

    const uint64_t per_shard_budget = budget_bytes / kNumShards;
    // Estimate slot capacity accounting for 12B slot + ~2B bucket + ~6B sketch/witness overhead (scaled for 64G/128G).
    const uint64_t est_bytes_per_slot = uint64_t(row_bytes) + 20ull;
    const uint64_t fixed_hdr = sizeof(GlobalHeader) + kNumShards * 64ull;
    if (budget_bytes <= fixed_hdr + kNumShards * est_bytes_per_slot) return false;

    uint32_t cap = uint32_t(std::min<uint64_t>(
        (per_shard_budget > 4096 ? per_shard_budget - 4096 : per_shard_budget) / est_bytes_per_slot,
        uint64_t(1u << 28)));
    if (cap == 0) return false;

    // Derive sketch/witness/bucket sizes and refine cap down if metadata exceeds budget.
    for (int iter = 0; iter < 4; ++iter) {
        sketch_width_ = clamp_pow2_u32(cap, 4096u, 1u << 22);
        witness_cap_ = clamp_pow2_u32(std::max<uint32_t>(1u, cap / 4u), 2048u, 1u << 20);
        bucket_cap_ = next_pow2_u32(std::max<uint32_t>(1u, cap / 2u));
        sf_cap_ = process_shared_ ? clamp_pow2_u32(std::max<uint32_t>(16u, cap / 4u), 16u, 1024u) : 0u;

        const uint64_t hdr_bytes = align_up(sizeof(ShardHeader), 64);
        const uint64_t sketch_bytes = align_up(uint64_t(sketch_width_) * 2ull, 64);  // 4 lanes * 4 bits = 2B/col
        const uint64_t witness_bytes = align_up(uint64_t(witness_cap_) * 8ull, 64);
        const uint64_t bucket_bytes = align_up(uint64_t(bucket_cap_) * 4ull, 64);
        const uint64_t sf_slots_bytes = align_up(uint64_t(sf_cap_) * sizeof(InflightSlot), 64);
        const uint64_t sf_data_bytes = align_up(uint64_t(sf_cap_) * uint64_t(row_bytes), 64);
        const uint64_t meta_bytes = hdr_bytes + sketch_bytes + witness_bytes + bucket_bytes + sf_slots_bytes + sf_data_bytes;
        if (meta_bytes + est_bytes_per_slot > per_shard_budget) {
            // Tiny budget (e.g. unit test): shrink sketch & witness proportionally to fit!
            sketch_width_ = clamp_pow2_u32(std::max<uint32_t>(64u, cap * 2u), 64u, 1u << 22);
            witness_cap_ = clamp_pow2_u32(std::max<uint32_t>(32u, cap), 32u, 1u << 20);
            bucket_cap_ = next_pow2_u32(std::max<uint32_t>(1u, cap / 2u));
            sf_cap_ = process_shared_ ? 16u : 0u;
            const uint64_t sb2 = align_up(uint64_t(sketch_width_) * 2ull, 64);
            const uint64_t wb2 = align_up(uint64_t(witness_cap_) * 8ull, 64);
            const uint64_t bb2 = align_up(uint64_t(bucket_cap_) * 4ull, 64);
            const uint64_t sfs2 = align_up(uint64_t(sf_cap_) * sizeof(InflightSlot), 64);
            const uint64_t sfd2 = align_up(uint64_t(sf_cap_) * uint64_t(row_bytes), 64);
            const uint64_t m2 = hdr_bytes + sb2 + wb2 + bb2 + sfs2 + sfd2;
            if (m2 >= per_shard_budget) {
                cap = 0;
                break;
            }
            const uint64_t data_room = per_shard_budget - m2;
            cap = uint32_t(data_room / (uint64_t(sizeof(ClockSlot)) + uint64_t(row_bytes)));
            if (cap == 0) break;
            sketch_off_ = hdr_bytes;
            witness_off_ = sketch_off_ + sb2;
            buckets_off_ = witness_off_ + wb2;
            sf_slots_off_ = buckets_off_ + bb2;
            sf_data_off_ = sf_slots_off_ + sfs2;
            slots_off_ = sf_data_off_ + sfd2;
            data_off_ = align_up(slots_off_ + uint64_t(cap) * sizeof(ClockSlot), 64);
            shard_stride_ = align_up(data_off_ + uint64_t(cap) * uint64_t(row_bytes), 64);
            break;
        }
        const uint64_t avail_for_slots = per_shard_budget - meta_bytes;
        const uint32_t fit_cap = uint32_t(avail_for_slots / (uint64_t(sizeof(ClockSlot)) + uint64_t(row_bytes)));
        sketch_off_ = hdr_bytes;
        witness_off_ = sketch_off_ + sketch_bytes;
        buckets_off_ = witness_off_ + witness_bytes;
        sf_slots_off_ = buckets_off_ + bucket_bytes;
        sf_data_off_ = sf_slots_off_ + sf_slots_bytes;
        slots_off_ = sf_data_off_ + sf_data_bytes;
        data_off_ = align_up(slots_off_ + uint64_t(fit_cap) * sizeof(ClockSlot), 64);
        shard_stride_ = align_up(data_off_ + uint64_t(fit_cap) * uint64_t(row_bytes), 64);
        cap = fit_cap;
        if (cap > 0 && shard_stride_ <= per_shard_budget + 128ull) break;
    }
    if (cap == 0) return false;
    cap_per_shard_ = cap;
    shard_hdr_off_ = align_up(sizeof(GlobalHeader), 64);
    total_bytes_ = align_up(shard_hdr_off_ + kNumShards * shard_stride_, 4096);

    const int flags = process_shared_ ? (MAP_SHARED | MAP_ANONYMOUS) : (MAP_PRIVATE | MAP_ANONYMOUS);
    void* mem = ::mmap(nullptr, size_t(total_bytes_), PROT_READ | PROT_WRITE, flags, -1, 0);
    if (mem == MAP_FAILED) {
        base_ = nullptr;
        cap_per_shard_ = 0;
        total_bytes_ = 0;
        return false;
    }
    base_ = mem;
    is_mmap_ = true;
    creator_pid_ = ::getpid();
    auto* gh = header();
    new (gh) SharedHeader{};
    for (size_t s = 0; s < kNumShards; ++s) init_shard(s);
    return true;
}

void TinyLfuRowCache::destroy() noexcept {
    if (!base_) return;
    if (::getpid() == creator_pid_) {
        for (size_t s = 0; s < kNumShards; ++s) {
            auto* sh = reinterpret_cast<ShardHeader*>(shard_ptr(s));
            (void)::pthread_mutex_destroy(&sh->mu);
        }
    }
    if (is_mmap_) {
        (void)::munmap(base_, size_t(total_bytes_));
    }
    base_ = nullptr;
    total_bytes_ = 0;
    cap_per_shard_ = 0;
    is_mmap_ = false;
}

void TinyLfuRowCache::lookup_batch(const TinyLfuReq* reqs, size_t n, uint8_t* out_hits_buf,
                                   std::vector<TinyLfuMiss>& out_misses) {
    out_misses.clear();
    if (!ready() || n == 0) return;

    // Small batch fast path (e.g. C1 decode: 24 rows) avoids bucket vector overhead.
    auto* gh = header();
    uint64_t hits_local = 0;
    uint64_t misses_local = 0;
    uint64_t halvings_before = 0;
    uint64_t halvings_after = 0;

    // Build per-shard CSR index in one linear pass (1 lock per touched shard!).
    std::array<uint32_t, kNumShards> counts{};
    for (size_t i = 0; i < n; ++i) counts[shard_of(reqs[i].rid)]++;

    std::array<uint32_t, kNumShards + 1> offsets{};
    for (size_t s = 0; s < kNumShards; ++s) offsets[s + 1] = offsets[s] + counts[s];

    std::array<uint32_t, 128> stack_order{};
    std::vector<uint32_t> heap_order;
    uint32_t* order = stack_order.data();
    if (n > stack_order.size()) {
        heap_order.resize(n);
        order = heap_order.data();
    }
    std::array<uint32_t, kNumShards> cursor = {};
    for (size_t s = 0; s < kNumShards; ++s) cursor[s] = offsets[s];
    for (size_t i = 0; i < n; ++i) {
        const size_t s = shard_of(reqs[i].rid);
        order[cursor[s]++] = uint32_t(i);
    }

    const size_t rb = row_bytes_;
    out_misses.reserve(n);
    for (size_t s = 0; s < kNumShards; ++s) {
        const uint32_t b = offsets[s];
        const uint32_t e = offsets[s + 1];
        if (b == e) continue;

        uint8_t* sp = shard_ptr(s);
        auto* sh = reinterpret_cast<ShardHeader*>(sp);
        auto* sketch = reinterpret_cast<uint64_t*>(sp + sketch_off_);
        auto* witness = reinterpret_cast<uint64_t*>(sp + witness_off_);
        auto* buckets = reinterpret_cast<uint32_t*>(sp + buckets_off_);
        auto* slots = reinterpret_cast<ClockSlot*>(sp + slots_off_);
        const uint8_t* data = sp + data_off_;

        lock_shard(s);
        halvings_before += sh->halvings;
        for (uint32_t k = b; k < e; ++k) {
            const TinyLfuReq& r = reqs[order[k]];
            const uint8_t freq = sketch_record(sh, sketch, sketch_width_, r.rid, r.count);
            const uint8_t reps = witness_record(witness, witness_cap_, r.rid, r.count);
            const uint32_t idx1 = clock_find(buckets, bucket_cap_, slots, r.rid);
            if (idx1 != 0) {
                const uint32_t slot = idx1 - 1;
                slots[slot].meta |= kRefBit;
                std::memcpy(out_hits_buf + size_t(r.out_idx) * rb, data + size_t(slot) * rb, rb);
                ++hits_local;
            } else {
                out_misses.push_back(TinyLfuMiss{r.rid, r.out_idx, reps, freq});
                ++misses_local;
            }
        }
        halvings_after += sh->halvings;
        unlock_shard(s);
    }

    if (hits_local) gh->hits.fetch_add(hits_local, std::memory_order_relaxed);
    if (misses_local) gh->misses.fetch_add(misses_local, std::memory_order_relaxed);
    if (halvings_after > halvings_before) {
        gh->sketch_halvings.fetch_add(halvings_after - halvings_before, std::memory_order_relaxed);
    }
}

void TinyLfuRowCache::lookup_and_claim_batch(const TinyLfuReq* reqs, size_t n, uint8_t* out_hits_buf,
                                             std::vector<TinyLfuMiss>& out_claims,
                                             std::vector<TinyLfuWait>& out_waits) {
    out_claims.clear();
    out_waits.clear();
    if (!ready() || n == 0) return;
    if (!process_shared_ || sf_cap_ == 0) {
        lookup_batch(reqs, n, out_hits_buf, out_claims);
        return;
    }

    auto* gh = header();
    uint64_t hits_local = 0;
    uint64_t misses_local = 0;
    uint64_t halvings_before = 0;
    uint64_t halvings_after = 0;
    uint64_t sf_coalesced_local = 0;

    std::array<uint32_t, kNumShards> counts{};
    for (size_t i = 0; i < n; ++i) counts[shard_of(reqs[i].rid)]++;

    std::array<uint32_t, kNumShards + 1> offsets{};
    for (size_t s = 0; s < kNumShards; ++s) offsets[s + 1] = offsets[s] + counts[s];

    std::array<uint32_t, 128> stack_order{};
    std::vector<uint32_t> heap_order;
    uint32_t* order = stack_order.data();
    if (n > stack_order.size()) {
        heap_order.resize(n);
        order = heap_order.data();
    }
    std::array<uint32_t, kNumShards> cursor = {};
    for (size_t s = 0; s < kNumShards; ++s) cursor[s] = offsets[s];
    for (size_t i = 0; i < n; ++i) {
        const size_t s = shard_of(reqs[i].rid);
        order[cursor[s]++] = uint32_t(i);
    }

    const size_t rb = row_bytes_;
    const uint32_t sf_cap = sf_cap_;
    const uint32_t sf_probe = std::min<uint32_t>(sf_cap, 16u);
    const int32_t my_pid = int32_t(::getpid());
    const uint64_t now_ns = now_monotonic_ns();
    // Stagger shard visit order by PID for balanced cross-rank claim ownership & lower lock contention.
    const size_t start_s = size_t(splitmix64(uint64_t(my_pid)) & (kNumShards - 1));
    out_claims.reserve(n);

    for (size_t idx = 0; idx < kNumShards; ++idx) {
        const size_t s = (start_s + idx) & (kNumShards - 1);
        const uint32_t b = offsets[s];
        const uint32_t e = offsets[s + 1];
        if (b == e) continue;

        uint8_t* sp = shard_ptr(s);
        auto* sh = reinterpret_cast<ShardHeader*>(sp);
        auto* sketch = reinterpret_cast<uint64_t*>(sp + sketch_off_);
        auto* witness = reinterpret_cast<uint64_t*>(sp + witness_off_);
        auto* buckets = reinterpret_cast<uint32_t*>(sp + buckets_off_);
        auto* sf_slots = reinterpret_cast<InflightSlot*>(sp + sf_slots_off_);
        const uint8_t* sf_data = sp + sf_data_off_;
        auto* slots = reinterpret_cast<ClockSlot*>(sp + slots_off_);
        const uint8_t* data = sp + data_off_;

        lock_shard(s);
        halvings_before += sh->halvings;
        for (uint32_t k = b; k < e; ++k) {
            const TinyLfuReq& r = reqs[order[k]];
            const uint8_t freq = sketch_record(sh, sketch, sketch_width_, r.rid, r.count);
            const uint8_t reps = witness_record(witness, witness_cap_, r.rid, r.count);
            const uint32_t idx1 = clock_find(buckets, bucket_cap_, slots, r.rid);
            if (idx1 != 0) {
                const uint32_t slot = idx1 - 1;
                slots[slot].meta |= kRefBit;
                std::memcpy(out_hits_buf + size_t(r.out_idx) * rb, data + size_t(slot) * rb, rb);
                ++hits_local;
                continue;
            }
            ++misses_local;

            const uint32_t h0 = uint32_t(splitmix64(uint64_t(r.rid) ^ 0x517cc1b727220a95ULL) & (sf_cap - 1));
            uint32_t free_idx = kInvalidSfSlot;
            bool matched = false;
            for (uint32_t p = 0; p < sf_probe; ++p) {
                const uint32_t si = (h0 + p) & (sf_cap - 1);
                InflightSlot& inf = sf_slots[si];
                const uint32_t st = inf.state.load(std::memory_order_relaxed);
                if (st == kSfFree && inf.waiters == 0) {
                    if (free_idx == kInvalidSfSlot) free_idx = si;
                } else if ((st == kSfPending || st == kSfDone) && inf.rid == r.rid) {
                    if (st == kSfDone) {
                        std::memcpy(out_hits_buf + size_t(r.out_idx) * rb, sf_data + size_t(si) * rb, rb);
                        ++sf_coalesced_local;
                        matched = true;
                        break;
                    }
                    const bool stale_dead = (now_ns > inf.claim_ns && (now_ns - inf.claim_ns) > 50000000ULL &&
                                             inf.owner_pid > 0 && ::kill(inf.owner_pid, 0) != 0 && errno == ESRCH);
                    if (stale_dead && inf.waiters == 0) {
                        inf.state.store(kSfFree, std::memory_order_relaxed);
                        __atomic_store_n(&inf.gen, inf.gen + 1u, __ATOMIC_RELEASE);
                        if (free_idx == kInvalidSfSlot) free_idx = si;
                    } else {
                        inf.waiters += 1u;
                        out_waits.push_back(TinyLfuWait{r.rid, r.out_idx, uint16_t(s), si, inf.gen});
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) {
                if (free_idx != kInvalidSfSlot) {
                    InflightSlot& inf = sf_slots[free_idx];
                    const uint32_t next_gen = inf.gen + 1u;
                    inf.rid = r.rid;
                    __atomic_store_n(&inf.gen, next_gen, __ATOMIC_RELEASE);
                    inf.waiters = 0u;
                    __atomic_store_n(&inf.owner_pid, my_pid, __ATOMIC_RELAXED);
                    __atomic_store_n(&inf.claim_ns, now_ns, __ATOMIC_RELAXED);
                    inf.state.store(kSfPending, std::memory_order_release);
                    out_claims.push_back(TinyLfuMiss{r.rid, r.out_idx, reps, freq, uint16_t(s), free_idx, next_gen});
                } else {
                    out_claims.push_back(TinyLfuMiss{r.rid, r.out_idx, reps, freq, 0, kInvalidSfSlot, 0});
                }
            }
        }
        halvings_after += sh->halvings;
        unlock_shard(s);
    }

    if (hits_local) gh->hits.fetch_add(hits_local, std::memory_order_relaxed);
    if (misses_local) gh->misses.fetch_add(misses_local, std::memory_order_relaxed);
    if (sf_coalesced_local) gh->sf_coalesced.fetch_add(sf_coalesced_local, std::memory_order_relaxed);
    if (halvings_after > halvings_before) {
        gh->sketch_halvings.fetch_add(halvings_after - halvings_before, std::memory_order_relaxed);
    }
}

void TinyLfuRowCache::publish_singleflight_batch(const TinyLfuMiss* claims, size_t n,
                                                 const uint8_t* fetched_buf, bool packed_fetched,
                                                 const uint8_t* ok_flags) {
    if (!ready() || !process_shared_ || sf_cap_ == 0 || n == 0) return;

    std::array<uint32_t, kNumShards> counts{};
    for (size_t i = 0; i < n; ++i) {
        if (claims[i].sf_slot != kInvalidSfSlot && claims[i].sf_shard < kNumShards) {
            counts[claims[i].sf_shard]++;
        }
    }
    std::array<uint32_t, kNumShards + 1> offsets{};
    for (size_t s = 0; s < kNumShards; ++s) offsets[s + 1] = offsets[s] + counts[s];
    const uint32_t total = offsets[kNumShards];
    if (total == 0) return;

    std::array<uint32_t, 128> stack_order{};
    std::vector<uint32_t> heap_order;
    uint32_t* order = stack_order.data();
    if (total > stack_order.size()) {
        heap_order.resize(total);
        order = heap_order.data();
    }
    std::array<uint32_t, kNumShards> cursor = {};
    for (size_t s = 0; s < kNumShards; ++s) cursor[s] = offsets[s];
    for (size_t i = 0; i < n; ++i) {
        if (claims[i].sf_slot != kInvalidSfSlot && claims[i].sf_shard < kNumShards) {
            order[cursor[claims[i].sf_shard]++] = uint32_t(i);
        }
    }

    const size_t rb = row_bytes_;
    const uint32_t sf_cap = sf_cap_;
    for (size_t s = 0; s < kNumShards; ++s) {
        const uint32_t b = offsets[s];
        const uint32_t e = offsets[s + 1];
        if (b == e) continue;

        uint8_t* sp = shard_ptr(s);
        auto* sf_slots = reinterpret_cast<InflightSlot*>(sp + sf_slots_off_);
        uint8_t* sf_data = sp + sf_data_off_;

        lock_shard(s);
        for (uint32_t k = b; k < e; ++k) {
            const uint32_t mi = order[k];
            const TinyLfuMiss& c = claims[mi];
            if (c.sf_slot >= sf_cap) continue;
            InflightSlot& inf = sf_slots[c.sf_slot];
            if (inf.gen == c.sf_gen && inf.state.load(std::memory_order_relaxed) == kSfPending) {
                const bool ok = (!ok_flags || ok_flags[mi] != 0);
                if (ok) {
                    const size_t src_idx = packed_fetched ? size_t(mi) : size_t(c.out_idx);
                    std::memcpy(sf_data + size_t(c.sf_slot) * rb, fetched_buf + src_idx * rb, rb);
                    inf.state.store(kSfDone, std::memory_order_release);
                } else {
                    inf.state.store(kSfFailed, std::memory_order_release);
                }
                if (inf.waiters == 0) {
                    inf.state.store(kSfFree, std::memory_order_relaxed);
                    __atomic_store_n(&inf.gen, inf.gen + 1u, __ATOMIC_RELEASE);
                } else {
                    futex_wake_shared(&inf.state);
                }
            }
        }
        unlock_shard(s);
    }
}

void TinyLfuRowCache::wait_singleflight_batch(const TinyLfuWait* waits, size_t n, uint8_t* out_hits_buf,
                                              std::vector<TinyLfuMiss>& out_fallbacks, uint32_t timeout_ms) {
    out_fallbacks.clear();
    if (!ready() || !process_shared_ || sf_cap_ == 0 || n == 0) return;

    const size_t rb = row_bytes_;
    const uint32_t sf_cap = sf_cap_;
    std::vector<uint8_t> done_flags(n, 0);  // 0=waiting, 1=copied ok, 2=failed/free, 3=timeout/dead
    size_t remaining = n;
    const uint64_t deadline = now_monotonic_ns() + uint64_t(timeout_ms) * 1000000ULL;
    uint64_t sf_coalesced_local = 0;
    uint64_t sf_timeouts_local = 0;
    uint32_t sweep = 0;

    while (remaining > 0) {
        size_t first_wait = n;
        for (size_t i = 0; i < n; ++i) {
            if (done_flags[i] != 0) continue;
            const TinyLfuWait& w = waits[i];
            if (w.sf_shard >= kNumShards || w.sf_slot >= sf_cap) {
                done_flags[i] = 2;
                --remaining;
                continue;
            }
            uint8_t* sp = shard_ptr(w.sf_shard);
            auto* sf_slots = reinterpret_cast<InflightSlot*>(sp + sf_slots_off_);
            const uint8_t* sf_data = sp + sf_data_off_;
            InflightSlot& inf = sf_slots[w.sf_slot];

            const uint32_t st = inf.state.load(std::memory_order_acquire);
            const uint32_t g = __atomic_load_n(&inf.gen, __ATOMIC_ACQUIRE);
            if (g != w.sf_gen) {
                done_flags[i] = 2;
                --remaining;
            } else if (st == kSfDone) {
                std::memcpy(out_hits_buf + size_t(w.out_idx) * rb, sf_data + size_t(w.sf_slot) * rb, rb);
                done_flags[i] = 1;
                --remaining;
                ++sf_coalesced_local;
            } else if (st == kSfFailed || st == kSfFree) {
                done_flags[i] = 2;
                --remaining;
            } else if (first_wait == n) {
                first_wait = i;
            }
        }
        if (remaining == 0 || first_wait == n) break;

        const TinyLfuWait& w0 = waits[first_wait];
        auto* sf_slots0 = reinterpret_cast<InflightSlot*>(shard_ptr(w0.sf_shard) + sf_slots_off_);
        InflightSlot& inf0 = sf_slots0[w0.sf_slot];
        const uint64_t now_ns = now_monotonic_ns();
        const int32_t opid = __atomic_load_n(&inf0.owner_pid, __ATOMIC_RELAXED);
        const uint64_t cns = __atomic_load_n(&inf0.claim_ns, __ATOMIC_RELAXED);
        const bool owner_dead = (now_ns > cns && (now_ns - cns) > 20000000ULL &&
                                 opid > 0 && ::kill(opid, 0) != 0 && errno == ESRCH);

        if (now_ns >= deadline) {
            for (size_t i = 0; i < n; ++i) {
                if (done_flags[i] == 0) {
                    done_flags[i] = 3;
                    ++sf_timeouts_local;
                }
            }
            remaining = 0;
            break;
        } else if (owner_dead) {
            for (size_t i = 0; i < n; ++i) {
                if (done_flags[i] != 0) continue;
                const TinyLfuWait& wi = waits[i];
                auto* sfi = reinterpret_cast<InflightSlot*>(shard_ptr(wi.sf_shard) + sf_slots_off_);
                if (__atomic_load_n(&sfi[wi.sf_slot].owner_pid, __ATOMIC_RELAXED) == opid) {
                    done_flags[i] = 3;
                    ++sf_timeouts_local;
                    --remaining;
                }
            }
        } else if (sweep < 4u) {
            for (int p = 0; p < 16; ++p) {
#if defined(__x86_64__)
                __asm__ __volatile__("pause" ::: "memory");
#endif
            }
            ++sweep;
        } else {
            futex_wait_shared(&inf0.state, kSfPending, 1000000ULL);
        }
    }

    // Batch release phase: 1 lock per touched shard.
    std::array<uint32_t, kNumShards> counts{};
    for (size_t i = 0; i < n; ++i) {
        if (waits[i].sf_shard < kNumShards && waits[i].sf_slot < sf_cap) {
            counts[waits[i].sf_shard]++;
        }
    }
    std::array<uint32_t, kNumShards + 1> offsets{};
    for (size_t s = 0; s < kNumShards; ++s) offsets[s + 1] = offsets[s] + counts[s];
    const uint32_t total = offsets[kNumShards];
    std::array<uint32_t, 128> stack_order{};
    std::vector<uint32_t> heap_order;
    uint32_t* order = stack_order.data();
    if (total > stack_order.size()) {
        heap_order.resize(total);
        order = heap_order.data();
    }
    std::array<uint32_t, kNumShards> cursor = {};
    for (size_t s = 0; s < kNumShards; ++s) cursor[s] = offsets[s];
    for (size_t i = 0; i < n; ++i) {
        if (waits[i].sf_shard < kNumShards && waits[i].sf_slot < sf_cap) {
            order[cursor[waits[i].sf_shard]++] = uint32_t(i);
        }
    }

    for (size_t s = 0; s < kNumShards; ++s) {
        const uint32_t b = offsets[s];
        const uint32_t e = offsets[s + 1];
        if (b == e) continue;

        auto* sf_slots = reinterpret_cast<InflightSlot*>(shard_ptr(s) + sf_slots_off_);
        lock_shard(s);
        for (uint32_t k = b; k < e; ++k) {
            const uint32_t wi = order[k];
            const TinyLfuWait& w = waits[wi];
            InflightSlot& inf = sf_slots[w.sf_slot];
            if (inf.gen == w.sf_gen) {
                if (done_flags[wi] == 3 && inf.state.load(std::memory_order_relaxed) == kSfPending) {
                    inf.state.store(kSfFailed, std::memory_order_release);
                    futex_wake_shared(&inf.state);
                }
                if (inf.waiters > 0) {
                    inf.waiters -= 1u;
                    if (inf.waiters == 0 && inf.state.load(std::memory_order_relaxed) != kSfPending) {
                        inf.state.store(kSfFree, std::memory_order_relaxed);
                        __atomic_store_n(&inf.gen, inf.gen + 1u, __ATOMIC_RELEASE);
                    }
                }
            }
            if (done_flags[wi] != 1) {
                out_fallbacks.push_back(TinyLfuMiss{w.rid, w.out_idx, 1, 1, 0, kInvalidSfSlot, 0});
            }
        }
        unlock_shard(s);
    }

    auto* gh = header();
    if (sf_coalesced_local) gh->sf_coalesced.fetch_add(sf_coalesced_local, std::memory_order_relaxed);
    if (sf_timeouts_local) gh->sf_timeouts.fetch_add(sf_timeouts_local, std::memory_order_relaxed);
}

void TinyLfuRowCache::admit_batch(const TinyLfuMiss* misses, size_t n, const uint8_t* fetched_buf,
                                  bool packed_fetched) {
    if (!ready() || n == 0) return;

    auto* gh = header();
    uint64_t skips = 0;
    uint64_t admits = 0;
    uint64_t evicts = 0;
    uint64_t rejects = 0;

    std::array<uint32_t, kNumShards> counts{};
    for (size_t i = 0; i < n; ++i) {
        if (!fill_empty_slots_ && (misses[i].repeats < kMinRepeats || misses[i].freq < kMinFreq)) {
            ++skips;
            continue;
        }
        counts[shard_of(misses[i].rid)]++;
    }

    std::array<uint32_t, kNumShards + 1> offsets{};
    for (size_t s = 0; s < kNumShards; ++s) offsets[s + 1] = offsets[s] + counts[s];
    const uint32_t n_cand = offsets[kNumShards];
    if (n_cand == 0) {
        if (skips) gh->cold_skips.fetch_add(skips, std::memory_order_relaxed);
        return;
    }

    std::array<uint32_t, 128> stack_order{};
    std::vector<uint32_t> heap_order;
    uint32_t* order = stack_order.data();
    if (n_cand > stack_order.size()) {
        heap_order.resize(n_cand);
        order = heap_order.data();
    }
    std::array<uint32_t, kNumShards> cursor = {};
    for (size_t s = 0; s < kNumShards; ++s) cursor[s] = offsets[s];
    for (size_t i = 0; i < n; ++i) {
        if (!fill_empty_slots_ && (misses[i].repeats < kMinRepeats || misses[i].freq < kMinFreq)) continue;
        const size_t s = shard_of(misses[i].rid);
        order[cursor[s]++] = uint32_t(i);
    }

    const size_t rb = row_bytes_;
    const uint32_t cap = cap_per_shard_;
    const uint32_t max_probes = std::min<uint32_t>(cap * 2u, uint32_t(kMaxClockProbes));

    for (size_t s = 0; s < kNumShards; ++s) {
        const uint32_t b = offsets[s];
        const uint32_t e = offsets[s + 1];
        if (b == e) continue;

        uint8_t* sp = shard_ptr(s);
        auto* sh = reinterpret_cast<ShardHeader*>(sp);
        auto* sketch = reinterpret_cast<uint64_t*>(sp + sketch_off_);
        auto* buckets = reinterpret_cast<uint32_t*>(sp + buckets_off_);
        auto* slots = reinterpret_cast<ClockSlot*>(sp + slots_off_);
        uint8_t* data = sp + data_off_;

        lock_shard(s);
        for (uint32_t k = b; k < e; ++k) {
            const uint32_t mi = order[k];
            const TinyLfuMiss& m = misses[mi];
            const bool is_warm = (m.repeats >= kMinRepeats && m.freq >= kMinFreq);
            const uint32_t existing = clock_find(buckets, bucket_cap_, slots, m.rid);
            if (existing != 0) {
                slots[existing - 1].meta |= kRefBit;
                continue;
            }
            uint32_t slot = 0;
            bool evicted = false;
            uint32_t init_meta = kRefBit;
            if (sh->used_slots < cap) {
                slot = sh->used_slots++;
                init_meta = is_warm ? kRefBit : 0u;
            } else {
                if (!is_warm) {
                    ++skips;
                    continue;
                }
                bool found = false;
                for (uint32_t p = 0; p < max_probes; ++p) {
                    const uint32_t i = sh->hand;
                    sh->hand = (i + 1u == cap) ? 0u : (i + 1u);
                    if ((slots[i].meta & kRefBit) != 0) {
                        slots[i].meta &= ~kRefBit;
                        continue;
                    }
                    // Strict '>' admission check (equal frequency loses, matches Gaudium qwen4_ple_cache.rs!).
                    if (m.freq > sketch_estimate(sketch, sketch_width_, slots[i].rid)) {
                        slot = i;
                        found = true;
                    }
                    break;  // stop at first unreferenced slot
                }
                if (!found) {
                    ++rejects;
                    continue;
                }
                clock_unlink(buckets, bucket_cap_, slots, slots[slot].rid);
                evicted = true;
            }
            const uint32_t bk = hash_bucket(m.rid, bucket_cap_);
            slots[slot].rid = m.rid;
            slots[slot].next = buckets[bk];
            slots[slot].meta = init_meta;
            buckets[bk] = slot + 1u;

            const size_t src_idx = packed_fetched ? size_t(mi) : size_t(m.out_idx);
            std::memcpy(data + size_t(slot) * rb, fetched_buf + src_idx * rb, rb);
            ++admits;
            if (evicted) ++evicts;
        }
        unlock_shard(s);
    }

    if (skips) gh->cold_skips.fetch_add(skips, std::memory_order_relaxed);

    if (admits) gh->admissions.fetch_add(admits, std::memory_order_relaxed);
    if (evicts) gh->evictions.fetch_add(evicts, std::memory_order_relaxed);
    if (rejects) gh->rejections.fetch_add(rejects, std::memory_order_relaxed);
}

TinyLfuStats TinyLfuRowCache::stats() const noexcept {
    TinyLfuStats st{};
    if (!base_) return st;
    const auto* gh = header();
    st.hits = gh->hits.load(std::memory_order_relaxed);
    st.misses = gh->misses.load(std::memory_order_relaxed);
    st.cold_skips = gh->cold_skips.load(std::memory_order_relaxed);
    st.admissions = gh->admissions.load(std::memory_order_relaxed);
    st.evictions = gh->evictions.load(std::memory_order_relaxed);
    st.rejections = gh->rejections.load(std::memory_order_relaxed);
    st.sketch_halvings = gh->sketch_halvings.load(std::memory_order_relaxed);
    st.sf_coalesced = gh->sf_coalesced.load(std::memory_order_relaxed);
    st.sf_timeouts = gh->sf_timeouts.load(std::memory_order_relaxed);
    uint64_t used = 0;
    for (size_t s = 0; s < kNumShards; ++s) {
        const auto* sh = reinterpret_cast<const ShardHeader*>(shard_ptr(s));
        used += __atomic_load_n(&sh->used_slots, __ATOMIC_RELAXED);
    }
    st.used_slots = used;
    return st;
}

void TinyLfuRowCache::reset_stats() noexcept {
    if (!base_) return;
    auto* gh = header();
    gh->hits.store(0, std::memory_order_relaxed);
    gh->misses.store(0, std::memory_order_relaxed);
    gh->cold_skips.store(0, std::memory_order_relaxed);
    gh->admissions.store(0, std::memory_order_relaxed);
    gh->evictions.store(0, std::memory_order_relaxed);
    gh->rejections.store(0, std::memory_order_relaxed);
    gh->sketch_halvings.store(0, std::memory_order_relaxed);
    gh->sf_coalesced.store(0, std::memory_order_relaxed);
    gh->sf_timeouts.store(0, std::memory_order_relaxed);
}

void TinyLfuRowCache::debug_saturate_sketch() {
    if (!ready()) return;
    const size_t n_words = size_t(sketch_width_) >> 2;
    for (size_t s = 0; s < kNumShards; ++s) {
        lock_shard(s);
        auto* sketch = reinterpret_cast<uint64_t*>(shard_ptr(s) + sketch_off_);
        std::memset(sketch, 0xff, n_words * sizeof(uint64_t));
        unlock_shard(s);
    }
}

}  // namespace g2m
