// SPDX-License-Identifier: Apache-2.0
// Layer 2: Unified Radix Prefix Cache + PCIe DevVA THP Slab Pool + Optional NVMe L2.
#include "g2m/unified_prefix_cache.hpp"
#include "g2m/pmmu_guards.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace g2m {
namespace {

constexpr uint32_t kBlkFlagBlock0 = 1u;

struct UnifiedBlockFileHeader {
    uint64_t magic = 0u;
    uint32_t version = 1u;
    uint32_t header_crc32 = 0u;
    uint64_t block_fp_h1 = 0u;
    uint64_t block_fp_h2 = 0u;
    uint64_t key_h1 = 0u;
    uint64_t key_h2 = 0u;
    uint32_t flags = 0u;
    uint32_t reserved = 0u;
    uint64_t payload_bytes = 0u;
    uint32_t payload_crc32 = 0u;
    uint32_t pad = 0u;
};
static_assert(sizeof(UnifiedBlockFileHeader) == 72u, "UnifiedBlockFileHeader must be 72 bytes");

struct UnifiedCkptFileHeader {
    uint64_t magic = 0u;
    uint32_t version = 1u;
    uint32_t header_crc32 = 0u;
    uint64_t layout_hash = 0u;
    uint64_t model_fp_h1 = 0u;
    uint64_t model_fp_h2 = 0u;
    uint64_t anchor_h1 = 0u;
    uint64_t anchor_h2 = 0u;
    uint64_t full_h1 = 0u;
    uint64_t full_h2 = 0u;
    uint32_t prefix_len = 0u;
    uint32_t num_blocks = 0u;
    uint64_t payload_bytes = 0u;
    uint32_t payload_crc32 = 0u;
    uint32_t pad = 0u;
};
static_assert(sizeof(UnifiedCkptFileHeader) == 96u, "UnifiedCkptFileHeader must be 96 bytes");

inline size_t align_up_sz(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline uint64_t mix64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    x ^= x >> 31;
    return x;
}

template <typename Hdr>
uint32_t hdr_crc32(Hdr h) noexcept {
    h.header_crc32 = 0u;
    return PrefixHash128::crc32(&h, sizeof(Hdr));
}

bool write_all_fd(int fd, const void* buf, size_t len) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t off = 0u;
    while (off < len) {
        const ssize_t w = ::write(fd, p + off, len - off);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        off += size_t(w);
    }
    return true;
}

bool read_all_fd(int fd, void* buf, size_t len) noexcept {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t off = 0u;
    while (off < len) {
        const ssize_t r = ::read(fd, p + off, len - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        off += size_t(r);
    }
    return true;
}

bool atomic_write_file(const std::string& path,
                       const void* hdr, size_t hdr_len,
                       const void* payload, size_t payload_len) noexcept {
    const std::string tmp = path + ".tmp." + std::to_string(static_cast<unsigned long long>(::getpid()));
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return false;
    bool ok = write_all_fd(fd, hdr, hdr_len);
    if (ok && payload_len > 0u) {
        ok = write_all_fd(fd, payload, payload_len);
    }
    if (ok) (void)::fsync(fd);
    ::close(fd);
    if (!ok) {
        ::unlink(tmp.c_str());
        return false;
    }
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

PrefixHash128 mix_bytes_into(PrefixHash128 h, const void* data, size_t len) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    uint64_t a = h.h1;
    uint64_t b = h.h2;
    size_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0u;
        std::memcpy(&w, p + i, 8u);
        a = mix64(a ^ w);
        b = mix64(b + w + 0x9e3779b97f4a7c15ull);
        i += 8u;
    }
    if (i < len) {
        uint64_t tail = 0u;
        std::memcpy(&tail, p + i, len - i);
        a = mix64(a ^ tail ^ (uint64_t(len - i) << 56));
        b = mix64(b + tail + 0xbf58476d1ce4e5b9ull);
    }
    a = mix64(a ^ uint64_t(len));
    b = mix64(b ^ (uint64_t(len) * 0x94d049bb133111ebull));
    return PrefixHash128{a, b};
}

}  // namespace

// ============================================================================
// PrefixDevVaSlabPool
// ============================================================================

PrefixDevVaSlabPool::~PrefixDevVaSlabPool() {
    release_all();
}

void PrefixDevVaSlabPool::init(const Config& cfg) {
    std::lock_guard<std::mutex> lk(mu_);
    release_all_locked();
    cfg_ = cfg;
    const uint64_t bb = std::max<uint64_t>(1ull, cfg_.block_bytes);
    block_stride_ = uint64_t(align_up_sz(size_t(bb), 4096u));
    initialized_ = true;
}

bool PrefixDevVaSlabPool::initialized() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return initialized_;
}

void PrefixDevVaSlabPool::release_all_locked() noexcept {
    for (auto& s : slabs_) {
        if (s.dev_va != 0ull && cfg_.unmap_host_pcie) {
            try {
                cfg_.unmap_host_pcie(s.dev_va);
            } catch (...) {
            }
            s.dev_va = 0ull;
        }
        if (s.base != nullptr && s.bytes > 0u) {
            ::munmap(s.base, s.bytes);
            s.base = nullptr;
            s.bytes = 0u;
        }
    }
    slabs_.clear();
    free_slots_.clear();
}

void PrefixDevVaSlabPool::release_all() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    release_all_locked();
    initialized_ = false;
}

PrefixDevVaSlot PrefixDevVaSlabPool::acquire_slot() {
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) {
        throw std::logic_error("PrefixDevVaSlabPool::acquire_slot called before init");
    }
    if (free_slots_.empty()) {
        const uint64_t bb = std::max<uint64_t>(1ull, cfg_.block_bytes);
        const uint32_t max_sl = std::max(1u, cfg_.max_slots_per_slab);
        const uint32_t cap = std::clamp<uint32_t>(
            uint32_t(cfg_.ram_budget_bytes / bb), 1u, max_sl);
        constexpr size_t k2M = 2ull << 20;
        const size_t raw_bytes = size_t(cap) * size_t(block_stride_);
        const size_t slab_bytes = align_up_sz(raw_bytes, k2M);
        // Over-allocate by 2 MiB and trim head/tail because mmap only guarantees 4 KiB alignment
        // (preserving 0x1ffe1 2 MiB Host PMMU hits on Gaudi2; G2-BUG-31). Retry up to 2 fresh VMAs
        // on transient MADV_COLLAPSE EAGAIN/ENOMEM/EBUSY strictly before exposing the pointer (0 UAF).
        void* p = nullptr;
        constexpr int kMaxThpAttempts = 2;
        for (int attempt = 0; attempt < kMaxThpAttempts; ++attempt) {
            const size_t req_bytes = slab_bytes + k2M;
            void* raw_p = ::mmap(nullptr, req_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (raw_p == MAP_FAILED) {
                throw std::runtime_error("PrefixDevVaSlabPool: mmap slab failed");
            }
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_p);
            const uintptr_t aligned_addr = (raw_addr + k2M - 1u) & ~(k2M - 1u);
            const size_t head = size_t(aligned_addr - raw_addr);
            const size_t tail = req_bytes - head - slab_bytes;
            if (head > 0u) ::munmap(raw_p, head);
            if (tail > 0u) ::munmap(reinterpret_cast<void*>(aligned_addr + slab_bytes), tail);
            void* cand = reinterpret_cast<void*>(aligned_addr);
#ifdef MADV_HUGEPAGE
            (void)::madvise(cand, slab_bytes, MADV_HUGEPAGE);
#endif
            std::memset(cand, 0, slab_bytes);
            const auto pres = promote_host_thp_2m(cand, slab_bytes, /*max_attempts=*/2);
            if (pres.attempted && !pres.succeeded && attempt + 1 < kMaxThpAttempts &&
                (pres.last_errno == EAGAIN || pres.last_errno == ENOMEM || pres.last_errno == EBUSY)) {
                ::munmap(cand, slab_bytes);
                continue;
            }
            p = cand;
            break;
        }
        struct SlabAllocGuard {
            void* ptr = nullptr;
            size_t len = 0u;
            uint64_t va = 0ull;
            const std::function<void(uint64_t)>* unmap_fn = nullptr;
            ~SlabAllocGuard() {
                if (va != 0ull && unmap_fn && *unmap_fn) {
                    try { (*unmap_fn)(va); } catch (...) {}
                }
                if (ptr != nullptr) ::munmap(ptr, len);
            }
        } guard{p, slab_bytes, 0ull, &cfg_.unmap_host_pcie};
        if (cfg_.map_host_pcie) {
            guard.va = cfg_.map_host_pcie(p, slab_bytes);
        }
        const uint32_t sidx = uint32_t(slabs_.size());
        slabs_.push_back(Slab{p, slab_bytes, guard.va, cap, block_stride_});
        guard.ptr = nullptr;
        guard.va = 0ull;
        free_slots_.reserve(free_slots_.size() + size_t(cap));
        for (int i = int(cap) - 1; i >= 0; --i) {
            free_slots_.push_back(SlotId{sidx, uint32_t(i)});
        }
    }
    const SlotId sl = free_slots_.back();
    free_slots_.pop_back();
    const Slab& slab = slabs_[sl.slab_idx];
    const size_t off = size_t(sl.slot_idx) * size_t(slab.stride);
    return PrefixDevVaSlot{
        static_cast<uint8_t*>(slab.base) + off,
        (slab.dev_va != 0ull) ? (slab.dev_va + uint64_t(off)) : 0ull,
        sl.slab_idx,
        sl.slot_idx,
    };
}

PrefixDevVaSlot PrefixDevVaSlabPool::acquire_fixed_slab(uint64_t bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    constexpr size_t k2M = 2ull << 20;
    const size_t raw = std::max<size_t>(1u, size_t(bytes));
    const size_t slab_bytes = align_up_sz(raw, k2M);
    void* p = nullptr;
    constexpr int kMaxThpAttempts = 2;
    for (int attempt = 0; attempt < kMaxThpAttempts; ++attempt) {
        const size_t req_bytes = slab_bytes + k2M;
        void* raw_p = ::mmap(nullptr, req_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw_p == MAP_FAILED) {
            throw std::runtime_error("PrefixDevVaSlabPool: mmap fixed slab failed");
        }
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_p);
        const uintptr_t aligned_addr = (raw_addr + k2M - 1u) & ~(k2M - 1u);
        const size_t head = size_t(aligned_addr - raw_addr);
        const size_t tail = req_bytes - head - slab_bytes;
        if (head > 0u) ::munmap(raw_p, head);
        if (tail > 0u) ::munmap(reinterpret_cast<void*>(aligned_addr + slab_bytes), tail);
        void* cand = reinterpret_cast<void*>(aligned_addr);
#ifdef MADV_HUGEPAGE
        (void)::madvise(cand, slab_bytes, MADV_HUGEPAGE);
#endif
        std::memset(cand, 0, slab_bytes);
        const auto pres = promote_host_thp_2m(cand, slab_bytes, /*max_attempts=*/2);
        if (pres.attempted && !pres.succeeded && attempt + 1 < kMaxThpAttempts &&
            (pres.last_errno == EAGAIN || pres.last_errno == ENOMEM || pres.last_errno == EBUSY)) {
            ::munmap(cand, slab_bytes);
            continue;
        }
        p = cand;
        break;
    }
    struct SlabAllocGuard {
        void* ptr = nullptr;
        size_t len = 0u;
        uint64_t va = 0ull;
        const std::function<void(uint64_t)>* unmap_fn = nullptr;
        ~SlabAllocGuard() {
            if (va != 0ull && unmap_fn && *unmap_fn) {
                try { (*unmap_fn)(va); } catch (...) {}
            }
            if (ptr != nullptr) ::munmap(ptr, len);
        }
    } guard{p, slab_bytes, 0ull, &cfg_.unmap_host_pcie};
    if (cfg_.map_host_pcie) {
        guard.va = cfg_.map_host_pcie(p, slab_bytes);
    }
    const uint64_t dev_va = guard.va;
    const uint32_t sidx = uint32_t(slabs_.size());
    slabs_.push_back(Slab{p, slab_bytes, dev_va, 1u, uint64_t(slab_bytes)});
    guard.ptr = nullptr;
    guard.va = 0ull;
    return PrefixDevVaSlot{static_cast<uint8_t*>(p), dev_va, sidx, 0u};
}

void PrefixDevVaSlabPool::release_slot(const PrefixDevVaSlot& s) {
    std::lock_guard<std::mutex> lk(mu_);
    if (s.slab_idx < slabs_.size() && s.slot_idx < slabs_[s.slab_idx].cap) {
        free_slots_.push_back(SlotId{s.slab_idx, s.slot_idx});
    }
}

size_t PrefixDevVaSlabPool::slab_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return slabs_.size();
}

size_t PrefixDevVaSlabPool::mapped_slab_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    size_t n = 0u;
    for (const auto& s : slabs_) {
        if (s.dev_va != 0ull) ++n;
    }
    return n;
}

uint64_t PrefixDevVaSlabPool::total_mapped_bytes() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    uint64_t tot = 0ull;
    for (const auto& s : slabs_) {
        if (s.dev_va != 0ull) tot += uint64_t(s.bytes);
    }
    return tot;
}

uint64_t PrefixDevVaSlabPool::dev_va_of(uint32_t slab_idx, uint32_t slot_idx) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (slab_idx >= slabs_.size()) return 0ull;
    const Slab& s = slabs_[slab_idx];
    if (s.dev_va == 0ull || slot_idx >= s.cap) return 0ull;
    return s.dev_va + uint64_t(slot_idx) * s.stride;
}

uint8_t* PrefixDevVaSlabPool::ptr_of(uint32_t slab_idx, uint32_t slot_idx) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (slab_idx >= slabs_.size()) return nullptr;
    const Slab& s = slabs_[slab_idx];
    if (!s.base || slot_idx >= s.cap) return nullptr;
    return static_cast<uint8_t*>(s.base) + size_t(slot_idx) * size_t(s.stride);
}

// ============================================================================
// Fingerprinting & Prefix Hashing Helpers
// ============================================================================

PrefixHash128 compute_unified_model_fingerprint(const std::string& weights_path,
                                                uint64_t layout_hash,
                                                uint32_t tp_rank,
                                                uint32_t tp_world,
                                                const std::string& salt,
                                                bool include_rank) noexcept {
    PrefixHash128 h = PrefixHash128::seed();
    const uint64_t tag = include_rank ? 0x4732434B50544650ull : 0x4732424C4B465031ull;
    h = mix_bytes_into(h, &tag, sizeof(tag));
    namespace fs = std::filesystem;
    std::error_code ec;
    const uint64_t fsz = fs::is_regular_file(weights_path, ec) ? uint64_t(fs::file_size(weights_path, ec)) : 0ull;
    int64_t mtime_ns = 0;
    if (!ec && fsz > 0ull) {
        const auto ft = fs::last_write_time(weights_path, ec);
        if (!ec) mtime_ns = int64_t(ft.time_since_epoch().count());
    }
    if (fsz > 0ull) {
        h = mix_bytes_into(h, &fsz, sizeof(fsz));
        h = mix_bytes_into(h, &mtime_ns, sizeof(mtime_ns));
    } else if (!weights_path.empty()) {
        h = mix_bytes_into(h, weights_path.data(), weights_path.size());
    }
    const uint64_t fields[] = {
        layout_hash,
        uint64_t(tp_world),
        include_rank ? uint64_t(tp_rank) : 0xFFFFFFFFull,
    };
    h = mix_bytes_into(h, fields, sizeof(fields));
    if (!salt.empty()) {
        h = mix_bytes_into(h, salt.data(), salt.size());
    }
    return h;
}

UnifiedPrefixKeys compute_unified_prefix_keys(const int32_t* tokens,
                                              size_t prefix_len,
                                              uint32_t block_tokens,
                                              const std::vector<VlPrefixSpan>* vl_spans) noexcept {
    UnifiedPrefixKeys out;
    out.prefix_len = uint32_t(prefix_len);
    const size_t bt = std::max<size_t>(1u, size_t(block_tokens));
    PrefixHash128 h = PrefixHash128::seed();
    const size_t n_blk = prefix_len / bt;
    out.block_keys.reserve(n_blk);
    for (size_t b = 0u; b < n_blk; ++b) {
        const size_t off = b * bt;
        h = PrefixHash128::advance_range(h, tokens + off, int(off), int(bt), vl_spans);
        out.block_keys.push_back(h);
    }
    out.anchor_key = h;
    const size_t tail = prefix_len % bt;
    if (tail > 0u) {
        const size_t off = n_blk * bt;
        h = PrefixHash128::advance_range(h, tokens + off, int(off), int(tail), vl_spans);
    }
    out.full_key = h;
    return out;
}

// ============================================================================
// UnifiedRadixPrefixCache
// ============================================================================

UnifiedRadixPrefixCache::UnifiedRadixPrefixCache(const PrefixBlockLayout& layout,
                                                 const UnifiedPrefixCacheConfig& cfg,
                                                 BoundarySnapshotCodec codec)
    : layout_(layout), cfg_(cfg), codec_(std::move(codec)) {
    if (layout_.block_tokens == 0u) layout_.block_tokens = 256u;
    PrefixDevVaSlabPool::Config sc;
    sc.block_bytes = layout_.block_bytes;
    sc.ram_budget_bytes = cfg_.ram_budget_bytes;
    sc.max_slots_per_slab = cfg_.max_slots_per_slab;
    sc.map_host_pcie = cfg_.map_host_pcie;
    sc.unmap_host_pcie = cfg_.unmap_host_pcie;
    slab_pool_.init(sc);

    std::lock_guard<std::mutex> lk(mu_);
    if (!cfg_.disk_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(cfg_.disk_dir, ec);
        scan_disk_dir_locked();
    }
    update_gauges_locked();
}

UnifiedRadixPrefixCache::~UnifiedRadixPrefixCache() {
    std::lock_guard<std::mutex> lk(mu_);
    blocks_.clear();
    ckpts_.clear();
    anchor_index_.clear();
    slab_pool_.release_all();
}

std::string UnifiedRadixPrefixCache::block_path(HashKey k) const {
    return cfg_.disk_dir + "/b_" + from_key(k).hex() + layout_.block_ext;
}

std::string UnifiedRadixPrefixCache::ckpt_path(HashKey k) const {
    return cfg_.disk_dir + "/c_" + from_key(k).hex() + "_r" + std::to_string(layout_.tp_rank) + layout_.ckpt_ext;
}

void UnifiedRadixPrefixCache::register_anchor_locked(HashKey anchor, uint32_t prefix_len, HashKey full_key) {
    auto& vec = anchor_index_[anchor];
    for (const auto& am : vec) {
        if (am.full_key == full_key) return;
    }
    vec.push_back(AnchorMeta{prefix_len, full_key});
}

void UnifiedRadixPrefixCache::unregister_anchor_locked(HashKey anchor, HashKey full_key) {
    const auto it = anchor_index_.find(anchor);
    if (it == anchor_index_.end()) return;
    auto& vec = it->second;
    vec.erase(std::remove_if(vec.begin(), vec.end(),
                             [&](const AnchorMeta& am) { return am.full_key == full_key; }),
              vec.end());
    if (vec.empty()) anchor_index_.erase(it);
}

void UnifiedRadixPrefixCache::update_gauges_locked() noexcept {
    used_bytes_atomic_.store(used_bytes_, std::memory_order_relaxed);
    num_blocks_atomic_.store(uint64_t(blocks_.size()), std::memory_order_relaxed);
    num_ckpts_atomic_.store(uint64_t(ckpts_.size()), std::memory_order_relaxed);
}

void UnifiedRadixPrefixCache::scan_disk_dir_locked() {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(cfg_.disk_dir, ec)) return;
    const std::string suffix = "_r" + std::to_string(layout_.tp_rank) + layout_.ckpt_ext;
    for (const auto& entry : fs::directory_iterator(cfg_.disk_dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        const std::string fname = entry.path().filename().string();
        // Clean up any stale .tmp files left by prior crashes.
        if (fname.find(".tmp.") != std::string::npos) {
            fs::remove(entry.path(), ec);
            continue;
        }
        if (fname.rfind("c_", 0u) != 0u) continue;
        if (fname.size() <= suffix.size() || fname.compare(fname.size() - suffix.size(), suffix.size(), suffix) != 0) {
            continue;
        }
        const std::string p = entry.path().string();
        const int fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) continue;
        UnifiedCkptFileHeader hdr{};
        const bool read_ok = read_all_fd(fd, &hdr, sizeof(hdr));
        ::close(fd);
        if (!read_ok || hdr.magic != layout_.ckpt_magic || hdr.version != layout_.disk_version ||
            hdr.header_crc32 != hdr_crc32(hdr)) {
            disk_corrupt_rejects_.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        if (hdr.layout_hash != layout_.layout_hash ||
            hdr.model_fp_h1 != cfg_.model_fp.h1 || hdr.model_fp_h2 != cfg_.model_fp.h2) {
            continue;
        }
        if (hdr.num_blocks != hdr.prefix_len / layout_.block_tokens) {
            disk_corrupt_rejects_.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        const HashKey fk{hdr.full_h1, hdr.full_h2};
        const HashKey ak{hdr.anchor_h1, hdr.anchor_h2};
        disk_ckpts_[fk] = DiskCkptMeta{hdr.prefix_len, ak, hdr.num_blocks, p};
        register_anchor_locked(ak, hdr.prefix_len, fk);
    }
}

bool UnifiedRadixPrefixCache::match_longest(const int32_t* tokens,
                                            size_t max_len,
                                            const std::vector<VlPrefixSpan>* vl_spans,
                                            UnifiedPrefixMatch& out) const {
    out = UnifiedPrefixMatch{};
    if (!tokens || max_len == 0u) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (anchor_index_.empty()) return false;

    const size_t bt = size_t(layout_.block_tokens);
    const bool has_disk = !cfg_.disk_dir.empty();
    PrefixHash128 h = PrefixHash128::seed();
    std::vector<PrefixHash128> blk_keys;
    blk_keys.reserve(max_len / bt + 1u);

    uint32_t best_len = 0u;
    PrefixHash128 best_full{};
    size_t best_n_blk = 0u;

    const size_t max_blk = max_len / bt;
    for (size_t b = 0u; b <= max_blk; ++b) {
        const size_t blk_end = b * bt;
        if (b > 0u) {
            const size_t blk_start = (b - 1u) * bt;
            h = PrefixHash128::advance_range(h, tokens + blk_start, int(blk_start), int(bt), vl_spans);
            blk_keys.push_back(h);
        }
        const auto ait = anchor_index_.find(to_key(h));
        if (ait == anchor_index_.end()) continue;
        for (const auto& am : ait->second) {
            if (am.prefix_len == 0u || size_t(am.prefix_len) > max_len || am.prefix_len <= best_len) continue;
            if (am.prefix_len < blk_end || am.prefix_len >= blk_end + bt) continue;
            const size_t tail = size_t(am.prefix_len) - blk_end;
            const PrefixHash128 cand = (tail == 0u)
                                           ? h
                                           : PrefixHash128::advance_range(h, tokens + blk_end, int(blk_end),
                                                                          int(tail), vl_spans);
            if (to_key(cand) != am.full_key) continue;
            const bool in_ram = (ckpts_.find(am.full_key) != ckpts_.end());
            const bool in_disk = has_disk && (disk_ckpts_.find(am.full_key) != disk_ckpts_.end());
            if (!in_ram && !in_disk) continue;

            bool all_blks_ok = true;
            for (const auto& bk : blk_keys) {
                const HashKey hbk = to_key(bk);
                if (blocks_.find(hbk) != blocks_.end()) continue;
                if (has_disk) {
                    std::error_code ec;
                    if (std::filesystem::is_regular_file(block_path(hbk), ec)) continue;
                }
                all_blks_ok = false;
                break;
            }
            if (!all_blks_ok) continue;
            best_len = am.prefix_len;
            best_full = cand;
            best_n_blk = b;
        }
    }
    if (best_len == 0u) return false;
    out.prefix_len = best_len;
    out.full_key = best_full;
    out.block_keys.assign(blk_keys.begin(), blk_keys.begin() + ptrdiff_t(best_n_blk));
    return true;
}

bool UnifiedRadixPrefixCache::has_checkpoint(PrefixHash128 full_key) const {
    std::lock_guard<std::mutex> lk(mu_);
    return ckpts_.find(to_key(full_key)) != ckpts_.end();
}

std::vector<uint32_t> UnifiedRadixPrefixCache::missing_block_indices(const UnifiedPrefixKeys& keys) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<uint32_t> missing;
    for (uint32_t i = 0u; i < uint32_t(keys.block_keys.size()); ++i) {
        if (blocks_.find(to_key(keys.block_keys[i])) == blocks_.end()) {
            missing.push_back(i);
        }
    }
    return missing;
}

void UnifiedRadixPrefixCache::evict_ram_locked(const std::vector<HashKey>& pin_blocks, const HashKey* pin_ckpt) {
    auto is_pinned_blk = [&](HashKey k) {
        for (const auto& p : pin_blocks) {
            if (p == k) return true;
        }
        return false;
    };
    while (used_bytes_ > cfg_.ram_budget_bytes) {
        auto victim = blocks_.end();
        uint64_t best_lru = std::numeric_limits<uint64_t>::max();
        for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
            if (it->second.ref_count == 0u && !is_pinned_blk(it->first) && it->second.last_use < best_lru) {
                best_lru = it->second.last_use;
                victim = it;
            }
        }
        if (victim == blocks_.end()) break;
        used_bytes_ -= std::min(used_bytes_, victim->second.bytes);
        slab_pool_.release_slot(victim->second.slot);
        blocks_.erase(victim);
    }
    while (used_bytes_ > cfg_.ram_budget_bytes) {
        auto victim = ckpts_.end();
        uint64_t best_lru = std::numeric_limits<uint64_t>::max();
        for (auto it = ckpts_.begin(); it != ckpts_.end(); ++it) {
            if (pin_ckpt && it->first == *pin_ckpt) continue;
            if (it->second.last_use < best_lru) {
                best_lru = it->second.last_use;
                victim = it;
            }
        }
        if (victim == ckpts_.end()) break;
        const HashKey fk = victim->first;
        const HashKey ak = victim->second.anchor_key;
        const uint64_t cbytes = victim->second.bytes;
        const std::vector<HashKey> bkeys = victim->second.block_keys;
        ckpts_.erase(victim);
        if (cfg_.on_checkpoint_evicted) {
            cfg_.on_checkpoint_evicted(from_key(fk));
        }
        used_bytes_ -= std::min(used_bytes_, cbytes);
        if (disk_ckpts_.find(fk) == disk_ckpts_.end()) {
            unregister_anchor_locked(ak, fk);
        }
        for (const HashKey& bk : bkeys) {
            auto bit = blocks_.find(bk);
            if (bit == blocks_.end()) continue;
            if (bit->second.ref_count > 0u) --bit->second.ref_count;
            if (bit->second.ref_count == 0u && !is_pinned_blk(bk)) {
                used_bytes_ -= std::min(used_bytes_, bit->second.bytes);
                slab_pool_.release_slot(bit->second.slot);
                blocks_.erase(bit);
            }
        }
    }
}

bool UnifiedRadixPrefixCache::load_block_from_disk_locked(HashKey blk_key, bool is_block0,
                                                          uint8_t* dst, size_t dst_bytes) {
    if (cfg_.disk_dir.empty() || !dst) return false;
    const std::string p = block_path(blk_key);
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) return false;
    UnifiedBlockFileHeader hdr{};
    const uint64_t exp_bytes = layout_.block_bytes;
    bool ok = (dst_bytes == size_t(exp_bytes)) && read_all_fd(fd, &hdr, sizeof(hdr));
    if (ok) {
        const uint32_t exp_flags = (is_block0 ? kBlkFlagBlock0 : 0u) | layout_.block_flags;
        ok = (hdr.magic == layout_.block_magic && hdr.version == layout_.disk_version &&
              hdr.header_crc32 == hdr_crc32(hdr) &&
              hdr.block_fp_h1 == cfg_.block_fp.h1 && hdr.block_fp_h2 == cfg_.block_fp.h2 &&
              hdr.key_h1 == blk_key.h1 && hdr.key_h2 == blk_key.h2 &&
              hdr.flags == exp_flags && hdr.payload_bytes == exp_bytes);
    }
    if (ok) {
        ok = read_all_fd(fd, dst, size_t(exp_bytes));
        if (ok) {
            ok = (PrefixHash128::crc32(dst, size_t(exp_bytes)) == hdr.payload_crc32);
        }
    }
    ::close(fd);
    if (!ok) {
        disk_corrupt_rejects_.fetch_add(1u, std::memory_order_relaxed);
    }
    return ok;
}

bool UnifiedRadixPrefixCache::load_ckpt_from_disk_locked(HashKey full_key, const UnifiedPrefixKeys& keys,
                                                         CkptEntry& out) {
    const auto dit = disk_ckpts_.find(full_key);
    if (dit == disk_ckpts_.end()) return false;
    const int fd = ::open(dit->second.path.c_str(), O_RDONLY);
    if (fd < 0) {
        disk_ckpts_.erase(dit);
        return false;
    }
    UnifiedCkptFileHeader hdr{};
    bool ok = read_all_fd(fd, &hdr, sizeof(hdr));
    if (ok) {
        ok = (hdr.magic == layout_.ckpt_magic && hdr.version == layout_.disk_version &&
              hdr.header_crc32 == hdr_crc32(hdr) &&
              hdr.layout_hash == layout_.layout_hash &&
              hdr.model_fp_h1 == cfg_.model_fp.h1 && hdr.model_fp_h2 == cfg_.model_fp.h2 &&
              hdr.full_h1 == full_key.h1 && hdr.full_h2 == full_key.h2 &&
              hdr.anchor_h1 == keys.anchor_key.h1 && hdr.anchor_h2 == keys.anchor_key.h2 &&
              hdr.prefix_len == keys.prefix_len &&
              hdr.num_blocks == uint32_t(keys.block_keys.size()));
    }
    std::vector<uint8_t> payload;
    if (ok) {
        payload.resize(size_t(hdr.payload_bytes));
        if (hdr.payload_bytes > 0u) {
            ok = read_all_fd(fd, payload.data(), size_t(hdr.payload_bytes));
        }
        if (ok) {
            ok = (PrefixHash128::crc32(payload.data(), payload.size()) == hdr.payload_crc32);
        }
        if (ok && codec_.validate) {
            ok = codec_.validate(hdr.prefix_len, payload);
        }
    }
    ::close(fd);
    if (!ok) {
        const HashKey ak = dit->second.anchor_key;
        disk_ckpts_.erase(dit);
        if (ckpts_.find(full_key) == ckpts_.end()) unregister_anchor_locked(ak, full_key);
        disk_corrupt_rejects_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    out.prefix_len = keys.prefix_len;
    out.anchor_key = to_key(keys.anchor_key);
    out.block_keys.clear();
    out.block_keys.reserve(keys.block_keys.size());
    for (const auto& bk : keys.block_keys) out.block_keys.push_back(to_key(bk));
    out.bytes = uint64_t(payload.size());
    out.payload = std::move(payload);
    return true;
}

bool UnifiedRadixPrefixCache::prepare_restore(const UnifiedPrefixKeys& keys, UnifiedRestoreBundle& out) {
    out = UnifiedRestoreBundle{};
    std::lock_guard<std::mutex> lk(mu_);
    const HashKey fk = to_key(keys.full_key);
    std::vector<HashKey> pin_blks;
    pin_blks.reserve(keys.block_keys.size());
    for (const auto& bk : keys.block_keys) pin_blks.push_back(to_key(bk));

    bool used_disk = false;
    auto cit = ckpts_.find(fk);
    if (cit == ckpts_.end()) {
        CkptEntry loaded;
        if (!load_ckpt_from_disk_locked(fk, keys, loaded)) return false;
        used_disk = true;
        loaded.last_use = ++lru_clock_;
        for (const HashKey& bk : loaded.block_keys) {
            auto bit = blocks_.find(bk);
            if (bit != blocks_.end()) ++bit->second.ref_count;
        }
        used_bytes_ += loaded.bytes;
        register_anchor_locked(loaded.anchor_key, loaded.prefix_len, fk);
        cit = ckpts_.emplace(fk, std::move(loaded)).first;
    }

    const size_t blk_bytes = size_t(layout_.block_bytes);
    // Evict cold RAM blocks/checkpoints BEFORE acquiring new PCIe slab slots so restoring from
    // NVMe L2 under a full RAM budget reuses freed slots instead of growing slabs unboundedly.
    size_t missing_cnt = 0u;
    for (const HashKey& bk : pin_blks) {
        if (blocks_.find(bk) == blocks_.end()) ++missing_cnt;
    }
    if (missing_cnt > 0u) {
        const uint64_t need_bytes = uint64_t(missing_cnt) * uint64_t(blk_bytes);
        if (used_bytes_ + need_bytes > cfg_.ram_budget_bytes) {
            const uint64_t old_budget = cfg_.ram_budget_bytes;
            cfg_.ram_budget_bytes = (old_budget > need_bytes) ? (old_budget - need_bytes) : 0ull;
            evict_ram_locked(pin_blks, &fk);
            cfg_.ram_budget_bytes = old_budget;
            update_gauges_locked();
        }
    }
    std::vector<HashKey> loaded_blks_now;
    std::vector<const uint8_t*> ptrs;
    std::vector<uint64_t> dev_vas;
    ptrs.reserve(pin_blks.size());
    dev_vas.reserve(pin_blks.size());
    for (size_t i = 0u; i < pin_blks.size(); ++i) {
        const HashKey bk = pin_blks[i];
        auto bit = blocks_.find(bk);
        if (bit == blocks_.end()) {
            PrefixDevVaSlot sb = slab_pool_.acquire_slot();
            if (!load_block_from_disk_locked(bk, i == 0u, sb.host_ptr, blk_bytes)) {
                slab_pool_.release_slot(sb);
                if (used_disk) {
                    const HashKey ak = cit->second.anchor_key;
                    const uint64_t cb = cit->second.bytes;
                    for (const HashKey& cbk : cit->second.block_keys) {
                        auto rbit = blocks_.find(cbk);
                        if (rbit != blocks_.end() && rbit->second.ref_count > 0u) --rbit->second.ref_count;
                    }
                    ckpts_.erase(cit);
                    if (cfg_.on_checkpoint_evicted) cfg_.on_checkpoint_evicted(from_key(fk));
                    used_bytes_ -= std::min(used_bytes_, cb);
                    if (disk_ckpts_.find(fk) == disk_ckpts_.end()) unregister_anchor_locked(ak, fk);
                }
                for (const HashKey& lbk : loaded_blks_now) {
                    auto rbit = blocks_.find(lbk);
                    if (rbit != blocks_.end() && rbit->second.ref_count == 0u) {
                        used_bytes_ -= std::min(used_bytes_, rbit->second.bytes);
                        slab_pool_.release_slot(rbit->second.slot);
                        blocks_.erase(rbit);
                    }
                }
                update_gauges_locked();
                return false;
            }
            used_disk = true;
            BlockEntry be;
            be.slot = sb;
            be.bytes = uint64_t(blk_bytes);
            be.ref_count = 0u;
            be.last_use = ++lru_clock_;
            used_bytes_ += be.bytes;
            bit = blocks_.emplace(bk, std::move(be)).first;
            loaded_blks_now.push_back(bk);
        } else {
            bit->second.last_use = ++lru_clock_;
        }
        ptrs.push_back(bit->second.slot.host_ptr);
        dev_vas.push_back(bit->second.slot.dev_va);
    }
    for (const HashKey& lbk : loaded_blks_now) {
        auto bit = blocks_.find(lbk);
        if (bit != blocks_.end()) ++bit->second.ref_count;
    }
    cit->second.last_use = ++lru_clock_;
    evict_ram_locked(pin_blks, &fk);
    if (used_disk) disk_hits_.fetch_add(1u, std::memory_order_relaxed);
    update_gauges_locked();
    out.block_ptrs = std::move(ptrs);
    out.block_dev_vas = std::move(dev_vas);
    out.boundary_payload = &cit->second.payload;
    out.prefix_len = cit->second.prefix_len;
    return true;
}

bool UnifiedRadixPrefixCache::write_block_to_disk_locked(HashKey blk_key, bool is_block0,
                                                         const uint8_t* data, size_t bytes) {
    const std::string p = block_path(blk_key);
    std::error_code ec;
    if (std::filesystem::is_regular_file(p, ec)) return true;
    UnifiedBlockFileHeader hdr{};
    hdr.magic = layout_.block_magic;
    hdr.version = layout_.disk_version;
    hdr.block_fp_h1 = cfg_.block_fp.h1;
    hdr.block_fp_h2 = cfg_.block_fp.h2;
    hdr.key_h1 = blk_key.h1;
    hdr.key_h2 = blk_key.h2;
    hdr.flags = (is_block0 ? kBlkFlagBlock0 : 0u) | layout_.block_flags;
    hdr.payload_bytes = uint64_t(bytes);
    hdr.payload_crc32 = PrefixHash128::crc32(data, bytes);
    hdr.header_crc32 = hdr_crc32(hdr);
    return atomic_write_file(p, &hdr, sizeof(hdr), data, bytes);
}

bool UnifiedRadixPrefixCache::write_ckpt_to_disk_locked(HashKey full_key, const UnifiedPrefixKeys& keys,
                                                        const std::vector<uint8_t>& payload) {
    const std::string p = ckpt_path(full_key);
    UnifiedCkptFileHeader hdr{};
    hdr.magic = layout_.ckpt_magic;
    hdr.version = layout_.disk_version;
    hdr.layout_hash = layout_.layout_hash;
    hdr.model_fp_h1 = cfg_.model_fp.h1;
    hdr.model_fp_h2 = cfg_.model_fp.h2;
    hdr.anchor_h1 = keys.anchor_key.h1;
    hdr.anchor_h2 = keys.anchor_key.h2;
    hdr.full_h1 = full_key.h1;
    hdr.full_h2 = full_key.h2;
    hdr.prefix_len = keys.prefix_len;
    hdr.num_blocks = uint32_t(keys.block_keys.size());
    hdr.payload_bytes = uint64_t(payload.size());
    hdr.payload_crc32 = PrefixHash128::crc32(payload.data(), payload.size());
    hdr.header_crc32 = hdr_crc32(hdr);
    if (!atomic_write_file(p, &hdr, sizeof(hdr), payload.data(), payload.size())) return false;
    disk_ckpts_[full_key] = DiskCkptMeta{keys.prefix_len, to_key(keys.anchor_key),
                                         uint32_t(keys.block_keys.size()), p};
    disk_writes_.fetch_add(1u, std::memory_order_relaxed);
    return true;
}

void UnifiedRadixPrefixCache::enforce_disk_budget_locked(const std::string& protected_ckpt_path,
                                                         const std::vector<HashKey>& protected_blks) {
    if (cfg_.disk_dir.empty() || cfg_.disk_max_bytes == 0u) return;
    namespace fs = std::filesystem;
    std::error_code ec;
    struct FileRec {
        fs::path path;
        uint64_t size = 0u;
        int64_t mtime = 0;
        bool is_ckpt = false;
    };
    const std::string own_ckpt_suffix = "_r" + std::to_string(layout_.tp_rank) + layout_.ckpt_ext;
    std::vector<FileRec> own_ckpts;
    std::vector<FileRec> blk_files;
    uint64_t total = 0u;
    const size_t ce_len = layout_.ckpt_ext.size();
    const size_t be_len = layout_.block_ext.size();
    for (const auto& entry : fs::directory_iterator(cfg_.disk_dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        const std::string nm = entry.path().filename().string();
        const bool is_any_c = (nm.rfind("c_", 0u) == 0u && nm.size() > ce_len &&
                               nm.compare(nm.size() - ce_len, ce_len, layout_.ckpt_ext) == 0);
        const bool is_own_c = (nm.rfind("c_", 0u) == 0u && nm.size() > own_ckpt_suffix.size() &&
                               nm.compare(nm.size() - own_ckpt_suffix.size(), own_ckpt_suffix.size(), own_ckpt_suffix) == 0);
        const bool is_b = (nm.rfind("b_", 0u) == 0u && nm.size() > be_len &&
                           nm.compare(nm.size() - be_len, be_len, layout_.block_ext) == 0);
        if (!is_any_c && !is_b) continue;
        const uint64_t sz = uint64_t(entry.file_size(ec));
        const int64_t mt = int64_t(entry.last_write_time(ec).time_since_epoch().count());
        total += sz;
        if (is_own_c) own_ckpts.push_back(FileRec{entry.path(), sz, mt, true});
        else if (is_b) blk_files.push_back(FileRec{entry.path(), sz, mt, false});
    }
    if (total <= cfg_.disk_max_bytes) return;

    auto is_protected_blk_path = [&](const std::string& p) -> bool {
        for (const HashKey& bk : protected_blks) {
            if (block_path(bk) == p) return true;
        }
        return false;
    };
    auto by_mtime = [](const FileRec& a, const FileRec& b) { return a.mtime < b.mtime; };
    std::sort(own_ckpts.begin(), own_ckpts.end(), by_mtime);
    std::sort(blk_files.begin(), blk_files.end(), by_mtime);

    // 1. Evict oldest checkpoints for THIS TP rank first (never touch other TP ranks' c_*_r<k> files
    //    and never delete the newly saved protected_ckpt_path).
    for (const auto& fr : own_ckpts) {
        if (total <= cfg_.disk_max_bytes) break;
        const std::string ps = fr.path.string();
        if (!protected_ckpt_path.empty() && ps == protected_ckpt_path) continue;
        fs::remove(fr.path, ec);
        if (!ec) {
            total -= std::min(total, fr.size);
            for (auto it = disk_ckpts_.begin(); it != disk_ckpts_.end();) {
                if (it->second.path == ps) {
                    const HashKey fk = it->first;
                    const HashKey ak = it->second.anchor_key;
                    it = disk_ckpts_.erase(it);
                    if (ckpts_.find(fk) == ckpts_.end()) unregister_anchor_locked(ak, fk);
                } else {
                    ++it;
                }
            }
        }
    }
    // 2. Only the shared-block writer rank evicts shared block files (excluding protected_blks).
    if (cfg_.write_shared_blocks_to_disk) {
        for (const auto& fr : blk_files) {
            if (total <= cfg_.disk_max_bytes) break;
            const std::string ps = fr.path.string();
            if (is_protected_blk_path(ps)) continue;
            fs::remove(fr.path, ec);
            if (!ec) {
                total -= std::min(total, fr.size);
            }
        }
    }
}

std::vector<PrefixDevVaSlot> UnifiedRadixPrefixCache::acquire_missing_blocks(
    const UnifiedPrefixKeys& keys, std::vector<uint32_t>& out_missing_indices) {
    out_missing_indices.clear();
    std::lock_guard<std::mutex> lk(mu_);
    std::vector<HashKey> pin_blks;
    pin_blks.reserve(keys.block_keys.size());
    for (uint32_t i = 0u; i < uint32_t(keys.block_keys.size()); ++i) {
        const HashKey bk = to_key(keys.block_keys[i]);
        pin_blks.push_back(bk);
        if (blocks_.find(bk) == blocks_.end()) {
            out_missing_indices.push_back(i);
        }
    }
    if (out_missing_indices.empty()) return {};
    const uint64_t need_bytes = uint64_t(out_missing_indices.size()) * layout_.block_bytes;
    if (used_bytes_ + need_bytes > cfg_.ram_budget_bytes) {
        const uint64_t old_budget = cfg_.ram_budget_bytes;
        cfg_.ram_budget_bytes = (old_budget > need_bytes) ? (old_budget - need_bytes) : 0ull;
        evict_ram_locked(pin_blks, nullptr);
        cfg_.ram_budget_bytes = old_budget;
        update_gauges_locked();
    }
    std::vector<PrefixDevVaSlot> bufs;
    bufs.reserve(out_missing_indices.size());
    try {
        for (size_t i = 0u; i < out_missing_indices.size(); ++i) {
            bufs.push_back(slab_pool_.acquire_slot());
        }
    } catch (...) {
        for (const auto& b : bufs) slab_pool_.release_slot(b);
        throw;
    }
    return bufs;
}

void UnifiedRadixPrefixCache::release_uncommitted_blocks(const std::vector<PrefixDevVaSlot>& bufs) {
    for (const auto& b : bufs) {
        slab_pool_.release_slot(b);
    }
}

void UnifiedRadixPrefixCache::commit_checkpoint(const UnifiedPrefixKeys& keys,
                                                const std::vector<uint32_t>& new_blk_indices,
                                                std::vector<PrefixDevVaSlot>&& new_blks,
                                                std::vector<uint8_t>&& boundary_payload) {
    if (new_blk_indices.size() != new_blks.size()) {
        release_uncommitted_blocks(new_blks);
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    const HashKey fk = to_key(keys.full_key);
    const HashKey ak = to_key(keys.anchor_key);
    const uint64_t blk_bytes = layout_.block_bytes;
    std::vector<HashKey> pin_blks;
    pin_blks.reserve(keys.block_keys.size());
    for (const auto& bk : keys.block_keys) pin_blks.push_back(to_key(bk));

    std::vector<HashKey> newly_inserted_blks;
    newly_inserted_blks.reserve(new_blk_indices.size());
    for (size_t i = 0u; i < new_blk_indices.size(); ++i) {
        const uint32_t bi = new_blk_indices[i];
        const PrefixDevVaSlot& sb = new_blks[i];
        if (bi >= keys.block_keys.size()) {
            slab_pool_.release_slot(sb);
            continue;
        }
        const HashKey bk = pin_blks[bi];
        if (blocks_.find(bk) != blocks_.end()) {
            slab_pool_.release_slot(sb);
            blocks_[bk].last_use = ++lru_clock_;
            continue;
        }
        if (!cfg_.disk_dir.empty() && cfg_.write_shared_blocks_to_disk) {
            (void)write_block_to_disk_locked(bk, bi == 0u, sb.host_ptr, size_t(blk_bytes));
        }
        BlockEntry be;
        be.slot = sb;
        be.bytes = blk_bytes;
        be.last_use = ++lru_clock_;
        used_bytes_ += be.bytes;
        blocks_.emplace(bk, std::move(be));
        newly_inserted_blks.push_back(bk);
    }

    if (!cfg_.disk_dir.empty()) {
        if (cfg_.write_shared_blocks_to_disk) {
            for (size_t bi = 0u; bi < pin_blks.size(); ++bi) {
                const auto bit = blocks_.find(pin_blks[bi]);
                if (bit != blocks_.end()) {
                    (void)write_block_to_disk_locked(pin_blks[bi], bi == 0u,
                                                     bit->second.slot.host_ptr, size_t(bit->second.bytes));
                }
            }
        }
        (void)write_ckpt_to_disk_locked(fk, keys, boundary_payload);
        enforce_disk_budget_locked(ckpt_path(fk), pin_blks);
    }

    auto existing = ckpts_.find(fk);
    if (existing != ckpts_.end()) {
        existing->second.last_use = ++lru_clock_;
        for (const HashKey& bk : existing->second.block_keys) {
            auto bit = blocks_.find(bk);
            if (bit != blocks_.end()) {
                bit->second.last_use = lru_clock_;
                for (const HashKey& nbk : newly_inserted_blks) {
                    if (nbk == bk) {
                        ++bit->second.ref_count;
                        break;
                    }
                }
            }
        }
    } else {
        CkptEntry ce;
        ce.prefix_len = keys.prefix_len;
        ce.anchor_key = ak;
        ce.block_keys = pin_blks;
        ce.bytes = uint64_t(boundary_payload.size());
        ce.payload = std::move(boundary_payload);
        ce.last_use = ++lru_clock_;
        for (const HashKey& bk : ce.block_keys) {
            auto bit = blocks_.find(bk);
            if (bit != blocks_.end()) {
                ++bit->second.ref_count;
                bit->second.last_use = ce.last_use;
            }
        }
        used_bytes_ += ce.bytes;
        ckpts_.emplace(fk, std::move(ce));
        register_anchor_locked(ak, keys.prefix_len, fk);
    }

    evict_ram_locked(pin_blks, &fk);
    update_gauges_locked();
}

void UnifiedRadixPrefixCache::insert_checkpoint(const UnifiedPrefixKeys& keys,
                                                const std::vector<uint32_t>& new_blk_indices,
                                                std::vector<std::vector<uint8_t>>&& new_blk_data,
                                                std::vector<uint8_t>&& boundary_payload) {
    if (new_blk_indices.size() != new_blk_data.size()) return;
    const size_t blk_bytes = size_t(layout_.block_bytes);
    std::vector<PrefixDevVaSlot> bufs;
    bufs.reserve(new_blk_data.size());
    try {
        for (size_t i = 0u; i < new_blk_data.size(); ++i) {
            PrefixDevVaSlot sb = slab_pool_.acquire_slot();
            const size_t cp = std::min(blk_bytes, new_blk_data[i].size());
            if (cp > 0u) std::memcpy(sb.host_ptr, new_blk_data[i].data(), cp);
            bufs.push_back(sb);
        }
    } catch (...) {
        for (const auto& b : bufs) slab_pool_.release_slot(b);
        throw;
    }
    commit_checkpoint(keys, new_blk_indices, std::move(bufs), std::move(boundary_payload));
}

void UnifiedRadixPrefixCache::record_hit(uint32_t cached_tokens) noexcept {
    hits_.fetch_add(1u, std::memory_order_relaxed);
    cached_tokens_total_.fetch_add(uint64_t(cached_tokens), std::memory_order_relaxed);
}

void UnifiedRadixPrefixCache::record_miss() noexcept {
    misses_.fetch_add(1u, std::memory_order_relaxed);
}

UnifiedPrefixCacheStats UnifiedRadixPrefixCache::stats() const noexcept {
    UnifiedPrefixCacheStats s;
    s.budget_bytes = cfg_.ram_budget_bytes;
    s.used_bytes = used_bytes_atomic_.load(std::memory_order_relaxed);
    s.num_blocks = num_blocks_atomic_.load(std::memory_order_relaxed);
    s.num_ckpts = num_ckpts_atomic_.load(std::memory_order_relaxed);
    s.hits = hits_.load(std::memory_order_relaxed);
    s.misses = misses_.load(std::memory_order_relaxed);
    s.cached_tokens_total = cached_tokens_total_.load(std::memory_order_relaxed);
    s.disk_hits = disk_hits_.load(std::memory_order_relaxed);
    s.disk_writes = disk_writes_.load(std::memory_order_relaxed);
    s.disk_corrupt_rejects = disk_corrupt_rejects_.load(std::memory_order_relaxed);
    return s;
}

}  // namespace g2m
