#include "g2m/fast_ar.hpp"
#include "g2m/direct_mme.hpp"
#include "g2m/shm_coord.hpp"

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <fcntl.h>
#include <new>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace g2m {

static_assert(alignof(FastArShmArena) <= 4096, "FastArShmArena alignment must not exceed page size");
static_assert(std::is_trivially_destructible_v<FastArShmArena>,
              "FastArShmArena must be trivially destructible for mmap");
static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free,
              "FastArShmArena requires lock-free atomics across processes");
namespace {

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#endif
}

inline float bf16_to_f32(uint16_t u) noexcept {
    const uint32_t w = uint32_t(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &w, 4);
    return f;
}

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

void sum4_bf16_scalar(const uint16_t* p0, const uint16_t* p1,
                      const uint16_t* p2, const uint16_t* p3,
                      uint16_t* dst, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        const float s = (bf16_to_f32(p0[i]) + bf16_to_f32(p1[i])) +
                        (bf16_to_f32(p2[i]) + bf16_to_f32(p3[i]));
        dst[i] = f32_to_bf16_rne(s);
    }
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx512f,avx512bw,avx512vl")))
void sum4_bf16_avx512(const uint16_t* p0, const uint16_t* p1,
                      const uint16_t* p2, const uint16_t* p3,
                      uint16_t* dst, size_t n) noexcept {
    size_t i = 0;
    const __m512i k7fff = _mm512_set1_epi32(0x7fff);
    const __m512i k1 = _mm512_set1_epi32(1);
    for (; i + 16 <= n; i += 16) {
        const __m512i a0 = _mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + i))), 16);
        const __m512i a1 = _mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p1 + i))), 16);
        const __m512i a2 = _mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p2 + i))), 16);
        const __m512i a3 = _mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p3 + i))), 16);
        const __m512 s01 = _mm512_add_ps(_mm512_castsi512_ps(a0), _mm512_castsi512_ps(a1));
        const __m512 s23 = _mm512_add_ps(_mm512_castsi512_ps(a2), _mm512_castsi512_ps(a3));
        const __m512i u = _mm512_castps_si512(_mm512_add_ps(s01, s23));
        const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), k1);
        const __m512i rnd = _mm512_add_epi32(u, _mm512_add_epi32(k7fff, lsb));
        const __m256i out = _mm512_cvtepi32_epi16(_mm512_srli_epi32(rnd, 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), out);
    }
    if (i < n) sum4_bf16_scalar(p0 + i, p1 + i, p2 + i, p3 + i, dst + i, n - i);
}

__attribute__((target("avx2")))
void sum4_bf16_avx2(const uint16_t* p0, const uint16_t* p1,
                    const uint16_t* p2, const uint16_t* p3,
                    uint16_t* dst, size_t n) noexcept {
    size_t i = 0;
    const __m256i k7fff = _mm256_set1_epi32(0x7fff);
    const __m256i k1 = _mm256_set1_epi32(1);
    const __m256i kz = _mm256_setzero_si256();
    for (; i + 8 <= n; i += 8) {
        const __m256i a0 = _mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p0 + i))), 16);
        const __m256i a1 = _mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p1 + i))), 16);
        const __m256i a2 = _mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p2 + i))), 16);
        const __m256i a3 = _mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p3 + i))), 16);
        const __m256 s01 = _mm256_add_ps(_mm256_castsi256_ps(a0), _mm256_castsi256_ps(a1));
        const __m256 s23 = _mm256_add_ps(_mm256_castsi256_ps(a2), _mm256_castsi256_ps(a3));
        const __m256i u = _mm256_castps_si256(_mm256_add_ps(s01, s23));
        const __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), k1);
        const __m256i rnd = _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(k7fff, lsb)), 16);
        const __m256i pk = _mm256_permute4x64_epi64(_mm256_packus_epi32(rnd, kz), 0xD8);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_castsi256_si128(pk));
    }
    if (i < n) sum4_bf16_scalar(p0 + i, p1 + i, p2 + i, p3 + i, dst + i, n - i);
}
#endif

using Sum4Fn = void (*)(const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*, uint16_t*, size_t) noexcept;

Sum4Fn select_sum4_fn() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512vl")) {
        return &sum4_bf16_avx512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return &sum4_bf16_avx2;
    }
#endif
    return &sum4_bf16_scalar;
}

}  // namespace

FastArChannel::FastArChannel(DirectRuntime& rt, ShmCoord& coord, int rank, int world_size,
                             const std::string& shm_name)
    : rt_(rt), rank_(rank), world_size_(world_size), shm_name_(shm_name) {
    if (world_size <= 1 || world_size > FastArShmArena::kMaxRanks) return;

    const size_t aligned_bytes = (sizeof(FastArShmArena) + 4095u) & ~size_t(4095u);
    shm_bytes_ = aligned_bytes;

    struct CtorCleanupGuard {
        FastArChannel* self;
        bool armed = true;
        bool unlink_owner = false;
        ~CtorCleanupGuard() noexcept {
            if (!armed) return;
            self->cleanup();
            if (unlink_owner) {
                shm_unlink(self->shm_name_.c_str());
            }
        }
    } guard{this, true, false};

    int fd = -1;
    if (rank_ == 0) {
        shm_unlink(shm_name_.c_str());
        fd = shm_open(shm_name_.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd >= 0) {
            guard.unlink_owner = true;
            if (ftruncate(fd, off_t(shm_bytes_)) != 0) {
                close(fd);
                shm_unlink(shm_name_.c_str());
                guard.unlink_owner = false;
                fd = -1;
            } else {
                void* p = mmap(nullptr, shm_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                close(fd);
                if (p == MAP_FAILED) {
                    shm_unlink(shm_name_.c_str());
                    guard.unlink_owner = false;
                } else {
                    // Begin FastArShmArena and std::atomic member lifetimes via placement-new (no memset over atomics).
                    arena_ = new (p) FastArShmArena{};
                    arena_->world_size = uint32_t(world_size_);
                    arena_->joined_cnt.store(1u, std::memory_order_relaxed);
                    arena_->all_ok.store(0u, std::memory_order_relaxed);
                    arena_->magic.store(FastArShmArena::kMagic, std::memory_order_release);
                }
            }
        }
    }

    coord.barrier();

    if (rank_ != 0) {
        fd = shm_open(shm_name_.c_str(), O_RDWR, 0600);
        if (fd >= 0) {
            struct stat st{};
            if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 &&
                uint64_t(st.st_size) >= shm_bytes_) {
                void* p = mmap(nullptr, shm_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                close(fd);
                if (p != MAP_FAILED) {
                    auto* cand = static_cast<FastArShmArena*>(p);
                    if (cand->magic.load(std::memory_order_acquire) == FastArShmArena::kMagic &&
                        cand->world_size == uint32_t(world_size_)) {
                        arena_ = cand;
                        arena_->joined_cnt.fetch_add(1u, std::memory_order_acq_rel);
                    } else {
                        munmap(p, shm_bytes_);
                    }
                }
            } else {
                close(fd);
            }
        }
    }

    if (arena_) {
        base_dev_va_ = rt_.map_host_pcie(arena_, shm_bytes_);
        arena_->map_ok[rank_].v.store(base_dev_va_ != 0ull ? 1u : 0u, std::memory_order_release);
    }

    coord.barrier();

    if (rank_ == 0 && arena_) {
        bool ok = (arena_->joined_cnt.load(std::memory_order_acquire) == uint32_t(world_size_));
        for (int r = 0; r < world_size_; ++r) {
            if (arena_->map_ok[r].v.load(std::memory_order_acquire) == 0u) ok = false;
        }
        arena_->all_ok.store(ok ? 1u : 0u, std::memory_order_release);
    }
    if (rank_ == 0 && guard.unlink_owner) {
        shm_unlink(shm_name_.c_str());
        guard.unlink_owner = false;
    }

    coord.barrier();

    if (!arena_ || arena_->all_ok.load(std::memory_order_acquire) == 0u || base_dev_va_ == 0ull) {
        cleanup();
        guard.armed = false;
        return;
    }

    const uintptr_t base_host = reinterpret_cast<uintptr_t>(arena_);
    const uintptr_t send_host = reinterpret_cast<uintptr_t>(arena_->send_buf[rank_]);
    const uintptr_t recv_host = reinterpret_cast<uintptr_t>(arena_->recv_buf);
    send_dev_va_ = base_dev_va_ + uint64_t(send_host - base_host);
    recv_dev_va_ = base_dev_va_ + uint64_t(recv_host - base_host);
    enabled_ = true;
    guard.armed = false;
}

FastArChannel::~FastArChannel() { cleanup(); }

void FastArChannel::cleanup() noexcept {
    if (base_dev_va_ != 0ull) {
        rt_.unmap_host_pcie(base_dev_va_);
        base_dev_va_ = 0ull;
    }
    if (arena_) {
        munmap(arena_, shm_bytes_);
        arena_ = nullptr;
    }
    send_dev_va_ = 0ull;
    recv_dev_va_ = 0ull;
    enabled_ = false;
}

void FastArChannel::all_reduce_bf16(size_t elems) {
    if (!enabled_ || elems > FastArShmArena::kMaxElems) {
        throw std::runtime_error("fast_ar: channel disabled or elems exceeds kMaxElems");
    }
    if (elems == 0) return;

    static const Sum4Fn s_sum4 = select_sum4_fn();
    const uint64_t s = seq_++;
    arena_->ready_seq[rank_].v.store(s, std::memory_order_release);
    for (int r = 0; r < world_size_; ++r) {
        while (arena_->ready_seq[r].v.load(std::memory_order_acquire) < s) {
            cpu_relax();
        }
    }

    const size_t chunk = (elems / size_t(world_size_)) & ~size_t(15);
    const size_t beg = size_t(rank_) * chunk;
    const size_t cnt = (rank_ + 1 == world_size_) ? (elems - beg) : chunk;
    if (cnt > 0) {
        if (world_size_ == 4) {
            s_sum4(arena_->send_buf[0] + beg, arena_->send_buf[1] + beg,
                   arena_->send_buf[2] + beg, arena_->send_buf[3] + beg,
                   arena_->recv_buf + beg, cnt);
        } else {
            for (size_t i = beg; i < beg + cnt; ++i) {
                float acc = 0.0f;
                for (int r = 0; r < world_size_; ++r) acc += bf16_to_f32(arena_->send_buf[r][i]);
                arena_->recv_buf[i] = f32_to_bf16_rne(acc);
            }
        }
    }

    arena_->done_seq[rank_].v.store(s, std::memory_order_release);
    for (int r = 0; r < world_size_; ++r) {
        while (arena_->done_seq[r].v.load(std::memory_order_acquire) < s) {
            cpu_relax();
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

}  // namespace g2m
