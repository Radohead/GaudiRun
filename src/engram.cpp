#include "g2m/engram.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define G2M_ENGRAM_X86_SIMD 1
#endif

namespace g2m {

namespace {

struct LocalFdGuard {
    int fd = -1;
    explicit LocalFdGuard(int f = -1) noexcept : fd(f) {}
    LocalFdGuard(const LocalFdGuard&) = delete;
    LocalFdGuard& operator=(const LocalFdGuard&) = delete;
    ~LocalFdGuard() noexcept {
        if (fd >= 0) ::close(fd);
    }
    int release() noexcept {
        const int out = fd;
        fd = -1;
        return out;
    }
};

struct LocalMmapGuard {
    void* ptr = MAP_FAILED;
    size_t len = 0;
    LocalMmapGuard(void* p = MAP_FAILED, size_t l = 0) noexcept : ptr(p), len(l) {}
    LocalMmapGuard(const LocalMmapGuard&) = delete;
    LocalMmapGuard& operator=(const LocalMmapGuard&) = delete;
    ~LocalMmapGuard() noexcept {
        if (ptr != MAP_FAILED && ptr != nullptr && len > 0) ::munmap(ptr, len);
    }
    void* release() noexcept {
        void* out = ptr;
        ptr = MAP_FAILED;
        len = 0;
        return out;
    }
};

void read_exact_stream(std::ifstream& f, void* dst, size_t n) {
    if (!f.read(static_cast<char*>(dst), static_cast<std::streamsize>(n)))
        throw std::runtime_error("engram: unexpected EOF reading metadata");
}

void pread_exact(int fd, void* dst, size_t n, off_t off) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = ::pread(fd, p + got, n - got, off + off_t(got));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            throw std::runtime_error("engram: pread failed");
        }
        got += size_t(r);
    }
}

inline uint64_t splitmix64_e(uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct UniqueReq {
    uint32_t rid = 0;
    uint32_t first_pos = 0;  // index in [0, seqlen*24)
    uint32_t count = 1;
};

// Deduplicate `total = seqlen * 24` row IDs, zeroing DEAD (< 0) destinations immediately.
// Uses stack open-addressed table for total <= 64 (0 heap alloc on C1 decode!).
void deduplicate_batch(const int64_t* hashes, int total, uint64_t max_rows, uint16_t* dst_bf16,
                       std::vector<UniqueReq>& uniques, std::vector<int32_t>& dup_head,
                       std::vector<int32_t>& dup_next, uint64_t& saved_rows) {
    uniques.clear();
    uniques.reserve(size_t(total));
    dup_head.assign(size_t(total), -1);
    dup_next.assign(size_t(total), -1);
    saved_rows = 0;

    if (total <= 64) {
        uint32_t keys[128];
        int32_t vals[128];
        std::memset(vals, 0xff, sizeof(vals));  // -1 = empty
        for (int pos = 0; pos < total; ++pos) {
            const int64_t raw = hashes[pos];
            if (raw < 0) {
                std::memset(dst_bf16 + size_t(pos) * 256, 0, 256 * sizeof(uint16_t));
                continue;
            }
            const uint64_t rid64 = uint64_t(raw);
            if (rid64 >= max_rows) throw std::out_of_range("engram: hash row out of range");
            const uint32_t rid = uint32_t(rid64);
            size_t slot = size_t(splitmix64_e(rid) & 127u);
            while (vals[slot] >= 0 && keys[slot] != rid) slot = (slot + 1u) & 127u;
            if (vals[slot] >= 0) {
                const int32_t u_idx = vals[slot];
                uniques[size_t(u_idx)].count += 1;
                dup_next[size_t(pos)] = dup_head[size_t(u_idx)];
                dup_head[size_t(u_idx)] = pos;
                ++saved_rows;
            } else {
                const int32_t u_idx = int32_t(uniques.size());
                keys[slot] = rid;
                vals[slot] = u_idx;
                uniques.push_back(UniqueReq{rid, uint32_t(pos), 1u});
            }
        }
        return;
    }

    size_t cap = 256;
    while (cap < size_t(total) * 2u) cap <<= 1;
    const size_t mask = cap - 1;
    std::vector<uint32_t> keys(cap, 0);
    std::vector<int32_t> vals(cap, -1);

    for (int pos = 0; pos < total; ++pos) {
        const int64_t raw = hashes[pos];
        if (raw < 0) {
            std::memset(dst_bf16 + size_t(pos) * 256, 0, 256 * sizeof(uint16_t));
            continue;
        }
        const uint64_t rid64 = uint64_t(raw);
        if (rid64 >= max_rows) throw std::out_of_range("engram: hash row out of range");
        const uint32_t rid = uint32_t(rid64);
        size_t slot = size_t(splitmix64_e(rid) & mask);
        while (vals[slot] >= 0 && keys[slot] != rid) slot = (slot + 1u) & mask;
        if (vals[slot] >= 0) {
            const int32_t u_idx = vals[slot];
            uniques[size_t(u_idx)].count += 1;
            dup_next[size_t(pos)] = dup_head[size_t(u_idx)];
            dup_head[size_t(u_idx)] = pos;
            ++saved_rows;
        } else {
            const int32_t u_idx = int32_t(uniques.size());
            keys[slot] = rid;
            vals[slot] = u_idx;
            uniques.push_back(UniqueReq{rid, uint32_t(pos), 1u});
        }
    }
}

#if defined(G2M_ENGRAM_X86_SIMD)
__attribute__((target("avx512f,avx512bw,avx512vl")))
void dequant_row_avx512_impl(const uint8_t* w256, const uint8_t* s8,
                             const float* e4m3_lut, const float* e8m0_lut,
                             uint16_t* dst256) noexcept {
    // LUT entries contain zero NaN/Inf (E4M3FN NaN mapped to 0.0f, E8M0 0/255 mapped to 0.0f).
    // Exact RNE matching g2m::to_bf16: u += 0x7fffu + ((u >> 16) & 1u); return u >> 16;
    const __m512i v_bias = _mm512_set1_epi32(0x7fff);
    const __m512i v_one = _mm512_set1_epi32(1);
    for (int blk = 0; blk < 8; ++blk) {
        const __m512 v_sc = _mm512_set1_ps(e8m0_lut[s8[blk]]);
        const uint8_t* wb = w256 + blk * 32;
        uint16_t* db = dst256 + blk * 32;

        // First 16 elements
        const __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb));
        const __m512i i0 = _mm512_cvtepu8_epi32(b0);
        const __m512 f0 = _mm512_mul_ps(_mm512_i32gather_ps(i0, e4m3_lut, 4), v_sc);
        __m512i u0 = _mm512_castps_si512(f0);
        const __m512i r0 = _mm512_and_si512(_mm512_srli_epi32(u0, 16), v_one);
        u0 = _mm512_srli_epi32(_mm512_add_epi32(u0, _mm512_add_epi32(v_bias, r0)), 16);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(db), _mm512_cvtepi32_epi16(u0));

        // Second 16 elements
        const __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb + 16));
        const __m512i i1 = _mm512_cvtepu8_epi32(b1);
        const __m512 f1 = _mm512_mul_ps(_mm512_i32gather_ps(i1, e4m3_lut, 4), v_sc);
        __m512i u1 = _mm512_castps_si512(f1);
        const __m512i r1 = _mm512_and_si512(_mm512_srli_epi32(u1, 16), v_one);
        u1 = _mm512_srli_epi32(_mm512_add_epi32(u1, _mm512_add_epi32(v_bias, r1)), 16);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(db + 16), _mm512_cvtepi32_epi16(u1));
    }
}
#endif

}  // namespace

bool EngramTable::cpu_supports_avx512_dequant() noexcept {
#if defined(G2M_ENGRAM_X86_SIMD)
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl");
#else
    return false;
#endif
}

void EngramTable::dequant_row_scalar(const uint8_t* w256, const uint8_t* s8, uint16_t* dst256) const noexcept {
    for (int blk = 0; blk < 8; ++blk) {
        const float sc = e8m0_lut_[s8[blk]];
        const uint8_t* wblk = w256 + blk * 32;
        uint16_t* dblk = dst256 + blk * 32;
        for (int k = 0; k < 32; ++k) {
            dblk[k] = to_bf16(e4m3_lut_[wblk[k]] * sc);
        }
    }
}

void EngramTable::dequant_row_avx512(const uint8_t* w256, const uint8_t* s8, uint16_t* dst256) const noexcept {
#if defined(G2M_ENGRAM_X86_SIMD)
    if (use_avx512_) {
        dequant_row_avx512_impl(w256, s8, e4m3_lut_, e8m0_lut_, dst256);
        return;
    }
#endif
    dequant_row_scalar(w256, s8, dst256);
}

void EngramTable::dequant_row_best(const uint8_t* w256, const uint8_t* s8, uint16_t* dst256) const noexcept {
#if defined(G2M_ENGRAM_X86_SIMD)
    if (use_avx512_) {
        dequant_row_avx512_impl(w256, s8, e4m3_lut_, e8m0_lut_, dst256);
        return;
    }
#endif
    dequant_row_scalar(w256, s8, dst256);
}

EngramTierPlan plan_engram_tiers(uint64_t budget_bytes, uint64_t l1_bytes, uint64_t l14_bytes,
                                 bool allow_promote) noexcept {
    EngramTierPlan plan{};
    plan.shard_bytes[0] = l1_bytes;
    plan.shard_bytes[1] = l14_bytes;
    if (allow_promote && l1_bytes > 0 && l14_bytes > 0) {
        if (budget_bytes >= l1_bytes + l14_bytes) {
            plan.promote[0] = true;
            plan.promote[1] = true;
            return plan;
        }
        const uint64_t min_l14 = std::min<uint64_t>(4ull << 30, std::max<uint64_t>(1ull << 20, l14_bytes / 4ull));
        if (budget_bytes >= l1_bytes + min_l14) {
            plan.promote[0] = true;
            plan.promote[1] = false;
            plan.cache_budget[0] = 0;
            plan.cache_budget[1] = budget_bytes - l1_bytes;
            return plan;
        }
    }
    const uint64_t per = std::max<uint64_t>(budget_bytes / 2ull, 1ull << 20);
    plan.cache_budget[0] = per;
    plan.cache_budget[1] = per;
    return plan;
}

EngramTable::EngramTable(const std::string& meta_bin_path, const std::string& ckpt_dir)
    : EngramTable(meta_bin_path, ckpt_dir, EngramConfig{}) {}

EngramTable::EngramTable(const std::string& meta_bin_path, const std::string& ckpt_dir, const EngramConfig& cfg)
    : cfg_(cfg) {
    struct ShardCleanupGuard {
        MmapShard* shards;
        bool active = true;
        ~ShardCleanupGuard() noexcept {
            if (!active || !shards) return;
            for (int i = 0; i < 2; ++i) {
                auto& sh = shards[i];
                if (sh.map && sh.map != MAP_FAILED && sh.size > 0) {
                    ::munmap(sh.map, sh.size);
                    sh.map = nullptr;
                }
                if (sh.direct_fd >= 0 && (i == 0 || sh.direct_fd != shards[0].direct_fd)) {
                    ::close(sh.direct_fd);
                }
                if (sh.fd >= 0 && (i == 0 || sh.fd != shards[0].fd)) {
                    ::close(sh.fd);
                }
            }
            shards[0].direct_fd = -1;
            shards[1].direct_fd = -1;
            shards[0].fd = -1;
            shards[1].fd = -1;
        }
    } shard_guard{shards_, true};
    use_avx512_ = cpu_supports_avx512_dequant();

    // 1. Precompute exact OCP E4M3FN and E8M0 lookup tables
    for (int code = 0; code < 256; ++code) {
        const float s = (code & 0x80) ? -1.0f : 1.0f;
        const int e = (code >> 3) & 0x0f;
        const int m = code & 0x07;
        if (e == 15 && m == 7) {
            e4m3_lut_[code] = 0.0f;
        } else if (e == 0) {
            e4m3_lut_[code] = s * (float(m) / 8.0f) * std::ldexp(1.0f, -6);
        } else {
            e4m3_lut_[code] = s * (1.0f + float(m) / 8.0f) * std::ldexp(1.0f, e - 7);
        }
        uint32_t bits = uint32_t(code) << 23;
        float sv = 0.0f;
        std::memcpy(&sv, &bits, 4);
        e8m0_lut_[code] = (code == 0 || code == 255) ? 0.0f : sv;
    }

    // 2. Load engram_meta.bin (G2EM0001)
    std::ifstream f(meta_bin_path, std::ios::binary);
    if (!f) throw std::runtime_error("engram: cannot open " + meta_bin_path);
    char magic[8];
    read_exact_stream(f, magic, 8);
    if (std::memcmp(magic, "G2EM0001", 8) != 0)
        throw std::runtime_error("engram: bad magic in " + meta_bin_path);

    uint32_t hdr[6];
    read_exact_stream(f, hdr, sizeof(hdr));
    meta_.vocab_size = hdr[0];
    meta_.compressed_vocab_size = hdr[1];
    meta_.pad_id = hdr[2];
    meta_.n_layers = hdr[3];
    meta_.max_ngram_size = hdr[4];
    meta_.n_heads = hdr[5];
    if (meta_.n_layers != 2 || meta_.max_ngram_size != 4 || meta_.n_heads != 8)
        throw std::runtime_error("engram: unexpected layout dimensions");

    read_exact_stream(f, meta_.layer_ids, sizeof(meta_.layer_ids));
    read_exact_stream(f, meta_.num_embeddings, sizeof(meta_.num_embeddings));
    meta_.token_map.resize(meta_.vocab_size);
    read_exact_stream(f, meta_.token_map.data(), meta_.token_map.size() * sizeof(int32_t));
    read_exact_stream(f, meta_.primes, sizeof(meta_.primes));
    read_exact_stream(f, meta_.offsets, sizeof(meta_.offsets));
    read_exact_stream(f, meta_.multipliers, sizeof(meta_.multipliers));

    // 3. Open compact G2EP0001 pack if configured, else raw safetensors shards
    if (!cfg_.pack_path.empty()) {
        open_packed(cfg_.pack_path);
    } else {
        std::ifstream idx_f(ckpt_dir + "/model.safetensors.index.json");
        if (!idx_f) throw std::runtime_error("engram: cannot open model.safetensors.index.json in " + ckpt_dir);
        nlohmann::json idx_j;
        idx_f >> idx_j;
        const auto& wm = idx_j.at("weight_map");
        for (int i = 0; i < 2; ++i) {
            const int lid = int(meta_.layer_ids[i]);
            const std::string key = "layers." + std::to_string(lid) + ".engram.embed.weight";
            const std::string shard = wm.at(key).get<std::string>();
            open_shard(i, ckpt_dir + "/" + shard, lid);
        }
    }

    use_madvise_ = false;
    use_pread_ = true;

    // 4. Configure Scenario A (32 MiB/shard BF16 fast path) vs Scenario B (TinyLFU + io_uring + P0-3 promotion)
    if (cfg_.cache_gb > 0.0) {
        const uint64_t total_bytes = uint64_t(cfg_.cache_gb * double(1ull << 30));
        const EngramTierPlan plan = plan_engram_tiers(total_bytes, shards_[0].promote_bytes, shards_[1].promote_bytes,
                                                      cfg_.whole_table_promote);
        cache_shared_ = false;
        for (int i = 0; i < 2; ++i) {
            if (plan.promote[i]) {
                shard_resident_[i] = true;
                promoted_bytes_ += shards_[i].promote_bytes;
                active_caches_[i] = nullptr;
                if (shards_[i].is_packed && shards_[i].map == nullptr) {
                    void* m = ::mmap(nullptr, shards_[i].size, PROT_READ, MAP_SHARED,
                                     shards_[i].fd, off_t(shards_[i].w_off));
                    if (m == MAP_FAILED) {
                        throw std::runtime_error("engram: mmap failed for promoted shard " +
                                                 std::to_string(i) + ": " + std::strerror(errno));
                    }
                    shards_[i].map = m;
                    (void)::madvise(m, shards_[i].size, MADV_RANDOM);
                }
            } else {
                shard_resident_[i] = false;
                if (cfg_.shared_caches[i] != nullptr && cfg_.shared_caches[i]->ready()) {
                    active_caches_[i] = cfg_.shared_caches[i];
                    cache_shared_ = cache_shared_ || active_caches_[i]->process_shared();
                } else {
                    owned_caches_[i] = std::make_unique<TinyLfuRowCache>();
                    if (!owned_caches_[i]->init(plan.cache_budget[i], kG2epRowBytes, false, cfg_.fill_empty_slots)) {
                        throw std::runtime_error("engram: failed to allocate TinyLfuRowCache budget=" +
                                                 std::to_string(plan.cache_budget[i]));
                    }
                    active_caches_[i] = owned_caches_[i].get();
                }
            }
        }

        // Open direct_fd ONLY for non-resident shards.
        if (!shard_resident_[0] || !shard_resident_[1]) {
            DirectIoMode dmode = DirectIoMode::kAuto;
            (void)parse_direct_io_mode(cfg_.direct_io, dmode);
            if (packed_mode_) {
                std::string note;
                uint32_t d_align = 1;
                bool is_direct = false;
                const int dfd = UringBatchReader::open_read_fd(cfg_.pack_path, dmode, /*prefer_direct_auto=*/true,
                                                               d_align, is_direct, &note);
                if (!note.empty()) std::fprintf(stderr, "[engram] %s\n", note.c_str());
                for (int i = 0; i < 2; ++i) {
                    if (!shard_resident_[i]) {
                        shards_[i].direct_fd = dfd;
                        shards_[i].direct_align = d_align;
                        shards_[i].is_direct = is_direct;
                    }
                }
            } else {
                for (int i = 0; i < 2; ++i) {
                    if (shard_resident_[i]) continue;
                    std::string note;
                    shards_[i].direct_fd = UringBatchReader::open_read_fd(shards_[i].path, dmode,
                                                                          /*prefer_direct_auto=*/true,
                                                                          shards_[i].direct_align,
                                                                          shards_[i].is_direct, &note);
                    if (!note.empty()) std::fprintf(stderr, "[engram] %s\n", note.c_str());
                }
            }
        }

        using_tinylfu_ = (active_caches_[0] != nullptr || active_caches_[1] != nullptr);
        if (using_tinylfu_) {
            BatchIoEngine eng = BatchIoEngine::kAuto;
            (void)parse_batch_io_engine(cfg_.io_engine, eng);
            uint32_t max_align = 1;
            bool all_direct = true;
            for (int i = 0; i < 2; ++i) {
                if (shard_resident_[i]) continue;
                max_align = std::max(max_align, shards_[i].direct_align);
                all_direct = all_direct && shards_[i].is_direct && (shards_[i].direct_fd >= 0);
            }
            using_direct_io_ = all_direct;
            const int ws = std::max(1, cfg_.io_world_size);
            if (cfg_.io_qd <= 0) {
                effective_io_threads_ = (ws >= 4) ? 2 : 4;
                effective_io_qd_ = std::clamp(256 / (ws * effective_io_threads_), 4, 256);
            } else {
                effective_io_threads_ = 4;
                effective_io_qd_ = std::clamp(cfg_.io_qd, 1, 256);
            }
            io_reader_.init(eng, uint32_t(effective_io_qd_), effective_io_threads_,
                            max_align >= 512 ? max_align : 512);
            int reg_fds[2] = {-1, -1};
            size_t n_reg = 0;
            for (int i = 0; i < 2; ++i) {
                if (shard_resident_[i]) continue;
                const int fd_use = (shards_[i].direct_fd >= 0) ? shards_[i].direct_fd : shards_[i].fd;
                if (fd_use >= 0) reg_fds[n_reg++] = fd_use;
            }
            if (n_reg > 0) io_reader_.register_files(reg_fds, n_reg);

            if (cfg_.async_admit) {
                admit_worker_ = std::thread([this]() {
                    while (true) {
                        PendingAdmitJob job;
                        {
                            std::unique_lock<std::mutex> lk(admit_mu_);
                            admit_cv_.wait(lk, [&]() { return admit_stop_ || !admit_queue_.empty(); });
                            if (admit_queue_.empty()) {
                                if (admit_stop_) return;
                                continue;
                            }
                            job = std::move(admit_queue_.front());
                            admit_queue_.pop_front();
                            admit_in_flight_ = true;
                        }
                        try {
                            if (job.layer_idx >= 0 && job.layer_idx < 2 && active_caches_[job.layer_idx]) {
                                active_caches_[job.layer_idx]->admit_batch(
                                    job.claims.data(), job.claims.size(), job.compact_rows.data(), /*packed_fetched=*/true);
                                async_admit_batches_.fetch_add(1, std::memory_order_relaxed);
                            }
                        } catch (const std::exception& e) {
                            std::fprintf(stderr, "[engram] async admit exception (non-fatal): %s\n", e.what());
                        } catch (...) {
                            std::fprintf(stderr, "[engram] async admit unknown exception (non-fatal)\n");
                        }
                        {
                            std::lock_guard<std::mutex> lk(admit_mu_);
                            admit_in_flight_ = false;
                        }
                        admit_done_cv_.notify_all();
                    }
                });
            }
        } else {
            using_direct_io_ = false;
        }
    } else {
        using_tinylfu_ = false;
        cache_shared_ = false;
        using_direct_io_ = false;
        for (int i = 0; i < 2; ++i) {
            if (cfg_.residency_locked[i]) {
                shard_resident_[i] = true;
                promoted_bytes_ += shards_[i].promote_bytes;
                if (shards_[i].is_packed && shards_[i].map == nullptr) {
                    void* m = ::mmap(nullptr, shards_[i].size, PROT_READ, MAP_SHARED,
                                     shards_[i].fd, off_t(shards_[i].w_off));
                    if (m == MAP_FAILED) {
                        throw std::runtime_error("engram: mmap failed for resident shard " +
                                                 std::to_string(i) + ": " + std::strerror(errno));
                    }
                    shards_[i].map = m;
                }
            } else {
                shard_resident_[i] = false;
                cache_[i].resize(kCacheEntries);
                cache_hint_[i] = std::make_unique<std::atomic<uint64_t>[]>(kCacheEntries);
                for (size_t s = 0; s < kCacheEntries; ++s) {
                    cache_hint_[i][s].store(~uint64_t(0), std::memory_order_relaxed);
                }
                for (size_t l = 0; l < kLockStripes; ++l) {
                    cache_locks_[i][l].clear(std::memory_order_relaxed);
                }
            }
        }
    }

    // 5. Persistent 8-worker pool + 1-thread async dispatcher
    constexpr int kPoolWorkers = 8;
    pool_workers_.reserve(kPoolWorkers);
    for (int w = 0; w < kPoolWorkers; ++w) {
        pool_workers_.emplace_back([this, w]() {
            int my_gen = 0;
            while (true) {
                std::function<void(int, int)> fn;
                {
                    std::unique_lock<std::mutex> lk(pool_mu_);
                    pool_cv_.wait(lk, [&]() { return pool_stop_ || pool_gen_ != my_gen; });
                    if (pool_stop_) return;
                    my_gen = pool_gen_;
                    fn = pool_fn_;
                }
                std::exception_ptr worker_ex;
                try {
                    if (fn) fn(w, kPoolWorkers);
                } catch (...) {
                    worker_ex = std::current_exception();
                }
                {
                    std::lock_guard<std::mutex> lk(pool_mu_);
                    if (worker_ex && !pool_ex_) pool_ex_ = worker_ex;
                    if (--pool_active_ == 0) pool_done_cv_.notify_one();
                }
            }
        });
    }
    // W3.5 S2: Pre-populate read-only PTEs for shards already locked in host RAM by
    // HostTableResidency (zero disk I/O, zero MADV_HUGEPAGE). Prevents ~267 minor page
    // faults per C1 step in freshly forked workers (~1.0s/100 GiB across 8 threads).
    for (int i = 0; i < 2; ++i) {
        if (shard_resident_[i] && cfg_.residency_locked[i] && shards_[i].map != nullptr && shards_[i].size > 0) {
#ifdef MADV_POPULATE_READ
            const size_t total_sz = shards_[i].size;
            constexpr size_t kChunk = 64ull << 20;  // 64 MiB parallel slices
            const size_t n_chunks = (total_sz + kChunk - 1) / kChunk;
            if (n_chunks <= 1) {
                (void)::madvise(shards_[i].map, total_sz, MADV_POPULATE_READ);
            } else {
                auto* base = static_cast<uint8_t*>(shards_[i].map);
                run_parallel(int(pool_workers_.size()), [&](int tid, int nthr) {
                    const size_t c0 = (n_chunks * size_t(tid)) / size_t(nthr);
                    const size_t c1 = (n_chunks * size_t(tid + 1)) / size_t(nthr);
                    for (size_t c = c0; c < c1; ++c) {
                        const size_t off = c * kChunk;
                        const size_t len = std::min(kChunk, total_sz - off);
                        (void)::madvise(base + off, len, MADV_POPULATE_READ);
                    }
                });
            }
#endif
            (void)::madvise(shards_[i].map, shards_[i].size, MADV_RANDOM);
        }
    }
    async_worker_ = std::thread([this]() {
        uint64_t my_gen = 0;
        while (true) {
            const int64_t* hl1 = nullptr;
            uint16_t* dl1 = nullptr;
            const int64_t* hl14 = nullptr;
            uint16_t* dl14 = nullptr;
            int sl = 0;
            {
                std::unique_lock<std::mutex> lk(async_mu_);
                async_cv_.wait(lk, [&]() { return async_stop_ || async_gen_ != my_gen; });
                if (async_stop_) return;
                my_gen = async_gen_;
                hl1 = async_h_l1_;
                dl1 = async_dst_l1_;
                hl14 = async_h_l14_;
                dl14 = async_dst_l14_;
                sl = async_seqlen_;
            }
            std::exception_ptr l1_ex;
            try {
                prefetch_bf16(0, hl1, sl);
                gather_bf16(0, hl1, sl, dl1);
            } catch (...) {
                l1_ex = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(async_mu_);
                async_l1_ex_ = l1_ex;
                if (l1_ex) async_l1_err_gen_ = my_gen;
                async_l1_done_gen_ = my_gen;
            }
            async_done_cv_.notify_all();
            std::exception_ptr l14_ex;
            try {
                prefetch_bf16(1, hl14, sl);
                gather_bf16(1, hl14, sl, dl14);
            } catch (...) {
                l14_ex = std::current_exception();
            }
            {
                std::lock_guard<std::mutex> lk(async_mu_);
                async_l14_ex_ = l14_ex;
                async_l14_done_gen_ = my_gen;
            }
            async_done_cv_.notify_all();
        }
    });
    shard_guard.active = false;
}

void EngramTable::open_shard(int idx, const std::string& path, int layer_id) {
    auto& sh = shards_[idx];
    LocalFdGuard fd_guard(::open(path.c_str(), O_RDONLY));
    if (fd_guard.fd < 0)
        throw std::runtime_error("engram: open failed for " + path + ": " + std::strerror(errno));
    struct stat st{};
    if (::fstat(fd_guard.fd, &st) != 0 || st.st_size < 0)
        throw std::runtime_error("engram: fstat failed for " + path);
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    if (fsz < 8u || fsz > static_cast<uint64_t>(std::numeric_limits<size_t>::max()))
        throw std::runtime_error("engram: truncated safetensors header in " + path);
    LocalMmapGuard map_guard(::mmap(nullptr, static_cast<size_t>(fsz), PROT_READ, MAP_SHARED, fd_guard.fd, 0),
                             static_cast<size_t>(fsz));
    if (map_guard.ptr == MAP_FAILED)
        throw std::runtime_error("engram: mmap failed for " + path + ": " + std::strerror(errno));
    if (!cfg_.residency_locked[idx]) {
        (void)::madvise(map_guard.ptr, static_cast<size_t>(fsz), MADV_RANDOM);
    }

    const auto* base = static_cast<const uint8_t*>(map_guard.ptr);
    uint64_t hlen = 0;
    std::memcpy(&hlen, base, 8);
    constexpr uint64_t kMaxSafetensorsHeaderBytes = 64ull << 20;
    if (hlen > std::min<uint64_t>(fsz - 8u, kMaxSafetensorsHeaderBytes))
        throw std::runtime_error("engram: invalid safetensors header length in " + path);
    const std::string_view hsv(reinterpret_cast<const char*>(base + 8u), static_cast<size_t>(hlen));
    const auto j = nlohmann::json::parse(hsv);
    const uint64_t data_base = 8u + hlen;

    auto checked_data_off = [&](uint64_t rel, const char* what) -> uint64_t {
        if (rel > fsz - data_base) {
            throw std::runtime_error(std::string("engram: safetensors offset out of range (") + what +
                                     ") in " + path);
        }
        return data_base + rel;
    };
    const std::string wkey = "layers." + std::to_string(layer_id) + ".engram.embed.weight";
    const std::string skey = "layers." + std::to_string(layer_id) + ".engram.embed.scale";
    const uint64_t w0 = checked_data_off(j.at(wkey).at("data_offsets").at(0).get<uint64_t>(), "w0");
    const uint64_t w1 = checked_data_off(j.at(wkey).at("data_offsets").at(1).get<uint64_t>(), "w1");
    const uint64_t s0 = checked_data_off(j.at(skey).at("data_offsets").at(0).get<uint64_t>(), "s0");
    const uint64_t s1 = checked_data_off(j.at(skey).at("data_offsets").at(1).get<uint64_t>(), "s1");
    if (w1 < w0 || s1 < s0)
        throw std::runtime_error("engram: inverted safetensors data_offsets in " + path);
    sh.path = path;
    sh.size = static_cast<size_t>(fsz);
    sh.w_off = w0;
    sh.s_off = s0;
    sh.promote_bytes = static_cast<size_t>(std::max(w1, s1) - std::min(w0, s0));
    sh.w_ptr = base + sh.w_off;
    sh.s_ptr = base + sh.s_off;
    sh.is_packed = false;
    sh.fd = fd_guard.release();
    sh.map = map_guard.release();
}

void EngramTable::open_packed(const std::string& pack_path) {
    LocalFdGuard fd_guard(::open(pack_path.c_str(), O_RDONLY));
    if (fd_guard.fd < 0)
        throw std::runtime_error("engram: cannot open pack " + pack_path + ": " + std::strerror(errno));
    G2epHeader hdr{};
    pread_exact(fd_guard.fd, &hdr, sizeof(hdr), 0);
    if (!g2ep_valid_header(hdr))
        throw std::runtime_error("engram: invalid G2EP0001 header in " + pack_path);
    for (int i = 0; i < 2; ++i) {
        if (hdr.layer_ids[i] != meta_.layer_ids[i] || hdr.num_embeddings[i] != meta_.num_embeddings[i])
            throw std::runtime_error("engram: G2EP0001 metadata mismatch with engram_meta.bin in " + pack_path);
    }
    struct stat st{};
    if (::fstat(fd_guard.fd, &st) != 0 || st.st_size < 0)
        throw std::runtime_error("engram: fstat failed for pack " + pack_path);
    const uint64_t fsz = static_cast<uint64_t>(st.st_size);
    for (int i = 0; i < 2; ++i) {
        if (hdr.shard_offset[i] > fsz || hdr.shard_bytes[i] > fsz - hdr.shard_offset[i])
            throw std::runtime_error("engram: truncated G2EP0001 file " + pack_path);
    }
    shards_[0].path = pack_path;
    shards_[1].path = pack_path;
    const int fd = fd_guard.release();
    packed_mode_ = true;
    pack_layout_kind_ = hdr.layout_kind;

    for (int i = 0; i < 2; ++i) {
        auto& sh = shards_[i];
        sh.fd = fd;
        sh.direct_fd = -1;
        sh.direct_align = 1;
        sh.is_direct = false;
        sh.map = nullptr;
        sh.size = static_cast<size_t>(hdr.shard_bytes[i]);
        sh.promote_bytes = static_cast<size_t>(hdr.shard_bytes[i]);
        sh.w_off = hdr.shard_offset[i];
        sh.s_off = hdr.shard_offset[i];
        sh.is_packed = true;
        sh.layout_kind = hdr.layout_kind;
    }
}

EngramTable::~EngramTable() {
    {
        std::lock_guard<std::mutex> lk(async_mu_);
        async_stop_ = true;
    }
    async_cv_.notify_all();
    if (async_worker_.joinable()) async_worker_.join();
    // W3.5 S2: Parallel-zap pre-populated read-only PTEs via MADV_DONTNEED (read-locked
    // mmap_lock, leaves shared page cache & keeper mlock untouched) while pool_workers_
    // are still alive so subsequent ::munmap() finishes in <1 ms instead of ~10s/worker
    // and SIGTERM shutdown always completes well inside grace timeout.
    for (int i = 0; i < 2; ++i) {
        if (shard_resident_[i] && shards_[i].map != nullptr && shards_[i].size > (64ull << 20)) {
            const size_t total_sz = shards_[i].size;
            constexpr size_t kChunk = 64ull << 20;
            const size_t n_chunks = (total_sz + kChunk - 1) / kChunk;
            auto* base = static_cast<uint8_t*>(shards_[i].map);
            run_parallel(int(pool_workers_.size()), [&](int tid, int nthr) {
                const size_t c0 = (n_chunks * size_t(tid)) / size_t(nthr);
                const size_t c1 = (n_chunks * size_t(tid + 1)) / size_t(nthr);
                for (size_t c = c0; c < c1; ++c) {
                    const size_t off = c * kChunk;
                    const size_t len = std::min(kChunk, total_sz - off);
                    (void)::madvise(base + off, len, MADV_DONTNEED);
                }
            });
        }
    }
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_stop_ = true;
    }
    pool_cv_.notify_all();
    for (auto& t : pool_workers_) if (t.joinable()) t.join();
    flush_pending_admits();
    if (admit_worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(admit_mu_);
            admit_stop_ = true;
        }
        admit_cv_.notify_all();
        admit_worker_.join();
    }
    io_reader_.shutdown();
    for (int i = 0; i < 2; ++i) {
        auto& sh = shards_[i];
        if (sh.map) ::munmap(sh.map, sh.size);
        if (sh.direct_fd >= 0 && (i == 0 || sh.direct_fd != shards_[0].direct_fd)) {
            ::close(sh.direct_fd);
        }
        if (sh.fd >= 0 && (i == 0 || sh.fd != shards_[0].fd)) {
            ::close(sh.fd);
        }
    }
}

void EngramTable::run_parallel(int n_tasks, const std::function<void(int, int)>& fn) const {
    if (n_tasks <= 1 || pool_workers_.empty()) {
        fn(0, 1);
        return;
    }
    std::lock_guard<std::mutex> call_lk(pool_call_mu_);
    {
        std::lock_guard<std::mutex> lk(pool_mu_);
        pool_fn_ = fn;
        pool_ex_ = nullptr;
        pool_active_ = int(pool_workers_.size());
        ++pool_gen_;
    }
    pool_cv_.notify_all();
    std::exception_ptr ex;
    {
        std::unique_lock<std::mutex> lk(pool_mu_);
        pool_done_cv_.wait(lk, [&]() { return pool_active_ == 0; });
        ex = pool_ex_;
        pool_ex_ = nullptr;
    }
    if (ex) std::rethrow_exception(ex);
}

void EngramTable::record_gather_us(double us) const noexcept {
    std::lock_guard<std::mutex> lk(lat_mu_);
    lat_ring_[lat_pos_] = us;
    lat_pos_ = (lat_pos_ + 1u) & (lat_ring_.size() - 1u);
    if (lat_count_ < lat_ring_.size()) ++lat_count_;
}

EngramRuntimeStats EngramTable::runtime_stats() const noexcept {
    EngramRuntimeStats st{};
    st.packed_format = packed_mode_;
    st.layout_kind = pack_layout_kind_;
    st.using_tinylfu = using_tinylfu_;
    st.cache_shared = cache_shared_;
    st.using_avx512 = use_avx512_;
    st.shard_resident[0] = shard_resident_[0];
    st.shard_resident[1] = shard_resident_[1];
    st.promoted_bytes = promoted_bytes_;
    st.async_admit_batches = async_admit_batches_.load(std::memory_order_relaxed);
    st.dedup_saved_rows = dedup_saved_rows_.load(std::memory_order_relaxed);
    if (using_tinylfu_) {
        uint32_t max_align = 1;
        for (int i = 0; i < 2; ++i) {
            if (!shard_resident_[i]) {
                max_align = std::max(max_align, shards_[i].direct_align);
            }
            if (!active_caches_[i]) continue;
            st.cache_slots += active_caches_[i]->total_slots();
            st.cache_bytes += active_caches_[i]->total_bytes();
            const auto cs = active_caches_[i]->stats();
            st.cache_hits += cs.hits;
            st.cache_misses += cs.misses;
            st.cache_cold_skips += cs.cold_skips;
            st.cache_admissions += cs.admissions;
            st.cache_evictions += cs.evictions;
            st.cache_rejections += cs.rejections;
            st.sf_coalesced += cs.sf_coalesced;
            st.sf_timeouts += cs.sf_timeouts;
        }
        const auto io = io_reader_.stats();
        st.io_reads = io.reads;
        st.io_bytes = io.bytes;
        st.io_errors = io.errors;
        st.using_uring = io_reader_.using_uring();
        st.using_fixed_buffers = io_reader_.using_fixed_buffers();
        st.using_fixed_files = io_reader_.using_fixed_files();
        st.io_coalesced_reqs = io.coalesced_reqs;
        st.direct_io = using_direct_io_;
        st.direct_align = max_align;
        st.effective_io_qd = effective_io_qd_;
        st.effective_io_threads = effective_io_threads_;
    } else if (shard_resident_[0] && shard_resident_[1]) {
        st.cache_slots = 0;
        st.cache_bytes = 0;
        st.cache_hits = legacy_hits_.load(std::memory_order_relaxed);
        st.using_uring = false;
        st.direct_io = false;
    } else {
        const uint64_t legacy_shards = (shard_resident_[0] ? 0ull : 1ull) + (shard_resident_[1] ? 0ull : 1ull);
        st.cache_slots = kCacheEntries * legacy_shards;
        st.cache_bytes = st.cache_slots * sizeof(RowCacheEntry);
        st.cache_hits = legacy_hits_.load(std::memory_order_relaxed);
        st.cache_misses = legacy_misses_.load(std::memory_order_relaxed);
        st.io_reads = legacy_io_reads_.load(std::memory_order_relaxed);
        st.io_bytes = legacy_io_bytes_.load(std::memory_order_relaxed);
        st.using_uring = false;
        st.direct_io = false;
    }
    {
        std::lock_guard<std::mutex> lk(lat_mu_);
        if (lat_count_ > 0) {
            std::vector<double> tmp(lat_ring_.begin(), lat_ring_.begin() + ptrdiff_t(lat_count_));
            std::sort(tmp.begin(), tmp.end());
            st.gather_p50_us = tmp[(tmp.size() - 1) / 2];
            st.gather_p99_us = tmp[std::min(tmp.size() - 1, (tmp.size() - 1) * 99 / 100)];
        }
    }
    return st;
}

void EngramTable::push_tokens(std::vector<int32_t>& comp_hist, int start_pos,
                              const int32_t* token_ids, int seqlen) const {
    const size_t need = size_t(start_pos + seqlen);
    if (comp_hist.size() < need) comp_hist.resize(need, int32_t(meta_.pad_id));
    for (int i = 0; i < seqlen; ++i) {
        comp_hist[size_t(start_pos + i)] = compress_token(token_ids[i]);
    }
}

void EngramTable::compute_hashes(int layer_idx,
                                 const std::vector<int32_t>& comp_hist,
                                 int start_pos,
                                 int seqlen,
                                 int64_t* hashes_out) const {
    const int64_t pad = int64_t(meta_.pad_id);
    const int64_t* mult = meta_.multipliers[layer_idx];
    const int64_t* offs = meta_.offsets[layer_idx];

    for (int s = 0; s < seqlen; ++s) {
        const int pos = start_pos + s;
        int64_t* out = hashes_out + size_t(s) * 24;
        if (comp_hist[size_t(pos)] < 0) {
            for (int col = 0; col < 24; ++col) out[col] = -1;
            continue;
        }
        int64_t toks[4];
        bool blocked = false;
        for (int shift = 0; shift < 4; ++shift) {
            const int src_pos = (pos >= shift) ? (pos - shift) : 0;
            const int32_t src = comp_hist[size_t(src_pos)];
            if (pos < shift || src < 0) blocked = true;
            toks[shift] = blocked ? pad : int64_t(src);
        }
        int64_t rolling = toks[0] * mult[0];
        for (int i = 1; i < 4; ++i) {
            rolling ^= (toks[i] * mult[i]);
            for (int h = 0; h < 8; ++h) {
                const int col = (i - 1) * 8 + h;
                const int64_t p = meta_.primes[layer_idx][i - 1][h];
                int64_t rem = rolling % p;
                if (rem < 0) rem += p;
                out[col] = rem + offs[col];
            }
        }
    }
}

void EngramTable::prefetch_bf16(int layer_idx, const int64_t* hashes, int seqlen) const {
    if (!use_madvise_) return;
    (void)layer_idx;
    (void)hashes;
    (void)seqlen;
}

void EngramTable::gather_legacy_dedup(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const {
    const auto& sh = shards_[layer_idx];
    auto& entries = cache_[layer_idx];
    auto* hints = cache_hint_[layer_idx].get();
    auto& locks = cache_locks_[layer_idx];
    const int total = seqlen * 24;

    std::vector<UniqueReq> uniques;
    std::vector<int32_t> dup_head, dup_next;
    uint64_t saved = 0;
    deduplicate_batch(hashes, total, meta_.num_embeddings[layer_idx], dst_bf16,
                      uniques, dup_head, dup_next, saved);
    if (saved) dedup_saved_rows_.fetch_add(saved, std::memory_order_relaxed);

    const int n_u = int(uniques.size());
    if (n_u == 0) return;

    std::atomic<uint64_t> hits_l{0}, misses_l{0}, reads_l{0}, bytes_l{0};
    auto work = [&](int tid, int nthr) {
        const int i0 = (n_u * tid) / nthr;
        const int i1 = (n_u * (tid + 1)) / nthr;
        uint8_t row264[264];
        uint64_t lh = 0, lm = 0, lr = 0, lb = 0;
        for (int ui = i0; ui < i1; ++ui) {
            const UniqueReq& u = uniques[size_t(ui)];
            const uint64_t rid = uint64_t(u.rid);
            uint16_t* dst = dst_bf16 + size_t(u.first_pos) * 256;
            const size_t slot = cache_slot(rid);
            const size_t stripe = slot & (kLockStripes - 1);
            bool hit = false;
            if (hints[slot].load(std::memory_order_relaxed) == rid) {
                while (locks[stripe].test_and_set(std::memory_order_acquire)) {}
                if (entries[slot].rid == rid) {
                    std::memcpy(dst, entries[slot].bf16, 256 * sizeof(uint16_t));
                    hit = true;
                }
                locks[stripe].clear(std::memory_order_release);
            }
            if (hit) {
                ++lh;
            } else {
                ++lm;
                if (sh.is_packed) {
                    const uint64_t off = g2ep_row_offset(sh.layout_kind, sh.w_off, rid);
                    pread_exact(sh.fd, row264, 264, off_t(off));
                    ++lr;
                    lb += 264;
                } else {
                    pread_exact(sh.fd, row264, 256, off_t(sh.w_off + rid * 256));
                    pread_exact(sh.fd, row264 + 256, 8, off_t(sh.s_off + rid * 8));
                    lr += 2;
                    lb += 264;
                }
                dequant_row_best(row264, row264 + 256, dst);
                while (locks[stripe].test_and_set(std::memory_order_acquire)) {}
                entries[slot].rid = rid;
                std::memcpy(entries[slot].bf16, dst, 256 * sizeof(uint16_t));
                locks[stripe].clear(std::memory_order_release);
                hints[slot].store(rid, std::memory_order_relaxed);
            }
            // Scatter duplicate positions from first_pos
            int32_t dpos = dup_head[size_t(ui)];
            while (dpos >= 0) {
                std::memcpy(dst_bf16 + size_t(dpos) * 256, dst, 256 * sizeof(uint16_t));
                dpos = dup_next[size_t(dpos)];
            }
        }
        hits_l.fetch_add(lh, std::memory_order_relaxed);
        misses_l.fetch_add(lm, std::memory_order_relaxed);
        reads_l.fetch_add(lr, std::memory_order_relaxed);
        bytes_l.fetch_add(lb, std::memory_order_relaxed);
    };

    if (seqlen < 2 || n_u < 24) {
        work(0, 1);
    } else {
        run_parallel(int(pool_workers_.size()), work);
    }
    if (hits_l) legacy_hits_.fetch_add(hits_l, std::memory_order_relaxed);
    if (misses_l) legacy_misses_.fetch_add(misses_l, std::memory_order_relaxed);
    if (reads_l) legacy_io_reads_.fetch_add(reads_l, std::memory_order_relaxed);
    if (bytes_l) legacy_io_bytes_.fetch_add(bytes_l, std::memory_order_relaxed);
}

void EngramTable::flush_pending_admits() const {
    if (!admit_worker_.joinable()) return;
    std::unique_lock<std::mutex> lk(admit_mu_);
    admit_done_cv_.wait(lk, [&]() { return admit_queue_.empty() && !admit_in_flight_; });
}

void EngramTable::gather_resident_dedup(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const {
    const auto& sh = shards_[layer_idx];
    const int total = seqlen * 24;

    std::vector<UniqueReq> uniques;
    std::vector<int32_t> dup_head, dup_next;
    uint64_t saved = 0;
    deduplicate_batch(hashes, total, meta_.num_embeddings[layer_idx], dst_bf16,
                      uniques, dup_head, dup_next, saved);
    if (saved) dedup_saved_rows_.fetch_add(saved, std::memory_order_relaxed);

    const size_t n_u = uniques.size();
    if (n_u == 0) return;

    const auto* map_base = static_cast<const uint8_t*>(sh.map);
    auto work = [&](int tid, int nthr) {
        const size_t i0 = (n_u * size_t(tid)) / size_t(nthr);
        const size_t i1 = (n_u * size_t(tid + 1)) / size_t(nthr);
        for (size_t ui = i0; ui < i1; ++ui) {
            if (ui + 4 < i1) {
                const uint64_t prid = uint64_t(uniques[ui + 4].rid);
                if (sh.is_packed) {
                    const uint8_t* pp = map_base + g2ep_row_offset(sh.layout_kind, 0, prid);
                    __builtin_prefetch(pp, 0, 1);
                    __builtin_prefetch(pp + 64, 0, 1);
                    __builtin_prefetch(pp + 128, 0, 1);
                    __builtin_prefetch(pp + 192, 0, 1);
                    __builtin_prefetch(pp + 256, 0, 1);
                } else {
                    const uint8_t* pw = sh.w_ptr + prid * 256;
                    __builtin_prefetch(pw, 0, 1);
                    __builtin_prefetch(pw + 64, 0, 1);
                    __builtin_prefetch(pw + 128, 0, 1);
                    __builtin_prefetch(pw + 192, 0, 1);
                    __builtin_prefetch(sh.s_ptr + prid * 8, 0, 1);
                }
            }
            const uint64_t rid = uint64_t(uniques[ui].rid);
            uint16_t* dst = dst_bf16 + size_t(uniques[ui].first_pos) * 256;
            if (sh.is_packed) {
                const uint8_t* p = map_base + g2ep_row_offset(sh.layout_kind, 0, rid);
                dequant_row_best(p, p + 256, dst);
            } else {
                dequant_row_best(sh.w_ptr + rid * 256, sh.s_ptr + rid * 8, dst);
            }
            int32_t dpos = dup_head[ui];
            while (dpos >= 0) {
                std::memcpy(dst_bf16 + size_t(dpos) * 256, dst, 256 * sizeof(uint16_t));
                dpos = dup_next[size_t(dpos)];
            }
        }
    };
    // With warm pre-populated PTEs, 1 thread processes ~256 resident rows in ~25-40 us
    // without paying 8-thread futex wake + scheduler jitter on C1 decode (seqlen<=8, n_u<=192).
    if (seqlen < 2 || n_u < 256) {
        work(0, 1);
    } else {
        run_parallel(int(pool_workers_.size()), work);
    }
    if (!using_tinylfu_) legacy_hits_.fetch_add(uint64_t(n_u), std::memory_order_relaxed);
}

void EngramTable::gather_tinylfu_uring(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const {
    const auto& sh = shards_[layer_idx];
    TinyLfuRowCache* cache = active_caches_[layer_idx];
    const int total = seqlen * 24;

    std::vector<UniqueReq> uniques;
    std::vector<int32_t> dup_head, dup_next;
    uint64_t saved = 0;
    deduplicate_batch(hashes, total, meta_.num_embeddings[layer_idx], dst_bf16,
                      uniques, dup_head, dup_next, saved);
    if (saved) dedup_saved_rows_.fetch_add(saved, std::memory_order_relaxed);

    const size_t n_u = uniques.size();
    if (n_u == 0) return;

    auto read_miss_list = [&](const std::vector<TinyLfuMiss>& list, uint8_t* dst_base) {
        const size_t nm = list.size();
        if (nm == 0) return;
        const int rfd = (sh.direct_fd >= 0) ? sh.direct_fd : sh.fd;
        const bool use_direct = sh.is_direct && (sh.direct_fd >= 0);
        if (sh.is_packed) {
            std::vector<BatchReadReq> io_reqs(nm);
            for (size_t i = 0; i < nm; ++i) {
                const uint64_t off = g2ep_row_offset(sh.layout_kind, sh.w_off, list[i].rid);
                io_reqs[i] = BatchReadReq{rfd, off, kG2epRowBytes,
                                          dst_base + size_t(list[i].out_idx) * kG2epRowBytes,
                                          sh.direct_align, false};
            }
            const size_t fails = io_reader_.read_batch(io_reqs.data(), nm, use_direct);
            if (fails > 0) throw std::runtime_error("engram: packed batch read failed");
        } else {
            std::vector<BatchReadReq> io_reqs(nm * 2);
            for (size_t i = 0; i < nm; ++i) {
                uint8_t* dst = dst_base + size_t(list[i].out_idx) * kG2epRowBytes;
                const uint64_t rid = list[i].rid;
                io_reqs[i * 2] = BatchReadReq{rfd, sh.w_off + rid * 256, 256, dst, sh.direct_align, false};
                io_reqs[i * 2 + 1] = BatchReadReq{rfd, sh.s_off + rid * 8, 8, dst + 256, sh.direct_align, false};
            }
            const size_t fails = io_reader_.read_batch(io_reqs.data(), nm * 2, use_direct);
            if (fails > 0) throw std::runtime_error("engram: raw batch read failed");
        }
    };

    // Phase 1: Batch TinyLFU lookup + cross-rank singleflight claim (ZERO I/O under lock!).
    std::vector<TinyLfuReq> reqs(n_u);
    for (size_t i = 0; i < n_u; ++i) {
        reqs[i] = TinyLfuReq{uniques[i].rid, uint32_t(i), uniques[i].count};
    }
    std::vector<uint8_t> packed_rows(n_u * kG2epRowBytes);
    std::vector<TinyLfuMiss> claims;
    std::vector<TinyLfuWait> waits;
    cache->lookup_and_claim_batch(reqs.data(), n_u, packed_rows.data(), claims, waits);

    // Phase 2: Offset-sorted high-QD io_uring read of claimed misses ONLY, with RAII fail-publish guard!
    if (!claims.empty()) {
        struct PublishFailGuard {
            TinyLfuRowCache* c;
            const std::vector<TinyLfuMiss>* cl;
            const uint8_t* buf;
            bool armed = true;
            ~PublishFailGuard() noexcept {
                if (armed && c && !cl->empty()) {
                    std::vector<uint8_t> fail_flags(cl->size(), 0);
                    c->publish_singleflight_batch(cl->data(), cl->size(), buf, false, fail_flags.data());
                }
            }
        } guard{cache, &claims, packed_rows.data(), true};
        read_miss_list(claims, packed_rows.data());
        guard.armed = false;
        // Immediately wake waiting sibling ranks before our own dequant/admit!
        cache->publish_singleflight_batch(claims.data(), claims.size(), packed_rows.data(), /*packed_fetched=*/false);
    }

    // Phase 3: Wait for sibling-owned singleflight rows (+ fallback read on crash/timeout).
    if (!waits.empty()) {
        std::vector<TinyLfuMiss> fallbacks;
        cache->wait_singleflight_batch(waits.data(), waits.size(), packed_rows.data(), fallbacks);
        if (!fallbacks.empty()) {
            read_miss_list(fallbacks, packed_rows.data());
        }
    }

    // Phase 4 (CRITICAL PATH FIRST): Parallel AVX-512 bit-exact dequant + duplicate scatter copy!
    auto work = [&](int tid, int nthr) {
        const size_t i0 = (n_u * size_t(tid)) / size_t(nthr);
        const size_t i1 = (n_u * size_t(tid + 1)) / size_t(nthr);
        for (size_t ui = i0; ui < i1; ++ui) {
            const uint8_t* p = packed_rows.data() + ui * kG2epRowBytes;
            uint16_t* dst = dst_bf16 + size_t(uniques[ui].first_pos) * 256;
            dequant_row_best(p, p + 256, dst);
            int32_t dpos = dup_head[ui];
            while (dpos >= 0) {
                std::memcpy(dst_bf16 + size_t(dpos) * 256, dst, 256 * sizeof(uint16_t));
                dpos = dup_next[size_t(dpos)];
            }
        }
    };
    if (seqlen < 2 || n_u < 24) {
        work(0, 1);
    } else {
        run_parallel(int(pool_workers_.size()), work);
    }

    // Phase 5 (P0-2 Post-Signal Deferred Admit): enqueue cache insertion off the critical path!
    if (!claims.empty()) {
        if (cfg_.async_admit && admit_worker_.joinable()) {
            std::vector<uint8_t> compact(claims.size() * kG2epRowBytes);
            for (size_t i = 0; i < claims.size(); ++i) {
                std::memcpy(compact.data() + i * kG2epRowBytes,
                            packed_rows.data() + size_t(claims[i].out_idx) * kG2epRowBytes,
                            kG2epRowBytes);
            }
            {
                std::unique_lock<std::mutex> lk(admit_mu_);
                admit_done_cv_.wait(lk, [&]() { return admit_stop_ || admit_queue_.size() < 2; });
                if (!admit_stop_) {
                    admit_queue_.push_back(PendingAdmitJob{layer_idx, std::move(claims), std::move(compact)});
                }
            }
            admit_cv_.notify_one();
        } else {
            cache->admit_batch(claims.data(), claims.size(), packed_rows.data(), /*packed_fetched=*/false);
        }
    }
}

void EngramTable::gather_bf16(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const {
    if (seqlen <= 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    if (shard_resident_[layer_idx]) {
        gather_resident_dedup(layer_idx, hashes, seqlen, dst_bf16);
    } else if (active_caches_[layer_idx] != nullptr) {
        gather_tinylfu_uring(layer_idx, hashes, seqlen, dst_bf16);
    } else {
        gather_legacy_dedup(layer_idx, hashes, seqlen, dst_bf16);
    }
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    record_gather_us(us);
}

void EngramTable::lookup_bf16(int layer_idx, const int64_t* hashes, int seqlen, uint16_t* dst_bf16) const {
    prefetch_bf16(layer_idx, hashes, seqlen);
    gather_bf16(layer_idx, hashes, seqlen, dst_bf16);
}

void EngramTable::lookup_tokens_bf16(int layer_idx,
                                     const std::vector<int32_t>& comp_hist,
                                     int start_pos,
                                     int seqlen,
                                     uint16_t* dst_bf16,
                                     int64_t* optional_hashes_out) const {
    std::vector<int64_t> tmp;
    int64_t* hp = optional_hashes_out;
    if (!hp) {
        tmp.resize(size_t(seqlen) * 24);
        hp = tmp.data();
    }
    compute_hashes(layer_idx, comp_hist, start_pos, seqlen, hp);
    lookup_bf16(layer_idx, hp, seqlen, dst_bf16);
}

void EngramTable::start_async_pair(const int64_t* h_l1, uint16_t* dst_l1,
                                   const int64_t* h_l14, uint16_t* dst_l14, int seqlen) const {
    std::unique_lock<std::mutex> lk(async_mu_);
    async_done_cv_.wait(lk, [&]() { return async_l14_done_gen_ == async_gen_; });
    async_h_l1_ = h_l1;
    async_dst_l1_ = dst_l1;
    async_h_l14_ = h_l14;
    async_dst_l14_ = dst_l14;
    async_seqlen_ = seqlen;
    async_l1_ex_ = nullptr;
    async_l14_ex_ = nullptr;
    ++async_gen_;
    lk.unlock();
    async_cv_.notify_one();
}

bool EngramTable::is_async_l1_ready() const noexcept {
    std::lock_guard<std::mutex> lk(async_mu_);
    return (async_gen_ > 0) && (async_l1_done_gen_ >= async_gen_) &&
           (async_l1_ex_ == nullptr) && (async_l1_err_gen_ != async_gen_);
}

void EngramTable::wait_async_l1() const {
    std::exception_ptr ex;
    {
        std::unique_lock<std::mutex> lk(async_mu_);
        const uint64_t tgt = async_gen_;
        async_done_cv_.wait(lk, [&]() { return async_l1_done_gen_ >= tgt; });
        ex = async_l1_ex_;
        async_l1_ex_ = nullptr;
    }
    if (ex) std::rethrow_exception(ex);
}

void EngramTable::wait_async_l14() const {
    std::exception_ptr ex;
    {
        std::unique_lock<std::mutex> lk(async_mu_);
        const uint64_t tgt = async_gen_;
        async_done_cv_.wait(lk, [&]() { return async_l14_done_gen_ >= tgt; });
        ex = async_l14_ex_;
        async_l14_ex_ = nullptr;
    }
    if (ex) std::rethrow_exception(ex);
}

}  // namespace g2m
